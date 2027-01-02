/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Unit tests for M5 (G17G/G17S/G17C/G17D) native compute launch caching:
 *   1. hk_dispatch_m5_native() 4-slot MRU/LRU cs_cache: exact program_va hit
 *      (zero Ioto growth), push-constant delta-repatch, set-DMA + dynamic
 *      buffer-DMA rebind with independent-loader promotion, M5 (& ~3) buffer
 *      size truncation boundary, 4-slot shader-switch reuse (A -> B -> A),
 *      and AGX_DBG_VERIFY fresh-composition verification.
 *   2. M5 hk_agx3_try_fast_direct_dispatch() (cs_fast): slice-bypass set and
 *      push rebinds, simultaneous rebind + push + grid change, NULL set
 *      zero-page patching, misaligned-set decline, Ioto arena exhaustion
 *      atomic rollback, general-root inline and root_patch_ready fallback
 *      repatch, grid-varying workgroup coalescing (same local hits, altered
 *      local declines), and dual-die G17D weak barrier (0x60000170 vs
 *      single-die 0x60000160).
 *   3. Invalidation soundness across hk_meta_begin/hk_meta_end (zero-dispatch
 *      meta mutating constant_data_addr/push/sets), hk_cmd_invalidate_compute_state,
 *      hk_CmdPipelineBarrier2, hk_cmd_bind_compute_shader, and uncached M5
 *      fallback after a relocation plan miss + loader failure (must invalidate
 *      stale MRU so cs_fast cannot arm the old program_va with the new root
 *      generation).
 *   4. hk_dispatch_precomp_m5() device-lifetime per-idx template cache (with
 *      and without rodata, single-die G17S and dual-die G17D, AGX_DBG_VERIFY,
 *      and hk_g17p_compute_program_cache_finish() teardown).
 */

#undef NDEBUG
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aurora/compiler/agx3_compute_program.h"
#include "aurora/compiler/agx3_graphics_program.h"
#include "aurora/lib/agx3_compute_program_core.h"
#include "aurora/lib/agx_chip.h"
#include "aurora/lib/agx_helpers.h"
#include "hk_cmd_buffer.h"
#include "hk_cmd_pool.h"
#include "hk_descriptor_set_layout.h"
#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_instance.h"
#include "hk_physical_device.h"
#include "hk_shader.h"
#include "libagx_shaders.h"
#include "vk_pipeline_layout.h"

#define CHECK(cond)                                                            \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
         abort();                                                              \
      }                                                                        \
   } while (0)

struct test_fixture {
   struct hk_instance inst;
   struct hk_physical_device pdev;
   struct hk_device dev;
   struct hk_cmd_pool pool;
   struct hk_cmd_buffer cmd;
   struct vk_pipeline_layout pl;
   struct hk_descriptor_set_layout set_layouts[2];
   struct agx_va arena_va;
   struct agx_bo arena_bo;
   struct agx_va shader_va;
   struct agx_bo shader_bo;
   struct agx_va shader_b_va;
   struct agx_bo shader_b_bo;
   struct agx_va sampler_va;
   struct agx_bo sampler_bo;
   struct hk_cmd_bo root_cmd_bo;
   struct agx_va main_va;
   struct agx_bo main_bo;
   struct agx_va root_va;
   struct agx_bo root_bo;
   uint8_t *ioto_map;
   uint8_t *main_map;
   uint8_t *root_map;
   uint8_t *cdm_buf;
   struct hk_cs cs;
   struct hk_api_shader *cs_api;
   struct hk_linked_shader linked;
   struct hk_api_shader *cs_api_b;
   struct hk_linked_shader linked_b;
};

static void
fixture_init_chip(struct test_fixture *f, enum agx_chip chip)
{
   memset(f, 0, sizeof(*f));
   const uint64_t shader_base = UINT64_C(0x1000000000);
   const size_t ioto_cap = 64 * 1024;
   const size_t main_cap = 64 * 1024;
   const size_t root_cap = 64 * 1024;
   const bool dual_die = chip == AGX_CHIP_G17D;

   f->ioto_map = calloc(1, ioto_cap);
   f->main_map = calloc(1, main_cap);
   f->root_map = calloc(1, root_cap);
   f->cdm_buf = calloc(1, 32 * 1024);
   CHECK(f->ioto_map && f->main_map && f->root_map && f->cdm_buf);

   vk_object_base_init(NULL, &f->inst.vk.base, VK_OBJECT_TYPE_INSTANCE);
   f->inst.vk.alloc = *vk_default_allocator();
   list_inithead(&f->inst.vk.debug_utils.callbacks);
   list_inithead(&f->inst.vk.debug_utils.instance_callbacks);
   mtx_init(&f->inst.vk.debug_utils.callbacks_mutex, mtx_plain);

   vk_object_base_init(NULL, &f->pdev.vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
   f->pdev.vk.instance = &f->inst.vk;
   f->pdev.dev.chip = chip;
   f->pdev.dev.fd = -1;
   f->pdev.vk.properties.maxComputeSharedMemorySize = 32768;
   f->pdev.vk.properties.maxComputeWorkGroupInvocations = 1024;
   f->pdev.vk.properties.maxComputeWorkGroupSize[0] = 1024;
   f->pdev.vk.properties.maxComputeWorkGroupSize[1] = 1024;
   f->pdev.vk.properties.maxComputeWorkGroupSize[2] = 64;

   vk_object_base_init(&f->dev.vk, &f->dev.vk.base, VK_OBJECT_TYPE_DEVICE);
   f->dev.vk.physical = &f->pdev.vk;
   f->dev.vk.alloc = *vk_default_allocator();
   f->dev.dev.chip = chip;
   f->dev.dev.fd = -1;
   f->dev.dev.shader_base = shader_base;
   f->dev.dev.params.num_clusters_total = dual_die ? 8 : 2;
   f->dev.dev.params.num_dies = dual_die ? 2 : 1;
   for (unsigned cl = 0; cl < f->dev.dev.params.num_clusters_total; ++cl)
      f->dev.dev.params.core_masks[cl] = 0xffu;
   simple_mtx_init(&f->dev.dev.bo_map_lock, mtx_plain);
   simple_mtx_init(&f->dev.dev.bo_mmap_lock, mtx_plain);
   hk_cmd_pending_init(&f->dev);

   f->sampler_va = (struct agx_va){.addr = UINT64_C(0x70000000), .size_B = 4096};
   f->sampler_bo = (struct agx_bo){
      .dev = &f->dev.dev, .va = &f->sampler_va, .size = 4096, .refcnt = 1};
   f->dev.sampled_images.base_va = UINT64_C(0x71000000);
   f->dev.samplers.table.bo = &f->sampler_bo;
   f->dev.rodata.indexed_heap_pointers = UINT64_C(0x72000000);

   f->pool.vk.base.device = &f->dev.vk;
   f->pool.vk.alloc = *vk_default_allocator();
   for (unsigned t = 0; t < HK_CMD_BO_TYPE_COUNT; ++t) {
      list_inithead(&f->pool.free_bos[t]);
      for (unsigned b = 0; b < HK_CMD_SPAN_BUCKET_COUNT; ++b)
         list_inithead(&f->pool.free_spans[t][b]);
   }
   list_inithead(&f->pool.free_ioto_spans);
   list_inithead(&f->pool.free_vdm_spans);
   list_inithead(&f->pool.free_cs);

   vk_object_base_init(&f->dev.vk, &f->cmd.vk.base,
                       VK_OBJECT_TYPE_COMMAND_BUFFER);
   f->cmd.vk.pool = &f->pool.vk;
   f->cmd.vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
   f->cmd.vk.dynamic_graphics_state.vi = &f->cmd.state.gfx._dynamic_vi;
   f->cmd.vk.dynamic_graphics_state.ms.sample_locations =
      &f->cmd.state.gfx._dynamic_sl;
   list_inithead(&f->cmd.uploader.main.bos);
   list_inithead(&f->cmd.uploader.usc.bos);
   list_inithead(&f->cmd.uploader.root.bos);
   list_inithead(&f->cmd.vdm_allocations);
   list_inithead(&f->cmd.control_streams);
   util_dynarray_init(&f->cmd.large_bos, NULL);
   util_dynarray_init(&f->cmd.meta_push_saves, NULL);

   vk_object_base_init(&f->dev.vk, &f->pl.base, VK_OBJECT_TYPE_PIPELINE_LAYOUT);
   f->pl.set_count = 2;
   for (unsigned i = 0; i < 2; ++i) {
      vk_object_base_init(&f->dev.vk, &f->set_layouts[i].vk.base,
                          VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT);
      f->set_layouts[i].max_buffer_size = 4096;
      f->pl.set_layouts[i] = &f->set_layouts[i].vk;
      f->pl.dynamic_descriptor_offset[i] = i * 2;
   }

   f->arena_va =
      (struct agx_va){.addr = shader_base + 0x20000, .size_B = ioto_cap};
   f->arena_bo = (struct agx_bo){.dev = &f->dev.dev,
                                 .va = &f->arena_va,
                                 .size = ioto_cap,
                                 .flags = AGX_BO_WRITEBACK,
                                 ._map = f->ioto_map,
                                 .refcnt = 1};
   f->shader_va =
      (struct agx_va){.addr = shader_base + 0x40000, .size_B = 4096};
   f->shader_bo = (struct agx_bo){
      .dev = &f->dev.dev, .va = &f->shader_va, .size = 4096, .refcnt = 1};
   f->shader_b_va =
      (struct agx_va){.addr = shader_base + 0x50000, .size_B = 4096};
   f->shader_b_bo = (struct agx_bo){
      .dev = &f->dev.dev, .va = &f->shader_b_va, .size = 4096, .refcnt = 1};
   f->main_va = (struct agx_va){.addr = UINT64_C(0x50000000), .size_B = main_cap};
   f->main_bo = (struct agx_bo){
      .dev = &f->dev.dev, .va = &f->main_va, .size = main_cap, .refcnt = 1};
   f->root_va = (struct agx_va){.addr = UINT64_C(0x60000000), .size_B = root_cap};
   f->root_bo = (struct agx_bo){
      .dev = &f->dev.dev, .va = &f->root_va, .size = root_cap, .refcnt = 1};

   f->cmd.ioto = (struct hk_ioto_arena){
      .bo = &f->arena_bo,
      .map = f->ioto_map,
      .base = f->arena_va.addr,
      .capacity = ioto_cap,
   };
   f->cmd.uploader.main.map = f->main_map;
   f->cmd.uploader.main.base = f->main_va.addr;
   f->cmd.uploader.main.capacity = main_cap;
   f->cmd.uploader.main.offset = 64;
   f->cmd.uploader.main.cpu_cached = true;

   f->root_cmd_bo = (struct hk_cmd_bo){
      .bo = &f->root_bo,
      .map = f->root_map,
      .addr = f->root_va.addr,
      .size = root_cap,
   };
   list_addtail(&f->root_cmd_bo.link, &f->cmd.uploader.root.bos);
   f->cmd.uploader.root.current_bo = &f->root_cmd_bo;
   f->cmd.uploader.root.map = f->root_map;
   f->cmd.uploader.root.base = f->root_va.addr;
   f->cmd.uploader.root.capacity = root_cap;
   f->cmd.uploader.root.offset = 64;
   f->cmd.uploader.root.cpu_cached = true;

   f->cs.type = HK_CS_CDM;
   f->cs.cmd = &f->cmd;
   list_addtail(&f->cs.node, &f->cmd.control_streams);
   f->cs.chunk.cpu = f->cdm_buf;
   f->cs.chunk.gpu = UINT64_C(0x58000000);
   f->cs.start = f->cdm_buf;
   f->cs.current = f->cdm_buf;
   f->cs.end = f->cdm_buf + 32 * 1024;
   util_dynarray_init(&f->cs.compute_resources, NULL);
   f->cmd.current_cs.cs = &f->cs;
   f->cmd.used_cs = true;

   f->linked.b.bo = &f->shader_bo;
   f->linked.b.entry_offset = 0x80;
   f->linked.b.size = 256;
   f->linked.b.nr_gprs = 16;

   f->cs_api = calloc(1, sizeof(*f->cs_api) + sizeof(f->cs_api->variants[0]));
   CHECK(f->cs_api != NULL);
   f->cs_api->vk.stage = MESA_SHADER_COMPUTE;
   struct hk_shader *s = &f->cs_api->variants[0];
   s->compiled = true;
   s->only_linked = &f->linked;
   s->info.stage = MESA_SHADER_COMPUTE;
   s->b.info.stage = MESA_SHADER_COMPUTE;
   s->b.info.workgroup_size[0] = 64;
   s->b.info.workgroup_size[1] = 1;
   s->b.info.workgroup_size[2] = 1;
   s->b.info.stats.instrs = 16;
   s->b.info.nr_gprs = 16;
   s->b.info.agx3_staging_known = true;
   s->b.info.agx3_staging_halfs = 8;
   s->info.agx3_root_reads = HK_ROOT_PROVEN_CS_NO_GROUP_COUNT;

   f->linked_b.b.bo = &f->shader_b_bo;
   f->linked_b.b.entry_offset = 0x40;
   f->linked_b.b.size = 192;
   f->linked_b.b.nr_gprs = 24;

   f->cs_api_b = calloc(1, sizeof(*f->cs_api_b) + sizeof(f->cs_api_b->variants[0]));
   CHECK(f->cs_api_b != NULL);
   f->cs_api_b->vk.stage = MESA_SHADER_COMPUTE;
   struct hk_shader *sb = &f->cs_api_b->variants[0];
   sb->compiled = true;
   sb->only_linked = &f->linked_b;
   sb->info.stage = MESA_SHADER_COMPUTE;
   sb->info.agx3_uses_root = true;
   sb->info.agx3_root_uniform = 8;
   sb->info.set_count = 1;
   sb->root_descriptor_size = hk_root_descriptor_offset(push) + 16;
   sb->b.info.stage = MESA_SHADER_COMPUTE;
   sb->b.info.workgroup_size[0] = 32;
   sb->b.info.workgroup_size[1] = 1;
   sb->b.info.workgroup_size[2] = 1;
   sb->b.info.stats.instrs = 20;
   sb->b.info.nr_gprs = 24;
   sb->b.info.agx3_staging_known = true;
   sb->b.info.agx3_staging_halfs = 6;
   sb->info.agx3_root_reads = HK_ROOT_PROVEN_CS_NO_GROUP_COUNT;

   f->cmd.state.cs.shader = f->cs_api;
}

static void
fixture_fini(struct test_fixture *f)
{
   hk_g17p_linked_compute_cache_finish(&f->linked);
   hk_g17p_linked_compute_cache_finish(&f->linked_b);
   hk_g17p_compute_program_cache_finish(&f->dev);
   list_del(&f->cs.node);
   list_del(&f->root_cmd_bo.link);
   util_dynarray_fini(&f->cs.compute_resources);
   util_dynarray_fini(&f->cmd.meta_push_saves);
   util_dynarray_fini(&f->cmd.large_bos);
   free(f->cmd.retained_set);
   hk_g17p_cs_cache_free(&f->cmd);
   hk_cmd_pending_finish(&f->dev);
   simple_mtx_destroy(&f->dev.dev.bo_map_lock);
   simple_mtx_destroy(&f->dev.dev.bo_mmap_lock);
   mtx_destroy(&f->inst.vk.debug_utils.callbacks_mutex);
   free(f->cs_api);
   free(f->cs_api_b);
   free(f->ioto_map);
   free(f->main_map);
   free(f->root_map);
   free(f->cdm_buf);
}

static void
assert_m5_ioto_matches_fresh(const struct test_fixture *f,
                             const struct hk_shader *s,
                             const struct hk_linked_shader *linked,
                             const struct agx3_ioto_uniform_range *ranges,
                             size_t range_count, uint64_t program_va,
                             const uint8_t *emitted, uint16_t emitted_len,
                             bool patchable)
{
   uint8_t base_groups[HK_IOTO_PATCH_MAX_RANGES];
   const uint8_t *groups =
      (!patchable &&
       hk_ioto_compute_compute_base_groups(s, ranges, range_count, base_groups))
         ? base_groups
         : NULL;
   const struct agx3_g17p_graphics_program_desc desc = {
      .program_va = program_va,
      .shader_va = linked->b.bo->va->addr + linked->b.entry_offset,
      .uniform_ranges = ranges,
      .uniform_range_count = range_count,
      .shader_binary_size = linked->b.size,
      .scratch_size = 0,
      .nr_gprs = linked->b.nr_gprs,
      .compiler_d_valid = s->b.info.agx3_staging_known,
      .compiler_d = (uint32_t)s->b.info.agx3_staging_halfs * 2,
      .usc_clusters = f->dev.dev.params.num_clusters_total,
      .patchable = patchable,
      .long_ldimm = patchable,
      .base_groups = groups,
   };
   struct agx3_g17p_graphics_program *fresh = calloc(1, sizeof(*fresh));
   CHECK(fresh != NULL);
   CHECK(agx3_g17g_compute_program_generate(f->dev.dev.chip, &desc, fresh));
   CHECK(fresh->length == emitted_len);
   CHECK(memcmp(fresh->bytes, emitted, emitted_len) == 0);
   free(fresh);
}

static uint64_t
decode_cdm_launch_program_va(const uint8_t *record)
{
   uint32_t w1 = 0, w2 = 0, w3 = 0;
   memcpy(&w1, record + 4, sizeof(w1));
   memcpy(&w2, record + 8, sizeof(w2));
   memcpy(&w3, record + 12, sizeof(w3));
   w1 = util_le32_to_cpu(w1);
   w2 = util_le32_to_cpu(w2);
   w3 = util_le32_to_cpu(w3);
   const uint64_t va =
      (((uint64_t)(w1 >> 22) & 0x3ffu) << 38) | ((uint64_t)w2 << 6);
   CHECK(((va >> 40) & 0xffu) == (w3 & 0xffu));
   return va;
}

static void
set_desc_buffer_offset(struct test_fixture *f, uint32_t set, uint64_t base,
                       VkDeviceSize offset)
{
   f->cmd.state.descriptor_buffers[0] = base;
   const uint32_t buf_idx = 0;
   const VkSetDescriptorBufferOffsetsInfoEXT info = {
      .sType = VK_STRUCTURE_TYPE_SET_DESCRIPTOR_BUFFER_OFFSETS_INFO_EXT,
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      .layout = vk_pipeline_layout_to_handle(&f->pl),
      .firstSet = set,
      .setCount = 1,
      .pBufferIndices = &buf_idx,
      .pOffsets = &offset,
   };
   hk_CmdSetDescriptorBufferOffsets2EXT(hk_cmd_buffer_to_handle(&f->cmd), &info);
}

static void
test_m5_cs_cache_hit_repatch_and_mru(void)
{
   struct test_fixture f;
   fixture_init_chip(&f, AGX_CHIP_G17S);
   struct hk_cmd_buffer *cmd = &f.cmd;
   VkCommandBuffer cb = hk_cmd_buffer_to_handle(cmd);
   struct hk_descriptor_state *desc = &cmd->state.cs.descriptors;
   struct hk_shader *s = &f.cs_api->variants[0];
   struct hk_shader *sb = &f.cs_api_b->variants[0];

   /* Shader A: root + indexed sampler heap + push DMA + set-0 DMA + dynamic
    * buffer-0 DMA (16 B required). */
   s->info.agx3_uses_root = true;
   s->info.agx3_indexed_sampler_valid = true;
   s->info.agx3_root_uniform = 8;
   s->info.set_count = 2;
   s->root_descriptor_size = hk_root_descriptor_offset(push) + 32;
   s->b.info.agx3_uniform_dma_count = 3;
   s->b.info.agx3_uniform_dma[0] = (struct agx3_uniform_dma_span){
      .source = AGX3_UNIFORM_DMA_POINTER,
      .pointer = s->info.agx3_root_uniform,
      .offset_B = hk_root_descriptor_offset(push),
      .dest = 32,
      .halfs = 8,
   };
   s->b.info.agx3_uniform_dma[1] = (struct agx3_uniform_dma_span){
      .source = AGX3_UNIFORM_DMA_POINTER,
      .pointer = s->info.agx3_root_uniform + 4, /* set 0 */
      .offset_B = 32,
      .dest = 48,
      .halfs = 8,
   };
   s->b.info.agx3_uniform_dma[2] = (struct agx3_uniform_dma_span){
      .source = AGX3_UNIFORM_DMA_BUFFER,
      .pointer = s->info.agx3_root_uniform, /* root dynamic_buffers */
      .descriptor_B = hk_root_descriptor_offset(dynamic_buffers),
      .offset_B = 0,
      .dest = 64,
      .halfs = 8,
   };

   const uint64_t db_base = UINT64_C(0x80000000);
   set_desc_buffer_offset(&f, 0, db_base, 0x100);
   set_desc_buffer_offset(&f, 1, db_base, 0x200);
   /* Set and dynamic-buffer DMA have distinct base groups even at nearby
    * addresses. Start with a short high-half LDIMM. Size 19 rounds down
    * to 16 bytes, enough for the full range. */
   desc->root.dynamic_buffers[0] = (struct hk_buffer_address){
      .base_addr = db_base + 0x200,
      .size = 19,
   };
   hk_root_mark_dirty(desc);
   const uint32_t pc0[4] = {1, 2, 3, 4};
   hk_CmdPushConstants(cb, vk_pipeline_layout_to_handle(&f.pl),
                       VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc0), pc0);

   const struct agx_grid g4 = agx_1d(256);
   const struct agx_workgroup wg64 = agx_workgroup(64, 1, 1);

   /* 1. First dispatch populates cs_cache + m5_compute_templates. */
   hk_dispatch_m5_native(cmd, &f.cs, s, g4, wg64);
   CHECK(!vk_command_buffer_has_error(&cmd->vk));
   CHECK(f.linked.m5_compute_templates != NULL);
   struct hk_g17p_compute_launch_cache *mru = hk_g17p_cs_cache_mru(cmd);
   CHECK(mru->valid);
   CHECK(mru->s == s && mru->linked == &f.linked);
   CHECK(!mru->has_non_fast_dma);
   CHECK(mru->set_range_mask != 0 && mru->buffer_range_mask != 0);
   const uint64_t pva1 = mru->launch.program_va;
   const void *orig_loader = mru->loader;
   const uint32_t ioto_after_1 = cmd->ioto.cursor;
   const uint32_t progs_after_1 = cmd->ioto.programs;
   CHECK(ioto_after_1 > 0 && progs_after_1 == 1);
   const uint64_t root1 = desc->uploaded_root.gpu;
   const struct agx3_ioto_uniform_range r1[5] = {
      {.start_halfs = 8, .size_halfs = 12, .address = root1},
      {.start_halfs = 0,
       .size_halfs = 8,
       .address = f.dev.rodata.indexed_heap_pointers},
      {.start_halfs = 32,
       .size_halfs = 8,
       .address = root1 + hk_root_descriptor_offset(push)},
      {.start_halfs = 48, .size_halfs = 8, .address = db_base + 0x100 + 32},
      {.start_halfs = 64, .size_halfs = 8, .address = db_base + 0x200},
   };
   assert_m5_ioto_matches_fresh(&f, s, &f.linked, r1, 5, pva1,
                                mru->program_bytes, mru->program_length, false);

   /* 2. Identical dispatch: exact program_va hit, zero Ioto arena growth. */
   const uint8_t *cs_before_hit = (const uint8_t *)f.cs.current;
   hk_dispatch_m5_native(cmd, &f.cs, s, g4, wg64);
   CHECK(!vk_command_buffer_has_error(&cmd->vk));
   CHECK((const uint8_t *)f.cs.current - cs_before_hit == 40);
   CHECK(cmd->ioto.cursor == ioto_after_1);
   CHECK(cmd->ioto.programs == progs_after_1);
   CHECK(hk_g17p_cs_cache_mru(cmd)->launch.program_va == pva1);

   /* 3. Push-constant update only: delta-repatches root + push in cs_cache. */
   const uint32_t pc1[4] = {10, 20, 30, 40};
   hk_CmdPushConstants(cb, vk_pipeline_layout_to_handle(&f.pl),
                       VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc1), pc1);
   hk_dispatch_m5_native(cmd, &f.cs, s, g4, wg64);
   CHECK(!vk_command_buffer_has_error(&cmd->vk));
   CHECK(cmd->ioto.cursor > ioto_after_1);
   CHECK(cmd->ioto.programs == progs_after_1 + 1);
   mru = hk_g17p_cs_cache_mru(cmd);
   const uint64_t root2 = desc->uploaded_root.gpu;
   CHECK(root2 != root1);
   const struct agx3_ioto_uniform_range r2[5] = {
      {.start_halfs = 8, .size_halfs = 12, .address = root2},
      {.start_halfs = 0,
       .size_halfs = 8,
       .address = f.dev.rodata.indexed_heap_pointers},
      {.start_halfs = 32,
       .size_halfs = 8,
       .address = root2 + hk_root_descriptor_offset(push)},
      {.start_halfs = 48, .size_halfs = 8, .address = db_base + 0x100 + 32},
      {.start_halfs = 64, .size_halfs = 8, .address = db_base + 0x200},
   };
   assert_m5_ioto_matches_fresh(&f, s, &f.linked, r2, 5, mru->launch.program_va,
                                mru->program_bytes, mru->program_length, false);

   /* 4. The set and dynamic buffer have separate base groups. Moving them
    * apart must repatch both addresses using the same loader. */
   set_desc_buffer_offset(&f, 0, db_base, 0x400);
   desc->root.dynamic_buffers[0].base_addr = UINT64_C(0x90001000);
   desc->root.dynamic_buffers[0].size = 19;
   hk_root_mark_dirty(desc);
   hk_dispatch_m5_native(cmd, &f.cs, s, g4, wg64);
   CHECK(!vk_command_buffer_has_error(&cmd->vk));
   mru = hk_g17p_cs_cache_mru(cmd);
   CHECK(mru->valid && !mru->has_non_fast_dma);
   CHECK(mru->loader == orig_loader);
   const uint64_t root3 = desc->uploaded_root.gpu;
   const struct agx3_ioto_uniform_range r3[5] = {
      {.start_halfs = 8, .size_halfs = 12, .address = root3},
      {.start_halfs = 0,
       .size_halfs = 8,
       .address = f.dev.rodata.indexed_heap_pointers},
      {.start_halfs = 32,
       .size_halfs = 8,
       .address = root3 + hk_root_descriptor_offset(push)},
      {.start_halfs = 48, .size_halfs = 8, .address = db_base + 0x400 + 32},
      {.start_halfs = 64, .size_halfs = 8, .address = UINT64_C(0x90001000)},
   };
   assert_m5_ioto_matches_fresh(&f, s, &f.linked, r3, 5, mru->launch.program_va,
                                mru->program_bytes, mru->program_length, false);

   /* Force promotion separately. Changing a set advances the non-push
    * generation, and moving the root above 128 << 32 makes its short
    * high-half LDIMM insufficient. */
   const uint64_t high_root_base = UINT64_C(0x8000000000);
   f.root_va.addr = high_root_base;
   f.root_cmd_bo.addr = high_root_base;
   cmd->uploader.root.base = high_root_base;
   set_desc_buffer_offset(&f, 0, db_base, 0x500);
   hk_dispatch_m5_native(cmd, &f.cs, s, g4, wg64);
   CHECK(!vk_command_buffer_has_error(&cmd->vk));
   mru = hk_g17p_cs_cache_mru(cmd);
   CHECK(mru->valid && !mru->has_non_fast_dma);
   CHECK(mru->loader != orig_loader && mru->root_ptr >= high_root_base);
   const void *ind_loader = mru->loader;

   f.dev.dev.debug = AGX_DBG_VERIFY;
   set_desc_buffer_offset(&f, 0, db_base, 0x600);
   desc->root.dynamic_buffers[0].base_addr = UINT64_C(0x90001800);
   hk_root_mark_dirty(desc);
   hk_dispatch_m5_native(cmd, &f.cs, s, g4, wg64);
   f.dev.dev.debug = 0;
   CHECK(!vk_command_buffer_has_error(&cmd->vk));
   mru = hk_g17p_cs_cache_mru(cmd);
   CHECK(mru->loader == ind_loader);
   const uint64_t root4 = desc->uploaded_root.gpu;
   const struct agx3_ioto_uniform_range r4[5] = {
      {.start_halfs = 8, .size_halfs = 12, .address = root4},
      {.start_halfs = 0,
       .size_halfs = 8,
       .address = f.dev.rodata.indexed_heap_pointers},
      {.start_halfs = 32,
       .size_halfs = 8,
       .address = root4 + hk_root_descriptor_offset(push)},
      {.start_halfs = 48, .size_halfs = 8, .address = db_base + 0x600 + 32},
      {.start_halfs = 64, .size_halfs = 8, .address = UINT64_C(0x90001800)},
   };
   assert_m5_ioto_matches_fresh(&f, s, &f.linked, r4, 5, mru->launch.program_va,
                                mru->program_bytes, mru->program_length, true);

   /* 5. M5 (& ~3) buffer size boundary: size 15 truncates to 12 B (< 16 B), so
    *    delta-repatch must reject and fall back to partial + zero-page split. */
   desc->root.dynamic_buffers[0].base_addr = UINT64_C(0x90002000);
   desc->root.dynamic_buffers[0].size = 15;
   hk_root_mark_dirty(desc);
   desc->non_push_generation++;
   hk_dispatch_m5_native(cmd, &f.cs, s, g4, wg64);
   CHECK(!vk_command_buffer_has_error(&cmd->vk));
   mru = hk_g17p_cs_cache_mru(cmd);
   CHECK(mru->has_non_fast_dma);
   CHECK(mru->range_count == 6);
   const uint64_t root5 = desc->uploaded_root.gpu;
   const struct agx3_ioto_uniform_range r5[6] = {
      {.start_halfs = 8, .size_halfs = 12, .address = root5},
      {.start_halfs = 0,
       .size_halfs = 8,
       .address = f.dev.rodata.indexed_heap_pointers},
      {.start_halfs = 32,
       .size_halfs = 8,
       .address = root5 + hk_root_descriptor_offset(push)},
      {.start_halfs = 48, .size_halfs = 8, .address = db_base + 0x600 + 32},
      {.start_halfs = 64, .size_halfs = 6, .address = UINT64_C(0x90002000)},
      {.start_halfs = 70, .size_halfs = 2, .address = AGX_ZERO_PAGE_ADDRESS},
   };
   assert_m5_ioto_matches_fresh(&f, s, &f.linked, r5, 6, mru->launch.program_va,
                                mru->program_bytes, mru->program_length, false);

   /* 6. 4-slot MRU/LRU shader switch (A -> B -> A): returning to A with
    *    unchanged state reuses A's program_va with zero Ioto arena growth. */
   desc->root.dynamic_buffers[0].size = 19;
   hk_root_mark_dirty(desc);
   desc->non_push_generation++;
   hk_dispatch_m5_native(cmd, &f.cs, s, g4, wg64);
   CHECK(!vk_command_buffer_has_error(&cmd->vk));
   const uint64_t pva_a = hk_g17p_cs_cache_mru(cmd)->launch.program_va;

   hk_dispatch_m5_native(cmd, &f.cs, sb, agx_1d(128), agx_workgroup(32, 1, 1));
   CHECK(!vk_command_buffer_has_error(&cmd->vk));
   CHECK(hk_g17p_cs_cache_mru(cmd)->s == sb);
   const uint32_t ioto_after_b = cmd->ioto.cursor;
   const uint32_t progs_after_b = cmd->ioto.programs;

   /* Re-dispatch A: root was already uploaded for A (same root_ptr since B's
    * root_descriptor_size <= A's uploaded_root_size) and non_push_generation is
    * unchanged -> exact MRU slot hit with zero Ioto growth. */
   hk_dispatch_m5_native(cmd, &f.cs, s, g4, wg64);
   CHECK(!vk_command_buffer_has_error(&cmd->vk));
   CHECK(hk_g17p_cs_cache_mru(cmd)->s == s);
   CHECK(hk_g17p_cs_cache_mru(cmd)->launch.program_va == pva_a);
   CHECK(cmd->ioto.cursor == ioto_after_b);
   CHECK(cmd->ioto.programs == progs_after_b);

   fixture_fini(&f);
}

static void
test_m5_cs_fast_slice_bypass_and_root_repatch(void)
{
   /* (a) Slice-bypass shader on single-die G17S: sets + push + set-0 DMA +
    *     indexed sampler heap. */
   {
      struct test_fixture f;
      fixture_init_chip(&f, AGX_CHIP_G17S);
      struct hk_cmd_buffer *cmd = &f.cmd;
      VkCommandBuffer cb = hk_cmd_buffer_to_handle(cmd);
      struct hk_descriptor_state *desc = &cmd->state.cs.descriptors;
      struct hk_shader *s = &f.cs_api->variants[0];

      s->info.agx3_uses_root = false;
      s->info.agx3_indexed_sampler_valid = true;
      s->info.agx3_root_uniform = 8;
      s->info.set_count = 2;
      s->root_descriptor_size = hk_root_descriptor_offset(push) + 32;
      s->b.info.agx3_root_uniform_usage_valid = true;
      s->b.info.agx3_main_uses_root_uniform = false;
      s->b.info.agx3_uniform_dma_count = 2;
      s->b.info.agx3_uniform_dma[0] = (struct agx3_uniform_dma_span){
         .source = AGX3_UNIFORM_DMA_POINTER,
         .pointer = s->info.agx3_root_uniform,
         .offset_B = hk_root_descriptor_offset(push),
         .dest = 32,
         .halfs = 8,
      };
      s->b.info.agx3_uniform_dma[1] = (struct agx3_uniform_dma_span){
         .source = AGX3_UNIFORM_DMA_POINTER,
         .pointer = s->info.agx3_root_uniform + 4,
         .offset_B = 32,
         .dest = 48,
         .halfs = 8,
      };

      const uint64_t db_base = UINT64_C(0x80000000);
      set_desc_buffer_offset(&f, 0, db_base, 0x100);
      set_desc_buffer_offset(&f, 1, db_base, 0x200);
      const uint32_t pc0[4] = {1, 2, 3, 4};
      hk_CmdPushConstants(cb, vk_pipeline_layout_to_handle(&f.pl),
                          VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc0), pc0);

      hk_CmdDispatchBase(cb, 0, 0, 0, 4, 1, 1);
      CHECK(!vk_command_buffer_has_error(&cmd->vk));
      struct hk_agx3_direct_dispatch_fast *fast = &cmd->g17p_cs_fast;
      CHECK(fast->valid);
      CHECK(fast->is_m5 && !fast->is_g18);
      CHECK(fast->push_bypass_ready);
      CHECK(fast->sets_slice_bypass);
      CHECK(fast->desc_rebind_ready);
      CHECK(fast->sets_slice_size_B == 24);
      CHECK(fast->weak_barrier_word == util_cpu_to_le32(0x60000160u));
      const uint64_t arm_push_va = fast->last_push_va;
      CHECK(arm_push_va != 0);

      /* Identical fast dispatch: zero uploader / zero Ioto traffic. */
      const uint32_t ioto0 = cmd->ioto.cursor;
      const uint32_t main0 = cmd->uploader.main.offset;
      const uint32_t root0 = cmd->uploader.root.offset;
      const uint8_t *cs0 = (const uint8_t *)f.cs.current;
      CHECK(hk_agx3_try_fast_direct_dispatch(cmd, 0, 0, 0, 4, 1, 1));
      CHECK((const uint8_t *)f.cs.current - cs0 == 40);
      CHECK(cmd->ioto.cursor == ioto0);
      CHECK(cmd->uploader.main.offset == main0);
      CHECK(cmd->uploader.root.offset == root0);

      /* Descriptor-buffer offset rebind only: 24 B sets slice, zero root,
       * byte-exact Ioto output. */
      set_desc_buffer_offset(&f, 0, db_base, 0x400);
      const uint32_t ioto_before = cmd->ioto.cursor;
      const uint32_t main_before = cmd->uploader.main.offset;
      const uint32_t root_before = cmd->uploader.root.offset;
      CHECK(hk_agx3_try_fast_direct_dispatch(cmd, 0, 0, 0, 4, 1, 1));
      CHECK(cmd->uploader.root.offset == root_before);
      CHECK(cmd->uploader.main.offset - align(main_before, 8) == 24);
      CHECK(fast->last_push_va == arm_push_va);
      const uint64_t sets_va1 = fast->last_root_ptr;
      const uint32_t ioto_off1 =
         (ioto_before + HK_IOTO_PROGRAM_ALIGNMENT - 1) &
         ~(HK_IOTO_PROGRAM_ALIGNMENT - 1);
      CHECK(fast->program_va == f.arena_va.addr + ioto_off1);
      const struct agx3_ioto_uniform_range expect_r1[4] = {
         {.start_halfs = 8, .size_halfs = 12, .address = sets_va1},
         {.start_halfs = 0,
          .size_halfs = 8,
          .address = f.dev.rodata.indexed_heap_pointers},
         {.start_halfs = 32, .size_halfs = 8, .address = arm_push_va},
         {.start_halfs = 48, .size_halfs = 8, .address = db_base + 0x400 + 32},
      };
      assert_m5_ioto_matches_fresh(&f, s, &f.linked, expect_r1, 4,
                                   fast->program_va, f.ioto_map + ioto_off1,
                                   fast->ioto_length, false);

      /* Push-only update after rebind preserves sets_va1 & rebound set-0. */
      const uint32_t pc1[4] = {11, 22, 33, 44};
      hk_CmdPushConstants(cb, vk_pipeline_layout_to_handle(&f.pl),
                          VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc1), pc1);
      const uint32_t ioto_before2 = cmd->ioto.cursor;
      const uint32_t main_before2 = cmd->uploader.main.offset;
      CHECK(hk_agx3_try_fast_direct_dispatch(cmd, 0, 0, 0, 4, 1, 1));
      CHECK(cmd->uploader.root.offset == root_before);
      CHECK(cmd->uploader.main.offset - align(main_before2, 4) == 16);
      CHECK(fast->last_root_ptr == sets_va1);
      const uint64_t push_va2 = fast->last_push_va;
      CHECK(push_va2 != arm_push_va);
      const uint32_t ioto_off2 =
         (ioto_before2 + HK_IOTO_PROGRAM_ALIGNMENT - 1) &
         ~(HK_IOTO_PROGRAM_ALIGNMENT - 1);
      const struct agx3_ioto_uniform_range expect_r2[4] = {
         {.start_halfs = 8, .size_halfs = 12, .address = sets_va1},
         {.start_halfs = 0,
          .size_halfs = 8,
          .address = f.dev.rodata.indexed_heap_pointers},
         {.start_halfs = 32, .size_halfs = 8, .address = push_va2},
         {.start_halfs = 48, .size_halfs = 8, .address = db_base + 0x400 + 32},
      };
      assert_m5_ioto_matches_fresh(&f, s, &f.linked, expect_r2, 4,
                                   fast->program_va, f.ioto_map + ioto_off2,
                                   fast->ioto_length, false);

      /* Simultaneous set rebind + push + grid change. */
      set_desc_buffer_offset(&f, 0, db_base, 0x700);
      const uint32_t pc2[4] = {55, 66, 77, 88};
      hk_CmdPushConstants(cb, vk_pipeline_layout_to_handle(&f.pl),
                          VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc2), pc2);
      const uint32_t ioto_before3 = cmd->ioto.cursor;
      CHECK(hk_agx3_try_fast_direct_dispatch(cmd, 0, 0, 0, 8, 1, 1));
      CHECK(fast->last_groups[0] == 8 && fast->last_global[0] == 512);
      const uint32_t ioto_off3 =
         (ioto_before3 + HK_IOTO_PROGRAM_ALIGNMENT - 1) &
         ~(HK_IOTO_PROGRAM_ALIGNMENT - 1);
      const struct agx3_ioto_uniform_range expect_r3[4] = {
         {.start_halfs = 8, .size_halfs = 12, .address = fast->last_root_ptr},
         {.start_halfs = 0,
          .size_halfs = 8,
          .address = f.dev.rodata.indexed_heap_pointers},
         {.start_halfs = 32, .size_halfs = 8, .address = fast->last_push_va},
         {.start_halfs = 48, .size_halfs = 8, .address = db_base + 0x700 + 32},
      };
      assert_m5_ioto_matches_fresh(&f, s, &f.linked, expect_r3, 4,
                                   fast->program_va, f.ioto_map + ioto_off3,
                                   fast->ioto_length, false);

      /* NULL set patches set-0 DMA range to AGX_ZERO_PAGE_ADDRESS. */
      desc->root.sets[0] = 0;
      desc->generation++;
      desc->non_push_generation++;
      const uint32_t ioto_before4 = cmd->ioto.cursor;
      CHECK(hk_agx3_try_fast_direct_dispatch(cmd, 0, 0, 0, 8, 1, 1));
      const uint32_t ioto_off4 =
         (ioto_before4 + HK_IOTO_PROGRAM_ALIGNMENT - 1) &
         ~(HK_IOTO_PROGRAM_ALIGNMENT - 1);
      const struct agx3_ioto_uniform_range expect_r4[4] = {
         {.start_halfs = 8, .size_halfs = 12, .address = fast->last_root_ptr},
         {.start_halfs = 0,
          .size_halfs = 8,
          .address = f.dev.rodata.indexed_heap_pointers},
         {.start_halfs = 32, .size_halfs = 8, .address = fast->last_push_va},
         {.start_halfs = 48, .size_halfs = 8, .address = AGX_ZERO_PAGE_ADDRESS},
      };
      assert_m5_ioto_matches_fresh(&f, s, &f.linked, expect_r4, 4,
                                   fast->program_va, f.ioto_map + ioto_off4,
                                   fast->ioto_length, false);

      /* Misaligned set declines atomically. */
      desc->root.sets[0] = db_base + 0x402;
      desc->generation++;
      desc->non_push_generation++;
      const uint32_t saved_ioto = cmd->ioto.cursor;
      const uint32_t saved_main = cmd->uploader.main.offset;
      const uint32_t saved_root = cmd->uploader.root.offset;
      const uint8_t *saved_cs = (const uint8_t *)f.cs.current;
      CHECK(!hk_agx3_try_fast_direct_dispatch(cmd, 0, 0, 0, 8, 1, 1));
      CHECK(cmd->ioto.cursor == saved_ioto);
      CHECK(cmd->uploader.main.offset == saved_main);
      CHECK(cmd->uploader.root.offset == saved_root);
      CHECK((const uint8_t *)f.cs.current == saved_cs);

      /* Ioto arena exhaustion declines atomically. */
      desc->root.sets[0] = db_base + 0x500;
      cmd->ioto.cursor = cmd->ioto.capacity - 16;
      const uint32_t saved_oom_ioto = cmd->ioto.cursor;
      CHECK(!hk_agx3_try_fast_direct_dispatch(cmd, 0, 0, 0, 8, 1, 1));
      CHECK(cmd->ioto.cursor == saved_oom_ioto);
      CHECK(cmd->uploader.main.offset == saved_main);
      CHECK(cmd->uploader.root.offset == saved_root);
      CHECK((const uint8_t *)f.cs.current == saved_cs);

      fixture_fini(&f);
   }

   /* (b) General-root shader: inline root repatch AND forced root_patch_ready
    *     fallback exercising M5 hk_m5_loader_emit() inside
    *     hk_agx3_fast_direct_dispatch_repatch_root(). */
   {
      struct test_fixture f;
      fixture_init_chip(&f, AGX_CHIP_G17S);
      struct hk_cmd_buffer *cmd = &f.cmd;
      VkCommandBuffer cb = hk_cmd_buffer_to_handle(cmd);
      struct hk_descriptor_state *desc = &cmd->state.cs.descriptors;
      struct hk_shader *s = &f.cs_api->variants[0];

      s->info.agx3_uses_root = true;
      s->info.agx3_root_uniform = 8;
      s->info.set_count = 1;
      s->root_descriptor_size = hk_root_descriptor_offset(push) + 32;
      s->b.info.agx3_root_uniform_usage_valid = true;
      s->b.info.agx3_main_uses_root_uniform = true;
      s->b.info.agx3_uniform_dma_count = 1;
      s->b.info.agx3_uniform_dma[0] = (struct agx3_uniform_dma_span){
         .source = AGX3_UNIFORM_DMA_POINTER,
         .pointer = s->info.agx3_root_uniform + 4,
         .offset_B = 16,
         .dest = 32,
         .halfs = 8,
      };

      const uint64_t db_base = UINT64_C(0x84000000);
      set_desc_buffer_offset(&f, 0, db_base, 0x100);
      const uint32_t pc0[4] = {1, 2, 3, 4};
      hk_CmdPushConstants(cb, vk_pipeline_layout_to_handle(&f.pl),
                          VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc0), pc0);

      hk_CmdDispatchBase(cb, 0, 0, 0, 4, 1, 1);
      CHECK(!vk_command_buffer_has_error(&cmd->vk));
      struct hk_agx3_direct_dispatch_fast *fast = &cmd->g17p_cs_fast;
      CHECK(fast->valid && fast->is_m5 && fast->root_patch_ready);

      /* Force the root_patch_ready fallback branch (cs_cache loader emit). */
      fast->root_inline_ioto = false;
      fast->push_bypass_ready = false;
      /* Disable the inline set path as well. The cached loader keeps
       * its own set ranges for the full-root fallback. */
      fast->set_reloc_count = 0;
      const uint32_t pc1[4] = {7, 8, 9, 10};
      hk_CmdPushConstants(cb, vk_pipeline_layout_to_handle(&f.pl),
                          VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc1), pc1);
      const uint32_t ioto_before = cmd->ioto.cursor;
      CHECK(hk_agx3_try_fast_direct_dispatch(cmd, 0, 0, 0, 4, 1, 1));
      const uint32_t ioto_off =
         (ioto_before + HK_IOTO_PROGRAM_ALIGNMENT - 1) &
         ~(HK_IOTO_PROGRAM_ALIGNMENT - 1);
      struct hk_g17p_compute_launch_cache *mru = hk_g17p_cs_cache_mru(cmd);
      CHECK(fast->program_va == f.arena_va.addr + ioto_off);
      CHECK(mru->valid && mru->launch.program_va == fast->program_va);
      const struct agx3_ioto_uniform_range expect_root[2] = {
         {.start_halfs = 8, .size_halfs = 8, .address = desc->uploaded_root.gpu},
         {.start_halfs = 32, .size_halfs = 8, .address = db_base + 0x100 + 16},
      };
      assert_m5_ioto_matches_fresh(&f, s, &f.linked, expect_root, 2,
                                   fast->program_va, f.ioto_map + ioto_off,
                                   mru->program_length, false);

      fixture_fini(&f);
   }

   /* (c) Grid-varying workgroup coalescing on M5: same reshaped local hits
    *     cs_fast; altered reshaped local declines so hk_cmd_buffer_m5_window_cs
    *     and hk_m5_compute_resources run on the full path. */
   {
      struct test_fixture f;
      fixture_init_chip(&f, AGX_CHIP_G17S);
      struct hk_cmd_buffer *cmd = &f.cmd;
      VkCommandBuffer cb = hk_cmd_buffer_to_handle(cmd);
      struct hk_shader *s = &f.cs_api->variants[0];

      s->info.agx3_uses_root = true;
      s->info.agx3_root_uniform = 8;
      s->info.set_count = 0;
      s->root_descriptor_size = hk_root_descriptor_offset(push) + 16;
      s->b.info.workgroup_size[0] = 8;
      s->b.info.workgroup_size[1] = 8;
      s->b.info.workgroup_size[2] = 1;
      s->info.agx3_root_reads =
         HK_ROOT_PROVEN_CS_NO_GROUP_COUNT | HK_ROOT_PROVEN_WG_COALESCE_SAFE;

      hk_CmdDispatchBase(cb, 0, 0, 0, 64, 64, 1);
      CHECK(!vk_command_buffer_has_error(&cmd->vk));
      struct hk_agx3_direct_dispatch_fast *fast = &cmd->g17p_cs_fast;
      CHECK(fast->valid && fast->is_m5 && fast->wg_coalesce_eligible);
      const uint32_t arm_threads =
         (uint32_t)fast->last_local[0] * fast->last_local[1] *
         fast->last_local[2];

      /* Stay below 1024 groups of 512 threads, then cross the threshold.
       * A changed local size must go through the full dispatch path. */
      CHECK(arm_threads == 256);
      CHECK(hk_agx3_try_fast_direct_dispatch(cmd, 0, 0, 0, 96, 64, 1));
      CHECK(fast->last_groups[0] == 96 && fast->last_groups[1] == 64);
      CHECK(!hk_agx3_try_fast_direct_dispatch(cmd, 0, 0, 0, 128, 64, 1));
      hk_CmdDispatchBase(cb, 0, 0, 0, 128, 64, 1);
      CHECK(!vk_command_buffer_has_error(&cmd->vk));
      CHECK(fast->valid && fast->last_local[0] == 64 &&
            fast->last_local[1] == 8 && fast->last_local[2] == 1);

      /* Enough workgroups to avoid splitting, too few to coalesce. */
      CHECK(!hk_agx3_try_fast_direct_dispatch(cmd, 0, 0, 0, 8, 8, 1));
      hk_CmdDispatchBase(cb, 0, 0, 0, 8, 8, 1);
      CHECK(!vk_command_buffer_has_error(&cmd->vk));
      CHECK(fast->valid);
      CHECK(fast->last_local[0] == 8 && fast->last_local[1] == 8 &&
            fast->last_local[2] == 1);

      fixture_fini(&f);
   }

   /* (d) Dual-die G17D: cs_fast weak_barrier_word carries memory-scope flush
    *     bit (0x60000170 vs single-die 0x60000160). */
   {
      struct test_fixture f;
      fixture_init_chip(&f, AGX_CHIP_G17D);
      struct hk_cmd_buffer *cmd = &f.cmd;
      VkCommandBuffer cb = hk_cmd_buffer_to_handle(cmd);
      struct hk_shader *s = &f.cs_api->variants[0];

      s->info.agx3_uses_root = true;
      s->info.agx3_root_uniform = 8;
      s->info.set_count = 0;
      s->root_descriptor_size = hk_root_descriptor_offset(push) + 16;

      hk_CmdDispatchBase(cb, 0, 0, 0, 4, 1, 1);
      CHECK(!vk_command_buffer_has_error(&cmd->vk));
      struct hk_agx3_direct_dispatch_fast *fast = &cmd->g17p_cs_fast;
      CHECK(fast->valid && fast->is_m5 && !fast->is_g18);
      CHECK(fast->weak_barrier_word == util_cpu_to_le32(0x60000170u));

      CHECK(hk_agx3_try_fast_direct_dispatch(cmd, 0, 0, 0, 8, 1, 1));
      uint32_t tail_word = 0;
      memcpy(&tail_word, (const uint8_t *)f.cs.current - 4, sizeof(tail_word));
      CHECK(tail_word == util_cpu_to_le32(0x60000170u));

      fixture_fini(&f);
   }
}

static void
test_m5_invalidation_soundness(void)
{
   struct test_fixture f;
   fixture_init_chip(&f, AGX_CHIP_G17S);
   struct hk_cmd_buffer *cmd = &f.cmd;
   VkCommandBuffer cb = hk_cmd_buffer_to_handle(cmd);
   struct hk_descriptor_state *desc = &cmd->state.cs.descriptors;
   struct hk_shader *s = &f.cs_api->variants[0];

   s->info.agx3_uses_root = false;
   s->info.agx3_root_uniform = 8;
   s->info.set_count = 1;
   s->root_descriptor_size = hk_root_descriptor_offset(push) + 16;
   s->b.info.agx3_root_uniform_usage_valid = true;
   s->b.info.agx3_main_uses_root_uniform = false;
   s->b.info.agx3_uniform_dma_count = 1;
   s->b.info.agx3_uniform_dma[0] = (struct agx3_uniform_dma_span){
      .source = AGX3_UNIFORM_DMA_POINTER,
      .pointer = s->info.agx3_root_uniform,
      .offset_B = hk_root_descriptor_offset(push),
      .dest = 32,
      .halfs = 8,
   };

   const uint64_t db_base = UINT64_C(0x88000000);
   set_desc_buffer_offset(&f, 0, db_base, 0x100);
   const uint32_t pc0[4] = {1, 2, 3, 4};
   hk_CmdPushConstants(cb, vk_pipeline_layout_to_handle(&f.pl),
                       VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc0), pc0);

   /* 1. hk_meta_begin() / hk_meta_end() with ZERO dispatches inside meta:
    *    mutating constant_data_addr and push constants and restoring via
    *    hk_meta_end() must invalidate cs_fast immediately so the next dispatch
    *    runs the full path and restores constant_data_addr. */
   hk_CmdDispatchBase(cb, 0, 0, 0, 4, 1, 1);
   CHECK(cmd->g17p_cs_fast.valid);

   struct hk_meta_save save;
   hk_meta_begin(cmd, &save, VK_PIPELINE_BIND_POINT_COMPUTE);
   desc->root.cs.constant_data_addr = UINT64_C(0xdeadbeef00);
   const uint32_t meta_pc[4] = {9, 9, 9, 9};
   hk_CmdPushConstants(cb, vk_pipeline_layout_to_handle(&f.pl),
                       VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(meta_pc),
                       meta_pc);
   hk_meta_end(cmd, &save, VK_PIPELINE_BIND_POINT_COMPUTE);

   CHECK(!cmd->g17p_cs_fast.valid);
   CHECK(!hk_agx3_try_fast_direct_dispatch(cmd, 0, 0, 0, 4, 1, 1));
   hk_CmdDispatchBase(cb, 0, 0, 0, 4, 1, 1);
   CHECK(!vk_command_buffer_has_error(&cmd->vk));
   CHECK(desc->root.cs.constant_data_addr == 0);
   CHECK(cmd->g17p_cs_fast.valid);

   /* 2. hk_CmdPipelineBarrier2 declines cs_fast, but hk_CmdDispatchBase still
    *    hits cs_cache (reusing program_va with zero Ioto growth) and re-arms
    *    cs_fast. */
   const uint64_t pva_before_bar = cmd->g17p_cs_fast.program_va;
   const uint32_t ioto_before_bar = cmd->ioto.cursor;
   const VkMemoryBarrier2 mem_bar = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
   };
   const VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &mem_bar,
   };
   hk_CmdPipelineBarrier2(cb, &dep);
   CHECK(!hk_agx3_try_fast_direct_dispatch(cmd, 0, 0, 0, 4, 1, 1));
   hk_CmdDispatchBase(cb, 0, 0, 0, 4, 1, 1);
   CHECK(!vk_command_buffer_has_error(&cmd->vk));
   CHECK(cmd->g17p_cs_fast.valid);
   CHECK(cmd->g17p_cs_fast.program_va == pva_before_bar);
   CHECK(cmd->ioto.cursor == ioto_before_bar);

   /* 3. hk_cmd_bind_compute_shader switch declines cs_fast and re-arms on B. */
   hk_cmd_bind_compute_shader(cmd, f.cs_api_b);
   CHECK(!hk_agx3_try_fast_direct_dispatch(cmd, 0, 0, 0, 4, 1, 1));
   hk_CmdDispatchBase(cb, 0, 0, 0, 4, 1, 1);
   CHECK(!vk_command_buffer_has_error(&cmd->vk));
   CHECK(cmd->g17p_cs_fast.valid && cmd->g17p_cs_fast.api_shader == f.cs_api_b);

   /* 4. hk_cmd_invalidate_compute_state clears both cs_fast and cs_cache. */
   hk_cmd_invalidate_compute_state(cmd);
   CHECK(!cmd->g17p_cs_fast.valid);
   CHECK(!hk_g17p_cs_cache_mru(cmd)->valid);

   fixture_fini(&f);
}

static void
test_m5_uncached_fallback_invalidates_stale_mru(void)
{
   struct test_fixture f;
   fixture_init_chip(&f, AGX_CHIP_G17S);
   struct hk_cmd_buffer *cmd = &f.cmd;
   VkCommandBuffer cb = hk_cmd_buffer_to_handle(cmd);
   struct hk_descriptor_state *desc = &cmd->state.cs.descriptors;
   struct hk_shader *s = &f.cs_api->variants[0];

   /* Root-dependent compute shader with push-constant uniform DMA. */
   s->info.agx3_uses_root = true;
   s->info.agx3_root_uniform = 8;
   s->info.set_count = 1;
   s->root_descriptor_size = hk_root_descriptor_offset(push) + 32;
   s->b.info.agx3_root_uniform_usage_valid = true;
   s->b.info.agx3_main_uses_root_uniform = true;
   s->b.info.agx3_uniform_dma_count = 1;
   s->b.info.agx3_uniform_dma[0] = (struct agx3_uniform_dma_span){
      .source = AGX3_UNIFORM_DMA_POINTER,
      .pointer = s->info.agx3_root_uniform,
      .offset_B = hk_root_descriptor_offset(push),
      .dest = 32,
      .halfs = 8,
   };

   set_desc_buffer_offset(&f, 0, UINT64_C(0x80000000), 0x100);
   const uint32_t pc0[4] = {0x11111111u, 0x22222222u, 0x33333333u, 0x44444444u};
   hk_CmdPushConstants(cb, vk_pipeline_layout_to_handle(&f.pl),
                       VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc0), pc0);
   const uint64_t np_gen = desc->non_push_generation;

   /* 1. Initial direct dispatch populates cs_cache with a short high-half
    *    LDIMM plan (root VA 0x60000040 has hi32 == 0 < 128) and arms cs_fast. */
   hk_CmdDispatchBase(cb, 0, 0, 0, 4, 1, 1);
   CHECK(!vk_command_buffer_has_error(&cmd->vk));
   struct hk_g17p_compute_launch_cache *mru = hk_g17p_cs_cache_mru(cmd);
   CHECK(mru->valid && mru->s == s && mru->linked == &f.linked);
   CHECK(cmd->g17p_cs_fast.valid && cmd->g17p_cs_fast.is_m5);
   const uint64_t root1 = desc->uploaded_root.gpu;
   const uint64_t pva1 = mru->launch.program_va;
   const void *orig_loader = mru->loader;
   CHECK((root1 >> 32) < 128u);
   CHECK(decode_cdm_launch_program_va(
            (const uint8_t *)f.cs.current -
            AGX3_G17P_NATIVE_COMPUTE_DISPATCH_SIZE) == pva1);

   /* 2. Change ONLY push data (keeping non_push_generation fixed), move the
    *    root uploader above (128 << 32) to force a relocation plan miss on the
    *    cached loader, and misalign dev.shader_base so hk_m5_loader_create()
    *    fails while hk_m5_generate_and_emit_fallback() still succeeds. */
   const uint32_t pc1[4] = {0x55555555u, 0x66666666u, 0x77777777u, 0x88888888u};
   hk_CmdPushConstants(cb, vk_pipeline_layout_to_handle(&f.pl),
                       VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc1), pc1);
   CHECK(desc->non_push_generation == np_gen);

   const uint64_t high_root_base = UINT64_C(0x8000000000);
   f.root_va.addr = high_root_base;
   f.root_cmd_bo.addr = high_root_base;
   cmd->uploader.root.base = high_root_base;

   const uint64_t saved_shader_base = f.dev.dev.shader_base;
   f.dev.dev.shader_base = saved_shader_base + 1u;

   const uint32_t ioto_before_2 = cmd->ioto.cursor;
   hk_CmdDispatchBase(cb, 0, 0, 0, 4, 1, 1);
   CHECK(!vk_command_buffer_has_error(&cmd->vk));
   /* Loader creation failed (no new entry in m5_compute_templates), fresh
    * fallback succeeded, and both the stale MRU and cs_fast must be invalid. */
   CHECK(f.linked.m5_compute_templates == orig_loader);
   CHECK(!hk_g17p_cs_cache_mru(cmd)->valid);
   CHECK(!cmd->g17p_cs_fast.valid);

   const uint64_t root2 = desc->uploaded_root.gpu;
   CHECK(root2 >= high_root_base && root2 != root1);
   CHECK(memcmp((const uint8_t *)desc->uploaded_root.cpu +
                   hk_root_descriptor_offset(push),
                pc1, sizeof(pc1)) == 0);
   const uint32_t ioto_off2 =
      (ioto_before_2 + HK_IOTO_PROGRAM_ALIGNMENT - 1) &
      ~(HK_IOTO_PROGRAM_ALIGNMENT - 1);
   const uint16_t len2 = (uint16_t)(cmd->ioto.cursor - ioto_off2);
   const uint64_t launch2_va = decode_cdm_launch_program_va(
      (const uint8_t *)f.cs.current - AGX3_G17P_NATIVE_COMPUTE_DISPATCH_SIZE);
   CHECK(launch2_va == f.arena_va.addr + ioto_off2);
   CHECK(launch2_va != pva1);
   const struct agx3_ioto_uniform_range expect_r2[2] = {
      {.start_halfs = 8, .size_halfs = 8, .address = root2},
      {.start_halfs = 32,
       .size_halfs = 8,
       .address = root2 + hk_root_descriptor_offset(push)},
   };
   assert_m5_ioto_matches_fresh(&f, s, &f.linked, expect_r2, 2, launch2_va,
                                f.ioto_map + ioto_off2, len2, false);

   /* 3. Unchanged repeat while loader creation still fails: must NOT reuse
    *    stale pva1 (which carried pc0); encoded VA and emitted Ioto bytes must
    *    match fresh composition for root2 (pc1). */
   const uint32_t ioto_before_3 = cmd->ioto.cursor;
   hk_CmdDispatchBase(cb, 0, 0, 0, 4, 1, 1);
   CHECK(!vk_command_buffer_has_error(&cmd->vk));
   CHECK(!hk_g17p_cs_cache_mru(cmd)->valid);
   CHECK(!cmd->g17p_cs_fast.valid);
   CHECK(desc->uploaded_root.gpu == root2);
   CHECK(memcmp((const uint8_t *)desc->uploaded_root.cpu +
                   hk_root_descriptor_offset(push),
                pc1, sizeof(pc1)) == 0);
   const uint32_t ioto_off3 =
      (ioto_before_3 + HK_IOTO_PROGRAM_ALIGNMENT - 1) &
      ~(HK_IOTO_PROGRAM_ALIGNMENT - 1);
   const uint16_t len3 = (uint16_t)(cmd->ioto.cursor - ioto_off3);
   const uint64_t launch3_va = decode_cdm_launch_program_va(
      (const uint8_t *)f.cs.current - AGX3_G17P_NATIVE_COMPUTE_DISPATCH_SIZE);
   CHECK(launch3_va == f.arena_va.addr + ioto_off3);
   CHECK(launch3_va != pva1);
   assert_m5_ioto_matches_fresh(&f, s, &f.linked, expect_r2, 2, launch3_va,
                                f.ioto_map + ioto_off3, len3, false);

   /* 4. Once loader creation recovers, an unchanged repeat builds a matching
    *    loader for root2, re-populates MRU, and arms cs_fast with the new
    *    program_va so the next fast hit reuses it rather than pva1. */
   f.dev.dev.shader_base = saved_shader_base;
   const uint32_t ioto_before_4 = cmd->ioto.cursor;
   hk_CmdDispatchBase(cb, 0, 0, 0, 4, 1, 1);
   CHECK(!vk_command_buffer_has_error(&cmd->vk));
   CHECK(f.linked.m5_compute_templates != orig_loader);
   mru = hk_g17p_cs_cache_mru(cmd);
   CHECK(mru->valid && mru->root_ptr == root2);
   const uint32_t ioto_off4 =
      (ioto_before_4 + HK_IOTO_PROGRAM_ALIGNMENT - 1) &
      ~(HK_IOTO_PROGRAM_ALIGNMENT - 1);
   const uint16_t len4 = (uint16_t)(cmd->ioto.cursor - ioto_off4);
   const uint64_t launch4_va = decode_cdm_launch_program_va(
      (const uint8_t *)f.cs.current - AGX3_G17P_NATIVE_COMPUTE_DISPATCH_SIZE);
   CHECK(launch4_va == f.arena_va.addr + ioto_off4);
   CHECK(launch4_va != pva1);
   CHECK(cmd->g17p_cs_fast.valid && cmd->g17p_cs_fast.program_va == launch4_va);
   assert_m5_ioto_matches_fresh(&f, s, &f.linked, expect_r2, 2, launch4_va,
                                f.ioto_map + ioto_off4, len4, false);

   const uint32_t ioto_before_5 = cmd->ioto.cursor;
   CHECK(hk_agx3_try_fast_direct_dispatch(cmd, 0, 0, 0, 4, 1, 1));
   CHECK(cmd->ioto.cursor == ioto_before_5);
   CHECK(decode_cdm_launch_program_va(
            (const uint8_t *)f.cs.current -
            AGX3_G17P_NATIVE_COMPUTE_DISPATCH_SIZE) == launch4_va);

   /* Replay through the public entry point after recovery. No launch may
    * resurrect the original program or allocate new uniform storage. */
   const uint32_t main_offset = cmd->uploader.main.offset;
   const uint32_t root_offset = cmd->uploader.root.offset;
   const uint32_t programs = cmd->ioto.programs;
   for (unsigned i = 0; i < 512; ++i) {
      const uint8_t *before = (const uint8_t *)f.cs.current;
      hk_CmdDispatchBase(cb, 0, 0, 0, 4, 1, 1);
      CHECK(!vk_command_buffer_has_error(&cmd->vk));
      const uint8_t *end = (const uint8_t *)f.cs.current;
      CHECK(end - before == 40);
      CHECK(decode_cdm_launch_program_va(
               end - AGX3_G17P_NATIVE_COMPUTE_DISPATCH_SIZE) == launch4_va);
      mru = hk_g17p_cs_cache_mru(cmd);
      CHECK(mru->valid && mru->root_ptr == root2);
      CHECK(mru->launch.program_va == launch4_va);
      CHECK(cmd->g17p_cs_fast.valid && cmd->g17p_cs_fast.program_va == launch4_va);
      CHECK(cmd->ioto.cursor == ioto_before_5 && cmd->ioto.programs == programs);
      CHECK(cmd->uploader.main.offset == main_offset);
      CHECK(cmd->uploader.root.offset == root_offset);
   }

   fixture_fini(&f);
}

static void
test_m5_precomp_template_cache(void)
{
   const enum agx_chip chips[] = {AGX_CHIP_G17S, AGX_CHIP_G17D};
   for (unsigned c = 0; c < ARRAY_SIZE(chips); ++c) {
      const enum agx_chip chip = chips[c];
      const uint32_t expected_barrier =
         util_cpu_to_le32(chip == AGX_CHIP_G17D ? 0x60000170u : 0x60000160u);
      struct test_fixture f;
      fixture_init_chip(&f, chip);
      struct hk_cmd_buffer *cmd = &f.cmd;
      struct hk_device *dev = &f.dev;

      struct agx_bo prog_bo = {
         .dev = &dev->dev,
         .size = 4096,
         .refcnt = 64,
      };
      struct agx_precompiled_shader prog_plain = {
         .bo = &prog_bo,
         .ptr = dev->dev.shader_base + 0x60000,
         .entry_offset = 0,
         .info =
            {
               .main_size = 64,
               .nr_gprs = 8,
               .agx3_staging_known = true,
               .agx3_staging_halfs = 4,
            },
         .b.workgroup = {32, 1, 1},
      };
      struct agx_precompiled_shader prog_rodata = prog_plain;
      prog_rodata.ptr = dev->dev.shader_base + 0x61000;
      prog_rodata.rodata_offset = 0x100;
      prog_rodata.info.rodata.base_uniform = 24;
      prog_rodata.info.rodata.size_16 = 4;

      dev->bg_eot.precomp[LIBAGX_WRITE_U32S] = &prog_plain;
      dev->bg_eot.precomp[LIBAGX_COPY_UINT4] = &prog_rodata;

      CHECK(dev->g17p_compute_program_cache.m5_templates[LIBAGX_WRITE_U32S] ==
            NULL);
      CHECK(dev->g17p_compute_program_cache.m5_templates[LIBAGX_COPY_UINT4] ==
            NULL);

      /* Plain precomp: 1st call builds template, 2nd call reuses exact same
       * template pointer and passes AGX_DBG_VERIFY. */
      const uint32_t args1[4] = {0x11111111u, 0x22222222u, 0x33333333u, 1u};
      const uint32_t ioto0 = cmd->ioto.cursor;
      const uint32_t main0 = cmd->uploader.main.offset;
      hk_dispatch_precomp_m5(cmd, agx_1d(32), AGX_BARRIER_NONE,
                             LIBAGX_WRITE_U32S, args1, sizeof(args1));
      CHECK(!vk_command_buffer_has_error(&cmd->vk));
      void *tmpl_plain =
         dev->g17p_compute_program_cache.m5_templates[LIBAGX_WRITE_U32S];
      CHECK(tmpl_plain != NULL);
      uint32_t tail_word = 0;
      memcpy(&tail_word, (const uint8_t *)f.cs.current - 4, sizeof(tail_word));
      CHECK(tail_word == expected_barrier);

      const uint32_t ioto_off1 =
         (ioto0 + HK_IOTO_PROGRAM_ALIGNMENT - 1) &
         ~(HK_IOTO_PROGRAM_ALIGNMENT - 1);
      const uint16_t len1 = (uint16_t)(cmd->ioto.cursor - ioto_off1);
      const uint64_t arg1_va = f.main_va.addr + align(main0, 4);
      const struct agx3_ioto_uniform_range pr1[1] = {{
         .start_halfs = AGX_ABI_AGX3_PRECOMP_ARG_HALFS,
         .size_halfs = 8,
         .address = arg1_va,
      }};
      const struct agx3_g17p_graphics_program_desc pdesc1 = {
         .program_va = f.arena_va.addr + ioto_off1,
         .shader_va = prog_plain.ptr,
         .uniform_ranges = pr1,
         .uniform_range_count = 1,
         .shader_binary_size = prog_plain.info.main_size,
         .nr_gprs = prog_plain.info.nr_gprs,
         .compiler_d_valid = true,
         .compiler_d = prog_plain.info.agx3_staging_halfs * 2u,
         .usc_clusters = dev->dev.params.num_clusters_total,
      };
      struct agx3_g17p_graphics_program *fresh = calloc(1, sizeof(*fresh));
      CHECK(fresh != NULL);
      CHECK(agx3_g17g_compute_program_generate(chip, &pdesc1, fresh));
      CHECK(fresh->length == len1);
      CHECK(memcmp(fresh->bytes, f.ioto_map + ioto_off1, len1) == 0);

      dev->dev.debug = AGX_DBG_VERIFY;
      const uint32_t args2[4] = {0x44444444u, 0x55555555u, 0x66666666u, 2u};
      const uint32_t ioto1 = cmd->ioto.cursor;
      const uint32_t main1 = cmd->uploader.main.offset;
      hk_dispatch_precomp_m5(cmd, agx_1d(64), AGX_BARRIER_NONE,
                             LIBAGX_WRITE_U32S, args2, sizeof(args2));
      dev->dev.debug = 0;
      CHECK(!vk_command_buffer_has_error(&cmd->vk));
      CHECK(dev->g17p_compute_program_cache.m5_templates[LIBAGX_WRITE_U32S] ==
            tmpl_plain);
      const uint32_t ioto_off2 =
         (ioto1 + HK_IOTO_PROGRAM_ALIGNMENT - 1) &
         ~(HK_IOTO_PROGRAM_ALIGNMENT - 1);
      const uint16_t len2 = (uint16_t)(cmd->ioto.cursor - ioto_off2);
      const struct agx3_ioto_uniform_range pr2[1] = {{
         .start_halfs = AGX_ABI_AGX3_PRECOMP_ARG_HALFS,
         .size_halfs = 8,
         .address = f.main_va.addr + align(main1, 4),
      }};
      struct agx3_g17p_graphics_program_desc pdesc2 = pdesc1;
      pdesc2.program_va = f.arena_va.addr + ioto_off2;
      pdesc2.uniform_ranges = pr2;
      CHECK(agx3_g17g_compute_program_generate(chip, &pdesc2, fresh));
      CHECK(fresh->length == len2);
      CHECK(memcmp(fresh->bytes, f.ioto_map + ioto_off2, len2) == 0);

      /* Precomp with rodata: 2 ranges (args + rodata), template reused across
       * calls and verified byte-for-byte. */
      const uint32_t ioto2 = cmd->ioto.cursor;
      const uint32_t main2 = cmd->uploader.main.offset;
      hk_dispatch_precomp_m5(cmd, agx_1d(32), AGX_BARRIER_NONE,
                             LIBAGX_COPY_UINT4, args1, sizeof(args1));
      CHECK(!vk_command_buffer_has_error(&cmd->vk));
      void *tmpl_rodata =
         dev->g17p_compute_program_cache.m5_templates[LIBAGX_COPY_UINT4];
      CHECK(tmpl_rodata != NULL);
      const uint32_t ioto_off3 =
         (ioto2 + HK_IOTO_PROGRAM_ALIGNMENT - 1) &
         ~(HK_IOTO_PROGRAM_ALIGNMENT - 1);
      const uint16_t len3 = (uint16_t)(cmd->ioto.cursor - ioto_off3);
      const struct agx3_ioto_uniform_range pr3[2] = {
         {.start_halfs = AGX_ABI_AGX3_PRECOMP_ARG_HALFS,
          .size_halfs = 8,
          .address = f.main_va.addr + align(main2, 4)},
         {.start_halfs = 24,
          .size_halfs = 4,
          .address = prog_rodata.ptr + prog_rodata.rodata_offset},
      };
      const struct agx3_g17p_graphics_program_desc pdesc3 = {
         .program_va = f.arena_va.addr + ioto_off3,
         .shader_va = prog_rodata.ptr,
         .uniform_ranges = pr3,
         .uniform_range_count = 2,
         .shader_binary_size = prog_rodata.info.main_size,
         .nr_gprs = prog_rodata.info.nr_gprs,
         .compiler_d_valid = true,
         .compiler_d = prog_rodata.info.agx3_staging_halfs * 2u,
         .usc_clusters = dev->dev.params.num_clusters_total,
      };
      CHECK(agx3_g17g_compute_program_generate(chip, &pdesc3, fresh));
      CHECK(fresh->length == len3);
      CHECK(memcmp(fresh->bytes, f.ioto_map + ioto_off3, len3) == 0);

      dev->dev.debug = AGX_DBG_VERIFY;
      hk_dispatch_precomp_m5(cmd, agx_1d(64), AGX_BARRIER_NONE,
                             LIBAGX_COPY_UINT4, args2, sizeof(args2));
      dev->dev.debug = 0;
      CHECK(!vk_command_buffer_has_error(&cmd->vk));
      CHECK(dev->g17p_compute_program_cache.m5_templates[LIBAGX_COPY_UINT4] ==
            tmpl_rodata);

      /* Teardown frees all cached M5 precomp templates. */
      hk_g17p_compute_program_cache_finish(dev);
      CHECK(dev->g17p_compute_program_cache.m5_templates[LIBAGX_WRITE_U32S] ==
            NULL);
      CHECK(dev->g17p_compute_program_cache.m5_templates[LIBAGX_COPY_UINT4] ==
            NULL);

      free(fresh);
      fixture_fini(&f);
   }
}

int
main(void)
{
   test_m5_cs_cache_hit_repatch_and_mru();
   test_m5_cs_fast_slice_bypass_and_root_repatch();
   test_m5_invalidation_soundness();
   test_m5_uncached_fallback_invalidates_stale_mru();
   test_m5_precomp_template_cache();
   return 0;
}
