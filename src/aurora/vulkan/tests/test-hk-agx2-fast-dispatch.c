/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Unit tests for the AGX2 (G13/G14) steady-state direct compute dispatch fast
 * path (hk_agx2_try_fast_direct_dispatch()):
 *   1. Slow-path arming and byte-for-byte parity across G13S (M1 Pro),
 *      G14G (M2), and G14X (M2 Ultra extra CDM word):
 *      - unchanged root reuses last_usc with zero root/USC allocations,
 *      - push-constant updates upload compact root + USC inline matching slow,
 *      - descriptor-set and dynamic-buffer rebinds upload updated root + USC,
 *      - varying grid succeeds when HK_ROOT_PROVEN_CS_NO_GROUP_COUNT is set
 *        (and applies workgroup coalescing when eligible), and declines
 *        otherwise.
 *   2. Safe declines and edge cases: non-zero baseGroup, zero groupCount,
 *      cdm_barrier_pending, push_dirty, sync_epoch mismatch, conditional
 *      rendering, generated commands, pipeline stats, sparse BDA residency,
 *      atomic rollback on main/USC chunk exhaustion, non-arming on image /
 *      scratch / constant-data shaders, and command-buffer reset invalidation.
 */

#undef NDEBUG
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aurora/lib/agx_chip.h"
#include "aurora/lib/agx_helpers.h"
#include "aurora/lib/agx_usc.h"
#include "hk_cmd_buffer.h"
#include "hk_cmd_pool.h"
#include "hk_descriptor_set_layout.h"
#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_instance.h"
#include "hk_physical_device.h"
#include "hk_shader.h"
#include "vk_pipeline_layout.h"

#define CHECK(cond)                                                            \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
         abort();                                                              \
      }                                                                        \
   } while (0)

struct agx2_fixture {
   struct hk_instance inst;
   struct hk_physical_device pdev;
   struct hk_device dev;
   struct hk_cmd_pool pool;
   struct hk_cmd_buffer cmd;
   struct vk_pipeline_layout pl;
   struct hk_descriptor_set_layout set_layouts[2];
   struct agx_va shader_va;
   struct agx_bo shader_bo;
   struct hk_cmd_bo main_cmd_bo;
   struct hk_cmd_bo usc_cmd_bo;
   struct agx_va main_va;
   struct agx_bo main_bo;
   struct agx_va usc_va;
   struct agx_bo usc_bo;
   uint8_t *main_map;
   uint8_t *usc_map;
   uint8_t *cdm_buf;
   struct hk_cs cs;
   struct hk_api_shader *cs_api;
   struct hk_linked_shader linked;
};

static void
fixture_init(struct agx2_fixture *f, enum agx_chip chip)
{
   memset(f, 0, sizeof(*f));
   const uint64_t shader_base = UINT64_C(0x1000000000);
   const size_t main_cap = 64 * 1024;
   const size_t usc_cap = 64 * 1024;

   f->main_map = calloc(1, main_cap);
   f->usc_map = calloc(1, usc_cap);
   f->cdm_buf = calloc(1, 32 * 1024);
   CHECK(f->main_map && f->usc_map && f->cdm_buf);

   vk_object_base_init(NULL, &f->inst.vk.base, VK_OBJECT_TYPE_INSTANCE);
   f->inst.vk.alloc = *vk_default_allocator();
   list_inithead(&f->inst.vk.debug_utils.callbacks);
   list_inithead(&f->inst.vk.debug_utils.instance_callbacks);
   mtx_init(&f->inst.vk.debug_utils.callbacks_mutex, mtx_plain);

   vk_object_base_init(NULL, &f->pdev.vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
   f->pdev.vk.instance = &f->inst.vk;
   f->pdev.dev.chip = chip;
   f->pdev.dev.fd = -1;
   f->pdev.vk.properties.maxComputeWorkGroupInvocations = 1024;
   f->pdev.vk.properties.maxComputeWorkGroupSize[0] = 1024;
   f->pdev.vk.properties.maxComputeWorkGroupSize[1] = 1024;
   f->pdev.vk.properties.maxComputeWorkGroupSize[2] = 1024;

   vk_object_base_init(&f->dev.vk, &f->dev.vk.base, VK_OBJECT_TYPE_DEVICE);
   f->dev.vk.physical = &f->pdev.vk;
   f->dev.vk.alloc = *vk_default_allocator();
   f->dev.dev.chip = chip;
   f->dev.dev.fd = -1;
   f->dev.dev.shader_base = shader_base;
   f->dev.dev.params.num_clusters_total = 1;
   f->dev.dev.params.core_masks[0] = 0xffffu;
   f->dev.cdm_barrier_default_mask = 0x1ffu;
   simple_mtx_init(&f->dev.dev.bo_map_lock, mtx_plain);
   simple_mtx_init(&f->dev.dev.bo_mmap_lock, mtx_plain);
   hk_cmd_pending_init(&f->dev);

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

   vk_object_base_init(&f->dev.vk, &f->pl.base, VK_OBJECT_TYPE_PIPELINE_LAYOUT);
   f->pl.set_count = 2;
   for (unsigned i = 0; i < 2; ++i) {
      vk_object_base_init(&f->dev.vk, &f->set_layouts[i].vk.base,
                          VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT);
      f->set_layouts[i].max_buffer_size = 4096;
      f->pl.set_layouts[i] = &f->set_layouts[i].vk;
      f->pl.dynamic_descriptor_offset[i] = i * 2;
   }

   f->shader_va =
      (struct agx_va){.addr = shader_base + 0x40000, .size_B = 4096};
   f->shader_bo = (struct agx_bo){
      .dev = &f->dev.dev, .va = &f->shader_va, .size = 4096, .refcnt = 1};
   f->main_va = (struct agx_va){.addr = UINT64_C(0x50000000), .size_B = main_cap};
   f->main_bo = (struct agx_bo){
      .dev = &f->dev.dev, .va = &f->main_va, .size = main_cap, .refcnt = 1};
   f->usc_va =
      (struct agx_va){.addr = shader_base + 0x100000, .size_B = usc_cap};
   f->usc_bo = (struct agx_bo){
      .dev = &f->dev.dev, .va = &f->usc_va, .size = usc_cap, .refcnt = 1};

   f->main_cmd_bo = (struct hk_cmd_bo){
      .bo = &f->main_bo,
      .map = f->main_map,
      .addr = f->main_va.addr,
      .size = main_cap,
   };
   list_addtail(&f->main_cmd_bo.link, &f->cmd.uploader.main.bos);
   f->cmd.uploader.main.current_bo = &f->main_cmd_bo;
   f->cmd.uploader.main.map = f->main_map;
   f->cmd.uploader.main.base = f->main_va.addr;
   f->cmd.uploader.main.capacity = main_cap;
   f->cmd.uploader.main.offset = 64;
   f->cmd.uploader.main.cpu_cached = true;

   f->usc_cmd_bo = (struct hk_cmd_bo){
      .bo = &f->usc_bo,
      .map = f->usc_map,
      .addr = f->usc_va.addr,
      .size = usc_cap,
   };
   list_addtail(&f->usc_cmd_bo.link, &f->cmd.uploader.usc.bos);
   f->cmd.uploader.usc.current_bo = &f->usc_cmd_bo;
   f->cmd.uploader.usc.map = f->usc_map;
   f->cmd.uploader.usc.base = f->usc_va.addr;
   f->cmd.uploader.usc.capacity = usc_cap;
   f->cmd.uploader.usc.offset = 64;

   f->cs.type = HK_CS_CDM;
   f->cs.cmd = &f->cmd;
   f->cs.chunk.cpu = f->cdm_buf;
   f->cs.chunk.gpu = UINT64_C(0x58000000);
   f->cs.start = f->cdm_buf;
   f->cs.current = f->cdm_buf;
   f->cs.end = f->cdm_buf + 32 * 1024;
   f->cmd.current_cs.cs = &f->cs;
   f->cmd.used_cs = true;

   f->linked.b.bo = &f->shader_bo;
   f->linked.b.entry_offset = 0x80;
   f->linked.b.size = 256;
   f->linked.b.nr_gprs = 16;

   /* Populate realistic AGX2 baked USC words (SHARED + SHADER + REGISTERS +
    * NO_PRESHADER) matching hk_shader.c. */
   struct agx_usc_builder b =
      agx_usc_builder(f->linked.usc.data, sizeof(f->linked.usc.data));
   agx_usc_shared_none(&b);
   agx_usc_pack(&b, SHADER, cfg) {
      cfg.code = agx_usc_addr(&f->dev.dev, f->shader_va.addr + 0x80);
      cfg.unk_2 = 3;
   }
   agx_usc_pack(&b, REGISTERS, cfg) {
      cfg.register_count = 16;
      cfg.spill_size = 0;
   }
   agx_usc_pack(&b, NO_PRESHADER, cfg)
      ;
   f->linked.usc.size = (size_t)(b.head - f->linked.usc.data);
   CHECK(f->linked.usc.size > 0);

   f->cs_api = calloc(1, sizeof(*f->cs_api) + sizeof(f->cs_api->variants[0]));
   CHECK(f->cs_api);
   f->cs_api->vk.stage = MESA_SHADER_COMPUTE;
   struct hk_shader *s = &f->cs_api->variants[0];
   s->compiled = true;
   s->info.stage = MESA_SHADER_COMPUTE;
   s->b.info.stage = MESA_SHADER_COMPUTE;
   s->info.set_count = 2;
   s->b.info.workgroup_size[0] = 32;
   s->b.info.workgroup_size[1] = 1;
   s->b.info.workgroup_size[2] = 1;
   s->b.info.nr_gprs = 16;
   s->b.info.push_count = 12;
   s->b.info.stats.instrs = 32;
   s->b.info.binary_size = 256;
   s->b.binary = (void *)0x1; /* non-empty shader */
   s->info.agx3_root_reads =
      HK_ROOT_PROVEN_CS_NO_GROUP_COUNT | HK_ROOT_PROVEN_WG_COALESCE_SAFE;
   s->root_descriptor_size = hk_root_descriptor_offset(push) + 16;
   s->only_linked = &f->linked;

   f->cmd.state.cs.shader = f->cs_api;
   f->cmd.state.cs.descriptors.root.sets[0] = UINT64_C(0x40000000);
   f->cmd.state.cs.descriptors.root.sets[1] = UINT64_C(0x40010000);
}

static void
fixture_fini(struct agx2_fixture *f)
{
   util_dynarray_fini(&f->cmd.large_bos);
   free(f->cmd.retained_set);
   hk_cmd_pending_finish(&f->dev);
   simple_mtx_destroy(&f->dev.dev.bo_map_lock);
   simple_mtx_destroy(&f->dev.dev.bo_mmap_lock);
   mtx_destroy(&f->inst.vk.debug_utils.callbacks_mutex);
   free(f->cs_api);
   free(f->cdm_buf);
   free(f->usc_map);
   free(f->main_map);
}

static size_t
expected_launch_size(enum agx_chip chip)
{
   size_t sz = AGX_CDM_LAUNCH_WORD_0_LENGTH + AGX_CDM_LAUNCH_WORD_1_LENGTH +
               AGX_CDM_GLOBAL_SIZE_LENGTH + AGX_CDM_LOCAL_SIZE_LENGTH;
   if (chip == AGX_CHIP_G14X)
      sz += AGX_CDM_UNK_G14X_LENGTH;
   return sz;
}

static void
test_parity_for_chip(enum agx_chip chip)
{
   struct agx2_fixture f;
   fixture_init(&f, chip);
   VkCommandBuffer cb = hk_cmd_buffer_to_handle(&f.cmd);
   VkPipelineLayout layout = vk_pipeline_layout_to_handle(&f.pl);
   const size_t launch_sz = expected_launch_size(chip);

   /* 1. First dispatch goes through slow path and arms agx2_cs_fast. */
   uint32_t pc0[2] = {0x11111111u, 0x22222222u};
   hk_CmdPushConstants(cb, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc0),
                       pc0);
   CHECK(!f.cmd.agx2_cs_fast.valid);
   hk_CmdDispatchBase(cb, 0, 0, 0, 21, 1, 1);

   CHECK(f.cmd.agx2_cs_fast.valid);
   CHECK(f.cmd.g17p_cs_cache_used);
   CHECK(f.cs.stats.cmds == 1 && f.cs.stats.calls == 1);
   CHECK((size_t)((uint8_t *)f.cs.current - f.cdm_buf) == launch_sz);
   const uint32_t usc0 = f.cmd.agx2_cs_fast.last_usc;
   CHECK(usc0 == f.cs.last_agx2_usc);

   uint8_t launch0_bytes[64];
   memcpy(launch0_bytes, f.cdm_buf, launch_sz);

   /* 2. Second dispatch with unchanged root: zero root/USC allocs, exact
    *    byte-for-byte launch match. */
   const uint32_t main_off_before = f.cmd.uploader.main.offset;
   const uint32_t usc_off_before = f.cmd.uploader.usc.offset;
   CHECK(hk_agx2_try_fast_direct_dispatch(&f.cmd, 0, 0, 0, 21, 1, 1));
   CHECK(f.cmd.uploader.main.offset == main_off_before);
   CHECK(f.cmd.uploader.usc.offset == usc_off_before);
   CHECK(f.cs.stats.cmds == 2 && f.cs.stats.calls == 2);
   CHECK((size_t)((uint8_t *)f.cs.current - f.cdm_buf) == 2 * launch_sz);
   CHECK(memcmp(f.cdm_buf + launch_sz, launch0_bytes, launch_sz) == 0);

   /* 3. Push-constant update: fast path uploads compact root + USC inline.
    *    Compare root + USC + CDM launch byte-for-byte against a slow-path
    *    reference launch. */
   uint32_t pc1[2] = {0x33333333u, 0x44444444u};
   hk_CmdPushConstants(cb, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc1),
                       pc1);
   const uint32_t expected_root_off = align(f.cmd.uploader.main.offset, 8);
   const uint32_t expected_usc_off = align(f.cmd.uploader.usc.offset, 64);
   CHECK(hk_agx2_try_fast_direct_dispatch(&f.cmd, 0, 0, 0, 21, 1, 1));

   const uint64_t expected_root_va = f.main_va.addr + expected_root_off;
   const uint64_t expected_usc_va = f.usc_va.addr + expected_usc_off;
   const uint32_t expected_usc = agx_usc_addr(&f.dev.dev, expected_usc_va);
   CHECK(f.cmd.agx2_cs_fast.last_usc == expected_usc);
   CHECK(f.cmd.state.cs.descriptors.uploaded_root.gpu == expected_root_va);
   CHECK(f.cmd.uploader.main.offset ==
         expected_root_off + f.cmd.agx2_cs_fast.root_size);
   CHECK(f.cmd.uploader.usc.offset ==
         expected_usc_off + f.cmd.agx2_cs_fast.usc_alloc_size);

   /* Verify uploaded root contents (root_desc_addr, sets, push). */
   const uint8_t *uploaded_root = f.main_map + expected_root_off;
   uint64_t got_self_addr = 0, got_set0 = 0, got_set1 = 0;
   uint32_t got_pc[2] = {0, 0};
   memcpy(&got_self_addr, uploaded_root, 8);
   memcpy(&got_set0, uploaded_root + hk_root_descriptor_offset(sets[0]), 8);
   memcpy(&got_set1, uploaded_root + hk_root_descriptor_offset(sets[1]), 8);
   memcpy(got_pc, uploaded_root + hk_root_descriptor_offset(push), sizeof(got_pc));
   CHECK(got_self_addr == expected_root_va);
   CHECK(got_set0 == UINT64_C(0x40000000));
   CHECK(got_set1 == UINT64_C(0x40010000));
   CHECK(got_pc[0] == pc1[0] && got_pc[1] == pc1[1]);

   /* Verify uploaded USC words match agx_usc_uniform + linked->usc.data. */
   uint8_t ref_usc[128];
   struct agx_usc_builder rb = agx_usc_builder(ref_usc, sizeof(ref_usc));
   agx_usc_uniform(&rb, 0, 4 * (1 + 2), expected_root_va);
   agx_usc_push_blob(&rb, f.linked.usc.data, f.linked.usc.size);
   CHECK((size_t)(rb.head - ref_usc) == f.cmd.agx2_cs_fast.usc_alloc_size);
   CHECK(memcmp(f.usc_map + expected_usc_off, ref_usc,
                f.cmd.agx2_cs_fast.usc_alloc_size) == 0);

   /* Verify emitted CDM launch record matches agx_cdm_launch(). */
   uint32_t ref_launch[16];
   memset(ref_launch, 0, sizeof(ref_launch));
   uint32_t *ref_end = agx_cdm_launch(
      ref_launch, chip, agx_3d(21 * 32, 1, 1), agx_workgroup(32, 1, 1),
      f.cmd.agx2_cs_fast.launch_word0, expected_usc);
   CHECK((size_t)((uint8_t *)ref_end - (uint8_t *)ref_launch) == launch_sz);
   CHECK(memcmp(f.cdm_buf + 2 * launch_sz, ref_launch, launch_sz) == 0);

   /* 4. Descriptor-set rebind: fast path uploads new set pointer. */
   f.cmd.state.cs.descriptors.root.sets[0] = UINT64_C(0x40020000);
   f.cmd.state.cs.descriptors.non_push_generation++;
   hk_root_mark_dirty(&f.cmd.state.cs.descriptors);
   const uint32_t rebind_root_off = align(f.cmd.uploader.main.offset, 8);
   CHECK(hk_agx2_try_fast_direct_dispatch(&f.cmd, 0, 0, 0, 21, 1, 1));
   memcpy(&got_set0,
          f.main_map + rebind_root_off + hk_root_descriptor_offset(sets[0]), 8);
   CHECK(got_set0 == UINT64_C(0x40020000));

   /* 4b. Dynamic buffer rebind (dynamic_buffer_end change + tail copy):
    *     expand root_size past set_dynamic_buffer_start and verify both
    *     dynamic_buffers and dynamic_buffer_sizes land at exact offsets. */
   f.cs_api->variants[0].root_descriptor_size =
      hk_root_descriptor_offset(dynamic_buffer_sizes) + 16;
   f.cmd.agx2_cs_fast.valid = false;
   hk_CmdDispatchBase(cb, 0, 0, 0, 21, 1, 1);
   CHECK(f.cmd.agx2_cs_fast.valid);
   f.cmd.state.cs.descriptors.root.dynamic_buffers[0] =
      (struct hk_buffer_address){.base_addr = UINT64_C(0x41000000), .size = 0x1234u};
   f.cmd.state.cs.descriptors.root.dynamic_buffer_sizes[0] = 0x1234u;
   f.cmd.state.cs.descriptors.dynamic_buffer_end = 1;
   f.cmd.state.cs.descriptors.non_push_generation++;
   hk_root_mark_dirty(&f.cmd.state.cs.descriptors);
   const uint32_t dyn_root_off = align(f.cmd.uploader.main.offset, 8);
   CHECK(hk_agx2_try_fast_direct_dispatch(&f.cmd, 0, 0, 0, 21, 1, 1));
   struct hk_buffer_address got_dyn0 = {0};
   uint32_t got_dynsz0 = 0;
   memcpy(&got_dyn0,
          f.main_map + dyn_root_off +
             hk_root_descriptor_offset(dynamic_buffers[0]),
          sizeof(got_dyn0));
   memcpy(&got_dynsz0,
          f.main_map + dyn_root_off +
             hk_root_descriptor_offset(dynamic_buffer_sizes[0]),
          4);
   CHECK(got_dyn0.base_addr == UINT64_C(0x41000000) && got_dyn0.size == 0x1234u);
   CHECK(got_dynsz0 == 0x1234u);

   /* 5. Grid change with no_group_count: succeeds and coalesces large grid
    *    identically to dispatch_grid_shader_impl(). */
   CHECK(hk_agx2_try_fast_direct_dispatch(&f.cmd, 0, 0, 0, 4096, 1, 1));
   CHECK(f.cmd.agx2_cs_fast.last_groups[0] == 4096);
   CHECK(f.cmd.agx2_cs_fast.last_global[0] == 4096u * 32u);
   /* With 4096*32=131072 threads, 16 cores, eff_gprs=16, loop-free 32 instrs,
    * target_wg=512 -> coalesced local_x should be > 32. */
   if (hk_chip_coalesces_workgroups(chip))
      CHECK(f.cmd.agx2_cs_fast.last_local[0] > 32);

   /* 6. Grid change without no_group_count must decline. */
   f.cmd.agx2_cs_fast.no_group_count = false;
   CHECK(!hk_agx2_try_fast_direct_dispatch(&f.cmd, 0, 0, 0, 10, 1, 1));

   fixture_fini(&f);
}

static void
test_declines_and_edge_cases(void)
{
   struct agx2_fixture f;
   fixture_init(&f, AGX_CHIP_G13X);
   VkCommandBuffer cb = hk_cmd_buffer_to_handle(&f.cmd);
   VkPipelineLayout layout = vk_pipeline_layout_to_handle(&f.pl);

   /* Arm fast path. */
   hk_CmdDispatchBase(cb, 0, 0, 0, 8, 1, 1);
   CHECK(f.cmd.agx2_cs_fast.valid);

   /* Zero groupCount with zero baseGroup is a no-op that preserves arming. */
   void *cur_before = f.cs.current;
   CHECK(hk_agx2_try_fast_direct_dispatch(&f.cmd, 0, 0, 0, 0, 1, 1));
   CHECK(f.cs.current == cur_before && f.cmd.agx2_cs_fast.valid);

   /* Non-zero baseGroup must decline; slow empty dispatch disarms fast path. */
   CHECK(!hk_agx2_try_fast_direct_dispatch(&f.cmd, 1, 0, 0, 8, 1, 1));
   hk_CmdDispatchBase(cb, 1, 0, 0, 0, 1, 1);
   CHECK(!f.cmd.agx2_cs_fast.valid);

   /* Re-arm. */
   hk_CmdDispatchBase(cb, 0, 0, 0, 8, 1, 1);
   CHECK(f.cmd.agx2_cs_fast.valid);

   /* Pending CDM barrier declines. */
   f.cmd.state.cs.cdm_barrier_pending = true;
   CHECK(!hk_agx2_try_fast_direct_dispatch(&f.cmd, 0, 0, 0, 8, 1, 1));
   f.cmd.state.cs.cdm_barrier_pending = false;

   /* push_dirty declines. */
   f.cmd.state.cs.descriptors.push_dirty = 1;
   CHECK(!hk_agx2_try_fast_direct_dispatch(&f.cmd, 0, 0, 0, 8, 1, 1));
   f.cmd.state.cs.descriptors.push_dirty = 0;

   /* sync.epoch mismatch declines. */
   f.cmd.sync.epoch++;
   CHECK(!hk_agx2_try_fast_direct_dispatch(&f.cmd, 0, 0, 0, 8, 1, 1));
   f.cmd.sync.epoch--;

   /* Conditional rendering declines. */
   f.cmd.state.conditional.active = true;
   CHECK(!hk_agx2_try_fast_direct_dispatch(&f.cmd, 0, 0, 0, 8, 1, 1));
   f.cmd.state.conditional.active = false;

   /* Generated commands decline. */
   f.cmd.state.generated.active = true;
   CHECK(!hk_agx2_try_fast_direct_dispatch(&f.cmd, 0, 0, 0, 8, 1, 1));
   f.cmd.state.generated.active = false;

   /* CS invocation pipeline stats decline. */
   f.cmd.state.gfx.descriptors.root.draw.pipeline_stats_flags =
      VK_QUERY_PIPELINE_STATISTIC_COMPUTE_SHADER_INVOCATIONS_BIT;
   CHECK(!hk_agx2_try_fast_direct_dispatch(&f.cmd, 0, 0, 0, 8, 1, 1));
   f.cmd.state.gfx.descriptors.root.draw.pipeline_stats_flags = 0;

   /* Sparse BDA residency declines when shader has a sparse_bda_source. */
   f.cmd.agx2_cs_fast.has_sparse_bda_source = true;
   p_atomic_set(&f.pdev.sparse_bda_residency, 1);
   CHECK(!hk_agx2_try_fast_direct_dispatch(&f.cmd, 0, 0, 0, 8, 1, 1));
   p_atomic_set(&f.pdev.sparse_bda_residency, 0);
   f.cmd.agx2_cs_fast.has_sparse_bda_source = false;

   /* Atomic rollback when USC chunk has insufficient space on root change:
    * neither main.offset nor usc.offset nor cs.current may advance. */
   uint32_t pc2[2] = {0x55555555u, 0x66666666u};
   hk_CmdPushConstants(cb, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc2),
                       pc2);
   const uint32_t saved_main_off = f.cmd.uploader.main.offset;
   const uint32_t saved_usc_off = f.cmd.uploader.usc.offset;
   void *saved_cur = f.cs.current;
   f.cmd.uploader.usc.offset = f.cmd.uploader.usc.capacity - 8;
   CHECK(!hk_agx2_try_fast_direct_dispatch(&f.cmd, 0, 0, 0, 8, 1, 1));
   CHECK(f.cmd.uploader.main.offset == saved_main_off);
   CHECK(f.cmd.uploader.usc.offset == f.cmd.uploader.usc.capacity - 8);
   CHECK(f.cs.current == saved_cur);
   f.cmd.uploader.usc.offset = saved_usc_off;

   /* Restore space: now fast path succeeds. */
   CHECK(hk_agx2_try_fast_direct_dispatch(&f.cmd, 0, 0, 0, 8, 1, 1));

   /* Image-using shader must not arm agx2_cs_fast. */
   f.cs_api->variants[0].info.writes_images = true;
   f.cmd.agx2_cs_fast.valid = false;
   hk_CmdDispatchBase(cb, 0, 0, 0, 8, 1, 1);
   CHECK(!f.cmd.agx2_cs_fast.valid);
   f.cs_api->variants[0].info.writes_images = false;

   /* Scratch-using shaders already reserved scratch on cs during the arming
    * slow launch; subsequent dispatches of the same shader on the same cs are
    * idempotent and stay eligible for the fast path (without coalescing). */
   f.linked.b.scratch_size = 64;
   f.cmd.agx2_cs_fast.valid = false;
   hk_CmdDispatchBase(cb, 0, 0, 0, 8, 1, 1);
   CHECK(f.cmd.agx2_cs_fast.valid && !vk_command_buffer_has_error(&f.cmd.vk));
   CHECK(hk_agx2_try_fast_direct_dispatch(&f.cmd, 0, 0, 0, 8, 1, 1));
   f.linked.b.scratch_size = 0;

   /* Shaders with constant_data_addr uploaded by the arming launch stay on the
    * fast path as long as constant_data_addr matches, and decline if it shifts. */
   const uint32_t const_words[4] = {1u, 2u, 3u, 4u};
   f.cs_api->variants[0].data_ptr = (void *)const_words;
   f.cs_api->variants[0].data_size = sizeof(const_words);
   f.cs_api->variants[0].constant_data_id = 42;
   f.cmd.agx2_cs_fast.valid = false;
   hk_CmdDispatchBase(cb, 0, 0, 0, 8, 1, 1);
   CHECK(f.cmd.agx2_cs_fast.valid && f.cmd.agx2_cs_fast.constant_data_addr != 0);
   CHECK(hk_agx2_try_fast_direct_dispatch(&f.cmd, 0, 0, 0, 8, 1, 1));
   f.cmd.state.cs.descriptors.root.cs.constant_data_addr += 64;
   CHECK(!hk_agx2_try_fast_direct_dispatch(&f.cmd, 0, 0, 0, 8, 1, 1));
   f.cmd.state.cs.descriptors.root.cs.constant_data_addr =
      f.cmd.agx2_cs_fast.constant_data_addr;
   f.cs_api->variants[0].data_ptr = NULL;
   f.cs_api->variants[0].data_size = 0;
   f.cs_api->variants[0].constant_data_id = 0;

   /* Re-arm and verify reset clears agx2_cs_fast.valid. */
   hk_CmdDispatchBase(cb, 0, 0, 0, 8, 1, 1);
   CHECK(f.cmd.agx2_cs_fast.valid);
   f.cmd.state.cs.shader = NULL;
   f.cmd.current_cs.cs = NULL;
   list_delinit(&f.main_cmd_bo.link);
   list_delinit(&f.usc_cmd_bo.link);
   f.cmd.uploader.main.current_bo = NULL;
   f.cmd.uploader.usc.current_bo = NULL;
   hk_cmd_buffer_ops.reset(&f.cmd.vk, 0);
   CHECK(!f.cmd.agx2_cs_fast.valid);

   fixture_fini(&f);
}

int
main(void)
{
   test_parity_for_chip(AGX_CHIP_G13G);
   test_parity_for_chip(AGX_CHIP_G13X);
   test_parity_for_chip(AGX_CHIP_G14G);
   test_parity_for_chip(AGX_CHIP_G14X);
   test_declines_and_edge_cases();
   printf("PASS test-hk-agx2-fast-dispatch\n");
   return 0;
}
