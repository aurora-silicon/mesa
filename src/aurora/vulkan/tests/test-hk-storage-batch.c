/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* Which storage decompressions and metadata resets share one cache flush
 * (hk_storage_batch.h), and the records they leave in the compute stream. */
#include "hk_agx3b_storage_decomp.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_image.h"
#include "hk_queue.h"
#include "hk_storage_batch.h"
#include "vk_command_pool.h"

#undef NDEBUG
#include <assert.h>
#include <stdio.h>
#include <string.h>

#define LAUNCH_RECORD 0xa5a5a5a5u
#define WEAK_RECORD   0x60000160u
/* The strong flushes with device and with memory scope. */
#define FLUSH_DEVICE_RECORD 0x60001560u
#define FLUSH_MEMORY_RECORD 0x6000157cu

static struct ail_layout
make_layout(uint32_t width, uint32_t height, uint32_t layers, unsigned samples,
            unsigned levels, enum pipe_format format)
{
   struct ail_layout layout = {
      .width_px = width,
      .height_px = height,
      .depth_px = layers,
      .sample_count_sa = samples,
      .levels = levels,
      .tiling = AIL_TILING_GPU,
      .compressed = true,
      .renderable = true,
      .format = format,
   };
   ail_make_miptree(&layout);
   return layout;
}

/* As index_metadata() in compression.cl. */
static uint32_t
metadata_index(uint32_t x, uint32_t y, uint32_t width, uint32_t height)
{
   const uint32_t bits = util_logbase2_ceil(MIN2(width, height));
   const uint32_t mask = (1u << bits) - 1;
   const uint32_t major = width > height ? x : y;

   return ail_space_bits(x & mask) + (ail_space_bits(y & mask) << 1) +
          ((major & ~mask) << bits);
}

/* What a launch on one level writes stays inside that level of its layer. */
static void
check_footprints(struct ail_layout *layout)
{
   assert(layout->level_offsets_B[layout->levels] <= layout->layer_stride_B);
   assert(layout->layer_stride_B * layout->depth_px <=
          layout->metadata_offset_B);

   for (unsigned l = 0; l < layout->levels; ++l) {
      if (!ail_is_level_logically_compressed(layout, l))
         continue;

      const struct ail_tile tile = layout->tilesize_el[l];
      const uint32_t width = u_minify(layout->width_px, l);
      const uint32_t height = u_minify(layout->height_px, l);
      const uint32_t aligned_width = align(width, tile.width_el);
      uint64_t last_px = 0;
      for (uint32_t y = 0; y < height; ++y) {
         for (uint32_t x = 0; x < width; ++x) {
            const uint32_t tx = x % tile.width_el, ty = y % tile.height_el;
            const uint64_t px = (uint64_t)(y - ty) * aligned_width +
                                (uint64_t)(x - tx) * tile.height_el +
                                ail_space_bits(tx) + (ail_space_bits(ty) << 1);
            last_px = MAX2(last_px, px);
         }
      }
      assert((last_px + 1) * ail_get_blocksize_B(layout) *
                layout->sample_count_sa <=
             ail_get_level_size_B(layout, l));

      const uint32_t width_tl = ail_metadata_width_tl(layout, l);
      const uint32_t height_tl = ail_metadata_height_tl(layout, l);
      uint64_t last_tl = 0;
      for (uint32_t y = 0; y < height_tl; ++y) {
         for (uint32_t x = 0; x < width_tl; ++x) {
            last_tl = MAX2(last_tl,
                           (uint64_t)metadata_index(x, y, width_tl, height_tl));
         }
      }
      const uint64_t metadata_end =
         l + 1 < layout->levels &&
               ail_is_level_allocated_compressed(layout, l + 1)
            ? layout->level_offsets_compressed_B[l + 1]
            : layout->compression_layer_stride_B;
      assert(layout->level_offsets_compressed_B[l] + (last_tl + 1) * 8 <=
             metadata_end);
   }
}

static void
test_footprints(void)
{
   static const struct {
      uint32_t width, height, layers;
      unsigned samples, levels;
      enum pipe_format format;
   } images[] = {
      {16, 16, 1, 1, 1, PIPE_FORMAT_R8G8B8A8_UNORM},
      {256, 256, 1, 1, 9, PIPE_FORMAT_R8G8B8A8_UNORM},
      {257, 129, 3, 1, 9, PIPE_FORMAT_R16G16B16A16_FLOAT},
      {33, 270, 2, 1, 9, PIPE_FORMAT_R8_UNORM},
      {960, 540, 1, 1, 10, PIPE_FORMAT_R11G11B10_FLOAT},
      {1000, 17, 6, 1, 10, PIPE_FORMAT_R32G32B32A32_FLOAT},
      {130, 97, 2, 2, 1, PIPE_FORMAT_R8G8B8A8_UNORM},
      {130, 97, 2, 4, 1, PIPE_FORMAT_R16G16B16A16_FLOAT},
   };

   for (unsigned i = 0; i < ARRAY_SIZE(images); ++i) {
      struct ail_layout layout =
         make_layout(images[i].width, images[i].height, images[i].layers,
                     images[i].samples, images[i].levels, images[i].format);
      check_footprints(&layout);
   }
}

static struct hk_storage_batch_op
make_op(const struct ail_layout *layout, uint64_t base, uint32_t level,
        uint32_t layer, uint32_t layer_count)
{
   return (struct hk_storage_batch_op){
      .layout = layout,
      .base = base,
      .level = level,
      .layer = layer,
      .layer_count = layer_count,
   };
}

static void
test_rules(void)
{
   const struct ail_layout layout =
      make_layout(256, 256, 8, 1, 9, PIPE_FORMAT_R8G8B8A8_UNORM);
   const struct ail_layout copy = layout;
   const struct ail_layout other =
      make_layout(256, 256, 1, 1, 1, PIPE_FORMAT_R8G8B8A8_UNORM);
   const uint64_t base = UINT64_C(0x1000000000);
   const struct hk_storage_batch_op a = make_op(&layout, base, 1, 2, 3);

   const struct {
      struct hk_storage_batch_op op;
      bool disjoint;
   } cases[] = {
      /* A level or a layer range of its own. */
      {make_op(&layout, base, 0, 2, 3), true},
      {make_op(&layout, base, 1, 0, 2), true},
      {make_op(&layout, base, 1, 5, 3), true},
      {make_op(&copy, base, 2, 2, 3), true},
      /* The same subresource, or one that shares a layer with it. */
      {a, false},
      {make_op(&copy, base, 1, 2, 3), false},
      {make_op(&layout, base, 1, 0, 3), false},
      {make_op(&layout, base, 1, 4, 1), false},
      {make_op(&layout, base, 1, 0, 8), false},
      /* Other images: only their memory counts. */
      {make_op(&other, base, 0, 0, 1), false},
      {make_op(&layout, base + layout.size_B - 128, 0, 0, 1), false},
      {make_op(&other, base - other.size_B + 128, 0, 0, 1), false},
      {make_op(&layout, base + layout.size_B, 1, 2, 3), true},
      {make_op(&other, base - other.size_B, 0, 0, 1), true},
   };

   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      assert(hk_storage_batch_ops_disjoint(&a, &cases[i].op) ==
             cases[i].disjoint);
      assert(hk_storage_batch_ops_disjoint(&cases[i].op, &a) ==
             cases[i].disjoint);
   }

   /* Any earlier launch of the batch counts, not only the last. The one that
    * conflicts starts the next batch. */
   struct hk_storage_batch batch = {0};
   struct hk_storage_batch_op op = make_op(&layout, base, 0, 0, 8);
   assert(hk_storage_batch_add(&batch, &op) && batch.count == 1);
   op.level = 1;
   assert(hk_storage_batch_add(&batch, &op) && batch.count == 2);
   op.level = 0;
   assert(!hk_storage_batch_add(&batch, &op) && batch.count == 1);
   op.level = 1;
   assert(hk_storage_batch_add(&batch, &op) && batch.count == 2);

   /* A full batch cannot vouch for another launch. */
   batch.count = 0;
   for (uint32_t i = 0; i < HK_STORAGE_BATCH_MAX_OPS; ++i) {
      op = make_op(&other, base + i * other.size_B, 0, 0, 1);
      assert(hk_storage_batch_add(&batch, &op) && batch.count == i + 1);
   }
   op.base += other.size_B;
   assert(!hk_storage_batch_add(&batch, &op) && batch.count == 1);
}

/* The records hk_dispatch_precomp_g17p() leaves for a direct launch. */
void __wrap_hk_dispatch_precomp(struct hk_cmd_buffer *cmd, struct agx_grid grid,
                                enum agx_barrier barrier,
                                enum libagx_program idx, void *data,
                                size_t data_size);

/* The stream that opens when a launch finds none. */
static struct hk_cs *wrapped_open_cs;

void
__wrap_hk_dispatch_precomp(struct hk_cmd_buffer *cmd, struct agx_grid grid,
                           enum agx_barrier barrier, enum libagx_program idx,
                           void *data, size_t data_size)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   assert(!(barrier & AGX_POSTGFX));
   struct hk_cs **ptr = (barrier & AGX_PREGFX) ? &cmd->current_cs.pre_gfx
                                               : &cmd->current_cs.cs;
   if (!*ptr)
      *ptr = wrapped_open_cs;
   struct hk_cs *cs = *ptr;

   const bool g18 = agx_chip_is_agx3d(dev->dev.chip);
   uint32_t *words = cs->current;
   const bool overlap =
      (barrier & AGX_BARRIER_OVERLAP) && !(barrier & AGX_BARRIER_ALL);
   if (overlap && cs->overlap_precomp_end &&
       cs->current == cs->overlap_precomp_end &&
       (g18 ? cs->current == cs->strong_flush_end
            : cs->current == cs->weak_barrier_end)) {
      words--;
      if (g18)
         cs->strong_flush_end = NULL;
   }

   words[0] = LAUNCH_RECORD;
   words[1] = WEAK_RECORD;
   cs->current = &words[2];
   if (g18 || (barrier & AGX_BARRIER_ALL)) {
      const bool memory =
         (barrier & AGX_BARRIER_ALL) && hk_cdm_metadata_flush_memory(dev);
      uint8_t packed[AGX3_CDM_BARRIER_SIZE];
      assert(hk_cdm_pack_visibility_flush(dev, memory, packed));
      memcpy(&words[1], packed, sizeof(packed));
      if (g18) {
         cs->strong_flush_end = cs->current;
         cs->weak_barrier_end = NULL;
      } else {
         hk_cdm_note_g17p_inline_strong_tail(cmd, cs);
         if (memory)
            cs->memory_flush_end = cs->current;
      }
   } else {
      cs->weak_barrier_end = cs->current;
   }
   cs->app_dispatch_end = NULL;
   cs->overlap_precomp_end = overlap ? cs->current : NULL;
   cs->stats.cmds++;
}

struct stream_fixture {
   struct hk_device dev;
   struct hk_cmd_buffer cmd;
   struct hk_cs cs;
   struct agx_va sampler_va;
   struct agx_bo sampler_bo;
   uint8_t upload_buf[0x4000];
   uint32_t stream[0x1000];
};

static void
stream_fixture_init(struct stream_fixture *f, enum agx_chip chip)
{
   static struct vk_command_pool pool;

   memset(f, 0, sizeof(*f));
   f->dev.dev.chip = chip;
   f->sampler_va.addr = UINT64_C(0x90000000);
   f->sampler_bo.va = &f->sampler_va;
   f->dev.samplers.table.bo = &f->sampler_bo;
   f->dev.vk.base.type = VK_OBJECT_TYPE_DEVICE;
   f->cmd.vk.base.device = &f->dev.vk;
   f->cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   f->cmd.vk.pool = &pool;
   list_inithead(&f->cmd.control_streams);
   list_inithead(&f->cmd.uploader.main.bos);
   f->cmd.uploader.main.map = f->upload_buf;
   f->cmd.uploader.main.capacity = sizeof(f->upload_buf);
   f->cmd.uploader.main.base = UINT64_C(0x30000000);
   hk_g17p_storage_cmd_init(&f->cmd.g17p_storage);
   f->cs.cmd = &f->cmd;
   f->cs.type = HK_CS_CDM;
   f->cs.start = f->cs.current = f->stream;
   f->cs.end = f->stream + ARRAY_SIZE(f->stream);
}

/* Resets the metadata of two images in one batch, `again` resetting the second
 * one twice, and compares the stream with `expected`: L for a launch, w and S
 * for the ordering record and the strong flush. */
static void
check_stream(enum agx_chip chip, uint32_t perftest, bool alias, bool again,
             const char *expected)
{
   static struct stream_fixture f;
   stream_fixture_init(&f, chip);
   f.dev.perftest = perftest;
   f.dev.may_alias_memory = alias;
   f.cmd.current_cs.cs = &f.cs;
   assert(hk_cmd_alias_scope(&f.cmd) == alias);

   struct hk_image images[2] = {0};
   for (unsigned i = 0; i < ARRAY_SIZE(images); ++i) {
      struct hk_image *image = &images[i];
      image->vk.image_type = VK_IMAGE_TYPE_2D;
      image->vk.extent = (VkExtent3D){64, 64, 1};
      image->vk.array_layers = 1;
      image->vk.mip_levels = 7;
      image->plane_count = 1;
      image->g17p_storage_decomp = true;
      image->planes[0].addr = UINT64_C(0x1000000000) + i * 0x1000000;
      image->planes[0].layout =
         make_layout(64, 64, 1, 1, 7, PIPE_FORMAT_R8G8B8A8_UNORM);
      /* 64x64, 32x32 and 16x16 are compressed. */
      assert(ail_is_level_logically_compressed(&image->planes[0].layout, 2));
      assert(!ail_is_level_logically_compressed(&image->planes[0].layout, 3));
   }

   /* An unrelated launch that the next one could overlap. */
   __wrap_hk_dispatch_precomp(&f.cmd, agx_1d(1), AGX_BARRIER_OVERLAP, 0, NULL,
                              0);

   const VkImageSubresourceRange range = {
      .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
      .levelCount = VK_REMAINING_MIP_LEVELS,
      .layerCount = VK_REMAINING_ARRAY_LAYERS,
   };
   struct hk_storage_batch batch = {0};
   for (unsigned i = 0; i < ARRAY_SIZE(images) + again; ++i) {
      assert(hk_g17p_storage_emit_image_range(&f.cmd, &batch,
                                              &images[MIN2(i, 1)], &range,
                                              true));
   }
   hk_g17p_storage_batch_end(&f.cmd, &batch);
   assert(batch.count == 0);
   assert(f.cs.current == f.cs.strong_flush_end);
   const bool memory = agx_chip_g17_m5(chip);
   if (memory)
      assert(f.cs.current == f.cs.memory_flush_end);
   else if (!perftest && !alias)
      assert(!f.cs.memory_flush_end);

   /* Nothing is left to flush. */
   void *end = f.cs.current;
   hk_g17p_storage_batch_end(&f.cmd, &batch);
   assert(f.cs.current == end);

   uint32_t strong;
   uint8_t packed[AGX3_CDM_BARRIER_SIZE];
   static_assert(sizeof(packed) == sizeof(strong), "one-word CDM barrier");
   assert(hk_cdm_pack_visibility_flush(&f.dev, memory, packed));
   memcpy(&strong, packed, sizeof(strong));
   assert(!memory || strong == FLUSH_MEMORY_RECORD);

   char records[64];
   unsigned count = 0;
   for (uint32_t *w = f.stream; w < (uint32_t *)f.cs.current; ++w) {
      assert(count + 1 < sizeof(records));
      records[count++] = *w == LAUNCH_RECORD ? 'L'
                         : *w == WEAK_RECORD ? 'w'
                         : *w == strong      ? 'S'
                                             : '?';
   }
   records[count] = '\0';
   if (strcmp(records, expected)) {
      fprintf(stderr, "%s: stream %s, want %s\n", agx_chip_name(chip), records,
              expected);
      assert(!"unexpected records");
   }

   hk_g17p_storage_cmd_fini(&f.cmd.g17p_storage);
}

static void
test_streams(void)
{
   static const enum agx_chip chips[] = {
      AGX_CHIP_G15S,
      AGX_CHIP_G16G,
      AGX_CHIP_G17P,
      AGX_CHIP_G17S,
      AGX_CHIP_G18G,
   };

   for (unsigned i = 0; i < ARRAY_SIZE(chips); ++i) {
      const bool g18 = agx_chip_is_agx3d(chips[i]);
      /* One flush for both images, and the record before the batch stays. */
      check_stream(chips[i], 0, false, false, g18 ? "LSLLLLLLS" : "LwLLLLLLS");
      /* The second reset of an image waits for the first. */
      check_stream(chips[i], 0, false, true,
                   g18 ? "LSLLLLLLSLLLS" : "LwLLLLLLSLLLS");
      check_stream(chips[i], HK_PERF_FULLCDMBARRIER, false, false,
                   g18 ? "LSLSLSLSLSLSLS" : "LwLSLSLSLSLSLS");
      if (hk_va_tagged_caches(chips[i]))
         check_stream(chips[i], 0, true, false,
                      g18 ? "LSLSLSLSLSLSLS" : "LwLSLSLSLSLSLS");
   }
}

/* Every flush behind launches that rewrote compression metadata has memory
 * scope on M5, where nothing else makes the metadata visible, and stays a
 * plain strong flush elsewhere. */
static const enum agx_chip metadata_chips[] = {
   AGX_CHIP_G15S, AGX_CHIP_G16G, AGX_CHIP_G17P, AGX_CHIP_G17S, AGX_CHIP_G17G,
};

static void
check_metadata_tail(const struct stream_fixture *f, unsigned launches)
{
   const bool memory = agx_chip_g17_m5(f->dev.dev.chip);
   const struct hk_cs *cs = &f->cs;

   assert(cs->stats.cmds == launches);
   assert(cs->current == cs->strong_flush_end);
   assert((cs->current == cs->memory_flush_end) == memory);
   const uint32_t last = ((const uint32_t *)cs->current)[-1];
   if (last != (memory ? FLUSH_MEMORY_RECORD : FLUSH_DEVICE_RECORD)) {
      fprintf(stderr, "%s: last record 0x%08x\n",
              agx_chip_name(f->dev.dev.chip), last);
      assert(!"wrong flush behind a metadata write");
   }
}

static void
init_storage_image(struct hk_image *image, uint64_t addr, unsigned levels)
{
   memset(image, 0, sizeof(*image));
   image->vk.base.type = VK_OBJECT_TYPE_IMAGE;
   image->vk.image_type = VK_IMAGE_TYPE_2D;
   image->vk.extent = (VkExtent3D){64, 64, 1};
   image->vk.array_layers = 1;
   image->vk.mip_levels = levels;
   image->vk.samples = VK_SAMPLE_COUNT_1_BIT;
   image->vk.usage = VK_IMAGE_USAGE_STORAGE_BIT |
                     VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                     VK_IMAGE_USAGE_SAMPLED_BIT;
   image->plane_count = 1;
   image->g17p_storage_decomp = true;
   image->g17p_storage_view_created = 2;
   image->planes[0].addr = addr;
   image->planes[0].layout =
      make_layout(64, 64, 1, 1, levels, PIPE_FORMAT_R8G8B8A8_UNORM);
}

/* The device state as native AGX3 has it, so that M5 runs the same paths. */
static void
fixture_enable_storage(struct stream_fixture *f)
{
   hk_g17p_storage_decomp_device_init(&f->dev, f->dev.dev.chip);
   f->dev.g17p_storage_decomp.initialized = true;
   f->dev.g17p_storage_decomp.enabled = true;
}

/* A layout transition that resets metadata. */
static void
check_transition_flush(enum agx_chip chip)
{
   static struct stream_fixture f;
   stream_fixture_init(&f, chip);
   fixture_enable_storage(&f);
   list_addtail(&f.cs.node, &f.cmd.control_streams);
   wrapped_open_cs = &f.cs;

   struct hk_image image;
   init_storage_image(&image, UINT64_C(0x1000000000), 7);
   const VkImageMemoryBarrier2 bar = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
      .newLayout = VK_IMAGE_LAYOUT_GENERAL,
      .image = hk_image_to_handle(&image),
      .subresourceRange = {
         .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
         .levelCount = VK_REMAINING_MIP_LEVELS,
         .layerCount = VK_REMAINING_ARRAY_LAYERS,
      },
   };
   const VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &bar,
   };

   uint16_t dst_kinds = 0;
   assert(brl_discard_init_prepare(&f.cmd, &dep, 0, &dst_kinds));
   brl_discard_init_record(&f.cmd, &dep, dst_kinds);
   wrapped_open_cs = NULL;

   /* One launch per compressed level, and one flush behind all of them. */
   check_metadata_tail(&f, 3);
   const uint32_t *w = f.stream;
   for (unsigned i = 0; i < 3; ++i)
      assert(w[i] == LAUNCH_RECORD);
   assert((uint32_t *)f.cs.current == &w[4]);

   hk_g17p_storage_cmd_fini(&f.cmd.g17p_storage);
   hk_g17p_storage_decomp_device_finish(&f.dev);
}

/* The same for mutable images that can share their memory with others, which
 * reset the metadata on every chip while they are compressed. */
static void
check_mutable_transition_flush(enum agx_chip chip)
{
   static struct stream_fixture f;
   stream_fixture_init(&f, chip);
   hk_g17p_storage_decomp_device_init(&f.dev, chip);
   list_addtail(&f.cs.node, &f.cmd.control_streams);
   wrapped_open_cs = &f.cs;

   struct hk_image images[2];
   VkImageMemoryBarrier2 bars[2];
   for (unsigned i = 0; i < ARRAY_SIZE(images); ++i) {
      init_storage_image(&images[i], UINT64_C(0x1000000000) + i * 0x1000000, 1);
      images[i].vk.create_flags =
         VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | VK_IMAGE_CREATE_ALIAS_BIT;
      images[i].g17p_storage_decomp = false;
      images[i].mutable_lazy_uncomp = true;
      images[i].mutable_demotable = true;
      bars[i] = (VkImageMemoryBarrier2){
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
         .newLayout = VK_IMAGE_LAYOUT_GENERAL,
         .image = hk_image_to_handle(&images[i]),
         .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
      };
   }
   const VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = ARRAY_SIZE(bars),
      .pImageMemoryBarriers = bars,
   };

   uint16_t dst_kinds = 0;
   assert(brl_discard_init_prepare(&f.cmd, &dep, 0, &dst_kinds));
   brl_discard_init_record(&f.cmd, &dep, dst_kinds);
   wrapped_open_cs = NULL;

   /* One flush behind both launches. */
   check_metadata_tail(&f, 2);
   assert(f.stream[0] == LAUNCH_RECORD && f.stream[1] == LAUNCH_RECORD);
   assert((uint32_t *)f.cs.current == &f.stream[3]);

   hk_g17p_storage_cmd_fini(&f.cmd.g17p_storage);
   hk_g17p_storage_decomp_device_finish(&f.dev);
}

/* The decompressions before a storage dispatch and before a storage draw. */
static void
check_dirty_flush(enum agx_chip chip, bool gfx)
{
   static struct stream_fixture f;
   stream_fixture_init(&f, chip);
   fixture_enable_storage(&f);
   list_addtail(&f.cs.node, &f.cmd.control_streams);
   wrapped_open_cs = &f.cs;

   struct hk_image image;
   init_storage_image(&image, UINT64_C(0x1000000000), 7);
   hk_g17p_storage_cmd_mark_dirty(&f.cmd, &image, 0, 1, 0, 1);
   if (gfx)
      hk_g17p_storage_flush_dirty_gfx(&f.cmd);
   else
      hk_g17p_storage_flush_dirty_compute(&f.cmd);
   wrapped_open_cs = NULL;
   check_metadata_tail(&f, 1);

   hk_g17p_storage_cmd_fini(&f.cmd.g17p_storage);
   hk_g17p_storage_decomp_device_finish(&f.dev);
}

static struct stream_fixture *prep_fixture;

static VKAPI_ATTR VkResult VKAPI_CALL
prep_CreateCommandPool(VkDevice device, const VkCommandPoolCreateInfo *info,
                       const VkAllocationCallbacks *alloc, VkCommandPool *pool)
{
   *pool = (VkCommandPool)(uintptr_t)prep_fixture;
   return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL
prep_DestroyCommandPool(VkDevice device, VkCommandPool pool,
                        const VkAllocationCallbacks *alloc)
{
}

static VKAPI_ATTR VkResult VKAPI_CALL
prep_AllocateCommandBuffers(VkDevice device,
                            const VkCommandBufferAllocateInfo *info,
                            VkCommandBuffer *cbs)
{
   assert(info->commandBufferCount == 1);
   cbs[0] = hk_cmd_buffer_to_handle(&prep_fixture->cmd);
   return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL
prep_BeginCommandBuffer(VkCommandBuffer cb, const VkCommandBufferBeginInfo *info)
{
   wrapped_open_cs = &prep_fixture->cs;
   return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL
prep_EndCommandBuffer(VkCommandBuffer cb)
{
   wrapped_open_cs = NULL;
   return VK_SUCCESS;
}

/* The command buffer that a submission prepends to decompress an image. */
static void
check_prep_flush(enum agx_chip chip)
{
   static struct stream_fixture f;
   stream_fixture_init(&f, chip);
   fixture_enable_storage(&f);
   list_addtail(&f.cs.node, &f.cmd.control_streams);
   prep_fixture = &f;
   struct vk_device_dispatch_table *disp = &f.dev.vk.dispatch_table;
   disp->CreateCommandPool = prep_CreateCommandPool;
   disp->DestroyCommandPool = prep_DestroyCommandPool;
   disp->AllocateCommandBuffers = prep_AllocateCommandBuffers;
   disp->BeginCommandBuffer = prep_BeginCommandBuffer;
   disp->EndCommandBuffer = prep_EndCommandBuffer;

   struct hk_image image;
   init_storage_image(&image, UINT64_C(0x1000000000), 7);

   struct hk_queue queue = {0};
   hk_g17p_storage_queue_init(&f.dev, &queue, false);

   /* The first submission leaves the image compressed for the second, which
    * stores to it. */
   struct hk_g17p_storage_dev_state *st = &f.dev.g17p_storage_decomp;
   struct hk_cmd_buffer render = {0}, store = {0};
   render.vk.base.device = store.vk.base.device = &f.dev.vk;
   list_inithead(&render.control_streams);
   list_inithead(&store.control_streams);
   hk_g17p_storage_cmd_init(&render.g17p_storage);
   hk_g17p_storage_cmd_init(&store.g17p_storage);
   hk_g17p_storage_cmd_mark_dirty(&render, &image, 0, 1, 0, 1);
   struct util_dynarray prep = UTIL_DYNARRAY_INIT;
   hk_g17p_storage_dev_apply_cmd_state_full(&f.dev, st, &queue, 1, NULL,
                                            &render.g17p_storage, &prep, NULL);
   assert(prep.size == 0 && p_atomic_read(&st->dirty_count) == 1);
   hk_g17p_storage_stamp_submit_points(st, &queue, 1, 1);
   store.g17p_storage.uses_storage_shader = true;

   struct vk_command_buffer *cbs[1] = {&store.vk};
   struct vk_queue_submit submit = {
      .command_buffer_count = 1,
      .command_buffers = cbs,
   };
   struct hk_g17p_storage_submit_ctx ctx;
   struct vk_queue_submit *effective = NULL;
   assert(hk_g17p_storage_submit_prepare(&f.dev, &queue, &submit, &ctx,
                                         &effective) == VK_SUCCESS);
   assert(effective->command_buffer_count == 2);
   assert(effective->command_buffers[0] == &f.cmd.vk);
   assert(effective->command_buffers[1] == &store.vk);
   check_metadata_tail(&f, 1);
   hk_g17p_storage_submit_retire(&f.dev, &queue, &ctx, VK_SUCCESS, 1);

   util_dynarray_fini(&prep);
   hk_g17p_storage_cmd_fini(&store.g17p_storage);
   hk_g17p_storage_cmd_fini(&render.g17p_storage);
   queue.drm.signalled_value = 1;
   hk_g17p_storage_queue_finish(&f.dev, &queue);
   hk_g17p_storage_cmd_fini(&f.cmd.g17p_storage);
   hk_g17p_storage_decomp_device_finish(&f.dev);
}

/* Decompressions of attachments that overlap in the pre-graphics stream. The
 * flush comes before the next one that does not, before work of another kind,
 * at the end of the stream, or with whatever else flushes the stream. */
static void
check_pre_gfx_flush(enum agx_chip chip, unsigned how, uint8_t cls)
{
   static struct stream_fixture f;
   stream_fixture_init(&f, chip);
   list_addtail(&f.cs.node, &f.cmd.control_streams);
   f.cmd.current_cs.pre_gfx = &f.cs;
   const enum agx_barrier barrier = AGX_BARRIER_OVERLAP | AGX_PREGFX;
   if (cls == HK_PRE_GFX_OVERLAP_DECOMP) {
      const struct ail_layout layout =
         make_layout(64, 64, 1, 1, 1, PIPE_FORMAT_R8G8B8A8_UNORM);
      assert(hk_agx3_decompress_layout_level(
         &f.cmd, VK_IMAGE_TYPE_2D, &layout, UINT64_C(0x1000000000), 0, 0, 1,
         false, barrier));
      assert(f.cs.has_unflushed_metadata_write == agx_chip_g17_m5(chip));
   } else {
      __wrap_hk_dispatch_precomp(&f.cmd, agx_1d(1), barrier, 0, NULL, 0);
   }
   f.cs.pending_pre_gfx_overlap_class = cls;

   switch (how) {
   case 0:
      hk_pre_gfx_overlap_flush(&f.cmd, &f.cs);
      break;
   case 1:
      f.cmd.state.pre_gfx_overlap_class = HK_PRE_GFX_OVERLAP_ARG_PREP;
      hk_agx3_prepare_cdm_dispatch_ex(&f.cmd, &f.cs, false, false);
      break;
   case 2:
      hk_cdm_end_stream_flush(&f.cmd, &f.cs);
      break;
   case 3:
      /* A device-scoped flush for something else, which clears the class. */
      hk_cdm_visibility_flush(&f.dev, &f.cs, false);
      break;
   }
   assert(f.cs.pending_pre_gfx_overlap_class == HK_PRE_GFX_OVERLAP_NONE);
   assert(!f.cs.has_unflushed_metadata_write);
   if (cls == HK_PRE_GFX_OVERLAP_DECOMP) {
      check_metadata_tail(&f, 1);
   } else {
      /* Nothing else pays for memory scope. */
      assert(f.cs.current == f.cs.strong_flush_end);
      assert(!f.cs.memory_flush_end);
   }
   hk_g17p_storage_cmd_fini(&f.cmd.g17p_storage);
}

/* A reset that a transition batches with nothing after it: the flush belongs
 * to the metadata write alone when no later stage waits (dst_kinds == 0). */
static void
check_transition_no_dst(enum agx_chip chip)
{
   static struct stream_fixture f;
   stream_fixture_init(&f, chip);
   fixture_enable_storage(&f);
   list_addtail(&f.cs.node, &f.cmd.control_streams);
   wrapped_open_cs = &f.cs;

   /* An empty dependency behind a launch that wrote no metadata flushes
    * nothing. */
   const VkDependencyInfo none = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
   __wrap_hk_dispatch_precomp(&f.cmd, agx_1d(1), AGX_BARRIER_OVERLAP, 0, NULL,
                              0);
   brl_discard_init_record(&f.cmd, &none, 0);
   assert(!f.cs.strong_flush_end);

   struct hk_image image;
   init_storage_image(&image, UINT64_C(0x1000000000), 7);
   const VkImageMemoryBarrier2 bar = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
      .newLayout = VK_IMAGE_LAYOUT_GENERAL,
      .image = hk_image_to_handle(&image),
      .subresourceRange = {
         .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
         .levelCount = VK_REMAINING_MIP_LEVELS,
         .layerCount = VK_REMAINING_ARRAY_LAYERS,
      },
   };
   const VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &bar,
   };
   uint16_t dst_kinds = 0;
   assert(brl_discard_init_prepare(&f.cmd, &dep, 0, &dst_kinds));
   brl_discard_init_record(&f.cmd, &dep, 0);
   wrapped_open_cs = NULL;
   assert(!f.cs.has_unflushed_metadata_write);
   check_metadata_tail(&f, 4);

   hk_g17p_storage_cmd_fini(&f.cmd.g17p_storage);
   hk_g17p_storage_decomp_device_finish(&f.dev);
}

/* Launches after a metadata write, and the weak records between them, keep its
 * need for memory scope. The first strong flush drains it, so a later one is
 * plain again. */
static void
check_metadata_scope_survives(enum agx_chip chip)
{
   const bool memory = agx_chip_g17_m5(chip);
   static struct stream_fixture f;
   stream_fixture_init(&f, chip);
   list_addtail(&f.cs.node, &f.cmd.control_streams);
   f.cmd.current_cs.cs = &f.cs;

   const struct ail_layout layout =
      make_layout(64, 64, 1, 1, 1, PIPE_FORMAT_R8G8B8A8_UNORM);
   assert(hk_agx3_decompress_layout_level(&f.cmd, VK_IMAGE_TYPE_2D, &layout,
                                          UINT64_C(0x1000000000), 0, 0, 1,
                                          true, AGX_BARRIER_NONE));
   assert(f.cs.has_unflushed_metadata_write == memory);
   for (unsigned i = 0; i < 2; ++i)
      __wrap_hk_dispatch_precomp(&f.cmd, agx_1d(1), AGX_BARRIER_NONE, 0, NULL,
                                 0);
   assert(f.cs.has_unflushed_metadata_write == memory);
   assert(hk_cs_needs_memory_flush(&f.cs) == memory);
   assert(hk_cdm_visibility_flush_needed(&f.dev, &f.cs, false));
   hk_cdm_visibility_flush(&f.dev, &f.cs, false);
   check_metadata_tail(&f, 3);
   assert(!hk_cs_needs_memory_flush(&f.cs));
   assert(!hk_cdm_visibility_flush_needed(&f.dev, &f.cs, false));

   __wrap_hk_dispatch_precomp(&f.cmd, agx_1d(1), AGX_BARRIER_NONE, 0, NULL, 0);
   hk_cdm_visibility_flush(&f.dev, &f.cs, false);
   assert(((uint32_t *)f.cs.current)[-1] == FLUSH_DEVICE_RECORD);

   /* A launch whose own tail has memory scope leaves nothing to drain. */
   assert(hk_agx3_decompress_layout_level(&f.cmd, VK_IMAGE_TYPE_2D, &layout,
                                          UINT64_C(0x1000000000), 0, 0, 1,
                                          false, AGX_BARRIER_ALL));
   assert(!f.cs.has_unflushed_metadata_write);
   assert(f.cs.current == f.cs.strong_flush_end);
   assert(!memory || f.cs.current == f.cs.memory_flush_end);

   hk_g17p_storage_cmd_fini(&f.cmd.g17p_storage);
}

static void
test_metadata_flush_scope(void)
{
   for (unsigned i = 0; i < ARRAY_SIZE(metadata_chips); ++i) {
      const enum agx_chip chip = metadata_chips[i];
      check_transition_flush(chip);
      check_mutable_transition_flush(chip);
      check_dirty_flush(chip, false);
      check_dirty_flush(chip, true);
      check_prep_flush(chip);
      check_transition_no_dst(chip);
      check_metadata_scope_survives(chip);
      for (unsigned how = 0; how < 4; ++how) {
         check_pre_gfx_flush(chip, how, HK_PRE_GFX_OVERLAP_DECOMP);
         check_pre_gfx_flush(chip, how, HK_PRE_GFX_OVERLAP_VDM);
      }
   }
}

int
main(void)
{
   test_footprints();
   test_rules();
   test_streams();
   test_metadata_flush_scope();
   puts("hk_storage_batch: ok");
   return 0;
}
