/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* CPU-only unit tests for DRM_AURORA_FEAT_MULTI_RENDER_OVERLAP ->
 * DRM_ASAHI_FEATURE_MULTI_RENDER_OVERLAP -> AGX2 Tier 3 3D||3D render overlap
 * gating in hk_CmdEndRendering2KHR() and hk_sync_resolve_submit(). */
#undef NDEBUG
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aurora/lib/agx_device_aurora.h"
#include "aurora/lib/agx_tilebuffer.h"
#include "drm-uapi/asahi_drm.h"
#include "drm-uapi/aurora_drm.h"
#include "hk_cmd_buffer.h"
#include "hk_cmd_pool.h"
#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_image.h"
#include "hk_image_view.h"
#include "hk_physical_device.h"
#include "hk_private.h"
#include "hk_queue.h"
#include "hk_sync.h"
#include "vk_alloc.h"

static_assert(DRM_AURORA_FEAT_MULTI_RENDER_OVERLAP == (1ULL << 34),
              "DRM_AURORA_FEAT_MULTI_RENDER_OVERLAP must be 64-bit bit 34");
static_assert(DRM_ASAHI_FEATURE_MULTI_RENDER_OVERLAP == (1ULL << 63),
              "DRM_ASAHI_FEATURE_MULTI_RENDER_OVERLAP must be 64-bit bit 63");
static_assert((DRM_ASAHI_FEATURE_MULTI_RENDER_OVERLAP &
               (DRM_ASAHI_FEATURE_COMPUTE_TA_BARRIERS |
                DRM_ASAHI_FEATURE_PARTIAL_ZLS_STORE)) == 0,
              "DRM_ASAHI_FEATURE_MULTI_RENDER_OVERLAP must not collide with bits 61/62");
static_assert(sizeof(((struct drm_aurora_device_info *)0)->feat_compat) == 8,
              "drm_aurora_device_info.feat_compat must be 64-bit");
static_assert(sizeof(((struct agx_device *)0)->params.features) == 8,
              "agx_device.params.features must be 64-bit");

static unsigned checks;

#define CHECK(cond)                                                            \
   do {                                                                        \
      checks++;                                                                \
      if (!(cond)) {                                                           \
         fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
         return 1;                                                             \
      }                                                                        \
   } while (0)

struct test_fixture {
   struct vk_instance instance;
   struct hk_physical_device pdev;
   struct hk_device dev;
   struct agx_aurora_v2_state aurora_v2;
   struct hk_cmd_pool pool;
   struct hk_cmd_buffer cmd;
   uint8_t streams_buf[0x20000];
   uint8_t main_buf[0x4000];
};

static void
fixture_init(struct test_fixture *f, enum agx_chip chip, uint64_t features)
{
   memset(f, 0, sizeof(*f));

   vk_object_base_init(NULL, &f->instance.base, VK_OBJECT_TYPE_INSTANCE);
   f->instance.base.client_visible = true;
   list_inithead(&f->instance.debug_utils.callbacks);
   list_inithead(&f->instance.debug_report.callbacks);

   f->pdev.vk.instance = &f->instance;
   f->pdev.dev.chip = chip;
   vk_object_base_init(NULL, &f->pdev.vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);

   f->dev.vk.physical = &f->pdev.vk;
   f->dev.vk.alloc = *vk_default_allocator();
   f->dev.dev.chip = chip;
   f->dev.dev.params.features = features;
   f->dev.dev.aurora_v2 = &f->aurora_v2;
   f->aurora_v2.info.hal_generation = 100;
   f->aurora_v2.info.sched_tier = DRM_AURORA_TIER_CLASSIC;
   if (features & DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS)
      f->aurora_v2.info.feat_compat |= DRM_AURORA_FEAT_EXACT_RENDER_PRIOR;
   if (features & DRM_ASAHI_FEATURE_MULTI_RENDER_OVERLAP)
      f->aurora_v2.info.feat_compat |= DRM_AURORA_FEAT_MULTI_RENDER_OVERLAP;
   vk_object_base_init(&f->dev.vk, &f->dev.vk.base, VK_OBJECT_TYPE_DEVICE);

   vk_object_base_init(&f->dev.vk, &f->pool.vk.base,
                       VK_OBJECT_TYPE_COMMAND_POOL);
   list_inithead(&f->pool.free_cs);

   vk_object_base_init(&f->dev.vk, &f->cmd.vk.base,
                       VK_OBJECT_TYPE_COMMAND_BUFFER);
   f->cmd.vk.pool = &f->pool.vk;
   f->cmd.vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
   list_inithead(&f->cmd.control_streams);
   util_dynarray_init(&f->cmd.sync_pass_records, NULL);
   util_dynarray_init(&f->cmd.sparse_sites, NULL);
   f->cmd.large_bos = UTIL_DYNARRAY_INIT;

   f->cmd.uploader.streams.map = f->streams_buf;
   f->cmd.uploader.streams.capacity = sizeof(f->streams_buf);
   f->cmd.uploader.streams.base = UINT64_C(0x20000000);
   f->cmd.uploader.main.map = f->main_buf;
   f->cmd.uploader.main.capacity = sizeof(f->main_buf);
   f->cmd.uploader.main.base = UINT64_C(0x30000000);
}

static void
fixture_fini(struct test_fixture *f)
{
   list_for_each_entry_safe(struct hk_cs, cs, &f->cmd.control_streams, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   list_for_each_entry_safe(struct hk_cs, cs, &f->pool.free_cs, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   util_dynarray_fini(&f->cmd.large_bos);
   util_dynarray_fini(&f->cmd.sync_pass_records);
   util_dynarray_fini(&f->cmd.sparse_sites);
   vk_object_base_finish(&f->cmd.vk.base);
   vk_object_base_finish(&f->pool.vk.base);
   vk_object_base_finish(&f->dev.vk.base);
   vk_object_base_finish(&f->pdev.vk.base);
   vk_object_base_finish(&f->instance.base);
}

static void
init_color_image(struct hk_device *dev, struct hk_image *img,
                 struct hk_image_view *view, uint64_t addr)
{
   memset(img, 0, sizeof(*img));
   memset(view, 0, sizeof(*view));

   vk_object_base_init(&dev->vk, &img->vk.base, VK_OBJECT_TYPE_IMAGE);
   img->vk.image_type = VK_IMAGE_TYPE_2D;
   img->vk.format = VK_FORMAT_R8G8B8A8_UNORM;
   img->vk.aspects = VK_IMAGE_ASPECT_COLOR_BIT;
   img->vk.samples = VK_SAMPLE_COUNT_1_BIT;
   img->vk.tiling = VK_IMAGE_TILING_OPTIMAL;
   img->vk.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
   img->vk.extent = (VkExtent3D){128, 128, 1};
   img->vk.mip_levels = 1;
   img->vk.array_layers = 1;
   img->plane_count = 1;
   img->planes[0].addr = addr;
   img->planes[0].layout = (struct ail_layout){
      .width_px = 128,
      .height_px = 128,
      .depth_px = 1,
      .sample_count_sa = 1,
      .levels = 1,
      .tiling = AIL_TILING_TWIDDLED,
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .compressed = false,
      .renderable = true,
      .writeable_image = true,
   };
   ail_make_miptree(&img->planes[0].layout);

   vk_object_base_init(&dev->vk, &view->vk.base, VK_OBJECT_TYPE_IMAGE_VIEW);
   view->vk.image = &img->vk;
   view->vk.view_type = VK_IMAGE_VIEW_TYPE_2D;
   view->vk.format = img->vk.format;
   view->vk.aspects = VK_IMAGE_ASPECT_COLOR_BIT;
   view->vk.extent = img->vk.extent;
   view->vk.level_count = 1;
   view->vk.layer_count = 1;
   view->plane_count = 1;
}

static int
seed_color_bg_eot_cache(struct test_fixture *f, const VkRenderingInfo *info)
{
   struct hk_rendering_state *render = &f->cmd.state.gfx.render;
   const enum pipe_format fmts[1] = {PIPE_FORMAT_R8G8B8A8_UNORM};
   render->tilebuffer = agx_build_tilebuffer_layout_with_limits_resident(
      fmts, 1, 1, true, 0, 0, 0, 0);
   render->cr.layers = 1;
   render->cr.whole_attachments = true;
   render->flags = info->flags;
   render->resumed_in_cb = false;
   render->agx2_resolve_mask = 0;
   struct hk_g17p_bg_eot_cache_entry *cached =
      hk_g17p_bg_eot_cache_get(&f->cmd, info, false);
   CHECK(cached != NULL);
   cached->valid_variants = 0xf;
   return 0;
}

static int
record_color_pass(struct test_fixture *f, struct hk_image_view *view,
                  VkAttachmentLoadOp load_op, struct hk_cs **out_cs)
{
   VkRenderingAttachmentInfo color_att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = hk_image_view_to_handle(view),
      .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .loadOp = load_op,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   VkRenderingInfo info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {.extent = {128, 128}},
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &color_att,
   };
   const VkRenderingEndInfoKHR end = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_END_INFO_KHR,
   };

   if (seed_color_bg_eot_cache(f, &info))
      return 1;

   const VkCommandBuffer cb = hk_cmd_buffer_to_handle(&f->cmd);
   hk_CmdBeginRendering(cb, &info);
   CHECK(f->cmd.vk.record_result == VK_SUCCESS);
   CHECK(f->cmd.current_cs.gfx != NULL);

   struct hk_cs *cs = f->cmd.current_cs.gfx;
   cs->stats.cmds = 1;
   cs->uploaded_scissor = 1;
   cs->uploaded_zbias = 1;
   f->cmd.state.gfx.render.color_written = BITFIELD_BIT(0);
   if (out_cs)
      *out_cs = cs;

   hk_CmdEndRendering2KHR(cb, &end);
   CHECK(f->cmd.vk.record_result == VK_SUCCESS);
   CHECK(f->cmd.current_cs.gfx == NULL);
   return 0;
}

static void
init_aurora_queue(struct hk_queue *q)
{
   memset(q, 0, sizeof(*q));
   q->sync.precise_tile_evictions = true;
   q->sync.direct_single_footprints = true;
   q->sync.ta_waits_previous = true;
   q->sync.serialize = false;
   q->sync.exact_prior = true;
}

static int
test_serialize_render_passes_policy(void)
{
   const enum agx_chip agx2_chips[] = {
      AGX_CHIP_G13G,
      AGX_CHIP_G13X,
      AGX_CHIP_G14G,
      AGX_CHIP_G14X,
   };
   const enum agx_chip agx3_chips[] = {
      AGX_CHIP_G15G,
      AGX_CHIP_G15S,
      AGX_CHIP_G16G,
      AGX_CHIP_G17P,
      AGX_CHIP_G17S,
      AGX_CHIP_G18G,
   };

   for (unsigned i = 0; i < ARRAY_SIZE(agx2_chips); ++i) {
      struct agx_device dev = {.chip = agx2_chips[i]};
      dev.params.features = 0;
      CHECK(!hk_dev_has_multi_render_overlap(&dev));
      CHECK(hk_dev_serialize_render_passes(&dev));

      dev.params.features = DRM_ASAHI_FEATURE_PARTIAL_ZLS_STORE |
                            DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS;
      CHECK(!hk_dev_has_multi_render_overlap(&dev));
      CHECK(hk_dev_serialize_render_passes(&dev));

      dev.params.features = DRM_ASAHI_FEATURE_MULTI_RENDER_OVERLAP;
      CHECK(hk_dev_has_multi_render_overlap(&dev));
      CHECK(!hk_dev_serialize_render_passes(&dev));

      dev.params.features = DRM_ASAHI_FEATURE_PARTIAL_ZLS_STORE |
                            DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS |
                            DRM_ASAHI_FEATURE_MULTI_RENDER_OVERLAP;
      CHECK(hk_dev_has_multi_render_overlap(&dev));
      CHECK(!hk_dev_serialize_render_passes(&dev));
   }

   for (unsigned i = 0; i < ARRAY_SIZE(agx3_chips); ++i) {
      struct agx_device dev = {.chip = agx3_chips[i]};
      dev.params.features = 0;
      CHECK(!hk_dev_serialize_render_passes(&dev));
      dev.params.features = DRM_ASAHI_FEATURE_MULTI_RENDER_OVERLAP;
      CHECK(!hk_dev_serialize_render_passes(&dev));
   }

   return 0;
}

static int
test_tier3_disjoint_passes_overlap_gated(void)
{
   const enum agx_chip tier3_chips[] = {
      AGX_CHIP_G13G,
      AGX_CHIP_G14G,
      AGX_CHIP_G14X,
   };

   for (unsigned c = 0; c < ARRAY_SIZE(tier3_chips); ++c) {
      for (unsigned with_feat = 0; with_feat < 2; ++with_feat) {
         struct test_fixture *f = calloc(1, sizeof(*f));
         CHECK(f != NULL);
         const uint64_t features =
            DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS |
            (with_feat ? DRM_ASAHI_FEATURE_MULTI_RENDER_OVERLAP : 0);
         fixture_init(f, tier3_chips[c], features);

         struct hk_image img_a, img_b;
         struct hk_image_view view_a, view_b;
         init_color_image(&f->dev, &img_a, &view_a, UINT64_C(0x1000000));
         init_color_image(&f->dev, &img_b, &view_b, UINT64_C(0x2000000));

         struct hk_cs *cs0 = NULL, *cs1 = NULL;
         if (record_color_pass(f, &view_a, VK_ATTACHMENT_LOAD_OP_DONT_CARE,
                               &cs0) ||
             record_color_pass(f, &view_b, VK_ATTACHMENT_LOAD_OP_DONT_CARE,
                               &cs1)) {
            fixture_fini(f);
            free(f);
            return 1;
         }

         struct hk_queue q;
         init_aurora_queue(&q);
         struct hk_cmd_buffer *cmds[] = {&f->cmd};
         CHECK(hk_sync_resolve_submit(&q, cmds, 1, false, false, 0, NULL));

         CHECK(cs0->sync.resolved.index == 1 && cs1->sync.resolved.index == 2);
         CHECK(cs0->sync.resolved.barrier[HK_SYNC_VDM] ==
               DRM_ASAHI_BARRIER_NONE);
         CHECK(cs0->sync.resolved.prior[HK_SYNC_VDM] == 0);

         if (!with_feat) {
            /* Older unfixed Tier 3 kernel: preserve 3D->3D serialization. */
            CHECK(cs1->sync.resolved.barrier[HK_SYNC_VDM] == 1);
            CHECK(cs1->sync.resolved.prior[HK_SYNC_VDM] == 0);
            CHECK(cs1->sync.resolved.ta_split);
            CHECK(cs1->sync.resolved.barrier_ta[HK_SYNC_VDM] ==
                  DRM_ASAHI_BARRIER_NONE);
            CHECK(cs1->sync.resolved.prior_ta[HK_SYNC_VDM] == 0);
         } else {
            /* Kernel with MULTI_RENDER_OVERLAP: allow 3D||3D overlap. */
            CHECK(cs1->sync.resolved.barrier[HK_SYNC_VDM] ==
                  DRM_ASAHI_BARRIER_NONE);
            CHECK(cs1->sync.resolved.prior[HK_SYNC_VDM] == 0);
            CHECK(cs1->sync.resolved.barrier_ta[HK_SYNC_VDM] ==
                  DRM_ASAHI_BARRIER_NONE);
            CHECK(cs1->sync.resolved.prior_ta[HK_SYNC_VDM] == 0);
         }

         fixture_fini(f);
         free(f);
      }
   }

   return 0;
}

static int
test_g14g_same_attachment_and_cross_submit(void)
{
   /* 1. Same attachment with LOAD_OP_LOAD and no explicit app barrier remains
    *    ordered by attachment footprint tracking even when
    *    DRM_ASAHI_FEATURE_MULTI_RENDER_OVERLAP is active. */
   {
      struct test_fixture *f = calloc(1, sizeof(*f));
      CHECK(f != NULL);
      fixture_init(f, AGX_CHIP_G14G,
                   DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS |
                      DRM_ASAHI_FEATURE_MULTI_RENDER_OVERLAP);

      struct hk_image img_a;
      struct hk_image_view view_a;
      init_color_image(&f->dev, &img_a, &view_a, UINT64_C(0x1000000));

      struct hk_cs *cs0 = NULL, *cs1 = NULL;
      if (record_color_pass(f, &view_a, VK_ATTACHMENT_LOAD_OP_DONT_CARE,
                            &cs0)) {
         fixture_fini(f);
         free(f);
         return 1;
      }
      /* Prevent intra-CB pass merge so the two passes emit distinct VDM
       * streams and exercise attachment-footprint ordering in hk_sync. */
      f->cmd.pass_merge.valid = false;
      if (record_color_pass(f, &view_a, VK_ATTACHMENT_LOAD_OP_LOAD, &cs1)) {
         fixture_fini(f);
         free(f);
         return 1;
      }
      CHECK(cs0 != NULL && cs1 != NULL && cs0 != cs1);

      struct hk_queue q;
      init_aurora_queue(&q);
      struct hk_cmd_buffer *cmds[] = {&f->cmd};
      CHECK(hk_sync_resolve_submit(&q, cmds, 1, false, false, 0, NULL));
      CHECK(cs1->sync.resolved.barrier[HK_SYNC_VDM] == 1);
      CHECK(cs1->sync.resolved.prior[HK_SYNC_VDM] == 0);

      fixture_fini(f);
      free(f);
   }

   /* 2. Three-pass sequence A -> B (disjoint) -> A (LOAD_OP_LOAD) on G14G with
    *    MULTI_RENDER_OVERLAP: B overlaps A while the third pass waits on A. */
   {
      struct test_fixture *f = calloc(1, sizeof(*f));
      CHECK(f != NULL);
      fixture_init(f, AGX_CHIP_G14G,
                   DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS |
                      DRM_ASAHI_FEATURE_MULTI_RENDER_OVERLAP);

      struct hk_image img_a, img_b;
      struct hk_image_view view_a, view_b;
      init_color_image(&f->dev, &img_a, &view_a, UINT64_C(0x1000000));
      init_color_image(&f->dev, &img_b, &view_b, UINT64_C(0x2000000));

      struct hk_cs *cs0 = NULL, *cs1 = NULL, *cs2 = NULL;
      if (record_color_pass(f, &view_a, VK_ATTACHMENT_LOAD_OP_DONT_CARE,
                            &cs0) ||
          record_color_pass(f, &view_b, VK_ATTACHMENT_LOAD_OP_DONT_CARE,
                            &cs1) ||
          record_color_pass(f, &view_a, VK_ATTACHMENT_LOAD_OP_LOAD, &cs2)) {
         fixture_fini(f);
         free(f);
         return 1;
      }

      struct hk_queue q;
      init_aurora_queue(&q);
      struct hk_cmd_buffer *cmds[] = {&f->cmd};
      CHECK(hk_sync_resolve_submit(&q, cmds, 1, false, false, 0, NULL));
      CHECK(cs1->sync.resolved.barrier[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE);
      CHECK(cs1->sync.resolved.prior[HK_SYNC_VDM] == 0);
      CHECK(cs2->sync.resolved.barrier[HK_SYNC_VDM] == 1);
      CHECK(cs2->sync.resolved.prior[HK_SYNC_VDM] == 0);

      fixture_fini(f);
      free(f);
   }

   /* 3. Two disjoint command buffers submitted back-to-back on the same G14G
    *    queue: serialized when MULTI_RENDER_OVERLAP is absent, overlapped when
    *    present. */
   for (unsigned with_feat = 0; with_feat < 2; ++with_feat) {
      struct test_fixture *f0 = calloc(1, sizeof(*f0));
      struct test_fixture *f1 = calloc(1, sizeof(*f1));
      CHECK(f0 != NULL && f1 != NULL);
      const uint64_t features =
         DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS |
         (with_feat ? DRM_ASAHI_FEATURE_MULTI_RENDER_OVERLAP : 0);
      fixture_init(f0, AGX_CHIP_G14G, features);
      fixture_init(f1, AGX_CHIP_G14G, features);

      struct hk_image img_a, img_b;
      struct hk_image_view view_a, view_b;
      init_color_image(&f0->dev, &img_a, &view_a, UINT64_C(0x1000000));
      init_color_image(&f1->dev, &img_b, &view_b, UINT64_C(0x2000000));

      struct hk_cs *cs0 = NULL, *cs1 = NULL;
      if (record_color_pass(f0, &view_a, VK_ATTACHMENT_LOAD_OP_DONT_CARE,
                            &cs0) ||
          record_color_pass(f1, &view_b, VK_ATTACHMENT_LOAD_OP_DONT_CARE,
                            &cs1)) {
         fixture_fini(f1);
         fixture_fini(f0);
         free(f1);
         free(f0);
         return 1;
      }

      struct hk_queue q;
      init_aurora_queue(&q);
      struct hk_cmd_buffer *sub0[] = {&f0->cmd};
      struct hk_cmd_buffer *sub1[] = {&f1->cmd};
      CHECK(hk_sync_resolve_submit(&q, sub0, 1, false, false, 0, NULL));
      CHECK(hk_sync_resolve_submit(&q, sub1, 1, false, false, 0, NULL));

      if (!with_feat) {
         CHECK(cs1->sync.resolved.prior[HK_SYNC_VDM] == 1);
         CHECK(cs1->sync.resolved.ta_split);
         CHECK(cs1->sync.resolved.prior_ta[HK_SYNC_VDM] == 0);
      } else {
         CHECK(cs1->sync.resolved.barrier[HK_SYNC_VDM] ==
               DRM_ASAHI_BARRIER_NONE);
         CHECK(cs1->sync.resolved.prior[HK_SYNC_VDM] == 0);
         CHECK(cs1->sync.resolved.barrier_ta[HK_SYNC_VDM] ==
               DRM_ASAHI_BARRIER_NONE);
         CHECK(cs1->sync.resolved.prior_ta[HK_SYNC_VDM] == 0);
      }

      fixture_fini(f1);
      fixture_fini(f0);
      free(f1);
      free(f0);
   }

   return 0;
}

int
main(void)
{
   if (test_serialize_render_passes_policy() ||
       test_tier3_disjoint_passes_overlap_gated() ||
       test_g14g_same_attachment_and_cross_submit())
      return 1;

   printf("hk_multi_render_overlap: %u checks passed\n", checks);
   return 0;
}
