/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* CPU-only unit tests for DRM_AURORA_FEAT_PARTIAL_ZLS_STORE ->
 * DRM_ASAHI_FEATURE_PARTIAL_ZLS_STORE -> zls_precise hookup, Tier 3 (G13/G14)
 * ring.rs ZLS_CONTROL admission across hk_pack_zls_control_final(), and
 * hk_CmdBeginRendering() / hk_CmdEndRendering2KHR() precise store elision. */
#undef NDEBUG
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "aurora/genxml/agx_pack.h"
#include "aurora/lib/agx_tilebuffer.h"
#include "drm-uapi/asahi_drm.h"
#include "drm-uapi/aurora_drm.h"
#include "hk_cmd_buffer.h"
#include "hk_cmd_pool.h"
#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_image.h"
#include "hk_image_view.h"
#include "hk_private.h"

static_assert(DRM_AURORA_FEAT_PARTIAL_ZLS_STORE == (1ULL << 33),
              "DRM_AURORA_FEAT_PARTIAL_ZLS_STORE must be 64-bit bit 33");
static_assert(DRM_ASAHI_FEATURE_PARTIAL_ZLS_STORE == (1ULL << 62),
              "DRM_ASAHI_FEATURE_PARTIAL_ZLS_STORE must be 64-bit bit 62");
static_assert(sizeof(((struct drm_aurora_device_info *)0)->feat_compat) == 8,
              "drm_aurora_device_info.feat_compat must be 64-bit");
static_assert(sizeof(((struct agx_device *)0)->params.features) == 8,
              "agx_device.params.features must be 64-bit");

static unsigned checks;
static unsigned meta_resolve_calls;

#define CHECK(cond)                                                            \
   do {                                                                        \
      checks++;                                                                \
      if (!(cond)) {                                                           \
         fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
         return 1;                                                             \
      }                                                                        \
   } while (0)

void __wrap_hk_meta_resolve_rendering(struct hk_cmd_buffer *cmd,
                                      const VkRenderingInfo *info);
void
__wrap_hk_meta_resolve_rendering(struct hk_cmd_buffer *cmd,
                                 const VkRenderingInfo *info)
{
   (void)cmd;
   (void)info;
   meta_resolve_calls++;
}

static uint64_t
zls_raw_u64(const struct agx_zls_control_packed *packed)
{
   uint64_t raw = 0;
   static_assert(sizeof(raw) == sizeof(*packed),
                 "agx_zls_control_packed must be 64 bits");
   memcpy(&raw, packed, sizeof(raw));
   return raw;
}

/* Mirror drivers/gpu/drm/aurora/ring.rs Tier 3 (G13/G14) admission rules for
 * ISP_ZLSCTL (self.classic == true, lim.zls_depth_only == false):
 * - allowed bits: 0x060c_c1fe (bit 0 DEPTH_ONLY and resolve bits 56/58 forbidden)
 * - Z Format ((raw >> 25) & 3) in {0 (32F), 2 (16)}
 * - matching load/store tiling and compression pairs:
 *     bit 1 == bit 5 (Z tiling), bit 2 == bit 6 (Z compress),
 *     bit 3 == bit 7 (S tiling), bit 4 == bit 8 (S compress). */
static bool
tier3_ring_admits_zls(uint64_t raw)
{
   const uint64_t allowed_mask = UINT64_C(0x00000000060cc1fe);
   if ((raw & ~allowed_mask) != 0)
      return false;

   const uint64_t z_fmt = (raw >> 25) & 3ULL;
   if (z_fmt != 0 && z_fmt != 2)
      return false;

   for (unsigned bit = 1; bit <= 4; ++bit) {
      if (((raw >> bit) & 1ULL) != ((raw >> (bit + 4)) & 1ULL))
         return false;
   }

   return true;
}

static struct ail_layout
make_zs_layout(enum pipe_format format, enum ail_tiling tiling,
               bool compressed, unsigned samples, uint32_t w, uint32_t h)
{
   struct ail_layout layout = {
      .width_px = w,
      .height_px = h,
      .depth_px = 1,
      .sample_count_sa = samples,
      .levels = 1,
      .tiling = tiling,
      .format = format,
      .compressed = compressed,
      .renderable = true,
      .writeable_image = !compressed,
   };
   ail_make_miptree(&layout);
   return layout;
}

static int
test_pack_zls_control_final_tier3_ring_admission(void)
{
   const VkAttachmentLoadOp load_ops[] = {
      VK_ATTACHMENT_LOAD_OP_CLEAR,
      VK_ATTACHMENT_LOAD_OP_LOAD,
      VK_ATTACHMENT_LOAD_OP_DONT_CARE,
      VK_ATTACHMENT_LOAD_OP_NONE,
   };
   const VkAttachmentStoreOp store_ops[] = {
      VK_ATTACHMENT_STORE_OP_DONT_CARE,
      VK_ATTACHMENT_STORE_OP_STORE,
      VK_ATTACHMENT_STORE_OP_NONE,
   };
   const VkResolveModeFlagBits resolve_modes[] = {
      VK_RESOLVE_MODE_NONE,
      VK_RESOLVE_MODE_SAMPLE_ZERO_BIT,
   };
   const struct {
      bool has_z;
      enum pipe_format z_fmt;
      enum ail_tiling z_tiling;
      bool z_comp;
      unsigned samples;
      bool has_s;
      enum ail_tiling s_tiling;
      bool s_comp;
   } layout_cases[] = {
      {true, PIPE_FORMAT_Z32_FLOAT, AIL_TILING_TWIDDLED, false, 1, false,
       AIL_TILING_TWIDDLED, false},
      {true, PIPE_FORMAT_Z32_FLOAT, AIL_TILING_TWIDDLED, true, 1, false,
       AIL_TILING_TWIDDLED, false},
      {true, PIPE_FORMAT_Z32_FLOAT, AIL_TILING_TWIDDLED, true, 4, false,
       AIL_TILING_TWIDDLED, false},
      {true, PIPE_FORMAT_Z32_FLOAT, AIL_TILING_GPU, true, 4, false,
       AIL_TILING_GPU, false},
      {true, PIPE_FORMAT_Z16_UNORM, AIL_TILING_TWIDDLED, false, 1, false,
       AIL_TILING_TWIDDLED, false},
      {true, PIPE_FORMAT_Z16_UNORM, AIL_TILING_TWIDDLED, true, 1, false,
       AIL_TILING_TWIDDLED, false},
      {false, PIPE_FORMAT_NONE, AIL_TILING_TWIDDLED, false, 1, true,
       AIL_TILING_TWIDDLED, false},
      {false, PIPE_FORMAT_NONE, AIL_TILING_TWIDDLED, false, 1, true,
       AIL_TILING_TWIDDLED, true},
      {true, PIPE_FORMAT_Z32_FLOAT, AIL_TILING_TWIDDLED, false, 1, true,
       AIL_TILING_TWIDDLED, false},
      {true, PIPE_FORMAT_Z32_FLOAT, AIL_TILING_TWIDDLED, true, 1, true,
       AIL_TILING_TWIDDLED, true},
      {true, PIPE_FORMAT_Z32_FLOAT, AIL_TILING_TWIDDLED, true, 4, true,
       AIL_TILING_TWIDDLED, false},
      {true, PIPE_FORMAT_Z32_FLOAT, AIL_TILING_GPU, true, 4, true,
       AIL_TILING_GPU, true},
   };

   for (unsigned li = 0; li < ARRAY_SIZE(layout_cases); ++li) {
      struct ail_layout z_layout, s_layout;
      const struct ail_layout *zp = NULL;
      const struct ail_layout *sp = NULL;
      if (layout_cases[li].has_z) {
         z_layout = make_zs_layout(layout_cases[li].z_fmt,
                                   layout_cases[li].z_tiling,
                                   layout_cases[li].z_comp,
                                   layout_cases[li].samples, 128, 128);
         zp = &z_layout;
      }
      if (layout_cases[li].has_s) {
         s_layout = make_zs_layout(PIPE_FORMAT_S8_UINT,
                                   layout_cases[li].s_tiling,
                                   layout_cases[li].s_comp,
                                   layout_cases[li].samples, 128, 128);
         sp = &s_layout;
      }

      for (unsigned lo = 0; lo < ARRAY_SIZE(load_ops); ++lo) {
         for (unsigned so = 0; so < ARRAY_SIZE(store_ops); ++so) {
            for (unsigned rm = 0; rm < ARRAY_SIZE(resolve_modes); ++rm) {
               for (unsigned inc = 0; inc < 2; ++inc) {
                  for (unsigned later = 0; later < 2; ++later) {
                     VkRenderingAttachmentInfo z_att = {
                        .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
                        .loadOp = load_ops[lo],
                        .storeOp = store_ops[so],
                        .resolveMode = resolve_modes[rm],
                     };
                     VkRenderingAttachmentInfo s_att = {
                        .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
                        .loadOp = load_ops[lo],
                        .storeOp = store_ops[so],
                        .resolveMode = resolve_modes[rm],
                     };

                     struct agx_zls_control_packed packed;
                     hk_pack_zls_control_final(&packed, zp, sp,
                                               zp ? &z_att : NULL,
                                               sp ? &s_att : NULL,
                                               inc != 0, inc != 0,
                                               later != 0);

                     const uint64_t raw = zls_raw_u64(&packed);
                     CHECK(tier3_ring_admits_zls(raw));
                     CHECK((raw & 1ULL) == 0);

                     agx_unpack(NULL, &packed, ZLS_CONTROL, zls);
                     const bool expect_load =
                        load_ops[lo] == VK_ATTACHMENT_LOAD_OP_LOAD ||
                        (load_ops[lo] == VK_ATTACHMENT_LOAD_OP_NONE &&
                         store_ops[so] == VK_ATTACHMENT_STORE_OP_NONE) ||
                        inc != 0 || later != 0;
                     const bool expect_store =
                        store_ops[so] == VK_ATTACHMENT_STORE_OP_STORE ||
                        resolve_modes[rm] != VK_RESOLVE_MODE_NONE;

                     if (zp) {
                        CHECK(zls.z_load == expect_load);
                        CHECK(zls.z_store == expect_store);
                        CHECK(zls.z_load_compress == zp->compressed);
                        CHECK(zls.z_store_compress == zp->compressed);
                        CHECK(zls.z_load_tiling == zls.z_store_tiling);
                     } else {
                        CHECK(!zls.z_load && !zls.z_store);
                        CHECK(!zls.z_load_compress && !zls.z_store_compress);
                     }

                     if (sp) {
                        CHECK(zls.s_load == expect_load);
                        CHECK(zls.s_store == expect_store);
                        CHECK(zls.s_load_compress == sp->compressed);
                        CHECK(zls.s_store_compress == sp->compressed);
                        CHECK(zls.s_load_tiling == zls.s_store_tiling);
                     } else {
                        CHECK(!zls.s_load && !zls.s_store);
                        CHECK(!zls.s_load_compress && !zls.s_store_compress);
                     }
                  }
               }
            }
         }
      }
   }

   return 0;
}

struct test_fixture {
   struct hk_device dev;
   struct hk_cmd_pool pool;
   struct hk_cmd_buffer cmd;
   struct hk_cs cs;
   struct hk_cs cs2;
   uint8_t stream[0x1000];
   uint8_t stream2[0x1000];
};

static void
fixture_init(struct test_fixture *f, enum agx_chip chip, uint64_t features)
{
   memset(f, 0, sizeof(*f));
   f->dev.vk.base.type = VK_OBJECT_TYPE_DEVICE;
   f->dev.dev.chip = chip;
   f->dev.dev.params.features = features;
   f->pool.vk.base.type = VK_OBJECT_TYPE_COMMAND_POOL;
   f->pool.vk.base.device = &f->dev.vk;
   f->cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   f->cmd.vk.base.device = &f->dev.vk;
   f->cmd.vk.pool = &f->pool.vk;
   f->cmd.vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
   list_inithead(&f->cmd.control_streams);
   util_dynarray_init(&f->cmd.sync_pass_records, NULL);
   util_dynarray_init(&f->cmd.sparse_sites, NULL);

   f->cs.cmd = &f->cmd;
   f->cs.type = HK_CS_VDM;
   f->cs.start = f->stream;
   f->cs.current = f->stream + 64;
   f->cs.end = f->stream + sizeof(f->stream);
   f->cs.cr.width = 128;
   f->cs.cr.height = 128;
   f->cs.cr.layers = 1;
   f->cs.stats.cmds = 1;
   f->cs.uploaded_scissor = 1;
   f->cs.uploaded_zbias = 1;
   list_addtail(&f->cs.node, &f->cmd.control_streams);

   f->cs2.cmd = &f->cmd;
   f->cs2.type = HK_CS_VDM;
   f->cs2.start = f->stream2;
   f->cs2.current = f->stream2 + 64;
   f->cs2.end = f->stream2 + sizeof(f->stream2);
   f->cs2.cr.width = 128;
   f->cs2.cr.height = 128;
   f->cs2.cr.layers = 1;
   f->cs2.stats.cmds = 1;
   f->cs2.uploaded_scissor = 1;
   f->cs2.uploaded_zbias = 1;
}

static void
fixture_fini(struct test_fixture *f)
{
   util_dynarray_fini(&f->cmd.sync_pass_records);
   util_dynarray_fini(&f->cmd.sparse_sites);
}

static int
seed_empty_bg_eot_cache(struct test_fixture *f, const VkRenderingInfo *info,
                        unsigned samples)
{
   struct hk_rendering_state *render = &f->cmd.state.gfx.render;
   render->tilebuffer = agx_build_tilebuffer_layout_with_limits_resident(
      NULL, 0, samples, true, 0, 0, 0, 0);
   render->cr.layers = 1;
   render->cr.whole_attachments = true;
   render->flags = info->flags;
   struct hk_g17p_bg_eot_cache_entry *cached =
      hk_g17p_bg_eot_cache_get(&f->cmd, info, false);
   CHECK(cached);
   cached->valid_variants = 0xf;
   return 0;
}

static void
init_zs_image(struct hk_image *img, struct hk_image_view *view,
              VkFormat format, VkSampleCountFlagBits samples, bool compressed,
              uint64_t addr)
{
   memset(img, 0, sizeof(*img));
   memset(view, 0, sizeof(*view));
   img->vk.base.type = VK_OBJECT_TYPE_IMAGE;
   img->vk.image_type = VK_IMAGE_TYPE_2D;
   img->vk.format = format;
   img->vk.samples = samples;
   img->vk.tiling = VK_IMAGE_TILING_OPTIMAL;
   img->vk.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
   img->vk.extent = (VkExtent3D){128, 128, 1};
   img->vk.mip_levels = 1;
   img->vk.array_layers = 1;

   if (format == VK_FORMAT_D32_SFLOAT_S8_UINT) {
      img->vk.aspects = VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
      img->plane_count = 2;
      img->planes[0].addr = addr;
      img->planes[0].layout = make_zs_layout(
         PIPE_FORMAT_Z32_FLOAT, AIL_TILING_TWIDDLED, compressed, samples, 128, 128);
      img->planes[1].addr = addr + 0x100000;
      img->planes[1].layout = make_zs_layout(
         PIPE_FORMAT_S8_UINT, AIL_TILING_TWIDDLED, compressed, samples, 128, 128);
   } else {
      img->vk.aspects = VK_IMAGE_ASPECT_DEPTH_BIT;
      img->plane_count = 1;
      img->planes[0].addr = addr;
      img->planes[0].layout = make_zs_layout(
         PIPE_FORMAT_Z32_FLOAT, AIL_TILING_TWIDDLED, compressed, samples, 128, 128);
   }

   view->vk.base.type = VK_OBJECT_TYPE_IMAGE_VIEW;
   view->vk.image = &img->vk;
   view->vk.format = format;
   view->vk.aspects = img->vk.aspects;
   view->vk.extent = img->vk.extent;
   view->vk.level_count = 1;
   view->vk.layer_count = 1;
}

static int
test_tier3_begin_end_rendering_zls_precise(void)
{
   struct hk_image d32_msaa_img, d32_resolve_img, d32s8_img;
   struct hk_image_view d32_msaa_view, d32_resolve_view, d32s8_view;
   init_zs_image(&d32_msaa_img, &d32_msaa_view, VK_FORMAT_D32_SFLOAT,
                 VK_SAMPLE_COUNT_4_BIT, true, 0x1000000);
   init_zs_image(&d32_resolve_img, &d32_resolve_view, VK_FORMAT_D32_SFLOAT,
                 VK_SAMPLE_COUNT_1_BIT, false, 0x2000000);
   init_zs_image(&d32s8_img, &d32s8_view, VK_FORMAT_D32_SFLOAT_S8_UINT,
                 VK_SAMPLE_COUNT_1_BIT, true, 0x3000000);

   const enum agx_chip tier3_chips[] = {
      AGX_CHIP_G13G,
      AGX_CHIP_G13X,
      AGX_CHIP_G14G,
      AGX_CHIP_G14X,
   };
   const VkRenderingEndInfoKHR end = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_END_INFO_KHR,
   };

   for (unsigned c = 0; c < ARRAY_SIZE(tier3_chips); ++c) {
      const enum agx_chip chip = tier3_chips[c];

      /* 1. 4x MSAA compressed D32 CLEAR + DONT_CARE:
       *    without feature bit -> zls_precise stays false, z_store forced on;
       *    with feature bit    -> zls_precise true, z_store & z_load cleared,
       *                           compressed bits paired and ring-admitted. */
      for (unsigned with_feat = 0; with_feat < 2; ++with_feat) {
         struct test_fixture f;
         fixture_init(&f, chip,
                      with_feat ? DRM_ASAHI_FEATURE_PARTIAL_ZLS_STORE : 0);
         const VkCommandBuffer cb = hk_cmd_buffer_to_handle(&f.cmd);
         VkRenderingAttachmentInfo z_att = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = hk_image_view_to_handle(&d32_msaa_view),
            .imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
            .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
         };
         VkRenderingInfo info = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
            .flags = VK_RENDERING_RESUMING_BIT,
            .renderArea = {.extent = {128, 128}},
            .layerCount = 1,
            .pDepthAttachment = &z_att,
         };
         struct hk_rendering_state *render = &f.cmd.state.gfx.render;
         if (seed_empty_bg_eot_cache(&f, &info, 4))
            return 1;

         hk_CmdBeginRendering(cb, &info);
         CHECK(f.cmd.vk.record_result == VK_SUCCESS);
         CHECK(render->zls_precise == (with_feat != 0));
         CHECK(render->pending_zs_store_mask == 0);
         CHECK(render->cr.depth.buffer != 0);
         CHECK(render->cr.depth.meta != 0);

         f.cs.cr = render->cr;
         f.cmd.current_cs.gfx = &f.cs;
         render->zls_first_cs = &f.cs;
         render->flags = 0;
         render->g17p_zls_touched = VK_IMAGE_ASPECT_DEPTH_BIT;
         render->g17p_zls_written = VK_IMAGE_ASPECT_DEPTH_BIT;

         hk_CmdEndRendering2KHR(cb, &end);
         CHECK(tier3_ring_admits_zls(zls_raw_u64(&f.cs.cr.zls_control)));
         agx_unpack(NULL, &f.cs.cr.zls_control, ZLS_CONTROL, zls);
         CHECK(!zls.z_load);
         CHECK(zls.z_store == (with_feat == 0));
         CHECK(zls.z_load_compress && zls.z_store_compress);
         CHECK(f.cmd.state.pending_z_store.cs == NULL);
         fixture_fini(&f);
      }

      /* 2. Split multi-stream D32S8 compressed CLEAR + DONT_CARE with feature bit:
       *    stream 1 keeps forced store so stream 2 reloads; stream 2 installs
       *    zls_control_last (loads on, stores off). Both streams ring-admitted. */
      {
         struct test_fixture f;
         fixture_init(&f, chip, DRM_ASAHI_FEATURE_PARTIAL_ZLS_STORE);
         const VkCommandBuffer cb = hk_cmd_buffer_to_handle(&f.cmd);
         VkRenderingAttachmentInfo z_att = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = hk_image_view_to_handle(&d32s8_view),
            .imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
         };
         VkRenderingAttachmentInfo s_att = z_att;
         VkRenderingInfo info = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
            .flags = VK_RENDERING_RESUMING_BIT,
            .renderArea = {.extent = {128, 128}},
            .layerCount = 1,
            .pDepthAttachment = &z_att,
            .pStencilAttachment = &s_att,
         };
         struct hk_rendering_state *render = &f.cmd.state.gfx.render;
         if (seed_empty_bg_eot_cache(&f, &info, 1))
            return 1;

         hk_CmdBeginRendering(cb, &info);
         CHECK(render->zls_precise);
         CHECK(render->cr.depth.meta != 0 && render->cr.stencil.meta != 0);

         f.cs.cr = render->cr;
         f.cs2.cr = render->cr;
         f.cs2.cr.zls_control = render->cr.zls_control_partial;
         list_addtail(&f.cs2.node, &f.cmd.control_streams);
         f.cmd.current_cs.gfx = &f.cs2;
         render->zls_first_cs = &f.cs;
         render->flags = 0;
         render->g17p_zls_touched =
            VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
         render->g17p_zls_written =
            VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;

         hk_CmdEndRendering2KHR(cb, &end);
         CHECK(tier3_ring_admits_zls(zls_raw_u64(&f.cs.cr.zls_control)));
         CHECK(tier3_ring_admits_zls(zls_raw_u64(&f.cs2.cr.zls_control)));

         agx_unpack(NULL, &f.cs.cr.zls_control, ZLS_CONTROL, z1);
         agx_unpack(NULL, &f.cs2.cr.zls_control, ZLS_CONTROL, z2);
         CHECK(!z1.z_load && z1.z_store && !z1.s_load && z1.s_store);
         CHECK(z2.z_load && !z2.z_store && z2.s_load && !z2.s_store);
         CHECK(z2.z_load_compress && z2.z_store_compress);
         CHECK(z2.s_load_compress && z2.s_store_compress);
         fixture_fini(&f);
      }

      /* 3. Suspending CLEAR + DONT_CARE must keep forced store for resuming CB. */
      {
         struct test_fixture f;
         fixture_init(&f, chip, DRM_ASAHI_FEATURE_PARTIAL_ZLS_STORE);
         const VkCommandBuffer cb = hk_cmd_buffer_to_handle(&f.cmd);
         VkRenderingAttachmentInfo z_att = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = hk_image_view_to_handle(&d32_msaa_view),
            .imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
            .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
         };
         VkRenderingInfo info = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
            .flags = VK_RENDERING_RESUMING_BIT | VK_RENDERING_SUSPENDING_BIT,
            .renderArea = {.extent = {128, 128}},
            .layerCount = 1,
            .pDepthAttachment = &z_att,
         };
         struct hk_rendering_state *render = &f.cmd.state.gfx.render;
         if (seed_empty_bg_eot_cache(&f, &info, 4))
            return 1;

         hk_CmdBeginRendering(cb, &info);
         CHECK(render->zls_precise);
         f.cs.cr = render->cr;
         f.cmd.current_cs.gfx = &f.cs;
         render->zls_first_cs = &f.cs;
         render->flags = VK_RENDERING_SUSPENDING_BIT;
         render->g17p_zls_touched = VK_IMAGE_ASPECT_DEPTH_BIT;
         render->g17p_zls_written = VK_IMAGE_ASPECT_DEPTH_BIT;

         hk_CmdEndRendering2KHR(cb, &end);
         CHECK(tier3_ring_admits_zls(zls_raw_u64(&f.cs.cr.zls_control)));
         agx_unpack(NULL, &f.cs.cr.zls_control, ZLS_CONTROL, zls);
         CHECK(zls.z_store);
         fixture_fini(&f);
      }

      /* 4. Resuming (zls_first_cs == NULL) CLEAR + DONT_CARE installs
       *    zls_control_last (loads forced, store dropped). */
      {
         struct test_fixture f;
         fixture_init(&f, chip, DRM_ASAHI_FEATURE_PARTIAL_ZLS_STORE);
         const VkCommandBuffer cb = hk_cmd_buffer_to_handle(&f.cmd);
         VkRenderingAttachmentInfo z_att = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = hk_image_view_to_handle(&d32_msaa_view),
            .imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
            .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
         };
         VkRenderingInfo info = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
            .flags = VK_RENDERING_RESUMING_BIT,
            .renderArea = {.extent = {128, 128}},
            .layerCount = 1,
            .pDepthAttachment = &z_att,
         };
         struct hk_rendering_state *render = &f.cmd.state.gfx.render;
         if (seed_empty_bg_eot_cache(&f, &info, 4))
            return 1;

         hk_CmdBeginRendering(cb, &info);
         CHECK(render->zls_precise);
         CHECK(render->zls_first_cs == NULL);
         f.cs.cr = render->cr;
         f.cmd.current_cs.gfx = &f.cs;
         render->g17p_zls_touched = VK_IMAGE_ASPECT_DEPTH_BIT;
         render->g17p_zls_written = VK_IMAGE_ASPECT_DEPTH_BIT;

         hk_CmdEndRendering2KHR(cb, &end);
         CHECK(tier3_ring_admits_zls(zls_raw_u64(&f.cs.cr.zls_control)));
         agx_unpack(NULL, &f.cs.cr.zls_control, ZLS_CONTROL, zls);
         CHECK(zls.z_load && !zls.z_store);
         fixture_fini(&f);
      }

      /* 5. MSAA depth resolve with STORE_OP_DONT_CARE must retain z_store so
       *    post-pass resolve reads the rendered depth samples. */
      {
         struct test_fixture f;
         fixture_init(&f, chip, DRM_ASAHI_FEATURE_PARTIAL_ZLS_STORE);
         const VkCommandBuffer cb = hk_cmd_buffer_to_handle(&f.cmd);
         VkRenderingAttachmentInfo z_att = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = hk_image_view_to_handle(&d32_msaa_view),
            .imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
            .resolveMode = VK_RESOLVE_MODE_SAMPLE_ZERO_BIT,
            .resolveImageView = hk_image_view_to_handle(&d32_resolve_view),
            .resolveImageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
            .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
         };
         VkRenderingInfo info = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
            .flags = VK_RENDERING_RESUMING_BIT,
            .renderArea = {.extent = {128, 128}},
            .layerCount = 1,
            .pDepthAttachment = &z_att,
         };
         struct hk_rendering_state *render = &f.cmd.state.gfx.render;
         if (seed_empty_bg_eot_cache(&f, &info, 4))
            return 1;

         const unsigned prev_resolves = meta_resolve_calls;
         hk_CmdBeginRendering(cb, &info);
         CHECK(render->zls_precise);
         CHECK(render->pending_zs_store_mask == 0);
         f.cs.cr = render->cr;
         f.cmd.current_cs.gfx = &f.cs;
         render->zls_first_cs = &f.cs;
         render->flags = 0;
         render->g17p_zls_touched = VK_IMAGE_ASPECT_DEPTH_BIT;
         render->g17p_zls_written = VK_IMAGE_ASPECT_DEPTH_BIT;

         hk_CmdEndRendering2KHR(cb, &end);
         CHECK(meta_resolve_calls == prev_resolves + 1);
         CHECK(tier3_ring_admits_zls(zls_raw_u64(&f.cs.cr.zls_control)));
         agx_unpack(NULL, &f.cs.cr.zls_control, ZLS_CONTROL, zls);
         CHECK(!zls.z_load && zls.z_store);
         fixture_fini(&f);
      }

      /* 6. CLEAR + STORE arms pending_zs_store_mask; killing dead stores later
       *    clears z_store/s_store while remaining Tier 3 ring-admitted. */
      {
         struct test_fixture f;
         fixture_init(&f, chip, DRM_ASAHI_FEATURE_PARTIAL_ZLS_STORE);
         const VkCommandBuffer cb = hk_cmd_buffer_to_handle(&f.cmd);
         VkRenderingAttachmentInfo z_att = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = hk_image_view_to_handle(&d32s8_view),
            .imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         };
         VkRenderingAttachmentInfo s_att = z_att;
         VkRenderingInfo info = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
            .flags = VK_RENDERING_RESUMING_BIT,
            .renderArea = {.extent = {128, 128}},
            .layerCount = 1,
            .pDepthAttachment = &z_att,
            .pStencilAttachment = &s_att,
         };
         struct hk_rendering_state *render = &f.cmd.state.gfx.render;
         if (seed_empty_bg_eot_cache(&f, &info, 1))
            return 1;

         hk_CmdBeginRendering(cb, &info);
         CHECK(render->zls_precise);
         CHECK(render->pending_zs_store_mask ==
               (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT));
         f.cs.cr = render->cr;
         f.cmd.current_cs.gfx = &f.cs;
         render->zls_first_cs = &f.cs;
         render->flags = 0;
         render->g17p_zls_touched =
            VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
         render->g17p_zls_written =
            VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;

         hk_CmdEndRendering2KHR(cb, &end);
         CHECK(f.cmd.state.pending_z_store.cs == &f.cs);
         CHECK(f.cmd.state.pending_z_store.aspects ==
               (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT));
         CHECK(tier3_ring_admits_zls(zls_raw_u64(&f.cs.cr.zls_control)));
         agx_unpack(NULL, &f.cs.cr.zls_control, ZLS_CONTROL, stored);
         CHECK(stored.z_store && stored.s_store);

         hk_kill_pending_z_store_aspects(&f.cmd, VK_IMAGE_ASPECT_DEPTH_BIT |
                                                    VK_IMAGE_ASPECT_STENCIL_BIT);
         CHECK(f.cmd.state.pending_z_store.cs == NULL);
         CHECK(tier3_ring_admits_zls(zls_raw_u64(&f.cs.cr.zls_control)));
         agx_unpack(NULL, &f.cs.cr.zls_control, ZLS_CONTROL, killed);
         CHECK(!killed.z_store && !killed.s_store);
         CHECK(killed.z_load_compress && killed.z_store_compress);
         CHECK(killed.s_load_compress && killed.s_store_compress);
         fixture_fini(&f);
      }

      /* 7. Fullscreen depth_covered on LOAD + DONT_CARE drops both z_load and
       *    z_store while preserving paired compression bits for JP3. */
      {
         struct test_fixture f;
         fixture_init(&f, chip, DRM_ASAHI_FEATURE_PARTIAL_ZLS_STORE);
         const VkCommandBuffer cb = hk_cmd_buffer_to_handle(&f.cmd);
         VkRenderingAttachmentInfo z_att = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = hk_image_view_to_handle(&d32_msaa_view),
            .imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
            .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
            .storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
         };
         VkRenderingInfo info = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
            .flags = VK_RENDERING_RESUMING_BIT,
            .renderArea = {.extent = {128, 128}},
            .layerCount = 1,
            .pDepthAttachment = &z_att,
         };
         struct hk_rendering_state *render = &f.cmd.state.gfx.render;
         if (seed_empty_bg_eot_cache(&f, &info, 4))
            return 1;

         hk_CmdBeginRendering(cb, &info);
         CHECK(render->zls_precise);
         f.cs.cr = render->cr;
         f.cmd.current_cs.gfx = &f.cs;
         render->zls_first_cs = &f.cs;
         render->flags = 0;
         render->depth_covered = true;
         render->g17p_zls_touched = VK_IMAGE_ASPECT_DEPTH_BIT;
         render->g17p_zls_written = VK_IMAGE_ASPECT_DEPTH_BIT;

         hk_CmdEndRendering2KHR(cb, &end);
         CHECK(tier3_ring_admits_zls(zls_raw_u64(&f.cs.cr.zls_control)));
         agx_unpack(NULL, &f.cs.cr.zls_control, ZLS_CONTROL, zls);
         CHECK(!zls.z_load && !zls.z_store);
         CHECK(zls.z_load_compress && zls.z_store_compress);
         fixture_fini(&f);
      }
   }

   return 0;
}

int
main(void)
{
   if (test_pack_zls_control_final_tier3_ring_admission() ||
       test_tier3_begin_end_rendering_zls_precise())
      return 1;

   printf("hk_partial_zls_store: %u checks passed\n", checks);
   return 0;
}
