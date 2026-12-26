/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 */
#undef NDEBUG
#include <assert.h>
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_image.h"
#include "hk_image_view.h"

int
main(void)
{
   static struct hk_device dev;
   static struct hk_cmd_buffer cmd;
   dev.dev.chip = AGX_CHIP_G16G;
   cmd.vk.base.device = &dev.vk;
   VkRenderingAttachmentInfo att[HK_MAX_RTS] = {0};
   for (unsigned i = 0; i < HK_MAX_RTS; ++i) {
      att[i].sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
      att[i].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
   }
   VkRenderingInfo info = {.sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
                           .pColorAttachments = att};
   const unsigned empty_size = hk_g17p_bg_eot_cache_get(&cmd, &info, false)->key_size;
   info.colorAttachmentCount = 1;
   struct hk_g17p_bg_eot_cache_entry *one =
      hk_g17p_bg_eot_cache_get(&cmd, &info, false);
   const unsigned slot_size = one->key_size - empty_size;
   assert(slot_size > 0);
   att[1].clearValue.color.uint32[0] = 1;
   assert(hk_g17p_bg_eot_cache_get(&cmd, &info, false) == one);
   assert(hk_g17p_bg_eot_cache_get(&cmd, &info, true) != one);

   info.colorAttachmentCount = HK_MAX_RTS;
   struct hk_g17p_bg_eot_cache_entry *all =
      hk_g17p_bg_eot_cache_get(&cmd, &info, false);
   assert(all->key_size == empty_size + HK_MAX_RTS * slot_size);
   att[HK_MAX_RTS - 1].clearValue.color.uint32[3]++;
   assert(hk_g17p_bg_eot_cache_get(&cmd, &info, false) != all);
   /* Slot 0 is unused. Changing only the resolve target or only the
    * resolve mode of the live attachment in slot 1 needs a different key.
    */
   struct hk_image_view color = {0}, resolve_a = {0}, resolve_b = {0};
   color.vk.base.type = resolve_a.vk.base.type = resolve_b.vk.base.type =
      VK_OBJECT_TYPE_IMAGE_VIEW;
   info.colorAttachmentCount = 2;
   att[1].imageView = hk_image_view_to_handle(&color);
   att[1].imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
   att[1].resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
   att[1].resolveImageView = hk_image_view_to_handle(&resolve_a);
   att[1].resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
   struct hk_g17p_bg_eot_cache_entry *resolve =
      hk_g17p_bg_eot_cache_get(&cmd, &info, false);

   att[1].resolveImageView = hk_image_view_to_handle(&resolve_b);
   assert(hk_g17p_bg_eot_cache_get(&cmd, &info, false) != resolve);
   att[1].resolveImageView = hk_image_view_to_handle(&resolve_a);
   assert(hk_g17p_bg_eot_cache_get(&cmd, &info, false) == resolve);
   att[1].resolveMode = VK_RESOLVE_MODE_SAMPLE_ZERO_BIT;
   assert(hk_g17p_bg_eot_cache_get(&cmd, &info, false) != resolve);

   /* AGX2 (M1/M2) participates in the BG/EOT cache and keys on
    * agx2_resolve_mask so hardware vs fallback resolves stay distinct. */
   const enum agx_chip agx2_chips[] = {AGX_CHIP_G13G, AGX_CHIP_G14G};
   for (unsigned i = 0; i < ARRAY_SIZE(agx2_chips); ++i) {
      memset(&cmd.g17p_bg_eot_cache, 0, sizeof(cmd.g17p_bg_eot_cache));
      cmd.g17p_bg_eot_cache_next = 0;
      dev.dev.chip = agx2_chips[i];
      cmd.state.gfx.render.agx2_resolve_mask = 0;
      struct hk_g17p_bg_eot_cache_entry *e0 =
         hk_g17p_bg_eot_cache_get(&cmd, &info, false);
      assert(e0 != NULL);
      assert(hk_g17p_bg_eot_cache_get(&cmd, &info, false) == e0);
      cmd.state.gfx.render.agx2_resolve_mask = BITFIELD_BIT(1);
      struct hk_g17p_bg_eot_cache_entry *e1 =
         hk_g17p_bg_eot_cache_get(&cmd, &info, false);
      assert(e1 != NULL && e1 != e0);
      assert(hk_g17p_bg_eot_cache_get(&cmd, &info, false) == e1);
   }

   /* G18G participates in both the per-command-buffer and device-lifetime
    * BG/EOT caches, following HAL300's single-RT non-resolving device-cache
    * admission gate. */
   {
      memset(&cmd.g17p_bg_eot_cache, 0, sizeof(cmd.g17p_bg_eot_cache));
      cmd.g17p_bg_eot_cache_next = 0;
      cmd.g17p_bg_eot_cache_used = false;
      cmd.state.gfx.render.agx2_resolve_mask = 0;
      cmd.state.gfx.render.cr.layers = 1;
      dev.dev.chip = AGX_CHIP_G18G;
      hk_g17p_bg_eot_dev_cache_init(&dev);
      assert(dev.g17p_bg_eot_dev_cache != NULL);

      /* Single-RT non-resolving pass gets a device-lifetime entry that a fresh
       * command buffer reuses. */
      struct hk_image img = {
         .vk = {
            .base.type = VK_OBJECT_TYPE_IMAGE,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .format = VK_FORMAT_R8G8B8A8_UNORM,
         },
      };
      struct hk_image_view single_view = {
         .vk = {
            .base.type = VK_OBJECT_TYPE_IMAGE_VIEW,
            .image = &img.vk,
            .format = VK_FORMAT_R8G8B8A8_UNORM,
         },
      };
      VkRenderingAttachmentInfo single_att = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = hk_image_view_to_handle(&single_view),
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      VkRenderingInfo single_info = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .colorAttachmentCount = 1,
         .pColorAttachments = &single_att,
      };
      cmd.state.gfx.render.color_att[0].iview = &single_view;
      cmd.state.gfx.render.tilebuffer = agx_build_tilebuffer_layout_resident(
         (enum pipe_format[]){PIPE_FORMAT_R8G8B8A8_UNORM}, 1, 1, false,
         AGX_MAX_RENDER_TARGETS * 16, 65536, 2048, 0);

      struct hk_g17p_bg_eot_cache_entry *g0 =
         hk_g17p_bg_eot_cache_get(&cmd, &single_info, false);
      assert(g0 != NULL && g0->dev_entry != NULL);
      struct hk_g17p_bg_eot_dev_entry *g0_dev = g0->dev_entry;
      assert(hk_g17p_bg_eot_cache_get(&cmd, &single_info, false) == g0);

      /* Resetting per-cmdbuf cache still hits the same device-lifetime entry. */
      memset(&cmd.g17p_bg_eot_cache, 0, sizeof(cmd.g17p_bg_eot_cache));
      cmd.g17p_bg_eot_cache_next = 0;
      cmd.g17p_bg_eot_cache_used = false;
      struct hk_g17p_bg_eot_cache_entry *g1 =
         hk_g17p_bg_eot_cache_get(&cmd, &single_info, false);
      assert(g1 != NULL && g1->dev_entry == g0_dev);

      /* G18G does not use raw32 background loads, so the device-cache key must
       * hash the typed background descriptor rather than background_raw32_desc. */
      single_view.planes[0].background_raw32 = true;
      single_view.planes[0].background_raw32_desc.opaque[0] ^= 1u;
      memset(&cmd.g17p_bg_eot_cache, 0, sizeof(cmd.g17p_bg_eot_cache));
      cmd.g17p_bg_eot_cache_next = 0;
      cmd.g17p_bg_eot_cache_used = false;
      struct hk_g17p_bg_eot_cache_entry *g_raw32 =
         hk_g17p_bg_eot_cache_get(&cmd, &single_info, false);
      assert(g_raw32 != NULL && g_raw32->dev_entry == g0_dev);

      single_view.planes[0].background.opaque[0] ^= 1u;
      memset(&cmd.g17p_bg_eot_cache, 0, sizeof(cmd.g17p_bg_eot_cache));
      cmd.g17p_bg_eot_cache_next = 0;
      cmd.g17p_bg_eot_cache_used = false;
      struct hk_g17p_bg_eot_cache_entry *g_bg =
         hk_g17p_bg_eot_cache_get(&cmd, &single_info, false);
      assert(g_bg != NULL && g_bg->dev_entry != NULL &&
             g_bg->dev_entry != g0_dev);

      /* Resolving pass stays per-cmdbuf only (no device-lifetime entry),
       * matching M5's HAL300 gate. */
      single_att.resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
      single_att.resolveImageView = hk_image_view_to_handle(&resolve_a);
      struct hk_g17p_bg_eot_cache_entry *g_res =
         hk_g17p_bg_eot_cache_get(&cmd, &single_info, false);
      assert(g_res != NULL && g_res->dev_entry == NULL);

      /* Multi-RT pass stays per-cmdbuf only (no device-lifetime entry). */
      struct hk_g17p_bg_eot_cache_entry *g_mrt =
         hk_g17p_bg_eot_cache_get(&cmd, &info, false);
      assert(g_mrt != NULL && g_mrt->dev_entry == NULL);

      /* Gen9 compressed g17p_storage_decomp R11G11B10F view with
       * background_raw32=true uses typed compressed background when
       * g17p_uncompressed_eot==false and raw32 uncompressed background when
       * g17p_uncompressed_eot==true, hashing to distinct device-cache entries. */
      dev.dev.chip = AGX_CHIP_G16G;
      img.vk.image_type = VK_IMAGE_TYPE_2D;
      img.vk.format = VK_FORMAT_B10G11R11_UFLOAT_PACK32;
      img.vk.extent = (VkExtent3D){64, 64, 1};
      img.vk.mip_levels = 1;
      img.vk.array_layers = 1;
      img.plane_count = 1;
      img.g17p_storage_decomp = true;
      img.planes[0].addr = UINT64_C(0x10000000);
      img.planes[0].layout = (struct ail_layout){
         .width_px = 64,
         .height_px = 64,
         .depth_px = 1,
         .sample_count_sa = 1,
         .levels = 1,
         .tiling = AIL_TILING_GPU,
         .format = PIPE_FORMAT_R11G11B10_FLOAT,
         .compressed = true,
      };
      ail_make_miptree(&img.planes[0].layout);
      single_view.vk.view_type = VK_IMAGE_VIEW_TYPE_2D;
      single_view.vk.format = VK_FORMAT_B10G11R11_UFLOAT_PACK32;
      single_view.vk.aspects = VK_IMAGE_ASPECT_COLOR_BIT;
      single_view.vk.base_mip_level = 0;
      single_view.vk.level_count = 1;
      single_view.vk.base_array_layer = 0;
      single_view.vk.layer_count = 1;
      single_view.vk.extent = (VkExtent3D){64, 64, 1};
      single_view.plane_count = 1;
      single_view.planes[0].background_raw32 = true;
      single_view.planes[0].background.opaque[0] = 0x11111111u;
      single_view.planes[0].background_raw32_desc.opaque[0] = 0x22222222u;
      single_att.resolveMode = VK_RESOLVE_MODE_NONE;
      single_att.resolveImageView = VK_NULL_HANDLE;
      single_att.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
      cmd.state.gfx.render.tilebuffer = agx_build_tilebuffer_layout_resident(
         (enum pipe_format[]){PIPE_FORMAT_R11G11B10_FLOAT}, 1, 1, false,
         AGX_MAX_RENDER_TARGETS * 16, 65536, 2048, 0);

      cmd.state.gfx.render.color_att[0].g17p_uncompressed_eot = false;
      memset(&cmd.g17p_bg_eot_cache, 0, sizeof(cmd.g17p_bg_eot_cache));
      cmd.g17p_bg_eot_cache_next = 0;
      cmd.g17p_bg_eot_cache_used = false;
      struct hk_g17p_bg_eot_cache_entry *g_comp =
         hk_g17p_bg_eot_cache_get(&cmd, &single_info, false);
      assert(g_comp != NULL && g_comp->dev_entry != NULL);
      struct hk_g17p_bg_eot_dev_entry *g_comp_dev = g_comp->dev_entry;

      /* Toggling g17p_uncompressed_eot within the SAME CB hits a distinct
       * per-CB cache entry as well as a distinct device-cache entry. */
      cmd.state.gfx.render.color_att[0].g17p_uncompressed_eot = true;
      struct hk_g17p_bg_eot_cache_entry *g_uncomp_same_cb =
         hk_g17p_bg_eot_cache_get(&cmd, &single_info, false);
      assert(g_uncomp_same_cb != NULL && g_uncomp_same_cb != g_comp &&
             g_uncomp_same_cb->dev_entry != NULL &&
             g_uncomp_same_cb->dev_entry != g_comp_dev);
      struct hk_g17p_bg_eot_dev_entry *g_uncomp_same_cb_dev =
         g_uncomp_same_cb->dev_entry;

      /* Mutating background_raw32_desc does NOT affect compressed pass. */
      cmd.state.gfx.render.color_att[0].g17p_uncompressed_eot = false;
      single_view.planes[0].background_raw32_desc.opaque[0] ^= 1u;
      memset(&cmd.g17p_bg_eot_cache, 0, sizeof(cmd.g17p_bg_eot_cache));
      cmd.g17p_bg_eot_cache_next = 0;
      cmd.g17p_bg_eot_cache_used = false;
      struct hk_g17p_bg_eot_cache_entry *g_comp2 =
         hk_g17p_bg_eot_cache_get(&cmd, &single_info, false);
      assert(g_comp2 != NULL && g_comp2->dev_entry == g_comp_dev);

      /* Switching g17p_uncompressed_eot=true enables raw32_bg -> distinct
       * device-cache entry sensitive to background_raw32_desc. */
      cmd.state.gfx.render.color_att[0].g17p_uncompressed_eot = true;
      memset(&cmd.g17p_bg_eot_cache, 0, sizeof(cmd.g17p_bg_eot_cache));
      cmd.g17p_bg_eot_cache_next = 0;
      cmd.g17p_bg_eot_cache_used = false;
      struct hk_g17p_bg_eot_cache_entry *g_uncomp =
         hk_g17p_bg_eot_cache_get(&cmd, &single_info, false);
      assert(g_uncomp != NULL && g_uncomp->dev_entry != NULL &&
             g_uncomp->dev_entry != g_comp_dev &&
             g_uncomp->dev_entry != g_uncomp_same_cb_dev);
      struct hk_g17p_bg_eot_dev_entry *g_uncomp_dev = g_uncomp->dev_entry;

      single_view.planes[0].background_raw32_desc.opaque[0] ^= 1u;
      memset(&cmd.g17p_bg_eot_cache, 0, sizeof(cmd.g17p_bg_eot_cache));
      cmd.g17p_bg_eot_cache_next = 0;
      cmd.g17p_bg_eot_cache_used = false;
      struct hk_g17p_bg_eot_cache_entry *g_uncomp2 =
         hk_g17p_bg_eot_cache_get(&cmd, &single_info, false);
      assert(g_uncomp2 != NULL && g_uncomp2->dev_entry != NULL &&
             g_uncomp2->dev_entry != g_uncomp_dev &&
             g_uncomp2->dev_entry == g_uncomp_same_cb_dev);

      hk_g17p_bg_eot_dev_cache_finish(&dev);
      assert(dev.g17p_bg_eot_dev_cache == NULL);
   }

   /* Render-pass template signature matching for consecutive-pass dirty-state
    * elision: identical depth-only cascades and identical color passes match,
    * while every pipeline/FBL-affecting change invalidates the match. */
   {
      struct hk_rendering_state r_a = {0}, r_b = {0};
      r_a.active_depth = true;
      r_a.depth_att.vk_format = VK_FORMAT_D32_SFLOAT;
      r_a.depth_att.layout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
      r_a.tilebuffer = agx_build_tilebuffer_layout_resident(
         NULL, 0, 1, false, AGX_MAX_RENDER_TARGETS * 16, 65536, 2048, 0);
      r_b = r_a;

      struct hk_render_pass_template_sig sig_a, sig_b;
      hk_render_pass_template_build(&r_a, &sig_a);
      hk_render_pass_template_build(&r_b, &sig_b);
      assert(hk_render_pass_template_matches(&sig_a, &sig_b));

      /* Uninitialized signature never matches. */
      struct hk_render_pass_template_sig sig_empty = {0};
      assert(!hk_render_pass_template_matches(&sig_empty, &sig_a));

      /* Depth layout change (affects FBL twin selection) must mismatch. */
      r_b.depth_att.layout = VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL;
      hk_render_pass_template_build(&r_b, &sig_b);
      assert(!hk_render_pass_template_matches(&sig_a, &sig_b));
      r_b.depth_att.layout = r_a.depth_att.layout;

      /* Depth format change must mismatch. */
      r_b.depth_att.vk_format = VK_FORMAT_D16_UNORM;
      hk_render_pass_template_build(&r_b, &sig_b);
      assert(!hk_render_pass_template_matches(&sig_a, &sig_b));
      r_b.depth_att.vk_format = r_a.depth_att.vk_format;

      /* Stencil presence / layout change must mismatch. */
      r_b.active_stencil = true;
      r_b.stencil_att.vk_format = VK_FORMAT_S8_UINT;
      r_b.stencil_att.layout = VK_IMAGE_LAYOUT_STENCIL_ATTACHMENT_OPTIMAL;
      hk_render_pass_template_build(&r_b, &sig_b);
      assert(!hk_render_pass_template_matches(&sig_a, &sig_b));
      r_b = r_a;

      /* Multiview mask change must mismatch. */
      r_b.view_mask = 0x3;
      hk_render_pass_template_build(&r_b, &sig_b);
      assert(!hk_render_pass_template_matches(&sig_a, &sig_b));
      r_b = r_a;

      /* Identical color pass (different render area / load_op) must match;
       * changing color format, count, active mask, or sample count must not. */
      r_a.color_att_count = 1;
      r_a.active_color_mask = 1;
      r_a.color_att[0].vk_format = VK_FORMAT_R16G16B16A16_SFLOAT;
      r_a.tilebuffer = agx_build_tilebuffer_layout_resident(
         (enum pipe_format[]){PIPE_FORMAT_R16G16B16A16_FLOAT}, 1, 1, false,
         AGX_MAX_RENDER_TARGETS * 16, 65536, 2048, 0);
      r_b = r_a;
      r_b.area.extent.width = 512;
      r_b.color_att[0].load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
      hk_render_pass_template_build(&r_a, &sig_a);
      hk_render_pass_template_build(&r_b, &sig_b);
      assert(hk_render_pass_template_matches(&sig_a, &sig_b));

      r_b.color_att[0].vk_format = VK_FORMAT_R8G8B8A8_UNORM;
      hk_render_pass_template_build(&r_b, &sig_b);
      assert(!hk_render_pass_template_matches(&sig_a, &sig_b));

      r_b = r_a;
      r_b.tilebuffer = agx_build_tilebuffer_layout_resident(
         (enum pipe_format[]){PIPE_FORMAT_R16G16B16A16_FLOAT}, 1, 4, false,
         AGX_MAX_RENDER_TARGETS * 16, 65536, 2048, 0);
      hk_render_pass_template_build(&r_b, &sig_b);
      assert(!hk_render_pass_template_matches(&sig_a, &sig_b));
   }
   return 0;
}
