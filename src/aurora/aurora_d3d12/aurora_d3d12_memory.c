/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * D3D12 Heaps, Resources (0003/0030/0075/0088), Residency, Mapping,
 * Exact Honeykrisp Memory Requirements, and Zero-Copy WDDM Allocation Import.
 */

#include "aurora_d3d12.h"
#include "vk_internal_exts.h"

#include <stdlib.h>
#include <string.h>

static uint64_t
align_up_u64(uint64_t v, uint64_t a)
{
   if (a <= 1u)
      return v;
   return (v + a - 1u) & ~(a - 1u);
}

static VkBufferUsageFlags
default_vk_buffer_usage(const struct aurora_d3d12_device *dev)
{
   VkBufferUsageFlags u =
      VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
      VK_BUFFER_USAGE_TRANSFER_DST_BIT |
      VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT |
      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
      VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT |
      VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT |
      VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
      VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
      VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
      VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
   if (dev && dev->vk_caps.ext_transform_feedback) {
      u |= VK_BUFFER_USAGE_TRANSFORM_FEEDBACK_BUFFER_BIT_EXT |
           VK_BUFFER_USAGE_TRANSFORM_FEEDBACK_COUNTER_BUFFER_BIT_EXT;
   }
   if (dev && dev->vk_caps.ext_conditional_rendering)
      u |= VK_BUFFER_USAGE_CONDITIONAL_RENDERING_BIT_EXT;
   if (dev && dev->vk_caps.ext_accel_struct) {
      u |= VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR |
           VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
   }
   if (dev && dev->vk_caps.ext_ray_tracing_pipeline)
      u |= VK_BUFFER_USAGE_SHADER_BINDING_TABLE_BIT_KHR;
   return u;
}

static VkFormat
pick_image_vk_format(const D3D12DDIARG_CREATERESOURCE_0003 *d)
{
   bool is_ds = aurora_d3d12_format_is_depth_stencil(d->Format) ||
                (d->Flags & D3D12DDI_RESOURCE_FLAG_0003_DEPTH_STENCIL);
   if (is_ds) {
      if (d->Format == DXGI_FORMAT_R32_TYPELESS)
         return VK_FORMAT_D32_SFLOAT;
      if (d->Format == DXGI_FORMAT_R16_TYPELESS)
         return VK_FORMAT_D16_UNORM;
      if (d->Format == DXGI_FORMAT_R32G8X24_TYPELESS ||
          d->Format == DXGI_FORMAT_D32_FLOAT_S8X24_UINT ||
          d->Format == DXGI_FORMAT_R24G8_TYPELESS ||
          d->Format == DXGI_FORMAT_D24_UNORM_S8_UINT)
         return VK_FORMAT_D32_SFLOAT_S8_UINT;
   }
   VkFormat f = aurora_d3d12_dxgi_to_vk_format(d->Format);
   return (f != VK_FORMAT_UNDEFINED) ? f : VK_FORMAT_R8G8B8A8_UNORM;
}

static bool
dxgi_format_is_typeless(DXGI_FORMAT fmt)
{
   switch (fmt) {
   case DXGI_FORMAT_R32G32B32A32_TYPELESS:
   case DXGI_FORMAT_R32G32B32_TYPELESS:
   case DXGI_FORMAT_R16G16B16A16_TYPELESS:
   case DXGI_FORMAT_R32G32_TYPELESS:
   case DXGI_FORMAT_R32G8X24_TYPELESS:
   case DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS:
   case DXGI_FORMAT_X32_TYPELESS_G8X24_UINT:
   case DXGI_FORMAT_R10G10B10A2_TYPELESS:
   case DXGI_FORMAT_R8G8B8A8_TYPELESS:
   case DXGI_FORMAT_R16G16_TYPELESS:
   case DXGI_FORMAT_R32_TYPELESS:
   case DXGI_FORMAT_R24G8_TYPELESS:
   case DXGI_FORMAT_R24_UNORM_X8_TYPELESS:
   case DXGI_FORMAT_X24_TYPELESS_G8_UINT:
   case DXGI_FORMAT_R8G8_TYPELESS:
   case DXGI_FORMAT_R16_TYPELESS:
   case DXGI_FORMAT_R8_TYPELESS:
   case DXGI_FORMAT_BC1_TYPELESS:
   case DXGI_FORMAT_BC2_TYPELESS:
   case DXGI_FORMAT_BC3_TYPELESS:
   case DXGI_FORMAT_BC4_TYPELESS:
   case DXGI_FORMAT_BC5_TYPELESS:
   case DXGI_FORMAT_B8G8R8A8_TYPELESS:
   case DXGI_FORMAT_B8G8R8X8_TYPELESS:
   case DXGI_FORMAT_BC6H_TYPELESS:
   case DXGI_FORMAT_BC7_TYPELESS:
      return true;
   default:
      return false;
   }
}

static uint32_t
fill_typeless_vk_formats(DXGI_FORMAT fmt, bool is_ds, VkFormat vk_fmt,
                         VkFormat *out, uint32_t cap)
{
   if (!out || cap == 0)
      return 0;
   if (is_ds) {
      /* Depth/stencil VkImages are always viewed with their DS VkFormat. */
      out[0] = vk_fmt;
      return 1u;
   }
   const VkFormat *src = NULL;
   uint32_t cnt = 0;
   static const VkFormat f_r32g32b32a32[] = {
      VK_FORMAT_R32G32B32A32_SFLOAT, VK_FORMAT_R32G32B32A32_UINT,
      VK_FORMAT_R32G32B32A32_SINT,
   };
   static const VkFormat f_r32g32b32[] = {
      VK_FORMAT_R32G32B32_SFLOAT, VK_FORMAT_R32G32B32_UINT,
      VK_FORMAT_R32G32B32_SINT,
   };
   static const VkFormat f_r16g16b16a16[] = {
      VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R16G16B16A16_UNORM,
      VK_FORMAT_R16G16B16A16_UINT, VK_FORMAT_R16G16B16A16_SNORM,
      VK_FORMAT_R16G16B16A16_SINT,
   };
   static const VkFormat f_r32g32[] = {
      VK_FORMAT_R32G32_SFLOAT, VK_FORMAT_R32G32_UINT, VK_FORMAT_R32G32_SINT,
   };
   static const VkFormat f_r10g10b10a2[] = {
      VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_FORMAT_A2B10G10R10_UINT_PACK32,
   };
   static const VkFormat f_r8g8b8a8[] = {
      VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_SRGB,
      VK_FORMAT_R8G8B8A8_UINT, VK_FORMAT_R8G8B8A8_SNORM,
      VK_FORMAT_R8G8B8A8_SINT,
   };
   static const VkFormat f_b8g8r8a8[] = {
      VK_FORMAT_B8G8R8A8_UNORM, VK_FORMAT_B8G8R8A8_SRGB,
   };
   static const VkFormat f_r16g16[] = {
      VK_FORMAT_R16G16_SFLOAT, VK_FORMAT_R16G16_UNORM, VK_FORMAT_R16G16_UINT,
      VK_FORMAT_R16G16_SNORM, VK_FORMAT_R16G16_SINT,
   };
   static const VkFormat f_r32[] = {
      VK_FORMAT_R32_SFLOAT, VK_FORMAT_R32_UINT, VK_FORMAT_R32_SINT,
   };
   static const VkFormat f_r8g8[] = {
      VK_FORMAT_R8G8_UNORM, VK_FORMAT_R8G8_UINT, VK_FORMAT_R8G8_SNORM,
      VK_FORMAT_R8G8_SINT,
   };
   static const VkFormat f_r16[] = {
      VK_FORMAT_R16_SFLOAT, VK_FORMAT_R16_UNORM, VK_FORMAT_R16_UINT,
      VK_FORMAT_R16_SNORM, VK_FORMAT_R16_SINT,
   };
   static const VkFormat f_r8[] = {
      VK_FORMAT_R8_UNORM, VK_FORMAT_R8_UINT, VK_FORMAT_R8_SNORM,
      VK_FORMAT_R8_SINT,
   };
   static const VkFormat f_bc1[] = {
      VK_FORMAT_BC1_RGBA_UNORM_BLOCK, VK_FORMAT_BC1_RGBA_SRGB_BLOCK,
   };
   static const VkFormat f_bc2[] = {
      VK_FORMAT_BC2_UNORM_BLOCK, VK_FORMAT_BC2_SRGB_BLOCK,
   };
   static const VkFormat f_bc3[] = {
      VK_FORMAT_BC3_UNORM_BLOCK, VK_FORMAT_BC3_SRGB_BLOCK,
   };
   static const VkFormat f_bc4[] = {
      VK_FORMAT_BC4_UNORM_BLOCK, VK_FORMAT_BC4_SNORM_BLOCK,
   };
   static const VkFormat f_bc5[] = {
      VK_FORMAT_BC5_UNORM_BLOCK, VK_FORMAT_BC5_SNORM_BLOCK,
   };
   static const VkFormat f_bc6h[] = {
      VK_FORMAT_BC6H_UFLOAT_BLOCK, VK_FORMAT_BC6H_SFLOAT_BLOCK,
   };
   static const VkFormat f_bc7[] = {
      VK_FORMAT_BC7_UNORM_BLOCK, VK_FORMAT_BC7_SRGB_BLOCK,
   };

   switch (fmt) {
   case DXGI_FORMAT_R32G32B32A32_TYPELESS: src = f_r32g32b32a32; cnt = ARRAY_SIZE(f_r32g32b32a32); break;
   case DXGI_FORMAT_R32G32B32_TYPELESS:    src = f_r32g32b32; cnt = ARRAY_SIZE(f_r32g32b32); break;
   case DXGI_FORMAT_R16G16B16A16_TYPELESS: src = f_r16g16b16a16; cnt = ARRAY_SIZE(f_r16g16b16a16); break;
   case DXGI_FORMAT_R32G32_TYPELESS:       src = f_r32g32; cnt = ARRAY_SIZE(f_r32g32); break;
   case DXGI_FORMAT_R10G10B10A2_TYPELESS:  src = f_r10g10b10a2; cnt = ARRAY_SIZE(f_r10g10b10a2); break;
   case DXGI_FORMAT_R8G8B8A8_TYPELESS:     src = f_r8g8b8a8; cnt = ARRAY_SIZE(f_r8g8b8a8); break;
   case DXGI_FORMAT_B8G8R8A8_TYPELESS:
   case DXGI_FORMAT_B8G8R8X8_TYPELESS:     src = f_b8g8r8a8; cnt = ARRAY_SIZE(f_b8g8r8a8); break;
   case DXGI_FORMAT_R16G16_TYPELESS:       src = f_r16g16; cnt = ARRAY_SIZE(f_r16g16); break;
   case DXGI_FORMAT_R32_TYPELESS:          src = f_r32; cnt = ARRAY_SIZE(f_r32); break;
   case DXGI_FORMAT_R8G8_TYPELESS:         src = f_r8g8; cnt = ARRAY_SIZE(f_r8g8); break;
   case DXGI_FORMAT_R16_TYPELESS:          src = f_r16; cnt = ARRAY_SIZE(f_r16); break;
   case DXGI_FORMAT_R8_TYPELESS:           src = f_r8; cnt = ARRAY_SIZE(f_r8); break;
   case DXGI_FORMAT_BC1_TYPELESS:          src = f_bc1; cnt = ARRAY_SIZE(f_bc1); break;
   case DXGI_FORMAT_BC2_TYPELESS:          src = f_bc2; cnt = ARRAY_SIZE(f_bc2); break;
   case DXGI_FORMAT_BC3_TYPELESS:          src = f_bc3; cnt = ARRAY_SIZE(f_bc3); break;
   case DXGI_FORMAT_BC4_TYPELESS:          src = f_bc4; cnt = ARRAY_SIZE(f_bc4); break;
   case DXGI_FORMAT_BC5_TYPELESS:          src = f_bc5; cnt = ARRAY_SIZE(f_bc5); break;
   case DXGI_FORMAT_BC6H_TYPELESS:         src = f_bc6h; cnt = ARRAY_SIZE(f_bc6h); break;
   case DXGI_FORMAT_BC7_TYPELESS:          src = f_bc7; cnt = ARRAY_SIZE(f_bc7); break;
   default:
      out[0] = vk_fmt;
      return 1u;
   }
   uint32_t n = cnt < cap ? cnt : cap;
   memcpy(out, src, n * sizeof(VkFormat));
   return n;
}

static uint32_t
calc_shared_linear_pitch(const D3D12DDIARG_CREATERESOURCE_0003 *d,
                         bool *out_align128)
{
   if (out_align128)
      *out_align128 = false;
   if (!d || d->ResourceType != D3D12DDI_RT_TEXTURE2D || d->Width == 0 ||
       aurora_d3d12_format_is_compressed(d->Format))
      return 0u;
   uint64_t bpp = aurora_d3d12_format_block_bytes(d->Format);
   if (bpp == 0u)
      return 0u;
   if (d->Width > (UINT32_MAX - 127u) / bpp)
      return 0u;
   uint64_t row_bytes = d->Width * bpp;
   if (row_bytes == 0u)
      return 0u;
   /* AGX linear texture strides must be 16-byte aligned (ail_initialize_linear).
    * Keep tight row_bytes whenever 16-byte aligned (e.g. 3024*4 = 12096 on
    * J514s) so DIRECT_SCANOUT / DCP and DWM (aurora_d3d11 OpenResource) share
    * exact tight pitch; only pad to 128 B (PITCH_ALIGN128) when tight pitch is
    * not 16-byte aligned. */
   if ((row_bytes & 15u) != 0u) {
      if (out_align128)
         *out_align128 = true;
      row_bytes = align_up_u64(row_bytes, 128u);
   }
   return (uint32_t)row_bytes;
}

static void
build_vk_image_ci(struct aurora_d3d12_device *dev,
                  const D3D12DDIARG_CREATERESOURCE_0003 *d,
                  bool is_primary,
                  bool is_placed,
                  uint32_t explicit_linear_stride_B,
                  uint32_t num_castable,
                  const DXGI_FORMAT *castable,
                  VkImageCreateInfo *out_ci,
                  VkImageFormatListCreateInfo *out_fmt_list,
                  struct wsi_image_create_info *out_wsi,
                  VkFormat *fmt_scratch,
                  uint32_t fmt_scratch_cap)
{
   VkFormat vk_fmt = pick_image_vk_format(d);
   VkImageType itype = VK_IMAGE_TYPE_2D;
   uint32_t depth = 1;
   uint32_t layers = d->DepthOrArraySize ? d->DepthOrArraySize : 1u;
   if (d->ResourceType == D3D12DDI_RT_TEXTURE1D) {
      itype = VK_IMAGE_TYPE_1D;
   } else if (d->ResourceType == D3D12DDI_RT_TEXTURE3D) {
      itype = VK_IMAGE_TYPE_3D;
      depth = layers;
      layers = 1u;
   }

   bool is_ds = aurora_d3d12_format_is_depth_stencil(d->Format) ||
                (d->Flags & D3D12DDI_RESOURCE_FLAG_0003_DEPTH_STENCIL);
   bool is_uav = !is_ds &&
                 ((d->Flags & D3D12DDI_RESOURCE_FLAG_0022_UNORDERED_ACCESS) != 0);
   VkImageUsageFlags usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                             VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                             VK_IMAGE_USAGE_SAMPLED_BIT;
   if (is_ds) {
      usage |= VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
   } else {
      if ((d->Flags & D3D12DDI_RESOURCE_FLAG_0003_RENDER_TARGET) || is_primary)
         usage |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
      if (is_uav)
         usage |= VK_IMAGE_USAGE_STORAGE_BIT;
   }

   bool use_linear = is_primary || (d->Layout == D3D12DDI_TL_ROW_MAJOR);
   uint32_t samples = d->SampleDesc.Count ? d->SampleDesc.Count : 1u;
   bool is_typeless = dxgi_format_is_typeless(d->Format);
   /* Concrete non-UAV, non-castable resources never need view format mutation;
    * omitting MUTABLE_FORMAT_BIT (and giving typeless/castable non-UAV images
    * a tight VkImageFormatListCreateInfo) enables AGX3 hardware lossless
    * compression. UAV textures keep unbounded mutability for raw uint clears
    * (clear_uav_common) and stay plain on Gen9 anyway. Only placed resources
    * may alias heap memory; omitting ALIAS_BIT on committed images avoids
    * hk_primary_image_ambiguous() v6 write-set refusals. */
   bool need_mutable = is_typeless || (num_castable > 0 && castable) || is_uav;

   VkImageCreateFlags iflags = 0;
   if (!use_linear) {
      iflags = VK_IMAGE_CREATE_EXTENDED_USAGE_BIT;
      if (need_mutable)
         iflags |= VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
      if (is_placed)
         iflags |= VK_IMAGE_CREATE_ALIAS_BIT;
      if (itype == VK_IMAGE_TYPE_2D && layers >= 6u && samples == 1u)
         iflags |= VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
      if (itype == VK_IMAGE_TYPE_3D) {
         iflags |= VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT;
         if (dev && dev->vk_caps.ext_image_2d_view_of_3d)
            iflags |= VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT;
      }
   }

   memset(out_ci, 0, sizeof(*out_ci));
   out_ci->sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
   out_ci->flags = iflags;
   out_ci->imageType = itype;
   out_ci->format = vk_fmt;
   out_ci->extent.width = (uint32_t)(d->Width ? d->Width : 1u);
   out_ci->extent.height = d->Height ? d->Height : 1u;
   out_ci->extent.depth = depth;
   out_ci->mipLevels = d->MipLevels ? d->MipLevels : 1u;
   out_ci->arrayLayers = layers;
   out_ci->samples = (VkSampleCountFlagBits)samples;
   out_ci->tiling = use_linear ? VK_IMAGE_TILING_LINEAR : VK_IMAGE_TILING_OPTIMAL;
   out_ci->usage = usage;
   out_ci->sharingMode = VK_SHARING_MODE_EXCLUSIVE;
   out_ci->initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

   if (out_fmt_list && fmt_scratch && fmt_scratch_cap > 0 &&
       need_mutable && !is_uav &&
       dev && dev->vk_caps.ext_image_format_list && !use_linear) {
      uint32_t n = 0;
      if (num_castable > 0 && castable) {
         fmt_scratch[n++] = vk_fmt;
         for (uint32_t i = 0; i < num_castable && n < fmt_scratch_cap; i++) {
            VkFormat cf = aurora_d3d12_dxgi_to_vk_format(castable[i]);
            if (cf == VK_FORMAT_UNDEFINED)
               continue;
            bool dup = false;
            for (uint32_t j = 0; j < n; j++) {
               if (fmt_scratch[j] == cf) { dup = true; break; }
            }
            if (!dup)
               fmt_scratch[n++] = cf;
         }
      } else if (is_typeless) {
         n = fill_typeless_vk_formats(d->Format, is_ds, vk_fmt,
                                      fmt_scratch, fmt_scratch_cap);
      }
      if (n > 0) {
         memset(out_fmt_list, 0, sizeof(*out_fmt_list));
         out_fmt_list->sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO;
         out_fmt_list->viewFormatCount = n;
         out_fmt_list->pViewFormats = fmt_scratch;
         out_ci->pNext = out_fmt_list;
      }
   }

   if (use_linear && explicit_linear_stride_B > 0u &&
       (explicit_linear_stride_B & 15u) == 0u && out_wsi) {
      memset(out_wsi, 0, sizeof(*out_wsi));
      out_wsi->sType = VK_STRUCTURE_TYPE_WSI_IMAGE_CREATE_INFO_MESA;
      out_wsi->pNext = out_ci->pNext;
      out_wsi->scanout = is_primary;
      out_wsi->explicit_linear_stride_B = explicit_linear_stride_B;
      out_ci->pNext = out_wsi;
   }
}

static bool
query_hk_image_mem_req(struct aurora_d3d12_device *dev,
                       const D3D12DDIARG_CREATERESOURCE_0003 *d,
                       bool is_primary,
                       bool is_shareable,
                       bool is_placed,
                       uint32_t explicit_linear_stride_B,
                       uint32_t num_castable,
                       const DXGI_FORMAT *castable,
                       VkMemoryRequirements *out_mr)
{
   if (!dev || !dev->hk_ready || !dev->vkt || !d ||
       d->ResourceType == D3D12DDI_RT_BUFFER)
      return false;
   (void)is_shareable;

   VkImageCreateInfo ici;
   VkImageFormatListCreateInfo flist;
   struct wsi_image_create_info wsi_ci;
   VkFormat fmts[32];
   build_vk_image_ci(dev, d, is_primary, is_placed, explicit_linear_stride_B,
                     num_castable, castable,
                     &ici, &flist, &wsi_ci, fmts, 32);

   /* Match aurora_d3d12_bind_resource_vk: tag all non-linear D3D12 images with
    * HK_AURORA_RUNTIME_RESOURCE_STYPE (0x7ff84159) so Borealis keeps them plain
    * tiled. D3D12 legacy resources have no UNDEFINED initial layout and may be
    * populated incrementally via partial subresource/box copies or scissored
    * draws on ALLOWNOTZEROED WDDM memory, where Gen9 2D compression metadata
    * would either stay uninitialized or be wiped on concurrent barrier paths. */
   VkBaseInStructure runtime_tag = {
      .sType = (VkStructureType)0x7ff84159u,
      .pNext = (ici.tiling == VK_IMAGE_TILING_OPTIMAL)
                  ? (const VkBaseInStructure *)ici.pNext
                  : NULL,
   };
   if (ici.tiling == VK_IMAGE_TILING_OPTIMAL)
      ici.pNext = &runtime_tag;

   VkImage tmp = VK_NULL_HANDLE;
   VkResult vr = dev->vkt->CreateImage(dev->vk_device, &ici, NULL, &tmp);
   if (vr != VK_SUCCESS && ici.tiling == VK_IMAGE_TILING_LINEAR) {
      ici.tiling = VK_IMAGE_TILING_OPTIMAL;
      runtime_tag.pNext = NULL;
      ici.pNext = &runtime_tag;
      vr = dev->vkt->CreateImage(dev->vk_device, &ici, NULL, &tmp);
   }
   if (vr != VK_SUCCESS || !tmp)
      return false;

   memset(out_mr, 0, sizeof(*out_mr));
   dev->vkt->GetImageMemoryRequirements(dev->vk_device, tmp, out_mr);
   dev->vkt->DestroyImage(dev->vk_device, tmp, NULL);
   return out_mr->size > 0;
}

static void
calc_resource_layout(struct aurora_d3d12_device *dev,
                     const D3D12DDIARG_CREATERESOURCE_0003 *desc,
                     bool is_primary,
                     bool is_shareable,
                     bool is_placed,
                     uint32_t num_castable,
                     const DXGI_FORMAT *castable,
                     uint64_t *out_size,
                     uint32_t *out_align,
                     uint32_t *out_row_pitch,
                     uint32_t *out_slice_pitch)
{
   uint32_t samples = desc->SampleDesc.Count ? desc->SampleDesc.Count : 1u;
   uint32_t align = (samples > 1u) ? (4u * 1024u * 1024u) : 65536u;
   uint64_t size = 0;
   uint32_t row_pitch = 0;
   uint32_t slice_pitch = 0;

   if (desc->ResourceType == D3D12DDI_RT_BUFFER) {
      align = 65536u;
      size = align_up_u64(desc->Width ? desc->Width : 64u, 65536u);
      row_pitch = (uint32_t)(desc->Width < UINT32_MAX ? desc->Width : UINT32_MAX);
      slice_pitch = row_pitch;
   } else {
      uint32_t block_bytes = aurora_d3d12_format_block_bytes(desc->Format);
      bool compressed = aurora_d3d12_format_is_compressed(desc->Format);
      uint32_t w = (uint32_t)(desc->Width ? desc->Width : 1u);
      uint32_t h = desc->Height ? desc->Height : 1u;
      uint32_t d = desc->DepthOrArraySize ? desc->DepthOrArraySize : 1u;
      uint32_t mips = desc->MipLevels ? desc->MipLevels : 1u;

      if (desc->pRowMajorLayout && desc->pRowMajorLayout->RowPitch > 0) {
         row_pitch = desc->pRowMajorLayout->RowPitch;
         uint32_t rows = compressed ? ((h + 3u) / 4u) : h;
         slice_pitch = desc->pRowMajorLayout->SlicePitch ?
            desc->pRowMajorLayout->SlicePitch : row_pitch * rows;
         size = (uint64_t)slice_pitch * d;
      } else {
         uint64_t total_per_slice = 0;
         for (uint32_t m = 0; m < mips; m++) {
            uint32_t mw = w >> m; if (mw < 1u) mw = 1u;
            uint32_t mh = h >> m; if (mh < 1u) mh = 1u;
            uint32_t md = (desc->ResourceType == D3D12DDI_RT_TEXTURE3D) ?
               (d >> m) : 1u;
            if (md < 1u) md = 1u;

            uint32_t rp, rows;
            if (compressed) {
               uint32_t bw = (mw + 3u) / 4u;
               uint32_t bh = (mh + 3u) / 4u;
               rp = (uint32_t)align_up_u64((uint64_t)bw * block_bytes, 256u);
               rows = bh;
            } else {
               rp = (uint32_t)align_up_u64((uint64_t)mw * block_bytes, 256u);
               rows = mh;
            }
            uint64_t sp = align_up_u64((uint64_t)rp * rows, 512u);
            if (m == 0) {
               row_pitch = rp;
               slice_pitch = (uint32_t)(sp < UINT32_MAX ? sp : UINT32_MAX);
            }
            total_per_slice += sp * md;
         }
         uint32_t array_slices =
            (desc->ResourceType == D3D12DDI_RT_TEXTURE3D) ? 1u : d;
         /* D24S8 maps to 2-plane D32S8 in Honeykrisp; account for stencil plane */
         uint64_t raw = total_per_slice * array_slices * samples;
         if (aurora_d3d12_format_has_stencil(desc->Format))
            raw += (raw / 2u) + 65536u;
         size = align_up_u64(raw + (raw / 4u) + 65536u, align);
      }

      /* Query Honeykrisp's exact hardware VkMemoryRequirements so BindImageMemory
       * NEVER fails due to underestimation (e.g. D24S8->D32S8, AIL tiling, mips). */
      uint32_t exp_stride = 0u;
      if (is_primary || (is_shareable && desc->Layout == D3D12DDI_TL_ROW_MAJOR))
         exp_stride = calc_shared_linear_pitch(desc, NULL);
      VkMemoryRequirements mr;
      if (query_hk_image_mem_req(dev, desc, is_primary, is_shareable, is_placed,
                                 exp_stride, num_castable, castable, &mr)) {
         uint64_t hk_sz = align_up_u64(mr.size, align);
         if (hk_sz > size || !is_primary)
            size = hk_sz;
         if (mr.alignment > align && mr.alignment <= (4u * 1024u * 1024u) &&
             (mr.alignment & (mr.alignment - 1u)) == 0)
            align = (uint32_t)mr.alignment;
      }

      if (size < align)
         size = align;
      size = align_up_u64(size, align);
   }

   if (out_size) *out_size = size;
   if (out_align) *out_align = align;
   if (out_row_pitch) *out_row_pitch = row_pitch;
   if (out_slice_pitch) *out_slice_pitch = slice_pitch;
}

/* =========================================================================
 * Resource VA Registry (for resolving CBV/VB/IB/Root GPU VAs -> VkBuffer)
 * ========================================================================= */
static inline uint64_t
res_va_span_bytes(const struct aurora_d3d12_resource *r)
{
   uint64_t span = r->is_buffer
      ? (r->desc.Width ? r->desc.Width : r->size)
      : r->size;
   if (span < r->vk_buffer_size)
      span = r->vk_buffer_size;
   return span;
}

static void
res_va_insert_locked(struct aurora_d3d12_device *dev,
                     struct aurora_d3d12_resource *res)
{
   /* Only buffer resources have D3D12 GPU virtual addresses (GetGPUVirtualAddress
    * is undefined/zero for textures). Keeping textures out of the VA registry
    * prevents aliased placed textures on a shared heap (e.g. D3D12MA / transient
    * frame-graph heaps) from shadowing placed buffers at overlapping VAs. */
   if (!dev || !res || !res->is_buffer || !res->vk_buffer ||
       res->gpu_va == 0 || dev->res_va_overflow)
      return;
   uint64_t start = res->gpu_va;
   uint64_t span = res_va_span_bytes(res);
   if (span == 0)
      return;
   uint64_t end = (start <= UINT64_MAX - span) ? (start + span) : UINT64_MAX;

   if (dev->res_va_count == dev->res_va_cap) {
      uint32_t ncap = dev->res_va_cap ? dev->res_va_cap * 2u : 128u;
      struct aurora_d3d12_va_entry *arr =
         (struct aurora_d3d12_va_entry *)realloc(
            dev->res_va_entries, ncap * sizeof(*arr));
      if (!arr) {
         dev->res_va_overflow = true;
         return;
      }
      dev->res_va_entries = arr;
      dev->res_va_cap = ncap;
   }

   struct aurora_d3d12_va_entry *entries = dev->res_va_entries;
   uint32_t lo = 0, hi = dev->res_va_count;
   while (lo < hi) {
      uint32_t mid = lo + ((hi - lo) >> 1);
      if (entries[mid].start < start ||
          (entries[mid].start == start && entries[mid].end < end))
         lo = mid + 1u;
      else
         hi = mid;
   }
   if (lo < dev->res_va_count) {
      memmove(&entries[lo + 1u], &entries[lo],
              (size_t)(dev->res_va_count - lo) * sizeof(*entries));
   }
   entries[lo].start = start;
   entries[lo].end = end;
   entries[lo].max_end = 0;
   entries[lo].res = res;
   dev->res_va_count++;

   uint64_t cur_max = (lo > 0) ? entries[lo - 1u].max_end : 0u;
   for (uint32_t i = lo; i < dev->res_va_count; i++) {
      if (entries[i].end > cur_max)
         cur_max = entries[i].end;
      if (i > lo && entries[i].max_end == cur_max)
         break;
      entries[i].max_end = cur_max;
   }
}

static void
res_va_remove_locked(struct aurora_d3d12_device *dev,
                     struct aurora_d3d12_resource *res)
{
   if (!dev || !res || !res->is_buffer || res->gpu_va == 0 ||
       dev->res_va_count == 0 || !dev->res_va_entries)
      return;
   struct aurora_d3d12_va_entry *entries = dev->res_va_entries;
   uint64_t start = res->gpu_va;
   uint32_t lo = 0, hi = dev->res_va_count;
   while (lo < hi) {
      uint32_t mid = lo + ((hi - lo) >> 1);
      if (entries[mid].start < start)
         lo = mid + 1u;
      else
         hi = mid;
   }
   uint32_t pos = UINT32_MAX;
   for (uint32_t i = lo; i < dev->res_va_count && entries[i].start == start; i++) {
      if (entries[i].res == res) {
         pos = i;
         break;
      }
   }
   if (pos == UINT32_MAX) {
      for (uint32_t i = 0; i < dev->res_va_count; i++) {
         if (entries[i].res == res) {
            pos = i;
            break;
         }
      }
   }
   if (pos == UINT32_MAX)
      return;

   if (pos + 1u < dev->res_va_count) {
      memmove(&entries[pos], &entries[pos + 1u],
              (size_t)(dev->res_va_count - 1u - pos) * sizeof(*entries));
   }
   dev->res_va_count--;

   uint64_t cur_max = (pos > 0) ? entries[pos - 1u].max_end : 0u;
   for (uint32_t i = pos; i < dev->res_va_count; i++) {
      if (entries[i].end > cur_max)
         cur_max = entries[i].end;
      if (entries[i].max_end == cur_max)
         break;
      entries[i].max_end = cur_max;
   }
}

static void
res_list_add(struct aurora_d3d12_device *dev, struct aurora_d3d12_resource *res)
{
   AcquireSRWLockExclusive(&dev->res_lock);
   res->next = dev->res_list;
   dev->res_list = res;
   res_va_insert_locked(dev, res);
   ReleaseSRWLockExclusive(&dev->res_lock);
}

struct aurora_d3d12_res_ref *
aurora_d3d12_res_ref_create(struct aurora_d3d12_resource *res)
{
   struct aurora_d3d12_res_ref *rr =
      (struct aurora_d3d12_res_ref *)calloc(1, sizeof(*rr));
   if (!rr)
      return NULL;
   rr->refcount = 1;
   rr->alive = 1;
   rr->res = res;
   return rr;
}

void
aurora_d3d12_res_ref_add(struct aurora_d3d12_res_ref *rr)
{
   if (rr)
      InterlockedIncrement(&rr->refcount);
}

void
aurora_d3d12_res_ref_release(struct aurora_d3d12_res_ref *rr)
{
   if (!rr)
      return;
   if (InterlockedDecrement(&rr->refcount) == 0)
      free(rr);
}

static void
res_list_remove(struct aurora_d3d12_device *dev,
                struct aurora_d3d12_resource *res)
{
   AcquireSRWLockExclusive(&dev->res_lock);
   res_va_remove_locked(dev, res);
   struct aurora_d3d12_resource **pp = &dev->res_list;
   while (*pp) {
      if (*pp == res) {
         *pp = res->next;
         res->next = NULL;
         break;
      }
      pp = &(*pp)->next;
   }
   if (res->ref) {
      res->ref->alive = 0;
      res->ref->res = NULL;
   }
   ReleaseSRWLockExclusive(&dev->res_lock);
}

static void
heap_list_add(struct aurora_d3d12_device *dev, struct aurora_d3d12_heap *heap)
{
   AcquireSRWLockExclusive(&dev->res_lock);
   heap->next = dev->heap_list;
   dev->heap_list = heap;
   ReleaseSRWLockExclusive(&dev->res_lock);
}

static void
heap_list_remove(struct aurora_d3d12_device *dev,
                 struct aurora_d3d12_heap *heap)
{
   AcquireSRWLockExclusive(&dev->res_lock);
   struct aurora_d3d12_heap **pp = &dev->heap_list;
   while (*pp) {
      if (*pp == heap) {
         *pp = heap->next;
         heap->next = NULL;
         break;
      }
      pp = &(*pp)->next;
   }
   ReleaseSRWLockExclusive(&dev->res_lock);
}

struct aurora_d3d12_resource *
aurora_d3d12_find_resource_by_va_locked(struct aurora_d3d12_device *dev,
                                        uint64_t gpu_va,
                                        uint64_t *out_offset)
{
   if (!dev || gpu_va == 0)
      return NULL;

   struct aurora_d3d12_resource *found = NULL;
   /* Only match buffer resources backed by a VkBuffer. When aliased placed
    * buffers overlap on the same heap, prefer an exact base-address match
    * (start == gpu_va) over an interior offset, and break ties by larger
    * remaining span so a smaller aliased buffer never truncates a larger one
    * bound with VK_WHOLE_SIZE. */
   bool best_exact = false;
   uint64_t best_rem = 0;
   uint64_t best_off = 0;

   if (!dev->res_va_overflow && dev->res_va_entries) {
      const struct aurora_d3d12_va_entry *entries = dev->res_va_entries;
      uint32_t lo = 0, hi = dev->res_va_count;
      while (lo < hi) {
         uint32_t mid = lo + ((hi - lo) >> 1);
         if (entries[mid].start <= gpu_va)
            lo = mid + 1u;
         else
            hi = mid;
      }
      uint32_t i = lo;
      while (i > 0) {
         --i;
         if (entries[i].max_end <= gpu_va)
            break;
         if (gpu_va < entries[i].end) {
            struct aurora_d3d12_resource *r = entries[i].res;
            if (!r || !r->is_buffer || !r->vk_buffer)
               continue;
            bool exact = (entries[i].start == gpu_va);
            uint64_t rem = entries[i].end - gpu_va;
            if (!found || (exact && !best_exact) ||
                (exact == best_exact && rem > best_rem)) {
               found = r;
               best_exact = exact;
               best_rem = rem;
               best_off = gpu_va - entries[i].start;
            }
         }
      }
      if (found && out_offset)
         *out_offset = best_off;
      return found;
   }

   for (struct aurora_d3d12_resource *r = dev->res_list; r; r = r->next) {
      if (r->is_buffer && r->vk_buffer && r->gpu_va != 0 && gpu_va >= r->gpu_va) {
         uint64_t span = res_va_span_bytes(r);
         uint64_t end = (r->gpu_va <= UINT64_MAX - span)
                           ? (r->gpu_va + span) : UINT64_MAX;
         if (gpu_va < end) {
            bool exact = (r->gpu_va == gpu_va);
            uint64_t rem = end - gpu_va;
            if (!found || (exact && !best_exact) ||
                (exact == best_exact && rem > best_rem)) {
               found = r;
               best_exact = exact;
               best_rem = rem;
               best_off = gpu_va - r->gpu_va;
            }
         }
      }
   }
   if (found && out_offset)
      *out_offset = best_off;
   return found;
}

struct aurora_d3d12_resource *
aurora_d3d12_find_resource_by_va(struct aurora_d3d12_device *dev,
                                 uint64_t gpu_va,
                                 uint64_t *out_offset)
{
   if (!dev || gpu_va == 0)
      return NULL;
   AcquireSRWLockShared(&dev->res_lock);
   struct aurora_d3d12_resource *found =
      aurora_d3d12_find_resource_by_va_locked(dev, gpu_va, out_offset);
   ReleaseSRWLockShared(&dev->res_lock);
   return found;
}

struct aurora_d3d12_res_ref *
aurora_d3d12_find_resource_ref_by_va(struct aurora_d3d12_device *dev,
                                     uint64_t gpu_va,
                                     uint64_t *out_offset)
{
   if (!dev || gpu_va == 0)
      return NULL;
   AcquireSRWLockShared(&dev->res_lock);
   struct aurora_d3d12_resource *found =
      aurora_d3d12_find_resource_by_va_locked(dev, gpu_va, out_offset);
   struct aurora_d3d12_res_ref *rr = found ? found->ref : NULL;
   aurora_d3d12_res_ref_add(rr);
   ReleaseSRWLockShared(&dev->res_lock);
   return rr;
}

/* =========================================================================
 * Helper: create WDDM allocation for a Heap and zero-copy import into HK
 * ========================================================================= */
static bool
init_state_is_copy_dest(uint32_t st, bool is_barrier_layout)
{
   if (is_barrier_layout) {
      return st == (uint32_t)D3D12DDI_BARRIER_LAYOUT_COPY_DEST ||
             st == (uint32_t)D3D12DDI_BARRIER_LAYOUT_DIRECT_QUEUE_COPY_DEST ||
             st == (uint32_t)D3D12DDI_BARRIER_LAYOUT_COMPUTE_QUEUE_COPY_DEST ||
             st == (uint32_t)D3D12DDI_BARRIER_LAYOUT_LEGACY_COPY_DEST;
   }
   return st == (uint32_t)D3D12DDI_RESOURCE_STATE_COPY_DEST;
}

static bool
init_state_is_gpu_write(uint32_t st, bool is_barrier_layout)
{
   if (is_barrier_layout) {
      return st == (uint32_t)D3D12DDI_BARRIER_LAYOUT_RENDER_TARGET ||
             st == (uint32_t)D3D12DDI_BARRIER_LAYOUT_UNORDERED_ACCESS ||
             st == (uint32_t)D3D12DDI_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE ||
             st == (uint32_t)D3D12DDI_BARRIER_LAYOUT_RESOLVE_DEST ||
             st == (uint32_t)D3D12DDI_BARRIER_LAYOUT_DIRECT_QUEUE_UNORDERED_ACCESS ||
             st == (uint32_t)D3D12DDI_BARRIER_LAYOUT_COMPUTE_QUEUE_UNORDERED_ACCESS ||
             init_state_is_copy_dest(st, true);
   }
   return (st & (D3D12DDI_RESOURCE_STATE_RENDER_TARGET |
                 D3D12DDI_RESOURCE_STATE_UNORDERED_ACCESS |
                 D3D12DDI_RESOURCE_STATE_DEPTH_WRITE |
                 D3D12DDI_RESOURCE_STATE_STREAM_OUT |
                 D3D12DDI_RESOURCE_STATE_COPY_DEST |
                 D3D12DDI_RESOURCE_STATE_RESOLVE_DEST)) != 0;
}

static bool
init_state_is_readback_safe(uint32_t st, bool is_barrier_layout)
{
   if (is_barrier_layout) {
      return st == (uint32_t)D3D12DDI_BARRIER_LAYOUT_UNDEFINED ||
             st == (uint32_t)D3D12DDI_BARRIER_LAYOUT_COMMON ||
             st == (uint32_t)D3D12DDI_BARRIER_LAYOUT_DIRECT_QUEUE_COMMON ||
             st == (uint32_t)D3D12DDI_BARRIER_LAYOUT_COMPUTE_QUEUE_COMMON ||
             init_state_is_copy_dest(st, true);
   }
   return st == (uint32_t)D3D12DDI_RESOURCE_STATE_COPY_DEST ||
          st == (uint32_t)D3D12DDI_RESOURCE_STATE_COMMON;
}

static bool
pe_rva_to_file_offset(const IMAGE_SECTION_HEADER *secs, uint16_t num_secs,
                      uint32_t rva, uint64_t file_size, uint64_t *out_off)
{
   for (uint16_t i = 0; i < num_secs; i++) {
      uint32_t va = secs[i].VirtualAddress;
      uint32_t span = secs[i].Misc.VirtualSize > secs[i].SizeOfRawData
                         ? secs[i].Misc.VirtualSize
                         : secs[i].SizeOfRawData;
      if (rva >= va && (uint64_t)(rva - va) < (uint64_t)span) {
         uint64_t delta = (uint64_t)(rva - va);
         if (delta >= secs[i].SizeOfRawData)
            return false;
         uint64_t off = (uint64_t)secs[i].PointerToRawData + delta;
         if (off >= file_size)
            return false;
         *out_off = off;
         return true;
      }
   }
   return false;
}

/* Inspect a sibling AuroraD3D11*.dll PE export table without loading it into
 * the process. Returns: 1 = linear shared, 0 = tiled shared, -1 = not found. */
static int
probe_pe_d3d11_shared_layout(const wchar_t *path)
{
   HANDLE hf = CreateFileW(path, GENERIC_READ,
                           FILE_SHARE_READ | FILE_SHARE_DELETE,
                           NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
   if (hf == INVALID_HANDLE_VALUE)
      return -1;

   LARGE_INTEGER fsz;
   if (!GetFileSizeEx(hf, &fsz) || fsz.QuadPart < (LONGLONG)sizeof(IMAGE_DOS_HEADER)) {
      CloseHandle(hf);
      return -1;
   }
   uint64_t file_size = (uint64_t)fsz.QuadPart;
   HANDLE hm = CreateFileMappingW(hf, NULL, PAGE_READONLY, 0, 0, NULL);
   CloseHandle(hf);
   if (!hm)
      return -1;

   const uint8_t *base = (const uint8_t *)MapViewOfFile(hm, FILE_MAP_READ, 0, 0, 0);
   CloseHandle(hm);
   if (!base)
      return -1;

   int result = 0; /* Found DLL, assume legacy tiled unless linear export present */
   MEMORY_BASIC_INFORMATION mbi;
   if (!VirtualQuery(base, &mbi, sizeof(mbi)) ||
       mbi.RegionSize < sizeof(IMAGE_DOS_HEADER))
      goto out;
   if ((uint64_t)mbi.RegionSize < file_size)
      file_size = (uint64_t)mbi.RegionSize;
   const IMAGE_DOS_HEADER *dos = (const IMAGE_DOS_HEADER *)base;
   if (dos->e_magic != IMAGE_DOS_SIGNATURE || dos->e_lfanew < 0 ||
       (uint64_t)dos->e_lfanew + 24u > file_size)
      goto out;

   const uint8_t *nt = base + (uint64_t)dos->e_lfanew;
   uint32_t sig = 0;
   memcpy(&sig, nt, sizeof(sig));
   if (sig != IMAGE_NT_SIGNATURE)
      goto out;

   const IMAGE_FILE_HEADER *fh = (const IMAGE_FILE_HEADER *)(nt + 4u);
   uint64_t opt_off = (uint64_t)dos->e_lfanew + 4u + sizeof(IMAGE_FILE_HEADER);
   uint64_t sec_off = opt_off + fh->SizeOfOptionalHeader;
   if (sec_off + (uint64_t)fh->NumberOfSections * sizeof(IMAGE_SECTION_HEADER) > file_size ||
       fh->SizeOfOptionalHeader < 2u)
      goto out;

   uint16_t opt_magic = 0;
   memcpy(&opt_magic, base + opt_off, sizeof(opt_magic));
   uint32_t export_rva = 0;
   if (opt_magic == IMAGE_NT_OPTIONAL_HDR64_MAGIC &&
       fh->SizeOfOptionalHeader >= sizeof(IMAGE_OPTIONAL_HEADER64)) {
      const IMAGE_OPTIONAL_HEADER64 *oh =
         (const IMAGE_OPTIONAL_HEADER64 *)(base + opt_off);
      if (oh->NumberOfRvaAndSizes > IMAGE_DIRECTORY_ENTRY_EXPORT)
         export_rva = oh->DataDirectory[IMAGE_DIRECTORY_ENTRY_EXPORT].VirtualAddress;
   } else if (opt_magic == IMAGE_NT_OPTIONAL_HDR32_MAGIC &&
              fh->SizeOfOptionalHeader >= sizeof(IMAGE_OPTIONAL_HEADER32)) {
      const IMAGE_OPTIONAL_HEADER32 *oh =
         (const IMAGE_OPTIONAL_HEADER32 *)(base + opt_off);
      if (oh->NumberOfRvaAndSizes > IMAGE_DIRECTORY_ENTRY_EXPORT)
         export_rva = oh->DataDirectory[IMAGE_DIRECTORY_ENTRY_EXPORT].VirtualAddress;
   }
   if (export_rva == 0u)
      goto out;

   const IMAGE_SECTION_HEADER *secs =
      (const IMAGE_SECTION_HEADER *)(base + sec_off);
   uint64_t exp_off = 0;
   if (!pe_rva_to_file_offset(secs, fh->NumberOfSections, export_rva,
                              file_size, &exp_off) ||
       exp_off + sizeof(IMAGE_EXPORT_DIRECTORY) > file_size)
      goto out;

   const IMAGE_EXPORT_DIRECTORY *ed =
      (const IMAGE_EXPORT_DIRECTORY *)(base + exp_off);
   uint64_t names_off = 0;
   if (ed->NumberOfNames == 0u ||
       !pe_rva_to_file_offset(secs, fh->NumberOfSections, ed->AddressOfNames,
                              file_size, &names_off) ||
       names_off + (uint64_t)ed->NumberOfNames * sizeof(uint32_t) > file_size)
      goto out;

   const uint32_t *name_rvas = (const uint32_t *)(base + names_off);
   bool has_linear = false;
   bool has_tiled = false;
   for (uint32_t i = 0; i < ed->NumberOfNames; i++) {
      uint64_t n_off = 0;
      if (!pe_rva_to_file_offset(secs, fh->NumberOfSections, name_rvas[i],
                                 file_size, &n_off))
         continue;
      size_t max_len = (size_t)(file_size - n_off);
      const char *name = (const char *)(base + n_off);
      if (max_len >= sizeof("AuroraD3D11SupportsTiledShared") &&
          memcmp(name, "AuroraD3D11SupportsTiledShared",
                 sizeof("AuroraD3D11SupportsTiledShared")) == 0) {
         has_tiled = true;
         break;
      }
      if (max_len >= sizeof("AuroraD3D11IsLinearShared") &&
          memcmp(name, "AuroraD3D11IsLinearShared",
                 sizeof("AuroraD3D11IsLinearShared")) == 0) {
         has_linear = true;
      }
   }
   result = (!has_tiled && has_linear) ? 1 : 0;

out:
   UnmapViewOfFile(base);
   return result;
}

/* Match wsi_win32_d3d11_is_linear_shared(): detect whether the paired D3D11
 * UMD used by DWM/compositor opens composed shared 2D textures linearly (Mesa
 * AuroraD3D11, exporting AuroraD3D11IsLinearShared) or plain tiled (legacy
 * Glass Triton). Pure D3D12 apps do not load AuroraD3D11 in-process, so fall
 * back to inspecting the sibling DLL in our own DriverStore directory. */
static bool
aurora_d3d12_d3d11_is_linear_shared(void)
{
   static int cached = -1;
   int v = __atomic_load_n(&cached, __ATOMIC_ACQUIRE);
   if (v >= 0)
      return v != 0;

   const char *env = getenv("MESA_VK_WSI_D3D11_LINEAR_SHARED");
   if (env && env[0]) {
      bool ov = !(env[0] == '0' && env[1] == '\0');
      __atomic_store_n(&cached, ov ? 1 : 0, __ATOMIC_RELEASE);
      return ov;
   }

   bool linear = false;
   bool decided = false;

   if (GetModuleHandleA("dxvk_d3d11.dll") != NULL) {
      decided = true;
      linear = false;
   }

   if (!decided) {
      static const char *const kLoadedMods[] = {
         "AuroraD3D11Triton_arm64.dll",
         "AuroraD3D11Triton_ec.dll",
         "AuroraD3D11Triton_x86.dll",
         "AuroraD3D11Triton.dll",
         "AuroraD3D11_arm64.dll",
         "AuroraD3D11_ec.dll",
         "AuroraD3D11_x86.dll",
         "AuroraD3D11.dll",
      };
      typedef BOOL (WINAPI *PFN_AuroraD3D11Bool)(void);
      for (unsigned i = 0; i < ARRAY_SIZE(kLoadedMods); i++) {
         HMODULE mod = NULL;
         if (!GetModuleHandleExA(0, kLoadedMods[i], &mod) || !mod)
            continue;
         PFN_AuroraD3D11Bool tiled_fn =
            (PFN_AuroraD3D11Bool)GetProcAddress(mod, "AuroraD3D11SupportsTiledShared");
         if (tiled_fn && tiled_fn()) {
            linear = false;
            decided = true;
            FreeLibrary(mod);
            break;
         }
         PFN_AuroraD3D11Bool lin_fn =
            (PFN_AuroraD3D11Bool)GetProcAddress(mod, "AuroraD3D11IsLinearShared");
         if (lin_fn) {
            linear = (lin_fn() != FALSE);
            decided = true;
            FreeLibrary(mod);
            break;
         }
         FreeLibrary(mod);
         /* Legacy Triton module loaded without AuroraD3D11IsLinearShared. */
         if (strncmp(kLoadedMods[i], "AuroraD3D11Triton", 17) == 0) {
            linear = false;
            decided = true;
            break;
         }
      }
   }

   if (!decided) {
      HMODULE self = NULL;
      if (GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                             GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                             (LPCWSTR)&aurora_d3d12_d3d11_is_linear_shared,
                             &self) && self) {
         wchar_t dir[MAX_PATH];
         DWORD n = GetModuleFileNameW(self, dir, MAX_PATH);
         if (n > 0 && n < MAX_PATH) {
            wchar_t *slash = wcsrchr(dir, L'\\');
            if (!slash)
               slash = wcsrchr(dir, L'/');
            if (slash) {
               slash[1] = L'\0';
               static const wchar_t *const kSiblings[] = {
                  L"AuroraD3D11Triton_arm64.dll",
                  L"AuroraD3D11Triton_ec.dll",
                  L"AuroraD3D11Triton_x86.dll",
                  L"AuroraD3D11Triton.dll",
                  L"AuroraD3D11_arm64.dll",
                  L"AuroraD3D11_ec.dll",
                  L"AuroraD3D11_x86.dll",
                  L"AuroraD3D11.dll",
               };
               for (unsigned i = 0; i < ARRAY_SIZE(kSiblings); i++) {
                  wchar_t full[MAX_PATH];
                  if (wcslen(dir) + wcslen(kSiblings[i]) + 1u >= MAX_PATH)
                     continue;
                  wcscpy(full, dir);
                  wcscat(full, kSiblings[i]);
                  int pr = probe_pe_d3d11_shared_layout(full);
                  if (pr >= 0) {
                     linear = (pr != 0);
                     decided = true;
                     break;
                  }
               }
            }
         }
      }
   }

   /* Default to linear when no legacy Triton DLL was found, matching Mesa's
    * native AuroraD3D11 and AuroraD3D12 OpenHeapAndResource_0003. */
   if (!decided)
      linear = true;

   __atomic_store_n(&cached, linear ? 1 : 0, __ATOMIC_RELEASE);
   return linear;
}

static HRESULT
aurora_d3d12_alloc_heap_backing(struct aurora_d3d12_device *dev,
                                struct aurora_d3d12_heap *heap,
                                const D3D12DDIARG_CREATEHEAP_0001 *hdesc,
                                const D3D12DDIARG_CREATERESOURCE_0003 *rdesc,
                                bool is_barrier_layout,
                                uint32_t num_castable,
                                const DXGI_FORMAT *castable,
                                D3D12DDI_HRTRESOURCE hRTResource)
{
   bool want_primary = hdesc && (hdesc->Flags & D3D12DDI_HEAP_FLAG_PRIMARY);
   bool cpu_mappable =
      hdesc && (hdesc->CPUPageProperty == D3D12DDI_CPU_PAGE_PROPERTY_WRITE_COMBINE ||
                hdesc->CPUPageProperty == D3D12DDI_CPU_PAGE_PROPERTY_WRITE_BACK);
   /* D3D12Core sets D3D12DDI_HEAP_FLAG_COHERENT_SYSTEMWIDE on ALL CPU-visible
    * L0 heaps (UPLOAD, READBACK, CUSTOM WC/WB) even when D3D12_HEAP_FLAG_NONE
    * is passed, while D3D12 forbids D3D12_HEAP_FLAG_SHARED on CPU-visible
    * heaps (E_INVALIDARG). Only non-CPU-mappable heaps, primaries, and
    * explicit CROSS_ADAPTER resources are shareable. */
   bool want_shared =
      want_primary ||
      (rdesc && (rdesc->Flags & D3D12DDI_RESOURCE_FLAG_0003_CROSS_ADAPTER)) ||
      (!cpu_mappable && hdesc &&
       (hdesc->Flags & D3D12DDI_HEAP_FLAG_COHERENT_SYSTEMWIDE));
   bool gpu_only = !cpu_mappable;
   bool gpu_writable_tex =
      rdesc && rdesc->ResourceType != D3D12DDI_RT_BUFFER &&
      (rdesc->Flags &
       (D3D12DDI_RESOURCE_FLAG_0003_RENDER_TARGET |
        D3D12DDI_RESOURCE_FLAG_0003_DEPTH_STENCIL |
        D3D12DDI_RESOURCE_FLAG_0022_UNORDERED_ACCESS));
   bool readback_shaped =
      cpu_mappable && !want_shared && !want_primary && !gpu_writable_tex &&
      hdesc &&
      hdesc->CPUPageProperty == D3D12DDI_CPU_PAGE_PROPERTY_WRITE_BACK &&
      (!rdesc ||
       (rdesc->ResourceType == D3D12DDI_RT_BUFFER &&
        init_state_is_readback_safe((uint32_t)rdesc->InitialResourceState,
                                    is_barrier_layout)));
   bool initial_is_common =
      rdesc && !is_barrier_layout &&
      (uint32_t)rdesc->InitialResourceState == (uint32_t)D3D12DDI_RESOURCE_STATE_COMMON;
   bool upload_shaped =
      cpu_mappable && !want_shared && !want_primary && !gpu_writable_tex &&
      hdesc &&
      hdesc->CPUPageProperty == D3D12DDI_CPU_PAGE_PROPERTY_WRITE_COMBINE &&
      (!rdesc ||
       (rdesc->ResourceType == D3D12DDI_RT_BUFFER &&
        !initial_is_common &&
        !init_state_is_gpu_write((uint32_t)rdesc->InitialResourceState,
                                 is_barrier_layout)));
   struct hk_device *hk_dev =
      (dev->hk_ready && dev->vk_device)
         ? hk_device_from_handle(dev->vk_device) : NULL;
   const bool direct_wb_clean =
      hk_dev && hk_dev->dev.direct_wb_clean_supported;
   /* Keep CPU-mappable heaps uncached write-combined unless the KMD explicitly
    * advertises AGXW_IDENTITY_FEAT_DIRECT_WB_CLEAN (EL1 DC CVAC cleaning of
    * direct-mapped MmCached pages in v6 read_ranges), so ARM64 CPU reads and
    * writes to READBACK & persistently mapped UPLOAD heaps never see stale
    * un-snooped cache lines on older KMDs.
    * Mark non-shared GPU-only DEFAULT heaps NO_CPU_MAP (including UNKNOWN
    * CPUPageProperty) so KMD never treats Aperture-evicted textures/buffers as
    * CPU-visible shadow slabs and UMD never floods read_ranges (256-range /
    * 256 MiB cap) with GPU-only VRAM.
    * Mark private MEM_WRITE_WATCH UPLOAD and READBACK heaps EXPLICIT_CPU_SYNC
    * so KMD never sweeps untouched shadow pages in CpuAuthShadowHead on every
    * submit (dirty pages are declared explicitly in v6 read_ranges, and any
    * dynamically demoted heap restores ambient v6 read_ranges on UMD). */
   uint32_t kmd_flags = !want_shared
      ? AGXW_ALLOC_VM_PRIVATE
      : AGXW_ALLOC_SHAREABLE;
   if (gpu_only && !want_shared)
      kmd_flags |= AGXW_ALLOC_NO_CPU_MAP;
   else if (upload_shaped) {
      kmd_flags |= AGXW_ALLOC_EXPLICIT_CPU_SYNC;
      if (direct_wb_clean)
         kmd_flags |= AGXW_ALLOC_WRITEBACK;
   } else if (readback_shaped)
      kmd_flags |= AGXW_ALLOC_EXPLICIT_CPU_SYNC;
   bool is_shareable = (kmd_flags & AGXW_ALLOC_SHAREABLE) != 0;

   /* Match the paired D3D11 UMD used by DWM/compositor:
    * - Mesa's native AuroraD3D11 (AuroraD3D11IsLinearShared) and AuroraD3D12
    *   OpenHeapAndResource_0003 open ALL composed shared 2D swapchain textures
    *   LINEAR with pitch aurora_agxw_alloc_pitch_bpp() (setting PITCH_ALIGN128
    *   when tight row_bytes is not 16-byte aligned).
    * - Legacy Glass Triton (tritonOpenResourceNow) opens composed SHAREABLE
    *   non-PRIMARY surfaces plain tiled (VK_IMAGE_TILING_OPTIMAL) and only
    *   opens PRIMARY | DIRECT_SCANOUT surfaces linearly. */
   const bool linear_shared = aurora_d3d12_d3d11_is_linear_shared();
   bool linear_primary = false;
   uint32_t primary_row_bytes = 0u;
   if (want_primary && rdesc && rdesc->ResourceType == D3D12DDI_RT_TEXTURE2D) {
      bool bgra_primary =
         (rdesc->Format == DXGI_FORMAT_B8G8R8A8_UNORM ||
          rdesc->Format == DXGI_FORMAT_B8G8R8A8_UNORM_SRGB ||
          rdesc->Format == DXGI_FORMAT_B8G8R8X8_UNORM ||
          rdesc->Format == DXGI_FORMAT_B8G8R8X8_UNORM_SRGB);
      bool need_align128 = false;
      uint32_t row_bytes = calc_shared_linear_pitch(rdesc, &need_align128);
      uint32_t mips = rdesc->MipLevels ? rdesc->MipLevels : 1u;
      uint32_t layers = rdesc->DepthOrArraySize ? rdesc->DepthOrArraySize : 1u;
      uint32_t samples = rdesc->SampleDesc.Count ? rdesc->SampleDesc.Count : 1u;
      bool linear_shared_fmt_ok =
         !aurora_d3d12_format_is_compressed(rdesc->Format) &&
         !aurora_d3d12_format_is_depth_stencil(rdesc->Format) &&
         !(rdesc->Flags & D3D12DDI_RESOURCE_FLAG_0003_DEPTH_STENCIL) &&
         aurora_d3d12_format_plane_count(rdesc->Format) == 1u &&
         aurora_d3d12_dxgi_to_vk_format(rdesc->Format) != VK_FORMAT_UNDEFINED;
      bool direct_scanout = bgra_primary && gpu_only && !need_align128 &&
                            mips == 1u && layers == 1u && samples <= 1u &&
                            row_bytes > 0u && rdesc->Height > 0u;
      if (direct_scanout) {
         linear_primary = true;
         primary_row_bytes = row_bytes;
         kmd_flags &= ~(uint32_t)AGXW_ALLOC_WRITEBACK;
         kmd_flags |= AGXW_ALLOC_PRIMARY |
                      AGXW_ALLOC_DIRECT_SCANOUT |
                      AGXW_ALLOC_NO_CPU_MAP;
      } else if (linear_shared && mips == 1u && layers == 1u && samples <= 1u &&
                 linear_shared_fmt_ok && row_bytes > 0u && rdesc->Height > 0u) {
         linear_primary = true;
         primary_row_bytes = row_bytes;
         if (need_align128)
            kmd_flags |= AGXW_ALLOC_PITCH_ALIGN128;
      }
   }

   uint64_t byte_size = hdesc ? hdesc->ByteSize : 0;
   /* Always check Borealis's layout size for committed resources so the
    * implicit heap is never smaller than the bound VkImage requirement even if
    * the runtime passed a non-zero initial ByteSize. */
   if (rdesc) {
      uint64_t layout_size = 0;
      calc_resource_layout(dev, rdesc, linear_primary, is_shareable, false,
                           num_castable, castable,
                           &layout_size, NULL, NULL, NULL);
      if (byte_size == 0 || byte_size >= (UINT64_C(1) << 40) ||
          layout_size > byte_size)
         byte_size = layout_size;
   }
   if (byte_size == 0 || byte_size >= (UINT64_C(1) << 40))
      byte_size = 65536u;
   byte_size = align_up_u64(byte_size, 65536u);
   heap->size = byte_size;
   if (linear_primary) {
      heap->is_primary = true;
      uint64_t linear_sz = align_up_u64((uint64_t)primary_row_bytes * rdesc->Height, 65536u);
      if (linear_sz > byte_size)
         byte_size = linear_sz;
      heap->size = byte_size;
      heap->linear_row_pitch = primary_row_bytes;
   } else if ((kmd_flags & AGXW_ALLOC_SHAREABLE) && rdesc &&
              rdesc->ResourceType == D3D12DDI_RT_TEXTURE2D &&
              rdesc->Layout == D3D12DDI_TL_ROW_MAJOR) {
      bool need_align128 = false;
      uint32_t row_bytes = calc_shared_linear_pitch(rdesc, &need_align128);
      if (row_bytes > 0u) {
         if (need_align128)
            kmd_flags |= AGXW_ALLOC_PITCH_ALIGN128;
         heap->linear_row_pitch = row_bytes;
         uint64_t min_sz = align_up_u64((uint64_t)row_bytes * rdesc->Height, 65536u);
         if (byte_size < min_sz) {
            byte_size = min_sz;
            heap->size = byte_size;
         }
      }
   }
   heap->kmd_flags = kmd_flags;

   /* Pack standard_desc for shareable/primary 2D textures (DWM/DXGI scanout). */
   uint64_t standard_desc = 0;
   if ((kmd_flags & (AGXW_ALLOC_PRIMARY | AGXW_ALLOC_SHAREABLE)) &&
       rdesc && rdesc->ResourceType == D3D12DDI_RT_TEXTURE2D &&
       rdesc->Width > 0 && rdesc->Width <= AGXW_STANDARD_DESC_DIM_MASK &&
       rdesc->Height > 0 && rdesc->Height <= AGXW_STANDARD_DESC_DIM_MASK &&
       rdesc->Format > 0 && rdesc->Format <= AGXW_STANDARD_DESC_FORMAT_MASK) {
      uint32_t d3d9_fmt = 21u; /* D3DFMT_A8R8G8B8 */
      if (rdesc->Format == DXGI_FORMAT_R8G8B8A8_UNORM ||
          rdesc->Format == DXGI_FORMAT_R8G8B8A8_UNORM_SRGB ||
          rdesc->Format == DXGI_FORMAT_R8G8B8A8_TYPELESS)
         d3d9_fmt = 32u;
      else if (rdesc->Format == DXGI_FORMAT_R16G16B16A16_FLOAT ||
               rdesc->Format == DXGI_FORMAT_R16G16B16A16_TYPELESS)
         d3d9_fmt = 113u;
      else if (rdesc->Format == DXGI_FORMAT_R10G10B10A2_UNORM ||
               rdesc->Format == DXGI_FORMAT_R10G10B10A2_TYPELESS)
         d3d9_fmt = 31u;
      standard_desc = (AGXW_STANDARD_DESC_TAG << 56) |
                      ((uint64_t)(d3d9_fmt & AGXW_STANDARD_DESC_FORMAT_MASK) << 40) |
                      ((uint64_t)(rdesc->Height & AGXW_STANDARD_DESC_DIM_MASK) << 20) |
                      (uint64_t)(rdesc->Width & AGXW_STANDARD_DESC_DIM_MASK);
   }

   struct agxw_alloc_private ap;
   memset(&ap, 0, sizeof(ap));
   ap.version = AGXW_ALLOC_PRIVATE_VERSION;
   ap.struct_size = sizeof(ap);
   ap.size = byte_size;
   ap.flags = kmd_flags;
   ap.align_log2 = AGXW_WDDM_LARGE_PAGE_BITS;
   ap.reserved = standard_desc;

   struct agxw_resource_private rp;
   memset(&rp, 0, sizeof(rp));
   rp.version = AGXW_RESOURCE_PRIVATE_VERSION;
   rp.struct_size = sizeof(rp);
   rp.allocation_count = 1u;

   if (dev->rt_callbacks.pfnAllocateCb) {
      D3D12DDI_ALLOCATION_INFO_0022 ai;
      memset(&ai, 0, sizeof(ai));
      ai.pPrivateDriverData = &ap;
      ai.PrivateDriverDataSize = sizeof(ap);
      if (kmd_flags & AGXW_ALLOC_PRIMARY)
         ai.Flags = D3D12DDI_ALLOCATION_INFO_FLAGS_0022_PRIMARY;

      D3D12DDICB_ALLOCATE_0022 a12;
      memset(&a12, 0, sizeof(a12));
      if (hRTResource.handle) {
         a12.hResource = hRTResource.handle;
         a12.pPrivateDriverData = &rp;
         a12.PrivateDriverDataSize = sizeof(rp);
      }
      a12.NumAllocations = 1;
      a12.pAllocationInfo = &ai;

      HRESULT hr = dev->rt_callbacks.pfnAllocateCb(dev->rt_device, &a12);
      if (FAILED(hr) && (kmd_flags & AGXW_ALLOC_DIRECT_SCANOUT)) {
         /* If KMD rejects DIRECT_SCANOUT (e.g. primary pool exhausted or legacy
          * profile), retry as a composed SHAREABLE allocation whose layout
          * matches the paired D3D11 compositor (linear for Mesa AuroraD3D11,
          * plain tiled for legacy Glass Triton). */
         aurora_d3d12_log("p12UM DIRECT_SCANOUT AllocateCb hr=0x%08x size=%llu; retrying composed",
                          (unsigned)hr, (unsigned long long)byte_size);
         kmd_flags &= ~(uint32_t)(AGXW_ALLOC_PRIMARY |
                                  AGXW_ALLOC_DIRECT_SCANOUT |
                                  AGXW_ALLOC_NO_CPU_MAP);
         if (!linear_shared) {
            heap->is_primary = false;
            heap->linear_row_pitch = 0u;
            if (rdesc) {
               uint64_t tiled_sz = 0;
               calc_resource_layout(dev, rdesc, false, true, false,
                                    num_castable, castable,
                                    &tiled_sz, NULL, NULL, NULL);
               tiled_sz = align_up_u64(tiled_sz ? tiled_sz : byte_size, 65536u);
               if (tiled_sz > byte_size)
                  byte_size = tiled_sz;
            }
            heap->size = byte_size;
            ap.size = byte_size;
         }
         ap.flags = kmd_flags;
         heap->kmd_flags = kmd_flags;
         ai.Flags = D3D12DDI_ALLOCATION_INFO_FLAGS_0022_NONE;
         hr = dev->rt_callbacks.pfnAllocateCb(dev->rt_device, &a12);
      }
      if (FAILED(hr) && a12.hResource && !want_primary && want_shared) {
         /* KMD CreateAllocation currently rejects CrossAdapter resource flags;
          * retry as a standalone shareable allocation so cross-adapter heap
          * validation tests don't trigger device removal. */
         a12.hResource = NULL;
         a12.pPrivateDriverData = NULL;
         a12.PrivateDriverDataSize = 0;
         memset(&ai, 0, sizeof(ai));
         ai.pPrivateDriverData = &ap;
         ai.PrivateDriverDataSize = sizeof(ap);
         hr = dev->rt_callbacks.pfnAllocateCb(dev->rt_device, &a12);
      }
      if (FAILED(hr)) {
         aurora_d3d12_log("p12UM AllocateCb failed hr=0x%08x size=%llu flags=0x%x",
                          (unsigned)hr, (unsigned long long)byte_size, kmd_flags);
         return hr;
      }
      heap->km_alloc = ai.hAllocation;
      heap->km_resource = a12.hKMResource;
      heap->rt_alloc_resource = a12.hResource;
      heap->owns_km_alloc = true;
   } else if (dev->kt_callbacks.pfnAllocateCb) {
      D3DDDI_ALLOCATIONINFO2 ai2;
      memset(&ai2, 0, sizeof(ai2));
      ai2.pPrivateDriverData = &ap;
      ai2.PrivateDriverDataSize = sizeof(ap);
      if (kmd_flags & AGXW_ALLOC_PRIMARY)
         ai2.Flags.Primary = 1;

      D3DDDICB_ALLOCATE a;
      memset(&a, 0, sizeof(a));
      if (hRTResource.handle) {
         a.hResource = hRTResource.handle;
         a.pPrivateDriverData = &rp;
         a.PrivateDriverDataSize = sizeof(rp);
      }
      a.NumAllocations = 1;
      a.pAllocationInfo2 = &ai2;

      HRESULT hr = dev->kt_callbacks.pfnAllocateCb(dev->rt_device.handle, &a);
      if (FAILED(hr) && (kmd_flags & AGXW_ALLOC_DIRECT_SCANOUT)) {
         kmd_flags &= ~(uint32_t)(AGXW_ALLOC_PRIMARY |
                                  AGXW_ALLOC_DIRECT_SCANOUT |
                                  AGXW_ALLOC_NO_CPU_MAP);
         if (!linear_shared) {
            heap->is_primary = false;
            heap->linear_row_pitch = 0u;
            if (rdesc) {
               uint64_t tiled_sz = 0;
               calc_resource_layout(dev, rdesc, false, true, false,
                                    num_castable, castable,
                                    &tiled_sz, NULL, NULL, NULL);
               tiled_sz = align_up_u64(tiled_sz ? tiled_sz : byte_size, 65536u);
               if (tiled_sz > byte_size)
                  byte_size = tiled_sz;
            }
            heap->size = byte_size;
            ap.size = byte_size;
         }
         ap.flags = kmd_flags;
         heap->kmd_flags = kmd_flags;
         ai2.Flags.Primary = 0;
         hr = dev->kt_callbacks.pfnAllocateCb(dev->rt_device.handle, &a);
      }
      if (FAILED(hr))
         return hr;
      heap->km_alloc = ai2.hAllocation;
      heap->km_resource = a.hKMResource;
      heap->rt_alloc_resource = a.hResource;
      heap->owns_km_alloc = true;
   } else {
      return E_FAIL;
   }

   /* Zero-copy import this exact WDDM allocation into Honeykrisp */
   if (dev->hk_ready && heap->km_alloc != 0) {
      VkMemoryAllocateFlagsInfo flags_info = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
         .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
      };
      VkImportMemoryWin32HandleInfoKHR imp = {
         .sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_WIN32_HANDLE_INFO_KHR,
         .pNext = &flags_info,
         .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_KMT_BIT,
         .handle = (HANDLE)(uintptr_t)(AGX_D3DKMT_LOCAL_ALLOCATION_TAG |
                                       (uint64_t)heap->km_alloc),
      };
      VkMemoryAllocateInfo mai = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
         .pNext = &imp,
         .allocationSize = byte_size,
         .memoryTypeIndex = dev->mem_type_local_import,
      };

      VkResult vr = dev->vkt->AllocateMemory(dev->vk_device, &mai, NULL,
                                             &heap->vk_mem);
      if (vr == VK_SUCCESS) {
         struct hk_device_memory *hk_mem =
            hk_device_memory_from_handle(heap->vk_mem);
         heap->agx_bo = hk_mem->bo;
         heap->gpu_va = hk_mem->bo->va->addr;
         /* Private CPU-mappable D3D12 heaps are mapped via pfnLock2Cb.
          * For private WRITE_COMBINE (UPLOAD) heaps that are not GPU write
          * targets, back MapHeap with a MEM_WRITE_WATCH shadow buffer so
          * ExecuteCommandLists copies ONLY actually-modified 4 KiB pages into
          * the WC allocation (17 GB/s) and marks only those exact ranges dirty
          * for KMD—eliminating 100 MB/s Apple Silicon WC shadow re-copies of
          * untouched persistently mapped upload heaps.
          * READBACK-shaped WRITE_BACK heaps (GPU-written COPY_DEST buffers read
          * by the CPU) also stay excluded from ambient per-submit CPU->GPU
          * read_ranges unless promoted by a non-COPY_DEST placed resource,
          * barrier, or GPU copy-source use.
          * Non-primary GPU-only shared heaps (!cpu_mappable) are never CPU-
          * mapped on this device and stay excluded from ambient CPU reads too. */
         if (heap->agx_bo && heap->agx_bo->dev) {
            if (cpu_mappable && !want_shared) {
               /* D3D12Core automatically sets SHADER_RESOURCE | UNORDERED_ACCESS
                * (0x90) on every buffer resource, including UPLOAD and READBACK
                * buffers created with D3D12_RESOURCE_FLAG_NONE. Check resource
                * flags only for non-buffers; CUSTOM buffers that are later bound
                * as UAV or GPU write targets demote dynamically via
                * aurora_d3d12_heap_disable_write_watch() / promote_cpu_write(). */
               agx_d3dkmt_bo_set_ambient_cpu_read(heap->agx_bo->dev, heap->agx_bo,
                                                  false, false);
               if (upload_shaped) {
                  heap->use_write_watch = true;
                  heap->track_external_map = false;
                  agx_d3dkmt_bo_set_conservative_write(heap->agx_bo->dev,
                                                       heap->agx_bo, false);
               } else if (readback_shaped) {
                  heap->use_write_watch = false;
                  heap->track_external_map = false;
                  heap->readback_only = true;
                  agx_d3dkmt_bo_set_conservative_write(heap->agx_bo->dev,
                                                       heap->agx_bo, false);
               } else {
                  heap->use_write_watch = false;
                  heap->track_external_map = true;
               }
            } else if (!cpu_mappable &&
                       !(heap->agx_bo->flags & AGX_BO_PRIMARY)) {
               agx_d3dkmt_bo_set_ambient_cpu_read(heap->agx_bo->dev, heap->agx_bo,
                                                  false, false);
               agx_d3dkmt_bo_set_conservative_write(heap->agx_bo->dev,
                                                    heap->agx_bo, false);
            }
         }

         if (!heap->is_primary) {
            VkBufferCreateInfo bci = {
               .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
               .size = byte_size,
               .usage = default_vk_buffer_usage(dev),
               .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
            };
            if (dev->vkt->CreateBuffer(dev->vk_device, &bci, NULL,
                                       &heap->vk_buffer) == VK_SUCCESS) {
               dev->vkt->BindBufferMemory(dev->vk_device, heap->vk_buffer,
                                          heap->vk_mem, 0);
            }
         }
      } else {
         aurora_d3d12_log("hk_AllocateMemory local import FAILED vr=%d alloc=0x%x size=%llu",
                          (int)vr, (unsigned)heap->km_alloc,
                          (unsigned long long)byte_size);
         if (!dev->hk_using_rt_bridge) {
            VkMemoryAllocateInfo mai2 = {
               .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
               .pNext = &flags_info,
               .allocationSize = byte_size,
               .memoryTypeIndex = dev->mem_type_upload,
            };
            if (dev->vkt->AllocateMemory(dev->vk_device, &mai2, NULL,
                                         &heap->vk_mem) == VK_SUCCESS) {
               struct hk_device_memory *hk_mem =
                  hk_device_memory_from_handle(heap->vk_mem);
               heap->agx_bo = hk_mem->bo;
               heap->gpu_va = hk_mem->bo->va->addr;
               /* D3D12 heaps and committed resources start zeroed. A Vulkan
                * allocation can reuse a freed BO with its old contents
                * (test_shader_instructions_dxil read a previous test's
                * output through a 16-bit store), so clear it here. */
               void *zp = NULL;
               if (dev->vkt->MapMemory(dev->vk_device, heap->vk_mem, 0,
                                       VK_WHOLE_SIZE, 0, &zp) == VK_SUCCESS &&
                   zp) {
                  memset(zp, 0, (size_t)byte_size);
                  dev->vkt->UnmapMemory(dev->vk_device, heap->vk_mem);
               }
               VkBufferCreateInfo bci = {
                  .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                  .size = byte_size,
                  .usage = default_vk_buffer_usage(dev),
                  .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
               };
               if (dev->vkt->CreateBuffer(dev->vk_device, &bci, NULL,
                                          &heap->vk_buffer) == VK_SUCCESS) {
                  dev->vkt->BindBufferMemory(dev->vk_device, heap->vk_buffer,
                                             heap->vk_mem, 0);
               }
            }
         } else {
            return E_OUTOFMEMORY;
         }
      }
   }

   return S_OK;
}

static HRESULT
aurora_d3d12_bind_resource_vk(struct aurora_d3d12_device *dev,
                              struct aurora_d3d12_resource *res,
                              struct aurora_d3d12_heap *heap)
{
   if (!dev->hk_ready || !heap || !heap->vk_mem)
      return S_OK;

   const D3D12DDIARG_CREATERESOURCE_0003 *d = &res->desc;
   if (d->ResourceType == D3D12DDI_RT_BUFFER) {
      res->is_buffer = true;
      uint64_t avail = (heap->size > res->heap_offset)
                          ? (heap->size - res->heap_offset) : 0;
      uint64_t req = d->Width ? d->Width : 64u;
      if (avail < req)
         return E_INVALIDARG;
      /* Pad small buffers (e.g. 4B CBV in test_cs_constant_buffer) up to 256B
       * when heap space permits so vec4 UBO loads never read OOB. */
      uint64_t vk_sz = align_up_u64(req, 256u);
      if (vk_sz > avail)
         vk_sz = avail;

      VkBufferCreateInfo bci = {
         .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
         .size = vk_sz,
         .usage = default_vk_buffer_usage(dev),
         .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
      };
      VkResult vr = dev->vkt->CreateBuffer(dev->vk_device, &bci, NULL,
                                           &res->vk_buffer);
      if (vr != VK_SUCCESS)
         return E_OUTOFMEMORY;
      vr = dev->vkt->BindBufferMemory(dev->vk_device, res->vk_buffer,
                                      heap->vk_mem, res->heap_offset);
      if (vr != VK_SUCCESS) {
         dev->vkt->DestroyBuffer(dev->vk_device, res->vk_buffer, NULL);
         res->vk_buffer = VK_NULL_HANDLE;
         return E_OUTOFMEMORY;
      }
      res->vk_buffer_size = vk_sz;
      res->gpu_va = heap->gpu_va + res->heap_offset;
   } else {
      res->is_buffer = false;
      res->vk_format = pick_image_vk_format(d);

      VkImageCreateInfo ici;
      VkImageFormatListCreateInfo flist;
      struct wsi_image_create_info wsi_ci;
      VkFormat fmts[32];
      build_vk_image_ci(dev, d, heap->is_primary, res->is_placed,
                        heap->linear_row_pitch,
                        res->num_castable_formats, res->castable_formats,
                        &ici, &flist, &wsi_ci, fmts, 32);

      /* A texture in a CPU-visible custom heap is read and written by the
       * runtime's Read/WriteToSubresource through the mapped heap at the
       * layout CheckSubresourceInfo reports, which only a linear image has
       * (test_read_subresource_rt, test_read_write_subresource_2d).
       * Honeykrisp makes linear images only as 2D, one mip, one layer,
       * single-sampled colour; anything else, or a linear image that does
       * not fit the placement, stays optimal as before. */
      const bool cpu_heap =
         heap->desc.CPUPageProperty == D3D12DDI_CPU_PAGE_PROPERTY_WRITE_COMBINE ||
         heap->desc.CPUPageProperty == D3D12DDI_CPU_PAGE_PROPERTY_WRITE_BACK;
      if (cpu_heap && !heap->is_primary &&
          ici.tiling == VK_IMAGE_TILING_OPTIMAL &&
          ici.imageType == VK_IMAGE_TYPE_2D && ici.mipLevels == 1 &&
          ici.arrayLayers == 1 && ici.samples == VK_SAMPLE_COUNT_1_BIT &&
          !(ici.usage & VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT)) {
         VkImageCreateInfo lci = ici;
         lci.tiling = VK_IMAGE_TILING_LINEAR;
         lci.flags &= ~(VkImageCreateFlags)(VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT |
                                            VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT);
         /* CreateImage does not validate: ask whether Honeykrisp supports
          * this format, usage and flags with linear tiling at this size. */
         struct hk_physical_device *hk_pdev =
            hk_physical_device_from_handle(dev->vk_pdev);
         VkPhysicalDeviceImageFormatInfo2 fi = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2,
            .format = lci.format,
            .type = lci.imageType,
            .tiling = VK_IMAGE_TILING_LINEAR,
            .usage = lci.usage,
            .flags = lci.flags,
         };
         VkImageFormatProperties2 fp = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2,
         };
         const bool linear_ok =
            hk_pdev &&
            hk_pdev->vk.dispatch_table.GetPhysicalDeviceImageFormatProperties2(
               dev->vk_pdev, &fi, &fp) == VK_SUCCESS &&
            fp.imageFormatProperties.maxExtent.width >= lci.extent.width &&
            fp.imageFormatProperties.maxExtent.height >= lci.extent.height;
         VkImage li = VK_NULL_HANDLE;
         if (linear_ok &&
             dev->vkt->CreateImage(dev->vk_device, &lci, NULL, &li) == VK_SUCCESS &&
             li) {
            VkMemoryRequirements lmr;
            dev->vkt->GetImageMemoryRequirements(dev->vk_device, li, &lmr);
            if (lmr.alignment && (res->heap_offset % lmr.alignment) == 0 &&
                res->heap_offset + lmr.size <= heap->size) {
               res->vk_image = li;
               res->cpu_linear = true;
            } else {
               dev->vkt->DestroyImage(dev->vk_device, li, NULL);
            }
         }
      }

      /* Tag non-linear D3D12 textures with the Aurora runtime resource marker
       * (HK_AURORA_RUNTIME_RESOURCE_STYPE = 0x7ff84159) so Borealis keeps them
       * plain tiled (matching query_hk_image_mem_req and avoiding Gen9
       * compression metadata hazards on incremental D3D12 uploads). */
      VkBaseInStructure runtime_tag = {
         .sType = (VkStructureType)0x7ff84159u,
         .pNext = (ici.tiling == VK_IMAGE_TILING_OPTIMAL)
                     ? (const VkBaseInStructure *)ici.pNext
                     : NULL,
      };
      if (ici.tiling == VK_IMAGE_TILING_OPTIMAL)
         ici.pNext = &runtime_tag;

      VkResult vr = VK_SUCCESS;
      if (!res->vk_image)
         vr = dev->vkt->CreateImage(dev->vk_device, &ici, NULL, &res->vk_image);
      if (vr != VK_SUCCESS && ici.tiling == VK_IMAGE_TILING_LINEAR) {
         ici.tiling = VK_IMAGE_TILING_OPTIMAL;
         runtime_tag.pNext = NULL;
         ici.pNext = &runtime_tag;
         vr = dev->vkt->CreateImage(dev->vk_device, &ici, NULL, &res->vk_image);
      }
      if (vr != VK_SUCCESS) {
         aurora_d3d12_log("CreateImage failed vr=%d fmt=%u %ux%u",
                          (int)vr, (unsigned)d->Format,
                          (unsigned)ici.extent.width,
                          (unsigned)ici.extent.height);
         return E_OUTOFMEMORY;
      }

      VkMemoryRequirements mr;
      dev->vkt->GetImageMemoryRequirements(dev->vk_device, res->vk_image, &mr);
      if (res->heap_offset + mr.size > heap->size) {
         aurora_d3d12_log("CreateImage req %llu + off %llu > heap %llu (placed=%d fmt=%u %llux%ux%u mips=%u)",
                          (unsigned long long)mr.size,
                          (unsigned long long)res->heap_offset,
                          (unsigned long long)heap->size,
                          res->is_placed ? 1 : 0,
                          (unsigned)d->Format,
                          (unsigned long long)d->Width,
                          (unsigned)d->Height,
                          (unsigned)d->DepthOrArraySize,
                          (unsigned)d->MipLevels);
         dev->vkt->DestroyImage(dev->vk_device, res->vk_image, NULL);
         res->vk_image = VK_NULL_HANDLE;
         return E_INVALIDARG;
      }
      vr = dev->vkt->BindImageMemory(dev->vk_device, res->vk_image,
                                     heap->vk_mem, res->heap_offset);
      if (vr != VK_SUCCESS) {
         aurora_d3d12_log("BindImageMemory failed vr=%d req=%llu heap=%llu",
                          (int)vr, (unsigned long long)mr.size,
                          (unsigned long long)heap->size);
         dev->vkt->DestroyImage(dev->vk_device, res->vk_image, NULL);
         res->vk_image = VK_NULL_HANDLE;
         return E_OUTOFMEMORY;
      }
      res->current_layout = VK_IMAGE_LAYOUT_UNDEFINED;
      res->gpu_va = heap->gpu_va + res->heap_offset;
      if (heap->is_primary && ici.tiling == VK_IMAGE_TILING_LINEAR) {
         VkImageSubresource sr = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0 };
         VkSubresourceLayout lay;
         memset(&lay, 0, sizeof(lay));
         dev->vkt->GetImageSubresourceLayout(dev->vk_device, res->vk_image,
                                             &sr, &lay);
         aurora_d3d12_log("Primary VkImage %ux%u fmt=%u flags=0x%x req_pitch=%u hk_pitch=%llu size=%llu",
                          (unsigned)ici.extent.width, (unsigned)ici.extent.height,
                          (unsigned)d->Format, heap->kmd_flags,
                          heap->linear_row_pitch,
                          (unsigned long long)lay.rowPitch,
                          (unsigned long long)heap->size);
      }
   }
   return S_OK;
}

/* =========================================================================
 * D3D12 DDI Memory / Heap / Resource Entrypoints (0003 / 0030 / 0075 / 0088)
 * ========================================================================= */
static void
check_res_alloc_common(struct aurora_d3d12_device *dev,
                       const D3D12DDIARG_CREATERESOURCE_0003 *pDesc,
                       uint32_t num_castable,
                       const DXGI_FORMAT *castable,
                       UINT32 AlignmentRestriction,
                       D3D12DDI_RESOURCE_ALLOCATION_INFO_0022 *pInfo)
{
   (void)AlignmentRestriction;
   if (!pDesc || !pInfo)
      return;

   memset(pInfo, 0, sizeof(*pInfo));
   /* Report the non-shareable (potentially compressed) layout size so placed
    * resources in private heaps always have room for compression metadata, and
    * plain shareable heaps (which are strictly <= compressed size) also fit. */
   uint64_t size = 0;
   uint32_t align = 65536u;
   calc_resource_layout(dev, pDesc, false, false, true, num_castable, castable,
                        &size, &align, NULL, NULL);

   /* NOTE: AlignmentRestriction is an UPPER-bound hint (often UINT32_MAX or 0
    * when unrestricted, or 4096 when probing small-resource alignment). NEVER
    * clamp align UP to AlignmentRestriction! */

   /* An MSAA texture's 4 MiB alignment is our placement policy, not a
    * hardware need. When the app asks for 64 KiB (desc.Alignment ==
    * D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT, which native drivers grant,
    * see test_placed_msaa_alignment_workaround) and Honeykrisp's real image
    * alignment fits, report the requested alignment instead of one the
    * runtime must refuse. */
   if (pDesc->ResourceType != D3D12DDI_RT_BUFFER &&
       pDesc->SampleDesc.Count > 1 &&
       AlignmentRestriction >= 65536u && AlignmentRestriction < align &&
       (AlignmentRestriction & (AlignmentRestriction - 1u)) == 0) {
      VkMemoryRequirements mr;
      if (query_hk_image_mem_req(dev, pDesc, false, false, true, 0u,
                                 num_castable, castable, &mr) &&
          mr.alignment <= AlignmentRestriction)
         align = AlignmentRestriction;
   }

   /* D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT: the runtime asks with a 4 KiB
    * restriction for a texture whose most-detailed mip fits in 64 KiB.
    * Honeykrisp images need only HK_IMAGE_PLANE_ALIGN_B (128 B), so grant
    * 4 KiB with the image's exact size instead of our padded 64 KiB-aligned
    * estimate (test_suballocate_small_textures_size). Render targets, depth
    * and MSAA keep 64 KiB as on native. */
   if (pDesc->ResourceType != D3D12DDI_RT_BUFFER &&
       AlignmentRestriction == 4096u &&
       pDesc->SampleDesc.Count <= 1 &&
       !(pDesc->Flags & (D3D12DDI_RESOURCE_FLAG_0003_RENDER_TARGET |
                         D3D12DDI_RESOURCE_FLAG_0003_DEPTH_STENCIL)) &&
       pDesc->Layout != D3D12DDI_TL_ROW_MAJOR) {
      const bool bc = aurora_d3d12_format_is_compressed(pDesc->Format);
      const uint64_t bw = bc ? (pDesc->Width + 3u) / 4u : pDesc->Width;
      const uint64_t bh = bc ? (pDesc->Height + 3u) / 4u
                             : (pDesc->Height ? pDesc->Height : 1u);
      const uint64_t bd =
         pDesc->ResourceType == D3D12DDI_RT_TEXTURE3D && pDesc->DepthOrArraySize
            ? pDesc->DepthOrArraySize : 1u;
      const uint64_t top_mip_B =
         bw * bh * bd * aurora_d3d12_format_block_bytes(pDesc->Format);
      VkMemoryRequirements mr;
      if (top_mip_B != 0 && top_mip_B <= 65536u &&
          query_hk_image_mem_req(dev, pDesc, false, false, true, 0u,
                                 num_castable, castable, &mr) &&
          mr.alignment <= 4096u && mr.size != 0) {
         align = 4096u;
         size = mr.size;
      }
   }
   size = align_up_u64(size, align);

   pInfo->ResourceDataSize = size;
   pInfo->ResourceDataAlignment = align;
   /* D3D12Core aligns additional-data sections using (align - 1) masks;
    * leaving these 0 causes AlignUp overflow to UINT64_MAX -> 0xFFFFFFFFFFFF0000. */
   pInfo->AdditionalDataHeaderAlignment = 1u;
   pInfo->AdditionalDataAlignment = 1u;
   aurora_d3d12_log("CheckResourceAllocationInfo type=%u fmt=%u %llux%ux%u "
                    "mips=%u samples=%u flags=0x%x layout=%u restrict=%u "
                    "-> size=%llu align=%u",
                    (unsigned)pDesc->ResourceType, (unsigned)pDesc->Format,
                    (unsigned long long)pDesc->Width, (unsigned)pDesc->Height,
                    (unsigned)pDesc->DepthOrArraySize,
                    (unsigned)pDesc->MipLevels,
                    (unsigned)pDesc->SampleDesc.Count,
                    (unsigned)pDesc->Flags, (unsigned)pDesc->Layout,
                    (unsigned)AlignmentRestriction,
                    (unsigned long long)size, (unsigned)align);
   if (pDesc->ResourceType == D3D12DDI_RT_BUFFER ||
       pDesc->Layout == D3D12DDI_TL_ROW_MAJOR)
      pInfo->Layout = D3D12DDI_TL_ROW_MAJOR;
   else if (pDesc->Layout == D3D12DDI_TL_64KB_TILE_UNDEFINED_SWIZZLE)
      pInfo->Layout = D3D12DDI_TL_64KB_TILE_UNDEFINED_SWIZZLE;
   else
      pInfo->Layout = D3D12DDI_TL_UNDEFINED;
}

static VOID APIENTRY
aurora_d3d12_CheckResourceAllocationInfo_0022(
   D3D12DDI_HDEVICE hDevice,
   CONST D3D12DDIARG_CREATERESOURCE_0003 *pDesc,
   D3D12DDI_RESOURCE_OPTIMIZATION_FLAGS flags,
   UINT32 AlignmentRestriction,
   UINT VisibleNodeMask,
   D3D12DDI_RESOURCE_ALLOCATION_INFO_0022 *pInfo)
{
   (void)flags; (void)VisibleNodeMask;
   check_res_alloc_common((struct aurora_d3d12_device *)hDevice.pDrvPrivate,
                          pDesc, 0, NULL, AlignmentRestriction, pInfo);
}

static VOID APIENTRY
aurora_d3d12_CheckResourceAllocationInfo_0075(
   D3D12DDI_HDEVICE hDevice,
   CONST D3D12DDIARG_CREATERESOURCE_0075 *pDesc,
   D3D12DDI_RESOURCE_OPTIMIZATION_FLAGS flags,
   UINT32 AlignmentRestriction,
   UINT VisibleNodeMask,
   D3D12DDI_RESOURCE_ALLOCATION_INFO_0022 *pInfo)
{
   (void)flags; (void)VisibleNodeMask;
   if (!pDesc) return;
   D3D12DDIARG_CREATERESOURCE_0003 base;
   memcpy(&base, pDesc, sizeof(base));
   check_res_alloc_common((struct aurora_d3d12_device *)hDevice.pDrvPrivate,
                          &base, 0, NULL, AlignmentRestriction, pInfo);
}

static VOID APIENTRY
aurora_d3d12_CheckResourceAllocationInfo_0088(
   D3D12DDI_HDEVICE hDevice,
   CONST D3D12DDIARG_CREATERESOURCE_0088 *pDesc,
   D3D12DDI_RESOURCE_OPTIMIZATION_FLAGS flags,
   UINT32 AlignmentRestriction,
   UINT VisibleNodeMask,
   D3D12DDI_RESOURCE_ALLOCATION_INFO_0022 *pInfo)
{
   (void)flags; (void)VisibleNodeMask;
   if (!pDesc) return;
   D3D12DDIARG_CREATERESOURCE_0003 base;
   memcpy(&base, pDesc, sizeof(base));
   check_res_alloc_common((struct aurora_d3d12_device *)hDevice.pDrvPrivate,
                          &base, pDesc->NumCastableFormats, pDesc->pCastableFormats,
                          AlignmentRestriction, pInfo);
}

static VOID APIENTRY
aurora_d3d12_CheckSubresourceInfo(
   D3D12DDI_HDEVICE hDevice,
   D3D12DDI_HRESOURCE hResource,
   UINT Subresource,
   D3D12DDI_SUBRESOURCE_INFO *pInfo)
{
   (void)hDevice;
   struct aurora_d3d12_resource *res =
      (struct aurora_d3d12_resource *)hResource.pDrvPrivate;
   if (!pInfo)
      return;
   memset(pInfo, 0, sizeof(*pInfo));
   if (!res)
      return;

   if (res->is_buffer) {
      pInfo->Offset = 0;
      pInfo->RowStride = res->desc.Width;
      pInfo->DepthStride = res->desc.Width;
      return;
   }

   /* Linear image of a CPU-visible custom heap (one subresource): report
    * where Honeykrisp actually put the texels. */
   if (res->cpu_linear && res->vk_image && res->dev && res->dev->hk_ready &&
       res->dev->vkt) {
      VkImageSubresource sr = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0 };
      VkSubresourceLayout lay;
      memset(&lay, 0, sizeof(lay));
      res->dev->vkt->GetImageSubresourceLayout(res->dev->vk_device,
                                               res->vk_image, &sr, &lay);
      if (lay.rowPitch) {
         pInfo->Offset = lay.offset;
         pInfo->RowStride = lay.rowPitch;
         pInfo->DepthStride = lay.depthPitch ? lay.depthPitch : lay.size;
         return;
      }
   }

   uint32_t mips = res->desc.MipLevels ? res->desc.MipLevels : 1u;
   uint32_t arr = (res->desc.ResourceType == D3D12DDI_RT_TEXTURE3D)
                     ? 1u : (res->desc.DepthOrArraySize ? res->desc.DepthOrArraySize : 1u);
   uint32_t mip = Subresource % mips;
   uint32_t slice = (Subresource / mips) % arr;
   uint32_t block_bytes = aurora_d3d12_format_block_bytes(res->desc.Format);
   bool compressed = aurora_d3d12_format_is_compressed(res->desc.Format);
   uint32_t w0 = (uint32_t)(res->desc.Width ? res->desc.Width : 1u);
   uint32_t h0 = res->desc.Height ? res->desc.Height : 1u;
   uint32_t d0 = (res->desc.ResourceType == D3D12DDI_RT_TEXTURE3D)
                    ? (res->desc.DepthOrArraySize ? res->desc.DepthOrArraySize : 1u)
                    : 1u;

   uint64_t offset = 0;
   uint64_t slice_total = 0;
   uint64_t target_rp = 256u, target_sp = 512u;
   for (uint32_t m = 0; m < mips; m++) {
      uint32_t mw = w0 >> m; if (mw < 1u) mw = 1u;
      uint32_t mh = h0 >> m; if (mh < 1u) mh = 1u;
      uint32_t md = (res->desc.ResourceType == D3D12DDI_RT_TEXTURE3D) ? (d0 >> m) : 1u;
      if (md < 1u) md = 1u;
      uint32_t bw = compressed ? ((mw + 3u) / 4u) : mw;
      uint32_t bh = compressed ? ((mh + 3u) / 4u) : mh;
      uint64_t rp = align_up_u64((uint64_t)bw * block_bytes, 256u);
      uint64_t sp = align_up_u64(rp * bh, 512u);
      if (m == mip) {
         offset = slice_total;
         target_rp = rp;
         target_sp = sp;
      }
      slice_total += sp * md;
   }
   pInfo->Offset = (uint64_t)slice * slice_total + offset;
   pInfo->RowStride = target_rp;
   pInfo->DepthStride = target_sp;
}

static VOID APIENTRY
aurora_d3d12_CheckExistingResourceAllocationInfo(
   D3D12DDI_HDEVICE hDevice,
   D3D12DDI_HRESOURCE hResource,
   D3D12DDI_RESOURCE_ALLOCATION_INFO_0022 *pInfo)
{
   struct aurora_d3d12_resource *res =
      (struct aurora_d3d12_resource *)hResource.pDrvPrivate;
   if (!res || !pInfo)
      return;
   check_res_alloc_common((struct aurora_d3d12_device *)hDevice.pDrvPrivate,
                          &res->desc, res->num_castable_formats,
                          res->castable_formats, 0, pInfo);
   if (res->cpu_linear) {
      pInfo->Layout = D3D12DDI_TL_ROW_MAJOR;
   }
}

static D3D12DDI_GPU_VIRTUAL_ADDRESS APIENTRY
aurora_d3d12_CheckResourceVirtualAddress(D3D12DDI_HDEVICE hDevice,
                                         D3D12DDI_HRESOURCE hResource)
{
   (void)hDevice;
   struct aurora_d3d12_resource *res =
      (struct aurora_d3d12_resource *)hResource.pDrvPrivate;
   return res ? res->gpu_va : 0;
}

static D3DKMT_HANDLE APIENTRY
aurora_d3d12_CheckResourceAllocationHandle(D3D12DDI_HDEVICE hDevice,
                                           D3D10DDI_HRESOURCE hResource)
{
   (void)hDevice;
   struct aurora_d3d12_resource *res =
      (struct aurora_d3d12_resource *)hResource.pDrvPrivate;
   return res ? res->km_alloc : 0;
}

static D3D12DDI_HEAP_AND_RESOURCE_SIZES APIENTRY
aurora_d3d12_CalcPrivateHeapAndResourceSizes_0003(
   D3D12DDI_HDEVICE hDevice,
   CONST D3D12DDIARG_CREATEHEAP_0001 *pCreateHeap,
   CONST D3D12DDIARG_CREATERESOURCE_0003 *pCreateResource)
{
   (void)hDevice;
   D3D12DDI_HEAP_AND_RESOURCE_SIZES s;
   s.Heap = pCreateHeap ? sizeof(struct aurora_d3d12_heap) : 0;
   s.Resource = pCreateResource ? sizeof(struct aurora_d3d12_resource) : 0;
   return s;
}

static D3D12DDI_HEAP_AND_RESOURCE_SIZES APIENTRY
aurora_d3d12_CalcPrivateHeapAndResourceSizes_0030(
   D3D12DDI_HDEVICE hDevice,
   CONST D3D12DDIARG_CREATEHEAP_0001 *pCreateHeap,
   CONST D3D12DDIARG_CREATERESOURCE_0003 *pCreateResource,
   D3D12DDI_HPROTECTEDRESOURCESESSION_0030 hProtected)
{
   (void)hProtected;
   return aurora_d3d12_CalcPrivateHeapAndResourceSizes_0003(
      hDevice, pCreateHeap, pCreateResource);
}

static D3D12DDI_HEAP_AND_RESOURCE_SIZES APIENTRY
aurora_d3d12_CalcPrivateHeapAndResourceSizes_0075(
   D3D12DDI_HDEVICE hDevice,
   CONST D3D12DDIARG_CREATEHEAP_0001 *pCreateHeap,
   CONST D3D12DDIARG_CREATERESOURCE_0075 *pCreateResource,
   D3D12DDI_HPROTECTEDRESOURCESESSION_0030 hProtected)
{
   (void)hDevice; (void)hProtected;
   D3D12DDI_HEAP_AND_RESOURCE_SIZES s;
   s.Heap = pCreateHeap ? sizeof(struct aurora_d3d12_heap) : 0;
   s.Resource = pCreateResource ? sizeof(struct aurora_d3d12_resource) : 0;
   return s;
}

static D3D12DDI_HEAP_AND_RESOURCE_SIZES APIENTRY
aurora_d3d12_CalcPrivateHeapAndResourceSizes_0088(
   D3D12DDI_HDEVICE hDevice,
   CONST D3D12DDIARG_CREATEHEAP_0001 *pCreateHeap,
   CONST D3D12DDIARG_CREATERESOURCE_0088 *pCreateResource,
   D3D12DDI_HPROTECTEDRESOURCESESSION_0030 hProtected)
{
   (void)hDevice; (void)hProtected;
   D3D12DDI_HEAP_AND_RESOURCE_SIZES s;
   s.Heap = pCreateHeap ? sizeof(struct aurora_d3d12_heap) : 0;
   s.Resource = pCreateResource ? sizeof(struct aurora_d3d12_resource) : 0;
   return s;
}

static void destroy_heap_internal(struct aurora_d3d12_device *dev,
                                  struct aurora_d3d12_heap *heap);

static HRESULT
create_heap_and_resource_common(
   struct aurora_d3d12_device *dev,
   CONST D3D12DDIARG_CREATEHEAP_0001 *pCreateHeap,
   D3D12DDI_HHEAP hHeap,
   D3D12DDI_HRTRESOURCE hRTResource,
   CONST D3D12DDIARG_CREATERESOURCE_0003 *pCreateResource,
   bool is_barrier_layout,
   uint32_t num_castable,
   const DXGI_FORMAT *castable,
   bool is_rt_as,
   D3D12DDI_HRESOURCE hResource)
{
   if (!dev)
      return E_INVALIDARG;

   struct aurora_d3d12_heap *heap =
      (struct aurora_d3d12_heap *)hHeap.pDrvPrivate;
   struct aurora_d3d12_resource *res =
      (struct aurora_d3d12_resource *)hResource.pDrvPrivate;

   /* Case 1: Heap creation (standalone or committed resource). */
   if (pCreateHeap && heap) {
      memset(heap, 0, sizeof(*heap));
      InitializeSRWLock(&heap->map_lock);
      heap->dev = dev;
      heap->desc = *pCreateHeap;
      HRESULT hr = aurora_d3d12_alloc_heap_backing(
         dev, heap, pCreateHeap, pCreateResource, is_barrier_layout,
         num_castable, castable, hRTResource);
      if (FAILED(hr))
         return hr;
      heap_list_add(dev, heap);
   }

   /* Case 2: Resource creation (committed, placed, or reserved). */
   if (pCreateResource && res) {
      memset(res, 0, sizeof(*res));
      res->dev = dev;
      res->rt_resource = hRTResource;
      res->desc = *pCreateResource;
      res->is_rt_as = is_rt_as;
      if (num_castable > 0 && castable) {
         res->castable_formats = (DXGI_FORMAT *)malloc(
            num_castable * sizeof(DXGI_FORMAT));
         if (res->castable_formats) {
            memcpy(res->castable_formats, castable,
                   num_castable * sizeof(DXGI_FORMAT));
            res->num_castable_formats = num_castable;
         }
      }
      /* Placed buffers on Windows D3D12Core pass hHeap.pDrvPrivate == NULL
       * and hand the heap's implicit buffer resource (or GPU VA) in
       * ReuseBufferGPUVA.BaseAddress.UMD.{hResource, Offset}. Validate against
       * live device lists before dereferencing. */
      struct aurora_d3d12_heap *res_heap = heap;
      uint64_t res_offset = 0;
      if (!pCreateHeap) {
         void *umd_priv =
            pCreateResource->ReuseBufferGPUVA.BaseAddress.UMD.hResource.pDrvPrivate;
         uint64_t umd_off =
            pCreateResource->ReuseBufferGPUVA.BaseAddress.UMD.Offset;
         res_offset = umd_off;
         if (!res_heap && umd_priv) {
            AcquireSRWLockShared(&dev->res_lock);
            for (struct aurora_d3d12_resource *r = dev->res_list; r; r = r->next) {
               if (r == (struct aurora_d3d12_resource *)umd_priv && r->heap) {
                  res_heap = r->heap;
                  res_offset = r->heap_offset + umd_off;
                  break;
               }
            }
            if (!res_heap) {
               for (struct aurora_d3d12_heap *h = dev->heap_list; h; h = h->next) {
                  if (h == (struct aurora_d3d12_heap *)umd_priv) {
                     res_heap = h;
                     res_offset = umd_off;
                     break;
                  }
               }
            }
            if (!res_heap) {
               uint64_t cand_va = (uint64_t)(uintptr_t)umd_priv;
               for (struct aurora_d3d12_heap *h = dev->heap_list; h; h = h->next) {
                  if (h->gpu_va != 0 && cand_va >= h->gpu_va &&
                      cand_va < h->gpu_va + h->size) {
                     res_heap = h;
                     res_offset = (cand_va - h->gpu_va) + umd_off;
                     break;
                  }
               }
            }
            ReleaseSRWLockShared(&dev->res_lock);
         }
         if (!res_heap && pCreateResource->ResourceType == D3D12DDI_RT_BUFFER) {
            aurora_d3d12_log("CreatePlaced/Reserved buffer without heap: "
                             "hHeap=%p umd_priv=%p umd_off=%llu width=%llu",
                             (void *)heap, umd_priv,
                             (unsigned long long)umd_off,
                             (unsigned long long)pCreateResource->Width);
         }
      }

      calc_resource_layout(dev, pCreateResource,
                           res_heap ? res_heap->is_primary : false,
                           res_heap ? ((res_heap->kmd_flags & AGXW_ALLOC_SHAREABLE) != 0) : false,
                           !pCreateHeap,
                           res->num_castable_formats, res->castable_formats,
                           &res->size, NULL, &res->row_pitch, &res->slice_pitch);

      if (res_heap) {
         res->heap = res_heap;
         res->km_alloc = res_heap->km_alloc;
         res->is_primary = res_heap->is_primary;
         if (!pCreateHeap) {
            res->is_placed = true;
            res->heap_offset = res_offset;
            bool placed_gpu_writable_tex =
               pCreateResource->ResourceType != D3D12DDI_RT_BUFFER &&
               (pCreateResource->Flags &
                (D3D12DDI_RESOURCE_FLAG_0003_RENDER_TARGET |
                 D3D12DDI_RESOURCE_FLAG_0003_DEPTH_STENCIL |
                 D3D12DDI_RESOURCE_FLAG_0022_UNORDERED_ACCESS));
            if (res_heap->readback_only &&
                (pCreateResource->ResourceType != D3D12DDI_RT_BUFFER ||
                 placed_gpu_writable_tex ||
                 !init_state_is_readback_safe(
                    (uint32_t)pCreateResource->InitialResourceState,
                    is_barrier_layout))) {
               aurora_d3d12_heap_promote_cpu_write(res_heap);
            }
            bool placed_is_common =
               !is_barrier_layout &&
               (uint32_t)pCreateResource->InitialResourceState ==
                  (uint32_t)D3D12DDI_RESOURCE_STATE_COMMON;
            if ((res_heap->use_write_watch ||
                 (res_heap->kmd_flags & AGXW_ALLOC_WRITEBACK)) &&
                (pCreateResource->ResourceType != D3D12DDI_RT_BUFFER ||
                 placed_gpu_writable_tex || placed_is_common ||
                 init_state_is_gpu_write(
                    (uint32_t)pCreateResource->InitialResourceState,
                    is_barrier_layout))) {
               aurora_d3d12_heap_disable_write_watch(res_heap);
            }
            /* Render targets, clears and resolves reach a texture without
             * naming a range, and a buffer that starts out as a UAV can be
             * written by address with no view and no barrier. */
            if (pCreateResource->ResourceType != D3D12DDI_RT_BUFFER ||
                (!is_barrier_layout &&
                 ((uint32_t)pCreateResource->InitialResourceState &
                  D3D12DDI_RESOURCE_STATE_UNORDERED_ACCESS)))
               aurora_d3d12_resource_note_gpu_write(res, 0,
                                                    AURORA_WHOLE_RESOURCE);
         }
         HRESULT hr = aurora_d3d12_bind_resource_vk(dev, res, res_heap);
         if (FAILED(hr)) {
            free(res->castable_formats);
            res->castable_formats = NULL;
            return hr;
         }
      } else {
         /* Real VA-only sparse reserved resource whenever Borealis reports
          * sparse residency for this resource type (zero eager physical memory
          * allocation; tiles are bound lazily via vkQueueBindSparse in
          * UpdateTileMappings/CopyTileMappings). Falls back to eager backing
          * only when Borealis reports that sparse type unsupported (e.g. Win32
          * KMD writable SINGLE_PAGE scratch pending for sparse images). */
         const bool is_buf = (pCreateResource->ResourceType == D3D12DDI_RT_BUFFER);
         const bool is_3d = (pCreateResource->ResourceType == D3D12DDI_RT_TEXTURE3D);
         const bool can_sparse_buf =
            is_buf && dev->hk_ready && dev->vkt &&
            dev->vk_caps.sparse_binding &&
            dev->vk_caps.sparse_residency_buffer &&
            dev->vk_caps.has_sparse_queue;
         const bool can_sparse_img =
            !is_buf && dev->hk_ready && dev->vkt &&
            dev->vk_caps.sparse_binding &&
            dev->vk_caps.has_sparse_queue &&
            pCreateResource->SampleDesc.Count <= 1 &&
            ((is_3d && dev->vk_caps.sparse_residency_image_3d) ||
             (!is_3d && dev->vk_caps.sparse_residency_image_2d));

         bool created_sparse = false;
         if (can_sparse_buf) {
            uint64_t vk_sz = align_up_u64(res->size ? res->size : 65536u, 65536u);
            VkBufferCreateInfo bci = {
               .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
               .flags = VK_BUFFER_CREATE_SPARSE_BINDING_BIT |
                        VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT |
                        (dev->vk_caps.sparse_residency_aliased
                            ? VK_BUFFER_CREATE_SPARSE_ALIASED_BIT : 0u),
               .size = vk_sz,
               .usage = default_vk_buffer_usage(dev),
               .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
            };
            VkBuffer sbuf = VK_NULL_HANDLE;
            if (dev->vkt->CreateBuffer(dev->vk_device, &bci, NULL, &sbuf) == VK_SUCCESS &&
                sbuf) {
               uint64_t tc64 = vk_sz / 65536u;
               uint32_t tc = tc64 > UINT32_MAX ? UINT32_MAX : (uint32_t)tc64;
               struct aurora_d3d12_tile_binding *tb =
                  tc ? (struct aurora_d3d12_tile_binding *)calloc(tc, sizeof(*tb))
                     : NULL;
               if (tc == 0 || tb != NULL) {
                  VkBufferDeviceAddressInfo bdai = {
                     .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
                     .buffer = sbuf,
                  };
                  uint64_t va = dev->vkt->GetBufferDeviceAddress
                                   ? dev->vkt->GetBufferDeviceAddress(dev->vk_device, &bdai)
                                   : 0u;
                  res->is_buffer = true;
                  res->is_reserved = true;
                  res->is_sparse_vk = true;
                  res->owns_reserved_heap = false;
                  res->heap = NULL;
                  res->vk_buffer = sbuf;
                  res->vk_buffer_size = vk_sz;
                  res->gpu_va = va;
                  InitializeSRWLock(&res->tile_lock);
                  res->tile_bindings = tb;
                  res->tile_count = tc;
                  created_sparse = true;
               } else {
                  dev->vkt->DestroyBuffer(dev->vk_device, sbuf, NULL);
               }
            }
         } else if (can_sparse_img) {
            res->is_buffer = false;
            res->vk_format = pick_image_vk_format(pCreateResource);
            VkImageCreateInfo ici;
            VkImageFormatListCreateInfo flist;
            struct wsi_image_create_info wsi_ci;
            VkFormat fmts[32];
            build_vk_image_ci(dev, pCreateResource, false, false, 0,
                              res->num_castable_formats, res->castable_formats,
                              &ici, &flist, &wsi_ci, fmts, 32);
            ici.tiling = VK_IMAGE_TILING_OPTIMAL;
            ici.flags |= VK_IMAGE_CREATE_SPARSE_BINDING_BIT |
                         VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT |
                         (dev->vk_caps.sparse_residency_aliased
                             ? VK_IMAGE_CREATE_SPARSE_ALIASED_BIT : 0u);
            VkBaseInStructure runtime_tag = {
               .sType = (VkStructureType)0x7ff84159u,
               .pNext = (const VkBaseInStructure *)ici.pNext,
            };
            ici.pNext = &runtime_tag;

            VkImage simg = VK_NULL_HANDLE;
            if (dev->vkt->CreateImage(dev->vk_device, &ici, NULL, &simg) == VK_SUCCESS &&
                simg) {
               uint32_t req_cnt = 0;
               dev->vkt->GetImageSparseMemoryRequirements(
                  dev->vk_device, simg, &req_cnt, NULL);
               VkSparseImageMemoryRequirements sreq;
               memset(&sreq, 0, sizeof(sreq));
               if (req_cnt > 0) {
                  uint32_t take = 1;
                  dev->vkt->GetImageSparseMemoryRequirements(
                     dev->vk_device, simg, &take, &sreq);
               }
               uint32_t tw = sreq.formatProperties.imageGranularity.width;
               uint32_t th = sreq.formatProperties.imageGranularity.height;
               uint32_t td = sreq.formatProperties.imageGranularity.depth;
               if (tw == 0 || th == 0 || td == 0) {
                  aurora_d3d12_tile_shape(pCreateResource->ResourceType,
                                          pCreateResource->Format,
                                          pCreateResource->SampleDesc.Count
                                             ? pCreateResource->SampleDesc.Count : 1u,
                                          &tw, &th, &td);
               }
               const uint32_t mips = ici.mipLevels ? ici.mipLevels : 1u;
               const uint32_t arrays = is_3d ? 1u : (ici.arrayLayers ? ici.arrayLayers : 1u);
               const uint32_t first_packed =
                  sreq.imageMipTailFirstLod < mips ? sreq.imageMipTailFirstLod : mips;
               const uint32_t packed_tiles =
                  sreq.imageMipTailSize
                     ? (uint32_t)((sreq.imageMipTailSize + 65535u) / 65536u)
                     : 0u;
               const bool single_tail =
                  (sreq.formatProperties.flags &
                   VK_SPARSE_IMAGE_FORMAT_SINGLE_MIPTAIL_BIT) != 0;

               uint64_t std_per_slice = 0;
               for (uint32_t m = 0; m < first_packed; m++) {
                  uint32_t mw = ici.extent.width >> m; if (mw < 1u) mw = 1u;
                  uint32_t mh = ici.extent.height >> m; if (mh < 1u) mh = 1u;
                  uint32_t md = is_3d ? (ici.extent.depth >> m) : 1u;
                  if (md < 1u) md = 1u;
                  uint64_t tx = (mw + tw - 1u) / tw;
                  uint64_t ty = (mh + th - 1u) / th;
                  uint64_t tz = (md + td - 1u) / td;
                  std_per_slice += tx * ty * tz;
               }
               uint64_t total_tiles =
                  std_per_slice * arrays +
                  (uint64_t)packed_tiles * (single_tail ? 1u : arrays);
               uint32_t tc = total_tiles > UINT32_MAX ? UINT32_MAX : (uint32_t)total_tiles;
               struct aurora_d3d12_tile_binding *tb =
                  tc ? (struct aurora_d3d12_tile_binding *)calloc(tc, sizeof(*tb))
                     : NULL;
               if (tc == 0 || tb != NULL) {
                  res->is_reserved = true;
                  res->is_sparse_vk = true;
                  res->owns_reserved_heap = false;
                  res->heap = NULL;
                  res->vk_image = simg;
                  res->current_layout = VK_IMAGE_LAYOUT_UNDEFINED;
                  InitializeSRWLock(&res->tile_lock);
                  res->tile_bindings = tb;
                  res->tile_count = tc;
                  res->sparse_tile_w = tw;
                  res->sparse_tile_h = th;
                  res->sparse_tile_d = td;
                  res->sparse_first_packed_mip = first_packed;
                  res->sparse_packed_tiles = packed_tiles;
                  res->sparse_mip_tail_offset = sreq.imageMipTailOffset;
                  res->sparse_mip_tail_stride = sreq.imageMipTailStride;
                  res->sparse_mip_tail_single = single_tail;
                  created_sparse = true;
               } else {
                  dev->vkt->DestroyImage(dev->vk_device, simg, NULL);
               }
            }
         }

         if (!created_sparse) {
            /* Eager fallback when Borealis does not expose sparse residency
             * for this resource type (e.g. non-M5 buffers or Win32 sparse
             * images pending KMD writable SINGLE_PAGE support). */
            struct aurora_d3d12_heap *synth =
               (struct aurora_d3d12_heap *)calloc(1, sizeof(*synth));
            if (!synth) {
               free(res->castable_formats);
               res->castable_formats = NULL;
               return E_OUTOFMEMORY;
            }
            D3D12DDIARG_CREATEHEAP_0001 synth_hdesc;
            memset(&synth_hdesc, 0, sizeof(synth_hdesc));
            synth_hdesc.ByteSize = align_up_u64(res->size ? res->size : 65536u, 65536u);
            synth_hdesc.Alignment = 65536u;
            synth_hdesc.MemoryPool = D3D12DDI_MEMORY_POOL_L1;
            synth_hdesc.CPUPageProperty = D3D12DDI_CPU_PAGE_PROPERTY_NOT_AVAILABLE;
            synth_hdesc.Flags = D3D12DDI_HEAP_FLAG_NONE;

            InitializeSRWLock(&synth->map_lock);
            synth->dev = dev;
            synth->desc = synth_hdesc;
            D3D12DDI_HRTRESOURCE null_rt = { NULL };
            HRESULT hr = aurora_d3d12_alloc_heap_backing(
               dev, synth, &synth_hdesc, pCreateResource, is_barrier_layout,
               res->num_castable_formats, res->castable_formats, null_rt);
            if (FAILED(hr)) {
               free(synth);
               free(res->castable_formats);
               res->castable_formats = NULL;
               return hr;
            }
            heap_list_add(dev, synth);
            res->heap = synth;
            res->km_alloc = synth->km_alloc;
            res->is_primary = synth->is_primary;
            res->is_reserved = true;
            res->owns_reserved_heap = true;
            hr = aurora_d3d12_bind_resource_vk(dev, res, synth);
            if (FAILED(hr)) {
               res->heap = NULL;
               res->owns_reserved_heap = false;
               destroy_heap_internal(dev, synth);
               free(synth);
               free(res->castable_formats);
               res->castable_formats = NULL;
               return hr;
            }
         }
      }

      res->ref = aurora_d3d12_res_ref_create(res);
      res_list_add(dev, res);
   }

   return S_OK;
}

static HRESULT APIENTRY
aurora_d3d12_CreateHeapAndResource_0003(
   D3D12DDI_HDEVICE hDevice,
   CONST D3D12DDIARG_CREATEHEAP_0001 *pCreateHeap,
   D3D12DDI_HHEAP hHeap,
   D3D12DDI_HRTRESOURCE hRTResource,
   CONST D3D12DDIARG_CREATERESOURCE_0003 *pCreateResource,
   CONST D3D12DDI_CLEAR_VALUES *pOptimizedClearValue,
   D3D12DDI_HRESOURCE hResource)
{
   (void)pOptimizedClearValue;
   return create_heap_and_resource_common(
      (struct aurora_d3d12_device *)hDevice.pDrvPrivate,
      pCreateHeap, hHeap, hRTResource, pCreateResource, false, 0, NULL, false, hResource);
}

static HRESULT APIENTRY
aurora_d3d12_CreateHeapAndResource_0030(
   D3D12DDI_HDEVICE hDevice,
   CONST D3D12DDIARG_CREATEHEAP_0001 *pCreateHeap,
   D3D12DDI_HHEAP hHeap,
   D3D12DDI_HRTRESOURCE hRTResource,
   CONST D3D12DDIARG_CREATERESOURCE_0003 *pCreateResource,
   CONST D3D12DDI_CLEAR_VALUES *pOptimizedClearValue,
   D3D12DDI_HPROTECTEDRESOURCESESSION_0030 hProtected,
   D3D12DDI_HRESOURCE hResource)
{
   (void)pOptimizedClearValue; (void)hProtected;
   return create_heap_and_resource_common(
      (struct aurora_d3d12_device *)hDevice.pDrvPrivate,
      pCreateHeap, hHeap, hRTResource, pCreateResource, false, 0, NULL, false, hResource);
}

static HRESULT APIENTRY
aurora_d3d12_CreateHeapAndResource_0075(
   D3D12DDI_HDEVICE hDevice,
   CONST D3D12DDIARG_CREATEHEAP_0001 *pCreateHeap,
   D3D12DDI_HHEAP hHeap,
   D3D12DDI_HRTRESOURCE hRTResource,
   CONST D3D12DDIARG_CREATERESOURCE_0075 *pCreateResource,
   CONST D3D12DDI_CLEAR_VALUES *pOptimizedClearValue,
   D3D12DDI_HPROTECTEDRESOURCESESSION_0030 hProtected,
   D3D12DDI_HRESOURCE hResource)
{
   (void)pOptimizedClearValue; (void)hProtected;
   D3D12DDIARG_CREATERESOURCE_0003 base;
   const D3D12DDIARG_CREATERESOURCE_0003 *pbase = NULL;
   if (pCreateResource) {
      memcpy(&base, pCreateResource, sizeof(base));
      pbase = &base;
   }
   return create_heap_and_resource_common(
      (struct aurora_d3d12_device *)hDevice.pDrvPrivate,
      pCreateHeap, hHeap, hRTResource, pbase, false, 0, NULL, false, hResource);
}

static HRESULT APIENTRY
aurora_d3d12_CreateHeapAndResource_0088(
   D3D12DDI_HDEVICE hDevice,
   CONST D3D12DDIARG_CREATEHEAP_0001 *pCreateHeap,
   D3D12DDI_HHEAP hHeap,
   D3D12DDI_HRTRESOURCE hRTResource,
   CONST D3D12DDIARG_CREATERESOURCE_0088 *pCreateResource,
   CONST D3D12DDI_CLEAR_VALUES *pOptimizedClearValue,
   D3D12DDI_HPROTECTEDRESOURCESESSION_0030 hProtected,
   D3D12DDI_HRESOURCE hResource)
{
   (void)pOptimizedClearValue; (void)hProtected;
   D3D12DDIARG_CREATERESOURCE_0003 base;
   const D3D12DDIARG_CREATERESOURCE_0003 *pbase = NULL;
   uint32_t ncast = 0;
   const DXGI_FORMAT *cast = NULL;
   bool is_rt_as = false;
   if (pCreateResource) {
      memcpy(&base, pCreateResource, sizeof(base));
      pbase = &base;
      ncast = pCreateResource->NumCastableFormats;
      cast = pCreateResource->pCastableFormats;
      is_rt_as = (pCreateResource->Flags &
                  D3D12DDI_RESOURCE_FLAG_0088_RAYTRACING_ACCELERATION_STRUCTURE) != 0;
      if (is_rt_as &&
          (!(pCreateResource->Flags & D3D12DDI_RESOURCE_FLAG_0022_UNORDERED_ACCESS) ||
           pCreateResource->ResourceType != D3D12DDI_RT_BUFFER))
         return E_INVALIDARG;
   }
   return create_heap_and_resource_common(
      (struct aurora_d3d12_device *)hDevice.pDrvPrivate,
      pCreateHeap, hHeap, hRTResource, pbase, true, ncast, cast, is_rt_as, hResource);
}

static D3D12DDI_HEAP_AND_RESOURCE_SIZES APIENTRY
aurora_d3d12_CalcPrivateOpenedHeapAndResourceSizes_0003(
   D3D12DDI_HDEVICE hDevice,
   CONST D3D12DDIARG_OPENHEAP_0003 *pOpenHeap)
{
   (void)hDevice; (void)pOpenHeap;
   D3D12DDI_HEAP_AND_RESOURCE_SIZES s;
   s.Heap = sizeof(struct aurora_d3d12_heap);
   s.Resource = sizeof(struct aurora_d3d12_resource);
   return s;
}

static D3D12DDI_HEAP_AND_RESOURCE_SIZES APIENTRY
aurora_d3d12_CalcPrivateOpenedHeapAndResourceSizes_0043(
   D3D12DDI_HDEVICE hDevice,
   CONST D3D12DDIARG_OPENHEAP_0003 *pOpenHeap,
   D3D12DDI_HPROTECTEDRESOURCESESSION_0030 hProtected)
{
   (void)hProtected;
   return aurora_d3d12_CalcPrivateOpenedHeapAndResourceSizes_0003(hDevice, pOpenHeap);
}

static HRESULT APIENTRY
aurora_d3d12_OpenHeapAndResource_0003(
   D3D12DDI_HDEVICE hDevice,
   CONST D3D12DDIARG_OPENHEAP_0003 *pOpenHeap,
   D3D12DDI_HHEAP hHeap,
   D3D12DDI_HRTRESOURCE hRTResource,
   D3D12DDI_HRESOURCE hResource)
{
   struct aurora_d3d12_device *dev =
      (struct aurora_d3d12_device *)hDevice.pDrvPrivate;
   struct aurora_d3d12_heap *heap =
      (struct aurora_d3d12_heap *)hHeap.pDrvPrivate;
   struct aurora_d3d12_resource *res =
      (struct aurora_d3d12_resource *)hResource.pDrvPrivate;

   if (!dev || !pOpenHeap)
      return E_INVALIDARG;

   D3DKMT_HANDLE km_alloc = 0;
   uint64_t size = 65536u;
   uint64_t std_desc = 0;
   uint32_t ap_flags = 0;
   if (pOpenHeap->NumAllocations > 0 && pOpenHeap->pOpenAllocationInfo) {
      km_alloc = pOpenHeap->pOpenAllocationInfo[0].hAllocation;
      if (pOpenHeap->pOpenAllocationInfo[0].PrivateDriverDataSize >=
          sizeof(struct agxw_alloc_private)) {
         const struct agxw_alloc_private *ap =
            (const struct agxw_alloc_private *)
               pOpenHeap->pOpenAllocationInfo[0].pPrivateDriverData;
         if (ap && ap->size >= 4096u) {
            size = align_up_u64(ap->size, 65536u);
            std_desc = ap->reserved;
            ap_flags = ap->flags;
         }
      }
   }

   if (heap) {
      memset(heap, 0, sizeof(*heap));
      InitializeSRWLock(&heap->map_lock);
      heap->dev = dev;
      heap->km_alloc = km_alloc;
      heap->km_resource = pOpenHeap->hKMResource.handle;
      heap->size = size;
      heap->kmd_flags = ap_flags;
      heap->is_primary = (ap_flags & AGXW_ALLOC_PRIMARY) != 0u;
      heap->owns_km_alloc = false;

      if (dev->hk_ready && km_alloc != 0) {
         VkMemoryAllocateFlagsInfo flags_info = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
            .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
         };
         VkImportMemoryWin32HandleInfoKHR imp = {
            .sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_WIN32_HANDLE_INFO_KHR,
            .pNext = &flags_info,
            .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_KMT_BIT,
            .handle = (HANDLE)(uintptr_t)(AGX_D3DKMT_LOCAL_ALLOCATION_TAG |
                                          (uint64_t)km_alloc),
         };
         VkMemoryAllocateInfo mai = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            .pNext = &imp,
            .allocationSize = size,
            .memoryTypeIndex = dev->mem_type_local_import,
         };
         if (dev->vkt->AllocateMemory(dev->vk_device, &mai, NULL,
                                      &heap->vk_mem) == VK_SUCCESS) {
            struct hk_device_memory *hk_mem =
               hk_device_memory_from_handle(heap->vk_mem);
            heap->agx_bo = hk_mem->bo;
            heap->gpu_va = hk_mem->bo->va->addr;
            if (heap->agx_bo && heap->agx_bo->dev &&
                !(heap->agx_bo->flags & (AGX_BO_PRIMARY | AGX_BO_NO_CPU_MAP))) {
               agx_d3dkmt_bo_set_ambient_cpu_read(heap->agx_bo->dev,
                                                  heap->agx_bo, false, false);
               heap->track_external_map = true;
            }

            if (!heap->is_primary) {
               VkBufferCreateInfo bci = {
                  .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                  .size = size,
                  .usage = default_vk_buffer_usage(dev),
                  .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
               };
               if (dev->vkt->CreateBuffer(dev->vk_device, &bci, NULL,
                                          &heap->vk_buffer) == VK_SUCCESS) {
                  dev->vkt->BindBufferMemory(dev->vk_device, heap->vk_buffer,
                                             heap->vk_mem, 0);
               }
            }
         }
      }
      heap_list_add(dev, heap);
   }

   if (res) {
      memset(res, 0, sizeof(*res));
      res->dev = dev;
      res->heap = heap;
      res->rt_resource = hRTResource;
      res->km_alloc = km_alloc;
      res->size = size;
      res->gpu_va = heap ? heap->gpu_va : 0;

      /* Reconstruct VkImage or VkBuffer binding for opened shared resource */
      if (heap && heap->vk_mem && dev->hk_ready) {
         uint64_t tag = std_desc >> 56;
         if (tag == AGXW_STANDARD_DESC_TAG) {
            uint32_t w = (uint32_t)(std_desc & AGXW_STANDARD_DESC_DIM_MASK);
            uint32_t h = (uint32_t)((std_desc >> 20) & AGXW_STANDARD_DESC_DIM_MASK);
            uint32_t d3d9_fmt =
               (uint32_t)((std_desc >> 40) & AGXW_STANDARD_DESC_FORMAT_MASK);
            DXGI_FORMAT dxgi_fmt = (d3d9_fmt == 32u) ? DXGI_FORMAT_R8G8B8A8_UNORM
                                 : (d3d9_fmt == 113u) ? DXGI_FORMAT_R16G16B16A16_FLOAT
                                 : (d3d9_fmt == 31u) ? DXGI_FORMAT_R10G10B10A2_UNORM
                                 : DXGI_FORMAT_B8G8R8A8_UNORM;
            uint64_t bpp = (dxgi_fmt == DXGI_FORMAT_R16G16B16A16_FLOAT) ? 8u : 4u;
            /* Shared linear byte buffers (e.g. 65536x1 from D3D11/DXGI with
             * d3d9_fmt=0 or byte width == heap size) cannot fit a 4B/px 2D image
             * in the heap; bind them as VkBuffer instead of failing CreateImage. */
            if (d3d9_fmt == 0u ||
                (h <= 1u && (uint64_t)w * bpp > size && (uint64_t)w <= size)) {
               res->desc.ResourceType = D3D12DDI_RT_BUFFER;
               res->desc.Width = (w && (uint64_t)w <= size) ? (uint64_t)w : size;
               res->desc.Height = 1;
               res->desc.DepthOrArraySize = 1;
               res->desc.MipLevels = 1;
               res->desc.SampleDesc.Count = 1;
               aurora_d3d12_bind_resource_vk(dev, res, heap);
            } else {
               res->desc.ResourceType = D3D12DDI_RT_TEXTURE2D;
               res->desc.Width = w ? w : 1u;
               res->desc.Height = h ? h : 1u;
               res->desc.DepthOrArraySize = 1;
               res->desc.MipLevels = 1;
               res->desc.SampleDesc.Count = 1;
               res->desc.Flags = D3D12DDI_RESOURCE_FLAG_0003_RENDER_TARGET;
               res->desc.Format = dxgi_fmt;
               uint64_t shared_pitch = res->desc.Width * bpp;
               if (ap_flags & AGXW_ALLOC_PITCH_ALIGN128)
                  shared_pitch = align_up_u64(shared_pitch, 128u);
               if ((shared_pitch & 15u) == 0u && shared_pitch <= UINT32_MAX &&
                   shared_pitch * res->desc.Height <= size) {
                  heap->linear_row_pitch = (uint32_t)shared_pitch;
                  res->desc.Layout = D3D12DDI_TL_ROW_MAJOR;
               }
               res->is_primary = heap->is_primary;
               aurora_d3d12_bind_resource_vk(dev, res, heap);
            }
         } else {
            res->desc.ResourceType = D3D12DDI_RT_BUFFER;
            res->desc.Width = size;
            res->desc.Height = 1;
            res->desc.DepthOrArraySize = 1;
            res->desc.MipLevels = 1;
            res->desc.SampleDesc.Count = 1;
            aurora_d3d12_bind_resource_vk(dev, res, heap);
         }
      }
      res->ref = aurora_d3d12_res_ref_create(res);
      res_list_add(dev, res);
   }

   return S_OK;
}

static HRESULT APIENTRY
aurora_d3d12_OpenHeapAndResource_0043(
   D3D12DDI_HDEVICE hDevice,
   CONST D3D12DDIARG_OPENHEAP_0003 *pOpenHeap,
   D3D12DDI_HHEAP hHeap,
   D3D12DDI_HRTRESOURCE hRTResource,
   D3D12DDI_HPROTECTEDRESOURCESESSION_0030 hProtected,
   D3D12DDI_HRESOURCE hResource)
{
   (void)hProtected;
   return aurora_d3d12_OpenHeapAndResource_0003(
      hDevice, pOpenHeap, hHeap, hRTResource, hResource);
}

static int
cmp_ptr_asc(const void *a, const void *b)
{
   uintptr_t pa = (uintptr_t)*(const void *const *)a;
   uintptr_t pb = (uintptr_t)*(const void *const *)b;
   return (pa > pb) - (pa < pb);
}

static void
ww_list_add_locked(struct aurora_d3d12_device *dev,
                   struct aurora_d3d12_heap *heap)
{
   if (heap->in_ww_list)
      return;
   heap->ww_prev = NULL;
   heap->ww_next = dev->ww_heaps;
   if (dev->ww_heaps)
      dev->ww_heaps->ww_prev = heap;
   dev->ww_heaps = heap;
   heap->in_ww_list = true;
}

static void
ww_list_remove_locked(struct aurora_d3d12_device *dev,
                      struct aurora_d3d12_heap *heap)
{
   if (!heap->in_ww_list)
      return;
   if (heap->ww_prev)
      heap->ww_prev->ww_next = heap->ww_next;
   else if (dev->ww_heaps == heap)
      dev->ww_heaps = heap->ww_next;
   if (heap->ww_next)
      heap->ww_next->ww_prev = heap->ww_prev;
   heap->ww_prev = NULL;
   heap->ww_next = NULL;
   heap->in_ww_list = false;
}

static void
aurora_d3d12_mark_bo_dirty_chunked(struct agx_bo *bo, uint64_t off,
                                   uint64_t size)
{
   if (!bo || size == 0)
      return;
   const uint64_t max_chunk = UINT64_C(64) * 1024u * 1024u;
   while (size > 0) {
      uint64_t chunk = size > max_chunk ? max_chunk : size;
      agx_bo_mark_cpu_written(bo, off, chunk);
      off += chunk;
      size -= chunk;
   }
}

static void
aurora_d3d12_invalidate_heap_cache_range_locked(struct aurora_d3d12_device *dev,
                                                struct aurora_d3d12_heap *heap,
                                                uint64_t offset,
                                                uint64_t length);

static void
flush_ww_upload_run(struct aurora_d3d12_heap *heap, uint64_t copy_start,
                    uint64_t copy_end)
{
   struct aurora_ww_track *t = &heap->ww_track;
   if (heap->ww_demoted &&
       (heap->kmd_flags & AGXW_ALLOC_WRITEBACK) &&
       t->pages && t->base && copy_start < copy_end) {
      /* On WRITEBACK heaps, wc_ptr is CPU-cached memory. If a prior nested Map
       * pulled a tracked page into the CPU cache and the GPU later wrote word A
       * in a cache line while the CPU wrote word B in the same line, storing B
       * via aurora_ww_push_words() before invalidating would dirty the stale
       * line and overwrite word A when cleaned back to RAM. Invalidate tracked
       * dirty pages before storing modified words into wc_ptr (covering submit,
       * nested Map, and UnmapHeap alike). */
      uint32_t p = (uint32_t)(copy_start / AURORA_WW_PAGE);
      uint32_t p_end =
         (uint32_t)((copy_end + AURORA_WW_PAGE - 1u) / AURORA_WW_PAGE);
      if (p_end > t->page_count)
         p_end = t->page_count;
      bool invalidated = false;
      while (p < p_end) {
         if (!BITSET_TEST(t->pages, p)) {
            p++;
            continue;
         }
         uint32_t run_end = p + 1u;
         while (run_end < p_end && BITSET_TEST(t->pages, run_end))
            run_end++;
         const uint64_t inv_start = (uint64_t)p * AURORA_WW_PAGE;
         uint64_t inv_end = (uint64_t)run_end * AURORA_WW_PAGE;
         if (inv_end > heap->size)
            inv_end = heap->size;
         if (inv_end > inv_start) {
            aurora_d3d12_invalidate_heap_cache_range_locked(
               heap->dev, heap, inv_start, inv_end - inv_start);
            invalidated = true;
         }
         p = run_end;
      }
      if (invalidated)
         aurora_d3d12_cpu_dsb();
   }
   aurora_ww_track_upload(t, heap->ww_ptr, heap->wc_ptr, copy_start, copy_end);
}

/* Caller holds heap->map_lock Exclusive and owns `addrs`, scratch space for
 * `cap` page addresses. Returns true if any bytes were written into
 * heap->wc_ptr. */
static bool
flush_ww_heap_with(struct aurora_d3d12_heap *heap, void **addrs, ULONG_PTR cap)
{
   if (!heap->ww_ptr || !heap->wc_ptr || heap->size == 0)
      return false;

   bool flushed_any = false;

   /* Drain dirty 4 KiB pages in chunks of `cap` until GetWriteWatch returns
    * fewer than `cap` addresses so large multi-chunk uploads never fall back
    * to blind full-heap copies. For demoted heaps (GPU-writable after initial
    * map), never copy untouched pages over GPU writes in heap->wc_ptr. */
   const unsigned max_passes =
      (unsigned)(heap->size / ((uint64_t)cap * 4096u)) + 4u;
   for (unsigned pass = 0; pass < max_passes; pass++) {
      ULONG_PTR count = cap;
      DWORD gran = 0;
      UINT rc = GetWriteWatch(WRITE_WATCH_FLAG_RESET, heap->ww_ptr,
                              (SIZE_T)heap->size, addrs, &count, &gran);
      if (rc != 0) {
         if (heap->ww_demoted)
            return flushed_any;
         ResetWriteWatch(heap->ww_ptr, (SIZE_T)heap->size);
         memcpy(heap->wc_ptr, heap->ww_ptr, (size_t)heap->size);
         aurora_d3d12_mark_bo_dirty_chunked(heap->agx_bo, 0, heap->size);
         return true;
      }
      if (count == 0)
         return flushed_any;

      if (gran == 0)
         gran = 4096u;

      bool sorted = true;
      for (ULONG_PTR i = 1; i < count; i++) {
         if ((uintptr_t)addrs[i] < (uintptr_t)addrs[i - 1]) {
            sorted = false;
            break;
         }
      }
      if (!sorted)
         qsort(addrs, (size_t)count, sizeof(void *), cmp_ptr_asc);

      const uintptr_t base = (uintptr_t)heap->ww_ptr;
      const uint64_t limit = heap->size;
      uint64_t copy_start = 0, copy_end = 0;
      uint64_t mark_start = 0, mark_end = 0;
      bool have_copy = false;
      bool have_mark = false;

      for (ULONG_PTR i = 0; i < count; i++) {
         uintptr_t pa = (uintptr_t)addrs[i];
         if (pa < base)
            continue;
         uint64_t off = (uint64_t)(pa - base);
         if (off >= limit)
            continue;
         uint64_t end = off + (uint64_t)gran;
         if (end > limit)
            end = limit;

         if (!have_copy) {
            copy_start = off;
            copy_end = end;
            have_copy = true;
         } else if (off <= copy_end) {
            if (end > copy_end)
               copy_end = end;
         } else {
            flush_ww_upload_run(heap, copy_start, copy_end);
            copy_start = off;
            copy_end = end;
         }

         uint64_t uat_off = off & ~UINT64_C(0x3fff);
         uint64_t uat_end = (end + UINT64_C(0x3fff)) & ~UINT64_C(0x3fff);
         if (uat_end > limit)
            uat_end = limit;
         if (!have_mark) {
            mark_start = uat_off;
            mark_end = uat_end;
            have_mark = true;
         } else if (uat_off <= mark_end) {
            /* Merge only contiguous or overlapping dirty 16 KiB UAT pages so
             * scattered 4 KiB CPU writes do not pull clean intervening pages
             * into slow uncached WC KMD shadow copies. */
            if (uat_end > mark_end)
               mark_end = uat_end;
         } else {
            aurora_d3d12_mark_bo_dirty_chunked(heap->agx_bo, mark_start,
                                               mark_end - mark_start);
            mark_start = uat_off;
            mark_end = uat_end;
         }
      }
      if (have_copy) {
         flush_ww_upload_run(heap, copy_start, copy_end);
         flushed_any = true;
      }
      if (have_mark) {
         aurora_d3d12_mark_bo_dirty_chunked(heap->agx_bo, mark_start,
                                            mark_end - mark_start);
      }
      if (count < cap)
         return flushed_any;
   }

   /* Exceeded max_passes in a single submit (concurrent writes outpaced drain):
    * never clobber GPU writes on a demoted heap; otherwise ResetWriteWatch
    * before full memcpy so concurrent writes re-arm cleanly. */
   if (heap->ww_demoted)
      return flushed_any;
   ResetWriteWatch(heap->ww_ptr, (SIZE_T)heap->size);
   memcpy(heap->wc_ptr, heap->ww_ptr, (size_t)heap->size);
   aurora_d3d12_mark_bo_dirty_chunked(heap->agx_bo, 0, heap->size);
   return true;
}

/* Caller holds dev->ww_lock Exclusive and heap->map_lock Exclusive. */
static bool
aurora_d3d12_flush_ww_heap_locked(struct aurora_d3d12_device *dev,
                                  struct aurora_d3d12_heap *heap)
{
   void *stack_addrs[512];
   if (dev->ww_addrs)
      return flush_ww_heap_with(heap, dev->ww_addrs, 16384u);
   return flush_ww_heap_with(heap, stack_addrs, ARRAY_SIZE(stack_addrs));
}

/* Whether the GPU has finished everything submitted so far. */
static bool
all_submits_retired(struct aurora_d3d12_device *dev)
{
   if (!dev->vkt || !dev->vk_device || dev->retire_timeline_count == 0)
      return false;
   for (uint32_t t = 0; t < dev->retire_timeline_count; t++) {
      struct aurora_d3d12_retire_timeline *tl = &dev->retire_timelines[t];
      AcquireSRWLockExclusive(&tl->prep_lock);
      const bool preparing =
         tl->active_prep_count != 0u || tl->oom_active_preps != 0u;
      const uint64_t submitted = tl->submitted_seq;
      ReleaseSRWLockExclusive(&tl->prep_lock);

      uint64_t done = 0;
      if (preparing || !tl->sem ||
          dev->vkt->GetSemaphoreCounterValue(dev->vk_device, tl->sem, &done) !=
             VK_SUCCESS ||
          done < submitted)
         return false;
   }
   return true;
}

static void
ww_heap_uploaded(void *data, uint64_t off, uint64_t size)
{
   struct aurora_d3d12_heap *heap = (struct aurora_d3d12_heap *)data;
   const uint64_t start = off & ~UINT64_C(0x3fff);
   uint64_t end = align_up_u64(off + size, UINT64_C(0x4000));
   if (end > heap->size)
      end = heap->size;
   aurora_d3d12_mark_bo_dirty_chunked(heap->agx_bo, start, end - start);
}

static void
aurora_d3d12_invalidate_heap_cache_locked(struct aurora_d3d12_device *dev,
                                          struct aurora_d3d12_heap *heap);

/* Map a heap that already has a CPU pointer. Caller holds heap->map_lock
 * Exclusive. */
static HRESULT
map_heap_again_locked(struct aurora_d3d12_device *dev,
                      struct aurora_d3d12_heap *heap, bool see_gpu_writes,
                      VOID **ppData)
{
   struct aurora_ww_track *track = &heap->ww_track;
   if (see_gpu_writes && heap->ww_demoted && heap->ww_ptr &&
       heap->cpu_ptr == heap->ww_ptr) {
      /* Better no pointer than one that shows stale data. */
      if (track->failed)
         return E_OUTOFMEMORY;

      /* Reading wc is slow. Once a Map has seen the results of all GPU work,
       * there is nothing new to read until more is submitted. Take the count
       * first: work submitted while we look then counts as new. */
      const uint64_t submits =
         __atomic_load_n(&dev->ww_submits, __ATOMIC_SEQ_CST) + 1u;
      if (track->pages && track->idle_at != submits) {
         track->idle_at = all_submits_retired(dev) ? submits : 0u;
         aurora_d3d12_cpu_dsb();
         void *addrs[512];
         bool stored = flush_ww_heap_with(heap, addrs, ARRAY_SIZE(addrs));
         if (heap->kmd_flags & AGXW_ALLOC_WRITEBACK) {
            if (stored)
               aurora_d3d12_cpu_dsb();
            aurora_d3d12_invalidate_heap_cache_locked(dev, heap);
            aurora_d3d12_cpu_dsb();
         }
         if (aurora_ww_track_pull(track, heap->ww_ptr, heap->wc_ptr,
                                  ww_heap_uploaded, heap))
            stored = true;
         if (stored)
            aurora_d3d12_cpu_dsb();
      }
   } else if (heap->cpu_ptr != heap->ww_ptr) {
      aurora_d3d12_invalidate_heap_cache_locked(dev, heap);
   }
   heap->map_count++;
   if (ppData)
      *ppData = heap->cpu_ptr;
   return S_OK;
}

void
aurora_d3d12_flush_ww_heaps(struct aurora_d3d12_device *dev)
{
   if (!dev)
      return;
   bool flushed_any = false;
   __atomic_fetch_add(&dev->ww_submits, 1u, __ATOMIC_SEQ_CST);
   AcquireSRWLockExclusive(&dev->ww_lock);
   for (struct aurora_d3d12_heap *h = dev->ww_heaps; h; h = h->ww_next) {
      AcquireSRWLockExclusive(&h->map_lock);
      if (aurora_d3d12_flush_ww_heap_locked(dev, h))
         flushed_any = true;
      ReleaseSRWLockExclusive(&h->map_lock);
   }
   ReleaseSRWLockExclusive(&dev->ww_lock);
   if (flushed_any)
      aurora_d3d12_cpu_dsb();
}

static void
aurora_d3d12_unlock_wc_locked(struct aurora_d3d12_device *dev,
                              struct aurora_d3d12_heap *heap)
{
   if (!heap->wc_ptr)
      return;
   if (heap->wc_via_vk) {
      if (heap->vk_mem && dev->vkt)
         dev->vkt->UnmapMemory(dev->vk_device, heap->vk_mem);
   } else if (dev->kt_callbacks.pfnUnlock2Cb && heap->km_alloc) {
      D3DDDICB_UNLOCK2 u2;
      memset(&u2, 0, sizeof(u2));
      u2.hAllocation = heap->km_alloc;
      dev->kt_callbacks.pfnUnlock2Cb(dev->rt_device.handle, &u2);
   }
   heap->wc_ptr = NULL;
   heap->wc_via_vk = false;
}

static void
destroy_heap_internal(struct aurora_d3d12_device *dev,
                      struct aurora_d3d12_heap *heap)
{
   if (!dev || !heap)
      return;
   heap_list_remove(dev, heap);
   AcquireSRWLockExclusive(&dev->ww_lock);
   AcquireSRWLockExclusive(&heap->map_lock);
   ww_list_remove_locked(dev, heap);
   if (heap->cpu_ptr && heap->agx_bo && heap->agx_bo->dev) {
      agx_d3dkmt_bo_set_ambient_cpu_read(heap->agx_bo->dev, heap->agx_bo,
                                         false, false);
   }
   if (heap->wc_ptr) {
      aurora_d3d12_unlock_wc_locked(dev, heap);
   } else if (heap->cpu_ptr && !heap->ww_ptr) {
      if (heap->cpu_via_vk) {
         if (dev->hk_ready && heap->vk_mem && dev->vkt)
            dev->vkt->UnmapMemory(dev->vk_device, heap->vk_mem);
      } else if (heap->km_alloc && dev->kt_callbacks.pfnUnlock2Cb) {
         D3DDDICB_UNLOCK2 u2;
         memset(&u2, 0, sizeof(u2));
         u2.hAllocation = heap->km_alloc;
         dev->kt_callbacks.pfnUnlock2Cb(dev->rt_device.handle, &u2);
      }
   }
   if (heap->ww_ptr) {
      VirtualFree(heap->ww_ptr, 0, MEM_RELEASE);
      __atomic_store_n(&heap->ww_ptr, NULL, __ATOMIC_RELEASE);
   }
   aurora_ww_track_free(&heap->ww_track);
   heap->cpu_ptr = NULL;
   heap->cpu_via_vk = false;
   heap->map_count = 0;
   ReleaseSRWLockExclusive(&heap->map_lock);
   ReleaseSRWLockExclusive(&dev->ww_lock);
   if (dev->hk_ready && dev->vkt) {
      if (heap->vk_buffer)
         dev->vkt->DestroyBuffer(dev->vk_device, heap->vk_buffer, NULL);
      if (heap->vk_mem)
         dev->vkt->FreeMemory(dev->vk_device, heap->vk_mem, NULL);
   }
   heap->vk_buffer = VK_NULL_HANDLE;
   heap->vk_mem = VK_NULL_HANDLE;

   if (heap->owns_km_alloc && heap->km_alloc) {
      if (dev->rt_callbacks.pfnDeallocateCb) {
         D3D12DDICB_DEALLOCATE_0022 d12;
         memset(&d12, 0, sizeof(d12));
         d12.hResource = heap->rt_alloc_resource;
         if (!d12.hResource) {
            d12.NumAllocations = 1;
            d12.HandleList = &heap->km_alloc;
         }
         dev->rt_callbacks.pfnDeallocateCb(dev->rt_device, &d12);
      } else if (dev->kt_callbacks.pfnDeallocate2Cb) {
         D3DDDICB_DEALLOCATE2 d2;
         memset(&d2, 0, sizeof(d2));
         d2.hResource = heap->rt_alloc_resource;
         if (!d2.hResource) {
            d2.NumAllocations = 1;
            d2.HandleList = &heap->km_alloc;
         }
         dev->kt_callbacks.pfnDeallocate2Cb(dev->rt_device.handle, &d2);
      }
      heap->km_alloc = 0;
   }
}

static VOID APIENTRY
aurora_d3d12_DestroyHeapAndResource(D3D12DDI_HDEVICE hDevice,
                                    D3D12DDI_HHEAP hHeap,
                                    D3D12DDI_HRESOURCE hResource)
{
   struct aurora_d3d12_device *dev =
      (struct aurora_d3d12_device *)hDevice.pDrvPrivate;
   struct aurora_d3d12_heap *heap =
      (struct aurora_d3d12_heap *)hHeap.pDrvPrivate;
   struct aurora_d3d12_resource *res =
      (struct aurora_d3d12_resource *)hResource.pDrvPrivate;

   if (!dev)
      return;

   if (res) {
      res_list_remove(dev, res);
      aurora_d3d12_release_accel_structs_for_resource(dev, res);
      if (dev->hk_ready && dev->vkt) {
         if (res->vk_image)
            dev->vkt->DestroyImage(dev->vk_device, res->vk_image, NULL);
         if (res->vk_buffer)
            dev->vkt->DestroyBuffer(dev->vk_device, res->vk_buffer, NULL);
      }
      res->vk_image = VK_NULL_HANDLE;
      res->vk_buffer = VK_NULL_HANDLE;
      free(res->tile_bindings);
      res->tile_bindings = NULL;
      res->tile_count = 0;
      free(res->castable_formats);
      res->castable_formats = NULL;
      aurora_d3d12_res_ref_release(res->ref);
      res->ref = NULL;
      if (res->owns_reserved_heap && res->heap) {
         struct aurora_d3d12_heap *owned = res->heap;
         res->heap = NULL;
         res->owns_reserved_heap = false;
         destroy_heap_internal(dev, owned);
         free(owned);
      }
   }

   if (heap)
      destroy_heap_internal(dev, heap);
}

void
aurora_d3d12_heap_promote_cpu_write(struct aurora_d3d12_heap *heap)
{
   if (!heap || !__atomic_load_n(&heap->readback_only, __ATOMIC_ACQUIRE))
      return;
   AcquireSRWLockExclusive(&heap->map_lock);
   if (heap->readback_only) {
      __atomic_store_n(&heap->readback_only, false, __ATOMIC_RELEASE);
      heap->track_external_map = true;
      if (heap->agx_bo && heap->agx_bo->dev) {
         agx_d3dkmt_bo_set_conservative_write(heap->agx_bo->dev, heap->agx_bo,
                                              true);
         if (heap->cpu_ptr) {
            agx_d3dkmt_bo_set_ambient_cpu_read(heap->agx_bo->dev, heap->agx_bo,
                                               true, false);
         } else if (heap->agx_bo->va && heap->agx_bo->size > 0) {
            agx_bo_mark_cpu_written(heap->agx_bo, 0, heap->agx_bo->size);
         }
      }
   }
   ReleaseSRWLockExclusive(&heap->map_lock);
}

static void
aurora_d3d12_invalidate_heap_cache_range_locked(struct aurora_d3d12_device *dev,
                                                struct aurora_d3d12_heap *heap,
                                                uint64_t offset,
                                                uint64_t length)
{
   if (!dev || !heap || !heap->ww_demoted ||
       !(heap->kmd_flags & AGXW_ALLOC_WRITEBACK) ||
       !heap->km_alloc || !dev->kt_callbacks.pfnInvalidateCacheCb ||
       heap->size == 0 || offset >= heap->size || length == 0)
      return;
   if (length > heap->size - offset)
      length = heap->size - offset;
   uint64_t off = offset;
   const uint64_t end = offset + length;
   while (off < end) {
      uint64_t rem = end - off;
      SIZE_T chunk = (rem > (uint64_t)SIZE_MAX) ? SIZE_MAX : (SIZE_T)rem;
      D3DDDICB_INVALIDATECACHE ic;
      memset(&ic, 0, sizeof(ic));
      ic.hAllocation = heap->km_alloc;
      ic.Offset = (SIZE_T)off;
      ic.Length = chunk;
      HRESULT hr = dev->kt_callbacks.pfnInvalidateCacheCb(dev->rt_device.handle, &ic);
      if (FAILED(hr)) {
         aurora_d3d12_log("InvalidateCacheCb failed hr=0x%08x alloc=0x%x off=%llu len=%llu",
                          (unsigned)hr, (unsigned)heap->km_alloc,
                          (unsigned long long)off, (unsigned long long)chunk);
         break;
      }
      off += chunk;
   }
}

static void
aurora_d3d12_invalidate_heap_cache_locked(struct aurora_d3d12_device *dev,
                                          struct aurora_d3d12_heap *heap)
{
   if (!heap)
      return;
   aurora_d3d12_invalidate_heap_cache_range_locked(dev, heap, 0, heap->size);
}

void
aurora_d3d12_heap_disable_write_watch(struct aurora_d3d12_heap *heap)
{
   if (!heap)
      return;
   bool wb = (heap->kmd_flags & AGXW_ALLOC_WRITEBACK) != 0;
   if (!__atomic_load_n(&heap->use_write_watch, __ATOMIC_ACQUIRE) &&
       (!wb || __atomic_load_n(&heap->ww_demoted, __ATOMIC_ACQUIRE)))
      return;
   struct aurora_d3d12_device *dev = heap->dev;
   if (!dev)
      return;
   AcquireSRWLockExclusive(&dev->ww_lock);
   AcquireSRWLockExclusive(&heap->map_lock);
   if (heap->use_write_watch) {
      __atomic_store_n(&heap->use_write_watch, false, __ATOMIC_RELEASE);
      __atomic_store_n(&heap->ww_demoted, true, __ATOMIC_RELEASE);
      heap->track_external_map = true;
      if (heap->ww_ptr && heap->cpu_ptr == heap->ww_ptr) {
         /* Flush currently dirty 4 KiB pages into wc_ptr and keep heap in
          * dev->ww_heaps while the persistent ww_ptr mapping stays live so
          * future CPU writes are still synced page-by-page without ever
          * overwriting untouched GPU-written pages (ww_demoted forbids full
          * fallback memcpy). aurora_d3d12_resource_note_gpu_write() records
          * which pages a nested MapHeap must read back. Once unmapped,
          * subsequent MapHeap calls map directly to wc_ptr with
          * AGX_BO_EXTERNAL_CPU_MAP. */
         if (aurora_d3d12_flush_ww_heap_locked(dev, heap))
            aurora_d3d12_cpu_dsb();
      } else if (heap->ww_ptr) {
         VirtualFree(heap->ww_ptr, 0, MEM_RELEASE);
         __atomic_store_n(&heap->ww_ptr, NULL, __ATOMIC_RELEASE);
      }
      if (heap->agx_bo && heap->agx_bo->dev) {
         agx_d3dkmt_bo_set_conservative_write(heap->agx_bo->dev, heap->agx_bo,
                                              true);
      }
   } else if (wb && !heap->ww_demoted) {
      /* Cached upload heap that already fell back to direct mapping (e.g.
       * VirtualAlloc exhaustion) before first GPU write: mark ww_demoted so
       * MapHeap invalidates CPU caches before reading GPU writes. */
      __atomic_store_n(&heap->ww_demoted, true, __ATOMIC_RELEASE);
      heap->track_external_map = true;
      if (heap->agx_bo && heap->agx_bo->dev) {
         agx_d3dkmt_bo_set_conservative_write(heap->agx_bo->dev, heap->agx_bo,
                                              true);
      }
   }
   ReleaseSRWLockExclusive(&heap->map_lock);
   ReleaseSRWLockExclusive(&dev->ww_lock);
}

void
aurora_d3d12_resource_note_gpu_write(struct aurora_d3d12_resource *res,
                                     uint64_t offset, uint64_t size)
{
   struct aurora_d3d12_heap *heap = res ? res->heap : NULL;
   if (!heap)
      return;

   aurora_d3d12_heap_disable_write_watch(heap);
   /* A demoted heap never gets a new shadow, so without one every mapping is
    * the allocation itself. */
   if (!__atomic_load_n(&heap->ww_ptr, __ATOMIC_ACQUIRE))
      return;

   if (res->size) {
      if (offset >= res->size)
         return;
      size = size < res->size - offset ? size : res->size - offset;
   }

   AcquireSRWLockExclusive(&heap->map_lock);
   if (heap->ww_demoted && heap->ww_ptr && heap->cpu_ptr == heap->ww_ptr &&
       offset < heap->size && res->heap_offset < heap->size - offset) {
      const bool had_failed = heap->ww_track.failed;
      if (!aurora_ww_track_add(&heap->ww_track, heap->ww_ptr, heap->wc_ptr,
                               heap->size, res->heap_offset + offset, size) &&
          !had_failed)
         aurora_d3d12_log("out of memory tracking GPU writes to mapped heap "
                          "%p; mapping it again will fail", (void *)heap);
   }
   ReleaseSRWLockExclusive(&heap->map_lock);
}

void
aurora_d3d12_note_gpu_write_va(struct aurora_d3d12_device *dev,
                               uint64_t gpu_va, uint64_t size)
{
   if (!dev || gpu_va == 0)
      return;
   /* res_lock keeps DestroyHeapAndResource() from freeing the heap. */
   AcquireSRWLockShared(&dev->res_lock);
   uint64_t off = 0;
   struct aurora_d3d12_resource *res =
      aurora_d3d12_find_resource_by_va_locked(dev, gpu_va, &off);
   aurora_d3d12_resource_note_gpu_write(res, off, size);
   ReleaseSRWLockShared(&dev->res_lock);
}

/* `see_gpu_writes` is false for the driver's own reads while recording: no
 * GPU work ran on their behalf, and bytes the application rewrote with an
 * unchanged value must not turn into older GPU data before the next submit. */
static HRESULT
map_heap(struct aurora_d3d12_device *dev, struct aurora_d3d12_heap *heap,
         bool see_gpu_writes, VOID **ppData)
{
   if (!dev || !heap)
      return E_INVALIDARG;

   aurora_d3d12_cpu_dsb();

   /* Fast path: already mapped. */
   AcquireSRWLockExclusive(&heap->map_lock);
   if (heap->cpu_ptr) {
      HRESULT hr = map_heap_again_locked(dev, heap, see_gpu_writes, ppData);
      ReleaseSRWLockExclusive(&heap->map_lock);
      return hr;
   }
   bool want_ww = __atomic_load_n(&heap->use_write_watch, __ATOMIC_ACQUIRE);
   ReleaseSRWLockExclusive(&heap->map_lock);

   if (want_ww) {
      AcquireSRWLockExclusive(&dev->ww_lock);
      AcquireSRWLockExclusive(&heap->map_lock);
      if (heap->cpu_ptr) {
         HRESULT hr = map_heap_again_locked(dev, heap, see_gpu_writes, ppData);
         ReleaseSRWLockExclusive(&heap->map_lock);
         ReleaseSRWLockExclusive(&dev->ww_lock);
         return hr;
      }
      if (!__atomic_load_n(&heap->use_write_watch, __ATOMIC_ACQUIRE)) {
         ReleaseSRWLockExclusive(&heap->map_lock);
         ReleaseSRWLockExclusive(&dev->ww_lock);
         goto direct_map;
      }

      if (!heap->wc_ptr) {
         if (dev->hk_using_rt_bridge && dev->kt_callbacks.pfnLock2Cb &&
             heap->km_alloc) {
            D3DDDICB_LOCK2 l2;
            memset(&l2, 0, sizeof(l2));
            l2.hAllocation = heap->km_alloc;
            HRESULT hr = dev->kt_callbacks.pfnLock2Cb(dev->rt_device.handle, &l2);
            if (SUCCEEDED(hr) && l2.pData) {
               heap->wc_ptr = l2.pData;
               heap->wc_via_vk = false;
            }
         }
         if (!heap->wc_ptr && heap->vk_mem && dev->vkt) {
            void *ptr = NULL;
            if (dev->vkt->MapMemory(dev->vk_device, heap->vk_mem, 0,
                                    heap->size, 0, &ptr) == VK_SUCCESS && ptr) {
               heap->wc_ptr = ptr;
               heap->wc_via_vk = true;
            }
         }
         if (!heap->wc_ptr) {
            ReleaseSRWLockExclusive(&heap->map_lock);
            ReleaseSRWLockExclusive(&dev->ww_lock);
            return E_FAIL;
         }
      }

      if (!heap->ww_ptr) {
         heap->ww_ptr = VirtualAlloc(
            NULL, (SIZE_T)heap->size,
            MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE);
         if (!heap->ww_ptr) {
            /* Graceful fallback to direct WC mapping under virtual address exhaustion. */
            __atomic_store_n(&heap->use_write_watch, false, __ATOMIC_RELEASE);
            heap->track_external_map = true;
            heap->cpu_ptr = heap->wc_ptr;
            heap->cpu_via_vk = heap->wc_via_vk;
            heap->wc_ptr = NULL;
            heap->wc_via_vk = false;
            heap->map_count = 1;
            if (heap->agx_bo && heap->agx_bo->dev) {
               agx_d3dkmt_bo_set_ambient_cpu_read(heap->agx_bo->dev,
                                                  heap->agx_bo, true, false);
               agx_d3dkmt_bo_set_conservative_write(heap->agx_bo->dev,
                                                    heap->agx_bo, true);
            }
            if (ppData)
               *ppData = heap->cpu_ptr;
            ReleaseSRWLockExclusive(&heap->map_lock);
            ReleaseSRWLockExclusive(&dev->ww_lock);
            return S_OK;
         }
      }

      heap->cpu_ptr = heap->ww_ptr;
      heap->map_count = 1;
      ww_list_add_locked(dev, heap);
      if (ppData)
         *ppData = heap->ww_ptr;
      ReleaseSRWLockExclusive(&heap->map_lock);
      ReleaseSRWLockExclusive(&dev->ww_lock);
      return S_OK;
   }

direct_map:
   AcquireSRWLockExclusive(&heap->map_lock);
   if (heap->cpu_ptr) {
      HRESULT hr = map_heap_again_locked(dev, heap, see_gpu_writes, ppData);
      ReleaseSRWLockExclusive(&heap->map_lock);
      return hr;
   }

   /* If HK is running standalone (diagnostic fallback), map via VkDeviceMemory */
   if (!dev->hk_using_rt_bridge && heap->vk_mem && dev->vkt) {
      void *ptr = NULL;
      VkResult vr = dev->vkt->MapMemory(dev->vk_device, heap->vk_mem, 0,
                                        heap->size, 0, &ptr);
      if (vr == VK_SUCCESS && ptr) {
         aurora_d3d12_invalidate_heap_cache_locked(dev, heap);
         heap->cpu_ptr = ptr;
         heap->cpu_via_vk = true;
         heap->map_count = 1;
         if (ppData)
            *ppData = ptr;
         ReleaseSRWLockExclusive(&heap->map_lock);
         return S_OK;
      }
   }

   if (dev->kt_callbacks.pfnLock2Cb && heap->km_alloc) {
      D3DDDICB_LOCK2 l2;
      memset(&l2, 0, sizeof(l2));
      l2.hAllocation = heap->km_alloc;
      HRESULT hr = dev->kt_callbacks.pfnLock2Cb(dev->rt_device.handle, &l2);
      if (SUCCEEDED(hr) && l2.pData) {
         aurora_d3d12_invalidate_heap_cache_locked(dev, heap);
         heap->cpu_ptr = l2.pData;
         heap->cpu_via_vk = false;
         heap->map_count = 1;
         if (heap->track_external_map && heap->agx_bo && heap->agx_bo->dev) {
            agx_d3dkmt_bo_set_ambient_cpu_read(heap->agx_bo->dev, heap->agx_bo,
                                               true, false);
         }
         if (ppData)
            *ppData = l2.pData;
         ReleaseSRWLockExclusive(&heap->map_lock);
         return S_OK;
      }
      aurora_d3d12_log("MapHeap Lock2Cb failed hr=0x%08x alloc=0x%x",
                       (unsigned)hr, (unsigned)heap->km_alloc);
   }

   /* Fallback to VkMapMemory if Lock2Cb wasn't available or rejected */
   if (heap->vk_mem && dev->vkt) {
      void *ptr = NULL;
      if (dev->vkt->MapMemory(dev->vk_device, heap->vk_mem, 0, heap->size, 0, &ptr) == VK_SUCCESS &&
          ptr) {
         aurora_d3d12_invalidate_heap_cache_locked(dev, heap);
         heap->cpu_ptr = ptr;
         heap->cpu_via_vk = true;
         heap->map_count = 1;
         if (heap->track_external_map && heap->agx_bo && heap->agx_bo->dev) {
            agx_d3dkmt_bo_set_ambient_cpu_read(heap->agx_bo->dev, heap->agx_bo,
                                               true, false);
         }
         if (ppData)
            *ppData = ptr;
         ReleaseSRWLockExclusive(&heap->map_lock);
         return S_OK;
      }
   }

   ReleaseSRWLockExclusive(&heap->map_lock);
   return E_FAIL;
}

static HRESULT APIENTRY
aurora_d3d12_MapHeap(D3D12DDI_HDEVICE hDevice,
                     D3D12DDI_HHEAP hHeap,
                     VOID **ppData)
{
   return map_heap((struct aurora_d3d12_device *)hDevice.pDrvPrivate,
                   (struct aurora_d3d12_heap *)hHeap.pDrvPrivate,
                   true, ppData);
}

static VOID APIENTRY
aurora_d3d12_UnmapHeap(D3D12DDI_HDEVICE hDevice, D3D12DDI_HHEAP hHeap)
{
   struct aurora_d3d12_device *dev =
      (struct aurora_d3d12_device *)hDevice.pDrvPrivate;
   struct aurora_d3d12_heap *heap =
      (struct aurora_d3d12_heap *)hHeap.pDrvPrivate;
   if (!dev || !heap)
      return;

   aurora_d3d12_cpu_dsb();

   AcquireSRWLockExclusive(&dev->ww_lock);
   AcquireSRWLockExclusive(&heap->map_lock);
   if (!heap->cpu_ptr || heap->map_count <= 0) {
      ReleaseSRWLockExclusive(&heap->map_lock);
      ReleaseSRWLockExclusive(&dev->ww_lock);
      return;
   }
   heap->map_count--;
   if (heap->map_count > 0) {
      ReleaseSRWLockExclusive(&heap->map_lock);
      ReleaseSRWLockExclusive(&dev->ww_lock);
      return;
   }

   if (heap->ww_ptr && heap->cpu_ptr == heap->ww_ptr) {
      bool still_ww = __atomic_load_n(&heap->use_write_watch, __ATOMIC_ACQUIRE);
      bool flushed = aurora_d3d12_flush_ww_heap_locked(dev, heap);
      ww_list_remove_locked(dev, heap);
      aurora_d3d12_unlock_wc_locked(dev, heap);
      heap->cpu_ptr = NULL;
      heap->cpu_via_vk = false;
      if (!still_ww) {
         VirtualFree(heap->ww_ptr, 0, MEM_RELEASE);
         __atomic_store_n(&heap->ww_ptr, NULL, __ATOMIC_RELEASE);
         aurora_ww_track_free(&heap->ww_track);
      }
      ReleaseSRWLockExclusive(&heap->map_lock);
      ReleaseSRWLockExclusive(&dev->ww_lock);
      if (flushed)
         aurora_d3d12_cpu_dsb();
      return;
   }

   ReleaseSRWLockExclusive(&dev->ww_lock);

   if (heap->track_external_map && heap->agx_bo && heap->agx_bo->dev) {
      agx_d3dkmt_bo_set_ambient_cpu_read(heap->agx_bo->dev, heap->agx_bo,
                                         false, true);
   }
   if (heap->cpu_via_vk) {
      if (heap->vk_mem && dev->vkt)
         dev->vkt->UnmapMemory(dev->vk_device, heap->vk_mem);
   } else if (dev->kt_callbacks.pfnUnlock2Cb && heap->km_alloc) {
      D3DDDICB_UNLOCK2 u2;
      memset(&u2, 0, sizeof(u2));
      u2.hAllocation = heap->km_alloc;
      dev->kt_callbacks.pfnUnlock2Cb(dev->rt_device.handle, &u2);
   }
   heap->cpu_ptr = NULL;
   heap->cpu_via_vk = false;
   ReleaseSRWLockExclusive(&heap->map_lock);
}

bool
aurora_d3d12_resource_is_cpu_readable(const struct aurora_d3d12_resource *res)
{
   if (!res || !res->is_buffer || !res->heap)
      return false;
   return res->heap->desc.CPUPageProperty == D3D12DDI_CPU_PAGE_PROPERTY_WRITE_COMBINE ||
          res->heap->desc.CPUPageProperty == D3D12DDI_CPU_PAGE_PROPERTY_WRITE_BACK;
}

bool
aurora_d3d12_resource_is_live(struct aurora_d3d12_device *dev,
                              const struct aurora_d3d12_resource *target)
{
   if (!dev || !target)
      return false;
   bool found = false;
   AcquireSRWLockShared(&dev->res_lock);
   for (struct aurora_d3d12_resource *r = dev->res_list; r; r = r->next) {
      if (r == target) {
         found = true;
         break;
      }
   }
   ReleaseSRWLockShared(&dev->res_lock);
   return found;
}

const uint8_t *
aurora_d3d12_resource_map_cpu(struct aurora_d3d12_device *dev,
                              struct aurora_d3d12_resource *res)
{
   if (!dev || !aurora_d3d12_resource_is_cpu_readable(res))
      return NULL;
   D3D12DDI_HDEVICE hDev = { dev };
   D3D12DDI_HHEAP hHeap = { res->heap };
   void *base = NULL;
   if (FAILED(map_heap(dev, res->heap, false, &base)) || !base)
      return NULL;
   if (res->heap_offset > res->heap->size ||
       res->vk_buffer_size > res->heap->size - res->heap_offset) {
      aurora_d3d12_UnmapHeap(hDev, hHeap);
      return NULL;
   }
   return (const uint8_t *)base + res->heap_offset;
}

void
aurora_d3d12_resource_unmap_cpu(struct aurora_d3d12_device *dev,
                                struct aurora_d3d12_resource *res)
{
   if (!dev || !res || !res->heap)
      return;
   D3D12DDI_HDEVICE hDev = { dev };
   D3D12DDI_HHEAP hHeap = { res->heap };
   aurora_d3d12_UnmapHeap(hDev, hHeap);
}

static HRESULT APIENTRY
aurora_d3d12_MakeResident(D3D12DDI_HDEVICE hDevice,
                          D3D12DDIARG_MAKERESIDENT_0001 *pArgs)
{
   struct aurora_d3d12_device *dev =
      (struct aurora_d3d12_device *)hDevice.pDrvPrivate;
   if (!dev || !pArgs)
      return E_INVALIDARG;

   pArgs->WaitMask = 0;
   if (pArgs->pPagingFenceValue && pArgs->NumAdapters > 0)
      pArgs->pPagingFenceValue[0] = 0;

   if (pArgs->NumObjects == 0 || !pArgs->pObjects)
      return S_OK;

   D3DKMT_HANDLE stack_allocs[64];
   D3DKMT_HANDLE *allocs = stack_allocs;
   if (pArgs->NumObjects > 64u) {
      allocs = (D3DKMT_HANDLE *)malloc(pArgs->NumObjects * sizeof(D3DKMT_HANDLE));
      if (!allocs)
         return E_OUTOFMEMORY;
   }

   UINT n = 0;
   for (UINT i = 0; i < pArgs->NumObjects; i++) {
      if (pArgs->pObjects[i].Type == D3D12DDI_HT_HEAP &&
          pArgs->pObjects[i].Handle) {
         struct aurora_d3d12_heap *h =
            (struct aurora_d3d12_heap *)pArgs->pObjects[i].Handle;
         if (h->km_alloc)
            allocs[n++] = h->km_alloc;
      }
   }

   HRESULT hr = S_OK;
   if (n > 0 && dev->rt_callbacks.pfnMakeResidentCb && pArgs->pRTPagingQueue &&
       pArgs->NumAdapters > 0) {
      D3DDDI_MAKERESIDENT mr;
      memset(&mr, 0, sizeof(mr));
      mr.NumAllocations = n;
      mr.AllocationList = allocs;
      mr.Flags = pArgs->Flags;
      hr = dev->rt_callbacks.pfnMakeResidentCb(
         dev->rt_device, pArgs->pRTPagingQueue[0], &mr);
      if (hr == E_PENDING) {
         if (pArgs->pPagingFenceValue)
            pArgs->pPagingFenceValue[0] = mr.PagingFenceValue;
         pArgs->WaitMask = 1;
      }
   }

   if (allocs != stack_allocs)
      free(allocs);
   return hr;
}

static HRESULT APIENTRY
aurora_d3d12_Evict(D3D12DDI_HDEVICE hDevice, CONST D3D12DDIARG_EVICT *pArgs)
{
   struct aurora_d3d12_device *dev =
      (struct aurora_d3d12_device *)hDevice.pDrvPrivate;
   if (!dev || !pArgs)
      return E_INVALIDARG;

   if (pArgs->NumObjects == 0 || !pArgs->pObjects || !dev->rt_callbacks.pfnEvictCb)
      return S_OK;

   D3DKMT_HANDLE stack_allocs[64];
   D3DKMT_HANDLE *allocs = stack_allocs;
   if (pArgs->NumObjects > 64u) {
      allocs = (D3DKMT_HANDLE *)malloc(pArgs->NumObjects * sizeof(D3DKMT_HANDLE));
      if (!allocs)
         return E_OUTOFMEMORY;
   }

   UINT n = 0;
   for (UINT i = 0; i < pArgs->NumObjects; i++) {
      if (pArgs->pObjects[i].Type == D3D12DDI_HT_HEAP &&
          pArgs->pObjects[i].Handle) {
         struct aurora_d3d12_heap *h =
            (struct aurora_d3d12_heap *)pArgs->pObjects[i].Handle;
         if (h->km_alloc)
            allocs[n++] = h->km_alloc;
      }
   }

   HRESULT hr = S_OK;
   if (n > 0) {
      D3DDDICB_EVICT ev;
      memset(&ev, 0, sizeof(ev));
      ev.NumAllocations = n;
      ev.AllocationList = allocs;
      ev.Flags = pArgs->Flags;
      hr = dev->rt_callbacks.pfnEvictCb(dev->rt_device, &ev);
   }

   if (allocs != stack_allocs)
      free(allocs);
   return hr;
}

static HRESULT APIENTRY
aurora_d3d12_OfferResources(D3D12DDI_HDEVICE hDevice,
                            CONST D3D12DDIARG_OFFERRESOURCES *pArgs)
{
   (void)hDevice; (void)pArgs;
   return S_OK;
}

static HRESULT APIENTRY
aurora_d3d12_ReclaimResources(D3D12DDI_HDEVICE hDevice,
                              D3D12DDIARG_RECLAIMRESOURCES_0001 *pArgs)
{
   (void)hDevice;
   if (pArgs && pArgs->pDiscarded) {
      for (UINT i = 0; i < pArgs->NumObjects; i++)
         pArgs->pDiscarded[i] = FALSE;
   }
   if (pArgs) {
      pArgs->WaitMask = 0;
      if (pArgs->pPagingFenceValue && pArgs->NumAdapters > 0)
         pArgs->pPagingFenceValue[0] = 0;
   }
   return S_OK;
}

static VOID APIENTRY
aurora_d3d12_GetDebugAllocationInfo(
   D3D12DDI_HDEVICE hDevice,
   D3D12DDI_HANDLE_AND_TYPE Object,
   UINT *pNumVirtualAddressInfos,
   D3D12DDI_DEBUG_VIRTUAL_ADDRESS_ALLOCATION_INFO_0012 *pVirtualAddressInfos,
   UINT *pNumKMTInfos,
   D3D12DDI_DEBUG_KMT_ALLOCATION_INFO_0014 *pKMTInfos)
{
   (void)hDevice; (void)Object; (void)pVirtualAddressInfos; (void)pKMTInfos;
   if (pNumVirtualAddressInfos) *pNumVirtualAddressInfos = 0;
   if (pNumKMTInfos) *pNumKMTInfos = 0;
}

#define FILL_MEM_COMMON(f)                                                     \
   do {                                                                        \
      (f)->pfnMapHeap = aurora_d3d12_MapHeap;                                  \
      (f)->pfnUnmapHeap = aurora_d3d12_UnmapHeap;                              \
      (f)->pfnDestroyHeapAndResource = aurora_d3d12_DestroyHeapAndResource;    \
      (f)->pfnMakeResident = aurora_d3d12_MakeResident;                        \
      (f)->pfnEvict = aurora_d3d12_Evict;                                      \
      (f)->pfnCheckResourceVirtualAddress =                                    \
         aurora_d3d12_CheckResourceVirtualAddress;                             \
      (f)->pfnCheckSubresourceInfo = aurora_d3d12_CheckSubresourceInfo;        \
      (f)->pfnCheckExistingResourceAllocationInfo =                            \
         aurora_d3d12_CheckExistingResourceAllocationInfo;                     \
      (f)->pfnOfferResources = aurora_d3d12_OfferResources;                    \
      (f)->pfnReclaimResources = aurora_d3d12_ReclaimResources;                \
      (f)->pfnCheckResourceAllocationHandle =                                  \
         aurora_d3d12_CheckResourceAllocationHandle;                           \
      (f)->pfnGetDebugAllocationInfo = aurora_d3d12_GetDebugAllocationInfo;    \
   } while (0)

void
aurora_d3d12_fill_memory_funcs_0025(D3D12DDI_DEVICE_FUNCS_CORE_0025 *f)
{
   FILL_MEM_COMMON(f);
   f->pfnCalcPrivateHeapAndResourceSizes =
      aurora_d3d12_CalcPrivateHeapAndResourceSizes_0003;
   f->pfnCreateHeapAndResource = aurora_d3d12_CreateHeapAndResource_0003;
   f->pfnCalcPrivateOpenedHeapAndResourceSizes =
      aurora_d3d12_CalcPrivateOpenedHeapAndResourceSizes_0003;
   f->pfnOpenHeapAndResource = aurora_d3d12_OpenHeapAndResource_0003;
   f->pfnCheckResourceAllocationInfo =
      aurora_d3d12_CheckResourceAllocationInfo_0022;
}

void
aurora_d3d12_fill_memory_funcs_0040(D3D12DDI_DEVICE_FUNCS_CORE_0040 *f)
{
   FILL_MEM_COMMON(f);
   f->pfnCalcPrivateHeapAndResourceSizes =
      aurora_d3d12_CalcPrivateHeapAndResourceSizes_0030;
   f->pfnCreateHeapAndResource = aurora_d3d12_CreateHeapAndResource_0030;
   f->pfnCalcPrivateOpenedHeapAndResourceSizes =
      aurora_d3d12_CalcPrivateOpenedHeapAndResourceSizes_0003;
   f->pfnOpenHeapAndResource = aurora_d3d12_OpenHeapAndResource_0003;
   f->pfnCheckResourceAllocationInfo =
      aurora_d3d12_CheckResourceAllocationInfo_0022;
}

void
aurora_d3d12_fill_memory_funcs_0054(D3D12DDI_DEVICE_FUNCS_CORE_0054 *f)
{
   FILL_MEM_COMMON(f);
   f->pfnCalcPrivateHeapAndResourceSizes =
      aurora_d3d12_CalcPrivateHeapAndResourceSizes_0030;
   f->pfnCreateHeapAndResource = aurora_d3d12_CreateHeapAndResource_0030;
   f->pfnCalcPrivateOpenedHeapAndResourceSizes =
      aurora_d3d12_CalcPrivateOpenedHeapAndResourceSizes_0043;
   f->pfnOpenHeapAndResource = aurora_d3d12_OpenHeapAndResource_0043;
   f->pfnCheckResourceAllocationInfo =
      aurora_d3d12_CheckResourceAllocationInfo_0022;
}

void
aurora_d3d12_fill_memory_funcs_0075(D3D12DDI_DEVICE_FUNCS_CORE_0075 *f)
{
   FILL_MEM_COMMON(f);
   f->pfnCalcPrivateHeapAndResourceSizes =
      aurora_d3d12_CalcPrivateHeapAndResourceSizes_0075;
   f->pfnCreateHeapAndResource = aurora_d3d12_CreateHeapAndResource_0075;
   f->pfnCalcPrivateOpenedHeapAndResourceSizes =
      aurora_d3d12_CalcPrivateOpenedHeapAndResourceSizes_0043;
   f->pfnOpenHeapAndResource = aurora_d3d12_OpenHeapAndResource_0043;
   f->pfnCheckResourceAllocationInfo =
      aurora_d3d12_CheckResourceAllocationInfo_0075;
}

void
aurora_d3d12_fill_memory_funcs_0088(D3D12DDI_DEVICE_FUNCS_CORE_0088 *f)
{
   FILL_MEM_COMMON(f);
   f->pfnCalcPrivateHeapAndResourceSizes =
      aurora_d3d12_CalcPrivateHeapAndResourceSizes_0088;
   f->pfnCreateHeapAndResource = aurora_d3d12_CreateHeapAndResource_0088;
   f->pfnCalcPrivateOpenedHeapAndResourceSizes =
      aurora_d3d12_CalcPrivateOpenedHeapAndResourceSizes_0043;
   f->pfnOpenHeapAndResource = aurora_d3d12_OpenHeapAndResource_0043;
   f->pfnCheckResourceAllocationInfo =
      aurora_d3d12_CheckResourceAllocationInfo_0088;
}
