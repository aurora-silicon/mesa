/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * D3D12 Descriptor Heaps and Views (CBV, SRV, UAV, Sampler, RTV, DSV, RT AS),
 * refcounted Vulkan view lifetimes, custom border colors, and exact format/swizzle
 * mappings (A8_UNORM, B8G8R8X8, depth/stencil planes, 3D RTV/UAV slices, cubes).
 */

#include "aurora_d3d12.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static volatile LONG64 g_gpu_heap_counter = 1;

/* =========================================================================
 * Refcounted Vulkan View Owner (prevents leaks on overwrite & UAF in-flight)
 * ========================================================================= */
static struct aurora_d3d12_view_ref *
create_view_ref(struct aurora_d3d12_device *dev,
                VkImageView img_view,
                VkBufferView buf_view,
                VkSampler sampler)
{
   if (!img_view && !buf_view && !sampler)
      return NULL;
   struct aurora_d3d12_view_ref *vr =
      (struct aurora_d3d12_view_ref *)calloc(1, sizeof(*vr));
   if (!vr)
      return NULL;
   vr->refcount = 1;
   vr->dev = dev;
   vr->vk_image_view = img_view;
   vr->vk_buffer_view = buf_view;
   vr->vk_sampler = sampler;
   return vr;
}

void
aurora_d3d12_view_ref_add(struct aurora_d3d12_view_ref *vr)
{
   if (vr)
      InterlockedIncrement(&vr->refcount);
}

void
aurora_d3d12_view_ref_release(struct aurora_d3d12_view_ref *vr)
{
   if (!vr)
      return;
   if (InterlockedDecrement(&vr->refcount) == 0) {
      struct aurora_d3d12_device *dev = vr->dev;
      if (dev && dev->hk_ready && dev->vkt && dev->vk_device) {
         if (vr->vk_image_view)
            dev->vkt->DestroyImageView(dev->vk_device, vr->vk_image_view, NULL);
         if (vr->vk_image_view_alt)
            dev->vkt->DestroyImageView(dev->vk_device, vr->vk_image_view_alt,
                                       NULL);
         if (vr->vk_buffer_view)
            dev->vkt->DestroyBufferView(dev->vk_device, vr->vk_buffer_view, NULL);
         if (vr->vk_sampler)
            dev->vkt->DestroySampler(dev->vk_device, vr->vk_sampler, NULL);
      }
      free(vr);
   }
}

static inline void
release_slot_views(struct aurora_d3d12_descriptor *slot)
{
   if (!slot)
      return;
   if (slot->view_ref) {
      aurora_d3d12_view_ref_release(slot->view_ref);
      slot->view_ref = NULL;
   }
   slot->vk_image_view = VK_NULL_HANDLE;
   slot->vk_buffer_view = VK_NULL_HANDLE;
   slot->vk_sampler = VK_NULL_HANDLE;
}

/* =========================================================================
 * Sampler Creation (with VK_EXT_custom_border_color & Min/Max reduction)
 * ========================================================================= */
static VkSamplerAddressMode
conv_address_mode(D3D12DDI_TEXTURE_ADDRESS_MODE m)
{
   switch (m) {
   case D3D12DDI_TEXTURE_ADDRESS_MODE_WRAP: return VK_SAMPLER_ADDRESS_MODE_REPEAT;
   case D3D12DDI_TEXTURE_ADDRESS_MODE_MIRROR: return VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT;
   case D3D12DDI_TEXTURE_ADDRESS_MODE_CLAMP: return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
   case D3D12DDI_TEXTURE_ADDRESS_MODE_BORDER: return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
   case D3D12DDI_TEXTURE_ADDRESS_MODE_MIRRORONCE: return VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE;
   default: return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
   }
}

static VkCompareOp
conv_compare_op(D3D12DDI_COMPARISON_FUNC f)
{
   switch (f) {
   case D3D12DDI_COMPARISON_FUNC_NEVER: return VK_COMPARE_OP_NEVER;
   case D3D12DDI_COMPARISON_FUNC_LESS: return VK_COMPARE_OP_LESS;
   case D3D12DDI_COMPARISON_FUNC_EQUAL: return VK_COMPARE_OP_EQUAL;
   case D3D12DDI_COMPARISON_FUNC_LESS_EQUAL: return VK_COMPARE_OP_LESS_OR_EQUAL;
   case D3D12DDI_COMPARISON_FUNC_GREATER: return VK_COMPARE_OP_GREATER;
   case D3D12DDI_COMPARISON_FUNC_NOT_EQUAL: return VK_COMPARE_OP_NOT_EQUAL;
   case D3D12DDI_COMPARISON_FUNC_GREATER_EQUAL: return VK_COMPARE_OP_GREATER_OR_EQUAL;
   case D3D12DDI_COMPARISON_FUNC_ALWAYS: return VK_COMPARE_OP_ALWAYS;
   default: return VK_COMPARE_OP_ALWAYS;
   }
}

VkSampler
aurora_d3d12_create_vk_sampler(struct aurora_d3d12_device *dev,
                               const D3D12DDI_SAMPLER_DESC *d)
{
   if (!dev || !dev->hk_ready || !d)
      return VK_NULL_HANDLE;

   bool is_aniso = D3D12DDI_DECODE_IS_ANISOTROPIC_FILTER(d->Filter) &&
                   dev->vk_caps.sampler_anisotropy;
   float max_aniso = d->MaxAnisotropy > 0 ? (float)d->MaxAnisotropy : 1.0f;
   if (dev->vk_caps.max_sampler_anisotropy > 0 &&
       max_aniso > (float)dev->vk_caps.max_sampler_anisotropy)
      max_aniso = (float)dev->vk_caps.max_sampler_anisotropy;

   float r = d->BorderColor[0];
   float g = d->BorderColor[1];
   float b = d->BorderColor[2];
   float a = d->BorderColor[3];

   VkBorderColor bc = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
   bool use_custom_bc = false;
   if (r == 0.0f && g == 0.0f && b == 0.0f && a == 0.0f) {
      bc = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
   } else if (r == 0.0f && g == 0.0f && b == 0.0f && a == 1.0f) {
      bc = VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK;
   } else if (r == 1.0f && g == 1.0f && b == 1.0f && a == 1.0f) {
      bc = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;
   } else if (dev->vk_caps.ext_custom_border_color) {
      bc = VK_BORDER_COLOR_FLOAT_CUSTOM_EXT;
      use_custom_bc = true;
   } else {
      bc = (r > 0.5f) ? VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE
                      : (a > 0.5f ? VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK
                                  : VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK);
   }

   VkSamplerCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
      .minFilter = (D3D12DDI_DECODE_MIN_FILTER(d->Filter) ==
                    D3D12DDI_FILTER_TYPE_LINEAR)
                      ? VK_FILTER_LINEAR : VK_FILTER_NEAREST,
      .magFilter = (D3D12DDI_DECODE_MAG_FILTER(d->Filter) ==
                    D3D12DDI_FILTER_TYPE_LINEAR)
                      ? VK_FILTER_LINEAR : VK_FILTER_NEAREST,
      .mipmapMode = (D3D12DDI_DECODE_MIP_FILTER(d->Filter) ==
                     D3D12DDI_FILTER_TYPE_LINEAR)
                       ? VK_SAMPLER_MIPMAP_MODE_LINEAR
                       : VK_SAMPLER_MIPMAP_MODE_NEAREST,
      .addressModeU = conv_address_mode(d->AddressU),
      .addressModeV = conv_address_mode(d->AddressV),
      .addressModeW = conv_address_mode(d->AddressW),
      .mipLodBias = d->MipLODBias,
      .anisotropyEnable = is_aniso ? VK_TRUE : VK_FALSE,
      .maxAnisotropy = max_aniso,
      .compareEnable = D3D12DDI_DECODE_IS_COMPARISON_FILTER(d->Filter) ?
         VK_TRUE : VK_FALSE,
      .compareOp = conv_compare_op(d->ComparisonFunc),
      .minLod = d->MinLOD,
      .maxLod = d->MaxLOD,
      .borderColor = bc,
   };

   VkSamplerCustomBorderColorCreateInfoEXT custom_bc = {
      .sType = VK_STRUCTURE_TYPE_SAMPLER_CUSTOM_BORDER_COLOR_CREATE_INFO_EXT,
      .format = VK_FORMAT_UNDEFINED,
   };
   if (use_custom_bc) {
      custom_bc.customBorderColor.float32[0] = r;
      custom_bc.customBorderColor.float32[1] = g;
      custom_bc.customBorderColor.float32[2] = b;
      custom_bc.customBorderColor.float32[3] = a;
      custom_bc.pNext = ci.pNext;
      ci.pNext = &custom_bc;
   }

   VkSamplerReductionModeCreateInfo red_ci = {
      .sType = VK_STRUCTURE_TYPE_SAMPLER_REDUCTION_MODE_CREATE_INFO,
      .reductionMode = VK_SAMPLER_REDUCTION_MODE_WEIGHTED_AVERAGE,
   };
   UINT red_type = D3D12DDI_DECODE_FILTER_REDUCTION(d->Filter);
   if (red_type == D3D12DDI_FILTER_REDUCTION_TYPE_MINIMUM) {
      red_ci.reductionMode = VK_SAMPLER_REDUCTION_MODE_MIN;
      red_ci.pNext = ci.pNext;
      ci.pNext = &red_ci;
   } else if (red_type == D3D12DDI_FILTER_REDUCTION_TYPE_MAXIMUM) {
      red_ci.reductionMode = VK_SAMPLER_REDUCTION_MODE_MAX;
      red_ci.pNext = ci.pNext;
      ci.pNext = &red_ci;
   }

   VkSampler sampler = VK_NULL_HANDLE;
   dev->vkt->CreateSampler(dev->vk_device, &ci, NULL, &sampler);
   return sampler;
}

/* =========================================================================
 * Image View Creation & Logical Swizzle Composition
 * ========================================================================= */
static bool
vk_format_is_ds(VkFormat f)
{
   return f == VK_FORMAT_D16_UNORM ||
          f == VK_FORMAT_D32_SFLOAT ||
          f == VK_FORMAT_D24_UNORM_S8_UINT ||
          f == VK_FORMAT_D32_SFLOAT_S8_UINT ||
          f == VK_FORMAT_X8_D24_UNORM_PACK32 ||
          f == VK_FORMAT_S8_UINT;
}

static bool
vk_format_has_stencil(VkFormat f)
{
   return f == VK_FORMAT_D24_UNORM_S8_UINT ||
          f == VK_FORMAT_D32_SFLOAT_S8_UINT ||
          f == VK_FORMAT_S8_UINT;
}

static VkComponentSwizzle
compose_one_swizzle(const VkComponentSwizzle base[4], UINT mapping, UINT shift)
{
   UINT c = (mapping >> shift) & 0x7u;
   switch (c) {
   case 0: return base[0];
   case 1: return base[1];
   case 2: return base[2];
   case 3: return base[3];
   case 4: return VK_COMPONENT_SWIZZLE_ZERO;
   case 5: return VK_COMPONENT_SWIZZLE_ONE;
   default: return VK_COMPONENT_SWIZZLE_IDENTITY;
   }
}

static VkComponentMapping
build_srv_swizzle(DXGI_FORMAT fmt, bool is_stencil_srv, bool is_depth_srv,
                  UINT comp_mapping)
{
   /* Logical D3D12 channels {R, G, B, A} in terms of underlying Vulkan format
    * channels before applying Shader4ComponentMapping. */
   VkComponentSwizzle base[4] = {
      VK_COMPONENT_SWIZZLE_R,
      VK_COMPONENT_SWIZZLE_G,
      VK_COMPONENT_SWIZZLE_B,
      VK_COMPONENT_SWIZZLE_A,
   };

   if (fmt == DXGI_FORMAT_A8_UNORM) {
      /* Backed by VK_FORMAT_R8_UNORM: D3D12 A8 places alpha in A, 0 in RGB. */
      base[0] = VK_COMPONENT_SWIZZLE_ZERO;
      base[1] = VK_COMPONENT_SWIZZLE_ZERO;
      base[2] = VK_COMPONENT_SWIZZLE_ZERO;
      base[3] = VK_COMPONENT_SWIZZLE_R;
   } else if (fmt == DXGI_FORMAT_B8G8R8X8_UNORM ||
              fmt == DXGI_FORMAT_B8G8R8X8_UNORM_SRGB) {
      base[3] = VK_COMPONENT_SWIZZLE_ONE;
   } else if (is_stencil_srv) {
      /* Vulkan stencil aspect reads into R; D3D12 X24_G8 / X32_G8 reads into G. */
      base[0] = VK_COMPONENT_SWIZZLE_ZERO;
      base[1] = VK_COMPONENT_SWIZZLE_R;
      base[2] = VK_COMPONENT_SWIZZLE_ZERO;
      base[3] = VK_COMPONENT_SWIZZLE_ONE;
   } else if (is_depth_srv) {
      base[0] = VK_COMPONENT_SWIZZLE_R;
      base[1] = VK_COMPONENT_SWIZZLE_ZERO;
      base[2] = VK_COMPONENT_SWIZZLE_ZERO;
      base[3] = VK_COMPONENT_SWIZZLE_ONE;
   }

   VkComponentMapping cm = {
      .r = compose_one_swizzle(base, comp_mapping, 0),
      .g = compose_one_swizzle(base, comp_mapping, 3),
      .b = compose_one_swizzle(base, comp_mapping, 6),
      .a = compose_one_swizzle(base, comp_mapping, 9),
   };
   return cm;
}

static VkImageView
create_image_view_ex(struct aurora_d3d12_device *dev,
                     struct aurora_d3d12_resource *res,
                     DXGI_FORMAT fmt,
                     VkImageViewType vtype,
                     uint32_t base_mip, uint32_t mip_count,
                     uint32_t base_layer, uint32_t layer_count,
                     uint32_t plane_slice,
                     UINT comp_mapping,
                     bool is_srv,
                     bool is_dsv,
                     float min_lod)
{
   if (!dev || !dev->hk_ready || !res || !res->vk_image)
      return VK_NULL_HANDLE;

   bool img_is_ds = vk_format_is_ds(res->vk_format);
   bool is_stencil_srv = is_srv &&
      (aurora_d3d12_format_is_stencil_srv(fmt) ||
       (img_is_ds && vk_format_has_stencil(res->vk_format) && plane_slice == 1));
   bool is_depth_srv = is_srv && img_is_ds && !is_stencil_srv;

   VkFormat vk_fmt;
   if (img_is_ds) {
      /* Depth/stencil VkImages must always be viewed with their DS VkFormat. */
      vk_fmt = res->vk_format;
   } else {
      vk_fmt = aurora_d3d12_dxgi_to_vk_format(fmt);
      if (vk_fmt == VK_FORMAT_UNDEFINED)
         vk_fmt = res->vk_format;
   }

   VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
   if (is_dsv) {
      aspect = VK_IMAGE_ASPECT_DEPTH_BIT;
      if (vk_format_has_stencil(vk_fmt))
         aspect |= VK_IMAGE_ASPECT_STENCIL_BIT;
   } else if (img_is_ds) {
      if (is_stencil_srv && vk_format_has_stencil(vk_fmt))
         aspect = VK_IMAGE_ASPECT_STENCIL_BIT;
      else
         aspect = VK_IMAGE_ASPECT_DEPTH_BIT;
   }

   VkComponentMapping cm = {
      .r = VK_COMPONENT_SWIZZLE_IDENTITY,
      .g = VK_COMPONENT_SWIZZLE_IDENTITY,
      .b = VK_COMPONENT_SWIZZLE_IDENTITY,
      .a = VK_COMPONENT_SWIZZLE_IDENTITY,
   };
   if (is_srv)
      cm = build_srv_swizzle(fmt, is_stencil_srv, is_depth_srv, comp_mapping);

   uint32_t eff_mips = (mip_count == UINT32_MAX || mip_count == 0)
                          ? VK_REMAINING_MIP_LEVELS : mip_count;
   uint32_t eff_layers = (layer_count == UINT32_MAX || layer_count == 0)
                            ? VK_REMAINING_ARRAY_LAYERS : layer_count;

   /* D3D12 ResourceMinLODClamp is absolute (relative to mip 0 of the resource)
    * and quantized to 8-bit fractional precision (1/256, round-to-nearest;
    * test_view_min_lod Tests 24-34). If it excludes every mip in the view
    * range, return NULL so the descriptor acts as a null descriptor (reads 0).
    * Otherwise, when it exceeds base_mip, chain VkImageViewMinLodCreateInfoEXT. */
   float min_lod_q = min_lod;
   if (min_lod > 0.0f && min_lod < 65536.0f)
      min_lod_q = floorf(min_lod * 256.0f + 0.5f) / 256.0f;
   VkImageViewMinLodCreateInfoEXT min_lod_ci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_MIN_LOD_CREATE_INFO_EXT,
      .minLod = min_lod_q,
   };
   const void *pnext = NULL;
   if (is_srv && min_lod_q > 0.0f) {
      uint32_t max_mips = res->desc.MipLevels ? res->desc.MipLevels : 1u;
      uint32_t avail_mips = (base_mip < max_mips) ? (max_mips - base_mip) : 1u;
      uint32_t view_mips =
         (eff_mips == VK_REMAINING_MIP_LEVELS || eff_mips > avail_mips)
            ? avail_mips : eff_mips;
      float last_mip = (float)(base_mip + view_mips - 1u);
      if (min_lod_q > last_mip)
         return VK_NULL_HANDLE;
      if (min_lod_q > (float)base_mip && dev->vk_caps.ext_image_view_min_lod)
         pnext = &min_lod_ci;
   }

   VkImageViewCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .pNext = pnext,
      .image = res->vk_image,
      .viewType = vtype,
      .format = vk_fmt,
      .components = cm,
      .subresourceRange = {
         .aspectMask = aspect,
         .baseMipLevel = base_mip,
         .levelCount = eff_mips,
         .baseArrayLayer = base_layer,
         .layerCount = eff_layers,
      },
   };

   VkImageView view = VK_NULL_HANDLE;
   VkResult vr = dev->vkt->CreateImageView(dev->vk_device, &ci, NULL, &view);
   if (vr != VK_SUCCESS) {
      aurora_d3d12_log("CreateImageView failed vr=%d fmt=%u vk_fmt=%d res_vk_fmt=%d vt=%d aspect=0x%x mip=%u/%u layer=%u/%u",
                       (int)vr, (unsigned)fmt, (int)vk_fmt, (int)res->vk_format,
                       (int)vtype, (unsigned)aspect, base_mip, eff_mips,
                       base_layer, eff_layers);
   }
   return view;
}

static VkImageView
create_image_view(struct aurora_d3d12_device *dev,
                  struct aurora_d3d12_resource *res,
                  DXGI_FORMAT fmt,
                  VkImageViewType vtype,
                  uint32_t base_mip, uint32_t mip_count,
                  uint32_t base_layer, uint32_t layer_count,
                  uint32_t plane_slice,
                  UINT comp_mapping,
                  bool is_srv,
                  bool is_dsv)
{
   return create_image_view_ex(dev, res, fmt, vtype, base_mip, mip_count,
                               base_layer, layer_count, plane_slice,
                               comp_mapping, is_srv, is_dsv, 0.0f);
}

/* A Texture3D UAV over [first_w, first_w + wsize) of one mip: a plain 3D
 * view would address every slice from 0 (test_uav_3d_sliced_view), so carry
 * the range in VkImageViewSlicedCreateInfoEXT when the view is partial. Such a
 * view may only be written as a storage image, which is all a UAV is. */
static VkImageView
create_3d_uav_view(struct aurora_d3d12_device *dev,
                   struct aurora_d3d12_resource *res, DXGI_FORMAT fmt,
                   uint32_t mip, uint32_t first_w, uint32_t wsize)
{
   uint32_t depth = res->desc.DepthOrArraySize ? res->desc.DepthOrArraySize : 1u;
   depth = mip < 32u ? MAX2(depth >> mip, 1u) : 1u;
   const bool partial = first_w != 0 || wsize < depth;
   if (!partial || !dev->vk_caps.ext_sliced_view_of_3d || !dev->hk_ready ||
       !res->vk_image || first_w >= depth ||
       vk_format_is_ds(res->vk_format)) {
      return create_image_view(dev, res, fmt, VK_IMAGE_VIEW_TYPE_3D, mip, 1,
                               0, 1, 0,
                               D3D12DDI_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                               false, false);
   }

   VkFormat vk_fmt = aurora_d3d12_dxgi_to_vk_format(fmt);
   if (vk_fmt == VK_FORMAT_UNDEFINED)
      vk_fmt = res->vk_format;
   VkImageViewSlicedCreateInfoEXT sliced = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_SLICED_CREATE_INFO_EXT,
      .sliceOffset = first_w,
      .sliceCount = MIN2(wsize, depth - first_w),
   };
   VkImageViewCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .pNext = &sliced,
      .image = res->vk_image,
      .viewType = VK_IMAGE_VIEW_TYPE_3D,
      .format = vk_fmt,
      .subresourceRange = {
         .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
         .baseMipLevel = mip,
         .levelCount = 1,
         .baseArrayLayer = 0,
         .layerCount = 1,
      },
   };
   VkImageView view = VK_NULL_HANDLE;
   VkResult vr = dev->vkt->CreateImageView(dev->vk_device, &ci, NULL, &view);
   if (vr != VK_SUCCESS) {
      aurora_d3d12_log("CreateImageView (sliced 3D UAV) failed vr=%d fmt=%u "
                       "mip=%u slices=%u+%u", (int)vr, (unsigned)fmt, mip,
                       first_w, sliced.sliceCount);
      return create_image_view(dev, res, fmt, VK_IMAGE_VIEW_TYPE_3D, mip, 1,
                               0, 1, 0,
                               D3D12DDI_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                               false, false);
   }
   return view;
}

/* Remember how to make the alternate-dimension twin of a 1D/2D view:
 * - plain 1D/2D (arr==1) -> lazy 1D_ARRAY/2D_ARRAY twin for ARRAY bindings
 * - array 1D_ARRAY/2D_ARRAY (arr>1) -> lazy 1-layer 1D/2D twin for PLAIN bindings */
static void
view_ref_set_alt(struct aurora_d3d12_view_ref *vr, VkImageViewType primary_type,
                 struct aurora_d3d12_resource *res, DXGI_FORMAT fmt,
                 uint32_t base_mip, uint32_t mip_count, uint32_t base_layer,
                 uint32_t plane, UINT mapping, bool is_srv, float min_lod)
{
   if (!vr || !vr->vk_image_view)
      return;
   if (primary_type == VK_IMAGE_VIEW_TYPE_2D) {
      vr->alt_type = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
      vr->alt_target_dim = AURORA_BINDING_IMAGE_ARRAY;
   } else if (primary_type == VK_IMAGE_VIEW_TYPE_1D) {
      vr->alt_type = VK_IMAGE_VIEW_TYPE_1D_ARRAY;
      vr->alt_target_dim = AURORA_BINDING_IMAGE_ARRAY;
   } else if (primary_type == VK_IMAGE_VIEW_TYPE_2D_ARRAY) {
      vr->alt_type = VK_IMAGE_VIEW_TYPE_2D;
      vr->alt_target_dim = AURORA_BINDING_IMAGE_PLAIN;
   } else if (primary_type == VK_IMAGE_VIEW_TYPE_1D_ARRAY) {
      vr->alt_type = VK_IMAGE_VIEW_TYPE_1D;
      vr->alt_target_dim = AURORA_BINDING_IMAGE_PLAIN;
   } else {
      return;
   }
   vr->alt_res = res;
   vr->alt_format = fmt;
   vr->alt_base_mip = base_mip;
   vr->alt_mip_count = mip_count;
   vr->alt_base_layer = base_layer;
   vr->alt_plane = plane;
   vr->alt_mapping = mapping;
   vr->alt_min_lod = min_lod;
   vr->alt_is_srv = is_srv;
}

/* The view a binding declared as binding_image_dim needs: the primary view,
 * or its alternate-dimension twin (array twin for 1-slice views, or 1-layer
 * plain twin for multi-slice array views). */
VkImageView
aurora_d3d12_view_ref_image_view(struct aurora_d3d12_view_ref *vr,
                                 VkImageView plain,
                                 uint32_t binding_image_dim)
{
   if (!vr || !vr->alt_type || vr->vk_image_view != plain ||
       binding_image_dim != vr->alt_target_dim)
      return plain;

   VkImageView alt = vr->vk_image_view_alt;
   if (alt)
      return alt;

   alt = create_image_view_ex(vr->dev, vr->alt_res, vr->alt_format, vr->alt_type,
                              vr->alt_base_mip, vr->alt_mip_count,
                              vr->alt_base_layer, 1, vr->alt_plane,
                              vr->alt_mapping, vr->alt_is_srv, false,
                              vr->alt_min_lod);
   if (!alt)
      return plain;

   PVOID prev = InterlockedCompareExchangePointer(
      (PVOID volatile *)&vr->vk_image_view_alt, (PVOID)alt, NULL);
   if (prev) {
      vr->dev->vkt->DestroyImageView(vr->dev->vk_device, alt, NULL);
      return (VkImageView)prev;
   }
   return alt;
}

static uint32_t
resolve_array_size(const struct aurora_d3d12_resource *res,
                   uint32_t first_slice, uint32_t requested)
{
   uint32_t total = res->desc.DepthOrArraySize ? res->desc.DepthOrArraySize : 1u;
   if (requested == UINT32_MAX)
      return (total > first_slice) ? (total - first_slice) : 1u;
   if (requested == 0)
      return 1u;
   return requested;
}

static uint32_t
resolve_3d_wsize(const struct aurora_d3d12_resource *res,
                 uint32_t mip, uint32_t first_w, uint32_t requested)
{
   uint32_t d = res->desc.DepthOrArraySize ? res->desc.DepthOrArraySize : 1u;
   if (mip < 32u) {
      d >>= mip;
      if (d == 0) d = 1u;
   } else {
      d = 1u;
   }
   if (requested == UINT32_MAX || requested == 0)
      return (d > first_w) ? (d - first_w) : 1u;
   return requested;
}

struct aurora_d3d12_descriptor *
aurora_d3d12_resolve_gpu_desc(struct aurora_d3d12_desc_heap *heap,
                              uint64_t gpu_handle)
{
   if (!heap || !heap->slots || gpu_handle < heap->gpu_base)
      return NULL;
   uint64_t diff = gpu_handle - heap->gpu_base;
   uint64_t idx = diff / AURORA_D3D12_DESCRIPTOR_SIZE;
   if (idx >= heap->num_descriptors)
      return NULL;
   return &heap->slots[idx];
}

/* =========================================================================
 * D3D12 DDI Descriptor Heap & View Entrypoints
 * ========================================================================= */
static SIZE_T APIENTRY
aurora_d3d12_CalcPrivateDescriptorHeapSize(
   D3D12DDI_HDEVICE hDevice,
   CONST D3D12DDIARG_CREATE_DESCRIPTOR_HEAP_0001 *pDesc)
{
   (void)hDevice;
   (void)pDesc;
   return sizeof(struct aurora_d3d12_desc_heap);
}

static HRESULT APIENTRY
aurora_d3d12_CreateDescriptorHeap(
   D3D12DDI_HDEVICE hDevice,
   CONST D3D12DDIARG_CREATE_DESCRIPTOR_HEAP_0001 *pDesc,
   D3D12DDI_HDESCRIPTORHEAP hHeap)
{
   struct aurora_d3d12_device *dev =
      (struct aurora_d3d12_device *)hDevice.pDrvPrivate;
   struct aurora_d3d12_desc_heap *heap =
      (struct aurora_d3d12_desc_heap *)hHeap.pDrvPrivate;
   if (!dev || !pDesc || !heap)
      return E_INVALIDARG;

   memset(heap, 0, sizeof(*heap));
   heap->dev = dev;
   heap->type = pDesc->Type;
   heap->flags = pDesc->Flags;
   heap->num_descriptors = pDesc->NumDescriptors ? pDesc->NumDescriptors : 1u;

   heap->slots = (struct aurora_d3d12_descriptor *)calloc(
      heap->num_descriptors, sizeof(struct aurora_d3d12_descriptor));
   if (!heap->slots)
      return E_OUTOFMEMORY;

   LONG64 id = InterlockedIncrement64(&g_gpu_heap_counter);
   heap->gpu_base = AURORA_D3D12_GPU_DESC_BASE | ((uint64_t)id << 32);
   return S_OK;
}

static VOID APIENTRY
aurora_d3d12_DestroyDescriptorHeap(D3D12DDI_HDEVICE hDevice,
                                   D3D12DDI_HDESCRIPTORHEAP hHeap)
{
   (void)hDevice;
   struct aurora_d3d12_desc_heap *heap =
      (struct aurora_d3d12_desc_heap *)hHeap.pDrvPrivate;
   if (!heap)
      return;
   if (heap->slots) {
      for (uint32_t i = 0; i < heap->num_descriptors; i++)
         release_slot_views(&heap->slots[i]);
      free(heap->slots);
      heap->slots = NULL;
   }
}

static UINT APIENTRY
aurora_d3d12_GetDescriptorSizeInBytes(D3D12DDI_HDEVICE hDevice,
                                      D3D12DDI_DESCRIPTOR_HEAP_TYPE type)
{
   (void)hDevice;
   (void)type;
   return AURORA_D3D12_DESCRIPTOR_SIZE;
}

static D3D12DDI_CPU_DESCRIPTOR_HANDLE APIENTRY
aurora_d3d12_GetCPUDescriptorHandleForHeapStart(
   D3D12DDI_HDEVICE hDevice, D3D12DDI_HDESCRIPTORHEAP hHeap)
{
   (void)hDevice;
   struct aurora_d3d12_desc_heap *heap =
      (struct aurora_d3d12_desc_heap *)hHeap.pDrvPrivate;
   D3D12DDI_CPU_DESCRIPTOR_HANDLE h = {
      (SIZE_T)(uintptr_t)(heap ? heap->slots : NULL)
   };
   return h;
}

static D3D12DDI_GPU_DESCRIPTOR_HANDLE APIENTRY
aurora_d3d12_GetGPUDescriptorHandleForHeapStart(
   D3D12DDI_HDEVICE hDevice, D3D12DDI_HDESCRIPTORHEAP hHeap)
{
   (void)hDevice;
   struct aurora_d3d12_desc_heap *heap =
      (struct aurora_d3d12_desc_heap *)hHeap.pDrvPrivate;
   D3D12DDI_GPU_DESCRIPTOR_HANDLE h = { heap ? heap->gpu_base : 0 };
   return h;
}

static inline struct aurora_d3d12_descriptor *
cpu_handle_to_slot(D3D12DDI_CPU_DESCRIPTOR_HANDLE h)
{
   return (struct aurora_d3d12_descriptor *)(uintptr_t)h.ptr;
}

static VOID APIENTRY
aurora_d3d12_CreateConstantBufferView(
   D3D12DDI_HDEVICE hDevice,
   CONST D3D12DDI_CONSTANT_BUFFER_VIEW_DESC *pDesc,
   D3D12DDI_CPU_DESCRIPTOR_HANDLE DestDescriptor)
{
   struct aurora_d3d12_device *dev =
      (struct aurora_d3d12_device *)hDevice.pDrvPrivate;
   struct aurora_d3d12_descriptor *slot = cpu_handle_to_slot(DestDescriptor);
   if (!slot)
      return;

   struct aurora_d3d12_view_ref *old_vr = slot->view_ref;
   memset(slot, 0, sizeof(*slot));
   slot->kind = AURORA_DESC_CBV;
   if (pDesc) {
      slot->gpu_va = pDesc->BufferLocation;
      slot->byte_size = pDesc->SizeInBytes;
      if (pDesc->BufferLocation) {
         slot->res = aurora_d3d12_find_resource_by_va(dev, pDesc->BufferLocation,
                                                      &slot->byte_offset);
      }
   }
   aurora_d3d12_view_ref_release(old_vr);
}

static VOID APIENTRY
aurora_d3d12_CreateShaderResourceView(
   D3D12DDI_HDEVICE hDevice,
   CONST D3D12DDIARG_CREATE_SHADER_RESOURCE_VIEW_0002 *pDesc,
   D3D12DDI_CPU_DESCRIPTOR_HANDLE DestDescriptor)
{
   struct aurora_d3d12_device *dev =
      (struct aurora_d3d12_device *)hDevice.pDrvPrivate;
   struct aurora_d3d12_descriptor *slot = cpu_handle_to_slot(DestDescriptor);
   if (!slot || !pDesc)
      return;

   struct aurora_d3d12_view_ref *old_vr = slot->view_ref;
   memset(slot, 0, sizeof(*slot));

   struct aurora_d3d12_resource *res =
      (struct aurora_d3d12_resource *)pDesc->hDrvResource.pDrvPrivate;
   slot->kind = AURORA_DESC_SRV;
   slot->format = (uint32_t)pDesc->Format;
   slot->res = res;
   slot->dimension = (uint32_t)pDesc->ResourceDimension;
   slot->comp_mapping = pDesc->Shader4ComponentMapping;

   /* Raytracing acceleration structure SRVs have hDrvResource == NULL and store
    * the GPU VA directly in pDesc->RaytracingAccelerationStructure.Location. */
   if (pDesc->ResourceDimension ==
       D3D12DDI_RD_RAYTRACING_ACCELERATION_STRUCTURE_0042) {
      slot->gpu_va = pDesc->RaytracingAccelerationStructure.Location;
      aurora_d3d12_view_ref_release(old_vr);
      return;
   }

   if (!res) {
      aurora_d3d12_view_ref_release(old_vr);
      return;
   }

   DXGI_FORMAT fmt = pDesc->Format != DXGI_FORMAT_UNKNOWN
                        ? pDesc->Format : res->desc.Format;
   slot->format = (uint32_t)fmt;

   if (pDesc->ResourceDimension == D3D12DDI_RD_BUFFER) {
      uint32_t elem_size = pDesc->Buffer.StructureByteStride;
      if (elem_size == 0)
         elem_size = (pDesc->Buffer.Flags & D3D12DDI_BUFFER_SRV_FLAG_RAW)
                        ? 4u
                        : aurora_d3d12_format_bpp(fmt);
      if (elem_size == 0)
         elem_size = 4u;
      slot->stride = elem_size;
      slot->byte_offset = pDesc->Buffer.FirstElement * (uint64_t)elem_size;
      slot->byte_size = (uint64_t)pDesc->Buffer.NumElements * (uint64_t)elem_size;
      slot->gpu_va = res->gpu_va + slot->byte_offset;
      slot->is_raw = (pDesc->Buffer.Flags & D3D12DDI_BUFFER_SRV_FLAG_RAW) != 0;

      if (!slot->is_raw && pDesc->Buffer.StructureByteStride == 0 &&
          fmt != DXGI_FORMAT_UNKNOWN && res->vk_buffer &&
          dev && dev->hk_ready) {
         VkFormat vkf = aurora_d3d12_dxgi_to_vk_format(fmt);
         if (vkf != VK_FORMAT_UNDEFINED) {
            uint64_t range = slot->byte_size ? slot->byte_size : VK_WHOLE_SIZE;
            if (range != VK_WHOLE_SIZE && res->vk_buffer_size > slot->byte_offset &&
                slot->byte_offset + range > res->vk_buffer_size) {
               range = res->vk_buffer_size - slot->byte_offset;
            }
            VkBufferViewCreateInfo bvci = {
               .sType = VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO,
               .buffer = res->vk_buffer,
               .format = vkf,
               .offset = slot->byte_offset,
               .range = range,
            };
            VkBufferView bv = VK_NULL_HANDLE;
            if (dev->vkt->CreateBufferView(dev->vk_device, &bvci, NULL, &bv) ==
                VK_SUCCESS) {
               slot->vk_buffer_view = bv;
               slot->view_ref = create_view_ref(dev, VK_NULL_HANDLE, bv,
                                                VK_NULL_HANDLE);
            }
         }
      }
   } else if (pDesc->ResourceDimension == D3D12DDI_RD_TEXTURE2D) {
      uint32_t arr = resolve_array_size(res, pDesc->Tex2D.FirstArraySlice,
                                        pDesc->Tex2D.ArraySize);
      VkImageViewType vt = (arr > 1) ? VK_IMAGE_VIEW_TYPE_2D_ARRAY
                                     : VK_IMAGE_VIEW_TYPE_2D;
      slot->mip_slice = pDesc->Tex2D.MostDetailedMip;
      slot->first_array_slice = pDesc->Tex2D.FirstArraySlice;
      slot->array_size = arr;
      slot->plane_slice = pDesc->Tex2D.PlaneSlice;
      VkImageView iv = create_image_view_ex(
         dev, res, fmt, vt,
         pDesc->Tex2D.MostDetailedMip, pDesc->Tex2D.MipLevels,
         pDesc->Tex2D.FirstArraySlice, arr,
         pDesc->Tex2D.PlaneSlice,
         pDesc->Shader4ComponentMapping, true, false,
         pDesc->Tex2D.ResourceMinLODClamp);
      slot->vk_image_view = iv;
      slot->view_ref = create_view_ref(dev, iv, VK_NULL_HANDLE, VK_NULL_HANDLE);
      view_ref_set_alt(slot->view_ref, vt, res, fmt,
                       pDesc->Tex2D.MostDetailedMip, pDesc->Tex2D.MipLevels,
                       pDesc->Tex2D.FirstArraySlice, pDesc->Tex2D.PlaneSlice,
                       pDesc->Shader4ComponentMapping, true,
                       pDesc->Tex2D.ResourceMinLODClamp);
   } else if (pDesc->ResourceDimension == D3D12DDI_RD_TEXTURE1D) {
      uint32_t arr = resolve_array_size(res, pDesc->Tex1D.FirstArraySlice,
                                        pDesc->Tex1D.ArraySize);
      VkImageViewType vt = (arr > 1) ? VK_IMAGE_VIEW_TYPE_1D_ARRAY
                                     : VK_IMAGE_VIEW_TYPE_1D;
      slot->mip_slice = pDesc->Tex1D.MostDetailedMip;
      slot->first_array_slice = pDesc->Tex1D.FirstArraySlice;
      slot->array_size = arr;
      VkImageView iv = create_image_view_ex(
         dev, res, fmt, vt,
         pDesc->Tex1D.MostDetailedMip, pDesc->Tex1D.MipLevels,
         pDesc->Tex1D.FirstArraySlice, arr, 0,
         pDesc->Shader4ComponentMapping, true, false,
         pDesc->Tex1D.ResourceMinLODClamp);
      slot->vk_image_view = iv;
      slot->view_ref = create_view_ref(dev, iv, VK_NULL_HANDLE, VK_NULL_HANDLE);
      view_ref_set_alt(slot->view_ref, vt, res, fmt,
                       pDesc->Tex1D.MostDetailedMip, pDesc->Tex1D.MipLevels,
                       pDesc->Tex1D.FirstArraySlice, 0,
                       pDesc->Shader4ComponentMapping, true,
                       pDesc->Tex1D.ResourceMinLODClamp);
   } else if (pDesc->ResourceDimension == D3D12DDI_RD_TEXTURE3D) {
      slot->mip_slice = pDesc->Tex3D.MostDetailedMip;
      slot->first_array_slice = 0;
      slot->array_size = 1;
      VkImageView iv = create_image_view_ex(
         dev, res, fmt, VK_IMAGE_VIEW_TYPE_3D,
         pDesc->Tex3D.MostDetailedMip, pDesc->Tex3D.MipLevels,
         0, 1, 0,
         pDesc->Shader4ComponentMapping, true, false,
         pDesc->Tex3D.ResourceMinLODClamp);
      slot->vk_image_view = iv;
      slot->view_ref = create_view_ref(dev, iv, VK_NULL_HANDLE, VK_NULL_HANDLE);
   } else if (pDesc->ResourceDimension == D3D12DDI_RD_TEXTURECUBE) {
      uint32_t first_face = pDesc->TexCube.First2DArrayFace;
      uint32_t total_layers = res->desc.DepthOrArraySize;
      uint32_t max_cubes = (total_layers > first_face)
                              ? ((total_layers - first_face) / 6u) : 1u;
      if (max_cubes == 0)
         max_cubes = 1u;
      uint32_t num_cubes = (pDesc->TexCube.NumCubes == 0 ||
                            pDesc->TexCube.NumCubes == UINT32_MAX)
                              ? max_cubes
                              : pDesc->TexCube.NumCubes;
      if (num_cubes == 0)
         num_cubes = 1u;
      uint32_t layer_count = num_cubes * 6u;
      VkImageViewType vt = (num_cubes > 1 || first_face > 0)
                              ? VK_IMAGE_VIEW_TYPE_CUBE_ARRAY
                              : VK_IMAGE_VIEW_TYPE_CUBE;
      slot->mip_slice = pDesc->TexCube.MostDetailedMip;
      slot->first_array_slice = first_face;
      slot->array_size = layer_count;
      VkImageView iv = create_image_view_ex(
         dev, res, fmt, vt,
         pDesc->TexCube.MostDetailedMip, pDesc->TexCube.MipLevels,
         first_face, layer_count, 0,
         pDesc->Shader4ComponentMapping, true, false,
         pDesc->TexCube.ResourceMinLODClamp);
      slot->vk_image_view = iv;
      slot->view_ref = create_view_ref(dev, iv, VK_NULL_HANDLE, VK_NULL_HANDLE);
   }

   aurora_d3d12_view_ref_release(old_vr);
}

static VOID APIENTRY
aurora_d3d12_CreateUnorderedAccessView(
   D3D12DDI_HDEVICE hDevice,
   CONST D3D12DDIARG_CREATE_UNORDERED_ACCESS_VIEW_0002 *pDesc,
   D3D12DDI_CPU_DESCRIPTOR_HANDLE DestDescriptor)
{
   struct aurora_d3d12_device *dev =
      (struct aurora_d3d12_device *)hDevice.pDrvPrivate;
   struct aurora_d3d12_descriptor *slot = cpu_handle_to_slot(DestDescriptor);
   if (!slot || !pDesc)
      return;

   struct aurora_d3d12_view_ref *old_vr = slot->view_ref;
   memset(slot, 0, sizeof(*slot));

   struct aurora_d3d12_resource *res =
      (struct aurora_d3d12_resource *)pDesc->hDrvResource.pDrvPrivate;
   slot->kind = AURORA_DESC_UAV;
   slot->format = (uint32_t)pDesc->Format;
   slot->res = res;
   slot->dimension = (uint32_t)pDesc->ResourceDimension;

   if (!res) {
      aurora_d3d12_view_ref_release(old_vr);
      return;
   }

   DXGI_FORMAT fmt = pDesc->Format != DXGI_FORMAT_UNKNOWN
                        ? pDesc->Format : res->desc.Format;
   slot->format = (uint32_t)fmt;

   if (pDesc->ResourceDimension == D3D12DDI_RD_BUFFER) {
      uint32_t elem_size = pDesc->Buffer.StructureByteStride;
      if (elem_size == 0)
         elem_size = (pDesc->Buffer.Flags & D3D12DDI_BUFFER_UAV_FLAG_RAW)
                        ? 4u
                        : aurora_d3d12_format_bpp(fmt);
      if (elem_size == 0)
         elem_size = 4u;
      slot->stride = elem_size;
      slot->byte_offset = pDesc->Buffer.FirstElement * (uint64_t)elem_size;
      slot->byte_size = (uint64_t)pDesc->Buffer.NumElements * (uint64_t)elem_size;
      slot->gpu_va = res->gpu_va + slot->byte_offset;
      slot->is_raw = (pDesc->Buffer.Flags & D3D12DDI_BUFFER_UAV_FLAG_RAW) != 0;
      slot->counter_res =
         (struct aurora_d3d12_resource *)pDesc->Buffer.hDrvCounterResource.pDrvPrivate;
      slot->counter_offset = pDesc->Buffer.CounterOffsetInBytes;

      if (!slot->is_raw && pDesc->Buffer.StructureByteStride == 0 &&
          fmt != DXGI_FORMAT_UNKNOWN && res->vk_buffer &&
          dev && dev->hk_ready) {
         VkFormat vkf = aurora_d3d12_dxgi_to_vk_format(fmt);
         if (vkf != VK_FORMAT_UNDEFINED) {
            uint64_t range = slot->byte_size ? slot->byte_size : VK_WHOLE_SIZE;
            if (range != VK_WHOLE_SIZE && res->vk_buffer_size > slot->byte_offset &&
                slot->byte_offset + range > res->vk_buffer_size) {
               range = res->vk_buffer_size - slot->byte_offset;
            }
            VkBufferViewCreateInfo bvci = {
               .sType = VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO,
               .buffer = res->vk_buffer,
               .format = vkf,
               .offset = slot->byte_offset,
               .range = range,
            };
            VkBufferView bv = VK_NULL_HANDLE;
            if (dev->vkt->CreateBufferView(dev->vk_device, &bvci, NULL, &bv) ==
                VK_SUCCESS) {
               slot->vk_buffer_view = bv;
               slot->view_ref = create_view_ref(dev, VK_NULL_HANDLE, bv,
                                                VK_NULL_HANDLE);
            }
         }
      }
   } else if (pDesc->ResourceDimension == D3D12DDI_RD_TEXTURE2D) {
      uint32_t arr = resolve_array_size(res, pDesc->Tex2D.FirstArraySlice,
                                        pDesc->Tex2D.ArraySize);
      VkImageViewType vt = (arr > 1) ? VK_IMAGE_VIEW_TYPE_2D_ARRAY
                                     : VK_IMAGE_VIEW_TYPE_2D;
      slot->mip_slice = pDesc->Tex2D.MipSlice;
      slot->first_array_slice = pDesc->Tex2D.FirstArraySlice;
      slot->array_size = arr;
      slot->plane_slice = pDesc->Tex2D.PlaneSlice;
      VkImageView iv = create_image_view(
         dev, res, fmt, vt,
         pDesc->Tex2D.MipSlice, 1,
         pDesc->Tex2D.FirstArraySlice, arr,
         pDesc->Tex2D.PlaneSlice,
         D3D12DDI_DEFAULT_SHADER_4_COMPONENT_MAPPING, false, false);
      slot->vk_image_view = iv;
      slot->view_ref = create_view_ref(dev, iv, VK_NULL_HANDLE, VK_NULL_HANDLE);
      view_ref_set_alt(slot->view_ref, vt, res, fmt, pDesc->Tex2D.MipSlice, 1,
                       pDesc->Tex2D.FirstArraySlice, pDesc->Tex2D.PlaneSlice,
                       D3D12DDI_DEFAULT_SHADER_4_COMPONENT_MAPPING, false, 0.0f);
   } else if (pDesc->ResourceDimension == D3D12DDI_RD_TEXTURE1D) {
      uint32_t arr = resolve_array_size(res, pDesc->Tex1D.FirstArraySlice,
                                        pDesc->Tex1D.ArraySize);
      VkImageViewType vt = (arr > 1) ? VK_IMAGE_VIEW_TYPE_1D_ARRAY
                                     : VK_IMAGE_VIEW_TYPE_1D;
      slot->mip_slice = pDesc->Tex1D.MipSlice;
      slot->first_array_slice = pDesc->Tex1D.FirstArraySlice;
      slot->array_size = arr;
      VkImageView iv = create_image_view(
         dev, res, fmt, vt,
         pDesc->Tex1D.MipSlice, 1,
         pDesc->Tex1D.FirstArraySlice, arr, 0,
         D3D12DDI_DEFAULT_SHADER_4_COMPONENT_MAPPING, false, false);
      slot->vk_image_view = iv;
      slot->view_ref = create_view_ref(dev, iv, VK_NULL_HANDLE, VK_NULL_HANDLE);
      view_ref_set_alt(slot->view_ref, vt, res, fmt, pDesc->Tex1D.MipSlice, 1,
                       pDesc->Tex1D.FirstArraySlice, 0,
                       D3D12DDI_DEFAULT_SHADER_4_COMPONENT_MAPPING, false, 0.0f);
   } else if (pDesc->ResourceDimension == D3D12DDI_RD_TEXTURE3D) {
      uint32_t wsize = resolve_3d_wsize(res, pDesc->Tex3D.MipSlice,
                                        pDesc->Tex3D.FirstW, pDesc->Tex3D.WSize);
      slot->mip_slice = pDesc->Tex3D.MipSlice;
      slot->first_array_slice = pDesc->Tex3D.FirstW;
      slot->array_size = wsize;
      VkImageView iv = create_3d_uav_view(dev, res, fmt,
                                          pDesc->Tex3D.MipSlice,
                                          pDesc->Tex3D.FirstW, wsize);
      slot->vk_image_view = iv;
      slot->view_ref = create_view_ref(dev, iv, VK_NULL_HANDLE, VK_NULL_HANDLE);
   }

   aurora_d3d12_view_ref_release(old_vr);
}

static VOID APIENTRY
aurora_d3d12_CreateSampler(D3D12DDI_HDEVICE hDevice,
                           CONST D3D12DDIARG_CREATE_SAMPLER *pDesc,
                           D3D12DDI_CPU_DESCRIPTOR_HANDLE DestDescriptor)
{
   struct aurora_d3d12_device *dev =
      (struct aurora_d3d12_device *)hDevice.pDrvPrivate;
   struct aurora_d3d12_descriptor *slot = cpu_handle_to_slot(DestDescriptor);
   if (!slot || !pDesc || !pDesc->pSamplerDesc)
      return;

   struct aurora_d3d12_view_ref *old_vr = slot->view_ref;
   memset(slot, 0, sizeof(*slot));
   slot->kind = AURORA_DESC_SAMPLER;
   VkSampler s = aurora_d3d12_create_vk_sampler(dev, pDesc->pSamplerDesc);
   slot->vk_sampler = s;
   slot->view_ref = create_view_ref(dev, VK_NULL_HANDLE, VK_NULL_HANDLE, s);
   aurora_d3d12_view_ref_release(old_vr);
}

static VOID APIENTRY
aurora_d3d12_CreateRenderTargetView(
   D3D12DDI_HDEVICE hDevice,
   CONST D3D12DDIARG_CREATE_RENDER_TARGET_VIEW_0002 *pDesc,
   D3D12DDI_CPU_DESCRIPTOR_HANDLE DestDescriptor)
{
   struct aurora_d3d12_device *dev =
      (struct aurora_d3d12_device *)hDevice.pDrvPrivate;
   struct aurora_d3d12_descriptor *slot = cpu_handle_to_slot(DestDescriptor);
   if (!slot || !pDesc)
      return;

   struct aurora_d3d12_view_ref *old_vr = slot->view_ref;
   memset(slot, 0, sizeof(*slot));

   struct aurora_d3d12_resource *res =
      (struct aurora_d3d12_resource *)pDesc->hDrvResource.pDrvPrivate;
   slot->kind = AURORA_DESC_RTV;
   DXGI_FORMAT fmt = pDesc->Format != DXGI_FORMAT_UNKNOWN
                        ? pDesc->Format
                        : (res ? res->desc.Format : DXGI_FORMAT_UNKNOWN);
   slot->format = (uint32_t)fmt;
   slot->res = res;
   slot->dimension = (uint32_t)pDesc->ResourceDimension;

   if (!res) {
      aurora_d3d12_view_ref_release(old_vr);
      return;
   }

   uint32_t mip = 0, first_slice = 0, arr_size = 1, plane = 0;
   VkImageViewType vt = VK_IMAGE_VIEW_TYPE_2D;

   if (pDesc->ResourceDimension == D3D12DDI_RD_TEXTURE2D) {
      mip = pDesc->Tex2D.MipSlice;
      first_slice = pDesc->Tex2D.FirstArraySlice;
      arr_size = resolve_array_size(res, first_slice, pDesc->Tex2D.ArraySize);
      plane = pDesc->Tex2D.PlaneSlice;
      vt = (arr_size > 1) ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
   } else if (pDesc->ResourceDimension == D3D12DDI_RD_TEXTURE1D) {
      mip = pDesc->Tex1D.MipSlice;
      first_slice = pDesc->Tex1D.FirstArraySlice;
      arr_size = resolve_array_size(res, first_slice, pDesc->Tex1D.ArraySize);
      vt = (arr_size > 1) ? VK_IMAGE_VIEW_TYPE_1D_ARRAY : VK_IMAGE_VIEW_TYPE_1D;
   } else if (pDesc->ResourceDimension == D3D12DDI_RD_TEXTURE3D) {
      mip = pDesc->Tex3D.MipSlice;
      first_slice = pDesc->Tex3D.FirstW;
      arr_size = resolve_3d_wsize(res, mip, first_slice, pDesc->Tex3D.WSize);
      /* 3D images are created with 2D_ARRAY_COMPATIBLE_BIT so slices bind as 2D_ARRAY */
      vt = (arr_size > 1 || dev->vk_caps.ext_image_2d_view_of_3d == false)
              ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
   } else if (pDesc->ResourceDimension == D3D12DDI_RD_TEXTURECUBE) {
      mip = pDesc->TexCube.MipSlice;
      first_slice = pDesc->TexCube.FirstArraySlice;
      arr_size = resolve_array_size(res, first_slice, pDesc->TexCube.ArraySize);
      vt = (arr_size > 1) ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
   }

   slot->mip_slice = mip;
   slot->first_array_slice = first_slice;
   slot->array_size = arr_size;
   slot->plane_slice = plane;

   if (pDesc->ResourceDimension != D3D12DDI_RD_BUFFER) {
      VkImageView iv = create_image_view(
         dev, res, fmt, vt,
         mip, 1, first_slice, arr_size, plane,
         D3D12DDI_DEFAULT_SHADER_4_COMPONENT_MAPPING, false, false);
      slot->vk_image_view = iv;
      slot->view_ref = create_view_ref(dev, iv, VK_NULL_HANDLE, VK_NULL_HANDLE);
   }

   aurora_d3d12_view_ref_release(old_vr);
}

static VOID APIENTRY
aurora_d3d12_CreateDepthStencilView(
   D3D12DDI_HDEVICE hDevice,
   CONST D3D12DDIARG_CREATE_DEPTH_STENCIL_VIEW *pDesc,
   D3D12DDI_CPU_DESCRIPTOR_HANDLE DestDescriptor)
{
   struct aurora_d3d12_device *dev =
      (struct aurora_d3d12_device *)hDevice.pDrvPrivate;
   struct aurora_d3d12_descriptor *slot = cpu_handle_to_slot(DestDescriptor);
   if (!slot || !pDesc)
      return;

   struct aurora_d3d12_view_ref *old_vr = slot->view_ref;
   memset(slot, 0, sizeof(*slot));

   struct aurora_d3d12_resource *res =
      (struct aurora_d3d12_resource *)pDesc->hDrvResource.pDrvPrivate;
   slot->kind = AURORA_DESC_DSV;
   slot->dsv_flags = (uint32_t)pDesc->Flags;
   DXGI_FORMAT fmt = pDesc->Format != DXGI_FORMAT_UNKNOWN
                        ? pDesc->Format
                        : (res ? res->desc.Format : DXGI_FORMAT_UNKNOWN);
   slot->format = (uint32_t)fmt;
   slot->res = res;
   slot->dimension = (uint32_t)pDesc->ResourceDimension;

   if (!res) {
      aurora_d3d12_view_ref_release(old_vr);
      return;
   }

   uint32_t mip = 0, first_slice = 0, arr_size = 1;
   VkImageViewType vt = VK_IMAGE_VIEW_TYPE_2D;

   if (pDesc->ResourceDimension == D3D12DDI_RD_TEXTURE2D) {
      mip = pDesc->Tex2D.MipSlice;
      first_slice = pDesc->Tex2D.FirstArraySlice;
      arr_size = resolve_array_size(res, first_slice, pDesc->Tex2D.ArraySize);
      vt = (arr_size > 1) ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
   } else if (pDesc->ResourceDimension == D3D12DDI_RD_TEXTURE1D) {
      mip = pDesc->Tex1D.MipSlice;
      first_slice = pDesc->Tex1D.FirstArraySlice;
      arr_size = resolve_array_size(res, first_slice, pDesc->Tex1D.ArraySize);
      vt = (arr_size > 1) ? VK_IMAGE_VIEW_TYPE_1D_ARRAY : VK_IMAGE_VIEW_TYPE_1D;
   } else if (pDesc->ResourceDimension == D3D12DDI_RD_TEXTURECUBE) {
      mip = pDesc->TexCube.MipSlice;
      first_slice = pDesc->TexCube.FirstArraySlice;
      arr_size = resolve_array_size(res, first_slice, pDesc->TexCube.ArraySize);
      vt = (arr_size > 1) ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
   }

   slot->mip_slice = mip;
   slot->first_array_slice = first_slice;
   slot->array_size = arr_size;

   VkImageView iv = create_image_view(
      dev, res, fmt, vt,
      mip, 1, first_slice, arr_size, 0,
      D3D12DDI_DEFAULT_SHADER_4_COMPONENT_MAPPING, false, true);
   slot->vk_image_view = iv;
   slot->view_ref = create_view_ref(dev, iv, VK_NULL_HANDLE, VK_NULL_HANDLE);

   aurora_d3d12_view_ref_release(old_vr);
}

static void
copy_descriptor_slot(struct aurora_d3d12_descriptor *dst,
                     const struct aurora_d3d12_descriptor *src)
{
   if (dst == src)
      return;
   struct aurora_d3d12_view_ref *new_vr = src->view_ref;
   struct aurora_d3d12_view_ref *old_vr = dst->view_ref;
   aurora_d3d12_view_ref_add(new_vr);
   *dst = *src;
   aurora_d3d12_view_ref_release(old_vr);
}

static VOID APIENTRY
aurora_d3d12_CopyDescriptorsSimple(
   D3D12DDI_HDEVICE hDevice,
   UINT NumDescriptors,
   D3D12DDI_CPU_DESCRIPTOR_HANDLE DestStart,
   D3D12DDI_CPU_DESCRIPTOR_HANDLE SrcStart,
   D3D12DDI_DESCRIPTOR_HEAP_TYPE Type)
{
   (void)hDevice;
   (void)Type;
   if (!NumDescriptors || !DestStart.ptr || !SrcStart.ptr)
      return;
   struct aurora_d3d12_descriptor *dst = cpu_handle_to_slot(DestStart);
   const struct aurora_d3d12_descriptor *src = cpu_handle_to_slot(SrcStart);
   if (dst > src && dst < src + NumDescriptors) {
      for (UINT i = NumDescriptors; i > 0; i--)
         copy_descriptor_slot(&dst[i - 1], &src[i - 1]);
   } else {
      for (UINT i = 0; i < NumDescriptors; i++)
         copy_descriptor_slot(&dst[i], &src[i]);
   }
}

static VOID APIENTRY
aurora_d3d12_CopyDescriptors(
   D3D12DDI_HDEVICE hDevice,
   UINT NumDestRanges,
   CONST D3D12DDI_CPU_DESCRIPTOR_HANDLE *pDestStarts,
   CONST UINT *pDestSizes,
   UINT NumSrcRanges,
   CONST D3D12DDI_CPU_DESCRIPTOR_HANDLE *pSrcStarts,
   CONST UINT *pSrcSizes,
   D3D12DDI_DESCRIPTOR_HEAP_TYPE Type)
{
   (void)hDevice;
   (void)Type;
   UINT di = 0, doff = 0, si = 0, soff = 0;

   while (di < NumDestRanges && si < NumSrcRanges) {
      UINT dlen = pDestSizes ? pDestSizes[di] : 1u;
      UINT slen = pSrcSizes ? pSrcSizes[si] : 1u;
      if (dlen == 0) { di++; doff = 0; continue; }
      if (slen == 0) { si++; soff = 0; continue; }
      UINT drem = dlen - doff;
      UINT srem = slen - soff;
      UINT n = drem < srem ? drem : srem;
      if (n > 0 && pDestStarts[di].ptr && pSrcStarts[si].ptr) {
         struct aurora_d3d12_descriptor *dst =
            cpu_handle_to_slot(pDestStarts[di]) + doff;
         const struct aurora_d3d12_descriptor *src =
            cpu_handle_to_slot(pSrcStarts[si]) + soff;
         if (dst > src && dst < src + n) {
            for (UINT i = n; i > 0; i--)
               copy_descriptor_slot(&dst[i - 1], &src[i - 1]);
         } else {
            for (UINT i = 0; i < n; i++)
               copy_descriptor_slot(&dst[i], &src[i]);
         }
         doff += n;
         soff += n;
      } else {
         doff += n;
         soff += n;
      }
      if (doff >= dlen) { di++; doff = 0; }
      if (soff >= slen) { si++; soff = 0; }
   }
}

static VOID APIENTRY
aurora_d3d12_CreateSamplerFeedbackUnorderedAccessView_0075(
   D3D12DDI_HDEVICE hDevice,
   D3D12DDI_HRESOURCE hDrvTargetedResource,
   D3D12DDI_HRESOURCE hDrvFeedbackResource,
   D3D12DDI_CPU_DESCRIPTOR_HANDLE DestDescriptor)
{
   (void)hDevice;
   (void)hDrvTargetedResource;
   (void)hDrvFeedbackResource;
   struct aurora_d3d12_descriptor *slot = cpu_handle_to_slot(DestDescriptor);
   if (slot) {
      struct aurora_d3d12_view_ref *old_vr = slot->view_ref;
      memset(slot, 0, sizeof(*slot));
      aurora_d3d12_view_ref_release(old_vr);
   }
}

/* =========================================================================
 * DDI Function Table Fillers (0025, 0040, 0054, 0075, 0088)
 * ========================================================================= */
#define FILL_DESC_COMMON(f) do { \
   (f)->pfnCalcPrivateDescriptorHeapSize = aurora_d3d12_CalcPrivateDescriptorHeapSize; \
   (f)->pfnCreateDescriptorHeap = aurora_d3d12_CreateDescriptorHeap; \
   (f)->pfnDestroyDescriptorHeap = aurora_d3d12_DestroyDescriptorHeap; \
   (f)->pfnGetDescriptorSizeInBytes = aurora_d3d12_GetDescriptorSizeInBytes; \
   (f)->pfnGetCPUDescriptorHandleForHeapStart = aurora_d3d12_GetCPUDescriptorHandleForHeapStart; \
   (f)->pfnGetGPUDescriptorHandleForHeapStart = aurora_d3d12_GetGPUDescriptorHandleForHeapStart; \
   (f)->pfnCreateShaderResourceView = aurora_d3d12_CreateShaderResourceView; \
   (f)->pfnCreateConstantBufferView = aurora_d3d12_CreateConstantBufferView; \
   (f)->pfnCreateSampler = aurora_d3d12_CreateSampler; \
   (f)->pfnCreateUnorderedAccessView = aurora_d3d12_CreateUnorderedAccessView; \
   (f)->pfnCreateRenderTargetView = aurora_d3d12_CreateRenderTargetView; \
   (f)->pfnCreateDepthStencilView = aurora_d3d12_CreateDepthStencilView; \
   (f)->pfnCopyDescriptors = aurora_d3d12_CopyDescriptors; \
   (f)->pfnCopyDescriptorsSimple = aurora_d3d12_CopyDescriptorsSimple; \
} while (0)

void
aurora_d3d12_fill_descriptor_funcs_0025(D3D12DDI_DEVICE_FUNCS_CORE_0025 *f)
{
   FILL_DESC_COMMON(f);
}

void
aurora_d3d12_fill_descriptor_funcs_0040(D3D12DDI_DEVICE_FUNCS_CORE_0040 *f)
{
   FILL_DESC_COMMON(f);
}

void
aurora_d3d12_fill_descriptor_funcs_0054(D3D12DDI_DEVICE_FUNCS_CORE_0054 *f)
{
   FILL_DESC_COMMON(f);
}

void
aurora_d3d12_fill_descriptor_funcs_0075(D3D12DDI_DEVICE_FUNCS_CORE_0075 *f)
{
   FILL_DESC_COMMON(f);
   f->pfnCreateSamplerFeedbackUnorderedAccessView =
      aurora_d3d12_CreateSamplerFeedbackUnorderedAccessView_0075;
}

void
aurora_d3d12_fill_descriptor_funcs_0088(D3D12DDI_DEVICE_FUNCS_CORE_0088 *f)
{
   FILL_DESC_COMMON(f);
   f->pfnCreateSamplerFeedbackUnorderedAccessView =
      aurora_d3d12_CreateSamplerFeedbackUnorderedAccessView_0075;
}
