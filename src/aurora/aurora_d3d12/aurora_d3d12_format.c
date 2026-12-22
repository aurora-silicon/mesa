/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * DXGI_FORMAT <-> VkFormat mapping, BCn block math, exact D3D12 RTV/UAV clear
 * conversion & bit-packing, and D3D12 CheckFormatSupport / MSAA queries.
 */
#include "aurora_d3d12.h"

#include <math.h>
#include <string.h>

VkFormat
aurora_d3d12_dxgi_to_vk_format(DXGI_FORMAT fmt)
{
   switch (fmt) {
   case DXGI_FORMAT_R32G32B32A32_TYPELESS:
   case DXGI_FORMAT_R32G32B32A32_FLOAT:        return VK_FORMAT_R32G32B32A32_SFLOAT;
   case DXGI_FORMAT_R32G32B32A32_UINT:         return VK_FORMAT_R32G32B32A32_UINT;
   case DXGI_FORMAT_R32G32B32A32_SINT:         return VK_FORMAT_R32G32B32A32_SINT;
   case DXGI_FORMAT_R32G32B32_TYPELESS:
   case DXGI_FORMAT_R32G32B32_FLOAT:           return VK_FORMAT_R32G32B32_SFLOAT;
   case DXGI_FORMAT_R32G32B32_UINT:            return VK_FORMAT_R32G32B32_UINT;
   case DXGI_FORMAT_R32G32B32_SINT:            return VK_FORMAT_R32G32B32_SINT;
   case DXGI_FORMAT_R16G16B16A16_TYPELESS:
   case DXGI_FORMAT_R16G16B16A16_FLOAT:        return VK_FORMAT_R16G16B16A16_SFLOAT;
   case DXGI_FORMAT_R16G16B16A16_UNORM:        return VK_FORMAT_R16G16B16A16_UNORM;
   case DXGI_FORMAT_R16G16B16A16_UINT:         return VK_FORMAT_R16G16B16A16_UINT;
   case DXGI_FORMAT_R16G16B16A16_SNORM:        return VK_FORMAT_R16G16B16A16_SNORM;
   case DXGI_FORMAT_R16G16B16A16_SINT:         return VK_FORMAT_R16G16B16A16_SINT;
   case DXGI_FORMAT_R32G32_TYPELESS:
   case DXGI_FORMAT_R32G32_FLOAT:              return VK_FORMAT_R32G32_SFLOAT;
   case DXGI_FORMAT_R32G32_UINT:               return VK_FORMAT_R32G32_UINT;
   case DXGI_FORMAT_R32G32_SINT:               return VK_FORMAT_R32G32_SINT;
   case DXGI_FORMAT_R10G10B10A2_TYPELESS:
   case DXGI_FORMAT_R10G10B10A2_UNORM:         return VK_FORMAT_A2B10G10R10_UNORM_PACK32;
   case DXGI_FORMAT_R10G10B10A2_UINT:          return VK_FORMAT_A2B10G10R10_UINT_PACK32;
   case DXGI_FORMAT_R11G11B10_FLOAT:           return VK_FORMAT_B10G11R11_UFLOAT_PACK32;
   case DXGI_FORMAT_R8G8B8A8_TYPELESS:
   case DXGI_FORMAT_R8G8B8A8_UNORM:            return VK_FORMAT_R8G8B8A8_UNORM;
   case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB:       return VK_FORMAT_R8G8B8A8_SRGB;
   case DXGI_FORMAT_R8G8B8A8_UINT:             return VK_FORMAT_R8G8B8A8_UINT;
   case DXGI_FORMAT_R8G8B8A8_SNORM:            return VK_FORMAT_R8G8B8A8_SNORM;
   case DXGI_FORMAT_R8G8B8A8_SINT:             return VK_FORMAT_R8G8B8A8_SINT;
   case DXGI_FORMAT_B8G8R8A8_TYPELESS:
   case DXGI_FORMAT_B8G8R8A8_UNORM:            return VK_FORMAT_B8G8R8A8_UNORM;
   case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB:       return VK_FORMAT_B8G8R8A8_SRGB;
   case DXGI_FORMAT_B8G8R8X8_TYPELESS:
   case DXGI_FORMAT_B8G8R8X8_UNORM:            return VK_FORMAT_B8G8R8A8_UNORM;
   case DXGI_FORMAT_B8G8R8X8_UNORM_SRGB:       return VK_FORMAT_B8G8R8A8_SRGB;
   case DXGI_FORMAT_R16G16_TYPELESS:
   case DXGI_FORMAT_R16G16_FLOAT:              return VK_FORMAT_R16G16_SFLOAT;
   case DXGI_FORMAT_R16G16_UNORM:              return VK_FORMAT_R16G16_UNORM;
   case DXGI_FORMAT_R16G16_UINT:               return VK_FORMAT_R16G16_UINT;
   case DXGI_FORMAT_R16G16_SNORM:              return VK_FORMAT_R16G16_SNORM;
   case DXGI_FORMAT_R16G16_SINT:               return VK_FORMAT_R16G16_SINT;
   case DXGI_FORMAT_R32_TYPELESS:
   case DXGI_FORMAT_R32_FLOAT:                 return VK_FORMAT_R32_SFLOAT;
   case DXGI_FORMAT_R32_UINT:                  return VK_FORMAT_R32_UINT;
   case DXGI_FORMAT_R32_SINT:                  return VK_FORMAT_R32_SINT;
   case DXGI_FORMAT_D32_FLOAT:                 return VK_FORMAT_D32_SFLOAT;
   case DXGI_FORMAT_D32_FLOAT_S8X24_UINT:
   case DXGI_FORMAT_R32G8X24_TYPELESS:
   case DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS:
   case DXGI_FORMAT_X32_TYPELESS_G8X24_UINT:   return VK_FORMAT_D32_SFLOAT_S8_UINT;
   case DXGI_FORMAT_D24_UNORM_S8_UINT:
   case DXGI_FORMAT_R24G8_TYPELESS:
   case DXGI_FORMAT_R24_UNORM_X8_TYPELESS:
   case DXGI_FORMAT_X24_TYPELESS_G8_UINT:      return VK_FORMAT_D32_SFLOAT_S8_UINT;
   case DXGI_FORMAT_D16_UNORM:                 return VK_FORMAT_D16_UNORM;
   case DXGI_FORMAT_R8G8_TYPELESS:
   case DXGI_FORMAT_R8G8_UNORM:                return VK_FORMAT_R8G8_UNORM;
   case DXGI_FORMAT_R8G8_UINT:                 return VK_FORMAT_R8G8_UINT;
   case DXGI_FORMAT_R8G8_SNORM:                return VK_FORMAT_R8G8_SNORM;
   case DXGI_FORMAT_R8G8_SINT:                 return VK_FORMAT_R8G8_SINT;
   case DXGI_FORMAT_R16_TYPELESS:
   case DXGI_FORMAT_R16_FLOAT:                 return VK_FORMAT_R16_SFLOAT;
   case DXGI_FORMAT_R16_UNORM:                 return VK_FORMAT_R16_UNORM;
   case DXGI_FORMAT_R16_UINT:                  return VK_FORMAT_R16_UINT;
   case DXGI_FORMAT_R16_SNORM:                 return VK_FORMAT_R16_SNORM;
   case DXGI_FORMAT_R16_SINT:                  return VK_FORMAT_R16_SINT;
   case DXGI_FORMAT_R8_TYPELESS:
   case DXGI_FORMAT_R8_UNORM:                  return VK_FORMAT_R8_UNORM;
   case DXGI_FORMAT_R8_UINT:                   return VK_FORMAT_R8_UINT;
   case DXGI_FORMAT_R8_SNORM:                  return VK_FORMAT_R8_SNORM;
   case DXGI_FORMAT_R8_SINT:                   return VK_FORMAT_R8_SINT;
   case DXGI_FORMAT_A8_UNORM:                  return VK_FORMAT_R8_UNORM;
   case DXGI_FORMAT_B5G6R5_UNORM:              return VK_FORMAT_R5G6B5_UNORM_PACK16;
   case DXGI_FORMAT_B5G5R5A1_UNORM:            return VK_FORMAT_A1R5G5B5_UNORM_PACK16;
   case DXGI_FORMAT_B4G4R4A4_UNORM:            return VK_FORMAT_A4R4G4B4_UNORM_PACK16;
   case DXGI_FORMAT_BC1_TYPELESS:
   case DXGI_FORMAT_BC1_UNORM:                 return VK_FORMAT_BC1_RGBA_UNORM_BLOCK;
   case DXGI_FORMAT_BC1_UNORM_SRGB:            return VK_FORMAT_BC1_RGBA_SRGB_BLOCK;
   case DXGI_FORMAT_BC2_TYPELESS:
   case DXGI_FORMAT_BC2_UNORM:                 return VK_FORMAT_BC2_UNORM_BLOCK;
   case DXGI_FORMAT_BC2_UNORM_SRGB:            return VK_FORMAT_BC2_SRGB_BLOCK;
   case DXGI_FORMAT_BC3_TYPELESS:
   case DXGI_FORMAT_BC3_UNORM:                 return VK_FORMAT_BC3_UNORM_BLOCK;
   case DXGI_FORMAT_BC3_UNORM_SRGB:            return VK_FORMAT_BC3_SRGB_BLOCK;
   case DXGI_FORMAT_BC4_TYPELESS:
   case DXGI_FORMAT_BC4_UNORM:                 return VK_FORMAT_BC4_UNORM_BLOCK;
   case DXGI_FORMAT_BC4_SNORM:                 return VK_FORMAT_BC4_SNORM_BLOCK;
   case DXGI_FORMAT_BC5_TYPELESS:
   case DXGI_FORMAT_BC5_UNORM:                 return VK_FORMAT_BC5_UNORM_BLOCK;
   case DXGI_FORMAT_BC5_SNORM:                 return VK_FORMAT_BC5_SNORM_BLOCK;
   case DXGI_FORMAT_BC6H_TYPELESS:
   case DXGI_FORMAT_BC6H_UF16:                 return VK_FORMAT_BC6H_UFLOAT_BLOCK;
   case DXGI_FORMAT_BC6H_SF16:                 return VK_FORMAT_BC6H_SFLOAT_BLOCK;
   case DXGI_FORMAT_BC7_TYPELESS:
   case DXGI_FORMAT_BC7_UNORM:                 return VK_FORMAT_BC7_UNORM_BLOCK;
   case DXGI_FORMAT_BC7_UNORM_SRGB:            return VK_FORMAT_BC7_SRGB_BLOCK;
   case DXGI_FORMAT_R9G9B9E5_SHAREDEXP:        return VK_FORMAT_E5B9G9R9_UFLOAT_PACK32;
   case DXGI_FORMAT_NV12:                      return VK_FORMAT_G8_B8R8_2PLANE_420_UNORM;
   case DXGI_FORMAT_P010:                      return VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16;
   default:                                    return VK_FORMAT_UNDEFINED;
   }
}

uint32_t
aurora_d3d12_format_bpp(DXGI_FORMAT fmt)
{
   switch (fmt) {
   case DXGI_FORMAT_R32G32B32A32_TYPELESS:
   case DXGI_FORMAT_R32G32B32A32_FLOAT:
   case DXGI_FORMAT_R32G32B32A32_UINT:
   case DXGI_FORMAT_R32G32B32A32_SINT:         return 16;
   case DXGI_FORMAT_R32G32B32_TYPELESS:
   case DXGI_FORMAT_R32G32B32_FLOAT:
   case DXGI_FORMAT_R32G32B32_UINT:
   case DXGI_FORMAT_R32G32B32_SINT:            return 12;
   case DXGI_FORMAT_R16G16B16A16_TYPELESS:
   case DXGI_FORMAT_R16G16B16A16_FLOAT:
   case DXGI_FORMAT_R16G16B16A16_UNORM:
   case DXGI_FORMAT_R16G16B16A16_UINT:
   case DXGI_FORMAT_R16G16B16A16_SNORM:
   case DXGI_FORMAT_R16G16B16A16_SINT:
   case DXGI_FORMAT_R32G32_TYPELESS:
   case DXGI_FORMAT_R32G32_FLOAT:
   case DXGI_FORMAT_R32G32_UINT:
   case DXGI_FORMAT_R32G32_SINT:
   case DXGI_FORMAT_D32_FLOAT_S8X24_UINT:
   case DXGI_FORMAT_R32G8X24_TYPELESS:
   case DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS:
   case DXGI_FORMAT_X32_TYPELESS_G8X24_UINT:   return 8;
   case DXGI_FORMAT_R10G10B10A2_TYPELESS:
   case DXGI_FORMAT_R10G10B10A2_UNORM:
   case DXGI_FORMAT_R10G10B10A2_UINT:
   case DXGI_FORMAT_R11G11B10_FLOAT:
   case DXGI_FORMAT_R8G8B8A8_TYPELESS:
   case DXGI_FORMAT_R8G8B8A8_UNORM:
   case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB:
   case DXGI_FORMAT_R8G8B8A8_UINT:
   case DXGI_FORMAT_R8G8B8A8_SNORM:
   case DXGI_FORMAT_R8G8B8A8_SINT:
   case DXGI_FORMAT_B8G8R8A8_TYPELESS:
   case DXGI_FORMAT_B8G8R8A8_UNORM:
   case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB:
   case DXGI_FORMAT_B8G8R8X8_TYPELESS:
   case DXGI_FORMAT_B8G8R8X8_UNORM:
   case DXGI_FORMAT_B8G8R8X8_UNORM_SRGB:
   case DXGI_FORMAT_R16G16_TYPELESS:
   case DXGI_FORMAT_R16G16_FLOAT:
   case DXGI_FORMAT_R16G16_UNORM:
   case DXGI_FORMAT_R16G16_UINT:
   case DXGI_FORMAT_R16G16_SNORM:
   case DXGI_FORMAT_R16G16_SINT:
   case DXGI_FORMAT_R32_TYPELESS:
   case DXGI_FORMAT_R32_FLOAT:
   case DXGI_FORMAT_R32_UINT:
   case DXGI_FORMAT_R32_SINT:
   case DXGI_FORMAT_D32_FLOAT:
   case DXGI_FORMAT_D24_UNORM_S8_UINT:
   case DXGI_FORMAT_R24G8_TYPELESS:
   case DXGI_FORMAT_R24_UNORM_X8_TYPELESS:
   case DXGI_FORMAT_X24_TYPELESS_G8_UINT:
   case DXGI_FORMAT_R9G9B9E5_SHAREDEXP:        return 4;
   case DXGI_FORMAT_R8G8_TYPELESS:
   case DXGI_FORMAT_R8G8_UNORM:
   case DXGI_FORMAT_R8G8_UINT:
   case DXGI_FORMAT_R8G8_SNORM:
   case DXGI_FORMAT_R8G8_SINT:
   case DXGI_FORMAT_R16_TYPELESS:
   case DXGI_FORMAT_R16_FLOAT:
   case DXGI_FORMAT_R16_UNORM:
   case DXGI_FORMAT_R16_UINT:
   case DXGI_FORMAT_R16_SNORM:
   case DXGI_FORMAT_R16_SINT:
   case DXGI_FORMAT_D16_UNORM:
   case DXGI_FORMAT_B5G6R5_UNORM:
   case DXGI_FORMAT_B5G5R5A1_UNORM:
   case DXGI_FORMAT_B4G4R4A4_UNORM:
   case DXGI_FORMAT_P010:                      return 2;
   case DXGI_FORMAT_R8_TYPELESS:
   case DXGI_FORMAT_R8_UNORM:
   case DXGI_FORMAT_R8_UINT:
   case DXGI_FORMAT_R8_SNORM:
   case DXGI_FORMAT_R8_SINT:
   case DXGI_FORMAT_A8_UNORM:
   case DXGI_FORMAT_NV12:                      return 1;
   /* BCn block sizes (bytes per 4x4 block) */
   case DXGI_FORMAT_BC1_TYPELESS:
   case DXGI_FORMAT_BC1_UNORM:
   case DXGI_FORMAT_BC1_UNORM_SRGB:
   case DXGI_FORMAT_BC4_TYPELESS:
   case DXGI_FORMAT_BC4_UNORM:
   case DXGI_FORMAT_BC4_SNORM:                 return 8;
   case DXGI_FORMAT_BC2_TYPELESS:
   case DXGI_FORMAT_BC2_UNORM:
   case DXGI_FORMAT_BC2_UNORM_SRGB:
   case DXGI_FORMAT_BC3_TYPELESS:
   case DXGI_FORMAT_BC3_UNORM:
   case DXGI_FORMAT_BC3_UNORM_SRGB:
   case DXGI_FORMAT_BC5_TYPELESS:
   case DXGI_FORMAT_BC5_UNORM:
   case DXGI_FORMAT_BC5_SNORM:
   case DXGI_FORMAT_BC6H_TYPELESS:
   case DXGI_FORMAT_BC6H_UF16:
   case DXGI_FORMAT_BC6H_SF16:
   case DXGI_FORMAT_BC7_TYPELESS:
   case DXGI_FORMAT_BC7_UNORM:
   case DXGI_FORMAT_BC7_UNORM_SRGB:            return 16;
   default:                                    return 4;
   }
}

uint32_t
aurora_d3d12_format_block_bytes(DXGI_FORMAT fmt)
{
   return aurora_d3d12_format_bpp(fmt);
}

uint32_t
aurora_d3d12_format_block_dim(DXGI_FORMAT fmt)
{
   return aurora_d3d12_format_is_compressed(fmt) ? 4u : 1u;
}

bool
aurora_d3d12_format_is_depth_stencil(DXGI_FORMAT fmt)
{
   switch (fmt) {
   case DXGI_FORMAT_D32_FLOAT:
   case DXGI_FORMAT_D32_FLOAT_S8X24_UINT:
   case DXGI_FORMAT_R32G8X24_TYPELESS:
   case DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS:
   case DXGI_FORMAT_X32_TYPELESS_G8X24_UINT:
   case DXGI_FORMAT_D24_UNORM_S8_UINT:
   case DXGI_FORMAT_R24G8_TYPELESS:
   case DXGI_FORMAT_R24_UNORM_X8_TYPELESS:
   case DXGI_FORMAT_X24_TYPELESS_G8_UINT:
   case DXGI_FORMAT_D16_UNORM:
      return true;
   default:
      return false;
   }
}

bool
aurora_d3d12_format_has_stencil(DXGI_FORMAT fmt)
{
   switch (fmt) {
   case DXGI_FORMAT_D32_FLOAT_S8X24_UINT:
   case DXGI_FORMAT_R32G8X24_TYPELESS:
   case DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS:
   case DXGI_FORMAT_X32_TYPELESS_G8X24_UINT:
   case DXGI_FORMAT_D24_UNORM_S8_UINT:
   case DXGI_FORMAT_R24G8_TYPELESS:
   case DXGI_FORMAT_R24_UNORM_X8_TYPELESS:
   case DXGI_FORMAT_X24_TYPELESS_G8_UINT:
      return true;
   default:
      return false;
   }
}

bool
aurora_d3d12_format_is_stencil_srv(DXGI_FORMAT fmt)
{
   return fmt == DXGI_FORMAT_X32_TYPELESS_G8X24_UINT ||
          fmt == DXGI_FORMAT_X24_TYPELESS_G8_UINT;
}

bool
aurora_d3d12_format_is_compressed(DXGI_FORMAT fmt)
{
   switch (fmt) {
   case DXGI_FORMAT_BC1_TYPELESS:
   case DXGI_FORMAT_BC1_UNORM:
   case DXGI_FORMAT_BC1_UNORM_SRGB:
   case DXGI_FORMAT_BC2_TYPELESS:
   case DXGI_FORMAT_BC2_UNORM:
   case DXGI_FORMAT_BC2_UNORM_SRGB:
   case DXGI_FORMAT_BC3_TYPELESS:
   case DXGI_FORMAT_BC3_UNORM:
   case DXGI_FORMAT_BC3_UNORM_SRGB:
   case DXGI_FORMAT_BC4_TYPELESS:
   case DXGI_FORMAT_BC4_UNORM:
   case DXGI_FORMAT_BC4_SNORM:
   case DXGI_FORMAT_BC5_TYPELESS:
   case DXGI_FORMAT_BC5_UNORM:
   case DXGI_FORMAT_BC5_SNORM:
   case DXGI_FORMAT_BC6H_TYPELESS:
   case DXGI_FORMAT_BC6H_UF16:
   case DXGI_FORMAT_BC6H_SF16:
   case DXGI_FORMAT_BC7_TYPELESS:
   case DXGI_FORMAT_BC7_UNORM:
   case DXGI_FORMAT_BC7_UNORM_SRGB:
      return true;
   default:
      return false;
   }
}

bool
aurora_d3d12_format_is_uint(DXGI_FORMAT fmt)
{
   switch (fmt) {
   case DXGI_FORMAT_R32G32B32A32_UINT:
   case DXGI_FORMAT_R32G32B32_UINT:
   case DXGI_FORMAT_R16G16B16A16_UINT:
   case DXGI_FORMAT_R32G32_UINT:
   case DXGI_FORMAT_R10G10B10A2_UINT:
   case DXGI_FORMAT_R8G8B8A8_UINT:
   case DXGI_FORMAT_R16G16_UINT:
   case DXGI_FORMAT_R32_UINT:
   case DXGI_FORMAT_R8G8_UINT:
   case DXGI_FORMAT_R16_UINT:
   case DXGI_FORMAT_R8_UINT:
   case DXGI_FORMAT_X32_TYPELESS_G8X24_UINT:
   case DXGI_FORMAT_X24_TYPELESS_G8_UINT:
      return true;
   default:
      return false;
   }
}

bool
aurora_d3d12_format_is_sint(DXGI_FORMAT fmt)
{
   switch (fmt) {
   case DXGI_FORMAT_R32G32B32A32_SINT:
   case DXGI_FORMAT_R32G32B32_SINT:
   case DXGI_FORMAT_R16G16B16A16_SINT:
   case DXGI_FORMAT_R32G32_SINT:
   case DXGI_FORMAT_R8G8B8A8_SINT:
   case DXGI_FORMAT_R16G16_SINT:
   case DXGI_FORMAT_R32_SINT:
   case DXGI_FORMAT_R8G8_SINT:
   case DXGI_FORMAT_R16_SINT:
   case DXGI_FORMAT_R8_SINT:
      return true;
   default:
      return false;
   }
}

bool
aurora_d3d12_format_is_srgb(DXGI_FORMAT fmt)
{
   switch (fmt) {
   case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB:
   case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB:
   case DXGI_FORMAT_B8G8R8X8_UNORM_SRGB:
   case DXGI_FORMAT_BC1_UNORM_SRGB:
   case DXGI_FORMAT_BC2_UNORM_SRGB:
   case DXGI_FORMAT_BC3_UNORM_SRGB:
   case DXGI_FORMAT_BC7_UNORM_SRGB:
      return true;
   default:
      return false;
   }
}

uint32_t
aurora_d3d12_format_plane_count(DXGI_FORMAT fmt)
{
   if (fmt == DXGI_FORMAT_NV12 || fmt == DXGI_FORMAT_P010)
      return 2u;
   return aurora_d3d12_format_has_stencil(fmt) ? 2u : 1u;
}

VkImageAspectFlags
aurora_d3d12_format_aspect_for_plane(DXGI_FORMAT fmt, uint32_t plane)
{
   if (fmt == DXGI_FORMAT_NV12 || fmt == DXGI_FORMAT_P010)
      return (plane >= 1u) ? VK_IMAGE_ASPECT_PLANE_1_BIT : VK_IMAGE_ASPECT_PLANE_0_BIT;
   if (aurora_d3d12_format_has_stencil(fmt))
      return (plane >= 1u) ? VK_IMAGE_ASPECT_STENCIL_BIT : VK_IMAGE_ASPECT_DEPTH_BIT;
   if (aurora_d3d12_format_is_depth_stencil(fmt))
      return VK_IMAGE_ASPECT_DEPTH_BIT;
   return VK_IMAGE_ASPECT_COLOR_BIT;
}

VkFormat
aurora_d3d12_format_raw_uint_vk(DXGI_FORMAT fmt, uint32_t *out_bpp)
{
   uint32_t bpp = aurora_d3d12_format_bpp(fmt);
   if (out_bpp)
      *out_bpp = bpp;
   switch (bpp) {
   case 1:  return VK_FORMAT_R8_UINT;
   case 2:  return VK_FORMAT_R16_UINT;
   case 4:  return VK_FORMAT_R32_UINT;
   case 8:  return VK_FORMAT_R32G32_UINT;
   case 16: return VK_FORMAT_R32G32B32A32_UINT;
   default: return VK_FORMAT_R32_UINT;
   }
}

/* =========================================================================
 * Exact D3D12 Float/Integer Clear Conversion & Bit-Packing Helpers
 * ========================================================================= */
static inline float
clamp_unorm_f(float v)
{
   if (isnan(v) || v <= 0.0f) return 0.0f;
   if (v >= 1.0f) return 1.0f;
   return v;
}

static inline float
clamp_snorm_f(float v)
{
   if (isnan(v)) return 0.0f;
   if (v >= 1.0f) return 1.0f;
   if (v <= -1.0f) return -1.0f;
   return v;
}

static inline uint32_t
float_to_uint_clamped(float v, uint32_t max_val)
{
   if (isnan(v) || v <= 0.0f)
      return 0u;
   if (max_val == UINT32_MAX) {
      if (v >= 4294967296.0f) /* 2^32 */
         return UINT32_MAX;
      return (uint32_t)v;
   }
   if (v >= (float)max_val)
      return max_val;
   return (uint32_t)v;
}

static inline int32_t
float_to_sint_clamped(float v, int32_t min_val, int32_t max_val)
{
   if (isnan(v))
      return 0;
   if (max_val == INT32_MAX) {
      if (v >= 2147483648.0f) /* 2^31 */
         return INT32_MAX;
      if (v <= -2147483648.0f) /* -2^31 */
         return INT32_MIN;
      return (int32_t)v;
   }
   if (v >= (float)max_val)
      return max_val;
   if (v <= (float)min_val)
      return min_val;
   return (int32_t)v;
}

static uint16_t
f32_to_f16_d3d12(float v)
{
   uint32_t bits;
   memcpy(&bits, &v, 4);
   uint32_t sign = (bits >> 16) & 0x8000u;
   uint32_t exp = (bits >> 23) & 0xffu;
   uint32_t mant = bits & 0x7fffffu;

   if (exp == 255u) {
      if (mant != 0)
         return (uint16_t)(sign | 0x7e00u | (mant >> 13)); /* NaN */
      return (uint16_t)(sign | 0x7c00u); /* +/-Inf */
   }
   /* D3D12 spec: finite floats exceeding FP16 max (65504.0f) clamp to +/-0x7bff */
   int32_t e = (int32_t)exp - 127 + 15;
   if (e >= 31)
      return (uint16_t)(sign | 0x7bffu);
   if (e <= 0) {
      if (e < -10)
         return (uint16_t)sign;
      mant |= 0x800000u;
      uint32_t shift = (uint32_t)(14 - e);
      uint32_t round_bit = 1u << (shift - 1u);
      uint32_t m = mant >> shift;
      /* Round-to-nearest-even */
      uint32_t rem = mant & ((1u << shift) - 1u);
      if (rem > round_bit || (rem == round_bit && (m & 1u)))
         m++;
      return (uint16_t)(sign | m);
   }
   /* Normal FP16 with round-to-nearest-even, clamping overflow to 0x7bff */
   uint32_t m = mant >> 13;
   uint32_t rem = mant & 0x1fffu;
   if (rem > 0x1000u || (rem == 0x1000u && (m & 1u))) {
      m++;
      if (m >= 0x400u) {
         m = 0;
         e++;
         if (e >= 31)
            return (uint16_t)(sign | 0x7bffu);
      }
   }
   return (uint16_t)(sign | ((uint32_t)e << 10) | m);
}

static uint32_t
f32_to_ufloat_n_d3d12(float v, uint32_t mant_bits)
{
   uint32_t bits;
   memcpy(&bits, &v, 4);
   uint32_t exp = (bits >> 23) & 0xffu;
   uint32_t mant = bits & 0x7fffffu;
   uint32_t mant_mask = (1u << mant_bits) - 1u;
   uint32_t inf_val = 31u << mant_bits;
   uint32_t max_finite = (30u << mant_bits) | mant_mask;

   if (exp == 255u && mant != 0)
      return inf_val | (1u << (mant_bits - 1u)); /* NaN */
   if (bits & 0x80000000u)
      return 0u; /* Negative (including -Inf, -0) clamps to 0 */
   if (exp == 255u)
      return inf_val; /* +Inf */

   int32_t e = (int32_t)exp - 127 + 15;
   if (e >= 31)
      return max_finite;
   if (e <= 0) {
      if (e < -(int32_t)mant_bits)
         return 0u;
      mant |= 0x800000u;
      uint32_t shift = (uint32_t)(24 - mant_bits - e);
      uint32_t m = mant >> shift;
      uint32_t rem = mant & ((1u << shift) - 1u);
      uint32_t half = 1u << (shift - 1u);
      if (rem > half || (rem == half && (m & 1u)))
         m++;
      return m;
   }
   uint32_t shift = 23u - mant_bits;
   uint32_t m = mant >> shift;
   uint32_t rem = mant & ((1u << shift) - 1u);
   uint32_t half = 1u << (shift - 1u);
   if (rem > half || (rem == half && (m & 1u))) {
      m++;
      if (m > mant_mask) {
         m = 0;
         e++;
         if (e >= 31)
            return max_finite;
      }
   }
   return ((uint32_t)e << mant_bits) | m;
}

static uint32_t
f32_to_r9g9b9e5_d3d12(float r, float g, float b)
{
   /* Clamp negatives/NaN to 0 and overflow/+Inf to max representable (65408.0f) */
   const float kMax = 65408.0f;
   float c[3] = { r, g, b };
   for (int i = 0; i < 3; i++) {
      if (isnan(c[i]) || c[i] <= 0.0f)
         c[i] = 0.0f;
      else if (c[i] > kMax)
         c[i] = kMax;
   }
   float max_c = c[0];
   if (c[1] > max_c) max_c = c[1];
   if (c[2] > max_c) max_c = c[2];
   if (max_c == 0.0f)
      return 0u;

   int exp_shared = (int)floorf(log2f(max_c)) + 16;
   if (exp_shared < 0) exp_shared = 0;
   if (exp_shared > 31) exp_shared = 31;

   float denom = ldexpf(1.0f, exp_shared - 15 - 9);
   uint32_t max_m = (uint32_t)floorf(max_c / denom + 0.5f);
   if (max_m == 512u) {
      exp_shared++;
      if (exp_shared > 31) {
         exp_shared = 31;
      } else {
         denom *= 2.0f;
      }
   }
   uint32_t rm = (uint32_t)floorf(c[0] / denom + 0.5f);
   uint32_t gm = (uint32_t)floorf(c[1] / denom + 0.5f);
   uint32_t bm = (uint32_t)floorf(c[2] / denom + 0.5f);
   if (rm > 511u) rm = 511u;
   if (gm > 511u) gm = 511u;
   if (bm > 511u) bm = 511u;
   return rm | (gm << 9) | (bm << 18) | ((uint32_t)exp_shared << 27);
}

static inline uint32_t
f32_to_unorm_bits(float v, uint32_t bits)
{
   uint32_t maxv = (1u << bits) - 1u;
   return (uint32_t)floorf(clamp_unorm_f(v) * (float)maxv + 0.5f);
}

static inline uint32_t
f32_to_snorm_bits(float v, uint32_t bits)
{
   int32_t maxv = (1 << (bits - 1u)) - 1;
   float s = clamp_snorm_f(v) * (float)maxv;
   int32_t iv = (int32_t)(s >= 0.0f ? floorf(s + 0.5f) : ceilf(s - 0.5f));
   return (uint32_t)iv & ((1u << bits) - 1u);
}

void
aurora_d3d12_convert_rtv_clear_color(DXGI_FORMAT fmt,
                                     const float rgba[4],
                                     VkClearColorValue *out)
{
   memset(out, 0, sizeof(*out));
   if (!rgba)
      return;

   switch (fmt) {
   /* Unsigned integer RTVs */
   case DXGI_FORMAT_R32G32B32A32_UINT:
   case DXGI_FORMAT_R32G32_UINT:
   case DXGI_FORMAT_R32_UINT:
      for (int i = 0; i < 4; i++)
         out->uint32[i] = float_to_uint_clamped(rgba[i], UINT32_MAX);
      return;
   case DXGI_FORMAT_R16G16B16A16_UINT:
   case DXGI_FORMAT_R16G16_UINT:
   case DXGI_FORMAT_R16_UINT:
      for (int i = 0; i < 4; i++)
         out->uint32[i] = float_to_uint_clamped(rgba[i], 65535u);
      return;
   case DXGI_FORMAT_R8G8B8A8_UINT:
   case DXGI_FORMAT_R8G8_UINT:
   case DXGI_FORMAT_R8_UINT:
      for (int i = 0; i < 4; i++)
         out->uint32[i] = float_to_uint_clamped(rgba[i], 255u);
      return;
   case DXGI_FORMAT_R10G10B10A2_UINT:
      out->uint32[0] = float_to_uint_clamped(rgba[0], 1023u);
      out->uint32[1] = float_to_uint_clamped(rgba[1], 1023u);
      out->uint32[2] = float_to_uint_clamped(rgba[2], 1023u);
      out->uint32[3] = float_to_uint_clamped(rgba[3], 3u);
      return;

   /* Signed integer RTVs */
   case DXGI_FORMAT_R32G32B32A32_SINT:
   case DXGI_FORMAT_R32G32_SINT:
   case DXGI_FORMAT_R32_SINT:
      for (int i = 0; i < 4; i++)
         out->int32[i] = float_to_sint_clamped(rgba[i], INT32_MIN, INT32_MAX);
      return;
   case DXGI_FORMAT_R16G16B16A16_SINT:
   case DXGI_FORMAT_R16G16_SINT:
   case DXGI_FORMAT_R16_SINT:
      for (int i = 0; i < 4; i++)
         out->int32[i] = float_to_sint_clamped(rgba[i], -32768, 32767);
      return;
   case DXGI_FORMAT_R8G8B8A8_SINT:
   case DXGI_FORMAT_R8G8_SINT:
   case DXGI_FORMAT_R8_SINT:
      for (int i = 0; i < 4; i++)
         out->int32[i] = float_to_sint_clamped(rgba[i], -128, 127);
      return;

   /* FP16 RTVs: clamp finite overflow to +/-65504.0f while preserving +/-Inf */
   case DXGI_FORMAT_R16G16B16A16_FLOAT:
   case DXGI_FORMAT_R16G16_FLOAT:
   case DXGI_FORMAT_R16_FLOAT:
      for (int i = 0; i < 4; i++) {
         float v = rgba[i];
         if (!isnan(v) && !isinf(v)) {
            if (v > 65504.0f) v = 65504.0f;
            else if (v < -65504.0f) v = -65504.0f;
         }
         out->float32[i] = v;
      }
      return;

   /* R11G11B10_FLOAT: unsigned 11/11/10 floats; clamp negative to 0 and finite overflow */
   case DXGI_FORMAT_R11G11B10_FLOAT: {
      const float max_c[3] = { 65024.0f, 65024.0f, 64512.0f };
      for (int i = 0; i < 3; i++) {
         float v = rgba[i];
         if (!isnan(v)) {
            if (v < 0.0f) v = 0.0f;
            else if (!isinf(v) && v > max_c[i]) v = max_c[i];
         }
         out->float32[i] = v;
      }
      out->float32[3] = 1.0f;
      return;
   }

   /* R9G9B9E5_SHAREDEXP */
   case DXGI_FORMAT_R9G9B9E5_SHAREDEXP:
      for (int i = 0; i < 3; i++) {
         float v = rgba[i];
         if (isnan(v) || v <= 0.0f) v = 0.0f;
         else if (v > 65408.0f) v = 65408.0f;
         out->float32[i] = v;
      }
      out->float32[3] = 1.0f;
      return;

   /* A8_UNORM is backed by VK_FORMAT_R8_UNORM -> alpha channel goes in .r */
   case DXGI_FORMAT_A8_UNORM:
      out->float32[0] = clamp_unorm_f(rgba[3]);
      return;

   /* SNORM RTVs: NaN -> 0, clamp [-1, 1] */
   case DXGI_FORMAT_R16G16B16A16_SNORM:
   case DXGI_FORMAT_R16G16_SNORM:
   case DXGI_FORMAT_R16_SNORM:
   case DXGI_FORMAT_R8G8B8A8_SNORM:
   case DXGI_FORMAT_R8G8_SNORM:
   case DXGI_FORMAT_R8_SNORM:
      for (int i = 0; i < 4; i++)
         out->float32[i] = clamp_snorm_f(rgba[i]);
      return;

   /* UNORM / SRGB RTVs: NaN -> 0, clamp [0, 1] */
   case DXGI_FORMAT_R16G16B16A16_UNORM:
   case DXGI_FORMAT_R16G16_UNORM:
   case DXGI_FORMAT_R16_UNORM:
   case DXGI_FORMAT_R10G10B10A2_UNORM:
   case DXGI_FORMAT_R8G8B8A8_UNORM:
   case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB:
   case DXGI_FORMAT_B8G8R8A8_UNORM:
   case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB:
   case DXGI_FORMAT_B8G8R8X8_UNORM:
   case DXGI_FORMAT_B8G8R8X8_UNORM_SRGB:
   case DXGI_FORMAT_R8G8_UNORM:
   case DXGI_FORMAT_R8_UNORM:
   case DXGI_FORMAT_B5G6R5_UNORM:
   case DXGI_FORMAT_B5G5R5A1_UNORM:
   case DXGI_FORMAT_B4G4R4A4_UNORM:
      for (int i = 0; i < 4; i++)
         out->float32[i] = clamp_unorm_f(rgba[i]);
      return;

   default:
      memcpy(out->float32, rgba, 16);
      return;
   }
}

bool
aurora_d3d12_pack_uav_clear_bits(DXGI_FORMAT fmt, bool is_float,
                                 const void *values,
                                 uint32_t out_words[4],
                                 uint32_t *out_bpp,
                                 VkFormat *out_raw_vk)
{
   memset(out_words, 0, 16);
   uint32_t u[4] = { 0, 0, 0, 0 };
   float f[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
   if (values) {
      if (is_float)
         memcpy(f, values, 16);
      else
         memcpy(u, values, 16);
   }

   /* Unknown / typeless / raw buffer defaults to 32-bit R32_UINT / R32_FLOAT */
   if (fmt == DXGI_FORMAT_UNKNOWN || fmt == DXGI_FORMAT_R32_TYPELESS) {
      if (is_float)
         memcpy(&out_words[0], &f[0], 4);
      else
         out_words[0] = u[0];
      if (out_bpp) *out_bpp = 4;
      if (out_raw_vk) *out_raw_vk = VK_FORMAT_R32_UINT;
      return true;
   }

   uint32_t bpp = aurora_d3d12_format_bpp(fmt);
   if (out_bpp) *out_bpp = bpp;
   if (out_raw_vk) *out_raw_vk = aurora_d3d12_format_raw_uint_vk(fmt, NULL);

   if (!is_float) {
      /* ClearUnorderedAccessViewUint: raw low-order bits of each uint channel
       * are packed directly into the format's memory bitfields with NO
       * float/UNORM/SNORM conversion! */
      switch (fmt) {
      case DXGI_FORMAT_R32G32B32A32_TYPELESS:
      case DXGI_FORMAT_R32G32B32A32_FLOAT:
      case DXGI_FORMAT_R32G32B32A32_UINT:
      case DXGI_FORMAT_R32G32B32A32_SINT:
         out_words[0] = u[0]; out_words[1] = u[1];
         out_words[2] = u[2]; out_words[3] = u[3];
         return true;
      case DXGI_FORMAT_R32G32_TYPELESS:
      case DXGI_FORMAT_R32G32_FLOAT:
      case DXGI_FORMAT_R32G32_UINT:
      case DXGI_FORMAT_R32G32_SINT:
         out_words[0] = u[0]; out_words[1] = u[1];
         return true;
      case DXGI_FORMAT_R32_FLOAT:
      case DXGI_FORMAT_R32_UINT:
      case DXGI_FORMAT_R32_SINT:
         out_words[0] = u[0];
         return true;
      case DXGI_FORMAT_R16G16B16A16_TYPELESS:
      case DXGI_FORMAT_R16G16B16A16_FLOAT:
      case DXGI_FORMAT_R16G16B16A16_UNORM:
      case DXGI_FORMAT_R16G16B16A16_SNORM:
      case DXGI_FORMAT_R16G16B16A16_UINT:
      case DXGI_FORMAT_R16G16B16A16_SINT:
         out_words[0] = (u[0] & 0xffffu) | ((u[1] & 0xffffu) << 16);
         out_words[1] = (u[2] & 0xffffu) | ((u[3] & 0xffffu) << 16);
         return true;
      case DXGI_FORMAT_R16G16_TYPELESS:
      case DXGI_FORMAT_R16G16_FLOAT:
      case DXGI_FORMAT_R16G16_UNORM:
      case DXGI_FORMAT_R16G16_SNORM:
      case DXGI_FORMAT_R16G16_UINT:
      case DXGI_FORMAT_R16G16_SINT:
         out_words[0] = (u[0] & 0xffffu) | ((u[1] & 0xffffu) << 16);
         return true;
      case DXGI_FORMAT_R16_TYPELESS:
      case DXGI_FORMAT_R16_FLOAT:
      case DXGI_FORMAT_R16_UNORM:
      case DXGI_FORMAT_R16_SNORM:
      case DXGI_FORMAT_R16_UINT:
      case DXGI_FORMAT_R16_SINT:
         out_words[0] = u[0] & 0xffffu;
         return true;
      case DXGI_FORMAT_R8G8B8A8_TYPELESS:
      case DXGI_FORMAT_R8G8B8A8_UNORM:
      case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB:
      case DXGI_FORMAT_R8G8B8A8_SNORM:
      case DXGI_FORMAT_R8G8B8A8_UINT:
      case DXGI_FORMAT_R8G8B8A8_SINT:
         out_words[0] = (u[0] & 0xffu) | ((u[1] & 0xffu) << 8) |
                        ((u[2] & 0xffu) << 16) | ((u[3] & 0xffu) << 24);
         return true;
      case DXGI_FORMAT_B8G8R8A8_TYPELESS:
      case DXGI_FORMAT_B8G8R8A8_UNORM:
      case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB:
      case DXGI_FORMAT_B8G8R8X8_TYPELESS:
      case DXGI_FORMAT_B8G8R8X8_UNORM:
      case DXGI_FORMAT_B8G8R8X8_UNORM_SRGB:
         out_words[0] = (u[2] & 0xffu) | ((u[1] & 0xffu) << 8) |
                        ((u[0] & 0xffu) << 16) | ((u[3] & 0xffu) << 24);
         return true;
      case DXGI_FORMAT_R8G8_TYPELESS:
      case DXGI_FORMAT_R8G8_UNORM:
      case DXGI_FORMAT_R8G8_SNORM:
      case DXGI_FORMAT_R8G8_UINT:
      case DXGI_FORMAT_R8G8_SINT:
         out_words[0] = (u[0] & 0xffu) | ((u[1] & 0xffu) << 8);
         return true;
      case DXGI_FORMAT_R8_TYPELESS:
      case DXGI_FORMAT_R8_UNORM:
      case DXGI_FORMAT_R8_SNORM:
      case DXGI_FORMAT_R8_UINT:
      case DXGI_FORMAT_R8_SINT:
         out_words[0] = u[0] & 0xffu;
         return true;
      case DXGI_FORMAT_A8_UNORM:
         out_words[0] = u[3] & 0xffu;
         return true;
      case DXGI_FORMAT_R10G10B10A2_TYPELESS:
      case DXGI_FORMAT_R10G10B10A2_UNORM:
      case DXGI_FORMAT_R10G10B10A2_UINT:
         out_words[0] = (u[0] & 0x3ffu) | ((u[1] & 0x3ffu) << 10) |
                        ((u[2] & 0x3ffu) << 20) | ((u[3] & 0x3u) << 30);
         return true;
      case DXGI_FORMAT_R11G11B10_FLOAT:
         out_words[0] = (u[0] & 0x7ffu) | ((u[1] & 0x7ffu) << 11) |
                        ((u[2] & 0x3ffu) << 22);
         return true;
      case DXGI_FORMAT_R9G9B9E5_SHAREDEXP:
         out_words[0] = (u[0] & 0x1ffu) | ((u[1] & 0x1ffu) << 9) |
                        ((u[2] & 0x1ffu) << 18) | ((u[3] & 0x1fu) << 27);
         return true;
      case DXGI_FORMAT_B5G6R5_UNORM:
         out_words[0] = (u[2] & 0x1fu) | ((u[1] & 0x3fu) << 5) |
                        ((u[0] & 0x1fu) << 11);
         return true;
      case DXGI_FORMAT_B5G5R5A1_UNORM:
         out_words[0] = (u[2] & 0x1fu) | ((u[1] & 0x1fu) << 5) |
                        ((u[0] & 0x1fu) << 10) | ((u[3] & 0x1u) << 15);
         return true;
      case DXGI_FORMAT_B4G4R4A4_UNORM:
         out_words[0] = (u[2] & 0xfu) | ((u[1] & 0xfu) << 4) |
                        ((u[0] & 0xfu) << 8) | ((u[3] & 0xfu) << 12);
         return true;
      default:
         out_words[0] = u[0];
         return true;
      }
   }

   /* ClearUnorderedAccessViewFloat: convert float[4] according to format */
   switch (fmt) {
   case DXGI_FORMAT_R32G32B32A32_FLOAT:
      memcpy(out_words, f, 16);
      return true;
   case DXGI_FORMAT_R32G32_FLOAT:
      memcpy(out_words, f, 8);
      return true;
   case DXGI_FORMAT_R32_FLOAT:
      memcpy(out_words, f, 4);
      return true;
   case DXGI_FORMAT_R16G16B16A16_FLOAT:
      out_words[0] = (uint32_t)f32_to_f16_d3d12(f[0]) |
                     ((uint32_t)f32_to_f16_d3d12(f[1]) << 16);
      out_words[1] = (uint32_t)f32_to_f16_d3d12(f[2]) |
                     ((uint32_t)f32_to_f16_d3d12(f[3]) << 16);
      return true;
   case DXGI_FORMAT_R16G16_FLOAT:
      out_words[0] = (uint32_t)f32_to_f16_d3d12(f[0]) |
                     ((uint32_t)f32_to_f16_d3d12(f[1]) << 16);
      return true;
   case DXGI_FORMAT_R16_FLOAT:
      out_words[0] = (uint32_t)f32_to_f16_d3d12(f[0]);
      return true;
   case DXGI_FORMAT_R11G11B10_FLOAT:
      out_words[0] = f32_to_ufloat_n_d3d12(f[0], 6) |
                     (f32_to_ufloat_n_d3d12(f[1], 6) << 11) |
                     (f32_to_ufloat_n_d3d12(f[2], 5) << 22);
      return true;
   case DXGI_FORMAT_R9G9B9E5_SHAREDEXP:
      out_words[0] = f32_to_r9g9b9e5_d3d12(f[0], f[1], f[2]);
      return true;
   case DXGI_FORMAT_R16G16B16A16_UNORM:
      out_words[0] = f32_to_unorm_bits(f[0], 16) | (f32_to_unorm_bits(f[1], 16) << 16);
      out_words[1] = f32_to_unorm_bits(f[2], 16) | (f32_to_unorm_bits(f[3], 16) << 16);
      return true;
   case DXGI_FORMAT_R16G16_UNORM:
      out_words[0] = f32_to_unorm_bits(f[0], 16) | (f32_to_unorm_bits(f[1], 16) << 16);
      return true;
   case DXGI_FORMAT_R16_UNORM:
      out_words[0] = f32_to_unorm_bits(f[0], 16);
      return true;
   case DXGI_FORMAT_R16G16B16A16_SNORM:
      out_words[0] = f32_to_snorm_bits(f[0], 16) | (f32_to_snorm_bits(f[1], 16) << 16);
      out_words[1] = f32_to_snorm_bits(f[2], 16) | (f32_to_snorm_bits(f[3], 16) << 16);
      return true;
   case DXGI_FORMAT_R16G16_SNORM:
      out_words[0] = f32_to_snorm_bits(f[0], 16) | (f32_to_snorm_bits(f[1], 16) << 16);
      return true;
   case DXGI_FORMAT_R16_SNORM:
      out_words[0] = f32_to_snorm_bits(f[0], 16);
      return true;
   case DXGI_FORMAT_R8G8B8A8_UNORM:
      out_words[0] = f32_to_unorm_bits(f[0], 8) | (f32_to_unorm_bits(f[1], 8) << 8) |
                     (f32_to_unorm_bits(f[2], 8) << 16) | (f32_to_unorm_bits(f[3], 8) << 24);
      return true;
   case DXGI_FORMAT_B8G8R8A8_UNORM:
   case DXGI_FORMAT_B8G8R8X8_UNORM:
      out_words[0] = f32_to_unorm_bits(f[2], 8) | (f32_to_unorm_bits(f[1], 8) << 8) |
                     (f32_to_unorm_bits(f[0], 8) << 16) | (f32_to_unorm_bits(f[3], 8) << 24);
      return true;
   case DXGI_FORMAT_R8G8B8A8_SNORM:
      out_words[0] = f32_to_snorm_bits(f[0], 8) | (f32_to_snorm_bits(f[1], 8) << 8) |
                     (f32_to_snorm_bits(f[2], 8) << 16) | (f32_to_snorm_bits(f[3], 8) << 24);
      return true;
   case DXGI_FORMAT_R8G8_UNORM:
      out_words[0] = f32_to_unorm_bits(f[0], 8) | (f32_to_unorm_bits(f[1], 8) << 8);
      return true;
   case DXGI_FORMAT_R8G8_SNORM:
      out_words[0] = f32_to_snorm_bits(f[0], 8) | (f32_to_snorm_bits(f[1], 8) << 8);
      return true;
   case DXGI_FORMAT_R8_UNORM:
      out_words[0] = f32_to_unorm_bits(f[0], 8);
      return true;
   case DXGI_FORMAT_R8_SNORM:
      out_words[0] = f32_to_snorm_bits(f[0], 8);
      return true;
   case DXGI_FORMAT_A8_UNORM:
      out_words[0] = f32_to_unorm_bits(f[3], 8);
      return true;
   case DXGI_FORMAT_R10G10B10A2_UNORM:
      out_words[0] = f32_to_unorm_bits(f[0], 10) | (f32_to_unorm_bits(f[1], 10) << 10) |
                     (f32_to_unorm_bits(f[2], 10) << 20) | (f32_to_unorm_bits(f[3], 2) << 30);
      return true;
   case DXGI_FORMAT_B5G6R5_UNORM:
      out_words[0] = f32_to_unorm_bits(f[2], 5) | (f32_to_unorm_bits(f[1], 6) << 5) |
                     (f32_to_unorm_bits(f[0], 5) << 11);
      return true;
   case DXGI_FORMAT_B5G5R5A1_UNORM:
      out_words[0] = f32_to_unorm_bits(f[2], 5) | (f32_to_unorm_bits(f[1], 5) << 5) |
                     (f32_to_unorm_bits(f[0], 5) << 10) | (f32_to_unorm_bits(f[3], 1) << 15);
      return true;
   case DXGI_FORMAT_B4G4R4A4_UNORM:
      out_words[0] = f32_to_unorm_bits(f[2], 4) | (f32_to_unorm_bits(f[1], 4) << 4) |
                     (f32_to_unorm_bits(f[0], 4) << 8) | (f32_to_unorm_bits(f[3], 4) << 12);
      return true;
   default: {
      /* Integer formats cleared with ClearUAVFloat fall back to clamped int */
      VkClearColorValue cv;
      aurora_d3d12_convert_rtv_clear_color(fmt, f, &cv);
      return aurora_d3d12_pack_uav_clear_bits(fmt, false, cv.uint32,
                                              out_words, out_bpp, out_raw_vk);
   }
   }
}

void APIENTRY
aurora_d3d12_CheckFormatSupport(D3D12DDI_HDEVICE hDevice, DXGI_FORMAT Format,
                                UINT *pFormatSupport)
{
   (void)hDevice;
   if (!pFormatSupport)
      return;

   /* Strict D3D12 FL 11_0 / 12_1 format support matrix.
    * D3D12Core.dll validates every returned bit against its built-in legality
    * table during D3D12CreateDevice (e.g., no BLENDABLE on UINT/SINT, no
    * LOGIC_OP on FLOAT/SNORM/SRGB, no bits on TYPELESS or D* depth formats,
    * NOT_SUPPORTED only on R10G10B10_XR_BIAS_A2_UNORM). */
   const UINT kFloatRT =
      D3D12DDI_FORMAT_SUPPORT_SHADER_SAMPLE |
      D3D12DDI_FORMAT_SUPPORT_SHADER_GATHER |
      D3D12DDI_FORMAT_SUPPORT_RENDERTARGET |
      D3D12DDI_FORMAT_SUPPORT_BLENDABLE |
      D3D12DDI_FORMAT_SUPPORT_MULTISAMPLE_RENDERTARGET |
      D3D12DDI_FORMAT_SUPPORT_MULTISAMPLE_LOAD |
      D3D12DDI_FORMAT_SUPPORT_BUFFER |
      D3D12DDI_FORMAT_SUPPORT_VERTEX_BUFFER |
      D3D12DDI_FORMAT_SUPPORT_UAV_WRITES |
      D3D12DDI_FORMAT_SUPPORT_UAV_READS;

   const UINT kUnormRT = kFloatRT | D3D12DDI_FORMAT_SUPPORT_OUTPUT_MERGER_LOGIC_OP;

   const UINT kIntRT =
      D3D12DDI_FORMAT_SUPPORT_SHADER_GATHER |
      D3D12DDI_FORMAT_SUPPORT_RENDERTARGET |
      D3D12DDI_FORMAT_SUPPORT_MULTISAMPLE_RENDERTARGET |
      D3D12DDI_FORMAT_SUPPORT_MULTISAMPLE_LOAD |
      D3D12DDI_FORMAT_SUPPORT_BUFFER |
      D3D12DDI_FORMAT_SUPPORT_VERTEX_BUFFER |
      D3D12DDI_FORMAT_SUPPORT_UAV_WRITES |
      D3D12DDI_FORMAT_SUPPORT_UAV_READS |
      D3D12DDI_FORMAT_SUPPORT_OUTPUT_MERGER_LOGIC_OP;

   const UINT kSrgbRT =
      D3D12DDI_FORMAT_SUPPORT_SHADER_SAMPLE |
      D3D12DDI_FORMAT_SUPPORT_SHADER_GATHER |
      D3D12DDI_FORMAT_SUPPORT_RENDERTARGET |
      D3D12DDI_FORMAT_SUPPORT_BLENDABLE |
      D3D12DDI_FORMAT_SUPPORT_MULTISAMPLE_RENDERTARGET |
      D3D12DDI_FORMAT_SUPPORT_MULTISAMPLE_LOAD;

   const UINT kBlockComp =
      D3D12DDI_FORMAT_SUPPORT_SHADER_SAMPLE |
      D3D12DDI_FORMAT_SUPPORT_SHADER_GATHER;

   UINT s = 0;
   switch (Format) {
   case DXGI_FORMAT_R32G32B32A32_FLOAT:
   case DXGI_FORMAT_R16G16B16A16_SNORM:
   case DXGI_FORMAT_R32G32_FLOAT:
   case DXGI_FORMAT_R16G16_FLOAT:
   case DXGI_FORMAT_R16G16_SNORM:
   case DXGI_FORMAT_R32_FLOAT:
   case DXGI_FORMAT_R16_FLOAT:
   case DXGI_FORMAT_R16_SNORM:
   case DXGI_FORMAT_R8G8B8A8_SNORM:
   case DXGI_FORMAT_R8G8_SNORM:
   case DXGI_FORMAT_R8_SNORM:
   case DXGI_FORMAT_R11G11B10_FLOAT:
      s = kFloatRT;
      break;

   case DXGI_FORMAT_R16G16B16A16_FLOAT:
      s = kFloatRT | D3D12DDI_FORMAT_SUPPORT_DISPLAY;
      break;

   case DXGI_FORMAT_R16G16B16A16_UNORM:
   case DXGI_FORMAT_R16G16_UNORM:
   case DXGI_FORMAT_R8G8_UNORM:
   case DXGI_FORMAT_R16_UNORM:
   case DXGI_FORMAT_R8_UNORM:
      s = kUnormRT;
      break;

   case DXGI_FORMAT_R8G8B8A8_UNORM:
   case DXGI_FORMAT_B8G8R8A8_UNORM:
   case DXGI_FORMAT_R10G10B10A2_UNORM:
      s = kUnormRT | D3D12DDI_FORMAT_SUPPORT_DISPLAY;
      break;

   case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB:
   case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB:
   case DXGI_FORMAT_B8G8R8X8_UNORM_SRGB:
   case DXGI_FORMAT_B8G8R8X8_UNORM:
      s = kSrgbRT | D3D12DDI_FORMAT_SUPPORT_DISPLAY;
      break;

   case DXGI_FORMAT_R32G32B32A32_UINT:
   case DXGI_FORMAT_R32G32B32A32_SINT:
   case DXGI_FORMAT_R16G16B16A16_UINT:
   case DXGI_FORMAT_R16G16B16A16_SINT:
   case DXGI_FORMAT_R32G32_UINT:
   case DXGI_FORMAT_R32G32_SINT:
   case DXGI_FORMAT_R10G10B10A2_UINT:
   case DXGI_FORMAT_R8G8B8A8_UINT:
   case DXGI_FORMAT_R8G8B8A8_SINT:
   case DXGI_FORMAT_R16G16_UINT:
   case DXGI_FORMAT_R16G16_SINT:
   case DXGI_FORMAT_R32_UINT:
   case DXGI_FORMAT_R32_SINT:
   case DXGI_FORMAT_R8G8_UINT:
   case DXGI_FORMAT_R8G8_SINT:
   case DXGI_FORMAT_R16_UINT:
   case DXGI_FORMAT_R16_SINT:
   case DXGI_FORMAT_R8_UINT:
   case DXGI_FORMAT_R8_SINT:
      s = kIntRT;
      break;

   case DXGI_FORMAT_R32G32B32_FLOAT:
   case DXGI_FORMAT_R32G32B32_UINT:
   case DXGI_FORMAT_R32G32B32_SINT:
      s = D3D12DDI_FORMAT_SUPPORT_BUFFER |
          D3D12DDI_FORMAT_SUPPORT_VERTEX_BUFFER;
      break;

   /* A8_UNORM: sample + RT + blend + buffer (no MSAA, no VB, no UAV per D3D12Core legality) */
   case DXGI_FORMAT_A8_UNORM:
      s = D3D12DDI_FORMAT_SUPPORT_SHADER_SAMPLE |
          D3D12DDI_FORMAT_SUPPORT_SHADER_GATHER |
          D3D12DDI_FORMAT_SUPPORT_RENDERTARGET |
          D3D12DDI_FORMAT_SUPPORT_BLENDABLE |
          D3D12DDI_FORMAT_SUPPORT_BUFFER;
      break;

   case DXGI_FORMAT_B5G6R5_UNORM:
   case DXGI_FORMAT_B5G5R5A1_UNORM:
      s = D3D12DDI_FORMAT_SUPPORT_SHADER_SAMPLE |
          D3D12DDI_FORMAT_SUPPORT_SHADER_GATHER |
          D3D12DDI_FORMAT_SUPPORT_RENDERTARGET |
          D3D12DDI_FORMAT_SUPPORT_BLENDABLE |
          D3D12DDI_FORMAT_SUPPORT_DISPLAY;
      break;

   case DXGI_FORMAT_B4G4R4A4_UNORM:
      s = D3D12DDI_FORMAT_SUPPORT_SHADER_SAMPLE |
          D3D12DDI_FORMAT_SUPPORT_SHADER_GATHER |
          D3D12DDI_FORMAT_SUPPORT_RENDERTARGET |
          D3D12DDI_FORMAT_SUPPORT_BLENDABLE;
      break;

   case DXGI_FORMAT_R9G9B9E5_SHAREDEXP:
   case DXGI_FORMAT_BC1_UNORM:
   case DXGI_FORMAT_BC1_UNORM_SRGB:
   case DXGI_FORMAT_BC2_UNORM:
   case DXGI_FORMAT_BC2_UNORM_SRGB:
   case DXGI_FORMAT_BC3_UNORM:
   case DXGI_FORMAT_BC3_UNORM_SRGB:
   case DXGI_FORMAT_BC4_UNORM:
   case DXGI_FORMAT_BC4_SNORM:
   case DXGI_FORMAT_BC5_UNORM:
   case DXGI_FORMAT_BC5_SNORM:
   case DXGI_FORMAT_BC6H_UF16:
   case DXGI_FORMAT_BC6H_SF16:
   case DXGI_FORMAT_BC7_UNORM:
   case DXGI_FORMAT_BC7_UNORM_SRGB:
      s = kBlockComp;
      break;

   case DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS:
   case DXGI_FORMAT_R24_UNORM_X8_TYPELESS:
      s = D3D12DDI_FORMAT_SUPPORT_SHADER_SAMPLE |
          D3D12DDI_FORMAT_SUPPORT_SHADER_GATHER |
          D3D12DDI_FORMAT_SUPPORT_MULTISAMPLE_LOAD;
      break;

   case DXGI_FORMAT_X32_TYPELESS_G8X24_UINT:
   case DXGI_FORMAT_X24_TYPELESS_G8_UINT:
      s = D3D12DDI_FORMAT_SUPPORT_MULTISAMPLE_LOAD;
      break;

   case DXGI_FORMAT_R32G8X24_TYPELESS:
   case DXGI_FORMAT_D32_FLOAT_S8X24_UINT:
   case DXGI_FORMAT_R32_TYPELESS:
   case DXGI_FORMAT_D32_FLOAT:
   case DXGI_FORMAT_R24G8_TYPELESS:
   case DXGI_FORMAT_D24_UNORM_S8_UINT:
   case DXGI_FORMAT_R16_TYPELESS:
   case DXGI_FORMAT_D16_UNORM:
      s = D3D12DDI_FORMAT_SUPPORT_MULTISAMPLE_RENDERTARGET;
      break;

   case DXGI_FORMAT_R32G32B32A32_TYPELESS:
   case DXGI_FORMAT_R16G16B16A16_TYPELESS:
   case DXGI_FORMAT_R32G32_TYPELESS:
   case DXGI_FORMAT_R10G10B10A2_TYPELESS:
   case DXGI_FORMAT_R8G8B8A8_TYPELESS:
   case DXGI_FORMAT_R16G16_TYPELESS:
   case DXGI_FORMAT_R8G8_TYPELESS:
   case DXGI_FORMAT_R8_TYPELESS:
   case DXGI_FORMAT_B8G8R8A8_TYPELESS:
   case DXGI_FORMAT_B8G8R8X8_TYPELESS:
      s = D3D12DDI_FORMAT_SUPPORT_RENDERTARGET |
          D3D12DDI_FORMAT_SUPPORT_MULTISAMPLE_RENDERTARGET |
          D3D12DDI_FORMAT_SUPPORT_MULTISAMPLE_LOAD;
      break;

   case DXGI_FORMAT_NV12: {
      bool avd_ready = false, ave_ready = false;
      aurora_d3d12_video_probe_live_caps(&avd_ready, NULL, &ave_ready, NULL);
      s = D3D12DDI_FORMAT_SUPPORT_SHADER_SAMPLE;
      if (avd_ready)
         s |= D3D12DDI_FORMAT_SUPPORT_DECODER_OUTPUT;
      if (ave_ready)
         s |= D3D12DDI_FORMAT_SUPPORT_VIDEO_ENCODER;
      break;
   }

   case DXGI_FORMAT_P010: {
      bool avd_ready = false;
      aurora_d3d12_video_probe_live_caps(&avd_ready, NULL, NULL, NULL);
      s = D3D12DDI_FORMAT_SUPPORT_SHADER_SAMPLE;
      if (avd_ready)
         s |= D3D12DDI_FORMAT_SUPPORT_DECODER_OUTPUT;
      break;
   }

   case DXGI_FORMAT_R10G10B10_XR_BIAS_A2_UNORM:
      s = D3D12DDI_FORMAT_SUPPORT_NOT_SUPPORTED;
      break;

   default:
      s = 0;
      break;
   }

   *pFormatSupport = s;
}

void APIENTRY
aurora_d3d12_CheckMultisampleQualityLevels(
   D3D12DDI_HDEVICE hDevice, DXGI_FORMAT Format, UINT SampleCount,
   D3D12DDI_MULTISAMPLE_QUALITY_LEVEL_FLAGS Flags, UINT *pNumQualityLevels)
{
   (void)Flags;
   if (!pNumQualityLevels)
      return;
   if (SampleCount != 1u && SampleCount != 2u && SampleCount != 4u) {
      *pNumQualityLevels = 0;
      return;
   }
   UINT caps = 0;
   aurora_d3d12_CheckFormatSupport(hDevice, Format, &caps);
   if (caps & D3D12DDI_FORMAT_SUPPORT_NOT_SUPPORTED) {
      *pNumQualityLevels = 0;
      return;
   }
   if (SampleCount == 1u) {
      *pNumQualityLevels = (caps != 0u) ? 1u : 0u;
      return;
   }
   *pNumQualityLevels =
      (caps & D3D12DDI_FORMAT_SUPPORT_MULTISAMPLE_RENDERTARGET) ? 1u : 0u;
}

void
aurora_d3d12_tile_shape(D3D12DDI_RESOURCE_TYPE res_type,
                        DXGI_FORMAT fmt,
                        uint32_t sample_count,
                        uint32_t *out_w,
                        uint32_t *out_h,
                        uint32_t *out_d)
{
   uint32_t tw = 1u, th = 1u, td = 1u;

   if (res_type == D3D12DDI_RT_BUFFER) {
      tw = 65536u;
      th = 1u;
      td = 1u;
   } else {
      const bool bc = aurora_d3d12_format_is_compressed(fmt);
      const uint32_t bbytes = aurora_d3d12_format_block_bytes(fmt);
      if (res_type == D3D12DDI_RT_TEXTURE1D) {
         uint32_t bdim = bc ? 4u : 1u;
         uint32_t blocks = bbytes ? (65536u / bbytes) : 16384u;
         tw = blocks * bdim;
         th = 1u;
         td = 1u;
      } else if (res_type == D3D12DDI_RT_TEXTURE3D) {
         if (bc) {
            if (bbytes <= 8u) {
               tw = 128u; th = 64u; td = 16u;
            } else {
               tw = 64u; th = 64u; td = 16u;
            }
         } else {
            switch (bbytes) {
            case 1u:  tw = 64u; th = 32u; td = 32u; break;
            case 2u:  tw = 32u; th = 32u; td = 32u; break;
            case 4u:  tw = 32u; th = 32u; td = 16u; break;
            case 8u:  tw = 32u; th = 16u; td = 16u; break;
            case 16u: tw = 16u; th = 16u; td = 16u; break;
            default:  tw = 32u; th = 32u; td = 16u; break;
            }
         }
      } else {
         /* Standard D3D12 64 KiB 2D tile shapes */
         if (bc) {
            if (bbytes <= 8u) {
               tw = 512u; th = 256u; td = 1u;
            } else {
               tw = 256u; th = 256u; td = 1u;
            }
         } else {
            switch (bbytes) {
            case 1u:  tw = 256u; th = 256u; td = 1u; break;
            case 2u:  tw = 256u; th = 128u; td = 1u; break;
            case 4u:  tw = 128u; th = 128u; td = 1u; break;
            case 8u:  tw = 128u; th = 64u;  td = 1u; break;
            case 16u: tw = 64u;  th = 64u;  td = 1u; break;
            default:  tw = 128u; th = 128u; td = 1u; break;
            }
            /* MSAA divides tile texel dimensions per the D3D12 spec table. */
            if (sample_count >= 16u) {
               tw = tw > 4u ? (tw / 4u) : 1u;
               th = th > 4u ? (th / 4u) : 1u;
            } else if (sample_count >= 8u) {
               tw = tw > 4u ? (tw / 4u) : 1u;
               th = th > 2u ? (th / 2u) : 1u;
            } else if (sample_count >= 4u) {
               tw = tw > 2u ? (tw / 2u) : 1u;
               th = th > 2u ? (th / 2u) : 1u;
            } else if (sample_count >= 2u) {
               tw = tw > 2u ? (tw / 2u) : 1u;
            }
         }
      }
   }

   if (out_w) *out_w = tw;
   if (out_h) *out_h = th;
   if (out_d) *out_d = td;
}

void APIENTRY
aurora_d3d12_GetMipPacking(D3D12DDI_HDEVICE hDevice,
                           D3D12DDI_HRESOURCE hTiledResource,
                           UINT *pNumPackedMips,
                           UINT *pNumTilesForPackedMips)
{
   (void)hDevice;
   struct aurora_d3d12_resource *res =
      (struct aurora_d3d12_resource *)hTiledResource.pDrvPrivate;

   UINT num_packed = 0;
   UINT packed_tiles = 0;

   if (res && !res->is_buffer) {
      const uint32_t mips = res->desc.MipLevels ? res->desc.MipLevels : 1u;
      const uint32_t samples =
         res->desc.SampleDesc.Count ? res->desc.SampleDesc.Count : 1u;
      const bool is_3d = res->desc.ResourceType == D3D12DDI_RT_TEXTURE3D;
      const bool bc = aurora_d3d12_format_is_compressed(res->desc.Format);
      const uint32_t bbytes = aurora_d3d12_format_block_bytes(res->desc.Format);
      const uint32_t w0 = (uint32_t)(res->desc.Width ? res->desc.Width : 1u);
      const uint32_t h0 = res->desc.Height ? res->desc.Height : 1u;
      const uint32_t d0 = is_3d
         ? (res->desc.DepthOrArraySize ? res->desc.DepthOrArraySize : 1u)
         : 1u;

      uint32_t tw = 1u, th = 1u, td = 1u;
      aurora_d3d12_tile_shape(res->desc.ResourceType, res->desc.Format, samples,
                              &tw, &th, &td);

      uint32_t first_packed = mips;
      for (uint32_t m = 0; m < mips; m++) {
         uint32_t mw = w0 >> m; if (mw < 1u) mw = 1u;
         uint32_t mh = h0 >> m; if (mh < 1u) mh = 1u;
         uint32_t md = is_3d ? (d0 >> m) : 1u;
         if (md < 1u) md = 1u;
         if (mw < tw || mh < th || (is_3d && md < td)) {
            first_packed = m;
            break;
         }
      }

      if (first_packed < mips) {
         uint64_t packed_bytes = 0;
         for (uint32_t m = first_packed; m < mips; m++) {
            uint32_t mw = w0 >> m; if (mw < 1u) mw = 1u;
            uint32_t mh = h0 >> m; if (mh < 1u) mh = 1u;
            uint32_t md = is_3d ? (d0 >> m) : 1u;
            if (md < 1u) md = 1u;
            uint64_t bw = bc ? ((mw + 3u) / 4u) : mw;
            uint64_t bh = bc ? ((mh + 3u) / 4u) : mh;
            packed_bytes += bw * bh * md * (uint64_t)bbytes * samples;
         }
         num_packed = mips - first_packed;
         packed_tiles = (UINT)((packed_bytes + 65535u) / 65536u);
         if (packed_tiles == 0)
            packed_tiles = 1u;
      }
   }

   if (pNumPackedMips)
      *pNumPackedMips = num_packed;
   if (pNumTilesForPackedMips)
      *pNumTilesForPackedMips = packed_tiles;
}
