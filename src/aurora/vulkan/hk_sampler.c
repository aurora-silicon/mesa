/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */
#include "hk_sampler.h"
#include "hk_shader.h"

#include <math.h>

#include "hk_device.h"
#include "hk_descriptor_heap.h"
#include "hk_entrypoints.h"
#include "hk_instance.h"
#include "hk_image.h"
#include "hk_descriptor_set.h"
#include "hk_native_sampler.h"
#include "hk_nir_lower_sampler_minmax.h"
#include "hk_physical_device.h"

#include "vk_format.h"
#include "vk_sampler.h"

#include "util/format/u_format.h"
#include "util/u_atomic.h"

#include "aurora/genxml/agx_pack.h"

static inline uint32_t
translate_address_mode(VkSamplerAddressMode addr_mode)
{
#define MODE(VK, AGX_) [VK_SAMPLER_ADDRESS_MODE_##VK] = AGX_WRAP_##AGX_
   static const uint8_t translate[] = {
      MODE(REPEAT, REPEAT),
      MODE(MIRRORED_REPEAT, MIRRORED_REPEAT),
      MODE(CLAMP_TO_EDGE, CLAMP_TO_EDGE),
      MODE(CLAMP_TO_BORDER, CLAMP_TO_BORDER),
      MODE(MIRROR_CLAMP_TO_EDGE, MIRRORED_CLAMP_TO_EDGE),
   };
#undef MODE

   assert(addr_mode < ARRAY_SIZE(translate));
   return translate[addr_mode];
}

static uint32_t
translate_texsamp_compare_op(VkCompareOp op)
{
#define OP(VK, AGX_) [VK_COMPARE_OP_##VK] = AGX_COMPARE_FUNC_##AGX_
   static const uint8_t translate[] = {
      OP(NEVER, NEVER),
      OP(LESS, LESS),
      OP(EQUAL, EQUAL),
      OP(LESS_OR_EQUAL, LEQUAL),
      OP(GREATER, GREATER),
      OP(NOT_EQUAL, NOT_EQUAL),
      OP(GREATER_OR_EQUAL, GEQUAL),
      OP(ALWAYS, ALWAYS),
   };
#undef OP

   assert(op < ARRAY_SIZE(translate));
   return translate[op];
}

static enum agx_filter
translate_filter(VkFilter filter)
{
   static_assert((enum agx_filter)VK_FILTER_NEAREST == AGX_FILTER_NEAREST);
   static_assert((enum agx_filter)VK_FILTER_LINEAR == AGX_FILTER_LINEAR);

   return (enum agx_filter)filter;
}

static enum agx_mip_filter
translate_mipfilter(VkSamplerMipmapMode mode)
{
   switch (mode) {
   case VK_SAMPLER_MIPMAP_MODE_NEAREST:
      return AGX_MIP_FILTER_NEAREST;

   case VK_SAMPLER_MIPMAP_MODE_LINEAR:
      return AGX_MIP_FILTER_LINEAR;

   default:
      UNREACHABLE("Invalid filter");
   }
}

static bool
uses_border(const VkSamplerCreateInfo *info)
{
   return info->addressModeU == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER ||
          info->addressModeV == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER ||
          info->addressModeW == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
}

VkBorderColor
hk_fold_custom_border_color(enum agx_chip chip, bool scaled_sampling,
                            const VkSamplerCreateInfo *info)
{
   if (info->borderColor != VK_BORDER_COLOR_FLOAT_CUSTOM_EXT &&
       info->borderColor != VK_BORDER_COLOR_INT_CUSTOM_EXT)
      return vk_sampler_effective_border_color(info);

   const VkSamplerCustomBorderColorCreateInfoEXT *cbc_info =
      vk_find_struct_const(info->pNext,
                           SAMPLER_CUSTOM_BORDER_COLOR_CREATE_INFO_EXT);
   if (!cbc_info)
      return info->borderColor;

   const VkSamplerBorderColorComponentMappingCreateInfoEXT *swiz_info =
      vk_find_struct_const(
         info->pNext,
         SAMPLER_BORDER_COLOR_COMPONENT_MAPPING_CREATE_INFO_EXT);
   /* On chips without borderColorSwizzleFromImage, built-in hardware border
    * colors cannot apply VkSamplerBorderColorComponentMappingCreateInfoEXT.
    * Fail closed so custom-border software swizzling stays active. */
   if (!agx_chip_has_border_color_swizzle_from_image(chip) &&
       swiz_info != NULL)
      return info->borderColor;

   const uint32_t *u = cbc_info->customBorderColor.uint32;
   if (info->borderColor == VK_BORDER_COLOR_FLOAT_CUSTOM_EXT) {
      bool may_be_scaled = scaled_sampling;
      if (cbc_info->format != VK_FORMAT_UNDEFINED) {
         const enum pipe_format pf = hk_format_to_pipe_format(cbc_info->format);
         if (pf == PIPE_FORMAT_NONE || util_format_is_pure_integer(pf))
            return info->borderColor;
         may_be_scaled =
            scaled_sampling && hk_scaled_texture_format(pf) != PIPE_FORMAT_NONE;
      }

      /* Bit-exact match against IEEE-754 +0.0f and +1.0f; rejects -0.0f,
       * subnormals, and NaNs. */
      const uint32_t f0 = 0x00000000u;
      const uint32_t f1 = 0x3f800000u;
      if (u[0] == f0 && u[1] == f0 && u[2] == f0 && u[3] == f0)
         return VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
      if (!may_be_scaled) {
         if (u[0] == f0 && u[1] == f0 && u[2] == f0 && u[3] == f1)
            return VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK;
         if (u[0] == f1 && u[1] == f1 && u[2] == f1 && u[3] == f1)
            return VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;
      }

      /* Depth comparison compares Dref only against depth channel 0 (border R)
       * before component swizzle (Vulkan 16.3.6), and +0.0f / -0.0f compare
       * identically under every IEEE-754 comparison op. Fold single-channel
       * 0.0 / 1.0 shadow borders (e.g. D3D12 {1,0,0,0}) to built-in hardware
       * borders when border R is unswizzled. */
      if (info->compareEnable &&
          (swiz_info == NULL ||
           swiz_info->components.r == VK_COMPONENT_SWIZZLE_IDENTITY ||
           swiz_info->components.r == VK_COMPONENT_SWIZZLE_R)) {
         if (u[0] == f0 || u[0] == 0x80000000u)
            return VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
         if (!may_be_scaled && u[0] == f1)
            return VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;
      }
   } else {
      if (cbc_info->format != VK_FORMAT_UNDEFINED) {
         const enum pipe_format pf = hk_format_to_pipe_format(cbc_info->format);
         if (pf == PIPE_FORMAT_NONE ||
             (!util_format_is_pure_integer(pf) && !util_format_is_scaled(pf) &&
              !util_format_has_stencil(util_format_description(pf))))
            return info->borderColor;
      }

      if (u[0] == 0u && u[1] == 0u && u[2] == 0u && u[3] == 0u)
         return VK_BORDER_COLOR_INT_TRANSPARENT_BLACK;
      if (u[0] == 0u && u[1] == 0u && u[2] == 0u && u[3] == 1u)
         return VK_BORDER_COLOR_INT_OPAQUE_BLACK;
      if (u[0] == 1u && u[1] == 1u && u[2] == 1u && u[3] == 1u)
         return VK_BORDER_COLOR_INT_OPAQUE_WHITE;
   }

   return info->borderColor;
}

static enum agx_border_colour
is_border_color_custom(VkBorderColor color, bool workaround_rgba4,
                       bool int_border_custom)
{
   switch (color) {
   case VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK:
      /* We may need to workaround RGBA4 UNORM issues with opaque black. This
       * only affects float opaque black, there are no pure integer RGBA4
       * formats to worry about.
       */
      return workaround_rgba4;

   case VK_BORDER_COLOR_INT_OPAQUE_WHITE:
   case VK_BORDER_COLOR_INT_OPAQUE_BLACK:
      /* Native scaled views sample a normalized twin and rescale in the
       * shader; hardware opaque white would rescale to the format maximum
       * instead of integer 1
       * (pipeline.*.sampler.*.a2r10g10b10_uscaled_pack32.*clamp_to_border*),
       * so emulate integer borders like custom borders.
       */
      return int_border_custom;

   case VK_BORDER_COLOR_INT_CUSTOM_EXT:
   case VK_BORDER_COLOR_FLOAT_CUSTOM_EXT:
      return true;

   default:
      return false;
   }
}

/* Translate an American VkBorderColor into a Canadian agx_border_colour */
static enum agx_border_colour
translate_border_color(VkBorderColor color, bool custom_to_1,
                       bool workaround_rgba4, bool int_border_custom)
{
   if (is_border_color_custom(color, workaround_rgba4, int_border_custom)) {
      return custom_to_1 ? AGX_BORDER_COLOUR_OPAQUE_WHITE
                         : AGX_BORDER_COLOUR_TRANSPARENT_BLACK;
   }

   switch (color) {
   case VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK:
   case VK_BORDER_COLOR_INT_TRANSPARENT_BLACK:
      return AGX_BORDER_COLOUR_TRANSPARENT_BLACK;

   case VK_BORDER_COLOR_INT_OPAQUE_BLACK:
   case VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK:
      return AGX_BORDER_COLOUR_OPAQUE_BLACK;

   case VK_BORDER_COLOR_INT_OPAQUE_WHITE:
   case VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE:
      return AGX_BORDER_COLOUR_OPAQUE_WHITE;

   default:
      UNREACHABLE("invalid");
   }
}

static enum hk_sampler_reduction_mode
translate_reduction_mode(VkSamplerReductionMode mode)
{
   switch (mode) {
   case VK_SAMPLER_REDUCTION_MODE_WEIGHTED_AVERAGE:
      return HK_SAMPLER_REDUCTION_WEIGHTED_AVERAGE;
   case VK_SAMPLER_REDUCTION_MODE_MIN:
      return HK_SAMPLER_REDUCTION_MINIMUM;
   case VK_SAMPLER_REDUCTION_MODE_MAX:
      return HK_SAMPLER_REDUCTION_MAXIMUM;
   default:
      return (enum hk_sampler_reduction_mode)~0u;
   }
}

static uint32_t
translate_max_anisotropy(bool enable, float max_anisotropy)
{
   if (!enable)
      return 1;
   if (!isfinite(max_anisotropy) || max_anisotropy > 16.0f)
      return 0;
   if (max_anisotropy <= 1.0f)
      return 1;
   return util_next_power_of_two((unsigned)max_anisotropy);
}

static bool
pack_sampler(struct hk_physical_device *pdev,
             const struct VkSamplerCreateInfo *info, bool custom_to_1,
             bool workaround_rgba4, bool int_border_custom,
             VkSamplerReductionMode reduction_mode,
             struct hk_native_sampler_descriptor *out)
{
   const struct hk_native_sampler_state state = {
      .minimum_lod = info->minLod,
      .maximum_lod = info->maxLod,
      .lod_bias = info->mipLodBias,
      .maximum_anisotropy =
         translate_max_anisotropy(info->anisotropyEnable, info->maxAnisotropy),
      .magnify = translate_filter(info->magFilter),
      .minify = translate_filter(info->minFilter),
      .mip_filter =
         (info->mipmapMode == VK_SAMPLER_MIPMAP_MODE_NEAREST &&
          info->minLod == 0.0f && info->maxLod == 0.0f &&
          info->mipLodBias == 0.0f)
            ? AGX_MIP_FILTER_NONE
            : translate_mipfilter(info->mipmapMode),
      .wrap_s = translate_address_mode(info->addressModeU),
      .wrap_t = translate_address_mode(info->addressModeV),
      .wrap_r = translate_address_mode(info->addressModeW),
      .compare_func = info->compareEnable
                         ? translate_texsamp_compare_op(info->compareOp)
                         : AGX_COMPARE_FUNC_LEQUAL,
      .border_colour =
         uses_border(info)
            ? translate_border_color(info->borderColor, custom_to_1,
                                     workaround_rgba4, int_border_custom)
            : AGX_BORDER_COLOUR_TRANSPARENT_BLACK,
      .reduction_mode = translate_reduction_mode(reduction_mode),
      .pixel_coordinates = info->unnormalizedCoordinates,
      .compare_enable = info->compareEnable,
      .seamful_cube_maps =
         info->flags & VK_SAMPLER_CREATE_NON_SEAMLESS_CUBE_MAP_BIT_EXT,
   };

   /* A point sampler reads one texel, so min and max reduce to that texel. */
   struct hk_native_sampler_state point_state = state;
   if (info->magFilter == VK_FILTER_NEAREST &&
       info->minFilter == VK_FILTER_NEAREST &&
       info->mipmapMode == VK_SAMPLER_MIPMAP_MODE_NEAREST &&
       !info->anisotropyEnable && !info->compareEnable)
      point_state.reduction_mode = HK_SAMPLER_REDUCTION_WEIGHTED_AVERAGE;

   /* On Gen4/Gen4_HAL200, MIN/MAX reduction is emulated in NIR via
    * hk_nir_lower_sampler_minmax(); pack the hardware sampler word with
    * weighted average while preserving Gen5 native hardware reduction. */
   if ((point_state.reduction_mode == HK_SAMPLER_REDUCTION_MINIMUM ||
        point_state.reduction_mode == HK_SAMPLER_REDUCTION_MAXIMUM) &&
       !info->compareEnable &&
       !hk_chip_has_native_sampler_minmax(pdev->dev.chip))
      point_state.reduction_mode = HK_SAMPLER_REDUCTION_WEIGHTED_AVERAGE;

   return hk_pack_native_sampler(pdev->dev.chip, out, &point_state);
}

/* hk_pack_native_sampler() only reports success, so print the full sampler
 * state when the chip's packer refuses one. */
static VkResult
hk_sampler_pack_error(struct hk_device *dev, const VkSamplerCreateInfo *info,
                      VkSamplerReductionMode reduction, const char *which)
{
   return vk_errorf(
      dev, VK_ERROR_FEATURE_NOT_PRESENT,
      "%s cannot pack a sampler (%s): mag=%u min=%u mip=%u wrap=%u/%u/%u "
      "aniso=%u/%f lod=%f..%f bias=%f compare=%u/%u border=%u reduction=%u "
      "unnorm=%u flags=0x%x",
      agx_chip_name(dev->dev.chip), which, info->magFilter, info->minFilter,
      info->mipmapMode, info->addressModeU, info->addressModeV,
      info->addressModeW, info->anisotropyEnable, info->maxAnisotropy,
      info->minLod, info->maxLod, info->mipLodBias, info->compareEnable,
      info->compareOp, info->borderColor, reduction,
      info->unnormalizedCoordinates, info->flags);
}

/* A heap sampler at its captured index when the sampler replays
 * (VK_EXT_descriptor_buffer), else shared or new. */
static VkResult
hk_sampler_add(struct hk_device *dev, const struct hk_sampler_capture *replay,
               bool capture, unsigned plane, bool unbiased,
               const struct hk_native_sampler_descriptor *desc,
               struct hk_rc_sampler **out)
{
   if (replay) {
      const uint16_t index =
         unbiased ? replay->unbiased[plane] : replay->hw[plane];
      if (!index)
         return vk_error(dev, VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS);
      return hk_sampler_heap_add_at(dev, desc, index - 1, out);
   }
   if (capture)
      return hk_sampler_heap_add_capture(dev, desc, out);
   return hk_sampler_heap_add(dev, desc, out);
}

static bool
hk_sampler_info_copy_1to1_safe(const struct hk_physical_device *pdev,
                               const VkSamplerCreateInfo *info,
                               VkSamplerReductionMode reduction_mode,
                               bool d3d_nearest_mip)
{
   /* Evaluate strictly on the state encoded in the packed hardware sampler
    * descriptor so deduplicated heap entries agree across all VkSamplers that
    * share them. Software-side fields (Gen4 mipLodBias, emulated MIN/MAX
    * reduction, YCbCr) are checked directly on the bound descriptor by the
    * dual-store matcher.
    *
    * Anisotropy is safe for 1:1 fullscreen affine copies over >= 2x2 surfaces
    * because du/dx = 1/W, dv/dy = 1/H, du/dy = dv/dx = 0 yields an isotropic
    * 1:1 Jacobian (P_max = P_min = 1 -> N = 1, lambda = 0). */
   const bool hw_has_lod_bias =
      agx_chip_sampler_has_lod_bias(pdev->dev.chip);
   const bool hw_bias_ok =
      !hw_has_lod_bias ||
      info->mipLodBias == 0.0f ||
      (d3d_nearest_mip &&
       info->mipLodBias == HK_D3D_NEAREST_MIP_BIAS &&
       info->magFilter == info->minFilter);
   const bool point_reduction_noop =
      info->magFilter == VK_FILTER_NEAREST &&
      info->minFilter == VK_FILTER_NEAREST &&
      info->mipmapMode == VK_SAMPLER_MIPMAP_MODE_NEAREST &&
      !info->anisotropyEnable && !info->compareEnable;
   const bool hw_reduction_ok =
      !hk_chip_has_native_sampler_minmax(pdev->dev.chip) ||
      reduction_mode == VK_SAMPLER_REDUCTION_MODE_WEIGHTED_AVERAGE ||
      point_reduction_noop;

   return !info->compareEnable &&
          !info->unnormalizedCoordinates &&
          info->minLod <= 0.0f &&
          info->maxLod >= 0.0f &&
          hw_bias_ok &&
          hw_reduction_ok &&
          (info->magFilter == VK_FILTER_NEAREST ||
           info->magFilter == VK_FILTER_LINEAR) &&
          (info->minFilter == VK_FILTER_NEAREST ||
           info->minFilter == VK_FILTER_LINEAR) &&
          (!d3d_nearest_mip || info->mipLodBias == 0.0f ||
           info->magFilter == info->minFilter) &&
          ((info->magFilter == VK_FILTER_NEAREST &&
            info->minFilter == VK_FILTER_NEAREST) ||
           (info->addressModeU != VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER &&
            info->addressModeV != VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER));
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_CreateSampler(VkDevice device,
                 const VkSamplerCreateInfo *info /* pCreateInfo */,
                 const VkAllocationCallbacks *pAllocator, VkSampler *pSampler)
{
   VK_FROM_HANDLE(hk_device, dev, device);
   if (!info || !pSampler)
      return vk_error(dev, VK_ERROR_INITIALIZATION_FAILED);
   struct hk_physical_device *pdev = hk_device_physical(dev);
   struct hk_sampler *sampler;
   VkResult result;

   VkSamplerCreateInfo local_info;
   const float api_mip_lod_bias = info->mipLodBias;
   const bool d3d_nearest_mip =
      hk_physical_device_instance(pdev)->drirc.misc.d3d_nearest_mip &&
      info->mipmapMode == VK_SAMPLER_MIPMAP_MODE_NEAREST &&
      !info->unnormalizedCoordinates;
   const VkSamplerCustomBorderColorCreateInfoEXT *cbc_info =
      (info->borderColor == VK_BORDER_COLOR_FLOAT_CUSTOM_EXT ||
       info->borderColor == VK_BORDER_COLOR_INT_CUSTOM_EXT)
         ? vk_find_struct_const(info->pNext,
                                SAMPLER_CUSTOM_BORDER_COLOR_CREATE_INFO_EXT)
         : NULL;
   const VkFormat cbc_format =
      cbc_info ? cbc_info->format : VK_FORMAT_UNDEFINED;
   const VkBorderColor folded_border =
      hk_fold_custom_border_color(dev->dev.chip, pdev->scaled_sampling, info);
   if (d3d_nearest_mip || folded_border != info->borderColor) {
      local_info = *info;
      if (d3d_nearest_mip)
         local_info.mipLodBias += HK_D3D_NEAREST_MIP_BIAS;
      local_info.borderColor = folded_border;
      info = &local_info;
   }

   sampler = vk_sampler_create(&dev->vk, info, pAllocator, sizeof(*sampler));
   if (!sampler)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   const VkSamplerReductionMode reduction_mode = sampler->vk.reduction_mode;

   const VkOpaqueCaptureDescriptorDataCreateInfoEXT *replay_info =
      (info->flags & VK_SAMPLER_CREATE_DESCRIPTOR_BUFFER_CAPTURE_REPLAY_BIT_EXT)
         ? vk_find_struct_const(info->pNext,
                                OPAQUE_CAPTURE_DESCRIPTOR_DATA_CREATE_INFO_EXT)
         : NULL;
   struct hk_sampler_capture replay_data;
   if (replay_info) {
      if (!replay_info->opaqueCaptureDescriptorData) {
         hk_DestroySampler(device, hk_sampler_to_handle(sampler), pAllocator);
         return vk_error(dev, VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS);
      }
      memcpy(&replay_data, replay_info->opaqueCaptureDescriptorData,
             sizeof(replay_data));
   }
   const struct hk_sampler_capture *replay = replay_info ? &replay_data : NULL;
   const bool capture =
      info->flags & VK_SAMPLER_CREATE_DESCRIPTOR_BUFFER_CAPTURE_REPLAY_BIT_EXT;

   sampler->min_filter = info->minFilter;
   sampler->mag_filter = info->magFilter;
   sampler->mip_lod_bias = info->mipLodBias;
   /* With nearest-mip filtering and zero API bias, hk_d3d_nearest_mip's +1/64
    * moves explicit level 0 to +1/64. Under any sampler [minLod, maxLod] and
    * view minLod clamp, both clamp either to the same value or into [0, 1/64],
    * which always selects mip level 0. When magnification and minification
    * share one isotropic, normalized filter without YCbCr conversion
    * (including depth comparison and MIN/MAX reduction), sampling at 0 and
    * +1/64 is identical. */
   sampler->d3d_nearest_mip_noop_at_zero =
      d3d_nearest_mip && api_mip_lod_bias == 0.0f &&
      info->magFilter == info->minFilter &&
      translate_max_anisotropy(info->anisotropyEnable, info->maxAnisotropy) ==
         1 &&
      !info->unnormalizedCoordinates &&
      sampler->vk.ycbcr_conversion == NULL;
   if (sampler->vk.ycbcr_conversion) {
      sampler->ycbcr = sampler->vk.ycbcr_conversion->state;
      /* Packed 4:2:2 views on native AGX3 and M5 are backed by plain RGBA word
       * textures (see hk_image_view.c) and lowered via lower_ycbcr_explicit() /
       * lower_packed_ycbcr_center(), since nir_vk_lower_ycbcr_tex() skips
       * packed formats. Keep this internal lowering flag enabled regardless of
       * advertised CHROMA_RECONSTRUCTION_EXPLICIT format features.
       */
      if (agx_chip_has_packed_ycbcr(dev->dev.chip) &&
          hk_packed_ycbcr_bits(sampler->ycbcr.format))
         sampler->ycbcr.force_explicit_reconstruction = true;
      /* Explicit nearest chroma maps luma (i,j) to (i/2,j/2), independent
       * of chroma location. Linear reconstruction retains the offset. */
      if (sampler->ycbcr.force_explicit_reconstruction &&
          sampler->ycbcr.chroma_filter == VK_FILTER_NEAREST)
         sampler->ycbcr.chroma_reconstruction = false;
   }

   /* Hardware probe on M4 Pro (G16S/G17P) confirms native
    * AGX_BORDER_COLOUR_OPAQUE_BLACK still returns (1,0,0,0) on R4G4B4A4_UNORM
    * and (0,0,1,0) on B4G4R4A4_UNORM, so workaround_rgba4 stays required.
    * Native INT_OPAQUE_BLACK/WHITE returns exact integer borders on all
    * UINT/SINT formats, so int_border_custom is only needed when scaled image
    * formats are sampleable. */
   const bool is_native_agx3 = agx_chip_native_agx3(dev->dev.chip);
   bool workaround_rgba4 = dev->vk.enabled_features.customBorderColors ||
                           is_native_agx3;
   bool int_border_custom = pdev->scaled_sampling;
   /* Depth comparison is advertised only on depth formats (hk_image.c), never
    * on R4G4B4A4/B4G4R4A4, so comparison samplers can use native hardware
    * OPAQUE_BLACK directly without RGBA4 border emulation. */
   if (info->compareEnable)
      workaround_rgba4 = false;
   if (cbc_format != VK_FORMAT_UNDEFINED) {
      const enum pipe_format cbc_pf = hk_format_to_pipe_format(cbc_format);
      if (!hk_format_needs_opaque_black_emulation(cbc_pf))
         workaround_rgba4 = false;
      if (hk_scaled_texture_format(cbc_pf) == PIPE_FORMAT_NONE)
         int_border_custom = false;
   }
   const bool is_minmax_reduction =
      reduction_mode == VK_SAMPLER_REDUCTION_MODE_MIN ||
      reduction_mode == VK_SAMPLER_REDUCTION_MODE_MAX;
   const bool is_point_sampler =
      info->magFilter == VK_FILTER_NEAREST &&
      info->minFilter == VK_FILTER_NEAREST &&
      info->mipmapMode == VK_SAMPLER_MIPMAP_MODE_NEAREST &&
      !info->anisotropyEnable && !info->compareEnable;
   const bool needs_minmax_emu =
      is_minmax_reduction && !is_point_sampler &&
      !hk_chip_has_native_sampler_minmax(pdev->dev.chip);
   if (needs_minmax_emu) {
      sampler->minmax_flags =
         reduction_mode == VK_SAMPLER_REDUCTION_MODE_MIN
            ? HK_SAMPLER_REDUCTION_MODE_MIN
            : HK_SAMPLER_REDUCTION_MODE_MAX;
      if (!p_atomic_read(&pdev->minmax_emulation))
         p_atomic_set(&pdev->minmax_emulation, 1);
   }

   bool deferred_rgba4_border = false;
   /* Gen10 descriptors use the same alternate heap slots for deferred RGBA4
    * border emulation; Gen4 native AGX3 (G15) carries the alternate clamp-to-1
    * index in min_lod_fp16 so software lod_bias_fp16 stays intact. */
   const bool defer_gen10 =
      agx_chip_gen10_deferred_border_sampler(dev->dev.chip) &&
      workaround_rgba4 && !info->compareEnable && !HK_PERF(dev, NOBORDER);
   if ((is_native_agx3 || defer_gen10) && workaround_rgba4 &&
       uses_border(info) &&
       info->borderColor == VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK &&
       !capture && !replay && !sampler->vk.ycbcr_conversion &&
       !needs_minmax_emu) {
      p_atomic_xchg(&pdev->has_rgba4_border_sampler, 1);
      if (!p_atomic_read(&pdev->has_rgba4_image)) {
         deferred_rgba4_border = true;
         workaround_rgba4 = false;
      }
   }
   bool custom_border =
      uses_border(info) &&
      is_border_color_custom(info->borderColor, workaround_rgba4,
                             int_border_custom);

   /* Record that a genuinely emulated border sampler exists on this device so
    * scoped set checks and submit-time lazy-twin scans can stay O(1) zero
    * cost until needed. Publish before the sampler can reach a descriptor. */
   if (custom_border && !HK_PERF(dev, NOBORDER) &&
       !p_atomic_read(&pdev->border_emulation)) {
      p_atomic_set(&pdev->border_emulation, 1);
      hk_twin_prebuild_start(dev);
   }

   /* On Gen4 samplers and AGX3 hardware-bias samplers, software LOD-bias
    * lowering is deferred until a sampler with a non-zero (or NaN) mipLodBias
    * (after any d3d_nearest_mip adjustment above) exists. A sampler whose bias
    * is strictly hk_d3d_nearest_mip's +1/64 no-op at explicit level 0 only sets
    * HK_LOD_BIAS_EMU_NONZERO_ONLY so shaders whose only eligible ops are
    * txl(0.0) stay bias-free. On AGX3 hardware-bias samplers (HAL200/Gen5),
    * depth comparison ops always use the hardware sampler's native lod_bias
    * field (hk_lower_g17p_sampler_bias() skips tex->is_shadow), so comparison
    * samplers never trigger software LOD-bias emulation there. Publish before
    * the sampler can reach a descriptor so earlier shaders switch to biased
    * twins on bind/draw. */
   if (!(info->mipLodBias == 0.0f)) {
      uint32_t lod_bias_bit = 0;
      if (agx_chip_sampler_generation(pdev->dev.chip) ==
             AGX_SAMPLER_GENERATION_GEN4 ||
          (agx_chip_agx3_path(pdev->dev.chip) &&
           agx_chip_sampler_has_lod_bias(pdev->dev.chip) &&
           !info->compareEnable)) {
         lod_bias_bit = sampler->d3d_nearest_mip_noop_at_zero
                           ? HK_LOD_BIAS_EMU_NONZERO_ONLY
                           : HK_LOD_BIAS_EMU_ALL;
      }
      if (lod_bias_bit &&
          (p_atomic_read(&pdev->lod_bias_emulation) & lod_bias_bit) == 0) {
         const uint32_t prev =
            __atomic_fetch_or(&pdev->lod_bias_emulation, lod_bias_bit, __ATOMIC_RELEASE);
         if ((prev & lod_bias_bit) == 0)
            hk_lod_bias_emulation_remember(pdev);
      }
      if (lod_bias_bit)
         hk_twin_prebuild_start(dev);
   }

   /* Sanity check the noborder setting. There's no way to recover from it being
    * wrong but at least we can make noise to lint for errors in the driconf.
    */
   static bool warned_custom_border = false;
   if (HK_PERF(dev, NOBORDER) && custom_border && !warned_custom_border) {
      fprintf(stderr, "custom border colour used, but emulation is disabled\n");
      fprintf(stderr, "border %u\n", info->borderColor);
      fprintf(stderr, "unnorm %X\n", info->unnormalizedCoordinates);
      fprintf(stderr, "compare %X\n", info->compareEnable);
      fprintf(stderr, "value: %X, %X, %X, %X\n",
              sampler->vk.border_color_value.uint32[0],
              sampler->vk.border_color_value.uint32[1],
              sampler->vk.border_color_value.uint32[2],
              sampler->vk.border_color_value.uint32[3]);
      fprintf(stderr, "wraps: %X, %X, %X\n", info->addressModeU,
              info->addressModeV, info->addressModeW);
      warned_custom_border = true;
   }

   const bool is_agx2_desc =
      hk_descriptor_generation_is_agx2(
         agx_chip_descriptor_generation(pdev->dev.chip));
   VkSamplerCreateInfo minmax_point_info = *info;
   if (needs_minmax_emu) {
      minmax_point_info.magFilter = VK_FILTER_NEAREST;
      minmax_point_info.minFilter = VK_FILTER_NEAREST;
      minmax_point_info.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
      minmax_point_info.anisotropyEnable = VK_FALSE;
      minmax_point_info.maxAnisotropy = 1.0f;
      minmax_point_info.minLod = 0.0f;
      minmax_point_info.maxLod = VK_LOD_CLAMP_NONE;
      minmax_point_info.mipLodBias = 0.0f;
   }
   const VkSamplerCreateInfo *hw_info =
      (needs_minmax_emu && is_agx2_desc) ? &minmax_point_info : info;

   struct hk_native_sampler_descriptor samp;
   if (needs_minmax_emu && is_agx2_desc) {
      if (!pack_sampler(pdev, info, true, workaround_rgba4, int_border_custom,
                        reduction_mode, &samp)) {
         hk_DestroySampler(device, hk_sampler_to_handle(sampler), pAllocator);
         return hk_sampler_pack_error(dev, info, reduction_mode,
                                      "minmax original state");
      }
      memcpy(&sampler->minmax_orig_word, samp.opaque,
             sizeof(sampler->minmax_orig_word));
   }

   if (!pack_sampler(pdev, hw_info, true, workaround_rgba4, int_border_custom,
                     reduction_mode, &samp)) {
      hk_DestroySampler(device, hk_sampler_to_handle(sampler), pAllocator);
      return hk_sampler_pack_error(dev, hw_info, reduction_mode, "base plane");
   }

   /* Gen4 has no bias field, so shaders fetch it from the descriptor set.
    * G17P explicit-bias samples use the separate full-precision software
    * field, to avoid losing precision when the two biases cancel. */
   sampler->lod_bias_fp16 =
      agx_chip_sampler_generation(pdev->dev.chip) ==
            AGX_SAMPLER_GENERATION_GEN4
         ? _mesa_float_to_half(info->mipLodBias)
         : _mesa_float_to_half(0.0f);

   result = hk_sampler_add(dev, replay, capture, sampler->plane_count, false,
                           &samp, &sampler->planes[sampler->plane_count].hw);
   if (result != VK_SUCCESS) {
      hk_DestroySampler(device, hk_sampler_to_handle(sampler), pAllocator);
      return result;
   }

   sampler->plane_hw_copy_1to1_safe[sampler->plane_count] =
      hk_sampler_info_copy_1to1_safe(pdev, hw_info, reduction_mode,
                                     d3d_nearest_mip);
   sampler->plane_count++;

   /* In order to support CONVERSION_SEPARATE_RECONSTRUCTION_FILTER_BIT, we
    * need multiple sampler planes: at minimum we will need one for luminance
    * (the default), and one for chroma.  Each sampler plane needs its own
    * sampler table entry.  However, sampler table entries are very rare on
    * G13, and each plane would burn one of those. So we make sure to allocate
    * only the minimum amount that we actually need (i.e., either 1 or 2), and
    * then just copy the last sampler plane out as far as we need to fill the
    * number of image planes.
    */
   /* Packed conversion fetches raw words; chroma filtering runs in the
    * shader and does not consume a second sampler/descriptor plane. */
   if (sampler->vk.ycbcr_conversion &&
       !(agx_chip_has_packed_ycbcr(dev->dev.chip) &&
         hk_packed_ycbcr_bits(sampler->ycbcr.format))) {
      assert(!uses_border(info) &&
             "consequence of VUID-VkSamplerCreateInfo-addressModeU-01646");

      const VkFilter chroma_filter =
         sampler->vk.ycbcr_conversion->state.chroma_filter;
      if (info->magFilter != chroma_filter ||
          info->minFilter != chroma_filter) {
         VkSamplerCreateInfo plane2_info = *info;
         plane2_info.magFilter = chroma_filter;
         plane2_info.minFilter = chroma_filter;

         if (!pack_sampler(pdev, &plane2_info, false, workaround_rgba4,
                          int_border_custom, reduction_mode, &samp)) {
            hk_DestroySampler(device, hk_sampler_to_handle(sampler),
                              pAllocator);
            return hk_sampler_pack_error(dev, &plane2_info, reduction_mode,
                                         "chroma plane");
         }
         result = hk_sampler_add(dev, replay, capture, sampler->plane_count,
                                 false, &samp,
                                 &sampler->planes[sampler->plane_count].hw);

         if (result != VK_SUCCESS) {
            hk_DestroySampler(device, hk_sampler_to_handle(sampler),
                              pAllocator);
            return result;
         }

         sampler->plane_hw_copy_1to1_safe[sampler->plane_count] =
            hk_sampler_info_copy_1to1_safe(pdev, &plane2_info, reduction_mode,
                                           d3d_nearest_mip);
         sampler->plane_count++;
      }
   } else if (custom_border || deferred_rgba4_border) {
      /* If the sampler uses custom border colours, we need both clamp-to-1
       * and clamp-to-0 variants. We treat these as planes.
       * For a deferred G17P FLOAT_OPAQUE_BLACK sampler, planes[0] keeps
       * native OPAQUE_BLACK, planes[1] holds TRANSPARENT_BLACK, and
       * rgba4_clamp_1_hw holds OPAQUE_WHITE in case an RGBA4 view is created
       * later.
       */
      const bool border_rgba4 = workaround_rgba4 || deferred_rgba4_border;
      if (!pack_sampler(pdev, hw_info, false, border_rgba4, int_border_custom,
                        reduction_mode, &samp)) {
         hk_DestroySampler(device, hk_sampler_to_handle(sampler), pAllocator);
         return hk_sampler_pack_error(dev, hw_info, reduction_mode,
                                      "custom border clamp-to-0 plane");
      }
      result = hk_sampler_add(dev, replay, capture, sampler->plane_count,
                              false, &samp,
                              &sampler->planes[sampler->plane_count].hw);

      if (result != VK_SUCCESS) {
         hk_DestroySampler(device, hk_sampler_to_handle(sampler), pAllocator);
         return result;
      }

      sampler->plane_hw_copy_1to1_safe[sampler->plane_count] =
         hk_sampler_info_copy_1to1_safe(pdev, hw_info, reduction_mode,
                                        d3d_nearest_mip);
      sampler->plane_count++;

      if (deferred_rgba4_border) {
         if (!pack_sampler(pdev, info, true, true, int_border_custom,
                           reduction_mode, &samp)) {
            hk_DestroySampler(device, hk_sampler_to_handle(sampler),
                              pAllocator);
            return hk_sampler_pack_error(dev, info, reduction_mode,
                                         "deferred rgba4 clamp-to-1");
         }
         result = hk_sampler_heap_add(dev, &samp, &sampler->rgba4_clamp_1_hw);
         if (result != VK_SUCCESS) {
            hk_DestroySampler(device, hk_sampler_to_handle(sampler),
                              pAllocator);
            return result;
         }
         sampler->rgba4_hw_copy_1to1_safe =
            hk_sampler_info_copy_1to1_safe(pdev, info, reduction_mode,
                                           d3d_nearest_mip);
      }

      /* We also need to record the border.
       *
       * If there is a border colour component mapping, we need to swizzle with
       * it. Otherwise, we can assume there's nothing to do.
       */
      VkClearColorValue bc = sampler->vk.border_color_value;

      const VkSamplerBorderColorComponentMappingCreateInfoEXT *swiz_info =
         vk_find_struct_const(
            info->pNext,
            SAMPLER_BORDER_COLOR_COMPONENT_MAPPING_CREATE_INFO_EXT);

      /* Descriptor generation 9 applies the image view's component mapping
       * to the border when the descriptor is written or sampled (see
       * hk_border_swizzle_word()), and the mapping given here must match
       * the view's, so swizzling here as well would apply it twice. */
      if (swiz_info &&
          !agx_chip_has_border_color_swizzle_from_image(pdev->dev.chip)) {
         const bool is_int = vk_border_color_is_int(info->borderColor);
         bc = vk_swizzle_color_value(bc, swiz_info->components, is_int);
      }

      sampler->custom_border = bc;
      sampler->has_border = true;
      sampler->deferred_rgba4_border = deferred_rgba4_border;
      sampler->border_is_int = vk_border_color_is_int(info->borderColor);
   }

   if (needs_minmax_emu && !is_agx2_desc) {
      /* On Gen9 (G15/G16/G17P), planes[plane].hw holds the original sampler
       * state in the 32-byte sampler heap, while planes[plane].unbiased holds
       * the point-tap companion sampler used by hk_nir_lower_sampler_minmax(). */
      for (unsigned plane = 0; plane < sampler->plane_count; ++plane) {
         if (!pack_sampler(pdev, &minmax_point_info, plane == 0,
                           workaround_rgba4, int_border_custom,
                           reduction_mode, &samp)) {
            hk_DestroySampler(device, hk_sampler_to_handle(sampler), pAllocator);
            return hk_sampler_pack_error(dev, &minmax_point_info, reduction_mode,
                                         "minmax point-tap plane");
         }
         result = hk_sampler_add(dev, replay, capture, plane, true, &samp,
                                 &sampler->planes[plane].unbiased);
         if (result != VK_SUCCESS) {
            hk_DestroySampler(device, hk_sampler_to_handle(sampler), pAllocator);
            return result;
         }
         sampler->plane_unbiased_copy_1to1_safe[plane] =
            hk_sampler_info_copy_1to1_safe(pdev, &minmax_point_info,
                                           reduction_mode, d3d_nearest_mip);
      }
   } else if (agx_chip_sampler_has_lod_bias(pdev->dev.chip) &&
              info->mipLodBias != 0.0f) {
      VkSamplerCreateInfo unbiased_info = *info;
      unbiased_info.mipLodBias = 0.0f;

      for (unsigned plane = 0; plane < sampler->plane_count; ++plane) {
         if (plane && sampler->vk.ycbcr_conversion) {
            unbiased_info.minFilter = unbiased_info.magFilter =
               sampler->vk.ycbcr_conversion->state.chroma_filter;
         }

         const bool plane_rgba4 =
            workaround_rgba4 || (deferred_rgba4_border && plane == 1);
         if (!pack_sampler(pdev, &unbiased_info, plane == 0,
                           plane_rgba4, int_border_custom,
                           reduction_mode, &samp)) {
            hk_DestroySampler(device, hk_sampler_to_handle(sampler), pAllocator);
            return hk_sampler_pack_error(dev, &unbiased_info, reduction_mode,
                                         "unbiased plane");
         }

         result = hk_sampler_add(dev, replay, capture, plane, true, &samp,
                                 &sampler->planes[plane].unbiased);
         if (result != VK_SUCCESS) {
            hk_DestroySampler(device, hk_sampler_to_handle(sampler), pAllocator);
            return result;
         }
         sampler->plane_unbiased_copy_1to1_safe[plane] =
            hk_sampler_info_copy_1to1_safe(pdev, &unbiased_info, reduction_mode,
                                           d3d_nearest_mip);
      }

      if (deferred_rgba4_border) {
         if (!pack_sampler(pdev, &unbiased_info, true, true, int_border_custom,
                           reduction_mode, &samp)) {
            hk_DestroySampler(device, hk_sampler_to_handle(sampler),
                              pAllocator);
            return hk_sampler_pack_error(dev, &unbiased_info, reduction_mode,
                                         "deferred rgba4 unbiased clamp-to-1");
         }
         result = hk_sampler_heap_add(dev, &samp,
                                      &sampler->rgba4_clamp_1_unbiased);
         if (result != VK_SUCCESS) {
            hk_DestroySampler(device, hk_sampler_to_handle(sampler),
                              pAllocator);
            return result;
         }
         sampler->rgba4_unbiased_copy_1to1_safe =
            hk_sampler_info_copy_1to1_safe(pdev, &unbiased_info, reduction_mode,
                                           d3d_nearest_mip);
      }
   }

   *pSampler = hk_sampler_to_handle(sampler);

   sampler->copy_1to1_safe =
      api_mip_lod_bias == 0.0f &&
      sampler->vk.ycbcr_conversion == NULL &&
      reduction_mode == VK_SAMPLER_REDUCTION_MODE_WEIGHTED_AVERAGE &&
      !needs_minmax_emu &&
      hk_sampler_info_copy_1to1_safe(pdev, info, reduction_mode,
                                     d3d_nearest_mip);
   sampler->copy_1to1_safe_noted = true;
   for (uint8_t plane = 0; plane < sampler->plane_count; ++plane) {
      hk_sampler_heap_note_copy_1to1_safe(
         dev, sampler->planes[plane].hw,
         sampler->plane_hw_copy_1to1_safe[plane], +1);
      if (sampler->planes[plane].unbiased)
         hk_sampler_heap_note_copy_1to1_safe(
            dev, sampler->planes[plane].unbiased,
            sampler->plane_unbiased_copy_1to1_safe[plane], +1);
   }
   if (sampler->rgba4_clamp_1_hw)
      hk_sampler_heap_note_copy_1to1_safe(dev, sampler->rgba4_clamp_1_hw,
                                          sampler->rgba4_hw_copy_1to1_safe, +1);
   if (sampler->rgba4_clamp_1_unbiased)
      hk_sampler_heap_note_copy_1to1_safe(
         dev, sampler->rgba4_clamp_1_unbiased,
         sampler->rgba4_unbiased_copy_1to1_safe, +1);

   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
hk_DestroySampler(VkDevice device, VkSampler _sampler,
                  const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(hk_device, dev, device);
   VK_FROM_HANDLE(hk_sampler, sampler, _sampler);

   if (!sampler)
      return;

   if (sampler->copy_1to1_safe_noted) {
      for (uint8_t plane = 0; plane < sampler->plane_count; ++plane) {
         hk_sampler_heap_note_copy_1to1_safe(
            dev, sampler->planes[plane].hw,
            sampler->plane_hw_copy_1to1_safe[plane], -1);
         if (sampler->planes[plane].unbiased)
            hk_sampler_heap_note_copy_1to1_safe(
               dev, sampler->planes[plane].unbiased,
               sampler->plane_unbiased_copy_1to1_safe[plane], -1);
      }
      if (sampler->rgba4_clamp_1_hw)
         hk_sampler_heap_note_copy_1to1_safe(
            dev, sampler->rgba4_clamp_1_hw,
            sampler->rgba4_hw_copy_1to1_safe, -1);
      if (sampler->rgba4_clamp_1_unbiased)
         hk_sampler_heap_note_copy_1to1_safe(
            dev, sampler->rgba4_clamp_1_unbiased,
            sampler->rgba4_unbiased_copy_1to1_safe, -1);
   }

   for (uint8_t plane = 0; plane < sampler->plane_count; plane++) {
      hk_sampler_heap_remove(dev, sampler->planes[plane].hw);
      if (sampler->planes[plane].unbiased)
         hk_sampler_heap_remove(dev, sampler->planes[plane].unbiased);
   }
   if (sampler->rgba4_clamp_1_hw)
      hk_sampler_heap_remove(dev, sampler->rgba4_clamp_1_hw);
   if (sampler->rgba4_clamp_1_unbiased)
      hk_sampler_heap_remove(dev, sampler->rgba4_clamp_1_unbiased);

   vk_sampler_destroy(&dev->vk, pAllocator, &sampler->vk);
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_GetSamplerOpaqueCaptureDescriptorDataEXT(
   VkDevice device, const VkSamplerCaptureDescriptorDataInfoEXT *pInfo,
   void *pData)
{
   VK_FROM_HANDLE(hk_device, dev, device);
   if (!pInfo || !pData)
      return vk_error(dev, VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS);
   VK_FROM_HANDLE(hk_sampler, sampler, pInfo->sampler);
   if (!sampler)
      return vk_error(dev, VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS);

   struct hk_sampler_capture capture = {0};
   for (unsigned p = 0; p < sampler->plane_count; ++p) {
      if (sampler->planes[p].hw)
         capture.hw[p] = sampler->planes[p].hw->index + 1;
      if (sampler->planes[p].unbiased)
         capture.unbiased[p] = sampler->planes[p].unbiased->index + 1;
   }
   memcpy(pData, &capture, sizeof(capture));
   return VK_SUCCESS;
}

static inline uint16_t
hk_heap_sampler_encode_index(struct hk_device *dev, uint16_t heap_index)
{
   return heap_index + (agx_chip_agx3_path(dev->dev.chip) ? 0u : 28u);
}

static VkResult
hk_heap_sampler_add_slot(struct hk_device *dev,
                         const struct hk_native_sampler_descriptor *desc,
                         struct hk_embedded_sampler_refs *refs_out,
                         uint16_t *index_out)
{
   if (refs_out) {
      assert(refs_out->rc_count < ARRAY_SIZE(refs_out->rc));
      struct hk_rc_sampler *rc = NULL;
      VkResult result = hk_sampler_heap_add(dev, desc, &rc);
      if (result != VK_SUCCESS)
         return result;
      refs_out->rc[refs_out->rc_count++] = rc;
      *index_out = rc->index;
      return VK_SUCCESS;
   }
   return hk_sampler_heap_add_permanent(dev, desc, index_out);
}

void
hk_embedded_sampler_refs_finish(struct hk_device *dev,
                                struct hk_embedded_sampler_refs *refs)
{
   if (!dev || !refs)
      return;
   for (unsigned i = 0; i < refs->rc_count; ++i) {
      if (refs->rc[i])
         hk_sampler_heap_remove(dev, refs->rc[i]);
   }
   if (refs->owned_border_index && dev->custom_border_colors)
      hk_descriptor_table_remove(dev, dev->custom_border_colors,
                                 refs->owned_border_index);
   memset(refs, 0, sizeof(*refs));
}

static uint16_t
hk_heap_sampler_swizzle_flags(const VkComponentMapping *swizzle)
{
   const VkComponentSwizzle s[4] = {
      swizzle->r, swizzle->g, swizzle->b, swizzle->a,
   };
   uint16_t flags = HK_HEAP_SAMPLER_FLAG_HAS_SWIZZLE;
   for (unsigned c = 0; c < 4; ++c) {
      const unsigned code =
         s[c] == VK_COMPONENT_SWIZZLE_IDENTITY ? c
         : s[c] == VK_COMPONENT_SWIZZLE_ZERO   ? 4
         : s[c] == VK_COMPONENT_SWIZZLE_ONE    ? 5
                                               : s[c] - VK_COMPONENT_SWIZZLE_R;
      flags |= (uint16_t)(code << (3 * c));
   }
   return flags;
}

VkResult
hk_sampler_write_heap_descriptor_from_state(
   struct hk_device *dev, const struct vk_sampler_state *state,
   bool has_border_swizzle, bool has_inline_custom_border,
   unsigned max_planes, struct hk_heap_sampler_descriptor *out_descs,
   struct hk_embedded_sampler_refs *refs_out)
{
   assert(max_planes >= 1 && max_planes <= 2);
   if (refs_out)
      memset(refs_out, 0, sizeof(*refs_out));
   memset(out_descs, 0, max_planes * sizeof(*out_descs));

   struct hk_physical_device *pdev = hk_device_physical(dev);
   const float api_mip_lod_bias = state->mip_lod_bias;
   const bool d3d_nearest_mip =
      hk_physical_device_instance(pdev)->drirc.misc.d3d_nearest_mip &&
      state->mipmap_mode == VK_SAMPLER_MIPMAP_MODE_NEAREST &&
      !state->unnormalized_coordinates;

   VkSamplerCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
      .flags = state->flags,
      .magFilter = state->mag_filter,
      .minFilter = state->min_filter,
      .mipmapMode = state->mipmap_mode,
      .addressModeU = state->address_mode_u,
      .addressModeV = state->address_mode_v,
      .addressModeW = state->address_mode_w,
      .mipLodBias =
         api_mip_lod_bias + (d3d_nearest_mip ? HK_D3D_NEAREST_MIP_BIAS : 0.0f),
      .anisotropyEnable = state->anisotropy_enable,
      .maxAnisotropy = state->max_anisotropy,
      .compareEnable = state->compare_enable,
      .compareOp = state->compare_op,
      .minLod = state->min_lod,
      .maxLod = state->max_lod,
      .borderColor = state->border_color,
      .unnormalizedCoordinates = state->unnormalized_coordinates,
   };

   const bool uses_registered_border =
      vk_border_color_is_custom(state->border_color) &&
      state->border_color_index != MESA_VK_MAX_CUSTOM_BORDER_COLOR;

   /* Only fold inline custom borders (embedded samplers with
    * VkSamplerCustomBorderColorCreateInfoEXT and no registered index).
    * Registered custom border indices point into dev->custom_border_colors
    * and cannot be folded because the border value is stored in the table. */
   if (has_inline_custom_border && !uses_registered_border &&
       vk_border_color_is_custom(state->border_color)) {
      VkSamplerCustomBorderColorCreateInfoEXT cbc = {
         .sType = VK_STRUCTURE_TYPE_SAMPLER_CUSTOM_BORDER_COLOR_CREATE_INFO_EXT,
         .customBorderColor = state->border_color_value,
         .format = state->format,
      };
      VkSamplerBorderColorComponentMappingCreateInfoEXT swiz = {
         .sType =
            VK_STRUCTURE_TYPE_SAMPLER_BORDER_COLOR_COMPONENT_MAPPING_CREATE_INFO_EXT,
         .components = state->border_color_component_mapping,
         .srgb = state->image_view_is_srgb,
      };
      info.pNext = &cbc;
      if (has_border_swizzle)
         cbc.pNext = &swiz;
      info.borderColor =
         hk_fold_custom_border_color(dev->dev.chip, pdev->scaled_sampling, &info);
      info.pNext = NULL;
   }

   const VkSamplerReductionMode reduction_mode = state->reduction_mode;
   const bool d3d_nearest_mip_noop_at_zero =
      d3d_nearest_mip && api_mip_lod_bias == 0.0f &&
      info.magFilter == info.minFilter &&
      translate_max_anisotropy(info.anisotropyEnable, info.maxAnisotropy) ==
         1 &&
      !info.unnormalizedCoordinates && !state->has_ycbcr_conversion;

   const bool is_native_agx3 = agx_chip_native_agx3(dev->dev.chip);
   bool workaround_rgba4 =
      dev->vk.enabled_features.customBorderColors || is_native_agx3;
   bool int_border_custom = pdev->scaled_sampling;
   if (info.compareEnable)
      workaround_rgba4 = false;
   if (state->format != VK_FORMAT_UNDEFINED && !state->has_ycbcr_conversion) {
      const enum pipe_format cbc_pf = hk_format_to_pipe_format(state->format);
      if (!hk_format_needs_opaque_black_emulation(cbc_pf))
         workaround_rgba4 = false;
      if (hk_scaled_texture_format(cbc_pf) == PIPE_FORMAT_NONE)
         int_border_custom = false;
   }

   const bool is_minmax_reduction =
      reduction_mode == VK_SAMPLER_REDUCTION_MODE_MIN ||
      reduction_mode == VK_SAMPLER_REDUCTION_MODE_MAX;
   const bool is_point_sampler =
      info.magFilter == VK_FILTER_NEAREST &&
      info.minFilter == VK_FILTER_NEAREST &&
      info.mipmapMode == VK_SAMPLER_MIPMAP_MODE_NEAREST &&
      !info.anisotropyEnable && !info.compareEnable;
   const bool needs_minmax_emu =
      is_minmax_reduction && !is_point_sampler &&
      !hk_chip_has_native_sampler_minmax(pdev->dev.chip);
   const uint16_t minmax_flags =
      needs_minmax_emu
         ? (reduction_mode == VK_SAMPLER_REDUCTION_MODE_MIN
               ? HK_SAMPLER_REDUCTION_MODE_MIN
               : HK_SAMPLER_REDUCTION_MODE_MAX)
         : 0u;
   if (needs_minmax_emu) {
      if (!p_atomic_read(&pdev->minmax_emulation))
         p_atomic_set(&pdev->minmax_emulation, 1);
      if (!__atomic_exchange_n(&pdev->minmax_desc_buffer_used, 1u,
                               __ATOMIC_ACQ_REL)) {
         __atomic_fetch_add(&pdev->minmax_desc_update_gen, 1u,
                            __ATOMIC_ACQ_REL);
      }
   }

   bool deferred_rgba4_border = false;
   const bool defer_gen10 =
      agx_chip_gen10_deferred_border_sampler(dev->dev.chip) &&
      workaround_rgba4 && !info.compareEnable && !HK_PERF(dev, NOBORDER);
   if ((is_native_agx3 || defer_gen10) && workaround_rgba4 &&
       uses_border(&info) &&
       info.borderColor == VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK &&
       !state->has_ycbcr_conversion && !needs_minmax_emu) {
      p_atomic_xchg(&pdev->has_rgba4_border_sampler, 1);
      if (!p_atomic_read(&pdev->has_rgba4_image)) {
         deferred_rgba4_border = true;
         workaround_rgba4 = false;
      }
   }

   const bool custom_border =
      uses_border(&info) &&
      is_border_color_custom(info.borderColor, workaround_rgba4,
                             int_border_custom);
   const bool has_border = custom_border || deferred_rgba4_border;

   if (custom_border && !HK_PERF(dev, NOBORDER) &&
       !p_atomic_read(&pdev->border_emulation)) {
      p_atomic_set(&pdev->border_emulation, 1);
      hk_twin_prebuild_start(dev);
   }
   if (has_border) {
      const uint8_t bflags = deferred_rgba4_border
                                ? HK_BORDER_SAMPLER_DEFERRED_RGBA4
                                : HK_BORDER_SAMPLER_CUSTOM;
      const uint32_t prev = __atomic_fetch_or(&pdev->border_desc_buffer_used,
                                              bflags, __ATOMIC_ACQ_REL);
      if ((prev & bflags) != bflags) {
         __atomic_fetch_add(&pdev->border_desc_update_gen, 1u,
                            __ATOMIC_ACQ_REL);
      }
   }

   if (!(info.mipLodBias == 0.0f)) {
      uint32_t lod_bias_bit = 0;
      if (agx_chip_sampler_generation(pdev->dev.chip) ==
             AGX_SAMPLER_GENERATION_GEN4 ||
          (agx_chip_agx3_path(pdev->dev.chip) &&
           agx_chip_sampler_has_lod_bias(pdev->dev.chip) &&
           !info.compareEnable)) {
         lod_bias_bit = d3d_nearest_mip_noop_at_zero
                           ? HK_LOD_BIAS_EMU_NONZERO_ONLY
                           : HK_LOD_BIAS_EMU_ALL;
      }
      if (lod_bias_bit &&
          (p_atomic_read(&pdev->lod_bias_emulation) & lod_bias_bit) == 0) {
         const uint32_t prev = __atomic_fetch_or(&pdev->lod_bias_emulation,
                                                 lod_bias_bit,
                                                 __ATOMIC_RELEASE);
         if ((prev & lod_bias_bit) == 0)
            hk_lod_bias_emulation_remember(pdev);
      }
      if (lod_bias_bit)
         hk_twin_prebuild_start(dev);
   }

   const bool is_agx2_desc =
      hk_descriptor_generation_is_agx2(
         agx_chip_descriptor_generation(pdev->dev.chip));
   VkSamplerCreateInfo minmax_point_info = info;
   if (needs_minmax_emu) {
      minmax_point_info.magFilter = VK_FILTER_NEAREST;
      minmax_point_info.minFilter = VK_FILTER_NEAREST;
      minmax_point_info.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
      minmax_point_info.anisotropyEnable = VK_FALSE;
      minmax_point_info.maxAnisotropy = 1.0f;
      minmax_point_info.minLod = 0.0f;
      minmax_point_info.maxLod = VK_LOD_CLAMP_NONE;
      minmax_point_info.mipLodBias = 0.0f;
   }
   const VkSamplerCreateInfo *hw_info =
      (needs_minmax_emu && is_agx2_desc) ? &minmax_point_info : &info;

   struct hk_native_sampler_descriptor samp = {0};
   struct agx_sampler_packed orig_word = {0};
   if (needs_minmax_emu && is_agx2_desc) {
      if (!pack_sampler(pdev, &info, true, workaround_rgba4, int_border_custom,
                        reduction_mode, &samp)) {
         hk_embedded_sampler_refs_finish(dev, refs_out);
         return hk_sampler_pack_error(dev, &info, reduction_mode,
                                      "heap minmax original state");
      }
      memcpy(&orig_word, samp.opaque, sizeof(orig_word));
   }

   if (!pack_sampler(pdev, hw_info, true, workaround_rgba4, int_border_custom,
                     reduction_mode, &samp)) {
      hk_embedded_sampler_refs_finish(dev, refs_out);
      return hk_sampler_pack_error(dev, hw_info, reduction_mode,
                                   "heap base plane");
   }
   if (!(needs_minmax_emu && is_agx2_desc))
      memcpy(&orig_word, samp.opaque, sizeof(orig_word));

   uint16_t base_hw_idx = 0;
   VkResult result = hk_heap_sampler_add_slot(dev, &samp, refs_out, &base_hw_idx);
   if (result != VK_SUCCESS) {
      hk_embedded_sampler_refs_finish(dev, refs_out);
      return result;
   }

   const uint16_t lod_bias_fp16 =
      agx_chip_sampler_generation(pdev->dev.chip) == AGX_SAMPLER_GENERATION_GEN4
         ? _mesa_float_to_half(info.mipLodBias)
         : _mesa_float_to_half(0.0f);

   uint16_t flags = minmax_flags;
   if (has_border && has_border_swizzle &&
       !agx_chip_has_border_color_swizzle_from_image(pdev->dev.chip)) {
      flags |= hk_heap_sampler_swizzle_flags(
         &state->border_color_component_mapping);
   }

   struct hk_heap_sampler_descriptor d0 = {
      .sampler_index = hk_heap_sampler_encode_index(dev, base_hw_idx),
      .clamp_0_sampler_index_or_negative = -1,
      .unbiased_sampler_index = base_hw_idx,
      .unbiased_clamp_0_sampler_index = 0,
      .lod_bias = info.mipLodBias,
      .lod_bias_fp16 = lod_bias_fp16,
      .alt_clamp_1_sampler_index = 0,
      .flags = flags,
      .alt_unbiased_clamp_1_sampler_index = 0,
      .border_color_index = 0,
      .hw_word = orig_word,
   };

   uint16_t clamp0_hw_idx = 0;
   uint16_t alt_clamp1_hw_idx = 0;
   if (has_border) {
      const bool border_rgba4 = workaround_rgba4 || deferred_rgba4_border;
      if (!pack_sampler(pdev, hw_info, false, border_rgba4, int_border_custom,
                        reduction_mode, &samp)) {
         hk_embedded_sampler_refs_finish(dev, refs_out);
         return hk_sampler_pack_error(dev, hw_info, reduction_mode,
                                      "heap custom border clamp-to-0");
      }
      result = hk_heap_sampler_add_slot(dev, &samp, refs_out, &clamp0_hw_idx);
      if (result != VK_SUCCESS) {
         hk_embedded_sampler_refs_finish(dev, refs_out);
         return result;
      }

      if (deferred_rgba4_border) {
         if (!pack_sampler(pdev, &info, true, true, int_border_custom,
                           reduction_mode, &samp)) {
            hk_embedded_sampler_refs_finish(dev, refs_out);
            return hk_sampler_pack_error(dev, &info, reduction_mode,
                                         "heap deferred rgba4 clamp-to-1");
         }
         result = hk_heap_sampler_add_slot(dev, &samp, refs_out,
                                           &alt_clamp1_hw_idx);
         if (result != VK_SUCCESS) {
            hk_embedded_sampler_refs_finish(dev, refs_out);
            return result;
         }
         d0.alt_clamp_1_sampler_index =
            hk_heap_sampler_encode_index(dev, alt_clamp1_hw_idx);
         d0.alt_unbiased_clamp_1_sampler_index = alt_clamp1_hw_idx;
      }

      const bool border_is_int = vk_border_color_is_int(info.borderColor);
      d0.clamp_0_sampler_index_or_negative =
         (int16_t)(hk_heap_sampler_encode_index(dev, clamp0_hw_idx) |
                   (border_is_int ? HK_BORDER_IS_INT_BIT : 0) |
                   (deferred_rgba4_border ? HK_BORDER_CLAMP_1_ALT_BIT : 0));
      d0.unbiased_clamp_0_sampler_index = clamp0_hw_idx;

      if (uses_registered_border) {
         d0.border_color_index =
            state->border_color_index + HK_BORDER_COLOR_IDX_APP_BASE;
      } else if (vk_border_color_is_custom(info.borderColor)) {
         /* Inline custom border color on an embedded sampler: allocate an
          * owned slot in dev->custom_border_colors (freed with the shader). */
         VkClearColorValue bc = state->border_color_value;
         if (has_border_swizzle &&
             !agx_chip_has_border_color_swizzle_from_image(pdev->dev.chip)) {
            bc = vk_swizzle_color_value(
               bc, state->border_color_component_mapping, border_is_int);
            /* Already pre-swizzled into the table entry. */
            d0.flags &= ~(HK_HEAP_SAMPLER_FLAG_HAS_SWIZZLE | 0x0fffu);
         }
         uint32_t table_idx = 0;
         if (!dev->custom_border_colors) {
            hk_embedded_sampler_refs_finish(dev, refs_out);
            return vk_error(dev, VK_ERROR_FEATURE_NOT_PRESENT);
         }
         result = hk_descriptor_table_add(dev, dev->custom_border_colors,
                                          bc.uint32, sizeof(bc), &table_idx);
         if (result != VK_SUCCESS) {
            hk_embedded_sampler_refs_finish(dev, refs_out);
            return result;
         }
         if (refs_out)
            refs_out->owned_border_index = table_idx;
         d0.border_color_index = table_idx;
      } else if (info.borderColor == VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK) {
         d0.border_color_index = HK_BORDER_COLOR_IDX_FLOAT_OPAQUE_BLACK;
      } else if (info.borderColor == VK_BORDER_COLOR_INT_OPAQUE_BLACK) {
         d0.border_color_index = HK_BORDER_COLOR_IDX_INT_OPAQUE_BLACK;
      } else if (info.borderColor == VK_BORDER_COLOR_INT_OPAQUE_WHITE) {
         d0.border_color_index = HK_BORDER_COLOR_IDX_INT_OPAQUE_WHITE;
      }
   }

   if (needs_minmax_emu && !is_agx2_desc) {
      if (!pack_sampler(pdev, &minmax_point_info, true, workaround_rgba4,
                        int_border_custom, reduction_mode, &samp)) {
         hk_embedded_sampler_refs_finish(dev, refs_out);
         return hk_sampler_pack_error(dev, &minmax_point_info, reduction_mode,
                                      "heap minmax point-tap plane 0");
      }
      uint16_t pt0 = 0;
      result = hk_heap_sampler_add_slot(dev, &samp, refs_out, &pt0);
      if (result != VK_SUCCESS) {
         hk_embedded_sampler_refs_finish(dev, refs_out);
         return result;
      }
      d0.unbiased_sampler_index = pt0;

      if (has_border) {
         if (!pack_sampler(pdev, &minmax_point_info, false, workaround_rgba4,
                           int_border_custom, reduction_mode, &samp)) {
            hk_embedded_sampler_refs_finish(dev, refs_out);
            return hk_sampler_pack_error(dev, &minmax_point_info,
                                         reduction_mode,
                                         "heap minmax point-tap plane 1");
         }
         uint16_t pt1 = 0;
         result = hk_heap_sampler_add_slot(dev, &samp, refs_out, &pt1);
         if (result != VK_SUCCESS) {
            hk_embedded_sampler_refs_finish(dev, refs_out);
            return result;
         }
         d0.unbiased_clamp_0_sampler_index = pt1;
      }
   } else if (agx_chip_sampler_has_lod_bias(pdev->dev.chip) &&
              info.mipLodBias != 0.0f) {
      VkSamplerCreateInfo unbiased_info = info;
      unbiased_info.mipLodBias = 0.0f;

      if (!pack_sampler(pdev, &unbiased_info, true, workaround_rgba4,
                        int_border_custom, reduction_mode, &samp)) {
         hk_embedded_sampler_refs_finish(dev, refs_out);
         return hk_sampler_pack_error(dev, &unbiased_info, reduction_mode,
                                      "heap unbiased plane 0");
      }
      uint16_t ub0 = 0;
      result = hk_heap_sampler_add_slot(dev, &samp, refs_out, &ub0);
      if (result != VK_SUCCESS) {
         hk_embedded_sampler_refs_finish(dev, refs_out);
         return result;
      }
      d0.unbiased_sampler_index = ub0;

      if (has_border) {
         const bool border_rgba4 = workaround_rgba4 || deferred_rgba4_border;
         if (!pack_sampler(pdev, &unbiased_info, false, border_rgba4,
                           int_border_custom, reduction_mode, &samp)) {
            hk_embedded_sampler_refs_finish(dev, refs_out);
            return hk_sampler_pack_error(dev, &unbiased_info, reduction_mode,
                                         "heap unbiased clamp-to-0");
         }
         uint16_t ub1 = 0;
         result = hk_heap_sampler_add_slot(dev, &samp, refs_out, &ub1);
         if (result != VK_SUCCESS) {
            hk_embedded_sampler_refs_finish(dev, refs_out);
            return result;
         }
         d0.unbiased_clamp_0_sampler_index = ub1;

         if (deferred_rgba4_border) {
            if (!pack_sampler(pdev, &unbiased_info, true, true,
                              int_border_custom, reduction_mode, &samp)) {
               hk_embedded_sampler_refs_finish(dev, refs_out);
               return hk_sampler_pack_error(
                  dev, &unbiased_info, reduction_mode,
                  "heap deferred rgba4 unbiased clamp-to-1");
            }
            uint16_t ub_alt = 0;
            result = hk_heap_sampler_add_slot(dev, &samp, refs_out, &ub_alt);
            if (result != VK_SUCCESS) {
               hk_embedded_sampler_refs_finish(dev, refs_out);
               return result;
            }
            d0.alt_unbiased_clamp_1_sampler_index = ub_alt;
         }
      }
   }

   out_descs[0] = d0;

   /* Optional second plane for embedded YCbCr samplers with a distinct chroma
    * reconstruction filter; otherwise mirror plane 0 into slot 1 so shaders
    * can index (plane > 0 ? 1 : 0) unconditionally. */
   if (max_planes > 1) {
      out_descs[1] = d0;
      if (state->has_ycbcr_conversion &&
          !(agx_chip_has_packed_ycbcr(dev->dev.chip) &&
            hk_packed_ycbcr_bits(state->ycbcr_conversion.format))) {
         const VkFilter chroma_filter = state->ycbcr_conversion.chroma_filter;
         if (info.magFilter != chroma_filter ||
             info.minFilter != chroma_filter) {
            VkSamplerCreateInfo plane2_info = info;
            plane2_info.magFilter = chroma_filter;
            plane2_info.minFilter = chroma_filter;

            if (!pack_sampler(pdev, &plane2_info, false, workaround_rgba4,
                              int_border_custom, reduction_mode, &samp)) {
               hk_embedded_sampler_refs_finish(dev, refs_out);
               return hk_sampler_pack_error(dev, &plane2_info, reduction_mode,
                                            "heap chroma plane");
            }
            uint16_t chroma_idx = 0;
            result =
               hk_heap_sampler_add_slot(dev, &samp, refs_out, &chroma_idx);
            if (result != VK_SUCCESS) {
               hk_embedded_sampler_refs_finish(dev, refs_out);
               return result;
            }
            out_descs[1].sampler_index =
               hk_heap_sampler_encode_index(dev, chroma_idx);
            out_descs[1].unbiased_sampler_index = chroma_idx;
            memcpy(&out_descs[1].hw_word, samp.opaque,
                   sizeof(out_descs[1].hw_word));

            if (agx_chip_sampler_has_lod_bias(pdev->dev.chip) &&
                plane2_info.mipLodBias != 0.0f) {
               VkSamplerCreateInfo ub_plane2 = plane2_info;
               ub_plane2.mipLodBias = 0.0f;
               if (!pack_sampler(pdev, &ub_plane2, false, workaround_rgba4,
                                 int_border_custom, reduction_mode, &samp)) {
                  hk_embedded_sampler_refs_finish(dev, refs_out);
                  return hk_sampler_pack_error(dev, &ub_plane2, reduction_mode,
                                               "heap unbiased chroma plane");
               }
               uint16_t ub_chroma = 0;
               result =
                  hk_heap_sampler_add_slot(dev, &samp, refs_out, &ub_chroma);
               if (result != VK_SUCCESS) {
                  hk_embedded_sampler_refs_finish(dev, refs_out);
                  return result;
               }
               out_descs[1].unbiased_sampler_index = ub_chroma;
            }
         }
      }
   }

   return VK_SUCCESS;
}

VkResult
hk_sampler_write_heap_descriptor(struct hk_device *dev,
                                 const VkSamplerCreateInfo *info,
                                 struct hk_heap_sampler_descriptor *out)
{
   struct vk_sampler_state state;
   vk_sampler_state_init(&state, info);

   const bool has_border_swizzle =
      vk_find_struct_const(
         info->pNext,
         SAMPLER_BORDER_COLOR_COMPONENT_MAPPING_CREATE_INFO_EXT) != NULL;
   const bool has_inline_custom_border =
      vk_find_struct_const(
         info->pNext, SAMPLER_CUSTOM_BORDER_COLOR_CREATE_INFO_EXT) != NULL;

   return hk_sampler_write_heap_descriptor_from_state(
      dev, &state, has_border_swizzle, has_inline_custom_border, 1, out, NULL);
}
