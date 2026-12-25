/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_image.h"
#include "hk_instance.h"
#include "hk_native_sampler.h"
#include "hk_physical_device.h"
#include "hk_sampler.h"
#include "vk_alloc.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#undef NDEBUG
#include <assert.h>

static struct hk_native_sampler_descriptor packed[4];
static struct hk_rc_sampler entries[4];
static unsigned packed_count;

__typeof__(hk_sampler_heap_add) __wrap_hk_sampler_heap_add;
VkResult
__wrap_hk_sampler_heap_add(struct hk_device *dev,
                           const struct hk_native_sampler_descriptor *desc,
                           struct hk_rc_sampler **out)
{
   assert(packed_count < ARRAY_SIZE(packed));
   packed[packed_count] = *desc;
   entries[packed_count].index = packed_count + 1;
   memcpy(&entries[packed_count].key, desc->opaque,
          sizeof(entries[packed_count].key));
   *out = &entries[packed_count];
   packed_count++;
   return VK_SUCCESS;
}

__typeof__(hk_sampler_heap_remove) __wrap_hk_sampler_heap_remove;
void
__wrap_hk_sampler_heap_remove(struct hk_device *dev, struct hk_rc_sampler *rc)
{
   assert(rc >= &entries[0] && rc < &entries[ARRAY_SIZE(entries)]);
}

static VkFilterCubicImageViewImageFormatPropertiesEXT
query_cubic(struct hk_physical_device *pdev, VkFormat format, VkImageType type,
            VkImageTiling tiling, VkImageUsageFlags usage,
            VkImageCreateFlags flags, bool with_view_info,
            VkImageViewType view_type, VkResult *out_res)
{
   VkPhysicalDeviceImageViewImageFormatInfoEXT view_info = {
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_VIEW_IMAGE_FORMAT_INFO_EXT,
      .imageViewType = view_type,
   };
   VkPhysicalDeviceImageFormatInfo2 info = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2,
      .pNext = with_view_info ? &view_info : NULL,
      .format = format,
      .type = type,
      .tiling = tiling,
      .usage = usage,
      .flags = flags,
   };
   VkFilterCubicImageViewImageFormatPropertiesEXT cubic = {
      .sType =
         VK_STRUCTURE_TYPE_FILTER_CUBIC_IMAGE_VIEW_IMAGE_FORMAT_PROPERTIES_EXT,
      .filterCubic = VK_TRUE,
      .filterCubicMinmax = VK_TRUE,
   };
   VkImageFormatProperties2 props = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2,
      .pNext = &cubic,
   };
   *out_res = hk_GetPhysicalDeviceImageFormatProperties2(
      hk_physical_device_to_handle(pdev), &info, &props);
   return cubic;
}

static void
check_format_features(struct hk_physical_device *pdev)
{
   const VkFormat cubic_formats[] = {
      VK_FORMAT_R8G8B8A8_UNORM,
      VK_FORMAT_R16G16B16A16_SFLOAT,
      VK_FORMAT_BC7_UNORM_BLOCK,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(cubic_formats); ++i) {
      VkFormatProperties3 props3 = {
         .sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3,
      };
      VkFormatProperties2 props2 = {
         .sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2,
         .pNext = &props3,
      };
      hk_GetPhysicalDeviceFormatProperties2(hk_physical_device_to_handle(pdev),
                                            cubic_formats[i], &props2);
      assert(props2.formatProperties.optimalTilingFeatures &
             VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_CUBIC_BIT_EXT);
      assert(props3.optimalTilingFeatures &
             VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_FILTER_CUBIC_BIT_EXT);
   }

   /* Padded 3-component RGB optimal formats on AGX3 also expose cubic. */
   if (agx_chip_agx3_path(pdev->dev.chip)) {
      const VkFormatFeatureFlags2 rgb = hk_get_image_format_features(
         pdev, VK_FORMAT_R8G8B8_UNORM, VK_IMAGE_TILING_OPTIMAL);
      assert(rgb & VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_FILTER_LINEAR_BIT);
      assert(rgb & VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_FILTER_CUBIC_BIT_EXT);
   }

   /* Integer, 64-bit storage-only, multi-plane YCbCr, and packed YCbCr formats
    * must never advertise cubic filtering. */
   const VkFormat non_cubic_formats[] = {
      VK_FORMAT_R32_UINT,
      VK_FORMAT_R32_SINT,
      VK_FORMAT_R64_UINT,
      VK_FORMAT_G8_B8R8_2PLANE_420_UNORM,
      VK_FORMAT_G8B8G8R8_422_UNORM,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(non_cubic_formats); ++i) {
      const VkFormatFeatureFlags2 opt = hk_get_image_format_features(
         pdev, non_cubic_formats[i], VK_IMAGE_TILING_OPTIMAL);
      const VkFormatFeatureFlags2 lin = hk_get_image_format_features(
         pdev, non_cubic_formats[i], VK_IMAGE_TILING_LINEAR);
      assert((opt & VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_FILTER_CUBIC_BIT_EXT) ==
             0);
      assert((lin & VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_FILTER_CUBIC_BIT_EXT) ==
             0);
   }
}

static void
check_image_format_properties(struct hk_physical_device *pdev)
{
   VkResult res;

   /* 2D and 2D_ARRAY views of 2D filterable images support cubic, not minmax. */
   const VkImageViewType ok_views[] = {
      VK_IMAGE_VIEW_TYPE_2D,
      VK_IMAGE_VIEW_TYPE_2D_ARRAY,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(ok_views); ++i) {
      VkFilterCubicImageViewImageFormatPropertiesEXT cubic = query_cubic(
         pdev, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TYPE_2D,
         VK_IMAGE_TILING_OPTIMAL, VK_IMAGE_USAGE_SAMPLED_BIT, 0, true,
         ok_views[i], &res);
      assert(res == VK_SUCCESS);
      assert(cubic.filterCubic == VK_TRUE);
      assert(cubic.filterCubicMinmax == VK_FALSE);
   }

   /* Non-2D view types must report filterCubic == VK_FALSE. */
   const VkImageViewType bad_views[] = {
      VK_IMAGE_VIEW_TYPE_1D,
      VK_IMAGE_VIEW_TYPE_1D_ARRAY,
      VK_IMAGE_VIEW_TYPE_3D,
      VK_IMAGE_VIEW_TYPE_CUBE,
      VK_IMAGE_VIEW_TYPE_CUBE_ARRAY,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(bad_views); ++i) {
      VkImageCreateFlags flags =
         (bad_views[i] == VK_IMAGE_VIEW_TYPE_CUBE ||
          bad_views[i] == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY)
            ? VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT
            : 0;
      VkFilterCubicImageViewImageFormatPropertiesEXT cubic = query_cubic(
         pdev, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TYPE_2D,
         VK_IMAGE_TILING_OPTIMAL, VK_IMAGE_USAGE_SAMPLED_BIT, flags, true,
         bad_views[i], &res);
      assert(res == VK_SUCCESS);
      assert(cubic.filterCubic == VK_FALSE);
      assert(cubic.filterCubicMinmax == VK_FALSE);
   }

   /* 1D and 3D images (even with 2D-array-compatible 2D view query) must not
    * claim hardware 2D cubic filtering. */
   VkFilterCubicImageViewImageFormatPropertiesEXT cubic_1d = query_cubic(
      pdev, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TYPE_1D,
      VK_IMAGE_TILING_OPTIMAL, VK_IMAGE_USAGE_SAMPLED_BIT, 0, true,
      VK_IMAGE_VIEW_TYPE_1D, &res);
   assert(res == VK_SUCCESS);
   assert(cubic_1d.filterCubic == VK_FALSE);
   assert(cubic_1d.filterCubicMinmax == VK_FALSE);

   VkFilterCubicImageViewImageFormatPropertiesEXT cubic_3d = query_cubic(
      pdev, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TYPE_3D,
      VK_IMAGE_TILING_OPTIMAL, VK_IMAGE_USAGE_SAMPLED_BIT,
      VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT, true, VK_IMAGE_VIEW_TYPE_2D,
      &res);
   assert(res == VK_SUCCESS);
   assert(cubic_3d.filterCubic == VK_FALSE);
   assert(cubic_3d.filterCubicMinmax == VK_FALSE);

   /* Omitted VkPhysicalDeviceImageViewImageFormatInfoEXT must not crash. */
   VkFilterCubicImageViewImageFormatPropertiesEXT cubic_no_view_2d =
      query_cubic(pdev, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TYPE_2D,
                  VK_IMAGE_TILING_OPTIMAL, VK_IMAGE_USAGE_SAMPLED_BIT, 0,
                  false, VK_IMAGE_VIEW_TYPE_2D, &res);
   assert(res == VK_SUCCESS);
   assert(cubic_no_view_2d.filterCubic == VK_TRUE);
   assert(cubic_no_view_2d.filterCubicMinmax == VK_FALSE);

   VkFilterCubicImageViewImageFormatPropertiesEXT cubic_no_view_3d =
      query_cubic(pdev, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TYPE_3D,
                  VK_IMAGE_TILING_OPTIMAL, VK_IMAGE_USAGE_SAMPLED_BIT, 0,
                  false, VK_IMAGE_VIEW_TYPE_3D, &res);
   assert(res == VK_SUCCESS);
   assert(cubic_no_view_3d.filterCubic == VK_FALSE);
   assert(cubic_no_view_3d.filterCubicMinmax == VK_FALSE);

   /* Integer and multi-plane YCbCr formats report filterCubic == VK_FALSE. */
   VkFilterCubicImageViewImageFormatPropertiesEXT cubic_int = query_cubic(
      pdev, VK_FORMAT_R32_UINT, VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_OPTIMAL,
      VK_IMAGE_USAGE_SAMPLED_BIT, 0, true, VK_IMAGE_VIEW_TYPE_2D, &res);
   assert(res == VK_SUCCESS);
   assert(cubic_int.filterCubic == VK_FALSE);
   assert(cubic_int.filterCubicMinmax == VK_FALSE);

   VkFilterCubicImageViewImageFormatPropertiesEXT cubic_ycbcr = query_cubic(
      pdev, VK_FORMAT_G8_B8R8_2PLANE_420_UNORM, VK_IMAGE_TYPE_2D,
      VK_IMAGE_TILING_OPTIMAL, VK_IMAGE_USAGE_SAMPLED_BIT, 0, true,
      VK_IMAGE_VIEW_TYPE_2D, &res);
   assert(res == VK_SUCCESS);
   assert(cubic_ycbcr.filterCubic == VK_FALSE);
   assert(cubic_ycbcr.filterCubicMinmax == VK_FALSE);
}

static void
check_sampler_creation(struct hk_device *dev, enum agx_chip chip)
{
   struct hk_physical_device *pdev = hk_device_physical(dev);
   pdev->dev.chip = dev->dev.chip = chip;

   const struct {
      VkFilter mag, min;
      enum agx_filter agx_mag, agx_min;
   } cases[] = {
      {VK_FILTER_CUBIC_EXT, VK_FILTER_CUBIC_EXT, AGX_FILTER_BICUBIC,
       AGX_FILTER_BICUBIC},
      {VK_FILTER_CUBIC_EXT, VK_FILTER_LINEAR, AGX_FILTER_BICUBIC,
       AGX_FILTER_LINEAR},
      {VK_FILTER_NEAREST, VK_FILTER_CUBIC_EXT, AGX_FILTER_NEAREST,
       AGX_FILTER_BICUBIC},
   };

   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      packed_count = 0;
      const VkSamplerCreateInfo info = {
         .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
         .magFilter = cases[i].mag,
         .minFilter = cases[i].min,
         .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
      };
      VkSampler vk_samp = VK_NULL_HANDLE;
      VkResult res =
         hk_CreateSampler(hk_device_to_handle(dev), &info, NULL, &vk_samp);
      assert(res == VK_SUCCESS && vk_samp != VK_NULL_HANDLE);
      assert(packed_count == 1);

      struct hk_sampler *sampler = hk_sampler_from_handle(vk_samp);
      assert(!sampler->copy_1to1_safe);
      assert(sampler->mag_filter == cases[i].mag);
      assert(sampler->min_filter == cases[i].min);
      assert(((packed[0].opaque[0] >> 23) & 3u) == (uint32_t)cases[i].agx_mag);
      assert(((packed[0].opaque[0] >> 25) & 3u) == (uint32_t)cases[i].agx_min);

      hk_DestroySampler(hk_device_to_handle(dev), vk_samp, NULL);
   }
}

int
main(void)
{
   static struct hk_instance instance;
   static struct hk_physical_device pdev;
   static struct hk_device dev;

   instance.vk.base.type = VK_OBJECT_TYPE_INSTANCE;
   instance.vk.base.client_visible = true;
   list_inithead(&instance.vk.debug_utils.callbacks);
   list_inithead(&instance.vk.debug_report.callbacks);
   pdev.vk.base.type = VK_OBJECT_TYPE_PHYSICAL_DEVICE;
   pdev.vk.instance = &instance.vk;
   pdev.vk.properties.maxImageDimension3D = 2048;
   dev.vk.physical = &pdev.vk;
   dev.vk.alloc = *vk_default_allocator();
   vk_object_base_init(&dev.vk, &dev.vk.base, VK_OBJECT_TYPE_DEVICE);

   const enum agx_chip chips[] = {
      AGX_CHIP_G13G,
      AGX_CHIP_G14G,
      AGX_CHIP_G15S,
      AGX_CHIP_G16G,
      AGX_CHIP_G17P,
      AGX_CHIP_G17G,
      AGX_CHIP_G18G,
   };

   for (unsigned i = 0; i < ARRAY_SIZE(chips); ++i) {
      pdev.dev.chip = dev.dev.chip = chips[i];
      pdev.dev.params.num_clusters_total = 1;
      pdev.dev.params.num_cores_per_cluster = 10;

      check_format_features(&pdev);
      check_image_format_properties(&pdev);
      check_sampler_creation(&dev, chips[i]);
   }

   vk_object_base_finish(&dev.vk.base);
   puts("hk_filter_cubic: OK");
   return 0;
}
