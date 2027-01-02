/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "hk_descriptor_heap.h"

#include "hk_buffer.h"
#include "hk_buffer_view.h"
#include "hk_descriptor_set.h"
#include "hk_device.h"
#include "hk_device_memory.h"
#include "hk_entrypoints.h"
#include "hk_image.h"
#include "hk_image_view.h"
#include "hk_physical_device.h"
#include "hk_sampler.h"

#include "util/macros.h"

VKAPI_ATTR VkResult VKAPI_CALL
hk_WriteSamplerDescriptorsEXT(VkDevice _device, uint32_t samplerCount,
                              const VkSamplerCreateInfo *pSamplers,
                              const VkHostAddressRangeEXT *pDescriptors)
{
   VK_FROM_HANDLE(hk_device, dev, _device);

   for (uint32_t i = 0; i < samplerCount; ++i) {
      if (pDescriptors[i].size < HK_HEAP_SAMPLER_DESCRIPTOR_SIZE)
         return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

      struct hk_heap_sampler_descriptor desc;
      VkResult result =
         hk_sampler_write_heap_descriptor(dev, &pSamplers[i], &desc);
      if (result != VK_SUCCESS)
         return result;

      memcpy(pDescriptors[i].address, &desc, sizeof(desc));
   }

   return VK_SUCCESS;
}

static void
hk_write_heap_buffer_descriptor(struct hk_device *dev, VkDescriptorType type,
                                const VkDeviceAddressRangeKHR *addr_range,
                                void *out)
{
   uint8_t packed[HK_HEAP_BUFFER_DESCRIPTOR_SIZE] = {0};

   if (type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER) {
      struct hk_buffer_address desc = {
         .base_addr = AGX_ZERO_PAGE_ADDRESS,
      };
      if (addr_range && addr_range->address != 0 && addr_range->size != 0) {
         hk_device_memory_note_qcopy_gpu_bound_addr(dev, addr_range->address);
         desc = (struct hk_buffer_address){
            .base_addr = addr_range->address,
            .size = (uint32_t)MIN2(addr_range->size, (uint64_t)UINT32_MAX),
         };
      }
      static_assert(sizeof(desc) <= HK_HEAP_BUFFER_DESCRIPTOR_SIZE,
                    "UBO descriptor fits in heap buffer descriptor");
      memcpy(packed, &desc, sizeof(desc));
   } else if (type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER) {
      struct hk_storage_buffer_address desc = {
         .base.base_addr = AGX_ZERO_PAGE_ADDRESS,
      };
      if (addr_range && addr_range->address != 0 && addr_range->size != 0) {
         hk_cover_address_write(dev, addr_range->address, addr_range->size);
         hk_device_memory_note_qcopy_gpu_bound_addr(dev, addr_range->address);
         desc = (struct hk_storage_buffer_address){
            .base = {
               .base_addr = addr_range->address,
               .size = (uint32_t)MIN2(addr_range->size, (uint64_t)UINT32_MAX),
               .sparse_map_page =
                  hk_sparse_map_page_at(dev, addr_range->address),
            },
            .size64 = addr_range->size,
         };
      }
      static_assert(sizeof(desc) <= HK_HEAP_BUFFER_DESCRIPTOR_SIZE,
                    "SSBO descriptor fits in heap buffer descriptor");
      memcpy(packed, &desc, sizeof(desc));
   } else if (type == VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR) {
      uint64_t addr = addr_range ? addr_range->address : 0;
      if (addr && dev->m5_native_as)
         addr = addr <= UINT64_MAX - 1023 ? ALIGN_POT(addr, UINT64_C(1024)) : 0;
      memcpy(packed, &addr, sizeof(addr));
   }

   memcpy(out, packed, sizeof(packed));
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_WriteResourceDescriptorsEXT(VkDevice _device, uint32_t resourceCount,
                               const VkResourceDescriptorInfoEXT *pResources,
                               const VkHostAddressRangeEXT *pDescriptors)
{
   VK_FROM_HANDLE(hk_device, dev, _device);

   for (uint32_t i = 0; i < resourceCount; ++i) {
      const VkResourceDescriptorInfoEXT *res = &pResources[i];
      const VkHostAddressRangeEXT *dst = &pDescriptors[i];

      switch (res->type) {
      case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
      case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
      case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE: {
         VkResult result = hk_image_view_write_heap_descriptor(
            dev, res->type, res->data.pImage, dst->size, dst->address);
         if (result != VK_SUCCESS)
            return result;
         break;
      }

      case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
      case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
         if (dst->size >= HK_HEAP_BUFFER_DESCRIPTOR_SIZE) {
            hk_texel_buffer_write_heap_descriptor(
               dev, res->data.pTexelBuffer,
               res->type == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER,
               dst->address);
         }
         break;

      case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
      case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
      case VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR:
         if (dst->size >= HK_HEAP_BUFFER_DESCRIPTOR_SIZE) {
            hk_write_heap_buffer_descriptor(dev, res->type,
                                            res->data.pAddressRange,
                                            dst->address);
         }
         break;

      default:
         UNREACHABLE("invalid descriptor heap resource type");
      }
   }

   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_RegisterCustomBorderColorEXT(
   VkDevice _device, const VkSamplerCustomBorderColorCreateInfoEXT *pBorderColor,
   VkBool32 requestIndex, uint32_t *pIndex)
{
   VK_FROM_HANDLE(hk_device, dev, _device);

   if (!pBorderColor || !pIndex || !dev->custom_border_colors)
      return vk_error(dev, VK_ERROR_INITIALIZATION_FAILED);

   if (requestIndex) {
      const uint32_t req = *pIndex;
      if (req >= HK_MAX_CUSTOM_BORDER_COLORS)
         return vk_error(dev, VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS);

      const uint32_t table_idx = req + HK_BORDER_COLOR_IDX_APP_BASE;
      VkResult result = hk_descriptor_table_add_at(
         dev, dev->custom_border_colors,
         pBorderColor->customBorderColor.uint32,
         sizeof(pBorderColor->customBorderColor), table_idx);
      if (result != VK_SUCCESS)
         return result;
      return VK_SUCCESS;
   }

   uint32_t table_idx = 0;
   VkResult result = hk_descriptor_table_add(
      dev, dev->custom_border_colors, pBorderColor->customBorderColor.uint32,
      sizeof(pBorderColor->customBorderColor), &table_idx);
   if (result != VK_SUCCESS)
      return result;

   assert(table_idx >= HK_BORDER_COLOR_IDX_APP_BASE);
   *pIndex = table_idx - HK_BORDER_COLOR_IDX_APP_BASE;
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
hk_UnregisterCustomBorderColorEXT(VkDevice _device, uint32_t index)
{
   VK_FROM_HANDLE(hk_device, dev, _device);

   if (index >= HK_MAX_CUSTOM_BORDER_COLORS || !dev->custom_border_colors)
      return;

   hk_descriptor_table_remove(dev, dev->custom_border_colors,
                              index + HK_BORDER_COLOR_IDX_APP_BASE);
}
