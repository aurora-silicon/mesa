/*
 * Copyright © 2022 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */
#include "nvk_wsi.h"
#include "nvk_device.h"
#include "nvk_instance.h"
#include "nvk_queue.h"
#include "nvkmd/nvkmd.h"
#include "wsi_common.h"

static struct vk_queue *
nvk_wsi_get_blit_queue(VkDevice _device)
{
   VK_FROM_HANDLE(nvk_device, dev, _device);
   struct nvk_physical_device *pdev = nvk_device_physical(dev);

   if (!dev->nvkmd)
      return NULL;

   simple_mtx_lock(&dev->wsi_blit_mtx);
   if (!dev->wsi_blit_tried) {
      dev->wsi_blit_tried = true;
      for (uint32_t f = 0; f < pdev->queue_family_count; f++) {
         if (pdev->queue_families[f].queue_flags & VK_QUEUE_GRAPHICS_BIT)
            continue;
         if (!(pdev->queue_families[f].queue_flags & VK_QUEUE_TRANSFER_BIT))
            continue;
         const VkDeviceQueueCreateInfo info = {
            .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
            .queueFamilyIndex = f,
            .queueCount = 1,
         };
         nvk_queue_create_unlisted(dev, &info, 0, &dev->wsi_blit_queue);
         break;
      }
   }
   simple_mtx_unlock(&dev->wsi_blit_mtx);

   return dev->wsi_blit_queue ? &dev->wsi_blit_queue->vk : NULL;
}

static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
nvk_wsi_proc_addr(VkPhysicalDevice physicalDevice, const char *pName)
{
   VK_FROM_HANDLE(nvk_physical_device, pdev, physicalDevice);
   return vk_instance_get_proc_addr_unchecked(pdev->vk.instance, pName);
}

VkResult
nvk_init_wsi(struct nvk_physical_device *pdev)
{
   VkResult result;

   int display_fd = -1;
   if (pdev->vk.instance->enabled_extensions.KHR_display)
      display_fd = nvkmd_pdev_get_drm_primary_fd(pdev->nvkmd);
   struct wsi_device_options wsi_options = {
      .sw_device = false
   };
   result = wsi_device_init(&pdev->wsi_device,
                            nvk_physical_device_to_handle(pdev),
                            nvk_wsi_proc_addr, &pdev->vk.instance->alloc,
                            display_fd,
                            &nvk_physical_device_instance(pdev)->drirc.options,
                            &wsi_options);
   if (result != VK_SUCCESS)
      return result;

   pdev->wsi_device.supports_scanout = false;
   pdev->wsi_device.supports_modifiers =
      pdev->vk.supported_extensions.table.EXT_image_drm_format_modifier;
   pdev->wsi_device.get_blit_queue = nvk_wsi_get_blit_queue;

   pdev->vk.wsi_device = &pdev->wsi_device;

   return result;
}

void
nvk_finish_wsi(struct nvk_physical_device *pdev)
{
   pdev->vk.wsi_device = NULL;
   wsi_device_finish(&pdev->wsi_device, &pdev->vk.instance->alloc);
}
