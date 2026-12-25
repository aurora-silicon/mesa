/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */
#include "hk_wsi.h"
#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_memory_budget.h"
#include "hk_instance.h"
#include "hk_queue.h"
#include "wsi_common.h"

#ifdef _WIN32
#include "aurora/lib/agx_device_d3dkmt.h"
#include "vk_drm_syncobj.h"
#include "vk_semaphore.h"
#else
#include <sys/types.h>
#include <xf86drm.h>
#endif

static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
hk_wsi_proc_addr(VkPhysicalDevice physicalDevice, const char *pName)
{
   VK_FROM_HANDLE(hk_physical_device, pdev, physicalDevice);
   return vk_instance_get_proc_addr_unchecked(pdev->vk.instance, pName);
}

/*
 * honeykrisp-h1-execution.md SS4 item 3 / SS2.2 row P6: drmGetDevice2-based
 * on-device presentation probe, Linux-only. Not compiled on Windows --
 * hk_init_wsi() below leaves wsi_device.can_present_on_device unset there
 * instead (supports_modifiers also goes false, SS4 item 3: the GDI/CPU
 * present path advertises no modifiers).
 */
#ifndef _WIN32
static bool
hk_wsi_can_present_on_drm_device(const struct hk_physical_device *pdev,
                                 drmDevicePtr device)
{
   if (pdev->dev.is_virtio) {
      return false;
   }

   /* Allow on-device presentation for all non-virtio devices with bus type
    * PLATFORM */
   return device->bustype == DRM_BUS_PLATFORM;
}

static bool
hk_wsi_can_present_on_device(VkPhysicalDevice physicalDevice, int fd)
{
   VK_FROM_HANDLE(hk_physical_device, pdev, physicalDevice);
   if (pdev->dev.is_virtio) {
      return false;
   }

   drmDevicePtr device;
   if (drmGetDevice2(fd, 0, &device) != 0) {
      return false;
   }

   bool match = hk_wsi_can_present_on_drm_device(pdev, device);

   drmFreeDevice(&device);

   return match;
}

static bool
hk_wsi_can_present_on_device_id(VkPhysicalDevice physicalDevice, uint64_t dev)
{
   VK_FROM_HANDLE(hk_physical_device, pdev, physicalDevice);
   if (pdev->dev.is_virtio) {
      return false;
   }

   drmDevicePtr device;
   if (drmGetDeviceFromDevId((dev_t)dev, 0, &device) != 0) {
      return false;
   }

   bool match = hk_wsi_can_present_on_drm_device(pdev, device);

   drmFreeDevice(&device);

   return match;
}
#endif

/* WSI allocates all images during swapchain creation. On non-virtio UMA
 * devices each VM_BIND pins UMA backing, so even a single maximum-extent
 * attempt can exceed a small process limit before the kernel can return OOM.
 * This WSI callback bounds that creation peak only; application/AS allocations
 * never consult a cgroup snapshot. Imports and virtio keep the ordinary
 * allocator.
 */
VKAPI_ATTR VkResult VKAPI_CALL
hk_wsi_allocate_memory(VkDevice device, const VkMemoryAllocateInfo *info,
                       const VkAllocationCallbacks *alloc, VkDeviceMemory *out)
{
   VK_FROM_HANDLE(hk_device, dev, device);
   const VkImportMemoryFdInfoKHR *import =
      vk_find_struct_const(info->pNext, IMPORT_MEMORY_FD_INFO_KHR);
   if (!dev->dev.is_virtio &&
       !(import && import->handleType)) {
      uint64_t available;
      if (hk_get_cgroup_memory_available("/proc/self/cgroup",
                                         "/proc/self/mountinfo", &available) &&
          info->allocationSize > available - available / 16) {
         agx_bo_cache_evict_all(&dev->dev);
         if (hk_get_cgroup_memory_available("/proc/self/cgroup",
                                            "/proc/self/mountinfo", &available) &&
             info->allocationSize > available - available / 16)
            return vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      }
   }
   /* WSI's dma-buf sync-file capability probe does not supply the private
    * allocation info. Tag it here as well, before BO allocation/binding, so
    * failures at any point bypass the BO cache. Preserve an existing info's
    * synchronization flags and every other allocation extension. */
   struct wsi_memory_allocate_info wsi_info = {
      .sType = VK_STRUCTURE_TYPE_WSI_MEMORY_ALLOCATE_INFO_MESA,
      .pNext = info->pNext,
   };
   VkMemoryAllocateInfo tagged_info = *info;
   if (!dev->dev.is_virtio &&
       !vk_find_struct_const(info->pNext, WSI_MEMORY_ALLOCATE_INFO_MESA))
      tagged_info.pNext = &wsi_info;
   return hk_AllocateMemory(device, &tagged_info, alloc, out);
}

#ifdef _WIN32
static bool
hk_wsi_get_present_sync(VkDevice device, VkQueue _queue,
                        uint32_t wait_sem_count,
                        const VkSemaphore *wait_sems,
                        uint64_t *out_fence_id,
                        uint64_t *out_wait_val,
                        void **export_nt_handle)
{
   VK_FROM_HANDLE(hk_device, dev, device);
   VK_FROM_HANDLE(vk_queue, vq, _queue);
   if (!dev || !vq || !hk_device_physical(dev)->d3dkmt)
      return false;
   struct hk_queue *queue =
      container_of(vq->real_queue ? vq->real_queue : vq, struct hk_queue, vk);
   if (wait_sem_count > 8 || queue->drm.empty_wait_point != 0)
      return false;

   uint32_t wh[8];
   uint64_t wp[8];
   for (uint32_t i = 0; i < wait_sem_count; ++i) {
      VK_FROM_HANDLE(vk_semaphore, sem, wait_sems[i]);
      if (!sem)
         return false;
      struct vk_sync *sync = vk_semaphore_get_active_sync(sem);
      if (!sync || !vk_sync_type_is_drm_syncobj(sync->type) ||
          (sync->flags & VK_SYNC_IS_TIMELINE))
         return false;
      wh[i] = vk_sync_as_drm_syncobj(sync)->syncobj;
      wp[i] = 0;
   }

   uintptr_t nt = 0;
   bool ok = agx_d3dkmt_queue_present_sync(
      &dev->dev, p_atomic_read(&queue->drm.id),
      queue->drm.syncobj, queue->drm.timeline_value,
      wh, wp, wait_sem_count, out_fence_id, out_wait_val,
      export_nt_handle ? &nt : NULL);
   if (ok && export_nt_handle)
      *export_nt_handle = (void *)nt;
   return ok;
}
#endif

VkResult
hk_init_wsi(struct hk_physical_device *pdev)
{
   VkResult result;

#ifdef _WIN32
   /* Use native hardware D3D11/DXGI FLIP_DISCARD + ALLOW_TEARING presentation
    * over KMT-shared linear GPU surfaces (zero CPU readbacks / zero GDI) on
    * D3DKMT adapters; the G18 render node has no WDDM/KMT shared handles. */
   struct wsi_device_options wsi_options = {
      .sw_device = false,
      .win32_d3d11_dxgi = !pdev->g18,
   };
#else
   struct wsi_device_options wsi_options = {.sw_device = false};
#endif
   result = wsi_device_init(
      &pdev->wsi_device, hk_physical_device_to_handle(pdev), hk_wsi_proc_addr,
      &pdev->vk.instance->alloc, pdev->master_fd,
      &hk_physical_device_instance(pdev)->drirc.options, &wsi_options);
   if (result != VK_SUCCESS)
      return result;

   pdev->wsi_device.AllocateMemory = hk_wsi_allocate_memory;
   pdev->wsi_device.supports_scanout = false;
   /* Native queue signals retain queue order, and lost-device destruction
    * quiesces host submissions before freeing synchronization objects. */
   pdev->wsi_device.supports_async_headless =
      !pdev->dev.is_virtio && !agx_compute_only(&pdev->dev);
#ifdef _WIN32
   /* honeykrisp-h1-execution.md SS4 item 3: the GDI/CPU present path
    * (wsi_common_win32.cpp) advertises no modifiers, and has no drm-node
    * on-device probe to hook. */
   pdev->wsi_device.supports_modifiers = false;
   if (pdev->d3dkmt)
      pdev->wsi_device.win32.get_present_sync = hk_wsi_get_present_sync;
#else
   pdev->wsi_device.supports_modifiers = true;
   pdev->wsi_device.can_present_on_device = hk_wsi_can_present_on_device;
   pdev->wsi_device.can_present_on_device_id = hk_wsi_can_present_on_device_id;
#endif

   pdev->vk.wsi_device = &pdev->wsi_device;

   return result;
}

void
hk_finish_wsi(struct hk_physical_device *pdev)
{
   pdev->vk.wsi_device = NULL;
   wsi_device_finish(&pdev->wsi_device, &pdev->vk.instance->alloc);
}
