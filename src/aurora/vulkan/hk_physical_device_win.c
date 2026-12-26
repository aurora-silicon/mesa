/*
 * Copyright 2026 the Asahi Linux contributors
 * SPDX-License-Identifier: MIT
 */

/*
 * Windows physical-device enumeration for Honeykrisp.
 *
 * WDDM D3DKMT adapters (AppleAgxWddm.sys across M1-M6) are enumerated first
 * via D3DKMTEnumAdapters2 + KMTQAITYPE_UMDRIVERPRIVATE so foreign adapters are
 * skipped and multi-adapter works natively. When D3DKMT finds no AGX adapters,
 * enumeration falls back to the out-of-tree \\.\G18Win0 render node.
 */

#include "hk_instance.h"
#include "hk_physical_device.h"

#include "aurora/lib/agx_device_d3dkmt.h"

#include "util/list.h"
#include "util/macros.h"
#include "util/u_math.h"

/* Enough for any Mac; the loop below simply ignores anything past it. */
#define HK_MAX_D3DKMT_ADAPTERS 8

VkResult
hk_enumerate_physical_devices_win(struct vk_instance *_instance)
{
   struct hk_instance *instance = (struct hk_instance *)_instance;
   struct vk_physical_device *pdevice;
   VkResult result;

   /*
    * Prefer unified WDDM D3DKMT adapters (AppleAgxWddm.sys across G13-G18G)
    * first so unified G18G wins automatically once installed. Only fall back
    * to the legacy out-of-tree \\.\G18Win0 render node when D3DKMT enumerates
    * no AGX physical devices (e.g. legacy g18wddm.sys / g18win.sys sessions).
    */
   struct agx_kmt_luid luids[HK_MAX_D3DKMT_ADAPTERS];
   uint32_t count = 0;

   if (agx_d3dkmt_enumerate_adapters(luids, ARRAY_SIZE(luids), &count)) {
      count = MIN2(count, (uint32_t)ARRAY_SIZE(luids));

      for (uint32_t i = 0; i < count; ++i) {
         result = hk_create_win_physical_device(_instance, &luids[i],
                                                &pdevice);
         if (result == VK_ERROR_INCOMPATIBLE_DRIVER)
            continue;
         if (result != VK_SUCCESS)
            return result;

         list_addtail(&pdevice->link, &instance->vk.physical_devices.list);
      }
   }

   if (list_is_empty(&instance->vk.physical_devices.list)) {
      result = hk_create_g18_physical_device(_instance, &pdevice);
      if (result == VK_SUCCESS) {
         list_addtail(&pdevice->link, &instance->vk.physical_devices.list);
         return VK_SUCCESS;
      }
      if (result != VK_ERROR_INCOMPATIBLE_DRIVER)
         return result;
   }

   return VK_SUCCESS;
}
