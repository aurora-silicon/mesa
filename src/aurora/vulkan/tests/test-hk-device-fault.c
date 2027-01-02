/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Unit tests for VK_EXT_device_fault and VK_KHR_device_fault status reporting.
 */

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aurora/lib/agx_device.h"
#include "aurora/lib/agx_device_aurora.h"
#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_physical_device.h"
#include "util/list.h"
#include "util/simple_mtx.h"
#include "util/u_printf.h"
#include "vk_device.h"
#include "vk_instance.h"

#undef NDEBUG
#include <assert.h>

#define CHECK(x)                                                               \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x);               \
         abort();                                                              \
      }                                                                        \
   } while (0)

struct fault_fixture {
   struct vk_instance inst;
   struct hk_physical_device phys;
   struct hk_device dev;
   struct agx_aurora_v2_state v2;
   struct drm_aurora_vm_status_page page;
   int32_t mirror_word;
   uint32_t printf_map[4];
};

static void
fixture_init(struct fault_fixture *f)
{
   memset(f, 0, sizeof(*f));
   f->inst.base.type = VK_OBJECT_TYPE_INSTANCE;
   f->inst.base.client_visible = true;
   mtx_init(&f->inst.debug_report.callbacks_mutex, mtx_plain);
   list_inithead(&f->inst.debug_report.callbacks);
   mtx_init(&f->inst.debug_utils.callbacks_mutex, mtx_plain);
   list_inithead(&f->inst.debug_utils.callbacks);
   list_inithead(&f->inst.debug_utils.instance_callbacks);
   f->phys.vk.instance = &f->inst;
   f->dev.vk.base.type = VK_OBJECT_TYPE_DEVICE;
   f->dev.vk.base.client_visible = true;
   f->dev.vk.base.device = &f->dev.vk;
   f->dev.vk.physical = &f->phys.vk;
   list_inithead(&f->dev.vk.queues);
   f->dev.dev.vm_id = 7;
   f->v2.vm_status = &f->page;
   f->v2.vm_status_vm_id = 7;
   u_printf_init(&f->dev.dev.printf, NULL, f->printf_map);
   simple_mtx_init(&f->dev.fault.lock, mtx_plain);
   simple_mtx_init(&f->dev.async_fences.lock, mtx_plain);
   list_inithead(&f->dev.async_fences.queues);
}

static void
fixture_finish(struct fault_fixture *f)
{
   simple_mtx_destroy(&f->dev.async_fences.lock);
   simple_mtx_destroy(&f->dev.fault.lock);
   u_printf_destroy(&f->dev.dev.printf);
   mtx_destroy(&f->inst.debug_utils.callbacks_mutex);
   mtx_destroy(&f->inst.debug_report.callbacks_mutex);
}

static void
test_healthy_device(void)
{
   struct fault_fixture f;
   fixture_init(&f);
   f.dev.dev.aurora_v2 = &f.v2;

   VkDevice handle = hk_device_to_handle(&f.dev);

   VkDeviceFaultCountsEXT counts = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_FAULT_COUNTS_EXT,
      .addressInfoCount = 99,
      .vendorInfoCount = 99,
      .vendorBinarySize = 99,
   };
   CHECK(hk_GetDeviceFaultInfoEXT(handle, &counts, NULL) == VK_SUCCESS);
   CHECK(counts.addressInfoCount == 0);
   CHECK(counts.vendorInfoCount == 0);
   CHECK(counts.vendorBinarySize == 0);

   VkDeviceFaultInfoEXT ext_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_FAULT_INFO_EXT,
   };
   CHECK(hk_GetDeviceFaultInfoEXT(handle, &counts, &ext_info) == VK_SUCCESS);
   CHECK(counts.addressInfoCount == 0);
   CHECK(counts.vendorInfoCount == 0);
   CHECK(strstr(ext_info.description, "No device fault") != NULL);

   VkDeviceFaultDebugInfoKHR debug_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_FAULT_DEBUG_INFO_KHR,
      .vendorBinarySize = 123,
   };
   CHECK(hk_GetDeviceFaultDebugInfoKHR(handle, &debug_info) == VK_SUCCESS);
   CHECK(debug_info.vendorBinarySize == 0);

   uint32_t report_count = 4;
   CHECK(hk_GetDeviceFaultReportsKHR(handle, 0, &report_count, NULL) ==
         VK_TIMEOUT);
   CHECK(report_count == 0);

   fixture_finish(&f);
}

static void
test_aurora_v2_watchdog_timeout(void)
{
   struct fault_fixture f;
   fixture_init(&f);
   f.dev.dev.aurora_v2 = &f.v2;
   f.dev.vm_status_mirror.word = &f.page.error;
   f.page.status = DRM_AURORA_VM_STATUS_LOST;
   f.page.error = -ETIMEDOUT;

   VkDevice handle = hk_device_to_handle(&f.dev);

   /* EXT query returns 1 vendor info entry and no addresses/binary. */
   VkDeviceFaultCountsEXT counts = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_FAULT_COUNTS_EXT,
   };
   CHECK(hk_GetDeviceFaultInfoEXT(handle, &counts, NULL) == VK_SUCCESS);
   CHECK(counts.addressInfoCount == 0);
   CHECK(counts.vendorInfoCount == 1);
   CHECK(counts.vendorBinarySize == 0);

   VkDeviceFaultVendorInfoEXT vendor = {0};
   VkDeviceFaultInfoEXT ext_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_FAULT_INFO_EXT,
      .pVendorInfos = &vendor,
   };
   CHECK(hk_GetDeviceFaultInfoEXT(handle, &counts, &ext_info) == VK_SUCCESS);
   CHECK(counts.vendorInfoCount == 1);
   CHECK(vendor.vendorFaultCode == (uint64_t)ETIMEDOUT);
   CHECK(vendor.vendorFaultData == DRM_AURORA_VM_STATUS_LOST);
   CHECK(strstr(ext_info.description, "GPU VM 7 lost") != NULL);

   /* KHR query count without consuming the report. */
   uint32_t report_count = 0;
   CHECK(hk_GetDeviceFaultReportsKHR(handle, 0, &report_count, NULL) ==
         VK_SUCCESS);
   CHECK(report_count == 1);

   /* Zero-capacity buffer returns VK_INCOMPLETE and preserves the report. */
   VkDeviceFaultInfoKHR khr_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_FAULT_INFO_KHR,
   };
   report_count = 0;
   CHECK(hk_GetDeviceFaultReportsKHR(handle, 0, &report_count, &khr_info) ==
         VK_INCOMPLETE);
   CHECK(report_count == 0);

   /* Retrieving the report surfaces DEVICE_LOST | VENDOR | WATCHDOG_TIMEOUT. */
   report_count = 2;
   CHECK(hk_GetDeviceFaultReportsKHR(handle, 0, &report_count, &khr_info) ==
         VK_SUCCESS);
   CHECK(report_count == 1);
   CHECK((khr_info.flags & VK_DEVICE_FAULT_FLAG_DEVICE_LOST_KHR) != 0);
   CHECK((khr_info.flags & VK_DEVICE_FAULT_FLAG_VENDOR_KHR) != 0);
   CHECK((khr_info.flags & VK_DEVICE_FAULT_FLAG_WATCHDOG_TIMEOUT_KHR) != 0);
   CHECK(khr_info.vendorInfo.vendorFaultCode == (uint64_t)ETIMEDOUT);
   CHECK(khr_info.vendorInfo.vendorFaultData == DRM_AURORA_VM_STATUS_LOST);
   CHECK(strstr(khr_info.description, "GPU VM 7 lost") != NULL);

   /* Once consumed, subsequent KHR report polls time out. */
   report_count = 1;
   CHECK(hk_GetDeviceFaultReportsKHR(handle, 0, &report_count, &khr_info) ==
         VK_TIMEOUT);
   CHECK(report_count == 0);

   fixture_finish(&f);
}

static void
test_vm_status_mirror_fault(void)
{
   struct fault_fixture f;
   fixture_init(&f);
   f.mirror_word = -EIO;
   f.dev.vm_status_mirror.word = &f.mirror_word;

   VkDevice handle = hk_device_to_handle(&f.dev);

   uint32_t report_count = 1;
   VkDeviceFaultInfoKHR khr_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_FAULT_INFO_KHR,
   };
   CHECK(hk_GetDeviceFaultReportsKHR(handle, 0, &report_count, &khr_info) ==
         VK_SUCCESS);
   CHECK(report_count == 1);
   CHECK((khr_info.flags & VK_DEVICE_FAULT_FLAG_DEVICE_LOST_KHR) != 0);
   CHECK((khr_info.flags & VK_DEVICE_FAULT_FLAG_VENDOR_KHR) != 0);
   CHECK((khr_info.flags & VK_DEVICE_FAULT_FLAG_WATCHDOG_TIMEOUT_KHR) == 0);
   CHECK(khr_info.vendorInfo.vendorFaultCode == (uint64_t)EIO);

   fixture_finish(&f);
}

int
main(void)
{
   test_healthy_device();
   test_aurora_v2_watchdog_timeout();
   test_vm_status_mirror_fault();
   return 0;
}
