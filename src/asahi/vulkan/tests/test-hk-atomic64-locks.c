/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * The 64-bit atomic lock table (hk_device::atomic64_locks) exists exactly
 * when a feature whose lowering takes those locks is enabled: buffer or image
 * 64-bit atomics, each on its own. Runs the driver itself under the no-op DRM
 * shim, so the device handles are hk_device.
 */

#include <stdio.h>
#include <stdlib.h>

#include "hk_device.h"
#include "hk_entrypoints.h"

#define CHECK(x)                                                              \
   do {                                                                       \
      VkResult _r = (x);                                                      \
      if (_r != VK_SUCCESS) {                                                 \
         fprintf(stderr, "%s:%d: %s = %d\n", __FILE__, __LINE__, #x, _r);    \
         exit(1);                                                             \
      }                                                                       \
   } while (0)

static VkInstance instance;
static VkPhysicalDevice pdev;

#define GET(name) ((PFN_##name)hk_GetInstanceProcAddr(instance, #name))

static bool
has_locks(bool buffer, bool image)
{
   VkPhysicalDeviceShaderImageAtomicInt64FeaturesEXT ia64 = {
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_IMAGE_ATOMIC_INT64_FEATURES_EXT,
      .shaderImageInt64Atomics = image,
   };
   VkPhysicalDeviceVulkan12Features v12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .pNext = &ia64,
      .shaderBufferInt64Atomics = buffer,
   };
   const float prio = 1.0f;
   VkDevice vkdev;
   CHECK(GET(vkCreateDevice)(
      pdev,
      &(VkDeviceCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
         .pNext = &v12,
         .queueCreateInfoCount = 1,
         .pQueueCreateInfos =
            &(VkDeviceQueueCreateInfo){
               .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
               .queueCount = 1,
               .pQueuePriorities = &prio,
            },
         .enabledExtensionCount = image ? 1 : 0,
         .ppEnabledExtensionNames =
            (const char *[]){VK_EXT_SHADER_IMAGE_ATOMIC_INT64_EXTENSION_NAME},
         .pEnabledFeatures = &(VkPhysicalDeviceFeatures){.shaderInt64 = true},
      },
      NULL, &vkdev));

   VK_FROM_HANDLE(hk_device, dev, vkdev);
   bool locks = dev->atomic64_locks != NULL;
   GET(vkDestroyDevice)(vkdev, NULL);
   return locks;
}

int
main(void)
{
   CHECK(GET(vkCreateInstance)(
      &(VkInstanceCreateInfo){
         .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
         .pApplicationInfo =
            &(VkApplicationInfo){
               .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
               .apiVersion = VK_API_VERSION_1_3,
            },
      },
      NULL, &instance));

   uint32_t count = 1;
   VkResult r = GET(vkEnumeratePhysicalDevices)(instance, &count, &pdev);
   if ((r != VK_SUCCESS && r != VK_INCOMPLETE) || count == 0) {
      fprintf(stderr, "no physical device\n");
      return 2;
   }

   VkPhysicalDeviceShaderImageAtomicInt64FeaturesEXT ia64 = {
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_IMAGE_ATOMIC_INT64_FEATURES_EXT,
   };
   VkPhysicalDeviceVulkan12Features v12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .pNext = &ia64,
   };
   GET(vkGetPhysicalDeviceFeatures2)(
      pdev, &(VkPhysicalDeviceFeatures2){
               .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
               .pNext = &v12,
            });
   if (!v12.shaderBufferInt64Atomics || !ia64.shaderImageInt64Atomics) {
      printf("SKIP: no 64-bit buffer and image atomics\n");
      return 77;
   }

   int failures = 0;
   for (unsigned i = 0; i < 4; i++) {
      bool buffer = i & 1, image = i & 2;
      bool locks = has_locks(buffer, image);
      if (locks != (buffer || image)) {
         fprintf(stderr, "buffer=%d image=%d: lock table %s\n", buffer, image,
                 locks ? "allocated" : "missing");
         failures++;
      }
   }

   GET(vkDestroyInstance)(instance, NULL);
   printf("%s\n", failures ? "FAIL" : "PASS");
   return failures ? 1 : 0;
}
