/* SPDX-License-Identifier: MIT */

/* Call lavapipe directly so the test cannot accidentally load another ICD.
 * The device allocator owns refcounted pipeline layouts; shader objects use
 * the caller's allocation callbacks. Arm a device-allocation failure from
 * the second shader's successful object allocation to hit precisely the
 * following implicit layout allocation, not an earlier compiler allocation. */

#include <stdbool.h>
#include <stdint.h>
#include <stddef.h>
#include <stdalign.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan_core.h>
#include <vulkan/vk_icd.h>

#include "vk_dispatch_table.h"
#include "lvp_layout_oom_test.comp.spv.h"

#define CHECK(condition) do {                                                \
   if (!(condition)) {                                                       \
      fprintf(stderr, "%s:%d: %s failed\n", __FILE__, __LINE__, #condition); \
      exit(1);                                                               \
   }                                                                         \
} while (0)

#define CHECK_VK(call) do {                                                   \
   VkResult result = (call);                                                 \
   if (result != VK_SUCCESS) {                                               \
      fprintf(stderr, "%s:%d: %s returned %d\n", __FILE__, __LINE__, #call,  \
              result);                                                       \
      exit(1);                                                               \
   }                                                                         \
} while (0)

struct tracker {
   atomic_uint live, failures, calls, frees;
   atomic_uint fail_countdown, arm_countdown, last_scope;
   atomic_size_t last_size, fail_size;
   struct tracker *arm_device;
};

struct allocation {
   void *raw;
   size_t size;
   struct tracker *owner;
};

/* Fire exactly once when the counter reaches zero. */
static bool
count_down(atomic_uint *counter)
{
   unsigned n = atomic_load(counter);
   while (n) {
      if (atomic_compare_exchange_weak(counter, &n, n - 1))
         return n == 1;
   }
   return false;
}

static void * VKAPI_PTR
tracked_alloc(void *data, size_t size, size_t alignment,
              VkSystemAllocationScope scope)
{
   struct tracker *tracker = data;
   atomic_fetch_add(&tracker->calls, 1);
   atomic_store(&tracker->last_size, size);
   atomic_store(&tracker->last_scope, scope);
   const size_t fail_size = atomic_load(&tracker->fail_size);
   if ((!fail_size || (size == fail_size &&
                      scope == VK_SYSTEM_ALLOCATION_SCOPE_DEVICE)) &&
       count_down(&tracker->fail_countdown)) {
      atomic_fetch_add(&tracker->failures, 1);
      return NULL;
   }

   if (alignment < alignof(struct allocation))
      alignment = alignof(struct allocation);
   CHECK(!(alignment & (alignment - 1)));
   if (size > SIZE_MAX - sizeof(struct allocation) - (alignment - 1))
      return NULL;

   void *raw = malloc(size + sizeof(struct allocation) + alignment - 1);
   if (!raw)
      return NULL;
   uintptr_t ptr = ((uintptr_t)raw + sizeof(struct allocation) +
                    alignment - 1) & ~(uintptr_t)(alignment - 1);
   struct allocation *header = (void *)(ptr - sizeof(*header));
   *header = (struct allocation){raw, size, tracker};
   atomic_fetch_add(&tracker->live, 1);

   if (tracker->arm_device && count_down(&tracker->arm_countdown))
      atomic_store(&tracker->arm_device->fail_countdown, 1);
   return (void *)ptr;
}

static void VKAPI_PTR
tracked_free(void *data, void *ptr)
{
   if (!ptr)
      return;
   struct tracker *tracker = data;
   struct allocation *header = (void *)((uintptr_t)ptr - sizeof(*header));
   CHECK(header->owner == tracker);
   CHECK(atomic_fetch_sub(&tracker->live, 1) > 0);
   atomic_fetch_add(&tracker->frees, 1);
   free(header->raw);
}

static void * VKAPI_PTR
tracked_realloc(void *data, void *old, size_t size, size_t alignment,
                VkSystemAllocationScope scope)
{
   if (!old)
      return size ? tracked_alloc(data, size, alignment, scope) : NULL;
   struct allocation *header = (void *)((uintptr_t)old - sizeof(*header));
   CHECK(header->owner == data);
   if (!size) {
      tracked_free(data, old);
      return NULL;
   }
   void *new = tracked_alloc(data, size, alignment, scope);
   if (!new)
      return NULL;
   memcpy(new, old, size < header->size ? size : header->size);
   tracked_free(data, old);
   return new;
}

static VkAllocationCallbacks
callbacks(struct tracker *tracker)
{
   return (VkAllocationCallbacks) {
      .pUserData = tracker,
      .pfnAllocation = tracked_alloc,
      .pfnReallocation = tracked_realloc,
      .pfnFree = tracked_free,
   };
}

struct test {
   struct vk_instance_dispatch_table instance;
   struct vk_physical_device_dispatch_table pdev;
   struct vk_device_dispatch_table vk;
   VkInstance instance_handle;
   VkPhysicalDevice pdev_handle;
   VkDevice dev;
   struct tracker device_tracker, object_tracker;
   VkAllocationCallbacks device_alloc, object_alloc;
};

static void
create_device(struct test *t)
{
   const PFN_vkCreateInstance create = (PFN_vkCreateInstance)
      vk_icdGetInstanceProcAddr(NULL, "vkCreateInstance");
   CHECK_VK(create(&(VkInstanceCreateInfo) {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &(VkApplicationInfo) {
         .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
         .apiVersion = VK_API_VERSION_1_3,
      },
   }, NULL, &t->instance_handle));

   vk_instance_dispatch_table_load(&t->instance, vk_icdGetInstanceProcAddr,
                                   t->instance_handle);
   vk_physical_device_dispatch_table_load(&t->pdev, vk_icdGetInstanceProcAddr,
                                          t->instance_handle);
   uint32_t count = 1;
   CHECK_VK(t->instance.EnumeratePhysicalDevices(t->instance_handle, &count,
                                                 &t->pdev_handle));

   VkPhysicalDeviceShaderObjectFeaturesEXT feature = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_OBJECT_FEATURES_EXT,
      .shaderObject = true,
   };
   const VkPhysicalDeviceVulkan13Features features_13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .pNext = &feature,
      .dynamicRendering = true,
   };
   const char *extensions[] = {VK_EXT_SHADER_OBJECT_EXTENSION_NAME};
   t->device_alloc = callbacks(&t->device_tracker);
   t->object_alloc = callbacks(&t->object_tracker);
   t->object_tracker.arm_device = &t->device_tracker;

   CHECK_VK(t->pdev.CreateDevice(t->pdev_handle, &(VkDeviceCreateInfo) {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &features_13,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &(VkDeviceQueueCreateInfo) {
         .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
         .queueCount = 1,
         .pQueuePriorities = &(float) {1.0f},
      },
      .enabledExtensionCount = 1,
      .ppEnabledExtensionNames = extensions,
   }, &t->device_alloc, &t->dev));
   const PFN_vkGetDeviceProcAddr get_proc_addr = (PFN_vkGetDeviceProcAddr)
      vk_icdGetInstanceProcAddr(t->instance_handle, "vkGetDeviceProcAddr");
   vk_device_dispatch_table_load(&t->vk, get_proc_addr, t->dev);
}

static const VkPushConstantRange push_range = {
   .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
   .offset = 0,
   .size = 4,
};

static void
test_direct_layout(struct test *t)
{
   const VkPipelineLayoutCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .pushConstantRangeCount = 1,
      .pPushConstantRanges = &push_range,
   };
   unsigned device_live = atomic_load(&t->device_tracker.live);
   unsigned device_failures = atomic_load(&t->device_tracker.failures);
   unsigned object_calls = atomic_load(&t->object_tracker.calls);
   VkPipelineLayout layout = (VkPipelineLayout)(uintptr_t)0x123;

   atomic_store(&t->device_tracker.fail_countdown, 1);
   CHECK(t->vk.CreatePipelineLayout(t->dev, &info, &t->object_alloc,
                                   &layout) == VK_ERROR_OUT_OF_HOST_MEMORY);
   CHECK(layout == VK_NULL_HANDLE);
   CHECK(atomic_load(&t->device_tracker.failures) == device_failures + 1);
   CHECK(atomic_load(&t->device_tracker.live) == device_live);
   CHECK(atomic_load(&t->object_tracker.calls) == object_calls);
   unsigned device_calls = atomic_load(&t->device_tracker.calls);
   CHECK_VK(t->vk.CreatePipelineLayout(t->dev, &info, &t->object_alloc,
                                      &layout));
   CHECK(layout != VK_NULL_HANDLE);
   CHECK(atomic_load(&t->device_tracker.calls) == device_calls + 1);
   size_t layout_size = atomic_load(&t->device_tracker.last_size);
   CHECK(layout_size > 0 &&
         atomic_load(&t->device_tracker.last_scope) == VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   t->vk.DestroyPipelineLayout(t->dev, layout, &t->object_alloc);
   CHECK(atomic_load(&t->device_tracker.live) == device_live);
   CHECK(atomic_load(&t->object_tracker.calls) == object_calls);
   /* Subsequent implicit-layout faults match this observed real device
    * allocation size and scope, not arbitrary allocations by the compiler. */
   atomic_store(&t->device_tracker.fail_size, layout_size);
}

static VkShaderCreateInfoEXT
shader_info(VkShaderCodeTypeEXT type, const void *code, size_t size)
{
   return (VkShaderCreateInfoEXT) {
      .sType = VK_STRUCTURE_TYPE_SHADER_CREATE_INFO_EXT,
      .stage = VK_SHADER_STAGE_COMPUTE_BIT,
      .codeType = type,
      .codeSize = size,
      .pCode = code,
      .pName = "main",
      .pushConstantRangeCount = 1,
      .pPushConstantRanges = &push_range,
   };
}

static void
retry_shader(struct test *t, const VkShaderCreateInfoEXT *info)
{
   unsigned live = atomic_load(&t->object_tracker.live);
   VkShaderEXT shader = VK_NULL_HANDLE;
   CHECK_VK(t->vk.CreateShadersEXT(t->dev, 1, info, &t->object_alloc,
                                  &shader));
   CHECK(shader != VK_NULL_HANDLE);
   t->vk.DestroyShaderEXT(t->dev, shader, &t->object_alloc);
   CHECK(atomic_load(&t->object_tracker.live) == live);
}

/* The first entry must remain caller-owned, the failed entry and suffix
 * must be NULL. The second object is either never allocated or is freed
 * by the implicit-layout OOM unwind using the original callback. */
static void
test_shader_batch(struct test *t, const VkShaderCreateInfoEXT *info,
                  bool fail_layout)
{
   VkShaderCreateInfoEXT infos[] = {*info, *info, *info};
   VkShaderEXT shaders[] = {
      (VkShaderEXT)(uintptr_t)0x123,
      (VkShaderEXT)(uintptr_t)0x123,
      (VkShaderEXT)(uintptr_t)0x123,
   };
   unsigned live = atomic_load(&t->object_tracker.live);
   unsigned frees = atomic_load(&t->object_tracker.frees);
   unsigned device_fail = atomic_load(&t->device_tracker.failures);
   unsigned object_fail = atomic_load(&t->object_tracker.failures);

   if (fail_layout)
      atomic_store(&t->object_tracker.arm_countdown, 2);
   else
      atomic_store(&t->object_tracker.fail_countdown, 2);

   CHECK(t->vk.CreateShadersEXT(t->dev, 3, infos, &t->object_alloc,
                               shaders) == VK_ERROR_OUT_OF_HOST_MEMORY);
   CHECK(shaders[0] != VK_NULL_HANDLE &&
         shaders[0] != (VkShaderEXT)(uintptr_t)0x123);
   CHECK(shaders[1] == VK_NULL_HANDLE && shaders[2] == VK_NULL_HANDLE);
   CHECK(atomic_load(&t->object_tracker.live) == live + 1);
   CHECK(atomic_load(&t->device_tracker.failures) == device_fail + fail_layout);
   CHECK(atomic_load(&t->object_tracker.failures) == object_fail + !fail_layout);
   CHECK(atomic_load(&t->object_tracker.frees) == frees + fail_layout);
   CHECK(!atomic_load(&t->object_tracker.arm_countdown));
   CHECK(!atomic_load(&t->object_tracker.fail_countdown));
   CHECK(!atomic_load(&t->device_tracker.fail_countdown));

   t->vk.DestroyShaderEXT(t->dev, shaders[0], &t->object_alloc);
   CHECK(atomic_load(&t->object_tracker.live) == live);
   retry_shader(t, info);
}

int
main(void)
{
   static struct test t;
   create_device(&t);
   test_direct_layout(&t);

   const VkShaderCreateInfoEXT spirv =
      shader_info(VK_SHADER_CODE_TYPE_SPIRV_EXT, compute_spv, sizeof(compute_spv));

   /* Obtain a real driver-produced binary rather than inventing a blob
    * that would fail compatibility checks before the allocation site. */
   VkShaderEXT seed;
   CHECK_VK(t.vk.CreateShadersEXT(t.dev, 1, &spirv, &t.object_alloc, &seed));
   size_t binary_size = 0;
   CHECK_VK(t.vk.GetShaderBinaryDataEXT(t.dev, seed, &binary_size, NULL));
   CHECK(binary_size > 0);
   void *binary_data = malloc(binary_size);
   CHECK(binary_data != NULL);
   CHECK_VK(t.vk.GetShaderBinaryDataEXT(t.dev, seed, &binary_size, binary_data));
   t.vk.DestroyShaderEXT(t.dev, seed, &t.object_alloc);

   const VkShaderCreateInfoEXT binary =
      shader_info(VK_SHADER_CODE_TYPE_BINARY_EXT, binary_data, binary_size);
   retry_shader(&t, &binary);

   test_shader_batch(&t, &spirv, true);
   test_shader_batch(&t, &binary, true);
   test_shader_batch(&t, &spirv, false);
   test_shader_batch(&t, &binary, false);
   free(binary_data);

   CHECK(!atomic_load(&t.object_tracker.live));
   t.vk.DestroyDevice(t.dev, &t.device_alloc);
   CHECK(!atomic_load(&t.device_tracker.live));
   t.instance.DestroyInstance(t.instance_handle, NULL);
   puts("PASS: lavapipe direct and shader layout OOM, batch outputs, callbacks and retries");
   return 0;
}
