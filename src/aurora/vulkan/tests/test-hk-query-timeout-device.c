/*
 * Copyright 2027 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * vkGetQueryPoolResults() with VK_QUERY_RESULT_WAIT_BIT for a timestamp that
 * takes longer than the driver's timeout (run under the no-op DRM shim, one
 * run per chip). The device is only lost if no unfinished work is left that
 * could write the query. The test plays the GPU and the host worker, and each
 * sleep of the read moves the clock on.
 */
#include "c11/threads.h"
#include "util/os_time.h"

static void before_sleep(void);
static int64_t test_clock(void);

#define os_time_get_nano test_clock
#define thrd_sleep(duration, remaining)                                        \
   (before_sleep(), thrd_sleep(duration, remaining))
#include "../hk_query_pool.c"
#undef thrd_sleep
#undef os_time_get_nano

#undef NDEBUG
#include <assert.h>
#include <stdio.h>

#define CHECK(cond)                                                            \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
vk_icdGetInstanceProcAddr(VkInstance instance, const char *pName);

static VkDevice device;
static struct hk_device *dev;
static VkQueue queue;
static PFN_vkGetDeviceProcAddr gdpa;
#define PROC(name) ((PFN_vk##name)gdpa(device, "vk" #name))

#define MS UINT64_C(1000000)
#define DONE_NS (5000 * MS)
#define STEP_NS (50 * MS)

/* What is unfinished until DONE_NS. */
enum work {
   /* The submission waits for a semaphore. */
   SEMAPHORE,
   /* The GPU is done, but the host still has to write the timestamp. */
   HOST_WRITE,
   /* The same, but the timestamp never gets written. */
   NO_WRITE,
   /* Nothing at all, from the start. */
   NOTHING,
};
static const char *const names[] = {"semaphore", "host write", "no write",
                                    "nothing"};

static enum work work;
static bool done;
static uint64_t skipped_ns;
static VkSemaphore semaphore;
static VkCommandPool command_pool;
static struct hk_query_pool *pool;

static int64_t
test_clock(void)
{
   return os_time_get_nano() + skipped_ns;
}

static void
before_sleep(void)
{
   skipped_ns += STEP_NS;
   if (done || skipped_ns < DONE_NS || work == NOTHING)
      return;

   done = true;
   if (work != NO_WRITE)
      p_atomic_set((uint64_t *)hk_query_report_map(dev, pool, 0), 1234);
   if (work == SEMAPHORE) {
      const VkSemaphoreSignalInfo info = {
         .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO,
         .semaphore = semaphore,
         .value = 1,
      };
      CHECK(PROC(SignalSemaphore)(device, &info) == VK_SUCCESS);
   } else {
      p_atomic_dec(&dev->host_qcopy_inflight);
   }
}

/* Nothing runs it under the shim: before_sleep() writes the timestamp. */
static VkCommandBuffer
record_timestamp(VkQueryPool handle)
{
   const VkCommandBufferAllocateInfo info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = command_pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   VkCommandBuffer cb;
   CHECK(PROC(AllocateCommandBuffers)(device, &info, &cb) == VK_SUCCESS);
   const VkCommandBufferBeginInfo begin = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   };
   CHECK(PROC(BeginCommandBuffer)(cb, &begin) == VK_SUCCESS);
   PROC(CmdWriteTimestamp)(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, handle, 0);
   CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
   return cb;
}

static bool
check(enum work w, VkQueryPool handle)
{
   PROC(ResetQueryPool)(device, handle, 0, 1);
   CHECK(PROC(DeviceWaitIdle)(device) == VK_SUCCESS);
   work = w;
   done = false;
   skipped_ns = 0;

   if (w == SEMAPHORE) {
      const uint64_t value = 1;
      const VkTimelineSemaphoreSubmitInfo timeline = {
         .sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
         .waitSemaphoreValueCount = 1,
         .pWaitSemaphoreValues = &value,
      };
      const VkCommandBuffer cb = record_timestamp(handle);
      const VkPipelineStageFlags stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
      const VkSubmitInfo submit = {
         .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
         .pNext = &timeline,
         .waitSemaphoreCount = 1,
         .pWaitSemaphores = &semaphore,
         .pWaitDstStageMask = &stage,
         .commandBufferCount = 1,
         .pCommandBuffers = &cb,
      };
      CHECK(PROC(QueueSubmit)(queue, 1, &submit, VK_NULL_HANDLE) == VK_SUCCESS);
   } else if (w != NOTHING) {
      p_atomic_inc(&dev->host_qcopy_inflight);
   }

   uint64_t value = 0;
   const VkResult result = PROC(GetQueryPoolResults)(
      device, handle, 0, 1, sizeof(value), &value, sizeof(value),
      VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);

   /* Without any work left, an M5 or M6 returns at once and keeps the device.
    * The others lose it after the timeout, and not before. */
   const bool gives_up = agx_chip_hal300_path(dev->dev.chip);
   const uint64_t end_ns = w == NOTHING ? 0 : DONE_NS;
   bool ok;
   if (w == SEMAPHORE || w == HOST_WRITE)
      ok = done && result == VK_SUCCESS && value == 1234;
   else if (gives_up)
      ok = result == VK_NOT_READY && skipped_ns <= end_ns + STEP_NS;
   else
      ok = result == VK_ERROR_DEVICE_LOST &&
           skipped_ns + 200 * MS >= end_ns + HK_QUERY_TIMEOUT &&
           skipped_ns <= end_ns + HK_QUERY_TIMEOUT + 200 * MS;
   printf("%s %-10s: %d after %u ms\n", ok ? "ok  " : "FAIL", names[w], result,
          (unsigned)(skipped_ns / MS));

   /* Go on after a wrong device loss. */
   if (!done && (w == HOST_WRITE || w == NO_WRITE))
      p_atomic_dec(&dev->host_qcopy_inflight);
   return ok;
}

int
main(int argc, char **argv)
{
   PFN_vkGetInstanceProcAddr gipa = vk_icdGetInstanceProcAddr;
   PFN_vkCreateInstance create_instance =
      (PFN_vkCreateInstance)gipa(VK_NULL_HANDLE, "vkCreateInstance");
   const VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .apiVersion = VK_API_VERSION_1_3,
   };
   const VkInstanceCreateInfo instance_info = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app,
   };
   VkInstance instance;
   CHECK(create_instance(&instance_info, NULL, &instance) == VK_SUCCESS);
#define IPROC(name) ((PFN_vk##name)gipa(instance, "vk" #name))
   uint32_t count = 1;
   VkPhysicalDevice pdev;
   CHECK(IPROC(EnumeratePhysicalDevices)(instance, &count, &pdev) >=
            VK_SUCCESS &&
         count == 1);
   gdpa = IPROC(GetDeviceProcAddr);

   const float priority = 1.0f;
   const VkDeviceQueueCreateInfo queue_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueCount = 1,
      .pQueuePriorities = &priority,
   };
   VkPhysicalDeviceVulkan12Features f12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .hostQueryReset = VK_TRUE,
      .timelineSemaphore = VK_TRUE,
   };
   const VkDeviceCreateInfo device_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &f12,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &queue_info,
   };
   const VkSemaphoreTypeCreateInfo type_info = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
      .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE,
   };
   const VkSemaphoreCreateInfo semaphore_info = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
      .pNext = &type_info,
   };
   const VkQueryPoolCreateInfo pool_info = {
      .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
      .queryType = VK_QUERY_TYPE_TIMESTAMP,
      .queryCount = 1,
   };

   bool ok = true;
   for (enum work w = SEMAPHORE; w <= NOTHING; ++w) {
      /* A new device each time: some of them get lost. */
      CHECK(IPROC(CreateDevice)(pdev, &device_info, NULL, &device) ==
            VK_SUCCESS);
      dev = hk_device_from_handle(device);
      if (w == SEMAPHORE)
         printf("%s\n", agx_chip_name(dev->dev.chip));
      dev->host_qcopy_enabled |= w == HOST_WRITE || w == NO_WRITE;
      PROC(GetDeviceQueue)(device, 0, 0, &queue);
      VkQueryPool handle;
      const VkCommandPoolCreateInfo command_pool_info = {
         .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      };
      CHECK(PROC(CreateCommandPool)(device, &command_pool_info, NULL,
                                    &command_pool) == VK_SUCCESS);
      CHECK(PROC(CreateSemaphore)(device, &semaphore_info, NULL, &semaphore) ==
            VK_SUCCESS);
      CHECK(PROC(CreateQueryPool)(device, &pool_info, NULL, &handle) ==
            VK_SUCCESS);
      pool = hk_query_pool_from_handle(handle);

      ok &= check(w, handle);

      if (w == SEMAPHORE && !done) {
         /* Only after a failure: let the submission go before the teardown. */
         skipped_ns = DONE_NS;
         before_sleep();
      }
      PROC(DeviceWaitIdle)(device);
      PROC(DestroyQueryPool)(device, handle, NULL);
      PROC(DestroyCommandPool)(device, command_pool, NULL);
      PROC(DestroySemaphore)(device, semaphore, NULL);
      PROC(DestroyDevice)(device, NULL);
   }
   IPROC(DestroyInstance)(instance, NULL);
   return !ok;
}
