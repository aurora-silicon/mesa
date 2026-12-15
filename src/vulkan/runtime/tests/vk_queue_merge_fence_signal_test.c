/* SPDX-License-Identifier: MIT */
/* The frame fence rides submit->signals[] next to user semaphores and is
 * marked on the submit (has_fence_signal) so drivers can exclude it from
 * signal-driven work. vk_queue_submits_merge() builds a fresh submit from
 * two staged ones, and this test pins that the merged object keeps the
 * flag: a two-batch vkQueueSubmit2 whose only signal is the fence must
 * still report signal_count - has_fence_signal == 0 to the driver. */
#include "vk_alloc.h"
#include "vk_command_buffer.h"
#include "vk_command_pool.h"
#include "vk_common_entrypoints.h"
#include "vk_fence.h"
#include "vk_physical_device.h"
#include "vk_queue.h"
#include "vk_sync.h"
#include "util/os_time.h"

#include <stdio.h>
#include <stdlib.h>

struct test_sync {
   struct vk_sync base;
   bool signalled;
};

static int entered;
static unsigned seen_calls, seen_cmds, seen_signals;
static bool seen_fence_flag;

static void
require(bool condition, const char *message)
{
   if (!condition) {
      fprintf(stderr, "%s\n", message);
      exit(EXIT_FAILURE);
   }
}

static void
wait_for(int *flag)
{
   int64_t deadline = os_time_get_nano() + 2 * ONE_SECOND_IN_NS;
   while (!p_atomic_read(flag)) {
      require(os_time_get_nano() < deadline, "host thread did not make progress");
      const struct timespec delay = {.tv_nsec = 1000000};
      thrd_sleep(&delay, NULL);
   }
}

static VkResult
record_submit(struct vk_queue *queue, struct vk_queue_submit *submit)
{
   p_atomic_inc(&seen_calls);
   seen_cmds = submit->command_buffer_count;
   seen_signals = submit->signal_count;
   seen_fence_flag = submit->has_fence_signal;
   p_atomic_set(&entered, 1);
   return VK_SUCCESS;
}

static VkResult
sync_init(struct vk_device *device, struct vk_sync *sync, uint64_t value)
{
   ((struct test_sync *)sync)->signalled = value != 0;
   return VK_SUCCESS;
}

static void
sync_finish(struct vk_device *device, struct vk_sync *sync)
{
}

static VkResult
sync_reset(struct vk_device *device, struct vk_sync *sync)
{
   ((struct test_sync *)sync)->signalled = false;
   return VK_SUCCESS;
}

static VkResult
sync_signal(struct vk_device *device, struct vk_sync *sync, uint64_t value)
{
   ((struct test_sync *)sync)->signalled = true;
   return VK_SUCCESS;
}

static VkResult
sync_wait(struct vk_device *device, struct vk_sync *sync, uint64_t value,
          enum vk_sync_wait_flags flags, uint64_t abs_timeout_ns)
{
   return ((struct test_sync *)sync)->signalled ? VK_SUCCESS : VK_TIMEOUT;
}

static const struct vk_sync_type test_sync_type = {
   .size = sizeof(struct test_sync),
   .features = VK_SYNC_FEATURE_BINARY | VK_SYNC_FEATURE_GPU_WAIT |
               VK_SYNC_FEATURE_CPU_WAIT | VK_SYNC_FEATURE_CPU_RESET |
               VK_SYNC_FEATURE_CPU_SIGNAL,
   .init = sync_init,
   .finish = sync_finish,
   .reset = sync_reset,
   .signal = sync_signal,
   .wait = sync_wait,
};

static struct vk_command_buffer *
new_cmd(struct vk_device *device, struct vk_command_pool *pool)
{
   struct vk_command_buffer *cmd = calloc(1, sizeof(*cmd));
   require(cmd != NULL, "command buffer allocation failed");
   vk_object_base_init(device, &cmd->base,
                       VK_OBJECT_TYPE_COMMAND_BUFFER);
   cmd->pool = pool;
   cmd->state = MESA_VK_COMMAND_BUFFER_STATE_EXECUTABLE;
   cmd->record_result = VK_SUCCESS;
   return cmd;
}

int
main(void)
{
   const struct vk_sync_type *sync_types[] = {&test_sync_type, NULL};
   struct vk_physical_device physical = {
      .supported_sync_types = sync_types,
   };
   vk_object_base_init(NULL, &physical.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);

   struct vk_device device = {
      .alloc = *vk_default_allocator(),
      .physical = &physical,
      .submit_mode = VK_QUEUE_SUBMIT_MODE_THREADED,
      .timeline_mode = VK_DEVICE_TIMELINE_MODE_NONE,
   };
   vk_object_base_init(NULL, &device.base, VK_OBJECT_TYPE_DEVICE);
   device._lost.reported = true;
   require(vk_device_queue_list_init(&device) == VK_SUCCESS,
           "queue list init failed");
   struct vk_queue queue;
   const VkDeviceQueueCreateInfo create = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueCount = 1,
   };
   require(vk_queue_init(&queue, &device, &create, 0) == VK_SUCCESS,
           "queue initialization failed");
   queue.driver_submit = record_submit;

   struct vk_command_pool pool = {.queue_family_index = 0};
   struct vk_command_buffer *cmd_a = new_cmd(&device, &pool);
   struct vk_command_buffer *cmd_b = new_cmd(&device, &pool);

   VkFence fence = VK_NULL_HANDLE;
   const VkFenceCreateInfo fence_info = {
      .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
   };
   require(vk_common_CreateFence(vk_device_to_handle(&device), &fence_info,
                                 NULL, &fence) == VK_SUCCESS,
           "fence creation failed");

   /* Two mergeable batches, fence on the call: the merge must carry
    * has_fence_signal so the driver sees no user signal. */
   const VkCommandBufferSubmitInfo cb_a = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
      .commandBuffer = vk_command_buffer_to_handle(cmd_a),
   };
   const VkCommandBufferSubmitInfo cb_b = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
      .commandBuffer = vk_command_buffer_to_handle(cmd_b),
   };
   const VkSubmitInfo2 submits[2] = {
      {
         .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
         .commandBufferInfoCount = 1,
         .pCommandBufferInfos = &cb_a,
      },
      {
         .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
         .commandBufferInfoCount = 1,
         .pCommandBufferInfos = &cb_b,
      },
   };
   require(vk_common_QueueSubmit2(vk_queue_to_handle(&queue), 2, submits,
                                fence) == VK_SUCCESS,
           "merged submission failed");
   wait_for(&entered);
   require(p_atomic_read(&seen_calls) == 1, "two mergeable batches did not merge");
   require(seen_cmds == 2, "merged submit did not carry both command buffers");
   require(seen_signals == 1, "merged submit lost the fence signal");
   require(seen_fence_flag, "merged submit lost has_fence_signal");
   require((int)seen_signals - (int)seen_fence_flag == 0,
           "fence counted as a user signal");

   /* vk_queue_finish drains the worker and drops the staged submission;
    * the fabricated queue has no driver-side completion, so the fence's
    * sync never signals — it is torn down after the queue releases it. */
   vk_queue_finish(&queue);
   vk_object_base_finish(&cmd_a->base);
   vk_object_base_finish(&cmd_b->base);
   free(cmd_a);
   free(cmd_b);
   vk_fence_destroy(&device, vk_fence_from_handle(fence), NULL);
   vk_device_queue_list_finish(&device);
   vk_object_base_finish(&device.base);
   vk_object_base_finish(&physical.base);
   printf("merged fence signal keeps has_fence_signal: PASS\n");
   return 0;
}
