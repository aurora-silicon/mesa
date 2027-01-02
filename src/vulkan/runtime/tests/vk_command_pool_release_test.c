/* SPDX-License-Identifier: MIT */

#include "vk_alloc.h"
#include "vk_command_buffer.h"
#include "vk_command_pool.h"
#include "vk_common_entrypoints.h"
#include "vk_device.h"
#include "vk_instance.h"
#include "vk_physical_device.h"

#include <stdio.h>
#include <stdlib.h>

struct test_command_buffer {
   struct vk_command_buffer vk;
   void *resource;
};

static unsigned creates, destroys, releases;

static void
require(bool ok, const char *message)
{
   if (!ok) {
      fprintf(stderr, "%s\n", message);
      abort();
   }
}

static VkResult
test_create(struct vk_command_pool *pool, VkCommandBufferLevel level,
            struct vk_command_buffer **out)
{
   struct test_command_buffer *cmd = calloc(1, sizeof(*cmd));
   if (!cmd)
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   VkResult result = vk_command_buffer_init(pool, &cmd->vk,
                                             pool->command_buffer_ops, level);
   if (result != VK_SUCCESS) {
      free(cmd);
      return result;
   }
   creates++;
   *out = &cmd->vk;
   return VK_SUCCESS;
}

static void
test_reset(struct vk_command_buffer *vk, VkCommandBufferResetFlags flags)
{
   struct test_command_buffer *cmd =
      container_of(vk, struct test_command_buffer, vk);
   if (cmd->resource && (flags & VK_COMMAND_BUFFER_RESET_RELEASE_RESOURCES_BIT)) {
      free(cmd->resource);
      cmd->resource = NULL;
      releases++;
   }
   vk_command_buffer_reset(vk);
}

static void
test_destroy(struct vk_command_buffer *vk)
{
   struct test_command_buffer *cmd =
      container_of(vk, struct test_command_buffer, vk);
   free(cmd->resource);
   vk_command_buffer_finish(vk);
   free(cmd);
   destroys++;
}

static const struct vk_command_buffer_ops ops = {
   .create = test_create,
   .reset = test_reset,
   .destroy = test_destroy,
};

static void
allocate_pair(struct vk_device *device, struct vk_command_pool *pool,
              VkCommandBufferLevel level, VkCommandBuffer buffers[2])
{
   const VkCommandBufferAllocateInfo info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = vk_command_pool_to_handle(pool),
      .level = level,
      .commandBufferCount = 2,
   };
   require(vk_common_AllocateCommandBuffers(vk_device_to_handle(device),
                                            &info, buffers) == VK_SUCCESS,
           "allocate command buffers");
   for (unsigned i = 0; i < 2; i++) {
      struct vk_command_buffer *vk = vk_command_buffer_from_handle(buffers[i]);
      struct test_command_buffer *cmd =
         container_of(vk, struct test_command_buffer, vk);
      cmd->resource = malloc(1);
      require(cmd->resource != NULL, "allocate mock retained resource");
      vk->state = MESA_VK_COMMAND_BUFFER_STATE_EXECUTABLE;
   }
}

int
main(void)
{
   struct vk_instance instance = {0};
   vk_object_base_instance_init(&instance, &instance.base, VK_OBJECT_TYPE_INSTANCE);
   (void)vk_instance_to_handle(&instance);
   list_inithead(&instance.debug_utils.callbacks);
   list_inithead(&instance.debug_utils.instance_callbacks);
   list_inithead(&instance.debug_report.callbacks);
   struct vk_physical_device pdev = {.instance = &instance};
   struct vk_device device = {
      .physical = &pdev,
      .alloc = *vk_default_allocator(),
      .command_buffer_ops = &ops,
      .dispatch_table.AllocateCommandBuffers = vk_common_AllocateCommandBuffers,
      .dispatch_table.ResetCommandBuffer = vk_common_ResetCommandBuffer,
   };
   vk_object_base_init(&device, &device.base, VK_OBJECT_TYPE_DEVICE);

   struct vk_command_pool pool;
   const VkCommandPoolCreateInfo create = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
   };
   require(vk_command_pool_init(&device, &pool, &create, NULL) == VK_SUCCESS,
           "pool init");
   require(pool.recycle_command_buffers, "common pool is not recycling");

   VkCommandBuffer prim[2], sec[2];
   allocate_pair(&device, &pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, prim);
   allocate_pair(&device, &pool, VK_COMMAND_BUFFER_LEVEL_SECONDARY, sec);
   VkCommandPool handle = vk_command_pool_to_handle(&pool);
   VkDevice dev = vk_device_to_handle(&device);

   vk_common_FreeCommandBuffers(dev, handle, 1, &prim[1]);
   vk_common_FreeCommandBuffers(dev, handle, 1, &sec[1]);
   require(creates == 4 && destroys == 0 && releases == 2,
           "free should recycle objects, releasing their prior recordings");

   require(vk_common_ResetCommandPool(dev, handle, 0) == VK_SUCCESS,
           "ordinary pool reset failed");
   require(destroys == 0 && releases == 2 &&
           !list_is_empty(&pool.free_command_buffers[VK_COMMAND_BUFFER_LEVEL_PRIMARY]) &&
           !list_is_empty(&pool.free_command_buffers[VK_COMMAND_BUFFER_LEVEL_SECONDARY]),
           "ordinary reset should retain reusable resources and objects");
   require(vk_command_buffer_from_handle(prim[0])->state ==
              MESA_VK_COMMAND_BUFFER_STATE_INITIAL &&
           vk_command_buffer_from_handle(sec[0])->state ==
              MESA_VK_COMMAND_BUFFER_STATE_INITIAL,
           "ordinary reset did not transition live buffers");

   require(vk_common_ResetCommandBuffer(prim[0],
              VK_COMMAND_BUFFER_RESET_RELEASE_RESOURCES_BIT) == VK_SUCCESS,
           "explicit release of initial command buffer failed");
   require(releases == 3 && destroys == 0,
           "explicit release skipped retained memory of an initial buffer");

   require(vk_common_ResetCommandPool(dev, handle,
              VK_COMMAND_POOL_RESET_RELEASE_RESOURCES_BIT) == VK_SUCCESS,
           "pool release failed");
   require(releases == 4 && destroys == 2 &&
           list_is_empty(&pool.free_command_buffers[VK_COMMAND_BUFFER_LEVEL_PRIMARY]) &&
           list_is_empty(&pool.free_command_buffers[VK_COMMAND_BUFFER_LEVEL_SECONDARY]),
           "pool release did not free live retained resources and recycled objects");
   require(vk_command_buffer_from_handle(prim[0])->state ==
              MESA_VK_COMMAND_BUFFER_STATE_INITIAL &&
           vk_command_buffer_from_handle(sec[0])->state ==
              MESA_VK_COMMAND_BUFFER_STATE_INITIAL,
           "pool release must preserve live command buffer handles");

   vk_command_pool_finish(&pool);
   require(destroys == creates, "pool destruction leaked command buffer objects");
   vk_object_base_finish(&device.base);
   vk_object_base_finish(&instance.base);
   puts("PASS: ordinary vs release command pool and initial command buffer reset");
   return EXIT_SUCCESS;
}
