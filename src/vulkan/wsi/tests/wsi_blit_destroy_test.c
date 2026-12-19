/* SPDX-License-Identifier: MIT */

#include <stdlib.h>

#include "vk_device.h"
#include "vk_queue.h"
#include "wsi_common_entrypoints.h"
#include "wsi_common_private.h"

struct test_device {
   struct vk_device vk;
   VkFence fences[3];
   unsigned waits;
   bool lost;
   bool destroyed;
};

struct test_swapchain {
   struct wsi_swapchain base;
   struct wsi_image images[3];
};

static VKAPI_ATTR VkResult VKAPI_CALL
wait_for_fences(VkDevice device, uint32_t count, const VkFence *fences,
                VkBool32 wait_all, uint64_t timeout)
{
   VK_FROM_HANDLE(vk_device, vk, device);
   struct test_device *test = container_of(vk, struct test_device, vk);
   /* Image 0 was never accepted. The other two share this swapchain. */
   if (count != 1 || !wait_all || timeout != UINT64_MAX || test->destroyed ||
       test->waits >= 2 || fences != &test->fences[test->waits + 1])
      abort();

   test->waits++;
   return test->lost ? VK_ERROR_DEVICE_LOST : VK_SUCCESS;
}

static struct wsi_image *
get_image(struct wsi_swapchain *chain, uint32_t index)
{
   struct test_swapchain *test = container_of(chain, struct test_swapchain, base);
   return &test->images[index];
}

static VkResult
destroy(struct wsi_swapchain *chain, const VkAllocationCallbacks *alloc)
{
   VK_FROM_HANDLE(vk_device, vk, chain->device);
   struct test_device *test = container_of(vk, struct test_device, vk);
   unsigned expected = chain->blit.queue == NULL ? 0 : (test->lost ? 1 : 2);
   if (test->waits != expected || test->destroyed || alloc != &vk->alloc)
      abort();

   test->destroyed = true;
   return VK_SUCCESS;
}

static void
run(bool separate_queue, bool lost)
{
   struct test_device dev = {.lost = lost};
   vk_object_base_init(&dev.vk, &dev.vk.base, VK_OBJECT_TYPE_DEVICE);

   const struct wsi_device wsi = {.WaitForFences = wait_for_fences};
   struct vk_queue blit_queue;
   struct test_swapchain test = {
      .base = {
         .device = vk_device_to_handle(&dev.vk),
         .wsi = &wsi,
         .blit.queue = separate_queue ? &blit_queue : NULL,
         .image_count = ARRAY_SIZE(dev.fences),
         .fences = dev.fences,
         .destroy = destroy,
         .get_wsi_image = get_image,
      },
      .images = {
         {0},
         {.blit_fence_submitted = true},
         {.blit_fence_submitted = true},
      },
   };
   vk_object_base_init(&dev.vk, &test.base.base, VK_OBJECT_TYPE_SWAPCHAIN_KHR);

   wsi_DestroySwapchainKHR(test.base.device,
                           wsi_swapchain_to_handle(&test.base), NULL);
   if (!dev.destroyed)
      abort();
   vk_object_base_finish(&test.base.base);
   vk_object_base_finish(&dev.vk.base);
}

int
main(void)
{
   run(true, false);
   run(true, true);
   run(false, false);
   return 0;
}
