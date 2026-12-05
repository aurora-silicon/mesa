/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Verify that standalone compute mipmap blits on AGX3B (G17P) record their
 * source and destination images in DRM_ASAHI_SET_COMPUTE_ATTACHMENTS across
 * all three compute blit paths:
 *   1. compressed exact-2x2 block-mip (hk_g17p_block_mip_region)
 *   2. compressed odd and compressed-to-plain raw writes (hk_compressed_mip_blit)
 *   3. uncompressed GPU-tiled even and odd downsamples (hk_g17p_compute_blit)
 *
 * Nothing executes on the GPU, so the test runs under the no-op DRM shim and
 * inspects the submitted command stream via ASAHI_SHIM_SUBMIT_LOG.
 */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <vulkan/vulkan.h>

#define CHECK(call)                                                            \
   do {                                                                        \
      VkResult r_ = (call);                                                    \
      if (r_ != VK_SUCCESS) {                                                  \
         fprintf(stderr, "FAIL: %s: %d\n", #call, r_);                         \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

/* sizeof(struct drm_asahi_attachment) == 24 bytes in the UAPI */
#define ATTACHMENT_BYTES 24u

static VkPhysicalDevice pdev;
static VkDevice dev;
static VkQueue queue;
static VkCommandPool pool;

static uint32_t
memory_type(uint32_t bits, VkMemoryPropertyFlags flags)
{
   VkPhysicalDeviceMemoryProperties mp;
   vkGetPhysicalDeviceMemoryProperties(pdev, &mp);
   for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
      if ((bits & (1u << i)) &&
          (mp.memoryTypes[i].propertyFlags & flags) == flags)
         return i;
   }
   fprintf(stderr, "FAIL: no memory type for %#x\n", flags);
   exit(1);
}

static VkImage
image_create(uint32_t w, uint32_t h, uint32_t levels, VkImageUsageFlags usage,
             VkDeviceMemory *mem_out)
{
   const VkImageCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .extent = {w, h, 1},
      .mipLevels = levels,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = usage,
   };
   VkImage image;
   CHECK(vkCreateImage(dev, &info, NULL, &image));
   VkMemoryRequirements req;
   vkGetImageMemoryRequirements(dev, image, &req);
   const VkMemoryAllocateInfo alloc = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = req.size,
      .memoryTypeIndex =
         memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT),
   };
   CHECK(vkAllocateMemory(dev, &alloc, NULL, mem_out));
   CHECK(vkBindImageMemory(dev, image, *mem_out, 0));
   return image;
}

static void
check_blit_submit(const char *name, const char *log_path, VkImage src,
                  uint32_t src_level, uint32_t sw, uint32_t sh, VkImage dst,
                  uint32_t dst_level, uint32_t dw, uint32_t dh,
                  unsigned expected_attachments)
{
   FILE *trunc = fopen(log_path, "w");
   if (!trunc) {
      perror("fopen");
      exit(1);
   }
   fclose(trunc);

   const VkCommandBufferAllocateInfo cai = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   VkCommandBuffer cmd;
   CHECK(vkAllocateCommandBuffers(dev, &cai, &cmd));

   const VkCommandBufferBeginInfo bi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
   };
   CHECK(vkBeginCommandBuffer(cmd, &bi));

   const VkImageBlit blit = {
      .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, src_level, 0, 1},
      .srcOffsets = {{0, 0, 0}, {(int32_t)sw, (int32_t)sh, 1}},
      .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, dst_level, 0, 1},
      .dstOffsets = {{0, 0, 0}, {(int32_t)dw, (int32_t)dh, 1}},
   };
   vkCmdBlitImage(cmd, src, VK_IMAGE_LAYOUT_GENERAL, dst,
                  VK_IMAGE_LAYOUT_GENERAL, 1, &blit, VK_FILTER_LINEAR);
   CHECK(vkEndCommandBuffer(cmd));

   const VkSubmitInfo si = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1,
      .pCommandBuffers = &cmd,
   };
   CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
   CHECK(vkQueueWaitIdle(queue));
   vkFreeCommandBuffers(dev, pool, 1, &cmd);

   FILE *log = fopen(log_path, "r");
   if (!log) {
      perror("fopen");
      exit(1);
   }

   unsigned compute_cmds = 0;
   unsigned render_cmds = 0;
   unsigned att_cmds = 0;
   unsigned att_size = 0;
   char line[512];
   while (fgets(line, sizeof(line), log)) {
      if (strstr(line, "  cmd compute "))
         compute_cmds++;
      else if (strstr(line, "  cmd render "))
         render_cmds++;
      else if (strstr(line, "  cmd set-compute-attachments ")) {
         unsigned type = 0, size = 0;
         if (sscanf(line, "  cmd set-compute-attachments type=%u size=%u",
                    &type, &size) == 2) {
            att_cmds++;
            att_size = size;
         }
      }
   }
   fclose(log);

   const unsigned want_size = expected_attachments * ATTACHMENT_BYTES;
   if (compute_cmds != 1 || render_cmds != 0 || att_cmds != 1 ||
       att_size != want_size) {
      fprintf(stderr,
              "FAIL: %s: compute=%u (want 1) render=%u (want 0) "
              "set-compute-attachments=%u (want 1) size=%u (want %u)\n",
              name, compute_cmds, render_cmds, att_cmds, att_size, want_size);
      exit(1);
   }
   printf("PASS: %s (compute=%u, set-compute-attachments size=%u)\n", name,
          compute_cmds, att_size);
}

int
main(void)
{
   const char *tmpdir = getenv("TMPDIR");
   if (!tmpdir || !*tmpdir)
      tmpdir = "/tmp";
   char log_path[256];
   snprintf(log_path, sizeof(log_path), "%s/brl-mip-blit-att-XXXXXX", tmpdir);
   int fd = mkstemp(log_path);
   if (fd < 0) {
      perror("mkstemp");
      return 1;
   }
   close(fd);
   setenv("ASAHI_SHIM_SUBMIT_LOG", log_path, 1);

   const VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .apiVersion = VK_API_VERSION_1_3,
   };
   const VkInstanceCreateInfo ici = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app,
   };
   VkInstance instance;
   CHECK(vkCreateInstance(&ici, NULL, &instance));
   uint32_t count = 1;
   CHECK(vkEnumeratePhysicalDevices(instance, &count, &pdev));

   const float priority = 1.0f;
   const VkDeviceQueueCreateInfo qci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueCount = 1,
      .pQueuePriorities = &priority,
   };
   const VkDeviceCreateInfo dci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &qci,
   };
   CHECK(vkCreateDevice(pdev, &dci, NULL, &dev));
   vkGetDeviceQueue(dev, 0, 0, &queue);

   const VkCommandPoolCreateInfo pci = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
   };
   CHECK(vkCreateCommandPool(dev, &pci, NULL, &pool));

   const VkImageUsageFlags comp_usage =
      VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
      VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
   const VkImageUsageFlags plain_usage = comp_usage | VK_IMAGE_USAGE_STORAGE_BIT;

   VkDeviceMemory comp_even_mem, comp_odd_mem, plain_even_mem, plain_odd_src_mem,
      plain_odd_dst_mem;
   VkImage comp_even = image_create(256, 256, 2, comp_usage, &comp_even_mem);
   VkImage comp_odd = image_create(129, 127, 2, comp_usage, &comp_odd_mem);
   VkImage plain_even = image_create(256, 256, 2, plain_usage, &plain_even_mem);
   VkImage plain_odd_src =
      image_create(129, 127, 1, plain_usage, &plain_odd_src_mem);
   VkImage plain_odd_dst =
      image_create(64, 63, 1, plain_usage, &plain_odd_dst_mem);

   /* 1. Compressed exact-2x2 block-mip (hk_g17p_block_mip_region), same image */
   check_blit_submit("compressed-block-mip-same-image", log_path, comp_even, 0,
                     256, 256, comp_even, 1, 128, 128, 1);

   /* 2. Compressed odd raw-write (hk_compressed_mip_blit), same image */
   check_blit_submit("compressed-odd-raw-same-image", log_path, comp_odd, 0,
                     129, 127, comp_odd, 1, 64, 63, 1);

   /* 3. Compressed-to-plain raw-write (hk_compressed_mip_blit), two images */
   check_blit_submit("compressed-to-plain-two-images", log_path, comp_even, 0,
                     256, 256, plain_even, 1, 128, 128, 2);

   /* 4. Uncompressed GPU-tiled even (hk_g17p_compute_blit), same image */
   check_blit_submit("plain-even-same-image", log_path, plain_even, 0, 256, 256,
                     plain_even, 1, 128, 128, 1);

   /* 5. Uncompressed GPU-tiled odd (hk_g17p_compute_blit), two images */
   check_blit_submit("plain-odd-two-images", log_path, plain_odd_src, 0, 129,
                     127, plain_odd_dst, 0, 64, 63, 2);

   vkDestroyImage(dev, comp_even, NULL);
   vkDestroyImage(dev, comp_odd, NULL);
   vkDestroyImage(dev, plain_even, NULL);
   vkDestroyImage(dev, plain_odd_src, NULL);
   vkDestroyImage(dev, plain_odd_dst, NULL);
   vkFreeMemory(dev, comp_even_mem, NULL);
   vkFreeMemory(dev, comp_odd_mem, NULL);
   vkFreeMemory(dev, plain_even_mem, NULL);
   vkFreeMemory(dev, plain_odd_src_mem, NULL);
   vkFreeMemory(dev, plain_odd_dst_mem, NULL);
   vkDestroyCommandPool(dev, pool, NULL);
   vkDestroyDevice(dev, NULL);
   vkDestroyInstance(instance, NULL);
   unlink(log_path);
   return 0;
}
