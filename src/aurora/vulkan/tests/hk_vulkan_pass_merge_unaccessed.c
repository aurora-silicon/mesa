/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * A pass that leaves a render target alone (LOAD_OP_NONE, STORE_OP_NONE) keeps
 * the tiles of the pass before it, whichever target that one wrote. DXVK
 * records this on tilers when a game leaves a target bound for draws that only
 * test depth, with the draws in a secondary command buffer.
 *
 * Pass 1 writes target A and depth. Pass 2 loads the depth and has target B
 * bound to the same slot. A must have pass 1's colour afterwards, even if the
 * draw of pass 2 writes the slot, and B must keep its contents if it doesn't.
 *
 * Usage: hk-vulkan-pass-merge-unaccessed [--shim]
 * --shim checks only that the passes merged, from the frame anatomy.
 */

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <vulkan/vulkan.h>

#include "hk_vulkan_pass_merge_barrier_layout_vert.spv.h"
#include "hk_vulkan_pass_merge_barrier_layout_frag_write1.spv.h"

#define SIZE 64u
#define COLOR VK_FORMAT_R8G8B8A8_UNORM
#define DEPTH VK_FORMAT_D32_SFLOAT

#define VK_CHECK(call)                                                         \
   do {                                                                        \
      const VkResult _r = (call);                                              \
      if (_r != VK_SUCCESS) {                                                  \
         fprintf(stderr, "VK_CHECK failed at line %d: %d\n", __LINE__, _r);    \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

static VkPhysicalDevice phys;
static VkDevice dev;
static VkQueue queue;
static VkCommandPool pool;
static VkPipelineLayout layout;
static VkShaderModule vert, frag;

struct image {
   VkImage image;
   VkDeviceMemory mem;
   VkImageView view;
};

static VkDeviceMemory
alloc(VkMemoryRequirements req, VkMemoryPropertyFlags flags)
{
   VkPhysicalDeviceMemoryProperties mp;
   vkGetPhysicalDeviceMemoryProperties(phys, &mp);
   for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
      if (!(req.memoryTypeBits & (1u << i)) ||
          (mp.memoryTypes[i].propertyFlags & flags) != flags)
         continue;
      const VkMemoryAllocateInfo ai = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
         .allocationSize = req.size,
         .memoryTypeIndex = i,
      };
      VkDeviceMemory mem;
      VK_CHECK(vkAllocateMemory(dev, &ai, NULL, &mem));
      return mem;
   }
   fprintf(stderr, "no matching memory type\n");
   exit(1);
}

static struct image
create_image(VkFormat format, VkImageUsageFlags usage, VkImageAspectFlags aspect)
{
   struct image r;
   const VkImageCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = format,
      .extent = {SIZE, SIZE, 1},
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .usage = usage,
   };
   VK_CHECK(vkCreateImage(dev, &ci, NULL, &r.image));
   VkMemoryRequirements req;
   vkGetImageMemoryRequirements(dev, r.image, &req);
   r.mem = alloc(req, 0);
   VK_CHECK(vkBindImageMemory(dev, r.image, r.mem, 0));
   const VkImageViewCreateInfo vci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = r.image,
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = format,
      .subresourceRange = {aspect, 0, 1, 0, 1},
   };
   VK_CHECK(vkCreateImageView(dev, &vci, NULL, &r.view));
   return r;
}

static void
destroy_image(struct image r)
{
   vkDestroyImageView(dev, r.view, NULL);
   vkDestroyImage(dev, r.image, NULL);
   vkFreeMemory(dev, r.mem, NULL);
}

static VkPipeline
create_pipeline(VkColorComponentFlags write_mask, bool depth_write)
{
   const VkPipelineShaderStageCreateInfo stages[] = {
      {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_VERTEX_BIT,
         .module = vert,
         .pName = "main",
      },
      {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
         .module = frag,
         .pName = "main",
      },
   };
   const VkPipelineVertexInputStateCreateInfo vi = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
   };
   const VkPipelineInputAssemblyStateCreateInfo ia = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
      .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
   };
   const VkViewport viewport = {0, 0, SIZE, SIZE, 0, 1};
   const VkRect2D scissor = {{0, 0}, {SIZE, SIZE}};
   const VkPipelineViewportStateCreateInfo vp = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
      .viewportCount = 1,
      .pViewports = &viewport,
      .scissorCount = 1,
      .pScissors = &scissor,
   };
   const VkPipelineRasterizationStateCreateInfo rs = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
      .lineWidth = 1,
   };
   const VkPipelineMultisampleStateCreateInfo ms = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
      .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
   };
   const VkPipelineDepthStencilStateCreateInfo ds = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
      .depthTestEnable = VK_TRUE,
      .depthWriteEnable = depth_write,
      .depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL,
   };
   const VkPipelineColorBlendAttachmentState blend = {
      .colorWriteMask = write_mask,
   };
   const VkPipelineColorBlendStateCreateInfo cb = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
      .attachmentCount = 1,
      .pAttachments = &blend,
   };
   const VkFormat format = COLOR;
   const VkPipelineRenderingCreateInfo ri = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
      .colorAttachmentCount = 1,
      .pColorAttachmentFormats = &format,
      .depthAttachmentFormat = DEPTH,
   };
   const VkGraphicsPipelineCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = &ri,
      .stageCount = 2,
      .pStages = stages,
      .pVertexInputState = &vi,
      .pInputAssemblyState = &ia,
      .pViewportState = &vp,
      .pRasterizationState = &rs,
      .pMultisampleState = &ms,
      .pDepthStencilState = &ds,
      .pColorBlendState = &cb,
      .layout = layout,
   };
   VkPipeline p;
   VK_CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &ci, NULL, &p));
   return p;
}

static VkCommandBuffer
begin_cmd(VkCommandBufferLevel level)
{
   const VkCommandBufferAllocateInfo ai = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool,
      .level = level,
      .commandBufferCount = 1,
   };
   VkCommandBuffer cmd;
   VK_CHECK(vkAllocateCommandBuffers(dev, &ai, &cmd));

   const VkFormat format = COLOR;
   const VkCommandBufferInheritanceRenderingInfo rendering = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_RENDERING_INFO,
      .colorAttachmentCount = 1,
      .pColorAttachmentFormats = &format,
      .depthAttachmentFormat = DEPTH,
      .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
   };
   const VkCommandBufferInheritanceInfo inheritance = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO,
      .pNext = &rendering,
   };
   const bool secondary = level == VK_COMMAND_BUFFER_LEVEL_SECONDARY;
   const VkCommandBufferBeginInfo bi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags =
         secondary ? VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT : 0,
      .pInheritanceInfo = secondary ? &inheritance : NULL,
   };
   VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
   return cmd;
}

/* One pass with one draw, in a secondary command buffer or inline. */
static void
record_pass(VkCommandBuffer cmd, const VkRenderingAttachmentInfo *color,
            const VkRenderingAttachmentInfo *depth, VkPipeline pipeline,
            bool secondary)
{
   VkCommandBuffer draws = cmd;
   if (secondary) {
      draws = begin_cmd(VK_COMMAND_BUFFER_LEVEL_SECONDARY);
      vkCmdBindPipeline(draws, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
      vkCmdDraw(draws, 3, 1, 0, 0);
      VK_CHECK(vkEndCommandBuffer(draws));
   }
   const VkRenderingInfo ri = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .flags =
         secondary ? VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT : 0,
      .renderArea = {{0, 0}, {SIZE, SIZE}},
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = color,
      .pDepthAttachment = depth,
   };
   vkCmdBeginRendering(cmd, &ri);
   if (secondary) {
      vkCmdExecuteCommands(cmd, 1, &draws);
   } else {
      vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
      vkCmdDraw(cmd, 3, 1, 0, 0);
   }
   vkCmdEndRendering(cmd);
}

static void
barrier(VkCommandBuffer cmd, VkPipelineStageFlags2 src, VkAccessFlags2 src_access,
        VkPipelineStageFlags2 dst, VkAccessFlags2 dst_access)
{
   const VkMemoryBarrier2 mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = src,
      .srcAccessMask = src_access,
      .dstStageMask = dst,
      .dstAccessMask = dst_access,
   };
   const VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &mb,
   };
   vkCmdPipelineBarrier2(cmd, &dep);
}

static bool
is_near(const uint8_t *px, unsigned r, unsigned g, unsigned b)
{
   return abs((int)px[0] - (int)r) <= 1 && abs((int)px[1] - (int)g) <= 1 &&
          abs((int)px[2] - (int)b) <= 1;
}

static bool
run(const char *name, bool secondary, bool writes, bool shim)
{
   const VkImageUsageFlags usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                   VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                   VK_IMAGE_USAGE_TRANSFER_DST_BIT;
   struct image a = create_image(COLOR, usage, VK_IMAGE_ASPECT_COLOR_BIT);
   struct image b = create_image(COLOR, usage, VK_IMAGE_ASPECT_COLOR_BIT);
   struct image z =
      create_image(DEPTH, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                   VK_IMAGE_ASPECT_DEPTH_BIT);
   /* Pass 1 writes only depth, so A keeps its clear colour. */
   VkPipeline first = create_pipeline(0, true);
   VkPipeline second = create_pipeline(writes ? 0xf : 0, false);

   const VkBufferCreateInfo bci = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = 2 * SIZE * SIZE * 4,
      .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
   };
   VkBuffer buf;
   VK_CHECK(vkCreateBuffer(dev, &bci, NULL, &buf));
   VkMemoryRequirements req;
   vkGetBufferMemoryRequirements(dev, buf, &req);
   VkDeviceMemory mem = alloc(req, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                      VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
   VK_CHECK(vkBindBufferMemory(dev, buf, mem, 0));

   VkCommandBuffer cmd = begin_cmd(VK_COMMAND_BUFFER_LEVEL_PRIMARY);
   VkImageMemoryBarrier2 init[3];
   const VkImage images[3] = {a.image, b.image, z.image};
   for (unsigned i = 0; i < 3; ++i) {
      init[i] = (VkImageMemoryBarrier2){
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
         .dstAccessMask =
            VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
         .newLayout = VK_IMAGE_LAYOUT_GENERAL,
         .image = images[i],
         .subresourceRange = {i == 2 ? VK_IMAGE_ASPECT_DEPTH_BIT
                                     : VK_IMAGE_ASPECT_COLOR_BIT,
                              0, 1, 0, 1},
      };
   }
   const VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 3,
      .pImageMemoryBarriers = init,
   };
   vkCmdPipelineBarrier2(cmd, &dep);
   const VkImageSubresourceRange range = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
   const VkClearColorValue red = {.float32 = {1, 0, 0, 1}};
   vkCmdClearColorImage(cmd, b.image, VK_IMAGE_LAYOUT_GENERAL, &red, 1, &range);
   barrier(cmd, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
           VK_ACCESS_2_TRANSFER_WRITE_BIT,
           VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
           VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
              VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);

   VkRenderingAttachmentInfo color = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = a.view,
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      .clearValue.color.float32 = {0, 1, 0, 1},
   };
   VkRenderingAttachmentInfo depth = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = z.view,
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      .clearValue.depthStencil.depth = 1,
   };
   record_pass(cmd, &color, &depth, first, secondary);

   barrier(cmd,
           VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
              VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
           VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
           VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
              VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
           VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT);

   color.imageView = b.view;
   color.loadOp = VK_ATTACHMENT_LOAD_OP_NONE;
   color.storeOp = VK_ATTACHMENT_STORE_OP_NONE;
   depth.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
   depth.storeOp = VK_ATTACHMENT_STORE_OP_NONE;
   record_pass(cmd, &color, &depth, second, secondary);

   barrier(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
           VK_ACCESS_2_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
           VK_ACCESS_2_TRANSFER_READ_BIT);
   for (unsigned i = 0; i < 2; ++i) {
      const VkBufferImageCopy copy = {
         .bufferOffset = i * SIZE * SIZE * 4,
         .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
         .imageExtent = {SIZE, SIZE, 1},
      };
      vkCmdCopyImageToBuffer(cmd, images[i], VK_IMAGE_LAYOUT_GENERAL, buf, 1,
                             &copy);
   }
   barrier(cmd, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
           VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_HOST_BIT,
           VK_ACCESS_2_HOST_READ_BIT);
   VK_CHECK(vkEndCommandBuffer(cmd));

   bool ok = true;
   if (!shim) {
      const VkSubmitInfo si = {
         .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
         .commandBufferCount = 1,
         .pCommandBuffers = &cmd,
      };
      VK_CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
      VK_CHECK(vkQueueWaitIdle(queue));
      const uint8_t *px;
      VK_CHECK(vkMapMemory(dev, mem, 0, VK_WHOLE_SIZE, 0, (void **)&px));
      for (unsigned i = 0; ok && i < SIZE * SIZE; ++i) {
         const uint8_t *pa = px + i * 4, *pb = pa + SIZE * SIZE * 4;
         if (!is_near(pa, 0, 255, 0)) {
            fprintf(stderr, "FAIL %s: pass 1 target at %u,%u is %u,%u,%u\n",
                    name, i % SIZE, i / SIZE, pa[0], pa[1], pa[2]);
            ok = false;
         } else if (!writes && !is_near(pb, 255, 0, 0)) {
            fprintf(stderr, "FAIL %s: untouched target at %u,%u is %u,%u,%u\n",
                    name, i % SIZE, i / SIZE, pb[0], pb[1], pb[2]);
            ok = false;
         }
      }
      vkUnmapMemory(dev, mem);
   }

   vkDestroyPipeline(dev, second, NULL);
   vkDestroyPipeline(dev, first, NULL);
   VK_CHECK(vkResetCommandPool(dev, pool, 0));
   vkDestroyBuffer(dev, buf, NULL);
   vkFreeMemory(dev, mem, NULL);
   destroy_image(z);
   destroy_image(b);
   destroy_image(a);
   if (ok)
      printf("PASS %s\n", name);
   return ok;
}

static VkShaderModule
create_module(const uint32_t *code, size_t size)
{
   const VkShaderModuleCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = size,
      .pCode = code,
   };
   VkShaderModule m;
   VK_CHECK(vkCreateShaderModule(dev, &ci, NULL, &m));
   return m;
}

/* Every case has one pair of passes, and each pair has to merge. */
static bool
check_merges(const char *path, unsigned cases)
{
   FILE *f = fopen(path, "r");
   if (!f) {
      perror(path);
      return false;
   }
   char line[4096];
   unsigned merged = 0;
   while (fgets(line, sizeof(line), f)) {
      if (strstr(line, "pass-merge continue:"))
         merged++;
      else if (strstr(line, "pass-merge end:") ||
               strstr(line, "pass-merge split:"))
         fputs(line, stderr);
   }
   fclose(f);
   if (merged != cases)
      fprintf(stderr, "FAIL: %u of %u pairs of passes merged\n", merged, cases);
   return merged == cases;
}

int
main(int argc, char **argv)
{
   const bool shim = argc == 2 && !strcmp(argv[1], "--shim");
   if (argc > 1 && !shim) {
      fprintf(stderr, "Usage: %s [--shim]\n", argv[0]);
      return 2;
   }

   char notes[] = "/tmp/hk-pass-merge-unaccessed-XXXXXX";
   if (shim) {
      const int fd = mkstemp(notes);
      if (fd < 0) {
         perror("mkstemp");
         return 1;
      }
      close(fd);
      setenv("BRL_FRAME_ANATOMY", notes, 1);
      setenv("BRL_FRAME_ANATOMY_MERGE_NOTES", "1", 1);
   }

   const VkApplicationInfo ai = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .apiVersion = VK_API_VERSION_1_4,
   };
   const VkInstanceCreateInfo ici = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &ai,
   };
   VkInstance instance;
   VK_CHECK(vkCreateInstance(&ici, NULL, &instance));
   uint32_t count = 1;
   const VkResult r = vkEnumeratePhysicalDevices(instance, &count, &phys);
   if ((r != VK_SUCCESS && r != VK_INCOMPLETE) || !count) {
      fprintf(stderr, "no device\n");
      return 1;
   }

   const float priority = 1;
   const VkDeviceQueueCreateInfo qci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueCount = 1,
      .pQueuePriorities = &priority,
   };
   const char *const extensions[] = {VK_KHR_LOAD_STORE_OP_NONE_EXTENSION_NAME};
   VkPhysicalDeviceVulkan13Features f13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .synchronization2 = VK_TRUE,
      .dynamicRendering = VK_TRUE,
   };
   const VkDeviceCreateInfo dci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &f13,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &qci,
      .enabledExtensionCount = 1,
      .ppEnabledExtensionNames = extensions,
   };
   VK_CHECK(vkCreateDevice(phys, &dci, NULL, &dev));
   vkGetDeviceQueue(dev, 0, 0, &queue);
   const VkCommandPoolCreateInfo pci = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
   };
   VK_CHECK(vkCreateCommandPool(dev, &pci, NULL, &pool));
   const VkPipelineLayoutCreateInfo lci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
   };
   VK_CHECK(vkCreatePipelineLayout(dev, &lci, NULL, &layout));
   vert = create_module(vert_spv, sizeof(vert_spv));
   frag = create_module(frag_write1_spv, sizeof(frag_write1_spv));

   static const struct {
      const char *name;
      bool secondary, writes;
   } cases[] = {
      {"inline_masked", false, false},
      {"inline_written", false, true},
      {"secondary_masked", true, false},
      {"secondary_written", true, true},
   };
   const unsigned case_count = sizeof(cases) / sizeof(cases[0]);
   bool ok = true;
   for (unsigned i = 0; i < case_count; ++i)
      ok &= run(cases[i].name, cases[i].secondary, cases[i].writes, shim);

   vkDestroyShaderModule(dev, frag, NULL);
   vkDestroyShaderModule(dev, vert, NULL);
   vkDestroyPipelineLayout(dev, layout, NULL);
   vkDestroyCommandPool(dev, pool, NULL);
   vkDestroyDevice(dev, NULL);
   vkDestroyInstance(instance, NULL);

   if (shim) {
      ok &= check_merges(notes, case_count);
      unlink(notes);
   }
   return ok ? 0 : 1;
}
