/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * A draw with rasterizer discard runs its vertex shader for what it writes to
 * memory and does nothing else: it writes no depth and no stencil, and no
 * sample of it passes an occlusion query.
 *
 * Each pass draws one half of the target with discard and the other half
 * without, in both orders, with and without a depth and a stencil test. The
 * vertex shader writes nothing, stores to a buffer or captures transform
 * feedback. The test compares both attachments, the two queries and what the
 * vertex shader wrote.
 *
 * The no-op DRM shim draws nothing. With --shim the test only records and
 * submits the passes.
 *
 * Usage: hk-vulkan-discard-side-effects [--shim]
 * Exit status 0 = pass, 1 = fail, 77 = not supported on this device.
 */
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#include "hk_vulkan_discard_side_effects_shaders.h"

#define CHECK(call)                                                            \
   do {                                                                        \
      VkResult r_ = (call);                                                    \
      if (r_ != VK_SUCCESS) {                                                  \
         fprintf(stderr, "FAIL line %d: %s = %d\n", __LINE__, #call, r_);      \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

#define SIZE   64
#define FORMAT VK_FORMAT_D32_SFLOAT_S8_UINT

enum writes { PLAIN, STORE, CAPTURE, NUM_WRITES };
static const char *const writes_name[] = {"nothing", "a buffer",
                                          "transform feedback"};

/* What the GPU writes, in one mapped buffer. */
struct result {
   float depth[SIZE][SIZE];
   uint8_t stencil[SIZE][SIZE];
   uint32_t values[2][3];
};

static VkDevice dev;

static VkDeviceMemory
allocate(VkPhysicalDevice pdev, const VkMemoryRequirements *req,
         VkMemoryPropertyFlags flags, VkMemoryAllocateFlags allocate_flags)
{
   VkPhysicalDeviceMemoryProperties mp;
   vkGetPhysicalDeviceMemoryProperties(pdev, &mp);
   uint32_t type = 0;
   while (type < mp.memoryTypeCount &&
          (!(req->memoryTypeBits & (1u << type)) ||
           (mp.memoryTypes[type].propertyFlags & flags) != flags))
      ++type;
   VkDeviceMemory mem;
   CHECK(vkAllocateMemory(
      dev,
      &(VkMemoryAllocateInfo){
         .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
         .pNext =
            &(VkMemoryAllocateFlagsInfo){
               .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
               .flags = allocate_flags,
            },
         .allocationSize = req->size,
         .memoryTypeIndex = type,
      },
      NULL, &mem));
   return mem;
}

static VkPipeline
pipeline(VkPipelineLayout layout, const uint32_t *code, size_t size)
{
   VkShaderModule vert;
   CHECK(vkCreateShaderModule(
      dev,
      &(VkShaderModuleCreateInfo){
         .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
         .codeSize = size,
         .pCode = code,
      },
      NULL, &vert));
   const VkStencilOpState replace = {
      .failOp = VK_STENCIL_OP_REPLACE,
      .passOp = VK_STENCIL_OP_REPLACE,
      .depthFailOp = VK_STENCIL_OP_REPLACE,
      .compareOp = VK_COMPARE_OP_ALWAYS,
      .compareMask = 0xff,
      .writeMask = 0xff,
      .reference = 1,
   };
   const VkDynamicState dynamic[] = {
      VK_DYNAMIC_STATE_SCISSOR,
      VK_DYNAMIC_STATE_RASTERIZER_DISCARD_ENABLE,
      VK_DYNAMIC_STATE_DEPTH_TEST_ENABLE,
      VK_DYNAMIC_STATE_STENCIL_TEST_ENABLE,
   };
   VkPipeline p;
   CHECK(vkCreateGraphicsPipelines(
      dev, VK_NULL_HANDLE, 1,
      &(VkGraphicsPipelineCreateInfo){
         .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
         .pNext =
            &(VkPipelineRenderingCreateInfo){
               .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
               .depthAttachmentFormat = FORMAT,
               .stencilAttachmentFormat = FORMAT,
            },
         .stageCount = 1,
         .pStages =
            &(VkPipelineShaderStageCreateInfo){
               .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
               .stage = VK_SHADER_STAGE_VERTEX_BIT,
               .module = vert,
               .pName = "main",
            },
         .pVertexInputState =
            &(VkPipelineVertexInputStateCreateInfo){
               .sType =
                  VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
            },
         .pInputAssemblyState =
            &(VkPipelineInputAssemblyStateCreateInfo){
               .sType =
                  VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
               .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
            },
         .pViewportState =
            &(VkPipelineViewportStateCreateInfo){
               .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
               .viewportCount = 1,
               .pViewports = &(VkViewport){0, 0, SIZE, SIZE, 0, 1},
               .scissorCount = 1,
            },
         .pRasterizationState =
            &(VkPipelineRasterizationStateCreateInfo){
               .sType =
                  VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
               .cullMode = VK_CULL_MODE_NONE,
               .lineWidth = 1,
            },
         .pMultisampleState =
            &(VkPipelineMultisampleStateCreateInfo){
               .sType =
                  VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
               .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
            },
         .pDepthStencilState =
            &(VkPipelineDepthStencilStateCreateInfo){
               .sType =
                  VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
               .depthWriteEnable = true,
               .depthCompareOp = VK_COMPARE_OP_LESS,
               .front = replace,
               .back = replace,
            },
         .pDynamicState =
            &(VkPipelineDynamicStateCreateInfo){
               .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
               .dynamicStateCount = sizeof(dynamic) / sizeof(dynamic[0]),
               .pDynamicStates = dynamic,
            },
         .layout = layout,
      },
      NULL, &p));
   vkDestroyShaderModule(dev, vert, NULL);
   return p;
}

int
main(int argc, char **argv)
{
   const bool shim = argc > 1 && !strcmp(argv[1], "--shim");
   VkInstance instance;
   CHECK(vkCreateInstance(
      &(VkInstanceCreateInfo){
         .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
         .pApplicationInfo =
            &(VkApplicationInfo){
               .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
               .apiVersion = VK_API_VERSION_1_3,
            },
      },
      NULL, &instance));
   uint32_t n = 1;
   VkPhysicalDevice pdev;
   if (vkEnumeratePhysicalDevices(instance, &n, &pdev) < 0 || !n)
      return 77;

   VkPhysicalDeviceProperties props;
   vkGetPhysicalDeviceProperties(pdev, &props);
   VkPhysicalDeviceTransformFeedbackFeaturesEXT xfb = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TRANSFORM_FEEDBACK_FEATURES_EXT,
   };
   VkPhysicalDeviceFeatures2 features = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
      .pNext = &xfb,
   };
   vkGetPhysicalDeviceFeatures2(pdev, &features);
   VkFormatProperties format;
   vkGetPhysicalDeviceFormatProperties(pdev, FORMAT, &format);
   const bool stores = features.features.vertexPipelineStoresAndAtomics;
   printf("%s: vertex stores %u, transform feedback %u\n", props.deviceName,
          stores, xfb.transformFeedback);
   if ((!stores && !xfb.transformFeedback) ||
       !features.features.occlusionQueryPrecise ||
       !(format.optimalTilingFeatures &
         VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT))
      return 77;

   xfb.geometryStreams = false;
   const VkPhysicalDeviceVulkan12Features v12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .pNext = xfb.transformFeedback ? &xfb : NULL,
      .bufferDeviceAddress = true,
   };
   const VkPhysicalDeviceVulkan13Features v13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .pNext = (void *)&v12,
      .dynamicRendering = true,
      .synchronization2 = true,
   };
   CHECK(vkCreateDevice(
      pdev,
      &(VkDeviceCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
         .pNext = &v13,
         .queueCreateInfoCount = 1,
         .pQueueCreateInfos =
            &(VkDeviceQueueCreateInfo){
               .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
               .queueCount = 1,
               .pQueuePriorities = &(float){1},
            },
         .enabledExtensionCount = xfb.transformFeedback,
         .ppEnabledExtensionNames =
            (const char *[]){VK_EXT_TRANSFORM_FEEDBACK_EXTENSION_NAME},
         .pEnabledFeatures =
            &(VkPhysicalDeviceFeatures){
               .occlusionQueryPrecise = true,
               .vertexPipelineStoresAndAtomics = stores,
            },
      },
      NULL, &dev));
   VkQueue queue;
   vkGetDeviceQueue(dev, 0, 0, &queue);
#define PROC(name) PFN_##name name = (PFN_##name)vkGetDeviceProcAddr(dev, #name)
   PROC(vkCmdBindTransformFeedbackBuffersEXT);
   PROC(vkCmdBeginTransformFeedbackEXT);
   PROC(vkCmdEndTransformFeedbackEXT);

   VkImage image;
   CHECK(vkCreateImage(
      dev,
      &(VkImageCreateInfo){
         .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
         .imageType = VK_IMAGE_TYPE_2D,
         .format = FORMAT,
         .extent = {SIZE, SIZE, 1},
         .mipLevels = 1,
         .arrayLayers = 1,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                  VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
      },
      NULL, &image));
   VkMemoryRequirements req;
   vkGetImageMemoryRequirements(dev, image, &req);
   CHECK(vkBindImageMemory(dev, image, allocate(pdev, &req, 0, 0), 0));
   const VkImageSubresourceRange range = {
      VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT, 0, 1, 0, 1};
   VkImageView view;
   CHECK(vkCreateImageView(
      dev,
      &(VkImageViewCreateInfo){
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
         .image = image,
         .viewType = VK_IMAGE_VIEW_TYPE_2D,
         .format = FORMAT,
         .subresourceRange = range,
      },
      NULL, &view));

   VkBuffer buffer;
   CHECK(vkCreateBuffer(
      dev,
      &(VkBufferCreateInfo){
         .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
         .size = sizeof(struct result),
         .usage =
            VK_BUFFER_USAGE_TRANSFER_DST_BIT |
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
            VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
            (xfb.transformFeedback
                ? VK_BUFFER_USAGE_TRANSFORM_FEEDBACK_BUFFER_BIT_EXT
                : 0),
      },
      NULL, &buffer));
   vkGetBufferMemoryRequirements(dev, buffer, &req);
   VkDeviceMemory mem = allocate(pdev, &req,
                                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                    VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                 VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT);
   CHECK(vkBindBufferMemory(dev, buffer, mem, 0));
   struct result *result;
   CHECK(vkMapMemory(dev, mem, 0, VK_WHOLE_SIZE, 0, (void **)&result));
   const VkDeviceAddress address = vkGetBufferDeviceAddress(
      dev, &(VkBufferDeviceAddressInfo){
              .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
              .buffer = buffer,
           });

   VkQueryPool queries;
   CHECK(vkCreateQueryPool(dev,
                           &(VkQueryPoolCreateInfo){
                              .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
                              .queryType = VK_QUERY_TYPE_OCCLUSION,
                              .queryCount = 2,
                           },
                           NULL, &queries));
   VkPipelineLayout layout;
   CHECK(vkCreatePipelineLayout(
      dev,
      &(VkPipelineLayoutCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
         .pushConstantRangeCount = 1,
         .pPushConstantRanges =
            &(VkPushConstantRange){VK_SHADER_STAGE_VERTEX_BIT, 0,
                                   sizeof(address)},
      },
      NULL, &layout));
   VkCommandPool pool;
   CHECK(vkCreateCommandPool(
      dev,
      &(VkCommandPoolCreateInfo){
         .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
         .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
      },
      NULL, &pool));
   VkCommandBuffer cmd;
   CHECK(vkAllocateCommandBuffers(
      dev,
      &(VkCommandBufferAllocateInfo){
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
         .commandPool = pool,
         .commandBufferCount = 1,
      },
      &cmd));

   unsigned passes = 0, failures = 0;
   for (unsigned writes = 0; writes < NUM_WRITES; ++writes) {
      if ((writes == STORE && !stores) ||
          (writes == CAPTURE && !xfb.transformFeedback))
         continue;

      const VkPipeline pipe =
         writes == PLAIN
            ? pipeline(layout, discard_vert_plain, sizeof(discard_vert_plain))
         : writes == STORE
            ? pipeline(layout, discard_vert_store, sizeof(discard_vert_store))
            : pipeline(layout, discard_vert_capture,
                       sizeof(discard_vert_capture));

      for (unsigned variant = 0; variant < 8; ++variant) {
         const bool depth = variant & 1, stencil = variant & 2;
         const unsigned discarded = variant >> 2;

         memset(result, 0, sizeof(*result));
         CHECK(vkResetCommandBuffer(cmd, 0));
         CHECK(vkBeginCommandBuffer(
            cmd, &(VkCommandBufferBeginInfo){
                    .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                 }));
         VkImageMemoryBarrier2 barrier = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
            .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
            .dstAccessMask =
               VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
            .newLayout = VK_IMAGE_LAYOUT_GENERAL,
            .image = image,
            .subresourceRange = range,
         };
         const VkDependencyInfo dependency = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .imageMemoryBarrierCount = 1,
            .pImageMemoryBarriers = &barrier,
         };
         vkCmdPipelineBarrier2(cmd, &dependency);
         vkCmdResetQueryPool(cmd, queries, 0, 2);
         const VkRenderingAttachmentInfo attachment = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = view,
            .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
            .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
            .clearValue.depthStencil = {1, 0},
         };
         vkCmdBeginRendering(cmd,
                             &(VkRenderingInfo){
                                .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
                                .renderArea = {{0, 0}, {SIZE, SIZE}},
                                .layerCount = 1,
                                .pDepthAttachment = &attachment,
                                .pStencilAttachment = &attachment,
                             });
         vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
         vkCmdSetDepthTestEnable(cmd, depth);
         vkCmdSetStencilTestEnable(cmd, stencil);
         for (unsigned draw = 0; draw < 2; ++draw) {
            const VkDeviceSize offset =
               offsetof(struct result, values) + draw * sizeof(uint32_t[3]);
            const VkDeviceAddress data = address + offset;
            vkCmdSetRasterizerDiscardEnable(cmd, draw == discarded);
            vkCmdSetScissor(
               cmd, 0, 1,
               &(VkRect2D){{draw * SIZE / 2, 0}, {SIZE / 2, SIZE}});
            vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_VERTEX_BIT, 0,
                               sizeof(data), &data);
            vkCmdBeginQuery(cmd, queries, draw, VK_QUERY_CONTROL_PRECISE_BIT);
            if (writes == CAPTURE) {
               vkCmdBindTransformFeedbackBuffersEXT(
                  cmd, 0, 1, &buffer, &offset,
                  &(VkDeviceSize){sizeof(uint32_t[3])});
               vkCmdBeginTransformFeedbackEXT(cmd, 0, 0, NULL, NULL);
            }
            vkCmdDraw(cmd, 3, 1, 0, 0);
            if (writes == CAPTURE)
               vkCmdEndTransformFeedbackEXT(cmd, 0, 0, NULL, NULL);
            vkCmdEndQuery(cmd, queries, draw);
         }
         vkCmdEndRendering(cmd);
         barrier.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
         vkCmdPipelineBarrier2(cmd, &dependency);
         vkCmdCopyImageToBuffer(
            cmd, image, VK_IMAGE_LAYOUT_GENERAL, buffer, 2,
            (VkBufferImageCopy[]){
               {
                  .bufferOffset = offsetof(struct result, depth),
                  .imageSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1},
                  .imageExtent = {SIZE, SIZE, 1},
               },
               {
                  .bufferOffset = offsetof(struct result, stencil),
                  .imageSubresource = {VK_IMAGE_ASPECT_STENCIL_BIT, 0, 0, 1},
                  .imageExtent = {SIZE, SIZE, 1},
               },
            });
         vkCmdPipelineBarrier2(
            cmd, &(VkDependencyInfo){
                    .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                    .memoryBarrierCount = 1,
                    .pMemoryBarriers =
                       &(VkMemoryBarrier2){
                          .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                          .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                          .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
                          .dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT,
                          .dstAccessMask = VK_ACCESS_2_HOST_READ_BIT,
                       },
                 });
         CHECK(vkEndCommandBuffer(cmd));
         CHECK(vkQueueSubmit(queue, 1,
                             &(VkSubmitInfo){
                                .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                                .commandBufferCount = 1,
                                .pCommandBuffers = &cmd,
                             },
                             VK_NULL_HANDLE));
         CHECK(vkQueueWaitIdle(queue));
         ++passes;
         if (shim)
            continue;

         uint64_t count[2] = {0};
         CHECK(vkGetQueryPoolResults(
            dev, queries, 0, 2, sizeof(count), count, sizeof(count[0]),
            VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
         for (unsigned draw = 0; draw < 2; ++draw) {
            const bool draws = draw != discarded;
            const float want_depth = draws && depth ? 0.25f : 1.0f;
            const uint8_t want_stencil = draws && stencil;
            const uint64_t want_count = draws ? SIZE * SIZE / 2 : 0;
            unsigned wrong_depth = 0, wrong_stencil = 0, wrong_values = 0;
            for (unsigned y = 0; y < SIZE; ++y) {
               for (unsigned i = 0; i < SIZE / 2; ++i) {
                  const unsigned x = draw * SIZE / 2 + i;
                  wrong_depth += result->depth[y][x] != want_depth;
                  wrong_stencil += result->stencil[y][x] != want_stencil;
               }
            }
            for (unsigned v = 0; v < 3; ++v)
               wrong_values += result->values[draw][v] !=
                               (writes == PLAIN ? 0 : v + 1);
            if (wrong_depth || wrong_stencil || wrong_values ||
                count[draw] != want_count) {
               ++failures;
               printf("FAIL vertex shader writes %s, depth test %u, stencil "
                      "test %u, draw %u %s discard: %u wrong depths, %u wrong "
                      "stencils, %u wrong values, %llu samples, expected "
                      "%llu\n",
                      writes_name[writes], depth, stencil, draw,
                      draws ? "without" : "with", wrong_depth, wrong_stencil,
                      wrong_values, (unsigned long long)count[draw],
                      (unsigned long long)want_count);
            }
         }
      }
      vkDestroyPipeline(dev, pipe, NULL);
   }

   printf("%u passes, %u draws failed\n", passes, failures);
   return failures != 0;
}
