/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * 64-bit image atomic loads and stores (VK_EXT_shader_image_atomic_int64) on
 * an R64_UINT storage image, which dEQP-VK's image atomic tests do not issue:
 *   - imageAtomicStore of a distinct value to every texel but the last row,
 *     read back by imageAtomicLoad and by a buffer copy: both words of each;
 *   - stores, adds, exchanges and loads racing on four cleared texels of the
 *     last row: every value written keeps the texel's two words equal, so a
 *     load that sees them differ read a torn texel;
 *   - a plain imageLoad and imageStore of every texel but the last row, read
 *     back by a second buffer copy;
 *   - a 64-bit storage-buffer atomicAdd per invocation, from a shader without
 *     image operations that indexes its buffer as vkd3d-proton does.
 * The device enables what vkd3d-proton enables where supported: 64-bit buffer
 * atomics and sparse buffer residency (which defers storage-buffer lowering
 * past the first lock pass).
 *
 * usage: brl-vulkan-image-atomic64 [--shim]
 *   --shim   no-op DRM shim: compile, bind, record and submit without
 *            checking GPU readback
 */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#include "brl_vulkan_image_atomic64_shaders.h"

#define CHECK(call)                                                            \
   do {                                                                        \
      VkResult r_ = (call);                                                    \
      if (r_ != VK_SUCCESS) {                                                  \
         fprintf(stderr, "%s: %d\n", #call, r_);                               \
         exit(2);                                                              \
      }                                                                        \
   } while (0)

#define WIDTH  64
#define HEIGHT 64
#define TEXELS (WIDTH * HEIGHT)
/* Texels modes 0 and 1 cover: all but the last row, the race's. */
#define OWN    (TEXELS - WIDTH)
#define HOT    4

static VkPhysicalDevice pdev;
static VkDevice dev;
static VkQueue queue;
static VkCommandPool cmd_pool;
static VkPipelineLayout pipe_layout;
static VkPipeline pipe, buffer_pipe;
static VkDescriptorSet desc_set;
static VkImage image;
static VkBuffer out_buf, copy_buf, plain_buf;

static uint32_t
memory_type(uint32_t bits, VkMemoryPropertyFlags flags)
{
   VkPhysicalDeviceMemoryProperties mp;
   vkGetPhysicalDeviceMemoryProperties(pdev, &mp);
   for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
      if ((bits & (1u << i)) &&
          (mp.memoryTypes[i].propertyFlags & flags) == flags)
         return i;
   }
   fprintf(stderr, "no memory type for %#x\n", flags);
   exit(2);
}

static void *
create_host_buffer(VkDeviceSize size, VkBufferUsageFlags usage, VkBuffer *out)
{
   CHECK(vkCreateBuffer(dev,
                        &(VkBufferCreateInfo){
                           .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                           .size = size,
                           .usage = usage,
                        },
                        NULL, out));
   VkMemoryRequirements req;
   vkGetBufferMemoryRequirements(dev, *out, &req);
   VkDeviceMemory mem;
   CHECK(vkAllocateMemory(
      dev,
      &(VkMemoryAllocateInfo){
         .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
         .allocationSize = req.size,
         .memoryTypeIndex =
            memory_type(req.memoryTypeBits,
                        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                           VK_MEMORY_PROPERTY_HOST_COHERENT_BIT),
      },
      NULL, &mem));
   CHECK(vkBindBufferMemory(dev, *out, mem, 0));
   void *map;
   CHECK(vkMapMemory(dev, mem, 0, size, 0, &map));
   memset(map, 0, size);
   return map;
}

static void
barrier(VkCommandBuffer cmd, VkPipelineStageFlags dst, VkAccessFlags dst_access)
{
   /* Also after any copy: later dispatches overwrite texels copies read. */
   vkCmdPipelineBarrier(
      cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
      dst, 0, 1,
      &(VkMemoryBarrier){
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
         .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
         .dstAccessMask = dst_access,
      },
      0, NULL, 0, NULL);
}

static void
dispatch(VkCommandBuffer cmd, uint32_t mode, uint32_t invocations)
{
   const uint32_t push[2] = {mode, WIDTH};
   vkCmdPushConstants(cmd, pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                      sizeof(push), push);
   vkCmdDispatch(cmd, invocations / 64, 1, 1);
}

static VkPipeline
create_pipeline(const uint32_t *code, size_t size)
{
   VkShaderModule module;
   CHECK(vkCreateShaderModule(dev,
                              &(VkShaderModuleCreateInfo){
                                 .sType =
                                    VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                                 .codeSize = size,
                                 .pCode = code,
                              },
                              NULL, &module));
   VkPipeline pipeline;
   CHECK(vkCreateComputePipelines(
      dev, VK_NULL_HANDLE, 1,
      &(VkComputePipelineCreateInfo){
         .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
         .stage =
            {
               .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
               .stage = VK_SHADER_STAGE_COMPUTE_BIT,
               .module = module,
               .pName = "main",
            },
         .layout = pipe_layout,
      },
      NULL, &pipeline));
   return pipeline;
}

static void
setup(void)
{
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

   uint32_t count = 1;
   VkResult r = vkEnumeratePhysicalDevices(instance, &count, &pdev);
   if ((r != VK_SUCCESS && r != VK_INCOMPLETE) || count == 0) {
      fprintf(stderr, "no physical device\n");
      exit(2);
   }

   VkPhysicalDeviceShaderImageAtomicInt64FeaturesEXT ia64 = {
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_IMAGE_ATOMIC_INT64_FEATURES_EXT,
   };
   VkPhysicalDeviceVulkan12Features v12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .pNext = &ia64,
   };
   VkPhysicalDeviceFeatures2 feats2 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
      .pNext = &v12,
   };
   vkGetPhysicalDeviceFeatures2(pdev, &feats2);
   if (!feats2.features.shaderInt64 || !ia64.shaderImageInt64Atomics ||
       !v12.shaderBufferInt64Atomics ||
       !feats2.features.shaderStorageBufferArrayDynamicIndexing) {
      printf("SKIP: 64-bit image and buffer atomics not supported\n");
      exit(77);
   }

   const float prio = 1.0f;
   ia64 = (VkPhysicalDeviceShaderImageAtomicInt64FeaturesEXT){
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_IMAGE_ATOMIC_INT64_FEATURES_EXT,
      .shaderImageInt64Atomics = true,
   };
   v12 = (VkPhysicalDeviceVulkan12Features){
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .pNext = &ia64,
      .shaderBufferInt64Atomics = true,
   };
   CHECK(vkCreateDevice(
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
         .enabledExtensionCount = 1,
         .ppEnabledExtensionNames =
            (const char *[]){VK_EXT_SHADER_IMAGE_ATOMIC_INT64_EXTENSION_NAME},
         .pEnabledFeatures =
            &(VkPhysicalDeviceFeatures){
               .shaderInt64 = true,
               .shaderStorageBufferArrayDynamicIndexing = true,
               .sparseBinding = feats2.features.sparseResidencyBuffer,
               .sparseResidencyBuffer = feats2.features.sparseResidencyBuffer,
            },
      },
      NULL, &dev));
   vkGetDeviceQueue(dev, 0, 0, &queue);

   CHECK(vkCreateImage(
      dev,
      &(VkImageCreateInfo){
         .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
         .imageType = VK_IMAGE_TYPE_2D,
         .format = VK_FORMAT_R64_UINT,
         .extent = {WIDTH, HEIGHT, 1},
         .mipLevels = 1,
         .arrayLayers = 1,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .tiling = VK_IMAGE_TILING_OPTIMAL,
         .usage = VK_IMAGE_USAGE_STORAGE_BIT |
                  VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                  VK_IMAGE_USAGE_TRANSFER_DST_BIT,
      },
      NULL, &image));
   VkMemoryRequirements req;
   vkGetImageMemoryRequirements(dev, image, &req);
   VkDeviceMemory image_mem;
   CHECK(vkAllocateMemory(
      dev,
      &(VkMemoryAllocateInfo){
         .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
         .allocationSize = req.size,
         .memoryTypeIndex = memory_type(req.memoryTypeBits, 0),
      },
      NULL, &image_mem));
   CHECK(vkBindImageMemory(dev, image, image_mem, 0));

   VkImageView view;
   CHECK(vkCreateImageView(
      dev,
      &(VkImageViewCreateInfo){
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
         .image = image,
         .viewType = VK_IMAGE_VIEW_TYPE_2D,
         .format = VK_FORMAT_R64_UINT,
         .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
      },
      NULL, &view));

   VkDescriptorSetLayout set_layout;
   CHECK(vkCreateDescriptorSetLayout(
      dev,
      &(VkDescriptorSetLayoutCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
         .bindingCount = 2,
         .pBindings =
            (VkDescriptorSetLayoutBinding[]){
               {0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1,
                VK_SHADER_STAGE_COMPUTE_BIT, NULL},
               {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                VK_SHADER_STAGE_COMPUTE_BIT, NULL},
            },
      },
      NULL, &set_layout));
   CHECK(vkCreatePipelineLayout(
      dev,
      &(VkPipelineLayoutCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
         .setLayoutCount = 1,
         .pSetLayouts = &set_layout,
         .pushConstantRangeCount = 1,
         .pPushConstantRanges =
            &(VkPushConstantRange){VK_SHADER_STAGE_COMPUTE_BIT, 0, 8},
      },
      NULL, &pipe_layout));

   pipe = create_pipeline(image_atomic64_comp, sizeof(image_atomic64_comp));
   buffer_pipe =
      create_pipeline(buffer_atomic64_comp, sizeof(buffer_atomic64_comp));

   VkDescriptorPool pool;
   CHECK(vkCreateDescriptorPool(
      dev,
      &(VkDescriptorPoolCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
         .maxSets = 1,
         .poolSizeCount = 2,
         .pPoolSizes =
            (VkDescriptorPoolSize[]){
               {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1},
               {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1},
            },
      },
      NULL, &pool));
   CHECK(vkAllocateDescriptorSets(
      dev,
      &(VkDescriptorSetAllocateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
         .descriptorPool = pool,
         .descriptorSetCount = 1,
         .pSetLayouts = &set_layout,
      },
      &desc_set));

   CHECK(vkCreateCommandPool(
      dev,
      &(VkCommandPoolCreateInfo){
         .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      },
      NULL, &cmd_pool));

   vkUpdateDescriptorSets(
      dev, 1,
      &(VkWriteDescriptorSet){
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = desc_set,
         .dstBinding = 0,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
         .pImageInfo = &(VkDescriptorImageInfo){0, view,
                                                VK_IMAGE_LAYOUT_GENERAL},
      },
      0, NULL);
}

static void
bind_out(VkBuffer buf)
{
   vkUpdateDescriptorSets(
      dev, 1,
      &(VkWriteDescriptorSet){
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = desc_set,
         .dstBinding = 1,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
         .pBufferInfo = &(VkDescriptorBufferInfo){buf, 0, VK_WHOLE_SIZE},
      },
      0, NULL);
}

static uint64_t
pattern(uint32_t v)
{
   return ((uint64_t)v << 32) | v;
}

int
main(int argc, char **argv)
{
   bool shim = false;
   for (int i = 1; i < argc; i++) {
      if (!strcmp(argv[i], "--shim"))
         shim = true;
      else {
         fprintf(stderr, "unknown arg: %s\n", argv[i]);
         return 2;
      }
   }

   setup();

   /* Out: torn counter, pad, 64-bit sum, then one value per texel. */
   uint32_t *out = create_host_buffer(16 + TEXELS * 8,
                                      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                      &out_buf);
   uint64_t *copy = create_host_buffer(TEXELS * 8,
                                       VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                       &copy_buf);
   uint64_t *plain = create_host_buffer(TEXELS * 8,
                                        VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                        &plain_buf);
   bind_out(out_buf);

   VkCommandBuffer cmd;
   CHECK(vkAllocateCommandBuffers(
      dev,
      &(VkCommandBufferAllocateInfo){
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
         .commandPool = cmd_pool,
         .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
         .commandBufferCount = 1,
      },
      &cmd));
   CHECK(vkBeginCommandBuffer(
      cmd, &(VkCommandBufferBeginInfo){
              .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
           }));
   vkCmdPipelineBarrier(
      cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
      0, 0, NULL, 0, NULL, 1,
      &(VkImageMemoryBarrier){
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
         .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
         .newLayout = VK_IMAGE_LAYOUT_GENERAL,
         .image = image,
         .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
      });
   vkCmdClearColorImage(cmd, image, VK_IMAGE_LAYOUT_GENERAL,
                        &(VkClearColorValue){0}, 1,
                        &(VkImageSubresourceRange){VK_IMAGE_ASPECT_COLOR_BIT,
                                                   0, 1, 0, 1});
   vkCmdPipelineBarrier(
      cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
      0, 1,
      &(VkMemoryBarrier){
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
         .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
         .dstAccessMask =
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
      },
      0, NULL, 0, NULL);
   vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout,
                           0, 1, &desc_set, 0, NULL);
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, buffer_pipe);
   dispatch(cmd, 0, OWN);
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
   dispatch(cmd, 0, OWN);
   barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                   VK_PIPELINE_STAGE_TRANSFER_BIT,
           VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT);
   dispatch(cmd, 1, OWN);
   vkCmdCopyImageToBuffer(cmd, image, VK_IMAGE_LAYOUT_GENERAL, copy_buf, 1,
                          &(VkBufferImageCopy){
                             .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT,
                                                  0, 0, 1},
                             .imageExtent = {WIDTH, HEIGHT, 1},
                          });
   barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
           VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
   dispatch(cmd, 2, TEXELS);
   barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
           VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
   dispatch(cmd, 3, OWN);
   barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
   vkCmdCopyImageToBuffer(cmd, image, VK_IMAGE_LAYOUT_GENERAL, plain_buf, 1,
                          &(VkBufferImageCopy){
                             .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT,
                                                  0, 0, 1},
                             .imageExtent = {WIDTH, HEIGHT, 1},
                          });
   vkCmdPipelineBarrier(
      cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
      VK_PIPELINE_STAGE_HOST_BIT, 0, 1,
      &(VkMemoryBarrier){
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
         .srcAccessMask =
            VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
         .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
      },
      0, NULL, 0, NULL);
   CHECK(vkEndCommandBuffer(cmd));
   CHECK(vkQueueSubmit(queue, 1,
                       &(VkSubmitInfo){
                          .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                          .commandBufferCount = 1,
                          .pCommandBuffers = &cmd,
                       },
                       VK_NULL_HANDLE));
   CHECK(vkQueueWaitIdle(queue));

   if (shim) {
      printf("PASS (shim: compiled and submitted)\n");
      return 0;
   }

   unsigned failures = 0;
   const uint64_t *vals = (const uint64_t *)(out + 4);
   for (uint32_t i = 0; i < OWN; i++) {
      const uint64_t expect = pattern(i + 1) ^ 0xa5a5000000000000ull;
      if ((vals[i] != expect || copy[i] != expect || plain[i] != ~expect) &&
          failures++ < 16) {
         fprintf(stderr,
                 "FAIL texel %u: atomic load %#018llx, copy %#018llx, "
                 "expected %#018llx; plain load/store %#018llx, expected "
                 "%#018llx\n",
                 i, (unsigned long long)vals[i], (unsigned long long)copy[i],
                 (unsigned long long)expect, (unsigned long long)plain[i],
                 (unsigned long long)~expect);
      }
   }
   if (out[0]) {
      fprintf(stderr, "FAIL: %u torn 64-bit atomic loads\n", out[0]);
      failures++;
   }
   const uint64_t sum = *(const uint64_t *)(out + 2);
   if (sum != OWN * 0xffffffffull) {
      fprintf(stderr, "FAIL: 64-bit buffer atomicAdd sum %#018llx, expected "
                      "%#018llx\n",
              (unsigned long long)sum, (unsigned long long)(OWN * 0xffffffffull));
      failures++;
   }

   printf("%s: %u texels, %u failures, %u torn loads\n",
          failures ? "FAIL" : "PASS", OWN, failures, out[0]);
   return failures ? 1 : 0;
}
