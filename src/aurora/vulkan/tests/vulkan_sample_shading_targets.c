/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Draws with sample shading and many colour targets. AGX3 repeats the body of
 * such a fragment shader for each sample. If the colours of all samples do not
 * fit in the registers between the shader and its colour epilog, the driver has
 * to compile the two as one program (hk_shader_info::fs::inline_sample_shading),
 * and there is no other program to fall back to. A shape that the inline path
 * does not take makes vkEndCommandBuffer() fail.
 *
 * Creates a pipeline and records a draw for each case. Submits nothing: this
 * checks that the driver accepts the draws, not what they render.
 *
 * Usage: vulkan-sample-shading-targets SAMPLES [CASE [may-refuse]]
 * With CASE, only runs the cases whose names contain it. With may-refuse, the
 * driver may also refuse them with VK_ERROR_FEATURE_NOT_PRESENT, for draws that
 * the hardware has no room for.
 * Exit status 0 = pass.
 */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#include "vulkan_sample_shading_targets_shaders.h"

#define CHECK(call)                                                            \
   do {                                                                        \
      VkResult r = (call);                                                     \
      if (r != VK_SUCCESS) {                                                   \
         fprintf(stderr, "%s: %d\n", #call, r);                                \
         exit(2);                                                              \
      }                                                                        \
   } while (0)

#define ARRAY_SIZE(x) (sizeof(x) / sizeof((x)[0]))
#define SIZE          64
#define LAYERS        3
#define MAX_TARGETS   8

enum {
   BLEND = 1 << 0,
   /* Target 3, which alone reads a varying, is not written. */
   MASKED = 1 << 1,
   /* The same, with no attachment. */
   UNBOUND = 1 << 2,
   PARTIAL_MASK = 1 << 3,
   KILL = 1 << 4,
   DEPTH = 1 << 5,
   SAMPLED = 1 << 6,
   /* Only target 3 reads the blend constants. */
   CONSTANTS = 1 << 7,
   /* The pipeline does not know the sample count. */
   DYNAMIC_COUNT = 1 << 8,
   LOGIC_OP = 1 << 9,
   /* These need a prolog ahead of the program. */
   SAMPLE_MASK = 1 << 10,
   CULL = 1 << 11,
   STATISTICS = 1 << 12,
   /* All write masks are empty, or there are no attachments. */
   NO_WRITES = 1 << 13,
   NO_TARGETS = 1 << 14,
   /* Each colour follows from the last, so all of them are live at the end. */
   CHAIN = 1 << 15,
   /* The last target gets one, two or three components, so the colours fill
    * the registers to every extent. */
   LAST_X = 1 << 16,
   LAST_XY = 1 << 17,
   LAST_XYZ = 1 << 18,
   /* A buffer write ahead of the discard, and one behind it. */
   WRITES = 1 << 19,
   /* The colours, and so the depth, come from a loop. */
   LOOP = 1 << 20,
   LAYERED = 1 << 21,
   EARLY_TESTS = 1 << 22,
   MASK_OUTPUT = 1 << 23,
   ALPHA_TO_COVERAGE = 1 << 24,
   /* Behind the buffer writes. */
   BARRIER = 1 << 25,
   INTERLOCK = 1 << 26,
   /* Colours of coordinates, with two components in the last two targets of
    * eight. Its payloads and image coordinates compete for registers. */
   COORDS = 1 << 27,
   /* Discards one sample of every pixel. */
   KILL_SAMPLE = 1 << 28,
   /* With DEPTH: exports stencil, too. */
   STENCIL = 1 << 29,
   /* The sample mask has the first two samples. */
   FIRST_TWO = 1 << 30,
   /* With INTERLOCK: no memory access in the critical section. */
   NO_COUNT = 1u << 31,
};

static const struct {
   const char *name;
   uint32_t flags;
} variants[] = {
   {"plain", 0},
   {"blend", BLEND},
   {"masked target", MASKED},
   {"masked target with blend constants", MASKED | CONSTANTS},
   {"dynamic sample count", DYNAMIC_COUNT},
   {"blend constants", BLEND | CONSTANTS},
   {"logic op", LOGIC_OP},
   {"sample mask", SAMPLE_MASK},
   {"sample mask, discard", SAMPLE_MASK | KILL},
   {"cull distance", CULL},
   {"cull distance, masked target", CULL | MASKED},
   {"statistics", STATISTICS},
   {"live colours", CHAIN},
   {"live colours, blend, discard", CHAIN | BLEND | KILL},
   {"no writes, discard", NO_WRITES | KILL},
   {"no targets, discard", NO_TARGETS | KILL},
   {"no targets, depth", NO_TARGETS | DEPTH},
   {"unbound target", UNBOUND},
   {"partial write mask", PARTIAL_MASK},
   {"discard", KILL},
   {"depth", DEPTH},
   {"discard, depth", KILL | DEPTH},
   {"texture", SAMPLED},
   {"texture, masked target", SAMPLED | MASKED},
   {"blend, discard, masked target", BLEND | KILL | MASKED},
   {"last one x", LAST_X},
   {"last one xy", LAST_XY},
   {"last one xyz", LAST_XYZ},
   {"last one x, blend, sample mask", LAST_X | BLEND | SAMPLE_MASK},
   {"last one x, blend, depth", LAST_X | BLEND | DEPTH},
   {"last one xy, blend, sample mask", LAST_XY | BLEND | SAMPLE_MASK},
   {"last one xyz, blend, sample mask", LAST_XYZ | BLEND | SAMPLE_MASK},
   {"coordinates", COORDS},
   /* Side effects, depth and loops in the shader, between the start of the
    * program and its colours. */
   {"writes", WRITES},
   {"writes, discard", WRITES | KILL},
   {"writes, depth", WRITES | DEPTH},
   {"writes, sample mask output", WRITES | MASK_OUTPUT},
   {"writes, early tests", WRITES | EARLY_TESTS},
   {"writes, early tests, sample mask", WRITES | EARLY_TESTS | SAMPLE_MASK},
   {"writes, alpha to coverage", WRITES | ALPHA_TO_COVERAGE},
   {"writes, barrier", WRITES | BARRIER},
   {"interlock", INTERLOCK},
   {"interlock, blend", INTERLOCK | BLEND},
   /* The depth write is behind the critical section, ahead of the colours. */
   {"interlock, depth", INTERLOCK | DEPTH},
   {"interlock, blend, depth", INTERLOCK | BLEND | DEPTH},
   /* No control flow: the interlock is in one block with the colours. */
   {"empty interlock", INTERLOCK | NO_COUNT},
   {"empty interlock, blend", INTERLOCK | NO_COUNT | BLEND},
   {"empty interlock, depth", INTERLOCK | NO_COUNT | DEPTH},
   {"empty interlock, blend, depth", INTERLOCK | NO_COUNT | BLEND | DEPTH},
   /* The interlock is behind the last control flow. */
   {"loop, empty interlock", LOOP | INTERLOCK | NO_COUNT},
   {"loop, empty interlock, blend, depth",
    LOOP | INTERLOCK | NO_COUNT | BLEND | DEPTH},
   {"discard, early tests", KILL | EARLY_TESTS},
   {"writes, discard, blend, sample mask",
    WRITES | KILL | BLEND | SAMPLE_MASK},
   {"loop", LOOP},
   {"loop, sample mask output", LOOP | MASK_OUTPUT},
   {"loop, depth, layers", LOOP | DEPTH | LAYERED},
   {"loop, writes, discard, depth, layers",
    LOOP | WRITES | KILL | DEPTH | LAYERED},
   {"writes, last one x", LAST_X | WRITES},
   {"writes, discard, last one x", LAST_X | WRITES | KILL},
   {"writes, depth, last one x", LAST_X | WRITES | DEPTH},
   {"writes, sample mask output, last one x", LAST_X | WRITES | MASK_OUTPUT},
   {"writes, barrier, last one x", LAST_X | WRITES | BARRIER},
   {"interlock, last one x", LAST_X | INTERLOCK},
   {"discard, early tests, last one x", LAST_X | KILL | EARLY_TESTS},
   {"loop, depth, layers, last one x", LAST_X | LOOP | DEPTH | LAYERED},
   /* The unrolled shader has no code for the discarded sample, but the depth
    * test of a shader with side effects still has a write for each sample. */
   {"sample discard", KILL_SAMPLE},
   {"writes, sample discard", WRITES | KILL_SAMPLE},
   {"writes, sample discard, sample mask output",
    WRITES | KILL_SAMPLE | MASK_OUTPUT},
   {"writes, sample discard, last one x", LAST_X | WRITES | KILL_SAMPLE},
   {"writes, sample discard, depth, last one x",
    LAST_X | WRITES | KILL_SAMPLE | DEPTH},
   {"writes, sample discard, sample mask output, last one x",
    LAST_X | WRITES | KILL_SAMPLE | MASK_OUTPUT},
   {"early tests, alpha to coverage", EARLY_TESTS | ALPHA_TO_COVERAGE},
   {"early tests, alpha to coverage, last one x",
    LAST_X | EARLY_TESTS | ALPHA_TO_COVERAGE},
   {"writes, early tests, alpha to coverage, last one x",
    LAST_X | WRITES | EARLY_TESTS | ALPHA_TO_COVERAGE},
   {"writes, sample discard, early tests, alpha to coverage, last one x",
    LAST_X | WRITES | KILL_SAMPLE | EARLY_TESTS | ALPHA_TO_COVERAGE},
   {"blend, depth, stencil", BLEND | DEPTH | STENCIL},
   {"depth, first two samples", DEPTH | FIRST_TWO},
   {"blend, depth, first two samples", BLEND | DEPTH | FIRST_TWO},
};

static const struct {
   const char *name;
   VkFormat format;
   /* The last two of eight targets, if not the same. */
   VkFormat last;
   VkImageUsageFlags usage;
} formats[] = {
   {"RGBA32F", VK_FORMAT_R32G32B32A32_SFLOAT},
   {"RGBA16F", VK_FORMAT_R16G16B16A16_SFLOAT},
   {"RGBA8", VK_FORMAT_R8G8B8A8_UNORM},
   /* Storage images are not compressed. The driver does not keep them in the
    * tile, as it would compressed ones, but the first targets that fit. */
   {"RGBA32F and RG32F", VK_FORMAT_R32G32B32A32_SFLOAT,
    VK_FORMAT_R32G32_SFLOAT, VK_IMAGE_USAGE_STORAGE_BIT},
};

static VkFormat
target_format(unsigned f, uint32_t target)
{
   return formats[f].last != VK_FORMAT_UNDEFINED && target >= MAX_TARGETS - 2
             ? formats[f].last
             : formats[f].format;
}

static VkPhysicalDevice pdev;
static VkDevice dev;
static VkCommandPool pool;
static VkPipelineLayout layout;
static VkDescriptorSet set;
static VkShaderModule vs, vs_cull, vs_layered;
static VkShaderModule fs, fs_depth, fs_stencil, fs_early, fs_mask, fs_interlock,
   fs_interlock_depth;
static VkImageView depth_view, layered_depth_view, depth_stencil_view;
static VkQueryPool queries;
static VkSampleCountFlagBits samples;
static PFN_vkCmdSetRasterizationSamplesEXT set_samples;

static uint32_t
memory_type(uint32_t bits)
{
   VkPhysicalDeviceMemoryProperties m;
   vkGetPhysicalDeviceMemoryProperties(pdev, &m);
   for (uint32_t i = 0; i < m.memoryTypeCount; i++) {
      if ((bits & (1u << i)) && (m.memoryTypes[i].propertyFlags &
                                 VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))
         return i;
   }
   fprintf(stderr, "no memory type\n");
   exit(2);
}

static VkCommandBuffer
begin(void)
{
   VkCommandBuffer cb;
   CHECK(vkAllocateCommandBuffers(
      dev,
      &(VkCommandBufferAllocateInfo){
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
         .commandPool = pool,
         .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
         .commandBufferCount = 1,
      },
      &cb));
   CHECK(vkBeginCommandBuffer(
      cb, &(VkCommandBufferBeginInfo){
             .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
             .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
          }));
   return cb;
}

static void
create_image(VkFormat format, VkSampleCountFlagBits count, uint32_t layers,
             VkImageUsageFlags usage, VkImageAspectFlags aspect,
             VkImageView *view)
{
   VkImage image;
   CHECK(vkCreateImage(dev,
                       &(VkImageCreateInfo){
                          .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
                          .imageType = VK_IMAGE_TYPE_2D,
                          .format = format,
                          .extent = {SIZE, SIZE, 1},
                          .mipLevels = 1,
                          .arrayLayers = layers,
                          .samples = count,
                          .tiling = VK_IMAGE_TILING_OPTIMAL,
                          .usage = usage,
                       },
                       NULL, &image));
   VkMemoryRequirements mr;
   vkGetImageMemoryRequirements(dev, image, &mr);
   VkDeviceMemory mem;
   CHECK(vkAllocateMemory(dev,
                          &(VkMemoryAllocateInfo){
                             .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                             .allocationSize = mr.size,
                             .memoryTypeIndex = memory_type(mr.memoryTypeBits),
                          },
                          NULL, &mem));
   CHECK(vkBindImageMemory(dev, image, mem, 0));
   CHECK(vkCreateImageView(
      dev,
      &(VkImageViewCreateInfo){
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
         .image = image,
         .viewType =
            layers > 1 ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D,
         .format = format,
         .subresourceRange = {aspect, 0, 1, 0, layers},
      },
      NULL, view));
}

/* Two words for each sample of a row of pixels. */
static VkBuffer
create_buffer(void)
{
   VkBuffer buffer;
   CHECK(vkCreateBuffer(dev,
                        &(VkBufferCreateInfo){
                           .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                           .size = SIZE * 8 * 2 * sizeof(uint32_t),
                           .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                        },
                        NULL, &buffer));
   VkMemoryRequirements mr;
   vkGetBufferMemoryRequirements(dev, buffer, &mr);
   VkDeviceMemory mem;
   CHECK(vkAllocateMemory(dev,
                          &(VkMemoryAllocateInfo){
                             .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                             .allocationSize = mr.size,
                             .memoryTypeIndex = memory_type(mr.memoryTypeBits),
                          },
                          NULL, &mem));
   CHECK(vkBindBufferMemory(dev, buffer, mem, 0));
   return buffer;
}

static VkShaderModule
create_module(const uint32_t *code, size_t size)
{
   VkShaderModule module;
   CHECK(vkCreateShaderModule(
      dev,
      &(VkShaderModuleCreateInfo){
         .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
         .codeSize = size,
         .pCode = code,
      },
      NULL, &module));
   return module;
}

static void
create_device(void)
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
   vkEnumeratePhysicalDevices(instance, &count, &pdev);
   if (!count) {
      fprintf(stderr, "no device\n");
      exit(2);
   }
   CHECK(vkCreateDevice(
      pdev,
      &(VkDeviceCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
         .pNext =
            &(VkPhysicalDeviceVulkan13Features){
               .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
               .dynamicRendering = VK_TRUE,
               .pNext =
                  &(VkPhysicalDeviceExtendedDynamicState3FeaturesEXT){
                     .sType =
                        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_FEATURES_EXT,
                     .extendedDynamicState3RasterizationSamples = VK_TRUE,
                     .pNext =
                        &(VkPhysicalDeviceVulkan12Features){
                           .sType =
                              VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
                           .shaderOutputLayer = VK_TRUE,
                           .pNext =
                              &(VkPhysicalDeviceFragmentShaderInterlockFeaturesEXT){
                                 .sType =
                                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADER_INTERLOCK_FEATURES_EXT,
                                 .fragmentShaderSampleInterlock = VK_TRUE,
                              },
                        },
                  },
            },
         .pEnabledFeatures =
            &(VkPhysicalDeviceFeatures){
               .independentBlend = VK_TRUE,
               .sampleRateShading = VK_TRUE,
               .logicOp = VK_TRUE,
               .pipelineStatisticsQuery = VK_TRUE,
               .shaderCullDistance = VK_TRUE,
               .fragmentStoresAndAtomics = VK_TRUE,
            },
         .enabledExtensionCount = 3,
         .ppEnabledExtensionNames =
            (const char *[]){VK_EXT_EXTENDED_DYNAMIC_STATE_3_EXTENSION_NAME,
                             VK_EXT_FRAGMENT_SHADER_INTERLOCK_EXTENSION_NAME,
                             VK_EXT_SHADER_STENCIL_EXPORT_EXTENSION_NAME},
         .queueCreateInfoCount = 1,
         .pQueueCreateInfos =
            &(VkDeviceQueueCreateInfo){
               .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
               .queueCount = 1,
               .pQueuePriorities = (float[]){1},
            },
      },
      NULL, &dev));
   set_samples = (PFN_vkCmdSetRasterizationSamplesEXT)vkGetDeviceProcAddr(
      dev, "vkCmdSetRasterizationSamplesEXT");
   CHECK(vkCreateCommandPool(
      dev,
      &(VkCommandPoolCreateInfo){
         .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      },
      NULL, &pool));
}

static void
create_objects(void)
{
   VkDescriptorSetLayout set_layout;
   CHECK(vkCreateDescriptorSetLayout(
      dev,
      &(VkDescriptorSetLayoutCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
         .bindingCount = 2,
         .pBindings =
            (VkDescriptorSetLayoutBinding[]){
               {
                  .binding = 0,
                  .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                  .descriptorCount = 1,
                  .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
               },
               {
                  .binding = 1,
                  .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                  .descriptorCount = 1,
                  .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
               },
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
            &(VkPushConstantRange){VK_SHADER_STAGE_FRAGMENT_BIT, 0, 16},
      },
      NULL, &layout));

   VkDescriptorPool descriptors;
   CHECK(vkCreateDescriptorPool(
      dev,
      &(VkDescriptorPoolCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
         .maxSets = 1,
         .poolSizeCount = 2,
         .pPoolSizes =
            (VkDescriptorPoolSize[]){
               {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1},
               {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1},
            },
      },
      NULL, &descriptors));
   CHECK(vkAllocateDescriptorSets(
      dev,
      &(VkDescriptorSetAllocateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
         .descriptorPool = descriptors,
         .descriptorSetCount = 1,
         .pSetLayouts = &set_layout,
      },
      &set));
   VkSampler sampler;
   CHECK(vkCreateSampler(dev,
                         &(VkSamplerCreateInfo){
                            .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
                            .magFilter = VK_FILTER_LINEAR,
                            .minFilter = VK_FILTER_LINEAR,
                         },
                         NULL, &sampler));
   VkImageView view;
   create_image(VK_FORMAT_R8G8B8A8_UNORM, VK_SAMPLE_COUNT_1_BIT, 1,
                VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_ASPECT_COLOR_BIT, &view);
   vkUpdateDescriptorSets(
      dev, 2,
      (VkWriteDescriptorSet[]){
         {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = set,
            .dstBinding = 0,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            .pImageInfo =
               &(VkDescriptorImageInfo){
                  sampler, view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
         },
         {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = set,
            .dstBinding = 1,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .pBufferInfo =
               &(VkDescriptorBufferInfo){create_buffer(), 0, VK_WHOLE_SIZE},
         },
      },
      0, NULL);
   create_image(VK_FORMAT_D32_SFLOAT, samples, 1,
                VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                VK_IMAGE_ASPECT_DEPTH_BIT, &depth_view);
   create_image(VK_FORMAT_D32_SFLOAT, samples, LAYERS,
                VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                VK_IMAGE_ASPECT_DEPTH_BIT, &layered_depth_view);
   create_image(VK_FORMAT_D32_SFLOAT_S8_UINT, samples, 1,
                VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT,
                &depth_stencil_view);

   vs = create_module(sample_shading_targets_vert,
                      sizeof(sample_shading_targets_vert));
   vs_cull = create_module(sample_shading_targets_cull_vert,
                           sizeof(sample_shading_targets_cull_vert));
   vs_layered = create_module(sample_shading_targets_layered_vert,
                              sizeof(sample_shading_targets_layered_vert));
   fs = create_module(sample_shading_targets_frag,
                      sizeof(sample_shading_targets_frag));
   fs_depth = create_module(sample_shading_targets_depth_frag,
                            sizeof(sample_shading_targets_depth_frag));
   fs_stencil = create_module(sample_shading_targets_stencil_frag,
                              sizeof(sample_shading_targets_stencil_frag));
   fs_early = create_module(sample_shading_targets_early_frag,
                            sizeof(sample_shading_targets_early_frag));
   fs_mask = create_module(sample_shading_targets_mask_frag,
                           sizeof(sample_shading_targets_mask_frag));
   fs_interlock = create_module(sample_shading_targets_interlock_frag,
                                sizeof(sample_shading_targets_interlock_frag));
   fs_interlock_depth =
      create_module(sample_shading_targets_interlock_depth_frag,
                    sizeof(sample_shading_targets_interlock_depth_frag));

   CHECK(vkCreateQueryPool(
      dev,
      &(VkQueryPoolCreateInfo){
         .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
         .queryType = VK_QUERY_TYPE_PIPELINE_STATISTICS,
         .queryCount = 1,
         .pipelineStatistics =
            VK_QUERY_PIPELINE_STATISTIC_FRAGMENT_SHADER_INVOCATIONS_BIT,
      },
      NULL, &queries));
}

static VkResult
create_pipeline(unsigned f, uint32_t targets, uint32_t flags,
                VkPipeline *pipeline)
{
   VkFormat attachment_formats[MAX_TARGETS];
   VkPipelineColorBlendAttachmentState blend[MAX_TARGETS];
   for (uint32_t i = 0; i < targets; i++) {
      attachment_formats[i] =
         i == 3 && (flags & UNBOUND) ? VK_FORMAT_UNDEFINED
                                     : target_format(f, i);
      blend[i] = (VkPipelineColorBlendAttachmentState){
         .blendEnable = (flags & BLEND) != 0,
         .srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA,
         .dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
         .srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE,
         .dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO,
         .colorWriteMask = (i == 3 && (flags & MASKED)) || (flags & NO_WRITES)
                              ? 0
                           : flags & PARTIAL_MASK ? 0x5
                                                  : 0xf,
      };
      if (i == 3 && (flags & CONSTANTS)) {
         blend[i].blendEnable = VK_TRUE;
         blend[i].srcColorBlendFactor = VK_BLEND_FACTOR_CONSTANT_COLOR;
      }
   }

   const bool dynamic = flags & DYNAMIC_COUNT;
   const uint32_t attachment_count = flags & NO_TARGETS ? 0 : targets;
   const VkFormat depth_format = flags & STENCIL ? VK_FORMAT_D32_SFLOAT_S8_UINT
                                 : flags & DEPTH ? VK_FORMAT_D32_SFLOAT
                                                 : VK_FORMAT_UNDEFINED;
   const VkStencilOpState stencil = {
      .passOp = VK_STENCIL_OP_REPLACE,
      .compareOp = VK_COMPARE_OP_ALWAYS,
      .compareMask = 0xff,
      .writeMask = 0xff,
   };
   const struct {
      uint32_t targets;
      VkBool32 kill, sampled, chain;
      uint32_t last_comps;
      VkBool32 writes, loop, barrier, coords, kill_sample, count;
   } constants = {targets,
                  (flags & KILL) != 0,
                  (flags & SAMPLED) != 0,
                  (flags & CHAIN) != 0,
                  flags & LAST_X     ? 1
                  : flags & LAST_XY  ? 2
                  : flags & LAST_XYZ ? 3
                                     : 4,
                  (flags & WRITES) != 0,
                  (flags & LOOP) != 0,
                  (flags & BARRIER) != 0,
                  (flags & COORDS) != 0,
                  (flags & KILL_SAMPLE) != 0,
                  (flags & NO_COUNT) == 0};
   const VkSpecializationInfo specialization = {
      .mapEntryCount = 11,
      .pMapEntries =
         (VkSpecializationMapEntry[]){
            {0, 0, 4}, {1, 4, 4}, {2, 8, 4}, {3, 12, 4}, {4, 16, 4},
            {5, 20, 4}, {6, 24, 4}, {7, 28, 4}, {8, 32, 4}, {9, 36, 4},
            {10, 40, 4}},
      .dataSize = sizeof(constants),
      .pData = &constants,
   };
   return vkCreateGraphicsPipelines(
      dev, VK_NULL_HANDLE, 1,
      &(VkGraphicsPipelineCreateInfo){
         .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
         .pNext =
            &(VkPipelineRenderingCreateInfo){
               .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
               .colorAttachmentCount = attachment_count,
               .pColorAttachmentFormats = attachment_formats,
               .depthAttachmentFormat = depth_format,
               .stencilAttachmentFormat =
                  flags & STENCIL ? depth_format : VK_FORMAT_UNDEFINED,
            },
         .stageCount = 2,
         .pStages =
            (VkPipelineShaderStageCreateInfo[]){
               {
                  .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                  .stage = VK_SHADER_STAGE_VERTEX_BIT,
                  .module = flags & CULL      ? vs_cull
                            : flags & LAYERED ? vs_layered
                                              : vs,
                  .pName = "main",
               },
               {
                  .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                  .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
                  .module = flags & STENCIL ? fs_stencil
                            : (flags & INTERLOCK) && (flags & DEPTH)
                               ? fs_interlock_depth
                            : flags & DEPTH       ? fs_depth
                            : flags & EARLY_TESTS ? fs_early
                            : flags & MASK_OUTPUT ? fs_mask
                            : flags & INTERLOCK   ? fs_interlock
                                                  : fs,
                  .pName = "main",
                  .pSpecializationInfo = &specialization,
               },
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
               .pScissors = &(VkRect2D){{0, 0}, {SIZE, SIZE}},
            },
         .pRasterizationState =
            &(VkPipelineRasterizationStateCreateInfo){
               .sType =
                  VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
               .lineWidth = 1,
            },
         .pMultisampleState =
            &(VkPipelineMultisampleStateCreateInfo){
               .sType =
                  VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
               .rasterizationSamples = dynamic ? VK_SAMPLE_COUNT_1_BIT
                                               : samples,
               .sampleShadingEnable = VK_TRUE,
               .minSampleShading = 1,
               .pSampleMask = flags & SAMPLE_MASK ? &(VkSampleMask){0x5}
                              : flags & FIRST_TWO ? &(VkSampleMask){0x3}
                                                  : NULL,
               .alphaToCoverageEnable = (flags & ALPHA_TO_COVERAGE) != 0,
            },
         .pDepthStencilState =
            &(VkPipelineDepthStencilStateCreateInfo){
               .sType =
                  VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
               .depthTestEnable = (flags & DEPTH) != 0,
               .depthWriteEnable = (flags & DEPTH) != 0,
               .depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL,
               .stencilTestEnable = (flags & STENCIL) != 0,
               .front = stencil,
               .back = stencil,
            },
         .pColorBlendState =
            &(VkPipelineColorBlendStateCreateInfo){
               .sType =
                  VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
               .logicOpEnable = (flags & LOGIC_OP) != 0,
               .logicOp = VK_LOGIC_OP_XOR,
               .attachmentCount = attachment_count,
               .pAttachments = blend,
               .blendConstants = {0.25, 0.5, 0.75, 1},
            },
         .pDynamicState =
            &(VkPipelineDynamicStateCreateInfo){
               .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
               .dynamicStateCount = dynamic,
               .pDynamicStates =
                  (VkDynamicState[]){
                     VK_DYNAMIC_STATE_RASTERIZATION_SAMPLES_EXT},
            },
         .layout = layout,
      },
      NULL, pipeline);
}

static VkResult
draw(VkPipeline pipeline, const VkImageView *views, uint32_t targets,
     uint32_t flags)
{
   VkRenderingAttachmentInfo attachments[MAX_TARGETS];
   for (uint32_t i = 0; i < targets; i++) {
      attachments[i] = (VkRenderingAttachmentInfo){
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = i == 3 && (flags & UNBOUND) ? VK_NULL_HANDLE : views[i],
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
   }

   const VkRenderingAttachmentInfo depth = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = flags & LAYERED   ? layered_depth_view
                   : flags & STENCIL ? depth_stencil_view
                                     : depth_view,
      .imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      .clearValue.depthStencil.depth = 1,
   };

   VkCommandBuffer cb = begin();
   if (flags & STATISTICS) {
      vkCmdResetQueryPool(cb, queries, 0, 1);
      vkCmdBeginQuery(cb, queries, 0, 0);
   }
   vkCmdBeginRendering(
      cb, &(VkRenderingInfo){
             .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
             .renderArea = {{0, 0}, {SIZE, SIZE}},
             .layerCount = flags & LAYERED ? LAYERS : 1,
             .colorAttachmentCount = flags & NO_TARGETS ? 0 : targets,
             .pColorAttachments = attachments,
             .pDepthAttachment = flags & DEPTH ? &depth : NULL,
             .pStencilAttachment = flags & STENCIL ? &depth : NULL,
          });
   vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
   if (flags & DYNAMIC_COUNT)
      set_samples(cb, samples);
   vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1,
                           &set, 0, NULL);
   vkCmdPushConstants(cb, layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, 16,
                      (float[]){0.5, 0.25, 2, 1});
   vkCmdDraw(cb, 3, flags & LAYERED ? LAYERS : 1, 0, 0);
   vkCmdEndRendering(cb);
   if (flags & STATISTICS)
      vkCmdEndQuery(cb, queries, 0);
   const VkResult result = vkEndCommandBuffer(cb);
   vkFreeCommandBuffers(dev, pool, 1, &cb);
   return result;
}

int
main(int argc, char **argv)
{
   if (argc < 2) {
      fprintf(stderr, "usage: %s SAMPLES [CASE [may-refuse]]\n", argv[0]);
      return 2;
   }
   samples = atoi(argv[1]);
   const bool may_refuse = argc > 3 && !strcmp(argv[3], "may-refuse");
   create_device();
   create_objects();

   unsigned failed = 0, refused = 0, passed = 0;
   for (unsigned f = 0; f < ARRAY_SIZE(formats); f++) {
      const VkImageUsageFlags usage =
         VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | formats[f].usage;
      const bool mixed = formats[f].last != VK_FORMAT_UNDEFINED;
      VkImageView views[MAX_TARGETS], layered_views[MAX_TARGETS];
      bool blendable = true;

      for (uint32_t t = 0; t < MAX_TARGETS; t++) {
         const VkFormat format = target_format(f, t);
         VkImageFormatProperties props;
         CHECK(vkGetPhysicalDeviceImageFormatProperties(
            pdev, format, VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_OPTIMAL, usage, 0,
            &props));
         if (!(props.sampleCounts & samples)) {
            fprintf(stderr, "no %s targets with %u samples\n",
                    formats[f].name, samples);
            return 2;
         }
         VkFormatProperties format_props;
         vkGetPhysicalDeviceFormatProperties(pdev, format, &format_props);
         blendable &= (format_props.optimalTilingFeatures &
                       VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT) != 0;

         create_image(format, samples, 1, usage, VK_IMAGE_ASPECT_COLOR_BIT,
                      &views[t]);
         create_image(format, samples, LAYERS, usage,
                      VK_IMAGE_ASPECT_COLOR_BIT, &layered_views[t]);
      }

      for (uint32_t targets = 5; targets <= MAX_TARGETS; targets++) {
         for (unsigned v = 0; v < ARRAY_SIZE(variants); v++) {
            const uint32_t flags = variants[v].flags;
            if (((flags & (BLEND | CONSTANTS)) && !blendable) ||
                /* Smaller targets than RGBA32F need the other variants only
                 * once. Side effects, early tests and loops compile
                 * differently if all targets fit in the tile. */
                ((flags & ~DYNAMIC_COUNT) &&
                 !(flags & (WRITES | INTERLOCK | EARLY_TESTS | LOOP)) &&
                 targets != MAX_TARGETS && f > 0) ||
                (mixed && targets != MAX_TARGETS))
               continue;

            char name[128];
            snprintf(name, sizeof(name), "%u %s targets, %s", targets,
                     formats[f].name, variants[v].name);
            if (argc > 2 && !strstr(name, argv[2]))
               continue;
            /* Names the case if the driver aborts. */
            fprintf(stderr, "%s\n", name);

            VkPipeline pipeline = VK_NULL_HANDLE;
            const char *call = "vkCreateGraphicsPipelines";
            VkResult result =
               create_pipeline(f, targets, flags, &pipeline);
            if (result == VK_SUCCESS) {
               call = "vkEndCommandBuffer";
               result = draw(pipeline, flags & LAYERED ? layered_views : views,
                             targets, flags);
            }
            if (result == VK_SUCCESS) {
               passed++;
            } else if (may_refuse && result == VK_ERROR_FEATURE_NOT_PRESENT) {
               refused++;
            } else {
               printf("FAIL: %u samples, %s: %s returned %d\n", samples, name,
                      call, result);
               failed++;
            }
            vkDestroyPipeline(dev, pipeline, NULL);
         }
      }
   }
   printf("%u samples: %u draws recorded, %u refused, %u failed\n", samples,
          passed, refused, failed);
   return failed || passed + refused == 0 ? 1 : 0;
}
