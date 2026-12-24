/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * A vertex shader that finds the transform and colour of an object with the
 * instance index. For direct draws of one instance Borealis binds a second
 * program that knows the index (hk_shader::single_instance_variant). Nothing
 * but the instance count, which is no state, tells the two apart.
 *
 * One pass draws every cell twice and changes nothing but the draws: one
 * instance, three, one again, a base instance, indexed, and an attachment clear
 * in between. The second round repeats each direct draw as an indirect one and
 * the other way around, which exchanges the programs for the draws of one
 * instance. It passes only where the depth is exactly equal, so both programs
 * have to compute the same position. The image is compared with a CPU
 * reference.
 *
 * Usage: brl-vulkan-single-instance-vs [--shim]
 * --shim: nothing is executed, do not check images.
 * Exit status 0 = pass, 77 = skip.
 */
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#include "brl_vulkan_single_instance_vs_shaders.h"
#include "vulkan_compile_count.h"

#define CHECK(call)                                                            \
  do {                                                                         \
    VkResult r = (call);                                                       \
    if (r != VK_SUCCESS) {                                                     \
      fprintf(stderr, "%s: %d\n", #call, r);                                   \
      exit(2);                                                                 \
    }                                                                          \
  } while (0)

#define CELL 16
#define COLUMNS 4
#define ROWS 5
#define WIDTH (COLUMNS * CELL)
#define HEIGHT (ROWS * CELL)

/* Every cell is drawn once in a round. A draw of n instances fills n cells. */
static const struct draw {
  bool indexed, indirect;
  uint32_t cell, instances, first_instance;
} draws[] = {
    {false, false, 0, 1, 0},  {false, false, 1, 3, 0}, {false, false, 4, 1, 0},
    {false, false, 5, 1, 2},  {true, false, 6, 1, 0},  {false, true, 7, 1, 3},
    {true, false, 8, 3, 0},   {true, false, 11, 1, 1}, {false, true, 12, 1, 0},
    {false, false, 13, 2, 1}, {true, true, 15, 1, 0},  {false, false, 17, 1, 4},
    {true, true, 18, 1, 5},   {false, false, 19, 1, 0},
};
#define DRAWS (sizeof(draws) / sizeof(draws[0]))
/* This cell is cleared in the middle of each round, before this draw. */
#define CLEARED_CELL 16
#define CLEAR_BEFORE 4

static const struct instances {
  float world[4][4][4]; /* columns */
  float colours[8][4];
} instances = {
#define WORLD(i)                                                               \
  {{0.5f, 0, 0.0371f, 0},                                                      \
   {0, 0.4f, 0.0533f, 0},                                                      \
   {0, 0, 0.1127f, 0},                                                         \
   {-1.0f + 0.5f * (i), -1.0f, 0.2179f, 1.0f}}
    .world = {WORLD(0), WORLD(1), WORLD(2), WORLD(3)},
    .colours = {{1.0f, 0.0f, 0.0f, 1.0f},
                {0.0f, 0.0f, 1.0f, 0.5f},
                {0.0f, 1.0f, 0.0f, 0.75f},
                {1.0f, 1.0f, 0.0f, 0.25f},
                {0.25f, 0.5f, 1.0f, 0.5f},
                {0.75f, 0.0f, 0.5f, 1.0f}},
};
static const float background[4] = {0.25f, 0.5f, 0.75f, 1.0f};
static const float cleared[4] = {1.0f, 0.0f, 1.0f, 1.0f};
static const VkFormat colour_format = VK_FORMAT_R8G8B8A8_UNORM;
static const VkFormat depth_format = VK_FORMAT_D32_SFLOAT;

/* One host-visible buffer holds all of the test's data. */
enum {
  CONSTANTS = 0,
  INDICES = 1024,
  INDIRECT_ARGS = 2048,
  READBACK = 4096,
  BUFFER_SIZE = READBACK + WIDTH * HEIGHT * 4,
};

static VkPhysicalDevice pdev;
static VkDevice dev;

static uint32_t memory_type(uint32_t bits, VkMemoryPropertyFlags want) {
  VkPhysicalDeviceMemoryProperties m;
  vkGetPhysicalDeviceMemoryProperties(pdev, &m);
  for (uint32_t i = 0; i < m.memoryTypeCount; i++)
    if ((bits & (1u << i)) && (m.memoryTypes[i].propertyFlags & want) == want)
      return i;
  fprintf(stderr, "no memory type\n");
  exit(2);
}

static VkDeviceMemory allocate(VkMemoryRequirements mr,
                               VkMemoryPropertyFlags want) {
  VkDeviceMemory mem;
  CHECK(vkAllocateMemory(dev, &(VkMemoryAllocateInfo){
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = mr.size,
      .memoryTypeIndex = memory_type(mr.memoryTypeBits, want)}, NULL, &mem));
  return mem;
}

struct target {
  VkImage image;
  VkDeviceMemory mem;
  VkImageView view;
};

static struct target target(VkFormat format, VkImageUsageFlags usage,
                            VkImageAspectFlags aspect) {
  struct target t;
  CHECK(vkCreateImage(dev, &(VkImageCreateInfo){
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D,
      .format = format, .extent = {WIDTH, HEIGHT, 1}, .mipLevels = 1,
      .arrayLayers = 1, .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL, .usage = usage}, NULL, &t.image));
  VkMemoryRequirements mr;
  vkGetImageMemoryRequirements(dev, t.image, &mr);
  t.mem = allocate(mr, 0);
  CHECK(vkBindImageMemory(dev, t.image, t.mem, 0));
  CHECK(vkCreateImageView(dev, &(VkImageViewCreateInfo){
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = t.image,
      .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = format,
      .subresourceRange = {aspect, 0, 1, 0, 1}}, NULL, &t.view));
  return t;
}

static void destroy(struct target t) {
  vkDestroyImageView(dev, t.view, NULL);
  vkDestroyImage(dev, t.image, NULL);
  vkFreeMemory(dev, t.mem, NULL);
}

static VkShaderModule module(const uint32_t *code, size_t size) {
  VkShaderModule m;
  CHECK(vkCreateShaderModule(dev, &(VkShaderModuleCreateInfo){
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = size,
      .pCode = code}, NULL, &m));
  return m;
}

static VkPipeline pipeline(VkPipelineLayout layout, VkShaderModule vs,
                           VkShaderModule fs) {
  VkPipeline p;
  CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &(VkGraphicsPipelineCreateInfo){
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = &(VkPipelineRenderingCreateInfo){
          .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
          .colorAttachmentCount = 1, .pColorAttachmentFormats = &colour_format,
          .depthAttachmentFormat = depth_format},
      .stageCount = 2,
      .pStages = (VkPipelineShaderStageCreateInfo[]){
          {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0,
           VK_SHADER_STAGE_VERTEX_BIT, vs, "main", NULL},
          {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0,
           VK_SHADER_STAGE_FRAGMENT_BIT, fs, "main", NULL}},
      .pVertexInputState = &(VkPipelineVertexInputStateCreateInfo){
          .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO},
      .pInputAssemblyState = &(VkPipelineInputAssemblyStateCreateInfo){
          .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
          .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP},
      .pViewportState = &(VkPipelineViewportStateCreateInfo){
          .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
          .viewportCount = 1,
          .pViewports = &(VkViewport){0, 0, WIDTH, HEIGHT, 0, 1},
          .scissorCount = 1, .pScissors = &(VkRect2D){{0, 0}, {WIDTH, HEIGHT}}},
      .pRasterizationState = &(VkPipelineRasterizationStateCreateInfo){
          .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
          .lineWidth = 1},
      .pMultisampleState = &(VkPipelineMultisampleStateCreateInfo){
          .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
          .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT},
      .pDepthStencilState = &(VkPipelineDepthStencilStateCreateInfo){
          .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
          .depthTestEnable = VK_TRUE, .depthWriteEnable = VK_TRUE},
      .pColorBlendState = &(VkPipelineColorBlendStateCreateInfo){
          .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
          .attachmentCount = 1,
          .pAttachments = &(VkPipelineColorBlendAttachmentState){
              .colorWriteMask = 0xf}},
      .pDynamicState = &(VkPipelineDynamicStateCreateInfo){
          .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
          .dynamicStateCount = 1,
          .pDynamicStates = (VkDynamicState[]){VK_DYNAMIC_STATE_DEPTH_COMPARE_OP}},
      .layout = layout}, NULL, &p));
  return p;
}

static void record_draw(VkCommandBuffer cmd, VkBuffer buf, unsigned d,
                        bool indirect) {
  const struct draw *draw = &draws[d];
  const VkDeviceSize args = INDIRECT_ARGS + d * 32;
  if (indirect && draw->indexed)
    vkCmdDrawIndexedIndirect(cmd, buf, args, 1, 0);
  else if (indirect)
    vkCmdDrawIndirect(cmd, buf, args, 1, 0);
  else if (draw->indexed)
    vkCmdDrawIndexed(cmd, 4, draw->instances, 0, draw->cell * 4,
                     draw->first_instance);
  else
    vkCmdDraw(cmd, 4, draw->instances, draw->cell * 4, draw->first_instance);
}

/* The largest difference from `want` of a channel in a cell. */
static unsigned compare_cell(const uint8_t *pixels, unsigned cell,
                             const float want[4], const char *what) {
  unsigned worst = 0;
  for (unsigned n = 0; n < CELL * CELL * 4; n++) {
    const unsigned x = cell % COLUMNS * CELL + n / 4 % CELL;
    const unsigned y = cell / COLUMNS * CELL + n / 4 / CELL;
    const int got = pixels[(y * WIDTH + x) * 4 + n % 4];
    const unsigned delta = abs(got - (int)lrintf(want[n % 4] * 255.0f));
    worst = delta > worst ? delta : worst;
  }
  if (worst > 1)
    fprintf(stderr, "cell %u (%s): off by %u\n", cell, what, worst);
  return worst;
}

static bool compare(const uint8_t *pixels, unsigned rounds) {
  unsigned worst = compare_cell(pixels, CLEARED_CELL, cleared, "cleared");
  for (unsigned d = 0; d < DRAWS; d++) {
    for (unsigned i = 0; i < draws[d].instances; i++) {
      char what[80];
      snprintf(what, sizeof(what), "%s%s draw %u, instance %u of %u",
               draws[d].indirect ? "indirect" : "direct",
               draws[d].indexed ? " indexed" : "", d, i, draws[d].instances);
      float want[4];
      for (unsigned c = 0; c < 4; c++)
        want[c] = fabsf((rounds - 1) -
                        instances.colours[draws[d].first_instance + i][c]);
      const unsigned diff = compare_cell(pixels, draws[d].cell + i, want, what);
      worst = diff > worst ? diff : worst;
    }
  }
  printf("%u round%s: off by at most %u\n", rounds, rounds > 1 ? "s" : "",
         worst);
  return worst <= 1;
}

int main(int argc, char **argv) {
  const bool shim = argc > 1 && !strcmp(argv[1], "--shim");
  setenv("MESA_SHADER_CACHE_DISABLE", "true", 1);
  compile_count_enable();

  VkInstance inst;
  CHECK(vkCreateInstance(&(VkInstanceCreateInfo){
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &(VkApplicationInfo){
          .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
          .apiVersion = VK_API_VERSION_1_3}}, NULL, &inst));
  uint32_t n = 1;
  vkEnumeratePhysicalDevices(inst, &n, &pdev);
  if (n == 0) {
    fprintf(stderr, "no Vulkan device\n");
    return 2;
  }
  VkPhysicalDeviceVulkan11Features have11 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
  VkPhysicalDeviceFeatures2 have = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &have11};
  vkGetPhysicalDeviceFeatures2(pdev, &have);
  if (!have11.shaderDrawParameters || !have.features.drawIndirectFirstInstance) {
    printf("SKIP: no draw parameters\n");
    return 77;
  }
  CHECK(vkCreateDevice(pdev, &(VkDeviceCreateInfo){
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &(VkPhysicalDeviceVulkan13Features){
          .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
          .dynamicRendering = VK_TRUE,
          .pNext = &(VkPhysicalDeviceVulkan11Features){
              .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
              .shaderDrawParameters = VK_TRUE}},
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &(VkDeviceQueueCreateInfo){
          .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueCount = 1,
          .pQueuePriorities = (float[]){1}},
      .pEnabledFeatures = &(VkPhysicalDeviceFeatures){
          .drawIndirectFirstInstance = VK_TRUE}}, NULL, &dev));
  VkQueue queue;
  vkGetDeviceQueue(dev, 0, 0, &queue);

  const struct target colour =
      target(colour_format, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
             VK_IMAGE_ASPECT_COLOR_BIT);
  const struct target depth =
      target(depth_format, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
             VK_IMAGE_ASPECT_DEPTH_BIT);

  VkBuffer buf;
  CHECK(vkCreateBuffer(dev, &(VkBufferCreateInfo){
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = BUFFER_SIZE,
      .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT |
               VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT |
               VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
               VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT}, NULL, &buf));
  VkMemoryRequirements mr;
  vkGetBufferMemoryRequirements(dev, buf, &mr);
  const VkDeviceMemory buf_mem =
      allocate(mr, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                       VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
  CHECK(vkBindBufferMemory(dev, buf, buf_mem, 0));
  uint8_t *map;
  CHECK(vkMapMemory(dev, buf_mem, 0, BUFFER_SIZE, 0, (void **)&map));
  memset(map, 0, BUFFER_SIZE);
  memcpy(map + CONSTANTS, &instances, sizeof(instances));
  memcpy(map + INDICES, (uint16_t[]){0, 1, 2, 3}, 4 * sizeof(uint16_t));
  for (unsigned d = 0; d < DRAWS; d++) {
    uint8_t *args = map + INDIRECT_ARGS + d * 32;
    const uint32_t vertex = draws[d].cell * 4;
    if (draws[d].indexed)
      *(VkDrawIndexedIndirectCommand *)args = (VkDrawIndexedIndirectCommand){
          4, draws[d].instances, 0, vertex, draws[d].first_instance};
    else
      *(VkDrawIndirectCommand *)args = (VkDrawIndirectCommand){
          4, draws[d].instances, vertex, draws[d].first_instance};
  }

  VkDescriptorSetLayout set_layout;
  CHECK(vkCreateDescriptorSetLayout(dev, &(VkDescriptorSetLayoutCreateInfo){
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 1,
      .pBindings = &(VkDescriptorSetLayoutBinding){
          0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT,
          NULL}}, NULL, &set_layout));
  VkDescriptorPool set_pool;
  CHECK(vkCreateDescriptorPool(dev, &(VkDescriptorPoolCreateInfo){
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 1,
      .poolSizeCount = 1,
      .pPoolSizes = &(VkDescriptorPoolSize){
          VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1}}, NULL, &set_pool));
  VkDescriptorSet set;
  CHECK(vkAllocateDescriptorSets(dev, &(VkDescriptorSetAllocateInfo){
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = set_pool, .descriptorSetCount = 1,
      .pSetLayouts = &set_layout}, &set));
  vkUpdateDescriptorSets(dev, 1, &(VkWriteDescriptorSet){
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set,
      .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
      .pBufferInfo = &(VkDescriptorBufferInfo){buf, CONSTANTS,
                                               sizeof(instances)}}, 0, NULL);
  VkPipelineLayout layout;
  CHECK(vkCreatePipelineLayout(dev, &(VkPipelineLayoutCreateInfo){
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1, .pSetLayouts = &set_layout,
      .pushConstantRangeCount = 1,
      .pPushConstantRanges = &(VkPushConstantRange){
          VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(float)}}, NULL, &layout));
  const VkShaderModule vs =
      module(single_instance_vs_vert, sizeof(single_instance_vs_vert));
  const VkShaderModule fs =
      module(single_instance_vs_frag, sizeof(single_instance_vs_frag));
  const VkPipeline p = pipeline(layout, vs, fs);
  VkCommandPool pool;
  CHECK(vkCreateCommandPool(dev, &(VkCommandPoolCreateInfo){
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}, NULL, &pool));

  /* The first pass shows what the first round alone draws. */
  bool ok = true;
  for (unsigned rounds = 1; rounds <= 2; rounds++) {
    VkCommandBuffer cmd;
    CHECK(vkAllocateCommandBuffers(dev, &(VkCommandBufferAllocateInfo){
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = pool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1}, &cmd));
    CHECK(vkBeginCommandBuffer(cmd, &(VkCommandBufferBeginInfo){
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}));
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                         VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                             VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT,
                         0, 0, NULL, 0, NULL, 2, (VkImageMemoryBarrier[]){
        {.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
         .dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
         .newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .image = colour.image,
         .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
        {.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
         .dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
         .newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
         .image = depth.image,
         .subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1}}});
    vkCmdBeginRendering(cmd, &(VkRenderingInfo){
        .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
        .renderArea = {{0, 0}, {WIDTH, HEIGHT}}, .layerCount = 1,
        .colorAttachmentCount = 1,
        .pColorAttachments = &(VkRenderingAttachmentInfo){
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = colour.view,
            .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
            .clearValue.color.float32 = {background[0], background[1],
                                         background[2], background[3]}},
        .pDepthAttachment = &(VkRenderingAttachmentInfo){
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = depth.view,
            .imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
            .clearValue.depthStencil.depth = 1.0f}});
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1,
                            &set, 0, NULL);
    vkCmdBindIndexBuffer(cmd, buf, INDICES, VK_INDEX_TYPE_UINT16);

    struct compile_count count;
    compile_count_begin(&count);
    for (unsigned round = 0; round < rounds; round++) {
      vkCmdSetDepthCompareOp(cmd, round ? VK_COMPARE_OP_EQUAL
                                        : VK_COMPARE_OP_LESS);
      vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0,
                         sizeof(float), &(float){round});
      for (unsigned d = 0; d < DRAWS; d++) {
        if (d == CLEAR_BEFORE)
          vkCmdClearAttachments(cmd, 1, &(VkClearAttachment){
              VK_IMAGE_ASPECT_COLOR_BIT, 0,
              {.color.float32 = {cleared[0], cleared[1], cleared[2],
                                 cleared[3]}}},
              1, &(VkClearRect){
              {{CLEARED_CELL % COLUMNS * CELL, CLEARED_CELL / COLUMNS * CELL},
               {CELL, CELL}}, 0, 1});
        record_draw(cmd, buf, d, draws[d].indirect != round);
      }
    }
    vkCmdEndRendering(cmd);
    if (compile_count_own(&count)) {
      fprintf(stderr, "recording compiled %u shaders\n",
              compile_count_own(&count));
      ok = false;
    }

    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL, 1,
                         &(VkImageMemoryBarrier){
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        .newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        .image = colour.image,
        .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}});
    vkCmdCopyImageToBuffer(cmd, colour.image,
                           VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, buf, 1,
                           &(VkBufferImageCopy){
        .bufferOffset = READBACK,
        .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
        .imageExtent = {WIDTH, HEIGHT, 1}});
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &(VkMemoryBarrier){
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_HOST_READ_BIT}, 0, NULL, 0, NULL);
    CHECK(vkEndCommandBuffer(cmd));
    CHECK(vkQueueSubmit(queue, 1, &(VkSubmitInfo){
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1,
        .pCommandBuffers = &cmd}, VK_NULL_HANDLE));
    CHECK(vkQueueWaitIdle(queue));
    vkFreeCommandBuffers(dev, pool, 1, &cmd);
    if (!shim)
      ok &= compare(map + READBACK, rounds);
  }

  vkDestroyCommandPool(dev, pool, NULL);
  vkDestroyPipeline(dev, p, NULL);
  vkDestroyShaderModule(dev, vs, NULL);
  vkDestroyShaderModule(dev, fs, NULL);
  vkDestroyPipelineLayout(dev, layout, NULL);
  vkDestroyDescriptorPool(dev, set_pool, NULL);
  vkDestroyDescriptorSetLayout(dev, set_layout, NULL);
  vkDestroyBuffer(dev, buf, NULL);
  vkFreeMemory(dev, buf_mem, NULL);
  destroy(colour);
  destroy(depth);
  vkDestroyDevice(dev, NULL);
  vkDestroyInstance(inst, NULL);
  printf("%s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
