/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Clears an image that was sampled before, at the end of a command buffer, and
 * samples it again in the next one. If the driver clears a compressed image by
 * writing its compression metadata as plain memory, M5 can go on using the old
 * metadata, and the image doesn't read as cleared.
 *
 * Each round, in one submission:
 *    1. draw noise into the image, which it can't compress to solid tiles
 *    2. sample every texel
 *    3. clear the image, as the last command of the command buffer
 *    4. in the next command buffer, sample every texel and count those that
 *       are not the clear value
 * Then, in a submission of its own after the GPU has finished, step 4 again.
 * If only the first count is wrong, the memory is right.
 *
 * Runs with D32_SFLOAT and R8G8B8A8_UNORM, with a render pass that only clears
 * and with vkCmdClear*Image, sampling in compute and in fragment shaders.
 * Exit status 0 pass, 1 fail, 2 setup error.
 */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#include "hk_vulkan_clear_then_sample_shaders.h"

#define CHECK(call)                                                            \
   do {                                                                        \
      VkResult r_ = (call);                                                    \
      if (r_ != VK_SUCCESS) {                                                  \
         fprintf(stderr, "%s: %d\n", #call, r_);                               \
         exit(2);                                                              \
      }                                                                        \
   } while (0)

#define SIZE   256
#define ROUNDS 100

/* What the counts are for */
enum { SLOT_BEFORE, SLOT_NEXT, SLOT_IDLE, SLOTS };

struct push {
   float value;
   uint32_t slot;
   uint32_t seed;
};

static VkPhysicalDevice pdev;
static VkDevice dev;
static VkQueue queue;
static VkDescriptorSetLayout set_layout;
static VkPipelineLayout layout;
static VkPipeline count_comp, count_frag;

static VkDeviceMemory
allocate(VkMemoryRequirements req, VkMemoryPropertyFlags flags)
{
   VkPhysicalDeviceMemoryProperties mp;
   vkGetPhysicalDeviceMemoryProperties(pdev, &mp);
   uint32_t type = 0;
   while (type < mp.memoryTypeCount &&
          (!(req.memoryTypeBits & (1u << type)) ||
           (mp.memoryTypes[type].propertyFlags & flags) != flags))
      type++;
   if (type == mp.memoryTypeCount) {
      fprintf(stderr, "no memory type for %#x\n", flags);
      exit(2);
   }
   const VkMemoryAllocateInfo info = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = req.size,
      .memoryTypeIndex = type,
   };
   VkDeviceMemory memory;
   CHECK(vkAllocateMemory(dev, &info, NULL, &memory));
   return memory;
}

static VkPipelineShaderStageCreateInfo
stage(VkShaderStageFlagBits bit, const uint32_t *code, size_t size)
{
   const VkShaderModuleCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = size,
      .pCode = code,
   };
   VkShaderModule module;
   CHECK(vkCreateShaderModule(dev, &info, NULL, &module));
   return (VkPipelineShaderStageCreateInfo){
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
      .stage = bit,
      .module = module,
      .pName = "main",
   };
}

/* One triangle over a SIZE x SIZE target of this format, or of none */
static VkPipeline
graphics(const uint32_t *frag, size_t frag_size, VkFormat format)
{
   const bool depth = format == VK_FORMAT_D32_SFLOAT;
   const bool colour = format != VK_FORMAT_UNDEFINED && !depth;
   const VkPipelineRenderingCreateInfo rendering = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
      .colorAttachmentCount = colour,
      .pColorAttachmentFormats = &format,
      .depthAttachmentFormat = depth ? format : VK_FORMAT_UNDEFINED,
   };
   const VkPipelineShaderStageCreateInfo stages[] = {
      stage(VK_SHADER_STAGE_VERTEX_BIT, cts_full, sizeof(cts_full)),
      stage(VK_SHADER_STAGE_FRAGMENT_BIT, frag, frag_size),
   };
   const VkViewport viewport = {0, 0, SIZE, SIZE, 0, 1};
   const VkRect2D scissor = {{0, 0}, {SIZE, SIZE}};
   const VkPipelineColorBlendAttachmentState blend = {.colorWriteMask = 0xf};
   const VkGraphicsPipelineCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = &rendering,
      .stageCount = 2,
      .pStages = stages,
      .pVertexInputState = &(VkPipelineVertexInputStateCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO},
      .pInputAssemblyState = &(VkPipelineInputAssemblyStateCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
         .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST},
      .pViewportState = &(VkPipelineViewportStateCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
         .viewportCount = 1, .pViewports = &viewport,
         .scissorCount = 1, .pScissors = &scissor},
      .pRasterizationState = &(VkPipelineRasterizationStateCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
         .lineWidth = 1},
      .pMultisampleState = &(VkPipelineMultisampleStateCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
         .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT},
      .pDepthStencilState = &(VkPipelineDepthStencilStateCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
         .depthTestEnable = depth,
         .depthWriteEnable = depth,
         .depthCompareOp = VK_COMPARE_OP_ALWAYS},
      .pColorBlendState = &(VkPipelineColorBlendStateCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
         .attachmentCount = colour, .pAttachments = &blend},
      .layout = layout,
   };
   VkPipeline pipeline;
   CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &info, NULL,
                                   &pipeline));
   return pipeline;
}

static void
barrier(VkCommandBuffer cmd, VkImage img, VkImageAspectFlags aspect,
        VkImageLayout from, VkImageLayout to)
{
   const VkImageMemoryBarrier2 b = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
      .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
      .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT |
                       VK_ACCESS_2_MEMORY_WRITE_BIT,
      .oldLayout = from,
      .newLayout = to,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = img,
      .subresourceRange = {aspect, 0, 1, 0, 1},
   };
   vkCmdPipelineBarrier2(cmd, &(VkDependencyInfo){
                                 .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                                 .imageMemoryBarrierCount = 1,
                                 .pImageMemoryBarriers = &b});
}

static void
begin(VkCommandBuffer cmd)
{
   CHECK(vkResetCommandBuffer(cmd, 0));
   CHECK(vkBeginCommandBuffer(
      cmd, &(VkCommandBufferBeginInfo){
              .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}));
}

static void
submit(const VkCommandBuffer *cmds, uint32_t count, VkFence fence)
{
   const VkSubmitInfo info = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = count,
      .pCommandBuffers = cmds,
   };
   CHECK(vkQueueSubmit(queue, 1, &info, fence));
   CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, 20000000000ull));
   CHECK(vkResetFences(dev, 1, &fence));
}

/* A pass that stores its attachment, if there is one, and clears it to the
 * value, if there is one */
static void
begin_pass(VkCommandBuffer cmd, VkImageView view, bool depth,
           const VkClearValue *value)
{
   VkRenderingAttachmentInfo att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = view,
      .imageLayout = depth ? VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL
                           : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .loadOp = value ? VK_ATTACHMENT_LOAD_OP_CLEAR
                      : VK_ATTACHMENT_LOAD_OP_DONT_CARE,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   if (value)
      att.clearValue = *value;
   const VkRenderingInfo info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {{0, 0}, {SIZE, SIZE}},
      .layerCount = 1,
      .colorAttachmentCount = view && !depth,
      .pColorAttachments = &att,
      .pDepthAttachment = view && depth ? &att : NULL,
   };
   vkCmdBeginRendering(cmd, &info);
}

/* Count the texels that are not push->value */
static void
count(VkCommandBuffer cmd, bool frag, VkDescriptorSet set,
      const struct push *push)
{
   const VkPipelineBindPoint point =
      frag ? VK_PIPELINE_BIND_POINT_GRAPHICS : VK_PIPELINE_BIND_POINT_COMPUTE;
   vkCmdBindPipeline(cmd, point, frag ? count_frag : count_comp);
   vkCmdBindDescriptorSets(cmd, point, layout, 0, 1, &set, 0, NULL);
   vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_ALL, 0, sizeof(*push), push);
   if (frag) {
      begin_pass(cmd, VK_NULL_HANDLE, false, NULL);
      vkCmdDraw(cmd, 3, 1, 0, 0);
      vkCmdEndRendering(cmd);
   } else {
      vkCmdDispatch(cmd, SIZE / 8, SIZE / 8, 1);
   }
}

static bool
run(VkFormat format, bool clear_cmd, bool frag, VkCommandPool pool,
    VkDescriptorPool desc_pool)
{
   const bool depth = format == VK_FORMAT_D32_SFLOAT;
   const VkImageAspectFlags aspect =
      depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
   const VkImageLayout ATT = depth ? VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL
                                   : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
   const VkImageLayout READ = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
   const VkImageLayout DST = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;

   const VkImageCreateInfo iinfo = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = format,
      .extent = {SIZE, SIZE, 1},
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
               (depth ? VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT
                      : VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT),
   };
   VkImage img;
   CHECK(vkCreateImage(dev, &iinfo, NULL, &img));
   VkMemoryRequirements req;
   vkGetImageMemoryRequirements(dev, img, &req);
   VkDeviceMemory img_mem = allocate(req, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
   CHECK(vkBindImageMemory(dev, img, img_mem, 0));
   const VkImageViewCreateInfo vinfo = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = img,
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = format,
      .subresourceRange = {aspect, 0, 1, 0, 1},
   };
   VkImageView view;
   CHECK(vkCreateImageView(dev, &vinfo, NULL, &view));

   const VkBufferCreateInfo binfo = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = SLOTS * sizeof(uint32_t),
      .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
   };
   VkBuffer buf;
   CHECK(vkCreateBuffer(dev, &binfo, NULL, &buf));
   vkGetBufferMemoryRequirements(dev, buf, &req);
   VkDeviceMemory buf_mem =
      allocate(req, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                       VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
   CHECK(vkBindBufferMemory(dev, buf, buf_mem, 0));
   volatile uint32_t *bad;
   CHECK(vkMapMemory(dev, buf_mem, 0, VK_WHOLE_SIZE, 0, (void **)&bad));

   VkSampler sampler;
   CHECK(vkCreateSampler(
      dev,
      &(VkSamplerCreateInfo){.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO},
      NULL, &sampler));
   VkDescriptorSet set;
   CHECK(vkAllocateDescriptorSets(
      dev,
      &(VkDescriptorSetAllocateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
         .descriptorPool = desc_pool,
         .descriptorSetCount = 1,
         .pSetLayouts = &set_layout},
      &set));
   const VkWriteDescriptorSet writes[] = {
      {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
       .dstSet = set,
       .dstBinding = 0,
       .descriptorCount = 1,
       .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
       .pImageInfo = &(VkDescriptorImageInfo){sampler, view, READ}},
      {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
       .dstSet = set,
       .dstBinding = 1,
       .descriptorCount = 1,
       .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
       .pBufferInfo = &(VkDescriptorBufferInfo){buf, 0, VK_WHOLE_SIZE}},
   };
   vkUpdateDescriptorSets(dev, 2, writes, 0, NULL);

   VkPipeline noise = graphics(cts_noise, sizeof(cts_noise), format);
   VkCommandBuffer cmds[3];
   CHECK(vkAllocateCommandBuffers(
      dev,
      &(VkCommandBufferAllocateInfo){
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
         .commandPool = pool,
         .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
         .commandBufferCount = 3},
      cmds));
   VkFence fence;
   CHECK(vkCreateFence(
      dev, &(VkFenceCreateInfo){.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO},
      NULL, &fence));

   unsigned bad_rounds = 0, most_next = 0, most_idle = 0, fewest_noise = ~0u;
   for (uint32_t i = 0; i < ROUNDS; ++i) {
      struct push push = {
         .value = (float)(20 + i * 37 % 200) / 255.0f,
         .slot = SLOT_BEFORE,
         .seed = i,
      };
      VkClearValue value;
      if (depth)
         value.depthStencil = (VkClearDepthStencilValue){push.value, 0};
      else
         value.color = (VkClearColorValue){
            .float32 = {push.value, push.value, push.value, push.value}};
      bad[SLOT_BEFORE] = bad[SLOT_NEXT] = bad[SLOT_IDLE] = 0;

      VkCommandBuffer cmd = cmds[0];
      begin(cmd);
      barrier(cmd, img, aspect, VK_IMAGE_LAYOUT_UNDEFINED, ATT);
      begin_pass(cmd, view, depth, NULL);
      vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, noise);
      vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_ALL, 0, sizeof(push),
                         &push);
      vkCmdDraw(cmd, 3, 1, 0, 0);
      vkCmdEndRendering(cmd);
      barrier(cmd, img, aspect, ATT, READ);
      count(cmd, frag, set, &push);
      barrier(cmd, img, aspect, READ, clear_cmd ? DST : ATT);
      if (!clear_cmd) {
         begin_pass(cmd, view, depth, &value);
         vkCmdEndRendering(cmd);
      } else if (depth) {
         vkCmdClearDepthStencilImage(cmd, img, DST, &value.depthStencil, 1,
                                     &vinfo.subresourceRange);
      } else {
         vkCmdClearColorImage(cmd, img, DST, &value.color, 1,
                              &vinfo.subresourceRange);
      }
      CHECK(vkEndCommandBuffer(cmd));

      cmd = cmds[1];
      begin(cmd);
      barrier(cmd, img, aspect, clear_cmd ? DST : ATT, READ);
      push.slot = SLOT_NEXT;
      count(cmd, frag, set, &push);
      CHECK(vkEndCommandBuffer(cmd));
      submit(cmds, 2, fence);

      cmd = cmds[2];
      begin(cmd);
      push.slot = SLOT_IDLE;
      count(cmd, frag, set, &push);
      CHECK(vkEndCommandBuffer(cmd));
      submit(&cmds[2], 1, fence);

      const unsigned noisy = bad[SLOT_BEFORE], next = bad[SLOT_NEXT],
                     idle = bad[SLOT_IDLE];
      fewest_noise = noisy < fewest_noise ? noisy : fewest_noise;
      most_next = next > most_next ? next : most_next;
      most_idle = idle > most_idle ? idle : most_idle;
      bad_rounds += next || idle;
   }

   /* Nearly all of the noise differs from the clear value. If it doesn't, the
    * test didn't sample what it drew. */
   const bool drew = fewest_noise > SIZE * SIZE * 9 / 10;
   printf("%s  %-8s  %-16s  %-8s  bad rounds %3u/%u, most wrong texels %5u, "
          "again when idle %5u%s\n",
          bad_rounds || !drew ? "FAIL" : "pass", depth ? "D32" : "RGBA8",
          clear_cmd ? "vkCmdClear*Image" : "clear-only pass",
          frag ? "fragment" : "compute", bad_rounds, ROUNDS, most_next,
          most_idle, drew ? "" : " (no noise drawn)");
   return !bad_rounds && drew;
}

int
main(void)
{
   const VkInstanceCreateInfo iinfo = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo =
         &(VkApplicationInfo){.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
                              .apiVersion = VK_API_VERSION_1_3},
   };
   VkInstance instance;
   CHECK(vkCreateInstance(&iinfo, NULL, &instance));
   uint32_t n = 1;
   const VkResult res = vkEnumeratePhysicalDevices(instance, &n, &pdev);
   if ((res != VK_SUCCESS && res != VK_INCOMPLETE) || !n) {
      fprintf(stderr, "no Vulkan device\n");
      return 2;
   }
   VkPhysicalDeviceProperties props;
   vkGetPhysicalDeviceProperties(pdev, &props);
   printf("%s\n", props.deviceName);

   const float priority = 1;
   VkPhysicalDeviceVulkan13Features f13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .synchronization2 = VK_TRUE,
      .dynamicRendering = VK_TRUE,
   };
   const VkDeviceCreateInfo dinfo = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &f13,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos =
         &(VkDeviceQueueCreateInfo){
            .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
            .queueCount = 1,
            .pQueuePriorities = &priority},
      .pEnabledFeatures =
         &(VkPhysicalDeviceFeatures){.fragmentStoresAndAtomics = VK_TRUE},
   };
   CHECK(vkCreateDevice(pdev, &dinfo, NULL, &dev));
   vkGetDeviceQueue(dev, 0, 0, &queue);

   const VkDescriptorSetLayoutBinding bindings[] = {
      {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_ALL,
       NULL},
      {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_ALL, NULL},
   };
   CHECK(vkCreateDescriptorSetLayout(
      dev,
      &(VkDescriptorSetLayoutCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
         .bindingCount = 2,
         .pBindings = bindings},
      NULL, &set_layout));
   CHECK(vkCreatePipelineLayout(
      dev,
      &(VkPipelineLayoutCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
         .setLayoutCount = 1,
         .pSetLayouts = &set_layout,
         .pushConstantRangeCount = 1,
         .pPushConstantRanges = &(VkPushConstantRange){VK_SHADER_STAGE_ALL, 0,
                                                       sizeof(struct push)}},
      NULL, &layout));
   const VkComputePipelineCreateInfo cinfo = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = stage(VK_SHADER_STAGE_COMPUTE_BIT, cts_count_comp,
                     sizeof(cts_count_comp)),
      .layout = layout,
   };
   CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cinfo, NULL,
                                  &count_comp));
   count_frag =
      graphics(cts_count_frag, sizeof(cts_count_frag), VK_FORMAT_UNDEFINED);

   VkCommandPool pool;
   CHECK(vkCreateCommandPool(
      dev,
      &(VkCommandPoolCreateInfo){
         .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
         .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT},
      NULL, &pool));
   const VkDescriptorPoolSize sizes[] = {
      {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 8},
      {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 8},
   };
   VkDescriptorPool desc_pool;
   CHECK(vkCreateDescriptorPool(
      dev,
      &(VkDescriptorPoolCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
         .maxSets = 8,
         .poolSizeCount = 2,
         .pPoolSizes = sizes},
      NULL, &desc_pool));

   const VkFormat formats[] = {VK_FORMAT_D32_SFLOAT, VK_FORMAT_R8G8B8A8_UNORM};
   bool ok = true;
   for (unsigned c = 0; c < 8; ++c)
      ok &= run(formats[(c >> 1) & 1], c & 4, c & 1, pool, desc_pool);
   return ok ? 0 : 1;
}
