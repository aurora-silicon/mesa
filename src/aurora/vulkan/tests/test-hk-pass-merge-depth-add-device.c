/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * A render pass that has the colour attachment of the one before it and loads a
 * depth or stencil attachment that one didn't have (run under the no-op DRM
 * shim, one run per chip).
 *
 * Games blend an effect over the whole screen that samples the depth, and then
 * draw transparent geometry that tests it. Both can run in the same tiles, with
 * the depth loaded at their start. That holds as long as nothing writes the
 * depth: the first pass samples it from memory while the tiles have it too. So
 * the render has to end before the first draw or clear that does.
 *
 * Record such passes through the API and check the renders that come out: how
 * many there are, which draws, planes, loads and stores each has, and what it
 * waits for. Nothing is submitted.
 */
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_feedback_loop_clear_shaders.h"
#include "hk_pass_merge.h"
#include "vk_format.h"

#undef NDEBUG
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <strings.h>

static const char *context = "setup";
static unsigned failures;

#define CHECK(cond)                                                            \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "FAIL %s:%d: %s: %s\n", __FILE__, __LINE__, context,  \
                 #cond);                                                       \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

#define EXPECT(cond)                                                           \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "FAIL %s:%d: %s: %s\n", __FILE__, __LINE__, context,  \
                 #cond);                                                       \
         failures++;                                                           \
      }                                                                        \
   } while (0)

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
vk_icdGetInstanceProcAddr(VkInstance instance, const char *pName);

static struct hk_device *dev;
static VkDevice device;
static PFN_vkGetDeviceProcAddr gdpa;
#define PROC(name) ((PFN_vk##name)gdpa(device, "vk" #name))

#define SIZE         512
#define COLOR_FORMAT VK_FORMAT_R8G8B8A8_UNORM
/* The draws of the first pass. Larger than HK_FS2CS_MULTIDRAW_MAX_PIXELS and
 * more than one draw so the pass stays a render instead of running as FS2CS. */
#define FIRST_DRAWS 2

/* What a draw of the second pass does with the attachment that it adds. */
enum use {
   NOTHING,
   TESTS,
   WRITES,
   /* Not a draw: vkCmdClearAttachments(). */
   CLEARS,
};

static const struct test {
   const char *name;
   /* The added attachment is a stencil one, not a depth one. */
   bool stencil;
   /* The first pass samples the depth. */
   bool samples;
   VkAttachmentLoadOp load;
   VkAttachmentStoreOp store;
   /* The added image is larger than the colour. */
   bool larger;
   /* A third pass like the second one has the last of the draws. */
   bool third;
   unsigned count;
   enum use uses[3];
   /* Whether the second pass continues the first one, and how many of its
    * draws come before the render ends. All, if none writes. */
   bool merges;
   unsigned before_split;
} tests[] = {
#define LS VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE
   {"tested", false, false, LS, false, false, 2, {TESTS, TESTS}, true, 2},
   {"tested, sampled before", false, true, LS, false, false, 2, {TESTS, TESTS},
    true, 2},
   {"tested, not stored", false, true, VK_ATTACHMENT_LOAD_OP_LOAD,
    VK_ATTACHMENT_STORE_OP_NONE, false, false, 2, {TESTS, TESTS}, true, 2},
   {"unused", false, true, LS, false, false, 2, {NOTHING, NOTHING}, true, 2},
   {"unaccessed", false, true, VK_ATTACHMENT_LOAD_OP_NONE,
    VK_ATTACHMENT_STORE_OP_NONE, false, false, 1, {NOTHING}, true, 1},
   {"no draws", false, true, LS, false, false, 0, {0}, true, 0},
   {"written at once", false, true, LS, false, false, 2, {WRITES, TESTS}, true,
    0},
   {"unused, then written", false, true, LS, false, false, 2, {NOTHING, WRITES},
    true, 1},
   {"tested, then written", false, true, LS, false, false, 3,
    {TESTS, WRITES, TESTS}, true, 1},
   {"tested, then cleared", false, true, LS, false, false, 3,
    {TESTS, CLEARS, TESTS}, true, 1},
   {"tested in two passes", false, true, LS, false, true, 2, {TESTS, TESTS},
    true, 2},
   {"written in the third pass", false, true, LS, false, true, 2,
    {TESTS, WRITES}, true, 1},
   {"stencil tested", true, false, LS, false, false, 2, {TESTS, TESTS}, true,
    2},
   {"stencil tested, then written", true, false, LS, false, false, 2,
    {TESTS, WRITES}, true, 1},
   {"stencil tested, then cleared", true, false, LS, false, false, 2,
    {TESTS, CLEARS}, true, 1},

   {"cleared at the start", false, true, VK_ATTACHMENT_LOAD_OP_CLEAR,
    VK_ATTACHMENT_STORE_OP_STORE, false, false, 2, {TESTS, TESTS}, false, 0},
   {"undefined at the start", false, true, VK_ATTACHMENT_LOAD_OP_DONT_CARE,
    VK_ATTACHMENT_STORE_OP_STORE, false, false, 2, {TESTS, TESTS}, false, 0},
   {"larger", false, true, LS, true, false, 2, {TESTS, TESTS}, false, 0},
#undef LS
};

struct target {
   VkImage image;
   VkDeviceMemory memory;
   VkImageView view;
   VkImageView depth_view;
};

static VkCommandPool pool;
static VkDescriptorSetLayout set_layout;
static VkPipelineLayout layout;
static VkDescriptorSet set;

static struct target
create_target(VkFormat format, unsigned size)
{
   struct target t;
   const VkImageAspectFlags aspects = vk_format_aspects(format);
   const bool zs = !(aspects & VK_IMAGE_ASPECT_COLOR_BIT);
   const VkImageCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = format,
      .extent = {size, size, 1},
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_SAMPLED_BIT |
               (zs ? VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT
                   : VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT),
   };
   CHECK(PROC(CreateImage)(device, &info, NULL, &t.image) == VK_SUCCESS);
   VkMemoryRequirements req;
   PROC(GetImageMemoryRequirements)(device, t.image, &req);
   const VkMemoryAllocateInfo alloc = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = req.size,
      .memoryTypeIndex = ffs(req.memoryTypeBits) - 1,
   };
   CHECK(PROC(AllocateMemory)(device, &alloc, NULL, &t.memory) == VK_SUCCESS);
   CHECK(PROC(BindImageMemory)(device, t.image, t.memory, 0) == VK_SUCCESS);
   VkImageViewCreateInfo view = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = t.image,
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = format,
      .subresourceRange = {aspects, 0, 1, 0, 1},
   };
   CHECK(PROC(CreateImageView)(device, &view, NULL, &t.view) == VK_SUCCESS);
   if (zs)
      view.subresourceRange.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
   CHECK(PROC(CreateImageView)(device, &view, NULL, &t.depth_view) ==
         VK_SUCCESS);
   return t;
}

static void
destroy_target(const struct target *t)
{
   PROC(DestroyImageView)(device, t->depth_view, NULL);
   PROC(DestroyImageView)(device, t->view, NULL);
   PROC(DestroyImage)(device, t->image, NULL);
   PROC(FreeMemory)(device, t->memory, NULL);
}

/* The depth and stencil formats are those of the pass, or undefined. */
static VkPipeline
create_pipeline(bool samples, VkFormat depth, VkFormat stencil)
{
   const VkShaderModuleCreateInfo modules[] = {
      {
         .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
         .codeSize = sizeof(hk_feedback_loop_clear_vert),
         .pCode = hk_feedback_loop_clear_vert,
      },
      {
         .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
         .codeSize = samples ? sizeof(hk_feedback_loop_clear_frag)
                             : sizeof(hk_feedback_loop_clear_draw),
         .pCode =
            samples ? hk_feedback_loop_clear_frag : hk_feedback_loop_clear_draw,
      },
   };
   VkPipelineShaderStageCreateInfo stages[2];
   for (unsigned i = 0; i < ARRAY_SIZE(stages); ++i) {
      stages[i] = (VkPipelineShaderStageCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = i ? VK_SHADER_STAGE_FRAGMENT_BIT : VK_SHADER_STAGE_VERTEX_BIT,
         .pName = "main",
      };
      CHECK(PROC(CreateShaderModule)(device, &modules[i], NULL,
                                     &stages[i].module) == VK_SUCCESS);
   }
   const VkPipelineVertexInputStateCreateInfo vi = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
   };
   const VkPipelineInputAssemblyStateCreateInfo ia = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
      .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
   };
   const VkViewport viewport = {.width = SIZE, .height = SIZE, .maxDepth = 1};
   const VkRect2D scissor = {.extent = {SIZE, SIZE}};
   const VkPipelineViewportStateCreateInfo vp = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
      .viewportCount = 1,
      .pViewports = &viewport,
      .scissorCount = 1,
      .pScissors = &scissor,
   };
   const VkPipelineRasterizationStateCreateInfo rs = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
      .cullMode = VK_CULL_MODE_NONE,
      .lineWidth = 1,
   };
   const VkPipelineMultisampleStateCreateInfo ms = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
      .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
   };
   const VkPipelineDepthStencilStateCreateInfo ds = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
   };
   const VkPipelineColorBlendAttachmentState blend = {.colorWriteMask = 0xf};
   const VkPipelineColorBlendStateCreateInfo cb = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
      .attachmentCount = 1,
      .pAttachments = &blend,
   };
   const VkDynamicState states[] = {
      VK_DYNAMIC_STATE_DEPTH_TEST_ENABLE,   VK_DYNAMIC_STATE_DEPTH_WRITE_ENABLE,
      VK_DYNAMIC_STATE_DEPTH_COMPARE_OP,    VK_DYNAMIC_STATE_STENCIL_TEST_ENABLE,
      VK_DYNAMIC_STATE_STENCIL_OP,          VK_DYNAMIC_STATE_STENCIL_WRITE_MASK,
      VK_DYNAMIC_STATE_STENCIL_COMPARE_MASK, VK_DYNAMIC_STATE_STENCIL_REFERENCE,
   };
   const VkPipelineDynamicStateCreateInfo dynamic = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
      .dynamicStateCount = ARRAY_SIZE(states),
      .pDynamicStates = states,
   };
   const VkFormat color = COLOR_FORMAT;
   const VkPipelineRenderingCreateInfo rendering = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
      .colorAttachmentCount = 1,
      .pColorAttachmentFormats = &color,
      .depthAttachmentFormat = depth,
      .stencilAttachmentFormat = stencil,
   };
   const VkGraphicsPipelineCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = &rendering,
      .stageCount = ARRAY_SIZE(stages),
      .pStages = stages,
      .pVertexInputState = &vi,
      .pInputAssemblyState = &ia,
      .pViewportState = &vp,
      .pRasterizationState = &rs,
      .pMultisampleState = &ms,
      .pDepthStencilState = &ds,
      .pColorBlendState = &cb,
      .pDynamicState = &dynamic,
      .layout = layout,
   };
   VkPipeline pipeline;
   CHECK(PROC(CreateGraphicsPipelines)(device, VK_NULL_HANDLE, 1, &info, NULL,
                                       &pipeline) == VK_SUCCESS);
   for (unsigned i = 0; i < ARRAY_SIZE(stages); ++i)
      PROC(DestroyShaderModule)(device, stages[i].module, NULL);
   return pipeline;
}

static VkCommandBuffer
begin_commands(VkCommandBufferLevel level, VkFormat depth, VkFormat stencil)
{
   const VkCommandBufferAllocateInfo alloc = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool,
      .level = level,
      .commandBufferCount = 1,
   };
   VkCommandBuffer cb;
   CHECK(PROC(AllocateCommandBuffers)(device, &alloc, &cb) == VK_SUCCESS);
   const VkFormat color = COLOR_FORMAT;
   const VkCommandBufferInheritanceRenderingInfo rendering = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_RENDERING_INFO,
      .colorAttachmentCount = 1,
      .pColorAttachmentFormats = &color,
      .depthAttachmentFormat = depth,
      .stencilAttachmentFormat = stencil,
      .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
   };
   const VkCommandBufferInheritanceInfo inheritance = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO,
      .pNext = &rendering,
   };
   const bool secondary = level == VK_COMMAND_BUFFER_LEVEL_SECONDARY;
   const VkCommandBufferBeginInfo info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = secondary ? VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT : 0,
      .pInheritanceInfo = secondary ? &inheritance : NULL,
   };
   CHECK(PROC(BeginCommandBuffer)(cb, &info) == VK_SUCCESS);
   return cb;
}

static void
draw(VkCommandBuffer cb, const struct test *t, VkPipeline pipeline, enum use use)
{
   if (use == CLEARS) {
      const VkClearAttachment clear = {
         .aspectMask = t->stencil ? VK_IMAGE_ASPECT_STENCIL_BIT
                                  : VK_IMAGE_ASPECT_DEPTH_BIT,
      };
      const VkClearRect rect = {.rect.extent = {SIZE, SIZE}, .layerCount = 1};
      PROC(CmdClearAttachments)(cb, 1, &clear, 1, &rect);
      return;
   }
   const bool depth = use != NOTHING && !t->stencil;
   const bool stencil = use != NOTHING && t->stencil;
   const VkStencilFaceFlags faces = VK_STENCIL_FACE_FRONT_AND_BACK;
   PROC(CmdBindPipeline)(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
   PROC(CmdSetDepthTestEnable)(cb, depth);
   PROC(CmdSetDepthWriteEnable)(cb, depth && use == WRITES);
   PROC(CmdSetDepthCompareOp)(cb, VK_COMPARE_OP_GREATER_OR_EQUAL);
   PROC(CmdSetStencilTestEnable)(cb, stencil);
   PROC(CmdSetStencilOp)(cb, faces, VK_STENCIL_OP_KEEP,
                         use == WRITES ? VK_STENCIL_OP_INCREMENT_AND_CLAMP
                                       : VK_STENCIL_OP_KEEP,
                         VK_STENCIL_OP_KEEP, VK_COMPARE_OP_EQUAL);
   PROC(CmdSetStencilCompareMask)(cb, faces, 0xff);
   PROC(CmdSetStencilWriteMask)(cb, faces, 0xff);
   PROC(CmdSetStencilReference)(cb, faces, 1);
   PROC(CmdDraw)(cb, 3, 1, 0, 0);
}

static void
barrier(VkCommandBuffer cb, VkPipelineStageFlags src, VkAccessFlags src_access,
        VkPipelineStageFlags dst, VkAccessFlags dst_access)
{
   const VkMemoryBarrier access = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
      .srcAccessMask = src_access,
      .dstAccessMask = dst_access,
   };
   PROC(CmdPipelineBarrier)(cb, src, dst, 0, 1, &access, 0, NULL, 0, NULL);
}

#define TEST_STAGES                                                            \
   (VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |                               \
    VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT)
#define COLOR_STAGE VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT
#define COLOR_ACCESS                                                           \
   (VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT)
#define TEST_ACCESS                                                            \
   (VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |                              \
    VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT)

static VkRenderingAttachmentInfo
attachment(VkImageView view, VkAttachmentLoadOp load, VkAttachmentStoreOp store)
{
   return (VkRenderingAttachmentInfo){
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = view,
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
      .loadOp = load,
      .storeOp = store,
   };
}

/* A pass with these draws, in a secondary command buffer or not. */
static void
record_pass(VkCommandBuffer cb, const struct test *t, bool secondary,
            const VkRenderingAttachmentInfo *color,
            const VkRenderingAttachmentInfo *zs, VkFormat depth,
            VkFormat stencil, VkPipeline pipeline, const enum use *uses,
            unsigned count)
{
   VkCommandBuffer draws = cb;
   if (secondary) {
      draws = begin_commands(VK_COMMAND_BUFFER_LEVEL_SECONDARY, depth, stencil);
      PROC(CmdBindDescriptorSets)(draws, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                  layout, 0, 1, &set, 0, NULL);
      for (unsigned i = 0; i < count; ++i)
         draw(draws, t, pipeline, uses[i]);
      CHECK(PROC(EndCommandBuffer)(draws) == VK_SUCCESS);
   }
   const VkRenderingInfo info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .flags =
         secondary ? VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT : 0,
      .renderArea.extent = {SIZE, SIZE},
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = color,
      .pDepthAttachment = depth ? zs : NULL,
      .pStencilAttachment = stencil ? zs : NULL,
   };
   PROC(CmdBeginRendering)(cb, &info);
   if (secondary) {
      PROC(CmdExecuteCommands)(cb, 1, &draws);
   } else {
      for (unsigned i = 0; i < count; ++i)
         draw(cb, t, pipeline, uses[i]);
   }
   PROC(CmdEndRendering)(cb);
}

/* The planes, loads and stores of a render. */
static bool
has_plane(const struct test *t, const struct hk_cs *cs)
{
   return (t->stencil ? cs->cr.stencil.buffer : cs->cr.depth.buffer) != 0;
}

static bool
loads(const struct test *t, const struct hk_cs *cs)
{
   agx_unpack(NULL, &cs->cr.zls_control, ZLS_CONTROL, zls);
   return t->stencil ? zls.s_load : zls.z_load;
}

static bool
stores(const struct test *t, const struct hk_cs *cs)
{
   agx_unpack(NULL, &cs->cr.zls_control, ZLS_CONTROL, zls);
   return t->stencil ? zls.s_store : zls.z_store;
}

/* Whether a half of a render waits for another one. */
static bool
half_waits_for(const struct hk_sync_dep *dep, const struct hk_cs *other)
{
   const struct hk_cs *cut = dep[HK_SYNC_VDM].cut;
   return cut && cut->sync.seq >= other->sync.seq;
}

/* Whether a render that loads what another one stored waits for it. Where
 * partial renders are not in order, the vertex half has to wait too: a partial
 * render must not load the tiles before the other one stored them. */
static bool
waits_for(const struct hk_cs *cs, const struct hk_cs *other)
{
   return half_waits_for(cs->sync.dep, other) &&
          (dev->load_hazard_frag || half_waits_for(cs->sync.dep_ta, other));
}

/* With late_barrier, the second pass is the first one that a barrier orders
 * after the earlier write of the depth, so the first pass can't sample it. */
static void
check(const struct test *t, bool secondary, bool ordered_partial_renders,
      bool late_barrier)
{
   const bool samples = t->samples && !late_barrier;

   /* As the kernel reports it. */
   dev->load_hazard_frag = ordered_partial_renders;

   const VkFormat format =
      t->stencil ? VK_FORMAT_D32_SFLOAT_S8_UINT : VK_FORMAT_D32_SFLOAT;
   const VkFormat depth = t->stencil ? VK_FORMAT_UNDEFINED : format;
   const VkFormat stencil = t->stencil ? format : VK_FORMAT_UNDEFINED;
   const struct target color = create_target(COLOR_FORMAT, SIZE);
   const struct target other = create_target(COLOR_FORMAT, SIZE);
   const struct target zs = create_target(format, t->larger ? 2 * SIZE : SIZE);
   const VkDescriptorImageInfo image = {
      .imageView = zs.depth_view,
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
   };
   const VkWriteDescriptorSet write = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = set,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      .pImageInfo = &image,
   };
   PROC(UpdateDescriptorSets)(device, 1, &write, 0, NULL);
   const VkPipeline zs_pipeline = create_pipeline(false, depth, stencil);
   const VkPipeline first_pipeline =
      create_pipeline(samples, VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED);

   VkCommandBuffer cb = begin_commands(VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                                       VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED);
   struct hk_cmd_buffer *cmd = hk_cmd_buffer_from_handle(cb);
   PROC(CmdBindDescriptorSets)(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0,
                               1, &set, 0, NULL);

   /* An earlier render that writes the depth, with another colour. */
   static const enum use written[] = {WRITES};
   VkRenderingAttachmentInfo c = attachment(
      other.view, VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE);
   VkRenderingAttachmentInfo z = attachment(
      zs.view, VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE);
   record_pass(cb, t, secondary, &c, &z, depth, stencil, zs_pipeline, written,
               1);
   const struct hk_cs *producer =
      list_last_entry(&cmd->control_streams, struct hk_cs, node);
   CHECK(producer->type == HK_CS_VDM && stores(t, producer));
   if (!late_barrier) {
      barrier(cb, TEST_STAGES | COLOR_STAGE, TEST_ACCESS | COLOR_ACCESS,
              TEST_STAGES | COLOR_STAGE |
                 (samples ? VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT : 0),
              TEST_ACCESS | COLOR_ACCESS |
                 (samples ? VK_ACCESS_SHADER_READ_BIT : 0));
   }

   static const enum use nothing[FIRST_DRAWS] = {NOTHING, NOTHING};
   c = attachment(color.view, VK_ATTACHMENT_LOAD_OP_LOAD,
                  VK_ATTACHMENT_STORE_OP_STORE);
   record_pass(cb, t, secondary, &c, NULL, VK_FORMAT_UNDEFINED,
               VK_FORMAT_UNDEFINED, first_pipeline, nothing, FIRST_DRAWS);
   struct hk_cs *first =
      list_last_entry(&cmd->control_streams, struct hk_cs, node);
   CHECK(first != producer && first->type == HK_CS_VDM &&
         first->stats.cmds == FIRST_DRAWS);
   EXPECT(!has_plane(t, first));

   if (late_barrier) {
      barrier(cb, TEST_STAGES | COLOR_STAGE, TEST_ACCESS | COLOR_ACCESS,
              TEST_STAGES | COLOR_STAGE, TEST_ACCESS | COLOR_ACCESS);
   } else {
      /* The depth may be written after it was sampled. */
      barrier(cb, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, TEST_STAGES, 0);
      barrier(cb, COLOR_STAGE, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
              COLOR_STAGE, COLOR_ACCESS);
   }

   z = attachment(zs.view, t->load, t->store);
   const unsigned in_second = t->third ? t->count - 1 : t->count;
   record_pass(cb, t, secondary, &c, &z, depth, stencil, zs_pipeline, t->uses,
               in_second);
   if (t->third) {
      barrier(cb, TEST_STAGES | COLOR_STAGE, TEST_ACCESS | COLOR_ACCESS,
              TEST_STAGES | COLOR_STAGE, TEST_ACCESS | COLOR_ACCESS);
      record_pass(cb, t, secondary, &c, &z, depth, stencil, zs_pipeline,
                  &t->uses[in_second], 1);
   }
   CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);

   /* The renders after the first pass's one. */
   const struct hk_cs *later = NULL;
   unsigned renders = 0;
   list_for_each_entry_from(struct hk_cs, cs, first, &cmd->control_streams,
                            node) {
      if (cs == first || cs->type != HK_CS_VDM)
         continue;
      later = later ? later : cs;
      renders++;
   }

   bool tested = false;
   for (unsigned i = 0; i < t->before_split; ++i)
      tested |= t->uses[i] == TESTS;
   if (!t->merges) {
      EXPECT(first->stats.cmds == FIRST_DRAWS && !has_plane(t, first));
      EXPECT(renders >= 1);
   } else {
      /* The first render has the draws up to one that writes, and never stores
       * the plane. It only has it if one of the draws tests it. */
      EXPECT(first->m5_continued_pass);
      EXPECT(first->stats.cmds == FIRST_DRAWS + t->before_split);
      EXPECT(has_plane(t, first) == tested);
      EXPECT(loads(t, first) == tested);
      EXPECT(!stores(t, first));
      EXPECT(!loads(t, first) || waits_for(first, producer));
      EXPECT(renders == (t->before_split < t->count));
      if (later) {
         /* The other one loads the plane and stores what it wrote, after the
          * first one that samples it. */
         EXPECT(has_plane(t, later));
         EXPECT(loads(t, later));
         EXPECT(stores(t, later));
         EXPECT(waits_for(later, first));
      }
   }

   PROC(ResetCommandPool)(device, pool, 0);
   PROC(DestroyPipeline)(device, first_pipeline, NULL);
   PROC(DestroyPipeline)(device, zs_pipeline, NULL);
   destroy_target(&zs);
   destroy_target(&other);
   destroy_target(&color);
}

int
main(void)
{
   setbuf(stderr, NULL);
   PFN_vkGetInstanceProcAddr gipa = vk_icdGetInstanceProcAddr;
   const VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .apiVersion = VK_API_VERSION_1_3,
   };
   const VkInstanceCreateInfo instance_info = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app,
   };
   VkInstance instance;
   CHECK(((PFN_vkCreateInstance)gipa(VK_NULL_HANDLE, "vkCreateInstance"))(
            &instance_info, NULL, &instance) == VK_SUCCESS);
#define IPROC(name) ((PFN_vk##name)gipa(instance, "vk" #name))
   uint32_t count = 1;
   VkPhysicalDevice pdev;
   CHECK(IPROC(EnumeratePhysicalDevices)(instance, &count, &pdev) >=
            VK_SUCCESS &&
         count == 1);
   const float priority = 1.0f;
   const VkDeviceQueueCreateInfo queue = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueCount = 1,
      .pQueuePriorities = &priority,
   };
   const VkPhysicalDeviceVulkan13Features f13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .dynamicRendering = VK_TRUE,
   };
   const char *const extensions[] = {VK_KHR_LOAD_STORE_OP_NONE_EXTENSION_NAME};
   const VkDeviceCreateInfo device_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &f13,
      .enabledExtensionCount = ARRAY_SIZE(extensions),
      .ppEnabledExtensionNames = extensions,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &queue,
   };
   CHECK(IPROC(CreateDevice)(pdev, &device_info, NULL, &device) == VK_SUCCESS);
   gdpa = IPROC(GetDeviceProcAddr);
   dev = hk_device_from_handle(device);
   CHECK(hk_pass_merge_subset_supported(dev->dev.chip));

   const VkCommandPoolCreateInfo pool_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
   };
   CHECK(PROC(CreateCommandPool)(device, &pool_info, NULL, &pool) ==
         VK_SUCCESS);
   const VkDescriptorSetLayoutBinding binding = {
      .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      .descriptorCount = 1,
      .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
   };
   const VkDescriptorSetLayoutCreateInfo set_layout_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 1,
      .pBindings = &binding,
   };
   CHECK(PROC(CreateDescriptorSetLayout)(device, &set_layout_info, NULL,
                                         &set_layout) == VK_SUCCESS);
   const VkPipelineLayoutCreateInfo layout_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1,
      .pSetLayouts = &set_layout,
   };
   CHECK(PROC(CreatePipelineLayout)(device, &layout_info, NULL, &layout) ==
         VK_SUCCESS);
   const VkDescriptorPoolSize pool_size = {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1};
   const VkDescriptorPoolCreateInfo set_pool_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .maxSets = 1,
      .poolSizeCount = 1,
      .pPoolSizes = &pool_size,
   };
   VkDescriptorPool set_pool;
   CHECK(PROC(CreateDescriptorPool)(device, &set_pool_info, NULL, &set_pool) ==
         VK_SUCCESS);
   const VkDescriptorSetAllocateInfo set_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = set_pool,
      .descriptorSetCount = 1,
      .pSetLayouts = &set_layout,
   };
   CHECK(PROC(AllocateDescriptorSets)(device, &set_info, &set) == VK_SUCCESS);

   const bool load_hazard_frag = dev->load_hazard_frag;
   for (unsigned secondary = 0; secondary < 2; ++secondary) {
      for (unsigned i = 0; i < ARRAY_SIZE(tests); ++i) {
         for (unsigned variant = 0; variant < 4; ++variant) {
            const bool ordered = variant & 1, late = variant & 2;
            char name[128];
            snprintf(name, sizeof(name), "%s%s%s%s", tests[i].name,
                     secondary ? " (secondary)" : "",
                     ordered ? " (ordered partial renders)" : "",
                     late ? " (late barrier)" : "");
            context = name;
            check(&tests[i], secondary, ordered, late);
         }
      }
   }
   dev->load_hazard_frag = load_hazard_frag;

   context = "teardown";
   PROC(DestroyPipelineLayout)(device, layout, NULL);
   PROC(DestroyDescriptorPool)(device, set_pool, NULL);
   PROC(DestroyDescriptorSetLayout)(device, set_layout, NULL);
   PROC(DestroyCommandPool)(device, pool, NULL);
   IPROC(DestroyDevice)(device, NULL);
   IPROC(DestroyInstance)(instance, NULL);
   printf("%u wrong\n", failures);
   return failures != 0;
}
