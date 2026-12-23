/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * The order of a render pass object after an earlier render that samples what
 * it writes (run under the no-op DRM shim, one run per chip).
 *
 * The external dependency of the render pass goes from color attachment output
 * to color attachment output. Its first scope holds the fragment shader of the
 * earlier render, and the layout transition of the attachment comes after it.
 * The driver narrows the wait of such a dependency to the renders that the pass
 * conflicts with. It can tell from the layout alone that no shader reads an
 * image in an attachment-only layout, but not that none did before the
 * transition. A transition by an image barrier is recorded; that of an
 * attachment the render pass clears comes with the attachment instead.
 *
 * A render pass that only clears may have no render of its own: a later one
 * that loads the attachment starts with the clear instead, and has to wait for
 * what the first one waited for.
 */
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_fs2cs_order_shaders.h"
#include "hk_image.h"
#include "hk_render_pass_clear_order_shaders.h"

#undef NDEBUG
#include <assert.h>
#include <stdio.h>
#include <string.h>

#define CHECK(cond)                                                            \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
vk_icdGetInstanceProcAddr(VkInstance instance, const char *pName);

static struct hk_device *dev;
static VkDevice device;
static PFN_vkGetDeviceProcAddr gdpa;

static PFN_vkVoidFunction
proc(const char *name)
{
   PFN_vkVoidFunction p = gdpa(device, name);
   if (!p) {
      fprintf(stderr, "FAIL no %s\n", name);
      exit(1);
   }
   return p;
}
#define PROC(name) ((PFN_vk##name)proc("vk" #name))

#define SIZE         256
#define COLOR_FORMAT VK_FORMAT_R32_UINT

struct target {
   VkImage image;
   VkDeviceMemory memory;
   VkImageView view;
};

/* The attachment of the render pass that the earlier render may have read. A
 * resolve attachment is written by the resolve of a cleared one. */
enum kind { COLOR, DEPTH, STENCIL, RESOLVE, NUM_KINDS };

static const struct {
   const char *name;
   VkFormat format;
   VkImageAspectFlags aspect;
   VkImageLayout layout;
} kinds[NUM_KINDS] = {
   [COLOR] = {"color", COLOR_FORMAT, VK_IMAGE_ASPECT_COLOR_BIT,
              VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL},
   [DEPTH] = {"depth", VK_FORMAT_D32_SFLOAT, VK_IMAGE_ASPECT_DEPTH_BIT,
              VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL},
   [STENCIL] = {"stencil", VK_FORMAT_S8_UINT, VK_IMAGE_ASPECT_STENCIL_BIT,
                VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL},
   [RESOLVE] = {"resolve", COLOR_FORMAT, VK_IMAGE_ASPECT_COLOR_BIT,
                VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL},
};

/* How the attachment gets to its layout in the pass. */
enum transition {
   /* The render pass clears it: from VK_IMAGE_LAYOUT_GENERAL, or from
    * VK_IMAGE_LAYOUT_UNDEFINED. */
   CLEAR,
   CLEAR_UNDEFINED,
   /* The render pass loads it: the common code records an image barrier. */
   LOAD,
   /* The application records one before a render pass that clears it. */
   BARRIER,
   /* It has been in that layout from the start, and the pass clears it. */
   NO_TRANSITION,
   NUM_TRANSITIONS,
};

/* What draws to the attachment. */
enum drawn_by {
   /* The render pass above. */
   ITSELF,
   /* The render pass above only clears. Then one with another attachment as
    * well loads it. */
   LOAD_WITH_MORE,
   /* The same, but one with that attachment alone, after a render to another
    * image. */
   LOAD_AFTER_ANOTHER,
   /* The same, but one that clears it again. */
   CLEAR_AGAIN,
};

/* A render pass and framebuffers for the attachment that pass B may sample (W)
 * and for one that it does not (Y). */
static struct {
   struct target w, y, multisampled;
   VkRenderPass passes[NUM_TRANSITIONS], load;
   VkFramebuffer framebuffers[2];
   VkPipeline pipeline;
   /* With another attachment: color for depth and stencil, or else depth. */
   struct target more;
   VkRenderPass load_with_more;
   VkFramebuffer framebuffers_with_more[2];
   VkPipeline pipeline_with_more;
} objects[NUM_KINDS];

/* Sampled by the render pass itself, written by pass B, and written by a render
 * between two render passes. */
static struct target source, other, between;

/* What the driver knows of the images pass B samples: which they are, or
 * nothing, as its descriptors may still change after they are bound. */
enum reads { KNOWN, UNKNOWN, NUM_READS };

static struct {
   VkDescriptorSetLayout set_layout;
   VkDescriptorPool pool;
   VkPipelineLayout layout;
   VkPipeline pipeline;
} binds[NUM_READS];
static VkDescriptorSet source_sets[NUM_READS];
static VkDescriptorSet w_sets[NUM_KINDS];

/* A depth-only render that samples, and a render pass that loads its depth and
 * clears a color attachment. */
static VkPipeline depth_only_pipeline;
static VkRenderPass add_color_pass;

static enum kind
more_kind(enum kind kind)
{
   return kind == COLOR ? DEPTH : COLOR;
}

struct test {
   const char *name;
   enum kind kind;
   enum reads reads;
   enum transition transition;
   /* Whether the pass writes W, which pass B samples if its reads are known. */
   bool write_w;
   /* Whether it waits for pass B. */
   bool waits;
   enum drawn_by drawn_by;
};

static const struct test tests[] = {
   /* The transition comes with the pass. */
   {"color, clear W", COLOR, KNOWN, CLEAR, true, true},
   {"color, clear W from UNDEFINED", COLOR, KNOWN, CLEAR_UNDEFINED, true, true},
   {"color, unknown reads, clear Y", COLOR, UNKNOWN, CLEAR, false, true},
   {"depth, unknown reads, clear Y", DEPTH, UNKNOWN, CLEAR, false, true},
   {"depth, unknown reads, clear Y from UNDEFINED", DEPTH, UNKNOWN,
    CLEAR_UNDEFINED, false, true},
   {"stencil, clear W", STENCIL, KNOWN, CLEAR, true, true},
   {"stencil, clear W from UNDEFINED", STENCIL, KNOWN, CLEAR_UNDEFINED, true,
    true},
   {"stencil, unknown reads, clear Y", STENCIL, UNKNOWN, CLEAR, false, true},
   {"resolve, clear, resolve to W", RESOLVE, KNOWN, CLEAR, true, true},
   {"resolve, unknown reads, clear, resolve to Y", RESOLVE, UNKNOWN, CLEAR,
    false, true},

   /* An image barrier records it. */
   {"color, load W", COLOR, KNOWN, LOAD, true, true},
   {"stencil, load W", STENCIL, KNOWN, LOAD, true, true},
   {"color, barrier, clear W", COLOR, KNOWN, BARRIER, true, true},
   {"stencil, barrier, clear W", STENCIL, KNOWN, BARRIER, true, true},
   {"depth, unknown reads, barrier, clear Y", DEPTH, UNKNOWN, BARRIER, false,
    true},

   /* So do these, in a render pass that leaves its clear to a later one. */
   {"color, clear W, then load with depth", COLOR, KNOWN, CLEAR, true, true,
    LOAD_WITH_MORE},
   {"color, clear W from UNDEFINED, then load with depth", COLOR, KNOWN,
    CLEAR_UNDEFINED, true, true, LOAD_WITH_MORE},
   {"color, unknown reads, clear Y, then load with depth", COLOR, UNKNOWN,
    CLEAR, false, true, LOAD_WITH_MORE},
   {"color, clear W, another render, then load", COLOR, KNOWN, CLEAR, true,
    true, LOAD_AFTER_ANOTHER},
   {"color, unknown reads, clear Y, another render, then load", COLOR, UNKNOWN,
    CLEAR, false, true, LOAD_AFTER_ANOTHER},
   {"color, clear W, then clear again", COLOR, KNOWN, CLEAR, true, true,
    CLEAR_AGAIN},
   {"depth, unknown reads, clear Y, then load with color", DEPTH, UNKNOWN,
    CLEAR, false, true, LOAD_WITH_MORE},
   {"depth, unknown reads, clear Y, another render, then load", DEPTH, UNKNOWN,
    CLEAR, false, true, LOAD_AFTER_ANOTHER},
   {"depth, unknown reads, clear Y, then clear again", DEPTH, UNKNOWN, CLEAR,
    false, true, CLEAR_AGAIN},
   {"stencil, clear W, then load with color", STENCIL, KNOWN, CLEAR, true, true,
    LOAD_WITH_MORE},
   {"stencil, clear W, another render, then load", STENCIL, KNOWN, CLEAR, true,
    true, LOAD_AFTER_ANOTHER},
   {"color, barrier, clear W, then load with depth", COLOR, KNOWN, BARRIER,
    true, true, LOAD_WITH_MORE},

   /* Pass B does not read Y. */
   {"color, clear Y, then load with depth", COLOR, KNOWN, CLEAR, false, false,
    LOAD_WITH_MORE},
   {"color, clear Y", COLOR, KNOWN, CLEAR, false, false},
   {"color, clear Y from UNDEFINED", COLOR, KNOWN, CLEAR_UNDEFINED, false,
    false},
   {"stencil, clear Y", STENCIL, KNOWN, CLEAR, false, false},

   /* The layout tells that no earlier shader read Y. */
   {"color, unknown reads, clear Y, no transition", COLOR, UNKNOWN,
    NO_TRANSITION, false, false},
   {"depth, unknown reads, clear Y, no transition", DEPTH, UNKNOWN,
    NO_TRANSITION, false, false},
   {"stencil, unknown reads, clear Y, no transition", STENCIL, UNKNOWN,
    NO_TRANSITION, false, false},
   {"color, unknown reads, clear Y, no transition, then load with depth", COLOR,
    UNKNOWN, NO_TRANSITION, false, false, LOAD_WITH_MORE},
   {"depth, unknown reads, clear Y, no transition, then load with color", DEPTH,
    UNKNOWN, NO_TRANSITION, false, false, LOAD_WITH_MORE},
};

static bool failed;

static uint64_t
bloom(const struct target *t)
{
   VK_FROM_HANDLE(hk_image, image, t->image);
   return hk_sync_image_bloom(image->planes[0].addr);
}

static void
draw(VkCommandBuffer cb, VkPipeline pipeline, enum reads reads,
     VkDescriptorSet set)
{
   PROC(CmdBindPipeline)(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
   PROC(CmdBindDescriptorSets)(cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                               binds[reads].layout, 0, 1, &set, 0, NULL);
   /* A pass of one or two triangles may run as a dispatch instead. */
   PROC(CmdDraw)(cb, 9, 1, 0, 0);
}

static void
image_barrier(VkCommandBuffer cb, const struct target *t,
              VkImageAspectFlags aspect, VkPipelineStageFlags2 src_stage,
              VkPipelineStageFlags2 dst_stage, VkImageLayout old_layout,
              VkImageLayout new_layout)
{
   const VkImageMemoryBarrier2 barrier = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = src_stage,
      .dstStageMask = dst_stage,
      .oldLayout = old_layout,
      .newLayout = new_layout,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = t->image,
      .subresourceRange = {aspect, 0, 1, 0, 1},
   };
   PROC(CmdPipelineBarrier2)(cb, &(VkDependencyInfo){
                                    .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                                    .imageMemoryBarrierCount = 1,
                                    .pImageMemoryBarriers = &barrier,
                                 });
}

static struct hk_cs *
last_render(struct hk_cmd_buffer *cmd)
{
   struct hk_cs *last = NULL;
   list_for_each_entry(struct hk_cs, cs, &cmd->control_streams, node) {
      if (cs->type == HK_CS_VDM)
         last = cs;
   }
   return last;
}

static bool
has_render(struct hk_cmd_buffer *cmd, uint32_t seq)
{
   list_for_each_entry(struct hk_cs, cs, &cmd->control_streams, node) {
      if (cs->type == HK_CS_VDM && cs->sync.seq == seq)
         return true;
   }
   return false;
}

/* A wait for a render is one for every earlier render as well. */
static bool
waits_for(const struct hk_sync_dep *dep, const struct hk_cs *render)
{
   return dep[HK_SYNC_VDM].cut &&
          dep[HK_SYNC_VDM].cut->sync.seq >= render->sync.seq;
}

static void
begin_render(VkCommandBuffer cb, const struct target *color,
             VkImageLayout layout, const struct target *depth)
{
   const VkRenderingAttachmentInfo att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = color ? color->view : VK_NULL_HANDLE,
      .imageLayout = layout,
      .loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   const VkRenderingAttachmentInfo depth_att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = depth ? depth->view : VK_NULL_HANDLE,
      .imageLayout = kinds[DEPTH].layout,
      .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   const VkRenderingInfo rendering = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea.extent = {SIZE, SIZE},
      .layerCount = 1,
      .colorAttachmentCount = color ? 1 : 0,
      .pColorAttachments = &att,
      .pDepthAttachment = depth ? &depth_att : NULL,
   };
   PROC(CmdBeginRendering)(cb, &rendering);
}

static void
begin_render_pass(VkCommandBuffer cb, VkRenderPass pass, VkFramebuffer fb)
{
   const VkClearValue clears[2] = {0};
   const VkRenderPassBeginInfo info = {
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
      .renderPass = pass,
      .framebuffer = fb,
      .renderArea.extent = {SIZE, SIZE},
      .clearValueCount = ARRAY_SIZE(clears),
      .pClearValues = clears,
   };
   const VkSubpassBeginInfo begin = {
      .sType = VK_STRUCTURE_TYPE_SUBPASS_BEGIN_INFO,
      .contents = VK_SUBPASS_CONTENTS_INLINE,
   };
   PROC(CmdBeginRenderPass2)(cb, &info, &begin);
}

static void
end_render_pass(VkCommandBuffer cb)
{
   const VkSubpassEndInfo end = {.sType = VK_STRUCTURE_TYPE_SUBPASS_END_INFO};
   PROC(CmdEndRenderPass2)(cb, &end);
}

static VkCommandBuffer
begin_command_buffer(VkCommandPool pool)
{
   VkCommandBuffer cb;
   const VkCommandBufferAllocateInfo cai = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   CHECK(PROC(AllocateCommandBuffers)(device, &cai, &cb) == VK_SUCCESS);
   const VkCommandBufferBeginInfo bi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   };
   CHECK(PROC(BeginCommandBuffer)(cb, &bi) == VK_SUCCESS);
   return cb;
}

/* Pass B samples an image and writes another, then the render pass. */
static void
check(VkCommandPool pool, const struct test *t, bool ordered_partial_renders)
{
   const enum kind kind = t->kind;
   const VkImageAspectFlags aspect = kinds[kind].aspect;
   const struct target *target =
      t->write_w ? &objects[kind].w : &objects[kind].y;

   /* As the kernel reports it. Where partial renders are not in order, the
    * vertex half has to wait too: a partial render of the pass must not reach
    * its attachments ahead of pass B. */
   dev->load_hazard_frag = ordered_partial_renders;

   VkCommandBuffer cb = begin_command_buffer(pool);
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);

   const VkPipelineStageFlags2 all = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
   const struct target *const used[] = {&source, &other};
   for (unsigned i = 0; i < ARRAY_SIZE(used); ++i) {
      image_barrier(cb, used[i], VK_IMAGE_ASPECT_COLOR_BIT,
                    VK_PIPELINE_STAGE_2_NONE, all, VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_GENERAL);
   }
   image_barrier(cb, &between, VK_IMAGE_ASPECT_COLOR_BIT,
                 VK_PIPELINE_STAGE_2_NONE, all, VK_IMAGE_LAYOUT_UNDEFINED,
                 kinds[COLOR].layout);
   if (t->drawn_by == LOAD_WITH_MORE) {
      const enum kind more = more_kind(kind);
      image_barrier(cb, &objects[kind].more, kinds[more].aspect,
                    VK_PIPELINE_STAGE_2_NONE, all, VK_IMAGE_LAYOUT_UNDEFINED,
                    kinds[more].layout);
   }
   image_barrier(cb, target, aspect, VK_PIPELINE_STAGE_2_NONE, all,
                 VK_IMAGE_LAYOUT_UNDEFINED,
                 t->transition == NO_TRANSITION ? kinds[kind].layout
                                                : VK_IMAGE_LAYOUT_GENERAL);
   if (t->reads == KNOWN && !t->write_w) {
      image_barrier(cb, &objects[kind].w, aspect, VK_PIPELINE_STAGE_2_NONE, all,
                    VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
   }

   begin_render(cb, &other, VK_IMAGE_LAYOUT_GENERAL, NULL);
   draw(cb, binds[t->reads].pipeline, t->reads,
        t->reads == KNOWN ? w_sets[kind] : source_sets[UNKNOWN]);
   PROC(CmdEndRendering)(cb);
   struct hk_cs *b = last_render(cmd);
   CHECK(b);
   /* What pass B samples is as unknown to the driver as it should be. M1 and M2
    * do not narrow the wait, and keep no record of it. */
   const bool agx2 = agx_chip_is_agx2(dev->dev.chip);
   CHECK(agx2 || (t->reads == UNKNOWN
                     ? b->sync.read_img_bloom == UINT64_MAX
                     : b->sync.read_img_bloom != UINT64_MAX &&
                          (b->sync.read_img_bloom & bloom(&objects[kind].w))));

   if (t->transition == BARRIER) {
      const VkPipelineStageFlags2 stage =
         kind == DEPTH || kind == STENCIL
            ? VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                 VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT
            : VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
      image_barrier(cb, target, aspect, stage, stage, VK_IMAGE_LAYOUT_GENERAL,
                    kinds[kind].layout);
   }

   VkRenderPass pass = objects[kind].passes[t->transition];
   VkFramebuffer fb = objects[kind].framebuffers[!t->write_w];
   VkPipeline pipeline = objects[kind].pipeline;
   uint32_t clear_seq = 0;
   if (t->drawn_by != ITSELF) {
      begin_render_pass(cb, pass, fb);
      CHECK(cmd->current_cs.gfx && cmd->current_cs.gfx != b);
      clear_seq = cmd->current_cs.gfx->sync.seq;
      end_render_pass(cb);
      pass = objects[kind].load;
   }
   if (t->drawn_by == LOAD_WITH_MORE) {
      pass = objects[kind].load_with_more;
      fb = objects[kind].framebuffers_with_more[!t->write_w];
      pipeline = objects[kind].pipeline_with_more;
   } else if (t->drawn_by == LOAD_AFTER_ANOTHER) {
      const VkMemoryBarrier2 barrier = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
      };
      PROC(CmdPipelineBarrier2)(cb,
                                &(VkDependencyInfo){
                                   .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                                   .memoryBarrierCount = 1,
                                   .pMemoryBarriers = &barrier,
                                });
      begin_render(cb, &between, kinds[COLOR].layout, NULL);
      draw(cb, binds[KNOWN].pipeline, KNOWN, source_sets[KNOWN]);
      PROC(CmdEndRendering)(cb);
   } else if (t->drawn_by == CLEAR_AGAIN) {
      pass = objects[kind].passes[NO_TRANSITION];
   }

   begin_render_pass(cb, pass, fb);
   draw(cb, pipeline, KNOWN, source_sets[KNOWN]);
   struct hk_cs *c = cmd->current_cs.gfx;
   CHECK(c && c != b && c == last_render(cmd));
   end_render_pass(cb);

   /* The driver may also keep the render of a clear and wait for it, and so for
    * everything before it. */
   const bool kept_clear = t->drawn_by != ITSELF && c->sync.seq != clear_seq &&
                           has_render(cmd, clear_seq);
   const bool expected = t->waits || agx2 || kept_clear;
   const bool waits = waits_for(c->sync.dep, b);
   bool ok = waits == expected;

   /* The common code's image barrier names the stages of the old layout, which
    * is a dependency of another kind: it always leaves the vertex half free. */
   const bool narrowed = !agx2 && t->transition != LOAD && kind != RESOLVE;
   const bool vertex_waits = waits_for(c->sync.dep_ta, b);
   if (narrowed)
      ok &= vertex_waits == (expected && !ordered_partial_renders);

   printf("%s %-48s%s%s %s%s, expected to %s\n", ok ? "ok  " : "FAIL", t->name,
          ordered_partial_renders ? " (ordered partial renders)" : "",
          kept_clear ? " (kept the clear)" : "", waits ? "waits" : "overlaps",
          vertex_waits ? " in both halves" : "", expected ? "wait" : "overlap");
   failed |= !ok;

   CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
   PROC(FreeCommandBuffers)(device, pool, 1, &cb);
}

/* A depth-only render samples W. Then a render pass loads its depth and clears
 * W, which must not join the render: it samples W until its last tile, and a
 * tile that is done could write W before that. In a command buffer of its own,
 * as an earlier pass that wrote W would keep them apart too. */
static void
check_added_color(VkCommandPool pool, bool reads_w)
{
   const struct target *w = &objects[COLOR].w, *depth = &objects[COLOR].more;
   VkCommandBuffer cb = begin_command_buffer(pool);
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
   const VkPipelineStageFlags2 all = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
   image_barrier(cb, w, VK_IMAGE_ASPECT_COLOR_BIT, VK_PIPELINE_STAGE_2_NONE,
                 all, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
   image_barrier(cb, &source, VK_IMAGE_ASPECT_COLOR_BIT,
                 VK_PIPELINE_STAGE_2_NONE, all, VK_IMAGE_LAYOUT_UNDEFINED,
                 VK_IMAGE_LAYOUT_GENERAL);
   image_barrier(cb, depth, VK_IMAGE_ASPECT_DEPTH_BIT, VK_PIPELINE_STAGE_2_NONE,
                 all, VK_IMAGE_LAYOUT_UNDEFINED, kinds[DEPTH].layout);

   begin_render(cb, NULL, VK_IMAGE_LAYOUT_UNDEFINED, depth);
   draw(cb, depth_only_pipeline, KNOWN,
        reads_w ? w_sets[COLOR] : source_sets[KNOWN]);
   PROC(CmdEndRendering)(cb);
   struct hk_cs *b = last_render(cmd);
   CHECK(b);
   /* It would not if the driver found the read to be dead. */
   CHECK(!reads_w || agx_chip_is_agx2(dev->dev.chip) ||
         (b->sync.read_img_bloom & bloom(w)));

   begin_render_pass(cb, add_color_pass,
                     objects[COLOR].framebuffers_with_more[0]);
   draw(cb, objects[COLOR].pipeline_with_more, KNOWN, source_sets[KNOWN]);
   struct hk_cs *c = cmd->current_cs.gfx;
   CHECK(c && c == last_render(cmd));
   end_render_pass(cb);

   /* Whether it joins a render that does not sample W is up to the driver. */
   const bool joins = c == b;
   const bool waits = !joins && waits_for(c->sync.dep, b);
   const bool ok = joins ? !reads_w : waits;
   printf("%s depth-only render%s, load depth and clear W: %s\n",
          ok ? "ok  " : "FAIL", reads_w ? " samples W" : "",
          joins   ? "one render"
          : waits ? "waits"
                  : "overlaps");
   failed |= !ok;

   CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
   PROC(FreeCommandBuffers)(device, pool, 1, &cb);
}

static struct target
create_target(enum kind kind, VkSampleCountFlagBits samples)
{
   struct target t;
   const bool zs = kind == DEPTH || kind == STENCIL;
   const VkImageCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = kinds[kind].format,
      .extent = {SIZE, SIZE, 1},
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = samples,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_SAMPLED_BIT |
               (zs ? VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT
                   : VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT),
   };
   CHECK(PROC(CreateImage)(device, &info, NULL, &t.image) == VK_SUCCESS);
   VkMemoryRequirements req;
   PROC(GetImageMemoryRequirements)(device, t.image, &req);
   const VkMemoryAllocateInfo mai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = req.size,
      .memoryTypeIndex = ffs(req.memoryTypeBits) - 1,
   };
   CHECK(PROC(AllocateMemory)(device, &mai, NULL, &t.memory) == VK_SUCCESS);
   CHECK(PROC(BindImageMemory)(device, t.image, t.memory, 0) == VK_SUCCESS);
   const VkImageViewCreateInfo view = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = t.image,
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = kinds[kind].format,
      .subresourceRange = {kinds[kind].aspect, 0, 1, 0, 1},
   };
   CHECK(PROC(CreateImageView)(device, &view, NULL, &t.view) == VK_SUCCESS);
   return t;
}

static void
destroy_target(const struct target *t)
{
   PROC(DestroyImageView)(device, t->view, NULL);
   PROC(DestroyImage)(device, t->image, NULL);
   PROC(FreeMemory)(device, t->memory, NULL);
}

static VkShaderModule
shader_module(const uint32_t *code, size_t size)
{
   const VkShaderModuleCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = size,
      .pCode = code,
   };
   VkShaderModule module;
   CHECK(PROC(CreateShaderModule)(device, &info, NULL, &module) == VK_SUCCESS);
   return module;
}

/* For a render pass object, or for dynamic rendering without one. The fragment
 * shader is optional. */
static VkPipeline
create_pipeline(VkShaderModule vs, VkShaderModule fs, VkPipelineLayout layout,
                enum kind kind, bool color, VkRenderPass rp)
{
   const VkPipelineShaderStageCreateInfo stages[] = {
      {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_VERTEX_BIT,
         .module = vs,
         .pName = "main",
      },
      {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
         .module = fs,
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
      .polygonMode = VK_POLYGON_MODE_FILL,
      .cullMode = VK_CULL_MODE_NONE,
      .lineWidth = 1,
   };
   const VkPipelineMultisampleStateCreateInfo ms = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
      .rasterizationSamples =
         kind == RESOLVE ? VK_SAMPLE_COUNT_4_BIT : VK_SAMPLE_COUNT_1_BIT,
   };
   const VkStencilOpState replace = {
      .failOp = VK_STENCIL_OP_REPLACE,
      .passOp = VK_STENCIL_OP_REPLACE,
      .depthFailOp = VK_STENCIL_OP_REPLACE,
      .compareOp = VK_COMPARE_OP_ALWAYS,
      .compareMask = 0xff,
      .writeMask = 0xff,
      .reference = 1,
   };
   const VkPipelineDepthStencilStateCreateInfo ds = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
      .depthTestEnable = kind == DEPTH,
      .depthWriteEnable = kind == DEPTH,
      .depthCompareOp = VK_COMPARE_OP_ALWAYS,
      .stencilTestEnable = kind == STENCIL,
      .front = replace,
      .back = replace,
   };
   const VkPipelineColorBlendAttachmentState blend = {.colorWriteMask = 0xf};
   const VkPipelineColorBlendStateCreateInfo cb = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
      .attachmentCount = color ? 1 : 0,
      .pAttachments = &blend,
   };
   const VkFormat format = COLOR_FORMAT;
   const VkPipelineRenderingCreateInfo rendering = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
      .colorAttachmentCount = color ? 1 : 0,
      .pColorAttachmentFormats = &format,
      .depthAttachmentFormat =
         kind == DEPTH ? kinds[DEPTH].format : VK_FORMAT_UNDEFINED,
   };
   const VkGraphicsPipelineCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = rp ? NULL : &rendering,
      .stageCount = fs ? 2 : 1,
      .pStages = stages,
      .pVertexInputState = &vi,
      .pInputAssemblyState = &ia,
      .pViewportState = &vp,
      .pRasterizationState = &rs,
      .pMultisampleState = &ms,
      .pDepthStencilState = &ds,
      .pColorBlendState = &cb,
      .layout = layout,
      .renderPass = rp,
   };
   VkPipeline p;
   CHECK(PROC(CreateGraphicsPipelines)(device, VK_NULL_HANDLE, 1, &info, NULL,
                                       &p) == VK_SUCCESS);
   return p;
}

static void
create_binds(enum reads reads, VkShaderModule vs, VkShaderModule fs)
{
   const bool update_after_bind = reads == UNKNOWN;
   const VkDescriptorBindingFlags flags =
      update_after_bind ? VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT : 0;
   const VkDescriptorSetLayoutBindingFlagsCreateInfo flags_info = {
      .sType =
         VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
      .bindingCount = 1,
      .pBindingFlags = &flags,
   };
   const VkDescriptorSetLayoutBinding binding = {
      .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      .descriptorCount = 1,
      .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
   };
   const VkDescriptorSetLayoutCreateInfo set_layout_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .pNext = &flags_info,
      .flags = update_after_bind
                  ? VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT
                  : 0,
      .bindingCount = 1,
      .pBindings = &binding,
   };
   CHECK(PROC(CreateDescriptorSetLayout)(device, &set_layout_info, NULL,
                                         &binds[reads].set_layout) ==
         VK_SUCCESS);
   const VkPipelineLayoutCreateInfo layout_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1,
      .pSetLayouts = &binds[reads].set_layout,
   };
   CHECK(PROC(CreatePipelineLayout)(device, &layout_info, NULL,
                                    &binds[reads].layout) == VK_SUCCESS);
   const VkDescriptorPoolSize pool_size = {
      VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, NUM_KINDS + 1};
   const VkDescriptorPoolCreateInfo pool_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .flags = update_after_bind
                  ? VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT
                  : 0,
      .maxSets = NUM_KINDS + 1,
      .poolSizeCount = 1,
      .pPoolSizes = &pool_size,
   };
   CHECK(PROC(CreateDescriptorPool)(device, &pool_info, NULL,
                                    &binds[reads].pool) == VK_SUCCESS);
   binds[reads].pipeline =
      create_pipeline(vs, fs, binds[reads].layout, COLOR, true, VK_NULL_HANDLE);
}

static VkDescriptorSet
create_set(enum reads reads, VkSampler sampler, const struct target *t)
{
   const VkDescriptorSetAllocateInfo info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = binds[reads].pool,
      .descriptorSetCount = 1,
      .pSetLayouts = &binds[reads].set_layout,
   };
   VkDescriptorSet set;
   CHECK(PROC(AllocateDescriptorSets)(device, &info, &set) == VK_SUCCESS);
   const VkDescriptorImageInfo image_info = {
      .sampler = sampler,
      .imageView = t->view,
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
   };
   const VkWriteDescriptorSet write = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = set,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      .pImageInfo = &image_info,
   };
   PROC(UpdateDescriptorSets)(device, 1, &write, 0, NULL);
   return set;
}

/* The attachment under test comes first. For RESOLVE, the multisampled one that
 * is resolved to it is the second. With "more", another one of more_kind() is,
 * which has been in its layout from the start. */
static VkRenderPass
create_render_pass(enum kind kind, VkAttachmentLoadOp load,
                   VkImageLayout initial_layout, bool more,
                   VkAttachmentLoadOp more_load, VkPipelineStageFlags stages)
{
   const VkImageLayout layout = kinds[kind].layout;
   const bool zs = kind == DEPTH || kind == STENCIL;
   const enum kind second = more ? more_kind(kind) : COLOR;
   const VkAttachmentDescription2 atts[] = {
      {
         .sType = VK_STRUCTURE_TYPE_ATTACHMENT_DESCRIPTION_2,
         .format = kinds[kind].format,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .loadOp = load,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         .stencilLoadOp = load,
         .stencilStoreOp = VK_ATTACHMENT_STORE_OP_STORE,
         .initialLayout = initial_layout,
         .finalLayout = layout,
      },
      {
         .sType = VK_STRUCTURE_TYPE_ATTACHMENT_DESCRIPTION_2,
         .format = kinds[second].format,
         .samples = more ? VK_SAMPLE_COUNT_1_BIT : VK_SAMPLE_COUNT_4_BIT,
         .loadOp = more ? more_load : VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = more ? VK_ATTACHMENT_STORE_OP_STORE
                         : VK_ATTACHMENT_STORE_OP_DONT_CARE,
         .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
         .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
         .initialLayout =
            more ? kinds[second].layout : VK_IMAGE_LAYOUT_UNDEFINED,
         .finalLayout = kinds[second].layout,
      },
   };
   const VkAttachmentReference2 refs[] = {
      {
         .sType = VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2,
         .attachment = 0,
         .layout = layout,
         .aspectMask = kinds[kind].aspect,
      },
      {
         .sType = VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2,
         .attachment = 1,
         .layout = kinds[second].layout,
         .aspectMask = kinds[second].aspect,
      },
   };
   const VkSubpassDescription2 subpass = {
      .sType = VK_STRUCTURE_TYPE_SUBPASS_DESCRIPTION_2,
      .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
      .colorAttachmentCount = zs && !more ? 0 : 1,
      .pColorAttachments = zs || kind == RESOLVE ? &refs[1] : &refs[0],
      .pResolveAttachments = kind == RESOLVE ? &refs[0] : NULL,
      .pDepthStencilAttachment = zs     ? &refs[0]
                                 : more ? &refs[1]
                                        : NULL,
   };
   const VkSubpassDependency2 dep = {
      .sType = VK_STRUCTURE_TYPE_SUBPASS_DEPENDENCY_2,
      .srcSubpass = VK_SUBPASS_EXTERNAL,
      .dstSubpass = 0,
      .srcStageMask = stages,
      .dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                      (stages & (VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                                 VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT)),
      .srcAccessMask = stages & VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT
                          ? VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT
                          : VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
      .dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                       (stages & VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT
                           ? 0
                           : VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                                VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT),
   };
   const VkRenderPassCreateInfo2 info = {
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO_2,
      .attachmentCount = more || kind == RESOLVE ? 2 : 1,
      .pAttachments = atts,
      .subpassCount = 1,
      .pSubpasses = &subpass,
      .dependencyCount = 1,
      .pDependencies = &dep,
   };
   VkRenderPass rp;
   CHECK(PROC(CreateRenderPass2)(device, &info, NULL, &rp) == VK_SUCCESS);
   return rp;
}

static VkFramebuffer
create_framebuffer(VkRenderPass pass, const struct target *first,
                   const struct target *second)
{
   const VkImageView views[] = {first->view,
                                second ? second->view : VK_NULL_HANDLE};
   const VkFramebufferCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
      .renderPass = pass,
      .attachmentCount = second ? 2 : 1,
      .pAttachments = views,
      .width = SIZE,
      .height = SIZE,
      .layers = 1,
   };
   VkFramebuffer fb;
   CHECK(PROC(CreateFramebuffer)(device, &info, NULL, &fb) == VK_SUCCESS);
   return fb;
}

static void
create_objects(enum kind kind, VkSampler sampler, VkShaderModule vs,
               VkShaderModule fs)
{
   struct target *w = &objects[kind].w, *y = &objects[kind].y;
   *w = create_target(kind, VK_SAMPLE_COUNT_1_BIT);
   *y = create_target(kind, VK_SAMPLE_COUNT_1_BIT);
   /* The driver tells the images a render samples from others by a hash of
    * their address. Take a Y that it can tell from W. */
   while (bloom(y) == bloom(w)) {
      const struct target next = create_target(kind, VK_SAMPLE_COUNT_1_BIT);
      destroy_target(y);
      *y = next;
   }
   if (kind == RESOLVE)
      objects[kind].multisampled = create_target(kind, VK_SAMPLE_COUNT_4_BIT);
   if (kind != DEPTH)
      w_sets[kind] = create_set(KNOWN, sampler, w);

   const VkImageLayout layout = kinds[kind].layout;
   const VkImageLayout initial_layouts[NUM_TRANSITIONS] = {
      [CLEAR] = VK_IMAGE_LAYOUT_GENERAL,
      [CLEAR_UNDEFINED] = VK_IMAGE_LAYOUT_UNDEFINED,
      [LOAD] = VK_IMAGE_LAYOUT_GENERAL,
      [BARRIER] = layout,
      [NO_TRANSITION] = layout,
   };
   const VkPipelineStageFlags color_output =
      VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
   const VkAttachmentLoadOp dont_care = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
   for (enum transition i = 0; i < NUM_TRANSITIONS; ++i) {
      objects[kind].passes[i] = create_render_pass(
         kind,
         i == LOAD ? VK_ATTACHMENT_LOAD_OP_LOAD : VK_ATTACHMENT_LOAD_OP_CLEAR,
         initial_layouts[i], false, dont_care, color_output);
   }
   for (unsigned i = 0; i < 2; ++i) {
      objects[kind].framebuffers[i] = create_framebuffer(
         objects[kind].passes[0], i ? y : w,
         kind == RESOLVE ? &objects[kind].multisampled : NULL);
   }
   const bool zs = kind == DEPTH || kind == STENCIL;
   objects[kind].pipeline =
      create_pipeline(vs, zs ? VK_NULL_HANDLE : fs, binds[KNOWN].layout, kind,
                      !zs, objects[kind].passes[0]);
   if (kind == RESOLVE)
      return;

   objects[kind].load = create_render_pass(
      kind, VK_ATTACHMENT_LOAD_OP_LOAD, layout, false, dont_care, color_output);
   objects[kind].load_with_more = create_render_pass(
      kind, VK_ATTACHMENT_LOAD_OP_LOAD, layout, true, dont_care, color_output);
   objects[kind].more = create_target(more_kind(kind), VK_SAMPLE_COUNT_1_BIT);
   for (unsigned i = 0; i < 2; ++i) {
      objects[kind].framebuffers_with_more[i] = create_framebuffer(
         objects[kind].load_with_more, i ? y : w, &objects[kind].more);
   }
   objects[kind].pipeline_with_more = create_pipeline(
      vs, fs, binds[KNOWN].layout, kind, true, objects[kind].load_with_more);
}

int
main(void)
{
   /* Keep what was printed if the driver crashes. */
   setvbuf(stdout, NULL, _IOLBF, 0);

   PFN_vkGetInstanceProcAddr gipa = vk_icdGetInstanceProcAddr;
   PFN_vkCreateInstance create_instance =
      (PFN_vkCreateInstance)gipa(VK_NULL_HANDLE, "vkCreateInstance");
   const VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .apiVersion = VK_API_VERSION_1_3,
   };
   const VkInstanceCreateInfo instance_info = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app,
   };
   VkInstance instance;
   CHECK(create_instance(&instance_info, NULL, &instance) == VK_SUCCESS);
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
   VkPhysicalDeviceVulkan12Features f12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .descriptorBindingSampledImageUpdateAfterBind = VK_TRUE,
   };
   VkPhysicalDeviceVulkan13Features f13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .pNext = &f12,
      .synchronization2 = VK_TRUE,
      .dynamicRendering = VK_TRUE,
   };
   const VkDeviceCreateInfo device_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &f13,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &queue,
   };
   CHECK(IPROC(CreateDevice)(pdev, &device_info, NULL, &device) == VK_SUCCESS);
   gdpa = IPROC(GetDeviceProcAddr);
   dev = hk_device_from_handle(device);

   const VkSamplerCreateInfo sampler_info = {
      .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
   };
   VkSampler sampler;
   CHECK(PROC(CreateSampler)(device, &sampler_info, NULL, &sampler) ==
         VK_SUCCESS);
   source = create_target(COLOR, VK_SAMPLE_COUNT_1_BIT);
   other = create_target(COLOR, VK_SAMPLE_COUNT_1_BIT);
   between = create_target(COLOR, VK_SAMPLE_COUNT_1_BIT);

   VkShaderModule vs =
      shader_module(hk_fs2cs_order_vert, sizeof(hk_fs2cs_order_vert));
   VkShaderModule fs =
      shader_module(hk_fs2cs_order_frag, sizeof(hk_fs2cs_order_frag));
   for (enum reads i = 0; i < NUM_READS; ++i) {
      create_binds(i, vs, fs);
      source_sets[i] = create_set(i, sampler, &source);
   }
   for (enum kind i = 0; i < NUM_KINDS; ++i)
      create_objects(i, sampler, vs, fs);
   VkShaderModule discard_fs = shader_module(
      hk_render_pass_clear_order_frag, sizeof(hk_render_pass_clear_order_frag));
   depth_only_pipeline = create_pipeline(vs, discard_fs, binds[KNOWN].layout,
                                         DEPTH, false, VK_NULL_HANDLE);
   add_color_pass = create_render_pass(
      COLOR, VK_ATTACHMENT_LOAD_OP_CLEAR, VK_IMAGE_LAYOUT_GENERAL, true,
      VK_ATTACHMENT_LOAD_OP_LOAD,
      VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
         VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
         VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT);

   const VkCommandPoolCreateInfo pool_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
   };
   VkCommandPool pool;
   CHECK(PROC(CreateCommandPool)(device, &pool_info, NULL, &pool) ==
         VK_SUCCESS);

   printf("%s\n", agx_chip_name(dev->dev.chip));
   const bool load_hazard_frag = dev->load_hazard_frag;
   for (unsigned i = 0; i < ARRAY_SIZE(tests); ++i) {
      check(pool, &tests[i], false);
      check(pool, &tests[i], true);
   }
   dev->load_hazard_frag = load_hazard_frag;
   check_added_color(pool, false);
   check_added_color(pool, true);

   PROC(DestroyCommandPool)(device, pool, NULL);
   for (enum kind i = 0; i < NUM_KINDS; ++i) {
      PROC(DestroyPipeline)(device, objects[i].pipeline, NULL);
      PROC(DestroyPipeline)(device, objects[i].pipeline_with_more, NULL);
      for (unsigned j = 0; j < 2; ++j) {
         PROC(DestroyFramebuffer)(device, objects[i].framebuffers[j], NULL);
         PROC(DestroyFramebuffer)(device, objects[i].framebuffers_with_more[j],
                                  NULL);
      }
      PROC(DestroyRenderPass)(device, objects[i].load, NULL);
      PROC(DestroyRenderPass)(device, objects[i].load_with_more, NULL);
      destroy_target(&objects[i].more);
      for (enum transition j = 0; j < NUM_TRANSITIONS; ++j)
         PROC(DestroyRenderPass)(device, objects[i].passes[j], NULL);
      destroy_target(&objects[i].w);
      destroy_target(&objects[i].y);
      if (i == RESOLVE)
         destroy_target(&objects[i].multisampled);
   }
   for (enum reads i = 0; i < NUM_READS; ++i) {
      PROC(DestroyPipeline)(device, binds[i].pipeline, NULL);
      PROC(DestroyPipelineLayout)(device, binds[i].layout, NULL);
      PROC(DestroyDescriptorPool)(device, binds[i].pool, NULL);
      PROC(DestroyDescriptorSetLayout)(device, binds[i].set_layout, NULL);
   }
   PROC(DestroyShaderModule)(device, vs, NULL);
   PROC(DestroyShaderModule)(device, fs, NULL);
   PROC(DestroyShaderModule)(device, discard_fs, NULL);
   destroy_target(&source);
   destroy_target(&other);
   destroy_target(&between);
   PROC(DestroyPipeline)(device, depth_only_pipeline, NULL);
   PROC(DestroyRenderPass)(device, add_color_pass, NULL);
   PROC(DestroySampler)(device, sampler, NULL);
   IPROC(DestroyDevice)(device, NULL);
   IPROC(DestroyInstance)(instance, NULL);
   return failed;
}
