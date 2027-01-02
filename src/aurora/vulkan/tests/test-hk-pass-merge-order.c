/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* Barriers between two render pass instances of one command buffer, and
 * whether the second may then continue in the first one's render stream. No
 * device or GPU. */
#include "hk_cmd_buffer.h"
#include "hk_cmd_pool.h"
#include "hk_descriptor_set_layout.h"
#include "hk_device.h"
#include "hk_device_memory.h"
#include "hk_entrypoints.h"
#include "hk_image.h"
#include "hk_image_view.h"
#include "hk_physical_device.h"
#include "hk_render_pack.h"
#include "vk_cmd_queue.h"
#include "vk_pipeline_layout.h"

#include <stdio.h>
#include <stdlib.h>

static unsigned checks, failures;

#define CHECK(cond, ...)                                                       \
   do {                                                                        \
      checks++;                                                                \
      if (!(cond)) {                                                           \
         failures++;                                                           \
         fprintf(stderr, "FAIL line %u: %s: ", __LINE__, #cond);               \
         fprintf(stderr, __VA_ARGS__);                                         \
         fprintf(stderr, "\n");                                                \
      }                                                                        \
   } while (0)

#define VS     VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT
#define VI     VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT
#define IND    VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT
#define FS     VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT
#define COLOR  VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT
#define GFX    VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT
#define CS     VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT
#define RT     VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR
#define BUILD  VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR
#define COPY   VK_PIPELINE_STAGE_2_COPY_BIT
#define XFER   VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT
#define HOST   VK_PIPELINE_STAGE_2_HOST_BIT
#define ALL    VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT
#define TOP    VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT
#define BOTTOM VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT

enum barrier_type {
   MEMORY,
   BUFFER,
   IMAGE,
   BARRIER_TYPES,
};
static const char *const type_names[] = {"memory", "buffer", "image"};

struct barrier {
   VkPipelineStageFlags2 src, dst;
   /* In the same vkCmdPipelineBarrier2() as the barrier before it. */
   bool joined;
};

struct sequence {
   const char *name;
   struct barrier barriers[4];
   /* The second instance comes after the first one's shaders. */
   bool ordered;
   /* As m->non_local_src: graphics work comes after shaders of the first
    * instance, if only for attachment operations. */
   bool non_local_src;
};

static const struct sequence chains[] = {
   {"FS>CS CS>FS", {{FS, CS}, {CS, FS}}, true, true},
   {"FS>CS CS>VS", {{FS, CS}, {CS, VS}}, true, true},
   {"VS>CS CS>FS", {{VS, CS}, {CS, FS}}, true, true},
   {"GFX>CS CS>GFX", {{GFX, CS}, {CS, GFX}}, true, true},
   {"COLOR>CS CS>FS", {{COLOR, CS}, {CS, FS}}, true, false},
   {"FS>COPY COPY>VS", {{FS, COPY}, {COPY, VS}}, true, true},
   {"FS>COPY XFER>IND", {{FS, COPY}, {XFER, IND}}, true, true},
   {"FS>XFER COPY>VI", {{FS, XFER}, {COPY, VI}}, true, true},
   {"FS>CS CS>COPY COPY>FS", {{FS, CS}, {CS, COPY}, {COPY, FS}}, true, true},
   {"FS>CS CS>XFER XFER>VS", {{FS, CS}, {CS, XFER}, {XFER, VS}}, true, true},
   {"FS>CS CS>BUILD BUILD>RT RT>FS",
    {{FS, CS}, {CS, BUILD}, {BUILD, RT}, {RT, FS}}, true, true},
   {"FS>CS COPY>CS CS>FS", {{FS, CS}, {COPY, CS}, {CS, FS}}, true, true},
   {"FS>CS|COPY COPY>FS", {{FS, CS | COPY}, {COPY, FS}}, true, true},
   {"FS>HOST|CS CS>FS", {{FS, HOST | CS}, {CS, FS}}, true, true},
   /* A barrier starts a chain in one command and ends it in the next, which
    * also has another barrier. */
   {"{FS>CS COPY>COPY} {COPY>CS CS>FS}",
    {{FS, CS}, {COPY, COPY, true}, {COPY, CS}, {CS, FS, true}}, true, true},
   /* One barrier is enough. */
   {"FS>FS", {{FS, FS}}, true, true},
   {"FS>ALL", {{FS, ALL}}, true, true},
   {"ALL>ALL", {{ALL, ALL}}, true, true},
};

static const struct sequence no_chains[] = {
   {"FS>CS", {{FS, CS}}},
   {"CS>FS", {{CS, FS}}},
   {"CS>CS", {{CS, CS}}},
   {"CS>CS COPY>COPY", {{CS, CS}, {COPY, COPY}}},
   {"FS>CS COPY>FS", {{FS, CS}, {COPY, FS}}},
   {"VS>CS COPY>FS", {{VS, CS}, {COPY, FS}}},
   {"FS>COPY CS>VS", {{FS, COPY}, {CS, VS}}},
   {"FS>CS CS>CS COPY>VS", {{FS, CS}, {CS, CS}, {COPY, VS}}},
   {"CS>FS FS>CS", {{CS, FS}, {FS, CS}}},
   {"COPY>FS CS>COPY FS>CS", {{COPY, FS}, {CS, COPY}, {FS, CS}}},
   {"FS>BOTTOM TOP>FS", {{FS, BOTTOM}, {TOP, FS}}},
   /* hk_sync orders no GPU work after HOST: a stream of its own would not make
    * the second instance wait. */
   {"FS>HOST HOST>FS", {{FS, HOST}, {HOST, FS}}},
   {"FS>HOST HOST>CS CS>FS", {{FS, HOST}, {HOST, CS}, {CS, FS}}},
   /* The barriers of one command do not chain, in any order. */
   {"{FS>CS CS>FS}", {{FS, CS}, {CS, FS, true}}},
   {"{CS>FS FS>CS}", {{CS, FS}, {FS, CS, true}}},
   {"FS>CS {CS>COPY COPY>FS}", {{FS, CS}, {CS, COPY}, {COPY, FS, true}}},
};

/* Attachment operations after the first instance: one tile pass orders them,
 * but a resolve at its end must not overtake a shader. */
static const struct sequence attachment_only[] = {
   {"FS>CS CS>COLOR", {{FS, CS}, {CS, COLOR}}, false, true},
   {"FS>COPY COPY>CS CS>COLOR",
    {{FS, COPY}, {COPY, CS}, {CS, COLOR}},
    false,
    true},
   {"COLOR>CS CS>COLOR", {{COLOR, CS}, {CS, COLOR}}, false, false},
   {"FS>CS COPY>COLOR", {{FS, CS}, {COPY, COLOR}}, false, false},
   {"COLOR>COLOR", {{COLOR, COLOR}}, false, false},
};

struct fixture {
   struct hk_physical_device pdev;
   struct hk_device dev;
   struct hk_cmd_pool pool;
   struct hk_cmd_buffer cmd;
   struct hk_device_memory mem;
   struct hk_image target, other;
   struct hk_image_view view;
   VkRenderingAttachmentInfo att;
   VkRenderingInfo info;
   struct hk_cs *cs;
   uint8_t main[64 * 1024], streams[256 * 1024];
};

static void
image_init(struct fixture *f, struct hk_image *image, uint64_t addr)
{
   image->vk.base.type = VK_OBJECT_TYPE_IMAGE;
   image->vk.image_type = VK_IMAGE_TYPE_2D;
   image->vk.format = VK_FORMAT_R8G8B8A8_UNORM;
   image->vk.extent = (VkExtent3D){128, 128, 1};
   image->vk.array_layers = image->vk.mip_levels = 1;
   image->vk.samples = VK_SAMPLE_COUNT_1_BIT;
   image->vk.aspects = VK_IMAGE_ASPECT_COLOR_BIT;
   image->vk.usage =
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
   image->plane_count = 1;
   image->planes[0].mem = &f->mem;
   image->planes[0].addr = addr;
   image->planes[0].layout = (struct ail_layout){
      .width_px = 128,
      .height_px = 128,
      .depth_px = 1,
      .levels = 1,
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .tiling = AIL_TILING_TWIDDLED,
      .sample_count_sa = 1,
      .renderable = true,
   };
   ail_make_miptree(&image->planes[0].layout);
}

/* One instance has ended in f->cs. */
static struct fixture *
fixture_create(enum agx_chip chip, VkImageLayout layout, bool writes_memory)
{
   struct fixture *f = calloc(1, sizeof(*f));
   if (!f)
      abort();
   f->pdev.queue_family_count = 1;
   f->pdev.queue_families[0].queue_flags = VK_QUEUE_GRAPHICS_BIT;
   f->dev.vk.base.type = VK_OBJECT_TYPE_DEVICE;
   f->dev.vk.physical = &f->pdev.vk;
   f->dev.dev.chip = chip;
   u_rwlock_init(&f->dev.descriptor_buffers.lock);
   list_inithead(&f->dev.descriptor_buffers.list);
   f->pool.vk.base.type = VK_OBJECT_TYPE_COMMAND_POOL;
   f->pool.vk.base.device = &f->dev.vk;
   list_inithead(&f->pool.free_cs);

   struct hk_cmd_buffer *cmd = &f->cmd;
   cmd->vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   cmd->vk.base.device = &f->dev.vk;
   cmd->vk.pool = &f->pool.vk;
   cmd->vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
   list_inithead(&cmd->control_streams);
   cmd->uploader.main.map = f->main;
   cmd->uploader.main.capacity = sizeof(f->main);
   cmd->uploader.streams.map = f->streams;
   cmd->uploader.streams.capacity = sizeof(f->streams);
   cmd->render_pack_undef_alias_va = UTIL_DYNARRAY_INIT;
   cmd->render_pack_undef_alias_images = UTIL_DYNARRAY_INIT;
   hk_render_pack_reset(&cmd->render_pack);

   image_init(f, &f->target, 0x10000000);
   image_init(f, &f->other, 0x20000000);
   f->view.vk = (struct vk_image_view){
      .base.type = VK_OBJECT_TYPE_IMAGE_VIEW,
      .image = &f->target.vk,
      .view_type = VK_IMAGE_VIEW_TYPE_2D,
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .aspects = VK_IMAGE_ASPECT_COLOR_BIT,
      .level_count = 1,
      .layer_count = 1,
   };
   f->att = (VkRenderingAttachmentInfo){
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = hk_image_view_to_handle(&f->view),
      .imageLayout = layout,
      .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   f->info = (VkRenderingInfo){
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {.extent = {128, 128}},
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &f->att,
   };

   hk_sync_begin_rendering(cmd, false);
   struct hk_cs *cs = f->cs = hk_cs_create(cmd, false);
   if (!cs)
      abort();
   list_addtail(&cs->node, &cmd->control_streams);
   hk_sync_stream_created(cmd, cs, &cmd->current_cs.gfx, false);
   cs->stats.cmds = 1;
   cs->tib.nr_samples = 1;
   cs->cr.width = cs->cr.height = 128;
   cs->cr.layers = 1;
   cs->m5_shader_writes_memory = writes_memory;
   hk_sync_end_rendering(cmd, false);

   /* As hk_CmdEndRendering2KHR() leaves it. */
   struct hk_pass_merge_candidate *m = &cmd->pass_merge;
   m->valid = true;
   m->cs = cs;
   m->resume_current = m->after_current = cs->current;
   m->end = cs->end;
   m->next_seq = cmd->sync.next_seq;
   m->sync_epoch = cmd->sync.epoch;
   m->render.area = f->info.renderArea;
   m->render.layer_count = 1;
   m->render.color_att_count = 1;
   m->render.tilebuffer.nr_samples = 1;
   m->render.cr.width = m->render.cr.height = 128;
   m->render.cr.layers = 1;
   m->render.cr.whole_attachments = true;
   m->render.zls_precise = true;
   m->render.color_att[0] = (struct hk_attachment){
      .iview = &f->view,
      .vk_format = VK_FORMAT_R8G8B8A8_UNORM,
      .layout = layout,
      .load_op = VK_ATTACHMENT_LOAD_OP_LOAD,
      .store_op = VK_ATTACHMENT_STORE_OP_STORE,
   };
   return f;
}

static void
fixture_destroy(struct fixture *f)
{
   list_for_each_entry_safe(struct hk_cs, cs, &f->cmd.control_streams, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   list_for_each_entry_safe(struct hk_cs, cs, &f->pool.free_cs, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   util_dynarray_fini(&f->cmd.sync_pass_records);
   util_dynarray_fini(&f->cmd.render_pack_undef_alias_va);
   util_dynarray_fini(&f->cmd.render_pack_undef_alias_images);
   u_rwlock_destroy(&f->dev.descriptor_buffers.lock);
   free(f);
}

static VkAccessFlags2
src_access(VkPipelineStageFlags2 stages)
{
   return stages == COLOR ? VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT
                          : VK_ACCESS_2_MEMORY_WRITE_BIT;
}

static VkAccessFlags2
dst_access(VkPipelineStageFlags2 stages)
{
   return stages == COLOR ? VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                               VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT
                          : VK_ACCESS_2_MEMORY_READ_BIT;
}

/* Records a sequence, each command with barriers of one type. */
static void
record(struct fixture *f, const struct barrier *b, unsigned count,
       enum barrier_type type)
{
   for (unsigned i = 0; i < count && b[i].src;) {
      VkMemoryBarrier2 memory[4];
      VkBufferMemoryBarrier2 buffer[4];
      VkImageMemoryBarrier2 image[4];
      unsigned n = 0;
      do {
         memory[n] = (VkMemoryBarrier2){
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
            .srcStageMask = b[i].src,
            .srcAccessMask = src_access(b[i].src),
            .dstStageMask = b[i].dst,
            .dstAccessMask = dst_access(b[i].dst),
         };
         buffer[n] = (VkBufferMemoryBarrier2){
            .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
            .srcStageMask = b[i].src,
            .srcAccessMask = src_access(b[i].src),
            .dstStageMask = b[i].dst,
            .dstAccessMask = dst_access(b[i].dst),
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .size = VK_WHOLE_SIZE,
         };
         /* An image other than the attachment. */
         image[n] = (VkImageMemoryBarrier2){
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask = b[i].src,
            .srcAccessMask = src_access(b[i].src),
            .dstStageMask = b[i].dst,
            .dstAccessMask = dst_access(b[i].dst),
            .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
            .newLayout = VK_IMAGE_LAYOUT_GENERAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = hk_image_to_handle(&f->other),
         };
         n++;
      } while (++i < count && b[i].src && b[i].joined);

      const VkDependencyInfo dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = type == MEMORY ? n : 0,
         .pMemoryBarriers = memory,
         .bufferMemoryBarrierCount = type == BUFFER ? n : 0,
         .pBufferMemoryBarriers = buffer,
         .imageMemoryBarrierCount = type == IMAGE ? n : 0,
         .pImageMemoryBarriers = image,
      };
      hk_m5_pass_merge_barrier(&f->cmd, &dep);
   }
}

static bool
continues(struct fixture *f)
{
   return hk_m5_pass_merge_begin_ex(&f->cmd, &f->info, false);
}

/* Ends the instance that continues() began. */
static void
end_instance(struct fixture *f, bool writes_memory)
{
   f->cs->m5_shader_writes_memory |= writes_memory;
   const VkRenderingEndInfoKHR end = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_END_INFO_KHR,
   };
   f->cs->stats.cmds++;
   f->cs->uploaded_scissor = f->cs->uploaded_zbias = 1;
   hk_CmdEndRendering2KHR(hk_cmd_buffer_to_handle(&f->cmd), &end);
}

static void
test_sequence(enum agx_chip chip, const struct sequence *s,
              enum barrier_type type)
{
   const char *type_name = type_names[type];

   /* The first instance writes a buffer. The second may read it if it comes
    * after the first, so it needs a stream of its own. */
   struct fixture *f =
      fixture_create(chip, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, true);
   record(f, s->barriers, ARRAY_SIZE(s->barriers), type);
   CHECK(f->cmd.pass_merge.valid, "chip %u, %s %s", chip, type_name, s->name);
   CHECK(f->cmd.pass_merge.ordered == s->ordered, "chip %u, %s %s", chip,
         type_name, s->name);
   CHECK(f->cmd.pass_merge.non_local_src == s->non_local_src,
         "chip %u, %s %s", chip, type_name, s->name);
   CHECK(continues(f) == !s->ordered, "chip %u, %s %s", chip, type_name,
         s->name);
   fixture_destroy(f);

   /* It writes only its attachment, which no descriptor may name: nothing the
    * second instance reads depends on the order. */
   f = fixture_create(chip, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, false);
   record(f, s->barriers, ARRAY_SIZE(s->barriers), type);
   CHECK(continues(f), "chip %u, %s %s", chip, type_name, s->name);
   CHECK(f->cs->m5_ordered == s->ordered, "chip %u, %s %s", chip, type_name,
         s->name);
   fixture_destroy(f);
}

/* The second instance may sample the attachment that the first one rendered:
 * its vertex work, too, has to wait for the first one's fragment work. */
static void
test_attachment_read(enum agx_chip chip)
{
   static const struct barrier chain[] = {{COLOR, CS}, {CS, FS}};
   static const struct barrier no_chain[] = {{COLOR, CS}, {COPY, FS}};

   for (unsigned i = 0; i < 2; ++i) {
      struct fixture *f = fixture_create(chip, VK_IMAGE_LAYOUT_GENERAL, false);
      f->cmd.state.gfx.descriptors.buffer_active = 1;
      record(f, i ? no_chain : chain, 2, MEMORY);
      CHECK(continues(f) == (i != 0), "chip %u, %s", chip,
            i ? "no chain" : "chain");
      fixture_destroy(f);
   }
}

/* Whether a draw with a fragment shader that writes memory would end the open
 * stream first (hk_flush_gfx_state()). */
static bool
writing_draw_splits(struct fixture *f)
{
   struct hk_api_shader *fs = calloc(
      1, sizeof(*fs) + sizeof(struct hk_shader));
   if (!fs)
      abort();
   fs->vk.stage = MESA_SHADER_FRAGMENT;
   fs->variants[0].info.writes_external_memory = true;

   struct hk_api_shader **slot =
      &f->cmd.state.gfx.shaders[MESA_SHADER_FRAGMENT];
   *slot = fs;
   const bool splits =
      f->cs->m5_ordered && hk_m5_ordered_draw_hazard(&f->cmd) != NULL;
   *slot = NULL;
   free(fs);
   return splits;
}

/* Three instances A, B and C, with B continuing in A's stream. C needs a stream
 * of its own only if it comes after an instance that wrote memory. */
static void
test_across_instance(enum agx_chip chip)
{
   enum { A = 1, B = 2 };
   static const struct {
      const char *name;
      struct barrier ab, bc[2];
      /* The instances that C comes after. */
      unsigned after;
   } cases[] = {
      /* From A across B: B comes after the first barrier. */
      {"FS>CS B CS>FS", {FS, CS}, {{CS, FS}}, A},
      {"FS>COPY B XFER>VS", {FS, COPY}, {{XFER, VS}}, A},
      {"FS>CS B CS>COPY COPY>VS", {FS, CS}, {{CS, COPY}, {COPY, VS}}, A},
      /* A second chain starts at B, but ends elsewhere. */
      {"FS>CS B {FS>COPY CS>FS}",
       {FS, CS}, {{FS, COPY}, {CS, FS, true}}, A},
      {"FS>CS B FS>COPY CS>FS", {FS, CS}, {{FS, COPY}, {CS, FS}}, A},
      /* From B, and so from A too. */
      {"FS>CS B FS>FS", {FS, CS}, {{FS, FS}}, A | B},
      {"CS>CS B FS>VS", {CS, CS}, {{FS, VS}}, A | B},
      {"FS>CS B FS>COPY COPY>FS", {FS, CS}, {{FS, COPY}, {COPY, FS}}, A | B},
      {"FS>CS B FS>CS CS>FS", {FS, CS}, {{FS, CS}, {CS, FS}}, A | B},
      /* None. */
      {"FS>CS B COPY>FS", {FS, CS}, {{COPY, FS}}, 0},
      {"CS>CS B CS>FS", {CS, CS}, {{CS, FS}}, 0},
      {"FS>HOST B HOST>FS", {FS, HOST}, {{HOST, FS}}, 0},
   };

   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      for (unsigned writers = 0; writers <= (A | B); ++writers) {
         const char *name = cases[i].name;
         struct fixture *f = fixture_create(
            chip, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, writers & A);
         record(f, &cases[i].ab, 1, MEMORY);
         const bool second = continues(f);
         CHECK(second, "chip %u, %s, writers %u", chip, name, writers);
         if (second) {
            end_instance(f, writers & B);
            CHECK(f->cmd.vk.record_result == VK_SUCCESS,
                  "chip %u, %s, writers %u", chip, name, writers);
            CHECK(f->cmd.pass_merge.valid && f->cmd.pass_merge.cs == f->cs,
                  "chip %u, %s, writers %u", chip, name, writers);
            record(f, cases[i].bc, ARRAY_SIZE(cases[i].bc), MEMORY);
            CHECK(f->cmd.pass_merge.ordered == (cases[i].after != 0),
                  "chip %u, %s, writers %u", chip, name, writers);
            const bool third = continues(f);
            CHECK(third == !(cases[i].after & writers),
                  "chip %u, %s, writers %u", chip, name, writers);
            /* Merged, C still must not write what an earlier instance reads. */
            if (third)
               CHECK(writing_draw_splits(f) == (cases[i].after != 0),
                     "chip %u, %s, writers %u", chip, name, writers);
         }
         fixture_destroy(f);
      }
   }
}

/* Moving an inactive resident attachment of Pass 1 to a descriptor-readable
 * layout across a compute-targeted barrier must drop layout_proof so Pass 2
 * cannot sample stale DRAM, while unrelated images and non-overlapping mips
 * keep layout_proof and still merge. */
static void
test_barrier_layout_transition(enum agx_chip chip)
{
   /* Case 1: Pass 1 renders X + Y (both COLOR_ATTACHMENT_OPTIMAL).
    * Barrier 1 moves Y -> GENERAL (dst=CS); Barrier 2 chains ALL_COMMANDS -> FS.
    * Pass 2 renders X only: refused when descriptors may name Y, merged with
    * m5_layout_proof=false when no descriptor is bound (and later bind splits). */
   for (unsigned bound = 0; bound <= 1; ++bound) {
      struct fixture *f = fixture_create(
         chip, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, false);
      struct hk_image_view view_y = {
         .vk = {
            .base.type = VK_OBJECT_TYPE_IMAGE_VIEW,
            .image = &f->other.vk,
            .view_type = VK_IMAGE_VIEW_TYPE_2D,
            .format = VK_FORMAT_R8G8B8A8_UNORM,
            .aspects = VK_IMAGE_ASPECT_COLOR_BIT,
            .base_mip_level = 0,
            .level_count = 1,
            .base_array_layer = 0,
            .layer_count = 1,
         },
      };
      f->cmd.pass_merge.render.color_att_count = 2;
      f->cmd.pass_merge.render.color_att[1] = (struct hk_attachment){
         .iview = &view_y,
         .vk_format = VK_FORMAT_R8G8B8A8_UNORM,
         .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .load_op = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .store_op = VK_ATTACHMENT_STORE_OP_STORE,
      };

      const VkImageMemoryBarrier2 img_b = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .newLayout = VK_IMAGE_LAYOUT_GENERAL,
         .image = hk_image_to_handle(&f->other),
         .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
      };
      const VkDependencyInfo dep1 = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &img_b,
      };
      hk_m5_pass_merge_barrier(&f->cmd, &dep1);
      CHECK(f->cmd.pass_merge.valid && f->cmd.pass_merge.att_descriptor_reachable,
            "chip %u, Y->GENERAL sets att_descriptor_reachable", chip);

      const VkMemoryBarrier2 mem_b = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
         .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
      };
      const VkDependencyInfo dep2 = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &mem_b,
      };
      hk_m5_pass_merge_barrier(&f->cmd, &dep2);
      f->cmd.state.gfx.descriptors.buffer_active = bound;

      const bool merged = continues(f);
      CHECK(merged == !bound, "chip %u, Y->GENERAL bound=%u merged=%u",
            chip, bound, merged);
      if (merged) {
         CHECK(!f->cs->m5_layout_proof && f->cs->m5_att_descriptor_reachable,
               "chip %u, merged without descriptors drops layout_proof", chip);
         hk_m5_pass_merge_note_set_bind(&f->cmd);
         CHECK(f->cmd.state.m5_ordered_split,
               "chip %u, later set bind splits merged stream", chip);
      }
      fixture_destroy(f);
   }

   /* Case 2 (fast-path control): transitioning an unrelated image Z or a
    * non-overlapping mip level of Y leaves att_descriptor_reachable false and
    * preserves layout_proof so Pass 2 still merges with descriptors bound. */
   for (unsigned non_overlap_mip = 0; non_overlap_mip <= 1; ++non_overlap_mip) {
      struct fixture *f = fixture_create(
         chip, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, false);
      struct hk_image unrelated = {0};
      image_init(f, &unrelated, 0x30000000);
      struct hk_image_view view_y = {
         .vk = {
            .base.type = VK_OBJECT_TYPE_IMAGE_VIEW,
            .image = &f->other.vk,
            .view_type = VK_IMAGE_VIEW_TYPE_2D,
            .format = VK_FORMAT_R8G8B8A8_UNORM,
            .aspects = VK_IMAGE_ASPECT_COLOR_BIT,
            .base_mip_level = 0,
            .level_count = 1,
            .base_array_layer = 0,
            .layer_count = 1,
         },
      };
      f->cmd.pass_merge.render.color_att_count = 2;
      f->cmd.pass_merge.render.color_att[1] = (struct hk_attachment){
         .iview = &view_y,
         .vk_format = VK_FORMAT_R8G8B8A8_UNORM,
         .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .load_op = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .store_op = VK_ATTACHMENT_STORE_OP_STORE,
      };

      const VkImageMemoryBarrier2 img_b = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .newLayout = VK_IMAGE_LAYOUT_GENERAL,
         .image = hk_image_to_handle(non_overlap_mip ? &f->other : &unrelated),
         .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT,
                              non_overlap_mip ? 1u : 0u, 1, 0, 1},
      };
      const VkDependencyInfo dep1 = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &img_b,
      };
      hk_m5_pass_merge_barrier(&f->cmd, &dep1);
      CHECK(f->cmd.pass_merge.valid && !f->cmd.pass_merge.att_descriptor_reachable,
            "chip %u, control non_overlap_mip=%u keeps att_descriptor_reachable=false",
            chip, non_overlap_mip);

      const VkMemoryBarrier2 mem_b = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
         .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
      };
      const VkDependencyInfo dep2 = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &mem_b,
      };
      hk_m5_pass_merge_barrier(&f->cmd, &dep2);
      f->cmd.state.gfx.descriptors.buffer_active = 1;
      CHECK(continues(f) && f->cs->m5_layout_proof,
            "chip %u, control non_overlap_mip=%u keeps merge and layout_proof",
            chip, non_overlap_mip);
      fixture_destroy(f);
   }

   /* Case 3: depth attachment moved to GENERAL sets att_descriptor_reachable,
    * whereas DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL keeps depth exclusive. */
   for (unsigned expose = 0; expose <= 1; ++expose) {
      struct fixture *f = fixture_create(
         chip, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, false);
      struct hk_image_view view_d = {
         .vk = {
            .base.type = VK_OBJECT_TYPE_IMAGE_VIEW,
            .image = &f->other.vk,
            .view_type = VK_IMAGE_VIEW_TYPE_2D,
            .format = VK_FORMAT_D32_SFLOAT,
            .aspects = VK_IMAGE_ASPECT_DEPTH_BIT,
            .base_mip_level = 0,
            .level_count = 1,
            .base_array_layer = 0,
            .layer_count = 1,
         },
      };
      f->cmd.pass_merge.render.depth_att = (struct hk_attachment){
         .iview = &view_d,
         .vk_format = VK_FORMAT_D32_SFLOAT,
         .layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
         .load_op = VK_ATTACHMENT_LOAD_OP_LOAD,
         .store_op = VK_ATTACHMENT_STORE_OP_STORE,
      };
      const VkImageMemoryBarrier2 img_b = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
         .srcAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
         .newLayout = expose ? VK_IMAGE_LAYOUT_GENERAL
                             : VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL,
         .image = hk_image_to_handle(&f->other),
         .subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1},
      };
      const VkDependencyInfo dep1 = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &img_b,
      };
      hk_m5_pass_merge_barrier(&f->cmd, &dep1);
      CHECK(f->cmd.pass_merge.att_descriptor_reachable == (expose != 0),
            "chip %u, depth expose=%u", chip, expose);
      fixture_destroy(f);
   }

   /* Case 4: VK_IMAGE_TYPE_3D slice view (base_array_layer=2) must overlap a
    * 3D image barrier with baseArrayLayer=0, layerCount=1 on the same mip,
    * while a non-overlapping mip still keeps att_descriptor_reachable=false. */
   for (unsigned diff_mip = 0; diff_mip <= 1; ++diff_mip) {
      struct fixture *f = fixture_create(
         chip, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, false);
      f->other.vk.image_type = VK_IMAGE_TYPE_3D;
      struct hk_image_view view_3d = {
         .vk = {
            .base.type = VK_OBJECT_TYPE_IMAGE_VIEW,
            .image = &f->other.vk,
            .view_type = VK_IMAGE_VIEW_TYPE_2D,
            .format = VK_FORMAT_R8G8B8A8_UNORM,
            .aspects = VK_IMAGE_ASPECT_COLOR_BIT,
            .base_mip_level = 0,
            .level_count = 1,
            .base_array_layer = 2,
            .layer_count = 1,
         },
      };
      f->cmd.pass_merge.render.color_att_count = 2;
      f->cmd.pass_merge.render.color_att[1] = (struct hk_attachment){
         .iview = &view_3d,
         .vk_format = VK_FORMAT_R8G8B8A8_UNORM,
         .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .load_op = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .store_op = VK_ATTACHMENT_STORE_OP_STORE,
      };
      const VkImageMemoryBarrier2 img_b = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .newLayout = VK_IMAGE_LAYOUT_GENERAL,
         .image = hk_image_to_handle(&f->other),
         .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, diff_mip, 1, 0, 1},
      };
      const VkDependencyInfo dep1 = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &img_b,
      };
      hk_m5_pass_merge_barrier(&f->cmd, &dep1);
      CHECK(f->cmd.pass_merge.att_descriptor_reachable == !diff_mip,
            "chip %u, 3D slice view diff_mip=%u", chip, diff_mip);
      fixture_destroy(f);
   }
}

/* Layer 1: non-aliasing VkBufferMemoryBarrier2 and non-gfx-descriptor
 * visibility barriers must not spuriously mark attachments graphics-descriptor
 * visible, while buffer-aliased images and chained gfx-desc barriers must. */
static void
test_descbuf_layer1_barriers(enum agx_chip chip)
{
   const bool lp_supported = hk_pass_merge_layout_proof_supported(chip);

   /* 1A: VkBufferMemoryBarrier2 with tracked non-buffer-aliased OPTIMAL
    * attachment vs buffer-aliased attachment. */
   for (unsigned buf_aliased = 0; buf_aliased <= 1; ++buf_aliased) {
      struct fixture *f = fixture_create(chip, VK_IMAGE_LAYOUT_GENERAL, false);
      f->target.va_bind_tracked = true;
      f->target.vk.tiling = VK_IMAGE_TILING_OPTIMAL;
      f->target.has_buf_va_alias = buf_aliased;
      f->target.has_va_alias = 1; /* block Layer 4 Step A so Layer 1 decides */
      f->cmd.state.gfx.descriptors.buffer_active = BITFIELD_BIT(0);

      const VkBufferMemoryBarrier2 bb = {
         .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
         .srcStageMask = ALL,
         .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
         .dstStageMask = FS,
         .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .size = VK_WHOLE_SIZE,
      };
      const VkDependencyInfo dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .bufferMemoryBarrierCount = 1,
         .pBufferMemoryBarriers = &bb,
      };
      hk_m5_pass_merge_barrier(&f->cmd, &dep);
      const bool expect_merge = lp_supported && !buf_aliased;
      CHECK(f->cmd.pass_merge.att_available == !expect_merge,
            "chip %u, layer1 buf_aliased=%u att_available", chip, buf_aliased);
      CHECK(continues(f) == expect_merge,
            "chip %u, layer1 buf_aliased=%u merge", chip, buf_aliased);
      fixture_destroy(f);
   }

   /* 1B: Global barrier making attachments available to UNIFORM_READ only (not
    * image/storage descriptors) merges, while chaining into FS SHADER_SAMPLED_READ
    * makes them graphics-descriptor visible and refuses when Step A fails. */
   for (unsigned chain_sampled = 0; chain_sampled <= 1; ++chain_sampled) {
      struct fixture *f = fixture_create(chip, VK_IMAGE_LAYOUT_GENERAL, false);
      f->cmd.state.gfx.descriptors.buffer_active = BITFIELD_BIT(0);

      const VkMemoryBarrier2 mb1 = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = COLOR,
         .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .dstStageMask = FS,
         .dstAccessMask = VK_ACCESS_2_UNIFORM_READ_BIT,
      };
      const VkDependencyInfo dep1 = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &mb1,
      };
      hk_m5_pass_merge_barrier(&f->cmd, &dep1);
      CHECK(f->cmd.pass_merge.att_available &&
               !f->cmd.pass_merge.att_gfx_desc_visible,
            "chip %u, layer1 UNIFORM_READ keeps att_gfx_desc_visible=false",
            chip);

      if (chain_sampled) {
         const VkMemoryBarrier2 mb2 = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
            .srcStageMask = FS,
            .srcAccessMask = 0,
            .dstStageMask = FS,
            .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
         };
         const VkDependencyInfo dep2 = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .memoryBarrierCount = 1,
            .pMemoryBarriers = &mb2,
         };
         hk_m5_pass_merge_barrier(&f->cmd, &dep2);
         CHECK(f->cmd.pass_merge.att_gfx_desc_visible,
               "chip %u, layer1 chained SHADER_SAMPLED_READ sets visible",
               chip);
      }

      CHECK(continues(f) == !chain_sampled,
            "chip %u, layer1 chain_sampled=%u merge", chip, chain_sampled);
      fixture_destroy(f);
   }

   /* 1C: COLOR -> CS [SHADER_READ] chained to CS -> VS [SHADER_SAMPLED_READ]
    * marks attachments graphics-descriptor visible and refuses without Step A. */
   {
      struct fixture *f = fixture_create(chip, VK_IMAGE_LAYOUT_GENERAL, false);
      f->cmd.state.gfx.descriptors.buffer_active = BITFIELD_BIT(0);
      const VkMemoryBarrier2 mb1 = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = COLOR,
         .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .dstStageMask = CS,
         .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
      };
      const VkMemoryBarrier2 mb2 = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = CS,
         .srcAccessMask = 0,
         .dstStageMask = VS,
         .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
      };
      const VkDependencyInfo d1 = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &mb1,
      };
      const VkDependencyInfo d2 = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &mb2,
      };
      hk_m5_pass_merge_barrier(&f->cmd, &d1);
      CHECK(f->cmd.pass_merge.att_available &&
               !f->cmd.pass_merge.att_gfx_desc_visible,
            "chip %u, layer1 COLOR->CS not yet gfx desc visible", chip);
      hk_m5_pass_merge_barrier(&f->cmd, &d2);
      CHECK(f->cmd.pass_merge.att_gfx_desc_visible,
            "chip %u, layer1 CS->VS sampled read marks gfx desc visible", chip);
      CHECK(!continues(f),
            "chip %u, layer1 CS->VS sampled read refuses without Step A", chip);
      fixture_destroy(f);
   }

   /* 1D: Transitive visibility across three merged render instances (A->B->C).
    * Pass A writes GENERAL target; Barrier 1 (COLOR -> CS/SHADER_READ) makes
    * writes available without graphics descriptor visibility; Pass B merges
    * and ends (resetting pass_merge.att_available/att_avail_tracked while
    * preserving att_avail_reach); Barrier 2 chains from CS onto FS sampled
    * read (or stays on CS without gfx desc visibility). */
   for (unsigned make_gfx_vis = 0; make_gfx_vis < 2; ++make_gfx_vis) {
      struct fixture *f = fixture_create(chip, VK_IMAGE_LAYOUT_GENERAL, false);
      f->cmd.state.gfx.descriptors.buffer_active = BITFIELD_BIT(0);

      const VkMemoryBarrier2 mb1 = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = COLOR,
         .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .dstStageMask = CS,
         .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
      };
      const VkDependencyInfo d1 = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &mb1,
      };
      hk_m5_pass_merge_barrier(&f->cmd, &d1);
      CHECK(f->cmd.pass_merge.att_available &&
               !f->cmd.pass_merge.att_gfx_desc_visible,
            "chip %u, layer1 3-pass B1 makes avail without gfx desc vis", chip);
      CHECK(continues(f), "chip %u, layer1 3-pass B merges into A", chip);

      const VkMemoryBarrier2 mb2 = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = CS,
         .srcAccessMask = 0,
         .dstStageMask = make_gfx_vis ? FS : CS,
         .dstAccessMask = make_gfx_vis ? VK_ACCESS_2_SHADER_SAMPLED_READ_BIT
                                       : VK_ACCESS_2_SHADER_READ_BIT,
      };
      VkDependencyInfo d2 = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &mb2,
      };

      /* Check hk_pass_merge_expected() while Pass B is still open with
       * Barrier 2 queued between B and C. */
      struct vk_cmd_queue between = {0};
      list_inithead(&between.cmds);
      between.ctx = (linear_ctx *)(uintptr_t)1;
      struct vk_cmd_queue_entry e2 = {
         .type = VK_CMD_PIPELINE_BARRIER2,
         .u.pipeline_barrier2.dependency_info = &d2,
      };
      list_addtail(&e2.cmd_link, &between.cmds);
      CHECK(hk_pass_merge_expected(&f->cmd, &between, &f->info) ==
               !make_gfx_vis,
            "chip %u, layer1 3-pass expected make_gfx_vis=%u", chip,
            make_gfx_vis);

      end_instance(f, false);
      CHECK(f->cmd.pass_merge.valid && !f->cmd.pass_merge.att_available &&
               !f->cmd.pass_merge.att_avail_tracked &&
               !f->cmd.pass_merge.att_gfx_desc_visible,
            "chip %u, layer1 3-pass end_instance resets per-boundary flags",
            chip);

      hk_m5_pass_merge_barrier(&f->cmd, &d2);
      CHECK(f->cmd.pass_merge.att_gfx_desc_visible == (bool)make_gfx_vis,
            "chip %u, layer1 3-pass B2 make_gfx_vis=%u visibility", chip,
            make_gfx_vis);
      CHECK(continues(f) == !make_gfx_vis,
            "chip %u, layer1 3-pass C merge make_gfx_vis=%u", chip,
            make_gfx_vis);
      fixture_destroy(f);
   }
}

/* Layer 2: embedded immutable samplers and sampler-only / image-free
 * descriptor buffer bindings must not block ordered render-pass merge. */
static void
test_descbuf_layer2_bindings(enum agx_chip chip)
{
   static const struct {
      const char *name;
      uint32_t buffer_active;
      uint16_t embedded_samplers_mask;
      uint16_t buffer_no_gfx_img_mask;
      bool expect_merge;
   } cases[] = {
      {"embedded samplers only", BITFIELD_BIT(0), BITFIELD_BIT(0), 0, true},
      {"sampler/UBO-only layout", BITFIELD_BIT(1), 0, BITFIELD_BIT(1), true},
      {"embedded + image-free", BITFIELD_BIT(0) | BITFIELD_BIT(1),
       BITFIELD_BIT(0), BITFIELD_BIT(1), true},
      {"image-capable resource descbuf", BITFIELD_BIT(0), 0, 0, false},
      {"embedded + image-capable", BITFIELD_BIT(0) | BITFIELD_BIT(1),
       BITFIELD_BIT(0), 0, false},
   };

   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      struct fixture *f = fixture_create(chip, VK_IMAGE_LAYOUT_GENERAL, false);
      const VkMemoryBarrier2 mb = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = COLOR,
         .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .dstStageMask = FS,
         .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
      };
      const VkDependencyInfo dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &mb,
      };
      hk_m5_pass_merge_barrier(&f->cmd, &dep);
      f->cmd.state.gfx.descriptors.buffer_active = cases[i].buffer_active;
      f->cmd.state.gfx.descriptors.embedded_samplers_mask =
         cases[i].embedded_samplers_mask;
      f->cmd.state.gfx.descriptors.buffer_no_gfx_img_mask =
         cases[i].buffer_no_gfx_img_mask;
      CHECK(continues(f) == cases[i].expect_merge, "chip %u, layer2 %s", chip,
            cases[i].name);
      fixture_destroy(f);
   }
}

/* Layer 3: non-aliased attachments created without SAMPLED/STORAGE/INPUT_ATT
 * usage (app_not_descriptor_readable) cannot be read by any descriptor even in
 * GENERAL layout, while untracked swapchain_memory, ALIAS_BIT, alias_fd, or
 * VA aliasing must fail closed. */
static void
test_descbuf_layer3_unreadable(enum agx_chip chip)
{
   for (unsigned mode = 0; mode < 5; ++mode) {
      struct fixture *f = fixture_create(chip, VK_IMAGE_LAYOUT_GENERAL, false);
      f->target.app_not_descriptor_readable = true;
      f->target.vk.tiling = VK_IMAGE_TILING_OPTIMAL;
      if (mode == 0) {
         /* Tracked non-aliased -> Layer 3 proves unreadable. */
         f->target.va_bind_tracked = true;
      } else if (mode == 1) {
         /* Untracked swapchain_memory (may alias via
          * VK_IMAGE_SWAPCHAIN_CREATE_INFO_KHR / ANB) -> fail closed. */
         f->target.swapchain_memory = true;
      } else if (mode == 2) {
         /* ALIAS_BIT -> fail closed. */
         f->target.va_bind_tracked = true;
         f->target.vk.create_flags |= VK_IMAGE_CREATE_ALIAS_BIT;
      } else if (mode == 3) {
         /* alias_fd -> fail closed. */
         f->target.va_bind_tracked = true;
         f->target.alias_fd = true;
      } else {
         /* VA alias -> fail closed. */
         f->target.va_bind_tracked = true;
         f->target.has_va_alias = 1;
      }

      const VkMemoryBarrier2 mb = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = COLOR,
         .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .dstStageMask = FS,
         .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
      };
      const VkDependencyInfo dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &mb,
      };
      hk_m5_pass_merge_barrier(&f->cmd, &dep);
      f->cmd.state.gfx.descriptors.buffer_active = BITFIELD_BIT(0);
      const bool expect_merge = mode == 0;
      const bool merged = continues(f);
      CHECK(merged == expect_merge, "chip %u, layer3 mode=%u merge", chip,
            mode);
      if (merged && mode == 0) {
         CHECK(f->cs->m5_desc_buf_unproved_mask == 0 &&
                  !f->cs->m5_desc_buf_speculative &&
                  f->cs->m5_desc_buf_alias_gen_check,
               "chip %u, layer3 tracked arms alias-gen guard without speculative",
               chip);
         CHECK(hk_m5_ordered_draw_hazard(&f->cmd) == NULL,
               "chip %u, layer3 draw ok before alias gen bump", chip);
         f->dev.image_va_alias_gen++;
         CHECK(hk_m5_ordered_draw_hazard(&f->cmd) != NULL,
               "chip %u, layer3 draw splits after alias gen bump", chip);
      }
      fixture_destroy(f);
   }
}

/* Regression test: mixed Layer 3 (RT0 statically unreadable) + failed Step A
 * (dirty sampleable RT1 inactive in Pass 2) with no descriptor buffer bound at
 * begin must keep m5_desc_buf_speculative=false while arming
 * m5_desc_buf_alias_gen_check=true, so a mid-pass descriptor-buffer bind
 * immediately splits the merged render pass instead of slipping past both
 * late-bind and draw-time guards. */
static void
test_descbuf_mixed_layer3_and_failed_step_a(enum agx_chip chip)
{
   struct fixture *f = fixture_create(chip, VK_IMAGE_LAYOUT_GENERAL, false);
   f->target.app_not_descriptor_readable = true;
   f->target.va_bind_tracked = true;
   f->target.vk.tiling = VK_IMAGE_TILING_OPTIMAL;

   f->other.app_not_descriptor_readable = false;
   f->other.va_bind_tracked = true;
   f->other.vk.tiling = VK_IMAGE_TILING_OPTIMAL;

   struct hk_image_view view1 = {
      .vk = {
         .base.type = VK_OBJECT_TYPE_IMAGE_VIEW,
         .image = &f->other.vk,
         .view_type = VK_IMAGE_VIEW_TYPE_2D,
         .format = VK_FORMAT_R8G8B8A8_UNORM,
         .aspects = VK_IMAGE_ASPECT_COLOR_BIT,
         .level_count = 1,
         .layer_count = 1,
      },
   };
   f->cmd.pass_merge.render.color_att_count = 2;
   f->cmd.pass_merge.render.color_att[1] = (struct hk_attachment){
      .iview = &view1,
      .vk_format = VK_FORMAT_R8G8B8A8_UNORM,
      .layout = VK_IMAGE_LAYOUT_GENERAL,
      .load_op = VK_ATTACHMENT_LOAD_OP_CLEAR,
      .store_op = VK_ATTACHMENT_STORE_OP_STORE,
   };

   const VkMemoryBarrier2 mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = COLOR,
      .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
      .dstStageMask = FS,
      .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
   };
   const VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &mb,
   };
   hk_m5_pass_merge_barrier(&f->cmd, &dep);

   /* Pass 2 keeps only RT0 (RT1 inactive -> Step A fails), with no descriptor
    * buffer bound at begin. */
   CHECK(continues(f),
         "chip %u, mixed layer3 + failed Step A merges with no descbuf bound",
         chip);
   CHECK(f->cs->m5_ordered_needs_att_split &&
            !f->cs->m5_desc_buf_speculative &&
            f->cs->m5_desc_buf_unproved_mask == 0 &&
            f->cs->m5_desc_buf_alias_gen_check,
         "chip %u, mixed layer3 + failed Step A arms split + alias-gen check",
         chip);

   /* Mid-pass vkCmdBindDescriptorBuffersEXT + vkCmdSetDescriptorBufferOffsets2EXT
    * binding an image-capable set MUST split immediately. */
   struct vk_pipeline_layout pl = {0};
   struct hk_descriptor_set_layout dsl0 = {0};
   vk_object_base_init(&f->dev.vk, &pl.base, VK_OBJECT_TYPE_PIPELINE_LAYOUT);
   vk_object_base_init(&f->dev.vk, &dsl0.vk.base,
                       VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT);
   pl.set_count = 1;
   pl.set_layouts[0] = &dsl0.vk;
   dsl0.max_buffer_size = 64;

   const VkDescriptorBufferBindingInfoEXT bind_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_BUFFER_BINDING_INFO_EXT,
      .address = UINT64_C(0x33000000),
      .usage = VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT,
   };
   hk_CmdBindDescriptorBuffersEXT(hk_cmd_buffer_to_handle(&f->cmd), 1,
                                  &bind_info);
   const uint32_t buf_idx = 0;
   const VkDeviceSize offset = 0x100;
   const VkSetDescriptorBufferOffsetsInfoEXT set_off = {
      .sType = VK_STRUCTURE_TYPE_SET_DESCRIPTOR_BUFFER_OFFSETS_INFO_EXT,
      .stageFlags = VK_SHADER_STAGE_ALL_GRAPHICS,
      .layout = vk_pipeline_layout_to_handle(&pl),
      .firstSet = 0,
      .setCount = 1,
      .pBufferIndices = &buf_idx,
      .pOffsets = &offset,
   };
   hk_CmdSetDescriptorBufferOffsets2EXT(hk_cmd_buffer_to_handle(&f->cmd),
                                        &set_off);
   CHECK(f->cmd.state.m5_ordered_split,
         "chip %u, mixed layer3 + failed Step A late descbuf bind sets split",
         chip);
   CHECK(hk_m5_ordered_draw_hazard(&f->cmd) != NULL,
         "chip %u, mixed layer3 + failed Step A draw hazard splits", chip);

   fixture_destroy(f);
}

/* Layer 4 Step A + Step B (Clauses 1-3): speculative descriptor-buffer merge
 * for active non-aliased attachments, verified at draw time against Clauses
 * 1-3 (no image reads, disjoint descriptor sets, disjoint image dimensions,
 * and VA alias generation stability), while failing closed whenever a shader
 * reads an overlapping image dimension even if color/depth/stencil writes are
 * enabled (Clause 4 disabled). */
static void
test_descbuf_layer4_step_a_and_b(enum agx_chip chip)
{
   const VkMemoryBarrier2 mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = COLOR,
      .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
      .dstStageMask = VS | FS,
      .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
   };
   const VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &mb,
   };

   /* Step A Negative 1: ALIAS_BIT refuses merge. */
   {
      struct fixture *f = fixture_create(chip, VK_IMAGE_LAYOUT_GENERAL, false);
      f->target.va_bind_tracked = true;
      f->target.vk.tiling = VK_IMAGE_TILING_OPTIMAL;
      f->target.vk.create_flags |= VK_IMAGE_CREATE_ALIAS_BIT;
      hk_m5_pass_merge_barrier(&f->cmd, &dep);
      f->cmd.state.gfx.descriptors.buffer_active = BITFIELD_BIT(0);
      CHECK(!continues(f), "chip %u, layer4 Step A refuses ALIAS_BIT", chip);
      fixture_destroy(f);
   }

   /* Step A Negative 2: inactive dirty RT1 in Pass 2 subset refuses merge. */
   {
      struct fixture *f = fixture_create(chip, VK_IMAGE_LAYOUT_GENERAL, false);
      f->target.va_bind_tracked = true;
      f->target.vk.tiling = VK_IMAGE_TILING_OPTIMAL;
      f->other.va_bind_tracked = true;
      f->other.vk.tiling = VK_IMAGE_TILING_OPTIMAL;
      struct hk_image_view view1 = {
         .vk = {
            .base.type = VK_OBJECT_TYPE_IMAGE_VIEW,
            .image = &f->other.vk,
            .view_type = VK_IMAGE_VIEW_TYPE_2D,
            .format = VK_FORMAT_R8G8B8A8_UNORM,
            .aspects = VK_IMAGE_ASPECT_COLOR_BIT,
            .level_count = 1,
            .layer_count = 1,
         },
      };
      f->cmd.pass_merge.render.color_att_count = 2;
      f->cmd.pass_merge.render.color_att[1] = (struct hk_attachment){
         .iview = &view1,
         .vk_format = VK_FORMAT_R8G8B8A8_UNORM,
         .layout = VK_IMAGE_LAYOUT_GENERAL,
         .load_op = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .store_op = VK_ATTACHMENT_STORE_OP_STORE,
      };
      hk_m5_pass_merge_barrier(&f->cmd, &dep);
      f->cmd.state.gfx.descriptors.buffer_active = BITFIELD_BIT(0);
      CHECK(!continues(f), "chip %u, layer4 Step A refuses inactive dirty RT1",
            chip);
      fixture_destroy(f);
   }

   /* Step A Positive + Step B Clauses 1-4 matrix. */
   {
      struct fixture *f = fixture_create(chip, VK_IMAGE_LAYOUT_GENERAL, false);
      f->target.va_bind_tracked = true;
      f->target.vk.tiling = VK_IMAGE_TILING_OPTIMAL;
      hk_m5_pass_merge_barrier(&f->cmd, &dep);
      f->cmd.state.gfx.descriptors.buffer_active = BITFIELD_BIT(0);

      CHECK(continues(f), "chip %u, layer4 Step A merges active non-aliased RT0",
            chip);
      CHECK(f->cs->m5_desc_buf_speculative &&
               f->cs->m5_desc_buf_unproved_mask == BITFIELD_BIT(0),
            "chip %u, layer4 Step A sets speculative + unproved bit 0", chip);

      /* Mid-pass descriptor buffer bind must not blindly split while
       * m5_desc_buf_speculative is active. */
      hk_m5_pass_merge_note_descbuf_bind(&f->cmd);
      CHECK(!f->cmd.state.m5_ordered_split,
            "chip %u, layer4 mid-pass descbuf bind defers to draw hazard",
            chip);

      struct hk_api_shader *vs =
         calloc(1, sizeof(*vs) + HK_VS_VARIANTS * sizeof(struct hk_shader));
      struct hk_api_shader *fs =
         calloc(1, sizeof(*fs) + sizeof(struct hk_shader));
      if (!vs || !fs)
         abort();
      vs->vk.stage = MESA_SHADER_VERTEX;
      fs->vk.stage = MESA_SHADER_FRAGMENT;
      f->cmd.state.gfx.shaders[MESA_SHADER_VERTEX] = vs;
      f->cmd.state.gfx.shaders[MESA_SHADER_FRAGMENT] = fs;

      struct vk_dynamic_graphics_state *dyn =
         &f->cmd.vk.dynamic_graphics_state;
      dyn->ms.rasterization_samples = VK_SAMPLE_COUNT_1_BIT;
      dyn->cb.color_write_enables = BITFIELD_BIT(0);
      dyn->cb.attachments[0].write_mask = 0xf;
      dyn->cal.color_map[0] = 0;

      /* Overlapping 2D image reads MUST split even when color writes are
       * enabled (Clause 4 disabled: dynamic write enables do not guarantee an
       * actual fragment write under Vulkan Draw VUIDs). */
      vs->variants[HK_VS_VARIANT_HW].info.reads_images = true;
      vs->variants[HK_VS_VARIANT_HW].info.img_read_sets_mask = BITFIELD_BIT(0);
      vs->variants[HK_VS_VARIANT_HW].info.reads_img_dims = HK_IMG_DIM_2D;
      fs->variants[0].info.reads_images = true;
      fs->variants[0].info.img_read_sets_mask = BITFIELD_BIT(0);
      fs->variants[0].info.reads_img_dims = HK_IMG_DIM_2D;
      fs->variants[0].info.fs.epilog_key.loc_written = BITFIELD_BIT(0);
      CHECK(hk_m5_ordered_draw_hazard(&f->cmd) != NULL,
            "chip %u, layer4 overlapping 2D image read splits despite RT0 write",
            chip);

      /* Negative: VS-only 2D image read (FH6 pattern) splits even when FS
       * reads no images and writes RT0. */
      fs->variants[0].info.reads_images = false;
      CHECK(hk_m5_ordered_draw_hazard(&f->cmd) != NULL,
            "chip %u, layer4 VS-only 2D image read splits", chip);
      fs->variants[0].info.reads_images = true;

      /* Negative: unreachable stencil write (compareOp=ALWAYS, failOp=REPLACE,
       * passOp=KEEP, depthFailOp=KEEP) on a dirty stencil slot MUST split. */
      f->cmd.state.gfx.render.stencil_att = (struct hk_attachment){
         .iview = &f->view,
         .vk_format = VK_FORMAT_S8_UINT,
         .layout = VK_IMAGE_LAYOUT_GENERAL,
         .load_op = VK_ATTACHMENT_LOAD_OP_LOAD,
         .store_op = VK_ATTACHMENT_STORE_OP_STORE,
      };
      f->cmd.state.gfx.render.active_stencil = true;
      f->cs->m5_desc_buf_unproved_mask = BITFIELD_BIT(HK_RENDER_PACK_STENCIL);
      dyn->ds.stencil.test_enable = true;
      dyn->ds.stencil.front = (struct vk_stencil_test_face_state){
         .op = {
            .fail = VK_STENCIL_OP_REPLACE,
            .pass = VK_STENCIL_OP_KEEP,
            .depth_fail = VK_STENCIL_OP_KEEP,
            .compare = VK_COMPARE_OP_ALWAYS,
         },
         .write_mask = 0xff,
      };
      CHECK(hk_m5_ordered_draw_hazard(&f->cmd) != NULL,
            "chip %u, layer4 unreachable stencil write splits", chip);

      /* Negative: inactive depth/stencil subset continuation with depth/stencil
       * write enables set MUST split. */
      f->cmd.state.gfx.render.depth_att = (struct hk_attachment){
         .iview = &f->view,
         .vk_format = VK_FORMAT_D32_SFLOAT,
         .layout = VK_IMAGE_LAYOUT_GENERAL,
         .load_op = VK_ATTACHMENT_LOAD_OP_LOAD,
         .store_op = VK_ATTACHMENT_STORE_OP_STORE,
      };
      f->cmd.state.gfx.render.active_depth = false;
      f->cmd.state.gfx.render.active_stencil = false;
      dyn->ds.depth.test_enable = true;
      dyn->ds.depth.write_enable = true;
      f->cs->m5_desc_buf_unproved_mask =
         BITFIELD_BIT(HK_RENDER_PACK_DEPTH) |
         BITFIELD_BIT(HK_RENDER_PACK_STENCIL);
      CHECK(hk_m5_ordered_draw_hazard(&f->cmd) != NULL,
            "chip %u, layer4 inactive Z/S subset with write enables splits",
            chip);
      f->cs->m5_desc_buf_unproved_mask = BITFIELD_BIT(0);

      /* Clauses 1-3 Positive checks. */
      dyn->cb.attachments[0].write_mask = 0;

      /* Clause 1: neither stage reads images. */
      vs->variants[HK_VS_VARIANT_HW].info.reads_images = false;
      fs->variants[0].info.reads_images = false;
      CHECK(hk_m5_ordered_draw_hazard(&f->cmd) == NULL,
            "chip %u, layer4 Clause 1 no image reads passes", chip);

      /* Clause 2: stages only read set 1 while descbuf is bound on set 0. */
      vs->variants[HK_VS_VARIANT_HW].info.reads_images = true;
      vs->variants[HK_VS_VARIANT_HW].info.img_read_sets_mask = BITFIELD_BIT(1);
      fs->variants[0].info.reads_images = true;
      fs->variants[0].info.img_read_sets_mask = BITFIELD_BIT(1);
      CHECK(hk_m5_ordered_draw_hazard(&f->cmd) == NULL,
            "chip %u, layer4 Clause 2 disjoint sets passes", chip);

      /* Clause 3 Positive: stages only read 3D images while RT0 is 2D. */
      vs->variants[HK_VS_VARIANT_HW].info.img_read_sets_mask = BITFIELD_BIT(0);
      vs->variants[HK_VS_VARIANT_HW].info.reads_img_dims = HK_IMG_DIM_3D;
      fs->variants[0].info.img_read_sets_mask = BITFIELD_BIT(0);
      fs->variants[0].info.reads_img_dims = HK_IMG_DIM_3D;
      CHECK(hk_m5_ordered_draw_hazard(&f->cmd) == NULL,
            "chip %u, layer4 Clause 3 3D-read vs 2D-att passes", chip);

      /* Clause 3 Negative: unknown reads_img_dims (0) fails closed. */
      fs->variants[0].info.reads_img_dims = 0;
      CHECK(hk_m5_ordered_draw_hazard(&f->cmd) != NULL,
            "chip %u, layer4 Clause 3 unknown dim=0 splits", chip);

      /* Clause 3 Negative: 3D attachment image with 2D shader read splits
       * (3D image can be attached as a 2D slice view). */
      f->target.vk.image_type = VK_IMAGE_TYPE_3D;
      vs->variants[HK_VS_VARIANT_HW].info.reads_img_dims = HK_IMG_DIM_2D;
      fs->variants[0].info.reads_img_dims = HK_IMG_DIM_2D;
      CHECK(hk_m5_ordered_draw_hazard(&f->cmd) != NULL,
            "chip %u, layer4 Clause 3 2D-read vs 3D-att splits", chip);
      f->target.vk.image_type = VK_IMAGE_TYPE_2D;

      /* VA alias generation bump splits even when Clause 3 holds. */
      vs->variants[HK_VS_VARIANT_HW].info.reads_img_dims = HK_IMG_DIM_3D;
      fs->variants[0].info.reads_img_dims = HK_IMG_DIM_3D;
      CHECK(hk_m5_ordered_draw_hazard(&f->cmd) == NULL,
            "chip %u, layer4 Clause 3 ok before alias gen bump", chip);
      f->dev.image_va_alias_gen++;
      CHECK(hk_m5_ordered_draw_hazard(&f->cmd) != NULL,
            "chip %u, layer4 alias gen bump splits", chip);

      f->cmd.state.gfx.shaders[MESA_SHADER_VERTEX] = NULL;
      f->cmd.state.gfx.shaders[MESA_SHADER_FRAGMENT] = NULL;
      free(vs);
      free(fs);
      fixture_destroy(f);
   }
}

/* Sibling site: hk_note_gfx_read_image_views() must not poison
 * m5_read_img_view_bloom to UINT64_MAX for embedded samplers, sampler-only /
 * image-free descriptor buffers, or disjoint descriptor-buffer sets, while
 * still poisoning when a shader reads images from an image-capable set. */
static void
test_descbuf_sibling_bloom_unpoison(enum agx_chip chip)
{
   struct fixture *f = fixture_create(chip, VK_IMAGE_LAYOUT_GENERAL, false);
   struct hk_shader vs = {0};
   struct hk_shader fs = {0};
   fs.info.reads_images = true;
   fs.info.img_read_sets_mask = BITFIELD_BIT(0);

   /* Embedded immutable sampler on set 0 -> no poison. */
   f->cs->m5_read_img_view_bloom = 0;
   f->cmd.state.gfx.descriptors.buffer_active = BITFIELD_BIT(0);
   f->cmd.state.gfx.descriptors.embedded_samplers_mask = BITFIELD_BIT(0);
   f->cmd.state.gfx.descriptors.buffer_no_gfx_img_mask = 0;
   hk_note_gfx_read_image_views(&f->cmd, f->cs, &vs, &fs, false);
   CHECK(f->cs->m5_read_img_view_bloom != UINT64_MAX,
         "chip %u, sibling bloom embedded sampler does not poison", chip);

   /* Image-free descriptor buffer on set 0 -> no poison. */
   f->cs->m5_read_img_view_bloom = 0;
   f->cmd.state.gfx.descriptors.embedded_samplers_mask = 0;
   f->cmd.state.gfx.descriptors.buffer_no_gfx_img_mask = BITFIELD_BIT(0);
   hk_note_gfx_read_image_views(&f->cmd, f->cs, &vs, &fs, false);
   CHECK(f->cs->m5_read_img_view_bloom != UINT64_MAX,
         "chip %u, sibling bloom image-free descbuf does not poison", chip);

   /* Image-capable descriptor buffer on set 1 while FS reads set 0 -> no poison. */
   f->cs->m5_read_img_view_bloom = 0;
   f->cmd.state.gfx.descriptors.buffer_active = BITFIELD_BIT(1);
   f->cmd.state.gfx.descriptors.buffer_no_gfx_img_mask = 0;
   hk_note_gfx_read_image_views(&f->cmd, f->cs, &vs, &fs, false);
   CHECK(f->cs->m5_read_img_view_bloom != UINT64_MAX,
         "chip %u, sibling bloom disjoint descbuf set does not poison", chip);

   /* Image-capable descriptor buffer on set 0 while FS reads set 0 -> poisons. */
   f->cs->m5_read_img_view_bloom = 0;
   f->cmd.state.gfx.descriptors.buffer_active = BITFIELD_BIT(0);
   hk_note_gfx_read_image_views(&f->cmd, f->cs, &vs, &fs, false);
   CHECK(f->cs->m5_read_img_view_bloom == UINT64_MAX ||
            !hk_pass_merge_supported(chip),
         "chip %u, sibling bloom overlapping image descbuf poisons", chip);

   fixture_destroy(f);
}

int
main(void)
{
   static const enum agx_chip chips[] = {
      AGX_CHIP_G13G, AGX_CHIP_G14G, AGX_CHIP_G15G, AGX_CHIP_G16G,
      AGX_CHIP_G17P, AGX_CHIP_G17G, AGX_CHIP_G17S, AGX_CHIP_G18G,
   };

   for (unsigned c = 0; c < ARRAY_SIZE(chips); ++c) {
      for (unsigned t = 0; t < BARRIER_TYPES; ++t) {
         for (unsigned i = 0; i < ARRAY_SIZE(chains); ++i)
            test_sequence(chips[c], &chains[i], t);
         for (unsigned i = 0; i < ARRAY_SIZE(no_chains); ++i)
            test_sequence(chips[c], &no_chains[i], t);
         /* A buffer barrier orders more than attachment operations. */
         for (unsigned i = 0; t != BUFFER && i < ARRAY_SIZE(attachment_only);
              ++i)
            test_sequence(chips[c], &attachment_only[i], t);
      }
      test_attachment_read(chips[c]);
      test_across_instance(chips[c]);
      test_barrier_layout_transition(chips[c]);
      test_descbuf_layer1_barriers(chips[c]);
      test_descbuf_layer2_bindings(chips[c]);
      test_descbuf_layer3_unreadable(chips[c]);
      test_descbuf_mixed_layer3_and_failed_step_a(chips[c]);
      test_descbuf_layer4_step_a_and_b(chips[c]);
      test_descbuf_sibling_bloom_unpoison(chips[c]);
   }

   printf("hk_pass_merge_order: %u checks, %u failed\n", checks, failures);
   return failures != 0;
}
