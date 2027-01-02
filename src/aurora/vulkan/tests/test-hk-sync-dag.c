/* SPDX-License-Identifier: MIT
 *
 * CPU-only tests using the driver's actual command recording, submit, and
 * final packet reduction code. No device, DRM, shaders or cache required.
 */
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include "util/ralloc.h"
#include "hk_cmd_buffer.h"
#include "hk_descriptor_set.h"
#include "hk_descriptor_set_layout.h"
#include "hk_device.h"
#include "hk_drm_prior_core.h"
#include "hk_image.h"
#include "hk_queue.h"
#include "hk_sync_dag.h"

#define CHECK(e)                                                               \
   do {                                                                        \
      ++checks;                                                                \
      if (!(e)) {                                                              \
         fprintf(stderr, "%s:%d (mode %u): %s\n", __func__, __LINE__,         \
                 test_mode, #e);                                               \
         exit(EXIT_FAILURE);                                                   \
      }                                                                        \
   } while (0)

static unsigned checks, test_mode;
static void *ctx;
static struct hk_device *dev;
static const uint16_t none = DRM_ASAHI_BARRIER_NONE;
static const unsigned vdm = HK_SYNC_VDM, cdm = HK_SYNC_CDM;
static const VkPipelineStageFlags2 comp =
   VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
static const VkPipelineStageFlags2 fs = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
static const VkPipelineStageFlags2 vs = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT;
static const VkAccessFlags2 read_access = VK_ACCESS_2_SHADER_READ_BIT;
static const VkAccessFlags2 write_access = VK_ACCESS_2_SHADER_WRITE_BIT;

static struct hk_queue *
queue_new(void)
{
   struct hk_queue *q = rzalloc(ctx, struct hk_queue);
   q->sync.exact_prior = true;
   q->sync.compute_ta_barriers = true;
   q->sync.load_hazard_frag = true;
   q->sync.load_hazard_frag_cdm = true;
   q->sync.precise_tile_evictions = true;
   q->drm.timeline_value = 1;
   return q;
}

static struct hk_cmd_buffer *
cmd_new(void)
{
   struct hk_cmd_buffer *cmd = rzalloc(ctx, struct hk_cmd_buffer);
   cmd->vk.base.device = &dev->vk;
   list_inithead(&cmd->control_streams);
   util_dynarray_init(&cmd->sync_pass_records, cmd);
   hk_sync_reset(cmd);
   return cmd;
}

static struct hk_cs *
node(struct hk_cmd_buffer *cmd, bool compute)
{
   struct hk_cs *cs = rzalloc(ctx, struct hk_cs);
   cs->type = compute ? HK_CS_CDM : HK_CS_VDM;
   list_addtail(&cs->node, &cmd->control_streams);
   hk_sync_stream_created(cmd, cs, &cs, compute);
   return cs;
}

static struct hk_cs *
render(struct hk_cmd_buffer *cmd, const void *image, uint64_t va, bool exact)
{
   hk_sync_begin_rendering(cmd, false);
   cmd->state.gfx.render.att_bloom = hk_sync_image_bloom(va);
   cmd->state.gfx.render.sync_atts_exact = exact;
   hk_sync_pass_footprint_va(cmd, image, 0, 0, 1, 256, 256,
                             (VkRect2D){{0, 0}, {256, 256}}, false, true, exact,
                             va, va + 0x40000);
   hk_sync_pass_footprints_done(cmd);
   struct hk_cs *cs = node(cmd, false);
   cs->sync.has_fs = true;
   hk_sync_end_rendering(cmd, false);
   return cs;
}

static void
barrier(struct hk_cmd_buffer *cmd, VkPipelineStageFlags2 src,
        VkAccessFlags2 src_access, VkPipelineStageFlags2 dst,
        VkAccessFlags2 dst_access)
{
   const VkMemoryBarrier2 b = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = src,
      .srcAccessMask = src_access,
      .dstStageMask = dst,
      .dstAccessMask = dst_access,
   };
   const VkDependencyInfo info = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &b,
   };
   hk_sync_pipeline_barrier_info(cmd, &info, true);
}

static void
submit(struct hk_queue *q, struct hk_cmd_buffer *cmd)
{
   CHECK(hk_sync_resolve_submit(q, &cmd, 1, false, false, 0, NULL));
}

static void
test_domains(void)
{
   struct hk_cmd_buffer *cmd = cmd_new();
   node(cmd, false);
   node(cmd, true);
   struct hk_cs *r = node(cmd, false);
   struct hk_cs *c = node(cmd, true);
   submit(queue_new(), cmd);
   for (unsigned i = 0; i < HK_SYNC_NUM_SQ; ++i) {
      CHECK(r->sync.resolved.barrier[i] == none);
      CHECK(r->sync.resolved.barrier_ta[i] == none);
      CHECK(c->sync.resolved.barrier[i] == none);
      CHECK(c->sync.resolved.barrier_ta[i] == none);
      CHECK(!r->sync.resolved.prior[i] && !c->sync.resolved.prior[i]);
   }
   cmd = cmd_new();
   node(cmd, true);
   barrier(cmd, comp, write_access, fs, read_access);
   r = node(cmd, false);
   submit(queue_new(), cmd);
   CHECK(r->sync.resolved.barrier[cdm] == 1);
   CHECK(r->sync.resolved.barrier_ta[cdm] == none);
   CHECK(r->sync.resolved.ta_split);

   cmd = cmd_new();
   node(cmd, false);
   barrier(cmd, vs, write_access, comp, read_access);
   c = node(cmd, true);
   submit(queue_new(), cmd);
   CHECK(c->sync.resolved.barrier[vdm] == none);
   CHECK(c->sync.resolved.barrier_ta[vdm] == 1);
   CHECK(c->sync.resolved.ta_split);

   cmd = cmd_new();
   node(cmd, true);
   barrier(cmd, comp, write_access, VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
           VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);
   r = node(cmd, false);
   hk_sync_vertex_indirect(cmd, r);
   submit(queue_new(), cmd);
   CHECK(r->sync.resolved.barrier_ta[cdm] == 1);

   /* RAW, WAW, WAR, and WAR with no accesses named by the barrier. */
   const VkAccessFlags2 pairs[][2] = {
      {write_access, read_access},
      {write_access, write_access},
      {read_access, write_access},
      {0, 0},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(pairs); ++i) {
      cmd = cmd_new();
      node(cmd, true);
      barrier(cmd, comp, pairs[i][0], comp, pairs[i][1]);
      c = node(cmd, true);
      submit(queue_new(), cmd);
      CHECK(c->sync.resolved.barrier[cdm] == 1);

      cmd = cmd_new();
      r = node(cmd, false);
      r->sync.has_fs = true;
      if (pairs[i][0] == write_access)
         hk_sync_note_memory_write(cmd, r);
      barrier(cmd, fs, pairs[i][0], comp, pairs[i][1]);
      c = node(cmd, true);
      submit(queue_new(), cmd);
      CHECK(c->sync.resolved.barrier[vdm] == 1);
   }
}

/* A transfer can execute on either engine. In a mixed source mask it
 * requires whole completion of transfer renders, but only tiling of
 * graphics draws. A third, compute source retains its own prefix. */
static void
test_mixed_transfer(void)
{
   const VkPipelineStageFlags2 xfer = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
   const VkAccessFlags2 writes = write_access | VK_ACCESS_2_TRANSFER_WRITE_BIT;
   for (unsigned cross = 0; cross < 3; ++cross) {
      for (unsigned blit = 0; blit < 2; ++blit) {
         struct hk_queue *q = queue_new();
         struct hk_cmd_buffer *src = cmd_new();
         if (blit) {
            hk_sync_xfer_begin(src);
            node(src, false);
            hk_sync_xfer_end(src);
         }
         node(src, false);
         node(src, true);
         struct hk_cmd_buffer *dst = cross ? cmd_new() : src;
         barrier(cross == 2 ? src : dst, vs | comp | xfer, writes, comp,
                 read_access);
         struct hk_cs *c = node(dst, true);
         c->sync.reads_images = true;
         if (cross) {
            submit(q, src);
            ++q->drm.timeline_value;
         }
         submit(q, dst);
         const struct hk_sync_resolved *r = &c->sync.resolved;
         CHECK(r->ta_split);
         CHECK(r->barrier[vdm] == (!cross && blit ? 1 : none));
         CHECK(r->barrier_ta[vdm] == (cross ? none : 1 + blit));
         CHECK(r->barrier[cdm] == (cross ? none : 1));
         CHECK(r->prior[vdm] == (cross && blit ? 1 : 0));
         CHECK(r->prior_ta[vdm] == (cross ? 1 + blit : 0));
         CHECK(r->prior[cdm] == (cross ? 1 : 0));
      }
   }

   /* An attachment stage in the same first scope still names full renders. */
   struct hk_cmd_buffer *cmd = cmd_new();
   node(cmd, false);
   barrier(cmd, vs | xfer | fs, writes, comp, read_access);
   struct hk_cs *c = node(cmd, true);
   submit(queue_new(), cmd);
   CHECK(c->sync.resolved.barrier[vdm] == 1 && !c->sync.resolved.ta_split);

   /* An indirect dependency through the transfer stage must not disappear
    * when the transfer itself has no producer. */
   cmd = cmd_new();
   node(cmd, false);
   barrier(cmd, fs, write_access, xfer, VK_ACCESS_2_TRANSFER_READ_BIT);
   barrier(cmd, vs | xfer, writes, comp, read_access);
   c = node(cmd, true);
   submit(queue_new(), cmd);
   CHECK(c->sync.resolved.barrier[vdm] == 1 && !c->sync.resolved.ta_split);
}

static void
test_compute_to_copy(void)
{
   struct hk_cmd_buffer *cmd = cmd_new();
   struct hk_cs *dispatch[32];
   for (unsigned i = 0; i < ARRAY_SIZE(dispatch); ++i) {
      dispatch[i] = node(cmd, true);
      barrier(cmd, comp, write_access, VK_PIPELINE_STAGE_2_COPY_BIT,
              VK_ACCESS_2_TRANSFER_READ_BIT);
   }
   hk_sync_xfer_begin(cmd);
   struct hk_cs *copy = node(cmd, true);
   hk_sync_xfer_end(cmd);
   submit(queue_new(), cmd);
   for (unsigned i = 0; i < ARRAY_SIZE(dispatch); ++i)
      CHECK(dispatch[i]->sync.resolved.barrier[cdm] == none);
   CHECK(copy->sync.resolved.barrier[cdm] == ARRAY_SIZE(dispatch));
}

static void
test_attachments(void)
{
   int a, b;
   const VkPipelineStageFlags2 output =
      VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
   const VkAccessFlags2 store = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
   for (unsigned mode = 0; mode < 3; ++mode) {
      struct hk_cmd_buffer *cmd = cmd_new();
      render(cmd, &a, 0x100000, true);
      barrier(cmd, output, store, output, store);
      /* disjoint, distinct VkImages backed by overlapping spans, unknown */
      struct hk_cs *dst =
         render(cmd, &b, mode == 1 ? 0x120000 : 0x200000, mode != 2);
      submit(queue_new(), cmd);
      CHECK(dst->sync.resolved.barrier[vdm] == (mode ? 1 : none));
   }
   struct hk_cmd_buffer *cmd = cmd_new();
   render(cmd, &a, 0x100000, true);
   barrier(cmd, output, store, fs, read_access);
   struct hk_cs *dst = render(cmd, &b, 0x200000, true);
   dst->sync.read_img_bloom = hk_sync_image_bloom(0x100000);
   submit(queue_new(), cmd);
   CHECK(dst->sync.resolved.barrier[vdm] == 1);
   CHECK(dst->sync.resolved.barrier_ta[vdm] == none);

   /* An unbounded descriptor set cannot prove disjointness. */
   cmd = cmd_new();
   render(cmd, &a, 0x100000, true);
   barrier(cmd, output, store, vs, read_access);
   dst = node(cmd, false);
   hk_sync_vertex_images(cmd, dst);
   submit(queue_new(), cmd);
   CHECK(dst->sync.resolved.barrier_ta[vdm] == 1);
}

static void
test_frontier(void)
{
   struct hk_cmd_buffer *a = cmd_new(), *b = cmd_new(), *c = cmd_new();
   struct hk_queue *q = queue_new();
   node(a, false);
   barrier(a, fs, write_access, comp, read_access);
   barrier(b, comp, read_access, VK_PIPELINE_STAGE_2_COPY_BIT,
           VK_ACCESS_2_TRANSFER_WRITE_BIT);
   hk_sync_xfer_begin(c);
   struct hk_cs *xfer = node(c, true);
   hk_sync_xfer_end(c);
   submit(q, a);
   q->drm.timeline_value++;
   submit(q, b);
   q->drm.timeline_value++;
   submit(q, c);
   CHECK(xfer->sync.resolved.prior[vdm] == 1);
   CHECK(xfer->sync.resolved.barrier[vdm] == none);
   q->drm.timeline_value++;
   CHECK(hk_sync_resolve_submit(q, &c, 1, false, false, 3, NULL));
   CHECK(xfer->sync.resolved.prior[vdm] == 0);

   /* Two occurrences, independent slot arrays, and a leading sparse flush. */
   a = cmd_new();
   a->usage_flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;
   struct hk_cs *cs = node(a, true);
   barrier(a, comp, write_access, comp, read_access);
   hk_sync_assign_submit_slots(a);
   struct hk_cmd_buffer *twice[] = {a, a};
   struct hk_sync_resolved out[2] = {0};
   q = queue_new();
   CHECK(hk_sync_resolve_submit(q, twice, 2, true, false, 0, out));
   CHECK(out[0].index == 2 && out[1].index == 3);
   CHECK(out[0].barrier[cdm] == 1 && out[1].barrier[cdm] == 2);
   CHECK(cs->sync.resolved.index == 0);

   q = queue_new();
   q->sync.submitted[cdm] = UINT64_MAX;
   CHECK(!hk_sync_resolve_submit(q, twice, 2, false, false, 0, out));
   CHECK(q->sync.submitted[cdm] == UINT64_MAX);

   /* A query stamp prevents demoting a render to TA-only. */
   a = cmd_new();
   int img;
   struct hk_cs *r = render(a, &img, 0x100000, true);
   r->sync.has_fs = false;
   r->timestamp.end.handle = 3;
   barrier(a, fs, read_access, comp, write_access);
   cs = node(a, true);
   submit(queue_new(), a);
   CHECK(cs->sync.resolved.barrier[vdm] == 1);
}

/* Distinguish a proven image-free stream from a missing or bindless
 * launch. Unknown work retains the full dependency. */
static void
test_dispatch_evidence(void)
{
   int img;
   for (unsigned mode = 0; mode < 7; ++mode) {
      struct hk_cmd_buffer *cmd = cmd_new();
      struct hk_cs *r = render(cmd, &img, 0x200000, true);
      r->sync.has_fs = false;
      barrier(cmd, VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT,
              VK_ACCESS_2_MEMORY_WRITE_BIT, comp, read_access);
      struct hk_cs *cs = node(cmd, true);
      cs->stats.cmds = 4;
      cs->sync.cdm_img_access_cmds = mode == 1 ? 3 : 4;
      cs->sync.cdm_img_access_bloom = mode == 2 ? UINT64_MAX : 0;
      cs->sync.reads_images = mode == 3;
      cs->as_build = mode == 4;
      cs->gen1_native_rq = mode == 5;
      cs->m5_native_rq = mode == 6;
      submit(queue_new(), cmd);
      CHECK(cs->sync.resolved.barrier_ta[vdm] == 1);
      CHECK(cs->sync.resolved.barrier[vdm] == (mode ? 1 : none));
   }
}

/* Same positions and six-pass topology as the shadow section of submit
 * 4496. This is a controlled input: no prior graphics execution dependency,
 * disjoint attachments and no image access by the culling shaders. Captured
 * waits can be replayed separately without guessing missing API barriers. */
static void
test_disjoint_cascades(void)
{
   static const unsigned shadows[] = {9, 12, 15, 18, 22, 25};
   static const unsigned culls[] = {10, 13, 16, 20, 23};
   struct hk_cs *nodes[26] = {0};
   /* Preserve the capture's CB boundaries, including R19 and C20 in
    * the same command buffer. The API scopes below are controlled inputs. */
   static const uint8_t owner[] = {
      1, 2, 2, 2, 2, 2, 2,  2,  3,  3,  4,  5,  5,
      6, 7, 7, 8, 9, 9, 10, 10, 11, 11, 12, 13, 13,
   };
   struct hk_cmd_buffer *cb[14];
   for (unsigned i = 0; i < ARRAY_SIZE(cb); ++i)
      cb[i] = cmd_new();
   struct hk_queue *q = queue_new();
   for (unsigned i = 0; i < ARRAY_SIZE(nodes); ++i) {
      struct hk_cmd_buffer *cmd = cb[owner[i]];
      const bool shadow = i == 9 || i == 12 || i == 15 || i == 18 || i == 19 ||
                          i == 22 || i == 25;
      if (shadow) {
         barrier(cmd, comp, write_access, VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
                 VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);
         nodes[i] = render(cmd, &nodes[i], 0x100000ull * (i + 1), true);
         hk_sync_vertex_indirect(cmd, nodes[i]);
      } else if (i == 2 || i == 4 || i == 6) {
         nodes[i] = node(cmd, false);
      } else {
         if (i == 10) {
            /* Stress the union reported for this cull. The capture does
             * not identify the five individual memory barriers. */
            barrier(cmd, 0x1800, 0x1840, 0x1188a, 0x1904d);
         } else {
            barrier(cmd, comp | VK_PIPELINE_STAGE_2_TRANSFER_BIT, write_access,
                    comp, read_access);
         }
         nodes[i] = node(cmd, true);
         nodes[i]->sync.cdm_img_access_cmds = nodes[i]->stats.cmds = 4;
      }
   }
   CHECK(hk_sync_resolve_submit(q, cb, ARRAY_SIZE(cb), false, false, 0, NULL));
   for (unsigned k = 0; k < ARRAY_SIZE(culls); ++k) {
      const struct hk_sync_resolved *r = &nodes[culls[k]]->sync.resolved;
      CHECK(r->barrier[vdm] == none && !r->prior[vdm]);
      CHECK(r->barrier_ta[vdm] == none && !r->prior_ta[vdm]);
      CHECK(r->barrier[cdm] != none);
   }
   for (unsigned k = 0; k < ARRAY_SIZE(shadows); ++k) {
      const struct hk_sync_resolved *r = &nodes[shadows[k]]->sync.resolved;
      CHECK(r->barrier_ta[vdm] == none && !r->prior_ta[vdm]);
      CHECK(r->barrier_ta[cdm] != none);
   }
}

static void
test_tile_frontier(void)
{
   int a, b;
   for (unsigned direct = 0; direct < 2; ++direct) {
      struct hk_queue *q = queue_new();
      q->sync.direct_single_footprints = direct;
      struct hk_cmd_buffer *first = cmd_new();
      render(first, &a, 0x100000, true);
      for (unsigned i = 0; i < 19; ++i)
         render(first, &b, 0x200000, true);
      submit(q, first);
      CHECK(q->sync.submitted[vdm] == 20);

      struct hk_cmd_buffer *last = cmd_new();
      struct hk_cs *load = render(last, &a, 0x100000, true);
      ++q->drm.timeline_value;
      submit(q, last);
      CHECK(load->sync.resolved.prior[vdm] == 1);
      CHECK(load->sync.resolved.prior_ta[vdm] == 0);
      CHECK(load->sync.resolved.ta_split);
      ++q->drm.timeline_value;
      submit(q, last);
      CHECK(load->sync.resolved.prior[vdm] == 21);
   }
}

/* Reproduce the dependency pattern in the headless render/cull probe. The
 * setup dispatch writes indirect args. Each depth transition names compute
 * and transfer as its source. Nothing in the timed region orders the next
 * cull after the preceding depth pass. */
static void
test_depth_probe(void)
{
   const VkPipelineStageFlags2 src = comp | VK_PIPELINE_STAGE_2_TRANSFER_BIT;
   const VkAccessFlags2 src_access =
      VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
   struct hk_cmd_buffer *cmd = cmd_new();
   node(cmd, true);
   barrier(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0,
           VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0);
   barrier(cmd, src, src_access, VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | vs,
           VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT |
              VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
   struct hk_image *depth = rzalloc_array(ctx, struct hk_image, 6);
   struct hk_cs *r[6], *c[6];
   for (unsigned i = 0; i < 6; ++i) {
      depth[i].vk.base.type = VK_OBJECT_TYPE_IMAGE;
      depth[i].vk.image_type = VK_IMAGE_TYPE_2D;
      depth[i].vk.format = VK_FORMAT_D32_SFLOAT;
      depth[i].vk.mip_levels = depth[i].vk.array_layers = 1;
      depth[i].plane_count = 1;
      depth[i].planes[0].addr = (i + 1) * 0x100000ull;
      const VkImageMemoryBarrier2 transition = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = src,
         .srcAccessMask = src_access,
         .dstStageMask = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                         VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
         .dstAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
         .newLayout = VK_IMAGE_LAYOUT_GENERAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = hk_image_to_handle(&depth[i]),
         .subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1},
      };
      const VkDependencyInfo info = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &transition,
      };
      hk_sync_pipeline_barrier_info(cmd, &info, true);
      r[i] = render(cmd, &depth[i].vk, depth[i].planes[0].addr, true);
      hk_sync_vertex_indirect(cmd, r[i]);
      c[i] = node(cmd, true);
   }
   hk_sync_dag_summarize(cmd, &cmd->submit_summary);
   cmd->submit_flags |= HK_CMD_SUBMIT_FLAGS_VALID;
   submit(queue_new(), cmd);
   for (unsigned i = 0; i < 6; ++i) {
      CHECK(c[i]->sync.resolved.barrier[vdm] == none);
      CHECK(c[i]->sync.resolved.barrier_ta[vdm] == none);
      CHECK(r[i]->sync.resolved.barrier_ta[vdm] == none);
      CHECK(r[i]->sync.resolved.barrier_ta[cdm] == 1);
   }
}

/* Exhaustive predecessor-set oracle. Each earlier node gets separate bits
 * for its tiling and completion. The oracle expands every prefix into all
 * its members. It shares no implementation with the certificate algorithm. */
#define MAX_NODES 256
struct ancestors {
   uint64_t bits[MAX_NODES / 32];
   uint64_t history[3]; /* VDM, CDM and TA-only historical roots */
};
struct graph {
   struct hk_sync_queue queue;
   struct ancestors full[MAX_NODES], tiling[MAX_NODES];
   unsigned engine[MAX_NODES], count[2], size;
   uint64_t base[2];
   unsigned dual, reduced;
};

static void
include(struct ancestors *dst, const struct ancestors *src)
{
   for (unsigned i = 0; i < ARRAY_SIZE(src->bits); ++i)
      dst->bits[i] |= src->bits[i];
   for (unsigned i = 0; i < ARRAY_SIZE(dst->history); ++i)
      dst->history[i] = MAX2(dst->history[i], src->history[i]);
}

static void
visit(const struct graph *g, const struct hk_sync_resolved *r, unsigned sq,
      struct ancestors *full, struct ancestors *ta)
{
   unsigned count[2] = {0};
   uint64_t whole[2], vertex[2];
   for (unsigned i = 0; i < 2; ++i) {
      whole[i] = hk_drm_render_prefix(g->base[i], r->barrier[i], r->prior[i]);
      vertex[i] = r->ta_split ? hk_drm_render_prefix(
                                   g->base[i], r->barrier_ta[i], r->prior_ta[i])
                              : whole[i];
      CHECK(MAX2(whole[i], vertex[i]) <= g->base[i] + g->count[i]);
      full->history[i] = MIN2(whole[i], g->base[i]);
      if (sq == vdm)
         ta->history[i] = MIN2(vertex[i], g->base[i]);
   }

   full->history[2] = full->history[vdm];
   if (sq == cdm)
      full->history[2] =
         MAX2(full->history[2], MIN2(vertex[vdm], g->base[vdm]));
   else
      ta->history[2] = ta->history[vdm];

   for (unsigned j = 0; j < g->size; ++j) {
      const unsigned i = g->engine[j];
      const uint64_t ord = g->base[i] + ++count[i];
      if (ord <= whole[i])
         include(full, &g->full[j]);
      if (sq == vdm && ord <= vertex[i])
         include(ta, &g->full[j]);
      if (sq == cdm && i == vdm && ord <= vertex[i])
         include(full, &g->tiling[j]);
   }
   const unsigned bit = g->size * 2;
   if (sq == vdm) {
      ta->bits[bit / 64] |= BITFIELD64_BIT(bit % 64);
      include(full, ta);
   }
   full->bits[bit / 64] |= BITFIELD64_BIT((bit + 1) % 64);
}

static struct hk_sync_resolved
check_packet(struct graph *g, const struct hk_cs *cs, struct hk_sync_resolved r)
{
   const unsigned sq = hk_sync_sq(cs);
   CHECK(sq < 2 && g->size < MAX_NODES);
   struct ancestors *whole = &g->full[g->size], *ta = &g->tiling[g->size];
   visit(g, &r, sq, whole, ta);
   g->dual += (r.barrier[0] != none || r.prior[0]) &&
              (r.barrier[1] != none || r.prior[1]);
   const struct hk_sync_resolved before = r;
   g->queue.load_hazard_frag = true;
   hk_sync_dag_reduce(&g->queue, g->base, cs, g->count[sq] + 1, &r);
   CHECK(r.barrier[cdm] == before.barrier[cdm] &&
         r.prior[cdm] == before.prior[cdm]);
   if (sq == vdm) {
      CHECK(!before.ta_split || r.ta_split);
      CHECK(r.barrier[vdm] == before.barrier[vdm] &&
            r.prior[vdm] == before.prior[vdm]);
   }
   if (hk_cs_uses_rt(cs)) {
      CHECK(r.ta_split == before.ta_split);
      for (unsigned i = 0; i < HK_SYNC_NUM_SQ; ++i) {
         CHECK(r.barrier[i] == before.barrier[i] && r.prior[i] == before.prior[i]);
         CHECK(r.barrier_ta[i] == before.barrier_ta[i] &&
               r.prior_ta[i] == before.prior_ta[i]);
      }
   }
   g->reduced += (r.barrier[0] != none || r.prior[0]) &&
                 (r.barrier[1] != none || r.prior[1]);
   struct ancestors actual = {0}, actual_ta = {0};
   visit(g, &r, sq, &actual, &actual_ta);
   CHECK(memcmp(&actual, whole, sizeof(actual)) == 0);
   CHECK(memcmp(&actual_ta, ta, sizeof(actual_ta)) == 0);
   g->engine[g->size++] = sq;
   ++g->count[sq];
   return r;
}

static uint32_t
pick(uint32_t *state, unsigned max)
{
   *state = *state * 1664525u + 1013904223u;
   return (*state >> 8) % (max + 1);
}

static void
test_reduction(void)
{
   struct graph *g = rzalloc(ctx, struct graph);
   static const struct hk_cs streams[] = {
      [HK_SYNC_VDM] = {.type = HK_CS_VDM},
      [HK_SYNC_CDM] = {.type = HK_CS_CDM},
   };
   unsigned removed = 0;
   uint32_t state = 47;
   for (unsigned run = 0; run < 256; ++run) {
      memset(g, 0, sizeof(*g));
      for (unsigned n = 0; n < 100; ++n) {
         const unsigned sq = pick(&state, 1);
         struct hk_sync_resolved r = {0};
         for (unsigned i = 0; i < 2; ++i) {
            const unsigned full =
               pick(&state, 1) ? pick(&state, g->count[i]) : g->count[i];
            unsigned ta = full;
            if (sq == vdm)
               ta = pick(&state, full);
            else if (i == vdm)
               ta += pick(&state, g->count[i] - full);
            r.barrier[i] = full ?: none;
            r.barrier_ta[i] = ta ?: none;
            r.ta_split |= ta != full;
         }
         check_packet(g, &streams[sq], r);
      }
      removed += g->dual - g->reduced;
   }
   CHECK(removed > 0);

   /* An accepted compute covered a render prefix. A subsequent submit may
    * use that proof, but a refused submit must leave no such proof behind. */
   struct hk_queue *q = queue_new();
   uint64_t base[2] = {0, 0};
   struct hk_sync_resolved render_wait = {
      .barrier = {1, none},
      .barrier_ta = {1, none},
   };
   struct hk_sync_resolved both = {
      .barrier = {none, none},
      .barrier_ta = {none, none},
      .prior = {1, 1},
      .prior_ta = {1, 1},
   };
   hk_sync_queue_undo_begin(&q->sync, &q->sync_undo);
   hk_sync_dag_reduce(&q->sync, base, &streams[cdm], 1, &render_wait);
   hk_sync_queue_undo_end(&q->sync);
   base[0] = base[1] = 1;
   struct hk_sync_resolved next = both;
   hk_sync_dag_reduce(&q->sync, base, &streams[cdm], 1, &next);
   CHECK(next.prior[vdm] == 0 && next.prior[cdm] == 1);
   hk_sync_queue_undo_rollback(&q->sync, &q->sync_undo);
   next = both;
   hk_sync_dag_reduce(&q->sync, base, &streams[cdm], 1, &next);
   CHECK(next.prior[vdm] == 1 && next.prior[cdm] == 1);
}

/* An alternating render/compute submission. The first compute already
 * covers the older render. On the next render only TA may use that fact.
 * Classic still needs the fragment prior and the next compute's nonzero
 * prior_compute (channel selection). */
static void
test_stage_prefixes(void)
{
   struct hk_queue *q = queue_new();
   static const struct hk_cs render_cs = {.type = HK_CS_VDM};
   static const struct hk_cs compute_cs = {.type = HK_CS_CDM};
   const uint64_t base[2] = {100, 200};
   struct hk_sync_resolved c = {
      .barrier = {none, none}, .prior = {100, 0},
      .barrier_ta = {none, none}, .prior_ta = {100, 0},
   };
   hk_sync_dag_reduce(&q->sync, base, &compute_cs, 1, &c);
   for (unsigned i = 1; i <= 12; ++i) {
      struct hk_sync_resolved r = {
         .barrier = {i == 1 ? none : i - 1, i},
         .prior = {i == 1 ? 100 : 0, 0},
         .barrier_ta = {none, i}, .prior_ta = {90, 0}, .ta_split = true,
      };
      hk_sync_dag_reduce(&q->sync, base, &render_cs, i, &r);
      CHECK(r.ta_split && r.barrier_ta[vdm] == none && !r.prior_ta[vdm]);
      CHECK(r.barrier_ta[cdm] == i && r.barrier[cdm] == i);
      CHECK(hk_drm_render_prefix(base[vdm], r.barrier[vdm], r.prior[vdm]) ==
            base[vdm] + i - 1);
      c = (struct hk_sync_resolved){
         .barrier = {i, i}, .barrier_ta = {i, i},
      };
      hk_sync_dag_reduce(&q->sync, base, &compute_cs, i + 1, &c);
      CHECK(c.barrier[vdm] == i && c.barrier[cdm] == i);
   }

   /* A newer FRAG-only compute wait cannot stand in for a TA read. */
   struct hk_sync_resolved r = {
      .barrier = {12, 13}, .barrier_ta = {12, 12}, .ta_split = true,
   };
   hk_sync_dag_reduce(&q->sync, base, &render_cs, 13, &r);
   CHECK(r.ta_split && r.barrier_ta[vdm] == 12);
   r.barrier_ta[cdm] = 13;
   r.ta_split = false;
   q->sync.load_hazard_frag = false;
   hk_sync_dag_reduce(&q->sync, base, &render_cs, 13, &r);
   CHECK(!r.ta_split && r.barrier_ta[vdm] == 12);

   /* The same reachable predecessors alone cannot justify dropping a
    * direct stamp on a build or a trace. */
   q->sync.load_hazard_frag = true;
   struct hk_cs rt = {.type = HK_CS_CDM, .as_build = true};
   hk_sync_dag_reduce(&q->sync, base, &rt, 14, &r);
   CHECK(r.barrier[vdm] == 12 && r.barrier[cdm] == 13);
   rt.as_build = false;
   rt.gen1_native_rq = true;
   hk_sync_dag_reduce(&q->sync, base, &rt, 15, &r);
   CHECK(r.barrier[vdm] == 12 && r.barrier[cdm] == 13);
   hk_sync_dag_reduce(&q->sync, base, &compute_cs, 16, &r);
   CHECK(r.barrier[vdm] == none && r.barrier[cdm] == 13);
}

/* Fragment-only consumers may overlap. An actual vertex or indirect read
 * of the same output must preserve the dependency on render completion. */
static void
test_render_consumers(void)
{
   static const struct {
      VkPipelineStageFlags2 src;
      VkAccessFlags2 access;
   } writes[] = {
      {VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT},
      {VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
       VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT},
      {VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
       VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(writes); ++i) {
      for (unsigned mode = 0; mode < (i ? 2 : 3); ++mode) {
         int a;
         struct hk_cmd_buffer *cmd = cmd_new();
         struct hk_cs *src = render(cmd, &a, 0x100000, true);
         if (!i)
            hk_sync_note_memory_write(cmd, src);
         const bool indirect = mode == 2;
         barrier(cmd, writes[i].src, writes[i].access,
                 indirect ? VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT
                          : mode ? vs : fs,
                 indirect ? VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT : read_access);
         struct hk_cs *dst = node(cmd, false);
         dst->sync.has_fs = true;
         if (indirect)
            hk_sync_vertex_indirect(cmd, dst);
         else if (mode && !i)
            hk_sync_vertex_mem(cmd, dst);
         else if (mode)
            hk_sync_vertex_images(cmd, dst);
         else
            dst->sync.read_img_bloom = hk_sync_image_bloom(0x100000);
         struct hk_queue *q = queue_new();
         submit(q, cmd);
         const uint64_t base[2] = {0};
         struct hk_sync_resolved r = dst->sync.resolved;
         hk_sync_dag_reduce(&q->sync, base, dst, 2, &r);
         CHECK(r.barrier[vdm] == 1);
         CHECK(r.barrier_ta[vdm] == (mode ? 1 : none));
         CHECK(r.ta_split == !mode);
      }
   }
}

static struct hk_cs *
build_as(struct hk_cmd_buffer *cmd)
{
   cmd->sync.as_build = true;
   struct hk_cs *cs = node(cmd, true);
   cs->as_build = true;
   cs->stats.cmds = 1;
   cmd->sync.as_build = false;
   return cs;
}

static void
test_classic_as(void)
{
   const VkPipelineStageFlags2 build =
      VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
   const VkPipelineStageFlags2 copy =
      VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_COPY_BIT_KHR;
   const VkPipelineStageFlags2 trace =
      VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR;
   const VkAccessFlags2 rd = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR;
   const VkAccessFlags2 wr = VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
   const VkPipelineStageFlags2 consumers[] = {build, copy, trace, comp, fs, vs};
   dev->dev.chip = AGX_CHIP_G15S;
   dev->dev.params.features = DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS |
                              DRM_ASAHI_FEATURE_COMPUTE_TA_BARRIERS |
                              DRM_ASAHI_FEATURE_RENDER_STAGE_PREFIXES_V2 |
                              DRM_ASAHI_FEATURE_ORDERED_PARTIAL_RENDERS |
                              DRM_ASAHI_FEATURE_FRAGMENT_BARRIERS;
   for (unsigned cross = 0; cross < 3; ++cross) {
      for (unsigned i = 0; i < ARRAY_SIZE(consumers); ++i) {
         const VkPipelineStageFlags2 dst = consumers[i];
         struct hk_queue *q = queue_new();
         struct hk_cmd_buffer *a = cmd_new(), *b = cross ? cmd_new() : a;
         build_as(a);
         barrier(a, build, wr, build, rd | wr);
         struct hk_cs *tlas = build_as(a);
         barrier(cross == 2 ? b : a, build, wr, dst, rd);
         struct hk_cs *consumer =
            dst == build ? build_as(b) : node(b, dst != fs && dst != vs);
         consumer->gen1_native_rq = dst == trace || dst == comp;
         consumer->gen1_native_fragment_rq = dst == fs;
         consumer->gen1_native_vertex_rq = dst == vs;
         if (dst == vs)
            hk_sync_vertex_mem(b, consumer);
         if (cross) {
            hk_sync_dag_summarize(a, &a->submit_summary);
            a->submit_flags |= HK_CMD_SUBMIT_FLAGS_VALID;
            submit(q, a);
            ++q->drm.timeline_value;
         }
         submit(q, b);
         CHECK(tlas->sync.resolved.barrier[cdm] == 1);
         const struct hk_sync_resolved *r = &consumer->sync.resolved;
         CHECK(r->barrier[cdm] == (cross ? none : 2));
         CHECK(r->prior[cdm] == (cross ? 2 : 0));
         CHECK(r->barrier_ta[cdm] == (cross || dst == fs ? none : 2));
         CHECK(r->prior_ta[cdm] == (cross && dst != fs ? 2 : 0));
         CHECK(r->ta_split == (dst == fs));
         CHECK(r->barrier[vdm] == none && !r->prior[vdm]);
      }
   }

   /* Trace reads remain ordered before a later AS overwrite (WAR). */
   struct hk_cmd_buffer *cmd = cmd_new();
   node(cmd, true)->gen1_native_rq = true;
   barrier(cmd, trace, rd, build, wr);
   struct hk_cs *rebuild = build_as(cmd);
   submit(queue_new(), cmd);
   CHECK(rebuild->sync.resolved.barrier[cdm] == 1);
}

/* Part 1: >HK_SYNC_MAX_VA_RANGES coalescing preserves exact=true as a sound
 * superset, and hk_sync_image_bloom() avoids period-3 collisions on 64KB VAs. */
static void
test_va_ranges_coalesce(void)
{
   struct hk_sync_va_ranges v;
   hk_sync_va_ranges_init_exact(&v);
   for (unsigned i = 0; i < 20; ++i) {
      const uint64_t lo = 0x10000000ull + i * 0x10000ull;
      CHECK(hk_sync_va_ranges_add(&v, lo, lo + 0x1000ull));
   }
   CHECK(v.exact);
   CHECK(v.count == 20);
   for (unsigned i = 20; i < HK_SYNC_MAX_VA_RANGES + 4; ++i) {
      const uint64_t lo = 0x10000000ull + i * 0x10000ull;
      CHECK(hk_sync_va_ranges_add(&v, lo, lo + 0x1000ull));
   }
   CHECK(v.exact);
   CHECK(v.count == HK_SYNC_MAX_VA_RANGES);
   for (unsigned i = 0; i < HK_SYNC_MAX_VA_RANGES + 4; ++i) {
      struct hk_sync_va_ranges probe;
      hk_sync_va_ranges_init_exact(&probe);
      const uint64_t lo = 0x10000000ull + i * 0x10000ull;
      CHECK(hk_sync_va_ranges_add(&probe, lo, lo + 0x1000ull));
      CHECK(hk_sync_va_ranges_overlap(&v, &probe));
   }
   struct hk_sync_va_ranges far_probe;
   hk_sync_va_ranges_init_exact(&far_probe);
   CHECK(hk_sync_va_ranges_add(&far_probe, 0x80000000ull, 0x80001000ull));
   CHECK(!hk_sync_va_ranges_overlap(&v, &far_probe));

   /* Merging two 20-range sets (>32) stays exact=true and sound. */
   struct hk_sync_va_ranges a, b;
   hk_sync_va_ranges_init_exact(&a);
   hk_sync_va_ranges_init_exact(&b);
   for (unsigned i = 0; i < 20; ++i) {
      CHECK(hk_sync_va_ranges_add(&a, 0x20000000ull + i * 0x10000ull,
                                  0x20000000ull + i * 0x10000ull + 0x1000ull));
      CHECK(hk_sync_va_ranges_add(&b, 0x30000000ull + i * 0x10000ull,
                                  0x30000000ull + i * 0x10000ull + 0x1000ull));
   }
   hk_sync_va_ranges_merge(&a, &b);
   CHECK(a.exact && a.count == HK_SYNC_MAX_VA_RANGES);
   CHECK(hk_sync_va_ranges_overlap(&a, &b));
   CHECK(!hk_sync_va_ranges_overlap(&a, &far_probe));

   /* Overflow / zero address fails closed (poisons). */
   struct hk_sync_va_ranges bad;
   hk_sync_va_ranges_init_exact(&bad);
   CHECK(!hk_sync_va_ranges_add_size(&bad, UINT64_MAX - 0x100, 0x200));
   CHECK(!bad.exact);
   CHECK(hk_sync_va_ranges_overlap(&bad, &far_probe));

   /* Bloom hash must not have periodic stride-3 collisions on 64KB VAs. */
   uint64_t blooms[16];
   uint64_t union_mask = 0;
   for (unsigned i = 0; i < 16; ++i) {
      blooms[i] = hk_sync_image_bloom(0x10000000ull + i * 0x10000ull);
      CHECK(blooms[i] != 0 && util_is_power_of_two_or_zero64(blooms[i]));
      union_mask |= blooms[i];
   }
   for (unsigned i = 0; i + 3 < 16; ++i)
      CHECK(blooms[i] != blooms[i + 3]);
   CHECK(util_bitcount64(union_mask) >= 12);
}

/* Part 2: Per-kind UBO vs SSBO set masks scan only matching binding types. */
static void
test_per_kind_buf_masks(void)
{
   struct hk_cmd_buffer *cmd = cmd_new();
   struct hk_descriptor_set_layout *layout = rzalloc_size(
      ctx, sizeof(*layout) + 3 * sizeof(layout->binding[0]));
   layout->descriptor_generation = AGX_DESCRIPTOR_GENERATION_9;
   layout->binding_count = 3;
   layout->binding[0] = (struct hk_descriptor_set_binding_layout){
      .type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
      .stage_flags = VK_SHADER_STAGE_FRAGMENT_BIT,
      .array_size = 1,
      .offset = 0,
      .stride = sizeof(struct hk_buffer_address),
   };
   layout->binding[1] = (struct hk_descriptor_set_binding_layout){
      .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .stage_flags = VK_SHADER_STAGE_FRAGMENT_BIT,
      .array_size = 1,
      .offset = 64,
      .stride = sizeof(struct hk_storage_buffer_address),
   };
   layout->binding[2] = (struct hk_descriptor_set_binding_layout){
      .type = VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
      .stage_flags = VK_SHADER_STAGE_FRAGMENT_BIT,
      .array_size = 1,
      .offset = 128,
      .stride = 64,
   };

   uint8_t mem[256] = {0};
   struct hk_buffer_address ubo = {.base_addr = 0x100000, .size = 0x1000};
   struct hk_storage_buffer_address ssbo = {
      .base = {.base_addr = 0x200000, .size = 0x2000},
      .size64 = 0x2000,
   };
   memcpy(mem + 0, &ubo, sizeof(ubo));
   memcpy(mem + 64, &ssbo, sizeof(ssbo));

   struct hk_descriptor_set set = {
      .layout = layout,
      .mapped_ptr = mem,
      .size = sizeof(mem),
      .alloc_id = 1,
   };
   struct hk_descriptor_state desc = {
      .bound_sets_mask = BITFIELD_BIT(0),
      .sets = {[0] = &set},
   };

   /* SSBO-only mask ignores UBO and UNIFORM_TEXEL_BUFFER bindings. */
   struct hk_sync_va_ranges ssbo_only;
   struct hk_sync_deferred_buf_sets def = {0};
   hk_sync_va_ranges_init_exact(&ssbo_only);
   CHECK(hk_sync_note_desc_buf_ranges(cmd, &desc, VK_SHADER_STAGE_FRAGMENT_BIT,
                                      0, BITFIELD_BIT(0), UINT32_MAX,
                                      &ssbo_only, &def));
   CHECK(ssbo_only.exact && ssbo_only.count == 1 &&
         ssbo_only.r[0].lo == 0x200000 && ssbo_only.r[0].hi == 0x202000);
   CHECK(def.count == 0);

   /* UBO mask sees UNIFORM_TEXEL_BUFFER and fails closed (poisons). */
   struct hk_sync_va_ranges ubo_with_texel;
   hk_sync_va_ranges_init_exact(&ubo_with_texel);
   CHECK(!hk_sync_note_desc_buf_ranges(cmd, &desc, VK_SHADER_STAGE_FRAGMENT_BIT,
                                       BITFIELD_BIT(0), 0, UINT32_MAX,
                                       &ubo_with_texel, &def));
   CHECK(!ubo_with_texel.exact);

   /* Without the texel buffer binding, UBO-only captures only the UBO range. */
   layout->binding_count = 2;
   struct hk_sync_va_ranges ubo_only, both;
   hk_sync_va_ranges_init_exact(&ubo_only);
   hk_sync_va_ranges_init_exact(&both);
   CHECK(hk_sync_note_desc_buf_ranges(cmd, &desc, VK_SHADER_STAGE_FRAGMENT_BIT,
                                      BITFIELD_BIT(0), 0, UINT32_MAX,
                                      &ubo_only, &def));
   CHECK(ubo_only.exact && ubo_only.count == 1 &&
         ubo_only.r[0].lo == 0x100000 && ubo_only.r[0].hi == 0x101000);
   CHECK(hk_sync_note_desc_buf_ranges(cmd, &desc, VK_SHADER_STAGE_FRAGMENT_BIT,
                                      BITFIELD_BIT(0), BITFIELD_BIT(0),
                                      UINT32_MAX, &both, &def));
   CHECK(both.exact && both.count == 2);
}

/* Part 3: Submit-time UAB resolution on a reusable CB: disjoint on Submit 1
 * demotes to TA-only; post-record UAB mutation creating a WAR hazard forces
 * full serialization on Submit 2; concurrent writers / unsafe flags fail closed. */
static void
test_uab_submit_time_reusable_cb(void)
{
   struct hk_descriptor_set_layout *layout = rzalloc_size(
      ctx, sizeof(*layout) + 1 * sizeof(layout->binding[0]));
   layout->descriptor_generation = AGX_DESCRIPTOR_GENERATION_9;
   layout->binding_count = 1;
   layout->binding[0] = (struct hk_descriptor_set_binding_layout){
      .type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
      .flags = VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT,
      .stage_flags = VK_SHADER_STAGE_FRAGMENT_BIT,
      .array_size = 1,
      .offset = 0,
      .stride = sizeof(struct hk_buffer_address),
   };

   uint8_t mem[64] = {0};
   struct hk_buffer_address ubo_disjoint = {.base_addr = 0x100000,
                                            .size = 0x1000};
   memcpy(mem, &ubo_disjoint, sizeof(ubo_disjoint));

   struct hk_descriptor_set set = {
      .layout = layout,
      .mapped_ptr = mem,
      .size = sizeof(mem),
      .alloc_id = 42,
      .buf_update_gen = 1,
   };
   struct hk_descriptor_state desc = {
      .bound_sets_mask = BITFIELD_BIT(0),
      .sets = {[0] = &set},
   };

   int img;
   struct hk_cmd_buffer *cmd = cmd_new();
   struct hk_cs *r = render(cmd, &img, 0x400000, true);
   r->stats.cmds = 1;
   r->sync.fs_read_buf_tracked_cmds = 1;
   hk_sync_va_ranges_init_exact(&r->sync.fs_read_buf_ranges);
   CHECK(hk_sync_note_desc_buf_ranges(cmd, &desc, VK_SHADER_STAGE_FRAGMENT_BIT,
                                      BITFIELD_BIT(0), 0, UINT32_MAX,
                                      &r->sync.fs_read_buf_ranges,
                                      &r->sync.fs_uab_buf_sets));
   CHECK(r->sync.fs_uab_buf_sets.count == 1);

   barrier(cmd, fs, read_access, comp, write_access);
   struct hk_cs *c = node(cmd, true);
   c->stats.cmds = 1;
   c->sync.cdm_img_access_cmds = 1;
   c->sync.cdm_write_img_cmds = 1;
   c->sync.cdm_write_buf_tracked_cmds = 1;
   hk_sync_va_ranges_init_exact(&c->sync.cdm_write_buf_ranges);
   CHECK(hk_sync_va_ranges_add(&c->sync.cdm_write_buf_ranges, 0x200000,
                               0x201000));

   /* Submit 1: UAB UBO is [0x100000, 0x101000), disjoint from C write [0x200000, 0x201000). */
   struct hk_queue *q = queue_new();
   submit(q, cmd);
   CHECK(c->sync.resolved.barrier[vdm] == none);
   CHECK(c->sync.resolved.barrier_ta[vdm] == 1);
   CHECK(c->sync.resolved.ta_split);

   /* Mutate UAB set post-record so FS now reads [0x200000, 0x201000) -> WAR hazard! */
   struct hk_buffer_address ubo_overlap = {.base_addr = 0x200000,
                                           .size = 0x1000};
   memcpy(mem, &ubo_overlap, sizeof(ubo_overlap));
   set.buf_update_gen++;

   /* Submit 2 (same CB, new queue): must serialize C after R. */
   q = queue_new();
   submit(q, cmd);
   CHECK(c->sync.resolved.barrier[vdm] == 1);
   CHECK(!c->sync.resolved.ta_split);

   /* Fail-closed checks on hk_sync_resolve_cs_buf_ranges(). */
   struct hk_sync_uab_buf_cache cache = {0};
   struct hk_sync_va_ranges scratch;
   CHECK(hk_sync_resolve_cs_buf_ranges(&cache, &r->sync.fs_read_buf_ranges,
                                       &r->sync.fs_uab_buf_sets,
                                       &scratch) != NULL);

   set.buf_update_writers = 1;
   CHECK(hk_sync_resolve_cs_buf_ranges(&cache, &r->sync.fs_read_buf_ranges,
                                       &r->sync.fs_uab_buf_sets,
                                       &scratch) == NULL);
   set.buf_update_writers = 0;

   set.has_alias_fd = true;
   CHECK(hk_sync_resolve_cs_buf_ranges(&cache, &r->sync.fs_read_buf_ranges,
                                       &r->sync.fs_uab_buf_sets,
                                       &scratch) == NULL);
   set.has_alias_fd = false;

   set.has_unsafe_buf = true;
   CHECK(hk_sync_resolve_cs_buf_ranges(&cache, &r->sync.fs_read_buf_ranges,
                                       &r->sync.fs_uab_buf_sets,
                                       &scratch) == NULL);
   set.has_unsafe_buf = false;

   set.alloc_id = 99;
   CHECK(hk_sync_resolve_cs_buf_ranges(&cache, &r->sync.fs_read_buf_ranges,
                                       &r->sync.fs_uab_buf_sets,
                                       &scratch) == NULL);
}

/* Part 4: Pure transfer + fused pre_gfx compute streams demote a read-only FS
 * render to TA-only when VA-disjoint, and fail closed on WAR overlap,
 * non-indirect pre_gfx, indirect IOTO block, or untracked launches. */
static void
test_ta_demote_xfer_and_fused_pre_gfx(void)
{
   int img;
   for (unsigned mode = 0; mode < 5; ++mode) {
      struct hk_cmd_buffer *cmd = cmd_new();
      struct hk_cs *r = render(cmd, &img, 0x400000, true);
      r->stats.cmds = 1;
      r->sync.fs_read_buf_tracked_cmds = 1;
      hk_sync_va_ranges_init_exact(&r->sync.fs_read_buf_ranges);
      CHECK(hk_sync_va_ranges_add(&r->sync.fs_read_buf_ranges, 0x100000,
                                  0x101000));

      barrier(cmd, VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT,
              VK_ACCESS_2_SHADER_READ_BIT,
              comp | VK_PIPELINE_STAGE_2_TRANSFER_BIT,
              write_access | VK_ACCESS_2_TRANSFER_WRITE_BIT);

      hk_sync_xfer_begin(cmd);
      struct hk_cs *c = node(cmd, true);
      hk_sync_xfer_end(cmd);
      c->sync.kind |= HK_SYNC_COMPUTE | HK_SYNC_GFX;
      c->sync.reads_images = false;
      c->sync.writes_images = false;
      c->render_pack_compute_internal = true;
      c->sync.indirect_vdm_pre_gfx = true;
      c->stats.cmds = 2;
      c->sync.cdm_img_access_cmds = 2;
      c->sync.cdm_write_img_cmds = 2;
      c->sync.cdm_write_buf_tracked_cmds = (mode == 4) ? 1 : 2;
      hk_sync_va_ranges_init_exact(&c->sync.cdm_write_buf_ranges);
      const uint64_t wr_lo = (mode == 1) ? 0x100800 : 0x200000;
      CHECK(hk_sync_va_ranges_add(&c->sync.cdm_write_buf_ranges, wr_lo,
                                  wr_lo + 0x1000));
      c->sync.has_non_indirect_vdm_gfx = (mode == 2);
      c->uses_indirect_ioto_block = (mode == 3);

      submit(queue_new(), cmd);
      CHECK(c->sync.resolved.barrier_ta[vdm] == 1);
      CHECK(c->sync.resolved.barrier[vdm] == (mode == 0 ? none : 1));
      CHECK(c->sync.resolved.ta_split == (mode == 0));
   }
}

/* Part 5: Nested meta image write scopes, pre_gfx rewind past C_aux and
 * earlier pure_indirect_vdm_pre_gfx, submit-time hoist shrinking MainFwd
 * barrier_ta[cdm], and partial-tile attachment hazard refusing hoist. */
static void
test_pre_gfx_rewind_and_hoist(void)
{
   /* Subtest A: nested hk_sync_note_cdm_image_write_begin/end (deferred clear
    * inside copy) preserves exact image/buffer launch counters and bloom union. */
   {
      struct hk_cmd_buffer *cmd = cmd_new();
      struct hk_image img_a = {0}, img_b = {0};
      img_a.vk.base.type = img_b.vk.base.type = VK_OBJECT_TYPE_IMAGE;
      img_a.vk.image_type = img_b.vk.image_type = VK_IMAGE_TYPE_2D;
      img_a.vk.tiling = img_b.vk.tiling = VK_IMAGE_TILING_OPTIMAL;
      img_a.plane_count = img_b.plane_count = 1;
      img_a.planes[0].addr = 0x600000;
      img_b.planes[0].addr = 0x700000;

      struct hk_cs *cs = node(cmd, true);
      cmd->current_cs.cs = cs;
      hk_sync_va_ranges_init_exact(&cs->sync.cdm_write_buf_ranges);

      struct hk_sync_cdm_write_scope outer, inner;
      hk_sync_note_cdm_image_write_begin(cmd, &outer);
      hk_sync_note_cdm_image_write_begin(cmd, &inner);
      cs->stats.cmds += 1;
      hk_sync_note_cdm_image_write_end(cmd, &inner, &img_a);
      cs->stats.cmds += 1;
      hk_sync_note_cdm_image_write_end(cmd, &outer, &img_b);

      CHECK(cmd->sync.cdm_write_scope == NULL);
      CHECK(cs->stats.cmds == 2);
      CHECK(cs->sync.cdm_write_img_cmds == 2);
      CHECK(cs->sync.cdm_write_buf_tracked_cmds == 2);
      CHECK(!cs->sync.cdm_write_buf_poisoned);
      CHECK(cs->sync.cdm_tracked_write_bloom ==
            (hk_sync_image_bloom(0x600000) | hk_sync_image_bloom(0x700000)));
   }

   /* Subtest B: Two (C_aux, C_pre_gfx, MainFwd) pairs after C1 (cull):
    * both C_pre_gfx rewind to bar=v-,c1 and hoist ahead of C_aux1/C_aux2. */
   {
      int main1, main2;
      struct hk_cmd_buffer *cmd = cmd_new();
      struct hk_cs *c1 = node(cmd, true);
      c1->stats.cmds = 1;
      c1->sync.cdm_img_access_cmds = 1;
      c1->sync.cdm_write_img_cmds = 1;
      c1->sync.cdm_write_buf_tracked_cmds = 1;
      hk_sync_va_ranges_init_exact(&c1->sync.cdm_write_buf_ranges);
      CHECK(hk_sync_va_ranges_add(&c1->sync.cdm_write_buf_ranges, 0x300000,
                                  0x301000));

      barrier(cmd, comp, write_access,
              VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | comp,
              VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | read_access);

      struct hk_cs *c_aux[2], *c_pg[2], *r_main[2];
      const uint64_t aux_va[2] = {0x900000, 0x910000};
      const uint64_t main_va[2] = {0x400000, 0x410000};
      void *main_id[2] = {&main1, &main2};

      for (unsigned p = 0; p < 2; ++p) {
         hk_sync_xfer_begin(cmd);
         c_aux[p] = node(cmd, true);
         hk_sync_xfer_end(cmd);
         c_aux[p]->render_pack_compute_internal = true;
         c_aux[p]->stats.cmds = 1;
         c_aux[p]->sync.writes_images = true;
         c_aux[p]->sync.cdm_write_img_cmds = 1;
         c_aux[p]->sync.cdm_tracked_write_bloom = hk_sync_image_bloom(aux_va[p]);
         c_aux[p]->sync.cdm_write_buf_tracked_cmds = 1;
         hk_sync_va_ranges_init_exact(&c_aux[p]->sync.cdm_write_buf_ranges);

         barrier(cmd, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                 VK_ACCESS_2_TRANSFER_WRITE_BIT,
                 fs | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
                 read_access | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);

         hk_sync_begin_rendering(cmd, false);
         cmd->state.gfx.render.att_bloom = hk_sync_image_bloom(main_va[p]);
         cmd->state.gfx.render.sync_atts_exact = true;
         hk_sync_pass_footprint_va(cmd, main_id[p], 0, 0, 1, 256, 256,
                                   (VkRect2D){{0, 0}, {256, 256}}, false, true,
                                   true, main_va[p], main_va[p] + 0x40000);
         hk_sync_pass_footprints_done(cmd);

         c_pg[p] = node(cmd, true);
         c_pg[p]->sync.kind = HK_SYNC_GFX | HK_SYNC_GFX_INDIRECT;
         c_pg[p]->stats.cmds = 1;
         c_pg[p]->sync.indirect_vdm_pre_gfx = true;
         c_pg[p]->sync.pre_gfx_no_img_sync = true;
         c_pg[p]->sync.indirect_buf_tracked_cmds = 1;
         c_pg[p]->sync.cdm_write_buf_tracked_cmds = 1;
         hk_sync_va_ranges_init_exact(&c_pg[p]->sync.indirect_buf_ranges);
         CHECK(hk_sync_va_ranges_add(&c_pg[p]->sync.indirect_buf_ranges,
                                     0x300000, 0x301000));
         hk_sync_va_ranges_init_exact(&c_pg[p]->sync.cdm_write_buf_ranges);
         hk_sync_note_pass_pre_gfx_wait(cmd, c_pg[p]);

         r_main[p] = node(cmd, false);
         r_main[p]->sync.has_fs = true;
         r_main[p]->stats.cmds = 1;
         r_main[p]->sync.vtx_read_buf_tracked_cmds = 1;
         hk_sync_va_ranges_init_exact(&r_main[p]->sync.vtx_read_buf_ranges);
         CHECK(hk_sync_va_ranges_add(&r_main[p]->sync.vtx_read_buf_ranges,
                                     0x300000, 0x301000));
         r_main[p]->sync.read_img_bloom = hk_sync_image_bloom(aux_va[p]);
         hk_sync_vertex_indirect(cmd, r_main[p]);
         hk_sync_end_rendering(cmd, false);
      }

      struct hk_queue *q = queue_new();
      const uint64_t prior_base[HK_SYNC_NUM_SQ] = {
         q->sync.submitted[HK_SYNC_VDM], q->sync.submitted[HK_SYNC_CDM],
      };
      const unsigned n_streams = list_length(&cmd->control_streams);
      struct hk_sync_resolved resolved[16] = {0};
      uint32_t emit_order[16] = {0};
      hk_sync_assign_submit_slots(cmd);
      CHECK(hk_sync_resolve_submit(q, &cmd, 1, false, false, 0, resolved));

      /* Both C_pre_gfx streams must rewind to wait only on C1 (bar=v-,c1). */
      CHECK(resolved[c_pg[0]->sync.submit_slot].barrier[cdm] == 1);
      CHECK(resolved[c_pg[0]->sync.submit_slot].barrier[vdm] == none);
      CHECK(resolved[c_pg[1]->sync.submit_slot].barrier[cdm] == 1);
      CHECK(resolved[c_pg[1]->sync.submit_slot].barrier[vdm] == none);

      const unsigned hoisted = hk_sync_hoist_pre_gfx_cdms(
         &q->sync, &cmd, 1, prior_base, 2, 5, resolved, n_streams, NULL, false,
         false, false, false, false, emit_order);
      CHECK(hoisted == 2);
      for (unsigned p = 0; p < 2; ++p) {
         const struct hk_sync_resolved *rr =
            &resolved[r_main[p]->sync.submit_slot];
         CHECK(rr->ta_split);
         CHECK(rr->barrier_ta[cdm] < rr->barrier[cdm]);
         CHECK(rr->barrier_ta[cdm] == resolved[c_pg[p]->sync.submit_slot].index);
      }
   }

   /* Subtest C: Attachment-bloom overlap with C_aux under OPR vs !OPR vs alias:
    * - mode 0 (!load_hazard_frag_cdm): fail closed -> hoisted == 0.
    * - mode 1 (load_hazard_frag_cdm, unaliased R): FRG stays ordered behind
    *   frag_prior_compute while TA does not touch attachments -> hoisted == 1.
    * - mode 2 (load_hazard_frag_cdm, alias_image_render): fail closed ->
    *   hoisted == 0. */
   for (unsigned mode = 0; mode < 3; ++mode) {
      int main1;
      struct hk_cmd_buffer *cmd = cmd_new();
      struct hk_cs *c1 = node(cmd, true);
      c1->stats.cmds = 1;
      c1->sync.cdm_img_access_cmds = 1;
      c1->sync.cdm_write_img_cmds = 1;
      c1->sync.cdm_write_buf_tracked_cmds = 1;
      hk_sync_va_ranges_init_exact(&c1->sync.cdm_write_buf_ranges);
      CHECK(hk_sync_va_ranges_add(&c1->sync.cdm_write_buf_ranges, 0x300000,
                                  0x301000));

      barrier(cmd, comp, write_access,
              VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | comp,
              VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | read_access);

      hk_sync_xfer_begin(cmd);
      struct hk_cs *c_aux = node(cmd, true);
      hk_sync_xfer_end(cmd);
      c_aux->render_pack_compute_internal = true;
      c_aux->stats.cmds = 1;
      c_aux->sync.writes_images = true;
      c_aux->sync.cdm_write_img_cmds = 1;
      /* Same VA as R's attachment! */
      c_aux->sync.cdm_tracked_write_bloom = hk_sync_image_bloom(0x400000);
      c_aux->sync.cdm_write_buf_tracked_cmds = 1;
      hk_sync_va_ranges_init_exact(&c_aux->sync.cdm_write_buf_ranges);

      barrier(cmd, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
              VK_ACCESS_2_TRANSFER_WRITE_BIT,
              VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
                 VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
              VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                 VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
                 VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);

      hk_sync_begin_rendering(cmd, false);
      cmd->state.gfx.render.att_bloom = hk_sync_image_bloom(0x400000);
      cmd->state.gfx.render.sync_atts_exact = true;
      hk_sync_pass_footprint_va(cmd, &main1, 0, 0, 1, 256, 256,
                                (VkRect2D){{0, 0}, {256, 256}}, false, true,
                                true, 0x400000, 0x440000);
      hk_sync_pass_footprints_done(cmd);

      struct hk_cs *c_pg = rzalloc(ctx, struct hk_cs);
      c_pg->type = HK_CS_CDM;
      list_addtail(&c_pg->node, &cmd->control_streams);
      cmd->state.indirect_vdm_recording = true;
      hk_sync_stream_created(cmd, c_pg, &cmd->current_cs.pre_gfx, true);
      cmd->state.indirect_vdm_recording = false;
      cmd->current_cs.pre_gfx = c_pg;
      c_pg->stats.cmds = 1;
      c_pg->sync.indirect_buf_tracked_cmds = 1;
      c_pg->sync.cdm_write_buf_tracked_cmds = 1;
      hk_sync_va_ranges_init_exact(&c_pg->sync.indirect_buf_ranges);
      CHECK(hk_sync_va_ranges_add(&c_pg->sync.indirect_buf_ranges, 0x300000,
                                  0x301000));
      hk_sync_va_ranges_init_exact(&c_pg->sync.cdm_write_buf_ranges);
      hk_sync_note_pass_pre_gfx_wait(cmd, c_pg);

      struct hk_cs *r_main = node(cmd, false);
      cmd->current_cs.pre_gfx = NULL;
      r_main->sync.has_fs = true;
      r_main->sync.alias_image_render = (mode == 2);
      r_main->stats.cmds = 1;
      r_main->sync.vtx_read_buf_tracked_cmds = 1;
      hk_sync_va_ranges_init_exact(&r_main->sync.vtx_read_buf_ranges);
      CHECK(hk_sync_va_ranges_add(&r_main->sync.vtx_read_buf_ranges, 0x300000,
                                  0x301000));
      hk_sync_vertex_indirect(cmd, r_main);
      hk_sync_end_rendering(cmd, false);

      struct hk_queue *q = queue_new();
      q->sync.load_hazard_frag_cdm = (mode != 0);
      const uint64_t prior_base[HK_SYNC_NUM_SQ] = {
         q->sync.submitted[HK_SYNC_VDM], q->sync.submitted[HK_SYNC_CDM],
      };
      const unsigned n_streams = list_length(&cmd->control_streams);
      struct hk_sync_resolved resolved[8] = {0};
      uint32_t emit_order[8] = {0};
      hk_sync_assign_submit_slots(cmd);
      CHECK(hk_sync_resolve_submit(q, &cmd, 1, false, false, 0, resolved));

      const unsigned hoisted = hk_sync_hoist_pre_gfx_cdms(
         &q->sync, &cmd, 1, prior_base, 1, 3, resolved, n_streams, NULL, false,
         false, false, false, false, emit_order);
      if (mode == 1) {
         CHECK(hoisted == 1);
         const struct hk_sync_resolved *rr =
            &resolved[r_main->sync.submit_slot];
         CHECK(rr->ta_split);
         CHECK(rr->barrier_ta[cdm] < rr->barrier[cdm]);
         CHECK(rr->barrier_ta[cdm] == resolved[c_pg->sync.submit_slot].index);
      } else {
         CHECK(hoisted == 0);
      }
   }
}

/* Part 6: Set-0 per-binding SSBO write mask filters out read-only Set-0 SSBOs
 * for both direct and UAB descriptor sets, unlocking TA-only demotion when
 * compute writes only binding 1 while FS reads binding 0, and failing closed
 * when binding 0 is also written or masked as UINT32_MAX. */
static void
test_set0_ssbo_binding_filter(void)
{
   for (unsigned use_uab = 0; use_uab < 2; ++use_uab) {
      struct hk_descriptor_set_layout *layout = rzalloc_size(
         ctx, sizeof(*layout) + 2 * sizeof(layout->binding[0]));
      layout->descriptor_generation = AGX_DESCRIPTOR_GENERATION_9;
      layout->binding_count = 2;
      const VkDescriptorBindingFlags bflags =
         use_uab ? VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT : 0;
      for (unsigned b = 0; b < 2; ++b) {
         layout->binding[b] = (struct hk_descriptor_set_binding_layout){
            .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .flags = bflags,
            .stage_flags = VK_SHADER_STAGE_COMPUTE_BIT |
                           VK_SHADER_STAGE_FRAGMENT_BIT,
            .array_size = 1,
            .offset = b * 64,
            .stride = sizeof(struct hk_storage_buffer_address),
         };
      }

      uint8_t mem[128] = {0};
      struct hk_storage_buffer_address ro_ssbo = {
         .base = {.base_addr = 0x500000, .size = 0x1000},
         .size64 = 0x1000,
      };
      struct hk_storage_buffer_address rw_ssbo = {
         .base = {.base_addr = 0x600000, .size = 0x1000},
         .size64 = 0x1000,
      };
      memcpy(mem + 0, &ro_ssbo, sizeof(ro_ssbo));
      memcpy(mem + 64, &rw_ssbo, sizeof(rw_ssbo));

      struct hk_descriptor_set set = {
         .layout = layout,
         .mapped_ptr = mem,
         .size = sizeof(mem),
         .alloc_id = 77 + use_uab,
         .buf_update_gen = 1,
      };
      struct hk_descriptor_state desc = {
         .bound_sets_mask = BITFIELD_BIT(0),
         .sets = {[0] = &set},
      };

      /* mode 0: C writes only binding 1 (disjoint from FS reading binding 0) -> demote.
       * mode 1: C writes binding 0 + 1 (WAR hazard on binding 0) -> full serialize.
       * mode 2: C mask is UINT64_MAX (unknown bindings) -> full serialize. */
      for (unsigned mode = 0; mode < 3; ++mode) {
         int img;
         struct hk_cmd_buffer *cmd = cmd_new();
         struct hk_cs *r = render(cmd, &img, 0x400000, true);
         r->stats.cmds = 1;
         r->sync.fs_read_buf_tracked_cmds = 1;
         hk_sync_va_ranges_init_exact(&r->sync.fs_read_buf_ranges);
         CHECK(hk_sync_note_desc_buf_ranges(
            cmd, &desc, VK_SHADER_STAGE_FRAGMENT_BIT, 0, BITFIELD_BIT(0),
            BITFIELD64_BIT(0), &r->sync.fs_read_buf_ranges,
            &r->sync.fs_uab_buf_sets));

         barrier(cmd, fs, read_access, comp, write_access);
         struct hk_cs *c = node(cmd, true);
         c->stats.cmds = 1;
         c->sync.cdm_img_access_cmds = 1;
         c->sync.cdm_write_img_cmds = 1;
         c->sync.cdm_write_buf_tracked_cmds = 1;
         hk_sync_va_ranges_init_exact(&c->sync.cdm_write_buf_ranges);
         const uint64_t wr_mask =
            mode == 0 ? BITFIELD64_BIT(1)
            : mode == 1 ? (BITFIELD64_BIT(0) | BITFIELD64_BIT(1))
                        : UINT64_MAX;
         CHECK(hk_sync_note_desc_buf_ranges(
            cmd, &desc, VK_SHADER_STAGE_COMPUTE_BIT, 0, BITFIELD_BIT(0),
            wr_mask, &c->sync.cdm_write_buf_ranges,
            &c->sync.cdm_write_uab_buf_sets));

         struct hk_queue *q = queue_new();
         submit(q, cmd);
         CHECK(c->sync.resolved.barrier_ta[vdm] == 1);
         CHECK(c->sync.resolved.barrier[vdm] == (mode == 0 ? none : 1));
         CHECK(c->sync.resolved.ta_split == (mode == 0));
      }

      /* UAB cache must key on ssbo_binding_mask (same set, different masks). */
      if (use_uab) {
         struct hk_sync_uab_buf_cache cache = {0};
         struct hk_sync_deferred_buf_sets def0 = {0}, def1 = {0};
         CHECK(hk_sync_deferred_buf_sets_add(
            &def0, &set, set.alloc_id, VK_SHADER_STAGE_COMPUTE_BIT,
            HK_SYNC_BUF_KIND_SSBO, BITFIELD_BIT(0)));
         CHECK(hk_sync_deferred_buf_sets_add(
            &def1, &set, set.alloc_id, VK_SHADER_STAGE_COMPUTE_BIT,
            HK_SYNC_BUF_KIND_SSBO, BITFIELD_BIT(1)));
         struct hk_sync_va_ranges base, s0, s1;
         hk_sync_va_ranges_init_exact(&base);
         const struct hk_sync_va_ranges *r0 =
            hk_sync_resolve_cs_buf_ranges(&cache, &base, &def0, &s0);
         const struct hk_sync_va_ranges *r1 =
            hk_sync_resolve_cs_buf_ranges(&cache, &base, &def1, &s1);
         CHECK(r0 && r0->count == 1 && r0->r[0].lo == 0x500000);
         CHECK(r1 && r1->count == 1 && r1->r[0].lo == 0x600000);
      }
   }
}

/* Part 7: Whole-tile CDM clears (kind=HK_SYNC_GFX) and mixed compute+clear+
 * fs2cs streams (kind=COMPUTE|GFX|GFX_MEM|GFX_INDIRECT) allow pre_gfx hoisting
 * when load_hazard_frag_cdm && whole_attachments && partial_bloom disjoint,
 * and strictly fail closed on every negative hazard. */
static void
test_whole_tile_cdm_hoist_and_negatives(void)
{
   /* Subtest A: Pure whole-tile deferred clear (kind=HK_SYNC_GFX, BeamNG [29])
    * and mixed compute + whole-tile clear/fs2cs (BeamNG [35]) both hoist
    * pre_gfx and split TA||3D while keeping FRG barrier on the clear. */
   for (unsigned mixed = 0; mixed < 2; ++mixed) {
      int main1;
      struct hk_cmd_buffer *cmd = cmd_new();
      struct hk_cs *c1 = node(cmd, true);
      c1->stats.cmds = 1;
      c1->sync.cdm_img_access_cmds = 1;
      c1->sync.cdm_write_img_cmds = 1;
      c1->sync.cdm_write_img_tile_tracked_cmds = 1;
      c1->sync.cdm_write_buf_tracked_cmds = 1;
      hk_sync_va_ranges_init_exact(&c1->sync.cdm_write_buf_ranges);
      CHECK(hk_sync_va_ranges_add(&c1->sync.cdm_write_buf_ranges, 0x300000,
                                  0x301000));

      barrier(cmd, comp, write_access,
              VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | comp |
                 VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
              VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | read_access |
                 VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);

      struct hk_cs *c_clr = node(cmd, true);
      c_clr->sync.kind =
         mixed ? (HK_SYNC_GFX | HK_SYNC_COMPUTE | HK_SYNC_GFX_MEM |
                  HK_SYNC_GFX_INDIRECT)
               : HK_SYNC_GFX;
      c_clr->sync.has_non_indirect_vdm_gfx = true;
      c_clr->sync.has_untracked_gfx_cdm = false;
      c_clr->sync.writes_images = true;
      c_clr->sync.reads_images = mixed != 0;
      c_clr->stats.cmds = mixed ? 2 : 1;
      c_clr->sync.cdm_write_img_cmds = c_clr->stats.cmds;
      c_clr->sync.cdm_write_img_tile_tracked_cmds = c_clr->stats.cmds;
      c_clr->sync.cdm_tracked_write_bloom =
         hk_sync_image_bloom(0x400000) |
         (mixed ? hk_sync_image_bloom(0x880000) : 0);
      /* Storage-image write to non-attachment 0x880000 is partial; whole-tile
       * clear/fs2cs to attachment 0x400000 leaves partial_bloom disjoint. */
      c_clr->sync.cdm_write_img_partial_bloom =
         mixed ? hk_sync_image_bloom(0x880000) : 0;
      c_clr->sync.cdm_write_buf_tracked_cmds = c_clr->stats.cmds;
      hk_sync_va_ranges_init_exact(&c_clr->sync.cdm_write_buf_ranges);
      if (mixed)
         CHECK(hk_sync_va_ranges_add(&c_clr->sync.cdm_write_buf_ranges,
                                     0x700000, 0x701000));

      barrier(cmd,
              VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
                 (mixed ? comp : 0),
              VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
                 (mixed ? write_access : 0),
              VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
                 VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
              VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                 VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
                 VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);

      hk_sync_begin_rendering(cmd, false);
      cmd->state.gfx.render.att_bloom = hk_sync_image_bloom(0x400000);
      cmd->state.gfx.render.sync_atts_exact = true;
      hk_sync_pass_footprint_va(cmd, &main1, 0, 0, 1, 256, 256,
                                (VkRect2D){{0, 0}, {256, 256}}, false, true,
                                true, 0x400000, 0x440000);
      hk_sync_pass_footprints_done(cmd);

      struct hk_cs *c_pg = rzalloc(ctx, struct hk_cs);
      c_pg->type = HK_CS_CDM;
      list_addtail(&c_pg->node, &cmd->control_streams);
      cmd->state.indirect_vdm_recording = true;
      hk_sync_stream_created(cmd, c_pg, &cmd->current_cs.pre_gfx, true);
      cmd->state.indirect_vdm_recording = false;
      cmd->current_cs.pre_gfx = c_pg;
      c_pg->stats.cmds = 1;
      c_pg->sync.indirect_buf_tracked_cmds = 1;
      c_pg->sync.cdm_write_buf_tracked_cmds = 1;
      hk_sync_va_ranges_init_exact(&c_pg->sync.indirect_buf_ranges);
      CHECK(hk_sync_va_ranges_add(&c_pg->sync.indirect_buf_ranges, 0x300000,
                                  0x301000));
      hk_sync_va_ranges_init_exact(&c_pg->sync.cdm_write_buf_ranges);
      hk_sync_note_pass_pre_gfx_wait(cmd, c_pg);

      struct hk_cs *r_main = node(cmd, false);
      cmd->current_cs.pre_gfx = NULL;
      r_main->cr.whole_attachments = true;
      r_main->sync.has_fs = true;
      r_main->stats.cmds = 1;
      r_main->sync.vtx_read_buf_tracked_cmds = 1;
      hk_sync_va_ranges_init_exact(&r_main->sync.vtx_read_buf_ranges);
      CHECK(hk_sync_va_ranges_add(&r_main->sync.vtx_read_buf_ranges, 0x300000,
                                  0x301000));
      hk_sync_vertex_indirect(cmd, r_main);
      hk_sync_end_rendering(cmd, false);

      struct hk_queue *q = queue_new();
      const uint64_t prior_base[HK_SYNC_NUM_SQ] = {
         q->sync.submitted[HK_SYNC_VDM], q->sync.submitted[HK_SYNC_CDM],
      };
      const unsigned n_streams = list_length(&cmd->control_streams);
      struct hk_sync_resolved resolved[8] = {0};
      uint32_t emit_order[8] = {0};
      hk_sync_assign_submit_slots(cmd);
      CHECK(hk_sync_resolve_submit(q, &cmd, 1, false, false, 0, resolved));

      /* Verify pure_indirect_vdm_pre_gfx is NEVER treated as exact-skip by TA. */
      CHECK(!hk_sync_cdm_buf_write_exact(c_pg, c_pg->sync.kind, false));
      CHECK(!hk_sync_cdm_write_img_exact(c_pg, c_pg->sync.kind, false));

      const unsigned hoisted = hk_sync_hoist_pre_gfx_cdms(
         &q->sync, &cmd, 1, prior_base, 1, 3, resolved, n_streams, NULL, false,
         false, false, false, false, emit_order);
      CHECK(hoisted == 1);
      const struct hk_sync_resolved *rr =
         &resolved[r_main->sync.submit_slot];
      CHECK(rr->ta_split);
      CHECK(rr->barrier_ta[cdm] == resolved[c_pg->sync.submit_slot].index);
      CHECK(rr->barrier[cdm] == resolved[c_clr->sync.submit_slot].index);
      CHECK(rr->barrier_ta[cdm] < rr->barrier[cdm]);
   }

   /* Subtest B: Fail-closed negative matrix (and load_hazard_frag_cdm partial
    * attachment write / sub-rect unlock).
    * 0: !load_hazard_frag_cdm -> refuse
    * 1: !whole_attachments (sub-rect render) with load_hazard_frag_cdm -> allow
    * 2: alias_image_render -> refuse
    * 3: partial-tile storage-image write to attachment with load_hazard_frag_cdm -> allow
    * 4: !write_img_exact (cdm_write_img_cmds != stats.cmds) -> refuse
    * 5: VS reads cleared image (vtx_images + vtx_img_bloom overlaps clear) -> refuse
    * 6: has_untracked_gfx_cdm == true -> refuse */
   for (unsigned neg = 0; neg < 7; ++neg) {
      int main1;
      struct hk_cmd_buffer *cmd = cmd_new();
      struct hk_cs *c1 = node(cmd, true);
      c1->stats.cmds = 1;
      c1->sync.cdm_img_access_cmds = 1;
      c1->sync.cdm_write_img_cmds = 1;
      c1->sync.cdm_write_img_tile_tracked_cmds = 1;
      c1->sync.cdm_write_buf_tracked_cmds = 1;
      hk_sync_va_ranges_init_exact(&c1->sync.cdm_write_buf_ranges);
      CHECK(hk_sync_va_ranges_add(&c1->sync.cdm_write_buf_ranges, 0x300000,
                                  0x301000));

      barrier(cmd, comp, write_access,
              VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |
                 VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
              VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT |
                 VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);

      struct hk_cs *c_clr = node(cmd, true);
      c_clr->sync.kind = HK_SYNC_GFX;
      c_clr->sync.has_non_indirect_vdm_gfx = true;
      c_clr->sync.has_untracked_gfx_cdm = (neg == 6);
      c_clr->sync.writes_images = true;
      c_clr->stats.cmds = 1;
      c_clr->sync.cdm_write_img_cmds = (neg == 4) ? 0 : 1;
      c_clr->sync.cdm_write_img_tile_tracked_cmds = 1;
      c_clr->sync.cdm_tracked_write_bloom = hk_sync_image_bloom(0x400000);
      c_clr->sync.cdm_write_img_partial_bloom =
         (neg == 3) ? hk_sync_image_bloom(0x400000) : 0;
      c_clr->sync.cdm_write_buf_tracked_cmds = 1;
      hk_sync_va_ranges_init_exact(&c_clr->sync.cdm_write_buf_ranges);

      barrier(cmd, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
              VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
              VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
                 VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |
                 VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
              VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                 VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
                 VK_ACCESS_2_SHADER_READ_BIT |
                 VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);

      hk_sync_begin_rendering(cmd, false);
      cmd->state.gfx.render.att_bloom = hk_sync_image_bloom(0x400000);
      cmd->state.gfx.render.sync_atts_exact = true;
      hk_sync_pass_footprint_va(cmd, &main1, 0, 0, 1, 256, 256,
                                (VkRect2D){{0, 0}, {256, 256}}, false, true,
                                true, 0x400000, 0x440000);
      hk_sync_pass_footprints_done(cmd);

      struct hk_cs *c_pg = rzalloc(ctx, struct hk_cs);
      c_pg->type = HK_CS_CDM;
      list_addtail(&c_pg->node, &cmd->control_streams);
      cmd->state.indirect_vdm_recording = true;
      hk_sync_stream_created(cmd, c_pg, &cmd->current_cs.pre_gfx, true);
      cmd->state.indirect_vdm_recording = false;
      cmd->current_cs.pre_gfx = c_pg;
      c_pg->stats.cmds = 1;
      c_pg->sync.indirect_buf_tracked_cmds = 1;
      c_pg->sync.cdm_write_buf_tracked_cmds = 1;
      hk_sync_va_ranges_init_exact(&c_pg->sync.indirect_buf_ranges);
      CHECK(hk_sync_va_ranges_add(&c_pg->sync.indirect_buf_ranges, 0x300000,
                                  0x301000));
      hk_sync_va_ranges_init_exact(&c_pg->sync.cdm_write_buf_ranges);
      hk_sync_note_pass_pre_gfx_wait(cmd, c_pg);

      struct hk_cs *r_main = node(cmd, false);
      cmd->current_cs.pre_gfx = NULL;
      r_main->cr.whole_attachments = (neg != 1);
      r_main->sync.alias_image_render = (neg == 2);
      r_main->sync.has_fs = true;
      r_main->stats.cmds = 1;
      r_main->sync.vtx_read_buf_tracked_cmds = 1;
      hk_sync_va_ranges_init_exact(&r_main->sync.vtx_read_buf_ranges);
      CHECK(hk_sync_va_ranges_add(&r_main->sync.vtx_read_buf_ranges, 0x300000,
                                  0x301000));
      if (neg == 5) {
         r_main->sync.vtx_images = true;
         r_main->sync.vtx_img_unsafe = false;
         r_main->sync.vtx_img_bloom = hk_sync_image_bloom(0x400000);
      }
      hk_sync_vertex_indirect(cmd, r_main);
      hk_sync_end_rendering(cmd, false);

      struct hk_queue *q = queue_new();
      if (neg == 0)
         q->sync.load_hazard_frag_cdm = false;
      const uint64_t prior_base[HK_SYNC_NUM_SQ] = {
         q->sync.submitted[HK_SYNC_VDM], q->sync.submitted[HK_SYNC_CDM],
      };
      const unsigned n_streams = list_length(&cmd->control_streams);
      struct hk_sync_resolved resolved[8] = {0};
      uint32_t emit_order[8] = {0};
      hk_sync_assign_submit_slots(cmd);
      CHECK(hk_sync_resolve_submit(q, &cmd, 1, false, false, 0, resolved));

      const unsigned hoisted = hk_sync_hoist_pre_gfx_cdms(
         &q->sync, &cmd, 1, prior_base, 1, 3, resolved, n_streams, NULL, false,
         false, false, false, false, emit_order);
      if (neg == 1 || neg == 3) {
         CHECK(hoisted == 1);
         const struct hk_sync_resolved *rr =
            &resolved[r_main->sync.submit_slot];
         CHECK(rr->ta_split);
         CHECK(rr->barrier_ta[cdm] == resolved[c_pg->sync.submit_slot].index);
         CHECK(rr->barrier[cdm] == resolved[c_clr->sync.submit_slot].index);
         CHECK(rr->barrier_ta[cdm] < rr->barrier[cdm]);
      } else {
         CHECK(hoisted == 0);
      }
   }

   /* Subtest C: hk_sync_note_cdm_image_write_end_ex + flushed_fill preserves
    * whole-tile deferred clear tracking; merging pre_gfx into compute sets
    * has_untracked_gfx_cdm while keeping has_non_indirect_vdm_gfx false. */
   {
      struct hk_cmd_buffer *cmd = cmd_new();
      struct hk_image img_a = {0};
      img_a.vk.base.type = VK_OBJECT_TYPE_IMAGE;
      img_a.vk.image_type = VK_IMAGE_TYPE_2D;
      img_a.vk.tiling = VK_IMAGE_TILING_OPTIMAL;
      img_a.plane_count = 1;
      img_a.planes[0].addr = 0x610000;

      const struct list_head *before = cmd->control_streams.prev;
      cmd->state.deferred_clear_flushing = true;
      cmd->sync.kind_override = HK_SYNC_GFX;
      struct hk_cs *cs = rzalloc(ctx, struct hk_cs);
      cs->type = HK_CS_CDM;
      list_addtail(&cs->node, &cmd->control_streams);
      cmd->current_cs.cs = cs;
      hk_sync_stream_created(cmd, cs, &cmd->current_cs.cs, true);
      CHECK(!cs->sync.has_untracked_gfx_cdm);
      CHECK(!cs->sync.reads_images && cs->sync.writes_images);

      struct hk_sync_cdm_write_scope scope;
      hk_sync_note_cdm_image_write_begin(cmd, &scope);
      cs->stats.cmds += 1;
      hk_sync_note_cdm_image_write_end_ex(cmd, &scope, &img_a, true, true,
                                          true);
      hk_sync_flushed_fill_subresource(cmd, before, &img_a.vk, 0, 0, 256, 256);
      cmd->sync.kind_override = 0;
      cmd->state.deferred_clear_flushing = false;

      CHECK(!cs->sync.has_untracked_gfx_cdm);
      CHECK(cs->sync.cdm_write_img_cmds == 1);
      CHECK(cs->sync.cdm_write_img_tile_tracked_cmds == 1);
      CHECK(cs->sync.cdm_write_img_partial_bloom == 0);
      CHECK(cs->sync.cdm_tracked_write_bloom == hk_sync_image_bloom(0x610000));
      CHECK(cs->sync.cdm_write_buf_tracked_cmds == 1);
      CHECK(hk_sync_cdm_buf_write_exact(cs, cs->sync.kind, false));
      CHECK(hk_sync_cdm_write_img_exact(cs, cs->sync.kind, false));

      /* Merging indirect_vdm_pre_gfx into a compute stream sets
       * has_untracked_gfx_cdm = true while preserving !has_non_indirect_vdm_gfx. */
      struct hk_cs *comp_cs = node(cmd, true);
      comp_cs->stats.cmds = 1;
      comp_cs->sync.cdm_write_img_cmds = 1;
      comp_cs->sync.cdm_write_img_tile_tracked_cmds = 1;
      comp_cs->sync.cdm_write_buf_tracked_cmds = 1;
      comp_cs->sync.cdm_img_access_cmds = 1;
      struct hk_cs *pre_cs = node(cmd, true);
      pre_cs->sync.kind = HK_SYNC_GFX | HK_SYNC_GFX_INDIRECT;
      pre_cs->sync.indirect_vdm_pre_gfx = true;
      pre_cs->stats.cmds = 1;
      pre_cs->sync.cdm_write_img_cmds = 1;
      pre_cs->sync.cdm_write_img_tile_tracked_cmds = 1;
      pre_cs->sync.cdm_write_buf_tracked_cmds = 1;
      pre_cs->sync.cdm_img_access_cmds = 1;
      hk_sync_merge(cmd, comp_cs, pre_cs);
      comp_cs->stats.cmds += pre_cs->stats.cmds;
      CHECK(!comp_cs->sync.indirect_vdm_pre_gfx);
      CHECK(!comp_cs->sync.has_non_indirect_vdm_gfx);
      CHECK(comp_cs->sync.has_untracked_gfx_cdm);
      CHECK(!hk_sync_cdm_buf_write_exact(comp_cs, comp_cs->sync.kind, false));
      CHECK(hk_sync_cdm_buf_write_exact_for_ta_demote(comp_cs,
                                                      comp_cs->sync.kind,
                                                      false));
   }

   /* Subtest D: Contiguous multi-pre_cs hoisting (xcb=2 packed render with
    * two uncoalesced indirect_vdm_pre_gfx streams P0 + P1) hoists BOTH P0 and
    * P1 together ahead of C_clr, setting R barrier_ta[CDM] = min_t + 1.
    * Negative: if P0 is non-hoistable (has_untracked_gfx_cdm / !indirect),
    * hoisted == 0 (fail-closed: P1 MUST NOT jump over P0). */
   for (unsigned neg_p0 = 0; neg_p0 < 2; ++neg_p0) {
      int main1;
      struct hk_cmd_buffer *cb_prep = cmd_new();
      struct hk_cs *c1 = node(cb_prep, true);
      c1->stats.cmds = 1;
      c1->sync.cdm_img_access_cmds = 1;
      c1->sync.cdm_write_img_cmds = 1;
      c1->sync.cdm_write_img_tile_tracked_cmds = 1;
      c1->sync.cdm_write_buf_tracked_cmds = 1;
      hk_sync_va_ranges_init_exact(&c1->sync.cdm_write_buf_ranges);
      CHECK(hk_sync_va_ranges_add(&c1->sync.cdm_write_buf_ranges, 0x300000,
                                  0x301000));

      barrier(cb_prep, comp, write_access,
              VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | comp,
              VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | read_access);

      struct hk_cs *c_clr = node(cb_prep, true);
      c_clr->sync.kind = HK_SYNC_GFX;
      c_clr->sync.has_non_indirect_vdm_gfx = true;
      c_clr->sync.has_untracked_gfx_cdm = false;
      c_clr->sync.writes_images = true;
      c_clr->stats.cmds = 1;
      c_clr->sync.cdm_write_img_cmds = 1;
      c_clr->sync.cdm_write_img_tile_tracked_cmds = 1;
      c_clr->sync.cdm_tracked_write_bloom = hk_sync_image_bloom(0x400000);
      c_clr->sync.cdm_write_img_partial_bloom = 0;
      c_clr->sync.cdm_write_buf_tracked_cmds = 1;
      hk_sync_va_ranges_init_exact(&c_clr->sync.cdm_write_buf_ranges);

      barrier(cb_prep, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
              VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
              VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
                 VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
              VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                 VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
                 VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);

      struct hk_cmd_buffer *cb_pack = cmd_new();
      hk_sync_begin_rendering(cb_pack, false);
      cb_pack->state.gfx.render.att_bloom = hk_sync_image_bloom(0x400000);
      cb_pack->state.gfx.render.sync_atts_exact = true;
      hk_sync_pass_footprint_va(cb_pack, &main1, 0, 0, 1, 256, 256,
                                (VkRect2D){{0, 0}, {256, 256}}, false, true,
                                true, 0x400000, 0x440000);
      hk_sync_pass_footprints_done(cb_pack);

      struct hk_cs *p0 = node(cb_pack, true);
      p0->sync.kind = HK_SYNC_GFX | HK_SYNC_GFX_INDIRECT;
      p0->stats.cmds = 1;
      p0->sync.indirect_vdm_pre_gfx = !neg_p0;
      p0->sync.has_untracked_gfx_cdm = (neg_p0 != 0);
      p0->sync.pre_gfx_no_img_sync = !neg_p0;
      p0->sync.indirect_buf_tracked_cmds = 1;
      p0->sync.cdm_write_buf_tracked_cmds = 1;
      hk_sync_va_ranges_init_exact(&p0->sync.indirect_buf_ranges);
      CHECK(hk_sync_va_ranges_add(&p0->sync.indirect_buf_ranges, 0x300000,
                                  0x301000));
      hk_sync_va_ranges_init_exact(&p0->sync.cdm_write_buf_ranges);
      p0->sync.dep[cdm].prior = HK_SYNC_COMPUTE | HK_SYNC_GFX;
      p0->sync.dep_ta[cdm].prior = HK_SYNC_COMPUTE | HK_SYNC_GFX;

      struct hk_cs *p1 = node(cb_pack, true);
      p1->sync.kind = HK_SYNC_GFX | HK_SYNC_GFX_INDIRECT;
      p1->stats.cmds = 1;
      p1->sync.indirect_vdm_pre_gfx = true;
      p1->sync.pre_gfx_no_img_sync = true;
      p1->sync.indirect_buf_tracked_cmds = 1;
      p1->sync.cdm_write_buf_tracked_cmds = 1;
      hk_sync_va_ranges_init_exact(&p1->sync.indirect_buf_ranges);
      CHECK(hk_sync_va_ranges_add(&p1->sync.indirect_buf_ranges, 0x300000,
                                  0x301000));
      hk_sync_va_ranges_init_exact(&p1->sync.cdm_write_buf_ranges);
      p1->sync.dep[cdm].prior = HK_SYNC_COMPUTE | HK_SYNC_GFX;
      p1->sync.dep_ta[cdm].prior = HK_SYNC_COMPUTE | HK_SYNC_GFX;
      p1->sync.dep[cdm].cut = NULL;
      p1->sync.dep_ta[cdm].cut = NULL;
      hk_sync_note_pass_pre_gfx_wait(cb_pack, p1);

      struct hk_cs *r_main = node(cb_pack, false);
      r_main->render_pack_members = 2;
      r_main->cr.whole_attachments = true;
      r_main->sync.has_fs = true;
      r_main->stats.cmds = 2;
      r_main->sync.vtx_read_buf_tracked_cmds = 2;
      hk_sync_va_ranges_init_exact(&r_main->sync.vtx_read_buf_ranges);
      CHECK(hk_sync_va_ranges_add(&r_main->sync.vtx_read_buf_ranges, 0x300000,
                                  0x301000));
      hk_sync_vertex_indirect(cb_pack, r_main);
      hk_sync_end_rendering(cb_pack, false);

      struct hk_cmd_buffer *cbs[2] = {cb_prep, cb_pack};
      struct hk_queue *q = queue_new();
      const uint64_t prior_base[HK_SYNC_NUM_SQ] = {
         q->sync.submitted[HK_SYNC_VDM], q->sync.submitted[HK_SYNC_CDM],
      };
      const unsigned n_streams =
         list_length(&cb_prep->control_streams) +
         list_length(&cb_pack->control_streams);
      struct hk_sync_resolved resolved[8] = {0};
      uint32_t emit_order[8] = {0};
      hk_sync_assign_submit_slots(cb_prep);
      hk_sync_assign_submit_slots(cb_pack);
      const unsigned off_pack = list_length(&cb_prep->control_streams);
      CHECK(hk_sync_resolve_submit(q, cbs, 2, false, false, 0, resolved));

      const unsigned hoisted = hk_sync_hoist_pre_gfx_cdms(
         &q->sync, cbs, 2, prior_base, 1, 4, resolved, n_streams, NULL, false,
         false, false, false, false, emit_order);
      if (neg_p0) {
         CHECK(hoisted == 0);
      } else {
         CHECK(hoisted == 2);
         const unsigned p0_slot = off_pack + p0->sync.submit_slot;
         const unsigned p1_slot = off_pack + p1->sync.submit_slot;
         const unsigned r_slot = off_pack + r_main->sync.submit_slot;
         const unsigned clr_slot = c_clr->sync.submit_slot;
         CHECK(resolved[p0_slot].index == 2);
         CHECK(resolved[p1_slot].index == 3);
         CHECK(resolved[clr_slot].index == 4);
         CHECK(resolved[r_slot].ta_split);
         CHECK(resolved[r_slot].barrier_ta[cdm] == 3);
         CHECK(resolved[r_slot].barrier[cdm] == 4);
         CHECK(emit_order[1] == p0_slot && emit_order[2] == p1_slot &&
               emit_order[3] == clr_slot);
      }
   }
}

/* V3 TA||3D unlock & fail-closed negative suite covering all 6 fixes:
 *  1/6. 64-bit Set-0 SSBO masks (b32/b37/b38/b57/b63 + b64 fail-closed) on
 *       non-UAB & UAB paths, unlocking C6/C8/C10 2K shadow-cull TA-demote.
 *  2.   load_hazard_frag_cdm storage-image attachment writes (partial_bloom,
 *       !whole_attachments) unlock TA skip while keeping FRG >= C, and fail
 *       closed when !load_hazard_frag_cdm / alias_image_render / !exact / VS RAW.
 *  3.   Tracked pre_seq != 0 GFX CDM (deferred clear / decomp) passes exact
 *       checks and preserves !has_untracked_gfx_cdm on merge, while special
 *       pre_gfx (indirect_vdm_pre_gfx / robust_index_pre_gfx) still poisons.
 *  4.   Steady-frame cross-frame unretired V_prev (writes_memory=true) covered
 *       by C_early's full_vdm_wait unlocks R_mid1/R_mid2 ta_compute_images +
 *       C_pg pre_gfx hoist; fails closed when C_early lacks full_vdm_wait
 *       (neither 0 nor TA-only vdm_wait covers V_prev under out-of-order
 *       COMPUTE_EXACT_PRIOR).
 *  5.   vtx_images && vtx_img_unsafe skips/hoists past buffer-only CDM
 *       (write_img_exact && write_img_bloom == 0), fails closed if bloom != 0. */
static void
test_ta3d_v3_unlock_and_negatives(void)
{
   /* Subtest 1 (Fixes 1 & 6): 65-binding Set-0 SSBO mask filtering (b32..b63
    * exact, b64 fail-closed) on both non-UAB and UAB descriptor sets. */
   for (unsigned use_uab = 0; use_uab < 2; ++use_uab) {
      const unsigned nb = 65;
      struct hk_descriptor_set_layout *layout = rzalloc_size(
         ctx, sizeof(*layout) + nb * sizeof(layout->binding[0]));
      layout->descriptor_generation = AGX_DESCRIPTOR_GENERATION_9;
      layout->binding_count = nb;
      const VkDescriptorBindingFlags bflags =
         use_uab ? VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT : 0;
      for (unsigned b = 0; b < nb; ++b) {
         layout->binding[b] = (struct hk_descriptor_set_binding_layout){
            .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .flags = bflags,
            .stage_flags = VK_SHADER_STAGE_COMPUTE_BIT |
                           VK_SHADER_STAGE_FRAGMENT_BIT |
                           VK_SHADER_STAGE_VERTEX_BIT,
            .array_size = 1,
            .offset = b * 64,
            .stride = sizeof(struct hk_storage_buffer_address),
         };
      }

      uint8_t *mem = rzalloc_size(ctx, nb * 64);
      const unsigned active_b[] = {32, 37, 38, 57, 63, 64};
      for (unsigned i = 0; i < ARRAY_SIZE(active_b); ++i) {
         const unsigned b = active_b[i];
         const struct hk_storage_buffer_address s = {
            .base = {.base_addr = 0x1000000u + b * 0x10000u, .size = 0x1000u},
            .size64 = 0x1000u,
         };
         memcpy(mem + b * 64, &s, sizeof(s));
      }

      struct hk_descriptor_set set = {
         .layout = layout,
         .mapped_ptr = mem,
         .size = nb * 64,
         .alloc_id = 300 + use_uab,
         .buf_update_gen = 1,
      };
      struct hk_descriptor_state desc = {
         .bound_sets_mask = BITFIELD_BIT(0),
         .sets = {[0] = &set},
      };

      /* mode 0: FS reads b57 (b38 bound unread), CS writes b32|b37|b63 -> TA demote.
       * mode 1: CS writes b57 -> WAR conflict -> full serialize.
       * mode 2: CS mask UINT64_MAX (from b64) -> fail-closed full serialize. */
      for (unsigned mode = 0; mode < 3; ++mode) {
         int img;
         struct hk_cmd_buffer *cmd = cmd_new();
         struct hk_cs *r = render(cmd, &img, 0x400000, true);
         r->stats.cmds = 1;
         r->sync.fs_read_buf_tracked_cmds = 1;
         hk_sync_va_ranges_init_exact(&r->sync.fs_read_buf_ranges);
         CHECK(hk_sync_note_desc_buf_ranges(
            cmd, &desc, VK_SHADER_STAGE_FRAGMENT_BIT, 0, BITFIELD_BIT(0),
            BITFIELD64_BIT(57), &r->sync.fs_read_buf_ranges,
            &r->sync.fs_uab_buf_sets));

         barrier(cmd, fs, read_access, comp, write_access);
         struct hk_cs *c = node(cmd, true);
         c->sync.kind = HK_SYNC_COMPUTE | HK_SYNC_XFER | HK_SYNC_GFX_MEM;
         c->stats.cmds = 1;
         c->sync.cdm_img_access_cmds = 1;
         c->sync.cdm_write_img_cmds = 1;
         c->sync.cdm_write_buf_tracked_cmds = 1;
         hk_sync_va_ranges_init_exact(&c->sync.cdm_write_buf_ranges);
         const uint64_t wr_mask =
            mode == 0 ? (BITFIELD64_BIT(32) | BITFIELD64_BIT(37) |
                         BITFIELD64_BIT(63))
            : mode == 1 ? (BITFIELD64_BIT(32) | BITFIELD64_BIT(57))
                        : UINT64_MAX;
         CHECK(hk_sync_note_desc_buf_ranges(
            cmd, &desc, VK_SHADER_STAGE_COMPUTE_BIT, 0, BITFIELD_BIT(0),
            wr_mask, &c->sync.cdm_write_buf_ranges,
            &c->sync.cdm_write_uab_buf_sets));

         struct hk_queue *q = queue_new();
         submit(q, cmd);
         CHECK(c->sync.resolved.barrier_ta[vdm] == 1);
         CHECK(c->sync.resolved.barrier[vdm] == (mode == 0 ? none : 1));
         CHECK(c->sync.resolved.ta_split == (mode == 0));
      }

      /* UAB cache must key on full 64-bit ssbo_binding_mask (high bits). */
      if (use_uab) {
         struct hk_sync_uab_buf_cache cache = {0};
         struct hk_sync_deferred_buf_sets d32 = {0}, d57 = {0}, d64 = {0};
         CHECK(hk_sync_deferred_buf_sets_add(
            &d32, &set, set.alloc_id, VK_SHADER_STAGE_COMPUTE_BIT,
            HK_SYNC_BUF_KIND_SSBO, BITFIELD64_BIT(32)));
         CHECK(hk_sync_deferred_buf_sets_add(
            &d57, &set, set.alloc_id, VK_SHADER_STAGE_COMPUTE_BIT,
            HK_SYNC_BUF_KIND_SSBO, BITFIELD64_BIT(57)));
         CHECK(hk_sync_deferred_buf_sets_add(
            &d64, &set, set.alloc_id, VK_SHADER_STAGE_COMPUTE_BIT,
            HK_SYNC_BUF_KIND_SSBO, UINT64_MAX));
         struct hk_sync_va_ranges base, s32, s57, s64;
         hk_sync_va_ranges_init_exact(&base);
         const struct hk_sync_va_ranges *r32 =
            hk_sync_resolve_cs_buf_ranges(&cache, &base, &d32, &s32);
         const struct hk_sync_va_ranges *r57 =
            hk_sync_resolve_cs_buf_ranges(&cache, &base, &d57, &s57);
         const struct hk_sync_va_ranges *r64 =
            hk_sync_resolve_cs_buf_ranges(&cache, &base, &d64, &s64);
         CHECK(r32 && r32->count == 1 && r32->r[0].lo == 0x1000000u + 32 * 0x10000u);
         CHECK(r57 && r57->count == 1 && r57->r[0].lo == 0x1000000u + 57 * 0x10000u);
         CHECK(r64 && r64->count == 6);
      }
   }

   /* Subtest 2 (Fix 2): ta_compute_images() skips partial-tile storage-image
    * attachment write under load_hazard_frag_cdm (even with !whole_attachments),
    * keeping FRG >= C, and fails closed on every negative trigger. */
   for (unsigned mode = 0; mode < 5; ++mode) {
      /* mode 0: positive (load_hazard_frag_cdm=true, partial_bloom=rt0, !whole_att)
       * mode 1: negative (!load_hazard_frag_cdm)
       * mode 2: negative (alias_image_render=true)
       * mode 3: negative (!write_img_exact: cdm_write_img_cmds=0)
       * mode 4: negative (VS reads rt0: vtx_images + vtx_img_bloom overlaps rt0) */
      int rt0;
      struct hk_cmd_buffer *cmd = cmd_new();
      struct hk_cs *c_pre = node(cmd, true);
      c_pre->sync.kind = HK_SYNC_COMPUTE | HK_SYNC_GFX_MEM;
      c_pre->sync.writes_images = true;
      c_pre->stats.cmds = 1;
      c_pre->sync.cdm_img_access_cmds = 1;
      c_pre->sync.cdm_write_img_cmds = (mode == 3) ? 0 : 1;
      c_pre->sync.cdm_write_img_tile_tracked_cmds = 1;
      c_pre->sync.cdm_tracked_write_bloom = hk_sync_image_bloom(0x400000);
      c_pre->sync.cdm_write_img_partial_bloom = hk_sync_image_bloom(0x400000);
      c_pre->sync.cdm_write_buf_tracked_cmds = 1;
      hk_sync_va_ranges_init_exact(&c_pre->sync.cdm_write_buf_ranges);
      CHECK(hk_sync_va_ranges_add(&c_pre->sync.cdm_write_buf_ranges, 0x700000,
                                  0x701000));

      barrier(cmd, comp, write_access,
              VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT | vs,
              VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                 VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | read_access);

      struct hk_cs *r_mid = render(cmd, &rt0, 0x400000, true);
      hk_sync_vertex_mem(cmd, r_mid);
      r_mid->cr.whole_attachments = false;
      r_mid->sync.alias_image_render = (mode == 2);
      r_mid->stats.cmds = 1;
      r_mid->sync.vtx_read_buf_tracked_cmds = 1;
      hk_sync_va_ranges_init_exact(&r_mid->sync.vtx_read_buf_ranges);
      CHECK(hk_sync_va_ranges_add(&r_mid->sync.vtx_read_buf_ranges, 0x300000,
                                  0x301000));
      if (mode == 4) {
         r_mid->sync.vtx_images = true;
         r_mid->sync.vtx_img_unsafe = false;
         r_mid->sync.vtx_img_bloom = hk_sync_image_bloom(0x400000);
      }

      struct hk_queue *q = queue_new();
      if (mode == 1)
         q->sync.load_hazard_frag_cdm = false;
      submit(q, cmd);
      CHECK(r_mid->sync.resolved.barrier[cdm] == 1);
      if (mode == 0) {
         CHECK(r_mid->sync.resolved.ta_split);
         CHECK(r_mid->sync.resolved.barrier_ta[cdm] == none);
      } else {
         CHECK(!r_mid->sync.resolved.ta_split);
         CHECK(r_mid->sync.resolved.barrier_ta[cdm] == 1);
      }
   }

   /* Subtest 3 (Fix 3): Tracked pre_seq != 0 GFX CDM passes exact checks and
    * preserves !has_untracked_gfx_cdm on merge; robust_index_pre_gfx still
    * sets has_untracked_gfx_cdm when merged into compute. */
   {
      struct hk_cmd_buffer *cmd = cmd_new();
      struct hk_cs *c_dc = node(cmd, true);
      c_dc->sync.kind = HK_SYNC_GFX | HK_SYNC_COMPUTE | HK_SYNC_GFX_MEM;
      c_dc->sync.pre_seq = 1;
      c_dc->sync.has_non_indirect_vdm_gfx = true;
      c_dc->sync.has_untracked_gfx_cdm = false;
      c_dc->sync.writes_images = true;
      c_dc->stats.cmds = 1;
      c_dc->sync.cdm_write_img_cmds = 1;
      c_dc->sync.cdm_write_img_tile_tracked_cmds = 1;
      c_dc->sync.cdm_tracked_write_bloom = hk_sync_image_bloom(0x400000);
      c_dc->sync.cdm_write_buf_tracked_cmds = 1;
      hk_sync_va_ranges_init_exact(&c_dc->sync.cdm_write_buf_ranges);

      CHECK(hk_sync_cdm_buf_write_exact(c_dc, c_dc->sync.kind, false));
      CHECK(hk_sync_cdm_write_img_exact(c_dc, c_dc->sync.kind, false));

      struct hk_cs *c_comp = node(cmd, true);
      c_comp->sync.kind = HK_SYNC_COMPUTE | HK_SYNC_GFX_MEM;
      c_comp->stats.cmds = 1;
      c_comp->sync.cdm_write_img_cmds = 1;
      c_comp->sync.cdm_write_img_tile_tracked_cmds = 1;
      c_comp->sync.cdm_tracked_write_bloom = hk_sync_image_bloom(0x410000);
      c_comp->sync.cdm_write_buf_tracked_cmds = 1;
      hk_sync_va_ranges_init_exact(&c_comp->sync.cdm_write_buf_ranges);
      hk_sync_merge(cmd, c_comp, c_dc);
      c_comp->stats.cmds += c_dc->stats.cmds;
      CHECK(!c_comp->sync.has_untracked_gfx_cdm);
      CHECK(hk_sync_cdm_buf_write_exact(c_comp, c_comp->sync.kind, false));
      CHECK(hk_sync_cdm_write_img_exact(c_comp, c_comp->sync.kind, false));

      struct hk_cs *c_rob = node(cmd, true);
      c_rob->sync.kind = HK_SYNC_GFX;
      c_rob->sync.robust_index_pre_gfx = true;
      c_rob->stats.cmds = 1;
      c_rob->sync.cdm_write_img_cmds = 1;
      c_rob->sync.cdm_write_img_tile_tracked_cmds = 1;
      c_rob->sync.cdm_write_buf_tracked_cmds = 1;
      hk_sync_va_ranges_init_exact(&c_rob->sync.cdm_write_buf_ranges);
      hk_sync_merge(cmd, c_comp, c_rob);
      c_comp->stats.cmds += c_rob->stats.cmds;
      CHECK(c_comp->sync.has_untracked_gfx_cdm);
      CHECK(!hk_sync_cdm_buf_write_exact(c_comp, c_comp->sync.kind, false));
      CHECK(!hk_sync_cdm_write_img_exact(c_comp, c_comp->sync.kind, false));
   }

   /* Subtest 4 (Fix 4): Steady-frame cross-frame unretired V_prev
    * (writes_memory=true) covered by C_early's full_vdm_wait unlocks BOTH
    * ta_compute_images() (R_mid1/R_mid2) AND hk_sync_hoist_pre_gfx_cdms()
    * (C_pg ahead of C_pre/C_mid). Fails closed when C_early lacks
    * full_vdm_wait (mode 1: no VDM wait; mode 2: TA-only VDM wait). */
   for (unsigned mode = 0; mode < 3; ++mode) {
      int prev_img, clean_img, rt0;
      struct hk_queue *q = queue_new();

      /* Submit 1 (Frame N-1): unretired V_prev with writes_memory = true. */
      struct hk_cmd_buffer *cb_prev = cmd_new();
      struct hk_cs *v_prev = render(cb_prev, &prev_img, 0x100000, true);
      v_prev->sync.kind |= HK_SYNC_GFX_MEM;
      submit(q, cb_prev);
      CHECK(q->sync.submitted[vdm] == 1 && q->sync.retired_ord[vdm] == 0);

      /* Submit 2 (Frame N): MainFwd steady-frame chain. */
      struct hk_cmd_buffer *cmd = cmd_new();
      if (mode == 0) {
         /* Positive: C_early has full VDM wait covering V_prev. */
         barrier(cmd, fs, write_access, comp, read_access);
      } else if (mode == 2) {
         /* Negative: C_early gets ONLY TA-only VDM wait on V_clean, leaving
          * full_vdm_wait == 0 so V_prev is NOT covered by C_early. */
         struct hk_cs *v_clean = render(cmd, &clean_img, 0x200000, true);
         v_clean->stats.cmds = 1;
         v_clean->sync.fs_read_buf_tracked_cmds = 1;
         hk_sync_va_ranges_init_exact(&v_clean->sync.fs_read_buf_ranges);
         CHECK(hk_sync_va_ranges_add(&v_clean->sync.fs_read_buf_ranges,
                                     0x900000, 0x901000));
         barrier(cmd, vs, read_access, comp, write_access);
      }

      struct hk_cs *c_early = node(cmd, true);
      c_early->stats.cmds = 1;
      c_early->sync.cdm_img_access_cmds = 1;
      c_early->sync.cdm_write_img_cmds = 1;
      c_early->sync.cdm_write_img_tile_tracked_cmds = 1;
      c_early->sync.cdm_write_buf_tracked_cmds = 1;
      hk_sync_va_ranges_init_exact(&c_early->sync.cdm_write_buf_ranges);
      CHECK(hk_sync_va_ranges_add(&c_early->sync.cdm_write_buf_ranges,
                                  0x300000, 0x301000));

      barrier(cmd, comp, write_access,
              comp | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
              read_access | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);
      if (mode != 0) {
         /* C_pre waits on V_prev directly while C_early did NOT (keep
          * DRAW_INDIRECT out so C_pg/R_main do not inherit V_prev directly). */
         barrier(cmd, fs, write_access, comp, read_access);
      }

      struct hk_cs *c_pre = node(cmd, true);
      c_pre->sync.kind = HK_SYNC_COMPUTE | HK_SYNC_GFX | HK_SYNC_GFX_MEM;
      c_pre->sync.pre_seq = 1;
      c_pre->sync.has_non_indirect_vdm_gfx = true;
      c_pre->sync.has_untracked_gfx_cdm = false;
      c_pre->sync.writes_images = true;
      c_pre->stats.cmds = 1;
      c_pre->sync.cdm_write_img_cmds = 1;
      c_pre->sync.cdm_write_img_tile_tracked_cmds = 1;
      c_pre->sync.cdm_tracked_write_bloom = hk_sync_image_bloom(0x400000);
      c_pre->sync.cdm_write_img_partial_bloom = hk_sync_image_bloom(0x400000);
      c_pre->sync.cdm_write_buf_tracked_cmds = 1;
      hk_sync_va_ranges_init_exact(&c_pre->sync.cdm_write_buf_ranges);
      CHECK(hk_sync_va_ranges_add(&c_pre->sync.cdm_write_buf_ranges, 0x700000,
                                  0x701000));

      barrier(cmd, comp | VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
              write_access | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
              VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT | vs,
              VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                 VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | read_access);

      struct hk_cs *r_mid1 = render(cmd, &rt0, 0x400000, true);
      hk_sync_vertex_mem(cmd, r_mid1);
      r_mid1->stats.cmds = 1;
      r_mid1->sync.vtx_read_buf_tracked_cmds = 1;
      hk_sync_va_ranges_init_exact(&r_mid1->sync.vtx_read_buf_ranges);
      CHECK(hk_sync_va_ranges_add(&r_mid1->sync.vtx_read_buf_ranges, 0x300000,
                                  0x301000));

      barrier(cmd, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
              VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, comp,
              read_access | write_access);

      struct hk_cs *c_mid = node(cmd, true);
      c_mid->sync.kind = HK_SYNC_COMPUTE | HK_SYNC_GFX_MEM;
      c_mid->sync.writes_images = true;
      c_mid->stats.cmds = 1;
      c_mid->sync.cdm_write_img_cmds = 1;
      c_mid->sync.cdm_write_img_tile_tracked_cmds = 1;
      c_mid->sync.cdm_tracked_write_bloom = hk_sync_image_bloom(0x400000);
      c_mid->sync.cdm_write_img_partial_bloom = hk_sync_image_bloom(0x400000);
      c_mid->sync.cdm_write_buf_tracked_cmds = 1;
      hk_sync_va_ranges_init_exact(&c_mid->sync.cdm_write_buf_ranges);
      CHECK(hk_sync_va_ranges_add(&c_mid->sync.cdm_write_buf_ranges, 0x710000,
                                  0x711000));

      barrier(cmd, comp, write_access,
              VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT | vs,
              VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                 VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | read_access);

      struct hk_cs *r_mid2 = render(cmd, &rt0, 0x400000, true);
      hk_sync_vertex_mem(cmd, r_mid2);
      r_mid2->stats.cmds = 1;
      r_mid2->sync.vtx_read_buf_tracked_cmds = 1;
      hk_sync_va_ranges_init_exact(&r_mid2->sync.vtx_read_buf_ranges);
      CHECK(hk_sync_va_ranges_add(&r_mid2->sync.vtx_read_buf_ranges, 0x300000,
                                  0x301000));

      barrier(cmd, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT | comp,
              VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | write_access,
              VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT | vs,
              VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                 VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | read_access);

      hk_sync_begin_rendering(cmd, false);
      cmd->state.gfx.render.att_bloom = hk_sync_image_bloom(0x400000);
      cmd->state.gfx.render.sync_atts_exact = true;
      hk_sync_pass_footprint_va(cmd, &rt0, 0, 0, 1, 256, 256,
                                (VkRect2D){{0, 0}, {256, 256}}, false, true,
                                true, 0x400000, 0x440000);
      hk_sync_pass_footprints_done(cmd);

      struct hk_cs *c_pg = rzalloc(ctx, struct hk_cs);
      c_pg->type = HK_CS_CDM;
      list_addtail(&c_pg->node, &cmd->control_streams);
      cmd->state.indirect_vdm_recording = true;
      hk_sync_stream_created(cmd, c_pg, &cmd->current_cs.pre_gfx, true);
      cmd->state.indirect_vdm_recording = false;
      cmd->current_cs.pre_gfx = c_pg;
      c_pg->stats.cmds = 1;
      c_pg->sync.indirect_buf_tracked_cmds = 1;
      c_pg->sync.cdm_write_buf_tracked_cmds = 1;
      hk_sync_va_ranges_init_exact(&c_pg->sync.indirect_buf_ranges);
      CHECK(hk_sync_va_ranges_add(&c_pg->sync.indirect_buf_ranges, 0x300000,
                                  0x301000));
      hk_sync_va_ranges_init_exact(&c_pg->sync.cdm_write_buf_ranges);
      hk_sync_note_pass_pre_gfx_wait(cmd, c_pg);

      struct hk_cs *r_main = node(cmd, false);
      cmd->current_cs.pre_gfx = NULL;
      r_main->cr.whole_attachments = true;
      r_main->sync.has_fs = true;
      r_main->stats.cmds = 1;
      r_main->sync.vtx_read_buf_tracked_cmds = 1;
      hk_sync_va_ranges_init_exact(&r_main->sync.vtx_read_buf_ranges);
      CHECK(hk_sync_va_ranges_add(&r_main->sync.vtx_read_buf_ranges, 0x300000,
                                  0x301000));
      hk_sync_vertex_indirect(cmd, r_main);
      hk_sync_end_rendering(cmd, false);

      const uint64_t prior_base[HK_SYNC_NUM_SQ] = {
         q->sync.submitted[vdm], q->sync.submitted[cdm],
      };
      const unsigned n_streams = list_length(&cmd->control_streams);
      struct hk_sync_resolved resolved[16] = {0};
      uint32_t emit_order[16] = {0};
      hk_sync_assign_submit_slots(cmd);
      CHECK(hk_sync_resolve_submit(q, &cmd, 1, false, false, 0, resolved));

      unsigned n_vdm = 0, n_cdm = 0;
      list_for_each_entry(struct hk_cs, it, &cmd->control_streams, node) {
         if (it->type == HK_CS_VDM)
            ++n_vdm;
         else
            ++n_cdm;
      }

      const struct hk_sync_resolved *rm1 = &resolved[r_mid1->sync.submit_slot];
      const struct hk_sync_resolved *rm2 = &resolved[r_mid2->sync.submit_slot];
      const unsigned c_early_idx = resolved[c_early->sync.submit_slot].index;
      const unsigned c_pre_idx = resolved[c_pre->sync.submit_slot].index;
      const unsigned c_mid_idx = resolved[c_mid->sync.submit_slot].index;

      if (mode == 0) {
         /* Positive: C_early covers V_prev, so R_mid1/R_mid2 drop C_pre/C_mid! */
         CHECK(rm1->ta_split && rm1->barrier_ta[cdm] == c_early_idx &&
               rm1->barrier[cdm] == c_pre_idx);
         CHECK(rm2->ta_split && rm2->barrier_ta[cdm] == c_early_idx &&
               rm2->barrier[cdm] == c_mid_idx);
      } else {
         /* Negative: C_early lacks full_vdm_wait covering V_prev -> fail closed! */
         CHECK(rm1->barrier_ta[cdm] == c_pre_idx);
         CHECK(rm2->barrier_ta[cdm] == c_pre_idx);
      }

      const unsigned hoisted = hk_sync_hoist_pre_gfx_cdms(
         &q->sync, &cmd, 1, prior_base, n_vdm, n_cdm, resolved, n_streams,
         NULL, false, false, false, false, false, emit_order);
      if (mode == 0) {
         CHECK(hoisted == 1);
         const struct hk_sync_resolved *rm = &resolved[r_main->sync.submit_slot];
         CHECK(rm->ta_split);
         CHECK(resolved[c_pg->sync.submit_slot].index == c_early_idx + 1);
         CHECK(rm->barrier_ta[cdm] == resolved[c_pg->sync.submit_slot].index);
         CHECK(rm->barrier[cdm] == resolved[c_mid->sync.submit_slot].index);
         CHECK(rm->barrier_ta[cdm] < rm->barrier[cdm]);
      } else {
         /* Negative: C_pg and R_main.TA must stay strictly behind C_pre
          * (never hoist past C_pre into C_early when C_early does not cover
          * V_prev with a full VDM wait). */
         const unsigned c_pre_after = resolved[c_pre->sync.submit_slot].index;
         const unsigned c_pg_after = resolved[c_pg->sync.submit_slot].index;
         CHECK(c_pre_after == c_pre_idx);
         CHECK(c_pg_after > c_pre_after);
         CHECK(resolved[c_pg->sync.submit_slot].barrier[cdm] == c_pre_after);
         CHECK(resolved[r_main->sync.submit_slot].barrier_ta[cdm] >= c_pg_after);
      }
   }

   /* Subtest 5 (Fix 5): vtx_images && vtx_img_unsafe skips/hoists past a
    * buffer-only CDM (write_img_exact && write_img_bloom == 0), and fails
    * closed when the CDM writes any image (write_img_bloom != 0). */
   for (unsigned has_img_write = 0; has_img_write < 2; ++has_img_write) {
      int rt0;
      struct hk_cmd_buffer *cmd = cmd_new();
      struct hk_cs *c1 = node(cmd, true);
      c1->stats.cmds = 1;
      c1->sync.cdm_img_access_cmds = 1;
      c1->sync.cdm_write_img_cmds = 1;
      c1->sync.cdm_write_img_tile_tracked_cmds = 1;
      c1->sync.cdm_write_buf_tracked_cmds = 1;
      hk_sync_va_ranges_init_exact(&c1->sync.cdm_write_buf_ranges);
      CHECK(hk_sync_va_ranges_add(&c1->sync.cdm_write_buf_ranges, 0x300000,
                                  0x301000));

      barrier(cmd, comp, write_access,
              comp | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
              read_access | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);

      struct hk_cs *c_buf = node(cmd, true);
      c_buf->sync.kind = HK_SYNC_COMPUTE | HK_SYNC_GFX_MEM;
      c_buf->sync.writes_images = has_img_write != 0;
      c_buf->stats.cmds = 1;
      c_buf->sync.cdm_write_img_cmds = 1;
      c_buf->sync.cdm_write_img_tile_tracked_cmds = 1;
      c_buf->sync.cdm_tracked_write_bloom =
         has_img_write ? hk_sync_image_bloom(0x900000) : 0;
      c_buf->sync.cdm_write_buf_tracked_cmds = 1;
      hk_sync_va_ranges_init_exact(&c_buf->sync.cdm_write_buf_ranges);
      CHECK(hk_sync_va_ranges_add(&c_buf->sync.cdm_write_buf_ranges, 0x700000,
                                  0x701000));

      barrier(cmd, comp, write_access,
              vs | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |
                 VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
              read_access | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT |
                 VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT);

      hk_sync_begin_rendering(cmd, false);
      cmd->state.gfx.render.att_bloom = hk_sync_image_bloom(0x400000);
      cmd->state.gfx.render.sync_atts_exact = true;
      hk_sync_pass_footprint_va(cmd, &rt0, 0, 0, 1, 256, 256,
                                (VkRect2D){{0, 0}, {256, 256}}, false, true,
                                true, 0x400000, 0x440000);
      hk_sync_pass_footprints_done(cmd);

      struct hk_cs *c_pg = rzalloc(ctx, struct hk_cs);
      c_pg->type = HK_CS_CDM;
      list_addtail(&c_pg->node, &cmd->control_streams);
      cmd->state.indirect_vdm_recording = true;
      hk_sync_stream_created(cmd, c_pg, &cmd->current_cs.pre_gfx, true);
      cmd->state.indirect_vdm_recording = false;
      cmd->current_cs.pre_gfx = c_pg;
      c_pg->stats.cmds = 1;
      c_pg->sync.indirect_buf_tracked_cmds = 1;
      c_pg->sync.cdm_write_buf_tracked_cmds = 1;
      hk_sync_va_ranges_init_exact(&c_pg->sync.indirect_buf_ranges);
      CHECK(hk_sync_va_ranges_add(&c_pg->sync.indirect_buf_ranges, 0x300000,
                                  0x301000));
      hk_sync_va_ranges_init_exact(&c_pg->sync.cdm_write_buf_ranges);
      hk_sync_note_pass_pre_gfx_wait(cmd, c_pg);

      struct hk_cs *r_main = node(cmd, false);
      cmd->current_cs.pre_gfx = NULL;
      r_main->cr.whole_attachments = true;
      r_main->sync.has_fs = true;
      r_main->sync.vtx_images = true;
      r_main->sync.vtx_img_unsafe = true;
      r_main->stats.cmds = 1;
      r_main->sync.vtx_read_buf_tracked_cmds = 1;
      hk_sync_va_ranges_init_exact(&r_main->sync.vtx_read_buf_ranges);
      CHECK(hk_sync_va_ranges_add(&r_main->sync.vtx_read_buf_ranges, 0x300000,
                                  0x301000));
      hk_sync_vertex_indirect(cmd, r_main);
      hk_sync_end_rendering(cmd, false);

      struct hk_queue *q = queue_new();
      const uint64_t prior_base[HK_SYNC_NUM_SQ] = {
         q->sync.submitted[vdm], q->sync.submitted[cdm],
      };
      const unsigned n_streams = list_length(&cmd->control_streams);
      struct hk_sync_resolved resolved[8] = {0};
      uint32_t emit_order[8] = {0};
      hk_sync_assign_submit_slots(cmd);
      CHECK(hk_sync_resolve_submit(q, &cmd, 1, false, false, 0, resolved));

      const unsigned hoisted = hk_sync_hoist_pre_gfx_cdms(
         &q->sync, &cmd, 1, prior_base, 1, 3, resolved, n_streams, NULL, false,
         false, false, false, false, emit_order);
      if (!has_img_write) {
         CHECK(hoisted == 1);
         const struct hk_sync_resolved *rm = &resolved[r_main->sync.submit_slot];
         CHECK(rm->ta_split &&
               rm->barrier_ta[cdm] == resolved[c_pg->sync.submit_slot].index &&
               rm->barrier[cdm] == resolved[c_buf->sync.submit_slot].index);
      } else {
         CHECK(hoisted == 0);
      }
   }
}

/* Deferred submit-time UAB CS storage-image bloom resolution, Case C4
 * hk_sync_merge_delays() separation with UAB cdm_write_uab_buf_sets, and
 * submit-time linear-alias independence from UAB device features. */
static void
test_uab_cs_storage_img_and_submit_linear_alias(void)
{
   /* 1. Direct record-time deferral and submit-time resolution + negatives. */
   {
      struct hk_descriptor_set_layout uab_layout = {
         .has_update_after_bind = true,
         .has_uab_cs_images = true,
      };
      struct hk_descriptor_set uab_set = {
         .layout = &uab_layout,
         .alloc_id = 77,
         .uab_cs_storage_img_bloom = 0,
      };
      struct hk_cmd_buffer *cmd = cmd_new();
      cmd->state.cs.descriptors.bound_sets_mask = BITFIELD_BIT(0);
      cmd->state.cs.descriptors.sets[0] = &uab_set;
      struct hk_shader cs_sh = {
         .info.stage = MESA_SHADER_COMPUTE,
         .info.writes_images = true,
      };

      /* UPDATE_UNUSED_WHILE_PENDING on a CS storage image fails closed. */
      uab_layout.has_uab_cs_storage_update_unused = true;
      uint64_t base = 0;
      struct hk_sync_deferred_img_sets def = {0};
      CHECK(!hk_cs_compute_write_img_bloom_deferred(cmd, &cs_sh, &base, &def));
      uab_layout.has_uab_cs_storage_update_unused = false;

      /* Record while UAB bloom is still 0 (pre-update); update before submit. */
      CHECK(hk_cs_compute_write_img_bloom_deferred(cmd, &cs_sh, &base, &def));
      CHECK(base == 0 && def.count == 1 && def.e[0].set == &uab_set &&
            def.e[0].alloc_id == 77);

      /* Unwritten (bloom == 0) fails closed at submit time. */
      uint64_t resolved_bloom = 0;
      CHECK(!hk_sync_resolve_cs_write_img_bloom(base, &def, &resolved_bloom));

      /* Late pre-submit storage image write resolves cleanly. */
      const uint64_t b_rt0 = hk_sync_image_bloom(0x400000);
      uab_set.uab_cs_storage_img_bloom = b_rt0;
      CHECK(hk_sync_resolve_cs_write_img_bloom(base, &def, &resolved_bloom));
      CHECK(resolved_bloom == b_rt0);

      /* Concurrent writer, unsafe flag, alias_fd, and stale alloc_id all fail
       * closed at submit time. */
      uab_set.uab_cs_storage_img_writers = 1;
      CHECK(!hk_sync_resolve_cs_write_img_bloom(base, &def, &resolved_bloom));
      uab_set.uab_cs_storage_img_writers = 0;

      uab_set.uab_cs_storage_img_unsafe = true;
      CHECK(!hk_sync_resolve_cs_write_img_bloom(base, &def, &resolved_bloom));
      uab_set.uab_cs_storage_img_unsafe = false;

      uab_set.has_alias_fd = true;
      CHECK(!hk_sync_resolve_cs_write_img_bloom(base, &def, &resolved_bloom));
      uab_set.has_alias_fd = false;

      uab_set.alloc_id = 78;
      CHECK(!hk_sync_resolve_cs_write_img_bloom(base, &def, &resolved_bloom));
      uab_set.alloc_id = 77;
   }

   /* 2. Case C4 hk_sync_merge_delays(): UAB cdm_write_uab_buf_sets on `into`
    *    must still keep `from` (indirect_vdm_pre_gfx) separate so submit-time
    *    hoist can check exact VA disjointness. */
   {
      struct hk_descriptor_set dummy_set = {.alloc_id = 55};
      struct hk_cmd_buffer *cmd = cmd_new();
      struct hk_cs *c_pre = node(cmd, true);
      c_pre->sync.kind = HK_SYNC_COMPUTE | HK_SYNC_GFX_MEM;
      c_pre->stats.cmds = 1;
      c_pre->sync.writes_images = true;
      c_pre->sync.cdm_write_buf_tracked_cmds = 1;
      hk_sync_va_ranges_init_exact(&c_pre->sync.cdm_write_buf_ranges);
      CHECK(hk_sync_deferred_buf_sets_add(&c_pre->sync.cdm_write_uab_buf_sets,
                                          &dummy_set, 55,
                                          VK_SHADER_STAGE_COMPUTE_BIT,
                                          HK_SYNC_BUF_KIND_SSBO, 1ull));

      struct hk_cs *c_pg = node(cmd, true);
      c_pg->sync.kind = HK_SYNC_GFX | HK_SYNC_GFX_INDIRECT;
      c_pg->sync.pre_seq = c_pg->sync.seq;
      c_pg->stats.cmds = 1;
      c_pg->sync.indirect_vdm_pre_gfx = true;
      c_pg->sync.pre_gfx_no_img_sync = true;
      c_pg->sync.indirect_buf_tracked_cmds = 1;
      hk_sync_va_ranges_init_exact(&c_pg->sync.indirect_buf_ranges);
      CHECK(hk_sync_va_ranges_add(&c_pg->sync.indirect_buf_ranges, 0x300000,
                                  0x301000));
      CHECK(hk_sync_merge_delays(cmd, c_pre, c_pg));
   }

   /* 3. End-to-end UAB storage-image hoist + submit-time linear_alias with
    *    !host_alias.dynamic and UAB features enabled on the device (and
    *    fail-closed when !load_hazard_frag_cdm or had_linear_shader_image=1). */
   const bool saved_uab_s =
      dev->vk.enabled_features.descriptorBindingSampledImageUpdateAfterBind;
   const bool saved_uab_st =
      dev->vk.enabled_features.descriptorBindingStorageImageUpdateAfterBind;
   const bool saved_dyn = dev->host_alias.dynamic;
   const uint32_t saved_lin = dev->had_linear_shader_image;
   dev->host_alias.dynamic = false;
   dev->vk.enabled_features.descriptorBindingSampledImageUpdateAfterBind = true;
   dev->vk.enabled_features.descriptorBindingStorageImageUpdateAfterBind = true;

   for (unsigned mode = 0; mode < 4; ++mode) {
      /* mode 0: OPR + UAB img bloom + had_linear=0 -> HOIST succeeds.
       * mode 1: !OPR (load_hazard_frag_cdm=false) + UAB bloom hits RT0 -> FAIL CLOSED.
       * mode 2: OPR + UAB set marked unsafe at submit -> FAIL CLOSED.
       * mode 3: OPR + had_linear_shader_image=1 -> FAIL CLOSED. */
      dev->had_linear_shader_image = (mode == 3) ? 1 : 0;

      struct hk_descriptor_set_layout uab_layout = {
         .has_update_after_bind = true,
         .has_uab_cs_images = true,
      };
      struct hk_descriptor_set uab_set = {
         .layout = &uab_layout,
         .alloc_id = 91,
         .uab_cs_storage_img_bloom = hk_sync_image_bloom(0x400000),
         .uab_cs_storage_img_unsafe = (mode == 2),
      };

      struct hk_cmd_buffer *cmd = cmd_new();
      struct hk_cs *c_gen = node(cmd, true);
      c_gen->sync.kind = HK_SYNC_COMPUTE | HK_SYNC_GFX_MEM;
      c_gen->stats.cmds = 1;
      c_gen->sync.cdm_write_img_cmds = 1;
      c_gen->sync.cdm_write_img_tile_tracked_cmds = 1;
      c_gen->sync.cdm_write_buf_tracked_cmds = 1;
      hk_sync_va_ranges_init_exact(&c_gen->sync.cdm_write_buf_ranges);
      CHECK(hk_sync_va_ranges_add(&c_gen->sync.cdm_write_buf_ranges, 0x300000,
                                  0x301000));
      barrier(cmd, comp, write_access,
              comp | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
              read_access | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);

      struct hk_cs *c_pre = node(cmd, true);
      c_pre->sync.kind = HK_SYNC_COMPUTE | HK_SYNC_GFX_MEM;
      c_pre->stats.cmds = 1;
      c_pre->sync.writes_images = true;
      c_pre->sync.cdm_write_img_cmds = 1;
      c_pre->sync.cdm_write_img_tile_tracked_cmds = 1;
      c_pre->sync.cdm_tracked_write_bloom = 0;
      c_pre->sync.cdm_write_img_partial_bloom = 0;
      CHECK(hk_sync_deferred_img_sets_add(&c_pre->sync.cdm_write_uab_img_sets,
                                          &uab_set, 91));
      c_pre->sync.cdm_write_buf_tracked_cmds = 1;
      hk_sync_va_ranges_init_exact(&c_pre->sync.cdm_write_buf_ranges);
      CHECK(hk_sync_va_ranges_add(&c_pre->sync.cdm_write_buf_ranges, 0x500000,
                                  0x504000));
      barrier(cmd, comp, write_access,
              vs | fs | VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
                 VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
              read_access | VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                 VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
                 VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);

      const int rt0 = 0;
      hk_sync_begin_rendering(cmd, false);
      cmd->state.gfx.render.att_bloom = hk_sync_image_bloom(0x400000);
      cmd->state.gfx.render.sync_atts_exact = true;
      hk_sync_pass_footprint_va(cmd, &rt0, 0, 0, 1, 256, 256,
                                (VkRect2D){{0, 0}, {256, 256}}, false, true,
                                true, 0x400000, 0x440000);
      hk_sync_pass_footprints_done(cmd);

      struct hk_cs *c_pg = rzalloc(ctx, struct hk_cs);
      c_pg->type = HK_CS_CDM;
      list_addtail(&c_pg->node, &cmd->control_streams);
      cmd->state.indirect_vdm_recording = true;
      hk_sync_stream_created(cmd, c_pg, &cmd->current_cs.pre_gfx, true);
      cmd->state.indirect_vdm_recording = false;
      cmd->current_cs.pre_gfx = c_pg;
      c_pg->stats.cmds = 1;
      c_pg->sync.indirect_buf_tracked_cmds = 1;
      c_pg->sync.cdm_write_buf_tracked_cmds = 1;
      hk_sync_va_ranges_init_exact(&c_pg->sync.indirect_buf_ranges);
      CHECK(hk_sync_va_ranges_add(&c_pg->sync.indirect_buf_ranges, 0x300000,
                                  0x301000));
      hk_sync_va_ranges_init_exact(&c_pg->sync.cdm_write_buf_ranges);
      hk_sync_note_pass_pre_gfx_wait(cmd, c_pg);

      struct hk_cs *r_main = node(cmd, false);
      cmd->current_cs.pre_gfx = NULL;
      r_main->cr.whole_attachments = true;
      r_main->sync.has_fs = true;
      r_main->stats.cmds = 1;
      r_main->sync.vtx_read_buf_tracked_cmds = 1;
      hk_sync_va_ranges_init_exact(&r_main->sync.vtx_read_buf_ranges);
      CHECK(hk_sync_va_ranges_add(&r_main->sync.vtx_read_buf_ranges, 0x300000,
                                  0x301000));
      hk_sync_vertex_indirect(cmd, r_main);
      hk_sync_end_rendering(cmd, false);

      struct hk_queue *q = queue_new();
      q->sync.load_hazard_frag_cdm = (mode != 1);
      const uint64_t prior_base[HK_SYNC_NUM_SQ] = {
         q->sync.submitted[vdm], q->sync.submitted[cdm],
      };
      const unsigned n_streams = list_length(&cmd->control_streams);
      struct hk_sync_resolved resolved[8] = {0};
      uint32_t emit_order[8] = {0};
      hk_sync_assign_submit_slots(cmd);
      CHECK(hk_sync_resolve_submit(q, &cmd, 1, false, false, 0, resolved));

      const unsigned hoisted = hk_sync_hoist_pre_gfx_cdms(
         &q->sync, &cmd, 1, prior_base, 1, 3, resolved, n_streams, NULL, false,
         false, false, false, false, emit_order);
      if (mode == 0) {
         CHECK(hoisted == 1);
         const struct hk_sync_resolved *rm = &resolved[r_main->sync.submit_slot];
         CHECK(rm->ta_split &&
               rm->barrier_ta[cdm] == resolved[c_pg->sync.submit_slot].index &&
               rm->barrier[cdm] == resolved[c_pre->sync.submit_slot].index);
      } else {
         CHECK(hoisted == 0);
      }
   }

   /* 4. Case B C_cull -> R_shadow1 TA-only demote with !host_alias.dynamic +
    *    UAB enabled: demotes when had_linear_shader_image == 0, fails closed
    *    when had_linear_shader_image == 1. */
   for (unsigned lin = 0; lin < 2; ++lin) {
      dev->had_linear_shader_image = lin;
      struct hk_cmd_buffer *cmd = cmd_new();
      const int sh1 = 0;
      struct hk_cs *r_sh = render(cmd, &sh1, 0x800000, true);
      r_sh->stats.cmds = 1;
      r_sh->sync.fs_read_buf_tracked_cmds = 1;
      hk_sync_va_ranges_init_exact(&r_sh->sync.fs_read_buf_ranges);
      CHECK(hk_sync_va_ranges_add(&r_sh->sync.fs_read_buf_ranges, 0x700000,
                                  0x701000));
      barrier(cmd, vs | fs, read_access, comp, write_access);
      struct hk_cs *c_cull = node(cmd, true);
      c_cull->sync.kind = HK_SYNC_COMPUTE | HK_SYNC_GFX_MEM;
      c_cull->stats.cmds = 1;
      c_cull->sync.cdm_img_access_cmds = 1;
      c_cull->sync.cdm_write_img_cmds = 1;
      c_cull->sync.cdm_write_buf_tracked_cmds = 1;
      hk_sync_va_ranges_init_exact(&c_cull->sync.cdm_write_buf_ranges);
      CHECK(hk_sync_va_ranges_add(&c_cull->sync.cdm_write_buf_ranges, 0x900000,
                                  0x904000));

      struct hk_queue *q = queue_new();
      struct hk_sync_resolved resolved[4] = {0};
      hk_sync_assign_submit_slots(cmd);
      CHECK(hk_sync_resolve_submit(q, &cmd, 1, false, false, 0, resolved));
      const struct hk_sync_resolved *rc = &resolved[c_cull->sync.submit_slot];
      if (!lin) {
         CHECK(rc->barrier[vdm] == none && rc->prior[vdm] == 0 &&
               rc->barrier_ta[vdm] == resolved[r_sh->sync.submit_slot].index);
      } else {
         CHECK(rc->barrier[vdm] == resolved[r_sh->sync.submit_slot].index);
      }
   }

   dev->vk.enabled_features.descriptorBindingSampledImageUpdateAfterBind =
      saved_uab_s;
   dev->vk.enabled_features.descriptorBindingStorageImageUpdateAfterBind =
      saved_uab_st;
   dev->host_alias.dynamic = saved_dyn;
   dev->had_linear_shader_image = saved_lin;
}

/* One fully tracked dispatch/draw. Tests below remove one piece of evidence
 * or change one access at a time. Use distinct, deterministic bloom bits. */
static struct hk_cs *
tracked_dispatch(struct hk_cmd_buffer *cmd, uint64_t wr, uint64_t rd,
                 uint64_t store, uint64_t load)
{
   struct hk_cs *c = node(cmd, true);
   c->stats.cmds = 1;
   c->sync.cdm_write_img_cmds = c->sync.cdm_img_access_cmds = 1;
   c->sync.cdm_write_buf_tracked_cmds = c->sync.cdm_read_buf_tracked_cmds = 1;
   c->sync.cdm_tracked_write_bloom = store;
   c->sync.cdm_img_access_bloom = store | load;
   c->sync.writes_images = store != 0;
   c->sync.reads_images = load != 0;
   if (wr)
      CHECK(hk_sync_va_ranges_add_size(&c->sync.cdm_write_buf_ranges, wr, 4));
   if (rd)
      CHECK(hk_sync_va_ranges_add_size(&c->sync.cdm_read_buf_ranges, rd, 12));
   return c;
}

static struct hk_cs *
tracked_render(struct hk_cmd_buffer *cmd, uint64_t att, bool writes)
{
   struct hk_cs *r = render(cmd, (const void *)(uintptr_t)att,
                            0x400000 + att * 0x40000, true);
   r->stats.cmds = 1;
   r->sync.att_bloom = att;
   r->sync.fs_read_buf_tracked_cmds = r->sync.fs_write_buf_tracked_cmds = 1;
   r->sync.vtx_read_buf_tracked_cmds = 1;
   CHECK(hk_sync_va_ranges_add_size(&r->sync.vtx_read_buf_ranges, 0x1000, 4));
   CHECK(hk_sync_va_ranges_add_size(&r->sync.fs_read_buf_ranges, 0x2000, 4));
   if (writes) {
      hk_sync_note_memory_write(cmd, r);
      CHECK(hk_sync_va_ranges_add_size(&r->sync.fs_write_buf_ranges, 0x3000, 4));
   }
   return r;
}

static void
test_fragment_range_detail(void)
{
   const uint64_t start = 0x2000000;
   enum { GAP, SAME_LINE, LOST_DETAIL };
   for (unsigned mode = GAP; mode <= LOST_DETAIL; ++mode) {
      test_mode = mode;
      struct hk_cmd_buffer *cmd = cmd_new();
      struct hk_cs *r = tracked_render(cmd, 1, false);
      util_dynarray_init(&r->fs_ranges, ctx);
      for (unsigned i = 0; i < 651; ++i) {
         CHECK(hk_sync_draw_range_add(r, &r->sync.fs_read_buf_ranges,
                                      start + i * 0x40000, 64));
      }
      CHECK(r->sync.fs_read_buf_ranges.coarsened && r->sync.fs_range_detail);
      if (mode == LOST_DETAIL)
         r->sync.fs_range_detail = false;

      barrier(cmd, VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT, read_access, comp,
              write_access);
      const uint64_t addr = start + (mode == SAME_LINE ? 124 : 128);
      struct hk_cs *c = tracked_dispatch(cmd, addr, 0, 0, 0);
      const struct hk_sync_va_ranges *wr = &c->sync.cdm_write_buf_ranges;
      const struct hk_sync_va_ranges *rd = &r->sync.fs_read_buf_ranges;
      CHECK(hk_sync_draw_buf_overlap(NULL, true, wr, rd));
      CHECK(hk_sync_draw_buf_overlap(r, true, wr, rd) == (mode != GAP));
      /* Preserve a real vertex WAR even when the fragment wait drops. */
      CHECK(hk_sync_va_ranges_add_size(&c->sync.cdm_write_buf_ranges,
                                       0x1000, 4));
      submit(queue_new(), cmd);
      CHECK(c->sync.resolved.barrier_ta[vdm] == 1);
      CHECK(c->sync.resolved.barrier[vdm] == (mode == GAP ? none : 1));
   }
}

static struct hk_descriptor_set_layout *
late_image_layout(bool vertex)
{
   struct hk_descriptor_set_layout *layout =
      rzalloc_size(ctx, sizeof(*layout) + sizeof(layout->binding[0]));
   layout->has_uab_vs_images = vertex;
   layout->has_uab_cs_images = !vertex;
   layout->binding_count = 1;
   layout->binding[0] = (struct hk_descriptor_set_binding_layout){
      .type = vertex ? VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE
                     : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
      .flags = VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT,
      .stage_flags = vertex ? VK_SHADER_STAGE_VERTEX_BIT
                            : VK_SHADER_STAGE_COMPUTE_BIT,
      .array_size = 2,
   };
   return layout;
}

/* A shadow render with a late vertex image and fragmented fragment reads.
 * The following cull must wait for a real WAR or an unresolvable descriptor.
 * A false compact-range hit may only be refined in the same submit. */
static void
test_late_shadow_waits(void)
{
   const uint64_t va = UINT64_C(0x5f80600000);
   const uint64_t bit = hk_sync_image_bloom(va);
   enum { GAP, SSBO_GAP, REAL_WAR, FS_LINE, STALE, HISTORY };
   for (unsigned mode = GAP; mode <= HISTORY; ++mode) {
      test_mode = mode;
      struct hk_queue *q = queue_new();
      struct hk_cmd_buffer *cmd = cmd_new();
      struct hk_cs *r = tracked_render(cmd, 1, mode == SSBO_GAP);
      struct hk_descriptor_set set = {
         .layout = late_image_layout(true),
         .alloc_id = 42,
         .vs_img_bloom = bit,
      };
      r->sync.vtx_images = true;
      r->sync.vtx_img_unsafe = true;
      r->sync.vtx_img_deferred = true;
      CHECK(hk_sync_deferred_img_sets_add(&r->sync.vtx_uab_img_sets, &set, 42));
      if (mode == STALE)
         ++set.alloc_id;
      CHECK(hk_sync_resolve_vtx_img_bloom(&r->sync) == (mode == STALE ? 0 : bit));
      util_dynarray_init(&r->fs_ranges, ctx);
      for (unsigned i = 0; i <= HK_SYNC_MAX_VA_RANGES; ++i) {
         CHECK(hk_sync_draw_range_add(r, &r->sync.fs_read_buf_ranges,
                                      0x2000 + i * 0x4000, 32));
      }
      CHECK(r->sync.fs_range_detail && r->sync.fs_read_buf_ranges.coarsened);
      if (mode == HISTORY) {
         submit(q, cmd);
         cmd = cmd_new();
      }
      struct hk_cs *c = tracked_dispatch(cmd, mode == FS_LINE ? 0x207c : 0x2080,
                                          0x5000, mode == REAL_WAR ? bit : 4, 0);
      if (mode == HISTORY)
         c->sync.dep[vdm].prior = HK_SYNC_GFX;
      else
         c->sync.dep[vdm].cut = r;
      submit(q, cmd);
      const struct hk_sync_resolved *res = &c->sync.resolved;
      const bool wait = mode == REAL_WAR || mode == FS_LINE || mode == STALE;
      CHECK(res->barrier[vdm] == (wait ? 1 : none));
      CHECK(res->prior[vdm] == (mode == HISTORY));
   }
}

static void
test_late_image_collision(void)
{
   const uint64_t read_va = UINT64_C(0x5f80600000);
   const uint64_t write_va = UINT64_C(0x5fb7000000);
   const uint64_t bit = BITFIELD64_BIT(19);
   CHECK(hk_sync_image_bloom(read_va) == bit);
   CHECK(hk_sync_image_bloom(write_va) == bit);

   enum {
      COLLISION, REAL_RAW, STATIC_VS, STATIC_CS, LOST_VS, LOST_CS, MISSING_VA,
      STALE, WRITER, ALIAS, PENDING_UPDATE, OVERFLOW, NO_OPR, CS_STALE,
      BUFFER_RAW, BUFFER_LINE, ARG_RAW,
   };
   for (unsigned mode = COLLISION; mode <= ARG_RAW; ++mode) {
      test_mode = mode;
      struct hk_cmd_buffer *cmd = cmd_new();
      struct hk_cs *a = tracked_dispatch(cmd, 0, 0x5000, 0, 0);
      a->sync.writes_images = true;
      a->sync.cdm_img_access_bloom = UINT64_MAX;
      struct hk_descriptor_set_layout *cl = late_image_layout(false);
      struct hk_descriptor_set *cs = rzalloc_array(ctx, struct hk_descriptor_set, 4);
      uint64_t writes = 0;
      for (unsigned i = 0; i < 4; ++i) {
         cs[i].layout = cl;
         cs[i].alloc_id = 100 + i;
         uint64_t va = write_va + i * 0x10000;
         cs[i].uab_cs_storage_img_vas.va[0] = va;
         cs[i].uab_cs_storage_img_bloom = hk_sync_image_bloom(va);
         if (i == 3) {
            va = mode == REAL_RAW ? read_va : write_va + 0x40000;
            cs[i].uab_cs_storage_img_vas.va[1] = va;
            cs[i].uab_cs_storage_img_bloom |= hk_sync_image_bloom(va);
         }
         writes |= cs[i].uab_cs_storage_img_bloom;
         CHECK(hk_sync_deferred_img_sets_add(&a->sync.cdm_write_uab_img_sets,
                                              &cs[i], cs[i].alloc_id));
      }

      /* All writes, including a queued transfer, remain in the producer.
       * A true vertex or argument dependency takes priority over disjoint
       * image descriptors. */
      if (mode == BUFFER_RAW || mode == BUFFER_LINE || mode == ARG_RAW) {
         const uint64_t dst = mode == ARG_RAW ? 0x7000 :
                              mode == BUFFER_LINE ? 0x107c : 0x1000;
         CHECK(hk_sync_va_ranges_add_size(&a->sync.cdm_write_buf_ranges,
                                          dst, 1936));
      }

      struct hk_cmd_buffer *main = cmd_new();
      struct hk_cs *p = tracked_dispatch(main, 0, 0x7000, 0, 0);
      p->sync.kind = HK_SYNC_GFX | HK_SYNC_GFX_MEM;
      p->sync.indirect_vdm_pre_gfx = true;
      p->sync.pre_gfx_no_img_sync = true;
      p->sync.indirect_buf_ranges = p->sync.cdm_read_buf_ranges;
      p->sync.indirect_buf_tracked_cmds = 1;
      struct hk_cs *r = tracked_render(main, bit, true);
      r->sync.dep[cdm].cut = r->sync.dep_ta[cdm].cut = p;
      r->sync.vtx_images = r->sync.vtx_img_unsafe = r->sync.vtx_img_deferred = true;
      struct hk_descriptor_set_layout *vl = late_image_layout(true);
      struct hk_descriptor_set *sets =
         rzalloc_array(ctx, struct hk_descriptor_set, 33);
      struct hk_sync_deferred_buf_sets bufs = {0};
      uint64_t reads = 0;
      for (unsigned i = 0; i < 30; ++i) {
         sets[i].layout = vl;
         sets[i].alloc_id = i + 1;
         uint64_t va = read_va + (i % 9) * 0x10000;
         sets[i].uab_vs_img_vas.va[0] = va;
         sets[i].vs_img_bloom = hk_sync_image_bloom(va);
         reads |= sets[i].vs_img_bloom;
         CHECK(hk_sync_deferred_img_sets_add(&r->sync.vtx_uab_img_sets,
                                              &sets[i], sets[i].alloc_id));
         CHECK(hk_sync_deferred_buf_sets_add(&bufs, &sets[i], sets[i].alloc_id,
                                              VK_SHADER_STAGE_VERTEX_BIT,
                                              HK_SYNC_BUF_KIND_UBO, 0) == (i < 16));
      }
      CHECK(r->sync.vtx_uab_img_sets.count == 30 && bufs.count == 16);
      CHECK(hk_sync_resolve_vtx_img_bloom(&r->sync) == reads);
      CHECK(!hk_sync_cdm_props_disjoint_for_vdm_ta(
         r, NULL, false, 0, true, writes, writes, true,
         &a->sync.cdm_write_buf_ranges, NULL, reads, true, false, false));
      if (mode == STATIC_VS)
         r->sync.vtx_img_bloom = bit;
      if (mode == STATIC_CS)
         a->sync.cdm_tracked_write_bloom = bit;
      if (mode == LOST_VS)
         sets[0].uab_vs_img_vas.incomplete = true;
      if (mode == LOST_CS)
         cs[0].uab_cs_storage_img_vas.incomplete = true;
      if (mode == MISSING_VA)
         cs[0].uab_cs_storage_img_vas.va[0] = 0;
      if (mode == STALE)
         ++sets[29].alloc_id;
      if (mode == CS_STALE)
         ++cs[3].alloc_id;
      if (mode == WRITER)
         sets[29].uab_vs_img_writers = 1;
      if (mode == ALIAS)
         sets[0].has_alias_fd = true;
      if (mode == PENDING_UPDATE)
         vl->binding[0].flags |= VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT;
      if (mode == OVERFLOW) {
         for (unsigned i = 30; i < 33; ++i) {
            sets[i] = sets[0];
            CHECK(hk_sync_deferred_img_sets_add(&r->sync.vtx_uab_img_sets,
                                                 &sets[i], 1) == (i < 32));
         }
         r->sync.vtx_img_deferred = false;
      }

      struct hk_queue *q = queue_new();
      q->sync.load_hazard_frag_cdm = mode != NO_OPR;
      struct hk_cmd_buffer *cmds[] = {cmd, main};
      struct hk_sync_resolved res[3] = {0};
      uint32_t emit[3] = {0};
      uint64_t base[HK_SYNC_NUM_SQ] = {0};
      hk_sync_assign_submit_slots(cmd);
      hk_sync_assign_submit_slots(main);
      CHECK(hk_sync_resolve_submit(q, cmds, 2, false, false, 0, res));
      const unsigned moved = hk_sync_hoist_pre_gfx_cdms(
         &q->sync, cmds, 2, base, 1, 2, res, 3, NULL, false, false,
         false, false, false, emit);
      CHECK(moved == (mode == COLLISION));
      CHECK(emit[0] == (mode == COLLISION ? 1 : 0));
      CHECK(emit[1] == (mode == COLLISION ? 0 : 1) && emit[2] == 2);
      CHECK(res[2].barrier_ta[cdm] == (mode == COLLISION ? 1 : 2));
      CHECK(res[2].barrier[cdm] == 2);
   }
}

/* Mixed CDM stream followed by another compute/render pair and a separate
 * indirect builder. The builder must move ahead of BOTH producers: waiting
 * on its original ordinal would keep the entire compute prefix on TA. */
static void
test_mixed_meta_hoist(void)
{
   enum { FILL, FAST_CLEAR, DECOMPRESS, ALIAS, MISSING, TIMESTAMP, UNKNOWN_GFX,
          ARG_RAW, VS_RAW, NO_OPR, LOST_READ, BAD_SCOPE };
   for (unsigned mode = FILL; mode <= BAD_SCOPE; mode++) {
      test_mode = mode;
      struct hk_queue *q = queue_new();
      q->sync.load_hazard_frag_cdm = mode != NO_OPR;
      struct hk_cmd_buffer *cmd = cmd_new();
      struct hk_image img = {0};
      img.vk.base.type = VK_OBJECT_TYPE_IMAGE;
      img.vk.image_type = VK_IMAGE_TYPE_2D;
      img.vk.tiling = VK_IMAGE_TILING_OPTIMAL;
      img.plane_count = 1;
      img.planes[0].addr = 0x610000;
      img.has_buf_va_alias = mode == ALIAS;
      const uint64_t bloom = hk_sync_image_bloom(img.planes[0].addr);

      struct hk_cs *a = tracked_dispatch(cmd, mode == ARG_RAW ? 0x707c : 0x4000,
                                         0x5000, 0, 0);
      a->stats.cmds = 7;
      a->sync.cdm_write_img_cmds = a->sync.cdm_img_access_cmds = 7;
      a->sync.cdm_write_img_tile_tracked_cmds = 7;
      a->sync.cdm_read_buf_tracked_cmds = a->sync.cdm_write_buf_tracked_cmds = 7;
      a->sync.kind |= HK_SYNC_XFER | HK_SYNC_GFX_MEM;
      const struct list_head *before = cmd->control_streams.prev;
      cmd->state.deferred_clear_flushing = true;
      cmd->sync.kind_override = HK_SYNC_GFX;
      struct hk_cs *fill = rzalloc(ctx, struct hk_cs);
      fill->type = HK_CS_CDM;
      list_addtail(&fill->node, &cmd->control_streams);
      cmd->current_cs.cs = fill;
      hk_sync_stream_created(cmd, fill, &cmd->current_cs.cs, true);
      for (unsigned k = 0; k < 3; ++k) {
         struct hk_sync_cdm_write_scope scope;
         hk_sync_note_cdm_image_write_begin(cmd, &scope);
         fill->stats.cmds++;
         /* In-place decompress, whole-level fill and metadata-only clear. */
         hk_sync_note_cdm_image_write_end_ex(cmd, &scope, &img,
                                             mode != BAD_SCOPE,
                                             mode != DECOMPRESS,
                                             mode != LOST_READ);
      }
      hk_sync_flushed_fill_subresource(cmd, before, &img.vk, 0, 0, 256, 256);
      cmd->current_cs.cs = NULL;
      cmd->state.deferred_clear_flushing = false;
      cmd->sync.kind_override = 0;
      if (mode == MISSING)
         fill->stats.cmds++;
      hk_sync_merge(cmd, a, fill);
      a->stats.cmds += fill->stats.cmds;
      list_del(&fill->node);
      if (mode == TIMESTAMP)
         a->timestamp.end.handle = 1;
      if (mode == UNKNOWN_GFX)
         a->sync.has_untracked_gfx_cdm = true;
      const bool exact = mode != ALIAS && mode != MISSING &&
                         mode != TIMESTAMP && mode != UNKNOWN_GFX &&
                         mode != BAD_SCOPE;
      struct hk_sync_cdm_rec rec;
      hk_sync_cdm_record(&rec, &q->sync, 1, 0, 0, 0, a, a->sync.kind, false);
      CHECK(rec.write_img_exact == exact);
      CHECK(rec.buf_write_exact == exact);
      if (exact) {
         CHECK(rec.write_img_bloom == bloom);
         CHECK(a->stats.cmds == 10);
         CHECK((a->sync.cdm_img_access_cmds == 10) == (mode != LOST_READ));
         CHECK((rec.write_img_partial_bloom == bloom) == (mode == DECOMPRESS));
      }

      struct hk_cs *r1 = tracked_render(cmd, 1, false);
      r1->sync.att_bloom = bloom;
      r1->sync.dep[cdm].cut = r1->sync.dep_ta[cdm].cut = a;
      struct hk_cs *b = tracked_dispatch(cmd, 0x8000, 0, bloom, 0);
      b->sync.dep[vdm].cut = r1;
      b->sync.dep[cdm].cut = a;
      struct hk_cs *r2 = tracked_render(cmd, 2, false);
      r2->sync.att_bloom = bloom;
      r2->sync.dep[cdm].cut = r2->sync.dep_ta[cdm].cut = b;
      struct hk_cmd_buffer *main = cmd_new();
      struct hk_cs *p = tracked_dispatch(main, 0, 0x7000, 0, 0);
      p->sync.kind = HK_SYNC_GFX | HK_SYNC_GFX_MEM;
      p->sync.indirect_vdm_pre_gfx = true;
      p->sync.pre_gfx_no_img_sync = true;
      p->sync.indirect_buf_ranges = p->sync.cdm_read_buf_ranges;
      p->sync.indirect_buf_tracked_cmds = 1;
      struct hk_cs *r = tracked_render(main, 4, true);
      r->sync.att_bloom = bloom;
      r->sync.dep[cdm].cut = r->sync.dep_ta[cdm].cut = p;
      if (mode == VS_RAW) {
         r->sync.vtx_images = true;
         r->sync.vtx_img_bloom = bloom;
      }
      struct hk_cmd_buffer *cmds[] = {cmd, main};
      struct hk_sync_resolved res[6] = {0};
      uint32_t emit[6] = {0};
      uint64_t base[HK_SYNC_NUM_SQ] = {0};
      hk_sync_assign_submit_slots(cmd);
      hk_sync_assign_submit_slots(main);
      CHECK(hk_sync_resolve_submit(q, cmds, 2, false, false, 0, res));
      const unsigned moved = hk_sync_hoist_pre_gfx_cdms(
         &q->sync, cmds, 2, base, 3, 3, res, 6, NULL, false, false, false,
         false, false, emit);
      if (exact && mode != ARG_RAW && mode != VS_RAW && mode != NO_OPR) {
         CHECK(moved == 1 && emit[0] == 4);
         CHECK(res[4].index == 1 && res[0].index == 2 && res[2].index == 3);
         CHECK(res[1].barrier_ta[cdm] == none && res[1].barrier[cdm] == 2);
         CHECK(res[3].barrier_ta[cdm] == none && res[3].barrier[cdm] == 3);
         CHECK(res[5].barrier_ta[cdm] == 1 && res[5].barrier[cdm] == 3);
      } else {
         CHECK(emit[0] == 0 && res[5].barrier_ta[cdm] > 1);
      }
   }
}

static void
test_opr_ta(void)
{
   enum { DISJOINT, NO_OPR, TPS, VS_IMAGE, VS_BUF, ALIAS, UNKNOWN,
          PURE_UNKNOWN, PURE_UNKNOWN_NO_OPR, TA_ONLY };
   for (unsigned mode = DISJOINT; mode <= TA_ONLY; mode++) {
      test_mode = mode;
      struct hk_queue *q = queue_new();
      q->sync.load_hazard_frag_cdm = mode != NO_OPR && mode != PURE_UNKNOWN_NO_OPR;
      struct hk_cmd_buffer *cmd = cmd_new();
      const bool pure = mode == PURE_UNKNOWN || mode == PURE_UNKNOWN_NO_OPR;
      const uint64_t wr = pure ? 0 : (mode == VS_BUF ? 0x107c : 0x4000);
      struct hk_cs *c = tracked_dispatch(cmd, wr, 0, 1, 0);
      if (pure) {
         c->sync.cdm_pure_opt_img_cmds = 1;
         c->sync.cdm_write_img_dims = HK_IMG_DIM_2D;
         c->sync.cdm_write_img_cmds = 0;
         CHECK(hk_sync_pure_image_compute(c, c->sync.kind));
      }
      struct hk_cs *r = tracked_render(cmd, 1, false);
      r->sync.dep_ta[cdm].cut = c;
      if (mode != TA_ONLY)
         r->sync.dep[cdm].cut = c;
      r->m5_vertex_tps = mode == TPS;
      r->sync.alias_image_render = mode == ALIAS;
      if (mode == VS_IMAGE) {
         r->sync.vtx_images = true;
         r->sync.vtx_img_bloom = 1;
      }
      if (mode == UNKNOWN)
         c->sync.cdm_write_img_cmds = 0;
      submit(q, cmd);
      CHECK(r->sync.resolved.barrier[cdm] == (mode == TA_ONLY ? none : 1));
      CHECK(r->sync.resolved.barrier_ta[cdm] == (mode == DISJOINT ? none : 1));
   }
}

/* Model a frame boundary. The transfer render and compute transfer have
 * separate queue ordinals. Neither a later UI render nor an acquire at an
 * unrelated stage is evidence of a transfer producer. */
static void
test_transfer_prior(void)
{
   enum { DISJOINT, RAW, WAR, TA_WAR, SEM, UNRELATED, EVICTED, CDM_RAW };
   for (unsigned mode = DISJOINT; mode <= CDM_RAW; ++mode) {
      test_mode = mode;
      struct hk_queue *q = queue_new();
      struct hk_cmd_buffer *prev = cmd_new();
      struct hk_cs *producer = tracked_render(prev, 1, true);
      struct hk_cs *upload = tracked_dispatch(prev, 0x6000, 0x7000, 0, 0);
      tracked_render(prev, 2, false);
      submit(q, prev);
      CHECK(q->sync.submitted[vdm] == 2 && q->sync.submitted[cdm] == 1);
      /* Use the actual transfer-class history lookup on each engine. */
      const unsigned xfer = util_logbase2(HK_SYNC_XFER);
      q->sync.last_absolute[xfer][vdm] = producer->sync.resolved.index;
      q->sync.last_absolute[xfer][cdm] = upload->sync.resolved.index;
      if (mode == SEM || mode == UNRELATED) {
         const unsigned k = mode == SEM ? xfer : util_logbase2(HK_SYNC_GFX);
         uint64_t tails[HK_SYNC_NUM_KINDS][HK_SYNC_NUM_SQ] = {0};
         tails[k][vdm] = 2;
         tails[k][cdm] = 1;
         hk_sync_apply_wait_tails(&q->sync, 0, tails, tails[k], NULL);
      }
      if (mode == EVICTED)
         q->sync.recent_vdm_att_evicted = 1;
      struct hk_cmd_buffer *next = cmd_new();
      struct hk_cs *c = tracked_dispatch(
         next, mode == WAR ? 0x2040 : mode == TA_WAR ? 0x1040 : 0x4000,
         mode == RAW ? 0x3040 : mode == CDM_RAW ? 0x6040 : 0x5000, 0, 0);
      c->sync.kind = HK_SYNC_XFER | HK_SYNC_GFX_MEM;
      c->sync.dep[vdm].prior = c->sync.dep[cdm].prior = HK_SYNC_XFER;
      submit(q, next);
      const struct hk_sync_resolved *r = &c->sync.resolved;
      const uint64_t v = mode == SEM ? 2 : mode == RAW || mode == WAR ||
                                              mode == EVICTED;
      CHECK(r->barrier[vdm] == none && r->barrier[cdm] == none);
      CHECK(r->prior[vdm] == v);
      CHECK(r->prior_ta[vdm] == (mode == TA_WAR ? 1 : v));
      CHECK(r->prior[cdm] == (mode == SEM || mode == CDM_RAW));
   }
}

static void
test_compute_render_rewind(void)
{
   enum { CLEAR, FORWARD, SWAPCHAIN, FS_RAW, FS_WAR, FS_WAW, ATT_RAW, IMAGE_WAR,
          VS_WAR, TA_BARRIER, OPAQUE, COND, TRANSITIVE, NO_SPLIT, NO_READ_PROOF };
   for (unsigned prior = 0; prior < 2; prior++) {
      for (unsigned mode = CLEAR; mode <= NO_READ_PROOF; mode++) {
         test_mode = mode;
         struct hk_queue *q = queue_new();
         struct hk_cmd_buffer *cmd = cmd_new();
         struct hk_cs *prev = mode == TRANSITIVE ? node(cmd, true) : NULL;
         struct hk_cs *r = tracked_render(cmd, 1, mode != SWAPCHAIN);
         r->sync.read_img_bloom = 2;
         if (mode == SWAPCHAIN) {
            r->sync.att_swapchain_only = true;
            r->sync.att_bloom = UINT64_MAX;
         }
         if (mode == OPAQUE)
            hk_sync_va_ranges_poison(&r->sync.fs_write_buf_ranges);
         if (prev)
            r->sync.dep[cdm].cut = prev;
         if (prior) {
            submit(q, cmd);
            cmd = cmd_new();
         }
         const uint64_t wr = mode == FS_WAR ? 0x207c : mode == VS_WAR ? 0x107c :
                             mode == FS_WAW ? 0x307c : mode == CLEAR ? 0 : 0x4000;
         struct hk_cs *c = tracked_dispatch(
            cmd, wr, mode == FS_RAW ? 0x3040 : mode == CLEAR ? 0 : 0x5000,
            mode == IMAGE_WAR ? 2 : 4, mode == ATT_RAW ? 1 : 0);
         if (prior)
            c->sync.dep[vdm].prior = HK_SYNC_GFX;
         else
            c->sync.dep[vdm].cut = r;
         if (mode == CLEAR) {
            c->sync.kind = HK_SYNC_GFX;
            c->sync.cdm_dst_only_img_cmds = 1;
            CHECK(hk_sync_cdm_is_dst_only_img(c, c->sync.kind, false));
         }
         if (mode == TA_BARRIER)
            c->sync.dep_cdm_vdm_ta = c->sync.dep[vdm];
         if (mode == COND)
            c->sync.cdm_read_buf_poisoned = true;
         if (mode == NO_READ_PROOF)
            c->sync.cdm_read_buf_tracked_cmds = 0;
         if (mode == NO_SPLIT)
            q->sync.compute_ta_barriers = false;
         submit(q, cmd);
         const bool full = mode > SWAPCHAIN && mode != VS_WAR &&
                           mode != TA_BARRIER;
         const bool ta = mode > SWAPCHAIN;
         const struct hk_sync_resolved *res = &c->sync.resolved;
         CHECK(res->barrier[vdm] == (full && !prior ? 1 : none));
         CHECK(res->barrier_ta[vdm] == (ta && !prior ? 1 : none));
         CHECK(res->prior[vdm] == (full && prior));
         CHECK(res->prior_ta[vdm] == (ta && prior));
      }
   }
}

static void
test_compute_rewind(void)
{
   enum { DISJOINT, IMG_CLEAR, PRE_GFX, BUF_RAW, BUF_WAR, BUF_WAW, IMG_RAW,
          IMG_WAR, IMG_WAW, PRE_WAR, UNKNOWN, TRANSITIVE, STALE, FLOOR, EVICT };
   for (unsigned mode = DISJOINT; mode <= EVICT; mode++) {
      test_mode = mode;
      struct hk_queue *q = queue_new();
      struct hk_cmd_buffer *cmd = cmd_new();
      struct hk_cs *r = mode == TRANSITIVE ? tracked_render(cmd, 8, true) : NULL;
      const bool pre = mode == PRE_GFX || mode == PRE_WAR;
      struct hk_cs *a = tracked_dispatch(cmd, pre || mode == IMG_CLEAR ? 0 : 0x1000,
                                         mode == IMG_CLEAR ? 0 : 0x2000,
                                         pre ? 0 : 1, pre || mode == IMG_CLEAR ? 0 : 2);
      if (r) {
         a->sync.dep[vdm].cut = r;
         a->sync.cdm_img_access_bloom |= 8;
      }
      if (pre) {
         a->sync.kind = HK_SYNC_GFX | HK_SYNC_GFX_INDIRECT;
         a->sync.indirect_vdm_pre_gfx = true;
         a->sync.indirect_buf_ranges = a->sync.cdm_read_buf_ranges;
         a->sync.indirect_buf_tracked_cmds = 1;
      }
      if (mode == IMG_CLEAR) {
         a->sync.kind = HK_SYNC_GFX;
         a->sync.cdm_dst_only_img_cmds = 1;
      }
      if (mode == UNKNOWN)
         a->sync.cdm_read_buf_tracked_cmds = 0;
      if (mode == FLOOR) {
         submit(q, cmd);
         cmd = cmd_new();
         q->sync.wait_floor[cdm] = 1;
      }
      if (mode == STALE)
         a->sync.cdm_img_access_bloom = UINT64_MAX;
      if (mode == EVICT) {
         for (unsigned k = 0; k < HK_SYNC_RECENT_CDM; ++k)
            node(cmd, true);
      }
      struct hk_cs *b = tracked_dispatch(
         cmd, mode == BUF_WAR || mode == PRE_WAR ? 0x207c :
              mode == BUF_WAW ? 0x107c : mode == TRANSITIVE ? 0x307c : 0x4000,
         mode == BUF_RAW ? 0x1040 : 0x5000,
         mode == IMG_WAR ? 2 : mode == IMG_WAW ? 1 : 4,
         mode == IMG_RAW ? 1 : 16);
      if (mode == FLOOR)
         b->sync.dep[cdm].prior = HK_SYNC_COMPUTE;
      else
         b->sync.dep[cdm].cut = a;
      submit(q, cmd);
      if (mode == FLOOR) {
         CHECK(b->sync.resolved.prior[cdm] == 1);
         continue;
      }
      CHECK(b->sync.resolved.barrier[cdm] == (mode <= PRE_GFX ? none : 1));
   }

   /* An exact prior in the previous submit survives a disjoint suffix. */
   struct hk_queue *q = queue_new();
   struct hk_cmd_buffer *cmd = cmd_new();
   tracked_dispatch(cmd, 0x1000, 0, 0, 0);
   tracked_dispatch(cmd, 0x2000, 0, 0, 0);
   submit(q, cmd);
   cmd = cmd_new();
   barrier(cmd, comp, write_access, comp, read_access);
   struct hk_cs *b = tracked_dispatch(cmd, 0, 0x1040, 0, 0);
   submit(q, cmd);
   CHECK(b->sync.resolved.prior[cdm] == 1);
}

static void
test_render_ta_rewind(void)
{
   enum { DISJOINT, VB, VS_IMAGE, SAME_TILE, OPAQUE, QUERY, TRANSITIVE };
   for (unsigned mode = DISJOINT; mode <= TRANSITIVE; ++mode) {
      test_mode = mode;
      struct hk_cmd_buffer *cmd = cmd_new();
      struct hk_cs *prev = mode == TRANSITIVE ? node(cmd, true) : NULL;
      struct hk_cs *a = tracked_render(cmd, 1, true);
      if (prev)
         a->sync.dep[cdm].cut = prev;
      if (mode == QUERY)
         a->query_access = true;
      if (mode == OPAQUE)
         a->sync.fs_write_buf_tracked_cmds = 0;
      struct hk_cs *b = tracked_render(cmd, mode == SAME_TILE ? 1 : 2, false);
      b->sync.dep[vdm].cut = b->sync.dep_ta[vdm].cut = a;
      if (mode == VB)
         CHECK(hk_sync_va_ranges_add_size(&b->sync.vtx_read_buf_ranges, 0x307c, 4));
      if (mode == VS_IMAGE) {
         b->sync.vtx_images = true;
         b->sync.vtx_img_bloom = 1;
      }
      submit(queue_new(), cmd);
      CHECK(b->sync.resolved.barrier[vdm] == 1);
      CHECK(b->sync.resolved.barrier_ta[vdm] == (mode == DISJOINT ? none : 1));
   }
}

static void
test_vertex_range_detail(void)
{
   struct hk_cmd_buffer *cmd = cmd_new();
   struct hk_cs *r = tracked_render(cmd, 1, false);
   struct hk_sync_va_ranges *base = &r->sync.vtx_read_buf_ranges;
   struct hk_sync_va_ranges wr, scratch;
   const uint64_t start = UINT64_C(0x20000000);
   const unsigned count = 651;
   const uint64_t stride = 0x40000;
   util_dynarray_init(&r->vtx_ranges, ctx);

   /* Insert in reverse order. Touching intervals coalesce but holes remain. */
   for (unsigned i = count; i > 0; --i) {
      const uint64_t addr = start + (i - 1) * stride;
      CHECK(hk_sync_draw_range_add(r, base, addr + 32, 32));
      CHECK(hk_sync_draw_range_add(r, base, addr, 32));
   }
   CHECK(base->coarsened && r->sync.vtx_range_detail);
   CHECK(util_dynarray_num_elements(&r->vtx_ranges, struct hk_sync_va_range) ==
         count + 1);
   for (unsigned i = 0; i < count; ++i) {
      for (unsigned offset = 63; offset <= 128; ++offset) {
         hk_sync_va_ranges_init_exact(&wr);
         CHECK(hk_sync_va_ranges_add_size(&wr, start + i * stride + offset, 1));
         CHECK(hk_sync_cdm_props_disjoint_for_vdm_ta(
                  r, NULL, false, 0, true, 0, 0, true, &wr, base, 0, false, false,
                  false) == (offset == 128));
      }
   }

   /* Cover one of the gaps by bridging adjacent reads with a late insert. */
   CHECK(hk_sync_draw_range_add(r, base, start + 64, stride - 64));
   hk_sync_va_ranges_init_exact(&wr);
   CHECK(hk_sync_va_ranges_add_size(&wr, start + 256, 1));
   CHECK(!hk_sync_cdm_props_disjoint_for_vdm_ta(
      r, NULL, false, 0, true, 0, 0, true, &wr, base, 0, false, false, false));

   /* At the detail limit, the inline summary must still protect the
    * draw that could not be appended. */
   unsigned k = count;
   while (r->sync.vtx_range_detail && k < 5000) {
      CHECK(hk_sync_draw_range_add(r, base, start + k * stride, 64));
      ++k;
   }
   CHECK(!r->sync.vtx_range_detail && base->exact && base->coarsened);
   hk_sync_va_ranges_init_exact(&wr);
   CHECK(hk_sync_va_ranges_add_size(&wr, start + (k - 1) * stride, 1));
   CHECK(!hk_sync_cdm_props_disjoint_for_vdm_ta(
      r, NULL, false, 0, true, 0, 0, true, &wr, base, 0, false, false, false));
   hk_sync_va_ranges_init_exact(&wr);
   CHECK(hk_sync_va_ranges_add_size(&wr, start + 256, 1));

   /* A UAB array alone can overflow the compact summary. Verify a gap and
    * then replace the last descriptor with a one-byte access to that gap. */
   r = tracked_render(cmd, 2, false);
   base = &r->sync.vtx_read_buf_ranges;
   struct hk_descriptor_set_layout *layout =
      rzalloc_size(ctx, sizeof(*layout) + sizeof(layout->binding[0]));
   layout->descriptor_generation = AGX_DESCRIPTOR_GENERATION_9;
   layout->binding_count = 1;
   layout->binding[0] = (struct hk_descriptor_set_binding_layout){
      .type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
      .flags = VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT,
      .stage_flags = VK_SHADER_STAGE_VERTEX_BIT,
      .array_size = count,
      .stride = sizeof(struct hk_buffer_address),
   };
   struct hk_buffer_address *mem =
      rzalloc_array(ctx, struct hk_buffer_address, count);
   for (unsigned i = 0; i < count; ++i)
      mem[i] =
         (struct hk_buffer_address){.base_addr = start + i * stride, .size = 1};
   struct hk_descriptor_set set = {
      .layout = layout,
      .mapped_ptr = mem,
      .size = count * sizeof(*mem),
      .alloc_id = 17,
   };
   CHECK(hk_sync_deferred_buf_sets_add(&r->sync.vtx_uab_buf_sets, &set, 17,
                                       VK_SHADER_STAGE_VERTEX_BIT,
                                       HK_SYNC_BUF_KIND_UBO, UINT64_MAX));
   for (unsigned raw = 0; raw < 2; ++raw) {
      if (raw) {
         mem[count - 1].base_addr = start + 256;
         set.buf_update_gen++;
      }
      const struct hk_sync_va_ranges *reads = hk_sync_resolve_cs_buf_ranges(
         NULL, base, &r->sync.vtx_uab_buf_sets, &scratch);
      CHECK(reads && reads->coarsened &&
            hk_sync_va_ranges_overlap_cl(&wr, reads));
      CHECK(hk_sync_cdm_props_disjoint_for_vdm_ta(r, NULL, false, 0, true, 0, 0, true,
                                                  &wr, reads, 0, false, false,
                                                  false) == !raw);
   }
}

static void
test_brl_transition_cross_cb_hoist(void)
{
   enum {
      BRL_DECOMPRESS,
      BRL_FAST_CLEAR,
      SEM_FLOOR_CDM,
      SEM_FLOOR_VDM,
      SELF_NO_REWIND,
      BUF_VA_ALIAS,
      ALIAS_FD,
      LINEAR,
      UNTRACKED_AX03,
      VS_IMG_RAW,
      ARG_RAW,
      VS_BUF_RAW,
      LATE_DISJOINT,
      LATE_RAW,
      LATE_EMPTY,
      LATE_SATURATED,
      LATE_STATIC_RAW,
      LATE_UNSAFE,
      LATE_MUTABLE,
      LATE_UNUSED,
      LATE_WRITER,
      LATE_STALE,
      LATE_ALIAS,
      LATE_OVERFLOW,
      LATE_UNKNOWN_DRAW,
      LARGE_DISJOINT,
      LARGE_BYTE_RAW,
      LARGE_LINE_RAW,
      LARGE_UAB_RAW,
      NO_OPR,
   };

   for (unsigned mode = BRL_DECOMPRESS; mode <= NO_OPR; ++mode) {
      test_mode = mode;
      struct hk_queue *q = queue_new();
      q->sync.load_hazard_frag_cdm = mode != NO_OPR;

      struct hk_image img = {0};
      img.vk.base.type = VK_OBJECT_TYPE_IMAGE;
      img.vk.image_type = VK_IMAGE_TYPE_2D;
      img.vk.tiling =
         mode == LINEAR ? VK_IMAGE_TILING_LINEAR : VK_IMAGE_TILING_OPTIMAL;
      img.plane_count = 1;
      img.planes[0].addr = 0x620000;
      img.has_buf_va_alias = mode == BUF_VA_ALIAS;
      img.alias_fd = mode == ALIAS_FD;
      const uint64_t bloom = hk_sync_image_bloom(img.planes[0].addr);

      /* Prime prior history when testing cross-queue sem_wait_floor or
       * verifying a brl_transition stream never rewinds its own wait. */
      if (mode == SEM_FLOOR_CDM || mode == SEM_FLOOR_VDM ||
          mode == SELF_NO_REWIND) {
         struct hk_cmd_buffer *pre = cmd_new();
         tracked_dispatch(pre, 0x90000, 0x91000, 0, 0);
         tracked_render(pre, 0x10, false);
         submit(q, pre);
         if (mode == SEM_FLOOR_CDM)
            q->sync.sem_wait_floor[cdm] = q->sync.submitted[cdm];
         else if (mode == SEM_FLOOR_VDM)
            q->sync.sem_wait_floor[vdm] = q->sync.submitted[vdm];
      }

      /* CB 0 (cb=16 shape): C16.2 -> R16.2 -> C16.3 (API CS + brl_transition
       * pre=17 decompress / pre=25 fast clear merged) -> R16.3. */
      struct hk_cmd_buffer *cb16 = cmd_new();
      struct hk_cs *c16_2 = tracked_dispatch(cb16, 0x4000, 0x5000, 0, 0);
      c16_2->sync.kind |= HK_SYNC_XFER | HK_SYNC_GFX_MEM;
      struct hk_cs *r16_2 = tracked_render(cb16, 1, false);
      r16_2->sync.att_bloom = bloom;
      r16_2->sync.dep[cdm].cut = r16_2->sync.dep_ta[cdm].cut = c16_2;

      const bool large = mode >= LARGE_DISJOINT && mode <= LARGE_UAB_RAW;
      const uint64_t vb = 0x10000000;
      const uint64_t gap = vb + 0x8000;
      const uint64_t c16_3_wr = mode == ARG_RAW          ? 0x707c
                                : mode == VS_BUF_RAW     ? 0x107c
                                : mode == LARGE_BYTE_RAW ? vb + 63
                                : mode == LARGE_LINE_RAW ? vb + 124
                                : large                  ? gap
                                                         : 0x8000;
      struct hk_cs *c16_3 = tracked_dispatch(cb16, c16_3_wr, 0x8800, 0, 0);
      c16_3->stats.cmds = 14;
      c16_3->sync.cdm_write_img_cmds = c16_3->sync.cdm_img_access_cmds = 14;
      c16_3->sync.cdm_write_img_tile_tracked_cmds = 14;
      c16_3->sync.cdm_read_buf_tracked_cmds =
         c16_3->sync.cdm_write_buf_tracked_cmds = 14;
      c16_3->sync.dep[vdm].cut = r16_2;
      c16_3->sync.dep[cdm].cut = c16_2;

      /* Record a brl_transition CDM stream (pre=17 decompress or pre=25 clear)
       * and merge it into C16.3 just like hk_cmd_buffer_merge_cdm_streams(). */
      brl_sync_transition_prepare(cb16, HK_SYNC_GFX);
      brl_sync_transition_begin(cb16);
      struct hk_cs *tr = rzalloc(ctx, struct hk_cs);
      tr->type = HK_CS_CDM;
      list_addtail(&tr->node, &cb16->control_streams);
      cb16->current_cs.cs = tr;
      hk_sync_stream_created(cb16, tr, &cb16->current_cs.cs, true);
      if (mode == UNTRACKED_AX03) {
         tr->stats.cmds++;
      } else {
         struct hk_sync_cdm_write_scope scope;
         hk_sync_note_cdm_image_write_begin(cb16, &scope);
         tr->stats.cmds++;
         hk_sync_note_cdm_image_write_end_ex(cb16, &scope, &img,
                                             mode != BRL_FAST_CLEAR, false,
                                             mode != BRL_FAST_CLEAR);
      }
      cb16->current_cs.cs = NULL;
      brl_sync_transition_end(cb16, HK_SYNC_ALL);

      if (mode == SELF_NO_REWIND) {
         /* Standalone tracked brl_transition stream with disjoint earlier
          * work: it must still keep its own CDM/VDM waits (never self-rewind). */
         tr->sync.dep[cdm].cut = c16_3;
         tr->sync.dep[vdm].cut = r16_2;
         struct hk_cmd_buffer *cbs[] = {cb16};
         struct hk_sync_resolved res[4] = {0};
         hk_sync_assign_submit_slots(cb16);
         CHECK(hk_sync_resolve_submit(q, cbs, 1, false, false, 0, res));
         CHECK(tr->sync.brl_transition);
         CHECK(tr->sync.cdm_img_access_cmds == tr->stats.cmds);
         CHECK(res[3].barrier[cdm] == 2);
         CHECK(res[3].barrier[vdm] == 1);
         continue;
      }

      hk_sync_merge(cb16, c16_3, tr);
      c16_3->stats.cmds += tr->stats.cmds;
      list_del(&tr->node);
      CHECK(c16_3->sync.brl_transition);

      const bool dst_tracked = mode != BUF_VA_ALIAS && mode != ALIAS_FD &&
                               mode != LINEAR && mode != UNTRACKED_AX03;
      const bool sem_floor_active =
         mode == SEM_FLOOR_CDM || mode == SEM_FLOOR_VDM;
      const bool rec_exact = dst_tracked && !sem_floor_active;
      /* A compressed-only metadata clear can prove its writes even
       * when the helper does not certify its reads. */
      CHECK((c16_3->sync.cdm_img_access_cmds == 15) ==
            (dst_tracked && mode != BRL_FAST_CLEAR));
      CHECK((c16_3->sync.cdm_write_img_cmds == 15) == dst_tracked);
      CHECK((c16_3->sync.cdm_write_buf_tracked_cmds == 15) == dst_tracked);

      struct hk_sync_cdm_rec rec;
      hk_sync_cdm_record(&rec, &q->sync, q->sync.submitted[cdm] + 2, 0, 0, 0,
                         c16_3, c16_3->sync.kind, false);
      CHECK(rec.buf_write_exact == rec_exact);
      CHECK(rec.write_img_exact == rec_exact);
      if (rec_exact)
         CHECK(rec.write_img_bloom == bloom);
      if (mode == BRL_FAST_CLEAR)
         CHECK(!rec.img_access_exact && !rec.buf_read_exact);

      struct hk_cs *r16_3 = tracked_render(cb16, 2, false);
      r16_3->sync.att_bloom = bloom;
      r16_3->sync.dep[cdm].cut = r16_3->sync.dep_ta[cdm].cut = c16_3;

      /* CB 1 (cb=17 shape): indirect VDM pre_gfx P + MainFwd render R_main. */
      struct hk_cmd_buffer *cb17 = cmd_new();
      struct hk_cs *p = tracked_dispatch(cb17, 0, 0x7000, 0, 0);
      p->sync.kind = HK_SYNC_GFX | HK_SYNC_GFX_MEM;
      p->sync.indirect_vdm_pre_gfx = true;
      p->sync.pre_gfx_no_img_sync = true;
      p->sync.indirect_buf_ranges = p->sync.cdm_read_buf_ranges;
      p->sync.indirect_buf_tracked_cmds = 1;
      struct hk_cs *r_main = tracked_render(cb17, 4, true);
      r_main->sync.att_bloom = bloom;
      r_main->sync.dep[cdm].cut = r_main->sync.dep_ta[cdm].cut = p;
      if (mode == VS_IMG_RAW) {
         r_main->sync.vtx_images = true;
         r_main->sync.vtx_img_bloom = bloom;
      }

      struct hk_descriptor_set_layout *layout =
         rzalloc_size(ctx, sizeof(*layout) + sizeof(layout->binding[0]));
      layout->descriptor_generation = AGX_DESCRIPTOR_GENERATION_9;
      layout->binding_count = 1;
      layout->binding[0] = (struct hk_descriptor_set_binding_layout){
         .type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
         .flags = VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT,
         .stage_flags = VK_SHADER_STAGE_VERTEX_BIT,
         .array_size = 1,
      };
      struct hk_descriptor_set set = {.layout = layout, .alloc_id = 19};
      struct hk_buffer_address ubo = {.base_addr = 0x70000000, .size = 64};
      if (mode >= LATE_DISJOINT && mode <= LATE_UNKNOWN_DRAW) {
         /* Record an empty set, then update between recording and submit.
          * A second unresolved draw must invalidate the entire proof. */
         layout->has_uab_vs_images = true;
         struct hk_graphics_state *gfx = &cb17->state.gfx;
         /* hk_bound_hw_vs indexes the flexible variants array. */
         struct hk_api_shader *api =
            rzalloc_size(ctx, sizeof(*api) +
                              HK_VS_VARIANTS * sizeof(api->variants[0]));
         gfx->shaders[MESA_SHADER_VERTEX] = api;
         struct hk_shader *hw = hk_bound_hw_vs(gfx);
         hw->info.reads_images = true;
         hw->info.reads_img_dims = HK_IMG_DIM_2D;
         hw->info.img_read_sets_mask = BITFIELD_BIT(3);
         gfx->descriptors.sets[3] = &set;
         gfx->descriptors.bound_sets_mask = BITFIELD_BIT(3);
         enum agx_chip saved = dev->dev.chip;
         dev->dev.chip = AGX_CHIP_G17P;
         hk_note_pre_raster_images(cb17, r_main);
         CHECK(r_main->sync.vtx_images && r_main->sync.vtx_img_deferred);
         CHECK(!hk_sync_resolve_vtx_img_bloom(&r_main->sync));
         set.vs_img_bloom = bloom == 1 ? 2 : 1;
         CHECK(hk_sync_resolve_vtx_img_bloom(&r_main->sync) ==
               set.vs_img_bloom);
         if (mode == LATE_RAW)
            set.vs_img_bloom |= bloom;
         if (mode == LATE_EMPTY)
            set.vs_img_bloom = 0;
         if (mode == LATE_SATURATED)
            set.vs_img_bloom = UINT64_MAX;
         if (mode == LATE_STATIC_RAW) {
            struct hk_descriptor_set_layout *fixed =
               rzalloc(ctx, struct hk_descriptor_set_layout);
            struct hk_descriptor_set *other =
               rzalloc(ctx, struct hk_descriptor_set);
            other->layout = fixed;
            other->vs_img_bloom = bloom;
            gfx->descriptors.sets[3] = other;
            hk_note_pre_raster_images(cb17, r_main);
            CHECK(hk_sync_resolve_vtx_img_bloom(&r_main->sync) ==
                  (set.vs_img_bloom | bloom));
         }
         if (mode == LATE_UNSAFE)
            set.vs_img_unsafe = true;
         if (mode == LATE_MUTABLE)
            layout->binding[0].type = VK_DESCRIPTOR_TYPE_MUTABLE_EXT;
         if (mode == LATE_UNUSED)
            layout->binding[0].flags |=
               VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT;
         if (mode == LATE_WRITER)
            set.uab_vs_img_writers = 1;
         if (mode == LATE_STALE)
            set.alloc_id++;
         if (mode == LATE_ALIAS)
            set.vs_img_alias_state = HK_VS_IMG_ALIAS_UNSAFE;
         if (mode == LATE_OVERFLOW) {
            for (unsigned k = 0; k < HK_SYNC_MAX_DEFERRED_IMG_SETS; k++) {
               struct hk_descriptor_set *next =
                  rzalloc(ctx, struct hk_descriptor_set);
               *next = set;
               gfx->descriptors.sets[3] = next;
               hk_note_pre_raster_images(cb17, r_main);
            }
         }
         if (mode == LATE_UNKNOWN_DRAW) {
            gfx->descriptors.buffer_active = BITFIELD_BIT(3);
            hk_note_pre_raster_images(cb17, r_main);
         }
         dev->dev.chip = saved;
         if (mode != LATE_DISJOINT && mode != LATE_RAW &&
             mode != LATE_STATIC_RAW)
            CHECK(!hk_sync_resolve_vtx_img_bloom(&r_main->sync));
      }
      if (large) {
         struct hk_sync_va_ranges *v = &r_main->sync.vtx_read_buf_ranges;
         util_dynarray_init(&r_main->vtx_ranges, ctx);
         r_main->stats.cmds = 651;
         r_main->sync.vtx_read_buf_tracked_cmds = 651;
         r_main->sync.fs_read_buf_tracked_cmds = 651;
         r_main->sync.fs_write_buf_tracked_cmds = 651;
         for (unsigned k = 0; k < 651; ++k) {
            const uint64_t addr = vb + k * UINT64_C(0x10000);
            CHECK(hk_sync_draw_range_add(r_main, v, addr, 64));
         }
         CHECK(r_main->sync.vtx_range_detail);
         CHECK(util_dynarray_num_elements(&r_main->vtx_ranges,
                                          struct hk_sync_va_range) == 652);
         CHECK(
            hk_sync_va_ranges_overlap_cl(v, &c16_3->sync.cdm_write_buf_ranges));
         layout->binding[0].type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
         layout->binding[0].stride = sizeof(ubo);
         set.mapped_ptr = &ubo;
         set.size = sizeof(ubo);
         CHECK(hk_sync_deferred_buf_sets_add(
            &r_main->sync.vtx_uab_buf_sets, &set, set.alloc_id,
            VK_SHADER_STAGE_VERTEX_BIT, HK_SYNC_BUF_KIND_UBO, UINT64_MAX));
         if (mode == LARGE_UAB_RAW)
            ubo.base_addr = gap;
      }

      struct hk_cmd_buffer *cmds[] = {cb16, cb17};
      struct hk_sync_resolved res[6] = {0};
      uint32_t emit[6] = {0};
      const uint64_t base[HK_SYNC_NUM_SQ] = {
         q->sync.submitted[vdm],
         q->sync.submitted[cdm],
      };
      hk_sync_assign_submit_slots(cb16);
      hk_sync_assign_submit_slots(cb17);
      CHECK(hk_sync_resolve_submit(q, cmds, 2, false, false, 0, res));

      /* When C16.3 is exact and disjoint from P's indirect args, P rewinds
       * past C16.3 (and C16.2) during resolve_exact_pre_gfx(). */
      if (rec_exact && mode != ARG_RAW)
         CHECK(res[4].barrier[cdm] == none);
      else
         CHECK(res[4].barrier[cdm] == 2);

      const unsigned moved =
         hk_sync_hoist_pre_gfx_cdms(&q->sync, cmds, 2, base, 3, 3, res, 6, NULL,
                                    false, false, false, false, false, emit);
      if (mode == BRL_DECOMPRESS || mode == BRL_FAST_CLEAR ||
          mode == LATE_DISJOINT || mode == LARGE_DISJOINT) {
         CHECK(moved == 1 && emit[0] == 4);
         CHECK(res[4].index == 1 && res[0].index == 2 && res[2].index == 3);
         CHECK(res[5].barrier_ta[cdm] == 1 && res[5].barrier[cdm] == 3);
         CHECK(res[5].ta_split);
      } else {
         CHECK(moved == 0 && emit[0] == 0);
         CHECK(res[5].barrier_ta[cdm] == 3);
      }
   }
}

static void
test_dispatch_reads(void)
{
   struct hk_cmd_buffer *cmd = cmd_new();
   struct hk_api_shader *api = rzalloc(ctx, struct hk_api_shader);
   struct hk_shader *s = rzalloc(ctx, struct hk_shader);
   api->no_physical_access = true;
   s->info.stage = MESA_SHADER_COMPUTE;
   s->info.buf_sets_valid = true;
   struct hk_cs *c = node(cmd, true);
   c->stats.cmds = 1;
   hk_sync_note_cdm_dispatch_writes(cmd, c, api, s, false, 1, true, 0,
                                    0x1000, 0x100c);
   CHECK(hk_sync_cdm_buf_read_exact(c, c->sync.kind, false));
   CHECK(c->sync.cdm_read_buf_ranges.count == 1);
   CHECK(c->sync.cdm_read_buf_ranges.r[0].hi == 0x100c);
   c->stats.cmds++;
   hk_sync_note_cdm_dispatch_writes(cmd, c, api, s, false, 1, true, 0, 1, 0);
   CHECK(!hk_sync_cdm_buf_read_exact(c, c->sync.kind, false));

   struct hk_sync_va_ranges a, b;
   hk_sync_va_ranges_init_exact(&a);
   hk_sync_va_ranges_init_exact(&b);
   CHECK(hk_sync_va_ranges_add(&a, UINT64_MAX - 3, UINT64_MAX));
   CHECK(hk_sync_va_ranges_add(&b, UINT64_MAX - 127, UINT64_MAX - 126));
   CHECK(hk_sync_va_ranges_overlap_cl(&a, &b));
   hk_sync_va_ranges_init_exact(&b);
   CHECK(hk_sync_va_ranges_add(&b, UINT64_MAX - 128, UINT64_MAX - 127));
   CHECK(!hk_sync_va_ranges_overlap_cl(&a, &b));
   hk_sync_va_ranges_poison(&a);
   CHECK(hk_sync_va_ranges_overlap_cl(&a, &b));
}


static void
test_bare_stamp_carrier_skip(void)
{
   /* 1a. Render TA skips a bare stamp carrier when the consumer does not
    * need absorbed stamp VDM waits and is disjoint from the carrier's render
    * wait; query/timestamp consumers and colliding VS image reads stay
    * fail-closed. */
   enum { TA_OK, TA_QUERY, TA_TS_START, TA_TS_VTX_END, TA_G17P_TS, TA_VS_COLLIDE };
   for (unsigned mode = TA_OK; mode <= TA_VS_COLLIDE; ++mode) {
      test_mode = mode;
      struct hk_queue *q = queue_new();
      struct hk_cmd_buffer *cmd = cmd_new();
      struct hk_cs *r_sh = tracked_render(cmd, 1, false);
      struct hk_cs *s = node(cmd, true);
      s->sync.kind = HK_SYNC_STAMP;
      s->timestamp.end.handle = 1;
      s->sync.dep[vdm].cut = r_sh;
      struct hk_cs *r_q = tracked_render(cmd, 2, false);
      r_q->sync.dep[cdm].cut = r_q->sync.dep_ta[cdm].cut = s;
      if (mode == TA_QUERY)
         r_q->query_access = true;
      if (mode == TA_TS_START)
         r_q->timestamp.start.handle = 2;
      if (mode == TA_TS_VTX_END)
         r_q->timestamp.vtx_end.handle = 2;
      if (mode == TA_G17P_TS)
         r_q->g17p_timestamp_query = true;
      if (mode == TA_VS_COLLIDE) {
         r_q->sync.vtx_images = true;
         r_q->sync.vtx_img_bloom = 1;
      }
      submit(q, cmd);
      CHECK(r_q->sync.resolved.barrier[cdm] == 1);
      if (mode == TA_OK) {
         CHECK(r_q->sync.resolved.barrier_ta[cdm] == none);
         CHECK(r_q->sync.resolved.barrier_ta[vdm] == none);
         CHECK(r_q->sync.resolved.ta_split);
      } else {
         CHECK(r_q->sync.resolved.barrier_ta[cdm] == 1);
      }
   }

   /* 1b. Compute rewind skips an image compute stream AND an earlier bare
    * stamp carrier for a pure-buffer non-query compute consumer, but stops
    * at the bare stamp carrier when the consumer accesses queries/timestamps. */
   enum { CDM_OK, CDM_QUERY, CDM_TS_START };
   for (unsigned mode = CDM_OK; mode <= CDM_TS_START; ++mode) {
      test_mode = 10 + mode;
      struct hk_queue *q = queue_new();
      struct hk_cmd_buffer *cmd = cmd_new();
      struct hk_cs *r_sh = tracked_render(cmd, 1, false);
      struct hk_cs *s = node(cmd, true);
      s->sync.kind = HK_SYNC_STAMP;
      s->timestamp.end.handle = 1;
      s->sync.dep[vdm].cut = r_sh;
      struct hk_cs *c_img = tracked_dispatch(cmd, 0, 0x9000, 2, 1);
      c_img->sync.dep[vdm].cut = r_sh;
      c_img->sync.dep[cdm].cut = s;
      struct hk_cs *c_buf = tracked_dispatch(cmd, 0x4000, 0x5000, 0, 0);
      c_buf->sync.dep[cdm].cut = c_img;
      if (mode == CDM_QUERY)
         c_buf->query_access = true;
      if (mode == CDM_TS_START)
         c_buf->timestamp.start.handle = 2;
      submit(q, cmd);
      if (mode == CDM_OK) {
         CHECK(c_buf->sync.resolved.barrier[cdm] == none);
         CHECK(c_buf->sync.resolved.barrier[vdm] == none);
      } else {
         /* Query/timestamp consumers fail closed at rewind_compute_deps()
          * and keep the full dependency chain (both c_img and s). */
         CHECK(c_buf->sync.resolved.barrier[cdm] == 2);
      }
   }

   /* 1c. resolve_exact_pre_gfx skips a bare stamp carrier when the carrier's
    * render wait is buffer-disjoint from the indirect args, and stops when
    * the render writes the indirect buffer. */
   for (unsigned collide = 0; collide < 2; ++collide) {
      test_mode = 20 + collide;
      struct hk_queue *q = queue_new();
      struct hk_cmd_buffer *cmd = cmd_new();
      struct hk_cs *r_sh = tracked_render(cmd, 1, collide != 0);
      if (collide)
         CHECK(hk_sync_va_ranges_add_size(&r_sh->sync.fs_write_buf_ranges,
                                          0x7000, 16));
      struct hk_cs *s = node(cmd, true);
      s->sync.kind = HK_SYNC_STAMP;
      s->timestamp.end.handle = 1;
      s->sync.dep[vdm].cut = r_sh;
      struct hk_cs *p = tracked_dispatch(cmd, 0, 0x7000, 0, 0);
      p->sync.kind = HK_SYNC_GFX | HK_SYNC_GFX_MEM;
      p->sync.indirect_vdm_pre_gfx = true;
      p->sync.pre_gfx_no_img_sync = true;
      p->sync.indirect_buf_ranges = p->sync.cdm_read_buf_ranges;
      p->sync.indirect_buf_tracked_cmds = 1;
      p->sync.dep[cdm].cut = s;
      submit(q, cmd);
      CHECK(p->sync.resolved.barrier[cdm] == (collide ? 1 : none));
      CHECK(p->sync.resolved.barrier[vdm] == none);
   }
}

static void
test_image_buf_cdm_split_and_merge(void)
{
   const enum agx_chip saved_chip = dev->dev.chip;
   dev->dev.chip = AGX_CHIP_G16G;

   /* Split pure-buffer stream before a VDM-waiting image compute dispatch. */
   struct hk_cmd_buffer *cmd = cmd_new();
   struct hk_cs *r_sh = tracked_render(cmd, 1, false);
   struct hk_cs *c_a = tracked_dispatch(cmd, 0x20000, 0x21000, 0, 0);
   cmd->current_cs.cs = c_a;
   /* No pending VDM dependency -> must not split. */
   hk_sync_maybe_split_image_buf_cs(cmd, true, true);
   CHECK(cmd->current_cs.cs == c_a);
   /* Add a VDM -> compute barrier -> must split before image compute. */
   barrier(cmd, fs, write_access, comp, read_access);
   hk_sync_maybe_split_image_buf_cs(cmd, true, true);
   CHECK(cmd->current_cs.cs == NULL);

   /* Split VDM-waiting image compute before pure-buffer compute (even while
    * xfer_upload_recording is active), but do NOT split before another
    * image-accessing dispatch or a transfer-only copy (incoming_is_compute=false,
    * e.g. CB14 0e5d9124:w38 before f31f0fb6 cull). */
   struct hk_cs *c_b = tracked_dispatch(cmd, 0, 0x30000, 4, 1);
   c_b->sync.dep[vdm].cut = r_sh;
   cmd->current_cs.cs = c_b;
   hk_sync_maybe_split_image_buf_cs(cmd, true, true);
   CHECK(cmd->current_cs.cs == c_b);
   hk_sync_maybe_split_image_buf_cs(cmd, false, false);
   CHECK(cmd->current_cs.cs == c_b);
   cmd->state.xfer_upload_recording = true;
   hk_sync_maybe_split_image_buf_cs(cmd, false, true);
   cmd->state.xfer_upload_recording = false;
   CHECK(cmd->current_cs.cs == NULL);

   /* Do NOT split a transfer-only image upload stream while it still holds
    * unflushed/deferred transfer writes (closing it early would force a
    * spurious mid-CB visibility flush via hk_cdm_end_stream_flush()); once
    * flushed, splitting before pure-buffer compute is allowed. */
   {
      struct hk_cmd_buffer *cmd_xfer = cmd_new();
      struct hk_cs *c_xfer_img = tracked_dispatch(cmd_xfer, 0, 0x32000, 8, 1);
      c_xfer_img->sync.kind = HK_SYNC_XFER | HK_SYNC_GFX_MEM;
      c_xfer_img->sync.dep[vdm].prior = HK_SYNC_GFX;
      c_xfer_img->has_unflushed_xfer_write = true;
      cmd_xfer->current_cs.cs = c_xfer_img;
      hk_sync_maybe_split_image_buf_cs(cmd_xfer, false, true);
      CHECK(cmd_xfer->current_cs.cs == c_xfer_img);
      c_xfer_img->has_unflushed_xfer_write = false;
      c_xfer_img->pending_xfer_visibility_flush = true;
      hk_sync_maybe_split_image_buf_cs(cmd_xfer, false, true);
      CHECK(cmd_xfer->current_cs.cs == c_xfer_img);
      c_xfer_img->pending_xfer_visibility_flush = false;
      hk_sync_maybe_split_image_buf_cs(cmd_xfer, false, true);
      CHECK(cmd_xfer->current_cs.cs == NULL);
   }

   /* EndCommandBuffer merge gate preserves the split in both directions for
    * exact-tracked pure-buffer compute streams, and allows merge when no VDM
    * wait or when the pure-buffer side is untracked. */
   struct hk_cs *c_c = tracked_dispatch(cmd, 0x40000, 0x20000, 0, 0);
   c_c->sync.dep[vdm].cut = NULL;
   CHECK(hk_sync_merge_delays(cmd, c_a, c_b));
   CHECK(hk_sync_merge_delays(cmd, c_b, c_c));

   /* Lead 1a <= 64 stream-cap filter: transfer-only pure-buffer micro-copies
    * (no HK_SYNC_COMPUTE) AFTER a VDM-waiting image compute stream re-merge
    * instead of fragmenting submissions past the 64-stream cap. */
   struct hk_cs *c_xfer_after = tracked_dispatch(cmd, 0x45000, 0x46000, 0, 0);
   c_xfer_after->sync.kind = HK_SYNC_XFER | HK_SYNC_GFX_MEM;
   c_xfer_after->sync.dep[vdm].cut = NULL;
   CHECK(!hk_sync_merge_delays(cmd, c_b, c_xfer_after));

   struct hk_cmd_buffer *cmd_novdm = cmd_new();
   struct hk_cs *c_b_novdm = tracked_dispatch(cmd_novdm, 0, 0x30000, 4, 1);
   struct hk_cs *c_c_novdm = tracked_dispatch(cmd_novdm, 0x40000, 0x20000, 0, 0);
   CHECK(!hk_sync_merge_delays(cmd_novdm, c_b_novdm, c_c_novdm));

   struct hk_cs *c_c_untracked = tracked_dispatch(cmd, 0x40000, 0x20000, 0, 0);
   c_c_untracked->sync.dep[vdm].cut = NULL;
   c_c_untracked->sync.cdm_read_buf_tracked_cmds = 0;
   CHECK(!hk_sync_merge_delays(cmd, c_b, c_c_untracked));

   /* CB02 i=1 -> i=2 useless split elimination vs stronger VDM wait:
    * When pre-image pure-buffer compute shares the exact same prior-only VDM
    * dependency as the following image compute and there is no later
    * pure-buffer compute in the cluster, re-merge instead of wasting a stream.
    * When image compute adds a stronger prior or a local VDM cut (CB16 pre-R3),
    * keep the split. */
   {
      struct hk_cmd_buffer *cmd_eq = cmd_new();
      struct hk_cs *c_pre = tracked_dispatch(cmd_eq, 0x20000, 0x21000, 0, 0);
      c_pre->sync.dep[vdm].prior = HK_SYNC_GFX;
      struct hk_cs *c_img = tracked_dispatch(cmd_eq, 0, 0x30000, 4, 1);
      c_img->sync.dep[vdm].prior = HK_SYNC_GFX;
      CHECK(!hk_sync_merge_delays(cmd_eq, c_pre, c_img));

      c_img->sync.dep[vdm].prior = HK_SYNC_GFX | HK_SYNC_XFER;
      CHECK(hk_sync_merge_delays(cmd_eq, c_pre, c_img));
   }

   /* CB14 0e5d9124#1 -> 509e4b94 -> CB14 cull:
    * 1) Record-time split fires even for 1-cmd render_pack_compute_internal
    *    pure-buffer transfer when pure-buffer tracked.
    * 2) Merge gate keeps the pre-image transfer split ONLY when a later
    *    pure-buffer compute stream in the same cluster (before the next VDM)
    *    overlaps its buffer ranges on 128B CL (or has deferred UAB buffer
    *    sets); disjoint or VDM-separated clusters re-merge cleanly. */
   {
      struct hk_cmd_buffer *cmd_cb14 = cmd_new();
      struct hk_cs *c_copy = tracked_dispatch(cmd_cb14, 0x50000, 0x51000, 0, 0);
      c_copy->sync.kind = HK_SYNC_XFER | HK_SYNC_GFX_MEM;
      c_copy->render_pack_compute_internal = true;
      cmd_cb14->current_cs.cs = c_copy;
      barrier(cmd_cb14, fs, write_access, comp, read_access);
      hk_sync_maybe_split_image_buf_cs(cmd_cb14, true, true);
      CHECK(cmd_cb14->current_cs.cs == NULL);

      struct hk_cs *c_509 = tracked_dispatch(cmd_cb14, 0, 0x60000, 4, 1);
      c_509->sync.dep[vdm].prior = HK_SYNC_GFX;
      c_509->sync.dep[cdm].cut = c_copy;
      /* No later pure-buffer compute yet -> transfer re-merges. */
      CHECK(!hk_sync_merge_delays(cmd_cb14, c_copy, c_509));

      /* Add a VA-disjoint later pure-buffer compute -> still re-merges. */
      struct hk_cs *c_disj = tracked_dispatch(cmd_cb14, 0x70000, 0x71000, 0, 0);
      CHECK(!hk_sync_merge_delays(cmd_cb14, c_copy, c_509));

      /* Make it overlap c_copy's write on the same 128B CL -> stays split! */
      CHECK(hk_sync_va_ranges_add_size(&c_disj->sync.cdm_read_buf_ranges,
                                       0x50040, 4));
      CHECK(hk_sync_merge_delays(cmd_cb14, c_copy, c_509));

      /* If a VDM render separates c_509 and the overlapping compute, stop at
       * the VDM boundary -> re-merges. */
      struct hk_cmd_buffer *cmd_sep = cmd_new();
      struct hk_cs *s_copy = tracked_dispatch(cmd_sep, 0x50000, 0x51000, 0, 0);
      s_copy->sync.kind = HK_SYNC_XFER | HK_SYNC_GFX_MEM;
      struct hk_cs *s_509 = tracked_dispatch(cmd_sep, 0, 0x60000, 4, 1);
      s_509->sync.dep[vdm].prior = HK_SYNC_GFX;
      s_509->sync.dep[cdm].cut = s_copy;
      tracked_render(cmd_sep, 2, false);
      tracked_dispatch(cmd_sep, 0x70000, 0x50000, 0, 0);
      CHECK(!hk_sync_merge_delays(cmd_sep, s_copy, s_509));
   }

   dev->dev.chip = saved_chip;
}

static void
test_cross_cb_vtx_consumer_cut_split(void)
{
   const enum agx_chip saved_chip = dev->dev.chip;
   dev->dev.chip = AGX_CHIP_G16G;

   /* Lead 3b: Cross-CB vertex consumer-cut split (CB16 C3 -> CB17 MainFwd TA).
    * Modes:
    *   OK               : GPU-published UBO copy triggers consumer-cut split;
    *                      C_copy re-merges into C_mid (preserving flag), C_tail
    *                      stays split, CB17 pre_gfx hoists ahead of C_tail and
    *                      MainFwd TA skips C_tail.
    *   NEG_CPU_COPY     : copy src is VA-disjoint from C_mid SSBO write
    *                      (CB18 C1 CPU staging) -> no publish, no split!
    *   NEG_FILL_NO_SRC  : pure fill (src_range_count == 0, CB18 C2) -> no split!
    *   NEG_TAIL_UBO_RAW : C_tail writes MainFwd's UBO (RAW) -> pre_gfx & TA
    *                      must NOT skip C_tail.
    *   NEG_TAIL_VTX_IMG : MainFwd vertex shader reads C_tail's image -> TA
    *                      must NOT skip C_tail. */
   enum {
      OK,
      NEG_CPU_COPY,
      NEG_FILL_NO_SRC,
      NEG_TAIL_UBO_RAW,
      NEG_TAIL_VTX_IMG,
   };
   const VkPipelineStageFlags2 xfer = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
   const VkAccessFlags2 xfer_wr = VK_ACCESS_2_TRANSFER_WRITE_BIT;
   const VkAccessFlags2 ubo_rd = VK_ACCESS_2_UNIFORM_READ_BIT;

   for (unsigned mode = OK; mode <= NEG_TAIL_VTX_IMG; ++mode) {
      test_mode = 100 + mode;
      struct hk_queue *q = queue_new();

      /* CB16: R3 -> C_mid (image compute writing SSBO 0x50000) -> 0e5d9124
       *       copy (0x50000 -> 0x60000) -> barrier(XFER->VS|COMP) -> C_tail */
      struct hk_cmd_buffer *cb16 = cmd_new();
      struct hk_cs *r3 = tracked_render(cb16, 1, false);
      struct hk_cs *c_mid = tracked_dispatch(cb16, 0x50000, 0x30000, 4, 1);
      c_mid->sync.dep[vdm].cut = r3;
      cb16->current_cs.cs = c_mid;

      /* Record 0e5d9124 pure-buffer copy in the same stream as C_mid:
       * transfer-only copy does NOT split a VDM-waiting image compute stream,
       * and hk_sync_note_cdm_xfer_buf_rw_end() detects GPU publication via
       * same_cs directly on c_mid. */
      struct hk_sync_cdm_write_scope scope;
      hk_sync_cdm_write_scope_begin(cb16, &scope);
      hk_sync_maybe_split_image_buf_cs(cb16, false, false);
      CHECK(cb16->current_cs.cs == c_mid);

      cb16->sync.xfer_depth = 1;
      cb16->sync.xfer_dst.pure_buf_xfer = true;
      cb16->sync.xfer_dst.img_bloom_known = true;
      cb16->sync.xfer_dst.img_bloom = 0;
      hk_sync_check_cs(cb16);
      CHECK(cb16->current_cs.cs == c_mid);
      c_mid->stats.cmds++;
      const struct hk_sync_va_range dst_r = {.lo = 0x60000, .hi = 0x60100};
      const struct hk_sync_va_range src_r = {
         .lo = mode == NEG_CPU_COPY ? 0x90000 : 0x50000,
         .hi = mode == NEG_CPU_COPY ? 0x90100 : 0x50100,
      };
      hk_sync_note_cdm_xfer_buf_rw_end(
         cb16, &scope, true, &dst_r, 1, mode != NEG_FILL_NO_SRC,
         mode == NEG_FILL_NO_SRC ? NULL : &src_r,
         mode == NEG_FILL_NO_SRC ? 0 : 1);
      cb16->sync.xfer_depth = 0;
      cb16->sync.xfer_dst.pure_buf_xfer = false;

      if (mode == NEG_CPU_COPY || mode == NEG_FILL_NO_SRC) {
         CHECK(!c_mid->sync.cdm_gpu_buf_publish);
      } else {
         CHECK(c_mid->sync.cdm_gpu_buf_publish);
      }

      /* Barrier: TRANSFER_WRITE -> VERTEX_SHADER|UNIFORM_READ + COMPUTE.
       * Note COMPUTE is in dstStageMask so next_waits_on_cs == true for C_tail! */
      barrier(cb16, xfer, xfer_wr, vs | comp, ubo_rd | read_access);

      /* Next compute dispatch (74376322) runs hk_sync_check_cs(). */
      hk_sync_check_cs(cb16);
      if (mode == NEG_CPU_COPY || mode == NEG_FILL_NO_SRC) {
         /* Non-GPU-published copy/fill must NOT split when next_waits_on_cs. */
         CHECK(cb16->current_cs.cs == c_mid);
         CHECK(!c_mid->sync.cdm_vtx_consumer_cut);
         continue;
      }

      CHECK(cb16->current_cs.cs == NULL);
      CHECK(c_mid->sync.cdm_vtx_consumer_cut);

      /* Record C_tail (LUT image compute, 280us). */
      const uint64_t tail_wr = mode == NEG_TAIL_UBO_RAW ? 0x60040 : 0;
      struct hk_cs *c_tail = tracked_dispatch(cb16, tail_wr, 0x70000, 8, 0);
      c_tail->sync.cdm_pure_opt_img_cmds = tail_wr ? 0 : 1;
      c_tail->sync.cdm_write_img_dims = HK_IMG_DIM_2D;
      c_tail->sync.cdm_write_img_bloom = 8;
      c_tail->sync.dep[cdm].cut = c_mid;

      /* C_tail is in the trailing compute tail of CB16 -> stays split from
       * C_mid because of cdm_vtx_consumer_cut! */
      CHECK(hk_sync_merge_delays(cb16, c_mid, c_tail));

      /* Cross-CB visibility barrier at end of CB16. */
      barrier(cb16, comp | xfer, write_access | xfer_wr, vs | fs,
              ubo_rd | read_access);

      /* CB17: pre_gfx (indirect args at 0x60000) + MainFwd (reads UBO 0x60000). */
      struct hk_cmd_buffer *cb17 = cmd_new();
      struct hk_cs *p17 = tracked_dispatch(cb17, 0, 0x60000, 0, 0);
      p17->sync.kind = HK_SYNC_GFX | HK_SYNC_GFX_MEM;
      p17->sync.indirect_vdm_pre_gfx = true;
      p17->sync.pre_gfx_no_img_sync = true;
      p17->sync.indirect_buf_ranges = p17->sync.cdm_read_buf_ranges;
      p17->sync.indirect_buf_tracked_cmds = 1;
      p17->sync.dep[cdm].prior = HK_SYNC_COMPUTE | HK_SYNC_XFER;

      struct hk_cs *r_main = tracked_render(cb17, 16, false);
      CHECK(hk_sync_va_ranges_add_size(&r_main->sync.vtx_read_buf_ranges,
                                       0x60000, 16));
      r_main->sync.dep[cdm].cut = r_main->sync.dep_ta[cdm].cut = p17;
      r_main->sync.dep[cdm].prior = r_main->sync.dep_ta[cdm].prior =
         HK_SYNC_COMPUTE | HK_SYNC_XFER;
      if (mode == NEG_TAIL_VTX_IMG) {
         r_main->sync.vtx_images = true;
         r_main->sync.vtx_img_dims = HK_IMG_DIM_2D;
         r_main->sync.vtx_img_bloom = 8;
      }

      /* Stream layout:
       *   0: r3(v1), 1: c_mid(c1), 2: c_tail(c2) | 3: p17(c3), 4: r_main(v2) */
      struct hk_cmd_buffer *cmds[] = {cb16, cb17};
      struct hk_sync_resolved res[5] = {0};
      uint32_t emit[5] = {0};
      const uint64_t base[HK_SYNC_NUM_SQ] = {
         q->sync.submitted[vdm],
         q->sync.submitted[cdm],
      };
      hk_sync_assign_submit_slots(cb16);
      hk_sync_assign_submit_slots(cb17);
      CHECK(hk_sync_resolve_submit(q, cmds, 2, false, false, 0, res));

      const unsigned moved = hk_sync_hoist_pre_gfx_cdms_ex(
         &q->sync, cmds, 2, base, 2, 3, res, 5, NULL, false, UINT32_MAX, false,
         false, false, emit);

      if (mode == OK) {
         /* p17 hoists ahead of c_tail (indices: c_mid=1, p17=2, c_tail=3),
          * and r_main.TA waits only on p17 (2), skipping c_tail (3)! */
         CHECK(moved == 1);
         CHECK(res[1].index == 1); /* c_mid */
         CHECK(res[3].index == 2); /* p17 hoisted */
         CHECK(res[2].index == 3); /* c_tail */
         CHECK(res[4].ta_split);
         CHECK(res[4].barrier_ta[cdm] == 2);
         CHECK(res[4].barrier[cdm] == 3);
      } else if (mode == NEG_TAIL_UBO_RAW) {
         /* C_tail writes 0x60040 (same CL as 0x60000): p17 must NOT hoist
          * past C_tail, and r_main TA must wait on C_tail (via p17=3). */
         CHECK(moved == 0);
         CHECK(res[2].index == 2);
         CHECK(res[3].index == 3);
         CHECK(res[4].barrier_ta[cdm] == 3);
      } else {
         /* NEG_TAIL_VTX_IMG: r_main vertex shader reads C_tail's image bloom 8,
          * so r_main TA must wait on C_tail (not skip it). */
         CHECK(res[4].barrier_ta[cdm] >= res[2].index);
      }
   }

   dev->dev.chip = saved_chip;
}

static void
test_draws0_clear_vdm_ta_disjoint(void)
{
   /* Lead 3c: draws=0 clear-only render (CB02 i=6) has provably empty vertex
    * buffer read set when !has_fs && !vtx_exec && !vtx_indirect && !vtx_images,
    * allowing a later pure-buffer compute stream to rewind past an image
    * compute stream whose transitive VDM wait is the draws=0 clear render.
    * Any vertex/FS activity fails closed. */
   enum {
      OK,
      NEG_VTX_EXEC,
      NEG_HAS_FS,
      NEG_VTX_IMAGES,
   };

   for (unsigned mode = OK; mode <= NEG_VTX_IMAGES; ++mode) {
      test_mode = 200 + mode;
      struct hk_queue *q = queue_new();
      struct hk_cmd_buffer *cmd = cmd_new();

      /* Clear-only render with stats.cmds == 0. */
      struct hk_cs *r_clr = render(cmd, (const void *)(uintptr_t)1, 0x440000,
                                   true);
      r_clr->stats.cmds = 0;
      r_clr->sync.att_bloom = 1;
      r_clr->sync.has_fs = (mode == NEG_HAS_FS);
      r_clr->sync.vtx_exec = (mode == NEG_VTX_EXEC);
      r_clr->sync.vtx_images = (mode == NEG_VTX_IMAGES);

      /* Image-accessing compute waiting on r_clr. */
      struct hk_cs *c_img = tracked_dispatch(cmd, 0, 0x30000, 4, 1);
      c_img->sync.dep[vdm].cut = r_clr;

      /* Pure-buffer compute depending on c_img (writing buffer 0x40000). */
      struct hk_cs *c_buf = tracked_dispatch(cmd, 0x40000, 0x50000, 0, 0);
      c_buf->sync.dep[cdm].cut = c_img;

      submit(q, cmd);
      CHECK(q->sync.recent_vdm_att_count == 1);
      const struct hk_sync_vdm_att *att = &q->sync.recent_vdm_att[0];
      if (mode == OK) {
         CHECK(att->vtx_buf_read_exact);
         CHECK(att->vtx_read_buf_ranges.count == 0);
         CHECK(c_buf->sync.resolved.barrier[cdm] == none);
         CHECK(c_buf->sync.resolved.barrier[vdm] == none);
      } else {
         CHECK(!att->vtx_buf_read_exact);
         /* Fails closed: cannot prove r_clr's vertex stage didn't read 0x40000,
          * so c_buf keeps a dependency preventing WAR past r_clr. */
         CHECK(c_buf->sync.resolved.barrier[cdm] == 1 ||
               c_buf->sync.resolved.barrier[vdm] == 1);
      }
   }
}

static void
test_cb14_gbuf_ta_transitive_producer_hoist(void)
{
   enum {
      OK,
      NEG_WAR,
      NEG_RAW,
      NEG_WAW,
      NEG_C16B_READ_POISON,
      NEG_PROD_TIMESTAMP,
      NEG_PROD_IMG_WAR,
      NEG_VDM_FS_BUF_RAW,
   };

   for (unsigned mode = OK; mode <= NEG_VDM_FS_BUF_RAW; ++mode) {
      test_mode = mode;
      struct hk_queue *q = queue_new();

      /* CB13: shadow render R_shadow (v1). */
      struct hk_cmd_buffer *cb13 = cmd_new();
      struct hk_cs *r_sh =
         tracked_render(cb13, 1, mode == NEG_VDM_FS_BUF_RAW);
      if (mode == NEG_VDM_FS_BUF_RAW)
         CHECK(hk_sync_va_ranges_add_size(&r_sh->sync.fs_write_buf_ranges,
                                          0x20000, 16));

      /* CB14: C16a (pure-buf xfer) -> C16b (VDM-waiting image-only compute)
       *       -> C16c (pure-buf cull depending on C16a) -> R_quad (v2). */
      struct hk_cmd_buffer *cb14 = cmd_new();
      struct hk_cs *c16a = tracked_dispatch(cb14, 0x20000, 0x21000, 0, 0);
      c16a->sync.kind = HK_SYNC_XFER | HK_SYNC_COMPUTE;

      const uint64_t c16b_wr =
         mode == NEG_RAW ? 0x20040 : mode == NEG_WAW ? 0x40040 : 0;
      const uint64_t c16b_rd = mode == NEG_WAR ? 0x40040 : 0x30000;
      struct hk_cs *c16b = tracked_dispatch(cb14, c16b_wr, c16b_rd, 4, 1);
      c16b->sync.dep[vdm].prior = HK_SYNC_GFX;
      if (mode == NEG_C16B_READ_POISON)
         c16b->sync.cdm_read_buf_tracked_cmds = 0;

      const uint64_t c16c_store = mode == NEG_PROD_IMG_WAR ? 1 : 0;
      struct hk_cs *c16c =
         tracked_dispatch(cb14, 0x40000, 0x20000, c16c_store, 0);
      c16c->sync.dep[cdm].cut = c16b;
      if (mode == NEG_PROD_TIMESTAMP)
         c16c->timestamp.end.handle = 7;

      struct hk_cs *r_quad = tracked_render(cb14, 8, false);
      r_quad->sync.dep[cdm].cut = r_quad->sync.dep_ta[cdm].cut = c16b;

      /* CB15: C17 (GBuffer image clear) -> C18 (pre_gfx reading C16c)
       *       -> R_gbuf (v3). */
      struct hk_cmd_buffer *cb15 = cmd_new();
      struct hk_cs *c17 = tracked_dispatch(cb15, 0, 0, 16, 0);
      c17->sync.kind = HK_SYNC_GFX;
      c17->sync.cdm_dst_only_img_cmds = 1;
      struct hk_cs *c18 = tracked_dispatch(cb15, 0, 0x40000, 0, 0);
      c18->sync.kind = HK_SYNC_GFX | HK_SYNC_GFX_MEM;
      c18->sync.indirect_vdm_pre_gfx = true;
      c18->sync.pre_gfx_no_img_sync = true;
      c18->sync.indirect_buf_ranges = c18->sync.cdm_read_buf_ranges;
      c18->sync.indirect_buf_tracked_cmds = 1;
      c18->sync.dep[cdm].cut = c17;
      struct hk_cs *r_gbuf = tracked_render(cb15, 16, false);
      r_gbuf->sync.dep[cdm].cut = r_gbuf->sync.dep_ta[cdm].cut = c18;

      /* Stream layout:
       *   0: r_sh(v1) | 1: c16a(c1), 2: c16b(c2), 3: c16c(c3), 4: r_quad(v2)
       *   | 5: c17(c4), 6: c18(c5), 7: r_gbuf(v3) */
      struct hk_cmd_buffer *cmds[] = {cb13, cb14, cb15};
      struct hk_sync_resolved res[8] = {0};
      uint32_t emit[8] = {0};
      const uint64_t base[HK_SYNC_NUM_SQ] = {
         q->sync.submitted[vdm],
         q->sync.submitted[cdm],
      };
      hk_sync_assign_submit_slots(cb13);
      hk_sync_assign_submit_slots(cb14);
      hk_sync_assign_submit_slots(cb15);
      CHECK(hk_sync_resolve_submit(q, cmds, 3, false, false, 0, res));

      /* Verify pre-hoist DAG waits & rewinds on the OK case. */
      CHECK(res[2].barrier[vdm] == 1); /* C16b waits on R_shadow (v1) */
      if (mode == OK) {
         CHECK(res[3].barrier[cdm] == 1 && res[3].barrier[vdm] == none);
         CHECK(res[6].barrier[cdm] == 3 && res[6].barrier[vdm] == none);
      }

      const unsigned moved = hk_sync_hoist_pre_gfx_cdms_ex(
         &q->sync, cmds, 3, base, 3, 5, res, 8, NULL, false, UINT32_MAX, false,
         false, false, emit);

      if (mode == OK) {
         /* Step 1 moves C18 past C17; Step 2 moves [C16c, C18] past C16b. */
         CHECK(moved >= 3);
         CHECK(res[1].index == 1); /* C16a */
         CHECK(res[3].index == 2); /* C16c */
         CHECK(res[6].index == 3); /* C18  */
         CHECK(res[2].index == 4); /* C16b */
         CHECK(res[5].index == 5); /* C17  */
         /* Intra-group remap: C18 waits on C16c's new ordinal 2; R_gbuf.TA
          * waits on C18's new ordinal 3 (excluding C16b & C17); R_gbuf full
          * waits on C17 (5); R_quad waits on C16b's new ordinal 4. */
         CHECK(res[3].barrier[cdm] == 1 && res[3].barrier[vdm] == none);
         CHECK(res[6].barrier[cdm] == 2 && res[6].barrier[vdm] == none);
         CHECK(res[7].barrier_ta[cdm] == 3 && res[7].barrier[cdm] == 5);
         CHECK(res[7].ta_split);
         CHECK(res[4].barrier[cdm] == 4);

         /* Emission order places C16c & C18 ahead of C16b & C17. */
         unsigned pos[8] = {0};
         for (unsigned i = 0; i < 8; ++i)
            pos[emit[i]] = i;
         CHECK(pos[3] < pos[6] && pos[6] < pos[2] && pos[2] < pos[5]);

         /* Queue recent_cdm ring matches remapped C18 ordinal & cdm_wait. */
         bool found_c18 = false;
         for (unsigned i = 0; i < q->sync.recent_cdm_count; ++i) {
            if (q->sync.recent_cdm[i].ordinal == base[cdm] + 3) {
               CHECK(q->sync.recent_cdm[i].cdm_wait == base[cdm] + 2);
               found_c18 = true;
            }
         }
         CHECK(found_c18);
      } else {
         /* Every negative case must block hoisting [C16c, C18] past C16b
          * (C18 may still hoist ahead of C17 unless blocked earlier). */
         CHECK(res[2].index == 2); /* C16b stayed at 2 */
         CHECK(res[3].index == 3); /* C16c stayed at 3 */
         CHECK(res[6].index >= 4); /* C18 stayed behind C16c */
         CHECK(res[7].barrier_ta[cdm] == res[6].index);
      }
   }
}

static void
test_hoist_per_cb_stale_att_pinning(void)
{
   /* 3-CB submit where each CB has (image-clear C, disjoint pre_gfx P, render R).
    * Verify last_stale_att_cb pins CBs <= last_stale_att_cb (neither hoisting
    * them nor crossing their CDMs) while fresh later CBs still hoist. */
   for (unsigned mode = 0; mode < 4; ++mode) {
      test_mode = mode;
      const uint32_t last_stale =
         mode == 0 ? UINT32_MAX : mode - 1u; /* NONE, 0, 1, 2 */
      struct hk_queue *q = queue_new();
      struct hk_cmd_buffer *cbs[3];
      for (unsigned ci = 0; ci < 3; ++ci) {
         cbs[ci] = cmd_new();
         struct hk_cs *c =
            tracked_dispatch(cbs[ci], 0, 0, BITFIELD64_BIT(ci + 1), 0);
         c->sync.kind = HK_SYNC_GFX;
         c->sync.cdm_dst_only_img_cmds = 1;
         struct hk_cs *p =
            tracked_dispatch(cbs[ci], 0, 0x8000 + ci * 0x1000, 0, 0);
         p->sync.kind = HK_SYNC_GFX | HK_SYNC_GFX_MEM;
         p->sync.indirect_vdm_pre_gfx = true;
         p->sync.pre_gfx_no_img_sync = true;
         p->sync.indirect_buf_ranges = p->sync.cdm_read_buf_ranges;
         p->sync.indirect_buf_tracked_cmds = 1;
         p->sync.dep[cdm].cut = c;
         struct hk_cs *r = tracked_render(cbs[ci], BITFIELD64_BIT(ci + 1), false);
         r->sync.dep[cdm].cut = r->sync.dep_ta[cdm].cut = p;
         hk_sync_assign_submit_slots(cbs[ci]);
      }

      /* Streams: cb0={0:C0,1:P0,2:R0}, cb1={3:C1,4:P1,5:R1}, cb2={6:C2,7:P2,8:R2} */
      struct hk_sync_resolved res[9] = {0};
      uint32_t emit[9] = {0};
      const uint64_t base[HK_SYNC_NUM_SQ] = {
         q->sync.submitted[vdm],
         q->sync.submitted[cdm],
      };
      CHECK(hk_sync_resolve_submit(q, cbs, 3, false, false, 0, res));
      const unsigned moved = hk_sync_hoist_pre_gfx_cdms_ex(
         &q->sync, cbs, 3, base, 3, 6, res, 9, NULL, false, last_stale, false,
         false, false, emit);

      if (last_stale == UINT32_MAX) {
         /* All 3 P0/P1/P2 hoist ahead of C0/C1/C2. */
         CHECK(moved == 3);
         CHECK(res[1].index < res[0].index);
         CHECK(res[4].index < res[3].index);
         CHECK(res[7].index < res[6].index);
      } else if (last_stale == 0) {
         /* CB0 pinned (C0=1, P0=2); CB1 & CB2 hoist ahead of C1/C2 without
          * crossing CB0's CDMs (both >= 3). */
         CHECK(moved == 2);
         CHECK(res[0].index == 1 && res[1].index == 2);
         CHECK(res[4].index >= 3 && res[4].index < res[3].index);
         CHECK(res[7].index >= 3 && res[7].index < res[6].index);
      } else if (last_stale == 1) {
         /* CB0 & CB1 pinned (1..4); only CB2's P2 hoists ahead of C2 (5). */
         CHECK(moved == 1);
         CHECK(res[0].index == 1 && res[1].index == 2);
         CHECK(res[3].index == 3 && res[4].index == 4);
         CHECK(res[7].index == 5 && res[6].index == 6);
      } else {
         /* All CBs pinned -> zero hoists. */
         CHECK(moved == 0);
         CHECK(res[0].index == 1 && res[1].index == 2);
         CHECK(res[3].index == 3 && res[4].index == 4);
         CHECK(res[6].index == 5 && res[7].index == 6);
      }
   }
}


/* Read normalized packet prefixes from replay-hk-sync.py. The log omits
 * the queue base. Preserve earlier ordinals as opaque historical roots in
 * the lower half of the address space. No guessed cross-chunk path can
 * remove an edge. Relative and absolute fields can coexist after rebasing. */
static void
replay(void)
{
   struct graph *g = rzalloc(ctx, struct graph);
   g->base[0] = g->base[1] = UINT64_C(1) << 48;
   for (;;) {
      unsigned sq, rt;
      int v, c, tv, tc;
      uint64_t pv, pc, ptv, ptc;
      int n =
         scanf("%u %d %d %" SCNu64 " %" SCNu64 " %d %d %" SCNu64 " %" SCNu64 " %u",
               &sq, &v, &c, &pv, &pc, &tv, &tc, &ptv, &ptc, &rt);
      if (n == EOF)
         break;
      CHECK(n == 10 && sq < 2 && rt <= 1);
      CHECK(v >= -1 && c >= -1 && tv >= -1 && tc >= -1);
      CHECK(v < none && c < none && tv < none && tc < none);
      struct hk_sync_resolved r = {
         .barrier = {v < 0 ? none : v, c < 0 ? none : c},
         .barrier_ta = {tv < 0 ? none : tv, tc < 0 ? none : tc},
         .prior = {pv, pc},
         .prior_ta = {ptv, ptc},
         .ta_split = tv != v || tc != c || ptv != pv || ptc != pc,
      };
      const struct hk_cs cs = {
         .type = sq == vdm ? HK_CS_VDM : HK_CS_CDM,
         .gen1_native_rq = rt,
      };
      r = check_packet(g, &cs, r);
      printf("%c[%u] full=v%d,c%d prior=v%" PRIu64 ",c%" PRIu64
             " ta=v%d,c%d prior_ta=v%" PRIu64 ",c%" PRIu64 "\n",
             sq == vdm ? 'R' : 'C', g->size - 1,
             r.barrier[0] == none ? -1 : r.barrier[0],
             r.barrier[1] == none ? -1 : r.barrier[1], r.prior[0], r.prior[1],
             r.barrier_ta[0] == none ? -1 : r.barrier_ta[0],
             r.barrier_ta[1] == none ? -1 : r.barrier_ta[1], r.prior_ta[0],
             r.prior_ta[1]);
   }
   CHECK(g->size > 0);
   printf("%u packets, %u dual waits -> %u, all predecessor sets preserved\n",
          g->size, g->dual, g->reduced);
}

/* Harmonized DAG checks:
 * 1) Pure-image compute bloom disjointness (same 2D dim, disjoint image bloom)
 *    allows render TA to skip waiting on compute while matching bloom or stale
 *    image_va_alias_gen fails closed.
 * 2) Stale image_va_alias_gen restores cdm_ro_fallback edges on both full and
 *    vertex-image TA paths.
 * 3) Transitive DAG reduction strips redundant render TA VDM waits (lowering
 *    ta_v / ta==) and redundant compute VDM waits (lowering C_bar_v). */
static void
test_dag_harmonization(void)
{
   dev->dev.chip = AGX_CHIP_G17S;
   dev->dev.params.features = DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS |
                              DRM_ASAHI_FEATURE_COMPUTE_TA_BARRIERS |
                              DRM_ASAHI_FEATURE_RENDER_STAGE_PREFIXES_V2 |
                              DRM_ASAHI_FEATURE_ORDERED_PARTIAL_RENDERS |
                              DRM_ASAHI_FEATURE_FRAGMENT_BARRIERS;
   const uint64_t bloom_a = hk_sync_image_bloom(0x1000000);
   const uint64_t bloom_b = hk_sync_image_bloom(0x2000000);
   CHECK((bloom_a & bloom_b) == 0);

   /* 1a) Same-2D-dim disjoint pure-image compute -> vertex-image render TA skip. */
   for (unsigned mode = 0; mode < 3; ++mode) {
      /* mode 0: disjoint bloom, fresh gen -> TA skips compute (ta_split=1)
       * mode 1: same bloom, fresh gen     -> TA must wait on compute
       * mode 2: disjoint bloom, stale gen -> TA must fail closed & wait */
      struct hk_queue *q = queue_new();
      struct hk_cmd_buffer *cb1 = cmd_new();
      struct hk_cs *c1 = node(cb1, true);
      c1->stats.cmds = 1;
      c1->sync.cdm_pure_opt_img_cmds = 1;
      c1->sync.cdm_write_img_dims = HK_IMG_DIM_2D;
      c1->sync.cdm_write_img_bloom = bloom_a;
      barrier(cb1, comp, write_access, vs | fs, read_access);
      submit(q, cb1);
      ++q->drm.timeline_value;

      struct hk_cmd_buffer *cb2 = cmd_new();
      cb2->sync.used_alias_att_bloom = true;
      cb2->sync.alias_att_bloom_gen =
         __atomic_load_n(&dev->image_va_alias_gen, __ATOMIC_ACQUIRE);
      struct hk_cs *r2 = node(cb2, false);
      r2->sync.has_fs = true;
      r2->sync.att_bloom = hk_sync_image_bloom(0x3000000);
      r2->sync.vtx_images = true;
      r2->sync.vtx_img_dims = HK_IMG_DIM_2D;
      r2->sync.vtx_img_bloom = (mode == 1) ? bloom_a : bloom_b;
      if (mode == 2)
         __atomic_add_fetch(&dev->image_va_alias_gen, 1, __ATOMIC_ACQ_REL);
      submit(q, cb2);

      const struct hk_sync_resolved *res = &r2->sync.resolved;
      CHECK(res->prior[cdm] == 1);
      if (mode == 0) {
         CHECK(res->prior_ta[cdm] == 0 && res->barrier_ta[cdm] == none);
         CHECK(res->ta_split);
      } else {
         CHECK(res->prior_ta[cdm] == 1);
         CHECK(!res->ta_split);
      }
   }

   /* 2) Stale image_va_alias_gen restores cdm_ro_fallback for full and TA. */
   for (unsigned stale = 0; stale < 2; ++stale) {
      struct hk_queue *q = queue_new();
      struct hk_cmd_buffer *cmd = cmd_new();
      cmd->sync.used_alias_att_bloom = true;
      cmd->sync.alias_att_bloom_gen =
         __atomic_load_n(&dev->image_va_alias_gen, __ATOMIC_ACQUIRE);
      struct hk_cs *c1 = node(cmd, true);
      struct hk_cs *r2 = node(cmd, false);
      r2->sync.has_fs = true;
      r2->sync.vtx_images = true;
      r2->sync.cdm_ro_fallback.cut = c1;
      if (stale)
         __atomic_add_fetch(&dev->image_va_alias_gen, 1, __ATOMIC_ACQ_REL);
      submit(q, cmd);
      const struct hk_sync_resolved *res = &r2->sync.resolved;
      CHECK(res->barrier[cdm] == (stale ? 1 : none));
      CHECK(res->barrier_ta[cdm] == (stale ? 1 : none));
   }

   /* 3) Redundant TA VDM wait & compute VDM wait stripped by hk_sync_dag_reduce. */
   {
      struct hk_queue *q = queue_new();
      static const struct hk_cs render_cs = {.type = HK_CS_VDM};
      static const struct hk_cs compute_cs = {.type = HK_CS_CDM};
      const uint64_t base[2] = {10, 20};
      struct hk_sync_resolved r1 = {
         .barrier = {none, none}, .barrier_ta = {none, none},
      };
      hk_sync_dag_reduce(&q->sync, base, &render_cs, 1, &r1);
      struct hk_sync_resolved c1 = {
         .barrier = {1, none}, .barrier_ta = {1, none},
      };
      hk_sync_dag_reduce(&q->sync, base, &compute_cs, 1, &c1);
      CHECK(c1.barrier[vdm] == 1);

      /* Render 2 initially waits on v1,c1 for both full and TA (ta==).
       * Since c1 already covers v1, TA drops its redundant v1 wait and splits. */
      struct hk_sync_resolved r2 = {
         .barrier = {1, 1}, .barrier_ta = {1, 1}, .ta_split = false,
      };
      hk_sync_dag_reduce(&q->sync, base, &render_cs, 2, &r2);
      CHECK(r2.ta_split);
      CHECK(r2.barrier_ta[vdm] == none && r2.prior_ta[vdm] == 0);
      CHECK(r2.barrier_ta[cdm] == 1);

      /* Compute 2 waits on v1,c1: c1 already covers v1, so C_bar_v drops v1. */
      struct hk_sync_resolved c2 = {
         .barrier = {1, 1}, .barrier_ta = {1, 1},
      };
      hk_sync_dag_reduce(&q->sync, base, &compute_cs, 2, &c2);
      CHECK(c2.barrier[vdm] == none && c2.prior[vdm] == 0);
      CHECK(c2.barrier[cdm] == 1);
   }
}

static struct hk_descriptor_set_layout *
make_late_image_layout(bool vertex)
{
   struct hk_descriptor_set_layout *l =
      rzalloc_size(ctx, sizeof(*l) + sizeof(l->binding[0]));
   l->has_update_after_bind = true;
   l->has_uab_vs_images = vertex;
   l->has_uab_cs_images = !vertex;
   l->binding_count = 1;
   l->binding[0] = (struct hk_descriptor_set_binding_layout){
      .type = vertex ? VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE
                     : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
      .stage_flags =
         vertex ? VK_SHADER_STAGE_VERTEX_BIT : VK_SHADER_STAGE_COMPUTE_BIT,
      .flags = VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT,
      .array_size = 1,
   };
   return l;
}

static void
test_uab_buf_resolver_and_cache(void)
{
   /* 1. Multi-binding UBO + SSBO + ignored image/dynamic bindings, stage/kind/
    *    ssbo_binding_mask filtering, buf_written_end truncation, cache hits,
    *    generation invalidation, and fail-closed negative cases. */
   struct hk_descriptor_set_layout *layout =
      rzalloc_size(ctx, sizeof(*layout) + 6 * sizeof(layout->binding[0]));
   layout->descriptor_generation = AGX_DESCRIPTOR_GENERATION_9;
   layout->binding_count = 6;
   layout->binding[0] = (struct hk_descriptor_set_binding_layout){
      .type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
      .flags = VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT,
      .stage_flags = VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT,
      .array_size = 2,
      .offset = 0,
      .stride = sizeof(struct hk_buffer_address),
   };
   layout->binding[1] = (struct hk_descriptor_set_binding_layout){
      .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .flags = VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT,
      .stage_flags = VK_SHADER_STAGE_COMPUTE_BIT,
      .array_size = 1,
      .offset = 64,
      .stride = sizeof(struct hk_storage_buffer_address),
   };
   layout->binding[2] = (struct hk_descriptor_set_binding_layout){
      .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .flags = VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT,
      .stage_flags = VK_SHADER_STAGE_COMPUTE_BIT,
      .array_size = 1,
      .offset = 128,
      .stride = sizeof(struct hk_storage_buffer_address),
   };
   layout->binding[3] = (struct hk_descriptor_set_binding_layout){
      .type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      .stage_flags = VK_SHADER_STAGE_COMPUTE_BIT,
      .array_size = 1,
      .offset = 192,
      .stride = 64,
   };
   layout->binding[4] = (struct hk_descriptor_set_binding_layout){
      .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC,
      .stage_flags = VK_SHADER_STAGE_COMPUTE_BIT,
      .array_size = 1,
      .offset = 0,
      .stride = 0,
   };
   layout->binding[5] = (struct hk_descriptor_set_binding_layout){
      .type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
      .flags = VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT,
      .stage_flags = VK_SHADER_STAGE_VERTEX_BIT,
      .array_size = 1,
      .offset = 256,
      .stride = sizeof(struct hk_buffer_address),
   };

   uint8_t mem[320] = {0};
   struct hk_buffer_address ubo0 = {.base_addr = 0x100000, .size = 0x1000};
   struct hk_buffer_address ubo1 = {0}; /* Null descriptor must be skipped. */
   struct hk_storage_buffer_address ssbo1 = {
      .base = {.base_addr = 0x200000, .size = 0x1000},
      .size64 = 0x4000, /* size64 > base.size takes precedence. */
   };
   struct hk_storage_buffer_address ssbo2 = {
      .base = {.base_addr = 0x300000, .size = 0x2000},
      .size64 = 0x2000,
   };
   struct hk_buffer_address vtx_ubo = {.base_addr = 0x400000, .size = 0x800};
   memcpy(mem + 0, &ubo0, sizeof(ubo0));
   memcpy(mem + sizeof(ubo0), &ubo1, sizeof(ubo1));
   memcpy(mem + 64, &ssbo1, sizeof(ssbo1));
   memcpy(mem + 128, &ssbo2, sizeof(ssbo2));
   memcpy(mem + 256, &vtx_ubo, sizeof(vtx_ubo));

   struct hk_descriptor_set set = {
      .layout = layout,
      .mapped_ptr = mem,
      .size = sizeof(mem),
      .alloc_id = 42,
      .buf_update_gen = 2,
      .buf_written_end_valid = true,
      .buf_written_end = sizeof(mem),
   };

   struct hk_sync_va_ranges base, scratch;
   hk_sync_va_ranges_init_exact(&base);
   CHECK(hk_sync_va_ranges_add(&base, 0x50000, 0x51000));

   /* Empty deferred list returns base directly without using scratch. */
   struct hk_sync_deferred_buf_sets empty_def = {0};
   CHECK(hk_sync_resolve_cs_buf_ranges(NULL, &base, &empty_def, NULL) == &base);

   /* Poisoned base fails closed immediately. */
   struct hk_sync_va_ranges poisoned;
   hk_sync_va_ranges_poison(&poisoned);
   CHECK(hk_sync_resolve_cs_buf_ranges(NULL, &poisoned, &empty_def, &scratch) ==
         NULL);

   struct hk_sync_uab_buf_cache cache = {0};
   struct hk_sync_deferred_buf_sets def = {0};
   CHECK(hk_sync_deferred_buf_sets_add(&def, &set, 42,
                                       VK_SHADER_STAGE_COMPUTE_BIT,
                                       HK_SYNC_BUF_KIND_UBO, 0));

   /* Oversized count or NULL scratch fails closed. */
   CHECK(hk_sync_resolve_cs_buf_ranges(&cache, &base, &def, NULL) == NULL);
   def.count = HK_SYNC_MAX_DEFERRED_BUF_SETS + 1;
   CHECK(hk_sync_resolve_cs_buf_ranges(&cache, &base, &def, &scratch) == NULL);
   def.count = 1;

   /* UBO-only on COMPUTE stage captures base + binding[0] (not SSBO or VS). */
   const struct hk_sync_va_ranges *r =
      hk_sync_resolve_cs_buf_ranges(&cache, &base, &def, &scratch);
   CHECK(r == &scratch && r->exact && r->count == 2);
   CHECK(r->r[0].lo == 0x50000 && r->r[0].hi == 0x51000);
   CHECK(r->r[1].lo == 0x100000 && r->r[1].hi == 0x101000);

   /* Cache hit returns identical ranges; gen bump invalidates cache cleanly. */
   r = hk_sync_resolve_cs_buf_ranges(&cache, &base, &def, &scratch);
   CHECK(r == &scratch && r->exact && r->count == 2 && r->r[1].lo == 0x100000);
   ubo0.base_addr = 0x180000;
   memcpy(mem + 0, &ubo0, sizeof(ubo0));
   set.buf_update_gen += 2;
   r = hk_sync_resolve_cs_buf_ranges(&cache, &base, &def, &scratch);
   CHECK(r == &scratch && r->exact && r->count == 2 &&
         r->r[1].lo == 0x180000 && r->r[1].hi == 0x181000);

   /* SSBO binding mask selects binding[1] only (using size64 = 0x4000). */
   struct hk_sync_deferred_buf_sets def_b1 = {0};
   CHECK(hk_sync_deferred_buf_sets_add(&def_b1, &set, 42,
                                       VK_SHADER_STAGE_COMPUTE_BIT,
                                       HK_SYNC_BUF_KIND_SSBO,
                                       BITFIELD64_BIT(1)));
   r = hk_sync_resolve_cs_buf_ranges(&cache, &base, &def_b1, &scratch);
   CHECK(r == &scratch && r->exact && r->count == 2);
   CHECK(r->r[1].lo == 0x200000 && r->r[1].hi == 0x204000);

   /* SSBO UINT64_MAX captures both binding[1] and binding[2]. */
   struct hk_sync_deferred_buf_sets def_all_ssbo = {0};
   CHECK(hk_sync_deferred_buf_sets_add(&def_all_ssbo, &set, 42,
                                       VK_SHADER_STAGE_COMPUTE_BIT,
                                       HK_SYNC_BUF_KIND_SSBO, UINT64_MAX));
   r = hk_sync_resolve_cs_buf_ranges(&cache, &base, &def_all_ssbo, &scratch);
   CHECK(r == &scratch && r->exact && r->count == 3);
   CHECK(r->r[1].lo == 0x200000 && r->r[1].hi == 0x204000);
   CHECK(r->r[2].lo == 0x300000 && r->r[2].hi == 0x302000);

   /* buf_written_end truncation skips binding[2] at offset 128 when end=128. */
   set.buf_written_end = 128;
   set.buf_update_gen += 2;
   r = hk_sync_resolve_cs_buf_ranges(&cache, &base, &def_all_ssbo, &scratch);
   CHECK(r == &scratch && r->exact && r->count == 2 &&
         r->r[1].lo == 0x200000 && r->r[1].hi == 0x204000);
   set.buf_written_end = sizeof(mem);
   set.buf_update_gen += 2;

   /* Fail-closed checks: concurrent writer, alias_fd, unsafe_buf, alloc_id,
    * sparse_map_page, VA overflow, unsupported types, UPDATE_UNUSED_WHILE_PENDING,
    * VARIABLE_DESCRIPTOR_COUNT, and out-of-bounds layout offsets. */
   set.buf_update_writers = 1;
   CHECK(hk_sync_resolve_cs_buf_ranges(&cache, &base, &def, &scratch) == NULL);
   set.buf_update_writers = 0;

   set.has_alias_fd = true;
   CHECK(hk_sync_resolve_cs_buf_ranges(&cache, &base, &def, &scratch) == NULL);
   set.has_alias_fd = false;

   set.has_unsafe_buf = true;
   CHECK(hk_sync_resolve_cs_buf_ranges(&cache, &base, &def, &scratch) == NULL);
   set.has_unsafe_buf = false;

   set.alloc_id = 43;
   CHECK(hk_sync_resolve_cs_buf_ranges(&cache, &base, &def, &scratch) == NULL);
   set.alloc_id = 42;

   /* sparse_map_page in descriptor fails closed. */
   struct hk_buffer_address sparse_ubo = {
      .base_addr = 0x180000, .size = 0x1000, .sparse_map_page = 1,
   };
   memcpy(mem + 0, &sparse_ubo, sizeof(sparse_ubo));
   set.buf_update_gen += 2;
   CHECK(hk_sync_resolve_cs_buf_ranges(&cache, &base, &def, &scratch) == NULL);

   /* VA overflow (base_addr + size wraps) fails closed. */
   struct hk_buffer_address ovf_ubo = {
      .base_addr = UINT64_MAX - 0x80, .size = 0x100,
   };
   memcpy(mem + 0, &ovf_ubo, sizeof(ovf_ubo));
   set.buf_update_gen += 2;
   CHECK(hk_sync_resolve_cs_buf_ranges(&cache, &base, &def, &scratch) == NULL);

   /* Zero base_addr with nonzero size fails closed. */
   struct hk_buffer_address zero_ubo = {.base_addr = 0, .size = 0x100};
   memcpy(mem + 0, &zero_ubo, sizeof(zero_ubo));
   set.buf_update_gen += 2;
   CHECK(hk_sync_resolve_cs_buf_ranges(&cache, &base, &def, &scratch) == NULL);

   memcpy(mem + 0, &ubo0, sizeof(ubo0));
   set.buf_update_gen += 2;
   CHECK(hk_sync_resolve_cs_buf_ranges(&cache, &base, &def, &scratch) != NULL);

   /* UPDATE_UNUSED_WHILE_PENDING and VARIABLE_DESCRIPTOR_COUNT fail closed. */
   layout->binding[0].flags |=
      VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT;
   set.buf_update_gen += 2;
   CHECK(hk_sync_resolve_cs_buf_ranges(&cache, &base, &def, &scratch) == NULL);
   layout->binding[0].flags =
      VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT;
   set.buf_update_gen += 2;
   CHECK(hk_sync_resolve_cs_buf_ranges(&cache, &base, &def, &scratch) == NULL);
   layout->binding[0].flags = VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT;

   /* UNIFORM_TEXEL_BUFFER fails closed under UBO mask, ignored under SSBO-only. */
   layout->binding[0].type = VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER;
   set.buf_update_gen += 2;
   CHECK(hk_sync_resolve_cs_buf_ranges(&cache, &base, &def, &scratch) == NULL);
   CHECK(hk_sync_resolve_cs_buf_ranges(&cache, &base, &def_b1, &scratch) !=
         NULL);
   /* MUTABLE_EXT fails closed under any mask. */
   layout->binding[0].type = VK_DESCRIPTOR_TYPE_MUTABLE_EXT;
   set.buf_update_gen += 2;
   CHECK(hk_sync_resolve_cs_buf_ranges(&cache, &base, &def_b1, &scratch) ==
         NULL);
   layout->binding[0].type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;

   /* Round-robin cache eviction across > HK_SYNC_UAB_BUF_CACHE_SLOTS sets. */
   struct hk_descriptor_set many_sets[HK_SYNC_UAB_BUF_CACHE_SLOTS + 3];
   uint8_t many_mem[HK_SYNC_UAB_BUF_CACHE_SLOTS + 3][320];
   memset(many_mem, 0, sizeof(many_mem));
   for (unsigned i = 0; i < ARRAY_SIZE(many_sets); ++i) {
      struct hk_buffer_address a = {
         .base_addr = 0x1000000ull + i * 0x10000ull, .size = 0x1000,
      };
      memcpy(many_mem[i], &a, sizeof(a));
      many_sets[i] = (struct hk_descriptor_set){
         .layout = layout,
         .mapped_ptr = many_mem[i],
         .size = sizeof(many_mem[i]),
         .alloc_id = 1000 + i,
         .buf_update_gen = 2,
      };
      struct hk_sync_deferred_buf_sets d = {0};
      CHECK(hk_sync_deferred_buf_sets_add(&d, &many_sets[i], 1000 + i,
                                          VK_SHADER_STAGE_COMPUTE_BIT,
                                          HK_SYNC_BUF_KIND_UBO, 0));
      r = hk_sync_resolve_cs_buf_ranges(&cache, &base, &d, &scratch);
      CHECK(r == &scratch && r->exact && r->count == 2 &&
            r->r[1].lo == 0x1000000ull + i * 0x10000ull);
   }

   /* 2. Direct `against` validation via hk_sync_deferred_buf_sets_disjoint_cl():
    *    40 disjoint UAB buffers force coarsening in the compact union, so
    *    compact overlap reports a false positive for a write in a folded gap,
    *    while direct re-validation proves disjointness and still catches real
    *    or same-128B-cache-line overlaps and concurrent writers. */
   const unsigned n_arr = HK_SYNC_MAX_VA_RANGES + 8;
   struct hk_descriptor_set_layout *arr_layout =
      rzalloc_size(ctx, sizeof(*arr_layout) + sizeof(arr_layout->binding[0]));
   arr_layout->descriptor_generation = AGX_DESCRIPTOR_GENERATION_9;
   arr_layout->binding_count = 1;
   arr_layout->binding[0] = (struct hk_descriptor_set_binding_layout){
      .type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
      .flags = VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT,
      .stage_flags = VK_SHADER_STAGE_VERTEX_BIT,
      .array_size = n_arr,
      .offset = 0,
      .stride = sizeof(struct hk_buffer_address),
   };
   const size_t arr_bytes = n_arr * sizeof(struct hk_buffer_address);
   uint8_t *arr_mem = rzalloc_size(ctx, arr_bytes);
   for (unsigned i = 0; i < n_arr; ++i) {
      struct hk_buffer_address a = {
         .base_addr = 0x8000000ull + i * 0x1000ull, .size = 0x40,
      };
      memcpy(arr_mem + i * sizeof(a), &a, sizeof(a));
   }
   struct hk_descriptor_set arr_set = {
      .layout = arr_layout,
      .mapped_ptr = arr_mem,
      .size = arr_bytes,
      .alloc_id = 777,
      .buf_update_gen = 4,
   };
   struct hk_sync_deferred_buf_sets arr_def = {0};
   CHECK(hk_sync_deferred_buf_sets_add(&arr_def, &arr_set, 777,
                                       VK_SHADER_STAGE_VERTEX_BIT,
                                       HK_SYNC_BUF_KIND_UBO, 0));
   struct hk_sync_va_ranges empty_base, coarsened;
   hk_sync_va_ranges_init_exact(&empty_base);
   r = hk_sync_resolve_cs_buf_ranges(&cache, &empty_base, &arr_def, &coarsened);
   CHECK(r == &coarsened && coarsened.exact && coarsened.coarsened);

   /* Find a folded gap inside coarsened ranges and test direct re-validation. */
   struct hk_sync_va_ranges wr_gap;
   hk_sync_va_ranges_init_exact(&wr_gap);
   CHECK(hk_sync_va_ranges_add_size(&wr_gap, 0x8000000ull + 0x200, 0x40));
   CHECK(hk_sync_va_ranges_overlap_cl(&wr_gap, &coarsened));
   CHECK(hk_sync_deferred_buf_sets_disjoint_cl(&arr_def, &wr_gap));

   /* Same 128B cache line [0x800007c, 0x8000080) as element 0 [0x8000000, 0x8000040)
    * MUST fail closed (not disjoint). */
   struct hk_sync_va_ranges wr_same_cl;
   hk_sync_va_ranges_init_exact(&wr_same_cl);
   CHECK(hk_sync_va_ranges_add_size(&wr_same_cl, 0x800007cull, 4));
   CHECK(!hk_sync_deferred_buf_sets_disjoint_cl(&arr_def, &wr_same_cl));

   /* Next 128B cache line [0x8000080, 0x8000084) is disjoint. */
   struct hk_sync_va_ranges wr_next_cl;
   hk_sync_va_ranges_init_exact(&wr_next_cl);
   CHECK(hk_sync_va_ranges_add_size(&wr_next_cl, 0x8000080ull, 4));
   CHECK(hk_sync_deferred_buf_sets_disjoint_cl(&arr_def, &wr_next_cl));

   /* Poisoned against or contended writer fails closed. */
   CHECK(!hk_sync_deferred_buf_sets_disjoint_cl(&arr_def, &poisoned));
   arr_set.buf_update_writers = 1;
   CHECK(!hk_sync_deferred_buf_sets_disjoint_cl(&arr_def, &wr_gap));
   arr_set.buf_update_writers = 0;
   CHECK(hk_sync_deferred_buf_sets_disjoint_cl(&empty_def, &wr_gap));
}

static void
test_uab_cs_write_img_bloom_resolver(void)
{
   struct hk_descriptor_set_layout *uab_layout = make_late_image_layout(false);
   struct hk_descriptor_set uab_set = {
      .layout = uab_layout,
      .alloc_id = 77,
      .uab_cs_storage_img_bloom = 0,
   };
   struct hk_sync_deferred_img_sets def = {0};
   uint64_t resolved = 123;

   /* Empty deferred sets pass through base_bloom (except UINT64_MAX). */
   CHECK(hk_sync_resolve_cs_write_img_bloom(0, &def, &resolved) &&
         resolved == 0);
   CHECK(hk_sync_resolve_cs_write_img_bloom(BITFIELD64_BIT(3), &def,
                                            &resolved) &&
         resolved == BITFIELD64_BIT(3));
   CHECK(!hk_sync_resolve_cs_write_img_bloom(UINT64_MAX, &def, &resolved));
   CHECK(!hk_sync_resolve_cs_write_img_bloom(0, &def, NULL));

   CHECK(hk_sync_deferred_img_sets_add(&def, &uab_set, 77));

   /* Unwritten deferred UAB set (total == 0) fails closed. */
   CHECK(!hk_sync_resolve_cs_write_img_bloom(0, &def, &resolved));

   /* Late pre-submit storage image write resolves cleanly and unions base. */
   const uint64_t b_rt0 = hk_sync_image_bloom(0x400000);
   const uint64_t b_rt1 = hk_sync_image_bloom(0x500000);
   uab_set.uab_cs_storage_img_bloom = b_rt0;
   CHECK(hk_sync_resolve_cs_write_img_bloom(0, &def, &resolved) &&
         resolved == b_rt0);
   CHECK(hk_sync_resolve_cs_write_img_bloom(b_rt1, &def, &resolved) &&
         resolved == (b_rt0 | b_rt1));

   /* Saturated bloom fails closed. */
   uab_set.uab_cs_storage_img_bloom = UINT64_MAX;
   CHECK(!hk_sync_resolve_cs_write_img_bloom(0, &def, &resolved));
   uab_set.uab_cs_storage_img_bloom = b_rt0;

   /* Fail-closed checks: writers, unsafe, alias_fd, alloc_id, layout flags,
    * oversized deferred count. */
   uab_set.uab_cs_storage_img_writers = 1;
   CHECK(!hk_sync_resolve_cs_write_img_bloom(0, &def, &resolved));
   uab_set.uab_cs_storage_img_writers = 0;

   uab_set.uab_cs_storage_img_unsafe = true;
   CHECK(!hk_sync_resolve_cs_write_img_bloom(0, &def, &resolved));
   uab_set.uab_cs_storage_img_unsafe = false;

   uab_set.has_alias_fd = true;
   CHECK(!hk_sync_resolve_cs_write_img_bloom(0, &def, &resolved));
   uab_set.has_alias_fd = false;

   uab_set.alloc_id = 78;
   CHECK(!hk_sync_resolve_cs_write_img_bloom(0, &def, &resolved));
   uab_set.alloc_id = 77;

   uab_layout->has_uab_cs_storage_update_unused = true;
   CHECK(!hk_sync_resolve_cs_write_img_bloom(0, &def, &resolved));
   uab_layout->has_uab_cs_storage_update_unused = false;

   uab_layout->has_uab_cs_images = false;
   CHECK(!hk_sync_resolve_cs_write_img_bloom(0, &def, &resolved));
   uab_layout->has_uab_cs_images = true;

   def.count = HK_SYNC_MAX_DEFERRED_IMG_SETS + 1;
   CHECK(!hk_sync_resolve_cs_write_img_bloom(0, &def, &resolved));
}

static void
test_uab_vtx_img_bloom_and_late_collision_resolver(void)
{
   /* Verify two distinct plane VAs hash into the same Bloom bucket. */
   const uint64_t read_va = UINT64_C(0x5f80600000);
   const uint64_t write_va = UINT64_C(0x5fb7000000);
   const uint64_t bit = hk_sync_image_bloom(read_va);
   CHECK(bit != 0 && hk_sync_image_bloom(write_va) == bit);

   /* 1. Direct hk_sync_resolve_vtx_img_bloom() checks and fail-closed paths. */
   struct hk_sync_stream s = {0};
   CHECK(hk_sync_resolve_vtx_img_bloom(NULL) == 0);
   s.vtx_img_bloom = BITFIELD64_BIT(5);
   CHECK(hk_sync_resolve_vtx_img_bloom(&s) == BITFIELD64_BIT(5));

   s.vtx_img_unsafe = true;
   CHECK(hk_sync_resolve_vtx_img_bloom(&s) == 0); /* !vtx_img_deferred */

   struct hk_descriptor_set_layout *vl = make_late_image_layout(true);
   struct hk_descriptor_set vs_set = {
      .layout = vl,
      .alloc_id = 42,
      .vs_img_bloom = bit,
   };
   vs_set.uab_vs_img_vas.va[0] = read_va;
   s.vtx_img_bloom = 0;
   s.vtx_img_deferred = true;
   CHECK(hk_sync_deferred_img_sets_add(&s.vtx_uab_img_sets, &vs_set, 42));
   CHECK(hk_sync_resolve_vtx_img_bloom(&s) == bit);

   /* Negative checks on hk_sync_resolve_vtx_img_bloom(). */
   vs_set.alloc_id = 43;
   CHECK(hk_sync_resolve_vtx_img_bloom(&s) == 0);
   vs_set.alloc_id = 42;

   vs_set.uab_vs_img_writers = 1;
   CHECK(hk_sync_resolve_vtx_img_bloom(&s) == 0);
   vs_set.uab_vs_img_writers = 0;

   vs_set.vs_img_bloom = 0;
   CHECK(hk_sync_resolve_vtx_img_bloom(&s) == 0);
   vs_set.vs_img_bloom = bit;

   vs_set.has_alias_fd = true;
   CHECK(hk_sync_resolve_vtx_img_bloom(&s) == 0);
   vs_set.has_alias_fd = false;

   vs_set.vs_img_unsafe = true;
   CHECK(hk_sync_resolve_vtx_img_bloom(&s) == 0);
   vs_set.vs_img_unsafe = false;

   vs_set.vs_img_alias_state = 1;
   CHECK(hk_sync_resolve_vtx_img_bloom(&s) == 0);
   vs_set.vs_img_alias_state = HK_VS_IMG_ALIAS_NONE;

   vl->binding[0].flags |= VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT;
   CHECK(hk_sync_resolve_vtx_img_bloom(&s) == 0);
   vl->binding[0].flags = 0; /* !tracked */
   CHECK(hk_sync_resolve_vtx_img_bloom(&s) == 0);
   vl->binding[0].flags = VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT;

   vl->binding[0].type = VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER;
   CHECK(hk_sync_resolve_vtx_img_bloom(&s) == 0);
   vl->binding[0].type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
   CHECK(hk_sync_resolve_vtx_img_bloom(&s) == bit);

   /* 2. Bloom-collision per-plane VA disambiguation across 30 VS UAB sets and
    *    4 CS UAB sets, plus every fail-closed condition. */
   enum {
      COLLISION, REAL_RAW, STATIC_VS, STATIC_CS, LOST_VS, LOST_CS, MISSING_VA,
      STALE_VS, STALE_CS, WRITER_VS, WRITER_CS, ALIAS_VS, PENDING_VS,
      PENDING_CS, NOT_DEFERRED,
   };
   for (unsigned mode = COLLISION; mode <= NOT_DEFERRED; ++mode) {
      struct hk_descriptor_set_layout *cl = make_late_image_layout(false);
      struct hk_descriptor_set_layout *vlay = make_late_image_layout(true);
      struct hk_descriptor_set *cs_sets =
         rzalloc_array(ctx, struct hk_descriptor_set, 4);
      struct hk_sync_deferred_img_sets cdm_def = {0};
      uint64_t writes = 0;
      for (unsigned i = 0; i < 4; ++i) {
         cs_sets[i].layout = cl;
         cs_sets[i].alloc_id = 100 + i;
         uint64_t va = write_va + i * 0x10000;
         cs_sets[i].uab_cs_storage_img_vas.va[0] = va;
         cs_sets[i].uab_cs_storage_img_bloom = hk_sync_image_bloom(va);
         if (i == 3) {
            va = mode == REAL_RAW ? read_va : write_va + 0x40000;
            cs_sets[i].uab_cs_storage_img_vas.va[1] = va;
            cs_sets[i].uab_cs_storage_img_bloom |= hk_sync_image_bloom(va);
         }
         writes |= cs_sets[i].uab_cs_storage_img_bloom;
         CHECK(hk_sync_deferred_img_sets_add(&cdm_def, &cs_sets[i],
                                             cs_sets[i].alloc_id));
      }

      struct hk_sync_stream r = {
         .vtx_images = true,
         .vtx_img_unsafe = true,
         .vtx_img_deferred = mode != NOT_DEFERRED,
      };
      struct hk_descriptor_set *vs_sets =
         rzalloc_array(ctx, struct hk_descriptor_set, 30);
      uint64_t reads = 0;
      for (unsigned i = 0; i < 30; ++i) {
         vs_sets[i].layout = vlay;
         vs_sets[i].alloc_id = i + 1;
         uint64_t va = read_va + (i % 9) * 0x10000;
         vs_sets[i].uab_vs_img_vas.va[0] = va;
         vs_sets[i].vs_img_bloom = hk_sync_image_bloom(va);
         reads |= vs_sets[i].vs_img_bloom;
         CHECK(hk_sync_deferred_img_sets_add(&r.vtx_uab_img_sets, &vs_sets[i],
                                             vs_sets[i].alloc_id));
      }
      CHECK(r.vtx_uab_img_sets.count == 30);
      CHECK((reads & writes) == bit);

      uint64_t cdm_static = 0;
      if (mode == STATIC_VS)
         r.vtx_img_bloom = bit;
      if (mode == STATIC_CS)
         cdm_static = bit;
      if (mode == LOST_VS)
         vs_sets[0].uab_vs_img_vas.incomplete = true;
      if (mode == LOST_CS)
         cs_sets[0].uab_cs_storage_img_vas.incomplete = true;
      if (mode == MISSING_VA)
         cs_sets[0].uab_cs_storage_img_vas.va[0] = 0;
      if (mode == STALE_VS)
         ++vs_sets[29].alloc_id;
      if (mode == STALE_CS)
         ++cs_sets[3].alloc_id;
      if (mode == WRITER_VS)
         vs_sets[29].uab_vs_img_writers = 1;
      if (mode == WRITER_CS)
         cs_sets[3].uab_cs_storage_img_writers = 1;
      if (mode == ALIAS_VS)
         vs_sets[0].has_alias_fd = true;
      if (mode == PENDING_VS)
         vlay->binding[0].flags |=
            VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT;
      if (mode == PENDING_CS)
         cl->has_uab_cs_storage_update_unused = true;

      const bool disjoint =
         hk_sync_late_images_disjoint(&r, cdm_static, &cdm_def, reads, writes);
      CHECK(disjoint == (mode == COLLISION));
   }
}

static void
test_submit_linear_alias_uab_independence(void)
{
   /* At submit time, enabled UAB / descriptor_buffer features must not force
    * linear_alias=true while no linear shader image exists (or, under
    * host_alias.dynamic, while live_linear_image_buffer_aliases == 0). */
   const bool saved_uab_s =
      dev->vk.enabled_features.descriptorBindingSampledImageUpdateAfterBind;
   const bool saved_uab_st =
      dev->vk.enabled_features.descriptorBindingStorageImageUpdateAfterBind;
   const bool saved_db = dev->vk.enabled_extensions.EXT_descriptor_buffer;
   const bool saved_dyn = dev->host_alias.dynamic;
   const uint32_t saved_had = dev->had_linear_shader_image;
   const uint32_t saved_live = dev->live_linear_image_buffer_aliases;

   dev->vk.enabled_features.descriptorBindingSampledImageUpdateAfterBind = true;
   dev->vk.enabled_features.descriptorBindingStorageImageUpdateAfterBind = true;
   dev->vk.enabled_extensions.EXT_descriptor_buffer = true;

   for (unsigned dyn = 0; dyn < 2; ++dyn) {
      dev->host_alias.dynamic = dyn != 0;
      for (unsigned alias = 0; alias < 2; ++alias) {
         dev->had_linear_shader_image = (!dyn && alias) ? 1 : 0;
         dev->live_linear_image_buffer_aliases = (dyn && alias) ? 1 : 0;

         /* (a) ta_compute_images skips a pure-optimal-image CDM on TA when
          *     linear_alias is false, and fails closed when true. */
         {
            struct hk_cmd_buffer *cmd = cmd_new();
            struct hk_cs *c = node(cmd, true);
            c->sync.kind = HK_SYNC_COMPUTE | HK_SYNC_GFX_MEM;
            c->stats.cmds = 1;
            c->sync.cdm_pure_opt_img_cmds = 1;
            c->sync.cdm_write_img_dims = HK_IMG_DIM_2D;
            c->sync.cdm_write_img_bloom = hk_sync_image_bloom(0x100000);
            barrier(cmd, comp, write_access, vs | fs, read_access);
            struct hk_cs *r = node(cmd, false);
            hk_sync_vertex_images_bloom(cmd, r, hk_sync_image_bloom(0x200000));
            submit(queue_new(), cmd);
            CHECK(r->sync.resolved.barrier[cdm] == 1);
            CHECK(r->sync.resolved.barrier_ta[cdm] == (alias ? 1 : none));
         }

         /* (b) TA-only demote of a depth-only render succeeds when
          *     linear_alias is false, and fails closed when true. */
         {
            int img;
            struct hk_cmd_buffer *cmd = cmd_new();
            struct hk_cs *r = render(cmd, &img, 0x400000, true);
            r->sync.has_fs = false;
            barrier(cmd, vs | fs, read_access, comp, write_access);
            struct hk_cs *c = node(cmd, true);
            c->sync.kind = HK_SYNC_COMPUTE | HK_SYNC_GFX_MEM;
            submit(queue_new(), cmd);
            if (!alias) {
               CHECK(c->sync.resolved.barrier[vdm] == none);
               CHECK(c->sync.resolved.barrier_ta[vdm] == 1);
               CHECK(c->sync.resolved.ta_split);
            } else {
               CHECK(c->sync.resolved.barrier[vdm] == 1);
            }
         }
      }
   }

   dev->vk.enabled_features.descriptorBindingSampledImageUpdateAfterBind =
      saved_uab_s;
   dev->vk.enabled_features.descriptorBindingStorageImageUpdateAfterBind =
      saved_uab_st;
   dev->vk.enabled_extensions.EXT_descriptor_buffer = saved_db;
   dev->host_alias.dynamic = saved_dyn;
   dev->had_linear_shader_image = saved_had;
   dev->live_linear_image_buffer_aliases = saved_live;
}

/* Regression tests for the 4 M4 shadow-interframe overlap fixes:
 *  1) buf_img_va_alias_gen split (unrelated vkDestroyImage does not poison
 *     pure-buffer compute vs optimal render; buffer bind onto memory with
 *     had_image_destroy does).
 *  2) Zero-draw clear-only render vtx_buf_read_exact=true unlocks TA skip.
 *  3) Deferred UAB CS image access + exact plane-VA collision disproof.
 *  4) Bare-stamp carrier direct_vdm non-smear onto unrelated subsequent CDM. */
static void
test_shadow_interframe_overlap_fixes(void)
{
   enum agx_chip saved_chip = dev->dev.chip;
   uint64_t saved_feats = dev->dev.params.features;
   dev->dev.chip = AGX_CHIP_G17P;
   dev->dev.params.features = DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS |
                              DRM_ASAHI_FEATURE_COMPUTE_TA_BARRIERS |
                              DRM_ASAHI_FEATURE_RENDER_STAGE_PREFIXES_V2 |
                              DRM_ASAHI_FEATURE_ORDERED_PARTIAL_RENDERS |
                              DRM_ASAHI_FEATURE_FRAGMENT_BARRIERS;

   /* 1) Separate buf_img_va_alias_gen vs image_va_alias_gen. */
   for (unsigned mode = 0; mode < 2; ++mode) {
      struct hk_queue *q = queue_new();
      struct hk_cmd_buffer *cb = cmd_new();
      cb->sync.used_alias_att_bloom = true;
      cb->sync.alias_att_bloom_gen =
         __atomic_load_n(&dev->image_va_alias_gen, __ATOMIC_ACQUIRE);
      cb->sync.alias_buf_img_gen =
         __atomic_load_n(&dev->buf_img_va_alias_gen, __ATOMIC_ACQUIRE);

      struct hk_cs *r1 = tracked_render(cb, 0, false);
      r1->stats.cmds = 0;
      r1->sync.has_fs = false;
      r1->sync.att_bloom = hk_sync_image_bloom(0x10000000);
      r1->sync.vtx_read_buf_tracked_cmds = 0;
      r1->sync.vtx_read_buf_ranges.count = 0;
      barrier(cb, fs, write_access, comp, read_access | write_access);

      struct hk_cs *c1 = tracked_dispatch(cb, 0x20000, 0x30000, 0, 0);
      if (mode == 0) {
         /* Unrelated vkDestroyImage bumps image_va_alias_gen only:
          * pure-buffer compute + zero-draw optimal clear stays disjoint! */
         __atomic_fetch_add(&dev->image_va_alias_gen, 1, __ATOMIC_SEQ_CST);
      } else {
         /* Buffer-vs-image alias bumps buf_img_va_alias_gen: must fail closed. */
         __atomic_fetch_add(&dev->buf_img_va_alias_gen, 1, __ATOMIC_SEQ_CST);
      }
      submit(q, cb);
      const struct hk_sync_resolved *res = &c1->sync.resolved;
      if (mode == 0) {
         CHECK(res->barrier[vdm] == none && res->prior[vdm] == 0);
         CHECK(res->barrier_ta[vdm] == none && res->prior_ta[vdm] == 0);
      } else {
         CHECK(res->barrier[vdm] == 1);
      }
   }

   /* 2) Deferred UAB CS image access + exact plane-VA collision disproof. */
   {
      /* Find two distinct page-aligned addresses that collide in the 64-bit
       * hk_sync_image_bloom() hash to test exact VA disproof deterministically. */
      const uint64_t va_att = 0x40000000ull;
      const uint64_t att_bloom = hk_sync_image_bloom(va_att);
      uint64_t va_collide = 0;
      for (uint64_t probe = va_att + 0x10000ull; probe < va_att + 0x4000000ull;
           probe += 0x10000ull) {
         if (hk_sync_image_bloom(probe) == att_bloom) {
            va_collide = probe;
            break;
         }
      }
      CHECK(va_collide != 0 && va_collide != va_att);

      struct hk_image att_img = {
         .plane_count = 1,
         .planes = {{.addr = va_att}},
      };
      struct hk_descriptor_set_layout *layout =
         rzalloc_size(ctx, sizeof(*layout));
      layout->has_uab_cs_images = true;

      /* mode 0: disjoint UAB bloom -> skips render
       * mode 1: colliding Bloom bit, distinct plane VA in uab_cs_img_vas -> disproved, skips render
       * mode 2: colliding Bloom bit, SAME plane VA in uab_cs_img_vas -> fails closed, waits on render
       * mode 3: colliding Bloom bit, uab_cs_img_vas.incomplete=true -> fails closed, waits on render */
      for (unsigned mode = 0; mode < 4; ++mode) {
         struct hk_queue *q = queue_new();
         struct hk_cmd_buffer *cb = cmd_new();
         struct hk_cs *r1 = tracked_render(cb, 0, false);
         r1->sync.att_bloom = att_bloom;
         r1->sync.atts_exact = true;
         r1->sync.written_atts.count = 1;
         r1->sync.written_atts.refs[0].image = &att_img;
         barrier(cb, fs, write_access, comp, read_access | write_access);

         struct hk_descriptor_set uab = {
            .layout = layout,
            .alloc_id = 77,
         };
         uint64_t cs_va =
            mode == 0 ? 0x50000000ull : (mode == 2 ? va_att : va_collide);
         if (mode == 0) {
            while (hk_sync_image_bloom(cs_va) == att_bloom)
               cs_va += 0x10000ull;
         }
         uab.uab_cs_img_bloom = hk_sync_image_bloom(cs_va);
         uab.uab_cs_img_vas.va[0] = cs_va;
         uab.uab_cs_img_vas.incomplete = (mode == 3);

         struct hk_cs *c1 = tracked_dispatch(cb, 0x80000, 0x90000, 0, 0);
         c1->sync.cdm_img_access_bloom = UINT64_MAX;
         c1->sync.cdm_access_uab_base_bloom = 0;
         CHECK(hk_sync_uab_set_list_add(&c1->sync.cdm_access_uab_img_sets, &uab,
                                        uab.alloc_id));
         submit(q, cb);
         const struct hk_sync_resolved *res = &c1->sync.resolved;
         if (mode == 0 || mode == 1)
            CHECK(res->barrier[vdm] == none && res->prior[vdm] == 0);
         else
            CHECK(res->barrier[vdm] == 1);
      }
   }

   /* 3) Bare-stamp carrier direct_vdm non-smear: absorbing a render timestamp
    * carrier does not smear a full-3D wait onto an unrelated later compute
    * that depends only on a surviving intermediate CDM, while a stamp-observing
    * stream still inherits the absorbed render wait. */
   for (unsigned observe = 0; observe < 2; ++observe) {
      struct hk_queue *q = queue_new();
      struct hk_cmd_buffer *cb = cmd_new();
      struct hk_cs *r1 = node(cb, false);
      struct hk_cs *bare = node(cb, true);
      bare->sync.kind = HK_SYNC_STAMP;
      bare->timestamp.end.handle = 1;
      bare->timestamp.end.addr = 0x10000;
      bare->sync.dep[vdm].cut = r1;

      struct hk_cs *c_mid = tracked_dispatch(cb, 0x40000, 0x50000, 0, 0);
      struct hk_cs *c_next = tracked_dispatch(cb, 0x60000, 0x70000, 0, 0);
      c_next->sync.dep[cdm].cut = c_mid;
      if (observe)
         c_next->query_access = true;

      struct hk_sync_resolved resolved[4] = {0};
      const uint64_t base[2] = {0, 0};
      uint32_t sq_cdm = 3;
      resolved[0] = (struct hk_sync_resolved){
         .index = 1, .barrier = {none, none}, .barrier_ta = {none, none}};
      resolved[1] = (struct hk_sync_resolved){
         .index = 1, .barrier = {1, none}, .barrier_ta = {1, none}};
      resolved[2] = (struct hk_sync_resolved){
         .index = 2, .barrier = {none, none}, .barrier_ta = {none, none}};
      resolved[3] = (struct hk_sync_resolved){
         .index = 3, .barrier = {none, 2}, .barrier_ta = {none, 2}};
      bool absorbed_mask[4] = {0};
      struct hk_sync_absorbed_ts absorbed_ts[4] = {0};
      const struct hk_sync_absorb_opts opts = {
         .allow_vdm_absorb = true,
         .render_ts_copies = true,
         .compute_ts_copies = true,
      };
      struct hk_cmd_buffer *cbs[1] = {cb};
      unsigned absorbed = hk_sync_absorb_bare_stamp_carriers_ex(
         &q->sync, cbs, 1, false, NULL, false, base, &sq_cdm, resolved, 4,
         absorbed_mask, absorbed_ts, &opts);
      CHECK(absorbed == 1);
      CHECK(absorbed_mask[1]);
      CHECK(sq_cdm == 2);
      CHECK(resolved[3].barrier[cdm] == 1);
      if (!observe)
         CHECK(resolved[3].barrier[vdm] == none && resolved[3].prior[vdm] == 0);
      else
         CHECK(resolved[3].barrier[vdm] == 1);
   }

   dev->dev.chip = saved_chip;
   dev->dev.params.features = saved_feats;
}

static void
test_cb14_post_image_xfer_no_split_and_cull_rewind(void)
{
   const enum agx_chip saved_chip = dev->dev.chip;
   const uint64_t saved_feats = dev->dev.params.features;
   dev->dev.chip = AGX_CHIP_G16G;
   dev->dev.params.features |= DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS;

   /* Bug B: In CB14, 0e5d9124:w38 (vkCmdCopyBuffer overwriting R_cb13's FS
    * UBO at 0x40000) arrives immediately after VDM-waiting image compute
    * f419b6fd, followed by pure-buffer cull compute (f31f0fb6+caf2a362).
    * Transfer-only work must stay inside f419b6fd's stream so only the
    * pure-buffer cull splits out and rewinds past R_cb13 (bar=v-).
    * Negative checks verify RAW with the copy and WAR with R_cb13 stay
    * fail-closed. */
   enum {
      OK_DISJOINT,
      NEG_CULL_RAW_COPY,
      NEG_CULL_WAR_RENDER,
   };
   for (unsigned mode = OK_DISJOINT; mode <= NEG_CULL_WAR_RENDER; ++mode) {
      test_mode = 200 + mode;
      struct hk_queue *q = queue_new();
      struct hk_cmd_buffer *cb13 = cmd_new();
      struct hk_cs *r_sh = tracked_render(cb13, 1, false);
      CHECK(hk_sync_va_ranges_add_size(&r_sh->sync.fs_read_buf_ranges,
                                       0x40000, 64));

      struct hk_cmd_buffer *cb14 = cmd_new();
      struct hk_cs *c_img = tracked_dispatch(cb14, 0x30000, 0x31000, 2, 1);
      c_img->sync.dep[vdm].prior = HK_SYNC_GFX;
      cb14->current_cs.cs = c_img;

      /* Transfer-only copy overwriting 0x40000 stays inside c_img. */
      hk_sync_maybe_split_image_buf_cs(cb14, false, false);
      CHECK(cb14->current_cs.cs == c_img);
      c_img->stats.cmds++;
      c_img->sync.kind |= HK_SYNC_XFER;
      CHECK(hk_sync_va_ranges_add_size(&c_img->sync.cdm_write_buf_ranges,
                                       0x40000, 64));
      CHECK(hk_sync_va_ranges_add_size(&c_img->sync.cdm_read_buf_ranges,
                                       0x50000, 64));
      c_img->sync.cdm_write_buf_tracked_cmds++;
      c_img->sync.cdm_read_buf_tracked_cmds++;
      c_img->sync.cdm_img_access_cmds++;
      c_img->sync.cdm_write_img_cmds++;
      c_img->sync.cdm_write_img_tile_tracked_cmds++;

      /* Pure-buffer cull compute splits cleanly out of c_img. */
      hk_sync_maybe_split_image_buf_cs(cb14, false, true);
      CHECK(cb14->current_cs.cs == NULL);

      const uint64_t cull_wr =
         mode == NEG_CULL_WAR_RENDER ? 0x40020 : 0x80000;
      const uint64_t cull_rd =
         mode == NEG_CULL_RAW_COPY ? 0x40040 : 0x81000;
      struct hk_cs *c_cull = tracked_dispatch(cb14, cull_wr, cull_rd, 0, 0);
      c_cull->sync.dep[vdm].prior = HK_SYNC_GFX;
      c_cull->sync.dep[cdm].cut = c_img;
      CHECK(hk_sync_merge_delays(cb14, c_img, c_cull));

      struct hk_cmd_buffer *cmds[] = {cb13, cb14};
      struct hk_sync_resolved res[3] = {0};
      hk_sync_assign_submit_slots(cb13);
      hk_sync_assign_submit_slots(cb14);
      CHECK(hk_sync_resolve_submit(q, cmds, 2, false, false, 0, res));

      /* c_img always waits on R_cb13 (both image + 0x40000 WAR). */
      CHECK(res[1].barrier[vdm] == 1);
      if (mode == OK_DISJOINT) {
         CHECK(res[2].barrier[vdm] == none);
         CHECK(res[2].barrier[cdm] == none);
      } else if (mode == NEG_CULL_RAW_COPY) {
         CHECK(res[2].barrier[cdm] == 1);
      } else {
         CHECK(res[2].barrier[vdm] == 1);
      }
   }

   dev->dev.chip = saved_chip;
   dev->dev.params.features = saved_feats;
}

static void
test_bug_a_merge_cuts_and_equal_vdm_cut(void)
{
   const enum agx_chip saved_chip = dev->dev.chip;
   dev->dev.chip = AGX_CHIP_G16G;

   /* 1) Pre-image equal local VDM cut (CB02 i=2/3 & CB16 i=40/41) re-merges,
    *    while strictly newer local cut or later pure-buffer compute stays
    *    split. */
   {
      struct hk_cmd_buffer *cmd = cmd_new();
      struct hk_cs *r1 = tracked_render(cmd, 1, false);
      struct hk_cs *c_buf = tracked_dispatch(cmd, 0x20000, 0x21000, 0, 0);
      c_buf->sync.dep[vdm].cut = r1;
      struct hk_cs *c_img = tracked_dispatch(cmd, 0, 0x30000, 4, 1);
      c_img->sync.dep[vdm].cut = r1;
      c_img->sync.dep[cdm].cut = c_buf;
      CHECK(!hk_sync_merge_delays(cmd, c_buf, c_img));

      /* Strictly newer local VDM cut on c_img -> must stay split. */
      struct hk_cmd_buffer *cmd_stronger = cmd_new();
      struct hk_cs *sr1 = tracked_render(cmd_stronger, 1, false);
      struct hk_cs *sc_buf =
         tracked_dispatch(cmd_stronger, 0x20000, 0x21000, 0, 0);
      sc_buf->sync.dep[vdm].cut = sr1;
      struct hk_cs *sr2 = tracked_render(cmd_stronger, 2, false);
      struct hk_cs *sc_img = tracked_dispatch(cmd_stronger, 0, 0x30000, 4, 1);
      sc_img->sync.dep[vdm].cut = sr2;
      CHECK(hk_sync_merge_delays(cmd_stronger, sc_buf, sc_img));

      /* Equal cut + later pure-buffer compute in same cluster -> stay split. */
      tracked_dispatch(cmd, 0x40000, 0x41000, 0, 0);
      CHECK(hk_sync_merge_delays(cmd, c_buf, c_img));
   }

   /* 2) Cross-CB cdm_vtx_consumer_cut re-merges mid-CB (CB16 37/38, CB18
    *    51/52, CB14 b6a18d90) while preserving trailing tail cuts (CB16
    *    41/43 -> R44) and explicit same-CB render waits. */
   {
      /* Trailing cut followed only by a VDM render (CB16 i=41/43 -> R44):
       * must stay split. */
      struct hk_cmd_buffer *cb_tail = cmd_new();
      struct hk_cs *c_pub = tracked_dispatch(cb_tail, 0x50000, 0x51000, 4, 1);
      c_pub->sync.cdm_gpu_buf_publish = true;
      c_pub->sync.cdm_vtx_consumer_cut = true;
      struct hk_cs *c_lut = tracked_dispatch(cb_tail, 0, 0x60000, 8, 1);
      c_lut->sync.dep[cdm].cut = c_pub;
      struct hk_cs *r_end = tracked_render(cb_tail, 16, false);
      r_end->sync.dep[cdm].cut = c_lut;
      CHECK(hk_sync_merge_delays(cb_tail, c_pub, c_lut));

      /* Mid-CB cut followed by VDM + later CDM (CB16 37/38, CB18 51/52):
       * must re-merge. */
      tracked_dispatch(cb_tail, 0x70000, 0x71000, 32, 1);
      CHECK(!hk_sync_merge_delays(cb_tail, c_pub, c_lut));

      /* Negative: if same-CB render explicitly waits on c_pub directly (not
       * c_lut), must stay split even when later CDM follows. */
      r_end->sync.dep[cdm].cut = c_pub;
      CHECK(hk_sync_merge_delays(cb_tail, c_pub, c_lut));

      /* Repeated GPU-publish chatter in same cluster (CB14 b6a18d90):
       * earlier publish cuts followed by another publish must re-merge. */
      struct hk_cmd_buffer *cb_rep = cmd_new();
      struct hk_cs *p1 = tracked_dispatch(cb_rep, 0x50000, 0x51000, 4, 0);
      p1->sync.cdm_gpu_buf_publish = true;
      p1->sync.cdm_vtx_consumer_cut = true;
      struct hk_cs *p2 = tracked_dispatch(cb_rep, 0x52000, 0x53000, 4, 0);
      p2->sync.cdm_gpu_buf_publish = true;
      p2->sync.cdm_vtx_consumer_cut = true;
      p2->sync.dep[cdm].cut = p1;
      struct hk_cs *p3 = tracked_dispatch(cb_rep, 0x54000, 0x55000, 4, 0);
      p3->sync.cdm_gpu_buf_publish = true;
      p3->sync.dep[cdm].cut = p2;
      CHECK(!hk_sync_merge_delays(cb_rep, p1, p2));
   }

   dev->dev.chip = saved_chip;
}

/* Synthetic CB16 -> CB17 MainFwd TA hoist contract (M4 / G16G):
 * Models CB16's 2-target MRT (v1) -> 4-dispatch scene-buffer producer group
 * c1 (writing the 1,936-byte scene UBO at [scene_va, scene_va + 1936)) ->
 * disjoint 8-dispatch tail c2 -> CB16 HDR (v2) -> CB17 MainFwd indirect
 * pre_gfx builder p -> CB17 MainFwd render r (VS reading [scene_va+172..652)).
 *
 * Modes:
 *   0 (REAL_SCENE_RAW):  p hoists ahead of disjoint tail c2, but MUST stop
 *                        strictly after c1 because c1 writes MainFwd's VS UBO.
 *   1 (SAME_CACHE_LINE): c1 writes [scene_va+0x40..0x80) while MainFwd VS
 *                        reads [scene_va+0x00..0x40) on the same 128B line ->
 *                        p MUST still stop after c1.
 *   2 (DISJOINT_BUF):    c1 writes a disjoint buffer VA and has no VS-visible
 *                        image/VDM hazard -> p hoists past both c2 and c1.
 *   3 (VTX_IMG_HAZARD):  c1 writes a disjoint buffer VA, but waits on v1
 *                        whose attachment MainFwd VS samples -> p hoists past
 *                        c2, then MUST stop after c1 to preserve transitive
 *                        VDM->VS RAW ordering. */
static void
test_cb16_cb17_mainfwd_hoist_contract(void)
{
   enum hk_chip_save { SAVE = 0 };
   (void)SAVE;
   const enum agx_chip saved_chip = dev->dev.chip;
   const uint64_t saved_features = dev->dev.params.features;
   dev->dev.chip = AGX_CHIP_G16G;
   dev->dev.params.features = DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS |
                              DRM_ASAHI_FEATURE_COMPUTE_TA_BARRIERS |
                              DRM_ASAHI_FEATURE_RENDER_STAGE_PREFIXES_V2 |
                              DRM_ASAHI_FEATURE_ORDERED_PARTIAL_RENDERS |
                              DRM_ASAHI_FEATURE_FRAGMENT_BARRIERS;

   const uint64_t scene_va = UINT64_C(0x5f191f7300);
   const uint64_t tail_va = UINT64_C(0x5f19280000);
   const uint64_t ind_va = UINT64_C(0x5f19290000);
   const uint64_t disjoint_va = UINT64_C(0x5f192a0000);
   const uint64_t att_mrt = BITFIELD64_BIT(1);
   const uint64_t att_hdr = BITFIELD64_BIT(2);
   const uint64_t att_main = BITFIELD64_BIT(3);
   const uint64_t tail_img = BITFIELD64_BIT(4);

   enum {
      REAL_SCENE_RAW = 0,
      SAME_CACHE_LINE = 1,
      DISJOINT_BUF = 2,
      VTX_IMG_HAZARD = 3,
   };

   for (unsigned mode = REAL_SCENE_RAW; mode <= VTX_IMG_HAZARD; ++mode) {
      test_mode = mode;
      struct hk_queue *q = queue_new();
      struct hk_cmd_buffer *cb16 = cmd_new();
      struct hk_cmd_buffer *cb17 = cmd_new();

      /* CB16: MRT (v1) -> c1 (4-dispatch group) -> c2 (disjoint tail) -> HDR (v2) */
      struct hk_cs *v1 = tracked_render(cb16, att_mrt, false);
      struct hk_cs *c1 = tracked_dispatch(cb16, 0, 0, 0, att_mrt);
      c1->sync.kind = HK_SYNC_GFX | HK_SYNC_GFX_MEM;
      if (mode == REAL_SCENE_RAW) {
         CHECK(hk_sync_va_ranges_add_size(&c1->sync.cdm_write_buf_ranges,
                                          scene_va, 1936));
      } else if (mode == SAME_CACHE_LINE) {
         CHECK(hk_sync_va_ranges_add_size(&c1->sync.cdm_write_buf_ranges,
                                          scene_va + 0x40, 0x40));
      } else {
         CHECK(hk_sync_va_ranges_add_size(&c1->sync.cdm_write_buf_ranges,
                                          disjoint_va, 1936));
      }
      c1->sync.dep[vdm].cut = v1;

      struct hk_cs *c2 = tracked_dispatch(cb16, tail_va, 0, tail_img, 0);
      c2->sync.kind = HK_SYNC_GFX | HK_SYNC_GFX_MEM;
      c2->sync.dep[cdm].cut = c1;

      struct hk_cs *v2 = tracked_render(cb16, att_hdr, false);
      v2->sync.dep[cdm].cut = c2;
      hk_sync_assign_submit_slots(cb16);

      /* CB17: indirect pre_gfx builder p -> MainFwd render r */
      struct hk_cs *p = tracked_dispatch(cb17, 0, ind_va, 0, 0);
      p->sync.kind = HK_SYNC_GFX | HK_SYNC_GFX_MEM;
      p->sync.indirect_vdm_pre_gfx = true;
      p->sync.pre_gfx_no_img_sync = true;
      p->sync.indirect_buf_ranges = p->sync.cdm_read_buf_ranges;
      p->sync.indirect_buf_tracked_cmds = 1;

      struct hk_cs *r = tracked_render(cb17, att_main, false);
      hk_sync_va_ranges_init_exact(&r->sync.vtx_read_buf_ranges);
      if (mode == SAME_CACHE_LINE) {
         CHECK(hk_sync_va_ranges_add_size(&r->sync.vtx_read_buf_ranges,
                                          scene_va, 0x40));
      } else {
         CHECK(hk_sync_va_ranges_add_size(&r->sync.vtx_read_buf_ranges,
                                          scene_va + 172, 480));
      }
      if (mode == VTX_IMG_HAZARD) {
         r->sync.vtx_images = true;
         r->sync.vtx_img_dims = HK_IMG_DIM_2D;
         r->sync.vtx_img_bloom = att_mrt;
      }
      r->sync.dep[cdm].cut = r->sync.dep_ta[cdm].cut = p;
      hk_sync_assign_submit_slots(cb17);

      /* Streams: 0=v1, 1=c1, 2=c2, 3=v2, 4=p, 5=r */
      struct hk_cmd_buffer *cbs[2] = { cb16, cb17 };
      struct hk_sync_resolved res[6] = {0};
      uint32_t emit[6] = {0};
      const uint64_t base[HK_SYNC_NUM_SQ] = {
         q->sync.submitted[vdm],
         q->sync.submitted[cdm],
      };
      CHECK(hk_sync_resolve_submit(q, cbs, 2, false, false, 0, res));
      const unsigned moved = hk_sync_hoist_pre_gfx_cdms_ex(
         &q->sync, cbs, 2, base, 3, 3, res, 6, NULL, false, UINT32_MAX, false,
         false, false, emit);

      CHECK(moved >= 1);
      /* In all modes, p hoists ahead of disjoint CB16 tail c2. */
      CHECK(res[4].index < res[2].index);
      CHECK(res[5].barrier_ta[cdm] == res[4].index);

      if (mode == DISJOINT_BUF) {
         /* No RAW / cache-line / transitive VDM conflict -> p crosses c1 too. */
         CHECK(res[4].index == 1);
         CHECK(res[1].index == 2);
         CHECK(res[2].index == 3);
      } else {
         /* Real scene UBO RAW, 128B cache-line sharing, or transitive v1->VS
          * image hazard -> p MUST remain strictly after c1 (index 2 > 1). */
         CHECK(res[1].index == 1);
         CHECK(res[4].index == 2);
         CHECK(res[2].index == 3);
      }
   }

   dev->dev.chip = saved_chip;
   dev->dev.params.features = saved_features;
}

/* Verify shadow TA attachment-only producer exclusion with alias proof:
 * an unrelated image-only vkDestroyImage (image_va_alias_gen) must not block
 * a buffer-only vertex pass from skipping an earlier CB's attachment-only
 * render while keeping the full FRAG wait. Buffer/image alias, VS image reads,
 * or !load_hazard_frag must fail closed and retain the TA wait. */
static void
test_shadow_ta_attachment_only_exclusion(void)
{
   for (unsigned mode = 0; mode < 4; ++mode) {
      struct hk_cmd_buffer *a = cmd_new(), *b = cmd_new();
      struct hk_queue *q = queue_new();
      for (unsigned i = 0; i < 3; ++i) {
         struct hk_cs *clear = tracked_render(a, 1u << i, false);
         if (!i) {
            clear->sync.has_fs = true;
            continue;
         }
         clear->stats.cmds = 0;
         clear->sync.has_fs = false;
         clear->sync.vtx_read_buf_tracked_cmds = 0;
      }
      barrier(a, VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT, write_access,
              vs | fs, read_access);
      struct hk_cs *r = tracked_render(b, 4, false);
      r->sync.dep[vdm].prior = r->sync.dep_ta[vdm].prior = HK_SYNC_GFX;
      a->sync.used_alias_att_bloom = true;
      a->sync.alias_att_bloom_gen = dev->image_va_alias_gen - 1;
      a->sync.alias_buf_img_gen = dev->buf_img_va_alias_gen - (mode == 1);
      if (mode == 2)
         r->sync.vtx_images = true;
      if (mode == 3)
         q->sync.load_hazard_frag = false;
      struct hk_cmd_buffer *cmds[] = {a, b};
      CHECK(hk_sync_resolve_submit(q, cmds, 2, false, false, 0, NULL));
      CHECK(r->sync.resolved.barrier[vdm] == 3);
      CHECK(r->sync.resolved.barrier_ta[vdm] == (mode ? 3 : none));
   }
}

/* Verify CB18 image-batch split preservation and true MainFwd rt0 RAW
 * soundness: two multi-dispatch image-compute batches sharing the same local
 * VDM producer keep separate records so submit-time filtering resolves each
 * batch independently; any batch reading MainFwd's rt0 attachment retains its
 * VDM wait while an attachment-disjoint batch resolves cleanly without VDM
 * serialization. */
static void
test_cb18_image_batches_split_and_raw_soundness(void)
{
   const enum agx_chip saved_chip = dev->dev.chip;
   const uint64_t saved_features = dev->dev.params.features;
   dev->dev.chip = AGX_CHIP_G16G;
   dev->dev.params.features = DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS |
                              DRM_ASAHI_FEATURE_COMPUTE_TA_BARRIERS |
                              DRM_ASAHI_FEATURE_RENDER_STAGE_PREFIXES_V2 |
                              DRM_ASAHI_FEATURE_ORDERED_PARTIAL_RENDERS |
                              DRM_ASAHI_FEATURE_FRAGMENT_BARRIERS;

   const uint64_t att_main_rt0 = BITFIELD64_BIT(5);
   const uint64_t img_post_a = BITFIELD64_BIT(6);
   const uint64_t img_post_b = BITFIELD64_BIT(7);

   /* 1. End-of-recording merge keeps two tracked multi-dispatch image-compute
    *    batches separate while preserving their CDM producer edge, and merges
    *    them if tracking becomes incomplete. */
   struct hk_cmd_buffer *mid = cmd_new();
   struct hk_cs *producer = tracked_render(mid, att_main_rt0, false);
   struct hk_cs *first = tracked_dispatch(mid, 0x50000, 0x20000, img_post_a,
                                          att_main_rt0);
   struct hk_cs *last = tracked_dispatch(mid, 0, 0x60000, img_post_b,
                                         img_post_a);
   test_mode = 0;
   first->stats.cmds = first->sync.cdm_img_access_cmds =
      first->sync.cdm_write_img_cmds = first->sync.cdm_write_buf_tracked_cmds =
         first->sync.cdm_read_buf_tracked_cmds = 8;
   last->stats.cmds = last->sync.cdm_img_access_cmds =
      last->sync.cdm_write_img_cmds = last->sync.cdm_write_buf_tracked_cmds =
         last->sync.cdm_read_buf_tracked_cmds = 17;
   first->sync.cdm_vtx_consumer_cut = first->sync.cdm_gpu_buf_publish = true;
   first->sync.dep[vdm].cut = last->sync.dep[vdm].cut = producer;
   last->sync.dep[cdm].cut = first;
   tracked_render(mid, BITFIELD64_BIT(9), false)->sync.dep[cdm].cut = last;
   tracked_dispatch(mid, 0x70000, 0x71000, BITFIELD64_BIT(10), 0);
   CHECK(hk_sync_merge_delays(mid, first, last));
   last->sync.cdm_img_access_cmds--;
   CHECK(!hk_sync_merge_delays(mid, first, last));
   last->sync.cdm_img_access_cmds++;
   hk_cmd_buffer_merge_control_streams(mid);
   CHECK(list_length(&mid->control_streams) == 5);
   CHECK(first->stats.cmds == 8 && last->stats.cmds == 17);
   CHECK(last->sync.dep[cdm].cut == first);

   /* 2. Submit-time resolution: first batch reads MainFwd rt0 -> MUST retain
    *    barrier[vdm] == 1 (true RAW); second batch reads only first's output
    *    image (disjoint from MainFwd rt0) -> keeps CDM edge on first and drops
    *    redundant direct VDM wait. */
   struct hk_queue *q = queue_new();
   submit(q, mid);
   CHECK(first->sync.resolved.barrier[vdm] == 1);
   CHECK(last->sync.resolved.barrier[cdm] == first->sync.resolved.index);
   CHECK(last->sync.resolved.barrier[vdm] == none);

   dev->dev.chip = saved_chip;
   dev->dev.params.features = saved_features;
}

/* Verify BeamNG shadow cascade overlap and fail-closed hazard soundness:
 * After an alpha-tested shadow render (has_fs=true, exact VTX/FS read buffer
 * ranges, attachment-only writes), a pure-buffer shadow cull compute stream
 * MUST drop barrier[vdm] -> none when VA-disjoint (unlocking cascade overlap),
 * and MUST retain barrier[vdm] == 1 for every real hazard:
 *   mode 0: VA-disjoint pure-buffer cull -> barrier[vdm] == none
 *   mode 1: FS-read WAR (cull writes buffer read by shadow FS) -> waits
 *   mode 2: VTX-read WAR (cull writes buffer read by shadow VS) -> waits
 *   mode 3: Image RAW (cull reads shadow depth attachment) -> waits
 *   mode 4: UAB alias_fd set -> fail-closed, waits
 *   mode 5: Concurrent UAB writer (buf_update_writers != 0) -> fail-closed, waits */
static void
test_beamng_shadow_cascade_overlap_and_hazards(void)
{
   const enum agx_chip saved_chip = dev->dev.chip;
   const uint64_t saved_features = dev->dev.params.features;
   dev->dev.chip = AGX_CHIP_G16G;
   dev->dev.params.features = DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS |
                              DRM_ASAHI_FEATURE_COMPUTE_TA_BARRIERS |
                              DRM_ASAHI_FEATURE_RENDER_STAGE_PREFIXES_V2 |
                              DRM_ASAHI_FEATURE_ORDERED_PARTIAL_RENDERS |
                              DRM_ASAHI_FEATURE_FRAGMENT_BARRIERS;

   enum {
      DISJOINT = 0,
      FS_READ_WAR = 1,
      VTX_READ_WAR = 2,
      IMG_RAW = 3,
      UAB_ALIAS_FD = 4,
      UAB_WRITER_BUSY = 5,
   };

   struct hk_descriptor_set_layout *uab_layout =
      rzalloc_size(ctx, sizeof(*uab_layout) +
                        sizeof(struct hk_descriptor_set_binding_layout));
   uab_layout->binding_count = 1;
   uab_layout->binding[0] = (struct hk_descriptor_set_binding_layout){
      .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .flags = VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT,
      .stage_flags = VK_SHADER_STAGE_COMPUTE_BIT,
      .array_size = 1,
      .offset = 0,
      .stride = sizeof(struct hk_storage_buffer_address),
   };
   struct hk_storage_buffer_address ssbo_desc = {
      .base = {.base_addr = 0x90000, .size = 0x1000},
      .size64 = 0x1000,
   };

   const uint64_t shadow_att = BITFIELD64_BIT(3);
   for (unsigned mode = DISJOINT; mode <= UAB_WRITER_BUSY; ++mode) {
      test_mode = mode;
      struct hk_queue *q = queue_new();
      struct hk_cmd_buffer *cb = cmd_new();

      /* Alpha-tested shadow render: reads VS buffer 0x20000 and FS buffer 0x30000,
       * writes only depth attachment shadow_att (no SSBO/storage-image writes). */
      struct hk_cs *r_sh = tracked_render(cb, shadow_att, false);
      r_sh->sync.has_fs = true;
      hk_sync_va_ranges_init_exact(&r_sh->sync.vtx_read_buf_ranges);
      CHECK(hk_sync_va_ranges_add_size(&r_sh->sync.vtx_read_buf_ranges,
                                       0x20000, 0x1000));
      r_sh->sync.vtx_read_buf_tracked_cmds = r_sh->stats.cmds;
      hk_sync_va_ranges_init_exact(&r_sh->sync.fs_read_buf_ranges);
      CHECK(hk_sync_va_ranges_add_size(&r_sh->sync.fs_read_buf_ranges,
                                       0x30000, 0x1000));
      r_sh->sync.fs_read_buf_tracked_cmds = r_sh->stats.cmds;

      barrier(cb, VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT, write_access,
              comp, read_access | write_access);

      const uint64_t write_va =
         mode == FS_READ_WAR ? 0x30000 :
         mode == VTX_READ_WAR ? 0x20000 : 0x80000;
      const uint64_t read_img = mode == IMG_RAW ? shadow_att : 0;
      struct hk_cs *c_cull = tracked_dispatch(cb, write_va, 0x70000, 0, read_img);

      struct hk_descriptor_set uab_set = {
         .layout = uab_layout,
         .mapped_ptr = &ssbo_desc,
         .size = sizeof(ssbo_desc),
         .alloc_id = 99,
         .buf_update_gen = 2,
         .buf_written_end_valid = true,
         .buf_written_end = sizeof(ssbo_desc),
         .has_alias_fd = (mode == UAB_ALIAS_FD),
         .buf_update_writers = (mode == UAB_WRITER_BUSY) ? 1 : 0,
      };
      if (mode == UAB_ALIAS_FD || mode == UAB_WRITER_BUSY) {
         CHECK(hk_sync_deferred_buf_sets_add(
            &c_cull->sync.cdm_write_uab_buf_sets, &uab_set, uab_set.alloc_id,
            VK_SHADER_STAGE_COMPUTE_BIT, HK_SYNC_BUF_KIND_SSBO, UINT64_MAX));
      }

      submit(q, cb);
      const struct hk_sync_resolved *res = &c_cull->sync.resolved;
      if (mode == DISJOINT) {
         CHECK(res->barrier[vdm] == none && res->prior[vdm] == 0);
         CHECK(res->barrier_ta[vdm] == none && res->prior_ta[vdm] == 0);
      } else if (mode == VTX_READ_WAR) {
         /* Only TA reads vtx_read_buf_ranges; CDM demotes cleanly to TA-only. */
         CHECK(res->barrier[vdm] == none && res->prior[vdm] == 0);
         CHECK(res->barrier_ta[vdm] == 1 && res->ta_split);
      } else {
         CHECK(res->barrier[vdm] == 1);
      }
   }

   dev->dev.chip = saved_chip;
   dev->dev.params.features = saved_features;
}

static void
test_overlap_v2_sync_tracking_contracts(void)
{
   /* Verify the three M4 BeamNG overlap_v2 sync-tracking contracts and the
    * ORDERED_PARTIAL_RENDERS (load_hazard_frag_cdm) unknown-attachment rule:
    * 1. fs2cs_recording keeps replacement CDM streams tracked
    *    (has_untracked_gfx_cdm == false) while ordinary GFX CDM fails closed.
    * 2. pure_img_meta_draw keeps optimal-image meta blits buffer-exact and
    *    records pure_img_meta_src_bloom, while non-pure meta poisons buffers.
    * 3. hk_sync_note_cdm_image_write_begin/end_ex tracks storage-decomp /
    *    raw-image-copy launches accurately and fails closed on NULL image.
    * 4. Unknown att_bloom (UINT64_MAX, e.g. swapchain) allows TA overlap with
    *    a disjoint pure-image CDM only when load_hazard_frag_cdm is enabled,
    *    and fails closed without ORDERED_PARTIAL_RENDERS. */

   /* 1. fs2cs_recording tracking */
   for (unsigned mode = 0; mode < 2; ++mode) {
      test_mode = mode;
      struct hk_cmd_buffer *cmd = cmd_new();
      cmd->sync.kind_override = HK_SYNC_GFX;
      cmd->state.fs2cs_recording = (mode == 0);
      struct hk_cs *cs = rzalloc(ctx, struct hk_cs);
      cs->type = HK_CS_CDM;
      list_addtail(&cs->node, &cmd->control_streams);
      cmd->current_cs.cs = cs;
      hk_sync_stream_created(cmd, cs, &cmd->current_cs.cs, true);
      CHECK(cs->sync.has_untracked_gfx_cdm == (mode != 0));
      cmd->state.fs2cs_recording = false;
      cmd->sync.kind_override = 0;
   }

   /* 2. pure_img_meta_draw buffer exactness + src bloom tracking */
   for (unsigned mode = 0; mode < 2; ++mode) {
      test_mode = 10 + mode;
      struct hk_cmd_buffer *cmd = cmd_new();
      const uint64_t src_bloom = hk_sync_image_bloom(0x600000);
      cmd->in_meta = true;
      cmd->state.pure_img_meta_draw = (mode == 0);
      cmd->state.pure_img_meta_src_bloom = src_bloom;
      hk_sync_begin_rendering(cmd, false);
      cmd->state.gfx.render.att_bloom = hk_sync_image_bloom(0x700000);
      cmd->state.gfx.render.sync_atts_exact = true;
      struct hk_cs *cs = node(cmd, false);
      hk_sync_end_rendering(cmd, false);
      if (mode == 0) {
         CHECK(cs->sync.fs_read_buf_ranges.exact);
         CHECK(cs->sync.fs_write_buf_ranges.exact);
         CHECK((cs->sync.read_img_bloom & src_bloom) == src_bloom);
      } else {
         CHECK(!cs->sync.fs_read_buf_ranges.exact);
         CHECK(!cs->sync.fs_write_buf_ranges.exact);
      }
   }

   /* 3. storage-decomp / raw-copy hk_sync_note_cdm_image_write_begin/end_ex */
   for (unsigned mode = 0; mode < 2; ++mode) {
      test_mode = 20 + mode;
      struct hk_cmd_buffer *cmd = cmd_new();
      struct hk_cs *cs = rzalloc(ctx, struct hk_cs);
      cs->type = HK_CS_CDM;
      list_addtail(&cs->node, &cmd->control_streams);
      cmd->current_cs.cs = cs;
      hk_sync_stream_created(cmd, cs, &cmd->current_cs.cs, true);
      cs->sync.kind = HK_SYNC_COMPUTE | HK_SYNC_GFX_MEM;
      struct hk_image img = {
         .vk = {
            .image_type = VK_IMAGE_TYPE_2D,
            .tiling = VK_IMAGE_TILING_OPTIMAL,
         },
         .plane_count = 1,
         .planes = {{.addr = 0x800000}},
      };
      struct hk_sync_cdm_write_scope scope;
      hk_sync_note_cdm_image_write_begin(cmd, &scope);
      cs->stats.cmds = 1;
      hk_sync_note_cdm_image_write_end_ex(cmd, &scope,
                                         mode == 0 ? &img : NULL, true, true,
                                         false);
      if (mode == 0) {
         CHECK(cs->sync.cdm_write_img_cmds == 1);
         CHECK(cs->sync.cdm_tracked_write_bloom == hk_sync_image_bloom(0x800000));
         CHECK(hk_sync_cdm_write_img_exact(cs, cs->sync.kind, false));
      } else {
         CHECK(!hk_sync_cdm_write_img_exact(cs, cs->sync.kind, false));
      }
   }

   /* 4. Unknown att_bloom (UINT64_MAX) under load_hazard_frag_cdm on/off */
   for (unsigned mode = 0; mode < 2; ++mode) {
      test_mode = 30 + mode;
      struct hk_queue *q = queue_new();
      q->sync.load_hazard_frag_cdm = (mode == 0);
      struct hk_cmd_buffer *cmd = cmd_new();
      struct hk_cs *c = node(cmd, true);
      c->sync.kind = HK_SYNC_COMPUTE | HK_SYNC_GFX_MEM;
      c->stats.cmds = 1;
      c->sync.cdm_pure_opt_img_cmds = 1;
      c->sync.cdm_write_img_dims = HK_IMG_DIM_2D;
      c->sync.cdm_write_img_bloom = hk_sync_image_bloom(0x100000);
      barrier(cmd, comp, write_access, vs | fs, read_access);
      struct hk_cs *r = node(cmd, false);
      CHECK(r->sync.att_bloom == UINT64_MAX);
      hk_sync_vertex_images_bloom(cmd, r, hk_sync_image_bloom(0x200000));
      submit(q, cmd);
      CHECK(r->sync.resolved.barrier[cdm] == 1);
      CHECK(r->sync.resolved.barrier_ta[cdm] == (mode == 0 ? none : 1));
   }
   test_mode = 0;
}

/* Verify hk_sync_note_cdm_image_copy_end() exact tracking (including UAB
 * coexistence and fail-closed negatives) and CB14 S1(img)->S2(pure-buf cull)
 * ->S3(meta image copy) split preservation across both record-time split and
 * EndCommandBuffer() merge, plus downstream TA disjointness/RAW soundness. */
static void
test_cdm_image_copy_tracking_and_cb14_meta_split(void)
{
   const enum agx_chip saved_chip = dev->dev.chip;
   const uint64_t saved_feats = dev->dev.params.features;
   dev->dev.chip = AGX_CHIP_G16G;
   dev->dev.params.features = DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS |
                              DRM_ASAHI_FEATURE_COMPUTE_TA_BARRIERS |
                              DRM_ASAHI_FEATURE_RENDER_STAGE_PREFIXES_V2 |
                              DRM_ASAHI_FEATURE_ORDERED_PARTIAL_RENDERS |
                              DRM_ASAHI_FEATURE_FRAGMENT_BARRIERS;

   enum {
      COPY_OK = 0,
      COPY_OK_WITH_UAB,
      COPY_NEG_NULL_SRC,
      COPY_NEG_SRC_ALIAS_FD,
      COPY_NEG_SRC_BUF_ALIAS,
      COPY_NEG_SRC_LINEAR,
      COPY_NEG_DST_SPARSE,
      COPY_NEG_WRITE_END_FALLBACK,
   };
   for (unsigned mode = COPY_OK; mode <= COPY_NEG_WRITE_END_FALLBACK; ++mode) {
      test_mode = 300 + mode;
      struct hk_cmd_buffer *cmd = cmd_new();
      struct hk_cs *cs = rzalloc(ctx, struct hk_cs);
      cs->type = HK_CS_CDM;
      list_addtail(&cs->node, &cmd->control_streams);
      cmd->current_cs.cs = cs;
      hk_sync_stream_created(cmd, cs, &cmd->current_cs.cs, true);
      cs->sync.kind = HK_SYNC_XFER | HK_SYNC_GFX_MEM;

      struct hk_image src = {
         .vk = {
            .image_type = VK_IMAGE_TYPE_2D,
            .tiling = mode == COPY_NEG_SRC_LINEAR ? VK_IMAGE_TILING_LINEAR
                                                  : VK_IMAGE_TILING_OPTIMAL,
         },
         .plane_count = 1,
         .planes = {{.addr = 0x810000}},
         .alias_fd = mode == COPY_NEG_SRC_ALIAS_FD,
         .has_buf_va_alias = mode == COPY_NEG_SRC_BUF_ALIAS,
      };
      struct hk_image dst = {
         .vk = {
            .image_type = VK_IMAGE_TYPE_2D,
            .tiling = VK_IMAGE_TILING_OPTIMAL,
            .create_flags = mode == COPY_NEG_DST_SPARSE
                               ? VK_IMAGE_CREATE_SPARSE_BINDING_BIT
                               : 0,
         },
         .plane_count = 1,
         .planes = {{.addr = 0x820000}},
      };
      const uint64_t b_src = hk_sync_image_bloom(0x810000);
      const uint64_t b_dst = hk_sync_image_bloom(0x820000);
      const uint64_t b_uab_base = hk_sync_image_bloom(0x830000);

      if (mode == COPY_OK_WITH_UAB) {
         cs->stats.cmds = 1;
         cs->sync.cdm_img_access_cmds = 1;
         cs->sync.cdm_write_img_cmds = 1;
         cs->sync.cdm_write_img_tile_tracked_cmds = 1;
         cs->sync.cdm_write_buf_tracked_cmds = 1;
         cs->sync.cdm_read_buf_tracked_cmds = 1;
         cs->sync.cdm_img_access_bloom = UINT64_MAX;
         cs->sync.cdm_access_uab_base_bloom = b_uab_base;
         cs->sync.cdm_access_uab_img_sets.count = 1;
      }

      struct hk_sync_cdm_write_scope scope;
      hk_sync_note_cdm_image_write_begin(cmd, &scope);
      cs->stats.cmds++;
      if (mode == COPY_NEG_WRITE_END_FALLBACK) {
         hk_sync_note_cdm_image_write_end(cmd, &scope, &dst);
      } else {
         hk_sync_note_cdm_image_copy_end(
            cmd, &scope, mode == COPY_NEG_NULL_SRC ? NULL : &src, &dst);
      }

      if (mode == COPY_OK) {
         CHECK(cs->sync.reads_images && cs->sync.writes_images);
         CHECK(cs->sync.cdm_tracked_write_bloom == b_dst);
         CHECK(cs->sync.cdm_write_img_partial_bloom == b_dst);
         CHECK(cs->sync.cdm_img_access_bloom == (b_src | b_dst));
         CHECK(cs->sync.cdm_access_uab_base_bloom == (b_src | b_dst));
         CHECK(!cs->sync.cdm_access_uab_poisoned);
         CHECK(cs->sync.cdm_dst_only_img_cmds == 0);
         CHECK(hk_sync_cdm_write_img_exact(cs, cs->sync.kind, false));
         CHECK(hk_sync_cdm_img_access_exact(cs, cs->sync.kind, false));
         CHECK(hk_sync_cdm_buf_write_exact(cs, cs->sync.kind, false));
         CHECK(hk_sync_cdm_buf_read_exact(cs, cs->sync.kind, false));
      } else if (mode == COPY_OK_WITH_UAB) {
         CHECK(cs->sync.cdm_img_access_cmds == 2);
         CHECK(cs->sync.cdm_img_access_bloom == UINT64_MAX);
         CHECK(!cs->sync.cdm_access_uab_poisoned);
         CHECK(cs->sync.cdm_access_uab_base_bloom ==
               (b_uab_base | b_src | b_dst));
         CHECK(hk_sync_cdm_img_access_exact(cs, cs->sync.kind, false));
      } else if (mode == COPY_NEG_WRITE_END_FALLBACK) {
         CHECK(cs->sync.cdm_read_buf_poisoned);
         CHECK(cs->sync.cdm_access_uab_poisoned);
         CHECK(!hk_sync_cdm_img_access_exact(cs, cs->sync.kind, false));
         CHECK(!hk_sync_cdm_buf_read_exact(cs, cs->sync.kind, false));
      } else {
         CHECK(cs->sync.cdm_write_buf_poisoned);
         CHECK(cs->sync.cdm_read_buf_poisoned);
         CHECK(cs->sync.cdm_access_uab_poisoned);
         CHECK(!hk_sync_cdm_write_img_exact(cs, cs->sync.kind, false));
         CHECK(!hk_sync_cdm_img_access_exact(cs, cs->sync.kind, false));
         CHECK(!hk_sync_cdm_buf_write_exact(cs, cs->sync.kind, false));
         CHECK(!hk_sync_cdm_buf_read_exact(cs, cs->sync.kind, false));
      }
   }

   /* Subtest B: CB14 S1(vdm+img) -> S2(pure-buf cull) -> S3(meta image copy)
    * split preservation + DAG rewind + downstream TA disjointness/RAW check. */
   enum {
      CB14_OK = 0,
      CB14_NEG_S2_RAW_S1,
      CB14_NEG_TA_RAW_S3_DST,
   };
   for (unsigned mode = CB14_OK; mode <= CB14_NEG_TA_RAW_S3_DST; ++mode) {
      test_mode = 320 + mode;
      struct hk_queue *q = queue_new();
      struct hk_image img_src = {
         .vk = {
            .image_type = VK_IMAGE_TYPE_2D,
            .tiling = VK_IMAGE_TILING_OPTIMAL,
         },
         .plane_count = 1,
         .planes = {{.addr = 0x910000}},
      };
      struct hk_image img_dst = {
         .vk = {
            .image_type = VK_IMAGE_TYPE_2D,
            .tiling = VK_IMAGE_TILING_OPTIMAL,
         },
         .plane_count = 1,
         .planes = {{.addr = 0x920000}},
      };
      const uint64_t b_src = hk_sync_image_bloom(0x910000);
      const uint64_t b_dst = hk_sync_image_bloom(0x920000);
      const uint64_t b_other = hk_sync_image_bloom(0x930000);
      const uint64_t b_att_after = hk_sync_image_bloom(0x940000);

      struct hk_cmd_buffer *cb13 = cmd_new();
      struct hk_cs *r_cb13 = tracked_render(cb13, b_src, false);
      CHECK(hk_sync_va_ranges_add_size(&r_cb13->sync.fs_read_buf_ranges,
                                       0x40000, 64));

      struct hk_cmd_buffer *cb14 = cmd_new();
      struct hk_cs *s1 = tracked_dispatch(cb14, 0x30000, 0x31000, b_other, b_src);
      s1->sync.dep[vdm].prior = HK_SYNC_GFX;
      cb14->current_cs.cs = s1;

      /* Pure-buffer cull splits out of S1. */
      hk_sync_maybe_split_image_buf_cs(cb14, false, true);
      CHECK(cb14->current_cs.cs == NULL);
      const uint64_t s2_rd = mode == CB14_NEG_S2_RAW_S1 ? 0x30000 : 0x81000;
      struct hk_cs *s2 = tracked_dispatch(cb14, 0x80000, s2_rd, 0, 0);
      s2->sync.dep[vdm].prior = HK_SYNC_GFX;
      s2->sync.dep[cdm].cut = s1;
      cb14->current_cs.cs = s2;

      /* Meta image copy splits out of S2 even though S1 covered dep[vdm]. */
      hk_sync_maybe_split_image_buf_cs(cb14, true, false);
      CHECK(cb14->current_cs.cs == NULL);

      struct hk_cs *s3 = rzalloc(ctx, struct hk_cs);
      s3->type = HK_CS_CDM;
      list_addtail(&s3->node, &cb14->control_streams);
      cb14->current_cs.cs = s3;
      hk_sync_stream_created(cb14, s3, &cb14->current_cs.cs, true);
      s3->sync.kind = HK_SYNC_XFER | HK_SYNC_GFX_MEM;
      s3->sync.dep[vdm].prior = HK_SYNC_GFX;
      s3->sync.dep[cdm].cut = s2;
      struct hk_sync_cdm_write_scope scope;
      hk_sync_note_cdm_image_write_begin(cb14, &scope);
      s3->stats.cmds = 1;
      hk_sync_note_cdm_image_copy_end(cb14, &scope, &img_src, &img_dst);

      /* EndCommandBuffer() merge gate preserves both splits. */
      CHECK(hk_sync_merge_delays(cb14, s1, s2));
      CHECK(hk_sync_merge_delays(cb14, s2, s3));

      /* Downstream render after S3 (models CB18 i=56/57 after a6b1731e). */
      struct hk_cs *r_after = tracked_render(cb14, b_att_after, false);
      r_after->sync.vtx_images = true;
      r_after->sync.vtx_img_dims = HK_IMG_DIM_2D;
      r_after->sync.vtx_img_bloom =
         mode == CB14_NEG_TA_RAW_S3_DST ? b_dst : b_other;
      r_after->sync.dep[cdm].cut = s3;
      r_after->sync.dep_ta[cdm].cut = s3;

      struct hk_cmd_buffer *cbs[] = {cb13, cb14};
      struct hk_sync_resolved res[5] = {0};
      hk_sync_assign_submit_slots(cb13);
      hk_sync_assign_submit_slots(cb14);
      CHECK(hk_sync_resolve_submit(q, cbs, 2, false, false, 0, res));

      /* S1 and S3 wait on R_cb13; S2 rewinds past R_cb13! */
      CHECK(res[1].barrier[vdm] == 1);
      CHECK(res[2].barrier[vdm] == none);
      CHECK(res[3].barrier[vdm] == 1);
      if (mode == CB14_NEG_S2_RAW_S1)
         CHECK(res[2].barrier[cdm] == 1);
      else
         CHECK(res[2].barrier[cdm] == none);

      /* R_after TA rewinds past S3 when VS images are disjoint from S3 dst,
       * and fails closed on real RAW when VS samples S3 dst. */
      if (mode == CB14_NEG_TA_RAW_S3_DST)
         CHECK(res[4].barrier_ta[cdm] == 3);
      else
         CHECK(res[4].barrier_ta[cdm] != 3);
   }

   dev->dev.chip = saved_chip;
   dev->dev.params.features = saved_feats;
   test_mode = 0;
}

/* Verify exact plane-VA attachment disproof (hk_sync_late_vtx_images_disjoint_from_atts)
 * and fs_write_buf_exact checking in both hoist_vdm_ord_safe_for_cdm_ta_skip()
 * and DAG ta_excludes_render(), plus every fail-closed negative mode. */
static void
test_hoist_vdm_ta_skip_late_vtx_att_disjoint_and_fs_write_buf(void)
{
   const enum agx_chip saved_chip = dev->dev.chip;
   const uint64_t saved_feats = dev->dev.params.features;
   dev->dev.chip = AGX_CHIP_G16G;
   dev->dev.params.features = DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS |
                              DRM_ASAHI_FEATURE_COMPUTE_TA_BARRIERS |
                              DRM_ASAHI_FEATURE_RENDER_STAGE_PREFIXES_V2 |
                              DRM_ASAHI_FEATURE_ORDERED_PARTIAL_RENDERS |
                              DRM_ASAHI_FEATURE_FRAGMENT_BARRIERS;

   const uint64_t read_va = UINT64_C(0x5f80600000);
   const uint64_t write_va = UINT64_C(0x5fb7000000);
   const uint64_t extra_va = UINT64_C(0x5f80610000);
   const uint64_t bit = BITFIELD64_BIT(19);
   const uint64_t extra_bit = hk_sync_image_bloom(extra_va);
   CHECK(hk_sync_image_bloom(read_va) == bit);
   CHECK(hk_sync_image_bloom(write_va) == bit);
   CHECK(extra_bit != 0 && extra_bit != bit);

   enum {
      MODE_BLOOM_COLLISION_DISJOINT = 0,
      MODE_REAL_SAME_VA,
      MODE_STATIC_VS_BLOOM,
      MODE_INCOMPLETE_WRITTEN_ATTS,
      MODE_ALIAS_IMAGE_RENDER,
      MODE_PRIOR_SUBMISSION_NO_UAF,
      MODE_FS_WRITE_BUF_DISJOINT,
      MODE_FS_WRITE_BUF_RAW_CL,
      MODE_STALE_ATT_BLOOM,
   };

   for (unsigned path = 0; path < 2; ++path) {
      /* path 0: exercise hoist_vdm_ord_safe_for_cdm_ta_skip() (transitive
       * VDM wait via c1, r_v_ta == 0 < c_vdm_wait).
       * path 1: exercise DAG ta_rewind_vdm() / ta_excludes_render() (direct
       * VDM wait on r). */
      for (unsigned mode = MODE_BLOOM_COLLISION_DISJOINT;
           mode <= MODE_STALE_ATT_BLOOM; ++mode) {
         test_mode = 400 + path * 20 + mode;
         struct hk_queue *q = queue_new();
         struct hk_image att_img = {
            .vk = {
               .image_type = VK_IMAGE_TYPE_2D,
               .tiling = VK_IMAGE_TILING_OPTIMAL,
            },
            .plane_count = 1,
            .planes = {{.addr = mode == MODE_REAL_SAME_VA ? read_va
                                                          : write_va}},
         };

         struct hk_cmd_buffer *cb_prod = cmd_new();
         struct hk_cs *v1 = tracked_render(cb_prod, bit, false);
         CHECK(hk_sync_att_list_add(&v1->sync.written_atts, &att_img, 0, 0, 1,
                                    HK_SYNC_ATT_COLOR));
         if (mode == MODE_INCOMPLETE_WRITTEN_ATTS)
            v1->sync.att_bloom |= extra_bit;
         if (mode == MODE_ALIAS_IMAGE_RENDER)
            v1->sync.alias_image_render = true;
         if (mode == MODE_STALE_ATT_BLOOM) {
            cb_prod->sync.used_alias_att_bloom = true;
            cb_prod->sync.alias_att_bloom_gen = dev->image_va_alias_gen - 1;
         }
         if (mode == MODE_FS_WRITE_BUF_DISJOINT ||
             mode == MODE_FS_WRITE_BUF_RAW_CL) {
            v1->sync.kind |= HK_SYNC_GFX_MEM;
            hk_sync_va_ranges_init_exact(&v1->sync.fs_write_buf_ranges);
            const uint64_t fs_wr =
               mode == MODE_FS_WRITE_BUF_RAW_CL ? 0x70040 : 0x60000;
            CHECK(hk_sync_va_ranges_add_size(&v1->sync.fs_write_buf_ranges,
                                             fs_wr, 64));
            v1->sync.fs_write_buf_tracked_cmds = 1;
         }

         if (mode == MODE_PRIOR_SUBMISSION_NO_UAF) {
            /* Submit v1 in a prior submission, then wipe written_atts pointer
             * to guarantee prior-submission ring entries are NEVER
             * dereferenced. */
            hk_sync_assign_submit_slots(cb_prod);
            struct hk_sync_resolved prev_res[1] = {0};
            struct hk_cmd_buffer *prev_cbs[1] = {cb_prod};
            CHECK(hk_sync_resolve_submit(q, prev_cbs, 1, false, false, 0,
                                         prev_res));
            q->sync.recent_vdm_att[0].written_atts.refs[0].image =
               (const void *)(uintptr_t)0xdeadbeefULL;
         }

         struct hk_cmd_buffer *cb_mid = cmd_new();
         struct hk_cs *c1 = tracked_dispatch(cb_mid, 0x30000, 0x31000, 0, 0);
         c1->sync.kind = HK_SYNC_GFX | HK_SYNC_GFX_MEM;
         c1->sync.dep[vdm].prior = HK_SYNC_GFX;

         struct hk_cmd_buffer *cb_main = cmd_new();
         struct hk_cs *p = tracked_dispatch(cb_main, 0, 0x50000, 0, 0);
         p->sync.kind = HK_SYNC_GFX | HK_SYNC_GFX_MEM;
         p->sync.indirect_vdm_pre_gfx = true;
         p->sync.pre_gfx_no_img_sync = true;
         p->sync.indirect_buf_ranges = p->sync.cdm_read_buf_ranges;
         p->sync.indirect_buf_tracked_cmds = 1;

         const uint64_t b_main = hk_sync_image_bloom(0x5f90000000ULL);
         struct hk_cs *r = tracked_render(cb_main, b_main, false);
         hk_sync_va_ranges_init_exact(&r->sync.vtx_read_buf_ranges);
         CHECK(hk_sync_va_ranges_add_size(&r->sync.vtx_read_buf_ranges, 0x70000,
                                          64));
         r->sync.vtx_images = true;
         r->sync.vtx_img_unsafe = true;
         r->sync.vtx_img_deferred = true;
         r->sync.vtx_img_dims = HK_IMG_DIM_2D;

         struct hk_descriptor_set_layout *vl = late_image_layout(true);
         struct hk_descriptor_set *vs_set =
            rzalloc(ctx, struct hk_descriptor_set);
         vs_set->layout = vl;
         vs_set->alloc_id = 77;
         vs_set->uab_vs_img_vas.va[0] = read_va;
         vs_set->uab_vs_img_vas.va[1] = extra_va;
         vs_set->vs_img_bloom = bit | extra_bit;
         CHECK(hk_sync_deferred_img_sets_add(&r->sync.vtx_uab_img_sets, vs_set,
                                             vs_set->alloc_id));
         if (mode == MODE_STATIC_VS_BLOOM)
            r->sync.vtx_img_bloom = bit;
         r->sync.dep[cdm].cut = r->sync.dep_ta[cdm].cut = p;
         if (path == 1) {
            r->sync.dep[vdm].prior = HK_SYNC_GFX;
            r->sync.dep_ta[vdm].prior = HK_SYNC_GFX;
         }

         const bool expect_disjoint = (mode == MODE_BLOOM_COLLISION_DISJOINT ||
                                       mode == MODE_FS_WRITE_BUF_DISJOINT);
         if (mode == MODE_PRIOR_SUBMISSION_NO_UAF) {
            hk_sync_assign_submit_slots(cb_mid);
            hk_sync_assign_submit_slots(cb_main);
            struct hk_cmd_buffer *cbs[2] = {cb_mid, cb_main};
            struct hk_sync_resolved res[3] = {0};
            uint32_t emit[3] = {0};
            const uint64_t base[HK_SYNC_NUM_SQ] = {
               q->sync.submitted[vdm],
               q->sync.submitted[cdm],
            };
            CHECK(hk_sync_resolve_submit(q, cbs, 2, false, false, 0, res));
            if (path == 1) {
               CHECK(res[2].prior_ta[vdm] == 1);
            } else {
               const unsigned moved = hk_sync_hoist_pre_gfx_cdms_ex(
                  &q->sync, cbs, 2, base, 1, 2, res, 3, NULL, false, UINT32_MAX,
                  false, false, false, emit);
               CHECK(moved == 0);
               CHECK(res[1].index > res[0].index);
            }
         } else {
            hk_sync_assign_submit_slots(cb_prod);
            hk_sync_assign_submit_slots(cb_mid);
            hk_sync_assign_submit_slots(cb_main);
            struct hk_cmd_buffer *cbs[3] = {cb_prod, cb_mid, cb_main};
            struct hk_sync_resolved res[4] = {0};
            uint32_t emit[4] = {0};
            const uint64_t base[HK_SYNC_NUM_SQ] = {
               q->sync.submitted[vdm],
               q->sync.submitted[cdm],
            };
            const uint32_t stale_cb =
               mode == MODE_STALE_ATT_BLOOM ? 0u : UINT32_MAX;
            CHECK(hk_sync_resolve_submit(q, cbs, 3, false, false, 0, res));
            if (path == 1) {
               if (expect_disjoint)
                  CHECK(res[3].barrier_ta[vdm] == none);
               else
                  CHECK(res[3].barrier_ta[vdm] == 1);
            } else {
               CHECK(res[1].barrier[vdm] == 1);
               CHECK(res[2].barrier[vdm] == none);
               CHECK(res[3].barrier_ta[vdm] == none);
               const unsigned moved = hk_sync_hoist_pre_gfx_cdms_ex(
                  &q->sync, cbs, 3, base, 2, 2, res, 4, NULL, false, stale_cb,
                  false, false, false, emit);
               if (expect_disjoint) {
                  CHECK(moved == 1);
                  CHECK(res[2].index == 1);
                  CHECK(res[1].index == 2);
                  CHECK(res[3].barrier_ta[cdm] == 1);
               } else {
                  CHECK(moved == 0);
                  CHECK(res[1].index == 1);
                  CHECK(res[2].index == 2);
               }
            }
         }
      }
   }

   dev->dev.chip = saved_chip;
   dev->dev.params.features = saved_feats;
   test_mode = 0;
}

int
main(int argc, char **argv)
{
   ctx = ralloc_context(NULL);
   if (argc == 2 && !strcmp(argv[1], "--replay")) {
      replay();
      ralloc_free(ctx);
      return 0;
   }
   dev = rzalloc(ctx, struct hk_device);
   dev->dev.chip = AGX_CHIP_G17C;
   dev->dev.params.features = DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS;
   dev->load_hazard_frag = true;
   test_domains();
   test_mixed_transfer();
   test_compute_to_copy();
   test_attachments();
   test_frontier();
   test_dispatch_evidence();
   test_disjoint_cascades();
   test_tile_frontier();
   test_depth_probe();
   test_reduction();
   test_stage_prefixes();
   test_classic_as();
   test_render_consumers();
   test_dag_harmonization();
   test_uab_buf_resolver_and_cache();
   test_uab_cs_write_img_bloom_resolver();
   test_uab_vtx_img_bloom_and_late_collision_resolver();
   test_submit_linear_alias_uab_independence();
   test_va_ranges_coalesce();
   test_per_kind_buf_masks();
   test_uab_submit_time_reusable_cb();
   test_ta_demote_xfer_and_fused_pre_gfx();
   test_pre_gfx_rewind_and_hoist();
   test_dispatch_reads();
   test_opr_ta();
   test_fragment_range_detail();
   test_late_image_collision();
   test_late_shadow_waits();
   test_mixed_meta_hoist();
   test_compute_render_rewind();
   test_transfer_prior();
   test_compute_rewind();
   test_render_ta_rewind();
   test_mode = 0;
   test_set0_ssbo_binding_filter();
   test_whole_tile_cdm_hoist_and_negatives();
   test_ta3d_v3_unlock_and_negatives();
   test_uab_cs_storage_img_and_submit_linear_alias();
   test_vertex_range_detail();
   test_brl_transition_cross_cb_hoist();
   test_shadow_interframe_overlap_fixes();
   test_bare_stamp_carrier_skip();
   test_image_buf_cdm_split_and_merge();
   test_cross_cb_vtx_consumer_cut_split();
   test_draws0_clear_vdm_ta_disjoint();
   test_cb14_gbuf_ta_transitive_producer_hoist();
   test_hoist_per_cb_stale_att_pinning();
   test_cb14_post_image_xfer_no_split_and_cull_rewind();
   test_bug_a_merge_cuts_and_equal_vdm_cut();
   test_cb16_cb17_mainfwd_hoist_contract();
   test_shadow_ta_attachment_only_exclusion();
   test_cb18_image_batches_split_and_raw_soundness();
   test_beamng_shadow_cascade_overlap_and_hazards();
   test_overlap_v2_sync_tracking_contracts();
   test_cdm_image_copy_tracking_and_cb14_meta_split();
   test_hoist_vdm_ta_skip_late_vtx_att_disjoint_and_fs_write_buf();
   ralloc_free(ctx);
   printf("%u checks passed\n", checks);
   return 0;
}
