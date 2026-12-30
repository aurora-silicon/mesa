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
#include "hk_device.h"
#include "hk_drm_prior_core.h"
#include "hk_image.h"
#include "hk_queue.h"
#include "hk_sync_dag.h"

#define CHECK(e)                                                               \
   do {                                                                        \
      ++checks;                                                                \
      if (!(e)) {                                                              \
         fprintf(stderr, "%s:%d: %s\n", __func__, __LINE__, #e);               \
         exit(EXIT_FAILURE);                                                   \
      }                                                                        \
   } while (0)

static unsigned checks;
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

/* Compute streams that write only optimal storage images against renders that
 * touch none of the same images (compute_render_images()). */
#define IMG(n) (0x1000000ull * (n))

static const VkPipelineStageFlags2 all = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
static const VkAccessFlags2 mem_read = VK_ACCESS_2_MEMORY_READ_BIT;
static const VkAccessFlags2 mem_write = VK_ACCESS_2_MEMORY_WRITE_BIT;

static void
full_barrier(struct hk_cmd_buffer *cmd)
{
   barrier(cmd, all, mem_write, all, mem_read | mem_write);
}

static uint64_t
img(unsigned n)
{
   const uint64_t bloom = hk_sync_image_bloom(IMG(n));
   CHECK(bloom && bloom != UINT64_MAX);
   return bloom;
}

/* A pass that renders to image att, samples reads and has draws whose
 * fragment shaders store to the images of stores. */
static struct hk_cs *
image_render(struct hk_cmd_buffer *cmd, unsigned att, uint64_t reads,
             uint64_t stores)
{
   struct hk_cs *cs =
      render(cmd, (const void *)(uintptr_t)(0x100 + att), IMG(att), true);
   CHECK(cs->sync.att_bloom == img(att));
   cs->sync.read_img_bloom = reads;
   if (stores) {
      /* As hk_sync_note_draw_memory_write() leaves it. */
      hk_sync_note_memory_write(cmd, cs);
      CHECK(cs->sync.gfx_img_write_bloom == UINT64_MAX);
      cs->sync.gfx_img_write_bloom = stores;
   }
   return cs;
}

static struct hk_cs *
image_compute(struct hk_cmd_buffer *cmd, uint64_t reads, uint64_t writes)
{
   struct hk_cs *cs = node(cmd, true);
   cs->stats.cmds = 1;
   cs->sync.reads_images = reads != 0;
   cs->sync.writes_images = true;
   cs->sync.cdm_pure_opt_img_cmds = 1;
   cs->sync.cdm_write_img_dims = HK_IMG_DIM_2D;
   cs->sync.cdm_write_img_bloom = writes;
   cs->sync.cdm_img_access_cmds = 1;
   cs->sync.cdm_img_access_bloom = reads | writes;
   return cs;
}

/* A render whose fragment shading runs as compute work instead. */
static struct hk_cs *
compute_pass(struct hk_cmd_buffer *cmd, unsigned att)
{
   hk_sync_begin_rendering(cmd, false);
   cmd->state.gfx.render.att_bloom = img(att);
   cmd->state.gfx.render.sync_atts_exact = true;
   hk_sync_pass_footprint_va(cmd, (const void *)(uintptr_t)(0x100 + att), 0, 0,
                             1, 256, 256, (VkRect2D){{0, 0}, {256, 256}}, false,
                             true, true, IMG(att), IMG(att) + 0x40000);
   hk_sync_pass_footprints_done(cmd);
   struct hk_cs *r = node(cmd, false);
   cmd->sync.kind_override = HK_SYNC_GFX;
   struct hk_cs *cs = node(cmd, true);
   cmd->sync.kind_override = 0;
   hk_sync_replace_render(cmd, r, &r->node);
   hk_sync_forget_stream(cmd, r);
   list_del(&r->node);
   hk_sync_end_rendering(cmd, false);
   return cs;
}

static uint64_t
abs_wait(uint64_t base, uint16_t barrier, uint64_t prior)
{
   return hk_drm_render_prefix(base, barrier, prior);
}

/* Submit and drop the waits that others imply, as the queue does. */
static void
submit_reduced(struct hk_queue *q, struct hk_cmd_buffer *cmd)
{
   uint64_t base[HK_SYNC_NUM_SQ];
   memcpy(base, q->sync.submitted, sizeof(base));
   submit(q, cmd);
   list_for_each_entry(struct hk_cs, cs, &cmd->control_streams, node)
      hk_sync_dag_reduce(&q->sync, base, cs, cs->sync.resolved.index,
                         &cs->sync.resolved);
   ++q->drm.timeline_value;
}

/* What a stream of the first submission waits for. */
static uint64_t
waits(const struct hk_cs *cs, unsigned sq)
{
   const struct hk_sync_resolved *r = &cs->sync.resolved;
   return abs_wait(0, r->barrier[sq], r->prior[sq]);
}

static uint64_t
waits_ta(const struct hk_cs *cs, unsigned sq)
{
   const struct hk_sync_resolved *r = &cs->sync.resolved;
   return r->ta_split ? abs_wait(0, r->barrier_ta[sq], r->prior_ta[sq])
                      : waits(cs, sq);
}

enum skip_case {
   SKIP_BASE,
   /* Hazards. */
   SKIP_RAW_STORE,     /* fragment store -> compute read */
   SKIP_WAW_STORE,     /* fragment store -> compute write */
   SKIP_RAW_ATT,       /* attachment -> compute read */
   SKIP_WAW_ATT,       /* attachment -> compute write */
   SKIP_WAR,           /* fragment sample -> compute write */
   SKIP_HAZARDS_END = SKIP_WAR,
   /* A render that is not fully known. */
   SKIP_R_UNKNOWN_WRITE,
   SKIP_R_EMPTY_WRITE,
   SKIP_R_UNKNOWN_READ,
   SKIP_R_UNKNOWN_ATT,
   SKIP_R_SHADER_WRITES,
   SKIP_R_XFER_MEM,
   SKIP_R_TRANSITION,
   SKIP_R_VTX_EXEC,
   SKIP_R_HEAP,
   SKIP_R_ALIAS_IMAGE,
   SKIP_R_FUSED_COPY,
   SKIP_R_TIMESTAMP,
   SKIP_R_QUERY,
   SKIP_R_OCCLUSION,
   SKIP_R_HOST_FLUSH,
   SKIP_R_G17P_TS,
   /* A compute stream that is not fully known. */
   SKIP_C_BUFFERS,
   SKIP_C_POISONED,
   SKIP_C_UNKNOWN_WRITE,
   SKIP_C_NO_WRITE,
   SKIP_C_UNKNOWN_ACCESS,
   SKIP_C_PARTIAL_ACCESS,
   SKIP_C_STAMP,
   SKIP_C_QUERY,
   SKIP_C_TRANSITION,
   /* A command buffer or device that is not. */
   SKIP_EVENTS,
   SKIP_STALE_ALIAS,
   SKIP_LATE_BUFFER,
   SKIP_LATE_NON_ALIAS_IMG,
   SKIP_COUNT,
};

/* One render, a barrier over everything, one compute stream. */
static void
test_render_image_pairs(void)
{
   for (enum skip_case c = SKIP_BASE; c < SKIP_COUNT; ++c) {
      struct hk_queue *q = queue_new();
      struct hk_cmd_buffer *cmd = cmd_new();
      cmd->sync.used_alias_att_bloom = true;
      cmd->sync.alias_att_bloom_gen =
         __atomic_load_n(&dev->image_va_alias_gen, __ATOMIC_ACQUIRE);

      struct hk_cs *r = image_render(cmd, 1, img(2), img(3));
      struct hk_sync_stream *rs = &r->sync;
      if (c == SKIP_R_UNKNOWN_WRITE)
         hk_sync_note_memory_write(cmd, r);
      else if (c == SKIP_R_EMPTY_WRITE)
         rs->gfx_img_write_bloom = 0;
      else if (c == SKIP_R_UNKNOWN_READ)
         rs->read_img_bloom = UINT64_MAX;
      else if (c == SKIP_R_UNKNOWN_ATT)
         rs->att_bloom = UINT64_MAX;
      else if (c == SKIP_R_SHADER_WRITES) {
         rs->kind &= ~HK_SYNC_GFX_MEM;
         rs->gfx_img_write_bloom = 0;
         r->m5_shader_writes_memory = true;
      } else if (c == SKIP_R_XFER_MEM)
         rs->kind |= HK_SYNC_XFER; /* A copy that stores to memory. */
      else if (c == SKIP_R_TRANSITION)
         rs->brl_transition = true;
      else if (c == SKIP_R_VTX_EXEC)
         rs->vtx_exec = true;
      else if (c == SKIP_R_HEAP)
         rs->heap_slot = 1;
      else if (c == SKIP_R_ALIAS_IMAGE)
         rs->alias_image_render = true;
      else if (c == SKIP_R_FUSED_COPY)
         r->fused_copy = rzalloc(ctx, struct hk_fused_copy);
      else if (c == SKIP_R_TIMESTAMP)
         r->timestamp.end.handle = 1;
      else if (c == SKIP_R_QUERY)
         r->query_access = true;
      else if (c == SKIP_R_OCCLUSION)
         r->oq_pending_count = 1;
      else if (c == SKIP_R_HOST_FLUSH)
         r->has_host_flush = true;
      else if (c == SKIP_R_G17P_TS)
         r->g17p_timestamp_query = true;

      full_barrier(cmd);

      const uint64_t reads = c == SKIP_RAW_STORE ? img(3)
                             : c == SKIP_RAW_ATT ? img(1)
                                                 : img(4);
      const uint64_t writes = c == SKIP_WAW_STORE ? img(3)
                              : c == SKIP_WAW_ATT ? img(1)
                              : c == SKIP_WAR     ? img(2)
                                                  : img(5);
      struct hk_cs *k = image_compute(cmd, reads, writes);
      struct hk_sync_stream *ks = &k->sync;
      if (c == SKIP_C_BUFFERS)
         k->stats.cmds = ks->cdm_img_access_cmds = 2;
      else if (c == SKIP_C_POISONED)
         ks->cdm_pure_opt_img_poisoned = true;
      else if (c == SKIP_C_UNKNOWN_WRITE)
         ks->cdm_write_img_bloom = UINT64_MAX;
      else if (c == SKIP_C_NO_WRITE)
         ks->cdm_write_img_bloom = 0;
      else if (c == SKIP_C_UNKNOWN_ACCESS)
         ks->cdm_img_access_bloom = UINT64_MAX;
      else if (c == SKIP_C_PARTIAL_ACCESS)
         ks->cdm_img_access_cmds = 0;
      else if (c == SKIP_C_STAMP)
         ks->kind |= HK_SYNC_STAMP;
      else if (c == SKIP_C_QUERY)
         k->query_access = true;
      else if (c == SKIP_C_TRANSITION)
         ks->brl_transition = true;
      else if (c == SKIP_EVENTS)
         cmd->state.uses_events = true;
      else if (c == SKIP_STALE_ALIAS)
         __atomic_add_fetch(&dev->image_va_alias_gen, 1, __ATOMIC_ACQ_REL);
      else if (c == SKIP_LATE_BUFFER)
         dev->had_late_buffer_image_alias = 1;
      else if (c == SKIP_LATE_NON_ALIAS_IMG)
         dev->had_late_non_alias_image_alias = 1;

      submit(q, cmd);
      dev->had_late_buffer_image_alias = 0;
      dev->had_late_non_alias_image_alias = 0;
      if (waits(k, vdm) != (c == SKIP_BASE ? 0 : 1)) {
         fprintf(stderr, "case %u: compute waits for v%" PRIu64 "\n", c,
                 waits(k, vdm));
         CHECK(!"render wait");
      }
      CHECK(waits_ta(k, vdm) == waits(k, vdm));
      CHECK(waits(k, cdm) == 0);
   }

   /* Sampling the same image in both is no hazard. */
   struct hk_cmd_buffer *cmd = cmd_new();
   image_render(cmd, 1, img(2) | img(4), img(3));
   full_barrier(cmd);
   struct hk_cs *k = image_compute(cmd, img(2) | img(4), img(5));
   submit(queue_new(), cmd);
   CHECK(waits(k, vdm) == 0);

   /* A render without storage writes qualifies too. */
   cmd = cmd_new();
   image_render(cmd, 1, img(2), 0);
   full_barrier(cmd);
   k = image_compute(cmd, img(4), img(5));
   submit(queue_new(), cmd);
   CHECK(waits(k, vdm) == 0);

   /* Not without exact priors, where waits mean less. */
   struct hk_queue *q = queue_new();
   q->sync.exact_prior = false;
   cmd = cmd_new();
   image_render(cmd, 1, img(2), 0);
   full_barrier(cmd);
   k = image_compute(cmd, img(4), img(5));
   submit(q, cmd);
   CHECK(k->sync.resolved.barrier[vdm] == 1);

   /* Same bloom bit in 2D vs non-2D buckets skips iff !had_cross_type_image_alias. */
   for (unsigned cross = 0; cross < 2; ++cross) {
      dev->had_cross_type_image_alias = cross;
      cmd = cmd_new();
      struct hk_cs *r = image_render(cmd, 1, 0, 0);
      r->sync.att_dim = (struct hk_sync_img_dim_bloom){
         .bloom = {img(1), 0},
      };
      r->sync.att_dim_valid = true;
      full_barrier(cmd);
      k = image_compute(cmd, 0, img(1));
      k->sync.cdm_img_dim_cmds = 1;
      k->sync.cdm_write_img_dim[HK_SYNC_IMG_BUCKET_OTHER] = img(1);
      k->sync.cdm_access_img_dim[HK_SYNC_IMG_BUCKET_OTHER] = img(1);
      submit(queue_new(), cmd);
      CHECK(waits(k, vdm) == (cross ? 1 : 0));
      dev->had_cross_type_image_alias = 0;
   }

   /* Tracked-alias-only render (legacy att_bloom == UINT64_MAX) skips for pure
    * non-aliased compute while leaving legacy blooms unchanged. */
   cmd = cmd_new();
   struct hk_cs *r = image_render(cmd, 1, 0, 0);
   r->sync.att_bloom = UINT64_MAX;
   r->sync.att_dim = (struct hk_sync_img_dim_bloom){
      .tracked_alias = true,
   };
   r->sync.att_dim_valid = true;
   full_barrier(cmd);
   k = image_compute(cmd, img(4), img(5));
   submit(queue_new(), cmd);
   CHECK(waits(k, vdm) == 0);
}

/* Blender's temple: compute (C 3), four renders of which the first stores to
 * storage images, compute that shares no image with them (C 8), and a render
 * that reads what all of them wrote. */
static void
test_render_image_temple(void)
{
   enum { gbuf = 6, tiles, copy, shadow, light, hiz, hiz_src, final };
   for (unsigned split = 0; split < 2; ++split) {
      struct hk_queue *q = queue_new();
      struct hk_cmd_buffer *cmd = cmd_new();
      node(cmd, true);
      full_barrier(cmd);
      image_render(cmd, hiz_src, 0, 0);
      full_barrier(cmd);
      image_render(cmd, hiz_src, 0, 0);
      full_barrier(cmd);
      struct hk_cs *c3 = node(cmd, true);
      full_barrier(cmd);
      struct hk_cs *r[4];
      r[0] = image_render(cmd, gbuf, 0, img(tiles));
      full_barrier(cmd);
      r[1] = image_render(cmd, copy, img(gbuf), 0);
      full_barrier(cmd);
      r[2] = image_render(cmd, shadow, 0, 0);
      full_barrier(cmd);
      r[3] = image_render(cmd, light, img(copy) | img(shadow), 0);
      full_barrier(cmd);
      struct hk_cs *c8 = image_compute(cmd, img(hiz_src), img(hiz));
      uint64_t base_v = 0, base_c = 0;
      if (split) {
         submit_reduced(q, cmd);
         base_v = 6;
         base_c = 3;
         cmd = cmd_new();
      }
      full_barrier(cmd);
      struct hk_cs *r9 =
         image_render(cmd, final, img(hiz) | img(light) | img(tiles), 0);
      full_barrier(cmd);
      struct hk_cs *c10 = image_compute(cmd, img(light), img(hiz));
      submit_reduced(q, cmd);

      CHECK(waits(c3, vdm) == 2 && waits(c3, cdm) == 1);
      for (unsigned i = 0; i < 4; ++i) {
         CHECK(waits(r[i], vdm) == 2 + i);
         CHECK(waits(r[i], cdm) == 2);
      }
      /* The renders waited for the same C 3 that C 8 does, and C 3 for the one
       * that wrote what C 8 reads. */
      CHECK(waits(c8, vdm) == 0 && waits_ta(c8, vdm) == 0);
      CHECK(waits(c8, cdm) == 2);
      const struct hk_sync_resolved *res = &r9->sync.resolved;
      CHECK(abs_wait(base_v, res->barrier[vdm], res->prior[vdm]) == 6);
      CHECK(abs_wait(base_c, res->barrier[cdm], res->prior[cdm]) == 3);
      /* Follows C 8 and reads what R 7 rendered: neither R 9 nor R 7 may be
       * lost with the wait that C 8 no longer has. */
      res = &c10->sync.resolved;
      CHECK(abs_wait(base_v, res->barrier[vdm], res->prior[vdm]) >= 6);
      CHECK(abs_wait(base_c, res->barrier[cdm], res->prior[cdm]) == 3);
   }
}

/* Blender's classroom: the last of the renders before C 9 are unrelated, the
 * first stored to an image that C 9 reads. */
static void
test_render_image_classroom(void)
{
   for (unsigned conflict = 0; conflict < 5; ++conflict) {
      struct hk_cmd_buffer *cmd = cmd_new();
      node(cmd, true);
      for (unsigned i = 1; i <= 4; ++i) {
         full_barrier(cmd);
         image_render(cmd, 6 + i, img(2),
                      i == conflict ? img(1) | img(5) : img(5));
      }
      full_barrier(cmd);
      struct hk_cs *c9 = image_compute(cmd, img(1), img(3));
      submit(queue_new(), cmd);
      CHECK(waits(c9, vdm) == conflict);
      CHECK(waits(c9, cdm) == 1);
   }
}

/* What a skipped render waited for, and who waited for it through the stream
 * that skips it. */
static void
test_render_image_chains(void)
{
   /* Compute -> render -> compute, with a barrier between the compute streams
    * that only the render carries. The first compute writes a buffer the last
    * could use, so the render may go only if the last waits for the first. */
   for (unsigned direct = 0; direct < 2; ++direct) {
      struct hk_cmd_buffer *cmd = cmd_new();
      node(cmd, true);
      barrier(cmd, comp, write_access, direct ? fs | comp : fs,
              read_access | write_access);
      image_render(cmd, 1, 0, img(3));
      barrier(cmd, fs, write_access, comp, read_access | write_access);
      struct hk_cs *k = image_compute(cmd, img(4), img(5));
      submit(queue_new(), cmd);
      CHECK(waits(k, vdm) == 0 ? waits(k, cdm) == 1 : waits(k, vdm) == 1);
      if (direct)
         CHECK(waits(k, vdm) == 0);
   }

   /* The render waits for compute work that no barrier before the last stream
    * names: only the render carries that wait. */
   for (unsigned carried = 0; carried < 2; ++carried) {
      struct hk_cmd_buffer *cmd = cmd_new();
      struct hk_cs *c1 = node(cmd, true);
      struct hk_cs *r = image_render(cmd, 1, 0, img(3));
      if (carried)
         r->sync.dep[cdm].cut = c1;
      barrier(cmd, fs, write_access, comp, read_access | write_access);
      struct hk_cs *k = image_compute(cmd, img(4), img(5));
      submit(queue_new(), cmd);
      CHECK(waits(r, cdm) == carried);
      CHECK(waits(k, vdm) == carried && waits(k, cdm) == 0);
   }

   /* As above, but the render waits because both draw to the same tiles, which
    * is only found once the waits that barriers ask for are resolved. */
   for (unsigned same = 0; same < 2; ++same) {
      struct hk_queue *q = queue_new();
      struct hk_cmd_buffer *cmd = cmd_new();
      compute_pass(cmd, 1);
      submit(q, cmd);
      ++q->drm.timeline_value;
      cmd = cmd_new();
      struct hk_cs *r = image_render(cmd, same ? 1 : 2, 0, 0);
      submit(q, cmd);
      ++q->drm.timeline_value;
      CHECK(r->sync.resolved.prior[cdm] == same);
      cmd = cmd_new();
      struct hk_cs *k = image_compute(cmd, img(4), img(5));
      k->sync.dep[vdm].prior = HK_SYNC_GFX;
      submit(q, cmd);
      CHECK(k->sync.resolved.prior[vdm] == same);
      CHECK(k->sync.resolved.prior[cdm] == 0);
   }

   /* render -> compute (skips it) -> stream, in one or more submissions. */
   for (unsigned mode = 0; mode < 12; ++mode) {
      const bool split = mode & 1;
      const unsigned last = mode / 2;
      struct hk_queue *q = queue_new();
      struct hk_cmd_buffer *cmd = cmd_new();
      image_render(cmd, 1, 0, img(3));
      full_barrier(cmd);
      struct hk_cs *k = image_compute(cmd, img(4), img(5));
      uint64_t base_v = 0, base_c = 0;
      if (split) {
         submit(q, cmd);
         ++q->drm.timeline_value;
         base_v = base_c = 1;
         cmd = cmd_new();
      }
      /* Names compute alone. The barrier before k makes it carry the render
       * too. */
      struct hk_cs *s;
      if (last < 3) {
         barrier(cmd, comp, write_access, comp, read_access | write_access);
         s = last == 0   ? image_compute(cmd, img(1), img(6))
             : last == 1 ? image_compute(cmd, img(5), img(6))
                         : node(cmd, true);
      } else {
         barrier(cmd, comp, write_access, last == 3 ? fs : vs | fs,
                 read_access | write_access);
         s = image_render(cmd, 7, 0, 0);
         if (last == 5) {
            s->sync.vtx_images = true;
            s->sync.vtx_img_dims = HK_IMG_DIM_2D;
            s->sync.vtx_img_bloom = img(1);
         }
      }
      submit(q, cmd);
      CHECK(waits(k, vdm) == 0);
      const struct hk_sync_resolved *r = &s->sync.resolved;
      const uint64_t v = abs_wait(base_v, r->barrier[vdm], r->prior[vdm]);
      const uint64_t c = abs_wait(base_c, r->barrier[cdm], r->prior[cdm]);
      CHECK(c == 1);
      /* Only a stream that proves the same for itself need not name it. */
      CHECK(v == (last == 1 ? 0 : 1));
      if (last >= 4) {
         const uint64_t ta_v =
            r->ta_split ? abs_wait(base_v, r->barrier_ta[vdm], r->prior_ta[vdm])
                        : v;
         CHECK(ta_v == 1);
      }
   }

   /* The generation moves between the submissions of the render and of the
    * compute stream: the render's blooms prove nothing any more. */
   for (unsigned stale = 0; stale < 2; ++stale) {
      struct hk_queue *q = queue_new();
      struct hk_cmd_buffer *cmd = cmd_new();
      image_render(cmd, 1, 0, img(3));
      submit(q, cmd);
      ++q->drm.timeline_value;
      if (stale)
         __atomic_add_fetch(&dev->image_va_alias_gen, 1, __ATOMIC_ACQ_REL);
      cmd = cmd_new();
      cmd->sync.used_alias_att_bloom = true;
      cmd->sync.alias_att_bloom_gen =
         __atomic_load_n(&dev->image_va_alias_gen, __ATOMIC_ACQUIRE);
      full_barrier(cmd);
      struct hk_cs *k = image_compute(cmd, img(4), img(5));
      submit(q, cmd);
      CHECK(k->sync.resolved.prior[vdm] == stale);
   }

   /* A render whose record left the ring is not known to be unrelated. */
   {
      struct hk_queue *q = queue_new();
      struct hk_cmd_buffer *cmd = cmd_new();
      const unsigned renders = HK_SYNC_RECENT_VDM_ATT + 3;
      for (unsigned i = 0; i < renders; ++i)
         image_render(cmd, 1, 0, i ? 0 : img(5));
      full_barrier(cmd);
      struct hk_cs *k = image_compute(cmd, img(4), img(5));
      submit(q, cmd);
      CHECK(waits(k, vdm) == renders - HK_SYNC_RECENT_VDM_ATT);
   }
}

/* Two streams recorded as one write what both did. */
static void
test_render_image_merge(void)
{
   for (unsigned mode = 0; mode < 6; ++mode) {
      struct hk_cmd_buffer *cmd = cmd_new();
      struct hk_cs *a = image_render(cmd, 1, 0, mode == 1 ? 0 : img(3));
      struct hk_cs *b = image_render(cmd, 1, 0, mode == 2 ? 0 : img(4));
      if (mode == 3)
         a->sync.gfx_img_write_bloom = 0;
      else if (mode == 4)
         b->sync.gfx_img_write_bloom = 0;
      else if (mode == 5)
         hk_sync_note_memory_write(cmd, b);
      hk_sync_merge(cmd, a, b);
      const uint64_t writes = hk_sync_gfx_img_writes(&a->sync);
      CHECK(a->sync.kind & HK_SYNC_GFX_MEM);
      CHECK(writes == (mode == 0   ? img(3) | img(4)
                       : mode == 1 ? img(4)
                       : mode == 2 ? img(3)
                                   : UINT64_MAX));
   }
}

/* Random command streams, resolved with and without the skip. Whatever is
 * ordered without it has to be ordered with it, except for a compute stream
 * after a render that shares no image with it, and for the vertex half of a
 * render that reads nothing the earlier one wrote. */
#define FUZZ_MAX 26

struct fuzz_node {
   struct hk_cs *cs;
   uint64_t base[HK_SYNC_NUM_SQ];
   uint32_t ord;
   bool compute, pure, known, mem;
   uint64_t att, reads, writes, vtx;
   struct hk_sync_resolved res;
};

struct fuzz_graph {
   struct fuzz_node n[FUZZ_MAX];
   unsigned count;
   /* What has finished before the vertex half (renders only) and before the
    * rest of each command starts. Bit 2i is the vertex half of command i, bit
    * 2i + 1 the rest. */
   uint64_t ta[FUZZ_MAX], full[FUZZ_MAX];
};

static uint64_t fuzz_state;

static unsigned
rnd(unsigned n)
{
   fuzz_state ^= fuzz_state << 13;
   fuzz_state ^= fuzz_state >> 7;
   fuzz_state ^= fuzz_state << 17;
   return (fuzz_state >> 20) % n;
}

static uint64_t
rnd_images(unsigned max)
{
   uint64_t bloom = 0;
   for (unsigned i = rnd(max + 1); i; --i)
      bloom |= img(1 + rnd(8));
   return bloom;
}

static void
fuzz_barrier(struct hk_cmd_buffer *cmd)
{
   static const struct {
      VkPipelineStageFlags2 src, dst;
   } stages[] = {
      {VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
       VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT},
      {VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
       VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT},
      {VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT,
       VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT},
      {VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
       VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT},
      {VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
       VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT},
      {VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
       VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT},
      {VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
       VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT},
      {VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
       VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT},
   };
   const unsigned s = rnd(12);
   if (s < ARRAY_SIZE(stages))
      barrier(cmd, stages[s].src, mem_write, stages[s].dst,
              mem_read | mem_write);
   else if (s < 10)
      full_barrier(cmd);
}

static void
fuzz_run(uint64_t seed, bool skip, struct fuzz_graph *g)
{
   memset(g, 0, sizeof(*g));
   fuzz_state = seed * 0x9e3779b97f4a7c15ull + 1;
   dev->had_late_buffer_image_alias = !skip;
   struct hk_queue *q = queue_new();
   uint64_t base[HK_SYNC_NUM_SQ] = {0};
   const unsigned submits = 1 + rnd(3);
   for (unsigned s = 0; s < submits; ++s) {
      struct hk_cmd_buffer *cmd = cmd_new();
      const unsigned first = g->count, streams = 3 + rnd(6);
      uint32_t count[HK_SYNC_NUM_SQ] = {0};
      for (unsigned i = 0; i < streams && g->count < FUZZ_MAX; ++i) {
         fuzz_barrier(cmd);
         struct fuzz_node *n = &g->n[g->count++];
         memcpy(n->base, base, sizeof(base));
         n->compute = rnd(5) < 2;
         n->reads = rnd_images(2);
         if (!n->compute && rnd(8) == 0) {
            n->compute = true;
            n->cs = compute_pass(cmd, 1 + rnd(8));
         } else if (n->compute) {
            n->pure = rnd(5) != 0;
            n->writes = img(1 + rnd(8)) | rnd_images(1);
            n->cs = n->pure ? image_compute(cmd, n->reads, n->writes)
                            : node(cmd, true);
         } else {
            const unsigned att = 1 + rnd(8);
            n->att = img(att);
            n->writes = rnd(3) ? 0 : img(1 + rnd(8)) | rnd_images(1);
            n->mem = n->writes != 0;
            n->known = true;
            n->cs = image_render(cmd, att, n->reads, n->writes);
            if (rnd(8) == 0) {
               hk_sync_note_memory_write(cmd, n->cs);
               n->known = false;
               n->mem = true;
            }
            if (rnd(3) == 0) {
               n->vtx = img(1 + rnd(8));
               n->cs->sync.read_img_bloom |= n->vtx;
               n->reads |= n->vtx;
               n->cs->sync.vtx_images = true;
               n->cs->sync.vtx_img_dims = HK_IMG_DIM_2D;
               n->cs->sync.vtx_img_bloom = n->vtx;
            }
         }
         n->ord = ++count[n->compute ? cdm : vdm];
      }
      submit_reduced(q, cmd);
      for (unsigned i = first; i < g->count; ++i) {
         g->n[i].res = g->n[i].cs->sync.resolved;
         CHECK(g->n[i].res.index == g->n[i].ord);
      }
      for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq)
         base[sq] += count[sq];
   }
   dev->had_late_buffer_image_alias = 0;

   for (unsigned i = 0; i < g->count; ++i) {
      const struct fuzz_node *n = &g->n[i];
      const struct hk_sync_resolved *r = &n->res;
      for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
         const uint64_t full =
            abs_wait(n->base[sq], r->barrier[sq], r->prior[sq]);
         const uint64_t ta =
            r->ta_split
               ? abs_wait(n->base[sq], r->barrier_ta[sq], r->prior_ta[sq])
               : full;
         for (unsigned j = 0; j < i; ++j) {
            const struct fuzz_node *p = &g->n[j];
            const uint64_t ord = p->base[p->compute ? cdm : vdm] + p->ord;
            if ((p->compute ? cdm : vdm) != sq)
               continue;
            const uint64_t vertex = g->ta[j] | BITFIELD64_BIT(2 * j);
            const uint64_t whole =
               vertex | g->full[j] | BITFIELD64_BIT(2 * j + 1);
            if (ord <= full)
               g->full[i] |= whole;
            if (ord <= ta) {
               /* The vertex half of a render waits for whole commands, a
                * compute stream for vertex halves. */
               if (!n->compute)
                  g->ta[i] |= whole;
               else if (sq == vdm)
                  g->full[i] |= vertex;
            }
         }
      }
      g->full[i] |= g->ta[i];
   }
}

static void
fuzz_dump(uint64_t seed, const char *name, const struct fuzz_graph *g)
{
   fprintf(stderr, "seed %" PRIu64 " %s\n", seed, name);
   for (unsigned i = 0; i < g->count; ++i) {
      const struct fuzz_node *n = &g->n[i];
      const struct hk_sync_resolved *r = &n->res;
      fprintf(stderr,
              "%2u: %c%" PRIu64 " %s full v%" PRIu64 ",c%" PRIu64
              " ta v%" PRIu64 ",c%" PRIu64 "%s att %" PRIx64 " r %" PRIx64 " w %" PRIx64
              " vtx %" PRIx64 "\n",
              i, n->compute ? 'c' : 'v',
              n->base[n->compute ? cdm : vdm] + n->ord,
              n->compute ? (n->pure ? "pure" : "any")
                         : (n->known ? "known" : "unknown"),
              abs_wait(n->base[vdm], r->barrier[vdm], r->prior[vdm]),
              abs_wait(n->base[cdm], r->barrier[cdm], r->prior[cdm]),
              abs_wait(n->base[vdm], r->barrier_ta[vdm], r->prior_ta[vdm]),
              abs_wait(n->base[cdm], r->barrier_ta[cdm], r->prior_ta[cdm]),
              r->ta_split ? " split" : "", n->att, n->reads, n->writes, n->vtx);
   }
}

static void
test_render_image_fuzz(void)
{
   static struct fuzz_graph with, without;
   unsigned skipped = 0, vertex = 0, extra = 0, pairs = 0;
   for (uint64_t seed = 1; seed <= 20000; ++seed) {
      void *old = ctx;
      ctx = ralloc_context(old);
      fuzz_run(seed, false, &without);
      fuzz_run(seed, true, &with);
      ralloc_free(ctx);
      ctx = old;
      CHECK(with.count == without.count);
      for (unsigned i = 0; i < with.count; ++i) {
         const struct fuzz_node *n = &with.n[i];
         extra += util_bitcount64(with.full[i] & ~without.full[i]);
         pairs += util_bitcount64(without.full[i]);
         u_foreach_bit64(b, without.full[i] & ~with.full[i]) {
            const struct fuzz_node *p = &with.n[b / 2];
            if (!n->compute || !n->pure || p->compute || !p->known ||
                ((p->att | p->writes) & (n->reads | n->writes)) ||
                (p->reads & n->writes)) {
               fprintf(stderr, "seed %" PRIu64 ": command %u lost %u.%u\n",
                       seed, i, (unsigned)b / 2, (unsigned)b % 2);
               fuzz_dump(seed, "without", &without);
               fuzz_dump(seed, "with", &with);
               CHECK(!"ordering kept");
            }
            ++skipped;
         }
         u_foreach_bit64(b, without.ta[i] & ~with.ta[i]) {
            const struct fuzz_node *p = &with.n[b / 2];
            /* ta_compute_images(), ta_excludes_render(). */
            if (p->compute ? !p->pure || (p->writes & n->vtx)
                           : p->mem || (p->att & n->vtx)) {
               fprintf(stderr, "seed %" PRIu64 ": vertex %u lost %u.%u\n",
                       seed, i, (unsigned)b / 2, (unsigned)b % 2);
               fuzz_dump(seed, "without", &without);
               fuzz_dump(seed, "with", &with);
               CHECK(!"vertex ordering kept");
            }
            ++vertex;
         }
      }
   }
   printf("render images: %u of %u ordered pairs dropped, %u vertex, "
          "%u added\n", skipped, pairs, vertex, extra);
   /* The comparison means something only if there was something to drop. */
   CHECK(skipped > 10000);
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
   test_render_image_pairs();
   test_render_image_temple();
   test_render_image_classroom();
   test_render_image_chains();
   test_render_image_merge();
   test_render_image_fuzz();
   ralloc_free(ctx);
   printf("%u checks passed\n", checks);
   return 0;
}
