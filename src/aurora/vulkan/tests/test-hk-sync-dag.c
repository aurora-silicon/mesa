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
   ralloc_free(ctx);
   printf("%u checks passed\n", checks);
   return 0;
}
