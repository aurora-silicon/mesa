/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */

/* Deferred occlusion availability (brl_query_oq.h): the decisions made at the
 * end of a command buffer, kept apart from the rest of the query code so they
 * can be tested without a device. */

#include "brl_query_oq.h"

#include "brl_cmd_buffer.h"
#include "brl_device.h"
#include "brl_sync.h"
#include "aurora/libagx/query.h"
#include "util/list.h"
#include "util/u_dynarray.h"

/* Whether a compute command can only see a render's occlusion stamps once the
 * render has retired, so availability may ride on the render even when a
 * later compute waits on it: COMPUTE_NO_QUERY_ACCESS (the kernel holds
 * query-accessing computes until overlapping stamps are published), or
 * RETIRED_RENDER_STAMPS (the kernel publishes the stamps before any later
 * compute command of the queue starts). */
static inline bool
brl_oq_compute_no_query_access(const struct brl_cmd_buffer *cmd)
{
   return (brl_cmd_buffer_device(cmd)->dev.params.features &
           (DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS |
            DRM_ASAHI_FEATURE_RETIRED_RENDER_STAMPS)) != 0;
}

void
brl_resolve_pending_oq_available(struct brl_cmd_buffer *cmd)
{
   struct brl_cs *render = cmd->state.oq_pending_render;
   if (!render)
      return;

   /* Any later stream or sync record flushed oq_pending_render into post_gfx,
    * so nothing depends on this render. Without COMPUTE_NO_QUERY_ACCESS, a
    * tail requirement naming this render would stall a following compute
    * command on the host waiting for render retirement; verify none names it.
    * With COMPUTE_NO_QUERY_ACCESS, only query-accessing computes wait on the
    * host for overlapping render stamps (brl_query_stamps_conflict()). */
   if (!brl_oq_compute_no_query_access(cmd)) {
      for (unsigned k = 0; k < BRL_SYNC_NUM_KINDS; ++k) {
         const struct brl_cs *cut = cmd->sync.req[k][BRL_SYNC_VDM].cut;
         if (cut && cut->sync.seq >= render->sync.seq) {
            brl_flush_oq_pending(cmd);
            return;
         }
      }
   }

   const unsigned order[] = {1, 2, 0};
   unsigned free_slots[ARRAY_SIZE(order)], nfree = 0;
   for (unsigned i = 0; i < ARRAY_SIZE(order); ++i) {
      const unsigned slot = order[i];
      if ((slot == 0 && render->timestamp.start.handle) ||
          (slot == 1 && render->timestamp.vtx_end.handle) ||
          render->oq_stamp[slot].handle)
         continue;
      free_slots[nfree++] = slot;
   }

   if (nfree < render->oq_pending_count) {
      brl_flush_oq_pending(cmd);
      return;
   }

   for (unsigned i = 0; i < render->oq_pending_count; ++i) {
      render->oq_stamp[free_slots[i]] = (struct agx_timestamp_req){
         .handle = render->oq_pending[i].handle,
         .offset_B = render->oq_pending[i].offset_B,
      };
   }
   render->oq_pending_count = 0;
   cmd->state.oq_pending_render = NULL;
}

bool
brl_defer_oq_available(struct brl_cmd_buffer *cmd, struct brl_cs *cs)
{
   const unsigned writes =
      util_dynarray_num_elements(&cs->imm_writes, struct libagx_imm_write);
   const unsigned stamps =
      util_dynarray_num_elements(&cs->oq_stamps, struct brl_oq_stamp);

   if (!stamps || stamps != writes || cs->stats.cmds ||
       cs->stats.flushes || cs->timestamp.start.handle ||
       cs->timestamp.end.handle || cs->query_reset_pending)
      return false;

   const struct brl_oq_stamp *s = cs->oq_stamps.data;
   for (unsigned i = 1; i < stamps; ++i) {
      if (s[i].render_seq != s[0].render_seq)
         return false;
   }

   cs->oq_avail_deferred = true;
   return true;
}

static bool
brl_dep_reaches(const struct brl_sync_dep *dep, const struct brl_cs *cs)
{
   return dep->cut && dep->cut->sync.seq >= cs->sync.seq;
}

static bool
brl_cs_touches_query_or_event(const struct brl_cs *cs)
{
   return cs->query_access || cs->query_access_untracked ||
          cs->query_access_ranges.size > 0 ||
          cs->imm_write_query_untracked ||
          cs->imm_write_query_ranges.size > 0;
}

enum brl_oq_resolution {
   /* Emit the store in place. */
   BRL_OQ_KEEP,
   /* The render carries the availability; drop the stream. */
   BRL_OQ_STAMPED,
   /* Nothing depends on the stream or (from compute) on its render, but the
    * render has too few free slots: the store may move to a later deferred
    * stream that waits on a later render. */
   BRL_OQ_MOVABLE,
};

/* Whether the render can carry the availability of the deferred stream post:
 * nothing later in the command buffer waits on post, no compute waits on the
 * render (or anything after it on the render subqueue), the command buffer's
 * tail requirement does not name it, and enough timestamp slots are free.
 */
static enum brl_oq_resolution
brl_stamp_oq_available(struct brl_cmd_buffer *cmd, struct brl_cs *post)
{
   const struct brl_oq_stamp *stamps = post->oq_stamps.data;
   const unsigned count =
      util_dynarray_num_elements(&post->oq_stamps, struct brl_oq_stamp);

   /* While deferred, the stream may have become the tail an API timestamp
    * rides on (brl_sync_write_timestamp()). It then stays, with its store. */
   if (post->timestamp.start.handle || post->timestamp.end.handle ||
       post->stats.cmds || post->stats.flushes)
      return BRL_OQ_KEEP;

   struct brl_cs *render = NULL;
   list_for_each_entry(struct brl_cs, it, &cmd->control_streams, node) {
      if (it == post)
         break;
      if (it->type == BRL_CS_VDM && it->sync.seq == stamps[0].render_seq)
         render = it;
   }
   if (!render || post->sync.dep[BRL_SYNC_VDM].cut != render)
      return BRL_OQ_KEEP;

   const bool no_query_access = brl_oq_compute_no_query_access(cmd);
   bool relaxed = false;

   list_for_each_entry(struct brl_cs, it, &cmd->control_streams, node) {
      if (it == post || it == render)
         continue;
      if (no_query_access) {
         const bool waits_post =
            brl_dep_reaches(&it->sync.dep[BRL_SYNC_CDM], post) ||
            brl_dep_reaches(&it->sync.dep_ta[BRL_SYNC_CDM], post);
         const bool waits_render =
            brl_dep_reaches(&it->sync.dep[BRL_SYNC_VDM], render) ||
            brl_dep_reaches(&it->sync.dep_ta[BRL_SYNC_VDM], render);

         /* Keep the GPU store before any in-CB query-accessing or event
          * compute stream that waits on this render or availability stream. */
         if (it->type == BRL_CS_CDM && brl_cs_touches_query_or_event(it)) {
            if (waits_post || waits_render)
               return BRL_OQ_KEEP;
         } else {
            /* Renders and non-query compute streams receive NO_QUERY_ACCESS
             * and do not wait on the host for render retirement stamps. Only
             * require that dropping post cannot lose a transitive ordering
             * edge from render. */
            if (brl_dep_reaches(&it->sync.dep[BRL_SYNC_CDM], post) &&
                !brl_dep_reaches(&it->sync.dep[BRL_SYNC_VDM], render))
               return BRL_OQ_KEEP;
            if (brl_dep_reaches(&it->sync.dep_ta[BRL_SYNC_CDM], post) &&
                !brl_dep_reaches(&it->sync.dep_ta[BRL_SYNC_VDM], render))
               return BRL_OQ_KEEP;
            if (waits_post || (it->type == BRL_CS_CDM && waits_render))
               relaxed = true;
         }
      } else {
         if (brl_dep_reaches(&it->sync.dep[BRL_SYNC_CDM], post) ||
             brl_dep_reaches(&it->sync.dep_ta[BRL_SYNC_CDM], post))
            return BRL_OQ_KEEP;
         if (it->type == BRL_CS_CDM &&
             (brl_dep_reaches(&it->sync.dep[BRL_SYNC_VDM], render) ||
              brl_dep_reaches(&it->sync.dep_ta[BRL_SYNC_VDM], render)))
            return BRL_OQ_KEEP;
      }
   }

   for (unsigned k = 0; k < BRL_SYNC_NUM_KINDS; ++k) {
      if (no_query_access) {
         if (brl_dep_reaches(&cmd->sync.req[k][BRL_SYNC_CDM], post) &&
             !brl_dep_reaches(&cmd->sync.req[k][BRL_SYNC_VDM], render))
            return BRL_OQ_KEEP;
         if (brl_dep_reaches(&cmd->sync.req[k][BRL_SYNC_VDM], render) ||
             brl_dep_reaches(&cmd->sync.req[k][BRL_SYNC_CDM], post))
            relaxed = true;
      } else {
         if (brl_dep_reaches(&cmd->sync.req[k][BRL_SYNC_VDM], render) ||
             brl_dep_reaches(&cmd->sync.req[k][BRL_SYNC_CDM], post))
            return BRL_OQ_KEEP;
      }
   }

   /* The host-written slots only: vertex end and fragment start, which no
    * API timestamp uses, then vertex start. The fragment end is never used:
    * the kernel lets the firmware write it at the end of the pass, before the
    * end-of-render maintenance has made the counts visible
    * (brl_query_oq.h). A slot an API timestamp rides on stays with it. */
   const unsigned order[] = {1, 2, 0};
   unsigned free_slots[ARRAY_SIZE(order)], nfree = 0;
   for (unsigned i = 0; i < ARRAY_SIZE(order); ++i) {
      const unsigned slot = order[i];
      if ((slot == 0 && render->timestamp.start.handle) ||
          (slot == 1 && render->timestamp.vtx_end.handle) ||
          render->oq_stamp[slot].handle)
         continue;
      free_slots[nfree++] = slot;
   }
   if (nfree < count)
      return relaxed ? BRL_OQ_KEEP : BRL_OQ_MOVABLE;

   for (unsigned i = 0; i < count; ++i) {
      render->oq_stamp[free_slots[i]] = (struct agx_timestamp_req){
         .handle = stamps[i].handle,
         .offset_B = stamps[i].offset_B,
      };
   }
   return BRL_OQ_STAMPED;
}

static void
brl_drop_oq_stream(struct brl_cmd_buffer *cmd, struct brl_cs *cs)
{
   brl_sync_forget_stream(cmd, cs);
   list_del(&cs->node);
   brl_cs_destroy(cs);
}

/* Move src's queued availability stores, and the query words they write,
 * to dst. */
static void
brl_move_oq_writes(struct brl_cs *dst, struct brl_cs *src)
{
   util_dynarray_append_dynarray(&dst->imm_writes, &src->imm_writes);
   if (src->imm_writes_need_flush)
      dst->imm_writes_need_flush = true;
   if (src->imm_writes_ordered)
      dst->imm_writes_ordered = true;
   if (src->imm_write_query_untracked)
      dst->imm_write_query_untracked = true;
   util_dynarray_foreach(&src->imm_write_query_ranges,
                         struct brl_query_access_range, r) {
      brl_cs_note_imm_write_query_range(dst, r->handle, r->start_B,
                                       r->end_B - r->start_B);
   }
}

/* Recording order: while an earlier stream is judged, later deferred streams
 * still wait on later renders, so only the last can ride on its render. */
static void
brl_resolve_oq_forward(struct brl_cmd_buffer *cmd)
{
   struct brl_cs *movable = NULL;

   list_for_each_entry_safe(struct brl_cs, cs, &cmd->control_streams, node) {
      if (cs->type != BRL_CS_CDM || !cs->oq_avail_deferred)
         continue;

      cs->oq_avail_deferred = false;
      switch (brl_stamp_oq_available(cmd, cs)) {
      case BRL_OQ_STAMPED:
         brl_drop_oq_stream(cmd, cs);
         break;
      case BRL_OQ_MOVABLE:
         /* The later stream's render wait covers every earlier render. */
         if (movable && movable->sync.dep[BRL_SYNC_VDM].cut->sync.seq >
                           cs->sync.dep[BRL_SYNC_VDM].cut->sync.seq) {
            brl_dispatch_imm_writes(cmd, movable);
            movable = NULL;
         }
         if (movable) {
            brl_move_oq_writes(cs, movable);
            brl_drop_oq_stream(cmd, movable);
         }
         movable = cs;
         break;
      case BRL_OQ_KEEP:
         brl_dispatch_imm_writes(cmd, cs);
         break;
      }
   }

   if (movable)
      brl_dispatch_imm_writes(cmd, movable);
}

/* Whether the stores of the deferred stream post can join into, a later
 * movable stream: post carries nothing else, into waits on a render at or
 * after the one post waits on (renders complete in order, as
 * brl_resolve_oq_forward() also relies on), and nothing else in the command
 * buffer waits on post, so dropping it moves its stores later without moving
 * them past a consumer. Unlike in brl_stamp_oq_available(), compute waiting on
 * the render does not prevent this: into is that compute, and it is the one
 * command left for these stores. Stamping the render instead would make into
 * wait for the host-side retirement of the render. */
static bool
brl_oq_joins(struct brl_cmd_buffer *cmd, struct brl_cs *post, struct brl_cs *into)
{
   if (post->timestamp.start.handle || post->timestamp.end.handle ||
       post->stats.cmds || post->stats.flushes)
      return false;

   const struct brl_cs *render = post->sync.dep[BRL_SYNC_VDM].cut;
   const struct brl_cs *later = into->sync.dep[BRL_SYNC_VDM].cut;
   if (!render || !later || later->sync.seq < render->sync.seq)
      return false;

   list_for_each_entry(struct brl_cs, it, &cmd->control_streams, node) {
      if (it == post || it == into)
         continue;
      if (brl_dep_reaches(&it->sync.dep[BRL_SYNC_CDM], post) ||
          brl_dep_reaches(&it->sync.dep_ta[BRL_SYNC_CDM], post))
         return false;
   }

   for (unsigned k = 0; k < BRL_SYNC_NUM_KINDS; ++k) {
      if (brl_dep_reaches(&cmd->sync.req[k][BRL_SYNC_CDM], post))
         return false;
   }

   return true;
}

/* From the end of the command buffer. A later stream whose render carries its
 * stores is dropped before earlier streams are judged, so it no longer counts
 * as compute waiting on the render subqueue, and an earlier render can carry
 * its own stores too. A stream that stays (kept, or movable) still counts.
 * Once a movable stream remains, every earlier stream that can join it does
 * (brl_oq_joins()), whether or not its own render could have carried the
 * stores: the movable stream is emitted anyway and waits on all of those
 * renders, so one compute command serves the whole command buffer. */
static bool
brl_oq_dep_covers(const struct brl_sync_dep *have, const struct brl_sync_dep *need)
{
   if (need->prior & ~have->prior)
      return false;
   if (!need->cut)
      return true;
   return have->cut && have->cut->sync.seq >= need->cut->sync.seq;
}

/* Fold a deferred post-graphics occlusion availability stream into a following
 * non-query compute stream that already waits on everything post waits on
 * (including its render), provided nothing between them reads queries, writes
 * timestamps, or depends on post, and no later stream or tail requirement
 * observes post without also observing the target compute stream. */
static bool
brl_fold_oq_into_compute(struct brl_cmd_buffer *cmd, struct brl_cs *post)
{
   /* On G18G, precompiled helper dispatches (libagx_write_u32s()) rotate off
    * any occupied compute stream (stats.cmds > 0) into a new sealed stream at
    * the tail of cmd->control_streams. Folding deferred availability writes
    * into an occupied stream would therefore drop post at its original
    * position and emit the stores after later consumers such as
    * vkCmdCopyQueryPoolResults(). */
   if (brl_cmd_buffer_device(cmd)->dev.chip == AGX_CHIP_G18G)
      return false;

   if (post->timestamp.start.handle || post->timestamp.end.handle ||
       post->stats.cmds || post->stats.flushes)
      return false;

   struct brl_cs *target = NULL;
   struct list_head *n = post->node.next;
   while (n != &cmd->control_streams) {
      struct brl_cs *it = list_entry(n, struct brl_cs, node);
      n = n->next;

      const bool waits_post =
         brl_dep_reaches(&it->sync.dep[BRL_SYNC_CDM], post) ||
         brl_dep_reaches(&it->sync.dep_ta[BRL_SYNC_CDM], post);
      if (waits_post || brl_cs_touches_query_or_event(it) ||
          it->timestamp.start.handle || it->timestamp.end.handle)
         return false;

      if (it->type == BRL_CS_CDM && !it->oq_avail_deferred &&
          !it->g18_dispatch_sealed && !it->as_build &&
          !it->query_reset_pending && it->stats.cmds > 0 &&
          it->imm_writes.size == 0 &&
          brl_oq_dep_covers(&it->sync.dep[BRL_SYNC_VDM],
                           &post->sync.dep[BRL_SYNC_VDM]) &&
          brl_oq_dep_covers(&it->sync.dep[BRL_SYNC_CDM],
                           &post->sync.dep[BRL_SYNC_CDM])) {
         bool ok = true;
         for (struct list_head *m = it->node.next;
              m != &cmd->control_streams; m = m->next) {
            struct brl_cs *after = list_entry(m, struct brl_cs, node);
            if (brl_dep_reaches(&after->sync.dep[BRL_SYNC_CDM], post) &&
                !brl_dep_reaches(&after->sync.dep[BRL_SYNC_CDM], it)) {
               ok = false;
               break;
            }
            if (brl_dep_reaches(&after->sync.dep_ta[BRL_SYNC_CDM], post) &&
                !brl_dep_reaches(&after->sync.dep_ta[BRL_SYNC_CDM], it)) {
               ok = false;
               break;
            }
         }
         for (unsigned k = 0; ok && k < BRL_SYNC_NUM_KINDS; ++k) {
            if (brl_dep_reaches(&cmd->sync.req[k][BRL_SYNC_CDM], post) &&
                !brl_dep_reaches(&cmd->sync.req[k][BRL_SYNC_CDM], it))
               ok = false;
         }
         if (ok) {
            target = it;
            break;
         }
      }

   }

   if (!target)
      return false;

   brl_move_oq_writes(target, post);
   brl_drop_oq_stream(cmd, post);
   target->sync.kind |= BRL_SYNC_STAMP;
   const unsigned stamp_k = util_logbase2(BRL_SYNC_STAMP);
   cmd->sync.last[stamp_k][BRL_SYNC_CDM] =
      brl_sync_later(cmd->sync.last[stamp_k][BRL_SYNC_CDM], target);
   brl_dispatch_imm_writes(cmd, target);
   return true;
}

static void
brl_resolve_oq_reverse(struct brl_cmd_buffer *cmd)
{
   struct brl_cs *movable = NULL;

   list_for_each_entry_safe_rev(struct brl_cs, cs, &cmd->control_streams, node) {
      if (cs->type != BRL_CS_CDM || !cs->oq_avail_deferred)
         continue;

      cs->oq_avail_deferred = false;
      if (movable && brl_oq_joins(cmd, cs, movable)) {
         brl_move_oq_writes(movable, cs);
         brl_drop_oq_stream(cmd, cs);
         continue;
      }

      switch (brl_stamp_oq_available(cmd, cs)) {
      case BRL_OQ_STAMPED:
         brl_drop_oq_stream(cmd, cs);
         break;
      case BRL_OQ_MOVABLE:
         /* The later stream's render wait covers this stream's render. */
         if (movable && movable->sync.dep[BRL_SYNC_VDM].cut->sync.seq >=
                           cs->sync.dep[BRL_SYNC_VDM].cut->sync.seq) {
            brl_move_oq_writes(movable, cs);
            brl_drop_oq_stream(cmd, cs);
            break;
         }
         if (movable && !brl_fold_oq_into_compute(cmd, movable))
            brl_dispatch_imm_writes(cmd, movable);
         movable = cs;
         break;
      case BRL_OQ_KEEP:
         if (!brl_fold_oq_into_compute(cmd, cs))
            brl_dispatch_imm_writes(cmd, cs);
         break;
      }
   }

   if (movable && !brl_fold_oq_into_compute(cmd, movable))
      brl_dispatch_imm_writes(cmd, movable);
}

bool
brl_oq_render_stamps_supported(const struct agx_device *dev)
{
   const enum agx_chip chip = dev->chip;

   /* Native HAL200 (G16G/G17P), M5 (G17G/G17S/G17C), and G18G kernel runtimes
    * publish a render's four stage timestamps only after full retirement
    * (including end-of-render maintenance) before signalling the fence
    * (g16/poll.rs, g17/queue/render/retirement.rs, g17/completion.rs).
    *
    * On G15 (G15G/G15S/G15C), COMPUTE_NO_QUERY_ACCESS (bit 30) identifies
    * aurora-g16, whose g16/poll.rs::publish_timestamps copies retirement stamps
    * before completion. Legacy aurora-g15 omits the bit and its firmware writes
    * vertex-end when tiling ends, before occlusion counts are ready.
    *
    * Any other kernel says so with RETIRED_RENDER_STAMPS: the AGX2 firmware
    * 27.2 runtime (g14_v27_2.rs) points the render's Timestamp operations at
    * kernel memory and copies the stamps to the user destinations once the
    * whole render has retired, before its fence signals and before any later
    * compute command or fragment stage of the queue starts.
    */
   return agx_chip_native_hal200(chip) || agx_chip_g17_m5(chip) ||
          chip == AGX_CHIP_G18G ||
          (agx_chip_native_agx3(chip) &&
           (dev->params.features & DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS)) ||
          (dev->params.features & DRM_ASAHI_FEATURE_RETIRED_RENDER_STAMPS);
}

void
brl_resolve_deferred_oq_available(struct brl_cmd_buffer *cmd)
{
   /* Reverse order applies across all chips that support retirement-stamped
    * occlusion availability. */
   if (brl_oq_render_stamps_supported(&brl_cmd_buffer_device(cmd)->dev))
      brl_resolve_oq_reverse(cmd);
   else
      brl_resolve_oq_forward(cmd);
}
