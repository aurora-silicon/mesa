/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Resolve the recorded dependency DAG in submission order. For each render
 * the TA and FRAG vertices have distinct incoming edges. A compute vertex
 * can wait on a TA prefix independently of its full-render prefix. A prefix
 * is a set of predecessors, not a dependency between its members.
 *
 * A cut denotes a stream in this occurrence. A prior mask denotes vertices
 * before the command buffer. A tail is an edge without a destination yet.
 * The recording pass compiles barriers and events into these three forms.
 * Joins are componentwise maximum. No implicit edge joins adjacent packets.
 */
#include "hk_sync_dag.h"
#include "drm-uapi/asahi_drm.h"
#include "util/bitscan.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_drm_prior_core.h"
#include "hk_queue.h"

/* The latest render up to the ordinal cap that wrote memory, or 0 if none may
 * still run. The queue remembers its latest renders, in order. An older one may
 * have written memory: the wait then goes up to the last one it forgot, or to
 * cap if that is earlier. */
static uint64_t
latest_memory_writer(const struct hk_sync_queue *q, uint64_t cap)
{
   const uint64_t retired = q->retired_ord[HK_SYNC_VDM];
   const uint32_t n = MIN2(q->recent_vdm_att_count, HK_SYNC_RECENT_VDM_ATT);
   for (uint32_t i = 1; i <= n; ++i) {
      const uint32_t slot =
         (q->recent_vdm_att_next + HK_SYNC_RECENT_VDM_ATT - i) %
         HK_SYNC_RECENT_VDM_ATT;
      const struct hk_sync_vdm_att *e = &q->recent_vdm_att[slot];
      /* A copy fused into the render before it left an empty entry
       * (hk_sync_strip_fused_copy_vdms()). Older renders may still run. */
      if (!e->ordinal)
         continue;
      if (e->ordinal <= retired)
         return 0;
      if (e->ordinal <= cap && e->writes_memory)
         return e->ordinal;
   }
   const uint64_t forgotten = MIN2(cap, q->recent_vdm_att_evicted);
   return forgotten > retired ? forgotten : 0;
}

/* The part of a chain that a dependency narrowed to memory writers takes over:
 * of what transfer work waits for with HK_SYNC_XFER_MEM in prior
 * (sync_barrier_with_dep_bloom()), and of what the compute stages wait for with
 * HK_SYNC_CHAIN_COMPUTE_MEM (hk_sync_vertex_prior()). It goes up to the latest
 * render in the chain that wrote memory, as memory_cut() does within a command
 * buffer. Waits are prefixes, so it covers every such render in the chain. */
static inline uint64_t
chain_writers(const struct hk_sync_queue *q,
              const uint64_t tail[HK_SYNC_NUM_KINDS][HK_SYNC_NUM_SQ],
              const uint64_t last[HK_SYNC_NUM_KINDS][HK_SYNC_NUM_SQ],
              uint64_t tail_cdm_vdm_ta, uint16_t prior, unsigned sq)
{
   if (likely(!(prior & (HK_SYNC_XFER_MEM | HK_SYNC_CHAIN_COMPUTE_MEM))) ||
       sq != HK_SYNC_VDM)
      return 0;
   uint64_t chain = 0;
   if (prior & HK_SYNC_XFER_MEM)
      chain = tail[util_logbase2(HK_SYNC_XFER)][sq];
   if (prior & HK_SYNC_CHAIN_COMPUTE_MEM) {
      chain = MAX3(chain, tail[util_logbase2(HK_SYNC_COMPUTE)][sq],
                   tail[util_logbase2(HK_SYNC_CHAIN_COMPUTE)][sq]);
      chain = MAX2(chain, tail_cdm_vdm_ta);
   }
   if (!chain)
      return 0;
   /* The latest of all is not in the chain if it came after its end. */
   const uint64_t writer = last[util_logbase2(HK_SYNC_GFX_MEM)][sq];
   if (!q->exact_prior)
      return MIN2(chain, writer);
   return writer <= chain ? writer : latest_memory_writer(q, chain);
}

static uint64_t
vdm_att_ring_latest(const struct hk_sync_queue *q, uint64_t cap, uint64_t bloom,
                    uint64_t base_floor)
{
   uint64_t v = base_floor;
   if (cap <= v || !bloom)
      return v;
   if (q->recent_vdm_att_evicted)
      v = MAX2(v, MIN2(cap, q->recent_vdm_att_evicted));
   const uint32_t n = MIN2(q->recent_vdm_att_count, HK_SYNC_RECENT_VDM_ATT);
   for (uint32_t j = 0; j < n; ++j) {
      const struct hk_sync_vdm_att *e = &q->recent_vdm_att[j];
      if (e->ordinal > v && e->ordinal <= cap &&
          (e->writes_memory || ((e->att_bloom | e->read_img_bloom) & bloom)))
         v = e->ordinal;
   }
   return v;
}

/* The images a stream writes, for a wait on earlier command buffers that
 * image barriers narrowed to the renders of their own images: UINT64_MAX if it
 * may write any memory. */
static inline uint64_t
stream_write_bloom(const struct hk_cs *cs, uint16_t kind)
{
   return cs->sync.att_bloom && !cs->sync.vtx_exec && !(kind & HK_SYNC_GFX_MEM)
             ? cs->sync.att_bloom
             : UINT64_MAX;
}

/* The images for which a command buffer makes vertex shaders wait for compute
 * work: those its barriers name, or UINT64_MAX if one names none. A barrier
 * that continues a chain from earlier command buffers makes what the chain
 * leads to visible to vertex shaders through its own images alone, so it adds
 * no others, as within a command buffer (hk_sync_vertex_images_bloom()). The
 * fragment half, and vertex work that writes memory, wait through
 * HK_SYNC_GFX_FRAG for the whole chain. */
uint64_t
hk_sync_carried_cdm_img_bloom(const struct hk_cmd_buffer *cmd)
{
   const struct hk_sync_state *st = &cmd->sync;
   const struct hk_sync_dep *req =
      &st->req[util_logbase2(HK_SYNC_GFX_IMG)][HK_SYNC_CDM];
   uint64_t bloom = 0;
   if (req->cut || req->prior)
      bloom = st->cdm_img_bloom ?: UINT64_MAX;
   if (st->cdm_ro_img_barrier_vtx_count)
      bloom |= st->cdm_ro_img_barrier_vtx_bloom ?: UINT64_MAX;
   return bloom ?: UINT64_MAX;
}

static inline bool
cdm_stream_ta_demote_eligible(const struct hk_cs *cs, uint16_t kind,
                              bool alias_mem_stale, bool alias_att_bloom_stale,
                              bool linear_alias_live)
{
   const bool ok_gfx = !cs || !(kind & HK_SYNC_GFX) ||
                       (!cs->sync.has_non_indirect_vdm_gfx &&
                        !cs->uses_indirect_ioto_block);
   return cs && cs->type == HK_CS_CDM && ok_gfx &&
          (kind & (HK_SYNC_COMPUTE | HK_SYNC_XFER)) != 0 &&
          (kind & ~(HK_SYNC_COMPUTE | HK_SYNC_XFER | HK_SYNC_XFER_MEM |
                    HK_SYNC_GFX | HK_SYNC_GFX_MEM |
                    HK_SYNC_GFX_INDIRECT)) == 0 &&
          /* A missing launch record (untracked meta, indirect helper, RT) is
           * not evidence of a buffer-only dispatch. Tracked meta buffer
           * transfers (vkCmdCopyBuffer / Fill / Update) credit
           * cdm_img_access_cmds explicitly, so cdm_img_access_cmds ==
           * cs->stats.cmds already rejects untracked internal helpers. */
          !hk_cs_uses_rt(cs) &&
          (!cs->render_pack_compute_internal || cs->stats.cmds > 0) &&
          cs->sync.cdm_img_access_cmds == cs->stats.cmds &&
          !cs->sync.cdm_write_uab_img_sets.count &&
          !cs->sync.cdm_img_access_bloom && !cs->sync.reads_images &&
          !cs->sync.writes_images && !cs->sync.brl_transition &&
          !cs->sync.heap_reset_only && !hk_sync_heap_slots(&cs->sync) &&
          !cs->imm_writes.size && !cs->pending_indirect.size &&
          !cs->query_access && !cs->query_access_untracked &&
          !cs->query_access_ranges.size && !cs->imm_write_query_ranges.size &&
          !cs->imm_write_query_untracked && !cs->g17p_timestamp_query &&
          !cs->has_host_flush && !cs->query_reset_pending &&
          !cs->host_qcopies.size && !cs->oq_pending_count &&
          !cs->oq_stamps.size && !cs->timestamp.start.handle &&
          !cs->timestamp.end.handle && !cs->timestamp.vtx_end.handle &&
          hk_cs_end_alias_count(cs) == 0 && !alias_mem_stale &&
          !alias_att_bloom_stale && !linear_alias_live;
}

/* Recording ends at a command-buffer boundary. In particular a cut pointer
 * is never dereferenced in a later submit. Simultaneous use gets a private
 * result array, indexed by occurrence, even for repeated secondary buffers. */
static uint64_t
position(const struct hk_sync_dag *d, unsigned sq, const struct hk_cs *cs)
{
   if (!cs)
      return 0;
   const struct hk_sync_resolved *r =
      d->resolved ? &d->resolved[cs->sync.submit_slot] : &cs->sync.resolved;
   return r->index ? d->base[sq] + r->index : 0;
}

static void
encode(const struct hk_sync_dag *d, unsigned sq, uint64_t value,
       uint16_t *barrier, uint64_t *prior)
{
   *barrier = DRM_ASAHI_BARRIER_NONE;
   *prior = 0;
   if (!value)
      return;
   if (!d->q->exact_prior) {
      /* Legacy ordinal one represents every earlier ioctl. */
      *barrier = value - 1;
   } else if (value > d->base[sq] &&
              value - d->base[sq] < DRM_ASAHI_BARRIER_NONE) {
      *barrier = value - d->base[sq];
   } else {
      *prior = value;
   }
}

void
hk_sync_dag_init(struct hk_sync_dag *d, const struct hk_sync_queue *q,
                 bool flush)
{
   memset(d, 0, sizeof(*d));
   d->q = q;
   if (q->exact_prior) {
      memcpy(d->base, q->submitted, sizeof(d->base));
      memcpy(d->last, q->last_absolute, sizeof(d->last));
      memcpy(d->tail, q->tail, sizeof(d->tail));
      memcpy(d->heap, q->last_heap_slot, sizeof(d->heap));
      memcpy(d->indirect, q->tail_vtx_indirect, sizeof(d->indirect));
      memcpy(d->linear, q->tail_buf_mem_linear_img, sizeof(d->linear));
      d->compute_ta = q->tail_cdm_vdm_ta;
      d->cdm_images = q->tail_cdm_img_bloom;
   } else {
      for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
         d->base[sq] = 1;
         u_foreach_bit(k, q->ever[sq])
            d->last[k][sq] = 1;
         u_foreach_bit(hs, q->heap_slot_ever[sq])
            d->heap[hs][sq] = 1;
      }
   }

   if (flush) {
      d->count[HK_SYNC_CDM] = 1;
      for (unsigned k = 0; k < HK_SYNC_NUM_KINDS; ++k)
         d->last[k][HK_SYNC_CDM] = d->base[HK_SYNC_CDM] + 1;
   }
}

void
hk_sync_dag_commit(const struct hk_sync_dag *d, struct hk_sync_queue *q)
{
   for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq)
      q->heap_slot_ever[sq] |= d->heap_mask[sq];
   if (!q->exact_prior)
      return;

   memcpy(q->last_absolute, d->last, sizeof(d->last));
   memcpy(q->tail, d->tail, sizeof(d->tail));
   memcpy(q->last_heap_slot, d->heap, sizeof(d->heap));
   memcpy(q->tail_vtx_indirect, d->indirect, sizeof(d->indirect));
   memcpy(q->tail_buf_mem_linear_img, d->linear, sizeof(d->linear));
   q->tail_cdm_vdm_ta = d->compute_ta;
   q->tail_cdm_img_bloom = d->cdm_images;
   for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq)
      q->submitted[sq] += d->count[sq];
}

/* The cut dominates every pre-CB producer if present. The image filter
 * belongs to a particular recorded dependency, never to an execution-only
 * edge. Unknown, aliased and evicted entries retain the required prefix. */
static uint64_t
producer(const struct hk_sync_dag *d, unsigned sq, struct hk_sync_dep dep)
{
   uint64_t v = position(d, sq, dep.cut);
   if (v)
      return v;
   const uint64_t images = dep.rpack_vdm_img_bloom;
   u_foreach_bit(k, dep.prior) {
      const uint64_t last = d->last[k][sq];
      if (last <= v)
         continue;
      if (sq == HK_SYNC_VDM && BITFIELD_BIT(k) == HK_SYNC_GFX && images &&
          images != UINT64_MAX && !d->stale_images && d->q->exact_prior)
         v = vdm_att_ring_latest(d->q, last, images, v);
      else
         v = last;
   }
   return v;
}

static uint64_t
inherited(const struct hk_sync_dag *d, unsigned sq, uint16_t prior,
          uint16_t classes, bool include_ta)
{
   const uint64_t ta = include_ta ? d->compute_ta : 0;
   uint64_t v = chain_writers(d->q, d->tail, d->last, ta, prior, sq);
   u_foreach_bit(k, classes)
      v = MAX2(v, d->tail[k][sq]);
   if (sq == HK_SYNC_VDM && (classes & HK_SYNC_COMPUTE))
      v = MAX2(v, ta);
   return v;
}

static uint64_t
tail_edge(const struct hk_sync_dag *d, unsigned sq, struct hk_sync_dep dep,
          bool include_ta)
{
   return MAX2(
      producer(d, sq, dep),
      inherited(d, sq, dep.prior, hk_sync_chain_kinds(dep.prior), include_ta));
}

/* Recording and submission must agree about deferred requirements. The
 * summary is only an accelerator. A packed or synthetic CB may lack it. */
void
hk_sync_dag_summarize(const struct hk_cmd_buffer *cmd,
                      struct hk_cmd_submit_summary *summary)
{
   for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
      uint16_t req_mask = 0, last_mask = 0;
      for (unsigned k = 0; k < HK_SYNC_NUM_KINDS; ++k) {
         const struct hk_sync_dep edge =
            hk_sync_carried_requirement(cmd, k, sq);
         if (edge.cut || edge.prior)
            req_mask |= BITFIELD_BIT(k);
         if (cmd->sync.last[k][sq])
            last_mask |= BITFIELD_BIT(k);
      }
      summary->req_mask[sq] = req_mask;
      summary->last_mask[sq] = last_mask;
   }
}

void
hk_sync_dag_boundary(struct hk_sync_dag *d, const struct hk_cmd_buffer *cmd)
{
   /* All outgoing edges observe the SAME incoming frontier. In-place ORs
    * would incorrectly chain two independent barriers in the same CB. */
   const bool summary = cmd->submit_flags & HK_CMD_SUBMIT_FLAGS_VALID;
   hk_sync_frontier next;
   memcpy(next, d->tail, sizeof(next));
   const unsigned compute = util_logbase2(HK_SYNC_COMPUTE);
   for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
      const uint16_t req_mask = summary ? cmd->submit_summary.req_mask[sq]
                                        : BITFIELD_MASK(HK_SYNC_NUM_KINDS);
      u_foreach_bit(k, req_mask) {
         struct hk_sync_dep req = hk_sync_carried_requirement(cmd, k, sq);
         if (!req.cut && !req.prior)
            continue;
         if (BITFIELD_BIT(k) == HK_SYNC_GFX_FRAG)
            req.rpack_vdm_img_bloom = UINT64_MAX;
         const uint64_t v = tail_edge(d, sq, req, k != compute);
         if (sq == HK_SYNC_CDM && BITFIELD_BIT(k) == HK_SYNC_GFX_IMG && v) {
            const uint64_t bloom =
               d->stale_images ? UINT64_MAX : hk_sync_carried_cdm_img_bloom(cmd);
            d->cdm_images = d->tail[k][sq] ? d->cdm_images | bloom : bloom;
         }
         next[k][sq] = MAX2(next[k][sq], v);
      }
      struct hk_sync_dep req = hk_sync_carried_indirect(cmd, sq);
      if (req.cut || req.prior)
         d->indirect[sq] = MAX2(d->indirect[sq], tail_edge(d, sq, req, true));
      if (cmd->sync.buf_barrier_skipped_gfx_img) {
         req = hk_sync_carried_requirement(
            cmd, util_logbase2(HK_SYNC_GFX_VTX_MEM), sq);
         d->linear[sq] = MAX2(d->linear[sq], tail_edge(d, sq, req, true));
      }
   }

   /* Only the direct producer of a TA -> compute edge is TA-only.
    * Dependencies that reached it through other stages retain their scope. */
   const struct hk_sync_dep ta = cmd->sync.req_cdm_vdm_ta;
   if (ta.cut || ta.prior) {
      const uint64_t direct = producer(d, HK_SYNC_VDM, ta);
      const uint64_t chain = inherited(d, HK_SYNC_VDM, ta.prior,
                                       hk_sync_chain_kinds(ta.prior), false);
      d->compute_ta = MAX2(d->compute_ta, direct);
      next[compute][HK_SYNC_VDM] = MAX2(next[compute][HK_SYNC_VDM], chain);
      if (!d->q->exact_prior)
         next[compute][HK_SYNC_VDM] = MAX2(next[compute][HK_SYNC_VDM], direct);
   }
   memcpy(d->tail, next, sizeof(next));

   if (list_is_empty(&cmd->control_streams))
      return;
   for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
      const uint16_t mask = summary ? cmd->submit_summary.last_mask[sq]
                                    : BITFIELD_MASK(HK_SYNC_NUM_KINDS);
      u_foreach_bit(k, mask) {
         const uint64_t value = position(d, sq, cmd->sync.last[k][sq]);
         d->last[k][sq] = MAX2(d->last[k][sq], value);
      }
   }
}

/* History entries are tagged with absolute ordinals. A remap, an eviction,
 * or a gap (such as an injected host flush) can only disable a proof. */
static const struct hk_sync_vdm_att *
render_at(const struct hk_sync_queue *q, uint64_t ord)
{
   if (ord <= q->recent_vdm_att_evicted)
      return NULL;
   const unsigned n = MIN2(q->recent_vdm_att_count, HK_SYNC_RECENT_VDM_ATT);
   for (unsigned i = 1; i <= n; ++i) {
      const unsigned j = (q->recent_vdm_att_next + HK_SYNC_RECENT_VDM_ATT - i) %
                         HK_SYNC_RECENT_VDM_ATT;
      const struct hk_sync_vdm_att *e = &q->recent_vdm_att[j];
      if (e->ordinal == ord)
         return e;
   }
   return NULL;
}

static bool
ta_excludes_render(const struct hk_sync_dag *d, const struct hk_sync_stream *s,
                   const struct hk_sync_vdm_att *e,
                   const struct hk_sync_va_ranges *vtx_buf,
                   uint64_t vtx_img_bloom)
{
   if (d->stale_images || d->stale_memory)
      return false;
   if (e->writes_memory &&
       (!e->fs_write_buf_exact || !vtx_buf ||
        hk_sync_va_ranges_overlap_cl(&e->fs_write_buf_ranges, vtx_buf)))
      return false;
   if (!s->vtx_images)
      return true;
   if (vtx_img_bloom) {
      if (!(e->att_bloom & vtx_img_bloom))
         return true;
      const unsigned slot = e->ordinal % HK_SYNC_RECENT_VDM_ATT;
      const struct hk_cs *render =
         (e->ordinal && d->local_vdm[slot].ordinal == e->ordinal)
            ? d->local_vdm[slot].cs
            : NULL;
      if (render && e->atts_exact && !render->sync.alias_image_render &&
          hk_sync_late_vtx_images_disjoint_from_atts(
             s, render, e->att_bloom, &e->written_atts, vtx_img_bloom))
         return true;
   }
   if (hk_sync_stream_excl_ok(s) && e->atts_exact &&
       hk_sync_atts_covered_by(&e->written_atts, &s->excl_atts))
      return true;
   return !d->type_alias && hk_sync_stream_dim_ok(s) && e->att_img_dims &&
          !(e->att_img_dims & s->vtx_img_dims);
}

/* Rewind a render's TA VDM wait past earlier renders whose attachments and
 * SSBO writes cannot be read by this render's vertex half. Keep same-CB
 * tile hazards on TA. Cross-CB tile conflicts are added after this walk. */
static uint64_t
ta_rewind_vdm(const struct hk_sync_dag *d, const struct hk_cs *cs, uint64_t v,
              uint64_t frag, uint64_t cdm, uint64_t vtx_img_bloom)
{
   const struct hk_sync_queue *q = d->q;
   const struct hk_sync_stream *s = &cs->sync;
   if (!v || v > frag || !q->exact_prior || q->serialize || cs->m5_vertex_tps ||
       !s->atts_exact || !s->att_bloom || s->att_bloom == UINT64_MAX ||
       s->alias_image_render || !cs->stats.cmds || hk_cs_uses_rt(cs) ||
       cs->timestamp.end.handle || cs->query_access_untracked ||
       cs->query_access_ranges.size || cs->has_host_flush ||
       s->vtx_read_buf_tracked_cmds != cs->stats.cmds ||
       s->brl_transition || s->vtx_exec || cs->gen1_native_vertex_rq ||
       cs->timestamp.start.handle || cs->timestamp.vtx_end.handle ||
       cs->query_access || cs->g17p_timestamp_query || d->linear_alias ||
       d->stale_memory || (d->stale_images && s->vtx_images) ||
       (s->vtx_images && s->vtx_img_unsafe && !vtx_img_bloom &&
        (d->type_alias || !hk_sync_stream_dim_ok(s))))
      return v;

   struct hk_sync_va_ranges vtx_scratch;
   const struct hk_sync_va_ranges *vtx_buf = hk_sync_resolve_cs_buf_ranges(
      q->uab_buf_cache, &s->vtx_read_buf_ranges, &s->vtx_uab_buf_sets,
      &vtx_scratch);
   if (!vtx_buf)
      return v;

   const uint64_t floor =
      MAX2(q->wait_floor[HK_SYNC_VDM], q->retired_ord[HK_SYNC_VDM]);
   const uint64_t covered = MAX2(cdm, q->retired_ord[HK_SYNC_CDM]);
   while (v > floor) {
      const struct hk_sync_vdm_att *att = render_at(q, v);
      if (!att || att->cdm_wait > covered)
         break;

      /* An image-only alias generation change invalidates the attachment
       * bloom, not the buffer exclusion proof. For an earlier CB's
       * attachment-only render, a buffer-only vertex half does not need
       * the bloom. Keep the full FRAG wait and the subsequent tile pass.
       * The demotion proof uses the producer's buffer/image
       * alias generation, independently of the image bloom. */
      const bool attachment_only =
         v <= d->cb_vdm_start && q->load_hazard_frag &&
         !d->stale_buf_images && !s->vtx_images && !att->writes_memory &&
         (att->ta_demote_safe || att->ta_demote_fs_safe);
      if (!attachment_only &&
          (!att->atts_exact ||
           (!att->ta_demote_safe && !att->ta_demote_fs_safe &&
            !att->fs_write_buf_exact) ||
           !ta_excludes_render(d, s, att, vtx_buf, vtx_img_bloom)))
         break;
      if ((v > d->cb_vdm_start || !q->load_hazard_frag) &&
          (att->att_bloom & s->att_bloom))
         break;
      --v;
   }
   return v;
}

static uint64_t
ta_render_images(const struct hk_sync_dag *d, const struct hk_sync_stream *s,
                 uint64_t required, uint64_t vtx_img_bloom)
{
   const struct hk_sync_queue *q = d->q;
   const struct hk_sync_dep images = {.prior = s->dep_ta_img_prior};
   const uint64_t cap =
      MAX2(d->tail[util_logbase2(HK_SYNC_GFX_IMG)][HK_SYNC_VDM],
           tail_edge(d, HK_SYNC_VDM, images, true));
   if (cap <= required || (!s->vtx_img_unsafe && !s->vtx_img_bloom))
      return required;
   required = MAX2(required, MIN2(cap, q->recent_vdm_att_evicted));
   const unsigned n = MIN2(q->recent_vdm_att_count, HK_SYNC_RECENT_VDM_ATT);
   for (unsigned i = 0; i < n; ++i) {
      const struct hk_sync_vdm_att *e = &q->recent_vdm_att[i];
      if (e->ordinal > required && e->ordinal <= cap &&
          !ta_excludes_render(d, s, e, NULL, vtx_img_bloom))
         required = e->ordinal;
   }
   return required;
}

static const struct hk_sync_cdm_rec *
compute_at(const struct hk_sync_dag *d, uint64_t ord)
{
   if (ord > d->cdm_start) {
      const struct hk_sync_cdm_rec *e = &d->local_cdm[ord % HK_SYNC_RECENT_CDM];
      return e->ordinal == ord ? e : NULL;
   }
   const struct hk_sync_queue *q = d->q;
   if (ord <= q->recent_cdm_evicted)
      return NULL;
   const unsigned n = MIN2(q->recent_cdm_count, HK_SYNC_RECENT_CDM);
   for (unsigned i = 0; i < n; ++i) {
      if (q->recent_cdm[i].ordinal == ord) {
         const struct hk_sync_cdm_rec *rec = &q->recent_cdm[i];
         if ((rec->write_img_bloom || rec->access_img_bloom) &&
             rec->write_img_alias_gen != d->image_alias_gen)
            return NULL;
         return rec;
      }
   }
   return NULL;
}

/* Highest full (fragment-completed) VDM ordinal proven completed before
 * `start_ord` completes, following ONLY `start_ord`'s own direct CDM barrier
 * chain (safe under out-of-order COMPUTE_EXACT_PRIOR; never assumes FIFO over
 * unrelated earlier CDMs). */
static uint64_t
cdm_chain_full_vdm_dag(const struct hk_sync_dag *d, uint64_t start_ord)
{
   uint64_t max_v = 0;
   uint64_t cur = start_ord;
   for (unsigned hops = 0; cur > 0 && hops < HK_SYNC_RECENT_CDM; ++hops) {
      const struct hk_sync_cdm_rec *e = compute_at(d, cur);
      if (!e)
         break;
      max_v = MAX2(max_v, e->full_vdm_wait);
      if (e->cdm_wait >= cur)
         break;
      cur = e->cdm_wait;
   }
   return max_v;
}

/* A suffix of disjoint compute producers (pure storage-image writers or
 * buffer-exact writers VA-disjoint from vertex/indirect reads and bloom-
 * disjoint from vertex images) may be invisible to TA. Check the dependencies
 * they carry too, including a possible WAR with a render that only read data.
 * Never apply this to general compute, RT, or queries. */
static uint64_t
ta_compute_images(const struct hk_sync_dag *d, const struct hk_cs *cs,
                  uint64_t c, uint64_t v, uint64_t frag, uint64_t vtx_img_bloom)
{
   const struct hk_sync_queue *q = d->q;
   const struct hk_sync_stream *s = &cs->sync;
   if (!c || !q->exact_prior || q->serialize || s->brl_transition || s->vtx_exec ||
       cs->gen1_native_vertex_rq || cs->m5_vertex_tps || hk_cs_uses_rt(cs) ||
       cs->query_access_untracked || cs->query_access_ranges.size ||
       cs->has_host_flush || cs->timestamp.end.handle ||
       cs->timestamp.start.handle || cs->timestamp.vtx_end.handle ||
       cs->query_access || cs->g17p_timestamp_query || d->linear_alias ||
       d->stale_images || d->stale_memory)
      return c;

   struct hk_sync_va_ranges vtx_scratch;
   const struct hk_sync_va_ranges *vtx_buf = hk_sync_resolve_cs_buf_ranges(
      q->uab_buf_cache, &s->vtx_read_buf_ranges, &s->vtx_uab_buf_sets,
      &vtx_scratch);
   if (!vtx_buf) {
      hk_sync_va_ranges_poison(&vtx_scratch);
      vtx_buf = &vtx_scratch;
   }

   const uint64_t floor =
      MAX2(q->wait_floor[HK_SYNC_CDM], q->retired_ord[HK_SYNC_CDM]);
   const uint64_t base_covered = MAX2(v, q->retired_ord[HK_SYNC_VDM]);
   uint64_t max_skipped_vdm = 0;
   uint64_t best_c = c;
   while (c > floor) {
      const struct hk_sync_cdm_rec *e = compute_at(d, c);
      const unsigned slot = c % HK_SYNC_RECENT_CDM;
      const struct hk_cs *writer =
         c > d->base[HK_SYNC_CDM] && d->local_cdm[slot].ordinal == c
            ? d->local_cdm_cs[slot] : NULL;
      if (!e ||
          (!(e->bare_stamp_carrier && !hk_sync_cs_needs_absorbed_stamp_vdm(cs)) &&
           !hk_sync_cdm_props_disjoint_for_vdm_ta(
              cs, writer, e->pure_opt_img, e->write_img_dims,
              e->write_img_exact, e->write_img_bloom, e->write_img_partial_bloom,
              e->buf_write_exact, &e->write_buf_ranges, vtx_buf, vtx_img_bloom,
              q->load_hazard_frag_cdm && c <= frag, d->type_alias,
              d->compat_3d)))
         break;
      max_skipped_vdm = MAX2(max_skipped_vdm, e->vdm_wait);
      const uint64_t t = c - 1;
      const uint64_t t_cov =
         MAX2(base_covered, t ? cdm_chain_full_vdm_dag(d, t) : 0);
      bool vdm_ok = true;
      for (uint64_t r = max_skipped_vdm; r > t_cov; --r) {
         const struct hk_sync_vdm_att *att = render_at(q, r);
         const bool tracked = s->vtx_read_buf_tracked_cmds == cs->stats.cmds;
         if (!att || !ta_excludes_render(d, s, att, tracked ? vtx_buf : NULL,
                                         vtx_img_bloom)) {
            vdm_ok = false;
            break;
         }
      }
      if (vdm_ok)
         best_c = t;
      c = t;
   }
   return best_c;
}

static void
resolve_exact_pre_gfx(const struct hk_sync_dag *d, const struct hk_cs *cs,
                      uint64_t full[HK_SYNC_NUM_SQ],
                      uint64_t ta[HK_SYNC_NUM_SQ])
{
   const struct hk_sync_queue *q = d->q;
   const uint64_t v_stop =
      MAX2(q->wait_floor[HK_SYNC_VDM], q->retired_ord[HK_SYNC_VDM]);
   const uint64_t c_stop =
      MAX2(q->wait_floor[HK_SYNC_CDM], q->retired_ord[HK_SYNC_CDM]);

   uint64_t v_need = MAX2(full[HK_SYNC_VDM], ta[HK_SYNC_VDM]);
   while (v_need > v_stop) {
      const struct hk_sync_vdm_att *att = render_at(q, v_need);
      if (!att ||
          (att->writes_memory &&
           (!att->fs_write_buf_exact ||
            hk_sync_va_ranges_overlap_cl(&att->fs_write_buf_ranges,
                                         &cs->sync.indirect_buf_ranges))))
         break;
      v_need--;
   }
   if (v_need <= q->retired_ord[HK_SYNC_VDM])
      v_need = q->wait_floor[HK_SYNC_VDM] > q->retired_ord[HK_SYNC_VDM]
                  ? q->wait_floor[HK_SYNC_VDM]
                  : 0;

   const uint64_t v_checked = MAX2(v_need, q->retired_ord[HK_SYNC_VDM]);
   uint64_t c_need = full[HK_SYNC_CDM];
   uint64_t best_c = c_need;
   uint64_t max_skipped_vdm = 0;
   while (c_need > c_stop) {
      const struct hk_sync_cdm_rec *e = compute_at(d, c_need);
      if (!e ||
          (!e->pure_indirect_vdm_pre_gfx && !e->bare_stamp_carrier &&
           (!e->buf_write_exact ||
            hk_sync_va_ranges_overlap_cl(&e->write_buf_ranges,
                                      &cs->sync.indirect_buf_ranges))))
         break;

      max_skipped_vdm = MAX2(max_skipped_vdm, e->vdm_wait);
      const uint64_t t = c_need - 1;
      const uint64_t t_cov =
         MAX2(v_checked, t ? cdm_chain_full_vdm_dag(d, t) : 0);
      bool vdm_ok = true;
      for (uint64_t v = max_skipped_vdm; v > t_cov; --v) {
         const struct hk_sync_vdm_att *att = render_at(q, v);
         if (!att ||
             (att->writes_memory &&
              (!att->fs_write_buf_exact ||
               hk_sync_va_ranges_overlap_cl(&att->fs_write_buf_ranges,
                                            &cs->sync.indirect_buf_ranges)))) {
            vdm_ok = false;
            break;
         }
      }
      if (vdm_ok)
         best_c = t;
      c_need = t;
   }
   c_need = best_c;
   if (c_need <= q->retired_ord[HK_SYNC_CDM])
      c_need = q->wait_floor[HK_SYNC_CDM] > q->retired_ord[HK_SYNC_CDM]
                  ? q->wait_floor[HK_SYNC_CDM]
                  : 0;

   full[HK_SYNC_VDM] = ta[HK_SYNC_VDM] = v_need;
   full[HK_SYNC_CDM] = ta[HK_SYNC_CDM] = c_need;
}

/* Repair references invalidated by stream folding or an alias generation
 * change. No live stream may depend on itself or a future command. */
static struct hk_sync_dep
recorded_edge(const struct hk_sync_dag *d, struct hk_cmd_buffer *cmd,
              const struct hk_cs *cs, unsigned sq, uint16_t kind, bool ta)
{
   const struct hk_sync_stream *s = &cs->sync;
   struct hk_sync_dep edge = ta ? s->dep_ta[sq] : s->dep[sq];
   if (sq == HK_SYNC_VDM) {
      if ((d->stale_memory || d->stale_images) &&
          (!ta || !d->q->load_hazard_frag))
         edge.cut = hk_sync_later(edge.cut, s->att_barrier_fallback);
      if (ta && (d->type_alias || d->stale_images))
         edge.cut = hk_sync_later(edge.cut, s->vtx_dim_vdm_fallback);
      if (edge.rpack_vdm_img_bloom) {
         if (d->stale_images || s->vtx_exec)
            edge.rpack_vdm_img_bloom = UINT64_MAX;
         else if (!ta)
            edge.rpack_vdm_img_bloom |= stream_write_bloom(cs, kind);
      }
   }
   if (sq == HK_SYNC_CDM && d->stale_images) {
      const struct hk_sync_dep *fallback = &s->cdm_ro_fallback;
      if (fallback->cut)
         edge.cut = hk_sync_later(edge.cut, fallback->cut);
      if (fallback->prior)
         hk_sync_dep_merge_prior(&edge, fallback->prior, fallback->rpack_vdm_img_bloom);
   }
   if ((edge.cut && (edge.cut == cs || hk_sync_before(cs, edge.cut))) ||
       (d->stale_images && s->skip_fallback[sq] && (!ta || s->vtx_images)))
      edge.cut = hk_sync_latest_before(cmd, sq, cs);
   return edge;
}

static uint64_t
wait_for(const struct hk_sync_dag *d, const struct hk_sync_stream *s,
         unsigned sq, struct hk_sync_dep edge, uint16_t classes,
         bool include_ta, uint64_t *sem_floor)
{
   if (!s->brl_transition)
      classes |= hk_sync_chain_kinds(edge.prior);
   const uint64_t direct = producer(d, sq, edge);
   /* Even when a direct TA -> compute dependency is sent separately, a
    * writer reached through a memory chain must remain a full dependency. */
   uint64_t v = inherited(d, sq, edge.prior, classes, include_ta);
   if (!include_ta && (edge.prior & HK_SYNC_CHAIN_COMPUTE_MEM))
      v = MAX2(v, chain_writers(d->q, d->tail, d->last, d->compute_ta,
                                edge.prior, sq));
   if (d->q->exact_prior) {
      v = MAX2(v, d->q->wait_floor[sq]);
      if (s->brl_transition)
         v = MAX2(v, d->q->sem_wait_floor[sq]);
   }
   /* Rewinding a direct producer cannot cancel an execution dependency
    * inherited through the applicable stage tails. An unrelated stage may
    * have a higher semaphore floor without any such edge. */
   *sem_floor = MIN2(v, d->q->sem_wait_floor[sq]);
   return MAX2(v, direct);
}

static bool
compute_render_frag_disjoint(const struct hk_sync_dag *d,
                             const struct hk_cs *cdm_cs,
                             const struct hk_sync_va_ranges *cdm_wr_buf,
                             const struct hk_sync_va_ranges *cdm_rd_buf,
                             bool cdm_img_wr_exact, uint64_t cdm_img_wr_bloom,
                             bool cdm_img_acc_exact, uint64_t cdm_img_acc_bloom,
                             const struct hk_sync_vdm_att *r)
{
   if (!r || !cdm_img_wr_exact || !cdm_img_acc_exact)
      return false;

   const unsigned slot = r->ordinal % HK_SYNC_RECENT_VDM_ATT;
   const bool local = r->ordinal && d->local_vdm[slot].ordinal == r->ordinal;
   const struct hk_cs *render = local ? d->local_vdm[slot].cs : NULL;

   if (cdm_img_acc_bloom != 0) {
      if (d->stale_images || d->linear_alias)
         return false;
      /* Attachment RAW / WAW: an img_access_exact CDM stream has a finite bloom
       * and cannot access WSI swapchain memory (whose bloom is UINT64_MAX). */
      if (!r->att_swapchain_only &&
          (r->att_bloom == UINT64_MAX ||
           ((r->att_bloom & cdm_img_acc_bloom) &&
            !hk_sync_cdm_uab_access_disjoint_from_atts(cdm_cs, render, r,
                                                       cdm_img_acc_bloom))))
         return false;
      /* Sampled-image WAR: any render read overlapping a CDM image write. */
      if (cdm_img_wr_bloom && (r->cdm_war_img_bloom & cdm_img_wr_bloom))
         return false;
   }

   if (r->ta_demote_safe)
      return true;
   if (!cdm_wr_buf ||
       hk_sync_draw_buf_overlap_ex(render, true, cdm_cs, cdm_wr_buf,
                                   &r->fs_read_buf_ranges))
      return false;
   if (r->ta_demote_fs_safe)
      return true;
   if (r->fs_write_buf_exact) {
      return cdm_rd_buf &&
             !hk_sync_va_ranges_overlap_cl(&r->fs_write_buf_ranges,
                                           cdm_wr_buf) &&
             !hk_sync_va_ranges_overlap_cl(&r->fs_write_buf_ranges, cdm_rd_buf);
   }
   return false;
}

static bool
compute_render_ta_disjoint(const struct hk_sync_dag *d,
                           const struct hk_cs *cdm_cs,
                           const struct hk_sync_va_ranges *cdm_wr_buf,
                           bool cdm_img_wr_exact, uint64_t cdm_img_wr_bloom,
                           const struct hk_sync_vdm_att *r)
{
   if (!r || !cdm_wr_buf || !cdm_img_wr_exact || !r->vtx_buf_read_exact)
      return false;
   if (!r->ta_demote_safe && !r->ta_demote_fs_safe && !r->fs_write_buf_exact)
      return false;
   const unsigned slot = r->ordinal % HK_SYNC_RECENT_VDM_ATT;
   const bool local = r->ordinal && d->local_vdm[slot].ordinal == r->ordinal;
   const struct hk_cs *render = local ? d->local_vdm[slot].cs : NULL;
   if (hk_sync_draw_buf_overlap_ex(render, false, cdm_cs, cdm_wr_buf,
                                   &r->vtx_read_buf_ranges))
      return false;
   if (cdm_img_wr_bloom && (r->cdm_war_img_bloom & cdm_img_wr_bloom))
      return false;
   return true;
}

/* A compute node with a TA producer may still need an older FRAG producer.
 * Rewind *frag past renders whose fragment + attachment work is provably
 * disjoint (RAW/WAR/WAW on buffers and images), and rewind *ta down to the
 * explicit TA-barrier floor when vertex buffer/image reads are also disjoint. */
static void
compute_edges(const struct hk_sync_dag *d, struct hk_cmd_buffer *cmd,
              const struct hk_cs *cs, uint16_t kind, uint16_t carry,
              uint64_t *frag, uint64_t *ta, uint64_t cdm)
{
   const struct hk_sync_stream *s = &cs->sync;
   const struct hk_sync_queue *q = d->q;
   const bool non_special = !(kind & (HK_SYNC_STAMP | HK_SYNC_QRESET)) &&
                            !s->brl_transition && !s->heap_reset_only;
   const bool compute = non_special && (kind & HK_SYNC_COMPUTE) != 0;
   const bool pure_xfer = non_special && !compute && (kind & HK_SYNC_XFER) != 0;
   const bool a_stale = d->stale_memory || d->stale_images;
   const bool dst_only_img =
      non_special && hk_sync_cdm_is_dst_only_img(cs, kind, a_stale);
   struct hk_sync_dep t = s->dep_cdm_vdm_ta;
   if (t.cut && (t.cut == cs || hk_sync_before(cs, t.cut)))
      t.cut = hk_sync_latest_before(cmd, HK_SYNC_VDM, cs);

   const uint64_t direct = producer(d, HK_SYNC_VDM, t);
   const uint64_t chain = inherited(d, HK_SYNC_VDM, t.prior,
                                    hk_sync_chain_kinds(t.prior), !compute);
   *frag = MAX2(*frag, chain);
   if ((!compute && !pure_xfer && !dst_only_img) || !q->compute_ta_barriers ||
       !q->exact_prior || q->serialize) {
      *frag = MAX2(*frag, direct);
      if (compute || (carry & HK_SYNC_COMPUTE))
         *frag = MAX2(*frag, d->compute_ta);
      *ta = *frag;
      return;
   }

   if (compute) {
      *ta = MAX3(*frag, direct, d->compute_ta);
   } else {
      *frag = MAX2(*frag, direct);
      if (carry & HK_SYNC_COMPUTE)
         *frag = MAX2(*frag, d->compute_ta);
      *ta = *frag;
   }
   const uint64_t floor =
      MAX2(q->retired_ord[HK_SYNC_VDM], q->wait_floor[HK_SYNC_VDM]);
   if (*frag <= floor && *ta <= floor)
      return;
   const uint64_t ta_floor = MAX3(
      floor, direct, (compute || (carry & HK_SYNC_COMPUTE)) ? d->compute_ta : 0);
   const uint64_t covered_cdm = MAX2(cdm, q->retired_ord[HK_SYNC_CDM]);

   const bool a_buf_stale = d->stale_memory || d->stale_buf_images;
   const bool buf_only_ok =
      cdm_stream_ta_demote_eligible(cs, kind, d->stale_memory,
                                    d->stale_buf_images, d->linear_alias);
   uint64_t img_wr_bloom = 0;
   uint64_t img_acc_bloom = 0;
   bool img_wr_exact = buf_only_ok;
   bool img_acc_exact = buf_only_ok;
   if (!buf_only_ok) {
      img_wr_exact =
         hk_sync_cdm_write_img_exact(cs, kind, a_stale) &&
         hk_sync_resolve_cs_write_img_bloom(s->cdm_tracked_write_bloom,
                                            &s->cdm_write_uab_img_sets,
                                            &img_wr_bloom);
      if (hk_sync_cdm_img_access_exact(cs, kind, a_stale)) {
         const bool has_uab = s->cdm_img_access_bloom == UINT64_MAX;
         const uint64_t base_acc =
            has_uab ? s->cdm_access_uab_base_bloom : s->cdm_img_access_bloom;
         img_acc_exact = hk_sync_resolve_cs_access_img_bloom_dag(
            base_acc, has_uab ? &s->cdm_access_uab_img_sets : NULL,
            &img_acc_bloom);
      }
      if (img_wr_exact && img_acc_exact && (img_wr_bloom & ~img_acc_bloom)) {
         img_acc_exact = false;
         img_acc_bloom = UINT64_MAX;
      }
   }
   if (!img_wr_exact || !img_acc_exact ||
       (!buf_only_ok && (d->stale_memory || d->stale_images || d->linear_alias)))
      return;

   const bool buf_track_stale = buf_only_ok ? a_buf_stale : a_stale;
   const bool can_wr =
      hk_sync_cdm_buf_write_exact_for_ta_demote(cs, kind, buf_track_stale);
   const bool can_rd = hk_sync_cdm_buf_read_exact(cs, kind, buf_track_stale);
   struct hk_sync_va_ranges cdm_wr_scratch, cdm_rd_scratch;
   const struct hk_sync_va_ranges *cdm_wr =
      can_wr ? hk_sync_resolve_cs_buf_ranges(q->uab_buf_cache,
                                             &s->cdm_write_buf_ranges,
                                             &s->cdm_write_uab_buf_sets,
                                             &cdm_wr_scratch)
             : NULL;
   const struct hk_sync_va_ranges *cdm_rd =
      can_rd ? hk_sync_resolve_cs_buf_ranges(q->uab_buf_cache,
                                             &s->cdm_read_buf_ranges,
                                             &s->cdm_read_uab_buf_sets,
                                             &cdm_rd_scratch)
             : NULL;
   if ((pure_xfer || dst_only_img) && !cdm_wr)
      return;

   while (*frag > floor) {
      const struct hk_sync_vdm_att *r = render_at(q, *frag);
      if (!r || r->cdm_wait > covered_cdm ||
          !compute_render_frag_disjoint(d, cs, cdm_wr, cdm_rd, img_wr_exact,
                                        img_wr_bloom, img_acc_exact,
                                        img_acc_bloom, r))
         break;
      --*frag;
   }

   const uint64_t ta_stop = MAX2(*frag, ta_floor);
   while (*ta > ta_stop) {
      const struct hk_sync_vdm_att *r = render_at(q, *ta);
      if (!r || r->cdm_wait > covered_cdm || s->cdm_read_buf_poisoned ||
          !compute_render_ta_disjoint(d, cs, cdm_wr, img_wr_exact, img_wr_bloom,
                                      r))
         break;
      --*ta;
   }
}

/* Rewind a compute stream's CDM dependency past earlier CDM streams that have
 * zero RAW/WAR/WAW buffer (128B cache-line aligned) or image-bloom overlap,
 * and whose transitive VDM waits are either already covered or provably
 * disjoint from this compute stream. Unlocks multi-channel CDM || CDM overlap
 * across coarse single-queue global barriers. */
static uint64_t
rewind_compute_deps(const struct hk_sync_dag *d, const struct hk_cs *cs,
                    uint16_t kind, uint64_t c, uint64_t vdm_frag,
                    uint64_t vdm_ta)
{
   const struct hk_sync_queue *q = d->q;
   const struct hk_sync_stream *s = &cs->sync;
   const bool a_stale = d->stale_memory || d->stale_images;
   if (!c || !q->exact_prior || q->serialize || a_stale || d->linear_alias ||
       (kind & (HK_SYNC_STAMP | HK_SYNC_QRESET)) || s->brl_transition ||
       s->heap_reset_only || s->indirect_vdm_pre_gfx)
      return c;

   const bool wr_raw = hk_sync_cdm_buf_write_exact(cs, kind, a_stale);
   const bool rd_raw = hk_sync_cdm_buf_read_exact(cs, kind, a_stale);
   uint64_t img_wr = UINT64_MAX;
   uint64_t img_acc = UINT64_MAX;
   const bool img_wr_exact =
      hk_sync_cdm_write_img_exact(cs, kind, a_stale) &&
      hk_sync_resolve_cs_write_img_bloom(s->cdm_tracked_write_bloom,
                                         &s->cdm_write_uab_img_sets, &img_wr);
   bool img_acc_exact = false;
   if (hk_sync_cdm_img_access_exact(cs, kind, a_stale)) {
      const bool has_uab = s->cdm_img_access_bloom == UINT64_MAX;
      const uint64_t base_acc =
         has_uab ? s->cdm_access_uab_base_bloom : s->cdm_img_access_bloom;
      img_acc_exact = hk_sync_resolve_cs_access_img_bloom_dag(
         base_acc, has_uab ? &s->cdm_access_uab_img_sets : NULL, &img_acc);
   }
   if (!wr_raw || !rd_raw || !img_wr_exact || !img_acc_exact ||
       (img_wr & ~img_acc))
      return c;

   struct hk_sync_va_ranges wr_scratch, rd_scratch;
   const struct hk_sync_va_ranges *wr = hk_sync_resolve_cs_buf_ranges(
      q->uab_buf_cache, &s->cdm_write_buf_ranges, &s->cdm_write_uab_buf_sets,
      &wr_scratch);
   const struct hk_sync_va_ranges *rd = hk_sync_resolve_cs_buf_ranges(
      q->uab_buf_cache, &s->cdm_read_buf_ranges, &s->cdm_read_uab_buf_sets,
      &rd_scratch);
   if (!wr || !rd)
      return c;

   const uint64_t floor =
      MAX2(q->retired_ord[HK_SYNC_CDM], q->wait_floor[HK_SYNC_CDM]);
   const uint64_t covered_frag = MAX2(vdm_frag, q->retired_ord[HK_SYNC_VDM]);
   const uint64_t covered_ta = MAX2(vdm_ta, covered_frag);
   uint64_t checked_vdm = covered_frag;

   const bool cs_no_stamp = !hk_sync_cs_needs_absorbed_stamp_vdm(cs);
   while (c > floor) {
      const struct hk_sync_cdm_rec *e = compute_at(d, c);
      if (!e)
         break;
      if (!(e->bare_stamp_carrier && cs_no_stamp)) {
         if (!(e->buf_write_exact || e->pure_indirect_vdm_pre_gfx) ||
             !e->buf_read_exact)
            break;
         /* Check all 3 buffer hazards (RAW, WAR, WAW) on 128B cache lines. */
         if (e->buf_write_exact) {
            if (hk_sync_va_ranges_overlap_cl(&e->write_buf_ranges, rd) ||
                hk_sync_va_ranges_overlap_cl(&e->write_buf_ranges, wr))
               break;
         }
         if (hk_sync_va_ranges_overlap_cl(&e->read_buf_ranges, wr))
            break;
         /* Check all 3 image hazards (RAW, WAR, WAW); only require exactness
          * on e for an image direction that cs actually accesses. */
         if (img_acc != 0 &&
             (!e->write_img_exact || (e->write_img_bloom & img_acc) != 0))
            break;
         if (img_wr != 0 &&
             (!e->img_access_exact || (e->access_img_bloom & img_wr) != 0))
            break;
      }
      /* Check transitive VDM dependencies carried by e. */
      bool vdm_ok = true;
      for (uint64_t r = e->vdm_wait; r > checked_vdm; --r) {
         const struct hk_sync_vdm_att *att = render_at(q, r);
         if (!compute_render_frag_disjoint(d, cs, wr, rd, img_wr_exact, img_wr,
                                           img_acc_exact, img_acc, att)) {
            vdm_ok = false;
            break;
         }
         if (r > covered_ta &&
             !compute_render_ta_disjoint(d, cs, wr, img_wr_exact, img_wr, att)) {
            vdm_ok = false;
            break;
         }
      }
      if (!vdm_ok)
         break;
      checked_vdm = MAX2(checked_vdm, e->vdm_wait);
      --c;
   }
   return c;
}

static uint64_t
render_ta(const struct hk_sync_dag *d, struct hk_cmd_buffer *cmd,
          const struct hk_cs *cs, uint16_t kind, unsigned sq,
          uint64_t vtx_img_bloom, uint64_t *sem_floor)
{
   const struct hk_sync_stream *s = &cs->sync;
   struct hk_sync_dep t = recorded_edge(d, cmd, cs, sq, kind, true);
   uint16_t classes = hk_sync_render_ta_kind(kind, hk_sync_image_class(cmd));
   classes |= hk_sync_stream_vtx_gates(s);
   if (s->vtx_exec)
      classes |= HK_SYNC_GFX_FRAG;
   const bool precise = d->q->exact_prior && !d->stale_images &&
                        !s->brl_transition && s->vtx_images;
   const bool filter_render =
      sq == HK_SYNC_VDM && precise &&
      (!s->vtx_img_unsafe || vtx_img_bloom || hk_sync_stream_excl_ok(s) ||
       (!d->type_alias && hk_sync_stream_dim_ok(s)));
   const bool filter_compute =
      sq == HK_SYNC_CDM && precise && (!s->vtx_img_unsafe || vtx_img_bloom) &&
      d->cdm_images != UINT64_MAX && !(d->cdm_images & vtx_img_bloom);
   if (!filter_render && !filter_compute) {
      if (sq == HK_SYNC_VDM)
         hk_sync_dep_merge_prior(&t, s->dep_ta_img_prior, UINT64_MAX);
      else
         t.prior |= s->dep_ta_cdm_img_prior;
      if (s->vtx_images)
         classes |= HK_SYNC_GFX_IMG;
   }
   if (s->brl_transition)
      classes = s->brl_carry;
   const uint64_t v = wait_for(d, s, sq, t, classes, true, sem_floor);
   return filter_render ? ta_render_images(d, s, v, vtx_img_bloom) : v;
}

void
hk_sync_dag_node(struct hk_sync_dag *d, struct hk_cmd_buffer *cmd,
                 struct hk_cs *cs, uint16_t kind, struct hk_sync_resolved *r)
{
   const struct hk_sync_stream *s = &cs->sync;
   const uint16_t carry = hk_sync_stream_carry(s, kind);
   const bool compute = cs->type == HK_CS_CDM;
   uint64_t full[HK_SYNC_NUM_SQ], ta[HK_SYNC_NUM_SQ];
   const uint64_t vtx_img_bloom =
      !compute && s->vtx_images && !s->vtx_exec && d->q->exact_prior &&
            !d->stale_images && !d->stale_memory
         ? hk_sync_resolve_vtx_img_bloom(s)
         : (s->vtx_img_unsafe ? 0 : s->vtx_img_bloom);
   uint64_t sem_full[HK_SYNC_NUM_SQ], sem_ta[HK_SYNC_NUM_SQ];
   uint16_t compute_carry = carry;
   for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
      struct hk_sync_dep edge = recorded_edge(d, cmd, cs, sq, kind, false);
      full[sq] = wait_for(d, s, sq, edge, carry, !compute, &sem_full[sq]);
      if (!compute) {
         ta[sq] = render_ta(d, cmd, cs, kind, sq, vtx_img_bloom, &sem_ta[sq]);
      } else if (sq == HK_SYNC_VDM) {
         const uint16_t chain =
            s->brl_transition ? 0 : hk_sync_chain_kinds(edge.prior);
         compute_carry |= chain;
         ta[sq] = full[sq];
      } else {
         ta[sq] = full[sq];
      }
      if (s->vtx_indirect) {
         full[sq] = MAX2(full[sq], d->indirect[sq]);
         ta[sq] = MAX2(ta[sq], d->indirect[sq]);
      }
      if (compute)
         sem_ta[sq] = sem_full[sq];
   }
   if (!compute) {
      const uint64_t ordinal = d->base[HK_SYNC_VDM] + r->index;
      const unsigned slot = ordinal % HK_SYNC_RECENT_VDM_ATT;
      d->local_vdm[slot].ordinal = ordinal;
      d->local_vdm[slot].cs = cs;
      ta[HK_SYNC_VDM] = ta_rewind_vdm(d, cs, ta[HK_SYNC_VDM], full[HK_SYNC_VDM],
                                      ta[HK_SYNC_CDM], vtx_img_bloom);
      ta[HK_SYNC_CDM] =
         ta_compute_images(d, cs, ta[HK_SYNC_CDM], ta[HK_SYNC_VDM],
                           full[HK_SYNC_CDM], vtx_img_bloom);
   } else {
      compute_edges(d, cmd, cs, kind, compute_carry, &full[HK_SYNC_VDM],
                    &ta[HK_SYNC_VDM], full[HK_SYNC_CDM]);
      full[HK_SYNC_CDM] = rewind_compute_deps(
         d, cs, kind, full[HK_SYNC_CDM], full[HK_SYNC_VDM], ta[HK_SYNC_VDM]);
      ta[HK_SYNC_CDM] = full[HK_SYNC_CDM];
   }

   for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
      uint64_t both = 0;
      if (!compute && d->linear_alias && s->vtx_images) {
         if (cmd->sync.buf_barrier_skipped_gfx_img)
            both = MAX2(both, full[sq]);
         both = MAX2(both, d->linear[sq]);
      }
      if (!compute && d->stale_memory && sq == HK_SYNC_VDM)
         both = MAX2(both, full[sq]);
      u_foreach_bit(hs, hk_sync_heap_slots(s))
         both = MAX2(both, d->heap[hs][sq]);
      full[sq] = MAX2(full[sq], both);
      ta[sq] = MAX2(ta[sq], both);
   }
   if (compute && r->index && d->q->exact_prior && !d->q->serialize &&
       hk_sync_pre_gfx_indirect_rewind_eligible(
          cs, kind, d->stale_memory, d->stale_images, d->linear_alias)) {
      resolve_exact_pre_gfx(d, cs, full, ta);
   }
   for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
      full[sq] = MAX2(full[sq], sem_full[sq]);
      ta[sq] = MAX2(ta[sq], sem_ta[sq]);
      encode(d, sq, full[sq], &r->barrier[sq], &r->prior[sq]);
      encode(d, sq, ta[sq], &r->barrier_ta[sq], &r->prior_ta[sq]);
   }
   r->ta_split = false; /* Set after tile and first-command dependencies. */
   if (compute && r->index && d->q->exact_prior) {
      const uint64_t ord = d->base[HK_SYNC_CDM] + r->index;
      d->local_cdm_cs[ord % HK_SYNC_RECENT_CDM] = cs;
      hk_sync_cdm_record(&d->local_cdm[ord % HK_SYNC_RECENT_CDM], d->q,
                         ord, MAX2(full[HK_SYNC_VDM], ta[HK_SYNC_VDM]),
                         full[HK_SYNC_VDM], full[HK_SYNC_CDM], cs,
                         kind, d->stale_memory || d->stale_images);
   }
}

/* Only use a compute prefix as a witness for completed renders. A nonzero
 * compute dependency is also an input to channel selection and cross-pipe
 * stamp publication. A path through a render cannot replace that contract.
 * Record full render completion only, never a compute packet's TA-only wait. */
static uint64_t
covered(const struct hk_sync_dag_reduction *g, uint64_t through)
{
   unsigned i = g->newest;
   for (unsigned n = 0; n < HK_SYNC_DAG_HISTORY; ++n) {
      const struct hk_sync_dag_proof *p = &g->prefix[i];
      if (p->through <= through)
         return p->covers;
      i = (i + HK_SYNC_DAG_HISTORY - 1) % HK_SYNC_DAG_HISTORY;
   }
   return 0;
}

void
hk_sync_dag_reduce(struct hk_sync_queue *q,
                   const uint64_t base[HK_SYNC_NUM_SQ], const struct hk_cs *cs,
                   uint32_t index, struct hk_sync_resolved *r)
{
   if (hk_cs_uses_rt(cs))
      return;

   struct hk_sync_dag_reduction *g = &q->reduction;
   const unsigned v = HK_SYNC_VDM, c = HK_SYNC_CDM;
   const uint64_t render =
      hk_drm_render_prefix(base[v], r->barrier[v], r->prior[v]);
   if (!render)
      return;

   const uint64_t vertex = r->ta_split
      ? hk_drm_render_prefix(base[v], r->barrier_ta[v], r->prior_ta[v])
      : render;
   if (cs->type == HK_CS_VDM) {
      /* Keep the fragment ring's own prior, including for partial renders.
       * Only the actual tiling prefix can prove that its render dependency
       * is covered. A later compute wait at FRAG proves nothing about TA. */
      if (!q->load_hazard_frag || cs->m5_vertex_tps || !vertex)
         return;
      const uint64_t ta_compute =
         r->ta_split
            ? hk_drm_render_prefix(base[c], r->barrier_ta[c], r->prior_ta[c])
            : hk_drm_render_prefix(base[c], r->barrier[c], r->prior[c]);
      if (ta_compute && vertex <= covered(g, ta_compute)) {
         if (!r->ta_split) {
            r->barrier_ta[c] = r->barrier[c];
            r->prior_ta[c] = r->prior[c];
         }
         r->barrier_ta[v] = DRM_ASAHI_BARRIER_NONE;
         r->prior_ta[v] = 0;
         r->ta_split = true;
      }
      return;
   }

   const uint64_t compute =
      hk_drm_render_prefix(base[c], r->barrier[c], r->prior[c]);
   const uint64_t via = compute ? covered(g, compute) : 0;
   if (render <= via) {
      r->barrier[v] = DRM_ASAHI_BARRIER_NONE;
      r->prior[v] = 0;
      if (vertex <= via) {
         r->barrier_ta[v] = DRM_ASAHI_BARRIER_NONE;
         r->prior_ta[v] = 0;
         r->ta_split = false;
      }
   } else if (render > g->prefix[g->newest].covers) {
      const uint64_t through = base[c] + index;
      assert(through > g->prefix[g->newest].through);
      g->newest = (g->newest + 1) % HK_SYNC_DAG_HISTORY;
      g->prefix[g->newest] = (struct hk_sync_dag_proof){through, render};
   }
}
