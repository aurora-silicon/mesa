/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * Opt-in diagnostic tracer for post-trace compute streams and TLAS root bounds.
 * See hk_diag_post9.h.
 */
#include "hk_diag_post9.h"

#include <assert.h>
#include <ctype.h>
#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <xf86drm.h>

#include "agx_bo.h"
#include "agx_chip.h"
#include "agx_device.h"
#include "drm-uapi/asahi_drm.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_queue.h"
#include "hk_ray_tracing_pipeline.h"
#include "hk_shader.h"
#include "libagx_dgc.h"
#include "libagx_shaders.h"
#include "nir.h"
#include "util/hash_table.h"
#include "util/log.h"
#include "util/macros.h"
#include "util/os_misc.h"
#include "util/os_time.h"
#include "util/simple_mtx.h"
#include "util/u_atomic.h"
#include "util/u_debug.h"
#include "util/u_dynarray.h"
#include "vk_acceleration_structure.h"

#define HK_DIAG_TS_STAMPS       2u
#define HK_DIAG_TS_BO_SIZE      (256u * 1024u)
#define HK_DIAG_TS_RING_RECS    (HK_DIAG_TS_BO_SIZE / (HK_DIAG_TS_STAMPS * sizeof(uint64_t)))
#define HK_DIAG_TLAS_SLOTS      128u
#define HK_DIAG_TLAS_STRIDE     256u
#define HK_DIAG_TLAS_COPY_U32S  48u /* 192 bytes: VA+0x00..0xbf (bounds 0x50..0x67, sel 0xb0) */
#define HK_DIAG_TLAS_MAX_SAMPLES 48u
#define HK_DIAG_MAX_TARGETS     16u
#define HK_DIAG_FINISH_WAIT_NS  (2ll * 1000000000ll)

static_assert(HK_DIAG_TS_RING_RECS <= UINT16_MAX + 1u, "ts slots fit uint16_t");
static_assert(HK_DIAG_TLAS_COPY_U32S * 4u <= HK_DIAG_TLAS_STRIDE, "tlas copy fits slot");

struct hk_diag_post9_rec {
   uint64_t point;
   uint32_t slot;
   uint32_t header_off;
   uint8_t own;        /* bit 0 = start, bit 1 = end */
   uint8_t query;      /* bit 0 = start, bit 1 = end */
   uint32_t cb_idx;
   uint32_t cmd_idx;
   uint32_t dispatches;
   uint32_t flushes;
   uint32_t trace_count;
   bool is_split;
   bool dump_events;
   bool barriers_known;
   uint16_t vdm_barrier;
   uint16_t cdm_barrier;
   uint64_t prior_vdm;
   uint64_t prior_cdm;
   struct hk_diag_post9_event *events;
   uint32_t event_count;
};

struct hk_diag_post9_pending_submit {
   uint64_t seq;
   uint64_t point;
   uint32_t rt_frame;
   uint8_t mode; /* 0=other, 1=unsplit, 2=split */
   int result;
   struct hk_diag_post9_rec *recs;
   uint32_t rec_count;
};

struct hk_diag_post9_submit {
   uint64_t seq;
   uint32_t rt_frame;
   uint8_t mode;
   struct util_dynarray recs; /* struct hk_diag_post9_rec */
};

struct hk_diag_post9_queue {
   uint32_t syncobj;
   struct util_dynarray pending_submits; /* struct hk_diag_post9_pending_submit */
   struct util_dynarray pending_tlas;    /* struct hk_diag_post9_tlas_sample */
};

struct hk_diag_post9 {
   FILE *file;
   bool own_file;
   simple_mtx_t lock;

   uint32_t targets[HK_DIAG_MAX_TARGETS];
   uint32_t target_count;
   uint32_t min_dispatches;
   bool tlas_enabled;
   const char *dump_dir;

   uint32_t rt_frame_seq;
   uint64_t submit_seq;
   uint64_t tlas_build_seq;
   uint32_t tlas_sampled_count;

   struct agx_bo *ts_bo;
   uint32_t ts_handle;
   uint64_t *ts_map;
   bool compute_end_copies;
   uint16_t ts_free_slots[HK_DIAG_TS_RING_RECS];
   uint32_t ts_free_head, ts_free_count;

   struct agx_bo *tlas_bo;
   uint8_t *tlas_map;
   uint16_t tlas_free_slots[HK_DIAG_TLAS_SLOTS];
   uint32_t tlas_free_head, tlas_free_count;

   struct util_dynarray queues; /* struct hk_diag_post9_queue */

   uint32_t dumped_hashes[1024];
   uint32_t dumped_count;
};

static void
hk_diag_sanitize_name(char dst[48], const char *src)
{
   if (!src || !*src) {
      dst[0] = '-';
      dst[1] = '\0';
      return;
   }
   size_t out = 0;
   for (size_t i = 0; src[i] && out + 1 < 48; ++i) {
      unsigned char c = (unsigned char)src[i];
      if (isalnum(c) || c == '_' || c == '-' || c == '.' || c == ':' || c == '/')
         dst[out++] = (char)c;
      else
         dst[out++] = '_';
   }
   if (!out)
      dst[out++] = '-';
   dst[out] = '\0';
}

static uint32_t
hk_diag_shader_hash(const struct hk_shader *s)
{
   if (!s)
      return 0;
   if (s->anatomy_hash_valid)
      return s->anatomy_hash;
   return (s->code_ptr && s->code_size)
             ? _mesa_hash_data(s->code_ptr, s->code_size)
             : 0;
}

static bool
hk_diag_is_split_target(const struct hk_diag_post9 *diag, uint32_t rt_frame)
{
   for (uint32_t i = 0; i < diag->target_count; ++i) {
      if (diag->targets[i] == rt_frame)
         return true;
   }
   return false;
}

static bool
hk_diag_is_unsplit_target(const struct hk_diag_post9 *diag, uint32_t rt_frame)
{
   for (uint32_t i = 0; i < diag->target_count; ++i) {
      if (diag->targets[i] > 1 && diag->targets[i] - 1 == rt_frame)
         return true;
   }
   return false;
}

static bool
hk_diag_near_any_target(const struct hk_diag_post9 *diag, uint32_t rt_frame)
{
   for (uint32_t i = 0; i < diag->target_count; ++i) {
      uint32_t t = diag->targets[i];
      if (rt_frame + 1u >= t && rt_frame <= t + 1u)
         return true;
   }
   return false;
}

static void
hk_diag_dump_shader_bin(struct hk_diag_post9 *diag, uint32_t hash,
                        const struct hk_shader *s)
{
   if (!diag->dump_dir || !s || !s->code_ptr || !s->code_size || !hash)
      return;

   simple_mtx_lock(&diag->lock);
   bool dump = diag->dumped_count < ARRAY_SIZE(diag->dumped_hashes);
   for (uint32_t i = 0; dump && i < diag->dumped_count; ++i)
      dump = diag->dumped_hashes[i] != hash;
   if (dump)
      diag->dumped_hashes[diag->dumped_count++] = hash;
   simple_mtx_unlock(&diag->lock);
   if (!dump)
      return;

   char path[512];
   snprintf(path, sizeof(path), "%s/cs-%08x.bin", diag->dump_dir, hash);
   if (access(path, F_OK) == 0)
      return;
   FILE *f = fopen(path, "wb");
   if (f) {
      fwrite(s->code_ptr, 1, s->code_size, f);
      fclose(f);
   }
}

void
hk_diag_post9_note_shader_nir(struct hk_device *dev, struct hk_shader *shader,
                              struct nir_shader *nir, unsigned stage)
{
   struct hk_diag_post9 *diag = dev->diag_post9;
   if (!diag || !shader || !nir)
      return;

   const char *nm = (nir->info.name && *nir->info.name) ? nir->info.name
                    : (nir->info.label && *nir->info.label) ? nir->info.label
                                                            : NULL;
   hk_diag_sanitize_name(shader->diag_name, nm);

   if (!diag->dump_dir || stage != MESA_SHADER_COMPUTE || !shader->code_ptr ||
       !shader->code_size)
      return;

   const uint32_t hash = _mesa_hash_data(shader->code_ptr, shader->code_size);
   char path[512];
   snprintf(path, sizeof(path), "%s/cs-%08x.nir", diag->dump_dir, hash);
   if (access(path, F_OK) == 0)
      return;
   FILE *f = fopen(path, "w");
   if (f) {
      nir_print_shader(nir, f);
      fclose(f);
   }
}

static struct hk_diag_post9_queue *
hk_diag_get_queue(struct hk_diag_post9 *diag, uint32_t syncobj)
{
   util_dynarray_foreach(&diag->queues, struct hk_diag_post9_queue, q) {
      if (q->syncobj == syncobj)
         return q;
   }
   struct hk_diag_post9_queue q = {.syncobj = syncobj};
   util_dynarray_init(&q.pending_submits, NULL);
   util_dynarray_init(&q.pending_tlas, NULL);
   util_dynarray_append(&diag->queues, q);
   return util_dynarray_top_ptr(&diag->queues, struct hk_diag_post9_queue);
}

static bool
hk_diag_alloc_ts_slot_locked(struct hk_diag_post9 *diag, uint32_t *slot)
{
   if (!diag->ts_free_count)
      return false;
   *slot = diag->ts_free_slots[diag->ts_free_head];
   diag->ts_free_head = (diag->ts_free_head + 1u) % HK_DIAG_TS_RING_RECS;
   diag->ts_free_count--;
   memset(&diag->ts_map[*slot * HK_DIAG_TS_STAMPS], 0,
          HK_DIAG_TS_STAMPS * sizeof(uint64_t));
   return true;
}

static void
hk_diag_free_ts_slot_locked(struct hk_diag_post9 *diag, uint32_t slot)
{
   if (slot == UINT32_MAX)
      return;
   assert(diag->ts_free_count < HK_DIAG_TS_RING_RECS);
   diag->ts_free_slots[(diag->ts_free_head + diag->ts_free_count++) %
                       HK_DIAG_TS_RING_RECS] = (uint16_t)slot;
}

static bool
hk_diag_alloc_tlas_slot_locked(struct hk_diag_post9 *diag, uint32_t *slot)
{
   if (!diag->tlas_free_count)
      return false;
   *slot = diag->tlas_free_slots[diag->tlas_free_head];
   diag->tlas_free_head = (diag->tlas_free_head + 1u) % HK_DIAG_TLAS_SLOTS;
   diag->tlas_free_count--;
   memset(diag->tlas_map + (*slot) * HK_DIAG_TLAS_STRIDE, 0, HK_DIAG_TLAS_STRIDE);
   return true;
}

static void
hk_diag_free_tlas_slot_locked(struct hk_diag_post9 *diag, uint32_t slot)
{
   if (slot == UINT32_MAX)
      return;
   assert(diag->tlas_free_count < HK_DIAG_TLAS_SLOTS);
   diag->tlas_free_slots[(diag->tlas_free_head + diag->tlas_free_count++) %
                         HK_DIAG_TLAS_SLOTS] = (uint16_t)slot;
}

static inline uint64_t
hk_diag_ts_ns(struct hk_device *dev, uint64_t stamp)
{
   return stamp ? agx_gpu_timestamp_to_ns(&dev->dev, stamp) : 0;
}

static const char *
hk_diag_evt_kind_str(uint8_t kind)
{
   switch (kind) {
   case HK_DIAG_EVT_CS:        return "CS";
   case HK_DIAG_EVT_META:      return "META";
   case HK_DIAG_EVT_RT_SINGLE: return "RT1";
   case HK_DIAG_EVT_RT_SELECT: return "RTSEL";
   case HK_DIAG_EVT_PRECOMP:   return "PRE";
   default:                    return "?";
   }
}

static void
hk_diag_emit_event(FILE *f, uint32_t idx, const struct hk_diag_post9_event *e)
{
   fprintf(f,
           "  D[%u] kind=%s hash=%08x name=%s",
           idx, hk_diag_evt_kind_str(e->kind), e->shader_hash,
           e->name[0] ? e->name : "-");
   if (e->kind == HK_DIAG_EVT_PRECOMP)
      fprintf(f, " pre=%u", e->extra_id);
   else if (e->kind == HK_DIAG_EVT_RT_SELECT)
      fprintf(f, " rtk=%u", e->extra_id);
   fprintf(f,
           " g=%ux%ux%u l=%ux%ux%u thr=%" PRIu64 " ind=%u"
           " st=i%u:g%u:t%u:sp%u:sc%u:fl%02x"
           " elide=%u stail=%u"
           " bar=%u(m%u,b%u,i%u) br=0x%x"
           " stg=0x%" PRIx64 "->0x%" PRIx64
           " acc=0x%" PRIx64 "->0x%" PRIx64
           " fl=%u(m%u) flr=0x%x"
           " b_d=0x%" PRIx64 " b_p=0x%" PRIx64
           " b_b=0x%" PRIx64 " b_a=0x%" PRIx64 " b_w=0x%" PRIx64 "\n",
           e->gx, e->gy, e->gz, e->lx, e->ly, e->lz, e->total_threads,
           e->indirect_mode, e->instrs, e->gprs, e->occ_threads, e->spills,
           e->scratch, e->flags, e->pre.elide_prev ? 1u : 0u,
           e->pre.strong_tail ? 1u : 0u, e->pre.bar_count, e->pre.bar_mem,
           e->pre.bar_buf, e->pre.bar_img, e->pre.bar_branch_mask,
           e->pre.bar_src_stage, e->pre.bar_dst_stage, e->pre.bar_src_access,
           e->pre.bar_dst_access, e->pre.flushes_emitted, e->pre.flushes_mem,
           e->pre.flush_reason_mask, e->pre.dirty_bloom, e->pre.pending_bloom,
           e->pre.bar_img_bloom, e->pre.access_bloom, e->pre.write_bloom);
}

struct hk_diag_top_item {
   uint32_t rec_idx;
   uint32_t hash;
   uint8_t kind;
   uint16_t extra_id;
   double excl_us;
   char name[48];
};

static void
hk_diag_emit_submit_locked(struct hk_diag_post9 *diag, struct hk_device *dev,
                           uint32_t syncobj,
                           const struct hk_diag_post9_pending_submit *ps,
                           bool complete)
{
   static const char *const mode_str[3] = {"OTHER", "UNSPLIT", "SPLIT"};
   fprintf(diag->file,
           "S s=%" PRIu64 " q=%u pt=%" PRIu64 " rtf=%u mode=%s recs=%u result=%d%s\n",
           ps->seq, syncobj, ps->point, ps->rt_frame,
           mode_str[ps->mode < 3 ? ps->mode : 0], ps->rec_count, ps->result,
           complete ? "" : " (incomplete)");

   uint64_t prev_end_ns = 0;
   uint32_t prev_cmd_idx = UINT32_MAX;

   /* Interval & post-trace-9 summary accumulators for RT submits */
   uint32_t seen_traces = 0;
   uint32_t total_traces = 0;
   for (uint32_t r = 0; r < ps->rec_count; ++r)
      total_traces += ps->recs[r].trace_count;

   uint64_t rt1_end_ns = 0;
   uint64_t last_trace_end_ns = 0;
   uint64_t last_post9_end_ns = 0;
   uint32_t post9_dispatches = 0;
   uint32_t post9_flushes = 0;
   double post9_excl_sum_us = 0.0;
   struct hk_diag_top_item top[12];
   uint32_t top_n = 0;

   for (uint32_t r = 0; r < ps->rec_count; ++r) {
      const struct hk_diag_post9_rec *rec = &ps->recs[r];
      uint64_t t0 = 0, t1 = 0;
      if (rec->slot != UINT32_MAX) {
         if (rec->own & BITFIELD_BIT(0))
            t0 = hk_diag_ts_ns(dev, diag->ts_map[rec->slot * HK_DIAG_TS_STAMPS + 0]);
         if (rec->own & BITFIELD_BIT(1))
            t1 = hk_diag_ts_ns(dev, diag->ts_map[rec->slot * HK_DIAG_TS_STAMPS + 1]);
      }

      const bool adj = (prev_cmd_idx != UINT32_MAX &&
                        rec->cmd_idx == prev_cmd_idx + 1u);
      const bool have_excl = (t1 && prev_end_ns && t1 >= prev_end_ns);
      const double excl_us = have_excl ? (t1 - prev_end_ns) / 1000.0 : -1.0;
      const double dur_us = (t0 && t1 && t1 >= t0) ? (t1 - t0) / 1000.0 : -1.0;

      fprintf(diag->file,
              "C s=%" PRIu64 " cb=%u i=%u adj=%u dispatches=%u flushes=%u "
              "rt_traces=%u split=%u evts=%u",
              ps->seq, rec->cb_idx, rec->cmd_idx, adj ? 1u : 0u,
              rec->dispatches, rec->flushes, rec->trace_count,
              rec->is_split ? 1u : 0u, rec->event_count);
      if (rec->barriers_known) {
         fprintf(diag->file, " bar=");
         if (rec->vdm_barrier == DRM_ASAHI_BARRIER_NONE)
            fputs("v-", diag->file);
         else
            fprintf(diag->file, "v%u", rec->vdm_barrier);
         if (rec->cdm_barrier == DRM_ASAHI_BARRIER_NONE)
            fputs(",c-", diag->file);
         else
            fprintf(diag->file, ",c%u", rec->cdm_barrier);
         if (rec->prior_vdm || rec->prior_cdm)
            fprintf(diag->file, " prior=v%" PRIu64 ",c%" PRIu64,
                    rec->prior_vdm, rec->prior_cdm);
      }
      fprintf(diag->file, " ts=%c%c ts_ns=%" PRIu64 ",%" PRIu64,
              (rec->own & 1u) ? 'p' : (rec->query & 1u) ? 'q' : '-',
              (rec->own & rec->query & 2u) ? 'E'
                 : (rec->own & 2u)         ? 'p'
                 : (rec->query & 2u)       ? 'q'
                                           : '-',
              t0, t1);
      if (dur_us >= 0.0)
         fprintf(diag->file, " dur_us=%.2f", dur_us);
      if (have_excl)
         fprintf(diag->file, " excl_us=%.2f", excl_us);
      fputc('\n', diag->file);

      if (rec->dump_events && rec->event_count) {
         for (uint32_t e = 0; e < rec->event_count; ++e)
            hk_diag_emit_event(diag->file, e, &rec->events[e]);
      }

      /* Track RT1 -> trace N -> post-trace-N interval metrics */
      const uint32_t traces_before = seen_traces;
      seen_traces += rec->trace_count;
      if (traces_before == 0 && seen_traces >= 1 && t1)
         rt1_end_ns = t1;
      if (rec->trace_count > 0 && seen_traces == total_traces && t1)
         last_trace_end_ns = t1;
      if (ps->mode == 1 && total_traces > 0 && seen_traces == total_traces) {
         if (rec->trace_count > 0) {
            post9_dispatches = rec->dispatches;
            post9_flushes = rec->flushes;
         } else if (adj) {
            if (t1)
               last_post9_end_ns = t1;
            post9_dispatches += rec->dispatches;
            post9_flushes += rec->flushes;
         }
      }
      if (ps->mode == 2 && total_traces > 0 && seen_traces == total_traces &&
          rec->trace_count == 0 && rec->is_split) {
         if (t1)
            last_post9_end_ns = t1;
         post9_dispatches += rec->dispatches;
         post9_flushes += rec->flushes;
         if (have_excl && adj) {
            post9_excl_sum_us += excl_us;
            struct hk_diag_top_item it = {
               .rec_idx = rec->cmd_idx,
               .excl_us = excl_us,
            };
            if (rec->event_count) {
               it.hash = rec->events[0].shader_hash;
               it.kind = rec->events[0].kind;
               it.extra_id = rec->events[0].extra_id;
               memcpy(it.name, rec->events[0].name, sizeof(it.name));
            }
            /* Insertion sort descending into top[12] */
            uint32_t pos = top_n;
            if (pos < ARRAY_SIZE(top))
               top_n++;
            else if (excl_us <= top[ARRAY_SIZE(top) - 1].excl_us)
               pos = ARRAY_SIZE(top);
            else
               pos = ARRAY_SIZE(top) - 1;
            if (pos < ARRAY_SIZE(top)) {
               while (pos > 0 && top[pos - 1].excl_us < excl_us) {
                  top[pos] = top[pos - 1];
                  pos--;
               }
               top[pos] = it;
            }
         }
      }

      prev_end_ns = t1;
      prev_cmd_idx = rec->cmd_idx;
   }

   if (ps->mode == 1 || ps->mode == 2) {
      const double rt_span_us =
         (rt1_end_ns && last_post9_end_ns && last_post9_end_ns >= rt1_end_ns)
            ? (last_post9_end_ns - rt1_end_ns) / 1000.0
         : (rt1_end_ns && last_trace_end_ns && last_trace_end_ns >= rt1_end_ns)
            ? (last_trace_end_ns - rt1_end_ns) / 1000.0
            : -1.0;
      const double traces_span_us =
         (rt1_end_ns && last_trace_end_ns && last_trace_end_ns >= rt1_end_ns)
            ? (last_trace_end_ns - rt1_end_ns) / 1000.0
            : -1.0;
      const double post_span_us =
         (last_trace_end_ns && last_post9_end_ns &&
          last_post9_end_ns >= last_trace_end_ns)
            ? (last_post9_end_ns - last_trace_end_ns) / 1000.0
            : -1.0;
      fprintf(diag->file,
              "SUMMARY s=%" PRIu64 " rtf=%u mode=%s total_traces=%u "
              "rt_span_us=%.2f traces2_N_us=%.2f post_span_us=%.2f "
              "post_excl_sum_us=%.2f post_dispatches=%u post_flushes=%u",
              ps->seq, ps->rt_frame, mode_str[ps->mode], total_traces,
              rt_span_us, traces_span_us, post_span_us, post9_excl_sum_us,
              post9_dispatches, post9_flushes);
      for (uint32_t k = 0; k < top_n; ++k) {
         fprintf(diag->file, " top%u=i%u:%s:%08x:%.1fus",
                 k + 1u, top[k].rec_idx, hk_diag_evt_kind_str(top[k].kind),
                 top[k].hash, top[k].excl_us);
      }
      fputc('\n', diag->file);
   }
}

static void
hk_diag_emit_tlas_locked(struct hk_diag_post9 *diag,
                         const struct hk_diag_post9_tlas_sample *t,
                         bool complete)
{
   const uint32_t *u32 =
      (const uint32_t *)(diag->tlas_map + t->slot * HK_DIAG_TLAS_STRIDE);
   float b[6];
   memcpy(b, &u32[20], sizeof(b)); /* byte offset 0x50..0x67 */

   bool nan_inf = false;
   float max_abs = 0.0f;
   for (unsigned i = 0; i < 6; ++i) {
      if (!isfinite(b[i]))
         nan_inf = true;
      else if (fabsf(b[i]) > max_abs)
         max_abs = fabsf(b[i]);
   }
   const float ex = b[3] - b[0];
   const float ey = b[4] - b[1];
   const float ez = b[5] - b[2];
   const float max_ext =
      nan_inf ? 0.0f : fmaxf(fabsf(ex), fmaxf(fabsf(ey), fabsf(ez)));
   const uint64_t hdr0 = (uint64_t)u32[0] | ((uint64_t)u32[1] << 32);
   const uint64_t hdr1 = (uint64_t)u32[2] | ((uint64_t)u32[3] << 32);
   const uint32_t sel_b0 = u32[44]; /* byte offset 0xb0 */
   const uint32_t sel_b4 = u32[45]; /* byte offset 0xb4 */

   char fstr[32];
   snprintf(fstr, sizeof(fstr), "%s%s%s%s%s",
            (t->build_flags & VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR) ? "AU|" : "",
            (t->build_flags & VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR) ? "AC|" : "",
            (t->build_flags & VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR) ? "FT|" : "",
            (t->build_flags & VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR) ? "FB|" : "",
            (t->build_flags & VK_BUILD_ACCELERATION_STRUCTURE_LOW_MEMORY_BIT_KHR) ? "LM|" : "");
   size_t flen = strlen(fstr);
   if (flen > 0 && fstr[flen - 1] == '|')
      fstr[flen - 1] = '\0';

   fprintf(diag->file,
           "TLAS seq=%" PRIu64 " rtf=%u mode=%s ind=%u inst=%u flags=0x%x(%s) "
           "va=0x%" PRIx64 " sz=%" PRIu64
           " aabb_lo=(%.4f,%.4f,%.4f) aabb_hi=(%.4f,%.4f,%.4f)"
           " ext=(%.4f,%.4f,%.4f) max_abs=%.4f max_ext=%.4f nan_inf=%u"
           " raw50=%08x,%08x,%08x,%08x,%08x,%08x"
           " sel_b0=0x%08x,0x%08x hdr0=0x%" PRIx64 ",0x%" PRIx64 "%s\n",
           t->tlas_seq, t->rt_frame,
           t->mode == VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR ? "UPDATE" : "BUILD",
           t->indirect, t->instances, t->build_flags, fstr[0] ? fstr : "-",
           t->dst_va, t->dst_size,
           b[0], b[1], b[2], b[3], b[4], b[5],
           ex, ey, ez, max_abs, max_ext, nan_inf ? 1u : 0u,
           u32[20], u32[21], u32[22], u32[23], u32[24], u32[25],
           sel_b0, sel_b4, hdr0, hdr1,
           complete ? "" : " (incomplete)");
}

static bool
hk_diag_flush_queue_locked(struct hk_diag_post9 *diag, struct hk_device *dev,
                           struct hk_diag_post9_queue *q, bool wait)
{
   bool any = false;
   uint64_t value = 0;
   bool queried = false;

   /* Flush retired compute submits */
   {
      const unsigned n = util_dynarray_num_elements(
         &q->pending_submits, struct hk_diag_post9_pending_submit);
      struct hk_diag_post9_pending_submit *arr = q->pending_submits.data;
      unsigned done = 0;
      for (; done < n; ++done) {
         struct hk_diag_post9_pending_submit *ps = &arr[done];
         if (ps->point > 0 && (!queried || value < ps->point)) {
            uint32_t syncobj = q->syncobj;
            if (wait) {
               uint64_t pt = ps->point;
               drmSyncobjTimelineWait(dev->dev.fd, &syncobj, &pt, 1,
                                      os_time_get_nano() + HK_DIAG_FINISH_WAIT_NS,
                                      0, NULL);
            }
            if (drmSyncobjQuery(dev->dev.fd, &syncobj, &value, 1))
               value = 0;
            queried = true;
         }
         const bool complete = (ps->point == 0) || (value >= ps->point);
         if (!complete && !wait)
            break;

         hk_diag_emit_submit_locked(diag, dev, q->syncobj, ps, complete);
         for (uint32_t r = 0; r < ps->rec_count; ++r) {
            hk_diag_free_ts_slot_locked(diag, ps->recs[r].slot);
            free(ps->recs[r].events);
         }
         free(ps->recs);
         any = true;
      }
      if (done) {
         memmove(arr, arr + done, (n - done) * sizeof(*arr));
         q->pending_submits.size -= done * sizeof(*arr);
      }
   }

   /* Flush retired TLAS readbacks */
   {
      const unsigned n = util_dynarray_num_elements(
         &q->pending_tlas, struct hk_diag_post9_tlas_sample);
      struct hk_diag_post9_tlas_sample *arr = q->pending_tlas.data;
      unsigned done = 0;
      for (; done < n; ++done) {
         struct hk_diag_post9_tlas_sample *t = &arr[done];
         if (t->point > 0 && (!queried || value < t->point)) {
            uint32_t syncobj = q->syncobj;
            if (wait) {
               uint64_t pt = t->point;
               drmSyncobjTimelineWait(dev->dev.fd, &syncobj, &pt, 1,
                                      os_time_get_nano() + HK_DIAG_FINISH_WAIT_NS,
                                      0, NULL);
            }
            if (drmSyncobjQuery(dev->dev.fd, &syncobj, &value, 1))
               value = 0;
            queried = true;
         }
         const bool complete = (t->point == 0) || (value >= t->point);
         if (!complete && !wait)
            break;

         hk_diag_emit_tlas_locked(diag, t, complete);
         hk_diag_free_tlas_slot_locked(diag, t->slot);
         any = true;
      }
      if (done) {
         memmove(arr, arr + done, (n - done) * sizeof(*arr));
         q->pending_tlas.size -= done * sizeof(*arr);
      }
   }

   return any;
}

static void
hk_diag_flush_locked(struct hk_diag_post9 *diag, struct hk_device *dev,
                     bool wait)
{
   bool any = false;
   util_dynarray_foreach(&diag->queues, struct hk_diag_post9_queue, q)
      any |= hk_diag_flush_queue_locked(diag, dev, q, wait);
   if (any)
      fflush(diag->file);
}

static void
hk_diag_parse_targets(struct hk_diag_post9 *diag, const char *csv)
{
   if (!csv || !*csv) {
      const uint32_t defaults[] = {120, 180, 360, 660};
      for (uint32_t i = 0; i < ARRAY_SIZE(defaults); ++i)
         diag->targets[diag->target_count++] = defaults[i];
      return;
   }
   const char *p = csv;
   while (*p && diag->target_count < HK_DIAG_MAX_TARGETS) {
      while (*p == ',' || *p == ' ' || *p == '\t')
         ++p;
      if (!*p)
         break;
      char *end = NULL;
      unsigned long v = strtoul(p, &end, 10);
      if (end == p)
         break;
      if (v >= 2 && v <= UINT32_MAX)
         diag->targets[diag->target_count++] = (uint32_t)v;
      p = end;
   }
}

void
hk_diag_post9_init(struct hk_device *dev)
{
   dev->diag_post9 = NULL;
   const char *path = os_get_option("HK_DIAG_POST9");
   if (!path || !*path)
      return;

   struct hk_diag_post9 *diag = calloc(1, sizeof(*diag));
   if (!diag)
      return;

   hk_diag_parse_targets(diag, os_get_option("HK_DIAG_POST9_FRAMES"));
   int64_t min_d = debug_get_num_option("HK_DIAG_POST9_MIN_DISPATCHES", 20);
   diag->min_dispatches = min_d > 0 ? (uint32_t)min_d : 20u;
   diag->tlas_enabled = debug_get_bool_option("HK_DIAG_POST9_TLAS", true);
   diag->dump_dir = os_get_option("HK_DIAG_POST9_DUMP");
   if (diag->dump_dir && !*diag->dump_dir)
      diag->dump_dir = NULL;
   diag->compute_end_copies =
      (dev->dev.params.features & DRM_ASAHI_FEATURE_COMPUTE_TIMESTAMP_COPIES) != 0;

   if (!strcmp(path, "-") || !strcmp(path, "stderr")) {
      diag->file = stderr;
   } else {
      diag->file = fopen(path, "a");
      diag->own_file = true;
   }
   if (!diag->file) {
      mesa_logw("HK_DIAG_POST9: cannot open %s: %s", path, strerror(errno));
      free(diag);
      return;
   }

   diag->ts_bo = agx_bo_create(&dev->dev, HK_DIAG_TS_BO_SIZE, 0,
                               AGX_BO_WRITEBACK | AGX_BO_SHARED,
                               "diag_post9 timestamps");
   if (diag->ts_bo)
      diag->ts_map = agx_bo_map(diag->ts_bo);
   if (!diag->ts_map ||
       agx_bind_timestamps(&dev->dev, diag->ts_bo, &diag->ts_handle) ||
       !diag->ts_handle) {
      mesa_logw("HK_DIAG_POST9: timestamp buffer setup failed; disabled");
      if (diag->ts_bo)
         agx_bo_unreference(&dev->dev, diag->ts_bo);
      if (diag->own_file)
         fclose(diag->file);
      free(diag);
      return;
   }
   memset(diag->ts_map, 0, HK_DIAG_TS_BO_SIZE);
   for (uint32_t i = 0; i < HK_DIAG_TS_RING_RECS; ++i)
      diag->ts_free_slots[i] = (uint16_t)i;
   diag->ts_free_count = HK_DIAG_TS_RING_RECS;

   if (diag->tlas_enabled) {
      diag->tlas_bo = agx_bo_create(&dev->dev,
                                    HK_DIAG_TLAS_SLOTS * HK_DIAG_TLAS_STRIDE, 0,
                                    AGX_BO_WRITEBACK,
                                    "diag_post9 tlas readback");
      if (diag->tlas_bo)
         diag->tlas_map = agx_bo_map(diag->tlas_bo);
      if (!diag->tlas_map) {
         mesa_logw("HK_DIAG_POST9: tlas readback BO setup failed; disabling TLAS probe");
         if (diag->tlas_bo) {
            agx_bo_unreference(&dev->dev, diag->tlas_bo);
            diag->tlas_bo = NULL;
         }
         diag->tlas_enabled = false;
      } else {
         memset(diag->tlas_map, 0, HK_DIAG_TLAS_SLOTS * HK_DIAG_TLAS_STRIDE);
         for (uint32_t i = 0; i < HK_DIAG_TLAS_SLOTS; ++i)
            diag->tlas_free_slots[i] = (uint16_t)i;
         diag->tlas_free_count = HK_DIAG_TLAS_SLOTS;
      }
   }

   simple_mtx_init(&diag->lock, mtx_plain);
   util_dynarray_init(&diag->queues, NULL);

   fprintf(diag->file,
           "# hk diag_post9 pid=%d chip=%s(0x%x) ts_hz=%" PRIu64
           " min_dispatches=%u tlas=%u end_copies=%u targets=",
           (int)getpid(), agx_chip_name(dev->dev.chip), dev->dev.chip,
           (uint64_t)dev->dev.params.command_timestamp_frequency_hz,
           diag->min_dispatches, diag->tlas_enabled ? 1u : 0u,
           diag->compute_end_copies ? 1u : 0u);
   for (uint32_t i = 0; i < diag->target_count; ++i)
      fprintf(diag->file, "%s%u", i ? "," : "", diag->targets[i]);
   fputc('\n', diag->file);
   fprintf(diag->file,
           "# br bits: 0=defer_att 1=xfer_wk 2=xfer_fl 3=wk_nofl 4=wk_ssbo "
           "5=wk_optimg 6=wk_bufimg 7=xfer_def 8=coh_xfer 9=ord_mem 10=def_gfx "
           "11=noncdm 12=immed_fl 13=immed_mem 14=immed_img 15=immed_noneed "
           "16=ro 17=exec 18=ssbo_ok 19=alias 20=optalias 21=unfl_av 22=ind_rd "
           "23=mem_rd 24=lay_chg 25=undef 26=vis_fail 27=lay_fail 28=ssbo_fail 29=had_cs\n");
   fprintf(diag->file,
           "# flr bits: 0=rob 1=indvdm 2=dgc 3=pregfx 4=att 5=xfer 6=memrd "
           "7=imgwr 8=bloomhit 9=metablk 10=img_nf 11=ssbo_end 12=ssbo_img "
           "13=c_ind 14=c_xfer 15=c_imgwr 16=c_sh_ssbo 17=c_igfx 18=c_indgrp "
           "19=memscope 20=p_img 21=p_ssbo 22=p_xfer 23=p_memrd 24=descbuf "
           "25=linalias 26=acc_all 27=wr_all 28=pnd_all 29=drt_all 30=precomp\n");
   fprintf(diag->file,
           "# st flags: bit0=rq bit1=w_img bit2=r_img bit3=w_texel bit4=r_texel "
           "bit5=atomics bit6=loops; ind: 0=dir 1=ind_grp 2=ind_hlp 3=ind_loc 4=batch\n");
   fflush(diag->file);

   dev->diag_post9 = diag;
}

void
hk_diag_post9_finish(struct hk_device *dev)
{
   struct hk_diag_post9 *diag = dev->diag_post9;
   if (!diag)
      return;
   dev->diag_post9 = NULL;

   simple_mtx_lock(&diag->lock);
   hk_diag_flush_locked(diag, dev, true);
   util_dynarray_foreach(&diag->queues, struct hk_diag_post9_queue, q) {
      util_dynarray_fini(&q->pending_submits);
      util_dynarray_fini(&q->pending_tlas);
   }
   fprintf(diag->file,
           "# hk diag_post9 end rt_frames=%u tlas_builds=%" PRIu64
           " tlas_sampled=%u\n",
           p_atomic_read(&diag->rt_frame_seq),
           p_atomic_read(&diag->tlas_build_seq),
           p_atomic_read(&diag->tlas_sampled_count));
   fflush(diag->file);
   simple_mtx_unlock(&diag->lock);

   if (dev->dev.ops.bo_unbind_object)
      dev->dev.ops.bo_unbind_object(&dev->dev, diag->ts_handle);
   agx_bo_unreference(&dev->dev, diag->ts_bo);
   if (diag->tlas_bo)
      agx_bo_unreference(&dev->dev, diag->tlas_bo);
   util_dynarray_fini(&diag->queues);
   simple_mtx_destroy(&diag->lock);
   if (diag->own_file)
      fclose(diag->file);
   free(diag);
}

static void
hk_diag_release_cmd_tlas_slots(struct hk_cmd_buffer *cmd)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_diag_post9 *diag = dev->diag_post9;
   if (diag && cmd->diag_post9.tlas_samples.size) {
      simple_mtx_lock(&diag->lock);
      util_dynarray_foreach(&cmd->diag_post9.tlas_samples,
                            struct hk_diag_post9_tlas_sample, t)
         hk_diag_free_tlas_slot_locked(diag, t->slot);
      simple_mtx_unlock(&diag->lock);
   }
   util_dynarray_clear(&cmd->diag_post9.tlas_samples);
}

void
hk_diag_post9_cmd_begin(struct hk_cmd_buffer *cmd)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_diag_post9 *diag = dev->diag_post9;
   if (likely(!diag))
      return;

   const uint32_t cur_rtf = p_atomic_read(&diag->rt_frame_seq);
   if (hk_diag_is_unsplit_target(diag, cur_rtf) ||
       hk_diag_is_split_target(diag, cur_rtf) ||
       hk_diag_is_unsplit_target(diag, cur_rtf + 1u) ||
       hk_diag_is_split_target(diag, cur_rtf + 1u)) {
      cmd->diag_post9.sample_other_cs = true;
      cmd->diag_post9.active = true;
      cmd->diag_post9.rt_frame = cur_rtf;
   }
}

void
hk_diag_post9_cmd_reset(struct hk_cmd_buffer *cmd)
{
   hk_diag_release_cmd_tlas_slots(cmd);
   struct util_dynarray saved = cmd->diag_post9.tlas_samples;
   memset(&cmd->diag_post9, 0, sizeof(cmd->diag_post9));
   cmd->diag_post9.tlas_samples = saved;
}

void
hk_diag_post9_cmd_destroy(struct hk_cmd_buffer *cmd)
{
   hk_diag_release_cmd_tlas_slots(cmd);
   util_dynarray_fini(&cmd->diag_post9.tlas_samples);
}

static void
hk_diag_split_now(struct hk_cmd_buffer *cmd)
{
   if (cmd->sync.in_pass || cmd->sync.pin_cs)
      return;
   struct hk_cs *prev = cmd->current_cs.cs;
   if (!prev || prev->stats.cmds == 0) {
      cmd->diag_post9.mark_next_nomerge = true;
      return;
   }
   if (prev->pending_indirect.size)
      hk_flush_pending_indirect(cmd, prev);
   prev->diag_no_merge = true;
   const bool saved_active = cmd->diag_post9.active;
   cmd->diag_post9.active = false;
   hk_cmd_buffer_end_compute(cmd);
   cmd->diag_post9.active = saved_active;
   if (!vk_command_buffer_has_error(&cmd->vk))
      cmd->diag_post9.pending_dep_prev = prev;
}

void
hk_diag_post9_begin_trace_rays(struct hk_cmd_buffer *cmd)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_diag_post9 *diag = dev->diag_post9;
   if (likely(!diag))
      return;

   if (!cmd->diag_post9.rt_frame_claimed) {
      cmd->diag_post9.rt_frame_claimed = true;
      const uint32_t rtf = p_atomic_inc_return(&diag->rt_frame_seq);
      cmd->diag_post9.rt_frame = rtf;
      if (hk_diag_is_unsplit_target(diag, rtf)) {
         cmd->diag_post9.sample_unsplit = true;
         cmd->diag_post9.active = true;
      } else if (hk_diag_is_split_target(diag, rtf)) {
         cmd->diag_post9.sample_split = true;
         cmd->diag_post9.split_active = true;
         cmd->diag_post9.active = true;
      } else {
         cmd->diag_post9.sample_other_cs = false;
         cmd->diag_post9.active = false;
      }
   }

   cmd->diag_post9.trace_count++;
   if (cmd->diag_post9.split_active && !cmd->diag_post9.in_atomic)
      hk_diag_split_now(cmd);
   cmd->diag_post9.in_atomic = true;
}

void
hk_diag_post9_end_trace_rays(struct hk_cmd_buffer *cmd)
{
   if (unlikely(cmd->diag_post9.in_atomic))
      cmd->diag_post9.in_atomic = false;
}

void
hk_diag_post9_maybe_split_before_dispatch(struct hk_cmd_buffer *cmd)
{
   if (unlikely(cmd->diag_post9.split_active && !cmd->diag_post9.in_atomic))
      hk_diag_split_now(cmd);
}

void
hk_diag_post9_note_barrier(struct hk_cmd_buffer *cmd,
                           const VkDependencyInfo *dep,
                           uint32_t branch_mask,
                           uint64_t dirty_bloom,
                           uint64_t bar_img_bloom)
{
   if (likely(!cmd->diag_post9.active))
      return;

   struct hk_diag_post9_accum *a = &cmd->diag_post9.accum;
   a->bar_count++;
   a->bar_mem += (uint16_t)MIN2(dep->memoryBarrierCount, 65535u);
   a->bar_buf += (uint16_t)MIN2(dep->bufferMemoryBarrierCount, 65535u);
   a->bar_img += (uint16_t)MIN2(dep->imageMemoryBarrierCount, 65535u);
   for (uint32_t i = 0; i < dep->memoryBarrierCount; ++i) {
      a->bar_src_stage |= dep->pMemoryBarriers[i].srcStageMask;
      a->bar_dst_stage |= dep->pMemoryBarriers[i].dstStageMask;
      a->bar_src_access |= dep->pMemoryBarriers[i].srcAccessMask;
      a->bar_dst_access |= dep->pMemoryBarriers[i].dstAccessMask;
   }
   for (uint32_t i = 0; i < dep->bufferMemoryBarrierCount; ++i) {
      a->bar_src_stage |= dep->pBufferMemoryBarriers[i].srcStageMask;
      a->bar_dst_stage |= dep->pBufferMemoryBarriers[i].dstStageMask;
      a->bar_src_access |= dep->pBufferMemoryBarriers[i].srcAccessMask;
      a->bar_dst_access |= dep->pBufferMemoryBarriers[i].dstAccessMask;
   }
   for (uint32_t i = 0; i < dep->imageMemoryBarrierCount; ++i) {
      a->bar_src_stage |= dep->pImageMemoryBarriers[i].srcStageMask;
      a->bar_dst_stage |= dep->pImageMemoryBarriers[i].dstStageMask;
      a->bar_src_access |= dep->pImageMemoryBarriers[i].srcAccessMask;
      a->bar_dst_access |= dep->pImageMemoryBarriers[i].dstAccessMask;
   }
   a->bar_branch_mask |= branch_mask;
   a->dirty_bloom |= dirty_bloom;
   a->bar_img_bloom |= bar_img_bloom;
}

void
hk_diag_post9_note_flush(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                         bool memory_scope)
{
   if (likely(!cmd || !cmd->diag_post9.active))
      return;
   if (cs != cmd->current_cs.cs)
      return;
   cmd->diag_post9.accum.flushes_emitted++;
   if (memory_scope)
      cmd->diag_post9.accum.flushes_mem++;
}

void
hk_diag_post9_note_prepare(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                           uint32_t reason_mask,
                           uint64_t dirty_bloom, uint64_t pending_bloom,
                           uint64_t access_bloom, uint64_t write_bloom)
{
   if (likely(!cmd || !cmd->diag_post9.active))
      return;
   if (cs != cmd->current_cs.cs)
      return;
   struct hk_diag_post9_accum *a = &cmd->diag_post9.accum;
   a->flush_reason_mask |= reason_mask;
   a->dirty_bloom |= dirty_bloom;
   a->pending_bloom |= pending_bloom;
   a->access_bloom |= access_bloom;
   a->write_bloom |= write_bloom;
}

void
hk_diag_post9_note_caller_flush_bits(struct hk_cmd_buffer *cmd, uint32_t bits)
{
   if (likely(!cmd || !cmd->diag_post9.active))
      return;
   cmd->diag_post9.accum.flush_reason_mask |= bits;
}

void
hk_diag_post9_note_elide_prev(struct hk_cmd_buffer *cmd, bool elided)
{
   if (likely(!cmd || !cmd->diag_post9.active))
      return;
   cmd->diag_post9.accum.elide_prev |= elided;
}

static void
hk_diag_fill_shader_fields(struct hk_diag_post9 *diag,
                           struct hk_diag_post9_event *ev,
                           const struct hk_shader *s)
{
   if (!s) {
      ev->name[0] = '-';
      ev->name[1] = '\0';
      return;
   }
   ev->shader_hash = hk_diag_shader_hash(s);
   if (diag->dump_dir)
      hk_diag_dump_shader_bin(diag, ev->shader_hash, s);
   if (s->diag_name[0])
      memcpy(ev->name, s->diag_name, sizeof(ev->name));
   else {
      ev->name[0] = '-';
      ev->name[1] = '\0';
   }
   ev->instrs = s->b.info.stats.instrs;
   ev->gprs = (uint16_t)MIN2(s->b.info.stats.gprs, 65535u);
   ev->occ_threads = (uint16_t)MIN2(s->b.info.stats.threads, 65535u);
   ev->spills = (uint16_t)MIN2(s->b.info.stats.spills + s->b.info.stats.fills, 65535u);
   ev->scratch = s->b.info.stats.scratch;
   ev->flags = (s->b.info.uses_ray_traversal ? (1u << 0) : 0u) |
               (s->info.writes_images        ? (1u << 1) : 0u) |
               (s->info.reads_images         ? (1u << 2) : 0u) |
               (s->info.writes_texel_buffers ? (1u << 3) : 0u) |
               (s->info.reads_texel_buffers  ? (1u << 4) : 0u) |
               (s->b.info.uses_global_atomics ? (1u << 5) : 0u) |
               (s->b.info.has_loops          ? (1u << 6) : 0u);
}

void
hk_diag_post9_note_dispatch(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                            const struct hk_shader *shader,
                            const uint32_t groups[3],
                            const uint32_t local[3],
                            uint64_t total_threads,
                            uint8_t indirect_mode, bool is_meta,
                            bool is_rt_single)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_diag_post9 *diag = dev->diag_post9;
   if (likely(!diag || !cmd->diag_post9.active || !cs))
      return;

   struct hk_diag_post9_event ev = {0};
   ev.kind = is_rt_single ? HK_DIAG_EVT_RT_SINGLE
             : is_meta    ? HK_DIAG_EVT_META
                          : HK_DIAG_EVT_CS;
   ev.indirect_mode = indirect_mode;
   ev.gx = groups[0];
   ev.gy = groups[1];
   ev.gz = groups[2];
   ev.lx = (uint16_t)MIN2(local[0], 65535u);
   ev.ly = (uint16_t)MIN2(local[1], 65535u);
   ev.lz = (uint16_t)MIN2(local[2], 65535u);
   ev.total_threads = total_threads;
   hk_diag_fill_shader_fields(diag, &ev, shader);
   ev.pre = cmd->diag_post9.accum;
   memset(&cmd->diag_post9.accum, 0, sizeof(cmd->diag_post9.accum));

   if (is_rt_single)
      cs->diag_trace_count++;
   util_dynarray_append(&cs->diag_events, ev);
}

void
hk_diag_post9_note_precomp(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                           unsigned idx, const uint32_t threads[3],
                           const uint32_t local[3], bool indirect,
                           bool strong_tail)
{
   if (likely(!cmd->diag_post9.active || !cs))
      return;
   if (cs != cmd->current_cs.cs)
      return;

   struct hk_diag_post9_event ev = {0};
   ev.kind = HK_DIAG_EVT_PRECOMP;
   ev.extra_id = (uint16_t)MIN2(idx, 65535u);
   ev.indirect_mode = indirect ? 2u : 0u;
   snprintf(ev.name, sizeof(ev.name), "pre_%u", idx);
   ev.lx = (uint16_t)MIN2(local[0], 65535u);
   ev.ly = (uint16_t)MIN2(local[1], 65535u);
   ev.lz = (uint16_t)MIN2(local[2], 65535u);
   if (!indirect) {
      ev.gx = local[0] ? DIV_ROUND_UP(threads[0], local[0]) : threads[0];
      ev.gy = local[1] ? DIV_ROUND_UP(threads[1], local[1]) : threads[1];
      ev.gz = local[2] ? DIV_ROUND_UP(threads[2], local[2]) : threads[2];
      ev.total_threads = (uint64_t)threads[0] * threads[1] * threads[2];
   }
   ev.pre = cmd->diag_post9.accum;
   ev.pre.strong_tail |= strong_tail;
   memset(&cmd->diag_post9.accum, 0, sizeof(cmd->diag_post9.accum));

   util_dynarray_append(&cs->diag_events, ev);
}

void
hk_diag_post9_note_rt_single_kick(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                                  const struct hk_ray_tracing_pipeline *pipeline,
                                  bool need_barrier)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_diag_post9 *diag = dev->diag_post9;
   if (likely(!diag || !cmd->diag_post9.active || !cs))
      return;

   struct hk_diag_post9_event ev = {0};
   ev.kind = HK_DIAG_EVT_RT_SELECT;
   ev.extra_id = pipeline ? (uint16_t)MIN2(pipeline->kernel_count, 65535u) : 0u;
   ev.indirect_mode = 3u;
   const struct hk_shader *first_k =
      (pipeline && pipeline->kernel_count > 0 && pipeline->kernels[0].shader)
         ? hk_only_variant(pipeline->kernels[0].shader)
         : NULL;
   hk_diag_fill_shader_fields(diag, &ev, first_k);
   if (!ev.name[0] || (ev.name[0] == '-' && ev.name[1] == '\0'))
      snprintf(ev.name, sizeof(ev.name), "rt_sel_k%u", ev.extra_id);
   ev.pre = cmd->diag_post9.accum;
   ev.pre.strong_tail |= need_barrier;
   memset(&cmd->diag_post9.accum, 0, sizeof(cmd->diag_post9.accum));

   cs->diag_trace_count++;
   util_dynarray_append(&cs->diag_events, ev);
}

void
hk_diag_post9_probe_tlas(
   struct hk_cmd_buffer *cmd, uint32_t infoCount,
   const VkAccelerationStructureBuildGeometryInfoKHR *pInfos,
   const VkAccelerationStructureBuildRangeInfoKHR *const *ppBuildRangeInfos,
   const VkDeviceAddress *pIndirectDeviceAddresses)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_diag_post9 *diag = dev->diag_post9;
   if (likely(!diag || !diag->tlas_enabled || !diag->tlas_bo))
      return;
   if (!dev->g17p_native_as || vk_command_buffer_has_error(&cmd->vk))
      return;

   for (uint32_t i = 0; i < infoCount; ++i) {
      if (pInfos[i].type != VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR)
         continue;

      const uint64_t tlas_seq = p_atomic_inc_return(&diag->tlas_build_seq);
      const uint32_t rtf = p_atomic_read(&diag->rt_frame_seq);
      const uint32_t sampled = p_atomic_read(&diag->tlas_sampled_count);
      if (sampled >= HK_DIAG_TLAS_MAX_SAMPLES)
         continue;

      const bool want =
         (rtf >= 10 && sampled < 6) ||
         hk_diag_near_any_target(diag, rtf) ||
         (tlas_seq % 250u == 1u);
      if (!want)
         continue;

      VK_FROM_HANDLE(vk_acceleration_structure, dst,
                     pInfos[i].dstAccelerationStructure);
      if (!dst)
         continue;
      const uint64_t dst_va = vk_acceleration_structure_get_va(dst);
      if (!dst_va || (dst_va & 3ull) != 0 ||
          dst->size < HK_DIAG_TLAS_COPY_U32S * 4u)
         continue;

      uint32_t slot = UINT32_MAX;
      simple_mtx_lock(&diag->lock);
      const bool got_slot = hk_diag_alloc_tlas_slot_locked(diag, &slot);
      simple_mtx_unlock(&diag->lock);
      if (!got_slot)
         continue;

      p_atomic_inc(&diag->tlas_sampled_count);

      struct hk_cs *cs = cmd->current_cs.cs;
      if (cs && cs->pending_indirect.size)
         hk_flush_pending_indirect(cmd, cs);
      if (!cs) {
         cs = hk_cmd_buffer_get_cs(cmd, true);
         if (!cs) {
            simple_mtx_lock(&diag->lock);
            hk_diag_free_tlas_slot_locked(diag, slot);
            simple_mtx_unlock(&diag->lock);
            continue;
         }
      }

      const bool saved_atomic = cmd->diag_post9.in_atomic;
      const bool saved_active = cmd->diag_post9.active;
      cmd->diag_post9.in_atomic = true;
      cmd->diag_post9.active = false;

      hk_cdm_ensure_flush_space(cmd, cs);
      if (!vk_command_buffer_has_error(&cmd->vk)) {
         hk_cdm_cache_flush(dev, cs);
         const uint64_t slot_va =
            diag->tlas_bo->va->addr + (uint64_t)slot * HK_DIAG_TLAS_STRIDE;
         libagx_copy_uint(cmd, agx_1d(HK_DIAG_TLAS_COPY_U32S),
                          AGX_BARRIER_ALL, slot_va, dst_va);
         cs = cmd->current_cs.cs;
         if (cs && !vk_command_buffer_has_error(&cmd->vk)) {
            hk_cdm_ensure_flush_space(cmd, cs);
            if (!vk_command_buffer_has_error(&cmd->vk))
               hk_cdm_publish_flush(dev, cs);
         }
      }

      cmd->diag_post9.active = saved_active;
      cmd->diag_post9.in_atomic = saved_atomic;

      uint32_t instances = UINT32_MAX;
      if (!pIndirectDeviceAddresses && ppBuildRangeInfos &&
          ppBuildRangeInfos[i] && pInfos[i].geometryCount > 0)
         instances = ppBuildRangeInfos[i][0].primitiveCount;

      struct hk_diag_post9_tlas_sample rec = {
         .point = 0,
         .tlas_seq = tlas_seq,
         .rt_frame = rtf,
         .slot = slot,
         .mode = pInfos[i].mode,
         .build_flags = pInfos[i].flags,
         .instances = instances,
         .indirect = pIndirectDeviceAddresses != NULL ? 1u : 0u,
         .dst_va = dst_va,
         .dst_size = dst->size,
      };
      util_dynarray_append(&cmd->diag_post9.tlas_samples, rec);
   }
}

struct hk_diag_post9_submit *
hk_diag_post9_begin_submit(struct hk_device *dev, struct hk_queue *queue,
                           const struct vk_queue_submit *submit)
{
   struct hk_diag_post9 *diag = dev->diag_post9;
   if (likely(!diag))
      return NULL;

   bool want_compute = false;
   bool has_tlas = false;
   uint32_t rt_frame = 0;
   uint8_t mode = 0;

   for (uint32_t i = 0; i < submit->command_buffer_count; ++i) {
      const struct hk_cmd_buffer *cb =
         (const struct hk_cmd_buffer *)submit->command_buffers[i];
      if (cb->diag_post9.tlas_samples.size)
         has_tlas = true;
      if (cb->diag_post9.sample_split) {
         want_compute = true;
         mode = 2;
         rt_frame = cb->diag_post9.rt_frame;
      } else if (cb->diag_post9.sample_unsplit && mode < 2) {
         want_compute = true;
         mode = 1;
         rt_frame = cb->diag_post9.rt_frame;
      } else if (cb->diag_post9.sample_other_cs) {
         list_for_each_entry(const struct hk_cs, cs, &cb->control_streams, node) {
            if (cs->type == HK_CS_CDM &&
                (cs->stats.cmds >= diag->min_dispatches ||
                 cs->diag_trace_count > 0)) {
               want_compute = true;
               if (!rt_frame)
                  rt_frame = cb->diag_post9.rt_frame;
               break;
            }
         }
      }
   }

   /* Periodically flush retired records without blocking */
   const uint64_t seq = p_atomic_inc_return(&diag->submit_seq);
   if (want_compute || has_tlas || (seq & 63u) == 0) {
      simple_mtx_lock(&diag->lock);
      hk_diag_flush_locked(diag, dev, false);
      simple_mtx_unlock(&diag->lock);
   }

   if (!want_compute && !has_tlas)
      return NULL;

   struct hk_diag_post9_submit *s = calloc(1, sizeof(*s));
   if (!s)
      return NULL;
   s->seq = seq;
   s->rt_frame = rt_frame;
   s->mode = want_compute ? mode : 255u; /* 255 = TLAS-only submit */
   util_dynarray_init(&s->recs, NULL);
   return s;
}

static void
hk_diag_claim_ts(struct hk_diag_post9 *diag, struct hk_diag_post9_rec *rec,
                 unsigned i, struct drm_asahi_timestamp *ts)
{
   if (ts->handle) {
      if (ts->handle != diag->ts_handle)
         rec->query |= BITFIELD_BIT(i);
      return;
   }
   if (rec->slot == UINT32_MAX)
      return;
   ts->handle = diag->ts_handle;
   ts->offset = (rec->slot * HK_DIAG_TS_STAMPS + i) * sizeof(uint64_t);
   rec->own |= BITFIELD_BIT(i);
}

static void
hk_diag_claim_end_copy(struct hk_diag_post9 *diag,
                       struct hk_diag_post9_rec *rec,
                       const struct drm_asahi_timestamp *end,
                       struct drm_asahi_timestamp copies[8])
{
   if (!end->handle || end->handle == diag->ts_handle ||
       rec->slot == UINT32_MAX)
      return;
   for (unsigned k = 0; k < 8; ++k) {
      if (copies[k].handle == diag->ts_handle)
         return;
      if (!copies[k].handle) {
         copies[k].handle = diag->ts_handle;
         copies[k].offset = (rec->slot * HK_DIAG_TS_STAMPS + 1u) * sizeof(uint64_t);
         rec->own |= BITFIELD_BIT(1);
         return;
      }
   }
}

void
hk_diag_post9_compute(struct hk_diag_post9_submit *s, struct hk_device *dev,
                      const struct hk_cs *cs, struct drm_asahi_cmd_compute *c,
                      unsigned cmdbuf_index, unsigned command_index,
                      size_t header_offset)
{
   struct hk_diag_post9 *diag = dev->diag_post9;
   if (!s || !diag || s->mode == 255u)
      return;

   struct hk_diag_post9_rec *rec =
      util_dynarray_grow(&s->recs, struct hk_diag_post9_rec, 1);
   if (!rec)
      return;
   memset(rec, 0, sizeof(*rec));
   rec->slot = UINT32_MAX;
   rec->header_off = (uint32_t)header_offset;
   rec->cb_idx = cmdbuf_index;
   rec->cmd_idx = command_index;
   rec->dispatches = cs->stats.cmds;
   rec->flushes = cs->stats.flushes;
   rec->trace_count = cs->diag_trace_count;
   rec->is_split = cs->diag_no_merge;

   simple_mtx_lock(&diag->lock);
   if (!hk_diag_alloc_ts_slot_locked(diag, &rec->slot))
      rec->slot = UINT32_MAX;
   simple_mtx_unlock(&diag->lock);

   hk_diag_claim_ts(diag, rec, 0, &c->ts.start);
   hk_diag_claim_ts(diag, rec, 1, &c->ts.end);
   if (diag->compute_end_copies)
      hk_diag_claim_end_copy(diag, rec, &c->ts.end, c->ts_end_copies);

   const uint32_t ev_count =
      util_dynarray_num_elements(&cs->diag_events, struct hk_diag_post9_event);
   rec->dump_events =
      ev_count > 0 &&
      (rec->is_split || rec->trace_count > 0 ||
       rec->dispatches >= diag->min_dispatches);
   if (rec->dump_events) {
      rec->events = malloc((size_t)ev_count * sizeof(*rec->events));
      if (rec->events) {
         memcpy(rec->events, cs->diag_events.data,
                (size_t)ev_count * sizeof(*rec->events));
         rec->event_count = ev_count;
      } else {
         rec->dump_events = false;
      }
   }
}

void
hk_diag_post9_note_barriers(struct hk_diag_post9_submit *s,
                            const void *payload, size_t begin, size_t end)
{
   if (!s || s->mode == 255u)
      return;

   util_dynarray_foreach(&s->recs, struct hk_diag_post9_rec, rec) {
      if (rec->header_off < begin || rec->header_off >= end)
         continue;
      if ((size_t)rec->header_off + sizeof(struct drm_asahi_cmd_header) > end)
         continue;
      const struct drm_asahi_cmd_header *h =
         (const struct drm_asahi_cmd_header *)((const uint8_t *)payload +
                                               rec->header_off);
      if (h->cmd_type != DRM_ASAHI_CMD_COMPUTE ||
          (size_t)rec->header_off + sizeof(*h) + h->size > end ||
          h->size < sizeof(struct drm_asahi_cmd_compute))
         continue;
      rec->vdm_barrier = h->vdm_barrier;
      rec->cdm_barrier = h->cdm_barrier;
      rec->barriers_known = true;
      rec->prior_vdm = 0;
      rec->prior_cdm = 0;
      if (h->size >=
          offsetof(struct drm_asahi_cmd_compute_with_prior, prior_cdm) +
             sizeof(uint64_t)) {
         const struct drm_asahi_cmd_compute_with_prior *k =
            (const struct drm_asahi_cmd_compute_with_prior *)(h + 1);
         rec->prior_vdm = k->prior_vdm;
         rec->prior_cdm = k->prior_cdm;
      }
   }
}

void
hk_diag_post9_end_submit(struct hk_diag_post9_submit *s,
                         struct hk_device *dev, struct hk_queue *queue,
                         const struct vk_queue_submit *submit,
                         VkResult result, bool untouched)
{
   if (!s)
      return;
   struct hk_diag_post9 *diag = dev->diag_post9;
   const uint32_t n =
      util_dynarray_num_elements(&s->recs, struct hk_diag_post9_rec);

   if (!diag || untouched) {
      if (diag) {
         simple_mtx_lock(&diag->lock);
         util_dynarray_foreach(&s->recs, struct hk_diag_post9_rec, rec) {
            hk_diag_free_ts_slot_locked(diag, rec->slot);
            free(rec->events);
         }
         simple_mtx_unlock(&diag->lock);
      } else {
         util_dynarray_foreach(&s->recs, struct hk_diag_post9_rec, rec)
            free(rec->events);
      }
      util_dynarray_fini(&s->recs);
      free(s);
      return;
   }

   const uint64_t pt = (result == VK_SUCCESS) ? queue->drm.timeline_value : 0;

   simple_mtx_lock(&diag->lock);
   struct hk_diag_post9_queue *q = hk_diag_get_queue(diag, queue->drm.syncobj);

   if (s->mode != 255u && n > 0) {
      struct hk_diag_post9_rec *copy = malloc((size_t)n * sizeof(*copy));
      if (copy) {
         memcpy(copy, s->recs.data, (size_t)n * sizeof(*copy));
         for (uint32_t i = 0; i < n; ++i)
            copy[i].point = pt;
         struct hk_diag_post9_pending_submit ps = {
            .seq = s->seq,
            .point = pt,
            .rt_frame = s->rt_frame,
            .mode = s->mode,
            .result = (int)result,
            .recs = copy,
            .rec_count = n,
         };
         util_dynarray_append(&q->pending_submits, ps);
      } else {
         util_dynarray_foreach(&s->recs, struct hk_diag_post9_rec, rec) {
            hk_diag_free_ts_slot_locked(diag, rec->slot);
            free(rec->events);
         }
      }
   } else {
      util_dynarray_foreach(&s->recs, struct hk_diag_post9_rec, rec) {
         hk_diag_free_ts_slot_locked(diag, rec->slot);
         free(rec->events);
      }
   }

   /* Transfer TLAS sample ownership from command buffers on committed submit */
   if (submit && result == VK_SUCCESS) {
      for (uint32_t i = 0; i < submit->command_buffer_count; ++i) {
         struct hk_cmd_buffer *cb =
            (struct hk_cmd_buffer *)submit->command_buffers[i];
         if (!cb->diag_post9.tlas_samples.size)
            continue;
         util_dynarray_foreach(&cb->diag_post9.tlas_samples,
                               struct hk_diag_post9_tlas_sample, t) {
            t->point = pt;
            util_dynarray_append(&q->pending_tlas, *t);
         }
         util_dynarray_clear(&cb->diag_post9.tlas_samples);
      }
   }

   if (result != VK_SUCCESS)
      hk_diag_flush_locked(diag, dev, false);
   simple_mtx_unlock(&diag->lock);

   util_dynarray_fini(&s->recs);
   free(s);
}
