/*
 * Copyright (C) Aurora Silicon Contributors
 * SPDX-License-Identifier: MIT
 *
 * Host unit tests for agx_aurora_v2_submit() error recovery against the
 * drm/aurora per-packet consumer advance model.
 */

#include <assert.h>
#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "agx_device_aurora.h"
#include "drm-uapi/asahi_drm.h"
#include "drm-uapi/drm.h"

#define TEST_RING_BYTES 16384u

struct mock_kick_ctx {
   struct drm_aurora_queue_progress *progress;
   const uint8_t *ring_data;
   uint32_t ring_bytes;

   /* Per-kick script: for call index `i`, commit `commit_pkts[i]` packets,
    * then either succeed (`fail_errno[i] == 0`) or fail with `fail_errno[i]`.
    * Any call past `script_len` commits all remaining packets (up to 32) and
    * succeeds unless `fail_flush_kick` is set for 0-packet kicks. */
   unsigned script_len;
   unsigned commit_pkts[4];
   int fail_errno[4];
   bool fail_flush_kick;

   unsigned kick_calls;
   unsigned flush_kick_calls;
   unsigned flush_out_sync_count;
   unsigned binary_signal_calls;
   uint32_t binary_signal_handles[8];
   unsigned timeline_signal_calls;
   uint32_t timeline_signal_handles[8];
   uint64_t timeline_signal_points[8];

   uint64_t executed_seqs[128];
   unsigned executed_count;
};

static bool
mock_ring_read_pkt(const struct mock_kick_ctx *m, uint32_t *cons, uint32_t prod,
                   uint64_t *seq_out)
{
   if (*cons == prod)
      return false;
   uint32_t mask = m->ring_bytes - 1;
   uint32_t pos = *cons & mask;
   struct drm_aurora_pkt_hdr hdr;
   uint32_t first = (sizeof(hdr) <= m->ring_bytes - pos)
                       ? (uint32_t)sizeof(hdr)
                       : (m->ring_bytes - pos);
   memcpy(&hdr, m->ring_data + pos, first);
   if (sizeof(hdr) > first)
      memcpy((uint8_t *)&hdr + first, m->ring_data, sizeof(hdr) - first);

   assert(hdr.size_bytes >= sizeof(hdr));
   assert(hdr.size_bytes <= prod - *cons);

   if (hdr.type == DRM_AURORA_PKT_COMPUTE) {
      struct drm_aurora_pkt_compute body;
      uint32_t bpos = (*cons + (uint32_t)sizeof(hdr)) & mask;
      uint32_t bfirst = (sizeof(body) <= m->ring_bytes - bpos)
                           ? (uint32_t)sizeof(body)
                           : (m->ring_bytes - bpos);
      memcpy(&body, m->ring_data + bpos, bfirst);
      if (sizeof(body) > bfirst)
         memcpy((uint8_t *)&body + bfirst, m->ring_data, sizeof(body) - bfirst);
      *seq_out = body.seq;
   } else {
      *seq_out = 0;
   }
   *cons += hdr.size_bytes;
   return true;
}

static int
mock_ioctl(int fd, unsigned long req, void *arg, void *user)
{
   (void)fd;
   struct mock_kick_ctx *m = user;

   if (req == DRM_IOCTL_SYNCOBJ_SIGNAL) {
      const struct drm_syncobj_array *a = arg;
      const uint32_t *handles = (const uint32_t *)(uintptr_t)a->handles;
      for (uint32_t i = 0; i < a->count_handles; i++) {
         assert(m->binary_signal_calls < 8);
         m->binary_signal_handles[m->binary_signal_calls++] = handles[i];
      }
      return 0;
   }
   if (req == DRM_IOCTL_SYNCOBJ_TIMELINE_SIGNAL) {
      const struct drm_syncobj_timeline_array *a = arg;
      const uint32_t *handles = (const uint32_t *)(uintptr_t)a->handles;
      const uint64_t *points = (const uint64_t *)(uintptr_t)a->points;
      for (uint32_t i = 0; i < a->count_handles; i++) {
         assert(m->timeline_signal_calls < 8);
         m->timeline_signal_handles[m->timeline_signal_calls] = handles[i];
         m->timeline_signal_points[m->timeline_signal_calls] = points[i];
         m->timeline_signal_calls++;
      }
      return 0;
   }

   assert(req == DRM_IOCTL_AURORA_KICK);
   const struct drm_aurora_kick *k = arg;
   uint32_t cons =
      __atomic_load_n(&m->progress->ring_cons, __ATOMIC_ACQUIRE);
   uint32_t pending = k->prod_bytes - cons;
   assert(pending <= m->ring_bytes);

   if (pending == 0) {
      m->flush_kick_calls++;
      m->flush_out_sync_count += k->out_sync_count;
      if (m->fail_flush_kick) {
         errno = EIO;
         return -1;
      }
      return 0;
   }

   unsigned idx = m->kick_calls++;
   unsigned limit = (idx < m->script_len) ? m->commit_pkts[idx] : 32u;
   int err = (idx < m->script_len) ? m->fail_errno[idx] : 0;

   for (unsigned i = 0; i < limit; i++) {
      uint64_t seq = 0;
      if (!mock_ring_read_pkt(m, &cons, k->prod_bytes, &seq))
         break;
      assert(m->executed_count < 128);
      m->executed_seqs[m->executed_count++] = seq;
      __atomic_store_n(&m->progress->ring_cons, cons, __ATOMIC_RELEASE);
   }

   if (err) {
      errno = err;
      return -1;
   }
   return 0;
}

static void
setup_device_and_queue(struct agx_device *dev,
                       struct drm_aurora_queue_progress *progress,
                       uint8_t *ring_buf, struct mock_kick_ctx *m)
{
   memset(dev, 0, sizeof(*dev));
   memset(progress, 0, sizeof(*progress));
   memset(ring_buf, 0, TEST_RING_BYTES);
   memset(m, 0, sizeof(*m));

   dev->fd = -1;
   assert(agx_aurora_v2_open_device(dev));
   dev->aurora_v2->ioctl_fn = mock_ioctl;
   dev->aurora_v2->ioctl_user = m;

   struct agx_aurora_v2_queue *q = &dev->aurora_v2->queues[0];
   q->active = true;
   q->queue_id = 7;
   q->ring_bytes = TEST_RING_BYTES;
   q->prod_bytes = 0;
   q->next_seq = 1;
   q->ring_data = ring_buf;
   q->progress = progress;

   m->progress = progress;
   m->ring_data = ring_buf;
   m->ring_bytes = TEST_RING_BYTES;
}

static void
teardown_device_and_queue(struct agx_device *dev)
{
   /* Avoid munmap on stack-allocated test buffers. */
   dev->aurora_v2->queues[0].active = false;
   dev->aurora_v2->queues[0].ring_map = NULL;
   dev->aurora_v2->queues[0].progress = NULL;
   agx_aurora_v2_close_device(dev);
}

static size_t
build_compute_cmdbuf(uint8_t *buf, unsigned count)
{
   size_t off = 0;
   for (unsigned i = 0; i < count; i++) {
      struct drm_asahi_cmd_header hdr = {
         .cmd_type = DRM_ASAHI_CMD_COMPUTE,
         .size = sizeof(struct drm_asahi_cmd_compute),
         .vdm_barrier = DRM_ASAHI_BARRIER_NONE,
         .cdm_barrier = DRM_ASAHI_BARRIER_NONE,
      };
      struct drm_asahi_cmd_compute c = {
         .cdm_ctrl_stream_base = 0x10000ull + i * 0x100ull,
         .cdm_ctrl_stream_end = 0x10080ull + i * 0x100ull,
      };
      memcpy(buf + off, &hdr, sizeof(hdr));
      off += sizeof(hdr);
      memcpy(buf + off, &c, sizeof(c));
      off += sizeof(c);
   }
   return off;
}

static int
submit_n(struct agx_device *dev, unsigned count,
         struct drm_asahi_sync *syncs, uint32_t in_count, uint32_t out_count)
{
   uint8_t cmdbuf[64 * (sizeof(struct drm_asahi_cmd_header) +
                        sizeof(struct drm_asahi_cmd_compute))];
   assert(count <= 64);
   size_t sz = build_compute_cmdbuf(cmdbuf, count);

   struct drm_asahi_submit sub = {
      .queue_id = 7,
      .in_sync_count = in_count,
      .out_sync_count = out_count,
      .syncs = (uintptr_t)syncs,
      .cmdbuf_size = (uint32_t)sz,
      .cmdbuf = (uintptr_t)cmdbuf,
   };
   return agx_aurora_v2_ops.submit(dev, &sub, NULL);
}

/* 1. First-kick pure refusal (0 of 4 committed, ENOMEM): rewinds cleanly,
 *    leaves out_syncs untouched, preserves ENOMEM, queue stays usable. */
static void
test_first_kick_pure_refusal(void)
{
   struct agx_device dev;
   struct drm_aurora_queue_progress progress;
   uint8_t ring_buf[TEST_RING_BYTES];
   struct mock_kick_ctx m;
   setup_device_and_queue(&dev, &progress, ring_buf, &m);

   struct drm_asahi_sync syncs[2] = {
      {.sync_type = DRM_ASAHI_SYNC_SYNCOBJ, .handle = 11},
      {.sync_type = DRM_ASAHI_SYNC_TIMELINE_SYNCOBJ, .handle = 22, .timeline_value = 5},
   };
   m.script_len = 1;
   m.commit_pkts[0] = 0;
   m.fail_errno[0] = ENOMEM;

   assert(submit_n(&dev, 4, syncs, 0, 2) == -1);
   assert(errno == ENOMEM);
   int32_t vm_err = 0;
   assert(!agx_aurora_v2_vm_failed(&dev, &vm_err));
   assert(dev.aurora_v2->queues[0].prod_bytes == 0);
   assert(dev.aurora_v2->queues[0].next_seq == 1);
   assert(m.flush_kick_calls == 0);
   assert(m.binary_signal_calls == 0);
   assert(m.timeline_signal_calls == 0);

   /* Queue remains usable and executes new submit starting at seq 1. */
   assert(submit_n(&dev, 2, syncs, 0, 2) == 0);
   assert(m.executed_count == 2);
   assert(m.executed_seqs[0] == 1 && m.executed_seqs[1] == 2);

   teardown_device_and_queue(&dev);
}

/* 2. First-kick partial commit (3 of 6 committed, then fails with ENOMEM):
 *    prod_bytes resyncs to ring_cons (no wrap/ENOSPC), ENOMEM -> EIO,
 *    out_syncs flushed via 0-pkt kick (and fallback syncobj signal when flush
 *    fails), unconsumed packets 4..6 are never replayed by next submit. */
static void
test_first_kick_partial_commit(bool fail_flush)
{
   struct agx_device dev;
   struct drm_aurora_queue_progress progress;
   uint8_t ring_buf[TEST_RING_BYTES];
   struct mock_kick_ctx m;
   setup_device_and_queue(&dev, &progress, ring_buf, &m);

   struct drm_asahi_sync syncs[2] = {
      {.sync_type = DRM_ASAHI_SYNC_SYNCOBJ, .handle = 31},
      {.sync_type = DRM_ASAHI_SYNC_TIMELINE_SYNCOBJ, .handle = 32, .timeline_value = 9},
   };
   m.script_len = 1;
   m.commit_pkts[0] = 3;
   m.fail_errno[0] = ENOMEM;
   m.fail_flush_kick = fail_flush;

   assert(submit_n(&dev, 6, syncs, 0, 2) == -1);
   assert(errno == EIO); /* ENOMEM after partial commit must not be retryable */
   int32_t vm_err = 0;
   assert(agx_aurora_v2_vm_failed(&dev, &vm_err) && vm_err == -EIO);
   assert(m.executed_count == 3);
   assert(dev.aurora_v2->queues[0].prod_bytes == progress.ring_cons);
   assert(dev.aurora_v2->queues[0].prod_bytes > 0);
   assert(m.flush_kick_calls == 1);
   assert(m.flush_out_sync_count == 2);
   if (fail_flush) {
      assert(m.binary_signal_calls == 1 && m.binary_signal_handles[0] == 31);
      assert(m.timeline_signal_calls == 1 &&
             m.timeline_signal_handles[0] == 32 &&
             m.timeline_signal_points[0] == 9);
   } else {
      assert(m.binary_signal_calls == 0 && m.timeline_signal_calls == 0);
   }

   /* Next submit must succeed (no ENOSPC wrap) and run ONLY its 2 packets
    * (seq 7, 8), never replaying abandoned packets 4..6. */
   assert(submit_n(&dev, 2, syncs, 0, 2) == 0);
   assert(m.executed_count == 5);
   assert(m.executed_seqs[3] == 7 && m.executed_seqs[4] == 8);
   assert(dev.aurora_v2->queues[0].prod_bytes == progress.ring_cons);

   teardown_device_and_queue(&dev);
}

/* 3. Multi-kick (>32 packets: 40 total): kick 1 commits 32 packets, kick 2
 *    commits 3 of 8 then fails with E2BIG (or ENOMEM -> EIO). Unconsumed tail
 *    packets 36..40 must be discarded, out_syncs signalled, queue usable. */
static void
test_later_kick_partial_commit(bool fail_flush)
{
   struct agx_device dev;
   struct drm_aurora_queue_progress progress;
   uint8_t ring_buf[TEST_RING_BYTES];
   struct mock_kick_ctx m;
   setup_device_and_queue(&dev, &progress, ring_buf, &m);

   struct drm_asahi_sync syncs[3] = {
      {.sync_type = DRM_ASAHI_SYNC_SYNCOBJ, .handle = 10}, /* in_sync */
      {.sync_type = DRM_ASAHI_SYNC_SYNCOBJ, .handle = 41}, /* out_sync 0 */
      {.sync_type = DRM_ASAHI_SYNC_TIMELINE_SYNCOBJ, .handle = 42, .timeline_value = 12},
   };
   m.script_len = 2;
   m.commit_pkts[0] = 32;
   m.fail_errno[0] = 0;
   m.commit_pkts[1] = 3;
   m.fail_errno[1] = ENOMEM;
   m.fail_flush_kick = fail_flush;

   assert(submit_n(&dev, 40, syncs, 1, 2) == -1);
   assert(errno == EIO);
   int32_t vm_err = 0;
   assert(agx_aurora_v2_vm_failed(&dev, &vm_err) && vm_err == -EIO);
   assert(m.kick_calls == 2);
   assert(m.executed_count == 35);
   assert(dev.aurora_v2->queues[0].prod_bytes == progress.ring_cons);
   assert(m.flush_kick_calls == 1);
   assert(m.flush_out_sync_count == 2);
   if (fail_flush) {
      assert(m.binary_signal_calls == 1 && m.binary_signal_handles[0] == 41);
      assert(m.timeline_signal_calls == 1 &&
             m.timeline_signal_handles[0] == 42 &&
             m.timeline_signal_points[0] == 12);
   }

   /* Next submit runs ONLY its 2 new packets (seq 41, 42); abandoned 36..40
    * are overwritten and never executed. */
   assert(submit_n(&dev, 2, syncs, 1, 2) == 0);
   assert(m.executed_count == 37);
   assert(m.executed_seqs[35] == 41 && m.executed_seqs[36] == 42);

   teardown_device_and_queue(&dev);
}

/* 4. Multi-kick no-progress EIO: kick 1 returns 0 without advancing ring_cons.
 *    Must resync prod_bytes, signal out_syncs, return EIO, and keep queue usable. */
static void
test_no_progress_eio(void)
{
   struct agx_device dev;
   struct drm_aurora_queue_progress progress;
   uint8_t ring_buf[TEST_RING_BYTES];
   struct mock_kick_ctx m;
   setup_device_and_queue(&dev, &progress, ring_buf, &m);

   struct drm_asahi_sync syncs[1] = {
      {.sync_type = DRM_ASAHI_SYNC_SYNCOBJ, .handle = 55},
   };
   m.script_len = 1;
   m.commit_pkts[0] = 0;
   m.fail_errno[0] = 0; /* succeeds without advancing cons -> triggers EIO */
   m.fail_flush_kick = true;

   assert(submit_n(&dev, 40, syncs, 0, 1) == -1);
   assert(errno == EIO);
   int32_t vm_err = 0;
   assert(agx_aurora_v2_vm_failed(&dev, &vm_err) && vm_err == -EIO);
   assert(dev.aurora_v2->queues[0].prod_bytes == progress.ring_cons);
   assert(m.binary_signal_calls == 1 && m.binary_signal_handles[0] == 55);

   /* Queue stays usable for subsequent submits. */
   assert(submit_n(&dev, 2, syncs, 0, 1) == 0);
   assert(m.executed_count == 2);
   assert(m.executed_seqs[0] == 41 && m.executed_seqs[1] == 42);

   teardown_device_and_queue(&dev);
}

int
main(void)
{
   test_first_kick_pure_refusal();
   test_first_kick_partial_commit(false);
   test_first_kick_partial_commit(true);
   test_later_kick_partial_commit(false);
   test_later_kick_partial_commit(true);
   test_no_progress_eio();
   printf("ok\n");
   return 0;
}
