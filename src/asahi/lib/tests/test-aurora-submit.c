/*
 * Copyright (C) Aurora Silicon Contributors
 * SPDX-License-Identifier: MIT
 *
 * Host unit tests for agx_aurora_v2_submit() against the drm/aurora KICK
 * contract (struct drm_aurora_kick: one KICK per submission, retries go on,
 * refusals change nothing, other failures resync to ring_cons), and for the
 * translation of DRM_ASAHI_SET_COMPUTE_RESOURCES and
 * DRM_ASAHI_SET_RENDER_RESOURCES into DRM_AURORA_SUB_RESOURCES, of
 * DRM_ASAHI_SET_FRAGMENT_ATTACHMENTS into DRM_AURORA_SUB_ATTACHMENTS, and of the
 * render and compute flags, helper program refusal and GPU cache attributes.
 */

#include <assert.h>
#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

#include "agx_device_aurora.h"
#include "drm-uapi/asahi_drm.h"
#include "drm-uapi/drm.h"
#include "util/macros.h"

#define TEST_RING_BYTES 16384u

struct mock_kick_ctx {
   struct drm_aurora_queue_progress *progress;
   const uint8_t *ring;
   uint32_t ring_bytes;

   /* Per-call script: call `i` commits up to `commit_pkts[i]` packets, then
    * fails with `fail_errno[i]` (0: commits the rest and succeeds). Calls past
    * `script_len` commit everything and succeed. */
   unsigned script_len;
   unsigned commit_pkts[4];
   int fail_errno[4];

   unsigned kick_calls;
   uint32_t last_in_sync_count;
   uint32_t last_out_sync_count;
   uint64_t last_syncs_ptr;

   /* Index of each committed compute packet (from its stream base). */
   unsigned executed_ids[128];
   unsigned executed_count;

   /* The kernel's numbering of the ring's render packets
    * (DRM_AURORA_FEAT_EXACT_RENDER_PREFIX): the renders it took, and the
    * prior_render of each compute packet it took, which it would refuse
    * unless 0, 1, or DRM_AURORA_PRIOR_ORDINAL with a prefix of 1 to
    * render_ord. */
   uint64_t render_ord;
   uint64_t compute_prior[128];
   unsigned compute_count;
   /* Likewise the ta_prior_render and frag_prior_render of each render
    * packet it took (DRM_AURORA_FEAT_EXACT_RENDER_PRIOR), whose prefixes
    * must end at a render before it. */
   uint64_t render_ta[128];
   uint64_t render_frag[128];
   unsigned render_count;

   /* DRM_IOCTL_AURORA_GET_INFO reply. */
   struct drm_aurora_device_info info;

   /* The ops of the last DRM_IOCTL_AURORA_VM_BIND. */
   unsigned bind_calls;
   unsigned bind_count;
   struct drm_aurora_vm_bind_op bind_ops[4];
};

static void
mock_ring_copy(const struct mock_kick_ctx *m, uint32_t off, void *dst,
               uint32_t len)
{
   uint32_t pos = off & (m->ring_bytes - 1);
   uint32_t first = MIN2(len, m->ring_bytes - pos);
   memcpy(dst, m->ring + pos, first);
   if (len > first)
      memcpy((uint8_t *)dst + first, m->ring, len - first);
}

static bool
mock_ring_read_pkt(struct mock_kick_ctx *m, uint32_t *cons, uint32_t prod,
                   unsigned *id_out)
{
   if (*cons == prod)
      return false;
   struct drm_aurora_pkt_hdr hdr;
   mock_ring_copy(m, *cons, &hdr, sizeof(hdr));
   assert(hdr.size_bytes >= sizeof(hdr));
   assert(hdr.size_bytes <= prod - *cons);

   *id_out = UINT32_MAX;
   if (hdr.type == DRM_AURORA_PKT_COMPUTE) {
      struct drm_aurora_pkt_compute body;
      mock_ring_copy(m, *cons + sizeof(hdr), &body, sizeof(body));
      *id_out = (unsigned)((body.cdm_ctrl_stream_base - 0x10000ull) / 0x100ull);
      const uint64_t pr = body.prior_render;
      if (pr > 1) {
         assert(pr & DRM_AURORA_PRIOR_ORDINAL);
         const uint64_t n = pr & ~DRM_AURORA_PRIOR_ORDINAL;
         assert(n >= 1 && n <= m->render_ord);
      }
      assert(m->compute_count < ARRAY_SIZE(m->compute_prior));
      m->compute_prior[m->compute_count++] = pr;
   } else if (hdr.type == DRM_AURORA_PKT_RENDER) {
      struct drm_aurora_pkt_render body;
      mock_ring_copy(m, *cons + sizeof(hdr), &body, sizeof(body));
      const uint64_t priors[] = {body.ta_prior_render, body.frag_prior_render};
      for (unsigned i = 0; i < ARRAY_SIZE(priors); ++i) {
         if (priors[i] > 1) {
            assert(priors[i] & DRM_AURORA_PRIOR_ORDINAL);
            const uint64_t n = priors[i] & ~DRM_AURORA_PRIOR_ORDINAL;
            assert(n >= 1 && n <= m->render_ord);
         }
      }
      assert(m->render_count < ARRAY_SIZE(m->render_ta));
      m->render_ta[m->render_count] = body.ta_prior_render;
      m->render_frag[m->render_count++] = body.frag_prior_render;
      m->render_ord++;
   }
   *cons += hdr.size_bytes;
   return true;
}

static int
mock_ioctl(int fd, unsigned long req, void *arg, void *user)
{
   (void)fd;
   struct mock_kick_ctx *m = user;

   if (req == DRM_IOCTL_AURORA_GET_INFO) {
      memcpy(arg, &m->info, sizeof(m->info));
      return 0;
   }

   if (req == DRM_IOCTL_AURORA_VM_BIND) {
      const struct drm_aurora_vm_bind *b = arg;
      assert(b->op_stride == sizeof(struct drm_aurora_vm_bind_op));
      assert(b->num_ops <= ARRAY_SIZE(m->bind_ops));
      m->bind_calls++;
      m->bind_count = b->num_ops;
      memcpy(m->bind_ops, (const void *)(uintptr_t)b->ops_ptr,
             b->num_ops * sizeof(m->bind_ops[0]));
      return 0;
   }

   /* Nothing else, the syncobj signal ioctls in particular, is expected. */
   assert(req == DRM_IOCTL_AURORA_KICK);
   const struct drm_aurora_kick *k = arg;
   uint32_t cons =
      __atomic_load_n(&m->progress->ring_cons, __ATOMIC_ACQUIRE);
   assert(k->prod_bytes - cons <= m->ring_bytes);

   unsigned idx = m->kick_calls++;
   m->last_in_sync_count = k->in_sync_count;
   m->last_out_sync_count = k->out_sync_count;
   m->last_syncs_ptr = k->syncs_ptr;
   unsigned limit = (idx < m->script_len) ? m->commit_pkts[idx] : UINT32_MAX;
   int err = (idx < m->script_len) ? m->fail_errno[idx] : 0;
   if (!err)
      limit = UINT32_MAX;

   for (unsigned i = 0; i < limit; i++) {
      unsigned id;
      if (!mock_ring_read_pkt(m, &cons, k->prod_bytes, &id))
         break;
      assert(m->executed_count < 128);
      m->executed_ids[m->executed_count++] = id;
      __atomic_store_n(&m->progress->ring_cons, cons, __ATOMIC_RELEASE);
   }

   if (err) {
      errno = err;
      return -1;
   }
   assert(cons == k->prod_bytes);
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
   q->ring = ring_buf;
   q->progress = progress;

   m->progress = progress;
   m->ring = ring_buf;
   m->ring_bytes = TEST_RING_BYTES;
}

static void
teardown_device_and_queue(struct agx_device *dev)
{
   /* Avoid munmap on stack-allocated test buffers. */
   dev->aurora_v2->queues[0].active = false;
   dev->aurora_v2->queues[0].ring = NULL;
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

/* The next submission runs its own packets only: ids 0..count-1 appended
 * after `before` executed ones. */
static void
check_next_submit_runs_alone(struct agx_device *dev, struct mock_kick_ctx *m,
                             struct drm_asahi_sync *syncs, uint32_t in_count,
                             uint32_t out_count)
{
   const unsigned before = m->executed_count;
   assert(submit_n(dev, 2, syncs, in_count, out_count) == 0);
   assert(m->executed_count == before + 2);
   assert(m->executed_ids[before] == 0 && m->executed_ids[before + 1] == 1);
   assert(dev->aurora_v2->queues[0].prod_bytes == m->progress->ring_cons);
}

/* 1. One KICK carries a whole submission, however many packets, with its in-
 *    and out-syncs. */
static void
test_single_kick(void)
{
   struct agx_device dev;
   struct drm_aurora_queue_progress progress;
   uint8_t ring_buf[TEST_RING_BYTES];
   struct mock_kick_ctx m;
   setup_device_and_queue(&dev, &progress, ring_buf, &m);

   struct drm_asahi_sync syncs[3] = {
      {.sync_type = DRM_ASAHI_SYNC_SYNCOBJ, .handle = 10},
      {.sync_type = DRM_ASAHI_SYNC_SYNCOBJ, .handle = 11},
      {.sync_type = DRM_ASAHI_SYNC_TIMELINE_SYNCOBJ, .handle = 12, .timeline_value = 3},
   };
   assert(submit_n(&dev, 40, syncs, 1, 2) == 0);
   assert(m.kick_calls == 1);
   assert(m.last_in_sync_count == 1 && m.last_out_sync_count == 2);
   assert(m.executed_count == 40);
   for (unsigned i = 0; i < 40; i++)
      assert(m.executed_ids[i] == i);
   assert(dev.aurora_v2->queues[0].prod_bytes == progress.ring_cons);

   /* A submission without commands still kicks, for its syncs. */
   assert(submit_n(&dev, 0, syncs, 1, 2) == 0);
   assert(m.kick_calls == 2 && m.executed_count == 40);
   assert(m.last_in_sync_count == 1 && m.last_out_sync_count == 2);

   teardown_device_and_queue(&dev);
}

/* 2. A refusal (ENOMEM, ENOSPC) commits nothing: the producer offset rewinds,
 *    the errno is kept, nothing signals the out-syncs, the VM is not marked
 *    failed and the queue stays usable. */
static void
test_refusal(int err)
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
   m.fail_errno[0] = err;

   assert(submit_n(&dev, 4, syncs, 0, 2) == -1);
   assert(errno == err);
   assert(m.kick_calls == 1);
   int32_t vm_err = 0;
   assert(!agx_aurora_v2_vm_failed(&dev, &vm_err));
   assert(dev.aurora_v2->queues[0].prod_bytes == 0);
   assert(m.executed_count == 0);

   check_next_submit_runs_alone(&dev, &m, syncs, 0, 2);
   teardown_device_and_queue(&dev);
}

/* 3. A failure after part of the submission committed: the producer offset
 *    resyncs to ring_cons so the dropped packets never run, and a refusal
 *    errno becomes EIO (the kernel already reports it so; Mesa holds to it
 *    whatever the kernel says). The out-syncs carry the kernel's failed fence:
 *    Mesa signals nothing itself. */
static void
test_partial_failure(int err, unsigned total, unsigned committed)
{
   struct agx_device dev;
   struct drm_aurora_queue_progress progress;
   uint8_t ring_buf[TEST_RING_BYTES];
   struct mock_kick_ctx m;
   setup_device_and_queue(&dev, &progress, ring_buf, &m);

   struct drm_asahi_sync syncs[3] = {
      {.sync_type = DRM_ASAHI_SYNC_SYNCOBJ, .handle = 10},
      {.sync_type = DRM_ASAHI_SYNC_SYNCOBJ, .handle = 41},
      {.sync_type = DRM_ASAHI_SYNC_TIMELINE_SYNCOBJ, .handle = 42, .timeline_value = 12},
   };
   m.script_len = 1;
   m.commit_pkts[0] = committed;
   m.fail_errno[0] = err;

   assert(submit_n(&dev, total, syncs, 1, 2) == -1);
   assert(errno == ((err == ENOMEM || err == ENOSPC) ? EIO : err));
   assert(m.kick_calls == 1);
   assert(m.last_in_sync_count == 1 && m.last_out_sync_count == 2);
   assert(m.executed_count == committed);
   assert(dev.aurora_v2->queues[0].prod_bytes == progress.ring_cons);
   assert((progress.ring_cons > 0) == (committed > 0));

   check_next_submit_runs_alone(&dev, &m, syncs, 1, 2);
   teardown_device_and_queue(&dev);
}

/* 4. EAGAIN after a partial commit is retried with the same arguments and
 *    goes on from ring_cons: every packet runs once and the syncs travel
 *    with each call. */
static void
test_retry_goes_on(void)
{
   struct agx_device dev;
   struct drm_aurora_queue_progress progress;
   uint8_t ring_buf[TEST_RING_BYTES];
   struct mock_kick_ctx m;
   setup_device_and_queue(&dev, &progress, ring_buf, &m);

   struct drm_asahi_sync syncs[2] = {
      {.sync_type = DRM_ASAHI_SYNC_SYNCOBJ, .handle = 10},
      {.sync_type = DRM_ASAHI_SYNC_SYNCOBJ, .handle = 55},
   };
   m.script_len = 2;
   m.commit_pkts[0] = 32;
   m.fail_errno[0] = EAGAIN;
   m.commit_pkts[1] = 0;
   m.fail_errno[1] = EINTR;

   assert(submit_n(&dev, 40, syncs, 1, 1) == 0);
   assert(m.kick_calls == 3);
   assert(m.last_in_sync_count == 1 && m.last_out_sync_count == 1);
   assert(m.executed_count == 40);
   for (unsigned i = 0; i < 40; i++)
      assert(m.executed_ids[i] == i);
   assert(dev.aurora_v2->queues[0].prod_bytes == progress.ring_cons);

   teardown_device_and_queue(&dev);
}

/* Command-stream builder for mixed SET_COMPUTE_RESOURCES / COMPUTE streams. */
struct cmd_stream {
   uint8_t buf[16384];
   size_t size;
};

static void
stream_push(struct cmd_stream *cs, uint16_t type, const void *payload,
            uint16_t size)
{
   struct drm_asahi_cmd_header hdr = {
      .cmd_type = type,
      .size = size,
      .vdm_barrier = DRM_ASAHI_BARRIER_NONE,
      .cdm_barrier = DRM_ASAHI_BARRIER_NONE,
   };
   assert(cs->size + sizeof(hdr) + size <= sizeof(cs->buf));
   memcpy(cs->buf + cs->size, &hdr, sizeof(hdr));
   cs->size += sizeof(hdr);
   if (size)
      memcpy(cs->buf + cs->size, payload, size);
   cs->size += size;
}

static void
stream_compute(struct cmd_stream *cs, unsigned i)
{
   struct drm_asahi_cmd_compute c = {
      .cdm_ctrl_stream_base = 0x10000ull + i * 0x100ull,
      .cdm_ctrl_stream_end = 0x10080ull + i * 0x100ull,
   };
   stream_push(cs, DRM_ASAHI_CMD_COMPUTE, &c, sizeof(c));
}

static int
submit_stream(struct agx_device *dev, const struct cmd_stream *cs)
{
   struct drm_asahi_submit sub = {
      .queue_id = 7,
      .cmdbuf_size = (uint32_t)cs->size,
      .cmdbuf = (uintptr_t)cs->buf,
   };
   return agx_aurora_v2_ops.submit(dev, &sub, NULL);
}

static struct drm_asahi_compute_program
test_program(unsigned i)
{
   return (struct drm_asahi_compute_program){
      .primary_bytes = 256 * (i + 1),
      .secondary_bytes = 16 * i,
      .linked_bytes = 8 * i,
      .minimum_primary_bytes = 64 * i,
      .threadgroup_bytes = 1024 * i,
      .threads = 32 * (i + 1),
   };
}

/* Decoded view of one compute packet in the (unwrapped) test ring. */
struct ring_compute {
   uint32_t size;
   bool has_resources;
   struct drm_aurora_sub_hdr sub;
   struct drm_aurora_compute_program progs[512];
};

static uint32_t
ring_read_compute(const uint8_t *ring, uint32_t off, struct ring_compute *out)
{
   struct drm_aurora_pkt_hdr hdr;
   memset(out, 0, sizeof(*out));
   memcpy(&hdr, ring + off, sizeof(hdr));
   assert(hdr.type == DRM_AURORA_PKT_COMPUTE && hdr.flags == 0);
   assert(hdr.size_bytes % 8 == 0 && hdr.size_bytes <= DRM_AURORA_MAX_PKT_BYTES);
   out->size = hdr.size_bytes;
   uint32_t p = off + sizeof(hdr) + sizeof(struct drm_aurora_pkt_compute);
   while (p < off + hdr.size_bytes) {
      struct drm_aurora_sub_hdr sub;
      memcpy(&sub, ring + p, sizeof(sub));
      assert(sub.size_bytes % 8 == 0 && p + sub.size_bytes <= off + hdr.size_bytes);
      if (sub.type == DRM_AURORA_SUB_RESOURCES) {
         assert(!out->has_resources);
         out->has_resources = true;
         out->sub = sub;
         assert(sub.count <= 512);
         assert(sub.size_bytes == sizeof(sub) + sub.count * sizeof(out->progs[0]));
         memcpy(out->progs, ring + p + sizeof(sub),
                sub.count * sizeof(out->progs[0]));
      }
      p += sub.size_bytes;
   }
   assert(p == off + hdr.size_bytes);
   return off + hdr.size_bytes;
}

static void
check_resources(const struct ring_compute *rc, unsigned count)
{
   assert(rc->has_resources);
   assert(rc->sub.count == count);
   assert(rc->sub.size_bytes == sizeof(struct drm_aurora_sub_hdr) +
                                   count * sizeof(struct drm_aurora_compute_program));
   for (unsigned i = 0; i < count; i++) {
      const struct drm_asahi_compute_program want = test_program(i);
      const struct drm_aurora_compute_program *got = &rc->progs[i];
      assert(got->primary_bytes == want.primary_bytes);
      assert(got->secondary_bytes == want.secondary_bytes);
      assert(got->linked_bytes == want.linked_bytes);
      assert(got->minimum_primary_bytes == want.minimum_primary_bytes);
      assert(got->threadgroup_bytes == want.threadgroup_bytes);
      assert(got->threads == want.threads);
      assert(got->flags == 0 && got->pad == 0);
   }
}

/* 5. SET_COMPUTE_RESOURCES applies to every following compute command of the
 *    submit until the next one replaces it; an empty list clears it. */
static void
test_compute_resources_emission(void)
{
   struct agx_device dev;
   struct drm_aurora_queue_progress progress;
   uint8_t ring_buf[TEST_RING_BYTES];
   struct mock_kick_ctx m;
   setup_device_and_queue(&dev, &progress, ring_buf, &m);
   dev.aurora_v2->info.feat_compat = DRM_AURORA_FEAT_COMPUTE_RESOURCES;

   static struct cmd_stream cs;
   memset(&cs, 0, sizeof(cs));
   struct drm_asahi_compute_program progs[3] = {
      test_program(0), test_program(1), test_program(2)};
   stream_push(&cs, DRM_ASAHI_SET_COMPUTE_RESOURCES, progs, 2 * sizeof(progs[0]));
   stream_compute(&cs, 0);
   stream_compute(&cs, 1);
   stream_push(&cs, DRM_ASAHI_SET_COMPUTE_RESOURCES, progs, sizeof(progs));
   stream_compute(&cs, 2);
   stream_push(&cs, DRM_ASAHI_SET_COMPUTE_RESOURCES, NULL, 0);
   stream_compute(&cs, 3);

   assert(submit_stream(&dev, &cs) == 0);
   assert(m.executed_count == 4);
   for (unsigned i = 0; i < 4; i++)
      assert(m.executed_ids[i] == i);

   struct ring_compute rc;
   uint32_t off = 0;
   const uint32_t base = sizeof(struct drm_aurora_pkt_hdr) +
                         sizeof(struct drm_aurora_pkt_compute);
   for (unsigned i = 0; i < 2; i++) {
      off = ring_read_compute(ring_buf, off, &rc);
      check_resources(&rc, 2);
      assert(rc.size == base + rc.sub.size_bytes);
   }
   off = ring_read_compute(ring_buf, off, &rc);
   check_resources(&rc, 3);
   off = ring_read_compute(ring_buf, off, &rc);
   assert(!rc.has_resources && rc.size == base);
   assert(off == dev.aurora_v2->queues[0].prod_bytes);
   assert(off == progress.ring_cons);

   teardown_device_and_queue(&dev);
}

/* 6. Program lists the kernel cannot take are refused before anything is
 *    written: no feature bit, a malformed list, or more programs than one
 *    packet holds. The largest list that fits is accepted. */
static void
test_compute_resources_refusals(void)
{
   struct agx_device dev;
   struct drm_aurora_queue_progress progress;
   uint8_t ring_buf[TEST_RING_BYTES];
   struct mock_kick_ctx m;
   static struct cmd_stream cs;
   static struct drm_asahi_compute_program many[512];
   for (unsigned i = 0; i < 512; i++)
      many[i] = test_program(i);

   /* Without DRM_AURORA_FEAT_COMPUTE_RESOURCES. An empty list is a no-op. */
   setup_device_and_queue(&dev, &progress, ring_buf, &m);
   memset(&cs, 0, sizeof(cs));
   stream_push(&cs, DRM_ASAHI_SET_COMPUTE_RESOURCES, many, sizeof(many[0]));
   stream_compute(&cs, 0);
   assert(submit_stream(&dev, &cs) == -1 && errno == EINVAL);
   assert(dev.aurora_v2->queues[0].prod_bytes == 0);
   assert(m.kick_calls == 0);
   memset(&cs, 0, sizeof(cs));
   stream_push(&cs, DRM_ASAHI_SET_COMPUTE_RESOURCES, NULL, 0);
   stream_compute(&cs, 0);
   assert(submit_stream(&dev, &cs) == 0 && m.executed_count == 1);
   teardown_device_and_queue(&dev);

   setup_device_and_queue(&dev, &progress, ring_buf, &m);
   dev.aurora_v2->info.feat_compat = DRM_AURORA_FEAT_COMPUTE_RESOURCES;

   /* A list that is not a whole number of programs. */
   memset(&cs, 0, sizeof(cs));
   stream_push(&cs, DRM_ASAHI_SET_COMPUTE_RESOURCES, many, sizeof(many[0]) + 4);
   stream_compute(&cs, 0);
   assert(submit_stream(&dev, &cs) == -1 && errno == EINVAL);
   assert(dev.aurora_v2->queues[0].prod_bytes == 0 && m.kick_calls == 0);

   /* The most programs one packet holds, then one more. */
   const unsigned fit =
      (DRM_AURORA_MAX_PKT_BYTES - sizeof(struct drm_aurora_pkt_hdr) -
       sizeof(struct drm_aurora_pkt_compute) - sizeof(struct drm_aurora_sub_hdr)) /
      sizeof(struct drm_aurora_compute_program);
   assert(fit == 509);
   memset(&cs, 0, sizeof(cs));
   stream_compute(&cs, 0);
   stream_push(&cs, DRM_ASAHI_SET_COMPUTE_RESOURCES, many, (fit + 1) * sizeof(many[0]));
   stream_compute(&cs, 1);
   assert(submit_stream(&dev, &cs) == -1 && errno == EINVAL);
   assert(dev.aurora_v2->queues[0].prod_bytes == 0 && m.kick_calls == 0);

   memset(&cs, 0, sizeof(cs));
   stream_push(&cs, DRM_ASAHI_SET_COMPUTE_RESOURCES, many, fit * sizeof(many[0]));
   stream_compute(&cs, 0);
   assert(submit_stream(&dev, &cs) == 0 && m.executed_count == 1);
   struct ring_compute rc;
   assert(ring_read_compute(ring_buf, 0, &rc) == dev.aurora_v2->queues[0].prod_bytes);
   check_resources(&rc, fit);
   assert(rc.size <= DRM_AURORA_MAX_PKT_BYTES);

   teardown_device_and_queue(&dev);
}

/* 7. DRM_ASAHI_FEATURE_COMPUTE_RESOURCES follows the kernel's feat_compat bit. */
static void
test_compute_resources_feature(void)
{
   for (unsigned with = 0; with < 2; with++) {
      struct agx_device dev;
      struct drm_aurora_queue_progress progress;
      uint8_t ring_buf[TEST_RING_BYTES];
      struct mock_kick_ctx m;
      setup_device_and_queue(&dev, &progress, ring_buf, &m);
      m.info.size = sizeof(m.info);
      m.info.gpu_generation = 17;
      m.info.gpu_variant = 'S';
      m.info.hal_generation = 300;
      m.info.feat_compat = with ? DRM_AURORA_FEAT_COMPUTE_RESOURCES : 0;

      struct drm_asahi_params_global params;
      assert(agx_aurora_v2_ops.get_params(&dev, &params, sizeof(params)) ==
             sizeof(params));
      assert(!!(params.features & DRM_ASAHI_FEATURE_COMPUTE_RESOURCES) == with);
      assert(!!(dev.aurora_v2->info.feat_compat &
                DRM_AURORA_FEAT_COMPUTE_RESOURCES) == with);
      teardown_device_and_queue(&dev);
   }
}

/* 8. DRM_ASAHI_FEATURE_COMPUTE_VISIBLE_COMPLETION follows the kernel's
 * DRM_AURORA_FEAT_COMPUTE_VISIBLE_COMPLETION, whatever the part: the kernel
 * reports it where stock does (Board::firmware_cross_waits). */
static void
test_visible_completion_feature(void)
{
   static const struct {
      uint32_t generation, variant, dies;
      uint64_t feat_compat;
      bool with;
   } cases[] = {
      {17, 'S', 1, DRM_AURORA_FEAT_COMPUTE_VISIBLE_COMPLETION, true}, /* M5 Pro */
      {17, 'C', 1, DRM_AURORA_FEAT_COMPUTE_VISIBLE_COMPLETION, true}, /* M5 Max */
      {17, 'D', 2, 0, false},                                         /* M5 Ultra */
      {17, 'S', 1, 0, false}, /* a kernel that waits on the host */
      {17, 'S', 1, DRM_AURORA_FEAT_COMPUTE_RESOURCES, false},
      {18, 'G', 1, DRM_AURORA_FEAT_COMPUTE_VISIBLE_COMPLETION, true},
   };

   for (unsigned i = 0; i < ARRAY_SIZE(cases); i++) {
      struct agx_device dev;
      struct drm_aurora_queue_progress progress;
      uint8_t ring_buf[TEST_RING_BYTES];
      struct mock_kick_ctx m;
      setup_device_and_queue(&dev, &progress, ring_buf, &m);
      m.info.size = sizeof(m.info);
      m.info.gpu_generation = cases[i].generation;
      m.info.gpu_variant = cases[i].variant;
      m.info.hal_generation = 300;
      m.info.num_dies = cases[i].dies;
      m.info.feat_compat = cases[i].feat_compat;

      struct drm_asahi_params_global params;
      assert(agx_aurora_v2_ops.get_params(&dev, &params, sizeof(params)) ==
             sizeof(params));
      assert(!!(params.features &
                DRM_ASAHI_FEATURE_COMPUTE_VISIBLE_COMPLETION) == cases[i].with);
      teardown_device_and_queue(&dev);
   }
}

/* 9. The render and compute flags the kernel takes reach the packets, and the
 *    backend reports the features that set them where stock's kernels do. */
static void
test_flags_and_features(void)
{
   struct agx_device dev;
   struct drm_aurora_queue_progress progress;
   uint8_t ring_buf[TEST_RING_BYTES];
   struct mock_kick_ctx m;
   setup_device_and_queue(&dev, &progress, ring_buf, &m);

   uint8_t cmdbuf[2 * sizeof(struct drm_asahi_cmd_header) +
                  sizeof(struct drm_asahi_cmd_render) +
                  sizeof(struct drm_asahi_cmd_compute)];
   size_t off = 0;
   struct drm_asahi_cmd_header rh = {
      .cmd_type = DRM_ASAHI_CMD_RENDER,
      .size = sizeof(struct drm_asahi_cmd_render),
      .vdm_barrier = DRM_ASAHI_BARRIER_NONE,
      .cdm_barrier = DRM_ASAHI_BARRIER_NONE,
   };
   struct drm_asahi_cmd_render r = {
      .flags = DRM_ASAHI_RENDER_VERTEX_SCRATCH |
               DRM_ASAHI_RENDER_NO_VERTEX_CLUSTERING |
               DRM_ASAHI_RENDER_WHOLE_ATTACHMENTS |
               DRM_ASAHI_RENDER_MESH_OUTPUT,
      .width_px = 64,
      .height_px = 64,
   };
   struct drm_asahi_cmd_header ch = {
      .cmd_type = DRM_ASAHI_CMD_COMPUTE,
      .size = sizeof(struct drm_asahi_cmd_compute),
      .vdm_barrier = DRM_ASAHI_BARRIER_NONE,
      .cdm_barrier = DRM_ASAHI_BARRIER_NONE,
   };
   struct drm_asahi_cmd_compute c = {
      .flags = DRM_ASAHI_COMPUTE_AS_BUILD,
      .cdm_ctrl_stream_base = 0x10000,
      .cdm_ctrl_stream_end = 0x10080,
   };
   memcpy(cmdbuf + off, &rh, sizeof(rh));
   off += sizeof(rh);
   memcpy(cmdbuf + off, &r, sizeof(r));
   off += sizeof(r);
   memcpy(cmdbuf + off, &ch, sizeof(ch));
   off += sizeof(ch);
   memcpy(cmdbuf + off, &c, sizeof(c));
   off += sizeof(c);
   struct drm_asahi_submit sub = {
      .queue_id = 7,
      .cmdbuf_size = (uint32_t)off,
      .cmdbuf = (uintptr_t)cmdbuf,
   };
   assert(agx_aurora_v2_ops.submit(&dev, &sub, NULL) == 0);

   struct drm_aurora_pkt_hdr hdr;
   struct drm_aurora_pkt_render rp;
   memcpy(&hdr, ring_buf, sizeof(hdr));
   memcpy(&rp, ring_buf + sizeof(hdr), sizeof(rp));
   assert(hdr.type == DRM_AURORA_PKT_RENDER);
   assert(rp.render_flags ==
          (DRM_AURORA_RENDER_VERTEX_SCRATCH |
           DRM_AURORA_RENDER_NO_VERTEX_CLUSTERING |
           DRM_AURORA_RENDER_WHOLE_ATTACHMENTS | DRM_AURORA_RENDER_MESH_OUTPUT));
   struct drm_aurora_pkt_hdr chdr;
   struct drm_aurora_pkt_compute cp;
   memcpy(&chdr, ring_buf + hdr.size_bytes, sizeof(chdr));
   memcpy(&cp, ring_buf + hdr.size_bytes + sizeof(chdr), sizeof(cp));
   assert(chdr.type == DRM_AURORA_PKT_COMPUTE);
   assert(cp.compute_flags == DRM_AURORA_COMPUTE_AS_BUILD);

   /* Bounded AS builds and mesh output below HAL300, whole-attachment renders
    * on HAL300 only. */
   const uint64_t below = DRM_ASAHI_FEATURE_BOUNDED_AS_BUILD |
                          DRM_ASAHI_FEATURE_RENDER_MESH_OUTPUT;
   const unsigned hals[] = {100, 200, 300};
   for (unsigned i = 0; i < ARRAY_SIZE(hals); i++) {
      m.info.size = sizeof(m.info);
      m.info.gpu_generation = hals[i] == 100 ? 15 : 17;
      m.info.hal_generation = hals[i];
      struct drm_asahi_params_global params;
      assert(agx_aurora_v2_ops.get_params(&dev, &params, sizeof(params)) ==
             sizeof(params));
      const bool m5 = hals[i] >= 300;
      assert((params.features & below) == (m5 ? 0 : below));
      assert(!!(params.features & DRM_ASAHI_FEATURE_WHOLE_ATTACHMENT_RENDERS) ==
             m5);
      assert(!(params.features & DRM_ASAHI_FEATURE_SCHEDULED_VERTEX_SCRATCH));
   }

   teardown_device_and_queue(&dev);
}

/* 9. A render naming a vertex or fragment helper program, or a compute
 *    command naming a helper, refuses the whole submission with EOPNOTSUPP:
 *    no packet reaches the ring, even one before it, no KICK is issued and
 *    the queue stays usable. Any nonzero word names a helper. */
static void
test_helper_refused(void)
{
   struct agx_device dev;
   struct drm_aurora_queue_progress progress;
   uint8_t ring_buf[TEST_RING_BYTES];
   static const uint8_t zero_ring[TEST_RING_BYTES];
   struct mock_kick_ctx m;
   static struct cmd_stream cs;
   setup_device_and_queue(&dev, &progress, ring_buf, &m);

   const struct drm_asahi_helper_program helpers[] = {
      {.binary = 0x4001},
      {.cfg = 1 << 16},
      {.data = 0x200000},
   };

   for (unsigned kind = 0; kind < 3; kind++) {
      for (unsigned i = 0; i < ARRAY_SIZE(helpers); i++) {
         memset(&cs, 0, sizeof(cs));
         stream_compute(&cs, 0);
         if (kind < 2) {
            struct drm_asahi_cmd_render r = {
               .width_px = 64,
               .height_px = 64,
               .layers = 1,
               .samples = 1,
            };
            if (kind == 0)
               r.vertex_helper = helpers[i];
            else
               r.fragment_helper = helpers[i];
            stream_push(&cs, DRM_ASAHI_CMD_RENDER, &r, sizeof(r));
         } else {
            struct drm_asahi_cmd_compute c = {
               .cdm_ctrl_stream_base = 0x10100,
               .cdm_ctrl_stream_end = 0x10180,
               .helper = helpers[i],
            };
            stream_push(&cs, DRM_ASAHI_CMD_COMPUTE, &c, sizeof(c));
         }
         stream_compute(&cs, 2);

         errno = 0;
         assert(submit_stream(&dev, &cs) == -1 && errno == EOPNOTSUPP);
         assert(m.kick_calls == 0 && m.executed_count == 0);
         assert(dev.aurora_v2->queues[0].prod_bytes == 0);
         assert(!memcmp(ring_buf, zero_ring, sizeof(ring_buf)));
      }
   }

   struct drm_asahi_sync syncs[1] = {
      {.sync_type = DRM_ASAHI_SYNC_SYNCOBJ, .handle = 10},
   };
   check_next_submit_runs_alone(&dev, &m, syncs, 0, 1);
   teardown_device_and_queue(&dev);
}

/* 11. DRM_ASAHI_COMPUTE_NO_QUERY_ACCESS reaches the kernel only when it takes
 *     the flag. */
static void
test_no_query_access(void)
{
   for (unsigned with = 0; with < 2; with++) {
      struct agx_device dev;
      struct drm_aurora_queue_progress progress;
      uint8_t ring_buf[TEST_RING_BYTES];
      struct mock_kick_ctx m;
      static struct cmd_stream cs;
      setup_device_and_queue(&dev, &progress, ring_buf, &m);
      dev.aurora_v2->info.feat_compat =
         with ? DRM_AURORA_FEAT_COMPUTE_NO_QUERY_ACCESS : 0;
      memset(&cs, 0, sizeof(cs));
      struct drm_asahi_cmd_compute c = {
         .flags = DRM_ASAHI_COMPUTE_NO_QUERY_ACCESS,
         .cdm_ctrl_stream_base = 0x10000ull,
         .cdm_ctrl_stream_end = 0x10080ull,
      };
      stream_push(&cs, DRM_ASAHI_CMD_COMPUTE, &c, sizeof(c));
      stream_compute(&cs, 1);
      assert(submit_stream(&dev, &cs) == 0 && m.executed_count == 2);

      struct drm_aurora_pkt_compute body[2];
      uint32_t off = 0;
      for (unsigned i = 0; i < 2; i++) {
         struct drm_aurora_pkt_hdr hdr;
         memcpy(&hdr, ring_buf + off, sizeof(hdr));
         memcpy(&body[i], ring_buf + off + sizeof(hdr), sizeof(body[i]));
         off += hdr.size_bytes;
      }
      assert(!!(body[0].compute_flags & DRM_AURORA_COMPUTE_NO_QUERY_ACCESS) == with);
      assert(!(body[1].compute_flags & DRM_AURORA_COMPUTE_NO_QUERY_ACCESS));
      teardown_device_and_queue(&dev);
   }
}

static void
stream_render(struct cmd_stream *cs, unsigned i)
{
   struct drm_asahi_cmd_render r = {
      .vdm_ctrl_stream_base = 0x20000ull + i * 0x100ull,
      .width_px = 64,
      .height_px = 64,
      .layers = 1,
      .samples = 1,
   };
   stream_push(cs, DRM_ASAHI_CMD_RENDER, &r, sizeof(r));
}

static struct drm_asahi_render_program
test_render_program(unsigned i)
{
   return (struct drm_asahi_render_program){
      .stage = i & 1,
      .primary_bytes = 128 * (i + 1),
      .secondary_bytes = 16 * i,
      .linked_bytes = 8 * i,
      .minimum_primary_bytes = 32 * i,
      .auxiliary_count = (i & 1) ? i : 0,
      .threadgroup_bytes = (i & 1) ? 256 * i : 0,
      .imageblock_bytes = (i & 1) ? 1024 * i : 0,
      .multisample_bytes = (i & 1) ? 64 * i : 0,
   };
}

/* Decoded view of one render packet in the (unwrapped) test ring. */
struct ring_render {
   uint32_t size;
   bool has_resources;
   struct drm_aurora_sub_hdr sub;
   struct drm_aurora_render_program progs[400];
   /* A DRM_AURORA_SUB_RENDER_PROGRAMS_V2 list instead. */
   bool has_v2;
   struct drm_aurora_render_program_v2 progs_v2[64];
   uint32_t att_count;
   struct drm_aurora_attachment att[DRM_AURORA_MAX_ATTACHMENTS];
};

static uint32_t
ring_read_render(const uint8_t *ring, uint32_t off, struct ring_render *out)
{
   struct drm_aurora_pkt_hdr hdr;
   memset(out, 0, sizeof(*out));
   memcpy(&hdr, ring + off, sizeof(hdr));
   assert(hdr.type == DRM_AURORA_PKT_RENDER && hdr.flags == 0);
   assert(hdr.size_bytes % 8 == 0 && hdr.size_bytes <= DRM_AURORA_MAX_PKT_BYTES);
   out->size = hdr.size_bytes;
   uint32_t p = off + sizeof(hdr) + sizeof(struct drm_aurora_pkt_render);
   while (p < off + hdr.size_bytes) {
      struct drm_aurora_sub_hdr sub;
      memcpy(&sub, ring + p, sizeof(sub));
      assert(sub.size_bytes % 8 == 0 && p + sub.size_bytes <= off + hdr.size_bytes);
      if (sub.type == DRM_AURORA_SUB_RESOURCES) {
         assert(!out->has_resources);
         out->has_resources = true;
         out->sub = sub;
         assert(sub.count <= 400);
         assert(sub.size_bytes == sizeof(sub) + sub.count * sizeof(out->progs[0]));
         memcpy(out->progs, ring + p + sizeof(sub),
                sub.count * sizeof(out->progs[0]));
      } else if (sub.type == DRM_AURORA_SUB_RENDER_PROGRAMS_V2) {
         assert(!out->has_resources && !out->has_v2);
         out->has_v2 = true;
         out->sub = sub;
         assert(sub.count <= 64);
         assert(sub.size_bytes ==
                sizeof(sub) + sub.count * sizeof(out->progs_v2[0]));
         memcpy(out->progs_v2, ring + p + sizeof(sub),
                sub.count * sizeof(out->progs_v2[0]));
      } else if (sub.type == DRM_AURORA_SUB_ATTACHMENTS) {
         assert(!out->att_count && sub.count >= 1 &&
                sub.count <= DRM_AURORA_MAX_ATTACHMENTS);
         assert(sub.size_bytes == sizeof(sub) + sub.count * sizeof(out->att[0]));
         out->att_count = sub.count;
         memcpy(out->att, ring + p + sizeof(sub),
                sub.count * sizeof(out->att[0]));
      }
      p += sub.size_bytes;
   }
   assert(p == off + hdr.size_bytes);
   return off + hdr.size_bytes;
}

static void
check_render_resources(const struct ring_render *rr, unsigned count)
{
   assert(rr->has_resources);
   assert(rr->sub.count == count);
   for (unsigned i = 0; i < count; i++) {
      const struct drm_asahi_render_program want = test_render_program(i);
      const struct drm_aurora_render_program *got = &rr->progs[i];
      assert(got->stage == want.stage);
      assert(got->primary_bytes == want.primary_bytes);
      assert(got->secondary_bytes == want.secondary_bytes);
      assert(got->linked_bytes == want.linked_bytes);
      assert(got->minimum_primary_bytes == want.minimum_primary_bytes);
      assert(got->auxiliary_count == want.auxiliary_count);
      assert(got->threadgroup_bytes == want.threadgroup_bytes);
      assert(got->imageblock_bytes == want.imageblock_bytes);
      assert(got->multisample_bytes == want.multisample_bytes);
      assert(got->flags == 0);
   }
}

/* 12. SET_RENDER_RESOURCES applies to every following render command of the
 *     submit until the next one replaces it; an empty list clears it. It is
 *     refused without DRM_AURORA_FEAT_RENDER_RESOURCES, or when malformed. */
static void
test_render_resources(void)
{
   struct agx_device dev;
   struct drm_aurora_queue_progress progress;
   uint8_t ring_buf[TEST_RING_BYTES];
   struct mock_kick_ctx m;
   static struct cmd_stream cs;
   struct drm_asahi_render_program progs[3] = {
      test_render_program(0), test_render_program(1), test_render_program(2)};

   setup_device_and_queue(&dev, &progress, ring_buf, &m);
   memset(&cs, 0, sizeof(cs));
   stream_push(&cs, DRM_ASAHI_SET_RENDER_RESOURCES, progs, sizeof(progs[0]));
   stream_render(&cs, 0);
   assert(submit_stream(&dev, &cs) == -1 && errno == EINVAL);
   assert(dev.aurora_v2->queues[0].prod_bytes == 0 && m.kick_calls == 0);
   teardown_device_and_queue(&dev);

   setup_device_and_queue(&dev, &progress, ring_buf, &m);
   dev.aurora_v2->info.feat_compat = DRM_AURORA_FEAT_RENDER_RESOURCES;
   memset(&cs, 0, sizeof(cs));
   stream_push(&cs, DRM_ASAHI_SET_RENDER_RESOURCES, progs, sizeof(progs[0]) + 4);
   stream_render(&cs, 0);
   assert(submit_stream(&dev, &cs) == -1 && errno == EINVAL);
   assert(dev.aurora_v2->queues[0].prod_bytes == 0 && m.kick_calls == 0);

   memset(&cs, 0, sizeof(cs));
   stream_push(&cs, DRM_ASAHI_SET_RENDER_RESOURCES, progs, 2 * sizeof(progs[0]));
   stream_render(&cs, 0);
   stream_compute(&cs, 1);
   stream_render(&cs, 2);
   stream_push(&cs, DRM_ASAHI_SET_RENDER_RESOURCES, progs, sizeof(progs));
   stream_render(&cs, 3);
   stream_push(&cs, DRM_ASAHI_SET_RENDER_RESOURCES, NULL, 0);
   stream_render(&cs, 4);
   assert(submit_stream(&dev, &cs) == 0);
   assert(m.executed_count == 5);

   const uint32_t base = sizeof(struct drm_aurora_pkt_hdr) +
                         sizeof(struct drm_aurora_pkt_render);
   struct ring_render rr;
   struct ring_compute rc;
   uint32_t off = ring_read_render(ring_buf, 0, &rr);
   check_render_resources(&rr, 2);
   assert(rr.size == base + rr.sub.size_bytes);
   /* Compute packets keep their own list: none here. */
   off = ring_read_compute(ring_buf, off, &rc);
   assert(!rc.has_resources);
   off = ring_read_render(ring_buf, off, &rr);
   check_render_resources(&rr, 2);
   off = ring_read_render(ring_buf, off, &rr);
   check_render_resources(&rr, 3);
   off = ring_read_render(ring_buf, off, &rr);
   assert(!rr.has_resources && rr.size == base);
   assert(off == dev.aurora_v2->queues[0].prod_bytes);

   teardown_device_and_queue(&dev);
}

/* 13. DRM_ASAHI_FEATURE_RENDER_RESOURCES follows the kernel's feat_compat bit,
 *     never its V2, which has a bit of its own (16). */
static void
test_render_resources_feature(void)
{
   for (unsigned with = 0; with < 2; with++) {
      struct agx_device dev;
      struct drm_aurora_queue_progress progress;
      uint8_t ring_buf[TEST_RING_BYTES];
      struct mock_kick_ctx m;
      setup_device_and_queue(&dev, &progress, ring_buf, &m);
      m.info.size = sizeof(m.info);
      m.info.gpu_generation = 17;
      m.info.gpu_variant = 'S';
      m.info.hal_generation = 300;
      m.info.feat_compat = with ? DRM_AURORA_FEAT_RENDER_RESOURCES : 0;

      struct drm_asahi_params_global params;
      assert(agx_aurora_v2_ops.get_params(&dev, &params, sizeof(params)) ==
             sizeof(params));
      assert(!!(params.features & DRM_ASAHI_FEATURE_RENDER_RESOURCES) == with);
      assert(!(params.features & DRM_ASAHI_FEATURE_RENDER_RESOURCES_V2));
      teardown_device_and_queue(&dev);
   }
}

/* 14. Compressed multisample depth and stencil follow the kernel's
 *     DRM_AURORA_FEAT_MSAA_ZLS_COMPRESSION, both of stock's bits at once. */
static void
test_msaa_zls_compression_feature(void)
{
   const uint64_t msaa = DRM_ASAHI_FEATURE_M5_DEPTH_MSAA_COMPRESSION |
                         DRM_ASAHI_FEATURE_M5_STENCIL_MSAA_COMPRESSION;

   for (unsigned with = 0; with < 2; with++) {
      struct agx_device dev;
      struct drm_aurora_queue_progress progress;
      uint8_t ring_buf[TEST_RING_BYTES];
      struct mock_kick_ctx m;
      setup_device_and_queue(&dev, &progress, ring_buf, &m);
      m.info.size = sizeof(m.info);
      m.info.gpu_generation = 17;
      m.info.gpu_variant = 'S';
      m.info.hal_generation = 300;
      m.info.feat_compat = with ? DRM_AURORA_FEAT_MSAA_ZLS_COMPRESSION
                                : DRM_AURORA_FEAT_RENDER_RESOURCES;

      struct drm_asahi_params_global params;
      assert(agx_aurora_v2_ops.get_params(&dev, &params, sizeof(params)) ==
             sizeof(params));
      assert((params.features & msaa) == (with ? msaa : 0));
      teardown_device_and_queue(&dev);
   }
}

/* 15. The VM error word stands for stock's VM status mirror: with
 *     DRM_AURORA_FEAT_VM_STATUS_ERROR the backend reports
 *     DRM_ASAHI_FEATURE_VM_STATUS_MIRROR, and the word is the error of this
 *     device's VM status page. */
static void
test_vm_error_word(void)
{
   for (unsigned with = 0; with < 2; with++) {
      struct agx_device dev;
      struct drm_aurora_queue_progress progress;
      uint8_t ring_buf[TEST_RING_BYTES];
      struct mock_kick_ctx m;
      setup_device_and_queue(&dev, &progress, ring_buf, &m);
      m.info.size = sizeof(m.info);
      m.info.gpu_generation = 17;
      m.info.gpu_variant = 'S';
      m.info.hal_generation = 300;
      m.info.feat_compat = with ? DRM_AURORA_FEAT_VM_STATUS_ERROR
                                : DRM_AURORA_FEAT_MSAA_ZLS_COMPRESSION;

      struct drm_asahi_params_global params;
      assert(agx_aurora_v2_ops.get_params(&dev, &params, sizeof(params)) ==
             sizeof(params));
      assert(!!(params.features & DRM_ASAHI_FEATURE_VM_STATUS_MIRROR) == with);

      struct drm_aurora_vm_status_page page = {0};
      dev.vm_id = 3;
      dev.aurora_v2->vm_status = &page;
      dev.aurora_v2->vm_status_vm_id = 3;
      assert(agx_vm_status_word(&dev) == (with ? &page.error : NULL));
      /* Another VM's page is not this device's. */
      dev.aurora_v2->vm_status_vm_id = 4;
      assert(agx_vm_status_word(&dev) == NULL);
      dev.aurora_v2->vm_status = NULL;
      teardown_device_and_queue(&dev);
   }
}

/* 16. Version-2 render programs (mesh, object and task stages): the features
 *     follow the kernel's bits; SET_RENDER_RESOURCES_V2 reaches the following
 *     render packets as DRM_AURORA_SUB_RENDER_PROGRAMS_V2 entries until a
 *     version-1 list replaces it; without the bit it is refused, and an entry
 *     with render-stage ray-query scratch or intersection tables is refused
 *     with EOPNOTSUPP, before any packet is written. */
static void
test_render_resources_v2(void)
{
   for (unsigned bits = 0; bits < 4; bits++) {
      struct agx_device dev;
      struct drm_aurora_queue_progress progress;
      uint8_t ring_buf[TEST_RING_BYTES];
      struct mock_kick_ctx m;
      setup_device_and_queue(&dev, &progress, ring_buf, &m);
      m.info.size = sizeof(m.info);
      m.info.gpu_generation = 17;
      m.info.gpu_variant = 'S';
      m.info.hal_generation = 300;
      m.info.feat_compat =
         ((bits & 1) ? DRM_AURORA_FEAT_RENDER_RESOURCES_V2 : 0) |
         ((bits & 2) ? DRM_AURORA_FEAT_TASK_MESH_STORAGE : 0);
      struct drm_asahi_params_global params;
      assert(agx_aurora_v2_ops.get_params(&dev, &params, sizeof(params)) ==
             sizeof(params));
      assert(!!(params.features & DRM_ASAHI_FEATURE_RENDER_RESOURCES_V2) ==
             !!(bits & 1));
      assert(!!(params.features & DRM_ASAHI_FEATURE_TASK_MESH_STORAGE) ==
             !!(bits & 2));
      teardown_device_and_queue(&dev);
   }

   struct drm_asahi_render_program_v2 progs[3] = {
      {.legacy = test_render_program(1)},
      {.legacy = {.stage = 0, .primary_bytes = 256, .threadgroup_bytes = 4096},
       .threads = 64,
       .usage_flags = DRM_ASAHI_RENDER_PROGRAM_MESH},
      {.legacy = {.stage = 0, .primary_bytes = 128},
       .threads = 32,
       .usage_flags = DRM_ASAHI_RENDER_PROGRAM_OBJECT |
                      DRM_ASAHI_RENDER_PROGRAM_TASK},
   };
   struct drm_asahi_render_program legacy[2] = {test_render_program(0),
                                                test_render_program(1)};
   struct agx_device dev;
   struct drm_aurora_queue_progress progress;
   uint8_t ring_buf[TEST_RING_BYTES];
   struct mock_kick_ctx m;
   static struct cmd_stream cs;

   setup_device_and_queue(&dev, &progress, ring_buf, &m);
   dev.aurora_v2->info.feat_compat = DRM_AURORA_FEAT_RENDER_RESOURCES;
   memset(&cs, 0, sizeof(cs));
   stream_push(&cs, DRM_ASAHI_SET_RENDER_RESOURCES_V2, progs, sizeof(progs));
   stream_render(&cs, 0);
   assert(submit_stream(&dev, &cs) == -1 && errno == EINVAL);
   assert(dev.aurora_v2->queues[0].prod_bytes == 0 && m.kick_calls == 0);
   teardown_device_and_queue(&dev);

   setup_device_and_queue(&dev, &progress, ring_buf, &m);
   dev.aurora_v2->info.feat_compat = DRM_AURORA_FEAT_RENDER_RESOURCES |
                                     DRM_AURORA_FEAT_RENDER_RESOURCES_V2 |
                                     DRM_AURORA_FEAT_TASK_MESH_STORAGE;
   struct drm_asahi_render_program_v2 rq = progs[1];
   rq.usage_flags |= DRM_ASAHI_RENDER_PROGRAM_SCS;
   rq.scs_layout = 0x1234;
   memset(&cs, 0, sizeof(cs));
   stream_push(&cs, DRM_ASAHI_SET_RENDER_RESOURCES_V2, &rq, sizeof(rq));
   stream_render(&cs, 0);
   assert(submit_stream(&dev, &cs) == -1 && errno == EOPNOTSUPP);
   assert(dev.aurora_v2->queues[0].prod_bytes == 0 && m.kick_calls == 0);
   struct drm_asahi_render_program_v2 table = progs[2];
   table.intersection_pool = 0x40000;
   memset(&cs, 0, sizeof(cs));
   stream_push(&cs, DRM_ASAHI_SET_RENDER_RESOURCES_V2, &table, sizeof(table));
   stream_render(&cs, 0);
   assert(submit_stream(&dev, &cs) == -1 && errno == EOPNOTSUPP);
   assert(dev.aurora_v2->queues[0].prod_bytes == 0 && m.kick_calls == 0);

   memset(&cs, 0, sizeof(cs));
   stream_push(&cs, DRM_ASAHI_SET_RENDER_RESOURCES_V2, progs, sizeof(progs));
   stream_render(&cs, 0);
   stream_render(&cs, 1);
   stream_push(&cs, DRM_ASAHI_SET_RENDER_RESOURCES, legacy, sizeof(legacy));
   stream_render(&cs, 2);
   assert(submit_stream(&dev, &cs) == 0);
   assert(m.executed_count == 3);

   struct ring_render rr;
   uint32_t off = 0;
   for (unsigned r = 0; r < 2; r++) {
      off = ring_read_render(ring_buf, off, &rr);
      assert(rr.has_v2 && !rr.has_resources && rr.sub.count == 3);
      for (unsigned i = 0; i < 3; i++) {
         const struct drm_aurora_render_program_v2 *got = &rr.progs_v2[i];
         const struct drm_asahi_render_program *want = &progs[i].legacy;
         assert(got->legacy.stage == want->stage);
         assert(got->legacy.primary_bytes == want->primary_bytes);
         assert(got->legacy.secondary_bytes == want->secondary_bytes);
         assert(got->legacy.linked_bytes == want->linked_bytes);
         assert(got->legacy.minimum_primary_bytes == want->minimum_primary_bytes);
         assert(got->legacy.auxiliary_count == want->auxiliary_count);
         assert(got->legacy.threadgroup_bytes == want->threadgroup_bytes);
         assert(got->legacy.imageblock_bytes == want->imageblock_bytes);
         assert(got->legacy.multisample_bytes == want->multisample_bytes);
         assert(got->legacy.flags == 0);
         assert(got->threads == progs[i].threads);
         assert(got->usage_flags == progs[i].usage_flags);
      }
   }
   off = ring_read_render(ring_buf, off, &rr);
   check_render_resources(&rr, 2);
   assert(!rr.has_v2);
   assert(off == dev.aurora_v2->queues[0].prod_bytes);
   teardown_device_and_queue(&dev);
}

/* 17. SET_FRAGMENT_ATTACHMENTS applies to every following render command of
 *     the submit until the next one replaces it, carried as
 *     DRM_AURORA_SUB_ATTACHMENTS only with DRM_AURORA_FEAT_RENDER_ATTACHMENTS;
 *     without it nothing is sent, as before. More attachments than the kernel
 *     takes are refused. */
static void
test_render_attachments(void)
{
   struct agx_device dev;
   struct drm_aurora_queue_progress progress;
   uint8_t ring_buf[TEST_RING_BYTES];
   struct mock_kick_ctx m;
   static struct cmd_stream cs;
   struct drm_asahi_attachment att[DRM_AURORA_MAX_ATTACHMENTS + 1];
   for (unsigned i = 0; i < ARRAY_SIZE(att); i++) {
      att[i] = (struct drm_asahi_attachment){
         .pointer = 0x100000ull * (i + 1),
         .size = 0x1000ull * (i + 1),
      };
   }
   const uint32_t base = sizeof(struct drm_aurora_pkt_hdr) +
                         sizeof(struct drm_aurora_pkt_render);

   for (unsigned with = 0; with < 2; with++) {
      setup_device_and_queue(&dev, &progress, ring_buf, &m);
      dev.aurora_v2->info.feat_compat =
         with ? DRM_AURORA_FEAT_RENDER_ATTACHMENTS : 0;
      memset(&cs, 0, sizeof(cs));
      stream_push(&cs, DRM_ASAHI_SET_FRAGMENT_ATTACHMENTS, att,
                  2 * sizeof(att[0]));
      stream_render(&cs, 0);
      stream_compute(&cs, 1);
      stream_render(&cs, 2);
      stream_push(&cs, DRM_ASAHI_SET_FRAGMENT_ATTACHMENTS, NULL, 0);
      stream_render(&cs, 3);
      assert(submit_stream(&dev, &cs) == 0);
      assert(m.executed_count == 4);

      struct ring_render rr;
      struct ring_compute rc;
      uint32_t off = 0;
      for (unsigned i = 0; i < 3; i++) {
         off = ring_read_render(ring_buf, off, &rr);
         const unsigned want = (with && i < 2) ? 2 : 0;
         assert(rr.att_count == want);
         assert(rr.size ==
                base + (want ? sizeof(struct drm_aurora_sub_hdr) +
                                  want * sizeof(rr.att[0])
                             : 0));
         for (unsigned a = 0; a < want; a++) {
            assert(rr.att[a].pointer == att[a].pointer);
            assert(rr.att[a].size == att[a].size);
            assert(rr.att[a].pad == 0 && rr.att[a].flags == 0);
         }
         if (i == 0)
            off = ring_read_compute(ring_buf, off, &rc);
      }
      assert(off == dev.aurora_v2->queues[0].prod_bytes);
      teardown_device_and_queue(&dev);
   }

   setup_device_and_queue(&dev, &progress, ring_buf, &m);
   dev.aurora_v2->info.feat_compat = DRM_AURORA_FEAT_RENDER_ATTACHMENTS;
   memset(&cs, 0, sizeof(cs));
   stream_push(&cs, DRM_ASAHI_SET_FRAGMENT_ATTACHMENTS, att, sizeof(att));
   stream_render(&cs, 0);
   assert(submit_stream(&dev, &cs) == -1 && errno == EINVAL);
   assert(dev.aurora_v2->queues[0].prod_bytes == 0 && m.kick_calls == 0);
   teardown_device_and_queue(&dev);
}

/* A compute command with its render barrier and exact prior
 * (drm_asahi_cmd_compute_with_prior). */
static void
stream_compute_prior(struct cmd_stream *cs, unsigned i, uint16_t vdm_barrier,
                     uint64_t prior_vdm)
{
   struct drm_asahi_cmd_compute_with_prior c;
   memset(&c, 0, sizeof(c));
   c.legacy.cdm_ctrl_stream_base = 0x10000ull + i * 0x100ull;
   c.legacy.cdm_ctrl_stream_end = 0x10080ull + i * 0x100ull;
   c.prior_vdm = prior_vdm;
   struct drm_asahi_cmd_header hdr = {
      .cmd_type = DRM_ASAHI_CMD_COMPUTE,
      .size = sizeof(c),
      .vdm_barrier = vdm_barrier,
      .cdm_barrier = DRM_ASAHI_BARRIER_NONE,
   };
   assert(cs->size + sizeof(hdr) + sizeof(c) <= sizeof(cs->buf));
   memcpy(cs->buf + cs->size, &hdr, sizeof(hdr));
   cs->size += sizeof(hdr);
   memcpy(cs->buf + cs->size, &c, sizeof(c));
   cs->size += sizeof(c);
}

#define ORD(n) (DRM_AURORA_PRIOR_ORDINAL | (uint64_t)(n))
#define NONE   DRM_ASAHI_BARRIER_NONE

/* 22. The prior_render of a compute command, agx_aurora_v2_prior_render():
 *     without DRM_AURORA_FEAT_EXACT_RENDER_PREFIX, 1 for any render barrier
 *     as before; with it, the exact prefix a barrier N (base + N) or an
 *     exact prior of an earlier submission names, else 1: a barrier 0 (every
 *     earlier submission), a prior past the submission's base, a prefix of
 *     every earlier render or past them, or an overflow. */
static void
test_prior_render_rule(void)
{
   for (unsigned exact = 0; exact < 2; exact++) {
      assert(agx_aurora_v2_prior_render(exact, 0, 0, NONE, 0) == 0);
      assert(agx_aurora_v2_prior_render(exact, 7, 9, NONE, 0) == 0);
      assert(agx_aurora_v2_prior_render(exact, 0, 0, 0, 0) == 1);
      assert(agx_aurora_v2_prior_render(exact, 7, 9, 0, 0) == 1);
      assert(agx_aurora_v2_prior_render(exact, 7, 9, 0, 3) == 1);
   }
   /* Legacy: any wait is every earlier render. */
   assert(agx_aurora_v2_prior_render(false, 7, 9, 1, 0) == 1);
   assert(agx_aurora_v2_prior_render(false, 7, 9, NONE, 3) == 1);

   /* base 7, cur 9: this submission's renders are 8 and 9. */
   assert(agx_aurora_v2_prior_render(true, 7, 9, 1, 0) == ORD(8));
   assert(agx_aurora_v2_prior_render(true, 7, 9, 2, 0) == 1); /* = all */
   assert(agx_aurora_v2_prior_render(true, 7, 9, 3, 0) == 1); /* past */
   assert(agx_aurora_v2_prior_render(true, 7, 9, NONE, 3) == ORD(3));
   assert(agx_aurora_v2_prior_render(true, 7, 9, NONE, 7) == ORD(7));
   assert(agx_aurora_v2_prior_render(true, 7, 9, NONE, 8) == 1);
   assert(agx_aurora_v2_prior_render(true, 7, 9, 1, 3) == ORD(8));
   assert(agx_aurora_v2_prior_render(true, 7, 9, 1, 8) == 1);
   /* No render before the command. */
   assert(agx_aurora_v2_prior_render(true, 0, 0, 1, 0) == 1);
   assert(agx_aurora_v2_prior_render(true, 7, 7, NONE, 7) == 1);
   /* Ordinals the field cannot carry. */
   assert(agx_aurora_v2_prior_render(true, UINT64_MAX - 1, UINT64_MAX, 2, 0) ==
          1);
   assert(agx_aurora_v2_prior_render(true, UINT64_MAX - 1, UINT64_MAX, 1, 0) ==
          1);
   const uint64_t big = DRM_AURORA_PRIOR_ORDINAL;
   assert(agx_aurora_v2_prior_render(true, big + 4, big + 9, NONE, big + 1) ==
          1);
   assert(agx_aurora_v2_prior_render(true, big - 2, big + 1, 1, 0) ==
          ORD(big - 1));
   assert(agx_aurora_v2_prior_render(true, big - 2, big + 1, 2, 0) == 1);
}

static void
setup_exact(struct agx_device *dev, struct drm_aurora_queue_progress *progress,
            uint8_t *ring_buf, struct mock_kick_ctx *m, bool feature)
{
   setup_device_and_queue(dev, progress, ring_buf, m);
   dev->aurora_v2->info.feat_compat =
      feature ? DRM_AURORA_FEAT_EXACT_RENDER_PREFIX : 0;
}

/* 23. The queue's render ordinal follows the kernel's numbering of the ring
 *     across submissions, and compute commands carry exact prefixes with
 *     DRM_AURORA_FEAT_EXACT_RENDER_PREFIX; without it, the booleans of
 *     before. The mock kernel checks every prefix against its own count. */
static void
test_exact_prefix_encoding(void)
{
   for (unsigned feature = 0; feature < 2; feature++) {
      struct agx_device dev;
      struct drm_aurora_queue_progress progress;
      uint8_t ring_buf[TEST_RING_BYTES];
      struct mock_kick_ctx m;
      struct cmd_stream cs;
      setup_exact(&dev, &progress, ring_buf, &m, feature);
      struct agx_aurora_v2_queue *q = &dev.aurora_v2->queues[0];

      /* Before any render. */
      memset(&cs, 0, sizeof(cs));
      stream_compute_prior(&cs, 0, NONE, 0);
      stream_compute_prior(&cs, 1, 0, 0);
      assert(submit_stream(&dev, &cs) == 0);
      assert(q->render_ord == 0);

      /* R1 R2 R3, then waits on 1, 2, 3 (all), none, earlier submits. */
      memset(&cs, 0, sizeof(cs));
      stream_render(&cs, 0);
      stream_render(&cs, 1);
      stream_render(&cs, 2);
      stream_compute_prior(&cs, 2, 1, 0);
      stream_compute_prior(&cs, 3, 2, 0);
      stream_compute_prior(&cs, 4, 3, 0);
      stream_compute_prior(&cs, 5, NONE, 0);
      stream_compute_prior(&cs, 6, 0, 0);
      assert(submit_stream(&dev, &cs) == 0);
      assert(q->render_ord == 3 && m.render_ord == 3);

      /* R4, C(4 + 1 = 5: all), R5, then priors of earlier submissions and
       * barriers into this one: base 3. */
      memset(&cs, 0, sizeof(cs));
      stream_render(&cs, 3);
      stream_compute_prior(&cs, 7, 1, 0);
      stream_render(&cs, 4);
      stream_compute_prior(&cs, 8, 1, 0);
      stream_compute_prior(&cs, 9, NONE, 2);
      stream_compute_prior(&cs, 10, NONE, 3);
      stream_compute_prior(&cs, 11, NONE, 4);
      stream_compute_prior(&cs, 12, 1, 2);
      stream_compute_prior(&cs, 13, 2, 0);
      stream_compute(&cs, 14);
      assert(submit_stream(&dev, &cs) == 0);
      assert(q->render_ord == 5 && m.render_ord == 5);
      assert(q->prod_bytes == progress.ring_cons);

      /* One row per submission. */
      /* clang-format off */
      const uint64_t want_exact[] = {
         0, 1,
         ORD(1), ORD(2), 1, 0, 1,
         1, ORD(4), ORD(2), ORD(3), 1, ORD(4), 1, 0,
      };
      const uint64_t want_legacy[] = {
         0, 1,
         1, 1, 1, 0, 1,
         1, 1, 1, 1, 1, 1, 1, 0,
      };
      /* clang-format on */
      const uint64_t *want = feature ? want_exact : want_legacy;
      assert(m.compute_count == ARRAY_SIZE(want_exact));
      for (unsigned i = 0; i < m.compute_count; i++)
         assert(m.compute_prior[i] == want[i]);
      teardown_device_and_queue(&dev);
   }
}

/* 24. A refusal takes none of the submission's renders, from the kernel's
 *     KICK (ENOMEM, ENOSPC with ring_cons unmoved) or before it: the count
 *     rolls back and the next submission's prefixes stay exact. */
static void
test_exact_prefix_rollback(void)
{
   const int errs[] = {ENOMEM, ENOSPC, 0};
   for (unsigned e = 0; e < ARRAY_SIZE(errs); e++) {
      struct agx_device dev;
      struct drm_aurora_queue_progress progress;
      uint8_t ring_buf[TEST_RING_BYTES];
      struct mock_kick_ctx m;
      struct cmd_stream cs;
      setup_exact(&dev, &progress, ring_buf, &m, true);
      struct agx_aurora_v2_queue *q = &dev.aurora_v2->queues[0];

      memset(&cs, 0, sizeof(cs));
      stream_render(&cs, 0);
      stream_render(&cs, 1);
      assert(submit_stream(&dev, &cs) == 0);
      assert(q->render_ord == 2);

      memset(&cs, 0, sizeof(cs));
      stream_render(&cs, 2);
      stream_render(&cs, 3);
      stream_compute_prior(&cs, 0, 2, 0);
      if (errs[e]) {
         /* The second KICK is refused. */
         m.script_len = 2;
         m.commit_pkts[1] = 0;
         m.fail_errno[1] = errs[e];
         assert(submit_stream(&dev, &cs) == -1 && errno == errs[e]);
         assert(m.kick_calls == 2);
      } else {
         /* Refused before the KICK: a resource list the kernel does not
          * take. */
         const struct drm_asahi_compute_program prog = test_program(0);
         stream_push(&cs, DRM_ASAHI_SET_COMPUTE_RESOURCES, &prog, sizeof(prog));
         assert(submit_stream(&dev, &cs) == -1 && errno == EINVAL);
         assert(m.kick_calls == 1);
      }
      assert(q->render_ord == 2 && !q->render_ord_lost);
      assert(q->prod_bytes == progress.ring_cons && m.render_ord == 2);

      /* R3 R4 C(3 = base + 1): renders 1 to 3 only. Had the count kept the
       * refused renders, this would name 5, past the kernel's 4. */
      const unsigned before = m.compute_count;
      memset(&cs, 0, sizeof(cs));
      stream_render(&cs, 4);
      stream_render(&cs, 5);
      stream_compute_prior(&cs, 1, 1, 0);
      stream_compute_prior(&cs, 2, NONE, 2);
      assert(submit_stream(&dev, &cs) == 0);
      assert(q->render_ord == 4 && m.render_ord == 4);
      assert(m.compute_count == before + 2);
      assert(m.compute_prior[before] == ORD(3));
      assert(m.compute_prior[before + 1] == ORD(2));
      teardown_device_and_queue(&dev);
   }
}

/* 25. Any other KICK failure may leave renders taken that the queue cannot
 *     count: it gives up exact prefixes and waits for every earlier render
 *     from then on (prior_render 1), whatever the failure took. */
static void
test_exact_prefix_ambiguous_failure(void)
{
   const struct {
      int err;
      unsigned committed;
   } cases[] = {
      {EIO, 2}, {EIO, 0}, {EINVAL, 0}, {EINVAL, 3}, {ENOMEM, 1}, {ENOSPC, 4},
   };
   for (unsigned c = 0; c < ARRAY_SIZE(cases); c++) {
      struct agx_device dev;
      struct drm_aurora_queue_progress progress;
      uint8_t ring_buf[TEST_RING_BYTES];
      struct mock_kick_ctx m;
      struct cmd_stream cs;
      setup_exact(&dev, &progress, ring_buf, &m, true);
      struct agx_aurora_v2_queue *q = &dev.aurora_v2->queues[0];

      memset(&cs, 0, sizeof(cs));
      stream_render(&cs, 0);
      stream_render(&cs, 1);
      stream_render(&cs, 2);
      stream_compute_prior(&cs, 0, 2, 0);
      stream_render(&cs, 3);
      m.script_len = 1;
      m.commit_pkts[0] = cases[c].committed;
      m.fail_errno[0] = cases[c].err;
      assert(submit_stream(&dev, &cs) == -1);
      assert(q->render_ord_lost);
      assert(q->prod_bytes == progress.ring_cons);

      memset(&cs, 0, sizeof(cs));
      stream_render(&cs, 4);
      stream_render(&cs, 5);
      stream_compute_prior(&cs, 1, 1, 0);
      stream_compute_prior(&cs, 2, NONE, 1);
      stream_compute_prior(&cs, 3, NONE, 0);
      const unsigned before = m.compute_count;
      assert(submit_stream(&dev, &cs) == 0);
      assert(m.compute_count == before + 3);
      assert(m.compute_prior[before] == 1);
      assert(m.compute_prior[before + 1] == 1);
      assert(m.compute_prior[before + 2] == 0);
      teardown_device_and_queue(&dev);
   }
}

/* A render command with its render barrier and exact prior
 * (drm_asahi_cmd_render_with_prior), and `flags`. */
static void
stream_render_prior(struct cmd_stream *cs, unsigned i, uint32_t flags,
                    uint16_t vdm_barrier, uint64_t prior_vdm)
{
   struct drm_asahi_cmd_render_with_prior r;
   memset(&r, 0, sizeof(r));
   r.legacy.vdm_ctrl_stream_base = 0x20000ull + i * 0x100ull;
   r.legacy.width_px = 64;
   r.legacy.height_px = 64;
   r.legacy.layers = 1;
   r.legacy.samples = 1;
   r.legacy.flags = flags;
   r.prior_vdm = prior_vdm;
   struct drm_asahi_cmd_header hdr = {
      .cmd_type = DRM_ASAHI_CMD_RENDER,
      .size = sizeof(r),
      .vdm_barrier = vdm_barrier,
      .cdm_barrier = DRM_ASAHI_BARRIER_NONE,
   };
   assert(cs->size + sizeof(hdr) + sizeof(r) <= sizeof(cs->buf));
   memcpy(cs->buf + cs->size, &hdr, sizeof(hdr));
   cs->size += sizeof(hdr);
   memcpy(cs->buf + cs->size, &r, sizeof(r));
   cs->size += sizeof(r);
}

/* A render with DRM_ASAHI_RENDER_STAGE_PREFIXES: its whole render prefix
 * (vdm_barrier, prior_vdm) and its tiling half's (ta_vdm_barrier,
 * ta_prior_vdm), as struct drm_asahi_cmd_render_with_stage_prefixes or, with
 * `v2`, struct drm_asahi_cmd_render_staged. */
static void
stream_render_staged(struct cmd_stream *cs, unsigned i, bool v2,
                     uint16_t vdm_barrier, uint64_t prior_vdm,
                     uint16_t ta_vdm_barrier, uint64_t ta_prior_vdm)
{
   union {
      struct drm_asahi_cmd_render_with_stage_prefixes v1;
      struct drm_asahi_cmd_render_staged v2;
   } u;
   memset(&u, 0, sizeof(u));
   struct drm_asahi_cmd_render_with_prior *rp =
      v2 ? &u.v2.render.legacy : &u.v1.legacy;
   rp->legacy.vdm_ctrl_stream_base = 0x20000ull + i * 0x100ull;
   rp->legacy.width_px = 64;
   rp->legacy.height_px = 64;
   rp->legacy.layers = 1;
   rp->legacy.samples = 1;
   rp->legacy.flags = DRM_ASAHI_RENDER_STAGE_PREFIXES |
                      DRM_ASAHI_RENDER_WHOLE_ATTACHMENTS;
   rp->prior_vdm = prior_vdm;
   if (v2) {
      u.v2.stage_prefixes.ta_vdm_barrier = ta_vdm_barrier;
      u.v2.stage_prefixes.ta_prior_vdm = ta_prior_vdm;
      u.v2.stage_prefixes.ta_cdm_barrier = DRM_ASAHI_BARRIER_NONE;
   } else {
      u.v1.ta_vdm_barrier = ta_vdm_barrier;
      u.v1.ta_prior_vdm = ta_prior_vdm;
      u.v1.ta_cdm_barrier = DRM_ASAHI_BARRIER_NONE;
   }
   const uint16_t size = v2 ? sizeof(u.v2) : sizeof(u.v1);
   struct drm_asahi_cmd_header hdr = {
      .cmd_type = DRM_ASAHI_CMD_RENDER,
      .size = size,
      .vdm_barrier = vdm_barrier,
      .cdm_barrier = DRM_ASAHI_BARRIER_NONE,
   };
   assert(cs->size + sizeof(hdr) + size <= sizeof(cs->buf));
   memcpy(cs->buf + cs->size, &hdr, sizeof(hdr));
   cs->size += sizeof(hdr);
   memcpy(cs->buf + cs->size, &u, size);
   cs->size += size;
}

/* Narrow a render wait only with a disjoint same-submit suffix. */
static void
test_render_prior_encoding(void)
{
   for (unsigned supported = 0; supported <= 1; supported++) {
      struct agx_device dev;
      struct drm_aurora_queue_progress progress;
      uint8_t ring_buf[TEST_RING_BYTES];
      struct mock_kick_ctx m;
      static struct cmd_stream cs;
      setup_exact(&dev, &progress, ring_buf, &m, true);
      dev.aurora_v2->info.feat_compat |= DRM_AURORA_FEAT_RENDER_ATTACHMENTS;
      if (supported)
         dev.aurora_v2->info.feat_compat |= DRM_AURORA_FEAT_EXACT_RENDER_PRIOR;
      dev.cross_pair_spans = supported;
      memset(&cs, 0, sizeof(cs));
      const uint32_t whole = DRM_ASAHI_RENDER_WHOLE_ATTACHMENTS;
      struct drm_asahi_attachment a = {.pointer = 0x20000, .size = 4096};
      stream_render_prior(&cs, 0, whole, NONE, 0);
      stream_push(&cs, DRM_ASAHI_SET_FRAGMENT_ATTACHMENTS, &a, sizeof(a));
      stream_render_prior(&cs, 1, whole, 1, 0);
      a.pointer += a.size;
      stream_push(&cs, DRM_ASAHI_SET_FRAGMENT_ATTACHMENTS, &a, sizeof(a));
      stream_render_staged(&cs, 2, false, 1, 0, 1, 0);
      /* Reusing the range of the preceding render forces a broad wait. */
      stream_render_staged(&cs, 3, true, 1, 0, 1, 0);
      a.pointer += a.size;
      stream_push(&cs, DRM_ASAHI_SET_FRAGMENT_ATTACHMENTS, &a, sizeof(a));
      stream_render_staged(&cs, 4, true, 2, 0, 1, 0);
      stream_push(&cs, DRM_ASAHI_SET_FRAGMENT_ATTACHMENTS, NULL, 0);
      stream_render_prior(&cs, 5, whole, 1, 0);
      assert(submit_stream(&dev, &cs) == 0);
      assert(m.render_count == 6);
      assert(m.render_ta[2] == (supported ? ORD(1) : 1));
      assert(m.render_frag[2] == (supported ? ORD(1) : 1));
      assert(m.render_ta[3] == 1 && m.render_frag[3] == 1);
      assert(m.render_ta[4] == (supported ? ORD(1) : 1));
      assert(m.render_frag[4] == (supported ? ORD(2) : 1));
      assert(m.render_frag[5] == 1);
      teardown_device_and_queue(&dev);
   }
}

#undef ORD
#undef NONE
/* 26. User mappings default to uncached. AURORA_GPU_UNCACHED takes
 * precedence over AURORA_GPU_CACHED and unmaps carry no protection. */
static void
check_bind_cached(const char *cached_env, const char *uncached_env,
                  bool expect_cached)
{
   pid_t pid = fork();
   assert(pid >= 0);
   if (pid == 0) {
      if (cached_env)
         setenv("AURORA_GPU_CACHED", cached_env, 1);
      else
         unsetenv("AURORA_GPU_CACHED");
      if (uncached_env)
         setenv("AURORA_GPU_UNCACHED", uncached_env, 1);
      else
         unsetenv("AURORA_GPU_UNCACHED");

      struct agx_device dev;
      struct drm_aurora_queue_progress progress;
      uint8_t ring_buf[TEST_RING_BYTES];
      struct mock_kick_ctx m;
      setup_device_and_queue(&dev, &progress, ring_buf, &m);
      dev.vm_id = 3;

      struct drm_asahi_gem_bind_op ops[] = {
         {.flags = DRM_ASAHI_BIND_READ | DRM_ASAHI_BIND_WRITE,
          .handle = 5, .addr = 0x100000, .range = 0x4000},
         {.flags = DRM_ASAHI_BIND_READ, .handle = 6, .addr = 0x200000,
          .range = 0x4000},
         {.flags = DRM_ASAHI_BIND_UNBIND, .addr = 0x300000, .range = 0x4000},
      };
      assert(agx_aurora_v2_ops.bo_bind(&dev, ops, ARRAY_SIZE(ops)) == 0);
      assert(m.bind_calls == 1 && m.bind_count == 3);
      const uint32_t cached = expect_cached ? DRM_AURORA_VM_PROT_CACHED : 0;
      assert(m.bind_ops[0].op == DRM_AURORA_VM_BIND_OP_MAP);
      assert(m.bind_ops[0].prot ==
             (DRM_AURORA_VM_PROT_READ | DRM_AURORA_VM_PROT_WRITE | cached));
      assert(m.bind_ops[1].prot == (DRM_AURORA_VM_PROT_READ | cached));
      assert(m.bind_ops[2].op == DRM_AURORA_VM_BIND_OP_UNMAP);
      assert(m.bind_ops[2].prot == 0);
      teardown_device_and_queue(&dev);
      _exit(0);
   }

   int status;
   assert(waitpid(pid, &status, 0) == pid);
   assert(WIFEXITED(status) && WEXITSTATUS(status) == 0);
}

static void
test_bind_cached_default(void)
{
   check_bind_cached(NULL, NULL, false);
   check_bind_cached("0", NULL, false);
   check_bind_cached("1", NULL, true);
   check_bind_cached("1", "1", false);
   check_bind_cached(NULL, "1", false);
   check_bind_cached(NULL, "0", false);
}

static void
test_disjoint_suffix(void)
{
   const uint64_t p = DRM_AURORA_PRIOR_ORDINAL;
   struct drm_asahi_attachment a[2] = {
      {.pointer = 0x2000, .size = 0x1000},
      {.pointer = 0x1000, .size = 0x1000},
   };
   struct drm_asahi_attachment cur = {.pointer = 0x3000, .size = 0x800};
   /* Ordinals 4 and 5 occupy indices 1 and 0, respectively. */
   assert(agx_aurora_disjoint_suffix(a, 2, &cur, 3, 5, p | 3, 0));
   assert(!agx_aurora_disjoint_suffix(a, 2, &cur, 3, 5, p | 3, 1));
   assert(!agx_aurora_disjoint_suffix(a, 2, &cur, 4, 5, p | 3, 0));
   assert(!agx_aurora_disjoint_suffix(a, 2, &cur, 1, 5, p | 2, 0));
   assert(!agx_aurora_disjoint_suffix(a, 2, &cur, 2, 5, p | 2, 0));
   assert(agx_aurora_disjoint_suffix(a, 2, &cur, 3, 5, p | 2, p | 3));
   cur.pointer--;
   assert(!agx_aurora_disjoint_suffix(a, 2, &cur, 3, 5, p | 3, 0));
   cur.pointer = UINT64_MAX;
   assert(!agx_aurora_disjoint_suffix(a, 2, &cur, 3, 5, p | 3, 0));
   cur.pointer = 0x3000;
   a[1].size = 0;
   assert(!agx_aurora_disjoint_suffix(a, 2, &cur, 3, 5, p | 3, 0));
   assert(agx_aurora_disjoint_suffix(a, 2, &cur, 3, 5, p | 3, p | 4));
}

int
main(void)
{
   test_single_kick();
   test_refusal(ENOMEM);
   test_refusal(ENOSPC);
   test_partial_failure(ENOMEM, 6, 3);
   test_partial_failure(ENOSPC, 40, 35);
   test_partial_failure(EIO, 40, 0);
   test_partial_failure(EINVAL, 40, 33);
   test_retry_goes_on();
   test_compute_resources_emission();
   test_compute_resources_refusals();
   test_compute_resources_feature();
   test_visible_completion_feature();
   test_flags_and_features();
   test_helper_refused();
   test_no_query_access();
   test_render_resources();
   test_render_resources_feature();
   test_msaa_zls_compression_feature();
   test_vm_error_word();
   test_render_resources_v2();
   test_render_attachments();
   test_prior_render_rule();
   test_exact_prefix_encoding();
   test_exact_prefix_rollback();
   test_exact_prefix_ambiguous_failure();
   test_disjoint_suffix();
   test_render_prior_encoding();
   test_bind_cached_default();
   printf("ok\n");
   return 0;
}
