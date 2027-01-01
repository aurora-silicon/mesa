/*
 * Copyright 2026 the Asahi Linux contributors
 * SPDX-License-Identifier: MIT
 */
#pragma once

/*
 * Internal state shared by agx_device_d3dkmt.c and agx_sync_d3dkmt.c. Not
 * installed, not included by anything outside those two files: the public
 * surface is agx_device_d3dkmt.h.
 */

#include <windows.h>

#include "util/simple_mtx.h"

#include "agx_d3dkmt.h"
#include "agx_d3dkmt_core.h"
#include "agx3c_va.h"
#include "agx_primary_write.h"

/* Wave C/D: per-context deferred multi-command coalescing bounds.
 * When the context is GPU-idle, kick the first burst early at IDLE_KICK_CMDS
 * (4) so the GPU starts executing quickly without 2-command micro-submits,
 * then coalesce subsequent passes at KICK_CMDS (32) so the GPU stays
 * continuously fed ahead of DWM CPU encoding (fitting easily in one 32 KiB
 * staging ring slot) without hoarding passes until AGX_MAX_BATCHES stalls. */
#define AGX_D3DKMT_DEFER_MAX_CMDS 64u
#define AGX_D3DKMT_DEFER_IDLE_KICK_CMDS 4u
#define AGX_D3DKMT_DEFER_KICK_CMDS 32u
#define AGX_D3DKMT_DEFER_MAX_BYTES (65536u - 64u)
/* Cap at 31 so +1 for ctx->fence stays <= D3DDDI_MAX_OBJECT_SIGNALED (32). */
#define AGX_D3DKMT_DEFER_MAX_OUT_SYNCS 31u
#define AGX_D3DKMT_DEFER_MAX_WAITS 8u

struct agx_d3dkmt_deferred_sig {
   uint32_t handle;
   agx_kmt_handle kmt;
   uint64_t val;
};

/*
 * Staging ring for AGX command buffers.
 *
 * hk_queue.c builds the flat drm_asahi_cmd_header + payload stream in a
 * util_dynarray of plain host memory and hands the winsys a userspace pointer
 * (hk_queue.c:864-872). D3DKMTSubmitCommand instead takes a GPU virtual
 * address, so the winsys copies the stream into a GPU-mapped BO. 64 slots x
 * 32 KiB (2 MiB per context) fits full 56-64 command coalesced compositor
 * batches in a single zero-alloc slot while keeping the CPU well ahead of the
 * GPU; a ring slot is not reused until the context fence proves the previous
 * submission that used it has retired.
 */
#define AGX_D3DKMT_STAGING_SLOT_SIZE (2u * AIL_PAGESIZE)
#define AGX_D3DKMT_STAGING_RING 64

/* The process VA lease: the M5 plan's windows plus, on G17, the
 * driver-window guard reserved ahead of them. */
#define AGX_D3DKMT_MAX_VA_LEASE_RANGES (AGX_D3DKMT_MAX_VM_RESERVATIONS + 1u)

/* G17 driver-window guard: the 32 MiB head of the M5 driver window below
 * the range the KMD reserves per process (AppleAgxWddmProcess.c
 * AgxwG17ReserveDriverRange: [0x10_0200_0000, 0x18_0000_0000)). The head
 * holds user VA [0x10_0000_0000, 0x10_0040_0000) and the start of the KMD's
 * internal range, which the KMD only guards in its paging path. */
#define AGX_D3DKMT_M5_GUARD_BASE AGX_M5_DRIVER_BASE
#define AGX_D3DKMT_M5_GUARD_END UINT64_C(0x1002000000)

struct agx_d3dkmt_ctx {
   agx_kmt_handle hContext; /* 0 = free slot */

   /* Per-context completion fence. Owned by the winsys and separate from
    * anything Honeykrisp signals, so staging reuse never depends on the
    * caller's choice of out-syncs. */
   agx_kmt_handle fence;
   const volatile uint64_t *fence_cpu;
   uint64_t fence_next;
   bool fence_shared;
   bool submit_failed;

   /* See agx_d3dkmt_present_fence(). Values start at 1; due is 0 when no
    * present is ahead of the next submission. */
   agx_kmt_handle present_fence;
   const volatile uint64_t *present_cpu;
   uint64_t present_next;
   uint64_t present_due;

   bool completion_unknown;
   uint32_t submit_refs;

   /* Single pre-allocated 64-slot x 16 KiB command staging ring BO, avoiding
    * lazy per-submit D3DKMTCreateAllocation2/UpdateGpuVA GPU-idle stalls.
    * Per-slot `staging[]` is only used for rare oversized (>16 KiB) submits. */
   struct agx_bo *staging_ring;
   struct agx_bo *staging[AGX_D3DKMT_STAGING_RING];
   uint64_t staging_retire[AGX_D3DKMT_STAGING_RING];
   unsigned staging_slot;

   /* Reusable submit private-data buffer (avoids per-submit ~8 KB calloc/free). */
   void *priv_scratch;
   size_t priv_scratch_cap;

   /* Wave C: deferred multi-command coalescing buffer for this FIFO context. */
   uint8_t *defer_cmdbuf;
   uint32_t defer_cmdbuf_size;
   uint32_t defer_hw_cmds;
   uint16_t defer_vdm_cmds;
   uint16_t defer_cdm_cmds;
   uint32_t defer_flags;
   bool defer_flushing;
   bool defer_include_ambient_reads;
   struct agx_primary_write_set defer_primary_writes;
   struct agx_primary_write_set defer_primary_reads;
   struct agx_cpu_read_range defer_cpu_reads[AGXW_MAX_READ_RANGES_PER_SUBMIT];
   uint32_t defer_cpu_read_count;
   struct agx_d3dkmt_deferred_sig defer_sigs[AGX_D3DKMT_DEFER_MAX_OUT_SYNCS];
   uint32_t defer_sig_count;
   agx_kmt_handle defer_waits[AGX_D3DKMT_DEFER_MAX_WAITS];
   uint64_t defer_wait_values[AGX_D3DKMT_DEFER_MAX_WAITS];
   uint32_t defer_wait_count;

   /* Per-context explicit-sync dirty range generation watermark and FIFO ring
    * of in-flight (gen, fence) commits so pipelined submits never overwrite an
    * earlier retiring fence and stall global dirty-range pruning. */
#define AGX_D3DKMT_DIRTY_PENDING_RING 16u
   uint64_t explicit_dirty_synced_gen;
   struct {
      uint64_t gen;
      uint64_t fence;
   } explicit_dirty_pending[AGX_D3DKMT_DIRTY_PENDING_RING];
   uint32_t explicit_dirty_pending_head;
   uint32_t explicit_dirty_pending_count;
};

struct agx_d3dkmt_winsys {
   struct agx_device *dev;
   struct agx_d3dkmt_fns fns;
   struct agx_d3dkmt_policy policy;
   struct agx_kmt_luid luid;

   agx_kmt_handle adapter;
   agx_kmt_handle device;
   bool device_lease_held;

   /* Paging queue: every GPU VA and residency operation is asynchronous on
    * WDDM and completes on this queue's monitored fence. DRM's VM_BIND is
    * synchronous, so the winsys waits on it before returning -- see
    * d3dkmt_wait_paging_fence(). */
   agx_kmt_handle paging_queue;
   agx_kmt_handle paging_fence;
   const volatile uint64_t *paging_fence_cpu;

   /* UpdateGpuVirtualAddress is a rendering-context interlock, not a paging-
    * queue operation. Keep one ordinary WDDM virtual-addressing context and
    * its monitored fence alive for the device lifetime. Fence N is the value
    * the update waits for; successful completion signals N + 1. */
   agx_kmt_handle va_context;
   agx_kmt_handle va_fence;
   const volatile uint64_t *va_fence_cpu;
   uint64_t va_fence_next;
   uint64_t pending_va_fence;

   /* Deferred residency (agx_d3dkmt_set_async_residency, off by default):
    * MakeResident and pending MAP updates are not waited for on the CPU when
    * the BO is created. The next submission makes its context wait for them
    * on the GPU (WaitForSynchronizationObjectFromGpu on the paging and VA
    * fences), and a CPU map waits for the paging fence first. UNMAP and
    * DestroyAllocation2 keep their CPU waits. pending_paging_fence is the
    * highest PagingFenceValue not yet known complete (atomic). */
   bool async_residency;
   uint64_t pending_paging_fence;

   simple_mtx_t lock; /* guards pool, syncs, sync_cache, ctxs and the staging rings */
   SRWLOCK sync_avail_lock;
   CONDITION_VARIABLE sync_avail_cv;
   uint64_t sync_avail_seq;
   struct agx_d3dkmt_handle_pool pool;
   struct agx_d3dkmt_sync_table syncs;

   /* Recycled monitored-fence pool: avoids per-frame Create/DestroySyncObject
    * kernel transitions and VidMm GPU VA 0x10200 page-table map/unmap stalls. */
#define AGX_D3DKMT_SYNC_CACHE_SIZE 64u
   struct {
      agx_kmt_handle kmt;
      const volatile uint64_t *cpu_va;
      uint64_t min_ready;
   } sync_cache[AGX_D3DKMT_SYNC_CACHE_SIZE];
   uint32_t sync_cache_count;

   /* Reusable Win32 manual-reset event pool for finite-timeout
    * D3DKMTWaitForSynchronizationObjectFromCpu waits. Events live for the
    * winsys lifetime (closed after DestroyDevice/CloseAdapter) and timed-out
    * slots are never reused until dxgkrnl has signaled them, avoiding both
    * handle-close races and 15.6 ms Sleep(1) scheduler-tick stalls. */
#define AGX_D3DKMT_WAIT_EVENT_POOL 16u
   struct {
      HANDLE ev;
      bool in_use;
      bool timed_out;
   } wait_events[AGX_D3DKMT_WAIT_EVENT_POOL];

   struct agx_d3dkmt_ctx *ctxs;
   uint32_t ctx_capacity;
   struct {
      bool cpu_producer;
      uint32_t flush_gen;
      uint32_t synced_gen;
   } *wb_track;
   uint32_t wb_track_cap;
   uint32_t active_submits;
   uint32_t deferred_ctxs; /* atomic count of ctxs with deferred work/flushing */
   bool device_lost;

   /* Lazily created SynchronizationOnly context used to implement DRM
    * syncobj transfer as a GPU-side wait-then-signal. */
   agx_kmt_handle xfer_ctx;

   /* The user GPU VA window, reserved at VM_CREATE time. Up to two ranges:
    * CONTRACT.md SS4.2 puts a 16 KiB kernel/firmware carve-out page in the
    * MIDDLE of the window, so it is not one contiguous reservation. On G17
    * the driver-window guard comes first, then the M5 plan's windows. */
   struct agx_d3dkmt_va_range va[AGX_D3DKMT_MAX_VA_LEASE_RANGES];
   uint32_t va_count;

   /* G17 only (agx_chip_g17_m5): the head of the driver window,
    * [0x10_0000_0000, 0x10_0200_0000), is reserved NO_ACCESS before any
    * monitored fence exists, so VidMm places no fence page in the driver
    * window. Monitored fences are refused until this winsys holds the guard,
    * and VM_CREATE is refused once one exists without it. */
   bool m5_guard_required;
   bool m5_guard_reserved;
   uint32_t monitored_fences_created;

   /* KMTQAITYPE_UMDRIVERPRIVATE payload: the AGX params blob verbatim. */
   void *params;
   uint32_t params_size;

   /* Version-6 diagnostics to stderr (J813 first draw, round 3). Set only on a
    * device that negotiated the primary-write contract; nothing is logged and
    * nothing changes on any other device. Counters are updated atomically. */
   bool v6_log;
   bool granular_shadow_sync;  /* KMD advertises AGXW_IDENTITY_FEAT_GRANULAR_SHADOW_SYNC */
   bool direct_wb_coherent;    /* KMD advertises AGXW_IDENTITY_FEAT_DIRECT_WB_COHERENT */
   bool kmd_wb_overflow_clean; /* KMD advertises AGXW_IDENTITY_FEAT_KMD_WB_OVERFLOW_CLEAN */
   uint32_t v6_submits;      /* submits seen (bounds the per-submit lines) */
   uint32_t v6_kinds_logged; /* AGX_D3DKMT_V6_* first-of-kind bits already logged */
   uint32_t present_wait_err_logged; /* caps present-order wait failure logs */
   uint32_t primary_bo_count; /* live AGX_BO_PRIMARY BOs; 0 skips v6 read-set scan */
   uint32_t shader_readable_primary_count; /* live AGX_BO_PRIMARY BOs with SHADER_READABLE */

   /* Cached live BO interval snapshots protected by dev->bo_map_lock, keyed
    * by dev->bo_table_gen so steady-state submits avoid scanning 0..max_handle. */
   bool bo_cache_valid;
   uint64_t bo_cache_gen;
   struct agxw_submit_read_range *cached_primaries;
   uint32_t cached_primary_count;
   uint32_t cached_primary_cap;
   struct agxw_submit_read_range *cached_shader_readable_primaries;
   uint32_t cached_shader_readable_primary_count;
   uint32_t cached_shader_readable_primary_cap;
   struct agx_d3dkmt_cached_wb {
      uint64_t gpu_va;
      uint64_t length;
      uint32_t handle;
      bool private_wb;
      bool kmd_explicit_sync;
   } *cached_mappable_wb;
   uint32_t cached_mappable_wb_count;
   uint32_t cached_mappable_wb_cap;
   bool cached_ambient_wb_has_kmd_explicit;
   bool cached_ambient_wc_has_kmd_explicit;
   struct agxw_submit_read_range *cached_mappable_wc;
   uint32_t cached_mappable_wc_count;
   uint32_t cached_mappable_wc_cap;
   struct agxw_submit_read_range *cached_writable_shared;
   uint32_t cached_writable_shared_count;
   uint32_t cached_writable_shared_cap;
   struct agxw_submit_read_range *cached_writable_cpu;
   uint32_t cached_writable_cpu_count;
   uint32_t cached_writable_cpu_cap;
   /* Pre-coalesced ambient WC read_ranges snapshot built once per
    * bo_table_gen (independent of wb_track: ambient WB BOs are appended
    * per-submit first so direct-mapped WB pages always receive EL1 DC CVAC). */
   bool cached_ambient_valid;
   struct agxw_submit_read_range
      cached_ambient_ranges[AGXW_MAX_READ_RANGES_PER_SUBMIT];
   uint32_t cached_ambient_count;
   uint64_t cached_ambient_pages;
   uint32_t cached_ambient_dropped_wc;
   uint64_t cached_ambient_wc_pages;
   uint32_t cached_ambient_named;

   /* Coalescing dirty-range tracker for AGX_BO_EXPLICIT_CPU_SYNC BOs (shader
    * code, descriptor pools/tables, rodata) and freshly-unmapped BOs so only
    * newly CPU-written pages are sent in v6 read_ranges once. */
#define AGX_D3DKMT_EXPLICIT_DIRTY_MAX 4096u
   simple_mtx_t explicit_dirty_lock; /* pure leaf lock; never nests ws->lock */
   struct agx_d3dkmt_dirty_range {
      uint64_t gpu_va;
      uint64_t length;
      uint64_t bo_va;
      uint64_t bo_end;
      uint64_t gen;
      bool explicit_sync;
      bool is_writeback;
   } explicit_dirty[AGX_D3DKMT_EXPLICIT_DIRTY_MAX];
   uint32_t explicit_dirty_count;
   uint64_t explicit_dirty_gen;
   uint64_t explicit_dirty_submitted_gen;
   /* Freeze watermark for d3dkmt_mark_va_cpu_written_chunk() dedup/merge while
    * D3DKMTInvalidateCache cleans direct-WB pages during read-set build; never
    * read by drains or commits to skip dirty entries. */
   uint64_t explicit_dirty_clean_freeze_gen;
   uint64_t explicit_dirty_retired_gen;
   uint64_t explicit_dirty_overflow_explicit_gen;
   uint64_t explicit_dirty_overflow_wb_gen;
   uint64_t explicit_dirty_overflow_wb_direct_gen;
   uint64_t explicit_dirty_overflow_wc_gen;
   uint64_t ws_instance_id;
   uint64_t explicit_dirty_cache_epoch;

   /* Native WDDM WriteWatch (D3DKMT_CREATEALLOCATIONFLAGS.WriteWatch) mapped
    * BO tracker. Lock order: dev->bo_map_lock -> ws->ww_lock ->
    * ws->explicit_dirty_lock (never reversed). */
   simple_mtx_t ww_lock;
   struct agx_d3dkmt_ww_entry {
      struct agx_bo *bo;
      uint32_t handle;
      agx_kmt_handle uapi_handle;
      void *map;
      size_t size;
      uint64_t bo_va;
      uint64_t bo_end;
      bool is_wb;
   } *ww_entries;
   uint32_t ww_count;
   uint32_t ww_cap;
   uint32_t ww_active_count; /* atomic mirror of ww_count for lockless fast skip */
   void **ww_addrs;
   size_t ww_addrs_cap;

   /* Max output syncobjs accepted by agx_d3dkmt_async_empty_submit(). */
#define AGX_D3DKMT_ASYNC_EMPTY_MAX_SIGS 8u
};

/* First-of-kind refusal lines of the version-6 path. */
#define AGX_D3DKMT_V6_WRITE_SET   (1u << 0) /* the command's write set was incomplete */
#define AGX_D3DKMT_V6_READ_SET    (1u << 1) /* the read list could not be built (more than 256 ranges) */
#define AGX_D3DKMT_V6_VALIDATOR   (1u << 2) /* the shared validator refused the record */
#define AGX_D3DKMT_V6_SUBMIT      (1u << 3) /* SubmitCommand failed */
#define AGX_D3DKMT_V6_SIGNAL      (1u << 4) /* SignalSynchronizationObjectFromGpu failed */
#define AGX_D3DKMT_V6_GPU_WAIT    (1u << 5) /* WaitForSynchronizationObjectFromGpu failed */
#define AGX_D3DKMT_V6_FENCE_2S    (1u << 6) /* the first CPU fence wait over 2 s */

/* True exactly once per winsys and kind, and only on a v6 device. */
static inline bool
agx_d3dkmt_v6_first(struct agx_d3dkmt_winsys *ws, uint32_t kind)
{
   return ws->v6_log &&
          (__atomic_fetch_or(&ws->v6_kinds_logged, kind, __ATOMIC_RELAXED) & kind) == 0;
}

static inline void
agx_d3dkmt_notify_sync_avail(struct agx_d3dkmt_winsys *ws)
{
   AcquireSRWLockExclusive(&ws->sync_avail_lock);
   ws->sync_avail_seq++;
   ReleaseSRWLockExclusive(&ws->sync_avail_lock);
   WakeAllConditionVariable(&ws->sync_avail_cv);
}

static inline void
agx_d3dkmt_mark_device_lost(struct agx_d3dkmt_winsys *ws,
                            struct agx_d3dkmt_ctx *ctx)
{
   simple_mtx_lock(&ws->lock);
   __atomic_store_n(&ws->device_lost, true, __ATOMIC_RELEASE);
   if (ctx != NULL)
      ctx->submit_failed = true;
   simple_mtx_unlock(&ws->lock);
   agx_d3dkmt_notify_sync_avail(ws);
}

static inline void
agx_d3dkmt_mark_completion_unknown(struct agx_d3dkmt_winsys *ws,
                                    struct agx_d3dkmt_ctx *ctx)
{
   simple_mtx_lock(&ws->lock);
   __atomic_store_n(&ws->device_lost, true, __ATOMIC_RELEASE);
   ctx->submit_failed = true;
   ctx->completion_unknown = true;
   simple_mtx_unlock(&ws->lock);
   agx_d3dkmt_notify_sync_avail(ws);
}

static inline struct agx_d3dkmt_winsys *
agx_d3dkmt_ws(struct agx_device *dev)
{
   return (struct agx_d3dkmt_winsys *)dev->hdev;
}

/*
 * Block until `fence_cpu` reaches `value`, or `timeout_ms` elapses. Infinite
 * waits use D3DKMT's synchronous form. Finite waits poll the required
 * CPU-visible monitored-fence mapping because D3DKMT documents no way to
 * cancel an outstanding asynchronous event wait.
 */
int agx_d3dkmt_wait_fence(struct agx_d3dkmt_winsys *ws, agx_kmt_handle fence,
                          const volatile uint64_t *fence_cpu, uint64_t value,
                          uint32_t timeout_ms);

int agx_d3dkmt_poll_cpu_fences(
   const volatile uint64_t *const *current, const uint64_t *wanted,
   uint32_t count, bool wait_any, uint32_t timeout_ms,
   uint32_t *first_signaled);

int agx_d3dkmt_wait_bridge_fences(
   struct agx_d3dkmt_winsys *ws, const agx_kmt_handle *kmt,
   const volatile uint64_t *const *current, const uint64_t *values,
   uint32_t count, bool wait_any, uint32_t timeout_ms,
   uint32_t *first_signaled);

int agx_d3dkmt_wait_cpu_event(
   struct agx_d3dkmt_winsys *ws, const agx_kmt_handle *kmt,
   const volatile uint64_t *const *current, const uint64_t *values,
   uint32_t count, bool wait_any, uint32_t timeout_ms,
   uint32_t *first_signaled);

/* Wait for a paging-queue operation identified by `value` to complete. */
int agx_d3dkmt_wait_paging(struct agx_d3dkmt_winsys *ws, uint64_t value);

/* Every monitored fence the winsys creates goes through here. `create` is
 * filled in by the caller (hDevice, Info); on success it holds the handle
 * and both fence-value addresses. On G17 the fence is refused before this
 * winsys holds the driver-window guard, its FenceValueGPUVirtualAddress is
 * logged, and a GPU address inside the M5 driver window destroys the fence
 * and fails the call. Returns 0, or -1 with errno set. */
int agx_d3dkmt_create_monitored_fence(struct agx_d3dkmt_winsys *ws,
                                      struct agx_kmt_createsyncobj2 *create,
                                      const char *what);

/* Flush deferred coalesced commands for the context matching `hContext` (or
 * all contexts if `hContext == 0`). Fast no-op when nothing is deferred. */
int agx_d3dkmt_flush_hcontext(struct agx_d3dkmt_winsys *ws,
                              agx_kmt_handle hContext);

/* True when `hContext` currently holds or is flushing deferred commands.
 * Caller holds ws->lock. */
static inline bool
agx_d3dkmt_hcontext_has_deferred_locked(const struct agx_d3dkmt_winsys *ws,
                                        agx_kmt_handle hContext)
{
   if (hContext == 0)
      return false;
   for (uint32_t i = 0; i < ws->ctx_capacity; ++i) {
      if (ws->ctxs[i].hContext == hContext)
         return ws->ctxs[i].defer_hw_cmds > 0 || ws->ctxs[i].defer_flushing;
   }
   return false;
}

/* Map an NTSTATUS onto the errno a drmIoctl() caller would have seen, and
 * store it in errno. Returns -1 so call sites can `return
 * agx_d3dkmt_fail(st);`. */
int agx_d3dkmt_fail(agx_kmt_status st);
