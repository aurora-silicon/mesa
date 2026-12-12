/*
 * Copyright 2026 the Asahi Linux contributors
 * SPDX-License-Identifier: MIT
 */

/*
 * util_sync_provider over D3DKMT monitored fences -- the Windows counterpart
 * of util_sync_provider_drm (src/util/u_sync_provider.c), which is a thin
 * wrapper over the drmSyncobj* ioctls.
 *
 * The DRM syncobj model and the WDDM monitored-fence model differ in three
 * places, and all three are handled here rather than pushed up into
 * Honeykrisp:
 *
 *  1. RESET. A DRM binary syncobj can be reset to unsignalled; a monitored
 *     fence only ever increases. Solved with a userspace epoch -- see the
 *     "binary syncobjs" section of agx_d3dkmt_core.h. Costs nothing and needs
 *     no kernel support.
 *
 *  2. TIMEOUTS. drmSyncobjWait takes an absolute CLOCK_MONOTONIC deadline;
 *     D3DKMTWaitForSynchronizationObjectFromCpu takes no timeout and exposes
 *     no cancellation for its asynchronous event form. Infinite waits use
 *     the synchronous NULL-event form. Finite waits poll the contractually
 *     CPU-visible fence storage, so no event can outlive or alias a caller.
 *
 *  3. TRANSFER. drmSyncobjTransfer makes dst[dst_point] depend on
 *     src[src_point]. WDDM has no CPU-side equivalent, but it has an exact
 *     GPU-side one: a context created with
 *     D3DDDI_CREATECONTEXTFLAGS.SynchronizationOnly -- a context that exists
 *     precisely to issue waits and signals and never renders. Transfer
 *     becomes WaitForSynchronizationObjectFromGpu followed by
 *     SignalSynchronizationObjectFromGpu on that context. Honeykrisp uses
 *     transfer only in queue_submit_empty() (hk_queue.c:46-80), i.e. the
 *     "no work, just fence plumbing" path, which is exactly what a
 *     synchronization-only context is for. No escape, no polling thread.
 *
 * fd-based slots (handle_to_fd, fd_to_handle, import_sync_file,
 * export_sync_file) remain hard -EINVAL stubs: every extension that could
 * reach them is Windows-disabled. The WDDM-native replacements for
 * VK_KHR_external_semaphore_win32 are D3DKMTShareObjects and
 * D3DKMTOpenSyncObjectFromNtHandle2, which this port does not yet wire up --
 * but note that the fence objects created here are already the right KIND of
 * object for that, which was not true of the AGXKMD syncobjs.
 *
 * NOT RUNTIME-VERIFIED: no miniport, no hardware. The parts that ARE verified
 * are the epoch arithmetic, the timeout conversion and first_signaled
 * recovery, all of which live in agx_d3dkmt_core.c and are covered by
 * agx_d3dkmt_core_tests.c.
 */

#include "agx_device_d3dkmt.h"
#include "agx_d3dkmt_priv.h"
#include "agxw_bridge_core.h"
#include "drm-uapi/asahi_drm.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "util/u_memory.h"
#include "util/u_sync_provider.h"
#include "agx_perfstats.h"

#include "drm-uapi/drm.h"

#include "agxw_contract.h"

struct util_sync_provider_d3dkmt {
   struct util_sync_provider base;
   struct agx_device *dev;
};

static struct agx_d3dkmt_winsys *
ws_of(struct util_sync_provider *p)
{
   struct util_sync_provider_d3dkmt *d = (struct util_sync_provider_d3dkmt *)p;
   return agx_d3dkmt_ws(d->dev);
}

/* CLOCK_MONOTONIC nanoseconds, matching what DRM's absolute timeouts are
 * measured against. QueryPerformanceCounter is the monotonic clock on
 * Windows. */
static int64_t
now_nsec(void)
{
   LARGE_INTEGER freq, ctr;

   if (!QueryPerformanceFrequency(&freq) || freq.QuadPart == 0)
      return 0;
   QueryPerformanceCounter(&ctr);

   /* Split to avoid overflowing at ~292 years of uptime at 10 MHz. */
   int64_t sec = ctr.QuadPart / freq.QuadPart;
   int64_t rem = ctr.QuadPart % freq.QuadPart;
   return sec * 1000000000ll + (rem * 1000000000ll) / freq.QuadPart;
}

static int
d3dkmt_syncobj_create(struct util_sync_provider *p, uint32_t flags,
                      uint32_t *handle)
{
   struct agx_d3dkmt_winsys *ws = ws_of(p);
   const bool want_signaled = (flags & DRM_SYNCOBJ_CREATE_SIGNALED) != 0;

   simple_mtx_lock(&ws->lock);
   bool lost = ws->device_lost;
   if (!lost && ws->sync_cache_count > 0) {
      /* Reuse a retired monitored fence from the pool: zero kernel syncobj
       * create/destroy transitions and zero VidMm GPU VA page-table churn. */
      for (uint32_t i = ws->sync_cache_count; i > 0; --i) {
         uint32_t idx = i - 1;
         const volatile uint64_t *cpu_va = ws->sync_cache[idx].cpu_va;
         uint64_t cur = *cpu_va;
         if (cur < ws->sync_cache[idx].min_ready)
            continue;
         if (want_signaled && cur == 0)
            continue;
         agx_kmt_handle kmt = ws->sync_cache[idx].kmt;
         ws->sync_cache[idx] = ws->sync_cache[--ws->sync_cache_count];
         uint32_t h = agx_d3dkmt_sync_table_add(&ws->syncs, kmt, cpu_va, cur);
         if (h == 0) {
            ws->sync_cache[ws->sync_cache_count].kmt = kmt;
            ws->sync_cache[ws->sync_cache_count].cpu_va = cpu_va;
            ws->sync_cache[ws->sync_cache_count].min_ready = cur;
            ws->sync_cache_count++;
            simple_mtx_unlock(&ws->lock);
            errno = ENOMEM;
            return -1;
         }
         struct agx_d3dkmt_sync *s = agx_d3dkmt_sync_table_get(&ws->syncs, h);
         if (want_signaled) {
            s->base = cur - 1;
            s->timeline_offset = cur - 1;
         } else {
            s->base = cur;
            s->timeline_offset = cur;
         }
         s->last_request = cur;
         s->submitted = cur;
         s->last_signal_ctx = 0;
         s->last_signal_val = 0;
         s->foreign_signal_val = 0;
         simple_mtx_unlock(&ws->lock);
         *handle = h;
         return 0;
      }
   }
   simple_mtx_unlock(&ws->lock);
   if (lost) {
      errno = EIO;
      return -1;
   }

   /*
    * DRM_SYNCOBJ_CREATE_SIGNALED means "already signalled". With the epoch
    * model that is simply an initial fence value of 1, since binary-signalled
    * is defined as fence >= base + 1 and base starts at 0.
    */
   const uint64_t initial = want_signaled ? 1 : 0;

   struct agx_kmt_createsyncobj2 create = {
      .hDevice = ws->device,
      .Info =
         {
            .Type = AGX_KMT_SYNC_MONITORED_FENCE,
            .MonitoredFence = {.InitialFenceValue = initial},
         },
   };

   if (agx_d3dkmt_create_monitored_fence(ws, &create, "sync object") != 0)
      return -1;

   simple_mtx_lock(&ws->lock);
   uint32_t h = ws->device_lost
                   ? 0
                   : agx_d3dkmt_sync_table_add(
                        &ws->syncs, create.hSyncObject,
                        (const volatile uint64_t *)create.Info.MonitoredFence
                           .FenceValueCPUVirtualAddress,
                        initial);
   lost = ws->device_lost;
   simple_mtx_unlock(&ws->lock);

   if (h == 0) {
      struct agx_kmt_destroysyncobj d = {.hSyncObject = create.hSyncObject};
      ws->fns.DestroySynchronizationObject(&d);
      errno = lost ? EIO : ENOMEM;
      return -1;
   }

   *handle = h;
   return 0;
}

static void
d3dkmt_flush_deferred_for_handles(struct agx_d3dkmt_winsys *ws,
                                  const uint32_t *handles, unsigned count)
{
   (void)handles;
   (void)count;
   if (__atomic_load_n(&ws->deferred_ctxs, __ATOMIC_ACQUIRE) == 0)
      return;

   /* Flush every deferred context before a CPU wait or syncobj transfer: a
    * GPU queue waiting on a foreign deferred queue (e.g. copy -> compute ->
    * CPU wait) does not show up in the waited syncobj's last_signal_ctx. */
   (void)agx_d3dkmt_flush_queue(ws->dev, 0);
}

/* Flush Wave C deferred batches only when at least one handle in `handles`
 * has an unsubmitted deferred signal (for binary handles: last_request >
 * submitted; for timeline handles with non-zero points[i]: timeline_offset +
 * points[i] > submitted && last_request > submitted), or — when `check_waits`
 * is true (destroy/reset) — is referenced by a deferred context's wait/signal
 * list. Avoids breaking Wave C coalescing on unrelated syncobj queries,
 * already-submitted timeline polls, resets, and destroys. */
static void
d3dkmt_flush_deferred_if_referenced(struct agx_d3dkmt_winsys *ws,
                                    const uint32_t *handles,
                                    const uint64_t *points,
                                    unsigned count,
                                    bool check_waits)
{
   if (__atomic_load_n(&ws->deferred_ctxs, __ATOMIC_ACQUIRE) == 0 ||
       count == 0)
      return;

   bool need_flush = false;
   simple_mtx_lock(&ws->lock);
   for (unsigned i = 0; i < count && !need_flush; ++i) {
      struct agx_d3dkmt_sync *s =
         agx_d3dkmt_sync_table_get(&ws->syncs, handles[i]);
      if (s == NULL)
         continue;
      if (points != NULL && points[i] != 0) {
         const uint64_t want = s->timeline_offset + points[i];
         if (want > s->submitted && s->last_request > s->submitted) {
            need_flush = true;
            break;
         }
      } else if (s->last_request > s->submitted) {
         need_flush = true;
         break;
      }
      if (check_waits) {
         for (uint32_t c = 0; c < ws->ctx_capacity && !need_flush; ++c) {
            struct agx_d3dkmt_ctx *ctx = &ws->ctxs[c];
            if (ctx->hContext == 0 ||
                (ctx->defer_hw_cmds == 0 && !ctx->defer_flushing))
               continue;
            for (uint32_t j = 0; j < ctx->defer_sig_count; ++j) {
               if (ctx->defer_sigs[j].kmt == s->kmt) {
                  need_flush = true;
                  break;
               }
            }
            for (uint32_t j = 0; j < ctx->defer_wait_count && !need_flush; ++j) {
               if (ctx->defer_waits[j] == s->kmt) {
                  need_flush = true;
                  break;
               }
            }
         }
      }
   }
   simple_mtx_unlock(&ws->lock);

   if (need_flush)
      (void)agx_d3dkmt_flush_queue(ws->dev, 0);
}

static int
d3dkmt_syncobj_destroy(struct util_sync_provider *p, uint32_t handle)
{
   struct agx_d3dkmt_winsys *ws = ws_of(p);
   agx_kmt_handle kmt = 0;

   d3dkmt_flush_deferred_if_referenced(ws, &handle, NULL, 1, true);

   simple_mtx_lock(&ws->lock);
   struct agx_d3dkmt_sync *s = agx_d3dkmt_sync_table_get(&ws->syncs, handle);
   if (s != NULL) {
      const volatile uint64_t *cpu_va = s->cpu_va;
      uint64_t min_ready = s->last_request > s->base ? s->last_request : s->base;
      kmt = agx_d3dkmt_sync_table_remove(&ws->syncs, handle);
      if (kmt != 0 && !ws->device_lost && cpu_va != NULL &&
          ws->sync_cache_count < AGX_D3DKMT_SYNC_CACHE_SIZE) {
         ws->sync_cache[ws->sync_cache_count].kmt = kmt;
         ws->sync_cache[ws->sync_cache_count].cpu_va = cpu_va;
         ws->sync_cache[ws->sync_cache_count].min_ready = min_ready;
         ws->sync_cache_count++;
         simple_mtx_unlock(&ws->lock);
         return 0;
      }
   }
   simple_mtx_unlock(&ws->lock);

   if (kmt == 0) {
      errno = EINVAL;
      return -1;
   }

   struct agx_kmt_destroysyncobj d = {.hSyncObject = kmt};
   agx_kmt_status st = ws->fns.DestroySynchronizationObject(&d);
   return AGX_KMT_SUCCESS(st) ? 0 : agx_d3dkmt_fail(st);
}

/* fd-based slots: see the file header. */
static int
d3dkmt_syncobj_handle_to_fd(struct util_sync_provider *p, uint32_t handle,
                            int *out_obj_fd)
{
   (void)p, (void)handle, (void)out_obj_fd;
   return -EINVAL;
}

static int
d3dkmt_syncobj_fd_to_handle(struct util_sync_provider *p, int obj_fd,
                            uint32_t *handle)
{
   (void)p, (void)obj_fd, (void)handle;
   return -EINVAL;
}

static int
d3dkmt_syncobj_import_sync_file(struct util_sync_provider *p, uint32_t handle,
                                int sync_file_fd)
{
   (void)p, (void)handle, (void)sync_file_fd;
   return -EINVAL;
}

static int
d3dkmt_syncobj_export_sync_file(struct util_sync_provider *p, uint32_t handle,
                                int *out_sync_file_fd)
{
   (void)p, (void)handle, (void)out_sync_file_fd;
   return -EINVAL;
}

/*
 * The one wait implementation, shared by wait() and timeline_wait(): the only
 * difference between them is where the per-handle fence value comes from.
 */
static int
d3dkmt_wait_common(struct util_sync_provider *p, uint32_t *handles,
                   const uint64_t *points, unsigned num_handles,
                   int64_t timeout_nsec, unsigned flags,
                   uint32_t *first_signaled)
{
   struct agx_d3dkmt_winsys *ws = ws_of(p);
   agx_kmt_handle stack_kmt[8];
   uint64_t stack_values[8];
   const volatile uint64_t *stack_current[8];
   agx_kmt_handle *kmt = stack_kmt;
   uint64_t *values = stack_values;
   const volatile uint64_t **current = stack_current;
   bool registered_waiter = false;
   unsigned registered_count = 0;
   int ret = -1;
   int64_t perf_t0 = 0;

   if (num_handles == 0)
      return 0;
   const int64_t wait_start_ns = ws->v6_log ? now_nsec() : 0;

   if (num_handles > ARRAY_SIZE(stack_kmt)) {
      kmt = malloc((size_t)num_handles * sizeof(*kmt));
      values = malloc((size_t)num_handles * sizeof(*values));
      current = malloc((size_t)num_handles * sizeof(*current));
      if (kmt == NULL || values == NULL || current == NULL) {
         errno = ENOMEM;
         goto out;
      }
   }

   const bool wait_any = !(flags & DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL);

   /*
    * DRM_SYNCOBJ_WAIT_FLAGS_WAIT_AVAILABLE (VK_SYNC_WAIT_PENDING) asks whether
    * a signal for the requested point has been SUBMITTED to the kernel yet,
    * NOT whether the GPU has retired it.  This is load-bearing for Mesa's
    * vk_queue threaded-submit / binary-semaphore move protocol: returning early
    * before the producer submits lets vk_sync_move swap out the syncobj handle
    * underneath a queued submit, while waiting for GPU retirement unnecessarily
    * forces the submit thread on every in-flight timeline semaphore.
    */
   if (flags & DRM_SYNCOBJ_WAIT_FLAGS_WAIT_AVAILABLE) {
      /* Register as an active waiter BEFORE flushing deferred submits so any
       * concurrent producer entering Wave C sees waiter_count > 0 and flushes
       * immediately instead of deferring a signal we are sleeping on. */
      simple_mtx_lock(&ws->lock);
      if (ws->device_lost) {
         simple_mtx_unlock(&ws->lock);
         errno = EIO;
         ret = -1;
         goto out;
      }
      for (unsigned i = 0; i < num_handles; ++i) {
         struct agx_d3dkmt_sync *s =
            agx_d3dkmt_sync_table_get(&ws->syncs, handles[i]);
         if (s == NULL) {
            for (unsigned j = 0; j < i; ++j) {
               struct agx_d3dkmt_sync *prev =
                  agx_d3dkmt_sync_table_get(&ws->syncs, handles[j]);
               if (prev != NULL && prev->kmt == kmt[j] && prev->waiter_count > 0)
                  prev->waiter_count--;
            }
            simple_mtx_unlock(&ws->lock);
            errno = EINVAL;
            ret = -1;
            goto out;
         }
         kmt[i] = s->kmt;
         s->waiter_count++;
      }
      registered_waiter = true;
      registered_count = num_handles;
      simple_mtx_unlock(&ws->lock);

      for (;;) {
         d3dkmt_flush_deferred_for_handles(ws, handles, num_handles);

         AcquireSRWLockExclusive(&ws->sync_avail_lock);
         uint64_t seq = ws->sync_avail_seq;
         ReleaseSRWLockExclusive(&ws->sync_avail_lock);

         simple_mtx_lock(&ws->lock);
         if (ws->device_lost) {
            simple_mtx_unlock(&ws->lock);
            errno = EIO;
            ret = -1;
            goto out;
         }
         bool all_ready = true;
         bool any_ready = false;
         uint32_t first_idx = UINT32_MAX;
         for (unsigned i = 0; i < num_handles; ++i) {
            struct agx_d3dkmt_sync *s =
               agx_d3dkmt_sync_table_get(&ws->syncs, handles[i]);
            if (s == NULL) {
               simple_mtx_unlock(&ws->lock);
               errno = EINVAL;
               ret = -1;
               goto out;
            }
            uint64_t target = (points && points[i] != 0)
                                 ? (s->timeline_offset + points[i])
                                 : agx_d3dkmt_binary_wait_value(s);
            uint64_t cur = s->submitted;
            if (s->cpu_va != NULL) {
               uint64_t gpu = *s->cpu_va;
               if (gpu > cur)
                  cur = gpu;
            }
            if (cur >= target) {
               any_ready = true;
               if (first_idx == UINT32_MAX)
                  first_idx = i;
            } else {
               all_ready = false;
            }
         }
         simple_mtx_unlock(&ws->lock);

         if ((wait_any && any_ready) || (!wait_any && all_ready)) {
            if (first_signaled && first_idx != UINT32_MAX)
               *first_signaled = first_idx;
            ret = 0;
            goto out;
         }

         uint32_t ms_avail = agx_d3dkmt_timeout_to_ms(timeout_nsec, now_nsec());
         if (ms_avail == 0) {
            errno = ETIME;
            ret = -1;
            goto out;
         }

         AcquireSRWLockExclusive(&ws->sync_avail_lock);
         if (ws->sync_avail_seq == seq) {
            DWORD dw = (ms_avail == AGX_D3DKMT_INFINITE) ? INFINITE : (DWORD)ms_avail;
            SleepConditionVariableSRW(&ws->sync_avail_cv, &ws->sync_avail_lock, dw, 0);
         }
         ReleaseSRWLockExclusive(&ws->sync_avail_lock);
      }
   }

   simple_mtx_lock(&ws->lock);
   if (ws->device_lost) {
      simple_mtx_unlock(&ws->lock);
      errno = EIO;
      goto out;
   }
   for (unsigned i = 0; i < num_handles; ++i) {
      struct agx_d3dkmt_sync *s =
         agx_d3dkmt_sync_table_get(&ws->syncs, handles[i]);
      if (s == NULL) {
         simple_mtx_unlock(&ws->lock);
         errno = EINVAL;
         goto out;
      }
      kmt[i] = s->kmt;
      /* In DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT, point == 0 selects binary syncobj
       * semantics (used for mixed binary+timeline waits). */
      values[i] = (points && points[i] != 0)
                     ? (s->timeline_offset + points[i])
                     : agx_d3dkmt_binary_wait_value(s);
      current[i] = s->cpu_va;
   }
   simple_mtx_unlock(&ws->lock);

   uint32_t ms = agx_d3dkmt_timeout_to_ms(timeout_nsec, now_nsec());

   enum agx_d3dkmt_cpu_wait_state state = agx_d3dkmt_cpu_wait_probe(
      current, values, num_handles, wait_any, first_signaled);
   if (state == AGX_D3DKMT_CPU_WAIT_SATISFIED) {
      MemoryBarrier();
      ret = 0;
      goto out;
   }
   if (state == AGX_D3DKMT_CPU_WAIT_INVALID) {
      errno = EIO;
      goto out;
   }

   /* For blocking waits (including wait-before-signal timeline waits), register
    * waiter_count BEFORE flushing deferred batches so any producer that submits
    * the awaited signal afterwards flushes Wave C immediately instead of
    * buffering it while we block in the kernel. */
   if (ms != 0) {
      if (unlikely(agx_perfstats_on))
         perf_t0 = now_nsec();
      simple_mtx_lock(&ws->lock);
      for (unsigned i = 0; i < num_handles; ++i) {
         struct agx_d3dkmt_sync *s =
            agx_d3dkmt_sync_table_get(&ws->syncs, handles[i]);
         if (s != NULL && s->kmt == kmt[i])
            s->waiter_count++;
      }
      registered_waiter = true;
      registered_count = num_handles;
      simple_mtx_unlock(&ws->lock);
   }

   /* Internal non-blocking retirement/poll probes (agx_cleanup_batches,
    * agx_poll_batch) must never break Wave C coalescing on unsatisfied
    * handles; return ETIME directly after the CPU-VA probe above. */
   if (ms == 0 && (flags & AGX_D3DKMT_SYNCOBJ_WAIT_NO_FLUSH)) {
      errno = ETIME;
      ret = -1;
      goto out;
   }

   /* Ensure any deferred multi-command batch that will signal one of these
    * handles/points has been submitted to KMD even on non-blocking (ms == 0)
    * polls such as vkGetFenceStatus() or D3D11 QueryGetData(DONOTFLUSH). Only
    * flush if one of the polled handles/points actually has an unsubmitted
    * deferred signal so polling an older frame's fence does not break
    * coalescing on newer deferred work. */
   if (ms == 0)
      d3dkmt_flush_deferred_if_referenced(ws, handles, points, num_handles, false);
   else
      d3dkmt_flush_deferred_for_handles(ws, handles, num_handles);
   state = agx_d3dkmt_cpu_wait_probe(current, values, num_handles, wait_any,
                                     first_signaled);
   if (state == AGX_D3DKMT_CPU_WAIT_SATISFIED) {
      MemoryBarrier();
      ret = 0;
      goto out;
   }
   if (state == AGX_D3DKMT_CPU_WAIT_INVALID) {
      errno = EIO;
      goto out;
   }

   if (ms == 0) {
      errno = ETIME;
      ret = -1;
      goto out;
   }

   /* Spin briefly on both finite and infinite waits to catch fast compute
    * completions with zero syscall overhead, then sleep on a kernel event/sync
    * wait for immediate GPU IRQ wakeup (avoiding 15.6 ms Sleep(1) tick stalls):
    * - Runtime-bridge devices (AuroraD3D11 / WinUI 3 / DWM) cap at 50 us.
    * - Standalone Vulkan spins up to 2500 us universally across Apple GPUs. */
   ULONGLONG start_ms = (ms != AGX_D3DKMT_INFINITE) ? GetTickCount64() : 0;
   static LONGLONG cached_qpc_freq = 0;
   LONGLONG freq = cached_qpc_freq;
   if (freq <= 0) {
      LARGE_INTEGER qf = {0};
      if (QueryPerformanceFrequency(&qf) && qf.QuadPart > 0) {
         freq = qf.QuadPart;
         cached_qpc_freq = freq;
      }
   }
   if (freq > 0) {
      LARGE_INTEGER spin_start = {0};
      QueryPerformanceCounter(&spin_start);
      LONGLONG spin_us = agxw_bridge_is_sentinel(ws->device) ? 50ll : 2500ll;
      LONGLONG spin_budget = (freq * spin_us) / 1000000ll;
      for (;;) {
         state = agx_d3dkmt_cpu_wait_probe(current, values, num_handles,
                                           wait_any, first_signaled);
         if (state == AGX_D3DKMT_CPU_WAIT_SATISFIED) {
            MemoryBarrier();
            ret = 0;
            goto out;
         }
         if (state == AGX_D3DKMT_CPU_WAIT_INVALID) {
            errno = EIO;
            ret = -1;
            goto out;
         }
         LARGE_INTEGER now_qpc;
         QueryPerformanceCounter(&now_qpc);
         if (now_qpc.QuadPart - spin_start.QuadPart >= spin_budget)
            break;
         YieldProcessor();
      }
   }

   if (ms != AGX_D3DKMT_INFINITE) {
      ULONGLONG elapsed = GetTickCount64() - start_ms;
      if (elapsed >= ms) {
         errno = ETIME;
         ret = -1;
         goto out;
      }
      DWORD rem_ms = (DWORD)(ms - elapsed);
      if (rem_ms > 50u) {
         if (agx_d3dkmt_wait_cpu_event(ws, kmt, current, values, num_handles,
                                       wait_any, 50u, first_signaled) == 0) {
            ret = 0;
            goto out;
         }
         if (errno != ETIME) {
            ret = -1;
            goto out;
         }
         d3dkmt_flush_deferred_for_handles(ws, handles, num_handles);
         elapsed = GetTickCount64() - start_ms;
         if (elapsed >= ms) {
            errno = ETIME;
            ret = -1;
            goto out;
         }
         rem_ms = (DWORD)(ms - elapsed);
      }
      ret = agx_d3dkmt_wait_cpu_event(ws, kmt, current, values, num_handles,
                                      wait_any, rem_ms, first_signaled);
      goto out;
   }

   /* Wait up to 50 ms first; if still blocked and another thread queued a
    * deferred batch on any context (e.g. copy/async compute -> graphics), flush
    * all deferred contexts so indirect multi-queue chains never deadlock. */
   if (agx_d3dkmt_wait_cpu_event(ws, kmt, current, values, num_handles,
                                 wait_any, 50u, first_signaled) == 0) {
      ret = 0;
      goto out;
   }
   if (errno != ETIME) {
      ret = -1;
      goto out;
   }
   d3dkmt_flush_deferred_for_handles(ws, handles, num_handles);

   /* For infinite waits, wait up to 5 s next; if still blocked, emit a
    * one-shot diagnostic with stack RVAs and syncobj state so any deadlock
    * identifies its exact caller and fence, flush again, then resume. */
   if (agx_d3dkmt_wait_cpu_event(ws, kmt, current, values, num_handles,
                                 wait_any, 5000u, first_signaled) == 0) {
      ret = 0;
      goto out;
   }
   if (errno == ETIME) {
      d3dkmt_flush_deferred_for_handles(ws, handles, num_handles);
      static uint32_t stall_logs;
      if (__atomic_fetch_add(&stall_logs, 1u, __ATOMIC_RELAXED) < 8u) {
         void *frames[8] = {0};
         USHORT nf = CaptureStackBackTrace(0, 8, frames, NULL);
         HMODULE self_mod = NULL;
         GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                            GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                            (LPCSTR)(uintptr_t)&d3dkmt_wait_common, &self_mod);
         uintptr_t base = (uintptr_t)self_mod;
         simple_mtx_lock(&ws->lock);
         fprintf(stderr,
                 "agxw-stall5s: tid=%lu handles=%u wait_any=%d flags=0x%x "
                 "deferred_ctxs=%u active_submits=%u lost=%d\n",
                 (unsigned long)GetCurrentThreadId(), num_handles,
                 (int)wait_any, flags,
                 __atomic_load_n(&ws->deferred_ctxs, __ATOMIC_RELAXED),
                 ws->active_submits, (int)ws->device_lost);
         fprintf(stderr, "agxw-stall5s:   bt(mod=0x%llx):",
                 (unsigned long long)base);
         for (USHORT fi = 0; fi < nf; ++fi) {
            uintptr_t ip = (uintptr_t)frames[fi];
            if (base && ip >= base && ip < base + 0x10000000ull)
               fprintf(stderr, " +0x%llx", (unsigned long long)(ip - base));
            else
               fprintf(stderr, " 0x%llx", (unsigned long long)ip);
         }
         fprintf(stderr, "\n");
         for (unsigned i = 0; i < num_handles && i < 8u; ++i) {
            struct agx_d3dkmt_sync *s =
               agx_d3dkmt_sync_table_get(&ws->syncs, handles[i]);
            uint64_t cur_v = current[i] ? *current[i] : 0ull;
            if (s) {
               fprintf(stderr,
                       "agxw-stall5s:   h[%u]=%u kmt=0x%x want=%llu cur=%llu "
                       "sub=%llu req=%llu off=%llu base=%llu ctx=0x%x val=%llu waiters=%u\n",
                       i, handles[i], (unsigned)kmt[i],
                       (unsigned long long)values[i], (unsigned long long)cur_v,
                       (unsigned long long)s->submitted,
                       (unsigned long long)s->last_request,
                       (unsigned long long)s->timeline_offset,
                       (unsigned long long)s->base,
                       (unsigned)s->last_signal_ctx,
                       (unsigned long long)s->last_signal_val,
                       s->waiter_count);
            }
         }
         for (uint32_t ci = 0; ci < ws->ctx_capacity; ++ci) {
            if (ws->ctxs[ci].hContext != 0 &&
                (ws->ctxs[ci].defer_hw_cmds > 0 || ws->ctxs[ci].defer_flushing ||
                 ws->ctxs[ci].submit_refs > 0 ||
                 (ws->ctxs[ci].fence_cpu && *ws->ctxs[ci].fence_cpu < ws->ctxs[ci].fence_next))) {
               fprintf(stderr,
                       "agxw-stall5s:   ctx[%u]=0x%x defer=%u flush=%d refs=%u fence=%llu/%llu\n",
                       ci + 1, (unsigned)ws->ctxs[ci].hContext,
                       ws->ctxs[ci].defer_hw_cmds, (int)ws->ctxs[ci].defer_flushing,
                       ws->ctxs[ci].submit_refs,
                       ws->ctxs[ci].fence_cpu ? (unsigned long long)*ws->ctxs[ci].fence_cpu : 0ull,
                       (unsigned long long)ws->ctxs[ci].fence_next);
            }
         }
         fflush(stderr);
         simple_mtx_unlock(&ws->lock);
      }
   } else {
      ret = -1;
      goto out;
   }

   struct agx_kmt_waitsyncfromcpu wait = {
      .hDevice = ws->device,
      .ObjectCount = num_handles,
      .ObjectHandleArray = kmt,
      .FenceValueArray = values,
      .hAsyncEvent = NULL,
      .Flags = wait_any ? AGX_KMT_WAITCPU_WAITANY : 0,
   };

   agx_kmt_status st = ws->fns.WaitForSynchronizationObjectFromCpu(&wait);
   if (!AGX_KMT_SUCCESS(st)) {
      ret = agx_d3dkmt_fail(st);
      goto out;
   }

   MemoryBarrier();
   state = agx_d3dkmt_cpu_wait_probe(current, values, num_handles, wait_any,
                                      first_signaled);
   if (state != AGX_D3DKMT_CPU_WAIT_SATISFIED) {
      errno = EIO;
      goto out;
   }

   ret = 0;

out:
   if (perf_t0)
      agx_perf_record_wait(AGX_PERF_WAIT_SYNCOBJ, now_nsec() - perf_t0);
   if (registered_waiter) {
      simple_mtx_lock(&ws->lock);
      for (unsigned i = 0; i < registered_count; ++i) {
         struct agx_d3dkmt_sync *s =
            agx_d3dkmt_sync_table_get(&ws->syncs, handles[i]);
         if (s != NULL && s->kmt == kmt[i] && s->waiter_count > 0)
            s->waiter_count--;
      }
      simple_mtx_unlock(&ws->lock);
   }
   /* Version-6 diagnostics: the first CPU fence wait that took over 2 s
    * (QueryPerformanceCounter, monotonic), once per winsys. */
   if (ws->v6_log && wait_start_ns > 0) {
      const int64_t waited = now_nsec() - wait_start_ns;
      if (waited > 2000000000ll && agx_d3dkmt_v6_first(ws, AGX_D3DKMT_V6_FENCE_2S)) {
         const int saved_errno = errno;
         fprintf(stderr, "agxw-v6: fence-wait over 2 s: waited_ms=%lld handles=%u "
                         "first_value=%llu first_current=%llu ret=%d\n",
                 (long long)(waited / 1000000ll), num_handles,
                 values ? (unsigned long long)values[0] : 0ull,
                 current && current[0] ? (unsigned long long)*current[0] : 0ull, ret);
         fflush(stderr);
         errno = saved_errno;
      }
   }
   if (kmt != stack_kmt)
      free(kmt);
   if (values != stack_values)
      free(values);
   if (current != stack_current)
      free(current);
   return ret;
}

static int
d3dkmt_syncobj_wait(struct util_sync_provider *p, uint32_t *handles,
                    unsigned num_handles, int64_t timeout_nsec, unsigned flags,
                    uint32_t *first_signaled)
{
   return d3dkmt_wait_common(p, handles, NULL, num_handles, timeout_nsec, flags,
                             first_signaled);
}

static int
d3dkmt_syncobj_timeline_wait(struct util_sync_provider *p, uint32_t *handles,
                             uint64_t *points, unsigned num_handles,
                             int64_t timeout_nsec, unsigned flags,
                             uint32_t *first_signaled)
{
   return d3dkmt_wait_common(p, handles, points, num_handles, timeout_nsec,
                             flags, first_signaled);
}

/*
 * Binary reset. Nothing is asked of the kernel at all: the fence stays where
 * it is and the epoch moves up to meet it.
 */
static int
d3dkmt_syncobj_reset(struct util_sync_provider *p, const uint32_t *handles,
                     uint32_t handle_count)
{
   struct agx_d3dkmt_winsys *ws = ws_of(p);

   d3dkmt_flush_deferred_if_referenced(ws, handles, NULL, handle_count, true);

   simple_mtx_lock(&ws->lock);
   if (ws->device_lost) {
      simple_mtx_unlock(&ws->lock);
      errno = EIO;
      return -1;
   }
   for (uint32_t i = 0; i < handle_count; ++i) {
      struct agx_d3dkmt_sync *s =
         agx_d3dkmt_sync_table_get(&ws->syncs, handles[i]);
      if (s == NULL) {
         simple_mtx_unlock(&ws->lock);
         errno = EINVAL;
         return -1;
      }
      s->base = agx_d3dkmt_binary_reset_base(s);
      s->last_signal_ctx = 0;
      s->last_signal_val = 0;
      s->foreign_signal_val = 0;
   }
   simple_mtx_unlock(&ws->lock);

   return 0;
}

static int
d3dkmt_syncobj_signal(struct util_sync_provider *p, const uint32_t *handles,
                      uint32_t handle_count)
{
   struct agx_d3dkmt_winsys *ws = ws_of(p);
   agx_kmt_handle stack_kmt[8];
   uint64_t stack_values[8];
   uint32_t stack_sig_handles[8];
   agx_kmt_handle *kmt = stack_kmt;
   uint64_t *values = stack_values;
   uint32_t *sig_handles = stack_sig_handles;
   uint32_t n = 0;
   int ret = -1;

   if (handle_count == 0)
      return 0;

   d3dkmt_flush_deferred_for_handles(ws, handles, handle_count);

   if (handle_count > ARRAY_SIZE(stack_kmt)) {
      kmt = malloc((size_t)handle_count * sizeof(*kmt));
      values = malloc((size_t)handle_count * sizeof(*values));
      sig_handles = malloc((size_t)handle_count * sizeof(*sig_handles));
      if (kmt == NULL || values == NULL || sig_handles == NULL) {
         errno = ENOMEM;
         goto out;
      }
   }

   simple_mtx_lock(&ws->lock);
   if (ws->device_lost) {
      simple_mtx_unlock(&ws->lock);
      errno = EIO;
      goto out;
   }
   for (uint32_t i = 0; i < handle_count; ++i) {
      struct agx_d3dkmt_sync *s =
         agx_d3dkmt_sync_table_get(&ws->syncs, handles[i]);
      if (s == NULL) {
         simple_mtx_unlock(&ws->lock);
         errno = EINVAL;
         goto out;
      }

      /* Signalling an already-signalled binary syncobj is a no-op in DRM but
       * would be an illegal fence rewind here, so drop it. */
      bool skip = false;
      uint64_t v = agx_d3dkmt_binary_signal_value(s, &skip);
      if (skip)
         continue;

      kmt[n] = s->kmt;
      values[n] = v;
      sig_handles[n] = handles[i];
      s->last_request = v;
      s->last_signal_ctx = 0;
      s->last_signal_val = 0;
      s->foreign_signal_val = 0;
      n++;
   }
   simple_mtx_unlock(&ws->lock);

   if (n == 0) {
      ret = 0;
      goto out;
   }

   struct agx_kmt_signalsyncfromcpu signal = {
      .hDevice = ws->device,
      .ObjectCount = n,
      .ObjectHandleArray = kmt,
      .FenceValueArray = values,
   };

   agx_kmt_status st = ws->fns.SignalSynchronizationObjectFromCpu(&signal);
   if (!AGX_KMT_SUCCESS(st)) {
      ret = agx_d3dkmt_fail(st);
      agx_d3dkmt_mark_device_lost(ws, NULL);
   } else {
      simple_mtx_lock(&ws->lock);
      for (uint32_t i = 0; i < n; ++i) {
         struct agx_d3dkmt_sync *s =
            agx_d3dkmt_sync_table_get(&ws->syncs, sig_handles[i]);
         if (s != NULL && values[i] > s->submitted)
            s->submitted = values[i];
      }
      simple_mtx_unlock(&ws->lock);
      agx_d3dkmt_notify_sync_avail(ws);
      ret = 0;
   }

out:
   if (kmt != stack_kmt)
      free(kmt);
   if (values != stack_values)
      free(values);
   if (sig_handles != stack_sig_handles)
      free(sig_handles);
   return ret;
}

static int
d3dkmt_syncobj_timeline_signal(struct util_sync_provider *p,
                               const uint32_t *handles, uint64_t *points,
                               uint32_t handle_count)
{
   struct agx_d3dkmt_winsys *ws = ws_of(p);
   agx_kmt_handle stack_kmt[8];
   uint64_t stack_vals[8];
   agx_kmt_handle *kmt = stack_kmt;
   uint64_t *vals = stack_vals;
   int ret = -1;

   if (handle_count == 0)
      return 0;

   d3dkmt_flush_deferred_for_handles(ws, handles, handle_count);

   if (handle_count > ARRAY_SIZE(stack_kmt)) {
      kmt = malloc((size_t)handle_count * sizeof(*kmt));
      vals = malloc((size_t)handle_count * sizeof(*vals));
      if (kmt == NULL || vals == NULL) {
         errno = ENOMEM;
         goto out;
      }
   }

   simple_mtx_lock(&ws->lock);
   if (ws->device_lost) {
      simple_mtx_unlock(&ws->lock);
      errno = EIO;
      goto out;
   }
   for (uint32_t i = 0; i < handle_count; ++i) {
      struct agx_d3dkmt_sync *s =
         agx_d3dkmt_sync_table_get(&ws->syncs, handles[i]);
      if (s == NULL) {
         simple_mtx_unlock(&ws->lock);
         errno = EINVAL;
         goto out;
      }
      uint64_t raw = s->timeline_offset + points[i];
      kmt[i] = s->kmt;
      vals[i] = raw;
      if (raw > s->last_request)
         s->last_request = raw;
      s->last_signal_ctx = 0;
      s->last_signal_val = 0;
      s->foreign_signal_val = 0;
   }
   simple_mtx_unlock(&ws->lock);

   struct agx_kmt_signalsyncfromcpu signal = {
      .hDevice = ws->device,
      .ObjectCount = handle_count,
      .ObjectHandleArray = kmt,
      .FenceValueArray = vals,
   };

   agx_kmt_status st = ws->fns.SignalSynchronizationObjectFromCpu(&signal);
   if (!AGX_KMT_SUCCESS(st)) {
      ret = agx_d3dkmt_fail(st);
      agx_d3dkmt_mark_device_lost(ws, NULL);
   } else {
      simple_mtx_lock(&ws->lock);
      for (uint32_t i = 0; i < handle_count; ++i) {
         struct agx_d3dkmt_sync *s =
            agx_d3dkmt_sync_table_get(&ws->syncs, handles[i]);
         if (s != NULL && vals[i] > s->submitted)
            s->submitted = vals[i];
      }
      simple_mtx_unlock(&ws->lock);
      agx_d3dkmt_notify_sync_avail(ws);
      ret = 0;
   }

out:
   if (kmt != stack_kmt)
      free(kmt);
   if (vals != stack_vals)
      free(vals);
   return ret;
}

/*
 * Non-blocking read of a timeline value. This is the slot that makes Q5
 * load-bearing: with FenceValueCPUVirtualAddress it is a plain load, and
 * without it there is no non-blocking read in the entire D3DKMT surface --
 * agx_d3dkmt_sync_current() then reports the last value we requested, which
 * is an over-estimate of completion rather than a block.
 */
static int
d3dkmt_syncobj_query(struct util_sync_provider *p, uint32_t *handles,
                     uint64_t *points, uint32_t handle_count, uint32_t flags)
{
   struct agx_d3dkmt_winsys *ws = ws_of(p);

   /* Polling GPU completion (vkGetSemaphoreCounterValue / GetCompletedValue)
    * must flush any Wave C deferred batch that will signal these handles,
    * otherwise a spinning poller deadlocks waiting for an unsubmitted batch.
    * Internal progress/reap polls pass AGX_D3DKMT_SYNCOBJ_QUERY_NO_FLUSH so
    * reading already-retired queue progress never breaks Wave C coalescing. */
   if (!(flags & (DRM_SYNCOBJ_QUERY_FLAGS_LAST_SUBMITTED |
                  AGX_D3DKMT_SYNCOBJ_QUERY_NO_FLUSH)))
      d3dkmt_flush_deferred_if_referenced(ws, handles, NULL, handle_count, false);

   simple_mtx_lock(&ws->lock);
   if (ws->device_lost) {
      simple_mtx_unlock(&ws->lock);
      errno = EIO;
      return -1;
   }
   for (uint32_t i = 0; i < handle_count; ++i) {
      struct agx_d3dkmt_sync *s =
         agx_d3dkmt_sync_table_get(&ws->syncs, handles[i]);
      if (s == NULL) {
         simple_mtx_unlock(&ws->lock);
         errno = EINVAL;
         return -1;
      }

      /* DRM_SYNCOBJ_QUERY_FLAGS_LAST_SUBMITTED asks for the last value
       * SUBMITTED rather than the last SIGNALLED; without it, read the actual
       * GPU-retired monitored-fence value (not agx_d3dkmt_sync_current(),
       * which clamps up to last_request for binary-epoch reset/signal math). */
      uint64_t raw;
      if (flags & DRM_SYNCOBJ_QUERY_FLAGS_LAST_SUBMITTED) {
         raw = s->last_request;
      } else {
         raw = agx_d3dkmt_sync_completed(s);
         if (s->cpu_va != NULL)
            MemoryBarrier();
      }
      points[i] = raw > s->timeline_offset ? (raw - s->timeline_offset) : 0;
   }
   simple_mtx_unlock(&ws->lock);

   return 0;
}

/* Lazily create the SynchronizationOnly context transfer needs. Caller holds
 * ws->lock. */
static agx_kmt_handle
xfer_context(struct agx_d3dkmt_winsys *ws)
{
   if (ws->xfer_ctx != 0)
      return ws->xfer_ctx;

   struct agxw_context_private priv = {
      .version = AGXW_CONTEXT_PRIVATE_VERSION,
      .struct_size = sizeof(priv),
      .priority = AGXW_PRIORITY_MEDIUM,
      .flags = AGXW_CONTEXT_PRIVATE_FLAG_VA_INTERLOCK,
      .usc_exec_base = ws->policy.usc_base,
   };
   if (agxw_context_private_validate_layout(
          &priv, sizeof(priv), ws->policy.usc_base, ws->policy.usc_size,
          &ws->policy.layout) != 0) {
      errno = EINVAL;
      return 0;
   }

   struct agx_kmt_createcontextvirtual create = {
      .hDevice = ws->device,
      .NodeOrdinal = ws->policy.node_ordinal,
      .EngineAffinity = 1,
      .pPrivateDriverData = &priv,
      .PrivateDriverDataSize = sizeof(priv),
   };

   agx_kmt_status st = ws->fns.CreateContextVirtual(&create);
   if (!AGX_KMT_SUCCESS(st)) {
      agx_d3dkmt_fail(st);
      return 0;
   }

   ws->xfer_ctx = create.hContext;
   return ws->xfer_ctx;
}

static int
d3dkmt_syncobj_transfer(struct util_sync_provider *p, uint32_t dst_handle,
                        uint64_t dst_point, uint32_t src_handle,
                        uint64_t src_point, uint32_t flags)
{
   struct agx_d3dkmt_winsys *ws = ws_of(p);
   agx_kmt_handle src_kmt, dst_kmt, ctx;

   (void)flags; /* drm.h defines none */

   const uint32_t xfer_handles[2] = {src_handle, dst_handle};
   d3dkmt_flush_deferred_for_handles(ws, xfer_handles, 2);

   simple_mtx_lock(&ws->lock);
   if (ws->device_lost) {
      simple_mtx_unlock(&ws->lock);
      errno = EIO;
      return -1;
   }
   struct agx_d3dkmt_sync *src =
      agx_d3dkmt_sync_table_get(&ws->syncs, src_handle);
   struct agx_d3dkmt_sync *dst =
      agx_d3dkmt_sync_table_get(&ws->syncs, dst_handle);
   if (src == NULL || dst == NULL) {
      simple_mtx_unlock(&ws->lock);
      errno = EINVAL;
      return -1;
   }

   uint64_t src_value, dst_value;
   if (dst_point == 0) {
      /* Compute src_value before advancing dst->base (handles src == dst). */
      src_value = src_point ? (src->timeline_offset + src_point)
                            : agx_d3dkmt_binary_wait_value(src);
      dst->base = agx_d3dkmt_binary_reset_base(dst);
      dst_value = agx_d3dkmt_binary_signal_value(dst, NULL);
   } else {
      agx_d3dkmt_sync_transfer_values(src, dst, src_point, dst_point,
                                      &src_value, &dst_value);
   }
   src_kmt = src->kmt;
   dst_kmt = dst->kmt;
   ctx = xfer_context(ws);
   if (ctx != 0 && dst_value > dst->last_request)
      dst->last_request = dst_value;
   if (ctx != 0) {
      if (dst->last_signal_ctx != 0 && dst->last_signal_ctx != ctx &&
          dst->last_signal_val > dst->foreign_signal_val)
         dst->foreign_signal_val = dst->last_signal_val;
      dst->last_signal_ctx = ctx;
      dst->last_signal_val = dst_value;
   }
   simple_mtx_unlock(&ws->lock);

   if (ctx == 0) {
      errno = ENOTSUP;
      return -1;
   }

   const agx_kmt_handle src_arr[1] = {src_kmt};
   const uint64_t src_vals[1] = {src_value};
   struct agx_kmt_waitsyncfromgpu wait = {
      .hContext = ctx,
      .ObjectCount = 1,
      .ObjectHandleArray = src_arr,
      .MonitoredFenceValueArray = src_vals,
   };

   agx_kmt_status st = ws->fns.WaitForSynchronizationObjectFromGpu(&wait);
   if (!AGX_KMT_SUCCESS(st)) {
      int ret = agx_d3dkmt_fail(st);
      agx_d3dkmt_mark_device_lost(ws, NULL);
      return ret;
   }

   const agx_kmt_handle dst_arr[1] = {dst_kmt};
   const uint64_t dst_vals[1] = {dst_value};
   struct agx_kmt_signalsyncfromgpu signal = {
      .hContext = ctx,
      .ObjectCount = 1,
      .ObjectHandleArray = dst_arr,
      .MonitoredFenceValueArray = dst_vals,
   };

   st = ws->fns.SignalSynchronizationObjectFromGpu(&signal);
   if (!AGX_KMT_SUCCESS(st)) {
      int ret = agx_d3dkmt_fail(st);
      agx_d3dkmt_mark_device_lost(ws, NULL);
      return ret;
   }
   simple_mtx_lock(&ws->lock);
   struct agx_d3dkmt_sync *dst_after =
      agx_d3dkmt_sync_table_get(&ws->syncs, dst_handle);
   if (dst_after != NULL && dst_value > dst_after->submitted)
      dst_after->submitted = dst_value;
   simple_mtx_unlock(&ws->lock);
   agx_d3dkmt_notify_sync_avail(ws);
   return 0;
}

static void
d3dkmt_sync_provider_finalize(struct util_sync_provider *p)
{
   free(p);
}

static struct util_sync_provider *
d3dkmt_sync_provider_clone(struct util_sync_provider *p)
{
   struct util_sync_provider_d3dkmt *d = (struct util_sync_provider_d3dkmt *)p;

   /* All state lives in the winsys, so a clone is another view of the same
    * device -- no handle duplication and no second syncobj table, which is
    * what makes handles minted by one provider usable by the other and by
    * submit(). */
   return util_sync_provider_d3dkmt(d->dev);
}

struct util_sync_provider *
util_sync_provider_d3dkmt(struct agx_device *dev)
{
   struct util_sync_provider_d3dkmt *d =
      CALLOC_STRUCT(util_sync_provider_d3dkmt);
   if (d == NULL)
      return NULL;

   d->dev = dev;
   d->base = (struct util_sync_provider){
      .create = d3dkmt_syncobj_create,
      .destroy = d3dkmt_syncobj_destroy,
      .handle_to_fd = d3dkmt_syncobj_handle_to_fd,
      .fd_to_handle = d3dkmt_syncobj_fd_to_handle,
      .import_sync_file = d3dkmt_syncobj_import_sync_file,
      .export_sync_file = d3dkmt_syncobj_export_sync_file,
      .wait = d3dkmt_syncobj_wait,
      .reset = d3dkmt_syncobj_reset,
      .signal = d3dkmt_syncobj_signal,
      /* Unconditional, unlike util_sync_provider_drm's DRM_CAP probe:
       * monitored fences ARE timelines, so VK_SYNC_FEATURE_TIMELINE is
       * always available (vk_drm_syncobj.c requires both slots non-NULL). */
      .timeline_signal = d3dkmt_syncobj_timeline_signal,
      .timeline_wait = d3dkmt_syncobj_timeline_wait,
      .query = d3dkmt_syncobj_query,
      .transfer = d3dkmt_syncobj_transfer,
      .finalize = d3dkmt_sync_provider_finalize,
      .clone = d3dkmt_sync_provider_clone,
   };

   return &d->base;
}
