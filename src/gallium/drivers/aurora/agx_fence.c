/*
 * Based on panfrost/pan_fence.c:
 *
 * Copyright 2022 Amazon.com, Inc. or its affiliates.
 * Copyright 2008 VMware, Inc.
 * Copyright 2014 Broadcom
 * Copyright 2018 Alyssa Rosenzweig
 * Copyright 2019 Collabora, Ltd.
 * Copyright 2012 Rob Clark
 * SPDX-License-Identifier: MIT
 */

#include <errno.h>
#include <inttypes.h>
#ifndef _WIN32
#include <xf86drm.h>
#include "util/libsync.h"
#else
#include <windows.h>
#include "drm-uapi/drm.h"
#endif
#include <string.h>
#include <unistd.h>

#include "agx_fence.h"
#include "agx_state.h"

#include "util/os_file.h"
#include "util/os_time.h"
#include "util/u_inlines.h"

#ifdef _WIN32
static int64_t
agx_win_abs_timeout(uint64_t timeout)
{
   if (timeout == 0)
      return 0;
   if (timeout == OS_TIMEOUT_INFINITE)
      return INT64_MAX;
   LARGE_INTEGER freq, ctr;
   if (!QueryPerformanceFrequency(&freq) || freq.QuadPart == 0)
      return INT64_MAX;
   QueryPerformanceCounter(&ctr);
   int64_t sec = ctr.QuadPart / freq.QuadPart;
   int64_t rem = ctr.QuadPart % freq.QuadPart;
   int64_t now = sec * INT64_C(1000000000) +
                 (rem * INT64_C(1000000000)) / freq.QuadPart;
   if (timeout > (uint64_t)(INT64_MAX - now))
      return INT64_MAX;
   return now + (int64_t)timeout;
}
#endif

static int
agx_drm_error(int ret)
{
   if (ret >= 0)
      return 0;
   if (ret == -1)
      return errno ? errno : EIO;
   return -ret;
}

static int
agx_syncobj_wait_eintr(struct agx_screen *screen, uint32_t *handles,
                       unsigned count, int64_t timeout, unsigned flags,
                       uint32_t *first_signaled)
{
   int ret;
   do {
      errno = 0;
      ret = agx_syncobj_wait(screen, handles, count, timeout, flags,
                             first_signaled);
   } while (ret < 0 && agx_drm_error(ret) == EINTR);
   return ret;
}

#ifndef _WIN32
static void
agx_fence_mark_context_fault(struct agx_context *ctx)
{
   const bool first_fault = !p_atomic_xchg(&ctx->any_faults, true);
   if (first_fault && ctx->reset.reset)
      ctx->reset.reset(ctx->reset.data, PIPE_GUILTY_CONTEXT_RESET);
}
#endif

int
agx_acquire_submit_syncobj(struct agx_screen *screen, uint32_t *handle)
{
   if (!screen || !handle)
      return -EINVAL;

   const unsigned capacity = ARRAY_SIZE(screen->submit_syncobjs.handles);
   uint32_t *handles = screen->submit_syncobjs.handles;

   simple_mtx_lock(&screen->submit_syncobjs.lock);
   if (screen->submit_syncobjs.returned == capacity) {
      /* An empty output distinguishes failure before publication from a
       * newly published fence. Reset all returned handles before reuse.
       */
      if (agx_syncobj_reset(screen, handles, capacity) == 0) {
         screen->submit_syncobjs.ready = capacity;
      } else {
         for (unsigned i = 0; i < capacity; ++i)
            agx_syncobj_destroy(screen, handles[i]);
      }
      screen->submit_syncobjs.returned = 0;
   }

   if (screen->submit_syncobjs.ready) {
      *handle = handles[--screen->submit_syncobjs.ready];
      simple_mtx_unlock(&screen->submit_syncobjs.lock);
      return 0;
   }
   simple_mtx_unlock(&screen->submit_syncobjs.lock);
   return agx_syncobj_create(screen, 0, handle);
}

void
agx_recycle_submit_syncobj(struct agx_screen *screen, uint32_t handle)
{
   if (!screen || !handle)
      return;

   const unsigned capacity = ARRAY_SIZE(screen->submit_syncobjs.handles);
   simple_mtx_lock(&screen->submit_syncobjs.lock);
   if (screen->submit_syncobjs.ready + screen->submit_syncobjs.returned < capacity) {
      unsigned index = capacity - ++screen->submit_syncobjs.returned;
      screen->submit_syncobjs.handles[index] = handle;
      simple_mtx_unlock(&screen->submit_syncobjs.lock);
      return;
   }
   simple_mtx_unlock(&screen->submit_syncobjs.lock);
   agx_syncobj_destroy(screen, handle);
}

void
agx_fence_reference(struct pipe_screen *pscreen, struct pipe_fence_handle **ptr,
                    struct pipe_fence_handle *fence)
{
   if (!ptr || !pscreen)
      return;

   struct pipe_fence_handle *old = *ptr;
   struct agx_screen *screen = agx_screen(pscreen);

   if (pipe_reference(old ? &old->reference : NULL,
                      fence ? &fence->reference : NULL)) {
      tc_unflushed_batch_token_reference(&old->tc_token, NULL);
      util_queue_fence_destroy(&old->ready);
#ifdef _WIN32
      if (!old->is_timeline)
#endif
      {
         if (old->owns_private_handle && old->syncobj)
            agx_recycle_submit_syncobj(screen, old->syncobj);
         else if (old->syncobj)
            agx_syncobj_destroy(screen, old->syncobj);
      }
      free(old);
   }

   *ptr = fence;
}

static bool
agx_fence_wait_ready(struct pipe_context *ctx, struct pipe_fence_handle *fence,
                     uint64_t timeout, int64_t abs_timeout)
{
   if (util_queue_fence_is_signalled(&fence->ready))
      return true;

   if (fence->tc_token && ctx)
      threaded_context_flush(ctx, fence->tc_token, timeout == 0);

   if (!timeout)
      return util_queue_fence_is_signalled(&fence->ready);

   if (timeout == OS_TIMEOUT_INFINITE) {
      util_queue_fence_wait(&fence->ready);
      return true;
   }

   return util_queue_fence_wait_timeout(&fence->ready, abs_timeout);
}

bool
agx_fence_finish(struct pipe_screen *pscreen, struct pipe_context *ctx,
                 struct pipe_fence_handle *fence, uint64_t timeout)
{
   if (!pscreen || !fence)
      return false;

   struct agx_screen *screen = agx_screen(pscreen);
   int ret;

   int64_t abs_timeout = os_time_get_absolute_timeout(timeout);
   if (!agx_fence_wait_ready(ctx, fence, timeout, abs_timeout))
      return false;

   /* Preserve pre-TC NULL fence semantics for faulted fences so glClientWaitSync
    * completes instead of timing out forever; the reset is reported on the
    * faulting context itself.
    */
   if (fence->faulted)
      return true;

#ifdef _WIN32
   if (!fence->is_timeline && !fence->syncobj)
      return true;
#else
   if (!fence->syncobj)
      return true;
#endif

   if (p_atomic_read(&fence->signaled))
      return true;

   /* When about to block in the kernel waiting for an older fence while the
    * threaded_context driver thread is idle with buffered draws, kick that
    * batch asynchronously before sleeping so the driver thread can encode
    * and submit the next frame's work in parallel with the wait instead of
    * leaving the GPU idle after the waited fence completes. */
   if (timeout != 0 && threaded_context_has_idle_pending_batch(ctx)) {
#ifdef _WIN32
      if (fence->is_timeline) {
         uint32_t handle = screen->flush_syncobj;
         uint64_t point = fence->timeline_value;
         ret = agx_syncobj_timeline_wait(screen, &handle, &point, 1, 0,
                                         DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL, NULL);
      } else {
         ret = agx_syncobj_wait_eintr(screen, &fence->syncobj, 1, 0,
                                      DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL, NULL);
      }
#else
      ret = agx_syncobj_wait_eintr(screen, &fence->syncobj, 1, 0,
                                   DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL, NULL);
#endif
      if (ret == 0) {
         p_atomic_set(&fence->signaled, true);
         return true;
      }

      const int err = agx_drm_error(ret);
      if (err != ETIME) {
         agx_msg("fence wait failed: %s\n", strerror(err));
         return false;
      }

      threaded_context_flush_if_idle(ctx);
   }

#ifdef _WIN32
   int64_t drm_timeout = agx_win_abs_timeout(timeout);
   if (fence->is_timeline) {
      uint32_t handle = screen->flush_syncobj;
      uint64_t point = fence->timeline_value;
      ret = agx_syncobj_timeline_wait(screen, &handle, &point, 1, drm_timeout,
                                      DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL, NULL);
   } else {
      ret = agx_syncobj_wait_eintr(screen, &fence->syncobj, 1, drm_timeout,
                                   DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL, NULL);
   }
#else
   uint64_t drm_timeout =
      (uint64_t)abs_timeout == OS_TIMEOUT_INFINITE ? INT64_MAX : abs_timeout;

   ret = agx_syncobj_wait_eintr(screen, &fence->syncobj, 1, drm_timeout,
                                DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL, NULL);
#endif

   if (ret < 0) {
      const int err = agx_drm_error(ret);
      if (err != ETIME)
         agx_msg("fence wait failed: %s\n", strerror(err));
      return false;
   }

   p_atomic_set(&fence->signaled, true);
   return true;
}

int
agx_fence_get_fd(struct pipe_screen *pscreen, struct pipe_fence_handle *f)
{
#ifdef _WIN32
   (void)pscreen;
   (void)f;
   return -1;
#else
   if (!pscreen || !f)
      return -1;

   struct agx_screen *screen = agx_screen(pscreen);
   int fd = -1;

   if (!util_queue_fence_is_signalled(&f->ready))
      util_queue_fence_wait(&f->ready);

   if (f->faulted || !f->syncobj)
      return -1;

   int ret = agx_syncobj_export_sync_file(screen, f->syncobj, &fd);
   if (ret || fd < 0) {
      if (fd >= 0)
         close(fd);
      agx_msg("fence export failed\n");
      return -1;
   }

   return fd;
#endif
}

struct pipe_fence_handle *
agx_fence_from_fd(struct agx_context *ctx, int fd, enum pipe_fd_type type)
{
#ifdef _WIN32
   (void)ctx;
   (void)fd;
   (void)type;
   return NULL;
#else
   if (!ctx || !ctx->base.screen || fd < 0)
      return NULL;

   if (type != PIPE_FD_TYPE_NATIVE_SYNC && type != PIPE_FD_TYPE_SYNCOBJ) {
      agx_msg("unsupported fence fd type %d\n", type);
      return NULL;
   }

   struct agx_screen *screen = agx_screen(ctx->base.screen);
   int ret;

   struct pipe_fence_handle *f = calloc(1, sizeof(*f));
   if (!f)
      return NULL;

   if (type == PIPE_FD_TYPE_NATIVE_SYNC) {
      ret = agx_acquire_submit_syncobj(screen, &f->syncobj);
      if (ret) {
         agx_msg("create syncobj failed\n");
         goto err_free_fence;
      }

      ret = agx_syncobj_import_sync_file(screen, f->syncobj, fd);
      if (ret) {
         agx_msg("import syncfile failed\n");
         goto err_recycle_syncobj;
      }
      f->owns_private_handle = true;
   } else {
      ret = agx_syncobj_fd_to_handle(screen, fd, &f->syncobj);
      if (ret) {
         agx_msg("import syncobj FD failed\n");
         goto err_free_fence;
      }
   }

   pipe_reference_init(&f->reference, 1);
   util_queue_fence_init(&f->ready);

   return f;

err_recycle_syncobj:
   agx_recycle_submit_syncobj(screen, f->syncobj);
err_free_fence:
   free(f);
   return NULL;
#endif
}

static bool
agx_fence_snapshot_syncobj(struct agx_context *ctx, struct pipe_fence_handle *f)
{
   if (!ctx || !ctx->base.screen || !f)
      return false;

   /* A failed submission must not export an earlier rendering success. */
   if (p_atomic_read(&ctx->any_faults))
      return false;

   /* Ensure ctx->syncobj / ctx->flush_last_seqid reflects any queued work
    * before snapshotting it. */
   agx_submit_pending(ctx);
   if (ctx->async_submit) {
      while (agx_cleanup_batches(ctx) >= 0)
         ;
   }
   if (p_atomic_read(&ctx->any_faults))
      return false;

#ifdef _WIN32
   /* Snapshot the screen's monotonic timeline point for this context's last
    * submission. Avoids sync-file export/import and extra kernel syncobjs:
    * waiting checks the monitored fence's CPU VA directly. */
   f->is_timeline = true;
   f->timeline_value = ctx->flush_last_seqid;
   p_atomic_set(&f->signaled, ctx->flush_last_seqid == 0);
   return true;
#else
   struct agx_screen *screen = agx_screen(ctx->base.screen);
   int fd = -1, ret;

   /* Common path with no deferred server-wait fence: snapshot ctx->syncobj
    * without allocating a sync_file. */
   if (ctx->in_sync_fd < 0) {
      /* The private submit output already contains an immutable snapshot.
       * Further fences on the same batch can snapshot its reusable syncobj. */
      if (ctx->last_submit_fence) {
         f->syncobj = ctx->last_submit_fence;
         /* Both outputs were attached to the same successful submit.
          * Only its private snapshot may share this batch's completion.
          */
         if (ctx->last_submit_batch) {
            agx_fence_reference(ctx->base.screen,
                                &ctx->last_submit_batch->exported_fence, f);
         } else if (ctx->last_submit_complete) {
            p_atomic_set(&f->signaled, true);
         }
         ctx->last_submit_batch = NULL;
         ctx->last_submit_fence = 0;
         return true;
      }

      uint32_t syncobj = 0;

      ret = agx_acquire_submit_syncobj(screen, &syncobj);
      if (ret) {
         agx_msg("create syncobj failed\n");
         return false;
      }

      ret = agx_syncobj_transfer(screen, syncobj, 0, ctx->syncobj, 0, 0);
      if (!ret) {
         f->syncobj = syncobj;
         return true;
      }

      int err = ret == -1 ? errno : -ret;
      agx_recycle_submit_syncobj(screen, syncobj);

      if (err != EOPNOTSUPP && err != ENOSYS) {
         agx_msg("syncobj transfer failed: %s\n", strerror(err));
         return false;
      }
   }

   int import_fd = -1;
   bool close_import_fd = false;

   /* A fence-only flush can have a server wait that has yet to reach a GPU
    * submission. The newly exported fence must still follow that wait. In
    * particular, Wayland explicit-sync clients use exactly this sequence when
    * forwarding an acquire fence to a release fence without drawing.
    *
    * Poll the last rendering fence before exporting it: when it has already
    * signaled, import ctx->in_sync_fd directly without exporting ctx->syncobj,
    * duping, or merging sync_files. Leave ctx->in_sync_fd intact: a later real
    * submission must wait on it too.
    */
   if (ctx->in_sync_fd >= 0) {
      ret = agx_syncobj_wait_eintr(screen, &ctx->syncobj, 1, 0,
                                   DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL, NULL);

      if (ret == 0) {
         import_fd = ctx->in_sync_fd;
      } else if (agx_drm_error(ret) == ETIME) {
         ret = agx_syncobj_export_sync_file(screen, ctx->syncobj, &fd);
         if (ret || fd < 0) {
            if (fd >= 0)
               close(fd);
            agx_msg("export failed\n");
            return false;
         }

         int merged = sync_merge("aurora-fence", fd, ctx->in_sync_fd);
         if (merged >= 0) {
            close(fd);
            import_fd = merged;
            close_import_fd = true;
         } else if (agx_fallback_wait(fd, "fence merge failed") ||
                    agx_fallback_wait(ctx->in_sync_fd, "fence merge failed")) {
            close(fd);
            agx_msg("failed to snapshot pending server wait\n");
            return false;
         } else {
            import_fd = fd;
            close_import_fd = true;
         }
      } else {
         agx_msg("failed to snapshot pending server wait\n");
         return false;
      }
   } else {
      /* Fallback path when drmSyncobjTransfer is unsupported. */
      ret = agx_syncobj_export_sync_file(screen, ctx->syncobj, &fd);
      if (ret || fd < 0) {
         if (fd >= 0)
            close(fd);
         agx_msg("export failed\n");
         return false;
      }
      import_fd = fd;
      close_import_fd = true;
   }

   uint32_t syncobj = 0;
   ret = agx_acquire_submit_syncobj(screen, &syncobj);
   if (ret) {
      agx_msg("create syncobj failed\n");
      if (close_import_fd)
         close(import_fd);
      return false;
   }

   ret = agx_syncobj_import_sync_file(screen, syncobj, import_fd);
   if (close_import_fd)
      close(import_fd);
   if (ret) {
      agx_msg("import syncfile failed\n");
      agx_recycle_submit_syncobj(screen, syncobj);
      return false;
   }

   f->syncobj = syncobj;
   return true;
#endif
}

struct pipe_fence_handle *
agx_fence_create(struct agx_context *ctx)
{
   if (!ctx || !ctx->base.screen)
      return NULL;

   struct pipe_fence_handle *f = calloc(1, sizeof(*f));
   if (!f)
      return NULL;

   pipe_reference_init(&f->reference, 1);
   util_queue_fence_init(&f->ready);
   if (!agx_fence_snapshot_syncobj(ctx, f)) {
      util_queue_fence_destroy(&f->ready);
      free(f);
      return NULL;
   }

#ifdef _WIN32
   f->owns_private_handle = !f->is_timeline;
#else
   f->owns_private_handle = true;
#endif
   return f;
}

struct pipe_fence_handle *
agx_fence_create_unflushed(struct pipe_context *pctx,
                           struct tc_unflushed_batch_token *token)
{
   struct pipe_fence_handle *f = calloc(1, sizeof(*f));
   if (!f)
      return NULL;

   pipe_reference_init(&f->reference, 1);
   util_queue_fence_init(&f->ready);
   util_queue_fence_reset(&f->ready);
   tc_unflushed_batch_token_reference(&f->tc_token, token);
   return f;
}

void
agx_fence_populate(struct agx_context *ctx, struct pipe_fence_handle *f)
{
   if (!f)
      return;

   if (ctx && agx_fence_snapshot_syncobj(ctx, f)) {
#ifdef _WIN32
      f->owns_private_handle = !f->is_timeline;
#else
      f->owns_private_handle = true;
#endif
   } else {
      f->faulted = true;
   }

   util_queue_fence_signal(&f->ready);
}

void
agx_create_fence_fd(struct pipe_context *pctx,
                    struct pipe_fence_handle **pfence, int fd,
                    enum pipe_fd_type type)
{
   if (!pfence)
      return;

   if (!pctx) {
      *pfence = NULL;
      return;
   }

   *pfence = agx_fence_from_fd(agx_context(pctx), fd, type);
}

void
agx_fence_server_sync(struct pipe_context *pctx, struct pipe_fence_handle *f,
                      uint64_t value)
{
#ifdef _WIN32
   (void)pctx;
   (void)f;
   (void)value;
#else
   if (!pctx || !pctx->screen || !f)
      return;

   struct agx_screen *screen = agx_screen(pctx->screen);
   struct agx_context *ctx = agx_context(pctx);
   int fd = -1, ret;

   agx_finish_late_resolve(ctx);

   if (value) {
      agx_msg("unsupported non-zero server-wait fence value %" PRIu64 "\n",
              value);
      agx_fence_mark_context_fault(ctx);
      return;
   }

   if (!util_queue_fence_is_signalled(&f->ready))
      util_queue_fence_wait(&f->ready);

   /* Preserve pre-TC NULL fence semantics: server-waiting on a faulted fence
    * is a no-op and must not mark an innocent waiting context as faulted.
    */
   if (f->faulted || !f->syncobj)
      return;

   /* Batches queued before this server wait must not depend on the incoming
    * acquire fence (which may even depend on those earlier batches). */
   agx_submit_pending(ctx);

   ret = agx_syncobj_export_sync_file(screen, f->syncobj, &fd);
   if (ret || fd < 0) {
      if (fd >= 0)
         close(fd);
      agx_msg("server-wait fence export failed\n");
      agx_fence_mark_context_fault(ctx);
      return;
   }

   ret = sync_accumulate("aurora", &ctx->in_sync_fd, fd);
   if (ret || ctx->in_sync_fd < 0) {
      /* Keep the previous accumulated fence and consume this dependency on
       * the CPU if the kernel cannot allocate a merged sync file. Dropping it
       * would let the next GPU submission run before the acquire fence. */
      if (agx_fallback_wait(fd, "fence accumulation failed")) {
         agx_msg("server-wait fence accumulation and fallback wait failed\n");
         agx_fence_mark_context_fault(ctx);
      }
   }
   close(fd);
#endif
}
