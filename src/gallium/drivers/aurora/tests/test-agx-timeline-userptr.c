/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* Unit tests for Gallium Aurora timeline semaphores (GL_NV_timeline_semaphore)
 * and host user-memory caps (GL_AMD_pinned_memory).
 */

#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <xf86drm.h>

#include "pipe/p_context.h"
#include "pipe/p_screen.h"
#include "util/driconf.h"
#include "util/u_threaded_context.h"
#include "util/xmlconfig.h"
#include "agx_fence.h"
#include "agx_public.h"
#include "agx_state.h"

#define CHECK(expr)                                                            \
   do {                                                                        \
      if (!(expr)) {                                                           \
         fprintf(stderr, "%s:%d: FAIL: %s\n", __FILE__, __LINE__, #expr);      \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

static struct {
   uint32_t next_handle;
   unsigned transfer_calls;
   uint32_t last_dst_handle;
   uint64_t last_dst_point;
   uint32_t last_src_handle;
   uint64_t last_src_point;
   bool fail_first_transfer_einval;
   unsigned timeline_wait_calls;
   uint64_t last_wait_point;
   unsigned last_wait_flags;
   unsigned reset_calls;
   uint32_t last_reset_handle;
} sync_mock = {
   .next_handle = 0x1000,
};

int
drmSyncobjFDToHandle(int fd, int obj_fd, uint32_t *handle)
{
   (void)fd;
   if (obj_fd < 0 || !handle)
      return -EINVAL;
   *handle = ++sync_mock.next_handle;
   return 0;
}

int
drmSyncobjTransfer(int fd, uint32_t dst_handle, uint64_t dst_point,
                   uint32_t src_handle, uint64_t src_point, uint32_t flags)
{
   (void)fd;
   (void)flags;
   sync_mock.transfer_calls++;
   sync_mock.last_dst_handle = dst_handle;
   sync_mock.last_dst_point = dst_point;
   sync_mock.last_src_handle = src_handle;
   sync_mock.last_src_point = src_point;

   if (sync_mock.fail_first_transfer_einval) {
      sync_mock.fail_first_transfer_einval = false;
      errno = EINVAL;
      return -EINVAL;
   }
   return 0;
}

int
drmSyncobjTimelineWait(int fd, uint32_t *handles, uint64_t *points,
                       unsigned num_handles, int64_t timeout_nsec,
                       unsigned flags, uint32_t *first_signaled)
{
   (void)fd;
   (void)handles;
   (void)timeout_nsec;
   (void)first_signaled;
   sync_mock.timeline_wait_calls++;
   sync_mock.last_wait_point = (points && num_handles) ? points[0] : 0;
   sync_mock.last_wait_flags = flags;
   return 0;
}

int
drmSyncobjExportSyncFile(int fd, uint32_t handle, int *sync_file_fd)
{
   (void)fd;
   if (!handle || !sync_file_fd)
      return -EINVAL;
   *sync_file_fd = open("/dev/null", O_RDONLY | O_CLOEXEC);
   CHECK(*sync_file_fd >= 0);
   return 0;
}

int
drmSyncobjReset(int fd, const uint32_t *handles, uint32_t handle_count)
{
   (void)fd;
   sync_mock.reset_calls++;
   if (handles && handle_count)
      sync_mock.last_reset_handle = handles[0];
   return 0;
}

static void
test_timeline_semaphore(struct pipe_screen *screen, struct pipe_context *pctx)
{
   int dummy_fd = open("/dev/null", O_RDONLY | O_CLOEXEC);
   CHECK(dummy_fd >= 0);

   struct pipe_fence_handle *tsem = NULL;
   pctx->create_fence_fd(pctx, &tsem, dummy_fd,
                         PIPE_FD_TYPE_TIMELINE_SEMAPHORE_VK);
   CHECK(tsem);
   CHECK(tsem->is_semaphore);
   CHECK(tsem->is_timeline);

   /* Waiting on or signaling point 0 is a no-op and must not reset/transfer. */
   unsigned prev_transfers = sync_mock.transfer_calls;
   unsigned prev_resets = sync_mock.reset_calls;
   pctx->fence_server_sync(pctx, tsem, 0);
   pctx->fence_server_signal(pctx, tsem, 0);
   CHECK(sync_mock.transfer_calls == prev_transfers);
   CHECK(sync_mock.reset_calls == prev_resets);

   /* Signaling point 7 transfers ctx->syncobj to (tsem->syncobj, 7). */
   pctx->fence_server_signal(pctx, tsem, 7);
   CHECK(sync_mock.transfer_calls == prev_transfers + 1);
   CHECK(sync_mock.last_dst_handle == tsem->syncobj);
   CHECK(sync_mock.last_dst_point == 7);

   /* Waiting on point 9 when not yet materialized retries with WAIT_AVAILABLE
    * and never resets the timeline syncobj. */
   sync_mock.fail_first_transfer_einval = true;
   prev_resets = sync_mock.reset_calls;
   unsigned prev_waits = sync_mock.timeline_wait_calls;
   pctx->fence_server_sync(pctx, tsem, 9);
   struct agx_context *ctx = agx_context(threaded_context_unwrap_sync(pctx));
   CHECK(!p_atomic_read(&ctx->any_faults));
   CHECK(sync_mock.timeline_wait_calls == prev_waits + 1);
   CHECK(sync_mock.last_wait_point == 9);
   CHECK((sync_mock.last_wait_flags & DRM_SYNCOBJ_WAIT_FLAGS_WAIT_AVAILABLE) != 0);
   CHECK(sync_mock.last_src_handle == tsem->syncobj);
   CHECK(sync_mock.last_src_point == 9);
   CHECK(sync_mock.reset_calls == prev_resets);

   /* Signaling point 11 while ctx->in_sync_fd is pending merges through a
    * temporary syncobj and still transfers onto (tsem->syncobj, 11). */
   pctx->fence_server_signal(pctx, tsem, 11);
   CHECK(!p_atomic_read(&ctx->any_faults));
   CHECK(sync_mock.last_dst_handle == tsem->syncobj);
   CHECK(sync_mock.last_dst_point == 11);

   /* Binary semaphore still resets on wait. */
   struct pipe_fence_handle *bsem = NULL;
   pctx->create_fence_fd(pctx, &bsem, dummy_fd, PIPE_FD_TYPE_SYNCOBJ);
   CHECK(bsem);
   CHECK(bsem->is_semaphore && !bsem->is_timeline);
   pctx->fence_server_sync(pctx, bsem, 0);
   threaded_context_unwrap_sync(pctx);
   CHECK(sync_mock.reset_calls == prev_resets + 1);
   CHECK(sync_mock.last_reset_handle == bsem->syncobj);

   /* Non-zero value on a binary semaphore still marks the context faulted. */
   struct pipe_context *err_ctx = screen->context_create(screen, NULL, 0);
   CHECK(err_ctx);
   err_ctx->fence_server_sync(err_ctx, bsem, 1);
   CHECK(p_atomic_read(&agx_context(threaded_context_unwrap_sync(err_ctx))
                           ->any_faults));
   err_ctx->destroy(err_ctx);

   screen->fence_reference(screen, &bsem, NULL);
   screen->fence_reference(screen, &tsem, NULL);
   close(dummy_fd);
}

static void
test_userptr_caps(struct pipe_screen *screen)
{
   struct agx_device *dev = agx_device(screen);

   CHECK(screen->resource_from_user_memory != NULL);
   CHECK(screen->caps.resource_from_user_memory == agx_has_host_import(dev));
   CHECK(screen->caps.resource_from_user_memory_compute_only ==
         agx_has_userptr(dev));

   /* Unaligned host pointers and sizes must fail cleanly. */
   uint8_t stack_buf[64] = {0};
   struct pipe_resource templ = {
      .target = PIPE_BUFFER,
      .format = PIPE_FORMAT_R8_UNORM,
      .width0 = sizeof(stack_buf),
      .height0 = 1,
      .depth0 = 1,
      .array_size = 1,
      .bind = PIPE_BIND_VERTEX_BUFFER,
   };
   CHECK(screen->resource_from_user_memory(screen, &templ, stack_buf) == NULL);
}

int
main(void)
{
   int fd = open("/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
   CHECK(fd >= 0);

   static const driOptionDescription options[] = {
#include "driinfo_asahi.h"
   };
   driOptionCache info, cache;
   driParseOptionInfo(&info, options, ARRAY_SIZE(options));
   struct pipe_screen_config config = {.options = &cache, .options_info = &info};
   struct pipe_screen *screen = agx_screen_create(fd, NULL, &config);
   CHECK(screen);

   CHECK(screen->caps.max_timeline_semaphore_difference == UINT64_MAX);
   test_userptr_caps(screen);

   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);

   test_timeline_semaphore(screen, pctx);

   pctx->destroy(pctx);
   screen->destroy(screen);
   driDestroyOptionCache(&cache);
   driDestroyOptionInfo(&info);
   close(fd);
   return 0;
}
