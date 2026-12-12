/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include "hk_device.h"
#include "hk_instance.h"
#include "hk_physical_device.h"
#include "hk_queue.h"
#include "util/libsync.h"
#include "util/u_atomic.h"
#include <assert.h>
#include <errno.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>
#include <sys/ioctl.h>
#include <unistd.h>
#include <xf86drm.h>

#define CHECK(x) do { if (!(x)) { \
   fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); abort(); \
} } while (0)

struct mock_syncobj {
   uint32_t handle;
   int export_errno;
   int fence_status;
};

static struct mock_syncobj mock_slots[16];
static unsigned mock_count;
static unsigned mock_export_calls;
static int mock_fd_status[1024];

int __wrap_drmSyncobjExportSyncFile(int fd, uint32_t handle, int *sync_file_fd);
int __wrap_ioctl(int fd, unsigned long request, ...);
int __real_ioctl(int fd, unsigned long request, ...);

int
__wrap_drmSyncobjExportSyncFile(int fd, uint32_t handle, int *sync_file_fd)
{
   (void)fd;
   mock_export_calls++;
   for (unsigned i = 0; i < mock_count; ++i) {
      if (mock_slots[i].handle != handle)
         continue;
      if (mock_slots[i].export_errno) {
         errno = mock_slots[i].export_errno;
         return -1;
      }
      int pfd[2];
      CHECK(pipe(pfd) == 0);
      close(pfd[1]);
      CHECK(pfd[0] >= 0 && pfd[0] < (int)ARRAY_SIZE(mock_fd_status));
      mock_fd_status[pfd[0]] = mock_slots[i].fence_status;
      *sync_file_fd = pfd[0];
      return 0;
   }
   errno = EINVAL;
   return -1;
}

int
__wrap_ioctl(int fd, unsigned long request, ...)
{
   va_list ap;
   va_start(ap, request);
   void *arg = va_arg(ap, void *);
   va_end(ap);

   if (request == SYNC_IOC_FILE_INFO) {
      struct sync_file_info *info = arg;
      CHECK(fd >= 0 && fd < (int)ARRAY_SIZE(mock_fd_status));
      info->status = mock_fd_status[fd];
      return 0;
   }
   return __real_ioctl(fd, request, arg);
}

static struct hk_instance mock_instance;
static struct hk_physical_device mock_pdev;

static void
init_dev_and_queue(struct hk_device *dev, struct hk_queue *q)
{
   memset(&mock_instance, 0, sizeof(mock_instance));
   memset(&mock_pdev, 0, sizeof(mock_pdev));
   memset(dev, 0, sizeof(*dev));
   memset(q, 0, sizeof(*q));
   list_inithead(&mock_instance.vk.debug_utils.callbacks);
   list_inithead(&mock_instance.vk.debug_utils.instance_callbacks);
   mtx_init(&mock_instance.vk.debug_utils.callbacks_mutex, mtx_plain);
   list_inithead(&mock_instance.vk.debug_report.callbacks);
   mtx_init(&mock_instance.vk.debug_report.callbacks_mutex, mtx_plain);
   mock_instance.vk.base.type = VK_OBJECT_TYPE_INSTANCE;
   mock_instance.vk.base.client_visible = true;
   mock_pdev.vk.instance = &mock_instance.vk;
   dev->vk.base.type = VK_OBJECT_TYPE_DEVICE;
   dev->vk.base.client_visible = true;
   dev->vk.base.device = &dev->vk;
   dev->vk.physical = &mock_pdev.vk;
   dev->dev.fd = 42;
   simple_mtx_init(&dev->async_fences.lock, mtx_plain);
   list_inithead(&dev->async_fences.queues);
   list_addtail(&q->async_fences.link, &dev->async_fences.queues);
   q->async_fences.linked = true;
   mock_count = 0;
   mock_export_calls = 0;
}

static void
push_mock_fence(struct hk_device *dev, struct hk_queue *q, uint32_t handle,
                int fence_status, int export_errno)
{
   CHECK(mock_count < ARRAY_SIZE(mock_slots));
   mock_slots[mock_count++] = (struct mock_syncobj){
      .handle = handle,
      .export_errno = export_errno,
      .fence_status = fence_status,
   };
   const uint64_t idx = q->async_fences.tail & (HK_ASYNC_FENCE_RING - 1u);
   q->async_fences.syncobjs[idx] = handle;
   q->async_fences.checked[idx] = false;
   q->async_fences.tail++;
   p_atomic_inc(&dev->async_fences.pending_count);
}

int
main(void)
{
   /* Case 1: final async submission fails post-publication (-EIO) with a clean
    * vm_status_mirror and no later submission -> must report DEVICE_LOST. */
   {
      struct hk_device dev;
      struct hk_queue q;
      init_dev_and_queue(&dev, &q);
      int32_t vm_clean = 0;
      dev.vm_status_mirror.word = &vm_clean;
      push_mock_fence(&dev, &q, 100u, -EIO, 0);

      VkResult res = hk_device_check_async_fences(&dev);
      CHECK(res == VK_ERROR_DEVICE_LOST);
      CHECK(vk_device_is_lost_no_report(&dev.vk));
      simple_mtx_destroy(&dev.async_fences.lock);
   }

   /* Case 2: clean completion advances head and drops pending_count to 0 so
    * repeated status checks perform zero ioctls. */
   {
      struct hk_device dev;
      struct hk_queue q;
      init_dev_and_queue(&dev, &q);
      push_mock_fence(&dev, &q, 101u, 1, 0);

      CHECK(hk_device_check_async_fences(&dev) == VK_SUCCESS);
      CHECK(!vk_device_is_lost_no_report(&dev.vk));
      CHECK(q.async_fences.head == 1 && q.async_fences.tail == 1);
      CHECK(p_atomic_read(&dev.async_fences.pending_count) == 0);
      CHECK(mock_export_calls == 1);

      CHECK(hk_device_check_async_fences(&dev) == VK_SUCCESS);
      CHECK(mock_export_calls == 1);
      simple_mtx_destroy(&dev.async_fences.lock);
   }

   /* Case 3: earlier async submission fails (-EIO) while a later submission on
    * the same queue is still pending (0) -> must immediately report
    * DEVICE_LOST. */
   {
      struct hk_device dev;
      struct hk_queue q;
      init_dev_and_queue(&dev, &q);
      push_mock_fence(&dev, &q, 102u, -EIO, 0);
      push_mock_fence(&dev, &q, 103u, 0, 0);

      CHECK(hk_device_check_async_fences(&dev) == VK_ERROR_DEVICE_LOST);
      CHECK(vk_device_is_lost_no_report(&dev.vk));
      simple_mtx_destroy(&dev.async_fences.lock);
   }

   /* Case 4: pending FIFO head stops without error, then transitions to -EIO
    * once the worker retires it. */
   {
      struct hk_device dev;
      struct hk_queue q;
      init_dev_and_queue(&dev, &q);
      push_mock_fence(&dev, &q, 104u, 0, 0);

      CHECK(hk_device_check_async_fences(&dev) == VK_SUCCESS);
      CHECK(q.async_fences.head == 0);
      CHECK(p_atomic_read(&dev.async_fences.pending_count) == 1);

      mock_slots[0].fence_status = -EIO;
      CHECK(hk_device_check_async_fences(&dev) == VK_ERROR_DEVICE_LOST);
      CHECK(vk_device_is_lost_no_report(&dev.vk));
      simple_mtx_destroy(&dev.async_fences.lock);
   }

   /* Case 5: sibling queues may complete out of order; a failed newer entry
    * behind a still-pending older entry must be detected. */
   {
      struct hk_device dev;
      struct hk_queue q;
      init_dev_and_queue(&dev, &q);
      q.sib.used = true;
      push_mock_fence(&dev, &q, 105u, 0, 0);
      push_mock_fence(&dev, &q, 106u, -EIO, 0);

      CHECK(hk_device_check_async_fences(&dev) == VK_ERROR_DEVICE_LOST);
      CHECK(vk_device_is_lost_no_report(&dev.vk));
      simple_mtx_destroy(&dev.async_fences.lock);
   }

   /* Case 6: ExportSyncFile failure fails closed with DEVICE_LOST. */
   {
      struct hk_device dev;
      struct hk_queue q;
      init_dev_and_queue(&dev, &q);
      push_mock_fence(&dev, &q, 107u, 1, EINVAL);

      CHECK(hk_device_check_async_fences(&dev) == VK_ERROR_DEVICE_LOST);
      CHECK(vk_device_is_lost_no_report(&dev.vk));
      simple_mtx_destroy(&dev.async_fences.lock);
   }

   printf("hk_async_submit_error: OK\n");
   return 0;
}
