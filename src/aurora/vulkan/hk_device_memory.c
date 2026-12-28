/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */
#include "hk_device_memory.h"

#include "hk_buffer.h"
#include "hk_device.h"
#include "hk_descriptor_set.h"
#include "hk_agx3b_storage_decomp.h"
#include "hk_buffer.h"
#include "hk_queue.h"
#include "hk_entrypoints.h"
#include "hk_image.h"
#include "hk_instance.h"
#include "hk_memory_budget.h"
#include "hk_physical_device.h"
#include "hk_sync.h"

#include "aurora/lib/agx_bo.h"
#include "util/simple_mtx.h"
#include "util/u_atomic.h"
#include "vk_common_entrypoints.h"

#include "aurora/lib/agx_device.h"
#include "util/cache_ops.h"
#include "util/log.h"
#include "util/os_misc.h"
#include "util/os_time.h"

#ifdef _WIN32
#include <stdlib.h>
#include <windows.h>
#include "aurora/lib/agx_device_d3dkmt.h"
#include "aurora/lib/agx_bridge_vma.h"
#endif

#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdio.h>
#include <string.h>
#ifndef _WIN32
#include <sys/mman.h>
#include <unistd.h>
#endif

#ifdef _WIN32
/* Positive allowlist of purely GPU-read-only VkBuffer usage bits. Only
 * dedicated allocations bound exclusively to a buffer whose usage is a
 * non-empty subset of these bits may use a MEM_WRITE_WATCH shadow mapping,
 * guaranteeing the GPU can never write the backing BO (including via
 * TRANSFER_DST, STORAGE_BUFFER, or SHADER_DEVICE_ADDRESS). */
#define HK_WW_READONLY_BUFFER_USAGE                                            \
   (VK_BUFFER_USAGE_2_TRANSFER_SRC_BIT |                                       \
    VK_BUFFER_USAGE_2_UNIFORM_TEXEL_BUFFER_BIT |                               \
    VK_BUFFER_USAGE_2_UNIFORM_BUFFER_BIT |                                     \
    VK_BUFFER_USAGE_2_INDEX_BUFFER_BIT |                                       \
    VK_BUFFER_USAGE_2_VERTEX_BUFFER_BIT |                                      \
    VK_BUFFER_USAGE_2_INDIRECT_BUFFER_BIT)

static void
hk_bo_mark_dirty_chunked(struct agx_bo *bo, uint64_t off, uint64_t size)
{
   if (!bo || size == 0)
      return;
   const uint64_t max_chunk = UINT64_C(64) * 1024u * 1024u;
   while (size > 0) {
      uint64_t chunk = size > max_chunk ? max_chunk : size;
      agx_bo_mark_cpu_written(bo, off, chunk);
      off += chunk;
      size -= chunk;
   }
}

static void *
hk_win32_ww_alloc_shadow(void *ctx, size_t size)
{
   (void)ctx;
   return VirtualAlloc(NULL, (SIZE_T)size,
                       MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                       PAGE_READWRITE);
}

static void
hk_win32_ww_free_shadow(void *ctx, void *ptr, size_t size)
{
   (void)ctx;
   (void)size;
   VirtualFree(ptr, 0, MEM_RELEASE);
}

static int
hk_win32_ww_get_dirty_pages(void *ctx, void *ptr, size_t size, void **addrs,
                            size_t *count, uint32_t *gran)
{
   (void)ctx;
   ULONG_PTR win_count = (ULONG_PTR)*count;
   DWORD win_gran = 0;
   UINT rc = GetWriteWatch(WRITE_WATCH_FLAG_RESET, ptr, (SIZE_T)size, addrs,
                           &win_count, &win_gran);
   *count = (size_t)win_count;
   *gran = (uint32_t)win_gran;
   return rc == 0 ? 0 : -1;
}

static void
hk_win32_ww_reset_dirty_pages(void *ctx, void *ptr, size_t size)
{
   (void)ctx;
   ResetWriteWatch(ptr, (SIZE_T)size);
}

static void
hk_win32_ww_post_copy_fence(void *ctx)
{
   (void)ctx;
   util_post_flush_fence();
}

static void
hk_win32_ww_mark_dirty(void *ctx, uint64_t off, uint64_t size)
{
   struct agx_bo *bo = (struct agx_bo *)ctx;
   hk_bo_mark_dirty_chunked(bo, off, size);
}

static const struct hk_ww_ops hk_win32_ww_ops = {
   .alloc_shadow = hk_win32_ww_alloc_shadow,
   .free_shadow = hk_win32_ww_free_shadow,
   .get_dirty_pages = hk_win32_ww_get_dirty_pages,
   .reset_dirty_pages = hk_win32_ww_reset_dirty_pages,
   .post_copy_fence = hk_win32_ww_post_copy_fence,
   .mark_dirty = hk_win32_ww_mark_dirty,
};

static void
hk_bo_update_ww_flags(struct hk_device *dev, struct hk_device_memory *mem,
                      bool no_ambient, bool no_cons_write)
{
   struct agx_bo *bo = mem->bo;
   if (!bo)
      return;
   bool changed = false;
   simple_mtx_lock(&dev->dev.bo_map_lock);
   if (no_ambient && !mem->ww_no_ambient_set) {
      if (!(bo->flags & AGX_BO_NO_AMBIENT_CPU_READ)) {
         bo->flags |= AGX_BO_NO_AMBIENT_CPU_READ;
         mem->ww_no_ambient_set = true;
         changed = true;
      }
   } else if (!no_ambient && mem->ww_no_ambient_set) {
      bo->flags &= ~AGX_BO_NO_AMBIENT_CPU_READ;
      mem->ww_no_ambient_set = false;
      changed = true;
   }
   if (no_cons_write && !mem->ww_no_cons_write_set) {
      if (!(bo->flags & AGX_BO_NO_CONSERVATIVE_WRITE)) {
         bo->flags |= AGX_BO_NO_CONSERVATIVE_WRITE;
         mem->ww_no_cons_write_set = true;
         changed = true;
      }
   } else if (!no_cons_write && mem->ww_no_cons_write_set) {
      bo->flags &= ~AGX_BO_NO_CONSERVATIVE_WRITE;
      mem->ww_no_cons_write_set = false;
      changed = true;
   }
   if (changed)
      __atomic_add_fetch(&dev->dev.bo_table_gen, 1u, __ATOMIC_RELEASE);
   simple_mtx_unlock(&dev->dev.bo_map_lock);
}

/* Caller holds dev->ww_memories.lock. Returns true if any bytes were copied
 * into mem->ww.wc_ptr. */
static bool
hk_flush_ww_memory_locked(struct hk_device *dev, struct hk_device_memory *mem)
{
   return hk_ww_flush(&mem->ww, &hk_win32_ww_ops, mem->bo,
                      dev->ww_memories.addrs,
                      dev->ww_memories.addrs ? 16384u : 0u,
                      mem->bo ? mem->bo->size : 0);
}

void
hk_device_flush_ww_memories(struct hk_device *dev)
{
   if (!dev || p_atomic_read(&dev->ww_memories.active_count) == 0)
      return;

   simple_mtx_lock(&dev->ww_memories.lock);
   list_for_each_entry(struct hk_device_memory, mem, &dev->ww_memories.list,
                       ww_link) {
      /* hk_ww_flush() emits util_post_flush_fence() via post_copy_fence()
       * strictly after WC memcpy(s) and before mark_dirty(), while still
       * holding dev->ww_memories.lock. */
      (void)hk_flush_ww_memory_locked(dev, mem);
   }
   simple_mtx_unlock(&dev->ww_memories.lock);
}

static void
hk_device_memory_finish_write_watch(struct hk_device *dev,
                                    struct hk_device_memory *mem)
{
   if (!mem->ww.ptr && !mem->ww.active && !mem->ww_in_list &&
       !mem->ww_no_ambient_set && !mem->ww_no_cons_write_set)
      return;

   simple_mtx_lock(&dev->ww_memories.lock);
   if (mem->ww_in_list) {
      list_del(&mem->ww_link);
      mem->ww_in_list = false;
      p_atomic_dec(&dev->ww_memories.active_count);
   }
   if (mem->ww.wc_ptr != NULL && mem->bo != NULL && mem->bo->_map != NULL) {
      dev->dev.ops.bo_munmap(&dev->dev, mem->bo);
      mem->bo->_map = NULL;
      mem->bo->_map_size = 0;
   }
   hk_bo_update_ww_flags(dev, mem, false, false);
   hk_ww_disable(&mem->ww, &hk_win32_ww_ops, NULL);
   simple_mtx_unlock(&dev->ww_memories.lock);
}
#endif

/* GPU memory is system memory that the kernel cannot evict or swap, and
 * heapBudget is only advisory, so the heap limit alone lets a process (or
 * several) take every free page and invoke the OOM killer on the desktop.
 * Refuse an allocation of 1 MiB or more that would leave less than
 * max(1 GiB, 2% of RAM) available. Applications that allocate per tensor
 * (tens of MiB per call) are covered. Smaller allocations always pass:
 * below the reserve every vkAllocateMemory would fail, including ones the
 * compositor needs. heapBudget leaves out the same reserve.
 *
 * When Linux swap or RAM-backed zram is active, MemAvailable excludes cold
 * anonymous pages that kswapd has not yet reclaimed under default
 * vm.watermark_scale_factor. Fall back to hk_system_memory_budget_allows()
 * with conservative SwapFree credit (capped for ~2:1 zram compression and
 * withheld below the reserve / 8 physical RAM floor) so allocations are not
 * rejected prematurely while swap remains unused.
 */
#define HK_MEMINFO_CACHE_TTL_NS (INT64_C(10) * 1000 * 1000)

static simple_mtx_t hk_meminfo_cache_lock = SIMPLE_MTX_INITIALIZER;
static int64_t hk_meminfo_cache_ns;
static uint64_t hk_meminfo_cache_available;
static bool hk_meminfo_cache_valid;

uint64_t
hk_memory_reserve(void)
{
   uint64_t total;
   if (!os_get_total_physical_memory(&total))
      total = 0;

   return hk_memory_reserve_for_total(total);
}

static bool
hk_system_memory_fits(uint64_t size)
{
   uint64_t available;

   if (size < HK_MEMORY_CHECK_MIN)
      return true;

   uint64_t total_ram;
   if (!os_get_total_physical_memory(&total_ram))
      total_ram = 0;

   const uint64_t reserve = hk_memory_reserve_for_total(total_ram);
   const int64_t now = os_time_get_nano();

   simple_mtx_lock(&hk_meminfo_cache_lock);
   if (hk_meminfo_cache_valid && now >= hk_meminfo_cache_ns &&
       now - hk_meminfo_cache_ns < HK_MEMINFO_CACHE_TTL_NS &&
       hk_meminfo_cache_available >= reserve &&
       size <= hk_meminfo_cache_available - reserve &&
       size <= hk_meminfo_cache_available / 2) {
      hk_meminfo_cache_available -= size;
      simple_mtx_unlock(&hk_meminfo_cache_lock);
      return true;
   }
   simple_mtx_unlock(&hk_meminfo_cache_lock);

   /* If the kernel does not tell us, only the heap limit applies. */
   if (!os_get_available_system_memory(&available)) {
      simple_mtx_lock(&hk_meminfo_cache_lock);
      hk_meminfo_cache_valid = false;
      simple_mtx_unlock(&hk_meminfo_cache_lock);
      return true;
   }

   const bool ram_fits =
      hk_system_memory_budget_allows(size, available, 0, total_ram);
   bool fits = ram_fits;
   if (!ram_fits) {
      uint64_t swap_free;
      if (hk_get_free_swap_memory(&swap_free) && swap_free > 0)
         fits = hk_system_memory_budget_allows(size, available, swap_free,
                                               total_ram);
   }

   simple_mtx_lock(&hk_meminfo_cache_lock);
   if (ram_fits) {
      hk_meminfo_cache_available = available - size;
      hk_meminfo_cache_ns = now;
      hk_meminfo_cache_valid = true;
   } else {
      /* Never cache swap-backed or refused admissions: re-check live
       * MemAvailable and SwapFree on the next allocation so drops below the
       * physical RAM floor and BO-cache eviction retries stay accurate. */
      hk_meminfo_cache_valid = false;
   }
   simple_mtx_unlock(&hk_meminfo_cache_lock);
   return fits;
}

static bool
hk_allow_bo_alloc(size_t size, void *data)
{
   bool *mem_rejected = data;

   /* agx_bo_create_checked() asks again after evicting the BO cache, so
    * record only the latest answer. */
   *mem_rejected = !hk_system_memory_fits(size);
   return !*mem_rejected;
}

/* Supports opaque fd only */
const VkExternalMemoryProperties hk_opaque_fd_mem_props = {
   .externalMemoryFeatures = VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT |
                             VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT,
   .exportFromImportedHandleTypes =
      VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
   .compatibleHandleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
};

/* Supports opaque fd and dma_buf. */
const VkExternalMemoryProperties hk_dma_buf_mem_props = {
   .externalMemoryFeatures = VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT |
                             VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT,
   .exportFromImportedHandleTypes =
      VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT |
      VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
   .compatibleHandleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT |
                            VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
};

/* Host allocations can be imported, nothing can be exported from them. */
const VkExternalMemoryProperties hk_host_ptr_mem_props = {
   .externalMemoryFeatures = VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT,
   .exportFromImportedHandleTypes = 0,
   .compatibleHandleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT,
};

#ifdef _WIN32
/* The NT and KMT forms deliberately are not mutually compatible. Creating an
 * NT-security shared resource does not mint hGlobalShare, while the legacy KMT
 * form is non-owning. Advertising them as compatible would allow an export
 * allocation that no D3DKMT_CREATEALLOCATION flag set can satisfy. */
const VkExternalMemoryProperties hk_opaque_win32_mem_props = {
   .externalMemoryFeatures = VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT |
                             VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT,
   .exportFromImportedHandleTypes =
      VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT,
   .compatibleHandleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT,
};

const VkExternalMemoryProperties hk_opaque_win32_kmt_mem_props = {
   .externalMemoryFeatures = VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT |
                             VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT,
   .exportFromImportedHandleTypes =
      VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_KMT_BIT,
   .compatibleHandleTypes =
      VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_KMT_BIT,
};

static enum agx_d3dkmt_external_memory_type
hk_d3dkmt_external_type(VkExternalMemoryHandleTypeFlags handle_types)
{
   switch (handle_types) {
   case VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT:
      return AGX_D3DKMT_EXTERNAL_MEMORY_OPAQUE_WIN32;
   case VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_KMT_BIT:
      return AGX_D3DKMT_EXTERNAL_MEMORY_OPAQUE_WIN32_KMT;
   default:
      return AGX_D3DKMT_EXTERNAL_MEMORY_NONE;
   }
}
#endif

static enum agx_bo_flags
hk_memory_type_flags(const VkMemoryType *type,
                     VkExternalMemoryHandleTypeFlags handle_types)
{
   unsigned flags = 0;

   if (handle_types)
      flags |= AGX_BO_SHARED | AGX_BO_SHAREABLE;

   return flags;
}

#ifdef HAVE_VDRM
static void
hk_add_ext_bo_locked(struct hk_device *dev, struct agx_bo *bo)
{
   uint32_t id = bo->uapi_handle;

   unsigned count = util_dynarray_num_elements(&dev->external_bos.list,
                                               struct asahi_ccmd_submit_res);

   for (unsigned i = 0; i < count; i++) {
      struct asahi_ccmd_submit_res *p = util_dynarray_element(
         &dev->external_bos.list, struct asahi_ccmd_submit_res, i);

      if (p->res_id == id) {
         ++*util_dynarray_element(&dev->external_bos.counts, unsigned, i);
         return;
      }
   }

   struct asahi_ccmd_submit_res res = {
      .res_id = id,
      .flags = ASAHI_EXTRES_READ | ASAHI_EXTRES_WRITE,
   };
   util_dynarray_append(&dev->external_bos.list, res);
   util_dynarray_append_typed(&dev->external_bos.counts, unsigned, 1);
}

static void
hk_add_ext_bo(struct hk_device *dev, struct agx_bo *bo)
{
   if (dev->dev.is_virtio) {
      u_rwlock_wrlock(&dev->external_bos.lock);
      hk_add_ext_bo_locked(dev, bo);
      u_rwlock_wrunlock(&dev->external_bos.lock);
   }
}

static void
hk_remove_ext_bo_locked(struct hk_device *dev, struct agx_bo *bo)
{
   uint32_t id = bo->uapi_handle;
   unsigned count = util_dynarray_num_elements(&dev->external_bos.list,
                                               struct asahi_ccmd_submit_res);

   for (unsigned i = 0; i < count; i++) {
      struct asahi_ccmd_submit_res *p = util_dynarray_element(
         &dev->external_bos.list, struct asahi_ccmd_submit_res, i);

      if (p->res_id == id) {
         unsigned *ctr =
            util_dynarray_element(&dev->external_bos.counts, unsigned, i);
         if (!--*ctr) {
            *ctr = util_dynarray_pop(&dev->external_bos.counts, unsigned);
            *p = util_dynarray_pop(&dev->external_bos.list,
                                   struct asahi_ccmd_submit_res);
         }
         return;
      }
   }

   UNREACHABLE("BO not found");
}

static void
hk_remove_ext_bo(struct hk_device *dev, struct agx_bo *bo)
{
   if (dev->dev.is_virtio) {
      u_rwlock_wrlock(&dev->external_bos.lock);
      hk_remove_ext_bo_locked(dev, bo);
      u_rwlock_wrunlock(&dev->external_bos.lock);
   }
}
#else
static inline void
hk_add_ext_bo(struct hk_device *dev, struct agx_bo *bo)
{
   /* No virtio on Windows (HAVE_VDRM unset) -- dev->dev.is_virtio is always
    * false, so the Linux body above is always a no-op here too. */
}

static inline void
hk_remove_ext_bo(struct hk_device *dev, struct agx_bo *bo)
{
}
#endif /* HAVE_VDRM */

struct hk_alias_range_key {
   uint64_t start, end;
};

static int
hk_alias_range_compare(const struct rb_node *node, const void *data)
{
   const struct hk_alias_range *range =
      rb_node_data(struct hk_alias_range, node, node);
   const struct hk_alias_range_key *key = data;
   return key->end <= range->start ? -1 : key->start >= range->end;
}

static int
hk_alias_range_order(const struct rb_node *a, const struct rb_node *b)
{
   const struct hk_alias_range *range =
      rb_node_data(struct hk_alias_range, b, node);
   const struct hk_alias_range_key key = {range->start, range->end};
   return hk_alias_range_compare(a, &key);
}

/* Two ranges are disjoint, or equal if two imports gave the same BO. */
void
hk_alias_range_add(struct hk_device *dev, struct hk_alias_range *range,
                   uint64_t start, uint64_t size)
{
   assert(size && !range->end);
   range->start = start;
   range->end = start + size;
   u_rwlock_wrlock(&dev->alias_ranges.lock);
   rb_tree_insert(&dev->alias_ranges.tree, &range->node, hk_alias_range_order);
   p_atomic_inc(&dev->alias_ranges.count);
   u_rwlock_wrunlock(&dev->alias_ranges.lock);
}

void
hk_alias_range_remove(struct hk_device *dev, struct hk_alias_range *range)
{
   if (!range->end)
      return;
   u_rwlock_wrlock(&dev->alias_ranges.lock);
   rb_tree_remove(&dev->alias_ranges.tree, &range->node);
   p_atomic_dec(&dev->alias_ranges.count);
   u_rwlock_wrunlock(&dev->alias_ranges.lock);
   range->end = 0;
}

bool
hk_alias_ranges_overlap_locked(struct hk_device *dev, uint64_t start,
                               uint64_t end)
{
   const struct hk_alias_range_key key = {start, end};
   return rb_tree_search(&dev->alias_ranges.tree, &key,
                         hk_alias_range_compare) != NULL;
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_GetMemoryFdPropertiesKHR(VkDevice device,
                            VkExternalMemoryHandleTypeFlagBits handleType,
                            int fd,
                            VkMemoryFdPropertiesKHR *pMemoryFdProperties)
{
   VK_FROM_HANDLE(hk_device, dev, device);
   struct hk_physical_device *pdev = hk_device_physical(dev);
   struct agx_bo *bo;

   switch (handleType) {
   case VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT:
   case VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT:
      bo = agx_bo_import(&dev->dev, fd);
      if (bo == NULL)
         return vk_error(dev, VK_ERROR_INVALID_EXTERNAL_HANDLE);
      break;
   default:
      return vk_error(dev, VK_ERROR_INVALID_EXTERNAL_HANDLE);
   }

   uint32_t type_bits = 0;
   for (unsigned t = 0; t < pdev->mem_type_count; t++) {
      if (agx_has_gpu_cached_binds(&pdev->dev) &&
          !(pdev->mem_types[t].propertyFlags &
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT))
         continue;
      const unsigned flags =
         hk_memory_type_flags(&pdev->mem_types[t], handleType);
      if (!(flags & ~bo->flags))
         type_bits |= (1 << t);
   }

   pMemoryFdProperties->memoryTypeBits = type_bits;

   agx_bo_unreference(&dev->dev, bo);

   return VK_SUCCESS;
}

/* Memory priority 1.0 asks the kernel to release the memory after the VM's
 * other BOs when it reclaims idle memory; any other priority leaves it to the
 * kernel's default policy. */
static void
hk_set_memory_priority(struct hk_device *dev, struct hk_device_memory *mem,
                       float priority)
{
   const bool keep = priority >= 1.0f;
   if (keep == mem->keep_resident)
      return;

   int ret = agx_bo_set_resident(&dev->dev, mem->bo, keep);
   if (ret) {
      mesa_logw("memory priority %.2f: GEM_RESIDENCY failed: %s", priority,
                strerror(-ret));
      return;
   }

   mem->keep_resident = keep;
}

VKAPI_ATTR void VKAPI_CALL
hk_SetDeviceMemoryPriorityEXT(VkDevice device, VkDeviceMemory memory,
                              float priority)
{
   VK_FROM_HANDLE(hk_device, dev, device);
   VK_FROM_HANDLE(hk_device_memory, mem, memory);

   hk_set_memory_priority(dev, mem, priority);
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_GetMemoryHostPointerPropertiesEXT(
   VkDevice device, VkExternalMemoryHandleTypeFlagBits handleType,
   const void *pHostPointer,
   VkMemoryHostPointerPropertiesEXT *pMemoryHostPointerProperties)
{
   VK_FROM_HANDLE(hk_device, dev, device);
   struct hk_physical_device *pdev = hk_device_physical(dev);

   if (handleType != VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT ||
       !agx_has_host_import(&dev->dev))
      return vk_error(dev, VK_ERROR_INVALID_EXTERNAL_HANDLE);

   const uint64_t alignment =
      pdev->vk.properties.minImportedHostPointerAlignment;
   if ((uintptr_t)pHostPointer % alignment)
      return vk_error(dev, VK_ERROR_INVALID_EXTERNAL_HANDLE);

   /* The application's own mapping is cacheable, and the GPU coherent with
    * it: offer the cached types. */
   const VkMemoryPropertyFlags host_flags =
#ifdef _WIN32
      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
#else
      VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
#endif
   uint32_t type_bits = 0;
   for (unsigned t = 0; t < pdev->mem_type_count; t++) {
      if (pdev->mem_types[t].propertyFlags & host_flags)
         type_bits |= 1u << t;
   }

   pMemoryHostPointerProperties->memoryTypeBits = type_bits;
   return VK_SUCCESS;
}

/* Track host-pointer imports per import on every chip except M5 when the
 * static per-device rule is active (ASAHI_M5_HOST_ALIAS_STATIC=1 or no
 * aliasing-capable features). */
static inline bool
hk_host_import_tracks_alias(const struct hk_device *dev)
{
   return !agx_chip_g17_m5(dev->dev.chip) || dev->host_alias.dynamic;
}

/* Inspect the mappings over [pointer, pointer + size) in /proc/self/maps
 * (hk_host_maps_inspect_fd()); falls back to HK_HOST_MAP_OTHER when the file
 * cannot be read. */
static void
hk_host_maps_inspect_self(const void *pointer, uint64_t size,
                          struct hk_host_map_info *out)
{
   memset(out, 0, sizeof(*out));
   out->cls = HK_HOST_MAP_OTHER;
#ifdef _WIN32
   (void)pointer;
   (void)size;
   return;
#else
   const uintptr_t start = (uintptr_t)pointer;
   if (size == 0 || size > UINTPTR_MAX - start)
      return;

   const int fd = open("/proc/self/maps", O_RDONLY | O_CLOEXEC);
   if (fd < 0)
      return;
   hk_host_maps_inspect_fd(fd, start, start + (uintptr_t)size, out);
   close(fd);
#endif
}

/* Enter a host import into the device's set so va_alias_resources (and
 * alias_live with host_alias.dynamic) only counts imports that may alias
 * another GPU virtual address (hk_host_import_aliases()). A
 * GPU-writable import of pages that are all private anonymous memory of this
 * process (/proc/self/maps), and that no other live import overlaps, has its
 * pages at no other GPU address. Likewise, a Linux memfd (/memfd:...,
 * major == 0, inode != 0) import whose sorted, non-self-overlapping backing
 * extents (dev_major, dev_minor, inode, [file_start, file_end)) match before
 * and after kernel pinning and overlap no other live import of this device has
 * its pages at no other GPU address within this device. A read-only one needs
 * only private mappings: the GPU writes none of its pages through it, and
 * writes them through another address only through a writable import of a
 * shared mapping, which aliases itself (or overlaps by memfd extent), or of
 * the same pages, which overlaps it. An import whose maps cannot be read
 * aliases. The mappings are read before the kernel pins the pages (before_pin)
 * and again now, and the worse of the two counts (and memfd extents must match
 * identically across the pin), so an application that replaces the mapping
 * meanwhile is not taken at its word. What the maps cannot show: pages a
 * private mapping holds that are pinned already, see hk_host_alias.h on mremap.
 *
 * Costs two reads of /proc/self/maps (O(log N) via PROCMAP_QUERY when
 * available). The imports that began to alias count in va_alias_resources (and
 * alias_live via hk_device_alias_add() with host_alias.dynamic) before the
 * import is returned. */
static VkResult
hk_host_import_track(struct hk_device *dev, struct hk_device_memory *mem,
                     const void *pointer, uint64_t size,
                     const struct hk_host_map_info *before_pin)
{
   if (!hk_host_import_tracks_alias(dev)) {
      /* Under the per-device rule nothing is tracked; say the import
       * happened, so a trace shows whether an application imports at all. */
      if (dev->host_alias.trace)
         fprintf(stderr, "M5_HOST_ALIAS import %p+%#" PRIx64 " (per-device rule)\n",
                 pointer, size);
      return VK_SUCCESS;
   }

   const uintptr_t start = (uintptr_t)pointer;
   const uintptr_t end =
      size <= UINTPTR_MAX - start ? start + (uintptr_t)size : UINTPTR_MAX;
   struct hk_host_map_info after_pin;
   hk_host_maps_inspect_self(pointer, size, &after_pin);

   const enum hk_host_map_class cls = MAX2(before_pin->cls, after_pin.cls);
   const bool gpu_writes = !(mem->bo->flags & AGX_BO_READONLY);
   const bool memfd_ok = before_pin->memfd_tracked && after_pin.memfd_tracked &&
                         hk_host_map_extents_equal(before_pin, &after_pin);
   const bool ro_file_ok =
      !gpu_writes && before_pin->ro_file_safe && after_pin.ro_file_safe;
   const struct hk_host_import import = {
      .start = start,
      .end = end,
      .owner = mem,
      .gpu_writes = gpu_writes,
      .maps_alias = (memfd_ok || ro_file_ok)
                       ? false
                       : hk_host_import_maps_alias(gpu_writes, cls),
      .extents = memfd_ok ? after_pin.extents : NULL,
      .extent_count = memfd_ok ? after_pin.extent_count : 0,
   };

   /* The counts change with the set, under its lock, so a free of an
    * overlapping import never subtracts ahead of this add
    * (hk_device_alias_add()). The patch runs after the lock is released. */
   simple_mtx_lock(&dev->host_alias.lock);
   const int began = hk_host_imports_add(&dev->host_alias.imports, &import);
   bool first = false;
   if (began >= 0) {
      uint32_t alias_add = (uint32_t)began;
      if (began > 0)
         p_atomic_add(&dev->va_alias_resources, (int32_t)began);
      if (p_atomic_read(&dev->host_alias.scoped_fd_live) > 0 &&
          !dev->host_alias.fd_host_promoted) {
         dev->host_alias.fd_host_promoted = true;
         alias_add++;
      }
      if (alias_add > 0)
         first = hk_device_alias_add(dev, alias_add);
   }
   simple_mtx_unlock(&dev->host_alias.lock);
   const uint32_t ext_count = import.extent_count;
   hk_host_map_info_fini(&after_pin);
   if (began < 0)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   mem->host_alias_tracked = true;
   if (first)
      hk_device_alias_began(dev, HK_ALIAS_CAUSE_IMPORT);

   if (dev->host_alias.trace)
      fprintf(stderr, "M5_HOST_ALIAS import %p+%#" PRIx64 " writes=%u maps=%u "
              "ext=%u began=%d live=%u\n", pointer, size, gpu_writes,
              (unsigned)cls, ext_count, began, p_atomic_read(&dev->alias_live));
   return VK_SUCCESS;
}

static void
hk_host_import_untrack(struct hk_device *dev, struct hk_device_memory *mem)
{
   if (!mem->host_alias_tracked)
      return;

   simple_mtx_lock(&dev->host_alias.lock);
   const unsigned stopped =
      hk_host_imports_remove(&dev->host_alias.imports, mem);
   uint32_t alias_put = stopped;
   if (stopped > 0)
      p_atomic_add(&dev->va_alias_resources, -(int32_t)stopped);
   if (dev->host_alias.imports.count == 0 && dev->host_alias.fd_host_promoted) {
      dev->host_alias.fd_host_promoted = false;
      alias_put++;
   }
   if (alias_put > 0)
      hk_device_alias_put(dev, alias_put);
   simple_mtx_unlock(&dev->host_alias.lock);
   mem->host_alias_tracked = false;

   if (dev->host_alias.trace)
      fprintf(stderr, "M5_HOST_ALIAS free %p stopped=%u live=%u\n",
              (void *)mem, stopped, p_atomic_read(&dev->alias_live));
}

#ifdef _WIN32
VKAPI_ATTR VkResult VKAPI_CALL
hk_GetMemoryWin32HandlePropertiesKHR(
   VkDevice device, VkExternalMemoryHandleTypeFlagBits handleType,
   HANDLE handle, VkMemoryWin32HandlePropertiesKHR *pProperties)
{
   VK_FROM_HANDLE(hk_device, dev, device);
   struct hk_physical_device *pdev = hk_device_physical(dev);
   const enum agx_d3dkmt_external_memory_type external_type =
      hk_d3dkmt_external_type(handleType);
   if (external_type == AGX_D3DKMT_EXTERNAL_MEMORY_NONE || handle == NULL)
      return vk_error(dev, VK_ERROR_INVALID_EXTERNAL_HANDLE);
   if (external_type == AGX_D3DKMT_EXTERNAL_MEMORY_OPAQUE_WIN32_KMT &&
       agx_d3dkmt_is_local_allocation_handle((uintptr_t)handle))
      return vk_error(dev, VK_ERROR_INVALID_EXTERNAL_HANDLE);

   struct agx_bo *bo = agx_d3dkmt_bo_import_external(
      &dev->dev, (uintptr_t)handle, external_type,
      "Win32 memory property query");
   if (bo == NULL)
      return vk_error(dev, VK_ERROR_INVALID_EXTERNAL_HANDLE);

   uint32_t type_bits = 0;
   for (unsigned t = 0; t < pdev->mem_type_count; t++) {
      const unsigned flags =
         hk_memory_type_flags(&pdev->mem_types[t], handleType);
      if (!(flags & ~bo->flags))
         type_bits |= (1 << t);
   }
   pProperties->memoryTypeBits = type_bits;
   agx_bo_unreference(&dev->dev, bo);

   return type_bits ? VK_SUCCESS
                    : vk_error(dev, VK_ERROR_INVALID_EXTERNAL_HANDLE);
}
#endif

VKAPI_ATTR VkResult VKAPI_CALL
hk_AllocateMemory(VkDevice device, const VkMemoryAllocateInfo *pAllocateInfo,
                  const VkAllocationCallbacks *pAllocator, VkDeviceMemory *pMem)
{
   VK_FROM_HANDLE(hk_device, dev, device);
   struct hk_physical_device *pdev = hk_device_physical(dev);
   struct hk_device_memory *mem;
   VkResult result = VK_SUCCESS;

   const VkImportMemoryFdInfoKHR *fd_info = NULL;
   const VkExportMemoryAllocateInfo *export_info = NULL;
   const VkMemoryOpaqueCaptureAddressAllocateInfo *capture_info = NULL;
   const VkImportMemoryHostPointerInfoEXT *host_info = NULL;
   const VkMemoryPriorityAllocateInfoEXT *priority_info = NULL;
   const VkMemoryDedicatedAllocateInfo *dedicated_info = NULL;
   bool wsi_alloc = false;
#ifdef _WIN32
   const VkImportMemoryWin32HandleInfoKHR *win32_info = NULL;
   /* Private DXVK/Triton ownership handoff. The runtime owns sharing and its
    * hRTResource; this tag never supplies trusted allocation geometry. */
   bool aurora_runtime_resource = false;
   bool aurora_cpu_producer = false;
#endif

   if (unlikely(pAllocateInfo->pNext != NULL)) {
      vk_foreach_struct_const(sType, ext, pAllocateInfo->pNext) {
         switch ((uint32_t)sType) {
         case VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR:
            if (!fd_info)
               fd_info = ext;
            break;
         case VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO:
            if (!export_info)
               export_info = ext;
            break;
         case VK_STRUCTURE_TYPE_MEMORY_OPAQUE_CAPTURE_ADDRESS_ALLOCATE_INFO:
            if (!capture_info)
               capture_info = ext;
            break;
         case VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT:
            if (!host_info)
               host_info = ext;
            break;
         case VK_STRUCTURE_TYPE_MEMORY_PRIORITY_ALLOCATE_INFO_EXT:
            if (!priority_info)
               priority_info = ext;
            break;
         case VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO:
            if (!dedicated_info)
               dedicated_info = ext;
            break;
         case VK_STRUCTURE_TYPE_WSI_MEMORY_ALLOCATE_INFO_MESA:
            wsi_alloc = true;
            break;
#ifdef _WIN32
         case VK_STRUCTURE_TYPE_IMPORT_MEMORY_WIN32_HANDLE_INFO_KHR:
            if (!win32_info)
               win32_info = ext;
            break;
         case 0x7ff84159u:
            aurora_runtime_resource = true;
            break;
         case 0x7ff8415au:
            aurora_cpu_producer = true;
            break;
#endif
         default:
            break;
         }
      }
   }
   const VkMemoryType *type = &pdev->mem_types[pAllocateInfo->memoryTypeIndex];
   /* The mappings over a host import before its pages are pinned
    * (hk_host_import_track()). */
   struct hk_host_map_info host_maps_before_pin = {
      .cls = HK_HOST_MAP_OTHER,
   };

   VkExternalMemoryHandleTypeFlags handle_types = 0;
   if (export_info != NULL)
      handle_types |= export_info->handleTypes;
   if (fd_info != NULL)
      handle_types |= fd_info->handleType;
#ifdef _WIN32
   if (win32_info != NULL)
      handle_types |= win32_info->handleType;

   const enum agx_d3dkmt_external_memory_type win32_type =
      hk_d3dkmt_external_type(handle_types);
   const uintptr_t win32_handle =
      win32_info != NULL ? (uintptr_t)win32_info->handle : 0;
   const bool local_allocation =
      agx_d3dkmt_is_local_allocation_handle(win32_handle);
   if ((handle_types != 0 && win32_type == AGX_D3DKMT_EXTERNAL_MEMORY_NONE) ||
       (win32_info != NULL &&
        (win32_info->handle == NULL || win32_info->name != NULL)) ||
       (local_allocation &&
        win32_type != AGX_D3DKMT_EXTERNAL_MEMORY_OPAQUE_WIN32_KMT) ||
       (win32_info != NULL && fd_info != NULL) ||
       (win32_info != NULL && export_info != NULL &&
        export_info->handleTypes != 0 &&
        export_info->handleTypes != win32_info->handleType)) {
      return vk_error(dev, VK_ERROR_INVALID_EXTERNAL_HANDLE);
   }
#endif

   const unsigned flags = hk_memory_type_flags(type, handle_types);

   uint32_t alignment = 16384; /* Apple page size */

   struct hk_memory_heap *heap = &pdev->mem_heaps[type->heapIndex];
   if (pAllocateInfo->allocationSize > UINT64_MAX - (alignment - 1))
      return vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);

   /* VUID-vkAllocateMemory-pAllocateInfo-01713 applies to each request.
    * Cumulative allocations are checked separately against UMA capacity.
    */
   if (pAllocateInfo->allocationSize > heap->size) {
      return vk_errorf(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                       "allocationSize %" PRIu64 " exceeds heap %u size "
                       "(%" PRIu64 " bytes)",
                       (uint64_t)pAllocateInfo->allocationSize, type->heapIndex,
                       (uint64_t)heap->size);
   }

   /* The spec requires allocationSize > 0 when nothing is imported
    * (VUID-VkMemoryAllocateInfo-allocationSize-07897), but CTS
    * cooperative_matrix.op_constant_null creates zero-sized buffers and
    * allocates their zero-sized requirements. Back such an allocation with
    * one page, so it can still be bound and mapped, rather than fail it with
    * VK_ERROR_OUT_OF_DEVICE_MEMORY. */
   const uint64_t aligned_size =
      align64(MAX2(pAllocateInfo->allocationSize, 1), alignment);
   if (aligned_size != (size_t)aligned_size) {
      return vk_errorf(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                       "aligned allocationSize %" PRIu64 " exceeds %u-bit "
                       "address space",
                       aligned_size, (unsigned)(sizeof(size_t) * 8));
   }
   uint64_t used = p_atomic_read(heap->used);
   uint64_t limit = hk_heap_app_limit(heap, hk_heap_internal(heap));
   if (used > limit || aligned_size > limit - used)
      return vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);

   mem = vk_device_memory_create(&dev->vk, pAllocateInfo, pAllocator,
                                 sizeof(*mem));
   if (!mem)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   mem->cover_notes = dev->cover_notes;
   mem->map = NULL;
   mem->host_visible =
      (type->propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0;
#ifdef _WIN32
   if (win32_info != NULL) {
      mem->is_imported = true;
      if (local_allocation) {
         mem->bo = agx_d3dkmt_bo_import_local(
            &dev->dev,
            agx_d3dkmt_local_allocation_handle(win32_handle), aligned_size,
            "Borrowed D3DKMT allocation");
      } else {
         mem->bo = agx_d3dkmt_bo_import_external(
            &dev->dev, win32_handle, win32_type,
            "Imported Win32 memory");
      }
      /* For a Win32 import the Vulkan allocationSize is the importing
       * image's own requirement (and the specification ignores it for
       * import operations), while the opened KM allocation is 64 KiB
       * granular (d3dkmt_create_allocation) and so may legitimately be
       * larger. Refuse only a smaller BO. The borrowed local path keeps
       * exact equality: its BO size is this very call's rounded request,
       * so any difference there is a caller bug, not granularity. */
      const unsigned required_flags =
         local_allocation ? (flags & ~(AGX_BO_SHARED | AGX_BO_SHAREABLE)) : flags;
      if (mem->bo == NULL || mem->bo->size < aligned_size ||
          (local_allocation && mem->bo->size != aligned_size) ||
          (required_flags & ~mem->bo->flags)) {
         if (mem->bo != NULL)
            agx_bo_unreference(&dev->dev, mem->bo);
         result = vk_error(dev, VK_ERROR_INVALID_EXTERNAL_HANDLE);
         goto fail_alloc;
      }
      mem->alias_import = true;
      /* Win32 WSI swapchain blit-destination images (created with
       * WSI_IMAGE_CREATE_INFO_MESA and TRANSFER_DST-only pre-augmentation
       * usage) are exclusively GPU-written by WSI present blits and never
       * GPU-read after external CPU writes. Restrict this exclusion to
       * wsi_transfer_dst_only so non-WSI imported interop images keep ambient
       * v6 read_ranges shadow copies intact. */
      if (!local_allocation && dedicated_info != NULL &&
          dedicated_info->image != VK_NULL_HANDLE) {
         VK_FROM_HANDLE(hk_image, ded_img, dedicated_info->image);
         if (ded_img != NULL && ded_img->wsi_transfer_dst_only) {
            agx_d3dkmt_bo_set_ambient_cpu_read(&dev->dev, mem->bo, false, false);
         }
      }
   } else
#endif
   if (fd_info && fd_info->handleType) {
#ifdef _WIN32
      mem->is_imported = true;
#endif
      assert(
         fd_info->handleType == VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT ||
         fd_info->handleType == VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT);

      mem->bo = agx_bo_import(&dev->dev, fd_info->fd);
      if (mem->bo == NULL) {
         result = vk_error(dev, VK_ERROR_INVALID_EXTERNAL_HANDLE);
         goto fail_alloc;
      }

      /* Every byte of allocationSize must be backed by the imported object.
       * An image bound to the memory is checked against the BO
       * (hk_image_plane_bind()), but a buffer may use the whole of
       * allocationSize, which would then run past the BO. */
      if (mem->bo->size < pAllocateInfo->allocationSize) {
         result = vk_errorf(dev, VK_ERROR_INVALID_EXTERNAL_HANDLE,
                            "allocationSize %" PRIu64 " exceeds the imported "
                            "object (%" PRIu64 " bytes)",
                            (uint64_t)pAllocateInfo->allocationSize,
                            (uint64_t)mem->bo->size);
         agx_bo_unreference(&dev->dev, mem->bo);
         mem->bo = NULL;
         goto fail_alloc;
      }
      assert(!(flags & ~mem->bo->flags));
      mem->alias_import = true;
   } else if (host_info && host_info->handleType) {
#ifdef _WIN32
      mem->is_imported = true;
#endif
      /* The pointer and the size are multiples of
       * minImportedHostPointerAlignment (VUID-VkImportMemoryHostPointerInfoEXT-
       * pHostPointer-01749, VUID-VkMemoryAllocateInfo-allocationSize-01745).
       * Memory the kernel cannot pin for writing (a read-only mapping of a
       * file) is refused: nothing in the API keeps a buffer bound to it from
       * being a transfer destination or a storage buffer the GPU writes. An
       * application that only reads such memory on the GPU asks for it with
       * hk_host_memory_read_only. With hk_host_memory_import_read_only only
       * such a range is taken, and a range the kernel can pin for writing is
       * refused, also with hk_host_memory_read_only: the GPU then writes
       * through no host import (hk_cdm_alias_scope()). Otherwise,
       * hk_host_import_track() decides below whether this import may alias.
       */
      assert(host_info->handleType ==
             VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT);
      const struct hk_instance *instance = hk_physical_device_instance(pdev);
      const enum agx_host_ptr_access access =
         instance->drirc.misc.host_memory_import_read_only
            ? AGX_HOST_PTR_READ_ONLY
         : instance->drirc.misc.host_memory_read_only ? AGX_HOST_PTR_ANY
                                                       : AGX_HOST_PTR_WRITABLE;
      if (hk_host_import_tracks_alias(dev))
         hk_host_maps_inspect_self(host_info->pHostPointer, aligned_size,
                                   &host_maps_before_pin);
      /* D3D12 promises 64 KiB alignment for heap addresses, including heaps
       * opened over host memory, and this costs only virtual address space.
       * agx_va_alloc() promotes >= 2 MiB allocations to 2 MiB with fallback. */
      mem->bo = agx_bo_import_host_ptr(&dev->dev, host_info->pHostPointer,
                                       pAllocateInfo->allocationSize,
                                       64 * 1024, access);
      if (mem->bo == NULL) {
         const int err = errno;
         result = vk_errorf(dev,
                            err == ENOMEM ? VK_ERROR_OUT_OF_DEVICE_MEMORY
                                          : VK_ERROR_INVALID_EXTERNAL_HANDLE,
                            "importing %" PRIu64 " bytes of host memory at %p: %s",
                            (uint64_t)pAllocateInfo->allocationSize,
                            host_info->pHostPointer, strerror(err));
         goto fail_alloc;
      }
      if (!hk_host_import_tracks_alias(dev))
         mem->alias_import = access != AGX_HOST_PTR_READ_ONLY;
   } else {
      enum agx_bo_flags flags = 0;
      if (handle_types)
         flags |= AGX_BO_SHAREABLE;
      /* A failed WSI export must not leave pinned backing in the BO cache.
       * Successful exports already acquire AGX_BO_SHARED. */
      if (!dev->dev.is_virtio && wsi_alloc)
         flags |= AGX_BO_NO_CACHE;
      if (type->propertyFlags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT)
         flags |= AGX_BO_WRITEBACK;
      /* Private DEVICE_LOCAL-only allocations cannot be vkMapMemory()'d by
       * applications; their only CPU writes come from VK_EXT_host_image_copy,
       * which explicitly marks written ranges via agx_bo_mark_cpu_written().
       * Exclude them from ambient per-submit v6 read_ranges so host-copied
       * textures do not permanently occupy the cached_mappable_wc budget. */
      if (!handle_types &&
          !(type->propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) {
         flags |= AGX_BO_NO_AMBIENT_CPU_READ | AGX_BO_NO_CONSERVATIVE_WRITE;
#ifdef _WIN32
         /* Without VK_EXT_host_image_copy (or on dedicated allocations that
          * cannot be host-image-copied), private DEVICE_LOCAL-only memory is
          * never CPU-mapped. Passing AGX_BO_NO_CPU_MAP lets KMD mark
          * Plan.cpu_visible = 0 so fragmented UMA shadow slabs for textures,
          * meshes, and render targets skip source-page copy-in/copy-out. */
         bool may_host_image_copy =
            dev->vk.enabled_extensions.EXT_host_image_copy ||
            dev->vk.enabled_features.hostImageCopy;
         if (may_host_image_copy && dedicated_info != NULL) {
            if (dedicated_info->buffer != VK_NULL_HANDLE &&
                dedicated_info->image == VK_NULL_HANDLE) {
               may_host_image_copy = false;
            } else if (dedicated_info->image != VK_NULL_HANDLE) {
               VK_FROM_HANDLE(hk_image, ded_img, dedicated_info->image);
               if (ded_img != NULL &&
                   !(ded_img->vk.usage & VK_IMAGE_USAGE_HOST_TRANSFER_BIT))
                  may_host_image_copy = false;
            }
         }
         if (!may_host_image_copy)
            flags |= AGX_BO_NO_CPU_MAP;
#endif
      }
      const bool capture_replay =
         mem->vk.alloc_flags &
         VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT;

      /* Pure DEVICE_LOCAL (non-HOST_VISIBLE) private allocations are never
       * CPU-mapped and use GPU L2 + SLC write-back caching where the kernel
       * can map them so. External and WSI scanout allocations always stay
       * uncached, and so does capture/replay memory, which only capture
       * tools ask for. */
      if (agx_has_gpu_cached_binds(&dev->dev) && !handle_types && !wsi_alloc &&
          !capture_replay &&
          (type->propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) &&
          !(type->propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT))
         flags |= AGX_BO_GPU_CACHED;
      /* A fresh kernel BO is zeroed; a BO from the cache is cleared. */
      if (mem->vk.alloc_flags & VK_MEMORY_ALLOCATE_ZERO_INITIALIZE_BIT_EXT)
         flags |= AGX_BO_ZERO_ON_REUSE;

      /* App VkDeviceMemory allocations are tracked in heap->used; exclude them
       * from dev->live_bo_size_counter so that counter isolates driver-internal
       * BOs without double-counting or self-import subtraction races. */
      flags |= AGX_BO_UNCOUNTED;

      /* A BO from the cache allocates nothing new. Fetch from the cache once
       * and run hk_system_memory_fits() only on a real miss (including after
       * discarding purged entries), avoiding both a duplicate cache-lock walk
       * and per-allocation /proc/meminfo reads. Capture/replay memory never
       * comes from the cache (agx_bo_create_at()) and always allocates. */
      const bool kernel_reclaims = !dev->dev.is_virtio &&
         (dev->dev.params.features & DRM_ASAHI_FEATURE_IDLE_VM_RECLAIM);
      bool mem_rejected = false;
      /* D3D12 promises 64 KiB alignment for heap addresses, and this costs
       * only virtual address space. Align large allocations to 2 MiB so UAT
       * can emit ARM64 PTE_CONT descriptors. */
      const uint32_t va_align =
         aligned_size >= AGX_VA_HUGE_ALIGN ? AGX_VA_HUGE_ALIGN : 64 * 1024;
      if (capture_replay) {
         /* Not from the cache, but as in agx_bo_create_checked(), idle cached
          * BOs must not be why it fails: evict them and ask once more. */
         if (!kernel_reclaims && !hk_system_memory_fits(aligned_size)) {
            agx_bo_cache_evict_all(&dev->dev);
            mem_rejected = !hk_system_memory_fits(aligned_size);
         }
      } else {
#ifdef _WIN32
         enum agx_d3dkmt_external_memory_type create_type = win32_type;
         enum agx_bo_flags bo_flags = flags;
         if (aurora_runtime_resource && agx_bridge_vma_registered(&dev->dev)) {
            create_type = AGX_D3DKMT_EXTERNAL_MEMORY_OPAQUE_WIN32;
            bo_flags |= AGX_BO_SHAREABLE;
         }
         /* The winsys and KMD retain their generation-specific shared/primary
          * admission rules. Ownership handoff is not permission to bypass them. */
         if (create_type != AGX_D3DKMT_EXTERNAL_MEMORY_NONE) {
            if (!kernel_reclaims && !hk_system_memory_fits(aligned_size)) {
               agx_bo_cache_evict_all(&dev->dev);
               mem_rejected = !hk_system_memory_fits(aligned_size);
            }
            if (!mem_rejected) {
               mem->bo = agx_d3dkmt_bo_create_external(
                  &dev->dev, aligned_size, 64 * 1024, bo_flags, create_type,
                  "App memory");
            }
         } else
#endif
         {
            errno = 0;
            mem->bo = agx_bo_create_checked(
               &dev->dev, aligned_size, va_align, flags, "App memory",
               kernel_reclaims ? NULL : hk_allow_bo_alloc, &mem_rejected);
            if (!mem->bo && !mem_rejected && va_align > 64 * 1024 &&
                errno == ENOSPC) {
               mem->bo = agx_bo_create_checked(
                  &dev->dev, aligned_size, 64 * 1024, flags, "App memory",
                  kernel_reclaims ? NULL : hk_allow_bo_alloc, &mem_rejected);
            }
         }
      }

      if (capture_replay && !mem_rejected) {
         /* Capture/replay memory has one address, in the capture/replay
          * region and the captured one on replay. Buffers and images bound
          * to it take it plus their offset, so they replay with it. Keep
          * 64 KiB alignment for fixed replay addresses (which only promise
          * 64 KiB) and for replay_heap (only 16 GiB, where 2 MiB guard
          * padding would fragment/exhaust it). */
         const uint64_t fixed_addr =
            capture_info ? capture_info->opaqueCaptureAddress : 0;
         enum agx_va_flags va_flags = fixed_addr ? AGX_VA_FIXED : 0;
         if (dev->dev.replay_heap_initialized)
            va_flags |= AGX_VA_CAPTURE_REPLAY;
         const uint32_t cr_va_align =
            (fixed_addr || (va_flags & AGX_VA_CAPTURE_REPLAY))
               ? 64 * 1024
               : va_align;
         /* As in agx_bo_create_checked(), a kernel refusal evicts the idle
          * cached BOs and tries once more; with bit 49 this is the only
          * eviction. A failed agx_bo_create_at() frees its address. */
         for (unsigned attempt = 0; !mem->bo && attempt < 2; attempt++) {
            if (attempt)
               agx_bo_cache_evict_all(&dev->dev);
            struct agx_va *va = agx_va_alloc(&dev->dev, aligned_size,
                                             cr_va_align, va_flags, fixed_addr);
            if (!va && !fixed_addr && cr_va_align > 64 * 1024)
               va = agx_va_alloc(&dev->dev, aligned_size, 64 * 1024, va_flags,
                                 0);
            if (!va) {
               /* A replay address that is already taken is the application's
                * error to handle, not an out-of-memory condition. */
               result =
                  fixed_addr
                     ? vk_errorf(dev, VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS,
                                 "Capture/replay address %#llx is in use",
                                 (unsigned long long)fixed_addr)
                     : vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);
               goto fail_alloc;
            }
            mem->bo = agx_bo_create_at(&dev->dev, aligned_size, flags, va,
                                       "App memory");
         }
      }
      if (!mem->bo) {
         if (mem_rejected) {
            result = vk_errorf(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                               "Not enough free system memory for %" PRIu64
                               " MiB", aligned_size >> 20);
         } else {
            result = vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         }
         goto fail_alloc;
      }
   }

   /* Sparse buffers/images and capture/replay buffers own their own VA and
    * bind mem->bo directly into both halves (+sparse_ro_offset). Ordinary
    * VkDeviceMemory allocations never read through a shadow mapping, so skip
    * binding a read-only shadow here and allow non-sparse BOs to use the full
    * user VA window. */

   if (host_info && host_info->handleType) {
      result = hk_host_import_track(dev, mem, host_info->pHostPointer,
                                    mem->bo->size, &host_maps_before_pin);
      hk_host_map_info_fini(&host_maps_before_pin);
      if (result != VK_SUCCESS) {
         agx_bo_unreference(&dev->dev, mem->bo);
         mem->bo = NULL;
         vk_device_memory_destroy(&dev->vk, pAllocator, &mem->vk);
         return result;
      }
   }

   /* An external import (fd, dma-buf, or Win32 handle) has an address of its
    * own, and another import, of this device or of another device or process,
    * may map the same pages. Non-BDA imports stay scoped per resource/command
    * buffer (tracked via scoped_fd_live) and promote to device-wide
    * HK_ALIAS_CAUSE_FD only on BDA, host-import coexistence,
    * vkGetDescriptorEXT, or when scoped_fd is disabled. An export reaches
    * other devices and processes only across a submission boundary, after the
    * memory-scoped flush that ends every command; brought back into this
    * device it is an import, which counts here. */
   bool is_ext_import = (fd_info && fd_info->handleType);
#ifdef _WIN32
   if (win32_info != NULL)
      is_ext_import = true;
#endif
   if (is_ext_import) {
      mem->alias_fd = true;
      const VkMemoryAllocateFlags bda_flags =
         VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT |
         VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT;
      if (!dev->host_alias.dynamic || !dev->host_alias.scoped_fd ||
          (mem->vk.alloc_flags & bda_flags)) {
         p_atomic_set(&mem->alias_fd_global, 1);
         hk_device_alias_get(dev, 1, HK_ALIAS_CAUSE_FD);
      } else {
         bool first = false;
         simple_mtx_lock(&dev->host_alias.lock);
         p_atomic_inc(&dev->host_alias.scoped_fd_live);
         if (dev->host_alias.imports.count > 0 &&
             !dev->host_alias.fd_host_promoted) {
            dev->host_alias.fd_host_promoted = true;
            first = hk_device_alias_add(dev, 1);
         }
         simple_mtx_unlock(&dev->host_alias.lock);
         mem->alias_fd_scoped = true;
         if (first)
            hk_device_alias_began(dev, HK_ALIAS_CAUSE_FD);
      }
   }

   if (mem->bo->flags & (AGX_BO_SHAREABLE | AGX_BO_SHARED))
      hk_add_ext_bo(dev, mem->bo);

#ifdef _WIN32
   {
      bool track_wb =
         aurora_cpu_producer && mem->bo != NULL &&
         (mem->bo->flags & (AGX_BO_WRITEBACK | AGX_BO_SHARED | AGX_BO_SHAREABLE)) ==
            AGX_BO_WRITEBACK;
      agx_d3dkmt_bo_set_cpu_producer(&dev->dev, mem->bo, track_wb);

      if (!mem->is_imported && dedicated_info != NULL &&
          dedicated_info->buffer != VK_NULL_HANDLE &&
          dedicated_info->image == VK_NULL_HANDLE) {
         VK_FROM_HANDLE(hk_buffer, ded_buf, dedicated_info->buffer);
         if (ded_buf != NULL && ded_buf->vk.usage != 0 &&
             (ded_buf->vk.usage & ~HK_WW_READONLY_BUFFER_USAGE) == 0)
            mem->ww.eligible = true;
      }
   }
#endif

   if ((mem->bo->flags & (AGX_BO_SHARED | AGX_BO_SHAREABLE | AGX_BO_HOST_PTR)) ||
       mem->alias_fd || mem->alias_import)
      hk_alias_range_add(dev, &mem->alias_range, hk_device_memory_addr(mem),
                         mem->bo->size);

   if (mem->alias_import)
      p_atomic_inc(&dev->va_alias_resources);

   if (priority_info)
      hk_set_memory_priority(dev, mem, priority_info->priority);

   rb_tree_init(&mem->image_va_binds);
   rb_tree_init(&mem->buffer_va_binds);
   hk_device_memory_init_linear_alias(mem);
   if (dedicated_info)
      mem->dedicated_buffer = dedicated_info->buffer;

   simple_mtx_init(&mem->shader_reach.lock, mtx_plain);

   uint64_t heap_used = p_atomic_add_return(heap->used, mem->bo->size);
   if (heap_used > hk_heap_app_limit(heap, hk_heap_internal(heap))) {
      hk_FreeMemory(device, hk_device_memory_to_handle(mem), pAllocator);
      return vk_errorf(device, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                       "Out of heap memory");
   }

#ifndef _WIN32
   if (fd_info && fd_info->handleType) {
      /* From the Vulkan spec:
       *
       *    "Importing memory from a file descriptor transfers ownership of
       *    the file descriptor from the application to the Vulkan
       *    implementation. The application must not perform any operations on
       *    the file descriptor after a successful import."
       *
       * Only consume it after heap accounting has accepted the allocation;
       * every failure must leave the caller's file descriptor open.
       */
      close(fd_info->fd);
   }
#endif
   *pMem = hk_device_memory_to_handle(mem);

   return VK_SUCCESS;

fail_alloc:
   hk_host_map_info_fini(&host_maps_before_pin);
#ifdef _WIN32
   fprintf(stderr,
           "hk_AllocateMemory fail_alloc: result=%d size=%llu aligned=%llu "
           "type=%u heap_used=%llu/%llu rt=%d handle_types=0x%x errno=%d\n",
           (int)result, (unsigned long long)pAllocateInfo->allocationSize,
           (unsigned long long)aligned_size, pAllocateInfo->memoryTypeIndex,
           (unsigned long long)p_atomic_read(heap->used),
           (unsigned long long)heap->size,
           aurora_runtime_resource ? 1 : 0, (unsigned)handle_types, errno);
   fflush(stderr);
#endif
   vk_device_memory_destroy(&dev->vk, pAllocator, &mem->vk);
   return result;
}

/* The CPU mapping that host image copies of this memory go through.
 *
 * It is this object's own mapping of the whole BO (agx_bo_map_owned()), made
 * at the first copy and kept until vkFreeMemory. The application's
 * vkMapMemory2 and vkUnmapMemory2 of the memory, which may run on other
 * threads while copies do, map, move and unmap only the BO's shared mapping
 * or their own, so they never touch the one a copy is using.
 *
 * Host image copies need no external synchronization on the memory, so two
 * threads can make the mapping at once: the first one installed is kept and
 * the other is unmapped. Host memory stays where the application put it, and
 * a backend that cannot map a BO twice has only the shared mapping; copies
 * use the BO's shared mapping there. NULL if the BO cannot be mapped.
 */
void *
hk_device_memory_copy_map(struct hk_device_memory *mem)
{
   /* GPU-cached (PTE_ATTR_CACHED) and NO_CPU_MAP memory cannot be CPU-mapped. */
   if (mem->bo && (mem->bo->flags & (AGX_BO_GPU_CACHED | AGX_BO_NO_CPU_MAP)))
      return NULL;

   void *map = p_atomic_read(&mem->copy_map);
   if (map)
      return map;

   if (!mem->bo->dev->ops.bo_mmap_independent ||
       (mem->bo->flags & AGX_BO_HOST_PTR)) {
      map = agx_bo_map(mem->bo);
   } else {
      size_t size;
      map = agx_bo_map_owned(mem->bo, NULL, 0, &size);
      if (map == NULL)
         return NULL;

      void *installed = p_atomic_cmpxchg(&mem->copy_map, NULL, map);
      if (installed != NULL) {
         agx_bo_unmap_owned(mem->bo, map, size);
         return installed;
      }
   }

   return map;
}

VKAPI_ATTR void VKAPI_CALL
hk_FreeMemory(VkDevice device, VkDeviceMemory _mem,
              const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(hk_device, dev, device);
   VK_FROM_HANDLE(hk_device_memory, mem, _mem);
   struct hk_physical_device *pdev = hk_device_physical(dev);

   if (!mem)
      return;

   hk_device_quiesce_memory_submissions(dev, _mem);

   const VkMemoryType *type = &pdev->mem_types[mem->vk.memory_type_index];
   struct hk_memory_heap *heap = &pdev->mem_heaps[type->heapIndex];
   p_atomic_add(heap->used, -((int64_t)mem->bo->size));

   if (mem->bo->flags & (AGX_BO_SHAREABLE | AGX_BO_SHARED))
      hk_remove_ext_bo(dev, mem->bo);
   hk_alias_range_remove(dev, &mem->alias_range);

   if (mem->cover_size) {
      simple_mtx_lock(&dev->image_va_binds_lock);
      rb_tree_remove(&dev->cover_inputs, &mem->cover_node);
      simple_mtx_unlock(&dev->image_va_binds_lock);
   }
   if (dev->host_qcopy_enabled && p_atomic_read_relaxed(&mem->qcopy_dst_watched))
      hk_device_memory_unwatch_qcopy_dst(dev, mem);

#ifdef _WIN32
   hk_device_memory_finish_write_watch(dev, mem);
   agx_d3dkmt_bo_set_cpu_producer(&dev->dev, mem->bo, false);
#endif

   /* Freeing a mapped memory object unmaps it. The shared mapping goes with
    * the BO; an owned one belongs to this object alone. */
   if (dev->host_qcopy_enabled && mem->copy_map &&
       p_atomic_read(&mem->has_qcopy_dst_binding) &&
       unlikely(p_atomic_read(&dev->host_qcopy_inflight) > 0))
      hk_device_wait_host_qcopy_dst_bo(dev, mem->bo);
   if (mem->map_owned)
      agx_bo_unmap_owned(mem->bo, mem->map, mem->map_size);
   if (mem->copy_map)
      agx_bo_unmap_owned(mem->bo, mem->copy_map, mem->bo->size);

   /* The BO may outlive this object in the BO cache. */
   hk_set_memory_priority(dev, mem, 0.5f);

   if (mem->alias_import)
      p_atomic_dec(&dev->va_alias_resources);

   /* No work that may still run reaches this memory any more. */
   hk_host_import_untrack(dev, mem);
   if (p_atomic_read(&mem->alias_fd_global))
      hk_device_alias_put(dev, 1);
   if (mem->alias_fd_scoped) {
      simple_mtx_lock(&dev->host_alias.lock);
      const uint32_t rem = p_atomic_dec_return(&dev->host_alias.scoped_fd_live);
      if (rem == 0) {
         uint32_t drop = 0;
         if (dev->host_alias.fd_host_promoted) {
            dev->host_alias.fd_host_promoted = false;
            drop++;
         }
         if (dev->host_alias.fd_promoted_all) {
            dev->host_alias.fd_promoted_all = false;
            drop++;
         }
         if (drop)
            hk_device_alias_put(dev, drop);
      }
      simple_mtx_unlock(&dev->host_alias.lock);
   }
   if (mem->sparse_direct_bind_counted ||
       p_atomic_read(&dev->sparse_alias.bo_entries_live))
      hk_sparse_alias_memory_free(dev, mem);
   hk_g17p_storage_dev_forget_memory(dev, mem);
   hk_sync_note_memory_free(dev, mem);
   hk_device_memory_note_free_linear_alias(dev, mem);

   agx_bo_unreference(&dev->dev, mem->bo);

   while (mem->cover_shadows) {
      struct hk_cover_shadow *shadow = mem->cover_shadows;
      mem->cover_shadows = shadow->next;
      hk_cover_shadow_unref(shadow);
   }
   util_dynarray_fini(&mem->cover_writes);
   simple_mtx_destroy(&mem->shader_reach.lock);
   vk_device_memory_destroy(&dev->vk, pAllocator, &mem->vk);
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_MapMemory2KHR(VkDevice device, const VkMemoryMapInfoKHR *pMemoryMapInfo,
                 void **ppData)
{
   VK_FROM_HANDLE(hk_device, dev, device);
   VK_FROM_HANDLE(hk_device_memory, mem, pMemoryMapInfo->memory);

   if (mem == NULL) {
      *ppData = NULL;
      return VK_SUCCESS;
   }

   const VkDeviceSize offset = pMemoryMapInfo->offset;
   const VkDeviceSize size = vk_device_memory_range(
      &mem->vk, pMemoryMapInfo->offset, pMemoryMapInfo->size);

   void *fixed_addr = NULL;
   if (pMemoryMapInfo->flags & VK_MEMORY_MAP_PLACED_BIT_EXT) {
      const VkMemoryMapPlacedInfoEXT *placed_info = vk_find_struct_const(
         pMemoryMapInfo->pNext, MEMORY_MAP_PLACED_INFO_EXT);
      fixed_addr = placed_info->pPlacedAddress;
   }

   /* From the Vulkan spec version 1.0.32 docs for MapMemory:
    *
    *  * If size is not equal to VK_WHOLE_SIZE, size must be greater than 0
    *    assert(size != 0);
    *  * If size is not equal to VK_WHOLE_SIZE, size must be less than or
    *    equal to the size of the memory minus offset
    */
   assert(size > 0);
   assert(offset + size <= mem->bo->size);

   if (size != (size_t)size) {
      return vk_errorf(dev, VK_ERROR_MEMORY_MAP_FAILED,
                       "requested size 0x%" PRIx64 " does not fit in %u bits",
                       size, (unsigned)(sizeof(size_t) * 8));
   }

   /* From the Vulkan 1.2.194 spec:
    *
    *    "memory must not be currently host mapped"
    */
   if (mem->map != NULL) {
      return vk_errorf(dev, VK_ERROR_MEMORY_MAP_FAILED,
                       "Memory object already mapped.");
   }

   /* Non-HOST_VISIBLE and GPU-cached private memory cannot be host-mapped. */
   const struct hk_physical_device *pdev = hk_device_physical(dev);
   if ((mem->bo->flags & AGX_BO_GPU_CACHED) ||
       (pdev && mem->vk.memory_type_index < pdev->mem_type_count &&
        !(pdev->mem_types[mem->vk.memory_type_index].propertyFlags &
          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT))) {
      *ppData = NULL;
      return vk_errorf(dev, VK_ERROR_MEMORY_MAP_FAILED,
                       "non-host-visible memory cannot be mapped");
   }

   /* Host memory the kernel could only pin read-only has no mapping the
    * application may write through, and Vulkan has no read-only mapping. */
   if ((mem->bo->flags & AGX_BO_HOST_PTR) && (mem->bo->flags & AGX_BO_READONLY)) {
      return vk_errorf(dev, VK_ERROR_MEMORY_MAP_FAILED,
                       "read-only host memory cannot be mapped");
   }

#ifdef _WIN32
   if (dev->dev.primary_write_contract && !fixed_addr && mem->ww.eligible &&
       mem->bo->size >= HK_WW_MIN_SIZE &&
       (mem->bo->flags &
        (AGX_BO_SHARED | AGX_BO_SHAREABLE | AGX_BO_PRIMARY | AGX_BO_WRITEBACK |
         AGX_BO_HOST_PTR | AGX_BO_NO_CPU_MAP | AGX_BO_READONLY | AGX_BO_EXEC |
         AGX_BO_EXPLICIT_CPU_SYNC)) == 0) {
      size_t ww_size = (size_t)align64(
         mem->vk.size ? MIN2(mem->vk.size, mem->bo->size) : mem->bo->size,
         4096u);
      if (ww_size > mem->bo->size)
         ww_size = (size_t)mem->bo->size;

      if (offset + size <= ww_size) {
         simple_mtx_lock(&dev->ww_memories.lock);
         hk_bo_update_ww_flags(dev, mem, true, true);
         void *wc_ptr = agx_bo_map(mem->bo);
         if (!wc_ptr) {
            hk_bo_update_ww_flags(dev, mem, false, false);
            simple_mtx_unlock(&dev->ww_memories.lock);
            *ppData = NULL;
            return vk_errorf(dev, VK_ERROR_MEMORY_MAP_FAILED,
                             "failed to map memory BO handle %u",
                             mem->bo->uapi_handle);
         }

         if (!hk_ww_begin_map(&mem->ww, &hk_win32_ww_ops, NULL, wc_ptr,
                              ww_size)) {
            /* Graceful fallback to direct WC mapping if VirtualAlloc fails.
             * hk_ww_begin_map() has permanently disabled write-watch so later
             * remaps stay on the direct path. */
            hk_bo_update_ww_flags(dev, mem, false, false);
            mem->map = wc_ptr;
            mem->map_offset = offset;
            mem->map_range = size;
            *ppData = (uint8_t *)wc_ptr + offset;
            simple_mtx_unlock(&dev->ww_memories.lock);
            return VK_SUCCESS;
         }

         list_addtail(&mem->ww_link, &dev->ww_memories.list);
         mem->ww_in_list = true;
         p_atomic_inc(&dev->ww_memories.active_count);
         mem->map = mem->ww.ptr;
         mem->map_offset = offset;
         mem->map_range = size;
         *ppData = (uint8_t *)mem->ww.ptr + offset;
         simple_mtx_unlock(&dev->ww_memories.lock);
         return VK_SUCCESS;
      }
   }
#endif

   /* Bound a placed mapping by the memory object, not the BO: the BO cache
    * may have handed us one up to twice as large, and the application has
    * reserved only mem->vk.size at this address.
    *
    * An exported allocation and its imports into this device are distinct
    * memory objects over one agx_bo. Each maps, unmaps, frees and reserves
    * independently, so each gets a mapping of its own rather than the BO's
    * shared one, which unmapping any of them would otherwise tear down
    * under the others. A BO only one memory object can reach keeps the
    * cached mapping. */
   if (mem->bo->flags & (AGX_BO_SHARED | AGX_BO_SHAREABLE)) {
      mem->map = agx_bo_map_owned(mem->bo, fixed_addr, mem->vk.size,
                                  &mem->map_size);
      mem->map_owned = mem->map != NULL;
   }
   if (!mem->map_owned)
      mem->map = agx_bo_map_placed(mem->bo, fixed_addr, mem->vk.size);
   if (mem->map == NULL) {
      *ppData = NULL;
      return vk_errorf(dev, VK_ERROR_MEMORY_MAP_FAILED,
                       "failed to map memory BO handle %u",
                       mem->bo->uapi_handle);
   }

#ifdef _WIN32
   /* Once mapped directly (e.g. via placed map or non-WW range), permanently
    * disable write-watch and release any retained shadow so later remaps stay
    * on the direct path rather than reusing a stale shadow buffer. */
   if (mem->ww.eligible || mem->ww.ptr) {
      simple_mtx_lock(&dev->ww_memories.lock);
      hk_ww_disable(&mem->ww, &hk_win32_ww_ops, NULL);
      simple_mtx_unlock(&dev->ww_memories.lock);
   }
#endif

   assert(!fixed_addr || mem->map == fixed_addr);
   mem->map_offset = offset;
   mem->map_range = size;
   p_atomic_set(&mem->cover_mapped, true);
   *ppData = mem->map + offset;

   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_UnmapMemory2KHR(VkDevice device,
                   const VkMemoryUnmapInfoKHR *pMemoryUnmapInfo)
{
   VK_FROM_HANDLE(hk_device_memory, mem, pMemoryUnmapInfo->memory);

   if (mem == NULL)
      return VK_SUCCESS;

#ifdef _WIN32
   if (mem->ww.active) {
      VK_FROM_HANDLE(hk_device, win_dev, device);
      if (pMemoryUnmapInfo->flags & VK_MEMORY_UNMAP_RESERVE_BIT_EXT) {
         return vk_errorf(win_dev, VK_ERROR_FEATURE_NOT_PRESENT,
                          "VK_MEMORY_UNMAP_RESERVE_BIT_EXT unsupported");
      }
      simple_mtx_lock(&win_dev->ww_memories.lock);
      if (mem->ww.active) {
         /* hk_ww_end_map() -> hk_ww_flush() emits util_post_flush_fence()
          * before mark_dirty(), bo_munmap(), and unlocking ww_memories.lock. */
         (void)hk_ww_end_map(&mem->ww, &hk_win32_ww_ops, mem->bo,
                             win_dev->ww_memories.addrs,
                             win_dev->ww_memories.addrs ? 16384u : 0u,
                             mem->bo ? mem->bo->size : 0);
         if (mem->ww_in_list) {
            list_del(&mem->ww_link);
            mem->ww_in_list = false;
            p_atomic_dec(&win_dev->ww_memories.active_count);
         }
         if (mem->bo != NULL && mem->bo->_map != NULL) {
            win_dev->dev.ops.bo_munmap(&win_dev->dev, mem->bo);
            mem->bo->_map = NULL;
            mem->bo->_map_size = 0;
         }
         hk_bo_update_ww_flags(win_dev, mem, false, false);
         mem->map = NULL;
         mem->map_offset = 0;
         mem->map_range = 0;
      }
      simple_mtx_unlock(&win_dev->ww_memories.lock);
      p_atomic_set(&mem->cover_mapped, false);
      return VK_SUCCESS;
   }

   /* Drain this core's WC store buffer and record the unmapped range for a
    * one-shot UMA shadow sync before releasing the host mapping (once _map is
    * NULL, ambient cached_mappable_wc/wb no longer includes this BO). */
   util_post_flush_fence();
   if (mem->bo != NULL && mem->map_range > 0 &&
       mem->map_offset < mem->bo->size &&
       mem->map_range <= mem->bo->size - mem->map_offset &&
       !(mem->bo->flags & (AGX_BO_READONLY | AGX_BO_EXEC | AGX_BO_NO_CPU_MAP))) {
      VK_FROM_HANDLE(hk_device, win_dev, device);
      if (mem->bo->flags & AGX_BO_WRITEBACK) {
         (void)agx_bo_sync_for_device(mem->bo, (size_t)mem->map_offset,
                                      (size_t)mem->map_range);
         agx_d3dkmt_bo_flush_cpu_producer(&win_dev->dev, mem->bo);
      }
      agx_bo_mark_cpu_written(mem->bo, mem->map_offset, mem->map_range);
   }
   mem->map_offset = 0;
   mem->map_range = 0;
#endif

   p_atomic_set(&mem->cover_mapped, false);
   if (mem->map_owned) {
      if (pMemoryUnmapInfo->flags & VK_MEMORY_UNMAP_RESERVE_BIT_EXT) {
         VK_FROM_HANDLE(hk_device, dev, device);

#ifndef _WIN32
         /* Exactly this object's mapping, as below. */
         void *err = mmap(mem->map, mem->map_size, PROT_NONE,
                          MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0);
         if (err == MAP_FAILED) {
            return vk_errorf(dev, VK_ERROR_MEMORY_MAP_FAILED,
                             "Failed to map over original mapping");
         }
#else
         /* VK_EXT_map_memory_placed is not advertised on Windows. */
         return vk_errorf(dev, VK_ERROR_FEATURE_NOT_PRESENT,
                          "VK_MEMORY_UNMAP_RESERVE_BIT_EXT unsupported");
#endif
      } else {
         agx_bo_unmap_owned(mem->bo, mem->map, mem->map_size);
      }
      mem->map = NULL;
      mem->map_size = 0;
      mem->map_owned = false;
      return VK_SUCCESS;
   }

   /* Imported host memory stays mapped where the application put it
    * (VUID-VkMemoryUnmapInfo-flags-09579 excludes reserving it). */
   if (mem->bo->flags & AGX_BO_HOST_PTR) {
      mem->map = NULL;
      return VK_SUCCESS;
   }

   if (pMemoryUnmapInfo->flags & VK_MEMORY_UNMAP_RESERVE_BIT_EXT) {
      VK_FROM_HANDLE(hk_device, dev, device);

#ifndef _WIN32
      /* Reserve exactly what was mapped. A placed map covers the
       * VkDeviceMemory's allocationSize, not the cached BO's size, and
       * PROT_NONE'ing the difference lands on address space the application
       * reserved for itself -- the guard pages dEQP-VK.memory.map_placed.*
       * fills and reads back. */
      if (mem->bo->_map) {
         void *err = mmap(mem->bo->_map, agx_bo_map_size(mem->bo), PROT_NONE,
                          MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0);
         if (err == MAP_FAILED) {
            return vk_errorf(dev, VK_ERROR_MEMORY_MAP_FAILED,
                             "Failed to map over original mapping");
         }
         mem->bo->_map = NULL;
         mem->bo->_map_size = 0;
      }
#else
      /* VK_EXT_map_memory_placed is not advertised on Windows. */
      return vk_errorf(dev, VK_ERROR_FEATURE_NOT_PRESENT,
                       "VK_MEMORY_UNMAP_RESERVE_BIT_EXT unsupported");
#endif
   } else {
      if (mem->bo->_map) {
         /* The backend's unmap: munmap(2) on Linux, Unlock2 on D3DKMT. */
         VK_FROM_HANDLE(hk_device, dev, device);
         dev->dev.ops.bo_munmap(&dev->dev, mem->bo);
         mem->bo->_map = NULL;
         mem->bo->_map_size = 0;
      }
   }

   mem->map = NULL;

   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_FlushMappedMemoryRanges(VkDevice device, uint32_t memoryRangeCount,
                           const VkMappedMemoryRange *pMemoryRanges)
{
#ifdef _WIN32
   VK_FROM_HANDLE(hk_device, dev, device);
   bool had_wc = false;
   for (uint32_t i = 0; i < memoryRangeCount; i++) {
      VK_FROM_HANDLE(hk_device_memory, mem, pMemoryRanges[i].memory);
      if (!mem || !mem->bo)
         continue;
      if (mem->bo->flags & AGX_BO_WRITEBACK) {
         const VkDeviceSize offset = pMemoryRanges[i].offset;
         const VkDeviceSize size =
            pMemoryRanges[i].size == VK_WHOLE_SIZE
               ? (offset < mem->bo->size ? mem->bo->size - offset : 0)
               : pMemoryRanges[i].size;
         if (size > 0)
            agx_bo_sync_for_device(mem->bo, (size_t)offset, (size_t)size);
         /* Bump generation AFTER cache clean completes so a concurrent submit
          * on another thread cannot commit this flush before the clean lands. */
         agx_d3dkmt_bo_flush_cpu_producer(&dev->dev, mem->bo);
      } else if (mem->ww.active) {
         /* hk_ww_flush() emits util_post_flush_fence() before mark_dirty()
          * while holding dev->ww_memories.lock. */
         simple_mtx_lock(&dev->ww_memories.lock);
         if (mem->ww.active)
            (void)hk_flush_ww_memory_locked(dev, mem);
         simple_mtx_unlock(&dev->ww_memories.lock);
      } else {
         had_wc = true;
      }
   }
   if (had_wc)
      util_post_flush_fence();
#else
   if (!util_has_cache_ops() || !memoryRangeCount || !pMemoryRanges)
      return VK_SUCCESS;

   bool flushed = false;
   for (uint32_t i = 0; i < memoryRangeCount; i++) {
      const VkMappedMemoryRange *range = &pMemoryRanges[i];
      VK_FROM_HANDLE(hk_device_memory, mem, range->memory);
      if (!mem || !mem->bo || !mem->map)
         continue;

      /* Evict CPU-cached (AGX_BO_WRITEBACK or writable userptr) lines from
       * CPU L2 (dc civac) so subsequent GPU reads do not stall snooping CPU L2.
       * Never issue dc civac on read-only host mappings (requires write perm). */
      const bool cpu_cached =
         (mem->bo->flags & AGX_BO_WRITEBACK) ||
         ((mem->bo->flags & AGX_BO_HOST_PTR) &&
          !(mem->bo->flags & AGX_BO_READONLY));
      if (!cpu_cached)
         continue;

      const uint64_t map_limit =
         MIN2((uint64_t)mem->vk.size,
              (uint64_t)(mem->map_owned ? mem->map_size
                                        : agx_bo_map_size(mem->bo)));
      if (range->offset >= map_limit)
         continue;

      const uint64_t avail = map_limit - range->offset;
      const uint64_t size =
         range->size == VK_WHOLE_SIZE ? avail : MIN2(range->size, avail);
      if (!size || size > SIZE_MAX)
         continue;

      util_flush_inval_range_no_fence((uint8_t *)mem->map + range->offset,
                                      (size_t)size);
      flushed = true;
   }

   if (flushed) {
      util_post_flush_fence();
      hk_desc_clear_unfence_flush();
   }
#endif
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_InvalidateMappedMemoryRanges(VkDevice device, uint32_t memoryRangeCount,
                                const VkMappedMemoryRange *pMemoryRanges)
{
#ifdef _WIN32
   for (uint32_t i = 0; i < memoryRangeCount; i++) {
      VK_FROM_HANDLE(hk_device_memory, mem, pMemoryRanges[i].memory);
      if (!mem || !mem->bo || !(mem->bo->flags & AGX_BO_WRITEBACK))
         continue;
      const VkDeviceSize offset = pMemoryRanges[i].offset;
      const VkDeviceSize size =
         pMemoryRanges[i].size == VK_WHOLE_SIZE
            ? (offset < mem->bo->size ? mem->bo->size - offset : 0)
            : pMemoryRanges[i].size;
      if (size > 0)
         agx_bo_sync_for_device(mem->bo, (size_t)offset, (size_t)size);
   }
#endif
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
hk_GetDeviceMemoryCommitment(VkDevice device, VkDeviceMemory _mem,
                             VkDeviceSize *pCommittedMemoryInBytes)
{
   VK_FROM_HANDLE(hk_device_memory, mem, _mem);

   *pCommittedMemoryInBytes = mem->bo->size;
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_GetMemoryFdKHR(VkDevice device, const VkMemoryGetFdInfoKHR *pGetFdInfo,
                  int *pFD)
{
   VK_FROM_HANDLE(hk_device, dev, device);
   VK_FROM_HANDLE(hk_device_memory, memory, pGetFdInfo->memory);

   switch (pGetFdInfo->handleType) {
   case VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT:
   case VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT:
      *pFD = agx_bo_export(&dev->dev, memory->bo);
      if (*pFD < 0)
         return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
      return VK_SUCCESS;
   default:
      assert(!"unsupported handle type");
      return vk_errorf(dev, VK_ERROR_FEATURE_NOT_PRESENT,
                       "vkGetMemoryFdKHR: unsupported handle type 0x%x",
                       pGetFdInfo->handleType);
   }
}

#ifdef _WIN32
VKAPI_ATTR VkResult VKAPI_CALL
hk_GetMemoryWin32HandleKHR(
   VkDevice device,
   const VkMemoryGetWin32HandleInfoKHR *pGetWin32HandleInfo, HANDLE *pHandle)
{
   VK_FROM_HANDLE(hk_device, dev, device);
   VK_FROM_HANDLE(hk_device_memory, memory,
                  pGetWin32HandleInfo->memory);
   const enum agx_d3dkmt_external_memory_type external_type =
      hk_d3dkmt_external_type(pGetWin32HandleInfo->handleType);

   if (external_type == AGX_D3DKMT_EXTERNAL_MEMORY_NONE || memory == NULL ||
       !(memory->vk.export_handle_types &
         pGetWin32HandleInfo->handleType)) {
      return vk_error(dev, VK_ERROR_INVALID_EXTERNAL_HANDLE);
   }

   uintptr_t handle = 0;
   if (agx_d3dkmt_bo_export_external(&dev->dev, memory->bo, external_type,
                                     &handle) != 0) {
      return vk_error(dev, VK_ERROR_INVALID_EXTERNAL_HANDLE);
   }

   *pHandle = (HANDLE)handle;
   return VK_SUCCESS;
}
#endif

VKAPI_ATTR uint64_t VKAPI_CALL
hk_GetDeviceMemoryOpaqueCaptureAddress(
   UNUSED VkDevice device,
   const VkDeviceMemoryOpaqueCaptureAddressInfo *pInfo)
{
   VK_FROM_HANDLE(hk_device_memory, memory, pInfo->memory);

   return hk_device_memory_addr(memory);
}

/* A write recorded before an input alias is created, or through an alias
 * destroyed before submission, still matters. Keep the union on the backing
 * allocation. Half-open intervals may touch without aliasing. */
struct hk_cover_write {
   uint64_t lo, hi;
   enum hk_cover_write_cause cause;
   struct hk_cover_copy_note copy;
};

/* First interval ending at or after lo. */
static unsigned
hk_cover_lower_bound(const struct hk_cover_write *ranges, unsigned count,
                     uint64_t lo)
{
   unsigned first = 0;
   while (first < count) {
      unsigned mid = first + (count - first) / 2;
      if (ranges[mid].hi < lo)
         first = mid + 1;
      else
         count = mid;
   }
   return first;
}

/* Notes need the first cause for each byte. Keep existing intervals and
 * insert only uncovered gaps, even when one write bridges several causes.
 * The normal path below still coalesces the entire union. */
static void
hk_cover_note_gaps(struct hk_device_memory *mem, uint64_t lo, uint64_t hi,
                   enum hk_cover_write_cause cause, struct hk_cover_copy_note copy)
{
   struct util_dynarray *writes = &mem->cover_writes;
   struct hk_cover_write *ranges = writes->data;
   unsigned count = util_dynarray_num_elements(writes, struct hk_cover_write);
   unsigned i = hk_cover_lower_bound(ranges, count, lo + 1);
   while (lo < hi) {
      if (i < count && ranges[i].lo <= lo) {
         lo = ranges[i++].hi;
         continue;
      }
      const uint64_t end = i < count ? MIN2(hi, ranges[i].lo) : hi;
      if (!util_dynarray_resize(writes, struct hk_cover_write, count + 1)) {
         hk_cover_note_write(mem, HK_COVER_WRITE_OOM);
         return;
      }
      ranges = writes->data;
      memmove(ranges + i + 1, ranges + i, (count - i) * sizeof(*ranges));
      ranges[i++] = (struct hk_cover_write){lo, end, cause, copy};
      count++;
      lo = end;
   }
}

static const char *
hk_cover_write_miss(const struct hk_device_memory *mem,
                    enum hk_cover_write_cause cause)
{
   if (cause == HK_COVER_WRITE_USAGE)
      return "usage";
   if (cause == HK_COVER_WRITE_IMAGE)
      return "image_alias";
   if (likely(!mem->cover_notes))
      return "gpu_written";

   switch (cause) {
   case HK_COVER_WRITE_BIND: return "gpu_written(bind)";
   case HK_COVER_WRITE_SPARSE: return "gpu_written(sparse)";
   case HK_COVER_WRITE_COPY: return "gpu_written(copy)";
   case HK_COVER_WRITE_FILL: return "gpu_written(fill)";
   case HK_COVER_WRITE_UPDATE: return "gpu_written(update)";
   case HK_COVER_WRITE_MARKER: return "gpu_written(marker)";
   case HK_COVER_WRITE_QUERY: return "gpu_written(query)";
   case HK_COVER_WRITE_STORAGE: return "gpu_written(storage)";
   case HK_COVER_WRITE_XFB: return "gpu_written(xfb)";
   case HK_COVER_WRITE_BDA: return "gpu_written(bda)";
   case HK_COVER_WRITE_OOM: return "gpu_written(oom)";
   default: return "gpu_written";
   }
}

/* Once the device has physical writes, hk_cover_input_miss() rejects all memory
 * that an application can have an address of (cover_bda), and neither is ever
 * cleared. Notes for such memory then change no proof, only what the frame
 * anatomy says. Many threads write descriptors, so spare them the locks. */
static inline bool
hk_cover_addressable_rejected(const struct hk_device *dev)
{
   return p_atomic_read(&dev->cover_physical_writes) && !dev->cover_notes;
}

void
hk_cover_note_range(struct hk_device_memory *mem, uint64_t offset,
                    uint64_t size, enum hk_cover_write_cause cause)
{
   hk_cover_note_range_ex(mem, offset, size, cause, (struct hk_cover_copy_note){0});
}

void
hk_cover_note_range_ex(struct hk_device_memory *mem, uint64_t offset,
                       uint64_t size, enum hk_cover_write_cause cause,
                       struct hk_cover_copy_note copy)
{
   if (p_atomic_read(&mem->cover_gpu_written))
      return;
   if (p_atomic_read(&mem->cover_bda) && !mem->cover_notes) {
      const struct hk_device *dev = (const struct hk_device *)mem->vk.base.device;
      if (dev && hk_cover_addressable_rejected(dev))
         return;
   }
   if (!size || offset >= mem->vk.size || size > mem->vk.size - offset) {
      hk_cover_note_write(mem, cause);
      return;
   }

   simple_mtx_lock(&mem->shader_reach.lock);
   /* The proof belongs to one upload, even if a later draw binds only a
    * subrange. A conflicting write may race publication of a pending copy. */
   for (struct hk_cover_shadow *s = mem->cover_shadows; s; s = s->next) {
      if (s->offset < offset + size && offset < s->offset + s->size)
         s->invalid = true;
   }
   if (unlikely(mem->cover_notes)) {
      hk_cover_note_gaps(mem, offset, offset + size, cause, copy);
      simple_mtx_unlock(&mem->shader_reach.lock);
      return;
   }
   struct util_dynarray *writes = &mem->cover_writes;
   struct hk_cover_write *ranges = writes->data;
   unsigned count = util_dynarray_num_elements(writes, struct hk_cover_write);
   unsigned first = hk_cover_lower_bound(ranges, count, offset);
   unsigned end = first;
   uint64_t hi = offset + size;
   while (end < count && ranges[end].lo <= hi) {
      offset = MIN2(offset, ranges[end].lo);
      hi = MAX2(hi, ranges[end].hi);
      if (ranges[end].cause == HK_COVER_WRITE_USAGE)
         cause = HK_COVER_WRITE_USAGE;
      end++;
   }
   if (end != first + 1) {
      unsigned n = count - (end - first) + 1;
      if (!util_dynarray_resize(writes, struct hk_cover_write, n)) {
         hk_cover_note_write(mem, HK_COVER_WRITE_OOM);
         simple_mtx_unlock(&mem->shader_reach.lock);
         return;
      }
      ranges = writes->data;
      memmove(ranges + first + 1, ranges + end, (count - end) * sizeof(*ranges));
   }
   ranges[first] = (struct hk_cover_write){offset, hi, cause, {0}};
   simple_mtx_unlock(&mem->shader_reach.lock);
}

struct hk_cover_copy_note
hk_cover_copy_detail(struct hk_device_memory *mem, uint64_t offset, uint64_t size)
{
   struct hk_cover_copy_note note = {0};
   if (!mem || !mem->cover_notes)
      return note;
   simple_mtx_lock(&mem->shader_reach.lock);
   const struct util_dynarray *writes = &mem->cover_writes;
   const struct hk_cover_write *ranges = writes->data;
   unsigned count = util_dynarray_num_elements(writes, struct hk_cover_write);
   unsigned i = hk_cover_lower_bound(ranges, count, offset + 1);
   if (i < count && ranges[i].lo < offset + size)
      note = ranges[i].copy;
   simple_mtx_unlock(&mem->shader_reach.lock);
   return note;
}

const char *
hk_cover_range_miss(struct hk_device_memory *mem, uint64_t offset, uint64_t size)
{
   const uint8_t cause = p_atomic_read(&mem->cover_gpu_written);
   if (cause)
      return hk_cover_write_miss(mem, cause);
   const char *miss = NULL;
   simple_mtx_lock(&mem->shader_reach.lock);
   const struct util_dynarray *writes = &mem->cover_writes;
   const struct hk_cover_write *ranges = writes->data;
   unsigned count = util_dynarray_num_elements(writes, struct hk_cover_write);
   unsigned i = hk_cover_lower_bound(ranges, count, offset + 1);
   if (i < count && ranges[i].lo < offset + size)
      miss = hk_cover_write_miss(mem, ranges[i].cause);
   simple_mtx_unlock(&mem->shader_reach.lock);
   return miss;
}

/* Resolve writable device-address ranges while the allocation is pinned by
 * dev->image_va_binds_lock. Live sparse buffer VAs are checked after releasing
 * that lock (every memory bound to a sparse buffer is already marked
 * HK_COVER_WRITE_SPARSE in hk_QueueBindSparse()). Only unresolved or
 * out-of-bounds addresses escalate to the device-wide physical-write veto. */
void
hk_cover_address_write_ex(struct hk_device *dev, uint64_t addr, uint64_t size,
                          bool tail, bool require_mmap_independent,
                          enum hk_cover_phys_cause cause)
{
   if (!addr || (!tail && !size))
      return;

   if (!dev->dev.ops.bo_mmap_independent) {
      if (!require_mmap_independent)
         hk_cover_note_physical_write(dev, cause);
      return;
   }

   if (hk_cover_addressable_rejected(dev))
      return;

   bool found = false;
   bool overflow = false;
   simple_mtx_lock(&dev->image_va_binds_lock);
   struct rb_node *node =
      rb_tree_search(&dev->cover_inputs, &addr, hk_cover_input_compare);
   if (node) {
      struct hk_device_memory *mem =
         rb_node_data(struct hk_device_memory, node, cover_node);
      const uint64_t off = addr - hk_device_memory_addr(mem);
      const uint64_t avail = mem->cover_size - off;
      uint64_t write_size;
      if (tail || size == VK_WHOLE_SIZE) {
         write_size = avail;
      } else if (size <= avail) {
         write_size = size;
      } else {
         write_size = avail;
         overflow = true;
      }
      hk_cover_note_range(mem, off, write_size, HK_COVER_WRITE_BDA);
      found = true;
   }
   simple_mtx_unlock(&dev->image_va_binds_lock);

   if (overflow) {
      hk_cover_note_physical_write(dev, cause);
      return;
   }
   if (found)
      return;

   if (hk_sparse_address_covers(dev, addr, size, tail))
      return;

   hk_cover_note_physical_write(dev, cause);
}

void
hk_cover_address_write(struct hk_device *dev, uint64_t addr, uint64_t size)
{
   hk_cover_address_write_ex(dev, addr, size, false, true, HK_COVER_PHYS_DESC);
}

/* A buffer or a storage image is bound to bytes [lo, hi) of the memory's BO:
 * a shader can write them from now on (struct hk_memory_shader_reach).
 * other_address: the binding has a GPU address of its own. */
void
hk_device_memory_note_binding(struct hk_device_memory *mem, uint64_t lo,
                              uint64_t hi, bool other_address)
{
   struct hk_memory_shader_reach *r = &mem->shader_reach;

   simple_mtx_lock(&r->lock);
   if (other_address)
      r->other_address = true;
   if (!r->all && lo < hi) {
      /* The kept ranges neither overlap nor touch, so the ones the new range
       * takes in are found in one pass. */
      unsigned kept = 0;
      for (unsigned i = 0; i < r->count; ++i) {
         if (r->ranges[i].lo <= hi && lo <= r->ranges[i].hi) {
            lo = MIN2(lo, r->ranges[i].lo);
            hi = MAX2(hi, r->ranges[i].hi);
         } else {
            r->ranges[kept++] = r->ranges[i];
         }
      }
      if (kept == HK_MEMORY_SHADER_RANGES) {
         r->all = true;
      } else {
         r->ranges[kept].lo = lo;
         r->ranges[kept].hi = hi;
         kept++;
      }
      r->count = kept;
   }
   simple_mtx_unlock(&r->lock);
}

/* Whether the writes command buffers record by GPU address are all the GPU
 * writes bytes [lo, hi) of the memory's BO can get: false when the bytes are
 * mapped at a second address or outside this device, and, with `shaders`,
 * when a shader whose bindings are not known could write them. Only what is
 * bound when this is asked counts, so it is asked when the work is
 * submitted. */
bool
hk_device_memory_writes_are_recorded(struct hk_device_memory *mem,
                                     uint64_t lo, uint64_t hi, bool shaders)
{
   struct hk_memory_shader_reach *r = &mem->shader_reach;

   if (p_atomic_read(&mem->has_sparse_binding))
      return false;

   if ((mem->bo->flags & (AGX_BO_SHARED | AGX_BO_SHAREABLE | AGX_BO_HOST_PTR)) ||
       mem->vk.import_handle_type || mem->vk.export_handle_types ||
       mem->vk.host_ptr || mem->alias_import || mem->host_alias_tracked ||
       mem->alias_fd)
      return false;

   bool recorded = true;
   simple_mtx_lock(&r->lock);
   if (r->other_address) {
      recorded = false;
   } else if (shaders) {
      recorded = !r->all;
      for (unsigned i = 0; i < r->count && recorded; ++i)
         recorded = !(r->ranges[i].lo < hi && lo < r->ranges[i].hi);
   }
   simple_mtx_unlock(&r->lock);
   return recorded;
}

void
hk_device_memory_init_linear_alias(struct hk_device_memory *mem)
{
   list_inithead(&mem->linear_alias_buffers);
   list_inithead(&mem->linear_alias_images);
}

static bool
hk_device_memory_is_external_for_linear_alias(const struct hk_device_memory *mem)
{
   if (!mem)
      return true;
   if (mem->vk.import_handle_type || mem->vk.export_handle_types ||
       mem->vk.host_ptr || mem->alias_fd || mem->alias_import ||
       mem->host_alias_tracked)
      return true;
   if (mem->bo &&
       (mem->bo->flags & (AGX_BO_SHARED | AGX_BO_SHAREABLE | AGX_BO_HOST_PTR)))
      return true;
   return false;
}

void
hk_device_memory_note_buffer_bind(struct hk_device *dev,
                                  struct hk_device_memory *mem,
                                  struct hk_buffer *buffer)
{
   if (!dev || !mem || !buffer)
      return;

   bool should_patch = false;
   simple_mtx_lock(&dev->linear_alias_lock);
   if (buffer->linear_alias_mem != mem) {
      if (buffer->linear_alias_mem) {
         struct hk_device_memory *old = buffer->linear_alias_mem;
         list_del(&buffer->linear_alias_link);
         buffer->linear_alias_mem = NULL;
         if (p_atomic_dec_return(&old->bound_buffers) == 0 &&
             old->linear_image_buffer_aliased) {
            old->linear_image_buffer_aliased = false;
            p_atomic_dec(&dev->live_linear_image_buffer_aliases);
         }
      }
      buffer->linear_alias_mem = mem;
      if (!mem->linear_alias_buffers.next)
         list_inithead(&mem->linear_alias_buffers);
      list_addtail(&buffer->linear_alias_link, &mem->linear_alias_buffers);
      p_atomic_inc(&mem->bound_buffers);
      if (!mem->linear_image_buffer_aliased &&
          p_atomic_read(&mem->bound_linear_shader_images) > 0) {
         mem->linear_image_buffer_aliased = true;
         if (p_atomic_inc_return(&dev->live_linear_image_buffer_aliases) == 1)
            should_patch = true;
      }
   }
   simple_mtx_unlock(&dev->linear_alias_lock);

   if (should_patch && dev->host_alias.dynamic)
      hk_device_patch_linear_image_sites(dev);
}

void
hk_device_memory_note_buffer_destroy(struct hk_device *dev,
                                     struct hk_buffer *buffer)
{
   if (!dev || !buffer || !p_atomic_read(&buffer->linear_alias_mem))
      return;

   simple_mtx_lock(&dev->linear_alias_lock);
   struct hk_device_memory *mem = buffer->linear_alias_mem;
   if (mem) {
      list_del(&buffer->linear_alias_link);
      buffer->linear_alias_mem = NULL;
      if (p_atomic_dec_return(&mem->bound_buffers) == 0 &&
          mem->linear_image_buffer_aliased) {
         mem->linear_image_buffer_aliased = false;
         p_atomic_dec(&dev->live_linear_image_buffer_aliases);
      }
   }
   simple_mtx_unlock(&dev->linear_alias_lock);
}

void
hk_device_memory_note_sparse_buffer_bind(struct hk_device *dev,
                                         struct hk_device_memory *mem)
{
   if (!dev || !mem)
      return;

   bool should_patch = false;
   simple_mtx_lock(&dev->linear_alias_lock);
   if (!mem->sparse_buffer_bound) {
      mem->sparse_buffer_bound = true;
      p_atomic_inc(&mem->bound_buffers);
      if (!mem->linear_image_buffer_aliased &&
          p_atomic_read(&mem->bound_linear_shader_images) > 0) {
         mem->linear_image_buffer_aliased = true;
         if (p_atomic_inc_return(&dev->live_linear_image_buffer_aliases) == 1)
            should_patch = true;
      }
   }
   simple_mtx_unlock(&dev->linear_alias_lock);

   if (should_patch && dev->host_alias.dynamic)
      hk_device_patch_linear_image_sites(dev);
}

void
hk_device_memory_note_linear_image_create(struct hk_device *dev,
                                          struct hk_image *image,
                                          bool conservative_untracked)
{
   if (!dev || !image)
      return;
   image->is_linear_shader_image = true;
   p_atomic_set(&dev->had_linear_shader_image, 1);
   if (!conservative_untracked)
      return;

   bool should_patch = false;
   simple_mtx_lock(&dev->linear_alias_lock);
   if (!image->linear_alias_untracked) {
      image->linear_alias_untracked = true;
      if (p_atomic_inc_return(&dev->live_linear_image_buffer_aliases) == 1)
         should_patch = true;
   }
   simple_mtx_unlock(&dev->linear_alias_lock);

   if (should_patch && dev->host_alias.dynamic)
      hk_device_patch_linear_image_sites(dev);
}

static void
hk_linear_image_detach_slot_locked(struct hk_device *dev,
                                   struct hk_image *image, uint8_t slot)
{
   struct hk_device_memory *mem = image->linear_alias_mems[slot];
   if (!mem)
      return;
   list_del(&image->linear_alias_nodes[slot].link);
   image->linear_alias_mems[slot] = NULL;
   if (p_atomic_dec_return(&mem->bound_linear_shader_images) == 0 &&
       mem->linear_image_buffer_aliased) {
      mem->linear_image_buffer_aliased = false;
      p_atomic_dec(&dev->live_linear_image_buffer_aliases);
   }
}

void
hk_device_memory_note_linear_image_bind(struct hk_device *dev,
                                        struct hk_device_memory *mem,
                                        struct hk_image *image, uint8_t slot)
{
   if (!dev || !image || !image->is_linear_shader_image ||
       slot >= ARRAY_SIZE(image->linear_alias_mems))
      return;

   bool should_patch = false;
   simple_mtx_lock(&dev->linear_alias_lock);
   if (image->linear_alias_untracked) {
      simple_mtx_unlock(&dev->linear_alias_lock);
      return;
   }

   if (hk_device_memory_is_external_for_linear_alias(mem)) {
      /* External, imported, exportable, host-ptr, or untracked memory could be
       * aliased by a buffer in another import/process: promote conservatively. */
      for (uint8_t s = 0; s < ARRAY_SIZE(image->linear_alias_mems); ++s)
         hk_linear_image_detach_slot_locked(dev, image, s);
      image->linear_alias_untracked = true;
      if (p_atomic_inc_return(&dev->live_linear_image_buffer_aliases) == 1)
         should_patch = true;
   } else if (image->linear_alias_mems[slot] != mem) {
      hk_linear_image_detach_slot_locked(dev, image, slot);
      image->linear_alias_mems[slot] = mem;
      image->linear_alias_nodes[slot].image = image;
      image->linear_alias_nodes[slot].slot = slot;
      if (!mem->linear_alias_images.next)
         list_inithead(&mem->linear_alias_images);
      list_addtail(&image->linear_alias_nodes[slot].link,
                   &mem->linear_alias_images);
      p_atomic_inc(&mem->bound_linear_shader_images);
      if (!mem->linear_image_buffer_aliased &&
          p_atomic_read(&mem->bound_buffers) > 0) {
         mem->linear_image_buffer_aliased = true;
         if (p_atomic_inc_return(&dev->live_linear_image_buffer_aliases) == 1)
            should_patch = true;
      }
   }
   simple_mtx_unlock(&dev->linear_alias_lock);

   if (should_patch && dev->host_alias.dynamic)
      hk_device_patch_linear_image_sites(dev);
}

void
hk_device_memory_note_linear_image_destroy(struct hk_device *dev,
                                           struct hk_image *image)
{
   if (!dev || !image || !image->is_linear_shader_image)
      return;

   simple_mtx_lock(&dev->linear_alias_lock);
   if (image->linear_alias_untracked) {
      image->linear_alias_untracked = false;
      p_atomic_dec(&dev->live_linear_image_buffer_aliases);
   }
   for (uint8_t s = 0; s < ARRAY_SIZE(image->linear_alias_mems); ++s)
      hk_linear_image_detach_slot_locked(dev, image, s);
   image->is_linear_shader_image = false;
   simple_mtx_unlock(&dev->linear_alias_lock);
}

void
hk_device_memory_note_free_linear_alias(struct hk_device *dev,
                                        struct hk_device_memory *mem)
{
   if (!dev || !mem)
      return;
   if (p_atomic_read(&mem->bound_buffers) == 0 &&
       p_atomic_read(&mem->bound_linear_shader_images) == 0 &&
       !mem->linear_image_buffer_aliased)
      return;

   simple_mtx_lock(&dev->linear_alias_lock);
   if (mem->linear_alias_buffers.next) {
      list_for_each_entry_safe(struct hk_buffer, buf,
                               &mem->linear_alias_buffers, linear_alias_link) {
         list_del(&buf->linear_alias_link);
         buf->linear_alias_mem = NULL;
      }
   }
   if (mem->linear_alias_images.next) {
      list_for_each_entry_safe(struct hk_linear_alias_image_node, node,
                               &mem->linear_alias_images, link) {
         list_del(&node->link);
         node->image->linear_alias_mems[node->slot] = NULL;
      }
   }
   p_atomic_set(&mem->bound_buffers, 0);
   p_atomic_set(&mem->bound_linear_shader_images, 0);
   mem->sparse_buffer_bound = false;
   if (mem->linear_image_buffer_aliased) {
      mem->linear_image_buffer_aliased = false;
      p_atomic_dec(&dev->live_linear_image_buffer_aliases);
   }
   simple_mtx_unlock(&dev->linear_alias_lock);
}

static inline uint32_t
hk_qcopy_raw_addr_bloom_bit(uint64_t chunk)
{
   /* 64 KB granule splitmix64 mix -> 16-bit index into 64 Kbit bloom filter. */
   uint64_t x = chunk * UINT64_C(0x9e3779b97f4a7c15);
   x = (x ^ (x >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
   x = (x ^ (x >> 27)) * UINT64_C(0x94d049bb133111eb);
   return (uint32_t)((x ^ (x >> 31)) &
                     (HK_QCOPY_RAW_ADDR_BLOOM_WORDS * 64u - 1u));
}

static bool
hk_qcopy_raw_addr_bloom_range_hit(const struct hk_device *dev, uint64_t lo,
                                  uint64_t hi)
{
   if (hi <= lo)
      return false;
   const uint64_t first = lo >> 16;
   const uint64_t last = (hi - 1u) >> 16;
   /* Cap huge slabs cleanly so a multi-GB allocation never loops endlessly. */
   if (last - first >= HK_QCOPY_RAW_ADDR_BLOOM_WORDS * 64u)
      return true;
   for (uint64_t chunk = first; chunk <= last; ++chunk) {
      const uint32_t bit = hk_qcopy_raw_addr_bloom_bit(chunk);
      const uint64_t word = __atomic_load_n(
         &dev->qcopy_raw_addr_bloom[bit >> 6], __ATOMIC_ACQUIRE);
      if (word & (UINT64_C(1) << (bit & 63u)))
         return true;
   }
   return false;
}

static void
hk_qcopy_dst_watch_remove_locked(struct hk_device *dev, uint64_t lo,
                                 uint64_t hi)
{
   uint32_t count = dev->qcopy_dst_watch_count;
   for (uint32_t i = 0; i < count; ++i) {
      if (dev->qcopy_dst_watch[i].lo == lo &&
          dev->qcopy_dst_watch[i].hi == hi) {
         const uint32_t seq = dev->qcopy_dst_watch_seq;
         __atomic_store_n(&dev->qcopy_dst_watch_seq, seq + 1u,
                          __ATOMIC_RELEASE);
         dev->qcopy_dst_watch[i] = dev->qcopy_dst_watch[count - 1u];
         __atomic_store_n(&dev->qcopy_dst_watch_count, count - 1u,
                          __ATOMIC_RELEASE);
         __atomic_store_n(&dev->qcopy_dst_watch_seq, seq + 2u,
                          __ATOMIC_RELEASE);
         return;
      }
   }
}

void
hk_device_memory_unwatch_qcopy_dst(struct hk_device *dev,
                                   struct hk_device_memory *mem)
{
   if (!dev || !mem || !p_atomic_read_relaxed(&mem->qcopy_dst_watched))
      return;

   simple_mtx_lock(&dev->qcopy_dst_bind_lock);
   if (mem->qcopy_dst_watched) {
      if (mem->cover_size > 0 && mem->bo) {
         const uint64_t lo = hk_device_memory_addr(mem);
         const uint64_t hi = lo + mem->cover_size;
         hk_qcopy_dst_watch_remove_locked(dev, lo, hi);
      }
      __atomic_store_n(&mem->qcopy_dst_watched, false, __ATOMIC_RELEASE);
   }
   simple_mtx_unlock(&dev->qcopy_dst_bind_lock);
}

uint64_t
hk_device_memory_note_qcopy_dst_use(struct hk_device *dev,
                                    struct hk_device_memory *mem)
{
   if (!dev || !mem)
      return 0;

   uint64_t gen = __atomic_load_n(&mem->qcopy_dst_bind_gen, __ATOMIC_ACQUIRE);
   if (likely(gen != 0))
      return gen;

   simple_mtx_lock(&dev->qcopy_dst_bind_lock);
   gen = __atomic_load_n(&mem->qcopy_dst_bind_gen, __ATOMIC_RELAXED);
   if (!gen) {
      __atomic_store_n(&mem->has_qcopy_dst_binding, true, __ATOMIC_SEQ_CST);
      gen = __atomic_add_fetch(&dev->qcopy_dst_bind_gen, 1, __ATOMIC_SEQ_CST);
      __atomic_store_n(&mem->qcopy_dst_bind_gen, gen, __ATOMIC_RELEASE);

      if (!p_atomic_read(&mem->qcopy_gpu_conflict_demoted) &&
          mem->cover_size > 0 && mem->bo) {
         const uint64_t lo = hk_device_memory_addr(mem);
         const uint64_t hi = lo + mem->cover_size;
         const uint32_t seq = dev->qcopy_dst_watch_seq;
         __atomic_store_n(&dev->qcopy_dst_watch_seq, seq + 1u,
                          __ATOMIC_RELEASE);
         if (dev->qcopy_dst_watch_count < HK_QCOPY_DST_WATCH_MAX) {
            dev->qcopy_dst_watch[dev->qcopy_dst_watch_count].lo = lo;
            dev->qcopy_dst_watch[dev->qcopy_dst_watch_count].hi = hi;
            __atomic_store_n(&dev->qcopy_dst_watch_count,
                             dev->qcopy_dst_watch_count + 1u,
                             __ATOMIC_RELEASE);
            __atomic_store_n(&mem->qcopy_dst_watched, true, __ATOMIC_RELEASE);
         } else {
            __atomic_store_n(&dev->qcopy_dst_watch_overflow, true,
                             __ATOMIC_RELEASE);
         }
         __atomic_store_n(&dev->qcopy_dst_watch_seq, seq + 2u,
                          __ATOMIC_RELEASE);

         /* Dekker pair with hk_device_memory_note_qcopy_gpu_bound_addr():
          * publish the watch entry before checking whether a raw-address API
          * already touched this VA window prior to qcopy_dst registration. */
         __atomic_thread_fence(__ATOMIC_SEQ_CST);
         if (hk_qcopy_raw_addr_bloom_range_hit(dev, lo, hi)) {
            if (!p_atomic_xchg(&mem->qcopy_gpu_conflict_demoted, true))
               p_atomic_inc(&dev->qcopy_alias_gen);
            if (mem->qcopy_dst_watched) {
               hk_qcopy_dst_watch_remove_locked(dev, lo, hi);
               __atomic_store_n(&mem->qcopy_dst_watched, false,
                                __ATOMIC_RELEASE);
            }
         }
      }

      /* Dekker pair with hk_device_memory_note_qcopy_bda_queried(): only arm
       * BDA stream-end memory flushes once a BDA-queried slab is actually
       * registered as a host_qcopy destination. */
      __atomic_thread_fence(__ATOMIC_SEQ_CST);
      if (p_atomic_read(&mem->qcopy_bda_queried) &&
          !p_atomic_read(&mem->qcopy_gpu_conflict_demoted) &&
          !p_atomic_read_relaxed(&dev->has_qcopy_dst_bda))
         p_atomic_set(&dev->has_qcopy_dst_bda, true);
   }
   simple_mtx_unlock(&dev->qcopy_dst_bind_lock);
   return gen;
}

void
hk_device_memory_note_qcopy_gpu_bound(struct hk_device *dev,
                                      struct hk_device_memory *mem)
{
   if (!dev || !mem || !dev->host_qcopy_enabled ||
       p_atomic_read_relaxed(&mem->qcopy_gpu_conflict_demoted))
      return;

   if (!p_atomic_xchg(&mem->qcopy_gpu_conflict_demoted, true)) {
      __atomic_thread_fence(__ATOMIC_SEQ_CST);
      if (p_atomic_read(&mem->has_qcopy_dst_binding)) {
         p_atomic_inc(&dev->qcopy_alias_gen);
         if (unlikely(p_atomic_read(&dev->host_qcopy_inflight) > 0) && mem->bo)
            hk_device_wait_host_qcopy_dst_bo(dev, mem->bo);
      }
      if (p_atomic_read_relaxed(&mem->qcopy_dst_watched))
         hk_device_memory_unwatch_qcopy_dst(dev, mem);
   }
}

static bool
hk_qcopy_dst_watch_may_contain(const struct hk_device *dev, uint64_t addr)
{
   if (unlikely(__atomic_load_n(&dev->qcopy_dst_watch_overflow,
                                __ATOMIC_ACQUIRE)))
      return true;
   if (likely(__atomic_load_n(&dev->qcopy_dst_watch_count,
                              __ATOMIC_ACQUIRE) == 0))
      return false;

   for (;;) {
      const uint32_t seq0 =
         __atomic_load_n(&dev->qcopy_dst_watch_seq, __ATOMIC_ACQUIRE);
      if (unlikely(seq0 & 1u))
         continue;
      if (unlikely(__atomic_load_n(&dev->qcopy_dst_watch_overflow,
                                   __ATOMIC_ACQUIRE)))
         return true;
      const uint32_t count =
         __atomic_load_n(&dev->qcopy_dst_watch_count, __ATOMIC_ACQUIRE);
      bool hit = false;
      for (uint32_t i = 0; i < count && i < HK_QCOPY_DST_WATCH_MAX; ++i) {
         const uint64_t lo = dev->qcopy_dst_watch[i].lo;
         const uint64_t hi = dev->qcopy_dst_watch[i].hi;
         if (addr >= lo && addr < hi) {
            hit = true;
            break;
         }
      }
      __atomic_thread_fence(__ATOMIC_ACQUIRE);
      const uint32_t seq1 =
         __atomic_load_n(&dev->qcopy_dst_watch_seq, __ATOMIC_RELAXED);
      if (likely(seq0 == seq1))
         return hit;
   }
}

void
hk_device_memory_note_qcopy_gpu_bound_addr(struct hk_device *dev, uint64_t addr)
{
   if (!dev || !addr || !dev->host_qcopy_enabled)
      return;

   /* Mark the 64 KB VA window in the pre-registration bloom filter first so any
    * future host_qcopy destination registered in this window sees it (Dekker
    * pair with hk_device_memory_note_qcopy_dst_use()). Steady-state calls hit
    * an already-set bit with one ACQUIRE load and zero atomic RMWs. */
   const uint32_t bit = hk_qcopy_raw_addr_bloom_bit(addr >> 16);
   const uint64_t mask = UINT64_C(1) << (bit & 63u);
   uint64_t *slot = &dev->qcopy_raw_addr_bloom[bit >> 6];
   if (unlikely((__atomic_load_n(slot, __ATOMIC_ACQUIRE) & mask) == 0))
      __atomic_fetch_or(slot, mask, __ATOMIC_SEQ_CST);

   if (likely(!hk_qcopy_dst_watch_may_contain(dev, addr)))
      return;

   struct agx_bo *wait_bo = NULL;
   struct hk_device_memory *unwatch_mem = NULL;
   simple_mtx_lock(&dev->image_va_binds_lock);
   struct rb_node *node =
      rb_tree_search(&dev->cover_inputs, &addr, hk_cover_input_compare);
   if (node) {
      struct hk_device_memory *mem =
         rb_node_data(struct hk_device_memory, node, cover_node);
      if (!p_atomic_read_relaxed(&mem->qcopy_gpu_conflict_demoted) &&
          !p_atomic_xchg(&mem->qcopy_gpu_conflict_demoted, true)) {
         __atomic_thread_fence(__ATOMIC_SEQ_CST);
         if (p_atomic_read(&mem->has_qcopy_dst_binding)) {
            p_atomic_inc(&dev->qcopy_alias_gen);
            if (unlikely(p_atomic_read(&dev->host_qcopy_inflight) > 0) &&
                mem->bo) {
               wait_bo = mem->bo;
               agx_bo_reference(wait_bo);
            }
         }
      }
      if (p_atomic_read_relaxed(&mem->qcopy_gpu_conflict_demoted) &&
          p_atomic_read_relaxed(&mem->qcopy_dst_watched)) {
         /* Keep BO alive only if needed; remove watch entry under
          * qcopy_dst_bind_lock (leaf lock, never acquires image_va_binds_lock). */
         unwatch_mem = mem;
         hk_device_memory_unwatch_qcopy_dst(dev, unwatch_mem);
      }
   }
   simple_mtx_unlock(&dev->image_va_binds_lock);

   if (wait_bo) {
      hk_device_wait_host_qcopy_dst_bo(dev, wait_bo);
      agx_bo_unreference(&dev->dev, wait_bo);
   }
}

void
hk_device_memory_note_qcopy_bda_queried(struct hk_device *dev,
                                        struct hk_device_memory *mem)
{
   if (!dev || !mem || !dev->host_qcopy_enabled ||
       p_atomic_read_relaxed(&mem->qcopy_bda_queried))
      return;

   if (!p_atomic_xchg(&mem->qcopy_bda_queried, true)) {
      const uint64_t seq =
         __atomic_add_fetch(&dev->qcopy_bda_seq, 1, __ATOMIC_SEQ_CST);
      __atomic_store_n(&mem->qcopy_bda_query_seq, seq, __ATOMIC_RELEASE);
      __atomic_thread_fence(__ATOMIC_SEQ_CST);
      if (p_atomic_read(&mem->has_qcopy_dst_binding)) {
         if (!p_atomic_read(&mem->qcopy_gpu_conflict_demoted) &&
             !p_atomic_read_relaxed(&dev->has_qcopy_dst_bda))
            p_atomic_set(&dev->has_qcopy_dst_bda, true);
         p_atomic_inc(&dev->qcopy_alias_gen);
         if (unlikely(p_atomic_read(&dev->host_qcopy_inflight) > 0) && mem->bo)
            hk_device_wait_host_qcopy_dst_bo(dev, mem->bo);
      }
   }
}
