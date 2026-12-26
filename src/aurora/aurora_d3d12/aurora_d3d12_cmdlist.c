/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * D3D12 Command Allocators / Command Pools (0040) / Command Recorders (0040),
 * Command Lists (0025..0094), Render Passes (0043/0053), Enhanced Barriers (0094),
 * Deferred UPDATE_AFTER_BIND Descriptors, Exact RTV/DSV/UAV Clears, Subresource
 * Copies/Resolves, Bundles, Indirect Execution, Queries, Predication, Stream Output,
 * Mesh Dispatch, WriteBufferImmediate, Sample Positions, and Present (0003/0051).
 */

#include "aurora_d3d12.h"
#include "hk_cmd_buffer.h"
#include "hk_syncobj.h"
#include "vk_semaphore.h"
#include "vk_drm_syncobj.h"
#include "aurora_d3d12_uav_clear_spv.h"
#include "aurora_d3d12_query_spv.h"

#include <stdlib.h>
#include <string.h>

static inline uint32_t
mip_dim(uint64_t base, uint32_t mip)
{
   if (base == 0)
      return 1u;
   uint64_t v = (mip < 64u) ? (base >> mip) : 0u;
   return v ? (uint32_t)v : 1u;
}

/* =========================================================================
 * Command Allocator / Command Pool Resource & Pool Management
 * ========================================================================= */
static VkCommandPool
ensure_cmd_pool(struct aurora_d3d12_cmdalloc *alloc, enum aurora_d3d12_qclass qc)
{
   if (!alloc || !alloc->dev || !alloc->dev->hk_ready)
      return VK_NULL_HANDLE;
   if (qc >= AURORA_QCLASS_COUNT)
      qc = AURORA_QCLASS_DIRECT;

   AcquireSRWLockExclusive(&alloc->lock);
   if (!alloc->vk_pools[qc]) {
      VkCommandPoolCreateInfo cpci = {
         .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
         .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
         .queueFamilyIndex = alloc->dev->qfam[qc],
      };
      alloc->dev->vkt->CreateCommandPool(alloc->dev->vk_device, &cpci, NULL,
                                         &alloc->vk_pools[qc]);
   }
   VkCommandPool pool = alloc->vk_pools[qc];
   ReleaseSRWLockExclusive(&alloc->lock);
   return pool;
}

static bool
query_retire_timeline_no_flush(struct aurora_d3d12_device *dev,
                               VkSemaphore sem, uint64_t *val_out)
{
   if (!dev || !sem || !val_out)
      return false;
   if (dev->vk_device) {
      struct hk_device *hk_dev = hk_device_from_handle(dev->vk_device);
      struct vk_semaphore *vk_sem = vk_semaphore_from_handle(sem);
      if (hk_dev && vk_sem) {
         struct vk_sync *sync = vk_semaphore_get_active_sync(vk_sem);
         struct vk_drm_syncobj *sobj =
            sync ? vk_sync_as_drm_syncobj(sync) : NULL;
         if (sobj) {
            uint32_t handle = sobj->syncobj;
            uint64_t pt = 0u;
            if (hk_syncobj_query(hk_dev, &handle, &pt, 1,
                                 HK_SYNCOBJ_QUERY_NO_FLUSH) == 0) {
               *val_out = pt;
               return true;
            }
            return false;
         }
      }
   }
   return dev->vkt->GetSemaphoreCounterValue(dev->vk_device, sem, val_out) ==
          VK_SUCCESS;
}

static void
reclaim_detached_cmdbufs_locked(struct aurora_d3d12_cmdalloc *alloc,
                                enum aurora_d3d12_qclass reuse_qc,
                                VkCommandBuffer *reuse_out)
{
   if (reuse_out)
      *reuse_out = VK_NULL_HANDLE;
   if (!alloc || !alloc->dev || !alloc->dev->hk_ready || !alloc->dev->vkt ||
       alloc->cmdbuf_count == 0u)
      return;

   struct aurora_d3d12_device *dev = alloc->dev;
   if (dev->vk_device) {
      struct hk_device *hk_dev = hk_device_from_handle(dev->vk_device);
      if (hk_dev && vk_device_is_lost_no_report(&hk_dev->vk))
         return;
   }

   bool any_detached = false;
   for (uint32_t i = 0; i < alloc->cmdbuf_count; i++) {
      if (alloc->cmdbufs[i].detached) {
         any_detached = true;
         break;
      }
   }
   if (!any_detached)
      return;

   uint64_t tl_completed[AURORA_QCLASS_COUNT * AURORA_D3D12_MAX_QUEUES_PER_FAM];
   bool tl_queried[AURORA_QCLASS_COUNT * AURORA_D3D12_MAX_QUEUES_PER_FAM];
   memset(tl_queried, 0, sizeof(tl_queried));

   uint32_t write_i = 0;
   for (uint32_t i = 0; i < alloc->cmdbuf_count; i++) {
      struct aurora_d3d12_alloc_cmdbuf e = alloc->cmdbufs[i];
      bool retired = false;
      if (e.detached && e.cb) {
         if (e.retire_seq == 0u) {
            retired = true;
         } else if (e.retire_idx < dev->retire_timeline_count &&
                    e.retire_idx < ARRAY_SIZE(tl_queried) &&
                    dev->retire_timelines[e.retire_idx].sem) {
            if (!tl_queried[e.retire_idx]) {
               uint64_t val = 0u;
               if (query_retire_timeline_no_flush(
                      dev, dev->retire_timelines[e.retire_idx].sem, &val)) {
                  tl_completed[e.retire_idx] = val;
               } else {
                  tl_completed[e.retire_idx] = 0u;
               }
               tl_queried[e.retire_idx] = true;
            }
            if (tl_completed[e.retire_idx] >= e.retire_seq)
               retired = true;
         }
      }

      if (retired) {
         if (reuse_out && *reuse_out == VK_NULL_HANDLE &&
             reuse_qc < AURORA_QCLASS_COUNT &&
             e.qclass == (uint32_t)reuse_qc &&
             dev->vkt->ResetCommandBuffer(e.cb, 0) == VK_SUCCESS) {
            e.detached = false;
            e.retire_idx = 0u;
            e.retire_seq = 0u;
            *reuse_out = e.cb;
            alloc->cmdbufs[write_i++] = e;
            continue;
         }
         if (e.qclass < AURORA_QCLASS_COUNT && alloc->vk_pools[e.qclass]) {
            dev->vkt->FreeCommandBuffers(dev->vk_device,
                                         alloc->vk_pools[e.qclass], 1, &e.cb);
         }
         continue;
      }

      alloc->cmdbufs[write_i++] = e;
   }
   alloc->cmdbuf_count = write_i;
}

static void
detach_cmdbuf_from_alloc(struct aurora_d3d12_device *dev,
                         struct aurora_d3d12_cmdalloc *old_alloc,
                         uint64_t old_reset_gen,
                         VkCommandBuffer vk_cmd,
                         uint32_t retire_idx,
                         uint64_t retire_seq,
                         bool multi_queue_submitted)
{
   if (!dev || !old_alloc || !vk_cmd || old_reset_gen == 0u ||
       multi_queue_submitted)
      return;

   /* Metadata-only mark under old_alloc->lock: NEVER touch old_alloc's
    * VkCommandPool here because another thread may be actively recording a
    * different command list on old_alloc without holding old_alloc->lock.
    * The device-wide monotonic reset_gen prevents pointer-reuse ABA if
    * old_alloc was reset or destroyed+recreated since vk_cmd was allocated. */
   AcquireSRWLockShared(&dev->cmdalloc_list_lock);
   bool live = false;
   for (struct aurora_d3d12_cmdalloc *a = dev->cmdalloc_list; a; a = a->dev_next) {
      if (a == old_alloc) {
         live = true;
         break;
      }
   }
   if (live) {
      AcquireSRWLockExclusive(&old_alloc->lock);
      if (old_alloc->reset_gen == old_reset_gen) {
         for (uint32_t i = 0; i < old_alloc->cmdbuf_count; i++) {
            if (old_alloc->cmdbufs[i].cb == vk_cmd) {
               old_alloc->cmdbufs[i].detached = true;
               old_alloc->cmdbufs[i].retire_idx = retire_idx;
               old_alloc->cmdbufs[i].retire_seq = retire_seq;
               break;
            }
         }
      }
      ReleaseSRWLockExclusive(&old_alloc->lock);
   }
   ReleaseSRWLockShared(&dev->cmdalloc_list_lock);
}

static void
register_cmdalloc(struct aurora_d3d12_device *dev,
                  struct aurora_d3d12_cmdalloc *alloc)
{
   if (!dev || !alloc)
      return;
   AcquireSRWLockExclusive(&dev->cmdalloc_list_lock);
   alloc->dev_next = dev->cmdalloc_list;
   dev->cmdalloc_list = alloc;
   ReleaseSRWLockExclusive(&dev->cmdalloc_list_lock);
}

static void
unregister_cmdalloc(struct aurora_d3d12_device *dev,
                    struct aurora_d3d12_cmdalloc *alloc)
{
   if (!dev || !alloc)
      return;
   AcquireSRWLockExclusive(&dev->cmdalloc_list_lock);
   struct aurora_d3d12_cmdalloc **pp = &dev->cmdalloc_list;
   while (*pp) {
      if (*pp == alloc) {
         *pp = alloc->dev_next;
         alloc->dev_next = NULL;
         break;
      }
      pp = &(*pp)->dev_next;
   }
   ReleaseSRWLockExclusive(&dev->cmdalloc_list_lock);
}

static VkCommandBuffer
alloc_fresh_cmdbuf(struct aurora_d3d12_cmdalloc *alloc,
                   enum aurora_d3d12_qclass qc,
                   uint64_t *out_reset_gen)
{
   if (out_reset_gen)
      *out_reset_gen = 0u;
   VkCommandPool pool = ensure_cmd_pool(alloc, qc);
   if (!pool)
      return VK_NULL_HANDLE;

   AcquireSRWLockExclusive(&alloc->lock);
   VkCommandBuffer cb = VK_NULL_HANDLE;
   reclaim_detached_cmdbufs_locked(alloc, qc, &cb);
   if (cb) {
      if (out_reset_gen)
         *out_reset_gen = alloc->reset_gen;
      ReleaseSRWLockExclusive(&alloc->lock);
      return cb;
   }

   VkCommandBufferAllocateInfo cbai = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   if (alloc->dev->vkt->AllocateCommandBuffers(alloc->dev->vk_device, &cbai, &cb) ==
       VK_SUCCESS && cb) {
      if (alloc->cmdbuf_count == alloc->cmdbuf_cap) {
         uint32_t ncap = alloc->cmdbuf_cap ? alloc->cmdbuf_cap * 2u : 16u;
         struct aurora_d3d12_alloc_cmdbuf *nb =
            (struct aurora_d3d12_alloc_cmdbuf *)realloc(
               alloc->cmdbufs, ncap * sizeof(*nb));
         if (nb) {
            alloc->cmdbufs = nb;
            alloc->cmdbuf_cap = ncap;
         }
      }
      if (alloc->cmdbuf_count < alloc->cmdbuf_cap) {
         alloc->cmdbufs[alloc->cmdbuf_count].cb = cb;
         alloc->cmdbufs[alloc->cmdbuf_count].qclass = (uint32_t)qc;
         alloc->cmdbufs[alloc->cmdbuf_count].retire_idx = 0u;
         alloc->cmdbufs[alloc->cmdbuf_count].retire_seq = 0u;
         alloc->cmdbufs[alloc->cmdbuf_count].detached = false;
         alloc->cmdbuf_count++;
      }
      if (out_reset_gen)
         *out_reset_gen = alloc->reset_gen;
   }
   ReleaseSRWLockExclusive(&alloc->lock);
   return cb;
}

struct aurora_dset_type_counts {
   uint32_t ubo;
   uint32_t ssbo;
   uint32_t sampled_image;
   uint32_t storage_image;
   uint32_t sampler;
   uint32_t utb;
   uint32_t stb;
   uint32_t accel;
   uint32_t total;
};

static uint32_t
scale_bindless_pool_count(uint32_t cnt, bool large_total)
{
   if (cnt == 0u)
      return 0u;
   if (large_total || cnt > 4096u) {
      return (cnt <= UINT32_MAX - 64u) ? (cnt + 64u) : cnt;
   }
   uint32_t doubled = cnt * 2u;
   return doubled < 64u ? 64u : doubled;
}

static VkDescriptorPool
create_growable_desc_pool_typed(struct aurora_d3d12_device *dev,
                                const struct aurora_dset_type_counts *counts)
{
   if (!dev || !dev->hk_ready)
      return VK_NULL_HANDLE;
   VkDescriptorPoolSize psizes[9];
   uint32_t pcnt = 0;
   uint32_t max_sets = 512u;

   if (!counts || counts->total <= 4096u) {
      /* Compact general-purpose pool for ordinary non-bindless draws (~212 KiB). */
      psizes[pcnt++] = (VkDescriptorPoolSize){ VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1024u };
      psizes[pcnt++] = (VkDescriptorPoolSize){ VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2048u };
      psizes[pcnt++] = (VkDescriptorPoolSize){ VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1024u };
      psizes[pcnt++] = (VkDescriptorPoolSize){ VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 256u };
      psizes[pcnt++] = (VkDescriptorPoolSize){ VK_DESCRIPTOR_TYPE_SAMPLER, 512u };
      psizes[pcnt++] = (VkDescriptorPoolSize){ VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 128u };
      psizes[pcnt++] = (VkDescriptorPoolSize){ VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, 128u };
      if (dev->vk_caps.ext_accel_struct)
         psizes[pcnt++] = (VkDescriptorPoolSize){ VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 64u };
   } else {
      /* Bindless / large-set pool: include ONLY the descriptor types actually
       * required by the PSO so unused 96-byte AGX3 storage/texel descriptors
       * neither bloat the BO nor inflate max_align for smaller types. */
      bool large_total = counts->total > 65536u;
      if (counts->ubo)
         psizes[pcnt++] = (VkDescriptorPoolSize){
            VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
            scale_bindless_pool_count(counts->ubo, large_total)
         };
      if (counts->ssbo)
         psizes[pcnt++] = (VkDescriptorPoolSize){
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            scale_bindless_pool_count(counts->ssbo, large_total)
         };
      if (counts->sampled_image)
         psizes[pcnt++] = (VkDescriptorPoolSize){
            VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
            scale_bindless_pool_count(counts->sampled_image, large_total)
         };
      if (counts->storage_image)
         psizes[pcnt++] = (VkDescriptorPoolSize){
            VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
            scale_bindless_pool_count(counts->storage_image, large_total)
         };
      if (counts->sampler)
         psizes[pcnt++] = (VkDescriptorPoolSize){
            VK_DESCRIPTOR_TYPE_SAMPLER,
            scale_bindless_pool_count(counts->sampler, large_total)
         };
      if (counts->utb)
         psizes[pcnt++] = (VkDescriptorPoolSize){
            VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
            scale_bindless_pool_count(counts->utb, large_total)
         };
      if (counts->stb)
         psizes[pcnt++] = (VkDescriptorPoolSize){
            VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER,
            scale_bindless_pool_count(counts->stb, large_total)
         };
      if (counts->accel && dev->vk_caps.ext_accel_struct)
         psizes[pcnt++] = (VkDescriptorPoolSize){
            VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
            scale_bindless_pool_count(counts->accel, large_total)
         };
      if (pcnt == 0)
         psizes[pcnt++] = (VkDescriptorPoolSize){ VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1024u };
      max_sets = large_total ? 4u : 16u;
   }

   VkDescriptorPoolCreateInfo dpci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .flags = dev->vk_caps.descriptor_indexing
                  ? VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT : 0,
      .maxSets = max_sets,
      .poolSizeCount = pcnt,
      .pPoolSizes = psizes,
   };
   VkDescriptorPool pool = VK_NULL_HANDLE;
   dev->vkt->CreateDescriptorPool(dev->vk_device, &dpci, NULL, &pool);
   return pool;
}

static VkDescriptorSet
alloc_dset_typed(struct aurora_d3d12_device *dev,
                 struct aurora_d3d12_cmdalloc *alloc,
                 VkDescriptorSetLayout layout,
                 bool has_var_count,
                 uint32_t var_count,
                 const struct aurora_dset_type_counts *counts)
{
   if (!dev || !dev->hk_ready || !layout)
      return VK_NULL_HANDLE;

   VkDescriptorSetVariableDescriptorCountAllocateInfo vci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_ALLOCATE_INFO,
      .descriptorSetCount = 1,
      .pDescriptorCounts = &var_count,
   };

   if (!alloc) {
      if (!dev->fallback_desc_pool)
         return VK_NULL_HANDLE;
      AcquireSRWLockExclusive(&dev->queue_lock);
      VkDescriptorSetAllocateInfo dsai = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
         .pNext = has_var_count ? &vci : NULL,
         .descriptorPool = dev->fallback_desc_pool,
         .descriptorSetCount = 1,
         .pSetLayouts = &layout,
      };
      VkDescriptorSet dset = VK_NULL_HANDLE;
      dev->vkt->AllocateDescriptorSets(dev->vk_device, &dsai, &dset);
      ReleaseSRWLockExclusive(&dev->queue_lock);
      return dset;
   }

   AcquireSRWLockExclusive(&alloc->lock);
   VkDescriptorSet dset = VK_NULL_HANDLE;
   const bool is_large = (counts && counts->total > 4096u);
   VkDescriptorPool **pools_ptr =
      is_large ? &alloc->large_desc_pools : &alloc->desc_pools;
   uint32_t *count_ptr =
      is_large ? &alloc->large_desc_pool_count : &alloc->desc_pool_count;
   uint32_t *cap_ptr =
      is_large ? &alloc->large_desc_pool_cap : &alloc->desc_pool_cap;
   uint32_t *cursor_ptr =
      is_large ? &alloc->large_desc_pool_cursor : &alloc->desc_pool_cursor;

   /* Walk forward from cursor across kept/reset pools so ResetCommandAllocator
    * reuses every reset pool sequentially instead of bypassing [0..count-9]
    * and allocating/destroying fresh pools every frame. */
   const uint32_t pcount = *count_ptr;
   const uint32_t start_pi = (*cursor_ptr < pcount) ? *cursor_ptr : 0u;
   for (uint32_t pi = start_pi; pi < pcount; pi++) {
      if (!(*pools_ptr)[pi])
         continue;
      VkDescriptorSetAllocateInfo dsai = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
         .pNext = has_var_count ? &vci : NULL,
         .descriptorPool = (*pools_ptr)[pi],
         .descriptorSetCount = 1,
         .pSetLayouts = &layout,
      };
      VkResult vr = dev->vkt->AllocateDescriptorSets(dev->vk_device, &dsai, &dset);
      if (vr == VK_SUCCESS && dset) {
         *cursor_ptr = pi;
         ReleaseSRWLockExclusive(&alloc->lock);
         return dset;
      }
      dset = VK_NULL_HANDLE;
   }
   if (is_large) {
      /* Large pools can have different descriptor-type mixes; check earlier
       * pools before allocating a fresh pool. */
      for (uint32_t pi = 0; pi < start_pi; pi++) {
         if (!(*pools_ptr)[pi])
            continue;
         VkDescriptorSetAllocateInfo dsai = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            .pNext = has_var_count ? &vci : NULL,
            .descriptorPool = (*pools_ptr)[pi],
            .descriptorSetCount = 1,
            .pSetLayouts = &layout,
         };
         VkResult vr = dev->vkt->AllocateDescriptorSets(dev->vk_device, &dsai, &dset);
         if (vr == VK_SUCCESS && dset) {
            *cursor_ptr = pi;
            ReleaseSRWLockExclusive(&alloc->lock);
            return dset;
         }
         dset = VK_NULL_HANDLE;
      }
   }

   VkDescriptorPool np = create_growable_desc_pool_typed(dev, counts);
   if (np) {
      if (*count_ptr == *cap_ptr) {
         uint32_t ncap = *cap_ptr ? (*cap_ptr * 2u) : 4u;
         VkDescriptorPool *arr = (VkDescriptorPool *)realloc(
            *pools_ptr, ncap * sizeof(*arr));
         if (!arr) {
            dev->vkt->DestroyDescriptorPool(dev->vk_device, np, NULL);
            np = VK_NULL_HANDLE;
         } else {
            *pools_ptr = arr;
            *cap_ptr = ncap;
         }
      }
      if (np) {
         const uint32_t new_idx = (*count_ptr)++;
         (*pools_ptr)[new_idx] = np;
         *cursor_ptr = new_idx;
         VkDescriptorSetAllocateInfo dsai = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            .pNext = has_var_count ? &vci : NULL,
            .descriptorPool = np,
            .descriptorSetCount = 1,
            .pSetLayouts = &layout,
         };
         VkResult vr = dev->vkt->AllocateDescriptorSets(dev->vk_device, &dsai, &dset);
         if (vr != VK_SUCCESS)
            dset = VK_NULL_HANDLE;
      }
   }
   ReleaseSRWLockExclusive(&alloc->lock);
   return dset;
}

/* Allocate a persistent bindless VkDescriptorSet from pools owned by a
 * shader-visible D3D12 descriptor heap. Caller MUST hold heap->bindless_lock
 * exclusively. */
static VkDescriptorSet
alloc_dset_from_heap_pools_locked(struct aurora_d3d12_device *dev,
                                  struct aurora_d3d12_desc_heap *heap,
                                  VkDescriptorSetLayout layout,
                                  uint32_t var_count,
                                  const struct aurora_dset_type_counts *counts)
{
   if (!dev || !dev->hk_ready || !heap || !layout)
      return VK_NULL_HANDLE;

   VkDescriptorSetVariableDescriptorCountAllocateInfo vci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_ALLOCATE_INFO,
      .descriptorSetCount = 1,
      .pDescriptorCounts = &var_count,
   };

   VkDescriptorSet dset = VK_NULL_HANDLE;
   uint32_t min_pi = heap->bindless_pool_count > 8u ? heap->bindless_pool_count - 8u : 0u;
   for (uint32_t pi = heap->bindless_pool_count; pi > min_pi; pi--) {
      VkDescriptorSetAllocateInfo dsai = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
         .pNext = &vci,
         .descriptorPool = heap->bindless_pools[pi - 1u],
         .descriptorSetCount = 1,
         .pSetLayouts = &layout,
      };
      VkResult vr = dev->vkt->AllocateDescriptorSets(dev->vk_device, &dsai, &dset);
      if (vr == VK_SUCCESS && dset)
         return dset;
      dset = VK_NULL_HANDLE;
   }

   VkDescriptorPool np = create_growable_desc_pool_typed(dev, counts);
   if (!np)
      return VK_NULL_HANDLE;
   if (heap->bindless_pool_count == heap->bindless_pool_cap) {
      uint32_t ncap = heap->bindless_pool_cap ? heap->bindless_pool_cap * 2u : 4u;
      VkDescriptorPool *arr = (VkDescriptorPool *)realloc(
         heap->bindless_pools, ncap * sizeof(*arr));
      if (!arr) {
         dev->vkt->DestroyDescriptorPool(dev->vk_device, np, NULL);
         return VK_NULL_HANDLE;
      }
      heap->bindless_pools = arr;
      heap->bindless_pool_cap = ncap;
   }
   heap->bindless_pools[heap->bindless_pool_count++] = np;
   VkDescriptorSetAllocateInfo dsai = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .pNext = &vci,
      .descriptorPool = np,
      .descriptorSetCount = 1,
      .pSetLayouts = &layout,
   };
   if (dev->vkt->AllocateDescriptorSets(dev->vk_device, &dsai, &dset) != VK_SUCCESS)
      dset = VK_NULL_HANDLE;
   return dset;
}

static VkDescriptorSet
alloc_dset(struct aurora_d3d12_device *dev,
           struct aurora_d3d12_cmdalloc *alloc,
           VkDescriptorSetLayout layout,
           bool has_var_count,
           uint32_t var_count,
           uint32_t total_descs)
{
   (void)total_descs;
   return alloc_dset_typed(dev, alloc, layout, has_var_count, var_count, NULL);
}

static void
alloc_retain_view(struct aurora_d3d12_cmdalloc *alloc,
                  struct aurora_d3d12_view_ref *vr)
{
   if (!alloc || !vr)
      return;
   aurora_d3d12_view_ref_add(vr);
   AcquireSRWLockExclusive(&alloc->lock);
   if (alloc->retained_view_count == alloc->retained_view_cap) {
      uint32_t ncap = alloc->retained_view_cap ? alloc->retained_view_cap * 2u : 32u;
      struct aurora_d3d12_view_ref **arr =
         (struct aurora_d3d12_view_ref **)realloc(
            alloc->retained_views, ncap * sizeof(*arr));
      if (!arr) {
         ReleaseSRWLockExclusive(&alloc->lock);
         aurora_d3d12_view_ref_release(vr);
         return;
      }
      alloc->retained_views = arr;
      alloc->retained_view_cap = ncap;
   }
   alloc->retained_views[alloc->retained_view_count++] = vr;
   ReleaseSRWLockExclusive(&alloc->lock);
}

static void
alloc_retain_res_ref(struct aurora_d3d12_cmdalloc *alloc,
                     struct aurora_d3d12_res_ref *rr)
{
   if (!alloc || !rr)
      return;
   aurora_d3d12_res_ref_add(rr);
   AcquireSRWLockExclusive(&alloc->lock);
   if (alloc->retained_res_ref_count == alloc->retained_res_ref_cap) {
      uint32_t ncap = alloc->retained_res_ref_cap ? alloc->retained_res_ref_cap * 2u : 32u;
      struct aurora_d3d12_res_ref **arr =
         (struct aurora_d3d12_res_ref **)realloc(
            alloc->retained_res_refs, ncap * sizeof(*arr));
      if (!arr) {
         ReleaseSRWLockExclusive(&alloc->lock);
         aurora_d3d12_res_ref_release(rr);
         return;
      }
      alloc->retained_res_refs = arr;
      alloc->retained_res_ref_cap = ncap;
   }
   alloc->retained_res_refs[alloc->retained_res_ref_count++] = rr;
   ReleaseSRWLockExclusive(&alloc->lock);
}

static void
alloc_track_temp_view(struct aurora_d3d12_cmdalloc *alloc, VkImageView iv)
{
   if (!alloc || !iv)
      return;
   AcquireSRWLockExclusive(&alloc->lock);
   if (alloc->temp_view_count == alloc->temp_view_cap) {
      uint32_t ncap = alloc->temp_view_cap ? alloc->temp_view_cap * 2u : 16u;
      VkImageView *arr = (VkImageView *)realloc(
         alloc->temp_views, ncap * sizeof(*arr));
      if (arr) {
         alloc->temp_views = arr;
         alloc->temp_view_cap = ncap;
      }
   }
   if (alloc->temp_view_count < alloc->temp_view_cap)
      alloc->temp_views[alloc->temp_view_count++] = iv;
   ReleaseSRWLockExclusive(&alloc->lock);
}

static VkBuffer
alloc_temp_buf_usage(struct aurora_d3d12_device *dev,
                     struct aurora_d3d12_cmdalloc *alloc,
                     uint64_t size, VkBufferUsageFlags usage)
{
   if (!dev || !dev->hk_ready || !alloc || size == 0)
      return VK_NULL_HANDLE;
   size = (size + 255u) & ~UINT64_C(255);

   VkBufferCreateInfo bci = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = size,
      .usage = usage,
      .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
   };
   VkBuffer buf = VK_NULL_HANDLE;
   if (dev->vkt->CreateBuffer(dev->vk_device, &bci, NULL, &buf) != VK_SUCCESS)
      return VK_NULL_HANDLE;

   VkMemoryRequirements mr = { 0 };
   dev->vkt->GetBufferMemoryRequirements(dev->vk_device, buf, &mr);
   uint32_t mt = dev->mem_type_device;
   if (!(mr.memoryTypeBits & (1u << mt))) {
      for (uint32_t i = 0; i < 32; i++) {
         if (mr.memoryTypeBits & (1u << i)) { mt = i; break; }
      }
   }
   VkMemoryAllocateInfo mai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = mr.size,
      .memoryTypeIndex = mt,
   };
   VkDeviceMemory mem = VK_NULL_HANDLE;
   if (dev->vkt->AllocateMemory(dev->vk_device, &mai, NULL, &mem) != VK_SUCCESS ||
       dev->vkt->BindBufferMemory(dev->vk_device, buf, mem, 0) != VK_SUCCESS) {
      if (mem) dev->vkt->FreeMemory(dev->vk_device, mem, NULL);
      dev->vkt->DestroyBuffer(dev->vk_device, buf, NULL);
      return VK_NULL_HANDLE;
   }

   AcquireSRWLockExclusive(&alloc->lock);
   if (alloc->temp_buf_count == alloc->temp_buf_cap) {
      uint32_t ncap = alloc->temp_buf_cap ? alloc->temp_buf_cap * 2u : 8u;
      VkBuffer *nb = (VkBuffer *)realloc(alloc->temp_bufs, ncap * sizeof(*nb));
      VkDeviceMemory *nm = (VkDeviceMemory *)realloc(alloc->temp_mems, ncap * sizeof(*nm));
      if (nb && nm) {
         alloc->temp_bufs = nb;
         alloc->temp_mems = nm;
         alloc->temp_buf_cap = ncap;
      } else {
         free(nb);
         free(nm);
      }
   }
   if (alloc->temp_buf_count < alloc->temp_buf_cap) {
      alloc->temp_bufs[alloc->temp_buf_count] = buf;
      alloc->temp_mems[alloc->temp_buf_count] = mem;
      alloc->temp_buf_count++;
   }
   ReleaseSRWLockExclusive(&alloc->lock);
   return buf;
}

static VkBuffer
alloc_temp_staging_buf(struct aurora_d3d12_device *dev,
                       struct aurora_d3d12_cmdalloc *alloc,
                       uint64_t size)
{
   return alloc_temp_buf_usage(dev, alloc, size,
                               VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                  VK_BUFFER_USAGE_TRANSFER_DST_BIT);
}

/* A device-local image that lives until the allocator is reset. */
static VkImage
alloc_temp_image(struct aurora_d3d12_device *dev,
                 struct aurora_d3d12_cmdalloc *alloc,
                 const VkImageCreateInfo *ici)
{
   if (!dev || !dev->hk_ready || !alloc || !ici)
      return VK_NULL_HANDLE;
   VkImage img = VK_NULL_HANDLE;
   if (dev->vkt->CreateImage(dev->vk_device, ici, NULL, &img) != VK_SUCCESS)
      return VK_NULL_HANDLE;

   VkMemoryRequirements mr = { 0 };
   dev->vkt->GetImageMemoryRequirements(dev->vk_device, img, &mr);
   uint32_t mt = dev->mem_type_device;
   if (!(mr.memoryTypeBits & (1u << mt))) {
      for (uint32_t i = 0; i < 32; i++) {
         if (mr.memoryTypeBits & (1u << i)) { mt = i; break; }
      }
   }
   VkMemoryAllocateInfo mai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = mr.size,
      .memoryTypeIndex = mt,
   };
   VkDeviceMemory mem = VK_NULL_HANDLE;
   if (dev->vkt->AllocateMemory(dev->vk_device, &mai, NULL, &mem) != VK_SUCCESS ||
       dev->vkt->BindImageMemory(dev->vk_device, img, mem, 0) != VK_SUCCESS) {
      if (mem) dev->vkt->FreeMemory(dev->vk_device, mem, NULL);
      dev->vkt->DestroyImage(dev->vk_device, img, NULL);
      return VK_NULL_HANDLE;
   }

   AcquireSRWLockExclusive(&alloc->lock);
   if (alloc->temp_image_count == alloc->temp_image_cap) {
      uint32_t ncap = alloc->temp_image_cap ? alloc->temp_image_cap * 2u : 4u;
      VkImage *ni = (VkImage *)realloc(alloc->temp_images, ncap * sizeof(*ni));
      if (ni)
         alloc->temp_images = ni;
      VkDeviceMemory *nm = (VkDeviceMemory *)realloc(alloc->temp_image_mems,
                                                     ncap * sizeof(*nm));
      if (nm)
         alloc->temp_image_mems = nm;
      if (ni && nm)
         alloc->temp_image_cap = ncap;
   }
   bool tracked = false;
   if (alloc->temp_image_count < alloc->temp_image_cap) {
      alloc->temp_images[alloc->temp_image_count] = img;
      alloc->temp_image_mems[alloc->temp_image_count] = mem;
      alloc->temp_image_count++;
      tracked = true;
   }
   ReleaseSRWLockExclusive(&alloc->lock);
   if (!tracked) {
      dev->vkt->DestroyImage(dev->vk_device, img, NULL);
      dev->vkt->FreeMemory(dev->vk_device, mem, NULL);
      return VK_NULL_HANDLE;
   }
   return img;
}

static void
reset_cmdalloc_internal(struct aurora_d3d12_cmdalloc *alloc, bool destroying)
{
   if (!alloc)
      return;
   struct aurora_d3d12_device *dev = alloc->dev;
   AcquireSRWLockExclusive(&alloc->lock);

   for (uint32_t i = 0; i < alloc->retained_view_count; i++)
      aurora_d3d12_view_ref_release(alloc->retained_views[i]);
   alloc->retained_view_count = 0;

   for (uint32_t i = 0; i < alloc->retained_res_ref_count; i++)
      aurora_d3d12_res_ref_release(alloc->retained_res_refs[i]);
   alloc->retained_res_ref_count = 0;

   if (dev && dev->hk_ready && dev->vkt) {
      for (uint32_t i = 0; i < alloc->temp_view_count; i++) {
         if (alloc->temp_views[i])
            dev->vkt->DestroyImageView(dev->vk_device, alloc->temp_views[i], NULL);
      }
      for (uint32_t i = 0; i < alloc->temp_image_count; i++) {
         if (alloc->temp_images[i])
            dev->vkt->DestroyImage(dev->vk_device, alloc->temp_images[i], NULL);
         if (alloc->temp_image_mems[i])
            dev->vkt->FreeMemory(dev->vk_device, alloc->temp_image_mems[i], NULL);
      }
      for (uint32_t i = 0; i < alloc->temp_buf_count; i++) {
         if (alloc->temp_bufs[i])
            dev->vkt->DestroyBuffer(dev->vk_device, alloc->temp_bufs[i], NULL);
         if (alloc->temp_mems[i])
            dev->vkt->FreeMemory(dev->vk_device, alloc->temp_mems[i], NULL);
      }
      if (destroying) {
         if (alloc->pred_scratch_buf) {
            dev->vkt->DestroyBuffer(dev->vk_device, alloc->pred_scratch_buf, NULL);
            alloc->pred_scratch_buf = VK_NULL_HANDLE;
         }
         if (alloc->pred_scratch_mem) {
            dev->vkt->FreeMemory(dev->vk_device, alloc->pred_scratch_mem, NULL);
            alloc->pred_scratch_mem = VK_NULL_HANDLE;
         }
      }
      for (uint32_t i = 0; i < alloc->cmdbuf_count; i++) {
         uint32_t qc = alloc->cmdbufs[i].qclass;
         if (qc < AURORA_QCLASS_COUNT && alloc->vk_pools[qc] && alloc->cmdbufs[i].cb)
            dev->vkt->FreeCommandBuffers(dev->vk_device, alloc->vk_pools[qc], 1,
                                         &alloc->cmdbufs[i].cb);
      }
      for (uint32_t q = 0; q < AURORA_QCLASS_COUNT; q++) {
         if (alloc->vk_pools[q]) {
            if (destroying) {
               dev->vkt->DestroyCommandPool(dev->vk_device, alloc->vk_pools[q], NULL);
               alloc->vk_pools[q] = VK_NULL_HANDLE;
            } else {
               dev->vkt->ResetCommandPool(dev->vk_device, alloc->vk_pools[q], 0);
            }
         }
      }
      for (uint32_t i = 0; i < alloc->desc_pool_count; i++) {
         if (!alloc->desc_pools[i])
            continue;
         if (destroying || i >= 64u) {
            dev->vkt->DestroyDescriptorPool(dev->vk_device, alloc->desc_pools[i], NULL);
            alloc->desc_pools[i] = VK_NULL_HANDLE;
         } else {
            dev->vkt->ResetDescriptorPool(dev->vk_device, alloc->desc_pools[i], 0);
         }
      }
      if (!destroying && alloc->desc_pool_count > 64u)
         alloc->desc_pool_count = 64u;
      if (destroying)
         alloc->desc_pool_count = 0;
      alloc->desc_pool_cursor = 0;

      for (uint32_t i = 0; i < alloc->large_desc_pool_count; i++) {
         if (!alloc->large_desc_pools[i])
            continue;
         if (destroying || i >= 64u) {
            dev->vkt->DestroyDescriptorPool(dev->vk_device, alloc->large_desc_pools[i], NULL);
            alloc->large_desc_pools[i] = VK_NULL_HANDLE;
         } else {
            dev->vkt->ResetDescriptorPool(dev->vk_device, alloc->large_desc_pools[i], 0);
         }
      }
      if (!destroying && alloc->large_desc_pool_count > 64u)
         alloc->large_desc_pool_count = 64u;
      if (destroying)
         alloc->large_desc_pool_count = 0;
      alloc->large_desc_pool_cursor = 0;
   }
   alloc->temp_view_count = 0;
   alloc->temp_buf_count = 0;
   alloc->temp_image_count = 0;
   alloc->cmdbuf_count = 0;
   alloc->pred_scratch_slot = 0;
   alloc->reset_gen = dev ? (uint64_t)InterlockedIncrement64(&dev->cmdalloc_gen_seq)
                          : (alloc->reset_gen + 1u);

   if (destroying) {
      free(alloc->cmdbufs); alloc->cmdbufs = NULL; alloc->cmdbuf_cap = 0;
      free(alloc->desc_pools); alloc->desc_pools = NULL; alloc->desc_pool_cap = 0;
      free(alloc->large_desc_pools); alloc->large_desc_pools = NULL; alloc->large_desc_pool_cap = 0;
      free(alloc->retained_views); alloc->retained_views = NULL; alloc->retained_view_cap = 0;
      free(alloc->retained_res_refs); alloc->retained_res_refs = NULL; alloc->retained_res_ref_cap = 0;
      free(alloc->temp_views); alloc->temp_views = NULL; alloc->temp_view_cap = 0;
      free(alloc->temp_bufs); alloc->temp_bufs = NULL; alloc->temp_buf_cap = 0;
      free(alloc->temp_mems); alloc->temp_mems = NULL;
      free(alloc->temp_images); alloc->temp_images = NULL;
      free(alloc->temp_image_mems); alloc->temp_image_mems = NULL;
      alloc->temp_image_cap = 0;
   }
   ReleaseSRWLockExclusive(&alloc->lock);
}

static void
clear_deferred_dsets(struct aurora_d3d12_cmdlist *cmd)
{
   if (!cmd)
      return;
   for (uint32_t i = 0; i < cmd->deferred_dset_count; i++)
      free(cmd->deferred_dsets[i].roots);
   cmd->deferred_dset_count = 0;
}

/* =========================================================================
 * Built-in SPIR-V Compute Pipelines for ClearUnorderedAccessView*
 * ========================================================================= */
static VkPipeline
create_builtin_cs_pipe(struct aurora_d3d12_device *dev,
                       VkPipelineLayout layout,
                       const uint32_t *code, size_t code_bytes)
{
   VkShaderModuleCreateInfo smci = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = code_bytes,
      .pCode = code,
   };
   VkShaderModule mod = VK_NULL_HANDLE;
   if (dev->vkt->CreateShaderModule(dev->vk_device, &smci, NULL, &mod) != VK_SUCCESS)
      return VK_NULL_HANDLE;

   VkComputePipelineCreateInfo cpci = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_COMPUTE_BIT,
         .module = mod,
         .pName = "main",
      },
      .layout = layout,
   };
   VkPipeline pipe = VK_NULL_HANDLE;
   dev->vkt->CreateComputePipelines(dev->vk_device, dev->pipeline_cache, 1,
                                    &cpci, NULL, &pipe);
   dev->vkt->DestroyShaderModule(dev->vk_device, mod, NULL);
   return pipe;
}

static bool
ensure_uav_clear_pipelines(struct aurora_d3d12_device *dev)
{
   if (!dev || !dev->hk_ready)
      return false;
   struct aurora_d3d12_uav_clear_state *uc = &dev->uav_clear;
   if (uc->initialized)
      return !uc->failed;

   AcquireSRWLockExclusive(&uc->lock);
   if (uc->initialized) {
      bool ok = !uc->failed;
      ReleaseSRWLockExclusive(&uc->lock);
      return ok;
   }

   VkDescriptorSetLayoutBinding b_buf = {
      .binding = 0,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .descriptorCount = 1,
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
   };
   VkDescriptorSetLayoutCreateInfo dsl_b = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 1,
      .pBindings = &b_buf,
   };
   VkDescriptorSetLayoutBinding b_img = {
      .binding = 0,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
      .descriptorCount = 1,
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
   };
   VkDescriptorSetLayoutCreateInfo dsl_i = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 1,
      .pBindings = &b_img,
   };

   if (dev->vkt->CreateDescriptorSetLayout(dev->vk_device, &dsl_b, NULL,
                                           &uc->dsl_buf) != VK_SUCCESS ||
       dev->vkt->CreateDescriptorSetLayout(dev->vk_device, &dsl_i, NULL,
                                           &uc->dsl_img) != VK_SUCCESS) {
      uc->failed = true;
      uc->initialized = true;
      ReleaseSRWLockExclusive(&uc->lock);
      return false;
   }

   VkPushConstantRange pc_buf = {
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .offset = 0, .size = 32,
   };
   VkPipelineLayoutCreateInfo pl_b = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1, .pSetLayouts = &uc->dsl_buf,
      .pushConstantRangeCount = 1, .pPushConstantRanges = &pc_buf,
   };
   VkPushConstantRange pc_img = {
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .offset = 0, .size = 40,
   };
   VkPipelineLayoutCreateInfo pl_i = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1, .pSetLayouts = &uc->dsl_img,
      .pushConstantRangeCount = 1, .pPushConstantRanges = &pc_img,
   };

   if (dev->vkt->CreatePipelineLayout(dev->vk_device, &pl_b, NULL,
                                      &uc->layout_buf) != VK_SUCCESS ||
       dev->vkt->CreatePipelineLayout(dev->vk_device, &pl_i, NULL,
                                      &uc->layout_img) != VK_SUCCESS) {
      uc->failed = true;
      uc->initialized = true;
      ReleaseSRWLockExclusive(&uc->lock);
      return false;
   }

   uc->pipe_buf = create_builtin_cs_pipe(dev, uc->layout_buf,
                                         uav_clear_buf_spv, sizeof(uav_clear_buf_spv));
   uc->pipe_1d_arr = create_builtin_cs_pipe(dev, uc->layout_img,
                                            uav_clear_1d_arr_spv, sizeof(uav_clear_1d_arr_spv));
   uc->pipe_2d_arr = create_builtin_cs_pipe(dev, uc->layout_img,
                                            uav_clear_2d_arr_spv, sizeof(uav_clear_2d_arr_spv));
   uc->pipe_3d = create_builtin_cs_pipe(dev, uc->layout_img,
                                        uav_clear_3d_spv, sizeof(uav_clear_3d_spv));
   /* Optional: only BINARY_OCCLUSION resolves use it, so its absence does not
    * fail the UAV clear pipelines. */
   uc->pipe_query_binary =
      create_builtin_cs_pipe(dev, uc->layout_buf, query_binary_occlusion_spv,
                             sizeof(query_binary_occlusion_spv));
   /* Optional too: without it, an indirect dispatch count falls back to
    * MaxCommandCount. */
   uc->pipe_indirect_clamp =
      create_builtin_cs_pipe(dev, uc->layout_buf, indirect_count_clamp_spv,
                             sizeof(indirect_count_clamp_spv));
   /* Optional: without it D24 depth copies move raw float bits. */
   uc->pipe_d24_convert =
      create_builtin_cs_pipe(dev, uc->layout_buf, d24_convert_spv,
                             sizeof(d24_convert_spv));
   /* Optional: dual-SSBO utility for predicated copies/resolves and 32-bit IB
    * 0xFFFF strip cut remapping. */
   {
      VkDescriptorSetLayoutBinding b2[2] = {
         {
            .binding = 0,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .descriptorCount = 1,
            .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
         },
         {
            .binding = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .descriptorCount = 1,
            .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
         },
      };
      VkDescriptorSetLayoutCreateInfo dsl2 = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
         .bindingCount = 2,
         .pBindings = b2,
      };
      VkPushConstantRange pc2 = {
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .offset = 0, .size = 12,
      };
      if (dev->vkt->CreateDescriptorSetLayout(dev->vk_device, &dsl2, NULL,
                                              &uc->dsl_buf2) == VK_SUCCESS) {
         VkPipelineLayoutCreateInfo pl2 = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            .setLayoutCount = 1, .pSetLayouts = &uc->dsl_buf2,
            .pushConstantRangeCount = 1, .pPushConstantRanges = &pc2,
         };
         if (dev->vkt->CreatePipelineLayout(dev->vk_device, &pl2, NULL,
                                            &uc->layout_buf2) == VK_SUCCESS) {
            uc->pipe_buf_copy_or_cut16 = create_builtin_cs_pipe(
               dev, uc->layout_buf2, buf_copy_or_cut16_spv,
               sizeof(buf_copy_or_cut16_spv));
         }
      }
   }

   uc->failed = (!uc->pipe_buf || !uc->pipe_1d_arr || !uc->pipe_2d_arr || !uc->pipe_3d);
   uc->initialized = true;
   bool ok = !uc->failed;
   ReleaseSRWLockExclusive(&uc->lock);
   return ok;
}

void
aurora_d3d12_destroy_uav_clear_state(struct aurora_d3d12_device *dev)
{
   if (!dev || !dev->hk_ready || !dev->vkt)
      return;
   struct aurora_d3d12_uav_clear_state *uc = &dev->uav_clear;
   if (uc->pipe_buf) dev->vkt->DestroyPipeline(dev->vk_device, uc->pipe_buf, NULL);
   if (uc->pipe_1d_arr) dev->vkt->DestroyPipeline(dev->vk_device, uc->pipe_1d_arr, NULL);
   if (uc->pipe_2d_arr) dev->vkt->DestroyPipeline(dev->vk_device, uc->pipe_2d_arr, NULL);
   if (uc->pipe_3d) dev->vkt->DestroyPipeline(dev->vk_device, uc->pipe_3d, NULL);
   if (uc->pipe_query_binary)
      dev->vkt->DestroyPipeline(dev->vk_device, uc->pipe_query_binary, NULL);
   if (uc->pipe_indirect_clamp)
      dev->vkt->DestroyPipeline(dev->vk_device, uc->pipe_indirect_clamp, NULL);
   if (uc->pipe_d24_convert)
      dev->vkt->DestroyPipeline(dev->vk_device, uc->pipe_d24_convert, NULL);
   if (uc->pipe_buf_copy_or_cut16)
      dev->vkt->DestroyPipeline(dev->vk_device, uc->pipe_buf_copy_or_cut16, NULL);
   if (uc->layout_buf2)
      dev->vkt->DestroyPipelineLayout(dev->vk_device, uc->layout_buf2, NULL);
   if (uc->dsl_buf2)
      dev->vkt->DestroyDescriptorSetLayout(dev->vk_device, uc->dsl_buf2, NULL);
   if (uc->layout_buf) dev->vkt->DestroyPipelineLayout(dev->vk_device, uc->layout_buf, NULL);
   if (uc->layout_img) dev->vkt->DestroyPipelineLayout(dev->vk_device, uc->layout_img, NULL);
   if (uc->dsl_buf) dev->vkt->DestroyDescriptorSetLayout(dev->vk_device, uc->dsl_buf, NULL);
   if (uc->dsl_img) dev->vkt->DestroyDescriptorSetLayout(dev->vk_device, uc->dsl_img, NULL);
   memset(uc, 0, sizeof(*uc));
}

/* =========================================================================
 * Layout Transitions & Dynamic Rendering Helpers
 * ========================================================================= */
static VkImageLayout
d3d12_state_to_vk_layout(D3D12DDI_RESOURCE_STATES st, bool is_depth)
{
   if (st & D3D12DDI_RESOURCE_STATE_RENDER_TARGET)
      return VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
   if (st & D3D12DDI_RESOURCE_STATE_DEPTH_WRITE)
      return VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
   if (st & D3D12DDI_RESOURCE_STATE_DEPTH_READ)
      return VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
   if (st & D3D12DDI_RESOURCE_STATE_UNORDERED_ACCESS)
      return VK_IMAGE_LAYOUT_GENERAL;
   if (st & D3D12DDI_RESOURCE_STATE_COPY_DEST)
      return VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
   if (st & D3D12DDI_RESOURCE_STATE_COPY_SOURCE)
      return VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
   if (st & D3D12DDI_RESOURCE_STATE_RESOLVE_DEST)
      return VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
   if (st & D3D12DDI_RESOURCE_STATE_RESOLVE_SOURCE)
      return VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
   if (st & (D3D12DDI_RESOURCE_STATE_PIXEL_SHADER_RESOURCE |
             D3D12DDI_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE))
      return is_depth ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL
                      : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
   return VK_IMAGE_LAYOUT_GENERAL;
}

static VkImageLayout
d3d12_barrier_layout_to_vk(D3D12DDI_BARRIER_LAYOUT lay, bool is_depth)
{
   switch (lay) {
   case D3D12DDI_BARRIER_LAYOUT_UNDEFINED:
      return VK_IMAGE_LAYOUT_UNDEFINED;
   case D3D12DDI_BARRIER_LAYOUT_RENDER_TARGET:
      return VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
   case D3D12DDI_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE:
      return VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
   case D3D12DDI_BARRIER_LAYOUT_DEPTH_STENCIL_READ:
      return VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
   case D3D12DDI_BARRIER_LAYOUT_SHADER_RESOURCE:
   case D3D12DDI_BARRIER_LAYOUT_DIRECT_QUEUE_SHADER_RESOURCE:
   case D3D12DDI_BARRIER_LAYOUT_COMPUTE_QUEUE_SHADER_RESOURCE:
   case D3D12DDI_BARRIER_LAYOUT_LEGACY_SHADER_RESOURCE:
   case D3D12DDI_BARRIER_LAYOUT_LEGACY_PIXEL_SHADER_RESOURCE:
      return is_depth ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL
                      : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
   case D3D12DDI_BARRIER_LAYOUT_COPY_SOURCE:
   case D3D12DDI_BARRIER_LAYOUT_DIRECT_QUEUE_COPY_SOURCE:
   case D3D12DDI_BARRIER_LAYOUT_COMPUTE_QUEUE_COPY_SOURCE:
   case D3D12DDI_BARRIER_LAYOUT_RESOLVE_SOURCE:
   case D3D12DDI_BARRIER_LAYOUT_LEGACY_COPY_SOURCE:
      return VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
   case D3D12DDI_BARRIER_LAYOUT_COPY_DEST:
   case D3D12DDI_BARRIER_LAYOUT_DIRECT_QUEUE_COPY_DEST:
   case D3D12DDI_BARRIER_LAYOUT_COMPUTE_QUEUE_COPY_DEST:
   case D3D12DDI_BARRIER_LAYOUT_RESOLVE_DEST:
   case D3D12DDI_BARRIER_LAYOUT_LEGACY_COPY_DEST:
      return VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
   default:
      return VK_IMAGE_LAYOUT_GENERAL;
   }
}

static bool
res_is_ds_vk(const struct aurora_d3d12_resource *res)
{
   return res &&
          (res->vk_format == VK_FORMAT_D16_UNORM ||
           res->vk_format == VK_FORMAT_D32_SFLOAT ||
           res->vk_format == VK_FORMAT_D24_UNORM_S8_UINT ||
           res->vk_format == VK_FORMAT_D32_SFLOAT_S8_UINT);
}

static bool
res_has_stencil_vk(const struct aurora_d3d12_resource *res)
{
   return res &&
          (res->vk_format == VK_FORMAT_D24_UNORM_S8_UINT ||
           res->vk_format == VK_FORMAT_D32_SFLOAT_S8_UINT);
}

/* A D24_UNORM depth plane stored as D32_SFLOAT (aurora_d3d12_format.c maps
 * the whole D24 family to VK_FORMAT_D32_SFLOAT_S8_UINT). */
static bool
res_depth_is_emulated_d24(const struct aurora_d3d12_resource *res,
                          VkImageAspectFlags aspect)
{
   if (!res || aspect != VK_IMAGE_ASPECT_DEPTH_BIT ||
       res->vk_format != VK_FORMAT_D32_SFLOAT_S8_UINT)
      return false;
   switch (res->desc.Format) {
   case DXGI_FORMAT_D24_UNORM_S8_UINT:
   case DXGI_FORMAT_R24G8_TYPELESS:
   case DXGI_FORMAT_R24_UNORM_X8_TYPELESS:
   case DXGI_FORMAT_X24_TYPELESS_G8_UINT:
      return true;
   default:
      return false;
   }
}

#define AURORA_VK_WRITE_ACCESS_MASK \
   (VK_ACCESS_2_MEMORY_WRITE_BIT | \
    VK_ACCESS_2_SHADER_WRITE_BIT | \
    VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | \
    VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | \
    VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | \
    VK_ACCESS_2_TRANSFER_WRITE_BIT | \
    VK_ACCESS_2_HOST_WRITE_BIT | \
    VK_ACCESS_2_TRANSFORM_FEEDBACK_WRITE_BIT_EXT | \
    VK_ACCESS_2_TRANSFORM_FEEDBACK_COUNTER_WRITE_BIT_EXT | \
    VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR)

static void
vk_layout_to_stage_access(VkImageLayout lay, bool is_src,
                          VkPipelineStageFlags2 *out_stage,
                          VkAccessFlags2 *out_access)
{
   VkPipelineStageFlags2 st = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
   VkAccessFlags2 ac = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;

   switch (lay) {
   case VK_IMAGE_LAYOUT_UNDEFINED:
      st = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
      ac = is_src ? VK_ACCESS_2_MEMORY_WRITE_BIT
                  : (VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
      break;
   case VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL:
      st = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
      ac = VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
           VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
      break;
   case VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL:
      st = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
           VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
      ac = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
           VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
      break;
   case VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL:
      st = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
           VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
           VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
      ac = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
           VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
      break;
   case VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL:
   case VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL:
      st = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
           VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
           VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
      ac = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
           VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
           VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
      break;
   case VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL:
      st = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
           VK_PIPELINE_STAGE_2_PRE_RASTERIZATION_SHADERS_BIT |
           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
      ac = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
      break;
   case VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL:
      st = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
      ac = VK_ACCESS_2_TRANSFER_WRITE_BIT;
      break;
   case VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL:
      st = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
      ac = VK_ACCESS_2_TRANSFER_READ_BIT;
      break;
   case VK_IMAGE_LAYOUT_GENERAL:
   default:
      st = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
      ac = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
      break;
   }

   if (is_src)
      ac &= AURORA_VK_WRITE_ACCESS_MASK;
   *out_stage = st;
   *out_access = ac;
}

static bool
d3d12_state_is_read_only(D3D12DDI_RESOURCE_STATES st)
{
   const uint32_t read_mask =
      D3D12DDI_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER |
      D3D12DDI_RESOURCE_STATE_INDEX_BUFFER |
      D3D12DDI_RESOURCE_STATE_DEPTH_READ |
      D3D12DDI_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE |
      D3D12DDI_RESOURCE_STATE_PIXEL_SHADER_RESOURCE |
      D3D12DDI_RESOURCE_STATE_INDIRECT_ARGUMENT |
      D3D12DDI_RESOURCE_STATE_COPY_SOURCE |
      D3D12DDI_RESOURCE_STATE_RESOLVE_SOURCE |
      D3D12DDI_RESOURCE_STATE_0062_SHADING_RATE_SOURCE;
   return st != D3D12DDI_RESOURCE_STATE_COMMON &&
          (((uint32_t)st & ~read_mask) == 0u);
}

static void
d3d12_state_to_vk_stage_access(const struct aurora_d3d12_cmdlist *cmd,
                               D3D12DDI_RESOURCE_STATES st,
                               bool is_src,
                               VkPipelineStageFlags2 *out_stage,
                               VkAccessFlags2 *out_access)
{
   if (st == D3D12DDI_RESOURCE_STATE_COMMON) {
      *out_stage = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
      *out_access = is_src ? VK_ACCESS_2_MEMORY_WRITE_BIT
                           : (VK_ACCESS_2_MEMORY_READ_BIT |
                              VK_ACCESS_2_MEMORY_WRITE_BIT);
      return;
   }

   const bool is_compute_cl = (cmd && cmd->qclass == AURORA_QCLASS_COMPUTE);
   const bool has_rt = (cmd && cmd->dev && cmd->dev->vk_caps.ext_ray_tracing_pipeline);
   const bool has_as = (cmd && cmd->dev && cmd->dev->vk_caps.ext_accel_struct);
   const bool has_cr = (cmd && cmd->dev && cmd->dev->vk_caps.ext_conditional_rendering);
   const bool has_xfb = (cmd && cmd->dev && cmd->dev->vk_caps.ext_transform_feedback);

   VkPipelineStageFlags2 stage = 0;
   VkAccessFlags2 access = 0;

   if (st & D3D12DDI_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER) {
      stage |= is_compute_cl
                  ? VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT
                  : (VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT |
                     VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT |
                     VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
      if (has_rt)
         stage |= VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR;
      access |= (is_compute_cl ? 0u : VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT) |
                VK_ACCESS_2_UNIFORM_READ_BIT;
   }
   if (st & D3D12DDI_RESOURCE_STATE_INDEX_BUFFER) {
      stage |= VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT;
      access |= VK_ACCESS_2_INDEX_READ_BIT;
   }
   if (st & D3D12DDI_RESOURCE_STATE_RENDER_TARGET) {
      stage |= VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
      access |= VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
   }
   if (st & D3D12DDI_RESOURCE_STATE_UNORDERED_ACCESS) {
      if (is_compute_cl) {
         stage |= VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
      } else {
         /* Keep both compute and graphics stages in srcStageMask on Direct
          * queues so cross-command-list UAV writes from an earlier command
          * list on the same queue are always ordered. */
         stage |= VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                  VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT;
      }
      if (has_rt)
         stage |= VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR;
      access |= VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
                VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
   }
   if (st & D3D12DDI_RESOURCE_STATE_DEPTH_WRITE) {
      stage |= VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
               VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
      access |= VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
   }
   if (st & D3D12DDI_RESOURCE_STATE_DEPTH_READ) {
      stage |= VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
               VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
      access |= VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT;
   }
   if (st & D3D12DDI_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE) {
      stage |= is_compute_cl
                  ? VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT
                  : (VK_PIPELINE_STAGE_2_PRE_RASTERIZATION_SHADERS_BIT |
                     VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
      if (has_rt)
         stage |= VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR;
      access |= VK_ACCESS_2_SHADER_SAMPLED_READ_BIT |
                VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
   }
   if (st & D3D12DDI_RESOURCE_STATE_PIXEL_SHADER_RESOURCE) {
      stage |= VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
      access |= VK_ACCESS_2_SHADER_SAMPLED_READ_BIT |
                VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
   }
   if (st & D3D12DDI_RESOURCE_STATE_STREAM_OUT) {
      if (has_xfb) {
         stage |= VK_PIPELINE_STAGE_2_TRANSFORM_FEEDBACK_BIT_EXT;
         access |= VK_ACCESS_2_TRANSFORM_FEEDBACK_WRITE_BIT_EXT |
                   VK_ACCESS_2_TRANSFORM_FEEDBACK_COUNTER_WRITE_BIT_EXT;
      } else {
         stage |= VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT;
         access |= VK_ACCESS_2_MEMORY_WRITE_BIT;
      }
   }
   if (st & D3D12DDI_RESOURCE_STATE_INDIRECT_ARGUMENT) {
      /* State-changing ExecuteIndirect (libagx_build_indirect_vdm in pre_gfx)
       * and DispatchIndirect count fixups read indirect arg/count buffers via
       * compute shaders and transfers in addition to hardware DRAW_INDIRECT. */
      stage |= VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |
               VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
               VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
      access |= VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT |
                VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
                VK_ACCESS_2_TRANSFER_READ_BIT;
      if (has_cr) {
         stage |= VK_PIPELINE_STAGE_2_CONDITIONAL_RENDERING_BIT_EXT;
         access |= VK_ACCESS_2_CONDITIONAL_RENDERING_READ_BIT_EXT;
      }
   }
   if (st & D3D12DDI_RESOURCE_STATE_COPY_DEST) {
      stage |= VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
      access |= VK_ACCESS_2_TRANSFER_WRITE_BIT;
   }
   if (st & D3D12DDI_RESOURCE_STATE_COPY_SOURCE) {
      stage |= VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
      access |= VK_ACCESS_2_TRANSFER_READ_BIT;
   }
   if (st & D3D12DDI_RESOURCE_STATE_RESOLVE_DEST) {
      stage |= VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
               VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
      access |= VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
                VK_ACCESS_2_TRANSFER_WRITE_BIT;
   }
   if (st & D3D12DDI_RESOURCE_STATE_RESOLVE_SOURCE) {
      stage |= VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
               VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
               VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
               VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
      access |= VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                VK_ACCESS_2_TRANSFER_READ_BIT;
   }
   if (st & D3D12DDI_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE) {
      if (has_as) {
         stage |= VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR |
                  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                  VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT;
         access |= VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR |
                   VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
      } else {
         stage |= VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
         access |= VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
      }
   }
   if (stage == 0) {
      stage = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
      access = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
   }
   if (is_src)
      access &= AURORA_VK_WRITE_ACCESS_MASK;

   *out_stage = stage;
   *out_access = access;
}

static VkPipelineStageFlags2
d3d12_barrier_sync_to_vk(const struct aurora_d3d12_cmdlist *cmd,
                         D3D12DDI_BARRIER_SYNC sync)
{
   if (sync == D3D12DDI_BARRIER_SYNC_NONE || sync == D3D12DDI_BARRIER_SYNC_SPLIT)
      return VK_PIPELINE_STAGE_2_NONE;
   if (sync & D3D12DDI_BARRIER_SYNC_ALL)
      return VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;

   const bool has_rt = (cmd && cmd->dev && cmd->dev->vk_caps.ext_ray_tracing_pipeline);
   const bool has_as = (cmd && cmd->dev && cmd->dev->vk_caps.ext_accel_struct);
   const bool has_cr = (cmd && cmd->dev && cmd->dev->vk_caps.ext_conditional_rendering);
   VkPipelineStageFlags2 st = 0;

   if (sync & D3D12DDI_BARRIER_SYNC_DRAW)
      st |= VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT;
   if (sync & D3D12DDI_BARRIER_SYNC_INPUT_ASSEMBLER)
      st |= VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT |
            VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT;
   if (sync & D3D12DDI_BARRIER_SYNC_VERTEX_SHADING)
      st |= VK_PIPELINE_STAGE_2_PRE_RASTERIZATION_SHADERS_BIT;
   if (sync & D3D12DDI_BARRIER_SYNC_PIXEL_SHADING)
      st |= VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
   if (sync & D3D12DDI_BARRIER_SYNC_DEPTH_STENCIL)
      st |= VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
            VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
   if (sync & D3D12DDI_BARRIER_SYNC_RENDER_TARGET)
      st |= VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
   if (sync & D3D12DDI_BARRIER_SYNC_COMPUTE_SHADING)
      st |= VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
   if (sync & D3D12DDI_BARRIER_SYNC_RAYTRACING)
      st |= has_rt ? VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR
                   : VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
   if (sync & D3D12DDI_BARRIER_SYNC_COPY)
      st |= VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
   if (sync & D3D12DDI_BARRIER_SYNC_RESOLVE)
      st |= VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
            VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
   if (sync & D3D12DDI_BARRIER_SYNC_EXECUTE_INDIRECT) {
      st |= VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
            VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
      if (has_cr)
         st |= VK_PIPELINE_STAGE_2_CONDITIONAL_RENDERING_BIT_EXT;
   }
   if (sync & D3D12DDI_BARRIER_SYNC_ALL_SHADING)
      st |= VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT |
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
   if (sync & D3D12DDI_BARRIER_SYNC_NON_PIXEL_SHADING)
      st |= VK_PIPELINE_STAGE_2_PRE_RASTERIZATION_SHADERS_BIT |
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
   if (sync & D3D12DDI_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW)
      st |= VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
            VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
   if (sync & (D3D12DDI_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE |
               D3D12DDI_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE |
               D3D12DDI_BARRIER_SYNC_EMIT_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO))
      st |= has_as ? VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR
                   : VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
   if (st == 0)
      st = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
   return st;
}

static VkAccessFlags2
d3d12_barrier_access_to_vk(const struct aurora_d3d12_cmdlist *cmd,
                           D3D12DDI_BARRIER_ACCESS acc, bool is_src)
{
   if (acc == D3D12DDI_BARRIER_ACCESS_NO_ACCESS)
      return VK_ACCESS_2_NONE;
   if (acc == D3D12DDI_BARRIER_ACCESS_COMMON)
      return is_src ? VK_ACCESS_2_MEMORY_WRITE_BIT
                    : (VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);

   const bool has_as = (cmd && cmd->dev && cmd->dev->vk_caps.ext_accel_struct);
   const bool has_cr = (cmd && cmd->dev && cmd->dev->vk_caps.ext_conditional_rendering);
   const bool has_xfb = (cmd && cmd->dev && cmd->dev->vk_caps.ext_transform_feedback);
   VkAccessFlags2 a = 0;

   if (acc & D3D12DDI_BARRIER_ACCESS_VERTEX_BUFFER)
      a |= VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT;
   if (acc & D3D12DDI_BARRIER_ACCESS_CONSTANT_BUFFER)
      a |= VK_ACCESS_2_UNIFORM_READ_BIT;
   if (acc & D3D12DDI_BARRIER_ACCESS_INDEX_BUFFER)
      a |= VK_ACCESS_2_INDEX_READ_BIT;
   if (acc & D3D12DDI_BARRIER_ACCESS_RENDER_TARGET)
      a |= VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
           VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
   if (acc & D3D12DDI_BARRIER_ACCESS_UNORDERED_ACCESS)
      a |= VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
           VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
   if (acc & D3D12DDI_BARRIER_ACCESS_DEPTH_STENCIL_WRITE)
      a |= VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
           VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
   if (acc & D3D12DDI_BARRIER_ACCESS_DEPTH_STENCIL_READ)
      a |= VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT;
   if (acc & D3D12DDI_BARRIER_ACCESS_SHADER_RESOURCE)
      a |= VK_ACCESS_2_SHADER_SAMPLED_READ_BIT |
           VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
   if (acc & D3D12DDI_BARRIER_ACCESS_STREAM_OUTPUT)
      a |= has_xfb ? (VK_ACCESS_2_TRANSFORM_FEEDBACK_WRITE_BIT_EXT |
                      VK_ACCESS_2_TRANSFORM_FEEDBACK_COUNTER_WRITE_BIT_EXT)
                   : VK_ACCESS_2_MEMORY_WRITE_BIT;
   if (acc & D3D12DDI_BARRIER_ACCESS_INDIRECT_ARGUMENT) {
      a |= VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT |
           VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
           VK_ACCESS_2_TRANSFER_READ_BIT;
      if (has_cr)
         a |= VK_ACCESS_2_CONDITIONAL_RENDERING_READ_BIT_EXT;
   }
   if (acc & D3D12DDI_BARRIER_ACCESS_COPY_DEST)
      a |= VK_ACCESS_2_TRANSFER_WRITE_BIT;
   if (acc & D3D12DDI_BARRIER_ACCESS_COPY_SOURCE)
      a |= VK_ACCESS_2_TRANSFER_READ_BIT;
   if (acc & D3D12DDI_BARRIER_ACCESS_RESOLVE_DEST)
      a |= VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
           VK_ACCESS_2_TRANSFER_WRITE_BIT;
   if (acc & D3D12DDI_BARRIER_ACCESS_RESOLVE_SOURCE)
      a |= VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
           VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
           VK_ACCESS_2_TRANSFER_READ_BIT;
   if (acc & D3D12DDI_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ)
      a |= has_as ? VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR
                  : VK_ACCESS_2_MEMORY_READ_BIT;
   if (acc & D3D12DDI_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE)
      a |= has_as ? VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR
                  : VK_ACCESS_2_MEMORY_WRITE_BIT;
   if (is_src)
      a &= AURORA_VK_WRITE_ACCESS_MASK;
   return a;
}

static void
transition_image(struct aurora_d3d12_cmdlist *cmd,
                 struct aurora_d3d12_resource *res,
                 VkImageLayout new_layout)
{
   if (!cmd || !cmd->vk_cmd || !res || !res->vk_image)
      return;
   if (new_layout == VK_IMAGE_LAYOUT_UNDEFINED)
      new_layout = VK_IMAGE_LAYOUT_GENERAL;
   if (res->current_layout == new_layout &&
       new_layout != VK_IMAGE_LAYOUT_GENERAL)
      return;

   VkImageAspectFlags aspect = res_is_ds_vk(res)
                                  ? VK_IMAGE_ASPECT_DEPTH_BIT
                                  : VK_IMAGE_ASPECT_COLOR_BIT;
   if (res_has_stencil_vk(res))
      aspect |= VK_IMAGE_ASPECT_STENCIL_BIT;

   VkImageLayout old_layout = res->current_layout;
   if (old_layout == VK_IMAGE_LAYOUT_UNDEFINED)
      old_layout = VK_IMAGE_LAYOUT_GENERAL;

   VkPipelineStageFlags2 src_stage, dst_stage;
   VkAccessFlags2 src_access, dst_access;
   vk_layout_to_stage_access(old_layout, true, &src_stage, &src_access);
   vk_layout_to_stage_access(new_layout, false, &dst_stage, &dst_access);

   VkImageMemoryBarrier2 imb = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = src_stage,
      .srcAccessMask = src_access,
      .dstStageMask = dst_stage,
      .dstAccessMask = dst_access,
      .oldLayout = old_layout,
      .newLayout = new_layout,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = res->vk_image,
      .subresourceRange = {
         .aspectMask = aspect,
         .baseMipLevel = 0,
         .levelCount = VK_REMAINING_MIP_LEVELS,
         .baseArrayLayer = 0,
         .layerCount = VK_REMAINING_ARRAY_LAYERS,
      },
   };
   VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &imb,
   };
   cmd->dev->vkt->CmdPipelineBarrier2(cmd->vk_cmd, &dep);
   res->current_layout = new_layout;
}

static void
emit_full_memory_barrier(struct aurora_d3d12_cmdlist *cmd)
{
   if (!cmd || !cmd->vk_cmd)
      return;
   VkMemoryBarrier2 mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
      .srcAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
      .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
   };
   VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &mb,
   };
   cmd->dev->vkt->CmdPipelineBarrier2(cmd->vk_cmd, &dep);
   cmd->uav_bar_src_for_compute = 0;
   cmd->uav_bar_src_for_gfx = 0;
   cmd->pending_gfx_uav_for_compute = false;
   cmd->pending_gfx_uav_for_gfx = false;
   cmd->pending_compute_uav_write = false;
}

static void
retire_pending_uav_writers(struct aurora_d3d12_cmdlist *cmd,
                           VkPipelineStageFlags2 src_stage,
                           VkAccessFlags2 src_access,
                           VkPipelineStageFlags2 dst_stage,
                           VkAccessFlags2 dst_access)
{
   bool covers_uav_write =
      (src_access & (VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
                     VK_ACCESS_2_SHADER_WRITE_BIT |
                     VK_ACCESS_2_MEMORY_WRITE_BIT)) != 0;
   if (!covers_uav_write)
      return;

   bool dst_mem_rw =
      (dst_access & VK_ACCESS_2_MEMORY_READ_BIT) &&
      (dst_access & VK_ACCESS_2_MEMORY_WRITE_BIT);
   bool dst_compute_rw =
      dst_mem_rw ||
      ((dst_access & (VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
                      VK_ACCESS_2_SHADER_READ_BIT)) &&
       (dst_access & (VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
                      VK_ACCESS_2_SHADER_WRITE_BIT)));
   bool dst_gfx_rw =
      dst_mem_rw ||
      ((dst_access & (VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
                      VK_ACCESS_2_SHADER_READ_BIT)) &&
       (dst_access & (VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
                      VK_ACCESS_2_SHADER_WRITE_BIT)) &&
       (dst_access & (VK_ACCESS_2_SHADER_SAMPLED_READ_BIT |
                      VK_ACCESS_2_SHADER_READ_BIT)) &&
       (dst_access & (VK_ACCESS_2_UNIFORM_READ_BIT |
                      VK_ACCESS_2_SHADER_READ_BIT)) &&
       (dst_access & VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT) &&
       (dst_access & VK_ACCESS_2_INDEX_READ_BIT) &&
       (dst_access & VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT));

   if (src_stage & (VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT |
                    VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT)) {
      if (dst_compute_rw &&
          (dst_stage & (VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT |
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT)))
         cmd->pending_gfx_uav_for_compute = false;
      if (dst_gfx_rw &&
          ((dst_stage & VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT) ||
           ((dst_stage & VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT) &&
            (dst_stage & VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT))))
         cmd->pending_gfx_uav_for_gfx = false;
   }
   if (src_stage & (VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT |
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT)) {
      if (dst_compute_rw && dst_gfx_rw &&
          (dst_stage & VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT))
         cmd->pending_compute_uav_write = false;
   }
}

static void
flush_pending_uav_barrier_for_compute(struct aurora_d3d12_cmdlist *cmd)
{
   if (!cmd || !cmd->vk_cmd || !cmd->uav_bar_src_for_compute)
      return;
   VkMemoryBarrier2 mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = cmd->uav_bar_src_for_compute,
      .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
                       VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
                       VK_ACCESS_2_SHADER_SAMPLED_READ_BIT |
                       VK_ACCESS_2_UNIFORM_READ_BIT,
   };
   VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &mb,
   };
   cmd->dev->vkt->CmdPipelineBarrier2(cmd->vk_cmd, &dep);
   retire_pending_uav_writers(cmd, mb.srcStageMask, mb.srcAccessMask,
                              mb.dstStageMask, mb.dstAccessMask);
   cmd->uav_bar_src_for_compute = 0;
}

static void
flush_pending_uav_barrier_for_gfx(struct aurora_d3d12_cmdlist *cmd)
{
   if (!cmd || !cmd->vk_cmd || !cmd->uav_bar_src_for_gfx)
      return;
   VkMemoryBarrier2 mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = cmd->uav_bar_src_for_gfx,
      .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |
                      VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT,
      .dstAccessMask = VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT |
                       VK_ACCESS_2_INDEX_READ_BIT |
                       VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT |
                       VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
                       VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
                       VK_ACCESS_2_SHADER_SAMPLED_READ_BIT |
                       VK_ACCESS_2_UNIFORM_READ_BIT,
   };
   VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &mb,
   };
   cmd->dev->vkt->CmdPipelineBarrier2(cmd->vk_cmd, &dep);
   retire_pending_uav_writers(cmd, mb.srcStageMask, mb.srcAccessMask,
                              mb.dstStageMask, mb.dstAccessMask);
   cmd->uav_bar_src_for_gfx = 0;
}

static void
flush_pending_uav_barrier_all(struct aurora_d3d12_cmdlist *cmd)
{
   if (!cmd || !cmd->vk_cmd)
      return;
   VkPipelineStageFlags2 src =
      cmd->uav_bar_src_for_compute | cmd->uav_bar_src_for_gfx;
   if (!src)
      return;
   VkMemoryBarrier2 mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = src,
      .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
      .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
   };
   VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &mb,
   };
   cmd->dev->vkt->CmdPipelineBarrier2(cmd->vk_cmd, &dep);
   retire_pending_uav_writers(cmd, mb.srcStageMask, mb.srcAccessMask,
                              mb.dstStageMask, mb.dstAccessMask);
   cmd->uav_bar_src_for_compute = 0;
   cmd->uav_bar_src_for_gfx = 0;
}

static void
end_render_pass_if_active(struct aurora_d3d12_cmdlist *cmd)
{
   if (cmd && cmd->in_render_pass && !cmd->in_explicit_render_pass && cmd->vk_cmd) {
      cmd->dev->vkt->CmdEndRendering(cmd->vk_cmd);
      cmd->in_render_pass = false;
   }
}

/* Execute one deferred full-surface clear standalone. Caller holds res_lock
 * shared and is outside any active render pass. */
static void
flush_one_pending_clear_locked(struct aurora_d3d12_cmdlist *cmd,
                               const struct aurora_d3d12_pending_clear *p)
{
   struct aurora_d3d12_resource *res = aurora_d3d12_res_ref_live(p->desc.res_ref);
   if (!res || !res->vk_image || !p->desc.vk_image_view)
      return;

   uint32_t mw = mip_dim(res->desc.Width, p->desc.mip_slice);
   uint32_t mh = mip_dim(res->desc.Height, p->desc.mip_slice);
   uint32_t layers = p->desc.array_size ? p->desc.array_size : 1u;
   VkImageLayout prev = res->current_layout;

   if (!p->is_dsv) {
      transition_image(cmd, res, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
      VkRenderingAttachmentInfo att = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = p->desc.vk_image_view,
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         .clearValue = { .color = p->color },
      };
      VkRenderingInfo ri = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = { { 0, 0 }, { mw, mh } },
         .layerCount = layers,
         .colorAttachmentCount = 1,
         .pColorAttachments = &att,
      };
      cmd->dev->vkt->CmdBeginRendering(cmd->vk_cmd, &ri);
      cmd->dev->vkt->CmdEndRendering(cmd->vk_cmd);
      if (prev != VK_IMAGE_LAYOUT_UNDEFINED &&
          prev != VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL)
         transition_image(cmd, res, prev);
   } else {
      bool has_s = res_has_stencil_vk(res);
      transition_image(cmd, res, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
      VkClearDepthStencilValue dsv_cv = { .depth = p->depth, .stencil = p->stencil };
      VkRenderingAttachmentInfo d_att = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = p->desc.vk_image_view,
         .imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
         .loadOp = p->clear_depth ? VK_ATTACHMENT_LOAD_OP_CLEAR
                                  : VK_ATTACHMENT_LOAD_OP_LOAD,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         .clearValue = { .depthStencil = dsv_cv },
      };
      VkRenderingAttachmentInfo s_att = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = p->desc.vk_image_view,
         .imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
         .loadOp = (has_s && p->clear_stencil) ? VK_ATTACHMENT_LOAD_OP_CLEAR
                                               : VK_ATTACHMENT_LOAD_OP_LOAD,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         .clearValue = { .depthStencil = dsv_cv },
      };
      VkRenderingInfo ri = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = { { 0, 0 }, { mw, mh } },
         .layerCount = layers,
         .pDepthAttachment = &d_att,
         .pStencilAttachment = has_s ? &s_att : NULL,
      };
      cmd->dev->vkt->CmdBeginRendering(cmd->vk_cmd, &ri);
      cmd->dev->vkt->CmdEndRendering(cmd->vk_cmd);
      if (prev != VK_IMAGE_LAYOUT_UNDEFINED &&
          prev != VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
         transition_image(cmd, res, prev);
   }
}

static void
flush_pending_clears(struct aurora_d3d12_cmdlist *cmd)
{
   if (!cmd || !cmd->vk_cmd || cmd->num_pending_clears == 0)
      return;
   end_render_pass_if_active(cmd);
   flush_pending_uav_barrier_for_gfx(cmd);
   struct aurora_d3d12_pending_clear saved[AURORA_D3D12_MAX_PENDING_CLEARS];
   uint32_t cnt = cmd->num_pending_clears;
   memcpy(saved, cmd->pending_clears, cnt * sizeof(saved[0]));
   cmd->num_pending_clears = 0;

   AcquireSRWLockShared(&cmd->dev->res_lock);
   for (uint32_t i = 0; i < cnt; i++)
      flush_one_pending_clear_locked(cmd, &saved[i]);
   ReleaseSRWLockShared(&cmd->dev->res_lock);
}

static void
flush_pending_clears_for_res(struct aurora_d3d12_cmdlist *cmd,
                             const struct aurora_d3d12_resource *target)
{
   if (!cmd || !cmd->vk_cmd || !target || cmd->num_pending_clears == 0)
      return;
   uint32_t match_mask = 0;
   AcquireSRWLockShared(&cmd->dev->res_lock);
   for (uint32_t i = 0; i < cmd->num_pending_clears; i++) {
      if (aurora_d3d12_res_ref_live(cmd->pending_clears[i].desc.res_ref) == target)
         match_mask |= (1u << i);
   }
   ReleaseSRWLockShared(&cmd->dev->res_lock);
   if (match_mask == 0)
      return;

   end_render_pass_if_active(cmd);
   flush_pending_uav_barrier_for_gfx(cmd);
   struct aurora_d3d12_pending_clear to_flush[AURORA_D3D12_MAX_PENDING_CLEARS];
   uint32_t flush_cnt = 0;
   uint32_t keep_cnt = 0;
   for (uint32_t i = 0; i < cmd->num_pending_clears; i++) {
      if (match_mask & (1u << i))
         to_flush[flush_cnt++] = cmd->pending_clears[i];
      else
         cmd->pending_clears[keep_cnt++] = cmd->pending_clears[i];
   }
   cmd->num_pending_clears = keep_cnt;

   AcquireSRWLockShared(&cmd->dev->res_lock);
   for (uint32_t i = 0; i < flush_cnt; i++)
      flush_one_pending_clear_locked(cmd, &to_flush[i]);
   ReleaseSRWLockShared(&cmd->dev->res_lock);
}

/* Resolve active Vulkan multiview mask for the current PSO + SetViewInstanceMask.
 * Returns false if ENABLE_VIEW_INSTANCE_MASKING is set and all views are masked
 * out (the caller must skip the draw). */
static bool
cmd_resolve_view_mask(const struct aurora_d3d12_cmdlist *cmd,
                      uint32_t *out_vk_mask)
{
   *out_vk_mask = 0;
   if (!cmd || !cmd->pso || cmd->pso->view_instance_count == 0)
      return true;
   const struct aurora_d3d12_pso *pso = cmd->pso;
   uint32_t all_bits = (1u << pso->view_instance_count) - 1u;
   uint32_t vi_bits = pso->view_instance_masking
                         ? (cmd->view_instance_mask & all_bits)
                         : all_bits;
   if (vi_bits == 0)
      return false;
   uint32_t vk_mask = 0;
   for (uint32_t i = 0; i < pso->view_instance_count; i++) {
      if (vi_bits & (1u << i))
         vk_mask |= (1u << pso->view_rt_layers[i]);
   }
   *out_vk_mask = vk_mask;
   return true;
}

static bool
dispatch_buf_copy_or_cut16(struct aurora_d3d12_cmdlist *cmd,
                           VkBuffer dst_buf, VkDeviceSize dst_off,
                           VkBuffer src_buf, VkDeviceSize src_off,
                           uint32_t src_word_off,
                           uint32_t word_count,
                           uint32_t mode)
{
   struct aurora_d3d12_device *dev = cmd->dev;
   if (!word_count || !ensure_uav_clear_pipelines(dev) ||
       !dev->uav_clear.pipe_buf_copy_or_cut16)
      return false;

   VkDescriptorSet dset = alloc_dset(dev, cmd->alloc, dev->uav_clear.dsl_buf2,
                                     false, 0, 2);
   if (!dset)
      return false;

   VkDescriptorBufferInfo bi[2] = {
      { .buffer = dst_buf, .offset = dst_off, .range = VK_WHOLE_SIZE },
      { .buffer = src_buf, .offset = src_off, .range = VK_WHOLE_SIZE },
   };
   VkWriteDescriptorSet wd[2] = {
      {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = dset,
         .dstBinding = 0,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
         .pBufferInfo = &bi[0],
      },
      {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = dset,
         .dstBinding = 1,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
         .pBufferInfo = &bi[1],
      },
   };
   dev->vkt->UpdateDescriptorSets(dev->vk_device, 2, wd, 0, NULL);

   uint32_t pc[3] = { src_word_off, word_count, mode };
   dev->vkt->CmdBindPipeline(cmd->vk_cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                             dev->uav_clear.pipe_buf_copy_or_cut16);
   dev->vkt->CmdBindDescriptorSets(cmd->vk_cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                   dev->uav_clear.layout_buf2, 0, 1, &dset,
                                   0, NULL);
   cmd->bound_dsets[1].layout = VK_NULL_HANDLE;
   cmd->bound_dsets[1].set0_pso = NULL;
   dev->vkt->CmdPushConstants(cmd->vk_cmd, dev->uav_clear.layout_buf2,
                              VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), pc);
   dev->vkt->CmdDispatch(cmd->vk_cmd, (word_count + 63u) / 64u, 1, 1);
   return true;
}

static void
begin_render_pass_if_needed_vi(struct aurora_d3d12_cmdlist *cmd, int single_vi)
{
   if (!cmd || !cmd->vk_cmd)
      return;

   uint32_t view_mask = 0;
   if (single_vi >= 0 && cmd->pso &&
       (uint32_t)single_vi < cmd->pso->view_instance_count) {
      view_mask = 1u << cmd->pso->view_rt_layers[single_vi];
   } else {
      cmd_resolve_view_mask(cmd, &view_mask);
   }

   if (cmd->in_render_pass) {
      if (!cmd->in_explicit_render_pass && cmd->active_view_mask != view_mask)
         end_render_pass_if_active(cmd);
      else
         return;
   }

   flush_pending_uav_barrier_for_gfx(cmd);

   uint32_t w = 0, h = 0, layers = 1;
   VkRenderingAttachmentInfo colors[AURORA_D3D12_MAX_RTVS];
   memset(colors, 0, sizeof(colors));
   uint32_t rtv_w[AURORA_D3D12_MAX_RTVS] = { 0 };
   uint32_t rtv_h[AURORA_D3D12_MAX_RTVS] = { 0 };
   uint32_t rtv_layers[AURORA_D3D12_MAX_RTVS] = { 0 };

   AcquireSRWLockShared(&cmd->dev->res_lock);
   for (uint32_t i = 0; i < cmd->num_rtvs; i++) {
      struct aurora_d3d12_descriptor *d = &cmd->rtvs[i];
      struct aurora_d3d12_resource *rt_res = aurora_d3d12_res_ref_live(d->res_ref);
      colors[i].sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
      if (rt_res && rt_res->vk_image && d->vk_image_view) {
         alloc_retain_view(cmd->alloc, d->view_ref);
         rtv_w[i] = mip_dim(rt_res->desc.Width, d->mip_slice);
         rtv_h[i] = mip_dim(rt_res->desc.Height, d->mip_slice);
         rtv_layers[i] = d->array_size ? d->array_size : 1u;
         if (w == 0) {
            w = rtv_w[i];
            h = rtv_h[i];
            layers = rtv_layers[i];
         }
         colors[i].imageView = d->vk_image_view;
         colors[i].imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
         colors[i].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
         colors[i].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
      } else {
         colors[i].imageView = VK_NULL_HANDLE;
         colors[i].imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
         colors[i].loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
         colors[i].storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
      }
   }

   VkRenderingAttachmentInfo depth_att, stencil_att;
   memset(&depth_att, 0, sizeof(depth_att));
   memset(&stencil_att, 0, sizeof(stencil_att));
   bool bind_depth = false, bind_stencil = false;
   bool dsv_ro_d = false, dsv_ro_s = false;
   VkImageLayout dsv_layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
   uint32_t dsv_w = 0, dsv_h = 0, dsv_layers = 1;
   struct aurora_d3d12_resource *dsv_res =
      cmd->has_dsv ? aurora_d3d12_res_ref_live(cmd->dsv.res_ref) : NULL;
   if (dsv_res && cmd->dsv.vk_image_view) {
      alloc_retain_view(cmd->alloc, cmd->dsv.view_ref);
      dsv_w = mip_dim(dsv_res->desc.Width, cmd->dsv.mip_slice);
      dsv_h = mip_dim(dsv_res->desc.Height, cmd->dsv.mip_slice);
      dsv_layers = cmd->dsv.array_size ? cmd->dsv.array_size : 1u;
      if (w == 0) {
         w = dsv_w;
         h = dsv_h;
         layers = dsv_layers;
      }
      bool has_s = res_has_stencil_vk(dsv_res);
      dsv_ro_d = (cmd->dsv.dsv_flags & D3D12DDI_CREATE_DSV_FLAG_READ_ONLY_DEPTH) != 0;
      dsv_ro_s = has_s &&
                 ((cmd->dsv.dsv_flags & D3D12DDI_CREATE_DSV_FLAG_READ_ONLY_STENCIL) != 0);
      if (dsv_ro_d && (!has_s || dsv_ro_s))
         dsv_layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
      else if (dsv_ro_d && has_s && !dsv_ro_s)
         dsv_layout = VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL;
      else if (!dsv_ro_d && has_s && dsv_ro_s)
         dsv_layout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL;
      else
         dsv_layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;

      depth_att.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
      depth_att.imageView = cmd->dsv.vk_image_view;
      depth_att.imageLayout = dsv_layout;
      depth_att.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
      depth_att.storeOp = dsv_ro_d ? VK_ATTACHMENT_STORE_OP_NONE
                                   : VK_ATTACHMENT_STORE_OP_STORE;
      bind_depth = true;
      if (has_s) {
         stencil_att = depth_att;
         stencil_att.storeOp = dsv_ro_s ? VK_ATTACHMENT_STORE_OP_NONE
                                        : VK_ATTACHMENT_STORE_OP_STORE;
         bind_stencil = true;
      }
   }

   /* Fold matching full-surface pending clears directly into LOAD_OP_CLEAR so
    * TBDR skips the standalone clear render pass + RAM round-trip, and flush
    * any unconsumed clears right before opening this render pass. */
   if (cmd->num_pending_clears > 0) {
      struct aurora_d3d12_pending_clear saved[AURORA_D3D12_MAX_PENDING_CLEARS];
      uint32_t cnt = cmd->num_pending_clears;
      memcpy(saved, cmd->pending_clears, cnt * sizeof(saved[0]));
      cmd->num_pending_clears = 0;

      uint32_t folded_mask = 0;
      if (view_mask == 0 && w > 0 && h > 0) {
         for (uint32_t k = 0; k < cnt; k++) {
            const struct aurora_d3d12_pending_clear *p = &saved[k];
            if (!p->is_dsv) {
               for (uint32_t i = 0; i < cmd->num_rtvs; i++) {
                  if (colors[i].imageView == p->desc.vk_image_view &&
                      rtv_w[i] == w && rtv_h[i] == h && rtv_layers[i] == layers) {
                     colors[i].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
                     colors[i].clearValue.color = p->color;
                     folded_mask |= (1u << k);
                     break;
                  }
               }
            } else if (bind_depth &&
                       depth_att.imageView == p->desc.vk_image_view &&
                       dsv_w == w && dsv_h == h && dsv_layers == layers &&
                       (!p->clear_depth || !dsv_ro_d) &&
                       (!p->clear_stencil || !dsv_ro_s)) {
               if (p->clear_depth) {
                  depth_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
                  depth_att.clearValue.depthStencil.depth = p->depth;
               }
               if (p->clear_stencil && bind_stencil) {
                  stencil_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
                  stencil_att.clearValue.depthStencil.stencil = p->stencil;
               }
               folded_mask |= (1u << k);
            }
         }
      }
      for (uint32_t k = 0; k < cnt; k++) {
         if (!(folded_mask & (1u << k)))
            flush_one_pending_clear_locked(cmd, &saved[k]);
      }
   }

   for (uint32_t i = 0; i < cmd->num_rtvs; i++) {
      struct aurora_d3d12_descriptor *d = &cmd->rtvs[i];
      struct aurora_d3d12_resource *rt_res = aurora_d3d12_res_ref_live(d->res_ref);
      if (rt_res && rt_res->vk_image && d->vk_image_view)
         transition_image(cmd, rt_res, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
   }
   if (dsv_res && cmd->dsv.vk_image_view) {
      transition_image(cmd, dsv_res, dsv_layout);
   }

   /* Attachmentless (UAV-only) rendering: derive renderArea from viewports/scissors */
   if (w == 0 || h == 0) {
      uint32_t max_w = 0, max_h = 0;
      for (uint32_t i = 0; i < cmd->num_viewports; i++) {
         float ex = cmd->viewports[i].TopLeftX + cmd->viewports[i].Width;
         float ey = cmd->viewports[i].TopLeftY + cmd->viewports[i].Height;
         if (ex > (float)max_w) max_w = (uint32_t)ex;
         if (ey > (float)max_h) max_h = (uint32_t)ey;
      }
      for (uint32_t i = 0; i < cmd->num_scissors; i++) {
         if (cmd->scissors[i].right > (LONG)max_w) max_w = (uint32_t)cmd->scissors[i].right;
         if (cmd->scissors[i].bottom > (LONG)max_h) max_h = (uint32_t)cmd->scissors[i].bottom;
      }
      w = max_w ? max_w : 16384u;
      h = max_h ? max_h : 16384u;
      if (w > 16384u) w = 16384u;
      if (h > 16384u) h = 16384u;
   }

   VkRenderingInfo ri = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = { { 0, 0 }, { w, h } },
      .layerCount = view_mask ? 1u : (layers ? layers : 1u),
      .viewMask = view_mask,
      .colorAttachmentCount = cmd->num_rtvs,
      .pColorAttachments = cmd->num_rtvs ? colors : NULL,
      .pDepthAttachment = bind_depth ? &depth_att : NULL,
      .pStencilAttachment = bind_stencil ? &stencil_att : NULL,
   };

   cmd->dev->vkt->CmdBeginRendering(cmd->vk_cmd, &ri);
   ReleaseSRWLockShared(&cmd->dev->res_lock);
   cmd->in_render_pass = true;
   cmd->active_view_mask = view_mask;
}

static VkPrimitiveTopology
conv_topology(D3D12DDI_PRIMITIVE_TOPOLOGY t, bool *out_is_strip)
{
   if (out_is_strip) *out_is_strip = false;
   if (t >= D3D12DDI_PRIMITIVE_TOPOLOGY_1_CONTROL_POINT_PATCHLIST &&
       t <= D3D12DDI_PRIMITIVE_TOPOLOGY_32_CONTROL_POINT_PATCHLIST)
      return VK_PRIMITIVE_TOPOLOGY_PATCH_LIST;
   switch (t) {
   case D3D12DDI_PRIMITIVE_TOPOLOGY_POINTLIST:
      return VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
   case D3D12DDI_PRIMITIVE_TOPOLOGY_LINELIST:
      return VK_PRIMITIVE_TOPOLOGY_LINE_LIST;
   case D3D12DDI_PRIMITIVE_TOPOLOGY_LINESTRIP:
      if (out_is_strip) *out_is_strip = true;
      return VK_PRIMITIVE_TOPOLOGY_LINE_STRIP;
   case D3D12DDI_PRIMITIVE_TOPOLOGY_TRIANGLELIST:
      return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
   case D3D12DDI_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP:
      if (out_is_strip) *out_is_strip = true;
      return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
   case D3D12DDI_PRIMITIVE_TOPOLOGY_TRIANGLEFAN:
      return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN;
   case D3D12DDI_PRIMITIVE_TOPOLOGY_LINELIST_ADJ:
      return VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY;
   case D3D12DDI_PRIMITIVE_TOPOLOGY_LINESTRIP_ADJ:
      if (out_is_strip) *out_is_strip = true;
      return VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY;
   case D3D12DDI_PRIMITIVE_TOPOLOGY_TRIANGLELIST_ADJ:
      return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY;
   case D3D12DDI_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP_ADJ:
      if (out_is_strip) *out_is_strip = true;
      return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY;
   default:
      return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
   }
}

/* =========================================================================
 * Deferred UPDATE_AFTER_BIND Descriptor Materialization
 * (fixes test_update_descriptor_heap_after_closing_command_list + bindless arrays)
 * ========================================================================= */
static uint32_t
compute_table_elem_count(const struct aurora_d3d12_pso_binding *b,
                         struct aurora_d3d12_desc_heap *heap,
                         uint64_t table_gpu_va)
{
   if (!b->is_unbounded)
      return b->count ? b->count : 1u;
   if (!heap || !heap->slots || table_gpu_va < heap->gpu_base)
      return 1u;
   uint64_t base_idx = (table_gpu_va - heap->gpu_base) / AURORA_D3D12_DESCRIPTOR_SIZE +
                       b->table_offset;
   if (base_idx >= heap->num_descriptors)
      return 1u;
   uint64_t avail = heap->num_descriptors - base_idx;
   if (avail > b->count)
      avail = b->count;
   return avail ? (uint32_t)avail : 1u;
}

static uint32_t
compute_bindless_alloc_count(struct aurora_d3d12_device *dev,
                             const struct aurora_d3d12_pso_binding *b,
                             struct aurora_d3d12_desc_heap *heap,
                             uint64_t table_gpu_va)
{
   (void)dev;
   /* Allocate the full reachable descriptor count (already capped by
    * b->count <= AURORA_D3D12_MAX_BINDLESS_COUNT) so descriptors written
    * between Close() and ExecuteCommandLists() are never truncated.
    * materialize_bindless_entry() skips untouched heap tails via
    * max_written_plus1 and incremental chunk generations. */
   return compute_table_elem_count(b, heap, table_gpu_va);
}

static void
materialize_table_binding_range(struct aurora_d3d12_device *dev,
                                struct aurora_d3d12_cmdalloc *alloc,
                                VkDescriptorSet dset,
                                uint32_t vk_binding,
                                VkDescriptorType vk_type,
                                uint32_t image_dim,
                                bool is_uav_counter,
                                bool is_direct_heap,
                                struct aurora_d3d12_desc_heap *heap,
                                uint64_t table_gpu_va,
                                uint32_t table_offset,
                                uint32_t dst_elem_offset,
                                uint32_t cnt)
{
   if (!dev || !dset || cnt == 0)
      return;

   bool has_null = dev->vk_caps.null_descriptor;
   VkWriteDescriptorSet w;
   memset(&w, 0, sizeof(w));
   w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
   w.dstSet = dset;
   w.dstBinding = vk_binding;
   w.dstArrayElement = dst_elem_offset;
   w.descriptorType = vk_type;

   uint32_t base_off = table_offset + dst_elem_offset;

   if (vk_type == VK_DESCRIPTOR_TYPE_SAMPLER) {
      VkDescriptorImageInfo stack_ii[64];
      VkDescriptorImageInfo *ii = (cnt <= 64) ? stack_ii
         : (VkDescriptorImageInfo *)calloc(cnt, sizeof(*ii));
      if (!ii) return;
      int cur_shard = -1;
      for (uint32_t k = 0; k < cnt; k++) {
         struct aurora_d3d12_descriptor *slot = heap
            ? aurora_d3d12_resolve_gpu_desc(
                 heap, table_gpu_va + (uint64_t)(base_off + k) *
                                         AURORA_D3D12_DESCRIPTOR_SIZE)
            : NULL;
         if (slot) {
            int shard = (int)aurora_d3d12_desc_slot_shard(slot);
            if (shard != cur_shard) {
               if (cur_shard >= 0)
                  ReleaseSRWLockShared(&dev->desc_slot_locks[cur_shard].lock);
               AcquireSRWLockShared(&dev->desc_slot_locks[shard].lock);
               cur_shard = shard;
            }
         }
         if (slot && slot->vk_sampler) {
            ii[k].sampler = slot->vk_sampler;
            alloc_retain_view(alloc, slot->view_ref);
         } else {
            ii[k].sampler = dev->default_sampler;
         }
      }
      if (cur_shard >= 0)
         ReleaseSRWLockShared(&dev->desc_slot_locks[cur_shard].lock);
      w.descriptorCount = cnt;
      w.pImageInfo = ii;
      dev->vkt->UpdateDescriptorSets(dev->vk_device, 1, &w, 0, NULL);
      if (ii != stack_ii) free(ii);
   } else if (vk_type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER ||
              vk_type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER) {
      VkDescriptorBufferInfo stack_bi[64];
      VkDescriptorBufferInfo *bi = (cnt <= 64) ? stack_bi
         : (VkDescriptorBufferInfo *)calloc(cnt, sizeof(*bi));
      if (!bi) return;
      bool any_valid = false;
      AcquireSRWLockShared(&dev->res_lock);
      int cur_shard = -1;
      for (uint32_t k = 0; k < cnt; k++) {
         struct aurora_d3d12_descriptor *slot = heap
            ? aurora_d3d12_resolve_gpu_desc(
                 heap, table_gpu_va + (uint64_t)(base_off + k) *
                                         AURORA_D3D12_DESCRIPTOR_SIZE)
            : NULL;
         if (slot) {
            int shard = (int)aurora_d3d12_desc_slot_shard(slot);
            if (shard != cur_shard) {
               if (cur_shard >= 0)
                  ReleaseSRWLockShared(&dev->desc_slot_locks[cur_shard].lock);
               AcquireSRWLockShared(&dev->desc_slot_locks[shard].lock);
               cur_shard = shard;
            }
         }
         struct aurora_d3d12_resource *res = NULL;
         uint64_t off = 0, range = VK_WHOLE_SIZE;
         if (slot) {
            if (is_uav_counter) {
               res = aurora_d3d12_res_ref_live(slot->counter_res_ref);
               off = slot->counter_offset;
               range = VK_WHOLE_SIZE;
            } else if (!is_direct_heap ||
                       vk_type != VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER ||
                       slot->kind == AURORA_DESC_CBV) {
               res = aurora_d3d12_res_ref_live(slot->res_ref);
               off = slot->byte_offset;
               range = slot->byte_size ? slot->byte_size : VK_WHOLE_SIZE;
            }
         }
         if (res && res->vk_buffer) {
            if (range != VK_WHOLE_SIZE && res->vk_buffer_size > off &&
                off + range > res->vk_buffer_size) {
               range = res->vk_buffer_size - off;
            }
            bi[k].buffer = res->vk_buffer;
            bi[k].offset = off;
            bi[k].range = range;
            any_valid = true;
         } else if (has_null) {
            bi[k].buffer = VK_NULL_HANDLE;
            bi[k].offset = 0;
            bi[k].range = VK_WHOLE_SIZE;
            any_valid = true;
         } else if (dev->zero_buf) {
            bi[k].buffer = dev->zero_buf;
            bi[k].offset = 0;
            bi[k].range = 256;
            any_valid = true;
         }
      }
      if (cur_shard >= 0)
         ReleaseSRWLockShared(&dev->desc_slot_locks[cur_shard].lock);
      if (any_valid) {
         w.descriptorCount = cnt;
         w.pBufferInfo = bi;
         dev->vkt->UpdateDescriptorSets(dev->vk_device, 1, &w, 0, NULL);
      }
      ReleaseSRWLockShared(&dev->res_lock);
      if (bi != stack_bi) free(bi);
   } else if (vk_type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE ||
              vk_type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE) {
      VkDescriptorImageInfo stack_ii[64];
      struct aurora_d3d12_view_ref *stack_vr[64];
      VkDescriptorImageInfo *ii = (cnt <= 64) ? stack_ii
         : (VkDescriptorImageInfo *)calloc(cnt, sizeof(*ii));
      struct aurora_d3d12_view_ref **vrs = (cnt <= 64) ? stack_vr
         : (struct aurora_d3d12_view_ref **)calloc(cnt, sizeof(*vrs));
      if (!ii || !vrs) {
         if (ii && ii != stack_ii) free(ii);
         if (vrs && vrs != stack_vr) free(vrs);
         return;
      }
      if (cnt <= 64)
         memset(vrs, 0, cnt * sizeof(*vrs));
      bool any_valid = false;
      AcquireSRWLockShared(&dev->res_lock);
      int cur_shard = -1;
      for (uint32_t k = 0; k < cnt; k++) {
         struct aurora_d3d12_descriptor *slot = heap
            ? aurora_d3d12_resolve_gpu_desc(
                 heap, table_gpu_va + (uint64_t)(base_off + k) *
                                         AURORA_D3D12_DESCRIPTOR_SIZE)
            : NULL;
         if (slot) {
            int shard = (int)aurora_d3d12_desc_slot_shard(slot);
            if (shard != cur_shard) {
               if (cur_shard >= 0)
                  ReleaseSRWLockShared(&dev->desc_slot_locks[cur_shard].lock);
               AcquireSRWLockShared(&dev->desc_slot_locks[shard].lock);
               cur_shard = shard;
            }
         }
         struct aurora_d3d12_resource *res =
            slot ? aurora_d3d12_res_ref_live(slot->res_ref) : NULL;
         if (slot && res && slot->vk_image_view) {
            ii[k].imageView = slot->vk_image_view;
            vrs[k] = slot->view_ref;
            if (vk_type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE) {
               ii[k].imageLayout = VK_IMAGE_LAYOUT_GENERAL;
            } else if (res_is_ds_vk(res)) {
               ii[k].imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
            } else {
               ii[k].imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            }
            alloc_retain_view(alloc, slot->view_ref);
            any_valid = true;
         } else if (has_null) {
            ii[k].imageView = VK_NULL_HANDLE;
            ii[k].imageLayout = VK_IMAGE_LAYOUT_GENERAL;
            any_valid = true;
         }
      }
      if (cur_shard >= 0)
         ReleaseSRWLockShared(&dev->desc_slot_locks[cur_shard].lock);
      if (any_valid) {
         for (uint32_t k = 0; k < cnt; k++) {
            if (ii[k].imageView && vrs[k]) {
               ii[k].imageView = aurora_d3d12_view_ref_image_view(
                  vrs[k], ii[k].imageView, image_dim);
            }
         }
         w.descriptorCount = cnt;
         w.pImageInfo = ii;
         dev->vkt->UpdateDescriptorSets(dev->vk_device, 1, &w, 0, NULL);
      }
      ReleaseSRWLockShared(&dev->res_lock);
      if (ii != stack_ii) free(ii);
      if (vrs != stack_vr) free(vrs);
   } else if (vk_type == VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER ||
              vk_type == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER) {
      VkBufferView stack_bv[64];
      VkBufferView *bv = (cnt <= 64) ? stack_bv
         : (VkBufferView *)calloc(cnt, sizeof(*bv));
      if (!bv) return;
      bool any_valid = false;
      AcquireSRWLockShared(&dev->res_lock);
      int cur_shard = -1;
      for (uint32_t k = 0; k < cnt; k++) {
         struct aurora_d3d12_descriptor *slot = heap
            ? aurora_d3d12_resolve_gpu_desc(
                 heap, table_gpu_va + (uint64_t)(base_off + k) *
                                         AURORA_D3D12_DESCRIPTOR_SIZE)
            : NULL;
         if (slot) {
            int shard = (int)aurora_d3d12_desc_slot_shard(slot);
            if (shard != cur_shard) {
               if (cur_shard >= 0)
                  ReleaseSRWLockShared(&dev->desc_slot_locks[cur_shard].lock);
               AcquireSRWLockShared(&dev->desc_slot_locks[shard].lock);
               cur_shard = shard;
            }
         }
         struct aurora_d3d12_resource *res =
            slot ? aurora_d3d12_res_ref_live(slot->res_ref) : NULL;
         if (slot && res && slot->vk_buffer_view) {
            bv[k] = slot->vk_buffer_view;
            alloc_retain_view(alloc, slot->view_ref);
            any_valid = true;
         } else if (has_null) {
            bv[k] = VK_NULL_HANDLE;
            any_valid = true;
         } else if (dev->zero_buf_view_r32u) {
            bv[k] = dev->zero_buf_view_r32u;
            any_valid = true;
         }
      }
      if (cur_shard >= 0)
         ReleaseSRWLockShared(&dev->desc_slot_locks[cur_shard].lock);
      if (any_valid) {
         w.descriptorCount = cnt;
         w.pTexelBufferView = bv;
         dev->vkt->UpdateDescriptorSets(dev->vk_device, 1, &w, 0, NULL);
      }
      ReleaseSRWLockShared(&dev->res_lock);
      if (bv != stack_bv) free(bv);
   } else if (vk_type == VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR &&
              dev->vk_caps.ext_accel_struct) {
      VkAccelerationStructureKHR stack_as[8];
      uint64_t stack_va[8];
      VkAccelerationStructureKHR *as_arr = (cnt <= 8) ? stack_as
         : (VkAccelerationStructureKHR *)calloc(cnt, sizeof(*as_arr));
      uint64_t *as_vas = (cnt <= 8) ? stack_va
         : (uint64_t *)calloc(cnt, sizeof(*as_vas));
      if (!as_arr || !as_vas) {
         if (as_arr && as_arr != stack_as) free(as_arr);
         if (as_vas && as_vas != stack_va) free(as_vas);
         return;
      }
      int cur_shard = -1;
      for (uint32_t k = 0; k < cnt; k++) {
         struct aurora_d3d12_descriptor *slot = heap
            ? aurora_d3d12_resolve_gpu_desc(
                 heap, table_gpu_va + (uint64_t)(base_off + k) *
                                         AURORA_D3D12_DESCRIPTOR_SIZE)
            : NULL;
         if (slot) {
            int shard = (int)aurora_d3d12_desc_slot_shard(slot);
            if (shard != cur_shard) {
               if (cur_shard >= 0)
                  ReleaseSRWLockShared(&dev->desc_slot_locks[cur_shard].lock);
               AcquireSRWLockShared(&dev->desc_slot_locks[shard].lock);
               cur_shard = shard;
            }
         }
         /* Only RTAS SRVs: a heap-indexed AS binding (local root table,
          * ResourceDescriptorHeap) also sees buffer views' addresses. */
         as_vas[k] = (slot && slot->gpu_va && slot->kind == AURORA_DESC_SRV &&
                      slot->dimension ==
                         D3D12DDI_RD_RAYTRACING_ACCELERATION_STRUCTURE_0042)
            ? slot->gpu_va : 0u;
      }
      if (cur_shard >= 0)
         ReleaseSRWLockShared(&dev->desc_slot_locks[cur_shard].lock);
      for (uint32_t k = 0; k < cnt; k++) {
         as_arr[k] = as_vas[k]
            ? aurora_d3d12_find_accel_struct_by_va(dev, as_vas[k])
            : VK_NULL_HANDLE;
      }
      VkWriteDescriptorSetAccelerationStructureKHR as_w = {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR,
         .accelerationStructureCount = cnt,
         .pAccelerationStructures = as_arr,
      };
      w.pNext = &as_w;
      w.descriptorCount = cnt;
      dev->vkt->UpdateDescriptorSets(dev->vk_device, 1, &w, 0, NULL);
      if (as_arr != stack_as) free(as_arr);
      if (as_vas != stack_va) free(as_vas);
   }
}

static inline void
materialize_table_binding(struct aurora_d3d12_device *dev,
                          struct aurora_d3d12_cmdalloc *alloc,
                          VkDescriptorSet dset,
                          uint32_t vk_binding,
                          VkDescriptorType vk_type,
                          uint32_t image_dim,
                          bool is_uav_counter,
                          bool is_direct_heap,
                          struct aurora_d3d12_desc_heap *heap,
                          uint64_t table_gpu_va,
                          uint32_t table_offset,
                          uint32_t cnt)
{
   materialize_table_binding_range(dev, alloc, dset, vk_binding, vk_type,
                                   image_dim, is_uav_counter, is_direct_heap,
                                   heap, table_gpu_va, table_offset, 0u, cnt);
}

static void
materialize_bindless_entry(struct aurora_d3d12_device *dev,
                           struct aurora_d3d12_cmdalloc *alloc,
                           struct aurora_d3d12_desc_heap *heap,
                           uint32_t entry_idx)
{
   if (!dev || !dev->hk_ready || !heap)
      return;

   AcquireSRWLockExclusive(&heap->bindless_mat_lock);
   AcquireSRWLockShared(&heap->bindless_lock);
   if (entry_idx >= heap->bindless_entry_count) {
      ReleaseSRWLockShared(&heap->bindless_lock);
      ReleaseSRWLockExclusive(&heap->bindless_mat_lock);
      return;
   }
   struct aurora_d3d12_bindless_entry copy = heap->bindless_entries[entry_idx];
   ReleaseSRWLockShared(&heap->bindless_lock);

   if (!copy.dset) {
      ReleaseSRWLockExclusive(&heap->bindless_mat_lock);
      return;
   }

   AcquireSRWLockShared(&heap->gen_lock);
   uint64_t cur_gen = heap->write_gen;
   uint32_t max_w = heap->max_written_plus1;

   if (copy.materialized && copy.materialized_gen == cur_gen) {
      ReleaseSRWLockShared(&heap->gen_lock);
      ReleaseSRWLockExclusive(&heap->bindless_mat_lock);
      return;
   }

   uint32_t write_cnt = copy.var_count;
   uint64_t base_idx = 0;
   bool can_chunk_scan = false;
   if (heap->slots && copy.table_gpu_va >= heap->gpu_base) {
      base_idx =
         (copy.table_gpu_va - heap->gpu_base) / AURORA_D3D12_DESCRIPTOR_SIZE +
         copy.table_offset;
      uint64_t used = (max_w > base_idx) ? ((uint64_t)max_w - base_idx) : 0u;
      if (copy.vk_type != VK_DESCRIPTOR_TYPE_SAMPLER && dev->vk_caps.null_descriptor) {
         /* Non-sampler bindless sets are pre-zeroed by Borealis on allocation
          * (safe null descriptors), so skip untouched heap tails and empty chunks
          * even on the very first materialization! */
         if (used < write_cnt)
            write_cnt = (uint32_t)used;
      }
      if (heap->chunk_gens && write_cnt > 0 && base_idx < heap->num_descriptors &&
          (copy.materialized ||
           (copy.vk_type != VK_DESCRIPTOR_TYPE_SAMPLER && dev->vk_caps.null_descriptor))) {
         can_chunk_scan = true;
      }
   }

   if (can_chunk_scan) {
      uint32_t c = (uint32_t)(base_idx >> AURORA_DESC_CHUNK_SHIFT);
      uint64_t end_idx = base_idx + write_cnt;
      if (end_idx > heap->num_descriptors)
         end_idx = heap->num_descriptors;
      uint32_t last_chunk = (uint32_t)((end_idx - 1u) >> AURORA_DESC_CHUNK_SHIFT);
      if (last_chunk >= heap->num_chunks)
         last_chunk = heap->num_chunks - 1u;

      const uint64_t prev_gen = copy.materialized ? copy.materialized_gen : 0u;
      struct { uint32_t start; uint32_t count; } dirty_runs[256];
      const uint32_t max_runs = (uint32_t)(sizeof(dirty_runs) / sizeof(dirty_runs[0]));

      /* Process dirty chunks in waves of up to 256 coalesced runs so we NEVER
       * fall back to uploading clean/empty chunks and never hold desc_lock
       * across UpdateDescriptorSets (which acquires res_lock before desc_lock). */
      while (c <= last_chunk) {
         uint32_t dirty_run_count = 0;
         bool in_run = false;
         uint32_t run_start = 0, run_end = 0;

         for (; c <= last_chunk; c++) {
            uint64_t c_lo = (uint64_t)c << AURORA_DESC_CHUNK_SHIFT;
            uint64_t c_hi = c_lo + AURORA_DESC_CHUNK_SIZE;
            uint32_t elem_lo = (c_lo > base_idx) ? (uint32_t)(c_lo - base_idx) : 0u;
            uint32_t elem_hi = (c_hi < end_idx) ? (uint32_t)(c_hi - base_idx) : write_cnt;
            if (heap->chunk_gens[c] > prev_gen) {
               if (!in_run) {
                  run_start = elem_lo;
                  run_end = elem_hi;
                  in_run = true;
               } else {
                  run_end = elem_hi;
               }
            } else if (in_run) {
               dirty_runs[dirty_run_count].start = run_start;
               dirty_runs[dirty_run_count].count = run_end - run_start;
               dirty_run_count++;
               in_run = false;
               if (dirty_run_count == max_runs) {
                  c++;
                  break;
               }
            }
         }
         if (in_run) {
            dirty_runs[dirty_run_count].start = run_start;
            dirty_runs[dirty_run_count].count = run_end - run_start;
            dirty_run_count++;
         }
         ReleaseSRWLockShared(&heap->gen_lock);

         for (uint32_t r = 0; r < dirty_run_count; r++) {
            materialize_table_binding_range(
               dev, alloc, copy.dset, 0u,
               copy.vk_type, copy.image_dim,
               copy.is_uav_counter, copy.is_direct_heap,
               heap, copy.table_gpu_va,
               copy.table_offset, dirty_runs[r].start, dirty_runs[r].count);
         }

         if (c <= last_chunk)
            AcquireSRWLockShared(&heap->gen_lock);
      }
   } else {
      ReleaseSRWLockShared(&heap->gen_lock);
      if (write_cnt > 0) {
         materialize_table_binding_range(
            dev, alloc, copy.dset, 0u,
            copy.vk_type, copy.image_dim,
            copy.is_uav_counter, copy.is_direct_heap,
            heap, copy.table_gpu_va,
            copy.table_offset, 0u, write_cnt);
      }
   }

   AcquireSRWLockExclusive(&heap->bindless_lock);
   if (entry_idx < heap->bindless_entry_count) {
      heap->bindless_entries[entry_idx].materialized = true;
      heap->bindless_entries[entry_idx].materialized_gen = cur_gen;
      heap->bindless_entries[entry_idx].materialized_cnt = write_cnt;
   }
   ReleaseSRWLockExclusive(&heap->bindless_lock);
   ReleaseSRWLockExclusive(&heap->bindless_mat_lock);
}

static void
materialize_deferred_dset(struct aurora_d3d12_device *dev,
                          struct aurora_d3d12_cmdalloc *alloc,
                          const struct aurora_d3d12_deferred_dset *dd)
{
   struct aurora_d3d12_pso *pso = dd->pso;
   struct aurora_d3d12_rootsig *rs = dd->rs;
   if (!dev || !dev->hk_ready || !pso || !dd->dset || pso->num_bindings == 0)
      return;

   bool has_null = dev->vk_caps.null_descriptor;

   for (uint32_t i = 0; i < pso->num_bindings; i++) {
      const struct aurora_d3d12_pso_binding *b = &pso->bindings[i];
      if (b->vk_set != 0)
         continue;
      VkWriteDescriptorSet w;
      memset(&w, 0, sizeof(w));
      w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
      w.dstSet = dd->dset;
      w.dstBinding = b->vk_binding;
      w.descriptorType = b->vk_type;

      /* Static sampler */
      if (b->static_sampler_idx >= 0 && rs &&
          (uint32_t)b->static_sampler_idx < rs->num_static_samplers) {
         VkDescriptorImageInfo ii = {
            .sampler = rs->static_vk_samplers[b->static_sampler_idx]
                          ? rs->static_vk_samplers[b->static_sampler_idx]
                          : dev->default_sampler,
         };
         w.descriptorCount = 1;
         w.pImageInfo = &ii;
         dev->vkt->UpdateDescriptorSets(dev->vk_device, 1, &w, 0, NULL);
         continue;
      }

      bool is_direct_heap = (b->root_param_idx == AURORA_ROOT_PARAM_DIRECT_HEAP);
      if (!is_direct_heap && b->root_param_idx >= dd->num_roots)
         continue;

      const struct aurora_d3d12_root_binding *rb =
         is_direct_heap ? NULL : &dd->roots[b->root_param_idx];

      /* Root SRV naming a raytracing acceleration structure: an AS
       * descriptor, not a buffer one (RayQuery/TraceRay on a root SRV). */
      if (!is_direct_heap && b->table_offset == UINT32_MAX &&
          b->vk_type == VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR) {
         if (!dev->vk_caps.ext_accel_struct)
            continue;
         VkAccelerationStructureKHR root_as = rb->gpu_va
            ? aurora_d3d12_find_accel_struct_by_va(dev, rb->gpu_va)
            : VK_NULL_HANDLE;
         VkWriteDescriptorSetAccelerationStructureKHR root_as_w = {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR,
            .accelerationStructureCount = 1,
            .pAccelerationStructures = &root_as,
         };
         w.pNext = &root_as_w;
         w.descriptorCount = 1;
         dev->vkt->UpdateDescriptorSets(dev->vk_device, 1, &w, 0, NULL);
         continue;
      }

      /* Root CBV / SRV / UAV via raw GPU virtual address */
      if (!is_direct_heap && b->table_offset == UINT32_MAX) {
         VkDescriptorBufferInfo bi = { 0 };
         uint64_t off = 0;
         AcquireSRWLockShared(&dev->res_lock);
         struct aurora_d3d12_resource *res =
            rb->gpu_va ? aurora_d3d12_find_resource_by_va_locked(dev, rb->gpu_va, &off)
                       : NULL;
         struct aurora_d3d12_heap *root_heap = (res && res->heap) ? res->heap : NULL;
         bool root_is_uav = (b->range_type == D3D12DDI_DESCRIPTOR_RANGE_TYPE_UAV);
         bool do_update = true;
         if (res && res->vk_buffer) {
            bi.buffer = res->vk_buffer;
            bi.offset = off;
            bi.range = VK_WHOLE_SIZE;
         } else if (has_null) {
            bi.buffer = VK_NULL_HANDLE;
            bi.offset = 0;
            bi.range = VK_WHOLE_SIZE;
         } else if (dev->zero_buf) {
            bi.buffer = dev->zero_buf;
            bi.offset = 0;
            bi.range = 256;
         } else {
            do_update = false;
         }
         if (do_update) {
            w.descriptorCount = 1;
            w.pBufferInfo = &bi;
            dev->vkt->UpdateDescriptorSets(dev->vk_device, 1, &w, 0, NULL);
         }
         /* Perform heap promotion/write-watch demotion while still holding
          * res_lock shared so DestroyHeapAndResource() (which takes res_lock
          * exclusive in res_list_remove/heap_list_remove before freeing heap)
          * cannot free root_heap concurrently. */
         if (root_heap) {
            aurora_d3d12_heap_promote_cpu_write(root_heap);
            if (root_is_uav)
               aurora_d3d12_resource_note_gpu_write(res, off,
                                                    AURORA_WHOLE_RESOURCE);
         }
         ReleaseSRWLockShared(&dev->res_lock);
         continue;
      }

      /* Descriptor Table binding (or SM 6.6 ResourceDescriptorHeap / SamplerDescriptorHeap) */
      struct aurora_d3d12_desc_heap *heap =
         (b->vk_type == VK_DESCRIPTOR_TYPE_SAMPLER) ? dd->sampler_heap
                                                    : dd->cbv_heap;
      uint64_t table_gpu_va = is_direct_heap
                                 ? (heap ? heap->gpu_base : 0)
                                 : rb->gpu_va;
      uint32_t cnt = compute_table_elem_count(b, heap, table_gpu_va);
      if (cnt == 0)
         continue;

      materialize_table_binding(dev, alloc, dd->dset, b->vk_binding,
                                b->vk_type, b->image_dim,
                                b->is_uav_counter, is_direct_heap,
                                heap, table_gpu_va, b->table_offset, cnt);
   }
}

void
aurora_d3d12_flush_deferred_descriptors(struct aurora_d3d12_cmdlist *cmd)
{
   if (!cmd || !cmd->dev || !cmd->dev->hk_ready)
      return;
   for (uint32_t i = 0; i < cmd->used_bindless_count; i++) {
      materialize_bindless_entry(cmd->dev, cmd->alloc,
                                 cmd->used_bindless[i].heap,
                                 cmd->used_bindless[i].entry_idx);
   }
   for (uint32_t i = 0; i < cmd->deferred_dset_count; i++)
      materialize_deferred_dset(cmd->dev, cmd->alloc, &cmd->deferred_dsets[i]);
}

static void
cmd_record_used_bindless(struct aurora_d3d12_cmdlist *cmd,
                         struct aurora_d3d12_desc_heap *heap,
                         uint32_t idx)
{
   for (uint32_t i = 0; i < cmd->used_bindless_count; i++) {
      if (cmd->used_bindless[i].heap == heap &&
          cmd->used_bindless[i].entry_idx == idx)
         return;
   }
   if (cmd->used_bindless_count == cmd->used_bindless_cap) {
      uint32_t ncap = cmd->used_bindless_cap ? cmd->used_bindless_cap * 2u : 8u;
      struct aurora_d3d12_used_bindless *arr =
         (struct aurora_d3d12_used_bindless *)realloc(
            cmd->used_bindless, ncap * sizeof(*arr));
      if (!arr)
         return;
      cmd->used_bindless = arr;
      cmd->used_bindless_cap = ncap;
   }
   cmd->used_bindless[cmd->used_bindless_count++] =
      (struct aurora_d3d12_used_bindless){ .heap = heap, .entry_idx = idx };
}

static VkDescriptorSet
get_or_create_bindless_dset(struct aurora_d3d12_cmdlist *cmd,
                            const struct aurora_d3d12_pso_binding *b,
                            struct aurora_d3d12_desc_heap *heap,
                            uint64_t table_gpu_va,
                            uint32_t needed_count)
{
   struct aurora_d3d12_device *dev = cmd->dev;
   int bslot = aurora_d3d12_bindless_slot_for_type(b->vk_type);
   if (bslot < 0 || !dev->bindless_dsl[bslot])
      return VK_NULL_HANDLE;

   bool is_direct_heap = (b->root_param_idx == AURORA_ROOT_PARAM_DIRECT_HEAP);

   if (!heap) {
      /* Degenerate fallback when no descriptor heap is bound: 1-slot null set. */
      struct aurora_dset_type_counts counts;
      memset(&counts, 0, sizeof(counts));
      counts.total = 1u;
      switch (b->vk_type) {
      case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER: counts.ubo = 1u; break;
      case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER: counts.ssbo = 1u; break;
      case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE: counts.sampled_image = 1u; break;
      case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE: counts.storage_image = 1u; break;
      case VK_DESCRIPTOR_TYPE_SAMPLER: counts.sampler = 1u; break;
      case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER: counts.utb = 1u; break;
      case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER: counts.stb = 1u; break;
      case VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR: counts.accel = 1u; break;
      default: counts.ssbo = 1u; break;
      }
      VkDescriptorSet dset = alloc_dset_typed(dev, cmd->alloc, dev->bindless_dsl[bslot],
                                              true, 1u, &counts);
      if (dset) {
         materialize_table_binding(dev, cmd->alloc, dset, 0u, b->vk_type, b->image_dim,
                                   b->is_uav_counter, is_direct_heap,
                                   NULL, table_gpu_va, b->table_offset, 1u);
      }
      return dset;
   }

   /* Fast path: shared read lookup in persistent per-heap bindless cache. */
   AcquireSRWLockShared(&heap->bindless_lock);
   for (uint32_t i = 0; i < heap->bindless_entry_count; i++) {
      const struct aurora_d3d12_bindless_entry *e = &heap->bindless_entries[i];
      if (e->table_gpu_va == table_gpu_va &&
          e->table_offset == b->table_offset &&
          e->vk_type == b->vk_type &&
          e->image_dim == b->image_dim &&
          e->is_uav_counter == b->is_uav_counter &&
          e->is_direct_heap == is_direct_heap &&
          e->var_count >= needed_count &&
          e->dset != VK_NULL_HANDLE) {
         VkDescriptorSet found = e->dset;
         ReleaseSRWLockShared(&heap->bindless_lock);
         cmd_record_used_bindless(cmd, heap, i);
         return found;
      }
   }
   ReleaseSRWLockShared(&heap->bindless_lock);

   struct aurora_dset_type_counts counts;
   memset(&counts, 0, sizeof(counts));
   counts.total = needed_count;
   switch (b->vk_type) {
   case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER: counts.ubo = needed_count; break;
   case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER: counts.ssbo = needed_count; break;
   case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE: counts.sampled_image = needed_count; break;
   case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE: counts.storage_image = needed_count; break;
   case VK_DESCRIPTOR_TYPE_SAMPLER: counts.sampler = needed_count; break;
   case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER: counts.utb = needed_count; break;
   case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER: counts.stb = needed_count; break;
   case VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR: counts.accel = needed_count; break;
   default: counts.ssbo = needed_count; break;
   }

   /* Slow path (runs once per unique bindless table per heap lifetime):
    * double-check under exclusive lock before allocating from heap pools. */
   AcquireSRWLockExclusive(&heap->bindless_lock);
   for (uint32_t i = 0; i < heap->bindless_entry_count; i++) {
      const struct aurora_d3d12_bindless_entry *e = &heap->bindless_entries[i];
      if (e->table_gpu_va == table_gpu_va &&
          e->table_offset == b->table_offset &&
          e->vk_type == b->vk_type &&
          e->image_dim == b->image_dim &&
          e->is_uav_counter == b->is_uav_counter &&
          e->is_direct_heap == is_direct_heap &&
          e->var_count >= needed_count &&
          e->dset != VK_NULL_HANDLE) {
         VkDescriptorSet found = e->dset;
         ReleaseSRWLockExclusive(&heap->bindless_lock);
         cmd_record_used_bindless(cmd, heap, i);
         return found;
      }
   }

   VkDescriptorSet dset = alloc_dset_from_heap_pools_locked(
      dev, heap, dev->bindless_dsl[bslot], needed_count, &counts);
   if (!dset) {
      ReleaseSRWLockExclusive(&heap->bindless_lock);
      aurora_d3d12_log("AllocateDescriptorSets failed for bindless type=%d cnt=%u",
                       (int)b->vk_type, needed_count);
      return VK_NULL_HANDLE;
   }

   if (heap->bindless_entry_count == heap->bindless_entry_cap) {
      uint32_t ncap = heap->bindless_entry_cap ? heap->bindless_entry_cap * 2u : 8u;
      struct aurora_d3d12_bindless_entry *arr =
         (struct aurora_d3d12_bindless_entry *)realloc(
            heap->bindless_entries, ncap * sizeof(*arr));
      if (!arr) {
         ReleaseSRWLockExclusive(&heap->bindless_lock);
         materialize_table_binding(dev, cmd->alloc, dset, 0u, b->vk_type, b->image_dim,
                                   b->is_uav_counter, is_direct_heap,
                                   heap, table_gpu_va, b->table_offset, needed_count);
         return dset;
      }
      heap->bindless_entries = arr;
      heap->bindless_entry_cap = ncap;
   }
   uint32_t idx = heap->bindless_entry_count;
   heap->bindless_entries[idx] = (struct aurora_d3d12_bindless_entry){
      .heap = heap,
      .table_gpu_va = table_gpu_va,
      .table_offset = b->table_offset,
      .vk_type = b->vk_type,
      .image_dim = b->image_dim,
      .is_uav_counter = b->is_uav_counter,
      .is_direct_heap = is_direct_heap,
      .var_count = needed_count,
      .dset = dset,
      .materialized = false,
      .materialized_gen = 0,
      .materialized_cnt = 0,
   };
   __atomic_store_n(&heap->bindless_entry_count, idx + 1u, __ATOMIC_RELEASE);
   ReleaseSRWLockExclusive(&heap->bindless_lock);
   cmd_record_used_bindless(cmd, heap, idx);
   return dset;
}

static void
bind_pso_resources_common(struct aurora_d3d12_cmdlist *cmd,
                          struct aurora_d3d12_pso *pso,
                          struct aurora_d3d12_rootsig *rs,
                          struct aurora_d3d12_root_binding *roots,
                          VkPipelineBindPoint bind_point,
                          VkShaderStageFlags pc_stages)
{
   struct aurora_d3d12_device *dev = cmd->dev;
   if (!pso || !pso->vk_layout)
      return;

   /* 1. Push root constants (full 64-DWORD / 256B D3D12 limit) */
   if (rs && pso->push_constant_bytes > 0) {
      uint32_t pc_buf[AURORA_D3D12_MAX_ROOT_DWORDS];
      memset(pc_buf, 0, sizeof(pc_buf));
      for (uint32_t p = 0; p < rs->num_params && p < AURORA_D3D12_MAX_ROOT_PARAMS; p++) {
         if (rs->params[p].type == D3D12DDI_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS) {
            uint32_t off = rs->params[p].push_offset_dwords;
            uint32_t cnt = rs->params[p].num_32bit_values;
            if (off + cnt <= AURORA_D3D12_MAX_ROOT_DWORDS &&
                cnt <= AURORA_D3D12_MAX_ROOT_DWORDS)
               memcpy(&pc_buf[off], roots[p].constants, cnt * 4u);
         }
      }
      dev->vkt->CmdPushConstants(cmd->vk_cmd, pso->vk_layout, pc_stages, 0,
                                 pso->push_constant_bytes, pc_buf);
   }

   /* 2. Bind Set 0 (small per-draw bindings) and Sets 1..N (cached bindless) */
   if (pso->num_bindings == 0)
      return;

   uint32_t bp_idx = (bind_point == VK_PIPELINE_BIND_POINT_COMPUTE) ? 1u
                   : (bind_point == VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR) ? 2u
                   : 0u;
   struct aurora_d3d12_bound_dset_state *bs = &cmd->bound_dsets[bp_idx];

   uint32_t nroots = rs ? rs->num_params : 0;
   if (nroots > AURORA_D3D12_MAX_ROOT_PARAMS)
      nroots = AURORA_D3D12_MAX_ROOT_PARAMS;

   VkDescriptorSet sets[1u + AURORA_D3D12_MAX_BINDLESS_SETS];
   uint32_t total_sets = 1u + pso->num_bindless_sets;

   /* Set 0: empty_dset if no Set-0 bindings; otherwise deduplicate against last
    * bound Set-0 snapshot when PSO, referenced root VAs, and heaps match. */
   if (pso->set0_binding_count == 0) {
      sets[0] = dev->empty_dset;
      bs->set0_pso = NULL;
   } else {
      bool set0_same = dev->vk_caps.descriptor_indexing &&
                       (bs->set0_pso == pso && bs->sets[0] != VK_NULL_HANDLE);
      if (set0_same && pso->set0_uses_cbv_heap && bs->set0_cbv_heap != cmd->cbv_heap)
         set0_same = false;
      if (set0_same && pso->set0_uses_sampler_heap && bs->set0_sampler_heap != cmd->sampler_heap)
         set0_same = false;
      if (set0_same) {
         uint64_t mask = pso->set0_root_param_mask;
         while (mask) {
            unsigned p = (unsigned)__builtin_ctzll(mask);
            mask &= mask - 1u;
            uint64_t cur_va = (p < nroots) ? roots[p].gpu_va : 0u;
            if (bs->set0_root_vas[p] != cur_va) {
               set0_same = false;
               break;
            }
         }
      }

      if (set0_same) {
         sets[0] = bs->sets[0];
      } else {
         if (!pso->vk_dsl)
            return;
         bool has_var = false;
         uint32_t var_count = 0;
         struct aurora_dset_type_counts counts;
         memset(&counts, 0, sizeof(counts));
         for (uint32_t i = 0; i < pso->num_bindings; i++) {
            const struct aurora_d3d12_pso_binding *b = &pso->bindings[i];
            if (b->vk_set != 0)
               continue;
            uint32_t cnt;
            if (b->vk_binding == pso->set0_binding_count - 1u &&
                b->is_unbounded && dev->vk_caps.descriptor_indexing) {
               has_var = true;
               struct aurora_d3d12_desc_heap *h =
                  (b->vk_type == VK_DESCRIPTOR_TYPE_SAMPLER) ? cmd->sampler_heap : cmd->cbv_heap;
               uint64_t gva = (b->root_param_idx == AURORA_ROOT_PARAM_DIRECT_HEAP)
                                 ? (h ? h->gpu_base : 0)
                                 : ((b->root_param_idx < AURORA_D3D12_MAX_ROOT_PARAMS)
                                       ? roots[b->root_param_idx].gpu_va : 0);
               var_count = compute_table_elem_count(b, h, gva);
               cnt = var_count;
            } else {
               cnt = b->count;
            }
            counts.total += cnt;
            switch (b->vk_type) {
            case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER: counts.ubo += cnt; break;
            case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER: counts.ssbo += cnt; break;
            case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE: counts.sampled_image += cnt; break;
            case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE: counts.storage_image += cnt; break;
            case VK_DESCRIPTOR_TYPE_SAMPLER: counts.sampler += cnt; break;
            case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER: counts.utb += cnt; break;
            case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER: counts.stb += cnt; break;
            case VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR: counts.accel += cnt; break;
            default: counts.ssbo += cnt; break;
            }
         }

         VkDescriptorSet dset = alloc_dset_typed(dev, cmd->alloc, pso->vk_dsl,
                                                 has_var, var_count, &counts);
         if (!dset) {
            aurora_d3d12_log("AllocateDescriptorSets failed for PSO=%p", pso);
            return;
         }

         struct aurora_d3d12_deferred_dset snap = {
            .dset = dset,
            .pso = pso,
            .rs = rs,
            .cbv_heap = cmd->cbv_heap,
            .sampler_heap = cmd->sampler_heap,
            .num_roots = nroots,
            .roots = NULL,
         };
         if (nroots > 0) {
            snap.roots = (struct aurora_d3d12_root_binding *)malloc(
               nroots * sizeof(*snap.roots));
            if (snap.roots)
               memcpy(snap.roots, roots, nroots * sizeof(*snap.roots));
            else
               snap.num_roots = 0;
         }

         if (dev->vk_caps.descriptor_indexing) {
            if (cmd->deferred_dset_count == cmd->deferred_dset_cap) {
               uint32_t ncap = cmd->deferred_dset_cap ? cmd->deferred_dset_cap * 2u : 16u;
               struct aurora_d3d12_deferred_dset *arr =
                  (struct aurora_d3d12_deferred_dset *)realloc(
                     cmd->deferred_dsets, ncap * sizeof(*arr));
               if (arr) {
                  cmd->deferred_dsets = arr;
                  cmd->deferred_dset_cap = ncap;
               }
            }
            if (cmd->deferred_dset_count < cmd->deferred_dset_cap) {
               cmd->deferred_dsets[cmd->deferred_dset_count++] = snap;
            } else {
               materialize_deferred_dset(dev, cmd->alloc, &snap);
               free(snap.roots);
            }
         } else {
            materialize_deferred_dset(dev, cmd->alloc, &snap);
            free(snap.roots);
         }

         sets[0] = dset;
         bs->set0_pso = pso;
         bs->set0_cbv_heap = cmd->cbv_heap;
         bs->set0_sampler_heap = cmd->sampler_heap;
         uint64_t mask = pso->set0_root_param_mask;
         while (mask) {
            unsigned p = (unsigned)__builtin_ctzll(mask);
            mask &= mask - 1u;
            bs->set0_root_vas[p] = (p < nroots) ? roots[p].gpu_va : 0u;
         }
      }
   }

   /* Sets 1..N: canonical shared bindless descriptor sets cached on cmd->alloc. */
   for (uint32_t k = 0; k < pso->num_bindless_sets; k++) {
      const struct aurora_d3d12_pso_binding *b =
         &pso->bindings[pso->bindless_binding_idx[k]];
      struct aurora_d3d12_desc_heap *h =
         (b->vk_type == VK_DESCRIPTOR_TYPE_SAMPLER) ? cmd->sampler_heap : cmd->cbv_heap;
      bool is_direct_heap = (b->root_param_idx == AURORA_ROOT_PARAM_DIRECT_HEAP);
      uint64_t table_gpu_va = is_direct_heap
                                 ? (h ? h->gpu_base : 0u)
                                 : ((b->root_param_idx < nroots)
                                       ? roots[b->root_param_idx].gpu_va : 0u);
      uint32_t needed = compute_bindless_alloc_count(dev, b, h, table_gpu_va);
      VkDescriptorSet bdset =
         get_or_create_bindless_dset(cmd, b, h, table_gpu_va, needed);
      if (!bdset)
         return;
      sets[1u + k] = bdset;
   }

   bool all_same = (bs->layout == pso->vk_layout && bs->num_sets == total_sets);
   if (all_same) {
      for (uint32_t s = 0; s < total_sets; s++) {
         if (bs->sets[s] != sets[s]) {
            all_same = false;
            break;
         }
      }
   }
   if (!all_same) {
      dev->vkt->CmdBindDescriptorSets(
         cmd->vk_cmd, bind_point, pso->vk_layout, 0, total_sets, sets, 0, NULL);
      bs->layout = pso->vk_layout;
      bs->num_sets = total_sets;
      memcpy(bs->sets, sets, total_sets * sizeof(VkDescriptorSet));
   }
}

static void
flush_bindings_and_push_constants(struct aurora_d3d12_cmdlist *cmd,
                                  bool is_compute)
{
   struct aurora_d3d12_pso *pso = cmd->pso;
   struct aurora_d3d12_rootsig *rs = is_compute ? cmd->cs_rs : cmd->gfx_rs;
   if (!rs && pso) rs = pso->rootsig;
   if (!pso || !pso->vk_pipeline || !pso->vk_layout)
      return;

   VkShaderStageFlags pc_stages = is_compute ? VK_SHADER_STAGE_COMPUTE_BIT
                                             : VK_SHADER_STAGE_ALL_GRAPHICS;
   if (!is_compute && pso->is_mesh)
      pc_stages |= VK_SHADER_STAGE_TASK_BIT_EXT | VK_SHADER_STAGE_MESH_BIT_EXT;

   bind_pso_resources_common(
      cmd, pso, rs,
      is_compute ? cmd->cs_roots : cmd->gfx_roots,
      is_compute ? VK_PIPELINE_BIND_POINT_COMPUTE : VK_PIPELINE_BIND_POINT_GRAPHICS,
      pc_stages);
}

void
aurora_d3d12_cmdlist_end_render_pass(struct aurora_d3d12_cmdlist *cmd)
{
   end_render_pass_if_active(cmd);
   flush_pending_clears(cmd);
   flush_pending_uav_barrier_all(cmd);
}

void
aurora_d3d12_cmdlist_bind_rt_resources(struct aurora_d3d12_cmdlist *cmd,
                                       struct aurora_d3d12_pso *rt_pso,
                                       struct aurora_d3d12_rootsig *rs)
{
   if (!cmd || !cmd->vk_cmd || !rt_pso)
      return;
   if (!rs)
      rs = cmd->cs_rs;
   if (!rs)
      rs = rt_pso->rootsig;
   VkShaderStageFlags rt_stages =
      VK_SHADER_STAGE_RAYGEN_BIT_KHR |
      VK_SHADER_STAGE_ANY_HIT_BIT_KHR |
      VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR |
      VK_SHADER_STAGE_MISS_BIT_KHR |
      VK_SHADER_STAGE_INTERSECTION_BIT_KHR |
      VK_SHADER_STAGE_CALLABLE_BIT_KHR;
   bind_pso_resources_common(cmd, rt_pso, rs, cmd->cs_roots,
                             VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, rt_stages);
}

static void
flush_graphics_state_vi(struct aurora_d3d12_cmdlist *cmd, int single_vi)
{
   struct aurora_d3d12_device *dev = cmd->dev;
   if (!cmd->vk_cmd || !cmd->pso || !cmd->pso->vk_pipeline)
      return;

   begin_render_pass_if_needed_vi(cmd, single_vi);
   cmd->pending_gfx_uav_for_compute = true;
   cmd->pending_gfx_uav_for_gfx = true;

   uint32_t dirty = cmd->gfx_dirty;

   if ((dirty & AURORA_GFX_DIRTY_PIPE) || single_vi >= 0) {
      uint32_t view_mask = 0;
      if (single_vi >= 0 && (uint32_t)single_vi < cmd->pso->view_instance_count)
         view_mask = 1u << cmd->pso->view_rt_layers[single_vi];
      else
         cmd_resolve_view_mask(cmd, &view_mask);
      struct aurora_d3d12_resource *active_dsv_res =
         cmd->has_dsv ? aurora_d3d12_res_ref_live(cmd->dsv.res_ref) : NULL;
      VkFormat active_dsv_fmt = active_dsv_res
                                   ? active_dsv_res->vk_format : VK_FORMAT_UNDEFINED;
      VkPipeline pipe = aurora_d3d12_pso_get_pipeline(
         cmd->pso, active_dsv_fmt, view_mask, single_vi);
      if (pipe != cmd->last_gfx_pipe) {
         dev->vkt->CmdBindPipeline(cmd->vk_cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
         cmd->last_gfx_pipe = pipe;
      }
      if (single_vi < 0)
         dirty &= ~AURORA_GFX_DIRTY_PIPE;
   }

   /* Dynamic viewports with count */
   if (dirty & AURORA_GFX_DIRTY_VP) {
      VkViewport vps[AURORA_D3D12_MAX_VIEWPORTS];
      uint32_t vp_cnt = cmd->num_viewports;
      if (vp_cnt > 0) {
         for (uint32_t i = 0; i < vp_cnt; i++) {
            /* Flip Y to match D3D12 top-left origin */
            vps[i].x = cmd->viewports[i].TopLeftX;
            vps[i].y = cmd->viewports[i].TopLeftY + cmd->viewports[i].Height;
            vps[i].width = cmd->viewports[i].Width;
            vps[i].height = -cmd->viewports[i].Height;
            vps[i].minDepth = cmd->viewports[i].MinDepth;
            vps[i].maxDepth = cmd->viewports[i].MaxDepth;
         }
      } else {
         vp_cnt = 1;
         vps[0] = (VkViewport){ 0.0f, 1.0f, 1.0f, -1.0f, 0.0f, 1.0f };
      }
      dev->vkt->CmdSetViewportWithCount(cmd->vk_cmd, vp_cnt, vps);
      dirty &= ~AURORA_GFX_DIRTY_VP;
   }

   /* Dynamic scissors with count */
   if (dirty & AURORA_GFX_DIRTY_SCISSOR) {
      VkRect2D scs[AURORA_D3D12_MAX_SCISSORS];
      uint32_t sc_cnt = cmd->num_scissors;
      if (sc_cnt > 0) {
         for (uint32_t i = 0; i < sc_cnt; i++) {
            int32_t l = cmd->scissors[i].left;
            int32_t t = cmd->scissors[i].top;
            int32_t r = cmd->scissors[i].right;
            int32_t b = cmd->scissors[i].bottom;
            if (l < 0) l = 0;
            if (t < 0) t = 0;
            scs[i].offset.x = l;
            scs[i].offset.y = t;
            scs[i].extent.width = (r > l) ? (uint32_t)(r - l) : 0u;
            scs[i].extent.height = (b > t) ? (uint32_t)(b - t) : 0u;
         }
      } else {
         sc_cnt = 1;
         scs[0] = (VkRect2D){ { 0, 0 }, { 16384u, 16384u } };
      }
      dev->vkt->CmdSetScissorWithCount(cmd->vk_cmd, sc_cnt, scs);
      dirty &= ~AURORA_GFX_DIRTY_SCISSOR;
   }

   if (dirty & AURORA_GFX_DIRTY_BLEND) {
      dev->vkt->CmdSetBlendConstants(cmd->vk_cmd, cmd->blend_factor);
      dirty &= ~AURORA_GFX_DIRTY_BLEND;
   }
   if (dirty & AURORA_GFX_DIRTY_STENCIL_REF) {
      dev->vkt->CmdSetStencilReference(cmd->vk_cmd, VK_STENCIL_FACE_FRONT_AND_BACK,
                                       cmd->stencil_ref);
      dirty &= ~AURORA_GFX_DIRTY_STENCIL_REF;
   }

   /* Dynamic depth bias: D24_UNORM_S8_UINT is backed by VK_FORMAT_D32_SFLOAT_S8_UINT
    * on Apple Silicon, so request FORCE_UNORM_EXT (exact = TRUE, 2^-24 step) via
    * VK_EXT_depth_bias_control whenever the active DSV is D24 (test_depth_bias_formats). */
   if (dirty & AURORA_GFX_DIRTY_DEPTH_BIAS) {
      float db_const = cmd->pso->rast ? (float)cmd->pso->rast->desc.DepthBias : 0.0f;
      float db_clamp = cmd->pso->rast ? cmd->pso->rast->desc.DepthBiasClamp : 0.0f;
      float db_slope = cmd->pso->rast ? cmd->pso->rast->desc.SlopeScaledDepthBias : 0.0f;
      DXGI_FORMAT dsv_dxgi =
         (cmd->has_dsv && cmd->dsv.format != DXGI_FORMAT_UNKNOWN)
            ? cmd->dsv.format : cmd->pso->dsv_format;
      struct aurora_d3d12_resource *dsv_res =
         cmd->has_dsv ? aurora_d3d12_res_ref_live(cmd->dsv.res_ref) : NULL;
      if (dsv_dxgi == DXGI_FORMAT_UNKNOWN && dsv_res)
         dsv_dxgi = dsv_res->desc.Format;
      bool is_d24_emulated =
         (dsv_dxgi == DXGI_FORMAT_D24_UNORM_S8_UINT ||
          dsv_dxgi == DXGI_FORMAT_R24G8_TYPELESS ||
          dsv_dxgi == DXGI_FORMAT_R24_UNORM_X8_TYPELESS);
      if (is_d24_emulated && dev->vk_caps.ext_depth_bias_control) {
         VkDepthBiasRepresentationInfoEXT rep = {
            .sType = VK_STRUCTURE_TYPE_DEPTH_BIAS_REPRESENTATION_INFO_EXT,
            .depthBiasRepresentation =
               VK_DEPTH_BIAS_REPRESENTATION_LEAST_REPRESENTABLE_VALUE_FORCE_UNORM_EXT,
            .depthBiasExact = VK_TRUE,
         };
         VkDepthBiasInfoEXT dbi = {
            .sType = VK_STRUCTURE_TYPE_DEPTH_BIAS_INFO_EXT,
            .pNext = &rep,
            .depthBiasConstantFactor = db_const,
            .depthBiasClamp = db_clamp,
            .depthBiasSlopeFactor = db_slope,
         };
         dev->vkt->CmdSetDepthBias2EXT(cmd->vk_cmd, &dbi);
      } else {
         dev->vkt->CmdSetDepthBias(cmd->vk_cmd, db_const, db_clamp, db_slope);
      }
      dirty &= ~AURORA_GFX_DIRTY_DEPTH_BIAS;
   }

   /* Depth write enable and stencil write masks are dynamic so a read-only
    * DSV can drop the PSO's writes (test_deferred_clears_dsv_layout). The
    * values otherwise match what compile_graphics_vk_pipeline would bake. */
   if (dirty & AURORA_GFX_DIRTY_DS_MASKS) {
      const D3D12DDI_DEPTH_STENCIL_DESC_0025 *dsd =
         cmd->pso->ds ? &cmd->pso->ds->desc : NULL;
      const uint32_t ro = cmd->has_dsv ? cmd->dsv.dsv_flags : 0u;
      VkBool32 dw = dsd && dsd->DepthWriteMask == D3D12DDI_DEPTH_WRITE_MASK_ALL &&
                    !(ro & D3D12DDI_CREATE_DSV_FLAG_READ_ONLY_DEPTH);
      uint32_t front = 0, back = 0;
      if (dsd && !(ro & D3D12DDI_CREATE_DSV_FLAG_READ_ONLY_STENCIL)) {
         if (dsd->FrontEnable || !dsd->BackEnable)
            front = dsd->StencilWriteMask;
         if (dsd->BackEnable || !dsd->FrontEnable)
            back = dsd->StencilWriteMask;
      }
      dev->vkt->CmdSetDepthWriteEnable(cmd->vk_cmd, dw);
      dev->vkt->CmdSetStencilWriteMask(cmd->vk_cmd, VK_STENCIL_FACE_FRONT_BIT, front);
      dev->vkt->CmdSetStencilWriteMask(cmd->vk_cmd, VK_STENCIL_FACE_BACK_BIT, back);
      dirty &= ~AURORA_GFX_DIRTY_DS_MASKS;
   }

   if (dirty & AURORA_GFX_DIRTY_SAMPLE_LOC) {
      if (dev->vk_caps.ext_sample_locations && dev->vk_caps.ext_eds3) {
         if (cmd->has_sample_locations) {
            dev->vkt->CmdSetSampleLocationsEnableEXT(cmd->vk_cmd, VK_TRUE);
            dev->vkt->CmdSetSampleLocationsEXT(cmd->vk_cmd, &cmd->sample_locations);
         } else {
            dev->vkt->CmdSetSampleLocationsEnableEXT(cmd->vk_cmd, VK_FALSE);
         }
      }
      dirty &= ~AURORA_GFX_DIRTY_SAMPLE_LOC;
   }

   if (dirty & AURORA_GFX_DIRTY_CONS_RAST) {
      if (dev->vk_caps.ext_conservative_rasterization &&
          dev->vk_caps.eds3_conservative_rasterization_mode &&
          dev->vkt->CmdSetConservativeRasterizationModeEXT) {
         VkConservativeRasterizationModeEXT mode =
            (cmd->pso->rast &&
             cmd->pso->rast->desc.ConservativeRasterizationMode ==
                D3D12DDI_CONSERVATIVE_RASTERIZATION_MODE_ON)
               ? VK_CONSERVATIVE_RASTERIZATION_MODE_OVERESTIMATE_EXT
               : VK_CONSERVATIVE_RASTERIZATION_MODE_DISABLED_EXT;
         dev->vkt->CmdSetConservativeRasterizationModeEXT(cmd->vk_cmd, mode);
      }
      dirty &= ~AURORA_GFX_DIRTY_CONS_RAST;
   }

   if (dirty & AURORA_GFX_DIRTY_DEPTH_BOUNDS) {
      if (dev->vk_caps.depth_bounds) {
         VkBool32 enable =
            (cmd->pso->ds && cmd->pso->ds->desc.DepthBoundsTestEnable)
               ? VK_TRUE : VK_FALSE;
         if (dev->vkt->CmdSetDepthBoundsTestEnable)
            dev->vkt->CmdSetDepthBoundsTestEnable(cmd->vk_cmd, enable);
         if (dev->vkt->CmdSetDepthBounds)
            dev->vkt->CmdSetDepthBounds(cmd->vk_cmd, cmd->depth_bounds_min,
                                        cmd->depth_bounds_max);
      }
      dirty &= ~AURORA_GFX_DIRTY_DEPTH_BOUNDS;
   }

   if (!cmd->pso->is_mesh) {
      if (dirty & AURORA_GFX_DIRTY_TOPO) {
         bool is_strip = false;
         VkPrimitiveTopology topo = conv_topology(cmd->topology, &is_strip);
         cmd->last_topo_is_strip = is_strip;
         dev->vkt->CmdSetPrimitiveTopology(cmd->vk_cmd, topo);

         if (cmd->pso->vk_hs && cmd->pso->vk_ds &&
             dev->vk_caps.ext_eds2_patch_control_points) {
            uint32_t cp = cmd->pso->patch_control_points
                             ? cmd->pso->patch_control_points : 3u;
            if (cmd->topology >= D3D12DDI_PRIMITIVE_TOPOLOGY_1_CONTROL_POINT_PATCHLIST &&
                cmd->topology <= D3D12DDI_PRIMITIVE_TOPOLOGY_32_CONTROL_POINT_PATCHLIST) {
               cp = (uint32_t)(cmd->topology -
                               D3D12DDI_PRIMITIVE_TOPOLOGY_1_CONTROL_POINT_PATCHLIST) + 1u;
            }
            dev->vkt->CmdSetPatchControlPointsEXT(cmd->vk_cmd, cp);
         }
         dirty &= ~AURORA_GFX_DIRTY_TOPO;
      }

      if (dirty & AURORA_GFX_DIRTY_VB) {
         /* Determine which VB slots the active input layout consumes */
         uint32_t layout_slots = 0;
         if (cmd->pso->input_layout) {
            for (uint32_t i = 0; i < cmd->pso->input_layout->count; i++) {
               uint32_t s = cmd->pso->input_layout->elements[i].InputSlot;
               if (s < AURORA_D3D12_MAX_VBS)
                  layout_slots |= (1u << s);
            }
         }

         /* Only re-bind slots whose VB changed or that a newly-selected layout
          * requires for the first time on this command buffer. */
         uint32_t active_slots = cmd->vb_mask | cmd->vb_null_mask | layout_slots;
         uint32_t vb_to_bind =
            (cmd->vb_dirty_mask & active_slots) |
            (layout_slots & ~cmd->last_vb_layout_slots);
         uint32_t bound_now = vb_to_bind;

         while (vb_to_bind) {
            uint32_t s = (uint32_t)__builtin_ctz(vb_to_bind);
            vb_to_bind &= vb_to_bind - 1u;

            if ((cmd->vb_mask & (1u << s)) != 0) {
               uint64_t off = 0;
               struct aurora_d3d12_resource *res =
                  aurora_d3d12_find_resource_by_va(dev, cmd->vbs[s].BufferLocation, &off);
               if (res && res->vk_buffer) {
                  VkDeviceSize vk_off = off;
                  VkDeviceSize vk_sz = cmd->vbs[s].SizeInBytes;
                  if (res->vk_buffer_size > off && off + vk_sz > res->vk_buffer_size)
                     vk_sz = res->vk_buffer_size - off;
                  VkDeviceSize vk_stride = cmd->vbs[s].StrideInBytes;
                  dev->vkt->CmdBindVertexBuffers2(cmd->vk_cmd, s, 1, &res->vk_buffer,
                                                  &vk_off, &vk_sz, &vk_stride);
                  continue;
               }
            }

            /* Null / unbound VB slot -> bind zeroed dummy buffer with stride 0 */
            if (dev->zero_buf) {
               VkDeviceSize z_off = 0, z_sz = 256, z_stride = 0;
               dev->vkt->CmdBindVertexBuffers2(cmd->vk_cmd, s, 1, &dev->zero_buf,
                                               &z_off, &z_sz, &z_stride);
            }
         }
         cmd->vb_dirty_mask &= ~bound_now;
         cmd->last_vb_layout_slots |= layout_slots;
         dirty &= ~AURORA_GFX_DIRTY_VB;
      }

      if (dirty & AURORA_GFX_DIRTY_IB) {
         /* Bind index buffer: DXGI_FORMAT_UNKNOWN behaves as R16_UINT, and a
          * null/unbound IB reads all-zero indices from dev->zero_buf
          * (test_index_buffer_edge_case_stream_output). */
         VkIndexType active_it = VK_INDEX_TYPE_UINT16;
         bool ib_bound = false;
         if (cmd->has_ib) {
            uint64_t off = 0;
            struct aurora_d3d12_resource *res =
               aurora_d3d12_find_resource_by_va(dev, cmd->ib.BufferLocation, &off);
            if (res && res->vk_buffer) {
               active_it = (cmd->ib.Format == DXGI_FORMAT_R32_UINT)
                              ? VK_INDEX_TYPE_UINT32
                              : VK_INDEX_TYPE_UINT16;
               dev->vkt->CmdBindIndexBuffer(cmd->vk_cmd, res->vk_buffer, off, active_it);
               ib_bound = true;
            }
         }
         if (!ib_bound && dev->zero_buf) {
            active_it = VK_INDEX_TYPE_UINT16;
            dev->vkt->CmdBindIndexBuffer(cmd->vk_cmd, dev->zero_buf, 0, active_it);
         }
         cmd->last_ib_type = active_it;
         dirty &= ~AURORA_GFX_DIRTY_IB;
      }

      if (dirty & AURORA_GFX_DIRTY_PRIM_RESTART) {
         /* D3D12 cuts only strips and only when IBStripCutValue matches the bound
          * index width (0xFFFF with UINT16, 0xFFFFFFFF with UINT32; test_primitive_restart). */
         bool cut_matches =
            (cmd->pso->ib_strip_cut == D3D12DDI_INDEX_BUFFER_STRIP_CUT_VALUE_0xFFFF &&
             cmd->last_ib_type == VK_INDEX_TYPE_UINT16) ||
            (cmd->pso->ib_strip_cut == D3D12DDI_INDEX_BUFFER_STRIP_CUT_VALUE_0xFFFFFFFF &&
             cmd->last_ib_type == VK_INDEX_TYPE_UINT32);
         VkBool32 prim_restart =
            (cut_matches && cmd->last_topo_is_strip) ? VK_TRUE : VK_FALSE;
         dev->vkt->CmdSetPrimitiveRestartEnable(cmd->vk_cmd, prim_restart);
         dirty &= ~AURORA_GFX_DIRTY_PRIM_RESTART;
      }
   }

   cmd->gfx_dirty = dirty;
   flush_bindings_and_push_constants(cmd, false);
}

static void
flush_graphics_state(struct aurora_d3d12_cmdlist *cmd)
{
   flush_graphics_state_vi(cmd, -1);
}

static void
begin_xfb_if_needed(struct aurora_d3d12_cmdlist *cmd)
{
   if (!cmd || !cmd->vk_cmd || !cmd->so_mask || !cmd->dev->vk_caps.ext_transform_feedback)
      return;
   if (!cmd->pso || !cmd->pso->gs || !cmd->pso->gs->has_stream_output)
      return;

   VkBuffer bufs[AURORA_D3D12_MAX_SO_TARGETS];
   VkDeviceSize offs[AURORA_D3D12_MAX_SO_TARGETS];
   VkDeviceSize sizes[AURORA_D3D12_MAX_SO_TARGETS];
   VkBuffer cnt_bufs[AURORA_D3D12_MAX_SO_TARGETS];
   VkDeviceSize cnt_offs[AURORA_D3D12_MAX_SO_TARGETS];
   uint32_t count = 0;
   bool has_cnt = false;

   for (uint32_t i = 0; i < AURORA_D3D12_MAX_SO_TARGETS; i++) {
      if (!(cmd->so_mask & (1u << i)))
         break;
      uint64_t off = 0;
      struct aurora_d3d12_resource *r =
         aurora_d3d12_find_resource_by_va(cmd->dev, cmd->so_targets[i].BufferLocation, &off);
      if (!r || !r->vk_buffer)
         break;
      aurora_d3d12_resource_note_gpu_write(r, off,
                                           cmd->so_targets[i].SizeInBytes);
      bufs[i] = r->vk_buffer;
      offs[i] = off;
      sizes[i] = cmd->so_targets[i].SizeInBytes;
      cnt_bufs[i] = VK_NULL_HANDLE;
      cnt_offs[i] = 0;
      if (cmd->so_targets[i].BufferFilledSizeLocation) {
         uint64_t coff = 0;
         struct aurora_d3d12_resource *cr = aurora_d3d12_find_resource_by_va(
            cmd->dev, cmd->so_targets[i].BufferFilledSizeLocation, &coff);
         if (cr && cr->vk_buffer) {
            aurora_d3d12_resource_note_gpu_write(cr, coff, sizeof(UINT64));
            cnt_bufs[i] = cr->vk_buffer;
            cnt_offs[i] = coff;
            has_cnt = true;
         }
      }
      count = i + 1;
   }
   if (count == 0)
      return;
   cmd->dev->vkt->CmdBindTransformFeedbackBuffersEXT(cmd->vk_cmd, 0, count,
                                                     bufs, offs, sizes);
   cmd->dev->vkt->CmdBeginTransformFeedbackEXT(cmd->vk_cmd, 0, count,
                                               has_cnt ? cnt_bufs : NULL,
                                               has_cnt ? cnt_offs : NULL);
   cmd->xfb_active = true;
}

static void
end_xfb_if_active(struct aurora_d3d12_cmdlist *cmd)
{
   if (!cmd || !cmd->xfb_active || !cmd->vk_cmd)
      return;
   VkBuffer cnt_bufs[AURORA_D3D12_MAX_SO_TARGETS];
   VkDeviceSize cnt_offs[AURORA_D3D12_MAX_SO_TARGETS];
   uint32_t count = 0;
   bool has_cnt = false;
   for (uint32_t i = 0; i < AURORA_D3D12_MAX_SO_TARGETS; i++) {
      if (!(cmd->so_mask & (1u << i)))
         break;
      cnt_bufs[i] = VK_NULL_HANDLE;
      cnt_offs[i] = 0;
      if (cmd->so_targets[i].BufferFilledSizeLocation) {
         uint64_t coff = 0;
         struct aurora_d3d12_resource *cr = aurora_d3d12_find_resource_by_va(
            cmd->dev, cmd->so_targets[i].BufferFilledSizeLocation, &coff);
         if (cr && cr->vk_buffer) {
            cnt_bufs[i] = cr->vk_buffer;
            cnt_offs[i] = coff;
            has_cnt = true;
         }
      }
      count = i + 1;
   }
   cmd->dev->vkt->CmdEndTransformFeedbackEXT(cmd->vk_cmd, 0, count ? count : 1u,
                                             has_cnt ? cnt_bufs : NULL,
                                             has_cnt ? cnt_offs : NULL);
   cmd->xfb_active = false;
}

/* =========================================================================
 * Bundle Op-Log Recording Helper
 * ========================================================================= */
static void
push_bundle_op(struct aurora_d3d12_cmdlist *cmd,
               const struct aurora_d3d12_bundle_op *op)
{
   if (!cmd || !op)
      return;
   if (cmd->bundle_op_count == cmd->bundle_op_cap) {
      uint32_t ncap = cmd->bundle_op_cap ? cmd->bundle_op_cap * 2u : 32u;
      struct aurora_d3d12_bundle_op *arr =
         (struct aurora_d3d12_bundle_op *)realloc(
            cmd->bundle_ops, ncap * sizeof(*arr));
      if (!arr)
         return;
      cmd->bundle_ops = arr;
      cmd->bundle_op_cap = ncap;
   }
   cmd->bundle_ops[cmd->bundle_op_count++] = *op;
}

/* =========================================================================
 * Command Allocator (0025) & Command Pool / Recorder (0040+) DDI
 * ========================================================================= */
static SIZE_T APIENTRY
aurora_d3d12_CalcPrivateCommandAllocatorSize(
   D3D12DDI_HDEVICE hDevice, CONST D3D12DDIARG_CREATECOMMANDALLOCATOR *pArgs)
{
   (void)hDevice; (void)pArgs;
   return sizeof(struct aurora_d3d12_cmdalloc);
}

static HRESULT APIENTRY
aurora_d3d12_CreateCommandAllocator(
   D3D12DDI_HDEVICE hDevice, CONST D3D12DDIARG_CREATECOMMANDALLOCATOR *pArgs)
{
   struct aurora_d3d12_device *dev =
      (struct aurora_d3d12_device *)hDevice.pDrvPrivate;
   if (!dev || !pArgs)
      return E_INVALIDARG;
   struct aurora_d3d12_cmdalloc *alloc =
      (struct aurora_d3d12_cmdalloc *)pArgs->hDrvCommandAllocator.pDrvPrivate;
   if (!alloc)
      return E_INVALIDARG;

   memset(alloc, 0, sizeof(*alloc));
   InitializeSRWLock(&alloc->lock);
   alloc->dev = dev;
   alloc->type = pArgs->Type;
   alloc->reset_gen = (uint64_t)InterlockedIncrement64(&dev->cmdalloc_gen_seq);

   if (dev->hk_ready && pArgs->Type != D3D12DDI_COMMAND_LIST_TYPE_BUNDLE) {
      enum aurora_d3d12_qclass qc = aurora_d3d12_queue_flags_to_qclass(pArgs->QueueFlags);
      if (!ensure_cmd_pool(alloc, qc))
         return E_OUTOFMEMORY;
   }
   register_cmdalloc(dev, alloc);
   return S_OK;
}

static VOID APIENTRY
aurora_d3d12_DestroyCommandAllocator(D3D12DDI_HDEVICE hDevice,
                                     D3D12DDI_HCOMMANDALLOCATOR hAlloc)
{
   struct aurora_d3d12_device *dev =
      (struct aurora_d3d12_device *)hDevice.pDrvPrivate;
   struct aurora_d3d12_cmdalloc *alloc =
      (struct aurora_d3d12_cmdalloc *)hAlloc.pDrvPrivate;
   unregister_cmdalloc(dev, alloc);
   reset_cmdalloc_internal(alloc, true);
}

static VOID APIENTRY
aurora_d3d12_ResetCommandAllocator(D3D12DDI_HCOMMANDALLOCATOR hAlloc)
{
   reset_cmdalloc_internal((struct aurora_d3d12_cmdalloc *)hAlloc.pDrvPrivate, false);
}

/* DDI 0040 Command Pool & Command Recorder */
static SIZE_T APIENTRY
aurora_d3d12_CalcPrivateCommandPoolSize_0040(
   D3D12DDI_HDEVICE hDevice, CONST D3D12DDIARG_CREATE_COMMAND_POOL_0040 *pArgs)
{
   (void)hDevice; (void)pArgs;
   return sizeof(struct aurora_d3d12_cmdalloc);
}

static HRESULT APIENTRY
aurora_d3d12_CreateCommandPool_0040(
   D3D12DDI_HDEVICE hDevice,
   CONST D3D12DDIARG_CREATE_COMMAND_POOL_0040 *pArgs,
   D3D12DDI_HCOMMANDPOOL_0040 hPool)
{
   (void)pArgs;
   struct aurora_d3d12_device *dev =
      (struct aurora_d3d12_device *)hDevice.pDrvPrivate;
   struct aurora_d3d12_cmdalloc *alloc =
      (struct aurora_d3d12_cmdalloc *)hPool.pDrvPrivate;
   if (!dev || !alloc)
      return E_INVALIDARG;
   memset(alloc, 0, sizeof(*alloc));
   InitializeSRWLock(&alloc->lock);
   alloc->dev = dev;
   alloc->reset_gen = (uint64_t)InterlockedIncrement64(&dev->cmdalloc_gen_seq);
   register_cmdalloc(dev, alloc);
   return S_OK;
}

static VOID APIENTRY
aurora_d3d12_DestroyCommandPool_0040(D3D12DDI_HDEVICE hDevice,
                                     D3D12DDI_HCOMMANDPOOL_0040 hPool)
{
   struct aurora_d3d12_device *dev =
      (struct aurora_d3d12_device *)hDevice.pDrvPrivate;
   struct aurora_d3d12_cmdalloc *alloc =
      (struct aurora_d3d12_cmdalloc *)hPool.pDrvPrivate;
   unregister_cmdalloc(dev, alloc);
   reset_cmdalloc_internal(alloc, true);
}

static VOID APIENTRY
aurora_d3d12_ResetCommandPool_0040(D3D12DDI_HDEVICE hDevice,
                                   D3D12DDI_HCOMMANDPOOL_0040 hPool)
{
   (void)hDevice;
   reset_cmdalloc_internal((struct aurora_d3d12_cmdalloc *)hPool.pDrvPrivate, false);
}

static SIZE_T APIENTRY
aurora_d3d12_CalcPrivateCommandRecorderSize_0040(
   D3D12DDI_HDEVICE hDevice,
   CONST D3D12DDIARG_CREATE_COMMAND_RECORDER_0040 *pArgs)
{
   (void)hDevice; (void)pArgs;
   return sizeof(struct aurora_d3d12_cmdrecorder);
}

static HRESULT APIENTRY
aurora_d3d12_CreateCommandRecorder_0040(
   D3D12DDI_HDEVICE hDevice,
   CONST D3D12DDIARG_CREATE_COMMAND_RECORDER_0040 *pArgs,
   D3D12DDI_HCOMMANDRECORDER_0040 hRec)
{
   struct aurora_d3d12_device *dev =
      (struct aurora_d3d12_device *)hDevice.pDrvPrivate;
   struct aurora_d3d12_cmdrecorder *rec =
      (struct aurora_d3d12_cmdrecorder *)hRec.pDrvPrivate;
   if (!dev || !rec || !pArgs)
      return E_INVALIDARG;
   memset(rec, 0, sizeof(*rec));
   rec->dev = dev;
   rec->queue_flags = pArgs->QueueFlags;
   rec->recorder_flags = pArgs->RecorderFlags;
   return S_OK;
}

static VOID APIENTRY
aurora_d3d12_DestroyCommandRecorder_0040(D3D12DDI_HDEVICE hDevice,
                                         D3D12DDI_HCOMMANDRECORDER_0040 hRec)
{
   (void)hDevice;
   struct aurora_d3d12_cmdrecorder *rec =
      (struct aurora_d3d12_cmdrecorder *)hRec.pDrvPrivate;
   if (rec) rec->target_pool = NULL;
}

static VOID APIENTRY
aurora_d3d12_CommandRecorderSetCommandPoolAsTarget_0040(
   D3D12DDI_HDEVICE hDevice,
   D3D12DDI_HCOMMANDRECORDER_0040 hRec,
   D3D12DDI_HCOMMANDPOOL_0040 hPool)
{
   (void)hDevice;
   struct aurora_d3d12_cmdrecorder *rec =
      (struct aurora_d3d12_cmdrecorder *)hRec.pDrvPrivate;
   if (rec)
      rec->target_pool = (struct aurora_d3d12_cmdalloc *)hPool.pDrvPrivate;
}

/* =========================================================================
 * Command List Lifecycle (0025 & 0040)
 * ========================================================================= */
static void
reset_cmdlist_state(struct aurora_d3d12_cmdlist *cmd)
{
   cmd->in_render_pass = false;
   cmd->in_explicit_render_pass = false;
   cmd->has_commands = false;
   cmd->conditional_active = false;
   cmd->xfb_active = false;
   cmd->num_rtvs = 0;
   cmd->has_dsv = false;
   cmd->vb_mask = 0;
   cmd->vb_null_mask = 0;
   cmd->has_ib = false;
   cmd->so_mask = 0;
   cmd->has_sample_locations = false;
   cmd->view_instance_mask = 0xFu;
   cmd->active_view_mask = 0;
   cmd->pso = NULL;
   cmd->state_obj = NULL;
   cmd->gfx_rs = NULL;
   cmd->cs_rs = NULL;
   cmd->cbv_heap = NULL;
   cmd->sampler_heap = NULL;
   cmd->num_viewports = 0;
   cmd->num_scissors = 0;
   cmd->stencil_ref = 0;
   cmd->blend_factor[0] = cmd->blend_factor[1] =
      cmd->blend_factor[2] = cmd->blend_factor[3] = 1.0f;
   cmd->topology = D3D12DDI_PRIMITIVE_TOPOLOGY_TRIANGLELIST;
   memset(cmd->gfx_roots, 0, sizeof(cmd->gfx_roots));
   memset(cmd->cs_roots, 0, sizeof(cmd->cs_roots));
   cmd->rp_resolve_count = 0;
   cmd->copy_alias_count = 0;
   cmd->num_pending_clears = 0;
   bool may_have_prior_gfx = (cmd->qclass != AURORA_QCLASS_COMPUTE);
   cmd->uav_bar_src_for_compute = 0;
   cmd->uav_bar_src_for_gfx = 0;
   cmd->pending_gfx_uav_for_compute = may_have_prior_gfx;
   cmd->pending_gfx_uav_for_gfx = may_have_prior_gfx;
   cmd->pending_compute_uav_write = false;
   cmd->is_present_cmd = false;
   cmd->used_bindless_count = 0;
   memset(cmd->bound_dsets, 0, sizeof(cmd->bound_dsets));
   cmd->depth_bounds_min = 0.0f;
   cmd->depth_bounds_max = 1.0f;
   cmd->gfx_dirty = AURORA_GFX_DIRTY_ALL;
   cmd->vb_dirty_mask = ~0u;
   cmd->last_vb_layout_slots = 0;
   cmd->last_gfx_pipe = VK_NULL_HANDLE;
   cmd->last_ib_type = VK_INDEX_TYPE_UINT16;
   cmd->last_topo_is_strip = false;
   clear_deferred_dsets(cmd);
}

static void
begin_cmdlist_recording(struct aurora_d3d12_cmdlist *cmd,
                        struct aurora_d3d12_cmdalloc *alloc)
{
   struct aurora_d3d12_device *dev = cmd->dev;
   if (!dev)
      return;

   struct aurora_d3d12_cmdalloc *old_alloc = cmd->alloc;
   uint64_t old_reset_gen = cmd->alloc_reset_gen;
   VkCommandBuffer old_vk_cmd = cmd->vk_cmd;
   uint32_t old_retire_idx = cmd->last_retire_idx;
   uint64_t old_retire_seq = cmd->last_retire_seq;
   bool old_multi_queue = cmd->multi_queue_submitted;

   cmd->vk_cmd = VK_NULL_HANDLE;
   cmd->alloc_reset_gen = 0u;
   cmd->last_retire_idx = 0u;
   cmd->last_retire_seq = 0u;
   cmd->multi_queue_submitted = false;
   if (old_vk_cmd && old_alloc) {
      detach_cmdbuf_from_alloc(dev, old_alloc, old_reset_gen, old_vk_cmd,
                               old_retire_idx, old_retire_seq, old_multi_queue);
   }

   cmd->alloc = alloc;
   reset_cmdlist_state(cmd);

   if (cmd->type == D3D12DDI_COMMAND_LIST_TYPE_BUNDLE) {
      cmd->bundle_op_count = 0;
      cmd->recording = true;
      return;
   }

   if (!dev->hk_ready || !alloc)
      return;

   /* Never allocate or record fresh command buffers on a lost Honeykrisp
    * device: doing so quarantines every command slab into cmd_lost_* on reset
    * and spirals into multi-GB kernel UMA slab exhaustion. */
   if (dev->vk_device) {
      struct hk_device *hk_dev = hk_device_from_handle(dev->vk_device);
      if (hk_dev && vk_device_is_lost_no_report(&hk_dev->vk))
         return;
   }

   /* Always allocate a FRESH VkCommandBuffer on every ResetCommandList so we
    * NEVER overwrite an in-flight submitted command buffer (fixes fence tests)! */
   cmd->vk_cmd = alloc_fresh_cmdbuf(alloc, cmd->qclass, &cmd->alloc_reset_gen);
   if (!cmd->vk_cmd)
      return;

   VkCommandBufferBeginInfo bi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
   };
   if (dev->vkt->BeginCommandBuffer(cmd->vk_cmd, &bi) == VK_SUCCESS)
      cmd->recording = true;
}

static void
bind_cmdlist_rt_table(struct aurora_d3d12_device *dev,
                      D3D12DDI_HRTCOMMANDLIST hRTCmd,
                      D3D12DDI_COMMAND_LIST_TYPE type,
                      D3D12DDI_COMMAND_QUEUE_FLAGS queue_flags)
{
   if (dev->rt_callbacks.pfnSetCommandListDDITableCb && dev->adapter) {
      D3D12DDI_HRTTABLE tbl = { NULL };
      if (queue_flags & D3D12DDI_COMMAND_QUEUE_FLAG_0022_VIDEO_DECODE) {
         tbl = dev->adapter->video_decode_cmdlist_rt_table;
      } else if (queue_flags & D3D12DDI_COMMAND_QUEUE_FLAG_0053_VIDEO_ENCODE) {
         tbl = dev->adapter->video_encode_cmdlist_rt_table;
      } else if (queue_flags & D3D12DDI_COMMAND_QUEUE_FLAG_0022_VIDEO_PROCESS) {
         tbl = dev->adapter->video_process_cmdlist_rt_table;
      }
      if (!tbl.handle) {
         UINT idx = (type == D3D12DDI_COMMAND_LIST_TYPE_BUNDLE) ? 1u : 0u;
         tbl = dev->adapter->cmdlist_rt_table[idx];
         if (!tbl.handle)
            tbl = dev->adapter->cmdlist_rt_table[0];
      }
      dev->rt_callbacks.pfnSetCommandListDDITableCb(hRTCmd, tbl);
   }
}

static SIZE_T APIENTRY
aurora_d3d12_CalcPrivateCommandListSize_0001(
   D3D12DDI_HDEVICE hDevice, CONST D3D12DDIARG_CREATE_COMMAND_LIST_0001 *pArgs)
{
   (void)hDevice; (void)pArgs;
   return sizeof(struct aurora_d3d12_cmdlist);
}

static HRESULT APIENTRY
aurora_d3d12_CreateCommandList_0001(
   D3D12DDI_HDEVICE hDevice, CONST D3D12DDIARG_CREATE_COMMAND_LIST_0001 *pArgs)
{
   struct aurora_d3d12_device *dev =
      (struct aurora_d3d12_device *)hDevice.pDrvPrivate;
   if (!dev || !pArgs)
      return E_INVALIDARG;
   struct aurora_d3d12_cmdlist *cmd =
      (struct aurora_d3d12_cmdlist *)pArgs->hDrvCommandList.pDrvPrivate;
   struct aurora_d3d12_cmdalloc *alloc =
      (struct aurora_d3d12_cmdalloc *)pArgs->hDrvCommandAllocator.pDrvPrivate;
   if (!cmd)
      return E_INVALIDARG;

   memset(cmd, 0, sizeof(*cmd));
   cmd->dev = dev;
   cmd->rt_cmdlist = pArgs->hRTCommandList;
   cmd->type = pArgs->Type;
   cmd->qclass = aurora_d3d12_queue_flags_to_qclass(pArgs->QueueFlags);

   bind_cmdlist_rt_table(dev, pArgs->hRTCommandList, pArgs->Type, pArgs->QueueFlags);
   if (alloc || pArgs->Type == D3D12DDI_COMMAND_LIST_TYPE_BUNDLE)
      begin_cmdlist_recording(cmd, alloc);
   return S_OK;
}

static SIZE_T APIENTRY
aurora_d3d12_CalcPrivateCommandListSize_0040(
   D3D12DDI_HDEVICE hDevice, CONST D3D12DDIARG_CREATE_COMMAND_LIST_0040 *pArgs)
{
   (void)hDevice; (void)pArgs;
   return sizeof(struct aurora_d3d12_cmdlist);
}

static HRESULT APIENTRY
aurora_d3d12_CreateCommandList_0040(
   D3D12DDI_HDEVICE hDevice,
   CONST D3D12DDIARG_CREATE_COMMAND_LIST_0040 *pArgs,
   D3D12DDI_HCOMMANDLIST hCmd,
   D3D12DDI_HRTCOMMANDLIST hRTCmd)
{
   struct aurora_d3d12_device *dev =
      (struct aurora_d3d12_device *)hDevice.pDrvPrivate;
   struct aurora_d3d12_cmdlist *cmd =
      (struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate;
   if (!dev || !pArgs || !cmd)
      return E_INVALIDARG;

   memset(cmd, 0, sizeof(*cmd));
   cmd->dev = dev;
   cmd->rt_cmdlist = hRTCmd;
   cmd->type = pArgs->Type;
   cmd->qclass = aurora_d3d12_queue_flags_to_qclass(pArgs->QueueFlags);

   bind_cmdlist_rt_table(dev, hRTCmd, pArgs->Type, pArgs->QueueFlags);
   return S_OK;
}

static VOID APIENTRY
aurora_d3d12_DestroyCommandList(D3D12DDI_HDEVICE hDevice,
                                D3D12DDI_HCOMMANDLIST hCmd)
{
   (void)hDevice;
   struct aurora_d3d12_cmdlist *cmd =
      (struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate;
   if (!cmd)
      return;
   clear_deferred_dsets(cmd);
   free(cmd->deferred_dsets);
   cmd->deferred_dsets = NULL;
   cmd->deferred_dset_cap = 0;
   free(cmd->used_bindless);
   cmd->used_bindless = NULL;
   cmd->used_bindless_count = 0;
   cmd->used_bindless_cap = 0;
   free(cmd->bundle_ops);
   cmd->bundle_ops = NULL;
   cmd->bundle_op_cap = 0;
   free(cmd->rp_resolves);
   cmd->rp_resolves = NULL;
   cmd->rp_resolve_count = 0;
   cmd->rp_resolve_cap = 0;
   if (cmd->vk_cmd && cmd->alloc && cmd->dev) {
      detach_cmdbuf_from_alloc(cmd->dev, cmd->alloc, cmd->alloc_reset_gen,
                               cmd->vk_cmd, cmd->last_retire_idx,
                               cmd->last_retire_seq, cmd->multi_queue_submitted);
   }
   cmd->alloc = NULL;
   cmd->alloc_reset_gen = 0u;
   cmd->vk_cmd = VK_NULL_HANDLE;
   cmd->last_retire_idx = 0u;
   cmd->last_retire_seq = 0u;
   cmd->multi_queue_submitted = false;
}

static VOID APIENTRY
aurora_d3d12_CloseCommandList(D3D12DDI_HCOMMANDLIST hCmd)
{
   struct aurora_d3d12_cmdlist *cmd =
      (struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate;
   if (!cmd || !cmd->recording)
      return;
   if (cmd->type == D3D12DDI_COMMAND_LIST_TYPE_BUNDLE) {
      cmd->recording = false;
      return;
   }
   if (!cmd->vk_cmd)
      return;
   if (cmd->in_render_pass) {
      cmd->dev->vkt->CmdEndRendering(cmd->vk_cmd);
      cmd->in_render_pass = false;
      cmd->in_explicit_render_pass = false;
   }
   flush_pending_clears(cmd);
   flush_pending_uav_barrier_all(cmd);
   if (cmd->conditional_active && cmd->dev->vk_caps.ext_conditional_rendering) {
      cmd->dev->vkt->CmdEndConditionalRenderingEXT(cmd->vk_cmd);
      cmd->conditional_active = false;
   }
   VkResult end_vr = cmd->dev->vkt->EndCommandBuffer(cmd->vk_cmd);
   cmd->recording = false;
   if (end_vr != VK_SUCCESS) {
      struct hk_cmd_buffer *hk_cb = hk_cmd_buffer_from_handle(cmd->vk_cmd);
      const char *rfile = (hk_cb && hk_cb->vk.record_result_file)
                             ? hk_cb->vk.record_result_file
                             : "?";
      int rline = hk_cb ? hk_cb->vk.record_result_line : 0;
      aurora_d3d12_log("CloseCommandList EndCommandBuffer failed vr=%d (%s:%d)",
                       (int)end_vr, rfile, rline);
      char dbg[256];
      snprintf(dbg, sizeof(dbg),
               "AuroraD3D12: EndCommandBuffer failed vr=%d (%s:%d)\n",
               (int)end_vr, rfile, rline);
      OutputDebugStringA(dbg);
      /* Never submit a failed command buffer to QueueSubmit2 (which would
       * permanently lose the entire VkDevice). Report OOM to D3D12Core. */
      cmd->has_commands = false;
      if (cmd->dev->rt_callbacks.pfnSetCommandListErrorCb) {
         HRESULT err_hr =
            (end_vr == VK_ERROR_OUT_OF_DEVICE_MEMORY ||
             end_vr == VK_ERROR_OUT_OF_HOST_MEMORY)
               ? E_OUTOFMEMORY
               : E_FAIL;
         cmd->dev->rt_callbacks.pfnSetCommandListErrorCb(cmd->rt_cmdlist, err_hr);
      }
   }
}

static VOID APIENTRY
aurora_d3d12_ResetCommandList_0001(D3D12DDI_HCOMMANDLIST hCmd,
                                   CONST D3D12DDIARG_RESETCOMMANDLIST *pArgs)
{
   struct aurora_d3d12_cmdlist *cmd =
      (struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate;
   if (!cmd || !pArgs)
      return;
   struct aurora_d3d12_cmdalloc *alloc =
      (struct aurora_d3d12_cmdalloc *)pArgs->hDrvCommandAllocator.pDrvPrivate;
   begin_cmdlist_recording(cmd, alloc);
}

static VOID APIENTRY
aurora_d3d12_ResetCommandList_0040(
   D3D12DDI_HCOMMANDLIST hCmd,
   CONST D3D12DDIARG_RESETCOMMANDLIST_0040 *pArgs)
{
   struct aurora_d3d12_cmdlist *cmd =
      (struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate;
   if (!cmd || !pArgs)
      return;
   struct aurora_d3d12_cmdrecorder *rec =
      (struct aurora_d3d12_cmdrecorder *)pArgs->hDrvCommandRecorder.pDrvPrivate;
   struct aurora_d3d12_cmdalloc *alloc = rec ? rec->target_pool : NULL;
   begin_cmdlist_recording(cmd, alloc);
}

/* =========================================================================
 * Subresource Decomposition, Copies & Resolves
 * ========================================================================= */
static uint32_t
extract_subresource_index(const D3D12DDIARG_BUFFER_PLACEMENT *pPlace,
                          D3D12DDIARG_PLACED_RESOURCE layout)
{
   if (layout.Layout == D3D12DDI_RL_SELECT_SUBRESOURCE) {
      /* WDK D3D12 DDI: subresource index is stored in BaseAddress.UMD.Offset!
       * (pLayout is NULL for RL_SELECT_SUBRESOURCE.) */
      if (layout.pLayout)
         return *(const UINT *)layout.pLayout;
      return (uint32_t)pPlace->BaseAddress.UMD.Offset;
   }
   return 0u;
}

static void
decompose_subresource(const struct aurora_d3d12_resource *res,
                      uint32_t sub,
                      uint32_t *out_mip,
                      uint32_t *out_layer,
                      uint32_t *out_plane,
                      VkImageAspectFlags *out_aspect)
{
   uint32_t mips = res->desc.MipLevels ? res->desc.MipLevels : 1u;
   uint32_t arr = (res->desc.ResourceType == D3D12DDI_RT_TEXTURE3D)
                     ? 1u
                     : (res->desc.DepthOrArraySize ? res->desc.DepthOrArraySize : 1u);
   uint32_t planes = aurora_d3d12_format_plane_count(res->desc.Format);
   uint32_t mip = sub % mips;
   uint32_t layer = (sub / mips) % arr;
   uint32_t plane = (planes > 1) ? ((sub / (mips * arr)) % planes) : 0u;

   *out_mip = mip;
   *out_layer = layer;
   *out_plane = plane;

   if (res_has_stencil_vk(res)) {
      *out_aspect = (plane == 1) ? VK_IMAGE_ASPECT_STENCIL_BIT
                                 : VK_IMAGE_ASPECT_DEPTH_BIT;
   } else if (res_is_ds_vk(res)) {
      *out_aspect = VK_IMAGE_ASPECT_DEPTH_BIT;
   } else {
      *out_aspect = VK_IMAGE_ASPECT_COLOR_BIT;
   }
}

static void
parse_pitched_layout(D3D12DDIARG_PLACED_RESOURCE pl_arg,
                     const struct aurora_d3d12_resource *tex,
                     VkImageAspectFlags aspect,
                     uint32_t mip,
                     uint32_t *out_w, uint32_t *out_h, uint32_t *out_d,
                     uint32_t *out_row_len, uint32_t *out_img_h,
                     uint32_t *out_pitch, uint32_t *out_slice_pitch,
                     uint32_t *out_block_bytes, uint32_t *out_block_dim)
{
   DXGI_FORMAT fmt = tex->desc.Format;
   uint32_t phys_w = mip_dim(tex->desc.Width, mip);
   uint32_t phys_h = mip_dim(tex->desc.Height, mip);
   uint32_t phys_d = (tex->desc.ResourceType == D3D12DDI_RT_TEXTURE3D)
                        ? mip_dim(tex->desc.DepthOrArraySize, mip) : 1u;
   uint32_t pitch = 0, slice_pitch = 0;
   bool from_blocks = false;

   if (pl_arg.Layout == D3D12DDI_RL_PLACED_PHYSICAL_SUBRESOURCE_PITCHED &&
       pl_arg.pLayout) {
      const D3D12DDIARG_PHYSICAL_SUBRESOURCE_PITCHED_LAYOUT *pl =
         (const D3D12DDIARG_PHYSICAL_SUBRESOURCE_PITCHED_LAYOUT *)pl_arg.pLayout;
      if (pl->Format != DXGI_FORMAT_UNKNOWN) fmt = pl->Format;
      phys_w = pl->PhysicalWidth;
      phys_h = pl->PhysicalHeight;
      phys_d = pl->PhysicalDepth ? pl->PhysicalDepth : 1u;
      pitch = pl->Pitch;
      slice_pitch = pl->SlicePitch;
      from_blocks = true;
   } else if (pl_arg.Layout == D3D12DDI_RL_PLACED_VIRTUAL_SUBRESOURCE_PITCHED &&
              pl_arg.pLayout) {
      const D3D12DDIARG_VIRTUAL_SUBRESOURCE_PITCHED_LAYOUT *pl =
         (const D3D12DDIARG_VIRTUAL_SUBRESOURCE_PITCHED_LAYOUT *)pl_arg.pLayout;
      if (pl->Format != DXGI_FORMAT_UNKNOWN) fmt = pl->Format;
      phys_w = pl->PhysicalWidth;
      phys_h = pl->PhysicalHeight;
      phys_d = pl->PhysicalDepth ? pl->PhysicalDepth : 1u;
      pitch = pl->Pitch;
      slice_pitch = pl->SlicePitch;
      from_blocks = true;
   }

   uint32_t block_dim = aurora_d3d12_format_block_dim(fmt);
   uint32_t block_bytes = aurora_d3d12_format_block_bytes(fmt);
   if (aspect == VK_IMAGE_ASPECT_STENCIL_BIT) {
      block_dim = 1u;
      block_bytes = 1u;
   } else if (aspect == VK_IMAGE_ASPECT_DEPTH_BIT) {
      block_dim = 1u;
      block_bytes = (tex->vk_format == VK_FORMAT_D16_UNORM) ? 2u : 4u;
   }
   if (block_bytes == 0) block_bytes = 4u;

   uint32_t w = from_blocks ? (phys_w * block_dim) : phys_w;
   uint32_t h = from_blocks ? (phys_h * block_dim) : phys_h;
   uint32_t d = phys_d ? phys_d : 1u;
   uint32_t row_len = (pitch && block_bytes) ? ((pitch / block_bytes) * block_dim) : w;
   uint32_t img_h = h;

   *out_w = w;
   *out_h = h;
   *out_d = d;
   *out_row_len = row_len;
   *out_img_h = img_h;
   *out_pitch = pitch ? pitch : ((row_len / block_dim) * block_bytes);
   *out_slice_pitch = slice_pitch ? slice_pitch : (*out_pitch * (img_h / block_dim));
   *out_block_bytes = block_bytes;
   *out_block_dim = block_dim;
}

/* Convert the 32-bit words of a pitched region of buf in place between
 * float depth and D3D12's D24 copy layout (UNORM24 in the low 24 bits); see
 * d24_convert_spv. Barriers order it after the copy that filled the region
 * and before whatever reads it next. Clobbers the compute bind point;
 * outside a render pass only. */
static bool
d24_convert_region(struct aurora_d3d12_cmdlist *cmd, VkBuffer buf,
                   uint64_t first_byte, uint32_t row_texels,
                   uint32_t pitch_bytes, uint32_t rows,
                   uint32_t slice_bytes, uint32_t slices, bool to_unorm)
{
   struct aurora_d3d12_device *dev = cmd->dev;
   static volatile LONG warned = 0;
   if (!ensure_uav_clear_pipelines(dev) || !dev->uav_clear.pipe_d24_convert) {
      if (InterlockedExchange(&warned, 1) == 0)
         aurora_d3d12_log("D24 copy conversion pipeline unavailable; D24 "
                          "depth copies move float bits");
      return false;
   }
   if (!buf || row_texels == 0 || rows == 0 || slices == 0 ||
       (first_byte & 3u) || (pitch_bytes & 3u) || (slice_bytes & 3u) ||
       first_byte / 4u > UINT32_MAX)
      return false;
   VkDescriptorSet dset = alloc_dset(dev, cmd->alloc, dev->uav_clear.dsl_buf,
                                     false, 0, 1);
   if (!dset)
      return false;
   VkDescriptorBufferInfo bi = { .buffer = buf, .offset = 0, .range = VK_WHOLE_SIZE };
   VkWriteDescriptorSet w = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = dset, .dstBinding = 0, .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .pBufferInfo = &bi,
   };
   dev->vkt->UpdateDescriptorSets(dev->vk_device, 1, &w, 0, NULL);

   struct {
      uint32_t first_word, row_texels, pitch_words, rows;
      uint32_t slice_words, slices, to_unorm, pad;
   } pc = {
      .first_word = (uint32_t)(first_byte / 4u),
      .row_texels = row_texels,
      .pitch_words = pitch_bytes / 4u,
      .rows = rows,
      .slice_words = slice_bytes / 4u,
      .slices = slices,
      .to_unorm = to_unorm ? 1u : 0u,
   };
   emit_full_memory_barrier(cmd);
   dev->vkt->CmdBindPipeline(cmd->vk_cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                             dev->uav_clear.pipe_d24_convert);
   dev->vkt->CmdBindDescriptorSets(cmd->vk_cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                   dev->uav_clear.layout_buf, 0, 1, &dset, 0, NULL);
   cmd->bound_dsets[1].layout = VK_NULL_HANDLE;
   cmd->bound_dsets[1].set0_pso = NULL;
   dev->vkt->CmdPushConstants(cmd->vk_cmd, dev->uav_clear.layout_buf,
                              VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
   dev->vkt->CmdDispatch(cmd->vk_cmd, (row_texels + 7u) / 8u, (rows + 7u) / 8u,
                         slices);
   emit_full_memory_barrier(cmd);
   return true;
}

static void
cmdlist_note_buffer_copy(struct aurora_d3d12_cmdlist *cmd,
                         struct aurora_d3d12_resource *dst, uint64_t dst_off,
                         struct aurora_d3d12_resource *src, uint64_t src_off,
                         uint64_t size)
{
   if (!cmd || !dst || size == 0)
      return;
   /* Invalidate any prior alias whose destination range overlaps this copy. */
   uint32_t out = 0;
   for (uint32_t i = 0; i < cmd->copy_alias_count; i++) {
      struct aurora_d3d12_copy_alias *a = &cmd->copy_aliases[i];
      if (a->dst == dst &&
          dst_off < a->dst_off + a->size &&
          a->dst_off < dst_off + size)
         continue;
      if (out != i)
         cmd->copy_aliases[out] = *a;
      out++;
   }
   cmd->copy_alias_count = out;

   if (!src || !aurora_d3d12_resource_is_cpu_readable(src))
      return;
   if (cmd->copy_alias_count == AURORA_D3D12_MAX_COPY_ALIASES) {
      memmove(&cmd->copy_aliases[0], &cmd->copy_aliases[1],
              (AURORA_D3D12_MAX_COPY_ALIASES - 1u) * sizeof(cmd->copy_aliases[0]));
      cmd->copy_alias_count--;
   }
   cmd->copy_aliases[cmd->copy_alias_count++] = (struct aurora_d3d12_copy_alias){
      .dst = dst,
      .src = src,
      .dst_off = dst_off,
      .src_off = src_off,
      .size = size,
   };
}

static bool
resolve_indirect_cpu_source(struct aurora_d3d12_cmdlist *cmd,
                            struct aurora_d3d12_resource *res,
                            uint64_t off, uint64_t need_bytes,
                            struct aurora_d3d12_resource **out_res,
                            uint64_t *out_off)
{
   if (!cmd || !res || !out_res || !out_off)
      return false;
   if (aurora_d3d12_resource_is_cpu_readable(res)) {
      if (off > res->vk_buffer_size || need_bytes > res->vk_buffer_size - off)
         return false;
      *out_res = res;
      *out_off = off;
      return true;
   }
   for (uint32_t i = cmd->copy_alias_count; i > 0; i--) {
      const struct aurora_d3d12_copy_alias *a = &cmd->copy_aliases[i - 1u];
      if (a->dst == res && off >= a->dst_off &&
          need_bytes <= a->size &&
          (off - a->dst_off) <= a->size - need_bytes &&
          aurora_d3d12_resource_is_live(cmd->dev, a->src) &&
          aurora_d3d12_resource_is_cpu_readable(a->src)) {
         uint64_t soff = a->src_off + (off - a->dst_off);
         if (soff <= a->src->vk_buffer_size &&
             need_bytes <= a->src->vk_buffer_size - soff) {
            *out_res = a->src;
            *out_off = soff;
            return true;
         }
      }
   }
   return false;
}

static VOID APIENTRY
aurora_d3d12_CopyBufferRegion(D3D12DDI_HCOMMANDLIST hCmd,
                              D3D12DDIARG_BUFFER_PLACEMENT Dst,
                              D3D12DDIARG_BUFFER_PLACEMENT Src,
                              UINT64 SrcBytes)
{
   struct aurora_d3d12_cmdlist *cmd =
      (struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate;
   if (!cmd || !cmd->vk_cmd || SrcBytes == 0)
      return;
   struct aurora_d3d12_resource *dst_res =
      (struct aurora_d3d12_resource *)Dst.BaseAddress.UMD.hResource.pDrvPrivate;
   struct aurora_d3d12_resource *src_res =
      (struct aurora_d3d12_resource *)Src.BaseAddress.UMD.hResource.pDrvPrivate;
   if (!dst_res || !src_res || !dst_res->vk_buffer || !src_res->vk_buffer)
      return;
   if (src_res->heap)
      aurora_d3d12_heap_promote_cpu_write(src_res->heap);
   aurora_d3d12_resource_note_gpu_write(dst_res, Dst.BaseAddress.UMD.Offset,
                                        SrcBytes);

   end_render_pass_if_active(cmd);
   flush_pending_uav_barrier_all(cmd);
   VkBufferCopy region = {
      .srcOffset = Src.BaseAddress.UMD.Offset,
      .dstOffset = Dst.BaseAddress.UMD.Offset,
      .size = SrcBytes,
   };
   cmd->dev->vkt->CmdCopyBuffer(cmd->vk_cmd, src_res->vk_buffer,
                                dst_res->vk_buffer, 1, &region);
   cmdlist_note_buffer_copy(cmd, dst_res, region.dstOffset,
                            src_res, region.srcOffset, region.size);
   cmd->has_commands = true;
}

static VOID APIENTRY
aurora_d3d12_CopyTextureRegion(
   D3D12DDI_HCOMMANDLIST hCmd,
   CONST D3D12DDIARG_BUFFER_PLACEMENT *pDst,
   D3D12DDIARG_PLACED_RESOURCE DstLayout,
   UINT DstX, UINT DstY, UINT DstZ,
   CONST D3D12DDIARG_BUFFER_PLACEMENT *pSrc,
   D3D12DDIARG_PLACED_RESOURCE SrcLayout,
   CONST D3D12DDI_BOX *pSrcBox)
{
   struct aurora_d3d12_cmdlist *cmd =
      (struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate;
   if (!cmd || !cmd->vk_cmd || !pDst || !pSrc)
      return;
   struct aurora_d3d12_resource *dst =
      (struct aurora_d3d12_resource *)pDst->BaseAddress.UMD.hResource.pDrvPrivate;
   struct aurora_d3d12_resource *src =
      (struct aurora_d3d12_resource *)pSrc->BaseAddress.UMD.hResource.pDrvPrivate;
   if (!dst || !src)
      return;
   if (src->heap)
      aurora_d3d12_heap_promote_cpu_write(src->heap);
   if (dst->heap)
      aurora_d3d12_heap_disable_write_watch(dst->heap);

   end_render_pass_if_active(cmd);
   flush_pending_clears_for_res(cmd, src);
   flush_pending_clears_for_res(cmd, dst);
   flush_pending_uav_barrier_all(cmd);

   /* Buffer -> Texture */
   if (src->is_buffer && !dst->is_buffer && src->vk_buffer && dst->vk_image) {
      transition_image(cmd, dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
      uint32_t dst_sub = extract_subresource_index(pDst, DstLayout);
      uint32_t mip = 0, layer = 0, plane = 0;
      VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
      decompose_subresource(dst, dst_sub, &mip, &layer, &plane, &aspect);

      uint32_t w, h, d, row_len, img_h, pitch, slice_pitch, bbytes, bdim;
      parse_pitched_layout(SrcLayout, dst, aspect, mip,
                           &w, &h, &d, &row_len, &img_h, &pitch, &slice_pitch,
                           &bbytes, &bdim);

      uint64_t buf_off = pSrc->BaseAddress.UMD.Offset;
      if (pSrcBox) {
         if (pSrcBox->Right <= pSrcBox->Left ||
             pSrcBox->Bottom <= pSrcBox->Top ||
             pSrcBox->Back <= pSrcBox->Front)
            return;
         buf_off += (uint64_t)pSrcBox->Front * slice_pitch +
                    (uint64_t)(pSrcBox->Top / bdim) * pitch +
                    (uint64_t)(pSrcBox->Left / bdim) * bbytes;
         w = (uint32_t)(pSrcBox->Right - pSrcBox->Left);
         h = (uint32_t)(pSrcBox->Bottom - pSrcBox->Top);
         d = (uint32_t)(pSrcBox->Back - pSrcBox->Front);
      }

      uint32_t mw = mip_dim(dst->desc.Width, mip);
      uint32_t mh = mip_dim(dst->desc.Height, mip);
      uint32_t md = (dst->desc.ResourceType == D3D12DDI_RT_TEXTURE3D)
                       ? mip_dim(dst->desc.DepthOrArraySize, mip) : 1u;
      if (DstX < mw && w > mw - DstX) w = mw - DstX;
      if (DstY < mh && h > mh - DstY) h = mh - DstY;
      if (DstZ < md && d > md - DstZ) d = md - DstZ;

      VkBufferImageCopy bic = {
         .bufferOffset = buf_off,
         .bufferRowLength = row_len,
         .bufferImageHeight = img_h,
         .imageSubresource = {
            .aspectMask = aspect,
            .mipLevel = mip,
            .baseArrayLayer = layer,
            .layerCount = 1,
         },
         .imageOffset = { (int32_t)DstX, (int32_t)DstY, (int32_t)DstZ },
         .imageExtent = { w ? w : 1u, h ? h : 1u, d ? d : 1u },
      };
      VkBuffer copy_src = src->vk_buffer;
      if (res_depth_is_emulated_d24(dst, aspect) && w && h && d) {
         /* The footprint holds UNORM24 words; the image stores float depth.
          * Convert a copy of the region so the application's buffer stays
          * untouched. */
         const uint64_t span = (uint64_t)(d - 1u) * slice_pitch +
                               (uint64_t)(h - 1u) * pitch + (uint64_t)w * 4u;
         VkBuffer tmp = alloc_temp_buf_usage(
            cmd->dev, cmd->alloc, span,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
               VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
               VK_BUFFER_USAGE_TRANSFER_DST_BIT);
         if (tmp) {
            emit_full_memory_barrier(cmd);
            VkBufferCopy bc = { .srcOffset = buf_off, .dstOffset = 0, .size = span };
            cmd->dev->vkt->CmdCopyBuffer(cmd->vk_cmd, src->vk_buffer, tmp, 1, &bc);
            if (d24_convert_region(cmd, tmp, 0, w, pitch, h, slice_pitch, d,
                                   false)) {
               copy_src = tmp;
               bic.bufferOffset = 0;
            }
            transition_image(cmd, dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
         }
      }
      cmd->dev->vkt->CmdCopyBufferToImage(
         cmd->vk_cmd, copy_src, dst->vk_image,
         VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bic);
      cmd->has_commands = true;
      return;
   }

   /* Texture -> Buffer */
   if (!src->is_buffer && dst->is_buffer && src->vk_image && dst->vk_buffer) {
      transition_image(cmd, src, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
      uint32_t src_sub = extract_subresource_index(pSrc, SrcLayout);
      uint32_t mip = 0, layer = 0, plane = 0;
      VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
      decompose_subresource(src, src_sub, &mip, &layer, &plane, &aspect);

      uint32_t w, h, d, row_len, img_h, pitch, slice_pitch, bbytes, bdim;
      parse_pitched_layout(DstLayout, src, aspect, mip,
                           &w, &h, &d, &row_len, &img_h, &pitch, &slice_pitch,
                           &bbytes, &bdim);

      int32_t sx = 0, sy = 0, sz = 0;
      if (pSrcBox) {
         if (pSrcBox->Right <= pSrcBox->Left ||
             pSrcBox->Bottom <= pSrcBox->Top ||
             pSrcBox->Back <= pSrcBox->Front)
            return;
         sx = (int32_t)pSrcBox->Left;
         sy = (int32_t)pSrcBox->Top;
         sz = (int32_t)pSrcBox->Front;
         w = (uint32_t)(pSrcBox->Right - pSrcBox->Left);
         h = (uint32_t)(pSrcBox->Bottom - pSrcBox->Top);
         d = (uint32_t)(pSrcBox->Back - pSrcBox->Front);
      }

      uint32_t mw = mip_dim(src->desc.Width, mip);
      uint32_t mh = mip_dim(src->desc.Height, mip);
      uint32_t md = (src->desc.ResourceType == D3D12DDI_RT_TEXTURE3D)
                       ? mip_dim(src->desc.DepthOrArraySize, mip) : 1u;
      if ((uint32_t)sx < mw && w > mw - (uint32_t)sx) w = mw - (uint32_t)sx;
      if ((uint32_t)sy < mh && h > mh - (uint32_t)sy) h = mh - (uint32_t)sy;
      if ((uint32_t)sz < md && d > md - (uint32_t)sz) d = md - (uint32_t)sz;

      uint64_t buf_off = pDst->BaseAddress.UMD.Offset +
                         (uint64_t)DstZ * slice_pitch +
                         (uint64_t)(DstY / bdim) * pitch +
                         (uint64_t)(DstX / bdim) * bbytes;

      VkBufferImageCopy bic = {
         .bufferOffset = buf_off,
         .bufferRowLength = row_len,
         .bufferImageHeight = img_h,
         .imageSubresource = {
            .aspectMask = aspect,
            .mipLevel = mip,
            .baseArrayLayer = layer,
            .layerCount = 1,
         },
         .imageOffset = { sx, sy, sz },
         .imageExtent = { w ? w : 1u, h ? h : 1u, d ? d : 1u },
      };
      const uint64_t rows = DIV_ROUND_UP(bic.imageExtent.height, bdim);
      const uint64_t slice = MAX2((uint64_t)slice_pitch,
                                  (uint64_t)pitch * DIV_ROUND_UP(img_h, bdim));
      aurora_d3d12_resource_note_gpu_write(
         dst, buf_off, slice * (bic.imageExtent.depth - 1u) + pitch * rows);
      cmd->dev->vkt->CmdCopyImageToBuffer(
         cmd->vk_cmd, src->vk_image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
         dst->vk_buffer, 1, &bic);
      /* D24 depth leaves the copy as UNORM24 words (the image stores float). */
      if (res_depth_is_emulated_d24(src, aspect) && w && h && d)
         d24_convert_region(cmd, dst->vk_buffer, buf_off, w, pitch, h,
                            slice_pitch, d, true);
      cmd->has_commands = true;
      return;
   }

   /* Texture -> Texture */
   if (!src->is_buffer && !dst->is_buffer && src->vk_image && dst->vk_image) {
      transition_image(cmd, src, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
      transition_image(cmd, dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);

      uint32_t src_sub = extract_subresource_index(pSrc, SrcLayout);
      uint32_t dst_sub = extract_subresource_index(pDst, DstLayout);
      uint32_t smip = 0, slayer = 0, splane = 0;
      uint32_t dmip = 0, dlayer = 0, dplane = 0;
      VkImageAspectFlags saspect = VK_IMAGE_ASPECT_COLOR_BIT;
      VkImageAspectFlags daspect = VK_IMAGE_ASPECT_COLOR_BIT;
      decompose_subresource(src, src_sub, &smip, &slayer, &splane, &saspect);
      decompose_subresource(dst, dst_sub, &dmip, &dlayer, &dplane, &daspect);

      uint32_t w = mip_dim(src->desc.Width, smip);
      uint32_t h = mip_dim(src->desc.Height, smip);
      uint32_t d = (src->desc.ResourceType == D3D12DDI_RT_TEXTURE3D)
                      ? mip_dim(src->desc.DepthOrArraySize, smip) : 1u;
      int32_t sx = 0, sy = 0, sz = 0;
      if (pSrcBox) {
         if (pSrcBox->Right <= pSrcBox->Left ||
             pSrcBox->Bottom <= pSrcBox->Top ||
             pSrcBox->Back <= pSrcBox->Front)
            return;
         sx = (int32_t)pSrcBox->Left;
         sy = (int32_t)pSrcBox->Top;
         sz = (int32_t)pSrcBox->Front;
         w = (uint32_t)(pSrcBox->Right - pSrcBox->Left);
         h = (uint32_t)(pSrcBox->Bottom - pSrcBox->Top);
         d = (uint32_t)(pSrcBox->Back - pSrcBox->Front);
         uint32_t smw = mip_dim(src->desc.Width, smip);
         uint32_t smh = mip_dim(src->desc.Height, smip);
         uint32_t smd = (src->desc.ResourceType == D3D12DDI_RT_TEXTURE3D)
                           ? mip_dim(src->desc.DepthOrArraySize, smip) : 1u;
         if ((uint32_t)sx < smw && w > smw - (uint32_t)sx) w = smw - (uint32_t)sx;
         if ((uint32_t)sy < smh && h > smh - (uint32_t)sy) h = smh - (uint32_t)sy;
         if ((uint32_t)sz < smd && d > smd - (uint32_t)sz) d = smd - (uint32_t)sz;
      }

      if (saspect == daspect) {
         VkImageCopy ic = {
            .srcSubresource = { saspect, smip, slayer, 1 },
            .srcOffset = { sx, sy, sz },
            .dstSubresource = { daspect, dmip, dlayer, 1 },
            .dstOffset = { (int32_t)DstX, (int32_t)DstY, (int32_t)DstZ },
            .extent = { w ? w : 1u, h ? h : 1u, d ? d : 1u },
         };
         cmd->dev->vkt->CmdCopyImage(
            cmd->vk_cmd, src->vk_image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            dst->vk_image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &ic);
      } else {
         /* Cross-aspect copy (e.g. D32S8 depth/stencil <-> R32/R8 color):
          * bounce through a temporary device-local staging buffer. */
         uint32_t eb = (saspect == VK_IMAGE_ASPECT_STENCIL_BIT ||
                        daspect == VK_IMAGE_ASPECT_STENCIL_BIT) ? 1u : 4u;
         uint64_t staging_sz = (uint64_t)w * (uint64_t)h * (uint64_t)d * eb;
         /* Copies move bits; a D24 plane holds float depth, so the word
          * crossing to or from it converts (UNORM24 in the low 24 bits). */
         const bool src_d24 = res_depth_is_emulated_d24(src, saspect);
         const bool dst_d24 = res_depth_is_emulated_d24(dst, daspect);
         const bool d24_cross = (src_d24 != dst_d24) && eb == 4u;
         VkBuffer tmp = d24_cross
            ? alloc_temp_buf_usage(cmd->dev, cmd->alloc, staging_sz,
                                   VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                      VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                      VK_BUFFER_USAGE_TRANSFER_DST_BIT)
            : alloc_temp_staging_buf(cmd->dev, cmd->alloc, staging_sz);
         if (!tmp)
            return;
         VkBufferImageCopy sbic = {
            .bufferOffset = 0,
            .bufferRowLength = w,
            .bufferImageHeight = h,
            .imageSubresource = { saspect, smip, slayer, 1 },
            .imageOffset = { sx, sy, sz },
            .imageExtent = { w ? w : 1u, h ? h : 1u, d ? d : 1u },
         };
         cmd->dev->vkt->CmdCopyImageToBuffer(
            cmd->vk_cmd, src->vk_image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            tmp, 1, &sbic);
         emit_full_memory_barrier(cmd);
         if (d24_cross && w && h && d) {
            d24_convert_region(cmd, tmp, 0, w, w * 4u, h, w * h * 4u, d,
                               src_d24);
            transition_image(cmd, src, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
            transition_image(cmd, dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
         }
         VkBufferImageCopy dbic = {
            .bufferOffset = 0,
            .bufferRowLength = w,
            .bufferImageHeight = h,
            .imageSubresource = { daspect, dmip, dlayer, 1 },
            .imageOffset = { (int32_t)DstX, (int32_t)DstY, (int32_t)DstZ },
            .imageExtent = { w ? w : 1u, h ? h : 1u, d ? d : 1u },
         };
         cmd->dev->vkt->CmdCopyBufferToImage(
            cmd->vk_cmd, tmp, dst->vk_image,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &dbic);
      }
      cmd->has_commands = true;
   }
}

static VOID APIENTRY
aurora_d3d12_ResourceCopy(D3D12DDI_HCOMMANDLIST hCmd,
                          D3D12DDI_HRESOURCE hDst,
                          D3D12DDI_HRESOURCE hSrc)
{
   struct aurora_d3d12_cmdlist *cmd =
      (struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate;
   struct aurora_d3d12_resource *dst =
      (struct aurora_d3d12_resource *)hDst.pDrvPrivate;
   struct aurora_d3d12_resource *src =
      (struct aurora_d3d12_resource *)hSrc.pDrvPrivate;
   if (!cmd || !cmd->vk_cmd || !dst || !src)
      return;
   if (src->heap)
      aurora_d3d12_heap_promote_cpu_write(src->heap);
   aurora_d3d12_resource_note_gpu_write(
      dst, 0, dst->is_buffer ? src->desc.Width : AURORA_WHOLE_RESOURCE);

   end_render_pass_if_active(cmd);
   flush_pending_clears_for_res(cmd, src);
   flush_pending_clears_for_res(cmd, dst);
   flush_pending_uav_barrier_all(cmd);
   if (dst->is_buffer && src->is_buffer && dst->vk_buffer && src->vk_buffer) {
      uint64_t copy_sz =
         src->desc.Width < dst->desc.Width ? src->desc.Width : dst->desc.Width;
      if (copy_sz > 0 && cmd->conditional_active &&
          copy_sz <= (uint64_t)64u * 1024u * 1024u) {
         VkBuffer tmp_dst = alloc_temp_buf_usage(
            cmd->dev, cmd->alloc, copy_sz,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
               VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
               VK_BUFFER_USAGE_TRANSFER_DST_BIT);
         VkBuffer tmp_src = alloc_temp_buf_usage(
            cmd->dev, cmd->alloc, copy_sz,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
               VK_BUFFER_USAGE_TRANSFER_DST_BIT);
         if (tmp_dst && tmp_src) {
            VkBufferCopy bc = { .srcOffset = 0, .dstOffset = 0, .size = copy_sz };
            cmd->dev->vkt->CmdCopyBuffer(cmd->vk_cmd, dst->vk_buffer, tmp_dst, 1, &bc);
            cmd->dev->vkt->CmdCopyBuffer(cmd->vk_cmd, src->vk_buffer, tmp_src, 1, &bc);
            emit_full_memory_barrier(cmd);
            if (dispatch_buf_copy_or_cut16(cmd, tmp_dst, 0, tmp_src, 0, 0,
                                           (uint32_t)((copy_sz + 3u) / 4u), 0)) {
               emit_full_memory_barrier(cmd);
               cmd->dev->vkt->CmdCopyBuffer(cmd->vk_cmd, tmp_dst, dst->vk_buffer, 1, &bc);
               cmd->has_commands = true;
               return;
            }
         }
      }
      VkBufferCopy bc = {
         .srcOffset = 0, .dstOffset = 0,
         .size = copy_sz,
      };
      if (bc.size > 0) {
         cmd->dev->vkt->CmdCopyBuffer(cmd->vk_cmd, src->vk_buffer,
                                      dst->vk_buffer, 1, &bc);
         cmdlist_note_buffer_copy(cmd, dst, 0, src, 0, bc.size);
         cmd->has_commands = true;
      }
   } else if (!dst->is_buffer && !src->is_buffer && dst->vk_image && src->vk_image) {
      uint32_t mips = src->desc.MipLevels ? src->desc.MipLevels : 1u;
      if (dst->desc.MipLevels && dst->desc.MipLevels < mips)
         mips = dst->desc.MipLevels;
      uint32_t layers = (src->desc.ResourceType == D3D12DDI_RT_TEXTURE3D)
                           ? 1u
                           : (src->desc.DepthOrArraySize ? src->desc.DepthOrArraySize : 1u);
      VkImageAspectFlags aspect = res_is_ds_vk(src) ? VK_IMAGE_ASPECT_DEPTH_BIT
                                                    : VK_IMAGE_ASPECT_COLOR_BIT;
      if (res_has_stencil_vk(src) && res_has_stencil_vk(dst))
         aspect |= VK_IMAGE_ASPECT_STENCIL_BIT;

      /* Vulkan CmdCopyImage is not predicated by VK_EXT_conditional_rendering,
       * while CmdDispatch IS. Copy via staging buffers + predicated compute
       * shader so skipped ResourceCopy preserves dst (test_conditional_rendering). */
      if (cmd->conditional_active && aspect == VK_IMAGE_ASPECT_COLOR_BIT &&
          src->desc.SampleDesc.Count <= 1 && dst->desc.SampleDesc.Count <= 1 &&
          ensure_uav_clear_pipelines(cmd->dev) &&
          cmd->dev->uav_clear.pipe_buf_copy_or_cut16) {
         uint32_t bdim = aurora_d3d12_format_block_dim(src->desc.Format);
         uint32_t bbytes = aurora_d3d12_format_block_bytes(src->desc.Format);
         if (bdim > 0 && bbytes > 0) {
            bool all_ok = true;
            transition_image(cmd, src, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
            for (uint32_t m = 0; m < mips; m++) {
               uint32_t mw = mip_dim(src->desc.Width, m);
               uint32_t mh = mip_dim(src->desc.Height, m);
               uint32_t md = (src->desc.ResourceType == D3D12DDI_RT_TEXTURE3D)
                                ? mip_dim(src->desc.DepthOrArraySize, m) : 1u;
               uint64_t bx = ((uint64_t)mw + bdim - 1u) / bdim;
               uint64_t by = ((uint64_t)mh + bdim - 1u) / bdim;
               uint64_t bytes = bx * by * md * layers * bbytes;
               if (bytes == 0 || bytes > (uint64_t)64u * 1024u * 1024u) {
                  all_ok = false;
                  break;
               }
               VkBuffer tmp_dst = alloc_temp_buf_usage(
                  cmd->dev, cmd->alloc, bytes,
                  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                     VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                     VK_BUFFER_USAGE_TRANSFER_DST_BIT);
               VkBuffer tmp_src = alloc_temp_buf_usage(
                  cmd->dev, cmd->alloc, bytes,
                  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                     VK_BUFFER_USAGE_TRANSFER_DST_BIT);
               if (!tmp_dst || !tmp_src) {
                  all_ok = false;
                  break;
               }
               VkBufferImageCopy bic = {
                  .imageSubresource = { aspect, m, 0, layers },
                  .imageOffset = { 0, 0, 0 },
                  .imageExtent = { mw, mh, md },
               };
               transition_image(cmd, dst, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
               cmd->dev->vkt->CmdCopyImageToBuffer(
                  cmd->vk_cmd, dst->vk_image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                  tmp_dst, 1, &bic);
               cmd->dev->vkt->CmdCopyImageToBuffer(
                  cmd->vk_cmd, src->vk_image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                  tmp_src, 1, &bic);
               emit_full_memory_barrier(cmd);
               dispatch_buf_copy_or_cut16(cmd, tmp_dst, 0, tmp_src, 0, 0,
                                          (uint32_t)((bytes + 3u) / 4u), 0);
               emit_full_memory_barrier(cmd);
               transition_image(cmd, dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
               cmd->dev->vkt->CmdCopyBufferToImage(
                  cmd->vk_cmd, tmp_dst, dst->vk_image,
                  VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bic);
            }
            if (all_ok) {
               cmd->has_commands = true;
               return;
            }
         }
      }

      transition_image(cmd, src, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
      transition_image(cmd, dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);

      VkImageCopy regions[16];
      uint32_t rcnt = 0;
      for (uint32_t m = 0; m < mips; m++) {
         regions[rcnt++] = (VkImageCopy){
            .srcSubresource = { aspect, m, 0, layers },
            .srcOffset = { 0, 0, 0 },
            .dstSubresource = { aspect, m, 0, layers },
            .dstOffset = { 0, 0, 0 },
            .extent = {
               mip_dim(src->desc.Width, m),
               mip_dim(src->desc.Height, m),
               (src->desc.ResourceType == D3D12DDI_RT_TEXTURE3D)
                  ? mip_dim(src->desc.DepthOrArraySize, m) : 1u,
            },
         };
         if (rcnt == 16) {
            cmd->dev->vkt->CmdCopyImage(
               cmd->vk_cmd, src->vk_image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
               dst->vk_image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, rcnt, regions);
            rcnt = 0;
         }
      }
      if (rcnt > 0) {
         cmd->dev->vkt->CmdCopyImage(
            cmd->vk_cmd, src->vk_image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            dst->vk_image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, rcnt, regions);
      }
      cmd->has_commands = true;
   }
}

static VkResolveModeFlagBits
conv_resolve_mode(D3D12DDI_RESOLVE_MODE mode)
{
   switch (mode) {
   case D3D12DDI_RESOLVE_MODE_MIN: return VK_RESOLVE_MODE_MIN_BIT;
   case D3D12DDI_RESOLVE_MODE_MAX: return VK_RESOLVE_MODE_MAX_BIT;
   case D3D12DDI_RESOLVE_MODE_AVERAGE: return VK_RESOLVE_MODE_AVERAGE_BIT;
   default: return VK_RESOLVE_MODE_SAMPLE_ZERO_BIT;
   }
}

static void
resolve_subresource_common(struct aurora_d3d12_cmdlist *cmd,
                           struct aurora_d3d12_resource *dst, UINT DstSub,
                           UINT DstX, UINT DstY,
                           struct aurora_d3d12_resource *src, UINT SrcSub,
                           const D3D12DDI_RECT *pSrcRect,
                           DXGI_FORMAT Fmt,
                           D3D12DDI_RESOLVE_MODE ResolveMode)
{
   if (!cmd || !cmd->vk_cmd || !dst || !src || !dst->vk_image || !src->vk_image)
      return;

   end_render_pass_if_active(cmd);
   flush_pending_clears_for_res(cmd, src);
   flush_pending_clears_for_res(cmd, dst);
   flush_pending_uav_barrier_all(cmd);

   uint32_t smip = 0, slayer = 0, splane = 0;
   uint32_t dmip = 0, dlayer = 0, dplane = 0;
   VkImageAspectFlags saspect = VK_IMAGE_ASPECT_COLOR_BIT;
   VkImageAspectFlags daspect = VK_IMAGE_ASPECT_COLOR_BIT;
   decompose_subresource(src, SrcSub, &smip, &slayer, &splane, &saspect);
   decompose_subresource(dst, DstSub, &dmip, &dlayer, &dplane, &daspect);

   uint32_t w = mip_dim(src->desc.Width, smip);
   uint32_t h = mip_dim(src->desc.Height, smip);
   int32_t sx = 0, sy = 0;
   if (pSrcRect) {
      sx = pSrcRect->left;
      sy = pSrcRect->top;
      if (pSrcRect->right <= pSrcRect->left || pSrcRect->bottom <= pSrcRect->top)
         return;
      w = (uint32_t)(pSrcRect->right - pSrcRect->left);
      h = (uint32_t)(pSrcRect->bottom - pSrcRect->top);
   }

   /* DECOMPRESS into a multisampled destination keeps every sample, and of
    * a single-sampled source has nothing to average: either way it is a
    * copy (or nothing, in place). vkCmdResolveImage needs a multisampled
    * source and a single-sample destination (test_multisample_resolve). */
   if (ResolveMode == D3D12DDI_RESOLVE_MODE_DECOMPRESS &&
       (dst->desc.SampleDesc.Count > 1 || src->desc.SampleDesc.Count <= 1)) {
      if (src == dst && SrcSub == DstSub && sx == (int32_t)DstX &&
          sy == (int32_t)DstY)
         return;
      VkImageLayout sl = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
      VkImageLayout dl = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
      if (src == dst) {
         sl = dl = VK_IMAGE_LAYOUT_GENERAL;
         transition_image(cmd, src, VK_IMAGE_LAYOUT_GENERAL);
      } else {
         transition_image(cmd, src, sl);
         transition_image(cmd, dst, dl);
      }
      VkImageCopy2 cr = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_COPY_2,
         .srcSubresource = { saspect, smip, slayer, 1 },
         .srcOffset = { sx, sy, 0 },
         .dstSubresource = { daspect, dmip, dlayer, 1 },
         .dstOffset = { (int32_t)DstX, (int32_t)DstY, 0 },
         .extent = { w ? w : 1u, h ? h : 1u, 1 },
      };
      VkCopyImageInfo2 ci = {
         .sType = VK_STRUCTURE_TYPE_COPY_IMAGE_INFO_2,
         .srcImage = src->vk_image,
         .srcImageLayout = sl,
         .dstImage = dst->vk_image,
         .dstImageLayout = dl,
         .regionCount = 1,
         .pRegions = &cr,
      };
      cmd->dev->vkt->CmdCopyImage2(cmd->vk_cmd, &ci);
      cmd->has_commands = true;
      return;
   }

   /* vkCmdResolveImage averages in the images' own format and needs both
    * images to share it. A resolve in another format (UNORM resolve of an
    * sRGB image, test_multisample_resolve_strongly_typed) goes through the
    * attachment path below with views in the resolve format. */
   const VkFormat rfmt = aurora_d3d12_dxgi_to_vk_format(Fmt);
   const bool same_fmt = src->vk_format == dst->vk_format &&
                         (rfmt == VK_FORMAT_UNDEFINED || rfmt == src->vk_format);
   if (saspect == VK_IMAGE_ASPECT_COLOR_BIT && same_fmt &&
       (ResolveMode == D3D12DDI_RESOLVE_MODE_AVERAGE ||
        ResolveMode == D3D12DDI_RESOLVE_MODE_DECOMPRESS)) {
      /* Vulkan CmdResolveImage2 is not predicated by VK_EXT_conditional_rendering.
       * When predicated, resolve into a temp 1x image then conditionally copy
       * into dst via predicated compute shader (test_conditional_rendering). */
      if (cmd->conditional_active && src->desc.SampleDesc.Count > 1 &&
          dst->desc.SampleDesc.Count <= 1 && w > 0 && h > 0 &&
          ensure_uav_clear_pipelines(cmd->dev) &&
          cmd->dev->uav_clear.pipe_buf_copy_or_cut16) {
         uint32_t bdim = aurora_d3d12_format_block_dim(dst->desc.Format);
         uint32_t bbytes = aurora_d3d12_format_block_bytes(dst->desc.Format);
         uint64_t bytes = (uint64_t)w * h * bbytes;
         if (bdim == 1 && bbytes > 0 && bytes > 0 &&
             bytes <= (uint64_t)64u * 1024u * 1024u) {
            VkImageCreateInfo tici = {
               .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
               .imageType = VK_IMAGE_TYPE_2D,
               .format = dst->vk_format,
               .extent = { w, h, 1 },
               .mipLevels = 1,
               .arrayLayers = 1,
               .samples = VK_SAMPLE_COUNT_1_BIT,
               .tiling = VK_IMAGE_TILING_OPTIMAL,
               .usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                        VK_IMAGE_USAGE_TRANSFER_DST_BIT,
               .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
               .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            };
            VkImage tmp_img = alloc_temp_image(cmd->dev, cmd->alloc, &tici);
            VkBuffer tmp_dst = alloc_temp_buf_usage(
               cmd->dev, cmd->alloc, bytes,
               VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                  VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                  VK_BUFFER_USAGE_TRANSFER_DST_BIT);
            VkBuffer tmp_src = alloc_temp_buf_usage(
               cmd->dev, cmd->alloc, bytes,
               VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                  VK_BUFFER_USAGE_TRANSFER_DST_BIT);
            if (tmp_img && tmp_dst && tmp_src) {
               VkImageMemoryBarrier2 imb = {
                  .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                  .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                  .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
                  .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                  .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
                  .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
                  .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                  .image = tmp_img,
                  .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
               };
               VkDependencyInfo dep = {
                  .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                  .imageMemoryBarrierCount = 1,
                  .pImageMemoryBarriers = &imb,
               };
               cmd->dev->vkt->CmdPipelineBarrier2(cmd->vk_cmd, &dep);
               transition_image(cmd, src, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);

               VkImageResolve2 region = {
                  .sType = VK_STRUCTURE_TYPE_IMAGE_RESOLVE_2,
                  .srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, smip, slayer, 1 },
                  .srcOffset = { sx, sy, 0 },
                  .dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
                  .dstOffset = { 0, 0, 0 },
                  .extent = { w, h, 1 },
               };
               VkResolveImageInfo2 rinfo = {
                  .sType = VK_STRUCTURE_TYPE_RESOLVE_IMAGE_INFO_2,
                  .srcImage = src->vk_image,
                  .srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                  .dstImage = tmp_img,
                  .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                  .regionCount = 1,
                  .pRegions = &region,
               };
               cmd->dev->vkt->CmdResolveImage2(cmd->vk_cmd, &rinfo);

               imb.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
               imb.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
               cmd->dev->vkt->CmdPipelineBarrier2(cmd->vk_cmd, &dep);
               transition_image(cmd, dst, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);

               VkBufferImageCopy dst_bic = {
                  .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, dmip, dlayer, 1 },
                  .imageOffset = { (int32_t)DstX, (int32_t)DstY, 0 },
                  .imageExtent = { w, h, 1 },
               };
               VkBufferImageCopy src_bic = {
                  .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
                  .imageOffset = { 0, 0, 0 },
                  .imageExtent = { w, h, 1 },
               };
               cmd->dev->vkt->CmdCopyImageToBuffer(
                  cmd->vk_cmd, dst->vk_image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                  tmp_dst, 1, &dst_bic);
               cmd->dev->vkt->CmdCopyImageToBuffer(
                  cmd->vk_cmd, tmp_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                  tmp_src, 1, &src_bic);
               emit_full_memory_barrier(cmd);
               dispatch_buf_copy_or_cut16(cmd, tmp_dst, 0, tmp_src, 0, 0,
                                          (uint32_t)((bytes + 3u) / 4u), 0);
               emit_full_memory_barrier(cmd);
               transition_image(cmd, dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
               cmd->dev->vkt->CmdCopyBufferToImage(
                  cmd->vk_cmd, tmp_dst, dst->vk_image,
                  VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &dst_bic);
               cmd->has_commands = true;
               return;
            }
         }
      }

      transition_image(cmd, src, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
      transition_image(cmd, dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);

      VkImageResolve2 region = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_RESOLVE_2,
         .srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, smip, slayer, 1 },
         .srcOffset = { sx, sy, 0 },
         .dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, dmip, dlayer, 1 },
         .dstOffset = { (int32_t)DstX, (int32_t)DstY, 0 },
         .extent = { w ? w : 1u, h ? h : 1u, 1 },
      };
      VkResolveImageInfo2 rinfo = {
         .sType = VK_STRUCTURE_TYPE_RESOLVE_IMAGE_INFO_2,
         .srcImage = src->vk_image,
         .srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
         .dstImage = dst->vk_image,
         .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
         .regionCount = 1,
         .pRegions = &region,
      };
      cmd->dev->vkt->CmdResolveImage2(cmd->vk_cmd, &rinfo);
      cmd->has_commands = true;
      return;
   }

   /* Depth/stencil or MIN/MAX resolve via dynamic rendering resolve attachment */
   VkFormat vkf = aurora_d3d12_dxgi_to_vk_format(Fmt);
   if (vkf == VK_FORMAT_UNDEFINED || res_is_ds_vk(src))
      vkf = src->vk_format;

   VkImageViewCreateInfo svci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = src->vk_image,
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = vkf,
      .subresourceRange = { saspect, smip, 1, slayer, 1 },
   };
   /* A resolve attachment writes at the source coordinates. When the
    * destination point differs (ResolveSubresourceRegion with DstX/DstY,
    * test_multisample_resolve_formats "offset"), resolve into a temporary
    * image at the source coordinates and copy the region to DstX/DstY. */
   const VkFormat dfmt = res_is_ds_vk(dst) ? dst->vk_format : vkf;
   /* The destination also needs attachment usage to be a resolve target;
    * a plain texture (no RT/DS flag) resolves through the temporary too. */
   const bool dst_attachable =
      saspect == VK_IMAGE_ASPECT_COLOR_BIT
         ? (dst->is_primary ||
            (dst->desc.Flags & D3D12DDI_RESOURCE_FLAG_0003_RENDER_TARGET))
         : !!(dst->desc.Flags & D3D12DDI_RESOURCE_FLAG_0003_DEPTH_STENCIL);
   const bool via_temp = (int32_t)DstX != sx || (int32_t)DstY != sy ||
                         !dst_attachable;
   VkImage tmp = VK_NULL_HANDLE;
   if (via_temp) {
      VkImageCreateInfo tci = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
         .imageType = VK_IMAGE_TYPE_2D,
         .format = dfmt,
         .extent = { (uint32_t)sx + (w ? w : 1u), (uint32_t)sy + (h ? h : 1u), 1 },
         .mipLevels = 1,
         .arrayLayers = 1,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .tiling = VK_IMAGE_TILING_OPTIMAL,
         .usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                  (saspect == VK_IMAGE_ASPECT_COLOR_BIT
                      ? VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT
                      : VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT),
         .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
         .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
      };
      tmp = alloc_temp_image(cmd->dev, cmd->alloc, &tci);
      if (!tmp) {
         aurora_d3d12_log("resolve: temp image %ux%u fmt=%d failed; dst offset "
                          "(%u,%u) ignored", tci.extent.width, tci.extent.height,
                          (int)dfmt, DstX, DstY);
      }
   }

   VkImageViewCreateInfo dvci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = tmp ? tmp : dst->vk_image,
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = dfmt,
      .subresourceRange = tmp ? (VkImageSubresourceRange){ daspect, 0, 1, 0, 1 }
                              : (VkImageSubresourceRange){ daspect, dmip, 1, dlayer, 1 },
   };
   VkImageView sv = VK_NULL_HANDLE, dv = VK_NULL_HANDLE;
   if (cmd->dev->vkt->CreateImageView(cmd->dev->vk_device, &svci, NULL, &sv) != VK_SUCCESS ||
       cmd->dev->vkt->CreateImageView(cmd->dev->vk_device, &dvci, NULL, &dv) != VK_SUCCESS) {
      if (sv) cmd->dev->vkt->DestroyImageView(cmd->dev->vk_device, sv, NULL);
      if (dv) cmd->dev->vkt->DestroyImageView(cmd->dev->vk_device, dv, NULL);
      return;
   }
   alloc_track_temp_view(cmd->alloc, sv);
   alloc_track_temp_view(cmd->alloc, dv);

   VkImageLayout lay = res_is_ds_vk(src)
                          ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL
                          : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
   transition_image(cmd, src, lay);
   if (tmp) {
      VkImageMemoryBarrier2 tb = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
         .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
         .newLayout = lay,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = tmp,
         .subresourceRange = { daspect, 0, 1, 0, 1 },
      };
      if (res_has_stencil_vk(dst))
         tb.subresourceRange.aspectMask =
            VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
      VkDependencyInfo tdep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &tb,
      };
      cmd->dev->vkt->CmdPipelineBarrier2(cmd->vk_cmd, &tdep);
   } else {
      transition_image(cmd, dst, lay);
   }

   VkRenderingAttachmentInfo att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = sv,
      .imageLayout = lay,
      .resolveMode = conv_resolve_mode(ResolveMode),
      .resolveImageView = dv,
      .resolveImageLayout = lay,
      .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   VkRenderingInfo ri = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = { { sx, sy }, { w ? w : 1u, h ? h : 1u } },
      .layerCount = 1,
      .colorAttachmentCount = (saspect == VK_IMAGE_ASPECT_COLOR_BIT) ? 1u : 0u,
      .pColorAttachments = (saspect == VK_IMAGE_ASPECT_COLOR_BIT) ? &att : NULL,
      .pDepthAttachment = (saspect == VK_IMAGE_ASPECT_DEPTH_BIT) ? &att : NULL,
      .pStencilAttachment = (saspect == VK_IMAGE_ASPECT_STENCIL_BIT) ? &att : NULL,
   };
   cmd->dev->vkt->CmdBeginRendering(cmd->vk_cmd, &ri);
   cmd->dev->vkt->CmdEndRendering(cmd->vk_cmd);
   cmd->has_commands = true;

   if (tmp) {
      VkImageMemoryBarrier2 tb = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
         .srcAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
         .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
         .oldLayout = lay,
         .newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = tmp,
         .subresourceRange = { daspect, 0, 1, 0, 1 },
      };
      if (res_has_stencil_vk(dst))
         tb.subresourceRange.aspectMask =
            VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
      VkDependencyInfo tdep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &tb,
      };
      cmd->dev->vkt->CmdPipelineBarrier2(cmd->vk_cmd, &tdep);
      transition_image(cmd, dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);

      VkImageCopy2 cr = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_COPY_2,
         .srcSubresource = { daspect, 0, 0, 1 },
         .srcOffset = { sx, sy, 0 },
         .dstSubresource = { daspect, dmip, dlayer, 1 },
         .dstOffset = { (int32_t)DstX, (int32_t)DstY, 0 },
         .extent = { w ? w : 1u, h ? h : 1u, 1 },
      };
      VkCopyImageInfo2 ci = {
         .sType = VK_STRUCTURE_TYPE_COPY_IMAGE_INFO_2,
         .srcImage = tmp,
         .srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
         .dstImage = dst->vk_image,
         .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
         .regionCount = 1,
         .pRegions = &cr,
      };
      cmd->dev->vkt->CmdCopyImage2(cmd->vk_cmd, &ci);
   }
}

static VOID APIENTRY
aurora_d3d12_ResourceResolveSubresource(D3D12DDI_HCOMMANDLIST hCmd,
                                        D3D12DDI_HRESOURCE hDst, UINT DstSub,
                                        D3D12DDI_HRESOURCE hSrc, UINT SrcSub,
                                        DXGI_FORMAT Fmt)
{
   resolve_subresource_common(
      (struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate,
      (struct aurora_d3d12_resource *)hDst.pDrvPrivate, DstSub, 0, 0,
      (struct aurora_d3d12_resource *)hSrc.pDrvPrivate, SrcSub, NULL,
      Fmt, D3D12DDI_RESOLVE_MODE_AVERAGE);
}

static VOID APIENTRY
aurora_d3d12_ResourceResolveSubresourceRegion_0027(
   D3D12DDI_HCOMMANDLIST hCmd,
   D3D12DDI_HRESOURCE hDst, UINT DstSub, UINT DstX, UINT DstY,
   D3D12DDI_HRESOURCE hSrc, UINT SrcSub,
   D3D12DDI_RECT *pSrcRect, DXGI_FORMAT Fmt,
   D3D12DDI_RESOLVE_MODE ResolveMode)
{
   resolve_subresource_common(
      (struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate,
      (struct aurora_d3d12_resource *)hDst.pDrvPrivate, DstSub, DstX, DstY,
      (struct aurora_d3d12_resource *)hSrc.pDrvPrivate, SrcSub, pSrcRect,
      Fmt, ResolveMode);
}

/* =========================================================================
 * Exact RTV, DSV, and UAV Clears (respecting formats, mips, slices & rects)
 * ========================================================================= */
static VOID APIENTRY
aurora_d3d12_ClearRenderTargetView(D3D12DDI_HCOMMANDLIST hCmd,
                                   D3D12DDI_CPU_DESCRIPTOR_HANDLE ViewCPU,
                                   CONST FLOAT ColorRGBA[4],
                                   UINT NumRects,
                                   CONST D3D12DDI_RECT *pRects)
{
   struct aurora_d3d12_cmdlist *cmd =
      (struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate;
   struct aurora_d3d12_descriptor *slot =
      (struct aurora_d3d12_descriptor *)(uintptr_t)ViewCPU.ptr;
   if (!cmd || !cmd->vk_cmd || !slot)
      return;

   end_render_pass_if_active(cmd);

   AcquireSRWLockShared(&cmd->dev->res_lock);
   uint32_t rtv_shard = aurora_d3d12_desc_slot_shard(slot);
   AcquireSRWLockShared(&cmd->dev->desc_slot_locks[rtv_shard].lock);
   struct aurora_d3d12_descriptor snap = *slot;
   if (snap.view_ref)
      alloc_retain_view(cmd->alloc, snap.view_ref);
   if (snap.res_ref)
      alloc_retain_res_ref(cmd->alloc, snap.res_ref);
   ReleaseSRWLockShared(&cmd->dev->desc_slot_locks[rtv_shard].lock);

   struct aurora_d3d12_descriptor *d = &snap;
   struct aurora_d3d12_resource *rt_res = aurora_d3d12_res_ref_live(d->res_ref);
   if (!rt_res || !rt_res->vk_image || !d->vk_image_view) {
      ReleaseSRWLockShared(&cmd->dev->res_lock);
      return;
   }

   VkClearColorValue cv;
   aurora_d3d12_convert_rtv_clear_color((DXGI_FORMAT)d->format, ColorRGBA, &cv);

   /* Defer full-surface unpredicated clears so the next render pass folds them
    * into LOAD_OP_CLEAR, eliminating a standalone TBDR pass + RAM round-trip. */
   if (NumRects == 0 && !cmd->conditional_active && !cmd->in_explicit_render_pass) {
      for (uint32_t i = 0; i < cmd->num_pending_clears; i++) {
         struct aurora_d3d12_pending_clear *p = &cmd->pending_clears[i];
         if (!p->is_dsv && p->desc.vk_image_view == d->vk_image_view) {
            p->color = cv;
            ReleaseSRWLockShared(&cmd->dev->res_lock);
            cmd->has_commands = true;
            return;
         }
      }
      bool conflict = (cmd->num_pending_clears >= AURORA_D3D12_MAX_PENDING_CLEARS);
      for (uint32_t i = 0; !conflict && i < cmd->num_pending_clears; i++) {
         if (aurora_d3d12_res_ref_live(cmd->pending_clears[i].desc.res_ref) == rt_res)
            conflict = true;
      }
      ReleaseSRWLockShared(&cmd->dev->res_lock);
      if (conflict)
         flush_pending_clears(cmd);
      struct aurora_d3d12_pending_clear *p =
         &cmd->pending_clears[cmd->num_pending_clears++];
      memset(p, 0, sizeof(*p));
      p->is_dsv = false;
      p->desc = *d;
      p->color = cv;
      cmd->has_commands = true;
      return;
   }

   ReleaseSRWLockShared(&cmd->dev->res_lock);
   flush_pending_clears_for_res(cmd, rt_res);
   AcquireSRWLockShared(&cmd->dev->res_lock);
   rt_res = aurora_d3d12_res_ref_live(d->res_ref);
   if (!rt_res || !rt_res->vk_image || !d->vk_image_view) {
      ReleaseSRWLockShared(&cmd->dev->res_lock);
      return;
   }

   VkImageLayout prev = rt_res->current_layout;
   transition_image(cmd, rt_res, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);

   uint32_t mw = mip_dim(rt_res->desc.Width, d->mip_slice);
   uint32_t mh = mip_dim(rt_res->desc.Height, d->mip_slice);
   uint32_t layers = d->array_size ? d->array_size : 1u;

   /* Predication (SetPredication -> conditional rendering) covers
    * vkCmdClearAttachments but not LOAD_OP_CLEAR, so a predicated full
    * clear goes through one whole-view rect (test_conditional_rendering). */
   D3D12DDI_RECT full_rect;
   if (NumRects == 0 && cmd->conditional_active) {
      full_rect.left = 0;
      full_rect.top = 0;
      full_rect.right = (LONG)mw;
      full_rect.bottom = (LONG)mh;
      NumRects = 1;
      pRects = &full_rect;
   }

   VkRenderingAttachmentInfo att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = d->vk_image_view,
      .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .loadOp = (NumRects == 0) ? VK_ATTACHMENT_LOAD_OP_CLEAR
                                : VK_ATTACHMENT_LOAD_OP_LOAD,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      .clearValue = { .color = cv },
   };
   VkRenderingInfo ri = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = { { 0, 0 }, { mw, mh } },
      .layerCount = layers,
      .colorAttachmentCount = 1,
      .pColorAttachments = &att,
   };

   cmd->dev->vkt->CmdBeginRendering(cmd->vk_cmd, &ri);
   if (NumRects > 0 && pRects) {
      VkClearAttachment ca = {
         .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
         .colorAttachment = 0,
         .clearValue = { .color = cv },
      };
      VkClearRect stack_r[16];
      VkClearRect *rects = (NumRects <= 16) ? stack_r
         : (VkClearRect *)calloc(NumRects, sizeof(*rects));
      uint32_t valid = 0;
      if (rects) {
         for (UINT i = 0; i < NumRects; i++) {
            int32_t l = pRects[i].left < 0 ? 0 : pRects[i].left;
            int32_t t = pRects[i].top < 0 ? 0 : pRects[i].top;
            int32_t r = pRects[i].right > (LONG)mw ? (int32_t)mw : pRects[i].right;
            int32_t b = pRects[i].bottom > (LONG)mh ? (int32_t)mh : pRects[i].bottom;
            if (r > l && b > t) {
               rects[valid++] = (VkClearRect){
                  .rect = { { l, t }, { (uint32_t)(r - l), (uint32_t)(b - t) } },
                  .baseArrayLayer = 0,
                  .layerCount = layers,
               };
            }
         }
         if (valid > 0)
            cmd->dev->vkt->CmdClearAttachments(cmd->vk_cmd, 1, &ca, valid, rects);
         if (rects != stack_r) free(rects);
      }
   }
   cmd->dev->vkt->CmdEndRendering(cmd->vk_cmd);

   if (prev != VK_IMAGE_LAYOUT_UNDEFINED &&
       prev != VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL)
      transition_image(cmd, rt_res, prev);
   ReleaseSRWLockShared(&cmd->dev->res_lock);
   cmd->has_commands = true;
}

static VOID APIENTRY
aurora_d3d12_ClearDepthStencilView(D3D12DDI_HCOMMANDLIST hCmd,
                                   D3D12DDI_CPU_DESCRIPTOR_HANDLE ViewCPU,
                                   UINT ClearFlags, FLOAT Depth, UINT8 Stencil,
                                   UINT NumRects, CONST D3D12DDI_RECT *pRects)
{
   struct aurora_d3d12_cmdlist *cmd =
      (struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate;
   struct aurora_d3d12_descriptor *slot =
      (struct aurora_d3d12_descriptor *)(uintptr_t)ViewCPU.ptr;
   if (!cmd || !cmd->vk_cmd || !slot)
      return;

   end_render_pass_if_active(cmd);

   AcquireSRWLockShared(&cmd->dev->res_lock);
   uint32_t dsv_shard = aurora_d3d12_desc_slot_shard(slot);
   AcquireSRWLockShared(&cmd->dev->desc_slot_locks[dsv_shard].lock);
   struct aurora_d3d12_descriptor snap = *slot;
   if (snap.view_ref)
      alloc_retain_view(cmd->alloc, snap.view_ref);
   if (snap.res_ref)
      alloc_retain_res_ref(cmd->alloc, snap.res_ref);
   ReleaseSRWLockShared(&cmd->dev->desc_slot_locks[dsv_shard].lock);

   struct aurora_d3d12_descriptor *d = &snap;
   struct aurora_d3d12_resource *ds_res = aurora_d3d12_res_ref_live(d->res_ref);
   if (!ds_res || !ds_res->vk_image || !d->vk_image_view) {
      ReleaseSRWLockShared(&cmd->dev->res_lock);
      return;
   }

   bool clr_d = (ClearFlags & 0x1u) != 0;
   bool has_s = res_has_stencil_vk(ds_res);
   bool clr_s = has_s && ((ClearFlags & 0x2u) != 0);
   if (!clr_d && !clr_s) {
      ReleaseSRWLockShared(&cmd->dev->res_lock);
      return;
   }

   /* Defer full-surface unpredicated depth/stencil clears to fold into
    * LOAD_OP_CLEAR on the next render pass (merging separate depth+stencil
    * clears against the same DSV). */
   if (NumRects == 0 && !cmd->conditional_active && !cmd->in_explicit_render_pass) {
      for (uint32_t i = 0; i < cmd->num_pending_clears; i++) {
         struct aurora_d3d12_pending_clear *p = &cmd->pending_clears[i];
         if (p->is_dsv && p->desc.vk_image_view == d->vk_image_view) {
            if (clr_d) { p->clear_depth = true; p->depth = Depth; }
            if (clr_s) { p->clear_stencil = true; p->stencil = Stencil; }
            ReleaseSRWLockShared(&cmd->dev->res_lock);
            cmd->has_commands = true;
            return;
         }
      }
      bool conflict = (cmd->num_pending_clears >= AURORA_D3D12_MAX_PENDING_CLEARS);
      for (uint32_t i = 0; !conflict && i < cmd->num_pending_clears; i++) {
         if (aurora_d3d12_res_ref_live(cmd->pending_clears[i].desc.res_ref) == ds_res)
            conflict = true;
      }
      ReleaseSRWLockShared(&cmd->dev->res_lock);
      if (conflict)
         flush_pending_clears(cmd);
      struct aurora_d3d12_pending_clear *p =
         &cmd->pending_clears[cmd->num_pending_clears++];
      memset(p, 0, sizeof(*p));
      p->is_dsv = true;
      p->desc = *d;
      p->clear_depth = clr_d;
      p->clear_stencil = clr_s;
      p->depth = Depth;
      p->stencil = Stencil;
      cmd->has_commands = true;
      return;
   }

   ReleaseSRWLockShared(&cmd->dev->res_lock);
   flush_pending_clears_for_res(cmd, ds_res);
   AcquireSRWLockShared(&cmd->dev->res_lock);
   ds_res = aurora_d3d12_res_ref_live(d->res_ref);
   if (!ds_res || !ds_res->vk_image || !d->vk_image_view) {
      ReleaseSRWLockShared(&cmd->dev->res_lock);
      return;
   }

   VkImageLayout prev = ds_res->current_layout;
   transition_image(cmd, ds_res, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);

   uint32_t mw = mip_dim(ds_res->desc.Width, d->mip_slice);
   uint32_t mh = mip_dim(ds_res->desc.Height, d->mip_slice);
   uint32_t layers = d->array_size ? d->array_size : 1u;

   /* Predication (SetPredication -> conditional rendering) covers
    * vkCmdClearAttachments but not LOAD_OP_CLEAR, so a predicated full
    * clear goes through one whole-view rect (test_conditional_rendering). */
   D3D12DDI_RECT full_rect;
   if (NumRects == 0 && cmd->conditional_active) {
      full_rect.left = 0;
      full_rect.top = 0;
      full_rect.right = (LONG)mw;
      full_rect.bottom = (LONG)mh;
      NumRects = 1;
      pRects = &full_rect;
   }

   VkClearDepthStencilValue dsv_cv = { .depth = Depth, .stencil = Stencil };
   VkRenderingAttachmentInfo d_att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = d->vk_image_view,
      .imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
      .loadOp = (NumRects == 0 && clr_d) ? VK_ATTACHMENT_LOAD_OP_CLEAR
                                         : VK_ATTACHMENT_LOAD_OP_LOAD,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      .clearValue = { .depthStencil = dsv_cv },
   };
   VkRenderingAttachmentInfo s_att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = d->vk_image_view,
      .imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
      .loadOp = (NumRects == 0 && clr_s) ? VK_ATTACHMENT_LOAD_OP_CLEAR
                                         : VK_ATTACHMENT_LOAD_OP_LOAD,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      .clearValue = { .depthStencil = dsv_cv },
   };
   VkRenderingInfo ri = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = { { 0, 0 }, { mw, mh } },
      .layerCount = layers,
      .pDepthAttachment = &d_att,
      .pStencilAttachment = has_s ? &s_att : NULL,
   };

   cmd->dev->vkt->CmdBeginRendering(cmd->vk_cmd, &ri);
   if (NumRects > 0 && pRects) {
      VkClearAttachment ca = {
         .aspectMask = (clr_d ? VK_IMAGE_ASPECT_DEPTH_BIT : 0u) |
                       (clr_s ? VK_IMAGE_ASPECT_STENCIL_BIT : 0u),
         .clearValue = { .depthStencil = dsv_cv },
      };
      VkClearRect stack_r[16];
      VkClearRect *rects = (NumRects <= 16) ? stack_r
         : (VkClearRect *)calloc(NumRects, sizeof(*rects));
      uint32_t valid = 0;
      if (rects) {
         for (UINT i = 0; i < NumRects; i++) {
            int32_t l = pRects[i].left < 0 ? 0 : pRects[i].left;
            int32_t t = pRects[i].top < 0 ? 0 : pRects[i].top;
            int32_t r = pRects[i].right > (LONG)mw ? (int32_t)mw : pRects[i].right;
            int32_t b = pRects[i].bottom > (LONG)mh ? (int32_t)mh : pRects[i].bottom;
            if (r > l && b > t) {
               rects[valid++] = (VkClearRect){
                  .rect = { { l, t }, { (uint32_t)(r - l), (uint32_t)(b - t) } },
                  .baseArrayLayer = 0,
                  .layerCount = layers,
               };
            }
         }
         if (valid > 0)
            cmd->dev->vkt->CmdClearAttachments(cmd->vk_cmd, 1, &ca, valid, rects);
         if (rects != stack_r) free(rects);
      }
   }
   cmd->dev->vkt->CmdEndRendering(cmd->vk_cmd);

   if (prev != VK_IMAGE_LAYOUT_UNDEFINED &&
       prev != VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
      transition_image(cmd, ds_res, prev);
   ReleaseSRWLockShared(&cmd->dev->res_lock);
   cmd->has_commands = true;
}

static void
clear_uav_common(struct aurora_d3d12_cmdlist *cmd,
                 D3D12DDI_GPU_DESCRIPTOR_HANDLE gpuH,
                 D3D12DDI_CPU_DESCRIPTOR_HANDLE cpuH,
                 struct aurora_d3d12_resource *res,
                 bool is_float,
                 const void *values,
                 UINT NumRects, CONST D3D12DDI_RECT *pRects)
{
   if (!cmd || !cmd->vk_cmd || !res || !values)
      return;
   struct aurora_d3d12_device *dev = cmd->dev;
   const struct aurora_d3d12_descriptor *d =
      (const struct aurora_d3d12_descriptor *)(uintptr_t)cpuH.ptr;
   if (!d && cmd->cbv_heap && gpuH.ptr)
      d = aurora_d3d12_resolve_gpu_desc(cmd->cbv_heap, gpuH.ptr);

   DXGI_FORMAT fmt = (d && d->format) ? (DXGI_FORMAT)d->format : res->desc.Format;
   uint32_t words[4] = { 0, 0, 0, 0 };
   uint32_t bpp = 4;
   VkFormat raw_vk = VK_FORMAT_R32_UINT;

   if (fmt == DXGI_FORMAT_UNKNOWN || (d && d->is_raw)) {
      const uint32_t *u = (const uint32_t *)values;
      words[0] = words[1] = words[2] = words[3] = u[0];
      bpp = 4;
      raw_vk = VK_FORMAT_R32_UINT;
   } else if (!aurora_d3d12_pack_uav_clear_bits(fmt, is_float, values,
                                                words, &bpp, &raw_vk)) {
      const uint32_t *u = (const uint32_t *)values;
      words[0] = u[0]; words[1] = u[1]; words[2] = u[2]; words[3] = u[3];
      bpp = 4;
      raw_vk = VK_FORMAT_R32_UINT;
   }

   end_render_pass_if_active(cmd);
   flush_pending_clears_for_res(cmd, res);
   flush_pending_uav_barrier_for_compute(cmd);
   cmd->pending_compute_uav_write = true;

   if (res->desc.ResourceType == D3D12DDI_RT_BUFFER) {
      aurora_d3d12_log("ClearUAV buf res=%p vkbuf=%p bufsz=%llu d=%p off=%llu sz=%llu "
                       "fmt=%u bpp=%u w0=0x%x raw=%d",
                       (void *)res, (void *)(uintptr_t)res->vk_buffer,
                       (unsigned long long)res->vk_buffer_size, (const void *)d,
                       (unsigned long long)(d ? d->byte_offset : 0),
                       (unsigned long long)(d ? d->byte_size : 0),
                       (unsigned)fmt, bpp, words[0], d ? (int)d->is_raw : -1);
   }

   /* Buffer UAV Clear */
   if (res->is_buffer && res->vk_buffer) {
      uint64_t off = d ? d->byte_offset : 0;
      uint64_t sz = (d && d->byte_size) ? d->byte_size : res->desc.Width;
      if (off >= res->vk_buffer_size)
         return;
      if (off + sz > res->vk_buffer_size)
         sz = res->vk_buffer_size - off;
      if (sz == 0)
         return;

      if ((off & 3u) == 0 && (sz & 3u) == 0 && bpp <= 4u) {
         uint32_t fill_word = words[0];
         if (bpp == 1u) {
            uint32_t b0 = words[0] & 0xffu;
            fill_word = b0 | (b0 << 8) | (b0 << 16) | (b0 << 24);
         } else if (bpp == 2u) {
            uint32_t w0 = words[0] & 0xffffu;
            fill_word = w0 | (w0 << 16);
         }
         dev->vkt->CmdFillBuffer(cmd->vk_cmd, res->vk_buffer, off, sz, fill_word);
         cmd->has_commands = true;
         return;
      }

      if (!ensure_uav_clear_pipelines(dev))
         return;
      VkDescriptorSet dset = alloc_dset(dev, cmd->alloc, dev->uav_clear.dsl_buf,
                                        false, 0, 1);
      if (!dset)
         return;
      VkDescriptorBufferInfo bi = {
         .buffer = res->vk_buffer, .offset = 0, .range = VK_WHOLE_SIZE,
      };
      VkWriteDescriptorSet w = {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = dset, .dstBinding = 0, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
         .pBufferInfo = &bi,
      };
      dev->vkt->UpdateDescriptorSets(dev->vk_device, 1, &w, 0, NULL);

      struct {
         uint32_t val[4];
         uint32_t first_word;
         uint32_t elem_count;
         uint32_t words_per_elem;
         uint32_t pad;
      } pc = {
         .val = { words[0], words[1], words[2], words[3] },
         .first_word = (uint32_t)(off / 4u),
         .elem_count = (uint32_t)(sz / (bpp >= 4u ? bpp : 4u)),
         .words_per_elem = bpp >= 4u ? (bpp / 4u) : 1u,
         .pad = 0,
      };
      dev->vkt->CmdBindPipeline(cmd->vk_cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                dev->uav_clear.pipe_buf);
      dev->vkt->CmdBindDescriptorSets(cmd->vk_cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                      dev->uav_clear.layout_buf, 0, 1, &dset, 0, NULL);
      cmd->bound_dsets[1].layout = VK_NULL_HANDLE;
   cmd->bound_dsets[1].set0_pso = NULL;
      dev->vkt->CmdPushConstants(cmd->vk_cmd, dev->uav_clear.layout_buf,
                                 VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
      dev->vkt->CmdDispatch(cmd->vk_cmd, (pc.elem_count + 63u) / 64u, 1, 1);
      cmd->has_commands = true;
      return;
   }

   /* Image UAV Clear (1D/1DArray/2D/2DArray/3D, mip, layers/W-slices, rects) */
   if (!res->vk_image || !ensure_uav_clear_pipelines(dev))
      return;

   uint32_t mip = d ? d->mip_slice : 0u;
   uint32_t first_layer = d ? d->first_array_slice : 0u;
   uint32_t layer_cnt = (d && d->array_size) ? d->array_size : 1u;
   uint32_t mw = mip_dim(res->desc.Width, mip);
   uint32_t mh = mip_dim(res->desc.Height, mip);
   uint32_t md = (res->desc.ResourceType == D3D12DDI_RT_TEXTURE3D)
                    ? mip_dim(res->desc.DepthOrArraySize, mip) : 1u;

   VkImageViewType vt = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
   VkPipeline pipe = dev->uav_clear.pipe_2d_arr;
   uint32_t view_base_layer = first_layer;
   uint32_t view_layer_cnt = layer_cnt;
   uint32_t z_off = 0;
   uint32_t z_cnt = layer_cnt;

   if (res->desc.ResourceType == D3D12DDI_RT_TEXTURE1D) {
      vt = VK_IMAGE_VIEW_TYPE_1D_ARRAY;
      pipe = dev->uav_clear.pipe_1d_arr;
   } else if (res->desc.ResourceType == D3D12DDI_RT_TEXTURE3D) {
      vt = VK_IMAGE_VIEW_TYPE_3D;
      pipe = dev->uav_clear.pipe_3d;
      view_base_layer = 0;
      view_layer_cnt = 1;
      z_off = first_layer;
      z_cnt = (first_layer < md)
                 ? ((first_layer + layer_cnt <= md) ? layer_cnt : (md - first_layer))
                 : 0u;
      if (z_cnt == 0)
         return;
   }

   VkImageViewCreateInfo ivci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = res->vk_image,
      .viewType = vt,
      .format = raw_vk,
      .subresourceRange = {
         .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
         .baseMipLevel = mip,
         .levelCount = 1,
         .baseArrayLayer = view_base_layer,
         .layerCount = view_layer_cnt,
      },
   };
   VkImageView tv = VK_NULL_HANDLE;
   if (dev->vkt->CreateImageView(dev->vk_device, &ivci, NULL, &tv) != VK_SUCCESS)
      return;
   alloc_track_temp_view(cmd->alloc, tv);

   VkDescriptorSet dset = alloc_dset(dev, cmd->alloc, dev->uav_clear.dsl_img,
                                     false, 0, 1);
   if (!dset)
      return;

   transition_image(cmd, res, VK_IMAGE_LAYOUT_GENERAL);

   VkDescriptorImageInfo ii = {
      .imageView = tv,
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
   };
   VkWriteDescriptorSet w = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = dset, .dstBinding = 0, .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
      .pImageInfo = &ii,
   };
   dev->vkt->UpdateDescriptorSets(dev->vk_device, 1, &w, 0, NULL);

   dev->vkt->CmdBindPipeline(cmd->vk_cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
   dev->vkt->CmdBindDescriptorSets(cmd->vk_cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                   dev->uav_clear.layout_img, 0, 1, &dset, 0, NULL);
   cmd->bound_dsets[1].layout = VK_NULL_HANDLE;
   cmd->bound_dsets[1].set0_pso = NULL;

   D3D12DDI_RECT full_rect = { 0, 0, (LONG)mw, (LONG)mh };
   UINT rc = (NumRects > 0 && pRects) ? NumRects : 1u;
   const D3D12DDI_RECT *rp = (NumRects > 0 && pRects) ? pRects : &full_rect;

   for (UINT i = 0; i < rc; i++) {
      int32_t l = rp[i].left < 0 ? 0 : rp[i].left;
      int32_t t = rp[i].top < 0 ? 0 : rp[i].top;
      int32_t r = rp[i].right > (LONG)mw ? (int32_t)mw : rp[i].right;
      int32_t b = rp[i].bottom > (LONG)mh ? (int32_t)mh : rp[i].bottom;
      if (r <= l || (res->desc.ResourceType != D3D12DDI_RT_TEXTURE1D && b <= t))
         continue;
      if (res->desc.ResourceType == D3D12DDI_RT_TEXTURE1D) { t = 0; b = 1; }

      struct {
         uint32_t val[4];
         int32_t rect[4];
         uint32_t z_off;
         uint32_t z_cnt;
      } pc = {
         .val = { words[0], words[1], words[2], words[3] },
         .rect = { l, t, r, b },
         .z_off = z_off,
         .z_cnt = z_cnt,
      };
      dev->vkt->CmdPushConstants(cmd->vk_cmd, dev->uav_clear.layout_img,
                                 VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
      uint32_t rw = (uint32_t)(r - l);
      uint32_t rh = (uint32_t)(b - t);
      if (res->desc.ResourceType == D3D12DDI_RT_TEXTURE1D)
         dev->vkt->CmdDispatch(cmd->vk_cmd, (rw + 63u) / 64u, z_cnt, 1);
      else
         dev->vkt->CmdDispatch(cmd->vk_cmd, (rw + 7u) / 8u, (rh + 7u) / 8u, z_cnt);
   }
   cmd->has_commands = true;
}

static VOID APIENTRY
aurora_d3d12_ClearUAVUint(D3D12DDI_HCOMMANDLIST hCmd,
                          D3D12DDI_GPU_DESCRIPTOR_HANDLE gpuH,
                          D3D12DDI_CPU_DESCRIPTOR_HANDLE cpuH,
                          D3D12DDI_HRESOURCE hRes,
                          CONST UINT Values[4],
                          UINT NumRects, CONST D3D12DDI_RECT *pRects)
{
   clear_uav_common((struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate,
                    gpuH, cpuH,
                    (struct aurora_d3d12_resource *)hRes.pDrvPrivate,
                    false, Values, NumRects, pRects);
}

static VOID APIENTRY
aurora_d3d12_ClearUAVFloat(D3D12DDI_HCOMMANDLIST hCmd,
                           D3D12DDI_GPU_DESCRIPTOR_HANDLE gpuH,
                           D3D12DDI_CPU_DESCRIPTOR_HANDLE cpuH,
                           D3D12DDI_HRESOURCE hRes,
                           CONST FLOAT Values[4],
                           UINT NumRects, CONST D3D12DDI_RECT *pRects)
{
   clear_uav_common((struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate,
                    gpuH, cpuH,
                    (struct aurora_d3d12_resource *)hRes.pDrvPrivate,
                    true, Values, NumRects, pRects);
}

/* =========================================================================
 * Legacy Barriers (0022) & Enhanced Barriers (0094)
 * ========================================================================= */
static VOID APIENTRY
aurora_d3d12_ResourceBarrier(
   D3D12DDI_HCOMMANDLIST hCmd, UINT Count,
   CONST D3D12DDIARG_RESOURCE_BARRIER_0022 *pBarriers)
{
   struct aurora_d3d12_cmdlist *cmd =
      (struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate;
   if (!cmd || !cmd->vk_cmd || !pBarriers || Count == 0)
      return;

   VkImageMemoryBarrier2 stack_imbs[16];
   VkImageMemoryBarrier2 *imbs =
      (Count <= 16u) ? stack_imbs
                     : (VkImageMemoryBarrier2 *)malloc(Count * sizeof(*imbs));
   if (!imbs)
      imbs = stack_imbs;
   uint32_t imb_cap = (imbs == stack_imbs) ? 16u : Count;
   uint32_t imb_cnt = 0;

   VkPipelineStageFlags2 mem_src_stage = 0, mem_dst_stage = 0;
   VkAccessFlags2 mem_src_access = 0, mem_dst_access = 0;
   bool need_mem_barrier = false;
   bool has_uav_barrier = false;
   bool has_aliasing_barrier = false;

   for (UINT i = 0; i < Count; i++) {
      const D3D12DDIARG_RESOURCE_BARRIER_0022 *b = &pBarriers[i];
      if (b->Type == D3D12DDI_RESOURCE_BARRIER_TYPE_TRANSITION) {
         if (b->Flags & D3D12DDI_RESOURCE_BARRIER_FLAG_BEGIN_ONLY)
            continue;
         struct aurora_d3d12_resource *res =
            (struct aurora_d3d12_resource *)b->Transition.hResource.pDrvPrivate;
         if (res && res->heap) {
            if (b->Transition.StateAfter != D3D12DDI_RESOURCE_STATE_COPY_DEST)
               aurora_d3d12_heap_promote_cpu_write(res->heap);
            if (b->Transition.StateAfter &
                (D3D12DDI_RESOURCE_STATE_RENDER_TARGET |
                 D3D12DDI_RESOURCE_STATE_UNORDERED_ACCESS |
                 D3D12DDI_RESOURCE_STATE_DEPTH_WRITE |
                 D3D12DDI_RESOURCE_STATE_STREAM_OUT |
                 D3D12DDI_RESOURCE_STATE_COPY_DEST |
                 D3D12DDI_RESOURCE_STATE_RESOLVE_DEST)) {
               aurora_d3d12_heap_disable_write_watch(res->heap);
            }
            /* Copies, queries and stream output name their range when they are
             * recorded. Shaders can also reach a UAV by address. Leaving the
             * state counts too: nothing in this list has run yet. */
            if ((b->Transition.StateBefore | b->Transition.StateAfter) &
                D3D12DDI_RESOURCE_STATE_UNORDERED_ACCESS)
               aurora_d3d12_resource_note_gpu_write(res, 0,
                                                    AURORA_WHOLE_RESOURCE);
         }
         if (res && res->vk_image) {
            if (cmd->num_pending_clears > 0)
               flush_pending_clears_for_res(cmd, res);
            bool is_ds = res_is_ds_vk(res);
            VkImageLayout ol = d3d12_state_to_vk_layout(
               b->Transition.StateBefore, is_ds);
            if (ol == VK_IMAGE_LAYOUT_UNDEFINED)
               ol = VK_IMAGE_LAYOUT_GENERAL;
            VkImageLayout nl = d3d12_state_to_vk_layout(
               b->Transition.StateAfter, is_ds);
            if (nl == VK_IMAGE_LAYOUT_UNDEFINED)
               nl = VK_IMAGE_LAYOUT_GENERAL;
            bool pure_rar =
               (ol == nl) &&
               (nl != VK_IMAGE_LAYOUT_GENERAL) &&
               d3d12_state_is_read_only(b->Transition.StateBefore) &&
               d3d12_state_is_read_only(b->Transition.StateAfter);
            if (pure_rar)
               continue;

            VkPipelineStageFlags2 ss = 0, ds = 0;
            VkAccessFlags2 sa = 0, da = 0;
            d3d12_state_to_vk_stage_access(cmd, b->Transition.StateBefore, true,
                                           &ss, &sa);
            d3d12_state_to_vk_stage_access(cmd, b->Transition.StateAfter, false,
                                           &ds, &da);
            VkImageAspectFlags aspect = is_ds
                                           ? VK_IMAGE_ASPECT_DEPTH_BIT
                                           : VK_IMAGE_ASPECT_COLOR_BIT;
            if (res_has_stencil_vk(res))
               aspect |= VK_IMAGE_ASPECT_STENCIL_BIT;

            if (imb_cnt == imb_cap) {
               end_render_pass_if_active(cmd);
               flush_pending_uav_barrier_all(cmd);
               VkDependencyInfo dep = {
                  .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                  .imageMemoryBarrierCount = imb_cnt,
                  .pImageMemoryBarriers = imbs,
               };
               cmd->dev->vkt->CmdPipelineBarrier2(cmd->vk_cmd, &dep);
               imb_cnt = 0;
            }
            imbs[imb_cnt++] = (VkImageMemoryBarrier2){
               .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
               .srcStageMask = ss,
               .srcAccessMask = sa,
               .dstStageMask = ds,
               .dstAccessMask = da,
               .oldLayout = ol,
               .newLayout = nl,
               .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
               .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
               .image = res->vk_image,
               .subresourceRange = {
                  .aspectMask = aspect,
                  .baseMipLevel = 0,
                  .levelCount = VK_REMAINING_MIP_LEVELS,
                  .baseArrayLayer = 0,
                  .layerCount = VK_REMAINING_ARRAY_LAYERS,
               },
            };
            res->current_layout = nl;
         } else {
            /* Buffer transition: skip pure read->read transitions completely. */
            if (d3d12_state_is_read_only(b->Transition.StateBefore) &&
                d3d12_state_is_read_only(b->Transition.StateAfter))
               continue;
            VkPipelineStageFlags2 ss = 0, ds = 0;
            VkAccessFlags2 sa = 0, da = 0;
            d3d12_state_to_vk_stage_access(cmd, b->Transition.StateBefore, true,
                                           &ss, &sa);
            d3d12_state_to_vk_stage_access(cmd, b->Transition.StateAfter, false,
                                           &ds, &da);
            mem_src_stage |= ss;
            mem_src_access |= sa;
            mem_dst_stage |= ds;
            mem_dst_access |= da;
            need_mem_barrier = true;
         }
      } else if (b->Type == D3D12DDI_RESOURCE_BARRIER_TYPE_UAV) {
         aurora_d3d12_resource_note_gpu_write(
            (struct aurora_d3d12_resource *)b->UAV.hResource.pDrvPrivate, 0,
            AURORA_WHOLE_RESOURCE);
         has_uav_barrier = true;
      } else {
         /* Aliasing or ranged barrier */
         has_aliasing_barrier = true;
         mem_src_stage = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
         mem_src_access = VK_ACCESS_2_MEMORY_WRITE_BIT;
         mem_dst_stage = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
         mem_dst_access = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
         need_mem_barrier = true;
      }
   }

   if (has_aliasing_barrier)
      flush_pending_clears(cmd);

   /* Pure UAV-only barrier call: record lazily so consecutive compute
    * dispatches emit narrow COMPUTE -> COMPUTE (keeping Borealis's CDM
    * stream open via AGX_CAP_CDM_PURE_SSBO_WEAK) while later graphics/transfer
    * work still receives a full src -> consumer barrier. */
   if (has_uav_barrier && !need_mem_barrier && imb_cnt == 0) {
      if (cmd->in_render_pass) {
         end_render_pass_if_active(cmd);
         cmd->pending_gfx_uav_for_compute = true;
         cmd->pending_gfx_uav_for_gfx = true;
      }
      VkPipelineStageFlags2 uav_src_compute = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
      if (cmd->qclass != AURORA_QCLASS_COMPUTE && cmd->pending_gfx_uav_for_compute)
         uav_src_compute |= VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT;
      cmd->uav_bar_src_for_compute |= uav_src_compute;
      if (cmd->qclass != AURORA_QCLASS_COMPUTE) {
         VkPipelineStageFlags2 uav_src_gfx = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
         if (cmd->pending_gfx_uav_for_gfx)
            uav_src_gfx |= VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT;
         cmd->uav_bar_src_for_gfx |= uav_src_gfx;
      }
      if (imbs != stack_imbs)
         free(imbs);
      cmd->has_commands = true;
      return;
   }

   if (has_uav_barrier) {
      VkPipelineStageFlags2 uav_src =
         (cmd->qclass == AURORA_QCLASS_COMPUTE)
            ? VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT
            : (VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
               VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT);
      mem_src_stage |= uav_src;
      mem_src_access |= VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
      mem_dst_stage |= uav_src;
      mem_dst_access |= VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
                        VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
      need_mem_barrier = true;
   }

   if (imb_cnt > 0 || need_mem_barrier) {
      end_render_pass_if_active(cmd);
      if (cmd->uav_bar_src_for_compute || cmd->uav_bar_src_for_gfx) {
         mem_src_stage |= cmd->uav_bar_src_for_compute | cmd->uav_bar_src_for_gfx;
         mem_src_access |= VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
         mem_dst_stage |= VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
         mem_dst_access |= VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
         need_mem_barrier = true;
         cmd->uav_bar_src_for_compute = 0;
         cmd->uav_bar_src_for_gfx = 0;
      }
      VkMemoryBarrier2 mb = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = mem_src_stage,
         .srcAccessMask = mem_src_access,
         .dstStageMask = mem_dst_stage,
         .dstAccessMask = mem_dst_access,
      };
      VkDependencyInfo dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = need_mem_barrier ? 1u : 0u,
         .pMemoryBarriers = need_mem_barrier ? &mb : NULL,
         .imageMemoryBarrierCount = imb_cnt,
         .pImageMemoryBarriers = imb_cnt ? imbs : NULL,
      };
      cmd->dev->vkt->CmdPipelineBarrier2(cmd->vk_cmd, &dep);
      if (need_mem_barrier) {
         retire_pending_uav_writers(cmd, mem_src_stage, mem_src_access,
                                    mem_dst_stage, mem_dst_access);
      }
      cmd->has_commands = true;
   }

   if (imbs != stack_imbs)
      free(imbs);
}

static VOID APIENTRY
aurora_d3d12_Barrier_0094(D3D12DDI_HCOMMANDLIST hCmd,
                          UINT32 NumBarriers,
                          CONST D3D12DDIARG_BARRIER_0094 *pBarriers)
{
   struct aurora_d3d12_cmdlist *cmd =
      (struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate;
   if (!cmd || !cmd->vk_cmd || !pBarriers || NumBarriers == 0)
      return;

   VkImageMemoryBarrier2 stack_imbs[16];
   VkImageMemoryBarrier2 *imbs =
      (NumBarriers <= 16u) ? stack_imbs
                           : (VkImageMemoryBarrier2 *)malloc(NumBarriers * sizeof(*imbs));
   if (!imbs)
      imbs = stack_imbs;
   uint32_t imb_cap = (imbs == stack_imbs) ? 16u : NumBarriers;
   uint32_t imb_cnt = 0;

   VkPipelineStageFlags2 mem_src_stage = 0, mem_dst_stage = 0;
   VkAccessFlags2 mem_src_access = 0, mem_dst_access = 0;
   bool need_mem_barrier = false;

   for (UINT32 i = 0; i < NumBarriers; i++) {
      const D3D12DDIARG_BARRIER_0094 *b = &pBarriers[i];
      if (b->Type == D3D12DDI_BARRIER_TYPE_TEXTURE) {
         struct aurora_d3d12_resource *res =
            (struct aurora_d3d12_resource *)b->TextureBarrier.hResource.pDrvPrivate;
         VkPipelineStageFlags2 ss = d3d12_barrier_sync_to_vk(cmd, b->TextureBarrier.SyncBefore);
         VkPipelineStageFlags2 ds = d3d12_barrier_sync_to_vk(cmd, b->TextureBarrier.SyncAfter);
         VkAccessFlags2 sa = d3d12_barrier_access_to_vk(cmd, b->TextureBarrier.AccessBefore, true);
         VkAccessFlags2 da = d3d12_barrier_access_to_vk(cmd, b->TextureBarrier.AccessAfter, false);
         if (res && res->vk_image) {
            if (cmd->num_pending_clears > 0)
               flush_pending_clears_for_res(cmd, res);
            bool is_ds = res_is_ds_vk(res);
            VkImageLayout ol = d3d12_barrier_layout_to_vk(
               b->TextureBarrier.LayoutBefore, is_ds);
            VkImageLayout nl = d3d12_barrier_layout_to_vk(
               b->TextureBarrier.LayoutAfter, is_ds);
            if (nl == VK_IMAGE_LAYOUT_UNDEFINED)
               nl = VK_IMAGE_LAYOUT_GENERAL;
            if (ol == nl && ol != VK_IMAGE_LAYOUT_UNDEFINED &&
                nl != VK_IMAGE_LAYOUT_GENERAL &&
                sa == 0 && (da & AURORA_VK_WRITE_ACCESS_MASK) == 0)
               continue;
            VkImageAspectFlags aspect = is_ds
                                           ? VK_IMAGE_ASPECT_DEPTH_BIT
                                           : VK_IMAGE_ASPECT_COLOR_BIT;
            if (res_has_stencil_vk(res))
               aspect |= VK_IMAGE_ASPECT_STENCIL_BIT;
            if (imb_cnt == imb_cap) {
               end_render_pass_if_active(cmd);
               flush_pending_uav_barrier_all(cmd);
               VkDependencyInfo dep = {
                  .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                  .imageMemoryBarrierCount = imb_cnt,
                  .pImageMemoryBarriers = imbs,
               };
               cmd->dev->vkt->CmdPipelineBarrier2(cmd->vk_cmd, &dep);
               imb_cnt = 0;
            }
            imbs[imb_cnt++] = (VkImageMemoryBarrier2){
               .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
               .srcStageMask = ss,
               .srcAccessMask = sa,
               .dstStageMask = ds,
               .dstAccessMask = da,
               .oldLayout = ol,
               .newLayout = nl,
               .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
               .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
               .image = res->vk_image,
               .subresourceRange = {
                  .aspectMask = aspect,
                  .baseMipLevel = 0,
                  .levelCount = VK_REMAINING_MIP_LEVELS,
                  .baseArrayLayer = 0,
                  .layerCount = VK_REMAINING_ARRAY_LAYERS,
               },
            };
            res->current_layout = nl;
         } else {
            mem_src_stage |= ss;
            mem_src_access |= sa;
            mem_dst_stage |= ds;
            mem_dst_access |= da;
            need_mem_barrier = true;
         }
      } else if (b->Type == D3D12DDI_BARRIER_TYPE_BUFFER) {
         struct aurora_d3d12_resource *res =
            (struct aurora_d3d12_resource *)b->BufferBarrier.hResource.pDrvPrivate;
         if (res && res->heap) {
            if (b->BufferBarrier.AccessAfter != D3D12DDI_BARRIER_ACCESS_COPY_DEST &&
                b->BufferBarrier.AccessAfter != D3D12DDI_BARRIER_ACCESS_NO_ACCESS) {
               aurora_d3d12_heap_promote_cpu_write(res->heap);
            }
            if (b->BufferBarrier.AccessAfter &
                (D3D12DDI_BARRIER_ACCESS_UNORDERED_ACCESS |
                 D3D12DDI_BARRIER_ACCESS_STREAM_OUTPUT |
                 D3D12DDI_BARRIER_ACCESS_COPY_DEST |
                 D3D12DDI_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE)) {
               aurora_d3d12_heap_disable_write_watch(res->heap);
            }
            if ((b->BufferBarrier.AccessBefore | b->BufferBarrier.AccessAfter) &
                D3D12DDI_BARRIER_ACCESS_UNORDERED_ACCESS)
               aurora_d3d12_resource_note_gpu_write(res, 0,
                                                    AURORA_WHOLE_RESOURCE);
         }
         VkPipelineStageFlags2 ss = d3d12_barrier_sync_to_vk(cmd, b->BufferBarrier.SyncBefore);
         VkPipelineStageFlags2 ds = d3d12_barrier_sync_to_vk(cmd, b->BufferBarrier.SyncAfter);
         VkAccessFlags2 sa = d3d12_barrier_access_to_vk(cmd, b->BufferBarrier.AccessBefore, true);
         VkAccessFlags2 da = d3d12_barrier_access_to_vk(cmd, b->BufferBarrier.AccessAfter, false);
         if (sa == 0 && (da & AURORA_VK_WRITE_ACCESS_MASK) == 0)
            continue;
         mem_src_stage |= ss;
         mem_src_access |= sa;
         mem_dst_stage |= ds;
         mem_dst_access |= da;
         need_mem_barrier = true;
      } else {
         flush_pending_clears(cmd);
         VkPipelineStageFlags2 ss = d3d12_barrier_sync_to_vk(cmd, b->GlobalBarrier.SyncBefore);
         VkPipelineStageFlags2 ds = d3d12_barrier_sync_to_vk(cmd, b->GlobalBarrier.SyncAfter);
         VkAccessFlags2 sa = d3d12_barrier_access_to_vk(cmd, b->GlobalBarrier.AccessBefore, true);
         VkAccessFlags2 da = d3d12_barrier_access_to_vk(cmd, b->GlobalBarrier.AccessAfter, false);
         mem_src_stage |= ss;
         mem_src_access |= sa;
         mem_dst_stage |= ds;
         mem_dst_access |= da;
         need_mem_barrier = true;
      }
   }

   if (imb_cnt > 0 || need_mem_barrier) {
      end_render_pass_if_active(cmd);
      if (cmd->uav_bar_src_for_compute || cmd->uav_bar_src_for_gfx) {
         mem_src_stage |= cmd->uav_bar_src_for_compute | cmd->uav_bar_src_for_gfx;
         mem_src_access |= VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
         mem_dst_stage |= VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
         mem_dst_access |= VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
         need_mem_barrier = true;
         cmd->uav_bar_src_for_compute = 0;
         cmd->uav_bar_src_for_gfx = 0;
      }
      VkMemoryBarrier2 mb = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = mem_src_stage,
         .srcAccessMask = mem_src_access,
         .dstStageMask = mem_dst_stage,
         .dstAccessMask = mem_dst_access,
      };
      VkDependencyInfo dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = need_mem_barrier ? 1u : 0u,
         .pMemoryBarriers = need_mem_barrier ? &mb : NULL,
         .imageMemoryBarrierCount = imb_cnt,
         .pImageMemoryBarriers = imb_cnt ? imbs : NULL,
      };
      cmd->dev->vkt->CmdPipelineBarrier2(cmd->vk_cmd, &dep);
      if (need_mem_barrier) {
         retire_pending_uav_writers(cmd, mem_src_stage, mem_src_access,
                                    mem_dst_stage, mem_dst_access);
      }
      cmd->has_commands = true;
   }

   if (imbs != stack_imbs)
      free(imbs);
}

/* =========================================================================
 * Draws, Dispatches, Mesh Dispatch, Indirect Execution
 * ========================================================================= */
static VOID APIENTRY
aurora_d3d12_Dispatch(D3D12DDI_HCOMMANDLIST hCmd, UINT X, UINT Y, UINT Z)
{
   struct aurora_d3d12_cmdlist *cmd =
      (struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate;
   if (!cmd) return;
   if (cmd->type == D3D12DDI_COMMAND_LIST_TYPE_BUNDLE) {
      struct aurora_d3d12_bundle_op op = { .kind = AURORA_BOP_DISPATCH, .dispatch = { X, Y, Z } };
      push_bundle_op(cmd, &op);
      return;
   }
   if (!cmd->vk_cmd || !cmd->pso || !cmd->pso->is_compute || !cmd->pso->vk_pipeline)
      return;
   if (X == 0 || Y == 0 || Z == 0 || Y > 65535u || Z > 65535u)
      return;

   end_render_pass_if_active(cmd);
   flush_pending_clears(cmd);
   flush_pending_uav_barrier_for_compute(cmd);
   cmd->dev->vkt->CmdBindPipeline(cmd->vk_cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                  cmd->pso->vk_pipeline);
   flush_bindings_and_push_constants(cmd, true);
   cmd->dev->vkt->CmdDispatch(cmd->vk_cmd, X, Y, Z);
   cmd->pending_compute_uav_write = true;
   cmd->has_commands = true;
}

static VOID APIENTRY
aurora_d3d12_DrawInstanced(D3D12DDI_HCOMMANDLIST hCmd,
                           UINT VertexCountPerInstance,
                           UINT InstanceCount,
                           UINT StartVertexLocation,
                           UINT StartInstanceLocation)
{
   struct aurora_d3d12_cmdlist *cmd =
      (struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate;
   if (!cmd) return;
   if (cmd->type == D3D12DDI_COMMAND_LIST_TYPE_BUNDLE) {
      struct aurora_d3d12_bundle_op op = {
         .kind = AURORA_BOP_DRAW,
         .draw = { VertexCountPerInstance, InstanceCount, StartVertexLocation, StartInstanceLocation },
      };
      push_bundle_op(cmd, &op);
      return;
   }
   if (!cmd->vk_cmd || !cmd->pso || cmd->pso->is_compute)
      return;
   uint32_t vm = 0;
   if (!cmd_resolve_view_mask(cmd, &vm))
      return;
   if (cmd->pso->vi_multi_pass) {
      uint32_t all_bits = (1u << cmd->pso->view_instance_count) - 1u;
      uint32_t vi_bits = cmd->pso->view_instance_masking
                            ? (cmd->view_instance_mask & all_bits)
                            : all_bits;
      for (uint32_t vi = 0; vi < cmd->pso->view_instance_count; vi++) {
         if (!(vi_bits & (1u << vi)))
            continue;
         flush_graphics_state_vi(cmd, (int)vi);
         begin_xfb_if_needed(cmd);
         cmd->dev->vkt->CmdDraw(cmd->vk_cmd, VertexCountPerInstance, InstanceCount,
                                StartVertexLocation, StartInstanceLocation);
         end_xfb_if_active(cmd);
      }
   } else {
      flush_graphics_state(cmd);
      begin_xfb_if_needed(cmd);
      cmd->dev->vkt->CmdDraw(cmd->vk_cmd, VertexCountPerInstance, InstanceCount,
                             StartVertexLocation, StartInstanceLocation);
      end_xfb_if_active(cmd);
   }
   cmd->has_commands = true;
}

static VOID APIENTRY
aurora_d3d12_DrawIndexedInstanced(D3D12DDI_HCOMMANDLIST hCmd,
                                  UINT IndexCountPerInstance,
                                  UINT InstanceCount,
                                  UINT StartIndexLocation,
                                  INT BaseVertexLocation,
                                  UINT StartInstanceLocation)
{
   struct aurora_d3d12_cmdlist *cmd =
      (struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate;
   if (!cmd) return;
   if (cmd->type == D3D12DDI_COMMAND_LIST_TYPE_BUNDLE) {
      struct aurora_d3d12_bundle_op op = {
         .kind = AURORA_BOP_DRAW_INDEXED,
         .draw_idx = { IndexCountPerInstance, InstanceCount, StartIndexLocation,
                       BaseVertexLocation, StartInstanceLocation },
      };
      push_bundle_op(cmd, &op);
      return;
   }
   if (!cmd->vk_cmd || !cmd->pso || cmd->pso->is_compute)
      return;
   uint32_t vm = 0;
   if (!cmd_resolve_view_mask(cmd, &vm))
      return;

   /* D3D12 supports IBStripCutValue = 0xFFFF on R32_UINT strip index buffers
    * (test_primitive_restart Test 8), whereas Vulkan UINT32 only restarts on
    * 0xFFFFFFFF. Remap 0x0000FFFF -> 0xFFFFFFFF into a temp index buffer. */
   VkBuffer remapped_ib = VK_NULL_HANDLE;
   UINT draw_first_idx = StartIndexLocation;
   {
      bool is_strip = false;
      conv_topology(cmd->topology, &is_strip);
      if (!cmd->pso->is_mesh && is_strip &&
          cmd->pso->ib_strip_cut == D3D12DDI_INDEX_BUFFER_STRIP_CUT_VALUE_0xFFFF &&
          cmd->has_ib && cmd->ib.Format == DXGI_FORMAT_R32_UINT &&
          IndexCountPerInstance > 0 && !cmd->in_explicit_render_pass) {
         uint64_t ib_off = 0;
         struct aurora_d3d12_resource *ib_res =
            aurora_d3d12_find_resource_by_va(cmd->dev, cmd->ib.BufferLocation, &ib_off);
         if (ib_res && ib_res->vk_buffer) {
            uint64_t bytes = (uint64_t)IndexCountPerInstance * 4u;
            VkBuffer tmp_ib = alloc_temp_buf_usage(
               cmd->dev, cmd->alloc, bytes,
               VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
            if (tmp_ib) {
               uint64_t aligned_base = ib_off & ~UINT64_C(255);
               uint32_t src_word_off =
                  (uint32_t)((ib_off - aligned_base) / 4u) + StartIndexLocation;
               end_render_pass_if_active(cmd);
               if (dispatch_buf_copy_or_cut16(cmd, tmp_ib, 0,
                                              ib_res->vk_buffer, aligned_base,
                                              src_word_off, IndexCountPerInstance, 1)) {
                  emit_full_memory_barrier(cmd);
                  remapped_ib = tmp_ib;
                  draw_first_idx = 0;
               }
            }
         }
      }
   }

   if (cmd->pso->vi_multi_pass) {
      uint32_t all_bits = (1u << cmd->pso->view_instance_count) - 1u;
      uint32_t vi_bits = cmd->pso->view_instance_masking
                            ? (cmd->view_instance_mask & all_bits)
                            : all_bits;
      for (uint32_t vi = 0; vi < cmd->pso->view_instance_count; vi++) {
         if (!(vi_bits & (1u << vi)))
            continue;
         flush_graphics_state_vi(cmd, (int)vi);
         if (remapped_ib) {
            cmd->dev->vkt->CmdBindIndexBuffer(cmd->vk_cmd, remapped_ib, 0,
                                              VK_INDEX_TYPE_UINT32);
            cmd->dev->vkt->CmdSetPrimitiveRestartEnable(cmd->vk_cmd, VK_TRUE);
            cmd->gfx_dirty |= AURORA_GFX_DIRTY_IB | AURORA_GFX_DIRTY_PRIM_RESTART;
         }
         begin_xfb_if_needed(cmd);
         cmd->dev->vkt->CmdDrawIndexed(cmd->vk_cmd, IndexCountPerInstance,
                                       InstanceCount, draw_first_idx,
                                       BaseVertexLocation, StartInstanceLocation);
         end_xfb_if_active(cmd);
      }
   } else {
      flush_graphics_state(cmd);
      if (remapped_ib) {
         cmd->dev->vkt->CmdBindIndexBuffer(cmd->vk_cmd, remapped_ib, 0,
                                           VK_INDEX_TYPE_UINT32);
         cmd->dev->vkt->CmdSetPrimitiveRestartEnable(cmd->vk_cmd, VK_TRUE);
         cmd->gfx_dirty |= AURORA_GFX_DIRTY_IB | AURORA_GFX_DIRTY_PRIM_RESTART;
      }
      begin_xfb_if_needed(cmd);
      cmd->dev->vkt->CmdDrawIndexed(cmd->vk_cmd, IndexCountPerInstance,
                                    InstanceCount, draw_first_idx,
                                    BaseVertexLocation, StartInstanceLocation);
      end_xfb_if_active(cmd);
   }
   cmd->has_commands = true;
}

static VOID APIENTRY
aurora_d3d12_DispatchMesh_0074(D3D12DDI_HCOMMANDLIST hCmd, UINT X, UINT Y, UINT Z)
{
   struct aurora_d3d12_cmdlist *cmd =
      (struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate;
   if (!cmd) return;
   if (cmd->type == D3D12DDI_COMMAND_LIST_TYPE_BUNDLE) {
      struct aurora_d3d12_bundle_op op = { .kind = AURORA_BOP_DISPATCH_MESH, .dispatch = { X, Y, Z } };
      push_bundle_op(cmd, &op);
      return;
   }
   if (!cmd->vk_cmd || !cmd->pso || !cmd->pso->is_mesh ||
       !cmd->dev->vk_caps.ext_mesh_shader)
      return;
   uint32_t vm = 0;
   if (!cmd_resolve_view_mask(cmd, &vm))
      return;
   if (cmd->pso->vi_multi_pass) {
      uint32_t all_bits = (1u << cmd->pso->view_instance_count) - 1u;
      uint32_t vi_bits = cmd->pso->view_instance_masking
                            ? (cmd->view_instance_mask & all_bits)
                            : all_bits;
      for (uint32_t vi = 0; vi < cmd->pso->view_instance_count; vi++) {
         if (!(vi_bits & (1u << vi)))
            continue;
         flush_graphics_state_vi(cmd, (int)vi);
         cmd->dev->vkt->CmdDrawMeshTasksEXT(cmd->vk_cmd, X, Y, Z);
      }
   } else {
      flush_graphics_state(cmd);
      cmd->dev->vkt->CmdDrawMeshTasksEXT(cmd->vk_cmd, X, Y, Z);
   }
   cmd->has_commands = true;
}

/* ExecuteIndirect with a count buffer for a command that Vulkan can only
 * issue one at a time (Dispatch): copy the count word and the argument range
 * into a driver-owned buffer and zero the arguments of every command at index
 * >= count on the GPU, so the count is read when the list executes (it may be
 * written by earlier GPU work). Returns the buffer to issue the commands from,
 * with the first command's arguments at *out_off, or VK_NULL_HANDLE to fall
 * back to issuing MaxCount commands from the application's buffer. Must be
 * called outside a render pass; clobbers the compute bind point. */
static VkBuffer
clamp_indirect_args_by_count(struct aurora_d3d12_cmdlist *cmd,
                             VkBuffer args, uint64_t args_off,
                             uint32_t stride, uint32_t max_count,
                             uint32_t arg_words,
                             VkBuffer cnt, uint64_t cnt_off,
                             uint64_t *out_off)
{
   struct aurora_d3d12_device *dev = cmd->dev;
   static volatile LONG warned = 0;
   if (!ensure_uav_clear_pipelines(dev) || !dev->uav_clear.pipe_indirect_clamp) {
      if (InterlockedExchange(&warned, 1) == 0)
         aurora_d3d12_log("ExecuteIndirect: count clamp pipeline unavailable; "
                          "dispatch count buffer ignored");
      return VK_NULL_HANDLE;
   }
   if (max_count == 0 || stride < arg_words * 4u || (stride & 3u) ||
       (args_off & 3u) || (cnt_off & 3u))
      return VK_NULL_HANDLE;

   const uint64_t data_off = 16u;
   const uint64_t span = (uint64_t)(max_count - 1u) * stride + arg_words * 4u;
   if (span > (UINT64_C(256) << 20))
      return VK_NULL_HANDLE;
   VkBuffer tmp = alloc_temp_buf_usage(
      dev, cmd->alloc, data_off + span,
      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
         VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
   if (!tmp)
      return VK_NULL_HANDLE;
   VkDescriptorSet dset = alloc_dset(dev, cmd->alloc, dev->uav_clear.dsl_buf,
                                     false, 0, 1);
   if (!dset)
      return VK_NULL_HANDLE;
   VkDescriptorBufferInfo bi = { .buffer = tmp, .offset = 0, .range = VK_WHOLE_SIZE };
   VkWriteDescriptorSet w = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = dset, .dstBinding = 0, .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .pBufferInfo = &bi,
   };
   dev->vkt->UpdateDescriptorSets(dev->vk_device, 1, &w, 0, NULL);

   /* Earlier writes to the arguments or the count (copies, shaders) land
    * before the copy; the copy before the shader; the shader before the
    * indirect reads. */
   emit_full_memory_barrier(cmd);
   VkBufferCopy cnt_region = { .srcOffset = cnt_off, .dstOffset = 0, .size = 4u };
   VkBufferCopy arg_region = { .srcOffset = args_off, .dstOffset = data_off, .size = span };
   dev->vkt->CmdCopyBuffer(cmd->vk_cmd, cnt, tmp, 1, &cnt_region);
   dev->vkt->CmdCopyBuffer(cmd->vk_cmd, args, tmp, 1, &arg_region);
   emit_full_memory_barrier(cmd);

   struct {
      uint32_t count_word, first_word, stride_words, max_count;
      uint32_t arg_words, pad0, pad1, pad2;
   } pc = {
      .count_word = 0u,
      .first_word = (uint32_t)(data_off / 4u),
      .stride_words = stride / 4u,
      .max_count = max_count,
      .arg_words = arg_words,
   };
   dev->vkt->CmdBindPipeline(cmd->vk_cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                             dev->uav_clear.pipe_indirect_clamp);
   dev->vkt->CmdBindDescriptorSets(cmd->vk_cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                   dev->uav_clear.layout_buf, 0, 1, &dset, 0, NULL);
   cmd->bound_dsets[1].layout = VK_NULL_HANDLE;
   cmd->bound_dsets[1].set0_pso = NULL;
   dev->vkt->CmdPushConstants(cmd->vk_cmd, dev->uav_clear.layout_buf,
                              VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
   dev->vkt->CmdDispatch(cmd->vk_cmd, (max_count + 63u) / 64u, 1, 1);
   emit_full_memory_barrier(cmd);
   *out_off = data_off;
   return tmp;
}

static void
clear_indirect_modified_state(struct aurora_d3d12_cmdlist *cmd,
                              const struct aurora_d3d12_cmd_sig *sig,
                              bool is_compute_op)
{
   struct aurora_d3d12_root_binding *roots =
      is_compute_op ? cmd->cs_roots : cmd->gfx_roots;
   for (uint32_t i = 0; i < sig->num_args; i++) {
      const D3D12DDI_INDIRECT_ARGUMENT_DESC *a = &sig->args[i];
      switch (a->Type) {
      case D3D12DDI_INDIRECT_ARGUMENT_TYPE_CONSTANT: {
         uint32_t p = a->Constant.RootParameterIndex;
         uint32_t off = a->Constant.DestOffsetIn32BitValues;
         uint32_t n = a->Constant.Num32BitValuesToSet;
         if (p < AURORA_D3D12_MAX_ROOT_PARAMS) {
            for (uint32_t j = 0; j < n && off + j < AURORA_D3D12_MAX_ROOT_DWORDS; j++)
               roots[p].constants[off + j] = 0;
         }
         break;
      }
      case D3D12DDI_INDIRECT_ARGUMENT_TYPE_CONSTANT_BUFFER_VIEW: {
         uint32_t p = a->ConstantBufferView.RootParameterIndex;
         if (p < AURORA_D3D12_MAX_ROOT_PARAMS)
            roots[p].gpu_va = 0;
         break;
      }
      case D3D12DDI_INDIRECT_ARGUMENT_TYPE_SHADER_RESOURCE_VIEW: {
         uint32_t p = a->ShaderResourceView.RootParameterIndex;
         if (p < AURORA_D3D12_MAX_ROOT_PARAMS)
            roots[p].gpu_va = 0;
         break;
      }
      case D3D12DDI_INDIRECT_ARGUMENT_TYPE_UNORDERED_ACCESS_VIEW: {
         uint32_t p = a->UnorderedAccessView.RootParameterIndex;
         if (p < AURORA_D3D12_MAX_ROOT_PARAMS)
            roots[p].gpu_va = 0;
         break;
      }
      case D3D12DDI_INDIRECT_ARGUMENT_TYPE_VERTEX_BUFFER_VIEW: {
         uint32_t slot = a->VertexBuffer.Slot;
         if (slot < AURORA_D3D12_MAX_VBS) {
            memset(&cmd->vbs[slot], 0, sizeof(cmd->vbs[slot]));
            cmd->vb_mask &= ~(1u << slot);
            cmd->vb_null_mask |= (1u << slot);
            cmd->vb_dirty_mask |= (1u << slot);
            cmd->gfx_dirty |= AURORA_GFX_DIRTY_VB;
         }
         break;
      }
      case D3D12DDI_INDIRECT_ARGUMENT_TYPE_INDEX_BUFFER_VIEW:
         memset(&cmd->ib, 0, sizeof(cmd->ib));
         cmd->has_ib = false;
         cmd->gfx_dirty |= AURORA_GFX_DIRTY_IB | AURORA_GFX_DIRTY_PRIM_RESTART;
         break;
      default:
         break;
      }
   }
}

static bool
execute_indirect_state_cpu(D3D12DDI_HCOMMANDLIST hCmd,
                           struct aurora_d3d12_cmdlist *cmd,
                           const struct aurora_d3d12_cmd_sig *sig,
                           D3D12DDI_INDIRECT_ARGUMENT_TYPE op_type,
                           uint32_t op_off,
                           UINT MaxCount,
                           struct aurora_d3d12_resource *arg_res,
                           uint64_t arg_off,
                           struct aurora_d3d12_resource *cnt_res,
                           uint64_t cnt_off,
                           bool has_cnt)
{
   struct aurora_d3d12_device *dev = cmd->dev;
   const bool is_compute_op =
      (op_type == D3D12DDI_INDIRECT_ARGUMENT_TYPE_DISPATCH ||
       op_type == D3D12DDI_INDIRECT_ARGUMENT_TYPE_DISPATCH_RAYS);

   uint32_t op_bytes = 0;
   switch (op_type) {
   case D3D12DDI_INDIRECT_ARGUMENT_TYPE_DRAW:          op_bytes = 16u; break;
   case D3D12DDI_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED:  op_bytes = 20u; break;
   case D3D12DDI_INDIRECT_ARGUMENT_TYPE_DISPATCH:
   case D3D12DDI_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH: op_bytes = 12u; break;
   case D3D12DDI_INDIRECT_ARGUMENT_TYPE_DISPATCH_RAYS:
      op_bytes = (uint32_t)sizeof(D3D12DDIARG_DISPATCH_RAYS_0054);
      break;
   default:
      return false;
   }
   const uint32_t min_rec_bytes = op_off + op_bytes;
   const uint32_t stride = sig->byte_stride >= min_rec_bytes
      ? sig->byte_stride : min_rec_bytes;

   /* Resolve actual count first so oversized MaxCount with a small count
    * buffer does not fail bounds validation against the argument buffer. */
   uint32_t count = MaxCount;
   if (has_cnt) {
      struct aurora_d3d12_resource *cpu_cnt_res = NULL;
      uint64_t cpu_cnt_off = 0;
      if (!resolve_indirect_cpu_source(cmd, cnt_res, cnt_off, 4u,
                                       &cpu_cnt_res, &cpu_cnt_off))
         return false;
      const uint8_t *cnt_ptr = aurora_d3d12_resource_map_cpu(dev, cpu_cnt_res);
      if (!cnt_ptr)
         return false;
      uint32_t gpu_cnt = 0;
      memcpy(&gpu_cnt, cnt_ptr + cpu_cnt_off, sizeof(gpu_cnt));
      aurora_d3d12_resource_unmap_cpu(dev, cpu_cnt_res);
      if (gpu_cnt < count)
         count = gpu_cnt;
   }

   if (count == 0) {
      clear_indirect_modified_state(cmd, sig, is_compute_op);
      return true;
   }

   /* Compute byte span needed for `count` commands (last command needs only
    * min_rec_bytes). */
   uint64_t span_bytes = (uint64_t)(count - 1u) * (uint64_t)stride +
                         (uint64_t)min_rec_bytes;
   struct aurora_d3d12_resource *cpu_arg_res = NULL;
   uint64_t cpu_arg_off = 0;
   if (!resolve_indirect_cpu_source(cmd, arg_res, arg_off, span_bytes,
                                    &cpu_arg_res, &cpu_arg_off)) {
      /* Retry with clamped count if the app passed MaxCount larger than
       * the remaining buffer bytes. */
      if (!resolve_indirect_cpu_source(cmd, arg_res, arg_off, min_rec_bytes,
                                       &cpu_arg_res, &cpu_arg_off))
         return false;
      uint64_t avail = cpu_arg_res->vk_buffer_size - cpu_arg_off;
      uint64_t fit = avail >= min_rec_bytes
         ? 1u + (avail - min_rec_bytes) / (uint64_t)stride : 0u;
      if (fit < count)
         count = (uint32_t)fit;
      if (count == 0) {
         clear_indirect_modified_state(cmd, sig, is_compute_op);
         return true;
      }
      span_bytes = (uint64_t)(count - 1u) * (uint64_t)stride +
                   (uint64_t)min_rec_bytes;
   }

   const uint8_t *arg_base = aurora_d3d12_resource_map_cpu(dev, cpu_arg_res);
   if (!arg_base)
      return false;

   /* Snapshot the argument bytes once so unmapping happens before issuing
    * draws/dispatches (keeps lock/unlock short and safe). */
   uint8_t stack_buf[4096];
   uint8_t *copy = (span_bytes <= sizeof(stack_buf))
      ? stack_buf : (uint8_t *)malloc((size_t)span_bytes);
   if (!copy) {
      aurora_d3d12_resource_unmap_cpu(dev, cpu_arg_res);
      return false;
   }
   memcpy(copy, arg_base + cpu_arg_off, (size_t)span_bytes);
   aurora_d3d12_resource_unmap_cpu(dev, cpu_arg_res);

   struct aurora_d3d12_root_binding *roots =
      is_compute_op ? cmd->cs_roots : cmd->gfx_roots;

   for (uint32_t k = 0; k < count; k++) {
      const uint8_t *rec = copy + (size_t)((uint64_t)k * (uint64_t)stride);
      uint32_t pos = 0;
      for (uint32_t i = 0; i < sig->num_args; i++) {
         const D3D12DDI_INDIRECT_ARGUMENT_DESC *a = &sig->args[i];
         switch (a->Type) {
         case D3D12DDI_INDIRECT_ARGUMENT_TYPE_CONSTANT: {
            uint32_t p = a->Constant.RootParameterIndex;
            uint32_t dst_off = a->Constant.DestOffsetIn32BitValues;
            uint32_t n = a->Constant.Num32BitValuesToSet;
            if (p < AURORA_D3D12_MAX_ROOT_PARAMS) {
               roots[p].kind = 1;
               for (uint32_t j = 0; j < n && dst_off + j < AURORA_D3D12_MAX_ROOT_DWORDS; j++) {
                  uint32_t v = 0;
                  memcpy(&v, rec + pos + j * 4u, 4u);
                  roots[p].constants[dst_off + j] = v;
               }
               if (dst_off + n > roots[p].num_constants) {
                  uint32_t nc = dst_off + n;
                  roots[p].num_constants =
                     nc <= AURORA_D3D12_MAX_ROOT_DWORDS ? nc : AURORA_D3D12_MAX_ROOT_DWORDS;
               }
            }
            pos += n * 4u;
            break;
         }
         case D3D12DDI_INDIRECT_ARGUMENT_TYPE_CONSTANT_BUFFER_VIEW: {
            uint64_t va = 0;
            memcpy(&va, rec + pos, 8u);
            uint32_t p = a->ConstantBufferView.RootParameterIndex;
            if (p < AURORA_D3D12_MAX_ROOT_PARAMS) {
               roots[p].kind = 2;
               roots[p].gpu_va = va;
            }
            pos += 8u;
            break;
         }
         case D3D12DDI_INDIRECT_ARGUMENT_TYPE_SHADER_RESOURCE_VIEW: {
            uint64_t va = 0;
            memcpy(&va, rec + pos, 8u);
            uint32_t p = a->ShaderResourceView.RootParameterIndex;
            if (p < AURORA_D3D12_MAX_ROOT_PARAMS) {
               roots[p].kind = 2;
               roots[p].gpu_va = va;
            }
            pos += 8u;
            break;
         }
         case D3D12DDI_INDIRECT_ARGUMENT_TYPE_UNORDERED_ACCESS_VIEW: {
            uint64_t va = 0;
            memcpy(&va, rec + pos, 8u);
            uint32_t p = a->UnorderedAccessView.RootParameterIndex;
            if (p < AURORA_D3D12_MAX_ROOT_PARAMS) {
               roots[p].kind = 2;
               roots[p].gpu_va = va;
            }
            pos += 8u;
            break;
         }
         case D3D12DDI_INDIRECT_ARGUMENT_TYPE_VERTEX_BUFFER_VIEW: {
            uint64_t loc = 0;
            uint32_t sz = 0, vstride = 0;
            memcpy(&loc, rec + pos, 8u);
            memcpy(&sz, rec + pos + 8u, 4u);
            memcpy(&vstride, rec + pos + 12u, 4u);
            uint32_t slot = a->VertexBuffer.Slot;
            if (slot < AURORA_D3D12_MAX_VBS) {
               cmd->vbs[slot].BufferLocation = loc;
               cmd->vbs[slot].SizeInBytes = sz;
               cmd->vbs[slot].StrideInBytes = vstride;
               if (loc != 0 && sz != 0) {
                  cmd->vb_mask |= (1u << slot);
                  cmd->vb_null_mask &= ~(1u << slot);
               } else {
                  cmd->vb_mask &= ~(1u << slot);
                  cmd->vb_null_mask |= (1u << slot);
               }
               cmd->vb_dirty_mask |= (1u << slot);
               cmd->gfx_dirty |= AURORA_GFX_DIRTY_VB;
            }
            pos += 16u;
            break;
         }
         case D3D12DDI_INDIRECT_ARGUMENT_TYPE_INDEX_BUFFER_VIEW: {
            uint64_t loc = 0;
            uint32_t sz = 0, fmt = 0;
            memcpy(&loc, rec + pos, 8u);
            memcpy(&sz, rec + pos + 8u, 4u);
            memcpy(&fmt, rec + pos + 12u, 4u);
            cmd->ib.BufferLocation = loc;
            cmd->ib.SizeInBytes = sz;
            cmd->ib.Format = (DXGI_FORMAT)fmt;
            cmd->has_ib = (loc != 0 && sz != 0);
            cmd->gfx_dirty |= AURORA_GFX_DIRTY_IB | AURORA_GFX_DIRTY_PRIM_RESTART;
            pos += 16u;
            break;
         }
         case D3D12DDI_INDIRECT_ARGUMENT_TYPE_DRAW: {
            uint32_t d[4];
            memcpy(d, rec + pos, 16u);
            if (d[0] != 0 && d[1] != 0)
               aurora_d3d12_DrawInstanced(hCmd, d[0], d[1], d[2], d[3]);
            pos += 16u;
            break;
         }
         case D3D12DDI_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED: {
            uint32_t ic = 0, inst = 0, si = 0, sinst = 0;
            int32_t bv = 0;
            memcpy(&ic, rec + pos, 4u);
            memcpy(&inst, rec + pos + 4u, 4u);
            memcpy(&si, rec + pos + 8u, 4u);
            memcpy(&bv, rec + pos + 12u, 4u);
            memcpy(&sinst, rec + pos + 16u, 4u);
            if (ic != 0 && inst != 0)
               aurora_d3d12_DrawIndexedInstanced(hCmd, ic, inst, si, bv, sinst);
            pos += 20u;
            break;
         }
         case D3D12DDI_INDIRECT_ARGUMENT_TYPE_DISPATCH: {
            uint32_t g[3];
            memcpy(g, rec + pos, 12u);
            if (g[0] != 0 && g[1] != 0 && g[2] != 0)
               aurora_d3d12_Dispatch(hCmd, g[0], g[1], g[2]);
            pos += 12u;
            break;
         }
         case D3D12DDI_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH: {
            uint32_t g[3];
            memcpy(g, rec + pos, 12u);
            if (g[0] != 0 && g[1] != 0 && g[2] != 0)
               aurora_d3d12_DispatchMesh_0074(hCmd, g[0], g[1], g[2]);
            pos += 12u;
            break;
         }
         case D3D12DDI_INDIRECT_ARGUMENT_TYPE_DISPATCH_RAYS: {
            D3D12DDIARG_DISPATCH_RAYS_0054 dr;
            memcpy(&dr, rec + pos, sizeof(dr));
            aurora_d3d12_rt_dispatch_rays(cmd, &dr);
            pos += (uint32_t)sizeof(dr);
            break;
         }
         default:
            break;
         }
      }
   }

   if (copy != stack_buf)
      free(copy);

   /* D3D12 resets state slots modified by a state-changing ExecuteIndirect. */
   clear_indirect_modified_state(cmd, sig, is_compute_op);
   return true;
}

static bool
execute_indirect_state_dgc(struct aurora_d3d12_cmdlist *cmd,
                           struct aurora_d3d12_cmd_sig *sig,
                           D3D12DDI_INDIRECT_ARGUMENT_TYPE op_type,
                           uint32_t op_off, UINT MaxCount,
                           struct aurora_d3d12_resource *arg_res,
                           uint64_t arg_off,
                           struct aurora_d3d12_resource *cnt_res,
                           uint64_t cnt_off, bool has_cnt)
{
   struct aurora_d3d12_device *dev = cmd->dev;
   if (!dev || !dev->hk_ready || !dev->vkt ||
       !dev->vk_caps.ext_device_generated_commands ||
       !dev->vkt->CreateIndirectCommandsLayoutEXT ||
       !dev->vkt->CmdExecuteGeneratedCommandsEXT)
      return false;

   const bool is_compute = (op_type == D3D12DDI_INDIRECT_ARGUMENT_TYPE_DISPATCH);
   const bool is_mesh = (op_type == D3D12DDI_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH);
   if (op_type != D3D12DDI_INDIRECT_ARGUMENT_TYPE_DRAW &&
       op_type != D3D12DDI_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED &&
       op_type != D3D12DDI_INDIRECT_ARGUMENT_TYPE_DISPATCH &&
       op_type != D3D12DDI_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH)
      return false;

   if (!cmd->pso || !cmd->pso->vk_pipeline || !cmd->pso->vk_layout)
      return false;
   if (is_compute != cmd->pso->is_compute)
      return false;
   if (!is_compute && (is_mesh != cmd->pso->is_mesh))
      return false;
   if (is_mesh && !dev->vk_caps.ext_mesh_shader)
      return false;
   /* Borealis sets deviceGeneratedCommandsTransformFeedback = false. */
   if (!is_compute && (cmd->xfb_active || (cmd->so_mask && cmd->pso->so_source)))
      return false;

   struct aurora_d3d12_rootsig *rs = is_compute ? cmd->cs_rs : cmd->gfx_rs;
   if (!rs)
      rs = cmd->pso->rootsig;
   if (!rs)
      return false;

   uint32_t op_bytes = 0;
   VkIndirectCommandsTokenTypeEXT action_tok = VK_INDIRECT_COMMANDS_TOKEN_TYPE_DRAW_EXT;
   switch (op_type) {
   case D3D12DDI_INDIRECT_ARGUMENT_TYPE_DRAW:
      op_bytes = 16u;
      action_tok = VK_INDIRECT_COMMANDS_TOKEN_TYPE_DRAW_EXT;
      break;
   case D3D12DDI_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED:
      op_bytes = 20u;
      action_tok = VK_INDIRECT_COMMANDS_TOKEN_TYPE_DRAW_INDEXED_EXT;
      break;
   case D3D12DDI_INDIRECT_ARGUMENT_TYPE_DISPATCH:
      op_bytes = 12u;
      action_tok = VK_INDIRECT_COMMANDS_TOKEN_TYPE_DISPATCH_EXT;
      break;
   case D3D12DDI_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH:
      op_bytes = 12u;
      action_tok = VK_INDIRECT_COMMANDS_TOKEN_TYPE_DRAW_MESH_TASKS_EXT;
      break;
   default:
      return false;
   }

   const uint32_t min_rec_bytes = op_off + op_bytes;
   const uint32_t stride =
      sig->byte_stride >= min_rec_bytes ? sig->byte_stride : min_rec_bytes;
   if ((stride & 3u) != 0u || stride == 0u ||
       (dev->vk_caps.dgc_max_stride && stride > dev->vk_caps.dgc_max_stride))
      return false;
   if (sig->num_args == 0u ||
       (dev->vk_caps.dgc_max_tokens && sig->num_args > dev->vk_caps.dgc_max_tokens) ||
       sig->num_args > 128u)
      return false;

   VkShaderStageFlags dgc_stages = 0;
   VkShaderStageFlags pc_stages = 0;
   if (is_compute) {
      dgc_stages = VK_SHADER_STAGE_COMPUTE_BIT;
      pc_stages = VK_SHADER_STAGE_COMPUTE_BIT;
   } else if (is_mesh) {
      dgc_stages = (VK_SHADER_STAGE_TASK_BIT_EXT |
                    VK_SHADER_STAGE_MESH_BIT_EXT |
                    VK_SHADER_STAGE_FRAGMENT_BIT) &
                   dev->vk_caps.dgc_supported_stages;
      pc_stages = VK_SHADER_STAGE_ALL_GRAPHICS |
                  VK_SHADER_STAGE_TASK_BIT_EXT |
                  VK_SHADER_STAGE_MESH_BIT_EXT;
   } else {
      dgc_stages = VK_SHADER_STAGE_ALL_GRAPHICS &
                   dev->vk_caps.dgc_supported_stages;
      pc_stages = VK_SHADER_STAGE_ALL_GRAPHICS;
   }
   if (dgc_stages == 0)
      return false;

   VkIndirectCommandsLayoutTokenEXT tokens[128];
   VkIndirectCommandsPushConstantTokenEXT pc_toks[128];
   VkIndirectCommandsVertexBufferTokenEXT vb_toks[128];
   VkIndirectCommandsIndexBufferTokenEXT ib_toks[128];
   uint32_t num_tokens = 0;
   uint32_t pos = 0;
   bool has_vb_or_ib = false;

   for (uint32_t i = 0; i < sig->num_args; i++) {
      const D3D12DDI_INDIRECT_ARGUMENT_DESC *a = &sig->args[i];
      if ((pos & 3u) != 0u ||
          (dev->vk_caps.dgc_max_token_offset &&
           pos > dev->vk_caps.dgc_max_token_offset))
         return false;

      VkIndirectCommandsLayoutTokenEXT tok;
      memset(&tok, 0, sizeof(tok));
      tok.sType = VK_STRUCTURE_TYPE_INDIRECT_COMMANDS_LAYOUT_TOKEN_EXT;
      tok.offset = pos;

      switch (a->Type) {
      case D3D12DDI_INDIRECT_ARGUMENT_TYPE_CONSTANT: {
         uint32_t p = a->Constant.RootParameterIndex;
         uint32_t dst_off = a->Constant.DestOffsetIn32BitValues;
         uint32_t n = a->Constant.Num32BitValuesToSet;
         if (p >= rs->num_params ||
             rs->params[p].type != D3D12DDI_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS ||
             n == 0u)
            return false;
         uint32_t dst_byte = (rs->params[p].push_offset_dwords + dst_off) * 4u;
         uint32_t sz_byte = n * 4u;
         if (dst_byte + sz_byte > HK_MAX_PUSH_SIZE ||
             dst_byte + sz_byte > cmd->pso->push_constant_bytes)
            return false;
         pc_toks[num_tokens] = (VkIndirectCommandsPushConstantTokenEXT){
            .updateRange = {
               .stageFlags = pc_stages,
               .offset = dst_byte,
               .size = sz_byte,
            },
         };
         tok.type = VK_INDIRECT_COMMANDS_TOKEN_TYPE_PUSH_CONSTANT_EXT;
         tok.data.pPushConstant = &pc_toks[num_tokens];
         pos += sz_byte;
         break;
      }
      case D3D12DDI_INDIRECT_ARGUMENT_TYPE_VERTEX_BUFFER_VIEW:
         if (is_compute || is_mesh || a->VertexBuffer.Slot >= AURORA_D3D12_MAX_VBS)
            return false;
         vb_toks[num_tokens] = (VkIndirectCommandsVertexBufferTokenEXT){
            .vertexBindingUnit = a->VertexBuffer.Slot,
         };
         tok.type = VK_INDIRECT_COMMANDS_TOKEN_TYPE_VERTEX_BUFFER_EXT;
         tok.data.pVertexBuffer = &vb_toks[num_tokens];
         has_vb_or_ib = true;
         pos += 16u;
         break;
      case D3D12DDI_INDIRECT_ARGUMENT_TYPE_INDEX_BUFFER_VIEW:
         if (is_compute || is_mesh ||
             !(dev->vk_caps.dgc_input_modes &
               VK_INDIRECT_COMMANDS_INPUT_MODE_DXGI_INDEX_BUFFER_EXT))
            return false;
         ib_toks[num_tokens] = (VkIndirectCommandsIndexBufferTokenEXT){
            .mode = VK_INDIRECT_COMMANDS_INPUT_MODE_DXGI_INDEX_BUFFER_EXT,
         };
         tok.type = VK_INDIRECT_COMMANDS_TOKEN_TYPE_INDEX_BUFFER_EXT;
         tok.data.pIndexBuffer = &ib_toks[num_tokens];
         has_vb_or_ib = true;
         pos += 16u;
         break;
      case D3D12DDI_INDIRECT_ARGUMENT_TYPE_DRAW:
      case D3D12DDI_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED:
      case D3D12DDI_INDIRECT_ARGUMENT_TYPE_DISPATCH:
      case D3D12DDI_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH:
         if (a->Type != op_type)
            return false;
         tok.type = action_tok;
         pos += op_bytes;
         break;
      default:
         /* Root CBV/SRV/UAV tokens have no Vulkan DGC equivalent. */
         return false;
      }
      tokens[num_tokens++] = tok;
   }

   uint64_t arg_base_va = arg_res->gpu_va;
   if (arg_base_va == 0 && arg_res->vk_buffer && dev->vkt->GetBufferDeviceAddress) {
      VkBufferDeviceAddressInfo bdai = {
         .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
         .buffer = arg_res->vk_buffer,
      };
      arg_base_va = dev->vkt->GetBufferDeviceAddress(dev->vk_device, &bdai);
   }
   uint64_t arg_va = arg_base_va + arg_off;
   if (arg_base_va == 0 || (arg_va & 3u) != 0u)
      return false;

   uint64_t cnt_va = 0;
   if (has_cnt) {
      uint64_t cnt_base_va = cnt_res->gpu_va;
      if (cnt_base_va == 0 && cnt_res->vk_buffer && dev->vkt->GetBufferDeviceAddress) {
         VkBufferDeviceAddressInfo bdai = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
            .buffer = cnt_res->vk_buffer,
         };
         cnt_base_va = dev->vkt->GetBufferDeviceAddress(dev->vk_device, &bdai);
      }
      cnt_va = cnt_base_va + cnt_off;
      if (cnt_base_va == 0 || (cnt_va & 3u) != 0u)
         return false;
   }

   uint32_t max_cnt = MaxCount;
   if (arg_res->vk_buffer_size > arg_off) {
      uint64_t avail = arg_res->vk_buffer_size - arg_off;
      uint64_t fit = avail >= min_rec_bytes
         ? 1u + (avail - min_rec_bytes) / (uint64_t)stride : 0u;
      if (fit < max_cnt)
         max_cnt = (uint32_t)fit;
   } else {
      max_cnt = 0;
   }
   if (dev->vk_caps.dgc_max_sequences && max_cnt > dev->vk_caps.dgc_max_sequences)
      max_cnt = dev->vk_caps.dgc_max_sequences;

   if (max_cnt == 0) {
      clear_indirect_modified_state(cmd, sig, is_compute);
      return true;
   }

   /* Look up or create cached VkIndirectCommandsLayoutEXT on this signature. */
   VkIndirectCommandsLayoutEXT dgc_layout = VK_NULL_HANDLE;
   AcquireSRWLockShared(&sig->dgc_lock);
   for (uint32_t i = 0; i < sig->dgc_cache_count; i++) {
      const struct aurora_d3d12_dgc_cache_entry *e = &sig->dgc_cache[i];
      if (e->vk_layout == cmd->pso->vk_layout && e->stages == dgc_stages &&
          e->pc_stages == pc_stages && e->stride == stride) {
         dgc_layout = e->layout;
         break;
      }
   }
   ReleaseSRWLockShared(&sig->dgc_lock);

   if (!dgc_layout) {
      VkIndirectCommandsLayoutCreateInfoEXT lci = {
         .sType = VK_STRUCTURE_TYPE_INDIRECT_COMMANDS_LAYOUT_CREATE_INFO_EXT,
         .flags = VK_INDIRECT_COMMANDS_LAYOUT_USAGE_UNORDERED_SEQUENCES_BIT_EXT,
         .shaderStages = dgc_stages,
         .indirectStride = stride,
         .pipelineLayout = cmd->pso->vk_layout,
         .tokenCount = num_tokens,
         .pTokens = tokens,
      };
      VkResult vr = dev->vkt->CreateIndirectCommandsLayoutEXT(
         dev->vk_device, &lci, NULL, &dgc_layout);
      if (vr != VK_SUCCESS || !dgc_layout)
         return false;

      AcquireSRWLockExclusive(&sig->dgc_lock);
      VkIndirectCommandsLayoutEXT existing = VK_NULL_HANDLE;
      for (uint32_t i = 0; i < sig->dgc_cache_count; i++) {
         const struct aurora_d3d12_dgc_cache_entry *e = &sig->dgc_cache[i];
         if (e->vk_layout == cmd->pso->vk_layout && e->stages == dgc_stages &&
             e->pc_stages == pc_stages && e->stride == stride) {
            existing = e->layout;
            break;
         }
      }
      if (existing) {
         ReleaseSRWLockExclusive(&sig->dgc_lock);
         dev->vkt->DestroyIndirectCommandsLayoutEXT(dev->vk_device, dgc_layout, NULL);
         dgc_layout = existing;
      } else {
         if (sig->dgc_cache_count == sig->dgc_cache_cap) {
            uint32_t ncap = sig->dgc_cache_cap ? sig->dgc_cache_cap * 2u : 8u;
            if (ncap <= sig->dgc_cache_cap ||
                (size_t)ncap > SIZE_MAX / sizeof(*sig->dgc_cache)) {
               ReleaseSRWLockExclusive(&sig->dgc_lock);
               dev->vkt->DestroyIndirectCommandsLayoutEXT(
                  dev->vk_device, dgc_layout, NULL);
               return false;
            }
            struct aurora_d3d12_dgc_cache_entry *narr =
               (struct aurora_d3d12_dgc_cache_entry *)realloc(
                  sig->dgc_cache, (size_t)ncap * sizeof(*narr));
            if (!narr) {
               ReleaseSRWLockExclusive(&sig->dgc_lock);
               dev->vkt->DestroyIndirectCommandsLayoutEXT(
                  dev->vk_device, dgc_layout, NULL);
               return false;
            }
            sig->dgc_cache = narr;
            sig->dgc_cache_cap = ncap;
         }
         sig->dgc_cache[sig->dgc_cache_count++] = (struct aurora_d3d12_dgc_cache_entry){
            .vk_layout = cmd->pso->vk_layout,
            .stages = dgc_stages,
            .pc_stages = pc_stages,
            .stride = stride,
            .layout = dgc_layout,
         };
         ReleaseSRWLockExclusive(&sig->dgc_lock);
      }
   }

   VkGeneratedCommandsInfoEXT gci = {
      .sType = VK_STRUCTURE_TYPE_GENERATED_COMMANDS_INFO_EXT,
      .shaderStages = dgc_stages,
      .indirectExecutionSet = VK_NULL_HANDLE,
      .indirectCommandsLayout = dgc_layout,
      .indirectAddress = arg_va,
      .indirectAddressSize = (uint64_t)(max_cnt - 1u) * stride + min_rec_bytes,
      .preprocessAddress = 0,
      .preprocessSize = 0,
      .maxSequenceCount = max_cnt,
      .sequenceCountAddress = has_cnt ? cnt_va : 0u,
      .maxDrawCount = 1u,
   };

   if (is_compute) {
      end_render_pass_if_active(cmd);
      flush_pending_clears(cmd);
      flush_pending_uav_barrier_for_compute(cmd);
      dev->vkt->CmdBindPipeline(cmd->vk_cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                cmd->pso->vk_pipeline);
      flush_bindings_and_push_constants(cmd, true);
      dev->vkt->CmdExecuteGeneratedCommandsEXT(cmd->vk_cmd, VK_FALSE, &gci);
      cmd->pending_compute_uav_write = true;
   } else {
      uint32_t vm = 0;
      if (!cmd_resolve_view_mask(cmd, &vm)) {
         clear_indirect_modified_state(cmd, sig, false);
         return true;
      }
      if (cmd->uav_bar_src_for_compute || cmd->uav_bar_src_for_gfx) {
         end_render_pass_if_active(cmd);
         flush_pending_uav_barrier_all(cmd);
      }
      if (cmd->pso->vi_multi_pass) {
         for (uint32_t vi = 0; vi < cmd->pso->view_instance_count; vi++) {
            flush_graphics_state_vi(cmd, (int)vi);
            dev->vkt->CmdExecuteGeneratedCommandsEXT(cmd->vk_cmd, VK_FALSE, &gci);
         }
      } else {
         flush_graphics_state(cmd);
         dev->vkt->CmdExecuteGeneratedCommandsEXT(cmd->vk_cmd, VK_FALSE, &gci);
      }
      if (has_vb_or_ib) {
         cmd->gfx_dirty |= AURORA_GFX_DIRTY_VB | AURORA_GFX_DIRTY_IB;
         cmd->vb_dirty_mask = ~0u;
      }
   }

   cmd->has_commands = true;
   clear_indirect_modified_state(cmd, sig, is_compute);
   return true;
}

static VOID APIENTRY
aurora_d3d12_ExecuteIndirect(D3D12DDI_HCOMMANDLIST hCmd,
                             D3D12DDI_HCOMMANDSIGNATURE hSig,
                             UINT MaxCount,
                             D3D12DDIARG_BUFFER_PLACEMENT ArgBuf,
                             D3D12DDIARG_BUFFER_PLACEMENT CountBuf)
{
   struct aurora_d3d12_cmdlist *cmd =
      (struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate;
   if (!cmd || MaxCount == 0)
      return;
   if (cmd->type == D3D12DDI_COMMAND_LIST_TYPE_BUNDLE) {
      struct aurora_d3d12_bundle_op op = {
         .kind = AURORA_BOP_EXECUTE_INDIRECT,
         .indirect = { hSig, MaxCount, ArgBuf, CountBuf },
      };
      push_bundle_op(cmd, &op);
      return;
   }
   struct aurora_d3d12_cmd_sig *sig =
      (struct aurora_d3d12_cmd_sig *)hSig.pDrvPrivate;
   struct aurora_d3d12_resource *arg_res =
      (struct aurora_d3d12_resource *)ArgBuf.BaseAddress.UMD.hResource.pDrvPrivate;
   struct aurora_d3d12_resource *cnt_res =
      (struct aurora_d3d12_resource *)CountBuf.BaseAddress.UMD.hResource.pDrvPrivate;
   if (!cmd->vk_cmd || !sig || !arg_res || !arg_res->vk_buffer)
      return;

   uint64_t arg_off = ArgBuf.BaseAddress.UMD.Offset;
   uint64_t cnt_off = CountBuf.BaseAddress.UMD.Offset;
   bool has_cnt = (cnt_res && cnt_res->vk_buffer != VK_NULL_HANDLE);

   /* Compute byte offset of the primary action argument inside the command stride */
   uint32_t op_off = 0;
   D3D12DDI_INDIRECT_ARGUMENT_TYPE op_type = (D3D12DDI_INDIRECT_ARGUMENT_TYPE)-1;
   for (uint32_t i = 0; i < sig->num_args; i++) {
      const D3D12DDI_INDIRECT_ARGUMENT_DESC *a = &sig->args[i];
      if (a->Type == D3D12DDI_INDIRECT_ARGUMENT_TYPE_DRAW ||
          a->Type == D3D12DDI_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED ||
          a->Type == D3D12DDI_INDIRECT_ARGUMENT_TYPE_DISPATCH ||
          a->Type == D3D12DDI_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH ||
          a->Type == D3D12DDI_INDIRECT_ARGUMENT_TYPE_DISPATCH_RAYS) {
         op_type = a->Type;
         break;
      }
      switch (a->Type) {
      case D3D12DDI_INDIRECT_ARGUMENT_TYPE_VERTEX_BUFFER_VIEW:
      case D3D12DDI_INDIRECT_ARGUMENT_TYPE_INDEX_BUFFER_VIEW:
         op_off += 16u;
         break;
      case D3D12DDI_INDIRECT_ARGUMENT_TYPE_CONSTANT:
         op_off += a->Constant.Num32BitValuesToSet * 4u;
         break;
      case D3D12DDI_INDIRECT_ARGUMENT_TYPE_CONSTANT_BUFFER_VIEW:
      case D3D12DDI_INDIRECT_ARGUMENT_TYPE_SHADER_RESOURCE_VIEW:
      case D3D12DDI_INDIRECT_ARGUMENT_TYPE_UNORDERED_ACCESS_VIEW:
         op_off += 8u;
         break;
      default:
         break;
      }
   }

   if (sig->has_state_args) {
      if (execute_indirect_state_cpu(hCmd, cmd, sig, op_type, op_off, MaxCount,
                                     arg_res, arg_off, cnt_res, cnt_off, has_cnt))
         return;

      if ((op_type == D3D12DDI_INDIRECT_ARGUMENT_TYPE_DRAW ||
           op_type == D3D12DDI_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED) &&
          cmd->pso && !cmd->pso->is_compute && cmd->pso->vk_pipeline) {
         struct aurora_d3d12_rootsig *rs =
            cmd->gfx_rs ? cmd->gfx_rs : cmd->pso->rootsig;
         const uint32_t op_bytes =
            (op_type == D3D12DDI_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED) ? 20u : 16u;
         const uint32_t min_rec_bytes = op_off + op_bytes;
         const uint32_t stride =
            sig->byte_stride >= min_rec_bytes ? sig->byte_stride : min_rec_bytes;

         struct hk_indirect_state_info info;
         memset(&info, 0, sizeof(info));
         bool all_const_only = (rs != NULL);
         uint32_t pos = 0;
         for (uint32_t i = 0; i < sig->num_args && all_const_only; i++) {
            const D3D12DDI_INDIRECT_ARGUMENT_DESC *a = &sig->args[i];
            if (a->Type == op_type) {
               pos += op_bytes;
            } else if (a->Type == D3D12DDI_INDIRECT_ARGUMENT_TYPE_CONSTANT) {
               uint32_t p = a->Constant.RootParameterIndex;
               uint32_t dst_off = a->Constant.DestOffsetIn32BitValues;
               uint32_t n = a->Constant.Num32BitValuesToSet;
               if (p >= rs->num_params ||
                   rs->params[p].type != D3D12DDI_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS ||
                   n == 0 ||
                   info.num_push_copies >= HK_INDIRECT_STATE_MAX_PUSH_COPIES) {
                  all_const_only = false;
                  break;
               }
               uint32_t dst_byte = (rs->params[p].push_offset_dwords + dst_off) * 4u;
               uint32_t sz_byte = n * 4u;
               if (dst_byte + sz_byte > HK_MAX_PUSH_SIZE ||
                   pos > UINT16_MAX || dst_byte > UINT16_MAX || sz_byte > UINT16_MAX) {
                  all_const_only = false;
                  break;
               }
               info.push_copies[info.num_push_copies++] =
                  (struct hk_indirect_push_copy){
                     .src_off_B = (uint16_t)pos,
                     .dst_off_B = (uint16_t)dst_byte,
                     .size_B = (uint16_t)sz_byte,
                  };
               pos += sz_byte;
            } else {
               all_const_only = false;
            }
         }

         if (all_const_only && info.num_push_copies > 0) {
            uint32_t max_cnt = MaxCount;
            if (arg_res->vk_buffer_size > arg_off) {
               uint64_t avail = arg_res->vk_buffer_size - arg_off;
               uint64_t fit = avail >= min_rec_bytes
                  ? 1u + (avail - min_rec_bytes) / (uint64_t)stride : 0u;
               if (fit < max_cnt)
                  max_cnt = (uint32_t)fit;
            } else {
               max_cnt = 0;
            }

            if (max_cnt == 0) {
               clear_indirect_modified_state(cmd, sig, false);
               return;
            }

            uint32_t vm = 0;
            if (!cmd_resolve_view_mask(cmd, &vm)) {
               clear_indirect_modified_state(cmd, sig, false);
               return;
            }

            if (cmd->uav_bar_src_for_compute || cmd->uav_bar_src_for_gfx) {
               end_render_pass_if_active(cmd);
               flush_pending_uav_barrier_all(cmd);
            }
            flush_graphics_state(cmd);
            begin_xfb_if_needed(cmd);
            info.arg_buffer = arg_res->vk_buffer;
            info.arg_offset = arg_off;
            info.count_buffer = has_cnt ? cnt_res->vk_buffer : VK_NULL_HANDLE;
            info.count_offset = has_cnt ? cnt_off : 0;
            info.max_draw_count = max_cnt;
            info.stride = stride;
            info.draw_op_offset = op_off;
            info.indexed =
               (op_type == D3D12DDI_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED);
            uint32_t fail_line = 0;
            bool ok = hk_CmdDrawIndirectStateAURORA(cmd->vk_cmd, &info, &fail_line);
            end_xfb_if_active(cmd);
            if (ok) {
               cmd->has_commands = true;
               clear_indirect_modified_state(cmd, sig, false);
               return;
            }
            static volatile LONG warned_hk_state_fail;
            if (InterlockedIncrement(&warned_hk_state_fail) <= 8) {
               aurora_d3d12_log(
                  "ExecuteIndirect: hk_CmdDrawIndirectStateAURORA refused "
                  "(line=%u op=%d max=%u stride=%u op_off=%u copies=%u cnt=%u vm=0x%x)",
                  fail_line, (int)op_type, max_cnt, stride, op_off, info.num_push_copies,
                  has_cnt ? 1u : 0u, vm);
            }
         }
      }

      if (execute_indirect_state_dgc(cmd, sig, op_type, op_off, MaxCount,
                                     arg_res, arg_off, cnt_res, cnt_off, has_cnt))
         return;

      static volatile LONG warned_gpu_dgc;
      if (InterlockedExchange(&warned_gpu_dgc, 1) == 0)
         aurora_d3d12_log("ExecuteIndirect: GPU-written state-changing indirect "
                          "buffer uses tokens unsupported by DGC; skipping (op=%d args=%u stride=%u)",
                          (int)op_type, sig->num_args, sig->byte_stride);
      const bool is_compute_op =
         (op_type == D3D12DDI_INDIRECT_ARGUMENT_TYPE_DISPATCH ||
          op_type == D3D12DDI_INDIRECT_ARGUMENT_TYPE_DISPATCH_RAYS);
      clear_indirect_modified_state(cmd, sig, is_compute_op);
      return;
   }

   struct aurora_d3d12_device *dev = cmd->dev;
   if (op_type == D3D12DDI_INDIRECT_ARGUMENT_TYPE_DRAW) {
      uint32_t vm = 0;
      if (!cmd_resolve_view_mask(cmd, &vm))
         return;
      if (cmd->uav_bar_src_for_compute || cmd->uav_bar_src_for_gfx) {
         end_render_pass_if_active(cmd);
         flush_pending_uav_barrier_all(cmd);
      }
      flush_graphics_state(cmd);
      /* Indirect draws feed stream output like direct ones (test_vertex_id). */
      begin_xfb_if_needed(cmd);
      if (has_cnt && dev->vk_caps.draw_indirect_count) {
         dev->vkt->CmdDrawIndirectCount(cmd->vk_cmd, arg_res->vk_buffer,
                                        arg_off + op_off,
                                        cnt_res->vk_buffer, cnt_off,
                                        MaxCount, sig->byte_stride);
      } else {
         dev->vkt->CmdDrawIndirect(cmd->vk_cmd, arg_res->vk_buffer,
                                   arg_off + op_off, MaxCount, sig->byte_stride);
      }
      end_xfb_if_active(cmd);
      cmd->has_commands = true;
   } else if (op_type == D3D12DDI_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED) {
      uint32_t vm = 0;
      if (!cmd_resolve_view_mask(cmd, &vm))
         return;
      if (cmd->uav_bar_src_for_compute || cmd->uav_bar_src_for_gfx) {
         end_render_pass_if_active(cmd);
         flush_pending_uav_barrier_all(cmd);
      }
      flush_graphics_state(cmd);
      begin_xfb_if_needed(cmd);
      if (has_cnt && dev->vk_caps.draw_indirect_count) {
         dev->vkt->CmdDrawIndexedIndirectCount(cmd->vk_cmd, arg_res->vk_buffer,
                                               arg_off + op_off,
                                               cnt_res->vk_buffer, cnt_off,
                                               MaxCount, sig->byte_stride);
      } else {
         dev->vkt->CmdDrawIndexedIndirect(cmd->vk_cmd, arg_res->vk_buffer,
                                          arg_off + op_off, MaxCount,
                                          sig->byte_stride);
      }
      end_xfb_if_active(cmd);
      cmd->has_commands = true;
   } else if (op_type == D3D12DDI_INDIRECT_ARGUMENT_TYPE_DISPATCH) {
      if (!cmd->pso || !cmd->pso->is_compute || !cmd->pso->vk_pipeline)
         return;
      end_render_pass_if_active(cmd);
      flush_pending_clears(cmd);
      flush_pending_uav_barrier_for_compute(cmd);
      /* Vulkan has no DispatchIndirectCount: honor the count buffer by
       * zeroing the commands past it in a copy of the arguments. */
      VkBuffer disp_buf = arg_res->vk_buffer;
      uint64_t disp_off = arg_off + op_off;
      if (has_cnt) {
         uint64_t clamped_off = 0;
         VkBuffer clamped = clamp_indirect_args_by_count(
            cmd, arg_res->vk_buffer, arg_off + op_off, sig->byte_stride,
            MaxCount, 3u, cnt_res->vk_buffer, cnt_off, &clamped_off);
         if (clamped) {
            disp_buf = clamped;
            disp_off = clamped_off;
         }
      }
      dev->vkt->CmdBindPipeline(cmd->vk_cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                cmd->pso->vk_pipeline);
      flush_bindings_and_push_constants(cmd, true);
      for (UINT i = 0; i < MaxCount; i++) {
         dev->vkt->CmdDispatchIndirect(cmd->vk_cmd, disp_buf,
                                       disp_off + (uint64_t)i * sig->byte_stride);
      }
      cmd->pending_compute_uav_write = true;
      cmd->has_commands = true;
   } else if (op_type == D3D12DDI_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH &&
              dev->vk_caps.ext_mesh_shader) {
      uint32_t vm = 0;
      if (!cmd_resolve_view_mask(cmd, &vm))
         return;
      if (cmd->uav_bar_src_for_compute || cmd->uav_bar_src_for_gfx) {
         end_render_pass_if_active(cmd);
         flush_pending_uav_barrier_all(cmd);
      }
      flush_graphics_state(cmd);
      if (has_cnt && dev->vk_caps.draw_indirect_count) {
         dev->vkt->CmdDrawMeshTasksIndirectCountEXT(
            cmd->vk_cmd, arg_res->vk_buffer, arg_off + op_off,
            cnt_res->vk_buffer, cnt_off, MaxCount, sig->byte_stride);
      } else {
         dev->vkt->CmdDrawMeshTasksIndirectEXT(
            cmd->vk_cmd, arg_res->vk_buffer, arg_off + op_off,
            MaxCount, sig->byte_stride);
      }
      cmd->has_commands = true;
   } else if (op_type == D3D12DDI_INDIRECT_ARGUMENT_TYPE_DISPATCH_RAYS &&
              arg_res->gpu_va) {
      aurora_d3d12_rt_execute_indirect(cmd, arg_res->gpu_va + arg_off + op_off,
                                       MaxCount, sig->byte_stride, has_cnt);
   }
}

/* =========================================================================
 * Queries & Predication
 * ========================================================================= */
/* D3D12 queries need no explicit reset: issuing one (BeginQuery, or EndQuery
 * of a timestamp) restarts it. Vulkan resets outside a render pass, so the
 * driver's implicit render pass ends first; inside an application render pass
 * (BeginRenderPass) the query is used as is. */
static bool
query_reset_range_before_use(struct aurora_d3d12_cmdlist *cmd,
                             struct aurora_d3d12_query_heap *qh,
                             UINT First, UINT Count)
{
   if (cmd->in_explicit_render_pass || Count == 0)
      return false;
   end_render_pass_if_active(cmd);
   flush_pending_clears(cmd);
   flush_pending_uav_barrier_all(cmd);
   cmd->dev->vkt->CmdResetQueryPool(cmd->vk_cmd, qh->vk_pool, First, Count);
   if (qh->vk_mesh_prims_pool)
      cmd->dev->vkt->CmdResetQueryPool(cmd->vk_cmd, qh->vk_mesh_prims_pool,
                                       First, Count);
   return true;
}

static VOID APIENTRY
aurora_d3d12_BeginQuery(D3D12DDI_HCOMMANDLIST hCmd, D3D12DDI_HQUERYHEAP hQH,
                        D3D12DDI_QUERY_TYPE Type, UINT Index)
{
   struct aurora_d3d12_cmdlist *cmd =
      (struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate;
   struct aurora_d3d12_query_heap *qh =
      (struct aurora_d3d12_query_heap *)hQH.pDrvPrivate;
   if (!cmd || !cmd->vk_cmd || !qh || !qh->vk_pool || Index >= qh->count)
      return;
   if (Type == D3D12DDI_QUERY_TYPE_TIMESTAMP)
      return;

   /* Always record a GPU-side query reset before BeginQuery so reusable
    * command lists (executed multiple times) and command lists submitted out
    * of recording order always start from a clean, zeroed query slot. */
   query_reset_range_before_use(cmd, qh, Index, 1);
   if (Type >= D3D12DDI_QUERY_TYPE_SO_STATISTICS_STREAM0 &&
       Type <= D3D12DDI_QUERY_TYPE_SO_STATISTICS_STREAM3) {
      if (qh->vk_type != VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT)
         return;
      uint32_t stream = (uint32_t)(Type - D3D12DDI_QUERY_TYPE_SO_STATISTICS_STREAM0);
      cmd->dev->vkt->CmdBeginQueryIndexedEXT(cmd->vk_cmd, qh->vk_pool, Index, 0, stream);
   } else {
      /* BINARY_OCCLUSION is collapsed to 0/1 at resolve time, so only the
       * counting query needs exact sample counts. */
      VkQueryControlFlags flags = (Type == D3D12DDI_QUERY_TYPE_OCCLUSION &&
                                   cmd->dev->vk_caps.occlusion_query_precise)
                                     ? VK_QUERY_CONTROL_PRECISE_BIT : 0;
      cmd->dev->vkt->CmdBeginQuery(cmd->vk_cmd, qh->vk_pool, Index, flags);
      if (qh->vk_mesh_prims_pool)
         cmd->dev->vkt->CmdBeginQuery(cmd->vk_cmd, qh->vk_mesh_prims_pool,
                                      Index, 0);
   }
   cmd->has_commands = true;
}

static VOID APIENTRY
aurora_d3d12_EndQuery(D3D12DDI_HCOMMANDLIST hCmd, D3D12DDI_HQUERYHEAP hQH,
                      D3D12DDI_QUERY_TYPE Type, UINT Index)
{
   struct aurora_d3d12_cmdlist *cmd =
      (struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate;
   struct aurora_d3d12_query_heap *qh =
      (struct aurora_d3d12_query_heap *)hQH.pDrvPrivate;
   if (!cmd || !cmd->vk_cmd || !qh || !qh->vk_pool || Index >= qh->count)
      return;

   if (Type == D3D12DDI_QUERY_TYPE_TIMESTAMP) {
      /* CreateQueryHeap already host-reset all slots and Honeykrisp
       * CmdWriteTimestamp2 unconditionally overwrites the 64-bit timestamp
       * cell (with no separate availability word and supporting in-render-pass
       * stamps natively), so avoid breaking the active TBDR render pass or
       * dispatching a redundant compute reset. */
      if (!cmd->dev->vk_caps.host_query_reset)
         query_reset_range_before_use(cmd, qh, Index, 1);
      cmd->dev->vkt->CmdWriteTimestamp2(cmd->vk_cmd,
                                        VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                        qh->vk_pool, Index);
   } else {
      /* BeginQuery ended any implicit render pass to reset the query slot, so
       * EndQuery must also end any implicit render pass opened in between so
       * Begin/EndQuery always execute at the same render-pass nesting level
       * (explicit BeginRenderPass scopes remain untouched). */
      end_render_pass_if_active(cmd);
      if (Type >= D3D12DDI_QUERY_TYPE_SO_STATISTICS_STREAM0 &&
          Type <= D3D12DDI_QUERY_TYPE_SO_STATISTICS_STREAM3) {
         if (qh->vk_type != VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT)
            return;
         uint32_t stream = (uint32_t)(Type - D3D12DDI_QUERY_TYPE_SO_STATISTICS_STREAM0);
         cmd->dev->vkt->CmdEndQueryIndexedEXT(cmd->vk_cmd, qh->vk_pool, Index, stream);
      } else {
         cmd->dev->vkt->CmdEndQuery(cmd->vk_cmd, qh->vk_pool, Index);
         if (qh->vk_mesh_prims_pool)
            cmd->dev->vkt->CmdEndQuery(cmd->vk_cmd, qh->vk_mesh_prims_pool,
                                       Index);
      }
   }
   cmd->has_commands = true;
}

/* D3D12 BINARY_OCCLUSION resolves to exactly 0 or 1; Vulkan occlusion
 * queries report a sample count (or any non-zero value when imprecise). */
static void
collapse_binary_occlusion(struct aurora_d3d12_cmdlist *cmd,
                          struct aurora_d3d12_resource *dst,
                          UINT64 DstOff, UINT Count)
{
   struct aurora_d3d12_device *dev = cmd->dev;
   if (!ensure_uav_clear_pipelines(dev) || !dev->uav_clear.pipe_query_binary) {
      aurora_d3d12_log("ResolveQueryData: BINARY_OCCLUSION fixup pipeline "
                       "unavailable; results stay sample counts");
      return;
   }
   VkDescriptorSet dset = alloc_dset(dev, cmd->alloc, dev->uav_clear.dsl_buf,
                                     false, 0, 1);
   if (!dset)
      return;
   VkDescriptorBufferInfo bi = {
      .buffer = dst->vk_buffer, .offset = 0, .range = VK_WHOLE_SIZE,
   };
   VkWriteDescriptorSet w = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = dset, .dstBinding = 0, .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .pBufferInfo = &bi,
   };
   dev->vkt->UpdateDescriptorSets(dev->vk_device, 1, &w, 0, NULL);

   struct {
      uint32_t first_word;
      uint32_t count;
      uint32_t stride_words;
      uint32_t pad;
   } pc = {
      .first_word = (uint32_t)(DstOff / 4u),
      .count = Count,
      .stride_words = 2u,
      .pad = 0,
   };

   /* The query copy's writes must land before the shader reads them, and the
    * shader's writes before anything later in the list reads the buffer. */
   emit_full_memory_barrier(cmd);
   dev->vkt->CmdBindPipeline(cmd->vk_cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                             dev->uav_clear.pipe_query_binary);
   dev->vkt->CmdBindDescriptorSets(cmd->vk_cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                   dev->uav_clear.layout_buf, 0, 1, &dset, 0, NULL);
   cmd->bound_dsets[1].layout = VK_NULL_HANDLE;
   cmd->bound_dsets[1].set0_pso = NULL;
   dev->vkt->CmdPushConstants(cmd->vk_cmd, dev->uav_clear.layout_buf,
                              VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
   dev->vkt->CmdDispatch(cmd->vk_cmd, (Count + 63u) / 64u, 1, 1);
   emit_full_memory_barrier(cmd);
}

static VOID APIENTRY
aurora_d3d12_ResolveQueryData(D3D12DDI_HCOMMANDLIST hCmd, D3D12DDI_HQUERYHEAP hQH,
                              D3D12DDI_QUERY_TYPE Type, UINT Start, UINT Count,
                              D3D12DDI_HRESOURCE hDst, UINT64 DstOff)
{
   struct aurora_d3d12_cmdlist *cmd =
      (struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate;
   struct aurora_d3d12_query_heap *qh =
      (struct aurora_d3d12_query_heap *)hQH.pDrvPrivate;
   struct aurora_d3d12_resource *dst =
      (struct aurora_d3d12_resource *)hDst.pDrvPrivate;
   if (!cmd || !cmd->vk_cmd || !qh || !qh->vk_pool || !dst || !dst->vk_buffer ||
       Count == 0 || Start >= qh->count || Count > qh->count - Start)
      return;

   end_render_pass_if_active(cmd);
   flush_pending_clears(cmd);
   flush_pending_uav_barrier_all(cmd);

   VkDeviceSize stride = 8;
   if (Type == D3D12DDI_QUERY_TYPE_PIPELINE_STATISTICS)
      stride = 11 * 8;
   else if (Type == D3D12DDI_QUERY_TYPE_PIPELINE_STATISTICS1)
      stride = 14 * 8;
   else if (Type >= D3D12DDI_QUERY_TYPE_SO_STATISTICS_STREAM0 &&
            Type <= D3D12DDI_QUERY_TYPE_SO_STATISTICS_STREAM3)
      stride = 16;

   /* No VK_QUERY_RESULT_WAIT_BIT: D3D12 resolves on queue order alone and a
    * never-issued query must not stall the GPU (the AGX3 copy kernel polls
    * availability when WAIT is set). Vulkan leaves an unavailable query's
    * slot untouched, but D3D12 resolves a never-issued query to zero
    * (test_resolve_non_issued_query_data), so clear the range first. */
   const VkDeviceSize span = stride * (VkDeviceSize)Count;
   aurora_d3d12_resource_note_gpu_write(dst, DstOff, span);
   if ((DstOff & 3u) == 0 && DstOff < dst->vk_buffer_size &&
       span <= dst->vk_buffer_size - DstOff) {
      cmd->dev->vkt->CmdFillBuffer(cmd->vk_cmd, dst->vk_buffer, DstOff, span, 0);
      emit_full_memory_barrier(cmd);
   }
   cmd->dev->vkt->CmdCopyQueryPoolResults(
      cmd->vk_cmd, qh->vk_pool, Start, Count,
      dst->vk_buffer, DstOff, stride, VK_QUERY_RESULT_64_BIT);
   if (Type == D3D12DDI_QUERY_TYPE_PIPELINE_STATISTICS1 &&
       qh->vk_mesh_prims_pool) {
      cmd->dev->vkt->CmdCopyQueryPoolResults(
         cmd->vk_cmd, qh->vk_mesh_prims_pool, Start, Count,
         dst->vk_buffer, DstOff + 13u * 8u, stride, VK_QUERY_RESULT_64_BIT);
   }

   if (Type == D3D12DDI_QUERY_TYPE_BINARY_OCCLUSION &&
       qh->vk_type == VK_QUERY_TYPE_OCCLUSION && (DstOff & 7u) == 0 &&
       DstOff / 4u <= UINT32_MAX)
      collapse_binary_occlusion(cmd, dst, DstOff, Count);
   cmd->has_commands = true;
}

static bool
alloc_pred_scratch_slot(struct aurora_d3d12_cmdalloc *alloc,
                        VkBuffer *out_buf, uint64_t *out_off)
{
   if (!alloc || !alloc->dev || !alloc->dev->hk_ready)
      return false;
   struct aurora_d3d12_device *dev = alloc->dev;
   AcquireSRWLockExclusive(&alloc->lock);
   if (!alloc->pred_scratch_buf) {
      VkBufferCreateInfo bci = {
         .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
         .size = 4096u,
         .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                  VK_BUFFER_USAGE_CONDITIONAL_RENDERING_BIT_EXT,
         .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
      };
      VkBuffer buf = VK_NULL_HANDLE;
      if (dev->vkt->CreateBuffer(dev->vk_device, &bci, NULL, &buf) == VK_SUCCESS) {
         VkMemoryRequirements mr;
         dev->vkt->GetBufferMemoryRequirements(dev->vk_device, buf, &mr);
         VkMemoryAllocateInfo mai = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            .allocationSize = mr.size < 4096u ? 4096u : mr.size,
            .memoryTypeIndex = dev->mem_type_device,
         };
         VkDeviceMemory mem = VK_NULL_HANDLE;
         if (dev->vkt->AllocateMemory(dev->vk_device, &mai, NULL, &mem) == VK_SUCCESS &&
             dev->vkt->BindBufferMemory(dev->vk_device, buf, mem, 0) == VK_SUCCESS) {
            alloc->pred_scratch_buf = buf;
            alloc->pred_scratch_mem = mem;
         } else {
            if (mem) dev->vkt->FreeMemory(dev->vk_device, mem, NULL);
            dev->vkt->DestroyBuffer(dev->vk_device, buf, NULL);
         }
      }
   }
   bool ok = (alloc->pred_scratch_buf != VK_NULL_HANDLE);
   if (ok) {
      uint32_t slot = alloc->pred_scratch_slot++ % 512u;
      *out_buf = alloc->pred_scratch_buf;
      *out_off = (uint64_t)slot * 8u;
   }
   ReleaseSRWLockExclusive(&alloc->lock);
   return ok;
}

static VOID APIENTRY
aurora_d3d12_SetPredication(D3D12DDI_HCOMMANDLIST hCmd, D3D12DDI_HRESOURCE hBuf,
                            UINT64 Off, D3D12DDI_PREDICATION_OP Op)
{
   struct aurora_d3d12_cmdlist *cmd =
      (struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate;
   if (!cmd || !cmd->vk_cmd || !cmd->dev->vk_caps.ext_conditional_rendering)
      return;

   if (cmd->conditional_active) {
      cmd->dev->vkt->CmdEndConditionalRenderingEXT(cmd->vk_cmd);
      cmd->conditional_active = false;
   }
   struct aurora_d3d12_resource *buf =
      (struct aurora_d3d12_resource *)hBuf.pDrvPrivate;
   if (buf && buf->vk_buffer) {
      flush_pending_uav_barrier_all(cmd);
      struct aurora_d3d12_device *dev = cmd->dev;
      VkBuffer cr_buf = buf->vk_buffer;
      uint64_t cr_off = Off;

      /* D3D12 predicates are 64-bit values latched at SetPredication time,
       * while VK_EXT_conditional_rendering reads a live 32-bit word. Copy the
       * 64-bit word into an allocator scratch slot and collapse (lo|hi)!=0 ->
       * 0/1 with pipe_query_binary (test_conditional_rendering:4422,4454). */
      VkBuffer scratch_buf = VK_NULL_HANDLE;
      uint64_t scratch_off = 0;
      if (!cmd->in_explicit_render_pass &&
          cmd->qclass != AURORA_QCLASS_COPY &&
          cmd->qclass != AURORA_QCLASS_VIDEO_DECODE &&
          cmd->qclass != AURORA_QCLASS_VIDEO_ENCODE &&
          Off + 8u <= buf->vk_buffer_size && cmd->alloc &&
          ensure_uav_clear_pipelines(dev) && dev->uav_clear.pipe_query_binary &&
          alloc_pred_scratch_slot(cmd->alloc, &scratch_buf, &scratch_off)) {
         VkDescriptorSet dset = alloc_dset(dev, cmd->alloc, dev->uav_clear.dsl_buf,
                                           false, 0, 1);
         if (dset) {
            end_render_pass_if_active(cmd);
            emit_full_memory_barrier(cmd);
            VkBufferCopy copy = {
               .srcOffset = Off,
               .dstOffset = scratch_off,
               .size = 8u,
            };
            dev->vkt->CmdCopyBuffer(cmd->vk_cmd, buf->vk_buffer, scratch_buf, 1, &copy);
            emit_full_memory_barrier(cmd);

            VkDescriptorBufferInfo bi = {
               .buffer = scratch_buf, .offset = 0, .range = VK_WHOLE_SIZE,
            };
            VkWriteDescriptorSet w = {
               .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
               .dstSet = dset, .dstBinding = 0, .descriptorCount = 1,
               .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
               .pBufferInfo = &bi,
            };
            dev->vkt->UpdateDescriptorSets(dev->vk_device, 1, &w, 0, NULL);

            struct {
               uint32_t first_word;
               uint32_t count;
               uint32_t stride_words;
               uint32_t pad;
            } pc = {
               .first_word = (uint32_t)(scratch_off / 4u),
               .count = 1u,
               .stride_words = 2u,
               .pad = 0u,
            };
            dev->vkt->CmdBindPipeline(cmd->vk_cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                      dev->uav_clear.pipe_query_binary);
            dev->vkt->CmdBindDescriptorSets(cmd->vk_cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                            dev->uav_clear.layout_buf, 0, 1, &dset, 0, NULL);
            cmd->bound_dsets[1].layout = VK_NULL_HANDLE;
   cmd->bound_dsets[1].set0_pso = NULL;
            dev->vkt->CmdPushConstants(cmd->vk_cmd, dev->uav_clear.layout_buf,
                                       VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            dev->vkt->CmdDispatch(cmd->vk_cmd, 1, 1, 1);
            emit_full_memory_barrier(cmd);

            cr_buf = scratch_buf;
            cr_off = scratch_off;
         }
      }

      /* D3D12 EQUAL_ZERO skips when value == 0 (renders when != 0 => flags = 0).
       * D3D12 NOT_EQUAL_ZERO skips when != 0 (renders when == 0 => INVERTED). */
      VkConditionalRenderingBeginInfoEXT cr = {
         .sType = VK_STRUCTURE_TYPE_CONDITIONAL_RENDERING_BEGIN_INFO_EXT,
         .buffer = cr_buf,
         .offset = cr_off,
         .flags = (Op == D3D12DDI_PREDICATION_OP_NOT_EQUAL_ZERO)
                     ? VK_CONDITIONAL_RENDERING_INVERTED_BIT_EXT : 0,
      };
      cmd->dev->vkt->CmdBeginConditionalRenderingEXT(cmd->vk_cmd, &cr);
      cmd->conditional_active = true;
      cmd->has_commands = true;
   }
}

/* =========================================================================
 * Modern CmdList Ops (0027 SamplePositions, 0032 WriteBufferImmediate,
 * 0033 ViewInstanceMask, 0043/0053 Render Passes, 0051 Present)
 * ========================================================================= */
static VOID APIENTRY
aurora_d3d12_SetSamplePositions_0027(D3D12DDI_HCOMMANDLIST hCmd,
                                     UINT NumSamplesPerPixel,
                                     UINT NumPixels,
                                     D3D12DDI_SAMPLE_POSITION *pSamplePositions)
{
   struct aurora_d3d12_cmdlist *cmd =
      (struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate;
   if (!cmd)
      return;
   if (NumSamplesPerPixel == 0 || NumPixels == 0 || !pSamplePositions) {
      cmd->has_sample_locations = false;
      cmd->gfx_dirty |= AURORA_GFX_DIRTY_SAMPLE_LOC;
      return;
   }
   uint32_t total = NumSamplesPerPixel * NumPixels;
   if (total > 16u) total = 16u;
   for (uint32_t i = 0; i < total; i++) {
      cmd->sample_loc_coords[i].x = ((float)pSamplePositions[i].X + 8.0f) / 16.0f;
      cmd->sample_loc_coords[i].y = ((float)pSamplePositions[i].Y + 8.0f) / 16.0f;
   }
   cmd->sample_locations = (VkSampleLocationsInfoEXT){
      .sType = VK_STRUCTURE_TYPE_SAMPLE_LOCATIONS_INFO_EXT,
      .sampleLocationsPerPixel = (VkSampleCountFlagBits)NumSamplesPerPixel,
      .sampleLocationGridSize = (NumPixels == 4) ? (VkExtent2D){ 2, 2 }
                                                 : (VkExtent2D){ 1, 1 },
      .sampleLocationsCount = total,
      .pSampleLocations = cmd->sample_loc_coords,
   };
   cmd->has_sample_locations = true;
   cmd->gfx_dirty |= AURORA_GFX_DIRTY_SAMPLE_LOC;
}

static VOID APIENTRY
aurora_d3d12_WriteBufferImmediate_0032(
   D3D12DDI_HCOMMANDLIST hCmd,
   UINT Count,
   CONST D3D12DDI_WRITEBUFFERIMMEDIATE_PARAMETER_0032 *pParams,
   CONST D3D12DDI_WRITEBUFFERIMMEDIATE_MODE_0032 *pModes)
{
   struct aurora_d3d12_cmdlist *cmd =
      (struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate;
   if (!cmd || !cmd->vk_cmd || !pParams || Count == 0)
      return;

   end_render_pass_if_active(cmd);
   flush_pending_uav_barrier_all(cmd);
   struct aurora_d3d12_device *dev = cmd->dev;
   for (UINT i = 0; i < Count; i++) {
      uint64_t off = 0;
      struct aurora_d3d12_resource *res =
         aurora_d3d12_find_resource_by_va(dev, pParams[i].Dst, &off);
      if (!res || !res->vk_buffer)
         continue;
      aurora_d3d12_resource_note_gpu_write(res, off, sizeof(uint32_t));
      if (dev->vk_caps.ext_buffer_marker) {
         D3D12DDI_WRITEBUFFERIMMEDIATE_MODE_0032 mode =
            pModes ? pModes[i] : D3D12DDI_WRITEBUFFERIMMEDIATE_MODE_DEFAULT;
         VkPipelineStageFlagBits2 stage =
            (mode == D3D12DDI_WRITEBUFFERIMMEDIATE_MODE_MARKER_IN)
               ? VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT
               : VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT;
         dev->vkt->CmdWriteBufferMarker2AMD(cmd->vk_cmd, stage, res->vk_buffer,
                                            off, pParams[i].Value);
      } else {
         dev->vkt->CmdFillBuffer(cmd->vk_cmd, res->vk_buffer, off, 4,
                                 pParams[i].Value);
      }
      cmd->has_commands = true;
   }
}

static VOID APIENTRY
aurora_d3d12_SetViewInstanceMask_0033(D3D12DDI_HCOMMANDLIST hCmd, UINT Mask)
{
   struct aurora_d3d12_cmdlist *cmd =
      (struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate;
   if (!cmd) return;
   if (cmd->type == D3D12DDI_COMMAND_LIST_TYPE_BUNDLE) {
      struct aurora_d3d12_bundle_op op = {
         .kind = AURORA_BOP_SET_VIEW_INSTANCE_MASK, .view_mask = { Mask },
      };
      push_bundle_op(cmd, &op);
      return;
   }
   cmd->view_instance_mask = Mask & 0xFu;
   cmd->gfx_dirty |= AURORA_GFX_DIRTY_PIPE;
}

static void
push_rp_resolve(struct aurora_d3d12_cmdlist *cmd,
                const D3D12DDI_RENDER_PASS_ENDING_ACCESS_RESOLVE_PARAMETERS_0053 *rp)
{
   if (!cmd || !rp || !rp->hSrcResource.pDrvPrivate || !rp->hDstResource.pDrvPrivate)
      return;
   UINT cnt = rp->SubresourceCount ? rp->SubresourceCount : 1u;
   for (UINT i = 0; i < cnt; i++) {
      if (cmd->rp_resolve_count == cmd->rp_resolve_cap) {
         uint32_t ncap = cmd->rp_resolve_cap ? cmd->rp_resolve_cap * 2u : 8u;
         struct aurora_d3d12_rp_resolve *arr =
            (struct aurora_d3d12_rp_resolve *)realloc(
               cmd->rp_resolves, ncap * sizeof(*arr));
         if (!arr)
            return;
         cmd->rp_resolves = arr;
         cmd->rp_resolve_cap = ncap;
      }
      struct aurora_d3d12_rp_resolve *dst = &cmd->rp_resolves[cmd->rp_resolve_count++];
      memset(dst, 0, sizeof(*dst));
      dst->src_res = rp->hSrcResource;
      dst->dst_res = rp->hDstResource;
      dst->format = rp->Format;
      dst->mode = rp->ResolveMode;
      if (rp->pSubresourceParameters && i < rp->SubresourceCount) {
         dst->src_subresource = rp->pSubresourceParameters[i].SrcSubresource;
         dst->dst_subresource = rp->pSubresourceParameters[i].DstSubresource;
         dst->dst_x = rp->pSubresourceParameters[i].DstX;
         dst->dst_y = rp->pSubresourceParameters[i].DstY;
         dst->src_rect = rp->pSubresourceParameters[i].SrcRect;
      }
   }
}

static VOID APIENTRY
aurora_d3d12_BeginRenderPass_0053(
   D3D12DDI_HCOMMANDLIST hCmd,
   UINT NumRenderTargets,
   CONST D3D12DDIARG_RENDER_PASS_RENDER_TARGET_DESC_0053 *pRTs,
   CONST D3D12DDIARG_RENDER_PASS_DEPTH_STENCIL_DESC_0053 *pDS,
   D3D12DDIARG_RENDER_PASS_FLAGS_0053 Flags)
{
   (void)Flags;
   struct aurora_d3d12_cmdlist *cmd =
      (struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate;
   if (!cmd || !cmd->vk_cmd)
      return;

   end_render_pass_if_active(cmd);
   flush_pending_clears(cmd);
   flush_pending_uav_barrier_all(cmd);
   cmd->rp_resolve_count = 0;

   uint32_t n = NumRenderTargets < AURORA_D3D12_MAX_RTVS
                   ? NumRenderTargets : AURORA_D3D12_MAX_RTVS;
   cmd->num_rtvs = n;
   uint32_t w = 0, h = 0, layers = 1;
   VkRenderingAttachmentInfo colors[AURORA_D3D12_MAX_RTVS];
   memset(colors, 0, sizeof(colors));

   AcquireSRWLockShared(&cmd->dev->res_lock);
   for (uint32_t i = 0; i < n; i++) {
      const struct aurora_d3d12_descriptor *slot =
         (const struct aurora_d3d12_descriptor *)(uintptr_t)pRTs[i].cpuDescriptor.ptr;
      if (slot) {
         uint32_t shard = aurora_d3d12_desc_slot_shard(slot);
         AcquireSRWLockShared(&cmd->dev->desc_slot_locks[shard].lock);
         cmd->rtvs[i] = *slot;
         if (slot->view_ref)
            alloc_retain_view(cmd->alloc, slot->view_ref);
         if (slot->res_ref)
            alloc_retain_res_ref(cmd->alloc, slot->res_ref);
         ReleaseSRWLockShared(&cmd->dev->desc_slot_locks[shard].lock);
      } else {
         memset(&cmd->rtvs[i], 0, sizeof(cmd->rtvs[i]));
      }
   }
   cmd->has_dsv = false;
   if (pDS && pDS->cpuDescriptor.ptr) {
      const struct aurora_d3d12_descriptor *slot =
         (const struct aurora_d3d12_descriptor *)(uintptr_t)pDS->cpuDescriptor.ptr;
      uint32_t shard = aurora_d3d12_desc_slot_shard(slot);
      AcquireSRWLockShared(&cmd->dev->desc_slot_locks[shard].lock);
      cmd->dsv = *slot;
      if (slot->view_ref)
         alloc_retain_view(cmd->alloc, slot->view_ref);
      if (slot->res_ref)
         alloc_retain_res_ref(cmd->alloc, slot->res_ref);
      ReleaseSRWLockShared(&cmd->dev->desc_slot_locks[shard].lock);
      cmd->has_dsv = true;
   }
   cmd->gfx_dirty |= AURORA_GFX_DIRTY_PIPE | AURORA_GFX_DIRTY_DEPTH_BIAS |
                     AURORA_GFX_DIRTY_DS_MASKS;

   for (uint32_t i = 0; i < n; i++) {
      colors[i].sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
      const struct aurora_d3d12_descriptor *d = &cmd->rtvs[i];
      struct aurora_d3d12_resource *rt_res =
         d->res_ref ? aurora_d3d12_res_ref_live(d->res_ref) : NULL;
      if (rt_res && d->vk_image_view) {
         transition_image(cmd, rt_res, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
         if (w == 0) {
            w = mip_dim(rt_res->desc.Width, d->mip_slice);
            h = mip_dim(rt_res->desc.Height, d->mip_slice);
            layers = d->array_size ? d->array_size : 1u;
         }
         colors[i].imageView = d->vk_image_view;
         colors[i].imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
         switch (pRTs[i].BeginningAccess.Type) {
         case D3D12DDI_RENDER_PASS_BEGINNING_ACCESS_TYPE_0053_CLEAR:
            colors[i].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            aurora_d3d12_convert_rtv_clear_color(
               (DXGI_FORMAT)d->format,
               pRTs[i].BeginningAccess.Clear.ClearValue.Color,
               &colors[i].clearValue.color);
            break;
         case D3D12DDI_RENDER_PASS_BEGINNING_ACCESS_TYPE_0053_PRESERVE:
            colors[i].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
            break;
         default:
            colors[i].loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
            break;
         }
         switch (pRTs[i].EndingAccess.Type) {
         case D3D12DDI_RENDER_PASS_ENDING_ACCESS_TYPE_0053_PRESERVE:
            colors[i].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            break;
         case D3D12DDI_RENDER_PASS_ENDING_ACCESS_TYPE_0053_RESOLVE:
            /* Store MSAA attachment so EndRenderPass can execute the resolve. */
            colors[i].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            push_rp_resolve(cmd, &pRTs[i].EndingAccess.Resolve);
            break;
         default:
            colors[i].storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
            break;
         }
      } else {
         memset(&cmd->rtvs[i], 0, sizeof(cmd->rtvs[i]));
         colors[i].loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
         colors[i].storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
      }
   }

   VkRenderingAttachmentInfo d_att, s_att;
   memset(&d_att, 0, sizeof(d_att));
   memset(&s_att, 0, sizeof(s_att));
   bool bind_d = false, bind_s = false;
   if (cmd->has_dsv) {
      const struct aurora_d3d12_descriptor *d = &cmd->dsv;
      struct aurora_d3d12_resource *ds_res =
         d->res_ref ? aurora_d3d12_res_ref_live(d->res_ref) : NULL;
      if (ds_res && d->vk_image_view) {
         bool has_s = res_has_stencil_vk(ds_res);
         bool ro_d = (d->dsv_flags & D3D12DDI_CREATE_DSV_FLAG_READ_ONLY_DEPTH) != 0 &&
                     pDS->DepthBeginningAccess.Type !=
                        D3D12DDI_RENDER_PASS_BEGINNING_ACCESS_TYPE_0053_CLEAR;
         bool ro_s = has_s &&
                     (d->dsv_flags & D3D12DDI_CREATE_DSV_FLAG_READ_ONLY_STENCIL) != 0 &&
                     pDS->StencilBeginningAccess.Type !=
                        D3D12DDI_RENDER_PASS_BEGINNING_ACCESS_TYPE_0053_CLEAR;
         VkImageLayout ds_layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
         if (ro_d && (!has_s || ro_s))
            ds_layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
         else if (ro_d && has_s && !ro_s)
            ds_layout = VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL;
         else if (!ro_d && has_s && ro_s)
            ds_layout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL;

         transition_image(cmd, ds_res, ds_layout);
         if (w == 0) {
            w = mip_dim(ds_res->desc.Width, d->mip_slice);
            h = mip_dim(ds_res->desc.Height, d->mip_slice);
            layers = d->array_size ? d->array_size : 1u;
         }
         d_att.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
         d_att.imageView = d->vk_image_view;
         d_att.imageLayout = ds_layout;
         d_att.loadOp = (pDS->DepthBeginningAccess.Type ==
                         D3D12DDI_RENDER_PASS_BEGINNING_ACCESS_TYPE_0053_CLEAR)
                           ? VK_ATTACHMENT_LOAD_OP_CLEAR
                           : (pDS->DepthBeginningAccess.Type ==
                              D3D12DDI_RENDER_PASS_BEGINNING_ACCESS_TYPE_0053_PRESERVE
                                 ? VK_ATTACHMENT_LOAD_OP_LOAD
                                 : VK_ATTACHMENT_LOAD_OP_DONT_CARE);
         d_att.storeOp = ro_d
                            ? VK_ATTACHMENT_STORE_OP_NONE
                            : ((pDS->DepthEndingAccess.Type ==
                                D3D12DDI_RENDER_PASS_ENDING_ACCESS_TYPE_0053_PRESERVE ||
                                pDS->DepthEndingAccess.Type ==
                                D3D12DDI_RENDER_PASS_ENDING_ACCESS_TYPE_0053_RESOLVE)
                                  ? VK_ATTACHMENT_STORE_OP_STORE
                                  : VK_ATTACHMENT_STORE_OP_DONT_CARE);
         if (pDS->DepthEndingAccess.Type ==
             D3D12DDI_RENDER_PASS_ENDING_ACCESS_TYPE_0053_RESOLVE)
            push_rp_resolve(cmd, &pDS->DepthEndingAccess.Resolve);
         d_att.clearValue.depthStencil.depth =
            pDS->DepthBeginningAccess.Clear.ClearValue.DepthStencil.Depth;
         bind_d = (pDS->DepthBeginningAccess.Type !=
                   D3D12DDI_RENDER_PASS_BEGINNING_ACCESS_TYPE_0053_NO_ACCESS);

         if (has_s &&
             pDS->StencilBeginningAccess.Type !=
                D3D12DDI_RENDER_PASS_BEGINNING_ACCESS_TYPE_0053_NO_ACCESS) {
            s_att = d_att;
            s_att.loadOp = (pDS->StencilBeginningAccess.Type ==
                            D3D12DDI_RENDER_PASS_BEGINNING_ACCESS_TYPE_0053_CLEAR)
                              ? VK_ATTACHMENT_LOAD_OP_CLEAR
                              : (pDS->StencilBeginningAccess.Type ==
                                 D3D12DDI_RENDER_PASS_BEGINNING_ACCESS_TYPE_0053_PRESERVE
                                    ? VK_ATTACHMENT_LOAD_OP_LOAD
                                    : VK_ATTACHMENT_LOAD_OP_DONT_CARE);
            s_att.storeOp = ro_s
                               ? VK_ATTACHMENT_STORE_OP_NONE
                               : ((pDS->StencilEndingAccess.Type ==
                                   D3D12DDI_RENDER_PASS_ENDING_ACCESS_TYPE_0053_PRESERVE)
                                     ? VK_ATTACHMENT_STORE_OP_STORE
                                     : VK_ATTACHMENT_STORE_OP_DONT_CARE);
            s_att.clearValue.depthStencil.stencil =
               pDS->StencilBeginningAccess.Clear.ClearValue.DepthStencil.Stencil;
            bind_s = true;
         }
      } else {
         cmd->has_dsv = false;
      }
   }

   if (w == 0 || h == 0) { w = 16384u; h = 16384u; }

   VkRenderingInfo ri = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = { { 0, 0 }, { w, h } },
      .layerCount = layers ? layers : 1u,
      .colorAttachmentCount = n,
      .pColorAttachments = n ? colors : NULL,
      .pDepthAttachment = bind_d ? &d_att : NULL,
      .pStencilAttachment = bind_s ? &s_att : NULL,
   };
   cmd->dev->vkt->CmdBeginRendering(cmd->vk_cmd, &ri);
   ReleaseSRWLockShared(&cmd->dev->res_lock);
   cmd->in_render_pass = true;
   cmd->in_explicit_render_pass = true;
   cmd->has_commands = true;
}

static VOID APIENTRY
aurora_d3d12_EndRenderPass_0053(D3D12DDI_HCOMMANDLIST hCmd)
{
   struct aurora_d3d12_cmdlist *cmd =
      (struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate;
   if (!cmd || !cmd->vk_cmd)
      return;
   if (cmd->in_render_pass) {
      cmd->dev->vkt->CmdEndRendering(cmd->vk_cmd);
      cmd->in_render_pass = false;
      cmd->in_explicit_render_pass = false;
   }
   for (uint32_t i = 0; i < cmd->rp_resolve_count; i++) {
      struct aurora_d3d12_rp_resolve *r = &cmd->rp_resolves[i];
      bool has_rect = (r->src_rect.left != 0 || r->src_rect.top != 0 ||
                       r->src_rect.right != 0 || r->src_rect.bottom != 0);
      aurora_d3d12_ResourceResolveSubresourceRegion_0027(
         hCmd, r->dst_res, r->dst_subresource, r->dst_x, r->dst_y,
         r->src_res, r->src_subresource, has_rect ? &r->src_rect : NULL,
         r->format, r->mode);
   }
   cmd->rp_resolve_count = 0;
}

static VOID APIENTRY
aurora_d3d12_BeginRenderPass_0043(
   D3D12DDI_HCOMMANDLIST hCmd,
   UINT NumRenderTargets,
   CONST D3D12DDIARG_RENDER_PASS_RENDER_TARGET_DESC *pRTs,
   CONST D3D12DDIARG_RENDER_PASS_DEPTH_STENCIL_DESC *pDS,
   D3D12DDIARG_RENDER_PASS_UAV_ACCESS_FLAGS UavFlags)
{
   (void)UavFlags;
   /* Translate 0043 descriptors to 0053 and share implementation */
   D3D12DDIARG_RENDER_PASS_RENDER_TARGET_DESC_0053 rts[AURORA_D3D12_MAX_RTVS];
   UINT n = NumRenderTargets < AURORA_D3D12_MAX_RTVS
               ? NumRenderTargets : AURORA_D3D12_MAX_RTVS;
   memset(rts, 0, sizeof(rts));
   for (UINT i = 0; i < n; i++) {
      rts[i].cpuDescriptor = pRTs[i].cpuDescriptor;
      rts[i].BeginningAccess.Type =
         (D3D12DDI_RENDER_PASS_BEGINNING_ACCESS_TYPE_0053)pRTs[i].BeginningAccess.Type;
      rts[i].BeginningAccess.Clear.ClearValue = pRTs[i].BeginningAccess.Clear.ClearValue;
      rts[i].EndingAccess.Type =
         (D3D12DDI_RENDER_PASS_ENDING_ACCESS_TYPE_0053)pRTs[i].EndingAccess.Type;
   }
   D3D12DDIARG_RENDER_PASS_DEPTH_STENCIL_DESC_0053 ds53;
   memset(&ds53, 0, sizeof(ds53));
   if (pDS) {
      ds53.cpuDescriptor = pDS->cpuDescriptor;
      ds53.DepthBeginningAccess.Type =
         (D3D12DDI_RENDER_PASS_BEGINNING_ACCESS_TYPE_0053)pDS->DepthBeginningAccess.Type;
      ds53.DepthBeginningAccess.Clear.ClearValue =
         pDS->DepthBeginningAccess.Clear.ClearValue;
      ds53.StencilBeginningAccess.Type =
         (D3D12DDI_RENDER_PASS_BEGINNING_ACCESS_TYPE_0053)pDS->StencilBeginningAccess.Type;
      ds53.StencilBeginningAccess.Clear.ClearValue =
         pDS->StencilBeginningAccess.Clear.ClearValue;
      ds53.DepthEndingAccess.Type =
         (D3D12DDI_RENDER_PASS_ENDING_ACCESS_TYPE_0053)pDS->DepthEndingAccess.Type;
      ds53.StencilEndingAccess.Type =
         (D3D12DDI_RENDER_PASS_ENDING_ACCESS_TYPE_0053)pDS->StencilEndingAccess.Type;
   }
   aurora_d3d12_BeginRenderPass_0053(hCmd, n, n ? rts : NULL,
                                     pDS ? &ds53 : NULL,
                                     D3D12DDI_RENDER_PASS_FLAG_0053_NONE);
}

static bool
present_cmd_has_pending_work(const struct aurora_d3d12_cmdlist *cmd)
{
   return cmd && cmd->vk_cmd &&
          (cmd->has_commands || cmd->in_render_pass ||
           cmd->num_pending_clears > 0 ||
           cmd->uav_bar_src_for_compute != 0 ||
           cmd->uav_bar_src_for_gfx != 0);
}

static VOID APIENTRY
aurora_d3d12_Present_0003(D3D12DDI_HCOMMANDLIST hCmd,
                          D3D12DDI_HCOMMANDQUEUE hQueue,
                          CONST D3D12DDIARG_PRESENT_0001 *pArgs,
                          D3D12DDI_PRESENT_0003 *pOut)
{
   struct aurora_d3d12_cmdlist *cmd =
      (struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate;
   struct aurora_d3d12_queue *q =
      (struct aurora_d3d12_queue *)hQueue.pDrvPrivate;
   if (!pArgs || !pOut)
      return;

   memset(pOut, 0, sizeof(*pOut));
   if (q)
      pOut->hContext = q->wddm_ctx_handle;

   if (pArgs->SurfacesToPresent > 0 && pArgs->phSurfacesToPresent) {
      struct aurora_d3d12_resource *src =
         (struct aurora_d3d12_resource *)
            pArgs->phSurfacesToPresent[0].hSurface.pDrvPrivate;
      if (src) {
         pOut->hSrcAllocation = src->km_alloc;
         if (src->vk_image && present_cmd_has_pending_work(cmd)) {
            end_render_pass_if_active(cmd);
            flush_pending_clears(cmd);
            flush_pending_uav_barrier_all(cmd);
            transition_image(cmd, src, VK_IMAGE_LAYOUT_GENERAL);
            cmd->has_commands = true;
            cmd->is_present_cmd = true;
            pOut->AddedGpuWork = TRUE;
         }
      }
   }
   if (!pOut->AddedGpuWork && q) {
      aurora_d3d12_queue_sync_pending(q);
   }
   if (pArgs->hDstResource.pDrvPrivate) {
      struct aurora_d3d12_resource *dst =
         (struct aurora_d3d12_resource *)pArgs->hDstResource.pDrvPrivate;
      pOut->hDstAllocation = dst->km_alloc;
   }
}

static VOID APIENTRY
aurora_d3d12_Present_0028(D3D12DDI_HCOMMANDLIST hCmd,
                          D3D12DDI_HCOMMANDQUEUE hQueue,
                          CONST D3D12DDIARG_PRESENT_0001 *pArgs,
                          D3D12DDI_PRESENT_0028 *pOut)
{
   struct aurora_d3d12_cmdlist *cmd =
      (struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate;
   struct aurora_d3d12_queue *q =
      (struct aurora_d3d12_queue *)hQueue.pDrvPrivate;
   if (!pArgs || !pOut)
      return;

   memset(pOut, 0, sizeof(*pOut));
   if (q)
      pOut->hContext = q->wddm_ctx_handle;

   if (pArgs->SurfacesToPresent > 0 && pArgs->phSurfacesToPresent) {
      struct aurora_d3d12_resource *src =
         (struct aurora_d3d12_resource *)
            pArgs->phSurfacesToPresent[0].hSurface.pDrvPrivate;
      if (src) {
         pOut->hSrcAllocation = src->km_alloc;
         if (src->vk_image && present_cmd_has_pending_work(cmd)) {
            end_render_pass_if_active(cmd);
            flush_pending_clears(cmd);
            flush_pending_uav_barrier_all(cmd);
            transition_image(cmd, src, VK_IMAGE_LAYOUT_GENERAL);
            cmd->has_commands = true;
            cmd->is_present_cmd = true;
            pOut->AddedGpuWork = TRUE;
         }
      }
   }
   if (!pOut->AddedGpuWork && q) {
      aurora_d3d12_queue_sync_pending(q);
   }
   if (pArgs->hDstResource.pDrvPrivate) {
      struct aurora_d3d12_resource *dst =
         (struct aurora_d3d12_resource *)pArgs->hDstResource.pDrvPrivate;
      pOut->hDstAllocation = dst->km_alloc;
   }
}

static VOID APIENTRY
aurora_d3d12_Present_0051(D3D12DDI_HCOMMANDLIST hCmd,
                          D3D12DDI_HCOMMANDQUEUE hQueue,
                          CONST D3D12DDIARG_PRESENT_0001 *pArgs,
                          D3D12DDI_PRESENT_0051 *pOut,
                          D3D12DDI_PRESENT_CONTEXTS_0051 *pContexts,
                          D3D12DDI_PRESENT_HWQUEUES_0051 *pHwQueues)
{
   struct aurora_d3d12_cmdlist *cmd =
      (struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate;
   struct aurora_d3d12_queue *q =
      (struct aurora_d3d12_queue *)hQueue.pDrvPrivate;
   if (!pArgs || !pOut)
      return;

   memset(pOut, 0, sizeof(*pOut));
   if (pContexts) {
      memset(pContexts, 0, sizeof(*pContexts));
      if (q) pContexts->hContext = q->wddm_ctx_handle;
   }
   if (pHwQueues)
      memset(pHwQueues, 0, sizeof(*pHwQueues));

   if (pArgs->SurfacesToPresent > 0 && pArgs->phSurfacesToPresent) {
      struct aurora_d3d12_resource *src =
         (struct aurora_d3d12_resource *)
            pArgs->phSurfacesToPresent[0].hSurface.pDrvPrivate;
      if (src) {
         pOut->BroadcastSrcAllocation[0] = src->km_alloc;
         if (src->vk_image && present_cmd_has_pending_work(cmd)) {
            end_render_pass_if_active(cmd);
            flush_pending_clears(cmd);
            flush_pending_uav_barrier_all(cmd);
            transition_image(cmd, src, VK_IMAGE_LAYOUT_GENERAL);
            cmd->has_commands = true;
            cmd->is_present_cmd = true;
            pOut->AddedGpuWork = TRUE;
         }
      }
   }
   if (!pOut->AddedGpuWork && q) {
      aurora_d3d12_queue_sync_pending(q);
   }
   if (pArgs->hDstResource.pDrvPrivate) {
      struct aurora_d3d12_resource *dst =
         (struct aurora_d3d12_resource *)pArgs->hDstResource.pDrvPrivate;
      pOut->BroadcastDstAllocation[0] = dst->km_alloc;
   }
}

/* =========================================================================
 * State Setters (Bundle-Aware) & ExecuteBundle Replay
 * ========================================================================= */
static VOID APIENTRY
aurora_d3d12_SetPipelineState(D3D12DDI_HCOMMANDLIST hCmd,
                              D3D12DDI_HPIPELINESTATE hPSO)
{
   struct aurora_d3d12_cmdlist *cmd =
      (struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate;
   if (!cmd) return;
   struct aurora_d3d12_pso *pso = (struct aurora_d3d12_pso *)hPSO.pDrvPrivate;
   if (cmd->type == D3D12DDI_COMMAND_LIST_TYPE_BUNDLE) {
      struct aurora_d3d12_bundle_op op = { .kind = AURORA_BOP_SET_PSO, .pso = { pso } };
      push_bundle_op(cmd, &op);
      return;
   }
   if (cmd->pso != pso) {
      cmd->pso = pso;
      cmd->gfx_dirty |= AURORA_GFX_DIRTY_PIPE | AURORA_GFX_DIRTY_DEPTH_BIAS |
                        AURORA_GFX_DIRTY_DS_MASKS | AURORA_GFX_DIRTY_TOPO |
                        AURORA_GFX_DIRTY_VB | AURORA_GFX_DIRTY_PRIM_RESTART |
                        AURORA_GFX_DIRTY_CONS_RAST | AURORA_GFX_DIRTY_DEPTH_BOUNDS;
   }
}

static VOID APIENTRY
aurora_d3d12_SetDescriptorHeaps(D3D12DDI_HCOMMANDLIST hCmd, UINT Num,
                                D3D12DDI_HDESCRIPTORHEAP *pHeaps)
{
   struct aurora_d3d12_cmdlist *cmd =
      (struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate;
   if (!cmd) return;
   struct aurora_d3d12_desc_heap *cbv = NULL, *samp = NULL;
   for (UINT i = 0; i < Num; i++) {
      struct aurora_d3d12_desc_heap *h =
         (struct aurora_d3d12_desc_heap *)pHeaps[i].pDrvPrivate;
      if (!h) continue;
      if (h->type == D3D12DDI_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
         cbv = h;
      else if (h->type == D3D12DDI_DESCRIPTOR_HEAP_TYPE_SAMPLER)
         samp = h;
   }
   if (cmd->type == D3D12DDI_COMMAND_LIST_TYPE_BUNDLE) {
      struct aurora_d3d12_bundle_op op = {
         .kind = AURORA_BOP_SET_DESC_HEAPS, .heaps = { cbv, samp },
      };
      push_bundle_op(cmd, &op);
      return;
   }
   cmd->cbv_heap = cbv;
   cmd->sampler_heap = samp;
}

static VOID APIENTRY
aurora_d3d12_SetComputeRootSignature(D3D12DDI_HCOMMANDLIST hCmd,
                                     D3D12DDI_HROOTSIGNATURE hRS)
{
   struct aurora_d3d12_cmdlist *cmd =
      (struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate;
   if (!cmd) return;
   struct aurora_d3d12_rootsig *rs = (struct aurora_d3d12_rootsig *)hRS.pDrvPrivate;
   if (cmd->type == D3D12DDI_COMMAND_LIST_TYPE_BUNDLE) {
      struct aurora_d3d12_bundle_op op = { .kind = AURORA_BOP_SET_CS_RS, .rs = { rs } };
      push_bundle_op(cmd, &op);
      return;
   }
   cmd->cs_rs = rs;
}

static VOID APIENTRY
aurora_d3d12_SetGraphicsRootSignature(D3D12DDI_HCOMMANDLIST hCmd,
                                      D3D12DDI_HROOTSIGNATURE hRS)
{
   struct aurora_d3d12_cmdlist *cmd =
      (struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate;
   if (!cmd) return;
   struct aurora_d3d12_rootsig *rs = (struct aurora_d3d12_rootsig *)hRS.pDrvPrivate;
   if (cmd->type == D3D12DDI_COMMAND_LIST_TYPE_BUNDLE) {
      struct aurora_d3d12_bundle_op op = { .kind = AURORA_BOP_SET_GFX_RS, .rs = { rs } };
      push_bundle_op(cmd, &op);
      return;
   }
   cmd->gfx_rs = rs;
}

static VOID APIENTRY
aurora_d3d12_SetComputeRootDescriptorTable(D3D12DDI_HCOMMANDLIST hCmd,
                                           UINT idx,
                                           D3D12DDI_GPU_DESCRIPTOR_HANDLE h)
{
   struct aurora_d3d12_cmdlist *cmd =
      (struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate;
   if (!cmd || idx >= AURORA_D3D12_MAX_ROOT_PARAMS) return;
   if (cmd->type == D3D12DDI_COMMAND_LIST_TYPE_BUNDLE) {
      struct aurora_d3d12_bundle_op op = {
         .kind = AURORA_BOP_SET_CS_ROOT_TABLE, .root_va = { idx, h.ptr },
      };
      push_bundle_op(cmd, &op);
      return;
   }
   cmd->cs_roots[idx].kind = 3;
   cmd->cs_roots[idx].gpu_va = h.ptr;
}

static VOID APIENTRY
aurora_d3d12_SetGraphicsRootDescriptorTable(D3D12DDI_HCOMMANDLIST hCmd,
                                            UINT idx,
                                            D3D12DDI_GPU_DESCRIPTOR_HANDLE h)
{
   struct aurora_d3d12_cmdlist *cmd =
      (struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate;
   if (!cmd || idx >= AURORA_D3D12_MAX_ROOT_PARAMS) return;
   if (cmd->type == D3D12DDI_COMMAND_LIST_TYPE_BUNDLE) {
      struct aurora_d3d12_bundle_op op = {
         .kind = AURORA_BOP_SET_GFX_ROOT_TABLE, .root_va = { idx, h.ptr },
      };
      push_bundle_op(cmd, &op);
      return;
   }
   cmd->gfx_roots[idx].kind = 3;
   cmd->gfx_roots[idx].gpu_va = h.ptr;
}

static VOID APIENTRY
aurora_d3d12_SetComputeRoot32BitConstant(D3D12DDI_HCOMMANDLIST hCmd,
                                         UINT idx, UINT val, UINT off)
{
   struct aurora_d3d12_cmdlist *cmd =
      (struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate;
   if (!cmd || idx >= AURORA_D3D12_MAX_ROOT_PARAMS ||
       off >= AURORA_D3D12_MAX_ROOT_DWORDS) return;
   if (cmd->type == D3D12DDI_COMMAND_LIST_TYPE_BUNDLE) {
      struct aurora_d3d12_bundle_op op = {
         .kind = AURORA_BOP_SET_CS_ROOT_CONST,
         .root_consts = { .idx = idx, .offset = off, .count = 1, .vals = { val } },
      };
      push_bundle_op(cmd, &op);
      return;
   }
   cmd->cs_roots[idx].kind = 1;
   cmd->cs_roots[idx].constants[off] = val;
}

static VOID APIENTRY
aurora_d3d12_SetGraphicsRoot32BitConstant(D3D12DDI_HCOMMANDLIST hCmd,
                                          UINT idx, UINT val, UINT off)
{
   struct aurora_d3d12_cmdlist *cmd =
      (struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate;
   if (!cmd || idx >= AURORA_D3D12_MAX_ROOT_PARAMS ||
       off >= AURORA_D3D12_MAX_ROOT_DWORDS) return;
   if (cmd->type == D3D12DDI_COMMAND_LIST_TYPE_BUNDLE) {
      struct aurora_d3d12_bundle_op op = {
         .kind = AURORA_BOP_SET_GFX_ROOT_CONST,
         .root_consts = { .idx = idx, .offset = off, .count = 1, .vals = { val } },
      };
      push_bundle_op(cmd, &op);
      return;
   }
   cmd->gfx_roots[idx].kind = 1;
   cmd->gfx_roots[idx].constants[off] = val;
}

static VOID APIENTRY
aurora_d3d12_SetComputeRoot32BitConstants(D3D12DDI_HCOMMANDLIST hCmd,
                                          UINT idx, UINT n,
                                          CONST void *src, UINT off)
{
   struct aurora_d3d12_cmdlist *cmd =
      (struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate;
   if (!cmd || idx >= AURORA_D3D12_MAX_ROOT_PARAMS || !src) return;
   if (cmd->type == D3D12DDI_COMMAND_LIST_TYPE_BUNDLE) {
      struct aurora_d3d12_bundle_op op = {
         .kind = AURORA_BOP_SET_CS_ROOT_CONSTS,
         .root_consts = { .idx = idx, .offset = off, .count = 0 },
      };
      for (UINT i = 0; i < n && off + i < AURORA_D3D12_MAX_ROOT_DWORDS; i++) {
         op.root_consts.vals[i] = ((const UINT *)src)[i];
         op.root_consts.count = i + 1;
      }
      push_bundle_op(cmd, &op);
      return;
   }
   cmd->cs_roots[idx].kind = 1;
   for (UINT i = 0; i < n && off + i < AURORA_D3D12_MAX_ROOT_DWORDS; i++)
      cmd->cs_roots[idx].constants[off + i] = ((const UINT *)src)[i];
}

static VOID APIENTRY
aurora_d3d12_SetGraphicsRoot32BitConstants(D3D12DDI_HCOMMANDLIST hCmd,
                                           UINT idx, UINT n,
                                           CONST void *src, UINT off)
{
   struct aurora_d3d12_cmdlist *cmd =
      (struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate;
   if (!cmd || idx >= AURORA_D3D12_MAX_ROOT_PARAMS || !src) return;
   if (cmd->type == D3D12DDI_COMMAND_LIST_TYPE_BUNDLE) {
      struct aurora_d3d12_bundle_op op = {
         .kind = AURORA_BOP_SET_GFX_ROOT_CONSTS,
         .root_consts = { .idx = idx, .offset = off, .count = 0 },
      };
      for (UINT i = 0; i < n && off + i < AURORA_D3D12_MAX_ROOT_DWORDS; i++) {
         op.root_consts.vals[i] = ((const UINT *)src)[i];
         op.root_consts.count = i + 1;
      }
      push_bundle_op(cmd, &op);
      return;
   }
   cmd->gfx_roots[idx].kind = 1;
   for (UINT i = 0; i < n && off + i < AURORA_D3D12_MAX_ROOT_DWORDS; i++)
      cmd->gfx_roots[idx].constants[off + i] = ((const UINT *)src)[i];
}

static VOID APIENTRY
aurora_d3d12_SetComputeRootBufferView(D3D12DDI_HCOMMANDLIST hCmd,
                                      UINT idx,
                                      D3D12DDI_GPU_VIRTUAL_ADDRESS va)
{
   struct aurora_d3d12_cmdlist *cmd =
      (struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate;
   if (!cmd || idx >= AURORA_D3D12_MAX_ROOT_PARAMS) return;
   if (cmd->type == D3D12DDI_COMMAND_LIST_TYPE_BUNDLE) {
      struct aurora_d3d12_bundle_op op = {
         .kind = AURORA_BOP_SET_CS_ROOT_BV, .root_va = { idx, va },
      };
      push_bundle_op(cmd, &op);
      return;
   }
   cmd->cs_roots[idx].kind = 2;
   cmd->cs_roots[idx].gpu_va = va;
}

static VOID APIENTRY
aurora_d3d12_SetGraphicsRootBufferView(D3D12DDI_HCOMMANDLIST hCmd,
                                       UINT idx,
                                       D3D12DDI_GPU_VIRTUAL_ADDRESS va)
{
   struct aurora_d3d12_cmdlist *cmd =
      (struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate;
   if (!cmd || idx >= AURORA_D3D12_MAX_ROOT_PARAMS) return;
   if (cmd->type == D3D12DDI_COMMAND_LIST_TYPE_BUNDLE) {
      struct aurora_d3d12_bundle_op op = {
         .kind = AURORA_BOP_SET_GFX_ROOT_BV, .root_va = { idx, va },
      };
      push_bundle_op(cmd, &op);
      return;
   }
   cmd->gfx_roots[idx].kind = 2;
   cmd->gfx_roots[idx].gpu_va = va;
}

static VOID APIENTRY
aurora_d3d12_IASetTopology(D3D12DDI_HCOMMANDLIST hCmd,
                           D3D12DDI_PRIMITIVE_TOPOLOGY topo)
{
   struct aurora_d3d12_cmdlist *cmd =
      (struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate;
   if (!cmd) return;
   if (cmd->type == D3D12DDI_COMMAND_LIST_TYPE_BUNDLE) {
      struct aurora_d3d12_bundle_op op = { .kind = AURORA_BOP_IA_SET_TOPO, .topo = { topo } };
      push_bundle_op(cmd, &op);
      return;
   }
   if (cmd->topology != topo) {
      cmd->topology = topo;
      cmd->gfx_dirty |= AURORA_GFX_DIRTY_TOPO | AURORA_GFX_DIRTY_PRIM_RESTART;
   }
}

static VOID APIENTRY
aurora_d3d12_RSSetViewports(D3D12DDI_HCOMMANDLIST hCmd, UINT Count,
                            CONST D3D12DDI_VIEWPORT *pVPs)
{
   struct aurora_d3d12_cmdlist *cmd =
      (struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate;
   if (!cmd) return;
   if (!pVPs || Count == 0) {
      if (cmd->num_viewports != 0) {
         cmd->num_viewports = 0;
         cmd->gfx_dirty |= AURORA_GFX_DIRTY_VP;
      }
      return;
   }
   UINT n = Count < AURORA_D3D12_MAX_VIEWPORTS ? Count : AURORA_D3D12_MAX_VIEWPORTS;
   if (cmd->num_viewports != n ||
       memcmp(cmd->viewports, pVPs, n * sizeof(*pVPs)) != 0) {
      memcpy(cmd->viewports, pVPs, n * sizeof(*pVPs));
      cmd->num_viewports = n;
      cmd->gfx_dirty |= AURORA_GFX_DIRTY_VP;
   }
}

static VOID APIENTRY
aurora_d3d12_RSSetScissorRects(D3D12DDI_HCOMMANDLIST hCmd, UINT Count,
                               CONST D3D12DDI_RECT *pRects)
{
   struct aurora_d3d12_cmdlist *cmd =
      (struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate;
   if (!cmd) return;
   if (!pRects || Count == 0) {
      if (cmd->num_scissors != 0) {
         cmd->num_scissors = 0;
         cmd->gfx_dirty |= AURORA_GFX_DIRTY_SCISSOR;
      }
      return;
   }
   UINT n = Count < AURORA_D3D12_MAX_SCISSORS ? Count : AURORA_D3D12_MAX_SCISSORS;
   if (cmd->num_scissors != n ||
       memcmp(cmd->scissors, pRects, n * sizeof(*pRects)) != 0) {
      memcpy(cmd->scissors, pRects, n * sizeof(*pRects));
      cmd->num_scissors = n;
      cmd->gfx_dirty |= AURORA_GFX_DIRTY_SCISSOR;
   }
}

static VOID APIENTRY
aurora_d3d12_OMSetBlendFactor(D3D12DDI_HCOMMANDLIST hCmd, CONST FLOAT f[4])
{
   struct aurora_d3d12_cmdlist *cmd =
      (struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate;
   if (!cmd || !f) return;
   if (cmd->type == D3D12DDI_COMMAND_LIST_TYPE_BUNDLE) {
      struct aurora_d3d12_bundle_op op = {
         .kind = AURORA_BOP_OM_SET_BLEND, .blend = { { f[0], f[1], f[2], f[3] } },
      };
      push_bundle_op(cmd, &op);
      return;
   }
   if (memcmp(cmd->blend_factor, f, 16) != 0) {
      memcpy(cmd->blend_factor, f, 16);
      cmd->gfx_dirty |= AURORA_GFX_DIRTY_BLEND;
   }
}

static VOID APIENTRY
aurora_d3d12_OMSetStencilRef(D3D12DDI_HCOMMANDLIST hCmd, UINT ref)
{
   struct aurora_d3d12_cmdlist *cmd =
      (struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate;
   if (!cmd) return;
   if (cmd->type == D3D12DDI_COMMAND_LIST_TYPE_BUNDLE) {
      struct aurora_d3d12_bundle_op op = { .kind = AURORA_BOP_OM_SET_STENCIL_REF, .stencil = { ref } };
      push_bundle_op(cmd, &op);
      return;
   }
   if (cmd->stencil_ref != ref) {
      cmd->stencil_ref = ref;
      cmd->gfx_dirty |= AURORA_GFX_DIRTY_STENCIL_REF;
   }
}

static VOID APIENTRY
aurora_d3d12_IASetIndexBuffer(D3D12DDI_HCOMMANDLIST hCmd,
                              CONST D3D12DDI_INDEX_BUFFER_VIEW *pDesc)
{
   struct aurora_d3d12_cmdlist *cmd =
      (struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate;
   if (!cmd) return;
   if (cmd->type == D3D12DDI_COMMAND_LIST_TYPE_BUNDLE) {
      struct aurora_d3d12_bundle_op op = { .kind = AURORA_BOP_IA_SET_IB };
      if (pDesc && pDesc->BufferLocation && pDesc->SizeInBytes > 0) {
         op.ib.has_ib = true;
         op.ib.ib = *pDesc;
      }
      push_bundle_op(cmd, &op);
      return;
   }
   if (pDesc && pDesc->BufferLocation && pDesc->SizeInBytes > 0) {
      if (!cmd->has_ib ||
          cmd->ib.BufferLocation != pDesc->BufferLocation ||
          cmd->ib.SizeInBytes != pDesc->SizeInBytes ||
          cmd->ib.Format != pDesc->Format) {
         cmd->ib = *pDesc;
         cmd->has_ib = true;
         cmd->gfx_dirty |= AURORA_GFX_DIRTY_IB | AURORA_GFX_DIRTY_PRIM_RESTART;
      }
   } else if (cmd->has_ib) {
      cmd->has_ib = false;
      cmd->gfx_dirty |= AURORA_GFX_DIRTY_IB | AURORA_GFX_DIRTY_PRIM_RESTART;
   }
}

static VOID APIENTRY
aurora_d3d12_IASetVertexBuffers(D3D12DDI_HCOMMANDLIST hCmd,
                                UINT StartSlot, UINT NumViews,
                                CONST D3D12DDI_VERTEX_BUFFER_VIEW *pViews)
{
   struct aurora_d3d12_cmdlist *cmd =
      (struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate;
   /* Per D3D12 spec (test_null_vbv): pViews == NULL is a NO-OP! */
   if (!cmd || !pViews || NumViews == 0)
      return;

   if (cmd->type == D3D12DDI_COMMAND_LIST_TYPE_BUNDLE) {
      struct aurora_d3d12_bundle_op op = { .kind = AURORA_BOP_IA_SET_VBS };
      op.vbs.start_slot = StartSlot;
      op.vbs.num_views = NumViews < AURORA_D3D12_MAX_VBS ? NumViews : AURORA_D3D12_MAX_VBS;
      op.vbs.has_views = true;
      memcpy(op.vbs.views, pViews, op.vbs.num_views * sizeof(*pViews));
      push_bundle_op(cmd, &op);
      return;
   }

   for (UINT i = 0; i < NumViews && StartSlot + i < AURORA_D3D12_MAX_VBS; i++) {
      uint32_t s = StartSlot + i;
      uint32_t bit = 1u << s;
      if (pViews[i].BufferLocation != 0 && pViews[i].SizeInBytes > 0) {
         if (!(cmd->vb_mask & bit) ||
             cmd->vbs[s].BufferLocation != pViews[i].BufferLocation ||
             cmd->vbs[s].SizeInBytes != pViews[i].SizeInBytes ||
             cmd->vbs[s].StrideInBytes != pViews[i].StrideInBytes) {
            cmd->vbs[s] = pViews[i];
            cmd->vb_mask |= bit;
            cmd->vb_null_mask &= ~bit;
            cmd->vb_dirty_mask |= bit;
            cmd->gfx_dirty |= AURORA_GFX_DIRTY_VB;
         }
      } else {
         if ((cmd->vb_mask & bit) || !(cmd->vb_null_mask & bit)) {
            cmd->vb_mask &= ~bit;
            cmd->vb_null_mask |= bit;
            cmd->vb_dirty_mask |= bit;
            cmd->gfx_dirty |= AURORA_GFX_DIRTY_VB;
         }
      }
   }
}

static VOID APIENTRY
aurora_d3d12_SOSetTargets(D3D12DDI_HCOMMANDLIST hCmd, UINT Start, UINT Num,
                          CONST D3D12DDI_STREAM_OUTPUT_BUFFER_VIEW *pViews)
{
   struct aurora_d3d12_cmdlist *cmd =
      (struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate;
   if (!cmd || !pViews) return;
   for (UINT i = 0; i < Num && Start + i < AURORA_D3D12_MAX_SO_TARGETS; i++) {
      uint32_t s = Start + i;
      if (pViews[i].BufferLocation && pViews[i].SizeInBytes > 0) {
         cmd->so_targets[s] = pViews[i];
         cmd->so_mask |= (1u << s);
      } else {
         cmd->so_mask &= ~(1u << s);
      }
   }
}

static VOID APIENTRY
aurora_d3d12_OMSetRenderTargets(
   D3D12DDI_HCOMMANDLIST hCmd,
   UINT NumRTVs,
   CONST D3D12DDI_CPU_DESCRIPTOR_HANDLE *pRTVs,
   BOOL RTsSingleHandleToRange,
   CONST D3D12DDI_CPU_DESCRIPTOR_HANDLE *pDSV)
{
   struct aurora_d3d12_cmdlist *cmd =
      (struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate;
   if (!cmd) return;

   UINT n = NumRTVs < AURORA_D3D12_MAX_RTVS ? NumRTVs : AURORA_D3D12_MAX_RTVS;
   struct aurora_d3d12_descriptor new_rtvs[AURORA_D3D12_MAX_RTVS];
   struct aurora_d3d12_descriptor new_dsv;
   bool new_has_dsv = false;
   memset(new_rtvs, 0, sizeof(new_rtvs));
   memset(&new_dsv, 0, sizeof(new_dsv));

   for (UINT i = 0; i < n; i++) {
      const struct aurora_d3d12_descriptor *src = NULL;
      if (pRTVs) {
         if (RTsSingleHandleToRange) {
            if (pRTVs[0].ptr) {
               src = (const struct aurora_d3d12_descriptor *)(
                  (const uint8_t *)(uintptr_t)pRTVs[0].ptr +
                  (size_t)i * AURORA_D3D12_DESCRIPTOR_SIZE);
            }
         } else {
            src = (const struct aurora_d3d12_descriptor *)(uintptr_t)pRTVs[i].ptr;
         }
      }
      if (src) {
         uint32_t shard = aurora_d3d12_desc_slot_shard(src);
         AcquireSRWLockShared(&cmd->dev->desc_slot_locks[shard].lock);
         new_rtvs[i] = *src;
         if (src->view_ref)
            alloc_retain_view(cmd->alloc, src->view_ref);
         if (src->res_ref)
            alloc_retain_res_ref(cmd->alloc, src->res_ref);
         ReleaseSRWLockShared(&cmd->dev->desc_slot_locks[shard].lock);
      }
   }
   if (pDSV && pDSV->ptr) {
      const struct aurora_d3d12_descriptor *src =
         (const struct aurora_d3d12_descriptor *)(uintptr_t)pDSV->ptr;
      uint32_t shard = aurora_d3d12_desc_slot_shard(src);
      AcquireSRWLockShared(&cmd->dev->desc_slot_locks[shard].lock);
      new_dsv = *src;
      if (new_dsv.view_ref)
         alloc_retain_view(cmd->alloc, new_dsv.view_ref);
      if (new_dsv.res_ref)
         alloc_retain_res_ref(cmd->alloc, new_dsv.res_ref);
      ReleaseSRWLockShared(&cmd->dev->desc_slot_locks[shard].lock);
      new_has_dsv = true;
   }

   /* Avoid splitting an active TBDR render pass when the application re-binds
    * the exact same render targets and depth/stencil view. */
   bool same_targets = (n == cmd->num_rtvs) && (new_has_dsv == cmd->has_dsv);
   for (UINT i = 0; same_targets && i < n; i++) {
      if (new_rtvs[i].vk_image_view != cmd->rtvs[i].vk_image_view)
         same_targets = false;
   }
   if (same_targets && new_has_dsv &&
       (new_dsv.vk_image_view != cmd->dsv.vk_image_view ||
        new_dsv.dsv_flags != cmd->dsv.dsv_flags))
      same_targets = false;
   if (same_targets)
      return;

   end_render_pass_if_active(cmd);

   cmd->num_rtvs = n;
   for (UINT i = 0; i < n; i++)
      cmd->rtvs[i] = new_rtvs[i];
   cmd->dsv = new_dsv;
   cmd->has_dsv = new_has_dsv;
   cmd->gfx_dirty |= AURORA_GFX_DIRTY_PIPE | AURORA_GFX_DIRTY_DEPTH_BIAS |
                     AURORA_GFX_DIRTY_DS_MASKS;
}

static VOID APIENTRY
aurora_d3d12_ClearRootArguments(D3D12DDI_HCOMMANDLIST hCmd)
{
   struct aurora_d3d12_cmdlist *cmd =
      (struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate;
   if (!cmd) return;
   if (cmd->type == D3D12DDI_COMMAND_LIST_TYPE_BUNDLE) {
      struct aurora_d3d12_bundle_op op = { .kind = AURORA_BOP_CLEAR_ROOT_ARGS };
      push_bundle_op(cmd, &op);
      return;
   }
   memset(cmd->gfx_roots, 0, sizeof(cmd->gfx_roots));
   memset(cmd->cs_roots, 0, sizeof(cmd->cs_roots));
}

static VOID APIENTRY
aurora_d3d12_ExecuteBundle(D3D12DDI_HCOMMANDLIST hCmd, D3D12DDI_HCOMMANDLIST hB)
{
   struct aurora_d3d12_cmdlist *dst =
      (struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate;
   struct aurora_d3d12_cmdlist *b =
      (struct aurora_d3d12_cmdlist *)hB.pDrvPrivate;
   if (!dst || !b || dst->type == D3D12DDI_COMMAND_LIST_TYPE_BUNDLE)
      return;

   /* Replay recorded bundle ops directly onto the primary command list so both
    * state inheritance (from primary -> bundle) and state persistence
    * (from bundle -> primary) match D3D12 spec 100%! */
   for (uint32_t i = 0; i < b->bundle_op_count; i++) {
      const struct aurora_d3d12_bundle_op *op = &b->bundle_ops[i];
      switch (op->kind) {
      case AURORA_BOP_SET_PSO:
         if (dst->pso != op->pso.pso) {
            dst->pso = op->pso.pso;
            dst->gfx_dirty |= AURORA_GFX_DIRTY_PIPE | AURORA_GFX_DIRTY_DEPTH_BIAS |
                              AURORA_GFX_DIRTY_DS_MASKS | AURORA_GFX_DIRTY_TOPO |
                              AURORA_GFX_DIRTY_VB | AURORA_GFX_DIRTY_PRIM_RESTART |
                              AURORA_GFX_DIRTY_CONS_RAST | AURORA_GFX_DIRTY_DEPTH_BOUNDS;
         }
         break;
      case AURORA_BOP_SET_PSO1:
         aurora_d3d12_rt_set_pso1(dst, op->pso1.so);
         break;
      case AURORA_BOP_SET_DESC_HEAPS:
         dst->cbv_heap = op->heaps.cbv_heap;
         dst->sampler_heap = op->heaps.sampler_heap;
         break;
      case AURORA_BOP_SET_GFX_RS:
         dst->gfx_rs = op->rs.rs;
         break;
      case AURORA_BOP_SET_CS_RS:
         dst->cs_rs = op->rs.rs;
         break;
      case AURORA_BOP_SET_GFX_ROOT_TABLE:
         if (op->root_va.idx < AURORA_D3D12_MAX_ROOT_PARAMS) {
            dst->gfx_roots[op->root_va.idx].kind = 3;
            dst->gfx_roots[op->root_va.idx].gpu_va = op->root_va.gpu_va;
         }
         break;
      case AURORA_BOP_SET_CS_ROOT_TABLE:
         if (op->root_va.idx < AURORA_D3D12_MAX_ROOT_PARAMS) {
            dst->cs_roots[op->root_va.idx].kind = 3;
            dst->cs_roots[op->root_va.idx].gpu_va = op->root_va.gpu_va;
         }
         break;
      case AURORA_BOP_SET_GFX_ROOT_CONST:
      case AURORA_BOP_SET_GFX_ROOT_CONSTS:
         if (op->root_consts.idx < AURORA_D3D12_MAX_ROOT_PARAMS) {
            dst->gfx_roots[op->root_consts.idx].kind = 1;
            for (uint32_t k = 0; k < op->root_consts.count &&
                 op->root_consts.offset + k < AURORA_D3D12_MAX_ROOT_DWORDS; k++)
               dst->gfx_roots[op->root_consts.idx].constants[op->root_consts.offset + k] =
                  op->root_consts.vals[k];
         }
         break;
      case AURORA_BOP_SET_CS_ROOT_CONST:
      case AURORA_BOP_SET_CS_ROOT_CONSTS:
         if (op->root_consts.idx < AURORA_D3D12_MAX_ROOT_PARAMS) {
            dst->cs_roots[op->root_consts.idx].kind = 1;
            for (uint32_t k = 0; k < op->root_consts.count &&
                 op->root_consts.offset + k < AURORA_D3D12_MAX_ROOT_DWORDS; k++)
               dst->cs_roots[op->root_consts.idx].constants[op->root_consts.offset + k] =
                  op->root_consts.vals[k];
         }
         break;
      case AURORA_BOP_SET_GFX_ROOT_BV:
         if (op->root_va.idx < AURORA_D3D12_MAX_ROOT_PARAMS) {
            dst->gfx_roots[op->root_va.idx].kind = 2;
            dst->gfx_roots[op->root_va.idx].gpu_va = op->root_va.gpu_va;
         }
         break;
      case AURORA_BOP_SET_CS_ROOT_BV:
         if (op->root_va.idx < AURORA_D3D12_MAX_ROOT_PARAMS) {
            dst->cs_roots[op->root_va.idx].kind = 2;
            dst->cs_roots[op->root_va.idx].gpu_va = op->root_va.gpu_va;
         }
         break;
      case AURORA_BOP_IA_SET_TOPO:
         if (dst->topology != op->topo.topo) {
            dst->topology = op->topo.topo;
            dst->gfx_dirty |= AURORA_GFX_DIRTY_TOPO | AURORA_GFX_DIRTY_PRIM_RESTART;
         }
         break;
      case AURORA_BOP_IA_SET_IB:
         dst->has_ib = op->ib.has_ib;
         if (op->ib.has_ib) dst->ib = op->ib.ib;
         dst->gfx_dirty |= AURORA_GFX_DIRTY_IB | AURORA_GFX_DIRTY_PRIM_RESTART;
         break;
      case AURORA_BOP_IA_SET_VBS:
         if (op->vbs.has_views) {
            aurora_d3d12_IASetVertexBuffers(hCmd, op->vbs.start_slot,
                                            op->vbs.num_views, op->vbs.views);
         }
         break;
      case AURORA_BOP_OM_SET_BLEND:
         memcpy(dst->blend_factor, op->blend.f, 16);
         dst->gfx_dirty |= AURORA_GFX_DIRTY_BLEND;
         break;
      case AURORA_BOP_OM_SET_STENCIL_REF:
         dst->stencil_ref = op->stencil.ref;
         dst->gfx_dirty |= AURORA_GFX_DIRTY_STENCIL_REF;
         break;
      case AURORA_BOP_DRAW:
         aurora_d3d12_DrawInstanced(hCmd, op->draw.vc, op->draw.ic,
                                    op->draw.sv, op->draw.si);
         break;
      case AURORA_BOP_DRAW_INDEXED:
         aurora_d3d12_DrawIndexedInstanced(hCmd, op->draw_idx.idx_c,
                                           op->draw_idx.ic, op->draw_idx.si_loc,
                                           op->draw_idx.bv, op->draw_idx.si);
         break;
      case AURORA_BOP_DISPATCH:
         aurora_d3d12_Dispatch(hCmd, op->dispatch.x, op->dispatch.y, op->dispatch.z);
         break;
      case AURORA_BOP_DISPATCH_MESH:
         aurora_d3d12_DispatchMesh_0074(hCmd, op->dispatch.x, op->dispatch.y, op->dispatch.z);
         break;
      case AURORA_BOP_EXECUTE_INDIRECT:
         aurora_d3d12_ExecuteIndirect(hCmd, op->indirect.sig, op->indirect.max_count,
                                      op->indirect.arg_buf, op->indirect.count_buf);
         break;
      case AURORA_BOP_SET_VIEW_INSTANCE_MASK:
         dst->view_instance_mask = op->view_mask.mask & 0xFu;
         dst->gfx_dirty |= AURORA_GFX_DIRTY_PIPE;
         break;
      case AURORA_BOP_CLEAR_ROOT_ARGS:
         memset(dst->gfx_roots, 0, sizeof(dst->gfx_roots));
         memset(dst->cs_roots, 0, sizeof(dst->cs_roots));
         break;
      default:
         break;
      }
   }
}

/* =========================================================================
 * Remaining Optional / Stub Command List Entrypoints
 * ========================================================================= */
static VOID APIENTRY
aurora_d3d12_DiscardResource(D3D12DDI_HCOMMANDLIST hCmd, D3D12DDI_HRESOURCE hRes,
                             CONST D3D12DDIARG_DISCARD_RESOURCE_0003 *pArgs)
{ (void)hCmd; (void)hRes; (void)pArgs; }

static void
flush_tile_copy_batch(struct aurora_d3d12_cmdlist *cmd,
                      struct aurora_d3d12_resource *res,
                      struct aurora_d3d12_resource *buf,
                      bool buf_to_res,
                      VkBufferImageCopy *batch,
                      uint32_t *batch_count)
{
   if (*batch_count == 0)
      return;
   if (buf_to_res) {
      cmd->dev->vkt->CmdCopyBufferToImage(
         cmd->vk_cmd, buf->vk_buffer, res->vk_image,
         VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, *batch_count, batch);
   } else {
      cmd->dev->vkt->CmdCopyImageToBuffer(
         cmd->vk_cmd, res->vk_image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
         buf->vk_buffer, *batch_count, batch);
   }
   *batch_count = 0;
}

static void
emit_one_tile_copy(struct aurora_d3d12_cmdlist *cmd,
                   struct aurora_d3d12_resource *res,
                   struct aurora_d3d12_resource *buf,
                   bool buf_to_res,
                   uint32_t subresource,
                   uint32_t tx, uint32_t ty, uint32_t tz,
                   uint32_t tw, uint32_t th, uint32_t td,
                   uint32_t bdim, uint32_t bbytes,
                   uint64_t buf_off,
                   VkBufferImageCopy *batch,
                   uint32_t *batch_count,
                   uint32_t batch_cap)
{
   uint32_t mip = 0, layer = 0, plane = 0;
   VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
   decompose_subresource(res, subresource, &mip, &layer, &plane, &aspect);

   const bool is_3d = res->desc.ResourceType == D3D12DDI_RT_TEXTURE3D;
   const uint32_t mw = mip_dim(res->desc.Width, mip);
   const uint32_t mh = mip_dim(res->desc.Height, mip);
   const uint32_t md = is_3d ? mip_dim(res->desc.DepthOrArraySize, mip) : 1u;

   const uint64_t ox = (uint64_t)tx * tw;
   const uint64_t oy = (uint64_t)ty * th;
   const uint64_t oz = is_3d ? ((uint64_t)tz * td) : 0u;
   if (ox >= mw || oy >= mh || oz >= md)
      return;

   uint32_t ew = (mw - (uint32_t)ox < tw) ? (mw - (uint32_t)ox) : tw;
   uint32_t eh = (mh - (uint32_t)oy < th) ? (mh - (uint32_t)oy) : th;
   uint32_t ed = (md - (uint32_t)oz < td) ? (md - (uint32_t)oz) : td;
   if (ew == 0 || eh == 0 || ed == 0)
      return;

   uint32_t tile_bdim = bdim;
   uint32_t tile_bbytes = bbytes;
   if (aspect == VK_IMAGE_ASPECT_STENCIL_BIT) {
      tile_bdim = 1u;
      tile_bbytes = 1u;
   } else if (aspect == VK_IMAGE_ASPECT_DEPTH_BIT) {
      tile_bdim = 1u;
      tile_bbytes = (res->vk_format == VK_FORMAT_D16_UNORM) ? 2u : 4u;
   }
   if (tile_bbytes == 0)
      tile_bbytes = 4u;

   const uint64_t pitch_bytes = (uint64_t)(tw / tile_bdim) * tile_bbytes;
   const uint64_t slice_bytes = pitch_bytes * (uint64_t)(th / tile_bdim);
   const uint64_t row_blocks = (ew + tile_bdim - 1u) / tile_bdim;
   const uint64_t rows = (eh + tile_bdim - 1u) / tile_bdim;
   const uint64_t need_bytes =
      (uint64_t)(ed - 1u) * slice_bytes +
      (rows > 0 ? (rows - 1u) * pitch_bytes : 0u) +
      row_blocks * tile_bbytes;
   if (buf_off > buf->vk_buffer_size ||
       need_bytes > buf->vk_buffer_size - buf_off)
      return;

   VkBufferImageCopy bic = {
      .bufferOffset = buf_off,
      .bufferRowLength = tw,
      .bufferImageHeight = th,
      .imageSubresource = {
         .aspectMask = aspect,
         .mipLevel = mip,
         .baseArrayLayer = layer,
         .layerCount = 1,
      },
      .imageOffset = { (int32_t)ox, (int32_t)oy, (int32_t)oz },
      .imageExtent = { ew, eh, ed },
   };

   if (res_depth_is_emulated_d24(res, aspect)) {
      flush_tile_copy_batch(cmd, res, buf, buf_to_res, batch, batch_count);
      if (buf_to_res) {
         VkBuffer copy_src = buf->vk_buffer;
         VkBuffer tmp = alloc_temp_buf_usage(
            cmd->dev, cmd->alloc, need_bytes,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
               VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
               VK_BUFFER_USAGE_TRANSFER_DST_BIT);
         if (tmp) {
            emit_full_memory_barrier(cmd);
            VkBufferCopy bc = {
               .srcOffset = buf_off, .dstOffset = 0, .size = need_bytes,
            };
            cmd->dev->vkt->CmdCopyBuffer(cmd->vk_cmd, buf->vk_buffer, tmp, 1, &bc);
            if (d24_convert_region(cmd, tmp, 0, ew, (uint32_t)pitch_bytes, eh,
                                   (uint32_t)slice_bytes, ed, false)) {
               copy_src = tmp;
               bic.bufferOffset = 0;
            }
            transition_image(cmd, res, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
         }
         cmd->dev->vkt->CmdCopyBufferToImage(
            cmd->vk_cmd, copy_src, res->vk_image,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bic);
      } else {
         cmd->dev->vkt->CmdCopyImageToBuffer(
            cmd->vk_cmd, res->vk_image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            buf->vk_buffer, 1, &bic);
         d24_convert_region(cmd, buf->vk_buffer, buf_off, ew,
                            (uint32_t)pitch_bytes, eh, (uint32_t)slice_bytes,
                            ed, true);
      }
      return;
   }

   batch[(*batch_count)++] = bic;
   if (*batch_count == batch_cap)
      flush_tile_copy_batch(cmd, res, buf, buf_to_res, batch, batch_count);
}

static VOID APIENTRY
aurora_d3d12_CopyTiles(D3D12DDI_HCOMMANDLIST hCmd, D3D12DDI_HRESOURCE hRes,
                       const D3D12DDI_TILED_RESOURCE_COORDINATE *pCoord,
                       const D3D12DDI_TILE_REGION_SIZE *pSize,
                       D3D12DDI_HRESOURCE hBuf, UINT64 Off,
                       D3D12DDI_TILE_COPY_FLAGS Flags)
{
   struct aurora_d3d12_cmdlist *cmd =
      (struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate;
   struct aurora_d3d12_resource *res =
      (struct aurora_d3d12_resource *)hRes.pDrvPrivate;
   struct aurora_d3d12_resource *buf =
      (struct aurora_d3d12_resource *)hBuf.pDrvPrivate;
   if (!cmd || !cmd->vk_cmd || !res || !buf || !buf->vk_buffer)
      return;

   const bool buf_to_res =
      (Flags & D3D12DDI_TILE_COPY_FLAG_LINEAR_BUFFER_TO_SWIZZLED_TILED_RESOURCE) != 0;
   const bool res_to_buf =
      (Flags & D3D12DDI_TILE_COPY_FLAG_SWIZZLED_TILED_RESOURCE_TO_LINEAR_BUFFER) != 0;
   if (buf_to_res == res_to_buf)
      return;

   if (buf_to_res) {
      if (buf->heap)
         aurora_d3d12_heap_promote_cpu_write(buf->heap);
      aurora_d3d12_resource_note_gpu_write(res, 0, AURORA_WHOLE_RESOURCE);
   } else {
      if (res->heap)
         aurora_d3d12_heap_promote_cpu_write(res->heap);
      aurora_d3d12_resource_note_gpu_write(buf, Off, AURORA_WHOLE_RESOURCE);
   }

   end_render_pass_if_active(cmd);
   flush_pending_clears_for_res(cmd, res);
   flush_pending_uav_barrier_all(cmd);

   /* Buffer tiled resource: 64 KiB linear tiles */
   if (res->is_buffer) {
      if (!res->vk_buffer)
         return;
      const uint64_t tile_x = pCoord ? (uint64_t)pCoord->X : 0u;
      const uint64_t res_off = tile_x * 65536u;
      if (res_off >= res->vk_buffer_size || Off >= buf->vk_buffer_size)
         return;
      uint64_t num_tiles = 0;
      if (!pSize) {
         uint64_t total_tiles = (res->desc.Width + 65535u) / 65536u;
         num_tiles = (total_tiles > tile_x) ? (total_tiles - tile_x) : 0u;
      } else if (pSize->UseBox) {
         num_tiles = (uint64_t)pSize->Width;
      } else {
         num_tiles = (uint64_t)pSize->NumTiles;
      }
      if (num_tiles == 0)
         return;
      uint64_t copy_bytes = num_tiles * 65536u;
      if (copy_bytes > res->vk_buffer_size - res_off)
         copy_bytes = res->vk_buffer_size - res_off;
      if (copy_bytes > buf->vk_buffer_size - Off)
         copy_bytes = buf->vk_buffer_size - Off;
      if (copy_bytes == 0)
         return;

      VkBufferCopy region;
      if (buf_to_res) {
         region = (VkBufferCopy){
            .srcOffset = Off, .dstOffset = res_off, .size = copy_bytes,
         };
         cmd->dev->vkt->CmdCopyBuffer(cmd->vk_cmd, buf->vk_buffer,
                                      res->vk_buffer, 1, &region);
         cmdlist_note_buffer_copy(cmd, res, res_off, buf, Off, copy_bytes);
      } else {
         region = (VkBufferCopy){
            .srcOffset = res_off, .dstOffset = Off, .size = copy_bytes,
         };
         cmd->dev->vkt->CmdCopyBuffer(cmd->vk_cmd, res->vk_buffer,
                                      buf->vk_buffer, 1, &region);
         cmdlist_note_buffer_copy(cmd, buf, Off, res, res_off, copy_bytes);
      }
      cmd->has_commands = true;
      return;
   }

   /* Texture tiled resource (1D / 2D / 3D / Array) */
   if (!res->vk_image)
      return;
   if (res->desc.SampleDesc.Count > 1u) {
      aurora_d3d12_log("CopyTiles: MSAA texture (samples=%u) unsupported by VkBufferImageCopy",
                       (unsigned)res->desc.SampleDesc.Count);
      return;
   }

   transition_image(cmd, res,
                    buf_to_res ? VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL
                               : VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);

   uint32_t tw = 1u, th = 1u, td = 1u;
   aurora_d3d12_tile_shape(res->desc.ResourceType, res->desc.Format, 1u,
                           &tw, &th, &td);
   const uint32_t bdim = aurora_d3d12_format_block_dim(res->desc.Format);
   const uint32_t bbytes = aurora_d3d12_format_block_bytes(res->desc.Format);
   const bool is_3d = res->desc.ResourceType == D3D12DDI_RT_TEXTURE3D;
   const uint32_t mips = res->desc.MipLevels ? res->desc.MipLevels : 1u;
   const uint32_t arr = is_3d
      ? 1u : (res->desc.DepthOrArraySize ? res->desc.DepthOrArraySize : 1u);
   const uint32_t planes = aurora_d3d12_format_plane_count(res->desc.Format);
   const uint32_t total_subs = mips * arr * planes;

   const uint32_t base_sub = pCoord ? pCoord->Subresource : 0u;
   const uint32_t base_x = pCoord ? pCoord->X : 0u;
   const uint32_t base_y = pCoord ? pCoord->Y : 0u;
   const uint32_t base_z = pCoord ? pCoord->Z : 0u;

   VkBufferImageCopy batch[64];
   uint32_t batch_count = 0;

   if (pSize && pSize->UseBox) {
      const uint32_t bw = pSize->Width ? pSize->Width : 1u;
      const uint32_t bh = pSize->Height ? pSize->Height : 1u;
      const uint32_t bd = pSize->Depth ? pSize->Depth : 1u;
      uint32_t base_mip = 0, base_layer = 0, base_plane = 0;
      VkImageAspectFlags unused_aspect = VK_IMAGE_ASPECT_COLOR_BIT;
      decompose_subresource(res, base_sub, &base_mip, &base_layer,
                            &base_plane, &unused_aspect);

      uint64_t tile_idx = 0;
      for (uint32_t dz = 0; dz < bd; dz++) {
         uint32_t cur_sub = base_sub;
         uint32_t cur_tz = base_z;
         bool slice_valid = true;
         if (is_3d) {
            cur_tz = base_z + dz;
         } else {
            uint32_t cur_layer = base_layer + dz;
            if (cur_layer >= arr)
               slice_valid = false;
            else
               cur_sub = base_mip + cur_layer * mips + base_plane * mips * arr;
         }
         for (uint32_t dy = 0; dy < bh; dy++) {
            for (uint32_t dx = 0; dx < bw; dx++) {
               if (slice_valid && cur_sub < total_subs) {
                  emit_one_tile_copy(cmd, res, buf, buf_to_res, cur_sub,
                                     base_x + dx, base_y + dy, cur_tz,
                                     tw, th, td, bdim, bbytes,
                                     Off + tile_idx * 65536u,
                                     batch, &batch_count, ARRAY_SIZE(batch));
               }
               tile_idx++;
            }
         }
      }
   } else {
      uint32_t sub = base_sub;
      uint32_t tx = base_x;
      uint32_t ty = base_y;
      uint32_t tz = is_3d ? base_z : 0u;
      const uint64_t avail_bytes =
         (Off < buf->vk_buffer_size) ? (buf->vk_buffer_size - Off) : 0u;
      const uint64_t max_tiles = pSize ? (uint64_t)pSize->NumTiles : UINT64_MAX;
      for (uint64_t tile_idx = 0; tile_idx < max_tiles && sub < total_subs;
           tile_idx++) {
         if (tile_idx > UINT64_MAX / 65536u || tile_idx * 65536u >= avail_bytes)
            break;
         uint32_t mip = 0, layer = 0, plane = 0;
         VkImageAspectFlags unused_aspect = VK_IMAGE_ASPECT_COLOR_BIT;
         decompose_subresource(res, sub, &mip, &layer, &plane, &unused_aspect);
         const uint32_t mw = mip_dim(res->desc.Width, mip);
         const uint32_t mh = mip_dim(res->desc.Height, mip);
         const uint32_t md = is_3d ? mip_dim(res->desc.DepthOrArraySize, mip) : 1u;
         const uint32_t tiles_x = (mw + tw - 1u) / tw;
         const uint32_t tiles_y = (mh + th - 1u) / th;
         const uint32_t tiles_z = is_3d ? ((md + td - 1u) / td) : 1u;

         emit_one_tile_copy(cmd, res, buf, buf_to_res, sub,
                            tx, ty, tz, tw, th, td, bdim, bbytes,
                            Off + tile_idx * 65536u,
                            batch, &batch_count, ARRAY_SIZE(batch));

         tx++;
         if (tx >= tiles_x) {
            tx = 0;
            ty++;
            if (ty >= tiles_y) {
               ty = 0;
               tz++;
               if (tz >= tiles_z) {
                  tz = 0;
                  sub++;
               }
            }
         }
      }
   }

   flush_tile_copy_batch(cmd, res, buf, buf_to_res, batch, &batch_count);
   cmd->has_commands = true;
}

static VOID APIENTRY
aurora_d3d12_Blt(D3D12DDI_HCOMMANDLIST hCmd, CONST D3D12DDIARG_BLT *pArgs)
{ (void)hCmd; (void)pArgs; }

static VOID APIENTRY
aurora_d3d12_SetMarker(D3D12DDI_HCOMMANDLIST hCmd, UINT64 Val)
{ (void)hCmd; (void)Val; }

static VOID APIENTRY
aurora_d3d12_OMSetDepthBounds(D3D12DDI_HCOMMANDLIST hCmd, FLOAT Min, FLOAT Max)
{
   struct aurora_d3d12_cmdlist *cmd =
      (struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate;
   if (!cmd)
      return;
   cmd->depth_bounds_min = Min;
   cmd->depth_bounds_max = Max;
   cmd->gfx_dirty |= AURORA_GFX_DIRTY_DEPTH_BOUNDS;
}

static VOID APIENTRY
aurora_d3d12_SetProtectedResourceSession_0030(
   D3D12DDI_HCOMMANDLIST hCmd, D3D12DDI_HPROTECTEDRESOURCESESSION_0030 hSess)
{ (void)hCmd; (void)hSess; }

static VOID APIENTRY
aurora_d3d12_InitializeMetaCommand_0052(
   D3D12DDI_HCOMMANDLIST hCmd, D3D12DDI_HMETACOMMAND_0052 hMC,
   CONST void *pData, SIZE_T Size)
{ (void)hCmd; (void)hMC; (void)pData; (void)Size; }

static VOID APIENTRY
aurora_d3d12_ExecuteMetaCommand_0052(
   D3D12DDI_HCOMMANDLIST hCmd, D3D12DDI_HMETACOMMAND_0052 hMC,
   CONST void *pData, SIZE_T Size)
{ (void)hCmd; (void)hMC; (void)pData; (void)Size; }

static VOID APIENTRY
aurora_d3d12_RSSetShadingRate_0062(
   D3D12DDI_HCOMMANDLIST hCmd,
   D3D12DDI_SHADING_RATE_0062 Rate,
   const D3D12DDI_SHADING_RATE_COMBINER_0062 *Combiners)
{ (void)hCmd; (void)Rate; (void)Combiners; }

static VOID APIENTRY
aurora_d3d12_RSSetShadingRateImage_0062(
   D3D12DDI_HCOMMANDLIST hCmd, D3D12DDI_HRESOURCE hImg)
{ (void)hCmd; (void)hImg; }

static VOID APIENTRY
aurora_d3d12_OmSetAlphaBlendFactor_0092(D3D12DDI_HCOMMANDLIST hCmd, FLOAT f)
{ (void)hCmd; (void)f; }

/* =========================================================================
 * DDI Function Table Fillers
 * ========================================================================= */
void
aurora_d3d12_fill_cmdalloc_funcs_0025(D3D12DDI_DEVICE_FUNCS_CORE_0025 *f)
{
   f->pfnCalcPrivateCommandAllocatorSize = aurora_d3d12_CalcPrivateCommandAllocatorSize;
   f->pfnCreateCommandAllocator = aurora_d3d12_CreateCommandAllocator;
   f->pfnDestroyCommandAllocator = aurora_d3d12_DestroyCommandAllocator;
   f->pfnResetCommandAllocator = aurora_d3d12_ResetCommandAllocator;
   f->pfnCalcPrivateCommandListSize = aurora_d3d12_CalcPrivateCommandListSize_0001;
   f->pfnCreateCommandList = aurora_d3d12_CreateCommandList_0001;
   f->pfnDestroyCommandList = aurora_d3d12_DestroyCommandList;
}

#define FILL_CMDPOOL_0040(f) do { \
   (f)->pfnCalcPrivateCommandPoolSize = aurora_d3d12_CalcPrivateCommandPoolSize_0040; \
   (f)->pfnCreateCommandPool = aurora_d3d12_CreateCommandPool_0040; \
   (f)->pfnDestroyCommandPool = aurora_d3d12_DestroyCommandPool_0040; \
   (f)->pfnResetCommandPool = aurora_d3d12_ResetCommandPool_0040; \
   (f)->pfnCalcPrivateCommandListSize = aurora_d3d12_CalcPrivateCommandListSize_0040; \
   (f)->pfnCreateCommandList = aurora_d3d12_CreateCommandList_0040; \
   (f)->pfnDestroyCommandList = aurora_d3d12_DestroyCommandList; \
   (f)->pfnCalcPrivateCommandRecorderSize = aurora_d3d12_CalcPrivateCommandRecorderSize_0040; \
   (f)->pfnCreateCommandRecorder = aurora_d3d12_CreateCommandRecorder_0040; \
   (f)->pfnDestroyCommandRecorder = aurora_d3d12_DestroyCommandRecorder_0040; \
   (f)->pfnCommandRecorderSetCommandPoolAsTarget = aurora_d3d12_CommandRecorderSetCommandPoolAsTarget_0040; \
} while (0)

void aurora_d3d12_fill_cmdpool_funcs_0040(D3D12DDI_DEVICE_FUNCS_CORE_0040 *f) { FILL_CMDPOOL_0040(f); }
void aurora_d3d12_fill_cmdpool_funcs_0054(D3D12DDI_DEVICE_FUNCS_CORE_0054 *f) { FILL_CMDPOOL_0040(f); }
void aurora_d3d12_fill_cmdpool_funcs_0075(D3D12DDI_DEVICE_FUNCS_CORE_0075 *f) { FILL_CMDPOOL_0040(f); }
void aurora_d3d12_fill_cmdpool_funcs_0088(D3D12DDI_DEVICE_FUNCS_CORE_0088 *f) { FILL_CMDPOOL_0040(f); }

#define FILL_CMDLIST_BASE(f) do { \
   (f)->pfnCloseCommandList = aurora_d3d12_CloseCommandList; \
   (f)->pfnDrawInstanced = aurora_d3d12_DrawInstanced; \
   (f)->pfnDrawIndexedInstanced = aurora_d3d12_DrawIndexedInstanced; \
   (f)->pfnDispatch = aurora_d3d12_Dispatch; \
   (f)->pfnClearUnorderedAccessViewUint = aurora_d3d12_ClearUAVUint; \
   (f)->pfnClearUnorderedAccessViewFloat = aurora_d3d12_ClearUAVFloat; \
   (f)->pfnClearRenderTargetView = aurora_d3d12_ClearRenderTargetView; \
   (f)->pfnClearDepthStencilView = aurora_d3d12_ClearDepthStencilView; \
   (f)->pfnDiscardResource = aurora_d3d12_DiscardResource; \
   (f)->pfnCopyTextureRegion = aurora_d3d12_CopyTextureRegion; \
   (f)->pfnResourceCopy = aurora_d3d12_ResourceCopy; \
   (f)->pfnCopyTiles = aurora_d3d12_CopyTiles; \
   (f)->pfnCopyBufferRegion = aurora_d3d12_CopyBufferRegion; \
   (f)->pfnResourceResolveSubresource = aurora_d3d12_ResourceResolveSubresource; \
   (f)->pfnExecuteBundle = aurora_d3d12_ExecuteBundle; \
   (f)->pfnExecuteIndirect = aurora_d3d12_ExecuteIndirect; \
   (f)->pfnResourceBarrier = aurora_d3d12_ResourceBarrier; \
   (f)->pfnBlt = aurora_d3d12_Blt; \
   (f)->pfnBeginQuery = aurora_d3d12_BeginQuery; \
   (f)->pfnEndQuery = aurora_d3d12_EndQuery; \
   (f)->pfnResolveQueryData = aurora_d3d12_ResolveQueryData; \
   (f)->pfnSetPredication = aurora_d3d12_SetPredication; \
   (f)->pfnIaSetTopology = aurora_d3d12_IASetTopology; \
   (f)->pfnRsSetViewports = aurora_d3d12_RSSetViewports; \
   (f)->pfnRsSetScissorRects = aurora_d3d12_RSSetScissorRects; \
   (f)->pfnOmSetBlendFactor = aurora_d3d12_OMSetBlendFactor; \
   (f)->pfnOmSetStencilRef = aurora_d3d12_OMSetStencilRef; \
   (f)->pfnSetPipelineState = aurora_d3d12_SetPipelineState; \
   (f)->pfnSetDescriptorHeaps = aurora_d3d12_SetDescriptorHeaps; \
   (f)->pfnSetComputeRootSignature = aurora_d3d12_SetComputeRootSignature; \
   (f)->pfnSetGraphicsRootSignature = aurora_d3d12_SetGraphicsRootSignature; \
   (f)->pfnSetComputeRootDescriptorTable = aurora_d3d12_SetComputeRootDescriptorTable; \
   (f)->pfnSetGraphicsRootDescriptorTable = aurora_d3d12_SetGraphicsRootDescriptorTable; \
   (f)->pfnSetComputeRoot32BitConstant = aurora_d3d12_SetComputeRoot32BitConstant; \
   (f)->pfnSetGraphicsRoot32BitConstant = aurora_d3d12_SetGraphicsRoot32BitConstant; \
   (f)->pfnSetComputeRoot32BitConstants = aurora_d3d12_SetComputeRoot32BitConstants; \
   (f)->pfnSetGraphicsRoot32BitConstants = aurora_d3d12_SetGraphicsRoot32BitConstants; \
   (f)->pfnSetComputeRootConstantBufferView = aurora_d3d12_SetComputeRootBufferView; \
   (f)->pfnSetGraphicsRootConstantBufferView = aurora_d3d12_SetGraphicsRootBufferView; \
   (f)->pfnSetComputeRootShaderResourceView = aurora_d3d12_SetComputeRootBufferView; \
   (f)->pfnSetGraphicsRootShaderResourceView = aurora_d3d12_SetGraphicsRootBufferView; \
   (f)->pfnSetComputeRootUnorderedAccessView = aurora_d3d12_SetComputeRootBufferView; \
   (f)->pfnSetGraphicsRootUnorderedAccessView = aurora_d3d12_SetGraphicsRootBufferView; \
   (f)->pfnIASetIndexBuffer = aurora_d3d12_IASetIndexBuffer; \
   (f)->pfnIASetVertexBuffers = aurora_d3d12_IASetVertexBuffers; \
   (f)->pfnSOSetTargets = aurora_d3d12_SOSetTargets; \
   (f)->pfnOMSetRenderTargets = aurora_d3d12_OMSetRenderTargets; \
   (f)->pfnSetMarker = aurora_d3d12_SetMarker; \
   (f)->pfnClearRootArguments = aurora_d3d12_ClearRootArguments; \
   (f)->pfnAtomicCopyBufferRegion = aurora_d3d12_CopyBufferRegion; \
   (f)->pfnOMSetDepthBounds = aurora_d3d12_OMSetDepthBounds; \
} while (0)

#define FILL_CMDLIST_0040_EXTRA(f) do { \
   (f)->pfnResetCommandList = aurora_d3d12_ResetCommandList_0040; \
   (f)->pfnSetSamplePositions = aurora_d3d12_SetSamplePositions_0027; \
   (f)->pfnResourceResolveSubresourceRegion = aurora_d3d12_ResourceResolveSubresourceRegion_0027; \
   (f)->pfnSetProtectedResourceSession = aurora_d3d12_SetProtectedResourceSession_0030; \
   (f)->pfnWriteBufferImmediate = aurora_d3d12_WriteBufferImmediate_0032; \
   (f)->pfnSetViewInstanceMask = aurora_d3d12_SetViewInstanceMask_0033; \
} while (0)

void
aurora_d3d12_fill_cmdlist_table_0025(D3D12DDI_COMMAND_LIST_FUNCS_3D_0025 *f)
{
   FILL_CMDLIST_BASE(f);
   f->pfnResetCommandList = aurora_d3d12_ResetCommandList_0001;
   f->pfnPresent = aurora_d3d12_Present_0003;
}

void
aurora_d3d12_fill_cmdlist_table_0040(D3D12DDI_COMMAND_LIST_FUNCS_3D_0040 *f)
{
   FILL_CMDLIST_BASE(f);
   FILL_CMDLIST_0040_EXTRA(f);
   f->pfnPresent = aurora_d3d12_Present_0028;
}

void
aurora_d3d12_fill_cmdlist_table_0054(D3D12DDI_COMMAND_LIST_FUNCS_3D_0054 *f)
{
   FILL_CMDLIST_BASE(f);
   FILL_CMDLIST_0040_EXTRA(f);
   f->pfnPresent = aurora_d3d12_Present_0051;
   f->pfnInitializeMetaCommand = aurora_d3d12_InitializeMetaCommand_0052;
   f->pfnExecuteMetaCommand = aurora_d3d12_ExecuteMetaCommand_0052;
}

void
aurora_d3d12_fill_cmdlist_table_0074(D3D12DDI_COMMAND_LIST_FUNCS_3D_0074 *f)
{
   FILL_CMDLIST_BASE(f);
   FILL_CMDLIST_0040_EXTRA(f);
   f->pfnPresent = aurora_d3d12_Present_0051;
   f->pfnInitializeMetaCommand = aurora_d3d12_InitializeMetaCommand_0052;
   f->pfnExecuteMetaCommand = aurora_d3d12_ExecuteMetaCommand_0052;
   f->pfnRSSetShadingRate = aurora_d3d12_RSSetShadingRate_0062;
   f->pfnRSSetShadingRateImage = aurora_d3d12_RSSetShadingRateImage_0062;
   f->pfnDispatchMesh = aurora_d3d12_DispatchMesh_0074;
}

void
aurora_d3d12_fill_cmdlist_table_0094(D3D12DDI_COMMAND_LIST_FUNCS_3D_0094 *f)
{
   FILL_CMDLIST_BASE(f);
   FILL_CMDLIST_0040_EXTRA(f);
   f->pfnPresent = aurora_d3d12_Present_0051;
   f->pfnInitializeMetaCommand = aurora_d3d12_InitializeMetaCommand_0052;
   f->pfnExecuteMetaCommand = aurora_d3d12_ExecuteMetaCommand_0052;
   f->pfnRSSetShadingRate = aurora_d3d12_RSSetShadingRate_0062;
   f->pfnRSSetShadingRateImage = aurora_d3d12_RSSetShadingRateImage_0062;
   f->pfnDispatchMesh = aurora_d3d12_DispatchMesh_0074;
   f->pfnBarrier = aurora_d3d12_Barrier_0094;
   f->pfnOmSetAlphaBlendFactor = aurora_d3d12_OmSetAlphaBlendFactor_0092;
}

void
aurora_d3d12_fill_render_pass_table_0043(D3D12DDI_RENDER_PASS_FUNCS_0043 *f)
{
   f->pfnBeginRenderPass = aurora_d3d12_BeginRenderPass_0043;
   f->pfnEndRenderPass = aurora_d3d12_EndRenderPass_0053;
}

void
aurora_d3d12_fill_render_pass_table_0053(D3D12DDI_RENDER_PASS_FUNCS_0053 *f)
{
   f->pfnBeginRenderPass = aurora_d3d12_BeginRenderPass_0053;
   f->pfnEndRenderPass = aurora_d3d12_EndRenderPass_0053;
}

#define FILL_VIDEO_CMDLIST_COMMON(f) do { \
   (f)->pfnCloseCommandList = aurora_d3d12_CloseCommandList; \
   (f)->pfnResetCommandList = aurora_d3d12_ResetCommandList_0040; \
   (f)->pfnDiscardResource = aurora_d3d12_DiscardResource; \
   (f)->pfnSetMarker = aurora_d3d12_SetMarker; \
   (f)->pfnSetPredication = aurora_d3d12_SetPredication; \
   (f)->pfnBeginQuery = aurora_d3d12_BeginQuery; \
   (f)->pfnEndQuery = aurora_d3d12_EndQuery; \
   (f)->pfnResolveQueryData = aurora_d3d12_ResolveQueryData; \
   (f)->pfnResourceBarrier = aurora_d3d12_ResourceBarrier; \
   (f)->pfnSetProtectedResourceSession = aurora_d3d12_SetProtectedResourceSession_0030; \
   (f)->pfnWriteBufferImmediate = aurora_d3d12_WriteBufferImmediate_0032; \
} while (0)

void
aurora_d3d12_fill_video_decode_cmdlist_common_0063(
   D3D12DDI_COMMAND_LIST_FUNCS_VIDEO_DECODE_0063 *f)
{
   FILL_VIDEO_CMDLIST_COMMON(f);
}

void
aurora_d3d12_fill_video_decode_cmdlist_common_0094(
   D3D12DDI_COMMAND_LIST_FUNCS_VIDEO_DECODE_0094 *f)
{
   FILL_VIDEO_CMDLIST_COMMON(f);
   f->pfnBarrier = aurora_d3d12_Barrier_0094;
}

void
aurora_d3d12_fill_video_encode_cmdlist_common_0082_0(
   D3D12DDI_COMMAND_LIST_FUNCS_VIDEO_ENCODE_0082_0 *f)
{
   FILL_VIDEO_CMDLIST_COMMON(f);
}

void
aurora_d3d12_fill_video_encode_cmdlist_common_0094(
   D3D12DDI_COMMAND_LIST_FUNCS_VIDEO_ENCODE_0094 *f)
{
   FILL_VIDEO_CMDLIST_COMMON(f);
   f->pfnBarrier = aurora_d3d12_Barrier_0094;
}

void
aurora_d3d12_fill_video_process_cmdlist_common_0063(
   D3D12DDI_COMMAND_LIST_FUNCS_VIDEO_PROCESS_0063 *f)
{
   FILL_VIDEO_CMDLIST_COMMON(f);
}

void
aurora_d3d12_fill_video_process_cmdlist_common_0094(
   D3D12DDI_COMMAND_LIST_FUNCS_VIDEO_PROCESS_0094 *f)
{
   FILL_VIDEO_CMDLIST_COMMON(f);
   f->pfnBarrier = aurora_d3d12_Barrier_0094;
}
