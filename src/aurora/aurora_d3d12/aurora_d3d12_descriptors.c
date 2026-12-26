/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * D3D12 Descriptor Heaps and Views (CBV, SRV, UAV, Sampler, RTV, DSV, RT AS),
 * refcounted Vulkan view lifetimes, custom border colors, and exact format/swizzle
 * mappings (A8_UNORM, B8G8R8X8, depth/stencil planes, 3D RTV/UAV slices, cubes).
 */

#include "aurora_d3d12.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static volatile LONG64 g_gpu_heap_counter = 1;

/* =========================================================================
 * Refcounted Vulkan View Owner (prevents leaks on overwrite & UAF in-flight)
 * ========================================================================= */
static struct aurora_d3d12_view_ref *
create_view_ref(struct aurora_d3d12_device *dev,
                VkImageView img_view,
                VkBufferView buf_view,
                VkSampler sampler)
{
   if (!img_view && !buf_view && !sampler)
      return NULL;
   struct aurora_d3d12_view_ref *vr =
      (struct aurora_d3d12_view_ref *)calloc(1, sizeof(*vr));
   if (!vr)
      return NULL;
   vr->refcount = 1;
   vr->dev = dev;
   vr->vk_image_view = img_view;
   vr->vk_buffer_view = buf_view;
   vr->vk_sampler = sampler;
   return vr;
}

void
aurora_d3d12_view_ref_add(struct aurora_d3d12_view_ref *vr)
{
   if (vr)
      InterlockedIncrement(&vr->refcount);
}

void
aurora_d3d12_view_ref_release(struct aurora_d3d12_view_ref *vr)
{
   if (!vr)
      return;
   if (InterlockedDecrement(&vr->refcount) == 0) {
      struct aurora_d3d12_device *dev = vr->dev;
      if (dev && dev->hk_ready && dev->vkt && dev->vk_device) {
         if (vr->vk_image_view)
            dev->vkt->DestroyImageView(dev->vk_device, vr->vk_image_view, NULL);
         if (vr->vk_image_view_alt)
            dev->vkt->DestroyImageView(dev->vk_device, vr->vk_image_view_alt,
                                       NULL);
         if (vr->vk_buffer_view)
            dev->vkt->DestroyBufferView(dev->vk_device, vr->vk_buffer_view, NULL);
         if (vr->vk_sampler)
            dev->vkt->DestroySampler(dev->vk_device, vr->vk_sampler, NULL);
      }
      aurora_d3d12_res_ref_release(vr->alt_res_ref);
      free(vr);
   }
}

static inline void
release_slot_views(struct aurora_d3d12_descriptor *slot)
{
   if (!slot)
      return;
   if (slot->view_ref) {
      aurora_d3d12_view_ref_release(slot->view_ref);
      slot->view_ref = NULL;
   }
   if (slot->res_ref) {
      aurora_d3d12_res_ref_release(slot->res_ref);
      slot->res_ref = NULL;
   }
   if (slot->counter_res_ref) {
      aurora_d3d12_res_ref_release(slot->counter_res_ref);
      slot->counter_res_ref = NULL;
   }
   slot->vk_image_view = VK_NULL_HANDLE;
   slot->vk_buffer_view = VK_NULL_HANDLE;
   slot->vk_sampler = VK_NULL_HANDLE;
}

static inline struct aurora_d3d12_desc_heap *
find_heap_for_slot_locked(const struct aurora_d3d12_device *dev,
                          const struct aurora_d3d12_descriptor *slot)
{
   if (!dev || !slot || dev->desc_heap_span_count == 0u)
      return NULL;
   uintptr_t addr = (uintptr_t)slot;
   uint32_t lo = 0u, hi = dev->desc_heap_span_count;
   while (lo < hi) {
      uint32_t mid = lo + ((hi - lo) >> 1);
      const struct aurora_d3d12_desc_heap_span *sp = &dev->desc_heap_spans[mid];
      if (addr < sp->start)
         hi = mid;
      else if (addr >= sp->end)
         lo = mid + 1u;
      else
         return sp->heap;
   }
   return NULL;
}

static inline void
note_heap_range_written(struct aurora_d3d12_desc_heap *h,
                        const struct aurora_d3d12_descriptor *first_slot,
                        uint32_t count)
{
   if (!h || !h->slots || !first_slot || count == 0u)
      return;
   if (first_slot < h->slots || first_slot >= h->slots + h->num_descriptors)
      return;
   uint32_t idx = (uint32_t)(first_slot - h->slots);
   uint32_t end = idx + count;
   if (end > h->num_descriptors)
      end = h->num_descriptors;
   uint32_t c_lo = idx >> AURORA_DESC_CHUNK_SHIFT;
   uint32_t c_hi = (end - 1u) >> AURORA_DESC_CHUNK_SHIFT;
   if (c_hi >= h->num_chunks)
      c_hi = h->num_chunks - 1u;

   AcquireSRWLockExclusive(&h->gen_lock);
   if (end > h->max_written_plus1)
      h->max_written_plus1 = end;
   uint64_t gen = ++h->write_gen;
   if (h->chunk_gens) {
      for (uint32_t c = c_lo; c <= c_hi; c++)
         h->chunk_gens[c] = gen;
   }
   ReleaseSRWLockExclusive(&h->gen_lock);
}

/* Retain displaced view_refs on a descriptor heap that owns persistent
 * bindless VkDescriptorSets so command lists recorded on other allocators
 * cannot race with premature VkImageView/VkBufferView destruction. Each entry
 * records per-timeline submit watermarks and is reclaimed non-blockingly via
 * GetSemaphoreCounterValue(), falling back to serialized QueueWaitIdle() only
 * if uncompleted retirements exceed 16,384 entries.
 * Caller holds dev->desc_lock (shared) so h remains alive. */
static inline bool
heap_retire_bindless_views_batch(struct aurora_d3d12_device *dev,
                                 struct aurora_d3d12_desc_heap *h,
                                 struct aurora_d3d12_view_ref **vrs,
                                 uint32_t vr_count,
                                 bool *try_reclaim_out)
{
   if (!dev || !h || !vrs || vr_count == 0u ||
       __atomic_load_n(&h->bindless_entry_count, __ATOMIC_ACQUIRE) == 0u)
      return false;

   uint64_t snap_seq[AURORA_QCLASS_COUNT * AURORA_D3D12_MAX_QUEUES_PER_FAM];
   uint64_t snap_wait[AURORA_QCLASS_COUNT * AURORA_D3D12_MAX_QUEUES_PER_FAM];
   uint32_t tl_cnt = dev->retire_timeline_count;
   if (tl_cnt > ARRAY_SIZE(snap_seq))
      tl_cnt = ARRAY_SIZE(snap_seq);

   AcquireSRWLockExclusive(&h->retire_lock);
   if (__atomic_load_n(&h->bindless_entry_count, __ATOMIC_ACQUIRE) == 0u) {
      ReleaseSRWLockExclusive(&h->retire_lock);
      return false;
   }
   uint32_t needed = h->retired_view_count + vr_count;
   if (needed > h->retired_view_cap) {
      uint32_t ncap = h->retired_view_cap ? h->retired_view_cap * 2u : 64u;
      while (ncap < needed)
         ncap *= 2u;
      struct aurora_d3d12_retired_view *arr =
         (struct aurora_d3d12_retired_view *)realloc(h->retired_views,
                                                     ncap * sizeof(*arr));
      if (!arr) {
         ReleaseSRWLockExclusive(&h->retire_lock);
         return false;
      }
      h->retired_views = arr;
      h->retired_view_cap = ncap;
   }
   for (uint32_t t = 0; t < tl_cnt; t++) {
      struct aurora_d3d12_retire_timeline *tl = &dev->retire_timelines[t];
      AcquireSRWLockExclusive(&tl->prep_lock);
      if (tl->active_prep_count == 0u && tl->oom_active_preps == 0u) {
         snap_seq[t] = tl->submitted_seq;
         snap_wait[t] = 0u;
      } else {
         snap_seq[t] = 0u;
         snap_wait[t] = tl->next_prep_id;
      }
      ReleaseSRWLockExclusive(&tl->prep_lock);
   }
   uint32_t prev_cnt = h->retired_view_count;
   for (uint32_t k = 0; k < vr_count; k++) {
      struct aurora_d3d12_retired_view *ent =
         &h->retired_views[h->retired_view_count++];
      memset(ent, 0, sizeof(*ent));
      ent->vr = vrs[k];
      for (uint32_t t = 0; t < tl_cnt; t++) {
         ent->seq[t] = snap_seq[t];
         ent->wait_prep_id[t] = snap_wait[t];
      }
   }
   if (h->retired_view_count >= 256u &&
       (h->retired_view_count >> 8) > (prev_cnt >> 8))
      *try_reclaim_out = true;
   ReleaseSRWLockExclusive(&h->retire_lock);
   return true;
}

static inline void
wait_all_queues_idle_serialized(struct aurora_d3d12_device *dev)
{
   if (!dev || !dev->hk_ready || !dev->vkt || !dev->vk_device)
      return;
   VkQueue  seen_queues[AURORA_QCLASS_COUNT * AURORA_D3D12_MAX_QUEUES_PER_FAM];
   SRWLOCK *seen_locks[AURORA_QCLASS_COUNT * AURORA_D3D12_MAX_QUEUES_PER_FAM];
   uint32_t seen_count = 0;

   for (uint32_t c = 0; c < AURORA_QCLASS_COUNT; c++) {
      uint32_t cnt = dev->qcount[c];
      if (cnt > AURORA_D3D12_MAX_QUEUES_PER_FAM)
         cnt = AURORA_D3D12_MAX_QUEUES_PER_FAM;
      for (uint32_t q = 0; q < cnt; q++) {
         VkQueue vkq = dev->vk_queues[c][q];
         if (!vkq)
            continue;
         bool dup = false;
         for (uint32_t k = 0; k < seen_count; k++) {
            if (seen_queues[k] == vkq) {
               dup = true;
               break;
            }
         }
         if (dup)
            continue;
         SRWLOCK *lk = dev->vk_queue_lock_ptrs[c][q]
                          ? dev->vk_queue_lock_ptrs[c][q]
                          : &dev->queue_lock;
         seen_queues[seen_count] = vkq;
         seen_locks[seen_count] = lk;
         seen_count++;
      }
   }
   if (seen_count > 0) {
      for (uint32_t i = 0; i < seen_count; i++) {
         AcquireSRWLockExclusive(seen_locks[i]);
         dev->vkt->QueueWaitIdle(seen_queues[i]);
         ReleaseSRWLockExclusive(seen_locks[i]);
      }
   } else if (dev->vk_queue) {
      AcquireSRWLockExclusive(&dev->queue_lock);
      dev->vkt->QueueWaitIdle(dev->vk_queue);
      ReleaseSRWLockExclusive(&dev->queue_lock);
   }
}

static inline void
reclaim_retired_bindless_views(struct aurora_d3d12_device *dev,
                               struct aurora_d3d12_desc_heap *h)
{
   if (!dev || !h || !dev->hk_ready || !dev->vkt || !dev->vk_device)
      return;

   uint64_t done[AURORA_QCLASS_COUNT * AURORA_D3D12_MAX_QUEUES_PER_FAM];
   uint32_t tl_cnt = dev->retire_timeline_count;
   if (tl_cnt > ARRAY_SIZE(done))
      tl_cnt = ARRAY_SIZE(done);
   bool have_sems = (tl_cnt > 0);
   for (uint32_t t = 0; t < tl_cnt; t++) {
      done[t] = 0;
      if (!dev->retire_timelines[t].sem ||
          dev->vkt->GetSemaphoreCounterValue(
             dev->vk_device, dev->retire_timelines[t].sem, &done[t]) != VK_SUCCESS) {
         have_sems = false;
      }
   }

   struct aurora_d3d12_view_ref **ready = NULL;
   uint32_t ready_cnt = 0;
   struct aurora_d3d12_retired_view *fallback_arr = NULL;
   uint32_t fallback_cnt = 0;

   AcquireSRWLockShared(&dev->desc_lock);
   bool alive = false;
   for (struct aurora_d3d12_desc_heap *it = dev->desc_heap_list; it; it = it->next) {
      if (it == h) {
         alive = true;
         break;
      }
   }
   if (alive)
      AcquireSRWLockExclusive(&h->retire_lock);
   if (alive && h->retired_view_count > 0) {
      uint64_t cur_submitted[AURORA_QCLASS_COUNT * AURORA_D3D12_MAX_QUEUES_PER_FAM];
      uint64_t min_active[AURORA_QCLASS_COUNT * AURORA_D3D12_MAX_QUEUES_PER_FAM];
      for (uint32_t t = 0; t < tl_cnt; t++) {
         struct aurora_d3d12_retire_timeline *tl = &dev->retire_timelines[t];
         AcquireSRWLockExclusive(&tl->prep_lock);
         cur_submitted[t] = tl->submitted_seq;
         if (tl->oom_active_preps > 0u) {
            min_active[t] = 0u;
         } else if (tl->active_prep_count == 0u) {
            min_active[t] = UINT64_MAX;
         } else {
            uint64_t m = tl->active_preps[0];
            for (uint32_t k = 1u; k < tl->active_prep_count; k++) {
               if (tl->active_preps[k] < m)
                  m = tl->active_preps[k];
            }
            min_active[t] = m;
         }
         ReleaseSRWLockExclusive(&tl->prep_lock);
      }

      if (have_sems) {
         uint32_t ready_cap = 0;
         uint32_t kept = 0;
         for (uint32_t i = 0; i < h->retired_view_count; i++) {
            struct aurora_d3d12_retired_view *ent = &h->retired_views[i];
            bool finished = true;
            for (uint32_t t = 0; t < tl_cnt; t++) {
               if (ent->wait_prep_id[t] != 0u) {
                  if (min_active[t] > ent->wait_prep_id[t]) {
                     ent->seq[t] = cur_submitted[t];
                     ent->wait_prep_id[t] = 0u;
                  } else {
                     finished = false;
                  }
               }
               if (ent->wait_prep_id[t] == 0u && ent->seq[t] > done[t])
                  finished = false;
            }
            if (finished) {
               if (ready_cnt == ready_cap) {
                  uint32_t ncap = ready_cap ? ready_cap * 2u : 256u;
                  struct aurora_d3d12_view_ref **nr =
                     (struct aurora_d3d12_view_ref **)realloc(ready,
                                                              ncap * sizeof(*nr));
                  if (!nr) {
                     /* Out of host memory: retain entry and stop sweeping. */
                     if (kept != i)
                        h->retired_views[kept] = h->retired_views[i];
                     kept++;
                     continue;
                  }
                  ready = nr;
                  ready_cap = ncap;
               }
               ready[ready_cnt++] = ent->vr;
            } else {
               if (kept != i)
                  h->retired_views[kept] = h->retired_views[i];
               kept++;
            }
         }
         h->retired_view_count = kept;
      } else {
         /* Even without timeline semaphores, resolve wait_prep_id barriers so
          * only entries whose preparers have already submitted enter the
          * QueueWaitIdle fallback below. */
         for (uint32_t i = 0; i < h->retired_view_count; i++) {
            struct aurora_d3d12_retired_view *ent = &h->retired_views[i];
            for (uint32_t t = 0; t < tl_cnt; t++) {
               if (ent->wait_prep_id[t] != 0u &&
                   min_active[t] > ent->wait_prep_id[t]) {
                  ent->seq[t] = cur_submitted[t];
                  ent->wait_prep_id[t] = 0u;
               }
            }
         }
      }
      /* Pathological overflow cap (or timeline semaphore unavailable):
       * detach only entries whose preparing batches have all submitted for a
       * serialized QueueWaitIdle drain; keep still-preparing entries deferred
       * so an unsubmitted preparer can never observe a destroyed view. */
      if ((!have_sems && h->retired_view_count >= 1024u) ||
          h->retired_view_count >= 16384u) {
         uint32_t detach_cnt = 0;
         for (uint32_t i = 0; i < h->retired_view_count; i++) {
            bool all_submitted = true;
            for (uint32_t t = 0; t < tl_cnt; t++) {
               if (h->retired_views[i].wait_prep_id[t] != 0u) {
                  all_submitted = false;
                  break;
               }
            }
            if (all_submitted)
               detach_cnt++;
         }
         if (detach_cnt > 0u) {
            fallback_arr = (struct aurora_d3d12_retired_view *)malloc(
               detach_cnt * sizeof(*fallback_arr));
            if (fallback_arr) {
               uint32_t kept = 0;
               for (uint32_t i = 0; i < h->retired_view_count; i++) {
                  bool all_submitted = true;
                  for (uint32_t t = 0; t < tl_cnt; t++) {
                     if (h->retired_views[i].wait_prep_id[t] != 0u) {
                        all_submitted = false;
                        break;
                     }
                  }
                  if (all_submitted) {
                     fallback_arr[fallback_cnt++] = h->retired_views[i];
                  } else {
                     if (kept != i)
                        h->retired_views[kept] = h->retired_views[i];
                     kept++;
                  }
               }
               h->retired_view_count = kept;
            }
         }
      }
   }
   if (alive)
      ReleaseSRWLockExclusive(&h->retire_lock);
   ReleaseSRWLockShared(&dev->desc_lock);

   for (uint32_t i = 0; i < ready_cnt; i++)
      aurora_d3d12_view_ref_release(ready[i]);
   free(ready);

   if (fallback_arr) {
      wait_all_queues_idle_serialized(dev);
      for (uint32_t i = 0; i < fallback_cnt; i++)
         aurora_d3d12_view_ref_release(fallback_arr[i].vr);
      free(fallback_arr);
   }
}

static inline void
commit_descriptor_slot(struct aurora_d3d12_device *dev,
                       struct aurora_d3d12_descriptor *slot,
                       const struct aurora_d3d12_descriptor *tmp)
{
   bool try_reclaim = false;
   struct aurora_d3d12_desc_heap *h = NULL;
   uint32_t shard = aurora_d3d12_desc_slot_shard(slot);
   if (dev) {
      AcquireSRWLockShared(&dev->desc_lock);
      h = find_heap_for_slot_locked(dev, slot);
      AcquireSRWLockExclusive(&dev->desc_slot_locks[shard].lock);
   }
   struct aurora_d3d12_view_ref *old_vr = slot->view_ref;
   struct aurora_d3d12_res_ref *old_rr = slot->res_ref;
   struct aurora_d3d12_res_ref *old_cr = slot->counter_res_ref;
   *slot = *tmp;
   if (dev)
      ReleaseSRWLockExclusive(&dev->desc_slot_locks[shard].lock);
   if (h) {
      note_heap_range_written(h, slot, 1u);
      if (old_vr &&
          heap_retire_bindless_views_batch(dev, h, &old_vr, 1u, &try_reclaim))
         old_vr = NULL;
   }
   if (dev)
      ReleaseSRWLockShared(&dev->desc_lock);
   aurora_d3d12_view_ref_release(old_vr);
   aurora_d3d12_res_ref_release(old_rr);
   aurora_d3d12_res_ref_release(old_cr);
   if (try_reclaim)
      reclaim_retired_bindless_views(dev, h);
}

/* =========================================================================
 * Sampler Creation (with VK_EXT_custom_border_color & Min/Max reduction)
 * ========================================================================= */
static VkSamplerAddressMode
conv_address_mode(D3D12DDI_TEXTURE_ADDRESS_MODE m)
{
   switch (m) {
   case D3D12DDI_TEXTURE_ADDRESS_MODE_WRAP: return VK_SAMPLER_ADDRESS_MODE_REPEAT;
   case D3D12DDI_TEXTURE_ADDRESS_MODE_MIRROR: return VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT;
   case D3D12DDI_TEXTURE_ADDRESS_MODE_CLAMP: return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
   case D3D12DDI_TEXTURE_ADDRESS_MODE_BORDER: return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
   case D3D12DDI_TEXTURE_ADDRESS_MODE_MIRRORONCE: return VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE;
   default: return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
   }
}

static VkCompareOp
conv_compare_op(D3D12DDI_COMPARISON_FUNC f)
{
   switch (f) {
   case D3D12DDI_COMPARISON_FUNC_NEVER: return VK_COMPARE_OP_NEVER;
   case D3D12DDI_COMPARISON_FUNC_LESS: return VK_COMPARE_OP_LESS;
   case D3D12DDI_COMPARISON_FUNC_EQUAL: return VK_COMPARE_OP_EQUAL;
   case D3D12DDI_COMPARISON_FUNC_LESS_EQUAL: return VK_COMPARE_OP_LESS_OR_EQUAL;
   case D3D12DDI_COMPARISON_FUNC_GREATER: return VK_COMPARE_OP_GREATER;
   case D3D12DDI_COMPARISON_FUNC_NOT_EQUAL: return VK_COMPARE_OP_NOT_EQUAL;
   case D3D12DDI_COMPARISON_FUNC_GREATER_EQUAL: return VK_COMPARE_OP_GREATER_OR_EQUAL;
   case D3D12DDI_COMPARISON_FUNC_ALWAYS: return VK_COMPARE_OP_ALWAYS;
   default: return VK_COMPARE_OP_ALWAYS;
   }
}

VkSampler
aurora_d3d12_create_vk_sampler(struct aurora_d3d12_device *dev,
                               const D3D12DDI_SAMPLER_DESC *d)
{
   if (!dev || !dev->hk_ready || !d)
      return VK_NULL_HANDLE;

   bool is_aniso = D3D12DDI_DECODE_IS_ANISOTROPIC_FILTER(d->Filter) &&
                   dev->vk_caps.sampler_anisotropy;
   float max_aniso = d->MaxAnisotropy > 0 ? (float)d->MaxAnisotropy : 1.0f;
   if (dev->vk_caps.max_sampler_anisotropy > 0 &&
       max_aniso > (float)dev->vk_caps.max_sampler_anisotropy)
      max_aniso = (float)dev->vk_caps.max_sampler_anisotropy;

   float r = d->BorderColor[0];
   float g = d->BorderColor[1];
   float b = d->BorderColor[2];
   float a = d->BorderColor[3];

   VkBorderColor bc = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
   bool use_custom_bc = false;
   if (r == 0.0f && g == 0.0f && b == 0.0f && a == 0.0f) {
      bc = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
   } else if (r == 0.0f && g == 0.0f && b == 0.0f && a == 1.0f) {
      bc = VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK;
   } else if (r == 1.0f && g == 1.0f && b == 1.0f && a == 1.0f) {
      bc = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;
   } else if (dev->vk_caps.ext_custom_border_color) {
      bc = VK_BORDER_COLOR_FLOAT_CUSTOM_EXT;
      use_custom_bc = true;
   } else {
      bc = (r > 0.5f) ? VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE
                      : (a > 0.5f ? VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK
                                  : VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK);
   }

   VkSamplerCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
      .minFilter = (D3D12DDI_DECODE_MIN_FILTER(d->Filter) ==
                    D3D12DDI_FILTER_TYPE_LINEAR)
                      ? VK_FILTER_LINEAR : VK_FILTER_NEAREST,
      .magFilter = (D3D12DDI_DECODE_MAG_FILTER(d->Filter) ==
                    D3D12DDI_FILTER_TYPE_LINEAR)
                      ? VK_FILTER_LINEAR : VK_FILTER_NEAREST,
      .mipmapMode = (D3D12DDI_DECODE_MIP_FILTER(d->Filter) ==
                     D3D12DDI_FILTER_TYPE_LINEAR)
                       ? VK_SAMPLER_MIPMAP_MODE_LINEAR
                       : VK_SAMPLER_MIPMAP_MODE_NEAREST,
      .addressModeU = conv_address_mode(d->AddressU),
      .addressModeV = conv_address_mode(d->AddressV),
      .addressModeW = conv_address_mode(d->AddressW),
      .mipLodBias = d->MipLODBias,
      .anisotropyEnable = is_aniso ? VK_TRUE : VK_FALSE,
      .maxAnisotropy = max_aniso,
      .compareEnable = D3D12DDI_DECODE_IS_COMPARISON_FILTER(d->Filter) ?
         VK_TRUE : VK_FALSE,
      .compareOp = conv_compare_op(d->ComparisonFunc),
      .minLod = d->MinLOD,
      .maxLod = d->MaxLOD,
      .borderColor = bc,
   };

   VkSamplerCustomBorderColorCreateInfoEXT custom_bc = {
      .sType = VK_STRUCTURE_TYPE_SAMPLER_CUSTOM_BORDER_COLOR_CREATE_INFO_EXT,
      .format = VK_FORMAT_UNDEFINED,
   };
   if (use_custom_bc) {
      custom_bc.customBorderColor.float32[0] = r;
      custom_bc.customBorderColor.float32[1] = g;
      custom_bc.customBorderColor.float32[2] = b;
      custom_bc.customBorderColor.float32[3] = a;
      custom_bc.pNext = ci.pNext;
      ci.pNext = &custom_bc;
   }

   VkSamplerReductionModeCreateInfo red_ci = {
      .sType = VK_STRUCTURE_TYPE_SAMPLER_REDUCTION_MODE_CREATE_INFO,
      .reductionMode = VK_SAMPLER_REDUCTION_MODE_WEIGHTED_AVERAGE,
   };
   UINT red_type = D3D12DDI_DECODE_FILTER_REDUCTION(d->Filter);
   if (red_type == D3D12DDI_FILTER_REDUCTION_TYPE_MINIMUM) {
      red_ci.reductionMode = VK_SAMPLER_REDUCTION_MODE_MIN;
      red_ci.pNext = ci.pNext;
      ci.pNext = &red_ci;
   } else if (red_type == D3D12DDI_FILTER_REDUCTION_TYPE_MAXIMUM) {
      red_ci.reductionMode = VK_SAMPLER_REDUCTION_MODE_MAX;
      red_ci.pNext = ci.pNext;
      ci.pNext = &red_ci;
   }

   VkSampler sampler = VK_NULL_HANDLE;
   dev->vkt->CreateSampler(dev->vk_device, &ci, NULL, &sampler);
   return sampler;
}

/* =========================================================================
 * Image View Creation & Logical Swizzle Composition
 * ========================================================================= */
static bool
vk_format_is_ds(VkFormat f)
{
   return f == VK_FORMAT_D16_UNORM ||
          f == VK_FORMAT_D32_SFLOAT ||
          f == VK_FORMAT_D24_UNORM_S8_UINT ||
          f == VK_FORMAT_D32_SFLOAT_S8_UINT ||
          f == VK_FORMAT_X8_D24_UNORM_PACK32 ||
          f == VK_FORMAT_S8_UINT;
}

static bool
vk_format_has_stencil(VkFormat f)
{
   return f == VK_FORMAT_D24_UNORM_S8_UINT ||
          f == VK_FORMAT_D32_SFLOAT_S8_UINT ||
          f == VK_FORMAT_S8_UINT;
}

static VkComponentSwizzle
compose_one_swizzle(const VkComponentSwizzle base[4], UINT mapping, UINT shift)
{
   UINT c = (mapping >> shift) & 0x7u;
   switch (c) {
   case 0: return base[0];
   case 1: return base[1];
   case 2: return base[2];
   case 3: return base[3];
   case 4: return VK_COMPONENT_SWIZZLE_ZERO;
   case 5: return VK_COMPONENT_SWIZZLE_ONE;
   default: return VK_COMPONENT_SWIZZLE_IDENTITY;
   }
}

static VkComponentMapping
build_srv_swizzle(DXGI_FORMAT fmt, bool is_stencil_srv, bool is_depth_srv,
                  UINT comp_mapping)
{
   /* Logical D3D12 channels {R, G, B, A} in terms of underlying Vulkan format
    * channels before applying Shader4ComponentMapping. */
   VkComponentSwizzle base[4] = {
      VK_COMPONENT_SWIZZLE_R,
      VK_COMPONENT_SWIZZLE_G,
      VK_COMPONENT_SWIZZLE_B,
      VK_COMPONENT_SWIZZLE_A,
   };

   if (fmt == DXGI_FORMAT_A8_UNORM) {
      /* Backed by VK_FORMAT_R8_UNORM: D3D12 A8 places alpha in A, 0 in RGB. */
      base[0] = VK_COMPONENT_SWIZZLE_ZERO;
      base[1] = VK_COMPONENT_SWIZZLE_ZERO;
      base[2] = VK_COMPONENT_SWIZZLE_ZERO;
      base[3] = VK_COMPONENT_SWIZZLE_R;
   } else if (fmt == DXGI_FORMAT_B8G8R8X8_UNORM ||
              fmt == DXGI_FORMAT_B8G8R8X8_UNORM_SRGB) {
      base[3] = VK_COMPONENT_SWIZZLE_ONE;
   } else if (is_stencil_srv) {
      /* Vulkan stencil aspect reads into R; D3D12 X24_G8 / X32_G8 reads into G. */
      base[0] = VK_COMPONENT_SWIZZLE_ZERO;
      base[1] = VK_COMPONENT_SWIZZLE_R;
      base[2] = VK_COMPONENT_SWIZZLE_ZERO;
      base[3] = VK_COMPONENT_SWIZZLE_ONE;
   } else if (is_depth_srv) {
      base[0] = VK_COMPONENT_SWIZZLE_R;
      base[1] = VK_COMPONENT_SWIZZLE_ZERO;
      base[2] = VK_COMPONENT_SWIZZLE_ZERO;
      base[3] = VK_COMPONENT_SWIZZLE_ONE;
   }

   VkComponentMapping cm = {
      .r = compose_one_swizzle(base, comp_mapping, 0),
      .g = compose_one_swizzle(base, comp_mapping, 3),
      .b = compose_one_swizzle(base, comp_mapping, 6),
      .a = compose_one_swizzle(base, comp_mapping, 9),
   };
   return cm;
}

static VkImageView
create_image_view_ex(struct aurora_d3d12_device *dev,
                     struct aurora_d3d12_resource *res,
                     DXGI_FORMAT fmt,
                     VkImageViewType vtype,
                     uint32_t base_mip, uint32_t mip_count,
                     uint32_t base_layer, uint32_t layer_count,
                     uint32_t plane_slice,
                     UINT comp_mapping,
                     bool is_srv,
                     bool is_dsv,
                     float min_lod,
                     VkImageUsageFlags usage_override)
{
   if (!dev || !dev->hk_ready || !res || !res->vk_image)
      return VK_NULL_HANDLE;

   bool img_is_ds = vk_format_is_ds(res->vk_format);
   bool is_stencil_srv = is_srv &&
      (aurora_d3d12_format_is_stencil_srv(fmt) ||
       (img_is_ds && vk_format_has_stencil(res->vk_format) && plane_slice == 1));
   bool is_depth_srv = is_srv && img_is_ds && !is_stencil_srv;

   VkFormat vk_fmt;
   if (img_is_ds) {
      /* Depth/stencil VkImages must always be viewed with their DS VkFormat. */
      vk_fmt = res->vk_format;
   } else {
      vk_fmt = aurora_d3d12_dxgi_to_vk_format(fmt);
      if (vk_fmt == VK_FORMAT_UNDEFINED)
         vk_fmt = res->vk_format;
   }

   VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
   if (is_dsv) {
      aspect = VK_IMAGE_ASPECT_DEPTH_BIT;
      if (vk_format_has_stencil(vk_fmt))
         aspect |= VK_IMAGE_ASPECT_STENCIL_BIT;
   } else if (img_is_ds) {
      if (is_stencil_srv && vk_format_has_stencil(vk_fmt))
         aspect = VK_IMAGE_ASPECT_STENCIL_BIT;
      else
         aspect = VK_IMAGE_ASPECT_DEPTH_BIT;
   }

   VkComponentMapping cm = {
      .r = VK_COMPONENT_SWIZZLE_IDENTITY,
      .g = VK_COMPONENT_SWIZZLE_IDENTITY,
      .b = VK_COMPONENT_SWIZZLE_IDENTITY,
      .a = VK_COMPONENT_SWIZZLE_IDENTITY,
   };
   if (is_srv)
      cm = build_srv_swizzle(fmt, is_stencil_srv, is_depth_srv, comp_mapping);

   uint32_t eff_mips = (mip_count == UINT32_MAX || mip_count == 0)
                          ? VK_REMAINING_MIP_LEVELS : mip_count;
   uint32_t eff_layers = (layer_count == UINT32_MAX || layer_count == 0)
                            ? VK_REMAINING_ARRAY_LAYERS : layer_count;

   /* D3D12 ResourceMinLODClamp is absolute (relative to mip 0 of the resource)
    * and quantized to 8-bit fractional precision (1/256, round-to-nearest;
    * test_view_min_lod Tests 24-34). If it excludes every mip in the view
    * range, return NULL so the descriptor acts as a null descriptor (reads 0).
    * Otherwise, when it exceeds base_mip, chain VkImageViewMinLodCreateInfoEXT. */
   float min_lod_q = min_lod;
   if (min_lod > 0.0f && min_lod < 65536.0f)
      min_lod_q = floorf(min_lod * 256.0f + 0.5f) / 256.0f;
   VkImageViewMinLodCreateInfoEXT min_lod_ci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_MIN_LOD_CREATE_INFO_EXT,
      .minLod = min_lod_q,
   };
   const void *pnext = NULL;
   if (is_srv && min_lod_q > 0.0f) {
      uint32_t max_mips = res->desc.MipLevels ? res->desc.MipLevels : 1u;
      uint32_t avail_mips = (base_mip < max_mips) ? (max_mips - base_mip) : 1u;
      uint32_t view_mips =
         (eff_mips == VK_REMAINING_MIP_LEVELS || eff_mips > avail_mips)
            ? avail_mips : eff_mips;
      float last_mip = (float)(base_mip + view_mips - 1u);
      if (min_lod_q > last_mip)
         return VK_NULL_HANDLE;
      if (min_lod_q > (float)base_mip && dev->vk_caps.ext_image_view_min_lod)
         pnext = &min_lod_ci;
   }

   VkImageViewUsageCreateInfo usage_ci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
      .pNext = pnext,
      .usage = usage_override,
   };
   if (usage_override != 0)
      pnext = &usage_ci;

   VkImageViewCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .pNext = pnext,
      .image = res->vk_image,
      .viewType = vtype,
      .format = vk_fmt,
      .components = cm,
      .subresourceRange = {
         .aspectMask = aspect,
         .baseMipLevel = base_mip,
         .levelCount = eff_mips,
         .baseArrayLayer = base_layer,
         .layerCount = eff_layers,
      },
   };

   VkImageView view = VK_NULL_HANDLE;
   VkResult vr = dev->vkt->CreateImageView(dev->vk_device, &ci, NULL, &view);
   if (vr != VK_SUCCESS) {
      aurora_d3d12_log("CreateImageView failed vr=%d fmt=%u vk_fmt=%d res_vk_fmt=%d vt=%d aspect=0x%x mip=%u/%u layer=%u/%u",
                       (int)vr, (unsigned)fmt, (int)vk_fmt, (int)res->vk_format,
                       (int)vtype, (unsigned)aspect, base_mip, eff_mips,
                       base_layer, eff_layers);
   }
   return view;
}

static VkImageView
create_image_view(struct aurora_d3d12_device *dev,
                  struct aurora_d3d12_resource *res,
                  DXGI_FORMAT fmt,
                  VkImageViewType vtype,
                  uint32_t base_mip, uint32_t mip_count,
                  uint32_t base_layer, uint32_t layer_count,
                  uint32_t plane_slice,
                  UINT comp_mapping,
                  bool is_srv,
                  bool is_dsv)
{
   return create_image_view_ex(dev, res, fmt, vtype, base_mip, mip_count,
                               base_layer, layer_count, plane_slice,
                               comp_mapping, is_srv, is_dsv, 0.0f,
                               is_dsv ? VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT
                                      : 0u);
}

/* A Texture3D UAV over [first_w, first_w + wsize) of one mip: a plain 3D
 * view would address every slice from 0 (test_uav_3d_sliced_view), so carry
 * the range in VkImageViewSlicedCreateInfoEXT when the view is partial. Such a
 * view may only be written as a storage image, which is all a UAV is. */
static VkImageView
create_3d_uav_view(struct aurora_d3d12_device *dev,
                   struct aurora_d3d12_resource *res, DXGI_FORMAT fmt,
                   uint32_t mip, uint32_t first_w, uint32_t wsize)
{
   uint32_t depth = res->desc.DepthOrArraySize ? res->desc.DepthOrArraySize : 1u;
   depth = mip < 32u ? MAX2(depth >> mip, 1u) : 1u;
   const bool partial = first_w != 0 || wsize < depth;
   if (!partial || !dev->vk_caps.ext_sliced_view_of_3d || !dev->hk_ready ||
       !res->vk_image || first_w >= depth ||
       vk_format_is_ds(res->vk_format)) {
      return create_image_view(dev, res, fmt, VK_IMAGE_VIEW_TYPE_3D, mip, 1,
                               0, 1, 0,
                               D3D12DDI_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                               false, false);
   }

   VkFormat vk_fmt = aurora_d3d12_dxgi_to_vk_format(fmt);
   if (vk_fmt == VK_FORMAT_UNDEFINED)
      vk_fmt = res->vk_format;
   VkImageViewSlicedCreateInfoEXT sliced = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_SLICED_CREATE_INFO_EXT,
      .sliceOffset = first_w,
      .sliceCount = MIN2(wsize, depth - first_w),
   };
   VkImageViewCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .pNext = &sliced,
      .image = res->vk_image,
      .viewType = VK_IMAGE_VIEW_TYPE_3D,
      .format = vk_fmt,
      .subresourceRange = {
         .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
         .baseMipLevel = mip,
         .levelCount = 1,
         .baseArrayLayer = 0,
         .layerCount = 1,
      },
   };
   VkImageView view = VK_NULL_HANDLE;
   VkResult vr = dev->vkt->CreateImageView(dev->vk_device, &ci, NULL, &view);
   if (vr != VK_SUCCESS) {
      aurora_d3d12_log("CreateImageView (sliced 3D UAV) failed vr=%d fmt=%u "
                       "mip=%u slices=%u+%u", (int)vr, (unsigned)fmt, mip,
                       first_w, sliced.sliceCount);
      return create_image_view(dev, res, fmt, VK_IMAGE_VIEW_TYPE_3D, mip, 1,
                               0, 1, 0,
                               D3D12DDI_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                               false, false);
   }
   return view;
}

/* Remember how to make the alternate-dimension twin of a 1D/2D view:
 * - plain 1D/2D (arr==1) -> lazy 1D_ARRAY/2D_ARRAY twin for ARRAY bindings
 * - array 1D_ARRAY/2D_ARRAY (arr>1) -> lazy 1-layer 1D/2D twin for PLAIN bindings */
static void
view_ref_set_alt(struct aurora_d3d12_view_ref *vr, VkImageViewType primary_type,
                 struct aurora_d3d12_resource *res, DXGI_FORMAT fmt,
                 uint32_t base_mip, uint32_t mip_count, uint32_t base_layer,
                 uint32_t plane, UINT mapping, bool is_srv, float min_lod)
{
   if (!vr || !vr->vk_image_view)
      return;
   if (primary_type == VK_IMAGE_VIEW_TYPE_2D) {
      vr->alt_type = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
      vr->alt_target_dim = AURORA_BINDING_IMAGE_ARRAY;
   } else if (primary_type == VK_IMAGE_VIEW_TYPE_1D) {
      vr->alt_type = VK_IMAGE_VIEW_TYPE_1D_ARRAY;
      vr->alt_target_dim = AURORA_BINDING_IMAGE_ARRAY;
   } else if (primary_type == VK_IMAGE_VIEW_TYPE_2D_ARRAY) {
      vr->alt_type = VK_IMAGE_VIEW_TYPE_2D;
      vr->alt_target_dim = AURORA_BINDING_IMAGE_PLAIN;
   } else if (primary_type == VK_IMAGE_VIEW_TYPE_1D_ARRAY) {
      vr->alt_type = VK_IMAGE_VIEW_TYPE_1D;
      vr->alt_target_dim = AURORA_BINDING_IMAGE_PLAIN;
   } else if (primary_type == VK_IMAGE_VIEW_TYPE_CUBE) {
      vr->alt_type = VK_IMAGE_VIEW_TYPE_CUBE_ARRAY;
      vr->alt_target_dim = AURORA_BINDING_IMAGE_ARRAY;
   } else if (primary_type == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY) {
      vr->alt_type = VK_IMAGE_VIEW_TYPE_CUBE;
      vr->alt_target_dim = AURORA_BINDING_IMAGE_PLAIN;
   } else {
      return;
   }
   vr->alt_res_ref = res ? res->ref : NULL;
   aurora_d3d12_res_ref_add(vr->alt_res_ref);
   vr->alt_format = fmt;
   vr->alt_base_mip = base_mip;
   vr->alt_mip_count = mip_count;
   vr->alt_base_layer = base_layer;
   vr->alt_plane = plane;
   vr->alt_mapping = mapping;
   vr->alt_min_lod = min_lod;
   vr->alt_is_srv = is_srv;
}

/* The view a binding declared as binding_image_dim needs: the primary view,
 * or its alternate-dimension twin (array twin for 1-slice views, or 1-layer
 * plain twin for multi-slice array views). */
VkImageView
aurora_d3d12_view_ref_image_view(struct aurora_d3d12_view_ref *vr,
                                 VkImageView plain,
                                 uint32_t binding_image_dim)
{
   if (!vr || !vr->alt_type || vr->vk_image_view != plain ||
       binding_image_dim != vr->alt_target_dim)
      return plain;

   VkImageView alt = vr->vk_image_view_alt;
   if (alt)
      return alt;

   struct aurora_d3d12_resource *alt_res =
      aurora_d3d12_res_ref_live(vr->alt_res_ref);
   if (!alt_res)
      return plain;

   uint32_t alt_layers =
      (vr->alt_type == VK_IMAGE_VIEW_TYPE_CUBE ||
       vr->alt_type == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY) ? 6u : 1u;
   alt = create_image_view_ex(vr->dev, alt_res, vr->alt_format, vr->alt_type,
                              vr->alt_base_mip, vr->alt_mip_count,
                              vr->alt_base_layer, alt_layers, vr->alt_plane,
                              vr->alt_mapping, vr->alt_is_srv, false,
                              vr->alt_min_lod, 0u);
   if (!alt)
      return plain;

   PVOID prev = InterlockedCompareExchangePointer(
      (PVOID volatile *)&vr->vk_image_view_alt, (PVOID)alt, NULL);
   if (prev) {
      vr->dev->vkt->DestroyImageView(vr->dev->vk_device, alt, NULL);
      return (VkImageView)prev;
   }
   return alt;
}

static uint32_t
resolve_array_size(const struct aurora_d3d12_resource *res,
                   uint32_t first_slice, uint32_t requested)
{
   uint32_t total = res->desc.DepthOrArraySize ? res->desc.DepthOrArraySize : 1u;
   if (requested == UINT32_MAX)
      return (total > first_slice) ? (total - first_slice) : 1u;
   if (requested == 0)
      return 1u;
   return requested;
}

static uint32_t
resolve_3d_wsize(const struct aurora_d3d12_resource *res,
                 uint32_t mip, uint32_t first_w, uint32_t requested)
{
   uint32_t d = res->desc.DepthOrArraySize ? res->desc.DepthOrArraySize : 1u;
   if (mip < 32u) {
      d >>= mip;
      if (d == 0) d = 1u;
   } else {
      d = 1u;
   }
   if (requested == UINT32_MAX || requested == 0)
      return (d > first_w) ? (d - first_w) : 1u;
   return requested;
}

struct aurora_d3d12_descriptor *
aurora_d3d12_resolve_gpu_desc(struct aurora_d3d12_desc_heap *heap,
                              uint64_t gpu_handle)
{
   if (!heap || !heap->slots || gpu_handle < heap->gpu_base)
      return NULL;
   uint64_t diff = gpu_handle - heap->gpu_base;
   uint64_t idx = diff / AURORA_D3D12_DESCRIPTOR_SIZE;
   if (idx >= heap->num_descriptors)
      return NULL;
   return &heap->slots[idx];
}

/* =========================================================================
 * D3D12 DDI Descriptor Heap & View Entrypoints
 * ========================================================================= */
static SIZE_T APIENTRY
aurora_d3d12_CalcPrivateDescriptorHeapSize(
   D3D12DDI_HDEVICE hDevice,
   CONST D3D12DDIARG_CREATE_DESCRIPTOR_HEAP_0001 *pDesc)
{
   (void)hDevice;
   (void)pDesc;
   return sizeof(struct aurora_d3d12_desc_heap);
}

static HRESULT APIENTRY
aurora_d3d12_CreateDescriptorHeap(
   D3D12DDI_HDEVICE hDevice,
   CONST D3D12DDIARG_CREATE_DESCRIPTOR_HEAP_0001 *pDesc,
   D3D12DDI_HDESCRIPTORHEAP hHeap)
{
   struct aurora_d3d12_device *dev =
      (struct aurora_d3d12_device *)hDevice.pDrvPrivate;
   struct aurora_d3d12_desc_heap *heap =
      (struct aurora_d3d12_desc_heap *)hHeap.pDrvPrivate;
   if (!dev || !pDesc || !heap)
      return E_INVALIDARG;

   memset(heap, 0, sizeof(*heap));
   heap->dev = dev;
   heap->type = pDesc->Type;
   heap->flags = pDesc->Flags;
   heap->num_descriptors = pDesc->NumDescriptors ? pDesc->NumDescriptors : 1u;
   InitializeSRWLock(&heap->gen_lock);
   InitializeSRWLock(&heap->bindless_lock);
   InitializeSRWLock(&heap->bindless_mat_lock);
   InitializeSRWLock(&heap->retire_lock);

   heap->slots = (struct aurora_d3d12_descriptor *)calloc(
      heap->num_descriptors, sizeof(struct aurora_d3d12_descriptor));
   if (!heap->slots)
      return E_OUTOFMEMORY;

   heap->num_chunks =
      (heap->num_descriptors + AURORA_DESC_CHUNK_SIZE - 1u) >> AURORA_DESC_CHUNK_SHIFT;
   heap->chunk_gens = (uint64_t *)calloc(heap->num_chunks, sizeof(uint64_t));
   if (!heap->chunk_gens) {
      free(heap->slots);
      heap->slots = NULL;
      return E_OUTOFMEMORY;
   }

   LONG64 id = InterlockedIncrement64(&g_gpu_heap_counter);
   heap->gpu_base = AURORA_D3D12_GPU_DESC_BASE | ((uint64_t)id << 32);

   if (pDesc->Type == D3D12DDI_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV ||
       pDesc->Type == D3D12DDI_DESCRIPTOR_HEAP_TYPE_SAMPLER) {
      AcquireSRWLockExclusive(&dev->desc_lock);
      if (dev->desc_heap_span_count == dev->desc_heap_span_cap) {
         uint32_t ncap = dev->desc_heap_span_cap ? dev->desc_heap_span_cap * 2u : 16u;
         struct aurora_d3d12_desc_heap_span *arr =
            (struct aurora_d3d12_desc_heap_span *)realloc(
               dev->desc_heap_spans, ncap * sizeof(*arr));
         if (!arr) {
            ReleaseSRWLockExclusive(&dev->desc_lock);
            free(heap->chunk_gens);
            heap->chunk_gens = NULL;
            free(heap->slots);
            heap->slots = NULL;
            return E_OUTOFMEMORY;
         }
         dev->desc_heap_spans = arr;
         dev->desc_heap_span_cap = ncap;
      }
      uintptr_t start = (uintptr_t)heap->slots;
      uintptr_t end = (uintptr_t)(heap->slots + heap->num_descriptors);
      uint32_t ins = 0u;
      while (ins < dev->desc_heap_span_count &&
             dev->desc_heap_spans[ins].start < start)
         ins++;
      if (ins < dev->desc_heap_span_count) {
         memmove(&dev->desc_heap_spans[ins + 1u],
                 &dev->desc_heap_spans[ins],
                 (dev->desc_heap_span_count - ins) * sizeof(*dev->desc_heap_spans));
      }
      dev->desc_heap_spans[ins].start = start;
      dev->desc_heap_spans[ins].end = end;
      dev->desc_heap_spans[ins].heap = heap;
      dev->desc_heap_span_count++;
      heap->next = dev->desc_heap_list;
      dev->desc_heap_list = heap;
      heap->tracked_in_list = true;
      ReleaseSRWLockExclusive(&dev->desc_lock);
   }
   return S_OK;
}

static VOID APIENTRY
aurora_d3d12_DestroyDescriptorHeap(D3D12DDI_HDEVICE hDevice,
                                   D3D12DDI_HDESCRIPTORHEAP hHeap)
{
   struct aurora_d3d12_device *dev =
      (struct aurora_d3d12_device *)hDevice.pDrvPrivate;
   struct aurora_d3d12_desc_heap *heap =
      (struct aurora_d3d12_desc_heap *)hHeap.pDrvPrivate;
   if (!heap)
      return;
   if (heap->tracked_in_list && dev) {
      AcquireSRWLockExclusive(&dev->desc_lock);
      struct aurora_d3d12_desc_heap **pp = &dev->desc_heap_list;
      while (*pp) {
         if (*pp == heap) {
            *pp = heap->next;
            heap->next = NULL;
            break;
         }
         pp = &(*pp)->next;
      }
      for (uint32_t i = 0u; i < dev->desc_heap_span_count; i++) {
         if (dev->desc_heap_spans[i].heap == heap) {
            if (i + 1u < dev->desc_heap_span_count) {
               memmove(&dev->desc_heap_spans[i],
                       &dev->desc_heap_spans[i + 1u],
                       (dev->desc_heap_span_count - i - 1u) *
                          sizeof(*dev->desc_heap_spans));
            }
            dev->desc_heap_span_count--;
            break;
         }
      }
      heap->tracked_in_list = false;
      ReleaseSRWLockExclusive(&dev->desc_lock);
   }
   if (dev && dev->hk_ready && dev->vkt) {
      for (uint32_t i = 0; i < heap->bindless_pool_count; i++) {
         if (heap->bindless_pools[i])
            dev->vkt->DestroyDescriptorPool(dev->vk_device, heap->bindless_pools[i], NULL);
      }
   }
   free(heap->bindless_pools);
   heap->bindless_pools = NULL;
   heap->bindless_pool_count = 0;
   heap->bindless_pool_cap = 0;
   free(heap->bindless_entries);
   heap->bindless_entries = NULL;
   __atomic_store_n(&heap->bindless_entry_count, 0u, __ATOMIC_RELEASE);
   heap->bindless_entry_cap = 0;
   if (heap->retired_views) {
      for (uint32_t i = 0; i < heap->retired_view_count; i++)
         aurora_d3d12_view_ref_release(heap->retired_views[i].vr);
      free(heap->retired_views);
      heap->retired_views = NULL;
      heap->retired_view_count = 0;
      heap->retired_view_cap = 0;
   }
   if (heap->slots) {
      for (uint32_t i = 0; i < heap->num_descriptors; i++)
         release_slot_views(&heap->slots[i]);
      free(heap->slots);
      heap->slots = NULL;
   }
   free(heap->chunk_gens);
   heap->chunk_gens = NULL;
   heap->num_chunks = 0;
}

static UINT APIENTRY
aurora_d3d12_GetDescriptorSizeInBytes(D3D12DDI_HDEVICE hDevice,
                                      D3D12DDI_DESCRIPTOR_HEAP_TYPE type)
{
   (void)hDevice;
   (void)type;
   return AURORA_D3D12_DESCRIPTOR_SIZE;
}

static D3D12DDI_CPU_DESCRIPTOR_HANDLE APIENTRY
aurora_d3d12_GetCPUDescriptorHandleForHeapStart(
   D3D12DDI_HDEVICE hDevice, D3D12DDI_HDESCRIPTORHEAP hHeap)
{
   (void)hDevice;
   struct aurora_d3d12_desc_heap *heap =
      (struct aurora_d3d12_desc_heap *)hHeap.pDrvPrivate;
   D3D12DDI_CPU_DESCRIPTOR_HANDLE h = {
      (SIZE_T)(uintptr_t)(heap ? heap->slots : NULL)
   };
   return h;
}

static D3D12DDI_GPU_DESCRIPTOR_HANDLE APIENTRY
aurora_d3d12_GetGPUDescriptorHandleForHeapStart(
   D3D12DDI_HDEVICE hDevice, D3D12DDI_HDESCRIPTORHEAP hHeap)
{
   (void)hDevice;
   struct aurora_d3d12_desc_heap *heap =
      (struct aurora_d3d12_desc_heap *)hHeap.pDrvPrivate;
   D3D12DDI_GPU_DESCRIPTOR_HANDLE h = { heap ? heap->gpu_base : 0 };
   return h;
}

static inline struct aurora_d3d12_descriptor *
cpu_handle_to_slot(D3D12DDI_CPU_DESCRIPTOR_HANDLE h)
{
   return (struct aurora_d3d12_descriptor *)(uintptr_t)h.ptr;
}

static VOID APIENTRY
aurora_d3d12_CreateConstantBufferView(
   D3D12DDI_HDEVICE hDevice,
   CONST D3D12DDI_CONSTANT_BUFFER_VIEW_DESC *pDesc,
   D3D12DDI_CPU_DESCRIPTOR_HANDLE DestDescriptor)
{
   struct aurora_d3d12_device *dev =
      (struct aurora_d3d12_device *)hDevice.pDrvPrivate;
   struct aurora_d3d12_descriptor *slot = cpu_handle_to_slot(DestDescriptor);
   if (!slot)
      return;

   struct aurora_d3d12_descriptor tmp;
   memset(&tmp, 0, sizeof(tmp));
   tmp.kind = AURORA_DESC_CBV;
   if (pDesc) {
      tmp.gpu_va = pDesc->BufferLocation;
      tmp.byte_size = pDesc->SizeInBytes;
      if (pDesc->BufferLocation) {
         tmp.res_ref = aurora_d3d12_find_resource_ref_by_va(
            dev, pDesc->BufferLocation, &tmp.byte_offset);
      }
   }
   commit_descriptor_slot(dev, slot, &tmp);
}

static VOID APIENTRY
aurora_d3d12_CreateShaderResourceView(
   D3D12DDI_HDEVICE hDevice,
   CONST D3D12DDIARG_CREATE_SHADER_RESOURCE_VIEW_0002 *pDesc,
   D3D12DDI_CPU_DESCRIPTOR_HANDLE DestDescriptor)
{
   struct aurora_d3d12_device *dev =
      (struct aurora_d3d12_device *)hDevice.pDrvPrivate;
   struct aurora_d3d12_descriptor *slot = cpu_handle_to_slot(DestDescriptor);
   if (!slot || !pDesc)
      return;

   struct aurora_d3d12_descriptor tmp;
   memset(&tmp, 0, sizeof(tmp));

   struct aurora_d3d12_resource *res =
      (struct aurora_d3d12_resource *)pDesc->hDrvResource.pDrvPrivate;
   tmp.kind = AURORA_DESC_SRV;
   tmp.format = (uint32_t)pDesc->Format;
   tmp.res_ref = res ? res->ref : NULL;
   aurora_d3d12_res_ref_add(tmp.res_ref);
   tmp.dimension = (uint32_t)pDesc->ResourceDimension;
   tmp.comp_mapping = pDesc->Shader4ComponentMapping;

   /* Raytracing acceleration structure SRVs have hDrvResource == NULL and store
    * the GPU VA directly in pDesc->RaytracingAccelerationStructure.Location. */
   if (pDesc->ResourceDimension ==
       D3D12DDI_RD_RAYTRACING_ACCELERATION_STRUCTURE_0042) {
      tmp.gpu_va = pDesc->RaytracingAccelerationStructure.Location;
      commit_descriptor_slot(dev, slot, &tmp);
      return;
   }

   if (!res) {
      commit_descriptor_slot(dev, slot, &tmp);
      return;
   }

   DXGI_FORMAT fmt = pDesc->Format != DXGI_FORMAT_UNKNOWN
                        ? pDesc->Format : res->desc.Format;
   tmp.format = (uint32_t)fmt;

   if (pDesc->ResourceDimension == D3D12DDI_RD_BUFFER) {
      uint32_t elem_size = pDesc->Buffer.StructureByteStride;
      if (elem_size == 0)
         elem_size = (pDesc->Buffer.Flags & D3D12DDI_BUFFER_SRV_FLAG_RAW)
                        ? 4u
                        : aurora_d3d12_format_bpp(fmt);
      if (elem_size == 0)
         elem_size = 4u;
      tmp.stride = elem_size;
      tmp.byte_offset = pDesc->Buffer.FirstElement * (uint64_t)elem_size;
      tmp.byte_size = (uint64_t)pDesc->Buffer.NumElements * (uint64_t)elem_size;
      tmp.gpu_va = res->gpu_va + tmp.byte_offset;
      tmp.is_raw = (pDesc->Buffer.Flags & D3D12DDI_BUFFER_SRV_FLAG_RAW) != 0;

      if (!tmp.is_raw && pDesc->Buffer.StructureByteStride == 0 &&
          fmt != DXGI_FORMAT_UNKNOWN && res->vk_buffer &&
          dev && dev->hk_ready) {
         VkFormat vkf = aurora_d3d12_dxgi_to_vk_format(fmt);
         if (vkf != VK_FORMAT_UNDEFINED) {
            uint64_t range = tmp.byte_size ? tmp.byte_size : VK_WHOLE_SIZE;
            if (range != VK_WHOLE_SIZE && res->vk_buffer_size > tmp.byte_offset &&
                tmp.byte_offset + range > res->vk_buffer_size) {
               range = res->vk_buffer_size - tmp.byte_offset;
            }
            VkBufferViewCreateInfo bvci = {
               .sType = VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO,
               .buffer = res->vk_buffer,
               .format = vkf,
               .offset = tmp.byte_offset,
               .range = range,
            };
            VkBufferView bv = VK_NULL_HANDLE;
            if (dev->vkt->CreateBufferView(dev->vk_device, &bvci, NULL, &bv) ==
                VK_SUCCESS) {
               tmp.vk_buffer_view = bv;
               tmp.view_ref = create_view_ref(dev, VK_NULL_HANDLE, bv,
                                              VK_NULL_HANDLE);
            }
         }
      }
   } else if (pDesc->ResourceDimension == D3D12DDI_RD_TEXTURE2D) {
      uint32_t arr = resolve_array_size(res, pDesc->Tex2D.FirstArraySlice,
                                        pDesc->Tex2D.ArraySize);
      VkImageViewType vt = (arr > 1) ? VK_IMAGE_VIEW_TYPE_2D_ARRAY
                                     : VK_IMAGE_VIEW_TYPE_2D;
      tmp.mip_slice = pDesc->Tex2D.MostDetailedMip;
      tmp.first_array_slice = pDesc->Tex2D.FirstArraySlice;
      tmp.array_size = arr;
      tmp.plane_slice = pDesc->Tex2D.PlaneSlice;
      VkImageView iv = create_image_view_ex(
         dev, res, fmt, vt,
         pDesc->Tex2D.MostDetailedMip, pDesc->Tex2D.MipLevels,
         pDesc->Tex2D.FirstArraySlice, arr,
         pDesc->Tex2D.PlaneSlice,
         pDesc->Shader4ComponentMapping, true, false,
         pDesc->Tex2D.ResourceMinLODClamp, 0u);
      tmp.vk_image_view = iv;
      tmp.view_ref = create_view_ref(dev, iv, VK_NULL_HANDLE, VK_NULL_HANDLE);
      view_ref_set_alt(tmp.view_ref, vt, res, fmt,
                       pDesc->Tex2D.MostDetailedMip, pDesc->Tex2D.MipLevels,
                       pDesc->Tex2D.FirstArraySlice, pDesc->Tex2D.PlaneSlice,
                       pDesc->Shader4ComponentMapping, true,
                       pDesc->Tex2D.ResourceMinLODClamp);
   } else if (pDesc->ResourceDimension == D3D12DDI_RD_TEXTURE1D) {
      uint32_t arr = resolve_array_size(res, pDesc->Tex1D.FirstArraySlice,
                                        pDesc->Tex1D.ArraySize);
      VkImageViewType vt = (arr > 1) ? VK_IMAGE_VIEW_TYPE_1D_ARRAY
                                     : VK_IMAGE_VIEW_TYPE_1D;
      tmp.mip_slice = pDesc->Tex1D.MostDetailedMip;
      tmp.first_array_slice = pDesc->Tex1D.FirstArraySlice;
      tmp.array_size = arr;
      VkImageView iv = create_image_view_ex(
         dev, res, fmt, vt,
         pDesc->Tex1D.MostDetailedMip, pDesc->Tex1D.MipLevels,
         pDesc->Tex1D.FirstArraySlice, arr, 0,
         pDesc->Shader4ComponentMapping, true, false,
         pDesc->Tex1D.ResourceMinLODClamp, 0u);
      tmp.vk_image_view = iv;
      tmp.view_ref = create_view_ref(dev, iv, VK_NULL_HANDLE, VK_NULL_HANDLE);
      view_ref_set_alt(tmp.view_ref, vt, res, fmt,
                       pDesc->Tex1D.MostDetailedMip, pDesc->Tex1D.MipLevels,
                       pDesc->Tex1D.FirstArraySlice, 0,
                       pDesc->Shader4ComponentMapping, true,
                       pDesc->Tex1D.ResourceMinLODClamp);
   } else if (pDesc->ResourceDimension == D3D12DDI_RD_TEXTURE3D) {
      tmp.mip_slice = pDesc->Tex3D.MostDetailedMip;
      tmp.first_array_slice = 0;
      tmp.array_size = 1;
      VkImageView iv = create_image_view_ex(
         dev, res, fmt, VK_IMAGE_VIEW_TYPE_3D,
         pDesc->Tex3D.MostDetailedMip, pDesc->Tex3D.MipLevels,
         0, 1, 0,
         pDesc->Shader4ComponentMapping, true, false,
         pDesc->Tex3D.ResourceMinLODClamp, 0u);
      tmp.vk_image_view = iv;
      tmp.view_ref = create_view_ref(dev, iv, VK_NULL_HANDLE, VK_NULL_HANDLE);
   } else if (pDesc->ResourceDimension == D3D12DDI_RD_TEXTURECUBE) {
      uint32_t first_face = pDesc->TexCube.First2DArrayFace;
      uint32_t total_layers = res->desc.DepthOrArraySize;
      uint32_t max_cubes = (total_layers > first_face)
                              ? ((total_layers - first_face) / 6u) : 1u;
      if (max_cubes == 0)
         max_cubes = 1u;
      uint32_t num_cubes = (pDesc->TexCube.NumCubes == 0 ||
                            pDesc->TexCube.NumCubes == UINT32_MAX)
                              ? max_cubes
                              : pDesc->TexCube.NumCubes;
      if (num_cubes == 0)
         num_cubes = 1u;
      uint32_t layer_count = num_cubes * 6u;
      VkImageViewType vt = (num_cubes > 1 || first_face > 0)
                              ? VK_IMAGE_VIEW_TYPE_CUBE_ARRAY
                              : VK_IMAGE_VIEW_TYPE_CUBE;
      tmp.mip_slice = pDesc->TexCube.MostDetailedMip;
      tmp.first_array_slice = first_face;
      tmp.array_size = layer_count;
      VkImageView iv = create_image_view_ex(
         dev, res, fmt, vt,
         pDesc->TexCube.MostDetailedMip, pDesc->TexCube.MipLevels,
         first_face, layer_count, 0,
         pDesc->Shader4ComponentMapping, true, false,
         pDesc->TexCube.ResourceMinLODClamp, 0u);
      tmp.vk_image_view = iv;
      tmp.view_ref = create_view_ref(dev, iv, VK_NULL_HANDLE, VK_NULL_HANDLE);
      view_ref_set_alt(tmp.view_ref, vt, res, fmt,
                       pDesc->TexCube.MostDetailedMip, pDesc->TexCube.MipLevels,
                       first_face, 0, pDesc->Shader4ComponentMapping, true,
                       pDesc->TexCube.ResourceMinLODClamp);
   }

   commit_descriptor_slot(dev, slot, &tmp);
}

static VOID APIENTRY
aurora_d3d12_CreateUnorderedAccessView(
   D3D12DDI_HDEVICE hDevice,
   CONST D3D12DDIARG_CREATE_UNORDERED_ACCESS_VIEW_0002 *pDesc,
   D3D12DDI_CPU_DESCRIPTOR_HANDLE DestDescriptor)
{
   struct aurora_d3d12_device *dev =
      (struct aurora_d3d12_device *)hDevice.pDrvPrivate;
   struct aurora_d3d12_descriptor *slot = cpu_handle_to_slot(DestDescriptor);
   if (!slot || !pDesc)
      return;

   struct aurora_d3d12_descriptor tmp;
   memset(&tmp, 0, sizeof(tmp));

   struct aurora_d3d12_resource *res =
      (struct aurora_d3d12_resource *)pDesc->hDrvResource.pDrvPrivate;
   tmp.kind = AURORA_DESC_UAV;
   tmp.format = (uint32_t)pDesc->Format;
   tmp.res_ref = res ? res->ref : NULL;
   aurora_d3d12_res_ref_add(tmp.res_ref);
   tmp.dimension = (uint32_t)pDesc->ResourceDimension;

   if (!res) {
      commit_descriptor_slot(dev, slot, &tmp);
      return;
   }
   if (res->heap) {
      aurora_d3d12_heap_disable_write_watch(res->heap);
      aurora_d3d12_heap_promote_cpu_write(res->heap);
   }

   DXGI_FORMAT fmt = pDesc->Format != DXGI_FORMAT_UNKNOWN
                        ? pDesc->Format : res->desc.Format;
   tmp.format = (uint32_t)fmt;

   if (pDesc->ResourceDimension == D3D12DDI_RD_BUFFER) {
      uint32_t elem_size = pDesc->Buffer.StructureByteStride;
      if (elem_size == 0)
         elem_size = (pDesc->Buffer.Flags & D3D12DDI_BUFFER_UAV_FLAG_RAW)
                        ? 4u
                        : aurora_d3d12_format_bpp(fmt);
      if (elem_size == 0)
         elem_size = 4u;
      tmp.stride = elem_size;
      tmp.byte_offset = pDesc->Buffer.FirstElement * (uint64_t)elem_size;
      tmp.byte_size = (uint64_t)pDesc->Buffer.NumElements * (uint64_t)elem_size;
      tmp.gpu_va = res->gpu_va + tmp.byte_offset;
      tmp.is_raw = (pDesc->Buffer.Flags & D3D12DDI_BUFFER_UAV_FLAG_RAW) != 0;
      aurora_d3d12_resource_note_gpu_write(
         res, tmp.byte_offset,
         tmp.byte_size ? tmp.byte_size : AURORA_WHOLE_RESOURCE);
      struct aurora_d3d12_resource *counter =
         (struct aurora_d3d12_resource *)pDesc->Buffer.hDrvCounterResource.pDrvPrivate;
      if (counter && counter->heap) {
         aurora_d3d12_resource_note_gpu_write(
            counter, pDesc->Buffer.CounterOffsetInBytes, sizeof(uint32_t));
         aurora_d3d12_heap_promote_cpu_write(counter->heap);
      }
      tmp.counter_res_ref = counter ? counter->ref : NULL;
      aurora_d3d12_res_ref_add(tmp.counter_res_ref);
      tmp.counter_offset = pDesc->Buffer.CounterOffsetInBytes;

      if (!tmp.is_raw && pDesc->Buffer.StructureByteStride == 0 &&
          fmt != DXGI_FORMAT_UNKNOWN && res->vk_buffer &&
          dev && dev->hk_ready) {
         VkFormat vkf = aurora_d3d12_dxgi_to_vk_format(fmt);
         if (vkf != VK_FORMAT_UNDEFINED) {
            uint64_t range = tmp.byte_size ? tmp.byte_size : VK_WHOLE_SIZE;
            if (range != VK_WHOLE_SIZE && res->vk_buffer_size > tmp.byte_offset &&
                tmp.byte_offset + range > res->vk_buffer_size) {
               range = res->vk_buffer_size - tmp.byte_offset;
            }
            VkBufferViewCreateInfo bvci = {
               .sType = VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO,
               .buffer = res->vk_buffer,
               .format = vkf,
               .offset = tmp.byte_offset,
               .range = range,
            };
            VkBufferView bv = VK_NULL_HANDLE;
            if (dev->vkt->CreateBufferView(dev->vk_device, &bvci, NULL, &bv) ==
                VK_SUCCESS) {
               tmp.vk_buffer_view = bv;
               tmp.view_ref = create_view_ref(dev, VK_NULL_HANDLE, bv,
                                              VK_NULL_HANDLE);
            }
         }
      }
   } else if (pDesc->ResourceDimension == D3D12DDI_RD_TEXTURE2D) {
      uint32_t arr = resolve_array_size(res, pDesc->Tex2D.FirstArraySlice,
                                        pDesc->Tex2D.ArraySize);
      VkImageViewType vt = (arr > 1) ? VK_IMAGE_VIEW_TYPE_2D_ARRAY
                                     : VK_IMAGE_VIEW_TYPE_2D;
      tmp.mip_slice = pDesc->Tex2D.MipSlice;
      tmp.first_array_slice = pDesc->Tex2D.FirstArraySlice;
      tmp.array_size = arr;
      tmp.plane_slice = pDesc->Tex2D.PlaneSlice;
      VkImageView iv = create_image_view(
         dev, res, fmt, vt,
         pDesc->Tex2D.MipSlice, 1,
         pDesc->Tex2D.FirstArraySlice, arr,
         pDesc->Tex2D.PlaneSlice,
         D3D12DDI_DEFAULT_SHADER_4_COMPONENT_MAPPING, false, false);
      tmp.vk_image_view = iv;
      tmp.view_ref = create_view_ref(dev, iv, VK_NULL_HANDLE, VK_NULL_HANDLE);
      view_ref_set_alt(tmp.view_ref, vt, res, fmt, pDesc->Tex2D.MipSlice, 1,
                       pDesc->Tex2D.FirstArraySlice, pDesc->Tex2D.PlaneSlice,
                       D3D12DDI_DEFAULT_SHADER_4_COMPONENT_MAPPING, false, 0.0f);
   } else if (pDesc->ResourceDimension == D3D12DDI_RD_TEXTURE1D) {
      uint32_t arr = resolve_array_size(res, pDesc->Tex1D.FirstArraySlice,
                                        pDesc->Tex1D.ArraySize);
      VkImageViewType vt = (arr > 1) ? VK_IMAGE_VIEW_TYPE_1D_ARRAY
                                     : VK_IMAGE_VIEW_TYPE_1D;
      tmp.mip_slice = pDesc->Tex1D.MipSlice;
      tmp.first_array_slice = pDesc->Tex1D.FirstArraySlice;
      tmp.array_size = arr;
      VkImageView iv = create_image_view(
         dev, res, fmt, vt,
         pDesc->Tex1D.MipSlice, 1,
         pDesc->Tex1D.FirstArraySlice, arr, 0,
         D3D12DDI_DEFAULT_SHADER_4_COMPONENT_MAPPING, false, false);
      tmp.vk_image_view = iv;
      tmp.view_ref = create_view_ref(dev, iv, VK_NULL_HANDLE, VK_NULL_HANDLE);
      view_ref_set_alt(tmp.view_ref, vt, res, fmt, pDesc->Tex1D.MipSlice, 1,
                       pDesc->Tex1D.FirstArraySlice, 0,
                       D3D12DDI_DEFAULT_SHADER_4_COMPONENT_MAPPING, false, 0.0f);
   } else if (pDesc->ResourceDimension == D3D12DDI_RD_TEXTURE3D) {
      uint32_t wsize = resolve_3d_wsize(res, pDesc->Tex3D.MipSlice,
                                        pDesc->Tex3D.FirstW, pDesc->Tex3D.WSize);
      tmp.mip_slice = pDesc->Tex3D.MipSlice;
      tmp.first_array_slice = pDesc->Tex3D.FirstW;
      tmp.array_size = wsize;
      VkImageView iv = create_3d_uav_view(dev, res, fmt,
                                          pDesc->Tex3D.MipSlice,
                                          pDesc->Tex3D.FirstW, wsize);
      tmp.vk_image_view = iv;
      tmp.view_ref = create_view_ref(dev, iv, VK_NULL_HANDLE, VK_NULL_HANDLE);
   }

   commit_descriptor_slot(dev, slot, &tmp);
}

static VOID APIENTRY
aurora_d3d12_CreateSampler(D3D12DDI_HDEVICE hDevice,
                           CONST D3D12DDIARG_CREATE_SAMPLER *pDesc,
                           D3D12DDI_CPU_DESCRIPTOR_HANDLE DestDescriptor)
{
   struct aurora_d3d12_device *dev =
      (struct aurora_d3d12_device *)hDevice.pDrvPrivate;
   struct aurora_d3d12_descriptor *slot = cpu_handle_to_slot(DestDescriptor);
   if (!slot || !pDesc || !pDesc->pSamplerDesc)
      return;

   struct aurora_d3d12_descriptor tmp;
   memset(&tmp, 0, sizeof(tmp));
   tmp.kind = AURORA_DESC_SAMPLER;
   VkSampler s = aurora_d3d12_create_vk_sampler(dev, pDesc->pSamplerDesc);
   tmp.vk_sampler = s;
   tmp.view_ref = create_view_ref(dev, VK_NULL_HANDLE, VK_NULL_HANDLE, s);
   commit_descriptor_slot(dev, slot, &tmp);
}

static VOID APIENTRY
aurora_d3d12_CreateRenderTargetView(
   D3D12DDI_HDEVICE hDevice,
   CONST D3D12DDIARG_CREATE_RENDER_TARGET_VIEW_0002 *pDesc,
   D3D12DDI_CPU_DESCRIPTOR_HANDLE DestDescriptor)
{
   struct aurora_d3d12_device *dev =
      (struct aurora_d3d12_device *)hDevice.pDrvPrivate;
   struct aurora_d3d12_descriptor *slot = cpu_handle_to_slot(DestDescriptor);
   if (!slot || !pDesc)
      return;

   struct aurora_d3d12_descriptor tmp;
   memset(&tmp, 0, sizeof(tmp));

   struct aurora_d3d12_resource *res =
      (struct aurora_d3d12_resource *)pDesc->hDrvResource.pDrvPrivate;
   tmp.kind = AURORA_DESC_RTV;
   DXGI_FORMAT fmt = pDesc->Format != DXGI_FORMAT_UNKNOWN
                        ? pDesc->Format
                        : (res ? res->desc.Format : DXGI_FORMAT_UNKNOWN);
   tmp.format = (uint32_t)fmt;
   tmp.res_ref = res ? res->ref : NULL;
   aurora_d3d12_res_ref_add(tmp.res_ref);
   tmp.dimension = (uint32_t)pDesc->ResourceDimension;

   if (!res) {
      commit_descriptor_slot(dev, slot, &tmp);
      return;
   }

   uint32_t mip = 0, first_slice = 0, arr_size = 1, plane = 0;
   VkImageViewType vt = VK_IMAGE_VIEW_TYPE_2D;

   if (pDesc->ResourceDimension == D3D12DDI_RD_TEXTURE2D) {
      mip = pDesc->Tex2D.MipSlice;
      first_slice = pDesc->Tex2D.FirstArraySlice;
      arr_size = resolve_array_size(res, first_slice, pDesc->Tex2D.ArraySize);
      plane = pDesc->Tex2D.PlaneSlice;
      vt = (arr_size > 1) ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
   } else if (pDesc->ResourceDimension == D3D12DDI_RD_TEXTURE1D) {
      mip = pDesc->Tex1D.MipSlice;
      first_slice = pDesc->Tex1D.FirstArraySlice;
      arr_size = resolve_array_size(res, first_slice, pDesc->Tex1D.ArraySize);
      vt = (arr_size > 1) ? VK_IMAGE_VIEW_TYPE_1D_ARRAY : VK_IMAGE_VIEW_TYPE_1D;
   } else if (pDesc->ResourceDimension == D3D12DDI_RD_TEXTURE3D) {
      mip = pDesc->Tex3D.MipSlice;
      first_slice = pDesc->Tex3D.FirstW;
      arr_size = resolve_3d_wsize(res, mip, first_slice, pDesc->Tex3D.WSize);
      /* 3D images are created with 2D_ARRAY_COMPATIBLE_BIT so slices bind as 2D_ARRAY */
      vt = (arr_size > 1 || dev->vk_caps.ext_image_2d_view_of_3d == false)
              ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
   } else if (pDesc->ResourceDimension == D3D12DDI_RD_TEXTURECUBE) {
      mip = pDesc->TexCube.MipSlice;
      first_slice = pDesc->TexCube.FirstArraySlice;
      arr_size = resolve_array_size(res, first_slice, pDesc->TexCube.ArraySize);
      vt = (arr_size > 1) ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
   }

   tmp.mip_slice = mip;
   tmp.first_array_slice = first_slice;
   tmp.array_size = arr_size;
   tmp.plane_slice = plane;

   if (pDesc->ResourceDimension != D3D12DDI_RD_BUFFER) {
      VkImageView iv = create_image_view_ex(
         dev, res, fmt, vt,
         mip, 1, first_slice, arr_size, plane,
         D3D12DDI_DEFAULT_SHADER_4_COMPONENT_MAPPING, false, false, 0.0f,
         VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
      tmp.vk_image_view = iv;
      tmp.view_ref = create_view_ref(dev, iv, VK_NULL_HANDLE, VK_NULL_HANDLE);
   }

   commit_descriptor_slot(dev, slot, &tmp);
}

static VOID APIENTRY
aurora_d3d12_CreateDepthStencilView(
   D3D12DDI_HDEVICE hDevice,
   CONST D3D12DDIARG_CREATE_DEPTH_STENCIL_VIEW *pDesc,
   D3D12DDI_CPU_DESCRIPTOR_HANDLE DestDescriptor)
{
   struct aurora_d3d12_device *dev =
      (struct aurora_d3d12_device *)hDevice.pDrvPrivate;
   struct aurora_d3d12_descriptor *slot = cpu_handle_to_slot(DestDescriptor);
   if (!slot || !pDesc)
      return;

   struct aurora_d3d12_descriptor tmp;
   memset(&tmp, 0, sizeof(tmp));

   struct aurora_d3d12_resource *res =
      (struct aurora_d3d12_resource *)pDesc->hDrvResource.pDrvPrivate;
   tmp.kind = AURORA_DESC_DSV;
   tmp.dsv_flags = (uint32_t)pDesc->Flags;
   DXGI_FORMAT fmt = pDesc->Format != DXGI_FORMAT_UNKNOWN
                        ? pDesc->Format
                        : (res ? res->desc.Format : DXGI_FORMAT_UNKNOWN);
   tmp.format = (uint32_t)fmt;
   tmp.res_ref = res ? res->ref : NULL;
   aurora_d3d12_res_ref_add(tmp.res_ref);
   tmp.dimension = (uint32_t)pDesc->ResourceDimension;

   if (!res) {
      commit_descriptor_slot(dev, slot, &tmp);
      return;
   }

   uint32_t mip = 0, first_slice = 0, arr_size = 1;
   VkImageViewType vt = VK_IMAGE_VIEW_TYPE_2D;

   if (pDesc->ResourceDimension == D3D12DDI_RD_TEXTURE2D) {
      mip = pDesc->Tex2D.MipSlice;
      first_slice = pDesc->Tex2D.FirstArraySlice;
      arr_size = resolve_array_size(res, first_slice, pDesc->Tex2D.ArraySize);
      vt = (arr_size > 1) ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
   } else if (pDesc->ResourceDimension == D3D12DDI_RD_TEXTURE1D) {
      mip = pDesc->Tex1D.MipSlice;
      first_slice = pDesc->Tex1D.FirstArraySlice;
      arr_size = resolve_array_size(res, first_slice, pDesc->Tex1D.ArraySize);
      vt = (arr_size > 1) ? VK_IMAGE_VIEW_TYPE_1D_ARRAY : VK_IMAGE_VIEW_TYPE_1D;
   } else if (pDesc->ResourceDimension == D3D12DDI_RD_TEXTURECUBE) {
      mip = pDesc->TexCube.MipSlice;
      first_slice = pDesc->TexCube.FirstArraySlice;
      arr_size = resolve_array_size(res, first_slice, pDesc->TexCube.ArraySize);
      vt = (arr_size > 1) ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
   }

   tmp.mip_slice = mip;
   tmp.first_array_slice = first_slice;
   tmp.array_size = arr_size;

   VkImageView iv = create_image_view(
      dev, res, fmt, vt,
      mip, 1, first_slice, arr_size, 0,
      D3D12DDI_DEFAULT_SHADER_4_COMPONENT_MAPPING, false, true);
   tmp.vk_image_view = iv;
   tmp.view_ref = create_view_ref(dev, iv, VK_NULL_HANDLE, VK_NULL_HANDLE);

   commit_descriptor_slot(dev, slot, &tmp);
}

static inline uint32_t
slots_in_shard_fwd(const struct aurora_d3d12_descriptor *ptr)
{
   uintptr_t p = (uintptr_t)ptr;
   uintptr_t avail = AURORA_DESC_SHARD_BYTES - (p & (AURORA_DESC_SHARD_BYTES - 1u));
   return (uint32_t)((avail + AURORA_D3D12_DESCRIPTOR_SIZE - 1u) /
                     AURORA_D3D12_DESCRIPTOR_SIZE);
}

static inline uint32_t
slots_in_shard_bwd(const struct aurora_d3d12_descriptor *last_ptr)
{
   uintptr_t off = (uintptr_t)last_ptr & (AURORA_DESC_SHARD_BYTES - 1u);
   return (uint32_t)(off / AURORA_D3D12_DESCRIPTOR_SIZE) + 1u;
}

static void
copy_descriptor_range(struct aurora_d3d12_device *dev,
                      struct aurora_d3d12_descriptor *dst,
                      const struct aurora_d3d12_descriptor *src,
                      UINT count)
{
   if (!count || dst == src)
      return;

   bool backward = (dst > src && dst < src + count);
   UINT pos = backward ? count : 0u;

   struct aurora_d3d12_view_ref *old_vrs[AURORA_DESC_CHUNK_SIZE];
   struct aurora_d3d12_res_ref *old_rrs[AURORA_DESC_CHUNK_SIZE];
   struct aurora_d3d12_res_ref *old_crs[AURORA_DESC_CHUNK_SIZE];

   bool holding_desc_lock = false;
   struct aurora_d3d12_desc_heap *dst_h = NULL;

   while (backward ? (pos > 0u) : (pos < count)) {
      UINT chunk_n;
      struct aurora_d3d12_descriptor *d_ptr;
      const struct aurora_d3d12_descriptor *s_ptr;
      if (backward) {
         UINT d_max = slots_in_shard_bwd(&dst[pos - 1u]);
         UINT s_max = slots_in_shard_bwd(&src[pos - 1u]);
         chunk_n = pos;
         if (d_max < chunk_n) chunk_n = d_max;
         if (s_max < chunk_n) chunk_n = s_max;
         if (chunk_n > AURORA_DESC_CHUNK_SIZE) chunk_n = AURORA_DESC_CHUNK_SIZE;
         pos -= chunk_n;
         d_ptr = &dst[pos];
         s_ptr = &src[pos];
      } else {
         UINT rem = count - pos;
         UINT d_max = slots_in_shard_fwd(&dst[pos]);
         UINT s_max = slots_in_shard_fwd(&src[pos]);
         chunk_n = rem;
         if (d_max < chunk_n) chunk_n = d_max;
         if (s_max < chunk_n) chunk_n = s_max;
         if (chunk_n > AURORA_DESC_CHUNK_SIZE) chunk_n = AURORA_DESC_CHUNK_SIZE;
         d_ptr = &dst[pos];
         s_ptr = &src[pos];
         pos += chunk_n;
      }

      if (dev && !holding_desc_lock) {
         AcquireSRWLockShared(&dev->desc_lock);
         holding_desc_lock = true;
         dst_h = find_heap_for_slot_locked(dev, dst);
      }

      uint32_t d_shard = aurora_d3d12_desc_slot_shard(d_ptr);
      uint32_t s_shard = aurora_d3d12_desc_slot_shard(s_ptr);
      if (dev) {
         if (d_shard == s_shard) {
            AcquireSRWLockExclusive(&dev->desc_slot_locks[d_shard].lock);
         } else if (d_shard < s_shard) {
            AcquireSRWLockExclusive(&dev->desc_slot_locks[d_shard].lock);
            AcquireSRWLockShared(&dev->desc_slot_locks[s_shard].lock);
         } else {
            AcquireSRWLockShared(&dev->desc_slot_locks[s_shard].lock);
            AcquireSRWLockExclusive(&dev->desc_slot_locks[d_shard].lock);
         }
      }

      uint32_t old_vr_cnt = 0u;
      uint32_t old_rr_cnt = 0u;
      uint32_t old_cr_cnt = 0u;
      if (backward) {
         for (UINT i = chunk_n; i > 0u; i--) {
            UINT idx = i - 1u;
            struct aurora_d3d12_descriptor *d = &d_ptr[idx];
            const struct aurora_d3d12_descriptor *s = &s_ptr[idx];
            struct aurora_d3d12_view_ref *new_vr = s->view_ref;
            struct aurora_d3d12_res_ref *new_rr = s->res_ref;
            struct aurora_d3d12_res_ref *new_cr = s->counter_res_ref;
            if (d->view_ref) old_vrs[old_vr_cnt++] = d->view_ref;
            if (d->res_ref) old_rrs[old_rr_cnt++] = d->res_ref;
            if (d->counter_res_ref) old_crs[old_cr_cnt++] = d->counter_res_ref;
            aurora_d3d12_view_ref_add(new_vr);
            aurora_d3d12_res_ref_add(new_rr);
            aurora_d3d12_res_ref_add(new_cr);
            *d = *s;
         }
      } else {
         for (UINT idx = 0u; idx < chunk_n; idx++) {
            struct aurora_d3d12_descriptor *d = &d_ptr[idx];
            const struct aurora_d3d12_descriptor *s = &s_ptr[idx];
            struct aurora_d3d12_view_ref *new_vr = s->view_ref;
            struct aurora_d3d12_res_ref *new_rr = s->res_ref;
            struct aurora_d3d12_res_ref *new_cr = s->counter_res_ref;
            if (d->view_ref) old_vrs[old_vr_cnt++] = d->view_ref;
            if (d->res_ref) old_rrs[old_rr_cnt++] = d->res_ref;
            if (d->counter_res_ref) old_crs[old_cr_cnt++] = d->counter_res_ref;
            aurora_d3d12_view_ref_add(new_vr);
            aurora_d3d12_res_ref_add(new_rr);
            aurora_d3d12_res_ref_add(new_cr);
            *d = *s;
         }
      }

      if (dev) {
         if (d_shard == s_shard) {
            ReleaseSRWLockExclusive(&dev->desc_slot_locks[d_shard].lock);
         } else {
            ReleaseSRWLockExclusive(&dev->desc_slot_locks[d_shard].lock);
            ReleaseSRWLockShared(&dev->desc_slot_locks[s_shard].lock);
         }
      }

      bool try_reclaim = false;
      if (dst_h) {
         note_heap_range_written(dst_h, d_ptr, chunk_n);
         if (old_vr_cnt > 0u &&
             heap_retire_bindless_views_batch(dev, dst_h, old_vrs, old_vr_cnt,
                                              &try_reclaim))
            old_vr_cnt = 0u;
      }

      if (old_vr_cnt > 0u || old_rr_cnt > 0u || old_cr_cnt > 0u || try_reclaim) {
         if (holding_desc_lock) {
            ReleaseSRWLockShared(&dev->desc_lock);
            holding_desc_lock = false;
         }
         for (uint32_t k = 0u; k < old_vr_cnt; k++)
            aurora_d3d12_view_ref_release(old_vrs[k]);
         for (uint32_t k = 0u; k < old_rr_cnt; k++)
            aurora_d3d12_res_ref_release(old_rrs[k]);
         for (uint32_t k = 0u; k < old_cr_cnt; k++)
            aurora_d3d12_res_ref_release(old_crs[k]);
         if (try_reclaim)
            reclaim_retired_bindless_views(dev, dst_h);
      }
   }

   if (holding_desc_lock)
      ReleaseSRWLockShared(&dev->desc_lock);
}

static VOID APIENTRY
aurora_d3d12_CopyDescriptorsSimple(
   D3D12DDI_HDEVICE hDevice,
   UINT NumDescriptors,
   D3D12DDI_CPU_DESCRIPTOR_HANDLE DestStart,
   D3D12DDI_CPU_DESCRIPTOR_HANDLE SrcStart,
   D3D12DDI_DESCRIPTOR_HEAP_TYPE Type)
{
   struct aurora_d3d12_device *dev =
      (struct aurora_d3d12_device *)hDevice.pDrvPrivate;
   (void)Type;
   if (!NumDescriptors || !DestStart.ptr || !SrcStart.ptr)
      return;
   struct aurora_d3d12_descriptor *dst = cpu_handle_to_slot(DestStart);
   const struct aurora_d3d12_descriptor *src = cpu_handle_to_slot(SrcStart);
   copy_descriptor_range(dev, dst, src, NumDescriptors);
}

static VOID APIENTRY
aurora_d3d12_CopyDescriptors(
   D3D12DDI_HDEVICE hDevice,
   UINT NumDestRanges,
   CONST D3D12DDI_CPU_DESCRIPTOR_HANDLE *pDestStarts,
   CONST UINT *pDestSizes,
   UINT NumSrcRanges,
   CONST D3D12DDI_CPU_DESCRIPTOR_HANDLE *pSrcStarts,
   CONST UINT *pSrcSizes,
   D3D12DDI_DESCRIPTOR_HEAP_TYPE Type)
{
   struct aurora_d3d12_device *dev =
      (struct aurora_d3d12_device *)hDevice.pDrvPrivate;
   (void)Type;
   UINT di = 0, doff = 0, si = 0, soff = 0;

   while (di < NumDestRanges && si < NumSrcRanges) {
      UINT dlen = pDestSizes ? pDestSizes[di] : 1u;
      UINT slen = pSrcSizes ? pSrcSizes[si] : 1u;
      if (dlen == 0) { di++; doff = 0; continue; }
      if (slen == 0) { si++; soff = 0; continue; }
      UINT drem = dlen - doff;
      UINT srem = slen - soff;
      UINT n = drem < srem ? drem : srem;
      if (n > 0 && pDestStarts[di].ptr && pSrcStarts[si].ptr) {
         struct aurora_d3d12_descriptor *dst =
            cpu_handle_to_slot(pDestStarts[di]) + doff;
         const struct aurora_d3d12_descriptor *src =
            cpu_handle_to_slot(pSrcStarts[si]) + soff;
         copy_descriptor_range(dev, dst, src, n);
         doff += n;
         soff += n;
      } else {
         doff += n;
         soff += n;
      }
      if (doff >= dlen) { di++; doff = 0; }
      if (soff >= slen) { si++; soff = 0; }
   }
}

static VOID APIENTRY
aurora_d3d12_CreateSamplerFeedbackUnorderedAccessView_0075(
   D3D12DDI_HDEVICE hDevice,
   D3D12DDI_HRESOURCE hDrvTargetedResource,
   D3D12DDI_HRESOURCE hDrvFeedbackResource,
   D3D12DDI_CPU_DESCRIPTOR_HANDLE DestDescriptor)
{
   struct aurora_d3d12_device *dev =
      (struct aurora_d3d12_device *)hDevice.pDrvPrivate;
   (void)hDrvTargetedResource;
   (void)hDrvFeedbackResource;
   struct aurora_d3d12_descriptor *slot = cpu_handle_to_slot(DestDescriptor);
   if (slot) {
      struct aurora_d3d12_descriptor empty;
      memset(&empty, 0, sizeof(empty));
      commit_descriptor_slot(dev, slot, &empty);
   }
}

/* =========================================================================
 * DDI Function Table Fillers (0025, 0040, 0054, 0075, 0088)
 * ========================================================================= */
#define FILL_DESC_COMMON(f) do { \
   (f)->pfnCalcPrivateDescriptorHeapSize = aurora_d3d12_CalcPrivateDescriptorHeapSize; \
   (f)->pfnCreateDescriptorHeap = aurora_d3d12_CreateDescriptorHeap; \
   (f)->pfnDestroyDescriptorHeap = aurora_d3d12_DestroyDescriptorHeap; \
   (f)->pfnGetDescriptorSizeInBytes = aurora_d3d12_GetDescriptorSizeInBytes; \
   (f)->pfnGetCPUDescriptorHandleForHeapStart = aurora_d3d12_GetCPUDescriptorHandleForHeapStart; \
   (f)->pfnGetGPUDescriptorHandleForHeapStart = aurora_d3d12_GetGPUDescriptorHandleForHeapStart; \
   (f)->pfnCreateShaderResourceView = aurora_d3d12_CreateShaderResourceView; \
   (f)->pfnCreateConstantBufferView = aurora_d3d12_CreateConstantBufferView; \
   (f)->pfnCreateSampler = aurora_d3d12_CreateSampler; \
   (f)->pfnCreateUnorderedAccessView = aurora_d3d12_CreateUnorderedAccessView; \
   (f)->pfnCreateRenderTargetView = aurora_d3d12_CreateRenderTargetView; \
   (f)->pfnCreateDepthStencilView = aurora_d3d12_CreateDepthStencilView; \
   (f)->pfnCopyDescriptors = aurora_d3d12_CopyDescriptors; \
   (f)->pfnCopyDescriptorsSimple = aurora_d3d12_CopyDescriptorsSimple; \
} while (0)

void
aurora_d3d12_fill_descriptor_funcs_0025(D3D12DDI_DEVICE_FUNCS_CORE_0025 *f)
{
   FILL_DESC_COMMON(f);
}

void
aurora_d3d12_fill_descriptor_funcs_0040(D3D12DDI_DEVICE_FUNCS_CORE_0040 *f)
{
   FILL_DESC_COMMON(f);
}

void
aurora_d3d12_fill_descriptor_funcs_0054(D3D12DDI_DEVICE_FUNCS_CORE_0054 *f)
{
   FILL_DESC_COMMON(f);
}

void
aurora_d3d12_fill_descriptor_funcs_0075(D3D12DDI_DEVICE_FUNCS_CORE_0075 *f)
{
   FILL_DESC_COMMON(f);
   f->pfnCreateSamplerFeedbackUnorderedAccessView =
      aurora_d3d12_CreateSamplerFeedbackUnorderedAccessView_0075;
}

void
aurora_d3d12_fill_descriptor_funcs_0088(D3D12DDI_DEVICE_FUNCS_CORE_0088 *f)
{
   FILL_DESC_COMMON(f);
   f->pfnCreateSamplerFeedbackUnorderedAccessView =
      aurora_d3d12_CreateSamplerFeedbackUnorderedAccessView_0075;
}
