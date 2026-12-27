/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "hk_agx3b_storage_decomp.h"

#include <sched.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <xf86drm.h>

#include "hk_buffer.h"
#include "hk_cmd_buffer.h"
#include "hk_cmd_pool.h"
#include "hk_device.h"
#include "hk_device_memory.h"
#include "hk_entrypoints.h"
#include "hk_image.h"
#include "hk_image_view.h"
#include "hk_physical_device.h"
#include "hk_queue.h"
#include "hk_render_pack.h"
#include "hk_sync.h"
#include "util/log.h"
#include "util/os_time.h"
#include "util/u_atomic.h"
#include "util/u_call_once.h"
#include "vk_alloc.h"
#include "vk_command_buffer.h"
#include "vk_drm_syncobj.h"
#include "vk_image.h"
#include "vk_queue.h"

static inline bool
range_covers(uint32_t a_start, uint32_t a_count,
             uint32_t b_start, uint32_t b_count)
{
   return a_start <= b_start &&
          (a_start + a_count) >= (b_start + b_count);
}

static inline bool
range_overlaps(uint32_t a_start, uint32_t a_count,
               uint32_t b_start, uint32_t b_count)
{
   return a_start < (b_start + b_count) && b_start < (a_start + a_count);
}

/* Whether tiles and metadata written through one image are the other image's
 * own: one image, or consistent aliases (hk_image::storage_id). What this
 * file tracks is the state of the memory, so entries compare by this. */
static inline bool
same_storage(const struct hk_image *a, const struct hk_image *b)
{
   return a == b || (a && b && a->storage_id != 0 &&
                     a->storage_id == b->storage_id);
}

static inline struct hk_storage_meta *
image_meta(const struct hk_image *image)
{
   return image ? __atomic_load_n(&image->storage_meta, __ATOMIC_ACQUIRE)
                : NULL;
}

static inline bool
entry_covers(const struct hk_g17p_storage_dirty_entry *a,
             const struct hk_g17p_storage_dirty_entry *b)
{
   return same_storage(a->image, b->image) &&
          range_covers(a->base_mip, a->mip_count, b->base_mip, b->mip_count) &&
          range_covers(a->base_layer, a->layer_count,
                       b->base_layer, b->layer_count);
}

static inline bool
entry_overlaps(const struct hk_g17p_storage_dirty_entry *a,
               const struct hk_g17p_storage_dirty_entry *b)
{
   return same_storage(a->image, b->image) &&
          range_overlaps(a->base_mip, a->mip_count,
                         b->base_mip, b->mip_count) &&
          range_overlaps(a->base_layer, a->layer_count,
                         b->base_layer, b->layer_count);
}

static inline void
entry_refresh_producer(struct hk_g17p_storage_dirty_entry *dst,
                       const struct hk_g17p_storage_dirty_entry *src)
{
   if (src->producer_point > dst->producer_point ||
       src->producer_submit_id > dst->producer_submit_id) {
      dst->producer_point = src->producer_point;
      dst->producer_submit_id = src->producer_submit_id;
   }
}

static unsigned
dirty_entry_subtract_2d(const struct hk_g17p_storage_dirty_entry *e,
                        const struct hk_g17p_storage_dirty_entry *range,
                        struct hk_g17p_storage_dirty_entry pieces[4])
{
   /* Exact 2D rectangle difference e \ range into up to 4 disjoint rects. */
   const uint32_t em0 = e->base_mip, em1 = em0 + e->mip_count;
   const uint32_t el0 = e->base_layer, el1 = el0 + e->layer_count;
   const uint32_t rm0 = range->base_mip, rm1 = rm0 + range->mip_count;
   const uint32_t rl0 = range->base_layer, rl1 = rl0 + range->layer_count;
   const uint32_t im0 = MAX2(em0, rm0);
   const uint32_t im1 = MIN2(em1, rm1);

   unsigned n_pieces = 0;
   if (em0 < im0) {
      pieces[n_pieces] = *e;
      pieces[n_pieces].base_mip = (uint16_t)em0;
      pieces[n_pieces].mip_count = (uint16_t)(im0 - em0);
      n_pieces++;
   }
   if (im1 < em1) {
      pieces[n_pieces] = *e;
      pieces[n_pieces].base_mip = (uint16_t)im1;
      pieces[n_pieces].mip_count = (uint16_t)(em1 - im1);
      n_pieces++;
   }
   if (el0 < rl0) {
      pieces[n_pieces] = *e;
      pieces[n_pieces].base_mip = (uint16_t)im0;
      pieces[n_pieces].mip_count = (uint16_t)(im1 - im0);
      pieces[n_pieces].base_layer = (uint16_t)el0;
      pieces[n_pieces].layer_count = (uint16_t)(MIN2(el1, rl0) - el0);
      n_pieces++;
   }
   if (rl1 < el1) {
      pieces[n_pieces] = *e;
      pieces[n_pieces].base_mip = (uint16_t)im0;
      pieces[n_pieces].mip_count = (uint16_t)(im1 - im0);
      pieces[n_pieces].base_layer = (uint16_t)MAX2(el0, rl1);
      pieces[n_pieces].layer_count = (uint16_t)(el1 - MAX2(el0, rl1));
      n_pieces++;
   }
   return n_pieces;
}

static void
dynarray_subtract_range(struct util_dynarray *arr,
                        const struct hk_g17p_storage_dirty_entry *range,
                        bool filter_producer_queue,
                        struct hk_queue *producer_queue, bool only_reset_only)
{
   if (arr->size == 0)
      return;

   struct hk_g17p_storage_dirty_entry *items = arr->data;
   const size_t count =
      util_dynarray_num_elements(arr, struct hk_g17p_storage_dirty_entry);
   size_t out = 0;
   struct util_dynarray extras = UTIL_DYNARRAY_INIT;

   for (size_t i = 0; i < count; ++i) {
      const struct hk_g17p_storage_dirty_entry e = items[i];
      if (!same_storage(e.image, range->image) ||
          (filter_producer_queue && e.producer_queue != producer_queue) ||
          (only_reset_only && !e.reset_only) || !entry_overlaps(&e, range)) {
         items[out++] = e;
         continue;
      }
      if (entry_covers(range, &e))
         continue;

      struct hk_g17p_storage_dirty_entry pieces[4];
      const unsigned n_pieces = dirty_entry_subtract_2d(&e, range, pieces);
      if (n_pieces > 0) {
         items[out++] = pieces[0];
         for (unsigned p = 1; p < n_pieces; ++p) {
            util_dynarray_append_typed(&extras,
                                       struct hk_g17p_storage_dirty_entry,
                                       pieces[p]);
         }
      }
   }

   arr->size = out * sizeof(struct hk_g17p_storage_dirty_entry);
   if (extras.size != 0) {
      util_dynarray_foreach(&extras, struct hk_g17p_storage_dirty_entry, ep)
         util_dynarray_append_typed(arr, struct hk_g17p_storage_dirty_entry, *ep);
      util_dynarray_fini(&extras);
   }
}

static void
dynarray_add_single_entry(struct util_dynarray *arr,
                          const struct hk_g17p_storage_dirty_entry *entry)
{
   struct hk_g17p_storage_dirty_entry *items = arr->data;
   const size_t count =
      util_dynarray_num_elements(arr, struct hk_g17p_storage_dirty_entry);

   for (size_t i = 0; i < count; ++i) {
      if (items[i].producer_queue != entry->producer_queue)
         continue;

      if (!same_storage(items[i].image, entry->image))
         continue;

      if (entry_covers(&items[i], entry)) {
         if (!entry->covered_by_intra_cb)
            items[i].covered_by_intra_cb = false;
         if (!entry->layout_hidden)
            items[i].layout_hidden = false;
         if (!items[i].reset_only || entry->reset_only) {
            entry_refresh_producer(&items[i], entry);
            return;
         }
      }

      if (items[i].reset_only != entry->reset_only ||
          items[i].layout_hidden != entry->layout_hidden)
         continue;

      /* Coalesce entries with identical mip span and adjacent/overlapping
       * layers, or identical layer span and adjacent/overlapping mips. */
      if (items[i].base_mip == entry->base_mip &&
          items[i].mip_count == entry->mip_count) {
         const uint32_t a0 = items[i].base_layer;
         const uint32_t a1 = a0 + items[i].layer_count;
         const uint32_t b0 = entry->base_layer;
         const uint32_t b1 = b0 + entry->layer_count;
         if (a0 <= b1 && b0 <= a1) {
            const uint32_t lo = MIN2(a0, b0);
            const uint32_t hi = MAX2(a1, b1);
            items[i].base_layer = (uint16_t)lo;
            items[i].layer_count = (uint16_t)(hi - lo);
            if (!entry->covered_by_intra_cb)
               items[i].covered_by_intra_cb = false;
            entry_refresh_producer(&items[i], entry);
            return;
         }
      }
      if (items[i].base_layer == entry->base_layer &&
          items[i].layer_count == entry->layer_count) {
         const uint32_t a0 = items[i].base_mip;
         const uint32_t a1 = a0 + items[i].mip_count;
         const uint32_t b0 = entry->base_mip;
         const uint32_t b1 = b0 + entry->mip_count;
         if (a0 <= b1 && b0 <= a1) {
            const uint32_t lo = MIN2(a0, b0);
            const uint32_t hi = MAX2(a1, b1);
            items[i].base_mip = (uint16_t)lo;
            items[i].mip_count = (uint16_t)(hi - lo);
            if (!entry->covered_by_intra_cb)
               items[i].covered_by_intra_cb = false;
            entry_refresh_producer(&items[i], entry);
            return;
         }
      }
   }

   util_dynarray_append_typed(arr, struct hk_g17p_storage_dirty_entry, *entry);
}

static void
dynarray_add_entry(struct util_dynarray *arr,
                   const struct hk_g17p_storage_dirty_entry *entry)
{
   /* Maintain the invariant that for any (image, producer_queue), a
    * reset_only=true entry never overlaps a reset_only=false (full decompress)
    * entry, so a broader metadata reset can never overwrite compressed tiles
    * before or after a narrower decompress. */
   if (!entry->reset_only) {
      dynarray_subtract_range(arr, entry, true, entry->producer_queue,
                              true /* only_reset_only */);
      dynarray_add_single_entry(arr, entry);
      return;
   }

   struct hk_g17p_storage_dirty_entry *items = arr->data;
   const size_t count =
      util_dynarray_num_elements(arr, struct hk_g17p_storage_dirty_entry);
   bool overlaps_full = false;
   for (size_t i = 0; i < count; ++i) {
      if (items[i].producer_queue == entry->producer_queue &&
          same_storage(items[i].image, entry->image) && !items[i].reset_only &&
          entry_overlaps(&items[i], entry)) {
         if (!entry->layout_hidden)
            items[i].layout_hidden = false;
         if (entry_covers(&items[i], entry)) {
            if (!entry->covered_by_intra_cb)
               items[i].covered_by_intra_cb = false;
            entry_refresh_producer(&items[i], entry);
            return;
         }
         overlaps_full = true;
      }
   }

   if (!overlaps_full) {
      dynarray_add_single_entry(arr, entry);
      return;
   }

   struct util_dynarray rem = UTIL_DYNARRAY_INIT;
   util_dynarray_append_typed(&rem, struct hk_g17p_storage_dirty_entry, *entry);
   for (size_t i = 0; i < count; ++i) {
      if (items[i].producer_queue == entry->producer_queue &&
          same_storage(items[i].image, entry->image) && !items[i].reset_only &&
          entry_overlaps(&items[i], entry)) {
         if (!entry->covered_by_intra_cb)
            items[i].covered_by_intra_cb = false;
         entry_refresh_producer(&items[i], entry);
         dynarray_subtract_range(&rem, &items[i], false, NULL, false);
      }
   }
   util_dynarray_foreach(&rem, struct hk_g17p_storage_dirty_entry, r)
      dynarray_add_single_entry(arr, r);
   util_dynarray_fini(&rem);
}

/* `range` is now in a layout that hides it from storage shaders, or in one
 * that does not. Hiding needs to know that this is the latest layout, which
 * only holds against entries of the same queue. */
static void
dynarray_set_layout_hidden(struct util_dynarray *arr,
                           const struct hk_g17p_storage_dirty_entry *range,
                           bool hidden)
{
   struct util_dynarray extras = UTIL_DYNARRAY_INIT;

   util_dynarray_foreach(arr, struct hk_g17p_storage_dirty_entry, e) {
      if (e->layout_hidden == hidden || !entry_overlaps(e, range) ||
          (hidden && e->producer_queue != range->producer_queue))
         continue;

      struct hk_g17p_storage_dirty_entry pieces[4];
      const unsigned n_pieces = dirty_entry_subtract_2d(e, range, pieces);
      for (unsigned p = 0; p < n_pieces; ++p) {
         util_dynarray_append_typed(&extras, struct hk_g17p_storage_dirty_entry,
                                    pieces[p]);
      }

      const uint32_t mip0 = MAX2(e->base_mip, range->base_mip);
      const uint32_t mip1 = MIN2(e->base_mip + e->mip_count,
                                 range->base_mip + range->mip_count);
      const uint32_t layer0 = MAX2(e->base_layer, range->base_layer);
      const uint32_t layer1 = MIN2(e->base_layer + e->layer_count,
                                   range->base_layer + range->layer_count);
      e->base_mip = (uint16_t)mip0;
      e->mip_count = (uint16_t)(mip1 - mip0);
      e->base_layer = (uint16_t)layer0;
      e->layer_count = (uint16_t)(layer1 - layer0);
      e->layout_hidden = hidden;
   }

   util_dynarray_foreach(&extras, struct hk_g17p_storage_dirty_entry, e)
      util_dynarray_append_typed(arr, struct hk_g17p_storage_dirty_entry, *e);
   util_dynarray_fini(&extras);
}

static void
dynarray_remove_range(struct util_dynarray *arr,
                      const struct hk_g17p_storage_dirty_entry *range,
                      bool remove_any_overlap)
{
   if (arr->size == 0)
      return;

   if (!remove_any_overlap) {
      dynarray_subtract_range(arr, range, false, NULL, false);
      return;
   }

   struct hk_g17p_storage_dirty_entry *items = arr->data;
   size_t count =
      util_dynarray_num_elements(arr, struct hk_g17p_storage_dirty_entry);
   size_t out = 0;

   for (size_t i = 0; i < count; ++i) {
      const struct hk_g17p_storage_dirty_entry e = items[i];
      if (!entry_overlaps(&e, range))
         items[out++] = e;
   }

   arr->size = out * sizeof(struct hk_g17p_storage_dirty_entry);
}

static void
dynarray_add_va_range(struct util_dynarray *arr, uint64_t va_lo, uint64_t va_hi,
                      const struct hk_image *keep_image)
{
   if (va_lo >= va_hi)
      return;

   struct hk_g17p_storage_va_range *items = arr->data;
   const size_t count =
      util_dynarray_num_elements(arr, struct hk_g17p_storage_va_range);
   for (size_t i = 0; i < count; ++i) {
      if (items[i].va_lo <= va_lo && items[i].va_hi >= va_hi &&
          (items[i].keep_image == NULL || items[i].keep_image == keep_image))
         return;
   }
   util_dynarray_append_typed(arr, struct hk_g17p_storage_va_range,
                        ((struct hk_g17p_storage_va_range){
                           .va_lo = va_lo,
                           .va_hi = va_hi,
                           .keep_image = keep_image,
                        }));
}

static bool
entry_is_aliased_by(const struct hk_g17p_storage_dirty_entry *e, uint64_t va_lo,
                    uint64_t va_hi, const struct hk_image *keep_image)
{
   return !same_storage(e->image, keep_image) && e->va_lo < e->va_hi &&
          e->va_lo < va_hi && va_lo < e->va_hi;
}

/* Drop the entries of images that lost their memory to `keep_image`. Detached
 * metadata survives that, and with it the entries of a list of clean ranges.
 * For a list of dirty ones, `ended` collects the metadata they leave behind. */
static uint32_t
dynarray_evict_alias_va(struct util_dynarray *arr, uint64_t va_lo,
                        uint64_t va_hi, const struct hk_image *keep_image,
                        struct util_dynarray *ended)
{
   if (va_lo >= va_hi || arr->size == 0)
      return 0;

   struct hk_g17p_storage_dirty_entry *items = arr->data;
   const size_t count =
      util_dynarray_num_elements(arr, struct hk_g17p_storage_dirty_entry);
   size_t out = 0;
   uint32_t evicted = 0;

   for (size_t i = 0; i < count; ++i) {
      const struct hk_g17p_storage_dirty_entry *e = &items[i];
      if (entry_is_aliased_by(e, va_lo, va_hi, keep_image)) {
         struct hk_storage_meta *meta = image_meta(e->image);
         if (meta && ended)
            util_dynarray_append_typed(ended, struct hk_storage_meta *,
                                       meta);
         if (!meta || ended) {
            evicted++;
            continue;
         }
      }
      items[out++] = *e;
   }

   arr->size = out * sizeof(struct hk_g17p_storage_dirty_entry);
   return evicted;
}

static bool
image_range_has_compressed_level(const struct hk_image *image,
                                 uint32_t base_mip, uint32_t mip_count)
{
   const struct ail_layout *layout = &image->planes[0].layout;
   if (!layout->compressed)
      return false;
   for (uint32_t i = 0; i < mip_count; ++i) {
      if (ail_is_level_logically_compressed(layout, base_mip + i))
         return true;
   }
   return false;
}

/* Whether executing the entry late could overwrite what another resource has
 * since put into the image's memory. A reset of detached metadata does not
 * touch that memory. */
static bool
entry_has_buf_alias(const struct hk_g17p_storage_dirty_entry *entry)
{
   return !(entry->reset_only && image_meta(entry->image)) &&
          hk_g17p_storage_image_may_alias_buffer(entry->image);
}

/* No barrier or shader announces a write to a sparse resource's own address as
 * one to this image's memory. */
static bool
entry_has_sparse_alias(const struct hk_g17p_storage_dirty_entry *entry)
{
   const struct hk_device_memory *mem =
      entry->image ? entry->image->planes[0].mem : NULL;
   return mem && p_atomic_read(&mem->storage_sparse_alias) != 0;
}

/* Whether the host could write the image's memory, once this submit is done,
 * through a buffer that is not bound yet. Nothing announces that write before
 * it happens. Non-HOST_VISIBLE memory cannot be host-mapped on any kernel. */
static bool
hk_device_memory_is_host_visible(const struct hk_device_memory *mem)
{
   if (!mem || !mem->bo || (mem->bo->flags & AGX_BO_GPU_CACHED))
      return false;
   const struct hk_device *dev = (const struct hk_device *)mem->vk.base.device;
   const struct hk_physical_device *pdev =
      dev ? (const struct hk_physical_device *)dev->vk.physical : NULL;
   if (pdev && mem->vk.memory_type_index < pdev->mem_type_count) {
      return (pdev->mem_types[mem->vk.memory_type_index].propertyFlags &
              VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0;
   }
   return true;
}

static bool
image_has_host_alias(const struct hk_image *image)
{
   return image && image_meta(image) != NULL &&
          hk_device_memory_is_host_visible(image->planes[0].mem);
}

static bool
entry_has_host_alias(const struct hk_g17p_storage_dirty_entry *entry)
{
   if (entry->reset_only)
      return false;
   return image_has_host_alias(entry->image);
}

static inline uint32_t *
image_uncomp_mips(struct hk_image *image)
{
   assert(image);
   struct hk_storage_meta *meta =
      __atomic_load_n(&image->storage_meta, __ATOMIC_ACQUIRE);
   return meta ? &meta->uncomp_mips : &image->g17p_storage_uncomp_mips;
}

static inline uint64_t *
image_uncomp_layers_m0(struct hk_image *image)
{
   assert(image);
   struct hk_storage_meta *meta =
      __atomic_load_n(&image->storage_meta, __ATOMIC_ACQUIRE);
   return meta ? &meta->uncomp_layers_m0
               : &image->g17p_storage_uncomp_layers_m0;
}

static inline uint32_t *
image_demoted(struct hk_image *image)
{
   assert(image);
   struct hk_storage_meta *meta =
      __atomic_load_n(&image->storage_meta, __ATOMIC_ACQUIRE);
   return meta ? &meta->demoted : &image->g17p_storage_demoted;
}

static inline uint32_t *
image_demote_count(struct hk_image *image)
{
   assert(image);
   struct hk_storage_meta *meta =
      __atomic_load_n(&image->storage_meta, __ATOMIC_ACQUIRE);
   return meta ? &meta->demote_count : &image->g17p_storage_demote_count;
}

static inline uint64_t *
image_render_sweeps(struct hk_image *image)
{
   assert(image);
   struct hk_storage_meta *meta =
      __atomic_load_n(&image->storage_meta, __ATOMIC_ACQUIRE);
   return meta ? &meta->render_sweeps : &image->g17p_storage_render_sweeps;
}

static inline uint32_t *
image_decompress_count(struct hk_image *image)
{
   assert(image);
   struct hk_storage_meta *meta =
      __atomic_load_n(&image->storage_meta, __ATOMIC_ACQUIRE);
   return meta ? &meta->decompress_count
               : &image->g17p_storage_decompress_count;
}

static inline uint32_t *
image_skip_miss_field(struct hk_image *image, bool reset_only)
{
   assert(image);
   struct hk_storage_meta *meta =
      __atomic_load_n(&image->storage_meta, __ATOMIC_ACQUIRE);
   if (meta)
      return reset_only ? &meta->skip_miss_reset_mips
                        : &meta->skip_miss_decomp_mips;
   return reset_only ? &image->g17p_storage_skip_miss_reset_mips
                     : &image->g17p_storage_skip_miss_decomp_mips;
}

static inline uint32_t *
image_skip_recovered_field(struct hk_image *image, bool reset_only)
{
   assert(image);
   struct hk_storage_meta *meta =
      __atomic_load_n(&image->storage_meta, __ATOMIC_ACQUIRE);
   if (meta)
      return reset_only ? &meta->skip_recovered_reset_mips
                        : &meta->skip_recovered_decomp_mips;
   return reset_only ? &image->g17p_storage_skip_recovered_reset_mips
                     : &image->g17p_storage_skip_recovered_decomp_mips;
}

static bool
layout_hides_storage(VkImageLayout layout)
{
   return hk_g17p_storage_layout_hides_storage(layout);
}

/* Whether a storage shader can skip decompressing the entry. Unsafe aliases
 * (buffer/sparse/host/external) and in-band VA aliases have no part in this
 * image's layout. Detached private DEVICE_LOCAL image-only overlaps stay hidden
 * until a layout transition or wildcard MemoryBarrier2(MEMORY_WRITE) exposes
 * them. */
static bool
entry_is_hidden(const struct hk_g17p_storage_dirty_entry *entry)
{
   if (!entry->layout_hidden || !entry->image)
      return false;
   struct hk_storage_meta *meta = image_meta(entry->image);
   if (meta) {
      return !__atomic_load_n(&meta->has_unsafe_alias, __ATOMIC_ACQUIRE) &&
             !entry_has_buf_alias(entry) && !entry_has_host_alias(entry) &&
             !entry_has_sparse_alias(entry);
   }
   return !__atomic_load_n(&entry->image->g17p_storage_has_va_alias,
                           __ATOMIC_ACQUIRE) &&
          !entry_has_buf_alias(entry);
}

static uint32_t
mip_range_bitmask(uint32_t base_mip, uint32_t mip_count)
{
   uint32_t mask = 0;
   for (uint32_t i = 0; i < mip_count; ++i) {
      const uint32_t lvl = base_mip + i;
      if (lvl < 32)
         mask |= BITFIELD_BIT(lvl);
   }
   return mask;
}

static uint64_t
layer_range_bitmask(uint32_t base_layer, uint32_t layer_count)
{
   if (base_layer >= 64 || !layer_count)
      return 0;
   const uint32_t count = MIN2(layer_count, 64u - base_layer);
   return count == 64u ? ~0ull : (((1ull << count) - 1ull) << base_layer);
}

static void
image_clear_uncomp_all(struct hk_image *image)
{
   if (!image)
      return;
   __atomic_store_n(image_uncomp_mips(image), 0u, __ATOMIC_RELEASE);
   __atomic_store_n(image_uncomp_layers_m0(image), 0ull, __ATOMIC_RELEASE);
}

static void
image_clear_uncomp_mips(struct hk_image *image, uint32_t base_mip,
                        uint32_t mip_count, uint32_t base_layer,
                        uint32_t layer_count)
{
   if (!image || !mip_count || !layer_count)
      return;
   const uint32_t mask = mip_range_bitmask(base_mip, mip_count);
   if (mask)
      __atomic_fetch_and(image_uncomp_mips(image), ~mask, __ATOMIC_RELEASE);
   if (base_mip == 0 && image->vk.array_layers > 1 &&
       image->vk.array_layers <= 64 &&
       base_layer < image->vk.array_layers) {
      const uint32_t eff_layers =
         MIN2(layer_count, image->vk.array_layers - base_layer);
      const uint64_t lmask = layer_range_bitmask(base_layer, eff_layers);
      if (lmask)
         __atomic_fetch_and(image_uncomp_layers_m0(image), ~lmask,
                            __ATOMIC_RELEASE);
   }
}

static void
image_set_uncomp_mips(struct hk_image *image, uint32_t base_mip,
                      uint32_t mip_count, uint32_t base_layer,
                      uint32_t layer_count)
{
   if (!image || !mip_count || !layer_count ||
       base_layer >= image->vk.array_layers)
      return;
   const uint32_t eff_layers =
      MIN2(layer_count, image->vk.array_layers - base_layer);
   const bool all_layers =
      base_layer == 0 && eff_layers >= image->vk.array_layers;
   if (base_mip == 0 && image->vk.array_layers > 1 &&
       image->vk.array_layers <= 64) {
      const uint64_t lmask = layer_range_bitmask(base_layer, eff_layers);
      const uint64_t all_lmask =
         layer_range_bitmask(0, image->vk.array_layers);
      const uint64_t now = __atomic_or_fetch(image_uncomp_layers_m0(image),
                                             lmask, __ATOMIC_RELEASE);
      if ((now & all_lmask) == all_lmask)
         __atomic_fetch_or(image_uncomp_mips(image), BITFIELD_BIT(0),
                           __ATOMIC_RELEASE);
   }
   if (!all_layers)
      return;
   const uint32_t mask = mip_range_bitmask(base_mip, mip_count);
   if (mask)
      __atomic_fetch_or(image_uncomp_mips(image), mask, __ATOMIC_RELEASE);
}

static bool
meta_all_comp_mips_uncomp(const struct hk_storage_meta *meta)
{
   if (!meta || !meta->layout.compressed || !meta->mip_levels ||
       !meta->array_layers)
      return false;
   const bool per_layer_m0 =
      meta->array_layers > 1 && meta->array_layers <= 64;
   const uint64_t all_lmask =
      per_layer_m0 ? layer_range_bitmask(0, meta->array_layers) : 0ull;
   const uint32_t uncomp =
      __atomic_load_n(&meta->uncomp_mips, __ATOMIC_ACQUIRE);
   const uint64_t uncomp_l0 =
      per_layer_m0
         ? __atomic_load_n(&meta->uncomp_layers_m0, __ATOMIC_ACQUIRE)
         : 0ull;
   for (uint32_t lvl = 0; lvl < meta->mip_levels; ++lvl) {
      if (!ail_is_level_logically_compressed(&meta->layout, lvl))
         continue;
      if (lvl == 0 && per_layer_m0) {
         if ((uncomp_l0 & all_lmask) != all_lmask)
            return false;
         continue;
      }
      if (lvl >= 32 || !(uncomp & BITFIELD_BIT(lvl)))
         return false;
   }
   return true;
}

static bool
image_range_meta_uncomp(const struct hk_image *image, uint32_t base_mip,
                        uint32_t mip_count, uint32_t base_layer,
                        uint32_t layer_count)
{
   if (!image || !image->planes[0].layout.compressed || !mip_count ||
       !layer_count || base_layer >= image->vk.array_layers)
      return false;
   const struct ail_layout *layout = &image->planes[0].layout;
   const bool per_layer_m0 =
      image->vk.array_layers > 1 && image->vk.array_layers <= 64;
   const uint32_t eff_layers =
      MIN2(layer_count, image->vk.array_layers - base_layer);
   const uint64_t req_lmask =
      per_layer_m0 ? layer_range_bitmask(base_layer, eff_layers) : 0ull;
   const uint32_t uncomp = __atomic_load_n(
      image_uncomp_mips((struct hk_image *)image), __ATOMIC_ACQUIRE);
   const uint64_t uncomp_l0 =
      per_layer_m0
         ? __atomic_load_n(image_uncomp_layers_m0((struct hk_image *)image),
                           __ATOMIC_ACQUIRE)
         : 0ull;
   for (uint32_t i = 0; i < mip_count; ++i) {
      const uint32_t lvl = base_mip + i;
      if (!ail_is_level_logically_compressed(layout, lvl))
         continue;
      if (lvl == 0 && per_layer_m0) {
         if ((uncomp_l0 & req_lmask) != req_lmask)
            return false;
         continue;
      }
      if (lvl >= 32 || !(uncomp & BITFIELD_BIT(lvl)))
         return false;
   }
   return true;
}

static bool
image_range_meta_uncomp_safe(const struct hk_image *image, uint32_t base_mip,
                             uint32_t mip_count, uint32_t base_layer,
                             uint32_t layer_count)
{
   /* An alias can overwrite the metadata unless that is detached. */
   return image &&
          (image_meta(image) ||
           (!__atomic_load_n(&image->g17p_storage_has_va_alias,
                             __ATOMIC_ACQUIRE) &&
            !hk_g17p_storage_image_may_alias_buffer(image))) &&
          image_range_meta_uncomp(image, base_mip, mip_count, base_layer,
                                  layer_count);
}

static bool
image_range_skip_missed(const struct hk_image *image, uint32_t base_mip,
                        uint32_t mip_count, bool reset_only)
{
   if (!image || !mip_count)
      return false;
   const uint32_t mask = mip_range_bitmask(base_mip, mip_count);
   if (!mask)
      return false;
   const uint32_t *field =
      image_skip_miss_field((struct hk_image *)image, reset_only);
   return (__atomic_load_n(field, __ATOMIC_ACQUIRE) & mask) != 0;
}

static void
image_note_skip_miss_mask(struct hk_image *image, uint32_t mask,
                          bool reset_only)
{
   if (!image || !mask ||
       __atomic_load_n(image_demoted(image), __ATOMIC_ACQUIRE) != 0)
      return;
   uint32_t *field = image_skip_miss_field(image, reset_only);
   __atomic_fetch_or(field, mask, __ATOMIC_RELEASE);
}

static void
image_clear_skip_miss(struct hk_image *image, uint32_t base_mip,
                      uint32_t mip_count)
{
   if (!image || !mip_count)
      return;
   const uint32_t mask = mip_range_bitmask(base_mip, mip_count);
   if (!mask)
      return;
   uint32_t *decomp_miss = image_skip_miss_field(image, false);
   uint32_t *decomp_rec = image_skip_recovered_field(image, false);
   const uint32_t decomp_clear =
      mask & ~__atomic_load_n(decomp_rec, __ATOMIC_ACQUIRE) &
      __atomic_load_n(decomp_miss, __ATOMIC_RELAXED);
   if (decomp_clear) {
      __atomic_fetch_or(decomp_rec, decomp_clear, __ATOMIC_RELEASE);
      __atomic_fetch_and(decomp_miss, ~decomp_clear, __ATOMIC_RELEASE);
   }
   uint32_t *reset_miss = image_skip_miss_field(image, true);
   uint32_t *reset_rec = image_skip_recovered_field(image, true);
   const uint32_t reset_clear =
      mask & ~__atomic_load_n(reset_rec, __ATOMIC_ACQUIRE) &
      __atomic_load_n(reset_miss, __ATOMIC_RELAXED);
   if (reset_clear) {
      __atomic_fetch_or(reset_rec, reset_clear, __ATOMIC_RELEASE);
      __atomic_fetch_and(reset_miss, ~reset_clear, __ATOMIC_RELEASE);
   }
}

static bool
ranges_overlap_2d(const struct hk_g17p_storage_dirty_entry *a,
                  const struct hk_g17p_storage_dirty_entry *b)
{
   return range_overlaps(a->base_mip, a->mip_count, b->base_mip,
                         b->mip_count) &&
          range_overlaps(a->base_layer, a->layer_count, b->base_layer,
                         b->layer_count);
}

static void
meta_ranges_subtract(struct util_dynarray *arr,
                     const struct hk_storage_meta *meta,
                     const struct hk_g17p_storage_dirty_entry *range)
{
   if (!meta || arr->size == 0)
      return;

   struct hk_storage_meta_range *items = arr->data;
   const size_t count =
      util_dynarray_num_elements(arr, struct hk_storage_meta_range);
   size_t out = 0;
   struct util_dynarray extras = UTIL_DYNARRAY_INIT;

   for (size_t i = 0; i < count; ++i) {
      const struct hk_storage_meta_range r = items[i];
      if (r.meta != meta || !ranges_overlap_2d(&r.range, range)) {
         items[out++] = r;
         continue;
      }

      struct hk_g17p_storage_dirty_entry pieces[4];
      const unsigned n_pieces =
         dirty_entry_subtract_2d(&r.range, range, pieces);
      for (unsigned p = 0; p < n_pieces; ++p) {
         struct hk_storage_meta_range piece = r;
         piece.range = pieces[p];
         if (p == 0)
            items[out++] = piece;
         else
            util_dynarray_append_typed(
               &extras, struct hk_storage_meta_range, piece);
      }
   }

   arr->size = out * sizeof(struct hk_storage_meta_range);
   util_dynarray_foreach(&extras, struct hk_storage_meta_range, r)
      util_dynarray_append_typed(arr, struct hk_storage_meta_range, *r);
   util_dynarray_fini(&extras);
}

static bool
meta_ranges_overlap(const struct util_dynarray *arr,
                    const struct hk_storage_meta *meta,
                    const struct hk_g17p_storage_dirty_entry *range,
                    bool ignore_provisional)
{
   if (!meta)
      return false;
   util_dynarray_foreach(arr, struct hk_storage_meta_range, r) {
      if (r->meta == meta && (!ignore_provisional || !r->provisional) &&
          ranges_overlap_2d(&r->range, range))
         return true;
   }
   return false;
}

static bool
meta_ranges_cover(const struct util_dynarray *arr,
                  struct hk_storage_meta *meta,
                  const struct hk_g17p_storage_dirty_entry *range)
{
   if (!meta_ranges_overlap(arr, meta, range, false))
      return false;

   const struct hk_storage_meta_range whole = {
      .meta = meta,
      .range = *range,
   };
   struct util_dynarray rest = UTIL_DYNARRAY_INIT;
   util_dynarray_append_typed(&rest, struct hk_storage_meta_range, whole);
   util_dynarray_foreach(arr, struct hk_storage_meta_range, r) {
      if (r->meta == meta)
         meta_ranges_subtract(&rest, meta, &r->range);
   }
   const bool covered = rest.size == 0;
   util_dynarray_fini(&rest);
   return covered;
}

/* Add what `arr` does not have of `add`. Returns whether that is anything. */
static bool
meta_ranges_add(struct util_dynarray *arr,
                const struct hk_storage_meta_range *add)
{
   struct util_dynarray rest = UTIL_DYNARRAY_INIT;
   util_dynarray_append_typed(&rest, struct hk_storage_meta_range, *add);
   util_dynarray_foreach(arr, struct hk_storage_meta_range, r) {
      if (r->meta == add->meta)
         meta_ranges_subtract(&rest, add->meta, &r->range);
   }
   const bool added = rest.size != 0;
   util_dynarray_foreach(&rest, struct hk_storage_meta_range, r)
      util_dynarray_append_typed(arr, struct hk_storage_meta_range, *r);
   util_dynarray_fini(&rest);
   return added;
}

static bool
cmd_dirty_overlaps_ex(const struct hk_g17p_storage_cmd_state *st,
                      const struct hk_image *image, uint32_t base_mip,
                      uint32_t mip_count, uint32_t base_layer,
                      uint32_t layer_count, bool ignore_provisional_stale)
{
   if (!st || !image)
      return false;
   const struct hk_g17p_storage_dirty_entry query = {
      .image = (struct hk_image *)image,
      .base_mip = (uint16_t)base_mip,
      .mip_count = (uint16_t)mip_count,
      .base_layer = (uint16_t)base_layer,
      .layer_count = (uint16_t)layer_count,
   };
   util_dynarray_foreach(&st->dirty, struct hk_g17p_storage_dirty_entry, e) {
      if (entry_overlaps(e, &query))
         return true;
   }
   util_dynarray_foreach(&st->dormant_dirty, struct hk_g17p_storage_dirty_entry,
                         e) {
      if (!e->reset_only && entry_overlaps(e, &query))
         return true;
   }
   return meta_ranges_overlap(&st->stale_meta, image_meta(image), &query,
                              ignore_provisional_stale);
}

static bool
cmd_dirty_overlaps(const struct hk_g17p_storage_cmd_state *st,
                   const struct hk_image *image, uint32_t base_mip,
                   uint32_t mip_count, uint32_t base_layer,
                   uint32_t layer_count)
{
   return cmd_dirty_overlaps_ex(st, image, base_mip, mip_count, base_layer,
                                layer_count, false);
}

static bool
cmd_clean_before_storage_overlaps(const struct hk_g17p_storage_cmd_state *st,
                                  const struct hk_image *image,
                                  uint32_t base_mip, uint32_t mip_count,
                                  uint32_t base_layer, uint32_t layer_count)
{
   if (!st || !image || st->clean_before_storage.size == 0)
      return false;
   const struct hk_g17p_storage_dirty_entry query = {
      .image = (struct hk_image *)image,
      .base_mip = (uint16_t)base_mip,
      .mip_count = (uint16_t)mip_count,
      .base_layer = (uint16_t)base_layer,
      .layer_count = (uint16_t)layer_count,
   };
   util_dynarray_foreach(&st->clean_before_storage,
                         struct hk_g17p_storage_dirty_entry, e) {
      if (entry_overlaps(e, &query))
         return true;
   }
   return false;
}

static bool
dev_dormant_contains_image(const struct hk_g17p_storage_dev_state *st,
                           const struct hk_image *image)
{
   util_dynarray_foreach(&st->dormant, struct hk_g17p_storage_dirty_entry, e) {
      if (same_storage(e->image, image))
         return true;
   }
   return false;
}

static bool
dev_dormant_contains_meta(const struct hk_g17p_storage_dev_state *st,
                          const struct hk_storage_meta *meta)
{
   if (!meta)
      return false;
   util_dynarray_foreach(&st->dormant, struct hk_g17p_storage_dirty_entry, e) {
      if (image_meta(e->image) == meta)
         return true;
   }
   return false;
}

static void
dev_sync_dirty_count(struct hk_g17p_storage_dev_state *st)
{
   const uint32_t n = (uint32_t)util_dynarray_num_elements(
      &st->dirty, struct hk_g17p_storage_dirty_entry);
   p_atomic_set(&st->dirty_count, n);
}

static void
dev_sync_dormant_count(struct hk_g17p_storage_dev_state *st)
{
   const uint32_t n = (uint32_t)util_dynarray_num_elements(
      &st->dormant, struct hk_g17p_storage_dirty_entry);
   p_atomic_set(&st->dormant_count, n);
}

static void
dev_sync_inflight_count(struct hk_g17p_storage_dev_state *st)
{
   const uint32_t n = (uint32_t)util_dynarray_num_elements(
      &st->inflight, struct hk_g17p_storage_inflight);
   p_atomic_set(&st->inflight_count, n);
}

static bool
dev_dirty_contains_image(const struct hk_g17p_storage_dev_state *st,
                         const struct hk_image *image)
{
   util_dynarray_foreach(&st->dirty, struct hk_g17p_storage_dirty_entry, e) {
      if (same_storage(e->image, image))
         return true;
   }
   return false;
}

static bool
dev_dirty_contains_meta(const struct hk_g17p_storage_dev_state *st,
                        const struct hk_storage_meta *meta)
{
   if (!meta)
      return false;
   util_dynarray_foreach(&st->dirty, struct hk_g17p_storage_dirty_entry, e) {
      if (image_meta(e->image) == meta)
         return true;
   }
   return false;
}

static bool
dev_inflight_has_active_meta(const struct hk_g17p_storage_dev_state *st,
                             const struct hk_storage_meta *meta)
{
   if (!meta)
      return false;
   util_dynarray_foreach(&st->inflight, struct hk_g17p_storage_inflight, e) {
      if (e->forgotten || e->point == 0)
         continue;
      if (image_meta(e->image) != meta)
         continue;
      if (e->point == UINT64_MAX)
         return true;
      if (!e->queue ||
          p_atomic_read(&e->queue->drm.signalled_value) < e->point)
         return true;
   }
   return false;
}

static inline bool
meta_is_permanently_clean(const struct hk_storage_meta *meta)
{
   return meta &&
          (__atomic_load_n(&meta->compressed_cmd_count, __ATOMIC_ACQUIRE) &
           HK_STORAGE_META_PERMANENTLY_CLEAN_BIT) != 0;
}

bool
hk_storage_meta_is_permanently_clean(const struct hk_image *image)
{
   if (!image || !image->g17p_storage_decomp)
      return false;
   return meta_is_permanently_clean(image_meta(image));
}

static bool
meta_is_clean_now_locked(const struct hk_g17p_storage_dev_state *dev_st,
                         const struct hk_storage_meta *meta)
{
   if (!meta || !meta_all_comp_mips_uncomp(meta) ||
       dev_dirty_contains_meta(dev_st, meta) ||
       dev_dormant_contains_meta(dev_st, meta) ||
       dev_inflight_has_active_meta(dev_st, meta))
      return false;
   const uint32_t cnt =
      __atomic_load_n(&meta->compressed_cmd_count, __ATOMIC_SEQ_CST);
   return (cnt & ~HK_STORAGE_META_PERMANENTLY_CLEAN_BIT) == 0u;
}

static bool
meta_try_mark_permanently_clean_locked(
   const struct hk_g17p_storage_dev_state *dev_st,
   struct hk_storage_meta *meta)
{
   if (!meta)
      return false;
   if (meta_is_permanently_clean(meta))
      return true;
   if (__atomic_load_n(&meta->has_unsafe_alias, __ATOMIC_SEQ_CST) == 0 ||
       !meta_all_comp_mips_uncomp(meta) ||
       dev_dirty_contains_meta(dev_st, meta) ||
       dev_dormant_contains_meta(dev_st, meta) ||
       dev_inflight_has_active_meta(dev_st, meta))
      return false;

   uint32_t expected = 0u;
   return __atomic_compare_exchange_n(
             &meta->compressed_cmd_count, &expected,
             HK_STORAGE_META_PERMANENTLY_CLEAN_BIT, false, __ATOMIC_SEQ_CST,
             __ATOMIC_ACQUIRE) ||
          (expected & HK_STORAGE_META_PERMANENTLY_CLEAN_BIT) != 0;
}

/* Move the entries of images that lost their memory to `keep_image` from `arr`
 * to `evicted`. A metadata reset owed to detached metadata stays: it is still
 * owed, and does not touch that memory. */
static void
dynarray_take_aliased(struct util_dynarray *arr, uint64_t va_lo, uint64_t va_hi,
                      const struct hk_image *keep_image,
                      struct util_dynarray *evicted)
{
   struct hk_g17p_storage_dirty_entry *items = arr->data;
   const size_t count =
      util_dynarray_num_elements(arr, struct hk_g17p_storage_dirty_entry);
   size_t out = 0;
   for (size_t i = 0; i < count; ++i) {
      const struct hk_g17p_storage_dirty_entry e = items[i];
      if (entry_is_aliased_by(&e, va_lo, va_hi, keep_image) &&
          !(e.reset_only && image_meta(e.image)))
         util_dynarray_append_typed(evicted, struct hk_g17p_storage_dirty_entry,
                                    e);
      else
         items[out++] = e;
   }
   arr->size = out * sizeof(struct hk_g17p_storage_dirty_entry);
}

/* Resets owed to detached metadata whose tiles an alias took over. */
struct dev_late_resets {
   struct util_dynarray dirty;   /* struct hk_g17p_storage_dirty_entry */
   struct util_dynarray dormant; /* struct hk_g17p_storage_dirty_entry */
};

/* `keep_image`, activated by submit `submit_id` of `queue`, ended the contents
 * of every image it overlaps. Forget their compressed tiles: decompressing them
 * later would overwrite `keep_image`.
 *
 * Detached metadata still describes those tiles, though, and a storage store
 * may come next, so its owner is owed a reset. That must follow the last read
 * of the old contents, which can be in this very submit. Hence `late`, for the
 * caller to add once the entries that run ahead of the command buffer are
 * picked, and the producer, which orders the reset after this submit. */
static uint32_t
dev_evict_alias_va(struct hk_g17p_storage_dev_state *dev_st,
                   struct hk_queue *queue, uint64_t submit_id, uint64_t va_lo,
                   uint64_t va_hi, const struct hk_image *keep_image,
                   struct dev_late_resets *late)
{
   if (va_lo >= va_hi)
      return 0;

   uint32_t evicted = 0;
   struct util_dynarray taken = UTIL_DYNARRAY_INIT;

   for (unsigned dormant = 0; dormant < 2; ++dormant) {
      util_dynarray_clear(&taken);
      dynarray_take_aliased(dormant ? &dev_st->dormant : &dev_st->dirty, va_lo,
                            va_hi, keep_image, &taken);

      util_dynarray_foreach(&taken, struct hk_g17p_storage_dirty_entry, e) {
         evicted++;
         if (!e->image)
            continue;

         if (dormant) {
            if (!dev_dormant_contains_image(dev_st, e->image))
               __atomic_store_n(&e->image->g17p_storage_ever_compressed, 0u,
                                __ATOMIC_RELEASE);
         } else if (!dev_dirty_contains_image(dev_st, e->image)) {
            p_atomic_set(&e->image->g17p_storage_dev_dirty, 0);
         }

         struct hk_storage_meta *meta = image_meta(e->image);
         if (!meta) {
            image_clear_uncomp_all(e->image);
            continue;
         }

         struct hk_g17p_storage_dirty_entry reset = *e;
         reset.reset_only = true;
         reset.layout_hidden = false;
         reset.covered_by_intra_cb = false;
         reset.producer_queue = queue;
         reset.producer_point = queue ? UINT64_MAX : 0;
         reset.producer_submit_id = submit_id;
         const bool to_dormant =
            dormant ||
            __atomic_load_n(&meta->has_own_storage_view, __ATOMIC_SEQ_CST) ==
               0u;
         util_dynarray_append_typed(to_dormant ? &late->dormant : &late->dirty,
                                    struct hk_g17p_storage_dirty_entry, reset);
      }
   }

   util_dynarray_fini(&taken);
   return evicted;
}

static void
dev_add_late_resets(struct hk_g17p_storage_dev_state *dev_st,
                    struct dev_late_resets *late)
{
   util_dynarray_foreach(&late->dirty, struct hk_g17p_storage_dirty_entry, e) {
      dynarray_add_entry(&dev_st->dirty, e);
      p_atomic_set(&e->image->g17p_storage_dev_dirty, 1);
   }
   util_dynarray_foreach(&late->dormant, struct hk_g17p_storage_dirty_entry,
                         e) {
      dynarray_add_entry(&dev_st->dormant, e);
      __atomic_store_n(&e->image->g17p_storage_ever_compressed, 1u,
                       __ATOMIC_SEQ_CST);
   }
   util_dynarray_clear(&late->dirty);
   util_dynarray_clear(&late->dormant);
}

/* The metadata of `cl` is uncompressed now. */
static void
dev_apply_clean(struct hk_g17p_storage_dev_state *dev_st,
                const struct hk_g17p_storage_dirty_entry *cl)
{
   dynarray_remove_range(&dev_st->dirty, cl, false);
   dynarray_remove_range(&dev_st->dormant, cl, false);
   if (!cl->image)
      return;

   image_set_uncomp_mips(cl->image, cl->base_mip, cl->mip_count, cl->base_layer,
                         cl->layer_count);
   if (!dev_dirty_contains_image(dev_st, cl->image))
      p_atomic_set(&cl->image->g17p_storage_dev_dirty, 0);
   if (!dev_dormant_contains_image(dev_st, cl->image))
      __atomic_store_n(&cl->image->g17p_storage_ever_compressed, 0u,
                       __ATOMIC_RELEASE);
}

void
hk_g17p_storage_stats_log(const struct hk_device *dev, const char *reason)
{
   if (!dev || !dev->g17p_storage_decomp.stats_enabled)
      return;

   const struct hk_g17p_storage_stats *s = &dev->g17p_storage_decomp.stats;
   mesa_logi(
      "hk: g17p_storage_rt_compress [%s]: admitted=%" PRIu64
      " storage_views=%" PRIu64 " demoted=%" PRIu64 " promoted=%" PRIu64
      " zero_overhead_renders=%" PRIu64 " decompresses=%" PRIu64
      " resets=%" PRIu64 " skipped_srv=%" PRIu64 " submit_prepends=%" PRIu64
      " alias_evicts=%" PRIu64 " submits=%" PRIu64,
      reason ? reason : "stats",
      p_atomic_read_relaxed(&s->admitted),
      p_atomic_read_relaxed(&s->storage_views),
      p_atomic_read_relaxed(&s->demoted),
      p_atomic_read_relaxed(&s->promoted),
      p_atomic_read_relaxed(&s->zero_overhead_renders),
      p_atomic_read_relaxed(&s->decompresses),
      p_atomic_read_relaxed(&s->resets),
      p_atomic_read_relaxed(&s->skipped_srv),
      p_atomic_read_relaxed(&s->submit_prepends),
      p_atomic_read_relaxed(&s->alias_evicts),
      p_atomic_read_relaxed(&s->submits));
}

static void
dev_clear_sync_signals(struct hk_g17p_storage_dev_state *st)
{
   util_dynarray_foreach(&st->sync_signals, struct hk_g17p_storage_sync_signal,
                         sig) {
      util_dynarray_fini(&sig->clocks);
   }
   util_dynarray_clear(&st->sync_signals);
}

void
hk_g17p_storage_decomp_device_init(struct hk_device *dev, enum agx_chip chip)
{
   struct hk_g17p_storage_dev_state *st = &dev->g17p_storage_decomp;
   memset(st, 0, sizeof(*st));
   simple_mtx_init(&st->lock, mtx_plain);
   st->dirty = UTIL_DYNARRAY_INIT;
   st->dormant = UTIL_DYNARRAY_INIT;
   st->inflight = UTIL_DYNARRAY_INIT;
   st->sync_signals = UTIL_DYNARRAY_INIT;
   st->demote_threshold = 2;
   st->stats_enabled = (dev->dev.debug & AGX_DBG_PERF) != 0;
   st->enabled = agx_chip_native_agx3(chip);
   st->initialized = true;
}

void
hk_g17p_storage_decomp_device_finish(struct hk_device *dev)
{
   struct hk_g17p_storage_dev_state *st = &dev->g17p_storage_decomp;
   if (!st->initialized)
      return;

   hk_g17p_storage_stats_log(dev, "destroy");

   simple_mtx_lock(&st->lock);
   util_dynarray_fini(&st->dirty);
   util_dynarray_fini(&st->dormant);
   util_dynarray_fini(&st->inflight);
   dev_clear_sync_signals(st);
   util_dynarray_fini(&st->sync_signals);
   p_atomic_set(&st->dirty_count, 0);
   p_atomic_set(&st->dormant_count, 0);
   p_atomic_set(&st->inflight_count, 0);
   simple_mtx_unlock(&st->lock);

   simple_mtx_destroy(&st->lock);
   st->initialized = false;
}

static void
wait_and_prune_inflight(struct hk_device *dev, struct hk_image *image,
                        struct hk_device_memory *mem)
{
   struct hk_g17p_storage_dev_state *st = &dev->g17p_storage_decomp;

   for (;;) {
      struct hk_queue *wait_queue = NULL;
      uint64_t wait_point = 0;
      bool pending_submit = false;

      simple_mtx_lock(&st->lock);
      const bool device_lost = vk_device_is_lost_no_report(&dev->vk);
      struct hk_g17p_storage_inflight *items = st->inflight.data;
      const size_t count =
         util_dynarray_num_elements(&st->inflight,
                                    struct hk_g17p_storage_inflight);
      size_t out = 0;

      for (size_t i = 0; i < count; ++i) {
         const struct hk_g17p_storage_inflight e = items[i];
         const bool done =
            e.point == 0 ||
            (e.point != UINT64_MAX && e.queue &&
             p_atomic_read(&e.queue->drm.signalled_value) >= e.point);
         if (done)
            continue;

         const bool matches =
            (image && e.image == image) || (mem && e.mem == mem);
         if (matches) {
            if (device_lost)
               continue;
            if (e.point == UINT64_MAX) {
               pending_submit = true;
               items[out++] = e;
               continue;
            }
            if (!e.queue || !e.queue->drm.syncobj)
               continue;
            if (!wait_queue) {
               wait_queue = e.queue;
               wait_point = e.point;
            }
         }
         items[out++] = e;
      }
      st->inflight.size = out * sizeof(struct hk_g17p_storage_inflight);
      dev_sync_inflight_count(st);
      simple_mtx_unlock(&st->lock);

      if (device_lost)
         break;

      if (wait_queue && wait_queue->drm.syncobj && wait_point) {
         int ret;
         do {
            ret = drmSyncobjTimelineWait(
               dev->dev.fd, &wait_queue->drm.syncobj, &wait_point, 1,
               INT64_MAX, DRM_SYNCOBJ_WAIT_FLAGS_WAIT_FOR_SUBMIT, NULL);
         } while (ret == -EINTR);
         if (!ret) {
            hk_queue_note_signalled(wait_queue, wait_point);
            continue;
         }
         break;
      }

      if (pending_submit) {
         sched_yield();
         continue;
      }
      break;
   }
}

struct hk_storage_meta *
hk_storage_meta_create(struct hk_device *dev, struct agx_bo *bo,
                       uint64_t addr)
{
   struct hk_storage_meta *meta =
      vk_zalloc(&dev->vk.alloc, sizeof(*meta), 8,
                VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!meta)
      return NULL;

   meta->refcount = 1;
   meta->dev = dev;
   meta->bo = bo;
   meta->addr = addr;
   return meta;
}

void
hk_storage_meta_unref(struct hk_storage_meta *meta)
{
   if (!meta || !p_atomic_dec_zero(&meta->refcount))
      return;

   struct hk_device *dev = meta->dev;
   if (meta->bo)
      agx_bo_unreference(&dev->dev, meta->bo);
   vk_free(&dev->vk.alloc, meta);
}

/* Point the layout of a newly bound image at its detached metadata. */
static void
image_attach_meta_locked(struct hk_image *image)
{
   struct hk_storage_meta *meta = image_meta(image);
   if (!meta)
      return;
   struct ail_layout *layout = &image->planes[0].layout;
   const uint64_t base = hk_image_base_address(image, 0);

   layout->metadata_offset_B = meta->addr - base;
   if (!meta->image) {
      meta->image = image;
      meta->image_type = image->vk.image_type;
      meta->layout = *layout;
      meta->base_addr = base;
      meta->mip_levels = (uint16_t)image->vk.mip_levels;
      meta->array_layers = (uint16_t)image->vk.array_layers;
   }
}

/* Flip a detached-metadata image to a plain uncompressed image at bind time
 * (before any VkImageView or CB can exist for it). Preserves size_B and tile
 * layout so vkGetImageMemoryRequirements stays identical, and sets
 * writeable_image = true so storage PBE sidebands pack as usual. */
static void
image_flip_detached_to_uncompressed(struct hk_image *image)
{
   struct ail_layout *layout = &image->planes[0].layout;
   layout->compressed = false;
   layout->metadata_detached = false;
   layout->metadata_offset_B = 0;
   layout->compression_layer_stride_B = 0;
   layout->writeable_image = true;
   image->g17p_storage_decomp = false;
   image->storage_id = 0;
}

static bool make_dirty_entry(struct hk_image *image, uint32_t base_mip,
                             uint32_t mip_count, uint32_t base_layer,
                             uint32_t layer_count,
                             struct hk_g17p_storage_dirty_entry *out);

static void
note_storage_view_locked(struct hk_g17p_storage_dev_state *st,
                         struct hk_image *image, bool count_stat)
{
   if (!image || !image->g17p_storage_decomp)
      return;
   struct hk_storage_meta *meta = image_meta(image);
   const bool newly_own_view =
      count_stat && meta &&
      __atomic_exchange_n(&meta->has_own_storage_view, 1u, __ATOMIC_SEQ_CST) ==
         0u;
   if (__atomic_load_n(&image->g17p_storage_view_created,
                       __ATOMIC_RELAXED) == 2u &&
       !newly_own_view)
      return;

   /* Dekker store (B1): publish storage_view_created != 0 BEFORE checking
    * ever_compressed / dormant entries (B2), paired with SEQ_CST store-load
    * in submit_prepare so neither ordering can miss dirtying this image. */
   __atomic_store_n(&image->g17p_storage_view_created, 1u, __ATOMIC_SEQ_CST);
   __atomic_add_fetch(&st->storage_view_gen, 1u, __ATOMIC_SEQ_CST);
   if (count_stat)
      p_atomic_inc(&st->stats.storage_views);

   const bool ever_comp =
      __atomic_load_n(&image->g17p_storage_ever_compressed,
                      __ATOMIC_SEQ_CST) != 0;
   const bool demoted =
      __atomic_load_n(image_demoted(image), __ATOMIC_ACQUIRE) != 0;
   const bool has_own_view =
      !meta ||
      __atomic_load_n(&meta->has_own_storage_view, __ATOMIC_SEQ_CST) != 0u;

   bool promoted = false;
   if (st->dormant.size != 0) {
      struct hk_g17p_storage_dirty_entry *items = st->dormant.data;
      const size_t count =
         util_dynarray_num_elements(&st->dormant,
                                    struct hk_g17p_storage_dirty_entry);
      size_t out = 0;
      for (size_t i = 0; i < count; ++i) {
         if (same_storage(items[i].image, image)) {
            if (items[i].reset_only && !has_own_view) {
               items[out++] = items[i];
               continue;
            }
            const bool skip_reset =
               items[i].reset_only &&
               image_range_meta_uncomp_safe(image, items[i].base_mip,
                                            items[i].mip_count,
                                            items[i].base_layer,
                                            items[i].layer_count);
            if (!skip_reset) {
               dynarray_add_entry(&st->dirty, &items[i]);
               promoted = true;
            }
         } else {
            items[out++] = items[i];
         }
      }
      st->dormant.size = out * sizeof(struct hk_g17p_storage_dirty_entry);
   }

   /* ever_compressed can outlive the entries when a consistent alias had them
    * dropped. An image with detached metadata may have lost its memory since,
    * so decompress no more than its entries say. */
   if (ever_comp && !promoted && !image_meta(image) &&
       (!demoted || __atomic_load_n(&image->g17p_storage_has_va_alias,
                                    __ATOMIC_ACQUIRE))) {
      struct hk_g17p_storage_dirty_entry full;
      if (make_dirty_entry(image, 0, image->vk.mip_levels, 0,
                           image->vk.array_layers, &full)) {
         dynarray_add_entry(&st->dirty, &full);
         promoted = true;
      }
   }

   if (promoted) {
      p_atomic_set(&image->g17p_storage_dev_dirty, 1);
      dev_sync_dirty_count(st);
   }
   dev_sync_dormant_count(st);

   __atomic_store_n(&image->g17p_storage_view_created, 2u, __ATOMIC_RELEASE);
}

/* The live binds of other images that share a byte with `bind`. The interval
 * only selects candidates (hk_va_bind_units()). */
#define foreach_overlapping_bind(other, bind)                                  \
   uinterval_tree_foreach(struct hk_storage_mem_bind, other,              \
                          (bind)->node.interval,                               \
                          &(bind)->mem->storage_binds, node)              \
      if ((other)->image != (bind)->image && (other)->lo < (bind)->hi &&       \
          (bind)->lo < (other)->hi)

/* Vulkan's consistent aliases: created alike with ALIAS_BIT and bound to the
 * same bytes, so each reads what the other wrote and shares its layout. Any
 * other overlap leaves the second image undefined once the first is written. */
static bool
binds_are_consistent_aliases(const struct hk_image *a, uint64_t a_lo,
                             uint64_t a_hi, const struct hk_image *b,
                             uint64_t b_lo, uint64_t b_hi)
{
   if (a_lo != b_lo || a_hi != b_hi || !a->g17p_storage_decomp ||
       !b->g17p_storage_decomp)
      return false;

   const struct vk_image *x = &a->vk;
   const struct vk_image *y = &b->vk;
   return (x->create_flags & VK_IMAGE_CREATE_ALIAS_BIT) &&
          x->create_flags == y->create_flags &&
          a->planes[0].layout.compressed == b->planes[0].layout.compressed &&
          a->planes[0].layout.metadata_detached ==
             b->planes[0].layout.metadata_detached &&
          x->image_type == y->image_type && x->usage == y->usage &&
          x->format == y->format && x->tiling == y->tiling &&
          x->samples == y->samples && x->extent.width == y->extent.width &&
          x->extent.height == y->extent.height &&
          x->extent.depth == y->extent.depth &&
          x->mip_levels == y->mip_levels && x->array_layers == y->array_layers;
}

/* A live image that keeps using `image`'s storage once `image` is destroyed. */
static struct hk_image *
find_consistent_alias_locked(const struct hk_image *image)
{
   for (unsigned i = 0; i < ARRAY_SIZE(image->storage_binds); ++i) {
      const struct hk_storage_mem_bind *b = &image->storage_binds[i];
      if (!b->mem)
         continue;
      foreach_overlapping_bind(other, b) {
         if (same_storage(other->image, image))
            return other->image;
      }
   }
   return NULL;
}

static void
remove_mem_bind_locked(struct hk_storage_mem_bind *b)
{
   struct hk_storage_meta *meta = image_meta(b->image);
   if (meta && meta->image == b->image)
      meta->image = NULL;

   uinterval_tree_remove(&b->mem->storage_binds, &b->node);
   b->mem = NULL;
   assert(p_atomic_read(&b->image->g17p_storage_mem_bind_count) > 0);
   p_atomic_dec(&b->image->g17p_storage_mem_bind_count);
}

static void
meta_mark_unsafe_alias(struct hk_g17p_storage_dev_state *st,
                       struct hk_storage_meta *meta)
{
   if (!meta)
      return;
   __atomic_store_n(&meta->has_unsafe_alias, 1u, __ATOMIC_SEQ_CST);
   if (__atomic_exchange_n(&meta->demoted, 1u, __ATOMIC_SEQ_CST) == 0u)
      p_atomic_inc(&st->stats.demoted);
}

void
hk_g17p_storage_note_storage_view(struct hk_device *dev, struct hk_image *image)
{
   if (!dev || !image)
      return;

   if (!image->g17p_storage_decomp &&
       p_atomic_read(&image->g17p_storage_mem_bind_count) == 0)
      return;

   struct hk_g17p_storage_dev_state *st = &dev->g17p_storage_decomp;
   if (!st->initialized || !st->enabled)
      return;

   /* view_created alone does not say that the overlapping images below were
    * activated: an alias's view may have set it. */
   if (likely(__atomic_load_n(&image->storage_app_view,
                              __ATOMIC_ACQUIRE) != 0 &&
              (!image->g17p_storage_decomp ||
               __atomic_load_n(&image->g17p_storage_view_created,
                               __ATOMIC_ACQUIRE) == 2u)))
      return;

   simple_mtx_lock(&st->lock);
   note_storage_view_locked(st, image, true);

   /* A store through this view reaches every image that overlaps it. End the
    * dormancy of each, so its compressed tiles are decompressed before such a
    * store instead of over it. */
   for (unsigned i = 0; i < ARRAY_SIZE(image->storage_binds); ++i) {
      const struct hk_storage_mem_bind *b = &image->storage_binds[i];
      if (!b->mem)
         continue;
      foreach_overlapping_bind(other, b)
         note_storage_view_locked(st, other->image, false);
   }

   __atomic_store_n(&image->storage_app_view, 1u, __ATOMIC_RELEASE);
   simple_mtx_unlock(&st->lock);
}

/* Complete plane bind registration under st->lock.
 * If `new_meta` is non-NULL, ownership transfers here (either installed on
 * `image` in Case C or returned via `*drop_meta_out` to be unreffed after
 * releasing st->lock). */
static void
bind_plane_finish_locked(struct hk_g17p_storage_dev_state *st,
                         struct hk_device_memory *mem, struct hk_image *image,
                         uint64_t lo, uint64_t hi, bool detached_plane0,
                         struct hk_storage_meta *new_meta,
                         struct hk_storage_meta **drop_meta_out)
{
   struct hk_storage_mem_bind *b = NULL;
   for (unsigned i = 0; i < ARRAY_SIZE(image->storage_binds); ++i) {
      if (image->storage_binds[i].mem == mem &&
          image->storage_binds[i].lo == lo &&
          image->storage_binds[i].hi == hi) {
         *drop_meta_out = new_meta;
         return;
      }
      if (!b && !image->storage_binds[i].mem)
         b = &image->storage_binds[i];
   }
   assert(b);
   if (!b) {
      *drop_meta_out = new_meta;
      return;
   }

   *b = (struct hk_storage_mem_bind){
      .node.interval = hk_va_bind_units(lo, hi),
      .mem = mem,
      .image = image,
      .lo = lo,
      .hi = hi,
   };

   uint64_t consistent_id = 0;
   struct hk_storage_meta *shared_meta = NULL;
   foreach_overlapping_bind(other, b) {
      if (binds_are_consistent_aliases(image, lo, hi, other->image, other->lo,
                                       other->hi)) {
         consistent_id = other->image->storage_id;
         shared_meta = image_meta(other->image);
      }
   }

   const bool may_alias_buf = hk_g17p_storage_image_may_alias_buffer(image);
   const bool unsafe_alias =
      may_alias_buf || hk_device_memory_is_host_visible(mem);
   const bool self_app_view =
      __atomic_load_n(&image->storage_app_view, __ATOMIC_ACQUIRE) != 0;
   struct hk_storage_meta *drop_meta = new_meta;

   if (detached_plane0) {
      if (consistent_id != 0) {
         /* Case A: consistent alias shares existing storage ID & metadata. */
         image->storage_id = consistent_id;
         if (shared_meta) {
            struct hk_storage_meta *prev_meta = image_meta(image);
            p_atomic_inc(&shared_meta->refcount);
            __atomic_store_n(&image->storage_meta, shared_meta,
                             __ATOMIC_SEQ_CST);
            image_attach_meta_locked(image);
            if (self_app_view) {
               __atomic_store_n(&shared_meta->has_own_storage_view, 1u,
                                __ATOMIC_SEQ_CST);
            }
            if (hk_g17p_storage_image_may_alias_buffer(image) ||
                hk_device_memory_is_host_visible(mem)) {
               meta_mark_unsafe_alias(st, shared_meta);
               note_storage_view_locked(st, image, false);
            }
            if (prev_meta && prev_meta != shared_meta) {
               if (!drop_meta)
                  drop_meta = prev_meta;
               else
                  /* Only one of new_meta / prev_meta can be non-NULL. */
                  UNREACHABLE("both prev_meta and new_meta populated");
            }
         }
      } else if (unsafe_alias || (!new_meta && image_meta(image) == NULL)) {
         /* Case B: unsafe alias (buffer/external/sparse/host-visible) or bind
          * without detached metadata -> flip newly bound image directly to
          * plain uncompressed (zero metadata BO, zero resets ever). */
         struct hk_storage_meta *prev_meta = image_meta(image);
         if (prev_meta) {
            __atomic_store_n(&image->storage_meta, NULL, __ATOMIC_RELEASE);
            if (!drop_meta)
               drop_meta = prev_meta;
            else
               UNREACHABLE("both prev_meta and new_meta populated");
         }
         image_flip_detached_to_uncompressed(image);
      } else {
         /* Case C: standalone or private DEVICE_LOCAL image-only placed-heap
          * alias keeps full Gen9 compression with its own detached metadata. */
         image->storage_id = ++st->next_storage_id;
         if (new_meta) {
            __atomic_store_n(&image->storage_meta, new_meta,
                             __ATOMIC_SEQ_CST);
            drop_meta = NULL;
         }
         struct hk_storage_meta *cur_meta = image_meta(image);
         if (cur_meta) {
            image_attach_meta_locked(image);
            if (self_app_view) {
               __atomic_store_n(&cur_meta->has_own_storage_view, 1u,
                                __ATOMIC_SEQ_CST);
            }
            /* Dekker re-check paired with hk_sync_note_buffer_va_bind()
             * (SEQ_CST store of has_buf_va_alias + load of storage_meta):
             * if a concurrent buffer bind raced after our SEQ_CST store of
             * storage_meta, demote & lock this meta now. */
            if (hk_g17p_storage_image_may_alias_buffer(image) ||
                hk_device_memory_is_host_visible(mem)) {
               meta_mark_unsafe_alias(st, cur_meta);
               note_storage_view_locked(st, image, false);
            }
         }
      }
   } else if (image->g17p_storage_decomp) {
      image->storage_id =
         consistent_id ? consistent_id : ++st->next_storage_id;
   }

   struct hk_storage_meta *const self_meta = image_meta(image);
   const bool self_meta_live =
      self_meta != NULL && !meta_is_permanently_clean(self_meta);
   const bool self_live_storage =
      image->g17p_storage_decomp && (!self_meta || self_meta_live);
   const bool mem_external_or_sparse =
      mem->alias_import || mem->alias_fd || mem->vk.export_handle_types != 0 ||
      p_atomic_read(&mem->storage_sparse_alias) != 0;
   bool promote_self = false;
   bool any_overlap = false;

   if (mem_external_or_sparse) {
      __atomic_store_n(&image->g17p_storage_overlaps_storage, 1u,
                       __ATOMIC_RELEASE);
   }

   foreach_overlapping_bind(other, b) {
      any_overlap = true;
      __atomic_store_n(&image->g17p_storage_has_va_alias, 1u, __ATOMIC_RELEASE);
      __atomic_store_n(&other->image->g17p_storage_has_va_alias, 1u,
                       __ATOMIC_RELEASE);

      const bool consistent = same_storage(image, other->image);
      if (consistent) {
         if (__atomic_load_n(&other->image->g17p_storage_view_created,
                             __ATOMIC_ACQUIRE) != 0)
            promote_self = true;
         if (self_meta &&
             __atomic_load_n(&other->image->storage_app_view,
                             __ATOMIC_ACQUIRE) != 0)
            __atomic_store_n(&self_meta->has_own_storage_view, 1u,
                             __ATOMIC_SEQ_CST);
      } else {
         struct hk_storage_meta *other_meta = image_meta(other->image);
         if (other_meta) {
            __atomic_store_n(&other_meta->has_non_consistent_image_alias, 1u,
                             __ATOMIC_RELEASE);
            if (unsafe_alias) {
               meta_mark_unsafe_alias(st, other_meta);
               note_storage_view_locked(st, other->image, false);
            }
         } else {
            image_clear_uncomp_all(other->image);
            note_storage_view_locked(st, other->image, false);
         }

         if (self_meta) {
            __atomic_store_n(&self_meta->has_non_consistent_image_alias, 1u,
                             __ATOMIC_RELEASE);
            if (unsafe_alias) {
               meta_mark_unsafe_alias(st, self_meta);
               promote_self = true;
            }
         } else if (image->g17p_storage_decomp) {
            image_clear_uncomp_all(image);
            promote_self = true;
         }

         const bool other_meta_live =
            other_meta != NULL &&
            !meta_try_mark_permanently_clean_locked(st, other_meta);
         const bool other_live_storage =
            other->image->g17p_storage_decomp &&
            (!other_meta || other_meta_live);
         if (other_live_storage) {
            __atomic_store_n(&image->g17p_storage_overlaps_storage, 1u,
                             __ATOMIC_RELEASE);
         }
         if (other_meta_live) {
            __atomic_store_n(&image->g17p_storage_overlaps_meta, 1u,
                             __ATOMIC_RELEASE);
         }
         if (self_live_storage) {
            __atomic_store_n(&other->image->g17p_storage_overlaps_storage, 1u,
                             __ATOMIC_RELEASE);
         }
         if (self_meta_live) {
            __atomic_store_n(&other->image->g17p_storage_overlaps_meta, 1u,
                             __ATOMIC_RELEASE);
         }
      }

      if (self_app_view)
         note_storage_view_locked(st, other->image, false);
      if (__atomic_load_n(&other->image->storage_app_view,
                          __ATOMIC_ACQUIRE) != 0)
         promote_self = true;
   }

   if (!any_overlap && !image_meta(image) && image->g17p_storage_decomp &&
       (mem->alias_import || mem->alias_fd ||
        mem->vk.export_handle_types != 0)) {
      __atomic_store_n(&image->g17p_storage_has_va_alias, 1u, __ATOMIC_RELEASE);
      image_clear_uncomp_all(image);
      promote_self = true;
   }

   if (promote_self)
      note_storage_view_locked(st, image, false);

   uinterval_tree_insert(&mem->storage_binds, &b->node);
   p_atomic_inc(&image->g17p_storage_mem_bind_count);
   *drop_meta_out = drop_meta;
}

VkResult
hk_storage_bind_image(struct hk_device *dev, struct hk_device_memory *mem,
                      struct hk_image *image)
{
   if (!dev || !mem || !image)
      return VK_SUCCESS;

   struct hk_g17p_storage_dev_state *st = &dev->g17p_storage_decomp;
   if (!st->initialized || !st->enabled)
      return VK_SUCCESS;

   for (unsigned plane = 0; plane < image->plane_count; ++plane) {
      const struct hk_image_plane *p = &image->planes[plane];
      if (p->mem != mem || !p->layout.size_B)
         continue;

      const uint64_t lo = p->bo_offset_B;
      const uint64_t hi = lo + p->layout.size_B;
      if (lo >= hi)
         continue;

      const bool detached_plane0 = plane == 0 && p->layout.metadata_detached;
      if (!detached_plane0) {
         hk_g17p_storage_note_image_bind(dev, mem, image, lo, hi);
         continue;
      }

      /* Fast peek under st->lock: Case A (consistent alias) and Case B (unsafe
       * buffer/external/sparse/host-visible alias) need ZERO metadata BO
       * allocation. Private DEVICE_LOCAL image-only placed-heap overlaps take
       * Case C and allocate their own private detached metadata BO. */
      const struct uinterval units = hk_va_bind_units(lo, hi);
      bool need_alloc = false;
      struct hk_storage_meta *drop_meta = NULL;

      simple_mtx_lock(&st->lock);
      bool already_bound = false;
      for (unsigned i = 0; i < ARRAY_SIZE(image->storage_binds); ++i) {
         if (image->storage_binds[i].mem == mem &&
             image->storage_binds[i].lo == lo &&
             image->storage_binds[i].hi == hi) {
            already_bound = true;
            break;
         }
      }
      if (already_bound) {
         simple_mtx_unlock(&st->lock);
         continue;
      }
      bool has_consistent = false;
      uinterval_tree_foreach(struct hk_storage_mem_bind, other, units,
                             &mem->storage_binds, node) {
         if (other->image != image && other->lo < hi && lo < other->hi &&
             binds_are_consistent_aliases(image, lo, hi, other->image,
                                          other->lo, other->hi)) {
            has_consistent = true;
            break;
         }
      }
      const bool unsafe_alias =
         hk_g17p_storage_image_may_alias_buffer(image) ||
         hk_device_memory_is_host_visible(mem);
      if (has_consistent || unsafe_alias || image_meta(image) != NULL) {
         bind_plane_finish_locked(st, mem, image, lo, hi, true, NULL,
                                  &drop_meta);
      } else {
         need_alloc = true;
      }
      simple_mtx_unlock(&st->lock);
      hk_storage_meta_unref(drop_meta);

      if (!need_alloc)
         continue;

      /* Case C: allocate detached metadata BO outside st->lock, then re-lock
       * and re-scan in case a concurrent bind overlapped [lo, hi). */
      const struct ail_layout *layout = &image->planes[0].layout;
      const uint64_t meta_size_B =
         (uint64_t)layout->compression_layer_stride_B * layout->depth_px;
      struct agx_bo *bo = agx_bo_create(
         &dev->dev, meta_size_B, AIL_PAGESIZE,
         mem->bo ? (mem->bo->flags & AGX_BO_GPU_CACHED) : 0, "Image metadata");
      if (!bo)
         return vk_errorf(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                          "compression metadata allocation failed");

      struct hk_storage_meta *alloc_meta =
         hk_storage_meta_create(dev, bo, bo->va->addr);
      if (!alloc_meta) {
         agx_bo_unreference(&dev->dev, bo);
         return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
      }

      drop_meta = NULL;
      simple_mtx_lock(&st->lock);
      bind_plane_finish_locked(st, mem, image, lo, hi, true, alloc_meta,
                               &drop_meta);
      simple_mtx_unlock(&st->lock);
      hk_storage_meta_unref(drop_meta);
   }

   return VK_SUCCESS;
}

void
hk_g17p_storage_note_image_bind(struct hk_device *dev,
                                struct hk_device_memory *mem,
                                struct hk_image *image, uint64_t lo,
                                uint64_t hi)
{
   if (!dev || !mem || !image || lo >= hi)
      return;

   struct hk_g17p_storage_dev_state *st = &dev->g17p_storage_decomp;
   if (!st->initialized || !st->enabled)
      return;

   const bool detached_plane0 =
      image->planes[0].layout.metadata_detached &&
      p_atomic_read(&image->g17p_storage_mem_bind_count) == 0;
   struct hk_storage_meta *drop_meta = NULL;

   simple_mtx_lock(&st->lock);
   bind_plane_finish_locked(st, mem, image, lo, hi, detached_plane0, NULL,
                            &drop_meta);
   simple_mtx_unlock(&st->lock);
   hk_storage_meta_unref(drop_meta);
}

void
hk_storage_note_sparse_bind(struct hk_device *dev,
                            struct hk_device_memory *mem)
{
   struct hk_g17p_storage_dev_state *st = &dev->g17p_storage_decomp;
   if (!mem || !st->initialized || !st->enabled ||
       p_atomic_read(&mem->storage_sparse_alias))
      return;

   p_atomic_set(&mem->storage_sparse_alias, 1);
   p_atomic_set(&st->sparse_alias, 1);

   simple_mtx_lock(&st->lock);
   rb_tree_foreach(struct hk_storage_mem_bind, other,
                   &mem->storage_binds, node.node) {
      __atomic_store_n(&other->image->g17p_storage_overlaps_storage, 1u,
                       __ATOMIC_RELEASE);
      struct hk_storage_meta *meta = image_meta(other->image);
      if (meta) {
         meta_mark_unsafe_alias(st, meta);
         note_storage_view_locked(st, other->image, false);
      } else {
         image_clear_uncomp_all(other->image);
      }
   }
   simple_mtx_unlock(&st->lock);
}

void
hk_storage_dev_note_image_write(struct hk_device *dev,
                                const struct hk_image *image)
{
   if (!dev || !image ||
       (!__atomic_load_n(&image->g17p_storage_overlaps_storage,
                         __ATOMIC_ACQUIRE) &&
        p_atomic_read(&dev->g17p_storage_decomp.sparse_alias) == 0))
      return;

   uint64_t va_lo = 0, va_hi = 0;
   hk_image_va_range(image, &va_lo, &va_hi);

   struct hk_g17p_storage_dev_state *st = &dev->g17p_storage_decomp;
   struct dev_late_resets late = {UTIL_DYNARRAY_INIT, UTIL_DYNARRAY_INIT};

   simple_mtx_lock(&st->lock);
   const uint32_t evicted =
      dev_evict_alias_va(st, NULL, 0, va_lo, va_hi, image, &late);
   if (evicted) {
      p_atomic_add(&st->stats.alias_evicts, evicted);
      dev_add_late_resets(st, &late);
      dev_sync_dirty_count(st);
      dev_sync_dormant_count(st);
   }
   simple_mtx_unlock(&st->lock);

   util_dynarray_fini(&late.dirty);
   util_dynarray_fini(&late.dormant);
}

/* Maximum average compressed render tile load/store sweeps per decompress
 * below which adaptive demotion triggers. A multi-pass render target (e.g.
 * >= 2 LOAD+STORE passes = 4 sweeps per decompress, such as HDR scene color
 * targets with 5 full-res LS:LS passes and 1 post-process decompress) saves
 * far more memory bandwidth staying compressed than the single decompress
 * costs; single-pass UAV-hot ping-pong targets (1-2 sweeps/decompress) still
 * demote at demote_threshold. */
#define HK_G17P_STORAGE_DEMOTE_MAX_SWEEPS_PER_DECOMP 4u

/* A demoted image is compressed again once its passes make this many full-mip
 * equivalent sweeps for each decompress that would take, over at least so many
 * decompresses. After a second demotion require a steeper ratio, and stop
 * re-promoting after HK_G17P_STORAGE_MAX_DEMOTE_PROMOTIONS so borderline
 * dynamic-resolution or ping-pong workloads never oscillate indefinitely. */
#define HK_G17P_STORAGE_PROMOTE_SWEEPS_PER_DECOMP       6u
#define HK_G17P_STORAGE_PROMOTE_SWEEPS_PER_DECOMP_RETRY 8u
#define HK_G17P_STORAGE_PROMOTE_MIN_DECOMPS             8u
#define HK_G17P_STORAGE_MAX_DEMOTE_PROMOTIONS           2u

/* Both counts are halved when this many decompresses are reached, and the
 * sweeps are bounded, so that how an application used an image while it loaded
 * or showed a menu does not decide for the rest of the image's life. */
#define HK_G17P_STORAGE_DECOMP_WINDOW 16u
#define HK_G17P_STORAGE_MAX_SWEEPS                                             \
   ((uint64_t)HK_G17P_STORAGE_DECOMP_WINDOW * 2 *                              \
    HK_G17P_STORAGE_DEMOTE_MAX_SWEEPS_PER_DECOMP *                             \
    HK_G17P_STORAGE_SWEEP_SCALE)

static void
update_demotion(struct hk_g17p_storage_dev_state *st, struct hk_image *image,
                uint32_t new_decomps, uint64_t new_sweeps)
{
   if (!st || !st->demote_threshold || !image || !image->g17p_storage_decomp)
      return;

   struct hk_storage_meta *meta = image_meta(image);
   uint32_t *decomps_ptr = image_decompress_count(image);
   uint64_t *sweeps_ptr = image_render_sweeps(image);
   uint32_t *demoted_ptr = image_demoted(image);
   uint32_t *demote_count_ptr = image_demote_count(image);

   const uint32_t decomps =
      __atomic_add_fetch(decomps_ptr, new_decomps, __ATOMIC_RELAXED);
   const uint64_t sweeps =
      __atomic_add_fetch(sweeps_ptr, new_sweeps, __ATOMIC_RELAXED);

   if (!__atomic_load_n(demoted_ptr, __ATOMIC_RELAXED)) {
      if (new_decomps && decomps >= st->demote_threshold &&
          sweeps < (uint64_t)decomps *
                      HK_G17P_STORAGE_DEMOTE_MAX_SWEEPS_PER_DECOMP *
                      HK_G17P_STORAGE_SWEEP_SCALE &&
          __atomic_exchange_n(demoted_ptr, 1u, __ATOMIC_RELEASE) == 0u) {
         __atomic_add_fetch(demote_count_ptr, 1u, __ATOMIC_RELAXED);
         p_atomic_inc(&st->stats.demoted);
      }
   } else if (!meta || __atomic_load_n(&meta->has_unsafe_alias,
                                       __ATOMIC_ACQUIRE) == 0u) {
      const uint32_t demote_count =
         __atomic_load_n(demote_count_ptr, __ATOMIC_RELAXED);
      if (demote_count <= HK_G17P_STORAGE_MAX_DEMOTE_PROMOTIONS) {
         const uint32_t promote_ratio =
            demote_count >= 2u
               ? HK_G17P_STORAGE_PROMOTE_SWEEPS_PER_DECOMP_RETRY
               : HK_G17P_STORAGE_PROMOTE_SWEEPS_PER_DECOMP;
         if (sweeps >=
             (uint64_t)MAX2(decomps, HK_G17P_STORAGE_PROMOTE_MIN_DECOMPS) *
                promote_ratio * HK_G17P_STORAGE_SWEEP_SCALE) {
            if (__atomic_exchange_n(demoted_ptr, 0u, __ATOMIC_RELEASE) == 1u)
               p_atomic_inc(&st->stats.promoted);
         }
      }
   }

   /* Subtract, so that a sweep another thread records meanwhile still counts. */
   uint64_t keep = MIN2(sweeps, HK_G17P_STORAGE_MAX_SWEEPS);
   if (decomps >= HK_G17P_STORAGE_DECOMP_WINDOW) {
      __atomic_sub_fetch(decomps_ptr, decomps - decomps / 2, __ATOMIC_RELAXED);
      keep /= 2;
   }
   if (keep != sweeps)
      __atomic_sub_fetch(sweeps_ptr, sweeps - keep, __ATOMIC_RELAXED);
}

static void
note_decompress_count(struct hk_g17p_storage_dev_state *st,
                      struct hk_image *image)
{
   update_demotion(st, image, 1, 0);
}

static struct hk_g17p_storage_use *
cmd_find_use(const struct hk_g17p_storage_cmd_state *st,
             const struct hk_image *image)
{
   util_dynarray_foreach(&st->uses, struct hk_g17p_storage_use, u) {
      if (same_storage(u->image, image))
         return u;
   }
   return NULL;
}

static struct hk_g17p_storage_use *
cmd_get_use(struct hk_g17p_storage_cmd_state *st, struct hk_image *image)
{
   struct hk_g17p_storage_use *u = cmd_find_use(st, image);
   if (u)
      return u;
   util_dynarray_append_typed(&st->uses, struct hk_g17p_storage_use,
                              ((struct hk_g17p_storage_use){.image = image}));
   return util_dynarray_top_ptr(&st->uses, struct hk_g17p_storage_use);
}

/* The functions below follow a demoted image through a command buffer and
 * count the decompresses it would need if it were compressed. They keep one
 * state for the whole image and count too many where that is not exact: too few
 * would promote an image that its real decompresses then demote again. */
static void
cmd_note_uncompressed_render(struct hk_g17p_storage_cmd_state *st,
                             struct hk_image *image, uint32_t layer_count,
                             uint64_t sweeps, bool hidden)
{
   struct hk_g17p_storage_use *u = cmd_get_use(st, image);
   const bool whole =
      image->vk.mip_levels == 1 && layer_count >= image->vk.array_layers;

   u->sweeps += sweeps;
   u->rendered = true;
   u->clean = false;
   u->exposed = !hidden || (u->exposed && !whole);
   st->any_use_exposed |= u->exposed;
}

static void
cmd_note_use_decompress(struct hk_g17p_storage_use *u, bool whole)
{
   u->exposures++;
   u->rendered = false;
   u->exposed = false;
   u->clean = whole;
}

static void
cmd_note_storage_shader(struct hk_g17p_storage_cmd_state *st)
{
   st->uses_storage_shader = true;

   util_dynarray_foreach(&st->exposing, struct hk_g17p_storage_dirty_entry, e)
      dynarray_add_entry(&st->exposed, e);
   util_dynarray_clear(&st->exposing);

   if (likely(!st->any_use_exposed))
      return;

   util_dynarray_foreach(&st->uses, struct hk_g17p_storage_use, u) {
      if (u->exposed)
         cmd_note_use_decompress(u, u->image->vk.mip_levels == 1 &&
                                       u->image->vk.array_layers == 1);
   }
   st->any_use_exposed = false;
}

static void
note_decompress_with_state(struct hk_g17p_storage_dev_state *st,
                           struct hk_image *image, uint32_t base_mip,
                           uint32_t mip_count, uint32_t base_layer,
                           uint32_t layer_count)
{
   if (!image || !image->g17p_storage_decomp)
      return;

   image_set_uncomp_mips(image, base_mip, mip_count, base_layer, layer_count);
   note_decompress_count(st, image);
}

void
hk_g17p_storage_note_decompress(struct hk_device *dev, struct hk_image *image,
                                uint32_t base_mip, uint32_t mip_count,
                                uint32_t base_layer, uint32_t layer_count)
{
   note_decompress_with_state(dev ? &dev->g17p_storage_decomp : NULL, image,
                              base_mip, mip_count, base_layer, layer_count);
}

static bool
cmd_note_compressed_meta(struct hk_g17p_storage_cmd_state *st,
                         struct hk_storage_meta *meta)
{
   if (!st || !meta)
      return true;
   util_dynarray_foreach(&st->compressed_metas, struct hk_storage_meta *,
                         existing) {
      if (*existing == meta) {
         __atomic_thread_fence(__ATOMIC_SEQ_CST);
         return true;
      }
   }
   uint32_t cur =
      __atomic_load_n(&meta->compressed_cmd_count, __ATOMIC_ACQUIRE);
   while (!(cur & HK_STORAGE_META_PERMANENTLY_CLEAN_BIT)) {
      if (__atomic_compare_exchange_n(&meta->compressed_cmd_count, &cur,
                                      cur + 1u, false, __ATOMIC_SEQ_CST,
                                      __ATOMIC_ACQUIRE)) {
         p_atomic_inc(&meta->refcount);
         util_dynarray_append_typed(&st->compressed_metas,
                                    struct hk_storage_meta *, meta);
         return true;
      }
   }
   return false;
}

bool
hk_storage_image_is_demoted(const struct hk_image *image)
{
   if (!image || !image->g17p_storage_decomp)
      return false;
   return __atomic_load_n(image_demoted((struct hk_image *)image),
                          __ATOMIC_ACQUIRE) != 0;
}

bool
hk_storage_cmd_allow_compressed_write(struct hk_cmd_buffer *cmd,
                                      struct hk_image *image)
{
   if (!image || !image->g17p_storage_decomp)
      return true;
   struct hk_storage_meta *meta = image_meta(image);
   if (!meta)
      return __atomic_load_n(&image->g17p_storage_demoted, __ATOMIC_ACQUIRE) ==
             0;
   if (meta_is_permanently_clean(meta) ||
       __atomic_load_n(&meta->has_unsafe_alias, __ATOMIC_ACQUIRE) != 0 ||
       __atomic_load_n(&meta->demoted, __ATOMIC_ACQUIRE) != 0)
      return false;
   if (cmd) {
      if (!cmd_note_compressed_meta(&cmd->g17p_storage, meta))
         return false;
      if (__atomic_load_n(&meta->has_unsafe_alias, __ATOMIC_SEQ_CST) != 0 ||
          __atomic_load_n(&meta->demoted, __ATOMIC_SEQ_CST) != 0)
         return false;
   }
   return true;
}

bool
hk_g17p_storage_can_write_uncompressed(const struct hk_cmd_buffer *cmd,
                                       const struct hk_image *image,
                                       uint32_t base_mip, uint32_t mip_count,
                                       uint32_t base_layer,
                                       uint32_t layer_count)
{
   if (!image || !image->g17p_storage_decomp)
      return false;

   struct hk_storage_meta *meta = image_meta(image);
   if (!meta) {
      if (__atomic_load_n(&image->g17p_storage_has_va_alias, __ATOMIC_ACQUIRE))
         return false;
      if (!__atomic_load_n(&image->g17p_storage_demoted, __ATOMIC_ACQUIRE)) {
         const struct hk_g17p_storage_use *u =
            cmd ? cmd_find_use(&cmd->g17p_storage, image) : NULL;
         if (!u || !u->sweeps)
            return false;
      }
      if (cmd && cmd_dirty_overlaps(&cmd->g17p_storage, image, base_mip,
                                    mip_count, base_layer, layer_count))
         return false;

      const bool cmd_clean =
         cmd && hk_g17p_storage_cmd_is_clean(&cmd->g17p_storage, image,
                                             base_mip, mip_count, base_layer,
                                             layer_count);
      if (!cmd_clean &&
          ((cmd && cmd_clean_before_storage_overlaps(&cmd->g17p_storage, image,
                                                     base_mip, mip_count,
                                                     base_layer,
                                                     layer_count)) ||
           !image_range_meta_uncomp_safe(image, base_mip, mip_count, base_layer,
                                         layer_count)))
         return false;

      return true;
   }

   if (meta_is_permanently_clean(meta))
      return true;

   const bool alias_demoted =
      __atomic_load_n(&meta->has_unsafe_alias, __ATOMIC_ACQUIRE) != 0;
   bool want_uncomp =
      alias_demoted || __atomic_load_n(&meta->demoted, __ATOMIC_ACQUIRE) != 0;
   if (!want_uncomp && cmd) {
      const struct hk_g17p_storage_use *u =
         cmd_find_use(&cmd->g17p_storage, image);
      if (u && u->sweeps)
         want_uncomp = true;
   }
   if (!want_uncomp)
      return false;

   if (cmd && cmd_dirty_overlaps_ex(&cmd->g17p_storage, image, base_mip,
                                    mip_count, base_layer, layer_count,
                                    want_uncomp))
      return false;

   const bool cmd_clean =
      cmd && hk_g17p_storage_cmd_is_clean(&cmd->g17p_storage, image, base_mip,
                                          mip_count, base_layer, layer_count);
   if (!cmd_clean) {
      if (cmd && cmd_clean_before_storage_overlaps(&cmd->g17p_storage, image,
                                                   base_mip, mip_count,
                                                   base_layer, layer_count))
         return false;
      const bool meta_uncomp = image_range_meta_uncomp_safe(
         image, base_mip, mip_count, base_layer, layer_count);
      if (!meta_uncomp &&
          (!alias_demoted ||
           __atomic_load_n(&meta->ever_compressed, __ATOMIC_ACQUIRE) != 0))
         return false;
   }
   return true;
}

void
hk_g17p_storage_commit_uncompressed_write(struct hk_cmd_buffer *cmd,
                                          struct hk_image *image,
                                          uint32_t base_mip,
                                          uint32_t mip_count,
                                          uint32_t base_layer,
                                          uint32_t layer_count)
{
   if (!cmd || !image || !image->g17p_storage_decomp)
      return;

   struct hk_storage_meta *meta = image_meta(image);
   if (meta && meta_is_permanently_clean(meta))
      return;

   if (hk_g17p_storage_cmd_is_clean(&cmd->g17p_storage, image, base_mip,
                                    mip_count, base_layer, layer_count))
      return;

   struct hk_g17p_storage_dirty_entry entry;
   if (make_dirty_entry(image, base_mip, mip_count, base_layer, layer_count,
                        &entry)) {
      entry.reset_only = true;
      dynarray_add_entry(&cmd->g17p_storage.uncomp_writes, &entry);
   }
}

bool
hk_g17p_storage_should_write_uncompressed(struct hk_cmd_buffer *cmd,
                                          struct hk_image *image,
                                          uint32_t base_mip, uint32_t mip_count,
                                          uint32_t base_layer,
                                          uint32_t layer_count)
{
   if (!image || !image->g17p_storage_decomp)
      return false;

   struct hk_storage_meta *meta = image_meta(image);
   if (!meta) {
      if (__atomic_load_n(&image->g17p_storage_has_va_alias, __ATOMIC_ACQUIRE))
         return false;
      /* A submit can promote the image while this CB is recorded. Passes that
       * continue or merge with one that already wrote it uncompressed need the
       * same choice, so it holds for the rest of the CB. */
      if (!__atomic_load_n(&image->g17p_storage_demoted, __ATOMIC_ACQUIRE)) {
         const struct hk_g17p_storage_use *u =
            cmd ? cmd_find_use(&cmd->g17p_storage, image) : NULL;
         if (!u || !u->sweeps)
            return false;
      }
      /* Never switch to uncompressed mid-CB over this CB's own dirty compressed
       * writes. */
      if (cmd && cmd_dirty_overlaps(&cmd->g17p_storage, image, base_mip,
                                    mip_count, base_layer, layer_count))
         return false;

      const bool cmd_clean =
         cmd && hk_g17p_storage_cmd_is_clean(&cmd->g17p_storage, image,
                                             base_mip, mip_count, base_layer,
                                             layer_count);
      if (!cmd_clean &&
          ((cmd && cmd_clean_before_storage_overlaps(&cmd->g17p_storage, image,
                                                     base_mip, mip_count,
                                                     base_layer,
                                                     layer_count)) ||
           !image_range_meta_uncomp_safe(image, base_mip, mip_count, base_layer,
                                         layer_count)))
         return false;

      /* If this CB did not itself decompress/reset this range earlier, record
       * an uncompressed-write guard so submit-time prep flushes any prior
       * compressed write before uncompressed tiles overwrite compressed
       * metadata. */
      if (cmd && !cmd_clean) {
         struct hk_g17p_storage_dirty_entry entry;
         if (make_dirty_entry(image, base_mip, mip_count, base_layer,
                              layer_count, &entry)) {
            entry.reset_only = true;
            dynarray_add_entry(&cmd->g17p_storage.uncomp_writes, &entry);
         }
      }
      return true;
   }

   if (meta_is_permanently_clean(meta))
      return true;

   /* Detached metadata path: unsafe-alias demotion is permanent and
    * Dekker-paired (meta->compressed_cmd_count vs has_unsafe_alias) with
    * bind-time demotion and cmd_note_overlapped_meta(). */
   bool alias_demoted =
      __atomic_load_n(&meta->has_unsafe_alias, __ATOMIC_ACQUIRE) != 0;
   bool want_uncomp =
      alias_demoted || __atomic_load_n(&meta->demoted, __ATOMIC_ACQUIRE) != 0;
   if (!want_uncomp && cmd) {
      const struct hk_g17p_storage_use *u =
         cmd_find_use(&cmd->g17p_storage, image);
      if (u && u->sweeps)
         want_uncomp = true;
   }
   if (!want_uncomp) {
      if (cmd) {
         if (!cmd_note_compressed_meta(&cmd->g17p_storage, meta))
            return true;
         if (__atomic_load_n(&meta->has_unsafe_alias, __ATOMIC_SEQ_CST) != 0) {
            alias_demoted = true;
            want_uncomp = true;
         } else {
            return false;
         }
      } else {
         return false;
      }
   }

   /* Never switch to uncompressed mid-CB over this CB's own dirty compressed
    * writes. For demoted detached images, ignore provisional stale_meta
    * because a pre-CB reset_only of detached metadata does not touch body
    * tiles. */
   if (cmd && cmd_dirty_overlaps_ex(&cmd->g17p_storage, image, base_mip,
                                    mip_count, base_layer, layer_count,
                                    want_uncomp)) {
      if (!cmd_note_compressed_meta(&cmd->g17p_storage, meta))
         return true;
      return false;
   }

   const bool cmd_clean =
      cmd && hk_g17p_storage_cmd_is_clean(&cmd->g17p_storage, image, base_mip,
                                          mip_count, base_layer, layer_count);
   if (!cmd_clean) {
      if (cmd && cmd_clean_before_storage_overlaps(&cmd->g17p_storage, image,
                                                   base_mip, mip_count,
                                                   base_layer, layer_count)) {
         if (!cmd_note_compressed_meta(&cmd->g17p_storage, meta))
            return true;
         return false;
      }
      const bool meta_uncomp = image_range_meta_uncomp_safe(
         image, base_mip, mip_count, base_layer, layer_count);
      /* When alias_demoted and never written compressed, a one-time pre-CB
       * reset_only before this CB cannot clobber any prior compressed read.
       * If compressed writes did exist, wait until an in-CB clean/UNDEFINED
       * reset initializes the detached metadata to uncompressed. */
      if (!meta_uncomp &&
          (!alias_demoted ||
           __atomic_load_n(&meta->ever_compressed, __ATOMIC_ACQUIRE) != 0)) {
         if (cmd && !cmd_note_compressed_meta(&cmd->g17p_storage, meta))
            return true;
         return false;
      }

      if (cmd) {
         struct hk_g17p_storage_dirty_entry entry;
         if (make_dirty_entry(image, base_mip, mip_count, base_layer,
                              layer_count, &entry)) {
            entry.reset_only = true;
            dynarray_add_entry(&cmd->g17p_storage.uncomp_writes, &entry);
         }
      }
   }
   return true;
}

void
hk_g17p_storage_dev_forget_image(struct hk_device *dev, struct hk_image *image)
{
   if (!dev || !image)
      return;

   const bool has_mem_binds =
      p_atomic_read(&image->g17p_storage_mem_bind_count) != 0;
   const bool has_meta = image_meta(image) != NULL;
   if (!image->g17p_storage_decomp && !has_mem_binds && !has_meta)
      return;

   struct hk_g17p_storage_dev_state *st = &dev->g17p_storage_decomp;
   if (!st->initialized || !st->enabled)
      return;

   if (!has_mem_binds && !has_meta &&
       p_atomic_read(&st->dirty_count) == 0 &&
       p_atomic_read(&st->inflight_count) == 0 &&
       !p_atomic_read(&image->g17p_storage_dev_dirty) &&
       !__atomic_load_n(&image->g17p_storage_ever_compressed,
                        __ATOMIC_ACQUIRE))
      return;

   simple_mtx_lock(&st->lock);

   /* The memory outlives this image. A consistent alias still reads it, so its
    * entries pass to that alias instead of being dropped. */
   struct hk_image *heir = find_consistent_alias_locked(image);
   struct hk_storage_meta *meta = image_meta(image);
   if (meta && meta->image == image)
      meta->image = heir;

   if (st->dirty.size != 0) {
      struct hk_g17p_storage_dirty_entry *items = st->dirty.data;
      const size_t count =
         util_dynarray_num_elements(&st->dirty,
                                    struct hk_g17p_storage_dirty_entry);
      size_t out = 0;
      for (size_t i = 0; i < count; ++i) {
         if (items[i].image == image) {
            if (!heir)
               continue;
            items[i].image = heir;
            p_atomic_set(&heir->g17p_storage_dev_dirty, 1);
         }
         items[out++] = items[i];
      }
      st->dirty.size = out * sizeof(struct hk_g17p_storage_dirty_entry);
      dev_sync_dirty_count(st);
   }
   if (st->dormant.size != 0) {
      struct hk_g17p_storage_dirty_entry *items = st->dormant.data;
      const size_t count =
         util_dynarray_num_elements(&st->dormant,
                                    struct hk_g17p_storage_dirty_entry);
      size_t out = 0;
      for (size_t i = 0; i < count; ++i) {
         if (items[i].image == image) {
            if (!heir)
               continue;
            items[i].image = heir;
            __atomic_store_n(&heir->g17p_storage_ever_compressed, 1u,
                             __ATOMIC_SEQ_CST);
         }
         items[out++] = items[i];
      }
      st->dormant.size = out * sizeof(struct hk_g17p_storage_dirty_entry);
      dev_sync_dormant_count(st);
   }
   for (unsigned i = 0; i < ARRAY_SIZE(image->storage_binds); ++i) {
      if (image->storage_binds[i].mem)
         remove_mem_bind_locked(&image->storage_binds[i]);
   }
   p_atomic_set(&image->g17p_storage_dev_dirty, 0);
   __atomic_store_n(&image->g17p_storage_ever_compressed, 0u, __ATOMIC_RELEASE);
   util_dynarray_foreach(&st->inflight, struct hk_g17p_storage_inflight, inf) {
      if (inf->image == image)
         inf->forgotten = true;
   }
   const bool check_inflight = st->inflight.size != 0;
   simple_mtx_unlock(&st->lock);

   if (check_inflight)
      wait_and_prune_inflight(dev, image, NULL);
}

void
hk_g17p_storage_dev_forget_memory(struct hk_device *dev,
                                  struct hk_device_memory *mem)
{
   if (!dev || !mem)
      return;

   struct hk_g17p_storage_dev_state *st = &dev->g17p_storage_decomp;
   if (!st->initialized || !st->enabled)
      return;

   simple_mtx_lock(&st->lock);
   if (st->dirty.size != 0) {
      struct hk_g17p_storage_dirty_entry *items = st->dirty.data;
      const size_t count =
         util_dynarray_num_elements(&st->dirty,
                                    struct hk_g17p_storage_dirty_entry);
      size_t out = 0;
      for (size_t i = 0; i < count; ++i) {
         struct hk_image *img = items[i].image;
         if (img && img->planes[0].mem == mem) {
            p_atomic_set(&img->g17p_storage_dev_dirty, 0);
            continue;
         }
         items[out++] = items[i];
      }
      st->dirty.size = out * sizeof(struct hk_g17p_storage_dirty_entry);
      dev_sync_dirty_count(st);
   }
   if (st->dormant.size != 0) {
      struct hk_g17p_storage_dirty_entry *items = st->dormant.data;
      const size_t count =
         util_dynarray_num_elements(&st->dormant,
                                    struct hk_g17p_storage_dirty_entry);
      size_t out = 0;
      for (size_t i = 0; i < count; ++i) {
         struct hk_image *img = items[i].image;
         if (img && img->planes[0].mem == mem) {
            __atomic_store_n(&img->g17p_storage_ever_compressed, 0u,
                             __ATOMIC_RELEASE);
            continue;
         }
         items[out++] = items[i];
      }
      st->dormant.size = out * sizeof(struct hk_g17p_storage_dirty_entry);
      dev_sync_dormant_count(st);
   }
   rb_tree_foreach_safe(struct hk_storage_mem_bind, b,
                        &mem->storage_binds, node.node)
      remove_mem_bind_locked(b);
   util_dynarray_foreach(&st->inflight, struct hk_g17p_storage_inflight, inf) {
      if (inf->mem == mem)
         inf->forgotten = true;
   }
   const bool check_inflight = st->inflight.size != 0;
   simple_mtx_unlock(&st->lock);

   if (check_inflight)
      wait_and_prune_inflight(dev, NULL, mem);
}

static void
cmd_release_meta(struct hk_g17p_storage_cmd_state *st)
{
   util_dynarray_foreach(&st->compressed_metas, struct hk_storage_meta *,
                         ref) {
      if (!st->compressed_metas_released)
         __atomic_sub_fetch(&(*ref)->compressed_cmd_count, 1u, __ATOMIC_SEQ_CST);
      hk_storage_meta_unref(*ref);
   }
   util_dynarray_clear(&st->compressed_metas);
   st->compressed_metas_released = false;
   util_dynarray_foreach(&st->meta_refs, struct hk_storage_meta *, ref)
      hk_storage_meta_unref(*ref);
   util_dynarray_clear(&st->meta_refs);
   util_dynarray_clear(&st->stale_meta);
   util_dynarray_clear(&st->clean_meta);
}

void
hk_g17p_storage_cmd_init(struct hk_g17p_storage_cmd_state *st)
{
   st->dirty = UTIL_DYNARRAY_INIT;
   st->dormant_dirty = UTIL_DYNARRAY_INIT;
   st->dormant_intra_cb = UTIL_DYNARRAY_INIT;
   st->uncomp_writes = UTIL_DYNARRAY_INIT;
   st->decompresses = UTIL_DYNARRAY_INIT;
   st->clean = UTIL_DYNARRAY_INIT;
   st->clean_before_storage = UTIL_DYNARRAY_INIT;
   st->clean_after = UTIL_DYNARRAY_INIT;
   st->exposing = UTIL_DYNARRAY_INIT;
   st->exposed = UTIL_DYNARRAY_INIT;
   st->uses = UTIL_DYNARRAY_INIT;
   st->evict_vas_before_storage = UTIL_DYNARRAY_INIT;
   st->evict_vas_after = UTIL_DYNARRAY_INIT;
   st->stale_meta = UTIL_DYNARRAY_INIT;
   st->clean_meta = UTIL_DYNARRAY_INIT;
   st->meta_refs = UTIL_DYNARRAY_INIT;
   st->compressed_metas = UTIL_DYNARRAY_INIT;
   st->barrier_ops = UTIL_DYNARRAY_INIT;
   st->dormant_open_cs = NULL;
   st->checked_view_gen = 0;
   st->dormant_untracked = false;
   st->uses_storage_shader = false;
   st->writes_buffer_mem = false;
   st->barrier_buf_alias_flush = false;
   st->any_use_exposed = false;
   st->one_time_submit = false;
   st->compressed_metas_released = false;
   st->expose_aliased_hidden_before_storage = false;
   st->expose_aliased_hidden_after = false;
}

void
hk_g17p_storage_cmd_reset(struct hk_g17p_storage_cmd_state *st)
{
   util_dynarray_clear(&st->dirty);
   util_dynarray_clear(&st->dormant_dirty);
   util_dynarray_clear(&st->dormant_intra_cb);
   util_dynarray_clear(&st->uncomp_writes);
   util_dynarray_clear(&st->decompresses);
   util_dynarray_clear(&st->clean);
   util_dynarray_clear(&st->clean_before_storage);
   util_dynarray_clear(&st->clean_after);
   util_dynarray_clear(&st->exposing);
   util_dynarray_clear(&st->exposed);
   util_dynarray_clear(&st->uses);
   util_dynarray_clear(&st->evict_vas_before_storage);
   util_dynarray_clear(&st->evict_vas_after);
   cmd_release_meta(st);
   util_dynarray_clear(&st->barrier_ops);
   st->dormant_open_cs = NULL;
   st->checked_view_gen = 0;
   st->dormant_untracked = false;
   st->uses_storage_shader = false;
   st->writes_buffer_mem = false;
   st->barrier_buf_alias_flush = false;
   st->any_use_exposed = false;
   st->one_time_submit = false;
   st->compressed_metas_released = false;
   st->expose_aliased_hidden_before_storage = false;
   st->expose_aliased_hidden_after = false;
}

void
hk_g17p_storage_cmd_fini(struct hk_g17p_storage_cmd_state *st)
{
   util_dynarray_fini(&st->dirty);
   util_dynarray_fini(&st->dormant_dirty);
   util_dynarray_fini(&st->dormant_intra_cb);
   util_dynarray_fini(&st->uncomp_writes);
   util_dynarray_fini(&st->decompresses);
   util_dynarray_fini(&st->clean);
   util_dynarray_fini(&st->clean_before_storage);
   util_dynarray_fini(&st->clean_after);
   util_dynarray_fini(&st->exposing);
   util_dynarray_fini(&st->exposed);
   util_dynarray_fini(&st->uses);
   util_dynarray_fini(&st->evict_vas_before_storage);
   util_dynarray_fini(&st->evict_vas_after);
   cmd_release_meta(st);
   util_dynarray_fini(&st->stale_meta);
   util_dynarray_fini(&st->clean_meta);
   util_dynarray_fini(&st->meta_refs);
   util_dynarray_fini(&st->compressed_metas);
   util_dynarray_fini(&st->barrier_ops);
   st->dormant_open_cs = NULL;
   st->checked_view_gen = 0;
   st->dormant_untracked = false;
   st->uses_storage_shader = false;
   st->writes_buffer_mem = false;
   st->barrier_buf_alias_flush = false;
   st->any_use_exposed = false;
   st->one_time_submit = false;
   st->compressed_metas_released = false;
   st->expose_aliased_hidden_before_storage = false;
   st->expose_aliased_hidden_after = false;
}

static bool
make_dirty_entry(struct hk_image *image, uint32_t base_mip, uint32_t mip_count,
                 uint32_t base_layer, uint32_t layer_count,
                 struct hk_g17p_storage_dirty_entry *out)
{
   if (!image || !image->g17p_storage_decomp || !image->planes[0].layout.compressed)
      return false;

   if (base_mip >= image->vk.mip_levels || base_layer >= image->vk.array_layers)
      return false;

   if (mip_count == VK_REMAINING_MIP_LEVELS ||
       mip_count > image->vk.mip_levels - base_mip)
      mip_count = image->vk.mip_levels - base_mip;
   if (layer_count == VK_REMAINING_ARRAY_LAYERS ||
       layer_count > image->vk.array_layers - base_layer)
      layer_count = image->vk.array_layers - base_layer;

   if (!mip_count || !layer_count ||
       !image_range_has_compressed_level(image, base_mip, mip_count))
      return false;

   uint64_t va_lo = 0, va_hi = 0;
   hk_image_va_range(image, &va_lo, &va_hi);
   if (va_lo >= va_hi) {
      va_lo = 0;
      va_hi = 0;
   }

   *out = (struct hk_g17p_storage_dirty_entry){
      .image = image,
      .producer_queue = NULL,
      .producer_point = 0,
      .producer_submit_id = 0,
      .va_lo = va_lo,
      .va_hi = va_hi,
      .base_mip = (uint16_t)base_mip,
      .mip_count = (uint16_t)mip_count,
      .base_layer = (uint16_t)base_layer,
      .layer_count = (uint16_t)layer_count,
      .reset_only = false,
   };
   return true;
}

static inline bool
entry_has_active_view(const struct hk_g17p_storage_dirty_entry *e,
                      int memorder)
{
   if (!e->image)
      return false;
   if (e->reset_only) {
      struct hk_storage_meta *meta = image_meta(e->image);
      if (meta)
         return __atomic_load_n(&meta->has_own_storage_view, memorder) != 0u;
   }
   return __atomic_load_n(&e->image->g17p_storage_view_created, memorder) != 0u;
}

static bool
cmd_has_active_stale_meta(const struct hk_g17p_storage_cmd_state *st)
{
   util_dynarray_foreach(&st->stale_meta, struct hk_storage_meta_range, r) {
      if (!r->submit_only)
         return true;
   }
   return false;
}

static void
cmd_promote_dormant_if_needed(struct hk_cmd_buffer *cmd)
{
   struct hk_g17p_storage_cmd_state *st = &cmd->g17p_storage;
   if (st->dormant_dirty.size == 0)
      return;

   struct hk_device *dev =
      cmd->vk.base.device ? hk_cmd_buffer_device(cmd) : NULL;
   uint32_t cur_gen = 0;
   if (dev) {
      cur_gen = __atomic_load_n(&dev->g17p_storage_decomp.storage_view_gen,
                                __ATOMIC_ACQUIRE);
      if (cur_gen == st->checked_view_gen)
         return;
   }

   struct hk_g17p_storage_dirty_entry *items = st->dormant_dirty.data;
   const size_t count =
      util_dynarray_num_elements(&st->dormant_dirty,
                                 struct hk_g17p_storage_dirty_entry);
   size_t out = 0;
   for (size_t i = 0; i < count; ++i) {
      if (entry_has_active_view(&items[i], __ATOMIC_ACQUIRE)) {
         dynarray_add_entry(&st->dirty, &items[i]);
      } else {
         items[out++] = items[i];
      }
   }
   st->dormant_dirty.size = out * sizeof(struct hk_g17p_storage_dirty_entry);
   if (st->dormant_dirty.size == 0) {
      st->dormant_untracked = false;
      st->dormant_open_cs = NULL;
   }
   if (dev)
      st->checked_view_gen = cur_gen;
}

bool
hk_g17p_storage_cmd_needs_flush(const struct hk_g17p_storage_cmd_state *st)
{
   if (st->any_use_exposed || st->exposing.size != 0 ||
       cmd_has_active_stale_meta(st))
      return true;
   util_dynarray_foreach(&st->dirty, struct hk_g17p_storage_dirty_entry, e) {
      if (!entry_is_hidden(e))
         return true;
   }
   return false;
}

bool
hk_g17p_storage_cmd_has_pending_dirty(struct hk_cmd_buffer *cmd)
{
   if (hk_g17p_storage_cmd_needs_flush(&cmd->g17p_storage))
      return true;
   if (unlikely(cmd->g17p_storage.dormant_dirty.size != 0)) {
      struct hk_device *dev = hk_cmd_buffer_device(cmd);
      if (unlikely(__atomic_load_n(&dev->g17p_storage_decomp.storage_view_gen,
                                   __ATOMIC_ACQUIRE) !=
                   cmd->g17p_storage.checked_view_gen)) {
         cmd_promote_dormant_if_needed(cmd);
         return hk_g17p_storage_cmd_needs_flush(&cmd->g17p_storage);
      }
   }
   return false;
}

static void
cmd_mark_dirty(struct hk_cmd_buffer *cmd, struct hk_image *image,
               uint32_t base_mip, uint32_t mip_count, uint32_t base_layer,
               uint32_t layer_count, bool layout_hidden)
{
   struct hk_g17p_storage_dirty_entry entry;
   if (!make_dirty_entry(image, base_mip, mip_count, base_layer, layer_count,
                         &entry))
      return;

   struct hk_g17p_storage_cmd_state *st = &cmd->g17p_storage;
   struct hk_device *dev =
      cmd->vk.base.device ? hk_cmd_buffer_device(cmd) : NULL;
   struct hk_storage_meta *meta = image_meta(image);
   if (meta) {
      cmd_note_compressed_meta(st, meta);
      __atomic_store_n(&meta->ever_compressed, 1u, __ATOMIC_RELEASE);
   }

   /* Read storage_view_gen BEFORE storage_view_created: note_storage_view()
    * writes storage_view_created=1 before incrementing storage_view_gen, so
    * observing view_created==0 guarantees checked_view_gen lags any concurrent
    * or future view creation. */
   const uint32_t gen =
      dev ? __atomic_load_n(&dev->g17p_storage_decomp.storage_view_gen,
                            __ATOMIC_ACQUIRE)
          : 0;
   const bool has_va_alias =
      __atomic_load_n(&image->g17p_storage_has_va_alias, __ATOMIC_ACQUIRE) != 0;
   const bool has_view =
      (!meta && has_va_alias) ||
      __atomic_load_n(&image->g17p_storage_view_created, __ATOMIC_ACQUIRE) != 0;

   dynarray_remove_range(&st->clean, &entry, true);
   dynarray_remove_range(&st->clean_after, &entry, true);
   meta_ranges_subtract(&st->stale_meta, meta, &entry);
   meta_ranges_subtract(&st->clean_meta, meta, &entry);
   if (has_va_alias && entry.va_lo < entry.va_hi) {
      dynarray_evict_alias_va(&st->clean, entry.va_lo, entry.va_hi, image,
                              NULL);
      dynarray_evict_alias_va(&st->clean_after, entry.va_lo, entry.va_hi,
                              image, NULL);
   }
   if (has_view) {
      /* Exact subtraction preserves sibling mips/layers (e.g. an earlier
       * dormant UNDEFINED reset on mips 0..1 when mip 0 is rendered). Promote
       * any remaining dormant_dirty ranges for this now-active image. */
      dynarray_remove_range(&st->dormant_dirty, &entry, false);
      if (st->dormant_dirty.size != 0) {
         struct hk_g17p_storage_dirty_entry *items = st->dormant_dirty.data;
         const size_t count = util_dynarray_num_elements(
            &st->dormant_dirty, struct hk_g17p_storage_dirty_entry);
         size_t out = 0;
         for (size_t i = 0; i < count; ++i) {
            if (same_storage(items[i].image, image) &&
                entry_has_active_view(&items[i], __ATOMIC_ACQUIRE))
               dynarray_add_entry(&st->dirty, &items[i]);
            else
               items[out++] = items[i];
         }
         st->dormant_dirty.size =
            out * sizeof(struct hk_g17p_storage_dirty_entry);
      }
      if (st->dormant_dirty.size == 0) {
         st->dormant_untracked = false;
         st->dormant_open_cs = NULL;
      }
      entry.layout_hidden = layout_hidden;
      dynarray_set_layout_hidden(&st->dirty, &entry, layout_hidden);
      dynarray_add_entry(&st->dirty, &entry);
   } else {
      if (st->dormant_dirty.size == 0)
         st->checked_view_gen = gen;
      entry.covered_by_intra_cb = false;
      dynarray_add_entry(&st->dormant_dirty, &entry);
      st->dormant_untracked = true;
      if (cmd->current_cs.cs)
         st->dormant_open_cs = cmd->current_cs.cs;
      if (dev)
         p_atomic_inc(&dev->g17p_storage_decomp.stats.zero_overhead_renders);
   }
}

void
hk_g17p_storage_cmd_mark_dirty(struct hk_cmd_buffer *cmd,
                               struct hk_image *image,
                               uint32_t base_mip, uint32_t mip_count,
                               uint32_t base_layer, uint32_t layer_count)
{
   cmd_mark_dirty(cmd, image, base_mip, mip_count, base_layer, layer_count,
                  false);
}

static bool
cmd_range_is_exposed(const struct hk_g17p_storage_cmd_state *st,
                     const struct hk_image *image, uint32_t base_mip,
                     uint32_t mip_count, uint32_t base_layer,
                     uint32_t layer_count)
{
   const struct hk_g17p_storage_dirty_entry query = {
      .image = (struct hk_image *)image,
      .base_mip = (uint16_t)base_mip,
      .mip_count = (uint16_t)mip_count,
      .base_layer = (uint16_t)base_layer,
      .layer_count = (uint16_t)layer_count,
   };
   util_dynarray_foreach(&st->dirty, struct hk_g17p_storage_dirty_entry, e) {
      if (!e->layout_hidden && entry_overlaps(e, &query))
         return true;
   }
   util_dynarray_foreach(&st->exposing, struct hk_g17p_storage_dirty_entry, e) {
      if (entry_overlaps(e, &query))
         return true;
   }
   util_dynarray_foreach(&st->exposed, struct hk_g17p_storage_dirty_entry, e) {
      if (entry_overlaps(e, &query))
         return true;
   }
   return false;
}

void
hk_g17p_storage_cmd_mark_dirty_ex(struct hk_cmd_buffer *cmd,
                                  struct hk_image *image,
                                  uint32_t base_mip, uint32_t mip_count,
                                  uint32_t base_layer, uint32_t layer_count,
                                  bool layout_hidden)
{
   struct hk_g17p_storage_dirty_entry entry;
   if (!cmd || !make_dirty_entry(image, base_mip, mip_count, base_layer,
                                 layer_count, &entry))
      return;

   const bool hidden =
      layout_hidden && !cmd->in_meta &&
      !cmd_range_is_exposed(&cmd->g17p_storage, image, entry.base_mip,
                            entry.mip_count, entry.base_layer,
                            entry.layer_count);
   cmd_mark_dirty(cmd, image, entry.base_mip, entry.mip_count,
                  entry.base_layer, entry.layer_count, hidden);
}

static uint32_t
render_area_sweep_scale(const struct hk_image *img, uint32_t base_mip,
                        const VkRect2D *area)
{
   if (!img || !area || area->extent.width == 0 || area->extent.height == 0)
      return HK_G17P_STORAGE_SWEEP_SCALE;

   const VkExtent3D mip = vk_image_mip_level_extent(&img->vk, base_mip);
   const uint64_t mip_px = (uint64_t)mip.width * mip.height;
   if (!mip_px)
      return HK_G17P_STORAGE_SWEEP_SCALE;

   const int64_t x0 = MAX2((int64_t)area->offset.x, 0);
   const int64_t y0 = MAX2((int64_t)area->offset.y, 0);
   const int64_t x1 = MIN2((int64_t)area->offset.x + (int64_t)area->extent.width,
                           (int64_t)mip.width);
   const int64_t y1 =
      MIN2((int64_t)area->offset.y + (int64_t)area->extent.height,
           (int64_t)mip.height);
   if (x1 <= x0 || y1 <= y0)
      return 1u;

   const uint64_t area_px = (uint64_t)(x1 - x0) * (uint64_t)(y1 - y0);
   if (area_px >= mip_px)
      return HK_G17P_STORAGE_SWEEP_SCALE;

   const uint64_t scaled =
      (area_px * HK_G17P_STORAGE_SWEEP_SCALE + mip_px / 2) / mip_px;
   return (uint32_t)MAX2(scaled, 1ull);
}

static bool
image_tracks_compressed_sweeps(const struct hk_image *img)
{
   return __atomic_load_n(&img->g17p_storage_view_created, __ATOMIC_RELAXED) !=
             0 ||
          hk_g17p_storage_image_may_alias_buffer(img) ||
          image_has_host_alias(img);
}

void
hk_g17p_storage_mark_render_dirty(struct hk_cmd_buffer *cmd,
                                  const struct hk_rendering_state *render,
                                  bool mid_pass_split)
{
   if (!cmd || !render)
      return;

   struct hk_device *dev =
      cmd->vk.base.device ? hk_cmd_buffer_device(cmd) : NULL;
   if (dev && !dev->g17p_storage_decomp.enabled)
      return;

   const bool suspending_pass =
      (render->flags & VK_RENDERING_SUSPENDING_BIT) != 0;
   const uint32_t pass_layers =
      render->view_mask ? util_last_bit(render->view_mask) : render->layer_count;

   for (unsigned i = 0; i < render->color_att_count; ++i) {
      const struct hk_attachment *att = &render->color_att[i];
      if (att->iview && att->iview->vk.image &&
          (mid_pass_split || att->store_op == VK_ATTACHMENT_STORE_OP_STORE ||
           suspending_pass) &&
          !render->tilebuffer.spilled[i]) {
         struct hk_image *img =
            container_of(att->iview->vk.image, struct hk_image, vk);
         if (img->g17p_storage_decomp) {
            const uint32_t area_scale = render_area_sweep_scale(
               img, att->iview->vk.base_mip_level, &render->area);
            const uint64_t sweep_weight =
               mid_pass_split ? 0ull
               : (uint64_t)(att->load_op == VK_ATTACHMENT_LOAD_OP_LOAD ? 2u
                                                                       : 1u) *
                    area_scale;
            const uint32_t layers =
               MIN2(pass_layers, att->iview->vk.layer_count);
            const bool active =
               (render->active_color_mask & BITFIELD_BIT(i)) != 0;
            /* The driver's own passes need not name the layout the
             * application has the image in. An inactive attachment carried
             * over from an earlier half of a merged pass may already have been
             * moved to a storage-capable layout by a barrier since that half
             * ended, so do not re-hide it. */
            const bool hidden =
               !cmd->in_meta && layout_hides_storage(att->layout) &&
               (active ||
                !cmd_range_is_exposed(&cmd->g17p_storage, img,
                                      att->iview->vk.base_mip_level, 1,
                                      att->iview->vk.base_array_layer, layers));
            if (att->g17p_uncompressed_eot) {
               /* Mirror entry_is_hidden(): unsafe aliases (buffer/sparse/host)
                * and in-band VA aliases are never hidden from storage shaders
                * while compressed, whereas detached private DEVICE_LOCAL
                * image-only overlaps stay hidden until exposed. */
               struct hk_storage_meta *img_meta = image_meta(img);
               const bool uncomp_hidden =
                  hidden &&
                  (img_meta
                      ? (!__atomic_load_n(&img_meta->has_unsafe_alias,
                                          __ATOMIC_ACQUIRE) &&
                         !hk_g17p_storage_image_may_alias_buffer(img) &&
                         !image_has_host_alias(img) &&
                         !(img->planes[0].mem &&
                           p_atomic_read(
                              &img->planes[0].mem->storage_sparse_alias) != 0))
                      : (!__atomic_load_n(&img->g17p_storage_has_va_alias,
                                          __ATOMIC_ACQUIRE) &&
                         !hk_g17p_storage_image_may_alias_buffer(img)));
               cmd_note_uncompressed_render(&cmd->g17p_storage, img, layers,
                                            sweep_weight, uncomp_hidden);
            } else {
               if (image_tracks_compressed_sweeps(img)) {
                  __atomic_add_fetch(image_render_sweeps(img), sweep_weight,
                                     __ATOMIC_RELAXED);
               }
               cmd_mark_dirty(cmd, img, att->iview->vk.base_mip_level, 1,
                              att->iview->vk.base_array_layer, layers, hidden);
            }
         }
      }
      if (!mid_pass_split && att->resolve_mode != VK_RESOLVE_MODE_NONE &&
          att->resolve_iview && att->resolve_iview->vk.image &&
          (render->g17p_direct_color_resolve ||
           (render->agx2_resolve_mask & BITFIELD_BIT(i)))) {
         struct hk_image *res_img =
            container_of(att->resolve_iview->vk.image, struct hk_image, vk);
         if (res_img->g17p_storage_decomp) {
            const uint64_t res_sweep = render_area_sweep_scale(
               res_img, att->resolve_iview->vk.base_mip_level, &render->area);
            const uint32_t layers =
               MIN2(pass_layers, att->resolve_iview->vk.layer_count);
            if (att->g17p_uncompressed_resolve_eot) {
               cmd_note_uncompressed_render(&cmd->g17p_storage, res_img, layers,
                                            res_sweep, false);
            } else {
               if (image_tracks_compressed_sweeps(res_img)) {
                  __atomic_add_fetch(image_render_sweeps(res_img), res_sweep,
                                     __ATOMIC_RELAXED);
               }
               hk_g17p_storage_cmd_mark_dirty(
                  cmd, res_img, att->resolve_iview->vk.base_mip_level, 1,
                  att->resolve_iview->vk.base_array_layer, layers);
            }
         }
      }
   }
}

static bool entry_overlaps_or_va_alias_any(
   const struct hk_g17p_storage_dirty_entry *e,
   const struct util_dynarray *ranges);

void
hk_g17p_storage_cmd_mark_clean(struct hk_cmd_buffer *cmd,
                               struct hk_image *image,
                               uint32_t base_mip, uint32_t mip_count,
                               uint32_t base_layer, uint32_t layer_count)
{
   struct hk_g17p_storage_dirty_entry entry;
   if (!make_dirty_entry(image, base_mip, mip_count, base_layer, layer_count,
                         &entry))
      return;

   struct hk_g17p_storage_cmd_state *st = &cmd->g17p_storage;
   dynarray_remove_range(&st->dirty, &entry, false);
   dynarray_remove_range(&st->exposing, &entry, false);
   dynarray_remove_range(&st->dormant_dirty, &entry, false);
   meta_ranges_subtract(&st->stale_meta, image_meta(image), &entry);
   if (st->dormant_dirty.size == 0) {
      st->dormant_untracked = false;
      st->dormant_open_cs = NULL;
   }
   dynarray_add_entry(&st->clean, &entry);
   dynarray_add_entry(&st->clean_after, &entry);
   if (!st->uses_storage_shader &&
       !entry_overlaps_or_va_alias_any(&entry, &st->uncomp_writes))
      dynarray_add_entry(&st->clean_before_storage, &entry);
}

bool
hk_g17p_storage_cmd_is_clean(const struct hk_g17p_storage_cmd_state *st,
                             const struct hk_image *image,
                             uint32_t base_mip, uint32_t mip_count,
                             uint32_t base_layer, uint32_t layer_count)
{
   if (!st || !image || !mip_count || !layer_count)
      return false;

   const struct hk_g17p_storage_dirty_entry query = {
      .image = (struct hk_image *)image,
      .base_mip = (uint16_t)base_mip,
      .mip_count = (uint16_t)mip_count,
      .base_layer = (uint16_t)base_layer,
      .layer_count = (uint16_t)layer_count,
   };

   util_dynarray_foreach(&st->dirty, struct hk_g17p_storage_dirty_entry, e) {
      if (entry_overlaps(e, &query))
         return false;
   }

   util_dynarray_foreach(&st->clean, struct hk_g17p_storage_dirty_entry, e) {
      if (entry_covers(e, &query))
         return true;
   }

   return meta_ranges_cover(&st->clean_meta, image_meta(image), &query);
}

/* The image that `meta` describes lost its contents. Record what reset that
 * leaves to do, and return whether it is an active in-CB reset (i.e. not
 * submit_only) beyond what was recorded already. */
static bool
cmd_note_stale_meta(struct hk_g17p_storage_cmd_state *st,
                    struct hk_storage_meta *meta, bool compressed_here,
                    bool submit_only)
{
   struct util_dynarray rest = UTIL_DYNARRAY_INIT;
   util_dynarray_append_typed(
      &rest, struct hk_storage_meta_range,
      ((struct hk_storage_meta_range){
         .meta = meta,
         .range = {
            .mip_count = meta->mip_levels,
            .layer_count = meta->array_layers,
         },
         .provisional = !compressed_here,
         .submit_only = submit_only,
         .covered_by_intra_cb = false,
      }));

   /* What this command buffer left uncompressed still is, for the alias cannot
    * write it. */
   util_dynarray_foreach(&st->clean_meta, struct hk_storage_meta_range, c) {
      if (c->meta == meta)
         meta_ranges_subtract(&rest, meta, &c->range);
   }
   util_dynarray_foreach(&st->clean, struct hk_g17p_storage_dirty_entry, c) {
      if (image_meta(c->image) == meta)
         meta_ranges_subtract(&rest, meta, c);
   }

   bool added = false;
   util_dynarray_foreach(&rest, struct hk_storage_meta_range, r) {
      if (compressed_here) {
         meta_ranges_subtract(&st->stale_meta, meta, &r->range);
      } else if (!submit_only && st->stale_meta.size != 0) {
         /* Upgrading from submit_only to active: strip overlapping submit_only
          * ranges so meta_ranges_add installs the active range. */
         struct hk_storage_meta_range *items = st->stale_meta.data;
         const size_t count = util_dynarray_num_elements(
            &st->stale_meta, struct hk_storage_meta_range);
         size_t out = 0;
         struct util_dynarray extras = UTIL_DYNARRAY_INIT;
         for (size_t i = 0; i < count; ++i) {
            const struct hk_storage_meta_range cur = items[i];
            if (cur.meta != meta || !cur.submit_only ||
                !ranges_overlap_2d(&cur.range, &r->range)) {
               items[out++] = cur;
               continue;
            }
            struct hk_g17p_storage_dirty_entry pieces[4];
            const unsigned n_pieces =
               dirty_entry_subtract_2d(&cur.range, &r->range, pieces);
            for (unsigned p = 0; p < n_pieces; ++p) {
               struct hk_storage_meta_range piece = cur;
               piece.range = pieces[p];
               if (p == 0)
                  items[out++] = piece;
               else
                  util_dynarray_append_typed(
                     &extras, struct hk_storage_meta_range, piece);
            }
         }
         st->stale_meta.size = out * sizeof(struct hk_storage_meta_range);
         util_dynarray_foreach(&extras, struct hk_storage_meta_range, ex)
            util_dynarray_append_typed(&st->stale_meta,
                                       struct hk_storage_meta_range, *ex);
         util_dynarray_fini(&extras);
      }
      added |= meta_ranges_add(&st->stale_meta, r);
   }
   util_dynarray_fini(&rest);
   if (!added)
      return false;

   bool has_ref = false;
   util_dynarray_foreach(&st->meta_refs, struct hk_storage_meta *, ref) {
      if (*ref == meta) {
         has_ref = true;
         break;
      }
   }
   if (!has_ref) {
      p_atomic_inc(&meta->refcount);
      util_dynarray_append_typed(&st->meta_refs, struct hk_storage_meta *,
                                 meta);
   }
   return !submit_only;
}

/* Every image that `image` overlaps has lost its contents, also those that this
 * command buffer never uses. A storage store into one of them can follow in
 * this command buffer, through a descriptor that nothing names. */
static bool
cmd_note_overlapped_meta(struct hk_cmd_buffer *cmd,
                         const struct hk_image *image)
{
   if (!cmd->vk.base.device || !image ||
       !__atomic_load_n(&image->g17p_storage_overlaps_meta, __ATOMIC_ACQUIRE))
      return false;

   struct hk_g17p_storage_dev_state *dev_st =
      &hk_cmd_buffer_device(cmd)->g17p_storage_decomp;
   bool added = false;
   bool saw_bind = false;
   bool any_live_meta = false;
   bool any_live_storage = false;

   simple_mtx_lock(&dev_st->lock);
   for (unsigned i = 0; i < ARRAY_SIZE(image->storage_binds); ++i) {
      const struct hk_storage_mem_bind *b = &image->storage_binds[i];
      if (!b->mem)
         continue;
      saw_bind = true;
      if (b->mem->alias_import || b->mem->alias_fd ||
          b->mem->vk.export_handle_types != 0 ||
          p_atomic_read(&b->mem->storage_sparse_alias) != 0)
         any_live_storage = true;
      foreach_overlapping_bind(other, b) {
         if (same_storage(other->image, image))
            continue;
         struct hk_storage_meta *meta = image_meta(other->image);
         if (!meta) {
            if (other->image->g17p_storage_decomp)
               any_live_storage = true;
            continue;
         }
         /* Once `meta` is permanently alias-demoted, all compressed mips/layers
          * are already tile_uncompressed, no live CB holds a compressed write
          * to it, and no device dirty/dormant entries remain for it, latch
          * HK_STORAGE_META_PERMANENTLY_CLEAN_BIT via CAS(0 -> bit31) so no
          * future CB can ever compress it and neighbours need zero locks or
          * resets thereafter. */
         if (meta_try_mark_permanently_clean_locked(dev_st, meta))
            continue;
         any_live_meta = true;
         any_live_storage = true;
         if (meta_is_clean_now_locked(dev_st, meta))
            continue;
         const bool submit_only =
            __atomic_load_n(&meta->has_own_storage_view, __ATOMIC_ACQUIRE) ==
            0u;
         added |= cmd_note_stale_meta(&cmd->g17p_storage, meta, false,
                                      submit_only);
      }
   }
   if (saw_bind && !any_live_meta) {
      struct hk_image *mut = (struct hk_image *)image;
      __atomic_store_n(&mut->g17p_storage_overlaps_meta, 0u, __ATOMIC_RELEASE);
      if (!any_live_storage) {
         __atomic_store_n(&mut->g17p_storage_overlaps_storage, 0u,
                          __ATOMIC_RELEASE);
      }
   }
   simple_mtx_unlock(&dev_st->lock);
   return added;
}

static bool
va_range_overlaps_any_entry(const struct util_dynarray *ranges, uint64_t va_lo,
                            uint64_t va_hi)
{
   if (va_lo >= va_hi || ranges->size == 0)
      return false;
   util_dynarray_foreach(ranges, struct hk_g17p_storage_dirty_entry, r) {
      if (r->va_lo < r->va_hi && r->va_lo < va_hi && va_lo < r->va_hi)
         return true;
   }
   return false;
}

static void
cmd_evict_alias_va_ex(struct hk_cmd_buffer *cmd, uint64_t va_lo, uint64_t va_hi,
                      const struct hk_image *keep_image,
                      bool check_overlapped_meta, bool already_stale)
{
   if (!cmd || va_lo >= va_hi)
      return;

   struct hk_g17p_storage_cmd_state *st = &cmd->g17p_storage;
   struct util_dynarray ended = UTIL_DYNARRAY_INIT;
   const uint32_t evicted =
      dynarray_evict_alias_va(&st->dirty, va_lo, va_hi, keep_image, &ended) +
      dynarray_evict_alias_va(&st->dormant_dirty, va_lo, va_hi, keep_image,
                              &ended);
   if (st->dormant_dirty.size == 0) {
      st->dormant_untracked = false;
      st->dormant_open_cs = NULL;
   }
   dynarray_evict_alias_va(&st->clean, va_lo, va_hi, keep_image, NULL);
   dynarray_evict_alias_va(&st->clean_after, va_lo, va_hi, keep_image, NULL);

   bool stale = already_stale;
   util_dynarray_foreach(&ended, struct hk_storage_meta *, meta) {
      const bool submit_only =
         __atomic_load_n(&(*meta)->has_own_storage_view, __ATOMIC_ACQUIRE) ==
         0u;
      stale |= cmd_note_stale_meta(st, *meta, true, submit_only);
   }
   util_dynarray_fini(&ended);
   if (check_overlapped_meta)
      stale |= cmd_note_overlapped_meta(cmd, keep_image);
   if (stale) {
      /* A pass recorded so far may read the old contents. The next one records
       * the resets ahead of its own draws, so it must not join that pass. */
      cmd->pass_merge.valid = false;
      cmd->render_pack.tail_open = false;
      cmd->render_pack.tail_why = "storage alias";
   }

   if (evicted && cmd->vk.base.device) {
      struct hk_device *dev = hk_cmd_buffer_device(cmd);
      p_atomic_add(&dev->g17p_storage_decomp.stats.alias_evicts, evicted);
   }

   dynarray_add_va_range(&st->evict_vas_after, va_lo, va_hi, keep_image);
   if (!st->uses_storage_shader &&
       !va_range_overlaps_any_entry(&st->uncomp_writes, va_lo, va_hi))
      dynarray_add_va_range(&st->evict_vas_before_storage, va_lo, va_hi,
                            keep_image);
}

void
hk_g17p_storage_cmd_evict_alias_va(struct hk_cmd_buffer *cmd,
                                   uint64_t va_lo, uint64_t va_hi,
                                   const struct hk_image *keep_image)
{
   cmd_evict_alias_va_ex(cmd, va_lo, va_hi, keep_image, true, false);
}

void
hk_storage_cmd_note_image_write(struct hk_cmd_buffer *cmd,
                                const struct hk_image *image)
{
   if (!cmd || !image)
      return;

   struct hk_device *dev =
      cmd->vk.base.device ? hk_cmd_buffer_device(cmd) : NULL;
   const bool sparse =
      dev && p_atomic_read(&dev->g17p_storage_decomp.sparse_alias) != 0;
   if (!__atomic_load_n(&image->g17p_storage_overlaps_storage,
                        __ATOMIC_ACQUIRE) &&
       !sparse)
      return;

   const bool stale = cmd_note_overlapped_meta(cmd, image);
   if (!stale &&
       !__atomic_load_n(&image->g17p_storage_overlaps_storage,
                        __ATOMIC_ACQUIRE) &&
       !sparse)
      return;

   uint64_t va_lo = 0, va_hi = 0;
   hk_image_va_range(image, &va_lo, &va_hi);
   cmd_evict_alias_va_ex(cmd, va_lo, va_hi, image, false, stale);
}

/* Whether a barrier to GENERAL needs a compressed image decompressed. One that
 * names only accesses that work natively on compressed Gen9 surfaces does not,
 * and a storage shader after it decompresses lazily. */
static bool
barrier_needs_decompress(const VkImageMemoryBarrier2 *bar)
{
   if (bar->newLayout != VK_IMAGE_LAYOUT_GENERAL)
      return false;

   const VkAccessFlags2 storage_access =
      VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
      VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
      VK_ACCESS_2_SHADER_WRITE_BIT |
      VK_ACCESS_2_MEMORY_WRITE_BIT |
      VK_ACCESS_2_MEMORY_READ_BIT;

   if (bar->dstAccessMask & storage_access)
      return true;

   /* Explicit transition into GENERAL from a non-GENERAL layout (e.g.
    * COLOR_ATTACHMENT_OPTIMAL -> GENERAL) unless dstAccessMask names only
    * non-storage accesses that work natively on compressed Gen9 surfaces.
    * Empty dstAccessMask (layout-only / QFOT) and legacy SHADER_READ_BIT
    * (which encompasses storage reads) remain conservative and decompress. */
   const VkAccessFlags2 non_storage_access =
      VK_ACCESS_2_SHADER_SAMPLED_READ_BIT |
      VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT |
      VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
      VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
      VK_ACCESS_2_TRANSFER_READ_BIT |
      VK_ACCESS_2_TRANSFER_WRITE_BIT;
   return bar->oldLayout != VK_IMAGE_LAYOUT_GENERAL &&
          (bar->dstAccessMask == 0 ||
           (bar->dstAccessMask & ~non_storage_access) != 0);
}

/* A barrier moved `range` of `image`, compressed or not. */
static void
cmd_note_layout(struct hk_g17p_storage_cmd_state *st, struct hk_image *image,
                const VkImageMemoryBarrier2 *bar)
{
   const VkImageSubresourceRange *r = &bar->subresourceRange;
   struct hk_g17p_storage_dirty_entry range;
   if (!make_dirty_entry(image, r->baseMipLevel,
                         vk_image_subresource_level_count(&image->vk, r),
                         r->baseArrayLayer,
                         vk_image_subresource_layer_count(&image->vk, r),
                         &range))
      return;

   const bool hidden = layout_hides_storage(bar->newLayout);
   if (!hidden) {
      dynarray_set_layout_hidden(&st->dirty, &range, false);
      /* Earlier CBs may have rendered it too, which only the submit knows. A
       * barrier from UNDEFINED drops what they rendered: it resets the
       * metadata, or hk_g17p_storage_cmd_note_skipped_undef() guards it. */
      if (bar->oldLayout != VK_IMAGE_LAYOUT_UNDEFINED)
         dynarray_add_entry(&st->exposing, &range);
   } else {
      /* Hidden again before any storage shader ran. */
      dynarray_remove_range(&st->exposing, &range, false);
   }

   struct hk_g17p_storage_use *u = cmd_find_use(st, image);
   if (!u) {
      if (hidden ||
          !__atomic_load_n(image_demoted(image), __ATOMIC_ACQUIRE))
         return;
      u = cmd_get_use(st, image);
   }

   const bool whole = range.base_mip == 0 && range.base_layer == 0 &&
                      range.mip_count >= image->vk.mip_levels &&
                      range.layer_count >= image->vk.array_layers;
   if (bar->oldLayout == VK_IMAGE_LAYOUT_UNDEFINED) {
      /* Its contents go, and a metadata reset is not a decompress. */
      if (whole) {
         u->rendered = false;
         u->exposed = false;
         u->clean = true;
      }
   } else if (!hidden && !u->clean) {
      if (barrier_needs_decompress(bar)) {
         cmd_note_use_decompress(u, whole);
      } else {
         u->exposed = true;
         st->any_use_exposed = true;
      }
   }
}

static bool
range_can_elide_barrier(const struct hk_g17p_storage_cmd_state *st,
                        const struct hk_image *image, uint32_t view_state,
                        bool has_deferred_clear, uint32_t base_mip,
                        uint32_t mip_count, uint32_t base_layer,
                        uint32_t layer_count, bool reset_only)
{
   return view_state == 2u && !has_deferred_clear &&
          (!reset_only ||
           hk_g17p_storage_cmd_is_clean(st, image, base_mip, mip_count,
                                        base_layer, layer_count) ||
           !cmd_clean_before_storage_overlaps(st, image, base_mip, mip_count,
                                              base_layer, layer_count)) &&
          (!image_range_skip_missed(image, base_mip, mip_count, reset_only) ||
           __atomic_load_n(image_demoted((struct hk_image *)image),
                           __ATOMIC_ACQUIRE) != 0) &&
          !cmd_dirty_overlaps(st, image, base_mip, mip_count, base_layer,
                              layer_count) &&
          image_range_meta_uncomp_safe(image, base_mip, mip_count, base_layer,
                                       layer_count);
}

enum hk_g17p_storage_barrier_op
hk_g17p_storage_classify_barrier_ex(const struct hk_g17p_storage_cmd_state *st,
                                    const struct hk_image *image,
                                    const VkImageMemoryBarrier2 *bar,
                                    uint32_t queue_family_index,
                                    bool has_deferred_clear,
                                    bool *acquire_out,
                                    bool *skipped_guard_out,
                                    bool *skipped_reset_only_out)
{
   if (acquire_out)
      *acquire_out = false;
   if (skipped_guard_out)
      *skipped_guard_out = false;
   if (skipped_reset_only_out)
      *skipped_reset_only_out = false;

   if (!image || !bar || !image->g17p_storage_decomp ||
       !image->planes[0].layout.compressed)
      return HK_G17P_STORAGE_BAR_NONE;

   const VkImageSubresourceRange *range = &bar->subresourceRange;
   const uint32_t base_mip = range->baseMipLevel;
   const uint32_t mip_count =
      vk_image_subresource_level_count(&image->vk, range);
   const uint32_t base_layer = range->baseArrayLayer;
   const uint32_t layer_count =
      vk_image_subresource_layer_count(&image->vk, range);
   if (!mip_count || !layer_count ||
       !image_range_has_compressed_level(image, base_mip, mip_count))
      return HK_G17P_STORAGE_BAR_NONE;

   bool acquire = false;
   if (image->vk.sharing_mode == VK_SHARING_MODE_EXCLUSIVE &&
       bar->srcQueueFamilyIndex != bar->dstQueueFamilyIndex) {
      if (bar->dstQueueFamilyIndex != queue_family_index)
         return HK_G17P_STORAGE_BAR_NONE;
      acquire = true;
   }
   if (acquire_out)
      *acquire_out = acquire;

   /* ZERO_INITIALIZED_EXT requires valid tile_uncompressed metadata on Gen9
    * even before a STORAGE_BIT view exists (zeroed metadata does not decode
    * as zero on Gen9). */
   if (bar->oldLayout == VK_IMAGE_LAYOUT_ZERO_INITIALIZED_EXT) {
      return (bar->newLayout != VK_IMAGE_LAYOUT_ZERO_INITIALIZED_EXT &&
              bar->newLayout != VK_IMAGE_LAYOUT_UNDEFINED)
                ? HK_G17P_STORAGE_BAR_RESET
                : HK_G17P_STORAGE_BAR_NONE;
   }

   /* Prong 1: while no application STORAGE_BIT VkImageView has been created
    * for this image (for detached metadata, on this storage itself rather than
    * only an overlapping non-consistent alias), shaders cannot legally access
    * this image as a storage image. Stay zero-overhead compressed (no
    * UNDEFINED metadata reset, no decompress). */
   const uint32_t view_state =
      __atomic_load_n(&image->g17p_storage_view_created, __ATOMIC_ACQUIRE);
   const struct hk_storage_meta *meta = image_meta(image);
   if (!view_state ||
       (meta &&
        __atomic_load_n(&meta->has_own_storage_view, __ATOMIC_ACQUIRE) == 0u))
      return HK_G17P_STORAGE_BAR_NONE;

   if (bar->oldLayout == VK_IMAGE_LAYOUT_UNDEFINED) {
      if (bar->newLayout == VK_IMAGE_LAYOUT_UNDEFINED)
         return HK_G17P_STORAGE_BAR_NONE;
      /* If every compressed mip/layer in this range is already proven
       * tile_uncompressed (view registration complete, no VA/buffer alias, no
       * in-CB dirty writes or deferred clears overlapping this range, and no
       * prior submit-time guard miss on these mips while non-demoted), skip the
       * metadata reset and rely on the submit-time uncomp_writes guard to
       * re-verify before execution. */
      if (range_can_elide_barrier(st, image, view_state, has_deferred_clear,
                                  base_mip, mip_count, base_layer,
                                  layer_count, true /* reset_only */)) {
         if (skipped_guard_out)
            *skipped_guard_out = true;
         if (skipped_reset_only_out)
            *skipped_reset_only_out = true;
         return HK_G17P_STORAGE_BAR_NONE;
      }
      return HK_G17P_STORAGE_BAR_RESET;
   }

   /* Most non-GENERAL layouts cannot be bound as storage images (keeping
    * RTV->SRV, RTV->TRANSFER_SRC, TRANSFER_DST->RTV, etc. 100% compressed).
    * VK_IMAGE_LAYOUT_RENDERING_LOCAL_READ_KHR can bind storage images; it
    * stays compressed across the transition and relies on lazy storage-shader
    * flushes and mid-pass render-end dirty tracking if accessed via storage. */
   if (bar->newLayout != VK_IMAGE_LAYOUT_GENERAL)
      return HK_G17P_STORAGE_BAR_NONE;

   if (st && hk_g17p_storage_cmd_is_clean(st, image, base_mip, mip_count,
                                          base_layer, layer_count))
      return HK_G17P_STORAGE_BAR_NONE;

   if (!barrier_needs_decompress(bar)) {
      /* Under VK_KHR_unified_image_layouts (GENERAL -> GENERAL) with only
       * SHADER_SAMPLED_READ_BIT / SHADER_READ_BIT / COLOR_ATTACHMENT_* / etc.,
       * stay compressed with zero decompresses; any subsequent shader that
       * actually accesses a storage image flushes the dirty set lazily. */
      return HK_G17P_STORAGE_BAR_NONE;
   }

   /* Per-mip / per-layer tile_uncompressed elision: even when other mips or
    * layers of the image remain compressed/dirty (e.g. mip 0 rendered
    * compressed while mips 1..N are compute-only storage pyramids), any range
    * already proven tile_uncompressed (without prior guard misses while
    * non-demoted) needs zero decompresses; a full decompress guard in
    * uncomp_writes re-verifies at submit time. */
   if (range_can_elide_barrier(st, image, view_state, has_deferred_clear,
                               base_mip, mip_count, base_layer, layer_count,
                               false /* reset_only */)) {
      if (skipped_guard_out)
         *skipped_guard_out = true;
      if (skipped_reset_only_out)
         *skipped_reset_only_out = false;
      return HK_G17P_STORAGE_BAR_NONE;
   }

   return HK_G17P_STORAGE_BAR_DECOMPRESS;
}

enum hk_g17p_storage_barrier_op
hk_g17p_storage_classify_barrier(const struct hk_g17p_storage_cmd_state *st,
                                 const struct hk_image *image,
                                 const VkImageMemoryBarrier2 *bar,
                                 uint32_t queue_family_index,
                                 bool *acquire_out)
{
   return hk_g17p_storage_classify_barrier_ex(st, image, bar,
                                              queue_family_index, false,
                                              acquire_out, NULL, NULL);
}

void
hk_g17p_storage_cmd_note_skipped_range(struct hk_cmd_buffer *cmd,
                                       struct hk_image *image,
                                       const VkImageSubresourceRange *range,
                                       bool reset_only)
{
   if (!cmd || !image || !range || !image->g17p_storage_decomp ||
       !image->planes[0].layout.compressed)
      return;
   if (!__atomic_load_n(&image->g17p_storage_view_created, __ATOMIC_ACQUIRE))
      return;

   const uint32_t base_mip = range->baseMipLevel;
   const uint32_t mip_count =
      vk_image_subresource_level_count(&image->vk, range);
   const uint32_t base_layer = range->baseArrayLayer;
   const uint32_t layer_count =
      vk_image_subresource_layer_count(&image->vk, range);
   if (!mip_count || !layer_count ||
       !image_range_has_compressed_level(image, base_mip, mip_count) ||
       hk_g17p_storage_cmd_is_clean(&cmd->g17p_storage, image, base_mip,
                                    mip_count, base_layer, layer_count))
      return;

   struct hk_g17p_storage_dirty_entry entry;
   if (make_dirty_entry(image, base_mip, mip_count, base_layer, layer_count,
                        &entry)) {
      entry.reset_only = reset_only;
      dynarray_add_entry(&cmd->g17p_storage.uncomp_writes, &entry);
   }
}

void
hk_g17p_storage_cmd_note_skipped_undef(struct hk_cmd_buffer *cmd,
                                       struct hk_image *image,
                                       const VkImageSubresourceRange *range)
{
   hk_g17p_storage_cmd_note_skipped_range(cmd, image, range, true);
}

void
hk_g17p_storage_cmd_note_skipped_barrier(struct hk_cmd_buffer *cmd,
                                         struct hk_image *image,
                                         const VkImageMemoryBarrier2 *bar,
                                         uint32_t queue_family_index)
{
   if (!cmd || !image || !bar || !image->g17p_storage_decomp ||
       !image->planes[0].layout.compressed)
      return;
   if (image->vk.sharing_mode == VK_SHARING_MODE_EXCLUSIVE &&
       bar->srcQueueFamilyIndex != bar->dstQueueFamilyIndex &&
       bar->dstQueueFamilyIndex != queue_family_index)
      return;

   if (bar->oldLayout == VK_IMAGE_LAYOUT_UNDEFINED) {
      if (bar->newLayout != VK_IMAGE_LAYOUT_UNDEFINED)
         hk_g17p_storage_cmd_note_skipped_range(cmd, image,
                                                &bar->subresourceRange, true);
      return;
   }

   if (bar->oldLayout == VK_IMAGE_LAYOUT_ZERO_INITIALIZED_EXT)
      return;

   if (bar->newLayout != VK_IMAGE_LAYOUT_GENERAL)
      return;

   if (barrier_needs_decompress(bar))
      hk_g17p_storage_cmd_note_skipped_range(cmd, image, &bar->subresourceRange,
                                             false);
}

static bool
memory_barrier_flushes_buf_alias(const VkMemoryBarrier2 *mb)
{
   const VkAccessFlags2 buf_alias_access =
      VK_ACCESS_2_MEMORY_WRITE_BIT | VK_ACCESS_2_SHADER_WRITE_BIT |
      VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT |
      VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_TRANSFER_READ_BIT |
      VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR |
      VK_ACCESS_2_TRANSFORM_FEEDBACK_WRITE_BIT_EXT |
      VK_ACCESS_2_TRANSFORM_FEEDBACK_COUNTER_WRITE_BIT_EXT;
   return (mb->dstAccessMask & buf_alias_access) != 0;
}

/* Whether a sparse image gets new contents. They land in memory that other
 * images may have, and no bind recorded which. */
static bool
dep_activates_sparse_image(const VkDependencyInfo *info)
{
   for (uint32_t i = 0; info && i < info->imageMemoryBarrierCount; ++i) {
      const VkImageMemoryBarrier2 *bar = &info->pImageMemoryBarriers[i];
      VK_FROM_HANDLE(hk_image, image, bar->image);
      if (image &&
          (image->vk.create_flags & VK_IMAGE_CREATE_SPARSE_BINDING_BIT) &&
          (bar->oldLayout == VK_IMAGE_LAYOUT_UNDEFINED ||
           bar->oldLayout == VK_IMAGE_LAYOUT_PREINITIALIZED ||
           bar->oldLayout == VK_IMAGE_LAYOUT_ZERO_INITIALIZED_EXT) &&
          bar->newLayout != bar->oldLayout)
         return true;
   }
   return false;
}

bool
hk_g17p_storage_dep_needs_buf_alias_flush(const struct hk_cmd_buffer *cmd,
                                          const VkDependencyInfo *info)
{
   if (!cmd || !info)
      return false;

   bool has_buf_alias = false;
   util_dynarray_foreach(&cmd->g17p_storage.dirty,
                         struct hk_g17p_storage_dirty_entry, e) {
      if (entry_has_buf_alias(e)) {
         has_buf_alias = true;
         break;
      }
   }
   if (!has_buf_alias && cmd->g17p_storage.dormant_dirty.size != 0) {
      util_dynarray_foreach(&cmd->g17p_storage.dormant_dirty,
                            struct hk_g17p_storage_dirty_entry, e) {
         if (e->image && entry_has_buf_alias(e)) {
            has_buf_alias = true;
            break;
         }
      }
   }
   if (!has_buf_alias) {
      for (unsigned i = 0; i < cmd->state.deferred_clear_count; ++i) {
         const struct hk_image *img = cmd->state.deferred_clear[i].image;
         if (img && img->g17p_storage_decomp &&
             hk_g17p_storage_image_may_alias_buffer(img)) {
            has_buf_alias = true;
            break;
         }
      }
   }
   if (!has_buf_alias)
      return false;

   if (dep_activates_sparse_image(info))
      return true;

   for (uint32_t i = 0; i < info->memoryBarrierCount; ++i) {
      if (memory_barrier_flushes_buf_alias(&info->pMemoryBarriers[i]))
         return true;
   }

   for (uint32_t i = 0; i < info->bufferMemoryBarrierCount; ++i) {
      const VkBufferMemoryBarrier2 *bb = &info->pBufferMemoryBarriers[i];
      VK_FROM_HANDLE(hk_buffer, buf, bb->buffer);
      if (!buf || !buf->vk.device_address)
         continue;
      const uint64_t b_lo = buf->vk.device_address + bb->offset;
      const uint64_t b_sz =
         bb->size == VK_WHOLE_SIZE ? (buf->vk.size - bb->offset) : bb->size;
      const uint64_t b_hi = b_lo + b_sz;
      util_dynarray_foreach(&cmd->g17p_storage.dirty,
                            struct hk_g17p_storage_dirty_entry, e) {
         if (entry_has_buf_alias(e) && e->va_lo < e->va_hi &&
             e->va_lo < b_hi && b_lo < e->va_hi)
            return true;
      }
      util_dynarray_foreach(&cmd->g17p_storage.dormant_dirty,
                            struct hk_g17p_storage_dirty_entry, e) {
         if (e->image && entry_has_buf_alias(e) && e->va_lo < e->va_hi &&
             e->va_lo < b_hi && b_lo < e->va_hi)
            return true;
      }
      for (unsigned k = 0; k < cmd->state.deferred_clear_count; ++k) {
         const struct hk_image *img = cmd->state.deferred_clear[k].image;
         if (!img || !img->g17p_storage_decomp ||
             !hk_g17p_storage_image_may_alias_buffer(img))
            continue;
         uint64_t va_lo = 0, va_hi = 0;
         hk_image_va_range(img, &va_lo, &va_hi);
         if (va_lo < va_hi && va_lo < b_hi && b_lo < va_hi)
            return true;
      }
   }

   return false;
}

void
hk_g17p_storage_cmd_note_barrier(struct hk_cmd_buffer *cmd,
                                 const VkDependencyInfo *info)
{
   if (!cmd || !info)
      return;

   struct hk_device *dev =
      cmd->vk.base.device ? hk_cmd_buffer_device(cmd) : NULL;
   if (dev && !dev->g17p_storage_decomp.enabled)
      return;

   for (uint32_t i = 0; i < info->imageMemoryBarrierCount; ++i) {
      const VkImageMemoryBarrier2 *bar = &info->pImageMemoryBarriers[i];
      VK_FROM_HANDLE(hk_image, image, bar->image);
      if (!image)
         continue;

      /* Any image transitioning out of UNDEFINED or ZERO_INITIALIZED activates
       * this handle over its VA range (disjoint-lifetime memory reuse does not
       * require VK_IMAGE_CREATE_ALIAS_BIT); evict any OTHER overlapping
       * g17p_storage_decomp image so a later lazy decompress never writes
       * stale tiles into the newly activated image's memory. */
      const bool from_undef =
         bar->oldLayout == VK_IMAGE_LAYOUT_UNDEFINED &&
         bar->newLayout != VK_IMAGE_LAYOUT_UNDEFINED;
      const bool from_preinit =
         bar->oldLayout == VK_IMAGE_LAYOUT_PREINITIALIZED &&
         bar->newLayout != VK_IMAGE_LAYOUT_PREINITIALIZED &&
         bar->newLayout != VK_IMAGE_LAYOUT_UNDEFINED;
      const bool from_zero =
         bar->oldLayout == VK_IMAGE_LAYOUT_ZERO_INITIALIZED_EXT &&
         bar->newLayout != VK_IMAGE_LAYOUT_ZERO_INITIALIZED_EXT &&
         bar->newLayout != VK_IMAGE_LAYOUT_UNDEFINED;
      if (from_undef || from_preinit || from_zero) {
         uint64_t va_lo = 0, va_hi = 0;
         hk_image_va_range(image, &va_lo, &va_hi);
         if (va_lo < va_hi)
            hk_g17p_storage_cmd_evict_alias_va(cmd, va_lo, va_hi, image);
      }

      /* If an admitted image transitions out of UNDEFINED while dormant (no
       * own STORAGE_BIT VkImageView yet), remember the skipped metadata reset
       * so a late STORAGE_BIT VkImageView initializes metadata to
       * tile_uncompressed before any direct storage shader write. */
      struct hk_storage_meta *img_meta = image_meta(image);
      const bool no_own_view =
         !__atomic_load_n(&image->g17p_storage_view_created,
                          __ATOMIC_ACQUIRE) ||
         (img_meta && __atomic_load_n(&img_meta->has_own_storage_view,
                                      __ATOMIC_ACQUIRE) == 0u);
      if (from_undef && image->g17p_storage_decomp &&
          image->planes[0].layout.compressed && no_own_view) {
         const VkImageSubresourceRange *range = &bar->subresourceRange;
         struct hk_g17p_storage_dirty_entry entry;
         if (make_dirty_entry(
                image, range->baseMipLevel,
                vk_image_subresource_level_count(&image->vk, range),
                range->baseArrayLayer,
                vk_image_subresource_layer_count(&image->vk, range), &entry)) {
            entry.reset_only = true;
            entry.covered_by_intra_cb = false;
            const uint32_t gen =
               dev ? __atomic_load_n(&dev->g17p_storage_decomp.storage_view_gen,
                                     __ATOMIC_ACQUIRE)
                   : 0;
            if (cmd->g17p_storage.dormant_dirty.size == 0)
               cmd->g17p_storage.checked_view_gen = gen;
            dynarray_add_entry(&cmd->g17p_storage.dormant_dirty, &entry);
            cmd->g17p_storage.dormant_untracked = true;
            if (cmd->current_cs.cs)
               cmd->g17p_storage.dormant_open_cs = cmd->current_cs.cs;
         }
      }

      if (image->g17p_storage_decomp)
         cmd_note_layout(&cmd->g17p_storage, image, bar);

      if (dev && image->g17p_storage_decomp) {
         const bool srv_layout =
            bar->newLayout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL ||
            bar->newLayout == VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL;
         const bool unified_srv =
            bar->oldLayout == VK_IMAGE_LAYOUT_GENERAL &&
            bar->newLayout == VK_IMAGE_LAYOUT_GENERAL &&
            (bar->dstAccessMask & (VK_ACCESS_2_SHADER_SAMPLED_READ_BIT |
                                   VK_ACCESS_2_SHADER_READ_BIT)) != 0 &&
            !(bar->dstAccessMask & (VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
                                    VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
                                    VK_ACCESS_2_SHADER_WRITE_BIT |
                                    VK_ACCESS_2_MEMORY_WRITE_BIT |
                                    VK_ACCESS_2_MEMORY_READ_BIT));
         if (srv_layout || unified_srv)
            p_atomic_inc(&dev->g17p_storage_decomp.stats.skipped_srv);
      }
   }

   /* Wildcard D3D12 aliasing barriers (pResourceAfter == NULL) translate to
    * VkMemoryBarrier2 carrying MEMORY_WRITE in dstAccessMask without naming
    * the newly activated alias in pImageMemoryBarriers. Unhide any private
    * detached image-only aliased targets so a subsequent storage write through
    * the unnamed alias flushes them first instead of racing with a late
    * decompress. */
   bool wildcard_alias_barrier = false;
   const VkAccessFlags2 wildcard_src_mask =
      VK_ACCESS_2_MEMORY_WRITE_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
      VK_ACCESS_2_TRANSFER_WRITE_BIT;
   for (uint32_t i = 0; i < info->memoryBarrierCount; ++i) {
      const VkMemoryBarrier2 *mb = &info->pMemoryBarriers[i];
      if ((mb->srcAccessMask & wildcard_src_mask) &&
          (mb->dstAccessMask & VK_ACCESS_2_MEMORY_WRITE_BIT)) {
         wildcard_alias_barrier = true;
         break;
      }
   }
   if (wildcard_alias_barrier) {
      struct hk_g17p_storage_cmd_state *st = &cmd->g17p_storage;
      util_dynarray_foreach(&st->dirty, struct hk_g17p_storage_dirty_entry, e) {
         struct hk_storage_meta *m = image_meta(e->image);
         if (m && __atomic_load_n(&m->has_non_consistent_image_alias,
                                  __ATOMIC_ACQUIRE) != 0u)
            e->layout_hidden = false;
      }
      util_dynarray_foreach(&st->uses, struct hk_g17p_storage_use, u) {
         struct hk_storage_meta *m = image_meta(u->image);
         if (m &&
             __atomic_load_n(&m->has_non_consistent_image_alias,
                             __ATOMIC_ACQUIRE) != 0u &&
             u->rendered && !u->clean) {
            u->exposed = true;
            st->any_use_exposed = true;
         }
      }
      if (!st->uses_storage_shader)
         st->expose_aliased_hidden_before_storage = true;
      else
         st->expose_aliased_hidden_after = true;
   }
}

void
hk_g17p_storage_cmd_note_initial_transition(struct hk_cmd_buffer *cmd,
                                            struct hk_image *image,
                                            uint32_t base_mip,
                                            uint32_t base_layer,
                                            uint32_t layer_count,
                                            VkImageLayout new_layout)
{
   if (!cmd || !image || !image->g17p_storage_decomp ||
       layout_hides_storage(new_layout))
      return;

   struct hk_device *dev =
      cmd->vk.base.device ? hk_cmd_buffer_device(cmd) : NULL;
   if (dev && !dev->g17p_storage_decomp.enabled)
      return;

   struct hk_g17p_storage_dirty_entry range;
   if (!make_dirty_entry(image, base_mip, 1, base_layer, layer_count, &range))
      return;

   struct hk_g17p_storage_cmd_state *st = &cmd->g17p_storage;
   dynarray_set_layout_hidden(&st->dirty, &range, false);
   dynarray_add_entry(&st->exposing, &range);

   struct hk_g17p_storage_use *u = cmd_find_use(st, image);
   if (!u && __atomic_load_n(image_demoted(image), __ATOMIC_ACQUIRE))
      u = cmd_get_use(st, image);
   if (u && !u->clean) {
      u->exposed = true;
      st->any_use_exposed = true;
   }
}

static struct hk_cs *
storage_target_cs(const struct hk_cmd_buffer *cmd, unsigned target)
{
   return (target & AGX_PREGFX)    ? cmd->current_cs.pre_gfx
          : (target & AGX_POSTGFX) ? cmd->current_cs.post_gfx
                                   : cmd->current_cs.cs;
}

/* The plain strong flush an AGX_BARRIER_ALL launch ends in. */
static void
storage_batch_flush(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (!cs || !hk_cdm_visibility_flush_needed(dev, cs, false))
      return;

   hk_cdm_ensure_flush_space(cmd, cs);
   if (!vk_command_buffer_has_error(&cmd->vk))
      hk_cdm_visibility_flush(dev, cs, false);
}

/* Launch one level. Launches that touch separate levels, layers or images run
 * side by side (hk_storage_batch.h), and the caller flushes behind the last. */
static bool
emit_layout_level(struct hk_cmd_buffer *cmd, struct hk_storage_batch *batch,
                  VkImageType image_type, const struct ail_layout *layout,
                  uint64_t base, uint32_t level, uint32_t base_layer,
                  uint32_t layer_count, bool reset_only, unsigned target)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const struct hk_storage_batch_op op = {
      .layout = layout,
      .base = base,
      .level = level,
      .layer = base_layer,
      .layer_count = layer_count,
   };

   /* The batch compares addresses, which tells nothing about memory that may
    * be mapped at a second one. */
   const bool overlap =
      agx_chip_elide_app_dispatch_barrier(dev->dev.chip) &&
      hk_cdm_flush_recorded(dev) && !HK_PERF(dev, FULLCDMBARRIER) &&
      !hk_cmd_alias_scope(cmd);
   const bool first = batch->count == 0;
   const bool disjoint = hk_storage_batch_add(batch, &op);

   struct hk_cs *target_cs = storage_target_cs(cmd, target);
   if (!disjoint || (!overlap && !first))
      storage_batch_flush(cmd, target_cs);

   /* The first launch keeps the ordering record of whatever precedes it: clear
    * overlap_precomp_end before launch 0 so it cannot rewind an unrelated prior
    * launch, while passing AGX_BARRIER_OVERLAP on every launch so AGX3D (G18)
    * also sets overlap_precomp_end on launch 0 and overlaps the batch. */
   if (overlap && (first || !disjoint) && target_cs)
      target_cs->overlap_precomp_end = NULL;

   const unsigned barrier = overlap ? AGX_BARRIER_OVERLAP : AGX_BARRIER_ALL;
   if (!hk_agx3_decompress_layout_level(cmd, image_type, layout, base, level,
                                        base_layer, layer_count, reset_only,
                                        barrier | target) ||
       vk_command_buffer_has_error(&cmd->vk))
      return false;

   return true;
}

static bool
emit_layout_entry(struct hk_cmd_buffer *cmd, struct hk_storage_batch *batch,
                  VkImageType image_type, const struct ail_layout *layout,
                  uint64_t base, uint32_t base_mip, uint32_t mip_count,
                  uint32_t base_layer, uint32_t layer_count,
                  bool reset_only, unsigned target, bool *emitted_out)
{
   if (emitted_out)
      *emitted_out = false;

   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   bool any = false;

   for (uint32_t l = 0; l < mip_count; ++l) {
      const uint32_t level = base_mip + l;
      if (!ail_is_level_logically_compressed(layout, level))
         continue;
      if (!emit_layout_level(cmd, batch, image_type, layout, base, level,
                             base_layer, layer_count, reset_only, target)) {
         if (!vk_command_buffer_has_error(&cmd->vk))
            vk_command_buffer_set_error(&cmd->vk, VK_ERROR_UNKNOWN);
         return false;
      }
      any = true;
   }

   if (any) {
      struct hk_cs *cs = storage_target_cs(cmd, target);
      if (cs && agx_chip_uses_attachment_hints(dev->dev.chip)) {
         if (!layout->metadata_detached || !reset_only)
            hk_drm_attachment_set_add(&cs->compute_attachments, base,
                                      layout->size_B);
         if (layout->metadata_detached)
            hk_drm_attachment_set_add(
               &cs->compute_attachments, base + layout->metadata_offset_B,
               (uint64_t)layout->compression_layer_stride_B * layout->depth_px);
      }
      if (reset_only)
         p_atomic_inc(&dev->g17p_storage_decomp.stats.resets);
      else
         p_atomic_inc(&dev->g17p_storage_decomp.stats.decompresses);
   }

   if (emitted_out)
      *emitted_out = any;
   return true;
}

void
hk_g17p_storage_batch_end(struct hk_cmd_buffer *cmd,
                          struct hk_storage_batch *batch)
{
   if (batch->count)
      storage_batch_flush(cmd, cmd->current_cs.cs);
   batch->count = 0;
}

bool
hk_g17p_storage_emit_image_range(struct hk_cmd_buffer *cmd,
                                 struct hk_storage_batch *batch,
                                 struct hk_image *image,
                                 const VkImageSubresourceRange *range,
                                 bool reset_only)
{
   if (!image || !image->g17p_storage_decomp || !image->planes[0].layout.compressed)
      return false;

   const uint32_t base_mip = range->baseMipLevel;
   const uint32_t mip_count =
      vk_image_subresource_level_count(&image->vk, range);
   const uint32_t base_layer = range->baseArrayLayer;
   const uint32_t layer_count =
      vk_image_subresource_layer_count(&image->vk, range);
   const uint64_t base = hk_image_base_address(image, 0);
   if (!base || !mip_count || !layer_count) {
      if (!base && mip_count && layer_count &&
          image_range_has_compressed_level(image, base_mip, mip_count) &&
          !vk_command_buffer_has_error(&cmd->vk))
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_UNKNOWN);
      return false;
   }

   /* An alias ended the contents, so there is nothing to decompress. */
   struct hk_g17p_storage_dirty_entry whole;
   if (!reset_only &&
       make_dirty_entry(image, base_mip, mip_count, base_layer, layer_count,
                        &whole) &&
       meta_ranges_cover(&cmd->g17p_storage.stale_meta, image_meta(image),
                         &whole))
      reset_only = true;

   bool emitted = false;
   if (!emit_layout_entry(cmd, batch, image->vk.image_type,
                          &image->planes[0].layout, base, base_mip, mip_count,
                          base_layer, layer_count, reset_only, 0, &emitted))
      return false;

   if (emitted && !reset_only) {
      struct hk_g17p_storage_dirty_entry dec;
      if (make_dirty_entry(image, base_mip, mip_count, base_layer, layer_count,
                           &dec)) {
         util_dynarray_append_typed(&cmd->g17p_storage.decompresses,
                                    struct hk_g17p_storage_dirty_entry, dec);
      }
   }

   hk_g17p_storage_cmd_mark_clean(cmd, image, base_mip, mip_count,
                                  base_layer, layer_count);
   return emitted;
}

/* Reset the detached metadata of images that lost their tiles to an alias. This
 * writes none of the alias's memory. `submit_only` ranges (images without an
 * own STORAGE_BIT view) are skipped in-CB and left for submit-time dormancy. */
static bool
cmd_flush_stale_meta(struct hk_cmd_buffer *cmd, struct hk_storage_batch *batch,
                     unsigned target)
{
   struct hk_g17p_storage_cmd_state *st = &cmd->g17p_storage;
   if (!cmd_has_active_stale_meta(st))
      return false;

   struct util_dynarray to_reset = st->stale_meta;
   st->stale_meta = UTIL_DYNARRAY_INIT;

   bool emitted = false;
   util_dynarray_foreach(&to_reset, struct hk_storage_meta_range, r) {
      if (r->submit_only) {
         util_dynarray_append_typed(&st->stale_meta,
                                    struct hk_storage_meta_range, *r);
         continue;
      }
      const struct hk_storage_meta *meta = r->meta;
      if (meta->bo)
         hk_cmd_buffer_retain_bo(cmd, meta->bo);
      bool range_emitted = false;
      if (emit_layout_entry(cmd, batch, meta->image_type, &meta->layout,
                            meta->base_addr, r->range.base_mip,
                            r->range.mip_count, r->range.base_layer,
                            r->range.layer_count, true, target,
                            &range_emitted)) {
         emitted |= range_emitted;
         meta_ranges_add(&st->clean_meta, r);
      } else {
         meta_ranges_add(&st->stale_meta, r);
      }
   }
   util_dynarray_fini(&to_reset);
   return emitted;
}

static bool
buf_alias_entry_matches_dep(const struct hk_g17p_storage_dirty_entry *e,
                            bool flush_all_buf_alias,
                            const VkDependencyInfo *info)
{
   if (!entry_has_buf_alias(e))
      return false;
   if (flush_all_buf_alias)
      return true;
   if (!info || e->va_lo >= e->va_hi)
      return false;
   for (uint32_t b = 0; b < info->bufferMemoryBarrierCount; ++b) {
      const VkBufferMemoryBarrier2 *bb = &info->pBufferMemoryBarriers[b];
      VK_FROM_HANDLE(hk_buffer, buf, bb->buffer);
      if (!buf || !buf->vk.device_address)
         continue;
      const uint64_t b_lo = buf->vk.device_address + bb->offset;
      const uint64_t b_sz =
         bb->size == VK_WHOLE_SIZE ? (buf->vk.size - bb->offset) : bb->size;
      const uint64_t b_hi = b_lo + b_sz;
      if (e->va_lo < b_hi && b_lo < e->va_hi)
         return true;
   }
   return false;
}

void
hk_g17p_storage_flush_buf_alias_dirty(struct hk_cmd_buffer *cmd,
                                      struct hk_storage_batch *batch,
                                      const VkDependencyInfo *info)
{
   if (!cmd)
      return;

   struct hk_device *dev =
      cmd->vk.base.device ? hk_cmd_buffer_device(cmd) : NULL;
   if (dev && !dev->g17p_storage_decomp.enabled)
      return;

   cmd_promote_dormant_if_needed(cmd);
   if (cmd->g17p_storage.dirty.size == 0 &&
       cmd->g17p_storage.dormant_dirty.size == 0)
      return;

   bool flush_all_buf_alias = dep_activates_sparse_image(info);
   for (uint32_t i = 0; info && i < info->memoryBarrierCount; ++i) {
      if (memory_barrier_flushes_buf_alias(&info->pMemoryBarriers[i])) {
         flush_all_buf_alias = true;
         break;
      }
   }

   struct util_dynarray to_flush = UTIL_DYNARRAY_INIT;
   if (cmd->g17p_storage.dirty.size != 0) {
      struct hk_g17p_storage_dirty_entry *items = cmd->g17p_storage.dirty.data;
      const size_t count = util_dynarray_num_elements(
         &cmd->g17p_storage.dirty, struct hk_g17p_storage_dirty_entry);
      size_t out = 0;
      for (size_t i = 0; i < count; ++i) {
         struct hk_g17p_storage_dirty_entry e = items[i];
         if (buf_alias_entry_matches_dep(&e, flush_all_buf_alias, info))
            dynarray_add_entry(&to_flush, &e);
         else
            items[out++] = e;
      }
      cmd->g17p_storage.dirty.size =
         out * sizeof(struct hk_g17p_storage_dirty_entry);
   }
   if (cmd->g17p_storage.dormant_dirty.size != 0) {
      struct hk_g17p_storage_dirty_entry *items =
         cmd->g17p_storage.dormant_dirty.data;
      const size_t count = util_dynarray_num_elements(
         &cmd->g17p_storage.dormant_dirty, struct hk_g17p_storage_dirty_entry);
      size_t out = 0;
      for (size_t i = 0; i < count; ++i) {
         struct hk_g17p_storage_dirty_entry e = items[i];
         if (buf_alias_entry_matches_dep(&e, flush_all_buf_alias, info))
            dynarray_add_entry(&to_flush, &e);
         else
            items[out++] = e;
      }
      cmd->g17p_storage.dormant_dirty.size =
         out * sizeof(struct hk_g17p_storage_dirty_entry);
      if (cmd->g17p_storage.dormant_dirty.size == 0) {
         cmd->g17p_storage.dormant_untracked = false;
         cmd->g17p_storage.dormant_open_cs = NULL;
      }
   }

   for (unsigned pass = 0; pass < 2; ++pass) {
      const bool want_reset_only = (pass == 1);
      util_dynarray_foreach(&to_flush, struct hk_g17p_storage_dirty_entry, e) {
         if (e->reset_only != want_reset_only)
            continue;
         const uint64_t base = hk_image_base_address(e->image, 0);
         bool entry_emitted = false;
         if (base && emit_layout_entry(cmd, batch, e->image->vk.image_type,
                                       &e->image->planes[0].layout, base,
                                       e->base_mip, e->mip_count,
                                       e->base_layer, e->layer_count,
                                       e->reset_only, 0,
                                       &entry_emitted)) {
            if (entry_emitted && !e->reset_only) {
               util_dynarray_append_typed(&cmd->g17p_storage.decompresses,
                                          struct hk_g17p_storage_dirty_entry,
                                          *e);
            }
            hk_g17p_storage_cmd_mark_clean(cmd, e->image, e->base_mip,
                                           e->mip_count, e->base_layer,
                                           e->layer_count);
         } else {
            if (!vk_command_buffer_has_error(&cmd->vk))
               vk_command_buffer_set_error(&cmd->vk, VK_ERROR_UNKNOWN);
            dynarray_add_entry(&cmd->g17p_storage.dirty, e);
         }
      }
   }
   util_dynarray_fini(&to_flush);
}

static bool
cmd_has_g17p_storage_deferred_clear(const struct hk_cmd_buffer *cmd)
{
   for (unsigned i = 0; i < cmd->state.deferred_clear_count; ++i) {
      const struct hk_deferred_clear *e = &cmd->state.deferred_clear[i];
      if (e->image && e->image->g17p_storage_decomp &&
          !hk_deferred_clear_can_retain_across_compute(cmd, e))
         return true;
   }
   return false;
}

static void
cmd_record_dormant_intra_cb(struct hk_cmd_buffer *cmd, bool is_gfx)
{
   struct hk_g17p_storage_cmd_state *st = &cmd->g17p_storage;
   bool has_untracked_stale = false;
   util_dynarray_foreach(&st->stale_meta, struct hk_storage_meta_range, r) {
      if (r->submit_only && !r->covered_by_intra_cb && r->meta &&
          r->meta->image) {
         has_untracked_stale = true;
         break;
      }
   }
   if ((st->dormant_dirty.size == 0 || !st->dormant_untracked) &&
       !has_untracked_stale)
      return;

   struct hk_cs *after_cs = NULL;
   const bool list_valid = cmd->control_streams.next != NULL;

   if (!is_gfx) {
      /* If a dormant CDM write (e.g. fast clear or meta copy) is still open in
       * current_cs.cs, close it so this storage shader starts in a strictly
       * later control stream. Normal render-pass writes are VDM streams and do
       * not trigger this split. */
      if (cmd->current_cs.cs && cmd->current_cs.cs == st->dormant_open_cs) {
         hk_cmd_buffer_end_compute(cmd);
         st->dormant_open_cs = NULL;
      }
      if (cmd->current_cs.cs && list_valid) {
         if (cmd->current_cs.cs->node.prev != &cmd->control_streams)
            after_cs = list_entry(cmd->current_cs.cs->node.prev, struct hk_cs,
                                  node);
      } else if (list_valid && !list_is_empty(&cmd->control_streams)) {
         after_cs = list_last_entry(&cmd->control_streams, struct hk_cs, node);
      }
   } else {
      struct hk_cs *target =
         cmd->current_cs.pre_gfx ? cmd->current_cs.pre_gfx : cmd->current_cs.gfx;
      if (target && list_valid) {
         if (target->node.prev != &cmd->control_streams)
            after_cs = list_entry(target->node.prev, struct hk_cs, node);
      } else if (list_valid && !list_is_empty(&cmd->control_streams)) {
         after_cs = list_last_entry(&cmd->control_streams, struct hk_cs, node);
      }
   }

   util_dynarray_foreach(&st->dormant_dirty, struct hk_g17p_storage_dirty_entry,
                         e) {
      if (e->covered_by_intra_cb)
         continue;

      bool dup = false;
      util_dynarray_foreach(&st->dormant_intra_cb,
                            struct hk_g17p_storage_intra_cb_entry, prev) {
         if (prev->after_cs == after_cs && entry_covers(&prev->entry, e) &&
             (!prev->entry.reset_only || e->reset_only)) {
            dup = true;
            break;
         }
      }
      if (!dup) {
         if (after_cs)
            after_cs->g17p_storage_no_merge = true;
         util_dynarray_append_typed(&st->dormant_intra_cb,
                                    struct hk_g17p_storage_intra_cb_entry,
                                    ((struct hk_g17p_storage_intra_cb_entry){
                                       .entry = *e,
                                       .after_cs = after_cs,
                                    }));
      }
      e->covered_by_intra_cb = true;
   }
   st->dormant_untracked = false;

   if (has_untracked_stale) {
      util_dynarray_foreach(&st->stale_meta, struct hk_storage_meta_range, r) {
         if (!r->submit_only || r->covered_by_intra_cb || !r->meta ||
             !r->meta->image)
            continue;
         struct hk_g17p_storage_dirty_entry entry;
         if (!make_dirty_entry(r->meta->image, r->range.base_mip,
                               r->range.mip_count, r->range.base_layer,
                               r->range.layer_count, &entry))
            continue;
         entry.reset_only = true;
         bool dup = false;
         util_dynarray_foreach(&st->dormant_intra_cb,
                               struct hk_g17p_storage_intra_cb_entry, prev) {
            if (prev->after_cs == after_cs &&
                entry_covers(&prev->entry, &entry)) {
               dup = true;
               break;
            }
         }
         if (!dup) {
            if (after_cs)
               after_cs->g17p_storage_no_merge = true;
            util_dynarray_append_typed(
               &st->dormant_intra_cb, struct hk_g17p_storage_intra_cb_entry,
               ((struct hk_g17p_storage_intra_cb_entry){
                  .entry = entry,
                  .after_cs = after_cs,
               }));
         }
         r->covered_by_intra_cb = true;
      }
   }
}

/* Take the entries that a storage shader could reach. An image in a layout
 * that hides it stays compressed: the barrier to one that does not either
 * decompresses it or exposes its entries here. */
static struct util_dynarray
cmd_take_exposed_dirty(struct hk_g17p_storage_cmd_state *st)
{
   struct util_dynarray taken = UTIL_DYNARRAY_INIT;
   struct hk_g17p_storage_dirty_entry *items = st->dirty.data;
   const size_t count =
      util_dynarray_num_elements(&st->dirty, struct hk_g17p_storage_dirty_entry);
   size_t out = 0;
   for (size_t i = 0; i < count; ++i) {
      const struct hk_g17p_storage_dirty_entry e = items[i];
      if (entry_is_hidden(&e))
         items[out++] = e;
      else
         util_dynarray_append_typed(&taken, struct hk_g17p_storage_dirty_entry,
                                    e);
   }
   st->dirty.size = out * sizeof(struct hk_g17p_storage_dirty_entry);
   return taken;
}

void
hk_g17p_storage_flush_dirty_compute(struct hk_cmd_buffer *cmd)
{
   if (!cmd)
      return;

   struct hk_device *dev =
      cmd->vk.base.device ? hk_cmd_buffer_device(cmd) : NULL;
   if (dev && !dev->g17p_storage_decomp.enabled)
      return;

   cmd_note_storage_shader(&cmd->g17p_storage);
   cmd_promote_dormant_if_needed(cmd);

   if (!hk_g17p_storage_cmd_needs_flush(&cmd->g17p_storage) &&
       !cmd_has_g17p_storage_deferred_clear(cmd)) {
      cmd_record_dormant_intra_cb(cmd, false);
      return;
   }

   if (cmd->state.deferred_clear_count) {
      hk_flush_deferred_clears_for_compute_no_carry(cmd);
      cmd_promote_dormant_if_needed(cmd);
   }

   struct util_dynarray to_flush = cmd_take_exposed_dirty(&cmd->g17p_storage);
   if (to_flush.size == 0 && !cmd_has_active_stale_meta(&cmd->g17p_storage)) {
      cmd_record_dormant_intra_cb(cmd, false);
      return;
   }

   if (cmd->state.deferred_clear_count) {
      bool overlaps_dc = false;
      util_dynarray_foreach(&to_flush, struct hk_g17p_storage_dirty_entry, e) {
         if (hk_deferred_clears_overlap_image(cmd, e->image)) {
            overlaps_dc = true;
            break;
         }
      }
      if (overlaps_dc)
         hk_flush_deferred_clears(cmd);
   }

   hk_cmd_buffer_end_compute(cmd);
   hk_sync_barrier(cmd, HK_SYNC_ALL, HK_SYNC_COMPUTE);

   const bool saved_dc_retain = cmd->state.deferred_clear_compute_retain;
   cmd->state.deferred_clear_compute_retain = true;
   struct hk_storage_batch batch = {0};
   bool emitted = false;
   for (unsigned pass = 0; pass < 2; ++pass) {
      const bool want_reset_only = (pass == 1);
      util_dynarray_foreach(&to_flush, struct hk_g17p_storage_dirty_entry, e) {
         if (e->reset_only != want_reset_only)
            continue;
         const uint64_t base = hk_image_base_address(e->image, 0);
         bool entry_emitted = false;
         if (base && emit_layout_entry(cmd, &batch, e->image->vk.image_type,
                                       &e->image->planes[0].layout, base,
                                       e->base_mip, e->mip_count,
                                       e->base_layer, e->layer_count,
                                       e->reset_only, 0,
                                       &entry_emitted)) {
            emitted |= entry_emitted;
            if (entry_emitted && !e->reset_only) {
               util_dynarray_append_typed(&cmd->g17p_storage.decompresses,
                                          struct hk_g17p_storage_dirty_entry,
                                          *e);
            }
            struct hk_g17p_storage_dirty_entry clean_e = *e;
            clean_e.reset_only = false;
            dynarray_add_entry(&cmd->g17p_storage.clean, &clean_e);
            dynarray_add_entry(&cmd->g17p_storage.clean_after, &clean_e);
         } else {
            if (!vk_command_buffer_has_error(&cmd->vk))
               vk_command_buffer_set_error(&cmd->vk, VK_ERROR_UNKNOWN);
            dynarray_add_entry(&cmd->g17p_storage.dirty, e);
         }
      }
   }
   emitted |= cmd_flush_stale_meta(cmd, &batch, 0);
   cmd->state.deferred_clear_compute_retain = saved_dc_retain;
   util_dynarray_fini(&to_flush);

   if (emitted && cmd->current_cs.cs) {
      struct hk_cs *cs = cmd->current_cs.cs;
      const bool alias_scope = hk_cmd_alias_scope(cmd);
      if (hk_cdm_visibility_flush_needed(dev, cs, alias_scope)) {
         hk_cdm_ensure_flush_space(cmd, cs);
         if (!vk_command_buffer_has_error(&cmd->vk))
            hk_cdm_visibility_flush(dev, cs, alias_scope);
      }
      hk_cmd_buffer_end_compute(cmd);
      hk_sync_after_stream(cmd, cs, HK_SYNC_ALL);
      cmd->pass_merge.valid = false;
      cmd->render_pack.tail_open = false;
      cmd->render_pack.tail_why = "storage decompress";
      cmd->g17p_cs_fast.valid = false;
   }

   cmd_record_dormant_intra_cb(cmd, false);
}

void
hk_g17p_storage_flush_dirty_gfx(struct hk_cmd_buffer *cmd)
{
   if (!cmd)
      return;

   struct hk_device *dev =
      cmd->vk.base.device ? hk_cmd_buffer_device(cmd) : NULL;
   if (dev && !dev->g17p_storage_decomp.enabled)
      return;

   cmd_note_storage_shader(&cmd->g17p_storage);
   cmd_promote_dormant_if_needed(cmd);

   struct util_dynarray to_flush = cmd_take_exposed_dirty(&cmd->g17p_storage);
   if (to_flush.size == 0 && !cmd_has_active_stale_meta(&cmd->g17p_storage)) {
      cmd_record_dormant_intra_cb(cmd, true);
      return;
   }

   cmd->state.g17p_storage_decomp_recording = true;
   if (cmd->current_cs.pre_gfx)
      hk_sync_pre_gfx_wait_all(cmd, cmd->current_cs.pre_gfx);

   struct hk_storage_batch batch = {0};
   bool emitted = false;
   for (unsigned pass = 0; pass < 2; ++pass) {
      const bool want_reset_only = (pass == 1);
      util_dynarray_foreach(&to_flush, struct hk_g17p_storage_dirty_entry, e) {
         if (e->reset_only != want_reset_only)
            continue;
         const uint64_t base = hk_image_base_address(e->image, 0);
         bool entry_emitted = false;
         if (base && emit_layout_entry(cmd, &batch, e->image->vk.image_type,
                                       &e->image->planes[0].layout, base,
                                       e->base_mip, e->mip_count,
                                       e->base_layer, e->layer_count,
                                       e->reset_only, AGX_PREGFX,
                                       &entry_emitted)) {
            emitted |= entry_emitted;
            if (entry_emitted && !e->reset_only) {
               util_dynarray_append_typed(&cmd->g17p_storage.decompresses,
                                          struct hk_g17p_storage_dirty_entry,
                                          *e);
            }
            struct hk_g17p_storage_dirty_entry clean_e = *e;
            clean_e.reset_only = false;
            dynarray_add_entry(&cmd->g17p_storage.clean, &clean_e);
            dynarray_add_entry(&cmd->g17p_storage.clean_after, &clean_e);
         } else {
            if (!vk_command_buffer_has_error(&cmd->vk))
               vk_command_buffer_set_error(&cmd->vk, VK_ERROR_UNKNOWN);
            dynarray_add_entry(&cmd->g17p_storage.dirty, e);
         }
      }
   }
   util_dynarray_fini(&to_flush);
   emitted |= cmd_flush_stale_meta(cmd, &batch, AGX_PREGFX);
   cmd->state.g17p_storage_decomp_recording = false;

   if (emitted && cmd->current_cs.pre_gfx) {
      struct hk_cs *pre_gfx = cmd->current_cs.pre_gfx;
      const bool alias_scope = hk_cmd_alias_scope(cmd);
      if (hk_cdm_visibility_flush_needed(dev, pre_gfx, alias_scope)) {
         hk_cdm_ensure_flush_space(cmd, pre_gfx);
         if (!vk_command_buffer_has_error(&cmd->vk))
            hk_cdm_visibility_flush(dev, pre_gfx, alias_scope);
      }
      /* Ensure later passes that read this image without an app barrier from
       * pre_gfx (e.g. concurrent read-only imageLoad vs sampled pass) wait
       * until in-place decompression completes. */
      hk_sync_after_stream(cmd, pre_gfx, HK_SYNC_ALL);
   }

   cmd_record_dormant_intra_cb(cmd, true);
}

static bool
entry_producer_retired(struct hk_device *dev,
                       const struct hk_g17p_storage_dirty_entry *e)
{
   if (!e->producer_queue || e->producer_point == 0)
      return true;
   if (e->producer_point == UINT64_MAX)
      return false;
   if (p_atomic_read(&e->producer_queue->drm.signalled_value) >=
       e->producer_point)
      return true;
   if (dev && dev->dev.fd > 0 && e->producer_queue->drm.syncobj) {
      uint64_t queried = 0;
      if (!drmSyncobjQuery2(dev->dev.fd, &e->producer_queue->drm.syncobj,
                            &queried, 1, 0) &&
          queried >= e->producer_point) {
         hk_queue_note_signalled(e->producer_queue, queried);
         return true;
      }
   }
   return false;
}

static void
queue_clock_merge(struct util_dynarray *clocks,
                  const struct hk_g17p_storage_queue_clock *src)
{
   if (!src->queue)
      return;
   util_dynarray_foreach(clocks, struct hk_g17p_storage_queue_clock, dst) {
      if (dst->queue == src->queue && dst->queue_id == src->queue_id) {
         if (src->point != 0 && src->point != UINT64_MAX &&
             src->point > dst->point)
            dst->point = src->point;
         if (src->submit_id > dst->submit_id)
            dst->submit_id = src->submit_id;
         return;
      }
   }
   struct hk_g17p_storage_queue_clock copy = *src;
   if (copy.point == UINT64_MAX)
      copy.point = 0;
   util_dynarray_append_typed(clocks, struct hk_g17p_storage_queue_clock, copy);
}

static void
dev_prune_sync_signals(struct hk_g17p_storage_dev_state *dev_st)
{
   if (!dev_st || dev_st->sync_signals.size == 0)
      return;

   if (dev_st->dirty.size == 0 && dev_st->dormant.size == 0 &&
       dev_st->inflight.size == 0) {
      dev_clear_sync_signals(dev_st);
      return;
   }

   struct hk_g17p_storage_sync_signal *sigs = dev_st->sync_signals.data;
   const size_t count = util_dynarray_num_elements(
      &dev_st->sync_signals, struct hk_g17p_storage_sync_signal);
   size_t out = 0;

   for (size_t i = 0; i < count; ++i) {
      struct hk_g17p_storage_queue_clock *clks = sigs[i].clocks.data;
      const size_t ccount = util_dynarray_num_elements(
         &sigs[i].clocks, struct hk_g17p_storage_queue_clock);
      size_t cout = 0;
      for (size_t k = 0; k < ccount; ++k) {
         const struct hk_g17p_storage_queue_clock c = clks[k];
         if (c.point != 0 && c.point != UINT64_MAX && c.queue &&
             p_atomic_read(&c.queue->drm.signalled_value) >= c.point)
            continue;
         clks[cout++] = c;
      }
      sigs[i].clocks.size = cout * sizeof(struct hk_g17p_storage_queue_clock);
      if (cout == 0) {
         util_dynarray_fini(&sigs[i].clocks);
         continue;
      }
      sigs[out++] = sigs[i];
   }
   dev_st->sync_signals.size =
      out * sizeof(struct hk_g17p_storage_sync_signal);
}

void
hk_g17p_storage_dev_observe_waits(struct hk_g17p_storage_dev_state *dev_st,
                                  struct hk_queue *queue,
                                  const struct vk_queue_submit *submit)
{
   if (!dev_st || !queue || !submit || !submit->wait_count ||
       dev_st->sync_signals.size == 0)
      return;

   struct hk_g17p_storage_sync_signal *sigs = dev_st->sync_signals.data;
   const size_t scount = util_dynarray_num_elements(
      &dev_st->sync_signals, struct hk_g17p_storage_sync_signal);

   for (uint32_t i = 0; i < submit->wait_count; ++i) {
      const struct vk_sync *wsync = submit->waits[i].sync;
      if (!wsync)
         continue;
      const bool is_timeline =
         wsync->type && (vk_sync_get_flags(wsync) & VK_SYNC_IS_TIMELINE);
      const uint64_t wval = is_timeline ? submit->waits[i].wait_value : 0;

      for (size_t s = 0; s < scount; ++s) {
         if (sigs[s].sync != wsync || sigs[s].is_timeline != is_timeline)
            continue;
         if (is_timeline) {
            if (sigs[s].signal_value == 0 || wval < sigs[s].signal_value)
               continue;
         } else {
            if (sigs[s].signal_value != 0)
               continue;
         }
         util_dynarray_foreach(&sigs[s].clocks,
                               struct hk_g17p_storage_queue_clock, clk) {
            if (clk->queue == queue &&
                clk->queue_id == queue->g17p_storage.queue_id)
               continue;
            queue_clock_merge(&queue->g17p_storage.observed, clk);
         }
      }
   }
}

void
hk_g17p_storage_dev_note_signals(struct hk_g17p_storage_dev_state *dev_st,
                                 struct hk_queue *queue, uint64_t submit_id,
                                 const struct vk_queue_submit *submit)
{
   if (!dev_st || !queue || !submit || !submit->signal_count)
      return;

   if (util_dynarray_num_elements(&dev_st->sync_signals,
                                  struct hk_g17p_storage_sync_signal) >= 32)
      dev_prune_sync_signals(dev_st);

   const struct hk_g17p_storage_queue_clock self_clk = {
      .queue = queue,
      .queue_id = queue->g17p_storage.queue_id,
      .point = UINT64_MAX,
      .submit_id = submit_id,
   };

   for (uint32_t i = 0; i < submit->signal_count; ++i) {
      const struct vk_sync *sync = submit->signals[i].sync;
      if (!sync)
         continue;
      const bool is_timeline =
         sync->type && (vk_sync_get_flags(sync) & VK_SYNC_IS_TIMELINE);
      const uint64_t val = is_timeline ? submit->signals[i].signal_value : 0;

      struct hk_g17p_storage_sync_signal *dst = NULL;
      util_dynarray_foreach(&dev_st->sync_signals,
                            struct hk_g17p_storage_sync_signal, existing) {
         if (existing->sync == sync && existing->is_timeline == is_timeline &&
             (!is_timeline || existing->signal_value == val)) {
            dst = existing;
            dst->owner_queue = queue;
            dst->owner_submit_id = submit_id;
            util_dynarray_clear(&dst->clocks);
            break;
         }
      }
      if (!dst) {
         util_dynarray_append_typed(
            &dev_st->sync_signals, struct hk_g17p_storage_sync_signal,
            ((struct hk_g17p_storage_sync_signal){
               .sync = sync,
               .owner_queue = queue,
               .owner_submit_id = submit_id,
               .signal_value = val,
               .is_timeline = is_timeline,
               .clocks = UTIL_DYNARRAY_INIT,
            }));
         dst = util_dynarray_top_ptr(&dev_st->sync_signals,
                                     struct hk_g17p_storage_sync_signal);
      }

      util_dynarray_append_typed(&dst->clocks,
                                 struct hk_g17p_storage_queue_clock, self_clk);
      util_dynarray_foreach(&queue->g17p_storage.observed,
                            struct hk_g17p_storage_queue_clock, obs) {
         if (obs->queue == queue &&
             obs->queue_id == queue->g17p_storage.queue_id)
            continue;
         util_dynarray_append_typed(&dst->clocks,
                                    struct hk_g17p_storage_queue_clock, *obs);
      }
   }
}

static bool
queue_observed_covers_producer(const struct hk_queue *queue,
                               const struct hk_g17p_storage_dirty_entry *e)
{
   if (!queue || !e->producer_queue)
      return false;
   if (e->producer_point == 0)
      return true;

   const uint64_t pq_id = e->producer_queue->g17p_storage.queue_id;
   util_dynarray_foreach(&queue->g17p_storage.observed,
                         struct hk_g17p_storage_queue_clock, obs) {
      if (obs->queue != e->producer_queue || obs->queue_id != pq_id)
         continue;
      if (e->producer_point != UINT64_MAX && obs->point >= e->producer_point)
         return true;
      if (e->producer_submit_id != 0 && obs->submit_id >= e->producer_submit_id)
         return true;
   }
   return false;
}

static void
dynarray_subtract_superseded(struct hk_device *dev, struct util_dynarray *arr,
                             const struct hk_queue *queue,
                             const struct hk_g17p_storage_dirty_entry *range,
                             bool include_same_queue)
{
   if (arr->size == 0)
      return;

   struct hk_g17p_storage_dirty_entry *items = arr->data;
   const size_t count =
      util_dynarray_num_elements(arr, struct hk_g17p_storage_dirty_entry);
   size_t out = 0;
   struct util_dynarray extras = UTIL_DYNARRAY_INIT;

   for (size_t i = 0; i < count; ++i) {
      const struct hk_g17p_storage_dirty_entry e = items[i];
      if (!entry_overlaps(&e, range)) {
         items[out++] = e;
         continue;
      }
      const bool same_queue = e.producer_queue == queue;
      const bool superseded =
         same_queue
            ? include_same_queue
            : (entry_producer_retired(dev, &e) ||
               queue_observed_covers_producer(queue, &e));
      if (!superseded) {
         items[out++] = e;
         continue;
      }
      if (entry_covers(range, &e))
         continue;

      struct hk_g17p_storage_dirty_entry pieces[4];
      const unsigned n_pieces = dirty_entry_subtract_2d(&e, range, pieces);
      if (n_pieces > 0) {
         items[out++] = pieces[0];
         for (unsigned p = 1; p < n_pieces; ++p) {
            util_dynarray_append_typed(&extras,
                                       struct hk_g17p_storage_dirty_entry,
                                       pieces[p]);
         }
      }
   }

   arr->size = out * sizeof(struct hk_g17p_storage_dirty_entry);
   if (extras.size != 0) {
      util_dynarray_foreach(&extras, struct hk_g17p_storage_dirty_entry, ep)
         util_dynarray_append_typed(arr, struct hk_g17p_storage_dirty_entry, *ep);
      util_dynarray_fini(&extras);
   }
}

static void
dev_supersede_overlapping(struct hk_device *dev,
                          struct hk_g17p_storage_dev_state *dev_st,
                          const struct hk_queue *queue,
                          const struct hk_g17p_storage_dirty_entry *tagged,
                          bool target_is_dirty)
{
   dynarray_subtract_superseded(dev, &dev_st->dirty, queue, tagged,
                                !target_is_dirty);
   dynarray_subtract_superseded(dev, &dev_st->dormant, queue, tagged,
                                target_is_dirty);
   if (!target_is_dirty && tagged->image &&
       !dev_dirty_contains_image(dev_st, tagged->image))
      p_atomic_set(&tagged->image->g17p_storage_dev_dirty, 0);
}

static bool
entry_has_live_foreign_overlap_slice(
   struct hk_device *dev, const struct hk_g17p_storage_dirty_entry *items,
   size_t start, size_t end, const struct hk_queue *queue,
   const struct hk_g17p_storage_dirty_entry *e)
{
   for (size_t j = start; j < end; ++j) {
      const struct hk_g17p_storage_dirty_entry *other = &items[j];
      if (other->producer_queue == queue || !entry_overlaps(other, e))
         continue;
      if (!entry_producer_retired(dev, other) &&
          !queue_observed_covers_producer(queue, other))
         return true;
   }
   return false;
}

static void
subtract_live_foreign_slice(struct hk_device *dev,
                            const struct hk_g17p_storage_dirty_entry *items,
                            size_t count, const struct hk_queue *queue,
                            const struct hk_g17p_storage_dirty_entry *uw,
                            struct util_dynarray *rem)
{
   for (size_t j = 0; j < count && rem->size != 0; ++j) {
      const struct hk_g17p_storage_dirty_entry *other = &items[j];
      if (other->producer_queue == queue || !entry_overlaps(other, uw))
         continue;
      if (entry_producer_retired(dev, other) ||
          queue_observed_covers_producer(queue, other))
         continue;
      dynarray_subtract_range(rem, other, false, NULL, false);
   }
}

static bool
entry_overlaps_any_in(const struct hk_g17p_storage_dirty_entry *e,
                      const struct util_dynarray *ranges)
{
   util_dynarray_foreach(ranges, struct hk_g17p_storage_dirty_entry, r) {
      if (entry_overlaps(e, r))
         return true;
   }
   return false;
}

static bool
uncomp_writes_overlap_kinds(const struct hk_g17p_storage_dirty_entry *e,
                            const struct util_dynarray *uncomp_writes,
                            uint32_t *reset_mask_out,
                            uint32_t *decomp_mask_out)
{
   bool any = false;
   uint32_t reset_mask = 0u;
   uint32_t decomp_mask = 0u;
   const uint32_t e_end = (uint32_t)e->base_mip + e->mip_count;
   util_dynarray_foreach(uncomp_writes, struct hk_g17p_storage_dirty_entry, r) {
      uint32_t hit_mask = 0u;
      if (entry_overlaps(e, r)) {
         const uint32_t r_end = (uint32_t)r->base_mip + r->mip_count;
         const uint32_t lo = MAX2((uint32_t)e->base_mip, (uint32_t)r->base_mip);
         const uint32_t hi = MIN2(e_end, r_end);
         if (lo < hi)
            hit_mask = mip_range_bitmask(lo, hi - lo);
         any = true;
      } else if (!same_storage(e->image, r->image) && e->va_lo < e->va_hi &&
                 r->va_lo < r->va_hi && e->va_lo < r->va_hi &&
                 r->va_lo < e->va_hi) {
         hit_mask = mip_range_bitmask(e->base_mip, e->mip_count);
         any = true;
      } else {
         continue;
      }
      if (r->reset_only)
         reset_mask |= hit_mask;
      else
         decomp_mask |= hit_mask;
   }
   if (reset_mask_out)
      *reset_mask_out = reset_mask;
   if (decomp_mask_out)
      *decomp_mask_out = decomp_mask;
   return any;
}

static bool
entry_blocked_by_foreign(struct hk_device *dev,
                         const struct hk_g17p_storage_dirty_entry *cur_items,
                         size_t cur_out, size_t cur_idx, size_t cur_count,
                         const struct util_dynarray *other_arr,
                         const struct hk_queue *queue,
                         const struct hk_g17p_storage_dirty_entry *e)
{
   if (entry_has_live_foreign_overlap_slice(dev, cur_items, 0, cur_out, queue,
                                            e) ||
       entry_has_live_foreign_overlap_slice(dev, cur_items, cur_idx + 1,
                                            cur_count, queue, e))
      return true;
   if (other_arr && other_arr->size != 0) {
      const struct hk_g17p_storage_dirty_entry *other_items = other_arr->data;
      const size_t other_count = util_dynarray_num_elements(
         other_arr, struct hk_g17p_storage_dirty_entry);
      if (entry_has_live_foreign_overlap_slice(dev, other_items, 0, other_count,
                                               queue, e))
         return true;
   }
   return false;
}

static bool
prep_covers_entry(const struct util_dynarray *prep,
                  const struct hk_g17p_storage_dirty_entry *target)
{
   if (!prep || prep->size == 0)
      return false;
   util_dynarray_foreach(prep, struct hk_g17p_storage_dirty_entry, p) {
      if (entry_covers(p, target) && (!p->reset_only || target->reset_only))
         return true;
   }
   return false;
}

static void
emit_uncomp_write_prep(struct util_dynarray *prep_out,
                       const struct hk_g17p_storage_dirty_entry *uw)
{
   if (!uw->image ||
       image_range_meta_uncomp_safe(uw->image, uw->base_mip, uw->mip_count,
                                    uw->base_layer, uw->layer_count) ||
       prep_covers_entry(prep_out, uw))
      return;
   struct hk_g17p_storage_dirty_entry prep_e = *uw;
   prep_e.producer_queue = NULL;
   prep_e.producer_point = 0;
   prep_e.producer_submit_id = 0;
   prep_e.reset_only = uw->reset_only;
   prep_e.covered_by_intra_cb = false;
   if (prep_out) {
      if (!prep_e.reset_only) {
         dynarray_subtract_range(prep_out, &prep_e, false, NULL,
                                 true /* only_reset_only */);
      }
      dynarray_add_entry(prep_out, &prep_e);
   }
   uint32_t miss_mask = 0u;
   for (uint32_t i = 0; i < uw->mip_count; ++i) {
      const uint32_t lvl = uw->base_mip + i;
      if (lvl < 32 &&
          !image_range_meta_uncomp_safe(uw->image, lvl, 1, uw->base_layer,
                                        uw->layer_count))
         miss_mask |= BITFIELD_BIT(lvl);
   }
   image_note_skip_miss_mask(uw->image, miss_mask, uw->reset_only);
   image_set_uncomp_mips(uw->image, uw->base_mip, uw->mip_count, uw->base_layer,
                         uw->layer_count);
}

static bool
entry_overlaps_or_va_alias_any(const struct hk_g17p_storage_dirty_entry *e,
                               const struct util_dynarray *ranges)
{
   util_dynarray_foreach(ranges, struct hk_g17p_storage_dirty_entry, r) {
      if (entry_overlaps(e, r))
         return true;
      if (!same_storage(e->image, r->image) && e->va_lo < e->va_hi &&
          r->va_lo < r->va_hi && e->va_lo < r->va_hi && r->va_lo < e->va_hi)
         return true;
   }
   return false;
}

static bool
intra_cb_covers_entry(const struct hk_g17p_storage_dirty_entry *d,
                      const struct util_dynarray *prep_out,
                      size_t prep_intra_start,
                      const struct util_dynarray *intra_cb_out)
{
   if (prep_out) {
      const struct hk_g17p_storage_dirty_entry *items = prep_out->data;
      const size_t count = util_dynarray_num_elements(
         prep_out, struct hk_g17p_storage_dirty_entry);
      for (size_t i = prep_intra_start; i < count; ++i) {
         if (entry_covers(&items[i], d) &&
             (!items[i].reset_only || d->reset_only))
            return true;
      }
   }
   if (intra_cb_out) {
      util_dynarray_foreach(intra_cb_out,
                            struct hk_g17p_storage_intra_cb_entry, ic) {
         if (entry_covers(&ic->entry, d) &&
             (!ic->entry.reset_only || d->reset_only))
            return true;
      }
   }
   return false;
}

void
hk_g17p_storage_dev_apply_cmd_state_full(
   struct hk_device *dev, struct hk_g17p_storage_dev_state *dev_st,
   struct hk_queue *queue, uint64_t submit_id,
   const struct vk_queue_submit *submit,
   struct hk_g17p_storage_cmd_state *cmd_st,
   struct util_dynarray *prep_out, struct util_dynarray *intra_cb_out)
{
   /* 0. Absorb this submit's semaphore waits into `queue`'s observed vector
    * clock so earlier cross-queue waits and transitive chains (Q0->Q1->Q2)
    * remain visible across subsequent submits on `queue`. */
   hk_g17p_storage_dev_observe_waits(dev_st, queue, submit);

   struct dev_late_resets late = {UTIL_DYNARRAY_INIT, UTIL_DYNARRAY_INIT};

   /* 1. Apply VA evictions occurring before this CB's first storage shader or
    * uncompressed write so invalidated aliases are not decompressed by prep. */
   util_dynarray_foreach(&cmd_st->evict_vas_before_storage,
                         struct hk_g17p_storage_va_range, vr) {
      const uint32_t ev =
         dev_evict_alias_va(dev_st, queue, submit_id, vr->va_lo, vr->va_hi,
                            vr->keep_image, &late);
      if (ev)
         p_atomic_add(&dev_st->stats.alias_evicts, ev);
   }

   /* 2. Apply explicit cleans/resets occurring before the first storage shader
    * or uncompressed write (e.g. ImageMemoryBarrier2 UNDEFINED or
    * COLOR_ATTACHMENT->GENERAL at the start of this CB). */
   util_dynarray_foreach(&cmd_st->clean_before_storage,
                         struct hk_g17p_storage_dirty_entry, cl) {
      const bool had_dev_dirty =
         entry_overlaps_any_in(cl, &dev_st->dirty) ||
         entry_overlaps_any_in(cl, &dev_st->dormant);
      dynarray_remove_range(&dev_st->dirty, cl, false);
      dynarray_remove_range(&dev_st->dormant, cl, false);
      dynarray_remove_range(&late.dirty, cl, false);
      dynarray_remove_range(&late.dormant, cl, false);
      if (cl->image) {
         if (!had_dev_dirty &&
             !cmd_dirty_overlaps(cmd_st, cl->image, cl->base_mip, cl->mip_count,
                                 cl->base_layer, cl->layer_count))
            image_clear_skip_miss(cl->image, cl->base_mip, cl->mip_count);
         image_set_uncomp_mips(cl->image, cl->base_mip, cl->mip_count,
                               cl->base_layer, cl->layer_count);
         if (!dev_dirty_contains_image(dev_st, cl->image))
            p_atomic_set(&cl->image->g17p_storage_dev_dirty, 0);
         if (!dev_dormant_contains_image(dev_st, cl->image))
            __atomic_store_n(&cl->image->g17p_storage_ever_compressed, 0u,
                             __ATOMIC_RELEASE);
      }
   }

   /* 2a. What its barriers exposed to its own storage shaders. */
   util_dynarray_foreach(&cmd_st->exposed, struct hk_g17p_storage_dirty_entry,
                         ex) {
      dynarray_set_layout_hidden(&dev_st->dirty, ex, false);
   }
   if (cmd_st->expose_aliased_hidden_before_storage) {
      util_dynarray_foreach(&dev_st->dirty, struct hk_g17p_storage_dirty_entry,
                            e) {
         struct hk_storage_meta *m = image_meta(e->image);
         if (m && __atomic_load_n(&m->has_non_consistent_image_alias,
                                  __ATOMIC_ACQUIRE) != 0u)
            e->layout_hidden = false;
      }
   }

   /* 3. Flush eligible device-dirty entries before this CB executes:
    * - If this CB runs a storage shader, flush all eligible dirty entries that
    *   are not hidden from it by their layout.
    * - If this CB writes buffer memory, flush eligible buffer-aliased dirty
    *   AND dormant entries so a stale dormant render can never later be
    *   promoted and decompressed over live buffer writes.
    * - If this CB writes uncompressed to a demoted image (without having
    *   cleaned it earlier in the same CB), flush any overlapping dirty or
    *   dormant compressed entries, and emit a reset_only prep if metadata is
    *   not proven tile_uncompressed at submit time.
    *
    * Cross-queue safety:
    * - Same-queue entries are ordered in submission order on `queue`.
    * - Foreign-queue entries are head-prepped ONLY when either:
    *   (a) the producing queue already retired `producer_point`, OR
    *   (b) `queue`'s observed vector clock (from direct waits, earlier submits
    *       on `queue`, or transitive chains) covers `producer_point`.
    * Unrelated wait semaphores never authorize touching another queue's
    * in-flight compressed render. */
   const bool has_uncomp_writes = cmd_st->uncomp_writes.size != 0;
   const bool has_sparse_alias = p_atomic_read(&dev_st->sparse_alias) != 0;
   if (dev_st->dirty.size != 0 &&
       (cmd_st->uses_storage_shader || cmd_st->writes_buffer_mem ||
        has_uncomp_writes || has_sparse_alias)) {
      struct hk_g17p_storage_dirty_entry *items = dev_st->dirty.data;
      const size_t count =
         util_dynarray_num_elements(&dev_st->dirty,
                                    struct hk_g17p_storage_dirty_entry);
      size_t out = 0;

      for (size_t i = 0; i < count; ++i) {
         const struct hk_g17p_storage_dirty_entry e = items[i];
         const bool same_queue = e.producer_queue == queue;
         const bool can_prep_foreign =
            !same_queue && (entry_producer_retired(dev, &e) ||
                            queue_observed_covers_producer(queue, &e));
         uint32_t reset_miss_mask = 0u;
         uint32_t decomp_miss_mask = 0u;
         const bool need_for_uncomp =
            has_uncomp_writes &&
            uncomp_writes_overlap_kinds(&e, &cmd_st->uncomp_writes,
                                        &reset_miss_mask, &decomp_miss_mask);
         const bool want_flush =
            (same_queue || can_prep_foreign) &&
            ((cmd_st->uses_storage_shader && !entry_is_hidden(&e)) ||
             ((cmd_st->writes_buffer_mem || entry_has_sparse_alias(&e)) &&
              entry_has_buf_alias(&e)) ||
             need_for_uncomp);
         const bool flush_entry =
            want_flush &&
            !entry_blocked_by_foreign(dev, items, out, i, count,
                                      &dev_st->dormant, queue, &e);
         if (flush_entry) {
            if (prep_out)
               dynarray_add_entry(prep_out, &e);
            if (e.image) {
               if (reset_miss_mask)
                  image_note_skip_miss_mask(e.image, reset_miss_mask, true);
               if (decomp_miss_mask)
                  image_note_skip_miss_mask(e.image, decomp_miss_mask, false);
               image_set_uncomp_mips(e.image, e.base_mip, e.mip_count,
                                     e.base_layer, e.layer_count);
            }
         } else {
            items[out++] = e;
         }
      }
      dev_st->dirty.size = out * sizeof(struct hk_g17p_storage_dirty_entry);

      if (prep_out) {
         util_dynarray_foreach(prep_out, struct hk_g17p_storage_dirty_entry, e) {
            if (e->image && !dev_dirty_contains_image(dev_st, e->image))
               p_atomic_set(&e->image->g17p_storage_dev_dirty, 0);
         }
      }
   }

   if (dev_st->dormant.size != 0 &&
       (has_uncomp_writes || cmd_st->writes_buffer_mem || has_sparse_alias)) {
      struct hk_g17p_storage_dirty_entry *items = dev_st->dormant.data;
      const size_t count =
         util_dynarray_num_elements(&dev_st->dormant,
                                    struct hk_g17p_storage_dirty_entry);
      size_t out = 0;

      for (size_t i = 0; i < count; ++i) {
         const struct hk_g17p_storage_dirty_entry e = items[i];
         const bool same_queue = e.producer_queue == queue;
         const bool can_prep_foreign =
            !same_queue && (entry_producer_retired(dev, &e) ||
                            queue_observed_covers_producer(queue, &e));
         const bool need_for_buf =
            (cmd_st->writes_buffer_mem || entry_has_sparse_alias(&e)) &&
            entry_has_buf_alias(&e);
         uint32_t reset_miss_mask = 0u;
         uint32_t decomp_miss_mask = 0u;
         const bool need_for_uncomp =
            has_uncomp_writes &&
            uncomp_writes_overlap_kinds(&e, &cmd_st->uncomp_writes,
                                        &reset_miss_mask, &decomp_miss_mask);
         if ((same_queue || can_prep_foreign) &&
             (need_for_buf || need_for_uncomp) &&
             !entry_blocked_by_foreign(dev, items, out, i, count, &dev_st->dirty,
                                       queue, &e)) {
            if (prep_out)
               dynarray_add_entry(prep_out, &e);
            if (e.image) {
               if (reset_miss_mask)
                  image_note_skip_miss_mask(e.image, reset_miss_mask, true);
               if (decomp_miss_mask)
                  image_note_skip_miss_mask(e.image, decomp_miss_mask, false);
               image_set_uncomp_mips(e.image, e.base_mip, e.mip_count,
                                     e.base_layer, e.layer_count);
            }
         } else {
            items[out++] = e;
         }
      }
      dev_st->dormant.size = out * sizeof(struct hk_g17p_storage_dirty_entry);
      if (prep_out) {
         util_dynarray_foreach(prep_out, struct hk_g17p_storage_dirty_entry, e) {
            if (e->image && !dev_dormant_contains_image(dev_st, e->image))
               __atomic_store_n(&e->image->g17p_storage_ever_compressed, 0u,
                                __ATOMIC_RELEASE);
         }
      }
   }

   /* 3a. Submit-time verification for uncompressed writes / skipped clean
    * barriers: if any mip/layer is not proven tile_uncompressed at submit time
    * (e.g. invalidated by an alias/buffer bind, compressed render, or aborted
    * prior CB) and wasn't already covered by a sufficient prep in prep_out,
    * emit a prep before this CB executes, preserving uw->reset_only (true for
    * skipped UNDEFINED / uncompressed overwrites, false for skipped GENERAL
    * decompresses so live compressed pixels are decompressed rather than
    * discarded) and live foreign-queue isolation. */
   if (has_uncomp_writes) {
      const struct hk_g17p_storage_dirty_entry *dirty_items = dev_st->dirty.data;
      const size_t dirty_count = util_dynarray_num_elements(
         &dev_st->dirty, struct hk_g17p_storage_dirty_entry);
      const struct hk_g17p_storage_dirty_entry *dorm_items =
         dev_st->dormant.data;
      const size_t dorm_count = util_dynarray_num_elements(
         &dev_st->dormant, struct hk_g17p_storage_dirty_entry);
      util_dynarray_foreach(&cmd_st->uncomp_writes,
                            struct hk_g17p_storage_dirty_entry, uw) {
         if (!uw->image ||
             image_range_meta_uncomp_safe(uw->image, uw->base_mip,
                                          uw->mip_count, uw->base_layer,
                                          uw->layer_count) ||
             prep_covers_entry(prep_out, uw))
            continue;
         if (entry_has_live_foreign_overlap_slice(dev, dirty_items, 0,
                                                  dirty_count, queue, uw) ||
             entry_has_live_foreign_overlap_slice(dev, dorm_items, 0,
                                                  dorm_count, queue, uw)) {
            struct util_dynarray rem = UTIL_DYNARRAY_INIT;
            util_dynarray_append_typed(&rem, struct hk_g17p_storage_dirty_entry,
                                       *uw);
            subtract_live_foreign_slice(dev, dirty_items, dirty_count, queue,
                                        uw, &rem);
            subtract_live_foreign_slice(dev, dorm_items, dorm_count, queue, uw,
                                        &rem);
            util_dynarray_foreach(&rem, struct hk_g17p_storage_dirty_entry,
                                  piece) {
               emit_uncomp_write_prep(prep_out, piece);
            }
            util_dynarray_fini(&rem);
            continue;
         }
         emit_uncomp_write_prep(prep_out, uw);
      }
   }

   /* 3b. Update-after-bind / VK_EXT_descriptor_buffer intra-CB dormant check:
    * if this CB rendered (or UNDEFINED-reset) an image while dormant and later
    * in the same CB executed a storage shader, and an application STORAGE_BIT
    * VkImageView was created between recording and vkQueueSubmit, emit an
    * intra-CB decompress strictly before the storage shader stream (or pre-CB
    * when after_cs == NULL). Zero overhead while storage_view_created == 0. */
   const size_t prep_intra_start =
      prep_out ? util_dynarray_num_elements(prep_out,
                                            struct hk_g17p_storage_dirty_entry)
               : 0;
   util_dynarray_foreach(&cmd_st->dormant_intra_cb,
                         struct hk_g17p_storage_intra_cb_entry, ic) {
      if (!ic->entry.image)
         continue;
      if (!entry_has_active_view(&ic->entry, __ATOMIC_SEQ_CST))
         continue;
      if (ic->entry.reset_only &&
          !cmd_dirty_overlaps(cmd_st, ic->entry.image, ic->entry.base_mip,
                              ic->entry.mip_count, ic->entry.base_layer,
                              ic->entry.layer_count) &&
          image_range_meta_uncomp_safe(ic->entry.image, ic->entry.base_mip,
                                       ic->entry.mip_count,
                                       ic->entry.base_layer,
                                       ic->entry.layer_count))
         continue;
      if (ic->after_cs == NULL) {
         if (prep_out)
            dynarray_add_entry(prep_out, &ic->entry);
         image_set_uncomp_mips(ic->entry.image, ic->entry.base_mip,
                               ic->entry.mip_count, ic->entry.base_layer,
                               ic->entry.layer_count);
      } else if (intra_cb_out) {
         util_dynarray_append_typed(intra_cb_out,
                                    struct hk_g17p_storage_intra_cb_entry, *ic);
         image_set_uncomp_mips(ic->entry.image, ic->entry.base_mip,
                               ic->entry.mip_count, ic->entry.base_layer,
                               ic->entry.layer_count);
      }
   }

   /* The entries that run ahead of this CB are picked. */
   dev_add_late_resets(dev_st, &late);

   /* 4. Apply post-storage VA evictions, cleans, and in-CB decompress counts
    * (deferred from record time so aborted/unsubmitted CBs never mutate image
    * uncomp_mips or demotion state). */
   util_dynarray_foreach(&cmd_st->evict_vas_after,
                         struct hk_g17p_storage_va_range, vr) {
      const uint32_t ev =
         dev_evict_alias_va(dev_st, queue, submit_id, vr->va_lo, vr->va_hi,
                            vr->keep_image, &late);
      if (ev)
         p_atomic_add(&dev_st->stats.alias_evicts, ev);
   }

   dev_add_late_resets(dev_st, &late);
   util_dynarray_fini(&late.dirty);
   util_dynarray_fini(&late.dormant);

   util_dynarray_foreach(&cmd_st->clean_after,
                         struct hk_g17p_storage_dirty_entry, cl) {
      const bool had_dev_dirty =
         entry_overlaps_any_in(cl, &dev_st->dirty) ||
         entry_overlaps_any_in(cl, &dev_st->dormant);
      dynarray_remove_range(&dev_st->dirty, cl, false);
      dynarray_remove_range(&dev_st->dormant, cl, false);
      if (cl->image) {
         if (!had_dev_dirty &&
             !entry_overlaps_any_in(cl, &cmd_st->clean_before_storage) &&
             !entry_overlaps_any_in(cl, &cmd_st->uncomp_writes) &&
             !cmd_dirty_overlaps(cmd_st, cl->image, cl->base_mip, cl->mip_count,
                                 cl->base_layer, cl->layer_count))
            image_clear_skip_miss(cl->image, cl->base_mip, cl->mip_count);
         image_set_uncomp_mips(cl->image, cl->base_mip, cl->mip_count,
                               cl->base_layer, cl->layer_count);
         if (!dev_dirty_contains_image(dev_st, cl->image))
            p_atomic_set(&cl->image->g17p_storage_dev_dirty, 0);
         if (!dev_dormant_contains_image(dev_st, cl->image))
            __atomic_store_n(&cl->image->g17p_storage_ever_compressed, 0u,
                             __ATOMIC_RELEASE);
      }
   }

   util_dynarray_foreach(&cmd_st->clean_meta, struct hk_storage_meta_range,
                         r) {
      struct hk_g17p_storage_dirty_entry cl = r->range;
      cl.image = r->meta->image;
      if (cl.image)
         dev_apply_clean(dev_st, &cl);
   }

   util_dynarray_foreach(&cmd_st->decompresses,
                         struct hk_g17p_storage_dirty_entry, dec) {
      if (dec->image) {
         note_decompress_with_state(dev_st, dec->image, dec->base_mip,
                                    dec->mip_count, dec->base_layer,
                                    dec->layer_count);
      }
   }

   /* 4a. What its barriers exposed to later CBs. */
   util_dynarray_foreach(&cmd_st->exposing, struct hk_g17p_storage_dirty_entry,
                         ex) {
      dynarray_set_layout_hidden(&dev_st->dirty, ex, false);
   }
   if (cmd_st->expose_aliased_hidden_after) {
      util_dynarray_foreach(&dev_st->dirty, struct hk_g17p_storage_dirty_entry,
                            e) {
         struct hk_storage_meta *m = image_meta(e->image);
         if (m && __atomic_load_n(&m->has_non_consistent_image_alias,
                                  __ATOMIC_ACQUIRE) != 0u)
            e->layout_hidden = false;
      }
   }

   /* 4b. Count the decompresses that demoted images avoided. An image that is
    * still exposed at the end may be used by a later CB, and an external
    * signal or buffer/host alias drain drains even hidden images. */
   if (cmd_st->uses.size != 0) {
      const bool external = hk_g17p_storage_submit_has_external_signal(submit);
      util_dynarray_foreach(&cmd_st->uses, struct hk_g17p_storage_use, u) {
         const bool alias_drain =
            u->rendered &&
            (hk_g17p_storage_image_may_alias_buffer(u->image) ||
             image_has_host_alias(u->image));
         const bool pending =
            u->exposed || (external && u->rendered) || alias_drain;
         update_demotion(dev_st, u->image, u->exposures + (pending ? 1 : 0),
                         u->sweeps);
      }
   }

   /* 5. Merge active entries left dirty at the end of this CB into device
    * state, tagged with the producing queue and submit token. Clear
    * uncomp_mips here as well so re-submitting a pre-demotion or
    * SIMULTANEOUS_USE CB accurately reflects compressed metadata. */
   const uint64_t pending_point = queue ? UINT64_MAX : 0;

   /* First the detached metadata that this CB left without its tiles, for what
    * was rendered since is not in there. */
   util_dynarray_foreach(&cmd_st->stale_meta, struct hk_storage_meta_range,
                         r) {
      struct hk_image *image = r->meta->image;
      struct hk_g17p_storage_dirty_entry tagged;
      if (!image ||
          !make_dirty_entry(image, r->range.base_mip, r->range.mip_count,
                            r->range.base_layer, r->range.layer_count, &tagged))
         continue;
      if (r->provisional &&
          image_range_meta_uncomp(image, tagged.base_mip, tagged.mip_count,
                                  tagged.base_layer, tagged.layer_count) &&
          !entry_overlaps_any_in(&tagged, &dev_st->dirty) &&
          !entry_overlaps_any_in(&tagged, &dev_st->dormant))
         continue;

      tagged.reset_only = true;
      tagged.producer_queue = queue;
      tagged.producer_point = pending_point;
      tagged.producer_submit_id = submit_id;

      /* The store-load pair of step 6: for detached reset_only ranges, only an
       * own STORAGE_BIT view on `meta` requires an active reset. */
      __atomic_store_n(&image->g17p_storage_ever_compressed, 1u,
                       __ATOMIC_SEQ_CST);
      const bool active =
         __atomic_load_n(&r->meta->has_own_storage_view, __ATOMIC_SEQ_CST) !=
         0u;
      image_clear_uncomp_mips(image, tagged.base_mip, tagged.mip_count,
                              tagged.base_layer, tagged.layer_count);
      dev_supersede_overlapping(dev, dev_st, queue, &tagged, active);
      dynarray_add_entry(active ? &dev_st->dirty : &dev_st->dormant, &tagged);
      if (active)
         p_atomic_set(&image->g17p_storage_dev_dirty, 1);
   }

   util_dynarray_foreach(&cmd_st->dirty, struct hk_g17p_storage_dirty_entry, d) {
      struct hk_g17p_storage_dirty_entry tagged = *d;
      tagged.producer_queue = queue;
      tagged.producer_point = pending_point;
      tagged.producer_submit_id = submit_id;
      tagged.covered_by_intra_cb = false;
      dev_supersede_overlapping(dev, dev_st, queue, &tagged, true);
      dynarray_set_layout_hidden(&dev_st->dirty, &tagged, tagged.layout_hidden);
      dynarray_add_entry(&dev_st->dirty, &tagged);
      if (d->image) {
         if (!d->reset_only) {
            struct hk_storage_meta *meta = image_meta(d->image);
            if (meta)
               __atomic_store_n(&meta->ever_compressed, 1u, __ATOMIC_RELEASE);
         }
         image_clear_uncomp_mips(d->image, d->base_mip, d->mip_count,
                                 d->base_layer, d->layer_count);
         p_atomic_set(&d->image->g17p_storage_dev_dirty, 1);
      }
   }

   /* 6. Process dormant compressed writes recorded before a STORAGE_BIT view
    * existed using a SEQ_CST Dekker store-load pair with
    * hk_g17p_storage_note_storage_view():
    *   A1: store ever_compressed = 1 (SEQ_CST)
    *   A2: load storage_view_created (SEQ_CST)
    * If a STORAGE_BIT view now exists, promote directly into dev_st->dirty
    * (unless already decompressed in-place by Step 3b and not re-dirtied);
    * otherwise keep in dev_st->dormant with zero decompress/drain overhead. */
   util_dynarray_foreach(&cmd_st->dormant_dirty,
                         struct hk_g17p_storage_dirty_entry, d) {
      if (!d->image)
         continue;
      if (d->covered_by_intra_cb &&
          entry_has_active_view(d, __ATOMIC_SEQ_CST) &&
          intra_cb_covers_entry(d, prep_out, prep_intra_start, intra_cb_out))
         continue;

      struct hk_g17p_storage_dirty_entry tagged = *d;
      tagged.producer_queue = queue;
      tagged.producer_point = pending_point;
      tagged.producer_submit_id = submit_id;
      tagged.covered_by_intra_cb = false;

      if (!d->reset_only) {
         struct hk_storage_meta *meta = image_meta(d->image);
         if (meta)
            __atomic_store_n(&meta->ever_compressed, 1u, __ATOMIC_RELEASE);
      }
      const bool skip_reset =
         tagged.reset_only &&
         image_range_meta_uncomp_safe(d->image, d->base_mip, d->mip_count,
                                      d->base_layer, d->layer_count);
      if (skip_reset)
         continue;

      __atomic_store_n(&d->image->g17p_storage_ever_compressed, 1u,
                       __ATOMIC_SEQ_CST);
      if (entry_has_active_view(d, __ATOMIC_SEQ_CST)) {
         image_clear_uncomp_mips(d->image, d->base_mip, d->mip_count,
                                 d->base_layer, d->layer_count);
         dev_supersede_overlapping(dev, dev_st, queue, &tagged, true);
         dynarray_add_entry(&dev_st->dirty, &tagged);
         p_atomic_set(&d->image->g17p_storage_dev_dirty, 1);
      } else {
         image_clear_uncomp_mips(d->image, d->base_mip, d->mip_count,
                                 d->base_layer, d->layer_count);
         dev_supersede_overlapping(dev, dev_st, queue, &tagged, false);
         dynarray_add_entry(&dev_st->dormant, &tagged);
      }
   }

   dev_sync_dirty_count(dev_st);
   dev_sync_dormant_count(dev_st);

   /* ONE_TIME_SUBMIT CBs cannot legally be submitted again: release their
    * compressed_cmd_count holds now (after Steps 5 & 6 have published all
    * resulting dirty/dormant entries into dev_st) so meta_is_clean_now_locked
    * and meta_try_mark_permanently_clean_locked see zero live CB holds once
    * the frame cleans/retires them. Keep meta->refcount until cmd_release_meta
    * on reset/destroy. */
   if (cmd_st->one_time_submit && !cmd_st->compressed_metas_released &&
       cmd_st->compressed_metas.size != 0) {
      util_dynarray_foreach(&cmd_st->compressed_metas,
                            struct hk_storage_meta *, ref) {
         __atomic_sub_fetch(&(*ref)->compressed_cmd_count, 1u,
                            __ATOMIC_SEQ_CST);
      }
      cmd_st->compressed_metas_released = true;
   }
}

void
hk_g17p_storage_dev_apply_cmd_state_ex(
   struct hk_g17p_storage_dev_state *dev_st, struct hk_queue *queue,
   struct hk_g17p_storage_cmd_state *cmd_st,
   struct util_dynarray *prep_out)
{
   hk_g17p_storage_dev_apply_cmd_state_full(NULL, dev_st, queue, 0, NULL,
                                            cmd_st, prep_out, NULL);
}

static void
dev_drain_queue_dirty_dev(struct hk_device *dev,
                          struct hk_g17p_storage_dev_state *dev_st,
                          struct hk_queue *queue, bool buf_alias_only,
                          bool keep_hidden, struct util_dynarray *post_prep_out)
{
   if (dev_st->dirty.size != 0) {
      struct hk_g17p_storage_dirty_entry *items = dev_st->dirty.data;
      const size_t count =
         util_dynarray_num_elements(&dev_st->dirty,
                                    struct hk_g17p_storage_dirty_entry);
      size_t out = 0;

      for (size_t i = 0; i < count; ++i) {
         const struct hk_g17p_storage_dirty_entry e = items[i];
         const bool alias_drain =
            entry_has_buf_alias(&e) || entry_has_host_alias(&e);
         const bool match =
            e.producer_queue == queue &&
            (alias_drain ||
             (!buf_alias_only && !(keep_hidden && entry_is_hidden(&e)))) &&
            !entry_blocked_by_foreign(dev, items, out, i, count,
                                      &dev_st->dormant, queue, &e);
         if (match) {
            if (post_prep_out)
               dynarray_add_entry(post_prep_out, &e);
            if (e.image) {
               image_set_uncomp_mips(e.image, e.base_mip, e.mip_count,
                                     e.base_layer, e.layer_count);
            }
         } else {
            items[out++] = e;
         }
      }
      dev_st->dirty.size = out * sizeof(struct hk_g17p_storage_dirty_entry);

      if (post_prep_out) {
         util_dynarray_foreach(post_prep_out, struct hk_g17p_storage_dirty_entry,
                               e) {
            if (e->image && !dev_dirty_contains_image(dev_st, e->image))
               p_atomic_set(&e->image->g17p_storage_dev_dirty, 0);
         }
      }
      dev_sync_dirty_count(dev_st);
   }

   /* Always drain buffer-aliased dormant entries produced by `queue` so stale
    * dormant renders can never outlive the submit and later decompress over
    * live aliased buffer writes (non-buffer-aliased dormant entries stay
    * zero-overhead). */
   if (dev_st->dormant.size != 0) {
      struct hk_g17p_storage_dirty_entry *items = dev_st->dormant.data;
      const size_t count =
         util_dynarray_num_elements(&dev_st->dormant,
                                    struct hk_g17p_storage_dirty_entry);
      size_t out = 0;
      bool drained_dormant = false;

      for (size_t i = 0; i < count; ++i) {
         const struct hk_g17p_storage_dirty_entry e = items[i];
         if (e.producer_queue == queue &&
             (entry_has_buf_alias(&e) || entry_has_host_alias(&e)) &&
             !entry_blocked_by_foreign(dev, items, out, i, count,
                                       &dev_st->dirty, queue, &e)) {
            if (post_prep_out)
               dynarray_add_entry(post_prep_out, &e);
            if (e.image) {
               image_set_uncomp_mips(e.image, e.base_mip, e.mip_count,
                                     e.base_layer, e.layer_count);
            }
            drained_dormant = true;
         } else {
            items[out++] = e;
         }
      }
      if (drained_dormant) {
         dev_st->dormant.size =
            out * sizeof(struct hk_g17p_storage_dirty_entry);
         if (post_prep_out) {
            util_dynarray_foreach(post_prep_out,
                                  struct hk_g17p_storage_dirty_entry, e) {
               if (e->image && !dev_dormant_contains_image(dev_st, e->image)) {
                  __atomic_store_n(&e->image->g17p_storage_ever_compressed, 0u,
                                   __ATOMIC_RELEASE);
               }
            }
         }
         dev_sync_dormant_count(dev_st);
      }
   }
}

void
hk_g17p_storage_dev_drain_queue_dirty_ex(
   struct hk_g17p_storage_dev_state *dev_st, struct hk_queue *queue,
   bool buf_alias_only, struct util_dynarray *post_prep_out)
{
   dev_drain_queue_dirty_dev(NULL, dev_st, queue, buf_alias_only, false,
                             post_prep_out);
}

void
hk_g17p_storage_dev_drain_queue_dirty(struct hk_g17p_storage_dev_state *dev_st,
                                      struct hk_queue *queue,
                                      struct util_dynarray *post_prep_out)
{
   hk_g17p_storage_dev_drain_queue_dirty_ex(dev_st, queue, false,
                                            post_prep_out);
}

void
hk_g17p_storage_dev_apply_cmd_state(
   struct hk_g17p_storage_dev_state *dev_st,
   struct hk_g17p_storage_cmd_state *cmd_st,
   struct util_dynarray *prep_out)
{
   hk_g17p_storage_dev_apply_cmd_state_ex(dev_st, NULL, cmd_st, prep_out);
}

void
hk_g17p_storage_queue_init(struct hk_device *dev, struct hk_queue *queue,
                           bool kick)
{
   memset(&queue->g17p_storage, 0, sizeof(queue->g17p_storage));
   queue->g17p_storage.pool = VK_NULL_HANDLE;
   queue->g17p_storage.slots = UTIL_DYNARRAY_INIT;
   queue->g17p_storage.observed = UTIL_DYNARRAY_INIT;
   queue->g17p_storage.is_kick = kick;
   if (dev && dev->g17p_storage_decomp.initialized) {
      queue->g17p_storage.queue_id = __atomic_add_fetch(
         &dev->g17p_storage_decomp.next_queue_id, 1u, __ATOMIC_RELAXED);
      if (!kick) {
         queue->g17p_storage.counted = true;
         p_atomic_inc(&dev->g17p_storage_decomp.created_queue_count);
      }
   }
}

void
hk_g17p_storage_queue_mark_internal(struct hk_device *dev,
                                    struct hk_queue *queue)
{
   if (dev && dev->g17p_storage_decomp.initialized && queue &&
       queue->g17p_storage.counted) {
      queue->g17p_storage.counted = false;
      p_atomic_dec(&dev->g17p_storage_decomp.created_queue_count);
   }
}

void
hk_g17p_storage_queue_finish(struct hk_device *dev, struct hk_queue *queue)
{
   if (dev && dev->g17p_storage_decomp.initialized) {
      struct hk_g17p_storage_dev_state *st = &dev->g17p_storage_decomp;
      if (queue->g17p_storage.counted) {
         queue->g17p_storage.counted = false;
         p_atomic_dec(&st->created_queue_count);
      }
      /* vk_queue_finish() already drained all work on this queue: detach
       * producer_queue pointers and drop clocks for this queue from
       * sync_signals so remaining queues see it as retired. */
      simple_mtx_lock(&st->lock);
      if (st->sync_signals.size != 0) {
         struct hk_g17p_storage_sync_signal *sigs = st->sync_signals.data;
         const size_t scount = util_dynarray_num_elements(
            &st->sync_signals, struct hk_g17p_storage_sync_signal);
         size_t sout = 0;
         for (size_t i = 0; i < scount; ++i) {
            if (sigs[i].owner_queue == queue)
               sigs[i].owner_queue = NULL;
            struct hk_g17p_storage_queue_clock *clks = sigs[i].clocks.data;
            const size_t ccount = util_dynarray_num_elements(
               &sigs[i].clocks, struct hk_g17p_storage_queue_clock);
            size_t cout = 0;
            for (size_t k = 0; k < ccount; ++k) {
               if (clks[k].queue != queue)
                  clks[cout++] = clks[k];
            }
            sigs[i].clocks.size =
               cout * sizeof(struct hk_g17p_storage_queue_clock);
            if (cout == 0) {
               util_dynarray_fini(&sigs[i].clocks);
               continue;
            }
            sigs[sout++] = sigs[i];
         }
         st->sync_signals.size =
            sout * sizeof(struct hk_g17p_storage_sync_signal);
      }
      util_dynarray_foreach(&st->dirty, struct hk_g17p_storage_dirty_entry, e) {
         if (e->producer_queue == queue) {
            e->producer_queue = NULL;
            e->producer_point = 0;
         }
      }
      util_dynarray_foreach(&st->dormant, struct hk_g17p_storage_dirty_entry,
                            e) {
         if (e->producer_queue == queue) {
            e->producer_queue = NULL;
            e->producer_point = 0;
         }
      }
      simple_mtx_unlock(&st->lock);
   }
   if (queue->g17p_storage.pool != VK_NULL_HANDLE) {
      dev->vk.dispatch_table.DestroyCommandPool(
         hk_device_to_handle(dev), queue->g17p_storage.pool, NULL);
      queue->g17p_storage.pool = VK_NULL_HANDLE;
   }
   util_dynarray_fini(&queue->g17p_storage.slots);
   util_dynarray_fini(&queue->g17p_storage.observed);
}

struct hk_g17p_storage_prep_item {
   VkImageType image_type;
   struct ail_layout layout;
   uint64_t base_addr;
   struct agx_bo *bo;
   struct agx_bo *meta_bo; /* of detached metadata, else NULL */
   uint16_t base_mip;
   uint16_t mip_count;
   uint16_t base_layer;
   uint16_t layer_count;
   bool reset_only;
};

struct hk_g17p_storage_splice {
   uint32_t before_cb_idx;
   uint32_t first_item;
   uint32_t item_count;
};

struct hk_g17p_storage_intra_splice {
   uint32_t cb_idx;
   struct hk_cs *after_cs;
   uint32_t first_item;
   uint32_t item_count;
};

static VkResult
acquire_prep_slot(struct hk_device *dev, struct hk_queue *queue,
                  uint32_t *slot_idx_out, VkCommandBuffer *vk_cb_out)
{
   const struct vk_device_dispatch_table *disp = &dev->vk.dispatch_table;
   const VkDevice vk_dev = hk_device_to_handle(dev);

   if (queue->g17p_storage.pool == VK_NULL_HANDLE) {
      const VkCommandPoolCreateInfo pool_info = {
         .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
         .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT |
                  VK_COMMAND_POOL_CREATE_TRANSIENT_BIT,
         .queueFamilyIndex = queue->vk.queue_family_index,
      };
      VkResult res = disp->CreateCommandPool(vk_dev, &pool_info, NULL,
                                             &queue->g17p_storage.pool);
      if (res != VK_SUCCESS)
         return res;
   }

   uint64_t done = p_atomic_read(&queue->drm.signalled_value);
   struct hk_g17p_storage_prep_slot *slots = queue->g17p_storage.slots.data;
   const size_t n_slots =
      util_dynarray_num_elements(&queue->g17p_storage.slots,
                                 struct hk_g17p_storage_prep_slot);

   for (size_t pass = 0; pass < 2; ++pass) {
      for (size_t i = 0; i < n_slots; ++i) {
         if (slots[i].done_point <= done) {
            slots[i].done_point = UINT64_MAX;
            /* The GPU is done with it, and the runtime never queues it: it
             * only goes into the submission that is being built here. A reset
             * through the API would wait until no queue of the application
             * flushes its parked submissions, and this can be called from
             * such a flush (vk_queue_flush_deferred()). */
            hk_reset_cmd_buffer_quiesced(
               hk_cmd_buffer_from_handle(slots[i].vk_cb), 0, false);
            *slot_idx_out = (uint32_t)i;
            *vk_cb_out = slots[i].vk_cb;
            return VK_SUCCESS;
         }
      }
      if (pass == 0 && queue->drm.syncobj) {
         uint64_t queried = 0;
         if (!drmSyncobjQuery2(dev->dev.fd, &queue->drm.syncobj, &queried, 1,
                               0) &&
             queried > done) {
            hk_queue_note_signalled(queue, queried);
            done = queried;
            continue;
         }
      }
      break;
   }

   const VkCommandBufferAllocateInfo alloc_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = queue->g17p_storage.pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   VkCommandBuffer vk_cb = VK_NULL_HANDLE;
   VkResult res = disp->AllocateCommandBuffers(vk_dev, &alloc_info, &vk_cb);
   if (res != VK_SUCCESS)
      return res;

   const uint32_t idx = (uint32_t)util_dynarray_num_elements(
      &queue->g17p_storage.slots, struct hk_g17p_storage_prep_slot);
   util_dynarray_append_typed(&queue->g17p_storage.slots,
                        struct hk_g17p_storage_prep_slot,
                        ((struct hk_g17p_storage_prep_slot){
                           .vk_cb = vk_cb,
                           .done_point = UINT64_MAX,
                        }));
   *slot_idx_out = idx;
   *vk_cb_out = vk_cb;
   return VK_SUCCESS;
}

static VkResult
record_prep_cb(struct hk_device *dev, VkCommandBuffer vk_cb,
               const struct hk_g17p_storage_prep_item *items, uint32_t count)
{
   const struct vk_device_dispatch_table *disp = &dev->vk.dispatch_table;
   const VkCommandBufferBeginInfo begin_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
   };
   VkResult res = disp->BeginCommandBuffer(vk_cb, &begin_info);
   if (res != VK_SUCCESS)
      return res;

   VK_FROM_HANDLE(hk_cmd_buffer, cmd, vk_cb);
   /* Begun inside hk_queue_submit(), after its loss check. */
   cmd->recorded_while_lost = false;
   hk_sync_barrier(cmd, HK_SYNC_ALL, HK_SYNC_COMPUTE);

   /* Always execute full decompresses (!reset_only) before metadata-only
    * resets (reset_only) so a broader reset can never overwrite live
    * compressed metadata before a narrower decompress decodes it. */
   struct hk_storage_batch batch = {0};
   for (unsigned pass = 0; pass < 2; ++pass) {
      const bool want_reset_only = (pass == 1);
      for (uint32_t i = 0; i < count; ++i) {
         const struct hk_g17p_storage_prep_item *it = &items[i];
         if (it->reset_only != want_reset_only)
            continue;
         if (it->bo)
            hk_cmd_buffer_retain_bo(cmd, it->bo);
         if (it->meta_bo)
            hk_cmd_buffer_retain_bo(cmd, it->meta_bo);
         if (!it->base_addr ||
             !emit_layout_entry(cmd, &batch, it->image_type, &it->layout,
                                it->base_addr, it->base_mip, it->mip_count,
                                it->base_layer, it->layer_count,
                                it->reset_only, 0, NULL)) {
            if (!vk_command_buffer_has_error(&cmd->vk))
               vk_command_buffer_set_error(&cmd->vk, VK_ERROR_UNKNOWN);
            VkResult end_res = disp->EndCommandBuffer(vk_cb);
            return end_res != VK_SUCCESS ? end_res : VK_ERROR_UNKNOWN;
         }
      }
   }

   if (cmd->current_cs.cs) {
      struct hk_cs *cs = cmd->current_cs.cs;
      const bool alias_scope = hk_cmd_alias_scope(cmd);
      if (hk_cdm_visibility_flush_needed(dev, cs, alias_scope)) {
         hk_cdm_ensure_flush_space(cmd, cs);
         if (!vk_command_buffer_has_error(&cmd->vk))
            hk_cdm_visibility_flush(dev, cs, alias_scope);
      }
      hk_cmd_buffer_end_compute(cmd);
      hk_sync_after_stream(cmd, cs, HK_SYNC_ALL);
   }
   hk_sync_barrier(cmd, HK_SYNC_COMPUTE, HK_SYNC_ALL);

   return disp->EndCommandBuffer(vk_cb);
}

static bool
cmd_has_g17p_storage_state(const struct hk_g17p_storage_cmd_state *st,
                           bool has_dev_entries)
{
   if (st->dirty.size != 0 || st->dormant_dirty.size != 0 ||
       st->dormant_intra_cb.size != 0 || st->decompresses.size != 0 ||
       st->uses.size != 0 ||
       (has_dev_entries &&
        (st->exposing.size != 0 || st->exposed.size != 0 ||
         st->expose_aliased_hidden_before_storage ||
         st->expose_aliased_hidden_after ||
         st->evict_vas_before_storage.size != 0 ||
         st->evict_vas_after.size != 0)) ||
       st->clean_before_storage.size != 0 || st->clean_after.size != 0 ||
       st->stale_meta.size != 0 || st->clean_meta.size != 0 ||
       (st->one_time_submit && !st->compressed_metas_released &&
        st->compressed_metas.size != 0) ||
       st->uses_storage_shader || st->writes_buffer_mem)
      return true;
   if (st->uncomp_writes.size != 0) {
      if (has_dev_entries)
         return true;
      util_dynarray_foreach(&st->uncomp_writes,
                            struct hk_g17p_storage_dirty_entry, uw) {
         if (uw->image &&
             !image_range_meta_uncomp_safe(uw->image, uw->base_mip,
                                           uw->mip_count, uw->base_layer,
                                           uw->layer_count))
            return true;
      }
   }
   return false;
}

bool
hk_g17p_storage_submit_has_external_signal(const struct vk_queue_submit *submit)
{
   if (!submit)
      return false;
   for (uint32_t i = 0; i < submit->signal_count; ++i) {
      const struct vk_sync *sync = submit->signals[i].sync;
      if (!sync)
         continue;
      if (!sync->type || !vk_sync_type_is_drm_syncobj(sync->type))
         return true;
      const enum vk_sync_flags flags = vk_sync_get_flags(sync);
      if (flags & (VK_SYNC_IS_SHAREABLE | VK_SYNC_IS_SHARED))
         return true;
   }
   return false;
}

static uint32_t
append_prep_items(struct hk_device *dev,
                  struct hk_g17p_storage_dev_state *dev_st,
                  struct hk_queue *queue,
                  struct hk_g17p_storage_submit_ctx *ctx,
                  struct util_dynarray *all_items,
                  const struct util_dynarray *entries, bool restore_on_fail,
                  uint32_t *first_item_out)
{
   const uint32_t first_item = (uint32_t)util_dynarray_num_elements(
      all_items, struct hk_g17p_storage_prep_item);
   uint32_t added = 0;

   util_dynarray_foreach(entries, struct hk_g17p_storage_dirty_entry, e) {
      if (!e->image)
         continue;
      const uint64_t base = hk_image_base_address(e->image, 0);
      if (!base)
         continue;
      struct hk_device_memory *mem = e->image->planes[0].mem;
      struct agx_bo *bo = mem ? mem->bo : NULL;
      if (bo)
         agx_bo_reference(bo);
      const struct hk_storage_meta *meta = image_meta(e->image);
      struct agx_bo *meta_bo = meta ? meta->bo : NULL;
      if (meta_bo)
         agx_bo_reference(meta_bo);

      /* g17p_storage_uncomp_mips was already updated in chronological order by
       * dev_apply_cmd_state_full() (Steps 3/3a/3b) or
       * dev_drain_queue_dirty_dev() before any trailing compressed writes in
       * Steps 5/6 cleared it; do not clobber it here, and defer adaptive
       * demotion counting until submit succeeds in submit_retire(). */

      util_dynarray_append_typed(all_items, struct hk_g17p_storage_prep_item,
                                 ((struct hk_g17p_storage_prep_item){
                                    .image_type = e->image->vk.image_type,
                                    .layout = e->image->planes[0].layout,
                                    .base_addr = base,
                                    .bo = bo,
                                    .meta_bo = meta_bo,
                                    .base_mip = e->base_mip,
                                    .mip_count = e->mip_count,
                                    .base_layer = e->base_layer,
                                    .layer_count = e->layer_count,
                                    .reset_only = e->reset_only,
                                 }));
      const struct hk_g17p_storage_inflight inf = {
         .id = ++dev_st->next_inflight_id,
         .image = e->image,
         .mem = mem,
         .queue = queue,
         .point = UINT64_MAX,
         .forgotten = false,
      };
      util_dynarray_append_typed(&dev_st->inflight,
                                 struct hk_g17p_storage_inflight, inf);
      util_dynarray_append_typed(&ctx->inflight_slots,
                                 struct hk_g17p_storage_inflight, inf);
      struct hk_g17p_storage_dirty_entry restore = *e;
      restore.skip_restore = !restore_on_fail;
      util_dynarray_append_typed(&ctx->prepped_dirty,
                                 struct hk_g17p_storage_dirty_entry, restore);
      added++;
   }

   if (first_item_out)
      *first_item_out = first_item;
   return added;
}

static void
append_prep_splice(struct hk_device *dev,
                   struct hk_g17p_storage_dev_state *dev_st,
                   struct hk_queue *queue,
                   struct hk_g17p_storage_submit_ctx *ctx,
                   struct util_dynarray *all_items,
                   struct util_dynarray *splices,
                   const struct util_dynarray *cb_prep, uint32_t before_cb_idx)
{
   if (cb_prep->size == 0)
      return;

   uint32_t first_item = 0;
   const uint32_t added = append_prep_items(
      dev, dev_st, queue, ctx, all_items, cb_prep, true, &first_item);
   if (added) {
      util_dynarray_append_typed(splices, struct hk_g17p_storage_splice,
                                 ((struct hk_g17p_storage_splice){
                                    .before_cb_idx = before_cb_idx,
                                    .first_item = first_item,
                                    .item_count = added,
                                 }));
   }
}

static VkResult
emit_prep_items(struct hk_device *dev, struct hk_queue *queue,
                struct hk_g17p_storage_dev_state *dev_st,
                struct hk_g17p_storage_submit_ctx *ctx,
                const struct hk_g17p_storage_prep_item *it_arr,
                uint32_t first_item, uint32_t item_count,
                struct vk_command_buffer **out_cbs, uint32_t *out_idx)
{
   uint32_t slot_idx = 0;
   VkCommandBuffer prep_vk_cb = VK_NULL_HANDLE;
   VkResult res = acquire_prep_slot(dev, queue, &slot_idx, &prep_vk_cb);
   if (res != VK_SUCCESS)
      return res;
   util_dynarray_append_typed(&ctx->used_slots, uint32_t, slot_idx);
   res = record_prep_cb(dev, prep_vk_cb, &it_arr[first_item], item_count);
   if (res != VK_SUCCESS)
      return res;
   VK_FROM_HANDLE(hk_cmd_buffer, prep_cmd, prep_vk_cb);
   out_cbs[(*out_idx)++] = &prep_cmd->vk;
   p_atomic_inc(&dev_st->stats.submit_prepends);
   return VK_SUCCESS;
}

static bool
build_intra_cb_slice(struct hk_cmd_buffer *slice, struct hk_cs *cs_buf,
                     const struct hk_cmd_buffer *source,
                     const struct hk_cs *first_cs, const struct hk_cs *last_cs,
                     bool is_first, bool is_last, unsigned *count_out)
{
   unsigned n_cs = 0;
   if (!hk_render_pack_build_slice(slice, cs_buf, source, first_cs, last_cs,
                                   is_last, !is_last, NULL, NULL, &n_cs))
      return false;

   for (unsigned j = 0; j < n_cs; ++j) {
      cs_buf[j].zclear.depth.start_from_value = false;
      cs_buf[j].zclear.stencil.start_from_value = false;
      cs_buf[j].cclear = NULL;
   }

   slice->uses_heap = source->uses_heap;
   slice->sync.heap_pass = source->sync.heap_pass;
   if (is_first) {
      slice->sync.has_unordered_start_ts = source->sync.has_unordered_start_ts;
      slice->sync.has_gpu_query_reset = source->sync.has_gpu_query_reset;
      slice->sync.host_flush_kinds = source->sync.host_flush_kinds;
      slice->state.uses_events = source->state.uses_events;
      slice->state.unpublished_cdm = source->state.unpublished_cdm;
      slice->state.unpublished_cdm_seq = source->state.unpublished_cdm_seq;
      /* Borrow read-only views of source->oq_ends and event_cmds for
       * submission tracking; hk_g17p_storage_submit_retire clears them
       * without freeing. */
      slice->oq_ends = source->oq_ends;
      slice->event_cmds = source->event_cmds;
   }
   if (is_last) {
      for (unsigned k = 0; k < HK_SYNC_NUM_KINDS; ++k) {
         for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
            const struct hk_sync_dep *req = &source->sync.req[k][sq];
            if (req->cut && !slice->sync.req[k][sq].cut) {
               hk_sync_dep_merge_prior(&slice->sync.req[k][sq],
                                       req->cut->sync.kind, UINT64_MAX);
            }
         }
      }
   }

   if (count_out)
      *count_out = n_cs;
   return true;
}

VkResult
hk_g17p_storage_submit_prepare(struct hk_device *dev, struct hk_queue *queue,
                               struct vk_queue_submit *submit,
                               struct hk_g17p_storage_submit_ctx *ctx,
                               struct vk_queue_submit **effective_out)
{
   ctx->active = false;
   ctx->stamp_submit_id = 0;
   ctx->has_saved_observed = false;
   ctx->effective = submit;
   *effective_out = submit;

   struct hk_g17p_storage_dev_state *dev_st = &dev->g17p_storage_decomp;
   if (!dev_st->initialized || !dev_st->enabled || !submit)
      return VK_SUCCESS;

   const bool has_dirty = p_atomic_read(&dev_st->dirty_count) != 0;
   const bool has_dormant = p_atomic_read(&dev_st->dormant_count) != 0;
   const bool has_dev_entries = has_dirty || has_dormant;
   const bool multi_queue_hint = p_atomic_read(&dev_st->created_queue_count) > 1;
   const bool track_sync =
      (submit->signal_count > 0 &&
       (has_dirty || (has_dormant && multi_queue_hint))) ||
      (submit->wait_count > 0 && has_dev_entries && multi_queue_hint);

   if (submit->command_buffer_count == 0 && !track_sync)
      return VK_SUCCESS;

   bool any_activity =
      has_dirty || track_sync ||
      (has_dormant && p_atomic_read(&dev_st->sparse_alias) != 0);
   if (!any_activity) {
      for (uint32_t i = 0; i < submit->command_buffer_count; ++i) {
         struct hk_cmd_buffer *cmd =
            container_of(submit->command_buffers[i], struct hk_cmd_buffer, vk);
         if (cmd_has_g17p_storage_state(&cmd->g17p_storage, has_dev_entries)) {
            any_activity = true;
            break;
         }
      }
   }
   if (!any_activity)
      return VK_SUCCESS;

   memset(ctx, 0, sizeof(*ctx));
   ctx->effective = submit;

   const uint64_t sub_n = p_atomic_inc_return(&dev_st->stats.submits);
   if (unlikely(dev_st->stats_enabled && (sub_n & 255u) == 0))
      hk_g17p_storage_stats_log(dev, "submit");

   struct util_dynarray all_items = UTIL_DYNARRAY_INIT;
   struct util_dynarray splices = UTIL_DYNARRAY_INIT;
   struct util_dynarray intra_splices = UTIL_DYNARRAY_INIT;
   struct util_dynarray cb_prep = UTIL_DYNARRAY_INIT;
   struct util_dynarray cb_intra = UTIL_DYNARRAY_INIT;
   struct util_dynarray cut_entries = UTIL_DYNARRAY_INIT;
   ctx->used_slots = UTIL_DYNARRAY_INIT;
   ctx->inflight_slots = UTIL_DYNARRAY_INIT;
   ctx->prepped_dirty = UTIL_DYNARRAY_INIT;

   const bool has_external_signal =
      hk_g17p_storage_submit_has_external_signal(submit);

   simple_mtx_lock(&dev_st->lock);
   const uint64_t submit_id = ++dev_st->next_submit_id;
   const bool multi_queue = p_atomic_read(&dev_st->created_queue_count) > 1;
   if (submit->wait_count > 0 && dev_st->sync_signals.size != 0) {
      ctx->saved_observed = UTIL_DYNARRAY_INIT;
      util_dynarray_foreach(&queue->g17p_storage.observed,
                            struct hk_g17p_storage_queue_clock, clk) {
         util_dynarray_append_typed(&ctx->saved_observed,
                                    struct hk_g17p_storage_queue_clock, *clk);
      }
      ctx->has_saved_observed = true;
   }
   hk_g17p_storage_dev_observe_waits(dev_st, queue, submit);
   for (uint32_t i = 0; i < submit->command_buffer_count; ++i) {
      struct hk_cmd_buffer *cmd =
         container_of(submit->command_buffers[i], struct hk_cmd_buffer, vk);
      util_dynarray_clear(&cb_prep);
      util_dynarray_clear(&cb_intra);

      hk_g17p_storage_dev_apply_cmd_state_full(
         dev, dev_st, queue, submit_id, submit, &cmd->g17p_storage, &cb_prep,
         &cb_intra);

      if (unlikely(cb_intra.size != 0)) {
         struct hk_g17p_storage_intra_cb_entry *ic_arr = cb_intra.data;
         const size_t ic_count = util_dynarray_num_elements(
            &cb_intra, struct hk_g17p_storage_intra_cb_entry);
         const bool list_valid =
            cmd->control_streams.next != NULL &&
            !list_is_empty(&cmd->control_streams);

         if (list_valid) {
            list_for_each_entry(struct hk_cs, cs, &cmd->control_streams, node) {
               util_dynarray_clear(&cut_entries);
               for (size_t k = 0; k < ic_count; ++k) {
                  if (ic_arr[k].after_cs == cs) {
                     util_dynarray_append_typed(
                        &cut_entries, struct hk_g17p_storage_dirty_entry,
                        ic_arr[k].entry);
                     ic_arr[k].after_cs = NULL; /* mark matched */
                  }
               }
               if (cut_entries.size != 0) {
                  uint32_t first_item = 0;
                  const uint32_t added = append_prep_items(
                     dev, dev_st, queue, ctx, &all_items, &cut_entries, false,
                     &first_item);
                  if (added) {
                     util_dynarray_append_typed(
                        &intra_splices, struct hk_g17p_storage_intra_splice,
                        ((struct hk_g17p_storage_intra_splice){
                           .cb_idx = i,
                           .after_cs = cs,
                           .first_item = first_item,
                           .item_count = added,
                        }));
                  }
               }
            }
         }
         /* Any entry whose after_cs was not in control_streams must NOT be
          * turned into a pre-CB prep (its write happens inside the CB).
          * Promote it into dev_st->dirty so subsequent CBs / drains see it. */
         bool promoted_unmatched = false;
         for (size_t k = 0; k < ic_count; ++k) {
            if (ic_arr[k].after_cs != NULL && ic_arr[k].entry.image) {
               struct hk_g17p_storage_dirty_entry tagged = ic_arr[k].entry;
               tagged.producer_queue = queue;
               tagged.producer_point = queue ? UINT64_MAX : 0;
               tagged.producer_submit_id = submit_id;
               tagged.covered_by_intra_cb = false;
               util_dynarray_foreach(&cmd->g17p_storage.evict_vas_after,
                                     struct hk_g17p_storage_va_range, vr) {
                  if (image_meta(tagged.image) &&
                      entry_is_aliased_by(&tagged, vr->va_lo, vr->va_hi,
                                          vr->keep_image))
                     tagged.reset_only = true;
               }
               image_clear_uncomp_mips(tagged.image, tagged.base_mip,
                                       tagged.mip_count, tagged.base_layer,
                                       tagged.layer_count);
               dev_supersede_overlapping(dev, dev_st, queue, &tagged, true);
               dynarray_add_entry(&dev_st->dirty, &tagged);
               p_atomic_set(&tagged.image->g17p_storage_dev_dirty, 1);
               promoted_unmatched = true;
            }
         }
         if (promoted_unmatched) {
            dev_sync_dirty_count(dev_st);
            dev_sync_dormant_count(dev_st);
         }
      }

      append_prep_splice(dev, dev_st, queue, ctx, &all_items, &splices,
                         &cb_prep, i);
   }

   /* Trailing post-prep drain policy:
    * - External/exported syncobj signals or multi-queue signalling submits
    *   (created_queue_count > 1) drain all non-dormant dirty entries produced
    *   by this queue before signals fire. Dormant images and demoted images
    *   have no dev_st->dirty entries, so they incur zero drains. Another
    *   queue of this device cannot use a hidden image as storage before a
    *   barrier exposes it, so only an external signal drains those.
    * - Single-queue internal timeline/binary semaphore signals skip trailing
    *   drains for non-buffer-aliased images, draining only buffer-aliased
    *   dirty entries. */
   if (dev_st->dirty.size != 0 || dev_st->dormant.size != 0) {
      const bool drain_all_queue =
         has_external_signal || (multi_queue && submit->signal_count > 0);
      util_dynarray_clear(&cb_prep);
      dev_drain_queue_dirty_dev(
         dev, dev_st, queue, !drain_all_queue /* buf_alias_only */,
         !has_external_signal /* keep_hidden */, &cb_prep);
      append_prep_splice(dev, dev_st, queue, ctx, &all_items, &splices,
                         &cb_prep, submit->command_buffer_count);
   }
   if (dev_st->dirty.size != 0 || dev_st->dormant.size != 0) {
      ctx->stamp_submit_id = submit_id;
      hk_g17p_storage_dev_note_signals(dev_st, queue, submit_id, submit);
   } else if (ctx->prepped_dirty.size != 0) {
      ctx->stamp_submit_id = submit_id;
   }
   dev_sync_inflight_count(dev_st);
   simple_mtx_unlock(&dev_st->lock);
   util_dynarray_fini(&cb_prep);
   util_dynarray_fini(&cb_intra);
   util_dynarray_fini(&cut_entries);

   const uint32_t splice_count = (uint32_t)util_dynarray_num_elements(
      &splices, struct hk_g17p_storage_splice);
   const uint32_t intra_count = (uint32_t)util_dynarray_num_elements(
      &intra_splices, struct hk_g17p_storage_intra_splice);
   if (splice_count == 0 && intra_count == 0) {
      util_dynarray_fini(&all_items);
      util_dynarray_fini(&splices);
      util_dynarray_fini(&intra_splices);
      util_dynarray_fini(&ctx->used_slots);
      util_dynarray_fini(&ctx->inflight_slots);
      util_dynarray_fini(&ctx->prepped_dirty);
      return VK_SUCCESS;
   }

   const struct hk_g17p_storage_splice *sp_arr = splices.data;
   const struct hk_g17p_storage_intra_splice *isp_arr = intra_splices.data;
   const struct hk_g17p_storage_prep_item *it_arr = all_items.data;

   uint32_t total_slices = 0;
   uint32_t total_slice_cs = 0;
   uint32_t total_cbs = submit->command_buffer_count + splice_count;
   if (unlikely(intra_count != 0)) {
      uint32_t isp_scan = 0;
      for (uint32_t i = 0; i < submit->command_buffer_count; ++i) {
         uint32_t first_k = isp_scan;
         while (isp_scan < intra_count && isp_arr[isp_scan].cb_idx == i)
            isp_scan++;
         const uint32_t k = isp_scan - first_k;
         if (!k)
            continue;

         struct hk_cmd_buffer *cmd =
            container_of(submit->command_buffers[i], struct hk_cmd_buffer, vk);
         const struct hk_cs *last_cs =
            list_last_entry(&cmd->control_streams, struct hk_cs, node);
         if (k == 1 && isp_arr[first_k].after_cs == last_cs) {
            /* Cut at very end of CB: emit original CB + 1 prep CB, 0 slices. */
            total_cbs += 1;
         } else {
            const bool has_tail = isp_arr[isp_scan - 1].after_cs != last_cs;
            const uint32_t n_slices = k + (has_tail ? 1 : 0);
            uint32_t n_cs = 0;
            list_for_each_entry(const struct hk_cs, cs, &cmd->control_streams,
                                node) {
               (void)cs;
               n_cs++;
            }
            total_slices += n_slices;
            total_slice_cs += n_cs;
            /* Replace 1 original CB with n_slices + k prep CBs. */
            total_cbs += (n_slices - 1) + k;
         }
      }
   }

   struct vk_command_buffer **out_cbs;
   bool alloc_ok = true;
   if (total_slices > 0) {
      ctx->slices = calloc(total_slices, sizeof(*ctx->slices));
      ctx->slice_cs = malloc(total_slice_cs * sizeof(*ctx->slice_cs));
      if (!ctx->slices || !ctx->slice_cs)
         alloc_ok = false;
   }
   if (total_cbs <= HK_G17P_STORAGE_SUBMIT_INLINE_CBS) {
      out_cbs = ctx->inline_cbs;
   } else {
      ctx->heap_cbs = malloc(total_cbs * sizeof(*out_cbs));
      if (!ctx->heap_cbs)
         alloc_ok = false;
      out_cbs = ctx->heap_cbs;
   }
   if (!alloc_ok) {
      util_dynarray_foreach(&all_items, struct hk_g17p_storage_prep_item, it) {
         agx_bo_unreference(&dev->dev, it->bo);
         agx_bo_unreference(&dev->dev, it->meta_bo);
      }
      util_dynarray_fini(&all_items);
      util_dynarray_fini(&splices);
      util_dynarray_fini(&intra_splices);
      ctx->active = true;
      hk_g17p_storage_submit_retire(dev, queue, ctx,
                                    VK_ERROR_OUT_OF_HOST_MEMORY, 0);
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   uint32_t sp_idx = 0;
   uint32_t isp_idx = 0;
   uint32_t slice_cs_off = 0;
   uint32_t out_idx = 0;
   VkResult res = VK_SUCCESS;

   for (uint32_t i = 0; i < submit->command_buffer_count; ++i) {
      if (sp_idx < splice_count && sp_arr[sp_idx].before_cb_idx == i) {
         res = emit_prep_items(dev, queue, dev_st, ctx, it_arr,
                               sp_arr[sp_idx].first_item,
                               sp_arr[sp_idx].item_count, out_cbs, &out_idx);
         if (res != VK_SUCCESS)
            break;
         sp_idx++;
      }

      if (unlikely(isp_idx < intra_count && isp_arr[isp_idx].cb_idx == i)) {
         uint32_t first_k = isp_idx;
         while (isp_idx < intra_count && isp_arr[isp_idx].cb_idx == i)
            isp_idx++;
         const uint32_t k = isp_idx - first_k;
         struct hk_cmd_buffer *cmd =
            container_of(submit->command_buffers[i], struct hk_cmd_buffer, vk);
         const struct hk_cs *first_cs =
            list_first_entry(&cmd->control_streams, struct hk_cs, node);
         const struct hk_cs *last_cs =
            list_last_entry(&cmd->control_streams, struct hk_cs, node);

         if (k == 1 && isp_arr[first_k].after_cs == last_cs) {
            out_cbs[out_idx++] = submit->command_buffers[i];
            res = emit_prep_items(dev, queue, dev_st, ctx, it_arr,
                                  isp_arr[first_k].first_item,
                                  isp_arr[first_k].item_count, out_cbs,
                                  &out_idx);
            if (res != VK_SUCCESS)
               break;
         } else {
            const struct hk_cs *seg_first = first_cs;
            bool is_first = true;
            for (uint32_t m = first_k; m < isp_idx; ++m) {
               const struct hk_cs *cut_cs = isp_arr[m].after_cs;
               const bool is_last =
                  (m + 1 == isp_idx) && (cut_cs == last_cs);
               struct hk_cmd_buffer *sl = &ctx->slices[ctx->slice_count];
               unsigned n_cs = 0;
               if (!build_intra_cb_slice(sl, ctx->slice_cs + slice_cs_off, cmd,
                                         seg_first, cut_cs, is_first, is_last,
                                         &n_cs)) {
                  res = vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
                  break;
               }
               ctx->slice_count++;
               slice_cs_off += n_cs;
               is_first = false;
               out_cbs[out_idx++] = &sl->vk;

               res = emit_prep_items(dev, queue, dev_st, ctx, it_arr,
                                     isp_arr[m].first_item,
                                     isp_arr[m].item_count, out_cbs, &out_idx);
               if (res != VK_SUCCESS)
                  break;

               seg_first = (cut_cs->node.next != &cmd->control_streams)
                              ? list_entry(cut_cs->node.next,
                                           const struct hk_cs, node)
                              : NULL;
            }
            if (res != VK_SUCCESS)
               break;
            if (seg_first != NULL) {
               struct hk_cmd_buffer *sl = &ctx->slices[ctx->slice_count];
               unsigned n_cs = 0;
               if (!build_intra_cb_slice(sl, ctx->slice_cs + slice_cs_off, cmd,
                                         seg_first, last_cs, is_first, true,
                                         &n_cs)) {
                  res = vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
                  break;
               }
               ctx->slice_count++;
               slice_cs_off += n_cs;
               out_cbs[out_idx++] = &sl->vk;
            }
         }
      } else {
         out_cbs[out_idx++] = submit->command_buffers[i];
      }
   }
   if (res == VK_SUCCESS && sp_idx < splice_count &&
       sp_arr[sp_idx].before_cb_idx == submit->command_buffer_count) {
      res = emit_prep_items(dev, queue, dev_st, ctx, it_arr,
                            sp_arr[sp_idx].first_item,
                            sp_arr[sp_idx].item_count, out_cbs, &out_idx);
   }

   util_dynarray_foreach(&all_items, struct hk_g17p_storage_prep_item, it) {
      agx_bo_unreference(&dev->dev, it->bo);
      agx_bo_unreference(&dev->dev, it->meta_bo);
   }
   util_dynarray_fini(&all_items);
   util_dynarray_fini(&splices);
   util_dynarray_fini(&intra_splices);

   if (res != VK_SUCCESS) {
      ctx->active = true;
      hk_g17p_storage_submit_retire(dev, queue, ctx, res, 0);
      return res;
   }

   ctx->effective_storage = *submit;
   ctx->effective_storage.command_buffers = out_cbs;
   ctx->effective_storage.command_buffer_count = out_idx;
   ctx->effective = &ctx->effective_storage;
   ctx->active = true;
   *effective_out = ctx->effective;
   return VK_SUCCESS;
}

static void
dev_stamp_submit_points(struct hk_g17p_storage_dev_state *dev_st,
                        struct hk_queue *queue, uint64_t submit_id,
                        uint64_t assigned_point, bool failed)
{
   if (!submit_id || !dev_st)
      return;

   util_dynarray_foreach(&dev_st->dirty, struct hk_g17p_storage_dirty_entry,
                         e) {
      if (e->producer_submit_id == submit_id &&
          e->producer_point == UINT64_MAX)
         e->producer_point = assigned_point;
   }
   util_dynarray_foreach(&dev_st->dormant,
                         struct hk_g17p_storage_dirty_entry, e) {
      if (e->producer_submit_id == submit_id &&
          e->producer_point == UINT64_MAX)
         e->producer_point = assigned_point;
   }
   if (queue && dev_st->sync_signals.size != 0) {
      struct hk_g17p_storage_sync_signal *sigs = dev_st->sync_signals.data;
      const size_t scount = util_dynarray_num_elements(
         &dev_st->sync_signals, struct hk_g17p_storage_sync_signal);
      size_t sout = 0;
      for (size_t i = 0; i < scount; ++i) {
         if (failed && sigs[i].owner_queue == queue &&
             sigs[i].owner_submit_id == submit_id) {
            util_dynarray_fini(&sigs[i].clocks);
            continue;
         }
         struct hk_g17p_storage_queue_clock *clks = sigs[i].clocks.data;
         const size_t ccount = util_dynarray_num_elements(
            &sigs[i].clocks, struct hk_g17p_storage_queue_clock);
         size_t cout = 0;
         for (size_t k = 0; k < ccount; ++k) {
            if (clks[k].queue == queue && clks[k].submit_id == submit_id &&
                clks[k].point == UINT64_MAX) {
               if (failed || assigned_point == 0)
                  continue;
               clks[k].point = assigned_point;
            }
            clks[cout++] = clks[k];
         }
         sigs[i].clocks.size =
            cout * sizeof(struct hk_g17p_storage_queue_clock);
         if (cout == 0) {
            util_dynarray_fini(&sigs[i].clocks);
            continue;
         }
         sigs[sout++] = sigs[i];
      }
      dev_st->sync_signals.size =
         sout * sizeof(struct hk_g17p_storage_sync_signal);
   }
   if (dev_st->dirty.size == 0 && dev_st->dormant.size == 0 &&
       dev_st->inflight.size == 0)
      dev_clear_sync_signals(dev_st);
}

void
hk_g17p_storage_stamp_submit_points(struct hk_g17p_storage_dev_state *dev_st,
                                    struct hk_queue *queue, uint64_t submit_id,
                                    uint64_t assigned_point)
{
   dev_stamp_submit_points(dev_st, queue, submit_id, assigned_point,
                           assigned_point == 0);
}

static void
restore_saved_observed(struct hk_queue *queue,
                       const struct hk_g17p_storage_submit_ctx *ctx)
{
   util_dynarray_clear(&queue->g17p_storage.observed);
   util_dynarray_foreach(&ctx->saved_observed,
                         struct hk_g17p_storage_queue_clock, clk) {
      util_dynarray_append_typed(&queue->g17p_storage.observed,
                                 struct hk_g17p_storage_queue_clock, *clk);
   }
}

void
hk_g17p_storage_submit_retire(struct hk_device *dev, struct hk_queue *queue,
                              struct hk_g17p_storage_submit_ctx *ctx,
                              VkResult submit_result, uint64_t final_timeline)
{
   const bool failed = submit_result != VK_SUCCESS;
   const uint64_t assigned_point = failed ? 0 : final_timeline;
   struct hk_g17p_storage_dev_state *dev_st = &dev->g17p_storage_decomp;

   if (!ctx->active) {
      if (dev_st->initialized &&
          (ctx->stamp_submit_id != 0 || (failed && ctx->has_saved_observed))) {
         simple_mtx_lock(&dev_st->lock);
         if (ctx->stamp_submit_id != 0) {
            dev_stamp_submit_points(dev_st, queue, ctx->stamp_submit_id,
                                    assigned_point, failed);
            ctx->stamp_submit_id = 0;
         }
         if (failed && ctx->has_saved_observed)
            restore_saved_observed(queue, ctx);
         simple_mtx_unlock(&dev_st->lock);
      }
      if (ctx->has_saved_observed) {
         util_dynarray_fini(&ctx->saved_observed);
         ctx->has_saved_observed = false;
      }
      return;
   }

   struct hk_g17p_storage_prep_slot *slots = queue->g17p_storage.slots.data;
   const size_t n_slots =
      util_dynarray_num_elements(&queue->g17p_storage.slots,
                                 struct hk_g17p_storage_prep_slot);
   util_dynarray_foreach(&ctx->used_slots, uint32_t, idx) {
      if (*idx < n_slots)
         slots[*idx].done_point = assigned_point;
   }

   if (dev_st->initialized &&
       (ctx->inflight_slots.size != 0 || ctx->stamp_submit_id != 0 ||
        (failed && ctx->has_saved_observed))) {
      simple_mtx_lock(&dev_st->lock);
      if (ctx->inflight_slots.size != 0) {
         struct hk_g17p_storage_inflight *items = dev_st->inflight.data;
         const size_t count =
            util_dynarray_num_elements(&dev_st->inflight,
                                       struct hk_g17p_storage_inflight);
         const struct hk_g17p_storage_inflight *ours = ctx->inflight_slots.data;
         const size_t n_ours =
            util_dynarray_num_elements(&ctx->inflight_slots,
                                       struct hk_g17p_storage_inflight);
         const struct hk_g17p_storage_dirty_entry *prepped =
            ctx->prepped_dirty.data;
         const size_t n_prepped =
            util_dynarray_num_elements(&ctx->prepped_dirty,
                                       struct hk_g17p_storage_dirty_entry);
         bool restored_dirty = false;

         /* Assign final timeline points to the entries added by this submit.
          * On a successful submit, count real prep decompresses toward
          * adaptive demotion. On a failed submit, clear uncomp_mips for all
          * inflight slots (including cb_intra) and restore popped dirty
          * entries unless the image or its backing memory was already
          * forgotten while the submit was pending. */
         for (size_t k = 0; k < n_ours; ++k) {
            for (size_t i = 0; i < count; ++i) {
               if (items[i].id == ours[k].id && items[i].point == UINT64_MAX) {
                  items[i].point = assigned_point;
                  if (!items[i].forgotten && k < n_prepped &&
                      prepped[k].image) {
                     if (!failed) {
                        if (!prepped[k].reset_only)
                           note_decompress_count(dev_st, prepped[k].image);
                     } else {
                        image_clear_uncomp_mips(prepped[k].image,
                                                prepped[k].base_mip,
                                                prepped[k].mip_count,
                                                prepped[k].base_layer,
                                                prepped[k].layer_count);
                        if (!prepped[k].skip_restore) {
                           struct hk_g17p_storage_dirty_entry restored =
                              prepped[k];
                           restored.skip_restore = false;
                           if (restored.producer_point == UINT64_MAX &&
                               (restored.producer_submit_id ==
                                   ctx->stamp_submit_id ||
                                ctx->stamp_submit_id == 0)) {
                              restored.producer_point = 0;
                              restored.producer_submit_id = 0;
                           }
                           dynarray_add_entry(&dev_st->dirty, &restored);
                           p_atomic_set(
                              &restored.image->g17p_storage_dev_dirty, 1);
                           restored_dirty = true;
                        }
                     }
                  }
                  break;
               }
            }
         }
         if (restored_dirty)
            dev_sync_dirty_count(dev_st);

         /* Reap any completed or cancelled inflight entries. */
         struct hk_storage_meta *reaped_metas[8];
         unsigned n_reaped_metas = 0;
         size_t out = 0;
         for (size_t i = 0; i < count; ++i) {
            const struct hk_g17p_storage_inflight e = items[i];
            const bool completed =
               (!failed && e.point == 0) ||
               (e.point != 0 && e.point != UINT64_MAX && e.queue &&
                p_atomic_read(&e.queue->drm.signalled_value) >= e.point);
            if (e.point == 0 || completed) {
               if (completed && !e.forgotten) {
                  struct hk_storage_meta *m = image_meta(e.image);
                  if (m && n_reaped_metas < ARRAY_SIZE(reaped_metas))
                     reaped_metas[n_reaped_metas++] = m;
               }
               continue;
            }
            items[out++] = e;
         }
         dev_st->inflight.size = out * sizeof(struct hk_g17p_storage_inflight);
         dev_sync_inflight_count(dev_st);
         for (unsigned r = 0; r < n_reaped_metas; ++r)
            meta_try_mark_permanently_clean_locked(dev_st, reaped_metas[r]);
      }
      if (ctx->stamp_submit_id != 0) {
         dev_stamp_submit_points(dev_st, queue, ctx->stamp_submit_id,
                                 assigned_point, failed);
         ctx->stamp_submit_id = 0;
      }
      if (failed && ctx->has_saved_observed)
         restore_saved_observed(queue, ctx);
      simple_mtx_unlock(&dev_st->lock);
   }

   for (uint32_t i = 0; i < ctx->slice_count; ++i) {
      ctx->slices[i].oq_ends = (struct util_dynarray)UTIL_DYNARRAY_INIT;
      ctx->slices[i].event_cmds = (struct util_dynarray)UTIL_DYNARRAY_INIT;
      util_dynarray_fini(&ctx->slices[i].sync_pass_records);
   }
   free(ctx->slices);
   ctx->slices = NULL;
   ctx->slice_count = 0;
   free(ctx->slice_cs);
   ctx->slice_cs = NULL;

   free(ctx->heap_cbs);
   ctx->heap_cbs = NULL;
   util_dynarray_fini(&ctx->used_slots);
   util_dynarray_fini(&ctx->inflight_slots);
   util_dynarray_fini(&ctx->prepped_dirty);
   if (ctx->has_saved_observed) {
      util_dynarray_fini(&ctx->saved_observed);
      ctx->has_saved_observed = false;
   }
   ctx->active = false;
}
