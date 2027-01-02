/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "agx_bindless.h"
#include "agx_native_descriptor.h"
#include "agx_state.h"

#include "aurora/compiler/agx_nir_texture.h"
#include "aurora/lib/agx_bo.h"
#include "aurora/lib/agx_chip.h"
#include "aurora/lib/agx_device.h"
#include "util/u_helpers.h"
#include "util/u_inlines.h"
#include "util/u_math.h"
#include "util/u_memory.h"
#include "util/u_range.h"

#define AGX_BINDLESS_SINGLE_PERSISTENT_SLOTS 8192u
#define AGX_BINDLESS_SINGLE_RING_RECORDS     16384u

static void *
bindless_slot_ptr_locked(struct agx_bindless_state *b, uint32_t slot)
{
   if (slot >= b->max_slots)
      return NULL;

   if (!b->chunked)
      return (uint8_t *)b->single_map + (size_t)slot * b->slot_size;

   uint32_t chunk = slot >> AGX_BINDLESS_SLOTS_PER_CHUNK_SHIFT;
   if (chunk >= AGX_BINDLESS_MAX_PERSISTENT_CHUNKS || !b->chunk_maps[chunk])
      return NULL;

   uint32_t off = slot & (AGX_BINDLESS_SLOTS_PER_CHUNK - 1);
   return (uint8_t *)b->chunk_maps[chunk] + (size_t)off * b->slot_size;
}

static bool
bindless_ensure_chunk_locked(struct agx_screen *screen, uint32_t chunk)
{
   struct agx_bindless_state *b = &screen->bindless;
   struct agx_device *dev = &screen->dev;

   if (!b->chunked)
      return b->single_bo != NULL;

   if (chunk >= AGX_BINDLESS_MAX_PERSISTENT_CHUNKS)
      return false;

   if (b->chunks[chunk])
      return true;

   struct agx_bo *bo =
      agx_bo_create(dev, b->chunk_bytes, AIL_PAGESIZE, 0, "Bindless tex chunk");
   if (!bo)
      return false;

   void *map = agx_bo_map(bo);
   if (!map) {
      agx_bo_unreference(dev, bo);
      return false;
   }
   memset(map, 0, b->chunk_bytes);

   uint64_t va = b->tex_base_va + (uint64_t)chunk * b->chunk_bytes;
   uint32_t flags = DRM_ASAHI_BIND_READ | DRM_ASAHI_BIND_WRITE;
   if (agx_bo_bind(dev, bo, va, b->chunk_bytes, 0, flags) != 0) {
      agx_bo_unreference(dev, bo);
      return false;
   }

   b->chunks[chunk] = bo;
   b->chunk_maps[chunk] = map;
   if (chunk + 1 > b->chunk_count)
      b->chunk_count = chunk + 1;
   return true;
}

static bool
bindless_ensure_ring_chunk_locked(struct agx_screen *screen, uint32_t chunk)
{
   struct agx_bindless_state *b = &screen->bindless;
   struct agx_device *dev = &screen->dev;

   if (!b->chunked)
      return b->single_bo != NULL;

   if (chunk >= AGX_BINDLESS_RING_CHUNKS)
      return false;

   if (b->ring_chunks[chunk])
      return true;

   struct agx_bo *bo =
      agx_bo_create(dev, b->chunk_bytes, AIL_PAGESIZE, 0, "Bindless ring chunk");
   if (!bo)
      return false;

   void *map = agx_bo_map(bo);
   if (!map) {
      agx_bo_unreference(dev, bo);
      return false;
   }
   memset(map, 0, b->chunk_bytes);

   uint64_t ring_base_va =
      b->tex_base_va + (uint64_t)b->ring_base_record * b->desc_size;
   uint64_t va = ring_base_va + (uint64_t)chunk * b->chunk_bytes;
   uint32_t flags = DRM_ASAHI_BIND_READ | DRM_ASAHI_BIND_WRITE;
   if (agx_bo_bind(dev, bo, va, b->chunk_bytes, 0, flags) != 0) {
      agx_bo_unreference(dev, bo);
      return false;
   }

   b->ring_chunks[chunk] = bo;
   b->ring_maps[chunk] = map;
   if (chunk + 1 > b->ring_chunk_count)
      b->ring_chunk_count = chunk + 1;
   return true;
}

static void
bindless_write_null_slot_locked(struct agx_screen *screen, uint32_t slot)
{
   struct agx_bindless_state *b = &screen->bindless;
   uint8_t *base = bindless_slot_ptr_locked(b, slot);
   if (!base)
      return;

   const enum agx_descriptor_generation gen =
      agx_chip_descriptor_generation(screen->dev.chip);

   memset(base, 0, b->slot_size);
   agx_gallium_set_null_native_texture(
      gen, (struct agx_gallium_texture_descriptor *)base);
   agx_gallium_set_null_native_pbe(
      gen, (struct agx_gallium_pbe_descriptor *)(base + b->desc_size));
}

static bool
bindless_ensure_heaps_locked(struct agx_screen *screen)
{
   struct agx_bindless_state *b = &screen->bindless;
   struct agx_device *dev = &screen->dev;

   if (b->heap_ready)
      return true;

   const enum agx_descriptor_generation gen =
      agx_chip_descriptor_generation(dev->chip);
   const unsigned desc_size = agx_gallium_texture_descriptor_size(gen);
   if (!desc_size)
      return false;

   b->desc_size = desc_size;
   b->slot_size = AGX_BINDLESS_SLOT_RECORDS * desc_size;
   b->chunk_bytes = AGX_BINDLESS_SLOTS_PER_CHUNK * b->slot_size;
   assert(b->chunk_bytes % AIL_PAGESIZE == 0);

   b->chunked = agx_chip_has_sparse_binding(dev->chip) && !dev->is_virtio;

   if (b->chunked) {
      b->max_slots = AGX_BINDLESS_MAX_SLOTS;
      b->ring_base_record = b->max_slots * AGX_BINDLESS_SLOT_RECORDS;
      b->ring_capacity_records =
         (AGX_BINDLESS_RING_CHUNKS * b->chunk_bytes) / b->desc_size;

      uint64_t total_va =
         (uint64_t)(AGX_BINDLESS_MAX_PERSISTENT_CHUNKS +
                    AGX_BINDLESS_RING_CHUNKS) *
         b->chunk_bytes;
      b->tex_va = agx_va_alloc(dev, total_va, AIL_PAGESIZE, 0, 0);
      if (!b->tex_va)
         return false;
      b->tex_base_va = b->tex_va->addr;

      if (!bindless_ensure_chunk_locked(screen, 0)) {
         agx_va_free(dev, b->tex_va, false);
         b->tex_va = NULL;
         return false;
      }
   } else {
      b->max_slots = AGX_BINDLESS_SINGLE_PERSISTENT_SLOTS;
      b->ring_base_record = b->max_slots * AGX_BINDLESS_SLOT_RECORDS;
      b->ring_capacity_records = AGX_BINDLESS_SINGLE_RING_RECORDS;

      size_t total_B =
         (size_t)b->max_slots * b->slot_size +
         (size_t)b->ring_capacity_records * b->desc_size;
      b->single_bo = agx_bo_create(dev, align64(total_B, AIL_PAGESIZE),
                                   AIL_PAGESIZE, 0, "Bindless tex heap");
      if (!b->single_bo)
         return false;
      b->single_map = agx_bo_map(b->single_bo);
      if (!b->single_map) {
         agx_bo_unreference(dev, b->single_bo);
         b->single_bo = NULL;
         return false;
      }
      memset(b->single_map, 0, total_B);
      b->tex_base_va = b->single_bo->va->addr;
   }

   /* Sampler heap: slot 0 is reserved for texelFetch. */
   const bool agx3 = agx_chip_agx3_path(dev->chip);
   b->sampler_stride =
      agx3 ? agx_chip_sampler_heap_element_size(dev->chip) : AGX_SAMPLER_LENGTH;
   b->sampler_capacity =
      agx3 ? AGX_BINDLESS_MAX_SAMPLERS : AGX_SAMPLER_HEAP_SIZE;
   assert(b->sampler_stride >= AGX_SAMPLER_LENGTH && b->sampler_stride <= 32);

   b->sampler_bo =
      agx_bo_create(dev,
                    align64((size_t)b->sampler_capacity * b->sampler_stride,
                            AIL_PAGESIZE),
                    AIL_PAGESIZE, 0, "Bindless sampler heap");
   if (!b->sampler_bo)
      goto fail_sampler;

   b->sampler_map = agx_bo_map(b->sampler_bo);
   if (!b->sampler_map)
      goto fail_sampler;

   memset(b->sampler_map, 0, (size_t)b->sampler_capacity * b->sampler_stride);
   b->sampler_shadow = CALLOC(b->sampler_capacity, b->sampler_stride);
   b->sampler_refcount = CALLOC(b->sampler_capacity, sizeof(uint32_t));
   b->sampler_dedup = _mesa_hash_table_u64_create(NULL);
   if (!b->sampler_shadow || !b->sampler_refcount || !b->sampler_dedup)
      goto fail_sampler;

   if (agx3) {
      agx_gallium_pack_g17p_txf_sampler(
         dev->chip, (struct agx_gallium_sampler_descriptor *)b->sampler_map);
   } else {
      agx_pack_txf_sampler((struct agx_sampler_packed *)b->sampler_map);
   }
   memcpy(b->sampler_shadow, b->sampler_map, b->sampler_stride);
   b->sampler_refcount[0] = UINT32_MAX;
   b->sampler_count = 1;

   /* Reserve slot 0 as null descriptor. */
   unsigned null_slot = util_idalloc_alloc(&b->slot_alloc);
   assert(null_slot == 0);
   bindless_write_null_slot_locked(screen, 0);

   b->heap_ready = true;
   return true;

fail_sampler:
   _mesa_hash_table_u64_destroy(b->sampler_dedup);
   b->sampler_dedup = NULL;
   FREE(b->sampler_shadow);
   b->sampler_shadow = NULL;
   FREE(b->sampler_refcount);
   b->sampler_refcount = NULL;
   if (b->sampler_bo) {
      agx_bo_unreference(dev, b->sampler_bo);
      b->sampler_bo = NULL;
      b->sampler_map = NULL;
   }
   if (b->chunked) {
      for (unsigned i = 0; i < b->chunk_count; ++i) {
         agx_bo_unreference(dev, b->chunks[i]);
         b->chunks[i] = NULL;
         b->chunk_maps[i] = NULL;
      }
      b->chunk_count = 0;
      if (b->tex_va) {
         agx_va_free(dev, b->tex_va, true);
         b->tex_va = NULL;
      }
   } else if (b->single_bo) {
      agx_bo_unreference(dev, b->single_bo);
      b->single_bo = NULL;
      b->single_map = NULL;
   }
   return false;
}

bool
agx_bindless_ensure_heaps(struct agx_screen *screen)
{
   struct agx_bindless_state *b = &screen->bindless;
   simple_mtx_lock(&b->lock);
   bool ok = bindless_ensure_heaps_locked(screen);
   simple_mtx_unlock(&b->lock);
   return ok;
}

void
agx_bindless_screen_init(struct agx_screen *screen)
{
   struct agx_bindless_state *b = &screen->bindless;
   memset(b, 0, sizeof(*b));
   simple_mtx_init(&b->lock, mtx_plain);
   util_idalloc_init(&b->slot_alloc, 64);
   b->tex_handles = _mesa_hash_table_u64_create(NULL);
   b->img_handles = _mesa_hash_table_u64_create(NULL);
   b->initialized = true;
}

static void
destroy_tex_handle_entry(struct agx_bindless_tex_handle *h)
{
   if (!h)
      return;
   pipe_sampler_view_reference(&h->view, NULL);
   FREE(h);
}

static void
destroy_img_handle_entry(struct agx_bindless_img_handle *h)
{
   if (!h)
      return;
   pipe_resource_reference(&h->view.resource, NULL);
   FREE(h);
}

void
agx_bindless_screen_finish(struct agx_screen *screen)
{
   struct agx_bindless_state *b = &screen->bindless;
   struct agx_device *dev = &screen->dev;

   if (!b->initialized)
      return;

   if (b->tex_handles) {
      hash_table_u64_foreach(b->tex_handles, entry) {
         destroy_tex_handle_entry(entry.data);
      }
      _mesa_hash_table_u64_destroy(b->tex_handles);
      b->tex_handles = NULL;
   }

   if (b->img_handles) {
      hash_table_u64_foreach(b->img_handles, entry) {
         destroy_img_handle_entry(entry.data);
      }
      _mesa_hash_table_u64_destroy(b->img_handles);
      b->img_handles = NULL;
   }

   _mesa_hash_table_u64_destroy(b->sampler_dedup);
   b->sampler_dedup = NULL;
   FREE(b->sampler_shadow);
   b->sampler_shadow = NULL;
   FREE(b->sampler_refcount);
   b->sampler_refcount = NULL;

   if (b->sampler_bo) {
      agx_bo_unreference(dev, b->sampler_bo);
      b->sampler_bo = NULL;
      b->sampler_map = NULL;
   }

   if (b->chunked) {
      if (b->tex_va) {
         agx_va_free(dev, b->tex_va, true);
         b->tex_va = NULL;
      }
      for (unsigned i = 0; i < b->chunk_count; ++i) {
         agx_bo_unreference(dev, b->chunks[i]);
         b->chunks[i] = NULL;
         b->chunk_maps[i] = NULL;
      }
      for (unsigned i = 0; i < b->ring_chunk_count; ++i) {
         agx_bo_unreference(dev, b->ring_chunks[i]);
         b->ring_chunks[i] = NULL;
         b->ring_maps[i] = NULL;
      }
   } else if (b->single_bo) {
      agx_bo_unreference(dev, b->single_bo);
      b->single_bo = NULL;
      b->single_map = NULL;
   }

   util_idalloc_fini(&b->slot_alloc);
   simple_mtx_destroy(&b->lock);
   b->initialized = false;
}

static uint64_t
sampler_desc_hash(const void *packed_desc, unsigned stride)
{
   const uint8_t *p = packed_desc;
   uint64_t h = UINT64_C(0xcbf29ce484222325);
   for (unsigned i = 0; i < stride; ++i) {
      h ^= p[i];
      h *= UINT64_C(0x100000001b3);
   }
   /* Key 0 is reserved by hash_table_u64. */
   return h ? h : 1;
}

static uint16_t
sampler_acquire_locked(struct agx_screen *screen, const void *packed_desc)
{
   struct agx_bindless_state *b = &screen->bindless;
   if (!bindless_ensure_heaps_locked(screen))
      return 0;

   const unsigned stride = b->sampler_stride;
   const uint64_t key = sampler_desc_hash(packed_desc, stride);

   void *found = _mesa_hash_table_u64_search(b->sampler_dedup, key);
   if (found) {
      uint32_t idx = (uint32_t)(uintptr_t)found;
      if (b->sampler_refcount[idx] > 0 &&
          memcmp(b->sampler_shadow + (size_t)idx * stride, packed_desc,
                 stride) == 0) {
         b->sampler_refcount[idx]++;
         return (uint16_t)idx;
      }
   }

   /* Scan for an existing identical entry (covers hash collisions) or a free
    * slot. */
   uint32_t free_idx = 0;
   for (uint32_t i = 1; i < b->sampler_count; ++i) {
      if (b->sampler_refcount[i] == 0) {
         if (!free_idx)
            free_idx = i;
         continue;
      }
      if (memcmp(b->sampler_shadow + (size_t)i * stride, packed_desc, stride) ==
          0) {
         b->sampler_refcount[i]++;
         return (uint16_t)i;
      }
   }

   uint32_t idx = free_idx;
   if (!idx) {
      if (b->sampler_count >= b->sampler_capacity)
         return 0;
      idx = b->sampler_count++;
   }

   memcpy(b->sampler_shadow + (size_t)idx * stride, packed_desc, stride);
   memcpy((uint8_t *)b->sampler_map + (size_t)idx * stride, packed_desc,
          stride);
   b->sampler_refcount[idx] = 1;
   _mesa_hash_table_u64_insert(b->sampler_dedup, key, (void *)(uintptr_t)idx);
   return (uint16_t)idx;
}

static void
sampler_release_locked(struct agx_screen *screen, uint16_t idx)
{
   struct agx_bindless_state *b = &screen->bindless;
   if (!b->heap_ready || idx == 0 || idx >= b->sampler_capacity)
      return;
   if (b->sampler_refcount[idx] == 0 || b->sampler_refcount[idx] == UINT32_MAX)
      return;
   if (--b->sampler_refcount[idx] == 0) {
      const unsigned stride = b->sampler_stride;
      uint64_t key =
         sampler_desc_hash(b->sampler_shadow + (size_t)idx * stride, stride);
      void *found = _mesa_hash_table_u64_search(b->sampler_dedup, key);
      if ((uint32_t)(uintptr_t)found == idx)
         _mesa_hash_table_u64_remove(b->sampler_dedup, key);
   }
}

uint16_t
agx_bindless_sampler_acquire(struct agx_screen *screen, const void *packed_desc)
{
   struct agx_bindless_state *b = &screen->bindless;
   simple_mtx_lock(&b->lock);
   uint16_t idx = sampler_acquire_locked(screen, packed_desc);
   simple_mtx_unlock(&b->lock);
   return idx;
}

void
agx_bindless_sampler_release(struct agx_screen *screen, uint16_t idx)
{
   struct agx_bindless_state *b = &screen->bindless;
   simple_mtx_lock(&b->lock);
   sampler_release_locked(screen, idx);
   simple_mtx_unlock(&b->lock);
}

void
agx_bindless_sampler_register_state(struct agx_screen *screen,
                                    struct agx_sampler_state *so)
{
   if (!so || so->bindless_registered)
      return;

   struct agx_bindless_state *b = &screen->bindless;
   const struct agx_device *dev = &screen->dev;
   const bool native = agx_chip_agx3_path(dev->chip);

   simple_mtx_lock(&b->lock);
   if (so->bindless_registered) {
      simple_mtx_unlock(&b->lock);
      return;
   }

   const void *api_desc =
      native ? (const void *)&so->native[AGX_NATIVE_SAMPLER_API]
             : (const void *)&so->desc_without_custom_border;
   so->bindless_sampler_idx = sampler_acquire_locked(screen, api_desc);

   so->bindless_clamp_idx = -1;
   so->bindless_probe_idx = -1;
   so->bindless_query_lod_idx = so->bindless_sampler_idx;

   if (native) {
      if (so->uses_custom_border) {
         so->bindless_clamp_idx = (int16_t)sampler_acquire_locked(
            screen, &so->native[AGX_NATIVE_SAMPLER_CLAMP]);
      }
      if (agx_shadow_gather_custom_border(dev->chip) &&
          (so->uses_custom_border ||
           so->base.compare_mode == PIPE_TEX_COMPARE_R_TO_TEXTURE)) {
         so->bindless_probe_idx = (int16_t)sampler_acquire_locked(
            screen, &so->native[AGX_NATIVE_SAMPLER_PROBE]);
      }
      if (agx_chip_sampler_has_lod_bias(dev->chip)) {
         so->bindless_query_lod_idx = sampler_acquire_locked(
            screen, &so->native[AGX_NATIVE_SAMPLER_QUERY_LOD]);
      }
   }

   so->bindless_registered = true;
   simple_mtx_unlock(&b->lock);
}

void
agx_bindless_sampler_unregister_state(struct agx_screen *screen,
                                      struct agx_sampler_state *so)
{
   if (!so || !so->bindless_registered)
      return;

   struct agx_bindless_state *b = &screen->bindless;
   simple_mtx_lock(&b->lock);
   if (so->bindless_registered) {
      if (so->bindless_query_lod_idx != so->bindless_sampler_idx)
         sampler_release_locked(screen, so->bindless_query_lod_idx);
      if (so->bindless_probe_idx > 0)
         sampler_release_locked(screen, (uint16_t)so->bindless_probe_idx);
      if (so->bindless_clamp_idx > 0)
         sampler_release_locked(screen, (uint16_t)so->bindless_clamp_idx);
      if (so->bindless_sampler_idx > 0)
         sampler_release_locked(screen, so->bindless_sampler_idx);
      so->bindless_registered = false;
   }
   simple_mtx_unlock(&b->lock);
}

bool
agx_bindless_alloc_bound_slice(struct agx_context *ctx,
                               struct agx_batch *batch, unsigned nr_records,
                               void **cpu_out, uint32_t *base_record_out)
{
   struct agx_screen *screen = agx_screen(ctx->base.screen);
   struct agx_bindless_state *b = &screen->bindless;

   if (nr_records == 0) {
      *cpu_out = NULL;
      *base_record_out = 0;
      return true;
   }

   simple_mtx_lock(&b->lock);
   if (!bindless_ensure_heaps_locked(screen) ||
       nr_records > b->ring_capacity_records) {
      simple_mtx_unlock(&b->lock);
      return false;
   }

   const uint32_t records_per_chunk = b->chunk_bytes / b->desc_size;

   /* Keep each slice inside a single chunk so cpu_out is contiguous. */
   if (b->chunked) {
      if (nr_records > records_per_chunk) {
         simple_mtx_unlock(&b->lock);
         return false;
      }
      uint32_t cur_chunk = b->ring_cursor_records / records_per_chunk;
      uint32_t chunk_rem =
         records_per_chunk - (b->ring_cursor_records % records_per_chunk);
      if (nr_records > chunk_rem) {
         b->ring_cursor_records = (cur_chunk + 1) * records_per_chunk;
      }
   }

   bool wrapped = false;
   if (b->ring_cursor_records + nr_records > b->ring_capacity_records) {
      b->ring_cursor_records = 0;
      wrapped = true;
   }

   uint32_t offset_records = b->ring_cursor_records;
   b->ring_cursor_records += nr_records;

   void *cpu = NULL;
   if (b->chunked) {
      uint32_t chunk = offset_records / records_per_chunk;
      uint32_t in_chunk = offset_records % records_per_chunk;
      if (!bindless_ensure_ring_chunk_locked(screen, chunk)) {
         simple_mtx_unlock(&b->lock);
         return false;
      }
      cpu = (uint8_t *)b->ring_maps[chunk] + (size_t)in_chunk * b->desc_size;
      agx_batch_add_bo(batch, b->ring_chunks[chunk]);
   } else {
      cpu = (uint8_t *)b->single_map +
            (size_t)(b->ring_base_record + offset_records) * b->desc_size;
      agx_batch_add_bo(batch, b->single_bo);
   }

   uint32_t base_record = b->ring_base_record + offset_records;
   simple_mtx_unlock(&b->lock);

   if (wrapped) {
      /* Drain earlier submitted batches on this context without flushing the
       * active batch that is currently uploading descriptors. */
      unsigned idx;
      BITSET_FOREACH_SET(idx, ctx->batches.submitted, AGX_MAX_BATCHES) {
         agx_sync_batch(ctx, &ctx->batches.slots[idx]);
      }
   }

   *cpu_out = cpu;
   *base_record_out = base_record;
   return true;
}

static bool
pack_tex_handle_locked(struct agx_screen *screen,
                       struct agx_bindless_tex_handle *h, bool no_compress)
{
   struct agx_bindless_state *b = &screen->bindless;
   struct agx_device *dev = &screen->dev;
   const enum agx_descriptor_generation gen =
      agx_chip_descriptor_generation(dev->chip);
   uint8_t *slot_mem = bindless_slot_ptr_locked(b, h->slot);
   if (!slot_mem)
      return false;

   struct agx_sampler_view *tex = (struct agx_sampler_view *)h->view;
   struct agx_resource *rsrc = tex->rsrc;

   memset(slot_mem, 0, b->slot_size);
   if (!agx_pack_texture_internal(gen,
                                  (struct agx_gallium_texture_descriptor *)slot_mem,
                                  rsrc, tex->format, &tex->base, no_compress))
      return false;

   if (agx_chip_native_agx3(dev->chip) && tex->base.target == PIPE_BUFFER)
      agx_fill_g17p_buffer_texture_meta(slot_mem, tex);

   struct agx_bindless_slot_meta meta = {
      .lod_bias_fp16 = h->lod_bias_fp16,
      .clamp_shadow_ref =
         (tex->base.format == PIPE_FORMAT_Z24X8_UNORM ||
          tex->base.format == PIPE_FORMAT_Z24_UNORM_S8_UINT)
            ? 1
            : 0,
      .custom_border_sampler_idx = h->custom_border_sampler_idx,
      .probe_sampler_idx = h->probe_sampler_idx,
      .query_lod_sampler_idx = h->query_lod_sampler_idx,
      .custom_border_compare_func = h->custom_border_compare_func,
   };
   memcpy(meta.custom_border, h->custom_border, sizeof(meta.custom_border));
   memcpy(slot_mem + agx_bindless_meta_offset_B(b->desc_size), &meta,
          sizeof(meta));

   h->desc_generation = p_atomic_read(&rsrc->desc_generation);
   h->screen_desc_gen = p_atomic_read(&screen->desc_generation);
   return true;
}

static bool
pack_img_handle_locked(struct agx_screen *screen,
                       struct agx_bindless_img_handle *h, bool no_compress)
{
   struct agx_bindless_state *b = &screen->bindless;
   struct agx_device *dev = &screen->dev;
   const enum agx_descriptor_generation gen =
      agx_chip_descriptor_generation(dev->chip);
   uint8_t *slot_mem = bindless_slot_ptr_locked(b, h->slot);
   if (!slot_mem)
      return false;

   struct pipe_image_view *view = &h->view;
   struct agx_resource *rsrc = agx_resource(view->resource);

   memset(slot_mem, 0, b->slot_size);

   struct pipe_sampler_view sview = util_image_to_sampler_view(view);
   if (sview.target == PIPE_TEXTURE_CUBE ||
       sview.target == PIPE_TEXTURE_CUBE_ARRAY)
      sview.target = PIPE_TEXTURE_2D_ARRAY;

   if (!agx_pack_texture_internal(
          gen, (struct agx_gallium_texture_descriptor *)slot_mem, rsrc,
          view->format, &sview, no_compress))
      return false;

   struct agx_gallium_pbe_descriptor *pbe =
      (struct agx_gallium_pbe_descriptor *)(slot_mem + b->desc_size);
   if (!agx_pack_pbe_internal(dev, pbe, view, false, false, false, no_compress,
                              false, NULL)) {
      /* Read-only image views (e.g. compressed incompatible) may not have a
       * valid PBE; keep null PBE so reads still work cleanly. */
      agx_gallium_set_null_native_pbe(gen, pbe);
   }

   if (agx_chip_native_agx3(dev->chip)) {
      agx_g17p_fill_storage_tail(slot_mem + 2 * b->desc_size, b->desc_size,
                                 view, h->slot * AGX_BINDLESS_SLOT_RECORDS,
                                 false);
   }

   struct agx_bindless_slot_meta meta = {
      .custom_border_sampler_idx = -1,
      .probe_sampler_idx = -1,
      .image_buffer_size =
         view->resource->target == PIPE_BUFFER
            ? agx_texture_buffer_size_el(view->format, view->u.buf.size)
            : 0,
   };
   memcpy(slot_mem + agx_bindless_meta_offset_B(b->desc_size), &meta,
          sizeof(meta));

   h->desc_generation = p_atomic_read(&rsrc->desc_generation);
   h->screen_desc_gen = p_atomic_read(&screen->desc_generation);
   h->last_no_compress = no_compress;
   return true;
}

uint64_t
agx_create_texture_handle(struct pipe_context *pctx,
                          struct pipe_sampler_view *view,
                          const struct pipe_sampler_state *state)
{
   if (!pctx || !view || !view->texture)
      return 0;

   struct agx_screen *screen = agx_screen(pctx->screen);
   struct agx_device *dev = &screen->dev;
   struct agx_bindless_state *b = &screen->bindless;
   const bool native = agx_chip_agx3_path(dev->chip);

   struct agx_sampler_state *so = NULL;
   if (state && view->target != PIPE_BUFFER) {
      so = pctx->create_sampler_state(pctx, state);
      if (!so)
         return 0;
   }

   struct agx_bindless_tex_handle *h = CALLOC_STRUCT(agx_bindless_tex_handle);
   if (!h) {
      if (so)
         pctx->delete_sampler_state(pctx, so);
      return 0;
   }

   h->custom_border_sampler_idx = -1;
   h->probe_sampler_idx = -1;

   simple_mtx_lock(&b->lock);
   if (!bindless_ensure_heaps_locked(screen)) {
      simple_mtx_unlock(&b->lock);
      if (so)
         pctx->delete_sampler_state(pctx, so);
      FREE(h);
      return 0;
   }

   uint32_t slot = util_idalloc_alloc(&b->slot_alloc);
   if (slot == 0 || slot >= b->max_slots ||
       !bindless_ensure_chunk_locked(
          screen, slot >> AGX_BINDLESS_SLOTS_PER_CHUNK_SHIFT)) {
      if (slot != 0 && slot < b->max_slots)
         util_idalloc_free(&b->slot_alloc, slot);
      simple_mtx_unlock(&b->lock);
      if (so)
         pctx->delete_sampler_state(pctx, so);
      FREE(h);
      return 0;
   }

   h->slot = slot;
   if (so) {
      const void *api_desc =
         native ? (const void *)&so->native[AGX_NATIVE_SAMPLER_API]
                : (const void *)&so->desc_without_custom_border;
      h->sampler_idx = sampler_acquire_locked(screen, api_desc);
      h->lod_bias_fp16 = so->lod_bias_as_fp16;
      h->uses_custom_border = so->uses_custom_border;
      h->query_lod_sampler_idx = h->sampler_idx;
      h->custom_border_compare_func = so->base.compare_func & 0x7u;
      if ((unsigned)so->base.border_color_format < PIPE_FORMAT_COUNT) {
         const struct util_format_description *desc =
            util_format_description(so->base.border_color_format);
         if (desc && util_format_has_depth(desc) &&
             desc->channel[0].type != UTIL_FORMAT_TYPE_FLOAT)
            h->custom_border_compare_func |= AGX_BORDER_COMPARE_CLAMP_REF;
      }
      memcpy(h->custom_border, so->custom_border, sizeof(h->custom_border));

      if (native) {
         if (so->uses_custom_border) {
            h->custom_border_sampler_idx = (int16_t)sampler_acquire_locked(
               screen, &so->native[AGX_NATIVE_SAMPLER_CLAMP]);
         }
         if (agx_shadow_gather_custom_border(dev->chip) &&
             (so->uses_custom_border ||
              so->base.compare_mode == PIPE_TEX_COMPARE_R_TO_TEXTURE)) {
            h->probe_sampler_idx = (int16_t)sampler_acquire_locked(
               screen, &so->native[AGX_NATIVE_SAMPLER_PROBE]);
         }
         if (agx_chip_sampler_has_lod_bias(dev->chip)) {
            h->query_lod_sampler_idx = sampler_acquire_locked(
               screen, &so->native[AGX_NATIVE_SAMPLER_QUERY_LOD]);
         }
      }

      if (h->sampler_idx == 0 ||
          (native && so->uses_custom_border &&
           h->custom_border_sampler_idx == 0)) {
         bindless_write_null_slot_locked(screen, slot);
         util_idalloc_free(&b->slot_alloc, slot);
         if (h->query_lod_sampler_idx != h->sampler_idx &&
             h->query_lod_sampler_idx > 0)
            sampler_release_locked(screen, h->query_lod_sampler_idx);
         if (h->probe_sampler_idx > 0)
            sampler_release_locked(screen, (uint16_t)h->probe_sampler_idx);
         if (h->custom_border_sampler_idx > 0)
            sampler_release_locked(screen,
                                   (uint16_t)h->custom_border_sampler_idx);
         if (h->sampler_idx > 0)
            sampler_release_locked(screen, h->sampler_idx);
         simple_mtx_unlock(&b->lock);
         pctx->delete_sampler_state(pctx, so);
         FREE(h);
         return 0;
      }
   }

   pipe_sampler_view_reference(&h->view, view);

   struct agx_sampler_view *agx_view = (struct agx_sampler_view *)view;
   const bool no_compress =
      view->target != PIPE_BUFFER &&
      agx_resource_decompresses_in_place(agx_view->rsrc) &&
      (!ail_is_view_compatible(&agx_view->rsrc->layout, agx_view->format) ||
       (agx_chip_native_agx3(dev->chip) &&
        (view->target == PIPE_TEXTURE_CUBE ||
         view->target == PIPE_TEXTURE_CUBE_ARRAY)));

   if (!pack_tex_handle_locked(screen, h, no_compress)) {
      bindless_write_null_slot_locked(screen, slot);
      util_idalloc_free(&b->slot_alloc, slot);
      if (h->query_lod_sampler_idx != h->sampler_idx)
         sampler_release_locked(screen, h->query_lod_sampler_idx);
      if (h->probe_sampler_idx > 0)
         sampler_release_locked(screen, (uint16_t)h->probe_sampler_idx);
      if (h->custom_border_sampler_idx > 0)
         sampler_release_locked(screen, (uint16_t)h->custom_border_sampler_idx);
      if (h->sampler_idx > 0)
         sampler_release_locked(screen, h->sampler_idx);
      simple_mtx_unlock(&b->lock);
      if (so)
         pctx->delete_sampler_state(pctx, so);
      destroy_tex_handle_entry(h);
      return 0;
   }

   uint64_t handle = ((uint64_t)h->sampler_idx << 32) | (uint64_t)slot;
   _mesa_hash_table_u64_insert(b->tex_handles, handle, h);
   simple_mtx_unlock(&b->lock);

   if (so)
      pctx->delete_sampler_state(pctx, so);

   return handle;
}

void
agx_delete_texture_handle(struct pipe_context *pctx, uint64_t handle)
{
   if (!pctx || !handle)
      return;

   struct agx_context *ctx = agx_context(pctx);
   struct agx_screen *screen = agx_screen(pctx->screen);
   struct agx_bindless_state *b = &screen->bindless;

   simple_mtx_lock(&b->lock);
   struct agx_bindless_tex_handle *h =
      _mesa_hash_table_u64_search(b->tex_handles, handle);
   if (!h) {
      simple_mtx_unlock(&b->lock);
      return;
   }
   _mesa_hash_table_u64_remove(b->tex_handles, handle);
   bindless_write_null_slot_locked(screen, h->slot);
   util_idalloc_free(&b->slot_alloc, h->slot);
   if (h->query_lod_sampler_idx != h->sampler_idx)
      sampler_release_locked(screen, h->query_lod_sampler_idx);
   if (h->probe_sampler_idx > 0)
      sampler_release_locked(screen, (uint16_t)h->probe_sampler_idx);
   if (h->custom_border_sampler_idx > 0)
      sampler_release_locked(screen, (uint16_t)h->custom_border_sampler_idx);
   if (h->sampler_idx > 0)
      sampler_release_locked(screen, h->sampler_idx);
   simple_mtx_unlock(&b->lock);

   util_dynarray_foreach(&ctx->resident_tex_handles,
                         struct agx_resident_tex_entry, it) {
      if (it->handle == handle) {
         if (it->uses_custom_border && ctx->resident_tex_custom_borders > 0) {
            if (--ctx->resident_tex_custom_borders == 0)
               ctx->dirty |= AGX_DIRTY_VS_PROG | AGX_DIRTY_FS_PROG |
                             AGX_DIRTY_TS_PROG | AGX_DIRTY_MS_PROG;
         }
         struct agx_resident_tex_entry last = util_dynarray_pop(
            &ctx->resident_tex_handles, struct agx_resident_tex_entry);
         if ((void *)it < util_dynarray_end(&ctx->resident_tex_handles))
            *it = last;
         break;
      }
   }

   destroy_tex_handle_entry(h);
}

void
agx_make_texture_handle_resident(struct pipe_context *pctx, uint64_t handle,
                                 bool resident)
{
   if (!pctx || !handle)
      return;

   struct agx_context *ctx = agx_context(pctx);
   struct agx_screen *screen = agx_screen(pctx->screen);
   struct agx_bindless_state *b = &screen->bindless;

   if (resident) {
      util_dynarray_foreach(&ctx->resident_tex_handles,
                            struct agx_resident_tex_entry, it) {
         if (it->handle == handle)
            return;
      }

      simple_mtx_lock(&b->lock);
      struct agx_bindless_tex_handle *h =
         _mesa_hash_table_u64_search(b->tex_handles, handle);
      if (!h) {
         simple_mtx_unlock(&b->lock);
         return;
      }

      struct pipe_sampler_view *view = NULL;
      pipe_sampler_view_reference(&view, h->view);
      const bool uses_custom_border = h->uses_custom_border;
      simple_mtx_unlock(&b->lock);

      struct agx_sampler_view *tex = (struct agx_sampler_view *)view;
      struct agx_resource *rsrc = tex->rsrc;
      const struct agx_device *dev = &screen->dev;
      const bool no_compress =
         tex->base.target != PIPE_BUFFER &&
         agx_resource_decompresses_in_place(rsrc) &&
         (!ail_is_view_compatible(&rsrc->layout, tex->format) ||
          (agx_chip_native_agx3(dev->chip) &&
           (tex->base.target == PIPE_TEXTURE_CUBE ||
            tex->base.target == PIPE_TEXTURE_CUBE_ARRAY)));

      if (rsrc->layout.compressed &&
          (no_compress ||
           (tex->base.target != PIPE_BUFFER &&
            !ail_is_view_compatible(&rsrc->layout, tex->format)))) {
         agx_decompress(ctx, rsrc, "Bindless texture handle");
      }

      simple_mtx_lock(&b->lock);
      h = _mesa_hash_table_u64_search(b->tex_handles, handle);
      if (h && h->desc_generation != p_atomic_read(&rsrc->desc_generation))
         pack_tex_handle_locked(screen, h, no_compress);
      simple_mtx_unlock(&b->lock);

      pipe_sampler_view_reference(&view, NULL);
      if (!h)
         return;

      struct agx_resident_tex_entry entry = {
         .handle = handle,
         .uses_custom_border = uses_custom_border,
      };
      util_dynarray_append(&ctx->resident_tex_handles, entry);
      if (uses_custom_border) {
         if (ctx->resident_tex_custom_borders++ == 0)
            ctx->dirty |= AGX_DIRTY_VS_PROG | AGX_DIRTY_FS_PROG |
                          AGX_DIRTY_TS_PROG | AGX_DIRTY_MS_PROG;
      }
   } else {
      util_dynarray_foreach(&ctx->resident_tex_handles,
                            struct agx_resident_tex_entry, it) {
         if (it->handle == handle) {
            if (it->uses_custom_border && ctx->resident_tex_custom_borders > 0) {
               if (--ctx->resident_tex_custom_borders == 0)
                  ctx->dirty |= AGX_DIRTY_VS_PROG | AGX_DIRTY_FS_PROG |
                                AGX_DIRTY_TS_PROG | AGX_DIRTY_MS_PROG;
            }
            struct agx_resident_tex_entry last = util_dynarray_pop(
               &ctx->resident_tex_handles, struct agx_resident_tex_entry);
            if ((void *)it < util_dynarray_end(&ctx->resident_tex_handles))
               *it = last;
            return;
         }
      }
   }
}

uint64_t
agx_create_image_handle(struct pipe_context *pctx,
                        const struct pipe_image_view *view)
{
   if (!pctx || !view || !view->resource)
      return 0;

   struct agx_context *ctx = agx_context(pctx);
   struct agx_screen *screen = agx_screen(pctx->screen);
   struct agx_bindless_state *b = &screen->bindless;
   struct agx_resource *rsrc = agx_resource(view->resource);

   /* Decompress writeable or incompatible compressed images up front when
    * non-shared, matching agx_set_shader_images(). */
   if (rsrc->layout.compressed && view->resource->target != PIPE_BUFFER &&
       !agx_resource_decompresses_in_place(rsrc) &&
       !ail_is_view_compatible(&rsrc->layout, view->format)) {
      agx_decompress(ctx, rsrc, "Bindless image handle");
   }

   struct agx_bindless_img_handle *h = CALLOC_STRUCT(agx_bindless_img_handle);
   if (!h)
      return 0;

   simple_mtx_lock(&b->lock);
   if (!bindless_ensure_heaps_locked(screen)) {
      simple_mtx_unlock(&b->lock);
      FREE(h);
      return 0;
   }

   uint32_t slot = util_idalloc_alloc(&b->slot_alloc);
   if (slot == 0 || slot >= b->max_slots ||
       !bindless_ensure_chunk_locked(
          screen, slot >> AGX_BINDLESS_SLOTS_PER_CHUNK_SHIFT)) {
      if (slot != 0 && slot < b->max_slots)
         util_idalloc_free(&b->slot_alloc, slot);
      simple_mtx_unlock(&b->lock);
      FREE(h);
      return 0;
   }

   h->slot = slot;
   util_copy_image_view(&h->view, view);

   const bool no_compress =
      view->resource->target != PIPE_BUFFER &&
      agx_resource_decompresses_in_place(rsrc) &&
      !ail_is_view_compatible(&rsrc->layout, view->format);

   if (!pack_img_handle_locked(screen, h, no_compress)) {
      bindless_write_null_slot_locked(screen, slot);
      util_idalloc_free(&b->slot_alloc, slot);
      simple_mtx_unlock(&b->lock);
      destroy_img_handle_entry(h);
      return 0;
   }

   uint64_t handle = (uint64_t)slot;
   _mesa_hash_table_u64_insert(b->img_handles, handle, h);
   simple_mtx_unlock(&b->lock);

   return handle;
}

void
agx_delete_image_handle(struct pipe_context *pctx, uint64_t handle)
{
   if (!pctx || !handle)
      return;

   struct agx_context *ctx = agx_context(pctx);
   struct agx_screen *screen = agx_screen(pctx->screen);
   struct agx_bindless_state *b = &screen->bindless;

   simple_mtx_lock(&b->lock);
   struct agx_bindless_img_handle *h =
      _mesa_hash_table_u64_search(b->img_handles, handle);
   if (!h) {
      simple_mtx_unlock(&b->lock);
      return;
   }
   _mesa_hash_table_u64_remove(b->img_handles, handle);
   bindless_write_null_slot_locked(screen, h->slot);
   util_idalloc_free(&b->slot_alloc, h->slot);
   simple_mtx_unlock(&b->lock);

   util_dynarray_foreach(&ctx->resident_img_handles,
                         struct agx_resident_img_entry, it) {
      if (it->handle == handle) {
         struct agx_resident_img_entry last = util_dynarray_pop(
            &ctx->resident_img_handles, struct agx_resident_img_entry);
         if ((void *)it < util_dynarray_end(&ctx->resident_img_handles))
            *it = last;
         break;
      }
   }

   destroy_img_handle_entry(h);
}

void
agx_make_image_handle_resident(struct pipe_context *pctx, uint64_t handle,
                               unsigned access, bool resident)
{
   if (!pctx || !handle)
      return;

   struct agx_context *ctx = agx_context(pctx);
   struct agx_screen *screen = agx_screen(pctx->screen);
   struct agx_bindless_state *b = &screen->bindless;

   if (resident) {
      util_dynarray_foreach(&ctx->resident_img_handles,
                            struct agx_resident_img_entry, it) {
         if (it->handle == handle) {
            it->access = access;
            return;
         }
      }

      simple_mtx_lock(&b->lock);
      struct agx_bindless_img_handle *h =
         _mesa_hash_table_u64_search(b->img_handles, handle);
      if (!h) {
         simple_mtx_unlock(&b->lock);
         return;
      }
      struct pipe_image_view view = {0};
      util_copy_image_view(&view, &h->view);
      simple_mtx_unlock(&b->lock);

      struct agx_resource *rsrc = agx_resource(view.resource);
      const bool writable = (access & PIPE_IMAGE_ACCESS_WRITE) != 0;
      const bool no_compress =
         view.resource->target != PIPE_BUFFER &&
         agx_resource_decompresses_in_place(rsrc) &&
         (writable || !ail_is_view_compatible(&rsrc->layout, view.format));

      if (rsrc->layout.compressed &&
          view.resource->target != PIPE_BUFFER &&
          !agx_resource_decompresses_in_place(rsrc) &&
          (writable || !ail_is_view_compatible(&rsrc->layout, view.format))) {
         agx_decompress(ctx, rsrc, "Resident bindless image");
      }

      simple_mtx_lock(&b->lock);
      h = _mesa_hash_table_u64_search(b->img_handles, handle);
      if (h && (h->desc_generation != p_atomic_read(&rsrc->desc_generation) ||
                h->last_no_compress != no_compress))
         pack_img_handle_locked(screen, h, no_compress);
      simple_mtx_unlock(&b->lock);

      pipe_resource_reference(&view.resource, NULL);
      if (!h)
         return;

      struct agx_resident_img_entry entry = {
         .handle = handle,
         .access = access,
      };
      util_dynarray_append(&ctx->resident_img_handles, entry);
   } else {
      util_dynarray_foreach(&ctx->resident_img_handles,
                            struct agx_resident_img_entry, it) {
         if (it->handle == handle) {
            struct agx_resident_img_entry last = util_dynarray_pop(
               &ctx->resident_img_handles, struct agx_resident_img_entry);
            if ((void *)it < util_dynarray_end(&ctx->resident_img_handles))
               *it = last;
            return;
         }
      }
   }
}

void
agx_bindless_prepare_batch(struct agx_batch *batch)
{
   struct agx_context *ctx = batch->ctx;
   struct agx_screen *screen = agx_screen(ctx->base.screen);
   struct agx_device *dev = &screen->dev;
   struct agx_bindless_state *b = &screen->bindless;

   if (!agx_bindless_ensure_heaps(screen)) {
      batch->pool.failed = true;
      return;
   }

   simple_mtx_lock(&b->lock);
   if (b->chunked) {
      for (unsigned i = 0; i < b->chunk_count; ++i) {
         if (b->chunks[i])
            agx_batch_add_bo(batch, b->chunks[i]);
      }
   } else if (b->single_bo) {
      agx_batch_add_bo(batch, b->single_bo);
   }
   if (b->sampler_bo)
      agx_batch_add_bo(batch, b->sampler_bo);

   /* On AGX2, point batch->sampler_heap at the screen bindless sampler heap so
    * bindless sampler handles resolve in the hardware sampler heap. */
   if (!agx_chip_agx3_path(dev->chip) && b->sampler_bo &&
       batch->sampler_heap.bo != b->sampler_bo) {
      if (batch->sampler_heap.bo)
         agx_bo_unreference(dev, batch->sampler_heap.bo);
      agx_bo_reference(b->sampler_bo);
      batch->sampler_heap.bo = b->sampler_bo;
      batch->sampler_heap.count = b->sampler_count;
   }
   simple_mtx_unlock(&b->lock);

   const uint64_t screen_gen = p_atomic_read(&screen->desc_generation);

   for (unsigned i = 0;
        i < util_dynarray_num_elements(&ctx->resident_tex_handles,
                                       struct agx_resident_tex_entry);) {
      struct agx_resident_tex_entry *ent = util_dynarray_element(
         &ctx->resident_tex_handles, struct agx_resident_tex_entry, i);

      simple_mtx_lock(&b->lock);
      struct agx_bindless_tex_handle *h =
         _mesa_hash_table_u64_search(b->tex_handles, ent->handle);
      if (!h) {
         simple_mtx_unlock(&b->lock);
         if (ent->uses_custom_border && ctx->resident_tex_custom_borders > 0) {
            if (--ctx->resident_tex_custom_borders == 0)
               ctx->dirty |= AGX_DIRTY_VS_PROG | AGX_DIRTY_FS_PROG |
                             AGX_DIRTY_TS_PROG | AGX_DIRTY_MS_PROG;
         }
         struct agx_resident_tex_entry last = util_dynarray_pop(
            &ctx->resident_tex_handles, struct agx_resident_tex_entry);
         if (i < util_dynarray_num_elements(&ctx->resident_tex_handles,
                                            struct agx_resident_tex_entry))
            *ent = last;
         continue;
      }

      struct pipe_sampler_view *view = NULL;
      pipe_sampler_view_reference(&view, h->view);
      uint64_t h_desc_gen = h->desc_generation;
      uint64_t h_screen_gen = h->screen_desc_gen;
      simple_mtx_unlock(&b->lock);

      struct agx_sampler_view *tex = (struct agx_sampler_view *)view;
      struct agx_resource *rsrc = tex->rsrc;

      const bool no_compress =
         tex->base.target != PIPE_BUFFER &&
         agx_resource_decompresses_in_place(rsrc) &&
         (!ail_is_view_compatible(&rsrc->layout, tex->format) ||
          (agx_chip_native_agx3(dev->chip) &&
           (tex->base.target == PIPE_TEXTURE_CUBE ||
            tex->base.target == PIPE_TEXTURE_CUBE_ARRAY)));

      if (no_compress) {
         agx_decompress_shared_view(
            batch, rsrc, tex->base.u.tex.first_level,
            tex->base.u.tex.last_level, tex->base.u.tex.first_layer,
            tex->base.u.tex.last_layer, "Shared compressed bindless texture");
      }

      const uint64_t rsrc_gen = p_atomic_read(&rsrc->desc_generation);
      if (h_desc_gen != rsrc_gen || h_screen_gen != screen_gen) {
         simple_mtx_lock(&b->lock);
         h = _mesa_hash_table_u64_search(b->tex_handles, ent->handle);
         if (h) {
            if (h->desc_generation != rsrc_gen)
               pack_tex_handle_locked(screen, h, no_compress);
            else
               h->screen_desc_gen = screen_gen;
         }
         simple_mtx_unlock(&b->lock);
      }

      agx_batch_reads(batch, rsrc);
      pipe_sampler_view_reference(&view, NULL);
      ++i;
   }

   for (unsigned i = 0;
        i < util_dynarray_num_elements(&ctx->resident_img_handles,
                                       struct agx_resident_img_entry);) {
      struct agx_resident_img_entry *ent = util_dynarray_element(
         &ctx->resident_img_handles, struct agx_resident_img_entry, i);

      simple_mtx_lock(&b->lock);
      struct agx_bindless_img_handle *h =
         _mesa_hash_table_u64_search(b->img_handles, ent->handle);
      if (!h) {
         simple_mtx_unlock(&b->lock);
         struct agx_resident_img_entry last = util_dynarray_pop(
            &ctx->resident_img_handles, struct agx_resident_img_entry);
         if (i < util_dynarray_num_elements(&ctx->resident_img_handles,
                                            struct agx_resident_img_entry))
            *ent = last;
         continue;
      }

      struct pipe_image_view view = {0};
      util_copy_image_view(&view, &h->view);
      uint64_t h_desc_gen = h->desc_generation;
      uint64_t h_screen_gen = h->screen_desc_gen;
      bool h_last_no_compress = h->last_no_compress;
      simple_mtx_unlock(&b->lock);

      struct agx_resource *rsrc = agx_resource(view.resource);
      const bool writable = (ent->access & PIPE_IMAGE_ACCESS_WRITE) != 0;

      const bool no_compress =
         view.resource->target != PIPE_BUFFER &&
         agx_resource_decompresses_in_place(rsrc) &&
         (writable || !ail_is_view_compatible(&rsrc->layout, view.format));

      if (no_compress) {
         agx_decompress_shared_view(
            batch, rsrc, view.u.tex.level, view.u.tex.level,
            view.u.tex.first_layer, view.u.tex.last_layer,
            "Shared compressed bindless image");
      }

      const uint64_t rsrc_gen = p_atomic_read(&rsrc->desc_generation);
      if (h_desc_gen != rsrc_gen || h_screen_gen != screen_gen ||
          h_last_no_compress != no_compress) {
         simple_mtx_lock(&b->lock);
         h = _mesa_hash_table_u64_search(b->img_handles, ent->handle);
         if (h) {
            if (h->desc_generation != rsrc_gen ||
                h->last_no_compress != no_compress)
               pack_img_handle_locked(screen, h, no_compress);
            else
               h->screen_desc_gen = screen_gen;
         }
         simple_mtx_unlock(&b->lock);
      }

      if (writable) {
         unsigned level =
            view.resource->target == PIPE_BUFFER ? 0 : view.u.tex.level;
         agx_batch_writes(batch, rsrc, level);
         batch->incoherent_writes = true;
         if (view.resource->target == PIPE_BUFFER) {
            util_range_add(&rsrc->base.b, &rsrc->valid_buffer_range,
                           view.u.buf.offset,
                           view.u.buf.offset + view.u.buf.size);
         } else if (!no_compress && agx_resource_decompresses_in_place(rsrc)) {
            p_atomic_set(&rsrc->last_shared_decompress_seq, 0);
         }
      } else {
         agx_batch_reads(batch, rsrc);
      }

      pipe_resource_reference(&view.resource, NULL);
      ++i;
   }
}
