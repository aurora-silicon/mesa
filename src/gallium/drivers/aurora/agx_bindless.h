/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <stdbool.h>
#include <stdint.h>
#include "aurora/lib/agx_bo.h"
#include "pipe/p_state.h"
#include "util/hash_table.h"
#include "util/simple_mtx.h"
#include "util/u_idalloc.h"

struct agx_batch;
struct agx_context;
struct agx_device;
struct agx_resource;
struct agx_sampler_state;
struct agx_screen;
struct pipe_context;
struct pipe_image_view;
struct pipe_sampler_state;
struct pipe_sampler_view;

/* Each persistent bindless handle owns 4 descriptor records in tex_heap:
 *   record +0 : hardware texture descriptor (32B AGX3 / 24B AGX2)
 *   record +1 : hardware PBE descriptor     (32B AGX3 / 24B AGX2)
 *   record +2 : AGX3 storage tail / buffer texture metadata (+72/+80/+88)
 *   record +3 : struct agx_bindless_slot_meta (32B, at +96 on AGX3, +48 on AGX2)
 */
#define AGX_BINDLESS_SLOT_RECORDS      4u
#define AGX_BINDLESS_SLOT_RECORD_SHIFT 2u

#define AGX_BINDLESS_SLOTS_PER_CHUNK_SHIFT 11u
#define AGX_BINDLESS_SLOTS_PER_CHUNK       (1u << AGX_BINDLESS_SLOTS_PER_CHUNK_SHIFT)
#define AGX_BINDLESS_MAX_PERSISTENT_CHUNKS 32u
#define AGX_BINDLESS_MAX_SLOTS                                                 \
   (AGX_BINDLESS_SLOTS_PER_CHUNK * AGX_BINDLESS_MAX_PERSISTENT_CHUNKS)
#define AGX_BINDLESS_RING_CHUNKS           16u
#define AGX_BINDLESS_MAX_SAMPLERS          4096u

struct PACKED agx_bindless_slot_meta {
   uint16_t lod_bias_fp16;
   uint16_t clamp_shadow_ref;
   int16_t custom_border_sampler_idx;
   int16_t probe_sampler_idx;
   uint16_t query_lod_sampler_idx;
   uint16_t custom_border_compare_func;
   uint32_t image_buffer_size;
   uint32_t custom_border[4];
};
static_assert(sizeof(struct agx_bindless_slot_meta) == 32,
              "agx_bindless_slot_meta must be 32 bytes");

static inline unsigned
agx_bindless_meta_offset_B(unsigned descriptor_size)
{
   return descriptor_size >= 32 ? 3u * descriptor_size : 2u * descriptor_size;
}

struct agx_bindless_tex_handle {
   struct pipe_sampler_view *view;
   uint32_t slot;
   uint16_t sampler_idx;
   int16_t custom_border_sampler_idx;
   int16_t probe_sampler_idx;
   uint16_t query_lod_sampler_idx;
   uint16_t lod_bias_fp16;
   uint16_t custom_border_compare_func;
   uint32_t custom_border[4];
   bool uses_custom_border;
   uint64_t desc_generation;
   uint64_t screen_desc_gen;
};

struct agx_bindless_img_handle {
   struct pipe_image_view view;
   uint32_t slot;
   uint64_t desc_generation;
   uint64_t screen_desc_gen;
   bool last_no_compress;
};

struct agx_resident_tex_entry {
   uint64_t handle;
   bool uses_custom_border;
};

struct agx_resident_img_entry {
   uint64_t handle;
   unsigned access;
};

struct agx_bindless_state {
   simple_mtx_t lock;
   bool initialized;
   bool heap_ready;
   bool chunked;

   unsigned desc_size;
   unsigned slot_size;
   unsigned chunk_bytes;
   unsigned max_slots;

   /* Texture / PBE / metadata heap (persistent slots + transient bound ring) */
   uint64_t tex_base_va;
   struct agx_va *tex_va;
   struct agx_bo *single_bo;
   void *single_map;

   struct agx_bo *chunks[AGX_BINDLESS_MAX_PERSISTENT_CHUNKS];
   void *chunk_maps[AGX_BINDLESS_MAX_PERSISTENT_CHUNKS];
   uint32_t chunk_count;

   /* Transient ring for bound descriptors in mixed bound+bindless shaders */
   uint32_t ring_base_record;
   uint32_t ring_capacity_records;
   uint32_t ring_cursor_records;
   struct agx_bo *ring_chunks[AGX_BINDLESS_RING_CHUNKS];
   void *ring_maps[AGX_BINDLESS_RING_CHUNKS];
   uint32_t ring_chunk_count;

   /* Persistent slot allocator (slot 0 is reserved null) */
   struct util_idalloc slot_alloc;

   /* Sampler heap (slot 0 is reserved txf sampler), deduplicated by full
    * sampler descriptor bytes. */
   unsigned sampler_stride;
   unsigned sampler_capacity;
   struct agx_bo *sampler_bo;
   void *sampler_map;
   uint8_t *sampler_shadow;
   uint32_t sampler_count;
   uint32_t *sampler_refcount;
   struct hash_table_u64 *sampler_dedup;

   /* Handle lookup maps (shared across contexts in a screen/share group) */
   struct hash_table_u64 *tex_handles;
   struct hash_table_u64 *img_handles;
};

void agx_bindless_screen_init(struct agx_screen *screen);
void agx_bindless_screen_finish(struct agx_screen *screen);

bool agx_bindless_ensure_heaps(struct agx_screen *screen);

uint16_t agx_bindless_sampler_acquire(struct agx_screen *screen,
                                      const void *packed_desc);
void agx_bindless_sampler_release(struct agx_screen *screen, uint16_t idx);

void agx_bindless_sampler_register_state(struct agx_screen *screen,
                                         struct agx_sampler_state *so);
void agx_bindless_sampler_unregister_state(struct agx_screen *screen,
                                           struct agx_sampler_state *so);

bool agx_bindless_alloc_bound_slice(struct agx_context *ctx,
                                    struct agx_batch *batch,
                                    unsigned nr_records,
                                    void **cpu_out,
                                    uint32_t *base_record_out);

void agx_bindless_prepare_batch(struct agx_batch *batch);

uint64_t agx_create_texture_handle(struct pipe_context *pctx,
                                   struct pipe_sampler_view *view,
                                   const struct pipe_sampler_state *state);
void agx_delete_texture_handle(struct pipe_context *pctx, uint64_t handle);
void agx_make_texture_handle_resident(struct pipe_context *pctx,
                                      uint64_t handle, bool resident);

uint64_t agx_create_image_handle(struct pipe_context *pctx,
                                 const struct pipe_image_view *view);
void agx_delete_image_handle(struct pipe_context *pctx, uint64_t handle);
void agx_make_image_handle_resident(struct pipe_context *pctx, uint64_t handle,
                                    unsigned access, bool resident);
