/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "hk_cmd_buffer.h"
#include "hk_device.h"

#include "aurora/lib/agx_bo.h"
#include "aurora/lib/agx_device.h"
#include "aurora/lib/agx_ioto_program_core.h"

#include "util/cache_ops.h"
#include "util/log.h"
#include "util/u_dynarray.h"

#include <inttypes.h>
#include <string.h>

void
hk_ioto_arena_finish(struct hk_cmd_buffer *cmd)
{
   struct hk_ioto_arena *arena = &cmd->ioto;
   struct hk_cmd_pool *pool = hk_cmd_buffer_pool(cmd);
   struct hk_device *dev = hk_cmd_buffer_device(cmd);

   if (arena->spans.next) {
      list_for_each_entry_safe(struct hk_vdm_allocation, sp, &arena->spans,
                               link) {
         list_del(&sp->link);
         if (sp->size == HK_CMD_SPAN_SIZE)
            hk_cmd_pool_free_ioto_span(pool, sp);
         else
            hk_device_free_span(dev, sp);
      }
   } else if (arena->span) {
      hk_cmd_pool_free_ioto_span(pool, arena->span);
   }
   memset(arena, 0, sizeof(*arena));
}

/*
 * Start a new chunk. The old one keeps whatever it already recorded -- those
 * addresses are still live in the recorded stream -- and stays owned by
 * large_bos.
 */
/* With cached command memory, programs are cleaned per chunk rather than per
 * program: everything below the cursor, which also covers reservations that
 * were never published. */
bool
hk_ioto_arena_clean(struct hk_cmd_buffer *cmd)
{
   struct hk_ioto_arena *arena = &cmd->ioto;

   if (arena->map && arena->cursor &&
       hk_g17p_cached_cmd_memory(&hk_cmd_buffer_device(cmd)->dev)) {
      util_flush_range_no_fence(arena->map, arena->cursor);
      return true;
   }
   return false;
}

static bool
hk_ioto_arena_grow(struct hk_cmd_buffer *cmd, size_t size, const char *label)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_ioto_arena *arena = &cmd->ioto;

   hk_ioto_arena_clean(cmd);

   /* See HK_CMD_SPAN_SIZE: one upload writes about 500 bytes of programs.
    * Suballocate the first 16 KiB span from HK_CMD_SLAB_IOTO on both cached
    * and write-combined command memory (Windows D3DKMT) so every command buffer
    * does not burn a standalone 128 KiB (+guard) USC-window BO and stall on
    * CreateAllocation2/MakeResident/UpdateGpuVA. */
   if (!arena->map && size <= HK_CMD_SPAN_SIZE) {
      struct agx_ptr ptr;
      struct hk_vdm_allocation *span = NULL;
      if (hk_cmd_pool_alloc_ioto_span(hk_cmd_buffer_pool(cmd), &ptr,
                                      &span) != VK_SUCCESS)
         return false;

      if (!arena->spans.next)
         list_inithead(&arena->spans);
      list_addtail(&span->link, &arena->spans);
      arena->span = span;
      arena->bo = NULL;
      span->used_size = 0;
      arena->map = ptr.cpu;
      arena->base = ptr.gpu;
      arena->cursor = 0;
      arena->capacity = HK_CMD_SPAN_SIZE;
      arena->chunk_bytes += HK_CMD_SPAN_SIZE;
      return true;
   }

   /* Preserve the written extent of an overflowed slab span so explicit
    * CPU-sync tracking (hk_cmd_buffer.c) still flushes it after arena->base
    * switches to the next span or standalone overflow BO below. */
   if (arena->span && arena->base == arena->span->addr)
      arena->span->used_size = arena->cursor;

#ifdef _WIN32
   /* On Windows D3DKMT UMA, keep overflow Ioto chunks packed in exponential
    * 32 -> 64 -> 128 KiB spans inside shared 4 MiB HK_CMD_SLAB_IOTO slabs
    * instead of allocating hundreds of standalone 128 KiB D3DKMT BOs per frame
    * or fragmenting large arenas into dozens of tiny 32 KiB spans. */
   if (dev->dev.primary_write_contract && size <= HK_CMD_BO_SIZE) {
      uint32_t target_sz;
      if (arena->capacity < HK_CMD_MEDIUM_SPAN_SIZE)
         target_sz = HK_CMD_MEDIUM_SPAN_SIZE;
      else if (arena->capacity < HK_CMD_STREAM_SPAN_SIZE)
         target_sz = HK_CMD_STREAM_SPAN_SIZE;
      else
         target_sz = HK_CMD_BO_SIZE;

      uint32_t need_sz;
      if (size <= HK_CMD_MEDIUM_SPAN_SIZE)
         need_sz = HK_CMD_MEDIUM_SPAN_SIZE;
      else if (size <= HK_CMD_STREAM_SPAN_SIZE)
         need_sz = HK_CMD_STREAM_SPAN_SIZE;
      else
         need_sz = HK_CMD_BO_SIZE;

      const uint32_t span_sz = MAX2(target_sz, need_sz);
      struct agx_ptr ptr;
      struct hk_vdm_allocation *span = NULL;
      if (hk_cmd_pool_alloc_span(hk_cmd_buffer_pool(cmd), HK_CMD_SLAB_IOTO,
                                 span_sz, HK_CMD_SPAN_SIZE,
                                 &ptr, &span) == VK_SUCCESS) {
         if (!arena->spans.next)
            list_inithead(&arena->spans);
         list_addtail(&span->link, &arena->spans);
         arena->span = span;
         arena->bo = NULL;
         span->used_size = 0;
         arena->map = ptr.cpu;
         arena->base = ptr.gpu;
         arena->cursor = 0;
         arena->capacity = span_sz;
         arena->chunk_bytes += span_sz;
         return true;
      }
   }
#endif

   const size_t chunk =
      hk_ioto_arena_chunk_size(size, AGX_IOTO_PROGRAM_ALIGNMENT);
   if (chunk == 0)
      return false;

   struct agx_bo *bo =
      agx_bo_create(&dev->dev, chunk, AGX_IOTO_PROGRAM_ALIGNMENT,
                    AGX_BO_EXEC | AGX_BO_LOW_VA |
#ifdef _WIN32
                       (dev->dev.primary_write_contract
                           ? AGX_BO_EXPLICIT_CPU_SYNC
                           : 0) |
#endif
                       ((hk_g17p_cached_cmd_memory(&dev->dev) ||
                         hk_win32_uma_v6_wb_cmd_memory(&dev->dev))
                           ? AGX_BO_WRITEBACK
                           : 0),
                    "G17P Ioto program arena");
   if (!bo)
      return false;

   void *map = agx_bo_map(bo);
   if (!map || !bo->va) {
      agx_bo_unreference(&dev->dev, bo);
      return false;
   }

   /* The chunk is retained exactly like the per-program BOs it replaces. */
   util_dynarray_append(&cmd->large_bos, bo);
   util_dynarray_append(&cmd->written_large_bos, bo);

   arena->bo = bo;
   arena->map = map;
   arena->base = bo->va->addr;
   arena->cursor = 0;
   arena->capacity = bo->size > UINT32_MAX ? UINT32_MAX : (uint32_t)bo->size;
   arena->chunk_bytes += bo->size;

   return true;
}

static_assert(HK_IOTO_PROGRAM_ALIGNMENT == AGX_IOTO_PROGRAM_ALIGNMENT,
              "inline Ioto reservation alignment");

bool
hk_cmd_reserve_ioto_program_slow(struct hk_cmd_buffer *cmd, size_t size,
                                 const char *label,
                                 struct hk_ioto_reservation *reservation)
{
   struct hk_ioto_arena *arena = &cmd->ioto;
   struct hk_ioto_arena_span span;

   if (!reservation || size == 0) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return false;
   }

   if (!arena->map ||
       !hk_ioto_arena_place(arena->cursor, arena->capacity, size,
                            AGX_IOTO_PROGRAM_ALIGNMENT, &span)) {
      if (!hk_ioto_arena_grow(cmd, size, label) ||
          !hk_ioto_arena_place(arena->cursor, arena->capacity, size,
                               AGX_IOTO_PROGRAM_ALIGNMENT, &span)) {
         /* Name what ran out. A bare VK_ERROR_OUT_OF_DEVICE_MEMORY from here
          * is indistinguishable from a texture allocation failing, and the
          * count is the number this recording actually needed. */
         mesa_loge("G17P Ioto arena exhausted requesting %zu bytes for %s "
                   "after %u programs (%" PRIu64 " program bytes "
                   "in %" PRIu64 " bytes of USC window)",
                   size, label ? label : "(program)", arena->programs,
                   arena->program_bytes, arena->chunk_bytes);
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         return false;
      }
   }

   *reservation = (struct hk_ioto_reservation){
      .map = arena->map + span.offset,
      .va = arena->base + span.offset,
   };
   arena->cursor = span.next_offset;
   return true;
}

uint64_t
hk_cmd_publish_ioto_program(struct hk_cmd_buffer *cmd,
                            const struct hk_ioto_reservation *reservation,
                            size_t length)
{
   struct hk_ioto_arena *arena = &cmd->ioto;

   if (!reservation || !reservation->map || length == 0 ||
       length > UINT32_MAX) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return 0;
   }

   assert(reservation->va >= arena->base);
   const uint64_t offset = reservation->va - arena->base;
   assert(offset <= arena->capacity && length <= arena->capacity - offset);

   arena->programs++;

   /* Give back everything the reservation over-reserved: sites reserve the
    * composer's bound and compose something shorter. */
   arena->cursor = (uint32_t)offset + (uint32_t)length;

   /* Cached memory is cleaned with its chunk (hk_ioto_arena_clean()). */
   if (!hk_g17p_cached_cmd_memory(&hk_cmd_buffer_device(cmd)->dev) && arena->bo)
      agx_bo_assert_range(arena->bo, offset, length);
   arena->program_bytes += length;
   return reservation->va;
}
