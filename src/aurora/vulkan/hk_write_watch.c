/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "hk_write_watch.h"

#include <stdlib.h>
#include <string.h>

static int
hk_ww_cmp_ptr_asc(const void *a, const void *b)
{
   uintptr_t pa = *(const uintptr_t *)a;
   uintptr_t pb = *(const uintptr_t *)b;
   return (pa > pb) - (pa < pb);
}

void
hk_ww_disable(struct hk_ww_state *ww, const struct hk_ww_ops *ops,
              void *ops_ctx)
{
   if (!ww)
      return;

   ww->eligible = false;
   ww->wc_ptr = NULL;
   ww->active = false;
   if (ww->ptr) {
      if (ops && ops->free_shadow)
         ops->free_shadow(ops_ctx, ww->ptr, ww->size);
      ww->ptr = NULL;
      ww->size = 0;
   }
}

bool
hk_ww_begin_map(struct hk_ww_state *ww, const struct hk_ww_ops *ops,
                void *ops_ctx, void *wc_ptr, size_t ww_size)
{
   if (!ww || !ops || !ops->alloc_shadow)
      return false;

   if (!ww->eligible || !wc_ptr || ww_size == 0 ||
       (ww->ptr && ww_size > ww->size)) {
      hk_ww_disable(ww, ops, ops_ctx);
      return false;
   }

   if (!ww->ptr) {
      ww->ptr = ops->alloc_shadow(ops_ctx, ww_size);
      if (!ww->ptr) {
         /* Permanently stay on the direct path so a later remap cannot
          * allocate a fresh zeroed shadow over prior direct writes. */
         hk_ww_disable(ww, ops, ops_ctx);
         return false;
      }
      ww->size = ww_size;
   }

   ww->wc_ptr = wc_ptr;
   ww->active = true;
   return true;
}

bool
hk_ww_flush(struct hk_ww_state *ww, const struct hk_ww_ops *ops,
            void *ops_ctx, void **scratch_addrs, size_t scratch_cap,
            uint64_t bo_size)
{
   if (!ww || !ops || !ops->get_dirty_pages || !ww->ptr || !ww->wc_ptr ||
       ww->size == 0)
      return false;

   void *stack_addrs[512];
   void **addrs =
      (scratch_addrs && scratch_cap > 0) ? scratch_addrs : stack_addrs;
   const size_t cap =
      (scratch_addrs && scratch_cap > 0) ? scratch_cap : 512u;
   const uint64_t limit = (uint64_t)ww->size;
   const uint64_t mark_limit = bo_size ? bo_size : limit;
   const uint64_t uat_mask = HK_WW_UAT_PAGE_SIZE - 1u;
   bool flushed_any = false;

   const unsigned max_passes =
      (unsigned)(limit / ((uint64_t)cap * HK_WW_DEFAULT_GRANULARITY)) + 4u;
   for (unsigned pass = 0; pass < max_passes; pass++) {
      size_t count = cap;
      uint32_t gran = 0;
      int rc = ops->get_dirty_pages(ops_ctx, ww->ptr, ww->size, addrs, &count,
                                    &gran);
      if (rc != 0) {
         if (ops->reset_dirty_pages)
            ops->reset_dirty_pages(ops_ctx, ww->ptr, ww->size);
         memcpy(ww->wc_ptr, ww->ptr, ww->size);
         if (ops->post_copy_fence)
            ops->post_copy_fence(ops_ctx);
         if (ops->mark_dirty) {
            const uint64_t full_mark = limit < mark_limit ? limit : mark_limit;
            if (full_mark > 0)
               ops->mark_dirty(ops_ctx, 0, full_mark);
         }
         return true;
      }
      if (count == 0)
         return flushed_any;

      if (gran == 0)
         gran = HK_WW_DEFAULT_GRANULARITY;

      bool sorted = true;
      for (size_t i = 1; i < count; i++) {
         if ((uintptr_t)addrs[i] < (uintptr_t)addrs[i - 1]) {
            sorted = false;
            break;
         }
      }
      if (!sorted)
         qsort(addrs, count, sizeof(void *), hk_ww_cmp_ptr_asc);

      const uintptr_t base = (uintptr_t)ww->ptr;
      uint64_t copy_start = 0, copy_end = 0;
      bool have_copy = false;

      /* Phase 1: coalesce and copy all dirty pages in this pass into WC. */
      for (size_t i = 0; i < count; i++) {
         uintptr_t pa = (uintptr_t)addrs[i];
         if (pa < base)
            continue;
         uint64_t off = (uint64_t)(pa - base);
         if (off >= limit)
            continue;
         uint64_t end = off + (uint64_t)gran;
         if (end > limit)
            end = limit;

         if (!have_copy) {
            copy_start = off;
            copy_end = end;
            have_copy = true;
         } else if (off <= copy_end) {
            if (end > copy_end)
               copy_end = end;
         } else {
            memcpy((uint8_t *)ww->wc_ptr + copy_start,
                   (const uint8_t *)ww->ptr + copy_start,
                   (size_t)(copy_end - copy_start));
            copy_start = off;
            copy_end = end;
         }
      }
      if (have_copy) {
         memcpy((uint8_t *)ww->wc_ptr + copy_start,
                (const uint8_t *)ww->ptr + copy_start,
                (size_t)(copy_end - copy_start));
         flushed_any = true;
         /* Drain the WC store buffer BEFORE publishing dirty ranges so a
          * concurrent queue submit on another core cannot observe the new
          * dirty mark (or a reset watch) while WC stores are still buffered. */
         if (ops->post_copy_fence)
            ops->post_copy_fence(ops_ctx);
      }

      /* Phase 2: coalesce 16 KiB UAT dirty marks and publish them. */
      if (have_copy && ops->mark_dirty) {
         uint64_t mark_start = 0, mark_end = 0;
         bool have_mark = false;
         for (size_t i = 0; i < count; i++) {
            uintptr_t pa = (uintptr_t)addrs[i];
            if (pa < base)
               continue;
            uint64_t off = (uint64_t)(pa - base);
            if (off >= limit)
               continue;
            uint64_t end = off + (uint64_t)gran;
            if (end > limit)
               end = limit;

            uint64_t uat_off = off & ~uat_mask;
            if (uat_off >= mark_limit)
               continue;
            uint64_t uat_end = (end + uat_mask) & ~uat_mask;
            if (uat_end > mark_limit)
               uat_end = mark_limit;
            if (!have_mark) {
               mark_start = uat_off;
               mark_end = uat_end;
               have_mark = true;
            } else if (uat_off <= mark_end) {
               if (uat_end > mark_end)
                  mark_end = uat_end;
            } else {
               ops->mark_dirty(ops_ctx, mark_start, mark_end - mark_start);
               mark_start = uat_off;
               mark_end = uat_end;
            }
         }
         if (have_mark)
            ops->mark_dirty(ops_ctx, mark_start, mark_end - mark_start);
      }
      if (count < cap)
         return flushed_any;
   }

   if (ops->reset_dirty_pages)
      ops->reset_dirty_pages(ops_ctx, ww->ptr, ww->size);
   memcpy(ww->wc_ptr, ww->ptr, ww->size);
   if (ops->post_copy_fence)
      ops->post_copy_fence(ops_ctx);
   if (ops->mark_dirty) {
      const uint64_t full_mark = limit < mark_limit ? limit : mark_limit;
      if (full_mark > 0)
         ops->mark_dirty(ops_ctx, 0, full_mark);
   }
   return true;
}

bool
hk_ww_end_map(struct hk_ww_state *ww, const struct hk_ww_ops *ops,
              void *ops_ctx, void **scratch_addrs, size_t scratch_cap,
              uint64_t bo_size)
{
   if (!ww || !ww->active)
      return false;

   bool flushed =
      hk_ww_flush(ww, ops, ops_ctx, scratch_addrs, scratch_cap, bo_size);
   ww->wc_ptr = NULL;
   ww->active = false;
   return flushed;
}
