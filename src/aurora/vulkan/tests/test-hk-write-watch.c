/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Verify Borealis Win32 MEM_WRITE_WATCH shadow state transitions, dirty-page
 * flushing, and direct-map fallback semantics:
 *  - Failing shadow allocation permanently disables write-watch so a later
 *    remap stays on the direct path instead of overlaying a zeroed shadow
 *    over earlier direct writes.
 *  - Taking a direct (e.g. placed) mapping between shadow mappings releases
 *    any retained shadow and keeps subsequent maps on the direct path.
 *  - Normal shadow unmap/remap retains the shadow so partial-page updates
 *    preserve untouched bytes in the same 4 KiB page and other pages.
 *  - Multi-pass unsorted dirty-page drains and GetWriteWatch error fallbacks
 *    coalesce copies and 16 KiB UAT dirty marks accurately.
 */

#undef NDEBUG
#include "hk_write_watch.h"

#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define PAGE_SIZE 4096u
#define BUF_SIZE  ((size_t)HK_WW_MIN_SIZE) /* 1 MiB */

struct mark_range {
   uint64_t off;
   uint64_t size;
};

struct fake_ww_env {
   bool fail_alloc;
   bool fail_get_dirty;
   unsigned alloc_calls;
   unsigned free_calls;
   unsigned reset_calls;
   unsigned fence_calls;
   unsigned marks_before_fence;
   bool fence_seen_in_pass;
   const uint8_t *check_bo;
   size_t check_off_a;
   uint8_t check_val_a;
   size_t check_off_b;
   uint8_t check_val_b;
   void *last_shadow;
   size_t last_shadow_size;

   /* Mock dirty page queue returned by get_dirty_pages (consumed per pass). */
   void *dirty_addrs[32];
   size_t dirty_head;
   size_t dirty_tail;

   struct mark_range marks[32];
   size_t mark_count;
};

static void *
fake_alloc_shadow(void *ctx, size_t size)
{
   struct fake_ww_env *env = (struct fake_ww_env *)ctx;
   env->alloc_calls++;
   if (env->fail_alloc)
      return NULL;
   /* VirtualAlloc returns zero-initialized pages. */
   void *p = calloc(1, size);
   assert(p != NULL);
   env->last_shadow = p;
   env->last_shadow_size = size;
   return p;
}

static void
fake_free_shadow(void *ctx, void *ptr, size_t size)
{
   struct fake_ww_env *env = (struct fake_ww_env *)ctx;
   (void)size;
   env->free_calls++;
   if (env->last_shadow == ptr)
      env->last_shadow = NULL;
   free(ptr);
}

static int
fake_get_dirty_pages(void *ctx, void *ptr, size_t size, void **addrs,
                     size_t *count, uint32_t *gran)
{
   struct fake_ww_env *env = (struct fake_ww_env *)ctx;
   (void)ptr;
   (void)size;
   env->fence_seen_in_pass = false;
   if (env->fail_get_dirty)
      return -1;

   size_t avail = env->dirty_tail - env->dirty_head;
   size_t n = avail < *count ? avail : *count;
   for (size_t i = 0; i < n; i++)
      addrs[i] = env->dirty_addrs[env->dirty_head + i];
   env->dirty_head += n;
   *count = n;
   *gran = PAGE_SIZE;
   return 0;
}

static void
fake_reset_dirty_pages(void *ctx, void *ptr, size_t size)
{
   struct fake_ww_env *env = (struct fake_ww_env *)ctx;
   (void)ptr;
   (void)size;
   env->reset_calls++;
   env->dirty_head = env->dirty_tail = 0;
}

static void
fake_post_copy_fence(void *ctx)
{
   struct fake_ww_env *env = (struct fake_ww_env *)ctx;
   env->fence_calls++;
   env->fence_seen_in_pass = true;
   /* Every WC memcpy in this pass must have already landed before the fence. */
   if (env->check_bo) {
      assert(env->check_bo[env->check_off_a] == env->check_val_a);
      assert(env->check_bo[env->check_off_b] == env->check_val_b);
   }
}

static void
fake_mark_dirty(void *ctx, uint64_t off, uint64_t size)
{
   struct fake_ww_env *env = (struct fake_ww_env *)ctx;
   if (!env->fence_seen_in_pass)
      env->marks_before_fence++;
   assert(size > 0);
   assert(env->mark_count < sizeof(env->marks) / sizeof(env->marks[0]));
   env->marks[env->mark_count++] = (struct mark_range){
      .off = off,
      .size = size,
   };
}

static const struct hk_ww_ops fake_ops = {
   .alloc_shadow = fake_alloc_shadow,
   .free_shadow = fake_free_shadow,
   .get_dirty_pages = fake_get_dirty_pages,
   .reset_dirty_pages = fake_reset_dirty_pages,
   .post_copy_fence = fake_post_copy_fence,
   .mark_dirty = fake_mark_dirty,
};

static void
push_dirty_page(struct fake_ww_env *env, void *base, size_t page_idx)
{
   assert(env->dirty_tail <
          sizeof(env->dirty_addrs) / sizeof(env->dirty_addrs[0]));
   env->dirty_addrs[env->dirty_tail++] =
      (uint8_t *)base + page_idx * PAGE_SIZE;
}

/* Simulates hk_MapMemory2KHR's write-watch / direct-map selection. */
static uint8_t *
sim_map(struct hk_ww_state *ww, struct fake_ww_env *env, uint8_t *bo_mem,
        bool placed)
{
   if (!placed && ww->eligible) {
      if (hk_ww_begin_map(ww, &fake_ops, env, bo_mem, BUF_SIZE))
         return (uint8_t *)ww->ptr;
      /* Fallback to direct WC mapping after alloc failure. */
      return bo_mem;
   }

   /* Direct mapping (placed or previously disabled): must permanently disable
    * write-watch and free any retained shadow buffer. */
   if (ww->eligible || ww->ptr)
      hk_ww_disable(ww, &fake_ops, env);
   return bo_mem;
}

static void
sim_flush(struct hk_ww_state *ww, struct fake_ww_env *env)
{
   if (ww->active)
      (void)hk_ww_flush(ww, &fake_ops, env, NULL, 0, BUF_SIZE);
}

static void
sim_unmap(struct hk_ww_state *ww, struct fake_ww_env *env)
{
   if (ww->active)
      (void)hk_ww_end_map(ww, &fake_ops, env, NULL, 0, BUF_SIZE);
}

/* Reproducer from review:
 * 1. Dedicated 1 MiB transfer-source buffer, shadow VirtualAlloc fails on map 1.
 * 2. Write bytes 0 and 1 through direct fallback map, flush, and unmap.
 * 3. Let subsequent VirtualAlloc calls succeed; remap, update only byte 1,
 *    flush, and unmap.
 * 4. Verify untouched byte 0 survives (no zeroed shadow clobbering page 0). */
static void
test_fallback_remap_partial_write(void)
{
   uint8_t *bo = calloc(1, BUF_SIZE);
   assert(bo != NULL);

   struct fake_ww_env env = { .fail_alloc = true };
   struct hk_ww_state ww = { .eligible = true };

   /* Map 1: shadow alloc fails -> falls back to direct BO pointer. */
   uint8_t *p1 = sim_map(&ww, &env, bo, false);
   assert(p1 == bo);
   assert(!ww.eligible);
   assert(!ww.active);
   assert(ww.ptr == NULL);
   assert(env.alloc_calls == 1);

   p1[0] = 0xAA;
   p1[1] = 0xBB;
   sim_flush(&ww, &env);
   sim_unmap(&ww, &env);
   assert(bo[0] == 0xAA && bo[1] == 0xBB);

   /* Map 2: shadow alloc would now succeed, but allocation must stay direct. */
   env.fail_alloc = false;
   uint8_t *p2 = sim_map(&ww, &env, bo, false);
   assert(p2 == bo);
   assert(!ww.eligible);
   assert(!ww.active);
   assert(ww.ptr == NULL);
   assert(env.alloc_calls == 1);

   /* Partial write of only byte 1; byte 0 must survive untouched. */
   p2[1] = 0xCC;
   sim_flush(&ww, &env);
   sim_unmap(&ww, &env);
   assert(bo[0] == 0xAA);
   assert(bo[1] == 0xCC);

   /* Even a direct call to hk_ww_begin_map() must refuse once disabled. */
   assert(!hk_ww_begin_map(&ww, &fake_ops, &env, bo, BUF_SIZE));
   assert(env.alloc_calls == 1);

   hk_ww_disable(&ww, &fake_ops, &env);
   assert(env.free_calls == 0);
   free(bo);
}

/* Direct placed mapping between two normal mappings must drop any retained
 * shadow and keep future mappings direct so stale shadow pages cannot
 * overwrite bytes written via the direct placed mapping. */
static void
test_direct_placed_between_shadow_maps(void)
{
   uint8_t *bo = calloc(1, BUF_SIZE);
   assert(bo != NULL);

   struct fake_ww_env env = { 0 };
   struct hk_ww_state ww = { .eligible = true };

   /* Map 1: shadow succeeds, writes bytes 0 and 1, flushes on unmap. */
   uint8_t *p1 = sim_map(&ww, &env, bo, false);
   assert(p1 != bo && p1 == ww.ptr);
   assert(ww.active && ww.eligible);
   assert(env.alloc_calls == 1);

   p1[0] = 0x11;
   p1[1] = 0x22;
   push_dirty_page(&env, p1, 0);
   sim_unmap(&ww, &env);
   assert(!ww.active);
   assert(ww.ptr != NULL); /* retained across shadow unmaps */
   assert(bo[0] == 0x11 && bo[1] == 0x22);

   /* Map 2: direct placed map -> releases retained shadow & disables WW. */
   uint8_t *p2 = sim_map(&ww, &env, bo, true);
   assert(p2 == bo);
   assert(!ww.eligible);
   assert(!ww.active);
   assert(ww.ptr == NULL);
   assert(env.free_calls == 1);

   p2[0] = 0x55;
   sim_flush(&ww, &env);
   sim_unmap(&ww, &env);
   assert(bo[0] == 0x55 && bo[1] == 0x22);

   /* Map 3: normal map stays direct; updating only byte 1 keeps byte 0 = 0x55. */
   uint8_t *p3 = sim_map(&ww, &env, bo, false);
   assert(p3 == bo);
   assert(!ww.eligible && !ww.active && ww.ptr == NULL);
   assert(env.alloc_calls == 1);

   p3[1] = 0x66;
   sim_flush(&ww, &env);
   sim_unmap(&ww, &env);
   assert(bo[0] == 0x55);
   assert(bo[1] == 0x66);

   hk_ww_disable(&ww, &fake_ops, &env);
   assert(env.free_calls == 1);
   free(bo);
}

/* Normal shadow map -> unmap -> remap reuses retained shadow without
 * reallocating, and partial-page updates preserve untouched bytes in the same
 * page and untouched sibling pages. */
static void
test_retained_shadow_remap_partial_write(void)
{
   uint8_t *bo = calloc(1, BUF_SIZE);
   assert(bo != NULL);

   struct fake_ww_env env = { 0 };
   struct hk_ww_state ww = { .eligible = true };

   /* Map 1: write page 0 (bytes 0, 1) and page 2 (offset 8192). */
   uint8_t *p1 = sim_map(&ww, &env, bo, false);
   assert(p1 != bo);
   p1[0] = 0xA1;
   p1[1] = 0xB2;
   p1[2 * PAGE_SIZE] = 0xC3;
   push_dirty_page(&env, p1, 0);
   push_dirty_page(&env, p1, 2);
   sim_unmap(&ww, &env);
   assert(bo[0] == 0xA1 && bo[1] == 0xB2 && bo[2 * PAGE_SIZE] == 0xC3);
   /* Pages 0 and 2 both fall in UAT page [0, 16 KiB) -> single coalesced mark. */
   assert(env.mark_count == 1);
   assert(env.marks[0].off == 0 && env.marks[0].size == HK_WW_UAT_PAGE_SIZE);

   /* Map 2: reuses retained shadow; update only byte 1 in page 0. */
   env.mark_count = 0;
   uint8_t *p2 = sim_map(&ww, &env, bo, false);
   assert(p2 == p1);
   assert(env.alloc_calls == 1);
   p2[1] = 0xD4;
   push_dirty_page(&env, p2, 0);
   sim_flush(&ww, &env);
   assert(bo[0] == 0xA1);
   assert(bo[1] == 0xD4);
   assert(bo[2 * PAGE_SIZE] == 0xC3);
   assert(env.mark_count == 1);
   assert(env.marks[0].off == 0 && env.marks[0].size == HK_WW_UAT_PAGE_SIZE);

   /* Clean flush with no dirty pages is a no-op (no fence or mark). */
   env.mark_count = 0;
   unsigned fences_before = env.fence_calls;
   assert(!hk_ww_flush(&ww, &fake_ops, &env, NULL, 0, BUF_SIZE));
   assert(env.mark_count == 0);
   assert(env.fence_calls == fences_before);
   assert(env.marks_before_fence == 0);

   sim_unmap(&ww, &env);
   hk_ww_disable(&ww, &fake_ops, &env);
   assert(ww.ptr == NULL && !ww.eligible && !ww.active);
   assert(env.free_calls == 1);
   free(bo);
}

/* Multi-pass drain with unsorted dirty pages > scratch capacity and
 * GetWriteWatch failure fallback. */
static void
test_multipass_unsorted_and_error_fallback(void)
{
   uint8_t *bo = calloc(1, BUF_SIZE);
   assert(bo != NULL);
   /* Pre-seed a clean page in BO so we verify clean pages are not clobbered. */
   bo[1 * PAGE_SIZE] = 0x77;

   struct fake_ww_env env = { 0 };
   struct hk_ww_state ww = { .eligible = true };

   uint8_t *p = sim_map(&ww, &env, bo, false);
   assert(p != bo);

   /* Dirty pages 10, 0, 9, 8, 2 (unsorted, across 2 disjoint UAT ranges:
    * [0, 16 KiB) and [32 KiB, 48 KiB)), drained with scratch_cap = 2. */
   p[0 * PAGE_SIZE] = 0x01;
   p[2 * PAGE_SIZE] = 0x02;
   p[8 * PAGE_SIZE] = 0x08;
   p[9 * PAGE_SIZE] = 0x09;
   p[10 * PAGE_SIZE] = 0x0A;
   push_dirty_page(&env, p, 10);
   push_dirty_page(&env, p, 0);
   push_dirty_page(&env, p, 9);
   push_dirty_page(&env, p, 8);
   push_dirty_page(&env, p, 2);

   void *small_scratch[2];
   assert(hk_ww_flush(&ww, &fake_ops, &env, small_scratch, 2, BUF_SIZE));
   assert(bo[0 * PAGE_SIZE] == 0x01);
   assert(bo[1 * PAGE_SIZE] == 0x77); /* untouched clean page preserved */
   assert(bo[2 * PAGE_SIZE] == 0x02);
   assert(bo[8 * PAGE_SIZE] == 0x08);
   assert(bo[9 * PAGE_SIZE] == 0x09);
   assert(bo[10 * PAGE_SIZE] == 0x0A);

   /* GetWriteWatch error fallback resets watch and copies full shadow. */
   env.mark_count = 0;
   env.fail_get_dirty = true;
   p[1 * PAGE_SIZE] = 0xFE;
   assert(hk_ww_flush(&ww, &fake_ops, &env, small_scratch, 2, BUF_SIZE));
   assert(env.reset_calls == 1);
   assert(bo[1 * PAGE_SIZE] == 0xFE);
   assert(env.mark_count == 1);
   assert(env.marks[0].off == 0 && env.marks[0].size == BUF_SIZE);

   hk_ww_disable(&ww, &fake_ops, &env);
   assert(env.free_calls == 1);
   free(bo);
}

/* Verify WC store-buffer fence ordering (memcpy -> post_copy_fence ->
 * mark_dirty) for both multi-range passes and error fallback, plus the
 * defensive uat_off >= mark_limit guard when 0 < bo_size < ww->size. */
static void
test_fence_ordering_and_bo_size_bounds(void)
{
   uint8_t *bo = calloc(1, BUF_SIZE);
   assert(bo != NULL);

   struct fake_ww_env env = {
      .check_bo = bo,
      .check_off_a = 0 * PAGE_SIZE,
      .check_val_a = 0x31,
      .check_off_b = 12 * PAGE_SIZE,
      .check_val_b = 0x42,
   };
   struct hk_ww_state ww = { .eligible = true };

   uint8_t *p = sim_map(&ww, &env, bo, false);
   assert(p != bo);

   /* Two disjoint UAT ranges in one pass: both WC copies must finish before
    * post_copy_fence(), and post_copy_fence() must run before either
    * mark_dirty() call. */
   p[0 * PAGE_SIZE] = 0x31;
   p[12 * PAGE_SIZE] = 0x42;
   push_dirty_page(&env, p, 12);
   push_dirty_page(&env, p, 0);
   env.fence_seen_in_pass = false;
   assert(hk_ww_flush(&ww, &fake_ops, &env, NULL, 0, BUF_SIZE));
   assert(env.fence_calls == 1);
   assert(env.marks_before_fence == 0);
   assert(env.mark_count == 2);
   assert(env.marks[0].off == 0 && env.marks[0].size == HK_WW_UAT_PAGE_SIZE);
   assert(env.marks[1].off == 48u * 1024u &&
          env.marks[1].size == HK_WW_UAT_PAGE_SIZE);

   /* Defensive bounds check: 0 < bo_size < ww->size with a dirty page past
    * bo_size must not underflow (mark_end - mark_start) or emit OOB marks. */
   const uint64_t small_bo_size = 2u * HK_WW_UAT_PAGE_SIZE; /* 32 KiB */
   env.check_bo = NULL;
   env.mark_count = 0;
   env.fence_seen_in_pass = false;
   p[0 * PAGE_SIZE] = 0x51;
   p[16 * PAGE_SIZE] = 0x62; /* 64 KiB >= 32 KiB small_bo_size */
   push_dirty_page(&env, p, 0);
   push_dirty_page(&env, p, 16);
   assert(hk_ww_flush(&ww, &fake_ops, &env, NULL, 0, small_bo_size));
   assert(env.fence_calls == 2);
   assert(env.marks_before_fence == 0);
   assert(env.mark_count == 1);
   assert(env.marks[0].off == 0 && env.marks[0].size == HK_WW_UAT_PAGE_SIZE);

   /* Error fallback with small bo_size clamps full_mark to bo_size and still
    * fences after memcpy and before mark_dirty. */
   env.mark_count = 0;
   env.fence_seen_in_pass = false;
   env.fail_get_dirty = true;
   p[1 * PAGE_SIZE] = 0x73;
   env.check_bo = bo;
   env.check_off_a = 1 * PAGE_SIZE;
   env.check_val_a = 0x73;
   env.check_off_b = 0 * PAGE_SIZE;
   env.check_val_b = 0x51;
   assert(hk_ww_flush(&ww, &fake_ops, &env, NULL, 0, small_bo_size));
   assert(env.fence_calls == 3);
   assert(env.marks_before_fence == 0);
   assert(env.mark_count == 1);
   assert(env.marks[0].off == 0 && env.marks[0].size == small_bo_size);

   hk_ww_disable(&ww, &fake_ops, &env);
   assert(env.free_calls == 1);
   free(bo);
}

int
main(void)
{
   test_fallback_remap_partial_write();
   test_direct_placed_between_shadow_maps();
   test_retained_shadow_remap_partial_write();
   test_multipass_unsorted_and_error_fallback();
   test_fence_ordering_and_bo_size_bounds();
   printf("test-hk-write-watch: all 5 tests passed\n");
   return 0;
}
