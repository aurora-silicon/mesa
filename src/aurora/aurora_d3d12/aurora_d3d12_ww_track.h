/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * Keeps a live MEM_WRITE_WATCH shadow coherent with GPU writes.
 *
 * A persistently mapped WRITE_COMBINE heap hands the application a cached
 * shadow (`ww`) of the WDDM allocation (`wc`). CPU writes travel ww -> wc at
 * submit. Once the GPU may write the heap, its writes must also travel
 * wc -> ww when the application maps the heap again.
 *
 * For every page the GPU may write, `base` holds what both sides last agreed
 * on. Words (aligned, 32 bits) of wc that differ from base were written by the
 * GPU. What the CPU wrote is less clear, because write watch reports pages.
 * For a page written since the last upload:
 *
 *  1. Words of ww that differ from base were written by the CPU. They win over
 *     a GPU write. Whole words, so that a value written by both sides does not
 *     end up with bytes of each.
 *  2. If no word differs, the application stored values that were there
 *     already, as when it resets a counter. Nothing tells where, so the whole
 *     page counts as written by the CPU.
 *  3. Otherwise words that equal base count as not written, and what the GPU
 *     wrote there stays.
 *
 * Rules 2 and 3 are guesses and can be wrong when CPU and GPU data share a
 * page. Under rule 3, a word reset to the value the shadow still holds keeps
 * the GPU's value if other data in its page changed. Under rule 2, a GPU write
 * is lost if the CPU rewrote only unchanged data next to it, or wrote while an
 * earlier upload was copying the page. A nested Map between the GPU write and
 * the CPU write avoids all of these. On a CPU-cached (write-back) heap, the
 * caller invalidates tracked dirty pages before uploading so a stale cached
 * line does not overwrite completed GPU writes in the same line; while the GPU
 * is still concurrently writing on a write-back heap, coherency granularity is
 * one cache line rather than one 32-bit word.
 *
 * Only VirtualAlloc, VirtualFree, GetWriteWatch and ResetWriteWatch are used
 * from the OS; tests/ww_track_test.c supplies them on other hosts.
 */

#ifndef AURORA_D3D12_WW_TRACK_H
#define AURORA_D3D12_WW_TRACK_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "util/bitset.h"

#define AURORA_WW_PAGE  4096u
#define AURORA_WW_WORDS (AURORA_WW_PAGE / 4u)

typedef uint32_t __attribute__((may_alias)) aurora_ww_word;

struct aurora_ww_track {
   uint8_t *base;      /* Reserved for the whole heap, committed as tracked */
   BITSET_WORD *pages; /* Pages the GPU may write. Never cleared while the
                        * shadow lives: a command list can run again. */
   uint32_t page_count;
   uint64_t idle_at;   /* For the caller: see map_heap_again_locked() */
   bool failed;        /* Out of memory: ww can no longer be made coherent */
};

/* Told about every range of wc that received CPU data during a pull. */
typedef void (*aurora_ww_uploaded_fn)(void *data, uint64_t off, uint64_t size);

/* Upload the words of one page that the CPU changed (rule 1). Returns true if
 * there were any. */
static inline bool
aurora_ww_push_words(const uint8_t *ww, uint8_t *base, uint8_t *wc)
{
   const aurora_ww_word *w = (const aurora_ww_word *)ww;
   aurora_ww_word *b = (aurora_ww_word *)base;
   bool stored = false;

   for (unsigned i = 0; i < AURORA_WW_WORDS; i++) {
      const uint32_t cur = __atomic_load_n(&w[i], __ATOMIC_RELAXED);
      if (cur == b[i])
         continue;
      ((volatile aurora_ww_word *)wc)[i] = cur;
      b[i] = cur;
      stored = true;
   }
   return stored;
}

/* Upload one tracked page that write watch reported. */
static inline void
aurora_ww_push_page(const uint8_t *ww, uint8_t *base, uint8_t *wc)
{
   if (aurora_ww_push_words(ww, base, wc))
      return;
   /* Rule 2. Through base, so that base is what wc received even while the
    * application keeps writing. */
   memcpy(base, ww, AURORA_WW_PAGE);
   memcpy(wc, base, AURORA_WW_PAGE);
}

/* Take over the words of one page that the GPU changed. Returns true if ww was
 * stored to. */
static inline bool
aurora_ww_pull_page(uint8_t *ww, uint8_t *base, const uint8_t *wc)
{
   uint32_t now[AURORA_WW_WORDS];
   aurora_ww_word *w = (aurora_ww_word *)ww;
   aurora_ww_word *b = (aurora_ww_word *)base;
   bool stored = false;

   memcpy(now, wc, sizeof(now)); /* wc is slow to read: read it once */
   if (memcmp(now, base, sizeof(now)) == 0)
      return false;

   for (unsigned i = 0; i < AURORA_WW_WORDS; i++) {
      if (now[i] == b[i])
         continue;
      /* Fails if the application, on another thread, wrote the word. */
      uint32_t expected = b[i];
      if (__atomic_compare_exchange_n(&w[i], &expected, now[i], false,
                                      __ATOMIC_RELAXED, __ATOMIC_RELAXED))
         stored = true;
      b[i] = now[i];
   }
   return stored;
}

static inline bool
aurora_ww_page_is_zero(const uint8_t *page)
{
   const aurora_ww_word *w = (const aurora_ww_word *)page;
   for (unsigned i = 0; i < AURORA_WW_WORDS; i++) {
      if (w[i] != 0u)
         return false;
   }
   return true;
}

static inline bool
aurora_ww_shadow_page_is_zero_atomic(const uint8_t *ww_page)
{
   const aurora_ww_word *w = (const aurora_ww_word *)ww_page;
   for (unsigned i = 0; i < AURORA_WW_WORDS; i++) {
      if (__atomic_load_n(&w[i], __ATOMIC_RELAXED) != 0u)
         return false;
   }
   return true;
}

/* The GPU may write [off, off + size) from now on. Returns false if that range
 * cannot be tracked. */
static inline bool
aurora_ww_track_add(struct aurora_ww_track *t, uint8_t *ww, const uint8_t *wc,
                    uint64_t heap_size, uint64_t off, uint64_t size)
{
   if (t->failed)
      return false;
   if (size == 0 || off >= heap_size)
      return true;
   if (size > heap_size - off)
      size = heap_size - off;

   const uint32_t end =
      (uint32_t)((off + size + AURORA_WW_PAGE - 1u) / AURORA_WW_PAGE);

   if (!t->pages) {
      const uint32_t count = (uint32_t)(heap_size / AURORA_WW_PAGE);
      t->pages = (BITSET_WORD *)calloc(BITSET_WORDS(count), sizeof(BITSET_WORD));
      t->base = (uint8_t *)VirtualAlloc(NULL, (SIZE_T)heap_size, MEM_RESERVE,
                                        PAGE_READWRITE);
      t->page_count = count;
      if (!t->pages || !t->base) {
         t->failed = true;
         return false;
      }
   }

   uint32_t p = (uint32_t)(off / AURORA_WW_PAGE);
   while (p < end) {
      if (BITSET_TEST(t->pages, p)) {
         /* Root UAVs name the same range for every draw and dispatch: get
          * through what is tracked already a word at a time. */
         const bool whole_word = p % BITSET_WORDBITS == 0 &&
                                 t->pages[p / BITSET_WORDBITS] == ~(BITSET_WORD)0;
         p += whole_word ? BITSET_WORDBITS : 1u;
         continue;
      }
      /* Bounded so the dirty page list fits on the stack. */
      void *dirty[256];
      uint32_t n = 1;
      while (n < ARRAY_SIZE(dirty) && p + n < end &&
             !BITSET_TEST(t->pages, p + n))
         n++;

      const uint64_t run = (uint64_t)p * AURORA_WW_PAGE;
      const size_t run_size = (size_t)n * AURORA_WW_PAGE;
      if (!VirtualAlloc(t->base + run, run_size, MEM_COMMIT, PAGE_READWRITE)) {
         t->failed = true;
         return false;
      }

      /* Query WriteWatch BEFORE reading ww: on Windows 11 ARM64, reading a
       * freshly committed demand-zero MEM_WRITE_WATCH page resolves a
       * demand-zero fault and marks that page dirty in GetWriteWatch(). Pages
       * already dirty before our read hold CPU bytes that wc has not received,
       * so copy their baseline directly from wc without touching ww and leave
       * their write-watch marks armed. */
      bool was_dirty[256] = { false };
      ULONG_PTR pre_count = ARRAY_SIZE(dirty);
      DWORD gran = 0;
      if (GetWriteWatch(0, ww + run, run_size, dirty, &pre_count, &gran) != 0) {
         memcpy(t->base + run, wc + run, run_size);
      } else {
         for (ULONG_PTR i = 0; i < pre_count; i++) {
            const uint64_t d = (uint64_t)((uint8_t *)dirty[i] - ww);
            if (d >= run && d < run + run_size)
               was_dirty[(d - run) / AURORA_WW_PAGE] = true;
         }

         bool any_clean = false;
         if (pre_count == 0) {
            memcpy(t->base + run, ww + run, run_size);
            any_clean = true;
         } else {
            for (uint32_t k = 0; k < n; k++) {
               const uint64_t page_off = run + (uint64_t)k * AURORA_WW_PAGE;
               if (was_dirty[k]) {
                  memcpy(t->base + page_off, wc + page_off, AURORA_WW_PAGE);
               } else {
                  memcpy(t->base + page_off, ww + page_off, AURORA_WW_PAGE);
                  any_clean = true;
               }
            }
         }

         if (any_clean) {
            ULONG_PTR post_count = ARRAY_SIZE(dirty);
            if (GetWriteWatch(0, ww + run, run_size, dirty, &post_count,
                              &gran) != 0) {
               for (uint32_t k = 0; k < n; k++) {
                  if (!was_dirty[k]) {
                     const uint64_t page_off =
                        run + (uint64_t)k * AURORA_WW_PAGE;
                     memcpy(t->base + page_off, wc + page_off, AURORA_WW_PAGE);
                  }
               }
            } else if (post_count > 0) {
               bool need_reset[256] = { false };
               bool any_reset = false;
               for (ULONG_PTR i = 0; i < post_count; i++) {
                  const uint64_t d = (uint64_t)((uint8_t *)dirty[i] - ww);
                  if (d < run || d >= run + run_size)
                     continue;
                  const uint32_t k = (uint32_t)((d - run) / AURORA_WW_PAGE);
                  if (was_dirty[k])
                     continue;
                  /* Only a demand-zero page can fault-on-read (always zeros).
                   * Any non-zero byte proves a concurrent CPU write raced with
                   * our read: copy wc as baseline and keep WriteWatch armed. */
                  if (!aurora_ww_page_is_zero(t->base + d)) {
                     memcpy(t->base + d, wc + d, AURORA_WW_PAGE);
                  } else {
                     need_reset[k] = true;
                     any_reset = true;
                  }
               }
               if (any_reset) {
                  uint32_t k = 0;
                  while (k < n) {
                     if (!need_reset[k]) {
                        k++;
                        continue;
                     }
                     uint32_t r_end = k + 1u;
                     while (r_end < n && need_reset[r_end])
                        r_end++;
                     const uint64_t r_off = run + (uint64_t)k * AURORA_WW_PAGE;
                     const size_t r_sz =
                        (size_t)(r_end - k) * AURORA_WW_PAGE;
                     if (ResetWriteWatch(ww + r_off, r_sz) != 0) {
                        memcpy(t->base + r_off, wc + r_off, r_sz);
                     } else {
                        for (uint32_t j = k; j < r_end; j++) {
                           const uint64_t page_off =
                              run + (uint64_t)j * AURORA_WW_PAGE;
                           if (!aurora_ww_shadow_page_is_zero_atomic(
                                  ww + page_off)) {
                              /* A real concurrent CPU write landed before
                               * ResetWriteWatch. Keep t->base all zeros (the
                               * clean baseline ww held before our read, so any
                               * pre-existing GPU writes in wc stay intact) and
                               * re-arm WriteWatch without disturbing stores. */
                              (void)__atomic_fetch_or(
                                 (aurora_ww_word *)(ww + page_off), 0u,
                                 __ATOMIC_RELAXED);
                           }
                        }
                     }
                     k = r_end;
                  }
               }
            }
         }
      }
      BITSET_SET_RANGE(t->pages, p, p + n - 1u);
      t->idle_at = 0; /* No Map has looked at these pages */
      p += n;
   }

   return true;
}

/* Upload the pages [off, end), which write watch reported. */
static inline void
aurora_ww_track_upload(struct aurora_ww_track *t, const uint8_t *ww,
                       uint8_t *wc, uint64_t off, uint64_t end)
{
   if (!t->pages || !t->base) {
      memcpy(wc + off, ww + off, (size_t)(end - off));
      return;
   }
   while (off < end) {
      if (BITSET_TEST(t->pages, off / AURORA_WW_PAGE)) {
         aurora_ww_push_page(ww + off, t->base + off, wc + off);
         off += AURORA_WW_PAGE;
         continue;
      }
      uint64_t stop = off + AURORA_WW_PAGE;
      while (stop < end && !BITSET_TEST(t->pages, stop / AURORA_WW_PAGE))
         stop += AURORA_WW_PAGE;
      if (stop > end)
         stop = end;
      memcpy(wc + off, ww + off, (size_t)(stop - off));
      off = stop;
   }
}

/* Our own stores marked these pages. Left like that, the next upload would take
 * them for CPU writes (rule 2) and put old GPU data over newer. Clear the marks
 * and upload what the CPU changed in the meantime. */
static inline bool
aurora_ww_track_settle(struct aurora_ww_track *t, uint8_t *ww, uint8_t *wc,
                       uint32_t first, uint32_t end,
                       aurora_ww_uploaded_fn uploaded, void *data)
{
   bool any = false;
   ResetWriteWatch(ww + (uint64_t)first * AURORA_WW_PAGE,
                   (SIZE_T)(end - first) * AURORA_WW_PAGE);
   for (uint32_t p = first; p < end; p++) {
      const uint64_t off = (uint64_t)p * AURORA_WW_PAGE;
      if (aurora_ww_push_words(ww + off, t->base + off, wc + off)) {
         uploaded(data, off, AURORA_WW_PAGE);
         any = true;
      }
   }
   return any;
}

/* Make GPU writes that reached wc visible in ww. The caller has just uploaded
 * every page that write watch reported. Returns true if wc was stored to. */
static inline bool
aurora_ww_track_pull(struct aurora_ww_track *t, uint8_t *ww, uint8_t *wc,
                     aurora_ww_uploaded_fn uploaded, void *data)
{
   bool any = false;
   if (!t->pages || !t->base)
      return false;

   unsigned start, end;
   BITSET_FOREACH_RANGE(start, end, t->pages, t->page_count) {
      uint32_t first = UINT32_MAX;
      for (uint32_t p = start; p < end; p++) {
         const uint64_t off = (uint64_t)p * AURORA_WW_PAGE;
         if (aurora_ww_pull_page(ww + off, t->base + off, wc + off)) {
            if (first == UINT32_MAX)
               first = p;
         } else if (first != UINT32_MAX) {
            any |= aurora_ww_track_settle(t, ww, wc, first, p, uploaded, data);
            first = UINT32_MAX;
         }
      }
      if (first != UINT32_MAX)
         any |= aurora_ww_track_settle(t, ww, wc, first, end, uploaded, data);
   }
   return any;
}

static inline void
aurora_ww_track_free(struct aurora_ww_track *t)
{
   if (t->base)
      VirtualFree(t->base, 0, MEM_RELEASE);
   free(t->pages);
   memset(t, 0, sizeof(*t));
}

#endif /* AURORA_D3D12_WW_TRACK_H */
