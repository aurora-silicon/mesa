/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * Host test of aurora_d3d12_ww_track.h: a persistently mapped write-watched
 * shadow must show GPU writes on a nested Map without losing or resurrecting
 * CPU writes. Runs on any host; on Windows it uses the real write watch.
 */

#undef NDEBUG
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "c11/threads.h"

#ifdef _WIN32
#include <windows.h>
#else
/* Write watch without an MMU: a page is dirty when it was marked or when it no
 * longer matches the copy taken at the last reset. Every store is therefore
 * either in that copy, so before the reset, or reported. */
typedef size_t SIZE_T;
typedef uintptr_t ULONG_PTR;
typedef uint32_t DWORD;
#define MEM_COMMIT              0x1000u
#define MEM_RESERVE             0x2000u
#define MEM_RELEASE             0x8000u
#define MEM_WRITE_WATCH         0x200000u
#define PAGE_READWRITE          4u
#define WRITE_WATCH_FLAG_RESET  1u
#define EMU_PAGE                4096u

static struct {
   uint8_t *mem, *clean, *base;
   bool *marked;
   bool *untouched;
   size_t size;
   size_t commit_first, commit_end;
   bool commit_pending;
   bool read_armed;
   bool demand_zero_fault_on_read;
   /* Optional hook invoked right before ResetWriteWatch resets pages, used to
    * simulate a concurrent CPU write landing between memcpy and ResetWriteWatch. */
   void (*pre_reset_hook)(size_t first, size_t end);
} emu;
static int emu_allocs;
static bool emu_out_of_memory;

static void *
VirtualAlloc(void *addr, SIZE_T size, DWORD type, DWORD protect)
{
   assert(protect == PAGE_READWRITE);
   if (emu_out_of_memory)
      return NULL;
   if (addr) {
      assert(type == MEM_COMMIT);
      memset(addr, 0, size);
      if (emu.base && (uint8_t *)addr >= emu.base &&
          (size_t)((uint8_t *)addr - emu.base) + size <= emu.size) {
         emu.commit_first = (size_t)((uint8_t *)addr - emu.base) / EMU_PAGE;
         emu.commit_end = emu.commit_first + size / EMU_PAGE;
         emu.commit_pending = true;
         emu.read_armed = false;
      }
      return addr;
   }
   /* Reserved but uncommitted memory must not be relied on: poison it. */
   uint8_t *p = malloc(size);
   assert(p);
   memset(p, (type & MEM_COMMIT) ? 0 : 0xcd, size);
   emu_allocs++;
   if (type & MEM_WRITE_WATCH) {
      assert(!emu.mem);
      emu.mem = p;
      emu.clean = calloc(1, size);
      emu.marked = calloc(size / EMU_PAGE, sizeof(bool));
      emu.untouched = malloc(size / EMU_PAGE * sizeof(bool));
      emu.size = size;
      assert(emu.clean && emu.marked && emu.untouched);
      memset(emu.untouched, 1, size / EMU_PAGE * sizeof(bool));
   } else if (type == MEM_RESERVE) {
      emu.base = p;
   }
   return p;
}

static int
VirtualFree(void *addr, SIZE_T size, DWORD type)
{
   assert(size == 0 && type == MEM_RELEASE);
   if (addr == emu.mem) {
      const bool dz = emu.demand_zero_fault_on_read;
      free(emu.clean);
      free(emu.marked);
      free(emu.untouched);
      memset(&emu, 0, sizeof(emu));
      emu.demand_zero_fault_on_read = dz;
   } else if (addr == emu.base) {
      emu.base = NULL;
      emu.commit_pending = false;
      emu.read_armed = false;
   }
   free(addr);
   emu_allocs--;
   return 1;
}

static bool
emu_dirty(size_t page)
{
   return __atomic_load_n(&emu.marked[page], __ATOMIC_ACQUIRE) ||
          memcmp(emu.mem + page * EMU_PAGE, emu.clean + page * EMU_PAGE,
                 EMU_PAGE) != 0;
}

static void
emu_reset(size_t page)
{
   __atomic_store_n(&emu.marked[page], false, __ATOMIC_RELEASE);
   if (emu.untouched)
      emu.untouched[page] = false;
   memcpy(emu.clean + page * EMU_PAGE, emu.mem + page * EMU_PAGE, EMU_PAGE);
}

static unsigned
GetWriteWatch(DWORD flags, void *addr, SIZE_T size, void **out,
              ULONG_PTR *count, DWORD *gran)
{
   const size_t first = (size_t)((uint8_t *)addr - emu.mem) / EMU_PAGE;
   const size_t end = first + size / EMU_PAGE;
   ULONG_PTR n = 0;
   assert(size % EMU_PAGE == 0 && first * EMU_PAGE + size <= emu.size);
   /* Emulate Windows 11 ARM64 demand-zero read-fault behavior: reading freshly
    * committed MEM_WRITE_WATCH pages between aurora_ww_track_add()'s pre-read
    * and post-read GetWriteWatch queries resolves demand-zero faults and marks
    * those untouched pages dirty. */
   if (emu.demand_zero_fault_on_read && flags == 0 && emu.read_armed &&
       first == emu.commit_first && end == emu.commit_end) {
      for (size_t p = first; p < end; p++) {
         if (emu.untouched[p]) {
            emu.untouched[p] = false;
            __atomic_store_n(&emu.marked[p], true, __ATOMIC_RELEASE);
         }
      }
      emu.read_armed = false;
   }
   for (size_t p = first; p < end && n < *count; p++) {
      if (!emu_dirty(p))
         continue;
      out[n++] = emu.mem + p * EMU_PAGE;
      if (flags & WRITE_WATCH_FLAG_RESET)
         emu_reset(p);
   }
   if (emu.demand_zero_fault_on_read && flags == 0 && emu.commit_pending &&
       first == emu.commit_first && end == emu.commit_end) {
      emu.commit_pending = false;
      emu.read_armed = true;
   }
   *count = n;
   *gran = EMU_PAGE;
   return 0;
}

static unsigned
ResetWriteWatch(void *addr, SIZE_T size)
{
   const size_t first = (size_t)((uint8_t *)addr - emu.mem) / EMU_PAGE;
   const size_t end = first + size / EMU_PAGE;
   assert(size % EMU_PAGE == 0 && first * EMU_PAGE + size <= emu.size);
   if (emu.pre_reset_hook)
      emu.pre_reset_hook(first, end);
   for (size_t p = first; p < end; p++)
      emu_reset(p);
   return 0;
}
#endif

#include "../aurora_d3d12_ww_track.h"

#define PAGES 1024u
#define HEAP_SIZE ((uint64_t)PAGES * AURORA_WW_PAGE)

static struct {
   uint8_t *ww, *wc;
   struct aurora_ww_track track;
   uint32_t uploads; /* Pages reported by the last pull */
   uint64_t last_upload;
} heap;

static void
heap_create(void)
{
   memset(&heap, 0, sizeof(heap));
   heap.ww = VirtualAlloc(NULL, HEAP_SIZE,
                          MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                          PAGE_READWRITE);
   heap.wc = calloc(1, HEAP_SIZE);
   assert(heap.ww && heap.wc);
}

static void
heap_destroy(void)
{
   aurora_ww_track_free(&heap.track);
   assert(!heap.track.base && !heap.track.pages);
   VirtualFree(heap.ww, 0, MEM_RELEASE);
   free(heap.wc);
#ifndef _WIN32
   assert(emu_allocs == 0);
#endif
}

static void
cpu_write(uint64_t off, uint32_t value)
{
   __atomic_store_n((uint32_t *)(heap.ww + off), value, __ATOMIC_RELAXED);
#ifndef _WIN32
   emu.untouched[off / EMU_PAGE] = false;
   __atomic_store_n(&emu.marked[off / EMU_PAGE], true, __ATOMIC_RELEASE);
#endif
}

static uint32_t
cpu_read(uint64_t off)
{
   return __atomic_load_n((uint32_t *)(heap.ww + off), __ATOMIC_RELAXED);
}

static void
gpu_write(uint64_t off, uint32_t value)
{
   memcpy(heap.wc + off, &value, sizeof(value));
}

static uint32_t
gpu_read(uint64_t off)
{
   uint32_t value;
   memcpy(&value, heap.wc + off, sizeof(value));
   return value;
}

static void
gpu_may_write(uint64_t off, uint64_t size)
{
   assert(aurora_ww_track_add(&heap.track, heap.ww, heap.wc, HEAP_SIZE, off,
                              size));
}

static uint32_t
dirty_pages(void)
{
   static void *addrs[PAGES];
   ULONG_PTR count = PAGES;
   DWORD gran;
   assert(GetWriteWatch(0, heap.ww, HEAP_SIZE, addrs, &count, &gran) == 0);
   return (uint32_t)count;
}

/* What ExecuteCommandLists and the last Unmap do: upload the dirty pages. */
static void
submit(void)
{
   static void *addrs[PAGES];
   ULONG_PTR count = PAGES;
   DWORD gran;
   assert(GetWriteWatch(WRITE_WATCH_FLAG_RESET, heap.ww, HEAP_SIZE, addrs,
                        &count, &gran) == 0);
   for (ULONG_PTR i = 0; i < count; i++) {
      const uint64_t off = (uint64_t)((uint8_t *)addrs[i] - heap.ww);
      aurora_ww_track_upload(&heap.track, heap.ww, heap.wc, off, off + gran);
   }
}

static void
uploaded(void *data, uint64_t off, uint64_t size)
{
   assert(data == &heap && size == AURORA_WW_PAGE && off % AURORA_WW_PAGE == 0);
   heap.uploads++;
   heap.last_upload = off;
}

static bool
pull(void)
{
   heap.uploads = 0;
   const bool any =
      aurora_ww_track_pull(&heap.track, heap.ww, heap.wc, uploaded, &heap);
   assert(any == (heap.uploads != 0));
   return any;
}

/* What a nested Map does. Returns true if the pull had to upload something. */
static bool
nested_map(void)
{
   submit();
   return pull();
}

/* mesa#3694: Map, write 0, GPU copies nonzero over it, Map again and read. */
static void
test_gpu_copy_is_visible(void)
{
   heap_create();
   cpu_write(0, 0);
   gpu_may_write(0, 4);
   submit();
   gpu_write(0, 0xdeadbeef);
   assert(cpu_read(0) == 0); /* The shadow alone is stale */
   assert(!nested_map());
   assert(cpu_read(0) == 0xdeadbeef);

   /* The merged bytes are not CPU writes: nothing goes back up, now or later,
    * so the next GPU write is not overwritten with this one. */
   assert(dirty_pages() == 0);
   gpu_write(0, 0xcafef00d);
   submit();
   assert(gpu_read(0) == 0xcafef00d);
   nested_map();
   assert(cpu_read(0) == 0xcafef00d);
   heap_destroy();
}

static void
test_cpu_write_in_same_page_survives(void)
{
   heap_create();
   cpu_write(0, 0);
   gpu_may_write(0, 4);
   submit();
   gpu_write(0, 0x11111111);
   cpu_write(4, 0x22222222); /* Not uploaded yet */
   cpu_write(256, 0x33333333);
   nested_map();
   assert(cpu_read(0) == 0x11111111 && gpu_read(0) == 0x11111111);
   assert(cpu_read(4) == 0x22222222 && gpu_read(4) == 0x22222222);
   assert(cpu_read(256) == 0x33333333 && gpu_read(256) == 0x33333333);

   /* The CPU has the last word on a value both sides changed. */
   gpu_write(0, 0x44444444);
   cpu_write(0, 0x55555555);
   nested_map();
   submit();
   assert(cpu_read(0) == 0x55555555 && gpu_read(0) == 0x55555555);
   heap_destroy();
}

/* Rule 1: a value both sides wrote is the one or the other, never bytes of
 * each (0x507). */
static void
test_words_do_not_tear(void)
{
   for (unsigned with_map = 0; with_map < 2; with_map++) {
      heap_create();
      gpu_may_write(0, 4);
      gpu_write(0, 0x500);
      cpu_write(0, 7);
      if (with_map)
         nested_map();
      submit();
      assert(cpu_read(0) == 7 && gpu_read(0) == 7);
      heap_destroy();
   }
}

/* Rule 1: uploading CPU data leaves what the GPU wrote next to it alone. */
static void
test_submit_keeps_gpu_data_in_page(void)
{
   heap_create();
   cpu_write(0, 0);
   gpu_may_write(0, 512);
   submit();
   gpu_write(0, 5);
   cpu_write(256, 1);
   submit();
   assert(gpu_read(0) == 5 && gpu_read(256) == 1);
   nested_map();
   assert(cpu_read(0) == 5 && cpu_read(256) == 1);

   /* Again, with a value that was read back before. */
   gpu_write(0, 6);
   cpu_write(256, 2);
   submit();
   assert(gpu_read(0) == 6 && gpu_read(256) == 2);
   nested_map();
   assert(cpu_read(0) == 6 && cpu_read(256) == 2);

   /* What the CPU uploaded is no longer newer than the GPU's next write. */
   gpu_write(256, 3);
   nested_map();
   assert(cpu_read(256) == 3);
   heap_destroy();
}

/* Rule 2: resetting a counter to the value the shadow still has. */
static void
test_silent_rewrite_is_uploaded(void)
{
   heap_create();
   cpu_write(0, 0);
   gpu_may_write(0, 4);
   for (unsigned frame = 1; frame < 4; frame++) {
      cpu_write(0, 0);
      submit();
      assert(gpu_read(0) == 0);
      gpu_write(0, frame);
      if (frame & 1) {
         nested_map();
         assert(cpu_read(0) == frame);
      }
   }
   heap_destroy();
}

/* Rule 2 again: a Map, of any resource in the heap, between the reset and the
 * submit must neither show the GPU's older value nor forget the reset. */
static void
test_silent_rewrite_survives_map(void)
{
   heap_create();
   cpu_write(0, 0);
   gpu_may_write(0, 4);
   submit();
   gpu_write(0, 5);
   cpu_write(0, 0);
   nested_map();
   assert(cpu_read(0) == 0);
   submit();
   assert(gpu_read(0) == 0);
   nested_map();
   assert(cpu_read(0) == 0);
   heap_destroy();
}

/* What page granularity cannot tell apart. These are not wanted, but they are
 * what the rules lead to; an application that maps first is safe from both. */
static void
test_wrong_guesses(void)
{
   for (unsigned map_first = 0; map_first < 2; map_first++) {
      /* Rule 3: a silent reset next to changed data is not noticed. */
      heap_create();
      cpu_write(0, 0);
      gpu_may_write(0, 4);
      submit();
      gpu_write(0, 5);
      if (map_first)
         nested_map();
      cpu_write(0, 0);
      cpu_write(256, 1);
      submit();
      assert(gpu_read(256) == 1);
      assert(gpu_read(0) == (map_first ? 0 : 5));
      heap_destroy();

      /* Rule 2: silently rewriting data next to a GPU write undoes it. */
      heap_create();
      cpu_write(256, 1);
      gpu_may_write(0, 4);
      submit();
      gpu_write(0, 5);
      if (map_first)
         nested_map();
      cpu_write(256, 1);
      submit();
      assert(gpu_read(256) == 1);
      assert(gpu_read(0) == (map_first ? 5 : 0));
      heap_destroy();
   }
}

/* The application writes from another thread after a Map uploaded the dirty
 * pages, but before it reads the GPU's words back. */
static void
test_write_during_map(void)
{
   heap_create();
   gpu_may_write(0, 8);
   gpu_write(0, 5);
   cpu_write(4, 7);
   assert(pull());
   assert(heap.uploads == 1 && heap.last_upload == 0);
   assert(cpu_read(0) == 5 && gpu_read(0) == 5);
   assert(cpu_read(4) == 7 && gpu_read(4) == 7);
   assert(dirty_pages() == 0);

   gpu_write(0, 6);
   cpu_write(0, 8);
   pull();
   assert(cpu_read(0) == 8);
   submit();
   assert(gpu_read(0) == 8);
   heap_destroy();
}

/* CPU writes still waiting for a submit when tracking starts are not mistaken
 * for data both sides agree on. */
static void
test_pending_upload_when_tracking_starts(void)
{
   heap_create();
   cpu_write(0, 1);
   cpu_write(2 * AURORA_WW_PAGE, 2);
   gpu_may_write(0, 3 * AURORA_WW_PAGE);
   cpu_write(8, 3); /* Rule 3 must not leave out the pending write at 0 */
   submit();
   assert(gpu_read(0) == 1 && gpu_read(8) == 3);
   assert(gpu_read(2 * AURORA_WW_PAGE) == 2);
   nested_map();
   assert(cpu_read(0) == 1 && cpu_read(2 * AURORA_WW_PAGE) == 2);
   heap_destroy();
}

static void
test_ranges(void)
{
   heap_create();
   /* Crosses bitset words and the 256-page limit of one snapshot. */
   const uint64_t first = 31, last = 600;
   gpu_may_write(first * AURORA_WW_PAGE + 4092, 4);
   gpu_may_write(64 * AURORA_WW_PAGE, 1); /* First of a bitset word */
   gpu_may_write(300 * AURORA_WW_PAGE, 1);
   gpu_may_write((first + 1) * AURORA_WW_PAGE - 1,
                 (last - first) * AURORA_WW_PAGE + 1);
   for (uint32_t p = 0; p < PAGES; p++)
      assert(!!BITSET_TEST(heap.track.pages, p) == (p >= first && p <= last));

   for (uint32_t p = 0; p < PAGES; p++)
      gpu_write((uint64_t)p * AURORA_WW_PAGE + 8, p + 1);
   nested_map();
   for (uint32_t p = 0; p < PAGES; p++)
      assert(cpu_read((uint64_t)p * AURORA_WW_PAGE + 8) ==
             (p >= first && p <= last ? p + 1 : 0));

   /* Dirty runs with tracked and untracked pages upload both. */
   for (uint32_t p = 20; p < 40; p++)
      cpu_write((uint64_t)p * AURORA_WW_PAGE + 16, ~p);
   aurora_ww_track_upload(&heap.track, heap.ww, heap.wc, 20 * AURORA_WW_PAGE,
                          40 * AURORA_WW_PAGE);
   for (uint32_t p = 20; p < 40; p++)
      assert(gpu_read((uint64_t)p * AURORA_WW_PAGE + 16) == ~p);

   /* Clamped to the heap. */
   gpu_may_write(HEAP_SIZE - 1, UINT64_MAX);
   gpu_may_write(HEAP_SIZE, 4);
   gpu_may_write(UINT64_MAX, UINT64_MAX);
   gpu_may_write(0, 0);
   assert(BITSET_TEST(heap.track.pages, PAGES - 1));
   assert(!BITSET_TEST(heap.track.pages, 0));
   gpu_write(HEAP_SIZE - 4, 7);
   nested_map();
   assert(cpu_read(HEAP_SIZE - 4) == 7);
   heap_destroy();
}

/* An application thread writes even words while this thread keeps mapping and
 * submitting; the GPU owns the odd words in between.
 *
 * A write that lands while its page is being uploaded leaves the page marked,
 * with nothing left to upload: rule 2, which would undo a GPU write. Waiting
 * for the writer to get through both pages once more keeps that out of here. */
#define STRESS_WORDS 2048u
#define STRESS_ROUNDS 300u
static bool stress_stop;
static uint32_t stress_sweeps;
static uint32_t stress_last[STRESS_WORDS];

static int
stress_writer(void *arg)
{
   (void)arg;
   uint32_t value = 1;
   while (!__atomic_load_n(&stress_stop, __ATOMIC_ACQUIRE)) {
      for (uint32_t i = 0; i < STRESS_WORDS; i += 2) {
         /* Nobody else writes this word: another value here means a merge
          * stored an old copy of it over the last write. */
         assert(cpu_read(i * 4) == stress_last[i]);
         stress_last[i] = value;
         cpu_write(i * 4, value++);
      }
      __atomic_fetch_add(&stress_sweeps, 1, __ATOMIC_RELEASE);
   }
   return 0;
}

static void
stress_wait_for_sweep(void)
{
   const uint32_t now = __atomic_load_n(&stress_sweeps, __ATOMIC_ACQUIRE);
   while (__atomic_load_n(&stress_sweeps, __ATOMIC_ACQUIRE) - now < 2)
      thrd_yield();
}

static void
test_concurrent_cpu_writes(void)
{
   heap_create();
   gpu_may_write(0, STRESS_WORDS * 4);
   thrd_t thread;
   assert(thrd_create(&thread, stress_writer, NULL) == thrd_success);
   for (uint32_t round = 1; round <= STRESS_ROUNDS; round++) {
      for (uint32_t i = 1; i < STRESS_WORDS; i += 2)
         gpu_write(i * 4, round * 4099 + i);
      stress_wait_for_sweep();
      nested_map();
      for (uint32_t i = 1; i < STRESS_WORDS; i += 2)
         assert(cpu_read(i * 4) == round * 4099 + i);
      if (round % 3 == 0) {
         submit();
         for (uint32_t i = 1; i < STRESS_WORDS; i += 2)
            assert(gpu_read(i * 4) == round * 4099 + i);
      }
   }
   __atomic_store_n(&stress_stop, true, __ATOMIC_RELEASE);
   thrd_join(thread, NULL);
   nested_map();
   submit();
   for (uint32_t i = 0; i < STRESS_WORDS; i += 2) {
      assert(cpu_read(i * 4) == stress_last[i]);
      assert(gpu_read(i * 4) == stress_last[i]);
   }
   heap_destroy();
}

static void
test_out_of_memory(void)
{
#ifndef _WIN32
   heap_create();
   emu_out_of_memory = true;
   assert(!aurora_ww_track_add(&heap.track, heap.ww, heap.wc, HEAP_SIZE, 0, 4));
   emu_out_of_memory = false;
   assert(heap.track.failed);
   assert(!aurora_ww_track_add(&heap.track, heap.ww, heap.wc, HEAP_SIZE, 0, 4));
   /* Uploads and unmapping still work. */
   cpu_write(0, 9);
   submit();
   assert(gpu_read(0) == 9);
   nested_map();
   heap_destroy();

   heap_create();
   gpu_may_write(0, 4);
   emu_out_of_memory = true;
   assert(!aurora_ww_track_add(&heap.track, heap.ww, heap.wc, HEAP_SIZE,
                               5 * AURORA_WW_PAGE, 4));
   emu_out_of_memory = false;
   assert(!BITSET_TEST(heap.track.pages, 5));
   heap_destroy();
#endif
}

static void
wb_dc_civac(uint8_t *cache, uint8_t *snap, uint8_t *ram, uint64_t off,
            uint64_t len)
{
   for (uint64_t l = off; l < off + len; l += 64u) {
      if (memcmp(cache + l, snap + l, 64u) != 0)
         memcpy(ram + l, cache + l, 64u);
      else
         memcpy(cache + l, ram + l, 64u);
      memcpy(snap + l, cache + l, 64u);
   }
}

/* On a write-back heap, wc is CPU-cached: invalidating tracked dirty pages
 * before aurora_ww_track_upload() keeps a GPU write to word A intact when the
 * CPU writes word B in the same 64-byte cache line. */
static void
test_writeback_cacheline_pre_invalidate(void)
{
   heap_create();
   uint8_t *ram = calloc(1, HEAP_SIZE);
   uint8_t *snap = calloc(1, HEAP_SIZE);
   assert(ram && snap);

   cpu_write(0, 0x11111111u);
   cpu_write(4, 0x22222222u);
   submit();
   gpu_may_write(0, AURORA_WW_PAGE);
   memcpy(ram, heap.wc, HEAP_SIZE);
   memcpy(snap, heap.wc, HEAP_SIZE);

   /* GPU writes word A to RAM while CPU cache still holds stale 0x11111111u;
    * CPU writes word B in the same 64-byte cache line (+4). */
   const uint32_t gpu_a = 0xaaaa1111u;
   const uint32_t cpu_b = 0xbbbb1111u;
   memcpy(ram + 0, &gpu_a, 4);
   cpu_write(4, cpu_b);

   /* Pre-invalidate tracked dirty page before uploading CPU words, then clean. */
   static void *addrs[PAGES];
   ULONG_PTR count = PAGES;
   DWORD gran = 0;
   assert(GetWriteWatch(WRITE_WATCH_FLAG_RESET, heap.ww, HEAP_SIZE, addrs,
                        &count, &gran) == 0);
   assert(count == 1);
   const uint64_t off = (uint64_t)((uint8_t *)addrs[0] - heap.ww);
   assert(BITSET_TEST(heap.track.pages, off / AURORA_WW_PAGE));
   wb_dc_civac(heap.wc, snap, ram, off, AURORA_WW_PAGE);
   aurora_ww_track_upload(&heap.track, heap.ww, heap.wc, off,
                          off + AURORA_WW_PAGE);
   wb_dc_civac(heap.wc, snap, ram, off, AURORA_WW_PAGE);

   uint32_t ram_a = 0, ram_b = 0;
   memcpy(&ram_a, ram + 0, 4);
   memcpy(&ram_b, ram + 4, 4);
   assert(ram_a == gpu_a);
   assert(ram_b == cpu_b);

   /* Subsequent nested Map pulls both fresh values cleanly. */
   assert(!aurora_ww_track_pull(&heap.track, heap.ww, heap.wc, uploaded, &heap));
   assert(cpu_read(0) == gpu_a);
   assert(cpu_read(4) == cpu_b);

   free(snap);
   free(ram);
   heap_destroy();
}

#ifndef _WIN32
static size_t race_inject_page;
static uint32_t race_inject_val;
static bool race_inject_fired;

static void
emu_inject_pre_reset_write(size_t first, size_t end)
{
   if (!race_inject_fired && race_inject_page >= first &&
       race_inject_page < end) {
      race_inject_fired = true;
      cpu_write((uint64_t)race_inject_page * AURORA_WW_PAGE + 12u,
                race_inject_val);
   }
}
#endif

/* Windows 11 ARM64 demand-zero MEM_WRITE_WATCH read-fault regression test:
 * reading freshly committed demand-zero pages in aurora_ww_track_add() marks
 * them dirty in GetWriteWatch() unless cleared. Covers:
 *  1. Untouched demand-zero page with pre-existing GPU write in wc
 *     (reproduces map_coherency_test.c:770).
 *  2. Multi-page untouched demand-zero tracking followed by GPU writes
 *     (reproduces ww_track_test.c:487).
 *  3. Mixed pre-dirty and untouched demand-zero pages in one tracked run.
 *  4. Host-emulated concurrent CPU write landing between memcpy and
 *     ResetWriteWatch. */
static void
test_demand_zero_read_fault(void)
{
#ifndef _WIN32
   const bool prev_dz = emu.demand_zero_fault_on_read;
   emu.demand_zero_fault_on_read = true;
#endif

   /* 1. GPU wrote 8 to an untouched demand-zero page before tracking starts. */
   heap_create();
   const uint64_t target_off = 2u * AURORA_WW_PAGE;
   gpu_write(target_off, 8u);
   gpu_may_write(target_off + 64u, 4u);
   assert(dirty_pages() == 0u);
   assert(!nested_map());
   assert(cpu_read(target_off) == 8u);
   assert(gpu_read(target_off) == 8u);
   heap_destroy();

   /* 2. Large untouched demand-zero range must remain clean after track_add. */
   heap_create();
   const uint32_t first = 31u, last = 600u;
   gpu_may_write((uint64_t)first * AURORA_WW_PAGE,
                 (uint64_t)(last - first + 1u) * AURORA_WW_PAGE);
   assert(dirty_pages() == 0u);
   for (uint32_t p = first; p <= last; p++)
      gpu_write((uint64_t)p * AURORA_WW_PAGE + 8u, p + 1u);
   assert(!nested_map());
   for (uint32_t p = first; p <= last; p++) {
      assert(cpu_read((uint64_t)p * AURORA_WW_PAGE + 8u) == p + 1u);
      assert(gpu_read((uint64_t)p * AURORA_WW_PAGE + 8u) == p + 1u);
   }
   heap_destroy();

   /* 3. Mixed pre-dirty pages (0, 2) + untouched demand-zero page (1) in one
    * run: pages 0 & 2 keep their WriteWatch marks and pending CPU writes while
    * page 1 stays clean and pulls its pre-existing GPU write. */
   heap_create();
   cpu_write(0u, 0x11111111u);
   gpu_write(AURORA_WW_PAGE + 4u, 0x22222222u);
   cpu_write(2u * AURORA_WW_PAGE, 0x33333333u);
   gpu_may_write(0u, 3u * AURORA_WW_PAGE);
   assert(dirty_pages() == 2u);
   assert(!nested_map());
   assert(cpu_read(0u) == 0x11111111u && gpu_read(0u) == 0x11111111u);
   assert(cpu_read(AURORA_WW_PAGE + 4u) == 0x22222222u &&
          gpu_read(AURORA_WW_PAGE + 4u) == 0x22222222u);
   assert(cpu_read(2u * AURORA_WW_PAGE) == 0x33333333u &&
          gpu_read(2u * AURORA_WW_PAGE) == 0x33333333u);
   heap_destroy();

#ifndef _WIN32
   /* 4. Concurrent CPU write lands between memcpy(ww->base) and
    * ResetWriteWatch(): post-reset zero check detects the non-zero word, keeps
    * t->base at the clean all-zero baseline (preserving pre-existing GPU writes
    * in wc), and re-arms WriteWatch so submit()+pull() keep both sides' writes. */
   heap_create();
   gpu_write(5u * AURORA_WW_PAGE + 4u, 0xaaaa5555u);
   race_inject_page = 5u;
   race_inject_val = 0xdeadbeefu;
   race_inject_fired = false;
   emu.pre_reset_hook = emu_inject_pre_reset_write;
   gpu_may_write(4u * AURORA_WW_PAGE, 3u * AURORA_WW_PAGE);
   emu.pre_reset_hook = NULL;
   assert(race_inject_fired);
   uint32_t base_gpu = 1u, base_cpu = 1u;
   memcpy(&base_gpu, heap.track.base + 5u * AURORA_WW_PAGE + 4u, 4u);
   memcpy(&base_cpu, heap.track.base + 5u * AURORA_WW_PAGE + 12u, 4u);
   assert(base_gpu == 0u);
   assert(base_cpu == 0u);
   assert(cpu_read(5u * AURORA_WW_PAGE + 12u) == 0xdeadbeefu);
   /* On real hardware __atomic_fetch_or(..., 0) re-arms WriteWatch; mark it in
    * the MMU-less emulator and confirm nested_map() preserves both GPU & CPU
    * words cleanly. */
   __atomic_store_n(&emu.marked[5u], true, __ATOMIC_RELEASE);
   assert(!nested_map());
   assert(gpu_read(5u * AURORA_WW_PAGE + 4u) == 0xaaaa5555u);
   assert(cpu_read(5u * AURORA_WW_PAGE + 4u) == 0xaaaa5555u);
   assert(gpu_read(5u * AURORA_WW_PAGE + 12u) == 0xdeadbeefu);
   assert(cpu_read(5u * AURORA_WW_PAGE + 12u) == 0xdeadbeefu);
   heap_destroy();

   /* Re-run key existing tests under demand-zero read-fault emulation. */
   test_pending_upload_when_tracking_starts();
   test_ranges();
   emu.demand_zero_fault_on_read = prev_dz;
#endif
}

int
main(void)
{
   test_gpu_copy_is_visible();
   test_cpu_write_in_same_page_survives();
   test_words_do_not_tear();
   test_submit_keeps_gpu_data_in_page();
   test_silent_rewrite_is_uploaded();
   test_silent_rewrite_survives_map();
   test_wrong_guesses();
   test_write_during_map();
   test_pending_upload_when_tracking_starts();
   test_ranges();
   test_concurrent_cpu_writes();
   test_out_of_memory();
   test_writeback_cacheline_pre_invalidate();
   test_demand_zero_read_fault();
   puts("ok");
   return 0;
}
