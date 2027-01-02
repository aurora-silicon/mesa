/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Noting writes for the coverage proofs (hk_cover_note_range(),
 * hk_cover_address_write()): once the device has physical writes, notes for
 * memory with a device address take no lock, and no proof may change by that.
 *
 * Also the index of the upload shadows of an allocation: every query has to
 * give the answer of a walk of all of them.
 *
 * With the argument "bench", prints the cost of the notes behind storage
 * descriptors instead, and with "bench-shadows" that of recording a copy into
 * memory with many shadows. No Vulkan device is created.
 */
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "hk_buffer.h"
#include "hk_descriptor_set.h"
#include "hk_descriptor_set_layout.h"
#include "hk_device.h"
#include "hk_device_memory.h"
#include "hk_draw_coverage.h"
#include "hk_entrypoints.h"
#include "hk_physical_device.h"

#define CHECK(cond)                                                            \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
         abort();                                                              \
      }                                                                        \
   } while (0)

#define VA_BASE  UINT64_C(0x1000000000)
#define VA_STEP  UINT64_C(0x10000000)
#define MEM_SIZE UINT64_C(0x8000000)

struct fixture {
   struct hk_physical_device pdev;
   struct hk_device dev;
   unsigned count;
   struct hk_device_memory *mem;
   struct agx_bo *bo;
   struct agx_va *va;
};

static struct fixture *
fixture_create(unsigned count, uint64_t mem_size)
{
   struct fixture *f = calloc(1, sizeof(*f));
   CHECK(f);
   f->count = count;
   f->mem = calloc(count, sizeof(*f->mem));
   f->bo = calloc(count, sizeof(*f->bo));
   f->va = calloc(count, sizeof(*f->va));
   CHECK(f->mem && f->bo && f->va);

   vk_object_base_init(NULL, &f->pdev.vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
   f->pdev.dev.chip = f->dev.dev.chip = AGX_CHIP_G17P;
   f->dev.vk.physical = &f->pdev.vk;
   vk_object_base_init(&f->dev.vk, &f->dev.vk.base, VK_OBJECT_TYPE_DEVICE);
   f->dev.dev.ops.bo_mmap_independent = true;
   simple_mtx_init(&f->dev.image_va_binds_lock, mtx_plain);
   rb_tree_init(&f->dev.cover_inputs);

   for (unsigned i = 0; i < count; ++i) {
      struct hk_device_memory *mem = &f->mem[i];
      f->va[i].addr = VA_BASE + i * VA_STEP;
      f->va[i].size_B = f->bo[i].size = mem_size;
      f->bo[i].va = &f->va[i];
      mem->vk.base.device = &f->dev.vk;
      mem->vk.size = mem->cover_size = mem_size;
      mem->bo = &f->bo[i];
      mem->cover_bda = true;
      simple_mtx_init(&mem->shader_reach.lock, mtx_plain);
      rb_tree_insert(&f->dev.cover_inputs, &mem->cover_node,
                     hk_cover_input_order);
   }
   return f;
}

static void
fixture_destroy(struct fixture *f)
{
   for (unsigned i = 0; i < f->count; ++i) {
      util_dynarray_fini(&f->mem[i].cover_retired_ranges);
      util_dynarray_fini(&f->mem[i].cover_writes);
      simple_mtx_destroy(&f->mem[i].shader_reach.lock);
   }
   simple_mtx_destroy(&f->dev.image_va_binds_lock);
   free(f->mem);
   free(f->bo);
   free(f->va);
   free(f);
}

static uint32_t
rnd(uint32_t *state)
{
   *state ^= *state << 13;
   *state ^= *state >> 17;
   *state ^= *state << 5;
   return *state;
}

/* The same notes for each byte, without locks or short ways: an interval takes
 * the cause of the last write to it, except that a buffer usage stays. */
#define MODEL_SIZE 1024
struct model {
   uint8_t cause[MODEL_SIZE];
};

static void
model_note(struct model *m, unsigned lo, unsigned hi, uint8_t cause)
{
   while (lo > 0 && m->cause[lo - 1])
      lo--;
   while (hi < MODEL_SIZE && m->cause[hi])
      hi++;
   for (unsigned i = lo; i < hi; ++i) {
      if (m->cause[i] == HK_COVER_WRITE_USAGE)
         cause = HK_COVER_WRITE_USAGE;
   }
   memset(&m->cause[lo], cause, hi - lo);
}

static bool
rejected(struct hk_device_memory *mem, unsigned offset, unsigned size)
{
   const struct hk_cover_input input = {mem, offset, size};
   return hk_cover_input_miss(input) != NULL;
}

/* A proof must be rejected for the same bytes as in the model, and for all
 * bytes with a device address after a physical write, whenever that comes. */
static void
test_same_proofs(void)
{
   static const enum hk_cover_write_cause causes[] = {
      HK_COVER_WRITE_STORAGE, HK_COVER_WRITE_BDA,   HK_COVER_WRITE_COPY,
      HK_COVER_WRITE_FILL,    HK_COVER_WRITE_IMAGE, HK_COVER_WRITE_USAGE,
   };
   uint32_t seed = 0x9e3779b9;

   for (unsigned round = 0; round < 1500; ++round) {
      struct fixture *f = fixture_create(2, MODEL_SIZE);
      struct model m[2] = {0};
      const unsigned physical_at = rnd(&seed) % 48;
      /* The usage of a buffer can come after notes in the same memory. */
      const unsigned bda_at = rnd(&seed) % 48;
      f->mem[0].cover_bda = f->mem[1].cover_bda = false;

      for (unsigned step = 0; step < 32; ++step) {
         f->dev.cover_physical_writes |= step == physical_at;
         f->mem[1].cover_bda |= step == bda_at;

         const unsigned i = rnd(&seed) % 2;
         struct hk_device_memory *mem = &f->mem[i];
         const unsigned lo = rnd(&seed) % MODEL_SIZE;
         const unsigned hi = lo + 1 + rnd(&seed) % MIN2(MODEL_SIZE - lo, 96);
         const enum hk_cover_write_cause cause =
            causes[rnd(&seed) % ARRAY_SIZE(causes)];
         /* Only memory with the usage has an address to write a descriptor of. */
         if (cause == HK_COVER_WRITE_BDA && mem->cover_bda)
            hk_cover_address_write(&f->dev, f->va[i].addr + lo, hi - lo);
         else
            hk_cover_note_range(mem, lo, hi - lo, cause);
         model_note(&m[i], lo, hi, cause);

         for (unsigned k = 0; k < 2; ++k) {
            const bool all =
               f->mem[k].cover_bda && f->dev.cover_physical_writes;
            for (unsigned b = 0; b < MODEL_SIZE; ++b)
               CHECK(rejected(&f->mem[k], b, 1) == (all || m[k].cause[b]));
         }
      }
      CHECK(!f->mem[0].cover_gpu_written && !f->mem[1].cover_gpu_written);
      fixture_destroy(f);
   }
}

/* Holds the locks of the notes: one that still takes them hangs. */
static void
test_no_lock(void)
{
   struct fixture *f = fixture_create(2, MEM_SIZE);
   struct hk_device_memory *mem = &f->mem[1];

   hk_cover_address_write(&f->dev, f->va[1].addr + 256, 64);
   CHECK(!f->dev.cover_physical_writes);
   CHECK(rejected(mem, 256, 64) && !rejected(mem, 0, 256));

   /* An address of no allocation is a physical write. */
   hk_cover_address_write(&f->dev, VA_BASE + 5 * VA_STEP, 64);
   CHECK(f->dev.cover_physical_writes);
   CHECK(rejected(mem, 0, 256));

   simple_mtx_lock(&f->dev.image_va_binds_lock);
   simple_mtx_lock(&mem->shader_reach.lock);
   hk_cover_address_write(&f->dev, f->va[1].addr + 4096, 64);
   hk_cover_note_range(mem, 4096, 64, HK_COVER_WRITE_STORAGE);
   simple_mtx_unlock(&mem->shader_reach.lock);
   simple_mtx_unlock(&f->dev.image_va_binds_lock);
   CHECK(rejected(mem, 4096, 64));

   /* The frame anatomy still gets every range and its cause. */
   f->dev.cover_notes = mem->cover_notes = true;
   hk_cover_address_write(&f->dev, f->va[1].addr + 8192, 64);
   hk_cover_note_range(mem, 16384, 64, HK_COVER_WRITE_STORAGE);
   const char *miss = hk_cover_range_miss(mem, 8192, 64);
   CHECK(miss && !strcmp(miss, "gpu_written(bda)"));
   miss = hk_cover_range_miss(mem, 16384, 64);
   CHECK(miss && !strcmp(miss, "gpu_written(storage)"));
   fixture_destroy(f);
}

static void
test_narrow_address_write(void)
{
   struct fixture *f = fixture_create(2, MEM_SIZE);
   struct hk_device_memory *other = &f->mem[0];
   struct hk_device_memory *target = &f->mem[1];

   /* Tail write (AS scratch / serialized dst) marks [off, cover_size) only
    * without poisoning device-wide cover_physical_writes. */
   hk_cover_address_write_tail(&f->dev, f->va[1].addr + 4096, HK_COVER_PHYS_AS);
   CHECK(!f->dev.cover_physical_writes);
   CHECK(!f->dev.cover_physical_writes_causes);
   CHECK(!rejected(target, 0, 4096));
   CHECK(rejected(target, 4096, MEM_SIZE - 4096));
   CHECK(!rejected(other, 0, MEM_SIZE));

   /* A write covered by a live sparse buffer does not escalate to device-wide
    * physical writes (backing memories are already marked HK_COVER_WRITE_SPARSE
    * on sparse bind). */
   u_rwlock_init(&f->dev.sparse_buffers.lock);
   rb_tree_init(&f->dev.sparse_buffers.with_map);
   rb_tree_init(&f->dev.sparse_buffers.without_map);
   struct agx_va sparse_va = {.addr = VA_BASE + 9 * VA_STEP, .size_B = 65536};
   struct hk_buffer sparse_buf = {
      .vk = {.size = 65536,
             .create_flags = VK_BUFFER_CREATE_SPARSE_BINDING_BIT,
             .device_address = sparse_va.addr},
      .va = &sparse_va,
   };
   hk_sparse_buffer_register(&f->dev, &sparse_buf);

   hk_cover_address_write(&f->dev, sparse_va.addr + 128, 4096);
   CHECK(!f->dev.cover_physical_writes);
   CHECK(!f->dev.cover_physical_writes_causes);

   hk_cover_address_write_tail(&f->dev, sparse_va.addr + 128, HK_COVER_PHYS_AS);
   CHECK(!f->dev.cover_physical_writes);
   CHECK(!f->dev.cover_physical_writes_causes);

   /* Out-of-bounds write past the sparse buffer escalates and records cause. */
   hk_cover_address_write_ex(&f->dev, sparse_va.addr + 65000, 1024, false,
                             false, HK_COVER_PHYS_COPY_MEM);
   CHECK(f->dev.cover_physical_writes);
   CHECK(f->dev.cover_physical_writes_causes == HK_COVER_PHYS_COPY_MEM);
   CHECK(rejected(other, 0, 64));

   hk_sparse_buffer_unregister(&f->dev, &sparse_buf);
   u_rwlock_destroy(&f->dev.sparse_buffers.lock);

   /* Overflow past a cover_inputs allocation marks its tail and escalates. */
   f->dev.cover_physical_writes = false;
   f->dev.cover_physical_writes_causes = 0;
   hk_cover_address_write_ex(&f->dev, f->va[0].addr + MEM_SIZE - 64, 128, false,
                             false, HK_COVER_PHYS_XFB);
   CHECK(f->dev.cover_physical_writes);
   CHECK(f->dev.cover_physical_writes_causes == HK_COVER_PHYS_XFB);
   CHECK(rejected(other, MEM_SIZE - 64, 64));

   /* Without bo_mmap_independent, require_mmap_independent=true is a no-op
    * while require_mmap_independent=false escalates conservatively. */
   f->dev.dev.ops.bo_mmap_independent = false;
   f->dev.cover_physical_writes = false;
   f->dev.cover_physical_writes_causes = 0;
   hk_cover_address_write(&f->dev, f->va[0].addr, 64);
   CHECK(!f->dev.cover_physical_writes);
   hk_cover_address_write_ex(&f->dev, f->va[0].addr, 64, false, false,
                             HK_COVER_PHYS_AS);
   CHECK(f->dev.cover_physical_writes);
   CHECK(f->dev.cover_physical_writes_causes == HK_COVER_PHYS_AS);

   fixture_destroy(f);
}

/* What reclaiming remembers about a shadow must not change its answer, however
 * notes and queries interleave. */
static void
test_overwritten_shadows(void)
{
   enum { SHADOWS = 24 };
   uint32_t seed = 0x2545f491;

   for (unsigned round = 0; round < 400; ++round) {
      struct fixture *f = fixture_create(1, MODEL_SIZE);
      struct hk_device_memory *mem = &f->mem[0];
      struct hk_cover_shadow shadows[SHADOWS] = {0};
      bool written[MODEL_SIZE] = {0};
      mem->cover_bda = false;
      mem->cover_notes = round & 1;
      for (unsigned i = 0; i < SHADOWS; ++i) {
         shadows[i].offset = rnd(&seed) % MODEL_SIZE;
         shadows[i].size =
            1 + rnd(&seed) % MIN2(MODEL_SIZE - shadows[i].offset, 64);
      }

      for (unsigned step = 0; step < 96; ++step) {
         const unsigned lo = rnd(&seed) % MODEL_SIZE;
         const unsigned hi = lo + 1 + rnd(&seed) % MIN2(MODEL_SIZE - lo, 48);
         const uint64_t gen = mem->cover_writes_gen;
         bool grows = false;
         for (unsigned b = lo; b < hi; ++b) {
            grows |= !written[b];
            written[b] = true;
         }
         hk_cover_note_range(mem, lo, hi - lo, HK_COVER_WRITE_COPY);
         CHECK((mem->cover_writes_gen != gen) == grows);

         simple_mtx_lock(&mem->shader_reach.lock);
         for (unsigned i = 0; i < SHADOWS; ++i) {
            /* Leave some for later, with an older answer. */
            if (rnd(&seed) % 3 == 0)
               continue;
            bool all = true;
            for (unsigned b = 0; b < shadows[i].size; ++b)
               all &= written[shadows[i].offset + b];
            CHECK(hk_cover_shadow_overwritten_locked(mem, &shadows[i]) == all);
         }
         simple_mtx_unlock(&mem->shader_reach.lock);
      }

   /* A write to all of the memory changes no range. */
      hk_cover_note_write(mem, HK_COVER_WRITE_SPARSE);
      simple_mtx_lock(&mem->shader_reach.lock);
      for (unsigned i = 0; i < SHADOWS; ++i)
         CHECK(hk_cover_shadow_overwritten_locked(mem, &shadows[i]));
      simple_mtx_unlock(&mem->shader_reach.lock);
      fixture_destroy(f);
   }
}

static void
check_shadow_invariants(struct hk_device_memory *mem)
{
   simple_mtx_lock(&mem->shader_reach.lock);
   rb_tree_validate(&mem->cover_shadow_tree);

   unsigned cnt[2] = {0, 0}, bytes[2] = {0, 0};
   unsigned quad_cnt = 0, quad_bytes = 0;
   uint64_t seq = UINT64_MAX;
   unsigned unclaimed_expected = 0, invalid_expected = 0;
   struct hk_cover_shadow **prev_next = &mem->cover_shadows;
   for (struct hk_cover_shadow *s = mem->cover_shadows; s; s = s->next) {
      CHECK(s->index.prev_next == prev_next);
      prev_next = &s->next;
      const unsigned tier = hk_cover_shadow_tier(s);
      cnt[tier]++;
      bytes[tier] += s->marker ? 0 : s->size;
      if (tier && (s->quad_candidate || s->used_by_cover)) {
         quad_cnt++;
         quad_bytes += s->marker ? 0 : s->size;
      }
      CHECK(s->index.seq < seq);
      seq = s->index.seq;

      if (!s->claimed) {
         CHECK(s->index.reclaim_prev_next != NULL);
         unclaimed_expected++;
      } else if (s->invalid || s->transient) {
         CHECK(s->index.reclaim_prev_next != NULL);
         invalid_expected++;
      } else {
         CHECK(s->index.reclaim_prev_next == NULL);
      }

      /* Must be findable in cover_shadow_tree. */
      bool found = false;
      uinterval_tree_foreach(struct hk_cover_shadow, it,
                             hk_va_bind_units(s->offset, s->offset + s->size),
                             &mem->cover_shadow_tree, index.node) {
         if (it == s) {
            found = true;
            break;
         }
      }
      CHECK(found);
   }
   CHECK(cnt[0] == mem->cover_tier_count[0] && cnt[1] == mem->cover_tier_count[1]);
   CHECK(bytes[0] == mem->cover_tier_bytes[0] && bytes[1] == mem->cover_tier_bytes[1]);
   CHECK(quad_cnt == mem->cover_quad_count && quad_bytes == mem->cover_quad_bytes);
   CHECK(mem->cover_has_shadows == (mem->cover_shadows != NULL));
   CHECK(rb_tree_is_empty(&mem->cover_shadow_tree) == !mem->cover_shadows);

   unsigned unclaimed_actual = 0;
   struct hk_cover_shadow **uprev = &mem->cover_unclaimed_shadows;
   for (struct hk_cover_shadow *s = mem->cover_unclaimed_shadows; s;
        s = s->index.reclaim_next) {
      CHECK(s->index.reclaim_prev_next == uprev);
      uprev = &s->index.reclaim_next;
      CHECK(!s->claimed);
      unclaimed_actual++;
   }
   CHECK(unclaimed_actual == unclaimed_expected);

   unsigned invalid_actual = 0;
   struct hk_cover_shadow **iprev = &mem->cover_invalid_shadows;
   for (struct hk_cover_shadow *s = mem->cover_invalid_shadows; s;
        s = s->index.reclaim_next) {
      CHECK(s->index.reclaim_prev_next == iprev);
      iprev = &s->index.reclaim_next;
      CHECK(s->claimed && (s->invalid || s->transient));
      invalid_actual++;
   }
   CHECK(invalid_actual == invalid_expected);
   simple_mtx_unlock(&mem->shader_reach.lock);
}

/* Verify that interval-tree indexing, reclaim-subset tracking, and O(1) tier
 * and quad accounting match brute-force linear scans across
 * interleaved copies, claims, resolves, range invalidations, abandonments,
 * and multi-queue timeline retirements. */
static void
test_shadow_index_equivalence(void)
{
   enum { POOL_SIZE = 64 * 1024, CMDS = 6 };
   uint32_t seed = 0x7135a9c3;

   for (unsigned round = 0; round < 20; ++round) {
      struct fixture *f = fixture_create(2, POOL_SIZE);
      struct hk_device_memory *src_mem = &f->mem[0];
      struct hk_device_memory *dst_mem = &f->mem[1];
      uint8_t *src_bytes = calloc(1, POOL_SIZE);
      CHECK(src_bytes);
      for (unsigned i = 0; i < POOL_SIZE; ++i)
         src_bytes[i] = (uint8_t)((round * 37 + i * 13) & 0xff);
      /* Uploads that keep their slot longer, and large ones to salvage from. */
      static const float quad[4][3] = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {1, 1, 0}};
      for (unsigned i = 0; i < POOL_SIZE; i += 256)
         memcpy(src_bytes + i, quad, sizeof(quad));
      src_mem->copy_map = src_bytes;
      src_mem->cover_size = POOL_SIZE;
      src_mem->cover_mapped = true;
      src_mem->cover_bda = false;
      dst_mem->cover_size = POOL_SIZE;
      dst_mem->cover_private = (round % 3) != 0;
      dst_mem->cover_bda = false;
      dst_mem->cover_notes = (round & 1) != 0;

      struct hk_buffer src = {
         .vk.base.device = &f->dev.vk,
         .vk.size = POOL_SIZE,
         .va_bind_mem = src_mem,
         .va_bind_tracked = true,
         .vk.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
      };
      struct hk_buffer dst = {
         .vk.base.device = &f->dev.vk,
         .vk.size = POOL_SIZE,
         .va_bind_mem = dst_mem,
         .va_bind_tracked = true,
         .vk.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
                     VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                     ((round % 2) ? VK_BUFFER_USAGE_TRANSFER_SRC_BIT : 0),
      };

      struct hk_queue queues[2] = {0};
      for (unsigned q = 0; q < 2; ++q)
         queues[q].drm.id = UINT32_MAX;
      uint64_t next_pt[2] = {1, 1};

      struct hk_cmd_pool pool = {0};
      pool.vk.base.device = &f->dev.vk;
      struct hk_cmd_buffer *cmds[CMDS];
      for (unsigned c = 0; c < CMDS; ++c) {
         cmds[c] = calloc(1, sizeof(*cmds[c]));
         CHECK(cmds[c]);
         cmds[c]->vk.base.device = &f->dev.vk;
         cmds[c]->vk.pool = &pool.vk;
         cmds[c]->vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
         cmds[c]->cover_copies = UTIL_DYNARRAY_INIT;
      }

      for (unsigned step = 0; step < 300; ++step) {
         const unsigned op = rnd(&seed) % 100;
         if (op < 55) {
            /* Reserve copy or marker. */
            const unsigned c = rnd(&seed) % CMDS;
            const bool large = dst_mem->cover_private && (rnd(&seed) % 5 == 0);
            const bool is_quad = !large && rnd(&seed) % 4 == 0;
            const uint64_t sz = large     ? (512 + (rnd(&seed) % 8) * 512)
                                : is_quad ? sizeof(quad)
                                          : (16 + (rnd(&seed) % 15) * 16);
            const unsigned align = is_quad ? 256 : 16;
            const uint64_t off = (rnd(&seed) % ((POOL_SIZE - sz) / align)) * align;
            const VkBufferCopy2 r = {.srcOffset = off, .dstOffset = off, .size = sz};
            const bool marker = (dst.vk.usage & VK_BUFFER_USAGE_TRANSFER_SRC_BIT) &&
                                (rnd(&seed) % 6 == 0);
            (void)hk_cover_reserve_copy(cmds[c], marker ? NULL : &src, &dst, &r, NULL,
                                         HK_COVER_RETIRE_UNKNOWN);
         } else if (op < 72) {
            /* Submit a CB on queue 0 or 1. */
            const unsigned c = rnd(&seed) % CMDS;
            const unsigned q = rnd(&seed) % 2;
            struct hk_cover_shadow *pending = NULL, *claimed = NULL;
            hk_cover_prepare_copies(cmds[c], 0, rnd(&seed) % 8 != 0, &pending,
                                    &claimed, &queues[q]);
            check_shadow_invariants(dst_mem);
            hk_cover_finish_copies(pending, claimed, rnd(&seed) % 8 != 0,
                                   next_pt[q]++);
         } else if (op < 82) {
            /* Abandon / reset a CB. */
            const unsigned c = rnd(&seed) % CMDS;
            hk_cover_clear_cmd_copies(cmds[c]);
         } else if (op < 90) {
            /* Advance a queue timeline. */
            const unsigned q = rnd(&seed) % 2;
            const uint64_t cur = p_atomic_read_u64(&queues[q].drm.signalled_value);
            if (cur + 1 < next_pt[q]) {
               const uint64_t adv = cur + 1 + (rnd(&seed) % (next_pt[q] - cur - 1));
               p_atomic_set(&queues[q].drm.signalled_value, adv);
            }
         } else if (op < 96) {
            /* Resolve a random range and compare indexed vs linear walk. */
            const uint64_t sz = 16 + (rnd(&seed) % 8) * 16;
            const uint64_t off = (rnd(&seed) % ((POOL_SIZE - sz) / 16)) * 16;
            struct hk_cover_input in = {dst_mem, off, sz};
            struct hk_cover_order order = {.queue = &queues[0]};
            uint32_t avail = 0;
            struct hk_cover_shadow *sh = NULL;
            const char *miss = NULL;
            const uint8_t *ptr = hk_cover_resolve_ref(in, &avail, order, &miss,
                                                      false, &sh);

            /* Reference linear scan under the same lock. */
            const uint8_t *ref_ptr = NULL;
            uint32_t ref_avail = sz;
            simple_mtx_lock(&dst_mem->shader_reach.lock);
            for (struct hk_cover_shadow *s = dst_mem->cover_shadows; s; s = s->next) {
               if (off >= s->offset + s->size || s->offset >= off + sz)
                  continue;
               uint64_t d = off - s->offset;
               if (d < s->size && !s->invalid && hk_cover_visible(s, order)) {
                  ref_avail = MIN2(sz, s->size - d);
                  ref_ptr = s->data + d;
                  break;
               }
            }
            simple_mtx_unlock(&dst_mem->shader_reach.lock);
            if (dst_mem->cover_private) {
               CHECK(ptr == ref_ptr);
               if (ptr)
                  CHECK(avail == ref_avail);
            }
            if (sh)
               hk_cover_shadow_unref(sh);
         } else {
            /* Range invalidation via hk_cover_note_range. */
            const uint64_t sz = 32 + (rnd(&seed) % 16) * 32;
            const uint64_t off = (rnd(&seed) % ((POOL_SIZE - sz) / 16)) * 16;
            hk_cover_note_range(dst_mem, off, sz, HK_COVER_WRITE_COPY);
         }
         check_shadow_invariants(dst_mem);
      }

      for (unsigned c = 0; c < CMDS; ++c) {
         hk_cover_clear_cmd_copies(cmds[c]);
         util_dynarray_fini(&cmds[c]->cover_copies);
         free(cmds[c]);
      }
      while (dst_mem->cover_shadows) {
         struct hk_cover_shadow *s = dst_mem->cover_shadows;
         dst_mem->cover_shadows = s->next;
         hk_cover_shadow_unref(s);
      }
      CHECK(!f->dev.cover_shadow_bytes);
      free(src_bytes);
      fixture_destroy(f);
   }
}

static void
bench_shadows(void)
{
   static const unsigned counts[] = {64, 256, 960, 3840};
   enum { POOL_SIZE = 4 * 1024 * 1024, ITERS = 4000 };

   for (unsigned mode = 0; mode < 2; ++mode) {
      const bool all_invalid = mode == 1;
      for (unsigned ci = 0; ci < ARRAY_SIZE(counts); ++ci) {
         const unsigned n = counts[ci];
         struct fixture *f = fixture_create(2, POOL_SIZE);
         struct hk_device_memory *src_mem = &f->mem[0];
         struct hk_device_memory *dst_mem = &f->mem[1];
         uint8_t *src_bytes = calloc(1, POOL_SIZE);
         CHECK(src_bytes);
         src_mem->copy_map = src_bytes;
         src_mem->cover_size = POOL_SIZE;
         src_mem->cover_mapped = true;
         src_mem->cover_bda = false;
         dst_mem->cover_size = POOL_SIZE;
         dst_mem->cover_private = true;
         dst_mem->cover_bda = false;

         struct hk_buffer src = {
            .vk.base.device = &f->dev.vk,
            .vk.size = POOL_SIZE,
            .va_bind_mem = src_mem,
            .va_bind_tracked = true,
            .vk.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
         };
         struct hk_buffer dst = {
            .vk.base.device = &f->dev.vk,
            .vk.size = POOL_SIZE,
            .va_bind_mem = dst_mem,
            .va_bind_tracked = true,
            .vk.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
                        VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
         };
         struct hk_queue q = {0};
         q.drm.id = UINT32_MAX;
         struct hk_cmd_pool pool = {0};
         pool.vk.base.device = &f->dev.vk;
         struct hk_cmd_buffer *setup = calloc(1, sizeof(*setup));
         struct hk_cmd_buffer *probe = calloc(1, sizeof(*probe));
         CHECK(setup && probe);
         setup->vk.base.device = probe->vk.base.device = &f->dev.vk;
         setup->vk.pool = probe->vk.pool = &pool.vk;
         setup->vk.level = probe->vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
         setup->cover_copies = UTIL_DYNARRAY_INIT;
         probe->cover_copies = UTIL_DYNARRAY_INIT;

         for (unsigned i = 0; i < n; ++i) {
            const VkBufferCopy2 r = {
               .srcOffset = (uint64_t)i * 256,
               .dstOffset = (uint64_t)i * 256,
               .size = 64,
            };
            CHECK(!hk_cover_reserve_copy(setup, &src, &dst, &r, NULL,
                                         HK_COVER_RETIRE_UNKNOWN));
         }
         struct hk_cover_shadow *pending = NULL, *claimed = NULL;
         hk_cover_prepare_copies(setup, 0, true, &pending, &claimed, &q);
         hk_cover_finish_copies(pending, claimed, true, 10);
         if (all_invalid) {
            for (unsigned i = 0; i < n; ++i)
               hk_cover_note_range(dst_mem, (uint64_t)i * 256, 32,
                                   HK_COVER_WRITE_COPY);
         }

         /* Measure hk_cover_reserve_copy() at a disjoint offset (overlap miss
          * vs clean reserve + immediate abandon). */
         const VkBufferCopy2 probe_r = {
            .srcOffset = (uint64_t)n * 256 + 1024,
            .dstOffset = (uint64_t)n * 256 + 1024,
            .size = 64,
         };
         /* Warm one call so fast-skip is primed in invalid mode. */
         CHECK(!hk_cover_reserve_copy(probe, &src, &dst, &probe_r, NULL,
                                         HK_COVER_RETIRE_UNKNOWN));
         hk_cover_clear_cmd_copies(probe);

         struct timespec t0, t1;
         clock_gettime(CLOCK_MONOTONIC, &t0);
         for (unsigned it = 0; it < ITERS; ++it) {
            CHECK(!hk_cover_reserve_copy(probe, &src, &dst, &probe_r, NULL,
                                         HK_COVER_RETIRE_UNKNOWN));
            hk_cover_clear_cmd_copies(probe);
         }
         clock_gettime(CLOCK_MONOTONIC, &t1);
         const double ns = ((t1.tv_sec - t0.tv_sec) * 1e9 +
                            (t1.tv_nsec - t0.tv_nsec)) / ITERS;
         printf("cover_reserve_copy (%s, n=%u): %.3f us/copy\n",
                all_invalid ? "all-invalid" : "all-valid", n, ns / 1000.0);

         hk_cover_clear_cmd_copies(setup);
         util_dynarray_fini(&setup->cover_copies);
         util_dynarray_fini(&probe->cover_copies);
         free(setup);
         free(probe);
         while (dst_mem->cover_shadows) {
            struct hk_cover_shadow *s = dst_mem->cover_shadows;
            dst_mem->cover_shadows = s->next;
            hk_cover_shadow_unref(s);
         }
         free(src_bytes);
         fixture_destroy(f);
      }
   }
}

struct worker {
   struct fixture *f;
   unsigned index, count, rounds;
   void (*op)(struct worker *w, unsigned i);
   pthread_barrier_t *start;
   VkDescriptorSet set;
   const VkBuffer *buffers;
   double cpu_ns, begin_ns, end_ns;
};

static double
now_ns(clockid_t clock)
{
   struct timespec ts;
   clock_gettime(clock, &ts);
   return ts.tv_sec * 1e9 + ts.tv_nsec;
}

static void *
worker_main(void *data)
{
   struct worker *w = data;
   pthread_barrier_wait(w->start);
   w->begin_ns = now_ns(CLOCK_MONOTONIC);
   const double t0 = now_ns(CLOCK_THREAD_CPUTIME_ID);
   for (unsigned i = 0; i < w->rounds; ++i)
      w->op(w, i);
   w->cpu_ns = now_ns(CLOCK_THREAD_CPUTIME_ID) - t0;
   w->end_ns = now_ns(CLOCK_MONOTONIC);
   return NULL;
}

/* Returns the time from the first start of a worker to the last end. */
static double
run_workers(struct worker *workers, unsigned count)
{
   pthread_t threads[16];
   pthread_barrier_t start;
   CHECK(count <= ARRAY_SIZE(threads));
   pthread_barrier_init(&start, NULL, count + 1);
   for (unsigned t = 0; t < count; ++t) {
      workers[t].index = t;
      workers[t].count = count;
      workers[t].start = &start;
      CHECK(!pthread_create(&threads[t], NULL, worker_main, &workers[t]));
   }
   pthread_barrier_wait(&start);
   double begin = INFINITY, end = 0;
   for (unsigned t = 0; t < count; ++t) {
      pthread_join(threads[t], NULL);
      begin = MIN2(begin, workers[t].begin_ns);
      end = MAX2(end, workers[t].end_ns);
   }
   pthread_barrier_destroy(&start);
   return end - begin;
}

/* vkGetDescriptorEXT() for storage buffers all over the heap. */
static void
op_get_descriptor(struct worker *w, unsigned i)
{
   uint8_t out[64];
   const unsigned n = i * 37 + w->index * 101;
   const VkDescriptorAddressInfoEXT address = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT,
      .address = VA_BASE + (n % w->f->count) * VA_STEP + (n % 61) * 65536,
      .range = 4096,
   };
   const VkDescriptorGetInfoEXT info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT,
      .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .data.pStorageBuffer = &address,
   };
   hk_GetDescriptorEXT(hk_device_to_handle(&w->f->dev), &info, 32, out);
   __asm__ volatile("" : : "r"(out) : "memory");
}

/* vkUpdateDescriptorSets() for whole storage buffers in one allocation. */
#define BENCH_BUFFERS     16
#define BENCH_BUFFER_SIZE 65536
static void
op_update_set(struct worker *w, unsigned i)
{
   const VkDescriptorBufferInfo buffer = {
      .buffer = w->buffers[(i + w->index) % BENCH_BUFFERS],
      .range = VK_WHOLE_SIZE,
   };
   const VkWriteDescriptorSet write = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = w->set,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .pBufferInfo = &buffer,
   };
   hk_UpdateDescriptorSets(hk_device_to_handle(&w->f->dev), 1, &write, 0, NULL);
}

static int
compare_double(const void *a, const void *b)
{
   const double x = *(const double *)a, y = *(const double *)b;
   return (x > y) - (x < y);
}

static void
bench_op(const char *name, struct fixture *f,
         void (*op)(struct worker *w, unsigned i), const VkDescriptorSet *sets,
         const VkBuffer *buffers, unsigned threads)
{
   enum { SAMPLES = 15 };
   double cpu[SAMPLES], wall[SAMPLES];
   const unsigned rounds = 40000;
   for (unsigned s = 0; s < SAMPLES; ++s) {
      struct worker workers[16] = {0};
      for (unsigned t = 0; t < threads; ++t) {
         workers[t] = (struct worker){
            .f = f,
            .rounds = rounds,
            .op = op,
            .buffers = buffers,
            .set = sets ? sets[t] : VK_NULL_HANDLE,
         };
      }
      wall[s] = run_workers(workers, threads) / rounds;
      cpu[s] = 0;
      for (unsigned t = 0; t < threads; ++t)
         cpu[s] += workers[t].cpu_ns / rounds / threads;
   }
   qsort(cpu, SAMPLES, sizeof(*cpu), compare_double);
   qsort(wall, SAMPLES, sizeof(*wall), compare_double);
   printf(
      "%-38s threads=%u cpu_ns=%.1f cpu_min=%.1f wall_ns=%.1f wall_min=%.1f\n",
      name, threads, cpu[SAMPLES / 2], cpu[0], wall[SAMPLES / 2], wall[0]);
}

static void
bench(void)
{
   struct fixture *f = fixture_create(512, MEM_SIZE);
   static const unsigned threads[] = {1, 4, 8};

   struct hk_descriptor_set_layout *layout =
      calloc(1, sizeof(*layout) + sizeof(layout->binding[0]));
   struct hk_descriptor_set *sets = calloc(16, sizeof(*sets));
   uint64_t (*records)[16] = aligned_alloc(128, 16 * sizeof(*records));
   VkDescriptorSet handles[16];
   struct hk_buffer *buffers = calloc(BENCH_BUFFERS, sizeof(*buffers));
   VkBuffer buffer_handles[BENCH_BUFFERS];
   CHECK(layout && sets && records && buffers);
   layout->binding_count = 1;
   layout->binding[0].type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
   layout->binding[0].array_size = 1;
   layout->binding[0].stride = sizeof(struct hk_storage_buffer_address);
   for (unsigned t = 0; t < 16; ++t) {
      sets[t].base.type = VK_OBJECT_TYPE_DESCRIPTOR_SET;
      sets[t].layout = layout;
      sets[t].mapped_ptr = (void *)records[t];
      sets[t].size = sizeof(records[t]);
      handles[t] = hk_descriptor_set_to_handle(&sets[t]);
   }
   for (unsigned b = 0; b < BENCH_BUFFERS; ++b) {
      const uint64_t offset = b * 2 * BENCH_BUFFER_SIZE;
      buffers[b].vk.base.type = VK_OBJECT_TYPE_BUFFER;
      buffers[b].vk.base.device = &f->dev.vk;
      buffers[b].vk.size = BENCH_BUFFER_SIZE;
      buffers[b].vk.device_address = f->va[0].addr + offset;
      buffers[b].va_bind_mem = &f->mem[0];
      buffers[b].va_bind_lo = offset;
      buffer_handles[b] = hk_buffer_to_handle(&buffers[b]);
   }

   for (unsigned i = 0; i < ARRAY_SIZE(threads); ++i) {
      for (unsigned physical = 0; physical < 2; ++physical) {
         f->dev.cover_physical_writes = physical;
         bench_op(
            physical ? "GetDescriptorEXT, physical writes" : "GetDescriptorEXT",
            f, op_get_descriptor, NULL, NULL, threads[i]);
         bench_op(physical ? "UpdateDescriptorSets, physical writes"
                           : "UpdateDescriptorSets",
                  f, op_update_set, handles, buffer_handles, threads[i]);
      }
   }

   free(buffers);
   free(records);
   free(sets);
   free(layout);
   fixture_destroy(f);
}

/* Verify hk_cover_range_fast_skip() seqlock snapshot:
 *  - skips without taking shader_reach.lock when range is covered, cover_notes
 *    is off, and cause is not USAGE/IMAGE — even when disjoint shadows are
 *    linked (Shadow-Write Disjointness invariant);
 *  - never skips when cover_notes is set, for USAGE/IMAGE causes, or outside
 *    the cached snapshots. */
static void
test_fast_skip_seqlock(void)
{
   struct fixture *f = fixture_create(1, MEM_SIZE);
   struct hk_device_memory *mem = &f->mem[0];
   mem->cover_bda = false;
   mem->cover_notes = false;

   CHECK(!hk_cover_range_fast_skip(mem, 1024, 256, HK_COVER_WRITE_STORAGE));
   hk_cover_note_range(mem, 1024, 512, HK_COVER_WRITE_STORAGE);
   CHECK(hk_cover_range_fast_skip(mem, 1024, 256, HK_COVER_WRITE_STORAGE));
   CHECK(hk_cover_range_fast_skip(mem, 1280, 256, HK_COVER_WRITE_COPY));
   CHECK(!hk_cover_range_fast_skip(mem, 1024, 600, HK_COVER_WRITE_STORAGE));
   CHECK(!hk_cover_range_fast_skip(mem, 512, 256, HK_COVER_WRITE_STORAGE));

   /* Hold shader_reach.lock to prove fast-skip does not lock. */
   simple_mtx_lock(&mem->shader_reach.lock);
   CHECK(hk_cover_range_fast_skip(mem, 1024, 256, HK_COVER_WRITE_STORAGE));
   simple_mtx_unlock(&mem->shader_reach.lock);

   /* USAGE and IMAGE causes must bypass fast-skip. */
   CHECK(!hk_cover_range_fast_skip(mem, 1024, 256, HK_COVER_WRITE_USAGE));
   CHECK(!hk_cover_range_fast_skip(mem, 1024, 256, HK_COVER_WRITE_IMAGE));

   /* cover_notes enabled must bypass fast-skip so per-cause notes are recorded. */
   mem->cover_notes = true;
   CHECK(!hk_cover_range_fast_skip(mem, 1024, 256, HK_COVER_WRITE_STORAGE));
   mem->cover_notes = false;
   CHECK(hk_cover_range_fast_skip(mem, 1024, 256, HK_COVER_WRITE_STORAGE));

   /* A disjoint linked shadow (Shadow-Write Disjointness) must NOT disable
    * fast-skip for already-written ranges, while writing to the shadow's own
    * uncovered range still takes shader_reach.lock and invalidates it. */
   struct hk_cover_shadow sh = {.offset = 4096, .size = 256, .refs = 2};
   simple_mtx_lock(&mem->shader_reach.lock);
   hk_cover_shadow_link_locked(mem, &sh);
   simple_mtx_unlock(&mem->shader_reach.lock);
   CHECK(mem->cover_has_shadows);
   CHECK(hk_cover_range_fast_skip(mem, 1024, 256, HK_COVER_WRITE_STORAGE));
   CHECK(!hk_cover_range_fast_skip(mem, 4096, 256, HK_COVER_WRITE_STORAGE));
   hk_cover_note_range(mem, 4096, 256, HK_COVER_WRITE_STORAGE);
   CHECK(sh.invalid);
   simple_mtx_lock(&mem->shader_reach.lock);
   hk_cover_shadow_unlink_locked(mem, &sh);
   simple_mtx_unlock(&mem->shader_reach.lock);
   CHECK(hk_cover_range_fast_skip(mem, 1024, 256, HK_COVER_WRITE_STORAGE));

   /* Coalescing an adjacent range expands the fast-skip snapshot. */
   hk_cover_note_range(mem, 1536, 512, HK_COVER_WRITE_STORAGE);
   CHECK(hk_cover_range_fast_skip(mem, 1024, 1024, HK_COVER_WRITE_STORAGE));

   fixture_destroy(f);
}

/* Unit test 1: 4-slot seqlock cache + lockless hk_cover_range_miss() on a
 * cover_private slab holding pinned static quad shadows (cover_has_shadows). */
static void
test_fast_skip_4slot_and_pinned_shadows(void)
{
   struct fixture *f = fixture_create(2, MEM_SIZE);
   struct hk_device_memory *mem = &f->mem[0];
   struct hk_device_memory *clean_mem = &f->mem[1];
   mem->cover_bda = false;
   mem->cover_private = true;
   clean_mem->cover_bda = false;

   /* Lockless hk_cover_range_miss() on an unwritten slab (cover_writes_gen == 0)
    * must return NULL without acquiring shader_reach.lock. */
   simple_mtx_lock(&clean_mem->shader_reach.lock);
   CHECK(!hk_cover_range_miss(clean_mem, 0, 4096));
   simple_mtx_unlock(&clean_mem->shader_reach.lock);

   /* Pin 64 disjoint static quad shadows on mem so cover_has_shadows == true. */
   struct hk_cover_shadow pinned[64] = {0};
   simple_mtx_lock(&mem->shader_reach.lock);
   for (unsigned i = 0; i < ARRAY_SIZE(pinned); ++i) {
      pinned[i].dev = &f->dev;
      pinned[i].offset = (uint64_t)i * 256u;
      pinned[i].size = 48;
      pinned[i].refs = 2;
      pinned[i].claimed = true;
      pinned[i].ready = true;
      pinned[i].finished = true;
      pinned[i].quad_candidate = true;
      hk_cover_shadow_link_locked(mem, &pinned[i]);
   }
   simple_mtx_unlock(&mem->shader_reach.lock);
   CHECK(mem->cover_has_shadows);

   /* Populate 4 disjoint dynamic buffer ranges well above the pinned quads. */
   const uint64_t offs[4] = {0x10000, 0x20000, 0x30000, 0x40000};
   hk_cover_note_range(mem, offs[0], 4096, HK_COVER_WRITE_STORAGE);
   hk_cover_note_range(mem, offs[1], 4096, HK_COVER_WRITE_COPY);
   hk_cover_note_range(mem, offs[2], 4096, HK_COVER_WRITE_USAGE);
   hk_cover_note_range(mem, offs[3], 4096, HK_COVER_WRITE_IMAGE);

   struct hk_buffer bufs[4] = {0};
   for (unsigned i = 0; i < 4; ++i) {
      bufs[i].vk.base.device = &f->dev.vk;
      bufs[i].vk.size = 4096;
      bufs[i].va_bind_mem = mem;
      bufs[i].va_bind_lo = offs[i];
      bufs[i].va_bind_tracked = true;
   }

   /* Hold shader_reach.lock: alternating writes & miss checks across all 4
    * cached slots must complete locklessly without deadlocking. */
   simple_mtx_lock(&mem->shader_reach.lock);
   for (unsigned r = 0; r < 8; ++r) {
      const unsigned k = r & 3u;
      CHECK(hk_cover_range_fast_skip(mem, offs[k], 4096, HK_COVER_WRITE_STORAGE));
      hk_cover_note_range(mem, offs[k] + 64, 256, HK_COVER_WRITE_COPY);
      hk_cover_buffer_write_range(&bufs[k], 0, 4096, HK_COVER_WRITE_STORAGE);
      const char *miss = hk_cover_range_miss(mem, offs[k], 256);
      CHECK(miss != NULL);
      if (k == 2)
         CHECK(!strcmp(miss, "usage"));
      else if (k == 3)
         CHECK(!strcmp(miss, "image_alias"));
      else
         CHECK(!strcmp(miss, "gpu_written"));
   }
   simple_mtx_unlock(&mem->shader_reach.lock);

   /* A 5th disjoint range evicts one cache slot via round-robin while
    * preserving exact miss answers for all 5 ranges. */
   const uint64_t off5 = 0x50000;
   hk_cover_note_range(mem, off5, 4096, HK_COVER_WRITE_COPY);
   CHECK(hk_cover_range_fast_skip(mem, off5, 4096, HK_COVER_WRITE_COPY));
   for (unsigned i = 0; i < 4; ++i) {
      const char *miss = hk_cover_range_miss(mem, offs[i], 256);
      CHECK(miss != NULL);
      if (i == 2)
         CHECK(!strcmp(miss, "usage"));
      else if (i == 3)
         CHECK(!strcmp(miss, "image_alias"));
      else
         CHECK(!strcmp(miss, "gpu_written"));
   }

   /* Bridging two cached ranges collapses overlapping slots cleanly. */
   hk_cover_note_range(mem, offs[0] + 4096, offs[1] - (offs[0] + 4096),
                       HK_COVER_WRITE_COPY);
   CHECK(hk_cover_range_fast_skip(mem, offs[0], offs[1] + 4096 - offs[0],
                                  HK_COVER_WRITE_STORAGE));

   /* Cleanly unlink pinned shadows. */
   simple_mtx_lock(&mem->shader_reach.lock);
   for (unsigned i = 0; i < ARRAY_SIZE(pinned); ++i)
      hk_cover_shadow_unlink_locked(mem, &pinned[i]);
   simple_mtx_unlock(&mem->shader_reach.lock);
   CHECK(!mem->cover_has_shadows);
   fixture_destroy(f);
}

struct toctou_race_args {
   struct fixture *f;
   struct hk_device_memory *dst_mem;
   struct hk_buffer *src, *dst;
   pthread_barrier_t *start;
   unsigned iters;
};

static void *
toctou_writer_thread(void *data)
{
   struct toctou_race_args *a = data;
   pthread_barrier_wait(a->start);
   for (unsigned i = 0; i < a->iters; ++i) {
      const uint64_t off = (uint64_t)(i % 256u) * 64u;
      hk_cover_note_range(a->dst_mem, off, 64, HK_COVER_WRITE_STORAGE);
   }
   return NULL;
}

/* Unit test 2: Shadow-Write Disjointness & closed hk_cover_reserve_copy()
 * TOCTOU window (single-threaded + concurrent writer/reserver stress). */
static void
test_shadow_write_disjointness_toctou(void)
{
   enum { POOL_SIZE = 64 * 1024 };
   struct fixture *f = fixture_create(2, POOL_SIZE);
   struct hk_device_memory *src_mem = &f->mem[0];
   struct hk_device_memory *dst_mem = &f->mem[1];
   uint8_t *src_bytes = calloc(1, POOL_SIZE);
   CHECK(src_bytes);
   src_mem->copy_map = src_bytes;
   src_mem->cover_size = POOL_SIZE;
   src_mem->cover_mapped = true;
   src_mem->cover_bda = false;
   dst_mem->cover_size = POOL_SIZE;
   dst_mem->cover_private = true;
   dst_mem->cover_bda = false;

   struct hk_buffer src = {
      .vk.base.device = &f->dev.vk,
      .vk.size = POOL_SIZE,
      .va_bind_mem = src_mem,
      .va_bind_tracked = true,
      .vk.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
   };
   struct hk_buffer dst = {
      .vk.base.device = &f->dev.vk,
      .vk.size = POOL_SIZE,
      .va_bind_mem = dst_mem,
      .va_bind_tracked = true,
      .vk.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
                  VK_BUFFER_USAGE_TRANSFER_DST_BIT,
   };
   struct hk_cmd_pool pool = {0};
   pool.vk.base.device = &f->dev.vk;
   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   CHECK(cmd);
   cmd->vk.base.device = &f->dev.vk;
   cmd->vk.pool = &pool.vk;
   cmd->vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
   cmd->cover_copies = UTIL_DYNARRAY_INIT;

   /* Single-threaded: already-written destination range must be rejected. */
   hk_cover_note_range(dst_mem, 4096, 64, HK_COVER_WRITE_STORAGE);
   const VkBufferCopy2 r_hit = {.srcOffset = 0, .dstOffset = 4096, .size = 64};
   const char *why = hk_cover_reserve_copy(cmd, &src, &dst, &r_hit, NULL,
                                           HK_COVER_RETIRE_UNKNOWN);
   CHECK(why && !strcmp(why, "dst_written"));
   dst_mem->cover_notes = true;
   hk_cover_note_range(dst_mem, 8192, 64, HK_COVER_WRITE_STORAGE);
   const VkBufferCopy2 r_note = {.srcOffset = 0, .dstOffset = 8192, .size = 64};
   why = hk_cover_reserve_copy(cmd, &src, &dst, &r_note, NULL,
                               HK_COVER_RETIRE_UNKNOWN);
   CHECK(why && !strcmp(why, "dst_storage"));
   dst_mem->cover_notes = false;

   /* Concurrent stress: writer marks [i*64, +64) written while reserver
    * attempts hk_cover_reserve_copy() across the exact same offsets. */
   pthread_barrier_t start;
   pthread_barrier_init(&start, NULL, 2);
   struct toctou_race_args args = {
      .f = f,
      .dst_mem = dst_mem,
      .src = &src,
      .dst = &dst,
      .start = &start,
      .iters = 1024,
   };
   pthread_t th;
   CHECK(!pthread_create(&th, NULL, toctou_writer_thread, &args));
   pthread_barrier_wait(&start);
   for (unsigned i = 0; i < args.iters; ++i) {
      const uint64_t off = (uint64_t)(i % 256u) * 64u;
      const VkBufferCopy2 r = {.srcOffset = off, .dstOffset = off, .size = 64};
      (void)hk_cover_reserve_copy(cmd, &src, &dst, &r, NULL,
                                  HK_COVER_RETIRE_UNKNOWN);
      if ((i & 31u) == 31u)
         hk_cover_clear_cmd_copies(cmd);
   }
   pthread_join(th, NULL);
   pthread_barrier_destroy(&start);

   /* Assert Shadow-Write Disjointness: no valid (!invalid) shadow may overlap
    * any range in cover_writes. */
   simple_mtx_lock(&dst_mem->shader_reach.lock);
   for (struct hk_cover_shadow *s = dst_mem->cover_shadows; s; s = s->next) {
      if (!s->invalid)
         CHECK(!hk_cover_range_miss_locked(dst_mem, s->offset, s->size));
   }
   simple_mtx_unlock(&dst_mem->shader_reach.lock);

   hk_cover_clear_cmd_copies(cmd);
   util_dynarray_fini(&cmd->cover_copies);
   free(cmd);
   while (dst_mem->cover_shadows) {
      struct hk_cover_shadow *s = dst_mem->cover_shadows;
      dst_mem->cover_shadows = s->next;
      hk_cover_shadow_unref(s);
   }
   CHECK(!f->dev.cover_shadow_bytes);
   free(src_bytes);
   fixture_destroy(f);
}

static struct hk_cover_shadow *
alloc_test_shadow(struct hk_device *dev, struct hk_queue *writer,
                  uint64_t offset, uint32_t size, uint64_t point, bool marker,
                  bool quad, bool used, uint8_t dst_flags)
{
   const uint32_t payload = marker ? 0 : size;
   struct hk_cover_shadow *s = calloc(1, sizeof(*s) + payload);
   CHECK(s);
   s->dev = dev;
   s->writer = writer;
   s->offset = offset;
   s->size = size;
   s->writer_point = point;
   s->refs = 1;
   s->claimed = true;
   s->ready = !marker;
   s->finished = true;
   s->abandoned = true;
   s->marker = marker;
   s->quad_candidate = quad;
   s->used_by_cover = used;
   s->dst_flags = dst_flags;
   p_atomic_add(&dev->cover_shadow_bytes, (int)hk_cover_shadow_charge(s));
   return s;
}

/* Unit test 3: Eviction priority order (marker -> nonquad -> tiny_vb -> quad
 * -> used, LRU tail-first) + multi-queue hk_cover_retired_memo short-circuiting
 * in hk_cover_evictable_charge_locked() and hk_cover_evict_one_ex_locked(). */
static void
test_evict_lru_priority_and_retired_memo(void)
{
   struct fixture *f = fixture_create(1, MEM_SIZE);
   struct hk_device_memory *mem = &f->mem[0];
   mem->cover_private = true;
   mem->cover_bda = false;

   struct hk_queue q[2] = {0};
   q[0].drm.id = UINT32_MAX;
   q[1].drm.id = UINT32_MAX;
   p_atomic_set(&q[0].drm.signalled_value, 10);
   p_atomic_set(&q[1].drm.signalled_value, 10);

   /* Link shadows (older first -> tail of cover_shadows is LRU):
    *   - unretired on q[0] (point 20) & q[1] (point 20)
    *   - retired across all 5 priority classes with distinct offsets. */
   struct hk_cover_shadow *s_unret0 =
      alloc_test_shadow(&f->dev, &q[0], 0x1000, 128, 20, false, false, false, 0);
   struct hk_cover_shadow *s_unret1 =
      alloc_test_shadow(&f->dev, &q[1], 0x2000, 128, 20, false, false, false, 0);
   struct hk_cover_shadow *s_used =
      alloc_test_shadow(&f->dev, &q[0], 0x3000, 128, 5, false, false, true,
                        HK_COVER_DST_VB);
   struct hk_cover_shadow *s_quad =
      alloc_test_shadow(&f->dev, &q[1], 0x4000, 48, 5, false, true, false,
                        HK_COVER_DST_VB);
   struct hk_cover_shadow *s_tiny =
      alloc_test_shadow(&f->dev, &q[0], 0x5000, 48, 5, false, false, false,
                        HK_COVER_DST_VB);
   struct hk_cover_shadow *s_nonquad_old =
      alloc_test_shadow(&f->dev, &q[1], 0x6000, 128, 5, false, false, false,
                        HK_COVER_DST_VB);
   struct hk_cover_shadow *s_nonquad_new =
      alloc_test_shadow(&f->dev, &q[0], 0x7000, 128, 5, false, false, false,
                        HK_COVER_DST_VB);
   struct hk_cover_shadow *s_marker =
      alloc_test_shadow(&f->dev, &q[1], 0x8000, 64, 5, true, false, false, 0);

   simple_mtx_lock(&mem->shader_reach.lock);
   hk_cover_shadow_link_locked(mem, s_unret0);
   hk_cover_shadow_link_locked(mem, s_unret1);
   hk_cover_shadow_link_locked(mem, s_used);
   hk_cover_shadow_link_locked(mem, s_quad);
   hk_cover_shadow_link_locked(mem, s_tiny);
   hk_cover_shadow_link_locked(mem, s_nonquad_old);
   hk_cover_shadow_link_locked(mem, s_nonquad_new);
   hk_cover_shadow_link_locked(mem, s_marker);

   struct hk_cover_retired_memo memo = {0};
   /* Large-tier charge check must return 0 without walking small shadows. */
   CHECK(hk_cover_evictable_charge_locked(mem, true, false, true, true, true,
                                          &memo) == 0);
   /* Small-tier evictable charge (all classes): excludes s_unret0 and s_unret1,
    * and populates memo entries for both q[0] and q[1] with peeked = true. */
   const uint32_t expected_charge =
      hk_cover_shadow_charge(s_marker) + hk_cover_shadow_charge(s_nonquad_new) +
      hk_cover_shadow_charge(s_nonquad_old) + hk_cover_shadow_charge(s_tiny) +
      hk_cover_shadow_charge(s_quad) + hk_cover_shadow_charge(s_used);
   CHECK(hk_cover_evictable_charge_locked(mem, true, true, true, true, true,
                                          &memo) == expected_charge);
   CHECK(memo.count == 2);
   CHECK(memo.entries[0].peeked && memo.entries[1].peeked);

   /* Verify strict eviction priority order:
    *   1. s_marker (0x8000, payload 0)
    *   2. s_nonquad_old (0x6000, LRU before s_nonquad_new 0x7000)
    *   3. s_nonquad_new (0x7000)
    *   4. s_tiny (0x5000)
    *   5. s_quad (0x4000)
    *   6. s_used (0x3000) */
   const uint64_t expected_offs[6] = {
      0x8000, 0x6000, 0x7000, 0x5000, 0x4000, 0x3000,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(expected_offs); ++i) {
      CHECK(hk_cover_evict_one_ex_locked(mem, true, true, true, true, true,
                                         HK_COVER_RETIRE_BO_BYTES, 0, &memo,
                                         NULL, NULL, NULL));
      CHECK(hk_cover_retired_range_overlaps_locked(mem, expected_offs[i], 1));
   }

   /* Only s_unret0 and s_unret1 remain. Advance signalled_value to 25 while
    * reusing the SAME memo: peeked==true must short-circuit without re-querying
    * hk_queue_timeline_point_retired(), proving memoization is active! */
   p_atomic_set(&q[0].drm.signalled_value, 25);
   p_atomic_set(&q[1].drm.signalled_value, 25);
   CHECK(hk_cover_evictable_charge_locked(mem, true, true, true, true, true,
                                          &memo) == 0);
   CHECK(!hk_cover_evict_one_ex_locked(mem, true, true, true, true, true,
                                       HK_COVER_RETIRE_BO_BYTES, 0, &memo, NULL,
                                       NULL, NULL));

   /* Clearing peeked (or using a fresh memo) immediately observes retirement
    * and evicts both remaining shadows. */
   hk_cover_retired_memo_clear_peeked(&memo);
   CHECK(hk_cover_evict_one_ex_locked(mem, true, true, true, true, true,
                                      HK_COVER_RETIRE_BO_BYTES, 0, &memo, NULL,
                                      NULL, NULL));
   CHECK(hk_cover_evict_one_ex_locked(mem, true, true, true, true, true,
                                      HK_COVER_RETIRE_BO_BYTES, 0, &memo, NULL,
                                      NULL, NULL));
   CHECK(!mem->cover_shadows);
   simple_mtx_unlock(&mem->shader_reach.lock);
   CHECK(!f->dev.cover_shadow_bytes);
   fixture_destroy(f);
}

/* Reference brute-force salvage scan using hk_cover_salvage_viable() for
 * bit-exact differential validation of the rolling NEON/scalar scanner. */
static void
ref_salvage_scan_viable(const struct hk_cover_shadow *s, uint64_t skip_lo,
                        uint64_t skip_hi, struct hk_cover_salvage_buf *out)
{
   out->count = 0;
   static const uint8_t counts[] = {6, 4, 3};
   static const uint8_t strides[] = {12, 16, 20, 24, 28, 32, 8};
   for (uint32_t pos = 0;
        pos + 24 <= s->size && out->count < HK_COVER_SALVAGE_MAX; pos += 4) {
      uint32_t u0, u1, u2 = 0;
      memcpy(&u0, s->data + pos, 4);
      memcpy(&u1, s->data + pos + 4, 4);
      const bool has_u2 = pos + 12 <= s->size;
      if (has_u2)
         memcpy(&u2, s->data + pos + 8, 4);
      if ((u0 | u1 | u2) == 0 && pos + 64 <= s->size) {
         uint64_t acc = 0;
         for (uint32_t z = 8; z < 64; z += 8) {
            uint64_t w;
            memcpy(&w, s->data + pos + z, 8);
            acc |= w;
         }
         if (!acc) {
            pos += 16;
            continue;
         }
      }
      const bool ok0 = hk_cover_f32_quad_prefilter(u0);
      const bool ok1 = hk_cover_f32_quad_prefilter(u1);
      const bool ok2 = has_u2 && hk_cover_f32_quad_prefilter(u2);
      if ((unsigned)ok0 + (unsigned)ok1 + (unsigned)ok2 < 2)
         continue;
      const uint32_t viable = hk_cover_salvage_viable(
         s->data + pos, s->size - pos, strides, ARRAY_SIZE(strides),
         ok0 && ok1, ok0 && ok2, ok1 && ok2);
      if (!viable)
         continue;
      uint32_t matched_span = 0;
      for (unsigned ci = 0; ci < ARRAY_SIZE(counts) && !matched_span; ++ci) {
         const unsigned c = counts[ci];
         for (unsigned si = 0; si < ARRAY_SIZE(strides); ++si) {
            if (!(viable & (1u << si)))
               continue;
            const uint32_t stride = strides[si];
            const uint32_t span = c * stride;
            if (span > HK_COVER_SMALL_COPY_MAX || span > s->size - pos)
               continue;
            const uint64_t abs_lo = s->offset + pos;
            const uint64_t abs_hi = abs_lo + span;
            if (skip_lo < skip_hi && abs_lo < skip_hi && skip_lo < abs_hi)
               continue;
            uint32_t cand_span = span;
            bool hit =
               (ok0 && ok1 &&
                hk_cover_slice_is_f32_quad_axes(s->data + pos, stride, 0, 4, c)) ||
               (stride >= 12 && ok0 && ok2 &&
                hk_cover_slice_is_f32_quad_axes(s->data + pos, stride, 0, 8, c));
            if (!hit && stride >= 12 && ok1 && ok2 &&
                hk_cover_slice_is_f32_quad_axes(s->data + pos, stride, 4, 8, c)) {
               bool const_x = true;
               for (unsigned i = 1; i < c; ++i) {
                  uint32_t ux;
                  memcpy(&ux, s->data + pos + (size_t)i * stride, 4);
                  if (ux != u0) {
                     const_x = false;
                     break;
                  }
               }
               if (const_x) {
                  if (pos + 4 + span <= s->size) {
                     uint32_t tail_z;
                     memcpy(&tail_z, s->data + pos + span, 4);
                     if (tail_z == u0) {
                        if (span + 4 <= HK_COVER_SMALL_COPY_MAX) {
                           cand_span = span + 4;
                           hit = true;
                        }
                     } else {
                        hit = true;
                     }
                  } else {
                     hit = true;
                  }
               }
            }
            if (!hit)
               continue;
            const uint64_t abs_hi_eff = abs_lo + cand_span;
            if (skip_lo < skip_hi && abs_lo < skip_hi && skip_lo < abs_hi_eff)
               continue;
            matched_span = cand_span;
            break;
         }
      }
      if (matched_span) {
         struct hk_cover_salvage_slice *sl = &out->slices[out->count++];
         sl->offset = s->offset + pos;
         sl->size = matched_span;
         memcpy(sl->data, s->data + pos, matched_span);
         pos += matched_span - 4;
      }
   }
}

/* Unit test 4: Bit-exactness of 1-pass 3-word rolling NEON vceqq_f32 vs
 * portable scalar fallback and reference hk_cover_salvage_viable() across
 * -0.0/+0.0, NaN/-NaN, ±Inf, subnormals, unaligned offsets, and all 7 strides. */
static void
test_salvage_rolling_neon_bitexact(void)
{
   static const uint8_t strides[HK_COVER_STRIDE_COUNT] = {
      12, 16, 20, 24, 28, 32, 8,
   };
   /* Edge-case IEEE-754 float bit patterns including -0.0, +0.0, qNaN, -qNaN,
    * sNaN, +Inf, -Inf, subnormals, and prefilter boundaries. */
   static const uint32_t edge_bits[] = {
      0x00000000u, /* +0.0f */
      0x80000000u, /* -0.0f */
      0x3f800000u, /*  1.0f */
      0xbf800000u, /* -1.0f */
      0x7fc00000u, /* +qNaN */
      0xffc00001u, /* -qNaN */
      0x7f800001u, /*  sNaN */
      0x7f800000u, /* +Inf */
      0xff800000u, /* -Inf */
      0x00000001u, /* +min subnormal */
      0x80000001u, /* -min subnormal */
      0x37ffffffu, /* just below prefilter min */
      0x38000000u, /* prefilter min (2^-15) */
      0x47800000u, /* prefilter max (65536.0f) */
      0x47800001u, /* just above prefilter max */
   };
   enum { EDGE_WORDS = 256, EDGE_BYTES = EDGE_WORDS * 4 };
   uint8_t edge_buf[EDGE_BYTES];
   uint32_t seed = 0x51a7c3d9u;
   for (unsigned w = 0; w < EDGE_WORDS; ++w) {
      const uint32_t bits = edge_bits[rnd(&seed) % ARRAY_SIZE(edge_bits)];
      memcpy(edge_buf + w * 4u, &bits, 4);
   }

   /* Verify exact scalar truth table on -0.0/+0.0 and NaN triples directly. */
   uint8_t triple_buf[96] = {0};
   /* Stride 8 (2 words, bit 6): {-0.0f, +0.0f, 1.0f} -> eq_two == 1 */
   const uint32_t neg0 = 0x80000000u, pos0 = 0x00000000u;
   const uint32_t one = 0x3f800000u, qnan = 0x7fc00000u, nqnan = 0xffc00001u;
   memcpy(triple_buf + 0, &neg0, 4);
   memcpy(triple_buf + 8, &pos0, 4);
   memcpy(triple_buf + 16, &one, 4);
   CHECK((hk_cover_word_eq_two_scalar(triple_buf, sizeof(triple_buf), 0) &
          HK_COVER_STRIDE8_BIT) != 0);
   /* {-0.0f, +0.0f, +0.0f} -> all 3 equal -> eq_two == 0 */
   memcpy(triple_buf + 16, &pos0, 4);
   CHECK((hk_cover_word_eq_two_scalar(triple_buf, sizeof(triple_buf), 0) &
          HK_COVER_STRIDE8_BIT) == 0);
   /* {-0.0f, +0.0f, qNaN} -> 1 pair equal -> eq_two == 1 */
   memcpy(triple_buf + 16, &qnan, 4);
   CHECK((hk_cover_word_eq_two_scalar(triple_buf, sizeof(triple_buf), 0) &
          HK_COVER_STRIDE8_BIT) != 0);
   /* {qNaN, -qNaN, +0.0f} -> 0 pairs equal -> eq_two == 0 */
   memcpy(triple_buf + 0, &qnan, 4);
   memcpy(triple_buf + 8, &nqnan, 4);
   memcpy(triple_buf + 16, &pos0, 4);
   CHECK((hk_cover_word_eq_two_scalar(triple_buf, sizeof(triple_buf), 0) &
          HK_COVER_STRIDE8_BIT) == 0);

   /* Compare NEON 4-wide (when compiled with __ARM_NEON) against scalar at
    * every 4-byte offset, and compare rolling viable vs hk_cover_salvage_viable
    * at every offset including tail < 96 B. */
   struct hk_cover_eq_stream stream;
   hk_cover_eq_stream_init(&stream, edge_buf, EDGE_BYTES);
   for (uint32_t pos = 0; pos + 24 <= EDGE_BYTES; pos += 4) {
#if defined(__ARM_NEON)
      if (EDGE_BYTES - pos >= 80u) {
         uint8_t neon_m[4];
         hk_cover_word_eq_two_neon4(edge_buf, pos, neon_m);
         for (unsigned l = 0; l < 4; ++l) {
            const uint8_t sc_m =
               hk_cover_word_eq_two_scalar(edge_buf, EDGE_BYTES, pos + l * 4u);
            CHECK(neon_m[l] == sc_m);
         }
      }
#endif
      bool ok0, ok1, ok2;
      uint8_t m0, m1, m2;
      hk_cover_eq_stream_fetch(&stream, pos, NULL, &ok0, &m0);
      hk_cover_eq_stream_fetch(&stream, pos + 4, NULL, &ok1, &m1);
      hk_cover_eq_stream_fetch(&stream, pos + 8, NULL, &ok2, &m2);
      const uint32_t got_v =
         hk_cover_rolling_viable(ok0, ok1, ok2, m0, m1, m2) &
         hk_cover_avail_stride_mask(EDGE_BYTES - pos);
      const uint32_t ref_v = hk_cover_salvage_viable(
         edge_buf + pos, EDGE_BYTES - pos, strides, HK_COVER_STRIDE_COUNT,
         ok0 && ok1, ok0 && ok2, ok1 && ok2);
      CHECK(got_v == ref_v);
   }

   /* Full-buffer differential fuzz: 4096 B mesh with 64 B zero runs, -0/+0
    * quad, NaN fake quad, YZ padding widening, unaligned +4/+8/+12 offsets,
    * all 7 strides, and skip_lo..skip_hi exclusion. */
   enum { MESH_SIZE = 4096 };
   struct hk_cover_shadow *s = calloc(1, sizeof(*s) + MESH_SIZE);
   CHECK(s);
   s->offset = 0x10000;
   s->size = MESH_SIZE;
   s->ready = true;
   s->dst_flags = HK_COVER_DST_VB;
   for (uint32_t off = 0; off < MESH_SIZE; off += 4) {
      float f = ((float)(rnd(&seed) & 0xfffffu) / 65536.0f) - 8.0f;
      memcpy(s->data + off, &f, 4);
   }
   /* 128 B all-zero run followed by -0.0/+0.0 stride-8 quad at +260 (+4 unaligned). */
   memset(s->data + 128, 0, 128);
   const float q_neg0[4][2] = {
      {-0.0f,  0.0f},
      { 1.0f, -0.0f},
      { 0.0f,  1.0f},
      { 1.0f,  1.0f},
   };
   memcpy(s->data + 260, q_neg0, sizeof(q_neg0));
   /* NaN-poisoned quad at +512: must NOT match. */
   const float q_nan[4][3] = {
      {-1.0f, -1.0f, 0.0f},
      { 1.0f, -1.0f, 0.0f},
      {  NAN,  1.0f, 0.0f},
      { 1.0f,  1.0f, 0.0f},
   };
   memcpy(s->data + 512, q_nan, sizeof(q_nan));
   /* YZ quad with constant-X padding & matching tail_z at +776 (+8 unaligned). */
   const float q_yz_pad[5 * 3] = {
      0.5f, -1.0f, -1.0f,
      0.5f,  1.0f, -1.0f,
      0.5f, -1.0f,  1.0f,
      0.5f,  1.0f,  1.0f,
      0.5f,  0.25f, 0.75f,
   };
   memcpy(s->data + 776, q_yz_pad, sizeof(q_yz_pad));
   /* 6-vertex XZ quad at +1548 (+12 unaligned), stride 20. */
   const float q6_xz[6][5] = {
      {0.0f, 0.1f, 0.0f, 0.0f, 1.0f},
      {1.0f, 0.2f, 0.0f, 1.0f, 1.0f},
      {0.0f, 0.3f, 1.0f, 0.0f, 0.0f},
      {0.0f, 0.4f, 1.0f, 0.0f, 0.0f},
      {1.0f, 0.5f, 0.0f, 1.0f, 1.0f},
      {1.0f, 0.6f, 1.0f, 1.0f, 0.0f},
   };
   memcpy(s->data + 1548, q6_xz, sizeof(q6_xz));
   /* 3-vertex XY triangle at +2560, stride 28 (excluded by skip_lo..skip_hi). */
   const float t3_xy[3][7] = {
      {-1.0f, -1.0f, 0.1f, 0.2f, 0.3f, 0.4f, 0.5f},
      { 3.0f, -1.0f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f},
      {-1.0f,  3.0f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f},
   };
   memcpy(s->data + 2560, t3_xy, sizeof(t3_xy));
   /* 4-vertex XY quad near buffer tail at MESH_SIZE - 96 (stride 24). */
   const float q4_tail[4][6] = {
      {-1.0f, -1.0f, 0.1f, 0.2f, 0.3f, 0.4f},
      { 1.0f, -1.0f, 0.2f, 0.3f, 0.4f, 0.5f},
      {-1.0f,  1.0f, 0.3f, 0.4f, 0.5f, 0.6f},
      { 1.0f,  1.0f, 0.4f, 0.5f, 0.6f, 0.7f},
   };
   memcpy(s->data + MESH_SIZE - 96, q4_tail, sizeof(q4_tail));

   struct hk_cover_salvage_buf got, ref;
   hk_cover_salvage_scan_unlocked(s, s->offset + 2560, s->offset + 2644, &got);
   ref_salvage_scan_viable(s, s->offset + 2560, s->offset + 2644, &ref);
   CHECK(got.count == ref.count && got.count >= 4);
   for (unsigned i = 0; i < ref.count; ++i) {
      CHECK(got.slices[i].offset == ref.slices[i].offset);
      CHECK(got.slices[i].size == ref.slices[i].size);
      CHECK(!memcmp(got.slices[i].data, ref.slices[i].data, ref.slices[i].size));
   }
   free(s);
}

/* Unit test 5: Unlocked salvage scanning (off shader_reach.lock and
 * image_va_binds_lock) + commit-time re-validation against concurrent
 * cover_writes and live shadows + global eviction pin cleanup. */
static void
test_salvage_unlocked_and_commit_revalidation(void)
{
   enum { BIG_SIZE = 16384 };
   struct fixture *f = fixture_create(1, MEM_SIZE);
   struct hk_device_memory *mem = &f->mem[0];
   mem->cover_private = true;
   mem->cover_bda = false;

   struct hk_queue q = {0};
   q.drm.id = UINT32_MAX;
   p_atomic_set(&q.drm.signalled_value, 100);

   const float quad[4][3] = {
      {-1.0f, -1.0f, 0.0f},
      { 1.0f, -1.0f, 0.0f},
      {-1.0f,  1.0f, 0.0f},
      { 1.0f,  1.0f, 0.0f},
   };
   const uint32_t q_offs[4] = {1024, 4096, 8192, 12288};

   /* Part A: local eviction returns a salvage job, unlinks s immediately,
    * scans without taking shader_reach.lock, and re-validates on commit. */
   struct hk_cover_shadow *big =
      alloc_test_shadow(&f->dev, &q, 0x10000, BIG_SIZE, 50, false, false, false,
                        HK_COVER_DST_VB);
   uint32_t seed = 0xabcdef01u;
   for (uint32_t off = 0; off < BIG_SIZE; off += 4) {
      float v = ((float)(rnd(&seed) & 0xfffffu) / 65536.0f) - 8.0f;
      memcpy(big->data + off, &v, 4);
   }
   for (unsigned i = 0; i < 4; ++i)
      memcpy(big->data + q_offs[i], quad, sizeof(quad));

   struct hk_cover_retired_memo memo = {0};
   struct hk_cover_salvage_job job = {0};
   simple_mtx_lock(&mem->shader_reach.lock);
   hk_cover_shadow_link_locked(mem, big);
   CHECK(hk_cover_evict_one_ex_locked(mem, true, false, true, false, false,
                                      HK_COVER_RETIRE_BO_BYTES, UINT32_MAX,
                                      &memo, &job, NULL, NULL));
   CHECK(job.shadow == big);
   CHECK(!mem->cover_shadows);

   /* Scan while STILL holding shader_reach.lock: proves unlocked scan never
    * touches mem or acquires shader_reach.lock. */
   struct hk_cover_salvage_buf buf;
   hk_cover_salvage_scan_unlocked(job.shadow, job.skip_lo, job.skip_hi, &buf);
   CHECK(buf.count == 4);
   simple_mtx_unlock(&mem->shader_reach.lock);

   /* Release big shadow before commit (returns its device budget charge). */
   struct hk_device *s_dev = job.shadow->dev;
   struct hk_queue *s_writer = job.shadow->writer;
   const uint64_t s_pt = job.shadow->writer_point;
   const bool s_rewritten = job.shadow->rewritten;
   const uint8_t s_dst_flags = job.shadow->dst_flags;
   hk_cover_shadow_unref(job.shadow);
   job.shadow = NULL;

   /* Simulate concurrent mutations that raced unlocked scanning:
    *   - quad 0 becomes covered by cover_writes (must be rejected on commit!)
    *   - quad 1 becomes overlapped by a newly linked shadow (must be rejected!) */
   hk_cover_note_range(mem, 0x10000 + q_offs[0], sizeof(quad),
                       HK_COVER_WRITE_STORAGE);
   struct hk_cover_shadow *live_ov =
      alloc_test_shadow(&f->dev, &q, 0x10000 + q_offs[1], sizeof(quad), 60,
                        false, true, false, HK_COVER_DST_VB);
   simple_mtx_lock(&mem->shader_reach.lock);
   hk_cover_shadow_link_locked(mem, live_ov);
   const uint32_t committed = hk_cover_salvage_commit_locked(
      mem, s_dev, s_writer, s_pt, s_rewritten, s_dst_flags, &buf, UINT32_MAX,
      job.claim_gen);
   CHECK(committed == 2u * (HK_COVER_SHADOW_OVERHEAD + (uint32_t)sizeof(quad)));
   /* Exactly live_ov + quad 2 + quad 3 must be linked (3 shadows total). */
   unsigned count = 0;
   for (struct hk_cover_shadow *s = mem->cover_shadows; s; s = s->next) {
      CHECK(s->offset != 0x10000 + q_offs[0]);
      if (s != live_ov)
         CHECK(s->offset == 0x10000 + q_offs[2] ||
               s->offset == 0x10000 + q_offs[3]);
      count++;
   }
   CHECK(count == 3);
   while (mem->cover_shadows)
      hk_cover_shadow_unlink_locked(mem, mem->cover_shadows);
   simple_mtx_unlock(&mem->shader_reach.lock);
   CHECK(!f->dev.cover_shadow_bytes);

   /* Part B: hk_cover_evict_global() runs salvage off locks, restores
    * cover_salvage_pins == 0, and salvages an embedded quad cleanly. */
   struct hk_cover_shadow *gbig =
      alloc_test_shadow(&f->dev, &q, 0x40000, BIG_SIZE, 50, false, false, false,
                        HK_COVER_DST_VB);
   for (uint32_t off = 0; off < BIG_SIZE; off += 4) {
      float v = ((float)(rnd(&seed) & 0xfffffu) / 65536.0f) - 8.0f;
      memcpy(gbig->data + off, &v, 4);
   }
   memcpy(gbig->data + 2048, quad, sizeof(quad));
   simple_mtx_lock(&mem->shader_reach.lock);
   hk_cover_shadow_link_locked(mem, gbig);
   simple_mtx_unlock(&mem->shader_reach.lock);

   const uint32_t freed = hk_cover_evict_global(&f->dev, 4096, true);
   CHECK(freed > 0);
   CHECK(__atomic_load_n(&mem->cover_salvage_pins, __ATOMIC_ACQUIRE) == 0);
   simple_mtx_lock(&mem->shader_reach.lock);
   CHECK(mem->cover_tier_count[0] == 0);
   CHECK(mem->cover_tier_count[1] == 1);
   CHECK(mem->cover_shadows && mem->cover_shadows->offset == 0x40000 + 2048 &&
         mem->cover_shadows->size == sizeof(quad));
   while (mem->cover_shadows)
      hk_cover_shadow_unlink_locked(mem, mem->cover_shadows);
   simple_mtx_unlock(&mem->shader_reach.lock);
   CHECK(!f->dev.cover_shadow_bytes);
   fixture_destroy(f);
}

/* Unit test 6: Regression tests for:
 *   P1: Unlocked salvage must not resurrect stale vertex data or allow
 *       incorrect attachment load elision after an intervening tracked copy,
 *       write-only marker, or previously reserved shadow is claimed, retired,
 *       and evicted/reclaimed while the salvage job was detached.
 *   P2: 64-bit cover_writes_gen (and unwritten_gen / cover_reclaim_skip_gen /
 *       pre_gen) must not wrap to 0 across UINT32_MAX. */
static void
test_salvage_stale_resurrection_and_gen_wrap(void)
{
   enum { BIG_SIZE = 16384 };
   struct fixture *f = fixture_create(1, MEM_SIZE);
   struct hk_device_memory *mem = &f->mem[0];
   mem->cover_private = true;
   mem->cover_bda = false;

   struct hk_queue q = {0};
   q.drm.id = UINT32_MAX;
   p_atomic_set(&q.drm.signalled_value, 100);

   struct hk_buffer dst = {
      .vk.base.device = &f->dev.vk,
      .vk.size = MEM_SIZE,
      .va_bind_mem = mem,
      .va_bind_tracked = true,
      .vk.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
                  VK_BUFFER_USAGE_TRANSFER_DST_BIT,
   };
   struct hk_buffer dst_staging = dst;
   dst_staging.vk.usage |= VK_BUFFER_USAGE_TRANSFER_SRC_BIT;

   struct hk_cmd_pool pool = {0};
   pool.vk.base.device = &f->dev.vk;
   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   CHECK(cmd);
   cmd->vk.base.device = &f->dev.vk;
   cmd->vk.pool = &pool.vk;
   cmd->vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
   cmd->cover_copies = UTIL_DYNARRAY_INIT;

   struct hk_cs *cs = calloc(1, sizeof(*cs));
   CHECK(cs);

   const float quad[4][3] = {
      {-1.0f, -1.0f, 0.0f},
      { 1.0f, -1.0f, 0.0f},
      {-1.0f,  1.0f, 0.0f},
      { 1.0f,  1.0f, 0.0f},
   };
   /* Non-quad, non-tiny-VB (96 B) replacement geometry with distinct floats. */
   float nonquad[24];
   for (unsigned i = 0; i < 24; ++i)
      nonquad[i] = 0.05f * (float)(i + 1);

   uint32_t seed = 0x13572468u;
   const struct hk_cover_order order = {.queue = &q};

   /* Positive control: with no intervening claim, unlocked salvage republishes
    * the embedded quad and hk_cover_cs_applies_ordered() proves coverage. */
   {
      const uint64_t base = 0x10000;
      const uint64_t qoff = base + 2048;
      struct hk_cover_shadow *a =
         alloc_test_shadow(&f->dev, &q, base, BIG_SIZE, 50, false, false, false,
                           HK_COVER_DST_VB);
      for (uint32_t off = 0; off < BIG_SIZE; off += 4) {
         float v = ((float)(rnd(&seed) & 0xfffffu) / 65536.0f) - 8.0f;
         memcpy(a->data + off, &v, 4);
      }
      memcpy(a->data + 2048, quad, sizeof(quad));

      struct hk_cover_retired_memo memo = {0};
      struct hk_cover_salvage_job job = {0};
      simple_mtx_lock(&mem->shader_reach.lock);
      hk_cover_shadow_link_locked(mem, a);
      CHECK(hk_cover_evict_one_ex_locked(mem, true, false, true, false, false,
                                         HK_COVER_RETIRE_DEV_BUDGET, UINT32_MAX,
                                         &memo, &job, NULL, NULL));
      CHECK(job.shadow == a);
      CHECK(!mem->cover_shadows);
      simple_mtx_unlock(&mem->shader_reach.lock);

      CHECK(hk_cover_salvage_finish_unlocked(mem, &job, false) ==
            HK_COVER_SHADOW_OVERHEAD + (uint32_t)sizeof(quad));

      cs->cover_draw = (struct hk_cover_draw){
         .vertex = {mem, qoff, sizeof(quad)},
         .stride = 12,
         .width = 12,
         .components = 3,
         .format = VK_FORMAT_R32G32B32_SFLOAT,
         .count = 4,
         .shape = HK_VS_COVER_QUAD4_STRIP,
         .program = {.output = {0, 1, 2, 3}},
         .depth = true,
         .bg = {.usc = 1},
      };
      const char *miss = "unset";
      CHECK(hk_cover_cs_applies_ordered(cs, true, order, &miss));
      CHECK(!miss);

      simple_mtx_lock(&mem->shader_reach.lock);
      while (mem->cover_shadows)
         hk_cover_shadow_unlink_locked(mem, mem->cover_shadows);
      simple_mtx_unlock(&mem->shader_reach.lock);
      CHECK(!f->dev.cover_shadow_bytes);
   }

   /* Subtest A (P1): detach A -> reserve/claim tracked replacement B with
    * non-quad geometry -> retire/release/evict B -> finish A. A must drop its
    * stale quad so neither lookup nor attachment load elision accepts it. */
   {
      const uint64_t base = 0x20000;
      const uint64_t qoff = base + 2048;
      struct hk_cover_shadow *a =
         alloc_test_shadow(&f->dev, &q, base, BIG_SIZE, 50, false, false, false,
                           HK_COVER_DST_VB);
      for (uint32_t off = 0; off < BIG_SIZE; off += 4) {
         float v = ((float)(rnd(&seed) & 0xfffffu) / 65536.0f) - 8.0f;
         memcpy(a->data + off, &v, 4);
      }
      memcpy(a->data + 2048, quad, sizeof(quad));

      struct hk_cover_retired_memo memo = {0};
      struct hk_cover_salvage_job job = {0};
      simple_mtx_lock(&mem->shader_reach.lock);
      hk_cover_shadow_link_locked(mem, a);
      CHECK(hk_cover_evict_one_ex_locked(mem, true, false, true, false, false,
                                         HK_COVER_RETIRE_DEV_BUDGET, UINT32_MAX,
                                         &memo, &job, NULL, NULL));
      CHECK(job.shadow == a);
      CHECK(job.claim_gen == mem->cover_claim_gen);
      CHECK(!mem->cover_shadows);
      simple_mtx_unlock(&mem->shader_reach.lock);

      /* Tracked update B overwrites qoff with non-quad geometry (no sticky
       * cover_writes note). */
      const VkBufferCopy2 r_b = {.dstOffset = qoff, .size = sizeof(nonquad)};
      CHECK(!hk_cover_reserve_copy(cmd, NULL, &dst, &r_b, nonquad,
                                   HK_COVER_RETIRE_UNKNOWN));
      struct hk_cover_shadow *pending = NULL, *claimed = NULL;
      hk_cover_prepare_copies(cmd, 0, true, &pending, &claimed, &q);
      hk_cover_finish_copies(pending, claimed, true, 110);
      hk_cover_clear_cmd_copies(cmd);
      p_atomic_set(&q.drm.signalled_value, 110);

      /* Evict B as an unused non-quad so no live overlap or cover_writes
       * entry remains when A resumes. */
      simple_mtx_lock(&mem->shader_reach.lock);
      CHECK(mem->cover_claim_gen == job.claim_gen + UINT64_C(1));
      hk_cover_retired_memo_clear_peeked(&memo);
      CHECK(hk_cover_evict_one_ex_locked(mem, true, true, true, false, false,
                                         HK_COVER_RETIRE_BO_BYTES, 0, &memo,
                                         NULL, NULL, NULL));
      CHECK(!mem->cover_shadows);
      CHECK(!mem->cover_writes.size);
      simple_mtx_unlock(&mem->shader_reach.lock);

      /* Resume detached salvage A: must drop without republishing. */
      CHECK(hk_cover_salvage_finish_unlocked(mem, &job, false) == 0);
      CHECK(!mem->cover_shadows);
      CHECK(!f->dev.cover_shadow_bytes);

      uint32_t avail = 0;
      struct hk_cover_shadow *rsh = NULL;
      const char *rmiss = NULL;
      CHECK(!hk_cover_resolve_ref((struct hk_cover_input){mem, qoff, sizeof(quad)},
                                  &avail, order, &rmiss, false, &rsh));
      CHECK(!rsh);

      cs->cover_draw.vertex = (struct hk_cover_input){mem, qoff, sizeof(quad)};
      const char *miss = NULL;
      CHECK(!hk_cover_cs_applies_ordered(cs, true, order, &miss));
      CHECK(miss && !strcmp(miss, "no_static_copy"));
   }

   /* Subtest B (P1): detach A -> reserve/claim write-only marker M -> retire
    * and reclaim M -> finish A. Marker claim must also block stale salvage. */
   {
      const uint64_t base = 0x30000;
      const uint64_t qoff = base + 2048;
      struct hk_cover_shadow *a =
         alloc_test_shadow(&f->dev, &q, base, BIG_SIZE, 50, false, false, false,
                           HK_COVER_DST_VB);
      for (uint32_t off = 0; off < BIG_SIZE; off += 4) {
         float v = ((float)(rnd(&seed) & 0xfffffu) / 65536.0f) - 8.0f;
         memcpy(a->data + off, &v, 4);
      }
      memcpy(a->data + 2048, quad, sizeof(quad));

      struct hk_cover_retired_memo memo = {0};
      struct hk_cover_salvage_job job = {0};
      simple_mtx_lock(&mem->shader_reach.lock);
      hk_cover_shadow_link_locked(mem, a);
      CHECK(hk_cover_evict_one_ex_locked(mem, true, false, true, false, false,
                                         HK_COVER_RETIRE_DEV_BUDGET, UINT32_MAX,
                                         &memo, &job, NULL, NULL));
      CHECK(job.shadow == a);
      simple_mtx_unlock(&mem->shader_reach.lock);

      const VkBufferCopy2 r_m = {.dstOffset = qoff, .size = sizeof(quad)};
      CHECK(!hk_cover_reserve_copy(cmd, NULL, &dst_staging, &r_m, NULL,
                                   HK_COVER_RETIRE_FILL));
      struct hk_cover_shadow *pending = NULL, *claimed = NULL;
      hk_cover_prepare_copies(cmd, 0, true, &pending, &claimed, &q);
      hk_cover_finish_copies(pending, claimed, true, 120);
      hk_cover_clear_cmd_copies(cmd);
      p_atomic_set(&q.drm.signalled_value, 120);

      simple_mtx_lock(&mem->shader_reach.lock);
      CHECK(mem->cover_claim_gen == job.claim_gen + UINT64_C(1));
      CHECK(hk_cover_reclaim_shadows_locked(mem) > 0);
      CHECK(!mem->cover_shadows);
      CHECK(!mem->cover_writes.size);
      simple_mtx_unlock(&mem->shader_reach.lock);

      CHECK(hk_cover_salvage_finish_unlocked(mem, &job, false) == 0);
      CHECK(!mem->cover_shadows);
      CHECK(!f->dev.cover_shadow_bytes);

      cs->cover_draw.vertex = (struct hk_cover_input){mem, qoff, sizeof(quad)};
      const char *miss = NULL;
      CHECK(!hk_cover_cs_applies_ordered(cs, true, order, &miss));
      CHECK(miss && !strcmp(miss, "no_static_copy"));
   }

   /* Subtest C (P1): already-reserved unclaimed shadow B linked BEFORE A
    * detaches -> A detaches -> B is claimed -> B retires & evicts -> finish A.
    * Proves claim-time (not link-time) generation catches pre-reserved updates. */
   {
      const uint64_t base = 0x40000;
      const uint64_t qoff = base + 2048;
      struct hk_cover_shadow *a =
         alloc_test_shadow(&f->dev, &q, base, BIG_SIZE, 50, false, false, false,
                           HK_COVER_DST_VB);
      for (uint32_t off = 0; off < BIG_SIZE; off += 4) {
         float v = ((float)(rnd(&seed) & 0xfffffu) / 65536.0f) - 8.0f;
         memcpy(a->data + off, &v, 4);
      }
      memcpy(a->data + 2048, quad, sizeof(quad));

      simple_mtx_lock(&mem->shader_reach.lock);
      hk_cover_shadow_link_locked(mem, a);
      simple_mtx_unlock(&mem->shader_reach.lock);

      /* Reserve small non-quad B on staging-capable dst while A is still live
       * (linked unclaimed in small tier without retiring A). */
      const VkBufferCopy2 r_b = {.dstOffset = qoff, .size = sizeof(nonquad)};
      CHECK(!hk_cover_reserve_copy(cmd, NULL, &dst_staging, &r_b, nonquad,
                                   HK_COVER_RETIRE_UNKNOWN));

      struct hk_cover_retired_memo memo = {0};
      struct hk_cover_salvage_job job = {0};
      simple_mtx_lock(&mem->shader_reach.lock);
      CHECK(mem->cover_tier_count[0] == 1 && mem->cover_tier_count[1] == 1);
      CHECK(hk_cover_evict_one_ex_locked(mem, true, false, true, false, false,
                                         HK_COVER_RETIRE_DEV_BUDGET, UINT32_MAX,
                                         &memo, &job, NULL, NULL));
      CHECK(job.shadow == a);
      CHECK(mem->cover_tier_count[0] == 0 && mem->cover_tier_count[1] == 1);
      simple_mtx_unlock(&mem->shader_reach.lock);

      /* Now claim the already-reserved B, retire it, and evict it. */
      struct hk_cover_shadow *pending = NULL, *claimed = NULL;
      hk_cover_prepare_copies(cmd, 0, true, &pending, &claimed, &q);
      hk_cover_finish_copies(pending, claimed, true, 130);
      hk_cover_clear_cmd_copies(cmd);
      p_atomic_set(&q.drm.signalled_value, 130);

      simple_mtx_lock(&mem->shader_reach.lock);
      CHECK(mem->cover_claim_gen == job.claim_gen + UINT64_C(1));
      hk_cover_retired_memo_clear_peeked(&memo);
      CHECK(hk_cover_evict_one_ex_locked(mem, true, true, true, false, false,
                                         HK_COVER_RETIRE_BO_BYTES, 0, &memo,
                                         NULL, NULL, NULL));
      CHECK(!mem->cover_shadows);
      CHECK(!mem->cover_writes.size);
      simple_mtx_unlock(&mem->shader_reach.lock);

      CHECK(hk_cover_salvage_finish_unlocked(mem, &job, false) == 0);
      CHECK(!mem->cover_shadows);
      CHECK(!f->dev.cover_shadow_bytes);

      cs->cover_draw.vertex = (struct hk_cover_input){mem, qoff, sizeof(quad)};
      const char *miss = NULL;
      CHECK(!hk_cover_cs_applies_ordered(cs, true, order, &miss));
      CHECK(miss && !strcmp(miss, "no_static_copy"));
   }

   /* Subtest D (P1): direct hk_cover_salvage_commit_locked() gate rejects a
    * pre-scanned buffer on claim_gen mismatch even with no live shadows or
    * cover_writes entries. */
   {
      struct hk_cover_salvage_buf buf = {.count = 1};
      buf.slices[0].offset = 0x50000;
      buf.slices[0].size = sizeof(quad);
      memcpy(buf.slices[0].data, quad, sizeof(quad));

      simple_mtx_lock(&mem->shader_reach.lock);
      const uint64_t stale_gen = mem->cover_claim_gen;
      __atomic_store_n(&mem->cover_claim_gen, stale_gen + UINT64_C(1),
                       __ATOMIC_RELEASE);
      CHECK(hk_cover_salvage_commit_locked(mem, &f->dev, &q, 50, false,
                                           HK_COVER_DST_VB, &buf, UINT32_MAX,
                                           stale_gen) == 0);
      CHECK(!mem->cover_shadows);
      simple_mtx_unlock(&mem->shader_reach.lock);
      CHECK(!f->dev.cover_shadow_bytes);
   }

   /* Subtest E (P2): 64-bit cover_writes_gen crossing UINT32_MAX must not wrap
    * back to 0 or cause hk_cover_range_miss() / reclaim / reserve to ignore a
    * nonempty cover_writes union. */
   {
      struct fixture *f2 = fixture_create(1, MEM_SIZE);
      struct hk_device_memory *m2 = &f2->mem[0];
      m2->cover_private = true;
      m2->cover_bda = false;

      m2->cover_writes_gen = UINT32_MAX;
      hk_cover_note_range(m2, 4096, 64, HK_COVER_WRITE_STORAGE);
      CHECK(m2->cover_writes_gen == UINT64_C(0x100000000));
      const char *miss = hk_cover_range_miss(m2, 4096, 64);
      CHECK(miss && !strcmp(miss, "gpu_written"));
      CHECK(!hk_cover_range_miss(m2, 8192, 64));

      /* Also verify hk_cover_note_gaps() path across UINT32_MAX. */
      m2->cover_notes = true;
      m2->cover_writes_gen = UINT32_MAX;
      hk_cover_note_range(m2, 16384, 64, HK_COVER_WRITE_STORAGE);
      CHECK(m2->cover_writes_gen == UINT64_C(0x100000000));
      miss = hk_cover_range_miss(m2, 16384, 64);
      CHECK(miss && !strcmp(miss, "gpu_written(storage)"));
      m2->cover_notes = false;

      /* Verify unwritten_gen and cover_reclaim_skip_gen stay 64-bit across
       * UINT32_MAX and never collide with 0. */
      struct hk_cover_shadow *inv =
         alloc_test_shadow(&f2->dev, &q, 0x50000, 64, 999, false, false, false,
                           HK_COVER_DST_VB);
      inv->invalid = true;
      const uint32_t exp_charge = hk_cover_shadow_charge(inv);
      m2->cover_writes_gen = UINT32_MAX;
      simple_mtx_lock(&m2->shader_reach.lock);
      hk_cover_shadow_link_locked(m2, inv);
      CHECK(!hk_cover_shadow_overwritten_locked(m2, inv));
      CHECK(inv->unwritten_gen == UINT64_C(0x100000000));
      CHECK(hk_cover_reclaim_shadows_locked(m2) == 0);
      CHECK(m2->cover_reclaim_skip_gen == UINT64_C(0x100000000));
      simple_mtx_unlock(&m2->shader_reach.lock);

      hk_cover_note_range(m2, 0x50000, 64, HK_COVER_WRITE_STORAGE);
      CHECK(m2->cover_writes_gen == UINT64_C(0x100000000));
      simple_mtx_lock(&m2->shader_reach.lock);
      CHECK(hk_cover_reclaim_shadows_locked(m2) == exp_charge);
      CHECK(!m2->cover_shadows);
      simple_mtx_unlock(&m2->shader_reach.lock);
      CHECK(!f2->dev.cover_shadow_bytes);

      /* Also verify hk_cover_reserve_copy() rejects written range past 2^32. */
      struct hk_buffer dst2 = dst;
      dst2.vk.base.device = &f2->dev.vk;
      dst2.va_bind_mem = m2;
      struct hk_cmd_pool pool2 = {0};
      pool2.vk.base.device = &f2->dev.vk;
      struct hk_cmd_buffer *cmd2 = calloc(1, sizeof(*cmd2));
      CHECK(cmd2);
      cmd2->vk.base.device = &f2->dev.vk;
      cmd2->vk.pool = &pool2.vk;
      cmd2->vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
      cmd2->cover_copies = UTIL_DYNARRAY_INIT;
      const VkBufferCopy2 r_wr = {.dstOffset = 4096, .size = 64};
      const char *why = hk_cover_reserve_copy(cmd2, NULL, &dst2, &r_wr, nonquad,
                                              HK_COVER_RETIRE_UNKNOWN);
      CHECK(why && !strcmp(why, "dst_written"));
      hk_cover_clear_cmd_copies(cmd2);
      util_dynarray_fini(&cmd2->cover_copies);
      free(cmd2);
      fixture_destroy(f2);
   }

   hk_cover_clear_cmd_copies(cmd);
   util_dynarray_fini(&cmd->cover_copies);
   free(cmd);
   free(cs);
   CHECK(!f->dev.cover_shadow_bytes);
   fixture_destroy(f);
}

int
main(int argc, char **argv)
{
   if (argc > 1 && !strcmp(argv[1], "bench")) {
      bench();
      return 0;
   }
   if (argc > 1 && !strcmp(argv[1], "bench-shadows")) {
      bench_shadows();
      return 0;
   }
   test_same_proofs();
   test_no_lock();
   test_narrow_address_write();
   test_overwritten_shadows();
   test_shadow_index_equivalence();
   test_fast_skip_seqlock();
   test_fast_skip_4slot_and_pinned_shadows();
   test_shadow_write_disjointness_toctou();
   test_evict_lru_priority_and_retired_memo();
   test_salvage_rolling_neon_bitexact();
   test_salvage_unlocked_and_commit_revalidation();
   test_salvage_stale_resurrection_and_gen_wrap();
   puts("PASS");
   return 0;
}
