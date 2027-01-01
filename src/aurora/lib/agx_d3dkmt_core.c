/*
 * Copyright 2026 the Asahi Linux contributors
 * SPDX-License-Identifier: MIT
 */

/*
 * Portable half of the D3DKMT winsys -- see agx_d3dkmt_core.h for why this is
 * a separate, Mesa-free, Windows-free translation unit.
 */

#include "agx_d3dkmt_core.h"

/* Self-contained Mesa headers (stdint/stdbool only): the M5 address layout
 * and the fixed zero/scratch page addresses VM_CREATE must reserve. */
#include "agx_abi.h"
#include "agx3c_va.h"

#include <stdlib.h>
#include <string.h>

bool
agx_d3dkmt_read_set_names_staging(bool primary_write_contract)
{
   return !primary_write_contract;
}

bool
agx_d3dkmt_read_set_names_bo(bool primary_write_contract, bool cpu_mapped,
                             bool shared_or_shareable)
{
   if (primary_write_contract)
      return shared_or_shareable;
   return cpu_mapped || shared_or_shareable;
}

int
agx_d3dkmt_read_range_add(struct agxw_submit_read_range *ranges,
                          uint32_t *count, uint32_t capacity,
                          uint64_t gpu_va, uint64_t length)
{
   struct agxw_va_layout g14;

   agxw_va_layout_g14(&g14);
   return agx_d3dkmt_read_range_add_layout(&g14, ranges, count, capacity,
                                           gpu_va, length);
}

int
agx_d3dkmt_read_range_add_layout(const struct agxw_va_layout *layout,
                                 struct agxw_submit_read_range *ranges,
                                 uint32_t *count, uint32_t capacity,
                                 uint64_t gpu_va, uint64_t length)
{
   uint64_t new_end;
   uint32_t first = 0;

   if (ranges == NULL || count == NULL || *count > capacity || length == 0 ||
       gpu_va > UINT64_MAX - length ||
       !agxw_va_layout_range_is_user(layout, gpu_va, length))
      return AGX_D3DKMT_ERR_INVAL;
   new_end = gpu_va + length;

   while (first < *count) {
      uint64_t end = ranges[first].gpu_va + ranges[first].length;
      if (end >= gpu_va)
         break;
      first++;
   }

   if (first == *count || new_end < ranges[first].gpu_va) {
      if (*count == capacity)
         return AGX_D3DKMT_ERR_NOSPACE;
      memmove(&ranges[first + 1], &ranges[first],
              (size_t)(*count - first) * sizeof(*ranges));
      ranges[first] = (struct agxw_submit_read_range){gpu_va, length};
      (*count)++;
      return AGX_D3DKMT_OK;
   }

   uint64_t merged_start = gpu_va < ranges[first].gpu_va
                              ? gpu_va
                              : ranges[first].gpu_va;
   uint64_t merged_end = new_end;
   uint64_t first_end = ranges[first].gpu_va + ranges[first].length;
   if (first_end > merged_end)
      merged_end = first_end;

   uint32_t last = first + 1;
   while (last < *count && ranges[last].gpu_va <= merged_end) {
      uint64_t end = ranges[last].gpu_va + ranges[last].length;
      if (end > merged_end)
         merged_end = end;
      last++;
   }
   ranges[first].gpu_va = merged_start;
   ranges[first].length = merged_end - merged_start;
   if (last > first + 1) {
      memmove(&ranges[first + 1], &ranges[last],
              (size_t)(*count - last) * sizeof(*ranges));
      *count -= last - (first + 1);
   }
   return AGX_D3DKMT_OK;
}

/* -------------------------------------------------------------------------
 * Handle pool.
 * ------------------------------------------------------------------------- */
void
agx_d3dkmt_pool_init(struct agx_d3dkmt_handle_pool *pool)
{
   memset(pool, 0, sizeof(*pool));
   /* Dense handle 0 is reserved: agx_bo_bind() passes handle 0 to mean
    * "no BO" (agx_device.c:139), so it must never name a live allocation. */
   pool->next = 1;
}

void
agx_d3dkmt_pool_finish(struct agx_d3dkmt_handle_pool *pool)
{
   free(pool->records);
   free(pool->freelist);
   memset(pool, 0, sizeof(*pool));
}

static bool
pool_grow(struct agx_d3dkmt_handle_pool *pool, uint32_t need)
{
   if (need <= pool->capacity)
      return true;

   uint32_t cap = pool->capacity ? pool->capacity : 64;
   while (cap < need) {
      if (cap > UINT32_MAX / 2)
         return false;
      cap *= 2;
   }

   struct agx_d3dkmt_allocation_record *records =
      calloc(cap, sizeof(*records));
   uint32_t *fl = malloc((size_t)cap * sizeof(*fl));
   if (!records || !fl) {
      free(records);
      free(fl);
      return false;
   }

   if (pool->capacity > 0) {
      memcpy(records, pool->records,
             (size_t)pool->capacity * sizeof(*records));
      memcpy(fl, pool->freelist,
             (size_t)pool->capacity * sizeof(*fl));
   }

   free(pool->records);
   free(pool->freelist);
   pool->records = records;
   pool->freelist = fl;

   pool->capacity = cap;
   return true;
}

uint32_t
agx_d3dkmt_pool_alloc(struct agx_d3dkmt_handle_pool *pool, agx_kmt_handle kmt)
{
   const struct agx_d3dkmt_allocation_record record = {
      .allocation = kmt,
   };
   return agx_d3dkmt_pool_alloc_record(pool, &record);
}

uint32_t
agx_d3dkmt_pool_alloc_record(
   struct agx_d3dkmt_handle_pool *pool,
   const struct agx_d3dkmt_allocation_record *record)
{
   if (record == NULL || record->allocation == 0)
      return 0;

   if (record->borrowed) {
      if (record->external_type !=
             AGX_D3DKMT_EXTERNAL_MEMORY_OPAQUE_WIN32_KMT ||
          record->resource != 0 || record->global_share != 0)
         return 0;
   } else {
      if (record->external_type != AGX_D3DKMT_EXTERNAL_MEMORY_NONE &&
          record->resource == 0)
         return 0;
      if (record->external_type ==
             AGX_D3DKMT_EXTERNAL_MEMORY_OPAQUE_WIN32_KMT &&
          record->global_share == 0)
         return 0;
      if (record->external_type !=
             AGX_D3DKMT_EXTERNAL_MEMORY_OPAQUE_WIN32_KMT &&
          record->global_share != 0)
         return 0;
   }

   if (pool->nfree > 0) {
      uint32_t dense = pool->freelist[--pool->nfree];
      pool->records[dense] = *record;
      return dense;
   }

   if (pool->next == UINT32_MAX)
      return 0;
   if (!pool_grow(pool, pool->next + 1))
      return 0;

   uint32_t dense = pool->next++;
   pool->records[dense] = *record;
   return dense;
}

agx_kmt_handle
agx_d3dkmt_pool_get(const struct agx_d3dkmt_handle_pool *pool, uint32_t dense)
{
   if (dense == 0 || dense >= pool->capacity)
      return 0;
   return pool->records[dense].allocation;
}

bool
agx_d3dkmt_pool_get_record(const struct agx_d3dkmt_handle_pool *pool,
                           uint32_t dense,
                           struct agx_d3dkmt_allocation_record *record)
{
   if (record == NULL || dense == 0 || dense >= pool->capacity ||
       pool->records[dense].allocation == 0)
      return false;

   *record = pool->records[dense];
   return true;
}

agx_kmt_handle
agx_d3dkmt_pool_release(struct agx_d3dkmt_handle_pool *pool, uint32_t dense)
{
   struct agx_d3dkmt_allocation_record record;
   if (!agx_d3dkmt_pool_release_record(pool, dense, &record))
      return 0;
   return record.allocation;
}

bool
agx_d3dkmt_pool_release_record(
   struct agx_d3dkmt_handle_pool *pool, uint32_t dense,
   struct agx_d3dkmt_allocation_record *record)
{
   if (record == NULL || dense == 0 || dense >= pool->capacity ||
       pool->records[dense].allocation == 0)
      return false;

   *record = pool->records[dense];
   memset(&pool->records[dense], 0, sizeof(pool->records[dense]));
   /* freelist is sized with records, so nfree can never exceed capacity. */
   pool->freelist[pool->nfree++] = dense;
   return true;
}

/* -------------------------------------------------------------------------
 * VM_BIND translation.
 * ------------------------------------------------------------------------- */
bool
agx_d3dkmt_range_in_usc(const struct agx_d3dkmt_policy *p, uint64_t addr,
                        uint64_t range)
{
   if (p == NULL || p->usc_size == 0 || range == 0)
      return false;

   /* Gen1 hardware ray tracing places its GPU-writable vertex directory table
    * at fixed VA 0x100_4000_0000 (32 MiB) inside the 1 TiB native AGX3 USC
    * window; it is data (written by hk_write_buffer_cp), never USC code, so
    * keep it non-executable and writable to satisfy VidMm W^X. */
   if (p->usc_base == UINT64_C(0x10000000000) &&
       addr >= UINT64_C(0x10040000000) &&
       addr < UINT64_C(0x10042000000) &&
       range <= UINT64_C(0x10042000000) - addr)
      return false;

   return addr >= p->usc_base && (addr - p->usc_base) < p->usc_size &&
          range <= p->usc_size - (addr - p->usc_base);
}

bool
agx_d3dkmt_bo_is_conservative_writable(const struct agx_d3dkmt_policy *policy,
                                       uint32_t agx_bo_flags, bool cpu_mapped,
                                       uint64_t gpu_va, uint64_t size)
{
   if (policy == NULL || size == 0)
      return false;
   if ((agx_bo_flags &
        (AGX_D3DKMT_BO_PRIMARY | AGX_D3DKMT_BO_NO_CPU_MAP |
         AGX_D3DKMT_BO_READONLY | AGX_D3DKMT_BO_EXEC |
         AGX_D3DKMT_BO_EXPLICIT_CPU_SYNC |
         AGX_D3DKMT_BO_NO_CONSERVATIVE_WRITE)) != 0)
      return false;
   if (!cpu_mapped &&
       (agx_bo_flags &
        (AGX_D3DKMT_BO_SHARED | AGX_D3DKMT_BO_SHAREABLE |
         AGX_D3DKMT_BO_EXTERNAL_CPU_MAP)) == 0)
      return false;
   if (agx_d3dkmt_range_in_usc(policy, gpu_va, size))
      return false;
   return true;
}

static int
translate_one(const struct agx_d3dkmt_bind *b,
              const struct agx_d3dkmt_policy *policy,
              struct agx_kmt_updategpuva_op *op)
{
   /*
    * Contract rule G1 (CONTRACT.md SS4.6): every base, offset and size is a
    * multiple of 16 KiB. Validated with the miniport's own predicate rather
    * than a second copy of the rule, so the two sides can never disagree
    * about what is legal. agx_bo_bind() asserts the same thing upstream
    * (agx_device.c:134-136), but an assert compiles out in release and a
    * misaligned SizeInBytes silently corrupts a page-table update.
    */
   if (!agxw_va_range_is_bindable(b->addr, b->range) ||
       (b->offset % AGXW_PAGE_SIZE) != 0)
      return AGX_D3DKMT_ERR_INVAL;

   /* CONTRACT.md SS4.2: the user window is NOT contiguous. This rejects a
    * bind that would straddle or land on the kernel carve-out page. */
   if (!agxw_va_layout_range_is_user(&policy->layout, b->addr, b->range))
      return AGX_D3DKMT_ERR_INVAL;

   memset(op, 0, sizeof(*op));

   if (b->flags & AGX_D3DKMT_BIND_UNBIND) {
      op->OperationType = AGX_KMT_UPDATEGPUVA_UNMAP;
      op->Unmap.BaseAddress = b->addr;
      op->Unmap.SizeInBytes = b->range;
      op->Unmap.Protection.Value = AGX_KMT_GPUVA_PROT_NOACCESS;
      return AGX_D3DKMT_OK;
   }

   if (b->kmt_handle == 0)
      return AGX_D3DKMT_ERR_INVAL;

   uint64_t prot = 0;
   uint64_t drv = 0;

   if (b->flags & AGX_D3DKMT_BIND_WRITE)
      prot |= AGX_KMT_GPUVA_PROT_WRITE;

   /* WDDM cannot encode write-without-read; AGX's AP bits can, so the
    * distinction rides in DriverProtection (CONTRACT.md SS4.7). */
   if ((b->flags & AGX_D3DKMT_BIND_WRITE) && !(b->flags & AGX_D3DKMT_BIND_READ))
      drv |= AGXW_VAPROT_WRITE_ONLY;

   /* A bind op carries no execute bit -- drm_asahi_gem_bind_op has no such
    * field -- so executability is derived from the address, exactly as the
    * Linux driver derives it from the VA region. */
   if (agx_d3dkmt_range_in_usc(policy, b->addr, b->range)) {
      /* VidMm enforces W^X. The BO may be generically writable, but once it
       * is placed in the dedicated shader window AGX only fetches it; CPU
       * uploads use the allocation mapping rather than GPU write access.
       * A Write+Execute request otherwise returns a NoExecute DXGK_PTE. */
      prot &= ~AGX_KMT_GPUVA_PROT_WRITE;
      drv &= ~(uint64_t)AGXW_VAPROT_WRITE_ONLY;
      prot |= AGX_KMT_GPUVA_PROT_EXECUTE;
      drv |= AGXW_VAPROT_USC;
   }

   /* One page aliased across the whole range, natively (CONTRACT.md SS4.7).
    * No expansion, no page-table doubling: one operation. */
   if (b->flags & AGX_D3DKMT_BIND_SINGLE_PAGE)
      drv |= AGXW_VAPROT_SINGLE_PAGE;

   op->OperationType = AGX_KMT_UPDATEGPUVA_MAP_PROTECT;
   op->MapProtect.BaseAddress = b->addr;
   op->MapProtect.SizeInBytes = b->range;
   op->MapProtect.hAllocation = b->kmt_handle;
   op->MapProtect.AllocationOffsetInBytes = b->offset;
   op->MapProtect.AllocationSizeInBytes =
      (b->flags & AGX_D3DKMT_BIND_SINGLE_PAGE) ? AGXW_PAGE_SIZE : b->range;
   op->MapProtect.Protection.Value = prot;
   op->MapProtect.DriverProtection = drv;

   return AGX_D3DKMT_OK;
}

int
agx_d3dkmt_translate_binds(const struct agx_d3dkmt_bind *binds, uint32_t count,
                           const struct agx_d3dkmt_policy *policy,
                           struct agx_kmt_updategpuva_op *out,
                           uint32_t out_capacity, uint32_t *out_count)
{
   if (out_count == NULL || policy == NULL || (count > 0 && binds == NULL))
      return AGX_D3DKMT_ERR_INVAL;

   *out_count = count;

   if (out == NULL)
      return AGX_D3DKMT_OK;

   if (count > out_capacity)
      return AGX_D3DKMT_ERR_NOSPACE;

   for (uint32_t i = 0; i < count; ++i) {
      int ret = translate_one(&binds[i], policy, &out[i]);
      if (ret != AGX_D3DKMT_OK) {
         *out_count = 0;
         return ret;
      }
   }

   return AGX_D3DKMT_OK;
}

int
agx_d3dkmt_bind_policy(uint64_t shader_base, uint64_t usc_size,
                       const struct agx_d3dkmt_policy *runtime,
                       struct agx_d3dkmt_policy *out)
{
   if (runtime == NULL || out == NULL ||
       shader_base < AGX_D3DKMT_USC_MIN_BASE ||
       (shader_base & (AGX_D3DKMT_USC_ALIGNMENT - 1)) != 0 ||
       usc_size == 0 || usc_size > AGX_D3DKMT_USC_SIZE ||
       (usc_size & (AGX_D3DKMT_RESERVATION_GRANULARITY - 1)) != 0 ||
       shader_base > UINT64_MAX - usc_size ||
       !agxw_va_layout_range_is_user(&runtime->layout, shader_base,
                                     usc_size) ||
       runtime->usc_base != shader_base ||
       runtime->usc_size != usc_size)
      return AGX_D3DKMT_ERR_INVAL;

   *out = *runtime;
   /* Deliberately source the executable bounds from the caller's
    * independently derived agx_device parameters, even after proving the
    * winsys copy agrees. */
   out->usc_base = shader_base;
   out->usc_size = usc_size;
   return AGX_D3DKMT_OK;
}

int
agx_d3dkmt_validate_translated_binds(
   const struct agx_d3dkmt_bind *binds, uint32_t count,
   const struct agx_d3dkmt_policy *policy,
   const struct agx_kmt_updategpuva_op *ops, uint32_t op_count)
{
   if (policy == NULL || op_count != count ||
       (count > 0 && (binds == NULL || ops == NULL)))
      return AGX_D3DKMT_ERR_INVAL;

   for (uint32_t i = 0; i < count; ++i) {
      struct agx_kmt_updategpuva_op expected;
      if (translate_one(&binds[i], policy, &expected) != AGX_D3DKMT_OK ||
          memcmp(&expected, &ops[i], sizeof(expected)) != 0)
         return AGX_D3DKMT_ERR_INVAL;

      if (ops[i].OperationType == AGX_KMT_UPDATEGPUVA_MAP_PROTECT) {
         const bool usc =
            (ops[i].MapProtect.DriverProtection & AGXW_VAPROT_USC) != 0;
         const bool execute =
            (ops[i].MapProtect.Protection.Value &
             AGX_KMT_GPUVA_PROT_EXECUTE) != 0;
         const bool write =
            (ops[i].MapProtect.Protection.Value &
             AGX_KMT_GPUVA_PROT_WRITE) != 0;

         /* An executable classification below the first legal production
          * USC base is never recoverable.  Refuse it independently of the
          * policy comparison above so this remains a hard tripwire if the
          * translator is changed later. */
         if (usc &&
             (ops[i].MapProtect.BaseAddress < AGX_D3DKMT_USC_MIN_BASE ||
              !execute || write))
            return AGX_D3DKMT_ERR_INVAL;
         if (!usc && execute)
            return AGX_D3DKMT_ERR_INVAL;
      }
   }

   return AGX_D3DKMT_OK;
}

uint32_t
agx_d3dkmt_va_split_carveout(uint64_t base, uint64_t size,
                             struct agx_d3dkmt_va_range out[2])
{
   const uint64_t gran = AGX_D3DKMT_RESERVATION_GRANULARITY;
   const uint64_t mask = gran - 1;
   const uint64_t cb = AGXW_VM_KERNEL_CARVEOUT_BASE & ~mask;
   const uint64_t ce =
      (AGXW_VM_KERNEL_CARVEOUT_BASE + AGXW_VM_KERNEL_CARVEOUT_SIZE + mask) &
      ~mask;
   uint32_t n = 0;

   if (size == 0 || base > UINT64_MAX - size || base > UINT64_MAX - mask)
      return 0;

   uint64_t end = base + size;
   base = (base + mask) & ~mask;
   end &= ~mask;
   if (base >= end)
      return 0;

   /* Entirely below or entirely above: one inward-aligned range. */
   if (end <= cb || base >= ce) {
      out[0].base = base;
      out[0].size = end - base;
      return 1;
   }

   if (base < cb) {
      out[n].base = base;
      out[n].size = cb - base;
      n++;
   }

   if (end > ce) {
      out[n].base = ce;
      out[n].size = end - ce;
      n++;
   }

   return n;
}

/* -------------------------------------------------------------------------
 * Sync table.
 * ------------------------------------------------------------------------- */
void
agx_d3dkmt_sync_table_init(struct agx_d3dkmt_sync_table *t)
{
   memset(t, 0, sizeof(*t));
   /* Handle 0 is reserved: vk_drm_syncobj and hk_queue.c both treat a zero
    * syncobj handle as "none". */
   t->next = 1;
}

void
agx_d3dkmt_sync_table_finish(struct agx_d3dkmt_sync_table *t)
{
   free(t->slots);
   free(t->freelist);
   memset(t, 0, sizeof(*t));
}

static bool
sync_grow(struct agx_d3dkmt_sync_table *t, uint32_t need)
{
   if (need <= t->capacity)
      return true;

   uint32_t cap = t->capacity ? t->capacity : 32;
   while (cap < need) {
      if (cap > UINT32_MAX / 2)
         return false;
      cap *= 2;
   }

   struct agx_d3dkmt_sync *slots =
      realloc(t->slots, (size_t)cap * sizeof(*slots));
   if (!slots)
      return false;
   t->slots = slots;
   memset(t->slots + t->capacity, 0,
          (size_t)(cap - t->capacity) * sizeof(*slots));

   uint32_t *fl = realloc(t->freelist, (size_t)cap * sizeof(*fl));
   if (!fl)
      return false;
   t->freelist = fl;

   t->capacity = cap;
   return true;
}

uint32_t
agx_d3dkmt_sync_table_add(struct agx_d3dkmt_sync_table *t, agx_kmt_handle kmt,
                          const volatile uint64_t *cpu_va,
                          uint64_t initial_value)
{
   uint32_t handle;

   if (kmt == 0)
      return 0;

   if (t->nfree > 0) {
      handle = t->freelist[--t->nfree];
   } else {
      if (t->next == UINT32_MAX || !sync_grow(t, t->next + 1))
         return 0;
      handle = t->next++;
   }

   t->slots[handle] = (struct agx_d3dkmt_sync){
      .kmt = kmt,
      .base = 0,
      .last_request = initial_value,
      .submitted = initial_value,
      .cpu_va = cpu_va,
   };
   return handle;
}

struct agx_d3dkmt_sync *
agx_d3dkmt_sync_table_get(struct agx_d3dkmt_sync_table *t, uint32_t handle)
{
   if (handle == 0 || handle >= t->capacity || t->slots[handle].kmt == 0)
      return NULL;
   return &t->slots[handle];
}

agx_kmt_handle
agx_d3dkmt_sync_table_remove(struct agx_d3dkmt_sync_table *t, uint32_t handle)
{
   struct agx_d3dkmt_sync *s = agx_d3dkmt_sync_table_get(t, handle);
   if (s == NULL)
      return 0;

   agx_kmt_handle kmt = s->kmt;
   memset(s, 0, sizeof(*s));
   t->freelist[t->nfree++] = handle;
   return kmt;
}

bool
agx_d3dkmt_sync_table_kmt_in_use(const struct agx_d3dkmt_sync_table *t,
                                 agx_kmt_handle kmt)
{
   if (t == NULL || kmt == 0)
      return false;

   uint32_t limit = t->next < t->capacity ? t->next : t->capacity;
   for (uint32_t h = 1; h < limit; ++h) {
      if (t->slots[h].kmt == kmt)
         return true;
   }
   return false;
}

int
agx_d3dkmt_sync_table_move_binary(struct agx_d3dkmt_sync_table *t,
                                  uint32_t dst_handle, uint32_t src_handle,
                                  bool dst_is_shared,
                                  struct agx_d3dkmt_sync_move_result *res)
{
   if (t == NULL || res == NULL)
      return AGX_D3DKMT_ERR_INVAL;

   memset(res, 0, sizeof(*res));

   struct agx_d3dkmt_sync *dst = agx_d3dkmt_sync_table_get(t, dst_handle);
   struct agx_d3dkmt_sync *src = agx_d3dkmt_sync_table_get(t, src_handle);
   if (dst == NULL || src == NULL)
      return AGX_D3DKMT_ERR_INVAL;

   if (dst == src)
      return AGX_D3DKMT_OK;

   /* If dst is a distinct shared syncobj whose kernel fence handle may
    * already be exported to another process/API, never overwrite dst->kmt;
    * let the caller transfer src's binary payload into dst and reset src. */
   if (dst_is_shared && dst->kmt != src->kmt) {
      res->need_transfer = true;
      return AGX_D3DKMT_OK;
   }

   const uint64_t src_base = src->base;
   const uint64_t src_wait = agx_d3dkmt_binary_wait_value(src);
   uint64_t src_reset = agx_d3dkmt_binary_reset_base(src);
   if (src_reset < src_wait)
      src_reset = src_wait;

   if (dst->kmt == src->kmt) {
      /* Same underlying monitored fence (e.g. vk_queue_submit_reject restoring
       * a shared binary semaphore from its wait temporary): restore dst's
       * epoch to src's current binary point and reset src. */
      dst->base = src_base;
      dst->timeline_offset = 0;
      if (src->last_request > dst->last_request)
         dst->last_request = src->last_request;
      if (src->submitted > dst->submitted)
         dst->submitted = src->submitted;
      dst->last_signal_ctx = 0;
      dst->last_signal_val = 0;
      dst->foreign_signal_val = 0;
      dst->shared = dst->shared || dst_is_shared || src->shared;

      src->base = src_reset;
      src->last_signal_ctx = 0;
      src->last_signal_val = 0;
      src->foreign_signal_val = 0;
      return AGX_D3DKMT_OK;
   }

   /* Forward move into a non-shared temporary: alias dst onto src's monitored
    * fence at src's current binary epoch, reset src, and retire dst's old
    * kernel handle if no other live slot references it. */
   const agx_kmt_handle old_dst_kmt = dst->kmt;
   const volatile uint64_t *old_dst_cpu_va = dst->cpu_va;
   const uint64_t old_dst_min_ready =
      dst->last_request > dst->base ? dst->last_request : dst->base;
   const bool old_dst_shared = dst->shared;

   dst->kmt = src->kmt;
   dst->cpu_va = src->cpu_va;
   dst->base = src_base;
   dst->timeline_offset = 0;
   dst->last_request = src->last_request;
   dst->submitted = src->submitted;
   dst->last_signal_ctx = 0;
   dst->last_signal_val = 0;
   dst->foreign_signal_val = 0;
   dst->shared = true;

   src->base = src_reset;
   src->last_signal_ctx = 0;
   src->last_signal_val = 0;
   src->foreign_signal_val = 0;
   src->shared = true;

   if (old_dst_kmt != 0 && !agx_d3dkmt_sync_table_kmt_in_use(t, old_dst_kmt)) {
      res->retired_kmt = old_dst_kmt;
      res->retired_cpu_va = old_dst_cpu_va;
      res->retired_min_ready = old_dst_min_ready;
      res->retired_shared = old_dst_shared;
   }
   return AGX_D3DKMT_OK;
}

uint64_t
agx_d3dkmt_sync_current(const struct agx_d3dkmt_sync *s)
{
   if (s->cpu_va != NULL) {
      uint64_t kernel = *s->cpu_va;
      /* The GPU can be ahead of anything we requested (another process's
       * shared fence), and we can be ahead of the GPU (a request not yet
       * retired). "Current" for signalling decisions is the larger. */
      return kernel > s->last_request ? kernel : s->last_request;
   }

   return s->last_request;
}

uint64_t
agx_d3dkmt_sync_completed(const struct agx_d3dkmt_sync *s)
{
   if (s->cpu_va != NULL)
      return *s->cpu_va;

   return s->last_request;
}

uint64_t
agx_d3dkmt_binary_signal_value(const struct agx_d3dkmt_sync *s, bool *skip)
{
   uint64_t target = s->base + 1;

   if (skip != NULL)
      *skip = agx_d3dkmt_sync_current(s) >= target;

   return target;
}

uint64_t
agx_d3dkmt_binary_wait_value(const struct agx_d3dkmt_sync *s)
{
   return s->base + 1;
}

uint64_t
agx_d3dkmt_binary_reset_base(const struct agx_d3dkmt_sync *s)
{
   return agx_d3dkmt_sync_current(s);
}

void
agx_d3dkmt_sync_transfer_values(const struct agx_d3dkmt_sync *src,
                                const struct agx_d3dkmt_sync *dst,
                                uint64_t src_point, uint64_t dst_point,
                                uint64_t *src_value, uint64_t *dst_value)
{
   /* DRM syncobj transfer uses point zero to name the binary payload.  A
    * D3DKMT monitored fence never has a replaceable binary payload, so the
    * portable epoch model maps that payload to base + 1.  Non-zero points
    * are timeline values and pass through unchanged. */
   *src_value = src_point ? (src->timeline_offset + src_point)
                          : agx_d3dkmt_binary_wait_value(src);
   *dst_value = dst_point ? (dst->timeline_offset + dst_point)
                          : agx_d3dkmt_binary_signal_value(dst, NULL);
}

/* -------------------------------------------------------------------------
 * Timeouts.
 * ------------------------------------------------------------------------- */
uint32_t
agx_d3dkmt_timeout_to_ms(int64_t abs_timeout_nsec, int64_t now_nsec)
{
   if (abs_timeout_nsec == INT64_MAX)
      return AGX_D3DKMT_INFINITE;

   if (abs_timeout_nsec <= now_nsec)
      return 0;

   /* Both operands are non-negative-difference here, so this cannot
    * overflow: abs > now, and both are int64. */
   uint64_t delta_ns = (uint64_t)(abs_timeout_nsec - now_nsec);
   uint64_t ms = (delta_ns + 999999ull) / 1000000ull;

   if (ms >= AGX_D3DKMT_INFINITE)
      return AGX_D3DKMT_INFINITE - 1;

   return (uint32_t)ms;
}

uint32_t
agx_d3dkmt_first_signaled(const uint64_t *current, const uint64_t *wanted,
                          uint32_t count)
{
   for (uint32_t i = 0; i < count; ++i) {
      if (current[i] >= wanted[i])
         return i;
   }

   return UINT32_MAX;
}

enum agx_d3dkmt_cpu_wait_state
agx_d3dkmt_cpu_wait_probe(const volatile uint64_t *const *current,
                          const uint64_t *wanted, uint32_t count,
                          bool wait_any, uint32_t *first_signaled)
{
   if (current == NULL || wanted == NULL || count == 0)
      return AGX_D3DKMT_CPU_WAIT_INVALID;

   for (uint32_t i = 0; i < count; ++i) {
      if (current[i] == NULL)
         return AGX_D3DKMT_CPU_WAIT_INVALID;
   }

   uint32_t first = UINT32_MAX;
   for (uint32_t i = 0; i < count; ++i) {
      if (*current[i] >= wanted[i]) {
         if (first == UINT32_MAX)
            first = i;
      } else if (!wait_any) {
         return AGX_D3DKMT_CPU_WAIT_PENDING;
      }
   }

   if (first == UINT32_MAX)
      return AGX_D3DKMT_CPU_WAIT_PENDING;

   if (first_signaled != NULL)
      *first_signaled = wait_any ? first : 0;

   return AGX_D3DKMT_CPU_WAIT_SATISFIED;
}

/* -------------------------------------------------------------------------
 * Contract blob helpers.
 * ------------------------------------------------------------------------- */
int
agx_d3dkmt_parse_identity(const void *blob, uint32_t blob_size,
                          struct agx_d3dkmt_policy *policy,
                          struct agxw_adapter_identity *out)
{
   struct agxw_adapter_identity id;

   if (blob == NULL || policy == NULL || out == NULL)
      return AGX_D3DKMT_ERR_INVAL;

   /*
    * Width is asserted, never inferred. The D3D runtime does not validate
    * private-data sizes across the user/kernel boundary (CONTRACT.md SS12.1
    * makes the same argument for the allocation blob), so a short reply is a
    * different adapter, not a truncated ours.
    */
   if (blob_size < sizeof(id))
      return AGX_D3DKMT_ERR_INVAL;

   memcpy(&id, blob, sizeof(id));

   if (id.magic != AGXW_ADAPTER_IDENTITY_MAGIC)
      return AGX_D3DKMT_ERR_INVAL;
   if (id.version != AGXW_ADAPTER_IDENTITY_VERSION)
      return AGX_D3DKMT_ERR_INVAL;
   if (id.struct_size != sizeof(id))
      return AGX_D3DKMT_ERR_INVAL;
   if (id.contract_version != AGXW_CONTRACT_VERSION)
      return AGX_D3DKMT_ERR_INVAL;
   if (id.params_blob_size != AGX_D3DKMT_PARAMS_GLOBAL_SIZE)
      return AGX_D3DKMT_ERR_INVAL;

   *policy = agx_d3dkmt_policy_default();
   *out = id;
   return AGX_D3DKMT_OK;
}

uint32_t
agx_d3dkmt_agxw_alloc_flags(uint32_t agx_bo_flags)
{
   uint32_t flags = 0;

   if (agx_bo_flags & AGX_D3DKMT_BO_WRITEBACK)
      flags |= AGXW_ALLOC_WRITEBACK;

   /* Mutually exclusive by contract: an allocation is either private to this
    * device's VM or shareable, never both (agxw_contract.h:139-143). */
   if (agx_bo_flags & AGX_D3DKMT_BO_SHAREABLE)
      flags |= AGXW_ALLOC_SHAREABLE;
   else
      flags |= AGXW_ALLOC_VM_PRIVATE;

   /* Aurora scanout donor: latches this allocation in the KMD as the pending
    * content donor for the next ADOPT_EXISTING primary of this process.  The
    * contract validator refuses a cached or VM-private donor, so the caller
    * must have kept the BO shareable and write-combined. */
   if (agx_bo_flags & AGX_D3DKMT_BO_SCANOUT_DONOR)
      flags |= AGXW_ALLOC_SCANOUT_DONOR;

   if ((agx_bo_flags & AGX_D3DKMT_BO_EXPLICIT_CPU_SYNC) &&
       !(agx_bo_flags & AGX_D3DKMT_BO_SHAREABLE))
      flags |= AGXW_ALLOC_EXPLICIT_CPU_SYNC;

   if ((agx_bo_flags & AGX_D3DKMT_BO_NO_CPU_MAP) &&
       !(agx_bo_flags &
         (AGX_D3DKMT_BO_SHAREABLE | AGX_D3DKMT_BO_SCANOUT_DONOR |
          AGX_D3DKMT_BO_EXPLICIT_CPU_SYNC)))
      flags |= AGXW_ALLOC_NO_CPU_MAP;

   return flags;
}

uint32_t
agx_d3dkmt_cpu_visible_flags(uint32_t agx_bo_flags)
{
   if ((agx_bo_flags & AGX_D3DKMT_BO_EXEC) &&
       !(agx_bo_flags & AGX_D3DKMT_BO_NO_CPU_MAP))
      agx_bo_flags |= AGX_D3DKMT_BO_WRITEBACK;

   return agx_bo_flags;
}

uint32_t
agx_d3dkmt_create_flags(uint32_t agx_bo_flags)
{
   enum agx_d3dkmt_external_memory_type type =
      (agx_bo_flags & AGX_D3DKMT_BO_SHAREABLE)
      ? AGX_D3DKMT_EXTERNAL_MEMORY_OPAQUE_WIN32
      : AGX_D3DKMT_EXTERNAL_MEMORY_NONE;
   return agx_d3dkmt_create_flags_external(agx_bo_flags, type);
}

uint32_t
agx_d3dkmt_create_flags_external(
   uint32_t agx_bo_flags,
   enum agx_d3dkmt_external_memory_type external_type)
{
   if (external_type > AGX_D3DKMT_EXTERNAL_MEMORY_OPAQUE_WIN32_KMT)
      return 0;
   if (external_type != AGX_D3DKMT_EXTERNAL_MEMORY_NONE &&
       !(agx_bo_flags &
         (AGX_D3DKMT_BO_SHARED | AGX_D3DKMT_BO_SHAREABLE)))
      return 0;

   uint32_t flags = 0;

   if (external_type != AGX_D3DKMT_EXTERNAL_MEMORY_NONE) {
      /* A global share handle always names a RESOURCE, never a bare
       * allocation. One allocation per resource is the miniport contract. */
      flags |= AGX_KMT_CREATEALLOC_CREATERESOURCE |
               AGX_KMT_CREATEALLOC_CREATESHARED;

      if (external_type == AGX_D3DKMT_EXTERNAL_MEMORY_OPAQUE_WIN32)
         flags |= AGX_KMT_CREATEALLOC_NTSECURITYSHARING;
   }

   /* Honeykrisp memsets or fully overwrites everything it allocates, and
    * zeroing a fresh BO is pure cost on a UMA part. */
   flags |= AGX_KMT_CREATEALLOC_ALLOWNOTZEROED;

   /* NEVER ExistingSysMem: CONTRACT.md SS3.6 rejects it with
    * STATUS_INVALID_PARAMETER because AGX BOs must be 16 KiB
    * physically-chunked and arbitrary user pages are not. */
   return flags;
}

/*
 * Checks every import shares: the KMD's reply is for this allocation, in the
 * layout this file was written against, and describes geometry the KMD could
 * have produced (allocation_size is a nonzero multiple of the 64 KiB WDDM
 * page and covers what was requested).
 */
static bool
import_reply_geometry_valid(const struct agx_d3dkmt_allocation_info *kmd,
                            uint32_t allocation)
{
   if (kmd == NULL || allocation == 0)
      return false;
   if (kmd->version != AGX_D3DKMT_ALLOCATION_INFO_VERSION ||
       kmd->struct_size != sizeof(*kmd) || kmd->allocation != allocation)
      return false;
   if (kmd->allocation_size == 0 ||
       (kmd->allocation_size &
        (AGX_D3DKMT_RESERVATION_GRANULARITY - 1)) != 0)
      return false;
   if (kmd->requested_size == 0 ||
       kmd->requested_size > kmd->allocation_size)
      return false;
   return true;
}

static bool
import_reply_valid(const struct agx_d3dkmt_allocation_info *kmd,
                   uint32_t allocation)
{
   if (!import_reply_geometry_valid(kmd, allocation))
      return false;
   if (!(kmd->flags & AGXW_ALLOC_SHAREABLE) ||
       (kmd->flags & AGXW_ALLOC_VM_PRIVATE))
      return false;
   return true;
}

/* Native-page aligned `claimed`, if it fits inside the KMD allocation. */
static bool
import_aligned_size(uint64_t claimed, const struct agx_d3dkmt_allocation_info *kmd,
                    uint64_t *size_out)
{
   const uint64_t page = AGX_D3DKMT_PAGE_SIZE;

   if (claimed == 0 || claimed > kmd->allocation_size ||
       claimed > UINT64_MAX - (page - 1))
      return false;

   const uint64_t aligned = (claimed + page - 1) & ~(page - 1);
   if (aligned > kmd->allocation_size)
      return false;

   *size_out = aligned;
   return true;
}

int
agx_d3dkmt_import_size(const struct agxw_alloc_private *blob,
                       const struct agx_d3dkmt_allocation_info *kmd,
                       uint32_t allocation, uint64_t *size_out)
{
   uint64_t size;

   if (blob == NULL || size_out == NULL || !import_reply_valid(kmd, allocation))
      return AGX_D3DKMT_ERR_INVAL;

   /* One allocation per resource: the opened blob must be the very blob the
    * KMD planned from. A sharer that inflates (or shrinks) the size or
    * changes the cache class after the fact no longer matches. */
   if (blob->size != kmd->requested_size || blob->flags != kmd->flags)
      return AGX_D3DKMT_ERR_INVAL;

   if (!import_aligned_size(blob->size, kmd, &size))
      return AGX_D3DKMT_ERR_INVAL;

   *size_out = size;
   return AGX_D3DKMT_OK;
}

int
agx_d3dkmt_borrowed_import_size(uint64_t claimed_size,
                                const struct agx_d3dkmt_allocation_info *kmd,
                                uint32_t allocation, uint64_t *size_out)
{
   uint64_t size;

   if (size_out == NULL || !import_reply_geometry_valid(kmd, allocation) ||
       ((kmd->flags & AGXW_ALLOC_SHAREABLE) && (kmd->flags & AGXW_ALLOC_VM_PRIVATE)) ||
       !import_aligned_size(claimed_size, kmd, &size))
      return AGX_D3DKMT_ERR_INVAL;

   *size_out = size;
   return AGX_D3DKMT_OK;
}

bool
agx_d3dkmt_params_match_identity(const struct agxw_adapter_identity *id,
                                 uint32_t chip_id, uint32_t generation,
                                 uint32_t variant, uint32_t revision)
{
   return id != NULL && id->chip_id == chip_id &&
          id->gpu_generation == generation && id->gpu_variant == variant &&
          id->gpu_revision == revision;
}

static bool
plan_overlaps(uint64_t base, uint64_t end, uint64_t other_base,
              uint64_t other_end)
{
   return other_base < other_end && base < other_end && other_base < end;
}

/* Widen [base, end) to whole reservation units; false on overflow. */
static bool
plan_widen(uint64_t base, uint64_t end, struct agx_d3dkmt_va_range *out)
{
   const uint64_t mask = AGX_D3DKMT_RESERVATION_GRANULARITY - 1;

   if (base >= end || end > UINT64_MAX - mask)
      return false;
   out->base = base & ~mask;
   out->size = ((end + mask) & ~mask) - out->base;
   return true;
}

struct agx_d3dkmt_vm_window {
   uint64_t base;
   uint64_t end;
   bool required;
};

static int
plan_validate_windows(const struct agxw_va_layout *layout,
                      uint64_t kernel_start, uint64_t kernel_end,
                      const struct agx_d3dkmt_vm_window *windows,
                      uint32_t window_count,
                      struct agx_d3dkmt_vm_plan *plan)
{
   uint64_t previous_end = 0;

   for (uint32_t i = 0; i < window_count; ++i) {
      struct agx_d3dkmt_va_range r;

      if (!plan_widen(windows[i].base, windows[i].end, &r) ||
          r.base < previous_end ||
          plan_overlaps(r.base, r.base + r.size, kernel_start, kernel_end) ||
          plan_overlaps(r.base, r.base + r.size, layout->internal_start,
                        layout->internal_end)) {
         memset(plan, 0, sizeof(*plan));
         return AGX_D3DKMT_ERR_INVAL;
      }
      previous_end = r.base + r.size;

      if (!agxw_va_layout_range_is_user(layout, r.base, r.size)) {
         if (windows[i].required) {
            memset(plan, 0, sizeof(*plan));
            return AGX_D3DKMT_ERR_INVAL;
         }
         plan->outside[plan->outside_count++] = r;
         continue;
      }
      plan->ranges[plan->count++] = r;
   }

   return AGX_D3DKMT_OK;
}

int
agx_d3dkmt_plan_m5_vm(const struct agxw_va_layout *layout,
                      uint64_t vm_start, uint64_t vm_end,
                      uint64_t vm_kernel_min_size, uint64_t shader_base,
                      uint64_t kernel_start, uint64_t kernel_end,
                      struct agx_d3dkmt_vm_plan *plan)
{
   struct agx_m5_va_layout m5;

   if (layout == NULL || plan == NULL)
      return AGX_D3DKMT_ERR_INVAL;
   memset(plan, 0, sizeof(*plan));

   /* The same layout agx_open_device() derived shader_base and the heaps
    * from; anything it would refuse cannot be reserved either. */
   if (!agx_m5_va_layout(vm_start, vm_end, vm_kernel_min_size, shader_base,
                         &m5) ||
       kernel_start >= kernel_end)
      return AGX_D3DKMT_ERR_INVAL;

   /* Ascending; `required` windows must end up reserved. */
   const struct agx_d3dkmt_vm_window windows[3] = {
      {AGX_ZERO_PAGE_ADDRESS, AGX_SCRATCH_PAGE_ADDRESS + AGX_D3DKMT_PAGE_SIZE,
       false},
      {m5.data_start, m5.data_end, true},
      {m5.shader_start, m5.shader_end, true},
   };

   return plan_validate_windows(layout, kernel_start, kernel_end, windows, 3u,
                                plan);
}

int
agx_d3dkmt_plan_native_agx3_vm_ex(const struct agxw_va_layout *layout,
                                  uint64_t vm_start, uint64_t vm_end,
                                  uint64_t shader_base, uint64_t shader_size,
                                  bool reserve_t8122_holes,
                                  uint64_t kernel_start, uint64_t kernel_end,
                                  struct agx_d3dkmt_vm_plan *plan)
{
   if (layout == NULL || plan == NULL || vm_start >= vm_end ||
       shader_size == 0 || (shader_size & (shader_size - 1)) != 0 ||
       shader_base < vm_start || (shader_base & (shader_size - 1)) != 0 ||
       shader_base > UINT64_MAX - shader_size ||
       shader_base + shader_size > vm_end ||
       kernel_start >= kernel_end)
      return AGX_D3DKMT_ERR_INVAL;
   memset(plan, 0, sizeof(*plan));

   if (reserve_t8122_holes) {
      /* T8122 (M3 base, G15G) on Windows uses AppleAgxWddm's 26B123 G15
       * backend whose driver windows are [0x10_0200_0000, 0x10_8000_0000) and
       * [0x70_0000_0000, 0x71_0000_0000). Keep the [0x10_0000_0000,
       * 0x10_0200_0000) 32 MiB leaf reserved so agx_open_device() can bind
       * the 64 KiB G15 client context store at 0x10_0000_0000 (which KMD does
       * not map), while keeping [0x70_0000_0000, 0x80_0000_0000) and the top
       * half of the 2^40 USC window [0x100_8000_0000, 0x101_0000_0000) clear. */
      const struct agx_d3dkmt_vm_window windows[5] = {
         {AGX_ZERO_PAGE_ADDRESS, AGX_SCRATCH_PAGE_ADDRESS + AGX_D3DKMT_PAGE_SIZE,
          false},
         {UINT64_C(0x1000000000), UINT64_C(0x1002000000), true},
         {UINT64_C(0x1080000000), UINT64_C(0x1100000000), true},
         {UINT64_C(0x4000000000), UINT64_C(0x7000000000), true},
         {shader_base, shader_base + shader_size, true},
      };
      return plan_validate_windows(layout, kernel_start, kernel_end, windows, 5u,
                                   plan);
   }

   /* Native AGX3 (G15S/G15C/G16/G17P) windows, avoiding KMD's two 32-MiB-aligned
    * driver ranges [0x10_0200_0000, 0x10_8000_0000) (compact slots/PB list)
    * and [0x70_0000_0000, 0x71_0000_0000) (CLIENT_APERTURE). */
   const struct agx_d3dkmt_vm_window windows[6] = {
      {AGX_ZERO_PAGE_ADDRESS, AGX_SCRATCH_PAGE_ADDRESS + AGX_D3DKMT_PAGE_SIZE,
       false},
      {UINT64_C(0x1000000000), UINT64_C(0x1002000000), true},
      {UINT64_C(0x1080000000), UINT64_C(0x1100000000), true},
      {UINT64_C(0x4000000000), UINT64_C(0x7000000000), true},
      {UINT64_C(0x7100000000), UINT64_C(0x8000000000), true},
      {shader_base, shader_base + shader_size, true},
   };

   return plan_validate_windows(layout, kernel_start, kernel_end, windows, 6u,
                                plan);
}

int
agx_d3dkmt_plan_native_agx3_vm(const struct agxw_va_layout *layout,
                               uint64_t vm_start, uint64_t vm_end,
                               uint64_t shader_base, uint64_t kernel_start,
                               uint64_t kernel_end,
                               struct agx_d3dkmt_vm_plan *plan)
{
   return agx_d3dkmt_plan_native_agx3_vm_ex(
      layout, vm_start, vm_end, shader_base, AGX_M5_SHADER_SIZE, false,
      kernel_start, kernel_end, plan);
}

/* -------------------------------------------------------------------------
 * VM status (see agx_d3dkmt_core.h).
 * ------------------------------------------------------------------------- */
uint64_t
agx_d3dkmt_published_features(uint64_t kmd_features, bool unified_42bit)
{
   const uint64_t carried =
      AGX_D3DKMT_SUPPORTED_FEATURES |
      (unified_42bit ? AGX_D3DKMT_G17_SUPPORTED_FEATURES : 0);
   return kmd_features & carried;
}

void
agx_d3dkmt_vm_status_escape_init(struct agx_d3dkmt_vm_status_escape *esc,
                                 uint32_t vm_id)
{
   memset(esc, 0, sizeof(*esc));
   esc->hdr.magic = AGXW_ESCAPE_MAGIC;
   esc->hdr.version = AGXW_ESCAPE_VERSION;
   esc->hdr.op = AGX_D3DKMT_ESC_VM_STATUS;
   esc->hdr.payload_size = (uint32_t)sizeof(esc->status);
   esc->status.vm_id = vm_id;
}

int
agx_d3dkmt_query_vm_status(uint64_t published_features, uint32_t group,
                           uint64_t size, void *pointer,
                           agx_d3dkmt_escape_fn escape, void *ctx)
{
   struct agx_d3dkmt_vm_status request;

   if (!(published_features & AGX_D3DKMT_G17_FEATURE_VM_STATUS) ||
       group != AGX_D3DKMT_PARAM_GROUP_VM_STATUS ||
       size != sizeof(request) || pointer == NULL || escape == NULL)
      return AGX_D3DKMT_ERR_INVAL;

   memcpy(&request, pointer, sizeof(request));

   struct agx_d3dkmt_vm_status_escape esc;
   agx_d3dkmt_vm_status_escape_init(&esc, request.vm_id);

   int ret = escape(ctx, &esc, (uint32_t)sizeof(esc));
   if (ret != 0)
      return ret < 0 ? ret : AGX_D3DKMT_ERR_INVAL;
   if (esc.hdr.status != 0)
      return esc.hdr.status < 0 ? esc.hdr.status : AGX_D3DKMT_ERR_INVAL;

   memcpy(pointer, &esc.status, sizeof(esc.status));
   return AGX_D3DKMT_OK;
}

/* -------------------------------------------------------------------------
 * Multi-adapter identity/LUID matching, Triton bridge probe ordering,
 * D3D11/D3D12 pre-device capability gating, and AppleAvd revision helpers.
 * ------------------------------------------------------------------------- */
size_t
agx_d3dkmt_bridge_module_names(enum agx_d3dkmt_bridge_arch arch,
                               const char *base_module,
                               const char *out_names[4])
{
   if (out_names == NULL)
      return 0u;

   out_names[0] = (base_module != NULL && base_module[0] != '\0')
                     ? base_module
                     : "AuroraD3D11Triton.dll";
   switch (arch) {
   case AGX_D3DKMT_BRIDGE_ARCH_ARM64EC:
      out_names[1] = "AuroraD3D11Triton_ec.dll";
      out_names[2] = "AuroraD3D11Triton_arm64.dll";
      out_names[3] = "AuroraD3D11Triton_x86.dll";
      break;
   case AGX_D3DKMT_BRIDGE_ARCH_X86:
      out_names[1] = "AuroraD3D11Triton_x86.dll";
      out_names[2] = "AuroraD3D11Triton_ec.dll";
      out_names[3] = "AuroraD3D11Triton_arm64.dll";
      break;
   case AGX_D3DKMT_BRIDGE_ARCH_ARM64:
   case AGX_D3DKMT_BRIDGE_ARCH_OTHER:
   default:
      out_names[1] = "AuroraD3D11Triton_arm64.dll";
      out_names[2] = "AuroraD3D11Triton_ec.dll";
      out_names[3] = "AuroraD3D11Triton_x86.dll";
      break;
   }
   return 4u;
}

static bool
luid_equal(struct agx_kmt_luid a, struct agx_kmt_luid b)
{
   return a.LowPart == b.LowPart && a.HighPart == b.HighPart;
}

static bool
identity_tuple_matches(uint32_t a_chip, uint32_t a_gen, uint32_t a_var,
                       uint32_t a_rev, uint32_t b_chip, uint32_t b_gen,
                       uint32_t b_var, uint32_t b_rev)
{
   if (a_chip == 0u || a_gen == 0u || b_chip == 0u || b_gen == 0u)
      return false;
   return a_chip == b_chip && a_gen == b_gen && a_var == b_var &&
          a_rev == b_rev;
}

bool
agx_d3dkmt_adapter_identity_matches(
   const struct agx_d3dkmt_adapter_desc *cand, uint32_t chip_id,
   uint32_t gpu_generation, uint32_t gpu_variant, uint32_t gpu_revision)
{
   if (cand == NULL)
      return false;
   return identity_tuple_matches(cand->chip_id, cand->gpu_generation,
                                 cand->gpu_variant, cand->gpu_revision,
                                 chip_id, gpu_generation, gpu_variant,
                                 gpu_revision);
}

bool
agx_d3dkmt_resolve_unique_adapter_luid(
   const struct agx_d3dkmt_adapter_desc *descs, uint32_t count,
   uint32_t chip_id, uint32_t gpu_generation, uint32_t gpu_variant,
   uint32_t gpu_revision, struct agx_kmt_luid *luid_out)
{
   if (descs == NULL || luid_out == NULL || count == 0u)
      return false;

   uint32_t matches = 0u;
   struct agx_kmt_luid matched = {0, 0};
   for (uint32_t i = 0; i < count; ++i) {
      if (!agx_d3dkmt_adapter_identity_matches(
             &descs[i], chip_id, gpu_generation, gpu_variant, gpu_revision))
         continue;
      matches++;
      if (matches > 1u)
         return false;
      matched = descs[i].luid;
   }
   if (matches != 1u)
      return false;
   *luid_out = matched;
   return true;
}

bool
agx_d3dkmt_adapter_matches_luid_or_identity(
   const struct agx_d3dkmt_adapter_desc *cand, bool has_luid,
   struct agx_kmt_luid luid, bool has_identity, uint32_t chip_id,
   uint32_t gpu_generation, uint32_t gpu_variant, uint32_t gpu_revision)
{
   if (cand == NULL)
      return false;
   if (has_luid && !luid_equal(cand->luid, luid))
      return false;
   if (has_identity &&
       !agx_d3dkmt_adapter_identity_matches(cand, chip_id, gpu_generation,
                                            gpu_variant, gpu_revision))
      return false;
   return true;
}

int
agx_d3dkmt_select_pdev_luid(const struct agx_d3dkmt_pdev_candidate *cands,
                            uint32_t count, bool has_luid,
                            struct agx_kmt_luid luid, bool has_identity,
                            uint32_t chip_id, uint32_t gpu_generation,
                            uint32_t gpu_variant, uint32_t gpu_revision)
{
   if (cands == NULL || count == 0u)
      return -1;

   if (has_luid || has_identity) {
      int fallback_match = -1;
      for (uint32_t i = 0; i < count; ++i) {
         if (has_luid && (!cands[i].has_luid || !luid_equal(cands[i].luid, luid)))
            continue;
         if (has_identity &&
             !identity_tuple_matches(cands[i].chip_id, cands[i].gpu_generation,
                                     cands[i].gpu_variant,
                                     cands[i].gpu_revision, chip_id,
                                     gpu_generation, gpu_variant,
                                     gpu_revision))
            continue;
         if (cands[i].is_d3dkmt)
            return (int)i;
         if (fallback_match < 0)
            fallback_match = (int)i;
      }
      return fallback_match;
   }

   for (uint32_t i = 0; i < count; ++i) {
      if (cands[i].is_d3dkmt)
         return (int)i;
   }
   return 0;
}

int
agx_d3dkmt_select_pdev(const struct agx_d3dkmt_pdev_candidate *cands,
                       uint32_t count, bool has_identity,
                       uint32_t chip_id, uint32_t gpu_generation,
                       uint32_t gpu_variant, uint32_t gpu_revision)
{
   const struct agx_kmt_luid zero_luid = {0, 0};
   return agx_d3dkmt_select_pdev_luid(cands, count, false, zero_luid,
                                      has_identity, chip_id, gpu_generation,
                                      gpu_variant, gpu_revision);
}

uint32_t
agx_d3dkmt_d3d11_gpuva_bits(bool has_identity, uint32_t gpu_generation)
{
   if (!has_identity)
      return 36u;
   return gpu_generation >= 15u ? 39u : 36u;
}

static bool
d3d12_is_native_g15_variant(uint32_t gpu_variant)
{
   return gpu_variant == 'G' || gpu_variant == 'S' || gpu_variant == 'C';
}

bool
agx_d3dkmt_d3d12_mesh_supported_pre_device(bool has_identity,
                                           uint32_t gpu_generation,
                                           uint32_t gpu_variant,
                                           uint64_t kmd_features)
{
   if (!has_identity)
      return false;

   if (gpu_generation == 15u)
      return d3d12_is_native_g15_variant(gpu_variant);

   if (gpu_generation == 16u)
      return d3d12_is_native_g15_variant(gpu_variant) &&
             (kmd_features & AGX_D3DKMT_G17_FEATURE_RENDER_MESH_OUTPUT) != 0u;

   if (gpu_generation == 17u) {
      if (gpu_variant == 'P') {
         return (kmd_features & AGX_D3DKMT_G17_FEATURE_RENDER_MESH_OUTPUT) !=
                0u;
      }
      if (gpu_variant == 'G' || gpu_variant == 'S' || gpu_variant == 'C' ||
          gpu_variant == 'D') {
         const uint64_t req = AGX_D3DKMT_G17_FEATURE_RENDER_RESOURCES_V2 |
                              AGX_D3DKMT_G17_FEATURE_TASK_MESH_STORAGE;
         return (kmd_features & req) == req;
      }
      return false;
   }

   return false;
}

static bool
d3d12_is_agx3_dxr_variant(uint32_t gpu_generation, uint32_t gpu_variant)
{
   if (gpu_generation == 15u || gpu_generation == 16u)
      return d3d12_is_native_g15_variant(gpu_variant);

   if (gpu_generation == 17u)
      return gpu_variant == 'P' || gpu_variant == 'G' || gpu_variant == 'S' ||
             gpu_variant == 'C' || gpu_variant == 'D';

   if (gpu_generation >= 18u)
      return gpu_variant == 'G' || gpu_variant == 'S' || gpu_variant == 'C' ||
             gpu_variant == 'D';

   return false;
}

bool
agx_d3dkmt_d3d12_dxr_supported_pre_device(bool has_identity, bool env_enabled,
                                          uint32_t gpu_generation,
                                          uint32_t gpu_variant)
{
   if (!env_enabled || !has_identity || gpu_generation < 15u)
      return false;
   return d3d12_is_agx3_dxr_variant(gpu_generation, gpu_variant);
}

bool
agx_d3dkmt_d3d12_dxr_supported_pre_device_ex(bool has_identity,
                                             bool env_enabled,
                                             uint32_t gpu_generation,
                                             uint32_t gpu_variant,
                                             uint64_t kmd_features)
{
   if (!agx_d3dkmt_d3d12_dxr_supported_pre_device(
          has_identity, env_enabled, gpu_generation, gpu_variant))
      return false;

   /* G15 has both native GEN1 RT and a Win32 software RT fallback; G18+
    * exposes the AGX3D RT pipeline path directly in Honeykrisp. */
   if (gpu_generation == 15u || gpu_generation >= 18u)
      return true;

   /* G16 and G17P require GEN1 RT kernel features (matching
    * hk_g17p_rt_enabled()). */
   if (gpu_generation == 16u ||
       (gpu_generation == 17u && gpu_variant == 'P')) {
      const uint64_t gen1_rt =
         AGX_D3DKMT_G17_FEATURE_EXACT_PRIOR_BARRIERS |
         AGX_D3DKMT_G17_FEATURE_RENDER_RAY_QUERY;
      const uint64_t gen1_rq_res =
         AGX_D3DKMT_G17_FEATURE_RAY_QUERY_RESOURCES |
         AGX_D3DKMT_G17_FEATURE_COMPUTE_RESOURCES |
         AGX_D3DKMT_G17_FEATURE_RENDER_RESOURCES |
         AGX_D3DKMT_G17_FEATURE_RENDER_RESOURCES_V2 |
         AGX_D3DKMT_G17_FEATURE_EXACT_PRIOR_BARRIERS;
      return (kmd_features & gen1_rt) == gen1_rt ||
             (kmd_features & gen1_rq_res) == gen1_rq_res;
   }

   /* M5 (G17G/S/C/D) requires COMPUTE_RESOURCES for hk_m5_rt_supported(). */
   return (kmd_features & AGX_D3DKMT_G17_FEATURE_COMPUTE_RESOURCES) != 0u;
}

bool
agx_d3dkmt_d3d12_sample_positions_supported(bool has_identity,
                                            uint32_t gpu_generation,
                                            uint64_t kmd_features)
{
   if (!has_identity || gpu_generation == 0u)
      return false;
   if (gpu_generation >= 18u)
      return (kmd_features & AGX_D3DKMT_G17_FEATURE_G18_SAMPLE_LOCATIONS) != 0u;
   return true;
}

uint32_t
agx_d3dkmt_avd_exec_start_flag(uint32_t hw_version)
{
   if (hw_version != 0u && (hw_version >> 16) < 4u)
      return AGX_AVD_OP_EXEC_START_REV1;
   return AGX_AVD_OP_EXEC_START_REV4;
}

bool
agx_d3dkmt_avd_caps_ready(uint32_t ready, uint32_t qfw_active, uint32_t quirks)
{
   return ready != 0u &&
          (qfw_active != 0u || (quirks & AGX_AVD_QUIRK_DIRECT_HOST) != 0u);
}

bool
agx_d3dkmt_bo_wants_write_watch(
   uint64_t size, uint32_t agx_bo_flags,
   enum agx_d3dkmt_external_memory_type external_type)
{
   if (external_type != AGX_D3DKMT_EXTERNAL_MEMORY_NONE)
      return false;
   const uint32_t forbidden =
      AGX_D3DKMT_BO_SHARED | AGX_D3DKMT_BO_SHAREABLE | AGX_D3DKMT_BO_PRIMARY |
      AGX_D3DKMT_BO_NO_CPU_MAP | AGX_D3DKMT_BO_READONLY | AGX_D3DKMT_BO_EXEC |
      AGX_D3DKMT_BO_EXPLICIT_CPU_SYNC | AGX_D3DKMT_BO_NO_AMBIENT_CPU_READ |
      AGX_D3DKMT_BO_GPU_CACHED | AGX_D3DKMT_BO_EXTERNAL_CPU_MAP;
   if ((agx_bo_flags & forbidden) != 0u)
      return false;
   const uint64_t min_size = (agx_bo_flags & AGX_D3DKMT_BO_WRITEBACK) != 0u
                                ? AGX_D3DKMT_WW_MIN_WB_BYTES
                                : AGX_D3DKMT_WW_MIN_WC_BYTES;
   return size >= min_size;
}

uint32_t
agx_d3dkmt_submit_sync_flags(bool granular_supported, bool overflow_explicit,
                             bool overflow_wb, bool overflow_wc)
{
   if (!overflow_explicit && !overflow_wb && !overflow_wc)
      return 0u;
   if (!granular_supported)
      return AGXW_SUBMIT_SYNC_EXPLICIT_CPU_SHADOWS;
   uint32_t flags = 0u;
   if (overflow_explicit)
      flags |= AGXW_SUBMIT_SYNC_EXPLICIT_ONLY;
   if (overflow_wb)
      flags |= AGXW_SUBMIT_SYNC_WB_SHADOWS;
   if (overflow_wc)
      flags |= AGXW_SUBMIT_SYNC_WC_SHADOWS;
   return flags;
}

static int
d3dkmt_ww_cmp_ptr(const void *a, const void *b)
{
   uintptr_t pa = (uintptr_t)(*(void *const *)a);
   uintptr_t pb = (uintptr_t)(*(void *const *)b);
   return (pa > pb) - (pa < pb);
}

size_t
agx_d3dkmt_coalesce_write_watch_pages(uintptr_t base, uint64_t bo_size,
                                      uint32_t granularity, void **addrs,
                                      size_t addr_count,
                                      struct agx_d3dkmt_ww_span *out_spans,
                                      size_t out_cap)
{
   if (bo_size == 0u || addrs == NULL || addr_count == 0u ||
       out_spans == NULL || out_cap == 0u)
      return 0u;

   const uint64_t gran = granularity ? (uint64_t)granularity : UINT64_C(4096);
   const uint64_t uat_mask = AGX_D3DKMT_PAGE_SIZE - 1u;

   bool sorted = true;
   for (size_t i = 1u; i < addr_count; ++i) {
      if ((uintptr_t)addrs[i] < (uintptr_t)addrs[i - 1u]) {
         sorted = false;
         break;
      }
   }
   if (!sorted)
      qsort(addrs, addr_count, sizeof(void *), d3dkmt_ww_cmp_ptr);

   size_t n = 0u;
   for (size_t i = 0u; i < addr_count; ++i) {
      uintptr_t pa = (uintptr_t)addrs[i];
      if (pa < base)
         continue;
      uint64_t off = (uint64_t)(pa - base);
      if (off >= bo_size)
         continue;
      uint64_t end = (gran > bo_size - off) ? bo_size : (off + gran);
      uint64_t uat_start = off & ~uat_mask;
      uint64_t uat_end =
         (end > UINT64_MAX - uat_mask) ? bo_size : ((end + uat_mask) & ~uat_mask);
      if (uat_end > bo_size)
         uat_end = bo_size;
      if (uat_end <= uat_start)
         continue;

      if (n > 0u) {
         uint64_t prev_end = out_spans[n - 1u].offset + out_spans[n - 1u].length;
         if (uat_start <= prev_end) {
            if (uat_end > prev_end)
               out_spans[n - 1u].length = uat_end - out_spans[n - 1u].offset;
            continue;
         }
      }
      if (n < out_cap) {
         out_spans[n].offset = uat_start;
         out_spans[n].length = uat_end - uat_start;
         n++;
      } else {
         /* Output array full: extend last span conservatively so no dirty page
          * is ever dropped. */
         out_spans[n - 1u].length = uat_end - out_spans[n - 1u].offset;
      }
   }
   return n;
}
