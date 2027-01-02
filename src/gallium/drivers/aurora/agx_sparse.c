/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "agx_sparse.h"
#include "agx_state.h"

#include "aurora/genxml/agx3_cmdstream.h"
#include "aurora/layout/layout.h"
#include "aurora/lib/agx_bo.h"
#include "aurora/lib/agx_chip.h"
#include "aurora/lib/agx_device.h"
#include "drm-uapi/asahi_drm.h"
#include "util/bitscan.h"
#include "util/format/u_format.h"
#include "util/u_math.h"
#include "util/u_memory.h"

#define AGX_SPARSE_SSTT_STREAM_PADDING 2048u
#define AGX_SPARSE_MAX_BIND_OPS        512u

static struct agx_bo *
sparse_ensure_fill_bo_locked(struct agx_screen *screen)
{
   struct agx_sparse_screen *s = &screen->sparse;
   if (s->fill_bo)
      return s->fill_bo;

   struct agx_device *dev = &screen->dev;
   struct agx_bo *bo = agx_bo_create(dev, AIL_PAGESIZE, AIL_PAGESIZE,
                                     AGX_BO_ZERO_ON_REUSE, "Sparse zero fill");
   if (!bo)
      return NULL;

   void *map = agx_bo_map(bo);
   if (!map) {
      agx_bo_unreference(dev, bo);
      return NULL;
   }
   memset(map, 0, AIL_PAGESIZE);
   s->fill_bo = bo;
   return bo;
}

static struct agx_bo *
sparse_ensure_fill_bo(struct agx_screen *screen)
{
   struct agx_sparse_screen *s = &screen->sparse;
   simple_mtx_lock(&s->lock);
   struct agx_bo *bo = sparse_ensure_fill_bo_locked(screen);
   simple_mtx_unlock(&s->lock);
   return bo;
}

struct agx_bo *
agx_sparse_ensure_sstt_flush_bo(struct agx_screen *screen)
{
   struct agx_device *dev = &screen->dev;
   if (!agx_sparse_map_scheme(dev))
      return NULL;

   struct agx_sparse_screen *s = &screen->sparse;
   simple_mtx_lock(&s->lock);
   if (s->sstt_flush_bo) {
      struct agx_bo *bo = s->sstt_flush_bo;
      simple_mtx_unlock(&s->lock);
      return bo;
   }

   struct agx_bo *bo =
      agx_bo_create(dev, AIL_PAGESIZE, AIL_PAGESIZE, 0, "Sparse SSTT flush");
   if (!bo) {
      simple_mtx_unlock(&s->lock);
      return NULL;
   }

   uint8_t *map = agx_bo_map(bo);
   uint8_t record[AGX3_CDM_SSTT_FLUSH_INVALIDATE_SIZE];
   if (!map || !agx3_cdm_sstt_flush_invalidate_pack(dev->chip, record)) {
      agx_bo_unreference(dev, bo);
      simple_mtx_unlock(&s->lock);
      return NULL;
   }

   memcpy(map, record, sizeof(record));
   if (!agx3_cdm_stream_terminate_pack(dev->chip, map + sizeof(record))) {
      agx_bo_unreference(dev, bo);
      simple_mtx_unlock(&s->lock);
      return NULL;
   }

   const size_t len = sizeof(record) + AGX3_CDM_STREAM_TERMINATE_SIZE;
   memset(map + len, 0, AGX_SPARSE_SSTT_STREAM_PADDING);
   s->sstt_flush_bo = bo;
   simple_mtx_unlock(&s->lock);
   return bo;
}

void
agx_sparse_screen_init(struct agx_screen *screen)
{
   struct agx_sparse_screen *s = &screen->sparse;
   memset(s, 0, sizeof(*s));
   simple_mtx_init(&s->lock, mtx_plain);
   s->initialized = true;
}

void
agx_sparse_screen_finish(struct agx_screen *screen)
{
   struct agx_sparse_screen *s = &screen->sparse;
   struct agx_device *dev = &screen->dev;
   if (!s->initialized)
      return;

   if (s->fill_bo) {
      agx_bo_unreference(dev, s->fill_bo);
      s->fill_bo = NULL;
   }
   if (s->sstt_flush_bo) {
      agx_bo_unreference(dev, s->sstt_flush_bo);
      s->sstt_flush_bo = NULL;
   }

   simple_mtx_destroy(&s->lock);
   s->initialized = false;
}

static int
sparse_exec_bind_ops(struct agx_device *dev, struct drm_asahi_gem_bind_op *ops,
                     uint32_t count)
{
   if (!count)
      return 0;

   return dev->ops.bo_bind(dev, ops, count);
}

static bool
sparse_bind_fill_range(struct agx_screen *screen, struct agx_va *va,
                       uint64_t offset_B, uint64_t size_B)
{
   struct agx_device *dev = &screen->dev;
   if (!size_B)
      return true;

   /* On chips with measured soft-fault sparse unmapped alias, leaving
    * uncommitted pages unmapped gives strict residency (reads return 0 and
    * writes are dropped without polluting a shared fill page). */
   if (agx_sparse_unmapped_alias(dev))
      return true;

   struct agx_bo *fill = sparse_ensure_fill_bo(screen);
   if (!fill)
      return false;

   const uint32_t fill_flags = agx_fill_bind_flags(dev);
   const uint32_t bind_flags =
      DRM_ASAHI_BIND_READ | DRM_ASAHI_BIND_WRITE | fill_flags;

   if (fill_flags) {
      /* Single ioctl aliases the 16 KiB zero page across the entire range. */
      return agx_bo_bind(dev, fill, va->addr + offset_B, size_B, 0,
                         bind_flags) == 0;
   }

   /* Fallback without BIND_SINGLE_PAGE: batch per-page bind ops. */
   struct drm_asahi_gem_bind_op ops[AGX_SPARSE_MAX_BIND_OPS];
   uint32_t nops = 0;
   for (uint64_t off = 0; off < size_B; off += AIL_PAGESIZE) {
      ops[nops++] = (struct drm_asahi_gem_bind_op){
         .flags = DRM_ASAHI_BIND_READ | DRM_ASAHI_BIND_WRITE,
         .handle = fill->uapi_handle,
         .offset = 0,
         .range = AIL_PAGESIZE,
         .addr = va->addr + offset_B + off,
      };
      if (nops == AGX_SPARSE_MAX_BIND_OPS) {
         if (sparse_exec_bind_ops(dev, ops, nops) != 0)
            return false;
         nops = 0;
      }
   }
   return sparse_exec_bind_ops(dev, ops, nops) == 0;
}

static bool
sparse_alloc_page_locked(struct agx_device *dev,
                         struct agx_sparse_resource *sp,
                         uint16_t *slab_idx_out, uint16_t *page_in_slab_out)
{
   struct agx_sparse_slab *slabs = sp->slabs.data;
   const unsigned nslabs =
      util_dynarray_num_elements(&sp->slabs, struct agx_sparse_slab);

   unsigned empty_slot = UINT32_MAX;
   for (unsigned i = 0; i < nslabs; ++i) {
      if (!slabs[i].bo) {
         if (empty_slot == UINT32_MAX)
            empty_slot = i;
         continue;
      }
      if (slabs[i].used_pages >= slabs[i].nr_pages)
         continue;

      for (unsigned w = 0; w < 2; ++w) {
         uint64_t free_bits = ~slabs[i].used_mask[w];
         unsigned base = w * 64;
         if (base >= slabs[i].nr_pages)
            break;
         if (slabs[i].nr_pages - base < 64)
            free_bits &= (UINT64_C(1) << (slabs[i].nr_pages - base)) - 1;
         if (!free_bits)
            continue;

         unsigned bit = ffsll(free_bits) - 1;
         slabs[i].used_mask[w] |= UINT64_C(1) << bit;
         slabs[i].used_pages++;
         *slab_idx_out = (uint16_t)i;
         *page_in_slab_out = (uint16_t)(base + bit);
         return true;
      }
   }

   /* Need a new slab BO. */
   if (empty_slot == UINT32_MAX && nslabs >= AGX_SPARSE_PAGE_UNMAPPED)
      return false;

   const uint32_t nr_pages = sp->slab_pages;
   struct agx_bo *bo = agx_bo_create(dev, (size_t)nr_pages * AIL_PAGESIZE,
                                     AIL_PAGESIZE, AGX_BO_ZERO_ON_REUSE,
                                     "Sparse slab");
   if (!bo)
      return false;

   void *map = agx_bo_map(bo);
   if (!map) {
      agx_bo_unreference(dev, bo);
      return false;
   }

   struct agx_sparse_slab slab = {
      .bo = bo,
      .map = map,
      .nr_pages = nr_pages,
      .used_pages = 1,
      .used_mask = {1, 0},
   };

   unsigned idx;
   if (empty_slot != UINT32_MAX) {
      idx = empty_slot;
      slabs[idx] = slab;
   } else {
      idx = nslabs;
      util_dynarray_append(&sp->slabs, slab);
   }

   *slab_idx_out = (uint16_t)idx;
   *page_in_slab_out = 0;
   return true;
}

static void
sparse_free_page_locked(struct agx_device *dev, struct agx_sparse_resource *sp,
                        uint16_t slab_idx, uint16_t page_in_slab)
{
   struct agx_sparse_slab *slabs = sp->slabs.data;
   struct agx_sparse_slab *slab = &slabs[slab_idx];
   assert(slab->bo && page_in_slab < slab->nr_pages);

   unsigned w = page_in_slab / 64;
   unsigned bit = page_in_slab % 64;
   assert(slab->used_mask[w] & (UINT64_C(1) << bit));
   slab->used_mask[w] &= ~(UINT64_C(1) << bit);
   slab->used_pages--;

   if (slab->used_pages == 0) {
      agx_bo_unreference(dev, slab->bo);
      slab->bo = NULL;
      slab->map = NULL;
      slab->used_mask[0] = slab->used_mask[1] = 0;
   }
}

static void
sparse_update_sstt_page(struct agx_resource *rsrc, uint32_t page, bool enabled,
                        bool *sstt_updated)
{
   struct agx_sparse_resource *sp = rsrc->sparse;
   if (!sp->sparse_map)
      return;

   const struct ail_layout *layout = &rsrc->layout;
   const uint64_t layer_stride_page =
      ail_bytes_to_pages(layout->layer_stride_B);
   if (!layer_stride_page)
      return;

   const uint64_t z = page / layer_stride_page;
   if (z >= layout->depth_px)
      return;

   const uint64_t page_in_layer = page % layer_stride_page;
   const uint64_t idx = ail_page_to_sparse_index_el(layout, z, page_in_layer);

   uint32_t packed = 0;
   agx_pack(&packed, SPARSE_BLOCK, cfg) {
      cfg.enabled = enabled;
      cfg.unknown = enabled;
      if (enabled)
         cfg.address = sp->va->addr + (uint64_t)page * AIL_PAGESIZE;
   }

   uint32_t *map = agx_bo_map(sp->sparse_map);
   if (enabled || map[idx] != packed) {
      map[idx] = packed;
      if (sstt_updated)
         *sstt_updated = true;
   }
}

static bool
sparse_commit_page_range_locked(struct agx_screen *screen,
                                struct agx_resource *rsrc,
                                uint32_t start_page, uint32_t end_page,
                                bool commit, bool *sstt_updated)
{
   struct agx_device *dev = &screen->dev;
   struct agx_sparse_resource *sp = rsrc->sparse;

   if (start_page >= sp->nr_pages)
      return true;
   end_page = MIN2(end_page, sp->nr_pages);
   if (start_page >= end_page)
      return true;

   struct drm_asahi_gem_bind_op ops[AGX_SPARSE_MAX_BIND_OPS];
   uint32_t nops = 0;

   if (commit) {
      uint32_t committed_end = start_page;
      uint32_t batch_first = start_page;
      uint32_t pending_pages[AGX_SPARSE_MAX_BIND_OPS];
      uint32_t npending = 0;

      for (uint32_t p = start_page; p < end_page; ++p) {
         if (sp->pages[p].slab_idx != AGX_SPARSE_PAGE_UNMAPPED)
            continue;

         uint16_t slab_idx = 0, page_in_slab = 0;
         if (!sparse_alloc_page_locked(dev, sp, &slab_idx, &page_in_slab)) {
            if (nops) {
               if (sparse_exec_bind_ops(dev, ops, nops) == 0) {
                  committed_end = p;
               } else {
                  for (uint32_t j = 0; j < npending; ++j) {
                     uint32_t up = pending_pages[j];
                     sparse_free_page_locked(dev, sp, sp->pages[up].slab_idx,
                                             sp->pages[up].page_in_slab);
                     sp->pages[up].slab_idx = AGX_SPARSE_PAGE_UNMAPPED;
                     sp->pages[up].page_in_slab = 0;
                  }
               }
            }
            if (sp->sparse_map) {
               for (uint32_t q = start_page; q < committed_end; ++q)
                  if (sp->pages[q].slab_idx != AGX_SPARSE_PAGE_UNMAPPED)
                     sparse_update_sstt_page(rsrc, q, true, sstt_updated);
            }
            return false;
         }

         struct agx_sparse_slab *slab =
            util_dynarray_element(&sp->slabs, struct agx_sparse_slab, slab_idx);
         memset((uint8_t *)slab->map + (size_t)page_in_slab * AIL_PAGESIZE, 0,
                AIL_PAGESIZE);

         const uint64_t bo_off = (uint64_t)page_in_slab * AIL_PAGESIZE;
         const uint64_t va_addr = sp->va->addr + (uint64_t)p * AIL_PAGESIZE;

         /* Coalesce contiguous pages in the same slab into one bind op. */
         bool coalesced =
            nops > 0 && ops[nops - 1].handle == slab->bo->uapi_handle &&
            ops[nops - 1].offset + ops[nops - 1].range == bo_off &&
            ops[nops - 1].addr + ops[nops - 1].range == va_addr;
         if (!coalesced &&
             (nops == AGX_SPARSE_MAX_BIND_OPS ||
              npending == ARRAY_SIZE(pending_pages))) {
            if (sparse_exec_bind_ops(dev, ops, nops) != 0) {
               sparse_free_page_locked(dev, sp, slab_idx, page_in_slab);
               for (uint32_t j = 0; j < npending; ++j) {
                  uint32_t up = pending_pages[j];
                  sparse_free_page_locked(dev, sp, sp->pages[up].slab_idx,
                                          sp->pages[up].page_in_slab);
                  sp->pages[up].slab_idx = AGX_SPARSE_PAGE_UNMAPPED;
                  sp->pages[up].page_in_slab = 0;
               }
               if (sp->sparse_map) {
                  for (uint32_t q = start_page; q < committed_end; ++q)
                     if (sp->pages[q].slab_idx != AGX_SPARSE_PAGE_UNMAPPED)
                        sparse_update_sstt_page(rsrc, q, true, sstt_updated);
               }
               return false;
            }
            committed_end = p;
            batch_first = p;
            nops = 0;
            npending = 0;
         } else if (coalesced && npending == ARRAY_SIZE(pending_pages)) {
            if (sparse_exec_bind_ops(dev, ops, nops) != 0) {
               sparse_free_page_locked(dev, sp, slab_idx, page_in_slab);
               for (uint32_t j = 0; j < npending; ++j) {
                  uint32_t up = pending_pages[j];
                  sparse_free_page_locked(dev, sp, sp->pages[up].slab_idx,
                                          sp->pages[up].page_in_slab);
                  sp->pages[up].slab_idx = AGX_SPARSE_PAGE_UNMAPPED;
                  sp->pages[up].page_in_slab = 0;
               }
               if (sp->sparse_map) {
                  for (uint32_t q = start_page; q < committed_end; ++q)
                     if (sp->pages[q].slab_idx != AGX_SPARSE_PAGE_UNMAPPED)
                        sparse_update_sstt_page(rsrc, q, true, sstt_updated);
               }
               return false;
            }
            committed_end = p;
            batch_first = p;
            nops = 0;
            npending = 0;
            coalesced = false;
         }

         sp->pages[p].slab_idx = slab_idx;
         sp->pages[p].page_in_slab = page_in_slab;
         pending_pages[npending++] = p;

         if (coalesced) {
            ops[nops - 1].range += AIL_PAGESIZE;
         } else {
            ops[nops++] = (struct drm_asahi_gem_bind_op){
               .flags = DRM_ASAHI_BIND_READ | DRM_ASAHI_BIND_WRITE,
               .handle = slab->bo->uapi_handle,
               .offset = bo_off,
               .range = AIL_PAGESIZE,
               .addr = va_addr,
            };
         }
      }

      if (nops && sparse_exec_bind_ops(dev, ops, nops) != 0) {
         for (uint32_t j = 0; j < npending; ++j) {
            uint32_t up = pending_pages[j];
            sparse_free_page_locked(dev, sp, sp->pages[up].slab_idx,
                                    sp->pages[up].page_in_slab);
            sp->pages[up].slab_idx = AGX_SPARSE_PAGE_UNMAPPED;
            sp->pages[up].page_in_slab = 0;
         }
         if (sp->sparse_map) {
            for (uint32_t q = start_page; q < batch_first; ++q)
               if (sp->pages[q].slab_idx != AGX_SPARSE_PAGE_UNMAPPED)
                  sparse_update_sstt_page(rsrc, q, true, sstt_updated);
         }
         return false;
      }

      if (sp->sparse_map) {
         for (uint32_t p = start_page; p < end_page; ++p)
            sparse_update_sstt_page(rsrc, p, true, sstt_updated);
      }
      return true;
   }

   /* Uncommit: unbind or rebind to fill page, clear SSTT, then release slabs. */
   const bool use_unbind = agx_sparse_unmapped_alias(dev);
   struct agx_bo *fill = use_unbind ? NULL : sparse_ensure_fill_bo(screen);
   if (!use_unbind && !fill)
      return false;

   const uint32_t fill_flags = use_unbind ? 0 : agx_fill_bind_flags(dev);

   for (uint32_t p = start_page; p < end_page; ++p) {
      if (sp->pages[p].slab_idx == AGX_SPARSE_PAGE_UNMAPPED)
         continue;

      const uint64_t va_addr = sp->va->addr + (uint64_t)p * AIL_PAGESIZE;
      const bool can_coalesce = use_unbind || fill_flags != 0;

      if (nops > 0 && can_coalesce &&
          ops[nops - 1].addr + ops[nops - 1].range == va_addr) {
         ops[nops - 1].range += AIL_PAGESIZE;
      } else {
         if (nops == AGX_SPARSE_MAX_BIND_OPS) {
            if (sparse_exec_bind_ops(dev, ops, nops) != 0)
               return false;
            nops = 0;
         }
         ops[nops++] = (struct drm_asahi_gem_bind_op){
            .flags = use_unbind
                        ? DRM_ASAHI_BIND_UNBIND
                        : (DRM_ASAHI_BIND_READ | DRM_ASAHI_BIND_WRITE |
                           fill_flags),
            .handle = use_unbind ? 0 : fill->uapi_handle,
            .offset = 0,
            .range = AIL_PAGESIZE,
            .addr = va_addr,
         };
      }
   }

   if (nops && sparse_exec_bind_ops(dev, ops, nops) != 0)
      return false;

   for (uint32_t p = start_page; p < end_page; ++p) {
      if (sp->pages[p].slab_idx == AGX_SPARSE_PAGE_UNMAPPED)
         continue;
      if (sp->sparse_map)
         sparse_update_sstt_page(rsrc, p, false, sstt_updated);
      sparse_free_page_locked(dev, sp, sp->pages[p].slab_idx,
                              sp->pages[p].page_in_slab);
      sp->pages[p].slab_idx = AGX_SPARSE_PAGE_UNMAPPED;
      sp->pages[p].page_in_slab = 0;
   }

   return true;
}

bool
agx_sparse_commit_levels_from(struct agx_screen *screen,
                              struct agx_resource *rsrc, unsigned first_level)
{
   struct agx_sparse_resource *sp = rsrc->sparse;
   if (!sp || rsrc->base.b.target == PIPE_BUFFER)
      return true;

   const struct ail_layout *layout = &rsrc->layout;
   if (first_level >= layout->levels)
      return true;

   bool sstt_updated = false;
   bool ok = true;

   simple_mtx_lock(&sp->lock);
   const uint64_t start_off_B = layout->level_offsets_B[first_level];
   const uint64_t end_off_B = layout->layer_stride_B;
   if (end_off_B > start_off_B) {
      const uint32_t start_in_layer =
         (uint32_t)(start_off_B / AIL_PAGESIZE);
      const uint32_t end_in_layer =
         (uint32_t)DIV_ROUND_UP(end_off_B, AIL_PAGESIZE);
      const uint32_t layer_pages =
         (uint32_t)ail_bytes_to_pages(layout->layer_stride_B);
      const unsigned z_count =
         layout->mipmapped_z ? u_minify(layout->depth_px, first_level)
                             : layout->depth_px;

      for (unsigned z = 0; z < z_count && ok; ++z) {
         uint32_t base = z * layer_pages;
         ok = sparse_commit_page_range_locked(screen, rsrc,
                                              base + start_in_layer,
                                              base + end_in_layer, true,
                                              &sstt_updated);
      }
   }
   simple_mtx_unlock(&sp->lock);

   if (sstt_updated) {
      agx_sparse_ensure_sstt_flush_bo(screen);
      p_atomic_inc(&screen->sparse.sstt_gen);
   }

   for (unsigned l = first_level; l < layout->levels; ++l)
      agx_resource_set_valid(rsrc, l);

   return ok;
}

bool
agx_sparse_resource_init(struct agx_screen *screen, struct agx_resource *rsrc)
{
   struct agx_device *dev = &screen->dev;
   const bool is_buffer = rsrc->base.b.target == PIPE_BUFFER;

   if (!agx_chip_has_sparse_binding(dev->chip) || dev->is_virtio)
      return false;

   uint64_t va_size_B = align64(MAX2(rsrc->layout.size_B, (uint64_t)AIL_PAGESIZE),
                                AIL_PAGESIZE);
   if (va_size_B / AIL_PAGESIZE > UINT32_MAX)
      return false;

   struct agx_sparse_resource *sp = CALLOC_STRUCT(agx_sparse_resource);
   if (!sp)
      return false;

   simple_mtx_init(&sp->lock, mtx_plain);
   sp->slabs = UTIL_DYNARRAY_INIT;
   sp->nr_pages = (uint32_t)(va_size_B / AIL_PAGESIZE);
   sp->slab_pages = CLAMP(util_next_power_of_two(sp->nr_pages), 16u,
                          AGX_SPARSE_SLAB_MAX_PAGES);

   sp->pages = malloc((size_t)sp->nr_pages * sizeof(*sp->pages));
   if (!sp->pages)
      goto fail;
   for (uint32_t i = 0; i < sp->nr_pages; ++i) {
      sp->pages[i].slab_idx = AGX_SPARSE_PAGE_UNMAPPED;
      sp->pages[i].page_in_slab = 0;
   }

   sp->va = agx_va_alloc(dev, va_size_B, AIL_PAGESIZE, AGX_VA_SPARSE_ALIAS, 0);
   if (!sp->va)
      goto fail;

   if (!sparse_bind_fill_range(screen, sp->va, 0, va_size_B))
      goto fail;

   if (!is_buffer) {
      size_t sstt_size = align64(MAX2(rsrc->layout.sparse_table_size_B,
                                      (uint64_t)AIL_PAGESIZE),
                                 AIL_PAGESIZE);
      sp->sparse_map = agx_bo_create(dev, sstt_size, AIL_PAGESIZE,
                                     AGX_BO_ZERO_ON_REUSE, "Sparse SSTT");
      if (!sp->sparse_map)
         goto fail;
      void *smap = agx_bo_map(sp->sparse_map);
      if (!smap)
         goto fail;
      memset(smap, 0, sstt_size);
   }

   /* Tiny 1-page anchor BO keeps existing batch hazard/writer tracking intact
    * without allocating physical memory for the full virtual resource. */
   rsrc->bo = agx_bo_create(dev, AIL_PAGESIZE, AIL_PAGESIZE, 0, "Sparse anchor");
   if (!rsrc->bo)
      goto fail;

   rsrc->base.b.flags |= PIPE_RESOURCE_FLAG_UNMAPPABLE;
   rsrc->sparse = sp;

   if (!is_buffer) {
      int vpage_x = 0, vpage_y = 0, vpage_z = 0;
      const unsigned hw_sparse =
         MIN2(rsrc->layout.mip_tail_first_lod, rsrc->base.b.last_level + 1);
      unsigned nr_sparse = hw_sparse;

      if (agx_get_sparse_texture_virtual_page_size(
             &screen->pscreen, rsrc->base.b.target,
             rsrc->base.b.nr_samples > 1, rsrc->base.b.format, 0, 1, &vpage_x,
             &vpage_y, &vpage_z) > 0 &&
          vpage_x > 0 && vpage_y > 0) {
         nr_sparse = 0;
         for (unsigned l = 0; l < hw_sparse; ++l) {
            if (u_minify(rsrc->base.b.width0, l) < (unsigned)vpage_x ||
                u_minify(rsrc->base.b.height0, l) < (unsigned)vpage_y)
               break;
            nr_sparse = l + 1;
         }
      }

      rsrc->base.b.nr_sparse_levels = nr_sparse;
      if (rsrc->base.b.nr_sparse_levels < rsrc->layout.levels) {
         if (!agx_sparse_commit_levels_from(screen, rsrc,
                                            rsrc->base.b.nr_sparse_levels))
            goto fail_post;
      }
   }

   return true;

fail_post:
   agx_sparse_resource_destroy(screen, rsrc);
   agx_bo_unreference(dev, rsrc->bo);
   rsrc->bo = NULL;
   return false;

fail:
   if (sp->sparse_map)
      agx_bo_unreference(dev, sp->sparse_map);
   if (sp->va)
      agx_va_free(dev, sp->va, true);
   free(sp->pages);
   util_dynarray_fini(&sp->slabs);
   simple_mtx_destroy(&sp->lock);
   FREE(sp);
   return false;
}

void
agx_sparse_resource_destroy(struct agx_screen *screen,
                            struct agx_resource *rsrc)
{
   struct agx_sparse_resource *sp = rsrc->sparse;
   if (!sp)
      return;

   struct agx_device *dev = &screen->dev;
   rsrc->sparse = NULL;

   /* Unmap entire VA before releasing backing slab BOs. */
   if (sp->va)
      agx_va_free(dev, sp->va, true);

   if (sp->sparse_map)
      agx_bo_unreference(dev, sp->sparse_map);

   util_dynarray_foreach(&sp->slabs, struct agx_sparse_slab, slab) {
      if (slab->bo)
         agx_bo_unreference(dev, slab->bo);
   }
   util_dynarray_fini(&sp->slabs);
   free(sp->pages);
   simple_mtx_destroy(&sp->lock);
   FREE(sp);
}

int
agx_get_sparse_texture_virtual_page_size(struct pipe_screen *pscreen,
                                         enum pipe_texture_target target,
                                         bool multi_sample,
                                         enum pipe_format format,
                                         unsigned offset, unsigned size,
                                         int *x, int *y, int *z)
{
   struct agx_device *dev = agx_device(pscreen);

   if (!agx_chip_has_sparse_binding(dev->chip) || dev->is_virtio)
      return 0;

   switch (target) {
   case PIPE_TEXTURE_2D:
   case PIPE_TEXTURE_RECT:
   case PIPE_TEXTURE_CUBE:
   case PIPE_TEXTURE_2D_ARRAY:
   case PIPE_TEXTURE_CUBE_ARRAY:
      break;
   case PIPE_TEXTURE_3D:
      if (multi_sample || !agx_chip_has_sparse_residency_3d(dev->chip))
         return 0;
      break;
   default:
      return 0;
   }

   if (multi_sample && !agx_chip_has_sparse_residency_msaa(dev->chip))
      return 0;

   if ((unsigned)format >= PIPE_FORMAT_COUNT ||
       util_format_get_num_planes(format) > 1)
      return 0;

   /* Determine physical element blocksize used by AIL. Combined depth+stencil
    * lowers via u_transfer_helper to Z32_FLOAT (64x64) + S8_UINT (128x128);
    * reporting 128x128 covers 1 stencil tile and 4 depth tiles cleanly. */
   unsigned bs = 0;
   if (format == PIPE_FORMAT_Z24_UNORM_S8_UINT ||
       format == PIPE_FORMAT_Z32_FLOAT_S8X24_UINT) {
      bs = 1;
   } else if (format == PIPE_FORMAT_Z24X8_UNORM) {
      bs = 4;
   } else {
      enum pipe_format tex_fmt =
         format == PIPE_FORMAT_X24S8_UINT ? PIPE_FORMAT_S8_UINT : format;
      if (!ail_is_valid_pixel_format(tex_fmt) ||
          tex_fmt == PIPE_FORMAT_R64_UINT ||
          tex_fmt == PIPE_FORMAT_R64_SINT)
         return 0;

      struct ail_pixel_format_entry ent = ail_pixel_format[tex_fmt];
      if (ent.channels == AGX_CHANNELS_R32G32B32_EMULATED ||
          util_format_is_luminance(tex_fmt) ||
          util_format_is_alpha(tex_fmt) ||
          util_format_is_luminance_alpha(tex_fmt) ||
          util_format_is_intensity(tex_fmt))
         return 0;

      bs = util_format_get_blocksize(tex_fmt);
   }

   if (!util_is_power_of_two_nonzero(bs) || bs > 16)
      return 0;

   if (size == 0)
      return 1;
   if (offset != 0)
      return 0;

   /* Report standard 64 KiB 2D virtual page sizes (2x2 of AGX's 16 KiB
    * hardware tiles), matching GL_ARB_sparse_texture2 and Borealis. For
    * multi_sample, 2x and 4x MSAA tile sizes divide this size evenly (8 or 16
    * hardware tiles per virtual page). */
   struct ail_tile tile = ail_get_max_tile_size(bs);
   if (x)
      *x = tile.width_el * 2 * util_format_get_blockwidth(format);
   if (y)
      *y = tile.height_el * 2 * util_format_get_blockheight(format);
   if (z)
      *z = 1;

   return 1;
}

bool
agx_resource_commit(struct pipe_context *pctx, struct pipe_resource *prsrc,
                    unsigned level, struct pipe_box *box, bool commit)
{
   struct agx_context *ctx = agx_context(pctx);
   struct agx_screen *screen = agx_screen(pctx->screen);
   struct agx_resource *rsrc = agx_resource(prsrc);
   struct agx_sparse_resource *sp = rsrc->sparse;

   if (!sp || !box)
      return false;

   /* Serialize VM/SSTT changes against any in-flight GPU work touching rsrc. */
   agx_sync_writer(ctx, rsrc, "Sparse resource commit");
   agx_sync_readers(ctx, rsrc, "Sparse resource commit");

   if (prsrc->target == PIPE_BUFFER) {
      if (box->x < 0 || box->width < 0)
         return false;
      if (box->width == 0)
         return true;

      uint64_t start_B = (uint64_t)box->x;
      uint64_t end_B = start_B + (uint64_t)box->width;
      uint32_t start_page = (uint32_t)(start_B / AIL_PAGESIZE);
      uint32_t end_page = (uint32_t)DIV_ROUND_UP(end_B, AIL_PAGESIZE);

      simple_mtx_lock(&sp->lock);
      bool ok = sparse_commit_page_range_locked(screen, rsrc, start_page,
                                                end_page, commit, NULL);
      simple_mtx_unlock(&sp->lock);

      if (ok && commit) {
         agx_valid_buffer_range_add(rsrc, (unsigned)box->x,
                                    (unsigned)MIN2(end_B, (uint64_t)prsrc->width0));
         agx_resource_set_valid(rsrc, 0);
      }
      return ok;
   }

   /* Texture commitment */
   if (level >= rsrc->layout.levels)
      return false;

   /* Mip tail is always resident from creation. */
   if (level >= prsrc->nr_sparse_levels) {
      if (rsrc->separate_stencil)
         return agx_resource_commit(pctx, &rsrc->separate_stencil->base.b,
                                    level, box, commit);
      return true;
   }

   if (box->x < 0 || box->y < 0 || box->z < 0)
      return false;
   if (box->width <= 0 || box->height <= 0 || box->depth <= 0)
      return true;

   const struct ail_layout *layout = &rsrc->layout;
   const unsigned bw = util_format_get_blockwidth(layout->format);
   const unsigned bh = util_format_get_blockheight(layout->format);
   const struct ail_tile tile = layout->tilesize_el[level];
   const unsigned tile_w_px = tile.width_el * bw;
   const unsigned tile_h_px = tile.height_el * bh;

   const unsigned level_w_px = u_minify(layout->width_px, level);
   const unsigned level_h_px = u_minify(layout->height_px, level);
   const unsigned tiles_x =
      DIV_ROUND_UP(DIV_ROUND_UP(level_w_px, bw), tile.width_el);
   const unsigned tiles_y =
      DIV_ROUND_UP(DIV_ROUND_UP(level_h_px, bh), tile.height_el);

   const unsigned tx0 = (unsigned)box->x / tile_w_px;
   const unsigned tx1 =
      MIN2(tiles_x, DIV_ROUND_UP((unsigned)(box->x + box->width), tile_w_px));
   const unsigned ty0 = (unsigned)box->y / tile_h_px;
   const unsigned ty1 =
      MIN2(tiles_y, DIV_ROUND_UP((unsigned)(box->y + box->height), tile_h_px));
   const unsigned max_z =
      layout->mipmapped_z ? u_minify(layout->depth_px, level) : layout->depth_px;
   const unsigned z0 = (unsigned)box->z;
   const unsigned z1 = MIN2(max_z, (unsigned)(box->z + box->depth));

   if (tx0 >= tx1 || ty0 >= ty1 || z0 >= z1)
      return true;

   bool sstt_updated = false;
   bool ok = true;

   simple_mtx_lock(&sp->lock);
   for (unsigned z = z0; z < z1 && ok; ++z) {
      for (unsigned ty = ty0; ty < ty1 && ok; ++ty) {
         uint64_t row_start_B = ail_get_twiddled_block_B(
            layout, level, tx0 * tile_w_px, ty * tile_h_px, z);
         uint32_t p0 = (uint32_t)ail_bytes_to_pages(row_start_B);
         uint32_t p1 = p0 + (tx1 - tx0);
         ok = sparse_commit_page_range_locked(screen, rsrc, p0, p1, commit,
                                              &sstt_updated);
      }
   }
   simple_mtx_unlock(&sp->lock);

   if (sstt_updated) {
      agx_sparse_ensure_sstt_flush_bo(screen);
      p_atomic_inc(&screen->sparse.sstt_gen);
   }

   if (ok && commit)
      agx_resource_set_valid(rsrc, level);

   if (ok && rsrc->separate_stencil)
      ok = agx_resource_commit(pctx, &rsrc->separate_stencil->base.b, level,
                               box, commit);

   return ok;
}

static void *
sparse_page_cpu_locked(struct agx_sparse_resource *sp, uint32_t page)
{
   if (page >= sp->nr_pages ||
       sp->pages[page].slab_idx == AGX_SPARSE_PAGE_UNMAPPED)
      return NULL;

   struct agx_sparse_slab *slab = util_dynarray_element(
      &sp->slabs, struct agx_sparse_slab, sp->pages[page].slab_idx);
   if (!slab->bo || !slab->map)
      return NULL;

   return (uint8_t *)slab->map +
          (size_t)sp->pages[page].page_in_slab * AIL_PAGESIZE;
}

static void
sparse_cpu_transfer_box(struct agx_resource *rsrc, unsigned level,
                        const struct pipe_box *box, void *linear_buf,
                        unsigned linear_stride, uintptr_t linear_layer_stride,
                        bool write)
{
   struct agx_sparse_resource *sp = rsrc->sparse;
   const struct ail_layout *layout = &rsrc->layout;
   const unsigned bw = util_format_get_blockwidth(layout->format);
   const unsigned bh = util_format_get_blockheight(layout->format);
   const unsigned bs = util_format_get_blocksize(layout->format);

   simple_mtx_lock(&sp->lock);

   if (level >= layout->mip_tail_first_lod) {
      /* Mip tail is small (<= a few pages per layer) and fully resident.
       * Copy the layer's tail pages into a tiny contiguous scratch buffer. */
      const uint64_t lvl_off_B = layout->level_offsets_B[level];
      const uint64_t lvl_size_B = ail_get_level_size_B(layout, level);
      const uint64_t start_page_in_layer = lvl_off_B / AIL_PAGESIZE;
      const uint64_t end_page_in_layer =
         DIV_ROUND_UP(lvl_off_B + lvl_size_B, AIL_PAGESIZE);
      const size_t tmp_size =
         (size_t)(end_page_in_layer - start_page_in_layer) * AIL_PAGESIZE;
      const size_t in_tmp_off = (size_t)(lvl_off_B - start_page_in_layer * AIL_PAGESIZE);
      const uint32_t layer_pages =
         (uint32_t)ail_bytes_to_pages(layout->layer_stride_B);

      uint8_t *tmp = malloc(tmp_size);
      if (!tmp) {
         simple_mtx_unlock(&sp->lock);
         return;
      }

      for (int z = 0; z < box->depth; ++z) {
         const uint32_t base_p =
            (uint32_t)(box->z + z) * layer_pages + (uint32_t)start_page_in_layer;
         for (uint32_t i = 0; i < (uint32_t)(end_page_in_layer - start_page_in_layer); ++i) {
            void *pcpu = sparse_page_cpu_locked(sp, base_p + i);
            if (pcpu)
               memcpy(tmp + (size_t)i * AIL_PAGESIZE, pcpu, AIL_PAGESIZE);
            else
               memset(tmp + (size_t)i * AIL_PAGESIZE, 0, AIL_PAGESIZE);
         }

         uint8_t *lin = (uint8_t *)linear_buf + linear_layer_stride * z;
         if (write) {
            ail_tile(tmp + in_tmp_off, lin, layout, level, linear_stride,
                     box->x, box->y, box->width, box->height);
            for (uint32_t i = 0; i < (uint32_t)(end_page_in_layer - start_page_in_layer); ++i) {
               void *pcpu = sparse_page_cpu_locked(sp, base_p + i);
               if (pcpu)
                  memcpy(pcpu, tmp + (size_t)i * AIL_PAGESIZE, AIL_PAGESIZE);
            }
         } else {
            ail_detile(tmp + in_tmp_off, lin, layout, level, linear_stride,
                       box->x, box->y, box->width, box->height);
         }
      }

      free(tmp);
      simple_mtx_unlock(&sp->lock);
      return;
   }

   /* Sparse level (< mip_tail_first_lod): each 16 KiB page is one independent
    * tile_w_px x tile_h_px Morton tile. */
   const struct ail_tile tile = layout->tilesize_el[level];
   const unsigned tile_w_px = tile.width_el * bw;
   const unsigned tile_h_px = tile.height_el * bh;

   struct ail_layout tile_layout = {
      .policy = layout->policy,
      .tiling = AIL_TILING_GPU,
      .format = layout->format,
      .width_px = tile_w_px,
      .height_px = tile_h_px,
      .depth_px = 1,
      .levels = 1,
      .sample_count_sa = layout->sample_count_sa,
   };
   ail_make_miptree(&tile_layout);

   const unsigned tx0 = (unsigned)box->x / tile_w_px;
   const unsigned tx1 = DIV_ROUND_UP((unsigned)(box->x + box->width), tile_w_px);
   const unsigned ty0 = (unsigned)box->y / tile_h_px;
   const unsigned ty1 = DIV_ROUND_UP((unsigned)(box->y + box->height), tile_h_px);

   for (int z = 0; z < box->depth; ++z) {
      uint8_t *lin_layer = (uint8_t *)linear_buf + linear_layer_stride * z;
      for (unsigned ty = ty0; ty < ty1; ++ty) {
         const unsigned sub_y0 = MAX2((unsigned)box->y, ty * tile_h_px);
         const unsigned sub_y1 =
            MIN2((unsigned)(box->y + box->height), (ty + 1) * tile_h_px);
         const unsigned local_y = sub_y0 - ty * tile_h_px;
         const unsigned sub_h = sub_y1 - sub_y0;

         for (unsigned tx = tx0; tx < tx1; ++tx) {
            const unsigned sub_x0 = MAX2((unsigned)box->x, tx * tile_w_px);
            const unsigned sub_x1 =
               MIN2((unsigned)(box->x + box->width), (tx + 1) * tile_w_px);
            const unsigned local_x = sub_x0 - tx * tile_w_px;
            const unsigned sub_w = sub_x1 - sub_x0;

            uint64_t off_B = ail_get_twiddled_block_B(
               layout, level, tx * tile_w_px, ty * tile_h_px, box->z + z);
            void *pcpu = sparse_page_cpu_locked(sp, (uint32_t)ail_bytes_to_pages(off_B));

            const unsigned lin_dx_el = (sub_x0 - (unsigned)box->x) / bw;
            const unsigned lin_dy_el = (sub_y0 - (unsigned)box->y) / bh;
            uint8_t *lin = lin_layer + (size_t)lin_dy_el * linear_stride +
                           (size_t)lin_dx_el * bs;

            if (!pcpu) {
               if (!write) {
                  const unsigned rows = DIV_ROUND_UP(sub_h, bh);
                  const size_t row_B = (size_t)DIV_ROUND_UP(sub_w, bw) * bs;
                  for (unsigned r = 0; r < rows; ++r)
                     memset(lin + (size_t)r * linear_stride, 0, row_B);
               }
               continue;
            }

            if (write) {
               ail_tile(pcpu, lin, &tile_layout, 0, linear_stride, local_x,
                        local_y, sub_w, sub_h);
            } else {
               ail_detile(pcpu, lin, &tile_layout, 0, linear_stride, local_x,
                          local_y, sub_w, sub_h);
            }
         }
      }
   }

   simple_mtx_unlock(&sp->lock);
}

void
agx_sparse_cpu_tile_box(struct agx_resource *rsrc, unsigned level,
                        const struct pipe_box *box, const void *src,
                        unsigned src_stride, uintptr_t src_layer_stride)
{
   sparse_cpu_transfer_box(rsrc, level, box, (void *)src, src_stride,
                           src_layer_stride, true);
}

void
agx_sparse_cpu_detile_box(struct agx_resource *rsrc, unsigned level,
                          const struct pipe_box *box, void *dst,
                          unsigned dst_stride, uintptr_t dst_layer_stride)
{
   sparse_cpu_transfer_box(rsrc, level, box, dst, dst_stride, dst_layer_stride,
                           false);
}
