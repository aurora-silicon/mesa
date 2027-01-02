/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <stdbool.h>
#include <stdint.h>
#include "aurora/lib/agx_bo.h"
#include "pipe/p_state.h"
#include "util/simple_mtx.h"
#include "util/u_dynarray.h"

struct agx_context;
struct agx_device;
struct agx_resource;
struct agx_screen;
struct pipe_box;
struct pipe_context;
struct pipe_resource;
struct pipe_screen;

/* Per-screen shared sparse resources (zeroed fill page and SSTT flush stream). */
struct agx_sparse_screen {
   simple_mtx_t lock;
   bool initialized;

   /* Single 16 KiB zero-filled BO aliased across uncommitted sparse pages. */
   struct agx_bo *fill_bo;

   /* 16 KiB CDM stream containing [SSTT_FLUSH_INVALIDATE, STREAM_TERMINATE]
    * for chips with agx_sparse_map_scheme(dev). */
   struct agx_bo *sstt_flush_bo;

   /* Monotonic counter incremented whenever any resource's SSTT changes. */
   uint64_t sstt_gen;
};

#define AGX_SPARSE_SLAB_MAX_PAGES 128u /* 2 MiB at 16 KiB pages */
#define AGX_SPARSE_PAGE_UNMAPPED  UINT16_MAX

struct agx_sparse_slab {
   struct agx_bo *bo;
   void *map;
   uint32_t nr_pages;
   uint32_t used_pages;
   uint64_t used_mask[2]; /* 1 bit per 16 KiB page (up to 128 pages) */
};

struct agx_sparse_page_ref {
   uint16_t slab_idx;
   uint16_t page_in_slab;
};

struct agx_sparse_resource {
   simple_mtx_t lock;
   struct agx_va *va;
   struct agx_bo *sparse_map; /* SSTT BO for sparse textures; NULL for buffers */
   uint32_t nr_pages;
   uint32_t slab_pages;

   struct agx_sparse_page_ref *pages;
   struct util_dynarray slabs; /* struct agx_sparse_slab */
};

void agx_sparse_screen_init(struct agx_screen *screen);
void agx_sparse_screen_finish(struct agx_screen *screen);

struct agx_bo *agx_sparse_ensure_sstt_flush_bo(struct agx_screen *screen);

bool agx_sparse_resource_init(struct agx_screen *screen,
                              struct agx_resource *rsrc);
void agx_sparse_resource_destroy(struct agx_screen *screen,
                                 struct agx_resource *rsrc);
bool agx_sparse_commit_levels_from(struct agx_screen *screen,
                                   struct agx_resource *rsrc,
                                   unsigned first_level);

int agx_get_sparse_texture_virtual_page_size(struct pipe_screen *pscreen,
                                             enum pipe_texture_target target,
                                             bool multi_sample,
                                             enum pipe_format format,
                                             unsigned offset, unsigned size,
                                             int *x, int *y, int *z);

bool agx_resource_commit(struct pipe_context *pctx,
                         struct pipe_resource *prsrc, unsigned level,
                         struct pipe_box *box, bool commit);

void agx_sparse_cpu_tile_box(struct agx_resource *rsrc, unsigned level,
                             const struct pipe_box *box, const void *src,
                             unsigned src_stride, uintptr_t src_layer_stride);
void agx_sparse_cpu_detile_box(struct agx_resource *rsrc, unsigned level,
                               const struct pipe_box *box, void *dst,
                               unsigned dst_stride, uintptr_t dst_layer_stride);
