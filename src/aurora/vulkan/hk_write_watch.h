/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define HK_WW_MIN_SIZE            (UINT64_C(1024) * 1024u)
#define HK_WW_DEFAULT_GRANULARITY 4096u
#define HK_WW_UAT_PAGE_SIZE       UINT64_C(0x4000)

/* Per-VkDeviceMemory state for Win32 MEM_WRITE_WATCH shadow tracking.
 *
 * Invariant: once an allocation falls back to or takes any direct CPU mapping
 * (e.g. shadow VirtualAlloc failure or a direct/placed mapping), `eligible` is
 * permanently cleared and any retained shadow buffer is freed so later maps
 * remain on the direct path and never clobber untouched bytes with a stale or
 * zero-initialized shadow. */
struct hk_ww_state {
   void *ptr;
   void *wc_ptr;
   size_t size;
   bool eligible;
   bool active;
};

struct hk_ww_ops {
   void *(*alloc_shadow)(void *ctx, size_t size);
   void (*free_shadow)(void *ctx, void *ptr, size_t size);
   /* Returns 0 on success (matching Win32 GetWriteWatch), non-zero on error. */
   int (*get_dirty_pages)(void *ctx, void *ptr, size_t size, void **addrs,
                          size_t *count, uint32_t *gran);
   void (*reset_dirty_pages)(void *ctx, void *ptr, size_t size);
   /* Drains WC store buffers after memcpy(s) and strictly before mark_dirty(). */
   void (*post_copy_fence)(void *ctx);
   void (*mark_dirty)(void *ctx, uint64_t off, uint64_t size);
};

void hk_ww_disable(struct hk_ww_state *ww, const struct hk_ww_ops *ops,
                   void *ops_ctx);

bool hk_ww_begin_map(struct hk_ww_state *ww, const struct hk_ww_ops *ops,
                     void *ops_ctx, void *wc_ptr, size_t ww_size);

bool hk_ww_flush(struct hk_ww_state *ww, const struct hk_ww_ops *ops,
                 void *ops_ctx, void **scratch_addrs, size_t scratch_cap,
                 uint64_t bo_size);

bool hk_ww_end_map(struct hk_ww_state *ww, const struct hk_ww_ops *ops,
                   void *ops_ctx, void **scratch_addrs, size_t scratch_cap,
                   uint64_t bo_size);
