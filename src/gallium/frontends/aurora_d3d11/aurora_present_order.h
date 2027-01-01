/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 */
#ifndef AURORA_PRESENT_ORDER_H
#define AURORA_PRESENT_ORDER_H

#include <stdbool.h>
#include <stdint.h>

/* Classify whether a DXGI present is an eligible flip-model present that should
 * participate in cross-context present ordering (agx_d3dkmt_present_fence()).
 *
 * Explicit-destination blits, windowed MSAA blit-resolves, real flips, and DWM
 * presents must not stall the next frame's drawing context behind hKMContext
 * and must not overwrite *last_present_alloc. */
static inline bool
aurora_present_classify_flip_model(bool is_flip, bool is_dwm, bool has_dst,
                                   uint32_t dst_alloc, bool has_blt_resolve,
                                   bool src_rotates, uint32_t src_alloc,
                                   uint32_t *last_present_alloc)
{
   const bool flip_candidate =
      !is_flip && !is_dwm && !has_dst && dst_alloc == 0u && !has_blt_resolve;
   const bool flip_model =
      flip_candidate && (src_rotates || src_alloc != *last_present_alloc);
   if (flip_candidate)
      *last_present_alloc = src_alloc;
   return flip_model;
}

#endif /* AURORA_PRESENT_ORDER_H */
