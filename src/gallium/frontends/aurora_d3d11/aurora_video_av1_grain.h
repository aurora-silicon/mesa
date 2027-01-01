/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * AV1 film grain synthesis (section 7.18.3) for 4:2:0 pictures of 8 and 10
 * bits. AVD writes the picture without grain, and references must stay that
 * way, so the grain is added to the copy the application gets.
 */
#ifndef AURORA_VIDEO_AV1_GRAIN_H
#define AURORA_VIDEO_AV1_GRAIN_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "aurora_dxva_structs.h"

/* A picture in NV12 (8 bits) or P010 (10 bits, in the high bits). */
struct aurora_av1_grain_image {
   uint8_t *y;
   uint8_t *uv;
   size_t pitch; /* of both planes, in bytes */
};

/* Bytes of working memory aurora_av1_apply_grain() needs for this width. */
size_t aurora_av1_grain_work_size(uint32_t width);

/* Adds the picture's grain while copying src to dst; the two must not overlap.
 * Returns false, with dst untouched, if the parameters are not valid. */
bool aurora_av1_apply_grain(const AURORA_DXVA_PicParams_AV1 *pic, uint32_t bit_depth,
                            uint32_t width, uint32_t height,
                            const struct aurora_av1_grain_image *src,
                            const struct aurora_av1_grain_image *dst, void *work);

#endif
