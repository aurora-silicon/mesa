/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#ifndef BRL_2D_STENCIL_H
#define BRL_2D_STENCIL_H

#include <stdbool.h>
#include <stdint.h>

#include "nir.h"
#include "util/blake3/blake3.h"

struct brl_descriptor_state;
struct brl_device;
struct vk_descriptor_set_layout;

/* Maximum supported 2D box-blur / stereo-SAD radius (16 -> up to 33x33). */
#define BRL_2D_STENCIL_MAX_RADIUS 16u

/* Box blur tiling: each 32-lane subgroup owns a strip of source columns, 4
 * per lane (one u8x4 read per row), and BRL_BOX_BLUR_SUBGROUP_ROWS output
 * rows; the 8 subgroups of a workgroup stack vertically on the same strip. A
 * strip starts brl_box_blur_halo(r) columns left of its first output column, a
 * multiple of 4 that is at least r + 1, and yields brl_box_blur_out_w(r) output
 * columns: the lanes whose window still ends inside the strip.
 */
#define BRL_BOX_BLUR_STRIP_W        (32u * 4u)
#define BRL_BOX_BLUR_SUBGROUP_ROWS  16u
#define BRL_BOX_BLUR_SUBGROUPS      8u
#define BRL_BOX_BLUR_TILE_H         (BRL_BOX_BLUR_SUBGROUPS * BRL_BOX_BLUR_SUBGROUP_ROWS)

static inline uint32_t
brl_box_blur_halo(uint32_t radius)
{
   return (radius + 4u) & ~3u;
}

static inline uint32_t
brl_box_blur_out_w(uint32_t radius)
{
   return 4u * ((BRL_BOX_BLUR_STRIP_W - 4u - brl_box_blur_halo(radius) - radius) /
                   4u +
                1u);
}

enum brl_2d_stencil_kind {
   BRL_2D_STENCIL_BOX_BLUR_U8 = 0,
   BRL_2D_STENCIL_STEREO_SAD_U8 = 1,
   BRL_2D_STENCIL_SOBEL_3X3_U8 = 2,
   BRL_2D_STENCIL_FAST9_U8 = 3,
};

struct brl_2d_stencil_binding {
   uint32_t set;
   uint32_t binding;
   uint32_t descriptor_offset_B;
   blake3_hash set_layout_hash;
};

struct brl_2d_stencil_plan {
   uint8_t kind;
   uint8_t pad[3];
   uint16_t tile_w;
   uint16_t tile_h;
   uint32_t orig_wg_size[3];

   /* Push-constant byte offsets (all 32-bit int32 fields). */
   uint16_t width_pc_offset_B;
   uint16_t height_pc_offset_B;
   uint16_t stride_pc_offset_B;
   uint16_t radius_pc_offset_B;
   uint16_t d_min_pc_offset_B;
   uint16_t d_max_pc_offset_B;
   uint16_t cost_stride_pc_offset_B;
   uint16_t border_pc_offset_B;
   uint16_t threshold_pc_offset_B;
   uint16_t pad2;

   /* Up to 6 SSBO bindings:
    * - BOX_BLUR_U8:   [0]=src(u8), [1]=dst(u8)
    * - STEREO_SAD_U8: [0]=left(u8), [1]=right(u8), [2]=prev_disp(u8),
    *                  [3]=prev_cost(u32), [4]=dst_disp(u8), [5]=dst_cost(u32)
    * - SOBEL_3X3_U8:  [0]=src(u8), [1]=dir(i32), [2]=mag(f32)
    * - FAST9_U8:      [0]=src(u8), [1]=dst_score(f32), [2]=dst_count(u32),
    *                  [3]=dst_pts(ivec2)
    */
   struct brl_2d_stencil_binding bufs[6];
};

bool brl_nir_match_2d_stencil(
   const nir_shader *orig_nir, uint32_t set_layout_count,
   struct vk_descriptor_set_layout *const *set_layouts,
   struct brl_2d_stencil_plan *plan_out);

nir_shader *brl_nir_build_tiled_2d_stencil(
   void *mem_ctx, const nir_shader *orig_nir,
   const struct brl_2d_stencil_plan *plan,
   nir_address_format ssbo_addr_format);

bool brl_2d_stencil_validate_dispatch_core(
   bool alias_free, const struct brl_descriptor_state *desc,
   const struct brl_2d_stencil_plan *plan, uint32_t base_x, uint32_t base_y,
   uint32_t base_z, uint32_t groups_x, uint32_t groups_y, uint32_t groups_z,
   uint32_t *out_groups_x, uint32_t *out_groups_y);

bool brl_2d_stencil_validate_dispatch(
   const struct brl_device *dev, const struct brl_descriptor_state *desc,
   const struct brl_2d_stencil_plan *plan, uint32_t base_x, uint32_t base_y,
   uint32_t base_z, uint32_t groups_x, uint32_t groups_y, uint32_t groups_z,
   uint32_t *out_groups_x, uint32_t *out_groups_y);

/* Fused 3x3 Sobel + Canny non-maximum suppression.
 *
 * brl_nir_build_sobel_nms() builds, for a matched BRL_2D_STENCIL_SOBEL_3X3_U8
 * plan, one kernel that runs a Sobel dispatch and the Canny NMS dispatch that
 * reads its dir and mag outputs (BRL_COMPUTE_OPT_CANNY_NMS_U8). It keeps the
 * Sobel tiling (128x8 pixels, 256 threads) and writes dir and mag exactly as
 * the tiled Sobel does, so any later reader sees the same bytes. It also
 * computes the magnitude of a one-pixel ring around the tile into workgroup
 * memory and evaluates NMS from there, so mag and dir are never read back.
 *
 * The NMS inputs the Sobel's descriptors do not carry come in a
 * struct brl_sobel_nms_push at BRL_SOBEL_NMS_PUSH_OFFSET_B of the push
 * constants. The queue writes it into a submission-owned root table when it
 * replaces a Sobel command buffer and the NMS command buffer right after it
 * (brl_compute_pair_canny_match()).
 */
struct brl_sobel_nms_push {
   uint32_t dst_va_lo;
   uint32_t dst_va_hi;
   /* The NMS plan's direction tables and thresholds
    * (brl_compute_opt_plan::params[0..3]). */
   uint32_t dx_lut;
   uint32_t dy_lut;
   uint32_t low_bits;
   uint32_t high_bits;
};

#define BRL_SOBEL_NMS_PUSH_OFFSET_B 224u

/* Whether brl_nir_build_sobel_nms() supports `plan`: a Sobel plan whose push
 * constants all lie below BRL_SOBEL_NMS_PUSH_OFFSET_B. */
bool brl_2d_stencil_sobel_nms_supported(const struct brl_2d_stencil_plan *plan);

nir_shader *brl_nir_build_sobel_nms(void *mem_ctx, const nir_shader *orig_nir,
                                   const struct brl_2d_stencil_plan *plan,
                                   nir_address_format ssbo_addr_format);

/* Whether an NMS direction table entry is an offset in [-1, 1] for each of
 * the 8 directions a Sobel writes, so the fused kernel's one-pixel ring
 * covers every neighbor the NMS reads. */
static inline bool
brl_sobel_nms_lut_in_ring(uint32_t lut)
{
   for (unsigned d = 0; d < 8; ++d) {
      if (((lut >> (2 * d)) & 3u) > 2u)
         return false;
   }
   return true;
}

#endif /* BRL_2D_STENCIL_H */
