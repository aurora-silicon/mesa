/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * AV1 Main profile (4:2:0, 8 and 10 bit) for Apple AVD (T8142 / Rev 4):
 * checks of the DXVA parameters, the CDF table layout, the state a picture
 * hands to later pictures, buffer layouts and the hardware program.
 *
 * Nothing here touches the OS or the device, so all of it also builds and
 * runs on a host.
 */
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "aurora_dxva_structs.h"

#ifdef __cplusplus
extern "C" {
#endif

#define AURORA_AV1_REFS          7u
#define AURORA_AV1_NO_SURFACE    0xffu
#define AURORA_AV1_PRIMARY_NONE  7u
#define AURORA_AV1_MAX_TILE_DIM  64u
/* AppleAvd takes one tile with the submit and up to 255 more. */
#define AURORA_AV1_MAX_TILES     256u

#define AURORA_AV1_KEY_FRAME     0u
#define AURORA_AV1_INTRA_ONLY    2u

/* The CDF tables as the hardware reads and writes them (9166 bytes). */
struct aurora_av1_cdfs {
   uint16_t y_mode[4][12];
   uint16_t uv_mode_no_cfl[13][12];
   uint16_t uv_mode_cfl[13][13];
   uint16_t angle_delta[8][6];
   uint16_t intrabc[1];
   uint16_t partition_8x8[4][3];
   uint16_t partition[12][9];
   uint16_t partition_128x128[4][7];
   uint16_t tx_size_8x8[3];
   uint16_t tx_size[3][3][2];
   uint16_t txfm_partition[21];
   uint16_t filter_intra_mode[4];
   uint16_t filter_intra[22];
   uint16_t segment_id[3][7];
   uint16_t segment_id_predicted[3];
   /* MV tables: [regular, intrabc][vertical, horizontal]. */
   uint16_t mv_class0_hp[2][2];
   uint16_t mv_hp[2][2];
   uint16_t mv_sign[2][2];
   uint16_t mv_bits[2][2][10];
   uint16_t mv_class0[2][2];
   uint16_t new_mv[6];
   uint16_t zero_mv[2];
   uint16_t ref_mv[6];
   uint16_t drl_mode[3];
   uint16_t is_inter[4];
   uint16_t comp_mode[5];
   uint16_t skip_mode[3];
   uint16_t skip[3];
   uint16_t comp_ref[3][3];
   uint16_t comp_bwd_ref[3][2];
   uint16_t single_ref[3][6];
   uint16_t compound_mode[8][7];
   uint16_t interp_filter[16][2];
   uint16_t motion_mode[22][2];
   uint16_t mv_joint[2][3];
   uint16_t mv_class[2][2][10];
   uint16_t mv_class0_fr[2][2][2][3];
   uint16_t mv_fr[2][2][3];
   uint16_t palette_y_size[7][6];
   uint16_t palette_uv_size[7][6];
   uint16_t palette_2_y_color[5];
   uint16_t palette_3_y_color[5][2];
   uint16_t palette_4_y_color[5][3];
   uint16_t palette_5_y_color[5][4];
   uint16_t palette_6_y_color[5][5];
   uint16_t palette_7_y_color[5][6];
   uint16_t palette_8_y_color[5][7];
   uint16_t palette_2_uv_color[5];
   uint16_t palette_3_uv_color[5][2];
   uint16_t palette_4_uv_color[5][3];
   uint16_t palette_5_uv_color[5][4];
   uint16_t palette_6_uv_color[5][5];
   uint16_t palette_7_uv_color[5][6];
   uint16_t palette_8_uv_color[5][7];
   uint16_t palette_y_mode[7][3];
   uint16_t palette_uv_mode[2];
   uint16_t delta_q[3];
   uint16_t delta_lf_multi[4][3];
   uint16_t delta_lf[3];
   uint16_t intra_tx_set1[2][13][6];
   uint16_t intra_tx_set2[3][13][4];
   uint16_t inter_tx_set1[2][15];
   uint16_t inter_tx_set2[11];
   uint16_t inter_tx_set3[4];
   uint16_t compound_idx[6];
   uint16_t comp_group_idx[6];
   uint16_t segment_pred[3];
   uint16_t compound_type[19];
   uint16_t interintra[3];
   uint16_t interintra_mode[3][3];
   uint16_t wedge_index[22][15];
   uint16_t wedge_interintra[22];
   uint16_t use_obmc[22];
   uint16_t comp_ref_type[5];
   uint16_t uni_comp_ref[3][3];
   uint16_t cfl_alpha_signs[7];
   uint16_t cfl_alpha[6][15];
   uint16_t use_wiener;
   uint16_t use_sgrproj;
   uint16_t restoration_type[2];
   uint16_t all_zero[5][13];
   uint16_t eob_pt_16[2][2][4];
   uint16_t eob_pt_32[2][2][5];
   uint16_t eob_pt_64[2][2][6];
   uint16_t eob_pt_128[2][2][7];
   uint16_t eob_pt_256[2][2][8];
   uint16_t eob_pt_512[2][9];
   uint16_t eob_pt_1024[2][10];
   uint16_t eob_extra[5][2][9];
   uint16_t dc_sign[2][3];
   uint16_t coeff_base_eob[5][2][4][2];
   uint16_t coeff_br[5][2][21][3];
   uint16_t coeff_base[5][2][42][3];
};

_Static_assert(sizeof(struct aurora_av1_cdfs) == 9166u,
               "Apple AVD AV1 CDF DMA layout must be 9166 bytes");

/* What a decoded picture hands to the pictures that refer to it. The pixels,
 * the motion field and the segment map live in the surface's DMA buffer. */
struct aurora_av1_picture {
   bool valid;
   uint32_t coded_w;
   uint32_t coded_h;
   uint32_t upscaled_w;
   uint8_t bit_depth;
   uint8_t frame_type;
   uint8_t order_hint;
   /* Order hints of its own references, by reference name (1 = LAST). */
   uint8_t order_hints[8];
   struct aurora_av1_cdfs cdfs;
};

struct aurora_av1_tile {
   uint32_t offset;
   uint32_t size;
};

/* A checked frame: everything below is in range for the hardware. */
struct aurora_av1_frame {
   AURORA_DXVA_PicParams_AV1 pic;
   uint32_t coded_w;
   uint32_t coded_h;
   uint32_t upscaled_w;
   uint32_t bit_depth;
   bool intra;
   bool intrabc;
   uint8_t ref_surface[AURORA_AV1_REFS];
   uint32_t tile_cols;
   uint32_t tile_rows;
   /* Tile starts in superblocks of the stream's size, with an end entry. */
   uint16_t col_start[AURORA_AV1_MAX_TILE_DIM + 1u];
   uint16_t row_start[AURORA_AV1_MAX_TILE_DIM + 1u];
   /* In raster order. */
   struct aurora_av1_tile tiles[AURORA_AV1_MAX_TILES];
};

/* Offsets of the per-frame buffers in one allocation. The motion field, the
 * segment map and the pixels belong to the surface instead. */
struct aurora_av1_work_layout {
   uint32_t pipe_state;
   uint32_t cdf_in;
   uint32_t cdf_out;
   uint32_t no_prev_seg;
   uint32_t mv_above_info;
   uint32_t above_info;
   uint32_t ip_above;
   uint32_t lf_above;
   uint32_t lf_above_info;
   uint32_t rf_above_info;
   /* Only there when has_left is set (more than one tile column). */
   bool has_left;
   uint32_t lf_left;
   uint32_t lf_left_info;
   uint32_t sr_left;
   uint32_t rf_left;
   uint32_t rf_left_info;
   /* Only there for super-resolution on top of that. */
   bool has_superres_left;
   uint32_t superres_left;
   uint32_t total;
};

/* Device addresses of a surface's parts. */
struct aurora_av1_surface_addr {
   uint64_t comp[4];
   uint64_t motion_field;
};

struct aurora_av1_program_info {
   const struct aurora_av1_frame *frame;
   /* The picture being decoded; aurora_av1_init_picture() fills it. */
   const struct aurora_av1_picture *cur;
   struct aurora_av1_surface_addr cur_addr;
   /* By reference name - 1; a NULL entry is a missing reference. */
   const struct aurora_av1_picture *ref[AURORA_AV1_REFS];
   struct aurora_av1_surface_addr ref_addr[AURORA_AV1_REFS];
   uint64_t bitstream;
   uint64_t y;
   uint64_t uv;
   uint32_t bytes_per_line;
   uint64_t seg;
   uint64_t prev_seg;
   uint64_t work;
   const struct aurora_av1_work_layout *work_layout;
};

/* Check the DXVA parameters and tile list and fill *frame. Returns NULL, or
 * why this frame must not reach the decoder. */
const char *
aurora_av1_check_frame(const void *pic_params, size_t pic_size,
                       const void *tile_ctrl, size_t tile_ctrl_size,
                       size_t bitstream_size, struct aurora_av1_frame *frame);

/* Check a reference's size and depth against the frame. */
const char *
aurora_av1_check_ref(const struct aurora_av1_frame *frame,
                     const struct aurora_av1_picture *ref);

/* Everything of *cur but the CDFs, from the frame and its references. */
void
aurora_av1_init_picture(const struct aurora_av1_frame *frame,
                        const struct aurora_av1_picture *const ref[AURORA_AV1_REFS],
                        struct aurora_av1_picture *cur);

void
aurora_av1_default_cdfs(struct aurora_av1_cdfs *cdfs, uint32_t base_qindex);

/* The CDF tables the frame starts with. */
void
aurora_av1_load_cdfs(const struct aurora_av1_frame *frame,
                     const struct aurora_av1_picture *const ref[AURORA_AV1_REFS],
                     struct aurora_av1_cdfs *cdfs);

/* Index of the reference whose segment map is the previous one, or -1. */
int
aurora_av1_prev_segment_ref(const struct aurora_av1_frame *frame,
                            const struct aurora_av1_picture *const ref[AURORA_AV1_REFS]);

uint32_t aurora_av1_segment_map_size(uint32_t coded_w, uint32_t coded_h);
uint32_t aurora_av1_motion_field_size(uint32_t coded_w, uint32_t coded_h);

void
aurora_av1_work_layout(const struct aurora_av1_frame *frame,
                       struct aurora_av1_work_layout *layout);

/* Write the hardware program. Returns its length in words, or 0 when it does
 * not fit max_words. */
uint32_t
aurora_av1_build_program(const struct aurora_av1_program_info *info,
                         uint32_t *words, uint32_t max_words);

#ifdef __cplusplus
}
#endif
