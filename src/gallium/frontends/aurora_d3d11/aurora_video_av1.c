/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * AV1 Main profile (4:2:0, 8 and 10 bit) for Apple AVD (T8142 / Rev 4).
 * Section numbers refer to the AV1 bitstream specification.
 */
#include "aurora_video_av1.h"

#include <stdlib.h>
#include <string.h>

/* The specification's default CDF tables, split per symbol count. */
#include "intel/vulkan/av1_tables.h"

/* Reference names (6.10.24). */
#define REF_LAST     1u
#define REF_LAST2    2u
#define REF_GOLDEN   4u
#define REF_BWDREF   5u
#define REF_ALTREF2  6u
#define REF_ALTREF   7u

#define TX_ONLY_4X4  0u
#define TX_LARGEST   1u
#define TX_SELECT    2u

#define GM_TRANSLATION 1u

#define MIN_FRAME_DIM 16u
#define MAX_FRAME_DIM 8192u

/* The motion model's entries stay far below this in a valid stream (at most
 * 2^22 for the translation part); it keeps the shear products in 64 bits. */
#define MAX_WARP_PARAM (1 << 23)

/* =========================================================================
 * Helpers
 * ========================================================================= */
static inline uint32_t
umin(uint32_t a, uint32_t b)
{
   return a < b ? a : b;
}

static inline uint32_t
umax(uint32_t a, uint32_t b)
{
   return a > b ? a : b;
}

static inline uint32_t
align_up(uint32_t v, uint32_t a)
{
   return (v + a - 1u) & ~(a - 1u);
}

static inline uint32_t
div_up(uint32_t v, uint32_t d)
{
   return (v + d - 1u) / d;
}

/* v in the bits hi..lo of a word; what does not fit is cut off. */
static inline uint32_t
bits(uint32_t v, unsigned hi, unsigned lo)
{
   return (v & (0xffffffffu >> (31u - (hi - lo)))) << lo;
}

static inline uint32_t
bit(bool v, unsigned pos)
{
   return (v ? 1u : 0u) << pos;
}

/* get_relative_dist() (5.9.3) */
static int
relative_dist(unsigned order_hint_bits, int a, int b)
{
   if (order_hint_bits == 0u)
      return 0;
   int diff = a - b;
   int m = 1 << (order_hint_bits - 1u);
   return (diff & (m - 1)) - (diff & m);
}

static bool
is_intra_type(unsigned frame_type)
{
   return frame_type == AURORA_AV1_KEY_FRAME || frame_type == AURORA_AV1_INTRA_ONLY;
}

/* MiCols and MiRows are equal (5.9.9). */
static bool
same_mi_size(const struct aurora_av1_frame *f, const struct aurora_av1_picture *p)
{
   return div_up(p->coded_w, 8u) == div_up(f->coded_w, 8u) &&
          div_up(p->coded_h, 8u) == div_up(f->coded_h, 8u);
}

/* =========================================================================
 * Parameter Checks
 *
 * A frame the decoder cannot finish times out and the reset that follows
 * fails the frames of every other stream too, and bad tile values make it
 * read wild addresses. So nothing questionable may get past this point.
 * ========================================================================= */
static bool
check_tile_dim(const uint16_t *sizes, uint32_t tiles, uint32_t frame_size,
               uint32_t sb_size, uint16_t start[AURORA_AV1_MAX_TILE_DIM + 1u])
{
   /* The frame is coded in 8x8 units (5.9.9, 5.9.15). */
   uint32_t sbs = div_up(align_up(frame_size, 8u), sb_size);
   uint32_t pos = 0u;

   if (tiles == 0u || tiles > AURORA_AV1_MAX_TILE_DIM)
      return false;
   for (uint32_t i = 0u; i < tiles; ++i) {
      if (sizes[i] == 0u || sizes[i] > sbs - pos)
         return false;
      start[i] = (uint16_t)pos;
      pos += sizes[i];
   }
   start[tiles] = (uint16_t)pos;
   return pos == sbs;
}

const char *
aurora_av1_check_frame(const void *pic_params, size_t pic_size,
                       const void *tile_ctrl, size_t tile_ctrl_size,
                       size_t bitstream_size, struct aurora_av1_frame *frame)
{
   memset(frame, 0, sizeof(*frame));
   if (!pic_params || pic_size < sizeof(frame->pic))
      return "picture parameters too short";
   memcpy(&frame->pic, pic_params, sizeof(frame->pic));
   const AURORA_DXVA_PicParams_AV1 *pic = &frame->pic;

   /* Main profile 4:2:0 only: 4:4:4 never completes on this decoder. */
   if (pic->seq_profile != 0u)
      return "not Main profile";
   if (pic->bitdepth != 8u && pic->bitdepth != 10u)
      return "bit depth is not 8 or 10";
   if (pic->format.mono_chrome || !pic->format.subsampling_x || !pic->format.subsampling_y)
      return "not 4:2:0";
   if (pic->order_hint_bits > 8u)
      return "bad order hint size";
   if (pic->coding.tx_mode > TX_SELECT)
      return "bad transform mode";
   if (pic->primary_ref_frame > AURORA_AV1_PRIMARY_NONE)
      return "bad primary reference";
   if (pic->interp_filter > 4u)
      return "bad interpolation filter";

   /* The width is given after super-resolution (5.9.8). */
   if (pic->width > MAX_FRAME_DIM || pic->height > MAX_FRAME_DIM)
      return "frame too large";
   frame->upscaled_w = pic->width;
   frame->coded_w = pic->width;
   frame->coded_h = pic->height;
   if (pic->coding.superres) {
      if (pic->superres_denom < 9u || pic->superres_denom > 16u)
         return "bad super-resolution denominator";
      frame->coded_w = (pic->width * 8u + pic->superres_denom / 2u) / pic->superres_denom;
   }
   /* Smaller frames hang the decoder until the frame times out. */
   if (frame->coded_w < MIN_FRAME_DIM || frame->coded_h < MIN_FRAME_DIM)
      return "frame smaller than 16 pixels";

   frame->bit_depth = pic->bitdepth;
   frame->intra = is_intra_type(pic->format.frame_type);
   frame->intrabc = frame->intra && pic->coding.intrabc;
   if (pic->coding.intrabc && !frame->intra)
      return "intra block copy in an inter frame";

   for (unsigned p = 0u; p < 3u; ++p) {
      if (pic->loop_filter.frame_restoration_type[p] > 3u)
         return "bad loop restoration type";
      if (pic->loop_filter.frame_restoration_type[p] != 0u &&
          (pic->loop_filter.log2_restoration_unit_size[p] < 5u ||
           pic->loop_filter.log2_restoration_unit_size[p] > 8u))
         return "bad loop restoration unit";
   }

   for (unsigned i = 0u; i < AURORA_AV1_REFS; ++i) {
      uint8_t slot = pic->frame_refs[i].Index;
      uint8_t surface =
         slot < 8u ? pic->RefFrameMapTextureIndex[slot] : AURORA_AV1_NO_SURFACE;
      /* A reference to the surface being written is no reference, and intra
       * frames have none, whatever the entries say. */
      if (frame->intra || surface == pic->CurrPicTextureIndex)
         surface = AURORA_AV1_NO_SURFACE;
      frame->ref_surface[i] = surface;
      if (frame->intra)
         continue;
      for (unsigned k = 0u; k < 6u; ++k)
         if (pic->frame_refs[i].wmmat[k] <= -MAX_WARP_PARAM ||
             pic->frame_refs[i].wmmat[k] >= MAX_WARP_PARAM)
            return "bad global motion";
   }

   uint32_t sb_size = pic->coding.use_128x128_superblock ? 128u : 64u;
   frame->tile_cols = pic->tiles.cols;
   frame->tile_rows = pic->tiles.rows;
   if (!check_tile_dim(pic->tiles.widths, frame->tile_cols, frame->coded_w, sb_size,
                       frame->col_start) ||
       !check_tile_dim(pic->tiles.heights, frame->tile_rows, frame->coded_h, sb_size,
                       frame->row_start))
      return "tiles do not cover the frame";

   uint32_t count = frame->tile_cols * frame->tile_rows;
   if (count > AURORA_AV1_MAX_TILES)
      return "too many tiles";
   if (pic->tiles.context_update_id >= count)
      return "bad context update tile";
   if (!tile_ctrl || tile_ctrl_size / sizeof(AURORA_DXVA_Tile_AV1) < count)
      return "tile list too short";

   const uint8_t *entry = (const uint8_t *)tile_ctrl;
   for (uint32_t i = 0u; i < count; ++i, entry += sizeof(AURORA_DXVA_Tile_AV1)) {
      AURORA_DXVA_Tile_AV1 tile;
      memcpy(&tile, entry, sizeof(tile));
      if (tile.row >= frame->tile_rows || tile.column >= frame->tile_cols)
         return "tile outside the frame";
      if (tile.DataSize == 0u || tile.DataOffset > bitstream_size ||
          tile.DataSize > bitstream_size - tile.DataOffset)
         return "tile data outside the bitstream";
      struct aurora_av1_tile *t =
         &frame->tiles[tile.row * frame->tile_cols + tile.column];
      if (t->size != 0u)
         return "tile listed twice";
      t->offset = tile.DataOffset;
      t->size = tile.DataSize;
   }
   return NULL;
}

const char *
aurora_av1_check_ref(const struct aurora_av1_frame *frame,
                     const struct aurora_av1_picture *ref)
{
   if (ref->bit_depth != frame->bit_depth)
      return "reference has another bit depth";
   /* 6.8.6: at most twice as large, at most 16 times smaller. */
   if (2u * frame->coded_w < ref->upscaled_w || frame->coded_w > 16u * ref->upscaled_w ||
       2u * frame->coded_h < ref->coded_h || frame->coded_h > 16u * ref->coded_h)
      return "reference size out of range";
   return NULL;
}

/* =========================================================================
 * Picture State
 * ========================================================================= */
void
aurora_av1_init_picture(const struct aurora_av1_frame *frame,
                        const struct aurora_av1_picture *const ref[AURORA_AV1_REFS],
                        struct aurora_av1_picture *cur)
{
   cur->coded_w = frame->coded_w;
   cur->coded_h = frame->coded_h;
   cur->upscaled_w = frame->upscaled_w;
   cur->bit_depth = (uint8_t)frame->bit_depth;
   cur->frame_type = frame->pic.format.frame_type;
   cur->order_hint = frame->pic.order_hint;
   cur->order_hints[0] = 0u;
   /* A missing reference is replaced by the picture itself. */
   for (unsigned i = 0u; i < AURORA_AV1_REFS; ++i)
      cur->order_hints[i + 1u] = ref[i] ? ref[i]->order_hint : cur->order_hint;
}

#define COPY_TABLE(dst, src)                                                     \
   do {                                                                          \
      _Static_assert(sizeof(dst) == sizeof(src), "CDF table size");              \
      memcpy((dst), (src), sizeof(dst));                                         \
   } while (0)

void
aurora_av1_default_cdfs(struct aurora_av1_cdfs *c, uint32_t base_qindex)
{
   COPY_TABLE(c->y_mode, defaultIfYModeCdf);
   COPY_TABLE(c->uv_mode_no_cfl, defaultUvModeCdf0);
   COPY_TABLE(c->uv_mode_cfl, defaultUvModeCdf1);
   COPY_TABLE(c->angle_delta, defaultAngleDeltaCdf);
   COPY_TABLE(c->intrabc, defaultIntrabcCdf);
   COPY_TABLE(c->partition_8x8, defaultPartitionCdf8x8);
   COPY_TABLE(c->partition, defaultPartitionCdfNxN);
   COPY_TABLE(c->partition_128x128, defaultPartitionCdf128x128);
   COPY_TABLE(c->tx_size_8x8, defaultTxSizeCdf0);
   COPY_TABLE(c->tx_size, defaultTxSizeCdf);
   COPY_TABLE(c->txfm_partition, defaultTxfmPartitionCdf);
   COPY_TABLE(c->filter_intra_mode, defaultFilterIntraModeCdf);
   COPY_TABLE(c->filter_intra, default_filter_intra_cdfs);
   COPY_TABLE(c->segment_id, defaultSpatialPredSegTreeCdf);
   COPY_TABLE(c->segment_id_predicted, defaultSegmentPredCdf);
   COPY_TABLE(c->segment_pred, defaultSegmentPredCdf);

   for (unsigned i = 0u; i < 2u; ++i) {
      COPY_TABLE(c->mv_class0_hp[i], defaultClass0HpCdf);
      COPY_TABLE(c->mv_hp[i], defaultHpCdf);
      COPY_TABLE(c->mv_sign[i], defaultSignCdf);
      COPY_TABLE(c->mv_bits[i], defaultBitsCdf);
      COPY_TABLE(c->mv_class0[i], defaultClass0Cdf);
      COPY_TABLE(c->mv_joint[i], defaultJointCdf);
      COPY_TABLE(c->mv_class[i], defaultClassesCdf);
      COPY_TABLE(c->mv_class0_fr[i], defaultClass0FpCdf);
      COPY_TABLE(c->mv_fr[i], defaultFpCdf);
   }

   COPY_TABLE(c->new_mv, defaultNewmvCdf);
   COPY_TABLE(c->zero_mv, defaultZeromvCdf);
   COPY_TABLE(c->ref_mv, defaultRefmvCdf);
   COPY_TABLE(c->drl_mode, defaultDrlCdf);
   COPY_TABLE(c->is_inter, defaultIntraInterCdf);
   COPY_TABLE(c->comp_mode, defaultCompInterCdf);
   COPY_TABLE(c->skip_mode, defaultSkipModeCdfs);
   COPY_TABLE(c->skip, defaultSkipCdfs);
   COPY_TABLE(c->comp_ref, defaultCompRefCdf);
   COPY_TABLE(c->comp_bwd_ref, defaultCompBwdrefCdf);
   COPY_TABLE(c->single_ref, defaultSingleRefCdf);
   COPY_TABLE(c->compound_mode, defaultInterCompoundModeCdf);
   COPY_TABLE(c->interp_filter, defaultSwitchableInterpCdf);
   COPY_TABLE(c->motion_mode, defaultMotionModeCdf);

   COPY_TABLE(c->palette_y_size, defaultPaletteYSizeCdf);
   COPY_TABLE(c->palette_uv_size, defaultPaletteUvSizeCdf);
   COPY_TABLE(c->palette_2_y_color, defaultPaletteYColorIndexCdf0);
   COPY_TABLE(c->palette_3_y_color, defaultPaletteYColorIndexCdf1);
   COPY_TABLE(c->palette_4_y_color, defaultPaletteYColorIndexCdf2);
   COPY_TABLE(c->palette_5_y_color, defaultPaletteYColorIndexCdf3);
   COPY_TABLE(c->palette_6_y_color, defaultPaletteYColorIndexCdf4);
   COPY_TABLE(c->palette_7_y_color, defaultPaletteYColorIndexCdf5);
   COPY_TABLE(c->palette_8_y_color, defaultPaletteYColorIndexCdf6);
   COPY_TABLE(c->palette_2_uv_color, defaultPaletteUvColorIndexCdf0);
   COPY_TABLE(c->palette_3_uv_color, defaultPaletteUvColorIndexCdf1);
   COPY_TABLE(c->palette_4_uv_color, defaultPaletteUvColorIndexCdf2);
   COPY_TABLE(c->palette_5_uv_color, defaultPaletteUvColorIndexCdf3);
   COPY_TABLE(c->palette_6_uv_color, defaultPaletteUvColorIndexCdf4);
   COPY_TABLE(c->palette_7_uv_color, defaultPaletteUvColorIndexCdf5);
   COPY_TABLE(c->palette_8_uv_color, defaultPaletteUvColorIndexCdf6);
   COPY_TABLE(c->palette_y_mode, defaultPaletteYModeCdf);
   COPY_TABLE(c->palette_uv_mode, defaultPaletteUvModeCdf);

   COPY_TABLE(c->delta_q, defaultDeltaQCdf);
   COPY_TABLE(c->delta_lf_multi, defaultDeltaLfMultiCdf);
   COPY_TABLE(c->delta_lf, defaultDeltaLfCdf);

   /* Only the transform sizes that use a set are there: 4x4 and 8x8 for the
    * larger sets, 16x16 for the 12 type inter set. */
   _Static_assert(sizeof(c->intra_tx_set1) == 2u * sizeof(defaultIntraExtTxCdf1[0]) &&
                  sizeof(c->intra_tx_set2) == 3u * sizeof(defaultIntraExtTxCdf2[0]) &&
                  sizeof(c->inter_tx_set1) == 2u * sizeof(defaultInterExtTxCdf1[0]),
                  "CDF table size");
   memcpy(c->intra_tx_set1, defaultIntraExtTxCdf1, sizeof(c->intra_tx_set1));
   memcpy(c->intra_tx_set2, defaultIntraExtTxCdf2, sizeof(c->intra_tx_set2));
   memcpy(c->inter_tx_set1, defaultInterExtTxCdf1, sizeof(c->inter_tx_set1));
   COPY_TABLE(c->inter_tx_set2, defaultInterExtTxCdf2[2]);
   COPY_TABLE(c->inter_tx_set3, defaultInterExtTxCdf3);

   COPY_TABLE(c->compound_idx, defaultCompoundIdxCdfs);
   COPY_TABLE(c->comp_group_idx, defaultCompGroupIdxCdfs);
   /* No compound types below 8x8, no inter-intra in the smallest size group. */
   memcpy(c->compound_type, &defaultCompoundTypeCdf[3], sizeof(c->compound_type));
   memcpy(c->interintra, &defaultInterintraCdf[1], sizeof(c->interintra));
   memcpy(c->interintra_mode, &defaultInterintraModeCdf[1], sizeof(c->interintra_mode));
   COPY_TABLE(c->wedge_index, defaultWedgeIdxCdf);
   COPY_TABLE(c->wedge_interintra, defaultWedgeInterintraCdf);
   COPY_TABLE(c->use_obmc, defaultObmcCdf);
   COPY_TABLE(c->comp_ref_type, defaultCompRefTypeCdf);
   COPY_TABLE(c->uni_comp_ref, defaultUniCompRefCdf);
   COPY_TABLE(c->cfl_alpha_signs, defaultCflSignCdf);
   COPY_TABLE(c->cfl_alpha, defaultCflAlphaCdf);
   c->use_wiener = defaultWienerRestoreCdf[0];
   c->use_sgrproj = defaultSgrprojRestoreCdf[0];
   COPY_TABLE(c->restoration_type, defaultSwitchableRestoreCdf);

   /* init_coeff_cdfs() (7.20): four sets by quantizer. */
   unsigned q = base_qindex <= 20u ? 0u : base_qindex <= 60u ? 1u : base_qindex <= 120u ? 2u : 3u;
   COPY_TABLE(c->all_zero, av1DefaultTxbSkipCdfs[q]);
   COPY_TABLE(c->eob_pt_16, av1DefaultEobMulti16Cdfs[q]);
   COPY_TABLE(c->eob_pt_32, av1DefaultEobMulti32Cdfs[q]);
   COPY_TABLE(c->eob_pt_64, av1DefaultEobMulti64Cdfs[q]);
   COPY_TABLE(c->eob_pt_128, av1DefaultEobMulti128Cdfs[q]);
   COPY_TABLE(c->eob_pt_256, av1DefaultEobMulti256Cdfs[q]);
   /* These two sizes have a single context. */
   for (unsigned plane = 0u; plane < 2u; ++plane) {
      COPY_TABLE(c->eob_pt_512[plane], av1DefaultEobMulti512Cdfs[q][plane][0]);
      COPY_TABLE(c->eob_pt_1024[plane], av1DefaultEobMulti1024Cdfs[q][plane][0]);
   }
   COPY_TABLE(c->eob_extra, av1DefaultEobExtraCdfs[q]);
   COPY_TABLE(c->dc_sign, av1DefaultDcSignCdfs[q]);
   COPY_TABLE(c->coeff_base_eob, av1DefaultCoeffBaseEobMultiCdfs[q]);
   COPY_TABLE(c->coeff_br, av1DefaultCoeffLpsMultiCdfs[q]);
   COPY_TABLE(c->coeff_base, av1DefaultCoeffBaseMultiCdfs[q]);
}

void
aurora_av1_load_cdfs(const struct aurora_av1_frame *frame,
                     const struct aurora_av1_picture *const ref[AURORA_AV1_REFS],
                     struct aurora_av1_cdfs *cdfs)
{
   uint32_t primary = frame->pic.primary_ref_frame;

   if (!frame->intra && primary < AURORA_AV1_REFS && ref[primary])
      memcpy(cdfs, &ref[primary]->cdfs, sizeof(*cdfs));
   else
      aurora_av1_default_cdfs(cdfs, frame->pic.quantization.base_qindex);
}

int
aurora_av1_prev_segment_ref(const struct aurora_av1_frame *frame,
                            const struct aurora_av1_picture *const ref[AURORA_AV1_REFS])
{
   uint32_t primary = frame->pic.primary_ref_frame;

   /* load_previous_segment_ids() (7.21) */
   if (primary < AURORA_AV1_REFS && ref[primary] && same_mi_size(frame, ref[primary]))
      return (int)primary;
   return -1;
}

/* =========================================================================
 * Buffer Sizes
 * ========================================================================= */
uint32_t
aurora_av1_segment_map_size(uint32_t coded_w, uint32_t coded_h)
{
   /* 3 bits per 4x4 block, in rows of 128x128 superblocks. */
   return align_up(align_up(coded_w, 128u) * align_up(coded_h, 128u) / 128u * 3u, 256u);
}

uint32_t
aurora_av1_motion_field_size(uint32_t coded_w, uint32_t coded_h)
{
   return align_up(coded_w, 128u) * align_up(coded_h, 128u) / 16u;
}

static uint32_t
place(uint32_t *end, uint32_t size)
{
   uint32_t off = *end;
   *end = align_up(off + size, 256u);
   return off;
}

void
aurora_av1_work_layout(const struct aurora_av1_frame *frame,
                       struct aurora_av1_work_layout *l)
{
   uint32_t sb64 = frame->pic.coding.use_128x128_superblock ? 2u : 1u;
   uint32_t bd = frame->bit_depth;
   uint32_t cols = 0u, rows = 0u, lf_info = 0u, rf_info = 0u;
   uint32_t end = 0u;

   /* Sizes go by the largest tile, in units of 64 pixels. */
   for (uint32_t i = 0u; i < frame->tile_cols; ++i) {
      uint32_t w = (uint32_t)(frame->col_start[i + 1u] - frame->col_start[i]) * sb64;
      cols = umax(cols, w);
      lf_info += align_up(w * 44u, 128u);
      rf_info += align_up(w * 12u, 128u);
   }
   for (uint32_t i = 0u; i < frame->tile_rows; ++i)
      rows = umax(rows, (uint32_t)(frame->row_start[i + 1u] - frame->row_start[i]) * sb64);

   memset(l, 0, sizeof(*l));
   l->pipe_state = place(&end, 0x200u);
   l->cdf_in = place(&end, (uint32_t)sizeof(struct aurora_av1_cdfs));
   l->cdf_out = place(&end, (uint32_t)sizeof(struct aurora_av1_cdfs));
   l->no_prev_seg = place(&end, aurora_av1_segment_map_size(frame->coded_w, frame->coded_h));
   l->mv_above_info = place(&end, cols * 80u);
   l->above_info = place(&end, cols * 400u);
   l->ip_above = place(&end, cols * bd * 22u);
   l->lf_above = place(&end, align_up(align_up(frame->coded_w, 8u) * bd * 2u +
                                         frame->tile_cols * bd * 16u, 128u));
   l->lf_above_info = place(&end, lf_info);
   l->rf_above_info = place(&end, rf_info);
   /* What crosses a tile's left edge needs memory of its own. The buffers lie
    * next to each other, so one that is too small damages the next without a
    * fault. The filters after deblocking run 8 lines behind it; 16 lines more
    * also hold the padding of the chroma lines. */
   if (frame->tile_cols > 1u) {
      bool superres = frame->pic.coding.superres;
      uint32_t lines = rows * 64u + 16u;
      uint32_t rf = lines * (superres ? 48u : 36u);

      l->has_left = true;
      l->lf_left = place(&end, (rows * 72u + 10u) * 2u * bd);
      l->lf_left_info = place(&end, rows * 72u);
      l->sr_left = place(&end, div_up(lines * bd * 108u, 64u));
      /* Three samples of 10 bit take 32 bit. */
      l->rf_left = place(&end, bd > 8u ? rf / 3u * 4u : rf);
      l->rf_left_info = place(&end, rows * 24u);
      if (superres) {
         l->has_superres_left = true;
         l->superres_left = place(&end, div_up(lines * bd * 220u, 64u));
      }
   }
   l->total = align_up(end, 4096u);
}

/* =========================================================================
 * Hardware Program
 * ========================================================================= */
#define OP_EXEC            0x2b000000u
#define OP_EXEC_START      (1u << 9)
#define OP_EXEC_END        (1u << 10)
#define OP_HEADER          (0x2db00000u | 0x2e0u)
#define OP_HEADER_LINEAR   (1u << 12)
#define OP_HEADER_INTRA    (1u << 13)
#define OP_HEADER_PIPE     (1u << 19)
#define OP_CODED_DATA      0x2d800000u
#define OP_TILE_START      0x2a000000u

struct prog {
   uint32_t *words;
   uint32_t cap;
   uint32_t n;
   bool overflow;
};

static void
push(struct prog *p, uint32_t w)
{
   if (p->n < p->cap)
      p->words[p->n++] = w;
   else
      p->overflow = true;
}

static void
push_zeros(struct prog *p, unsigned count)
{
   while (count--)
      push(p, 0u);
}

static void
push_addr(struct prog *p, uint64_t addr)
{
   push(p, (uint32_t)addr);
   push(p, (uint32_t)(addr >> 32));
}

static uint32_t
size_word(uint32_t w, uint32_t h)
{
   return bits(h, 31, 16) | bits(w, 15, 0);
}

static int
dist_to_cur(const struct aurora_av1_program_info *in, unsigned name)
{
   return relative_dist(in->frame->pic.order_hint_bits, in->cur->order_hints[name],
                        in->cur->order_hint);
}

/* skip_mode_params() (5.9.22): the nearest reference before and the nearest
 * after the picture, or the two nearest before it. */
static bool
skip_mode_refs(const struct aurora_av1_program_info *in, unsigned names[2])
{
   const AURORA_DXVA_PicParams_AV1 *pic = &in->frame->pic;
   const uint8_t *hint = in->cur->order_hints;
   unsigned obits = pic->order_hint_bits;
   unsigned fwd = 0u, bwd = 0u, fwd2 = 0u;

   if (in->frame->intra || !pic->coding.reference_mode || obits == 0u)
      return false;

   for (unsigned i = REF_LAST; i <= REF_ALTREF; ++i) {
      int d = dist_to_cur(in, i);
      if (d < 0) {
         if (!fwd || relative_dist(obits, hint[i], hint[fwd]) > 0)
            fwd = i;
      } else if (d > 0) {
         if (!bwd || relative_dist(obits, hint[i], hint[bwd]) < 0)
            bwd = i;
      }
   }
   if (!fwd)
      return false;
   if (!bwd) {
      for (unsigned i = REF_LAST; i <= REF_ALTREF; ++i)
         if (relative_dist(obits, hint[i], hint[fwd]) < 0 &&
             (!fwd2 || relative_dist(obits, hint[i], hint[fwd2]) > 0))
            fwd2 = i;
      if (!fwd2)
         return false;
      bwd = fwd2;
   }
   names[0] = umin(fwd, bwd);
   names[1] = umax(fwd, bwd);
   return true;
}

/* The references whose motion fields are projected (7.9): up to three names,
 * 0 for none. */
static void
motion_field_refs(const struct aurora_av1_program_info *in, unsigned sel[3])
{
   const struct aurora_av1_frame *f = in->frame;
   unsigned n = 0u;
   int stamp = 2;

   sel[0] = sel[1] = sel[2] = 0u;
   if (f->intra || (!f->pic.order_hint_bits && !f->pic.coding.enable_ref_frame_mvs))
      return;

#define USABLE(name)                                                             \
   (in->ref[(name) - 1u] && same_mi_size(f, in->ref[(name) - 1u]) &&             \
    !is_intra_type(in->ref[(name) - 1u]->frame_type))

   if (in->ref[REF_LAST - 1u]) {
      if (in->ref[REF_LAST - 1u]->order_hints[REF_ALTREF] !=
             in->cur->order_hints[REF_GOLDEN] && USABLE(REF_LAST))
         sel[n++] = REF_LAST;
      stamp--;
   }
   if (dist_to_cur(in, REF_BWDREF) > 0 && USABLE(REF_BWDREF)) {
      sel[n++] = REF_BWDREF;
      stamp--;
   }
   if (dist_to_cur(in, REF_ALTREF2) > 0 && USABLE(REF_ALTREF2)) {
      sel[n++] = REF_ALTREF2;
      stamp--;
   }
   if (stamp >= 0 && dist_to_cur(in, REF_ALTREF) > 0 && USABLE(REF_ALTREF) && n < 3u) {
      sel[n++] = REF_ALTREF;
      stamp--;
   }
   if (stamp >= 0 && USABLE(REF_LAST2) && n < 3u)
      sel[n++] = REF_LAST2;
#undef USABLE
}

static uint32_t
frame_flags_word(const struct aurora_av1_program_info *in)
{
   const struct aurora_av1_frame *f = in->frame;
   const AURORA_DXVA_PicParams_AV1 *pic = &f->pic;
   unsigned names[2] = { 0u, 0u };
   /* 7 when the frame has no skip mode references. */
   uint32_t skip0 = 7u, skip1 = 7u;

   if (skip_mode_refs(in, names)) {
      skip0 = names[0] - 1u;
      skip1 = names[1] - 1u;
   }
   return bit(pic->coding.tx_mode == TX_LARGEST, 0) |
          bit(pic->coding.tx_mode == TX_SELECT, 1) |
          bit(pic->coding.reduced_tx_set, 2) |
          bit(pic->coding.warped_motion, 3) |
          bit(pic->coding.skip_mode, 4) |
          bit(pic->coding.switchable_motion_mode, 5) |
          bit(f->intrabc, 6) |
          bit(pic->coding.integer_mv, 7) |
          bit(pic->coding.disable_cdf_update, 8) |
          bit(pic->coding.tx_mode == TX_ONLY_4X4, 9) |
          bit(pic->coding.high_precision_mv, 10) |
          bit(pic->coding.use_ref_frame_mvs, 12) |
          bit(pic->segmentation.temporal_update, 13) |
          bit(pic->segmentation.update_map, 14) |
          bit(pic->segmentation.enabled, 15) |
          bit(pic->segmentation.update_data, 16) |
          bits(skip1, 19, 17) |
          bits(skip0, 22, 20) |
          bits(pic->order_hint, 30, 23) |
          bit(f->intra, 31);
}

static uint32_t
reference_word(const struct aurora_av1_program_info *in)
{
   const struct aurora_av1_frame *f = in->frame;
   uint32_t w = bit(f->pic.coding.reference_mode, 28) | bits(f->pic.interp_filter, 31, 29);

   for (unsigned i = 0u; i < AURORA_AV1_REFS; ++i) {
      unsigned first = i;
      /* References to one picture share the number of the first of them. */
      for (unsigned j = 0u; j < i; ++j)
         if (f->ref_surface[j] == f->ref_surface[i]) {
            first = j;
            break;
         }
      unsigned pos = AURORA_AV1_REFS - 1u - i;
      w |= bit(dist_to_cur(in, i + 1u) > 0, pos);
      w |= (first + 1u) << (7u + pos * 3u);
   }
   return w;
}

static void
push_segments(struct prog *p, const AURORA_DXVA_PicParams_AV1 *pic)
{
   for (unsigned s = 0u; s < 8u; ++s) {
      uint32_t mask = pic->segmentation.enabled ? pic->segmentation.feature_mask[s].mask : 0u;
      uint32_t v[8];
      for (unsigned k = 0u; k < 8u; ++k)
         v[k] = (mask >> k) & 1u ? (uint32_t)(int32_t)pic->segmentation.feature_data[s][k] : 0u;

      /* Features: quantizer, luma vertical and horizontal, U and V filter
       * level, reference, skip, global motion. */
      push(p, bits(v[0], 8, 0) | bit(mask & 0x01u, 9) |
              bits(v[5], 12, 10) | bit(mask & 0x20u, 13) |
              bit(mask & 0x40u, 14) | bit(mask & 0x80u, 15) |
              bit(pic->coding.tx_mode == TX_ONLY_4X4, 16));
      push(p, bits(v[4], 6, 0) | bit(mask & 0x10u, 7) |
              bits(v[3], 14, 8) | bit(mask & 0x08u, 15) |
              bits(v[2], 22, 16) | bit(mask & 0x04u, 23) |
              bits(v[1], 30, 24) | bit(mask & 0x02u, 31));
   }
}

static uint32_t
cdef_strengths(const AURORA_DXVA_PicParams_AV1 *pic, unsigned i)
{
   return bits(pic->cdef.y_strengths[i].primary, 11, 8) |
          bits(pic->cdef.y_strengths[i].secondary, 7, 6) |
          bits(pic->cdef.uv_strengths[i].primary, 5, 2) |
          bits(pic->cdef.uv_strengths[i].secondary, 1, 0);
}

/* Upscaling process (7.16): the step and the first position of a plane. */
static uint32_t
upscale_word(uint32_t coded_w, uint32_t upscaled_w, unsigned sub_x)
{
   int down = (int)((coded_w + sub_x) >> sub_x);
   int up = (int)((upscaled_w + sub_x) >> sub_x);
   int step = ((down << 14) + up / 2) / up;
   int err = up * step - (down << 14);
   int first = (-((up - down) * (1 << 13)) + up / 2) / up + (1 << 7) - err / 2;

   return bits((uint32_t)first, 27, 14) | bits((uint32_t)step, 13, 0);
}

static int64_t
round2signed(int64_t v, unsigned n)
{
   int64_t half = n ? (int64_t)1 << (n - 1u) : 0;
   return v < 0 ? -((-v + half) >> n) : (v + half) >> n;
}

static int32_t
clamp_s16(int64_t v)
{
   return v < -32768 ? -32768 : v > 32767 ? 32767 : (int32_t)v;
}

/* setup_shear() (7.11.3.6): alpha, beta, gamma, delta, and whether blocks can
 * be warped with them. */
static bool
shear_params(const INT m[6], int32_t out[4])
{
   memset(out, 0, 4u * sizeof(out[0]));
   if (m[2] <= 0)
      return false;

   /* resolve_divisor() (7.11.3.7): m[2] is about 2^shift * (256 + f) / 256.
    * Div_Lut[f] is 2^22 / (256 + f), rounded. */
   uint32_t d = (uint32_t)m[2];
   unsigned n = 0u;
   while (d >> (n + 1u))
      n++;
   uint32_t e = d - (1u << n);
   uint32_t f = n > 8u ? (uint32_t)round2signed(e, n - 8u) : e << (8u - n);
   int64_t factor = ((1u << 22) + (256u + f) / 2u) / (256u + f);
   unsigned shift = n + 14u;

   int64_t v = (int64_t)m[4] * 65536;
   int64_t w = (int64_t)m[3] * m[4];
   out[0] = clamp_s16((int64_t)m[2] - 65536);
   out[1] = clamp_s16(m[3]);
   out[2] = clamp_s16(round2signed(v * factor, shift));
   out[3] = clamp_s16((int64_t)m[5] - round2signed(w * factor, shift) - 65536);
   for (unsigned i = 0u; i < 4u; ++i)
      out[i] = (int32_t)round2signed(out[i], 6u) * 64;
   return 4 * abs(out[0]) + 7 * abs(out[1]) < 65536 &&
          4 * abs(out[2]) + 4 * abs(out[3]) < 65536;
}

static void
push_global_motion(struct prog *p, const struct aurora_av1_frame *f, unsigned i)
{
   const AURORA_DXVA_PicEntry_AV1 *gm = &f->pic.frame_refs[i];
   unsigned shift = 10u;
   int32_t shear[4];
   /* Not taken from wminvalid: some callers set it for the identity only. */
   bool valid = shear_params(gm->wmmat, shear);

   if (gm->wmtype == GM_TRANSLATION)
      shift = f->pic.coding.high_precision_mv ? 13u : 14u;

   push(p, bits(gm->wmtype, 31, 30) |
           bits((uint32_t)(gm->wmmat[0] >> shift), 29, 15) |
           bits((uint32_t)(gm->wmmat[1] >> shift), 14, 0));
   push(p, bit(valid, 30) |
           bits((uint32_t)round2signed(gm->wmmat[2], 1u), 29, 15) |
           bits((uint32_t)round2signed(gm->wmmat[3], 1u), 14, 0));
   push(p, bits((uint32_t)(gm->wmmat[4] >> 1), 29, 15) |
           bits((uint32_t)(gm->wmmat[5] >> 1), 14, 0));
   push(p, bits((uint32_t)shear[0], 31, 16) | bits((uint32_t)shear[1], 15, 0));
   push(p, bits((uint32_t)shear[2], 31, 16) | bits((uint32_t)shear[3], 15, 0));
}

static void
push_references(struct prog *p, const struct aurora_av1_program_info *in)
{
   const struct aurora_av1_frame *f = in->frame;

   push(p, 0u);
   push_addr(p, in->work + in->work_layout->mv_above_info);
   push_zeros(p, 4u);

   for (unsigned i = 0u; i < (f->intrabc ? 1u : AURORA_AV1_REFS); ++i) {
      bool self = f->intrabc || !in->ref[i];
      const struct aurora_av1_picture *ref = self ? in->cur : in->ref[i];
      const struct aurora_av1_surface_addr *addr = self ? &in->cur_addr : &in->ref_addr[i];

      if (!f->intrabc)
         push_global_motion(p, f, i);
      push(p, 1u << 24 | (f->intrabc ? 0u : in->cur->order_hints[i + 1u]));
      /* References are stored after super-resolution. */
      push(p, size_word(ref->upscaled_w - 1u, ref->coded_h - 1u));
      push(p, bits(((ref->coded_h << 14) + f->coded_h / 2u) / f->coded_h, 31, 16) |
              bits(((ref->upscaled_w << 14) + f->coded_w / 2u) / f->coded_w, 15, 0));
      for (unsigned k = 0u; k < 4u; ++k)
         push_addr(p, addr->comp[k]);
   }
}

static void
push_header(struct prog *p, const struct aurora_av1_program_info *in)
{
   const struct aurora_av1_frame *f = in->frame;
   const AURORA_DXVA_PicParams_AV1 *pic = &f->pic;
   const struct aurora_av1_work_layout *l = in->work_layout;
   bool order_hint = pic->order_hint_bits != 0u;
   bool only_4x4 = pic->coding.tx_mode == TX_ONLY_4X4;
   unsigned sel[3];

   push(p, OP_HEADER | OP_HEADER_LINEAR | OP_HEADER_PIPE |
           (f->intra && !f->intrabc ? OP_HEADER_INTRA : 0u));
   push(p, AURORA_AVD_CODEC_AV1 << 24 | bit(f->intrabc, 28));
   /* The picture as it is stored, then the frame as it is coded. */
   push(p, size_word(f->upscaled_w - 1u, f->coded_h - 1u));
   push(p, 0u);
   push(p, size_word(f->coded_w - 1u, f->coded_h - 1u));

   push(p, 1u << 24 | /* 4:2:0 */
           bits(f->bit_depth - 8u, 23, 19) | bits(f->bit_depth - 8u, 18, 15) |
           bit(pic->coding.jnt_comp, 0) |
           (order_hint ? bits(pic->order_hint_bits - 1u, 3, 1) : 0u) |
           bit(order_hint, 4) |
           bit(pic->coding.dual_filter, 5) |
           bit(pic->coding.masked_compound, 6) |
           bit(pic->coding.interintra_compound, 7) |
           bit(pic->coding.intra_edge_filter, 8) |
           bit(pic->coding.filter_intra, 9) |
           bit(pic->coding.use_128x128_superblock, 10) |
           bit(pic->coding.screen_content_tools, 11));
   push(p, frame_flags_word(in));
   push(p, reference_word(in));
   push_segments(p, pic);
   push(p, 1u << 17);

   motion_field_refs(in, sel);
   for (unsigned i = 0u; i < 3u; ++i) {
      if (!sel[i]) {
         push_zeros(p, 2u);
         continue;
      }
      const uint8_t *oh = in->ref[sel[i] - 1u]->order_hints;
      push(p, oh[3] | (uint32_t)oh[2] << 8 | (uint32_t)oh[1] << 16 |
              bits(pic->coding.use_ref_frame_mvs ? sel[i] : 0u, 31, 29));
      push(p, oh[7] | (uint32_t)oh[6] << 8 | (uint32_t)oh[5] << 16 | (uint32_t)oh[4] << 24);
   }
   push_zeros(p, 2u);

   push_addr(p, in->work + l->cdf_out);
   push_addr(p, in->work + l->cdf_in);
   push_addr(p, in->work + l->above_info);
   push_addr(p, in->seg);
   push_addr(p, in->prev_seg);
   push_addr(p, in->cur_addr.motion_field);
   for (unsigned i = 0u; i < 3u; ++i)
      push_addr(p, sel[i] ? in->ref_addr[sel[i] - 1u].motion_field : 0u);

   bool qmatrix = pic->quantization.qm_y != 0xffu;
   push(p, bit(pic->quantization.delta_q_present, 31) |
           bits(pic->quantization.delta_q_res, 30, 29) |
           bits(pic->quantization.base_qindex, 28, 21) |
           bits((uint32_t)(int32_t)pic->quantization.y_dc_delta_q, 20, 14) |
           bits((uint32_t)(int32_t)pic->quantization.u_dc_delta_q, 13, 7) |
           bits((uint32_t)(int32_t)pic->quantization.u_ac_delta_q, 6, 0));
   push(p, bits((uint32_t)(int32_t)pic->quantization.v_dc_delta_q, 26, 20) |
           bits((uint32_t)(int32_t)pic->quantization.v_ac_delta_q, 19, 13) |
           bit(qmatrix, 12) |
           (qmatrix ? bits(pic->quantization.qm_y, 11, 8) |
                      bits(pic->quantization.qm_u, 7, 4) |
                      bits(pic->quantization.qm_v, 3, 0) : 0u));

   const CHAR *rd = pic->loop_filter.ref_deltas;
   push(p, bit(pic->loop_filter.delta_lf_present, 31) |
           bits(pic->loop_filter.delta_lf_res, 30, 29) |
           bit(pic->loop_filter.delta_lf_multi, 28) |
           bit(pic->loop_filter.mode_ref_delta_enabled, 27) |
           bits(pic->loop_filter.sharpness_level, 26, 24) |
           bits(pic->loop_filter.filter_level[0], 23, 18) |
           bits(pic->loop_filter.filter_level[1], 17, 12) |
           bits(pic->loop_filter.filter_level_u, 11, 6) |
           bits(pic->loop_filter.filter_level_v, 5, 0));
   for (unsigned i = 0u; i < 8u; i += 4u)
      push(p, bits((uint32_t)(int32_t)rd[i], 27, 21) |
              bits((uint32_t)(int32_t)rd[i + 1u], 20, 14) |
              bits((uint32_t)(int32_t)rd[i + 2u], 13, 7) |
              bits((uint32_t)(int32_t)rd[i + 3u], 6, 0));
   push(p, bits((uint32_t)(int32_t)pic->loop_filter.mode_deltas[0], 13, 7) |
           bits((uint32_t)(int32_t)pic->loop_filter.mode_deltas[1], 6, 0));

   for (unsigned i = 0u; i < 4u; ++i)
      push(p, (i == 0u ? bit(pic->coding.cdef && !f->intrabc && !only_4x4, 28) |
                         bits(pic->cdef.damping, 27, 26) |
                         bits(pic->cdef.bits, 25, 24) : 0u) |
              cdef_strengths(pic, 2u * i) << 12 | cdef_strengths(pic, 2u * i + 1u));

   push(p, bit(pic->coding.superres, 31) |
           (pic->coding.superres ? bits(pic->superres_denom - 1u, 30, 28) : 0u) |
           bits(f->upscaled_w - 1u, 16, 0));
   push(p, upscale_word(f->coded_w, f->upscaled_w, 0u));
   push(p, upscale_word(f->coded_w, f->upscaled_w, 1u));

   const UCHAR *lr = pic->loop_filter.frame_restoration_type;
   uint32_t unit[3] = { 3u, 3u, 3u };
   if (lr[0] || lr[1] || lr[2])
      for (unsigned i = 0u; i < 3u; ++i)
         if (pic->loop_filter.log2_restoration_unit_size[i] >= 5u)
            unit[i] = pic->loop_filter.log2_restoration_unit_size[i] - 5u;
   push(p, bits(lr[0], 11, 10) | bits(lr[1], 9, 8) | bits(lr[2], 7, 6) |
           bits(unit[0], 5, 4) | bits(unit[1], 3, 2) | bits(unit[2], 1, 0));
   push_zeros(p, 2u);

   push_addr(p, in->work + l->pipe_state);
   push_addr(p, in->work + l->ip_above);
   push_addr(p, in->work + l->lf_above);
   push_addr(p, in->work + l->lf_above_info);
   push_addr(p, l->has_left ? in->work + l->lf_left : 0u);
   push_addr(p, l->has_left ? in->work + l->lf_left_info : 0u);
   push_addr(p, l->has_superres_left ? in->work + l->superres_left : 0u);
   push_addr(p, in->work + l->rf_above_info);
   push_addr(p, l->has_left ? in->work + l->sr_left : 0u);
   push_addr(p, l->has_left ? in->work + l->rf_left_info : 0u);
   push_addr(p, l->has_left ? in->work + l->rf_left : 0u);
   push(p, 0u);

   for (unsigned i = 0u; i < 4u; ++i)
      push_addr(p, in->cur_addr.comp[i]);
   push_addr(p, 0u);
   push_addr(p, in->y);
   push(p, in->bytes_per_line);
   push_addr(p, in->uv);
   push(p, in->bytes_per_line);
   push(p, 0u);
   /* DXVA has no render size, and it only tells how to show the picture. */
   push(p, size_word(f->upscaled_w, f->coded_h));

   if (!f->intra || f->intrabc)
      push_references(p, in);
}

static void
push_tiles(struct prog *p, const struct aurora_av1_program_info *in)
{
   const struct aurora_av1_frame *f = in->frame;
   uint32_t count = f->tile_cols * f->tile_rows;

   for (uint32_t i = 0u; i < count; ++i) {
      uint32_t col = i % f->tile_cols, row = i / f->tile_cols;
      uint64_t data = in->bitstream + f->tiles[i].offset;
      /* The tile whose CDFs become the picture's. */
      bool save = !f->pic.coding.disable_frame_end_update_cdf &&
                  i == f->pic.tiles.context_update_id;

      push(p, OP_CODED_DATA | bits((uint32_t)(data >> 32), 12, 0));
      push(p, (uint32_t)data);
      push(p, f->tiles[i].size);
      push(p, OP_TILE_START | bits(f->row_start[row], 23, 12) | bits(f->col_start[col], 11, 0));
      push(p, bit(save, 31) | bits(col, 27, 24) |
              bits(f->row_start[row + 1u] - 1u, 23, 12) |
              bits(f->col_start[col + 1u] - 1u, 11, 0));
      push(p, OP_EXEC | (i + 1u == count ? OP_EXEC_END : 0u));
   }
}

uint32_t
aurora_av1_build_program(const struct aurora_av1_program_info *info,
                         uint32_t *words, uint32_t max_words)
{
   struct prog p = { .words = words, .cap = max_words };

   push(&p, OP_EXEC | OP_EXEC_START);
   push_header(&p, info);
   push_tiles(&p, info);
   return p.overflow ? 0u : p.n;
}
