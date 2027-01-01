/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * AV1 film grain synthesis. Section numbers refer to the AV1 bitstream
 * specification.
 *
 * The specification builds a noise image of the whole picture. Here it is
 * made and applied one stripe of 32 rows at a time; the two rows a stripe
 * shares with the next one are kept in "tail".
 */
#include "aurora_video_av1_grain.h"

#include <string.h>

#include "util/macros.h"

/* The specification's Gaussian_Sequence. */
#include "amd/common/ac_vcn_av1_default.h"

/* The plain code is the reference for the tests and does the rows' ends. */
#if defined(__aarch64__) && !defined(AURORA_AV1_GRAIN_NO_VECTOR)
#include <arm_neon.h>
#define GRAIN_NEON 1
#else
#define GRAIN_NEON 0
#endif

#define LUMA_W   82
#define LUMA_H   73
#define CHROMA_W 44
#define CHROMA_H 38

#define STRIPE_ROWS 32u
#define BLOCK       34u /* 32 samples and the 2 that overlap the next block */

struct grain_plane {
   int16_t *stripe; /* BLOCK rows (half of them for chroma) of "stride" samples */
   int16_t *tail;   /* the rows of the stripe before that overlap this one */
};

struct grain_state {
   int16_t luma[LUMA_H][LUMA_W];
   int16_t chroma[2][CHROMA_H][CHROMA_W];
   uint8_t scaling[3][256];
   int32_t min, max; /* of the noise */
   uint32_t stride;
   uint32_t scaling_shift;
   uint32_t bit_depth;
   int32_t clip_min, clip_max_y, clip_max_uv;
   struct {
      bool on;
      bool from_luma;
      int32_t luma_mult, mult, offset;
   } uv[2];
   struct grain_plane plane[3];
};

static inline int32_t
round2(int32_t v, unsigned n)
{
   return n ? (v + (1 << (n - 1u))) >> n : v;
}

static inline int32_t
clip(int32_t v, int32_t lo, int32_t hi)
{
   return v < lo ? lo : v > hi ? hi : v;
}

/* 7.18.3.2 */
static inline uint32_t
random_bits(uint16_t *reg, unsigned bits)
{
   uint32_t r = *reg;
   uint32_t bit = (r ^ (r >> 1) ^ (r >> 3) ^ (r >> 12)) & 1u;
   r = (r >> 1) | (bit << 15);
   *reg = (uint16_t)r;
   return (r >> (16u - bits)) & ((1u << bits) - 1u);
}

static bool
points_valid(const UCHAR points[][2], unsigned count, unsigned max)
{
   if (count > max)
      return false;
   for (unsigned i = 1u; i < count; ++i) {
      if (points[i][0] <= points[i - 1u][0])
         return false;
   }
   return true;
}

/* 7.18.3.5, scaling lookup initialization */
static void
make_scaling(uint8_t lut[256], const UCHAR points[][2], unsigned count)
{
   if (count == 0u) {
      memset(lut, 0, 256);
      return;
   }
   memset(lut, points[0][1], points[0][0]);
   for (unsigned i = 0u; i + 1u < count; ++i) {
      int32_t dx = points[i + 1u][0] - points[i][0];
      int32_t dy = points[i + 1u][1] - points[i][1];
      int32_t delta = dy * ((65536 + (dx >> 1)) / dx);
      for (int32_t x = 0; x < dx; ++x)
         lut[points[i][0] + x] = (uint8_t)(points[i][1] + ((x * delta + 32768) >> 16));
   }
   unsigned last = points[count - 1u][0];
   memset(lut + last, points[count - 1u][1], 256u - last);
}

/* 7.18.3.3 */
static void
make_noise(int16_t *out, unsigned count, uint16_t seed, unsigned shift, bool on)
{
   if (!on) {
      memset(out, 0, count * sizeof(*out));
      return;
   }
   for (unsigned i = 0u; i < count; ++i)
      out[i] = (int16_t)round2(gaussian_sequence[random_bits(&seed, 11u)], shift);
}

static void
make_templates(struct grain_state *s, const AURORA_DXVA_PicParams_AV1 *pic)
{
   const int lag = pic->film_grain.ar_coeff_lag;
   const unsigned ar_shift = pic->film_grain.ar_coeff_shift_minus6 + 6u;
   const unsigned shift = 12u - s->bit_depth + pic->film_grain.grain_scale_shift;
   const uint16_t seed = pic->film_grain.grain_seed;
   const bool luma_on = pic->film_grain.num_y_points != 0u;

   make_noise(&s->luma[0][0], LUMA_H * LUMA_W, seed, shift, luma_on);
   if (luma_on) {
      for (int y = 3; y < LUMA_H; ++y) {
         for (int x = 3; x < LUMA_W - 3; ++x) {
            const UCHAR *c = pic->film_grain.ar_coeffs_y;
            int32_t sum = 0;
            for (int dy = -lag; dy <= 0; ++dy) {
               for (int dx = -lag; dx <= lag && (dy < 0 || dx < 0); ++dx)
                  sum += (*c++ - 128) * s->luma[y + dy][x + dx];
            }
            s->luma[y][x] =
               (int16_t)clip(s->luma[y][x] + round2(sum, ar_shift), s->min, s->max);
         }
      }
   }

   for (unsigned p = 0u; p < 2u; ++p) {
      make_noise(&s->chroma[p][0][0], CHROMA_H * CHROMA_W,
                 seed ^ (p == 0u ? 0xb524u : 0x49d8u), shift, s->uv[p].on);
      if (!s->uv[p].on)
         continue;
      for (int y = 3; y < CHROMA_H; ++y) {
         for (int x = 3; x < CHROMA_W - 3; ++x) {
            const UCHAR *c = p == 0u ? pic->film_grain.ar_coeffs_cb
                                     : pic->film_grain.ar_coeffs_cr;
            int32_t sum = 0;
            for (int dy = -lag; dy <= 0; ++dy) {
               for (int dx = -lag; dx <= lag && (dy < 0 || dx < 0); ++dx)
                  sum += (*c++ - 128) * s->chroma[p][y + dy][x + dx];
            }
            if (luma_on) {
               const int16_t *l = &s->luma[(y - 3) * 2 + 3][(x - 3) * 2 + 3];
               sum += (*c - 128) *
                      round2(l[0] + l[1] + l[LUMA_W] + l[LUMA_W + 1], 2u);
            }
            s->chroma[p][y][x] = (int16_t)clip(
               s->chroma[p][y][x] + round2(sum, ar_shift), s->min, s->max);
         }
      }
   }
}

/* One block of a stripe, joined with the block to its left. */
static void
put_block(const struct grain_state *s, int16_t *dst, const int16_t *tmpl,
          unsigned tmpl_stride, unsigned rows, unsigned cols, bool blend)
{
   for (unsigned y = 0u; y < rows; ++y) {
      int32_t a = dst[0], b = dst[1];
      memcpy(dst, tmpl, cols * sizeof(*dst));
      if (blend && cols == BLOCK) {
         dst[0] = (int16_t)clip(round2(a * 27 + tmpl[0] * 17, 5u), s->min, s->max);
         dst[1] = (int16_t)clip(round2(b * 17 + tmpl[1] * 27, 5u), s->min, s->max);
      } else if (blend) {
         dst[0] = (int16_t)clip(round2(a * 23 + tmpl[0] * 22, 5u), s->min, s->max);
      }
      dst += s->stride;
      tmpl += tmpl_stride;
   }
}

/* 7.18.3.5, noise stripe and noise image */
static void
make_stripe(struct grain_state *s, const AURORA_DXVA_PicParams_AV1 *pic,
            uint32_t width, unsigned number)
{
   const bool overlap = pic->film_grain.overlap_flag;
   uint16_t reg = pic->film_grain.grain_seed;
   reg ^= (uint16_t)(((number * 37u + 178u) & 255u) << 8);
   reg ^= (uint16_t)((number * 173u + 105u) & 255u);

   for (uint32_t x = 0u; x < (width + 1u) / 2u; x += 16u) {
      uint32_t r = random_bits(&reg, 8u);
      uint32_t ox = r >> 4, oy = r & 15u;
      bool blend = overlap && x > 0u;
      put_block(s, s->plane[0].stripe + x * 2u, &s->luma[9u + oy * 2u][9u + ox * 2u],
                LUMA_W, BLOCK, BLOCK, blend);
      for (unsigned p = 0u; p < 2u; ++p)
         put_block(s, s->plane[1u + p].stripe + x, &s->chroma[p][6u + oy][6u + ox],
                   CHROMA_W, BLOCK / 2u, BLOCK / 2u, blend);
   }

   for (unsigned p = 0u; p < 3u; ++p) {
      const unsigned shared = p == 0u ? 2u : 1u;
      const uint32_t cols = p == 0u ? width : (width + 1u) / 2u;
      int16_t *stripe = s->plane[p].stripe;
      int16_t *tail = s->plane[p].tail;
      for (unsigned y = 0u; y < shared; ++y) {
         int16_t *row = stripe + y * s->stride;
         const int16_t *old = tail + y * s->stride;
         const int32_t wo = p != 0u ? 23 : y == 0u ? 27 : 17;
         const int32_t wn = p != 0u ? 22 : y == 0u ? 17 : 27;
         if (overlap && number > 0u) {
            for (uint32_t x = 0u; x < cols; ++x)
               row[x] = (int16_t)clip(round2(old[x] * wo + row[x] * wn, 5u), s->min, s->max);
         }
      }
      memcpy(tail, stripe + (BLOCK - 2u) / (p == 0u ? 1u : 2u) * s->stride,
             (size_t)shared * s->stride * sizeof(*tail));
   }
}

/* 7.18.3.5, scale_lut */
static inline int32_t
scale_lut(const uint8_t lut[256], int32_t v, unsigned bit_depth)
{
   unsigned shift = bit_depth - 8u;
   unsigned i = (unsigned)v >> shift;
   int32_t rem = v & ((1 << shift) - 1);
   int32_t a = lut[i], b = lut[i < 255u ? i + 1u : 255u];
   return a + round2((b - a) * rem, shift);
}

static inline int32_t
load(const uint8_t *row, uint32_t x, unsigned bit_depth)
{
   return bit_depth == 8u ? row[x] : ((const uint16_t *)row)[x] >> 6;
}

static inline void
store(uint8_t *row, uint32_t x, unsigned bit_depth, int32_t v)
{
   if (bit_depth == 8u)
      row[x] = (uint8_t)v;
   else
      ((uint16_t *)row)[x] = (uint16_t)(v << 6);
}

#if GRAIN_NEON
struct lut_vec {
   uint8x16x4_t t[4];
};

static inline struct lut_vec
lut_load(const uint8_t lut[256])
{
   struct lut_vec v;
   for (unsigned i = 0u; i < 4u; ++i)
      v.t[i] = vld1q_u8_x4(lut + i * 64u);
   return v;
}

static inline uint8x8_t
lut_get(const struct lut_vec *v, uint8x8_t i)
{
   const uint8x8_t step = vdup_n_u8(64);
   uint8x8_t r = vqtbl4_u8(v->t[0], i);
   for (unsigned n = 1u; n < 4u; ++n) {
      i = vsub_u8(i, step);
      r = vqtbx4_u8(r, v->t[n], i);
   }
   return r;
}

/* The noise for 8 samples: Round2(scale_lut(v) * noise, scaling_shift). The
 * scale is at most 255 and the shift at least 8, so the product with
 * 2^(15 - shift) fits, and the rounding of vqrdmulh is that of Round2. */
static inline int16x8_t
noise_get(const struct lut_vec *lut, uint16x8_t v, int16x8_t noise, bool ten,
          int16x8_t up)
{
   int16x8_t scale;
   if (ten) {
      uint8x8_t i = vshrn_n_u16(v, 2);
      int16x8_t a = vreinterpretq_s16_u16(vmovl_u8(lut_get(lut, i)));
      int16x8_t b = vreinterpretq_s16_u16(vmovl_u8(lut_get(lut, vqadd_u8(i, vdup_n_u8(1)))));
      int16x8_t rem = vreinterpretq_s16_u16(vandq_u16(v, vdupq_n_u16(3)));
      scale = vaddq_s16(a, vrshrq_n_s16(vmulq_s16(vsubq_s16(b, a), rem), 2));
   } else {
      scale = vreinterpretq_s16_u16(vmovl_u8(lut_get(lut, vmovn_u16(v))));
   }
   return vqrdmulhq_s16(vshlq_s16(scale, up), noise);
}

static inline uint16x8_t
add_noise(uint16x8_t v, int16x8_t noise, int16x8_t lo, int16x8_t hi)
{
   int16x8_t r = vaddq_s16(vreinterpretq_s16_u16(v), noise);
   return vreinterpretq_u16_s16(vmaxq_s16(lo, vminq_s16(hi, r)));
}
#endif

static void
luma_row(const struct grain_state *s, const uint8_t *src, uint8_t *dst,
         const int16_t *noise, uint32_t width)
{
   uint32_t x = 0u;
#if GRAIN_NEON
   const bool ten = s->bit_depth == 10u;
   const struct lut_vec lut = lut_load(s->scaling[0]);
   const int16x8_t up = vdupq_n_s16((int16_t)(15 - (int)s->scaling_shift));
   const int16x8_t lo = vdupq_n_s16((int16_t)s->clip_min);
   const int16x8_t hi = vdupq_n_s16((int16_t)s->clip_max_y);
   for (; x + 8u <= width; x += 8u) {
      uint16x8_t v = ten ? vshrq_n_u16(vld1q_u16((const uint16_t *)src + x), 6)
                         : vmovl_u8(vld1_u8(src + x));
      v = add_noise(v, noise_get(&lut, v, vld1q_s16(noise + x), ten, up), lo, hi);
      if (ten)
         vst1q_u16((uint16_t *)dst + x, vshlq_n_u16(v, 6));
      else
         vst1_u8(dst + x, vmovn_u16(v));
   }
#endif
   for (; x < width; ++x) {
      int32_t v = load(src, x, s->bit_depth);
      int32_t n = round2(scale_lut(s->scaling[0], v, s->bit_depth) * noise[x],
                         s->scaling_shift);
      store(dst, x, s->bit_depth, clip(v + n, s->clip_min, s->clip_max_y));
   }
}

static void
chroma_row(const struct grain_state *s, const uint8_t *luma, const uint8_t *src,
           uint8_t *dst, const int16_t *const noise[2], uint32_t width)
{
   const uint32_t cols = (width + 1u) / 2u;
   const int32_t top = (1 << s->bit_depth) - 1;
   uint32_t x = 0u;
#if GRAIN_NEON
   const bool ten = s->bit_depth == 10u;
   const struct lut_vec lut[2] = {lut_load(s->scaling[1]), lut_load(s->scaling[2])};
   const int16x8_t up = vdupq_n_s16((int16_t)(15 - (int)s->scaling_shift));
   const int16x8_t lo = vdupq_n_s16((int16_t)s->clip_min);
   const int16x8_t hi = vdupq_n_s16((int16_t)s->clip_max_uv);
   for (; x * 2u + 16u <= width; x += 8u) {
      uint16x8_t avg;
      uint16x8x2_t c;
      if (ten) {
         uint16x8x2_t l = vld2q_u16((const uint16_t *)luma + x * 2u);
         avg = vrhaddq_u16(vshrq_n_u16(l.val[0], 6), vshrq_n_u16(l.val[1], 6));
         c = vld2q_u16((const uint16_t *)src + x * 2u);
         c.val[0] = vshrq_n_u16(c.val[0], 6);
         c.val[1] = vshrq_n_u16(c.val[1], 6);
      } else {
         uint8x8x2_t l = vld2_u8(luma + x * 2u);
         uint8x8x2_t n = vld2_u8(src + x * 2u);
         avg = vmovl_u8(vrhadd_u8(l.val[0], l.val[1]));
         c.val[0] = vmovl_u8(n.val[0]);
         c.val[1] = vmovl_u8(n.val[1]);
      }
      for (unsigned p = 0u; p < 2u; ++p) {
         if (!s->uv[p].on)
            continue;
         uint16x8_t v = avg;
         if (!s->uv[p].from_luma) {
            int16x8_t a = vreinterpretq_s16_u16(avg);
            int16x8_t o = vreinterpretq_s16_u16(c.val[p]);
            int16_t ml = (int16_t)s->uv[p].luma_mult, mc = (int16_t)s->uv[p].mult;
            int32x4_t l = vmlal_n_s16(vmull_n_s16(vget_low_s16(a), ml), vget_low_s16(o), mc);
            int32x4_t h = vmlal_n_s16(vmull_n_s16(vget_high_s16(a), ml), vget_high_s16(o), mc);
            int16x8_t m = vcombine_s16(vshrn_n_s32(l, 6), vshrn_n_s32(h, 6));
            m = vaddq_s16(m, vdupq_n_s16((int16_t)s->uv[p].offset));
            m = vmaxq_s16(vdupq_n_s16(0), vminq_s16(vdupq_n_s16((int16_t)top), m));
            v = vreinterpretq_u16_s16(m);
         }
         c.val[p] = add_noise(c.val[p],
                              noise_get(&lut[p], v, vld1q_s16(noise[p] + x), ten, up), lo, hi);
      }
      if (ten) {
         c.val[0] = vshlq_n_u16(c.val[0], 6);
         c.val[1] = vshlq_n_u16(c.val[1], 6);
         vst2q_u16((uint16_t *)dst + x * 2u, c);
      } else {
         uint8x8x2_t n = {{vmovn_u16(c.val[0]), vmovn_u16(c.val[1])}};
         vst2_u8(dst + x * 2u, n);
      }
   }
#endif
   for (; x < cols; ++x) {
      int32_t l0 = load(luma, x * 2u, s->bit_depth);
      int32_t l1 = load(luma, MIN2(x * 2u + 1u, width - 1u), s->bit_depth);
      int32_t avg = (l0 + l1 + 1) >> 1;
      for (unsigned p = 0u; p < 2u; ++p) {
         int32_t o = load(src, x * 2u + p, s->bit_depth);
         if (s->uv[p].on) {
            int32_t v = avg;
            if (!s->uv[p].from_luma) {
               v = (avg * s->uv[p].luma_mult + o * s->uv[p].mult) >> 6;
               v = clip(v + s->uv[p].offset, 0, top);
            }
            o += round2(scale_lut(s->scaling[1u + p], v, s->bit_depth) * noise[p][x],
                        s->scaling_shift);
            o = clip(o, s->clip_min, s->clip_max_uv);
         }
         store(dst, x * 2u + p, s->bit_depth, o);
      }
   }
}

static uint32_t
stripe_stride(uint32_t width)
{
   /* The last block may start at the last sample. */
   return ALIGN_POT(width + BLOCK, 32u);
}

size_t
aurora_av1_grain_work_size(uint32_t width)
{
   /* Luma: a stripe and 2 rows. Chroma, twice: half a stripe and 1 row. */
   const size_t rows = (BLOCK + 2u) + 2u * (BLOCK / 2u + 1u);
   return sizeof(struct grain_state) + rows * stripe_stride(width) * sizeof(int16_t);
}

bool
aurora_av1_apply_grain(const AURORA_DXVA_PicParams_AV1 *pic, uint32_t bit_depth,
                       uint32_t width, uint32_t height,
                       const struct aurora_av1_grain_image *src,
                       const struct aurora_av1_grain_image *dst, void *work)
{
   if ((bit_depth != 8u && bit_depth != 10u) || width == 0u || height == 0u ||
       !points_valid(pic->film_grain.scaling_points_y, pic->film_grain.num_y_points, 14u) ||
       !points_valid(pic->film_grain.scaling_points_cb, pic->film_grain.num_cb_points, 10u) ||
       !points_valid(pic->film_grain.scaling_points_cr, pic->film_grain.num_cr_points, 10u))
      return false;

   struct grain_state *s = work;
   const bool from_luma = pic->film_grain.chroma_scaling_from_luma;
   const unsigned up = bit_depth - 8u;
   s->bit_depth = bit_depth;
   s->scaling_shift = pic->film_grain.scaling_shift_minus8 + 8u;
   s->min = -(128 << up);
   s->max = (128 << up) - 1;
   if (pic->film_grain.clip_to_restricted_range) {
      s->clip_min = 16 << up;
      s->clip_max_y = 235 << up;
      s->clip_max_uv = (pic->film_grain.matrix_coeff_is_identity ? 235 : 240) << up;
   } else {
      s->clip_min = 0;
      s->clip_max_y = s->clip_max_uv = (256 << up) - 1;
   }

   const bool luma_on = pic->film_grain.num_y_points != 0u;
   make_scaling(s->scaling[0], pic->film_grain.scaling_points_y, pic->film_grain.num_y_points);
   for (unsigned p = 0u; p < 2u; ++p) {
      const bool cb = p == 0u;
      const unsigned points = cb ? pic->film_grain.num_cb_points : pic->film_grain.num_cr_points;
      s->uv[p].on = points != 0u || from_luma;
      s->uv[p].from_luma = from_luma;
      s->uv[p].luma_mult = (cb ? pic->film_grain.cb_luma_mult : pic->film_grain.cr_luma_mult) - 128;
      s->uv[p].mult = (cb ? pic->film_grain.cb_mult : pic->film_grain.cr_mult) - 128;
      s->uv[p].offset =
         (((cb ? pic->film_grain.cb_offset : pic->film_grain.cr_offset) & 0x1ff) - 256) * (1 << up);
      if (from_luma)
         memcpy(s->scaling[1u + p], s->scaling[0], sizeof(s->scaling[0]));
      else
         make_scaling(s->scaling[1u + p],
                      cb ? pic->film_grain.scaling_points_cb : pic->film_grain.scaling_points_cr,
                      points);
   }
   make_templates(s, pic);

   s->stride = stripe_stride(width);
   int16_t *mem = (int16_t *)(s + 1);
   for (unsigned p = 0u; p < 3u; ++p) {
      s->plane[p].stripe = mem;
      mem += (p == 0u ? BLOCK : BLOCK / 2u) * (size_t)s->stride;
      s->plane[p].tail = mem;
      mem += (p == 0u ? 2u : 1u) * (size_t)s->stride;
   }

   const size_t bytes = (size_t)width << (bit_depth > 8u);
   const size_t uv_bytes = (size_t)((width + 1u) & ~1u) << (bit_depth > 8u);
   for (uint32_t top = 0u, number = 0u; top < height; top += STRIPE_ROWS, ++number) {
      make_stripe(s, pic, width, number);
      const uint32_t rows = MIN2(STRIPE_ROWS, height - top);
      for (uint32_t y = 0u; y < rows; ++y) {
         const uint8_t *in = src->y + (top + y) * src->pitch;
         uint8_t *out = dst->y + (top + y) * dst->pitch;
         if (luma_on)
            luma_row(s, in, out, s->plane[0].stripe + y * s->stride, width);
         else
            memcpy(out, in, bytes);
      }
      for (uint32_t y = 0u; y < (rows + 1u) / 2u; ++y) {
         const uint32_t line = top / 2u + y;
         const uint8_t *in = src->uv + line * src->pitch;
         uint8_t *out = dst->uv + line * dst->pitch;
         const int16_t *const noise[2] = {s->plane[1].stripe + y * s->stride,
                                          s->plane[2].stripe + y * s->stride};
         if (s->uv[0].on || s->uv[1].on)
            chroma_row(s, src->y + line * 2u * src->pitch, in, out, noise, width);
         else
            memcpy(out, in, uv_bytes);
      }
   }
   return true;
}
