/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "agx_nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/u_dynarray.h"

/*
 * Lower packed 4x8-bit dot products ([su]dot_4x8_[iu]add and the _sat forms)
 * for AGX, which has no byte operands but multiplies 16-bit register halves,
 * each widened by its own sign, into a 32-bit addend (16x16+32 imad), and
 * adds sign-extended halves for free in iadd. NIR's generic lowering
 * extracts every byte on its own, two instructions per signed byte. Here
 * each operand is split with whole-word masks instead, so a byte lands in
 * the half the multiply reads:
 *
 *    x & 0x00ff00ff         halves x0, x2            (zero-extended bytes)
 *    (x >> 8) & 0x00ff00ff  halves x1, x3
 *    (x << 8) & 0xff00ff00  halves 256*x0, 256*x2    (exact as s16 for
 *    x & 0xff00ff00         halves 256*x1, 256*x3     signed bytes)
 */

#define EVEN_BYTES 0x00ff00ffu
#define ODD_BYTES  0xff00ff00u
#define BYTE_SIGNS 0x80808080u

/*
 * Each sudot_4x8 term's scaled dot256 lies in [-33,423,360, +33,162,240], so
 * up to 64 chained terms accumulate directly in signed 32-bit integer range
 * ([-2,139,095,040, +2,122,383,360]) without overflow, sharing a single >> 8
 * and accumulator add.
 */
#define MAX_SUDOT_CHAIN_CHUNK 64u

/*
 * Each sdot_4x8 term carries a +2 bias across its two pairs; chunking at 127
 * terms keeps 2 * chunk (<= 254) inside AGX's 8-bit inline immediate.
 */
#define MAX_SDOT_CHAIN_CHUNK 127u

enum dot_kind {
   DOT_UDOT,
   DOT_SUDOT_XY,
   DOT_SUDOT_YX,
   DOT_SDOT,
};

/* Conservative bitmask of bits provably zero in a <=32-bit scalar (bits at or
 * above bit_size are always reported zero). Used to detect packed 4x8 operands
 * whose 4 byte sign bits (0x80808080) are known zero so signed byte products
 * can safely use unsigned half splitting and 64-term sudot accumulation. */
static uint32_t
known_zero_bits(nir_scalar s, unsigned depth)
{
   s = nir_scalar_chase_movs(s);
   const unsigned bs = s.def->bit_size;
   if (bs > 32)
      return 0;

   const uint32_t hi_zero = bs < 32 ? (~0u << bs) : 0u;
   if (depth > 8)
      return hi_zero;

   if (nir_scalar_is_const(s))
      return (~(uint32_t)nir_scalar_as_uint(s)) | hi_zero;

   if (!nir_scalar_is_alu(s))
      return hi_zero;

   const nir_op op = nir_scalar_alu_op(s);
   const uint32_t bs_mask = ~hi_zero;

   switch (op) {
   case nir_op_iand:
      return known_zero_bits(nir_scalar_chase_alu_src(s, 0), depth + 1) |
             known_zero_bits(nir_scalar_chase_alu_src(s, 1), depth + 1) |
             hi_zero;
   case nir_op_ior:
   case nir_op_ixor:
      return (known_zero_bits(nir_scalar_chase_alu_src(s, 0), depth + 1) &
              known_zero_bits(nir_scalar_chase_alu_src(s, 1), depth + 1)) |
             hi_zero;
   case nir_op_ushr: {
      nir_scalar sh_s = nir_scalar_chase_alu_src(s, 1);
      if (!nir_scalar_is_const(sh_s))
         return hi_zero;
      const unsigned sh = nir_scalar_as_uint(sh_s) & (bs - 1);
      const uint32_t z0 =
         known_zero_bits(nir_scalar_chase_alu_src(s, 0), depth + 1) & bs_mask;
      return (z0 >> sh) | (sh ? (~0u << (bs - sh)) : 0u) | hi_zero;
   }
   case nir_op_ishl: {
      nir_scalar sh_s = nir_scalar_chase_alu_src(s, 1);
      if (!nir_scalar_is_const(sh_s))
         return hi_zero;
      const unsigned sh = nir_scalar_as_uint(sh_s) & (bs - 1);
      const uint32_t z0 =
         known_zero_bits(nir_scalar_chase_alu_src(s, 0), depth + 1);
      return ((z0 << sh) | (sh ? ((1u << sh) - 1u) : 0u)) | hi_zero;
   }
   case nir_op_u2u16:
   case nir_op_u2u32:
      return known_zero_bits(nir_scalar_chase_alu_src(s, 0), depth + 1) |
             hi_zero;
   case nir_op_bcsel:
      return (known_zero_bits(nir_scalar_chase_alu_src(s, 1), depth + 1) &
              known_zero_bits(nir_scalar_chase_alu_src(s, 2), depth + 1)) |
             hi_zero;
   case nir_op_ubfe:
   case nir_op_ubitfield_extract: {
      nir_scalar bits_s = nir_scalar_chase_alu_src(s, 2);
      if (!nir_scalar_is_const(bits_s))
         return hi_zero;
      const unsigned bits = nir_scalar_as_uint(bits_s);
      if (bits == 0)
         return ~0u;
      if (bits < bs)
         return (~0u << bits) | hi_zero;
      return hi_zero;
   }
   case nir_op_imul: {
      if (bs != 32)
         return hi_zero;
      for (unsigned i = 0; i < 2; ++i) {
         nir_scalar c = nir_scalar_chase_alu_src(s, i);
         if (nir_scalar_is_const(c) && nir_scalar_as_uint(c) == 0x01010101u) {
            const uint32_t zv =
               known_zero_bits(nir_scalar_chase_alu_src(s, 1 - i), depth + 1);
            if ((zv & 0xffffff00u) == 0xffffff00u)
               return (zv & 0xffu) * 0x01010101u;
         }
      }
      return 0;
   }
   case nir_op_pack_32_2x16_split: {
      const uint32_t z0 =
         known_zero_bits(nir_scalar_chase_alu_src(s, 0), depth + 1) & 0xffffu;
      const uint32_t z1 =
         known_zero_bits(nir_scalar_chase_alu_src(s, 1), depth + 1) & 0xffffu;
      return z0 | (z1 << 16);
   }
   case nir_op_pack_32_4x8_split: {
      uint32_t z = 0;
      for (unsigned i = 0; i < 4; ++i) {
         z |= (known_zero_bits(nir_scalar_chase_alu_src(s, i), depth + 1) &
               0xffu)
              << (i * 8);
      }
      return z;
   }
   case nir_op_pack_32_4x8: {
      nir_alu_instr *alu = nir_instr_as_alu(nir_def_instr(s.def));
      uint32_t z = 0;
      for (unsigned i = 0; i < 4; ++i) {
         nir_scalar comp = {alu->src[0].src.ssa, alu->src[0].swizzle[i]};
         z |= (known_zero_bits(comp, depth + 1) & 0xffu) << (i * 8);
      }
      return z;
   }
   default:
      return hi_zero;
   }
}

static bool
bytes_nonneg(nir_scalar s)
{
   return (known_zero_bits(s, 0) & BYTE_SIGNS) == BYTE_SIGNS;
}

static enum dot_kind
classify_dot(const nir_alu_instr *alu)
{
   switch (alu->op) {
   case nir_op_udot_4x8_uadd:
   case nir_op_udot_4x8_uadd_sat:
      return DOT_UDOT;
   case nir_op_sudot_4x8_iadd:
   case nir_op_sudot_4x8_iadd_sat: {
      nir_scalar sx = {alu->src[0].src.ssa, alu->src[0].swizzle[0]};
      return bytes_nonneg(sx) ? DOT_UDOT : DOT_SUDOT_XY;
   }
   case nir_op_sdot_4x8_iadd:
   case nir_op_sdot_4x8_iadd_sat: {
      nir_scalar sx = {alu->src[0].src.ssa, alu->src[0].swizzle[0]};
      nir_scalar sy = {alu->src[1].src.ssa, alu->src[1].swizzle[0]};
      const bool nx = bytes_nonneg(sx);
      const bool ny = bytes_nonneg(sy);
      if (nx && ny)
         return DOT_UDOT;
      if (ny)
         return DOT_SUDOT_XY;
      if (nx)
         return DOT_SUDOT_YX;
      return DOT_SDOT;
   }
   default:
      return DOT_SDOT;
   }
}

static nir_def *
half(nir_builder *b, nir_def *x, unsigned i)
{
   /* Every half used here is in signed 16-bit range (bytes 0..255 or
    * 256 * -128..127), so sign extension is exact and fuses into imad/iadd.
    */
   return nir_i2i32(b, i ? nir_unpack_32_2x16_split_y(b, x)
                         : nir_unpack_32_2x16_split_x(b, x));
}

/* acc + xe.lo*ye.lo + xo.lo*yo.lo + xe.hi*ye.hi + xo.hi*yo.hi.
 * Pairing even and odd products per 16-bit half (matching lower_sdot())
 * avoids scheduling regressions on high-pressure wide-tile MMQ loops. */
static nir_def *
mad_halves(nir_builder *b, nir_def *xe, nir_def *xo, nir_def *ye, nir_def *yo,
           nir_def *acc)
{
   for (unsigned i = 0; i < 2; ++i) {
      nir_def *p0 = nir_imul(b, half(b, xe, i), half(b, ye, i));
      acc = acc ? nir_iadd(b, p0, acc) : p0;
      nir_def *p1 = nir_imul(b, half(b, xo, i), half(b, yo, i));
      acc = nir_iadd(b, p1, acc);
   }
   return acc;
}

/* (lo, hi) halves = the bytes of x, zero-extended.
 * Runs after nir_opt_algebraic, so fold common masked/shifted/splatted inputs
 * directly so dead outer masks and redundant shifts vanish cleanly. */
static void
split_unsigned(nir_builder *b, nir_def *x, nir_def **even, nir_def **odd)
{
   nir_scalar s = nir_scalar_chase_movs(nir_get_scalar(x, 0));

   if (nir_scalar_is_alu(s) && nir_scalar_alu_op(s) == nir_op_imul) {
      for (unsigned i = 0; i < 2; ++i) {
         nir_scalar c = nir_scalar_chase_alu_src(s, i);
         if (nir_scalar_is_const(c) && nir_scalar_as_uint(c) == 0x01010101u) {
            nir_scalar v = nir_scalar_chase_alu_src(s, 1 - i);
            if ((known_zero_bits(v, 0) & 0xffffff00u) == 0xffffff00u) {
               nir_def *vd = nir_channel(b, v.def, v.comp);
               nir_def *pair = nir_ior(b, vd, nir_ishl_imm(b, vd, 16));
               *even = pair;
               *odd = pair;
               return;
            }
         }
      }
   }

   if (nir_scalar_is_alu(s) && nir_scalar_alu_op(s) == nir_op_iand) {
      for (unsigned i = 0; i < 2; ++i) {
         nir_scalar cm = nir_scalar_chase_alu_src(s, i);
         if (!nir_scalar_is_const(cm))
            continue;

         const uint32_t mask = nir_scalar_as_uint(cm);
         const uint32_t even_mask = mask & EVEN_BYTES;
         const uint32_t odd_mask = (mask >> 8) & EVEN_BYTES;
         nir_scalar v = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1 - i));
         nir_def *vd = nir_channel(b, v.def, v.comp);

         *even = even_mask ? nir_iand_imm(b, vd, even_mask) : nir_imm_int(b, 0);

         if (!odd_mask) {
            *odd = nir_imm_int(b, 0);
         } else if (nir_scalar_is_alu(v) &&
                    nir_scalar_alu_op(v) == nir_op_ushr &&
                    nir_scalar_is_const(nir_scalar_chase_alu_src(v, 1))) {
            const unsigned sh =
               nir_scalar_as_uint(nir_scalar_chase_alu_src(v, 1)) & 31u;
            if (sh >= 24) {
               *odd = nir_imm_int(b, 0);
            } else {
               nir_scalar base = nir_scalar_chase_alu_src(v, 0);
               nir_def *bd = nir_channel(b, base.def, base.comp);
               *odd = nir_iand_imm(b, nir_ushr_imm(b, bd, sh + 8), odd_mask);
            }
         } else {
            *odd = nir_iand_imm(b, nir_ushr_imm(b, vd, 8), odd_mask);
         }
         return;
      }
   }

   *even = nir_iand_imm(b, x, EVEN_BYTES);
   *odd = nir_iand_imm(b, nir_ushr_imm(b, x, 8), EVEN_BYTES);
}

/* (lo, hi) halves = 256 times the bytes of x as signed. */
static void
split_signed_x256(nir_builder *b, nir_def *x, nir_def **even, nir_def **odd)
{
   *even = nir_iand_imm(b, nir_ishl_imm(b, x, 8), ODD_BYTES);
   *odd = nir_iand_imm(b, x, ODD_BYTES);
}

static nir_def *
lower_udot(nir_builder *b, nir_def *x, nir_def *y, nir_def *acc)
{
   nir_def *xe, *xo, *ye, *yo;
   split_unsigned(b, x, &xe, &xo);
   split_unsigned(b, y, &ye, &yo);
   return mad_halves(b, xe, xo, ye, yo, acc);
}

/*
 * Signed: the products of the x256 halves are 65536 * x_i * y_i. A pair
 * s = x_i*y_i + x_j*y_j lies in [-32512, 32768], so s - 1 fits in 16 bits
 * and sits exactly in the high half of 65536 * (s - 1). Two such pairs are
 * then summed by a sign-extending add, with no shift.
 */
static nir_def *
lower_sdot(nir_builder *b, nir_def *x, nir_def *y, nir_def *acc,
           bool standalone)
{
   nir_def *xe, *xo, *ye, *yo;
   split_signed_x256(b, x, &xe, &xo);
   split_signed_x256(b, y, &ye, &yo);

   /* A chain accounts for the bias once per chunk. Keep the running
    * accumulator so the first pair dies before forming the second. Without
    * an accumulator add the two halves first: adding an immediate to a
    * single half would require widening it on AGX3C.
    */
   const bool bias_after = standalone && !acc;
   if (standalone && acc)
      acc = nir_iadd_imm(b, acc, 2);

   for (unsigned i = 0; i < 2; ++i) {
      nir_def *t =
         nir_iadd_imm(b, nir_imul(b, half(b, xe, i), half(b, ye, i)), -65536);
      t = nir_iadd(b, nir_imul(b, half(b, xo, i), half(b, yo, i)), t);
      nir_def *pair = half(b, t, 1);
      acc = acc ? nir_iadd(b, acc, pair) : pair;
   }
   return bias_after ? nir_iadd_imm(b, acc, 2) : acc;
}

/*
 * Mixed: signed x256 halves of x times unsigned halves of y give 256 times
 * the dot product, whose magnitude is below 2^17 * 256.
 */
static nir_def *
lower_sudot(nir_builder *b, nir_def *x, nir_def *y, nir_def *acc)
{
   nir_def *xe, *xo, *ye, *yo;
   split_signed_x256(b, x, &xe, &xo);
   split_unsigned(b, y, &ye, &yo);
   nir_def *dot256 = mad_halves(b, xe, xo, ye, yo, NULL);
   nir_def *dot = nir_ishr_imm(b, dot256, 8);
   return acc ? nir_iadd(b, dot, acc) : dot;
}

/* Where the backend widens 16-bit imad operands first, the generic form: one
 * extract per byte. */
static nir_def *
lower_bytes(nir_builder *b, nir_def *x, nir_def *y, nir_def *acc, bool sx,
            bool sy)
{
   for (unsigned i = 0; i < 4; ++i) {
      nir_def *xi = sx ? nir_extract_i8_imm(b, x, i) : nir_extract_u8_imm(b, x, i);
      nir_def *yi = sy ? nir_extract_i8_imm(b, y, i) : nir_extract_u8_imm(b, y, i);
      nir_def *p = nir_imul(b, xi, yi);
      acc = acc ? nir_iadd(b, p, acc) : p;
   }
   return acc;
}

static bool
is_chainable_dot_op(nir_op op)
{
   return op == nir_op_sudot_4x8_iadd || op == nir_op_sdot_4x8_iadd;
}

static nir_alu_instr *
chain_next(const nir_alu_instr *alu)
{
   if (!is_chainable_dot_op(alu->op) || alu->def.num_components != 1 ||
       !list_is_singular(&alu->def.uses))
      return NULL;

   nir_src *use = list_first_entry(&alu->def.uses, nir_src, use_link);
   if (nir_src_is_if(use))
      return NULL;

   nir_instr *parent = nir_src_use_instr(use);
   if (parent->type != nir_instr_type_alu ||
       parent->block != alu->instr.block)
      return NULL;

   nir_alu_instr *next = nir_instr_as_alu(parent);
   if (next->op != alu->op || next->def.num_components != 1 ||
       use != &next->src[2].src || next->src[2].swizzle[0] != 0)
      return NULL;

   return next;
}

static nir_alu_instr *
chain_prev(const nir_alu_instr *alu)
{
   if (!is_chainable_dot_op(alu->op) || alu->def.num_components != 1 ||
       alu->src[2].swizzle[0] != 0)
      return NULL;

   nir_instr *def_instr = nir_def_instr(alu->src[2].src.ssa);
   if (def_instr->type != nir_instr_type_alu ||
       def_instr->block != alu->instr.block)
      return NULL;

   nir_alu_instr *prev = nir_instr_as_alu(def_instr);
   return chain_next(prev) == alu ? prev : NULL;
}

/* Chains are collected from the last use back to the first definition.
 * Consume them from the end in contiguous runs of compatible lowering kinds
 * (udot / sudot / sdot) so sdot chains whose operands have known-zero byte
 * sign bits use the 64-term sudot accumulator (or shift-free udot) cleanly.
 */
static void
lower_dot_chain(nir_builder *b, nir_alu_instr **chain, unsigned len)
{
   nir_alu_instr *first = chain[len - 1];
   const bool acc_is_const = nir_src_is_const(first->src[2].src);
   const uint32_t acc_const =
      acc_is_const
         ? nir_src_comp_as_uint(first->src[2].src, first->src[2].swizzle[0])
         : 0;

   b->cursor = nir_before_instr(&first->instr);
   nir_def *acc = acc_is_const ? NULL : nir_ssa_for_alu_src(b, first, 2);
   uint32_t pending_const = acc_is_const ? acc_const : 0;

   for (unsigned pos = 0; pos < len;) {
      nir_alu_instr *head = chain[len - 1 - pos];
      const enum dot_kind head_kind = classify_dot(head);

      if (head_kind == DOT_UDOT) {
         if (pending_const != 0 && !acc) {
            b->cursor = nir_before_instr(&head->instr);
            acc = nir_imm_int(b, pending_const);
            pending_const = 0;
         }
         while (pos < len && classify_dot(chain[len - 1 - pos]) == DOT_UDOT) {
            nir_alu_instr *cur = chain[len - 1 - pos];
            b->cursor = nir_before_instr(&cur->instr);
            nir_def *x = nir_ssa_for_alu_src(b, cur, 0);
            nir_def *y = nir_ssa_for_alu_src(b, cur, 1);
            acc = lower_udot(b, x, y, acc);
            ++pos;
         }
         continue;
      }

      if (head_kind == DOT_SUDOT_XY || head_kind == DOT_SUDOT_YX) {
         unsigned run_end = pos;
         while (run_end < len) {
            const enum dot_kind k = classify_dot(chain[len - 1 - run_end]);
            if (k != DOT_SUDOT_XY && k != DOT_SUDOT_YX)
               break;
            ++run_end;
         }

         while (pos < run_end) {
            const unsigned chunk = MIN2(MAX_SUDOT_CHAIN_CHUNK, run_end - pos);
            nir_def *sum256 = NULL;

            for (unsigned i = 0; i < chunk; ++i) {
               nir_alu_instr *cur = chain[len - 1 - pos - i];
               const enum dot_kind k = classify_dot(cur);
               b->cursor = nir_before_instr(&cur->instr);
               nir_def *x =
                  nir_ssa_for_alu_src(b, cur, k == DOT_SUDOT_YX ? 1 : 0);
               nir_def *y =
                  nir_ssa_for_alu_src(b, cur, k == DOT_SUDOT_YX ? 0 : 1);
               nir_def *xe, *xo, *ye, *yo;
               split_signed_x256(b, x, &xe, &xo);
               split_unsigned(b, y, &ye, &yo);
               sum256 = mad_halves(b, xe, xo, ye, yo, sum256);
            }

            nir_def *dot = nir_ishr_imm(b, sum256, 8);
            if (acc) {
               acc = nir_iadd(b, dot, acc);
            } else if (pending_const != 0) {
               acc = nir_iadd_imm(b, dot, pending_const);
               pending_const = 0;
            } else {
               acc = dot;
            }
            pos += chunk;
         }
         continue;
      }

      /* DOT_SDOT run */
      unsigned run_end = pos;
      while (run_end < len && classify_dot(chain[len - 1 - run_end]) == DOT_SDOT)
         ++run_end;

      while (pos < run_end) {
         const unsigned chunk = MIN2(MAX_SDOT_CHAIN_CHUNK, run_end - pos);
         if (acc) {
            b->cursor = nir_before_instr(&chain[len - 1 - pos]->instr);
            acc = nir_iadd_imm(b, acc, 2u * chunk);
         } else {
            pending_const += 2u * chunk;
         }

         for (unsigned i = 0; i < chunk; ++i) {
            nir_alu_instr *cur = chain[len - 1 - pos - i];
            b->cursor = nir_before_instr(&cur->instr);
            nir_def *x = nir_ssa_for_alu_src(b, cur, 0);
            nir_def *y = nir_ssa_for_alu_src(b, cur, 1);
            acc = lower_sdot(b, x, y, acc, false);
         }

         if (pending_const != 0) {
            acc = nir_iadd_imm(b, acc, pending_const);
            pending_const = 0;
         }
         pos += chunk;
      }
   }

   nir_def_rewrite_uses(&chain[0]->def, acc);
   for (unsigned i = 0; i < len; ++i)
      nir_instr_remove(&chain[i]->instr);
}

static bool
lower_single(nir_builder *b, nir_alu_instr *alu, bool half_operands)
{
   bool sx = true, sy = true, sat = false;
   switch (alu->op) {
   case nir_op_udot_4x8_uadd_sat:
      sat = true;
      FALLTHROUGH;
   case nir_op_udot_4x8_uadd:
      sx = sy = false;
      break;
   case nir_op_sdot_4x8_iadd_sat:
      sat = true;
      FALLTHROUGH;
   case nir_op_sdot_4x8_iadd:
      break;
   case nir_op_sudot_4x8_iadd_sat:
      sat = true;
      FALLTHROUGH;
   case nir_op_sudot_4x8_iadd:
      sy = false;
      break;
   default:
      return false;
   }

   b->cursor = nir_before_instr(&alu->instr);
   nir_def *x = nir_ssa_for_alu_src(b, alu, 0);
   nir_def *y = nir_ssa_for_alu_src(b, alu, 1);
   nir_def *acc = nir_ssa_for_alu_src(b, alu, 2);
   const bool zero_acc =
      !sat && nir_src_is_const(alu->src[2].src) &&
      nir_src_comp_as_uint(alu->src[2].src, alu->src[2].swizzle[0]) == 0;
   nir_def *add = (sat || zero_acc) ? NULL : acc;

   nir_def *r;
   if (!half_operands) {
      r = lower_bytes(b, x, y, add, sx, sy);
   } else {
      switch (classify_dot(alu)) {
      case DOT_UDOT:
         r = lower_udot(b, x, y, add);
         break;
      case DOT_SUDOT_XY:
         r = lower_sudot(b, x, y, add);
         break;
      case DOT_SUDOT_YX:
         r = lower_sudot(b, y, x, add);
         break;
      case DOT_SDOT:
         r = lower_sdot(b, x, y, add, true);
         break;
      }
   }

   if (sat)
      r = sx ? nir_iadd_sat(b, r, acc) : nir_uadd_sat(b, r, acc);

   nir_def_replace(&alu->def, r);
   return true;
}

static bool
lower_impl(nir_function_impl *impl, bool half_operands)
{
   nir_builder b = nir_builder_create(impl);
   struct util_dynarray chain = UTIL_DYNARRAY_INIT;
   bool progress = false;

   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;

         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if (half_operands && is_chainable_dot_op(alu->op)) {
            if (chain_next(alu) != NULL)
               continue;

            nir_alu_instr *prev = chain_prev(alu);
            if (prev != NULL) {
               util_dynarray_clear(&chain);
               util_dynarray_append(&chain, alu);
               for (nir_alu_instr *cur = prev; cur != NULL;
                    cur = chain_prev(cur))
                  util_dynarray_append(&chain, cur);

               nir_alu_instr **nodes = chain.data;
               const unsigned len =
                  util_dynarray_num_elements(&chain, nir_alu_instr *);
               lower_dot_chain(&b, nodes, len);
               progress = true;
               continue;
            }
         }

         progress |= lower_single(&b, alu, half_operands);
      }
   }

   util_dynarray_fini(&chain);
   return nir_progress(progress, impl, nir_metadata_control_flow);
}

/* half_operands: the backend keeps 16-bit imad and iadd operands, each widened
 * by its own sign, instead of widening them into registers first. */
bool
agx_nir_lower_dot_4x8(nir_shader *shader, bool half_operands)
{
   bool progress = false;
   nir_foreach_function_impl(impl, shader) {
      progress |= lower_impl(impl, half_operands);
   }
   return progress;
}
