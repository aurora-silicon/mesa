/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/*
 * AGX fp32 arithmetic and 32-bit int->fp32 conversions round to nearest even
 * on every generation. When a shader declares RoundingModeRTZ(32), lower fp32
 * fadd/fsub/fmul/ffma and 32-bit i2f32/u2f32 in software:
 *
 * - fadd / fsub: Knuth TwoSum using fadd + fneg computes exact residual err
 *   such that x + y == s + err for finite normal inputs with finite sum
 *   (every normal is a multiple of 2^-126, so err is 0 or >= 2^-126 and never
 *   underflows to a denormal). Step s back by 1 ULP when finite inputs
 *   overflow to ±inf (-> ±FLT_MAX) or when finite s has nonzero err of
 *   opposite sign.
 * - fmul: FMA TwoProd computes err = ffma(x, y, -p) (scaling the smaller
 *   operand and p by 2^64 when 0 < |p| < 2^-90 so err never underflows to a
 *   denormal under hardware FTZ32). Step p back by 1 ULP on finite overflow
 *   or opposite-sign nonzero err.
 * - ffma / ffma_weak: Boldo-Melquiond exact FMA error around hardware
 *   r = ffma(a, b, c) using TwoProd(a, b) + TwoSum(p, c) + TwoSum(s - r, e_s)
 *   + TwoSum(t1, e_p) determines the exact sign of (a * b + c) - r.
 * - u2f32 / i2f32 (32-bit int): convert via hardware RTNE and step back 1 ULP
 *   when the round-trip f2u32(r) exceeds the input (or r == 2^32); signed
 *   converts |i| as uint32 (handling INT32_MIN) and restores the sign bit.
 */

#include <math.h>
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "agx_nir.h"

static nir_def *
is_finite_f32(nir_builder *b, nir_def *x)
{
   return nir_flt(b, nir_fabs(b, x), nir_imm_float(b, INFINITY));
}

static nir_def *
is_inf_f32(nir_builder *b, nir_def *x)
{
   return nir_feq(b, nir_fabs(b, x), nir_imm_float(b, INFINITY));
}

static nir_def *
opposite_sign_nonzero(nir_builder *b, nir_def *r, nir_def *err)
{
   nir_def *nz = nir_fneu(b, err, nir_imm_float(b, 0.0f));
   nir_def *opp =
      nir_ine_imm(b, nir_iand_imm(b, nir_ixor(b, r, err), 0x80000000u), 0);
   return nir_iand(b, nz, opp);
}

static nir_def *
step_back_f32(nir_builder *b, nir_def *r, nir_def *cond)
{
   nir_def *stepped = nir_iadd_imm(b, r, -1);
   if (nir_is_denorm_flush_to_zero(b->shader->info.float_controls_execution_mode,
                                   32)) {
      /* Stepping down from ±FLT_MIN (0x00800000 / 0x80800000) yields a
       * denormal; flush to signed zero when FTZ32 is also active. */
      nir_def *subnormal = nir_ieq_imm(b, nir_iand_imm(b, stepped, 0x7f800000u), 0);
      stepped = nir_bcsel(b, subnormal, nir_iand_imm(b, stepped, 0x80000000u),
                          stepped);
   }
   return nir_bcsel(b, cond, stepped, r);
}

static void
twosum_f32(nir_builder *b, nir_def *x, nir_def *y, nir_def **s_out,
           nir_def **err_out)
{
   /* Use fadd + fneg instead of fsub: lower_fsub has already run. */
   nir_def *s = nir_fadd(b, x, y);
   nir_def *v = nir_fadd(b, s, nir_fneg(b, x));
   nir_def *s_minus_v = nir_fadd(b, s, nir_fneg(b, v));
   nir_def *err = nir_fadd(b, nir_fadd(b, x, nir_fneg(b, s_minus_v)),
                           nir_fadd(b, y, nir_fneg(b, v)));
   *s_out = s;
   *err_out = err;
}

static nir_def *
twoprod_err_f32(nir_builder *b, nir_def *x, nir_def *y, nir_def *p)
{
   nir_def *abs_p = nir_fabs(b, p);
   nir_def *tiny = nir_iand(b, nir_flt(b, nir_imm_float(b, 0.0f), abs_p),
                            nir_flt(b, abs_p, nir_imm_float(b, 0x1p-90f)));
   /* When 0 < |p| < 2^-90, the smaller factor has magnitude < 2^-45, so
    * scaling it and p by 2^64 keeps every intermediate normal and <= 2^19. */
   nir_def *x_smaller = nir_flt(b, nir_fabs(b, x), nir_fabs(b, y));
   nir_def *a = nir_bcsel(b, x_smaller, x, y);
   nir_def *c = nir_bcsel(b, x_smaller, y, x);
   nir_def *scale = nir_imm_float(b, 0x1p64f);
   nir_def *err_normal = nir_ffma(b, x, y, nir_fneg(b, p));
   nir_def *err_scaled =
      nir_ffma(b, nir_fmul(b, a, scale), c, nir_fneg(b, nir_fmul(b, p, scale)));
   return nir_bcsel(b, tiny, err_scaled, err_normal);
}

static nir_def *
u2f32_rtz(nir_builder *b, nir_def *u)
{
   nir_def *r = nir_u2f32(b, u);
   /* Values >= 0xffffff80 round up to 2^32 (0x4f800000); all smaller RTNE
    * results convert back to uint32 exactly. */
   nir_def *ovf = nir_ieq_imm(b, r, 0x4f800000u);
   nir_def *back = nir_f2u32(b, r);
   nir_def *rounded_up = nir_ior(b, ovf, nir_ult(b, u, back));
   return nir_bcsel(b, rounded_up, nir_iadd_imm(b, r, -1), r);
}

static bool
lower_fp32_rtz_alu(nir_builder *b, nir_alu_instr *alu, UNUSED void *data)
{
   if (alu->def.bit_size != 32)
      return false;

   const uint32_t saved_ctrl = b->fp_math_ctrl;
   b->cursor = nir_before_instr(&alu->instr);
   b->fp_math_ctrl = nir_fp_no_fast_math;

   nir_def *res = NULL;
   switch (alu->op) {
   case nir_op_u2f32: {
      if (nir_src_bit_size(alu->src[0].src) != 32)
         break;
      nir_def *u = nir_mov_alu(b, alu->src[0], alu->def.num_components);
      res = u2f32_rtz(b, u);
      break;
   }

   case nir_op_i2f32: {
      if (nir_src_bit_size(alu->src[0].src) != 32)
         break;
      nir_def *i = nir_mov_alu(b, alu->src[0], alu->def.num_components);
      /* nir_iabs(INT32_MIN) == 0x80000000u == 2^31 when interpreted as u32. */
      nir_def *mag = u2f32_rtz(b, nir_iabs(b, i));
      res = nir_ior(b, mag, nir_iand_imm(b, i, 0x80000000u));
      break;
   }

   case nir_op_fadd:
   case nir_op_fsub: {
      nir_def *x = nir_mov_alu(b, alu->src[0], alu->def.num_components);
      nir_def *y = nir_mov_alu(b, alu->src[1], alu->def.num_components);
      if (alu->op == nir_op_fsub)
         y = nir_fneg(b, y);

      nir_def *s, *err;
      twosum_f32(b, x, y, &s, &err);

      nir_def *finite_ovf =
         nir_iand(b, nir_iand(b, is_finite_f32(b, x), is_finite_f32(b, y)),
                  is_inf_f32(b, s));
      nir_def *rounded_up =
         nir_iand(b, is_finite_f32(b, s), opposite_sign_nonzero(b, s, err));
      res = step_back_f32(b, s, nir_ior(b, finite_ovf, rounded_up));
      break;
   }

   case nir_op_fmul: {
      nir_def *x = nir_mov_alu(b, alu->src[0], alu->def.num_components);
      nir_def *y = nir_mov_alu(b, alu->src[1], alu->def.num_components);
      nir_def *p = nir_fmul(b, x, y);
      nir_def *err = twoprod_err_f32(b, x, y, p);

      nir_def *finite_ovf =
         nir_iand(b, nir_iand(b, is_finite_f32(b, x), is_finite_f32(b, y)),
                  is_inf_f32(b, p));
      nir_def *rounded_up =
         nir_iand(b, is_finite_f32(b, p), opposite_sign_nonzero(b, p, err));
      res = step_back_f32(b, p, nir_ior(b, finite_ovf, rounded_up));
      break;
   }

   case nir_op_ffma:
   case nir_op_ffma_weak: {
      nir_def *a = nir_mov_alu(b, alu->src[0], alu->def.num_components);
      nir_def *c = nir_mov_alu(b, alu->src[1], alu->def.num_components);
      nir_def *d = nir_mov_alu(b, alu->src[2], alu->def.num_components);

      nir_def *r = nir_ffma(b, a, c, d);
      nir_def *all_finite =
         nir_iand(b, nir_iand(b, is_finite_f32(b, a), is_finite_f32(b, c)),
                  is_finite_f32(b, d));
      nir_def *finite_ovf = nir_iand(b, all_finite, is_inf_f32(b, r));

      /* Boldo-Melquiond exact FMA error: a*c == p + e_p, p + d == s + e_s,
       * (a*c + d) - r == (s - r) + e_s + e_p. Scale down if |a*c| overflows
       * while r is finite (huge canceling terms). */
      nir_def *p_raw = nir_fmul(b, a, c);
      nir_def *p_ovf = nir_iand(b, all_finite, is_inf_f32(b, p_raw));
      nir_def *down = nir_imm_float(b, 0x1p-32f);
      nir_def *a_s = nir_bcsel(b, p_ovf, nir_fmul(b, a, down), a);
      nir_def *d_s = nir_bcsel(b, p_ovf, nir_fmul(b, d, down), d);
      nir_def *r_s = nir_bcsel(b, p_ovf, nir_fmul(b, r, down), r);

      nir_def *p = nir_fmul(b, a_s, c);
      nir_def *e_p = twoprod_err_f32(b, a_s, c, p);
      nir_def *s, *e_s;
      twosum_f32(b, p, d_s, &s, &e_s);

      nir_def *sr_diff = nir_fadd(b, s, nir_fneg(b, r_s));
      nir_def *t1, *t2, *u1, *u2;
      twosum_f32(b, sr_diff, e_s, &t1, &t2);
      twosum_f32(b, t1, e_p, &u1, &u2);
      nir_def *err_lo = nir_fadd(b, t2, u2);
      nir_def *err =
         nir_bcsel(b, nir_fneu(b, u1, nir_imm_float(b, 0.0f)), u1, err_lo);

      nir_def *rounded_up =
         nir_iand(b, is_finite_f32(b, r), opposite_sign_nonzero(b, r, err));
      res = step_back_f32(b, r, nir_ior(b, finite_ovf, rounded_up));
      break;
   }

   default:
      break;
   }

   b->fp_math_ctrl = saved_ctrl;
   if (!res)
      return false;

   nir_def_replace(&alu->def, res);
   return true;
}

bool
agx_nir_lower_fp32_rtz(nir_shader *nir)
{
   if (!nir_is_rounding_mode_rtz(nir->info.float_controls_execution_mode, 32))
      return false;

   return nir_shader_alu_pass(nir, lower_fp32_rtz_alu,
                              nir_metadata_block_index | nir_metadata_dominance,
                              NULL);
}
