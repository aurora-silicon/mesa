/*
 * Copyright 2027 Thomas Glanzmann
 * SPDX-License-Identifier: MIT
 */

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/u_dynarray.h"
#include "agx_nir.h"

/*
 * Eliminate the IEEE-754 magic-bias int32->f32 conversion trick on AGX3C
 * integer 16x16x16 cooperative matrix chains.
 *
 * Shaders such as quantized GEMM initialize an int32 cooperative-matrix
 * accumulator to 0x4b400000 (12582912.0f = 1.5 * 2^23) and then subtract
 * 12582912.0f as fp32 from each lane to convert the integer dot product to
 * float without i2f32.  On AGX3C (M5/M6), however:
 *   - Initializing an 8-register accumulator to a non-zero constant prevents
 *     iGeMM16x16x16's hardware zero_accumulator flag and emits 8 mov/mov_imm
 *     instructions per tile.
 *   - Subtracting 12582912.0f runs on the F32 pipe alongside the scaling
 *     fmul/ffma, whereas i2f32 runs full-rate on the separate SCIB pipe.
 *
 * For any signed int32 sum d in [-2^22, +2^22] ([-4194304, +4194304]),
 * bit-pattern (0x4b400000 + d) represents the exact IEEE-754 float
 * (12582912.0f + float(d)), and subtracting 12582912.0f under RTNE or RTZ
 * yields the exact same 32-bit float as i2f32(d) (including +0.0f for d = 0).
 * Since each non-saturating 16x16x16 int8/uint8 matmad bounds the per-step
 * contribution strictly by K=16 times the product extrema, any short chain
 * whose worst-case positive and negative sums stay within 2^22 can start from
 * a zero accumulator (enabling AGX3_MATRIX_ZERO_ACCUM) and replace the
 * trailing fadd(-12582912.0f) / fsub(+12582912.0f) consumers with i2f32.
 */

#define MAGIC_BIAS_POS_BITS 0x4b400000u /* +12582912.0f = +1.5 * 2^23 */
#define MAGIC_BIAS_NEG_BITS 0xcb400000u /* -12582912.0f = -1.5 * 2^23 */
#define MAGIC_BIAS_MAX_ABS  4194304u    /* 2^22, exact ULP=1.0 half-span */

static bool
is_magic_bias_vec8(nir_def *def)
{
   if (def->bit_size != 32 || def->num_components != 8)
      return false;

   for (unsigned c = 0; c < 8; ++c) {
      nir_scalar s = nir_scalar_resolved(def, c);
      if (!nir_scalar_is_const(s) ||
          (uint32_t)nir_scalar_as_uint(s) != MAGIC_BIAS_POS_BITS)
         return false;
   }
   return true;
}

static bool
cmat_int8_step_bounds(const nir_intrinsic_instr *intr, uint64_t *pos,
                      uint64_t *neg)
{
   if (intr->intrinsic != nir_intrinsic_cmat_muladd_agx ||
       intr->def.bit_size != 32 || intr->def.num_components != 8)
      return false;

   /* Do not alter saturating integer accumulation semantics. */
   if (nir_intrinsic_saturate(intr) & 1)
      return false;

   const nir_alu_type ta = nir_intrinsic_src_type(intr);
   const nir_alu_type tb = nir_intrinsic_src_type2(intr);
   if ((ta != nir_type_int8 && ta != nir_type_uint8) ||
       (tb != nir_type_int8 && tb != nir_type_uint8))
      return false;

   /* iGeMM16x16x16 accumulates K = 16 products per instruction. */
   if (ta == nir_type_int8 && tb == nir_type_int8) {
      *pos = 16u * 128u * 128u; /* (-128) * (-128) */
      *neg = 16u * 128u * 127u; /* (-128) * (+127) */
   } else if (ta == nir_type_uint8 && tb == nir_type_uint8) {
      *pos = 16u * 255u * 255u;
      *neg = 0u;
   } else {
      *pos = 16u * 127u * 255u;
      *neg = 16u * 128u * 255u;
   }
   return true;
}

static bool
is_magic_unbias_use(const nir_src *use, const nir_def *mat_def,
                    unsigned *mat_src_idx)
{
   if (nir_src_is_if(use))
      return false;

   nir_instr *parent = nir_src_use_instr(use);
   if (parent->type != nir_instr_type_alu)
      return false;

   nir_alu_instr *alu = nir_instr_as_alu(parent);
   if (alu->def.bit_size != 32 ||
       (alu->op != nir_op_fadd && alu->op != nir_op_fsub))
      return false;

   unsigned src_idx = 2;
   for (unsigned i = 0; i < 2; ++i) {
      if (&alu->src[i].src == use) {
         src_idx = i;
         break;
      }
   }
   if (src_idx >= 2)
      return false;

   /* For fsub, the biased accumulator must be the minuend: acc - (+magic). */
   if (alu->op == nir_op_fsub && src_idx != 0)
      return false;

   const unsigned other_idx = 1 - src_idx;
   if (alu->src[other_idx].src.ssa == mat_def)
      return false;

   const uint32_t expected = alu->op == nir_op_fadd ? MAGIC_BIAS_NEG_BITS
                                                    : MAGIC_BIAS_POS_BITS;
   for (unsigned c = 0; c < alu->def.num_components; ++c) {
      nir_scalar s =
         nir_scalar_resolved(alu->src[other_idx].src.ssa,
                             alu->src[other_idx].swizzle[c]);
      if (!nir_scalar_is_const(s) || (uint32_t)nir_scalar_as_uint(s) != expected)
         return false;
   }

   if (mat_src_idx)
      *mat_src_idx = src_idx;
   return true;
}

static bool
opt_cmat_magic_bias_impl(nir_function_impl *impl)
{
   bool progress = false;
   nir_builder b = nir_builder_create(impl);

   /* Collect candidate chain heads before mutating instructions: an unbias
    * consumer fadd may immediately follow its producer cmat_muladd_agx in the
    * same block, so removing it during nir_foreach_instr_safe() would unlink
    * the cached next pointer. */
   struct util_dynarray heads;
   util_dynarray_init(&heads, NULL);

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         uint64_t pos = 0, neg = 0;
         if (cmat_int8_step_bounds(intr, &pos, &neg) &&
             is_magic_bias_vec8(intr->src[2].ssa))
            util_dynarray_append(&heads, intr);
      }
   }

   util_dynarray_foreach(&heads, nir_intrinsic_instr *, head_p) {
      nir_intrinsic_instr *first = *head_p;
      uint64_t max_pos = 0, max_neg = 0;
      if (!cmat_int8_step_bounds(first, &max_pos, &max_neg) ||
          !is_magic_bias_vec8(first->src[2].ssa))
         continue;

      /* Walk a single-use chain of integer cmat_muladd_agx accumulators. */
      nir_intrinsic_instr *cur = first;
      while (list_is_singular(&cur->def.uses)) {
         nir_src *only_use =
            list_first_entry(&cur->def.uses, nir_src, use_link);
         if (nir_src_is_if(only_use))
            break;
         nir_instr *next_instr = nir_src_use_instr(only_use);
         if (next_instr->type != nir_instr_type_intrinsic)
            break;

         nir_intrinsic_instr *next = nir_instr_as_intrinsic(next_instr);
         uint64_t step_pos = 0, step_neg = 0;
         if (!cmat_int8_step_bounds(next, &step_pos, &step_neg) ||
             &next->src[2] != only_use ||
             next->src[0].ssa == &cur->def ||
             next->src[1].ssa == &cur->def)
            break;

         max_pos += step_pos;
         max_neg += step_neg;
         cur = next;
         if (max_pos > MAGIC_BIAS_MAX_ABS || max_neg > MAGIC_BIAS_MAX_ABS)
            break;
      }

      if (max_pos > MAGIC_BIAS_MAX_ABS || max_neg > MAGIC_BIAS_MAX_ABS ||
          list_is_empty(&cur->def.uses))
         continue;

      struct util_dynarray unbias_uses;
      util_dynarray_init(&unbias_uses, NULL);
      bool all_unbias = true;
      nir_foreach_use(use, &cur->def) {
         if (!is_magic_unbias_use(use, &cur->def, NULL)) {
            all_unbias = false;
            break;
         }
         util_dynarray_append(&unbias_uses, use);
      }
      if (!all_unbias) {
         util_dynarray_fini(&unbias_uses);
         continue;
      }

      b.cursor = nir_before_instr(&first->instr);
      nir_src_rewrite(&first->src[2], nir_imm_zero(&b, 8, 32));

      util_dynarray_foreach(&unbias_uses, nir_src *, use_p) {
         nir_src *use = *use_p;
         unsigned src_idx = 0;
         bool ok = is_magic_unbias_use(use, &cur->def, &src_idx);
         assert(ok);
         (void)ok;

         nir_alu_instr *alu = nir_instr_as_alu(nir_src_use_instr(use));
         b.cursor = nir_before_instr(&alu->instr);
         nir_def *lane = nir_mov_alu(&b, alu->src[src_idx],
                                     alu->def.num_components);
         nir_def *conv = nir_i2f32(&b, lane);
         nir_def_replace(&alu->def, conv);
      }

      util_dynarray_fini(&unbias_uses);
      progress = true;
   }

   util_dynarray_fini(&heads);
   return nir_progress(progress, impl, nir_metadata_control_flow);
}

bool
agx_nir_opt_cmat_magic_bias(nir_shader *shader)
{
   bool progress = false;

   nir_foreach_function_impl(impl, shader) {
      progress |= opt_cmat_magic_bias_impl(impl);
   }

   return progress;
}
