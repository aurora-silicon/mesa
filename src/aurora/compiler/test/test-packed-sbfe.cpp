/*
 * Copyright 2026 Aurora Silicon Contributors
 * SPDX-License-Identifier: MIT
 */

#include <gtest/gtest.h>
#include "agx_test.h"
#include "compiler/nir/nir_builder.h"

extern "C" {
#include "agx_compile.h"
#include "agx_nir.h"
}

namespace {

static unsigned
count_alu_op(nir_shader *shader, nir_op op)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_alu &&
                nir_instr_as_alu(instr)->op == op)
               n++;
         }
      }
   }
   return n;
}

static nir_def *
emit_signed_2bit_lane(nir_builder *b, nir_def *w32, unsigned offset)
{
   nir_def *shl = nir_ishl_imm(b, w32, 30 - offset);
   nir_def *shr = nir_ishr_imm(b, shl, 30);
   return nir_i2f32(b, shr);
}

TEST(PackedSbfe, Rewrites8x2BitSignedWithBcselDelta)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "packed_sbfe_8x2_bcsel");
   b.fp_math_ctrl = nir_fp_fast_math;

   nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *base = nir_u2u64(&b, tid);
   nir_def *grid16 = nir_load_global(&b, 1, 16, base);
   nir_def *grid32 = nir_u2u32(&b, grid16);
   nir_def *flag = nir_ine_imm(&b, nir_iand_imm(&b, tid, 1), 0);
   nir_def *delta =
      nir_bcsel(&b, flag, nir_imm_float(&b, -0.125f), nir_imm_float(&b, 0.125f));

   nir_def *acc = nir_imm_float(&b, 0.0f);
   for (unsigned k = 0; k < 8; ++k) {
      nir_def *lane = emit_signed_2bit_lane(&b, grid32, 2 * k);
      nir_def *w = nir_fadd(&b, lane, delta);
      nir_def *x = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 64 + 4 * k));
      acc = nir_ffma(&b, x, w, acc);
   }
   nir_store_global(&b, acc, nir_iadd_imm(&b, base, 128));

   nir_validate_shader(b.shader, "before packed_sbfe");
   EXPECT_TRUE(agx_nir_opt_packed_sbfe(b.shader));
   nir_validate_shader(b.shader, "after packed_sbfe");
   nir_opt_dce(b.shader);

   /* 1 ixor(0xAAAA), 4 byte-pairs (3 ushr + 4 iand + 4 ushr(_, 8)), 8 u2f32,
    * 1 biased bcsel(-2.125, -1.875), and 0 ishl/ishr/i2f32 remaining. */
   EXPECT_EQ(count_alu_op(b.shader, nir_op_ishl), 0u);
   EXPECT_EQ(count_alu_op(b.shader, nir_op_ishr), 0u);
   EXPECT_EQ(count_alu_op(b.shader, nir_op_i2f32), 0u);
   EXPECT_EQ(count_alu_op(b.shader, nir_op_ixor), 1u);
   EXPECT_EQ(count_alu_op(b.shader, nir_op_u2f32), 8u);
   EXPECT_EQ(count_alu_op(b.shader, nir_op_u2u8), 4u);
   EXPECT_EQ(count_alu_op(b.shader, nir_op_bcsel), 1u);

   /* Verify biased bcsel constants are exact (-2.125f and -1.875f). */
   bool checked_bcsel = false;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if (alu->op == nir_op_bcsel) {
            nir_scalar s = nir_get_scalar(&alu->def, 0);
            EXPECT_FLOAT_EQ(
               (float)nir_scalar_as_float(nir_scalar_chase_alu_src(s, 1)),
               -2.125f);
            EXPECT_FLOAT_EQ(
               (float)nir_scalar_as_float(nir_scalar_chase_alu_src(s, 2)),
               -1.875f);
            checked_bcsel = true;
         }
      }
   }
   EXPECT_TRUE(checked_bcsel);

   ralloc_free(b.shader);
}

TEST(PackedSbfe, BcselDeltaPreservesVectorConditionSwizzle)
{
   /* Case 1: constant vec2 boolean [false, true] where bcsel selects .y with
    * arms (+0.125, -0.125) and bias 2.0 must stay 1-component scalar and fold
    * to -1.875 (not widen or pick lane .x = -2.125). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "packed_sbfe_vec2_const_cond");
      b.fp_math_ctrl = nir_fp_fast_math;

      nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_def *base = nir_u2u64(&b, tid);
      nir_def *grid32 = nir_u2u32(&b, nir_load_global(&b, 1, 16, base));

      nir_const_value cv[2] = {
         nir_const_value_for_bool(false, 1),
         nir_const_value_for_bool(true, 1),
      };
      nir_def *cond_vec = nir_build_imm(&b, 2, 1, cv);

      nir_alu_instr *sel = nir_alu_instr_create(b.shader, nir_op_bcsel);
      nir_def_init(&sel->instr, &sel->def, 1, 32);
      sel->src[0].src = nir_src_for_ssa(cond_vec);
      sel->src[0].swizzle[0] = 1; /* .y */
      sel->src[1].src = nir_src_for_ssa(nir_imm_float(&b, 0.125f));
      sel->src[2].src = nir_src_for_ssa(nir_imm_float(&b, -0.125f));
      nir_builder_instr_insert(&b, &sel->instr);
      nir_def *delta = &sel->def;

      nir_def *acc = nir_imm_float(&b, 0.0f);
      for (unsigned k = 0; k < 8; ++k) {
         nir_def *lane = emit_signed_2bit_lane(&b, grid32, 2 * k);
         nir_def *w = nir_fadd(&b, lane, delta);
         nir_def *x =
            nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 64 + 4 * k));
         acc = nir_ffma(&b, x, w, acc);
      }
      nir_store_global(&b, acc, nir_iadd_imm(&b, base, 128));

      nir_validate_shader(b.shader, "before vec2 const cond");
      EXPECT_TRUE(agx_nir_opt_packed_sbfe(b.shader));
      nir_validate_shader(b.shader, "after vec2 const cond");
      nir_opt_dce(b.shader);

      bool checked_bcsel = false;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op == nir_op_bcsel) {
               EXPECT_EQ(alu->def.num_components, 1u);
               nir_scalar s = nir_get_scalar(&alu->def, 0);
               nir_scalar cond_s =
                  nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
               EXPECT_EQ(cond_s.def, cond_vec);
               EXPECT_EQ(cond_s.comp, 1u);
               EXPECT_TRUE(nir_scalar_as_bool(cond_s));
               EXPECT_FLOAT_EQ(
                  (float)nir_scalar_as_float(nir_scalar_chase_alu_src(s, 1)),
                  -1.875f);
               EXPECT_FLOAT_EQ(
                  (float)nir_scalar_as_float(nir_scalar_chase_alu_src(s, 2)),
                  -2.125f);
               checked_bcsel = true;
            }
         }
      }
      EXPECT_TRUE(checked_bcsel);

      /* Constant folding must resolve cond_vec.y == true -> -1.875f (not
       * -2.125f from lane .x). */
      nir_opt_constant_folding(b.shader);
      nir_opt_dce(b.shader);
      nir_validate_shader(b.shader, "after vec2 const cond fold");
      EXPECT_EQ(count_alu_op(b.shader, nir_op_bcsel), 0u);

      unsigned folded_adds = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op == nir_op_fadd) {
               nir_scalar s = nir_get_scalar(&alu->def, 0);
               nir_scalar rhs =
                  nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1));
               EXPECT_TRUE(nir_scalar_is_const(rhs));
               EXPECT_FLOAT_EQ((float)nir_scalar_as_float(rhs), -1.875f);
               folded_adds++;
            }
         }
      }
      EXPECT_EQ(folded_adds, 8u);
      ralloc_free(b.shader);
   }

   /* Case 2: dynamic vec2 boolean condition where lane 0 and lane 1 are
    * opposite (`cond.x == !cond.y`) and bcsel selects .y. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "packed_sbfe_vec2_dyn_cond");
      b.fp_math_ctrl = nir_fp_fast_math;

      nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_def *base = nir_u2u64(&b, tid);
      nir_def *grid32 = nir_u2u32(&b, nir_load_global(&b, 1, 16, base));
      nir_def *v2 =
         nir_load_global(&b, 2, 32, nir_iadd_imm(&b, base, 16));
      nir_def *cond_vec = nir_ine(&b, v2, nir_imm_ivec2(&b, 0, 0));

      nir_alu_instr *sel = nir_alu_instr_create(b.shader, nir_op_bcsel);
      nir_def_init(&sel->instr, &sel->def, 1, 32);
      sel->src[0].src = nir_src_for_ssa(cond_vec);
      sel->src[0].swizzle[0] = 1; /* .y */
      sel->src[1].src = nir_src_for_ssa(nir_imm_float(&b, 0.125f));
      sel->src[2].src = nir_src_for_ssa(nir_imm_float(&b, -0.125f));
      nir_builder_instr_insert(&b, &sel->instr);
      nir_def *delta = &sel->def;

      nir_def *acc = nir_imm_float(&b, 0.0f);
      for (unsigned k = 0; k < 8; ++k) {
         nir_def *lane = emit_signed_2bit_lane(&b, grid32, 2 * k);
         nir_def *w = nir_fadd(&b, lane, delta);
         nir_def *x =
            nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 64 + 4 * k));
         acc = nir_ffma(&b, x, w, acc);
      }
      nir_store_global(&b, acc, nir_iadd_imm(&b, base, 128));

      nir_validate_shader(b.shader, "before vec2 dyn cond");
      EXPECT_TRUE(agx_nir_opt_packed_sbfe(b.shader));
      nir_validate_shader(b.shader, "after vec2 dyn cond");
      nir_opt_dce(b.shader);

      bool checked_bcsel = false;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op == nir_op_bcsel) {
               EXPECT_EQ(alu->def.num_components, 1u);
               nir_scalar s = nir_get_scalar(&alu->def, 0);
               nir_scalar cond_s =
                  nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
               EXPECT_EQ(cond_s.def, cond_vec);
               EXPECT_EQ(cond_s.comp, 1u);
               EXPECT_FLOAT_EQ(
                  (float)nir_scalar_as_float(nir_scalar_chase_alu_src(s, 1)),
                  -1.875f);
               EXPECT_FLOAT_EQ(
                  (float)nir_scalar_as_float(nir_scalar_chase_alu_src(s, 2)),
                  -2.125f);
               checked_bcsel = true;
            }
         }
      }
      EXPECT_TRUE(checked_bcsel);
      ralloc_free(b.shader);
   }
}

TEST(PackedSbfe, Rewrites4BitIbfeAtMaxFanout4Boundary)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "packed_sbfe_4x4_fanout4");
   b.fp_math_ctrl = nir_fp_fast_math;

   nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *base = nir_u2u64(&b, tid);
   nir_def *word16 = nir_load_global(&b, 1, 16, base);
   nir_def *word32 = nir_u2u32(&b, word16);

   nir_def *w[4];
   for (unsigned k = 0; k < 4; ++k) {
      nir_def *ext = nir_ibitfield_extract(&b, word32, nir_imm_int(&b, 4 * k),
                                           nir_imm_int(&b, 4));
      w[k] = nir_i2f32(&b, ext);
   }

   /* Fanout == 4 (boundary: still allowed). */
   for (unsigned col = 0; col < 4; ++col) {
      nir_def *acc = nir_imm_float(&b, 0.0f);
      for (unsigned k = 0; k < 4; ++k) {
         nir_def *x = nir_load_global(
            &b, 1, 32, nir_iadd_imm(&b, base, 64 + (col * 4 + k) * 4));
         acc = nir_ffma(&b, x, w[k], acc);
      }
      nir_store_global(&b, acc, nir_iadd_imm(&b, base, 256 + col * 4));
   }

   nir_validate_shader(b.shader, "before 4bit fanout4");
   EXPECT_TRUE(agx_nir_opt_packed_sbfe(b.shader));
   nir_validate_shader(b.shader, "after 4bit fanout4");
   nir_opt_dce(b.shader);

   EXPECT_EQ(count_alu_op(b.shader, nir_op_ibitfield_extract), 0u);
   EXPECT_EQ(count_alu_op(b.shader, nir_op_i2f32), 0u);
   EXPECT_EQ(count_alu_op(b.shader, nir_op_ixor), 1u);
   EXPECT_EQ(count_alu_op(b.shader, nir_op_u2f32), 4u);
   EXPECT_EQ(count_alu_op(b.shader, nir_op_u2u8), 2u);

   ralloc_free(b.shader);
}

TEST(PackedSbfe, SkipsHighFanoutMultiColumnLoopAndColdTail)
{
   /* Negative boundary: if any block in the function has fanout == 5 (> 4, e.g.
    * an 8-column FMA main loop), skip the entire function including low-fanout
    * cold remainder blocks so they do not add extra uniforms to the hot loop. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "packed_sbfe_fanout5_and_tail");
   b.fp_math_ctrl = nir_fp_fast_math;

   nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *base = nir_u2u64(&b, tid);
   nir_def *cond = nir_ine_imm(&b, nir_iand_imm(&b, tid, 2), 0);
   nir_def *flag = nir_ine_imm(&b, nir_iand_imm(&b, tid, 1), 0);
   nir_def *delta =
      nir_bcsel(&b, flag, nir_imm_float(&b, -0.125f), nir_imm_float(&b, 0.125f));

   nir_push_if(&b, cond);
   {
      nir_def *grid16 = nir_load_global(&b, 1, 16, base);
      nir_def *grid32 = nir_u2u32(&b, grid16);
      nir_def *w[8];
      for (unsigned k = 0; k < 8; ++k)
         w[k] = nir_fadd(&b, emit_signed_2bit_lane(&b, grid32, 2 * k), delta);

      for (unsigned col = 0; col < 5; ++col) {
         nir_def *acc = nir_imm_float(&b, 0.0f);
         for (unsigned k = 0; k < 8; ++k) {
            nir_def *x = nir_load_global(
               &b, 1, 32, nir_iadd_imm(&b, base, 64 + (col * 8 + k) * 4));
            acc = nir_ffma(&b, x, w[k], acc);
         }
         nir_store_global(&b, acc, nir_iadd_imm(&b, base, 512 + col * 4));
      }
   }
   nir_push_else(&b, NULL);
   {
      /* Low-fanout (fanout == 1) cold tail block in the same function. */
      nir_def *grid16 = nir_load_global(&b, 1, 16, nir_iadd_imm(&b, base, 16));
      nir_def *grid32 = nir_u2u32(&b, grid16);
      nir_def *acc = nir_imm_float(&b, 0.0f);
      for (unsigned k = 0; k < 8; ++k) {
         nir_def *w =
            nir_fadd(&b, emit_signed_2bit_lane(&b, grid32, 2 * k), delta);
         nir_def *x =
            nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 768 + k * 4));
         acc = nir_ffma(&b, x, w, acc);
      }
      nir_store_global(&b, acc, nir_iadd_imm(&b, base, 1024));
   }
   nir_pop_if(&b, NULL);

   nir_validate_shader(b.shader, "before fanout5");
   EXPECT_FALSE(agx_nir_opt_packed_sbfe(b.shader));
   EXPECT_EQ(count_alu_op(b.shader, nir_op_ishr), 16u);
   EXPECT_EQ(count_alu_op(b.shader, nir_op_i2f32), 16u);
   EXPECT_EQ(count_alu_op(b.shader, nir_op_ixor), 0u);

   ralloc_free(b.shader);
}

TEST(PackedSbfe, SkipsSinglePairAndPreservesExactAdd)
{
   /* Negative 1: fewer than 2 disjoint pairs (only lanes 0 and 8) must not
    * rewrite. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "packed_sbfe_1pair");
      b.fp_math_ctrl = nir_fp_fast_math;

      nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_def *base = nir_u2u64(&b, tid);
      nir_def *grid32 = nir_u2u32(&b, nir_load_global(&b, 1, 16, base));

      nir_def *l0 = emit_signed_2bit_lane(&b, grid32, 0);
      nir_def *l4 = emit_signed_2bit_lane(&b, grid32, 8);
      nir_store_global(&b, nir_fadd(&b, l0, l4), nir_iadd_imm(&b, base, 64));

      EXPECT_FALSE(agx_nir_opt_packed_sbfe(b.shader));
      EXPECT_EQ(count_alu_op(b.shader, nir_op_ixor), 0u);
      ralloc_free(b.shader);
   }

   /* Negative 2: exact fadd consumer must NOT fold -bias into delta; instead
    * the exact -2.0f subtraction stays separate before the exact fadd. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "packed_sbfe_exact_fadd");
      b.fp_math_ctrl = nir_fp_fast_math;

      nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_def *base = nir_u2u64(&b, tid);
      nir_def *grid32 = nir_u2u32(&b, nir_load_global(&b, 1, 16, base));
      nir_def *delta = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 16));

      nir_def *sum = nir_imm_float(&b, 0.0f);
      for (unsigned k = 0; k < 4; ++k) {
         unsigned off = (k < 2) ? (2 * k) : (8 + 2 * (k - 2));
         nir_def *lane = emit_signed_2bit_lane(&b, grid32, off);
         b.fp_math_ctrl = nir_fp_exact;
         nir_def *exact_add = nir_fadd(&b, lane, delta);
         b.fp_math_ctrl = nir_fp_fast_math;
         sum = nir_fadd(&b, sum, exact_add);
      }
      nir_store_global(&b, sum, nir_iadd_imm(&b, base, 64));

      EXPECT_TRUE(agx_nir_opt_packed_sbfe(b.shader));
      nir_validate_shader(b.shader, "after exact fadd");
      nir_opt_dce(b.shader);

      /* All 4 exact adds remain intact plus 4 exact -2.0f subtractions plus 3
       * accumulation adds = 11 fadds (delta was not folded with -2.0f). */
      unsigned exact_adds = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_alu) {
               nir_alu_instr *alu = nir_instr_as_alu(instr);
               if (alu->op == nir_op_fadd &&
                   (alu->fp_math_ctrl & nir_fp_exact))
                  exact_adds++;
            }
         }
      }
      EXPECT_EQ(exact_adds, 4u);
      ralloc_free(b.shader);
   }
}

TEST(PackedSbfe, KeepsSmallConstantAddend)
{
   /* -2.0 + 1e-9 rounds to -2.0, so a fold would lose the guard against a
    * division by zero. -2.0 + 0.125 is exact and folds. */
   for (float addend : {1e-9f, 0.125f}) {
      const bool small = addend == 1e-9f;
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "packed_sbfe_small_addend");
      b.fp_math_ctrl = nir_fp_fast_math;

      nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_def *base = nir_u2u64(&b, tid);
      nir_def *word = nir_u2u32(&b, nir_load_global(&b, 1, 16, base));
      for (unsigned k = 0; k < 4; ++k) {
         unsigned off = (k < 2) ? (2 * k) : (8 + 2 * (k - 2));
         nir_def *lane = emit_signed_2bit_lane(&b, word, off);
         nir_store_global(&b, nir_frcp(&b, nir_fadd_imm(&b, lane, addend)),
                          nir_iadd_imm(&b, base, 64 + 4 * k));
      }

      EXPECT_TRUE(agx_nir_opt_packed_sbfe(b.shader));
      nir_validate_shader(b.shader, "after packed_sbfe");
      nir_opt_dce(b.shader);

      unsigned kept = 0, biased = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op != nir_op_fadd)
               continue;
            for (unsigned s = 0; s < 2; ++s) {
               if (!nir_src_is_const(alu->src[s].src))
                  continue;
               float c = nir_src_as_float(alu->src[s].src);
               kept += c == addend;
               biased += c == -2.0f && (alu->fp_math_ctrl & nir_fp_exact);
            }
         }
      }
      EXPECT_EQ(kept, small ? 4u : 0u);
      EXPECT_EQ(biased, small ? 4u : 0u);
      EXPECT_EQ(count_alu_op(b.shader, nir_op_fadd), small ? 8u : 4u);
      ralloc_free(b.shader);
   }
}

TEST(PackedSbfe, EndToEndG18GCompileAndPackShrinksDotKernel)
{
   auto compile_iq1_dot = [&](bool exact_math) -> uint32_t {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "packed_sbfe_iq1_e2e");
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      b.fp_math_ctrl = nir_fp_fast_math;

      nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *addr = nir_u2u64(&b, nir_ishl_imm(&b, gid, 6));
      nir_def *d_f16 =
         nir_load_global(&b, 1, 16, nir_iadd_imm(&b, addr, 4), .align_mul = 2);
      nir_def *d = nir_f2f32(&b, d_f16);
      nir_def *flag = nir_ine_imm(&b, nir_iand_imm(&b, gid, 1), 0);
      nir_def *delta = nir_bcsel(&b, flag, nir_imm_float(&b, -0.125f),
                                 nir_imm_float(&b, 0.125f));
      nir_def *acc = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, addr, 8),
                                     .align_mul = 4);

      nir_def *dot = nullptr;
      for (unsigned g = 0; g < 2; ++g) {
         nir_def *grid16 = nir_load_global(
            &b, 1, 16, nir_iadd_imm(&b, addr, 2 * g), .align_mul = 2);
         nir_def *grid32 = nir_u2u32(&b, grid16);
         nir_def *x0 = nir_load_global(
            &b, 4, 32, nir_iadd_imm(&b, addr, 16 + 32 * g), .align_mul = 16);
         nir_def *x1 = nir_load_global(
            &b, 4, 32, nir_iadd_imm(&b, addr, 32 + 32 * g), .align_mul = 16);
         for (unsigned k = 0; k < 8; ++k) {
            nir_def *lane = emit_signed_2bit_lane(&b, grid32, 2 * k);
            b.fp_math_ctrl = exact_math ? nir_fp_exact : nir_fp_fast_math;
            nir_def *w = nir_fadd(&b, lane, delta);
            nir_def *xf = nir_channel(&b, k < 4 ? x0 : x1, k & 3);
            dot = dot ? nir_ffma(&b, xf, w, dot) : nir_fmul(&b, xf, w);
            b.fp_math_ctrl = nir_fp_fast_math;
         }
      }
      nir_def *res = nir_ffma(&b, d, dot, acc);
      nir_store_global(&b, res, nir_iadd_imm(&b, addr, 96), .align_mul = 4);

      struct agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);

      agx_preprocess_nir(b.shader);
      struct agx_shader_part part = {};
      EXPECT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
      EXPECT_GT(part.info.binary_size, 0u);
      EXPECT_EQ(part.info.scratch_size, 0u);
      EXPECT_LE(part.info.nr_gprs, 104u);

      uint32_t main_size = part.info.main_size;
      free(part.binary);
      ralloc_free(b.shader);
      return main_size;
   };

   EXPECT_LT(compile_iq1_dot(false), compile_iq1_dot(true));
}

static uint32_t
eval_stored_u32_at_offset(nir_shader *shader)
{
   nir_opt_constant_folding(shader);
   nir_opt_algebraic(shader);
   nir_opt_constant_folding(shader);
   nir_opt_dce(shader);

   nir_foreach_block(block, nir_shader_get_entrypoint(shader)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_store_global) {
            nir_scalar s = nir_scalar_chase_movs(nir_get_scalar(intr->src[0].ssa, 0));
            EXPECT_TRUE(nir_scalar_is_const(s));
            return (uint32_t)nir_scalar_as_uint(s);
         }
      }
   }
   ADD_FAILURE() << "missing store_global";
   return 0;
}

TEST(PackedSbfe, Rewrites4x3BitSignedByteSubQ3KInvertedShiftBitExact)
{
   /* Test all 4 byte positions, both v_im4 in {0, 4}, all k in {0..3}, and
    * representative (q, h) combinations including +0.0f signed-zero exactness. */
   for (unsigned v_im = 0; v_im < 2; ++v_im) {
      for (unsigned k = 0; k < 4; ++k) {
         for (unsigned lane = 0; lane < 4; ++lane) {
            nir_builder b = nir_builder_init_simple_shader(
               MESA_SHADER_COMPUTE, &agx_nir_options, "q3k_sub_4byte");
            b.fp_math_ctrl = nir_fp_fast_math;

            nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
            nir_def *base = nir_u2u64(&b, tid);
            nir_def *qs = nir_load_global(&b, 1, 32, base);
            nir_def *hmask = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 4));
            nir_def *bit = nir_ubitfield_extract_imm(&b, tid, 3, 1);
            nir_def *v_im4 = nir_ishl_imm(&b, bit, 2);

            nir_def *m0 = nir_ishl(&b, nir_imm_int(&b, 0x01010101u), v_im4);
            nir_def *mk = k ? nir_ishl_imm(&b, m0, k) : m0;
            nir_def *sk = k ? nir_iadd_imm(&b, v_im4, k) : v_im4;
            nir_def *h_raw = nir_ushr(&b, nir_iand(&b, nir_inot(&b, hmask), mk), sk);
            nir_def *h_word = nir_ishl_imm(&b, h_raw, 2);

            nir_def *qs_shift = k ? nir_ushr_imm(&b, qs, 2 * k) : qs;
            nir_def *q_masked = nir_iand_imm(&b, qs_shift, 0x03030303u);

            /* Match exact NIR byte-extract shapes from mul_mat_vec_q3_k.comp:
             * byte 0: u2u8(q_masked), byte 1: u2u8(ushr(..., 8)),
             * byte 2: u2u8(extract_u16(..., 1)),
             * byte 3: iand@8(u2u8(ushr(qs_shift, 24)), 3) and u2u8(ushr(h_word, 24)). */
            nir_def *q_b[4] = {
               nir_u2u8(&b, q_masked),
               nir_u2u8(&b, nir_ushr_imm(&b, q_masked, 8)),
               nir_u2u8(&b, nir_extract_u16(&b, q_masked, nir_imm_int(&b, 1))),
               nir_iand_imm(&b, nir_u2u8(&b, nir_ushr_imm(&b, qs_shift, 24)), 3),
            };
            nir_def *h_b[4] = {
               nir_u2u8(&b, h_word),
               nir_u2u8(&b, nir_ushr_imm(&b, h_word, 8)),
               nir_u2u8(&b, nir_extract_u16(&b, h_word, nir_imm_int(&b, 1))),
               nir_u2u8(&b, nir_ushr_imm(&b, h_word, 24)),
            };

            nir_def *sub[4];
            for (unsigned i = 0; i < 4; ++i) {
               sub[i] = nir_fadd(&b, nir_u2f32(&b, q_b[i]),
                                 nir_fneg(&b, nir_u2f32(&b, h_b[i])));
            }
            /* Keep all 4 lanes live before folding, then select `lane` to check. */
            nir_def *sel01 =
               nir_bcsel(&b, nir_ieq_imm(&b, nir_imm_int(&b, lane & 1), 0),
                         sub[0], sub[1]);
            nir_def *sel23 =
               nir_bcsel(&b, nir_ieq_imm(&b, nir_imm_int(&b, lane & 1), 0),
                         sub[2], sub[3]);
            nir_def *out =
               nir_bcsel(&b, nir_ieq_imm(&b, nir_imm_int(&b, lane >> 1), 0),
                         sel01, sel23);
            nir_store_global(&b, out, nir_iadd_imm(&b, base, 64));

            nir_validate_shader(b.shader, "before q3k 4x3bit");
            ASSERT_TRUE(agx_nir_opt_packed_sbfe(b.shader));
            nir_validate_shader(b.shader, "after q3k 4x3bit");
            nir_opt_dce(b.shader);

            EXPECT_EQ(count_alu_op(b.shader, nir_op_fneg), 0u);
            EXPECT_EQ(count_alu_op(b.shader, nir_op_inot), 0u);
            EXPECT_EQ(count_alu_op(b.shader, nir_op_unpack_32_2x16_split_x), 1u);
            EXPECT_EQ(count_alu_op(b.shader, nir_op_unpack_32_2x16_split_y), 1u);

            /* Substitute concrete test vectors with distinct q in [0..3] and
             * mixed hmask bits across all 4 bytes, including (q=0, h=0) -> +0.0f. */
            const uint32_t qs_val = 0xfa58f900u; /* bytes: 0, 1, 2, 3 (with noise) */
            const uint32_t hm_val = 0x55aaff00u;
            const uint32_t tid_val = v_im ? 8u : 0u;
            b.cursor = nir_before_impl(b.impl);
            nir_def_rewrite_uses(qs, nir_imm_int(&b, qs_val));
            nir_def_rewrite_uses(hmask, nir_imm_int(&b, hm_val));
            nir_def_rewrite_uses(bit, nir_imm_int(&b, v_im));
            (void)tid_val;

            const uint32_t got = eval_stored_u32_at_offset(b.shader);
            const unsigned shift = 4u * v_im + k;
            const uint32_t qv = ((qs_val >> (2u * k)) >> (8u * lane)) & 3u;
            const uint32_t hv = (((~hm_val >> shift) & 0x01010101u) >> (8u * lane) & 1u) << 2;
            const float expected = (float)qv - (float)hv;
            EXPECT_EQ(got, fui(expected))
               << "v_im=" << v_im << " k=" << k << " lane=" << lane;

            ralloc_free(b.shader);
         }
      }
   }
}

TEST(PackedSbfe, Rewrites4x3BitSignedByteSubGeneralXorFallback)
{
   /* Shift s=8 (> 7) on `(~hmask & (0x01010101 << 8)) >> 8` zeros byte 3 so
    * `inot` cancellation is invalid; must use the bit-exact `ixor(H, 0x04040404)`
    * fallback and preserve exact results on byte 3 too. */
   for (unsigned lane = 0; lane < 4; ++lane) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "q3k_sub_xor_fallback");

      nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_def *base = nir_u2u64(&b, tid);
      nir_def *qs = nir_load_global(&b, 1, 32, base);
      nir_def *hmask = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 4));

      nir_def *h_raw =
         nir_ushr_imm(&b, nir_iand_imm(&b, nir_inot(&b, hmask), 0x01010100u), 8);
      nir_def *h_word = nir_ishl_imm(&b, h_raw, 2);
      nir_def *q_masked = nir_iand_imm(&b, qs, 0x03030303u);

      nir_def *sub[4];
      for (unsigned i = 0; i < 4; ++i) {
         nir_def *qb = i ? nir_u2u8(&b, nir_ushr_imm(&b, q_masked, 8 * i))
                         : nir_u2u8(&b, q_masked);
         nir_def *hb = i ? nir_u2u8(&b, nir_ushr_imm(&b, h_word, 8 * i))
                         : nir_u2u8(&b, h_word);
         sub[i] = nir_fsub(&b, nir_u2f32(&b, qb), nir_u2f32(&b, hb));
      }
      nir_def *out =
         nir_bcsel(&b, nir_ieq_imm(&b, nir_imm_int(&b, lane >> 1), 0),
                   nir_bcsel(&b, nir_ieq_imm(&b, nir_imm_int(&b, lane & 1), 0),
                             sub[0], sub[1]),
                   nir_bcsel(&b, nir_ieq_imm(&b, nir_imm_int(&b, lane & 1), 0),
                             sub[2], sub[3]));
      nir_store_global(&b, out, nir_iadd_imm(&b, base, 64));

      ASSERT_TRUE(agx_nir_opt_packed_sbfe(b.shader));
      nir_validate_shader(b.shader, "after xor fallback");
      nir_opt_dce(b.shader);
      EXPECT_EQ(count_alu_op(b.shader, nir_op_ixor), 1u);

      const uint32_t qs_val = 0x03020100u;
      const uint32_t hm_val = 0x00010001u;
      b.cursor = nir_before_impl(b.impl);
      nir_def_rewrite_uses(qs, nir_imm_int(&b, qs_val));
      nir_def_rewrite_uses(hmask, nir_imm_int(&b, hm_val));

      const uint32_t got = eval_stored_u32_at_offset(b.shader);
      const uint32_t hw = (((~hm_val) & 0x01010100u) >> 8) << 2;
      const float expected =
         (float)((qs_val >> (8u * lane)) & 3u) - (float)((hw >> (8u * lane)) & 0xffu);
      EXPECT_EQ(got, fui(expected)) << "lane=" << lane;
      ralloc_free(b.shader);
   }
}

TEST(PackedSbfe, Rejects4x3BitSignedByteSubNegativeControls)
{
   /* 1. Wrong Q mask (0x07070707). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "q3k_neg_qmask");
      nir_def *base = nir_u2u64(&b, nir_channel(&b, nir_load_local_invocation_id(&b), 0));
      nir_def *q = nir_iand_imm(&b, nir_load_global(&b, 1, 32, base), 0x07070707u);
      nir_def *h = nir_iand_imm(&b, nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 4)), 0x04040404u);
      nir_def *s0 = nir_fsub(&b, nir_u2f32(&b, nir_u2u8(&b, q)), nir_u2f32(&b, nir_u2u8(&b, h)));
      nir_def *s1 = nir_fsub(&b, nir_u2f32(&b, nir_u2u8(&b, nir_ushr_imm(&b, q, 8))),
                             nir_u2f32(&b, nir_u2u8(&b, nir_ushr_imm(&b, h, 8))));
      nir_store_global(&b, nir_fadd(&b, s0, s1), nir_iadd_imm(&b, base, 16));
      EXPECT_FALSE(agx_nir_opt_packed_sbfe(b.shader));
      ralloc_free(b.shader);
   }

   /* 2. Wrong H mask (0x08080808). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "q3k_neg_hmask");
      nir_def *base = nir_u2u64(&b, nir_channel(&b, nir_load_local_invocation_id(&b), 0));
      nir_def *q = nir_iand_imm(&b, nir_load_global(&b, 1, 32, base), 0x03030303u);
      nir_def *h = nir_iand_imm(&b, nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 4)), 0x08080808u);
      nir_def *s0 = nir_fsub(&b, nir_u2f32(&b, nir_u2u8(&b, q)), nir_u2f32(&b, nir_u2u8(&b, h)));
      nir_def *s1 = nir_fsub(&b, nir_u2f32(&b, nir_u2u8(&b, nir_ushr_imm(&b, q, 8))),
                             nir_u2f32(&b, nir_u2u8(&b, nir_ushr_imm(&b, h, 8))));
      nir_store_global(&b, nir_fadd(&b, s0, s1), nir_iadd_imm(&b, base, 16));
      EXPECT_FALSE(agx_nir_opt_packed_sbfe(b.shader));
      ralloc_free(b.shader);
   }

   /* 3. Unpaired lanes (byte 0 + byte 2 only, no (0,1) or (2,3) pair). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "q3k_neg_unpaired");
      nir_def *base = nir_u2u64(&b, nir_channel(&b, nir_load_local_invocation_id(&b), 0));
      nir_def *q = nir_iand_imm(&b, nir_load_global(&b, 1, 32, base), 0x03030303u);
      nir_def *h = nir_iand_imm(&b, nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 4)), 0x04040404u);
      nir_def *s0 = nir_fsub(&b, nir_u2f32(&b, nir_u2u8(&b, q)), nir_u2f32(&b, nir_u2u8(&b, h)));
      nir_def *s2 = nir_fsub(&b, nir_u2f32(&b, nir_u2u8(&b, nir_ushr_imm(&b, q, 16))),
                             nir_u2f32(&b, nir_u2u8(&b, nir_ushr_imm(&b, h, 16))));
      nir_store_global(&b, nir_fadd(&b, s0, s2), nir_iadd_imm(&b, base, 16));
      EXPECT_FALSE(agx_nir_opt_packed_sbfe(b.shader));
      ralloc_free(b.shader);
   }

   /* 4. Unbounded dynamic shift `s + 1` that can wrap mod 32. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "q3k_neg_unbounded_shift");
      nir_def *base = nir_u2u64(&b, nir_channel(&b, nir_load_local_invocation_id(&b), 0));
      nir_def *q = nir_iand_imm(&b, nir_load_global(&b, 1, 32, base), 0x03030303u);
      nir_def *hmask = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 4));
      nir_def *dyn_s = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 8));
      nir_def *m = nir_ishl_imm(&b, nir_ishl(&b, nir_imm_int(&b, 0x01010101u), dyn_s), 1);
      nir_def *h = nir_ishl_imm(&b, nir_ushr(&b, nir_iand(&b, nir_inot(&b, hmask), m),
                                             nir_iadd_imm(&b, dyn_s, 1)), 2);
      nir_def *s0 = nir_fsub(&b, nir_u2f32(&b, nir_u2u8(&b, q)), nir_u2f32(&b, nir_u2u8(&b, h)));
      nir_def *s1 = nir_fsub(&b, nir_u2f32(&b, nir_u2u8(&b, nir_ushr_imm(&b, q, 8))),
                             nir_u2f32(&b, nir_u2u8(&b, nir_ushr_imm(&b, h, 8))));
      nir_store_global(&b, nir_fadd(&b, s0, s1), nir_iadd_imm(&b, base, 16));
      EXPECT_FALSE(agx_nir_opt_packed_sbfe(b.shader));
      ralloc_free(b.shader);
   }
}

TEST(PackedSbfe, EndToEnd4x3BitSignedCompilesAcrossChips)
{
   const agx_chip chips[] = {AGX_CHIP_G15G, AGX_CHIP_G17P, AGX_CHIP_G17C,
                             AGX_CHIP_G18G};
   for (agx_chip chip : chips) {
      SCOPED_TRACE(chip);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "q3k_4x3bit_e2e");
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      b.fp_math_ctrl = nir_fp_fast_math;

      nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *addr = nir_u2u64(&b, nir_ishl_imm(&b, gid, 6));
      nir_def *qs = nir_load_global(&b, 1, 32, addr, .align_mul = 4);
      nir_def *hmask = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, addr, 4), .align_mul = 4);
      nir_def *sc0 = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, addr, 8), .align_mul = 4);
      nir_def *sc1 = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, addr, 12), .align_mul = 4);
      nir_def *d_f16 = nir_load_global(&b, 1, 16, nir_iadd_imm(&b, addr, 16), .align_mul = 2);
      nir_def *d = nir_f2f32(&b, d_f16);
      nir_def *x = nir_load_global(&b, 4, 32, nir_iadd_imm(&b, addr, 32), .align_mul = 16);

      nir_def *v_im4 = nir_ishl_imm(&b, nir_ubitfield_extract_imm(&b, gid, 3, 1), 2);
      nir_def *m0 = nir_ishl(&b, nir_imm_int(&b, 0x01010101u), v_im4);
      nir_def *h0 = nir_ishl_imm(&b, nir_ushr(&b, nir_iand(&b, nir_inot(&b, hmask), m0), v_im4), 2);
      nir_def *q0 = nir_iand_imm(&b, qs, 0x03030303u);

      nir_def *dot = nullptr;
      for (unsigned i = 0; i < 4; ++i) {
         nir_def *qb = i ? nir_u2u8(&b, nir_ushr_imm(&b, q0, 8 * i)) : nir_u2u8(&b, q0);
         nir_def *hb = i ? nir_u2u8(&b, nir_ushr_imm(&b, h0, 8 * i)) : nir_u2u8(&b, h0);
         nir_def *w = nir_fsub(&b, nir_u2f32(&b, qb), nir_u2f32(&b, hb));
         nir_def *sw = nir_fmul(&b, i < 2 ? sc0 : sc1, w);
         nir_def *xi = nir_channel(&b, x, i);
         dot = dot ? nir_ffma(&b, xi, sw, dot) : nir_fmul(&b, xi, sw);
      }
      nir_store_global(&b, nir_fmul(&b, d, dot), nir_iadd_imm(&b, addr, 48), .align_mul = 4);

      struct agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, chip);

      agx_preprocess_nir(b.shader);
      struct agx_shader_part part = {};
      EXPECT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
      EXPECT_GT(part.info.binary_size, 0u);
      EXPECT_EQ(part.info.scratch_size, 0u);
      free(part.binary);
      ralloc_free(b.shader);
   }
}

TEST(PackedSbfe, RewritesSignedU8TwoComplementNegation)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "signed_u8_neg_iq3");
   b.fp_math_ctrl = nir_fp_fast_math;

   nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *base = nir_u2u64(&b, tid);
   nir_def *grid = nir_load_global(&b, 1, 32, base);
   nir_def *signs = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 4));

   nir_def *bytes[4] = {
      nir_iand_imm(&b, grid, 0xffu),
      nir_ubitfield_extract_imm(&b, grid, 8, 8),
      nir_ubitfield_extract_imm(&b, grid, 16, 8),
      nir_iand_imm(&b, nir_ushr_imm(&b, grid, 24), 0xffu),
   };
   nir_def *sbits[4] = {
      nir_iand_imm(&b, signs, 1u),
      nir_ubitfield_extract_imm(&b, signs, 1, 1),
      nir_ubitfield_extract_imm(&b, signs, 2, 1),
      nir_ubitfield_extract_imm(&b, signs, 3, 1),
   };

   nir_def *acc = nir_imm_float(&b, 0.0f);
   for (unsigned i = 0; i < 4; ++i) {
      nir_def *neg_s = nir_ineg(&b, sbits[i]);
      nir_def *signed_i = nir_iadd(&b, nir_ixor(&b, bytes[i], neg_s), sbits[i]);
      acc = nir_fadd(&b, acc, nir_i2f32(&b, signed_i));
   }
   nir_store_global(&b, acc, nir_iadd_imm(&b, base, 16));

   nir_validate_shader(b.shader, "before signed u8 neg");
   EXPECT_TRUE(agx_nir_opt_packed_sbfe(b.shader));
   nir_validate_shader(b.shader, "after signed u8 neg");
   nir_opt_dce(b.shader);

   EXPECT_EQ(count_alu_op(b.shader, nir_op_i2f32), 0u);
   EXPECT_EQ(count_alu_op(b.shader, nir_op_ineg), 0u);
   EXPECT_EQ(count_alu_op(b.shader, nir_op_ixor), 0u);
   EXPECT_EQ(count_alu_op(b.shader, nir_op_u2f32), 4u);
   EXPECT_EQ(count_alu_op(b.shader, nir_op_fneg), 4u);
   EXPECT_EQ(count_alu_op(b.shader, nir_op_bcsel), 4u);

   /* Verify the redundant `& 0xff` on `ushr(grid, 24)` was dropped so lane 3
    * feeds `u2f32` directly. */
   unsigned u2f_from_ushr = 0;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if (alu->op == nir_op_u2f32) {
            nir_scalar src = nir_scalar_chase_movs(
               nir_scalar_chase_alu_src(nir_get_scalar(&alu->def, 0), 0));
            if (nir_scalar_is_alu(src) && nir_scalar_alu_op(src) == nir_op_ushr)
               u2f_from_ushr++;
         }
      }
   }
   EXPECT_EQ(u2f_from_ushr, 1u);

   ralloc_free(b.shader);
}

TEST(PackedSbfe, SignedU8NegationNegativeControls)
{
   /* 1. nir_fp_preserve_signed_zero must not turn +0.0 into -0.0 when b == 0. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "signed_u8_neg_nsz_guard");
      b.fp_math_ctrl = nir_fp_preserve_signed_zero;
      nir_def *base =
         nir_u2u64(&b, nir_channel(&b, nir_load_local_invocation_id(&b), 0));
      nir_def *grid = nir_load_global(&b, 1, 32, base);
      nir_def *s = nir_iand_imm(&b, nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 4)), 1u);
      nir_def *val = nir_iand_imm(&b, grid, 0xffu);
      nir_def *res = nir_i2f32(&b, nir_iadd(&b, nir_ixor(&b, val, nir_ineg(&b, s)), s));
      nir_store_global(&b, res, nir_iadd_imm(&b, base, 8));
      EXPECT_FALSE(agx_nir_opt_packed_sbfe(b.shader));
      ralloc_free(b.shader);
   }

   /* 2. nir_fp_no_transform must block rewriting. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "signed_u8_neg_exact_guard");
      b.fp_math_ctrl = nir_fp_no_transform;
      nir_def *base =
         nir_u2u64(&b, nir_channel(&b, nir_load_local_invocation_id(&b), 0));
      nir_def *grid = nir_load_global(&b, 1, 32, base);
      nir_def *s = nir_iand_imm(&b, nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 4)), 1u);
      nir_def *val = nir_iand_imm(&b, grid, 0xffu);
      nir_def *res = nir_i2f32(&b, nir_iadd(&b, nir_ixor(&b, val, nir_ineg(&b, s)), s));
      nir_store_global(&b, res, nir_iadd_imm(&b, base, 8));
      EXPECT_FALSE(agx_nir_opt_packed_sbfe(b.shader));
      ralloc_free(b.shader);
   }

   /* 3. Non-u1 sign (mask 3) must not match. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "signed_u8_neg_non_u1");
      b.fp_math_ctrl = nir_fp_fast_math;
      nir_def *base =
         nir_u2u64(&b, nir_channel(&b, nir_load_local_invocation_id(&b), 0));
      nir_def *grid = nir_load_global(&b, 1, 32, base);
      nir_def *s = nir_iand_imm(&b, nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 4)), 3u);
      nir_def *val = nir_iand_imm(&b, grid, 0xffu);
      nir_def *res = nir_i2f32(&b, nir_iadd(&b, nir_ixor(&b, val, nir_ineg(&b, s)), s));
      nir_store_global(&b, res, nir_iadd_imm(&b, base, 8));
      EXPECT_FALSE(agx_nir_opt_packed_sbfe(b.shader));
      ralloc_free(b.shader);
   }

   /* 4. Non-u8 byte source (mask 0x1ff) must not match. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "signed_u8_neg_non_u8");
      b.fp_math_ctrl = nir_fp_fast_math;
      nir_def *base =
         nir_u2u64(&b, nir_channel(&b, nir_load_local_invocation_id(&b), 0));
      nir_def *grid = nir_load_global(&b, 1, 32, base);
      nir_def *s = nir_iand_imm(&b, nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 4)), 1u);
      nir_def *val = nir_iand_imm(&b, grid, 0x1ffu);
      nir_def *res = nir_i2f32(&b, nir_iadd(&b, nir_ixor(&b, val, nir_ineg(&b, s)), s));
      nir_store_global(&b, res, nir_iadd_imm(&b, base, 8));
      EXPECT_FALSE(agx_nir_opt_packed_sbfe(b.shader));
      ralloc_free(b.shader);
   }
}

TEST(PackedSbfe, EndToEndSignedU8NegationCompilesAcrossChips)
{
   const agx_chip chips[] = {AGX_CHIP_G15G, AGX_CHIP_G17P, AGX_CHIP_G17C,
                             AGX_CHIP_G18G};
   for (agx_chip chip : chips) {
      SCOPED_TRACE(chip);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "iq3_signed_u8_e2e");
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      b.fp_math_ctrl = nir_fp_fast_math;

      nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *addr = nir_u2u64(&b, nir_ishl_imm(&b, gid, 5));
      nir_def *grid = nir_load_global(&b, 1, 32, addr, .align_mul = 4);
      nir_def *signs =
         nir_load_global(&b, 1, 32, nir_iadd_imm(&b, addr, 4), .align_mul = 4);
      nir_def *d_f16 =
         nir_load_global(&b, 1, 16, nir_iadd_imm(&b, addr, 8), .align_mul = 2);
      nir_def *scale_f =
         nir_fadd_imm(&b, nir_u2f32(&b, nir_ushr_imm(&b, signs, 28)), 0.5f);
      nir_def *db =
         nir_fmul(&b, nir_fmul_imm(&b, nir_f2f32(&b, d_f16), 0.5f), scale_f);

      nir_def *bytes[4] = {
         nir_iand_imm(&b, grid, 0xffu),
         nir_ubitfield_extract_imm(&b, grid, 8, 8),
         nir_ubitfield_extract_imm(&b, grid, 16, 8),
         nir_iand_imm(&b, nir_ushr_imm(&b, grid, 24), 0xffu),
      };
      nir_def *out[4];
      for (unsigned i = 0; i < 4; ++i) {
         nir_def *sb = i ? nir_ubitfield_extract_imm(&b, signs, i, 1)
                         : nir_iand_imm(&b, signs, 1u);
         nir_def *neg_s = nir_ineg(&b, sb);
         nir_def *si = nir_iadd(&b, nir_ixor(&b, bytes[i], neg_s), sb);
         out[i] = nir_f2f16(&b, nir_fmul(&b, nir_i2f32(&b, si), db));
      }
      nir_store_global(&b, nir_vec(&b, out, 4), nir_iadd_imm(&b, addr, 16),
                       .align_mul = 8);

      struct agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, chip);

      agx_preprocess_nir(b.shader);
      struct agx_shader_part part = {};
      EXPECT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
      EXPECT_GT(part.info.binary_size, 0u);
      EXPECT_EQ(part.info.scratch_size, 0u);
      free(part.binary);
      ralloc_free(b.shader);
   }
}

TEST(PackedSbfe, UnsignedBytePairedNibblesAndCoalescedVec2)
{
   /* Coalesced 16x2 Q4_0-style nibble unpack (with reverse component use order
    * .y before .x): 8 nibbles must coalesce into one 32-bit shift + two 32-bit
    * masks (0x0f0f0f0f) feeding 8 byte-aligned u2f32 conversions. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "unsigned_q4_vec2");
   b.fp_math_ctrl = nir_fp_fast_math;

   nir_def *base =
      nir_u2u64(&b, nir_channel(&b, nir_load_local_invocation_id(&b), 0));
   nir_def *w = nir_load_global(&b, 2, 16, base, .align_mul = 4);
   nir_def *x = nir_load_global(&b, 4, 32, nir_iadd_imm(&b, base, 16),
                                .align_mul = 16);

   nir_def *acc = nir_imm_float(&b, 0.0f);
   /* Use .y before .x to verify aligned (even, odd) pack ordering. */
   for (int h = 1; h >= 0; --h) {
      nir_def *vui = nir_u2u32(&b, nir_channel(&b, w, h));
      nir_def *n[4] = {
         nir_u2f32(&b, nir_iand_imm(&b, vui, 0xfu)),
         nir_u2f32(&b, nir_ubitfield_extract_imm(&b, vui, 4, 4)),
         nir_u2f32(&b, nir_iand_imm(&b, nir_ushr_imm(&b, vui, 8), 0xfu)),
         nir_u2f32(&b, nir_ushr_imm(&b, vui, 12)),
      };
      for (unsigned i = 0; i < 4; ++i)
         acc = nir_ffma(&b, nir_channel(&b, x, i),
                        nir_fadd_imm(&b, n[i], -8.0f), acc);
   }
   nir_store_global(&b, acc, nir_iadd_imm(&b, base, 32), .align_mul = 4);

   EXPECT_TRUE(agx_nir_opt_packed_sbfe(b.shader));
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "after unsigned vec2 nibble pairing");

   unsigned pack32 = 0, iand_0f0f0f0f = 0, u2u8_cnt = 0;
   nir_foreach_function_impl(impl, b.shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op == nir_op_pack_32_2x16_split) {
               pack32++;
               /* Must pack (.x, .y) in canonical order regardless of use order. */
               nir_scalar s0 = nir_scalar_chase_movs(
                  nir_scalar_chase_alu_src(nir_get_scalar(&alu->def, 0), 0));
               nir_scalar s1 = nir_scalar_chase_movs(
                  nir_scalar_chase_alu_src(nir_get_scalar(&alu->def, 0), 1));
               EXPECT_EQ(s0.comp, 0u);
               EXPECT_EQ(s1.comp, 1u);
            } else if (alu->op == nir_op_iand && alu->def.bit_size == 32) {
               nir_scalar s1 =
                  nir_scalar_chase_alu_src(nir_get_scalar(&alu->def, 0), 1);
               if (nir_scalar_is_const(s1) &&
                   nir_scalar_as_uint(s1) == 0x0f0f0f0fu)
                  iand_0f0f0f0f++;
            } else if (alu->op == nir_op_u2u8) {
               u2u8_cnt++;
            }
         }
      }
   }
   EXPECT_EQ(pack32, 1u);
   EXPECT_EQ(iand_0f0f0f0f, 2u);
   EXPECT_EQ(u2u8_cnt, 4u);
   ralloc_free(b.shader);
}

TEST(PackedSbfe, UnsignedPackedBitfieldsNegativeCases)
{
   /* 1. Single pair (only 2 nibbles) must not be rewritten. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "unsigned_single_pair");
      nir_def *base =
         nir_u2u64(&b, nir_channel(&b, nir_load_local_invocation_id(&b), 0));
      nir_def *vui = nir_u2u32(&b, nir_load_global(&b, 1, 16, base));
      nir_def *lo = nir_u2f32(&b, nir_iand_imm(&b, vui, 0xfu));
      nir_def *hi = nir_u2f32(&b, nir_ubitfield_extract_imm(&b, vui, 8, 4));
      nir_store_global(&b, nir_fadd(&b, lo, hi), nir_iadd_imm(&b, base, 8));
      EXPECT_FALSE(agx_nir_opt_packed_sbfe(b.shader));
      ralloc_free(b.shader);
   }

   /* 2. High-fanout (> 4) biased nibbles (like 8-column Q4_0 GEMV) must be
    * skipped across the entire function, including cold remainder blocks. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "unsigned_high_fanout_biased");
      b.fp_math_ctrl = nir_fp_fast_math;
      nir_def *base =
         nir_u2u64(&b, nir_channel(&b, nir_load_local_invocation_id(&b), 0));
      nir_def *cond = nir_ine_imm(&b, nir_load_global(&b, 1, 32, base), 0u);
      nir_def *w = nir_u2u32(&b, nir_load_global(&b, 1, 16, nir_iadd_imm(&b, base, 4)));

      nir_def *xs[6];
      for (unsigned c = 0; c < 6; ++c)
         xs[c] = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 16 + c * 4));

      nir_push_if(&b, cond);
      {
         nir_def *n[4] = {
            nir_fadd_imm(&b, nir_u2f32(&b, nir_iand_imm(&b, w, 0xfu)), -8.0f),
            nir_fadd_imm(&b, nir_u2f32(&b, nir_ubitfield_extract_imm(&b, w, 4, 4)), -8.0f),
            nir_fadd_imm(&b, nir_u2f32(&b, nir_ubitfield_extract_imm(&b, w, 8, 4)), -8.0f),
            nir_fadd_imm(&b, nir_u2f32(&b, nir_ushr_imm(&b, w, 12)), -8.0f),
         };
         for (unsigned c = 0; c < 6; ++c) {
            nir_def *s = nir_fmul(&b, xs[c], n[0]);
            for (unsigned i = 1; i < 4; ++i)
               s = nir_ffma(&b, xs[c], n[i], s);
            nir_store_global(&b, s, nir_iadd_imm(&b, base, 64 + c * 4));
         }
      }
      nir_push_else(&b, NULL);
      {
         /* Cold remainder with fanout = 1 must also stay untouched. */
         nir_def *n[4] = {
            nir_fadd_imm(&b, nir_u2f32(&b, nir_iand_imm(&b, w, 0xfu)), -8.0f),
            nir_fadd_imm(&b, nir_u2f32(&b, nir_ubitfield_extract_imm(&b, w, 4, 4)), -8.0f),
            nir_fadd_imm(&b, nir_u2f32(&b, nir_ubitfield_extract_imm(&b, w, 8, 4)), -8.0f),
            nir_fadd_imm(&b, nir_u2f32(&b, nir_ushr_imm(&b, w, 12)), -8.0f),
         };
         nir_def *s = nir_fmul(&b, xs[0], n[0]);
         for (unsigned i = 1; i < 4; ++i)
            s = nir_ffma(&b, xs[0], n[i], s);
         nir_store_global(&b, s, nir_iadd_imm(&b, base, 96));
      }
      nir_pop_if(&b, NULL);

      EXPECT_FALSE(agx_nir_opt_packed_sbfe(b.shader));
      ralloc_free(b.shader);
   }

   /* 3. Negative ubitfield_extract offset (-3, width 4) wraps 32-bit
    * (offset + width == 1 <= 16) if offset >= 16 is not checked first. Must
    * be rejected cleanly without out-of-bounds slot[] indexing. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "unsigned_neg_offset_oob");
      nir_def *base =
         nir_u2u64(&b, nir_channel(&b, nir_load_local_invocation_id(&b), 0));
      nir_def *vui = nir_u2u32(&b, nir_load_global(&b, 1, 16, base));
      nir_def *n0 =
         nir_u2f32(&b, nir_ubitfield_extract_imm(&b, vui, -3, 4));
      nir_def *n1 =
         nir_u2f32(&b, nir_ubitfield_extract_imm(&b, vui, 4, 4));
      nir_def *n2 =
         nir_u2f32(&b, nir_ubitfield_extract_imm(&b, vui, 8, 4));
      nir_def *n3 =
         nir_u2f32(&b, nir_ubitfield_extract_imm(&b, vui, 12, 4));
      nir_def *sum = nir_fadd(&b, nir_fadd(&b, n0, n1), nir_fadd(&b, n2, n3));
      nir_store_global(&b, sum, nir_iadd_imm(&b, base, 8));
      EXPECT_FALSE(agx_nir_opt_packed_sbfe(b.shader));
      ralloc_free(b.shader);
   }

   /* 4. Same 32-bit unsigned wraparound check for signed ibitfield_extract. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "signed_neg_offset_oob");
      nir_def *base =
         nir_u2u64(&b, nir_channel(&b, nir_load_local_invocation_id(&b), 0));
      nir_def *vui = nir_u2u32(&b, nir_load_global(&b, 1, 16, base));
      nir_def *n0 =
         nir_i2f32(&b, nir_ibitfield_extract_imm(&b, vui, -3, 4));
      nir_def *n1 =
         nir_i2f32(&b, nir_ibitfield_extract_imm(&b, vui, 4, 4));
      nir_def *n2 =
         nir_i2f32(&b, nir_ibitfield_extract_imm(&b, vui, 8, 4));
      nir_def *n3 =
         nir_i2f32(&b, nir_ibitfield_extract_imm(&b, vui, 12, 4));
      nir_def *sum = nir_fadd(&b, nir_fadd(&b, n0, n1), nir_fadd(&b, n2, n3));
      nir_store_global(&b, sum, nir_iadd_imm(&b, base, 8));
      EXPECT_FALSE(agx_nir_opt_packed_sbfe(b.shader));
      ralloc_free(b.shader);
   }
}

TEST(PackedSbfe, EndToEndUnsignedQ4CompilesAcrossChips)
{
   const agx_chip chips[] = {AGX_CHIP_G15G, AGX_CHIP_G17P, AGX_CHIP_G17C,
                             AGX_CHIP_G18G};
   for (agx_chip chip : chips) {
      SCOPED_TRACE(chip);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "q4_0_unsigned_e2e");
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      b.fp_math_ctrl = nir_fp_fast_math;

      nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *addr = nir_u2u64(&b, nir_ishl_imm(&b, gid, 5));
      nir_def *qs = nir_load_global(&b, 2, 16, addr, .align_mul = 4);
      nir_def *d = nir_f2f32(
         &b, nir_load_global(&b, 1, 16, nir_iadd_imm(&b, addr, 4), .align_mul = 2));
      nir_def *x0 =
         nir_load_global(&b, 4, 32, nir_iadd_imm(&b, addr, 16), .align_mul = 16);
      nir_def *x1 =
         nir_load_global(&b, 4, 32, nir_iadd_imm(&b, addr, 32), .align_mul = 16);

      nir_def *acc = NULL;
      for (unsigned h = 0; h < 2; ++h) {
         nir_def *vui = nir_u2u32(&b, nir_channel(&b, qs, h));
         nir_def *xv = h == 0 ? x0 : x1;
         nir_def *n[4] = {
            nir_fadd_imm(&b, nir_u2f32(&b, nir_iand_imm(&b, vui, 0xfu)), -8.0f),
            nir_fadd_imm(&b, nir_u2f32(&b, nir_ubitfield_extract_imm(&b, vui, 4, 4)), -8.0f),
            nir_fadd_imm(&b, nir_u2f32(&b, nir_ubitfield_extract_imm(&b, vui, 8, 4)), -8.0f),
            nir_fadd_imm(&b, nir_u2f32(&b, nir_ushr_imm(&b, vui, 12)), -8.0f),
         };
         for (unsigned i = 0; i < 4; ++i) {
            nir_def *xi = nir_channel(&b, xv, i);
            acc = acc ? nir_ffma(&b, xi, n[i], acc) : nir_fmul(&b, xi, n[i]);
         }
      }
      nir_store_global(&b, nir_fmul(&b, acc, d), nir_iadd_imm(&b, addr, 48),
                       .align_mul = 4);

      struct agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, chip);

      agx_preprocess_nir(b.shader);
      struct agx_shader_part part = {};
      EXPECT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
      EXPECT_GT(part.info.binary_size, 0u);
      EXPECT_EQ(part.info.scratch_size, 0u);
      free(part.binary);
      ralloc_free(b.shader);
   }
}

} // namespace
