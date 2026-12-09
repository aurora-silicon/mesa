/* Copyright 2026 Aurora Silicon; SPDX-License-Identifier: MIT */

#include <gtest/gtest.h>
#include "agx_test.h"
#include "compiler/nir/nir_builder.h"

extern "C" {
#include "agx_compile.h"
#include "agx_nir.h"
}

namespace {

static unsigned
count_bcsel_16(nir_shader *s)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op == nir_op_bcsel && alu->def.bit_size == 16)
               ++n;
         }
      }
   }
   return n;
}

TEST(Fp16Ftz, NoOpWithoutExecutionMode)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "fp16_no_ftz");
   nir_def *p = agx_test_load_preamble(&b, 1, 64, 0);
   nir_def *x = nir_load_global(&b, 1, 16, p, .align_mul = 2);
   nir_def *y = nir_load_global(&b, 1, 16, nir_iadd_imm(&b, p, 2), .align_mul = 2);
   nir_def *r = nir_fadd(&b, x, y);
   nir_store_global(&b, r, nir_iadd_imm(&b, p, 4), .align_mul = 2);

   EXPECT_FALSE(agx_nir_lower_fp16_ftz_early(b.shader));
   EXPECT_FALSE(agx_nir_lower_fp16_ftz(b.shader));
   EXPECT_EQ(count_bcsel_16(b.shader), 0u);
   nir_validate_shader(b.shader, "fp16_no_ftz");
   ralloc_free(b.shader);
}

TEST(Fp16Ftz, FlushesAluInputsAndOutputsWithoutDoubleFlush)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "fp16_alu_chain");
   b.shader->info.float_controls_execution_mode =
      FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP16;
   nir_def *p = agx_test_load_preamble(&b, 1, 64, 0);
   nir_def *x = nir_load_global(&b, 1, 16, p, .align_mul = 2);
   nir_def *y = nir_load_global(&b, 1, 16, nir_iadd_imm(&b, p, 2), .align_mul = 2);
   nir_def *z = nir_load_global(&b, 1, 16, nir_iadd_imm(&b, p, 4), .align_mul = 2);
   /* a = fadd(x, y): flushes x, y (2 inputs) + a (1 output) = 3.
    * r = fmul(a, z): a is already flushed, flushes z (1 input) + r (1 output) = 2.
    * Total = 5 flushes (no redundant double-flush on a). */
   nir_def *a = nir_fadd(&b, x, y);
   nir_def *r = nir_fmul(&b, a, z);
   nir_store_global(&b, r, nir_iadd_imm(&b, p, 8), .align_mul = 2);

   EXPECT_TRUE(agx_nir_lower_fp16_ftz(b.shader));
   EXPECT_EQ(count_bcsel_16(b.shader), 5u);
   nir_validate_shader(b.shader, "fp16_alu_chain");
   ralloc_free(b.shader);
}

TEST(Fp16Ftz, PreservesRawLoadStoreAndSelect)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "fp16_raw_copy");
   b.shader->info.float_controls_execution_mode =
      FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP16;
   nir_def *p = agx_test_load_preamble(&b, 1, 64, 0);
   nir_def *x = nir_load_global(&b, 1, 16, p, .align_mul = 2);
   nir_def *y = nir_load_global(&b, 1, 16, nir_iadd_imm(&b, p, 2), .align_mul = 2);
   nir_def *cond = nir_ine_imm(&b, nir_load_global(&b, 1, 32, nir_iadd_imm(&b, p, 8), .align_mul = 4), 0);
   nir_def *sel = nir_bcsel(&b, cond, x, y);
   nir_store_global(&b, sel, nir_iadd_imm(&b, p, 16), .align_mul = 2);

   EXPECT_FALSE(agx_nir_lower_fp16_ftz(b.shader));
   EXPECT_EQ(count_bcsel_16(b.shader), 1u);
   nir_validate_shader(b.shader, "fp16_raw_copy");
   ralloc_free(b.shader);
}

TEST(Fp16Ftz, FlushesConvertFromFp16AndToFp16)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "fp16_convert");
   b.shader->info.float_controls_execution_mode =
      FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP16;
   nir_def *p = agx_test_load_preamble(&b, 1, 64, 0);
   nir_def *h = nir_load_global(&b, 1, 16, p, .align_mul = 2);
   nir_def *f = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, p, 4), .align_mul = 4);
   nir_def *w = nir_f2f32(&b, h);
   nir_def *n = nir_f2f16(&b, f);
   nir_store_global(&b, w, nir_iadd_imm(&b, p, 8), .align_mul = 4);
   nir_store_global(&b, n, nir_iadd_imm(&b, p, 12), .align_mul = 2);

   EXPECT_TRUE(agx_nir_lower_fp16_ftz(b.shader));
   /* 1 input flush on f2f32(h), 1 output flush on f2f16(f). */
   EXPECT_EQ(count_bcsel_16(b.shader), 2u);
   nir_validate_shader(b.shader, "fp16_convert");
   ralloc_free(b.shader);
}

TEST(Fp16Ftz, FlushesFabsFnegOnceAndFoldsDenormConst)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "fp16_sign_const");
   b.shader->info.float_controls_execution_mode =
      FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP16;
   nir_def *p = agx_test_load_preamble(&b, 1, 64, 0);
   nir_def *x = nir_load_global(&b, 1, 16, p, .align_mul = 2);
   nir_def *a = nir_fabs(&b, x);
   nir_def *n = nir_fneg(&b, a);
   /* -denorm constant (0x8001) into f2f32 should fold to -0.0h (0x8000)
    * without emitting a bcsel. */
   nir_def *c = nir_f2f32(&b, nir_imm_intN_t(&b, 0x8001, 16));
   nir_store_global(&b, n, nir_iadd_imm(&b, p, 4), .align_mul = 2);
   nir_store_global(&b, c, nir_iadd_imm(&b, p, 8), .align_mul = 4);

   EXPECT_TRUE(agx_nir_lower_fp16_ftz(b.shader));
   /* Only fabs(x) flushes; fneg(a) sees a is already flushed; const folds. */
   EXPECT_EQ(count_bcsel_16(b.shader), 1u);
   nir_validate_shader(b.shader, "fp16_sign_const");

   /* Verify the constant fed to f2f32 was folded to -0.0h (0x8000). */
   bool found_f2f32 = false;
   nir_foreach_function_impl(impl, b.shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_alu &&
                nir_instr_as_alu(instr)->op == nir_op_f2f32) {
               nir_alu_instr *alu = nir_instr_as_alu(instr);
               ASSERT_TRUE(nir_src_is_const(alu->src[0].src));
               EXPECT_EQ(nir_src_as_uint(alu->src[0].src), 0x8000u);
               found_f2f32 = true;
            }
         }
      }
   }
   EXPECT_TRUE(found_f2f32);
   ralloc_free(b.shader);
}

TEST(Fp16Ftz, EarlyFlushesFrexpAndLowersFp16SubgroupArith)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "fp16_early");
   b.shader->info.float_controls_execution_mode =
      FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP16;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *p = agx_test_load_preamble(&b, 1, 64, 0);
   nir_def *x = nir_load_global(&b, 1, 16, p, .align_mul = 2);
   nir_def *sig = nir_frexp_sig(&b, x);
   nir_def *red = nir_reduce(&b, x, .reduction_op = nir_op_fadd);
   nir_store_global(&b, sig, nir_iadd_imm(&b, p, 4), .align_mul = 2);
   nir_store_global(&b, red, nir_iadd_imm(&b, p, 8), .align_mul = 2);

   EXPECT_TRUE(agx_nir_lower_fp16_ftz_early(b.shader));
   EXPECT_EQ(count_bcsel_16(b.shader), 2u);
   EXPECT_TRUE(agx_nir_lower_subgroups_g17p(b.shader));

   /* Under FTZ16, 16-bit fadd reduce must be lowered rather than kept as a
    * native reduce intrinsic. */
   bool has_reduce = false;
   nir_foreach_function_impl(impl, b.shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic ==
                   nir_intrinsic_reduce)
               has_reduce = true;
         }
      }
   }
   EXPECT_FALSE(has_reduce);
   nir_validate_shader(b.shader, "fp16_early");
   ralloc_free(b.shader);
}

TEST(Fp16Ftz, TextureSampleFlushesButTxfAndSparseDoNot)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "fp16_tex");
   b.shader->info.float_controls_execution_mode =
      FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP16;
   nir_def *p = agx_test_load_preamble(&b, 1, 64, 0);

   nir_tex_instr *sample = nir_tex_instr_create(b.shader, 1);
   sample->op = nir_texop_tex;
   sample->sampler_dim = GLSL_SAMPLER_DIM_2D;
   sample->dest_type = nir_type_float16;
   sample->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord,
                                        nir_imm_vec2(&b, 0.5f, 0.5f));
   nir_def_init(&sample->instr, &sample->def, 4, 16);
   nir_builder_instr_insert(&b, &sample->instr);

   nir_tex_instr *txf = nir_tex_instr_create(b.shader, 1);
   txf->op = nir_texop_txf;
   txf->sampler_dim = GLSL_SAMPLER_DIM_2D;
   txf->dest_type = nir_type_float16;
   txf->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, nir_imm_ivec2(&b, 0, 0));
   nir_def_init(&txf->instr, &txf->def, 4, 16);
   nir_builder_instr_insert(&b, &txf->instr);

   nir_tex_instr *sparse = nir_tex_instr_create(b.shader, 1);
   sparse->op = nir_texop_tex;
   sparse->is_sparse = true;
   sparse->sampler_dim = GLSL_SAMPLER_DIM_2D;
   sparse->dest_type = nir_type_float16;
   sparse->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord,
                                        nir_imm_vec2(&b, 0.5f, 0.5f));
   nir_def_init(&sparse->instr, &sparse->def, 5, 16);
   nir_builder_instr_insert(&b, &sparse->instr);

   nir_store_global(&b, &sample->def, p, .align_mul = 8);
   nir_store_global(&b, &txf->def, nir_iadd_imm(&b, p, 16), .align_mul = 8);
   nir_store_global(&b, nir_channel(&b, &sparse->def, 0),
                    nir_iadd_imm(&b, p, 32), .align_mul = 2);

   EXPECT_TRUE(agx_nir_lower_fp16_ftz(b.shader));
   EXPECT_EQ(count_bcsel_16(b.shader), 1u);
   nir_validate_shader(b.shader, "fp16_tex");
   ralloc_free(b.shader);
}

} // namespace
