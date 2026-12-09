/* Copyright 2026 Aurora Silicon; SPDX-License-Identifier: MIT */

#include <gtest/gtest.h>
#include "agx_test.h"
#include "compiler/nir/nir_builder.h"

extern "C" {
#include "agx_compile.h"
#include "agx_nir.h"
}

namespace {

static uint32_t
fold_u32_result(nir_shader *s)
{
   nir_opt_constant_folding(s);
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic ==
                   nir_intrinsic_store_global) {
               nir_intrinsic_instr *st = nir_instr_as_intrinsic(instr);
               EXPECT_TRUE(nir_src_is_const(st->src[0]));
               return (uint32_t)nir_src_as_uint(st->src[0]);
            }
         }
      }
   }
   ADD_FAILURE() << "missing store_global";
   return 0;
}

static uint32_t
eval_fadd_rtz(uint32_t a, uint32_t b_bits)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "fp32_rtz_add");
   b.shader->info.float_controls_execution_mode =
      FLOAT_CONTROLS_ROUNDING_MODE_RTZ_FP32;
   nir_def *p = agx_test_load_preamble(&b, 1, 64, 0);
   nir_def *r = nir_fadd(&b, nir_imm_int(&b, a), nir_imm_int(&b, b_bits));
   nir_store_global(&b, r, p, .align_mul = 4);
   EXPECT_TRUE(agx_nir_lower_fp32_rtz(b.shader));
   nir_validate_shader(b.shader, "fp32_rtz_add");
   uint32_t out = fold_u32_result(b.shader);
   ralloc_free(b.shader);
   return out;
}

static uint32_t
eval_fmul_rtz(uint32_t a, uint32_t b_bits)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "fp32_rtz_mul");
   b.shader->info.float_controls_execution_mode =
      FLOAT_CONTROLS_ROUNDING_MODE_RTZ_FP32;
   nir_def *p = agx_test_load_preamble(&b, 1, 64, 0);
   nir_def *r = nir_fmul(&b, nir_imm_int(&b, a), nir_imm_int(&b, b_bits));
   nir_store_global(&b, r, p, .align_mul = 4);
   EXPECT_TRUE(agx_nir_lower_fp32_rtz(b.shader));
   nir_validate_shader(b.shader, "fp32_rtz_mul");
   uint32_t out = fold_u32_result(b.shader);
   ralloc_free(b.shader);
   return out;
}

static uint32_t
eval_ffma_rtz(uint32_t a, uint32_t b_bits, uint32_t c)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "fp32_rtz_fma");
   b.shader->info.float_controls_execution_mode =
      FLOAT_CONTROLS_ROUNDING_MODE_RTZ_FP32;
   nir_def *p = agx_test_load_preamble(&b, 1, 64, 0);
   nir_def *r = nir_ffma(&b, nir_imm_int(&b, a), nir_imm_int(&b, b_bits),
                         nir_imm_int(&b, c));
   nir_store_global(&b, r, p, .align_mul = 4);
   EXPECT_TRUE(agx_nir_lower_fp32_rtz(b.shader));
   nir_validate_shader(b.shader, "fp32_rtz_fma");
   uint32_t out = fold_u32_result(b.shader);
   ralloc_free(b.shader);
   return out;
}

static uint32_t
eval_u2f32_rtz(uint32_t u)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "fp32_rtz_u2f");
   b.shader->info.float_controls_execution_mode =
      FLOAT_CONTROLS_ROUNDING_MODE_RTZ_FP32;
   nir_def *p = agx_test_load_preamble(&b, 1, 64, 0);
   nir_store_global(&b, nir_u2f32(&b, nir_imm_int(&b, u)), p, .align_mul = 4);
   EXPECT_TRUE(agx_nir_lower_fp32_rtz(b.shader));
   nir_validate_shader(b.shader, "fp32_rtz_u2f");
   uint32_t out = fold_u32_result(b.shader);
   ralloc_free(b.shader);
   return out;
}

static uint32_t
eval_i2f32_rtz(int32_t i)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "fp32_rtz_i2f");
   b.shader->info.float_controls_execution_mode =
      FLOAT_CONTROLS_ROUNDING_MODE_RTZ_FP32;
   nir_def *p = agx_test_load_preamble(&b, 1, 64, 0);
   nir_store_global(&b, nir_i2f32(&b, nir_imm_int(&b, i)), p, .align_mul = 4);
   EXPECT_TRUE(agx_nir_lower_fp32_rtz(b.shader));
   nir_validate_shader(b.shader, "fp32_rtz_i2f");
   uint32_t out = fold_u32_result(b.shader);
   ralloc_free(b.shader);
   return out;
}

TEST(Fp32Rtz, NoOpWithoutExecutionMode)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "fp32_no_rtz");
   nir_def *p = agx_test_load_preamble(&b, 1, 64, 0);
   nir_def *x = nir_load_global(&b, 1, 32, p, .align_mul = 4);
   nir_def *y = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, p, 4), .align_mul = 4);
   nir_store_global(&b, nir_fadd(&b, x, y), nir_iadd_imm(&b, p, 8), .align_mul = 4);

   EXPECT_FALSE(agx_nir_lower_fp32_rtz(b.shader));
   nir_validate_shader(b.shader, "fp32_no_rtz");
   ralloc_free(b.shader);
}

TEST(Fp32Rtz, ExactAddMulFmaEdgeCases)
{
   /* 1.0f + (-2^-30): exact < 1.0f -> RTZ steps back to 0x3f7fffff. */
   EXPECT_EQ(eval_fadd_rtz(0x3f800000u, 0xb0800000u), 0x3f7fffffu);
   /* 1.0f + (+2^-30): exact > 1.0f -> RTZ stays 1.0f. */
   EXPECT_EQ(eval_fadd_rtz(0x3f800000u, 0x30800000u), 0x3f800000u);
   /* Finite overflow -> ±FLT_MAX (0x7f7fffff / 0xff7fffff). */
   EXPECT_EQ(eval_fadd_rtz(0x7f7fffffu, 0x7f7fffffu), 0x7f7fffffu);
   EXPECT_EQ(eval_fadd_rtz(0xff7fffffu, 0xff7fffffu), 0xff7fffffu);
   /* +inf + 1.0f stays +inf. */
   EXPECT_EQ(eval_fadd_rtz(0x7f800000u, 0x3f800000u), 0x7f800000u);
   /* Exact cancellation and -0 + -0. */
   EXPECT_EQ(eval_fadd_rtz(0x3f800000u, 0xbf800000u), 0x00000000u);
   EXPECT_EQ(eval_fadd_rtz(0x80000000u, 0x80000000u), 0x80000000u);

   /* Mul: (1 + 2^-23) * (1 + 2^-23) = 1 + 2^-22 + 2^-46 -> RTZ = 1 + 2^-22
    * (0x3f800002), while (1 + 2^-23) * (1 - 2^-23) = 1 - 2^-46 -> RTZ steps
    * back to 0x3f7fffff! */
   EXPECT_EQ(eval_fmul_rtz(0x3f800001u, 0x3f800001u), 0x3f800002u);
   EXPECT_EQ(eval_fmul_rtz(0x3f800001u, 0x3f7ffffeu), 0x3f7fffffu);
   /* Mul finite overflow -> ±FLT_MAX. */
   EXPECT_EQ(eval_fmul_rtz(0x7f7fffffu, 0x40000000u), 0x7f7fffffu);
   EXPECT_EQ(eval_fmul_rtz(0xff7fffffu, 0x40000000u), 0xff7fffffu);

   /* FMA: (2^-20 * -2^-20) + 1.0f = 1.0f - 2^-40 -> RTZ = 0x3f7fffff. */
   EXPECT_EQ(eval_ffma_rtz(0x35800000u, 0xb5800000u, 0x3f800000u), 0x3f7fffffu);
}

TEST(Fp32Rtz, Int32ToFp32EdgeCases)
{
   /* UINT32_MAX rounds to 2^32 in RTNE -> RTZ must return 0x4f7fffff. */
   EXPECT_EQ(eval_u2f32_rtz(0xffffffffu), 0x4f7fffffu);
   /* 2^24 + 3 = 16777219: RTNE rounds up to 16777220 (0x4b800002), RTZ = 16777218 (0x4b800001). */
   EXPECT_EQ(eval_u2f32_rtz(16777219u), 0x4b800001u);
   /* INT32_MAX = 2^31 - 1 -> RTZ = 0x4effffff; -INT32_MAX -> 0xceffffff;
    * INT32_MIN = -2^31 is exact (0xcf000000). */
   EXPECT_EQ(eval_i2f32_rtz(INT32_MAX), 0x4effffffu);
   EXPECT_EQ(eval_i2f32_rtz(-INT32_MAX), 0xceffffffu);
   EXPECT_EQ(eval_i2f32_rtz(INT32_MIN), 0xcf000000u);
}

TEST(Fp32Rtz, LowersFp32SubgroupFaddAndFmul)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "fp32_rtz_sg");
   b.shader->info.float_controls_execution_mode =
      FLOAT_CONTROLS_ROUNDING_MODE_RTZ_FP32;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   nir_def *p = agx_test_load_preamble(&b, 1, 64, 0);
   nir_def *x = nir_load_global(&b, 1, 32, p, .align_mul = 4);
   nir_def *r = nir_reduce(&b, x, .reduction_op = nir_op_fadd);
   nir_store_global(&b, r, nir_iadd_imm(&b, p, 4), .align_mul = 4);

   EXPECT_TRUE(agx_nir_lower_subgroups_g17p(b.shader));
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
   nir_validate_shader(b.shader, "fp32_rtz_sg");
   ralloc_free(b.shader);
}

TEST(Fp32Rtz, CompilesEndToEndAcrossEncodings)
{
   for (enum agx_chip chip : {AGX_CHIP_G13G, AGX_CHIP_G16G, AGX_CHIP_G17C}) {
      SCOPED_TRACE(chip);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "fp32_rtz_e2e");
      b.shader->info.float_controls_execution_mode =
         FLOAT_CONTROLS_ROUNDING_MODE_RTZ_FP32;
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *base = agx_test_load_preamble(&b, 1, 64, 0);
      nir_def *lane = nir_u2u64(&b, nir_load_local_invocation_index(&b));
      nir_def *addr = nir_iadd(&b, base, nir_ishl_imm(&b, lane, 5));

      nir_def *a = nir_load_global(&b, 1, 32, addr, .align_mul = 4);
      nir_def *c = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, addr, 4), .align_mul = 4);
      nir_def *d = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, addr, 8), .align_mul = 4);
      nir_def *i = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, addr, 12), .align_mul = 4);
      nir_def *u = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, addr, 16), .align_mul = 4);

      nir_def *sum = nir_fadd(&b, a, c);
      nir_def *prod = nir_fmul(&b, sum, d);
      nir_def *fma = nir_ffma(&b, prod, a, nir_i2f32(&b, i));
      nir_def *out = nir_fadd(&b, fma, nir_u2f32(&b, u));
      nir_store_global(&b, out, nir_iadd_imm(&b, addr, 20), .align_mul = 4);

      agx_shader_key key = {};
      key.dev.chip = chip;
      key.dev.encoding = (chip == AGX_CHIP_G13G) ? AGX_ISA_ENCODING_AGX2
                       : (chip == AGX_CHIP_G17C) ? AGX_ISA_ENCODING_AGX3C
                                                 : AGX_ISA_ENCODING_AGX3B;
      key.no_preamble = true;
      key.reserved_preamble = 32;

      if (chip == AGX_CHIP_G17C)
         agx_preprocess_nir_m5(b.shader);
      else if (chip == AGX_CHIP_G16G)
         agx_preprocess_nir_native(b.shader, chip);
      else
         agx_preprocess_nir(b.shader);

      agx_shader_part part = {};
      ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
      EXPECT_GT(part.info.main_size, 0u);
      free(part.binary);
      ralloc_free(b.shader);
   }
}

} // namespace
