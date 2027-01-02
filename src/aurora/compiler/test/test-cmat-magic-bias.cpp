/*
 * Copyright 2027 Thomas Glanzmann
 * SPDX-License-Identifier: MIT
 */

#include <cstring>
#include <gtest/gtest.h>

#include "agx_compiler.h"
#include "agx_test.h"

extern "C" {
#include "compiler/nir/nir_builder.h"
#include "agx_nir.h"
}

namespace {

static constexpr uint32_t kMagicPos = 0x4b400000u; /* +12582912.0f */
static constexpr uint32_t kMagicNeg = 0xcb400000u; /* -12582912.0f */

static nir_def *
make_vec8_const(nir_builder *b, uint32_t bits)
{
   nir_def *s = nir_imm_int(b, bits);
   nir_def *lanes[8] = {s, s, s, s, s, s, s, s};
   return nir_vec(b, lanes, 8);
}

static unsigned
count_op(nir_shader *s, nir_op op)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, s) {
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

static bool
is_zero_vec8(nir_def *def)
{
   if (def->bit_size != 32 || def->num_components != 8)
      return false;
   for (unsigned c = 0; c < 8; ++c) {
      nir_scalar s = nir_scalar_resolved(def, c);
      if (!nir_scalar_is_const(s) || nir_scalar_as_uint(s) != 0u)
         return false;
   }
   return true;
}

} /* namespace */

TEST(CmatMagicBias, RewritesChainsAndAdjacentConsumerWithoutSkippingSiblings)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL,
                                                  "cmat-magic-bias-adjacent");
   nir_def *ptr = nir_load_preamble(&b, 1, 64);
   nir_def *a0 = nir_load_global(&b, 2, 32, ptr, .align_mul = 4);
   nir_def *b0 = nir_load_global(&b, 2, 32, nir_iadd_imm(&b, ptr, 8), .align_mul = 4);
   nir_def *a1 = nir_load_global(&b, 2, 32, nir_iadd_imm(&b, ptr, 16), .align_mul = 4);
   nir_def *b1 = nir_load_global(&b, 2, 32, nir_iadd_imm(&b, ptr, 24), .align_mul = 4);
   nir_def *magic = make_vec8_const(&b, kMagicPos);
   nir_def *neg_magic = nir_imm_int(&b, kMagicNeg);

   /* Tile 1: single-step S8xS8 whose fadd consumer immediately follows it in
    * the same block (guards against safe-iterator next-pointer invalidation). */
   nir_def *m0 = nir_cmat_muladd_agx(&b, a0, b0, magic,
                                     .src_type = nir_type_int8,
                                     .src_type2 = nir_type_int8,
                                     .saturate = 2);
   nir_def *sum = nir_imm_float(&b, 0.0f);
   for (unsigned c = 0; c < 8; ++c)
      sum = nir_ffma(&b, nir_fadd(&b, nir_channel(&b, m0, c), neg_magic),
                     nir_imm_float(&b, 0.5f), sum);

   /* Tile 2: 2-step S8xS8 chain following Tile 1 in the same block. */
   nir_def *m1 = nir_cmat_muladd_agx(&b, a0, b1, magic,
                                     .src_type = nir_type_int8,
                                     .src_type2 = nir_type_int8,
                                     .saturate = 2);
   nir_def *m2 = nir_cmat_muladd_agx(&b, a1, b0, m1,
                                     .src_type = nir_type_int8,
                                     .src_type2 = nir_type_int8,
                                     .saturate = 2);
   for (unsigned c = 0; c < 8; ++c)
      sum = nir_ffma(&b, nir_fadd(&b, nir_channel(&b, m2, c), neg_magic),
                     nir_imm_float(&b, 0.25f), sum);

   /* Tile 3: fsub(+12582912.0f) form. */
   nir_def *m3 = nir_cmat_muladd_agx(&b, a1, b1, magic,
                                     .src_type = nir_type_int8,
                                     .src_type2 = nir_type_int8,
                                     .saturate = 2);
   nir_def *pos_magic = nir_imm_int(&b, kMagicPos);
   for (unsigned c = 0; c < 8; ++c)
      sum = nir_ffma(&b, nir_fsub(&b, nir_channel(&b, m3, c), pos_magic),
                     nir_imm_float(&b, 0.125f), sum);

   nir_store_global(&b, sum, nir_iadd_imm(&b, ptr, 64), .align_mul = 4);
   nir_opt_copy_prop(b.shader);

   EXPECT_TRUE(agx_nir_opt_cmat_magic_bias(b.shader));
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "cmat-magic-bias-adjacent");

   EXPECT_TRUE(is_zero_vec8(nir_def_as_intrinsic(m0)->src[2].ssa));
   EXPECT_TRUE(is_zero_vec8(nir_def_as_intrinsic(m1)->src[2].ssa));
   EXPECT_EQ(nir_def_as_intrinsic(m2)->src[2].ssa, m1);
   EXPECT_TRUE(is_zero_vec8(nir_def_as_intrinsic(m3)->src[2].ssa));
   EXPECT_EQ(count_op(b.shader, nir_op_fadd), 0u);
   EXPECT_EQ(count_op(b.shader, nir_op_fsub), 0u);
   EXPECT_EQ(count_op(b.shader, nir_op_i2f32), 24u);

   ralloc_free(b.shader);
}

TEST(CmatMagicBias, EnforcesExactRangeBoundForS8AndU8Chains)
{
   struct Case {
      nir_alu_type ta;
      nir_alu_type tb;
      unsigned steps;
      bool expect_rewrite;
   } cases[] = {
      /* S8*S8: 16 * 128 * 128 = 262144 per step; 16 steps = 2^22 (exact). */
      {nir_type_int8, nir_type_int8, 16, true},
      {nir_type_int8, nir_type_int8, 17, false},
      /* U8*U8: 16 * 255 * 255 = 1040400 per step; 4 steps <= 2^22, 5 > 2^22. */
      {nir_type_uint8, nir_type_uint8, 4, true},
      {nir_type_uint8, nir_type_uint8, 5, false},
      /* S8*U8: neg = 16 * 128 * 255 = 522240 per step; 8 steps <= 2^22, 9 > 2^22. */
      {nir_type_int8, nir_type_uint8, 8, true},
      {nir_type_int8, nir_type_uint8, 9, false},
   };

   for (const auto &tc : cases) {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL,
                                                     "cmat-magic-bias-bounds");
      nir_def *ptr = nir_load_preamble(&b, 1, 64);
      nir_def *a = nir_load_global(&b, 2, 32, ptr, .align_mul = 4);
      nir_def *bm = nir_load_global(&b, 2, 32, nir_iadd_imm(&b, ptr, 8), .align_mul = 4);
      nir_def *acc = make_vec8_const(&b, kMagicPos);
      nir_def *first = nullptr;

      for (unsigned i = 0; i < tc.steps; ++i) {
         acc = nir_cmat_muladd_agx(&b, a, bm, acc,
                                   .src_type = tc.ta,
                                   .src_type2 = tc.tb);
         if (i == 0)
            first = acc;
      }

      nir_def *neg_magic = nir_imm_int(&b, kMagicNeg);
      nir_def *out = nir_fadd(&b, nir_channel(&b, acc, 0), neg_magic);
      nir_store_global(&b, out, nir_iadd_imm(&b, ptr, 64), .align_mul = 4);
      nir_opt_copy_prop(b.shader);

      EXPECT_EQ(agx_nir_opt_cmat_magic_bias(b.shader), tc.expect_rewrite)
         << "steps=" << tc.steps;
      nir_validate_shader(b.shader, "cmat-magic-bias-bounds");
      EXPECT_EQ(is_zero_vec8(nir_def_as_intrinsic(first)->src[2].ssa),
                tc.expect_rewrite);
      EXPECT_EQ(count_op(b.shader, nir_op_i2f32), tc.expect_rewrite ? 1u : 0u);
      ralloc_free(b.shader);
   }
}

TEST(CmatMagicBias, RejectsSaturatingFloatWrongConstantAndPartialUses)
{
   /* 1. Saturating integer accumulation must not be rewritten. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL,
                                                     "cmat-magic-bias-sat");
      nir_def *ptr = nir_load_preamble(&b, 1, 64);
      nir_def *a = nir_load_global(&b, 2, 32, ptr, .align_mul = 4);
      nir_def *bm = nir_load_global(&b, 2, 32, nir_iadd_imm(&b, ptr, 8), .align_mul = 4);
      nir_def *m = nir_cmat_muladd_agx(&b, a, bm, make_vec8_const(&b, kMagicPos),
                                       .src_type = nir_type_int8,
                                       .src_type2 = nir_type_int8,
                                       .saturate = 1);
      nir_def *out = nir_fadd(&b, nir_channel(&b, m, 0), nir_imm_int(&b, kMagicNeg));
      nir_store_global(&b, out, nir_iadd_imm(&b, ptr, 64), .align_mul = 4);
      nir_opt_copy_prop(b.shader);

      EXPECT_FALSE(agx_nir_opt_cmat_magic_bias(b.shader));
      ralloc_free(b.shader);
   }

   /* 2. Floating-point matmad inputs must not be rewritten. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL,
                                                     "cmat-magic-bias-f16");
      nir_def *ptr = nir_load_preamble(&b, 1, 64);
      nir_def *a = nir_load_global(&b, 8, 16, ptr, .align_mul = 4);
      nir_def *bm = nir_load_global(&b, 8, 16, nir_iadd_imm(&b, ptr, 16), .align_mul = 4);
      nir_def *m = nir_cmat_muladd_agx(&b, a, bm, make_vec8_const(&b, kMagicPos),
                                       .src_type = nir_type_float16,
                                       .src_type2 = nir_type_float16);
      nir_def *out = nir_fadd(&b, nir_channel(&b, m, 0), nir_imm_int(&b, kMagicNeg));
      nir_store_global(&b, out, nir_iadd_imm(&b, ptr, 64), .align_mul = 4);
      nir_opt_copy_prop(b.shader);

      EXPECT_FALSE(agx_nir_opt_cmat_magic_bias(b.shader));
      ralloc_free(b.shader);
   }

   /* 3. Non-magic bias constant or mixed consumer (one raw int32 use) must not
    *    be rewritten. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL,
                                                     "cmat-magic-bias-mixed");
      nir_def *ptr = nir_load_preamble(&b, 1, 64);
      nir_def *a = nir_load_global(&b, 2, 32, ptr, .align_mul = 4);
      nir_def *bm = nir_load_global(&b, 2, 32, nir_iadd_imm(&b, ptr, 8), .align_mul = 4);
      nir_def *m = nir_cmat_muladd_agx(&b, a, bm, make_vec8_const(&b, kMagicPos),
                                       .src_type = nir_type_int8,
                                       .src_type2 = nir_type_int8);
      nir_def *f0 = nir_fadd(&b, nir_channel(&b, m, 0), nir_imm_int(&b, kMagicNeg));
      nir_def *raw1 = nir_iadd_imm(&b, nir_channel(&b, m, 1), 1);
      nir_store_global(&b, f0, nir_iadd_imm(&b, ptr, 64), .align_mul = 4);
      nir_store_global(&b, raw1, nir_iadd_imm(&b, ptr, 68), .align_mul = 4);
      nir_opt_copy_prop(b.shader);

      EXPECT_FALSE(agx_nir_opt_cmat_magic_bias(b.shader));
      ralloc_free(b.shader);
   }

   /* 4. Reversed fsub (+magic - acc) is not an unbias subtraction. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL,
                                                     "cmat-magic-bias-rev-fsub");
      nir_def *ptr = nir_load_preamble(&b, 1, 64);
      nir_def *a = nir_load_global(&b, 2, 32, ptr, .align_mul = 4);
      nir_def *bm = nir_load_global(&b, 2, 32, nir_iadd_imm(&b, ptr, 8), .align_mul = 4);
      nir_def *m = nir_cmat_muladd_agx(&b, a, bm, make_vec8_const(&b, kMagicPos),
                                       .src_type = nir_type_int8,
                                       .src_type2 = nir_type_int8);
      nir_def *out = nir_fsub(&b, nir_imm_int(&b, kMagicPos), nir_channel(&b, m, 0));
      nir_store_global(&b, out, nir_iadd_imm(&b, ptr, 64), .align_mul = 4);
      nir_opt_copy_prop(b.shader);

      EXPECT_FALSE(agx_nir_opt_cmat_magic_bias(b.shader));
      ralloc_free(b.shader);
   }
}

TEST(CmatMagicBias, EndToEndMatchesZeroAccumI2F32BinaryOnM5AndM6)
{
   const enum agx_chip chips[] = {AGX_CHIP_G17G, AGX_CHIP_G18G};
   for (enum agx_chip chip : chips) {
      auto build = [](bool use_magic) -> nir_shader * {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options,
            use_magic ? "cmat-magic-e2e" : "cmat-ref-e2e");
         b.shader->info.workgroup_size[0] = 32;
         b.shader->info.workgroup_size[1] = 1;
         b.shader->info.workgroup_size[2] = 1;
         b.shader->info.workgroup_size_variable = false;
         b.shader->info.io_lowered = true;

         nir_def *base = nir_load_preamble(&b, 1, 64);
         nir_def *tid = nir_load_local_invocation_index(&b);
         nir_def *ptr =
            nir_iadd(&b, base, nir_u2u64(&b, nir_ishl_imm(&b, tid, 6)));
         nir_def *a0 = nir_load_global(&b, 2, 32, ptr, .align_mul = 4);
         nir_def *b0 =
            nir_load_global(&b, 2, 32, nir_iadd_imm(&b, ptr, 8), .align_mul = 4);
         nir_def *a1 =
            nir_load_global(&b, 2, 32, nir_iadd_imm(&b, ptr, 16), .align_mul = 4);
         nir_def *b1 =
            nir_load_global(&b, 2, 32, nir_iadd_imm(&b, ptr, 24), .align_mul = 4);

         nir_def *init =
            use_magic ? make_vec8_const(&b, kMagicPos) : nir_imm_zero(&b, 8, 32);
         nir_def *m0 = nir_cmat_muladd_agx(&b, a0, b0, init,
                                           .src_type = nir_type_int8,
                                           .src_type2 = nir_type_int8,
                                           .saturate = 2);
         nir_def *m1 = nir_cmat_muladd_agx(&b, a1, b1, m0,
                                           .src_type = nir_type_int8,
                                           .src_type2 = nir_type_int8,
                                           .saturate = 2);

         nir_def *neg_magic = nir_imm_int(&b, kMagicNeg);
         nir_def *scale = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, ptr, 32),
                                          .align_mul = 4);
         nir_def *sum = nir_imm_float(&b, 0.0f);
         for (unsigned c = 0; c < 8; ++c) {
            nir_def *lane = nir_channel(&b, m1, c);
            nir_def *f = use_magic ? nir_fadd(&b, lane, neg_magic)
                                   : nir_i2f32(&b, lane);
            sum = nir_ffma(&b, f, scale, sum);
         }
         nir_store_global(&b, sum, nir_iadd_imm(&b, ptr, 40), .align_mul = 4);
         return b.shader;
      };

      struct agx_shader_key key = {};
      key.dev.chip = chip;
      key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
      key.dev.emit_agx3d = agx_chip_is_agx3d(chip);
      key.no_preamble = true;

      nir_shader *s_magic = build(true);
      nir_shader *s_ref = build(false);
      struct agx_shader_part out_magic = {};
      struct agx_shader_part out_ref = {};
      ASSERT_TRUE(agx_compile_shader_nir(s_magic, &key, &out_magic));
      ASSERT_TRUE(agx_compile_shader_nir(s_ref, &key, &out_ref));

      EXPECT_EQ(out_magic.info.stats.instrs, out_ref.info.stats.instrs);
      ASSERT_EQ(out_magic.info.binary_size, out_ref.info.binary_size);
      EXPECT_EQ(memcmp(out_magic.binary, out_ref.binary,
                       out_magic.info.binary_size), 0);

      free(out_magic.binary);
      free(out_ref.binary);
      ralloc_free(s_magic);
      ralloc_free(s_ref);
   }
}
