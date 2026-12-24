/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * The rules of agx_nir_fuse_algebraic_late() for percentage-closer shadow
 * filters: (x + 1) * y, and comparisons of 1 - x.
 */

#include <cmath>
#include <functional>
#include <gtest/gtest.h>
#include <vector>
#include "agx_test.h"
#include "compiler/nir/nir_builder.h"
extern "C" {
#include "agx_compiler.h"
#include "agx_nir.h"
}

namespace {

/* Returns the value to store, from the inputs. */
using Body = std::function<nir_def *(nir_builder *, nir_def *const *)>;

class ShadowFilterFusion : public testing::Test {
 protected:
   ~ShadowFilterFusion()
   {
      for (nir_shader *s : shaders)
         ralloc_free(s);
   }

   nir_shader *build(unsigned nr_inputs, const Body &body,
                     unsigned fp_math_ctrl = nir_fp_fast_math)
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "shadow-filter");
      nir_def *in[8];
      for (unsigned i = 0; i < nr_inputs; ++i)
         in[i] = nir_load_preamble(&b, 1, 32, .base = static_cast<int>(i * 2));
      b.fp_math_ctrl = fp_math_ctrl;
      nir_def *res = body(&b, in);
      b.fp_math_ctrl = nir_fp_fast_math;
      nir_store_global(&b, res, nir_load_preamble(&b, 1, 64, .base = 32),
                       .align_mul = 4);
      nir_validate_shader(b.shader, "setup");
      shaders.push_back(b.shader);
      return b.shader;
   }

   /* As the loop in agx_optimize_nir() does it. */
   static bool optimize(nir_shader *s)
   {
      bool any = false, progress;
      unsigned rounds = 0;
      do {
         progress = false;
         NIR_PASS(progress, s, agx_nir_fuse_algebraic_late);
         if (progress) {
            any = true;
            NIR_PASS(_, s, nir_opt_constant_folding);
            NIR_PASS(_, s, nir_opt_dce);
            NIR_PASS(_, s, nir_opt_cse);
         }
      } while (progress && ++rounds < 32);
      EXPECT_LT(rounds, 32u) << "the rules undo each other";
      return any;
   }

   static unsigned count(nir_shader *s, nir_op op)
   {
      unsigned n = 0;
      nir_foreach_function_impl(impl, s) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               n += instr->type == nir_instr_type_alu &&
                    nir_instr_as_alu(instr)->op == op;
            }
         }
      }
      return n;
   }

   /* The stored value for these inputs, by constant folding a copy. */
   static float eval(const nir_shader *src, const std::vector<float> &inputs)
   {
      nir_shader *s = nir_shader_clone(NULL, src);
      nir_function_impl *impl = nir_shader_get_entrypoint(s);
      nir_builder b = nir_builder_create(impl);
      nir_intrinsic_instr *store = NULL;
      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_store_global)
               store = intr;
            if (intr->intrinsic != nir_intrinsic_load_preamble ||
                intr->def.bit_size != 32)
               continue;
            b.cursor = nir_before_instr(instr);
            nir_def_rewrite_uses(
               &intr->def,
               nir_imm_float(&b, inputs[nir_intrinsic_base(intr) / 2]));
         }
      }
      bool progress;
      do {
         progress = false;
         NIR_PASS(progress, s, nir_opt_constant_folding);
      } while (progress);
      EXPECT_TRUE(store && nir_src_is_const(store->src[0]));
      const float v = store && nir_src_is_const(store->src[0])
                         ? nir_src_as_float(store->src[0])
                         : NAN;
      ralloc_free(s);
      return v;
   }

   std::vector<nir_shader *> shaders;
};

nir_def *
one_minus(nir_builder *b, nir_def *x)
{
   return nir_fadd(b, nir_imm_float(b, 1.0f), nir_fneg(b, x));
}

TEST_F(ShadowFilterFusion, OnePlusTimes)
{
   const Body bodies[] = {
      [](nir_builder *b, nir_def *const *in) {
         return nir_fmul(b, nir_fadd(b, in[0], nir_imm_float(b, 1.0f)), in[1]);
      },
      [](nir_builder *b, nir_def *const *in) {
         return nir_fmul(b, nir_fadd(b, in[0], nir_imm_float(b, -1.0f)), in[1]);
      },
      [](nir_builder *b, nir_def *const *in) {
         return nir_fmul(b, one_minus(b, in[0]), in[1]);
      },
   };
   for (const Body &body : bodies) {
      nir_shader *ref = build(2, body), *s = build(2, body);
      EXPECT_TRUE(optimize(s));
      EXPECT_EQ(count(s, nir_op_ffma), 1u);
      EXPECT_EQ(count(s, nir_op_fmul) + count(s, nir_op_fadd), 0u);
      for (float x : {0.0f, 3.0f, 1023.0f, -2.5f})
         for (float y : {0.0009765625f, 0.5f, -4.0f})
            EXPECT_EQ(eval(s, {x, y}), eval(ref, {x, y})) << x << " " << y;

      for (unsigned ctrl : {unsigned(nir_fp_exact),
                            unsigned(nir_fp_preserve_signed_zero),
                            unsigned(nir_fp_preserve_inf),
                            unsigned(nir_fp_preserve_nan)})
         EXPECT_FALSE(optimize(build(2, body, ctrl))) << ctrl;
   }
}

TEST_F(ShadowFilterFusion, OnePlusTimesKeepsSharedSum)
{
   EXPECT_FALSE(optimize(build(3, [](nir_builder *b, nir_def *const *in) {
      nir_def *sum = nir_fadd(b, in[0], nir_imm_float(b, 1.0f));
      return nir_fmax(b, nir_fmul(b, sum, in[1]), nir_fmul(b, sum, in[2]));
   })));
}

/* Four texels against the corners of a receiver plane: base + i*u + j*v. */
nir_def *
gather_compare(nir_builder *b, nir_def *const *in, bool less, bool swap)
{
   nir_def *sum = nir_imm_float(b, 0.0f);
   for (unsigned i = 0; i < 4; ++i) {
      nir_def *row = nir_ffma(b, i & 2 ? nir_fneg(b, in[5]) : in[5], in[6],
                              in[4]);
      nir_def *ref = nir_ffma(b, i & 1 ? nir_fneg(b, in[6]) : in[6], in[7],
                              row);
      nir_def *texel = one_minus(b, in[i]);
      nir_def *x = swap ? ref : texel, *y = swap ? texel : ref;
      nir_def *lit = less ? nir_flt(b, x, y) : nir_fge(b, x, y);
      sum = nir_fadd(b, sum,
                     nir_bcsel(b, lit, nir_imm_float(b, (float)(1 << i)),
                               nir_imm_float(b, 0.0f)));
   }
   return sum;
}

TEST_F(ShadowFilterFusion, OneMinusTexelMovesToTheReference)
{
   for (bool less : {false, true}) {
      for (bool swap : {false, true}) {
         const Body body = [=](nir_builder *b, nir_def *const *in) {
            return gather_compare(b, in, less, swap);
         };
         nir_shader *ref = build(8, body), *s = build(8, body);
         NIR_PASS(_, ref, nir_opt_constant_folding);
         NIR_PASS(_, ref, nir_opt_cse);
         NIR_PASS(_, s, nir_opt_constant_folding);
         NIR_PASS(_, s, nir_opt_cse);
         const unsigned adds = count(ref, nir_op_fadd);
         const unsigned ffmas = count(ref, nir_op_ffma);
         EXPECT_TRUE(optimize(s));

         /* Four subtractions became the one of the base. */
         EXPECT_EQ(count(s, nir_op_fadd), adds - 3);
         EXPECT_EQ(count(s, nir_op_ffma), ffmas);

         /* Dyadic inputs, so nothing rounds: equality is tested too. */
         for (unsigned n = 0; n < 256; ++n) {
            std::vector<float> in;
            for (unsigned i = 0; i < 4; ++i)
               in.push_back((float)((n >> (2 * i)) & 3) * 0.25f);
            for (float base : {0.25f, 0.5f, 0.75f}) {
               std::vector<float> v = in;
               v.insert(v.end(), {base, 0.5f, 0.5f, 0.25f});
               EXPECT_EQ(eval(s, v), eval(ref, v)) << n << " " << base;
            }
         }
         for (float special : {INFINITY, -INFINITY, NAN}) {
            for (unsigned i = 0; i < 5; ++i) {
               std::vector<float> v = {0.25f, 0.5f, 0.75f, 1.0f,
                                       0.5f,  0.5f, 0.5f,  0.25f};
               v[i] = special;
               EXPECT_EQ(eval(s, v), eval(ref, v)) << i << " " << special;
            }
         }

         EXPECT_FALSE(optimize(build(8, body, nir_fp_exact)));
      }
   }
}

} /* namespace */
