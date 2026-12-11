/* SPDX-License-Identifier: MIT */

#include <gtest/gtest.h>
#include "compiler/nir/nir_builder.h"
extern "C" {
#include "agx_compiler.h"
#include "agx_nir.h"
}

static unsigned
count_divergent_alu(nir_shader *s, nir_op op)
{
   nir_divergence_analysis(s);
   unsigned n = 0;
   nir_foreach_function_impl(impl, s) {
      if (impl->function->is_preamble)
         continue;
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op == op && alu->def.divergent)
               n++;
         }
      }
   }
   return n;
}

static void
clean(nir_shader *s)
{
   nir_opt_constant_folding(s);
   nir_opt_copy_prop(s);
   nir_opt_cse(s);
   nir_opt_dce(s);
   nir_validate_shader(s, "uniform_affine_bcsel test");
}

TEST(UniformAffineBcsel, FoldsUniformSelectAndAbsorbsTrailingScale)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options, "affine");
   nir_def *x = nir_u2f32(&b, nir_channel(&b, nir_load_local_invocation_id(&b), 0));
   nir_def *u_flag = nir_load_preamble(&b, 1, 32, .base = 0);
   nir_def *u_bias = nir_load_preamble(&b, 1, 32, .base = 2);
   nir_def *u_scale = nir_load_preamble(&b, 1, 32, .base = 4);
   nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 8);

   nir_def *cond = nir_ine_imm(&b, u_flag, 0);
   nir_def *shifted = nir_fadd(&b, x, u_bias);
   nir_def *scaled_half = nir_fmul_imm(&b, shifted, 0.5f);
   nir_def *sel = nir_bcsel(&b, cond, x, scaled_half);
   nir_def *out = nir_fmul(&b, u_scale, sel);
   nir_store_global(&b, out, ptr, .align_mul = 4);

   EXPECT_TRUE(agx_nir_opt_uniform_affine_bcsel(b.shader));
   clean(b.shader);

   /* fadd + fmul(0.5) + bcsel + fmul(u_scale) collapse into one divergent ffma. */
   EXPECT_EQ(count_divergent_alu(b.shader, nir_op_bcsel), 0u);
   EXPECT_EQ(count_divergent_alu(b.shader, nir_op_fadd), 0u);
   EXPECT_EQ(count_divergent_alu(b.shader, nir_op_fmul), 0u);
   EXPECT_EQ(count_divergent_alu(b.shader, nir_op_ffma), 1u);
}

TEST(UniformAffineBcsel, CascadesNestedUniformSelects)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options, "nested");
   nir_def *x = nir_u2f32(&b, nir_channel(&b, nir_load_local_invocation_id(&b), 0));
   nir_def *u1 = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 0), 0);
   nir_def *u2 = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 2), 0);
   nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 4);

   nir_def *half_x = nir_fmul_imm(&b, x, 0.5f);
   nir_def *half_plus = nir_fadd_imm(&b, half_x, 0.5f);
   nir_def *inner = nir_bcsel(&b, u2, half_plus, half_x);
   nir_def *outer = nir_bcsel(&b, u1, x, inner);
   nir_store_global(&b, outer, ptr, .align_mul = 4);

   EXPECT_TRUE(agx_nir_opt_uniform_affine_bcsel(b.shader));
   clean(b.shader);

   EXPECT_EQ(count_divergent_alu(b.shader, nir_op_bcsel), 0u);
   EXPECT_EQ(count_divergent_alu(b.shader, nir_op_ffma), 1u);
}

TEST(UniformAffineBcsel, FactorsSharedBiasNegatedSteps)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options, "steps");
   nir_def *lid = nir_load_local_invocation_id(&b);
   nir_def *z = nir_u2f32(&b, nir_channel(&b, lid, 0));
   nir_def *dz = nir_u2f32(&b, nir_channel(&b, lid, 1));
   nir_def *bias = nir_load_preamble(&b, 1, 32, .base = 0);
   nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 4);

   nir_def *z1 = nir_fadd(&b, z, dz);
   nir_def *z2 = nir_ffma(&b, dz, nir_imm_float(&b, 2.0f), z);
   nir_def *d0 = nir_fadd(&b, bias, nir_fneg(&b, z));
   nir_def *d1 = nir_fadd(&b, bias, nir_fneg(&b, z1));
   nir_def *d2 = nir_fadd(&b, bias, nir_fneg(&b, z2));
   nir_store_global(&b, nir_vec3(&b, d0, d1, d2), ptr, .align_mul = 4);

   EXPECT_TRUE(agx_nir_opt_uniform_affine_bcsel(b.shader));
   clean(b.shader);

   /* d0 = bias - z, d1 = d0 - dz (2 fadds total instead of 4), d2 = ffma(-dz, 2, d0) */
   EXPECT_EQ(count_divergent_alu(b.shader, nir_op_fadd), 2u);
   EXPECT_EQ(count_divergent_alu(b.shader, nir_op_ffma), 1u);
}

TEST(UniformAffineBcsel, RejectsDivergentConditionAndExactOps)
{
   /* Divergent condition must not fold. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options, "divc");
      nir_def *lid = nir_load_local_invocation_id(&b);
      nir_def *x = nir_u2f32(&b, nir_channel(&b, lid, 0));
      nir_def *cond = nir_ine_imm(&b, nir_channel(&b, lid, 1), 0);
      nir_def *u_bias = nir_load_preamble(&b, 1, 32, .base = 0);
      nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 4);

      nir_def *sel = nir_bcsel(&b, cond, x, nir_fadd(&b, x, u_bias));
      nir_store_global(&b, sel, ptr, .align_mul = 4);

      EXPECT_FALSE(agx_nir_opt_uniform_affine_bcsel(b.shader));
   }

   /* Non-preamble-movable uniform (workgroup_id) must not fold into extra
    * main-shader ALU. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options, "wgid");
      nir_def *x = nir_u2f32(&b, nir_channel(&b, nir_load_local_invocation_id(&b), 0));
      nir_def *wg = nir_channel(&b, nir_load_workgroup_id(&b), 0);
      nir_def *cond = nir_ine_imm(&b, wg, 0);
      nir_def *u_bias = nir_u2f32(&b, wg);
      nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 4);

      nir_def *sel = nir_bcsel(&b, cond, x, nir_fadd(&b, x, u_bias));
      nir_store_global(&b, sel, ptr, .align_mul = 4);

      EXPECT_FALSE(agx_nir_opt_uniform_affine_bcsel(b.shader));
   }

   /* Exact / no-fast-math arithmetic must not fold. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options, "exact");
      nir_def *x = nir_u2f32(&b, nir_channel(&b, nir_load_local_invocation_id(&b), 0));
      nir_def *cond = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 0), 0);
      nir_def *u_bias = nir_load_preamble(&b, 1, 32, .base = 2);
      nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 4);

      b.fp_math_ctrl = nir_fp_exact;
      nir_def *shifted = nir_fadd(&b, x, u_bias);
      b.fp_math_ctrl = nir_fp_fast_math;
      nir_def *sel = nir_bcsel(&b, cond, x, shifted);
      nir_store_global(&b, sel, ptr, .align_mul = 4);

      EXPECT_FALSE(agx_nir_opt_uniform_affine_bcsel(b.shader));
   }
}
