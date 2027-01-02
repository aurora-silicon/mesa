/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <gtest/gtest.h>
#include "compiler/nir/nir_builder.h"

extern "C" {
#include "agx_compile.h"
#include "agx_nir.h"
}

namespace {

enum class Case {
   Compact,
   CompactFlt,
   MaxLayers8,
   Fp16Weights,
   TooManyLayers,
   ImplicitLod,
   InLoopDerivative,
   Subgroup,
   CounterEscapes,
   WeightEscapes,
   HeadAccEscapes,
   UpdateOnSkip,
   DynamicTexture,
   Dense,
   WrongStride,
   SideEffect,
   SecondLoop,
   NestedLoop,
};

static nir_def *
select_tree(nir_builder *b, nir_def *iv, nir_def *const *weights, unsigned lo,
            unsigned hi)
{
   if (lo + 1 == hi)
      return weights[lo];

   unsigned mid = lo + (hi - lo) / 2;
   nir_def *left = select_tree(b, iv, weights, lo, mid);
   nir_def *right = select_tree(b, iv, weights, mid, hi);
   return nir_bcsel(b, nir_ilt_imm(b, iv, mid), left, right);
}

static bool
run(Case mode)
{
   nir_builder b =
      nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &agx_nir_options,
                                     "sparse texture loop");
   b.shader->info.io_lowered = true;
   nir_def *xy = nir_channels(&b, nir_load_frag_coord(&b), 3);
   nir_def *x = nir_channel(&b, xy, 0);
   nir_def *addr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *one = nir_imm_int(&b, 1);
   const unsigned n = mode == Case::MaxLayers8 ? 8 :
                      mode == Case::TooManyLayers ? 9 : 4;
   nir_def *limit = nir_imm_int(&b, n);
   const bool fp16 = mode == Case::Fp16Weights;
   nir_def *wzero = fp16 ? nir_imm_float16(&b, 0.0f) : zero;
   nir_def *weights[9];
   for (unsigned i = 0; i < n; ++i) {
      nir_def *v = nir_fadd_imm(&b, x, i + 1.0f);
      nir_def *active = nir_flt(&b, x, nir_imm_float(&b, i + 2.0f));
      if (fp16)
         v = nir_f2f16(&b, v);
      weights[i] = mode == Case::Dense ? v : nir_bcsel(&b, active, v, wzero);
   }

   nir_loop *loop = nir_push_loop(&b);
   nir_block *pre = nir_loop_predecessor_block(loop);
   nir_block *head = nir_loop_first_block(loop);
   nir_phi_instr *iv = nir_phi_instr_create(b.shader);
   nir_phi_instr *acc = nir_phi_instr_create(b.shader);
   for (auto phi : {iv, acc}) {
      nir_def_init(&phi->instr, &phi->def, 1, 32);
      nir_phi_instr_add_src(phi, pre, zero);
   }

   nir_def *w = select_tree(&b, &iv->def, weights, 0, n);
   nir_def *cond = mode == Case::CompactFlt ? nir_flt(&b, wzero, w)
                                            : nir_inot(&b, nir_fge(&b, wzero, w));
   nir_push_if(&b, cond);
   nir_def *wf = fp16 ? nir_f2f32(&b, w) : w;
   nir_def *sum = &acc->def;
   for (unsigned i = 0; i < 3; ++i) {
      bool implicit = mode == Case::ImplicitLod && i == 0;
      bool dynamic = mode == Case::DynamicTexture && i == 0;
      nir_tex_instr *tex = nir_tex_instr_create(b.shader, implicit ? 1 : 3 + dynamic);
      tex->op = implicit ? nir_texop_tex : nir_texop_txd;
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex->coord_components = 2;
      tex->dest_type = nir_type_float32;
      tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, xy);
      if (!implicit) {
         tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_ddx, xy);
         tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_ddy, xy);
      }
      if (dynamic) {
         nir_def *index = nir_f2u32(&b, wf);
         tex->src[3] = nir_tex_src_for_ssa(nir_tex_src_texture_offset, index);
      }
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(&b, &tex->instr);
      sum = nir_ffma(&b, wf, nir_channel(&b, &tex->def, i), sum);
   }
   if (mode == Case::InLoopDerivative)
      sum = nir_ddx(&b, sum);
   if (mode == Case::Subgroup)
      sum = nir_read_first_invocation(&b, sum);
   if (mode == Case::SideEffect)
      nir_store_global(&b, sum, addr);
   if (mode == Case::NestedLoop) {
      nir_push_loop(&b);
      nir_jump(&b, nir_jump_break);
      nir_pop_loop(&b, NULL);
   }

   nir_pop_if(&b, NULL);
   nir_def *result =
      nir_if_phi(&b, sum, mode == Case::UpdateOnSkip ? zero : &acc->def);
   nir_def *next =
      nir_iadd(&b, &iv->def, mode == Case::WrongStride ? limit : one);
   nir_push_if(&b, nir_ige(&b, next, limit));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);
   nir_block *tail = nir_loop_last_block(loop);
   nir_phi_instr_add_src(iv, tail, next);
   nir_phi_instr_add_src(acc, tail, result);
   nir_instr_insert(nir_before_block(head), &iv->instr);
   nir_instr_insert(nir_before_block(head), &acc->instr);
   nir_pop_loop(&b, loop);
   if (mode == Case::SecondLoop) {
      nir_push_loop(&b);
      nir_jump(&b, nir_jump_break);
      nir_pop_loop(&b, NULL);
   }
   nir_store_global(&b, mode == Case::CounterEscapes ? next :
                        mode == Case::WeightEscapes ? wf :
                        mode == Case::HeadAccEscapes ? &acc->def : result, addr);

   nir_validate_shader(b.shader, "before sparse loop");
   nir_divergence_analysis(b.shader);
   bool changed = agx_nir_opt_sparse_loop(b.shader);
   if (changed) {
      nir_validate_shader(b.shader, "after sparse loop pre-dce");
      nir_opt_dce(b.shader);
      nir_divergence_analysis(b.shader);
      EXPECT_EQ(nir_def_as_alu(nir_phi_get_src_from_block(iv, tail)->src.ssa)->op,
                nir_op_iand);
      EXPECT_FALSE(agx_nir_opt_sparse_loop(b.shader));
   }
   nir_validate_shader(b.shader, "after sparse loop");
   ralloc_free(b.shader);
   return changed;
}

TEST(SparseLoop, GuardedSamples)
{
   glsl_type_singleton_init_or_ref();
   for (auto mode : {Case::Compact, Case::CompactFlt, Case::MaxLayers8,
                     Case::Fp16Weights}) {
      EXPECT_TRUE(run(mode)) << static_cast<int>(mode);
   }
   for (auto mode : {Case::TooManyLayers, Case::ImplicitLod,
                     Case::InLoopDerivative, Case::Subgroup,
                     Case::CounterEscapes, Case::WeightEscapes,
                     Case::HeadAccEscapes, Case::UpdateOnSkip,
                     Case::DynamicTexture, Case::Dense, Case::WrongStride,
                     Case::SideEffect, Case::SecondLoop, Case::NestedLoop}) {
      EXPECT_FALSE(run(mode)) << static_cast<int>(mode);
   }
   glsl_type_singleton_decref();
}

} // namespace
