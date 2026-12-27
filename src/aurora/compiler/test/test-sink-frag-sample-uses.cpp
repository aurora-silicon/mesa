/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <gtest/gtest.h>
#include "agx_test.h"

extern "C" {
#include "agx_compile.h"
#include "agx_nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/half_float.h"
}

namespace {

static nir_def *
emit_tex2d(nir_builder *b, nir_def *coord, unsigned bit_size, unsigned tex_idx)
{
   nir_tex_instr *tex = nir_tex_instr_create(b->shader, 2);
   tex->op = nir_texop_txl;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->dest_type = bit_size == 16 ? nir_type_float16 : nir_type_float32;
   tex->coord_components = 2;
   tex->texture_index = tex_idx;
   tex->sampler_index = 0;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
   tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float16(b, 0.0));
   nir_def_init(&tex->instr, &tex->def, 4, bit_size);
   nir_builder_instr_insert(b, &tex->instr);
   return &tex->def;
}

static unsigned
count_f2f16_in_block(nir_block *blk)
{
   unsigned n = 0;
   nir_foreach_instr(instr, blk) {
      if (instr->type != nir_instr_type_alu)
         continue;
      nir_op op = nir_instr_as_alu(instr)->op;
      if (op == nir_op_f2f16 || op == nir_op_f2f16_rtne ||
          op == nir_op_f2f16_rtz)
         n++;
   }
   return n;
}

static nir_alu_instr *
emit_f2f16_with_ctrl(nir_builder *b, nir_def *src32, unsigned fp_math_ctrl)
{
   nir_alu_instr *alu = nir_alu_instr_create(b->shader, nir_op_f2f16);
   alu->fp_math_ctrl = fp_math_ctrl;
   alu->src[0].src = nir_src_for_ssa(src32);
   nir_def_init(&alu->instr, &alu->def, 1, 16);
   nir_builder_instr_insert(b, &alu->instr);
   return alu;
}

static void
emit_frag_out(nir_builder *b, nir_def *out)
{
   nir_store_local_pixel_agx(b, out, nir_imm_intN_t(b, 0xff, 16),
                             nir_undef(b, 2, 16), .base = 0, .write_mask = 0xf,
                             .format = PIPE_FORMAT_R16_FLOAT);
}

} /* namespace */

/* Consecutive guarded FP16 textures with intervening blend ALU: the blend ALU
 * sinks to the merge block after the last texture `if` in producer-before-
 * consumer order, textures never move, sample-independent ALU stays put, and
 * the pass is idempotent. */
TEST(SinkFragSampleUses, ConsecutiveGuardedFP16TexturesSinkBlendAlu)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "guarded_fp16_chain");
   b.shader->info.io_lowered = true;

   nir_def *flags = nir_load_preamble(&b, 1, 32, .base = 0);
   nir_def *uv = nir_channels(&b, nir_load_frag_coord(&b), 0x3);
   nir_def *w = nir_imm_float16(&b, 0.5);
   nir_def *one = nir_imm_float16(&b, 1.0);

   nir_def *t[3], *p[3], *blend[3], *indep = nullptr;
   nir_def *acc = nir_imm_float16(&b, 0.25);

   for (unsigned i = 0; i < 3; ++i) {
      nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, flags, 1u << i), 0));
      t[i] = emit_tex2d(&b, uv, 16, i);
      nir_def *ch = nir_channel(&b, t[i], 0);
      nir_push_else(&b, NULL);
      nir_pop_if(&b, NULL);
      p[i] = nir_if_phi(&b, ch, one);
      blend[i] = nir_ffma(&b, p[i], w, acc);
      acc = blend[i];
      if (i == 0)
         indep = nir_iadd_imm(&b, flags, 7);
   }

   nir_def *out = nir_vec4(&b, acc, acc, acc, nir_u2f16(&b, indep));
   emit_frag_out(&b, out);
   nir_validate_shader(b.shader, "before");

   nir_block *b_t0 = nir_def_block(t[0]);
   nir_block *b_t1 = nir_def_block(t[1]);
   nir_block *b_t2 = nir_def_block(t[2]);
   nir_block *b_indep = nir_def_block(indep);
   nir_block *b_final = nir_def_block(blend[2]);
   ASSERT_NE(nir_def_block(blend[0]), b_final);
   ASSERT_NE(nir_def_block(blend[1]), b_final);

   EXPECT_TRUE(agx_nir_opt_sink_frag_sample_uses(b.shader));
   nir_validate_shader(b.shader, "after");

   /* Textures and sample-independent ALU never move. */
   EXPECT_EQ(nir_def_block(t[0]), b_t0);
   EXPECT_EQ(nir_def_block(t[1]), b_t1);
   EXPECT_EQ(nir_def_block(t[2]), b_t2);
   EXPECT_EQ(nir_def_block(indep), b_indep);

   /* Blend consumers sink to the final merge block in order. */
   EXPECT_EQ(nir_def_block(blend[0]), b_final);
   EXPECT_EQ(nir_def_block(blend[1]), b_final);
   EXPECT_EQ(nir_def_block(blend[2]), b_final);

   int pos0 = -1, pos1 = -1, pos2 = -1, idx = 0;
   nir_foreach_instr(instr, b_final) {
      if (instr == nir_def_instr(blend[0]))
         pos0 = idx;
      if (instr == nir_def_instr(blend[1]))
         pos1 = idx;
      if (instr == nir_def_instr(blend[2]))
         pos2 = idx;
      idx++;
   }
   EXPECT_GE(pos0, 0);
   EXPECT_LT(pos0, pos1);
   EXPECT_LT(pos1, pos2);

   /* Idempotent on second run. */
   EXPECT_FALSE(agx_nir_opt_sink_frag_sample_uses(b.shader));

   ralloc_free(b.shader);
}

/* Nested-if recursion: a guarded texture chain inside an outer `if` arm also
 * sinks its intervening blend ALU. */
TEST(SinkFragSampleUses, NestedIfChainSinksInsideThenArm)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "nested_guarded_chain");
   b.shader->info.io_lowered = true;

   nir_def *flags = nir_load_preamble(&b, 1, 32, .base = 0);
   nir_def *uv = nir_channels(&b, nir_load_frag_coord(&b), 0x3);
   nir_def *zero = nir_imm_float16(&b, 0.0);
   nir_def *half = nir_imm_float16(&b, 0.5);
   nir_def *one = nir_imm_float16(&b, 1.0);

   nir_def *blend0 = nullptr;
   nir_def *blend1 = nullptr;

   nir_push_if(&b, nir_ine_imm(&b, flags, 0));
   {
      nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, flags, 1), 0));
      nir_def *t0 = emit_tex2d(&b, uv, 16, 0);
      nir_def *c0 = nir_channel(&b, t0, 0);
      nir_push_else(&b, NULL);
      nir_pop_if(&b, NULL);
      nir_def *p0 = nir_if_phi(&b, c0, half);
      blend0 = nir_fmul_imm(&b, p0, 2.0);

      nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, flags, 2), 0));
      nir_def *t1 = emit_tex2d(&b, uv, 16, 1);
      nir_def *c1 = nir_channel(&b, t1, 0);
      nir_push_else(&b, NULL);
      nir_pop_if(&b, NULL);
      nir_def *p1 = nir_if_phi(&b, c1, one);
      blend1 = nir_fadd(&b, blend0, p1);
   }
   nir_push_else(&b, NULL);
   nir_pop_if(&b, NULL);
   nir_def *res = nir_if_phi(&b, blend1, zero);

   emit_frag_out(&b, nir_vec4(&b, res, res, res, res));
   nir_validate_shader(b.shader, "before");

   nir_block *b_blend1 = nir_def_block(blend1);
   ASSERT_NE(nir_def_block(blend0), b_blend1);

   EXPECT_TRUE(agx_nir_opt_sink_frag_sample_uses(b.shader));
   nir_validate_shader(b.shader, "after");
   EXPECT_EQ(nir_def_block(blend0), b_blend1);

   ralloc_free(b.shader);
}

/* Under DenormPreserve 16, guarded 32-bit texture samples end with `f2f16`
 * feeding a merge phi whose fallback is a lossless FP16 constant (+0.0, -0.0,
 * or normal finite) or undef. The pass pulls `f2f16` out of the `then` arm
 * (preserving fp_math_ctrl) and sinks both `f2f16` and downstream blend ALU
 * past subsequent guarded texture `if`s. */
TEST(SinkFragSampleUses, DenormPreserveF2f16PhiSinking)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "f2f16_phi_sink");
   b.shader->info.io_lowered = true;
   b.shader->info.float_controls_execution_mode =
      FLOAT_CONTROLS_DENORM_PRESERVE_FP16;

   nir_def *flags = nir_load_preamble(&b, 1, 32, .base = 0);
   nir_def *uv = nir_channels(&b, nir_load_frag_coord(&b), 0x3);

   const unsigned ctrl = nir_fp_exact | nir_fp_preserve_inf;
   const uint16_t fallbacks[3] = {
      _mesa_float_to_half(1.0f),
      0x8000u, /* -0.0h: exact roundtrip */
      _mesa_float_to_half(0.5f),
   };

   nir_block *then_blks[3];
   nir_def *blends[3];
   nir_def *acc = nir_imm_float16(&b, 0.0);

   for (unsigned i = 0; i < 3; ++i) {
      nir_def *fb =
         (i == 2) ? nir_undef(&b, 1, 16) : nir_imm_intN_t(&b, fallbacks[i], 16);
      nir_if *nif =
         nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, flags, 1u << i), 0));
      then_blks[i] = nir_if_first_then_block(nif);
      nir_def *t = emit_tex2d(&b, uv, 32, i);
      nir_alu_instr *conv =
         emit_f2f16_with_ctrl(&b, nir_channel(&b, t, 0), ctrl);
      nir_push_else(&b, nif);
      nir_pop_if(&b, nif);

      nir_def *p = nir_if_phi(&b, &conv->def, fb);
      blends[i] = nir_fadd(&b, acc, p);
      acc = blends[i];
   }

   emit_frag_out(&b, nir_vec4(&b, acc, acc, acc, acc));
   nir_validate_shader(b.shader, "before");

   nir_block *final_merge = nir_def_block(blends[2]);
   EXPECT_EQ(count_f2f16_in_block(then_blks[0]), 1u);
   EXPECT_EQ(count_f2f16_in_block(then_blks[1]), 1u);

   EXPECT_TRUE(agx_nir_opt_sink_frag_sample_uses(b.shader));
   nir_validate_shader(b.shader, "after");

   /* First two `then` arms no longer stall on f2f16 before exiting. */
   EXPECT_EQ(count_f2f16_in_block(then_blks[0]), 0u);
   EXPECT_EQ(count_f2f16_in_block(then_blks[1]), 0u);

   /* Both pulled f2f16s and intervening blend ALU sunk to final_merge, with
    * fp_math_ctrl preserved on every pulled f2f16. */
   EXPECT_EQ(nir_def_block(blends[0]), final_merge);
   EXPECT_EQ(nir_def_block(blends[1]), final_merge);
   unsigned preserved_f2f16 = 0;
   nir_foreach_instr(instr, final_merge) {
      if (instr->type != nir_instr_type_alu)
         continue;
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      if (alu->op == nir_op_f2f16) {
         EXPECT_EQ(alu->fp_math_ctrl, ctrl);
         preserved_f2f16++;
      }
   }
   EXPECT_EQ(preserved_f2f16, 2u);

   ralloc_free(b.shader);
}

/* Negative controls for f2f16 phi sinking: subnormal, Inf, and NaN FP16
 * fallback constants must NOT be widened/roundtripped, and textures that
 * already have another intra-`then` consumer must keep their `f2f16` in place. */
TEST(SinkFragSampleUses, RejectsNonRoundtripF16FallbackAndIntraThenConsumers)
{
   const uint16_t unsafe_consts[] = {
      0x0001u, /* FP16 subnormal */
      0x7c00u, /* +Inf */
      0x7e00u, /* qNaN */
   };

   for (uint16_t bad_h : unsafe_consts) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "unsafe_f16_fb");
      b.shader->info.io_lowered = true;
      b.shader->info.float_controls_execution_mode =
         FLOAT_CONTROLS_DENORM_PRESERVE_FP16;

      nir_def *flags = nir_load_preamble(&b, 1, 32, .base = 0);
      nir_def *uv = nir_channels(&b, nir_load_frag_coord(&b), 0x3);
      nir_def *bad_imm = nir_imm_intN_t(&b, bad_h, 16);
      nir_def *one = nir_imm_float16(&b, 1.0);

      nir_if *if0 = nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, flags, 1), 0));
      nir_block *then0 = nir_if_first_then_block(if0);
      nir_def *t0 = emit_tex2d(&b, uv, 32, 0);
      nir_alu_instr *c0 = emit_f2f16_with_ctrl(&b, nir_channel(&b, t0, 0), 0);
      nir_push_else(&b, if0);
      nir_pop_if(&b, if0);
      nir_def *p0 = nir_if_phi(&b, &c0->def, bad_imm);

      nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, flags, 2), 0));
      nir_def *t1 = emit_tex2d(&b, uv, 32, 1);
      nir_alu_instr *c1 = emit_f2f16_with_ctrl(&b, nir_channel(&b, t1, 0), 0);
      nir_push_else(&b, NULL);
      nir_pop_if(&b, NULL);
      nir_def *p1 = nir_if_phi(&b, &c1->def, one);

      nir_def *res = nir_fadd(&b, p0, p1);
      emit_frag_out(&b, nir_vec4(&b, res, res, res, res));

      (void)agx_nir_opt_sink_frag_sample_uses(b.shader);
      nir_validate_shader(b.shader, "after unsafe_h");
      EXPECT_EQ(count_f2f16_in_block(then0), 1u) << "bad_h=0x" << std::hex << bad_h;

      ralloc_free(b.shader);
   }

   /* Extra intra-then consumer of the texture prevents f2f16 hoisting. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "extra_then_use");
      b.shader->info.io_lowered = true;
      b.shader->info.float_controls_execution_mode =
         FLOAT_CONTROLS_DENORM_PRESERVE_FP16;

      nir_def *flags = nir_load_preamble(&b, 1, 32, .base = 0);
      nir_def *uv = nir_channels(&b, nir_load_frag_coord(&b), 0x3);
      nir_def *one = nir_imm_float16(&b, 1.0);
      nir_def *zero32 = nir_imm_float(&b, 0.0);

      nir_if *if0 = nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, flags, 1), 0));
      nir_block *then0 = nir_if_first_then_block(if0);
      nir_def *t0 = emit_tex2d(&b, uv, 32, 0);
      nir_alu_instr *c0 = emit_f2f16_with_ctrl(&b, nir_channel(&b, t0, 0), 0);
      nir_def *extra = nir_fadd_imm(&b, nir_channel(&b, t0, 1), 1.0);
      nir_push_else(&b, if0);
      nir_pop_if(&b, if0);
      nir_def *p0 = nir_if_phi(&b, &c0->def, one);
      nir_def *p0_e = nir_if_phi(&b, extra, zero32);

      nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, flags, 2), 0));
      nir_def *t1 = emit_tex2d(&b, uv, 32, 1);
      nir_alu_instr *c1 = emit_f2f16_with_ctrl(&b, nir_channel(&b, t1, 0), 0);
      nir_push_else(&b, NULL);
      nir_pop_if(&b, NULL);
      nir_def *p1 = nir_if_phi(&b, &c1->def, one);

      nir_def *res = nir_fadd(&b, nir_fadd(&b, p0, p1), nir_f2f16(&b, p0_e));
      emit_frag_out(&b, nir_vec4(&b, res, res, res, res));

      (void)agx_nir_opt_sink_frag_sample_uses(b.shader);
      nir_validate_shader(b.shader, "after extra_then_use");
      EXPECT_EQ(count_f2f16_in_block(then0), 1u);

      ralloc_free(b.shader);
   }
}

/* A `demote_if` BEFORE the first texture `if` does NOT stop the window from
 * overlapping subsequent texture `if`s, while a `demote_if` BETWEEN two
 * texture `if`s splits the window so consumers do not cross it. */
TEST(SinkFragSampleUses, SideEffectDemoteSplitsWindow)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "demote_window_split");
   b.shader->info.io_lowered = true;

   nir_def *flags = nir_load_preamble(&b, 1, 32, .base = 0);
   nir_def *uv = nir_channels(&b, nir_load_frag_coord(&b), 0x3);
   nir_def *one = nir_imm_float16(&b, 1.0);

   /* Preceding demote_if in block 0 (before first tex if). */
   nir_demote_if(&b, nir_ieq_imm(&b, flags, 0));

   /* Window A: two guarded textures that SHOULD overlap. */
   nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, flags, 1), 0));
   nir_def *t0 = emit_tex2d(&b, uv, 16, 0);
   nir_def *c0 = nir_channel(&b, t0, 0);
   nir_push_else(&b, NULL);
   nir_pop_if(&b, NULL);
   nir_def *p0 = nir_if_phi(&b, c0, one);
   nir_def *alu0 = nir_fmul_imm(&b, p0, 2.0);

   nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, flags, 2), 0));
   nir_def *t1 = emit_tex2d(&b, uv, 16, 1);
   nir_def *c1 = nir_channel(&b, t1, 0);
   nir_push_else(&b, NULL);
   nir_pop_if(&b, NULL);
   nir_def *p1 = nir_if_phi(&b, c1, one);
   nir_def *alu1 = nir_fadd(&b, alu0, p1);

   /* Mid-window demote_if splits the window here. */
   nir_demote_if(&b, nir_flt_imm(&b, alu1, 0.0));

   nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, flags, 4), 0));
   nir_def *t2 = emit_tex2d(&b, uv, 16, 2);
   nir_def *c2 = nir_channel(&b, t2, 0);
   nir_push_else(&b, NULL);
   nir_pop_if(&b, NULL);
   nir_def *p2 = nir_if_phi(&b, c2, one);
   nir_def *alu2 = nir_fadd(&b, alu1, p2);

   emit_frag_out(&b, nir_vec4(&b, alu2, alu2, alu2, alu2));
   nir_validate_shader(b.shader, "before");

   nir_block *b_alu1 = nir_def_block(alu1);
   nir_block *b_alu2 = nir_def_block(alu2);
   ASSERT_NE(nir_def_block(alu0), b_alu1);

   EXPECT_TRUE(agx_nir_opt_sink_frag_sample_uses(b.shader));
   nir_validate_shader(b.shader, "after");

   /* alu0 sinks across if1 into b_alu1 (before the mid-window demote_if),
    * while alu1 stays in b_alu1 and does NOT cross demote_if into b_alu2. */
   EXPECT_EQ(nir_def_block(alu0), b_alu1);
   EXPECT_EQ(nir_def_block(alu1), b_alu1);
   EXPECT_NE(nir_def_block(alu1), b_alu2);

   ralloc_free(b.shader);
}

/* Pressure ceiling negative control: when live register pressure across the
 * window already exceeds the 120-half ceiling, sinking refuses to increase
 * pressure further. */
TEST(SinkFragSampleUses, PressureCeilingBoundsSinking)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "high_pressure_no_sink");
   b.shader->info.io_lowered = true;

   nir_def *flags = nir_load_preamble(&b, 1, 32, .base = 0);
   nir_def *uv = nir_channels(&b, nir_load_frag_coord(&b), 0x3);
   nir_def *one = nir_imm_float16(&b, 1.0);

   /* Keep 64 independent 32-bit GPR values (128 halves > 120 ceiling) live
    * across the entire texture window. */
   nir_def *live[64];
   for (unsigned i = 0; i < 64; ++i)
      live[i] = nir_fadd_imm(&b, nir_channel(&b, uv, 0), (double)(i + 1));

   nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, flags, 1), 0));
   nir_def *t0 = emit_tex2d(&b, uv, 16, 0);
   nir_def *c0 = nir_channel(&b, t0, 0);
   nir_def *c1 = nir_channel(&b, t0, 1);
   nir_def *c2 = nir_channel(&b, t0, 2);
   nir_push_else(&b, NULL);
   nir_pop_if(&b, NULL);
   nir_def *p0 = nir_if_phi(&b, c0, one);
   nir_def *p1 = nir_if_phi(&b, c1, one);
   nir_def *p2 = nir_if_phi(&b, c2, one);
   /* Compresses 3 half sources into 1 half output: sinking would add +2 net
    * halves across if1 while block_live is already > 120. */
   nir_def *sum0 = nir_fadd(&b, nir_fadd(&b, p0, p1), p2);
   nir_block *orig_sum0_blk = nir_def_block(sum0);

   nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, flags, 2), 0));
   nir_def *t1 = emit_tex2d(&b, uv, 16, 1);
   nir_def *d0 = nir_channel(&b, t1, 0);
   nir_push_else(&b, NULL);
   nir_pop_if(&b, NULL);
   nir_def *q0 = nir_if_phi(&b, d0, one);

   nir_def *live_sum = nir_imm_float(&b, 0.0);
   for (unsigned i = 0; i < 64; ++i)
      live_sum = nir_fadd(&b, live_sum, live[i]);

   nir_def *out_val = nir_fadd(&b, nir_fadd(&b, sum0, q0), nir_f2f16(&b, live_sum));
   emit_frag_out(&b, nir_vec4(&b, out_val, out_val, out_val, out_val));
   nir_validate_shader(b.shader, "before");

   EXPECT_FALSE(agx_nir_opt_sink_frag_sample_uses(b.shader));
   EXPECT_EQ(nir_def_block(sum0), orig_sum0_blk);

   ralloc_free(b.shader);
}

static void
assert_all_phis_scalar(const nir_shader *nir)
{
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(blk, impl) {
         nir_foreach_phi(phi, blk) {
            EXPECT_EQ(phi->def.num_components, 1u);
         }
      }
   }
}

/* Phase A: In a compute shader, an independent unconditional texture fetch
 * (with its pure coordinate slice) hoists across an intervening side-effect-
 * free `if` into the earlier block alongside earlier textures, even when the
 * merge block ends with a trailing global store. */
TEST(SinkFragSampleUses, ComputeCrossIfUnconditionalTexHoist)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "cs_cross_if_hoist");
   b.shader->info.workgroup_size[0] = 8;
   b.shader->info.workgroup_size[1] = 8;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *lid = nir_u2f32(&b, nir_channels(&b, nir_load_local_invocation_id(&b), 0x3));
   nir_def *out_addr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *flag = nir_load_preamble(&b, 1, 32, .base = 4);
   nir_def *zero = nir_imm_float(&b, 0.0f);

   nir_def *t0 = emit_tex2d(&b, lid, 32, 0);
   nir_block *b0 = nir_def_block(t0);

   /* Intervening side-effect-free `if` with >= 8 ALU ops. */
   nir_push_if(&b, nir_ine_imm(&b, flag, 0));
   nir_def *acc = nir_channel(&b, lid, 0);
   for (unsigned i = 0; i < 10; ++i)
      acc = nir_ffma(&b, acc, nir_imm_float(&b, 0.9f),
                     nir_imm_float(&b, 0.1f * (float)(i + 1)));
   nir_push_else(&b, NULL);
   nir_pop_if(&b, NULL);
   nir_def *p = nir_if_phi(&b, acc, zero);

   /* Merge block: pure coordinate slice + unconditional texture fetch,
    * followed by a trailing global store (must not block hoisting `t1`). */
   nir_def *u2 = nir_fadd_imm(&b, nir_channel(&b, lid, 0), 0.25);
   nir_def *v2 = nir_fadd_imm(&b, nir_channel(&b, lid, 1), 0.5);
   nir_def *coord2 = nir_vec2(&b, u2, v2);
   nir_def *t1 = emit_tex2d(&b, coord2, 32, 1);
   ASSERT_NE(nir_def_block(t1), b0);

   nir_def *sum = nir_fadd(&b, nir_fadd(&b, nir_channel(&b, t0, 0),
                                        nir_channel(&b, t1, 0)), p);
   nir_store_global(&b, sum, out_addr, .align_mul = 4);
   nir_validate_shader(b.shader, "before cs cross-if hoist");

   EXPECT_TRUE(agx_nir_opt_sink_frag_sample_uses(b.shader));
   nir_validate_shader(b.shader, "after cs cross-if hoist");

   EXPECT_EQ(nir_def_block(t1), b0);
   EXPECT_EQ(nir_def_block(coord2), b0);
   EXPECT_EQ(nir_def_block(u2), b0);
   EXPECT_EQ(nir_def_block(v2), b0);

   /* Idempotent on second run. */
   EXPECT_FALSE(agx_nir_opt_sink_frag_sample_uses(b.shader));

   ralloc_free(b.shader);
}

/* Phase B (flat shape): Adjacent independent guarded texture `if`s with heavy
 * consumer ALU split into fetch-only `if`s followed by consumer `if`s under
 * identical lane masks, emit strictly scalar phis, shrink the carried cut by
 * pulling `x - floor(x)` into fetch, and are idempotent. */
TEST(SinkFragSampleUses, SplitFlatGuardedTexPair)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "cs_split_flat_pair");
   b.shader->info.workgroup_size[0] = 8;
   b.shader->info.workgroup_size[1] = 8;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *lid = nir_u2f32(&b, nir_channels(&b, nir_load_local_invocation_id(&b), 0x3));
   nir_def *out_addr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *flags = nir_load_preamble(&b, 1, 32, .base = 4);
   nir_def *zero = nir_imm_float(&b, 0.0f);

   nir_def *c1 = nir_ine_imm(&b, nir_iand_imm(&b, flags, 1), 0);
   nir_def *c2 = nir_ine_imm(&b, nir_iand_imm(&b, flags, 2), 0);

   /* First guarded texture `if`: computes `sx` + `fl = floor(sx)` for fetch
    * coords, then `frac = sx - fl` (2-op cut-shrinkable!) + >= 8 consumer ALU
    * ops consuming `t0`. */
   nir_push_if(&b, c1);
   nir_def *sx = nir_fmul_imm(&b, nir_channel(&b, lid, 0), 0.75);
   nir_def *fl = nir_ffloor(&b, sx);
   nir_def *coord1 = nir_vec2(&b, fl, nir_channel(&b, lid, 1));
   nir_def *t0 = emit_tex2d(&b, coord1, 32, 0);
   nir_def *neg_fl = nir_fneg(&b, fl);
   nir_def *frac_x = nir_fadd(&b, sx, neg_fl);
   nir_def *u1 = nir_fadd(&b, nir_channel(&b, t0, 0), frac_x);
   for (unsigned i = 0; i < 8; ++i)
      u1 = nir_ffma(&b, u1, nir_channel(&b, t0, i & 3),
                    nir_imm_float(&b, 0.125f * (float)(i + 1)));
   nir_push_else(&b, NULL);
   nir_pop_if(&b, NULL);
   nir_def *p1 = nir_if_phi(&b, u1, zero);

   /* Independent pure ALU in `mid_blk` feeding second guarded texture `if`. */
   nir_def *m_u = nir_fadd_imm(&b, nir_channel(&b, lid, 0), 1.5);
   nir_def *m_v = nir_fadd_imm(&b, nir_channel(&b, lid, 1), 2.5);
   nir_def *coord2 = nir_vec2(&b, m_u, m_v);

   nir_push_if(&b, c2);
   nir_def *t1 = emit_tex2d(&b, coord2, 32, 1);
   nir_def *u2 = nir_channel(&b, t1, 0);
   for (unsigned i = 0; i < 8; ++i)
      u2 = nir_ffma(&b, u2, nir_channel(&b, t1, i & 3),
                    nir_imm_float(&b, 0.25f * (float)(i + 1)));
   nir_push_else(&b, NULL);
   nir_pop_if(&b, NULL);
   nir_def *p2 = nir_if_phi(&b, u2, zero);

   nir_store_global(&b, nir_fadd(&b, p1, p2), out_addr, .align_mul = 4);
   nir_validate_shader(b.shader, "before split flat pair");

   EXPECT_TRUE(agx_nir_opt_sink_frag_sample_uses(b.shader));
   nir_validate_shader(b.shader, "after split flat pair");
   nir_validate_ssa_dominance(b.shader, "after split flat pair");
   assert_all_phis_scalar(b.shader);

   nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);
   nir_metadata_require(impl, nir_metadata_block_index);

   /* Both texture fetches execute strictly before consumer `u1`. */
   EXPECT_LT(nir_def_block(t0)->index, nir_def_block(u1)->index);
   EXPECT_LT(nir_def_block(t1)->index, nir_def_block(u1)->index);
   EXPECT_NE(nir_def_block(t0), nir_def_block(u1));
   EXPECT_NE(nir_def_block(t1), nir_def_block(u2));

   /* Greedy 2-op cut-shrinking pulled `frac_x = sx + (-floor(sx))` into fetch1. */
   EXPECT_EQ(nir_def_block(frac_x), nir_def_block(t0));

   /* Mirror agx_compile.c post-pass cleanup (eliminates merge-block vecs) and
    * verify idempotence on a second run. */
   NIR_PASS(_, b.shader, nir_opt_copy_prop);
   NIR_PASS(_, b.shader, nir_opt_dce);
   EXPECT_FALSE(agx_nir_opt_sink_frag_sample_uses(b.shader));

   ralloc_free(b.shader);
}

/* Phase B (nested shape): Adjacent guarded texture `if` followed by a 1-level
 * nested guarded texture `if` (`if (c2) { pre; if (c3) { 3 tex + ALU }; post }`),
 * matching GTAO_Main. Verifies scalarized phis, fetch-before-use overlap,
 * idempotence, and clean end-to-end AGX3B compilation with zero spills. */
TEST(SinkFragSampleUses, SplitNestedGuardedTexPairAndCompileAgx3b)
{
   auto build_nested = []() {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "cs_split_nested_pair");
      b.shader->info.workgroup_size[0] = 8;
      b.shader->info.workgroup_size[1] = 8;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *lid =
         nir_u2f32(&b, nir_channels(&b, nir_load_local_invocation_id(&b), 0x3));
      nir_def *out_addr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *flags = nir_load_preamble(&b, 1, 32, .base = 4);
      nir_def *zero = nir_imm_float(&b, 0.0f);

      nir_def *c1 = nir_ine_imm(&b, nir_iand_imm(&b, flags, 1), 0);
      nir_def *c2 = nir_ine_imm(&b, nir_iand_imm(&b, flags, 2), 0);

      nir_push_if(&b, c1);
      nir_def *ta0 = emit_tex2d(&b, lid, 32, 0);
      nir_def *ta1 = emit_tex2d(&b, lid, 32, 1);
      nir_def *ta2 = emit_tex2d(&b, lid, 32, 2);
      nir_def *u1 = nir_fadd(&b, nir_channel(&b, ta0, 0),
                             nir_fadd(&b, nir_channel(&b, ta1, 1),
                                      nir_channel(&b, ta2, 2)));
      for (unsigned i = 0; i < 8; ++i)
         u1 = nir_ffma(&b, u1, nir_channel(&b, ta0, i & 3),
                       nir_channel(&b, ta1, (i + 1) & 3));
      nir_push_else(&b, NULL);
      nir_pop_if(&b, NULL);
      nir_def *p1 = nir_if_phi(&b, u1, zero);

      nir_push_if(&b, c2);
      /* pre_blk: defines inner condition `c3` and carried GPR `scale`. */
      nir_def *scale = nir_fmul_imm(&b, nir_channel(&b, lid, 0), 0.5);
      nir_def *c3 = nir_flt_imm(&b, scale, 3.5);
      nir_push_if(&b, c3);
      nir_def *tb0 = emit_tex2d(&b, lid, 32, 3);
      nir_def *tb1 = emit_tex2d(&b, lid, 32, 4);
      nir_def *tb2 = emit_tex2d(&b, lid, 32, 5);
      nir_def *u2 = nir_fmul(&b, scale,
                             nir_fadd(&b, nir_channel(&b, tb0, 0),
                                      nir_fadd(&b, nir_channel(&b, tb1, 1),
                                               nir_channel(&b, tb2, 2))));
      for (unsigned i = 0; i < 8; ++i)
         u2 = nir_ffma(&b, u2, nir_channel(&b, tb0, i & 3),
                       nir_channel(&b, tb2, (i + 1) & 3));
      nir_push_else(&b, NULL);
      nir_pop_if(&b, NULL);
      nir_def *p_in = nir_if_phi(&b, u2, zero);
      nir_push_else(&b, NULL);
      nir_pop_if(&b, NULL);
      nir_def *p2 = nir_if_phi(&b, p_in, zero);

      nir_store_global(&b, nir_fadd(&b, p1, p2), out_addr, .align_mul = 4);
      return b;
   };

   /* NIR-level check. */
   {
      nir_builder b = build_nested();
      nir_validate_shader(b.shader, "before split nested");

      EXPECT_TRUE(agx_nir_opt_sink_frag_sample_uses(b.shader));
      nir_validate_shader(b.shader, "after split nested");
      nir_validate_ssa_dominance(b.shader, "after split nested");
      assert_all_phis_scalar(b.shader);

      nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);
      nir_metadata_require(impl, nir_metadata_block_index);

      unsigned max_tex_blk = 0;
      unsigned min_ffma_blk = UINT32_MAX;
      nir_foreach_block(blk, impl) {
         nir_foreach_instr(instr, blk) {
            if (instr->type == nir_instr_type_tex)
               max_tex_blk = MAX2(max_tex_blk, blk->index);
            else if (instr->type == nir_instr_type_alu &&
                     nir_instr_as_alu(instr)->op == nir_op_ffma)
               min_ffma_blk = MIN2(min_ffma_blk, blk->index);
         }
      }
      EXPECT_LT(max_tex_blk, min_ffma_blk);

      /* Idempotent on second run. */
      EXPECT_FALSE(agx_nir_opt_sink_frag_sample_uses(b.shader));
      ralloc_free(b.shader);
   }

   /* End-to-end AGX3B (G16G) compile verification. */
   {
      nir_builder e2e = build_nested();
      NIR_PASS(_, e2e.shader, agx_nir_lower_texture);
      agx_preprocess_nir_native(e2e.shader, AGX_CHIP_G16G);
      struct agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, AGX_CHIP_G16G);
      key.reserved_preamble = 16;
      key.has_scratch = true;
      struct agx_shader_part part = {};
      ASSERT_TRUE(agx_compile_shader_nir(e2e.shader, &key, &part));
      ASSERT_NE(part.binary, nullptr);
      EXPECT_EQ(part.info.ra_spill_ops, 0u);
      free(part.binary);
      ralloc_free(e2e.shader);
   }
}

/* Negative safety controls for Phase A (cross-if unconditional hoist) and
 * Phase B (guarded tex-if split): intervening side effects, preceding stores
 * in merge blocks, phi dependencies, and high live pressure must all reject. */
TEST(SinkFragSampleUses, CrossIfHoistAndSplitRejectUnsafePatterns)
{
   /* 1. Side effect inside intervening `if` blocks cross-if tex hoist. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "neg_if_side_effect");
      nir_def *lid =
         nir_u2f32(&b, nir_channels(&b, nir_load_local_invocation_id(&b), 0x3));
      nir_def *out_addr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *flag = nir_load_preamble(&b, 1, 32, .base = 4);

      nir_def *t0 = emit_tex2d(&b, lid, 32, 0);
      nir_push_if(&b, nir_ine_imm(&b, flag, 0));
      nir_store_global(&b, nir_channel(&b, lid, 0), out_addr, .align_mul = 4);
      nir_push_else(&b, NULL);
      nir_pop_if(&b, NULL);

      nir_def *t1 = emit_tex2d(&b, lid, 32, 1);
      nir_block *orig_t1_blk = nir_def_block(t1);
      nir_store_global(&b, nir_fadd(&b, nir_channel(&b, t0, 0),
                                    nir_channel(&b, t1, 0)),
                       out_addr, .align_mul = 4);

      nir_validate_shader(b.shader, "before neg 1");
      EXPECT_FALSE(agx_nir_opt_sink_frag_sample_uses(b.shader));
      EXPECT_EQ(nir_def_block(t1), orig_t1_blk);
      ralloc_free(b.shader);
   }

   /* 2. Store BEFORE `t1` in the merge block prevents hoisting `t1` past it. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "neg_merge_store_before_tex");
      nir_def *lid =
         nir_u2f32(&b, nir_channels(&b, nir_load_local_invocation_id(&b), 0x3));
      nir_def *out_addr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *flag = nir_load_preamble(&b, 1, 32, .base = 4);
      nir_def *zero = nir_imm_float(&b, 0.0f);

      nir_def *t0 = emit_tex2d(&b, lid, 32, 0);
      nir_push_if(&b, nir_ine_imm(&b, flag, 0));
      nir_def *x = nir_fadd_imm(&b, nir_channel(&b, lid, 0), 1.0);
      nir_push_else(&b, NULL);
      nir_pop_if(&b, NULL);
      nir_def *p = nir_if_phi(&b, x, zero);

      nir_store_global(&b, p, out_addr, .align_mul = 4);
      nir_def *t1 = emit_tex2d(&b, lid, 32, 1);
      nir_block *orig_t1_blk = nir_def_block(t1);
      nir_store_global(&b, nir_fadd(&b, nir_channel(&b, t0, 0),
                                    nir_channel(&b, t1, 0)),
                       out_addr, .align_mul = 4);

      nir_validate_shader(b.shader, "before neg 2");
      EXPECT_FALSE(agx_nir_opt_sink_frag_sample_uses(b.shader));
      EXPECT_EQ(nir_def_block(t1), orig_t1_blk);
      ralloc_free(b.shader);
   }

   /* 3. Unconditional `t1` depending on intervening `if` phi cannot hoist. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "neg_tex_dep_on_phi");
      nir_def *lid =
         nir_u2f32(&b, nir_channels(&b, nir_load_local_invocation_id(&b), 0x3));
      nir_def *out_addr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *flag = nir_load_preamble(&b, 1, 32, .base = 4);
      nir_def *zero = nir_imm_float(&b, 0.0f);

      nir_def *t0 = emit_tex2d(&b, lid, 32, 0);
      nir_push_if(&b, nir_ine_imm(&b, flag, 0));
      nir_def *x = nir_fadd_imm(&b, nir_channel(&b, lid, 0), 1.0);
      nir_push_else(&b, NULL);
      nir_pop_if(&b, NULL);
      nir_def *p = nir_if_phi(&b, x, zero);

      nir_def *t1 = emit_tex2d(&b, nir_vec2(&b, p, nir_channel(&b, lid, 1)), 32, 1);
      nir_block *orig_t1_blk = nir_def_block(t1);
      nir_store_global(&b, nir_fadd(&b, nir_channel(&b, t0, 0),
                                    nir_channel(&b, t1, 0)),
                       out_addr, .align_mul = 4);

      nir_validate_shader(b.shader, "before neg 3");
      EXPECT_FALSE(agx_nir_opt_sink_frag_sample_uses(b.shader));
      EXPECT_EQ(nir_def_block(t1), orig_t1_blk);
      ralloc_free(b.shader);
   }

   /* 4. Second guarded tex `if` depending on `mid_blk` phi refuses split. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "neg_split_dep_on_mid_phi");
      nir_def *lid =
         nir_u2f32(&b, nir_channels(&b, nir_load_local_invocation_id(&b), 0x3));
      nir_def *out_addr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *flags = nir_load_preamble(&b, 1, 32, .base = 4);
      nir_def *zero = nir_imm_float(&b, 0.0f);

      nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, flags, 1), 0));
      nir_def *t0 = emit_tex2d(&b, lid, 32, 0);
      nir_def *u1 = nir_channel(&b, t0, 0);
      for (unsigned i = 0; i < 8; ++i)
         u1 = nir_ffma(&b, u1, nir_imm_float(&b, 0.5f),
                       nir_imm_float(&b, 0.25f));
      nir_push_else(&b, NULL);
      nir_pop_if(&b, NULL);
      nir_def *p1 = nir_if_phi(&b, u1, zero);

      nir_push_if(&b, nir_flt_imm(&b, p1, 1.0));
      nir_def *t1 = emit_tex2d(&b, nir_vec2(&b, p1, nir_channel(&b, lid, 1)), 32, 1);
      nir_def *u2 = nir_channel(&b, t1, 0);
      for (unsigned i = 0; i < 8; ++i)
         u2 = nir_ffma(&b, u2, nir_imm_float(&b, 0.5f),
                       nir_imm_float(&b, 0.25f));
      nir_push_else(&b, NULL);
      nir_pop_if(&b, NULL);
      nir_def *p2 = nir_if_phi(&b, u2, zero);

      nir_store_global(&b, p2, out_addr, .align_mul = 4);
      nir_validate_shader(b.shader, "before neg 4");
      EXPECT_FALSE(agx_nir_opt_sink_frag_sample_uses(b.shader));
      ralloc_free(b.shader);
   }

   /* 5. High live pressure (> 120 halves) rejects Phase B split. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "neg_split_high_pressure");
      nir_def *lid =
         nir_u2f32(&b, nir_channels(&b, nir_load_local_invocation_id(&b), 0x3));
      nir_def *out_addr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *flags = nir_load_preamble(&b, 1, 32, .base = 4);
      nir_def *zero = nir_imm_float(&b, 0.0f);

      nir_def *live[64];
      for (unsigned i = 0; i < 64; ++i)
         live[i] = nir_fadd_imm(&b, nir_channel(&b, lid, 0), (double)(i + 1));

      nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, flags, 1), 0));
      nir_def *t0 = emit_tex2d(&b, lid, 32, 0);
      nir_def *u1 = nir_channel(&b, t0, 0);
      for (unsigned i = 0; i < 8; ++i)
         u1 = nir_ffma(&b, u1, nir_channel(&b, t0, i & 3), zero);
      nir_push_else(&b, NULL);
      nir_pop_if(&b, NULL);
      nir_def *p1 = nir_if_phi(&b, u1, zero);

      nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, flags, 2), 0));
      nir_def *t1 = emit_tex2d(&b, lid, 32, 1);
      nir_def *u2 = nir_channel(&b, t1, 0);
      for (unsigned i = 0; i < 8; ++i)
         u2 = nir_ffma(&b, u2, nir_channel(&b, t1, i & 3), zero);
      nir_push_else(&b, NULL);
      nir_pop_if(&b, NULL);
      nir_def *p2 = nir_if_phi(&b, u2, zero);

      nir_def *live_sum = nir_fadd(&b, p1, p2);
      for (unsigned i = 0; i < 64; ++i)
         live_sum = nir_fadd(&b, live_sum, live[i]);
      nir_store_global(&b, live_sum, out_addr, .align_mul = 4);

      nir_validate_shader(b.shader, "before neg 5");
      EXPECT_FALSE(agx_nir_opt_sink_frag_sample_uses(b.shader));
      ralloc_free(b.shader);
   }
}

/* Regression test for cut-shrinking SSA dominance: when `then2` contains a
 * 1-op or 2-op cut-shrinking candidate whose sources include a phi of
 * `mid_blk` (which only exists after `use1`), `partition_tex_block` must keep
 * that ALU in `use2` rather than hoisting it into `fetch2` ahead of the phi. */
TEST(SinkFragSampleUses, SplitCutShrinkingRefusesMidBlockPhiSources)
{
   for (unsigned two_op = 0; two_op < 2; ++two_op) {
      SCOPED_TRACE(two_op ? "two_op_cut_shrink" : "one_op_cut_shrink");
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "cs_split_mid_phi_cut");
      b.shader->info.workgroup_size[0] = 8;
      b.shader->info.workgroup_size[1] = 8;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *lid =
         nir_u2f32(&b, nir_channels(&b, nir_load_local_invocation_id(&b), 0x3));
      nir_def *out_addr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *flags = nir_load_preamble(&b, 1, 32, .base = 4);
      nir_def *zero = nir_imm_float(&b, 0.0f);

      nir_def *c1 = nir_ine_imm(&b, nir_iand_imm(&b, flags, 1), 0);
      nir_def *c2 = nir_ine_imm(&b, nir_iand_imm(&b, flags, 2), 0);

      nir_push_if(&b, c1);
      nir_def *t0 = emit_tex2d(&b, lid, 32, 0);
      nir_def *u1 = nir_channel(&b, t0, 0);
      for (unsigned i = 0; i < 8; ++i)
         u1 = nir_ffma(&b, u1, nir_channel(&b, t0, i & 3),
                       nir_imm_float(&b, 0.125f * (float)(i + 1)));
      nir_push_else(&b, NULL);
      nir_pop_if(&b, NULL);
      nir_def *acc = nir_if_phi(&b, u1, zero);

      nir_push_if(&b, c2);
      nir_def *cx = nir_fmul_imm(&b, nir_channel(&b, lid, 0), 0.75);
      nir_def *cy = nir_fmul_imm(&b, nir_channel(&b, lid, 1), 0.5);
      nir_def *t1 = emit_tex2d(&b, nir_vec2(&b, cx, cy), 32, 1);

      /* Both `cx` and `cy` are killed if `w` (or `neg_cy` + `w`) is pulled into
       * `fetch2` (`out_h = 2 < killed_h = 4`), so cut-shrinking would hoist it
       * ahead of `acc` unless `src_not_mid_phi` refuses `acc`. */
      nir_def *mid_op = two_op ? nir_fneg(&b, cy) : cy;
      nir_def *w = nir_ffma(&b, cx, mid_op, acc);
      nir_def *u2 = nir_fadd(&b, nir_channel(&b, t1, 0), w);
      for (unsigned i = 0; i < 8; ++i)
         u2 = nir_ffma(&b, u2, nir_channel(&b, t1, i & 3),
                       nir_imm_float(&b, 0.25f * (float)(i + 1)));
      nir_push_else(&b, NULL);
      nir_pop_if(&b, NULL);
      nir_def *p2 = nir_if_phi(&b, u2, acc);

      nir_store_global(&b, p2, out_addr, .align_mul = 4);
      nir_validate_shader(b.shader, "before mid_blk phi cut test");
      nir_validate_ssa_dominance(b.shader, "before mid_blk phi cut test");

      EXPECT_TRUE(agx_nir_opt_sink_frag_sample_uses(b.shader));
      nir_validate_shader(b.shader, "after mid_blk phi cut test");
      nir_validate_ssa_dominance(b.shader, "after mid_blk phi cut test");
      assert_all_phis_scalar(b.shader);

      nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);
      nir_metadata_require(impl, nir_metadata_block_index |
                                    nir_metadata_dominance);

      /* Fetch2 overlaps with fetch1 before u1, while `w` (and `mid_op` in the
       * 2-op case) stay in `use2`, strictly dominated by `acc`. */
      EXPECT_LT(nir_def_block(t1)->index, nir_def_block(u1)->index);
      EXPECT_NE(nir_def_block(w), nir_def_block(t1));
      if (two_op) {
         EXPECT_NE(nir_def_block(mid_op), nir_def_block(t1));
      }
      EXPECT_TRUE(nir_block_dominates(nir_def_block(acc), nir_def_block(w)));
      EXPECT_LT(nir_def_block(acc)->index, nir_def_block(w)->index);

      ralloc_free(b.shader);
   }
}

/* Nested guarded texture-producer/decode `if` followed by an independent flat
 * guarded texture `if`: the nested `if` splits into a flat texture producer
 * plus a pure consumer `if`, and the second texture `if` hoists ahead of the
 * pure consumer `if` so both samples launch back-to-back. An isolated single
 * nested texture `if` or one inside a loop must NOT split. */
TEST(SinkFragSampleUses, SplitNestedTexIfAndHoistIndependentTexProducer)
{
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "split_and_hoist");
      b.shader->info.io_lowered = true;

      nir_def *flags = nir_load_preamble(&b, 1, 32, .base = 0);
      nir_def *uv = nir_channels(&b, nir_load_frag_coord(&b), 0x3);
      nir_def *zero = nir_imm_float16(&b, 0.0);
      nir_def *one = nir_imm_float16(&b, 1.0);

      nir_def *c0 = nir_ine_imm(&b, nir_iand_imm(&b, flags, 1), 0);
      nir_def *d0 = nir_ine_imm(&b, nir_iand_imm(&b, flags, 4), 0);
      nir_def *c1 = nir_ine_imm(&b, nir_iand_imm(&b, flags, 2), 0);

      nir_push_if(&b, c0);
      nir_def *t0 = emit_tex2d(&b, uv, 16, 0);
      nir_def *t0_x = nir_channel(&b, t0, 0);
      nir_def *t0_y = nir_channel(&b, t0, 1);
      nir_push_if(&b, d0);
      nir_def *dec_a = nir_fadd(&b, t0_x, t0_y);
      nir_push_else(&b, NULL);
      nir_def *dec_b = nir_fmul(&b, t0_x, one);
      nir_pop_if(&b, NULL);
      nir_def *dec0 = nir_if_phi(&b, dec_a, dec_b);
      nir_push_else(&b, NULL);
      nir_pop_if(&b, NULL);
      nir_def *p0 = nir_if_phi(&b, dec0, zero);
      nir_def *p0_raw = nir_if_phi(&b, t0_x, one);

      nir_push_if(&b, c1);
      nir_def *t1 = emit_tex2d(&b, uv, 16, 1);
      nir_def *t1_x = nir_channel(&b, t1, 0);
      nir_push_else(&b, NULL);
      nir_pop_if(&b, NULL);
      nir_def *p1 = nir_if_phi(&b, t1_x, one);

      nir_def *res = nir_fadd(&b, nir_fadd(&b, p0, p0_raw), p1);
      emit_frag_out(&b, nir_vec4(&b, res, res, res, res));
      nir_validate_shader(b.shader, "before split_and_hoist");

      EXPECT_TRUE(agx_nir_opt_sink_frag_sample_uses(b.shader));
      nir_validate_shader(b.shader, "after split_and_hoist");
      nir_validate_ssa_dominance(b.shader, "after split_and_hoist");
      assert_all_phis_scalar(b.shader);

      /* Both texture `if`s must now appear BEFORE the pure nested consumer `if`
       * in the top-level CF list. */
      unsigned tex_ifs_seen = 0;
      bool consumer_seen_after_both = false;
      foreach_list_typed(nir_cf_node, node, node, &b.impl->body) {
         if (node->type != nir_cf_node_if)
            continue;
         nir_if *nif = nir_cf_node_as_if(node);
         if (!exec_list_is_singular(&nif->then_list)) {
            if (tex_ifs_seen == 2)
               consumer_seen_after_both = true;
            continue;
         }
         nir_foreach_instr(instr, nir_if_first_then_block(nif)) {
            if (instr->type == nir_instr_type_tex) {
               tex_ifs_seen++;
               break;
            }
         }
      }
      EXPECT_EQ(tex_ifs_seen, 2u);
      EXPECT_TRUE(consumer_seen_after_both);

      /* Idempotent on second run. */
      EXPECT_FALSE(agx_nir_opt_sink_frag_sample_uses(b.shader));
      ralloc_free(b.shader);
   }

   /* Negative control: nested texture `if` inside a loop must NOT split so it
    * cannot leave a phantom-pending texture slot at the loop backedge. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "no_split_in_loop");
      b.shader->info.io_lowered = true;

      nir_def *flags = nir_load_preamble(&b, 1, 32, .base = 0);
      nir_def *uv = nir_channels(&b, nir_load_frag_coord(&b), 0x3);
      nir_def *zero = nir_imm_float16(&b, 0.0);
      nir_def *one = nir_imm_float16(&b, 1.0);
      nir_variable *acc_v =
         nir_local_variable_create(b.impl, glsl_float16_t_type(), "acc");
      nir_store_var(&b, acc_v, zero, 1);

      nir_loop *loop = nir_push_loop(&b);
      nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, flags, 1), 0));
      nir_def *t0 = emit_tex2d(&b, uv, 16, 0);
      nir_def *t0_x = nir_channel(&b, t0, 0);
      nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, flags, 4), 0));
      nir_def *da = nir_fadd(&b, t0_x, one);
      nir_push_else(&b, NULL);
      nir_def *db = nir_fmul(&b, t0_x, one);
      nir_pop_if(&b, NULL);
      nir_def *dec = nir_if_phi(&b, da, db);
      nir_push_else(&b, NULL);
      nir_pop_if(&b, NULL);
      nir_def *p0 = nir_if_phi(&b, dec, zero);

      nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, flags, 2), 0));
      nir_def *t1 = emit_tex2d(&b, uv, 16, 1);
      nir_def *t1_x = nir_channel(&b, t1, 0);
      nir_push_else(&b, NULL);
      nir_pop_if(&b, NULL);
      nir_def *p1 = nir_if_phi(&b, t1_x, one);

      nir_store_var(&b, acc_v, nir_fadd(&b, nir_load_var(&b, acc_v), nir_fadd(&b, p0, p1)), 1);
      nir_push_if(&b, nir_ine_imm(&b, flags, 0));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);
      nir_pop_loop(&b, loop);

      nir_def *out = nir_load_var(&b, acc_v);
      emit_frag_out(&b, nir_vec4(&b, out, out, out, out));
      nir_lower_vars_to_ssa(b.shader);
      nir_validate_shader(b.shader, "before no_split_in_loop");

      EXPECT_FALSE(agx_nir_opt_sink_frag_sample_uses(b.shader));
      ralloc_free(b.shader);
   }
}

/* Unconditional `readonly|reorderable|in-bounds` loads sitting between
 * consecutive flat texture `if`s hoist to the start of the run, while loads
 * without `ACCESS_IN_BOUNDS` stay put. */
TEST(SinkFragSampleUses, HoistUnconditionalInBoundsLoadsAcrossTexIfs)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "hoist_uncond_loads");
   b.shader->info.io_lowered = true;

   nir_def *flags = nir_load_preamble(&b, 1, 32, .base = 0);
   nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 2);
   nir_def *uv = nir_channels(&b, nir_load_frag_coord(&b), 0x3);
   nir_def *one = nir_imm_float16(&b, 1.0);

   nir_block *entry_blk = nir_start_block(b.impl);

   nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, flags, 1), 0));
   nir_def *t0 = emit_tex2d(&b, uv, 16, 0);
   nir_def *c0 = nir_channel(&b, t0, 0);
   nir_push_else(&b, NULL);
   nir_pop_if(&b, NULL);
   nir_def *p0 = nir_if_phi(&b, c0, one);

   /* Safe load (in-bounds) + unsafe load (missing in-bounds). */
   nir_def *idx_safe = nir_iadd_imm(&b, flags, 4);
   nir_def *safe_ld = nir_load_agx(
      &b, 1, 32, ptr, idx_safe,
      .access = (enum gl_access_qualifier)(ACCESS_NON_WRITEABLE |
                                           ACCESS_CAN_REORDER |
                                           ACCESS_IN_BOUNDS),
      .format = PIPE_FORMAT_R32_UINT);
   nir_def *unsafe_ld = nir_load_agx(
      &b, 1, 32, ptr, nir_imm_int(&b, 8),
      .access =
         (enum gl_access_qualifier)(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER),
      .format = PIPE_FORMAT_R32_UINT);
   nir_block *mid_blk = nir_def_block(unsafe_ld);
   ASSERT_NE(mid_blk, entry_blk);

   nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, flags, 2), 0));
   nir_def *t1 = emit_tex2d(&b, uv, 16, 1);
   nir_def *c1 = nir_channel(&b, t1, 0);
   nir_push_else(&b, NULL);
   nir_pop_if(&b, NULL);
   nir_def *p1 = nir_if_phi(&b, c1, one);

   nir_def *sum = nir_fadd(
      &b, nir_fadd(&b, p0, p1),
      nir_f2f16(&b, nir_u2f32(&b, nir_iadd(&b, safe_ld, unsafe_ld))));
   emit_frag_out(&b, nir_vec4(&b, sum, sum, sum, sum));
   nir_validate_shader(b.shader, "before hoist_uncond_loads");

   EXPECT_TRUE(agx_nir_opt_sink_frag_sample_uses(b.shader));
   nir_validate_shader(b.shader, "after hoist_uncond_loads");

   EXPECT_EQ(nir_def_block(safe_ld), entry_blk);
   EXPECT_EQ(nir_def_block(idx_safe), entry_blk);
   EXPECT_EQ(nir_def_block(unsafe_ld), mid_blk);

   ralloc_free(b.shader);
}

/* Two-hop guarded bindless descriptor-load fission: consecutive empty-else
 * guarded texture `if`s with `load_agx -> load_constant_agx -> tex` fission
 * both hops into preceding parallel guarded load bursts, while non-empty-else
 * `if`s break runs, loops are skipped, and compute shaders are untouched. */
TEST(SinkFragSampleUses, FissionGuardedBindlessDescriptorLoadsTwoHop)
{
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "fission_two_hop");
      b.shader->info.io_lowered = true;

      nir_def *flags = nir_load_preamble(&b, 1, 32, .base = 0);
      nir_def *mat_ptr = nir_load_preamble(&b, 1, 64, .base = 2);
      nir_def *heap_ptr = nir_load_preamble(&b, 1, 64, .base = 4);
      nir_def *smp_h = nir_load_preamble(&b, 1, 64, .base = 6);
      nir_def *uv = nir_channels(&b, nir_load_frag_coord(&b), 0x3);
      nir_def *one = nir_imm_float16(&b, 1.0);

      nir_def *acc = nir_imm_float16(&b, 0.0);
      for (unsigned i = 0; i < 2; ++i) {
         nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, flags, 1u << i), 0));
         nir_def *tex_id = nir_load_agx(
            &b, 1, 32, mat_ptr, nir_imm_int(&b, 10 + i),
            .access = (enum gl_access_qualifier)(ACCESS_NON_WRITEABLE |
                                                 ACCESS_CAN_REORDER),
            .format = PIPE_FORMAT_R32_UINT);
         nir_def *desc_idx = nir_iadd_imm(&b, nir_imul_imm(&b, tex_id, 18), 100);
         nir_def *desc = nir_load_constant_agx(&b, 1, 32, heap_ptr, desc_idx,
                                               .format = PIPE_FORMAT_R32_UINT);
         nir_def *handle = nir_pack_64_2x32_split(&b, desc, nir_imm_int(&b, 0));

         nir_tex_instr *tex = nir_tex_instr_create(b.shader, 4);
         tex->op = nir_texop_txl;
         tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
         tex->dest_type = nir_type_float16;
         tex->coord_components = 2;
         tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, uv);
         tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float16(&b, 0.0));
         tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_texture_offset, handle);
         tex->src[3] = nir_tex_src_for_ssa(nir_tex_src_sampler_handle, smp_h);
         nir_def_init(&tex->instr, &tex->def, 4, 16);
         nir_builder_instr_insert(&b, &tex->instr);
         nir_def *c = nir_channel(&b, &tex->def, 0);
         nir_push_else(&b, NULL);
         nir_pop_if(&b, NULL);
         nir_def *p = nir_if_phi(&b, c, one);
         acc = nir_fadd(&b, acc, p);
      }

      emit_frag_out(&b, nir_vec4(&b, acc, acc, acc, acc));
      nir_validate_shader(b.shader, "before fission_two_hop");

      EXPECT_TRUE(agx_nir_opt_sink_frag_sample_uses(b.shader));
      nir_validate_shader(b.shader, "after fission_two_hop");
      nir_validate_ssa_dominance(b.shader, "after fission_two_hop");
      assert_all_phis_scalar(b.shader);

      /* Expected 6 top-level `if`s: 2 `load_agx` + 2 `load_constant_agx` + 2 `tex`. */
      unsigned nr_ifs = 0, nr_ld = 0, nr_ldc = 0, nr_tex = 0;
      foreach_list_typed(nir_cf_node, node, node, &b.impl->body) {
         if (node->type != nir_cf_node_if)
            continue;
         nr_ifs++;
         nir_block *tb = nir_if_first_then_block(nir_cf_node_as_if(node));
         bool has_ld = false, has_ldc = false, has_tex = false;
         nir_foreach_instr(instr, tb) {
            if (instr->type == nir_instr_type_tex)
               has_tex = true;
            else if (instr->type == nir_instr_type_intrinsic) {
               auto intr = nir_instr_as_intrinsic(instr)->intrinsic;
               if (intr == nir_intrinsic_load_agx)
                  has_ld = true;
               else if (intr == nir_intrinsic_load_constant_agx)
                  has_ldc = true;
            }
         }
         if (nr_ifs <= 2) {
            EXPECT_TRUE(has_ld && !has_ldc && !has_tex);
            nr_ld++;
         } else if (nr_ifs <= 4) {
            EXPECT_TRUE(!has_ld && has_ldc && !has_tex);
            nr_ldc++;
         } else {
            EXPECT_TRUE(!has_ld && !has_ldc && has_tex);
            nr_tex++;
         }
      }
      EXPECT_EQ(nr_ifs, 6u);
      EXPECT_EQ(nr_ld, 2u);
      EXPECT_EQ(nr_ldc, 2u);
      EXPECT_EQ(nr_tex, 2u);

      /* Idempotent on second run. */
      EXPECT_FALSE(agx_nir_opt_sink_frag_sample_uses(b.shader));
      ralloc_free(b.shader);
   }

   /* Negative control 1: non-empty `else` `if` between two candidates breaks
    * the fission run so neither load fissions across it. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "no_fission_across_else");
      b.shader->info.io_lowered = true;

      nir_def *flags = nir_load_preamble(&b, 1, 32, .base = 0);
      nir_def *heap_ptr = nir_load_preamble(&b, 1, 64, .base = 4);
      nir_def *smp_h = nir_load_preamble(&b, 1, 64, .base = 6);
      nir_def *uv = nir_channels(&b, nir_load_frag_coord(&b), 0x3);
      nir_def *one = nir_imm_float16(&b, 1.0);

      auto emit_guarded = [&](unsigned bit, unsigned idx_imm) {
         nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, flags, bit), 0));
         nir_def *desc = nir_load_constant_agx(
            &b, 1, 32, heap_ptr, nir_imm_int(&b, idx_imm),
            .format = PIPE_FORMAT_R32_UINT);
         nir_def *handle = nir_pack_64_2x32_split(&b, desc, nir_imm_int(&b, 0));
         nir_tex_instr *tex = nir_tex_instr_create(b.shader, 4);
         tex->op = nir_texop_txl;
         tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
         tex->dest_type = nir_type_float16;
         tex->coord_components = 2;
         tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, uv);
         tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float16(&b, 0.0));
         tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_texture_offset, handle);
         tex->src[3] = nir_tex_src_for_ssa(nir_tex_src_sampler_handle, smp_h);
         nir_def_init(&tex->instr, &tex->def, 4, 16);
         nir_builder_instr_insert(&b, &tex->instr);
         nir_def *c = nir_channel(&b, &tex->def, 0);
         nir_push_else(&b, NULL);
         nir_pop_if(&b, NULL);
         return nir_if_phi(&b, c, one);
      };

      nir_def *p0 = emit_guarded(1, 10);

      /* Middle `if` with a non-empty `else` arm. */
      nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, flags, 4), 0));
      nir_def *tm = emit_tex2d(&b, uv, 16, 2);
      nir_def *cm = nir_channel(&b, tm, 0);
      nir_push_else(&b, NULL);
      nir_def *em = nir_fadd(&b, p0, one);
      nir_pop_if(&b, NULL);
      nir_def *pm = nir_if_phi(&b, cm, em);

      nir_def *p1 = emit_guarded(2, 20);
      nir_def *out = nir_fadd(&b, nir_fadd(&b, p0, pm), p1);
      emit_frag_out(&b, nir_vec4(&b, out, out, out, out));
      nir_validate_shader(b.shader, "before no_fission_across_else");

      (void)agx_nir_opt_sink_frag_sample_uses(b.shader);
      nir_validate_shader(b.shader, "after no_fission_across_else");

      unsigned nr_ifs = 0;
      foreach_list_typed(nir_cf_node, node, node, &b.impl->body) {
         if (node->type == nir_cf_node_if)
            nr_ifs++;
      }
      /* No Phase-1 fission `if`s inserted across the non-empty-else `if`. */
      EXPECT_EQ(nr_ifs, 3u);
      ralloc_free(b.shader);
   }

   /* Negative control 2: non-fragment/non-compute stages are strictly untouched. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "vertex_untouched");
      nir_def *flags = nir_load_preamble(&b, 1, 32, .base = 0);
      nir_def *uv = nir_imm_vec2(&b, 0.5, 0.5);
      nir_def *one = nir_imm_float16(&b, 1.0);
      nir_def *acc = nir_imm_float16(&b, 0.0);
      for (unsigned i = 0; i < 2; ++i) {
         nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, flags, 1u << i), 0));
         nir_def *t = emit_tex2d(&b, uv, 16, i);
         nir_def *c = nir_channel(&b, t, 0);
         nir_push_else(&b, NULL);
         nir_pop_if(&b, NULL);
         acc = nir_fadd(&b, acc, nir_if_phi(&b, c, one));
      }
      nir_store_global(&b, acc, nir_load_preamble(&b, 1, 64, .base = 2));
      EXPECT_FALSE(agx_nir_opt_sink_frag_sample_uses(b.shader));
      ralloc_free(b.shader);
   }
}

/* Regression test for Phase-3 guarded fission shared inner-slice budget:
 * two consecutive guarded `if`s, each with two `load_constant_agx` feeding one
 * texture, must respect the shared `AGX_NIR_FRAG_FISSION_MAX_SLICE_OPS` (8)
 * budget across both loads so earlier slice ops are never left behind in the
 * original `if` after their users. */
TEST(SinkFragSampleUses, FissionGuardedLoadsSharedInnerSliceBudget)
{
   struct budget_case {
      const char *name;
      unsigned ops0;
      unsigned ops1;
      bool share_in_block_const;
      unsigned expected_ifs;
      unsigned expected_p1_ifs;
      unsigned expected_loads_per_p1;
      unsigned expected_loads_in_tex_if;
   };

   const budget_case cases[] = {
      /* 4 + 4 = 8 <= 8: both loads fission together in one Phase-1 burst. */
      {"4_plus_4", 4, 4, false, 4, 2, 2, 0},
      /* 5 + 4 = 9 > 8: load 0 (5 ops) fissions first, load 1 (4 ops) in a
       * second burst; zero uses-before-defs. */
      {"5_plus_4", 5, 4, false, 6, 4, 1, 0},
      /* 8 + 8 = 16 > 8: load 0 (8 ops) and load 1 (8 ops) fission in separate
       * bursts; zero uses-before-defs. */
      {"8_plus_8", 8, 8, false, 6, 4, 1, 0},
      /* 9 + 4: load 0 exceeds the single-load limit and stays in the tex `if`,
       * while load 1 (4 ops) fissions cleanly. */
      {"9_plus_4", 9, 4, false, 4, 2, 1, 1},
      /* 4 ALU + shared const (5 ops) and 3 ALU + same shared const (4 ops) =
       * 8 unique slice ops <= 8: deduplicated union fissions both in one burst. */
      {"4_plus_3_shared_const", 4, 3, true, 4, 2, 2, 0},
   };

   for (const auto &tc : cases) {
      SCOPED_TRACE(tc.name);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "%s", tc.name);
      b.shader->info.io_lowered = true;

      nir_def *flags = nir_load_preamble(&b, 1, 32, .base = 0);
      nir_def *heap_ptr = nir_load_preamble(&b, 1, 64, .base = 2);
      nir_def *smp_h = nir_load_preamble(&b, 1, 64, .base = 4);
      nir_def *uv = nir_channels(&b, nir_load_frag_coord(&b), 0x3);
      nir_def *one = nir_imm_float16(&b, 1.0);
      nir_def *lod0 = nir_imm_float16(&b, 0.0);
      nir_def *zero32 = nir_imm_int(&b, 0);
      nir_def *step0 = nir_imm_int(&b, 1);
      nir_def *step1 = nir_imm_int(&b, 3);

      nir_def *acc = nir_imm_float16(&b, 0.0);
      for (unsigned i = 0; i < 2; ++i) {
         nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, flags, 1u << i), 0));

         nir_def *shared_k = tc.share_in_block_const ? nir_imm_int(&b, 7 + i)
                                                     : nullptr;

         nir_def *idx0 = flags;
         for (unsigned k = 0; k < tc.ops0; ++k) {
            nir_def *rhs = (k == 0 && shared_k) ? shared_k : step0;
            idx0 = nir_iadd(&b, idx0, rhs);
         }
         nir_def *ld0 = nir_load_constant_agx(&b, 1, 32, heap_ptr, idx0,
                                              .format = PIPE_FORMAT_R32_UINT);

         nir_def *idx1 = flags;
         for (unsigned k = 0; k < tc.ops1; ++k) {
            nir_def *rhs = (k == 0 && shared_k) ? shared_k : step1;
            idx1 = nir_iadd(&b, idx1, rhs);
         }
         nir_def *ld1 = nir_load_constant_agx(&b, 1, 32, heap_ptr, idx1,
                                              .format = PIPE_FORMAT_R32_UINT);

         nir_def *handle =
            nir_pack_64_2x32_split(&b, nir_iadd(&b, ld0, ld1), zero32);

         nir_tex_instr *tex = nir_tex_instr_create(b.shader, 4);
         tex->op = nir_texop_txl;
         tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
         tex->dest_type = nir_type_float16;
         tex->coord_components = 2;
         tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, uv);
         tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, lod0);
         tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_texture_offset, handle);
         tex->src[3] = nir_tex_src_for_ssa(nir_tex_src_sampler_handle, smp_h);
         nir_def_init(&tex->instr, &tex->def, 4, 16);
         nir_builder_instr_insert(&b, &tex->instr);
         nir_def *c = nir_channel(&b, &tex->def, 0);

         nir_push_else(&b, NULL);
         nir_pop_if(&b, NULL);
         nir_def *p = nir_if_phi(&b, c, one);
         acc = nir_fadd(&b, acc, p);
      }

      emit_frag_out(&b, nir_vec4(&b, acc, acc, acc, acc));
      nir_validate_shader(b.shader, "before shared inner-slice budget");
      nir_validate_ssa_dominance(b.shader, "before shared inner-slice budget");

      EXPECT_TRUE(agx_nir_opt_sink_frag_sample_uses(b.shader));
      nir_validate_shader(b.shader, "after shared inner-slice budget");
      nir_validate_ssa_dominance(b.shader, "after shared inner-slice budget");
      assert_all_phis_scalar(b.shader);

      unsigned nr_ifs = 0;
      unsigned nr_p1 = 0;
      unsigned nr_tex = 0;
      foreach_list_typed(nir_cf_node, node, node, &b.impl->body) {
         if (node->type != nir_cf_node_if)
            continue;
         nr_ifs++;
         nir_block *tb = nir_if_first_then_block(nir_cf_node_as_if(node));
         unsigned ldc = 0;
         unsigned texs = 0;
         nir_foreach_instr(instr, tb) {
            if (instr->type == nir_instr_type_tex)
               texs++;
            else if (instr->type == nir_instr_type_intrinsic &&
                     nir_instr_as_intrinsic(instr)->intrinsic ==
                        nir_intrinsic_load_constant_agx)
               ldc++;
         }
         if (nr_ifs <= tc.expected_p1_ifs) {
            EXPECT_EQ(texs, 0u);
            EXPECT_EQ(ldc, tc.expected_loads_per_p1);
            nr_p1++;
         } else {
            EXPECT_EQ(texs, 1u);
            EXPECT_EQ(ldc, tc.expected_loads_in_tex_if);
            nr_tex++;
         }
      }
      EXPECT_EQ(nr_ifs, tc.expected_ifs);
      EXPECT_EQ(nr_p1, tc.expected_p1_ifs);
      EXPECT_EQ(nr_tex, 2u);

      /* Idempotent on second run. */
      EXPECT_FALSE(agx_nir_opt_sink_frag_sample_uses(b.shader));
      nir_validate_shader(b.shader, "after second run");
      ralloc_free(b.shader);
   }
}

/* Regression test: Phase-3 guarded load fission accepts multi-component loads
 * up to 4 halves (32x2, 16x2, 16x4). Because this pass runs after
 * nir_lower_phis_to_scalar(), it must bridge fissioned vector loads with
 * scalar 1-component merge phis (plus lazy nir_vec reconstruction only for
 * multi-component consumers) rather than emitting vector nir_phi_instrs that
 * crash agx_emit_extract() / agx_emit_phi_deferred(). */
TEST(SinkFragSampleUses, FissionGuardedVectorLoadScalarizesPhisAndCompiles)
{
   enum use_mode {
      USE_SCALAR_ALU_32X2,
      USE_DIRECT_VEC_32X2,
      USE_PARTIAL_MASK_16X4,
      USE_TWO_VEC_LOADS_16X2,
   };

   struct vec_case {
      const char *name;
      enum use_mode mode;
   };

   const vec_case cases[] = {
      {"scalar_alu_32x2", USE_SCALAR_ALU_32X2},
      {"direct_vec_32x2", USE_DIRECT_VEC_32X2},
      {"partial_mask_16x4", USE_PARTIAL_MASK_16X4},
      {"two_vec_loads_16x2", USE_TWO_VEC_LOADS_16X2},
   };

   auto build_case = [](const vec_case &tc) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "%s", tc.name);
      b.shader->info.io_lowered = true;

      nir_def *flags = nir_load_preamble(&b, 1, 32, .base = 0);
      nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 2);
      nir_def *lane = nir_f2u32(&b, nir_channel(&b, nir_load_frag_coord(&b), 0));
      nir_def *one = nir_imm_float16(&b, 1.0);
      nir_def *acc = nir_imm_float16(&b, 0.0);

      for (unsigned i = 0; i < 2; ++i) {
         nir_push_if(
            &b, nir_ine_imm(&b, nir_iand_imm(&b, nir_ixor(&b, flags, lane), 1u << i), 0));

         nir_def *coord = nullptr;
         if (tc.mode == USE_SCALAR_ALU_32X2) {
            nir_def *ld = nir_load_agx(
               &b, 2, 32, ptr, nir_iadd_imm(&b, lane, i * 2),
               .access = (enum gl_access_qualifier)(ACCESS_NON_WRITEABLE |
                                                    ACCESS_CAN_REORDER),
               .format = PIPE_FORMAT_R32_UINT);
            nir_def *u = nir_fadd_imm(&b, nir_channel(&b, ld, 0), 0.25);
            nir_def *v = nir_fadd_imm(&b, nir_channel(&b, ld, 1), 0.5);
            coord = nir_vec2(&b, u, v);
         } else if (tc.mode == USE_DIRECT_VEC_32X2) {
            nir_def *ld = nir_load_agx(
               &b, 2, 32, ptr, nir_iadd_imm(&b, lane, i * 2),
               .access = (enum gl_access_qualifier)(ACCESS_NON_WRITEABLE |
                                                    ACCESS_CAN_REORDER),
               .format = PIPE_FORMAT_R32_UINT);
            coord = ld;
         } else if (tc.mode == USE_PARTIAL_MASK_16X4) {
            nir_def *ld = nir_load_constant_agx(
               &b, 4, 16, ptr, nir_iadd_imm(&b, lane, i * 4),
               .format = PIPE_FORMAT_R16_UINT);
            nir_def *u = nir_f2f32(&b, nir_channel(&b, ld, 0));
            nir_def *v = nir_f2f32(&b, nir_channel(&b, ld, 2));
            coord = nir_vec2(&b, u, v);
         } else {
            nir_def *ld0 = nir_load_agx(
               &b, 2, 16, ptr, nir_iadd_imm(&b, lane, i * 4),
               .access = (enum gl_access_qualifier)(ACCESS_NON_WRITEABLE |
                                                    ACCESS_CAN_REORDER),
               .format = PIPE_FORMAT_R16_UINT);
            nir_def *ld1 = nir_load_constant_agx(
               &b, 2, 16, ptr, nir_iadd_imm(&b, lane, i * 4 + 2),
               .format = PIPE_FORMAT_R16_UINT);
            nir_def *sum16 = nir_fadd(&b, ld0, ld1);
            nir_def *u = nir_f2f32(&b, nir_channel(&b, sum16, 0));
            nir_def *v = nir_f2f32(&b, nir_channel(&b, sum16, 1));
            coord = nir_vec2(&b, u, v);
         }

         nir_def *t = emit_tex2d(&b, coord, 16, i);
         nir_def *c = nir_channel(&b, t, 0);
         nir_push_else(&b, NULL);
         nir_pop_if(&b, NULL);
         nir_def *p = nir_if_phi(&b, c, one);
         acc = nir_fadd(&b, acc, p);
      }

      emit_frag_out(&b, nir_vec4(&b, acc, acc, acc, acc));
      return b;
   };

   for (const auto &tc : cases) {
      SCOPED_TRACE(tc.name);

      /* NIR-level invariants: fission runs, all phis remain scalar, and a
       * partial-mask 16x4 load only bridges its 2 read channels. */
      {
         nir_builder b = build_case(tc);
         nir_validate_shader(b.shader, "before vector fission");
         nir_validate_ssa_dominance(b.shader, "before vector fission");

         EXPECT_TRUE(agx_nir_opt_sink_frag_sample_uses(b.shader));
         nir_validate_shader(b.shader, "after vector fission");
         nir_validate_ssa_dominance(b.shader, "after vector fission");
         assert_all_phis_scalar(b.shader);

         unsigned nr_ifs = 0;
         unsigned nr_p1_phis = 0;
         foreach_list_typed(nir_cf_node, node, node, &b.impl->body) {
            if (node->type != nir_cf_node_if)
               continue;
            nr_ifs++;
            if (nr_ifs <= 2) {
               nir_block *merge = nir_cf_node_as_block(nir_cf_node_next(node));
               nir_foreach_phi(phi, merge) {
                  EXPECT_EQ(phi->def.num_components, 1u);
                  nr_p1_phis++;
               }
            }
         }
         EXPECT_EQ(nr_ifs, 4u);
         if (tc.mode == USE_TWO_VEC_LOADS_16X2)
            EXPECT_EQ(nr_p1_phis, 8u);
         else
            EXPECT_EQ(nr_p1_phis, 4u);

         NIR_PASS(_, b.shader, nir_opt_copy_prop);
         NIR_PASS(_, b.shader, nir_opt_dce);
         EXPECT_FALSE(agx_nir_opt_sink_frag_sample_uses(b.shader));
         ralloc_free(b.shader);
      }

      /* Full end-to-end AGX3B (G15S, G16G) and AGX3C (G17S) compilation. */
      const enum agx_chip chips[] = {
         AGX_CHIP_G15S,
         AGX_CHIP_G16G,
         AGX_CHIP_G17S,
      };
      for (enum agx_chip chip : chips) {
         nir_builder e2e = build_case(tc);
         e2e.shader->info.internal = false;
         NIR_PASS(_, e2e.shader, agx_nir_lower_texture);
         agx_preprocess_nir_native(e2e.shader, chip);
         struct agx_shader_key key = {};
         agx_device_key_set_target(&key.dev, chip);
         key.reserved_preamble = 16;
         key.has_scratch = true;
         key.no_stop = true;
         key.fs.nr_samples = 1;
         struct agx_shader_part part = {};
         ASSERT_TRUE(agx_compile_shader_nir(e2e.shader, &key, &part));
         ASSERT_NE(part.binary, nullptr);
         EXPECT_EQ(part.info.ra_spill_ops, 0u);
         free(part.binary);
         ralloc_free(e2e.shader);
      }
   }
}

/* Regression test: Phase-1a multi-split across two consecutive nested texture
 * `if`s refreshes dominance/liveness metadata between splits, preserves scalar
 * phis, and compiles end-to-end on G15S. */
TEST(SinkFragSampleUses, SplitMultipleNestedTexIfsRefreshesMetadata)
{
   auto build_multi_nested = []() {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "split_multi_nested");
      b.shader->info.io_lowered = true;

      nir_def *flags = nir_load_preamble(&b, 1, 32, .base = 0);
      nir_def *uv = nir_channels(&b, nir_load_frag_coord(&b), 0x3);
      nir_def *zero = nir_imm_float16(&b, 0.0);
      nir_def *one = nir_imm_float16(&b, 1.0);
      nir_def *d_cond = nir_ine_imm(&b, nir_iand_imm(&b, flags, 4), 0);

      nir_def *acc = zero;
      for (unsigned i = 0; i < 2; ++i) {
         nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, flags, 1u << i), 0));
         nir_def *t = emit_tex2d(&b, uv, 16, i);
         nir_def *tx = nir_channel(&b, t, 0);
         nir_def *ty = nir_channel(&b, t, 1);
         nir_push_if(&b, d_cond);
         nir_def *da = nir_fadd(&b, tx, ty);
         nir_push_else(&b, NULL);
         nir_def *db = nir_fmul(&b, tx, one);
         nir_pop_if(&b, NULL);
         nir_def *dec = nir_if_phi(&b, da, db);
         nir_push_else(&b, NULL);
         nir_pop_if(&b, NULL);
         nir_def *p = nir_if_phi(&b, dec, zero);
         acc = nir_fadd(&b, acc, p);
      }

      emit_frag_out(&b, nir_vec4(&b, acc, acc, acc, acc));
      return b;
   };

   {
      nir_builder b = build_multi_nested();
      nir_validate_shader(b.shader, "before multi nested");
      nir_validate_ssa_dominance(b.shader, "before multi nested");

      EXPECT_TRUE(agx_nir_opt_sink_frag_sample_uses(b.shader));
      nir_validate_shader(b.shader, "after multi nested");
      nir_validate_ssa_dominance(b.shader, "after multi nested");
      assert_all_phis_scalar(b.shader);

      unsigned flat_tex_ifs = 0;
      unsigned nested_cons_ifs = 0;
      foreach_list_typed(nir_cf_node, node, node, &b.impl->body) {
         if (node->type != nir_cf_node_if)
            continue;
         nir_if *nif = nir_cf_node_as_if(node);
         if (exec_list_is_singular(&nif->then_list)) {
            nir_foreach_instr(instr, nir_if_first_then_block(nif)) {
               if (instr->type == nir_instr_type_tex) {
                  flat_tex_ifs++;
                  break;
               }
            }
         } else {
            nested_cons_ifs++;
         }
      }
      EXPECT_EQ(flat_tex_ifs, 2u);
      EXPECT_EQ(nested_cons_ifs, 2u);
      EXPECT_FALSE(agx_nir_opt_sink_frag_sample_uses(b.shader));
      ralloc_free(b.shader);
   }

   {
      nir_builder e2e = build_multi_nested();
      e2e.shader->info.internal = false;
      NIR_PASS(_, e2e.shader, agx_nir_lower_texture);
      agx_preprocess_nir_native(e2e.shader, AGX_CHIP_G15S);
      struct agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, AGX_CHIP_G15S);
      key.reserved_preamble = 16;
      key.has_scratch = true;
      key.no_stop = true;
      key.fs.nr_samples = 1;
      struct agx_shader_part part = {};
      ASSERT_TRUE(agx_compile_shader_nir(e2e.shader, &key, &part));
      ASSERT_NE(part.binary, nullptr);
      EXPECT_EQ(part.info.ra_spill_ops, 0u);
      free(part.binary);
      ralloc_free(e2e.shader);
   }
}
