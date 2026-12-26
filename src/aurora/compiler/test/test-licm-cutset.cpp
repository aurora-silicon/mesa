/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <gtest/gtest.h>
#include "compiler/nir/nir_builder.h"
extern "C" {
#include "agx_compiler.h"
#include "agx_nir.h"
}

static nir_loop *
find_first_loop(nir_shader *s)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(s);
   foreach_list_typed(nir_cf_node, node, node, &impl->body) {
      if (node->type == nir_cf_node_loop)
         return nir_cf_node_as_loop(node);
   }
   return NULL;
}

static unsigned
count_loop_alu(nir_loop *loop, nir_op op)
{
   unsigned n = 0;
   nir_foreach_block_in_cf_node(block, &loop->cf_node) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_alu &&
             nir_instr_as_alu(instr)->op == op)
            n++;
      }
   }
   return n;
}

static unsigned
count_loop_intrinsics(nir_loop *loop, nir_intrinsic_op op)
{
   unsigned n = 0;
   nir_foreach_block_in_cf_node(block, &loop->cf_node) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic == op)
            n++;
      }
   }
   return n;
}

/* Create `n` live 32-bit values before a loop and consume them inside the loop
 * to place the shader in a chosen register-pressure tier (e.g. >64 halves so
 * general LICM_SPEC_ALL does not run, while leaving headroom below occ_max). */
static void
build_pressure_pads(nir_builder *b, nir_def *base, unsigned n, nir_def **out)
{
   for (unsigned i = 0; i < n; ++i)
      out[i] = nir_fadd_imm(b, base, (float)(i + 1));
}

static nir_def *
consume_pressure_pads(nir_builder *b, nir_def *acc, nir_def **pads, unsigned n)
{
   for (unsigned i = 0; i < n; ++i)
      acc = nir_fadd(b, acc, pads[i]);
   return acc;
}

/* High-ROI conditional-block pure ALU/SFU subgraph (HeavyMarch outer loop
 * if-guarded tan(cone_angle) pattern): >=12 ops + >=2 SFUs with 1 scalar
 * live-out hoists to the loop preheader within the shader's occupancy tier. */
TEST(LicmCutset, HoistsConditionalBlockHighRoiSfuSubgraph)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options, "cond_sfu");
   nir_def *lid = nir_load_local_invocation_id(&b);
   nir_def *rough = nir_u2f32(&b, nir_channel(&b, lid, 0));
   nir_def *cond_src = nir_channel(&b, lid, 1);
   nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);

   /* 36 live 32-bit values = 72 halves -> above 64-half LICM_SPEC_ALL cliff,
    * inside 88-half (t960) occupancy tier with 16 halves of headroom. */
   nir_def *pads[36];
   build_pressure_pads(&b, rough, 36, pads);

   nir_def *zero_i = nir_imm_int(&b, 0);
   nir_def *zero_f = nir_imm_float(&b, 0.0f);
   nir_block *pre = nir_cursor_current_block(b.cursor);
   nir_loop *loop = nir_push_loop(&b);
   nir_block *header = nir_loop_first_block(loop);

   nir_phi_instr *i_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&i_phi->instr, &i_phi->def, 1, 32);
   nir_phi_instr_add_src(i_phi, pre, zero_i);
   nir_def *idx = &i_phi->def;

   nir_phi_instr *acc_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&acc_phi->instr, &acc_phi->def, 1, 32);
   nir_phi_instr_add_src(acc_phi, pre, zero_f);
   nir_def *acc = &acc_phi->def;

   /* Top-tested break so body does not dominate exit. */
   nir_push_if(&b, nir_uge_imm(&b, idx, 3));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_def *cond = nir_ine_imm(&b, nir_iadd(&b, cond_src, idx), 0);
   nir_push_if(&b, cond);
   /* 14 pure loop-invariant ALU ops including frcp + fsqrt -> 1 scalar out! */
   nir_def *r2 = nir_fmul(&b, rough, rough);
   nir_def *r2c = nir_fmax(&b, r2, nir_imm_float(&b, 1e-4f));
   nir_def *r4 = nir_fmul(&b, r2c, r2c);
   nir_def *num = nir_fmul_imm(&b, r4, 0.5f);
   nir_def *den = nir_fmax(&b, nir_fadd(&b, nir_imm_float(&b, 1.0f), nir_fneg(&b, r4)),
                           nir_imm_float(&b, 1e-4f));
   nir_def *inv = nir_frcp(&b, den);
   nir_def *q = nir_fmul(&b, inv, num);
   nir_def *sq = nir_fsqrt(&b, q);
   nir_def *s2 = nir_fmul_imm(&b, sq, 2.0f);
   nir_def *s3 = nir_fmin(&b, s2, nir_imm_float(&b, 1.3962634f));
   nir_def *s4 = nir_fmul(&b, s3, s3);
   nir_def *cone = nir_ffma(&b, s4, nir_imm_float(&b, 0.333f), s3);
   nir_def *then_acc = nir_fadd(&b, acc, cone);
   nir_push_else(&b, NULL);
   nir_pop_if(&b, NULL);
   nir_def *merged_acc = nir_if_phi(&b, then_acc, acc);

   merged_acc = consume_pressure_pads(&b, merged_acc, pads, 36);
   nir_def *i_next = nir_iadd_imm(&b, idx, 1);

   nir_block *latch = nir_cursor_current_block(b.cursor);
   nir_phi_instr_add_src(i_phi, latch, i_next);
   nir_phi_instr_add_src(acc_phi, latch, merged_acc);
   nir_instr_insert(nir_before_block(header), &i_phi->instr);
   nir_instr_insert(nir_before_block(header), &acc_phi->instr);
   nir_pop_loop(&b, loop);

   nir_store_global(&b, acc, ptr, .align_mul = 4);
   nir_validate_shader(b.shader, "cond_sfu pre");

   EXPECT_TRUE(agx_nir_opt_licm(b.shader, 128, false));
   nir_validate_shader(b.shader, "cond_sfu post");

   nir_loop *post_loop = find_first_loop(b.shader);
   ASSERT_NE(post_loop, nullptr);
   /* Both SFUs (frcp, fsqrt) hoisted out of the conditional block & loop! */
   EXPECT_EQ(count_loop_alu(post_loop, nir_op_frcp), 0u);
   EXPECT_EQ(count_loop_alu(post_loop, nir_op_fsqrt), 0u);

   ralloc_free(b.shader);
}

/* Conditional blocks must NEVER hoist integer divisions (div-by-zero hazard)
 * or memory loads (OOB hazard on untaken paths). */
TEST(LicmCutset, RejectsImpureAndTrappingOpsInConditionalBlock)
{
   /* Case 1: Integer division inside conditional block. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options, "cond_idiv");
      nir_def *lid = nir_load_local_invocation_id(&b);
      nir_def *x = nir_channel(&b, lid, 0);
      nir_def *y = nir_channel(&b, lid, 1);
      nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);

      nir_def *pads[36];
      build_pressure_pads(&b, nir_u2f32(&b, x), 36, pads);

      nir_def *zero_i = nir_imm_int(&b, 0);
      nir_def *zero_f = nir_imm_float(&b, 0.0f);
      nir_block *pre = nir_cursor_current_block(b.cursor);
      nir_loop *loop = nir_push_loop(&b);
      nir_block *header = nir_loop_first_block(loop);

      nir_phi_instr *i_phi = nir_phi_instr_create(b.shader);
      nir_def_init(&i_phi->instr, &i_phi->def, 1, 32);
      nir_phi_instr_add_src(i_phi, pre, zero_i);
      nir_def *idx = &i_phi->def;

      nir_phi_instr *acc_phi = nir_phi_instr_create(b.shader);
      nir_def_init(&acc_phi->instr, &acc_phi->def, 1, 32);
      nir_phi_instr_add_src(acc_phi, pre, zero_f);
      nir_def *acc = &acc_phi->def;

      nir_push_if(&b, nir_uge_imm(&b, idx, 3));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      /* Guard ensures y != 0 before udiv! Hoisting udiv would trap/UB! */
      nir_push_if(&b, nir_ine_imm(&b, y, 0));
      nir_def *q = nir_udiv(&b, x, y);
      nir_def *qf = nir_u2f32(&b, q);
      for (unsigned k = 0; k < 12; ++k)
         qf = nir_fadd_imm(&b, qf, 1.0f);
      nir_def *then_acc = nir_fadd(&b, acc, qf);
      nir_push_else(&b, NULL);
      nir_pop_if(&b, NULL);
      nir_def *merged_acc = nir_if_phi(&b, then_acc, acc);

      merged_acc = consume_pressure_pads(&b, merged_acc, pads, 36);
      nir_def *i_next = nir_iadd_imm(&b, idx, 1);

      nir_block *latch = nir_cursor_current_block(b.cursor);
      nir_phi_instr_add_src(i_phi, latch, i_next);
      nir_phi_instr_add_src(acc_phi, latch, merged_acc);
      nir_instr_insert(nir_before_block(header), &i_phi->instr);
      nir_instr_insert(nir_before_block(header), &acc_phi->instr);
      nir_pop_loop(&b, loop);

      nir_store_global(&b, acc, ptr, .align_mul = 4);
      nir_validate_shader(b.shader, "cond_idiv pre");

      (void)agx_nir_opt_licm(b.shader, 128, false);
      nir_validate_shader(b.shader, "cond_idiv post");
      EXPECT_EQ(count_loop_alu(find_first_loop(b.shader), nir_op_udiv), 1u);
      ralloc_free(b.shader);
   }

   /* Case 2: Memory load inside conditional block. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options, "cond_load");
      nir_def *lid = nir_load_local_invocation_id(&b);
      nir_def *x = nir_channel(&b, lid, 0);
      nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);

      nir_def *pads[36];
      build_pressure_pads(&b, nir_u2f32(&b, x), 36, pads);

      nir_def *zero_i = nir_imm_int(&b, 0);
      nir_def *zero_f = nir_imm_float(&b, 0.0f);
      nir_block *pre = nir_cursor_current_block(b.cursor);
      nir_loop *loop = nir_push_loop(&b);
      nir_block *header = nir_loop_first_block(loop);

      nir_phi_instr *i_phi = nir_phi_instr_create(b.shader);
      nir_def_init(&i_phi->instr, &i_phi->def, 1, 32);
      nir_phi_instr_add_src(i_phi, pre, zero_i);
      nir_def *idx = &i_phi->def;

      nir_phi_instr *acc_phi = nir_phi_instr_create(b.shader);
      nir_def_init(&acc_phi->instr, &acc_phi->def, 1, 32);
      nir_phi_instr_add_src(acc_phi, pre, zero_f);
      nir_def *acc = &acc_phi->def;

      nir_push_if(&b, nir_uge_imm(&b, idx, 3));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_push_if(&b, nir_ult_imm(&b, x, 16));
      nir_def *ld = nir_load_global_constant(
         &b, 1, 32, ptr,
         .access = (enum gl_access_qualifier)(ACCESS_CAN_SPECULATE |
                                              ACCESS_NON_WRITEABLE));
      nir_def *v = nir_frcp(&b, nir_fsqrt(&b, ld));
      for (unsigned k = 0; k < 12; ++k)
         v = nir_fadd_imm(&b, v, 1.0f);
      nir_def *then_acc = nir_fadd(&b, acc, v);
      nir_push_else(&b, NULL);
      nir_pop_if(&b, NULL);
      nir_def *merged_acc = nir_if_phi(&b, then_acc, acc);

      merged_acc = consume_pressure_pads(&b, merged_acc, pads, 36);
      nir_def *i_next = nir_iadd_imm(&b, idx, 1);

      nir_block *latch = nir_cursor_current_block(b.cursor);
      nir_phi_instr_add_src(i_phi, latch, i_next);
      nir_phi_instr_add_src(acc_phi, latch, merged_acc);
      nir_instr_insert(nir_before_block(header), &i_phi->instr);
      nir_instr_insert(nir_before_block(header), &acc_phi->instr);
      nir_pop_loop(&b, loop);

      nir_store_global(&b, acc, ptr, .align_mul = 4);
      nir_validate_shader(b.shader, "cond_load pre");

      (void)agx_nir_opt_licm(b.shader, 128, false);
      nir_validate_shader(b.shader, "cond_load post");
      EXPECT_EQ(count_loop_intrinsics(find_first_loop(b.shader),
                                      nir_intrinsic_load_global_constant),
                1u);
      EXPECT_EQ(count_loop_alu(find_first_loop(b.shader), nir_op_frcp), 1u);
      EXPECT_EQ(count_loop_alu(find_first_loop(b.shader), nir_op_fsqrt), 1u);
      ralloc_free(b.shader);
   }
}

/* Conditional-block cut-set with >6 escaping scalars must be rejected to keep
 * live-through register pressure bounded. */
TEST(LicmCutset, RejectsWideCutSetExceedingOutputBudget)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options, "wide");
   nir_def *lid = nir_load_local_invocation_id(&b);
   nir_def *x = nir_u2f32(&b, nir_channel(&b, lid, 0));
   nir_def *cond_src = nir_channel(&b, lid, 1);
   nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);

   nir_def *pads[36];
   build_pressure_pads(&b, x, 36, pads);

   nir_def *zero_i = nir_imm_int(&b, 0);
   nir_def *zero_f = nir_imm_float(&b, 0.0f);
   nir_block *pre = nir_cursor_current_block(b.cursor);
   nir_loop *loop = nir_push_loop(&b);
   nir_block *header = nir_loop_first_block(loop);

   nir_phi_instr *i_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&i_phi->instr, &i_phi->def, 1, 32);
   nir_phi_instr_add_src(i_phi, pre, zero_i);
   nir_def *idx = &i_phi->def;

   nir_phi_instr *acc_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&acc_phi->instr, &acc_phi->def, 1, 32);
   nir_phi_instr_add_src(acc_phi, pre, zero_f);
   nir_def *acc = &acc_phi->def;

   nir_push_if(&b, nir_uge_imm(&b, idx, 3));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_push_if(&b, nir_ine_imm(&b, nir_iadd(&b, cond_src, idx), 0));
   /* 8 escaping SFU outputs -> exceeds <=6 scalar conditional cut-set budget! */
   nir_def *v = nir_frcp(&b, x);
   nir_def *t = acc;
   for (unsigned k = 0; k < 8; ++k) {
      v = nir_frsq(&b, nir_fadd_imm(&b, v, (float)(k + 1)));
      t = nir_ffma(&b, t, v, nir_u2f32(&b, idx));
   }
   nir_push_else(&b, NULL);
   nir_pop_if(&b, NULL);
   nir_def *merged_acc = nir_if_phi(&b, t, acc);

   merged_acc = consume_pressure_pads(&b, merged_acc, pads, 36);
   nir_def *i_next = nir_iadd_imm(&b, idx, 1);

   nir_block *latch = nir_cursor_current_block(b.cursor);
   nir_phi_instr_add_src(i_phi, latch, i_next);
   nir_phi_instr_add_src(acc_phi, latch, merged_acc);
   nir_instr_insert(nir_before_block(header), &i_phi->instr);
   nir_instr_insert(nir_before_block(header), &acc_phi->instr);
   nir_pop_loop(&b, loop);

   nir_store_global(&b, acc, ptr, .align_mul = 4);
   nir_validate_shader(b.shader, "wide pre");

   /* Full 8-output chain cannot hoist as a conditional cut-set (at most two
    * 2-SFU prefixes across the 2 rounds within budget, i.e. <=3 frsq). Verify
    * occupancy is preserved and at least 5 of the 8 frsq ops remain unhoisted. */
   (void)agx_nir_opt_licm(b.shader, 128, false);
   nir_validate_shader(b.shader, "wide post");
   EXPECT_GE(count_loop_alu(find_first_loop(b.shader), nir_op_frsq), 5u);

   ralloc_free(b.shader);
}

/* Direct-body rsqrt whose eight products are too wide to hoist (8 escaping
 * scalars, +14 net halves): the bare rsqrt alone replaces its live-through
 * input with its live-through result (net 0 halves), so it leaves the loop
 * while every product stays inside. */
static void
check_bare_sfu_closure(bool input_live_in_loop, bool expect_hoist)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options, "bare_sfu");
   nir_def *lid = nir_load_local_invocation_id(&b);
   nir_def *x = nir_u2f32(&b, nir_channel(&b, lid, 0));
   nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);

   nir_def *pads[36];
   build_pressure_pads(&b, x, 36, pads);

   nir_def *v[8];
   for (unsigned k = 0; k < 8; ++k)
      v[k] = nir_fadd_imm(&b, nir_fmul_imm(&b, x, 0.25f * (k + 2)), 0.5f);
   nir_def *len2 = nir_fadd_imm(&b, nir_fmul(&b, x, x), 1.0f);

   nir_def *zero_i = nir_imm_int(&b, 0);
   nir_def *zero_f = nir_imm_float(&b, 0.0f);
   nir_block *pre = nir_cursor_current_block(b.cursor);
   nir_loop *loop = nir_push_loop(&b);
   nir_block *header = nir_loop_first_block(loop);

   nir_phi_instr *i_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&i_phi->instr, &i_phi->def, 1, 32);
   nir_phi_instr_add_src(i_phi, pre, zero_i);
   nir_def *idx = &i_phi->def;

   nir_phi_instr *acc_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&acc_phi->instr, &acc_phi->def, 1, 32);
   nir_phi_instr_add_src(acc_phi, pre, zero_f);
   nir_def *acc = &acc_phi->def;

   nir_push_if(&b, nir_uge_imm(&b, idx, 3));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_def *idxf = nir_u2f32(&b, idx);
   nir_def *inv_len = nir_frsq(&b, len2);
   nir_def *sum = acc;
   for (unsigned k = 0; k < 8; ++k) {
      /* Each v[k] also feeds iteration-varying math, so it stays live in the
       * loop whether or not its normalized product is hoisted. */
      sum = nir_ffma(&b, nir_fmul(&b, v[k], inv_len), idxf, sum);
      sum = nir_ffma(&b, v[k], idxf, sum);
   }
   if (input_live_in_loop)
      sum = nir_ffma(&b, len2, idxf, sum);
   sum = consume_pressure_pads(&b, sum, pads, 36);
   nir_def *i_next = nir_iadd_imm(&b, idx, 1);

   nir_block *latch = nir_cursor_current_block(b.cursor);
   nir_phi_instr_add_src(i_phi, latch, i_next);
   nir_phi_instr_add_src(acc_phi, latch, sum);
   nir_instr_insert(nir_before_block(header), &i_phi->instr);
   nir_instr_insert(nir_before_block(header), &acc_phi->instr);
   nir_pop_loop(&b, loop);

   nir_store_global(&b, acc, ptr, .align_mul = 4);
   nir_validate_shader(b.shader, "bare_sfu pre");

   const bool progress = agx_nir_opt_licm(b.shader, 128, false);
   if (expect_hoist)
      EXPECT_TRUE(progress);
   nir_validate_shader(b.shader, "bare_sfu post");

   nir_loop *post_loop = find_first_loop(b.shader);
   ASSERT_NE(post_loop, nullptr);
   EXPECT_EQ(count_loop_alu(post_loop, nir_op_frsq), expect_hoist ? 0u : 1u);
   /* The products themselves never leave the loop. */
   EXPECT_EQ(count_loop_alu(post_loop, nir_op_fmul), 8u);

   ralloc_free(b.shader);
}

TEST(LicmCutset, HoistsPressureNeutralBareSfuClosure)
{
   check_bare_sfu_closure(false, true);
}

/* If the rsqrt's input is also read later in the loop, hoisting the bare rsqrt
 * adds a live-through result without freeing anything (+2 net halves), so the
 * pressure-neutral fallback must not fire. */
TEST(LicmCutset, KeepsBareSfuClosureThatAddsLiveHalves)
{
   check_bare_sfu_closure(true, false);
}

/* Direct-body speculatable load_constant_agx chain (VolFogMain Loop4 pattern)
 * hoists out of a high-pressure loop while staying within the occupancy tier. */
TEST(LicmCutset, HoistsDirectBodySpeculatableConstLoadChain)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options, "volfog_ld");
   nir_def *lid = nir_load_local_invocation_id(&b);
   nir_def *x = nir_u2f32(&b, nir_channel(&b, lid, 0));
   nir_def *desc = nir_load_preamble(&b, 4, 32, .base = 0);
   nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 8);

   nir_def *pads[36];
   build_pressure_pads(&b, x, 36, pads);

   nir_def *zero_i = nir_imm_int(&b, 0);
   nir_def *zero_f = nir_imm_float(&b, 0.0f);
   nir_block *pre = nir_cursor_current_block(b.cursor);
   nir_loop *loop = nir_push_loop(&b);
   nir_block *header = nir_loop_first_block(loop);

   nir_phi_instr *i_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&i_phi->instr, &i_phi->def, 1, 32);
   nir_phi_instr_add_src(i_phi, pre, zero_i);
   nir_def *idx = &i_phi->def;

   nir_phi_instr *acc_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&acc_phi->instr, &acc_phi->def, 1, 32);
   nir_phi_instr_add_src(acc_phi, pre, zero_f);
   nir_def *acc = &acc_phi->def;

   /* Top-tested exit so direct body does not dominate exit. */
   nir_push_if(&b, nir_uge_imm(&b, idx, 8));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   /* VolFogMain Loop4 pattern: ult + 2*bcsel + pack_64 + load_constant_agx. */
   nir_def *ok = nir_ult(&b, nir_imm_int(&b, 0x40), nir_channel(&b, desc, 2));
   nir_def *hi = nir_bcsel(&b, ok, nir_channel(&b, desc, 1), nir_imm_int(&b, 1));
   nir_def *lo = nir_bcsel(&b, ok, nir_channel(&b, desc, 0), nir_imm_int(&b, 0));
   nir_def *addr = nir_pack_64_2x32_split(&b, lo, hi);
   nir_def *cval = nir_load_constant_agx(
      &b, 1, 32, addr, nir_imm_int(&b, 5),
      .access = (enum gl_access_qualifier)(ACCESS_CAN_SPECULATE |
                                           ACCESS_NON_WRITEABLE),
      .base = 524290, .format = PIPE_FORMAT_R32_UINT);

   nir_def *next_acc = nir_fmin(&b, acc, cval);
   next_acc = consume_pressure_pads(&b, next_acc, pads, 36);
   nir_def *i_next = nir_iadd_imm(&b, idx, 1);

   nir_block *latch = nir_cursor_current_block(b.cursor);
   nir_phi_instr_add_src(i_phi, latch, i_next);
   nir_phi_instr_add_src(acc_phi, latch, next_acc);
   nir_instr_insert(nir_before_block(header), &i_phi->instr);
   nir_instr_insert(nir_before_block(header), &acc_phi->instr);
   nir_pop_loop(&b, loop);

   nir_store_global(&b, acc, ptr, .align_mul = 4);
   nir_validate_shader(b.shader, "volfog_ld pre");

   EXPECT_TRUE(agx_nir_opt_licm(b.shader, 128, false));
   nir_validate_shader(b.shader, "volfog_ld post");

   nir_loop *post_loop = find_first_loop(b.shader);
   ASSERT_NE(post_loop, nullptr);
   EXPECT_EQ(count_loop_intrinsics(post_loop, nir_intrinsic_load_constant_agx),
             0u);

   ralloc_free(b.shader);
}

static void
check_occupancy_cliff(unsigned nr_pads, bool expect_hoist)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options, "occ_cap");
   nir_def *lid = nir_load_local_invocation_id(&b);
   nir_def *rough = nir_u2f32(&b, nir_channel(&b, lid, 0));
   nir_def *cond_src = nir_channel(&b, lid, 1);
   nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);

   nir_def *pads[48];
   build_pressure_pads(&b, rough, nr_pads, pads);

   nir_def *zero_i = nir_imm_int(&b, 0);
   nir_def *zero_f = nir_imm_float(&b, 0.0f);
   nir_def *trip = nir_imm_int(&b, 3);
   nir_block *pre = nir_cursor_current_block(b.cursor);
   nir_loop *loop = nir_push_loop(&b);
   nir_block *header = nir_loop_first_block(loop);

   nir_phi_instr *i_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&i_phi->instr, &i_phi->def, 1, 32);
   nir_phi_instr_add_src(i_phi, pre, zero_i);
   nir_def *idx = &i_phi->def;

   nir_phi_instr *acc_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&acc_phi->instr, &acc_phi->def, 1, 32);
   nir_phi_instr_add_src(acc_phi, pre, zero_f);
   nir_def *acc = &acc_phi->def;

   nir_push_if(&b, nir_uge(&b, idx, trip));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_push_if(&b, nir_ine_imm(&b, nir_iadd(&b, cond_src, idx), 0));
   nir_def *v = nir_frcp(&b, rough);
   v = nir_fsqrt(&b, nir_fmax(&b, v, nir_imm_float(&b, 1e-4f)));
   for (unsigned k = 0; k < 12; ++k)
      v = nir_fadd_imm(&b, v, 1.0f);
   nir_def *then_acc = nir_fadd(&b, acc, v);
   nir_push_else(&b, NULL);
   /* Peak-pressure sibling branch: 2 local temporaries live simultaneously. */
   nir_def *e0 = nir_fadd(&b, acc, nir_u2f32(&b, idx));
   nir_def *e1 = nir_fmul(&b, e0, nir_u2f32(&b, nir_iadd(&b, cond_src, idx)));
   nir_def *else_acc = nir_ffma(&b, e0, e1, acc);
   nir_pop_if(&b, NULL);
   nir_def *merged_acc = nir_if_phi(&b, then_acc, else_acc);

   /* Keep `rough` live across loop so hoisting `v` cannot free `rough`! */
   merged_acc = nir_fadd(&b, merged_acc, rough);
   merged_acc = consume_pressure_pads(&b, merged_acc, pads, nr_pads);
   nir_def *i_next = nir_iadd_imm(&b, idx, 1);

   nir_block *latch = nir_cursor_current_block(b.cursor);
   nir_phi_instr_add_src(i_phi, latch, i_next);
   nir_phi_instr_add_src(acc_phi, latch, merged_acc);
   nir_instr_insert(nir_before_block(header), &i_phi->instr);
   nir_instr_insert(nir_before_block(header), &acc_phi->instr);
   nir_pop_loop(&b, loop);

   nir_store_global(&b, acc, ptr, .align_mul = 4);
   nir_validate_shader(b.shader, "occ_cap pre");

   (void)agx_nir_opt_licm(b.shader, 128, false);
   nir_validate_shader(b.shader, "occ_cap post");

   nir_loop *post_loop = find_first_loop(b.shader);
   ASSERT_NE(post_loop, nullptr);
   EXPECT_EQ(count_loop_alu(post_loop, nir_op_frcp), expect_hoist ? 0u : 1u);
   EXPECT_EQ(count_loop_alu(post_loop, nir_op_fsqrt), expect_hoist ? 0u : 1u);

   ralloc_free(b.shader);
}

/* Strictly respects the register/occupancy ceiling: at 44 pads the else branch
 * peaks at 102 halves (aligned 104 = 1024-thread cliff) so hoisting `v` across
 * it would cross to 112 halves (896 threads) and MUST be rejected even with
 * budget=128; at 43 pads peak goes 100 -> 102 (aligned 104 <= 104) and hoists! */
TEST(LicmCutset, RespectsOccupancyCeiling)
{
   check_occupancy_cliff(44, false);
   check_occupancy_cliff(43, true);
}

/* Conditional-block bounds-checked speculatable load_constant_agx chain
 * (VolFogMain Loop4 inside `if (in_range)`): safe to hoist out of the loop
 * with a tiny 1-scalar live-out footprint. */
TEST(LicmCutset, HoistsConditionalSpeculatableLoadConstantAgx)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options, "cond_cbv");
   nir_def *lid = nir_load_local_invocation_id(&b);
   nir_def *x = nir_u2f32(&b, nir_channel(&b, lid, 0));
   nir_def *cond_src = nir_channel(&b, lid, 1);
   nir_def *desc = nir_load_preamble(&b, 4, 32, .base = 0);
   nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 8);

   nir_def *pads[36];
   build_pressure_pads(&b, x, 36, pads);

   nir_def *zero_i = nir_imm_int(&b, 0);
   nir_def *zero_f = nir_imm_float(&b, 0.0f);
   nir_block *pre = nir_cursor_current_block(b.cursor);
   nir_loop *loop = nir_push_loop(&b);
   nir_block *header = nir_loop_first_block(loop);

   nir_phi_instr *i_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&i_phi->instr, &i_phi->def, 1, 32);
   nir_phi_instr_add_src(i_phi, pre, zero_i);
   nir_def *idx = &i_phi->def;

   nir_phi_instr *acc_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&acc_phi->instr, &acc_phi->def, 1, 32);
   nir_phi_instr_add_src(acc_phi, pre, zero_f);
   nir_def *acc = &acc_phi->def;

   nir_push_if(&b, nir_uge_imm(&b, idx, 8));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_push_if(&b, nir_ine_imm(&b, nir_iadd(&b, cond_src, idx), 0));
   nir_def *ok = nir_ult(&b, nir_imm_int(&b, 0x40), nir_channel(&b, desc, 2));
   nir_def *hi = nir_bcsel(&b, ok, nir_channel(&b, desc, 1), nir_imm_int(&b, 1));
   nir_def *lo = nir_bcsel(&b, ok, nir_channel(&b, desc, 0), nir_imm_int(&b, 0));
   nir_def *addr = nir_pack_64_2x32_split(&b, lo, hi);
   nir_def *cval = nir_load_constant_agx(
      &b, 1, 32, addr, nir_imm_int(&b, 5),
      .access = (enum gl_access_qualifier)(ACCESS_CAN_SPECULATE |
                                           ACCESS_NON_WRITEABLE),
      .base = 524290, .format = PIPE_FORMAT_R32_UINT);
   nir_def *then_acc = nir_fmin(&b, acc, cval);
   nir_push_else(&b, NULL);
   nir_pop_if(&b, NULL);
   nir_def *merged_acc = nir_if_phi(&b, then_acc, acc);

   merged_acc = consume_pressure_pads(&b, merged_acc, pads, 36);
   nir_def *i_next = nir_iadd_imm(&b, idx, 1);

   nir_block *latch = nir_cursor_current_block(b.cursor);
   nir_phi_instr_add_src(i_phi, latch, i_next);
   nir_phi_instr_add_src(acc_phi, latch, merged_acc);
   nir_instr_insert(nir_before_block(header), &i_phi->instr);
   nir_instr_insert(nir_before_block(header), &acc_phi->instr);
   nir_pop_loop(&b, loop);

   nir_store_global(&b, acc, ptr, .align_mul = 4);
   nir_validate_shader(b.shader, "cond_cbv pre");

   EXPECT_TRUE(agx_nir_opt_licm(b.shader, 128, false));
   nir_validate_shader(b.shader, "cond_cbv post");

   nir_loop *post_loop = find_first_loop(b.shader);
   ASSERT_NE(post_loop, nullptr);
   EXPECT_EQ(count_loop_intrinsics(post_loop, nir_intrinsic_load_constant_agx),
             0u);
   ralloc_free(b.shader);
}

/* Conditional-block 0-SFU ALU that increases live-through register pressure
 * (TileLight2L Loop0 pattern) must NOT hoist so tight loops cannot spill. */
TEST(LicmCutset, RejectsConditionalZeroSfuWithPositiveNetHalves)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options, "cond_nosfu");
   nir_def *lid = nir_load_local_invocation_id(&b);
   nir_def *x = nir_u2f32(&b, nir_channel(&b, lid, 0));
   nir_def *y = nir_u2f32(&b, nir_channel(&b, lid, 1));
   nir_def *cond_src = nir_channel(&b, lid, 2);
   nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);

   nir_def *pads[36];
   build_pressure_pads(&b, x, 36, pads);

   nir_def *zero_i = nir_imm_int(&b, 0);
   nir_def *zero_f = nir_imm_float(&b, 0.0f);
   nir_block *pre = nir_cursor_current_block(b.cursor);
   nir_loop *loop = nir_push_loop(&b);
   nir_block *header = nir_loop_first_block(loop);

   nir_phi_instr *i_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&i_phi->instr, &i_phi->def, 1, 32);
   nir_phi_instr_add_src(i_phi, pre, zero_i);
   nir_def *idx = &i_phi->def;

   nir_phi_instr *acc_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&acc_phi->instr, &acc_phi->def, 1, 32);
   nir_phi_instr_add_src(acc_phi, pre, zero_f);
   nir_def *acc = &acc_phi->def;

   nir_push_if(&b, nir_uge_imm(&b, idx, 8));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_push_if(&b, nir_ine_imm(&b, nir_iadd(&b, cond_src, idx), 0));
   /* 15 pure 0-SFU ALU ops producing 3 escaping outputs (+6 net halves since x,y
    * remain live outside). Must NOT hoist! */
   nir_def *a = nir_ffma(&b, x, y, nir_imm_float(&b, 1.0f));
   nir_def *c = nir_ffma(&b, y, x, nir_imm_float(&b, 2.0f));
   nir_def *d = nir_fadd(&b, a, c);
   for (unsigned k = 0; k < 4; ++k) {
      a = nir_ffma(&b, a, d, nir_imm_float(&b, (float)k));
      c = nir_ffma(&b, c, d, nir_imm_float(&b, (float)(k + 1)));
      d = nir_fadd(&b, a, c);
   }
   nir_def *then_acc = nir_ffma(&b, acc, a, nir_fadd(&b, c, d));
   nir_push_else(&b, NULL);
   nir_pop_if(&b, NULL);
   nir_def *merged_acc = nir_if_phi(&b, then_acc, acc);

   /* Keep x and y live across loop so hoisting (a, c, d) adds +6 net halves. */
   merged_acc = nir_fadd(&b, merged_acc, nir_fadd(&b, x, y));
   merged_acc = consume_pressure_pads(&b, merged_acc, pads, 36);
   nir_def *i_next = nir_iadd_imm(&b, idx, 1);

   nir_block *latch = nir_cursor_current_block(b.cursor);
   nir_phi_instr_add_src(i_phi, latch, i_next);
   nir_phi_instr_add_src(acc_phi, latch, merged_acc);
   nir_instr_insert(nir_before_block(header), &i_phi->instr);
   nir_instr_insert(nir_before_block(header), &acc_phi->instr);
   nir_pop_loop(&b, loop);

   nir_store_global(&b, acc, ptr, .align_mul = 4);
   nir_validate_shader(b.shader, "cond_nosfu pre");

   unsigned ffma_before = count_loop_alu(find_first_loop(b.shader), nir_op_ffma);
   (void)agx_nir_opt_licm(b.shader, 128, false);
   nir_validate_shader(b.shader, "cond_nosfu post");
   EXPECT_EQ(count_loop_alu(find_first_loop(b.shader), nir_op_ffma), ffma_before);
   ralloc_free(b.shader);
}

/* AGX3B does not reserve AGX3C's 16-half low CEM scratch bank at the bottom
 * of the register file (it accounts for cube scratch via the register budget
 * ceiling instead). Verify a cubemap shader whose loop sits at the 104-half
 * 1024-thread ceiling hoists on AGX3B while AGX3C still charges
 * AGX3C_CEM_LOW_SCRATCH_END and rejects the hoist. */
TEST(LicmCutset, Agx3BCubeDoesNotChargeAgx3CLowCemScratchReserve)
{
   auto run_cube_case = [](enum agx_isa_encoding enc) -> bool {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "cube_cem_reserve");
      nir_def *lid = nir_load_local_invocation_id(&b);
      nir_def *rough = nir_u2f32(&b, nir_channel(&b, lid, 0));
      nir_def *cond_src = nir_channel(&b, lid, 1);
      nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);

      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 1);
      tex->op = nir_texop_tex;
      tex->sampler_dim = GLSL_SAMPLER_DIM_CUBE;
      tex->dest_type = nir_type_float32;
      tex->coord_components = 3;
      tex->texture_index = 0;
      tex->sampler_index = 0;
      tex->src[0] = nir_tex_src_for_ssa(
         nir_tex_src_coord, nir_vec3(&b, rough, rough, rough));
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(&b, &tex->instr);
      nir_def *cube_bias = nir_channel(&b, &tex->def, 0);

      /* 40 pads + cube_bias puts base_peak at 96h, post_peak at 98h:
       * - AGX3B (reserve=1): base 97->104, post 99->104 <= 104 -> hoists.
       * - AGX3C (reserve=16): base 112->112, post 114->120 > 112 -> rejects. */
      const unsigned nr_pads = 40;
      nir_def *pads[48];
      build_pressure_pads(&b, rough, nr_pads, pads);

      nir_def *zero_i = nir_imm_int(&b, 0);
      nir_def *zero_f = nir_imm_float(&b, 0.0f);
      nir_def *trip = nir_imm_int(&b, 3);
      nir_block *pre = nir_cursor_current_block(b.cursor);
      nir_loop *loop = nir_push_loop(&b);
      nir_block *header = nir_loop_first_block(loop);

      nir_phi_instr *i_phi = nir_phi_instr_create(b.shader);
      nir_def_init(&i_phi->instr, &i_phi->def, 1, 32);
      nir_phi_instr_add_src(i_phi, pre, zero_i);
      nir_def *idx = &i_phi->def;

      nir_phi_instr *acc_phi = nir_phi_instr_create(b.shader);
      nir_def_init(&acc_phi->instr, &acc_phi->def, 1, 32);
      nir_phi_instr_add_src(acc_phi, pre, zero_f);
      nir_def *acc = &acc_phi->def;

      nir_push_if(&b, nir_uge(&b, idx, trip));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_push_if(&b, nir_ine_imm(&b, nir_iadd(&b, cond_src, idx), 0));
      nir_def *v = nir_frcp(&b, rough);
      v = nir_fsqrt(&b, nir_fmax(&b, v, nir_imm_float(&b, 1e-4f)));
      for (unsigned k = 0; k < 12; ++k)
         v = nir_fadd_imm(&b, v, 1.0f);
      nir_def *then_acc = nir_fadd(&b, acc, v);
      nir_push_else(&b, NULL);
      nir_def *e0 = nir_fadd(&b, acc, nir_u2f32(&b, idx));
      nir_def *e1 = nir_fmul(&b, e0, nir_u2f32(&b, nir_iadd(&b, cond_src, idx)));
      nir_def *else_acc = nir_ffma(&b, e0, e1, acc);
      nir_pop_if(&b, NULL);
      nir_def *merged_acc = nir_if_phi(&b, then_acc, else_acc);

      merged_acc = nir_fadd(&b, merged_acc, rough);
      merged_acc = consume_pressure_pads(&b, merged_acc, pads, nr_pads);
      nir_def *i_next = nir_iadd_imm(&b, idx, 1);

      nir_block *latch = nir_cursor_current_block(b.cursor);
      nir_phi_instr_add_src(i_phi, latch, i_next);
      nir_phi_instr_add_src(acc_phi, latch, merged_acc);
      nir_instr_insert(nir_before_block(header), &i_phi->instr);
      nir_instr_insert(nir_before_block(header), &acc_phi->instr);
      nir_pop_loop(&b, loop);

      nir_store_global(&b, nir_fadd(&b, acc, cube_bias), ptr, .align_mul = 4);
      nir_validate_shader(b.shader, "cube_cem_reserve pre");

      (void)agx_nir_opt_licm_for_encoding(b.shader, enc, 160, false);
      nir_validate_shader(b.shader, "cube_cem_reserve post");

      nir_loop *post_loop = find_first_loop(b.shader);
      bool hoisted = post_loop && count_loop_alu(post_loop, nir_op_frcp) == 0u &&
                     count_loop_alu(post_loop, nir_op_fsqrt) == 0u;
      ralloc_free(b.shader);
      return hoisted;
   };

   EXPECT_TRUE(run_cube_case(AGX_ISA_ENCODING_AGX3B));
   EXPECT_FALSE(run_cube_case(AGX_ISA_ENCODING_AGX3C));
}

/* A light loop reads its records through buffer descriptors from a bindless
 * heap. The descriptors do not change in the loop. */
struct descriptor_loop {
   enum agx_isa_encoding encoding = AGX_ISA_ENCODING_AGX3C;
   /* 32-bit values that are live together before the loop only, and values that
    * are live through the loop. */
   unsigned peak_pads = 56, loop_pads = 28;
   /* Descriptors loaded by every full iteration, and descriptors loaded under
    * `if_depth` nested ifs. */
   unsigned direct = 0, nested = 1, if_depth = 1;
   unsigned access = ACCESS_CAN_SPECULATE | ACCESS_BUFFER_DESCRIPTOR_AGX |
                     ACCESS_BUFFER_BINDING_AGX;
   /* The descriptor index depends on the loop counter. */
   bool varying = false;
   /* The loop can end the fragment. */
   bool terminate = false;
   /* Load the descriptor with a raw 64-bit address. */
   bool raw_address = false;
};

struct descriptor_loop_result {
   unsigned direct_in_loop, nested_in_loop;
   unsigned descriptors, records_in_loop;
};

/* The load's base index tells the two kinds of descriptors apart. */
#define DIRECT_BASE 2
#define NESTED_BASE 18

static nir_def *
read_light_record(nir_builder *b, const struct descriptor_loop *p,
                  nir_def *heap, nir_def *heap_index, nir_def *light,
                  unsigned slot, int base)
{
   nir_def *index = nir_iadd_imm(b, heap_index, 12 + slot);
   if (p->varying)
      index = nir_iadd(b, index, light);
   index = nir_umin(b, index, nir_imm_int(b, 999999));

   const enum gl_access_qualifier access = (enum gl_access_qualifier)p->access;
   nir_def *desc;
   if (p->raw_address) {
      nir_def *addr =
         nir_iadd(b, heap, nir_u2u64(b, nir_ishl_imm(b, index, 5)));
      desc = nir_load_global_constant(b, 4, 32, addr, .access = access,
                                      .align_mul = 16);
   } else {
      desc = nir_load_constant_agx(b, 4, 32, heap, nir_ishl_imm(b, index, 1),
                                   .access = access, .base = base,
                                   .format = PIPE_FORMAT_R32_UINT);
   }

   nir_def *address = nir_pack_64_2x32_split(b, nir_channel(b, desc, 0),
                                             nir_channel(b, desc, 1));
   nir_def *offset = nir_iadd_imm(b, nir_imul_imm(b, light, 144), 16);
   nir_def *record = nir_load_agx(
      b, 1, 32, address, offset,
      .access = (enum gl_access_qualifier)(ACCESS_NON_WRITEABLE |
                                           ACCESS_CAN_REORDER |
                                           ACCESS_CAN_SPECULATE |
                                           ACCESS_ROBUST_PER_ELEMENT),
      .base = 8, .format = PIPE_FORMAT_R32_UINT);
   nir_def *limit =
      nir_usub_sat(b, nir_channel(b, desc, 2), nir_imm_int(b, 3));
   return nir_bcsel(b, nir_ult(b, offset, limit), record, nir_imm_int(b, 0));
}

/* Every definition comes before its uses. */
static void
expect_defs_before_uses(nir_shader *s)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(s);
   nir_metadata_require(impl, nir_metadata_block_index |
                                 nir_metadata_dominance);
   nir_index_instrs(impl);
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_phi)
            continue;
         nir_foreach_src(
            instr,
            [](nir_src *src, void *data) {
               nir_instr *use = (nir_instr *)data;
               nir_instr *def = nir_def_instr(src->ssa);
               EXPECT_TRUE(def->block == use->block
                              ? def->index < use->index
                              : nir_block_dominates(def->block, use->block));
               return true;
            },
            instr);
      }
   }
}

static struct descriptor_loop_result
run_descriptor_loop(const struct descriptor_loop &p)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "descriptor_loop");
   nir_def *coord = nir_u2u32(&b, nir_load_pixel_coord(&b));
   nir_def *x = nir_u2f32(&b, nir_channel(&b, coord, 0));
   nir_def *heap_index = nir_channel(&b, coord, 1);
   nir_def *heap = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 4);

   nir_def *pads[128];
   assert(p.loop_pads + p.peak_pads <= ARRAY_SIZE(pads));
   build_pressure_pads(&b, x, p.loop_pads + p.peak_pads, pads);
   nir_def *sum =
      consume_pressure_pads(&b, x, pads + p.loop_pads, p.peak_pads);

   nir_def *zero = nir_imm_int(&b, 0);
   nir_block *pre = nir_cursor_current_block(b.cursor);
   nir_loop *loop = nir_push_loop(&b);
   nir_block *header = nir_loop_first_block(loop);

   nir_phi_instr *light_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&light_phi->instr, &light_phi->def, 1, 32);
   nir_phi_instr_add_src(light_phi, pre, zero);
   nir_def *light = &light_phi->def;

   nir_phi_instr *acc_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&acc_phi->instr, &acc_phi->def, 1, 32);
   nir_phi_instr_add_src(acc_phi, pre, zero);
   nir_def *acc = &acc_phi->def;

   /* Top-tested break so the body does not dominate the exit. */
   nir_push_if(&b, nir_uge_imm(&b, light, 8));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   if (p.terminate)
      nir_terminate_if(&b, nir_ieq_imm(&b, nir_iadd(&b, light, heap_index), 77));

   nir_def *next = acc;
   for (unsigned d = 0; d < p.direct; ++d) {
      next = nir_fadd(&b, next,
                      read_light_record(&b, &p, heap, heap_index, light, d,
                                        DIRECT_BASE));
   }

   if (p.nested) {
      nir_def *skipped = next;
      for (unsigned k = 0; k < p.if_depth; ++k) {
         nir_def *bits = nir_iadd(&b, light, heap_index);
         nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, bits, 1u << k), 0));
      }
      for (unsigned d = 0; d < p.nested; ++d) {
         next = nir_fadd(&b, next,
                         read_light_record(&b, &p, heap, heap_index, light,
                                           p.direct + d, NESTED_BASE));
      }
      for (unsigned k = 0; k < p.if_depth; ++k) {
         nir_pop_if(&b, NULL);
         next = nir_if_phi(&b, next, skipped);
      }
   }

   next = consume_pressure_pads(&b, next, pads, p.loop_pads);
   nir_def *next_light = nir_iadd_imm(&b, light, 1);

   nir_block *latch = nir_cursor_current_block(b.cursor);
   nir_phi_instr_add_src(light_phi, latch, next_light);
   nir_phi_instr_add_src(acc_phi, latch, next);
   nir_instr_insert(nir_before_block(header), &light_phi->instr);
   nir_instr_insert(nir_before_block(header), &acc_phi->instr);
   nir_pop_loop(&b, loop);

   nir_store_global(&b, nir_fadd(&b, acc, sum), ptr, .align_mul = 4);
   nir_validate_shader(b.shader, "descriptor_loop pre");

   agx_nir_opt_licm_for_encoding(b.shader, p.encoding,
                                 p.encoding == AGX_ISA_ENCODING_AGX3B ? 176
                                                                      : 240,
                                 false);
   nir_validate_shader(b.shader, "descriptor_loop post");
   expect_defs_before_uses(b.shader);

   struct descriptor_loop_result r = {};
   nir_loop *post_loop = find_first_loop(b.shader);
   EXPECT_NE(post_loop, nullptr);
   nir_foreach_function_impl(impl, b.shader) {
      nir_foreach_block(block, impl) {
         bool in_loop = false;
         for (nir_cf_node *n = &block->cf_node; n; n = n->parent)
            in_loop |= n == &post_loop->cf_node;

         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_agx) {
               r.records_in_loop += in_loop;
            } else if (intr->intrinsic == nir_intrinsic_load_constant_agx ||
                       intr->intrinsic == nir_intrinsic_load_global_constant) {
               r.descriptors++;
               /* Later passes find descriptors by these flags. */
               EXPECT_EQ((unsigned)nir_intrinsic_access(intr), p.access);
               if (intr->intrinsic == nir_intrinsic_load_constant_agx &&
                   nir_intrinsic_base(intr) == DIRECT_BASE)
                  r.direct_in_loop += in_loop;
               else
                  r.nested_in_loop += in_loop;
            }
         }
      }
   }
   ralloc_free(b.shader);

   /* The pass moves descriptor loads, it does not copy or drop them. The light
    * records change with every iteration and stay. */
   EXPECT_EQ(r.descriptors, p.direct + p.nested);
   EXPECT_EQ(r.records_in_loop, p.direct + p.nested);
   return r;
}

/* The shader's register peak is outside the loop, so the loop has room for the
 * descriptor's address and bound. AGX3B and AGX3C take the same path. */
TEST(LicmBelowPeak, HoistsDescriptorLoads)
{
   for (enum agx_isa_encoding encoding :
        {AGX_ISA_ENCODING_AGX3B, AGX_ISA_ENCODING_AGX3C}) {
      struct descriptor_loop p;
      p.encoding = encoding;
      p.peak_pads = 44;
      p.direct = 1;
      p.nested = 2;
      struct descriptor_loop_result r = run_descriptor_loop(p);
      EXPECT_EQ(r.direct_in_loop, 0u);
      EXPECT_EQ(r.nested_in_loop, 0u);
   }
}

/* Constants read from a buffer move like descriptors. */
TEST(LicmBelowPeak, HoistsReadOnlyLoads)
{
   struct descriptor_loop p;
   p.access = ACCESS_CAN_SPECULATE | ACCESS_NON_WRITEABLE;
   EXPECT_EQ(run_descriptor_loop(p).nested_in_loop, 0u);
}

/* Heap indices of textures and samplers have no buffer flags. */
TEST(LicmBelowPeak, KeepsLoadsThatAreNotFromBuffers)
{
   struct descriptor_loop p;
   p.access = ACCESS_CAN_SPECULATE;
   p.direct = 1;
   struct descriptor_loop_result r = run_descriptor_loop(p);
   EXPECT_EQ(r.direct_in_loop, 1u);
   EXPECT_EQ(r.nested_in_loop, 1u);
}

/* At the shader's peak every added value costs registers. */
TEST(LicmBelowPeak, KeepsDescriptorLoadsInPeakLoop)
{
   struct descriptor_loop p;
   p.peak_pads = 0;
   p.loop_pads = 60;
   p.direct = 1;
   struct descriptor_loop_result r = run_descriptor_loop(p);
   EXPECT_EQ(r.direct_in_loop, 1u);
   EXPECT_EQ(r.nested_in_loop, 1u);
}

/* The peak is an estimate, so a loop just below it may be the real peak. */
TEST(LicmBelowPeak, KeepsDescriptorLoadsNearThePeak)
{
   struct descriptor_loop p;
   p.peak_pads = 22;
   p.loop_pads = 40;
   p.direct = 1;
   struct descriptor_loop_result r = run_descriptor_loop(p);
   EXPECT_EQ(r.direct_in_loop, 1u);
   EXPECT_EQ(r.nested_in_loop, 1u);
}

/* The loop takes only as many descriptors as fit well below the peak. */
TEST(LicmBelowPeak, StopsBelowThePeak)
{
   struct descriptor_loop p;
   p.peak_pads = 48;
   p.loop_pads = 28;
   p.nested = 16;
   struct descriptor_loop_result r = run_descriptor_loop(p);
   EXPECT_GT(r.nested_in_loop, 0u);
   EXPECT_LT(r.nested_in_loop, 16u);
}

/* If not all loads fit, the ones that every iteration runs win, and more room
 * never hoists fewer loads. */
TEST(LicmBelowPeak, PrefersLoadsThatAlwaysRun)
{
   const unsigned nested = 4;
   bool only_direct = false;
   unsigned last_in_loop = 1 + nested;
   for (unsigned peak_pads = 0; peak_pads <= 60; ++peak_pads) {
      struct descriptor_loop p;
      p.peak_pads = peak_pads;
      p.loop_pads = 24;
      p.direct = 1;
      p.nested = nested;
      struct descriptor_loop_result r = run_descriptor_loop(p);
      if (r.nested_in_loop < nested) {
         EXPECT_EQ(r.direct_in_loop, 0u) << peak_pads << " peak pads";
      }
      only_direct |= !r.direct_in_loop && r.nested_in_loop == nested;

      const unsigned in_loop = r.direct_in_loop + r.nested_in_loop;
      EXPECT_LE(in_loop, last_in_loop) << peak_pads << " peak pads";
      last_in_loop = in_loop;
   }
   EXPECT_TRUE(only_direct);
   EXPECT_EQ(last_in_loop, 0u);
}

/* Few iterations reach a load under many ifs. */
TEST(LicmBelowPeak, KeepsLoadsUnderManyIfs)
{
   struct descriptor_loop p;
   p.if_depth = 2;
   EXPECT_EQ(run_descriptor_loop(p).nested_in_loop, 0u);
   p.if_depth = 3;
   EXPECT_EQ(run_descriptor_loop(p).nested_in_loop, 1u);
}

/* The index of the descriptor changes with every light. */
TEST(LicmBelowPeak, KeepsVaryingDescriptorLoads)
{
   struct descriptor_loop p;
   p.varying = true;
   p.direct = 1;
   struct descriptor_loop_result r = run_descriptor_loop(p);
   EXPECT_EQ(r.direct_in_loop, 1u);
   EXPECT_EQ(r.nested_in_loop, 1u);
}

/* The loop may never reach the load, so the load has to be safe to run early,
 * and it must not see other memory than in its place. */
TEST(LicmBelowPeak, KeepsLoadsThatCannotRunEarly)
{
   const unsigned descriptor =
      ACCESS_BUFFER_DESCRIPTOR_AGX | ACCESS_BUFFER_BINDING_AGX;
   const unsigned accesses[] = {
      descriptor,
      descriptor | ACCESS_CAN_SPECULATE | ACCESS_COHERENT,
      descriptor | ACCESS_CAN_SPECULATE | ACCESS_VOLATILE,
   };
   for (unsigned access : accesses) {
      struct descriptor_loop p;
      p.access = access;
      EXPECT_EQ(run_descriptor_loop(p).nested_in_loop, 1u) << access;
   }

   /* Borealis clamps only load_constant_agx to memory that is always mapped. */
   struct descriptor_loop raw;
   raw.raw_address = true;
   EXPECT_EQ(run_descriptor_loop(raw).nested_in_loop, 1u);
}

/* The loop can end the fragment before it reaches the load. */
TEST(LicmBelowPeak, KeepsLoadsInLoopsThatTerminate)
{
   struct descriptor_loop p;
   p.terminate = true;
   p.direct = 1;
   struct descriptor_loop_result r = run_descriptor_loop(p);
   EXPECT_EQ(r.direct_in_loop, 1u);
   EXPECT_EQ(r.nested_in_loop, 1u);
}
