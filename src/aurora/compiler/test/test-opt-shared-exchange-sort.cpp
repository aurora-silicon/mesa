/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <gtest/gtest.h>
#include "agx_test.h"
extern "C" {
#include "agx_nir.h"
#include "compiler/nir/nir_builder.h"
}

namespace {

struct sort_case {
   bool internal = false;
   bool unrolled8 = false;
   bool uniform_enable = false;
   bool divergent_enable = false;
   bool pre_barrier = true;
   mesa_scope barrier_exec = SCOPE_WORKGROUP;
   nir_memory_semantics barrier_sem = NIR_MEMORY_ACQ_REL;
   bool write_after_barrier = false;
   unsigned wg_x = 16;
   unsigned wg_y = 8;
   unsigned min_sg = 32;
   unsigned max_sg = 32;
   bool shared_elem_idx = true;
   unsigned shared_size = 3136;
   nir_op cmp_op = nir_op_ult;
   unsigned cmp_comp = 1;
   bool swap_x_only = false;
   bool omit_zero_exit = false;
   bool extra_store_in_loop = false;
   bool escape_ssa = false;
   bool preserve_tail = true;
};

static nir_def *
rec_addr(nir_builder *b, nir_def *y, nir_def *idx, unsigned rec_base_dw,
         unsigned rec_stride_dw, int delta = 0)
{
   nir_def *y2 = nir_ishl_imm(b, y, 1);
   nir_def *i_mul = nir_imul_imm(b, idx, rec_stride_dw);
   nir_def *dw =
      nir_iadd_imm(b, nir_iadd(b, i_mul, y2),
                   (uint32_t)(rec_base_dw + (int)rec_stride_dw * delta));
   return nir_u2u16(b, dw);
}

static nir_shader *
build_exchange_sort_shader(const sort_case &c)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options,
                                                  "shared_exchange_sort");
   b.shader->info.internal = c.internal;
   b.shader->info.workgroup_size[0] = c.wg_x;
   b.shader->info.workgroup_size[1] = c.wg_y;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.min_subgroup_size = c.min_sg;
   b.shader->info.max_subgroup_size = c.max_sg;
   b.shader->info.api_subgroup_size = c.max_sg;
   b.shader->info.shared_element_index_agx = c.shared_elem_idx;
   b.shader->info.shared_size = c.shared_size;

   const unsigned rec_base_dw = 8;
   const unsigned rec_stride_dw = 2 * c.wg_y;

   nir_def *lid = nir_load_local_invocation_id(&b);
   nir_def *x = nir_channel(&b, lid, 0);
   nir_def *y = nir_channel(&b, lid, 1);
   nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *en_pre = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 8), 0);
   nir_def *en_div = nir_ine_imm(&b, y, 3);

   if (c.pre_barrier) {
      nir_barrier(&b, .execution_scope = c.barrier_exec,
                  .memory_scope = SCOPE_WORKGROUP,
                  .memory_semantics = c.barrier_sem,
                  .memory_modes = nir_var_mem_shared);
   }

   if (c.write_after_barrier) {
      nir_store_shared(&b, nir_imm_int(&b, 0), nir_u2u16(&b, y), .base = 0,
                       .write_mask = 0x1, .access = ACCESS_CAN_SPECULATE,
                       .align_mul = 4, .align_offset = 0);
   }

   nir_def *x0 = nir_ieq_imm(&b, x, 0);
   nir_def *guard = x0;
   if (c.uniform_enable)
      guard = nir_bcsel(&b, x0, en_pre, nir_imm_false(&b));
   else if (c.divergent_enable)
      guard = nir_bcsel(&b, x0, en_div, nir_imm_false(&b));

   nir_push_if(&b, guard);
   {
      nir_def *cnt_addr = nir_u2u16(&b, y);
      nir_def *cnt = nir_load_shared(&b, 1, 32, cnt_addr, .base = 0,
                                     .access = ACCESS_CAN_SPECULATE,
                                     .align_mul = 4, .align_offset = 0);
      nir_def *n = nir_imin(&b, nir_imm_int(&b, 32), cnt);
      nir_def *n_unroll = nir_bcsel(
         &b, nir_ige(&b, cnt, nir_imm_int(&b, (int)0x80000007u)),
         nir_iadd_imm(&b, n, -7), nir_imm_int(&b, (int)0x80000000u));
      nir_def *imm_zero = nir_imm_int(&b, 0);
      nir_def *imm_true = nir_imm_true(&b);
      nir_def *imm_false = nir_imm_false(&b);

      nir_loop *outer = nir_push_loop(&b);
      nir_phi_instr *i_phi = nir_phi_instr_create(b.shader);
      nir_def_init(&i_phi->instr, &i_phi->def, 1, 32);

      nir_push_if(&b, nir_ige(&b, &i_phi->def, n));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_def *i_next = nir_iadd_imm(&b, &i_phi->def, 1);
      nir_def *rem_init_j = i_next;
      nir_def *rem_init_s = nir_imm_true(&b);

      if (c.unrolled8) {
         nir_loop *uloop = nir_push_loop(&b);
         nir_phi_instr *uj_phi = nir_phi_instr_create(b.shader);
         nir_def_init(&uj_phi->instr, &uj_phi->def, 1, 32);
         nir_phi_instr *us_phi = nir_phi_instr_create(b.shader);
         nir_def_init(&us_phi->instr, &us_phi->def, 1, 1);

         nir_push_if(&b, nir_ige(&b, &uj_phi->def, n_unroll));
         nir_jump(&b, nir_jump_break);
         nir_pop_if(&b, NULL);

         /* Initial predecessor check (j - 1, j). */
         nir_push_if(&b, &us_phi->def);
         nir_def *p0_addr =
            rec_addr(&b, y, &uj_phi->def, rec_base_dw, rec_stride_dw, -1);
         nir_def *p0_a = nir_load_shared(&b, 2, 32, p0_addr, .base = 0,
                                         .access = ACCESS_CAN_SPECULATE,
                                         .align_mul = 8, .align_offset = 0);
         nir_def *p0_b = nir_load_shared(&b, 2, 32, p0_addr,
                                         .base = (int)(rec_stride_dw * 4),
                                         .access = ACCESS_CAN_SPECULATE,
                                         .align_mul = 8, .align_offset = 0);
         nir_def *p0_cmp =
            nir_build_alu2(&b, c.cmp_op, nir_channel(&b, p0_a, c.cmp_comp),
                           nir_channel(&b, p0_b, c.cmp_comp));
         nir_push_else(&b, NULL);
         nir_pop_if(&b, NULL);
         nir_def *p0_phi = nir_if_phi(&b, p0_cmp, imm_false);
         nir_def *cur_s =
            nir_bcsel(&b, p0_phi, nir_imm_false(&b), &us_phi->def);

         for (int u = 0; u < 7; u++) {
            nir_def *ai_a =
               rec_addr(&b, y, &i_phi->def, rec_base_dw, rec_stride_dw, 0);
            nir_def *aj_a =
               rec_addr(&b, y, &uj_phi->def, rec_base_dw, rec_stride_dw, u);
            nir_def *ai = nir_load_shared(&b, 2, 32, ai_a, .base = 0,
                                          .access = ACCESS_CAN_SPECULATE,
                                          .align_mul = 8, .align_offset = 0);
            nir_def *aj = nir_load_shared(&b, 2, 32, aj_a, .base = 0,
                                          .access = ACCESS_CAN_SPECULATE,
                                          .align_mul = 8, .align_offset = 0);
            nir_def *sw =
               nir_build_alu2(&b, c.cmp_op, nir_channel(&b, ai, c.cmp_comp),
                              nir_channel(&b, aj, c.cmp_comp));
            nir_def *comb = nir_bcsel(&b, sw, nir_imm_true(&b), cur_s);
            nir_push_if(&b, comb);
            {
               nir_push_if(&b, sw);
               {
                  nir_def *t0 =
                     nir_load_shared(&b, 2, 32, ai_a, .base = 0,
                                     .access = ACCESS_CAN_SPECULATE,
                                     .align_mul = 8, .align_offset = 0);
                  nir_def *t1 =
                     nir_load_shared(&b, 2, 32, aj_a, .base = 0,
                                     .access = ACCESS_CAN_SPECULATE,
                                     .align_mul = 8, .align_offset = 0);
                  nir_store_shared(&b, t1, ai_a, .base = 0,
                                   .write_mask = c.swap_x_only ? 0x1u : 0x3u,
                                   .access = ACCESS_CAN_SPECULATE,
                                   .align_mul = 8, .align_offset = 0);
                  nir_store_shared(&b, t0, aj_a, .base = 0, .write_mask = 0x3,
                                   .access = ACCESS_CAN_SPECULATE,
                                   .align_mul = 8, .align_offset = 0);
               }
               nir_pop_if(&b, NULL);

               nir_push_if(&b, cur_s);
               nir_def *pa =
                  nir_load_shared(&b, 2, 32, aj_a, .base = 0,
                                  .access = ACCESS_CAN_SPECULATE,
                                  .align_mul = 8, .align_offset = 0);
               nir_def *pb = nir_load_shared(&b, 2, 32, aj_a,
                                             .base = (int)(rec_stride_dw * 4),
                                             .access = ACCESS_CAN_SPECULATE,
                                             .align_mul = 8, .align_offset = 0);
               nir_def *pcmp =
                  nir_build_alu2(&b, c.cmp_op, nir_channel(&b, pa, c.cmp_comp),
                                 nir_channel(&b, pb, c.cmp_comp));
               nir_push_else(&b, NULL);
               nir_pop_if(&b, NULL);
               nir_def *pphi = nir_if_phi(&b, pcmp, imm_false);
               nir_push_else(&b, NULL);
               nir_pop_if(&b, NULL);
               nir_def *ophi = nir_if_phi(&b, pphi, imm_false);
               cur_s = nir_bcsel(&b, ophi, nir_imm_false(&b), cur_s);
            }
         }

         /* Step 7 swap. */
         nir_def *ai_a7 =
            rec_addr(&b, y, &i_phi->def, rec_base_dw, rec_stride_dw, 0);
         nir_def *aj_a7 =
            rec_addr(&b, y, &uj_phi->def, rec_base_dw, rec_stride_dw, 7);
         nir_def *ai7 = nir_load_shared(&b, 2, 32, ai_a7, .base = 0,
                                        .access = ACCESS_CAN_SPECULATE,
                                        .align_mul = 8, .align_offset = 0);
         nir_def *aj7 = nir_load_shared(&b, 2, 32, aj_a7, .base = 0,
                                        .access = ACCESS_CAN_SPECULATE,
                                        .align_mul = 8, .align_offset = 0);
         nir_def *sw7 =
            nir_build_alu2(&b, c.cmp_op, nir_channel(&b, ai7, c.cmp_comp),
                           nir_channel(&b, aj7, c.cmp_comp));
         nir_push_if(&b, sw7);
         {
            nir_def *t0 = nir_load_shared(&b, 2, 32, ai_a7, .base = 0,
                                          .access = ACCESS_CAN_SPECULATE,
                                          .align_mul = 8, .align_offset = 0);
            nir_def *t1 = nir_load_shared(&b, 2, 32, aj_a7, .base = 0,
                                          .access = ACCESS_CAN_SPECULATE,
                                          .align_mul = 8, .align_offset = 0);
            nir_store_shared(&b, t1, ai_a7, .base = 0, .write_mask = 0x3,
                             .access = ACCESS_CAN_SPECULATE, .align_mul = 8,
                             .align_offset = 0);
            nir_store_shared(&b, t0, aj_a7, .base = 0, .write_mask = 0x3,
                             .access = ACCESS_CAN_SPECULATE, .align_mul = 8,
                             .align_offset = 0);
         }
         nir_pop_if(&b, NULL);

         nir_def *uj_next = nir_iadd_imm(&b, &uj_phi->def, 8);
         nir_block *u_pre = nir_cf_node_as_block(nir_cf_node_prev(&uloop->cf_node));
         nir_block *u_hdr = nir_loop_first_block(uloop);
         nir_block *u_latch = nir_loop_last_block(uloop);
         nir_phi_instr_add_src(uj_phi, u_pre, i_next);
         nir_phi_instr_add_src(uj_phi, u_latch, uj_next);
         nir_phi_instr_add_src(us_phi, u_pre, imm_true);
         nir_phi_instr_add_src(us_phi, u_latch, cur_s);
         nir_instr_insert(nir_before_block(u_hdr), &uj_phi->instr);
         nir_instr_insert(nir_before_block(u_hdr), &us_phi->instr);
         nir_pop_loop(&b, uloop);

         rem_init_j = &uj_phi->def;
         rem_init_s = &us_phi->def;
      }

      /* Scalar remainder loop. */
      nir_loop *rloop = nir_push_loop(&b);
      nir_phi_instr *rj_phi = nir_phi_instr_create(b.shader);
      nir_def_init(&rj_phi->instr, &rj_phi->def, 1, 32);
      nir_phi_instr *rs_phi = nir_phi_instr_create(b.shader);
      nir_def_init(&rs_phi->instr, &rs_phi->def, 1, 1);

      nir_push_if(&b, nir_ige(&b, &rj_phi->def, n));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_push_if(&b, &rs_phi->def);
      nir_def *rp_addr =
         rec_addr(&b, y, &rj_phi->def, rec_base_dw, rec_stride_dw, -1);
      nir_def *rpa = nir_load_shared(&b, 2, 32, rp_addr, .base = 0,
                                     .access = ACCESS_CAN_SPECULATE,
                                     .align_mul = 8, .align_offset = 0);
      nir_def *rpb = nir_load_shared(&b, 2, 32, rp_addr,
                                     .base = (int)(rec_stride_dw * 4),
                                     .access = ACCESS_CAN_SPECULATE,
                                     .align_mul = 8, .align_offset = 0);
      nir_def *rp_cmp =
         nir_build_alu2(&b, c.cmp_op, nir_channel(&b, rpa, c.cmp_comp),
                        nir_channel(&b, rpb, c.cmp_comp));
      nir_push_else(&b, NULL);
      nir_pop_if(&b, NULL);
      nir_def *rp_phi = nir_if_phi(&b, rp_cmp, imm_false);
      nir_def *rs_next = nir_bcsel(&b, rp_phi, nir_imm_false(&b), &rs_phi->def);

      nir_def *rai_a =
         rec_addr(&b, y, &i_phi->def, rec_base_dw, rec_stride_dw, 0);
      nir_def *raj_a =
         rec_addr(&b, y, &rj_phi->def, rec_base_dw, rec_stride_dw, 0);
      nir_def *rai = nir_load_shared(&b, 2, 32, rai_a, .base = 0,
                                     .access = ACCESS_CAN_SPECULATE,
                                     .align_mul = 8, .align_offset = 0);
      nir_def *raj = nir_load_shared(&b, 2, 32, raj_a, .base = 0,
                                     .access = ACCESS_CAN_SPECULATE,
                                     .align_mul = 8, .align_offset = 0);
      nir_def *rsw =
         nir_build_alu2(&b, c.cmp_op, nir_channel(&b, rai, c.cmp_comp),
                        nir_channel(&b, raj, c.cmp_comp));
      nir_push_if(&b, rsw);
      {
         nir_def *t0 = nir_load_shared(&b, 2, 32, rai_a, .base = 0,
                                       .access = ACCESS_CAN_SPECULATE,
                                       .align_mul = 8, .align_offset = 0);
         nir_def *t1 = nir_load_shared(&b, 2, 32, raj_a, .base = 0,
                                       .access = ACCESS_CAN_SPECULATE,
                                       .align_mul = 8, .align_offset = 0);
         nir_store_shared(&b, t1, rai_a, .base = 0,
                          .write_mask = c.swap_x_only ? 0x1u : 0x3u,
                          .access = ACCESS_CAN_SPECULATE, .align_mul = 8,
                          .align_offset = 0);
         nir_store_shared(&b, t0, raj_a, .base = 0, .write_mask = 0x3,
                          .access = ACCESS_CAN_SPECULATE, .align_mul = 8,
                          .align_offset = 0);
      }
      nir_pop_if(&b, NULL);

      if (c.extra_store_in_loop) {
         nir_store_global(&b, &rj_phi->def, out_ptr, .align_mul = 4);
      }

      nir_def *rj_next = nir_iadd_imm(&b, &rj_phi->def, 1);
      nir_block *r_pre = nir_cf_node_as_block(nir_cf_node_prev(&rloop->cf_node));
      nir_block *r_hdr = nir_loop_first_block(rloop);
      nir_block *r_latch = nir_loop_last_block(rloop);
      nir_phi_instr_add_src(rj_phi, r_pre, rem_init_j);
      nir_phi_instr_add_src(rj_phi, r_latch, rj_next);
      nir_phi_instr_add_src(rs_phi, r_pre, rem_init_s);
      nir_phi_instr_add_src(rs_phi, r_latch, rs_next);
      nir_instr_insert(nir_before_block(r_hdr), &rj_phi->instr);
      nir_instr_insert(nir_before_block(r_hdr), &rs_phi->instr);
      nir_pop_loop(&b, rloop);

      /* Outer early exit: if (R[i].y == 0 || rs_phi) break. */
      nir_def *ex_addr =
         rec_addr(&b, y, &i_phi->def, rec_base_dw, rec_stride_dw, 0);
      nir_def *ex_rec = nir_load_shared(&b, 2, 32, ex_addr, .base = 0,
                                        .access = ACCESS_CAN_SPECULATE,
                                        .align_mul = 8, .align_offset = 0);
      nir_def *eq0 = nir_ieq_imm(&b, nir_channel(&b, ex_rec, 1), 0);
      nir_def *ex_cond =
         c.omit_zero_exit ? &rs_phi->def
                          : nir_bcsel(&b, eq0, nir_imm_true(&b), &rs_phi->def);
      nir_push_if(&b, ex_cond);
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_block *b_entry = nir_cf_node_as_block(nir_cf_node_prev(&outer->cf_node));
      nir_block *o_hdr = nir_loop_first_block(outer);
      nir_block *o_latch = nir_loop_last_block(outer);
      nir_phi_instr_add_src(i_phi, b_entry, imm_zero);
      nir_phi_instr_add_src(i_phi, o_latch, i_next);
      nir_instr_insert(nir_before_block(o_hdr), &i_phi->instr);
      nir_pop_loop(&b, outer);

      if (c.escape_ssa) {
         nir_store_global(&b, &i_phi->def, out_ptr, .align_mul = 4);
      }

      /* Single-lane tail consuming sorted record 0 (must be preserved). */
      if (c.preserve_tail) {
         nir_def *t0_addr =
            rec_addr(&b, y, nir_imm_int(&b, 0), rec_base_dw, rec_stride_dw, 0);
         nir_def *t0 = nir_load_shared(&b, 2, 32, t0_addr, .base = 0,
                                       .access = ACCESS_CAN_SPECULATE,
                                       .align_mul = 8, .align_offset = 0);
         nir_store_global(&b, nir_channel(&b, t0, 1), out_ptr, .align_mul = 4);
      }
   }
   nir_pop_if(&b, NULL);

   nir_opt_copy_prop(b.shader);
   nir_validate_shader(b.shader, "shared_exchange_sort pre");
   return b.shader;
}

static unsigned
count_intrinsics(nir_shader *nir, nir_intrinsic_op op)
{
   unsigned n = 0;
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic == op)
            n++;
      }
   }
   return n;
}

TEST(SharedExchangeSort, MatchesUnrolled8AndScalarAndPreservesTail)
{
   for (bool unrolled8 : {false, true}) {
      for (bool uniform_en : {false, true}) {
         SCOPED_TRACE(unrolled8 ? "unrolled8" : "scalar");
         SCOPED_TRACE(uniform_en ? "uniform_en" : "plain_x0");
         sort_case c;
         c.unrolled8 = unrolled8;
         c.uniform_enable = uniform_en;
         nir_shader *nir = build_exchange_sort_shader(c);

         EXPECT_TRUE(agx_nir_opt_shared_exchange_sort(nir));
         nir_validate_shader(nir, "shared_exchange_sort post");

         /* Emitted parallel sort uses constant distance-1 shuffles, XOR
          * reductions, and adds two uniform WG barriers (read->write & tail). */
         EXPECT_GT(count_intrinsics(nir, nir_intrinsic_shuffle_up), 0u);
         EXPECT_GT(count_intrinsics(nir, nir_intrinsic_shuffle_down), 0u);
         EXPECT_GT(count_intrinsics(nir, nir_intrinsic_shuffle_xor), 0u);
         EXPECT_EQ(count_intrinsics(nir, nir_intrinsic_barrier), 3u);
         /* Post-sort tail global store must survive untouched. */
         EXPECT_EQ(count_intrinsics(nir, nir_intrinsic_store_global), 1u);

         /* Idempotence: second run must report no progress. */
         EXPECT_FALSE(agx_nir_opt_shared_exchange_sort(nir));
         nir_validate_shader(nir, "shared_exchange_sort idempotent");
         ralloc_free(nir);
      }
   }
}

TEST(SharedExchangeSort, RejectsBarrierAndTailViolations)
{
   {
      sort_case c;
      c.pre_barrier = false;
      nir_shader *nir = build_exchange_sort_shader(c);
      EXPECT_FALSE(agx_nir_opt_shared_exchange_sort(nir));
      ralloc_free(nir);
   }
   {
      sort_case c;
      c.barrier_exec = SCOPE_SUBGROUP;
      nir_shader *nir = build_exchange_sort_shader(c);
      EXPECT_FALSE(agx_nir_opt_shared_exchange_sort(nir));
      ralloc_free(nir);
   }
   {
      sort_case c;
      c.barrier_sem = NIR_MEMORY_ACQUIRE;
      nir_shader *nir = build_exchange_sort_shader(c);
      EXPECT_FALSE(agx_nir_opt_shared_exchange_sort(nir));
      ralloc_free(nir);
   }
   {
      sort_case c;
      c.write_after_barrier = true;
      nir_shader *nir = build_exchange_sort_shader(c);
      EXPECT_FALSE(agx_nir_opt_shared_exchange_sort(nir));
      ralloc_free(nir);
   }
   {
      sort_case c;
      c.divergent_enable = true;
      nir_shader *nir = build_exchange_sort_shader(c);
      EXPECT_FALSE(agx_nir_opt_shared_exchange_sort(nir));
      ralloc_free(nir);
   }
}

TEST(SharedExchangeSort, RejectsSubgroupWidthAndWorkgroupLayout)
{
   {
      sort_case c;
      c.internal = true;
      nir_shader *nir = build_exchange_sort_shader(c);
      EXPECT_FALSE(agx_nir_opt_shared_exchange_sort(nir));
      ralloc_free(nir);
   }
   {
      sort_case c;
      c.min_sg = 16;
      nir_shader *nir = build_exchange_sort_shader(c);
      EXPECT_FALSE(agx_nir_opt_shared_exchange_sort(nir));
      ralloc_free(nir);
   }
   {
      sort_case c;
      c.max_sg = 64;
      nir_shader *nir = build_exchange_sort_shader(c);
      EXPECT_FALSE(agx_nir_opt_shared_exchange_sort(nir));
      ralloc_free(nir);
   }
   {
      sort_case c;
      c.wg_x = 8;
      nir_shader *nir = build_exchange_sort_shader(c);
      EXPECT_FALSE(agx_nir_opt_shared_exchange_sort(nir));
      ralloc_free(nir);
   }
   {
      sort_case c;
      c.wg_y = 7; /* Odd row count cannot pair across 32-lane subgroups. */
      nir_shader *nir = build_exchange_sort_shader(c);
      EXPECT_FALSE(agx_nir_opt_shared_exchange_sort(nir));
      ralloc_free(nir);
   }
   {
      sort_case c;
      c.shared_size = 1024; /* Too small for 32 * 64 + 32 bytes. */
      nir_shader *nir = build_exchange_sort_shader(c);
      EXPECT_FALSE(agx_nir_opt_shared_exchange_sort(nir));
      ralloc_free(nir);
   }
   {
      sort_case c;
      c.shared_elem_idx = false;
      nir_shader *nir = build_exchange_sort_shader(c);
      EXPECT_FALSE(agx_nir_opt_shared_exchange_sort(nir));
      ralloc_free(nir);
   }
}

TEST(SharedExchangeSort, RejectsSemanticMutations)
{
   {
      sort_case c;
      c.cmp_op = nir_op_ilt; /* Signed instead of unsigned. */
      nir_shader *nir = build_exchange_sort_shader(c);
      EXPECT_FALSE(agx_nir_opt_shared_exchange_sort(nir));
      ralloc_free(nir);
   }
   {
      sort_case c;
      c.cmp_comp = 0; /* Key is .x instead of .y. */
      nir_shader *nir = build_exchange_sort_shader(c);
      EXPECT_FALSE(agx_nir_opt_shared_exchange_sort(nir));
      ralloc_free(nir);
   }
   {
      sort_case c;
      c.swap_x_only = true; /* Partial write mask instead of full uvec2 swap. */
      nir_shader *nir = build_exchange_sort_shader(c);
      EXPECT_FALSE(agx_nir_opt_shared_exchange_sort(nir));
      ralloc_free(nir);
   }
   {
      sort_case c;
      c.omit_zero_exit = true; /* Missing R[i].y == 0 early exit. */
      nir_shader *nir = build_exchange_sort_shader(c);
      EXPECT_FALSE(agx_nir_opt_shared_exchange_sort(nir));
      ralloc_free(nir);
   }
   {
      sort_case c;
      c.extra_store_in_loop = true;
      nir_shader *nir = build_exchange_sort_shader(c);
      EXPECT_FALSE(agx_nir_opt_shared_exchange_sort(nir));
      ralloc_free(nir);
   }
   {
      sort_case c;
      c.escape_ssa = true;
      nir_shader *nir = build_exchange_sort_shader(c);
      EXPECT_FALSE(agx_nir_opt_shared_exchange_sort(nir));
      ralloc_free(nir);
   }
}

} // namespace
