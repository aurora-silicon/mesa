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

#define VALUES 12

class RematPastLoops : public testing::Test {
 protected:
   nir_builder b;
   nir_def *id, *ptr;

   RematPastLoops()
   {
      init(MESA_SHADER_COMPUTE);
   }

   void init(mesa_shader_stage stage)
   {
      b = nir_builder_init_simple_shader(stage, &agx_nir_options,
                                         "remat_past_loops");
      id = stage == MESA_SHADER_FRAGMENT
              ? nir_u2f32(&b, nir_channel(&b, nir_load_pixel_coord(&b), 0))
              : nir_u2f32(&b, nir_channel(&b, nir_load_local_invocation_id(&b), 0));
      ptr = nir_load_preamble(&b, 1, 64, .base = 0);
   }

   unsigned count(nir_intrinsic_op op)
   {
      unsigned n = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block)
            n += instr->type == nir_instr_type_intrinsic &&
                 nir_instr_as_intrinsic(instr)->intrinsic == op;
      }
      return n;
   }

   ~RematPastLoops()
   {
      ralloc_free(b.shader);
   }

   enum in_loop { NOTHING, STORE, RETURN };

   /* Reads `used`, and nothing else from outside. */
   nir_def *loop(nir_def *used, enum in_loop what = NOTHING)
   {
      nir_variable *acc =
         nir_local_variable_create(b.impl, glsl_float_type(), "acc");
      nir_variable *i = nir_local_variable_create(b.impl, glsl_uint_type(), "i");
      nir_store_var(&b, acc, nir_imm_float(&b, 0), 1);
      nir_store_var(&b, i, nir_imm_int(&b, 0), 1);
      nir_loop *loop = nir_push_loop(&b);
      {
         nir_def *n = nir_load_var(&b, i);
         nir_break_if(&b, nir_uge_imm(&b, n, 8));
         nir_store_var(&b, acc, nir_ffma(&b, nir_load_var(&b, acc), used, used), 1);
         nir_store_var(&b, i, nir_iadd_imm(&b, n, 1), 1);
         if (what == STORE)
            nir_store_shared(&b, n, nir_imm_int(&b, 0));
         if (what == RETURN) {
            nir_push_if(&b, nir_flt_imm(&b, nir_load_var(&b, acc), -1.0));
            nir_jump(&b, nir_jump_return);
            nir_pop_if(&b, NULL);
         }
      }
      nir_pop_loop(&b, loop);
      return nir_load_var(&b, acc);
   }

   void finish(nir_def *result)
   {
      nir_store_global(&b, result, ptr);
      nir_lower_vars_to_ssa(b.shader);
      nir_opt_dce(b.shader);
      nir_validate_shader(b.shader, "before");
   }

   bool run()
   {
      bool progress = agx_nir_opt_remat_past_loops(b.shader, 3, 16);
      nir_validate_shader(b.shader, "after");
      nir_opt_dce(b.shader);
      nir_opt_dead_cf(b.shader);
      nir_opt_dce(b.shader);
      nir_validate_shader(b.shader, "after cleanup");
      return progress;
   }

   bool run_ifs(unsigned load_cost = 3, unsigned min_gain = 10)
   {
      bool progress = agx_nir_opt_remat_past_ifs(b.shader, load_cost, min_gain);
      nir_validate_shader(b.shader, "after ifs");
      return progress;
   }

   /* Build high local register pressure inside a block so peak-pressure
    * detection selects this region. */
   nir_def *busy_region(nir_def *seed)
   {
      nir_def *tmp[16];
      nir_def *acc = seed;
      for (unsigned i = 0; i < 16; ++i)
         tmp[i] = nir_fsin(&b, nir_fadd_imm(&b, seed, i + 1.25));
      for (unsigned i = 0; i < 16; ++i)
         acc = nir_ffma(&b, acc, tmp[i], nir_imm_float(&b, 0.5));
      return acc;
   }

   static unsigned use_idx(nir_src *use)
   {
      if (nir_src_is_if(use))
         return nir_cf_node_as_block(
                   nir_cf_node_prev(&nir_src_use_if(use)->cf_node))
            ->index;
      nir_instr *ui = nir_src_use_instr(use);
      if (ui->type == nir_instr_type_phi)
         return list_entry(use, nir_phi_src, src)->pred->index;
      return ui->block->index;
   }

   unsigned waiting_across(unsigned pre_idx, unsigned want_first,
                           unsigned want_last)
   {
      nir_metadata_require(b.impl, nir_metadata_block_index);
      unsigned n = 0;
      nir_foreach_block(block, b.impl) {
         if (block->index > pre_idx)
            break;
         nir_foreach_instr(instr, block) {
            nir_def *def = nir_instr_def(instr);
            if (!def || instr->type == nir_instr_type_load_const ||
                instr->type == nir_instr_type_undef)
               continue;
            if (instr->type == nir_instr_type_intrinsic) {
               nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
               if (op == nir_intrinsic_load_preamble ||
                   op == nir_intrinsic_load_pixel_coord ||
                   op == nir_intrinsic_load_local_invocation_id)
                  continue;
            }
            bool want = false, other_after = false;
            nir_foreach_use_including_if(use, def) {
               unsigned ub = use_idx(use);
               if (ub >= want_first && ub <= want_last)
                  want = true;
               else if (ub > pre_idx)
                  other_after = true;
            }
            if (want && !other_after)
               n += def->bit_size == 1
                       ? def->num_components
                       : DIV_ROUND_UP(def->num_components * def->bit_size, 16);
         }
      }
      return n;
   }

   /* Halves that are live through the loop without being read there */
   unsigned waiting()
   {
      nir_metadata_require(b.impl, nir_metadata_block_index);
      nir_loop *loop = NULL;
      foreach_list_typed(nir_cf_node, node, node, &b.impl->body) {
         if (node->type == nir_cf_node_loop)
            loop = nir_cf_node_as_loop(node);
      }
      const unsigned first = nir_loop_first_block(loop)->index;
      const unsigned last = nir_loop_last_block(loop)->index;

      unsigned n = 0;
      nir_foreach_block(block, b.impl) {
         if (block->index >= first)
            break;
         nir_foreach_instr(instr, block) {
            nir_def *def = nir_instr_def(instr);
            if (!def || instr->type == nir_instr_type_load_const ||
                (instr->type == nir_instr_type_intrinsic &&
                 nir_instr_as_intrinsic(instr)->intrinsic ==
                    nir_intrinsic_load_preamble))
               continue;
            bool in = false, after = false;
            nir_foreach_use_including_if(use, def) {
               nir_block *ub =
                  nir_src_is_if(use)
                     ? nir_cf_node_as_block(
                          nir_cf_node_prev(&nir_src_use_if(use)->cf_node))
                     : nir_src_use_instr(use)->block;
               in |= ub->index >= first && ub->index <= last;
               after |= ub->index > last;
            }
            if (after && !in)
               n += def->num_components * def->bit_size / 16;
         }
      }
      return n;
   }
};

/* The loop needs the root of all values, so none has to wait for its end */
TEST_F(RematPastLoops, ArithmeticIsComputedAgain)
{
   nir_def *v[VALUES], *early = nir_imm_float(&b, 0);
   for (unsigned i = 0; i < VALUES; ++i) {
      v[i] = nir_fadd_imm(&b, nir_fmul_imm(&b, id, i + 2.5), i);
      early = nir_fadd(&b, early, nir_fsin(&b, v[i]));
   }
   nir_def *sum = loop(nir_fadd(&b, id, early));
   for (unsigned i = 0; i < VALUES; ++i)
      sum = nir_fmul(&b, sum, v[i]);
   finish(sum);

   EXPECT_EQ(waiting(), VALUES * 2u);
   EXPECT_TRUE(run());
   EXPECT_LE(waiting(), 2u);
}

/* The results of an if are computed again together with the if */
TEST_F(RematPastLoops, BranchIsComputedAgain)
{
   nir_def *t[VALUES], *e[VALUES], *v[VALUES];
   nir_if *nif = nir_push_if(&b, nir_flt_imm(&b, id, 3.0));
   for (unsigned i = 0; i < VALUES; ++i)
      t[i] = nir_fmul_imm(&b, id, i + 1.5);
   nir_push_else(&b, nif);
   for (unsigned i = 0; i < VALUES; ++i)
      e[i] = nir_fadd_imm(&b, id, i + 0.5);
   nir_pop_if(&b, nif);
   for (unsigned i = 0; i < VALUES; ++i)
      v[i] = nir_if_phi(&b, t[i], e[i]);
   nir_def *early = nir_imm_float(&b, 0);
   for (unsigned i = 0; i < VALUES; ++i)
      early = nir_fadd(&b, early, v[i]);
   nir_def *sum = loop(nir_fadd(&b, id, early));
   for (unsigned i = 0; i < VALUES; ++i)
      sum = nir_fmul(&b, sum, v[i]);
   finish(sum);

   EXPECT_EQ(waiting(), VALUES * 2u);
   EXPECT_TRUE(run());
   EXPECT_LE(waiting(), 2u);

   unsigned ifs = 0;
   foreach_list_typed(nir_cf_node, node, node, &b.impl->body)
      ifs += node->type == nir_cf_node_if;
   EXPECT_EQ(ifs, 2u);
}

/* One value that everything comes from is all that has to be kept of a load
 * that may not be repeated. */
TEST_F(RematPastLoops, KeepsWhatCannotBeRepeated)
{
   nir_def *root = nir_load_global(&b, 1, 32, ptr);
   nir_def *v[VALUES], *early = nir_imm_float(&b, 0);
   for (unsigned i = 0; i < VALUES; ++i) {
      v[i] = nir_fmul_imm(&b, root, i + 2.5);
      early = nir_fadd(&b, early, v[i]);
   }
   nir_def *sum = loop(nir_fadd(&b, id, early));
   for (unsigned i = 0; i < VALUES; ++i)
      sum = nir_fmul(&b, sum, v[i]);
   finish(sum);

   EXPECT_TRUE(run());
   EXPECT_EQ(waiting(), 2u);

   unsigned loads = 0;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block)
         loads += instr->type == nir_instr_type_intrinsic &&
                  nir_instr_as_intrinsic(instr)->intrinsic ==
                     nir_intrinsic_load_global;
   }
   EXPECT_EQ(loads, 1u);
}

TEST_F(RematPastLoops, LeavesIndependentValuesAlone)
{
   nir_def *v[VALUES], *early = nir_imm_float(&b, 0);
   for (unsigned i = 0; i < VALUES; ++i) {
      v[i] = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, ptr, i * 4));
      early = nir_fadd(&b, early, v[i]);
   }
   nir_def *sum = loop(nir_fadd(&b, id, early));
   for (unsigned i = 0; i < VALUES; ++i)
      sum = nir_fmul(&b, sum, v[i]);
   finish(sum);

   EXPECT_FALSE(run());
   EXPECT_EQ(waiting(), VALUES * 2u);
}

/* A load may be repeated only if nothing wrote memory in between. This must not
 * depend on shader_info, which these shaders do not fill in. */
TEST_F(RematPastLoops, StoreInLoopKeepsLoads)
{
   for (enum in_loop what : {NOTHING, STORE}) {
      ralloc_free(b.shader);
      init(MESA_SHADER_COMPUTE);
      nir_def *v[VALUES], *early = nir_imm_float(&b, 0);
      for (unsigned i = 0; i < VALUES; ++i) {
         v[i] = nir_load_global_constant(&b, 1, 32, nir_iadd_imm(&b, ptr, i * 4));
         early = nir_fadd(&b, early, v[i]);
      }
      nir_def *sum = loop(nir_fadd(&b, id, early), what);
      for (unsigned i = 0; i < VALUES; ++i)
         sum = nir_fmul(&b, sum, v[i]);
      finish(sum);

      /* At 1 half each, repeating them is worth it */
      bool progress = agx_nir_opt_remat_past_loops(b.shader, 1, 8);
      nir_validate_shader(b.shader, "after");
      EXPECT_EQ(progress, what == NOTHING);
      EXPECT_EQ(count(nir_intrinsic_load_global_constant),
                what == NOTHING ? VALUES * 2u : VALUES);
   }
}

/* Behind a return, a quad may have lost the threads that a derivative needs. */
TEST_F(RematPastLoops, ReturnInLoopKeepsDerivatives)
{
   for (enum in_loop what : {NOTHING, RETURN}) {
      ralloc_free(b.shader);
      init(MESA_SHADER_FRAGMENT);
      nir_def *v[VALUES], *early = nir_imm_float(&b, 0);
      for (unsigned i = 0; i < VALUES; ++i) {
         v[i] = nir_ddx(&b, nir_fmul_imm(&b, id, i + 1.5));
         early = nir_fadd(&b, early, v[i]);
      }
      nir_def *sum = loop(nir_fadd(&b, id, early), what);
      for (unsigned i = 0; i < VALUES; ++i)
         sum = nir_fmul(&b, sum, v[i]);
      finish(sum);

      EXPECT_EQ(run(), what == NOTHING);
      EXPECT_EQ(count(nir_intrinsic_ddx), what == NOTHING ? VALUES * 2u : VALUES);
   }
}

/* The arm of an if whose other arm returns hands over values without phis.
 * That if is not repeated, so they do not count as a gain. */
TEST_F(RematPastLoops, ValuesBehindReturnAreKept)
{
   nir_def *v[VALUES], *early = nir_imm_float(&b, 0);
   nir_if *nif = nir_push_if(&b, nir_flt_imm(&b, id, 3.0));
   nir_jump(&b, nir_jump_return);
   nir_push_else(&b, nif);
   for (unsigned i = 0; i < VALUES; ++i) {
      v[i] = nir_fmul_imm(&b, id, i + 1.5);
      early = nir_fadd(&b, early, v[i]);
   }
   nir_pop_if(&b, nif);
   nir_def *sum = loop(nir_fadd(&b, id, early));
   for (unsigned i = 0; i < VALUES; ++i)
      sum = nir_fmul(&b, sum, v[i]);
   finish(sum);

   EXPECT_FALSE(run());
   EXPECT_EQ(waiting(), VALUES * 2u);
}

/* Chains are as long as the shader */
TEST_F(RematPastLoops, LongChain)
{
   nir_def *v[VALUES], *x = id;
   for (unsigned i = 0; i < VALUES; ++i) {
      for (unsigned j = 0; j < 4000; ++j)
         x = nir_fadd_imm(&b, nir_fmul_imm(&b, x, 1.5), 0.25);
      v[i] = x;
   }
   nir_def *early = nir_fsin(&b, x);
   nir_def *sum = loop(nir_fadd(&b, id, early));
   for (unsigned i = 0; i < VALUES; ++i)
      sum = nir_fmul(&b, sum, v[i]);
   finish(sum);

   EXPECT_TRUE(run());
   EXPECT_LE(waiting(), 2u);
}

/* Nested ifs (modeled on fs-aca29f82 / fs=b0e868fe): rematerialize post-if
 * values across both the outer and inner high-pressure ifs. */
TEST_F(RematPastLoops, NestedIfRemat)
{
   ralloc_free(b.shader);
   init(MESA_SHADER_FRAGMENT);

   nir_def *outer_v[VALUES], *early_outer = nir_imm_float(&b, 0);
   for (unsigned i = 0; i < VALUES; ++i) {
      outer_v[i] = nir_fadd_imm(&b, nir_fmul_imm(&b, id, i + 2.5), i);
      early_outer = nir_fadd(&b, early_outer, nir_fsin(&b, outer_v[i]));
   }

   nir_variable *outer_res =
      nir_local_variable_create(b.impl, glsl_float_type(), "outer_res");
   nir_store_var(&b, outer_res, early_outer, 1);

   nir_if *outer_if = nir_push_if(&b, nir_flt_imm(&b, id, 10.0));
   {
      nir_def *inner_v[VALUES], *early_inner = early_outer;
      for (unsigned i = 0; i < VALUES; ++i) {
         inner_v[i] = nir_fadd_imm(&b, nir_fmul_imm(&b, id, i + 5.25), i + 1.0);
         early_inner = nir_fadd(&b, early_inner, nir_fcos(&b, inner_v[i]));
      }

      nir_variable *inner_res =
         nir_local_variable_create(b.impl, glsl_float_type(), "inner_res");
      nir_store_var(&b, inner_res, early_inner, 1);

      nir_if *inner_if = nir_push_if(&b, nir_flt_imm(&b, id, 5.0));
      {
         nir_store_var(&b, inner_res, busy_region(early_inner), 1);
      }
      nir_pop_if(&b, inner_if);

      nir_def *acc = nir_load_var(&b, inner_res);
      for (unsigned i = 0; i < VALUES; ++i)
         acc = nir_fmul(&b, acc, inner_v[i]);
      nir_store_var(&b, outer_res, acc, 1);
   }
   nir_pop_if(&b, outer_if);

   nir_def *sum = nir_load_var(&b, outer_res);
   for (unsigned i = 0; i < VALUES; ++i)
      sum = nir_fmul(&b, sum, outer_v[i]);
   finish(sum);

   auto find_outer_inner = [&](nir_if **out_outer, nir_if **out_inner) {
      *out_outer = *out_inner = NULL;
      foreach_list_typed(nir_cf_node, node, node, &b.impl->body) {
         if (node->type == nir_cf_node_if) {
            *out_outer = nir_cf_node_as_if(node);
            break;
         }
      }
      ASSERT_NE(*out_outer, nullptr);
      foreach_list_typed(nir_cf_node, node, node, &(*out_outer)->then_list) {
         if (node->type == nir_cf_node_if) {
            *out_inner = nir_cf_node_as_if(node);
            break;
         }
      }
      ASSERT_NE(*out_inner, nullptr);
   };

   nir_if *oif = NULL, *iif = NULL;
   find_outer_inner(&oif, &iif);
   nir_metadata_require(b.impl, nir_metadata_block_index);
   unsigned pre_o = nir_cf_node_as_block(nir_cf_node_prev(&oif->cf_node))->index;
   unsigned aft_o = nir_cf_node_as_block(nir_cf_node_next(&oif->cf_node))->index;
   unsigned pre_i = nir_cf_node_as_block(nir_cf_node_prev(&iif->cf_node))->index;
   unsigned aft_i = nir_cf_node_as_block(nir_cf_node_next(&iif->cf_node))->index;
   unsigned last_ot = nir_if_last_then_block(oif)->index;

   EXPECT_GE(waiting_across(pre_o, aft_o, b.impl->num_blocks - 1), VALUES * 2u);
   EXPECT_GE(waiting_across(pre_i, aft_i, last_ot), VALUES * 2u);

   EXPECT_TRUE(run_ifs());

   find_outer_inner(&oif, &iif);
   nir_metadata_require(b.impl, nir_metadata_block_index);
   pre_o = nir_cf_node_as_block(nir_cf_node_prev(&oif->cf_node))->index;
   aft_o = nir_cf_node_as_block(nir_cf_node_next(&oif->cf_node))->index;
   pre_i = nir_cf_node_as_block(nir_cf_node_prev(&iif->cf_node))->index;
   aft_i = nir_cf_node_as_block(nir_cf_node_next(&iif->cf_node))->index;
   last_ot = nir_if_last_then_block(oif)->index;

   EXPECT_LE(waiting_across(pre_o, aft_o, b.impl->num_blocks - 1), 2u);
   EXPECT_LE(waiting_across(pre_i, aft_i, last_ot), 2u);
}

/* Disjoint if/else arm sinking (modeled on cs-0e7af2ce): phis from an earlier
 * pure if that are only read in the else arm sink into the else arm without
 * duplicating readonly loads, even when a final store follows the if. */
TEST_F(RematPastLoops, DisjointIfElseArmSink)
{
   nir_def *t[VALUES], *e[VALUES], *v[VALUES];
   nir_def *ts, *es;
   nir_if *prep = nir_push_if(&b, nir_flt_imm(&b, id, 4.0));
   for (unsigned i = 0; i < VALUES; ++i)
      t[i] = nir_load_global_constant(&b, 1, 32, nir_iadd_imm(&b, ptr, i * 4));
   ts = nir_load_global_constant(&b, 1, 32, nir_iadd_imm(&b, ptr, 128));
   nir_push_else(&b, prep);
   for (unsigned i = 0; i < VALUES; ++i)
      e[i] = nir_load_global_constant(
         &b, 1, 32, nir_iadd_imm(&b, ptr, (VALUES + i) * 4));
   es = nir_load_global_constant(&b, 1, 32, nir_iadd_imm(&b, ptr, 132));
   nir_pop_if(&b, prep);

   for (unsigned i = 0; i < VALUES; ++i)
      v[i] = nir_if_phi(&b, t[i], e[i]);
   nir_def *shared_v = nir_if_phi(&b, ts, es);

   nir_if *branch = nir_push_if(&b, nir_flt_imm(&b, id, 8.0));
   nir_def *res_then = busy_region(nir_fadd(&b, id, shared_v));
   nir_push_else(&b, branch);
   nir_def *res_else = shared_v;
   for (unsigned i = 0; i < VALUES; ++i)
      res_else = nir_fmul(&b, res_else, v[i]);
   nir_pop_if(&b, branch);

   finish(nir_if_phi(&b, res_then, res_else));
   /* Stale/trailing shader_info.writes_memory must not block sinking past an
    * earlier read-only region. */
   b.shader->info.writes_memory = true;

   auto find_last_if = [&]() -> nir_if * {
      nir_if *last = NULL;
      foreach_list_typed(nir_cf_node, node, node, &b.impl->body) {
         if (node->type == nir_cf_node_if)
            last = nir_cf_node_as_if(node);
      }
      return last;
   };

   nir_if *bif = find_last_if();
   ASSERT_NE(bif, nullptr);
   nir_metadata_require(b.impl, nir_metadata_block_index);
   unsigned pre_b = nir_cf_node_as_block(nir_cf_node_prev(&bif->cf_node))->index;
   unsigned fe_b = nir_if_first_else_block(bif)->index;
   unsigned le_b = nir_if_last_else_block(bif)->index;

   const unsigned initial_loads = (VALUES + 1) * 2u;
   EXPECT_EQ(count(nir_intrinsic_load_global_constant), initial_loads);
   EXPECT_GE(waiting_across(pre_b, fe_b, le_b), VALUES * 2u);

   EXPECT_TRUE(run_ifs());

   bif = find_last_if();
   ASSERT_NE(bif, nullptr);
   nir_metadata_require(b.impl, nir_metadata_block_index);
   pre_b = nir_cf_node_as_block(nir_cf_node_prev(&bif->cf_node))->index;
   fe_b = nir_if_first_else_block(bif)->index;
   le_b = nir_if_last_else_block(bif)->index;

   EXPECT_LE(waiting_across(pre_b, fe_b, le_b), 2u);
   EXPECT_EQ(count(nir_intrinsic_load_global_constant), initial_loads);
}

/* Negative soundness: a store inside an if blocks cloning loads past it. */
TEST_F(RematPastLoops, StoreInIfKeepsLoads)
{
   for (enum in_loop what : {NOTHING, STORE}) {
      ralloc_free(b.shader);
      init(MESA_SHADER_COMPUTE);
      nir_def *v[VALUES], *early = nir_imm_float(&b, 0);
      for (unsigned i = 0; i < VALUES; ++i) {
         v[i] = nir_load_global_constant(&b, 1, 32, nir_iadd_imm(&b, ptr, i * 4));
         early = nir_fadd(&b, early, v[i]);
      }
      nir_variable *res =
         nir_local_variable_create(b.impl, glsl_float_type(), "res");
      nir_store_var(&b, res, early, 1);
      nir_if *nif = nir_push_if(&b, nir_flt_imm(&b, id, 8.0));
      nir_store_var(&b, res, busy_region(early), 1);
      if (what == STORE)
         nir_store_shared(&b, nir_imm_int(&b, 1), nir_imm_int(&b, 0));
      nir_pop_if(&b, nif);

      nir_def *sum = nir_load_var(&b, res);
      for (unsigned i = 0; i < VALUES; ++i)
         sum = nir_fmul(&b, sum, v[i]);
      finish(sum);

      EXPECT_EQ(run_ifs(1, 8), what == NOTHING);
      EXPECT_EQ(count(nir_intrinsic_load_global_constant),
                what == NOTHING ? VALUES * 2u : VALUES);
   }
}

/* Negative soundness: demote in an if or narrowed execution into a branch arm
 * must keep derivatives from moving. */
TEST_F(RematPastLoops, DemoteAndNarrowedExecKeepDerivatives)
{
   for (bool with_demote : {false, true}) {
      ralloc_free(b.shader);
      init(MESA_SHADER_FRAGMENT);
      nir_def *v[VALUES], *early = nir_imm_float(&b, 0);
      for (unsigned i = 0; i < VALUES; ++i) {
         v[i] = nir_ddx(&b, nir_fmul_imm(&b, id, i + 1.5));
         early = nir_fadd(&b, early, v[i]);
      }
      nir_variable *res =
         nir_local_variable_create(b.impl, glsl_float_type(), "res");
      nir_store_var(&b, res, early, 1);
      nir_if *nif = nir_push_if(&b, nir_flt_imm(&b, id, 8.0));
      nir_store_var(&b, res, busy_region(early), 1);
      if (with_demote)
         nir_demote(&b);
      nir_pop_if(&b, nif);

      nir_def *sum = nir_load_var(&b, res);
      for (unsigned i = 0; i < VALUES; ++i)
         sum = nir_fmul(&b, sum, v[i]);
      finish(sum);

      EXPECT_EQ(run_ifs(), !with_demote);
      EXPECT_EQ(count(nir_intrinsic_ddx), !with_demote ? VALUES * 2u : VALUES);
   }

   /* Even without demote, sinking a derivative into an else arm narrows the
    * execution mask and must be rejected. */
   ralloc_free(b.shader);
   init(MESA_SHADER_FRAGMENT);
   nir_def *v[VALUES];
   for (unsigned i = 0; i < VALUES; ++i)
      v[i] = nir_ddx(&b, nir_fmul_imm(&b, id, i + 1.5));
   nir_if *branch = nir_push_if(&b, nir_flt_imm(&b, id, 8.0));
   nir_def *res_then = busy_region(id);
   nir_push_else(&b, branch);
   nir_def *res_else = id;
   for (unsigned i = 0; i < VALUES; ++i)
      res_else = nir_fmul(&b, res_else, v[i]);
   nir_pop_if(&b, branch);
   finish(nir_if_phi(&b, res_then, res_else));

   EXPECT_FALSE(run_ifs());
   EXPECT_EQ(count(nir_intrinsic_ddx), (unsigned)VALUES);
}

/* Negative soundness: values handed over from an arm whose sibling returns are
 * not backed by phis and must be kept fixed. */
TEST_F(RematPastLoops, ValuesBehindReturnInIfAreKept)
{
   nir_def *v[VALUES], *early = nir_imm_float(&b, 0);
   nir_if *ret_if = nir_push_if(&b, nir_flt_imm(&b, id, 3.0));
   nir_jump(&b, nir_jump_return);
   nir_push_else(&b, ret_if);
   for (unsigned i = 0; i < VALUES; ++i) {
      v[i] = nir_fmul_imm(&b, id, i + 1.5);
      early = nir_fadd(&b, early, v[i]);
   }
   nir_pop_if(&b, ret_if);

   nir_variable *res =
      nir_local_variable_create(b.impl, glsl_float_type(), "res");
   nir_store_var(&b, res, early, 1);
   nir_if *busy_if = nir_push_if(&b, nir_flt_imm(&b, id, 8.0));
   nir_store_var(&b, res, busy_region(early), 1);
   nir_pop_if(&b, busy_if);

   nir_def *sum = nir_load_var(&b, res);
   for (unsigned i = 0; i < VALUES; ++i)
      sum = nir_fmul(&b, sum, v[i]);
   finish(sum);

   EXPECT_FALSE(run_ifs());
}
