/* SPDX-License-Identifier: MIT */

#include <vector>
#include "compiler/nir/nir_builder.h"
#include <gtest/gtest.h>
extern "C" {
#include "agx_compiler.h"
#include "agx_nir.h"
}

namespace {

class PackDisjointPhis : public testing::Test {
 protected:
   PackDisjointPhis()
       : b(nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &agx_nir_options,
                                          "pack disjoint phis"))
   {
      out = nir_load_preamble(&b, 1, 64, .base = 0);
      c0 = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 4), 0);
      c1 = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 8), 0);
      c2 = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 12), 0);
      tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   }

   ~PackDisjointPhis()
   {
      ralloc_free(b.shader);
   }

   nir_def *make_val(unsigned tag, unsigned bit_size = 32)
   {
      nir_def *v = nir_iadd_imm(&b, tid, tag);
      return bit_size == 16 ? nir_u2u16(&b, v) : v;
   }

   void store(nir_def *val)
   {
      nir_def *v = val->bit_size == 32 ? val : nir_u2u32(&b, val);
      nir_store_global(&b, v, nir_iadd_imm(&b, out, 4 * stores++),
                       .align_mul = 4);
   }

   unsigned count_phis(nir_block *block, unsigned bit_size = 0)
   {
      unsigned count = 0;
      nir_foreach_phi(phi, block) {
         if (!bit_size || phi->def.bit_size == bit_size)
            ++count;
      }
      return count;
   }

   unsigned count_tag_cmps(nir_block *block)
   {
      unsigned count = 0;
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if ((alu->op == nir_op_ieq || alu->op == nir_op_ine) &&
             alu->src[0].src.ssa->bit_size == 16)
            ++count;
      }
      return count;
   }

   unsigned count_op(nir_block *block, nir_op op)
   {
      unsigned count = 0;
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_alu &&
             nir_instr_as_alu(instr)->op == op)
            ++count;
      }
      return count;
   }

   nir_phi_instr *create_header_phi(nir_block *preheader, nir_def *init_val)
   {
      nir_phi_instr *phi = nir_phi_instr_create(b.shader);
      nir_def_init(&phi->instr, &phi->def, 1, init_val->bit_size);
      nir_phi_instr_add_src(phi, preheader, init_val);
      return phi;
   }

   void finish_header_phi(nir_phi_instr *phi, nir_block *header,
                          nir_block *latch, nir_def *latch_val)
   {
      nir_phi_instr_add_src(phi, latch, latch_val);
      nir_cursor saved = b.cursor;
      b.cursor = nir_before_block(header);
      nir_builder_instr_insert(&b, &phi->instr);
      b.cursor = saved;
   }

   bool run()
   {
      nir_divergence_analysis(b.shader);
      nir_validate_shader(b.shader, "before pack disjoint phis");
      const bool progress = agx_nir_opt_pack_disjoint_phis(b.shader);
      nir_validate_shader(b.shader, "after pack disjoint phis");
      nir_opt_dce(b.shader);
      nir_validate_shader(b.shader, "after dce");
      return progress;
   }

   nir_builder b;
   nir_def *out, *c0, *c1, *c2, *tid;
   unsigned stores = 0;
};

} // namespace

/* A 3-way if/else-if/else cascade with 4 disjoint 32-bit fields per arm
 * packs 12 root PHIs into 4 shared 32-bit union slot PHIs + 1 16-bit tag PHI,
 * sharing the unpacked tag predicate per active mask within a use block. */
TEST_F(PackDisjointPhis, PacksThreeWayDisjointMergeTree)
{
   nir_def *a[4], *m[4], *z[4];
   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *one = nir_imm_int(&b, 0x3f800000);

   nir_if *outer = nir_push_if(&b, c0);
   for (unsigned i = 0; i < 4; ++i)
      a[i] = make_val(10 + i);
   nir_push_else(&b, outer);

   nir_if *inner = nir_push_if(&b, c1);
   for (unsigned i = 0; i < 4; ++i)
      m[i] = make_val(20 + i);
   nir_push_else(&b, inner);
   for (unsigned i = 0; i < 4; ++i)
      z[i] = make_val(30 + i);
   nir_pop_if(&b, inner);

   std::vector<nir_def *> inner_m, inner_z;
   for (unsigned i = 0; i < 4; ++i) {
      inner_m.push_back(nir_if_phi(&b, m[i], i == 0 ? one : zero));
      inner_z.push_back(nir_if_phi(&b, zero, z[i]));
   }
   nir_pop_if(&b, outer);

   nir_block *root = nir_cursor_current_block(b.cursor);
   std::vector<nir_def *> phis;
   for (unsigned i = 0; i < 4; ++i)
      phis.push_back(nir_if_phi(&b, a[i], zero));
   for (unsigned i = 0; i < 4; ++i)
      phis.push_back(nir_if_phi(&b, i == 0 ? one : zero, inner_m[i]));
   for (unsigned i = 0; i < 4; ++i)
      phis.push_back(nir_if_phi(&b, zero, inner_z[i]));

   ASSERT_EQ(count_phis(root), 12u);
   EXPECT_TRUE(agx_nir_has_pack_disjoint_phi_candidate(b.shader));

   /* Use all 12 PHIs in a single downstream block. */
   nir_push_if(&b, c2);
   nir_block *use_blk = nir_cursor_current_block(b.cursor);
   for (nir_def *p : phis)
      store(p);
   nir_pop_if(&b, NULL);

   ASSERT_TRUE(run());
   EXPECT_EQ(count_phis(root, 32), 4u);
   EXPECT_EQ(count_phis(root, 16), 1u);
   EXPECT_EQ(count_phis(root), 5u);
   /* At most one 16-bit tag comparison per distinct active mask (3 leaves). */
   EXPECT_LE(count_tag_cmps(use_blk), 3u);
   EXPECT_FALSE(agx_nir_opt_pack_disjoint_phis(b.shader));
}

/* Undef leaves do not inflate active masks, and an intermediate merge PHI
 * with an external use inside the inner merge block remains intact. */
TEST_F(PackDisjointPhis, HandlesUndefLeavesAndExternalIntermediateUse)
{
   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *undef = nir_undef(&b, 1, 32);
   nir_def *a[4], *m[4], *z[4];

   nir_if *outer = nir_push_if(&b, c0);
   for (unsigned i = 0; i < 4; ++i)
      a[i] = make_val(100 + i);
   nir_push_else(&b, outer);

   nir_if *inner = nir_push_if(&b, c1);
   for (unsigned i = 0; i < 4; ++i)
      m[i] = make_val(200 + i);
   nir_push_else(&b, inner);
   for (unsigned i = 0; i < 4; ++i)
      z[i] = make_val(300 + i);
   nir_pop_if(&b, inner);

   std::vector<nir_def *> inner_m, inner_z;
   for (unsigned i = 0; i < 4; ++i) {
      inner_m.push_back(nir_if_phi(&b, m[i], i == 0 ? undef : zero));
      inner_z.push_back(nir_if_phi(&b, zero, z[i]));
   }
   /* External use of inner_m[0] inside the inner merge block itself. */
   store(inner_m[0]);
   nir_pop_if(&b, outer);

   nir_block *root = nir_cursor_current_block(b.cursor);
   std::vector<nir_def *> phis;
   for (unsigned i = 0; i < 4; ++i)
      phis.push_back(nir_if_phi(&b, a[i], zero));
   for (unsigned i = 0; i < 4; ++i)
      phis.push_back(nir_if_phi(&b, zero, inner_m[i]));
   for (unsigned i = 0; i < 4; ++i)
      phis.push_back(nir_if_phi(&b, zero, inner_z[i]));

   nir_push_if(&b, c2);
   for (nir_def *p : phis)
      store(p);
   nir_pop_if(&b, NULL);

   ASSERT_TRUE(run());
   EXPECT_EQ(count_phis(root, 32), 4u);
   EXPECT_EQ(count_phis(root, 16), 1u);
}

/* A root PHI whose inner-node incoming value is computed in the inner merge
 * block (not an inner PHI) maintains valid SSA dominance when packed. */
TEST_F(PackDisjointPhis, PreservesNonPhiInnerNodeDominance)
{
   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *a[4], *m[4];

   nir_if *outer = nir_push_if(&b, c0);
   for (unsigned i = 0; i < 4; ++i)
      a[i] = make_val(10 + i);
   nir_push_else(&b, outer);

   nir_if *inner = nir_push_if(&b, c1);
   nir_def *t0 = make_val(20);
   nir_def *t1 = make_val(21);
   nir_push_else(&b, inner);
   nir_def *e0 = make_val(30);
   nir_def *e1 = make_val(31);
   nir_pop_if(&b, inner);

   /* Two inner PHIs so build_merge_tree expands the inner merge node, plus
    * values computed in the inner merge block itself (non-PHI node_val). */
   nir_def *ip0 = nir_if_phi(&b, t0, e0);
   nir_def *ip1 = nir_if_phi(&b, t1, e1);
   m[0] = nir_iadd_imm(&b, ip0, 1);
   m[1] = nir_iadd_imm(&b, ip1, 2);
   m[2] = nir_iadd(&b, ip0, ip1);
   m[3] = nir_ixor(&b, ip0, ip1);
   nir_pop_if(&b, outer);

   nir_block *root = nir_cursor_current_block(b.cursor);
   std::vector<nir_def *> phis;
   for (unsigned i = 0; i < 4; ++i)
      phis.push_back(nir_if_phi(&b, a[i], zero));
   for (unsigned i = 0; i < 4; ++i)
      phis.push_back(nir_if_phi(&b, zero, m[i]));
   /* Also pass ip0/ip1 through the root merge so build_merge_tree expands. */
   phis.push_back(nir_if_phi(&b, zero, ip0));
   phis.push_back(nir_if_phi(&b, zero, ip1));

   nir_push_if(&b, c2);
   for (nir_def *p : phis)
      store(p);
   nir_pop_if(&b, NULL);

   ASSERT_TRUE(run());
   /* 4 fields from leaf 0 pack with 4 of the 6 fields from leaves {1,2}. */
   EXPECT_LT(count_phis(root), 10u);
   EXPECT_EQ(count_phis(root, 16), 1u);
}

/* 16-bit and 32-bit candidates pack into separate same-width union bins. */
TEST_F(PackDisjointPhis, Packs16BitAnd32BitSeparately)
{
   nir_def *z32 = nir_imm_int(&b, 0);
   nir_def *z16 = nir_imm_intN_t(&b, 0, 16);
   nir_def *a32[2], *e32[2], *a16[4], *e16[4];

   nir_if *nif = nir_push_if(&b, c0);
   for (unsigned i = 0; i < 2; ++i)
      a32[i] = make_val(10 + i, 32);
   for (unsigned i = 0; i < 4; ++i)
      a16[i] = make_val(20 + i, 16);
   nir_push_else(&b, nif);
   for (unsigned i = 0; i < 2; ++i)
      e32[i] = make_val(30 + i, 32);
   for (unsigned i = 0; i < 4; ++i)
      e16[i] = make_val(40 + i, 16);
   nir_pop_if(&b, nif);

   nir_block *root = nir_cursor_current_block(b.cursor);
   std::vector<nir_def *> phis;
   for (unsigned i = 0; i < 2; ++i) {
      phis.push_back(nir_if_phi(&b, a32[i], z32));
      phis.push_back(nir_if_phi(&b, z32, e32[i]));
   }
   for (unsigned i = 0; i < 4; ++i) {
      phis.push_back(nir_if_phi(&b, a16[i], z16));
      phis.push_back(nir_if_phi(&b, z16, e16[i]));
   }

   nir_push_if(&b, c1);
   for (nir_def *p : phis)
      store(p);
   nir_pop_if(&b, NULL);

   ASSERT_TRUE(run());
   /* 4x32b -> 2x32b slots; 8x16b -> 4x16b slots + 1x16b tag = 5x16b phis. */
   EXPECT_EQ(count_phis(root, 32), 2u);
   EXPECT_EQ(count_phis(root, 16), 5u);
}

/* Dense PHIs, tiny savings (< 6 saved halves), and root-only uses stay
 * untouched. */
TEST_F(PackDisjointPhis, RespectsSavingsAndDenseGuards)
{
   enum Case { Dense, TooSmall, RootOnlyUse };
   for (Case c : {Dense, TooSmall, RootOnlyUse}) {
      SCOPED_TRACE(c);
      nir_builder local = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "pack guards");
      nir_def *p = nir_load_preamble(&local, 1, 64, .base = 0);
      nir_def *cond = nir_ine_imm(&local, nir_load_preamble(&local, 1, 32, .base = 4), 0);
      nir_def *c_late = nir_ine_imm(&local, nir_load_preamble(&local, 1, 32, .base = 8), 0);
      nir_def *id = nir_channel(&local, nir_load_global_invocation_id(&local, 32), 0);
      nir_def *zero = nir_imm_int(&local, 0);

      const unsigned n = c == TooSmall ? 2 : 4;
      std::vector<nir_def *> lhs(n), rhs(n);
      nir_if *nif = nir_push_if(&local, cond);
      for (unsigned i = 0; i < n; ++i)
         lhs[i] = nir_iadd_imm(&local, id, 10 + i);
      nir_push_else(&local, nif);
      for (unsigned i = 0; i < n; ++i)
         rhs[i] = nir_iadd_imm(&local, id, 20 + i);
      nir_pop_if(&local, nif);

      std::vector<nir_def *> phis;
      for (unsigned i = 0; i < n; ++i) {
         if (c == Dense) {
            phis.push_back(nir_if_phi(&local, lhs[i], rhs[i]));
         } else {
            phis.push_back(nir_if_phi(&local, lhs[i], zero));
            phis.push_back(nir_if_phi(&local, zero, rhs[i]));
         }
      }

      if (c != RootOnlyUse)
         nir_push_if(&local, c_late);
      unsigned off = 0;
      for (nir_def *v : phis)
         nir_store_global(&local, v, nir_iadd_imm(&local, p, 4 * off++),
                          .align_mul = 4);
      if (c != RootOnlyUse)
         nir_pop_if(&local, NULL);

      nir_divergence_analysis(local.shader);
      nir_validate_shader(local.shader, "before guard");
      EXPECT_FALSE(agx_nir_opt_pack_disjoint_phis(local.shader));
      nir_validate_shader(local.shader, "after guard");
      ralloc_free(local.shader);
   }
}

/* A loop-carried conditional-update reservoir (two nested keep-old merges plus
 * a post-loop default-masked exit merge) carries packed union slots and a
 * zero-initialized 16-bit tag through the loop header, update merges, and exit
 * merge without unpacking at the update edge. */
TEST_F(PackDisjointPhis, PacksLoopCarriedReservoirWithExitMerge)
{
   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *c_upd =
      nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 16), 0);
   nir_def *c_brk =
      nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 20), 0);

   nir_if *outer_if = nir_push_if(&b, c0);

   nir_loop *loop = nir_push_loop(&b);
   nir_block *preheader =
      nir_cf_node_as_block(nir_cf_node_prev(&loop->cf_node));

   std::vector<nir_phi_instr *> hdr_phis;
   for (unsigned i = 0; i < 8; ++i)
      hdr_phis.push_back(create_header_phi(preheader, zero));

   nir_def *a[4], *e[4];
   nir_if *cand_if = nir_push_if(&b, c1);
   for (unsigned i = 0; i < 4; ++i)
      a[i] = make_val(10 + i);
   nir_push_else(&b, cand_if);
   for (unsigned i = 0; i < 4; ++i)
      e[i] = make_val(20 + i);
   nir_pop_if(&b, cand_if);

   nir_block *root = nir_cursor_current_block(b.cursor);
   std::vector<nir_def *> root_phis;
   for (unsigned i = 0; i < 4; ++i)
      root_phis.push_back(nir_if_phi(&b, a[i], zero));
   for (unsigned i = 0; i < 4; ++i)
      root_phis.push_back(nir_if_phi(&b, zero, e[i]));

   /* Keep an in-loop use of two candidate fields outside root. */
   nir_push_if(&b, c2);
   store(root_phis[0]);
   store(root_phis[4]);
   nir_pop_if(&b, NULL);

   nir_if *upd_outer = nir_push_if(&b, c2);
   nir_if *upd_inner = nir_push_if(&b, c_upd);
   nir_block *upd_arm = nir_cursor_current_block(b.cursor);
   nir_push_else(&b, upd_inner);
   nir_pop_if(&b, upd_inner);

   nir_block *m1_blk = nir_cursor_current_block(b.cursor);
   std::vector<nir_def *> m1_phis;
   for (unsigned i = 0; i < 8; ++i)
      m1_phis.push_back(nir_if_phi(&b, root_phis[i], &hdr_phis[i]->def));

   nir_push_else(&b, upd_outer);
   nir_pop_if(&b, upd_outer);

   nir_block *m2_blk = nir_cursor_current_block(b.cursor);
   std::vector<nir_def *> m2_phis;
   for (unsigned i = 0; i < 8; ++i)
      m2_phis.push_back(nir_if_phi(&b, m1_phis[i], &hdr_phis[i]->def));

   nir_push_if(&b, c_brk);
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_block *header = nir_loop_first_block(loop);
   nir_block *latch = nir_cursor_current_block(b.cursor);
   for (unsigned i = 0; i < 8; ++i)
      finish_header_phi(hdr_phis[i], header, latch, m2_phis[i]);

   nir_pop_loop(&b, loop);
   nir_push_else(&b, outer_if);
   nir_pop_if(&b, outer_if);

   nir_block *exit_blk = nir_cursor_current_block(b.cursor);
   std::vector<nir_def *> exit_phis;
   for (unsigned i = 0; i < 8; ++i)
      exit_phis.push_back(nir_if_phi(&b, m2_phis[i], zero));

   nir_push_if(&b, c1);
   nir_block *post_use_blk = nir_cursor_current_block(b.cursor);
   for (nir_def *p : exit_phis)
      store(p);
   nir_pop_if(&b, NULL);

   ASSERT_TRUE(run());
   EXPECT_EQ(count_phis(root, 32), 4u);
   EXPECT_EQ(count_phis(root, 16), 1u);
   EXPECT_EQ(count_phis(header, 32), 4u);
   EXPECT_EQ(count_phis(header, 16), 1u);
   EXPECT_EQ(count_phis(m1_blk, 32), 4u);
   EXPECT_EQ(count_phis(m1_blk, 16), 1u);
   EXPECT_EQ(count_phis(m2_blk, 32), 4u);
   EXPECT_EQ(count_phis(m2_blk, 16), 1u);
   EXPECT_EQ(count_phis(exit_blk, 32), 4u);
   EXPECT_EQ(count_phis(exit_blk, 16), 1u);
   EXPECT_EQ(count_op(upd_arm, nir_op_bcsel), 0u);
   EXPECT_LE(count_tag_cmps(post_use_blk), 2u);
   EXPECT_FALSE(agx_nir_opt_pack_disjoint_phis(b.shader));
}

/* Direct post-loop uses (no exit merge) with a 3-leaf merge tree must use
 * `(tag & active_mask) != 0` instead of `tag != inactive_mask` when unpacking
 * a multi-leaf mask from a zero-initialized reservoir tag. */
TEST_F(PackDisjointPhis, PacksLoopReservoirWithoutExitMergeAndSafeZeroTag)
{
   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *c_upd =
      nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 16), 0);
   nir_def *c_brk =
      nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 20), 0);

   nir_loop *loop = nir_push_loop(&b);
   nir_block *preheader =
      nir_cf_node_as_block(nir_cf_node_prev(&loop->cf_node));

   std::vector<nir_phi_instr *> hdr_phis;
   for (unsigned i = 0; i < 8; ++i)
      hdr_phis.push_back(create_header_phi(preheader, zero));

   nir_def *a[4], *m[4], *z[4];
   nir_if *outer = nir_push_if(&b, c0);
   for (unsigned i = 0; i < 4; ++i)
      a[i] = make_val(10 + i);
   nir_push_else(&b, outer);
   nir_if *inner = nir_push_if(&b, c1);
   for (unsigned i = 0; i < 4; ++i)
      m[i] = make_val(20 + i);
   nir_push_else(&b, inner);
   for (unsigned i = 0; i < 4; ++i)
      z[i] = make_val(30 + i);
   nir_pop_if(&b, inner);

   std::vector<nir_def *> inner_mz;
   for (unsigned i = 0; i < 4; ++i)
      inner_mz.push_back(nir_if_phi(&b, m[i], z[i]));
   nir_pop_if(&b, outer);

   nir_block *root = nir_cursor_current_block(b.cursor);
   std::vector<nir_def *> root_phis;
   for (unsigned i = 0; i < 4; ++i)
      root_phis.push_back(nir_if_phi(&b, a[i], zero));
   for (unsigned i = 0; i < 4; ++i)
      root_phis.push_back(nir_if_phi(&b, zero, inner_mz[i]));

   nir_if *upd = nir_push_if(&b, c_upd);
   nir_push_else(&b, upd);
   nir_pop_if(&b, upd);

   nir_block *m1_blk = nir_cursor_current_block(b.cursor);
   std::vector<nir_def *> m1_phis;
   for (unsigned i = 0; i < 8; ++i)
      m1_phis.push_back(nir_if_phi(&b, root_phis[i], &hdr_phis[i]->def));

   nir_push_if(&b, c_brk);
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_block *header = nir_loop_first_block(loop);
   nir_block *latch = nir_cursor_current_block(b.cursor);
   for (unsigned i = 0; i < 8; ++i)
      finish_header_phi(hdr_phis[i], header, latch, m1_phis[i]);

   nir_pop_loop(&b, loop);

   nir_block *post_use_blk = nir_cursor_current_block(b.cursor);
   for (nir_def *p : m1_phis)
      store(p);

   ASSERT_TRUE(run());
   EXPECT_EQ(count_phis(root, 32), 4u);
   EXPECT_EQ(count_phis(root, 16), 1u);
   EXPECT_EQ(count_phis(header, 32), 4u);
   EXPECT_EQ(count_phis(header, 16), 1u);
   EXPECT_EQ(count_phis(m1_blk, 32), 4u);
   EXPECT_EQ(count_phis(m1_blk, 16), 1u);
   /* Multi-leaf mask (leaves {1,2}) must mask with iand since tag can be 0. */
   EXPECT_EQ(count_op(post_use_blk, nir_op_iand), 1u);
}

/* Reservoir packing must not fire when loop-header PHIs are read directly
 * inside the loop body or initialized to a non-default preheader value. */
TEST_F(PackDisjointPhis, SkipsUnsafeReservoirs)
{
   enum Case { InLoopHeaderRead, NonDefaultPreheader };
   for (Case cs : {InLoopHeaderRead, NonDefaultPreheader}) {
      SCOPED_TRACE(cs);
      nir_builder local = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "reservoir guards");
      nir_def *p = nir_load_preamble(&local, 1, 64, .base = 0);
      nir_def *cond0 =
         nir_ine_imm(&local, nir_load_preamble(&local, 1, 32, .base = 4), 0);
      nir_def *cond_upd =
         nir_ine_imm(&local, nir_load_preamble(&local, 1, 32, .base = 8), 0);
      nir_def *cond_brk =
         nir_ine_imm(&local, nir_load_preamble(&local, 1, 32, .base = 12), 0);
      nir_def *id =
         nir_channel(&local, nir_load_global_invocation_id(&local, 32), 0);
      nir_def *zero = nir_imm_int(&local, 0);
      nir_def *init_val =
         cs == NonDefaultPreheader ? nir_imm_int(&local, 7) : zero;
      unsigned off = 0;

      nir_loop *loop = nir_push_loop(&local);
      nir_block *preheader =
         nir_cf_node_as_block(nir_cf_node_prev(&loop->cf_node));

      std::vector<nir_phi_instr *> hdr_phis;
      for (unsigned i = 0; i < 8; ++i) {
         nir_phi_instr *hp = nir_phi_instr_create(local.shader);
         nir_def_init(&hp->instr, &hp->def, 1, 32);
         nir_phi_instr_add_src(hp, preheader, init_val);
         hdr_phis.push_back(hp);
      }

      if (cs == InLoopHeaderRead) {
         for (nir_phi_instr *hp : hdr_phis) {
            nir_store_global(&local, &hp->def,
                             nir_iadd_imm(&local, p, 4 * off++),
                             .align_mul = 4);
         }
      }

      nir_def *a[4], *e[4];
      nir_if *cand_if = nir_push_if(&local, cond0);
      for (unsigned i = 0; i < 4; ++i)
         a[i] = nir_iadd_imm(&local, id, 10 + i);
      nir_push_else(&local, cand_if);
      for (unsigned i = 0; i < 4; ++i)
         e[i] = nir_iadd_imm(&local, id, 20 + i);
      nir_pop_if(&local, cand_if);

      nir_block *root = nir_cursor_current_block(local.cursor);
      std::vector<nir_def *> root_phis;
      for (unsigned i = 0; i < 4; ++i)
         root_phis.push_back(nir_if_phi(&local, a[i], zero));
      for (unsigned i = 0; i < 4; ++i)
         root_phis.push_back(nir_if_phi(&local, zero, e[i]));

      nir_if *upd = nir_push_if(&local, cond_upd);
      nir_push_else(&local, upd);
      nir_pop_if(&local, upd);

      nir_block *m1_blk = nir_cursor_current_block(local.cursor);
      std::vector<nir_def *> m1_phis;
      for (unsigned i = 0; i < 8; ++i)
         m1_phis.push_back(nir_if_phi(&local, root_phis[i], &hdr_phis[i]->def));

      nir_push_if(&local, cond_brk);
      nir_jump(&local, nir_jump_break);
      nir_pop_if(&local, NULL);

      nir_block *header = nir_loop_first_block(loop);
      nir_block *latch = nir_cursor_current_block(local.cursor);
      for (unsigned i = 0; i < 8; ++i) {
         nir_phi_instr_add_src(hdr_phis[i], latch, m1_phis[i]);
         nir_cursor saved = local.cursor;
         local.cursor = nir_before_block(header);
         nir_builder_instr_insert(&local, &hdr_phis[i]->instr);
         local.cursor = saved;
      }
      nir_pop_loop(&local, loop);

      for (nir_def *v : m1_phis) {
         nir_store_global(&local, v, nir_iadd_imm(&local, p, 4 * off++),
                          .align_mul = 4);
      }

      nir_divergence_analysis(local.shader);
      nir_validate_shader(local.shader, "before reservoir guard");
      ASSERT_TRUE(agx_nir_opt_pack_disjoint_phis(local.shader));
      nir_validate_shader(local.shader, "after reservoir guard");
      nir_opt_dce(local.shader);
      nir_validate_shader(local.shader, "after reservoir guard dce");

      /* Root still packs (4 slots + 1 tag), but header and update stay raw. */
      EXPECT_EQ(count_phis(root, 32), 4u);
      EXPECT_EQ(count_phis(root, 16), 1u);
      EXPECT_EQ(count_phis(header, 32), 8u);
      EXPECT_EQ(count_phis(header, 16), 0u);
      EXPECT_EQ(count_phis(m1_blk, 32), 8u);
      EXPECT_EQ(count_phis(m1_blk, 16), 0u);
      ralloc_free(local.shader);
   }
}
