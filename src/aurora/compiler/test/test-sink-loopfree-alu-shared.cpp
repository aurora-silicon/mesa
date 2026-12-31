/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Tests for loop-free pure-ALU fanout rematerialization / if-diamond sinking
 * in agx_nir_opt_sink_fanout_across_ifs() and safe load_shared sinking /
 * re-issue splitting across non-shared side effects.
 */

#include <gtest/gtest.h>
#include <vector>

#include "compiler/nir/nir_builder.h"
#include "util/sparse_bitset.h"

extern "C" {
#include "agx_compiler.h"
#include "agx_nir.h"
}

namespace {

class SinkLoopfreeAluShared : public ::testing::Test {
 protected:
   void SetUp() override { glsl_type_singleton_init_or_ref(); }
   void TearDown() override { glsl_type_singleton_decref(); }
};

static unsigned
count_block_intrinsics(nir_block *blk, nir_intrinsic_op op)
{
   unsigned n = 0;
   nir_foreach_instr(instr, blk) {
      if (instr->type == nir_instr_type_intrinsic &&
          nir_instr_as_intrinsic(instr)->intrinsic == op)
         n++;
   }
   return n;
}

static unsigned
count_shader_intrinsics(nir_shader *s, nir_intrinsic_op op)
{
   unsigned n = 0;
   nir_foreach_block(blk, nir_shader_get_entrypoint(s))
      n += count_block_intrinsics(blk, op);
   return n;
}

static unsigned
count_shader_tex(nir_shader *s)
{
   unsigned n = 0;
   nir_foreach_block(blk, nir_shader_get_entrypoint(s)) {
      nir_foreach_instr(instr, blk) {
         if (instr->type == nir_instr_type_tex)
            n++;
      }
   }
   return n;
}

static unsigned
count_block_alu(nir_block *blk, nir_op op)
{
   unsigned n = 0;
   nir_foreach_instr(instr, blk) {
      if (instr->type == nir_instr_type_alu &&
          nir_instr_as_alu(instr)->op == op)
         n++;
   }
   return n;
}

/* Build `count` simultaneous live 32-bit values inside the current block so
 * its internal register demand exceeds `count * 2` halves (e.g. 60 -> 120h+). */
static nir_def *
emit_pressure_spike(nir_builder *b, nir_def *seed, unsigned count)
{
   std::vector<nir_def *> vals;
   vals.reserve(count);
   nir_def *base = nir_load_preamble(b, 1, 64, .base = 16);
   for (unsigned i = 0; i < count; ++i) {
      nir_def *addr = nir_iadd_imm(b, base, i * 4);
      nir_def *ld = nir_load_global(b, 1, 32, addr);
      vals.push_back(nir_fadd(b, ld, seed));
   }
   nir_def *acc = nir_imm_float(b, 0.0f);
   for (unsigned i = 0; i < count; ++i)
      acc = nir_fadd(b, acc, vals[i]);
   return acc;
}

static void
emit_bindless_img_store(nir_builder *b, nir_def *coord_x, nir_def *val)
{
   nir_def *handle = nir_bindless_image_agx(b, nir_imm_int(b, 0), .desc_set = 16);
   nir_def *coord =
      nir_vec4(b, coord_x, nir_imm_int(b, 0), nir_imm_int(b, 0), nir_imm_int(b, 0));
   nir_def *v4 = nir_vec4(b, val, val, val, val);
   nir_bindless_image_store(b, handle, coord, nir_imm_int(b, 0), v4,
                            nir_imm_int(b, 0),
                            .image_dim = GLSL_SAMPLER_DIM_2D,
                            .image_array = false, .format = PIPE_FORMAT_NONE,
                            .access = ACCESS_NON_READABLE,
                            .src_type = nir_type_float32);
}

/* 1. Positive: loop-free pure-ALU view-ray chains defined in b0 and used in b0,
 * b_mid, and b_late across high-pressure blocks are rematerialized into b_mid
 * and b_late with shared intermediate deduplication. */
TEST_F(SinkLoopfreeAluShared, LoopfreePureAluFanoutRematAndDedup)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "loopfree_alu_fanout");

   nir_def *lid = nir_load_local_invocation_id(&b);
   nir_def *tid = nir_channel(&b, lid, 0);
   nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *p_scale = nir_load_preamble(&b, 1, 32, .base = 8);
   nir_def *p_bias = nir_load_preamble(&b, 1, 32, .base = 10);
   nir_def *p_mat = nir_load_preamble(&b, 3, 32, .base = 24);
   nir_def *p_off = nir_load_preamble(&b, 3, 32, .base = 30);

   /* Live scalar carried through the whole shader (like pixel coordinate). */
   nir_def *px = nir_iadd(&b, tid, nir_load_preamble(&b, 1, 32, .base = 12));

   /* Shared intermediate cone (i2f32 + ffma) fanning out to 3 outputs. */
   nir_def *px_f = nir_i2f32(&b, px);
   nir_def *t = nir_ffma(&b, px_f, p_scale, p_bias);
   nir_def *r0 = nir_ffma(&b, nir_channel(&b, p_mat, 0), t, nir_channel(&b, p_off, 0));
   nir_def *r1 = nir_ffma(&b, nir_channel(&b, p_mat, 1), t, nir_channel(&b, p_off, 1));
   nir_def *r2 = nir_ffma(&b, nir_channel(&b, p_mat, 2), t, nir_channel(&b, p_off, 2));

   /* Early use in b0 (prevents single-LCA sinking). */
   nir_def *early = nir_fadd(&b, r0, nir_fadd(&b, r1, r2));

   nir_if *if1 = nir_push_if(&b, nir_ine_imm(&b, px, 0));
   nir_def *hot1 = emit_pressure_spike(&b, early, 64);
   nir_push_else(&b, if1);
   nir_pop_if(&b, if1);
   nir_def *p1 = nir_if_phi(&b, hot1, early);
   nir_block *b_mid = nir_cursor_current_block(b.cursor);

   /* Mid uses of r0, r1, r2 (and px stays live). */
   nir_def *mid = nir_fadd(&b, p1, nir_fadd(&b, r0, nir_fadd(&b, r1, r2)));
   mid = nir_fadd(&b, mid, nir_u2f32(&b, px));

   nir_if *if2 = nir_push_if(&b, nir_ine_imm(&b, px, 1));
   nir_def *hot2 = emit_pressure_spike(&b, mid, 64);
   nir_push_else(&b, if2);
   nir_pop_if(&b, if2);
   nir_def *p2 = nir_if_phi(&b, hot2, mid);
   nir_block *b_late = nir_cursor_current_block(b.cursor);

   /* Late uses of r0, r1, r2 and px. */
   nir_def *res = nir_fadd(&b, p2, nir_fadd(&b, r0, nir_fadd(&b, r1, r2)));
   res = nir_fadd(&b, res, nir_u2f32(&b, px));
   nir_store_global(&b, res, out_ptr);

   nir_validate_shader(b.shader, "before");
   EXPECT_TRUE(
      agx_nir_opt_sink_fanout_across_ifs(b.shader, AGX_ISA_ENCODING_AGX3B));
   nir_validate_shader(b.shader, "after");

   /* Shared intermediate i2f32 must be deduplicated to exactly 1 clone per
    * remote target block, not 3 copies. */
   EXPECT_EQ(count_block_alu(b_mid, nir_op_i2f32), 1u);
   EXPECT_EQ(count_block_alu(b_late, nir_op_i2f32), 1u);
   EXPECT_EQ(count_block_alu(b_mid, nir_op_ffma), 4u);
   EXPECT_EQ(count_block_alu(b_late, nir_op_ffma), 4u);

   /* Original r0, r1, r2 must no longer be live-in at the hot block. */
   nir_metadata_require(b.impl, nir_metadata_live_defs);
   nir_block *hot1_blk = nir_if_first_then_block(if1);
   EXPECT_FALSE(u_sparse_bitset_test(&hot1_blk->live_in, r0->index));
   EXPECT_FALSE(u_sparse_bitset_test(&hot1_blk->live_in, r1->index));
   EXPECT_FALSE(u_sparse_bitset_test(&hot1_blk->live_in, r2->index));

   ralloc_free(b.shader);
}

/* 2. Positive: loop-free if-diamond fanout sinking across a high-pressure
 * nested if (without any loop in the shader). */
TEST_F(SinkLoopfreeAluShared, LoopfreeIfDiamondPureAluFanout)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "loopfree_if_diamond");

   nir_def *lid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *in_ptr = nir_load_preamble(&b, 1, 64, .base = 8);
   nir_def *base_v = nir_load_global(&b, 1, 32, in_ptr);

   /* Fanout pure-ALU defs in `before` (1 scalar -> 4 outputs = 8h). */
   nir_def *a0 = nir_fadd_imm(&b, base_v, 1.0f);
   nir_def *a1 = nir_fmul_imm(&b, base_v, 2.0f);
   nir_def *a2 = nir_fadd_imm(&b, base_v, 3.0f);
   nir_def *a3 = nir_fmul_imm(&b, base_v, 4.0f);

   nir_if *outer = nir_push_if(&b, nir_ine_imm(&b, lid, 0));
   {
      nir_if *inner = nir_push_if(&b, nir_ine_imm(&b, lid, 1));
      nir_def *sp = emit_pressure_spike(&b, nir_u2f32(&b, lid), 64);
      nir_push_else(&b, inner);
      nir_def *zero = nir_imm_float(&b, 0.0f);
      nir_pop_if(&b, inner);
      nir_def *inner_v = nir_if_phi(&b, sp, zero);
      /* Tail uses a0..a3 + base_v so tail already has base_v live-in. */
      nir_def *tail_sum =
         nir_fadd(&b, inner_v,
                  nir_fadd(&b, nir_fadd(&b, a0, a1), nir_fadd(&b, a2, a3)));
      tail_sum = nir_fadd(&b, tail_sum, base_v);
      nir_store_global(&b, tail_sum, out_ptr);
   }
   nir_push_else(&b, outer);
   nir_pop_if(&b, outer);

   /* Merge also uses a0..a3 (so lca(tail, merge) == before). */
   nir_def *merge_sum =
      nir_fadd(&b, nir_fadd(&b, a0, a1), nir_fadd(&b, a2, a3));
   nir_store_global(&b, merge_sum, nir_iadd_imm(&b, out_ptr, 4));

   nir_validate_shader(b.shader, "before");
   EXPECT_TRUE(
      agx_nir_opt_sink_fanout_across_ifs(b.shader, AGX_ISA_ENCODING_AGX3B));
   nir_validate_shader(b.shader, "after");

   nir_metadata_require(b.impl, nir_metadata_live_defs);
   nir_block *outer_first = nir_if_first_then_block(outer);
   EXPECT_FALSE(u_sparse_bitset_test(&outer_first->live_in, a0->index));
   EXPECT_FALSE(u_sparse_bitset_test(&outer_first->live_in, a1->index));
   EXPECT_FALSE(u_sparse_bitset_test(&outer_first->live_in, a2->index));
   EXPECT_FALSE(u_sparse_bitset_test(&outer_first->live_in, a3->index));

   ralloc_free(b.shader);
}

/* 3. Positive: safe load_shared sinks to LCA across bindless_image_store when
 * there is no store_shared, shared atomic, or barrier in between. */
TEST_F(SinkLoopfreeAluShared, LoadSharedLcaSinkAcrossBindlessImageStore)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "load_shared_lca_img_store");
   b.shader->info.shared_size = 512;

   nir_def *lid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *off = nir_u2u16(&b, nir_ishl_imm(&b, lid, 4));
   nir_block *b0 = nir_cursor_current_block(b.cursor);

   nir_def *sh = nir_load_shared(&b, 4, 32, off, .base = 0,
                                 .access = ACCESS_CAN_SPECULATE,
                                 .align_mul = 16);

   nir_if *nif = nir_push_if(&b, nir_ine_imm(&b, lid, 0));
   nir_def *sp = emit_pressure_spike(&b, nir_u2f32(&b, lid), 60);
   emit_bindless_img_store(&b, lid, sp);
   nir_push_else(&b, nif);
   nir_def *zero = nir_imm_float(&b, 0.0f);
   nir_pop_if(&b, nif);
   nir_def *p = nir_if_phi(&b, sp, zero);
   nir_block *b_merge = nir_cursor_current_block(b.cursor);

   nir_def *sum = nir_fadd(&b, p, nir_channel(&b, sh, 0));
   sum = nir_fadd(&b, sum, nir_channel(&b, sh, 1));
   sum = nir_fadd(&b, sum, nir_channel(&b, sh, 2));
   sum = nir_fadd(&b, sum, nir_channel(&b, sh, 3));
   nir_store_global(&b, sum, out_ptr);

   nir_validate_shader(b.shader, "before");
   EXPECT_TRUE(agx_nir_opt_sink_to_lca(b.shader));
   nir_validate_shader(b.shader, "after");

   EXPECT_EQ(count_block_intrinsics(b0, nir_intrinsic_load_shared), 0u);
   EXPECT_EQ(count_block_intrinsics(b_merge, nir_intrinsic_load_shared), 1u);

   ralloc_free(b.shader);
}

/* 4. Positive: load_shared used both early and late across a hot block and
 * bindless_image_store is safely re-issued in the late block (with its
 * local_invocation_id address cone rematerialized). */
TEST_F(SinkLoopfreeAluShared, LoadSharedSplitAcrossHotBlockAndImageStore)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "load_shared_split_img_store");
   b.shader->info.shared_size = 512;

   nir_def *lid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *off = nir_u2u16(&b, nir_ishl_imm(&b, lid, 4));
   nir_block *b0 = nir_cursor_current_block(b.cursor);

   nir_def *sh = nir_load_shared(&b, 4, 32, off, .base = 0,
                                 .access = ACCESS_CAN_SPECULATE,
                                 .align_mul = 16);
   nir_def *early = nir_channel(&b, sh, 0);

   nir_if *nif = nir_push_if(&b, nir_ine_imm(&b, lid, 0));
   nir_def *sp = emit_pressure_spike(&b, early, 64);
   emit_bindless_img_store(&b, lid, sp);
   nir_push_else(&b, nif);
   nir_pop_if(&b, nif);
   nir_def *p = nir_if_phi(&b, sp, early);
   nir_block *b_late = nir_cursor_current_block(b.cursor);

   nir_def *sum = nir_fadd(&b, p, nir_channel(&b, sh, 1));
   sum = nir_fadd(&b, sum, nir_channel(&b, sh, 2));
   sum = nir_fadd(&b, sum, nir_channel(&b, sh, 3));
   nir_store_global(&b, sum, out_ptr);

   nir_validate_shader(b.shader, "before");
   EXPECT_TRUE(
      agx_nir_opt_sink_fanout_across_ifs(b.shader, AGX_ISA_ENCODING_AGX3B));
   nir_validate_shader(b.shader, "after");

   EXPECT_EQ(count_block_intrinsics(b0, nir_intrinsic_load_shared), 1u);
   EXPECT_EQ(count_block_intrinsics(b_late, nir_intrinsic_load_shared), 1u);

   nir_metadata_require(b.impl, nir_metadata_live_defs);
   nir_block *hot_blk = nir_if_first_then_block(nif);
   EXPECT_FALSE(u_sparse_bitset_test(&hot_blk->live_in, sh->index));

   ralloc_free(b.shader);
}

enum shared_blocker_kind {
   BLOCKER_STORE_SHARED,
   BLOCKER_SHARED_ATOMIC,
   BLOCKER_BARRIER,
};

static void
run_shared_blocker_negative_test(enum shared_blocker_kind kind, bool use_early)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "load_shared_blocker_neg");
   b.shader->info.shared_size = 512;

   nir_def *lid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *off = nir_u2u16(&b, nir_ishl_imm(&b, lid, 4));
   nir_block *b0 = nir_cursor_current_block(b.cursor);

   nir_def *sh = nir_load_shared(&b, 4, 32, off, .base = 0,
                                 .access = ACCESS_CAN_SPECULATE,
                                 .align_mul = 16);
   nir_def *seed = use_early ? nir_channel(&b, sh, 0) : nir_u2f32(&b, lid);

   nir_if *nif = nir_push_if(&b, nir_ine_imm(&b, lid, 0));
   nir_def *sp = emit_pressure_spike(&b, seed, 64);
   if (kind == BLOCKER_STORE_SHARED) {
      nir_store_shared(&b, nir_imm_int(&b, 0), nir_imm_intN_t(&b, 0, 16),
                       .align_mul = 4);
   } else if (kind == BLOCKER_SHARED_ATOMIC) {
      nir_shared_atomic(&b, 32, nir_imm_intN_t(&b, 0, 16), nir_imm_int(&b, 1),
                        .atomic_op = nir_atomic_op_iadd);
   } else {
      nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                  .memory_scope = SCOPE_WORKGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_mem_shared);
   }
   nir_push_else(&b, nif);
   nir_pop_if(&b, nif);
   nir_def *p = nir_if_phi(&b, sp, seed);
   nir_block *b_late = nir_cursor_current_block(b.cursor);

   nir_def *sum = nir_fadd(&b, p, nir_channel(&b, sh, 1));
   sum = nir_fadd(&b, sum, nir_channel(&b, sh, 2));
   nir_store_global(&b, sum, out_ptr);

   nir_validate_shader(b.shader, "before");
   EXPECT_FALSE(agx_nir_opt_sink_to_lca(b.shader));
   EXPECT_FALSE(
      agx_nir_opt_sink_fanout_across_ifs(b.shader, AGX_ISA_ENCODING_AGX3B));
   nir_validate_shader(b.shader, "after");

   EXPECT_EQ(count_block_intrinsics(b0, nir_intrinsic_load_shared), 1u);
   EXPECT_EQ(count_block_intrinsics(b_late, nir_intrinsic_load_shared), 0u);

   ralloc_free(b.shader);
}

/* 5-7. Negative: store_shared, shared_atomic, and workgroup barrier MUST block
 * both LCA sinking and re-issue splitting of load_shared. */
TEST_F(SinkLoopfreeAluShared, BlocksLoadSharedAcrossStoreShared)
{
   run_shared_blocker_negative_test(BLOCKER_STORE_SHARED, false);
   run_shared_blocker_negative_test(BLOCKER_STORE_SHARED, true);
}

TEST_F(SinkLoopfreeAluShared, BlocksLoadSharedAcrossSharedAtomic)
{
   run_shared_blocker_negative_test(BLOCKER_SHARED_ATOMIC, false);
   run_shared_blocker_negative_test(BLOCKER_SHARED_ATOMIC, true);
}

TEST_F(SinkLoopfreeAluShared, BlocksLoadSharedAcrossWorkgroupBarrier)
{
   run_shared_blocker_negative_test(BLOCKER_BARRIER, false);
   run_shared_blocker_negative_test(BLOCKER_BARRIER, true);
}

/* 8. Negative: volatile / coherent load_shared MUST NOT sink or split. */
TEST_F(SinkLoopfreeAluShared, BlocksVolatileOrCoherentLoadShared)
{
   for (enum gl_access_qualifier acc : {ACCESS_VOLATILE, ACCESS_COHERENT}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "load_shared_volatile_neg");
      b.shader->info.shared_size = 512;

      nir_def *lid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *off = nir_u2u16(&b, nir_ishl_imm(&b, lid, 4));
      nir_block *b0 = nir_cursor_current_block(b.cursor);

      nir_def *sh = nir_load_shared(&b, 4, 32, off, .base = 0, .access = acc,
                                    .align_mul = 16);

      nir_if *nif = nir_push_if(&b, nir_ine_imm(&b, lid, 0));
      nir_def *sp = emit_pressure_spike(&b, nir_u2f32(&b, lid), 64);
      nir_push_else(&b, nif);
      nir_def *zero = nir_imm_float(&b, 0.0f);
      nir_pop_if(&b, nif);
      nir_def *p = nir_if_phi(&b, sp, zero);
      nir_block *b_late = nir_cursor_current_block(b.cursor);

      nir_def *sum = nir_fadd(&b, p, nir_channel(&b, sh, 0));
      nir_store_global(&b, sum, out_ptr);

      nir_validate_shader(b.shader, "before");
      EXPECT_FALSE(agx_nir_opt_sink_to_lca(b.shader));
      EXPECT_FALSE(
         agx_nir_opt_sink_fanout_across_ifs(b.shader, AGX_ISA_ENCODING_AGX3B));
      EXPECT_EQ(count_block_intrinsics(b0, nir_intrinsic_load_shared), 1u);
      EXPECT_EQ(count_block_intrinsics(b_late, nir_intrinsic_load_shared), 0u);
      ralloc_free(b.shader);
   }
}

/* 9. Negative: texture loads (txf) MUST NEVER be cloned or split by
 * agx_nir_opt_sink_fanout_across_ifs (preserves texture bursts). */
TEST_F(SinkLoopfreeAluShared, NeverClonesOrSplitsTextureLoads)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "never_clone_tex");

   nir_def *lid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 0);

   nir_tex_instr *tex = nir_tex_instr_create(b.shader, 2);
   tex->op = nir_texop_txf;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->dest_type = nir_type_float32;
   tex->coord_components = 2;
   tex->src[0] = nir_tex_src_for_ssa(
      nir_tex_src_coord, nir_vec2(&b, lid, nir_imm_int(&b, 0)));
   tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_int(&b, 0));
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(&b, &tex->instr);

   nir_def *early = nir_channel(&b, &tex->def, 0);
   nir_if *nif = nir_push_if(&b, nir_ine_imm(&b, lid, 0));
   nir_def *sp = emit_pressure_spike(&b, early, 64);
   nir_push_else(&b, nif);
   nir_pop_if(&b, nif);
   nir_def *p = nir_if_phi(&b, sp, early);

   nir_def *sum = nir_fadd(&b, p, nir_channel(&b, &tex->def, 1));
   nir_store_global(&b, sum, out_ptr);

   nir_validate_shader(b.shader, "before");
   EXPECT_FALSE(
      agx_nir_opt_sink_fanout_across_ifs(b.shader, AGX_ISA_ENCODING_AGX3B));
   EXPECT_EQ(count_shader_tex(b.shader), 1u);

   ralloc_free(b.shader);
}

/* 10. Negative: low-pressure loop-free shaders (< 112h) MUST NOT bloat. */
TEST_F(SinkLoopfreeAluShared, LowPressureLoopfreeShaderUnchanged)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "low_pressure_loopfree");

   nir_def *lid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *p_scale = nir_load_preamble(&b, 1, 32, .base = 8);
   nir_def *px = nir_iadd(&b, lid, nir_load_preamble(&b, 1, 32, .base = 12));
   nir_def *r = nir_fmul(&b, nir_i2f32(&b, px), p_scale);

   nir_if *nif = nir_push_if(&b, nir_ine_imm(&b, px, 0));
   nir_def *sp = emit_pressure_spike(&b, r, 10);
   nir_push_else(&b, nif);
   nir_pop_if(&b, nif);
   nir_def *p = nir_if_phi(&b, sp, r);

   nir_def *res = nir_fadd(&b, p, nir_fadd(&b, r, nir_u2f32(&b, px)));
   nir_store_global(&b, res, out_ptr);

   nir_validate_shader(b.shader, "before");
   EXPECT_FALSE(
      agx_nir_opt_sink_fanout_across_ifs(b.shader, AGX_ISA_ENCODING_AGX3B));

   ralloc_free(b.shader);
}

/* 11. Negative: load_shared before a divergent if MUST NOT sink into `then`
 * when the sibling `else` branch contains a store_shared. */
TEST_F(SinkLoopfreeAluShared, BlocksLoadSharedIntoIfWhenSiblingStoresShared)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "load_shared_sibling_store");
   b.shader->info.shared_size = 512;

   nir_def *lid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *off = nir_u2u16(&b, nir_ishl_imm(&b, lid, 4));
   nir_block *b0 = nir_cursor_current_block(b.cursor);

   nir_def *sh = nir_load_shared(&b, 4, 32, off, .base = 0,
                                 .access = ACCESS_CAN_SPECULATE,
                                 .align_mul = 16);
   nir_def *sp0 = emit_pressure_spike(&b, nir_u2f32(&b, lid), 64);

   nir_if *nif = nir_push_if(&b, nir_ine_imm(&b, lid, 0));
   nir_def *use_then = nir_fadd(&b, sp0, nir_channel(&b, sh, 0));
   nir_store_global(&b, use_then, out_ptr);
   nir_push_else(&b, nif);
   nir_store_shared(&b, nir_imm_int(&b, 42), nir_imm_intN_t(&b, 0, 16),
                    .align_mul = 4);
   nir_pop_if(&b, nif);

   nir_validate_shader(b.shader, "before");
   EXPECT_FALSE(agx_nir_opt_sink_to_lca(b.shader));
   EXPECT_FALSE(
      agx_nir_opt_sink_fanout_across_ifs(b.shader, AGX_ISA_ENCODING_AGX3B));
   EXPECT_EQ(count_block_intrinsics(b0, nir_intrinsic_load_shared), 1u);
   EXPECT_EQ(count_shader_intrinsics(b.shader, nir_intrinsic_load_shared), 1u);

   ralloc_free(b.shader);
}

/* 12. Positive / ordering safety: when re-issued into a late block that has a
 * store_shared before the late use, the cloned load_shared MUST be placed
 * strictly BEFORE that store_shared. */
TEST_F(SinkLoopfreeAluShared, LoadSharedSplitPlacedBeforeStoreSharedInTarget)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "load_shared_target_order");
   b.shader->info.shared_size = 512;

   nir_def *lid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *off = nir_u2u16(&b, nir_ishl_imm(&b, lid, 4));

   nir_def *sh = nir_load_shared(&b, 4, 32, off, .base = 0,
                                 .access = ACCESS_CAN_SPECULATE,
                                 .align_mul = 16);
   nir_def *early = nir_channel(&b, sh, 0);

   nir_if *nif = nir_push_if(&b, nir_ine_imm(&b, lid, 0));
   nir_def *sp = emit_pressure_spike(&b, early, 64);
   nir_push_else(&b, nif);
   nir_pop_if(&b, nif);
   nir_def *p = nir_if_phi(&b, sp, early);
   nir_block *b_late = nir_cursor_current_block(b.cursor);

   /* store_shared happens BEFORE the late use of `sh` inside `b_late`. */
   nir_store_shared(&b, nir_imm_int(&b, 7), nir_imm_intN_t(&b, 0, 16),
                    .align_mul = 4);
   nir_def *sum = nir_fadd(&b, p, nir_channel(&b, sh, 1));
   nir_store_global(&b, sum, out_ptr);

   nir_validate_shader(b.shader, "before");
   EXPECT_TRUE(
      agx_nir_opt_sink_fanout_across_ifs(b.shader, AGX_ISA_ENCODING_AGX3B));
   nir_validate_shader(b.shader, "after");

   nir_index_instrs(b.impl);
   unsigned ld_idx = UINT32_MAX, st_idx = UINT32_MAX;
   nir_foreach_instr(instr, b_late) {
      if (instr->type != nir_instr_type_intrinsic)
         continue;
      nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
      if (op == nir_intrinsic_load_shared && ld_idx == UINT32_MAX)
         ld_idx = instr->index;
      if (op == nir_intrinsic_store_shared && st_idx == UINT32_MAX)
         st_idx = instr->index;
   }
   ASSERT_NE(ld_idx, UINT32_MAX);
   ASSERT_NE(st_idx, UINT32_MAX);
   EXPECT_LT(ld_idx, st_idx);

   ralloc_free(b.shader);
}

} // namespace
