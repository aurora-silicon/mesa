/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <gtest/gtest.h>
#include "agx_test.h"

extern "C" {
#include "compiler/nir/nir_builder.h"
#include "agx_compile.h"
#include "agx_nir.h"
#include "agx_shader_profile.h"
#include "aurora/lib/agx_chip.h"
}

class DivergentRecordBounds : public testing::Test {
 protected:
   DivergentRecordBounds() { glsl_type_singleton_init_or_ref(); }
   ~DivergentRecordBounds() { glsl_type_singleton_decref(); }
};

namespace {

static const enum gl_access_qualifier kRobustReadAccess =
   (enum gl_access_qualifier)(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER |
                              ACCESS_CAN_SPECULATE |
                              ACCESS_ROBUST_PER_COMPONENT);

struct stats {
   unsigned bounds_agx;
   unsigned bounds_lt_agx;
   unsigned usub_sat;
   unsigned umax;
   unsigned folded_loads;
   unsigned unfolded_loads;
   unsigned can_speculate_loads;
   unsigned robust_loads;
   unsigned ifs;
   unsigned phis;
};

static void
count_cf(struct exec_list *cf_list, struct stats *s)
{
   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      switch (node->type) {
      case nir_cf_node_block: {
         nir_block *blk = nir_cf_node_as_block(node);
         nir_foreach_instr(instr, blk) {
            if (instr->type == nir_instr_type_phi) {
               s->phis++;
            } else if (instr->type == nir_instr_type_alu) {
               nir_alu_instr *alu = nir_instr_as_alu(instr);
               if (alu->op == nir_op_bounds_agx)
                  s->bounds_agx++;
               else if (alu->op == nir_op_bounds_lt_agx)
                  s->bounds_lt_agx++;
               else if (alu->op == nir_op_usub_sat)
                  s->usub_sat++;
               else if (alu->op == nir_op_umax)
                  s->umax++;
            } else if (instr->type == nir_instr_type_intrinsic) {
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic == nir_intrinsic_load_agx) {
                  int16_t boff =
                     (int16_t)(nir_intrinsic_base(intr) >>
                               AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT);
                  if (boff != 0)
                     s->folded_loads++;
                  else
                     s->unfolded_loads++;
                  if (nir_intrinsic_access(intr) & ACCESS_CAN_SPECULATE)
                     s->can_speculate_loads++;
                  if (nir_intrinsic_access(intr) & ACCESS_ROBUST_PER_COMPONENT)
                     s->robust_loads++;
               }
            }
         }
         break;
      }
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         s->ifs++;
         count_cf(&nif->then_list, s);
         count_cf(&nif->else_list, s);
         break;
      }
      case nir_cf_node_loop: {
         count_cf(&nir_cf_node_as_loop(node)->body, s);
         break;
      }
      default:
         break;
      }
   }
}

static nir_if *
find_guard_if(nir_shader *s)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(s);
   foreach_list_typed(nir_cf_node, node, node, &impl->body) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         nir_alu_instr *alu = nir_def_as_alu_or_null(nif->condition.ssa);
         if (alu && alu->op == nir_op_ult)
            return nif;
      }
   }
   return NULL;
}

static void
emit_store_uvs_vec4(nir_builder *b, nir_def *v0, nir_def *v1, nir_def *v2,
                    nir_def *v3, unsigned base)
{
   nir_store_uvs_agx(b, v0, nir_imm_intN_t(b, base + 0, 16));
   nir_store_uvs_agx(b, v1, nir_imm_intN_t(b, base + 1, 16));
   nir_store_uvs_agx(b, v2, nir_imm_intN_t(b, base + 2, 16));
   nir_store_uvs_agx(b, v3, nir_imm_intN_t(b, base + 3, 16));
}

static void
emit_bone_record(nir_builder *b, nir_def *ptr, nir_def *size, nir_def *root,
                 nir_def *out[12], bool already_folded_rem = false)
{
   nir_def *root_rem = already_folded_rem ? nir_usub_sat(b, size, root) : NULL;
   for (unsigned r = 0; r < 3; r++) {
      nir_def *off = r ? nir_iadd_imm(b, root, 16 * r) : root;
      nir_def *ld = nir_load_agx(b, 4, 32, ptr, off,
                                 .access = kRobustReadAccess,
                                 .base = (int)AGX_NIR_MEMORY_INDEX_BYTES,
                                 .format = PIPE_FORMAT_R32_UINT,
                                 .sign_extend = 0);
      nir_def *rem = already_folded_rem ? root_rem : nir_usub_sat(b, size, off);
      for (unsigned c = 0; c < 4; c++) {
         unsigned imm =
            already_folded_rem ? (16 * r + 4 * (c + 1)) : 4 * (c + 1);
         out[4 * r + c] =
            nir_bounds_agx(b, nir_channel(b, ld, c), nir_imm_int(b, imm), rem);
      }
   }
}

static void
run_pass_and_cleanup(nir_shader *s, bool fold_byte_offsets = true)
{
   nir_divergence_analysis(s);
   ASSERT_TRUE(agx_nir_opt_divergent_record_bounds(s, fold_byte_offsets));
   nir_lower_all_phis_to_scalar(s);
   nir_opt_copy_prop(s);
   nir_opt_cse(s);
   nir_opt_dce(s);
   nir_divergence_analysis(s);
   nir_validate_shader(s, "divergent_record_bounds");
}

/* 4-bone shadow VS with imadshl_agx address chains and position-only output:
 * must coalesce all 4 records behind 1 ult(umax(r0..r3), usub_sat(size, 47)),
 * fold +16/+32 into memory_byte_offset on fast path, strip ACCESS_CAN_SPECULATE,
 * preserve exact slow path, and minimize join PHIs down to 3 position scalars. */
TEST_F(DivergentRecordBounds, FourBoneImadshlMinimizesToThreePhis)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "four_bone_shadow");
   b.shader->info.internal = false;

   nir_def *vid = nir_load_vertex_id(&b);
   nir_def *bone_ptr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *bone_size = nir_load_preamble(&b, 1, 32, .base = 4);
   nir_def *stride = nir_load_preamble(&b, 1, 32, .base = 6);
   nir_def *base_off = nir_load_preamble(&b, 1, 32, .base = 8);
   nir_def *idx_word = nir_load_constant_agx(
      &b, 1, 32, bone_ptr, nir_imul_imm(&b, vid, 4),
      .access = ACCESS_CAN_SPECULATE, .base = 0,
      .format = PIPE_FORMAT_R32_UINT, .sign_extend = 0);
   nir_def *w = nir_load_constant_agx(
      &b, 4, 32, bone_ptr, nir_imul_imm(&b, vid, 16),
      .access = ACCESS_CAN_SPECULATE, .base = 0,
      .format = PIPE_FORMAT_R32_UINT, .sign_extend = 0);
   nir_def *px = nir_u2f32(&b, vid);
   nir_def *py = nir_fadd_imm(&b, px, 1.0f);
   nir_def *pz = nir_fadd_imm(&b, px, 2.0f);

   nir_def *acc[12] = {};
   for (unsigned k = 0; k < 4; k++) {
      nir_def *bi = nir_iand_imm(&b, nir_ushr_imm(&b, idx_word, k * 8), 0xff);
      nir_def *root =
         nir_imadshl_agx(&b, bi, stride, base_off, nir_imm_int(&b, 0));
      nir_def *m[12];
      emit_bone_record(&b, bone_ptr, bone_size, root, m);
      nir_def *wk = nir_channel(&b, w, k);
      for (unsigned i = 0; i < 12; i++)
         acc[i] = k == 0 ? nir_fmul(&b, m[i], wk) : nir_ffma(&b, m[i], wk, acc[i]);
   }

   nir_def *sx = nir_fadd(&b, nir_ffma(&b, acc[2], pz, nir_ffma(&b, acc[1], py, nir_fmul(&b, acc[0], px))), acc[3]);
   nir_def *sy = nir_fadd(&b, nir_ffma(&b, acc[6], pz, nir_ffma(&b, acc[5], py, nir_fmul(&b, acc[4], px))), acc[7]);
   nir_def *sz = nir_fadd(&b, nir_ffma(&b, acc[10], pz, nir_ffma(&b, acc[9], py, nir_fmul(&b, acc[8], px))), acc[11]);
   emit_store_uvs_vec4(&b, sx, sy, sz, nir_imm_float(&b, 1.0f), 0);

   run_pass_and_cleanup(b.shader, true);

   nir_if *nif = find_guard_if(b.shader);
   ASSERT_NE(nif, nullptr);

   /* Verify guard condition: ult(umax(r0..r3), usub_sat(bone_size, 47)). */
   nir_alu_instr *cmp = nir_def_as_alu(nif->condition.ssa);
   ASSERT_EQ(cmp->op, nir_op_ult);
   nir_alu_instr *lim = nir_def_as_alu(cmp->src[1].src.ssa);
   ASSERT_EQ(lim->op, nir_op_usub_sat);
   EXPECT_EQ(lim->src[0].src.ssa, bone_size);
   ASSERT_TRUE(nir_src_is_const(lim->src[1].src));
   EXPECT_EQ(nir_alu_src_as_uint(lim->src[1]), 47u);

   struct stats fast = {}, slow = {}, all = {};
   count_cf(&nif->then_list, &fast);
   count_cf(&nif->else_list, &slow);
   count_cf(&nir_shader_get_entrypoint(b.shader)->body, &all);

   /* Fast path: 0 bounds_agx, 0 usub_sat, 8 folded (+16/+32) + 4 base loads,
    * 0 ACCESS_CAN_SPECULATE, 0 ACCESS_ROBUST_PER_COMPONENT. */
   EXPECT_EQ(fast.bounds_agx, 0u);
   EXPECT_EQ(fast.usub_sat, 0u);
   EXPECT_EQ(fast.folded_loads, 8u);
   EXPECT_EQ(fast.unfolded_loads, 4u);
   EXPECT_EQ(fast.can_speculate_loads, 0u);
   EXPECT_EQ(fast.robust_loads, 0u);

   /* Slow path preserves exact original 48 bounds_agx + 12 usub_sat + 12 unfolded loads. */
   EXPECT_EQ(slow.bounds_agx, 48u);
   EXPECT_EQ(slow.usub_sat, 12u);
   EXPECT_EQ(slow.folded_loads, 0u);
   EXPECT_EQ(slow.unfolded_loads, 12u);

   /* Live-out minimizer cuts after position transform: only 3 PHIs! */
   EXPECT_EQ(all.ifs, 1u);
   EXPECT_EQ(all.umax, 3u);
   EXPECT_EQ(all.phis, 3u);

   /* Idempotent on re-run (never re-versions the slow path). */
   EXPECT_FALSE(agx_nir_opt_divergent_record_bounds(b.shader, true));
   ralloc_free(b.shader);
}

/* 8-bone GBuffer VS with shared imul+iadd address chains reused outside the
 * first block (cur-frame + prev-frame pattern): hoisted imuls dominate the
 * second block without leaking extra join PHIs. */
TEST_F(DivergentRecordBounds, EightBoneSharedImulPrevFrameNoExtraPhis)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "eight_bone_cur_prev");
   b.shader->info.internal = false;

   nir_def *vid = nir_load_vertex_id(&b);
   nir_def *bone_ptr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *bone_size = nir_load_preamble(&b, 1, 32, .base = 4);
   nir_def *stride = nir_load_preamble(&b, 1, 32, .base = 6);
   nir_def *base_cur = nir_load_preamble(&b, 1, 32, .base = 8);
   nir_def *base_prev = nir_load_preamble(&b, 1, 32, .base = 10);
   nir_def *has_prev = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 12), 0);
   nir_def *idx_w0 = nir_load_constant_agx(
      &b, 1, 32, bone_ptr, nir_imul_imm(&b, vid, 4),
      .access = ACCESS_CAN_SPECULATE, .base = 0,
      .format = PIPE_FORMAT_R32_UINT, .sign_extend = 0);
   nir_def *idx_w1 = nir_load_constant_agx(
      &b, 1, 32, bone_ptr, nir_iadd_imm(&b, nir_imul_imm(&b, vid, 4), 4),
      .access = ACCESS_CAN_SPECULATE, .base = 0,
      .format = PIPE_FORMAT_R32_UINT, .sign_extend = 0);
   nir_def *w0 = nir_load_constant_agx(
      &b, 4, 32, bone_ptr, nir_imul_imm(&b, vid, 16),
      .access = ACCESS_CAN_SPECULATE, .base = 0,
      .format = PIPE_FORMAT_R32_UINT, .sign_extend = 0);
   nir_def *w1 = nir_load_constant_agx(
      &b, 4, 32, bone_ptr, nir_iadd_imm(&b, nir_imul_imm(&b, vid, 16), 16),
      .access = ACCESS_CAN_SPECULATE, .base = 0,
      .format = PIPE_FORMAT_R32_UINT, .sign_extend = 0);

   nir_def *muls[8];
   nir_def *acc[12] = {};
   for (unsigned k = 0; k < 8; k++) {
      nir_def *word = k < 4 ? idx_w0 : idx_w1;
      nir_def *bi = nir_iand_imm(&b, nir_ushr_imm(&b, word, (k & 3) * 8), 0xff);
      muls[k] = nir_imul(&b, bi, stride);
      nir_def *root = nir_iadd(&b, muls[k], base_cur);
      nir_def *m[12];
      emit_bone_record(&b, bone_ptr, bone_size, root, m);
      nir_def *wk = k < 4 ? nir_channel(&b, w0, k) : nir_channel(&b, w1, k - 4);
      for (unsigned i = 0; i < 12; i++)
         acc[i] = k == 0 ? nir_fmul(&b, m[i], wk) : nir_ffma(&b, m[i], wk, acc[i]);
   }

   /* Store all 12 blended cur-frame components so live-outs stay 12. */
   emit_store_uvs_vec4(&b, acc[0], acc[1], acc[2], acc[3], 0);
   emit_store_uvs_vec4(&b, acc[4], acc[5], acc[6], acc[7], 4);

   /* Second 8-bone block reusing muls[0..7] with base_prev. */
   nir_push_if(&b, has_prev);
   nir_def *pacc[12] = {};
   for (unsigned k = 0; k < 8; k++) {
      nir_def *root = nir_iadd(&b, muls[k], base_prev);
      nir_def *m[12];
      emit_bone_record(&b, bone_ptr, bone_size, root, m);
      nir_def *wk = k < 4 ? nir_channel(&b, w0, k) : nir_channel(&b, w1, k - 4);
      for (unsigned i = 0; i < 12; i++)
         pacc[i] = k == 0 ? nir_fmul(&b, m[i], wk) : nir_ffma(&b, m[i], wk, pacc[i]);
   }
   nir_def *psum = nir_fadd(&b, nir_fadd(&b, pacc[0], pacc[5]), pacc[11]);
   nir_pop_if(&b, NULL);
   nir_def *out_p = nir_if_phi(&b, psum, acc[8]);

   emit_store_uvs_vec4(&b, acc[8], acc[9], acc[10], acc[11], 8);
   nir_store_uvs_agx(&b, out_p, nir_imm_intN_t(&b, 12, 16));

   run_pass_and_cleanup(b.shader, true);

   /* Both 8-bone blocks must be guarded (2 new ifs + 1 original has_prev if = 3). */
   struct stats all = {};
   count_cf(&nir_shader_get_entrypoint(b.shader)->body, &all);
   EXPECT_EQ(all.ifs, 3u);
   /* 12 PHIs for cur-frame matrix + 1 PHI for psum + 1 original has_prev PHI = 14. */
   EXPECT_EQ(all.phis, 14u);
   /* 16 folded loads per 8-bone block = 32 folded loads total on fast paths. */
   EXPECT_EQ(all.folded_loads, 32u);

   EXPECT_FALSE(agx_nir_opt_divergent_record_bounds(b.shader, true));
   ralloc_free(b.shader);
}

/* Already-folded `usub_sat(size, root)` form (from agx_nir_fold_field_offsets). */
TEST_F(DivergentRecordBounds, MatchesAlreadyFoldedRootRemainder)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "already_folded_rem");
   b.shader->info.internal = false;

   nir_def *vid = nir_load_vertex_id(&b);
   nir_def *bone_ptr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *bone_size = nir_load_preamble(&b, 1, 32, .base = 4);
   nir_def *stride = nir_load_preamble(&b, 1, 32, .base = 6);

   nir_def *r0 = nir_imul(&b, vid, stride);
   nir_def *r1 = nir_imul(&b, nir_iadd_imm(&b, vid, 1), stride);
   nir_def *m0[12], *m1[12];
   emit_bone_record(&b, bone_ptr, bone_size, r0, m0, true);
   emit_bone_record(&b, bone_ptr, bone_size, r1, m1, true);

   nir_def *sum = nir_fadd(&b, m0[0], m1[0]);
   for (unsigned i = 1; i < 12; i++)
      sum = nir_fadd(&b, sum, nir_fadd(&b, m0[i], m1[i]));
   nir_store_uvs_agx(&b, sum, nir_imm_intN_t(&b, 0, 16));

   run_pass_and_cleanup(b.shader, true);

   nir_if *nif = find_guard_if(b.shader);
   ASSERT_NE(nif, nullptr);

   struct stats fast = {}, slow = {};
   count_cf(&nif->then_list, &fast);
   count_cf(&nif->else_list, &slow);
   EXPECT_EQ(fast.bounds_agx, 0u);
   EXPECT_EQ(fast.folded_loads, 4u);
   EXPECT_EQ(fast.can_speculate_loads, 0u);
   EXPECT_EQ(slow.bounds_agx, 24u);
   ralloc_free(b.shader);
}

/* Adversarial: impure ops (store_uvs_agx, subgroup reduce, ddx, volatile load)
 * MUST break pure epochs and NEVER be moved into a divergent bounds guard. */
TEST_F(DivergentRecordBounds, RejectsImpureOpsBetweenRecordsAndInForwardWalk)
{
   enum impure_kind {
      IMPURE_STORE_UVS,
      IMPURE_DDX,
      IMPURE_SUBGROUP,
      IMPURE_VOLATILE_LOAD,
   };

   for (impure_kind kind :
        {IMPURE_STORE_UVS, IMPURE_DDX, IMPURE_SUBGROUP, IMPURE_VOLATILE_LOAD}) {
      SCOPED_TRACE(kind);
      nir_builder b = nir_builder_init_simple_shader(
         kind == IMPURE_DDX ? MESA_SHADER_FRAGMENT : MESA_SHADER_VERTEX,
         &agx_nir_options, "impure_test");
      b.shader->info.internal = false;

      nir_def *id = kind == IMPURE_DDX ? nir_channel(&b, nir_load_frag_coord(&b), 0)
                                       : nir_load_vertex_id(&b);
      nir_def *id_u = kind == IMPURE_DDX ? nir_f2u32(&b, id) : id;
      nir_def *bone_ptr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *bone_size = nir_load_preamble(&b, 1, 32, .base = 4);
      nir_def *stride = nir_load_preamble(&b, 1, 32, .base = 6);

      nir_def *r0 = nir_imul(&b, id_u, stride);
      nir_def *r1 = nir_imul(&b, nir_iadd_imm(&b, id_u, 1), stride);

      if (kind == IMPURE_VOLATILE_LOAD) {
         const enum gl_access_qualifier vol_acc =
            (enum gl_access_qualifier)(ACCESS_NON_WRITEABLE |
                                       ACCESS_CAN_REORDER |
                                       ACCESS_CAN_SPECULATE | ACCESS_VOLATILE);
         nir_def *sum = nir_imm_float(&b, 0.0f);
         for (unsigned r = 0; r < 3; r++) {
            nir_def *off = r ? nir_iadd_imm(&b, r0, 16 * r) : r0;
            nir_def *ld = nir_load_agx(&b, 4, 32, bone_ptr, off,
                                       .access = vol_acc,
                                       .base = (int)AGX_NIR_MEMORY_INDEX_BYTES,
                                       .format = PIPE_FORMAT_R32_UINT,
                                       .sign_extend = 0);
            nir_def *rem = nir_usub_sat(&b, bone_size, off);
            for (unsigned c = 0; c < 4; c++)
               sum = nir_fadd(&b, sum,
                              nir_bounds_agx(&b, nir_channel(&b, ld, c),
                                             nir_imm_int(&b, 4 * (c + 1)), rem));
         }
         nir_store_uvs_agx(&b, sum, nir_imm_intN_t(&b, 0, 16));
         nir_divergence_analysis(b.shader);
         EXPECT_FALSE(agx_nir_opt_divergent_record_bounds(b.shader, true));
         ralloc_free(b.shader);
         continue;
      }

      /* Two small 2-row (8-bounds each) records separated by an impure op:
       * neither alone reaches 12 bounds, and they MUST NOT merge across the
       * impure barrier! */
      nir_def *s0 = nir_imm_float(&b, 0.0f);
      for (unsigned r = 0; r < 2; r++) {
         nir_def *off = r ? nir_iadd_imm(&b, r0, 16 * r) : r0;
         nir_def *ld = nir_load_agx(&b, 4, 32, bone_ptr, off,
                                    .access = kRobustReadAccess,
                                    .base = (int)AGX_NIR_MEMORY_INDEX_BYTES,
                                    .format = PIPE_FORMAT_R32_UINT,
                                    .sign_extend = 0);
         nir_def *rem = nir_usub_sat(&b, bone_size, off);
         for (unsigned c = 0; c < 4; c++)
            s0 = nir_fadd(&b, s0,
                          nir_bounds_agx(&b, nir_channel(&b, ld, c),
                                         nir_imm_int(&b, 4 * (c + 1)), rem));
      }

      nir_def *side = s0;
      if (kind == IMPURE_STORE_UVS) {
         nir_store_uvs_agx(&b, s0, nir_imm_intN_t(&b, 0, 16));
      } else if (kind == IMPURE_DDX) {
         side = nir_ddx(&b, s0);
      } else if (kind == IMPURE_SUBGROUP) {
         side = nir_reduce(&b, s0, .reduction_op = nir_op_fadd);
      }

      nir_def *s1 = side;
      for (unsigned r = 0; r < 2; r++) {
         nir_def *off = r ? nir_iadd_imm(&b, r1, 16 * r) : r1;
         nir_def *ld = nir_load_agx(&b, 4, 32, bone_ptr, off,
                                    .access = kRobustReadAccess,
                                    .base = (int)AGX_NIR_MEMORY_INDEX_BYTES,
                                    .format = PIPE_FORMAT_R32_UINT,
                                    .sign_extend = 0);
         nir_def *rem = nir_usub_sat(&b, bone_size, off);
         for (unsigned c = 0; c < 4; c++)
            s1 = nir_fadd(&b, s1,
                          nir_bounds_agx(&b, nir_channel(&b, ld, c),
                                         nir_imm_int(&b, 4 * (c + 1)), rem));
      }

      if (kind == IMPURE_DDX)
         nir_store_output(&b, s1, nir_imm_int(&b, 0), .write_mask = 0x1);
      else
         nir_store_uvs_agx(&b, s1, nir_imm_intN_t(&b, 4, 16));

      nir_divergence_analysis(b.shader);
      EXPECT_FALSE(agx_nir_opt_divergent_record_bounds(b.shader, true));
      ralloc_free(b.shader);
   }
}

/* Adversarial: uniform roots and direct non-bounds_agx uses of load_agx must
 * be rejected. */
TEST_F(DivergentRecordBounds, RejectsUniformRootsAndRawLoadUses)
{
   /* Case 1: uniform root -> skipped (handled by coarse_dynamic_bounds). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "uniform_root");
      b.shader->info.internal = false;
      nir_def *bone_ptr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *bone_size = nir_load_preamble(&b, 1, 32, .base = 4);
      nir_def *u_off = nir_load_preamble(&b, 1, 32, .base = 6);
      nir_def *m[12];
      emit_bone_record(&b, bone_ptr, bone_size, u_off, m);
      nir_def *s = m[0];
      for (unsigned i = 1; i < 12; i++)
         s = nir_fadd(&b, s, m[i]);
      nir_store_uvs_agx(&b, s, nir_imm_intN_t(&b, 0, 16));

      nir_divergence_analysis(b.shader);
      EXPECT_FALSE(agx_nir_opt_divergent_record_bounds(b.shader, true));
      ralloc_free(b.shader);
   }

   /* Case 2: raw non-bounds_agx use of a load_agx -> rejected. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "raw_load_use");
      b.shader->info.internal = false;
      nir_def *vid = nir_load_vertex_id(&b);
      nir_def *bone_ptr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *bone_size = nir_load_preamble(&b, 1, 32, .base = 4);
      nir_def *stride = nir_load_preamble(&b, 1, 32, .base = 6);
      nir_def *root = nir_imul(&b, vid, stride);
      nir_def *sum = nir_imm_float(&b, 0.0f);
      nir_def *raw_leak = NULL;
      for (unsigned r = 0; r < 3; r++) {
         nir_def *off = r ? nir_iadd_imm(&b, root, 16 * r) : root;
         nir_def *ld = nir_load_agx(&b, 4, 32, bone_ptr, off,
                                    .access = kRobustReadAccess,
                                    .base = (int)AGX_NIR_MEMORY_INDEX_BYTES,
                                    .format = PIPE_FORMAT_R32_UINT,
                                    .sign_extend = 0);
         if (r == 1)
            raw_leak = nir_channel(&b, ld, 0);
         nir_def *rem = nir_usub_sat(&b, bone_size, off);
         for (unsigned c = 0; c < 4; c++)
            sum = nir_fadd(&b, sum,
                           nir_bounds_agx(&b, nir_channel(&b, ld, c),
                                          nir_imm_int(&b, 4 * (c + 1)), rem));
      }
      nir_store_uvs_agx(&b, nir_fadd(&b, sum, raw_leak),
                        nir_imm_intN_t(&b, 0, 16));

      nir_divergence_analysis(b.shader);
      EXPECT_FALSE(agx_nir_opt_divergent_record_bounds(b.shader, true));
      ralloc_free(b.shader);
   }
}

/* Excessive live-out scalars (> 16) with no reduction before an impure store
 * must be rejected rather than exploding join PHIs. */
TEST_F(DivergentRecordBounds, RejectsExcessiveLiveOutScalars)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "excessive_live_outs");
   b.shader->info.internal = false;

   nir_def *vid = nir_load_vertex_id(&b);
   nir_def *bone_ptr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *bone_size = nir_load_preamble(&b, 1, 32, .base = 4);
   nir_def *stride = nir_load_preamble(&b, 1, 32, .base = 6);

   nir_def *r0 = nir_imul(&b, vid, stride);
   nir_def *vals[20];
   for (unsigned r = 0; r < 5; r++) {
      nir_def *off = r ? nir_iadd_imm(&b, r0, 16 * r) : r0;
      nir_def *ld = nir_load_agx(&b, 4, 32, bone_ptr, off,
                                 .access = kRobustReadAccess,
                                 .base = (int)AGX_NIR_MEMORY_INDEX_BYTES,
                                 .format = PIPE_FORMAT_R32_UINT,
                                 .sign_extend = 0);
      nir_def *rem = nir_usub_sat(&b, bone_size, off);
      for (unsigned c = 0; c < 4; c++)
         vals[4 * r + c] =
            nir_bounds_agx(&b, nir_channel(&b, ld, c),
                           nir_imm_int(&b, 4 * (c + 1)), rem);
   }

   /* Export all 20 components directly without reducing -> 20 live-outs > 16. */
   for (unsigned i = 0; i < 20; i++)
      nir_store_uvs_agx(&b, vals[i], nir_imm_intN_t(&b, i, 16));

   nir_divergence_analysis(b.shader);
   EXPECT_FALSE(agx_nir_opt_divergent_record_bounds(b.shader, true));
   ralloc_free(b.shader);
}

/* Chunking when a single block has more than max_records records: 10 bones
 * with max_records = 4 must split into 3 guarded chunks (4 + 4 + 2). */
TEST_F(DivergentRecordBounds, ChunksRecordsAboveMaxRecords)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "chunked_ten_bones");
   b.shader->info.internal = false;

   nir_def *vid = nir_load_vertex_id(&b);
   nir_def *bone_ptr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *bone_size = nir_load_preamble(&b, 1, 32, .base = 4);
   nir_def *stride = nir_load_preamble(&b, 1, 32, .base = 6);

   nir_def *acc[12] = {};
   for (unsigned k = 0; k < 10; k++) {
      nir_def *root = nir_imul(&b, nir_iadd_imm(&b, vid, k), stride);
      nir_def *m[12];
      emit_bone_record(&b, bone_ptr, bone_size, root, m);
      nir_def *wk = nir_imm_float(&b, 0.1f);
      for (unsigned i = 0; i < 12; i++)
         acc[i] = k == 0 ? nir_fmul(&b, m[i], wk) : nir_ffma(&b, m[i], wk, acc[i]);
   }

   nir_def *sum = acc[0];
   for (unsigned i = 1; i < 12; i++)
      sum = nir_fadd(&b, sum, acc[i]);
   nir_store_uvs_agx(&b, sum, nir_imm_intN_t(&b, 0, 16));

   nir_divergence_analysis(b.shader);
   ASSERT_TRUE(agx_nir_opt_divergent_record_bounds_ex(b.shader, true, 4));
   nir_lower_all_phis_to_scalar(b.shader);
   nir_opt_copy_prop(b.shader);
   nir_opt_cse(b.shader);
   nir_opt_dce(b.shader);
   nir_divergence_analysis(b.shader);
   nir_validate_shader(b.shader, "chunked_ten_bones");

   struct stats all = {};
   count_cf(&nir_shader_get_entrypoint(b.shader)->body, &all);
   EXPECT_EQ(all.ifs, 3u);
   /* 20 folded loads on fast paths (+16/+32 across 10 bones). */
   EXPECT_EQ(all.folded_loads, 20u);
   EXPECT_FALSE(agx_nir_opt_divergent_record_bounds_ex(b.shader, true, 4));
   ralloc_free(b.shader);
}

/* fold_byte_offsets = false removes fast-path bounds_agx and ACCESS_CAN_SPECULATE
 * while keeping load offsets unfolded. */
TEST_F(DivergentRecordBounds, FoldByteOffsetsDisabledKeepsUnfoldedLoads)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "no_fold_offsets");
   b.shader->info.internal = false;

   nir_def *vid = nir_load_vertex_id(&b);
   nir_def *bone_ptr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *bone_size = nir_load_preamble(&b, 1, 32, .base = 4);
   nir_def *stride = nir_load_preamble(&b, 1, 32, .base = 6);

   nir_def *r0 = nir_imul(&b, vid, stride);
   nir_def *r1 = nir_imul(&b, nir_iadd_imm(&b, vid, 1), stride);
   nir_def *m0[12], *m1[12];
   emit_bone_record(&b, bone_ptr, bone_size, r0, m0);
   emit_bone_record(&b, bone_ptr, bone_size, r1, m1);

   nir_def *sum = nir_fadd(&b, m0[0], m1[0]);
   for (unsigned i = 1; i < 12; i++)
      sum = nir_fadd(&b, sum, nir_fadd(&b, m0[i], m1[i]));
   nir_store_uvs_agx(&b, sum, nir_imm_intN_t(&b, 0, 16));

   run_pass_and_cleanup(b.shader, false);

   nir_if *nif = find_guard_if(b.shader);
   ASSERT_NE(nif, nullptr);

   struct stats fast = {}, slow = {};
   count_cf(&nif->then_list, &fast);
   count_cf(&nif->else_list, &slow);
   EXPECT_EQ(fast.bounds_agx, 0u);
   EXPECT_EQ(fast.folded_loads, 0u);
   EXPECT_EQ(fast.unfolded_loads, 6u);
   EXPECT_EQ(fast.can_speculate_loads, 0u);
   EXPECT_EQ(slow.bounds_agx, 24u);
   ralloc_free(b.shader);
}

/* Never double-version a block already inside the fallback else arm of an
 * enclosing bounds guard on the same buffer size. */
TEST_F(DivergentRecordBounds, SkipsEnclosingBoundsGuardElse)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "enclosing_guard_else");
   b.shader->info.internal = false;

   nir_def *vid = nir_load_vertex_id(&b);
   nir_def *bone_ptr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *bone_size = nir_load_preamble(&b, 1, 32, .base = 4);
   nir_def *stride = nir_load_preamble(&b, 1, 32, .base = 6);

   nir_def *outer_cond =
      nir_ult(&b, vid, nir_usub_sat(&b, bone_size, nir_imm_int(&b, 47)));
   nir_push_if(&b, outer_cond);
   nir_def *fast_v = nir_imm_float(&b, 1.0f);
   nir_push_else(&b, NULL);
   nir_def *r0 = nir_imul(&b, vid, stride);
   nir_def *r1 = nir_imul(&b, nir_iadd_imm(&b, vid, 1), stride);
   nir_def *m0[12], *m1[12];
   emit_bone_record(&b, bone_ptr, bone_size, r0, m0);
   emit_bone_record(&b, bone_ptr, bone_size, r1, m1);
   nir_def *slow_v = nir_fadd(&b, m0[0], m1[0]);
   for (unsigned i = 1; i < 12; i++)
      slow_v = nir_fadd(&b, slow_v, nir_fadd(&b, m0[i], m1[i]));
   nir_pop_if(&b, NULL);
   nir_def *res = nir_if_phi(&b, fast_v, slow_v);
   nir_store_uvs_agx(&b, res, nir_imm_intN_t(&b, 0, 16));

   nir_divergence_analysis(b.shader);
   EXPECT_FALSE(agx_nir_opt_divergent_record_bounds(b.shader, true));
   ralloc_free(b.shader);
}

/* End-to-end compilation across G15S (AGX3B), G16G (AGX3B), G17S (AGX3C), and
 * G14G (AGX2 negative control) for a 4-bone skinned VS and an AGX_PROFILE_VERTEX
 * 8-bone skinned VS. */
TEST_F(DivergentRecordBounds, EndToEndCompileAcrossGenerations)
{
   struct {
      enum agx_chip chip;
      bool profile_hash;
   } cases[] = {
      {AGX_CHIP_G15S, false},
      {AGX_CHIP_G15S, true},
      {AGX_CHIP_G16G, false},
      {AGX_CHIP_G17S, false},
      {AGX_CHIP_G17S, true},
      {AGX_CHIP_G14G, false},
   };

   for (const auto &c : cases) {
      SCOPED_TRACE(agx_chip_name(c.chip));
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "e2e_skinned");
      b.shader->info.internal = false;
      b.shader->info.io_lowered = true;
      b.shader->info.outputs_written = BITFIELD64_BIT(VARYING_SLOT_POS);

      if (c.profile_hash) {
         static const uint32_t h[8] = {
            0xac5b2de1, 0x959d4d1a, 0xaebf336f, 0x3c453ed2,
            0x967485f7, 0x8493a62e, 0x35c4e299, 0x11f61411,
         };
         memcpy(b.shader->info.source_blake3, h, sizeof(h));
      }

      nir_def *vid = nir_load_vertex_id(&b);
      nir_def *bone_ptr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *bone_size = nir_load_preamble(&b, 1, 32, .base = 4);
      nir_def *stride = nir_load_preamble(&b, 1, 32, .base = 6);
      nir_def *base_off = nir_load_preamble(&b, 1, 32, .base = 8);
      nir_def *idx_word = nir_load_constant_agx(
         &b, 1, 32, bone_ptr, nir_imul_imm(&b, vid, 4),
         .access = ACCESS_CAN_SPECULATE, .base = 0,
         .format = PIPE_FORMAT_R32_UINT, .sign_extend = 0);
      nir_def *w = nir_load_constant_agx(
         &b, 4, 32, bone_ptr, nir_imul_imm(&b, vid, 16),
         .access = ACCESS_CAN_SPECULATE, .base = 0,
         .format = PIPE_FORMAT_R32_UINT, .sign_extend = 0);
      nir_def *px = nir_u2f32(&b, vid);
      nir_def *py = nir_fadd_imm(&b, px, 1.0f);
      nir_def *pz = nir_fadd_imm(&b, px, 2.0f);

      const int base_flag =
         agx_chip_isa_encoding(c.chip) == AGX_ISA_ENCODING_AGX2
            ? 0
            : (int)AGX_NIR_MEMORY_INDEX_BYTES;

      nir_def *acc_m[12] = {};
      for (unsigned k = 0; k < 4; k++) {
         nir_def *bi = nir_iand_imm(&b, nir_ushr_imm(&b, idx_word, k * 8), 0xff);
         nir_def *root =
            agx_chip_isa_encoding(c.chip) == AGX_ISA_ENCODING_AGX2
               ? nir_iadd(&b, nir_imul(&b, bi, stride), base_off)
               : nir_imadshl_agx(&b, bi, stride, base_off, nir_imm_int(&b, 0));
         nir_def *m[12];
         for (unsigned r = 0; r < 3; r++) {
            nir_def *off = r ? nir_iadd_imm(&b, root, 16 * r) : root;
            nir_def *ld = nir_load_agx(&b, 4, 32, bone_ptr, off,
                                       .access = kRobustReadAccess,
                                       .base = base_flag,
                                       .format = PIPE_FORMAT_R32_UINT,
                                       .sign_extend = 0);
            nir_def *rem = nir_usub_sat(&b, bone_size, off);
            for (unsigned j = 0; j < 4; j++)
               m[4 * r + j] =
                  nir_bounds_agx(&b, nir_channel(&b, ld, j),
                                 nir_imm_int(&b, 4 * (j + 1)), rem);
         }
         nir_def *wk = nir_channel(&b, w, k);
         for (unsigned i = 0; i < 12; i++)
            acc_m[i] = k == 0 ? nir_fmul(&b, m[i], wk)
                              : nir_ffma(&b, m[i], wk, acc_m[i]);
      }

      nir_def *sx = nir_fadd(&b, nir_ffma(&b, acc_m[2], pz, nir_ffma(&b, acc_m[1], py, nir_fmul(&b, acc_m[0], px))), acc_m[3]);
      nir_def *sy = nir_fadd(&b, nir_ffma(&b, acc_m[6], pz, nir_ffma(&b, acc_m[5], py, nir_fmul(&b, acc_m[4], px))), acc_m[7]);
      nir_def *sz = nir_fadd(&b, nir_ffma(&b, acc_m[10], pz, nir_ffma(&b, acc_m[9], py, nir_fmul(&b, acc_m[8], px))), acc_m[11]);
      emit_store_uvs_vec4(&b, sx, sy, sz, nir_imm_float(&b, 1.0f), 0);

      struct agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, c.chip);
      key.dev.soft_fault = true;
      key.no_preamble = true;
      key.reserved_preamble = 16;

      struct agx_shader_part part = {};
      ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
      EXPECT_NE(part.binary, nullptr);
      EXPECT_GT(part.info.binary_size, 0u);
      EXPECT_EQ(part.info.ra_spill_ops, 0u);
      free(part.binary);
      ralloc_free(b.shader);
   }
}

/* Compute megakernel vec3 vertex loads using bounds_lt_agx (+8, +4, +0) hoist
 * a single guard and fold +4/+8 into AGX3 memory_byte_offset. */
TEST_F(DivergentRecordBounds, ComputeVec3BoundsLtHoistsAndFoldsOffsets)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "cs_vec3_bounds_lt");
   b.shader->info.internal = false;

   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *size = nir_load_preamble(&b, 1, 32, .base = 4);
   nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 8);

   nir_def *root = nir_iand_imm(&b, nir_imul_imm(&b, nir_channel(&b, gid, 0), 12),
                                0xfffffffcu);
   nir_def *off8 = nir_iadd_imm(&b, root, 8);
   nir_def *ld8 = nir_load_agx(&b, 1, 32, ptr, off8,
                               .access = kRobustReadAccess,
                               .base = (int)AGX_NIR_MEMORY_INDEX_BYTES,
                               .format = PIPE_FORMAT_R32_UINT,
                               .sign_extend = 0);
   nir_def *lim = nir_usub_sat(&b, size, nir_imm_int(&b, 3));
   nir_def *v2 = nir_bounds_lt_agx(&b, ld8, off8, lim);

   nir_def *ld0 = nir_load_agx(&b, 1, 32, ptr, root,
                               .access = kRobustReadAccess,
                               .base = (int)AGX_NIR_MEMORY_INDEX_BYTES,
                               .format = PIPE_FORMAT_R32_UINT,
                               .sign_extend = 0);
   nir_def *v0 = nir_bounds_lt_agx(&b, ld0, root, lim);

   nir_def *off4 = nir_iadd_imm(&b, root, 4);
   nir_def *ld4 = nir_load_agx(&b, 1, 32, ptr, off4,
                               .access = kRobustReadAccess,
                               .base = (int)AGX_NIR_MEMORY_INDEX_BYTES,
                               .format = PIPE_FORMAT_R32_UINT,
                               .sign_extend = 0);
   nir_def *v1 = nir_bounds_lt_agx(&b, ld4, off4, lim);

   nir_def *sum = nir_fadd(&b, nir_fadd(&b, v0, v1), v2);
   nir_store_global(&b, sum, out_ptr, .write_mask = 1, .align_mul = 4);

   run_pass_and_cleanup(b.shader, true);

   nir_if *nif = find_guard_if(b.shader);
   ASSERT_NE(nif, nullptr);

   struct stats fast = {}, slow = {};
   count_cf(&nif->then_list, &fast);
   count_cf(&nif->else_list, &slow);
   EXPECT_EQ(fast.bounds_lt_agx, 0u);
   EXPECT_EQ(fast.usub_sat, 0u);
   EXPECT_EQ(fast.folded_loads, 2u);
   EXPECT_EQ(fast.unfolded_loads, 1u);
   EXPECT_EQ(fast.can_speculate_loads, 0u);
   EXPECT_EQ(slow.bounds_lt_agx, 3u);

   ralloc_free(b.shader);
}

/* Compute megakernel surface-matrix (bounds_agx with shared rem) interleaved
 * with dynamic-descriptor vertex loads (bounds_lt_agx):
 *  - shared rem stays before the guard (not pulled into start_idx);
 *  - load_constant_agx + pack_64_2x32_split descriptor hoists before start_idx;
 *  - compound iand(ult, ult) guard eliminates all 18 bounds checks on fast path. */
TEST_F(DivergentRecordBounds, ComputeCompoundSurfaceAndVertexHoistsDescriptor)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "cs_compound_surface_vertex");
   b.shader->info.internal = false;

   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *surf_ptr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *surf_size = nir_load_preamble(&b, 1, 32, .base = 4);
   nir_def *desc_tbl = nir_load_preamble(&b, 1, 64, .base = 8);
   nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 12);

   nir_def *surf_off = nir_imul_imm(&b, nir_channel(&b, gid, 0), 256);
   nir_def *shared_rem = nir_usub_sat(&b, surf_size, surf_off);

   /* Early header read separated by >14 pure ALU ops so it stays in its own
    * phase and produces the vertex descriptor index and vertex offsets. */
   nir_def *hdr_ld = nir_load_agx(
      &b, 1, 32, surf_ptr, surf_off, .access = kRobustReadAccess,
      .base = (int)(AGX_NIR_MEMORY_INDEX_BYTES |
                    (0x10u << AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT)),
      .format = PIPE_FORMAT_R32_UINT, .sign_extend = 0);
   nir_def *hdr =
      nir_bounds_agx(&b, hdr_ld, nir_imm_int(&b, 0x14), shared_rem);

   nir_def *pad = nir_u2f32(&b, nir_channel(&b, gid, 1));
   for (unsigned i = 0; i < 24; i++)
      pad = nir_fadd_imm(&b, pad, 1.0f);

   nir_def *vidx0 = nir_iadd(&b, hdr, nir_channel(&b, gid, 0));
   nir_def *vidx1 = nir_iadd(&b, hdr, nir_channel(&b, gid, 1));

   /* Matrix row 0 (bounds_agx with shared_rem). */
   nir_def *r0 = nir_load_agx(
      &b, 4, 32, surf_ptr, surf_off, .access = kRobustReadAccess,
      .base = (int)(AGX_NIR_MEMORY_INDEX_BYTES |
                    (0x90u << AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT)),
      .format = PIPE_FORMAT_R32_UINT, .sign_extend = 0);
   nir_def *m0[4];
   for (unsigned c = 0; c < 4; c++)
      m0[c] = nir_bounds_agx(&b, nir_channel(&b, r0, c),
                             nir_imm_int(&b, 0x94 + 4 * c), shared_rem);

   /* Interleaved dynamic vertex-buffer descriptor load + pack_64. */
   nir_def *desc_off = nir_ishl_imm(&b, hdr, 5);
   nir_def *vdesc = nir_load_constant_agx(
      &b, 4, 32, desc_tbl, desc_off, .access = ACCESS_CAN_SPECULATE,
      .base = (int)AGX_NIR_MEMORY_INDEX_BYTES,
      .format = PIPE_FORMAT_R32_UINT, .sign_extend = 0);
   nir_def *vptr = nir_pack_64_2x32_split(&b, nir_channel(&b, vdesc, 0),
                                          nir_channel(&b, vdesc, 1));
   nir_def *vsize = nir_channel(&b, vdesc, 2);
   nir_def *vlim = nir_usub_sat(&b, vsize, nir_imm_int(&b, 3));

   nir_def *vroot0 = nir_iand_imm(&b, vidx0, 0xfffffffcu);
   nir_def *v0_off8 = nir_iadd_imm(&b, vroot0, 8);
   nir_def *v0_z = nir_bounds_lt_agx(
      &b,
      nir_load_agx(&b, 1, 32, vptr, v0_off8, .access = kRobustReadAccess,
                   .base = (int)AGX_NIR_MEMORY_INDEX_BYTES,
                   .format = PIPE_FORMAT_R32_UINT, .sign_extend = 0),
      v0_off8, vlim);

   /* Matrix rows 1 and 2 interleaved between vertex 0 loads. */
   nir_def *r1 = nir_load_agx(
      &b, 4, 32, surf_ptr, surf_off, .access = kRobustReadAccess,
      .base = (int)(AGX_NIR_MEMORY_INDEX_BYTES |
                    (0xa0u << AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT)),
      .format = PIPE_FORMAT_R32_UINT, .sign_extend = 0);
   nir_def *m1[4];
   for (unsigned c = 0; c < 4; c++)
      m1[c] = nir_bounds_agx(&b, nir_channel(&b, r1, c),
                             nir_imm_int(&b, 0xa4 + 4 * c), shared_rem);

   nir_def *r2 = nir_load_agx(
      &b, 4, 32, surf_ptr, surf_off, .access = kRobustReadAccess,
      .base = (int)(AGX_NIR_MEMORY_INDEX_BYTES |
                    (0x80u << AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT)),
      .format = PIPE_FORMAT_R32_UINT, .sign_extend = 0);
   nir_def *m2[4];
   for (unsigned c = 0; c < 4; c++)
      m2[c] = nir_bounds_agx(&b, nir_channel(&b, r2, c),
                             nir_imm_int(&b, 0x84 + 4 * c), shared_rem);

   nir_def *v0_off4 = nir_iadd_imm(&b, vroot0, 4);
   nir_def *v0_y = nir_bounds_lt_agx(
      &b,
      nir_load_agx(&b, 1, 32, vptr, v0_off4, .access = kRobustReadAccess,
                   .base = (int)AGX_NIR_MEMORY_INDEX_BYTES,
                   .format = PIPE_FORMAT_R32_UINT, .sign_extend = 0),
      v0_off4, vlim);
   nir_def *v0_x = nir_bounds_lt_agx(
      &b,
      nir_load_agx(&b, 1, 32, vptr, vroot0, .access = kRobustReadAccess,
                   .base = (int)AGX_NIR_MEMORY_INDEX_BYTES,
                   .format = PIPE_FORMAT_R32_UINT, .sign_extend = 0),
      vroot0, vlim);

   nir_def *vroot1 = nir_iand_imm(&b, vidx1, 0xfffffffcu);
   nir_def *v1_off8 = nir_iadd_imm(&b, vroot1, 8);
   nir_def *v1_z = nir_bounds_lt_agx(
      &b,
      nir_load_agx(&b, 1, 32, vptr, v1_off8, .access = kRobustReadAccess,
                   .base = (int)AGX_NIR_MEMORY_INDEX_BYTES,
                   .format = PIPE_FORMAT_R32_UINT, .sign_extend = 0),
      v1_off8, vlim);
   nir_def *v1_off4 = nir_iadd_imm(&b, vroot1, 4);
   nir_def *v1_y = nir_bounds_lt_agx(
      &b,
      nir_load_agx(&b, 1, 32, vptr, v1_off4, .access = kRobustReadAccess,
                   .base = (int)AGX_NIR_MEMORY_INDEX_BYTES,
                   .format = PIPE_FORMAT_R32_UINT, .sign_extend = 0),
      v1_off4, vlim);
   nir_def *v1_x = nir_bounds_lt_agx(
      &b,
      nir_load_agx(&b, 1, 32, vptr, vroot1, .access = kRobustReadAccess,
                   .base = (int)AGX_NIR_MEMORY_INDEX_BYTES,
                   .format = PIPE_FORMAT_R32_UINT, .sign_extend = 0),
      vroot1, vlim);

   nir_def *px = nir_fadd(&b, v0_x, v1_x);
   nir_def *py = nir_fadd(&b, v0_y, v1_y);
   nir_def *pz = nir_fadd(&b, v0_z, v1_z);
   nir_def *tx = nir_fadd(&b, nir_ffma(&b, m0[0], px, nir_ffma(&b, m0[1], py, nir_fmul(&b, m0[2], pz))), m0[3]);
   nir_def *ty = nir_fadd(&b, nir_ffma(&b, m1[0], px, nir_ffma(&b, m1[1], py, nir_fmul(&b, m1[2], pz))), m1[3]);
   nir_def *tz = nir_fadd(&b, nir_ffma(&b, m2[0], px, nir_ffma(&b, m2[1], py, nir_fmul(&b, m2[2], pz))), m2[3]);

   nir_store_global(&b, nir_fadd(&b, nir_fadd(&b, tx, ty), nir_fadd(&b, tz, pad)),
                    out_ptr, .write_mask = 1, .align_mul = 4);

   run_pass_and_cleanup(b.shader, true);

   nir_if *nif = nullptr;
   nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);
   foreach_list_typed(nir_cf_node, node, node, &impl->body) {
      if (node->type == nir_cf_node_if) {
         nir_if *cand = nir_cf_node_as_if(node);
         nir_alu_instr *alu = nir_def_as_alu_or_null(cand->condition.ssa);
         if (alu && alu->op == nir_op_iand) {
            nif = cand;
            break;
         }
      }
   }
   ASSERT_NE(nif, nullptr);

   struct stats fast = {}, slow = {};
   count_cf(&nif->then_list, &fast);
   count_cf(&nif->else_list, &slow);
   EXPECT_EQ(fast.bounds_agx, 0u);
   EXPECT_EQ(fast.bounds_lt_agx, 0u);
   EXPECT_EQ(fast.folded_loads, 7u);
   EXPECT_EQ(fast.unfolded_loads, 2u);
   EXPECT_EQ(slow.bounds_agx, 12u);
   EXPECT_EQ(slow.bounds_lt_agx, 6u);

   ralloc_free(b.shader);
}

/* agx_nir_share_bounds() safely enables saturating-end sharing even when
 * size_below_u32_max == false if `size` is provably < UINT32_MAX (e.g.
 * usub_sat(buf_size, k) with k > 0). */
TEST_F(DivergentRecordBounds, ShareBoundsSaturatingEndWhenSizeProvablySubMax)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "share_bounds_provably_sub_max");
   nir_def *addr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *raw_size = nir_load_preamble(&b, 1, 32, .base = 4);
   nir_def *size = nir_usub_sat(&b, raw_size, nir_imm_int(&b, 4));
   nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *raw = nir_load_global(&b, 1, 32, addr, .align_mul = 4);

   nir_def *end0 = nir_uadd_sat(&b, gid, nir_imm_int(&b, 4));
   nir_def *end1 = nir_uadd_sat(&b, gid, nir_imm_int(&b, 8));
   nir_def *v0 = nir_bounds_agx(&b, raw, end0, size);
   nir_def *v1 = nir_bounds_agx(&b, raw, end1, size);
   nir_store_global(&b, nir_iadd(&b, v0, v1), nir_iadd_imm(&b, addr, 16),
                    .write_mask = 1, .align_mul = 4);

   EXPECT_TRUE(agx_nir_share_bounds(b.shader, false));
   nir_validate_shader(b.shader, "share_bounds_sub_max");
   ralloc_free(b.shader);
}

/* Non-zero-base struct loads where agx_nir_share_bounds() factored minimum
 * field offset +0x14 into rem = usub_sat(size, off + 0x14) while load_agx
 * folded +0x14/+0x24/+0x34 into memory_byte_offset. */
TEST_F(DivergentRecordBounds, NonZeroBaseStructOffsetHoistsAndChecksFullSpan)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "cs_nonzero_base_struct");
   b.shader->info.internal = false;

   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *size = nir_load_preamble(&b, 1, 32, .base = 4);
   nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 8);

   nir_def *off = nir_imul_imm(&b, nir_channel(&b, gid, 0), 256);
   nir_def *rem_off = nir_iadd_imm(&b, off, 0x14);
   nir_def *rem = nir_usub_sat(&b, size, rem_off);

   nir_def *sum = NULL;
   for (unsigned r = 0; r < 3; r++) {
      const uint32_t field_off = 0x14u + 16u * r;
      nir_def *ld = nir_load_agx(
         &b, 4, 32, ptr, off, .access = kRobustReadAccess,
         .base = (int)(AGX_NIR_MEMORY_INDEX_BYTES |
                       (field_off << AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT)),
         .format = PIPE_FORMAT_R32_UINT, .sign_extend = 0);
      for (unsigned c = 0; c < 4; c++) {
         nir_def *v = nir_bounds_agx(&b, nir_channel(&b, ld, c),
                                     nir_imm_int(&b, 16u * r + 4u * (c + 1u)),
                                     rem);
         sum = sum ? nir_fadd(&b, sum, v) : v;
      }
   }
   nir_store_global(&b, sum, out_ptr, .write_mask = 1, .align_mul = 4);

   run_pass_and_cleanup(b.shader, true);

   nir_if *nif = find_guard_if(b.shader);
   ASSERT_NE(nif, nullptr);

   /* Verify guard is ult(off, usub_sat(size, 0x44 - 1)) so both off + 0x14
    * wraparound and partial-OOB accesses fall back to the slow path. */
   nir_alu_instr *ult = nir_def_as_alu_or_null(nif->condition.ssa);
   ASSERT_NE(ult, nullptr);
   ASSERT_EQ(ult->op, nir_op_ult);
   EXPECT_EQ(ult->src[0].src.ssa, off);
   nir_alu_instr *lim = nir_def_as_alu_or_null(ult->src[1].src.ssa);
   ASSERT_NE(lim, nullptr);
   ASSERT_EQ(lim->op, nir_op_usub_sat);
   ASSERT_TRUE(nir_src_is_const(lim->src[1].src));
   EXPECT_EQ(nir_alu_src_as_uint(lim->src[1]), 0x43u);

   struct stats fast = {}, slow = {};
   count_cf(&nif->then_list, &fast);
   count_cf(&nif->else_list, &slow);
   EXPECT_EQ(fast.bounds_agx, 0u);
   EXPECT_EQ(fast.folded_loads, 3u);
   EXPECT_EQ(fast.unfolded_loads, 0u);
   EXPECT_EQ(fast.can_speculate_loads, 0u);
   EXPECT_EQ(fast.robust_loads, 0u);
   EXPECT_EQ(slow.bounds_agx, 12u);
   EXPECT_EQ(slow.folded_loads, 3u);

   ralloc_free(b.shader);
}

/* Partial-OOB soundness: when a folded vec4 load at +0x24 only bounds lane 0
 * (rem_delta + max_imm_end = 0x28), the fast-path guard must still cover the
 * full unspeculated vec4 load extent [0x24, 0x34) so stripping
 * ACCESS_CAN_SPECULATE cannot fault on a partial-OOB buffer. */
TEST_F(DivergentRecordBounds, NonZeroBasePartialOobCoversFullVec4LoadExtent)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "cs_nonzero_base_partial_oob");
   b.shader->info.internal = false;

   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *size = nir_load_preamble(&b, 1, 32, .base = 4);
   nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 8);

   nir_def *off = nir_imul_imm(&b, nir_channel(&b, gid, 0), 256);
   nir_def *rem_off = nir_iadd_imm(&b, off, 0x14);
   nir_def *rem = nir_usub_sat(&b, size, rem_off);

   nir_def *ld0 = nir_load_agx(
      &b, 4, 32, ptr, off, .access = kRobustReadAccess,
      .base = (int)(AGX_NIR_MEMORY_INDEX_BYTES |
                    (0x14u << AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT)),
      .format = PIPE_FORMAT_R32_UINT, .sign_extend = 0);
   nir_def *sum = NULL;
   for (unsigned c = 0; c < 4; c++) {
      nir_def *v = nir_bounds_agx(&b, nir_channel(&b, ld0, c),
                                  nir_imm_int(&b, 4u * (c + 1u)), rem);
      sum = sum ? nir_fadd(&b, sum, v) : v;
   }

   /* Vec4 load at +0x24 with only lane 0 bounded (imm_end = 0x14 -> 0x28). */
   nir_def *ld1 = nir_load_agx(
      &b, 4, 32, ptr, off, .access = kRobustReadAccess,
      .base = (int)(AGX_NIR_MEMORY_INDEX_BYTES |
                    (0x24u << AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT)),
      .format = PIPE_FORMAT_R32_UINT, .sign_extend = 0);
   nir_def *v1 =
      nir_bounds_agx(&b, nir_channel(&b, ld1, 0), nir_imm_int(&b, 0x14u), rem);
   sum = nir_fadd(&b, sum, v1);
   nir_store_global(&b, sum, out_ptr, .write_mask = 1, .align_mul = 4);

   run_pass_and_cleanup(b.shader, true);

   nir_if *nif = find_guard_if(b.shader);
   ASSERT_NE(nif, nullptr);

   nir_alu_instr *ult = nir_def_as_alu_or_null(nif->condition.ssa);
   ASSERT_NE(ult, nullptr);
   ASSERT_EQ(ult->op, nir_op_ult);
   nir_alu_instr *lim = nir_def_as_alu_or_null(ult->src[1].src.ssa);
   ASSERT_NE(lim, nullptr);
   ASSERT_EQ(lim->op, nir_op_usub_sat);
   ASSERT_TRUE(nir_src_is_const(lim->src[1].src));
   /* Guard span must be 0x34 (0x24 + 16), not 0x28 (0x14 + 0x14). */
   EXPECT_EQ(nir_alu_src_as_uint(lim->src[1]), 0x33u);

   ralloc_free(b.shader);
}

/* Negative soundness cases for non-zero-base rem_off matching:
 *  - rem_delta > existing_off must be rejected;
 *  - rem_delta + max_imm_end <= existing_off must be rejected;
 *  - mismatched rem_root != off must be rejected. */
TEST_F(DivergentRecordBounds, NonZeroBaseRejectsInvalidRemDeltaAndMismatchedRoot)
{
   struct {
      const char *name;
      uint32_t rem_delta;
      uint32_t field0_off;
      uint32_t imm_base;
      bool mismatch_root;
   } cases[] = {
      {"rem_delta_gt_existing", 0x40u, 0x14u, 4u, false},
      {"end_le_existing", 0x10u, 0x24u, 4u, false},
      {"mismatched_root", 0x14u, 0x14u, 4u, true},
   };

   for (const auto &c : cases) {
      SCOPED_TRACE(c.name);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "%s", c.name);
      b.shader->info.internal = false;

      nir_def *gid = nir_load_global_invocation_id(&b, 32);
      nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *size = nir_load_preamble(&b, 1, 32, .base = 4);
      nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 8);

      nir_def *off = nir_imul_imm(&b, nir_channel(&b, gid, 0), 256);
      nir_def *other = nir_imul_imm(&b, nir_channel(&b, gid, 1), 256);
      nir_def *rem_off =
         nir_iadd_imm(&b, c.mismatch_root ? other : off, c.rem_delta);
      nir_def *rem = nir_usub_sat(&b, size, rem_off);

      nir_def *sum = NULL;
      for (unsigned r = 0; r < 2; r++) {
         const uint32_t foff = c.field0_off + 16u * r;
         nir_def *ld = nir_load_agx(
            &b, 4, 32, ptr, off, .access = kRobustReadAccess,
            .base = (int)(AGX_NIR_MEMORY_INDEX_BYTES |
                          (foff << AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT)),
            .format = PIPE_FORMAT_R32_UINT, .sign_extend = 0);
         for (unsigned lane = 0; lane < 4; lane++) {
            const uint32_t imm =
               c.imm_base + (c.rem_delta == 0x10u ? 0u : 16u * r) + 4u * lane;
            nir_def *v =
               nir_bounds_agx(&b, nir_channel(&b, ld, lane),
                              nir_imm_int(&b, imm), rem);
            sum = sum ? nir_fadd(&b, sum, v) : v;
         }
      }
      nir_store_global(&b, sum, out_ptr, .write_mask = 1, .align_mul = 4);

      nir_divergence_analysis(b.shader);
      EXPECT_FALSE(agx_nir_opt_divergent_record_bounds(b.shader, true));
      ralloc_free(b.shader);
   }
}

} /* namespace */
