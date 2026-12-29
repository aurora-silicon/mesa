/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * hk_nir_lower_ray_queries() lowers software BVH box intersection with an
 * inactive-AABB check on bounds.min.x == NaN. If that NaN check lacks
 * nir_fp_preserve_nan, nir_opt_algebraic folds fneu(min_x, min_x) to false
 * and rays can falsely intersect inactive AABBs whose remaining bounds are
 * finite.
 */
#undef NDEBUG
#include "hk_nir_ray_tracing.h"

#include "aurora/compiler/agx_compile.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"

#include <assert.h>
#include <stdio.h>

static void
opt_loop(nir_shader *nir)
{
   bool progress;
   do {
      progress = false;
      progress |= nir_opt_copy_prop(nir);
      progress |= nir_opt_fp_math_ctrl(nir);
      progress |= nir_opt_algebraic(nir);
      progress |= nir_opt_constant_folding(nir);
      progress |= nir_opt_dce(nir);
   } while (progress);
}

static unsigned
count_global_loads(nir_shader *nir)
{
   unsigned loads = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(nir)) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic ==
                nir_intrinsic_load_global)
            loads++;
      }
   }
   return loads;
}

static nir_shader *
build_rq_loop_shader(int mode)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "rt-rq-loop");

   nir_variable *rq_var =
      nir_local_variable_create(b.impl, glsl_uint64_t_type(), "rq");
   rq_var->data.ray_query = true;
   b.shader->info.ray_queries = 1;
   nir_def *rq = &nir_build_deref_var(&b, rq_var)->def;

   nir_def *as = nir_load_global(&b, 1, 64, nir_imm_int64(&b, 0x1000),
                                 .align_mul = 8);
   nir_def *dir = nir_load_global(&b, 3, 32, nir_imm_int64(&b, 0x1008),
                                  .align_mul = 4);
   nir_rq_initialize(&b, rq, as, nir_imm_int(&b, 0), nir_imm_int(&b, 0xff),
                     nir_imm_vec3(&b, 0, 0, -1), nir_imm_float(&b, 0.0f),
                     dir, nir_imm_float(&b, 10.0f));

   nir_loop *loop = nir_push_loop(&b);
   {
      nir_break_if(&b, nir_inot(&b, nir_rq_proceed(&b, 1, rq)));
      if (mode == 1) {
         nir_def *obj_org = nir_rq_load(
            &b, 3, 32, rq, .committed = false,
            .ray_query_value =
               nir_ray_query_value_intersection_object_ray_origin);
         nir_def *obj_dir = nir_rq_load(
            &b, 3, 32, rq, .committed = false,
            .ray_query_value =
               nir_ray_query_value_intersection_object_ray_direction);
         nir_def *bary = nir_rq_load(
            &b, 2, 32, rq, .committed = false,
            .ray_query_value = nir_ray_query_value_intersection_barycentrics);
         nir_def *sum = nir_fadd(&b, obj_org, obj_dir);
         nir_def *out = nir_vec3(
            &b, nir_fadd(&b, nir_channel(&b, sum, 0), nir_channel(&b, bary, 0)),
            nir_fadd(&b, nir_channel(&b, sum, 1), nir_channel(&b, bary, 1)),
            nir_channel(&b, sum, 2));
         nir_store_global(&b, out, nir_imm_int64(&b, 0x3000), .align_mul = 4,
                          .write_mask = 0x7);
      }
      nir_rq_confirm_intersection(&b, rq);
   }
   nir_pop_loop(&b, loop);

   if (mode == 2) {
      nir_def *obj_org = nir_rq_load(
         &b, 3, 32, rq, .committed = true,
         .ray_query_value =
            nir_ray_query_value_intersection_object_ray_origin);
      nir_def *obj_dir = nir_rq_load(
         &b, 3, 32, rq, .committed = true,
         .ray_query_value =
            nir_ray_query_value_intersection_object_ray_direction);
      nir_store_global(&b, nir_fadd(&b, obj_org, obj_dir),
                       nir_imm_int64(&b, 0x3000), .align_mul = 4,
                       .write_mask = 0x7);
   }

   nir_def *ct = nir_rq_load(
      &b, 1, 32, rq, .committed = true,
      .ray_query_value = nir_ray_query_value_intersection_t);
   nir_store_global(&b, ct, nir_imm_int64(&b, 0x2000), .align_mul = 4,
                    .write_mask = 1);

   assert(hk_nir_lower_ray_queries(b.shader));
   opt_loop(b.shader);
   nir_validate_shader(b.shader, "rq loop lowered");
   return b.shader;
}

static bool
check_candidate_object_ray_and_inv_dir(void)
{
   nir_shader *base = build_rq_loop_shader(0);
   nir_shader *cand = build_rq_loop_shader(1);
   nir_shader *comm = build_rq_loop_shader(2);

   unsigned loads_base = count_global_loads(base);
   unsigned loads_cand = count_global_loads(cand);
   unsigned loads_comm = count_global_loads(comm);

   bool ok = true;
   /* Candidate object-space ray origin/direction reuse trav.origin/direction
    * without any extra global wto matrix loads; committed queries still load
    * the instance wto matrix from closest.instance_addr. */
   if (loads_cand != loads_base) {
      fprintf(stderr,
              "hk_nir_lower_ray_queries: candidate object ray added global "
              "loads (%u vs baseline %u)\n",
              loads_cand, loads_base);
      ok = false;
   }
   if (loads_comm < loads_base + 3) {
      fprintf(stderr,
              "hk_nir_lower_ray_queries: committed object ray missing wto "
              "matrix loads (%u vs baseline %u)\n",
              loads_comm, loads_base);
      ok = false;
   }

   /* Outer while (rayQueryProceedEXT) loop header must not execute frcp
    * (inv_dir is guarded by incomplete), and lower_rq_proceed() must not feed
    * nir_undef phi sources into the traversal/confirm phis (which AGX lowers
    * to per-iteration mov_imm #0 inside the proceed loop). */
   nir_function_impl *impl = nir_shader_get_entrypoint(cand);
   nir_loop *outer_loop = NULL;
   foreach_list_typed(nir_cf_node, cf, node, &impl->body) {
      if (cf->type == nir_cf_node_loop) {
         outer_loop = nir_cf_node_as_loop(cf);
         break;
      }
   }
   if (!outer_loop) {
      fprintf(stderr, "hk_nir_lower_ray_queries: missing outer proceed loop\n");
      ok = false;
   } else {
      nir_block *hdr = nir_loop_first_block(outer_loop);
      unsigned hdr_frcps = 0;
      nir_foreach_instr(instr, hdr) {
         if (instr->type == nir_instr_type_alu &&
             nir_instr_as_alu(instr)->op == nir_op_frcp)
            hdr_frcps++;
      }
      unsigned total_frcps = 0, inner_undef_phi_srcs = 0;
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_alu &&
                nir_instr_as_alu(instr)->op == nir_op_frcp)
               total_frcps++;
            if (block != hdr && instr->type == nir_instr_type_phi) {
               nir_foreach_phi_src(src, nir_instr_as_phi(instr)) {
                  if (nir_def_instr(src->src.ssa)->type == nir_instr_type_undef)
                     inner_undef_phi_srcs++;
               }
            }
         }
      }
      if (hdr_frcps != 0 || total_frcps == 0) {
         fprintf(stderr,
                 "hk_nir_lower_ray_queries: expected inv_dir frcp guarded "
                 "inside incomplete branch (hdr=%u total=%u)\n",
                 hdr_frcps, total_frcps);
         ok = false;
      }
      if (inner_undef_phi_srcs != 0) {
         fprintf(stderr,
                 "hk_nir_lower_ray_queries: proceed lowering fed %u nir_undef "
                 "phi sources into inner traversal/merge phis\n",
                 inner_undef_phi_srcs);
         ok = false;
      }
   }

   ralloc_free(base);
   ralloc_free(cand);
   ralloc_free(comm);
   return ok;
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "rt-inactive-aabb-nan");

   nir_variable *rq_var =
      nir_local_variable_create(b.impl, glsl_uint64_t_type(), "rq");
   rq_var->data.ray_query = true;
   b.shader->info.ray_queries = 1;
   nir_def *rq = &nir_build_deref_var(&b, rq_var)->def;

   nir_def *as = nir_load_global(&b, 1, 64, nir_imm_int64(&b, 0x1000),
                                 .align_mul = 8);
   nir_rq_initialize(&b, rq, as, nir_imm_int(&b, 0), nir_imm_int(&b, 0xff),
                     nir_imm_vec3(&b, 0, 0, -1), nir_imm_float(&b, 0.0f),
                     nir_imm_vec3(&b, 0, 0, 1), nir_imm_float(&b, 10.0f));
   nir_def *proceed = nir_rq_proceed(&b, 1, rq);
   nir_store_global(&b, nir_b2i32(&b, proceed), nir_imm_int64(&b, 0x2000),
                    .align_mul = 4, .write_mask = 1);

   assert(hk_nir_lower_ray_queries(b.shader));
   opt_loop(b.shader);

   unsigned nan_checks = 0;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if ((alu->op == nir_op_fneu || alu->op == nir_op_feq) &&
             nir_alu_instr_is_nan_preserve(alu) &&
             alu->src[0].src.ssa == alu->src[1].src.ssa) {
            nan_checks++;
         }
      }
   }

   /* Each internal BVH box node tests two child AABBs for min.x == NaN. */
   if (nan_checks < 2) {
      fprintf(stderr,
              "hk_nir_lower_ray_queries: expected >= 2 NaN-preserving AABB "
              "checks after nir_opt_algebraic, found %u\n",
              nan_checks);
      ralloc_free(b.shader);
      glsl_type_singleton_decref();
      return 1;
   }

   ralloc_free(b.shader);
   bool ok = check_candidate_object_ray_and_inv_dir();
   glsl_type_singleton_decref();
   return ok ? 0 : 1;
}
