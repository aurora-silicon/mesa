/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "hk_shader.h"
#include "asahi/lib/agx_abi.h"
#include "compiler/nir/nir_builder.h"
#include <stdio.h>

enum desc_uniformity {
   DESC_UNIFORM_CONST,
   DESC_NONUNIFORM_LANE,
   DESC_NONUNIFORM_SUBGROUP,
};

static nir_phi_instr *
create_scalar_phi(nir_shader *shader)
{
   nir_phi_instr *phi = nir_phi_instr_create(shader);
   nir_def_init(&phi->instr, &phi->def, 1, 32);
   return phi;
}

static bool
run_case(const char *name, enum desc_uniformity kind, bool expect_versioned)
{
   static const nir_shader_compiler_options options = {0};
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &options,
                                                  "%s", name);
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.workgroup_size_variable = false;

   /* Descriptor table entry: { u64 base, u32 size } (16 bytes per SSBO). */
   nir_def *ds = nir_load_descriptor_set_agx(&b, .desc_set = 0);
   nir_def *desc_off = NULL;
   switch (kind) {
   case DESC_UNIFORM_CONST:
      desc_off = nir_imm_int(&b, 0);
      break;
   case DESC_NONUNIFORM_LANE: {
      /* Lanes select distinct SSBO array elements (e.g. 64- vs 68-byte
       * descriptors). Defined outside the loop so it is loop-invariant,
       * but per-invocation divergent. */
      nir_def *lane = nir_load_local_invocation_index(&b);
      desc_off = nir_ishl_imm(&b, nir_iand_imm(&b, lane, 1), 4);
      break;
   }
   case DESC_NONUNIFORM_SUBGROUP: {
      /* Subgroups within the same workgroup select distinct SSBO array
       * elements. Subgroup-uniform, but NOT workgroup-uniform. */
      nir_def *sg = nir_load_subgroup_id(&b);
      desc_off = nir_ishl_imm(&b, nir_iand_imm(&b, sg, 1), 4);
      break;
   }
   }

   nir_def *base = nir_load_global_constant_offset(
      &b, 1, 64, ds, desc_off, .access = ACCESS_CAN_SPECULATE, .align_mul = 8);
   nir_def *bound = nir_load_global_constant_offset(
      &b, 1, 32, ds, nir_iadd_imm(&b, desc_off, 8),
      .access = ACCESS_CAN_SPECULATE, .align_mul = 4);

   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *out_ptr = nir_imm_int64(&b, 0x200000000ULL);

   nir_loop *loop = nir_push_loop(&b);
   nir_block *preheader = nir_loop_predecessor_block(loop);
   nir_block *header = nir_loop_first_block(loop);

   nir_phi_instr *iv_phi = create_scalar_phi(b.shader);
   nir_phi_instr_add_src(iv_phi, preheader, zero);
   nir_def *iv = &iv_phi->def;

   nir_push_if(&b, nir_uge(&b, iv, nir_imm_int(&b, 8)));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   /* 5 adjacent 4-byte fields inside a 32-byte AoS record (saves 4 checks). */
   nir_def *rec_off = nir_amul(&b, iv, nir_imm_int(&b, 32));
   nir_def *sum = zero;
   for (unsigned f = 0; f < 5; f++) {
      nir_def *off = f ? nir_iadd_imm(&b, rec_off, f * 4) : rec_off;
      nir_def *v = nir_load_global_bounded(&b, 1, 32, base, off, bound,
                                           .align_mul = 4);
      sum = nir_iadd(&b, sum, v);
   }

   /* Exercise both subgroup-convergent and workgroup-convergent ops inside
    * the loop body. */
   if (kind == DESC_NONUNIFORM_LANE) {
      sum = nir_reduce(&b, sum, .reduction_op = nir_op_iadd);
   } else if (kind == DESC_NONUNIFORM_SUBGROUP) {
      nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                  .memory_scope = SCOPE_WORKGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_mem_shared);
   }

   nir_store_global(&b, sum, out_ptr, .align_mul = 4);

   nir_def *iv_next = nir_iadd_imm(&b, iv, 1);
   nir_block *latch = nir_cursor_current_block(b.cursor);
   nir_phi_instr_add_src(iv_phi, latch, iv_next);
   b.cursor = nir_before_block(header);
   nir_builder_instr_insert(&b, &iv_phi->instr);
   nir_pop_loop(&b, loop);

   nir_validate_shader(b.shader, "before aligned robust loop");

   bool changed = hk_nir_g16_version_aligned_robust_loops(
      b.shader, VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_EXT,
      VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT);

   nir_validate_shader(b.shader, "after aligned robust loop");

   unsigned top_ifs = 0, top_loops = 0;
   unsigned bounded_loads = 0, unbounded_loads = 0;
   nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);
   foreach_list_typed(nir_cf_node, node, node, &impl->body) {
      if (node->type == nir_cf_node_if)
         top_ifs++;
      else if (node->type == nir_cf_node_loop)
         top_loops++;
   }
   nir_foreach_block(blk, impl) {
      nir_foreach_instr(instr, blk) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_load_global_bounded)
            bounded_loads++;
         else if (intr->intrinsic == nir_intrinsic_load_global)
            unbounded_loads++;
      }
   }

   bool ok = true;
   if (changed != expect_versioned) {
      fprintf(stderr, "FAIL %s: changed=%d expected=%d\n", name, changed,
              expect_versioned);
      ok = false;
   }
   if (expect_versioned) {
      if (top_ifs != 1 || top_loops != 0 || unbounded_loads != 5 ||
          bounded_loads != 5) {
         fprintf(stderr,
                 "FAIL %s: expected versioned fast+slow loops "
                 "(top_ifs=%u top_loops=%u unbounded=%u bounded=%u)\n",
                 name, top_ifs, top_loops, unbounded_loads, bounded_loads);
         ok = false;
      }
   } else {
      if (top_ifs != 0 || top_loops != 1 || unbounded_loads != 0 ||
          bounded_loads != 5) {
         fprintf(stderr,
                 "FAIL %s: expected intact loop "
                 "(top_ifs=%u top_loops=%u unbounded=%u bounded=%u)\n",
                 name, top_ifs, top_loops, unbounded_loads, bounded_loads);
         ok = false;
      }
   }

   ralloc_free(b.shader);
   return ok;
}

/* Verify that the struct fast loop compares block index ib < n_blocks
 * (not amul(ib, stride) < bound), so an ib whose 32-bit product wraps into
 * [0, bound) (e.g. stride=48, bound=48, ib=0x05555556 -> ib*48 = 32 < 48)
 * folds valid=false and redirects every field load to AGX_ZERO_PAGE_ADDRESS. */
static bool
run_wrap_ib_case(const char *name, uint32_t stride, uint32_t bound_val,
                 uint32_t wrap_ib)
{
   static const nir_shader_compiler_options options = {0};
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &options,
                                                  "%s", name);
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.workgroup_size_variable = false;

   nir_def *ds = nir_load_descriptor_set_agx(&b, .desc_set = 0);
   nir_def *base = nir_load_global_constant_offset(
      &b, 1, 64, ds, nir_imm_int(&b, 0), .access = ACCESS_CAN_SPECULATE,
      .align_mul = 8);
   nir_def *bound = nir_imm_int(&b, bound_val);
   nir_def *out_ptr = nir_imm_int64(&b, 0x200000000ULL);
   nir_def *zero = nir_imm_int(&b, 0);

   /* Load ib from memory so g16_try_version_bounded_loop cannot prove an upper
    * bound and the struct fast-loop path handles this loop. */
   nir_def *idx_buf = nir_imm_int64(&b, 0x300000000ULL);

   nir_loop *loop = nir_push_loop(&b);
   nir_block *preheader = nir_loop_predecessor_block(loop);
   nir_block *header = nir_loop_first_block(loop);

   nir_phi_instr *iv_phi = create_scalar_phi(b.shader);
   nir_phi_instr_add_src(iv_phi, preheader, zero);
   nir_def *iv = &iv_phi->def;

   nir_push_if(&b, nir_uge(&b, iv, nir_imm_int(&b, 4)));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   /* Load ib directly from memory so g16_try_version_bounded_loop skips this
    * loop and the struct fast-loop path versions it. After versioning we plug
    * in wrap_ib for raw_ib to evaluate the emitted fast-loop bounds check. */
   nir_def *ib = nir_load_global(&b, 1, 32, idx_buf, .align_mul = 4);
   nir_def *rec_off = nir_amul(&b, ib, nir_imm_int(&b, stride));
   nir_def *sum = zero;
   for (unsigned f = 0; f < 5; f++) {
      nir_def *off = f ? nir_iadd_imm(&b, rec_off, f * 4) : rec_off;
      nir_def *v = nir_load_global_bounded(&b, 1, 32, base, off, bound,
                                           .align_mul = 4);
      sum = nir_iadd(&b, sum, v);
   }
   nir_store_global(&b, sum, out_ptr, .align_mul = 4);

   nir_def *iv_next = nir_iadd_imm(&b, iv, 1);
   nir_block *latch = nir_cursor_current_block(b.cursor);
   nir_phi_instr_add_src(iv_phi, latch, iv_next);
   b.cursor = nir_before_block(header);
   nir_builder_instr_insert(&b, &iv_phi->instr);
   nir_pop_loop(&b, loop);

   nir_validate_shader(b.shader, "before wrap_ib");
   bool changed = hk_nir_g16_version_aligned_robust_loops(
      b.shader, VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_EXT,
      VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT);
   nir_validate_shader(b.shader, "after wrap_ib");

   /* Plug in wrap_ib for the runtime index load inside the versioned fast loop,
    * then fold constants/algebraic to evaluate the fast-loop check. */
   nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);
   nir_if *top_if = NULL;
   foreach_list_typed(nir_cf_node, node, node, &impl->body) {
      if (node->type == nir_cf_node_if) {
         top_if = nir_cf_node_as_if(node);
         break;
      }
   }
   if (!top_if) {
      fprintf(stderr, "FAIL %s: missing versioned if\n", name);
      ralloc_free(b.shader);
      return false;
   }
   foreach_list_typed(nir_cf_node, cn, node, &top_if->then_list) {
      nir_foreach_block_in_cf_node(blk, cn) {
         nir_foreach_instr_safe(instr, blk) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_global &&
                intr->src[0].ssa == idx_buf) {
               nir_builder rb = nir_builder_at(nir_before_instr(instr));
               nir_def_replace(&intr->def, nir_imm_int(&rb, wrap_ib));
            }
         }
      }
   }

   bool progress;
   do {
      progress = false;
      NIR_PASS(progress, b.shader, nir_opt_copy_prop);
      NIR_PASS(progress, b.shader, nir_opt_constant_folding);
      NIR_PASS(progress, b.shader, nir_opt_algebraic);
      NIR_PASS(progress, b.shader, nir_opt_dce);
   } while (progress);
   nir_validate_shader(b.shader, "after wrap_ib fold");

   bool ok = changed;
   nir_scalar cond = nir_scalar_resolved(top_if->condition.ssa, 0);
   if (!nir_scalar_is_const(cond) || !nir_scalar_as_bool(cond)) {
      fprintf(stderr, "FAIL %s: expected aligned guard to fold TRUE\n", name);
      ok = false;
   }

   /* Inside the fast (then) loop, every lowered load_global address must fold
    * onto AGX_ZERO_PAGE_ADDRESS (valid == false for wrapping ib). */
   unsigned fast_raw = 0;
   foreach_list_typed(nir_cf_node, cn, node, &top_if->then_list) {
      nir_foreach_block_in_cf_node(blk, cn) {
         nir_foreach_instr(instr, blk) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_load_global)
               continue;
            fast_raw++;
            nir_scalar addr = nir_scalar_resolved(intr->src[0].ssa, 0);
            if (!nir_scalar_is_const(addr) ||
                nir_scalar_as_uint(addr) < AGX_ZERO_PAGE_ADDRESS ||
                nir_scalar_as_uint(addr) >=
                   AGX_ZERO_PAGE_ADDRESS + AGX_ZERO_PAGE_SIZE) {
               fprintf(stderr,
                       "FAIL %s: wrapping ib load did not fold to zero page "
                       "(is_const=%d val=0x%llx)\n",
                       name, nir_scalar_is_const(addr),
                       nir_scalar_is_const(addr)
                          ? (unsigned long long)nir_scalar_as_uint(addr)
                          : 0ULL);
               ok = false;
            }
         }
      }
   }
   if (fast_raw != 5) {
      fprintf(stderr, "FAIL %s: expected 5 fast raw loads, got %u\n", name,
              fast_raw);
      ok = false;
   }

   ralloc_free(b.shader);
   return ok;
}

/* Verify that clearing the ranges hash table after nir_index_ssa_defs()
 * prevents a stale small upper bound from an earlier loop from leaking onto an
 * unrelated SSA def with the same index in a second loop. */
static bool
run_two_loops_ranges_reset_case(void)
{
   static const nir_shader_compiler_options options = {0};
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &options,
                                                  "two_loops_ranges_reset");
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.workgroup_size_variable = false;

   nir_def *ds = nir_load_descriptor_set_agx(&b, .desc_set = 0);
   nir_def *base = nir_load_global_constant_offset(
      &b, 1, 64, ds, nir_imm_int(&b, 0), .access = ACCESS_CAN_SPECULATE,
      .align_mul = 8);
   nir_def *bound = nir_load_global_constant_offset(
      &b, 1, 32, ds, nir_imm_int(&b, 8), .access = ACCESS_CAN_SPECULATE,
      .align_mul = 4);
   nir_def *idx_buf = nir_imm_int64(&b, 0x300000000ULL);
   nir_def *out_ptr = nir_imm_int64(&b, 0x200000000ULL);
   nir_def *zero = nir_imm_int(&b, 0);

   /* Loop 1: struct-versioned loop with a bounded local term (ib*32 + (x&3)*4). */
   {
      nir_loop *loop = nir_push_loop(&b);
      nir_block *preheader = nir_loop_predecessor_block(loop);
      nir_block *header = nir_loop_first_block(loop);
      nir_phi_instr *iv_phi = create_scalar_phi(b.shader);
      nir_phi_instr_add_src(iv_phi, preheader, zero);
      nir_def *iv = &iv_phi->def;

      nir_push_if(&b, nir_uge(&b, iv, nir_imm_int(&b, 4)));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_def *ib = nir_load_global(&b, 1, 32, idx_buf, .align_mul = 4);
      nir_def *small_local = nir_ishl_imm(&b, nir_iand_imm(&b, ib, 3), 2);
      nir_def *rec_off = nir_amul(&b, ib, nir_imm_int(&b, 32));
      nir_def *sum = zero;
      for (unsigned f = 0; f < 5; f++) {
         nir_def *off =
            nir_iadd(&b, rec_off,
                     f == 0 ? small_local : nir_imm_int(&b, f * 4));
         nir_def *v = nir_load_global_bounded(&b, 1, 32, base, off, bound,
                                              .align_mul = 4);
         sum = nir_iadd(&b, sum, v);
      }
      nir_store_global(&b, sum, out_ptr, .align_mul = 4);

      nir_def *iv_next = nir_iadd_imm(&b, iv, 1);
      nir_phi_instr_add_src(iv_phi, nir_cursor_current_block(b.cursor), iv_next);
      b.cursor = nir_before_block(header);
      nir_builder_instr_insert(&b, &iv_phi->instr);
      nir_pop_loop(&b, loop);
   }

   /* Loop 2: loads with an UNBOUNDED local term (raw load_global) added to
    * amul(ib, 32). None of these loads may be classified as fitting inside
    * stride=32 even after loop 1 cloning renumbers SSA defs. */
   {
      nir_loop *loop = nir_push_loop(&b);
      nir_block *preheader = nir_loop_predecessor_block(loop);
      nir_block *header = nir_loop_first_block(loop);
      nir_phi_instr *iv_phi = create_scalar_phi(b.shader);
      nir_phi_instr_add_src(iv_phi, preheader, zero);
      nir_def *iv = &iv_phi->def;

      nir_push_if(&b, nir_uge(&b, iv, nir_imm_int(&b, 4)));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_def *ib = nir_load_global(&b, 1, 32, idx_buf, .align_mul = 4);
      nir_def *unbounded_local = nir_load_global(&b, 1, 32, idx_buf, .align_mul = 4);
      nir_def *rec_off = nir_amul(&b, ib, nir_imm_int(&b, 32));
      nir_def *sum = zero;
      for (unsigned f = 0; f < 5; f++) {
         nir_def *off = nir_iadd(&b, rec_off, unbounded_local);
         nir_def *v = nir_load_global_bounded(&b, 1, 32, base, off, bound,
                                              .align_mul = 4);
         sum = nir_iadd(&b, sum, v);
      }
      nir_store_global(&b, sum, out_ptr, .align_mul = 4);

      nir_def *iv_next = nir_iadd_imm(&b, iv, 1);
      nir_phi_instr_add_src(iv_phi, nir_cursor_current_block(b.cursor), iv_next);
      b.cursor = nir_before_block(header);
      nir_builder_instr_insert(&b, &iv_phi->instr);
      nir_pop_loop(&b, loop);
   }

   nir_validate_shader(b.shader, "before two_loops");
   bool changed = hk_nir_g16_version_aligned_robust_loops(
      b.shader, VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_EXT,
      VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT);
   nir_validate_shader(b.shader, "after two_loops");

   unsigned top_ifs = 0, top_loops = 0;
   nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);
   foreach_list_typed(nir_cf_node, node, node, &impl->body) {
      if (node->type == nir_cf_node_if)
         top_ifs++;
      else if (node->type == nir_cf_node_loop)
         top_loops++;
   }

   bool ok = changed && top_ifs == 1 && top_loops == 1;
   if (!ok) {
      fprintf(stderr,
              "FAIL two_loops_ranges_reset: changed=%d top_ifs=%u top_loops=%u "
              "(want 1, 1, 1)\n",
              changed, top_ifs, top_loops);
   }
   ralloc_free(b.shader);
   return ok;
}

int
main(void)
{
   bool ok = true;
   ok &= run_case("uniform_descriptor_versions_loop", DESC_UNIFORM_CONST, true);
   ok &= run_case("nonuniform_lane_descriptor_intact", DESC_NONUNIFORM_LANE,
                  false);
   ok &= run_case("nonuniform_subgroup_descriptor_intact",
                  DESC_NONUNIFORM_SUBGROUP, false);
   ok &= run_wrap_ib_case("nonpow2_stride48_wrap_ib_rejected", 48, 48,
                          0x05555556u);
   ok &= run_wrap_ib_case("pow2_stride32_wrap_ib_rejected", 32, 64,
                          0x08000000u);
   ok &= run_two_loops_ranges_reset_case();
   if (!ok)
      return 1;
   printf("hk_aligned_robust_loop_test: PASS (6/6 cases)\n");
   return 0;
}
