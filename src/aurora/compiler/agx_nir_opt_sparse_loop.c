/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "agx_nir.h"
#include "compiler/nir/nir_builder.h"

/*
 * Adjacent fragments can select different layers of the same material. In
 *
 *    for (i = 0; i < N; ++i)
 *       if (active(weight[i]))
 *          acc = shade(acc, i);
 *
 * a SIMD group executes shade once per bit in the union of active layers.
 * Walk each lane's active bits in ascending order instead. That takes at
 * most max(popcount(active)) trips with any shading. Don't move or speculate
 * any samples, or mix lanes around implicit derivatives or subgroup ops.
 *
 * Match small scalarized tables indexed by a tree of comparisons. For the
 * least set bit i of mask, i < k iff (mask & ((1 << k) - 1)) != 0. Thus no
 * bit scan is needed. An empty mask takes one trip through the empty arm.
 */

#define MAX_LAYERS 8

static bool
is_const(nir_src src, unsigned value)
{
   return nir_src_num_components(src) == 1 && nir_src_is_const(src) &&
          nir_src_as_uint(src) == value;
}

static nir_alu_instr *
scalar_alu(nir_def *def)
{
   nir_alu_instr *alu = nir_def_as_alu_or_null(def);
   if (!alu || def->num_components != 1)
      return NULL;

   for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; ++i) {
      if (nir_src_num_components(alu->src[i].src) != 1)
         return NULL;
   }
   return alu;
}

static unsigned
split_point(nir_alu_instr *cmp, nir_def *iv)
{
   if (!cmp || (cmp->op != nir_op_ilt && cmp->op != nir_op_ult) ||
       cmp->src[0].src.ssa != iv || !nir_src_is_const(cmp->src[1].src))
      return 0;

   return nir_src_as_uint(cmp->src[1].src);
}

/* Resolve one leaf without cloning or moving any of its producers. */
static nir_def *
weight_at(nir_def *weight, nir_def *iv, nir_block *pre, unsigned i)
{
   for (unsigned depth = 0; depth < MAX_LAYERS; ++depth) {
      if (nir_block_dominates(nir_def_block(weight), pre))
         return weight;

      nir_alu_instr *sel = scalar_alu(weight);
      if (!sel || sel->op != nir_op_bcsel)
         return NULL;

      unsigned k = split_point(scalar_alu(sel->src[0].src.ssa), iv);
      if (!k)
         return NULL;
      weight = sel->src[i < k ? 1 : 2].src.ssa;
   }
   return NULL;
}

static bool
fixed_descriptor(nir_def *def, nir_block *pre)
{
   return nir_block_dominates(nir_def_block(def), pre) ||
          (nir_def_is_intrinsic(def) &&
           nir_def_as_intrinsic(def)->intrinsic == nir_intrinsic_load_preamble);
}

static bool
lane_local(nir_instr *ins, nir_block *pre, unsigned *samples)
{
   switch (ins->type) {
   case nir_instr_type_alu:
   case nir_instr_type_phi:
   case nir_instr_type_load_const:
      return true;

   case nir_instr_type_intrinsic: {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(ins);
      if (intr->intrinsic == nir_intrinsic_load_preamble)
         return true;
      if (intr->intrinsic != nir_intrinsic_load_constant_agx)
         return false;

      unsigned access = nir_intrinsic_access(intr);
      return (access & ACCESS_CAN_REORDER) && (access & ACCESS_NON_WRITEABLE) &&
             !(access & (ACCESS_COHERENT | ACCESS_VOLATILE));
   }

   case nir_instr_type_tex: {
      nir_tex_instr *tex = nir_instr_as_tex(ins);
      if (tex->op != nir_texop_txd || tex->is_sparse)
         return false;

      for (unsigned i = 0; i < tex->num_srcs; ++i) {
         switch (tex->src[i].src_type) {
         case nir_tex_src_ddx:
         case nir_tex_src_ddy:
         case nir_tex_src_backend1:
         case nir_tex_src_coord:
            break;
         default:
            if (!fixed_descriptor(tex->src[i].src.ssa, pre))
               return false;
         }
      }
      ++*samples;
      return true;
   }
   default:
      return false;
   }
}

static bool
compact_loop(nir_builder *b, nir_loop *loop)
{
   nir_block *pre = nir_loop_predecessor_block(loop);
   nir_block *head = nir_loop_first_block(loop);
   nir_block *tail = nir_loop_last_block(loop);
   nir_if *guard = nir_block_get_following_if(head);
   if (nir_loop_has_continue_construct(loop) || !guard ||
       !nir_cf_list_is_empty_block(&guard->else_list))
      return false;

   nir_block *join = nir_cf_node_as_block(nir_cf_node_next(&guard->cf_node));
   nir_if *exit = nir_block_get_following_if(join);
   if (!exit || nir_cf_node_next(&exit->cf_node) != &tail->cf_node ||
       !exec_list_is_empty(&tail->instr_list) ||
       !nir_cf_list_is_empty_block(&exit->else_list) ||
       nir_if_first_then_block(exit) != nir_if_last_then_block(exit))
      return false;

   nir_instr *br = nir_block_first_instr(nir_if_first_then_block(exit));
   if (!br || !nir_instr_is_last(br) || br->type != nir_instr_type_jump ||
       nir_instr_as_jump(br)->type != nir_jump_break)
      return false;

   nir_alu_instr *end = scalar_alu(exit->condition.ssa);
   if (!end || (end->op != nir_op_ige && end->op != nir_op_uge) ||
       !nir_src_is_const(end->src[1].src) || end->instr.block != join ||
       end->src[1].src.ssa->bit_size != 32)
      return false;

   unsigned n = nir_src_as_uint(end->src[1].src);
   nir_alu_instr *inc = scalar_alu(end->src[0].src.ssa);
   if (n < 3 || n > MAX_LAYERS || !inc || inc->op != nir_op_iadd ||
       inc->instr.block != join || !is_const(inc->src[1].src, 1))
      return false;

   nir_def *iv = inc->src[0].src.ssa;
   if (iv->bit_size != 32 || !nir_def_is_phi(iv) || nir_def_block(iv) != head)
      return false;

   unsigned samples = 0;
   nir_foreach_block_in_cf_node(block, &loop->cf_node) {
      nir_foreach_instr(ins, block) {
         if (ins != br && !lane_local(ins, pre, &samples))
            return false;
      }
   }
   if (samples < 3)
      return false;

   /* Only the guarded updates may escape. Every state variable must pass
    * through untouched when the guard is false, including on the last trip.
    */
   nir_block *empty = nir_if_first_else_block(guard);
   nir_foreach_phi(phi, head) {
      nir_def *back = nir_phi_get_src_from_block(phi, tail)->src.ssa;
      if (phi == nir_def_as_phi(iv)) {
         if (!is_const(nir_phi_get_src_from_block(phi, pre)->src, 0) ||
             back != &inc->def)
            return false;
      } else if (nir_def_block(back) != join || !nir_def_is_phi(back) ||
                 nir_phi_get_src_from_block(nir_def_as_phi(back), empty)->src.ssa !=
                    &phi->def) {
         return false;
      }
   }

   nir_foreach_instr(ins, join) {
      if (ins->type == nir_instr_type_phi) {
         nir_phi_instr *phi = nir_instr_as_phi(ins);
         nir_def *old = nir_phi_get_src_from_block(phi, empty)->src.ssa;
         if (!nir_def_is_phi(old) || nir_def_block(old) != head ||
             nir_phi_get_src_from_block(nir_def_as_phi(old), tail)->src.ssa !=
                &phi->def)
            return false;
      } else if (ins != &inc->instr && ins != &end->instr) {
         return false;
      }
   }

   nir_foreach_use_including_if(use, &inc->def) {
      if (use != &end->src[0].src &&
          use != &nir_phi_get_src_from_block(nir_def_as_phi(iv), tail)->src)
         return false;
   }
   nir_foreach_use_including_if(use, &end->def) {
      if (use != &exit->condition)
         return false;
   }

   /* The final contents of the header can differ if trailing iterations
    * are skipped. Include phi uses in enclosing branches in this check.
    */
   nir_foreach_instr(ins, head) {
      nir_foreach_use_including_if(use, nir_instr_def(ins)) {
         nir_cf_node *node = nir_src_is_if(use)
                                ? &nir_src_use_if(use)->cf_node
                                : &nir_src_use_instr(use)->block->cf_node;
         while (node && node != &loop->cf_node)
            node = node->parent;
         if (!node)
            return false;
      }
   }

   nir_foreach_use_including_if(use, iv) {
      if (use == &inc->src[0].src)
         continue;
      if (nir_src_is_if(use) || nir_src_use_instr(use)->type != nir_instr_type_alu)
         return false;
      nir_alu_instr *alu = nir_instr_as_alu(nir_src_use_instr(use));
      unsigned k = split_point(scalar_alu(&alu->def), iv);
      if (!k || k >= n || alu->instr.block != head)
         return false;
   }

   nir_alu_instr *test = scalar_alu(guard->condition.ssa);
   bool invert = test && test->op == nir_op_inot;
   if (invert)
      test = scalar_alu(test->src[0].src.ssa);
   if (!test || test->op != (invert ? nir_op_fge : nir_op_flt) ||
       !is_const(test->src[0].src, 0) ||
       !nir_block_dominates(nir_def_block(test->src[0].src.ssa), pre))
      return false;

   nir_def *weights[MAX_LAYERS];
   unsigned conditional = 0;
   for (unsigned i = 0; i < n; ++i) {
      weights[i] = weight_at(test->src[1].src.ssa, iv, pre, i);
      if (!weights[i] || weights[i]->num_components != 1 ||
          !weights[i]->divergent)
         return false;
      nir_alu_instr *sel = scalar_alu(weights[i]);
      if (sel && sel->op == nir_op_bcsel &&
          (is_const(sel->src[1].src, 0) || is_const(sel->src[2].src, 0)))
         ++conditional;
   }
   if (conditional < n - 1)
      return false;

   b->cursor = nir_before_cf_node(&loop->cf_node);
   nir_def *initial = nir_imm_int(b, 0);
   for (unsigned i = 0; i < n; ++i) {
      /* Retain the original comparison's NaN and signed-zero behaviour. */
      nir_alu_instr *cmp = nir_alu_instr_clone(b->shader, test);
      cmp->src[1].src = nir_src_for_ssa(weights[i]);
      nir_builder_instr_insert(b, &cmp->instr);
      nir_def *bit = nir_imm_int(b, BITFIELD_BIT(i));
      nir_def *zero = nir_imm_int(b, 0);
      nir_def *flag = nir_bcsel(b, &cmp->def, invert ? zero : bit,
                               invert ? bit : zero);
      initial = nir_ior(b, initial, flag);
   }

   nir_phi_instr *mask = nir_def_as_phi(iv);
   nir_src_rewrite(&nir_phi_get_src_from_block(mask, pre)->src, initial);
   b->cursor = nir_after_phis(head);
   nir_foreach_instr_safe(ins, head) {
      if (ins->type != nir_instr_type_alu)
         continue;
      nir_alu_instr *alu = scalar_alu(nir_instr_def(ins));
      unsigned k = split_point(alu, iv);
      if (!k)
         continue;
      nir_def *bits = nir_iand_imm(b, iv, BITFIELD_MASK(k));
      nir_def_rewrite_uses(&alu->def, nir_ine_imm(b, bits, 0));
   }
   nir_src_rewrite(&guard->condition, nir_ine_imm(b, iv, 0));
   b->cursor = nir_before_instr(&inc->instr);
   nir_def *next = nir_iand(b, iv, nir_iadd_imm(b, iv, -1));
   nir_src_rewrite(&nir_phi_get_src_from_block(mask, tail)->src, next);
   nir_src_rewrite(&exit->condition, nir_ieq_imm(b, next, 0));
   return true;
}

bool
agx_nir_opt_sparse_loop(nir_shader *shader)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   /* Keep this to a single top-level loop. A second pressure peak can
    * force the extra live mask across a register allocation tier.
    */
   nir_loop *loop = nir_find_next_loop(nir_start_block(impl));
   if (!loop || loop->cf_node.parent != &impl->cf_node ||
       nir_find_next_loop(nir_loop_first_block(loop)))
      return false;

   nir_builder b = nir_builder_create(impl);
   nir_metadata_require(impl, nir_metadata_divergence | nir_metadata_dominance |
                                 nir_metadata_block_index);
   return nir_progress(compact_loop(&b, loop), impl, nir_metadata_control_flow);
}
