/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 */

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_instr_set.h"
#include "util/u_dynarray.h"
#include "agx_nir.h"

/* The boundary is a workgroup-wide rendezvous and shared-memory fence.
 * Divergence is an additional refusal; correctness uses the barrier's
 * workgroup execution scope on a valid shader. */
static bool
shared_phase_barrier_instr(nir_block *block, bool entry)
{
   if (!block)
      return false;

   nir_instr *instr = entry ? nir_block_last_instr(block)
                            : nir_block_first_instr(block);
   if (!instr || instr->type != nir_instr_type_intrinsic)
      return false;

   nir_intrinsic_instr *barrier = nir_instr_as_intrinsic(instr);
   return barrier->intrinsic == nir_intrinsic_barrier &&
          nir_intrinsic_execution_scope(barrier) == SCOPE_WORKGROUP &&
          nir_intrinsic_memory_scope(barrier) == SCOPE_DEVICE &&
          nir_intrinsic_memory_modes(barrier) == nir_var_mem_shared &&
          nir_intrinsic_memory_semantics(barrier) == NIR_MEMORY_ACQ_REL;
}

static bool
shared_phase_boundary(nir_block *block, bool entry)
{
   return block && !block->divergent && shared_phase_barrier_instr(block, entry);
}

static bool
shared_phase_load(const nir_intrinsic_instr *intrin, UNUSED const void *data)
{
   return intrin->intrinsic == nir_intrinsic_load_shared &&
          nir_intrinsic_access(intrin) == 0 && intrin->def.bit_size == 32 &&
          intrin->def.num_components == 1;
}

static bool
block_has_two_shared_phase_loads(nir_block *block)
{
   unsigned count = 0;
   nir_foreach_instr(instr, block) {
      if (instr->type == nir_instr_type_intrinsic &&
          shared_phase_load(nir_instr_as_intrinsic(instr), NULL)) {
         if (++count >= 2)
            return true;
      }
   }
   return false;
}

static bool
impl_has_shared_phase_candidate(nir_function_impl *impl)
{
   nir_foreach_block(pre, impl) {
      nir_loop *loop = nir_block_get_following_loop(pre);
      if (!loop)
         continue;
      if (!shared_phase_barrier_instr(nir_loop_predecessor_block(loop), true) ||
          !shared_phase_barrier_instr(nir_loop_successor_block(loop), false))
         continue;
      nir_foreach_block_in_cf_node(block, &loop->cf_node) {
         if (block_has_two_shared_phase_loads(block))
            return true;
      }
   }
   return false;
}

/* Check the entire structured phase for writes, not just the candidate
 * block. Two workgroup rendezvous exclude stores from peers outside it. */
static bool
shared_phase_readonly(nir_loop *loop)
{
   if (!shared_phase_boundary(nir_loop_predecessor_block(loop), true) ||
       !shared_phase_boundary(nir_loop_successor_block(loop), false))
      return false;

   nir_foreach_block_in_cf_node(block, &loop->cf_node) {
      nir_foreach_instr(instr, block) {
         switch (instr->type) {
         case nir_instr_type_phi:
         case nir_instr_type_load_const:
         case nir_instr_type_alu:
            break;
         case nir_instr_type_intrinsic:
            if (!shared_phase_load(nir_instr_as_intrinsic(instr), NULL))
               return false;
            break;
         case nir_instr_type_jump: {
            nir_jump_instr *jump = nir_instr_as_jump(instr);
            if (jump->type != nir_jump_break && jump->type != nir_jump_continue)
               return false;
            break;
         }
         default:
            return false;
         }
      }
   }
   return true;
}

/* Within a loop that runs between two uniform workgroup acquire-release
 * barriers on shared memory and contains nothing but ALU, constants, phis,
 * break/continue and plain scalar 32-bit shared loads, identical shared
 * loads of one block read the same value: no invocation of the workgroup
 * can store to shared memory between the two rendezvous. Keep the first of
 * each in place and use it for the others. Generic NIR on every chip. */
bool
agx_nir_opt_shared_phase_cse(nir_shader *nir)
{
   bool any = false;
   const nir_divergence_options div_opts =
      nir->options ? nir->options->divergence_analysis_options : 0;

   nir_foreach_function_impl(impl, nir) {
      if (impl->function->is_preamble ||
          !impl_has_shared_phase_candidate(impl)) {
         nir_no_progress(impl);
         continue;
      }

      if (!(impl->valid_metadata & nir_metadata_divergence))
         nir_divergence_analysis_impl(impl, div_opts);

      bool progress = false;
      nir_foreach_block(pre, impl) {
         nir_loop *loop = nir_block_get_following_loop(pre);
         if (!loop || !shared_phase_readonly(loop))
            continue;

         nir_foreach_block_in_cf_node(block, &loop->cf_node) {
            if (!block_has_two_shared_phase_loads(block))
               continue;

            struct set loads = {0};
            nir_instr_set_init(&loads, NULL);
            nir_foreach_instr_safe(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;

               /* Keep the first read in place. Do not mark it globally
                * reorderable or reuse it across a dynamic iteration. */
               if (nir_instr_set_add_or_rewrite(&loads, instr,
                                                shared_phase_load,
                                                NULL, NULL)) {
                  nir_instr_remove(instr);
                  progress = true;
               }
            }
            nir_instr_set_fini(&loads);
         }
      }
      any |= nir_progress(progress, impl, nir_metadata_control_flow);
   }

   return any;
}

static bool
is_readonly_suffix_barrier(const nir_instr *instr)
{
   if (!instr || instr->type != nir_instr_type_intrinsic)
      return false;

   const nir_intrinsic_instr *barrier = nir_instr_as_intrinsic(instr);
   if (barrier->intrinsic != nir_intrinsic_barrier)
      return false;

   const mesa_scope exec = nir_intrinsic_execution_scope(barrier);
   const mesa_scope mem = nir_intrinsic_memory_scope(barrier);
   const nir_variable_mode modes = nir_intrinsic_memory_modes(barrier);
   const nir_memory_semantics sem = nir_intrinsic_memory_semantics(barrier);
   return exec == SCOPE_WORKGROUP &&
          (mem == SCOPE_WORKGROUP || mem == SCOPE_DEVICE) &&
          (modes & nir_var_mem_shared) != 0 &&
          (sem & (NIR_MEMORY_ACQUIRE | NIR_MEMORY_RELEASE)) == NIR_MEMORY_ACQ_REL;
}

static bool
instr_may_write_shared(const nir_instr *instr)
{
   if (instr->type == nir_instr_type_call)
      return true;
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   const nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
   switch (in->intrinsic) {
   case nir_intrinsic_store_shared:
   case nir_intrinsic_shared_atomic:
   case nir_intrinsic_shared_atomic_swap:
   case nir_intrinsic_store_deref:
   case nir_intrinsic_deref_atomic:
   case nir_intrinsic_deref_atomic_swap:
      return true;
   case nir_intrinsic_load_shared:
      return (nir_intrinsic_access(in) & ACCESS_VOLATILE) != 0;
   default:
      return false;
   }
}

struct suffix_shared_load {
   nir_intrinsic_instr *load;
   unsigned base;
   unsigned bit_size;
   unsigned num_components;
   bool is_const;
   uint64_t const_off;
   nir_def *ssa_off;
};

static bool
suffix_plain_load_shared(const nir_instr *instr, unsigned max_comps)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;
   const nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
   if (in->intrinsic != nir_intrinsic_load_shared ||
       nir_intrinsic_access(in) != 0)
      return false;
   if (in->def.bit_size != 8 && in->def.bit_size != 16 && in->def.bit_size != 32)
      return false;
   return in->def.num_components >= 1 && in->def.num_components <= max_comps;
}

static void
collect_outer_loops_in_list(struct exec_list *cf_list,
                            struct util_dynarray *loops)
{
   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         util_dynarray_append(loops, loop);
      } else if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         collect_outer_loops_in_list(&nif->then_list, loops);
         collect_outer_loops_in_list(&nif->else_list, loops);
      }
   }
}

/* After a top-level convergent workgroup ACQ_REL shared-memory barrier that is
 * followed by zero shared stores/atomics/calls anywhere in the remainder of the
 * function, shared memory is immutable for the rest of the shader.
 *
 * 1. Reuse dominating plain scalar shared loads across the read-only suffix
 *    (at most 2 halves of live pressure per value).
 * 2. Hoist constant-address plain 32-bit shared loads from direct unconditional
 *    body blocks of outer loops into the loop preheader, capped at 16 live
 *    halves per loop to preserve workgroup occupancy (hoisting pure b2b1 mask
 *    unpacks alongside them so 3-component masks cost 3 halves instead of 6).
 */
bool
agx_nir_opt_shared_readonly_suffix(nir_shader *nir)
{
   if (!nir->info.shared_size)
      return false;

   bool any = false;
   nir_divergence_analysis(nir);

   nir_foreach_function_impl(impl, nir) {
      if (impl->function->is_preamble) {
         nir_no_progress(impl);
         continue;
      }

      nir_metadata_require(impl,
                           nir_metadata_dominance | nir_metadata_block_index);

      /* Find the last shared write/call block index in structured order. */
      int last_write_block = -1;
      nir_instr *last_write_instr = NULL;
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr_may_write_shared(instr)) {
               last_write_block = (int)block->index;
               last_write_instr = instr;
            }
         }
      }

      /* Find the earliest top-level convergent workgroup shared barrier strictly
       * after every shared write in the shader. */
      nir_block *bar_block = NULL;
      nir_instr *bar_instr = NULL;
      foreach_list_typed(nir_cf_node, node, node, &impl->body) {
         if (node->type != nir_cf_node_block)
            continue;
         nir_block *block = nir_cf_node_as_block(node);
         if (block->divergent || (int)block->index < last_write_block)
            continue;

         bool past_write = (int)block->index > last_write_block;
         nir_foreach_instr(instr, block) {
            if (!past_write) {
               if (instr == last_write_instr)
                  past_write = true;
               continue;
            }
            if (is_readonly_suffix_barrier(instr)) {
               bar_block = block;
               bar_instr = instr;
               break;
            }
         }
         if (bar_block)
            break;
      }

      if (!bar_block) {
         nir_no_progress(impl);
         continue;
      }

      bool progress = false;

      /* Phase A: Dominator CSE for plain scalar shared loads in the suffix. */
      struct util_dynarray kept = UTIL_DYNARRAY_INIT;
      nir_foreach_block(block, impl) {
         if (block->index < bar_block->index ||
             !nir_block_dominates(bar_block, block))
            continue;

         bool past_bar = (block != bar_block);
         nir_foreach_instr_safe(instr, block) {
            if (!past_bar) {
               if (instr == bar_instr)
                  past_bar = true;
               continue;
            }
            if (!suffix_plain_load_shared(instr, 1))
               continue;

            nir_intrinsic_instr *ld = nir_instr_as_intrinsic(instr);
            const unsigned base = nir_intrinsic_base(ld);
            const unsigned bs = ld->def.bit_size;
            const bool is_const = nir_src_is_const(ld->src[0]);
            const uint64_t const_off =
               is_const ? nir_src_as_uint(ld->src[0]) : 0;
            nir_def *ssa_off = ld->src[0].ssa;

            nir_intrinsic_instr *match = NULL;
            util_dynarray_foreach(&kept, struct suffix_shared_load, prev) {
               if (prev->base != base || prev->bit_size != bs ||
                   prev->is_const != is_const)
                  continue;
               if (is_const ? (prev->const_off != const_off)
                            : (prev->ssa_off != ssa_off))
                  continue;
               if (nir_block_dominates(prev->load->instr.block, block)) {
                  match = prev->load;
                  break;
               }
            }

            if (match) {
               nir_def_replace(&ld->def, &match->def);
               progress = true;
            } else {
               struct suffix_shared_load entry = {
                  .load = ld,
                  .base = base,
                  .bit_size = bs,
                  .num_components = 1,
                  .is_const = is_const,
                  .const_off = const_off,
                  .ssa_off = ssa_off,
               };
               util_dynarray_append(&kept, entry);
            }
         }
      }
      util_dynarray_fini(&kept);

      /* Phase B: Hoist constant-offset plain 32-bit shared loads from direct
       * unconditional body blocks of outer loops in the read-only suffix. */
      struct util_dynarray loops = UTIL_DYNARRAY_INIT;
      collect_outer_loops_in_list(&impl->body, &loops);

      util_dynarray_foreach(&loops, nir_loop *, loop_ptr) {
         nir_loop *loop = *loop_ptr;
         nir_block *pre = nir_loop_predecessor_block(loop);
         if (!pre || pre->index < bar_block->index ||
             !nir_block_dominates(bar_block, pre))
            continue;

         unsigned hoisted_halves = 0;
         const unsigned max_hoist_halves = 16u;
         struct hoist_item {
            nir_intrinsic_instr *ld;
            uint64_t off_val;
            bool all_b2b1;
         };
         struct util_dynarray to_hoist = UTIL_DYNARRAY_INIT;

         foreach_list_typed(nir_cf_node, child, node, &loop->body) {
            if (child->type != nir_cf_node_block)
               continue;
            nir_block *blk = nir_cf_node_as_block(child);
            nir_foreach_instr(instr, blk) {
               if (!suffix_plain_load_shared(instr, 4))
                  continue;

               nir_intrinsic_instr *ld = nir_instr_as_intrinsic(instr);
               if (ld->def.bit_size != 32 || !nir_src_is_const(ld->src[0]))
                  continue;

               const uint64_t off_val = nir_src_as_uint(ld->src[0]);
               const uint64_t byte_off =
                  (uint64_t)nir_intrinsic_base(ld) + off_val * 4u;
               if (byte_off + (uint64_t)ld->def.num_components * 4u >
                   nir->info.shared_size)
                  continue;

               bool all_b2b1 = !list_is_empty(&ld->def.uses);
               unsigned b2b1_count = 0;
               nir_foreach_use_including_if(src, &ld->def) {
                  if (nir_src_is_if(src)) {
                     all_b2b1 = false;
                     break;
                  }
                  nir_instr *u = nir_src_use_instr(src);
                  if (u->type != nir_instr_type_alu ||
                      nir_instr_as_alu(u)->op != nir_op_b2b1 ||
                      nir_instr_as_alu(u)->def.num_components != 1 ||
                      u->block != blk) {
                     all_b2b1 = false;
                     break;
                  }
                  b2b1_count++;
               }

               const unsigned cost_halves =
                  all_b2b1 ? b2b1_count : (ld->def.num_components * 2u);
               if (hoisted_halves + cost_halves > max_hoist_halves)
                  continue;

               struct hoist_item item = {
                  .ld = ld,
                  .off_val = off_val,
                  .all_b2b1 = all_b2b1,
               };
               util_dynarray_append(&to_hoist, item);
               hoisted_halves += cost_halves;
            }
         }

         util_dynarray_foreach(&to_hoist, struct hoist_item, item) {
            nir_intrinsic_instr *ld = item->ld;
            nir_builder b = nir_builder_at(nir_after_block_before_jump(pre));
            nir_def *c =
               nir_imm_intN_t(&b, item->off_val, ld->src[0].ssa->bit_size);
            nir_src_rewrite(&ld->src[0], c);
            nir_instr_move(nir_after_block_before_jump(pre), &ld->instr);

            if (item->all_b2b1) {
               struct util_dynarray b2b1_instrs = UTIL_DYNARRAY_INIT;
               nir_foreach_use(src, &ld->def) {
                  nir_instr *u = nir_src_use_instr(src);
                  util_dynarray_append(&b2b1_instrs, u);
               }
               util_dynarray_foreach(&b2b1_instrs, nir_instr *, uptr) {
                  nir_instr_move(nir_after_instr(&ld->instr), *uptr);
               }
               util_dynarray_fini(&b2b1_instrs);
            }
            progress = true;
         }
         util_dynarray_fini(&to_hoist);
      }
      util_dynarray_fini(&loops);

      any |= nir_progress(progress, impl, nir_metadata_control_flow);
   }

   return any;
}
