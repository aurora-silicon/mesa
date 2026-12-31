/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 */

#include "agx_nir.h"
#include "agx_nir_workgroup_eval.h"
#include "compiler/nir/nir_builder.h"
#include "util/u_dynarray.h"
#include "util/u_math.h"

/* Shaders written for waves wider than the subgroup need to know which
 * subgroups make up a wide wave. APIs do not promise that subgroup_id and
 * local_invocation_index agree, so portable code has the subgroups number
 * themselves, with a shared counter:
 *
 *    shared uint counter;
 *
 *    if (gl_LocalInvocationIndex == 0)
 *       counter = 0;
 *    barrier();
 *    uint base;
 *    if (subgroupElect())
 *       base = atomicAdd(counter, gl_SubgroupSize);
 *    base = subgroupBroadcastFirst(base);
 *
 * With exactly one subgroup the old value is always zero. For multiple
 * subgroups, the ticket order can be constrained by causally related accesses
 * to other memory, even when nothing else touches the counter. Never replace
 * that dynamic order with subgroup_id.
 *
 * For the single subgroup use:
 *
 *    uint base = gl_SubgroupID * gl_SubgroupSize;
 *
 * This is worth more than the atomic. Everything the shader derives from the
 * wide lane index has known bounds, and its bits above the subgroup size are
 * uniform, without a broadcast hiding either. The counter goes away too, and
 * the barrier with it if the counter was all it ordered.
 *
 * Nothing else may touch the counter. The other accesses to shared memory are
 * often addressed with the wide lane index itself, so bound them with the new
 * value in place. That is no circular argument: up to the first access that
 * hits the counter all the bases are right, and with those no access does.
 */

struct wave_id {
   struct agx_workgroup_eval *eval;

   /* Address of the counter */
   uint32_t counter;

   nir_intrinsic_instr *init, *barrier, *atomic;

   /* Merges the result of an atomic in an if, or NULL */
   nir_phi_instr *phi;

   /* nir_intrinsic_instr *, the broadcasts of the result */
   struct util_dynarray reads;
};

#define COUNTER_BYTES 4

/* Whether a block is a branch of a top-level if, and which. */
static nir_if *
get_top_level_if(nir_block *block, bool *is_then)
{
   nir_cf_node *parent = block->cf_node.parent;
   if (parent->type != nir_cf_node_if ||
       parent->parent->type != nir_cf_node_function)
      return NULL;

   nir_if *nif = nir_cf_node_as_if(parent);
   *is_then = false;
   foreach_list_typed(nir_cf_node, node, node, &nif->then_list)
      *is_then |= node == &block->cf_node;
   return nif;
}

/* Which invocations execute a block, at most one if deep. NULL for all. */
static bool
get_execution(struct agx_workgroup_eval *eval, nir_block *block,
              const uint32_t **cond, bool *is_then)
{
   *cond = NULL;
   *is_then = true;
   if (agx_block_is_top_level(block))
      return true;

   nir_if *nif = get_top_level_if(block, is_then);
   if (!nif)
      return false;

   *cond =
      agx_workgroup_eval_scalar(eval, nir_get_scalar(nif->condition.ssa, 0));
   return *cond != NULL;
}

static bool
is_executed(const uint32_t *cond, bool is_then, unsigned invocation)
{
   return !cond || (cond[invocation] != 0) == is_then;
}

/* Every use of the result has to take it from the lane that did the atomic. */
static bool
match_reads(struct wave_id *w, nir_def *result, const uint8_t *elected)
{
   const unsigned invocations = agx_workgroup_eval_invocations(w->eval);

   nir_foreach_use_including_if(src, result) {
      if (nir_src_is_if(src))
         return false;

      nir_instr *use = nir_src_use_instr(src);
      if (use->type == nir_instr_type_phi) {
         /* Only the merge of the if around the atomic */
         nir_block *block = w->atomic->instr.block;
         if (w->phi || result != &w->atomic->def ||
             agx_block_is_top_level(block))
            return false;

         nir_cf_node *nif = block->cf_node.parent;
         if (use->block != nir_cf_node_as_block(nir_cf_node_next(nif)))
            return false;

         w->phi = nir_instr_as_phi(use);
         if (!match_reads(w, &w->phi->def, elected))
            return false;
         continue;
      }

      if (use->type != nir_instr_type_intrinsic)
         return false;

      nir_intrinsic_instr *read = nir_instr_as_intrinsic(use);
      if (src != &read->src[0])
         return false;

      const uint32_t *lanes = NULL;
      if (read->intrinsic == nir_intrinsic_read_invocation) {
         lanes = agx_workgroup_eval_scalar(
            w->eval, nir_get_scalar(read->src[1].ssa, 0));
         if (!lanes)
            return false;
      } else if (read->intrinsic != nir_intrinsic_read_first_invocation ||
                 !agx_block_is_top_level(use->block)) {
         return false;
      }

      for (unsigned i = 0; i < invocations; ++i) {
         if (elected[i / AGX_WG_LANES] != (lanes ? lanes[i] : 0))
            return false;
      }

      util_dynarray_append(&w->reads, read);
   }

   return true;
}

static bool
is_counter_atomic(const nir_intrinsic_instr *intr)
{
   return intr->intrinsic == nir_intrinsic_shared_atomic &&
          nir_intrinsic_atomic_op(intr) == nir_atomic_op_iadd &&
          intr->def.bit_size == 32 && nir_src_is_const(intr->src[0]) &&
          !(nir_intrinsic_access(intr) & ACCESS_VOLATILE);
}

/* Look for one lane of each subgroup adding the subgroup size. */
static bool
match_atomic(struct wave_id *w, const nir_shader *shader,
             nir_intrinsic_instr *intr)
{
   uint32_t end;
   if (nir_def_is_unused(&intr->def) ||
       !agx_workgroup_eval_shared_range(w->eval, intr, &w->counter, &end) ||
       w->counter % COUNTER_BYTES || end > shader->info.shared_size)
      return false;

   const uint32_t *cond, *data;
   bool is_then;
   if (!get_execution(w->eval, intr->instr.block, &cond, &is_then))
      return false;

   data = agx_workgroup_eval_scalar(w->eval,
                                    nir_get_scalar(intr->src[1].ssa, 0));
   if (!data)
      return false;

   /* The lane that does it, for each subgroup */
   const unsigned invocations = agx_workgroup_eval_invocations(w->eval);
   uint8_t *elected =
      ralloc_array(w->eval, uint8_t, invocations / AGX_WG_LANES);

   for (unsigned first = 0; first < invocations; first += AGX_WG_LANES) {
      unsigned adders = 0;
      for (unsigned lane = 0; lane < AGX_WG_LANES; ++lane) {
         if (!is_executed(cond, is_then, first + lane) || !data[first + lane])
            continue;
         if (data[first + lane] != AGX_WG_LANES)
            return false;

         elected[first / AGX_WG_LANES] = lane;
         adders++;
      }

      if (adders != 1)
         return false;
   }

   w->atomic = intr;
   return match_reads(w, &intr->def, elected);
}

/* Look for the counter being zeroed ahead of the atomic, with a barrier
 * between them.
 */
static bool
match_init(struct wave_id *w, nir_function_impl *impl)
{
   const unsigned invocations = agx_workgroup_eval_invocations(w->eval);

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr == &w->atomic->instr)
            return w->barrier != NULL;
         if (instr->type != nir_instr_type_intrinsic)
            continue;

         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (w->init) {
            if (!w->barrier && agx_block_is_top_level(block) &&
                agx_is_shared_workgroup_barrier(intr))
               w->barrier = intr;
            continue;
         }

         if (intr->intrinsic != nir_intrinsic_store_shared ||
             !nir_src_is_const(intr->src[1]) ||
             nir_src_as_uint(intr->src[1]) + nir_intrinsic_base(intr) !=
                w->counter ||
             agx_shared_access_bytes(intr) != COUNTER_BYTES)
            continue;

         if (nir_src_num_components(intr->src[0]) != 1 ||
             !nir_src_is_const(intr->src[0]) || nir_src_as_uint(intr->src[0]) ||
             (nir_intrinsic_access(intr) & ACCESS_VOLATILE))
            return false;

         /* Exactly one invocation must initialize the non-atomic word. */
         const uint32_t *cond;
         bool is_then;
         unsigned executed = 0;
         if (!get_execution(w->eval, block, &cond, &is_then))
            return false;
         for (unsigned i = 0; i < invocations; ++i)
            executed += is_executed(cond, is_then, i);
         if (executed != 1)
            return false;

         w->init = intr;
      }
   }

   return false;
}

/* The barrier is not needed any more if there is nothing left ahead of it that
 * other invocations could observe, or that could observe them.
 */
static bool
barrier_only_orders_init(const struct wave_id *w, nir_function_impl *impl)
{
   if (nir_intrinsic_memory_modes(w->barrier) != nir_var_mem_shared)
      return false;

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr == &w->barrier->instr)
            return true;
         if (instr == &w->init->instr)
            continue;
         if (instr->type == nir_instr_type_tex)
            return false;
         if (instr->type != nir_instr_type_intrinsic)
            continue;

         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         switch (intr->intrinsic) {
         case nir_intrinsic_barrier:
         case nir_intrinsic_load_active_subgroup_invocation_agx:
         case nir_intrinsic_load_active_subgroup_count_agx:
            break;
         default:
            if (!nir_intrinsic_can_reorder(intr) &&
                !nir_intrinsic_has_semantic(intr, NIR_INTRINSIC_SUBGROUP))
               return false;
            break;
         }
      }
   }

   UNREACHABLE("the barrier is in the shader");
}

/* Check that nothing else hits the counter, and find the end of the shared
 * memory that is still used.
 */
static bool
counter_is_private(const struct wave_id *w, nir_shader *shader,
                   uint32_t *used_size)
{
   struct agx_workgroup_eval *eval = agx_workgroup_eval_create(shader);
   bool is_private = true;
   *used_size = 0;

   nir_foreach_block(block, nir_shader_get_entrypoint(shader)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;

         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (!agx_is_shared_access(intr) || intr == w->init ||
             intr == w->atomic)
            continue;

         uint32_t start, end;
         is_private =
            agx_workgroup_eval_shared_range(eval, intr, &start, &end) &&
            (end <= w->counter || start >= w->counter + COUNTER_BYTES);
         if (!is_private)
            goto out;

         *used_size = MAX2(*used_size, end);
      }
   }

out:
   agx_workgroup_eval_destroy(eval);
   return is_private;
}

static bool
opt_wave_id(const struct wave_id *w, nir_shader *shader,
            nir_function_impl *impl)
{
   const unsigned num_reads =
      util_dynarray_num_elements(&w->reads, nir_intrinsic_instr *);
   nir_intrinsic_instr **reads = util_dynarray_begin(&w->reads);
   nir_def **bases = ralloc_array(w->eval, nir_def *, num_reads);

   /* Use the new base, and take that back if it does not work out. Each read
    * gets a shift of its own to tell their uses apart.
    */
   nir_builder b = nir_builder_at(nir_before_impl(impl));
   nir_def *id = nir_load_subgroup_id(&b);
   nir_def *shift = nir_imm_int(&b, util_logbase2(AGX_WG_LANES));
   for (unsigned i = 0; i < num_reads; ++i) {
      b.cursor = nir_before_instr(&reads[i]->instr);
      bases[i] = nir_ishl(&b, id, shift);
      nir_def_rewrite_uses(&reads[i]->def, bases[i]);
   }

   uint32_t used_size;
   if (!counter_is_private(w, shader, &used_size)) {
      for (unsigned i = 0; i < num_reads; ++i) {
         nir_def_rewrite_uses(bases[i], &reads[i]->def);
         nir_instr_remove(nir_def_instr(bases[i]));
      }
      nir_instr_remove(nir_def_instr(shift));
      nir_instr_remove(nir_def_instr(id));
      return false;
   }

   for (unsigned i = 0; i < num_reads; ++i)
      nir_instr_remove(&reads[i]->instr);
   if (w->phi)
      nir_instr_remove(&w->phi->instr);
   if (barrier_only_orders_init(w, impl))
      nir_instr_remove(&w->barrier->instr);
   nir_instr_remove(&w->atomic->instr);
   nir_instr_remove(&w->init->instr);

   shader->info.shared_size =
      MIN2(shader->info.shared_size, ALIGN_POT(used_size, 16));
   BITSET_SET(shader->info.system_values_read, SYSTEM_VALUE_SUBGROUP_ID);
   return true;
}

bool
agx_nir_opt_wave_id_prologue(nir_shader *shader)
{
   if (shader->info.stage != MESA_SHADER_COMPUTE ||
       shader->info.shared_size < COUNTER_BYTES)
      return false;

   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   struct wave_id w = {0};
   bool progress = false;

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;

         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (!is_counter_atomic(intr))
            continue;

         /* Few shaders get here, so do the rest of the setup only now. */
         if (!w.eval) {
            w.eval = agx_workgroup_eval_create(shader);
            if (!w.eval)
               return false;

            /* Do not invent a multi-subgroup ticket ordering. */
            if (agx_workgroup_eval_invocations(w.eval) != AGX_WG_LANES)
               goto out;

            util_dynarray_init(&w.reads, w.eval);
         }

         w.init = w.barrier = NULL;
         w.phi = NULL;
         util_dynarray_clear(&w.reads);

         if (match_atomic(&w, shader, intr) && match_init(&w, impl) &&
             opt_wave_id(&w, shader, impl)) {
            /* One is all it takes to tell wide waves apart. */
            progress = true;
            goto out;
         }
      }
   }

out:
   agx_workgroup_eval_destroy(w.eval);
   return nir_progress(progress, impl, nir_metadata_control_flow);
}
