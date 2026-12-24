/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Vertex shaders of engines that batch by instancing fetch the constants of an
 * object, first of all its transform, with the instance ID. Every vertex then
 * loads the same few vectors again, although many such draws have a single
 * instance. With the instance ID known to be zero, those loads and what is
 * computed from them are uniform, so the constant program can do them once for
 * the draw.
 */

#include "hk_nir_vs_single_instance.h"

#include "compiler/nir/nir_builder.h"
#include "util/bitset.h"
#include "util/u_dynarray.h"

/* What a value can differ between within a draw. */
enum hk_vs_rate {
   HK_VS_RATE_DRAW = 0,
   HK_VS_RATE_INSTANCE,
   HK_VS_RATE_VERTEX,
};

struct hk_vs_rates {
   /* enum hk_vs_rate of each nir_def::index */
   uint8_t *rate;
   /* Highest rate among the sources visited */
   uint8_t max;
};

static bool
hk_vs_rate_src(nir_src *src, void *data)
{
   struct hk_vs_rates *rates = data;
   rates->max = MAX2(rates->max, rates->rate[src->ssa->index]);
   return true;
}

static bool
hk_vs_rate_def(nir_def *def, void *data)
{
   struct hk_vs_rates *rates = data;
   rates->rate[def->index] = rates->max;
   return true;
}

/* Compute the rate of every value. Returns whether a load is per instance. */
static bool
hk_vs_gather_rates(nir_function_impl *impl, struct hk_vs_rates *rates)
{
   bool instance_load = false;

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         rates->max = HK_VS_RATE_DRAW;

         switch (instr->type) {
         case nir_instr_type_load_const:
         case nir_instr_type_undef:
            break;
         case nir_instr_type_alu:
         case nir_instr_type_deref:
            nir_foreach_src(instr, hk_vs_rate_src, rates);
            break;
         case nir_instr_type_tex:
            nir_foreach_src(instr, hk_vs_rate_src, rates);
            instance_load |= rates->max == HK_VS_RATE_INSTANCE;
            break;
         case nir_instr_type_intrinsic: {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            switch (intr->intrinsic) {
            case nir_intrinsic_load_instance_id:
               rates->max = HK_VS_RATE_INSTANCE;
               break;
            case nir_intrinsic_load_vertex_id:
            case nir_intrinsic_load_vertex_id_zero_base:
            case nir_intrinsic_load_primitive_id:
            case nir_intrinsic_load_input:
            case nir_intrinsic_load_exported_agx:
               rates->max = HK_VS_RATE_VERTEX;
               break;
            default:
               /* The constant program can only take what may be reordered. */
               if (nir_intrinsic_can_reorder(intr)) {
                  nir_foreach_src(instr, hk_vs_rate_src, rates);
                  instance_load |= rates->max == HK_VS_RATE_INSTANCE;
               } else {
                  rates->max = HK_VS_RATE_VERTEX;
               }
               break;
            }
            break;
         }
         default:
            /* Phis see values this walk has not reached yet. */
            rates->max = HK_VS_RATE_VERTEX;
            break;
         }

         nir_foreach_def(instr, hk_vs_rate_def, rates);
      }
   }

   return instance_load;
}

struct hk_vs_slice {
   BITSET_WORD *seen;
   struct util_dynarray todo;
};

static bool
hk_vs_slice_src(nir_src *src, void *data)
{
   struct hk_vs_slice *slice = data;
   if (!BITSET_TEST(slice->seen, src->ssa->index)) {
      BITSET_SET(slice->seen, src->ssa->index);
      util_dynarray_append(&slice->todo, src->ssa);
   }
   return true;
}

static void
hk_vs_slice_control(struct hk_vs_slice *slice, nir_block *block)
{
   for (nir_cf_node *node = block->cf_node.parent; node; node = node->parent) {
      if (node->type == nir_cf_node_if)
         hk_vs_slice_src(&nir_cf_node_as_if(node)->condition, slice);
   }
}

/* Whether the hardware may round this sum differently with the instance known:
 * a per-instance product that is contracted into a per-vertex sum rounds once,
 * but twice if the constant program computes the product. */
static bool
hk_vs_sum_splits(nir_alu_instr *alu, const struct hk_vs_rates *rates)
{
   if (nir_alu_instr_no_contract(alu) ||
       rates->rate[alu->def.index] != HK_VS_RATE_VERTEX)
      return false;

   for (unsigned c = 0; c < alu->def.num_components; ++c) {
      for (unsigned i = 0; i < 2; ++i) {
         nir_scalar s = nir_scalar_chase_alu_src(nir_get_scalar(&alu->def, c), i);
         while (nir_scalar_is_alu(s) && (nir_scalar_alu_op(s) == nir_op_fneg ||
                                         nir_scalar_alu_op(s) == nir_op_fabs))
            s = nir_scalar_chase_alu_src(s, 0);

         if (nir_scalar_is_alu(s) && nir_scalar_alu_op(s) == nir_op_fmul &&
             rates->rate[s.def->index] == HK_VS_RATE_INSTANCE)
            return true;
      }
   }

   return false;
}

static bool
hk_vs_alu_keeps_value(nir_alu_instr *alu, const struct hk_vs_rates *rates,
                      bool keeps_order)
{
   if (nir_alu_instr_is_exact(alu))
      return true;

   switch (alu->op) {
   case nir_op_fadd:
   case nir_op_fsub:
      return keeps_order && !hk_vs_sum_splits(alu, rates);
   case nir_op_fdot2:
   case nir_op_fdot3:
   case nir_op_fdot4:
      /* Lowered to sums before this runs, so not worth looking into. */
      return false;
   case nir_op_fmul:
   case nir_op_ffma:
      return keeps_order;
   default:
      return true;
   }
}

/* Whether position is computed the same with the instance known. */
static bool
hk_vs_position_keeps_value(nir_function_impl *impl,
                           const struct hk_vs_rates *rates, bool keeps_order)
{
   struct hk_vs_slice slice = {
      .seen = calloc(BITSET_WORDS(MAX2(impl->ssa_alloc, 1)),
                     sizeof(BITSET_WORD)),
   };
   if (!slice.seen)
      return false;
   util_dynarray_init(&slice.todo, NULL);

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;

         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_store_output &&
             nir_intrinsic_io_semantics(intr).location == VARYING_SLOT_POS) {
            nir_foreach_src(instr, hk_vs_slice_src, &slice);
            hk_vs_slice_control(&slice, block);
         }
      }
   }

   bool keeps = true;
   while (keeps && util_dynarray_num_elements(&slice.todo, nir_def *)) {
      nir_instr *instr =
         nir_def_instr(util_dynarray_pop(&slice.todo, nir_def *));

      if (instr->type == nir_instr_type_alu) {
         keeps = hk_vs_alu_keeps_value(nir_instr_as_alu(instr), rates,
                                       keeps_order);
      } else if (instr->type == nir_instr_type_phi) {
         nir_foreach_phi_src(src, nir_instr_as_phi(instr))
            hk_vs_slice_control(&slice, src->pred);
      }

      hk_vs_slice_control(&slice, instr->block);
      nir_foreach_src(instr, hk_vs_slice_src, &slice);
   }

   util_dynarray_fini(&slice.todo);
   free(slice.seen);
   return keeps;
}

bool
hk_nir_vs_wants_single_instance(nir_shader *vs, bool keeps_position_order)
{
   assert(vs->info.stage == MESA_SHADER_VERTEX);

   nir_function_impl *impl = nir_shader_get_entrypoint(vs);
   struct hk_vs_rates rates = {
      .rate = calloc(MAX2(impl->ssa_alloc, 1), sizeof(*rates.rate)),
   };
   if (!rates.rate)
      return false;

   const bool wants =
      hk_vs_gather_rates(impl, &rates) &&
      hk_vs_position_keeps_value(impl, &rates, keeps_position_order);
   free(rates.rate);
   return wants;
}

static bool
hk_fold_instance_id(nir_builder *b, nir_intrinsic_instr *intr,
                    UNUSED void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_instance_id)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def_replace(&intr->def, nir_imm_intN_t(b, 0, intr->def.bit_size));
   return true;
}

bool
hk_nir_vs_fold_single_instance(nir_shader *vs)
{
   assert(vs->info.stage == MESA_SHADER_VERTEX);

   bool folded = false;
   NIR_PASS(folded, vs, nir_shader_intrinsics_pass, hk_fold_instance_id,
            nir_metadata_control_flow, NULL);
   if (!folded)
      return false;

   bool progress;
   do {
      progress = false;
      NIR_PASS(progress, vs, nir_opt_copy_prop);
      NIR_PASS(progress, vs, nir_opt_constant_folding);
      NIR_PASS(progress, vs, nir_opt_algebraic);
      NIR_PASS(progress, vs, nir_opt_cse);
      NIR_PASS(progress, vs, nir_opt_dce);
   } while (progress);

   BITSET_CLEAR(vs->info.system_values_read, SYSTEM_VALUE_INSTANCE_ID);
   return true;
}
