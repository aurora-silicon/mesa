/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Fold redundant bcsel instructions whose condition is already known at all
 * uses, either from an enclosing nir_if branch or because every intra-block
 * use flows exclusively into the corresponding arm of an outer bcsel on the
 * same (or implying) condition.
 *
 * Predicated / if-converted shaders frequently emit chains of selects such as
 *   s1 = bcsel(c, old_a, new_a)
 *   s2 = bcsel(c, old_b, alu(..., s1))
 * where s1 is only ever observed when c is false. Eliminating s1 (or
 * bypassing a surviving bcsel arm when the proven arm is zero-pressure)
 * removes dead select chains, enables subsequent constant folding and DCE,
 * and lowers register pressure and scratch spilling without duplicating live
 * ranges of surviving selects.
 */

#include "agx_nir.h"
#include "compiler/nir/nir.h"

#define AGX_BCSEL_GUARD_MAX 64

/* Each fact packs (cond->index << 1) | (uint32_t)val. */
struct agx_bcsel_guard_set {
   uint32_t facts[AGX_BCSEL_GUARD_MAX];
   uint8_t count;
};

static inline bool
agx_bcsel_guard_lookup_raw(const struct agx_bcsel_guard_set *set,
                           const nir_def *cond, bool *val)
{
   const uint32_t idx = cond->index;
   for (unsigned i = 0; i < set->count; ++i) {
      if ((set->facts[i] >> 1) == idx) {
         *val = (set->facts[i] & 1u) != 0;
         return true;
      }
   }
   return false;
}

static inline bool
agx_bcsel_guard_lookup(const struct agx_bcsel_guard_set *set,
                       const nir_def *cond, bool *val)
{
   if (agx_bcsel_guard_lookup_raw(set, cond, val))
      return true;

   nir_instr *ci = nir_def_instr((nir_def *)cond);
   if (ci->type == nir_instr_type_alu &&
       nir_instr_as_alu(ci)->op == nir_op_inot) {
      const nir_def *inner = nir_instr_as_alu(ci)->src[0].src.ssa;
      if (inner->bit_size == 1 && inner->num_components == 1 &&
          agx_bcsel_guard_lookup_raw(set, inner, val)) {
         *val = !*val;
         return true;
      }
   }
   return false;
}

static void
agx_bcsel_guard_add(struct agx_bcsel_guard_set *set, const nir_def *cond,
                    bool val, unsigned depth)
{
   if (!cond || cond->bit_size != 1 || cond->num_components != 1)
      return;

   const uint32_t idx = cond->index;
   for (unsigned i = 0; i < set->count; ++i) {
      if ((set->facts[i] >> 1) == idx)
         return;
   }

   if (set->count < AGX_BCSEL_GUARD_MAX)
      set->facts[set->count++] = (idx << 1) | (uint32_t)val;

   nir_instr *def_instr = nir_def_instr((nir_def *)cond);
   if (depth >= 4 || def_instr->type != nir_instr_type_alu)
      return;

   const nir_alu_instr *alu = nir_instr_as_alu(def_instr);
   switch (alu->op) {
   case nir_op_inot:
      if (alu->src[0].src.ssa->bit_size == 1 &&
          alu->src[0].src.ssa->num_components == 1) {
         agx_bcsel_guard_add(set, alu->src[0].src.ssa, !val, depth + 1);
      }
      break;
   case nir_op_iand:
      if (val) {
         if (alu->src[0].src.ssa->bit_size == 1 &&
             alu->src[0].src.ssa->num_components == 1)
            agx_bcsel_guard_add(set, alu->src[0].src.ssa, true, depth + 1);
         if (alu->src[1].src.ssa->bit_size == 1 &&
             alu->src[1].src.ssa->num_components == 1)
            agx_bcsel_guard_add(set, alu->src[1].src.ssa, true, depth + 1);
      }
      break;
   case nir_op_ior:
      if (!val) {
         if (alu->src[0].src.ssa->bit_size == 1 &&
             alu->src[0].src.ssa->num_components == 1)
            agx_bcsel_guard_add(set, alu->src[0].src.ssa, false, depth + 1);
         if (alu->src[1].src.ssa->bit_size == 1 &&
             alu->src[1].src.ssa->num_components == 1)
            agx_bcsel_guard_add(set, alu->src[1].src.ssa, false, depth + 1);
      }
      break;
   case nir_op_bcsel: {
      if (alu->src[0].src.ssa->bit_size != 1 ||
          alu->src[0].src.ssa->num_components != 1)
         break;
      const nir_def *c = alu->src[0].src.ssa;
      bool s1_const = nir_src_is_const(alu->src[1].src);
      bool s2_const = nir_src_is_const(alu->src[2].src);
      bool s1_sc = alu->src[1].src.ssa->bit_size == 1 &&
                   alu->src[1].src.ssa->num_components == 1;
      bool s2_sc = alu->src[2].src.ssa->bit_size == 1 &&
                   alu->src[2].src.ssa->num_components == 1;
      if (val) {
         if (s2_const &&
             !nir_src_comp_as_bool(alu->src[2].src, alu->src[2].swizzle[0])) {
            agx_bcsel_guard_add(set, c, true, depth + 1);
            if (s1_sc)
               agx_bcsel_guard_add(set, alu->src[1].src.ssa, true, depth + 1);
         } else if (s1_const &&
                    !nir_src_comp_as_bool(alu->src[1].src,
                                          alu->src[1].swizzle[0])) {
            agx_bcsel_guard_add(set, c, false, depth + 1);
            if (s2_sc)
               agx_bcsel_guard_add(set, alu->src[2].src.ssa, true, depth + 1);
         }
      } else {
         if (s1_const &&
             nir_src_comp_as_bool(alu->src[1].src, alu->src[1].swizzle[0])) {
            agx_bcsel_guard_add(set, c, false, depth + 1);
            if (s2_sc)
               agx_bcsel_guard_add(set, alu->src[2].src.ssa, false, depth + 1);
         } else if (s2_const &&
                    nir_src_comp_as_bool(alu->src[2].src,
                                         alu->src[2].swizzle[0])) {
            agx_bcsel_guard_add(set, c, true, depth + 1);
            if (s1_sc)
               agx_bcsel_guard_add(set, alu->src[1].src.ssa, false, depth + 1);
         }
      }
      break;
   }
   default:
      break;
   }
}

static inline void
agx_bcsel_guard_intersect(struct agx_bcsel_guard_set *dst,
                          const struct agx_bcsel_guard_set *src)
{
   unsigned out = 0;
   for (unsigned i = 0; i < dst->count; ++i) {
      const uint32_t f = dst->facts[i];
      for (unsigned j = 0; j < src->count; ++j) {
         if (src->facts[j] == f) {
            dst->facts[out++] = f;
            break;
         }
      }
   }
   dst->count = out;
}

static inline bool
agx_alu_pure_for_bcsel_guard(const nir_alu_instr *alu)
{
   switch (alu->op) {
   case nir_op_idiv:
   case nir_op_udiv:
   case nir_op_imod:
   case nir_op_umod:
   case nir_op_irem:
      return false;
   default:
      return true;
   }
}

static inline bool
agx_def_is_zero_pressure(const nir_def *d)
{
   const nir_instr *i = nir_def_instr((nir_def *)d);
   if (i->type == nir_instr_type_load_const || i->type == nir_instr_type_undef)
      return true;
   if (i->type == nir_instr_type_intrinsic &&
       nir_instr_as_intrinsic(i)->intrinsic == nir_intrinsic_load_preamble)
      return true;
   return false;
}

static void
agx_collect_cf_guards(nir_block *block, struct agx_bcsel_guard_set *out)
{
   out->count = 0;
   nir_cf_node *node = &block->cf_node;
   while (node->parent && node->parent->type != nir_cf_node_function) {
      if (node->parent->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node->parent);
         nir_cf_node *first = node;
         while (!nir_cf_node_is_first(first))
            first = nir_cf_node_prev(first);
         bool in_then = (&first->node == exec_list_get_head(&nif->then_list));
         agx_bcsel_guard_add(out, nif->condition.ssa, in_then, 0);
      }
      node = node->parent;
   }
}

bool
agx_nir_opt_bcsel_guard(nir_shader *nir)
{
   bool progress = false;

   nir_foreach_function_impl(impl, nir) {
      bool impl_progress = false;
      nir_index_ssa_defs(impl);
      if (impl->ssa_alloc >= (1u << 31)) {
         nir_no_progress(impl);
         continue;
      }

      struct agx_bcsel_guard_set *guards =
         calloc(impl->ssa_alloc, sizeof(*guards));

      nir_foreach_block(block, impl) {
         struct agx_bcsel_guard_set cf_guards;
         agx_collect_cf_guards(block, &cf_guards);

         /* Pass 1 (reverse): compute the exact guard set holding across all
          * uses of each intra-block pure ALU definition so Pass 2 knows which
          * bcsels are completely eliminated vs. surviving. */
         nir_foreach_instr_reverse(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;

            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (!agx_alu_pure_for_bcsel_guard(alu))
               continue;

            struct agx_bcsel_guard_set g;
            bool first_use = true;
            bool escaped = false;
            nir_foreach_use_including_if(use_src, &alu->def) {
               if (nir_src_is_if(use_src)) {
                  escaped = true;
                  break;
               }
               nir_instr *use_instr = nir_src_use_instr(use_src);
               if (use_instr->block != block ||
                   use_instr->type != nir_instr_type_alu) {
                  escaped = true;
                  break;
               }
               nir_alu_instr *use_alu = nir_instr_as_alu(use_instr);
               if (!agx_alu_pure_for_bcsel_guard(use_alu)) {
                  escaped = true;
                  break;
               }
               struct agx_bcsel_guard_set eg = guards[use_alu->def.index];
               if (use_alu->op == nir_op_bcsel &&
                   use_alu->src[0].src.ssa->bit_size == 1 &&
                   use_alu->src[0].src.ssa->num_components == 1) {
                  nir_alu_src *asrc = container_of(use_src, nir_alu_src, src);
                  unsigned src_idx = asrc - use_alu->src;
                  if (src_idx == 1 || src_idx == 2) {
                     agx_bcsel_guard_add(&eg, use_alu->src[0].src.ssa,
                                         src_idx == 1, 0);
                  }
               }
               if (first_use) {
                  g = eg;
                  first_use = false;
               } else {
                  agx_bcsel_guard_intersect(&g, &eg);
                  if (g.count <= cf_guards.count) {
                     bool all_in_cf = true;
                     for (unsigned k = 0; k < g.count; ++k) {
                        bool found = false;
                        for (unsigned j = 0; j < cf_guards.count; ++j) {
                           if (cf_guards.facts[j] == g.facts[k]) {
                              found = true;
                              break;
                           }
                        }
                        if (!found) {
                           all_in_cf = false;
                           break;
                        }
                     }
                     if (all_in_cf) {
                        g = cf_guards;
                        break;
                     }
                  }
               }
            }
            if (escaped || first_use)
               g = cf_guards;
            guards[alu->def.index] = g;
         }

         /* Pass 2 (forward): eliminate bcsels whose condition is proven across
          * all uses (cannot duplicate live ranges), and rewrite ALU sources
          * reading a bcsel when the bcsel dies across all uses or the selected
          * arm is zero-pressure (const/undef/preamble). */
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;

            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (!agx_alu_pure_for_bcsel_guard(alu))
               continue;

            if (alu->op == nir_op_bcsel &&
                alu->src[0].src.ssa->bit_size == 1 &&
                alu->src[0].src.ssa->num_components == 1) {
               bool val;
               if (agx_bcsel_guard_lookup(&guards[alu->def.index],
                                          alu->src[0].src.ssa, &val)) {
                  nir_alu_src *arm = &alu->src[val ? 1 : 2];
                  bool ident =
                     arm->src.ssa->num_components == alu->def.num_components;
                  for (unsigned c = 0; c < alu->def.num_components && ident;
                       ++c) {
                     if (arm->swizzle[c] != c)
                        ident = false;
                  }
                  if (ident) {
                     nir_def_rewrite_uses(&alu->def, arm->src.ssa);
                     nir_instr_remove(&alu->instr);
                     impl_progress = true;
                     continue;
                  }
               }
            }

            struct agx_bcsel_guard_set g = guards[alu->def.index];
            unsigned num_inputs = nir_op_infos[alu->op].num_inputs;
            for (unsigned s = 0; s < num_inputs; ++s) {
               struct agx_bcsel_guard_set eg = g;
               if (alu->op == nir_op_bcsel && (s == 1 || s == 2) &&
                   alu->src[0].src.ssa->bit_size == 1 &&
                   alu->src[0].src.ssa->num_components == 1) {
                  agx_bcsel_guard_add(&eg, alu->src[0].src.ssa, s == 1, 0);
               }
               if (eg.count == 0)
                  continue;

               unsigned comps = nir_ssa_alu_instr_src_components(alu, s);
               for (unsigned hops = 0; hops < 16; ++hops) {
                  nir_def *cur = alu->src[s].src.ssa;
                  nir_instr *ci = nir_def_instr(cur);
                  if (ci->type != nir_instr_type_alu)
                     break;
                  nir_alu_instr *sel = nir_instr_as_alu(ci);
                  if (sel->op != nir_op_bcsel || sel->instr.block != block)
                     break;
                  const nir_def *sel_cond = sel->src[0].src.ssa;
                  if (sel_cond->bit_size != 1 || sel_cond->num_components != 1)
                     break;
                  bool val;
                  if (!agx_bcsel_guard_lookup(&eg, sel_cond, &val))
                     break;
                  nir_alu_src *arm = &sel->src[val ? 1 : 2];
                  bool dummy_val;
                  bool sel_all_guarded = agx_bcsel_guard_lookup(
                     &guards[sel->def.index], sel_cond, &dummy_val);
                  if (!sel_all_guarded &&
                      !agx_def_is_zero_pressure(arm->src.ssa))
                     break;
                  nir_src_rewrite(&alu->src[s].src, arm->src.ssa);
                  for (unsigned c = 0; c < comps; ++c)
                     alu->src[s].swizzle[c] =
                        arm->swizzle[alu->src[s].swizzle[c]];
                  impl_progress = true;
               }
            }
         }
      }

      free(guards);
      progress |= nir_progress(impl_progress, impl, nir_metadata_control_flow);
   }

   return progress;
}
