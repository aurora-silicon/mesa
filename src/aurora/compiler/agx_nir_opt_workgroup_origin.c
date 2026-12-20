/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/bitscan.h"
#include "util/list.h"
#include "agx_nir.h"

/*
 * Fold workgroup-origin differences of the form
 *
 *    global_invocation_id[c] - local_invocation_id[c]
 *    (global_invocation_id[c] + base) - local_invocation_id[c]
 *
 * (and arbitrary signed additive / constant-shifted combinations thereof) into
 *
 *    workgroup_id[c] * workgroup_size[c] (+ base)
 *
 * On AGX compute hardware,
 *
 *    THREAD_POSITION_IN_GRID[c]
 *       == THREADGROUP_POSITION_IN_GRID[c] * THREADS_PER_THREADGROUP[c]
 *          + THREAD_POSITION_IN_THREADGROUP[c]   (mod 2^32)
 *
 * so for bit widths B <= 32, (gid[c] - lid[c]) mod 2^B == (wg_id[c] *
 * wg_size[c]) mod 2^B holds unconditionally in Z / 2^B Z with no overflow
 * assumptions. Rewriting the difference replaces a divergent expression (which
 * otherwise taints downstream tile/address chains, e.g. after Borealis's
 * has_base_workgroup_id lowering turns gl_GlobalInvocationID into
 * gid + base_wg * wg_size) with a workgroup-uniform expression.
 *
 * Safety with Borealis workgroup reshaping:
 * - Workgroup coalescing (hk_nir_can_coalesce_workgroup) rejects any shader
 *   that reads local_invocation_id, local_invocation_index, or workgroup_id,
 *   so a shader matching gid - lid is never coalesced at dispatch time.
 * - Workgroup splitting (agx_nir_lower_workgroup_split) runs before backend
 *   compilation and replaces load_local_invocation_id /
 *   load_local_invocation_index on the split axis with grid-derived ALU, so
 *   only unsplit axes (where hw workgroup_size[c] == nir->info.workgroup_size[c])
 *   retain load_local_invocation_id[c].
 */

#define MAX_ADD_DEPTH 4
#define MAX_ADD_TERMS 8

enum invoc_id_kind {
   INVOC_ID_NONE = 0,
   INVOC_ID_GLOBAL,
   INVOC_ID_LOCAL,
};

struct invoc_id_match {
   enum invoc_id_kind kind;
   uint8_t axis;
   uint8_t shift;
};

struct add_term {
   nir_scalar s;
   bool neg;
   struct invoc_id_match id;
   bool paired;
};

/* Return the unique non-unit axis of a static 1D workgroup, or -1 if the
 * workgroup is variable, 0-sized, 1x1x1, or multi-dimensional. */
static int
static_1d_workgroup_axis(const nir_shader *nir)
{
   if (nir->info.workgroup_size_variable)
      return -1;

   int axis = -1;
   for (unsigned c = 0; c < 3; ++c) {
      const uint16_t sz = nir->info.workgroup_size[c];
      if (sz == 0)
         return -1;
      if (sz > 1) {
         if (axis >= 0)
            return -1;
         axis = (int)c;
      }
   }
   return axis;
}

static bool
axis_has_valid_wg_size(const nir_shader *nir, unsigned axis)
{
   if (axis >= 3)
      return false;
   return nir->info.workgroup_size_variable ||
          nir->info.workgroup_size[axis] > 0;
}

/* Match scalar `s` (of width `target_bits` <= 32) as either
 * `(load_global_invocation_id[axis]) << shift` or
 * `(load_local_invocation_id[axis]) << shift` (exact mod 2^target_bits). */
static struct invoc_id_match
match_invoc_id(const nir_shader *nir, nir_scalar s, unsigned target_bits,
               int axis_1d)
{
   struct invoc_id_match none = { .kind = INVOC_ID_NONE };
   s = nir_scalar_chase_movs(s);

   uint8_t shift = 0;
   if (nir_scalar_is_alu(s)) {
      nir_alu_instr *alu = nir_def_as_alu(s.def);
      if (alu->op == nir_op_ishl) {
         nir_scalar amt = nir_scalar_chase_alu_src(s, 1);
         if (nir_scalar_is_const(amt)) {
            const unsigned k =
               (unsigned)(nir_scalar_as_uint(amt) & (target_bits - 1));
            if (k < target_bits) {
               shift = (uint8_t)k;
               s = nir_scalar_chase_alu_src(s, 0);
            }
         }
      }
   }

   bool allow_global = true;
   bool widened_local_u16 = false;

   for (unsigned step = 0; step < 4 && nir_scalar_is_alu(s); ++step) {
      nir_alu_instr *alu = nir_def_as_alu(s.def);
      if (alu->op == nir_op_u2u8 || alu->op == nir_op_u2u16 ||
          alu->op == nir_op_i2i8 || alu->op == nir_op_i2i16) {
         nir_scalar inner = nir_scalar_chase_alu_src(s, 0);
         if (inner.def->bit_size <= 32 &&
             inner.def->bit_size >= s.def->bit_size) {
            s = inner;
            continue;
         }
         break;
      }

      /* Zero-extending 16-bit local_invocation_id to 32-bit is exact whenever
       * workgroup_size[axis] is a static uint16_t (lid < wg_size <= 65535),
       * whereas widening 16-bit global_invocation_id can drop upper bits. */
      if (alu->op == nir_op_u2u32 && s.def->bit_size == 32 &&
          !widened_local_u16) {
         nir_scalar inner = nir_scalar_chase_alu_src(s, 0);
         if (inner.def->bit_size == 16) {
            allow_global = false;
            widened_local_u16 = true;
            s = inner;
            continue;
         }
      }
      break;
   }

   if (s.def->parent_instr->type != nir_instr_type_intrinsic)
      return none;

   const nir_intrinsic_instr *intr = nir_def_as_intrinsic(s.def);
   if (intr->intrinsic == nir_intrinsic_load_global_invocation_id) {
      if (!allow_global || s.comp >= 3 || s.def->bit_size > 32 ||
          s.def->bit_size < target_bits ||
          !axis_has_valid_wg_size(nir, s.comp))
         return none;
      return (struct invoc_id_match){
         .kind = INVOC_ID_GLOBAL,
         .axis = (uint8_t)s.comp,
         .shift = shift,
      };
   }

   if (intr->intrinsic == nir_intrinsic_load_local_invocation_id) {
      if (s.comp >= 3 || s.def->bit_size > 32 ||
          !axis_has_valid_wg_size(nir, s.comp))
         return none;
      if (widened_local_u16) {
         if (s.def->bit_size != 16 || nir->info.workgroup_size_variable ||
             nir->info.workgroup_size[s.comp] == 0)
            return none;
      } else if (s.def->bit_size < target_bits) {
         return none;
      }
      return (struct invoc_id_match){
         .kind = INVOC_ID_LOCAL,
         .axis = (uint8_t)s.comp,
         .shift = shift,
      };
   }

   if (intr->intrinsic == nir_intrinsic_load_local_invocation_index &&
       s.comp == 0 && axis_1d >= 0) {
      if (s.def->bit_size > 32)
         return none;
      if (widened_local_u16) {
         if (s.def->bit_size != 16)
            return none;
      } else if (s.def->bit_size < target_bits) {
         return none;
      }
      return (struct invoc_id_match){
         .kind = INVOC_ID_LOCAL,
         .axis = (uint8_t)axis_1d,
         .shift = shift,
      };
   }

   return none;
}

/* Return whether an additive subtree rooted at `s` contains at least one
 * global or local invocation ID leaf within `depth..MAX_ADD_DEPTH`. */
static bool
subtree_has_invoc_id(const nir_shader *nir, nir_scalar s, unsigned target_bits,
                     int axis_1d, unsigned depth)
{
   s = nir_scalar_chase_movs(s);
   if (match_invoc_id(nir, s, target_bits, axis_1d).kind != INVOC_ID_NONE)
      return true;

   if (depth >= MAX_ADD_DEPTH || !nir_scalar_is_alu(s))
      return false;

   nir_alu_instr *alu = nir_def_as_alu(s.def);
   if (alu->op == nir_op_ineg) {
      return subtree_has_invoc_id(nir, nir_scalar_chase_alu_src(s, 0),
                                  target_bits, axis_1d, depth + 1);
   }
   if (alu->op == nir_op_iadd || alu->op == nir_op_isub) {
      return subtree_has_invoc_id(nir, nir_scalar_chase_alu_src(s, 0),
                                  target_bits, axis_1d, depth + 1) ||
             subtree_has_invoc_id(nir, nir_scalar_chase_alu_src(s, 1),
                                  target_bits, axis_1d, depth + 1);
   }
   return false;
}

static void
collect_add_terms(const nir_shader *nir, nir_scalar s, bool neg,
                  unsigned target_bits, int axis_1d, unsigned depth,
                  unsigned *multi_use_splits, unsigned max_terms,
                  struct add_term *terms, unsigned *count)
{
   assert(*count < max_terms);
   s = nir_scalar_chase_movs(s);

   struct invoc_id_match id = match_invoc_id(nir, s, target_bits, axis_1d);
   if (id.kind == INVOC_ID_NONE && depth < MAX_ADD_DEPTH &&
       nir_scalar_is_alu(s)) {
      nir_alu_instr *alu = nir_def_as_alu(s.def);
      if (alu->op == nir_op_ineg) {
         nir_scalar inner = nir_scalar_chase_alu_src(s, 0);
         if (depth == 0 ||
             subtree_has_invoc_id(nir, inner, target_bits, axis_1d,
                                  depth + 1)) {
            collect_add_terms(nir, inner, !neg, target_bits, axis_1d, depth + 1,
                              multi_use_splits, max_terms, terms, count);
            return;
         }
      } else if ((alu->op == nir_op_iadd || alu->op == nir_op_isub) &&
                 *count + 2 <= max_terms) {
         const bool is_multi = depth > 0 && !list_is_singular(&s.def->uses);
         if (!is_multi || *multi_use_splits < 1) {
            nir_scalar lhs = nir_scalar_chase_alu_src(s, 0);
            nir_scalar rhs = nir_scalar_chase_alu_src(s, 1);
            if (depth == 0 ||
                subtree_has_invoc_id(nir, lhs, target_bits, axis_1d,
                                     depth + 1) ||
                subtree_has_invoc_id(nir, rhs, target_bits, axis_1d,
                                     depth + 1)) {
               if (is_multi)
                  (*multi_use_splits)++;
               collect_add_terms(nir, lhs, neg, target_bits, axis_1d, depth + 1,
                                 multi_use_splits, max_terms - 1, terms, count);
               collect_add_terms(nir, rhs,
                                 alu->op == nir_op_isub ? !neg : neg,
                                 target_bits, axis_1d, depth + 1,
                                 multi_use_splits, max_terms, terms, count);
               return;
            }
         }
      }
   }

   terms[(*count)++] = (struct add_term){
      .s = s,
      .neg = neg,
      .id = id,
      .paired = false,
   };
}

static nir_def *
build_workgroup_origin(nir_builder *b, const nir_shader *nir, unsigned axis,
                       unsigned shift, unsigned bit_size, nir_def **wg_id_cache,
                       nir_def **wg_size_cache)
{
   if (!nir->info.workgroup_size_variable) {
      const uint32_t sz = nir->info.workgroup_size[axis];
      assert(sz > 0);
      if (util_is_power_of_two_nonzero(sz)) {
         const unsigned total_shift = util_logbase2(sz) + shift;
         if (total_shift >= bit_size)
            return nir_imm_intN_t(b, 0, bit_size);
         if (!*wg_id_cache)
            *wg_id_cache = nir_load_workgroup_id(b);
         nir_def *wg =
            nir_u2uN(b, nir_channel(b, *wg_id_cache, axis), bit_size);
         return total_shift == 0 ? wg : nir_ishl_imm(b, wg, total_shift);
      }

      const uint64_t scaled = ((uint64_t)sz << shift) & BITFIELD64_MASK(bit_size);
      if (scaled == 0)
         return nir_imm_intN_t(b, 0, bit_size);
      if (!*wg_id_cache)
         *wg_id_cache = nir_load_workgroup_id(b);
      nir_def *wg = nir_u2uN(b, nir_channel(b, *wg_id_cache, axis), bit_size);
      return nir_imul_imm(b, wg, scaled);
   }

   if (!*wg_id_cache)
      *wg_id_cache = nir_load_workgroup_id(b);
   if (!*wg_size_cache)
      *wg_size_cache = nir_load_workgroup_size(b);
   nir_def *wg = nir_u2uN(b, nir_channel(b, *wg_id_cache, axis), bit_size);
   nir_def *sz = nir_u2uN(b, nir_channel(b, *wg_size_cache, axis), bit_size);
   nir_def *prod = nir_imul(b, wg, sz);
   return shift ? nir_ishl_imm(b, prod, shift) : prod;
}

static nir_def *
try_fold_scalar(nir_builder *b, const nir_shader *nir, nir_alu_instr *alu,
                unsigned comp, int axis_1d, nir_def **wg_id_cache,
                nir_def **wg_size_cache)
{
   const unsigned bit_size = alu->def.bit_size;
   struct add_term terms[MAX_ADD_TERMS];
   unsigned count = 0;
   unsigned multi_use_splits = 0;

   collect_add_terms(nir, nir_get_scalar(&alu->def, comp), false, bit_size,
                     axis_1d, 0, &multi_use_splits, MAX_ADD_TERMS, terms,
                     &count);

   struct {
      uint8_t axis;
      uint8_t shift;
      bool neg;
   } origins[MAX_ADD_TERMS / 2];
   unsigned num_origins = 0;

   for (unsigned i = 0; i < count; ++i) {
      if (terms[i].paired || terms[i].id.kind != INVOC_ID_GLOBAL)
         continue;
      for (unsigned j = 0; j < count; ++j) {
         if (terms[j].paired || terms[j].id.kind != INVOC_ID_LOCAL)
            continue;
         if (terms[j].id.axis == terms[i].id.axis &&
             terms[j].id.shift == terms[i].id.shift &&
             terms[j].neg != terms[i].neg) {
            terms[i].paired = true;
            terms[j].paired = true;
            origins[num_origins].axis = terms[i].id.axis;
            origins[num_origins].shift = terms[i].id.shift;
            origins[num_origins].neg = terms[i].neg;
            num_origins++;
            break;
         }
      }
   }

   if (num_origins == 0)
      return NULL;

   nir_def *pos[MAX_ADD_TERMS];
   nir_def *neg_terms[MAX_ADD_TERMS];
   unsigned npos = 0, nneg = 0;

   for (unsigned i = 0; i < num_origins; ++i) {
      nir_def *orig = build_workgroup_origin(b, nir, origins[i].axis,
                                             origins[i].shift, bit_size,
                                             wg_id_cache, wg_size_cache);
      if (origins[i].neg)
         neg_terms[nneg++] = orig;
      else
         pos[npos++] = orig;
   }

   for (unsigned i = 0; i < count; ++i) {
      if (terms[i].paired)
         continue;
      nir_def *v = nir_mov_scalar(b, terms[i].s);
      if (terms[i].neg)
         neg_terms[nneg++] = v;
      else
         pos[npos++] = v;
   }

   assert(npos + nneg > 0);
   nir_def *acc;
   unsigned neg_start = 0;
   if (npos > 0) {
      acc = pos[0];
      for (unsigned i = 1; i < npos; ++i)
         acc = nir_iadd(b, acc, pos[i]);
   } else {
      acc = nir_ineg(b, neg_terms[0]);
      neg_start = 1;
   }
   for (unsigned i = neg_start; i < nneg; ++i)
      acc = nir_isub(b, acc, neg_terms[i]);

   return acc;
}

bool
agx_nir_opt_workgroup_origin(nir_shader *nir)
{
   if (nir->info.stage != MESA_SHADER_COMPUTE)
      return false;

   if (!nir->info.workgroup_size_variable &&
       !nir->info.workgroup_size[0] && !nir->info.workgroup_size[1] &&
       !nir->info.workgroup_size[2])
      return false;

   const int axis_1d = static_1d_workgroup_axis(nir);
   bool progress = false;

   nir_foreach_function_impl(impl, nir) {
      bool has_gid = false;
      bool has_lid = false;
      bool has_add_sub = false;

      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic) {
               const nir_intrinsic_op op =
                  nir_instr_as_intrinsic(instr)->intrinsic;
               if (op == nir_intrinsic_load_global_invocation_id)
                  has_gid = true;
               else if (op == nir_intrinsic_load_local_invocation_id ||
                        (axis_1d >= 0 &&
                         op == nir_intrinsic_load_local_invocation_index))
                  has_lid = true;
            } else if (instr->type == nir_instr_type_alu) {
               const nir_alu_instr *alu = nir_instr_as_alu(instr);
               if ((alu->op == nir_op_iadd || alu->op == nir_op_isub) &&
                   (alu->def.bit_size == 8 || alu->def.bit_size == 16 ||
                    alu->def.bit_size == 32))
                  has_add_sub = true;
            }
         }
         if (has_gid && has_lid && has_add_sub)
            break;
      }

      if (!has_gid || !has_lid || !has_add_sub) {
         nir_no_progress(impl);
         continue;
      }

      bool impl_progress = false;
      nir_builder b = nir_builder_create(impl);

      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if ((alu->op != nir_op_iadd && alu->op != nir_op_isub) ||
                (alu->def.bit_size != 8 && alu->def.bit_size != 16 &&
                 alu->def.bit_size != 32))
               continue;

            const unsigned ncomp = alu->def.num_components;
            nir_def *comps[NIR_MAX_VEC_COMPONENTS] = { NULL };
            nir_def *wg_id_cache = NULL;
            nir_def *wg_size_cache = NULL;
            unsigned folded = 0;

            b.cursor = nir_before_instr(instr);
            for (unsigned c = 0; c < ncomp; ++c) {
               comps[c] = try_fold_scalar(&b, nir, alu, c, axis_1d,
                                          &wg_id_cache, &wg_size_cache);
               if (comps[c])
                  folded++;
            }

            if (folded == 0)
               continue;

            if (folded == ncomp) {
               nir_def *res =
                  ncomp == 1 ? comps[0] : nir_vec(&b, comps, ncomp);
               nir_def_rewrite_uses(&alu->def, res);
               nir_instr_remove(instr);
            } else {
               b.cursor = nir_after_instr(instr);
               for (unsigned c = 0; c < ncomp; ++c) {
                  if (!comps[c])
                     comps[c] = nir_channel(&b, &alu->def, c);
               }
               nir_def *res = nir_vec(&b, comps, ncomp);
               nir_def_rewrite_uses_after(&alu->def, res);
            }

            impl_progress = true;
         }
      }

      progress |= nir_progress(impl_progress, impl, nir_metadata_control_flow);
   }

   return progress;
}
