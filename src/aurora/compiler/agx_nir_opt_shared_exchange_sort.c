/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "agx_nir.h"
#include "compiler/glsl_types.h"
#include "compiler/nir/nir_builder.h"

/*
 * Replace single-lane per-row O(n^2) descending unsigned exchange sorts over
 * shared uvec2[<=32] records with an exact, tie-preserving 16-lane subgroup
 * diagonal comparator schedule (s = i + j) plus a 1-step intra-row
 * already-sorted fast path.
 *
 * The original serial loop performs:
 *   int n = min_signed(count[y], 32);
 *   for (int i = 0; i < n; ++i) {
 *      bool sorted = true;
 *      for (int j = i + 1; j < n; ++j) {
 *         if (sorted && R[y][j - 1].y <u R[y][j].y)
 *            sorted = false;
 *         if (R[y][i].y <u R[y][j].y)
 *            swap(R[y][i], R[y][j]);
 *      }
 *      if (R[y][i].y == 0 || sorted)
 *         break;
 *   }
 *
 * Strict unsigned comparison on `.y` with equal-key ties left untouched is not
 * stable (e.g. (A,2),(B,2),(C,3) -> (C,3),(B,2),(A,2)), so an unconditional
 * stable bitonic replacement would change equal-key payload permutations.
 * Scheduling each comparator (i, j) by diagonal s = i + j preserves the exact
 * relative order of every comparator touching a wire, while same-s comparators
 * are disjoint. Padding invalid indices >= n with dummy (0, 0) on the right
 * leaves them untouched under strict unsigned `<`.
 *
 * Pairing two 16-lane rows per 32-lane subgroup uses constant distance-1
 * shuffles (shuffle_down/shuffle_up) and intra-row XOR reductions (1, 2, 4, 8),
 * with an explicit q == 15 mask on shuffle_down and q == 0 mask on shuffle_up
 * so the two rows in a subgroup never exchange data across the half boundary.
 */

struct affine_dw {
   bool ok;
   uint16_t c;
   uint16_t cy;
   uint16_t ci;
};

struct sort_match {
   nir_if *guard_if;
   nir_loop *outer_loop;
   nir_def *lid_def;
   nir_def *enable_cond; /* NULL when guard is plain lid.x == 0 */
   uint16_t count_base_dw;
   uint16_t rec_base_dw;
   uint16_t rec_stride_dw;
   uint32_t max_len;
};

static bool
cf_node_contains_block(const nir_cf_node *ancestor, const nir_block *block)
{
   for (const nir_cf_node *n = &block->cf_node; n != NULL; n = n->parent) {
      if (n == ancestor)
         return true;
   }
   return false;
}

static bool
cf_node_contains_node(const nir_cf_node *ancestor, const nir_cf_node *node)
{
   for (const nir_cf_node *n = node; n != NULL; n = n->parent) {
      if (n == ancestor)
         return true;
   }
   return false;
}

static nir_block *
single_block_list(struct exec_list *cf_list)
{
   if (exec_list_is_empty(cf_list))
      return NULL;
   nir_cf_node *first = exec_node_data(nir_cf_node, exec_list_get_head(cf_list),
                                       node);
   if (first->type != nir_cf_node_block || nir_cf_node_next(first) != NULL)
      return NULL;
   return nir_cf_node_as_block(first);
}

static bool
block_is_empty(const nir_block *b)
{
   return b && exec_list_is_empty(&b->instr_list);
}

static bool
block_is_only_break(const nir_block *b)
{
   if (!b || !nir_block_ends_in_break((nir_block *)b))
      return false;
   nir_instr *first = nir_block_first_instr((nir_block *)b);
   nir_instr *last = nir_block_last_instr((nir_block *)b);
   return first == last && first->type == nir_instr_type_jump;
}

static bool
is_plain_shared_load(const nir_instr *instr, unsigned comps, unsigned bit_size)
{
   if (!instr || instr->type != nir_instr_type_intrinsic)
      return false;
   const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   if (intr->intrinsic != nir_intrinsic_load_shared)
      return false;
   if (intr->def.num_components != comps || intr->def.bit_size != bit_size)
      return false;
   const unsigned forbidden =
      ACCESS_VOLATILE | ACCESS_COHERENT | ACCESS_ATOMIC;
   return (nir_intrinsic_access(intr) & forbidden) == 0;
}

static bool
is_plain_shared_store_uvec2(const nir_instr *instr)
{
   if (!instr || instr->type != nir_instr_type_intrinsic)
      return false;
   const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   if (intr->intrinsic != nir_intrinsic_store_shared)
      return false;
   if (intr->src[0].ssa->num_components != 2 ||
       intr->src[0].ssa->bit_size != 32 ||
       nir_intrinsic_write_mask(intr) != 0x3)
      return false;
   const unsigned forbidden =
      ACCESS_VOLATILE | ACCESS_COHERENT | ACCESS_ATOMIC;
   return (nir_intrinsic_access(intr) & forbidden) == 0;
}

static bool
match_lid_comp(nir_def *def, unsigned comp, unsigned want_comp,
               nir_def **lid_out)
{
   for (unsigned depth = 0; depth < 8; depth++) {
      nir_instr *instr = nir_def_instr(def);
      if (instr->type == nir_instr_type_intrinsic) {
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_load_local_invocation_id &&
             comp == want_comp) {
            if (lid_out) {
               if (*lid_out && *lid_out != def)
                  return false;
               *lid_out = def;
            }
            return true;
         }
         return false;
      }
      if (instr->type == nir_instr_type_alu) {
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if (alu->op == nir_op_mov) {
            comp = alu->src[0].swizzle[comp];
            def = alu->src[0].src.ssa;
            continue;
         }
      }
      return false;
   }
   return false;
}

static bool
match_const_u32(nir_def *def, unsigned comp, uint32_t *out)
{
   for (unsigned depth = 0; depth < 8; depth++) {
      nir_instr *instr = nir_def_instr(def);
      if (instr->type == nir_instr_type_load_const) {
         nir_load_const_instr *lc = nir_instr_as_load_const(instr);
         *out = nir_const_value_as_uint(lc->value[comp], lc->def.bit_size);
         return true;
      }
      if (instr->type == nir_instr_type_alu) {
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if (alu->op == nir_op_mov) {
            comp = alu->src[0].swizzle[comp];
            def = alu->src[0].src.ssa;
            continue;
         }
      }
      return false;
   }
   return false;
}

static bool
match_const_bool(nir_def *def, bool *out)
{
   uint32_t v = 0;
   if (!match_const_u32(def, 0, &v))
      return false;
   *out = v != 0;
   return true;
}

static struct affine_dw
eval_affine_u16(nir_def *def, unsigned comp, nir_def *lid_def,
                nir_def *idx_def, unsigned depth)
{
   struct affine_dw bad = { .ok = false };
   if (depth > 16 || !def)
      return bad;

   if (idx_def && def == idx_def && comp == 0)
      return (struct affine_dw){ .ok = true, .c = 0, .cy = 0, .ci = 1 };

   nir_instr *instr = nir_def_instr(def);
   if (instr->type == nir_instr_type_load_const) {
      nir_load_const_instr *lc = nir_instr_as_load_const(instr);
      uint16_t v = (uint16_t)nir_const_value_as_uint(lc->value[comp],
                                                     lc->def.bit_size);
      return (struct affine_dw){ .ok = true, .c = v, .cy = 0, .ci = 0 };
   }

   if (instr->type == nir_instr_type_intrinsic) {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      if (intr->intrinsic == nir_intrinsic_load_local_invocation_id &&
          comp == 1 && (!lid_def || def == lid_def))
         return (struct affine_dw){ .ok = true, .c = 0, .cy = 1, .ci = 0 };
      return bad;
   }

   if (instr->type != nir_instr_type_alu)
      return bad;

   nir_alu_instr *alu = nir_instr_as_alu(instr);
   switch (alu->op) {
   case nir_op_mov:
   case nir_op_u2u16:
   case nir_op_i2i16:
   case nir_op_u2u32:
      return eval_affine_u16(alu->src[0].src.ssa, alu->src[0].swizzle[comp],
                             lid_def, idx_def, depth + 1);
   case nir_op_iadd: {
      struct affine_dw a = eval_affine_u16(
         alu->src[0].src.ssa, alu->src[0].swizzle[comp], lid_def, idx_def,
         depth + 1);
      struct affine_dw b = eval_affine_u16(
         alu->src[1].src.ssa, alu->src[1].swizzle[comp], lid_def, idx_def,
         depth + 1);
      if (!a.ok || !b.ok)
         return bad;
      return (struct affine_dw){
         .ok = true,
         .c = (uint16_t)(a.c + b.c),
         .cy = (uint16_t)(a.cy + b.cy),
         .ci = (uint16_t)(a.ci + b.ci),
      };
   }
   case nir_op_imul: {
      struct affine_dw a = eval_affine_u16(
         alu->src[0].src.ssa, alu->src[0].swizzle[comp], lid_def, idx_def,
         depth + 1);
      struct affine_dw b = eval_affine_u16(
         alu->src[1].src.ssa, alu->src[1].swizzle[comp], lid_def, idx_def,
         depth + 1);
      if (!a.ok || !b.ok)
         return bad;
      if (a.cy == 0 && a.ci == 0) {
         return (struct affine_dw){
            .ok = true,
            .c = (uint16_t)(a.c * b.c),
            .cy = (uint16_t)(a.c * b.cy),
            .ci = (uint16_t)(a.c * b.ci),
         };
      }
      if (b.cy == 0 && b.ci == 0) {
         return (struct affine_dw){
            .ok = true,
            .c = (uint16_t)(a.c * b.c),
            .cy = (uint16_t)(a.cy * b.c),
            .ci = (uint16_t)(a.ci * b.c),
         };
      }
      return bad;
   }
   case nir_op_ishl: {
      struct affine_dw a = eval_affine_u16(
         alu->src[0].src.ssa, alu->src[0].swizzle[comp], lid_def, idx_def,
         depth + 1);
      uint32_t sh = 0;
      if (!a.ok || !match_const_u32(alu->src[1].src.ssa,
                                    alu->src[1].swizzle[comp], &sh) ||
          sh >= 16)
         return bad;
      uint16_t m = (uint16_t)(1u << sh);
      return (struct affine_dw){
         .ok = true,
         .c = (uint16_t)(a.c * m),
         .cy = (uint16_t)(a.cy * m),
         .ci = (uint16_t)(a.ci * m),
      };
   }
   case nir_op_imadshl_agx: {
      /* (src0 * src1) + (src2 << src3) */
      struct affine_dw s0 = eval_affine_u16(
         alu->src[0].src.ssa, alu->src[0].swizzle[comp], lid_def, idx_def,
         depth + 1);
      struct affine_dw s1 = eval_affine_u16(
         alu->src[1].src.ssa, alu->src[1].swizzle[comp], lid_def, idx_def,
         depth + 1);
      struct affine_dw s2 = eval_affine_u16(
         alu->src[2].src.ssa, alu->src[2].swizzle[comp], lid_def, idx_def,
         depth + 1);
      uint32_t sh = 0;
      if (!s0.ok || !s1.ok || !s2.ok ||
          !match_const_u32(alu->src[3].src.ssa, alu->src[3].swizzle[comp],
                           &sh) ||
          sh >= 16)
         return bad;
      struct affine_dw prod;
      if (s0.cy == 0 && s0.ci == 0) {
         prod = (struct affine_dw){
            .ok = true,
            .c = (uint16_t)(s0.c * s1.c),
            .cy = (uint16_t)(s0.c * s1.cy),
            .ci = (uint16_t)(s0.c * s1.ci),
         };
      } else if (s1.cy == 0 && s1.ci == 0) {
         prod = (struct affine_dw){
            .ok = true,
            .c = (uint16_t)(s0.c * s1.c),
            .cy = (uint16_t)(s0.cy * s1.c),
            .ci = (uint16_t)(s0.ci * s1.c),
         };
      } else {
         return bad;
      }
      uint16_t m = (uint16_t)(1u << sh);
      return (struct affine_dw){
         .ok = true,
         .c = (uint16_t)(prod.c + s2.c * m),
         .cy = (uint16_t)(prod.cy + s2.cy * m),
         .ci = (uint16_t)(prod.ci + s2.ci * m),
      };
   }
   default:
      return bad;
   }
}

static bool
eval_shared_intrinsic_dw(const nir_intrinsic_instr *intr, nir_def *lid_def,
                         nir_def *idx_def, struct affine_dw *out)
{
   unsigned addr_src = (intr->intrinsic == nir_intrinsic_store_shared) ? 1 : 0;
   if (intr->src[addr_src].ssa->bit_size != 16)
      return false;
   int base = nir_intrinsic_base(intr);
   if (base < 0 || (base % 4) != 0)
      return false;
   struct affine_dw a =
      eval_affine_u16(intr->src[addr_src].ssa, 0, lid_def, idx_def, 0);
   if (!a.ok)
      return false;
   a.c = (uint16_t)(a.c + (uint16_t)(base / 4));
   *out = a;
   return true;
}

static bool
is_record_addr(const nir_intrinsic_instr *intr, nir_def *lid_def,
               nir_def *idx_def, uint16_t rec_base_dw, uint16_t rec_stride_dw,
               int delta)
{
   struct affine_dw a;
   if (!eval_shared_intrinsic_dw(intr, lid_def, idx_def, &a))
      return false;
   uint16_t want_c = (uint16_t)(rec_base_dw + (int)rec_stride_dw * delta);
   return a.c == want_c && a.cy == 2 && a.ci == rec_stride_dw;
}

static bool
match_key_ult(nir_def *cond, nir_def **lhs_rec_out, nir_def **rhs_rec_out)
{
   nir_instr *instr = nir_def_instr(cond);
   if (instr->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   if (alu->op != nir_op_ult)
      return false;
   if (alu->src[0].swizzle[0] != 1 || alu->src[1].swizzle[0] != 1)
      return false;
   *lhs_rec_out = alu->src[0].src.ssa;
   *rhs_rec_out = alu->src[1].src.ssa;
   return true;
}

static bool
match_pred_check_if(nir_if *pred_if, nir_def *flag_in, nir_def *lid_def,
                    nir_def *j_def, uint16_t rec_base_dw,
                    uint16_t rec_stride_dw, int delta, nir_def **cmp_phi_out)
{
   if (pred_if->condition.ssa != flag_in)
      return false;
   nir_block *b_then = single_block_list(&pred_if->then_list);
   nir_block *b_else = single_block_list(&pred_if->else_list);
   if (!b_then || !block_is_empty(b_else))
      return false;

   /* Expect loads of R[j + delta - 1] and R[j + delta] and ult(prev.y, cur.y). */
   nir_def *ult_def = NULL;
   nir_foreach_instr(instr, b_then) {
      if (instr->type == nir_instr_type_alu) {
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if (alu->op == nir_op_ult) {
            if (ult_def)
               return false;
            ult_def = &alu->def;
         }
      } else if (instr->type == nir_instr_type_intrinsic) {
         if (!is_plain_shared_load(instr, 2, 32))
            return false;
      } else if (instr->type != nir_instr_type_load_const) {
         return false;
      }
   }
   if (!ult_def)
      return false;

   nir_def *lhs_rec = NULL, *rhs_rec = NULL;
   if (!match_key_ult(ult_def, &lhs_rec, &rhs_rec))
      return false;
   if (!is_plain_shared_load(nir_def_instr(lhs_rec), 2, 32) ||
       !is_plain_shared_load(nir_def_instr(rhs_rec), 2, 32))
      return false;
   if (!is_record_addr(nir_instr_as_intrinsic(nir_def_instr(lhs_rec)), lid_def,
                       j_def, rec_base_dw, rec_stride_dw, delta - 1) ||
       !is_record_addr(nir_instr_as_intrinsic(nir_def_instr(rhs_rec)), lid_def,
                       j_def, rec_base_dw, rec_stride_dw, delta))
      return false;

   /* Merge block after pred_if must produce phi(b_then: ult_def, b_else: false). */
   nir_cf_node *next = nir_cf_node_next(&pred_if->cf_node);
   if (!next || next->type != nir_cf_node_block)
      return false;
   nir_block *b_merge = nir_cf_node_as_block(next);

   nir_def *phi_def = NULL;
   nir_foreach_phi(phi, b_merge) {
      if (phi_def)
         return false;
      nir_def *from_then = NULL, *from_else = NULL;
      nir_foreach_phi_src(ps, phi) {
         if (ps->pred == b_then)
            from_then = ps->src.ssa;
         else if (ps->pred == b_else)
            from_else = ps->src.ssa;
         else
            return false;
      }
      bool else_b = true;
      if (from_then != ult_def || !from_else ||
          !match_const_bool(from_else, &else_b) || else_b)
         return false;
      phi_def = &phi->def;
   }
   if (!phi_def)
      return false;
   *cmp_phi_out = phi_def;
   return true;
}

/* Match s_next = bcsel(violated, false, s_prev) in block b. */
static nir_def *
match_sorted_update(nir_block *b, nir_def *violated, nir_def *s_prev)
{
   nir_foreach_instr(instr, b) {
      if (instr->type != nir_instr_type_alu)
         continue;
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      if (alu->op != nir_op_bcsel)
         continue;
      bool v1 = true;
      if (alu->src[0].src.ssa == violated &&
          match_const_bool(alu->src[1].src.ssa, &v1) && !v1 &&
          alu->src[2].src.ssa == s_prev)
         return &alu->def;
   }
   return NULL;
}

/* Match swap_if: if (swap_cond) { a=load(i); b=load(j+d); store(b,i); store(a,j+d); } */
static bool
match_swap_if(nir_if *swap_if, nir_def *swap_cond, nir_def *lid_def,
              nir_def *i_def, nir_def *j_def, uint16_t rec_base_dw,
              uint16_t rec_stride_dw, int delta)
{
   if (swap_if->condition.ssa != swap_cond)
      return false;
   nir_block *b_then = single_block_list(&swap_if->then_list);
   nir_block *b_else = single_block_list(&swap_if->else_list);
   if (!b_then || !block_is_empty(b_else))
      return false;

   nir_intrinsic_instr *st_i = NULL, *st_j = NULL;
   nir_foreach_instr(instr, b_then) {
      if (is_plain_shared_load(instr, 2, 32)) {
         continue;
      } else if (is_plain_shared_store_uvec2(instr)) {
         nir_intrinsic_instr *st = nir_instr_as_intrinsic(instr);
         if (is_record_addr(st, lid_def, i_def, rec_base_dw, rec_stride_dw,
                            0)) {
            if (st_i)
               return false;
            st_i = st;
         } else if (is_record_addr(st, lid_def, j_def, rec_base_dw,
                                   rec_stride_dw, delta)) {
            if (st_j)
               return false;
            st_j = st;
         } else {
            return false;
         }
      } else if (instr->type != nir_instr_type_alu &&
                 instr->type != nir_instr_type_load_const) {
         return false;
      }
   }
   if (!st_i || !st_j)
      return false;

   /* Verify st_i writes a load of R[j+delta] and st_j writes a load of R[i]. */
   nir_instr *val_i = nir_def_instr(st_i->src[0].ssa);
   nir_instr *val_j = nir_def_instr(st_j->src[0].ssa);
   if (!is_plain_shared_load(val_i, 2, 32) ||
       !is_plain_shared_load(val_j, 2, 32))
      return false;
   if (!is_record_addr(nir_instr_as_intrinsic(val_i), lid_def, j_def,
                       rec_base_dw, rec_stride_dw, delta))
      return false;
   if (!is_record_addr(nir_instr_as_intrinsic(val_j), lid_def, i_def,
                       rec_base_dw, rec_stride_dw, 0))
      return false;
   /* Both loads must appear before both stores in b_then (or dominate b_then). */
   if (val_i->block == b_then &&
       (val_i->index > st_i->instr.index || val_i->index > st_j->instr.index))
      return false;
   if (val_j->block == b_then &&
       (val_j->index > st_i->instr.index || val_j->index > st_j->instr.index))
      return false;
   return true;
}

/* Find swap condition ult(R[i].y, R[j+delta].y) in block b. */
static nir_def *
find_swap_cond_in_block(nir_block *b, nir_def *lid_def, nir_def *i_def,
                        nir_def *j_def, uint16_t rec_base_dw,
                        uint16_t rec_stride_dw, int delta)
{
   nir_def *found = NULL;
   nir_foreach_instr(instr, b) {
      if (instr->type != nir_instr_type_alu)
         continue;
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      if (alu->op != nir_op_ult)
         continue;
      nir_def *lhs = NULL, *rhs = NULL;
      if (!match_key_ult(&alu->def, &lhs, &rhs))
         continue;
      if (!is_plain_shared_load(nir_def_instr(lhs), 2, 32) ||
          !is_plain_shared_load(nir_def_instr(rhs), 2, 32))
         continue;
      if (!is_record_addr(nir_instr_as_intrinsic(nir_def_instr(lhs)), lid_def,
                          i_def, rec_base_dw, rec_stride_dw, 0))
         continue;
      if (!is_record_addr(nir_instr_as_intrinsic(nir_def_instr(rhs)), lid_def,
                          j_def, rec_base_dw, rec_stride_dw, delta))
         continue;
      if (found)
         return NULL;
      found = &alu->def;
   }
   return found;
}

static bool
match_iadd_const(nir_def *def, nir_def *base, uint32_t want_k)
{
   nir_instr *instr = nir_def_instr(def);
   if (instr->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   if (alu->op != nir_op_iadd)
      return false;
   uint32_t k = 0;
   if (alu->src[0].src.ssa == base &&
       match_const_u32(alu->src[1].src.ssa, alu->src[1].swizzle[0], &k) &&
       k == want_k)
      return true;
   if (alu->src[1].src.ssa == base &&
       match_const_u32(alu->src[0].src.ssa, alu->src[0].swizzle[0], &k) &&
       k == want_k)
      return true;
   return false;
}

static bool
match_ige(nir_def *cond, nir_def *lhs, nir_def *rhs)
{
   nir_instr *instr = nir_def_instr(cond);
   if (instr->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   return alu->op == nir_op_ige && alu->src[0].src.ssa == lhs &&
          alu->src[1].src.ssa == rhs;
}

static bool
match_header_break_if(nir_if *br_if, nir_def *idx_phi, nir_def *limit)
{
   if (!match_ige(br_if->condition.ssa, idx_phi, limit))
      return false;
   nir_block *b_then = single_block_list(&br_if->then_list);
   nir_block *b_else = single_block_list(&br_if->else_list);
   return block_is_only_break(b_then) && block_is_empty(b_else);
}

static bool
match_bcsel_or(nir_def *def, nir_def *a, nir_def *b)
{
   nir_instr *instr = nir_def_instr(def);
   if (instr->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   if (alu->op == nir_op_ior) {
      return (alu->src[0].src.ssa == a && alu->src[1].src.ssa == b) ||
             (alu->src[0].src.ssa == b && alu->src[1].src.ssa == a);
   }
   if (alu->op == nir_op_bcsel) {
      bool t = false;
      if (match_const_bool(alu->src[1].src.ssa, &t) && t) {
         return (alu->src[0].src.ssa == a && alu->src[2].src.ssa == b) ||
                (alu->src[0].src.ssa == b && alu->src[2].src.ssa == a);
      }
   }
   return false;
}

static bool
match_inner_rem_loop(nir_loop *rem_loop, nir_def *init_j, nir_def *init_sorted,
                     nir_def *n_def, nir_def *lid_def, nir_def *i_def,
                     uint16_t rec_base_dw, uint16_t rec_stride_dw,
                     nir_def **out_sorted_phi)
{
   if (nir_loop_has_continue_construct(rem_loop))
      return false;
   nir_block *hdr = nir_loop_first_block(rem_loop);
   nir_block *latch = nir_loop_last_block(rem_loop);
   nir_cf_node *pre_node = nir_cf_node_prev(&rem_loop->cf_node);
   if (!pre_node || pre_node->type != nir_cf_node_block)
      return false;
   nir_block *pre = nir_cf_node_as_block(pre_node);

   nir_def *j_phi = NULL, *s_phi = NULL;
   nir_def *j_back = NULL, *s_back = NULL;
   unsigned n_phis = 0;
   nir_foreach_phi(phi, hdr) {
      n_phis++;
      nir_def *from_pre = NULL, *from_latch = NULL;
      nir_foreach_phi_src(ps, phi) {
         if (ps->pred == pre)
            from_pre = ps->src.ssa;
         else if (ps->pred == latch)
            from_latch = ps->src.ssa;
         else
            return false;
      }
      if (!from_pre || !from_latch)
         return false;
      if (phi->def.bit_size == 32 && from_pre == init_j) {
         j_phi = &phi->def;
         j_back = from_latch;
      } else if (phi->def.bit_size == 1 && from_pre == init_sorted) {
         s_phi = &phi->def;
         s_back = from_latch;
      } else {
         return false;
      }
   }
   if (n_phis != 2 || !j_phi || !s_phi)
      return false;

   nir_cf_node *n_br = nir_cf_node_next(&hdr->cf_node);
   if (!n_br || n_br->type != nir_cf_node_if)
      return false;
   if (!match_header_break_if(nir_cf_node_as_if(n_br), j_phi, n_def))
      return false;

   nir_cf_node *n_b1 = nir_cf_node_next(n_br);
   if (!n_b1 || n_b1->type != nir_cf_node_block)
      return false;
   nir_cf_node *n_pred = nir_cf_node_next(n_b1);
   if (!n_pred || n_pred->type != nir_cf_node_if)
      return false;
   nir_def *pred_phi = NULL;
   if (!match_pred_check_if(nir_cf_node_as_if(n_pred), s_phi, lid_def, j_phi,
                            rec_base_dw, rec_stride_dw, 0, &pred_phi))
      return false;

   nir_cf_node *n_mid = nir_cf_node_next(n_pred);
   if (!n_mid || n_mid->type != nir_cf_node_block)
      return false;
   nir_block *b_mid = nir_cf_node_as_block(n_mid);
   nir_def *s_next = match_sorted_update(b_mid, pred_phi, s_phi);
   if (!s_next || s_next != s_back)
      return false;

   nir_def *sw_cond = find_swap_cond_in_block(b_mid, lid_def, i_def, j_phi,
                                              rec_base_dw, rec_stride_dw, 0);
   if (!sw_cond)
      return false;

   nir_cf_node *n_sw = nir_cf_node_next(n_mid);
   if (!n_sw || n_sw->type != nir_cf_node_if)
      return false;
   if (!match_swap_if(nir_cf_node_as_if(n_sw), sw_cond, lid_def, i_def, j_phi,
                      rec_base_dw, rec_stride_dw, 0))
      return false;

   nir_cf_node *n_latch = nir_cf_node_next(n_sw);
   if (!n_latch || n_latch != &latch->cf_node ||
       nir_cf_node_next(n_latch) != NULL)
      return false;
   if (!match_iadd_const(j_back, j_phi, 1))
      return false;

   *out_sorted_phi = s_phi;
   return true;
}

static bool
match_inner_unroll8_loop(nir_loop *u_loop, nir_def *init_j, nir_def *n_unroll,
                         nir_def *lid_def, nir_def *i_def,
                         uint16_t rec_base_dw, uint16_t rec_stride_dw,
                         nir_def **out_j_phi, nir_def **out_sorted_phi)
{
   if (nir_loop_has_continue_construct(u_loop))
      return false;
   nir_block *hdr = nir_loop_first_block(u_loop);
   nir_block *latch = nir_loop_last_block(u_loop);
   nir_cf_node *pre_node = nir_cf_node_prev(&u_loop->cf_node);
   if (!pre_node || pre_node->type != nir_cf_node_block)
      return false;
   nir_block *pre = nir_cf_node_as_block(pre_node);

   nir_def *j_phi = NULL, *s_phi = NULL;
   nir_def *j_back = NULL, *s_back = NULL;
   unsigned n_phis = 0;
   nir_foreach_phi(phi, hdr) {
      n_phis++;
      nir_def *from_pre = NULL, *from_latch = NULL;
      nir_foreach_phi_src(ps, phi) {
         if (ps->pred == pre)
            from_pre = ps->src.ssa;
         else if (ps->pred == latch)
            from_latch = ps->src.ssa;
         else
            return false;
      }
      if (!from_pre || !from_latch)
         return false;
      bool init_t = false;
      if (phi->def.bit_size == 32 && from_pre == init_j) {
         j_phi = &phi->def;
         j_back = from_latch;
      } else if (phi->def.bit_size == 1 &&
                 match_const_bool(from_pre, &init_t) && init_t) {
         s_phi = &phi->def;
         s_back = from_latch;
      } else {
         return false;
      }
   }
   if (n_phis != 2 || !j_phi || !s_phi)
      return false;

   nir_cf_node *n_br = nir_cf_node_next(&hdr->cf_node);
   if (!n_br || n_br->type != nir_cf_node_if)
      return false;
   if (!match_header_break_if(nir_cf_node_as_if(n_br), j_phi, n_unroll))
      return false;

   /* Initial predecessor check on (j - 1, j). */
   nir_cf_node *n_b1 = nir_cf_node_next(n_br);
   if (!n_b1 || n_b1->type != nir_cf_node_block)
      return false;
   nir_cf_node *n_pred0 = nir_cf_node_next(n_b1);
   if (!n_pred0 || n_pred0->type != nir_cf_node_if)
      return false;
   nir_def *pred0_phi = NULL;
   if (!match_pred_check_if(nir_cf_node_as_if(n_pred0), s_phi, lid_def, j_phi,
                            rec_base_dw, rec_stride_dw, 0, &pred0_phi))
      return false;

   nir_cf_node *cur = nir_cf_node_next(n_pred0);
   if (!cur || cur->type != nir_cf_node_block)
      return false;
   nir_def *cur_s =
      match_sorted_update(nir_cf_node_as_block(cur), pred0_phi, s_phi);
   if (!cur_s)
      return false;

   /* 7 combined swap(i, j + u) + pred(j + u, j + u + 1) stages (u = 0..6). */
   for (int u = 0; u < 7; u++) {
      nir_block *b_pre = nir_cf_node_as_block(cur);
      nir_def *sw_cond = find_swap_cond_in_block(b_pre, lid_def, i_def, j_phi,
                                                 rec_base_dw, rec_stride_dw, u);
      if (!sw_cond)
         return false;

      nir_cf_node *n_outer_if = nir_cf_node_next(cur);
      if (!n_outer_if || n_outer_if->type != nir_cf_node_if)
         return false;
      nir_if *outer_if = nir_cf_node_as_if(n_outer_if);
      if (!match_bcsel_or(outer_if->condition.ssa, sw_cond, cur_s))
         return false;
      nir_block *b_outer_else = single_block_list(&outer_if->else_list);
      if (!block_is_empty(b_outer_else))
         return false;

      /* Inside outer_if->then_list: empty block -> swap_if -> empty block ->
       * pred_if(j + u + 1) -> merge block with inner phi. */
      nir_cf_node *t0 = exec_node_data(
         nir_cf_node, exec_list_get_head(&outer_if->then_list), node);
      if (!t0 || t0->type != nir_cf_node_block)
         return false;
      nir_cf_node *t_sw = nir_cf_node_next(t0);
      if (!t_sw || t_sw->type != nir_cf_node_if)
         return false;
      if (!match_swap_if(nir_cf_node_as_if(t_sw), sw_cond, lid_def, i_def,
                         j_phi, rec_base_dw, rec_stride_dw, u))
         return false;
      nir_cf_node *t_mid = nir_cf_node_next(t_sw);
      if (!t_mid || t_mid->type != nir_cf_node_block)
         return false;
      nir_cf_node *t_pred = nir_cf_node_next(t_mid);
      if (!t_pred || t_pred->type != nir_cf_node_if)
         return false;
      nir_def *inner_pred_phi = NULL;
      if (!match_pred_check_if(nir_cf_node_as_if(t_pred), cur_s, lid_def, j_phi,
                               rec_base_dw, rec_stride_dw, u + 1,
                               &inner_pred_phi))
         return false;
      nir_cf_node *t_end = nir_cf_node_next(t_pred);
      if (!t_end || t_end->type != nir_cf_node_block ||
          nir_cf_node_next(t_end) != NULL)
         return false;
      nir_block *b_outer_then_end = nir_cf_node_as_block(t_end);

      /* Block after outer_if merges inner_pred_phi with false. */
      cur = nir_cf_node_next(n_outer_if);
      if (!cur || cur->type != nir_cf_node_block)
         return false;
      nir_block *b_after = nir_cf_node_as_block(cur);
      nir_def *outer_phi = NULL;
      nir_foreach_phi(phi, b_after) {
         if (outer_phi)
            return false;
         nir_def *from_t = NULL, *from_e = NULL;
         nir_foreach_phi_src(ps, phi) {
            if (ps->pred == b_outer_then_end)
               from_t = ps->src.ssa;
            else if (ps->pred == b_outer_else)
               from_e = ps->src.ssa;
            else
               return false;
         }
         bool eb = true;
         if (from_t != inner_pred_phi || !from_e ||
             !match_const_bool(from_e, &eb) || eb)
            return false;
         outer_phi = &phi->def;
      }
      if (!outer_phi)
         return false;
      cur_s = match_sorted_update(b_after, outer_phi, cur_s);
      if (!cur_s)
         return false;
   }

   if (cur_s != s_back)
      return false;

   /* Step 7: swap(i, j + 7) then j_next = j + 8. */
   nir_def *sw7 = find_swap_cond_in_block(nir_cf_node_as_block(cur), lid_def,
                                          i_def, j_phi, rec_base_dw,
                                          rec_stride_dw, 7);
   if (!sw7)
      return false;
   nir_cf_node *n_sw7 = nir_cf_node_next(cur);
   if (!n_sw7 || n_sw7->type != nir_cf_node_if)
      return false;
   if (!match_swap_if(nir_cf_node_as_if(n_sw7), sw7, lid_def, i_def, j_phi,
                      rec_base_dw, rec_stride_dw, 7))
      return false;

   nir_cf_node *n_latch = nir_cf_node_next(n_sw7);
   if (!n_latch || n_latch != &latch->cf_node ||
       nir_cf_node_next(n_latch) != NULL)
      return false;
   if (!match_iadd_const(j_back, j_phi, 8))
      return false;

   *out_j_phi = j_phi;
   *out_sorted_phi = s_phi;
   return true;
}

static bool
loop_has_only_valid_ops_and_no_escapes(nir_loop *outer_loop)
{
   nir_foreach_block_in_cf_node(block, &outer_loop->cf_node) {
      nir_foreach_instr(instr, block) {
         switch (instr->type) {
         case nir_instr_type_alu:
         case nir_instr_type_load_const:
         case nir_instr_type_phi:
         case nir_instr_type_undef:
            break;
         case nir_instr_type_jump:
            if (nir_instr_as_jump(instr)->type != nir_jump_break)
               return false;
            break;
         case nir_instr_type_intrinsic:
            if (!is_plain_shared_load(instr, 2, 32) &&
                !is_plain_shared_store_uvec2(instr))
               return false;
            break;
         default:
            return false;
         }

         nir_def *def = nir_instr_def(instr);
         if (!def)
            continue;
         nir_foreach_use(src, def) {
            if (!cf_node_contains_block(&outer_loop->cf_node,
                                        nir_src_use_instr(src)->block))
               return false;
         }
         nir_foreach_if_use(src, def) {
            if (!cf_node_contains_node(&outer_loop->cf_node,
                                       &nir_src_use_if(src)->cf_node))
               return false;
         }
      }
   }
   return true;
}

static bool
match_guard_cond(nir_def *cond, nir_block *pre_block, nir_def **lid_out,
                 nir_def **enable_out)
{
   nir_instr *instr = nir_def_instr(cond);
   if (instr->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *alu = nir_instr_as_alu(instr);

   /* Plain lid.x == 0 */
   if (alu->op == nir_op_ieq) {
      uint32_t zero = 1;
      if (match_lid_comp(alu->src[0].src.ssa, alu->src[0].swizzle[0], 0,
                         lid_out) &&
          match_const_u32(alu->src[1].src.ssa, alu->src[1].swizzle[0], &zero) &&
          zero == 0) {
         *enable_out = NULL;
         return true;
      }
      if (match_lid_comp(alu->src[1].src.ssa, alu->src[1].swizzle[0], 0,
                         lid_out) &&
          match_const_u32(alu->src[0].src.ssa, alu->src[0].swizzle[0], &zero) &&
          zero == 0) {
         *enable_out = NULL;
         return true;
      }
      return false;
   }

   /* Uniformly enabled: bcsel(lid.x == 0, enable, false) or iand(lid.x == 0, enable) */
   nir_def *a = NULL, *b = NULL;
   if (alu->op == nir_op_bcsel) {
      bool f = true;
      if (!match_const_bool(alu->src[2].src.ssa, &f) || f)
         return false;
      a = alu->src[0].src.ssa;
      b = alu->src[1].src.ssa;
   } else if (alu->op == nir_op_iand) {
      a = alu->src[0].src.ssa;
      b = alu->src[1].src.ssa;
   } else {
      return false;
   }

   nir_def *dummy = NULL;
   if (match_guard_cond(a, pre_block, lid_out, &dummy) && dummy == NULL &&
       !b->divergent && nir_block_dominates(nir_def_block(b), pre_block)) {
      *enable_out = b;
      return true;
   }
   if (match_guard_cond(b, pre_block, lid_out, &dummy) && dummy == NULL &&
       !a->divergent && nir_block_dominates(nir_def_block(a), pre_block)) {
      *enable_out = a;
      return true;
   }
   return false;
}

static bool
pre_block_has_clean_phase_barrier(nir_block *pre_block)
{
   bool seen_barrier = false;
   nir_foreach_instr_reverse(instr, pre_block) {
      if (agx_nir_is_shared_phase_barrier(instr)) {
         seen_barrier = true;
         break;
      }
      if (instr->type == nir_instr_type_call ||
          instr->type == nir_instr_type_cmat_call ||
          instr->type == nir_instr_type_jump)
         return false;
      if (instr->type == nir_instr_type_intrinsic) {
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         switch (intr->intrinsic) {
         case nir_intrinsic_load_preamble:
         case nir_intrinsic_load_local_invocation_id:
         case nir_intrinsic_load_workgroup_id:
         case nir_intrinsic_load_global_invocation_id:
            break;
         default:
            return false;
         }
      }
   }
   return seen_barrier;
}

static bool
match_exchange_sort_if(nir_shader *nir, nir_if *guard_if,
                       struct sort_match *out)
{
   nir_cf_node *prev = nir_cf_node_prev(&guard_if->cf_node);
   if (!prev || prev->type != nir_cf_node_block)
      return false;
   nir_block *pre_block = nir_cf_node_as_block(prev);
   if (!pre_block_has_clean_phase_barrier(pre_block))
      return false;

   if (!block_is_empty(single_block_list(&guard_if->else_list)))
      return false;

   nir_def *lid_def = NULL;
   nir_def *enable_cond = NULL;
   if (!match_guard_cond(guard_if->condition.ssa, pre_block, &lid_def,
                         &enable_cond))
      return false;
   if (!lid_def || !nir_block_dominates(nir_def_block(lid_def), pre_block))
      return false;

   nir_block *b_entry = nir_if_first_then_block(guard_if);
   nir_cf_node *n_outer = nir_cf_node_next(&b_entry->cf_node);
   if (!n_outer || n_outer->type != nir_cf_node_loop)
      return false;
   nir_loop *outer_loop = nir_cf_node_as_loop(n_outer);
   if (nir_loop_has_continue_construct(outer_loop))
      return false;

   /* Entry block inside guard_if must load the row counter with no stores or
    * other memory/sync effects, then compute n = imin(count, 32). */
   nir_intrinsic_instr *count_load = NULL;
   nir_def *n_def = NULL;
   nir_def *n_unroll_def = NULL;
   nir_foreach_instr(instr, b_entry) {
      if (instr->type == nir_instr_type_intrinsic) {
         if (!is_plain_shared_load(instr, 1, 32) || count_load)
            return false;
         count_load = nir_instr_as_intrinsic(instr);
      } else if (instr->type != nir_instr_type_alu &&
                 instr->type != nir_instr_type_load_const &&
                 instr->type != nir_instr_type_undef) {
         return false;
      }
   }
   if (!count_load)
      return false;

   struct affine_dw cnt_a;
   if (!eval_shared_intrinsic_dw(count_load, lid_def, NULL, &cnt_a) ||
       cnt_a.cy != 1 || cnt_a.ci != 0)
      return false;

   /* Find n = imin(count, 32) */
   nir_foreach_instr(instr, b_entry) {
      if (instr->type != nir_instr_type_alu)
         continue;
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      if (alu->op != nir_op_imin)
         continue;
      uint32_t k = 0;
      if ((alu->src[0].src.ssa == &count_load->def &&
           match_const_u32(alu->src[1].src.ssa, alu->src[1].swizzle[0], &k) &&
           k == 32) ||
          (alu->src[1].src.ssa == &count_load->def &&
           match_const_u32(alu->src[0].src.ssa, alu->src[0].swizzle[0], &k) &&
           k == 32)) {
         n_def = &alu->def;
         break;
      }
   }
   if (!n_def)
      return false;

   /* Optional unroll-8 limit: bcsel(ige(count, 0x80000007), n - 7, 0x80000000) */
   nir_foreach_instr(instr, b_entry) {
      if (instr->type != nir_instr_type_alu)
         continue;
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      if (alu->op != nir_op_bcsel)
         continue;
      uint32_t min_i32 = 0;
      if (!match_const_u32(alu->src[2].src.ssa, alu->src[2].swizzle[0],
                           &min_i32) ||
          min_i32 != 0x80000000u)
         continue;
      if (!match_iadd_const(alu->src[1].src.ssa, n_def, 0xfffffff9u))
         continue;
      nir_instr *ci = nir_def_instr(alu->src[0].src.ssa);
      if (ci->type != nir_instr_type_alu)
         continue;
      nir_alu_instr *calu = nir_instr_as_alu(ci);
      uint32_t thr = 0;
      if (calu->op == nir_op_ige &&
          calu->src[0].src.ssa == &count_load->def &&
          match_const_u32(calu->src[1].src.ssa, calu->src[1].swizzle[0],
                          &thr) &&
          thr == 0x80000007u) {
         n_unroll_def = &alu->def;
         break;
      }
   }

   if (!loop_has_only_valid_ops_and_no_escapes(outer_loop))
      return false;

   /* Match outer header: single phi i = phi(0, i + 1), break on ige(i, n). */
   nir_block *o_hdr = nir_loop_first_block(outer_loop);
   nir_block *o_latch = nir_loop_last_block(outer_loop);
   nir_def *i_phi = NULL, *i_back = NULL;
   unsigned o_phis = 0;
   nir_foreach_phi(phi, o_hdr) {
      o_phis++;
      nir_def *from_pre = NULL, *from_latch = NULL;
      nir_foreach_phi_src(ps, phi) {
         if (ps->pred == b_entry)
            from_pre = ps->src.ssa;
         else if (ps->pred == o_latch)
            from_latch = ps->src.ssa;
         else
            return false;
      }
      uint32_t z = 1;
      if (!from_pre || !from_latch || phi->def.bit_size != 32 ||
          !match_const_u32(from_pre, 0, &z) || z != 0)
         return false;
      i_phi = &phi->def;
      i_back = from_latch;
   }
   if (o_phis != 1 || !i_phi || !match_iadd_const(i_back, i_phi, 1))
      return false;

   nir_cf_node *n_obr = nir_cf_node_next(&o_hdr->cf_node);
   if (!n_obr || n_obr->type != nir_cf_node_if)
      return false;
   if (!match_header_break_if(nir_cf_node_as_if(n_obr), i_phi, n_def))
      return false;

   nir_cf_node *n_o_mid = nir_cf_node_next(n_obr);
   if (!n_o_mid || n_o_mid->type != nir_cf_node_block)
      return false;

   /* Infer record layout from the outer-exit load R[i] in the block after the
    * inner loop(s). */
   nir_cf_node *n_inner1 = nir_cf_node_next(n_o_mid);
   if (!n_inner1 || n_inner1->type != nir_cf_node_loop)
      return false;
   nir_cf_node *n_after_inner1 = nir_cf_node_next(n_inner1);
   if (!n_after_inner1 || n_after_inner1->type != nir_cf_node_block)
      return false;

   nir_loop *unroll_loop = NULL;
   nir_loop *rem_loop = NULL;
   nir_block *b_o_exit = NULL;

   nir_cf_node *n_maybe_rem = nir_cf_node_next(n_after_inner1);
   if (n_maybe_rem && n_maybe_rem->type == nir_cf_node_loop) {
      /* Unrolled-8 + scalar remainder form. */
      if (!n_unroll_def || !block_is_empty(nir_cf_node_as_block(n_after_inner1)))
         return false;
      unroll_loop = nir_cf_node_as_loop(n_inner1);
      rem_loop = nir_cf_node_as_loop(n_maybe_rem);
      nir_cf_node *n_ex = nir_cf_node_next(n_maybe_rem);
      if (!n_ex || n_ex->type != nir_cf_node_block)
         return false;
      b_o_exit = nir_cf_node_as_block(n_ex);
   } else {
      /* Pure scalar inner loop form. */
      rem_loop = nir_cf_node_as_loop(n_inner1);
      b_o_exit = nir_cf_node_as_block(n_after_inner1);
   }

   /* Deduce rec_base_dw and rec_stride_dw from R[i] load in b_o_exit. */
   nir_intrinsic_instr *exit_load = NULL;
   nir_foreach_instr(instr, b_o_exit) {
      if (is_plain_shared_load(instr, 2, 32)) {
         if (exit_load)
            return false;
         exit_load = nir_instr_as_intrinsic(instr);
      }
   }
   if (!exit_load)
      return false;
   struct affine_dw rec_a;
   if (!eval_shared_intrinsic_dw(exit_load, lid_def, i_phi, &rec_a) ||
       rec_a.cy != 2)
      return false;

   const uint32_t wg_y = nir->info.workgroup_size[1];
   const uint16_t rec_stride_dw = (uint16_t)(2u * wg_y);
   if (rec_a.ci != rec_stride_dw)
      return false;

   /* Prove counter and record ranges are disjoint and within shared_size. */
   const uint32_t cnt_lo = (uint32_t)cnt_a.c * 4u;
   const uint32_t cnt_hi = cnt_lo + wg_y * 4u;
   const uint32_t rec_lo = (uint32_t)rec_a.c * 4u;
   const uint32_t rec_hi = rec_lo + 32u * (uint32_t)rec_stride_dw * 4u;
   if (cnt_hi > nir->info.shared_size || rec_hi > nir->info.shared_size)
      return false;
   if (!(cnt_hi <= rec_lo || rec_hi <= cnt_lo))
      return false;

   nir_def *rem_init_j = i_back;
   nir_def *rem_init_s = NULL;
   if (unroll_loop) {
      if (!match_inner_unroll8_loop(unroll_loop, i_back, n_unroll_def, lid_def,
                                    i_phi, rec_a.c, rec_stride_dw, &rem_init_j,
                                    &rem_init_s))
         return false;
   } else {
      /* Find const true in b_entry / b_o_mid for pure scalar form. */
      nir_block *r_hdr = nir_loop_first_block(rem_loop);
      nir_block *r_pre = nir_cf_node_as_block(n_o_mid);
      nir_foreach_phi(phi, r_hdr) {
         if (phi->def.bit_size == 1) {
            nir_foreach_phi_src(ps, phi) {
               bool tv = false;
               if (ps->pred == r_pre && match_const_bool(ps->src.ssa, &tv) &&
                   tv)
                  rem_init_s = ps->src.ssa;
            }
         }
      }
      if (!rem_init_s)
         return false;
   }

   nir_def *final_sorted = NULL;
   if (!match_inner_rem_loop(rem_loop, rem_init_j, rem_init_s, n_def, lid_def,
                             i_phi, rec_a.c, rec_stride_dw, &final_sorted))
      return false;

   /* Verify outer early-exit: if (R[i].y == 0 || final_sorted) break; */
   nir_cf_node *n_oexit_if = nir_cf_node_next(&b_o_exit->cf_node);
   if (!n_oexit_if || n_oexit_if->type != nir_cf_node_if)
      return false;
   nir_if *oexit_if = nir_cf_node_as_if(n_oexit_if);
   if (!block_is_only_break(single_block_list(&oexit_if->then_list)) ||
       !block_is_empty(single_block_list(&oexit_if->else_list)))
      return false;

   nir_cf_node *n_o_tail = nir_cf_node_next(n_oexit_if);
   if (!n_o_tail || n_o_tail != &o_latch->cf_node ||
       nir_cf_node_next(n_o_tail) != NULL || !block_is_empty(o_latch))
      return false;

   nir_def *eq_zero = NULL;
   nir_foreach_instr(instr, b_o_exit) {
      if (instr->type != nir_instr_type_alu)
         continue;
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      if (alu->op != nir_op_ieq)
         continue;
      uint32_t z = 1;
      if (alu->src[0].src.ssa == &exit_load->def &&
          alu->src[0].swizzle[0] == 1 &&
          match_const_u32(alu->src[1].src.ssa, alu->src[1].swizzle[0], &z) &&
          z == 0) {
         eq_zero = &alu->def;
      } else if (alu->src[1].src.ssa == &exit_load->def &&
                 alu->src[1].swizzle[0] == 1 &&
                 match_const_u32(alu->src[0].src.ssa, alu->src[0].swizzle[0],
                                 &z) &&
                 z == 0) {
         eq_zero = &alu->def;
      }
   }
   if (!eq_zero || !match_bcsel_or(oexit_if->condition.ssa, eq_zero,
                                   final_sorted))
      return false;

   *out = (struct sort_match){
      .guard_if = guard_if,
      .outer_loop = outer_loop,
      .lid_def = lid_def,
      .enable_cond = enable_cond,
      .count_base_dw = cnt_a.c,
      .rec_base_dw = rec_a.c,
      .rec_stride_dw = rec_stride_dw,
      .max_len = 32,
   };
   return true;
}

static nir_def *
build_rec_addr_u16(nir_builder *b, nir_def *y, nir_def *idx,
                   uint16_t rec_base_dw, uint16_t rec_stride_dw)
{
   nir_def *y_dw = nir_ishl_imm(b, y, 1);
   nir_def *i_dw = nir_imul_imm(b, idx, rec_stride_dw);
   nir_def *dw = nir_iadd_imm(b, nir_iadd(b, i_dw, y_dw), rec_base_dw);
   return nir_u2u16(b, dw);
}

static void
load_rec_guarded(nir_builder *b, nir_def *y, nir_def *idx, nir_def *nn,
                 uint16_t rec_base_dw, uint16_t rec_stride_dw,
                 nir_def *cond_extra, nir_def **out_x, nir_def **out_y)
{
   nir_def *in_range = nir_ult(b, idx, nn);
   if (cond_extra)
      in_range = nir_iand(b, cond_extra, in_range);
   nir_push_if(b, in_range);
   nir_def *addr = build_rec_addr_u16(b, y, idx, rec_base_dw, rec_stride_dw);
   nir_def *rec = nir_load_shared(b, 2, 32, addr, .base = 0,
                                  .access = ACCESS_CAN_SPECULATE,
                                  .align_mul = 8, .align_offset = 0);
   nir_def *rx = nir_channel(b, rec, 0);
   nir_def *ry = nir_channel(b, rec, 1);
   nir_push_else(b, NULL);
   nir_def *z = nir_imm_int(b, 0);
   nir_pop_if(b, NULL);
   *out_x = nir_if_phi(b, rx, z);
   *out_y = nir_if_phi(b, ry, z);
}

static void
emit_wg_shared_barrier(nir_builder *b)
{
   nir_barrier(b, .execution_scope = SCOPE_WORKGROUP,
               .memory_scope = SCOPE_WORKGROUP,
               .memory_semantics = NIR_MEMORY_ACQ_REL,
               .memory_modes = nir_var_mem_shared);
}

static void
emit_diag16_adapt(nir_function_impl *impl, const struct sort_match *m)
{
   nir_builder b = nir_builder_at(nir_before_cf_node(&m->guard_if->cf_node));

   if (m->enable_cond)
      nir_push_if(&b, m->enable_cond);

   nir_def *q = nir_channel(&b, m->lid_def, 0);
   nir_def *y = nir_channel(&b, m->lid_def, 1);
   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *one = nir_imm_int(&b, 1);

   /* Read row count and clamp signed int to [0, 32]. */
   nir_def *cnt_addr = nir_u2u16(&b, nir_iadd_imm(&b, y, m->count_base_dw));
   nir_def *count = nir_load_shared(&b, 1, 32, cnt_addr, .base = 0,
                                    .access = ACCESS_CAN_SPECULATE,
                                    .align_mul = 4, .align_offset = 0);
   nir_def *nn =
      nir_imax(&b, nir_imin(&b, count, nir_imm_int(&b, m->max_len)), zero);

   /* Guarded preloads (zero speculative OOB reads; invalid right-padded with 0). */
   nir_def *iX = nir_iadd_imm(&b, nir_ishl_imm(&b, q, 1), 1);
   nir_def *iY = nir_iadd_imm(&b, nir_ishl_imm(&b, q, 1), 2);
   nir_def *q_is_0 = nir_ieq_imm(&b, q, 0);
   nir_def *q_gt_0 = nir_ine_imm(&b, q, 0);
   nir_def *q_is_15 = nir_ieq_imm(&b, q, 15);

   nir_def *Xx, *Xy, *Yx, *Yy, *A0x, *A0y;
   load_rec_guarded(&b, y, iX, nn, m->rec_base_dw, m->rec_stride_dw, NULL, &Xx,
                    &Xy);
   load_rec_guarded(&b, y, iY, nn, m->rec_base_dw, m->rec_stride_dw, NULL, &Yx,
                    &Yy);
   load_rec_guarded(&b, y, zero, nn, m->rec_base_dw, m->rec_stride_dw, q_is_0,
                    &A0x, &A0y);

   /* Strictly intra-row 1-step parallel already_sorted check. */
   nir_def *prev_Y_key = nir_shuffle_up(&b, Yy, one);
   nir_def *u0 =
      nir_iand(&b, nir_iand(&b, q_is_0, nir_ult(&b, one, nn)),
               nir_ult(&b, A0y, Xy));
   nir_def *u1 = nir_iand(&b, nir_ult(&b, iY, nn), nir_ult(&b, Xy, Yy));
   nir_def *u2 =
      nir_iand(&b, nir_iand(&b, q_gt_0, nir_ult(&b, iX, nn)),
               nir_ult(&b, prev_Y_key, Xy));
   nir_def *uns = nir_b2i32(&b, nir_ior(&b, nir_ior(&b, u0, u1), u2));
   uns = nir_ior(&b, uns, nir_shuffle_xor(&b, uns, nir_imm_int(&b, 1)));
   uns = nir_ior(&b, uns, nir_shuffle_xor(&b, uns, nir_imm_int(&b, 2)));
   uns = nir_ior(&b, uns, nir_shuffle_xor(&b, uns, nir_imm_int(&b, 4)));
   uns = nir_ior(&b, uns, nir_shuffle_xor(&b, uns, nir_imm_int(&b, 8)));

   nir_def *need_sort =
      nir_iand(&b, nir_ine_imm(&b, uns, 0), nir_ult(&b, one, nn));
   nir_def *m_even = nir_iand_imm(&b, nir_iadd_imm(&b, nn, 1), ~1u);
   nir_def *M_row = nir_bcsel(&b, need_sort, m_even, zero);
   nir_def *M_sg =
      nir_umax(&b, M_row, nir_shuffle_xor(&b, M_row, nir_imm_int(&b, 16)));
   nir_def *H_row = nir_ushr_imm(&b, M_row, 1);

   nir_variable *v_Ax = nir_local_variable_create(impl, glsl_uint_type(), "Ax");
   nir_variable *v_Ay = nir_local_variable_create(impl, glsl_uint_type(), "Ay");
   nir_variable *v_Bx = nir_local_variable_create(impl, glsl_uint_type(), "Bx");
   nir_variable *v_By = nir_local_variable_create(impl, glsl_uint_type(), "By");
   nir_variable *v_oex =
      nir_local_variable_create(impl, glsl_uint_type(), "oex");
   nir_variable *v_oey =
      nir_local_variable_create(impl, glsl_uint_type(), "oey");
   nir_variable *v_oox =
      nir_local_variable_create(impl, glsl_uint_type(), "oox");
   nir_variable *v_ooy =
      nir_local_variable_create(impl, glsl_uint_type(), "ooy");
   nir_variable *v_olx =
      nir_local_variable_create(impl, glsl_uint_type(), "olx");
   nir_variable *v_oly =
      nir_local_variable_create(impl, glsl_uint_type(), "oly");
   nir_variable *v_k = nir_local_variable_create(impl, glsl_uint_type(), "k");

   nir_store_var(&b, v_Ax, A0x, 1);
   nir_store_var(&b, v_Ay, A0y, 1);
   nir_store_var(&b, v_Bx, zero, 1);
   nir_store_var(&b, v_By, zero, 1);
   nir_store_var(&b, v_oex, zero, 1);
   nir_store_var(&b, v_oey, zero, 1);
   nir_store_var(&b, v_oox, zero, 1);
   nir_store_var(&b, v_ooy, zero, 1);
   nir_store_var(&b, v_olx, zero, 1);
   nir_store_var(&b, v_oly, zero, 1);
   nir_store_var(&b, v_k, zero, 1);

   /* Uniform subgroup systolic loop (exact diagonal schedule s = i + j). */
   nir_push_if(&b, nir_ine_imm(&b, M_sg, 0));
   {
      nir_def *k_end = nir_iadd_imm(&b, M_sg, -1);
      nir_def *row_active = nir_ine_imm(&b, M_row, 0);
      nir_def *m_m2 = nir_iadd_imm(&b, M_row, -2);
      nir_def *m_m3 = nir_iadd_imm(&b, M_row, -3);
      nir_def *q_lt_H = nir_ult(&b, q, H_row);
      nir_def *qp1_lt_H = nir_ult(&b, nir_iadd_imm(&b, q, 1), H_row);

      nir_push_loop(&b);
      {
         nir_def *k = nir_load_var(&b, v_k);
         nir_push_if(&b, nir_uge(&b, k, k_end));
         nir_jump(&b, nir_jump_break);
         nir_pop_if(&b, NULL);

         nir_def *Ax = nir_load_var(&b, v_Ax);
         nir_def *Ay = nir_load_var(&b, v_Ay);
         nir_def *Bx = nir_load_var(&b, v_Bx);
         nir_def *By = nir_load_var(&b, v_By);

         nir_def *k_eq_q = nir_ieq(&b, k, q);
         nir_def *rhs1x = nir_bcsel(&b, k_eq_q, Xx, Bx);
         nir_def *rhs1y = nir_bcsel(&b, k_eq_q, Xy, By);
         nir_def *sw1 = nir_ult(&b, Ay, rhs1y);
         nir_def *Wx = nir_bcsel(&b, sw1, rhs1x, Ax);
         nir_def *Wy = nir_bcsel(&b, sw1, rhs1y, Ay);
         nir_def *Lx = nir_bcsel(&b, sw1, Ax, rhs1x);
         nir_def *Ly = nir_bcsel(&b, sw1, Ay, rhs1y);

         /* Mask q==15 after shuffle_down to forbid any cross-row bleed. */
         nir_def *Ldx = nir_bcsel(&b, q_is_15, zero, nir_shuffle_down(&b, Lx, one));
         nir_def *Ldy = nir_bcsel(&b, q_is_15, zero, nir_shuffle_down(&b, Ly, one));

         nir_def *rhs2x = nir_bcsel(&b, k_eq_q, Yx, Ldx);
         nir_def *rhs2y = nir_bcsel(&b, k_eq_q, Yy, Ldy);
         nir_def *sw2 = nir_ult(&b, Wy, rhs2y);
         nir_def *Ex = nir_bcsel(&b, sw2, rhs2x, Wx);
         nir_def *Ey = nir_bcsel(&b, sw2, rhs2y, Wy);
         nir_def *Dx = nir_bcsel(&b, sw2, Wx, rhs2x);
         nir_def *Dy = nir_bcsel(&b, sw2, Wy, rhs2y);

         nir_def *Eux = nir_shuffle_up(&b, Ex, one);
         nir_def *Euy = nir_shuffle_up(&b, Ey, one);

         nir_def *kq = nir_iadd(&b, k, q);
         nir_def *cap_e =
            nir_iand(&b, row_active, nir_iand(&b, q_lt_H, nir_ieq(&b, kq, m_m2)));
         nir_def *cap_o =
            nir_iand(&b, row_active, nir_iand(&b, qp1_lt_H, nir_ieq(&b, kq, m_m3)));
         nir_def *cap_l =
            nir_iand(&b, row_active, nir_iand(&b, q_is_0, nir_ieq(&b, k, m_m2)));

         nir_store_var(&b, v_oex, nir_bcsel(&b, cap_e, Wx, nir_load_var(&b, v_oex)), 1);
         nir_store_var(&b, v_oey, nir_bcsel(&b, cap_e, Wy, nir_load_var(&b, v_oey)), 1);
         nir_store_var(&b, v_oox, nir_bcsel(&b, cap_o, Ex, nir_load_var(&b, v_oox)), 1);
         nir_store_var(&b, v_ooy, nir_bcsel(&b, cap_o, Ey, nir_load_var(&b, v_ooy)), 1);
         nir_store_var(&b, v_olx, nir_bcsel(&b, cap_l, Lx, nir_load_var(&b, v_olx)), 1);
         nir_store_var(&b, v_oly, nir_bcsel(&b, cap_l, Ly, nir_load_var(&b, v_oly)), 1);

         nir_store_var(&b, v_Ax, nir_bcsel(&b, q_is_0, Lx, Eux), 1);
         nir_store_var(&b, v_Ay, nir_bcsel(&b, q_is_0, Ly, Euy), 1);
         nir_store_var(&b, v_Bx, Dx, 1);
         nir_store_var(&b, v_By, Dy, 1);
         nir_store_var(&b, v_k, nir_iadd_imm(&b, k, 1), 1);
      }
      nir_pop_loop(&b, NULL);
   }
   nir_pop_if(&b, NULL);

   /* Uniform barrier: all lanes done reading inputs before output stores. */
   emit_wg_shared_barrier(&b);

   nir_push_if(&b, nir_ine_imm(&b, M_row, 0));
   {
      nir_def *q2 = nir_ishl_imm(&b, q, 1);
      nir_def *idx_e = nir_isub(&b, nir_iadd_imm(&b, M_row, -2), q2);
      nir_push_if(&b, nir_iand(&b, nir_ult(&b, q, H_row), nir_ult(&b, idx_e, nn)));
      {
         nir_def *val = nir_vec2(&b, nir_load_var(&b, v_oex), nir_load_var(&b, v_oey));
         nir_def *addr =
            build_rec_addr_u16(&b, y, idx_e, m->rec_base_dw, m->rec_stride_dw);
         nir_store_shared(&b, val, addr, .base = 0, .write_mask = 0x3,
                          .access = ACCESS_CAN_SPECULATE, .align_mul = 8,
                          .align_offset = 0);
      }
      nir_pop_if(&b, NULL);

      nir_def *idx_o = nir_isub(&b, nir_iadd_imm(&b, M_row, -3), q2);
      nir_push_if(&b, nir_iand(&b, nir_ult(&b, nir_iadd_imm(&b, q, 1), H_row),
                               nir_ult(&b, idx_o, nn)));
      {
         nir_def *val = nir_vec2(&b, nir_load_var(&b, v_oox), nir_load_var(&b, v_ooy));
         nir_def *addr =
            build_rec_addr_u16(&b, y, idx_o, m->rec_base_dw, m->rec_stride_dw);
         nir_store_shared(&b, val, addr, .base = 0, .write_mask = 0x3,
                          .access = ACCESS_CAN_SPECULATE, .align_mul = 8,
                          .align_offset = 0);
      }
      nir_pop_if(&b, NULL);

      nir_def *idx_l = nir_iadd_imm(&b, M_row, -1);
      nir_push_if(&b, nir_iand(&b, q_is_0, nir_ult(&b, idx_l, nn)));
      {
         nir_def *val = nir_vec2(&b, nir_load_var(&b, v_olx), nir_load_var(&b, v_oly));
         nir_def *addr =
            build_rec_addr_u16(&b, y, idx_l, m->rec_base_dw, m->rec_stride_dw);
         nir_store_shared(&b, val, addr, .base = 0, .write_mask = 0x3,
                          .access = ACCESS_CAN_SPECULATE, .align_mul = 8,
                          .align_offset = 0);
      }
      nir_pop_if(&b, NULL);
   }
   nir_pop_if(&b, NULL);

   /* Uniform barrier before the original single-lane tail executes. */
   emit_wg_shared_barrier(&b);

   if (m->enable_cond)
      nir_pop_if(&b, NULL);

   /* Remove only the original serial sort loop; preserve guard_if and its tail. */
   nir_cf_node_remove(&m->outer_loop->cf_node);
}

static bool
shader_has_early_exit(nir_function_impl *impl)
{
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_jump &&
             nir_instr_as_jump(instr)->type == nir_jump_return)
            return true;
         if (instr->type == nir_instr_type_call ||
             instr->type == nir_instr_type_cmat_call)
            return true;
         if (instr->type == nir_instr_type_intrinsic) {
            switch (nir_instr_as_intrinsic(instr)->intrinsic) {
            case nir_intrinsic_demote:
            case nir_intrinsic_demote_if:
            case nir_intrinsic_terminate:
            case nir_intrinsic_terminate_if:
               return true;
            default:
               break;
            }
         }
      }
   }
   return false;
}

bool
agx_nir_opt_shared_exchange_sort(nir_shader *nir)
{
   if (nir->info.stage != MESA_SHADER_COMPUTE || nir->info.internal ||
       nir->info.workgroup_size_variable || !nir->info.shared_element_index_agx)
      return false;

   /* Require 16-lane rows paired cleanly across 32-lane subgroups. */
   if (nir->info.workgroup_size[0] != 16 ||
       nir->info.workgroup_size[1] < 2 ||
       (nir->info.workgroup_size[1] % 2) != 0 ||
       nir->info.workgroup_size[2] != 1)
      return false;

   if (nir->info.min_subgroup_size != 32 || nir->info.max_subgroup_size != 32 ||
       (nir->info.api_subgroup_size != 0 && nir->info.api_subgroup_size != 32))
      return false;

   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   if (shader_has_early_exit(impl))
      return false;

   nir_metadata_require(impl, nir_metadata_dominance | nir_metadata_instr_index);
   nir_divergence_analysis(nir);

   bool any_progress = false;
   bool round_progress;
   do {
      round_progress = false;
      foreach_list_typed(nir_cf_node, node, node, &impl->body) {
         if (node->type != nir_cf_node_if)
            continue;
         struct sort_match m;
         if (match_exchange_sort_if(nir, nir_cf_node_as_if(node), &m)) {
            emit_diag16_adapt(impl, &m);
            nir_lower_vars_to_ssa(nir);
            nir_opt_dce(nir);
            nir_metadata_require(impl, nir_metadata_dominance |
                                          nir_metadata_instr_index);
            nir_divergence_analysis(nir);
            any_progress = true;
            round_progress = true;
            break;
         }
      }
   } while (round_progress);

   if (any_progress)
      nir_progress(true, impl, nir_metadata_none);
   return any_progress;
}
