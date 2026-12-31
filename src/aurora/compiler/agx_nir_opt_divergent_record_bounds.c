/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <stdlib.h>
#include <string.h>

#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_control_flow.h"
#include "util/hash_table.h"
#include "util/set.h"
#include "util/u_dynarray.h"
#include "util/u_math.h"
#include "agx_nir.h"
#include "nir.h"

/*
 * Divergent multi-record dynamic buffer-bounds versioning + AGX3 immediate
 * byte-offset folding.
 *
 * Under VK_EXT_robustness2 (robustBufferAccess2), graphics shaders that read
 * multiple dynamically-indexed fixed-size records from the same buffer in
 * straight-line code (e.g. multi-bone skeletal skinning reading 4, 8, or 16
 * 48-byte 3x4 matrices via divergent per-vertex bone indices) emit per-row
 * `iadd(root_k, +16/+32)`, `usub_sat(size, off)`, and per-component
 * `bounds_agx(load.c, 4*(c+1), rem)`. Because each record has a distinct
 * divergent `root_k` in a non-loop block, single-base coarse dynamic bounds
 * cannot coalesce them.
 *
 * For a cluster of K records R_0 .. R_{K-1} sharing `(ptr, size)` and record
 * byte span `S` (`1 <= S <= 32768`) in the same pure straight-line segment:
 *
 *   limit    = usub_sat(size, S - 1)
 *   max_root = umax(root_0, ..., root_{K-1})
 *   all_ok   = ult(max_root, limit)
 *
 * Proof:
 *   - If `size < S`, `limit == 0`, so `ult(max_root, 0)` is always false.
 *   - If `size >= S`, `limit == size - S + 1 >= 1`, so
 *     `max_root < limit` <=> `(uint64_t)max_root + S <= (uint64_t)size`.
 *   - Thus for every record `k` and every load at `(uint32_t)(root_k + delta)`
 *     with `delta + imm_end <= S` (and `imm_end >= 1`):
 *       (uint64_t)root_k + delta < (uint64_t)root_k + delta + imm_end <= size <= UINT32_MAX
 *     which proves BOTH:
 *       1. `root_k + delta` does not wrap 32 bits, so `delta` folds directly
 *          into AGX3's signed 16-bit `memory_byte_offset` with index `root_k`;
 *       2. `usub_sat(size, root_k + delta) >= imm_end`, so every matched
 *          `bounds_agx` unconditionally returns the loaded component.
 *
 * The pass wraps the contiguous pure slice `[start .. end]` — choosing `end`
 * past the last record's bounds checks to minimize live-out scalars (e.g., 12
 * blended matrix scalars or 3 transformed position scalars instead of 12*K
 * raw components) — in `if (all_ok) { fast } else { slow }`. The fast path
 * drops `bounds_agx`, folds `+delta` into `memory_byte_offset`, and clears
 * `ACCESS_CAN_SPECULATE` on folded loads; the slow path preserves the exact
 * original instructions for bit-exact robustBufferAccess2 semantics including
 * 32-bit offset wrap and partial-record OOB zeroing.
 */

#define DIV_REC_MAX_RECORDS_DEFAULT     8u
#define DIV_REC_MIN_BOUNDS              12u
#define DIV_REC_COMPUTE_MIN_BOUNDS      4u
#define DIV_REC_COMPUTE_MIN_LT_BOUNDS   3u
#define DIV_REC_COMPUTE_MIN_LT_DELTAS   2u
#define DIV_REC_COMPUTE_GAP_BOUNDS      18u
#define DIV_REC_COMPUTE_GAP_LT          40u
#define DIV_REC_MAX_GROUPS              2u
#define DIV_REC_MAX_SPAN_BYTES          32768u
#define DIV_REC_MAX_LIVE_OUT_SCALARS    16u
#define DIV_REC_MAX_SLICE_INSTRS        512u
#define DIV_REC_MAX_FORWARD_WALK        96u
#define DIV_REC_MAX_HOIST_DEPTH         12u
#define DIV_REC_MAX_HOIST_INSTRS        64u
#define DIV_REC_MAX_CLONED_TOTAL        2048u
#define DIV_REC_MAX_CLONED_MEGAKERNEL   8192u
#define DIV_REC_MAX_TRANSFORMS          16u
#define DIV_REC_MAX_TRANSFORMS_MEGA     160u

struct rec_bounds {
   nir_alu_instr *alu;
   uint32_t imm_end;
};

struct rec_load {
   nir_intrinsic_instr *load;
   nir_alu_instr *rem;
   nir_def *ptr;
   nir_scalar size_sc;
   nir_def *root;
   uint32_t delta;        /* additional byte offset to fold into load base */
   int16_t existing_off;  /* existing memory_byte_offset on load */
   uint32_t need_span;    /* required bytes from root */
   unsigned purity_epoch;
   unsigned load_idx;
   unsigned start_idx;    /* min(load_idx, delta_add_idx) in epoch */
   unsigned last_bounds_idx;
   bool is_lt;            /* true for bounds_lt_agx, false for bounds_agx */
   struct rec_bounds bounds[8];
   unsigned num_bounds;
};

struct dyn_record {
   nir_def *ptr;
   nir_scalar size_sc;
   nir_def *root;
   unsigned purity_epoch;
   unsigned first_idx;
   unsigned last_idx;
   uint32_t span;
   unsigned num_bounds;
   bool is_lt;
   struct util_dynarray loads; /* struct rec_load * */
};

static bool
is_general_load_preamble_instr(const nir_instr *instr)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;
   const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   return intr->intrinsic == nir_intrinsic_load_preamble &&
          nir_intrinsic_preamble_class(intr) == nir_preamble_class_general;
}

/* Strict whitelist of side-effect-free, non-convergent instructions allowed
 * inside the versioned slice between records. Derivatives (`ddx`/`ddy`) and
 * subgroup ops are intrinsics and are rejected by the intrinsic whitelist. */
static bool
is_pure_between_records(const nir_instr *instr)
{
   switch (instr->type) {
   case nir_instr_type_load_const:
   case nir_instr_type_undef:
   case nir_instr_type_alu:
      return true;
   case nir_instr_type_intrinsic: {
      const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      switch (intr->intrinsic) {
      case nir_intrinsic_load_preamble:
      case nir_intrinsic_load_vertex_id:
      case nir_intrinsic_load_vertex_id_zero_base:
      case nir_intrinsic_load_instance_id:
      case nir_intrinsic_load_base_vertex:
      case nir_intrinsic_load_base_instance:
      case nir_intrinsic_load_draw_id:
         return true;
      case nir_intrinsic_load_agx: {
         const unsigned acc = nir_intrinsic_access(intr);
         return (acc & ACCESS_NON_WRITEABLE) &&
                (acc & ACCESS_CAN_REORDER) &&
                (acc & ACCESS_CAN_SPECULATE) &&
                !(acc & ACCESS_VOLATILE);
      }
      case nir_intrinsic_load_constant_agx:
      case nir_intrinsic_load_global_constant: {
         const unsigned acc = nir_intrinsic_access(intr);
         return (acc & ACCESS_CAN_SPECULATE) && !(acc & ACCESS_VOLATILE);
      }
      default:
         return false;
      }
   }
   default:
      return false;
   }
}

/* Stricter whitelist when walking forward past the last record to minimize
 * live-out scalars: never duplicate unrelated memory loads. */
static bool
is_pure_post_record_alu(const nir_instr *instr)
{
   switch (instr->type) {
   case nir_instr_type_load_const:
   case nir_instr_type_undef:
   case nir_instr_type_alu:
      return true;
   case nir_instr_type_intrinsic:
      return is_general_load_preamble_instr(instr);
   default:
      return false;
   }
}

static bool
is_hoistable_addr_alu_op(nir_op op)
{
   switch (op) {
   case nir_op_mov:
   case nir_op_iadd:
   case nir_op_isub:
   case nir_op_imul:
   case nir_op_amul:
   case nir_op_umul24:
   case nir_op_imadshl_agx:
   case nir_op_imsubshl_agx:
   case nir_op_ishl:
   case nir_op_ushr:
   case nir_op_ishr:
   case nir_op_iand:
   case nir_op_ior:
   case nir_op_ixor:
   case nir_op_ubfe:
   case nir_op_ibfe:
   case nir_op_bcsel:
   case nir_op_umin:
   case nir_op_umax:
   case nir_op_u2u32:
   case nir_op_i2i32:
   case nir_op_u2u16:
   case nir_op_i2i16:
   case nir_op_unpack_32_2x16_split_x:
   case nir_op_unpack_32_2x16_split_y:
   case nir_op_pack_64_2x32_split:
   case nir_op_bitfield_select:
   case nir_op_ieq:
   case nir_op_ine:
   case nir_op_ult:
   case nir_op_uge:
      return true;
   default:
      return false;
   }
}

/* Decompose `off` as `iadd(root, delta)` with `1 <= delta <= INT16_MAX`, or
 * return `(off, 0)` otherwise. */
static void
decompose_add_delta(nir_def *off, nir_def **root_out, uint32_t *delta_out)
{
   *root_out = off;
   *delta_out = 0;

   nir_instr *def_instr = nir_def_instr(off);
   if (def_instr->type != nir_instr_type_alu)
      return;

   nir_alu_instr *alu = nir_instr_as_alu(def_instr);
   if (alu->op != nir_op_iadd || alu->def.bit_size != 32 ||
       alu->def.num_components != 1)
      return;

   for (unsigned i = 0; i < 2; i++) {
      if (!nir_src_is_const(alu->src[i].src))
         continue;
      const uint32_t c = nir_alu_src_as_uint(alu->src[i]);
      if (c == 0 || c > (uint32_t)INT16_MAX)
         continue;
      nir_scalar other = nir_scalar_chase_movs(
         nir_scalar_resolved(alu->src[1 - i].src.ssa,
                             alu->src[1 - i].swizzle[0]));
      if (other.def->bit_size == 32 && other.def->num_components == 1 &&
          other.comp == 0 && !nir_def_is_const(other.def)) {
         *root_out = other.def;
         *delta_out = c;
         return;
      }
   }
}

static bool
record_bounds_use(nir_alu_instr *c, const nir_src *use, nir_def *load_off,
                  int16_t existing_off, nir_alu_instr **rem_io,
                  bool *is_lt_io, struct rec_bounds *bounds,
                  unsigned max_bounds, unsigned *num_bounds_io,
                  uint32_t *max_imm_end_io, unsigned *last_bounds_idx_io)
{
   if (c->def.bit_size != 32 || c->def.num_components != 1 ||
       use != &c->src[0].src)
      return false;

   uint32_t imm = 0;
   nir_alu_instr *cur_rem = NULL;
   bool op_is_lt = false;

   if (c->op == nir_op_bounds_agx) {
      if (*num_bounds_io > 0 && *is_lt_io)
         return false;
      if (!nir_src_is_const(c->src[1].src))
         return false;
      imm = nir_alu_src_as_uint(c->src[1]);
      if (imm == 0 || imm > 255u)
         return false;

      nir_scalar rem_sc = nir_scalar_chase_movs(
         nir_scalar_resolved(c->src[2].src.ssa, c->src[2].swizzle[0]));
      if (rem_sc.comp != 0 || !nir_scalar_is_alu(rem_sc))
         return false;

      cur_rem = nir_def_as_alu(rem_sc.def);
      if (cur_rem->op != nir_op_usub_sat || cur_rem->def.bit_size != 32 ||
          cur_rem->def.num_components != 1)
         return false;
      op_is_lt = false;
   } else if (c->op == nir_op_bounds_lt_agx) {
      if (existing_off != 0 || (*num_bounds_io > 0 && !*is_lt_io))
         return false;

      nir_scalar lt_off = nir_scalar_chase_movs(
         nir_scalar_resolved(c->src[1].src.ssa, c->src[1].swizzle[0]));
      if (lt_off.comp != 0 || lt_off.def != load_off)
         return false;

      nir_scalar rem_sc = nir_scalar_chase_movs(
         nir_scalar_resolved(c->src[2].src.ssa, c->src[2].swizzle[0]));
      if (rem_sc.comp != 0 || !nir_scalar_is_alu(rem_sc))
         return false;

      cur_rem = nir_def_as_alu(rem_sc.def);
      if (cur_rem->op != nir_op_usub_sat || cur_rem->def.bit_size != 32 ||
          cur_rem->def.num_components != 1 ||
          !nir_src_is_const(cur_rem->src[1].src))
         return false;

      const uint32_t k = nir_alu_src_as_uint(cur_rem->src[1]);
      if (k >= DIV_REC_MAX_SPAN_BYTES)
         return false;
      imm = k + 1u;
      op_is_lt = true;
   } else {
      return false;
   }

   if (!*rem_io)
      *rem_io = cur_rem;
   else if (*rem_io != cur_rem)
      return false;

   if (*num_bounds_io >= max_bounds)
      return false;

   *is_lt_io = op_is_lt;
   bounds[(*num_bounds_io)++] = (struct rec_bounds){
      .alu = c,
      .imm_end = imm,
   };
   *max_imm_end_io = MAX2(*max_imm_end_io, imm);
   *last_bounds_idx_io = MAX2(*last_bounds_idx_io, c->instr.index);
   return true;
}

static bool
match_rec_load(nir_intrinsic_instr *load, nir_block *block,
               const unsigned *epoch_by_idx, struct rec_load *out)
{
   if (load->intrinsic != nir_intrinsic_load_agx)
      return false;

   if (load->def.bit_size != 32 || load->def.num_components < 1 ||
       load->def.num_components > 4)
      return false;

   if (load->src[0].ssa->bit_size != 64 || load->src[0].ssa->num_components != 1 ||
       load->src[1].ssa->bit_size != 32 || load->src[1].ssa->num_components != 1)
      return false;

   const unsigned acc = nir_intrinsic_access(load);
   const unsigned req =
      ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER | ACCESS_CAN_SPECULATE;
   if ((acc & req) != req || (acc & ACCESS_VOLATILE))
      return false;

   if (nir_intrinsic_format(load) != PIPE_FORMAT_R32_UINT ||
       nir_intrinsic_sign_extend(load))
      return false;

   const uint32_t base = nir_intrinsic_base(load);
   if ((base & ~AGX_NIR_MEMORY_BYTE_OFFSET_MASK) != AGX_NIR_MEMORY_INDEX_BYTES)
      return false;

   const int16_t existing_off =
      (int16_t)(base >> AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT);
   if (existing_off < 0)
      return false;

   nir_scalar off_sc = nir_scalar_chase_movs(nir_get_scalar(load->src[1].ssa, 0));
   if (off_sc.comp != 0 || off_sc.def->bit_size != 32 ||
       off_sc.def->num_components != 1 || nir_def_is_const(off_sc.def))
      return false;
   nir_def *off = off_sc.def;

   const unsigned load_idx = load->instr.index;
   const unsigned load_epoch = epoch_by_idx[load_idx];

   nir_alu_instr *rem = NULL;
   bool is_lt = false;
   unsigned num_bounds = 0;
   uint32_t max_imm_end = 0;
   unsigned last_bounds_idx = load_idx;
   struct rec_bounds bounds[8];

   nir_foreach_use_including_if(use, &load->def) {
      if (nir_src_is_if(use))
         return false;
      nir_instr *ui = nir_src_use_instr(use);
      if (ui->block != block || ui->type != nir_instr_type_alu)
         return false;
      if (epoch_by_idx[ui->index] != load_epoch)
         return false;

      nir_alu_instr *c = nir_instr_as_alu(ui);
      if (c->op == nir_op_bounds_agx || c->op == nir_op_bounds_lt_agx) {
         if (!record_bounds_use(c, use, off, existing_off, &rem, &is_lt, bounds,
                                ARRAY_SIZE(bounds), &num_bounds, &max_imm_end,
                                &last_bounds_idx))
            return false;
      } else if (c->op == nir_op_mov && c->def.num_components == 1 &&
                 c->def.bit_size == 32) {
         bool saw_use = false;
         nir_foreach_use_including_if(muse, &c->def) {
            saw_use = true;
            if (nir_src_is_if(muse))
               return false;
            nir_instr *mui = nir_src_use_instr(muse);
            if (mui->block != block || mui->type != nir_instr_type_alu ||
                epoch_by_idx[mui->index] != load_epoch)
               return false;
            if (!record_bounds_use(nir_instr_as_alu(mui), muse, off,
                                   existing_off, &rem, &is_lt, bounds,
                                   ARRAY_SIZE(bounds), &num_bounds,
                                   &max_imm_end, &last_bounds_idx))
               return false;
         }
         if (!saw_use)
            return false;
      } else {
         return false;
      }
   }

   if (num_bounds == 0 || !rem)
      return false;

   nir_scalar size_sc =
      nir_scalar_resolved(rem->src[0].src.ssa, rem->src[0].swizzle[0]);
   if (size_sc.def->bit_size != 32)
      return false;

   nir_def *root = off;
   uint32_t delta = 0;
   uint32_t need_span = 0;

   if (is_lt) {
      /* bounds_lt_agx(load, off, usub_sat(size, k)) with off = root + delta:
       * under ult(root, usub_sat(size, span - 1)) with span >= delta + k + 1,
       * size >= delta + k + 1 > k and root + delta < size - k = usub_sat(size, k)
       * without 32-bit wrap. */
      decompose_add_delta(off, &root, &delta);
      const uint64_t span64 = (uint64_t)delta + max_imm_end;
      if (span64 == 0 || span64 > DIV_REC_MAX_SPAN_BYTES)
         return false;
      need_span = (uint32_t)span64;
   } else {
      nir_scalar rem_off_sc = nir_scalar_chase_movs(
         nir_scalar_resolved(rem->src[1].src.ssa, rem->src[1].swizzle[0]));
      if (rem_off_sc.comp != 0 || rem_off_sc.def->bit_size != 32 ||
          rem_off_sc.def->num_components != 1)
         return false;
      nir_def *rem_off = rem_off_sc.def;

      if (existing_off == 0) {
         decompose_add_delta(off, &root, &delta);
         if (rem_off == off) {
            /* Unfolded: rem = usub_sat(size, root + delta). */
            need_span = delta + max_imm_end;
         } else if (delta > 0 && rem_off == root) {
            /* Already-folded bounds check: rem = usub_sat(size, root). */
            need_span = MAX2(max_imm_end, delta + 1u);
         } else {
            return false;
         }
      } else {
         /* Already-folded load_agx(ptr, root) + existing_off: require rem to
          * check against root directly or against root + rem_delta (when
          * agx_nir_share_bounds() factored a non-zero struct base offset
          * rem_delta <= existing_off into usub_sat(size, root + rem_delta)).
          * Cover both rem_delta + max_imm_end (so every bounds_agx passes
          * without 32-bit wrap in root + rem_delta) and the full unspeculated
          * load extent [existing_off, existing_off + 4 * num_components). */
         nir_def *rem_root = rem_off;
         uint32_t rem_delta = 0;
         if (rem_off != off)
            decompose_add_delta(rem_off, &rem_root, &rem_delta);
         if (rem_root != off || rem_delta > (uint32_t)existing_off)
            return false;

         const uint64_t end64 = (uint64_t)rem_delta + max_imm_end;
         if (end64 <= (uint32_t)existing_off)
            return false;

         const uint64_t load_end64 =
            (uint64_t)existing_off + load->def.num_components * 4u;
         const uint64_t need64 = MAX2(end64, load_end64);
         if (need64 > DIV_REC_MAX_SPAN_BYTES)
            return false;

         root = off;
         delta = 0;
         need_span = (uint32_t)need64;
      }
   }

   if (need_span == 0 || need_span > DIV_REC_MAX_SPAN_BYTES)
      return false;

   /* Target divergent dynamic record indices; uniform indices are handled by
    * agx_nir_opt_coarse_dynamic_bounds(). */
   if (!root->divergent)
      return false;

   /* Do not pull a shared `rem` usub_sat into start_idx here; evaluate_cluster
    * pulls it in only when every use of `rem` lies inside the cluster. */
   unsigned start_idx = load_idx;
   if (delta > 0) {
      nir_instr *add_instr = nir_def_instr(off);
      if (add_instr->block == block &&
          epoch_by_idx[add_instr->index] == load_epoch)
         start_idx = MIN2(start_idx, add_instr->index);
   }

   *out = (struct rec_load){
      .load = load,
      .rem = rem,
      .ptr = load->src[0].ssa,
      .size_sc = size_sc,
      .root = root,
      .delta = delta,
      .existing_off = existing_off,
      .need_span = need_span,
      .purity_epoch = load_epoch,
      .load_idx = load_idx,
      .start_idx = start_idx,
      .last_bounds_idx = last_bounds_idx,
      .is_lt = is_lt,
      .num_bounds = num_bounds,
   };
   memcpy(out->bounds, bounds, sizeof(bounds[0]) * num_bounds);
   return true;
}

static int
dyn_record_cmp(const void *pa, const void *pb)
{
   const struct dyn_record *a = *(const struct dyn_record *const *)pa;
   const struct dyn_record *b = *(const struct dyn_record *const *)pb;
   if (a->first_idx != b->first_idx)
      return a->first_idx < b->first_idx ? -1 : 1;
   return a->last_idx < b->last_idx ? -1 : (a->last_idx > b->last_idx ? 1 : 0);
}

static int
instr_idx_cmp(const void *pa, const void *pb)
{
   const nir_instr *a = *(const nir_instr *const *)pa;
   const nir_instr *b = *(const nir_instr *const *)pb;
   return a->index < b->index ? -1 : (a->index > b->index ? 1 : 0);
}

/* Recursively collect pure integer address / descriptor instructions in `block`
 * with index >= `start_idx` needed to materialize `def` before `start_idx`. */
static bool
collect_hoist_tree(nir_def *def, nir_block *block, unsigned start_idx,
                   const struct set *forbidden, struct set *hoist_set,
                   struct util_dynarray *hoist_list, unsigned depth)
{
   if (depth > DIV_REC_MAX_HOIST_DEPTH)
      return false;

   nir_instr *I = nir_def_instr(def);
   if (I->block != block)
      return nir_block_dominates(I->block, block);
   if (I->index < start_idx)
      return true;
   if (_mesa_set_search(hoist_set, I))
      return true;
   if (_mesa_set_search(forbidden, I))
      return false;
   if (util_dynarray_num_elements(hoist_list, nir_instr *) >=
       DIV_REC_MAX_HOIST_INSTRS)
      return false;

   if (I->type == nir_instr_type_load_const ||
       is_general_load_preamble_instr(I)) {
      /* Zero SSA inputs; safe to hoist directly. */
   } else if (I->type == nir_instr_type_alu) {
      nir_alu_instr *alu = nir_instr_as_alu(I);
      if (alu->def.num_components != 1 || !is_hoistable_addr_alu_op(alu->op))
         return false;
      const unsigned nsrc = nir_op_infos[alu->op].num_inputs;
      for (unsigned i = 0; i < nsrc; i++) {
         if (!collect_hoist_tree(alu->src[i].src.ssa, block, start_idx,
                                 forbidden, hoist_set, hoist_list, depth + 1))
            return false;
      }
   } else if (I->type == nir_instr_type_intrinsic) {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(I);
      if (intr->intrinsic != nir_intrinsic_load_constant_agx &&
          intr->intrinsic != nir_intrinsic_load_global_constant)
         return false;
      const unsigned acc = nir_intrinsic_access(intr);
      if (!(acc & ACCESS_CAN_SPECULATE) || (acc & ACCESS_VOLATILE))
         return false;
      const unsigned nsrc = nir_intrinsic_infos[intr->intrinsic].num_srcs;
      for (unsigned i = 0; i < nsrc; i++) {
         if (!collect_hoist_tree(intr->src[i].ssa, block, start_idx, forbidden,
                                 hoist_set, hoist_list, depth + 1))
            return false;
      }
   } else {
      return false;
   }

   _mesa_set_add(hoist_set, I);
   util_dynarray_append(hoist_list, I);
   return true;
}

static bool
src_outside_cf_node(const nir_src *src, const nir_cf_node *target)
{
   const nir_cf_node *cur =
      nir_src_is_if(src) ? &nir_src_use_if(src)->cf_node
                         : &nir_src_use_instr(src)->block->cf_node;
   for (; cur; cur = cur->parent) {
      if (cur == target)
         return false;
   }
   return true;
}

static bool
use_outside_range(const nir_src *use, nir_block *block, unsigned start_idx,
                  unsigned end_idx, const struct set *hoist_set)
{
   if (nir_src_is_if(use))
      return true;
   nir_instr *ui = nir_src_use_instr(use);
   if (ui->block != block)
      return true;
   if (ui->index < start_idx || ui->index > end_idx)
      return true;
   if (_mesa_set_search(hoist_set, ui))
      return true;
   return false;
}

/* Compute exact live-out scalar count for `[start_idx .. end_idx]` excluding
 * instructions in `hoist_set` and any trivial `load_const`/`undef`/
 * `load_preamble` instructions (which are hoisted before the `if` rather than
 * becoming join PHIs). */
static unsigned
count_live_out_scalars(nir_instr **block_instrs, nir_block *block,
                       unsigned start_idx, unsigned end_idx,
                       const struct set *hoist_set)
{
   unsigned live = 0;
   for (unsigned idx = start_idx; idx <= end_idx; idx++) {
      nir_instr *I = block_instrs[idx];
      if (_mesa_set_search(hoist_set, I))
         continue;
      if (I->type == nir_instr_type_load_const ||
          I->type == nir_instr_type_undef ||
          is_general_load_preamble_instr(I))
         continue;

      nir_def *def = nir_instr_def(I);
      if (!def)
         continue;

      bool escapes = false;
      nir_foreach_use_including_if(use, def) {
         if (use_outside_range(use, block, start_idx, end_idx, hoist_set)) {
            escapes = true;
            break;
         }
      }
      if (escapes)
         live += def->num_components * DIV_ROUND_UP(def->bit_size, 32u);
   }
   return live;
}

struct cluster_group {
   nir_def *ptr;
   nir_scalar size_sc;
   uint32_t span;
   struct util_dynarray records; /* struct dyn_record * */
};

struct cluster_plan {
   nir_block *block;
   unsigned num_groups;
   struct cluster_group groups[DIV_REC_MAX_GROUPS];
   unsigned start_idx;
   unsigned end_idx;
   unsigned live_outs;
   unsigned num_bounds;
   unsigned slice_instrs;
   struct util_dynarray hoist_list; /* nir_instr * */
   struct set *hoist_set;
};

static bool
cond_checks_size(nir_scalar cond, nir_scalar size_sc, unsigned depth)
{
   if (depth > 4 || !nir_scalar_is_alu(cond))
      return false;

   const nir_op op = nir_scalar_alu_op(cond);
   if (op == nir_op_iand) {
      return cond_checks_size(nir_scalar_chase_alu_src(cond, 0), size_sc,
                              depth + 1) ||
             cond_checks_size(nir_scalar_chase_alu_src(cond, 1), size_sc,
                              depth + 1);
   }
   if (op != nir_op_ult)
      return false;

   nir_scalar rhs = nir_scalar_chase_movs(nir_scalar_chase_alu_src(cond, 1));
   if (nir_scalar_equal(rhs, size_sc))
      return true;
   return nir_scalar_is_alu(rhs) &&
          nir_scalar_alu_op(rhs) == nir_op_usub_sat &&
          nir_scalar_equal(
             nir_scalar_chase_movs(nir_scalar_chase_alu_src(rhs, 0)), size_sc);
}

static bool
block_in_bounds_guard_else(nir_block *block, nir_scalar size_sc)
{
   for (nir_cf_node *node = &block->cf_node; node->parent; node = node->parent) {
      if (node->parent->type != nir_cf_node_if)
         continue;
      nir_if *nif = nir_cf_node_as_if(node->parent);
      bool in_else = false;
      foreach_list_typed(nir_cf_node, en, node, &nif->else_list) {
         if (en == node) {
            in_else = true;
            break;
         }
      }
      if (!in_else)
         continue;

      nir_scalar cond = nir_scalar_resolved(nif->condition.ssa, 0);
      if (cond_checks_size(cond, size_sc, 0))
         return true;
   }
   return false;
}

static bool
evaluate_cluster_groups(nir_block *block, nir_instr **block_instrs,
                        unsigned num_instrs, const unsigned *epoch_by_idx,
                        struct dyn_record **const group_recs[DIV_REC_MAX_GROUPS],
                        const unsigned group_num_recs[DIV_REC_MAX_GROUPS],
                        unsigned num_groups, bool is_compute,
                        unsigned cloned_budget, void *mem_ctx,
                        struct cluster_plan *plan)
{
   if (num_groups == 0 || num_groups > DIV_REC_MAX_GROUPS)
      return false;

   unsigned start_idx = num_instrs;
   unsigned min_end_idx = 0;
   unsigned total_bounds = 0;
   unsigned total_loads = 0;
   unsigned total_lt_bounds = 0;
   unsigned total_foldable_deltas = 0;
   unsigned total_recs = 0;
   const unsigned epoch = group_recs[0][0]->purity_epoch;

   for (unsigned gi = 0; gi < num_groups; gi++) {
      const unsigned n = group_num_recs[gi];
      if (n == 0)
         return false;
      struct dyn_record **recs = group_recs[gi];
      const uint32_t span = recs[0]->span;

      /* Do not re-version the fallback slow path of an enclosing bounds guard
       * checking the same buffer size. */
      if (block_in_bounds_guard_else(block, recs[0]->size_sc))
         return false;

      for (unsigned i = 0; i < n; i++) {
         if (recs[i]->span != span || recs[i]->purity_epoch != epoch)
            return false;
         start_idx = MIN2(start_idx, recs[i]->first_idx);
         min_end_idx = MAX2(min_end_idx, recs[i]->last_idx);
         total_bounds += recs[i]->num_bounds;
         total_recs++;
         util_dynarray_foreach(&recs[i]->loads, struct rec_load *, lp) {
            const struct rec_load *rl = *lp;
            total_loads++;
            if (rl->is_lt) {
               total_lt_bounds += rl->num_bounds;
               if (rl->delta > 0)
                  total_foldable_deltas++;
            }
         }
      }
   }

   if (!is_compute) {
      if (total_bounds < DIV_REC_MIN_BOUNDS)
         return false;
      /* Reject if there is only a single record with a single load (no offset
       * folding or multi-row sharing). */
      if (total_recs == 1 && total_loads < 2)
         return false;
   } else {
      const bool ok_general =
         total_bounds >= DIV_REC_COMPUTE_MIN_BOUNDS && total_loads >= 2;
      const bool ok_lt_vec =
         total_lt_bounds >= DIV_REC_COMPUTE_MIN_LT_BOUNDS &&
         total_foldable_deltas >= DIV_REC_COMPUTE_MIN_LT_DELTAS;
      if (!ok_general && !ok_lt_vec)
         return false;
   }

   /* Pull a `rem` usub_sat before start_idx into the slice ONLY when every use
    * of `rem` belongs to this cluster's matched bounds (so fast-path DCE drops
    * private remainders while shared block-wide remainders stay hoisted). */
   struct set *matched_bounds = _mesa_pointer_set_create(mem_ctx);
   for (unsigned gi = 0; gi < num_groups; gi++) {
      for (unsigned i = 0; i < group_num_recs[gi]; i++) {
         util_dynarray_foreach(&group_recs[gi][i]->loads, struct rec_load *, lp) {
            const struct rec_load *rl = *lp;
            for (unsigned b = 0; b < rl->num_bounds; b++)
               _mesa_set_add(matched_bounds, &rl->bounds[b].alu->instr);
         }
      }
   }
   for (unsigned gi = 0; gi < num_groups; gi++) {
      for (unsigned i = 0; i < group_num_recs[gi]; i++) {
         util_dynarray_foreach(&group_recs[gi][i]->loads, struct rec_load *, lp) {
            const struct rec_load *rl = *lp;
            nir_alu_instr *rem = rl->rem;
            if (rem->instr.block != block ||
                epoch_by_idx[rem->instr.index] != epoch ||
                rem->instr.index >= start_idx)
               continue;
            bool private_rem = true;
            nir_foreach_use_including_if(u, &rem->def) {
               if (nir_src_is_if(u) ||
                   !_mesa_set_search(matched_bounds, nir_src_use_instr(u))) {
                  private_rem = false;
                  break;
               }
            }
            if (private_rem)
               start_idx = MIN2(start_idx, rem->instr.index);
         }
      }
   }

   /* Verify every instruction in [start_idx .. min_end_idx] is in the same
    * pure epoch (meaning is_pure_between_records() held for all of them). */
   for (unsigned idx = start_idx; idx <= min_end_idx; idx++) {
      if (epoch_by_idx[idx] != epoch || !is_pure_between_records(block_instrs[idx]))
         return false;
   }

   /* Forbidden set: never hoist matched loads, rem usub_sats, bounds ops,
    * or start_instr itself. */
   struct set *forbidden = _mesa_pointer_set_create(mem_ctx);
   _mesa_set_add(forbidden, block_instrs[start_idx]);
   for (unsigned gi = 0; gi < num_groups; gi++) {
      for (unsigned i = 0; i < group_num_recs[gi]; i++) {
         util_dynarray_foreach(&group_recs[gi][i]->loads, struct rec_load *, lp) {
            struct rec_load *rl = *lp;
            _mesa_set_add(forbidden, &rl->load->instr);
            _mesa_set_add(forbidden, &rl->rem->instr);
            for (unsigned b = 0; b < rl->num_bounds; b++)
               _mesa_set_add(forbidden, &rl->bounds[b].alu->instr);
         }
      }
   }

   struct set *hoist_set = _mesa_pointer_set_create(mem_ctx);
   struct util_dynarray hoist_list;
   util_dynarray_init(&hoist_list, mem_ctx);

   for (unsigned gi = 0; gi < num_groups; gi++) {
      struct dyn_record **recs = group_recs[gi];
      if (!collect_hoist_tree(recs[0]->ptr, block, start_idx, forbidden,
                              hoist_set, &hoist_list, 0) ||
          !collect_hoist_tree(recs[0]->size_sc.def, block, start_idx, forbidden,
                              hoist_set, &hoist_list, 0))
         return false;

      for (unsigned i = 0; i < group_num_recs[gi]; i++) {
         if (!collect_hoist_tree(recs[i]->root, block, start_idx, forbidden,
                                 hoist_set, &hoist_list, 0))
            return false;
      }
   }

   /* Walk forward from min_end_idx across pure ALU instructions to find the
    * earliest cut point minimizing live-out scalars. */
   unsigned best_end = min_end_idx;
   unsigned best_live =
      count_live_out_scalars(block_instrs, block, start_idx, min_end_idx,
                             hoist_set);

   const unsigned max_end =
      MIN2(num_instrs - 1, min_end_idx + DIV_REC_MAX_FORWARD_WALK);
   for (unsigned pos = min_end_idx + 1; pos <= max_end; pos++) {
      nir_instr *I = block_instrs[pos];
      if (!is_pure_post_record_alu(I))
         break;

      const unsigned slice_len =
         (pos - start_idx + 1) -
         util_dynarray_num_elements(&hoist_list, nir_instr *);
      if (slice_len > DIV_REC_MAX_SLICE_INSTRS || slice_len > cloned_budget)
         break;

      const unsigned live =
         count_live_out_scalars(block_instrs, block, start_idx, pos, hoist_set);
      if (live < best_live) {
         best_live = live;
         best_end = pos;
      }
   }

   const unsigned best_slice_instrs =
      (best_end - start_idx + 1) -
      util_dynarray_num_elements(&hoist_list, nir_instr *);
   if (best_live > DIV_REC_MAX_LIVE_OUT_SCALARS ||
       best_slice_instrs > DIV_REC_MAX_SLICE_INSTRS ||
       best_slice_instrs > cloned_budget)
      return false;

   /* Make sure end_instr is not in hoist_set (impossible for valid SSA since
    * all roots precede their loads, but check defensively). */
   if (_mesa_set_search(hoist_set, block_instrs[best_end]))
      return false;

   plan->block = block;
   plan->num_groups = num_groups;
   for (unsigned gi = 0; gi < num_groups; gi++) {
      struct dyn_record **recs = group_recs[gi];
      plan->groups[gi].ptr = recs[0]->ptr;
      plan->groups[gi].size_sc = recs[0]->size_sc;
      plan->groups[gi].span = recs[0]->span;
      util_dynarray_init(&plan->groups[gi].records, mem_ctx);
      for (unsigned i = 0; i < group_num_recs[gi]; i++)
         util_dynarray_append(&plan->groups[gi].records, recs[i]);
   }
   plan->start_idx = start_idx;
   plan->end_idx = best_end;
   plan->live_outs = best_live;
   plan->num_bounds = total_bounds;
   plan->slice_instrs = best_slice_instrs;
   plan->hoist_list = hoist_list;
   plan->hoist_set = hoist_set;
   return true;
}

struct record_bucket {
   unsigned purity_epoch;
   unsigned first_idx;
   unsigned last_idx;
   struct util_dynarray recs; /* struct dyn_record * */
};

static bool
plan_is_better(const struct cluster_plan *cand, const struct cluster_plan *best,
               bool has_best)
{
   if (!has_best)
      return true;
   if (cand->num_bounds != best->num_bounds)
      return cand->num_bounds > best->num_bounds;
   return cand->live_outs < best->live_outs;
}

static bool
find_best_cluster_in_block(nir_block *block, unsigned max_records,
                           bool is_compute, unsigned cloned_budget,
                           void *mem_ctx, struct cluster_plan *best_plan)
{
   unsigned num_instrs = 0;
   nir_foreach_instr(instr, block)
      num_instrs++;
   if (num_instrs < 8)
      return false;

   nir_instr **block_instrs = ralloc_array(mem_ctx, nir_instr *, num_instrs);
   unsigned *epoch_by_idx = ralloc_array(mem_ctx, unsigned, num_instrs);

   unsigned idx = 0;
   unsigned cur_epoch = 0;
   nir_foreach_instr(instr, block) {
      instr->index = idx;
      block_instrs[idx] = instr;
      if (is_pure_between_records(instr)) {
         epoch_by_idx[idx] = cur_epoch;
      } else {
         cur_epoch++;
         epoch_by_idx[idx] = cur_epoch;
         cur_epoch++;
      }
      idx++;
   }

   /* Collect all matching bounded dynamic loads and group them into records
    * keyed by (purity_epoch, ptr, size_sc, root). On compute megakernels,
    * split distant same-root phases so an early header load that produces
    * downstream buffer indices does not block hoisting a later matrix/vertex
    * cluster. */
   struct util_dynarray records;
   util_dynarray_init(&records, mem_ctx);

   for (unsigned i = 0; i < num_instrs; i++) {
      nir_instr *instr = block_instrs[i];
      if (instr->type != nir_instr_type_intrinsic)
         continue;
      struct rec_load rl;
      if (!match_rec_load(nir_instr_as_intrinsic(instr), block, epoch_by_idx,
                          &rl))
         continue;

      struct rec_load *stored = ralloc(mem_ctx, struct rec_load);
      *stored = rl;

      const unsigned max_gap =
         rl.is_lt ? DIV_REC_COMPUTE_GAP_LT : DIV_REC_COMPUTE_GAP_BOUNDS;
      struct dyn_record *rec = NULL;
      util_dynarray_foreach(&records, struct dyn_record *, rp) {
         struct dyn_record *cand = *rp;
         if (cand->purity_epoch == rl.purity_epoch &&
             cand->ptr == rl.ptr &&
             nir_scalar_equal(cand->size_sc, rl.size_sc) &&
             cand->root == rl.root &&
             cand->is_lt == rl.is_lt) {
            if (is_compute &&
                (rl.start_idx > cand->last_idx + max_gap ||
                 cand->first_idx > rl.last_bounds_idx + max_gap))
               continue;
            rec = cand;
         }
      }
      if (!rec) {
         rec = rzalloc(mem_ctx, struct dyn_record);
         rec->ptr = rl.ptr;
         rec->size_sc = rl.size_sc;
         rec->root = rl.root;
         rec->purity_epoch = rl.purity_epoch;
         rec->first_idx = rl.start_idx;
         rec->last_idx = rl.last_bounds_idx;
         rec->is_lt = rl.is_lt;
         util_dynarray_init(&rec->loads, mem_ctx);
         util_dynarray_append(&records, rec);
      }
      rec->first_idx = MIN2(rec->first_idx, rl.start_idx);
      rec->last_idx = MAX2(rec->last_idx, rl.last_bounds_idx);
      rec->span = MAX2(rec->span, rl.need_span);
      rec->num_bounds += rl.num_bounds;
      util_dynarray_append(&rec->loads, stored);
   }

   const unsigned total_recs =
      util_dynarray_num_elements(&records, struct dyn_record *);
   if (total_recs == 0)
      return false;

   qsort(records.data, total_recs, sizeof(struct dyn_record *), dyn_record_cmp);
   struct dyn_record **sorted = records.data;

   /* Partition records into buckets sharing (purity_epoch, ptr, size_sc, span)
    * and pick the highest-value cluster in the block. */
   struct util_dynarray buckets;
   util_dynarray_init(&buckets, mem_ctx);
   bool *visited = rzalloc_array(mem_ctx, bool, total_recs);

   for (unsigned i = 0; i < total_recs; i++) {
      if (visited[i])
         continue;

      struct dyn_record *base_r = sorted[i];
      struct record_bucket *bkt = rzalloc(mem_ctx, struct record_bucket);
      bkt->purity_epoch = base_r->purity_epoch;
      bkt->first_idx = base_r->first_idx;
      bkt->last_idx = base_r->last_idx;
      util_dynarray_init(&bkt->recs, mem_ctx);

      for (unsigned j = i; j < total_recs; j++) {
         if (visited[j])
            continue;
         struct dyn_record *rj = sorted[j];
         if (rj->purity_epoch == base_r->purity_epoch &&
             rj->ptr == base_r->ptr &&
             nir_scalar_equal(rj->size_sc, base_r->size_sc) &&
             rj->span == base_r->span) {
            visited[j] = true;
            bkt->first_idx = MIN2(bkt->first_idx, rj->first_idx);
            bkt->last_idx = MAX2(bkt->last_idx, rj->last_idx);
            util_dynarray_append(&bkt->recs, rj);
         }
      }
      util_dynarray_append(&buckets, bkt);
   }

   bool found_best = false;
   const unsigned num_buckets =
      util_dynarray_num_elements(&buckets, struct record_bucket *);
   struct record_bucket **bkts = buckets.data;

   for (unsigned bi = 0; bi < num_buckets; bi++) {
      const unsigned bn =
         util_dynarray_num_elements(&bkts[bi]->recs, struct dyn_record *);
      struct dyn_record **brecs = bkts[bi]->recs.data;

      /* Greedily grow the longest valid cluster starting at brecs[0] up to
       * max_records (fallback to shorter prefix if a later record's root is
       * not hoistable or exceeds live-out / size limits). */
      bool bucket_found = false;
      for (unsigned start = 0; start < bn; start++) {
         const unsigned limit_k = MIN2(max_records, bn - start);
         for (unsigned k = limit_k; k >= 1; k--) {
            struct dyn_record **g_recs[DIV_REC_MAX_GROUPS] = {&brecs[start], NULL};
            const unsigned g_num[DIV_REC_MAX_GROUPS] = {k, 0};
            struct cluster_plan cand;
            if (evaluate_cluster_groups(block, block_instrs, num_instrs,
                                        epoch_by_idx, g_recs, g_num, 1,
                                        is_compute, cloned_budget, mem_ctx,
                                        &cand)) {
               if (plan_is_better(&cand, best_plan, found_best)) {
                  *best_plan = cand;
                  found_best = true;
               }
               bucket_found = true;
               break;
            }
         }
         if (bucket_found)
            break;
      }
   }

   /* On compute shaders, also evaluate compound 2-group guards for overlapping
    * buckets in the same purity epoch (e.g. interleaved surface-matrix and
    * vertex-position loads sharing one transform block). */
   if (is_compute) {
      for (unsigned a = 0; a < num_buckets; a++) {
         const unsigned na =
            util_dynarray_num_elements(&bkts[a]->recs, struct dyn_record *);
         const unsigned ka = MIN2(max_records, na);
         for (unsigned b = a + 1; b < num_buckets; b++) {
            if (bkts[a]->purity_epoch != bkts[b]->purity_epoch)
               continue;
            if (bkts[a]->last_idx < bkts[b]->first_idx ||
                bkts[b]->last_idx < bkts[a]->first_idx)
               continue;
            const unsigned nb =
               util_dynarray_num_elements(&bkts[b]->recs, struct dyn_record *);
            const unsigned kb = MIN2(max_records, nb);
            struct dyn_record **g_recs[DIV_REC_MAX_GROUPS] = {
               bkts[a]->recs.data, bkts[b]->recs.data
            };
            const unsigned g_num[DIV_REC_MAX_GROUPS] = {ka, kb};
            struct cluster_plan cand;
            if (evaluate_cluster_groups(block, block_instrs, num_instrs,
                                        epoch_by_idx, g_recs, g_num, 2, true,
                                        cloned_budget, mem_ctx, &cand) &&
                plan_is_better(&cand, best_plan, found_best)) {
               *best_plan = cand;
               found_best = true;
            }
         }
      }
   }

   return found_best;
}

static void
apply_cluster_plan(nir_shader *nir, const struct cluster_plan *plan,
                   bool fold_byte_offsets, struct set *processed_ifs,
                   void *mem_ctx)
{
   /* Find start_instr and end_instr by index in plan->block before moving
    * hoisted instructions. */
   nir_instr *start_instr = NULL;
   nir_instr *end_instr = NULL;
   nir_foreach_instr(instr, plan->block) {
      if (instr->index == plan->start_idx)
         start_instr = instr;
      if (instr->index == plan->end_idx)
         end_instr = instr;
   }
   assert(start_instr && end_instr);

   /* Move hoisted address/descriptor trees before start_instr in original
    * block order (guaranteed valid topological order). */
   const unsigned num_hoist =
      util_dynarray_num_elements(&plan->hoist_list, nir_instr *);
   if (num_hoist > 0) {
      nir_instr **hoist = plan->hoist_list.data;
      qsort(hoist, num_hoist, sizeof(nir_instr *), instr_idx_cmp);
      for (unsigned i = 0; i < num_hoist; i++)
         nir_instr_move(nir_before_instr(start_instr), hoist[i]);
   }

   /* Extract the pure slice [start_instr .. end_instr]. */
   nir_cf_list slice_cf;
   nir_cursor insert_cur = nir_cf_extract(
      &slice_cf, nir_before_instr(start_instr), nir_after_instr(end_instr));

   nir_builder b = nir_builder_at(insert_cur);

   /* Emit the coalesced guard across all groups:
    *   limit_g    = usub_sat(size_g, span_g - 1)
    *   max_root_g = umax(root_{g,0}, ..., root_{g,K-1})
    *   all_ok     = &_{g} ult(max_root_g, limit_g)
    */
   nir_def *all_ok = NULL;
   for (unsigned gi = 0; gi < plan->num_groups; gi++) {
      const struct cluster_group *g = &plan->groups[gi];
      nir_def *size_val = nir_mov_scalar(&b, g->size_sc);
      nir_def *limit =
         g->span > 1 ? nir_usub_sat(&b, size_val, nir_imm_int(&b, g->span - 1))
                     : size_val;

      const unsigned num_recs =
         util_dynarray_num_elements(&g->records, struct dyn_record *);
      struct dyn_record **recs = g->records.data;

      nir_def *max_root = recs[0]->root;
      for (unsigned i = 1; i < num_recs; i++)
         max_root = nir_umax(&b, max_root, recs[i]->root);

      nir_def *group_ok = nir_ult(&b, max_root, limit);
      all_ok = all_ok ? nir_iand(&b, all_ok, group_ok) : group_ok;
   }

   nir_if *nif = nir_push_if(&b, all_ok);
   nir_pop_if(&b, nif);

   struct hash_table *remap = _mesa_pointer_hash_table_create(mem_ctx);
   nir_cf_list_clone_and_reinsert(
      &slice_cf, &nif->cf_node, nir_before_block(nir_if_first_then_block(nif)),
      remap);
   nir_cf_reinsert(&slice_cf, nir_before_block(nir_if_first_else_block(nif)));

   _mesa_set_add(processed_ifs, nif);

   nir_block *then_blk = nir_if_first_then_block(nif);
   nir_block *else_blk = nir_if_first_else_block(nif);
   nir_block *after_if = nir_cf_node_as_block(nir_cf_node_next(&nif->cf_node));

   /* Wire live-out SSA values through join phis BEFORE replacing fast-path
    * bounds defs, so nir_def_replace() automatically updates phi inputs that
    * directly reference a replaced bounds_agx / bounds_lt_agx. */
   nir_foreach_instr(instr, else_blk) {
      nir_def *orig_def = nir_instr_def(instr);
      if (!orig_def)
         continue;

      bool live_out = false;
      nir_foreach_use_including_if(src, orig_def) {
         if (src_outside_cf_node(src, &nif->cf_node)) {
            live_out = true;
            break;
         }
      }
      if (!live_out)
         continue;

      if (instr->type == nir_instr_type_load_const ||
          instr->type == nir_instr_type_undef ||
          is_general_load_preamble_instr(instr)) {
         nir_instr *hoisted = nir_instr_clone(nir, instr);
         nir_instr_insert(nir_before_cf_node(&nif->cf_node), hoisted);
         nir_def *hoisted_def = nir_instr_def(hoisted);
         nir_foreach_use_including_if_safe(src, orig_def) {
            if (src_outside_cf_node(src, &nif->cf_node))
               nir_src_rewrite(src, hoisted_def);
         }
         continue;
      }

      struct hash_entry *he = _mesa_hash_table_search(remap, orig_def);
      assert(he && he->data);
      nir_def *fast_def = he->data;

      nir_phi_instr *phi = nir_phi_instr_create(nir);
      nir_def_init(&phi->instr, &phi->def, orig_def->num_components,
                   orig_def->bit_size);

      nir_foreach_use_including_if_safe(src, orig_def) {
         if (src_outside_cf_node(src, &nif->cf_node))
            nir_src_rewrite(src, &phi->def);
      }

      nir_phi_instr_add_src(phi, then_blk, fast_def);
      nir_phi_instr_add_src(phi, else_blk, orig_def);
      nir_instr_insert(nir_before_block(after_if), &phi->instr);
   }

   /* Fast path: fold constant byte deltas into AGX3 memory_byte_offset, strip
    * ACCESS_CAN_SPECULATE / ACCESS_ROBUST_PER_COMPONENT on matched loads, and
    * eliminate every matched bounds_agx / bounds_lt_agx check. */
   for (unsigned gi = 0; gi < plan->num_groups; gi++) {
      const struct cluster_group *g = &plan->groups[gi];
      const unsigned num_recs =
         util_dynarray_num_elements(&g->records, struct dyn_record *);
      struct dyn_record **recs = g->records.data;
      for (unsigned i = 0; i < num_recs; i++) {
         struct dyn_record *rec = recs[i];
         util_dynarray_foreach(&rec->loads, struct rec_load *, lp) {
            struct rec_load *rl = *lp;
            struct hash_entry *le =
               _mesa_hash_table_search(remap, &rl->load->def);
            assert(le && le->data);
            nir_intrinsic_instr *fast_load =
               nir_instr_as_intrinsic(nir_def_instr((nir_def *)le->data));

            nir_intrinsic_set_access(
               fast_load,
               nir_intrinsic_access(fast_load) &
                  ~(ACCESS_CAN_SPECULATE | ACCESS_ROBUST_PER_COMPONENT));

            if (fold_byte_offsets && rl->delta > 0) {
               const int32_t new_off =
                  (int32_t)rl->existing_off + (int32_t)rl->delta;
               assert(new_off >= 0 && new_off <= INT16_MAX);
               const uint32_t base =
                  (nir_intrinsic_base(fast_load) &
                   ~AGX_NIR_MEMORY_BYTE_OFFSET_MASK) |
                  ((uint32_t)(uint16_t)new_off
                   << AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT);
               nir_intrinsic_set_base(fast_load, base);
               nir_src_rewrite(&fast_load->src[1], rec->root);
            }

            for (unsigned bi = 0; bi < rl->num_bounds; bi++) {
               struct hash_entry *be =
                  _mesa_hash_table_search(remap, &rl->bounds[bi].alu->def);
               assert(be && be->data);
               nir_alu_instr *fast_bounds = nir_def_as_alu((nir_def *)be->data);
               b.cursor = nir_before_instr(&fast_bounds->instr);
               nir_def *raw = nir_ssa_for_alu_src(&b, fast_bounds, 0);
               nir_def_replace(&fast_bounds->def, raw);
            }
         }
      }
   }
}

static bool
collect_candidate_blocks_cf_list(struct exec_list *cf_list,
                                 const struct set *processed_ifs,
                                 struct util_dynarray *blocks)
{
   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      switch (node->type) {
      case nir_cf_node_block:
         util_dynarray_append(blocks, nir_cf_node_as_block(node));
         break;
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         if (_mesa_set_search(processed_ifs, nif))
            break;
         collect_candidate_blocks_cf_list(&nif->then_list, processed_ifs, blocks);
         collect_candidate_blocks_cf_list(&nif->else_list, processed_ifs, blocks);
         break;
      }
      case nir_cf_node_loop: {
         nir_loop *loop = nir_cf_node_as_loop(node);
         collect_candidate_blocks_cf_list(&loop->body, processed_ifs, blocks);
         break;
      }
      default:
         break;
      }
   }
   return true;
}

bool
agx_nir_opt_divergent_record_bounds_ex(nir_shader *nir, bool fold_byte_offsets,
                                       unsigned max_records)
{
   if (nir->info.internal)
      return false;

   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   if (!impl)
      return false;

   if (max_records == 0)
      max_records = DIV_REC_MAX_RECORDS_DEFAULT;

   const bool is_compute = nir->info.stage == MESA_SHADER_COMPUTE;
   unsigned shader_instrs = 0;
   if (is_compute) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            (void)instr;
            shader_instrs++;
         }
      }
   }

   const unsigned max_cloned =
      is_compute ? MAX2(DIV_REC_MAX_CLONED_TOTAL,
                        MIN2(DIV_REC_MAX_CLONED_MEGAKERNEL, shader_instrs / 8u))
                 : DIV_REC_MAX_CLONED_TOTAL;
   const unsigned max_transforms =
      (is_compute && shader_instrs > 8192u) ? DIV_REC_MAX_TRANSFORMS_MEGA
                                            : DIV_REC_MAX_TRANSFORMS;

   void *pass_ctx = ralloc_context(NULL);
   struct set *processed_ifs = _mesa_pointer_set_create(pass_ctx);
   struct set *exhausted_blocks = _mesa_pointer_set_create(pass_ctx);
   unsigned cloned_total = 0;
   bool progress = false;

   for (unsigned round = 0; round < max_transforms; round++) {
      if (cloned_total >= max_cloned)
         break;

      nir_metadata_require(impl, nir_metadata_dominance);

      void *round_ctx = ralloc_context(pass_ctx);
      struct util_dynarray blocks;
      util_dynarray_init(&blocks, round_ctx);
      collect_candidate_blocks_cf_list(&impl->body, processed_ifs, &blocks);

      bool transformed = false;
      util_dynarray_foreach(&blocks, nir_block *, bp) {
         if (_mesa_set_search(exhausted_blocks, *bp))
            continue;
         struct cluster_plan plan = {0};
         if (find_best_cluster_in_block(*bp, max_records, is_compute,
                                        max_cloned - cloned_total, round_ctx,
                                        &plan)) {
            apply_cluster_plan(nir, &plan, fold_byte_offsets, processed_ifs,
                               round_ctx);
            cloned_total += plan.slice_instrs;
            progress = true;
            transformed = true;
            break;
         }
         _mesa_set_add(exhausted_blocks, *bp);
      }

      ralloc_free(round_ctx);
      if (!transformed)
         break;
   }

   ralloc_free(pass_ctx);

   nir_foreach_function_impl(other, nir) {
      if (other == impl && progress)
         nir_progress(true, other, nir_metadata_none);
      else
         nir_no_progress(other);
   }
   return progress;
}

bool
agx_nir_opt_divergent_record_bounds(nir_shader *nir, bool fold_byte_offsets)
{
   return agx_nir_opt_divergent_record_bounds_ex(nir, fold_byte_offsets,
                                                 DIV_REC_MAX_RECORDS_DEFAULT);
}
