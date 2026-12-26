/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/*
 * Loads that both arms of a divergent if run, or that one arm and the
 * immediately following post-dominating merge block both run.
 *
 * A subgroup that diverges at an if runs both arms. What the arms have in
 * common then runs twice, and a load also waits twice. The usual source is a
 * switch over shaders that were written alike: every closest-hit shader of a
 * ray tracing pipeline reads the shader record, the indices and the vertices
 * of the triangle before it does anything of its own, and a subgroup whose
 * rays hit four materials reads all of that four times.
 *
 * Similarly, when an if (even with a uniform condition or an empty opposite
 * arm) never stops lanes and has an arm that computes the same load chain as
 * the immediately following merge block, every lane entering the if reaches
 * the merge block unconditionally. Hoisting the common load chain in front of
 * the if is non-speculative and eliminates the duplicate load on the taken
 * arm while keeping one execution on the untaken arm.
 *
 * Move such loads, and the arithmetic on the way to and from them, in front of
 * the if. Only what every lane computes in whichever arm it takes is moved, so
 * nothing is speculated: a load that must not run for a lane still does not.
 * Identical leading single-block if diamonds (such as null-guarded descriptor
 * loads or unused commutative atomic counters) are also hoisted out of
 * divergent ifs bottom-up so common code behind them becomes visible across the
 * full switch tree. Inner ifs come first, so that a value that all leaves of a
 * tree of ifs compute climbs to its root.
 *
 * Results that move are live from the start of both arms instead of from where
 * they were computed. This is limited to MAX_LIVE_HALVES for each if, and must
 * not need more registers than the shader does anyway, or than it may have
 * before it spills, accounting for pre-existing values whose last uses inside
 * the if are hoisted.
 *
 * Expects nir_opt_cse(): of two equal instructions in one arm only the first is
 * matched, and nothing that reads the second.
 *
 * agx_nir_opt_hoist_if_common_alu() handles arithmetic without loads.
 */

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_control_flow.h"
#include "util/hash_table.h"
#include "util/ralloc.h"
#include "util/set.h"
#include "util/u_dynarray.h"
#include "util/u_math.h"
#include "agx_compile.h"
#include "agx_compiler.h"
#include "agx_nir.h"
#include "agx_nir_lanes.h"

/* Registers that the moved results of one if may take. */
#define MAX_LIVE_HALVES 64

/* Registers that a hoisted leading if diamond may export via merge phis. */
#define MAX_CF_HOIST_OUT_HALVES 8

/* Registers that a hoisted leading if diamond may add via merge phis plus
 * lead-hoisted defs that remain live into the outer if. */
#define MAX_CF_HOIST_DIAMOND_HALVES 16

/* Cumulative live halves that leading-if hoisting may add along any path. */
#define MAX_CF_HOIST_CUMULATIVE_HALVES 32

/* Maximum non-trivial instructions in each arm of a hoisted leading if. */
#define MAX_CF_HOIST_ARM_INSTRS 32

/* What a load costs, in ALU instructions. */
#define LOAD_COST 16

/* How many choices of what to move are tried for one if. */
#define MAX_TRIES 32

/* What is known of a def in the arms of the current if. */
struct value {
   /* The if that the rest is about. */
   uint32_t scan;
   /* 1 + index of the pair it is part of, or 0. */
   uint32_t pair;
   /* Equal for defs that compute the same. */
   uint64_t hash;
};

/* The same computation in both arms. */
struct pair {
   nir_instr *t, *e;
   /* The last pair that reads the result, or UINT32_MAX if others do. */
   uint32_t last;
   unsigned halves;
};

/* A pre-dominating value whose last use inside the if is in `pairs[last]` and
 * that does not survive past the if. Hoisting pairs 0..last kills it before
 * the if instead of inside both arms. */
struct killed_pre {
   nir_def *def;
   uint32_t last;
   unsigned halves;
};

/* The first `count` pairs: net halves that they leave live, and peak delta
 * needed while executing them. */
struct prefix {
   uint32_t count;
   int live, most;
};

struct hoist_state {
   void *mem_ctx;
   nir_function_impl *impl;
   uint32_t scan;

   /* By def->index. */
   struct value *values;

   /* Halves that are live: by instr->index, and at the end by block->index. */
   unsigned *at, *out;
   /* The most of these. */
   unsigned peak;

   struct hash_table_u64 *by_hash;
   struct util_dynarray then_instrs, else_instrs, pairs, freed, prefixes,
      killed;
};

static unsigned
def_halves(const nir_def *def)
{
   const nir_instr *instr = nir_def_instr(def);

   /* These become immediates and uniforms. */
   if (instr->type == nir_instr_type_load_const ||
       instr->type == nir_instr_type_undef ||
       (instr->type == nir_instr_type_intrinsic &&
        nir_instr_as_intrinsic(instr)->intrinsic ==
           nir_intrinsic_load_preamble))
      return 0;

   /* Register allocation rounds vectors up. */
   return util_next_power_of_two(def->num_components *
                                 DIV_ROUND_UP(def->bit_size, 16));
}

static bool
is_load(const nir_instr *instr)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   const nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
   return op == nir_intrinsic_load_agx || op == nir_intrinsic_load_constant_agx;
}

static bool
is_movable(nir_instr *instr)
{
   if (instr->type == nir_instr_type_alu ||
       instr->type == nir_instr_type_load_const)
      return true;
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   return intr->intrinsic == nir_intrinsic_load_preamble ||
          (is_load(instr) && nir_intrinsic_can_reorder(intr));
}

static bool
is_readonly_load(const nir_instr *instr)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   if (intr->intrinsic == nir_intrinsic_load_constant_agx)
      return true;
   return intr->intrinsic == nir_intrinsic_load_agx &&
          (nir_intrinsic_access(intr) & ACCESS_NON_WRITEABLE) != 0;
}

static bool
is_barrier(const nir_instr *instr)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   switch (nir_instr_as_intrinsic(instr)->intrinsic) {
   case nir_intrinsic_barrier:
   case nir_intrinsic_begin_invocation_interlock:
   case nir_intrinsic_end_invocation_interlock:
   case nir_intrinsic_fence_pbe_to_tex_agx:
   case nir_intrinsic_fence_mem_to_tex_agx:
   case nir_intrinsic_fence_pbe_to_tex_pixel_agx:
   case nir_intrinsic_fence_helper_exit_agx:
   case nir_intrinsic_rt_scs_barrier_agx:
   case nir_intrinsic_fence_mesh_uvb_agx:
   case nir_intrinsic_mesh_payload_entry_barrier_agx:
   case nir_intrinsic_object_payload_exit_barrier_agx:
      return true;
   default:
      return false;
   }
}

static bool
may_write_memory(const nir_instr *instr)
{
   switch (instr->type) {
   case nir_instr_type_call:
   case nir_instr_type_cmat_call:
      return true;
   case nir_instr_type_intrinsic: {
      const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      if (is_barrier(instr))
         return true;
      return !(nir_intrinsic_infos[intr->intrinsic].flags &
               NIR_INTRINSIC_CAN_ELIMINATE);
   }
   default:
      return false;
   }
}

/* Lanes may not get past this instruction. */
static bool
may_stop_lanes(const nir_instr *instr)
{
   switch (instr->type) {
   case nir_instr_type_jump:
   case nir_instr_type_call:
   case nir_instr_type_cmat_call:
      return true;
   case nir_instr_type_intrinsic:
      switch (nir_instr_as_intrinsic(instr)->intrinsic) {
      case nir_intrinsic_terminate:
      case nir_intrinsic_terminate_if:
      case nir_intrinsic_demote:
      case nir_intrinsic_demote_if:
      case nir_intrinsic_demote_samples:
         return true;
      default:
         return false;
      }
   default:
      return false;
   }
}

static bool
cf_list_may_stop_lanes_ex(struct exec_list *list, bool stop_on_barrier)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      switch (node->type) {
      case nir_cf_node_block:
         nir_foreach_instr(instr, nir_cf_node_as_block(node)) {
            if (may_stop_lanes(instr) || (stop_on_barrier && is_barrier(instr)))
               return true;
         }
         break;
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         if (cf_list_may_stop_lanes_ex(&nif->then_list, stop_on_barrier) ||
             cf_list_may_stop_lanes_ex(&nif->else_list, stop_on_barrier))
            return true;
         break;
      }
      default:
         /* A loop need not end. */
         return true;
      }
   }
   return false;
}

static nir_block *
first_block(struct exec_list *list)
{
   return nir_cf_node_as_block(
      exec_node_data(nir_cf_node, exec_list_get_head(list), node));
}

static nir_block *
last_block(struct exec_list *list)
{
   return nir_cf_node_as_block(
      exec_node_data(nir_cf_node, exec_list_get_tail(list), node));
}

static bool
cf_list_may_write_memory(struct exec_list *list)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      switch (node->type) {
      case nir_cf_node_block:
         nir_foreach_instr(instr, nir_cf_node_as_block(node)) {
            if (may_write_memory(instr))
               return true;
         }
         break;
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         if (cf_list_may_write_memory(&nif->then_list) ||
             cf_list_may_write_memory(&nif->else_list))
            return true;
         break;
      }
      case nir_cf_node_loop: {
         nir_loop *loop = nir_cf_node_as_loop(node);
         if (cf_list_may_write_memory(&loop->body) ||
             cf_list_may_write_memory(&loop->continue_list))
            return true;
         break;
      }
      default:
         return true;
      }
   }
   return false;
}

static uint64_t
mix(uint64_t hash, uint64_t x)
{
   hash = (hash ^ x) * 0x9e3779b97f4a7c15ull;
   return hash ^ (hash >> 29);
}

static bool
hash_src(const struct hoist_state *s, nir_block *pre, nir_def *def,
         uint64_t *hash)
{
   if (nir_block_dominates(nir_def_block(def), pre)) {
      *hash = mix(*hash, def->index);
      return true;
   }

   const struct value *value = &s->values[def->index];
   *hash = mix(*hash, value->hash);
   return value->scan == s->scan;
}

/* False if something that cannot move in front of the if is an input. */
static bool
hash_instr(const struct hoist_state *s, nir_block *pre, nir_instr *instr,
           uint64_t *out)
{
   const nir_def *def = nir_instr_def(instr);
   uint64_t hash = mix(instr->type, def->num_components);
   hash = mix(hash, def->bit_size);

   switch (instr->type) {
   case nir_instr_type_load_const: {
      const nir_load_const_instr *lc = nir_instr_as_load_const(instr);
      for (unsigned c = 0; c < def->num_components; ++c)
         hash = mix(hash, nir_const_value_as_uint(lc->value[c], def->bit_size));
      break;
   }
   case nir_instr_type_alu: {
      const nir_alu_instr *alu = nir_instr_as_alu(instr);
      hash = mix(hash, alu->op);
      for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; ++i) {
         const unsigned comps = nir_ssa_alu_instr_src_components(alu, i);
         for (unsigned c = 0; c < comps; ++c)
            hash = mix(hash, alu->src[i].swizzle[c]);
         if (!hash_src(s, pre, alu->src[i].src.ssa, &hash))
            return false;
      }
      break;
   }
   case nir_instr_type_intrinsic: {
      const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      const nir_intrinsic_info *info = &nir_intrinsic_infos[intr->intrinsic];
      hash = mix(hash, intr->intrinsic);
      for (unsigned i = 0; i < info->num_index_slots; ++i)
         hash = mix(hash, (uint32_t)intr->const_index[i]);
      for (unsigned i = 0; i < info->num_srcs; ++i) {
         if (!hash_src(s, pre, intr->src[i].ssa, &hash))
            return false;
      }
      break;
   }
   default:
      UNREACHABLE("not movable");
   }

   *out = hash;
   return true;
}

/* Collect the movable instructions that every lane in the arm runs. */
static void
gather_arm_ex(struct hoist_state *s, nir_block *pre, struct exec_list *list,
              struct util_dynarray *instrs, bool stop_on_barrier,
              bool disallow_writable_loads)
{
   util_dynarray_clear(instrs);

   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         if (cf_list_may_stop_lanes_ex(&nif->then_list, stop_on_barrier) ||
             cf_list_may_stop_lanes_ex(&nif->else_list, stop_on_barrier))
            return;
         continue;
      }
      if (node->type != nir_cf_node_block)
         return;

      nir_foreach_instr(instr, nir_cf_node_as_block(node)) {
         if (may_stop_lanes(instr) || (stop_on_barrier && is_barrier(instr)))
            return;

         if (!is_movable(instr))
            continue;
         if (disallow_writable_loads && is_load(instr) &&
             !is_readonly_load(instr))
            continue;

         uint64_t hash;
         if (!hash_instr(s, pre, instr, &hash))
            continue;

         s->values[nir_instr_def(instr)->index] =
            (struct value){.scan = s->scan, .hash = hash};
         util_dynarray_append(instrs, instr);
      }
   }
}

static void
gather_arm(struct hoist_state *s, nir_block *pre, struct exec_list *list,
           struct util_dynarray *instrs)
{
   gather_arm_ex(s, pre, list, instrs, false, false);
}

/* Collect movable instructions in the post-dominating merge block up to the
 * first lane-stopping instruction or barrier, blocking non-read-only loads if
 * any write occurred in either arm or earlier in the merge block. */
static void
gather_merge(struct hoist_state *s, nir_block *pre, nir_block *merge,
             struct util_dynarray *instrs, bool arms_write_mem)
{
   util_dynarray_clear(instrs);
   bool seen_write = arms_write_mem;

   nir_foreach_instr(instr, merge) {
      if (may_stop_lanes(instr) || is_barrier(instr))
         return;

      if (may_write_memory(instr))
         seen_write = true;

      if (!is_movable(instr))
         continue;
      if (seen_write && is_load(instr) && !is_readonly_load(instr))
         continue;

      uint64_t hash;
      if (!hash_instr(s, pre, instr, &hash))
         continue;

      s->values[nir_instr_def(instr)->index] =
         (struct value){.scan = s->scan, .hash = hash};
      util_dynarray_append(instrs, instr);
   }
}

static bool
same_src(const struct hoist_state *s, nir_block *pre, nir_def *t, nir_def *e)
{
   if (t == e)
      return nir_block_dominates(nir_def_block(t), pre);

   const struct value *vt = &s->values[t->index], *ve = &s->values[e->index];
   return vt->scan == s->scan && ve->scan == s->scan && vt->pair &&
          vt->pair == ve->pair;
}

/* Whether two instructions compute the same. The inputs that are in the arms
 * must already be known to. */
static bool
same_instr(const struct hoist_state *s, nir_block *pre, nir_instr *t,
           nir_instr *e)
{
   const nir_def *dt = nir_instr_def(t), *de = nir_instr_def(e);
   if (t->type != e->type || dt->num_components != de->num_components ||
       dt->bit_size != de->bit_size)
      return false;

   switch (t->type) {
   case nir_instr_type_load_const: {
      const nir_load_const_instr *lt = nir_instr_as_load_const(t);
      const nir_load_const_instr *le = nir_instr_as_load_const(e);
      for (unsigned c = 0; c < dt->num_components; ++c) {
         if (nir_const_value_as_uint(lt->value[c], dt->bit_size) !=
             nir_const_value_as_uint(le->value[c], dt->bit_size))
            return false;
      }
      return true;
   }
   case nir_instr_type_alu: {
      const nir_alu_instr *at = nir_instr_as_alu(t), *ae = nir_instr_as_alu(e);
      if (at->op != ae->op || at->fp_math_ctrl != ae->fp_math_ctrl ||
          at->no_signed_wrap != ae->no_signed_wrap ||
          at->no_unsigned_wrap != ae->no_unsigned_wrap)
         return false;
      for (unsigned i = 0; i < nir_op_infos[at->op].num_inputs; ++i) {
         const unsigned comps = nir_ssa_alu_instr_src_components(at, i);
         for (unsigned c = 0; c < comps; ++c) {
            if (at->src[i].swizzle[c] != ae->src[i].swizzle[c])
               return false;
         }
         if (!same_src(s, pre, at->src[i].src.ssa, ae->src[i].src.ssa))
            return false;
      }
      return true;
   }
   case nir_instr_type_intrinsic: {
      const nir_intrinsic_instr *it = nir_instr_as_intrinsic(t);
      const nir_intrinsic_instr *ie = nir_instr_as_intrinsic(e);
      if (it->intrinsic != ie->intrinsic ||
          it->num_components != ie->num_components)
         return false;
      const nir_intrinsic_info *info = &nir_intrinsic_infos[it->intrinsic];
      for (unsigned i = 0; i < info->num_index_slots; ++i) {
         if (it->const_index[i] != ie->const_index[i])
            return false;
      }
      for (unsigned i = 0; i < info->num_srcs; ++i) {
         if (!same_src(s, pre, it->src[i].ssa, ie->src[i].ssa))
            return false;
      }
      return true;
   }
   default:
      return false;
   }
}

/* Find the pairs, in the order of the then arm. A pair comes after the pairs
 * that it reads, so any number of the first ones can move without the rest. */
static void
find_pairs(struct hoist_state *s, nir_block *pre)
{
   const uint32_t count =
      util_dynarray_num_elements(&s->then_instrs, nir_instr *);
   nir_instr **then_instrs = util_dynarray_begin(&s->then_instrs);

   _mesa_hash_table_u64_clear(s->by_hash);
   for (uint32_t i = count; i-- > 0;) {
      const uint64_t hash =
         s->values[nir_instr_def(then_instrs[i])->index].hash;
      _mesa_hash_table_u64_insert(s->by_hash, hash, (void *)(uintptr_t)(i + 1));
   }

   /* Number the pairs by the then arm first. */
   util_dynarray_clear(&s->pairs);
   if (!util_dynarray_resize(&s->pairs, struct pair, count))
      return;
   struct pair *pairs = util_dynarray_begin(&s->pairs);
   memset(pairs, 0, count * sizeof(*pairs));

   util_dynarray_foreach(&s->else_instrs, nir_instr *, it) {
      struct value *ve = &s->values[nir_instr_def(*it)->index];
      const uint32_t i =
         (uintptr_t)_mesa_hash_table_u64_search(s->by_hash, ve->hash);
      if (!i || pairs[i - 1].e || !same_instr(s, pre, then_instrs[i - 1], *it))
         continue;

      pairs[i - 1] = (struct pair){.t = then_instrs[i - 1], .e = *it};
      ve->pair = i;
      s->values[nir_instr_def(then_instrs[i - 1])->index].pair = i;
   }

   uint32_t n = 0;
   for (uint32_t i = 0; i < count; ++i) {
      if (!pairs[i].e)
         continue;
      pairs[n++] = pairs[i];
      s->values[nir_instr_def(pairs[i].t)->index].pair = n;
      s->values[nir_instr_def(pairs[i].e)->index].pair = n;
   }
   s->pairs.size = n * sizeof(*pairs);
}

static uint32_t
last_pair_to_read(const struct hoist_state *s, nir_def *def, uint32_t last)
{
   nir_foreach_use_including_if(use, def) {
      if (nir_src_is_if(use))
         return UINT32_MAX;

      const nir_def *user = nir_instr_def(nir_src_use_instr(use));
      const struct value *value = user ? &s->values[user->index] : NULL;
      if (!value || value->scan != s->scan || !value->pair)
         return UINT32_MAX;
      last = MAX2(last, value->pair - 1);
   }
   return last;
}

/* If pre-dominating `def` is dead leaving `nif` (including any merge phis and
 * enclosing loop back-edges) and every use inside `nif` belongs to a matched
 * pair, return the highest pair index that reads it; else UINT32_MAX. */
static uint32_t
last_pair_to_read_in_if(const struct hoist_state *s, nir_def *def, nir_if *nif,
                        nir_block *pre, nir_block *after)
{
   if (u_sparse_bitset_test(&after->live_in, def->index) ||
       u_sparse_bitset_test(&last_block(&nif->then_list)->live_out,
                            def->index) ||
       u_sparse_bitset_test(&last_block(&nif->else_list)->live_out,
                            def->index) ||
       nif->condition.ssa == def)
      return UINT32_MAX;

   uint32_t last = 0;
   nir_foreach_use_including_if(use, def) {
      if (nir_src_is_if(use)) {
         nir_if *uif = nir_src_use_if(use);
         nir_block *ub = nir_cf_node_as_block(nir_cf_node_prev(&uif->cf_node));
         if (ub->index > pre->index && ub->index < after->index)
            return UINT32_MAX;
         continue;
      }

      nir_instr *ui = nir_src_use_instr(use);
      nir_block *ub = ui->block;
      if (ub->index <= pre->index || ub->index >= after->index)
         continue;

      const nir_def *user = nir_instr_def(ui);
      const struct value *value = user ? &s->values[user->index] : NULL;
      if (!value || value->scan != s->scan || !value->pair)
         return UINT32_MAX;
      last = MAX2(last, value->pair - 1);
   }
   return last;
}

struct collect_killed_ctx {
   struct hoist_state *s;
   nir_if *nif;
   nir_block *pre;
   nir_block *after;
};

static bool
collect_killed_src(nir_src *src, void *data)
{
   struct collect_killed_ctx *c = data;
   struct hoist_state *s = c->s;
   nir_def *d = src->ssa;
   if (!nir_block_dominates(nir_def_block(d), c->pre))
      return true;
   if (s->values[d->index].scan == s->scan)
      return true;
   s->values[d->index].scan = s->scan;
   s->values[d->index].pair = 0;

   const unsigned halves = def_halves(d);
   if (!halves)
      return true;

   const uint32_t last =
      last_pair_to_read_in_if(s, d, c->nif, c->pre, c->after);
   if (last == UINT32_MAX)
      return true;

   const struct killed_pre kp = {.def = d, .last = last, .halves = halves};
   util_dynarray_append(&s->killed, kp);
   return true;
}

static void
find_killed_pre(struct hoist_state *s, nir_if *nif, nir_block *pre)
{
   util_dynarray_clear(&s->killed);
   nir_block *after = nir_cf_node_as_block(nir_cf_node_next(&nif->cf_node));
   if (nir_block_is_unreachable(after) ||
       cf_list_may_stop_lanes_ex(&nif->then_list, false) ||
       cf_list_may_stop_lanes_ex(&nif->else_list, false))
      return;

   struct collect_killed_ctx ctx = {
      .s = s,
      .nif = nif,
      .pre = pre,
      .after = after,
   };
   util_dynarray_foreach(&s->pairs, struct pair, pair) {
      nir_foreach_src(pair->t, collect_killed_src, &ctx);
   }
}

/* Find the prefixes of the pairs that are worth moving. */
static void
find_prefixes(struct hoist_state *s)
{
   util_dynarray_clear(&s->prefixes);

   const struct pair *pairs = util_dynarray_begin(&s->pairs);
   const uint32_t count = util_dynarray_num_elements(&s->pairs, struct pair);
   util_dynarray_clear(&s->freed);
   unsigned *freed = util_dynarray_resize(&s->freed, unsigned, count);
   if (!freed)
      return;
   memset(freed, 0, count * sizeof(*freed));

   util_dynarray_foreach(&s->killed, struct killed_pre, kp) {
      if (kp->last < count)
         freed[kp->last] += kp->halves;
   }

   int live = 0, most = 0;
   unsigned cost = 0;
   bool loads = false;
   for (uint32_t i = 0; i < count; ++i) {
      if (pairs[i].last > i) {
         live += (int)pairs[i].halves;
         if (pairs[i].last != UINT32_MAX)
            freed[pairs[i].last] += pairs[i].halves;
      }
      most = MAX2(most, live);
      live -= (int)freed[i];

      if (is_load(pairs[i].t)) {
         loads = true;
         cost += LOAD_COST;
      } else if (pairs[i].t->type == nir_instr_type_alu) {
         cost++;
      }

      if (loads && live <= MAX_LIVE_HALVES && (int)cost >= live) {
         const struct prefix prefix = {i + 1, live, most};
         util_dynarray_append(&s->prefixes, prefix);
      }
   }
}

static unsigned
block_peak(const struct hoist_state *s, nir_block *b)
{
   unsigned peak = s->out[b->index];
   nir_foreach_instr(instr, b)
      peak = MAX2(peak, s->at[instr->index]);
   return peak;
}

static unsigned
arm_peak(const struct hoist_state *s, struct exec_list *list)
{
   const nir_block *end = nir_block_cf_tree_next(last_block(list));
   unsigned peak = 0;
   for (nir_block *b = first_block(list); b != end;
        b = nir_block_cf_tree_next(b)) {
      peak = MAX2(peak, block_peak(s, b));
   }
   return peak;
}

struct count_uses_ctx {
   struct killed_pre *killed;
   unsigned nkilled;
   unsigned *rem;
   int *more;
};

static bool
inc_killed_use(nir_src *src, void *data)
{
   struct count_uses_ctx *c = data;
   for (unsigned k = 0; k < c->nkilled; ++k) {
      if (c->killed[k].def == src->ssa)
         c->rem[k]++;
   }
   return true;
}

static bool
dec_killed_use(nir_src *src, void *data)
{
   struct count_uses_ctx *c = data;
   for (unsigned k = 0; k < c->nkilled; ++k) {
      if (c->killed[k].def == src->ssa && c->rem[k] > 0) {
         if (--c->rem[k] == 0)
            *c->more += (int)c->killed[k].halves;
      }
   }
   return true;
}

/* Let the results of the first `count` pairs be live from the start of the arm
 * instead of from where they are computed, while pre-dominating defs killed by
 * those pairs are already dead at arm entry. Return if the arm then still needs
 * no more than `limit` halves, or with `commit`, update its pressure profile. */
static bool
check_arm(struct hoist_state *s, struct exec_list *list, uint32_t count,
          unsigned limit, bool commit, bool is_then)
{
   const struct pair *pairs = util_dynarray_begin(&s->pairs);
   int more = 0;
   for (uint32_t i = 0; i < count; ++i) {
      /* Not live if only moved instructions read it. */
      if (pairs[i].last >= count)
         more += (int)pairs[i].halves;
   }

   struct killed_pre *killed = util_dynarray_begin(&s->killed);
   const unsigned nkilled =
      util_dynarray_num_elements(&s->killed, struct killed_pre);
   unsigned rem_stack[64];
   unsigned *rem = nkilled <= 64 ? rem_stack : calloc(nkilled, sizeof(*rem));
   if (!rem)
      return false;
   if (nkilled <= 64)
      memset(rem, 0, nkilled * sizeof(*rem));

   struct count_uses_ctx uctx = {
      .killed = killed,
      .nkilled = nkilled,
      .rem = rem,
      .more = &more,
   };
   if (nkilled) {
      for (uint32_t i = 0; i < count; ++i)
         nir_foreach_src(is_then ? pairs[i].t : pairs[i].e, inc_killed_use,
                         &uctx);
      for (unsigned k = 0; k < nkilled; ++k) {
         if (killed[k].last < count && rem[k] > 0)
            more -= (int)killed[k].halves;
         else
            rem[k] = 0;
      }
   }

   bool ok = true;
   const nir_block *end = nir_block_cf_tree_next(last_block(list));
   for (nir_block *b = first_block(list); b != end;
        b = nir_block_cf_tree_next(b)) {
      bool any_active = more != 0;
      for (unsigned k = 0; !any_active && k < nkilled; ++k)
         any_active = rem[k] > 0;
      if (!any_active)
         break;

      nir_foreach_instr(instr, b) {
         const nir_def *def = nir_instr_def(instr);
         const struct value *value = def ? &s->values[def->index] : NULL;
         if (value && value->scan == s->scan && value->pair &&
             value->pair <= count) {
            /* It moves. From here on, its result was live before, and its
             * killed pre-dominating inputs stop being saved once their last
             * original use in this arm is passed. */
            const struct pair *pair = &pairs[value->pair - 1];
            if (pair->last >= count)
               more -= (int)pair->halves;
            if (nkilled)
               nir_foreach_src(instr, dec_killed_use, &uctx);
            continue;
         }

         if (commit) {
            const int v = (int)s->at[instr->index] + more;
            s->at[instr->index] = v > 0 ? (unsigned)v : 0;
         } else if (more > 0 && (int)s->at[instr->index] + more > (int)limit) {
            ok = false;
            goto done;
         }
      }

      if (commit) {
         const int v = (int)s->out[b->index] + more;
         s->out[b->index] = v > 0 ? (unsigned)v : 0;
      } else if (more > 0 && (int)s->out[b->index] + more > (int)limit) {
         ok = false;
         goto done;
      }
   }

done:
   if (rem != rem_stack)
      free(rem);
   return ok;
}

static bool
try_hoist(struct hoist_state *s, nir_if *nif)
{
   /* If all lanes take the same arm, only that one runs. */
   if (!nir_src_is_divergent(&nif->condition))
      return false;

   nir_block *pre = nir_cf_node_as_block(nir_cf_node_prev(&nif->cf_node));
   if (nir_block_is_unreachable(pre))
      return false;

   s->scan++;
   gather_arm(s, pre, &nif->then_list, &s->then_instrs);
   gather_arm(s, pre, &nif->else_list, &s->else_instrs);
   if (!s->then_instrs.size || !s->else_instrs.size)
      return false;

   find_pairs(s, pre);
   bool any_load = false;
   util_dynarray_foreach(&s->pairs, struct pair, pair) {
      const uint32_t i = pair - (struct pair *)util_dynarray_begin(&s->pairs);
      nir_def *t = nir_instr_def(pair->t), *e = nir_instr_def(pair->e);
      pair->halves = def_halves(t);
      pair->last = last_pair_to_read(s, e, last_pair_to_read(s, t, i));
      any_load |= is_load(pair->t);
   }
   if (!any_load)
      return false;

   find_killed_pre(s, nif, pre);

   /* The shader has as many threads as its peak allows, so the rest of it can
    * use as many registers for free: up to where ray tracing shaders spill, and
    * at least as many as the hardware has for all of its threads. */
   const unsigned shared_limit =
      MAX2(MIN2(s->peak, AGX_AGX3B_RT_REGISTER_BUDGET),
           agx_occupancy_for_register_count(0).max_registers);
   const unsigned then_limit = MAX2(arm_peak(s, &nif->then_list), shared_limit);
   const unsigned else_limit = MAX2(arm_peak(s, &nif->else_list), shared_limit);
   const unsigned pre_limit = MAX2(then_limit, else_limit);

   find_prefixes(s);
   uint32_t count = 0;
   int live = 0;
   unsigned tries = 0;
   int min_failed_live = INT32_MAX;
   util_dynarray_foreach_reverse(&s->prefixes, struct prefix, prefix) {
      if ((int)s->out[pre->index] + prefix->most > (int)pre_limit)
         continue;
      if (prefix->live >= min_failed_live)
         continue;
      if (check_arm(s, &nif->then_list, prefix->count, then_limit, false,
                    true) &&
          check_arm(s, &nif->else_list, prefix->count, else_limit, false,
                    false)) {
         count = prefix->count;
         live = prefix->live;
         break;
      }
      min_failed_live = MIN2(min_failed_live, prefix->live);
      if (++tries == MAX_TRIES)
         break;
   }
   if (!count)
      return false;

   check_arm(s, &nif->then_list, count, then_limit, true, true);
   check_arm(s, &nif->else_list, count, else_limit, true, false);

   const struct pair *pairs = util_dynarray_begin(&s->pairs);
   const unsigned *freed = util_dynarray_begin(&s->freed);
   int cur = (int)s->out[pre->index];
   for (uint32_t i = 0; i < count; ++i) {
      if (pairs[i].last > i)
         cur += (int)pairs[i].halves;
      s->at[pairs[i].t->index] = cur > 0 ? (unsigned)cur : 0;
      cur -= (int)freed[i];
      nir_instr_remove(pairs[i].t);
      nir_instr_insert_after_block(pre, pairs[i].t);
      nir_def_rewrite_uses(nir_instr_def(pairs[i].e),
                           nir_instr_def(pairs[i].t));
      nir_instr_remove(pairs[i].e);
   }
   const int new_out = (int)s->out[pre->index] + live;
   s->out[pre->index] = new_out > 0 ? (unsigned)new_out : 0;
   return true;
}

struct postdom_use_info {
   int uses;
   bool live_out;
   bool active;
};

struct postdom_src_ctx {
   const struct hoist_state *s;
   const struct pair *pairs;
   struct postdom_use_info *info;
   const bool *needed_in_merge;
   uint32_t count;
   bool is_merge;
   int *delta;
};

static bool
postdom_consume_src(nir_src *src, void *data)
{
   struct postdom_src_ctx *ctx = data;
   const struct value *value = &ctx->s->values[src->ssa->index];
   if (value->scan != ctx->s->scan || !value->pair || value->pair > ctx->count)
      return true;

   const uint32_t p = value->pair - 1;
   nir_def *expected =
      nir_instr_def(ctx->is_merge ? ctx->pairs[p].e : ctx->pairs[p].t);
   if (src->ssa != expected)
      return true;

   if (ctx->info[p].active && ctx->info[p].uses > 0) {
      ctx->info[p].uses--;
      if (ctx->info[p].uses == 0 && !ctx->info[p].live_out) {
         if (ctx->is_merge) {
            if (ctx->pairs[p].last < ctx->count)
               *ctx->delta += (int)ctx->pairs[p].halves;
         } else {
            if (ctx->pairs[p].last < ctx->count || ctx->needed_in_merge[p])
               *ctx->delta += (int)ctx->pairs[p].halves;
         }
         ctx->info[p].active = false;
      }
   }
   return true;
}

/* Account for hoisting `count` pairs from `(arm_list, merge)` into `pre`.
 * Unlike `(then, else)` hoisting, results used in `merge` stay live past their
 * last use in `arm_list`, while hoisted intermediates are freed while they
 * were live in `arm_list`. */
static bool
check_arm_postdom(struct hoist_state *s, struct exec_list *arm_list,
                  uint32_t count, const bool *needed_in_merge, unsigned limit,
                  bool commit)
{
   const struct pair *pairs = util_dynarray_begin(&s->pairs);
   struct postdom_use_info *info =
      rzalloc_array(s->mem_ctx, struct postdom_use_info, count);
   if (!info)
      return false;

   const bool single_block = first_block(arm_list) == last_block(arm_list);
   int delta = 0;
   for (uint32_t i = 0; i < count; ++i) {
      if (pairs[i].last >= count)
         delta += (int)pairs[i].halves;

      nir_def *t = nir_instr_def(pairs[i].t);
      nir_block *t_blk = pairs[i].t->block;
      nir_foreach_use_including_if(use, t) {
         if (nir_src_is_if(use)) {
            info[i].live_out = true;
         } else if (nir_src_use_instr(use)->block == t_blk) {
            info[i].uses++;
         } else {
            info[i].live_out = true;
         }
      }
   }

   bool ok = true;
   const nir_block *end = nir_block_cf_tree_next(last_block(arm_list));
   for (nir_block *b = first_block(arm_list); b != end;
        b = nir_block_cf_tree_next(b)) {
      struct postdom_src_ctx src_ctx = {
         .s = s,
         .pairs = pairs,
         .info = info,
         .needed_in_merge = needed_in_merge,
         .count = count,
         .is_merge = false,
         .delta = &delta,
      };

      nir_foreach_instr(instr, b) {
         const nir_def *def = nir_instr_def(instr);
         const struct value *value = def ? &s->values[def->index] : NULL;
         if (value && value->scan == s->scan && value->pair &&
             value->pair <= count && pairs[value->pair - 1].t == instr) {
            const uint32_t p = value->pair - 1;
            nir_foreach_src(instr, postdom_consume_src, &src_ctx);

            if (pairs[p].last >= count) {
               if (!info[p].live_out) {
                  if (info[p].uses > 0 || !needed_in_merge[p]) {
                     delta -= (int)pairs[p].halves;
                     info[p].active = info[p].uses > 0;
                  }
               } else if (single_block) {
                  /* Already live out of the arm's single block (e.g. a merge
                   * phi), so from here on it adds zero extra pressure. */
                  delta -= (int)pairs[p].halves;
               }
            } else if (!info[p].live_out && info[p].uses > 0) {
               delta -= (int)pairs[p].halves;
               info[p].active = true;
            }
            continue;
         }

         const unsigned next_at =
            (unsigned)MAX2(0, (int)s->at[instr->index] + delta);
         if (commit) {
            s->at[instr->index] = next_at;
            s->peak = MAX2(s->peak, next_at);
         } else if (next_at > limit) {
            ok = false;
            goto done;
         }

         if (instr->type != nir_instr_type_phi)
            nir_foreach_src(instr, postdom_consume_src, &src_ctx);
      }

      const unsigned next_out =
         (unsigned)MAX2(0, (int)s->out[b->index] + delta);
      if (commit) {
         s->out[b->index] = next_out;
         s->peak = MAX2(s->peak, next_out);
      } else if (next_out > limit) {
         ok = false;
         goto done;
      }
   }

done:
   ralloc_free(info);
   return ok;
}

static bool
check_other_arm_postdom(struct hoist_state *s, struct exec_list *other_list,
                        unsigned extra_halves, unsigned limit, bool commit)
{
   if (!extra_halves)
      return true;

   const nir_block *end = nir_block_cf_tree_next(last_block(other_list));
   for (nir_block *b = first_block(other_list); b != end;
        b = nir_block_cf_tree_next(b)) {
      nir_foreach_instr(instr, b) {
         const unsigned next_at = s->at[instr->index] + extra_halves;
         if (commit) {
            s->at[instr->index] = next_at;
            s->peak = MAX2(s->peak, next_at);
         } else if (next_at > limit) {
            return false;
         }
      }

      const unsigned next_out = s->out[b->index] + extra_halves;
      if (commit) {
         s->out[b->index] = next_out;
         s->peak = MAX2(s->peak, next_out);
      } else if (next_out > limit) {
         return false;
      }
   }
   return true;
}

static bool
check_merge_postdom(struct hoist_state *s, nir_block *merge, uint32_t count,
                    const bool *needed_in_merge, unsigned limit, bool commit)
{
   const struct pair *pairs = util_dynarray_begin(&s->pairs);
   struct postdom_use_info *info =
      rzalloc_array(s->mem_ctx, struct postdom_use_info, count);
   if (!info)
      return false;

   int delta = 0;
   for (uint32_t i = 0; i < count; ++i) {
      if (pairs[i].last >= count && needed_in_merge[i])
         delta += (int)pairs[i].halves;

      if (pairs[i].last < count) {
         nir_def *e = nir_instr_def(pairs[i].e);
         nir_foreach_use_including_if(use, e) {
            if (nir_src_is_if(use) || nir_src_use_instr(use)->block != merge)
               info[i].live_out = true;
            else
               info[i].uses++;
         }
      }
   }

   struct postdom_src_ctx src_ctx = {
      .s = s,
      .pairs = pairs,
      .info = info,
      .needed_in_merge = needed_in_merge,
      .count = count,
      .is_merge = true,
      .delta = &delta,
   };

   bool ok = true;
   nir_foreach_instr(instr, merge) {
      const nir_def *def = nir_instr_def(instr);
      const struct value *value = def ? &s->values[def->index] : NULL;
      if (value && value->scan == s->scan && value->pair &&
          value->pair <= count && pairs[value->pair - 1].e == instr) {
         const uint32_t p = value->pair - 1;
         nir_foreach_src(instr, postdom_consume_src, &src_ctx);

         if (pairs[p].last >= count && needed_in_merge[p]) {
            delta -= (int)pairs[p].halves;
         } else if (pairs[p].last < count && !info[p].live_out &&
                    info[p].uses > 0) {
            delta -= (int)pairs[p].halves;
            info[p].active = true;
         }
         continue;
      }

      const unsigned next_at =
         (unsigned)MAX2(0, (int)s->at[instr->index] + delta);
      if (commit) {
         s->at[instr->index] = next_at;
         s->peak = MAX2(s->peak, next_at);
      } else if (next_at > limit) {
         ok = false;
         goto done;
      }
   }

done:
   ralloc_free(info);
   return ok;
}

static bool
try_hoist_postdom_arm(struct hoist_state *s, nir_block *pre,
                      struct exec_list *arm_list, struct exec_list *other_list,
                      nir_block *merge, bool arms_write_mem)
{
   s->scan++;
   gather_arm_ex(s, pre, arm_list, &s->then_instrs, true, arms_write_mem);
   if (!s->then_instrs.size)
      return false;

   gather_merge(s, pre, merge, &s->else_instrs, arms_write_mem);
   if (!s->else_instrs.size)
      return false;

   find_pairs(s, pre);
   bool any_load = false;
   util_dynarray_foreach(&s->pairs, struct pair, pair) {
      const uint32_t i = pair - (struct pair *)util_dynarray_begin(&s->pairs);
      nir_def *t = nir_instr_def(pair->t), *e = nir_instr_def(pair->e);
      pair->halves = def_halves(t);
      pair->last = last_pair_to_read(s, e, last_pair_to_read(s, t, i));
      any_load |= is_load(pair->t);
   }
   if (!any_load)
      return false;

   /* Match try_hoist(): keep full-occupancy shaders in their tier, and cap
    * shared headroom at AGX_AGX3B_RT_REGISTER_BUDGET so medium-GPR shaders do
    * not drop occupancy tiers and spilling shaders do not hoist loads across
    * hot loops under a higher peak elsewhere in the shader. */
   const unsigned postdom_shared =
      MAX2(MIN2(s->peak, AGX_AGX3B_RT_REGISTER_BUDGET),
           agx_occupancy_for_register_count(0).max_registers);
   const unsigned arm_limit = MAX2(arm_peak(s, arm_list), postdom_shared);
   const unsigned other_limit = MAX2(arm_peak(s, other_list), postdom_shared);
   const unsigned merge_limit = MAX2(block_peak(s, merge), postdom_shared);
   const unsigned pre_limit = MAX2(MAX2(arm_limit, other_limit), merge_limit);

   find_prefixes(s);
   if (!s->prefixes.size)
      return false;

   const uint32_t total_pairs =
      util_dynarray_num_elements(&s->pairs, struct pair);
   const struct pair *pairs = util_dynarray_begin(&s->pairs);
   uint32_t *merge_last = rzalloc_array(s->mem_ctx, uint32_t, total_pairs);
   bool *needed_in_merge = rzalloc_array(s->mem_ctx, bool, total_pairs);
   if (!merge_last || !needed_in_merge) {
      ralloc_free(merge_last);
      ralloc_free(needed_in_merge);
      return false;
   }
   for (uint32_t i = 0; i < total_pairs; ++i)
      merge_last[i] = last_pair_to_read(s, nir_instr_def(pairs[i].e), i);

   uint32_t count = 0;
   unsigned live = 0, most = 0, extra_other = 0, tries = 0;
   util_dynarray_foreach_reverse(&s->prefixes, struct prefix, prefix) {
      if (s->out[pre->index] + prefix->most > pre_limit)
         continue;

      unsigned merge_extra = 0;
      for (uint32_t i = 0; i < prefix->count; ++i) {
         const bool need =
            pairs[i].last >= prefix->count && merge_last[i] >= prefix->count;
         needed_in_merge[i] = need;
         if (need)
            merge_extra += pairs[i].halves;
      }

      if (check_arm_postdom(s, arm_list, prefix->count, needed_in_merge,
                            arm_limit, false) &&
          check_other_arm_postdom(s, other_list, merge_extra, other_limit,
                                  false) &&
          check_merge_postdom(s, merge, prefix->count, needed_in_merge,
                              merge_limit, false)) {
         count = prefix->count;
         live = prefix->live;
         most = prefix->most;
         extra_other = merge_extra;
         break;
      }
      if (++tries == MAX_TRIES)
         break;
   }

   if (!count) {
      ralloc_free(merge_last);
      ralloc_free(needed_in_merge);
      return false;
   }

   check_arm_postdom(s, arm_list, count, needed_in_merge, arm_limit, true);
   check_other_arm_postdom(s, other_list, extra_other, other_limit, true);
   check_merge_postdom(s, merge, count, needed_in_merge, merge_limit, true);

   for (uint32_t i = 0; i < count; ++i) {
      const unsigned hoisted_at = s->out[pre->index] + most;
      s->at[pairs[i].t->index] = hoisted_at;
      s->peak = MAX2(s->peak, hoisted_at);
      nir_instr_remove(pairs[i].t);
      nir_instr_insert_after_block(pre, pairs[i].t);
      nir_def_rewrite_uses(nir_instr_def(pairs[i].e),
                           nir_instr_def(pairs[i].t));
      nir_instr_remove(pairs[i].e);
   }
   s->out[pre->index] += live;
   s->peak = MAX2(s->peak, s->out[pre->index]);

   ralloc_free(merge_last);
   ralloc_free(needed_in_merge);
   return true;
}

static bool
try_hoist_postdom(struct hoist_state *s, nir_if *nif)
{
   nir_cf_node *next = nir_cf_node_next(&nif->cf_node);
   if (!next || next->type != nir_cf_node_block)
      return false;

   nir_block *pre = nir_cf_node_as_block(nir_cf_node_prev(&nif->cf_node));
   nir_block *merge = nir_cf_node_as_block(next);
   if (nir_block_is_unreachable(pre) || nir_block_is_unreachable(merge))
      return false;

   /* Every active lane entering `nif` must reach `merge` without stopping or
    * crossing a barrier so hoisting `(arm, merge) -> pre` is non-speculative. */
   if (cf_list_may_stop_lanes_ex(&nif->then_list, true) ||
       cf_list_may_stop_lanes_ex(&nif->else_list, true))
      return false;

   const bool arms_write_mem = cf_list_may_write_memory(&nif->then_list) ||
                               cf_list_may_write_memory(&nif->else_list);

   bool progress = false;
   progress |= try_hoist_postdom_arm(s, pre, &nif->then_list, &nif->else_list,
                                     merge, arms_write_mem);
   progress |= try_hoist_postdom_arm(s, pre, &nif->else_list, &nif->then_list,
                                     merge, arms_write_mem);
   return progress;
}

static bool
hoist_in_cf_list(struct hoist_state *s, struct exec_list *list)
{
   bool progress = false;
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         progress |= hoist_in_cf_list(s, &nif->then_list);
         progress |= hoist_in_cf_list(s, &nif->else_list);
         progress |= try_hoist(s, nif);
         progress |= try_hoist_postdom(s, nif);
      } else if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         progress |= hoist_in_cf_list(s, &loop->body);
         progress |= hoist_in_cf_list(s, &loop->continue_list);
      }
   }
   return progress;
}

struct live_walk {
   BITSET_WORD *live;
   unsigned halves;
};

static bool
walk_src(nir_src *src, void *data)
{
   struct live_walk *walk = data;
   if (!BITSET_TEST(walk->live, src->ssa->index)) {
      BITSET_SET(walk->live, src->ssa->index);
      walk->halves += def_halves(src->ssa);
   }
   return true;
}

static void
estimate_pressure(struct hoist_state *s)
{
   nir_def **defs = rzalloc_array(s->mem_ctx, nir_def *, s->impl->ssa_alloc);
   nir_foreach_block(block, s->impl) {
      nir_foreach_instr(instr, block) {
         nir_def *def = nir_instr_def(instr);
         if (def)
            defs[def->index] = def;
      }
   }

   const unsigned words = BITSET_WORDS(s->impl->ssa_alloc);
   struct live_walk walk = {
      .live = ralloc_array(s->mem_ctx, BITSET_WORD, words),
   };
   nir_foreach_block(block, s->impl) {
      memset(walk.live, 0, words * sizeof(BITSET_WORD));
      walk.halves = 0;
      U_SPARSE_BITSET_FOREACH_SET(&block->live_out, i) {
         if (defs[i]) {
            BITSET_SET(walk.live, i);
            walk.halves += def_halves(defs[i]);
         }
      }

      nir_if *nif = nir_block_get_following_if(block);
      if (nif)
         walk_src(&nif->condition, &walk);
      s->out[block->index] = walk.halves;
      s->peak = MAX2(s->peak, walk.halves);

      nir_foreach_instr_reverse(instr, block) {
         /* The blocks before this one hold the inputs of the phis. */
         if (instr->type != nir_instr_type_phi)
            nir_foreach_src(instr, walk_src, &walk);
         s->at[instr->index] = walk.halves;
         s->peak = MAX2(s->peak, walk.halves);

         nir_def *def = nir_instr_def(instr);
         if (def && BITSET_TEST(walk.live, def->index)) {
            BITSET_CLEAR(walk.live, def->index);
            walk.halves -= def_halves(def);
         }
      }
   }
}

static bool
block_has_load(nir_block *block)
{
   nir_foreach_instr(instr, block) {
      if (is_load(instr))
         return true;
   }
   return false;
}

/* Whether some divergent if has a load in both arms, or some if has a load in
 * an arm and in its immediately following post-dominating merge block. */
static bool
has_candidate(struct exec_list *list, bool *has_load)
{
   bool load = false;
   foreach_list_typed(nir_cf_node, node, node, list) {
      switch (node->type) {
      case nir_cf_node_block:
         nir_foreach_instr(instr, nir_cf_node_as_block(node))
            load |= is_load(instr);
         break;
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         bool then_load = false, else_load = false;
         if (has_candidate(&nif->then_list, &then_load) ||
             has_candidate(&nif->else_list, &else_load) ||
             (then_load && else_load && nir_src_is_divergent(&nif->condition)))
            return true;
         if (then_load || else_load) {
            nir_cf_node *next = nir_cf_node_next(node);
            if (next && next->type == nir_cf_node_block &&
                block_has_load(nir_cf_node_as_block(next)))
               return true;
         }
         load |= then_load || else_load;
         break;
      }
      case nir_cf_node_loop: {
         nir_loop *loop = nir_cf_node_as_loop(node);
         if (has_candidate(&loop->body, &load) ||
             has_candidate(&loop->continue_list, &load))
            return true;
         break;
      }
      default:
         break;
      }
   }
   *has_load |= load;
   return false;
}

static bool
has_any_if(struct exec_list *list)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_if)
         return true;
      if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         if (has_any_if(&loop->body) || has_any_if(&loop->continue_list))
            return true;
      }
   }
   return false;
}

static bool
is_cf_hoist_mem_op(const nir_instr *instr)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   const nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
   return op == nir_intrinsic_load_constant_agx ||
          op == nir_intrinsic_load_agx ||
          op == nir_intrinsic_global_atomic_agx;
}

/* Whether some divergent if has an inner if containing a load or global
 * atomic in both arms (necessary for try_hoist_leading_if). */
static bool
has_leading_if_candidate(struct exec_list *list, bool *has_if_mem,
                         bool *has_mem)
{
   bool local_if_mem = false;
   bool local_mem = false;
   foreach_list_typed(nir_cf_node, node, node, list) {
      switch (node->type) {
      case nir_cf_node_block:
         if (!local_mem) {
            nir_foreach_instr(instr, nir_cf_node_as_block(node)) {
               if (is_cf_hoist_mem_op(instr)) {
                  local_mem = true;
                  break;
               }
            }
         }
         break;
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         bool then_if_mem = false, else_if_mem = false;
         bool then_mem = false, else_mem = false;
         if (has_leading_if_candidate(&nif->then_list, &then_if_mem,
                                      &then_mem) ||
             has_leading_if_candidate(&nif->else_list, &else_if_mem,
                                      &else_mem))
            return true;
         if (then_if_mem && else_if_mem &&
             nir_src_is_divergent(&nif->condition))
            return true;
         if (then_mem || else_mem) {
            local_if_mem = true;
            local_mem = true;
         }
         break;
      }
      case nir_cf_node_loop: {
         nir_loop *loop = nir_cf_node_as_loop(node);
         bool body_if_mem = false, cont_if_mem = false;
         bool body_mem = false, cont_mem = false;
         if (has_leading_if_candidate(&loop->body, &body_if_mem, &body_mem) ||
             has_leading_if_candidate(&loop->continue_list, &cont_if_mem,
                                      &cont_mem))
            return true;
         break;
      }
      default:
         break;
      }
   }
   *has_if_mem |= local_if_mem;
   *has_mem |= local_mem;
   return false;
}

static bool
cf_hoist_atomic_op_ok(nir_atomic_op op)
{
   switch (op) {
   case nir_atomic_op_iadd:
   case nir_atomic_op_imin:
   case nir_atomic_op_umin:
   case nir_atomic_op_imax:
   case nir_atomic_op_umax:
   case nir_atomic_op_iand:
   case nir_atomic_op_ior:
   case nir_atomic_op_ixor:
   case nir_atomic_op_fadd:
   case nir_atomic_op_fmin:
   case nir_atomic_op_fmax:
      return true;
   default:
      return false;
   }
}

/* Intrinsics permitted inside a hoisted leading single-block if diamond.
 * Only invariant/reorderable loads and fire-and-forget commutative global
 * atomics (no return-value dependency, non-volatile) are allowed so cross-lane
 * execution order cannot introduce hazards or deadlocks. */
static bool
cf_hoist_intr_ok(nir_intrinsic_instr *intr)
{
   if (intr->intrinsic == nir_intrinsic_barrier &&
       nir_intrinsic_execution_scope(intr) != SCOPE_NONE)
      return false;
   if (agx_nir_reads_active_lanes(intr))
      return false;

   switch (intr->intrinsic) {
   case nir_intrinsic_load_preamble:
      return true;
   case nir_intrinsic_load_constant_agx:
   case nir_intrinsic_load_agx:
      return nir_intrinsic_can_reorder(intr);
   case nir_intrinsic_global_atomic_agx:
      return nir_def_is_unused(&intr->def) &&
             !(nir_intrinsic_access(intr) & ACCESS_VOLATILE) &&
             cf_hoist_atomic_op_ok(nir_intrinsic_atomic_op(intr));
   default:
      return false;
   }
}

static bool
cf_hoist_is_pure_movable(const nir_instr *instr)
{
   if (instr->type == nir_instr_type_alu ||
       instr->type == nir_instr_type_load_const)
      return true;
   if (instr->type == nir_instr_type_intrinsic)
      return nir_instr_as_intrinsic(instr)->intrinsic ==
             nir_intrinsic_load_preamble;
   return false;
}

/* Instructions in an arm's leading block before the inner if that a hoisted
 * inner if may legally move ahead of. */
static bool
cf_hoist_can_cross(const nir_instr *instr)
{
   if (cf_hoist_is_pure_movable(instr))
      return true;
   if (instr->type == nir_instr_type_intrinsic) {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic((nir_instr *)instr);
      return is_load(instr) && nir_intrinsic_can_reorder(intr);
   }
   return false;
}

struct cf_arm_map {
   struct hash_table *t_to_e; /* arm-local nir_def * -> nir_def * */
   struct hash_table *e_to_t; /* arm-local nir_def * -> nir_def * */
};

struct cf_val_map {
   /* Strictly 1-to-1 map of pre-available pairs only: every (dt, de) here
    * either already dominates `pre` on both sides or is recorded in
    * hoist_t/hoist_e to be moved/rewritten into `pre`. */
   struct hash_table *t_to_e; /* nir_def * -> nir_def * */
   struct hash_table *e_to_t; /* nir_def * -> nir_def * */
   struct util_dynarray hoist_t; /* nir_instr * from then-side */
   struct util_dynarray hoist_e; /* nir_instr * from else-side */
   nir_block *pre;
   nir_block *then_lead;
   nir_block *else_lead;
};

struct cf_hoist_ctx {
   struct set *hoisted_ifs;  /* nir_if * already counted in path budget */
   struct set *hoisted_defs; /* nir_instr * lead defs already counted */
};

static bool cf_match_def(struct cf_val_map *m, nir_def *dt, nir_def *de);

static bool
cf_match_instr_body(struct cf_val_map *m, nir_instr *it, nir_instr *ie)
{
   if (it->type != ie->type)
      return false;
   const nir_def *dt = nir_instr_def(it), *de = nir_instr_def(ie);
   if ((dt != NULL) != (de != NULL))
      return false;
   if (dt && (dt->num_components != de->num_components ||
              dt->bit_size != de->bit_size))
      return false;

   switch (it->type) {
   case nir_instr_type_load_const: {
      const nir_load_const_instr *lt = nir_instr_as_load_const(it);
      const nir_load_const_instr *le = nir_instr_as_load_const(ie);
      for (unsigned c = 0; c < dt->num_components; ++c) {
         if (nir_const_value_as_uint(lt->value[c], dt->bit_size) !=
             nir_const_value_as_uint(le->value[c], dt->bit_size))
            return false;
      }
      return true;
   }
   case nir_instr_type_alu: {
      const nir_alu_instr *at = nir_instr_as_alu(it);
      const nir_alu_instr *ae = nir_instr_as_alu(ie);
      if (at->op != ae->op || at->fp_math_ctrl != ae->fp_math_ctrl ||
          at->no_signed_wrap != ae->no_signed_wrap ||
          at->no_unsigned_wrap != ae->no_unsigned_wrap)
         return false;
      for (unsigned i = 0; i < nir_op_infos[at->op].num_inputs; ++i) {
         const unsigned comps = nir_ssa_alu_instr_src_components(at, i);
         for (unsigned c = 0; c < comps; ++c) {
            if (at->src[i].swizzle[c] != ae->src[i].swizzle[c])
               return false;
         }
         if (!cf_match_def(m, at->src[i].src.ssa, ae->src[i].src.ssa))
            return false;
      }
      return true;
   }
   case nir_instr_type_intrinsic: {
      nir_intrinsic_instr *at = nir_instr_as_intrinsic(it);
      nir_intrinsic_instr *ae = nir_instr_as_intrinsic(ie);
      if (at->intrinsic != ae->intrinsic ||
          at->num_components != ae->num_components)
         return false;
      if (!cf_hoist_intr_ok(at) || !cf_hoist_intr_ok(ae))
         return false;
      const nir_intrinsic_info *info = &nir_intrinsic_infos[at->intrinsic];
      for (unsigned i = 0; i < info->num_index_slots; ++i) {
         if (at->const_index[i] != ae->const_index[i])
            return false;
      }
      for (unsigned i = 0; i < info->num_srcs; ++i) {
         if (!cf_match_def(m, at->src[i].ssa, ae->src[i].ssa))
            return false;
      }
      return true;
   }
   default:
      return false;
   }
}

static bool
cf_match_def(struct cf_val_map *m, nir_def *dt, nir_def *de)
{
   if (dt == de)
      return nir_block_dominates(nir_def_block(dt), m->pre);

   struct hash_entry *he = _mesa_hash_table_search(m->t_to_e, dt);
   if (he)
      return he->data == de;
   if (_mesa_hash_table_search(m->e_to_t, de))
      return false;

   nir_instr *it = nir_def_instr(dt);
   nir_instr *ie = nir_def_instr(de);
   const bool t_dom = nir_block_dominates(it->block, m->pre);
   const bool e_dom = nir_block_dominates(ie->block, m->pre);
   const bool t_lead = it->block == m->then_lead;
   const bool e_lead = ie->block == m->else_lead;
   if (!((t_dom || t_lead) && (e_dom || e_lead)))
      return false;
   if (!cf_hoist_is_pure_movable(it) || !cf_hoist_is_pure_movable(ie))
      return false;
   if (!cf_match_instr_body(m, it, ie))
      return false;

   if (_mesa_hash_table_search(m->t_to_e, dt) ||
       _mesa_hash_table_search(m->e_to_t, de))
      return false;

   _mesa_hash_table_insert(m->t_to_e, dt, de);
   _mesa_hash_table_insert(m->e_to_t, de, dt);
   if (t_lead || e_lead) {
      util_dynarray_append(&m->hoist_t, it);
      util_dynarray_append(&m->hoist_e, ie);
   }
   return true;
}

static bool
cf_match_arm_src(struct cf_val_map *m, struct cf_arm_map *arm,
                 nir_block *bt, nir_block *be, nir_def *st, nir_def *se)
{
   if (st == se)
      return nir_block_dominates(nir_def_block(st), m->pre);

   struct hash_entry *ahe = _mesa_hash_table_search(arm->t_to_e, st);
   if (ahe)
      return ahe->data == se;
   if (_mesa_hash_table_search(arm->e_to_t, se))
      return false;

   if (cf_match_def(m, st, se))
      return true;

   /* Reject if either def is already paired in the pre-available map so a
    * single instruction in then_lead/else_lead can never be paired twice and
    * hoisted/removed more than once. */
   if (_mesa_hash_table_search(m->t_to_e, st) ||
       _mesa_hash_table_search(m->e_to_t, se))
      return false;

   /* Allow matching a pure movable def located inside bt/be against an equal
    * pure movable def in the other arm, its leading block, or dominating pre.
    * Sources of sit/sie must match via cf_match_def so any hoisted def only
    * depends on pre-available values (never arm-local defs). */
   nir_instr *sit = nir_def_instr(st);
   nir_instr *sie = nir_def_instr(se);
   const bool t_arm = sit->block == bt;
   const bool e_arm = sie->block == be;
   if (!t_arm && !e_arm)
      return false;

   const bool t_lead = sit->block == m->then_lead;
   const bool e_lead = sie->block == m->else_lead;
   const bool t_ok = t_arm || t_lead || nir_block_dominates(sit->block, m->pre);
   const bool e_ok = e_arm || e_lead || nir_block_dominates(sie->block, m->pre);
   if (!t_ok || !e_ok ||
       !cf_hoist_is_pure_movable(sit) || !cf_hoist_is_pure_movable(sie) ||
       !cf_match_instr_body(m, sit, sie))
      return false;

   if (t_lead || e_lead) {
      if (_mesa_hash_table_search(m->t_to_e, st) ||
          _mesa_hash_table_search(m->e_to_t, se))
         return false;
      _mesa_hash_table_insert(m->t_to_e, st, se);
      _mesa_hash_table_insert(m->e_to_t, se, st);
      util_dynarray_append(&m->hoist_t, sit);
      util_dynarray_append(&m->hoist_e, sie);
   } else {
      /* Neither side is hoisted to `pre`: keep the mapping strictly arm-local
       * so cf_match_def() cannot use it when matching operands of an
       * instruction that will be hoisted to `pre`. */
      _mesa_hash_table_insert(arm->t_to_e, st, se);
      _mesa_hash_table_insert(arm->e_to_t, se, st);
   }
   return true;
}

static bool
cf_is_lazy_pure_arm_instr(const nir_instr *instr, nir_block *pre)
{
   if (instr->type == nir_instr_type_load_const)
      return true;
   if (!cf_hoist_is_pure_movable(instr))
      return false;
   if (instr->type == nir_instr_type_alu) {
      const nir_alu_instr *a = nir_instr_as_alu(instr);
      for (unsigned i = 0; i < nir_op_infos[a->op].num_inputs; ++i) {
         if (!nir_block_dominates(nir_def_block(a->src[i].src.ssa), pre))
            return false;
      }
   }
   return true;
}

/* Match a simple single-block arm of two candidate leading ifs. */
static bool
cf_match_simple_block(struct cf_val_map *m, struct cf_arm_map *arm,
                      nir_block *bt, nir_block *be, bool *has_mem_op)
{
   nir_instr *t_arr[MAX_CF_HOIST_ARM_INSTRS];
   nir_instr *e_arr[MAX_CF_HOIST_ARM_INSTRS];
   unsigned nt = 0, ne = 0;

   nir_foreach_instr(it, bt) {
      if (it->type == nir_instr_type_phi)
         return false;
      if (cf_is_lazy_pure_arm_instr(it, m->pre))
         continue;
      if (nt >= MAX_CF_HOIST_ARM_INSTRS)
         return false;
      t_arr[nt++] = it;
   }
   nir_foreach_instr(ie, be) {
      if (ie->type == nir_instr_type_phi)
         return false;
      if (cf_is_lazy_pure_arm_instr(ie, m->pre))
         continue;
      if (ne >= MAX_CF_HOIST_ARM_INSTRS)
         return false;
      e_arr[ne++] = ie;
   }

   if (nt != ne)
      return false;

   for (unsigned i = 0; i < nt; ++i) {
      nir_instr *it = t_arr[i], *ie = e_arr[i];
      if (it->type != ie->type)
         return false;

      if (it->type == nir_instr_type_intrinsic) {
         nir_intrinsic_instr *at = nir_instr_as_intrinsic(it);
         nir_intrinsic_instr *ae = nir_instr_as_intrinsic(ie);
         if (at->intrinsic != ae->intrinsic ||
             at->num_components != ae->num_components ||
             !cf_hoist_intr_ok(at) || !cf_hoist_intr_ok(ae))
            return false;
         if (at->intrinsic == nir_intrinsic_load_constant_agx ||
             at->intrinsic == nir_intrinsic_load_agx ||
             at->intrinsic == nir_intrinsic_global_atomic_agx)
            *has_mem_op = true;
         const nir_intrinsic_info *info = &nir_intrinsic_infos[at->intrinsic];
         for (unsigned k = 0; k < info->num_index_slots; ++k) {
            if (at->const_index[k] != ae->const_index[k])
               return false;
         }
         for (unsigned k = 0; k < info->num_srcs; ++k) {
            if (!cf_match_arm_src(m, arm, bt, be, at->src[k].ssa,
                                  ae->src[k].ssa))
               return false;
         }
      } else if (it->type == nir_instr_type_alu) {
         const nir_alu_instr *at = nir_instr_as_alu(it);
         const nir_alu_instr *ae = nir_instr_as_alu(ie);
         if (at->op != ae->op || at->fp_math_ctrl != ae->fp_math_ctrl ||
             at->no_signed_wrap != ae->no_signed_wrap ||
             at->no_unsigned_wrap != ae->no_unsigned_wrap)
            return false;
         for (unsigned k = 0; k < nir_op_infos[at->op].num_inputs; ++k) {
            const unsigned comps = nir_ssa_alu_instr_src_components(at, k);
            for (unsigned c = 0; c < comps; ++c) {
               if (at->src[k].swizzle[c] != ae->src[k].swizzle[c])
                  return false;
            }
            if (!cf_match_arm_src(m, arm, bt, be, at->src[k].src.ssa,
                                  ae->src[k].src.ssa))
               return false;
         }
      } else {
         return false;
      }

      nir_def *dt = nir_instr_def(it), *de = nir_instr_def(ie);
      if (dt && de) {
         if (_mesa_hash_table_search(m->t_to_e, dt) ||
             _mesa_hash_table_search(m->e_to_t, de) ||
             _mesa_hash_table_search(arm->t_to_e, dt) ||
             _mesa_hash_table_search(arm->e_to_t, de))
            return false;
         _mesa_hash_table_insert(arm->t_to_e, dt, de);
         _mesa_hash_table_insert(arm->e_to_t, de, dt);
      }
   }

   return true;
}

/* Verify that every def inside `b` is only consumed within `b` or by a merge
 * phi in `after`. (Instructions hoisted out of `b` to `pre` are allowed to
 * escape.) */
static bool
cf_arm_defs_stay_local(nir_block *b, nir_block *after,
                       const struct util_dynarray *hoisted)
{
   nir_foreach_instr(instr, b) {
      nir_def *def = nir_instr_def(instr);
      if (!def)
         continue;

      bool is_hoisted = false;
      util_dynarray_foreach(hoisted, nir_instr *, hi) {
         if (*hi == instr) {
            is_hoisted = true;
            break;
         }
      }
      if (is_hoisted)
         continue;

      nir_foreach_use_including_if(use, def) {
         if (nir_src_is_if(use))
            return false;
         nir_instr *ui = nir_src_use_instr(use);
         if (ui->block == b)
            continue;
         if (ui->block == after && ui->type == nir_instr_type_phi)
            continue;
         return false;
      }
   }
   return true;
}

static bool
cf_def_escapes_inner_if(nir_def *def, nir_if *inner, nir_block *inner_t,
                        nir_block *inner_e, nir_block *inner_after)
{
   nir_foreach_use_including_if(use, def) {
      if (nir_src_is_if(use)) {
         if (nir_src_use_if(use) != inner)
            return true;
         continue;
      }
      nir_instr *ui = nir_src_use_instr(use);
      if (ui->block == inner_t || ui->block == inner_e)
         continue;
      if (ui->block == inner_after && ui->type == nir_instr_type_phi)
         continue;
      return true;
   }
   return false;
}

static void
cf_hoist_pair_to_pre(nir_block *pre, nir_instr *it, nir_instr *ie,
                     struct set *removed)
{
   if (it == ie)
      return;

   const bool t_dom = nir_block_dominates(it->block, pre);
   const bool e_dom = nir_block_dominates(ie->block, pre);

   if (e_dom && !t_dom) {
      assert(!_mesa_set_search(removed, it));
      if (!_mesa_set_search(removed, it) &&
          nir_instr_def(it) != nir_instr_def(ie)) {
         nir_def_rewrite_uses(nir_instr_def(it), nir_instr_def(ie));
         nir_instr_remove(it);
         _mesa_set_add(removed, it);
      }
      return;
   }

   if (!t_dom) {
      assert(!_mesa_set_search(removed, it));
      if (!_mesa_set_search(removed, it)) {
         nir_instr_remove(it);
         nir_instr_insert_after_block(pre, it);
      }
   }

   if (!e_dom && nir_instr_def(ie) != nir_instr_def(it)) {
      assert(!_mesa_set_search(removed, ie));
      if (!_mesa_set_search(removed, ie)) {
         nir_def_rewrite_uses(nir_instr_def(ie), nir_instr_def(it));
         nir_instr_remove(ie);
         _mesa_set_add(removed, ie);
      }
   }
}

/* Hoist an identical leading single-block if diamond out of both arms of a
 * divergent outer if. */
static bool
try_hoist_leading_if(nir_if *nif, struct cf_hoist_ctx *ctx,
                     unsigned path_halves, unsigned *out_added_halves)
{
   nir_block *pre = nir_cf_node_as_block(nir_cf_node_prev(&nif->cf_node));
   if (nir_block_is_unreachable(pre))
      return false;

   nir_cf_node *t0 =
      exec_node_data(nir_cf_node, exec_list_get_head(&nif->then_list), node);
   nir_cf_node *e0 =
      exec_node_data(nir_cf_node, exec_list_get_head(&nif->else_list), node);
   if (!t0 || !e0 || t0->type != nir_cf_node_block ||
       e0->type != nir_cf_node_block)
      return false;

   nir_cf_node *t1 = nir_cf_node_next(t0);
   nir_cf_node *e1 = nir_cf_node_next(e0);
   if (!t1 || !e1 || t1->type != nir_cf_node_if || e1->type != nir_cf_node_if)
      return false;

   nir_block *bt_lead = nir_cf_node_as_block(t0);
   nir_block *be_lead = nir_cf_node_as_block(e0);
   nir_if *ift = nir_cf_node_as_if(t1);
   nir_if *ife = nir_cf_node_as_if(e1);

   /* Both inner ifs must be simple single-block diamonds. */
   if (exec_list_length(&ift->then_list) != 1 ||
       exec_list_length(&ift->else_list) != 1 ||
       exec_list_length(&ife->then_list) != 1 ||
       exec_list_length(&ife->else_list) != 1)
      return false;

   nir_block *ift_t = nir_if_first_then_block(ift);
   nir_block *ift_e = nir_if_first_else_block(ift);
   nir_block *ife_t = nir_if_first_then_block(ife);
   nir_block *ife_e = nir_if_first_else_block(ife);
   nir_block *ift_after = nir_cf_node_as_block(nir_cf_node_next(&ift->cf_node));
   nir_block *ife_after = nir_cf_node_as_block(nir_cf_node_next(&ife->cf_node));

   nir_foreach_instr(it, bt_lead) {
      if (!cf_hoist_can_cross(it))
         return false;
   }
   nir_foreach_instr(ie, be_lead) {
      if (!cf_hoist_can_cross(ie))
         return false;
   }

   if (cf_list_may_stop_lanes_ex(&ift->then_list, true) ||
       cf_list_may_stop_lanes_ex(&ift->else_list, true) ||
       cf_list_may_stop_lanes_ex(&ife->then_list, true) ||
       cf_list_may_stop_lanes_ex(&ife->else_list, true))
      return false;

   void *mem_ctx = ralloc_context(NULL);
   struct cf_val_map m = {
      .t_to_e = _mesa_pointer_hash_table_create(mem_ctx),
      .e_to_t = _mesa_pointer_hash_table_create(mem_ctx),
      .pre = pre,
      .then_lead = bt_lead,
      .else_lead = be_lead,
   };
   util_dynarray_init(&m.hoist_t, mem_ctx);
   util_dynarray_init(&m.hoist_e, mem_ctx);

   struct cf_arm_map arm_then = {
      .t_to_e = _mesa_pointer_hash_table_create(mem_ctx),
      .e_to_t = _mesa_pointer_hash_table_create(mem_ctx),
   };
   struct cf_arm_map arm_else = {
      .t_to_e = _mesa_pointer_hash_table_create(mem_ctx),
      .e_to_t = _mesa_pointer_hash_table_create(mem_ctx),
   };

   bool has_mem_op = false;
   bool ok = cf_match_def(&m, ift->condition.ssa, ife->condition.ssa);
   ok = ok && cf_match_simple_block(&m, &arm_then, ift_t, ife_t, &has_mem_op);
   ok = ok && cf_match_simple_block(&m, &arm_else, ift_e, ife_e, &has_mem_op);
   ok = ok && has_mem_op;

   struct util_dynarray phi_t_arr, phi_e_arr;
   util_dynarray_init(&phi_t_arr, mem_ctx);
   util_dynarray_init(&phi_e_arr, mem_ctx);
   unsigned out_halves = 0;

   if (ok) {
      nir_instr *pt = nir_block_first_instr(ift_after);
      nir_instr *pe = nir_block_first_instr(ife_after);
      while (pt && pt->type == nir_instr_type_phi && pe &&
             pe->type == nir_instr_type_phi) {
         nir_phi_instr *pht = nir_instr_as_phi(pt);
         nir_phi_instr *phe = nir_instr_as_phi(pe);
         if (pht->def.num_components != phe->def.num_components ||
             pht->def.bit_size != phe->def.bit_size) {
            ok = false;
            break;
         }
         nir_def *tt = NULL, *te = NULL, *et = NULL, *ee = NULL;
         nir_foreach_phi_src(s, pht) {
            if (s->pred == ift_t)
               tt = s->src.ssa;
            else if (s->pred == ift_e)
               te = s->src.ssa;
         }
         nir_foreach_phi_src(s, phe) {
            if (s->pred == ife_t)
               et = s->src.ssa;
            else if (s->pred == ife_e)
               ee = s->src.ssa;
         }
         if (!tt || !te || !et || !ee ||
             !cf_match_arm_src(&m, &arm_then, ift_t, ife_t, tt, et) ||
             !cf_match_arm_src(&m, &arm_else, ift_e, ife_e, te, ee)) {
            ok = false;
            break;
         }
         out_halves += def_halves(&pht->def);
         util_dynarray_append(&phi_t_arr, pht);
         util_dynarray_append(&phi_e_arr, phe);
         pt = nir_instr_next(pt);
         pe = nir_instr_next(pe);
      }
      if ((pt && pt->type == nir_instr_type_phi) ||
          (pe && pe->type == nir_instr_type_phi))
         ok = false;
   }

   struct util_dynarray escaping_defs;
   util_dynarray_init(&escaping_defs, mem_ctx);
   unsigned lead_halves = 0, new_lead_halves = 0;

   if (ok) {
      const unsigned nh = util_dynarray_num_elements(&m.hoist_t, nir_instr *);
      nir_instr **ht = util_dynarray_begin(&m.hoist_t);
      nir_instr **he = util_dynarray_begin(&m.hoist_e);
      for (unsigned i = 0; i < nh; ++i) {
         if (nir_block_dominates(ht[i]->block, pre) ||
             nir_block_dominates(he[i]->block, pre))
            continue;
         nir_def *dt = nir_instr_def(ht[i]);
         nir_def *de = nir_instr_def(he[i]);
         if (dt &&
             (cf_def_escapes_inner_if(dt, ift, ift_t, ift_e, ift_after) ||
              (de &&
               cf_def_escapes_inner_if(de, ife, ife_t, ife_e, ife_after)))) {
            const unsigned h = def_halves(dt);
            if (h) {
               lead_halves += h;
               if (!_mesa_set_search(ctx->hoisted_defs, ht[i]) &&
                   !_mesa_set_search(ctx->hoisted_defs, he[i]))
                  new_lead_halves += h;
               util_dynarray_append(&escaping_defs, ht[i]);
            }
         }
      }
   }

   const unsigned new_out_halves =
      (_mesa_set_search(ctx->hoisted_ifs, ift) ||
       _mesa_set_search(ctx->hoisted_ifs, ife))
         ? 0
         : out_halves;

   if (ok && (out_halves > MAX_CF_HOIST_OUT_HALVES ||
              out_halves + lead_halves > MAX_CF_HOIST_DIAMOND_HALVES ||
              path_halves + new_out_halves + new_lead_halves >
                 MAX_CF_HOIST_CUMULATIVE_HALVES))
      ok = false;

   if (ok && (!cf_arm_defs_stay_local(ift_t, ift_after, &m.hoist_t) ||
              !cf_arm_defs_stay_local(ift_e, ift_after, &m.hoist_t) ||
              !cf_arm_defs_stay_local(ife_t, ife_after, &m.hoist_e) ||
              !cf_arm_defs_stay_local(ife_e, ife_after, &m.hoist_e)))
      ok = false;

   if (ok) {
      struct set *removed = _mesa_pointer_set_create(mem_ctx);
      const unsigned nh = util_dynarray_num_elements(&m.hoist_t, nir_instr *);
      nir_instr **ht = util_dynarray_begin(&m.hoist_t);
      nir_instr **he = util_dynarray_begin(&m.hoist_e);
      for (unsigned i = 0; i < nh; ++i)
         cf_hoist_pair_to_pre(pre, ht[i], he[i], removed);

      nir_cf_list extracted;
      nir_cf_extract(&extracted, nir_before_cf_node(&ift->cf_node),
                     nir_after_cf_node(&ift->cf_node));
      nir_cf_reinsert(&extracted, nir_after_block(pre));

      nir_block *new_merge =
         nir_cf_node_as_block(nir_cf_node_next(&ift->cf_node));
      const unsigned nphi =
         util_dynarray_num_elements(&phi_t_arr, nir_phi_instr *);
      nir_phi_instr **pt_a = util_dynarray_begin(&phi_t_arr);
      nir_phi_instr **pe_a = util_dynarray_begin(&phi_e_arr);
      for (unsigned i = 0; i < nphi; ++i) {
         nir_instr_remove(&pt_a[i]->instr);
         nir_instr_insert(nir_before_block(new_merge), &pt_a[i]->instr);
         nir_def_rewrite_uses(&pe_a[i]->def, &pt_a[i]->def);
         nir_instr_remove(&pe_a[i]->instr);
      }

      nir_cf_list dead;
      nir_cf_extract(&dead, nir_before_cf_node(&ife->cf_node),
                     nir_after_cf_node(&ife->cf_node));
      nir_cf_delete(&dead);

      _mesa_set_add(ctx->hoisted_ifs, ift);
      util_dynarray_foreach(&escaping_defs, nir_instr *, di)
         _mesa_set_add(ctx->hoisted_defs, *di);
      *out_added_halves = new_out_halves + new_lead_halves;
   }

   ralloc_free(mem_ctx);
   return ok;
}

static void
require_divergence(nir_function_impl *impl)
{
   if (impl->function->shader->options)
      nir_metadata_require(impl, nir_metadata_divergence);
   else
      nir_divergence_analysis_impl(impl, 0);
}

static bool
hoist_leading_ifs_in_cf_list(nir_function_impl *impl, struct exec_list *list,
                             struct cf_hoist_ctx *ctx, unsigned base_halves,
                             unsigned *out_added_halves)
{
   bool progress = false;
   unsigned list_added = 0;

   foreach_list_typed_safe(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         unsigned then_added = 0, else_added = 0;
         progress |= hoist_leading_ifs_in_cf_list(
            impl, &nif->then_list, ctx, base_halves + list_added, &then_added);
         progress |= hoist_leading_ifs_in_cf_list(
            impl, &nif->else_list, ctx, base_halves + list_added, &else_added);
         unsigned nif_added = MAX2(then_added, else_added);

         if (nir_src_is_divergent(&nif->condition)) {
            bool local_prog = false;
            unsigned diamond_added = 0;
            while (try_hoist_leading_if(nif, ctx,
                                        base_halves + list_added + nif_added,
                                        &diamond_added)) {
               nif_added += diamond_added;
               local_prog = true;
               progress = true;
               nir_progress(true, impl, nir_metadata_none);
               nir_metadata_require(impl, nir_metadata_dominance);
            }
            if (local_prog)
               require_divergence(impl);
         }
         list_added += nif_added;
      } else if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         unsigned body_added = 0, cont_added = 0;
         progress |= hoist_leading_ifs_in_cf_list(
            impl, &loop->body, ctx, base_halves + list_added, &body_added);
         progress |= hoist_leading_ifs_in_cf_list(
            impl, &loop->continue_list, ctx,
            base_halves + list_added + body_added, &cont_added);
         list_added += body_added + cont_added;
      }
   }

   *out_added_halves = list_added;
   return progress;
}

static bool
hoist_impl(nir_function_impl *impl, bool *cfg_changed)
{
   if (!has_any_if(&impl->body))
      return false;

   require_divergence(impl);

   bool cf_prog = false;
   bool has_if_mem = false, has_mem = false;
   if (has_leading_if_candidate(&impl->body, &has_if_mem, &has_mem)) {
      nir_metadata_require(impl, nir_metadata_dominance);

      void *cf_ctx_mem = ralloc_context(NULL);
      struct cf_hoist_ctx cf_ctx = {
         .hoisted_ifs = _mesa_pointer_set_create(cf_ctx_mem),
         .hoisted_defs = _mesa_pointer_set_create(cf_ctx_mem),
      };
      unsigned path_halves = 0;
      cf_prog = hoist_leading_ifs_in_cf_list(impl, &impl->body, &cf_ctx, 0,
                                             &path_halves);
      ralloc_free(cf_ctx_mem);
   }
   *cfg_changed = cf_prog;

   bool load = false;
   if (!has_candidate(&impl->body, &load))
      return cf_prog;

   nir_metadata_require(impl,
                        nir_metadata_control_flow | nir_metadata_live_defs);

   void *mem_ctx = ralloc_context(NULL);
   struct hoist_state s = {
      .mem_ctx = mem_ctx,
      .impl = impl,
      .values = rzalloc_array(mem_ctx, struct value, impl->ssa_alloc),
      .at = rzalloc_array(mem_ctx, unsigned, nir_index_instrs(impl)),
      .out = rzalloc_array(mem_ctx, unsigned, impl->num_blocks),
      .by_hash = _mesa_hash_table_u64_create(mem_ctx),
   };
   util_dynarray_init(&s.then_instrs, mem_ctx);
   util_dynarray_init(&s.else_instrs, mem_ctx);
   util_dynarray_init(&s.pairs, mem_ctx);
   util_dynarray_init(&s.freed, mem_ctx);
   util_dynarray_init(&s.prefixes, mem_ctx);
   util_dynarray_init(&s.killed, mem_ctx);

   estimate_pressure(&s);
   const bool progress = hoist_in_cf_list(&s, &impl->body);

   ralloc_free(mem_ctx);
   return progress || cf_prog;
}

bool
agx_nir_opt_hoist_if_loads(nir_shader *shader)
{
   bool progress = false;

   nir_foreach_function_impl(impl, shader) {
      bool cfg_changed = false;
      const bool hoisted =
         !impl->function->is_preamble && hoist_impl(impl, &cfg_changed);
      progress |= nir_progress(
         hoisted, impl,
         cfg_changed ? nir_metadata_none : nir_metadata_control_flow);
   }

   return progress;
}
