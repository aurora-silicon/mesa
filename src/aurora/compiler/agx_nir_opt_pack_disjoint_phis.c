/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/*
 * Pack mutually exclusive sparse merge PHIs into shared union slots.
 *
 * Uber-shaders (deferred lighting material switches, ray-tracing hit-group
 * switches, and multi-material shading cascades) often merge an acyclic tree
 * of `if / else if / ...` arms where each arm produces its own scalar fields
 * and all other arms pass a constant default (commonly 0). At the top merge
 * block, NIR keeps all fields simultaneously live across downstream texture
 * fetches and loops even though at most one arm's fields are ever non-default
 * at runtime.
 *
 * For an acyclic 2-predecessor merge tree with up to 16 leaves:
 *   1. Emit one 16-bit one-hot leaf tag PHI tree (1 half-register) carrying
 *      (1u << leaf_id) from each leaf.
 *   2. For each scalar merge PHI whose leaf values equal a constant default
 *      on at least one leaf, compute its active leaf bitmask.
 *   3. Color candidates of identical bit size with pairwise disjoint active
 *      masks into shared union slot PHI trees (discarding singleton bins).
 *   4. Unpack each packed PHI at its use blocks via `bcsel(active, slot, def)`,
 *      sharing the tag predicate per (use block, active mask).
 *   5. When the merge sits inside a loop and packed members flow into a
 *      loop-carried conditional-update reservoir (initialized to each member's
 *      default on loop entry, never read directly in the loop body outside the
 *      update merge chain, and optionally merged with the default on loop
 *      exit), carry the packed union slots and a zero-initialized 16-bit tag
 *      through the loop and exit merge, unpacking lazily at post-loop uses.
 */

#include <stdlib.h>
#include "compiler/nir/nir_builder.h"
#include "util/bitscan.h"
#include "util/bitset.h"
#include "util/u_dynarray.h"
#include "agx_nir.h"
#include "nir.h"

#define MAX_TREE_NODES 15
#define MAX_TREE_LEAVES 16
#define MIN_SAVED_HALVES 6
#define MAX_UNPACK_BLOCKS_SINGLE_LEAF 12
#define MAX_UNPACK_BLOCKS_MULTI_LEAF 8
#define MAX_RESERVOIR_DEPTH 4
#define MIN_RESERVOIR_SAVED_HALVES 4

struct tree_node {
   nir_block *block;
   nir_if *nif;
   nir_block *pred[2];
   /* >= 0: child internal node index; < 0: leaf index = -1 - child[s]. */
   int child[2];
   uint16_t leaf_mask;
   uint16_t side_mask[2];
};

struct merge_tree {
   struct tree_node nodes[MAX_TREE_NODES];
   unsigned num_nodes;
   unsigned num_leaves;
};

struct res_chain_step {
   nir_block *block;
   nir_if *nif;
   nir_block *pred[2];
   unsigned keep_side;
};

struct res_signature {
   nir_loop *loop;
   nir_block *header;
   nir_block *preheader;
   nir_block *latch;
   unsigned depth;
   struct res_chain_step steps[MAX_RESERVOIR_DEPTH];
   bool has_exit_merge;
   nir_block *exit_block;
   nir_if *exit_nif;
   nir_block *exit_pred[2];
   unsigned exit_val_side;
};

struct phi_cand {
   nir_phi_instr *phi;
   nir_def *node_val[MAX_TREE_NODES];
   nir_def *leaf_val[MAX_TREE_LEAVES];
   uint64_t default_val;
   uint16_t active_mask;
   unsigned active_popcount;
   unsigned bit_size;
   unsigned num_unpack_blocks;
   int bin_idx;
   bool has_res;
   bool res_packed;
   struct res_signature res_sig;
   nir_phi_instr *res_loop_phi;
   nir_phi_instr *res_step_phi[MAX_RESERVOIR_DEPTH];
   nir_phi_instr *res_exit_phi;
};

struct pack_bin {
   unsigned bit_size;
   uint16_t used_mask;
   unsigned count;
   struct phi_cand **members;
   unsigned cap;
   nir_def *slot_def;
   unsigned res_count;
   nir_def *res_slot_def;
};

struct unpack_task {
   struct phi_cand *cand;
   nir_block *block;
   nir_instr *earliest;
   unsigned earliest_idx;
};

static bool
block_is_merge_if(nir_block *block, nir_if **nif_out, nir_block *preds_out[2])
{
   if (!block)
      return false;

   nir_cf_node *prev = nir_cf_node_prev(&block->cf_node);
   if (!prev || prev->type != nir_cf_node_if)
      return false;

   nir_if *nif = nir_cf_node_as_if(prev);
   nir_block *p0 = nir_if_last_then_block(nif);
   nir_block *p1 = nir_if_last_else_block(nif);
   if (util_dynarray_num_elements(&block->predecessors, nir_block *) != 2 ||
       p0 == p1 || nir_block_ends_in_jump(p0) || nir_block_ends_in_jump(p1))
      return false;

   if (nif_out)
      *nif_out = nif;
   if (preds_out) {
      preds_out[0] = p0;
      preds_out[1] = p1;
   }
   return true;
}

/* Effective block where a use of a merge PHI is consumed (the incoming
 * predecessor for PHI uses, the block preceding an `if` for condition uses). */
static nir_block *
effective_use_block(nir_src *use)
{
   if (nir_src_is_if(use)) {
      nir_cf_node *prev = nir_cf_node_prev(&nir_src_use_if(use)->cf_node);
      return nir_cf_node_as_block(prev);
   }
   nir_instr *instr = nir_src_use_instr(use);
   if (instr->type == nir_instr_type_phi) {
      nir_phi_src *ps = exec_node_data(nir_phi_src, use, src);
      return ps->pred;
   }
   return instr->block;
}

static bool
scalar_packable_phi(nir_phi_instr *phi)
{
   const unsigned bits = phi->def.bit_size;
   return phi->def.num_components == 1 &&
          (bits == 16 || bits == 32 || bits == 64) &&
          !nir_def_is_unused(&phi->def);
}

/* Trace whether `val` at internal node `node_idx` reaches a PHI defined
 * directly in `target_block` via PHI chains along the current tree. */
static bool
phi_reaches_block(const struct merge_tree *t, int node_idx, nir_def *val,
                  nir_block *target_block)
{
   if (node_idx < 0)
      return false;

   const struct tree_node *n = &t->nodes[node_idx];
   nir_instr *vi = nir_def_instr(val);
   if (vi->type != nir_instr_type_phi || vi->block != n->block)
      return false;

   nir_phi_instr *vphi = nir_instr_as_phi(vi);
   for (unsigned s = 0; s < 2; ++s) {
      nir_phi_src *ps = nir_phi_get_src_from_block(vphi, n->pred[s]);
      if (!ps)
         continue;
      if (n->pred[s] == target_block) {
         nir_instr *si = nir_def_instr(ps->src.ssa);
         if (si->type == nir_instr_type_phi && si->block == target_block)
            return true;
      } else if (n->child[s] >= 0) {
         if (phi_reaches_block(t, n->child[s], ps->src.ssa, target_block))
            return true;
      }
   }
   return false;
}

static unsigned
count_phis_feeding_pred(const struct merge_tree *t, nir_block *pred)
{
   unsigned count = 0;
   nir_foreach_phi(phi, t->nodes[0].block) {
      if (!scalar_packable_phi(phi))
         continue;
      if (phi_reaches_block(t, 0, &phi->def, pred))
         count++;
   }
   return count;
}

static void
assign_tree_leaves(struct merge_tree *t, int node_idx)
{
   struct tree_node *n = &t->nodes[node_idx];
   n->leaf_mask = 0;
   for (unsigned s = 0; s < 2; ++s) {
      if (n->child[s] >= 0) {
         assign_tree_leaves(t, n->child[s]);
         n->side_mask[s] = t->nodes[n->child[s]].leaf_mask;
      } else {
         unsigned leaf = t->num_leaves++;
         n->child[s] = -1 - (int)leaf;
         n->side_mask[s] = (uint16_t)(1u << leaf);
      }
      n->leaf_mask |= n->side_mask[s];
   }
}

static bool
build_merge_tree(nir_block *root, struct merge_tree *t)
{
   memset(t, 0, sizeof(*t));
   nir_if *nif;
   nir_block *preds[2];
   if (!block_is_merge_if(root, &nif, preds) || nir_block_is_unreachable(root))
      return false;

   t->nodes[0] = (struct tree_node){
      .block = root,
      .nif = nif,
      .pred = {preds[0], preds[1]},
      .child = {-1, -1},
   };
   t->num_nodes = 1;

   /* Greedily expand the edge fed by the most root PHIs while staying within
    * the 16-leaf (16-bit tag) limit. */
   while (t->num_nodes < MAX_TREE_NODES) {
      int best_parent = -1;
      unsigned best_side = 0;
      unsigned best_feeds = 1; /* require >= 2 feeding PHIs */
      nir_if *best_nif = NULL;
      nir_block *best_preds[2] = {NULL, NULL};

      for (unsigned ni = 0; ni < t->num_nodes; ++ni) {
         for (unsigned s = 0; s < 2; ++s) {
            if (t->nodes[ni].child[s] >= 0)
               continue;
            nir_block *p = t->nodes[ni].pred[s];
            nir_if *cnif;
            nir_block *cpreds[2];
            if (!block_is_merge_if(p, &cnif, cpreds) ||
                nir_block_is_unreachable(p))
               continue;
            unsigned feeds = count_phis_feeding_pred(t, p);
            if (feeds > best_feeds) {
               best_feeds = feeds;
               best_parent = (int)ni;
               best_side = s;
               best_nif = cnif;
               best_preds[0] = cpreds[0];
               best_preds[1] = cpreds[1];
            }
         }
      }

      if (best_parent < 0)
         break;

      unsigned idx = t->num_nodes++;
      t->nodes[idx] = (struct tree_node){
         .block = t->nodes[best_parent].pred[best_side],
         .nif = best_nif,
         .pred = {best_preds[0], best_preds[1]},
         .child = {-1, -1},
      };
      t->nodes[best_parent].child[best_side] = (int)idx;
   }

   t->num_leaves = 0;
   assign_tree_leaves(t, 0);
   assert(t->num_leaves >= 2 && t->num_leaves <= MAX_TREE_LEAVES);
   return true;
}

static void
eval_phi_tree(const struct merge_tree *t, int node_idx, nir_def *val,
              struct phi_cand *cand)
{
   if (node_idx < 0) {
      unsigned leaf = (unsigned)(-1 - node_idx);
      cand->leaf_val[leaf] = val;
      return;
   }

   const struct tree_node *n = &t->nodes[node_idx];
   nir_instr *vi = nir_def_instr(val);
   if (vi->type == nir_instr_type_phi && vi->block == n->block) {
      cand->node_val[node_idx] = NULL;
      nir_phi_instr *vphi = nir_instr_as_phi(vi);
      for (unsigned s = 0; s < 2; ++s) {
         nir_phi_src *ps = nir_phi_get_src_from_block(vphi, n->pred[s]);
         eval_phi_tree(t, n->child[s], ps->src.ssa, cand);
      }
   } else {
      cand->node_val[node_idx] = val;
      unsigned m = n->leaf_mask;
      while (m) {
         unsigned leaf = u_bit_scan(&m);
         cand->leaf_val[leaf] = val;
      }
   }
}

static bool
def_const_u64(const nir_def *def, uint64_t *val_out)
{
   const nir_instr *instr = nir_def_instr(def);
   if (instr->type != nir_instr_type_load_const)
      return false;
   const nir_load_const_instr *lc = nir_instr_as_load_const(instr);
   *val_out = nir_const_value_as_uint(lc->value[0], def->bit_size);
   return true;
}

static bool
def_is_undef(const nir_def *def)
{
   return nir_def_instr(def)->type == nir_instr_type_undef;
}

static bool
analyze_candidate(const struct merge_tree *t, nir_phi_instr *phi,
                  struct phi_cand *cand)
{
   memset(cand, 0, sizeof(*cand));
   cand->phi = phi;
   cand->bit_size = phi->def.bit_size;
   cand->bin_idx = -1;

   nir_block *root = t->nodes[0].block;

   /* Count distinct effective unpack blocks and require every use to be
    * dominated by root and at least one use outside root. */
   nir_block *seen_blocks[MAX_UNPACK_BLOCKS_SINGLE_LEAF + 1];
   unsigned num_seen = 0;
   bool has_outside_root = false;

   nir_foreach_use_including_if(use, &phi->def) {
      nir_block *ub = effective_use_block(use);
      if (!ub || nir_block_is_unreachable(ub) || !nir_block_dominates(root, ub))
         return false;
      if (ub != root)
         has_outside_root = true;

      bool found = false;
      for (unsigned i = 0; i < num_seen; ++i) {
         if (seen_blocks[i] == ub) {
            found = true;
            break;
         }
      }
      if (!found) {
         if (num_seen >= MAX_UNPACK_BLOCKS_SINGLE_LEAF)
            return false;
         seen_blocks[num_seen++] = ub;
      }
   }

   if (!has_outside_root || num_seen == 0)
      return false;

   cand->num_unpack_blocks = num_seen;

   eval_phi_tree(t, 0, &phi->def, cand);

   /* Find the most frequent constant leaf value to serve as the default. */
   uint64_t uniq_vals[MAX_TREE_LEAVES];
   unsigned uniq_counts[MAX_TREE_LEAVES];
   unsigned num_uniq = 0;
   bool is_const[MAX_TREE_LEAVES] = {false};
   bool is_undef[MAX_TREE_LEAVES] = {false};
   uint64_t leaf_cval[MAX_TREE_LEAVES] = {0};

   for (unsigned l = 0; l < t->num_leaves; ++l) {
      if (def_is_undef(cand->leaf_val[l])) {
         is_undef[l] = true;
         continue;
      }
      if (def_const_u64(cand->leaf_val[l], &leaf_cval[l])) {
         is_const[l] = true;
         unsigned ui = 0;
         for (; ui < num_uniq; ++ui) {
            if (uniq_vals[ui] == leaf_cval[l]) {
               uniq_counts[ui]++;
               break;
            }
         }
         if (ui == num_uniq) {
            uniq_vals[num_uniq] = leaf_cval[l];
            uniq_counts[num_uniq] = 1;
            num_uniq++;
         }
      }
   }

   if (num_uniq == 0)
      return false;

   unsigned best_ui = 0;
   for (unsigned ui = 1; ui < num_uniq; ++ui) {
      if (uniq_counts[ui] > uniq_counts[best_ui] ||
          (uniq_counts[ui] == uniq_counts[best_ui] && uniq_vals[ui] == 0))
         best_ui = ui;
   }

   cand->default_val = uniq_vals[best_ui];

   uint16_t active = 0;
   for (unsigned l = 0; l < t->num_leaves; ++l) {
      if (is_undef[l])
         continue;
      if (is_const[l] && leaf_cval[l] == cand->default_val)
         continue;
      active |= (uint16_t)(1u << l);
   }

   const uint16_t full_mask = (uint16_t)((1u << t->num_leaves) - 1u);
   if (active == 0 || active == full_mask)
      return false;

   cand->active_mask = active;
   cand->active_popcount = util_bitcount(active);

   if (cand->active_popcount > 1 &&
       cand->num_unpack_blocks > MAX_UNPACK_BLOCKS_MULTI_LEAF)
      return false;

   return true;
}

static int
compare_cands(const void *a_, const void *b_)
{
   const struct phi_cand *a = *(const struct phi_cand *const *)a_;
   const struct phi_cand *b = *(const struct phi_cand *const *)b_;

   if (a->bit_size != b->bit_size)
      return a->bit_size > b->bit_size ? -1 : 1;
   if (a->active_popcount != b->active_popcount)
      return a->active_popcount > b->active_popcount ? -1 : 1;
   if (a->active_mask != b->active_mask)
      return a->active_mask < b->active_mask ? -1 : 1;
   if (a->num_unpack_blocks != b->num_unpack_blocks)
      return a->num_unpack_blocks < b->num_unpack_blocks ? -1 : 1;
   return a->phi->instr.index < b->phi->instr.index ? -1 : 1;
}

static int
compare_unpack_tasks(const void *a_, const void *b_)
{
   const struct unpack_task *a = a_;
   const struct unpack_task *b = b_;

   if (a->block->index != b->block->index)
      return a->block->index < b->block->index ? -1 : 1;
   if (a->earliest_idx != b->earliest_idx)
      return a->earliest_idx < b->earliest_idx ? -1 : 1;
   if (a->cand->active_mask != b->cand->active_mask)
      return a->cand->active_mask < b->cand->active_mask ? -1 : 1;
   return a->cand->phi->instr.index < b->cand->phi->instr.index ? -1 : 1;
}

static nir_def *
emit_tag_tree(nir_builder *b, const struct merge_tree *t, int node_idx,
              nir_def *leaf_imms[MAX_TREE_LEAVES])
{
   if (node_idx < 0) {
      unsigned leaf = (unsigned)(-1 - node_idx);
      return leaf_imms[leaf];
   }

   const struct tree_node *n = &t->nodes[node_idx];
   nir_def *t0 = emit_tag_tree(b, t, n->child[0], leaf_imms);
   nir_def *t1 = emit_tag_tree(b, t, n->child[1], leaf_imms);

   b->cursor = nir_before_block(n->block);
   nir_phi_instr *phi = nir_phi_instr_create(b->shader);
   nir_phi_instr_add_src(phi, n->pred[0], t0);
   nir_phi_instr_add_src(phi, n->pred[1], t1);
   nir_def_init(&phi->instr, &phi->def, 1, 16);
   phi->def.divergent =
      n->nif->condition.ssa->divergent || t0->divergent || t1->divergent;
   nir_builder_instr_insert(b, &phi->instr);
   return &phi->def;
}

static nir_def *
emit_bin_slot_tree(nir_builder *b, const struct merge_tree *t,
                   const struct pack_bin *bin, int node_idx, nir_def *zero)
{
   if (node_idx < 0) {
      unsigned leaf = (unsigned)(-1 - node_idx);
      const uint16_t bit = (uint16_t)(1u << leaf);
      for (unsigned i = 0; i < bin->count; ++i) {
         if (bin->members[i]->active_mask & bit)
            return bin->members[i]->leaf_val[leaf];
      }
      return zero;
   }

   const struct tree_node *n = &t->nodes[node_idx];
   if ((bin->used_mask & n->leaf_mask) == 0)
      return zero;

   /* If a bin member stopped at this node via a non-PHI value and is active on
    * this subtree, disjointness guarantees no other member is active here, so
    * return that value directly without pushing it past this block's PHIs. */
   for (unsigned i = 0; i < bin->count; ++i) {
      const struct phi_cand *m = bin->members[i];
      if (m->node_val[node_idx] && (m->active_mask & n->leaf_mask))
         return m->node_val[node_idx];
   }

   nir_def *v0 = emit_bin_slot_tree(b, t, bin, n->child[0], zero);
   nir_def *v1 = emit_bin_slot_tree(b, t, bin, n->child[1], zero);
   if (v0 == v1)
      return v0;

   b->cursor = nir_before_block(n->block);
   nir_phi_instr *phi = nir_phi_instr_create(b->shader);
   nir_phi_instr_add_src(phi, n->pred[0], v0);
   nir_phi_instr_add_src(phi, n->pred[1], v1);
   nir_def_init(&phi->instr, &phi->def, 1, bin->bit_size);
   phi->def.divergent =
      n->nif->condition.ssa->divergent || v0->divergent || v1->divergent;
   nir_builder_instr_insert(b, &phi->instr);
   return &phi->def;
}

static nir_def *
emit_mask_cond(nir_builder *b, nir_def *tag, uint16_t active_mask,
               uint16_t full_mask, bool tag_can_be_zero)
{
   const uint16_t inactive_mask = full_mask & (uint16_t)~active_mask;
   nir_def *cond;
   if (util_bitcount(active_mask) == 1) {
      cond = nir_ieq_imm(b, tag, active_mask);
      cond->divergent = tag->divergent;
   } else if (!tag_can_be_zero && util_bitcount(inactive_mask) == 1) {
      cond = nir_ine_imm(b, tag, inactive_mask);
      cond->divergent = tag->divergent;
   } else {
      nir_def *masked = nir_iand_imm(b, tag, active_mask);
      masked->divergent = tag->divergent;
      cond = nir_ine_imm(b, masked, 0);
      cond->divergent = tag->divergent;
   }
   return cond;
}

static nir_loop *
find_enclosing_loop(nir_block *block)
{
   for (nir_cf_node *n = block->cf_node.parent; n; n = n->parent) {
      if (n->type == nir_cf_node_loop)
         return nir_cf_node_as_loop(n);
   }
   return NULL;
}

static bool
block_in_loop(const nir_block *block, const nir_loop *loop)
{
   for (const nir_cf_node *n = block->cf_node.parent; n; n = n->parent) {
      if (n == &loop->cf_node)
         return true;
   }
   return false;
}

static bool
def_is_default_or_undef(const nir_def *def, uint64_t default_val)
{
   if (def_is_undef(def))
      return true;
   uint64_t cval = 0;
   return def_const_u64(def, &cval) && cval == default_val;
}

static bool
res_signatures_equal(const struct res_signature *a,
                     const struct res_signature *b)
{
   if (a->loop != b->loop || a->header != b->header ||
       a->preheader != b->preheader || a->latch != b->latch ||
       a->depth != b->depth || a->has_exit_merge != b->has_exit_merge)
      return false;

   for (unsigned k = 0; k < a->depth; ++k) {
      if (a->steps[k].block != b->steps[k].block ||
          a->steps[k].keep_side != b->steps[k].keep_side ||
          a->steps[k].pred[0] != b->steps[k].pred[0] ||
          a->steps[k].pred[1] != b->steps[k].pred[1])
         return false;
   }

   if (a->has_exit_merge) {
      if (a->exit_block != b->exit_block ||
          a->exit_val_side != b->exit_val_side ||
          a->exit_pred[0] != b->exit_pred[0] ||
          a->exit_pred[1] != b->exit_pred[1])
         return false;
   }

   return true;
}

static bool
check_valid_unpack_blocks(nir_def *def, nir_block *dom_block,
                          const nir_phi_instr *skip_phi,
                          bool require_outside_loop, const nir_loop *loop,
                          unsigned max_blocks, unsigned *num_blocks_out)
{
   nir_block *seen_blocks[MAX_UNPACK_BLOCKS_SINGLE_LEAF];
   unsigned num_seen = 0;

   nir_foreach_use_including_if(use, def) {
      if (skip_phi && !nir_src_is_if(use) &&
          nir_src_use_instr(use) == &skip_phi->instr)
         continue;

      nir_block *ub = effective_use_block(use);
      if (!ub || nir_block_is_unreachable(ub) ||
          !nir_block_dominates(dom_block, ub))
         return false;
      if (require_outside_loop && block_in_loop(ub, loop))
         return false;

      bool found = false;
      for (unsigned i = 0; i < num_seen; ++i) {
         if (seen_blocks[i] == ub) {
            found = true;
            break;
         }
      }
      if (!found) {
         if (num_seen >= max_blocks)
            return false;
         seen_blocks[num_seen++] = ub;
      }
   }

   *num_blocks_out = num_seen;
   return true;
}

static bool
match_reservoir_candidate(nir_block *root, nir_loop *loop, nir_block *header,
                          nir_block *preheader, nir_block *latch,
                          struct phi_cand *c)
{
   const unsigned max_unpack = c->active_popcount == 1
                                  ? MAX_UNPACK_BLOCKS_SINGLE_LEAF
                                  : MAX_UNPACK_BLOCKS_MULTI_LEAF;

   nir_foreach_use_including_if(use, &c->phi->def) {
      if (nir_src_is_if(use))
         continue;
      nir_instr *ui = nir_src_use_instr(use);
      if (ui->type != nir_instr_type_phi)
         continue;

      nir_phi_instr *m1 = nir_instr_as_phi(ui);
      nir_block *m1_blk = m1->instr.block;
      if (m1_blk == header || m1_blk == root ||
          find_enclosing_loop(m1_blk) != loop ||
          nir_block_is_unreachable(m1_blk) || !scalar_packable_phi(m1) ||
          m1->def.bit_size != c->bit_size)
         continue;

      nir_if *nif1;
      nir_block *preds1[2];
      if (!block_is_merge_if(m1_blk, &nif1, preds1))
         continue;

      nir_phi_src *ps0 = nir_phi_get_src_from_block(m1, preds1[0]);
      nir_phi_src *ps1 = nir_phi_get_src_from_block(m1, preds1[1]);
      if (!ps0 || !ps1)
         continue;

      unsigned keep_side;
      nir_def *other;
      if (ps0->src.ssa == &c->phi->def && ps1->src.ssa != &c->phi->def) {
         keep_side = 1;
         other = ps1->src.ssa;
      } else if (ps1->src.ssa == &c->phi->def && ps0->src.ssa != &c->phi->def) {
         keep_side = 0;
         other = ps0->src.ssa;
      } else {
         continue;
      }

      nir_instr *oi = nir_def_instr(other);
      if (oi->type != nir_instr_type_phi || oi->block != header)
         continue;

      nir_phi_instr *lphi = nir_instr_as_phi(oi);
      if (lphi->def.num_components != 1 || lphi->def.bit_size != c->bit_size)
         continue;

      nir_phi_src *pre_src = nir_phi_get_src_from_block(lphi, preheader);
      nir_phi_src *latch_src = nir_phi_get_src_from_block(lphi, latch);
      if (!pre_src || !latch_src ||
          !def_is_default_or_undef(pre_src->src.ssa, c->default_val))
         continue;

      struct res_signature sig = {
         .loop = loop,
         .header = header,
         .preheader = preheader,
         .latch = latch,
         .depth = 1,
      };
      sig.steps[0] = (struct res_chain_step){
         .block = m1_blk,
         .nif = nif1,
         .pred = {preds1[0], preds1[1]},
         .keep_side = keep_side,
      };

      nir_phi_instr *step_phis[MAX_RESERVOIR_DEPTH] = {m1};
      nir_phi_instr *cur = m1;
      bool chain_ok = true;

      while (&cur->def != latch_src->src.ssa) {
         if (sig.depth >= MAX_RESERVOIR_DEPTH) {
            chain_ok = false;
            break;
         }

         nir_src *only_use = NULL;
         unsigned num_uses = 0;
         nir_foreach_use_including_if(cu, &cur->def) {
            only_use = cu;
            num_uses++;
         }
         if (num_uses != 1 || nir_src_is_if(only_use)) {
            chain_ok = false;
            break;
         }

         nir_instr *ni = nir_src_use_instr(only_use);
         if (ni->type != nir_instr_type_phi) {
            chain_ok = false;
            break;
         }

         nir_phi_instr *next = nir_instr_as_phi(ni);
         nir_block *nb = next->instr.block;
         if (nb == header || nb == root || find_enclosing_loop(nb) != loop ||
             nir_block_is_unreachable(nb) || next->def.num_components != 1 ||
             next->def.bit_size != c->bit_size) {
            chain_ok = false;
            break;
         }

         bool dup_blk = false;
         for (unsigned k = 0; k < sig.depth; ++k) {
            if (sig.steps[k].block == nb) {
               dup_blk = true;
               break;
            }
         }
         if (dup_blk) {
            chain_ok = false;
            break;
         }

         nir_if *nnif;
         nir_block *npreds[2];
         if (!block_is_merge_if(nb, &nnif, npreds)) {
            chain_ok = false;
            break;
         }

         nir_phi_src *nps0 = nir_phi_get_src_from_block(next, npreds[0]);
         nir_phi_src *nps1 = nir_phi_get_src_from_block(next, npreds[1]);
         if (!nps0 || !nps1) {
            chain_ok = false;
            break;
         }

         unsigned nkeep;
         if (nps0->src.ssa == &cur->def && nps1->src.ssa == &lphi->def) {
            nkeep = 1;
         } else if (nps1->src.ssa == &cur->def &&
                    nps0->src.ssa == &lphi->def) {
            nkeep = 0;
         } else {
            chain_ok = false;
            break;
         }

         step_phis[sig.depth] = next;
         sig.steps[sig.depth] = (struct res_chain_step){
            .block = nb,
            .nif = nnif,
            .pred = {npreds[0], npreds[1]},
            .keep_side = nkeep,
         };
         sig.depth++;
         cur = next;
      }

      if (!chain_ok)
         continue;

      /* Verify the loop-header reservoir PHI is never read outside the
       * conditional-update keep-old edges. */
      bool lphi_uses_ok = true;
      nir_foreach_use_including_if(lu, &lphi->def) {
         if (nir_src_is_if(lu)) {
            lphi_uses_ok = false;
            break;
         }
         nir_instr *lui = nir_src_use_instr(lu);
         bool in_chain = false;
         for (unsigned k = 0; k < sig.depth; ++k) {
            if (lui == &step_phis[k]->instr) {
               in_chain = true;
               break;
            }
         }
         if (!in_chain) {
            lphi_uses_ok = false;
            break;
         }
      }
      if (!lphi_uses_ok)
         continue;

      /* Inspect the final update PHI's uses: backedge to lphi plus either a
       * single post-loop default-masked exit merge or direct post-loop uses. */
      unsigned u_total = 0;
      unsigned latch_uses = 0;
      nir_src *other_use = NULL;
      nir_foreach_use_including_if(uu, &cur->def) {
         u_total++;
         if (!nir_src_is_if(uu) && nir_src_use_instr(uu) == &lphi->instr)
            latch_uses++;
         else
            other_use = uu;
      }
      if (latch_uses != 1 || u_total < 2)
         continue;

      nir_phi_instr *ephi = NULL;
      if (u_total == 2 && other_use && !nir_src_is_if(other_use) &&
          nir_src_use_instr(other_use)->type == nir_instr_type_phi) {
         nir_phi_instr *cand_e = nir_instr_as_phi(nir_src_use_instr(other_use));
         nir_block *eb = cand_e->instr.block;
         nir_if *enif;
         nir_block *epreds[2];
         if (!block_in_loop(eb, loop) && !nir_block_is_unreachable(eb) &&
             block_is_merge_if(eb, &enif, epreds) &&
             cand_e->def.num_components == 1 &&
             cand_e->def.bit_size == c->bit_size) {
            nir_phi_src *es0 = nir_phi_get_src_from_block(cand_e, epreds[0]);
            nir_phi_src *es1 = nir_phi_get_src_from_block(cand_e, epreds[1]);
            if (es0 && es1) {
               int eval_side = -1;
               if (es0->src.ssa == &cur->def &&
                   def_is_default_or_undef(es1->src.ssa, c->default_val))
                  eval_side = 0;
               else if (es1->src.ssa == &cur->def &&
                        def_is_default_or_undef(es0->src.ssa, c->default_val))
                  eval_side = 1;

               unsigned num_exit_unpack = 0;
               if (eval_side >= 0 &&
                   nir_block_dominates(cur->instr.block, epreds[eval_side]) &&
                   check_valid_unpack_blocks(&cand_e->def, eb, NULL, false,
                                             loop, max_unpack,
                                             &num_exit_unpack) &&
                   num_exit_unpack > 0) {
                  sig.has_exit_merge = true;
                  sig.exit_block = eb;
                  sig.exit_nif = enif;
                  sig.exit_pred[0] = epreds[0];
                  sig.exit_pred[1] = epreds[1];
                  sig.exit_val_side = (unsigned)eval_side;
                  ephi = cand_e;
               }
            }
         }
      }

      if (!sig.has_exit_merge) {
         unsigned num_direct_unpack = 0;
         if (!check_valid_unpack_blocks(&cur->def, cur->instr.block, lphi, true,
                                        loop, max_unpack, &num_direct_unpack) ||
             num_direct_unpack == 0)
            continue;
      }

      c->has_res = true;
      c->res_sig = sig;
      c->res_loop_phi = lphi;
      for (unsigned k = 0; k < sig.depth; ++k)
         c->res_step_phi[k] = step_phis[k];
      c->res_exit_phi = ephi;
      return true;
   }

   return false;
}

static nir_def *
emit_reservoir_phi_chain(nir_builder *b, const struct res_signature *sig,
                         nir_def *upd_root_val, nir_def *zero_val,
                         unsigned bit_size, bool loop_div)
{
   assert(sig->depth >= 1 && sig->depth <= MAX_RESERVOIR_DEPTH);

   /* Create the header PHI first so update steps can reference its def, then
    * insert it after adding the latch source so nir_instr_insert registers
    * both incoming edges in each source's use list. */
   nir_phi_instr *hdr_phi = nir_phi_instr_create(b->shader);
   nir_def_init(&hdr_phi->instr, &hdr_phi->def, 1, bit_size);
   hdr_phi->def.divergent = loop_div;
   nir_phi_instr_add_src(hdr_phi, sig->preheader, zero_val);

   nir_def *upd_val = upd_root_val;
   nir_phi_instr *last_step = NULL;

   for (unsigned k = 0; k < sig->depth; ++k) {
      const struct res_chain_step *st = &sig->steps[k];
      nir_phi_instr *sphi = nir_phi_instr_create(b->shader);
      nir_phi_instr_add_src(sphi, st->pred[st->keep_side], &hdr_phi->def);
      nir_phi_instr_add_src(sphi, st->pred[1u - st->keep_side], upd_val);
      nir_def_init(&sphi->instr, &sphi->def, 1, bit_size);
      sphi->def.divergent =
         loop_div || st->nif->condition.ssa->divergent || upd_val->divergent;
      b->cursor = nir_before_block(st->block);
      nir_builder_instr_insert(b, &sphi->instr);
      upd_val = &sphi->def;
      last_step = sphi;
   }

   nir_phi_instr_add_src(hdr_phi, sig->latch, &last_step->def);
   b->cursor = nir_before_block(sig->header);
   nir_builder_instr_insert(b, &hdr_phi->instr);

   if (!sig->has_exit_merge)
      return &last_step->def;

   nir_phi_instr *ephi = nir_phi_instr_create(b->shader);
   nir_phi_instr_add_src(ephi, sig->exit_pred[sig->exit_val_side],
                         &last_step->def);
   nir_phi_instr_add_src(ephi, sig->exit_pred[1u - sig->exit_val_side],
                         zero_val);
   nir_def_init(&ephi->instr, &ephi->def, 1, bit_size);
   ephi->def.divergent =
      sig->exit_nif->condition.ssa->divergent || last_step->def.divergent;
   b->cursor = nir_before_block(sig->exit_block);
   nir_builder_instr_insert(b, &ephi->instr);
   return &ephi->def;
}

static void
collect_and_emit_unpacks(nir_builder *b, struct pack_bin *bins,
                         unsigned num_bins, nir_def *tag_def,
                         uint16_t full_mask, bool tag_can_be_zero,
                         bool post_loop, const struct res_signature *res_sig)
{
   /* Collect all (packed candidate, use block) unpack tasks and sort by
    * (block->index, earliest_idx) so the first task seen for a given
    * (block, active_mask) always dominates every later task in that block. */
   struct util_dynarray tasks = UTIL_DYNARRAY_INIT;
   for (unsigned bi = 0; bi < num_bins; ++bi) {
      if (bins[bi].count < 2)
         continue;
      if (post_loop && bins[bi].res_count < 2)
         continue;
      for (unsigned mi = 0; mi < bins[bi].count; ++mi) {
         struct phi_cand *c = bins[bi].members[mi];
         if (post_loop && !c->res_packed)
            continue;

         nir_def *orig_def;
         const nir_instr *skip_instr = NULL;
         if (!post_loop) {
            orig_def = &c->phi->def;
            if (c->res_packed)
               skip_instr = &c->res_step_phi[0]->instr;
         } else if (res_sig->has_exit_merge) {
            orig_def = &c->res_exit_phi->def;
         } else {
            orig_def = &c->res_step_phi[res_sig->depth - 1]->def;
            skip_instr = &c->res_loop_phi->instr;
         }

         struct unpack_task local[MAX_UNPACK_BLOCKS_SINGLE_LEAF];
         unsigned num_local = 0;

         nir_foreach_use_including_if(use, orig_def) {
            if (skip_instr && !nir_src_is_if(use) &&
                nir_src_use_instr(use) == skip_instr)
               continue;

            nir_block *ub = effective_use_block(use);
            nir_instr *ui =
               (!nir_src_is_if(use) &&
                nir_src_use_instr(use)->type != nir_instr_type_phi)
                  ? nir_src_use_instr(use)
                  : NULL;
            unsigned uidx = ui ? ui->index : UINT32_MAX;

            unsigned li = 0;
            for (; li < num_local; ++li) {
               if (local[li].block == ub) {
                  if (uidx < local[li].earliest_idx) {
                     local[li].earliest = ui;
                     local[li].earliest_idx = uidx;
                  }
                  break;
               }
            }
            if (li == num_local) {
               assert(num_local < ARRAY_SIZE(local));
               local[num_local++] = (struct unpack_task){
                  .cand = c,
                  .block = ub,
                  .earliest = ui,
                  .earliest_idx = uidx,
               };
            }
         }

         for (unsigned li = 0; li < num_local; ++li)
            util_dynarray_append(&tasks, local[li]);
      }
   }

   const unsigned num_tasks =
      util_dynarray_num_elements(&tasks, struct unpack_task);
   if (num_tasks == 0) {
      util_dynarray_fini(&tasks);
      return;
   }

   struct unpack_task *task_arr = util_dynarray_begin(&tasks);
   if (num_tasks > 1)
      qsort(task_arr, num_tasks, sizeof(*task_arr), compare_unpack_tasks);

   for (unsigned ti = 0; ti < num_tasks;) {
      nir_block *ub = task_arr[ti].block;
      unsigned end = ti + 1;
      while (end < num_tasks && task_arr[end].block == ub)
         end++;

      /* Cache predicates per active_mask within block `ub`. */
      uint16_t cached_masks[64];
      nir_def *cached_conds[64];
      unsigned num_cached = 0;

      for (unsigned k = ti; k < end; ++k) {
         struct unpack_task *tk = &task_arr[k];
         struct phi_cand *c = tk->cand;
         struct pack_bin *bin = &bins[c->bin_idx];

         b->cursor = tk->earliest ? nir_before_instr(tk->earliest)
                                  : nir_after_block_before_jump(ub);

         nir_def *cond = NULL;
         for (unsigned ci = 0; ci < num_cached; ++ci) {
            if (cached_masks[ci] == c->active_mask) {
               cond = cached_conds[ci];
               break;
            }
         }
         if (!cond) {
            cond = emit_mask_cond(b, tag_def, c->active_mask, full_mask,
                                  tag_can_be_zero);
            if (num_cached < ARRAY_SIZE(cached_masks)) {
               cached_masks[num_cached] = c->active_mask;
               cached_conds[num_cached] = cond;
               num_cached++;
            }
         }

         nir_def *slot_def = post_loop ? bin->res_slot_def : bin->slot_def;
         nir_def *def_imm = nir_imm_intN_t(b, c->default_val, c->bit_size);
         def_imm->divergent = false;
         nir_def *unpacked = nir_bcsel(b, cond, slot_def, def_imm);
         unpacked->divergent = cond->divergent || slot_def->divergent;

         nir_def *orig_def;
         const nir_instr *skip_instr = NULL;
         if (!post_loop) {
            orig_def = &c->phi->def;
            if (c->res_packed)
               skip_instr = &c->res_step_phi[0]->instr;
         } else if (res_sig->has_exit_merge) {
            orig_def = &c->res_exit_phi->def;
         } else {
            orig_def = &c->res_step_phi[res_sig->depth - 1]->def;
            skip_instr = &c->res_loop_phi->instr;
         }

         nir_foreach_use_including_if_safe(use, orig_def) {
            if (skip_instr && !nir_src_is_if(use) &&
                nir_src_use_instr(use) == skip_instr)
               continue;
            if (effective_use_block(use) == ub)
               nir_src_rewrite(use, unpacked);
         }
      }

      ti = end;
   }

   util_dynarray_fini(&tasks);
}

static bool
pack_merge_block(nir_builder *b, nir_block *root, BITSET_WORD *consumed,
                 void *parent_ctx)
{
   struct merge_tree t;
   if (!build_merge_tree(root, &t))
      return false;

   struct util_dynarray cand_storage = UTIL_DYNARRAY_INIT;
   nir_foreach_phi(phi, root) {
      if (!scalar_packable_phi(phi))
         continue;
      struct phi_cand cand;
      if (analyze_candidate(&t, phi, &cand))
         util_dynarray_append(&cand_storage, cand);
   }

   const unsigned num_cands =
      util_dynarray_num_elements(&cand_storage, struct phi_cand);
   if (num_cands < 4) {
      util_dynarray_fini(&cand_storage);
      return false;
   }

   /* The bins and candidate ordering are private to this root. Release
    * them on every exit instead of retaining scratch for earlier roots. */
   void *mem_ctx = ralloc_context(parent_ctx);
   if (!mem_ctx)
      goto fail;

   struct phi_cand *raw = util_dynarray_begin(&cand_storage);
   struct phi_cand **sorted =
      ralloc_array(mem_ctx, struct phi_cand *, num_cands);
   if (!sorted)
      goto fail;
   for (unsigned i = 0; i < num_cands; ++i)
      sorted[i] = &raw[i];
   qsort(sorted, num_cands, sizeof(*sorted), compare_cands);

   /* First-fit decreasing bin packing per bit size (disjoint active masks). */
   struct pack_bin *bins = rzalloc_array(mem_ctx, struct pack_bin, num_cands);
   if (!bins)
      goto fail;
   unsigned num_bins = 0;

   for (unsigned i = 0; i < num_cands; ++i) {
      struct phi_cand *c = sorted[i];
      int chosen = -1;
      for (unsigned bi = 0; bi < num_bins; ++bi) {
         if (bins[bi].bit_size == c->bit_size &&
             (bins[bi].used_mask & c->active_mask) == 0) {
            chosen = (int)bi;
            break;
         }
      }
      if (chosen < 0) {
         chosen = (int)num_bins++;
         bins[chosen].bit_size = c->bit_size;
         bins[chosen].cap = 4;
         bins[chosen].members =
            ralloc_array(mem_ctx, struct phi_cand *, bins[chosen].cap);
         if (!bins[chosen].members)
            goto fail;
      }
      struct pack_bin *bin = &bins[chosen];
      if (bin->count == bin->cap) {
         unsigned cap = bin->cap * 2;
         struct phi_cand **members =
            reralloc(mem_ctx, bin->members, struct phi_cand *, cap);
         if (!members)
            goto fail;
         bin->members = members;
         bin->cap = cap;
      }
      bin->members[bin->count++] = c;
      bin->used_mask |= c->active_mask;
      c->bin_idx = chosen;
   }

   /* Discard singleton bins and check net half-register savings (1h for tag). */
   unsigned orig_halves = 0;
   unsigned slot_halves = 0;
   for (unsigned bi = 0; bi < num_bins; ++bi) {
      if (bins[bi].count < 2) {
         for (unsigned mi = 0; mi < bins[bi].count; ++mi)
            bins[bi].members[mi]->bin_idx = -1;
         bins[bi].count = 0;
         continue;
      }
      const unsigned h = bins[bi].bit_size / 16u;
      orig_halves += bins[bi].count * h;
      slot_halves += h;
   }

   const unsigned tag_halves = 1;
   if (orig_halves <= slot_halves + tag_halves ||
       orig_halves - slot_halves - tag_halves < MIN_SAVED_HALVES)
      goto fail;

   /* Materialize tag leaf constants and per-bitsize zeros before root->nif so
    * they dominate the entire merge tree. */
   nir_block *pre_root =
      nir_cf_node_as_block(nir_cf_node_prev(&t.nodes[0].nif->cf_node));
   b->cursor = nir_after_block_before_jump(pre_root);
   nir_def *leaf_imms[MAX_TREE_LEAVES];
   for (unsigned l = 0; l < t.num_leaves; ++l) {
      leaf_imms[l] = nir_imm_intN_t(b, 1u << l, 16);
      leaf_imms[l]->divergent = false;
   }

   nir_def *zero_for_bits[3] = {NULL, NULL, NULL}; /* 16, 32, 64 */
   for (unsigned bi = 0; bi < num_bins; ++bi) {
      if (bins[bi].count < 2)
         continue;
      unsigned zidx = bins[bi].bit_size == 16 ? 0 : bins[bi].bit_size == 32 ? 1 : 2;
      if (!zero_for_bits[zidx]) {
         b->cursor = nir_after_block_before_jump(pre_root);
         zero_for_bits[zidx] = nir_imm_intN_t(b, 0, bins[bi].bit_size);
         zero_for_bits[zidx]->divergent = false;
      }
      bins[bi].slot_def =
         emit_bin_slot_tree(b, &t, &bins[bi], 0, zero_for_bits[zidx]);
   }

   nir_def *tag_def = emit_tag_tree(b, &t, 0, leaf_imms);

   /* Detect a loop-carried conditional-update reservoir fed by the packed
    * merge PHIs so the loop header, update merges, and optional exit merge
    * carry packed union slots + 16-bit tag instead of unpacking at the update
    * edge. */
   bool has_reservoir = false;
   struct res_signature best_sig = {0};
   nir_loop *enc_loop = find_enclosing_loop(root);
   if (enc_loop && !nir_loop_has_continue_construct(enc_loop)) {
      nir_block *hdr = nir_loop_first_block(enc_loop);
      if (hdr && !nir_block_is_unreachable(hdr) &&
          util_dynarray_num_elements(&hdr->predecessors, nir_block *) == 2) {
         nir_block **hpreds = util_dynarray_begin(&hdr->predecessors);
         const bool p0_in = block_in_loop(hpreds[0], enc_loop);
         const bool p1_in = block_in_loop(hpreds[1], enc_loop);
         if (p0_in != p1_in) {
            nir_block *prehdr = p0_in ? hpreds[1] : hpreds[0];
            nir_block *latch = p0_in ? hpreds[0] : hpreds[1];
            if (!nir_block_is_unreachable(prehdr) &&
                !nir_block_is_unreachable(latch) &&
                nir_block_dominates(prehdr, hdr) &&
                nir_block_dominates(hdr, root)) {
               unsigned num_res_cands = 0;
               for (unsigned bi = 0; bi < num_bins; ++bi) {
                  if (bins[bi].count < 2)
                     continue;
                  for (unsigned mi = 0; mi < bins[bi].count; ++mi) {
                     if (match_reservoir_candidate(root, enc_loop, hdr, prehdr,
                                                   latch, bins[bi].members[mi]))
                        num_res_cands++;
                  }
               }

               if (num_res_cands >= 4) {
                  unsigned best_saved = 0;
                  for (unsigned bi = 0; bi < num_bins; ++bi) {
                     if (bins[bi].count < 2)
                        continue;
                     for (unsigned mi = 0; mi < bins[bi].count; ++mi) {
                        struct phi_cand *seed = bins[bi].members[mi];
                        if (!seed->has_res)
                           continue;

                        unsigned res_orig_h = 0;
                        unsigned res_slot_h = 0;
                        for (unsigned b2 = 0; b2 < num_bins; ++b2) {
                           if (bins[b2].count < 2)
                              continue;
                           unsigned matched_in_bin = 0;
                           for (unsigned m2 = 0; m2 < bins[b2].count; ++m2) {
                              struct phi_cand *c2 = bins[b2].members[m2];
                              if (c2->has_res &&
                                  res_signatures_equal(&seed->res_sig,
                                                       &c2->res_sig))
                                 matched_in_bin++;
                           }
                           if (matched_in_bin >= 2) {
                              const unsigned h = bins[b2].bit_size / 16u;
                              res_orig_h += matched_in_bin * h;
                              res_slot_h += h;
                           }
                        }

                        if (res_orig_h > res_slot_h + tag_halves) {
                           unsigned saved =
                              res_orig_h - res_slot_h - tag_halves;
                           if (saved > best_saved) {
                              best_saved = saved;
                              best_sig = seed->res_sig;
                           }
                        }
                     }
                  }

                  if (best_saved >= MIN_RESERVOIR_SAVED_HALVES) {
                     has_reservoir = true;
                     for (unsigned bi = 0; bi < num_bins; ++bi) {
                        if (bins[bi].count < 2)
                           continue;
                        unsigned matched_in_bin = 0;
                        for (unsigned mi = 0; mi < bins[bi].count; ++mi) {
                           struct phi_cand *c = bins[bi].members[mi];
                           if (c->has_res &&
                               res_signatures_equal(&best_sig, &c->res_sig))
                              matched_in_bin++;
                        }
                        if (matched_in_bin >= 2) {
                           bins[bi].res_count = matched_in_bin;
                           for (unsigned mi = 0; mi < bins[bi].count; ++mi) {
                              struct phi_cand *c = bins[bi].members[mi];
                              if (c->has_res &&
                                  res_signatures_equal(&best_sig, &c->res_sig))
                                 c->res_packed = true;
                           }
                        }
                     }
                  }
               }
            }
         }
      }
   }

   nir_def *post_tag_def = NULL;
   if (has_reservoir) {
      /* Materialize zero initializers in the entry block so they dominate both
       * the loop preheader and any post-loop exit merge bypass predecessor. */
      b->cursor = nir_before_block(nir_start_block(b->impl));
      nir_def *res_tag_zero = nir_imm_intN_t(b, 0, 16);
      res_tag_zero->divergent = false;

      bool tag_loop_div = tag_def->divergent;
      for (unsigned k = 0; k < best_sig.depth; ++k)
         tag_loop_div |= best_sig.steps[k].nif->condition.ssa->divergent;
      for (unsigned bi = 0; bi < num_bins; ++bi) {
         if (bins[bi].res_count < 2)
            continue;
         for (unsigned mi = 0; mi < bins[bi].count; ++mi) {
            if (bins[bi].members[mi]->res_packed)
               tag_loop_div |= bins[bi].members[mi]->res_loop_phi->def.divergent;
         }
      }

      post_tag_def = emit_reservoir_phi_chain(b, &best_sig, tag_def,
                                              res_tag_zero, 16, tag_loop_div);

      nir_def *res_zero_for_bits[3] = {NULL, NULL, NULL}; /* 16, 32, 64 */
      for (unsigned bi = 0; bi < num_bins; ++bi) {
         if (bins[bi].res_count < 2)
            continue;
         unsigned zidx =
            bins[bi].bit_size == 16 ? 0 : bins[bi].bit_size == 32 ? 1 : 2;
         if (!res_zero_for_bits[zidx]) {
            b->cursor = nir_before_block(nir_start_block(b->impl));
            res_zero_for_bits[zidx] = nir_imm_intN_t(b, 0, bins[bi].bit_size);
            res_zero_for_bits[zidx]->divergent = false;
         }

         bool slot_loop_div = bins[bi].slot_def->divergent;
         for (unsigned k = 0; k < best_sig.depth; ++k)
            slot_loop_div |= best_sig.steps[k].nif->condition.ssa->divergent;
         for (unsigned mi = 0; mi < bins[bi].count; ++mi) {
            if (bins[bi].members[mi]->res_packed)
               slot_loop_div |=
                  bins[bi].members[mi]->res_loop_phi->def.divergent;
         }

         bins[bi].res_slot_def = emit_reservoir_phi_chain(
            b, &best_sig, bins[bi].slot_def, res_zero_for_bits[zidx],
            bins[bi].bit_size, slot_loop_div);
      }
   }

   const uint16_t full_mask = (uint16_t)((1u << t.num_leaves) - 1u);

   collect_and_emit_unpacks(b, bins, num_bins, tag_def, full_mask, false, false,
                            NULL);

   if (has_reservoir) {
      nir_index_instrs(b->impl);
      collect_and_emit_unpacks(b, bins, num_bins, post_tag_def, full_mask, true,
                               true, &best_sig);
      for (unsigned k = 0; k < best_sig.depth; ++k)
         BITSET_SET(consumed, best_sig.steps[k].block->index);
      if (best_sig.has_exit_merge)
         BITSET_SET(consumed, best_sig.exit_block->index);
   }

   for (unsigned ni = 0; ni < t.num_nodes; ++ni)
      BITSET_SET(consumed, t.nodes[ni].block->index);

   util_dynarray_fini(&cand_storage);
   ralloc_free(mem_ctx);
   return true;

fail:
   /* Allocation and profitability failures occur before inserting any NIR. */
   util_dynarray_fini(&cand_storage);
   ralloc_free(mem_ctx);
   return false;
}

bool
agx_nir_has_pack_disjoint_phi_candidate(nir_shader *shader)
{
   nir_foreach_function_impl(impl, shader) {
      if (impl->function->is_preamble)
         continue;

      nir_foreach_block(block, impl) {
         nir_if *nif;
         nir_block *preds[2];
         if (!block_is_merge_if(block, &nif, preds))
            continue;

         unsigned sparse_halves = 0;
         unsigned count = 0;
         nir_foreach_phi(phi, block) {
            if (!scalar_packable_phi(phi))
               continue;
            bool maybe_sparse = false;
            for (unsigned s = 0; s < 2; ++s) {
               nir_phi_src *ps = nir_phi_get_src_from_block(phi, preds[s]);
               if (!ps)
                  continue;
               nir_instr *si = nir_def_instr(ps->src.ssa);
               if (si->type == nir_instr_type_load_const ||
                   si->type == nir_instr_type_undef ||
                   (si->type == nir_instr_type_phi && si->block == preds[s])) {
                  maybe_sparse = true;
                  break;
               }
            }
            if (maybe_sparse) {
               count++;
               sparse_halves += phi->def.bit_size / 16u;
               if (count >= 6 && sparse_halves >= 14)
                  return true;
            }
         }
      }
   }
   return false;
}

bool
agx_nir_opt_pack_disjoint_phis(nir_shader *shader)
{
   bool progress = false;

   nir_foreach_function_impl(impl, shader) {
      if (impl->function->is_preamble) {
         nir_no_progress(impl);
         continue;
      }

      nir_metadata_require(impl, nir_metadata_block_index |
                                    nir_metadata_dominance);
      if (impl->num_blocks < 4) {
         nir_no_progress(impl);
         continue;
      }

      nir_index_instrs(impl);

      void *mem_ctx = ralloc_context(NULL);
      if (!mem_ctx) {
         nir_no_progress(impl);
         continue;
      }
      nir_block **blocks = ralloc_array(mem_ctx, nir_block *, impl->num_blocks);
      BITSET_WORD *consumed = BITSET_RZALLOC(mem_ctx, impl->num_blocks);
      if (!blocks || !consumed) {
         ralloc_free(mem_ctx);
         nir_no_progress(impl);
         continue;
      }
      nir_foreach_block(block, impl)
         blocks[block->index] = block;

      nir_builder b = nir_builder_create(impl);
      bool impl_progress = false;

      /* Visit outer merge blocks before their nested inner merge blocks. */
      for (unsigned bi = impl->num_blocks; bi-- > 0;) {
         nir_block *block = blocks[bi];
         if (!block || BITSET_TEST(consumed, bi))
            continue;
         if (pack_merge_block(&b, block, consumed, mem_ctx)) {
            nir_index_instrs(impl);
            impl_progress = true;
         }
      }

      ralloc_free(mem_ctx);

      if (impl_progress) {
         nir_progress(true, impl, nir_metadata_control_flow);
         progress = true;
      } else {
         nir_no_progress(impl);
      }
   }

   return progress;
}
