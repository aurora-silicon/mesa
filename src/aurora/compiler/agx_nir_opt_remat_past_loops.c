/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/*
 * Free registers in loops by computing values again after them.
 *
 * Large lighting shaders read a G-buffer, run a light loop, and then combine
 * the result with values that the loop does not need. Sinking moves what only
 * the end of the shader reads. It cannot help if the beginning reads it as well,
 * or if it comes from a texture with other readers. On AGX2 the registers of
 * the most demanding point set the thread count of the whole shader, so values
 * that wait for the loop to end make the loop slower.
 *
 * What is a pure function of its sources may be computed a second time, whole
 * ifs included. What to keep in registers and what to compute again is a minimum
 * cut of the expression graph: a value costs its registers if it is kept and
 * nothing if the loops hold it anyway. A texture read or load costs `load_cost`
 * registers if the loops need it too, so that it runs twice.
 */

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/ralloc.h"
#include "util/u_dynarray.h"
#include "agx_nir.h"

#define INF 100000
#define MAX_ANCESTORS 8

struct edge {
   uint32_t to;
   int cap;
   uint32_t next;
};

struct use {
   nir_src *src;
   nir_def *def;
};

struct remat_spec {
   nir_block *pre, *dom_block;
   unsigned want_first, want_last;
   unsigned scan_end;
   unsigned anc_depth;
   nir_if *anc_ifs[MAX_ANCESTORS];
   struct exec_list *anc_lists[MAX_ANCESTORS + 1];
   unsigned excl_first[MAX_ANCESTORS];
   unsigned excl_last[MAX_ANCESTORS];
   bool narrowed_exec;
   bool check_shader_info_writes;
};

struct remat {
   struct remat_spec spec;
   bool memory_writes, kills;

   uint8_t *held;    /* by index: the busy region or non-rewritten tail needs it */
   uint8_t *want;    /* read in the target rewrite region */
   uint8_t *inside;  /* needed before or inside the busy region */
   uint8_t *need;    /* to be computed again */
   uint8_t *s_side;
   nir_def **copy;

   uint32_t *head;
   struct util_dynarray edges;
};

static bool
is_excluded(const struct remat *r, unsigned idx)
{
   for (unsigned k = 0; k < r->spec.anc_depth; ++k) {
      if (idx >= r->spec.excl_first[k] && idx <= r->spec.excl_last[k])
         return true;
   }
   return false;
}

static bool
in_ancestor_list(const struct remat *r, nir_function_impl *impl,
                 nir_block *block)
{
   nir_cf_node *parent = block->cf_node.parent;
   if (parent == &impl->cf_node)
      return true;
   for (unsigned k = 0; k < r->spec.anc_depth; ++k) {
      if (parent == &r->spec.anc_ifs[k]->cf_node)
         return true;
   }
   return false;
}

static void
add_edge(struct remat *r, unsigned a, unsigned b, int cap)
{
   struct edge e = {b, cap, r->head[a]};
   r->head[a] = util_dynarray_num_elements(&r->edges, struct edge);
   util_dynarray_append(&r->edges, e);
   struct edge back = {a, 0, r->head[b]};
   r->head[b] = util_dynarray_num_elements(&r->edges, struct edge);
   util_dynarray_append(&r->edges, back);
}

static unsigned
halves(const nir_def *def)
{
   return def->bit_size == 1 ? def->num_components
                             : DIV_ROUND_UP(def->num_components * def->bit_size, 16);
}

enum kind {
   KIND_FREE,  /* takes no register worth keeping it for */
   KIND_ALU,
   KIND_LOAD,
   KIND_PHI,   /* of an if that can be computed again */
   KIND_FIXED, /* can only be kept */
};

static bool cf_list_is_pure(const struct remat *r, struct exec_list *list);

/* The if that a phi merges */
static nir_if *
phi_if(nir_instr *instr)
{
   nir_cf_node *prev = nir_cf_node_prev(&instr->block->cf_node);
   return prev && prev->type == nir_cf_node_if ? nir_cf_node_as_if(prev) : NULL;
}

static enum kind
classify(const struct remat *r, nir_instr *instr)
{
   switch (instr->type) {
   case nir_instr_type_load_const:
   case nir_instr_type_undef:
      return KIND_FREE;

   case nir_instr_type_alu:
      return KIND_ALU;

   case nir_instr_type_phi: {
      nir_if *nif = phi_if(instr);
      return nif && cf_list_is_pure(r, &nif->then_list) &&
                   cf_list_is_pure(r, &nif->else_list)
                ? KIND_PHI
                : KIND_FIXED;
   }

   case nir_instr_type_tex: {
      nir_tex_instr *tex = nir_instr_as_tex(instr);
      if (r->memory_writes || tex->is_sparse || nir_tex_instr_is_query(tex))
         return KIND_FIXED;
      if (tex->sampler_dim == GLSL_SAMPLER_DIM_SUBPASS ||
          tex->sampler_dim == GLSL_SAMPLER_DIM_SUBPASS_MS)
         return KIND_FIXED;
      if (nir_tex_instr_has_implicit_derivative(tex) && r->kills)
         return KIND_FIXED;
      return KIND_LOAD;
   }

   case nir_instr_type_intrinsic: {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      switch (intr->intrinsic) {
      case nir_intrinsic_load_preamble:
      case nir_intrinsic_load_pixel_coord:
      case nir_intrinsic_load_global_invocation_id:
      case nir_intrinsic_load_local_invocation_id:
      case nir_intrinsic_load_barycentric_pixel:
      case nir_intrinsic_load_interpolated_input:
      case nir_intrinsic_load_coefficients_agx:
         return KIND_FREE;
      case nir_intrinsic_ddx:
      case nir_intrinsic_ddy:
      case nir_intrinsic_ddx_coarse:
      case nir_intrinsic_ddy_coarse:
      case nir_intrinsic_ddx_fine:
      case nir_intrinsic_ddy_fine:
         return r->kills ? KIND_FIXED : KIND_ALU;
      default:
         break;
      }
      const nir_intrinsic_info *info = &nir_intrinsic_infos[intr->intrinsic];
      if (info->has_dest && nir_intrinsic_has_access(intr) &&
          !(info->flags & (NIR_INTRINSIC_SUBGROUP | NIR_INTRINSIC_QUADGROUP)) &&
          nir_intrinsic_can_reorder(intr) && !r->memory_writes)
         return KIND_LOAD;
      return KIND_FIXED;
   }

   default:
      return KIND_FIXED;
   }
}

/* What the blocks before the insertion point do. This looks at the code itself,
 * as the flags in shader_info may be older than the last lowering. */
static void
scan_side_effects(struct remat *r, nir_function_impl *impl)
{
   nir_foreach_block(block, impl) {
      if (block->index > r->spec.scan_end)
         break;
      if (is_excluded(r, block->index))
         continue;

      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_jump) {
            const nir_jump_type type = nir_instr_as_jump(instr)->type;
            r->kills |= type == nir_jump_return || type == nir_jump_halt;
         } else if (instr->type == nir_instr_type_call) {
            r->memory_writes = r->kills = true;
         } else if (instr->type == nir_instr_type_intrinsic) {
            switch (nir_instr_as_intrinsic(instr)->intrinsic) {
            case nir_intrinsic_demote:
            case nir_intrinsic_demote_if:
            case nir_intrinsic_demote_samples:
            case nir_intrinsic_terminate:
            case nir_intrinsic_terminate_if:
            case nir_intrinsic_sample_mask_agx:
               r->kills = true;
               break;
            default:
               /* Stores, atomics and barriers of any kind of memory */
               r->memory_writes |=
                  !(nir_intrinsic_infos[nir_instr_as_intrinsic(instr)->intrinsic]
                       .flags & NIR_INTRINSIC_CAN_ELIMINATE);
               break;
            }
         }
      }
   }
}

static bool
cf_list_is_pure(const struct remat *r, struct exec_list *list)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_loop)
         return false;
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         if (!cf_list_is_pure(r, &nif->then_list) ||
             !cf_list_is_pure(r, &nif->else_list))
            return false;
         continue;
      }
      nir_foreach_instr(instr, nir_cf_node_as_block(node)) {
         if (instr->type != nir_instr_type_phi && classify(r, instr) == KIND_FIXED)
            return false;
      }
   }
   return true;
}

static bool
add_src_edge(nir_src *src, void *data)
{
   struct remat *r = ((void **)data)[0];
   nir_def *def = ((void **)data)[1];
   add_edge(r, 2 * src->ssa->index + 1, 2 * def->index, INF);
   return true;
}

/* Maximum flow from s to t. Gives up beyond limit, or without memory, and
 * returns false. */
static bool
max_flow(struct remat *r, void *ctx, unsigned n, unsigned s, unsigned t,
         int limit)
{
   uint32_t *via = ralloc_array(ctx, uint32_t, n);
   uint32_t *queue = ralloc_array(ctx, uint32_t, n);
   if (!via || !queue)
      return false;

   for (int total = 0; total <= limit;) {
      memset(via, 0xff, n * sizeof(*via));
      unsigned qh = 0, qt = 0;
      queue[qt++] = s;
      via[s] = UINT32_MAX - 1;
      struct edge *edges = util_dynarray_begin(&r->edges);
      while (qh < qt && via[t] == UINT32_MAX) {
         unsigned u = queue[qh++];
         for (uint32_t e = r->head[u]; e != UINT32_MAX; e = edges[e].next) {
            if (edges[e].cap > 0 && via[edges[e].to] == UINT32_MAX) {
               via[edges[e].to] = e;
               queue[qt++] = edges[e].to;
            }
         }
      }
      if (via[t] == UINT32_MAX) {
         for (unsigned i = 0; i < n; ++i)
            r->s_side[i] = via[i] != UINT32_MAX;
         return true;
      }

      int f = INF;
      for (unsigned v = t; v != s; v = edges[via[v] ^ 1].to)
         f = MIN2(f, edges[via[v]].cap);
      for (unsigned v = t; v != s; v = edges[via[v] ^ 1].to) {
         edges[via[v]].cap -= f;
         edges[via[v] ^ 1].cap += f;
      }
      total += f;
   }

   return false;
}

static nir_block *
use_block(nir_src *use)
{
   if (nir_src_is_if(use))
      return nir_cf_node_as_block(nir_cf_node_prev(&nir_src_use_if(use)->cf_node));
   nir_instr *ui = nir_src_use_instr(use);
   if (ui->type == nir_instr_type_phi)
      return list_entry(use, nir_phi_src, src)->pred;
   return ui->block;
}

struct need_work {
   struct remat *r;
   struct util_dynarray stack;
};

static void
push_need(struct need_work *w, nir_def *def)
{
   struct remat *r = w->r;
   if (r->need[def->index] || r->held[def->index] || r->s_side[2 * def->index])
      return;

   r->need[def->index] = true;
   util_dynarray_append(&w->stack, def);
}

static bool
push_need_src(nir_src *src, void *data)
{
   push_need(data, src->ssa);
   return true;
}

static void
mark_need(struct need_work *w, nir_def *def)
{
   push_need(w, def);

   while (util_dynarray_num_elements(&w->stack, nir_def *)) {
      nir_instr *instr = nir_def_instr(util_dynarray_pop(&w->stack, nir_def *));
      nir_foreach_src(instr, push_need_src, w);
      if (instr->type == nir_instr_type_phi)
         push_need(w, phi_if(instr)->condition.ssa);
   }
}

static bool
rewrite_src(nir_src *src, void *data)
{
   struct remat *r = data;
   nir_def *c = r->copy[src->ssa->index];
   if (c)
      nir_src_rewrite(src, c);
   return true;
}

static nir_def *
mapped(const struct remat *r, nir_def *def)
{
   return r->copy[def->index] ? r->copy[def->index] : def;
}

static void
copy_cf_list_until(struct remat *r, nir_builder *b, struct exec_list *list,
                   nir_cf_node *stop)
{
   nir_if *copied = NULL;

   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node == stop && node->type != nir_cf_node_block)
         break;

      if (node->type == nir_cf_node_loop)
         continue;

      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         bool any = false;
         nir_foreach_phi(phi, nir_cf_node_as_block(nir_cf_node_next(node)))
            any |= r->need[phi->def.index];

         copied = any ? nif : NULL;
         if (any) {
            nir_if *c = nir_push_if(b, mapped(r, nif->condition.ssa));
            c->control = nif->control;
            copy_cf_list_until(r, b, &nif->then_list, NULL);
            nir_push_else(b, c);
            copy_cf_list_until(r, b, &nif->else_list, NULL);
            nir_pop_if(b, c);
         }
         continue;
      }

      nir_foreach_instr(instr, nir_cf_node_as_block(node)) {
         nir_def *def = nir_instr_def(instr);
         if (!def || !r->need[def->index])
            continue;

         if (instr->type == nir_instr_type_phi) {
            nir_phi_instr *phi = nir_instr_as_phi(instr);
            nir_block *t = nir_if_last_then_block(copied);
            nir_block *e = nir_if_last_else_block(copied);
            r->copy[def->index] =
               nir_if_phi(b, mapped(r, nir_phi_get_src_from_block(phi, t)->src.ssa),
                          mapped(r, nir_phi_get_src_from_block(phi, e)->src.ssa));
         } else {
            nir_instr *clone = nir_instr_clone(b->shader, instr);
            nir_builder_instr_insert(b, clone);
            nir_foreach_src(clone, rewrite_src, r);
            r->copy[def->index] = nir_instr_def(clone);
         }
      }

      if (node == stop)
         break;
   }
}

static bool
remat_region(nir_function_impl *impl, const struct remat_spec *spec,
             unsigned load_cost, unsigned min_gain)
{
   nir_metadata_require(impl, nir_metadata_block_index | nir_metadata_dominance);
   if (nir_block_is_unreachable(spec->pre) ||
       nir_block_is_unreachable(spec->dom_block) ||
       !nir_block_dominates(spec->pre, spec->dom_block))
      return false;

   nir_index_ssa_defs(impl);

   struct remat r = {
      .spec = *spec,
      .edges = UTIL_DYNARRAY_INIT,
   };
   const nir_shader *nir = impl->function->shader;
   r.memory_writes = spec->check_shader_info_writes && nir->info.writes_memory;
   r.kills = spec->narrowed_exec ||
             (spec->check_shader_info_writes &&
              nir->info.stage == MESA_SHADER_FRAGMENT &&
              nir->info.fs.uses_discard);
   scan_side_effects(&r, impl);

   const unsigned defs = impl->ssa_alloc, s = 2 * defs, t = s + 1, n = t + 1;
   void *ctx = ralloc_context(NULL);
   r.held = rzalloc_array(ctx, uint8_t, defs);
   r.want = rzalloc_array(ctx, uint8_t, defs);
   r.inside = rzalloc_array(ctx, uint8_t, defs);
   r.need = rzalloc_array(ctx, uint8_t, defs);
   r.s_side = rzalloc_array(ctx, uint8_t, n);
   r.copy = rzalloc_array(ctx, nir_def *, defs);
   r.head = ralloc_array(ctx, uint32_t, n);
   if (!r.held || !r.want || !r.inside || !r.need || !r.s_side || !r.copy ||
       !r.head) {
      ralloc_free(ctx);
      return false;
   }
   memset(r.head, 0xff, n * sizeof(uint32_t));

   struct util_dynarray uses = UTIL_DYNARRAY_INIT;
   unsigned now = 0;

   nir_foreach_block_reverse(block, impl) {
      if (block->index > r.spec.pre->index || is_excluded(&r, block->index))
         continue;

      nir_foreach_instr_reverse(instr, block) {
         nir_def *def = nir_instr_def(instr);
         if (!def)
            continue;

         const unsigned i = def->index;
         nir_foreach_use_including_if(use, def) {
            nir_block *ub = use_block(use);
            const unsigned b = ub->index;
            if (b >= r.spec.want_first && b <= r.spec.want_last &&
                nir_block_dominates(r.spec.dom_block, ub)) {
               r.want[i] = true;
               struct use u = {use, def};
               util_dynarray_append(&uses, u);
            } else if (b > r.spec.pre->index) {
               r.held[i] = r.inside[i] = true;
            } else if (is_excluded(&r, b)) {
               r.inside[i] = true;
            } else if (nir_src_is_if(use)) {
               /* Conservative: assume that something in the if stays */
               r.inside[i] = true;
            } else {
               nir_def *ud = nir_instr_def(nir_src_use_instr(use));
               r.inside[i] |= !ud || r.inside[ud->index];
            }
         }

         /* copy_cf_list_until() reaches a closed if only through the phis after
          * it. What an arm hands over in another way, because the other arm
          * returns, stays. */
         const bool dominates = nir_block_dominates(block, r.spec.pre);
         const bool in_closed_cf = !in_ancestor_list(&r, impl, block);
         const enum kind kind =
            dominates && in_closed_cf ? KIND_FIXED : classify(&r, instr);
         if (r.want[i] && !r.held[i] && kind != KIND_FREE)
            now += halves(def);

         add_edge(&r, 2 * i, 2 * i + 1,
                  r.held[i] ? 0 : (dominates ? halves(def) : INF));
         if (r.want[i])
            add_edge(&r, 2 * i + 1, t, INF);

         if (kind == KIND_FIXED) {
            add_edge(&r, s, 2 * i, INF);
         } else {
            if (kind == KIND_LOAD && r.inside[i])
               add_edge(&r, s, 2 * i, load_cost);
            void *state[2] = {&r, def};
            nir_foreach_src(instr, add_src_edge, state);
            if (kind == KIND_PHI)
               add_edge(&r, 2 * phi_if(instr)->condition.ssa->index + 1, 2 * i, INF);
         }
      }
   }

   const bool progress =
      now >= min_gain && now < INF && max_flow(&r, ctx, n, s, t, now - min_gain);

   if (progress) {
      struct need_work w = {&r, UTIL_DYNARRAY_INIT};
      util_dynarray_foreach(&uses, struct use, u)
         mark_need(&w, u->def);
      util_dynarray_fini(&w.stack);

      nir_builder b = nir_builder_at(nir_after_phis(r.spec.dom_block));
      for (unsigned lvl = 0; lvl <= r.spec.anc_depth; ++lvl) {
         nir_cf_node *stop = lvl < r.spec.anc_depth
                                ? &r.spec.anc_ifs[lvl]->cf_node
                                : &r.spec.pre->cf_node;
         copy_cf_list_until(&r, &b, r.spec.anc_lists[lvl], stop);
      }

      util_dynarray_foreach(&uses, struct use, u) {
         if (r.copy[u->def->index])
            nir_src_rewrite(u->src, r.copy[u->def->index]);
      }
   }

   util_dynarray_fini(&uses);
   util_dynarray_fini(&r.edges);
   ralloc_free(ctx);
   return progress;
}

static bool
run_impl(nir_function_impl *impl, unsigned load_cost, unsigned min_gain)
{
   nir_loop *first = NULL, *last = NULL;
   foreach_list_typed(nir_cf_node, node, node, &impl->body) {
      if (node->type == nir_cf_node_loop) {
         last = nir_cf_node_as_loop(node);
         first = first ? first : last;
      }
   }
   if (!first)
      return false;

   nir_metadata_require(impl, nir_metadata_block_index | nir_metadata_dominance);

   nir_block *pre = nir_cf_node_as_block(nir_cf_node_prev(&first->cf_node));
   nir_block *after = nir_cf_node_as_block(nir_cf_node_next(&last->cf_node));
   struct remat_spec spec = {
      .pre = pre,
      .dom_block = after,
      .want_first = after->index,
      .want_last = impl->num_blocks - 1,
      .scan_end = after->index - 1,
      .anc_depth = 0,
      .narrowed_exec = false,
      .check_shader_info_writes = true,
   };
   spec.anc_lists[0] = &impl->body;
   return remat_region(impl, &spec, load_cost, min_gain);
}

static bool
is_free_for_pressure(const nir_instr *instr)
{
   if (instr->type == nir_instr_type_load_const ||
       instr->type == nir_instr_type_undef)
      return true;
   if (instr->type == nir_instr_type_intrinsic) {
      switch (nir_instr_as_intrinsic(instr)->intrinsic) {
      case nir_intrinsic_load_preamble:
      case nir_intrinsic_load_pixel_coord:
      case nir_intrinsic_load_global_invocation_id:
      case nir_intrinsic_load_local_invocation_id:
      case nir_intrinsic_load_barycentric_pixel:
      case nir_intrinsic_load_interpolated_input:
      case nir_intrinsic_load_coefficients_agx:
         return true;
      default:
         break;
      }
   }
   return false;
}

static bool
block_if_chain(nir_block *block, nir_if *chain[MAX_ANCESTORS],
               bool is_then[MAX_ANCESTORS], unsigned *depth_out)
{
   nir_if *rev_if[MAX_ANCESTORS];
   bool rev_then[MAX_ANCESTORS];
   unsigned depth = 0;

   nir_cf_node *node = &block->cf_node;
   while (node->parent && node->parent->type != nir_cf_node_function) {
      nir_cf_node *parent = node->parent;
      if (parent->type != nir_cf_node_if || depth >= MAX_ANCESTORS)
         return false;

      nir_if *nif = nir_cf_node_as_if(parent);
      bool in_then = block->index >= nir_if_first_then_block(nif)->index &&
                     block->index <= nir_if_last_then_block(nif)->index;
      rev_if[depth] = nif;
      rev_then[depth] = in_then;
      depth++;
      node = parent;
   }

   if (depth == 0)
      return false;

   for (unsigned i = 0; i < depth; ++i) {
      chain[i] = rev_if[depth - 1 - i];
      is_then[i] = rev_then[depth - 1 - i];
   }
   *depth_out = depth;
   return true;
}

static bool
find_peak_if_chain(nir_function_impl *impl, nir_if *chain[MAX_ANCESTORS],
                   bool is_then[MAX_ANCESTORS], unsigned *depth_out)
{
   nir_metadata_require(impl, nir_metadata_block_index | nir_metadata_dominance);

   void *ctx = ralloc_context(NULL);
   int *diff = rzalloc_array(ctx, int, impl->num_blocks + 1);
   if (!diff) {
      ralloc_free(ctx);
      return false;
   }

   nir_foreach_block(block, impl) {
      if (nir_block_is_unreachable(block))
         continue;

      nir_foreach_instr(instr, block) {
         nir_def *def = nir_instr_def(instr);
         if (!def || is_free_for_pressure(instr))
            continue;

         const unsigned def_b = block->index;
         unsigned max_u = def_b;
         nir_foreach_use_including_if(use, def) {
            const unsigned ub = use_block(use)->index;
            if (ub > max_u)
               max_u = ub;
         }

         const int h = (int)halves(def);
         diff[def_b] += h;
         diff[max_u + 1] -= h;
      }
   }

   int cur = 0, best = -1;
   nir_block *peak = NULL;
   nir_if *cand_chain[MAX_ANCESTORS];
   bool cand_then[MAX_ANCESTORS];
   unsigned cand_depth = 0;

   nir_foreach_block(block, impl) {
      cur += diff[block->index];
      if (nir_block_is_unreachable(block))
         continue;
      if (cur > best &&
          block_if_chain(block, cand_chain, cand_then, &cand_depth)) {
         best = cur;
         peak = block;
      }
   }

   ralloc_free(ctx);
   return peak && block_if_chain(peak, chain, is_then, depth_out);
}

static void
fill_ancestors(struct remat_spec *spec, nir_function_impl *impl,
               nir_if *const chain[MAX_ANCESTORS],
               const bool is_then[MAX_ANCESTORS], unsigned anc_depth)
{
   spec->anc_depth = anc_depth;
   spec->anc_lists[0] = &impl->body;
   for (unsigned k = 0; k < anc_depth; ++k) {
      spec->anc_ifs[k] = chain[k];
      if (is_then[k]) {
         spec->anc_lists[k + 1] = &chain[k]->then_list;
         spec->excl_first[k] = UINT32_MAX;
         spec->excl_last[k] = 0;
      } else {
         spec->anc_lists[k + 1] = &chain[k]->else_list;
         spec->excl_first[k] = nir_if_first_then_block(chain[k])->index;
         spec->excl_last[k] = nir_if_last_then_block(chain[k])->index;
      }
   }
}

bool
agx_nir_opt_remat_past_loops(nir_shader *nir, unsigned load_cost, unsigned min_gain)
{
   bool progress = false;
   nir_foreach_function_impl(impl, nir) {
      if (impl->function->is_preamble)
         continue;
      progress |= nir_progress(run_impl(impl, load_cost, min_gain), impl, nir_metadata_none);
   }
   return progress;
}

bool
agx_nir_opt_remat_past_ifs(nir_shader *nir, unsigned load_cost, unsigned min_gain)
{
   bool progress = false;

   nir_foreach_function_impl(impl, nir) {
      if (impl->function->is_preamble)
         continue;

      bool impl_progress = false;
      for (unsigned round = 0; round < 4; ++round) {
         nir_if *chain[MAX_ANCESTORS];
         bool is_then[MAX_ANCESTORS];
         unsigned depth = 0;
         if (!find_peak_if_chain(impl, chain, is_then, &depth))
            break;

         bool round_progress = false;

         /* Rematerialize post-if values across enclosing ifs, outermost to
          * innermost. */
         for (unsigned d = 0; d < depth && !round_progress; ++d) {
            nir_if *nif = chain[d];
            nir_block *pre = nir_cf_node_as_block(nir_cf_node_prev(&nif->cf_node));
            nir_block *after = nir_cf_node_as_block(nir_cf_node_next(&nif->cf_node));
            unsigned want_last =
               d == 0
                  ? impl->num_blocks - 1
                  : (is_then[d - 1]
                        ? nir_if_last_then_block(chain[d - 1])->index
                        : nir_if_last_else_block(chain[d - 1])->index);

            struct remat_spec spec = {
               .pre = pre,
               .dom_block = after,
               .want_first = after->index,
               .want_last = want_last,
               .scan_end = after->index - 1,
               .anc_depth = d,
               .narrowed_exec = d > 0,
               .check_shader_info_writes = false,
            };
            fill_ancestors(&spec, impl, chain, is_then, d);
            round_progress = remat_region(impl, &spec, load_cost, min_gain);
         }

         /* Sink/clone values used only in the opposite arm of an enclosing
          * two-armed if, innermost to outermost. */
         for (int d = (int)depth - 1; d >= 0 && !round_progress; --d) {
            nir_if *nif = chain[d];
            if (nir_cf_list_is_empty_block(&nif->then_list) ||
                nir_cf_list_is_empty_block(&nif->else_list))
               continue;

            nir_block *pre = nir_cf_node_as_block(nir_cf_node_prev(&nif->cf_node));
            nir_block *dom_block;
            unsigned want_first, want_last;
            if (is_then[d]) {
               dom_block = nir_if_first_else_block(nif);
               want_first = dom_block->index;
               want_last = nir_if_last_else_block(nif)->index;
            } else {
               dom_block = nir_if_first_then_block(nif);
               want_first = dom_block->index;
               want_last = nir_if_last_then_block(nif)->index;
            }

            struct remat_spec spec = {
               .pre = pre,
               .dom_block = dom_block,
               .want_first = want_first,
               .want_last = want_last,
               .scan_end = pre->index,
               .anc_depth = (unsigned)d,
               .narrowed_exec = true,
               .check_shader_info_writes = false,
            };
            fill_ancestors(&spec, impl, chain, is_then, (unsigned)d);
            round_progress = remat_region(impl, &spec, load_cost, min_gain);
         }

         if (!round_progress)
            break;

         impl_progress = true;
         nir_progress(true, impl, nir_metadata_none);
         nir_opt_dce(nir);
         nir_opt_dead_cf(nir);
         nir_opt_dce(nir);
      }

      if (!impl_progress)
         nir_no_progress(impl);
      progress |= impl_progress;
   }

   return progress;
}
