/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/*
 * Free registers in loops by computing values again after them.
 *
 * Large lighting shaders read a G-buffer or per-light structure, run a loop,
 * and then combine the result with values that the loop does not need. Sinking
 * moves what only the end of the shader reads. It cannot help if the beginning
 * reads it as well, or if it comes from a texture or load with other readers.
 * Because the worst point in a shader sets its thread count, values that wait
 * in registers across a loop lower occupancy for the entire shader.
 *
 * What is a pure function of its sources may be computed a second time, whole
 * ifs included. What to keep in registers and what to compute again is a minimum
 * cut of the expression graph: a value costs its registers if it is kept and
 * nothing if the loops hold it anyway. A texture read or load costs `load_cost`
 * registers if the code before the loop needs it too, so that it runs twice;
 * warp-uniform buffer loads cost at most 1 half because a single L1 broadcast
 * serves all 32 lanes, and mutually exclusive if-arms share their load weight.
 */

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/ralloc.h"
#include "util/u_dynarray.h"
#include "agx_nir.h"

#define INF 100000

struct edge {
   uint32_t to;
   int cap;
   uint32_t next;
};

struct use {
   nir_src *src;
   nir_def *def;
};

struct remat {
   nir_cf_node *first_node;
   nir_block *pre, *after;
   unsigned cf_first, cf_last; /* enclosing cf_list block index range */
   unsigned first, last;       /* blocks of the loop region and between them */
   unsigned s;
   bool memory_writes, kills;

   uint8_t *holds_across_loop; /* by block index: live here crosses a loop */
   uint8_t *held;              /* by ssa index: the loops read it */
   uint8_t *want;              /* read after the loops in cf_list */
   uint8_t *inside;            /* needed before/inside region */
   uint8_t *need;              /* to be computed again */
   uint8_t *ext_seen;          /* external def already wired in flow graph */
   uint8_t *s_side;
   nir_def **copy;

   uint32_t *head;
   struct util_dynarray edges;
};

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

static bool cf_list_has_loop(const struct exec_list *list);

static bool
cf_node_has_loop(const nir_cf_node *node)
{
   if (node->type == nir_cf_node_loop)
      return true;
   if (node->type == nir_cf_node_if) {
      const nir_if *nif = nir_cf_node_as_if(node);
      return cf_list_has_loop(&nif->then_list) ||
             cf_list_has_loop(&nif->else_list);
   }
   return false;
}

static bool
cf_list_has_loop(const struct exec_list *list)
{
   foreach_list_typed(const nir_cf_node, node, node, list) {
      if (cf_node_has_loop(node))
         return true;
   }
   return false;
}

static void
mark_all_blocks(uint8_t *marks, const nir_cf_node *node)
{
   if (node->type == nir_cf_node_block) {
      marks[nir_cf_node_as_block(node)->index] = true;
      return;
   }
   if (node->type == nir_cf_node_loop) {
      const nir_loop *loop = nir_cf_node_as_loop(node);
      foreach_list_typed(const nir_cf_node, child, node, &loop->body)
         mark_all_blocks(marks, child);
      return;
   }
   if (node->type == nir_cf_node_if) {
      const nir_if *nif = nir_cf_node_as_if(node);
      foreach_list_typed(const nir_cf_node, child, node, &nif->then_list)
         mark_all_blocks(marks, child);
      foreach_list_typed(const nir_cf_node, child, node, &nif->else_list)
         mark_all_blocks(marks, child);
   }
}

static bool
mark_holds_in_cf_list(uint8_t *marks, const struct exec_list *list)
{
   bool seen_loop = false;
   foreach_list_typed(const nir_cf_node, node, node, list) {
      if (seen_loop) {
         mark_all_blocks(marks, node);
         continue;
      }
      if (node->type == nir_cf_node_loop) {
         mark_all_blocks(marks, node);
         seen_loop = true;
      } else if (node->type == nir_cf_node_if) {
         const nir_if *nif = nir_cf_node_as_if(node);
         bool t = mark_holds_in_cf_list(marks, &nif->then_list);
         bool e = mark_holds_in_cf_list(marks, &nif->else_list);
         seen_loop |= t || e;
      }
   }
   return seen_loop;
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
      case nir_intrinsic_load_local_invocation_index:
      case nir_intrinsic_load_workgroup_id:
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
      if (info->has_dest &&
          !(info->flags & (NIR_INTRINSIC_SUBGROUP | NIR_INTRINSIC_QUADGROUP)) &&
          (!nir_intrinsic_has_access(intr) ||
           !(nir_intrinsic_access(intr) & (ACCESS_VOLATILE | ACCESS_COHERENT))) &&
          nir_intrinsic_can_reorder(intr) && !r->memory_writes)
         return KIND_LOAD;
      return KIND_FIXED;
   }

   default:
      return KIND_FIXED;
   }
}

/* What the blocks before the insertion point do. Scan the exact IR prefix
 * rather than whole-shader shader_info flags so epilogue memory writes after
 * the loops (standard in compute shaders) do not block rematerialization. */
static void
scan_side_effects(struct remat *r, nir_function_impl *impl, unsigned mem_start,
                  unsigned mem_end, unsigned kill_end)
{
   const unsigned scan_end = MAX2(mem_end, kill_end);
   nir_foreach_block(block, impl) {
      if (block->index > scan_end)
         break;

      const bool check_mem =
         block->index >= mem_start && block->index <= mem_end;
      const bool check_kill = block->index <= kill_end;

      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_jump) {
            if (check_kill) {
               const nir_jump_type type = nir_instr_as_jump(instr)->type;
               r->kills |= type == nir_jump_return || type == nir_jump_halt;
            }
         } else if (instr->type == nir_instr_type_call) {
            if (check_mem)
               r->memory_writes = true;
            if (check_kill)
               r->kills = true;
         } else if (instr->type == nir_instr_type_intrinsic) {
            const nir_intrinsic_op op =
               nir_instr_as_intrinsic(instr)->intrinsic;
            switch (op) {
            case nir_intrinsic_demote:
            case nir_intrinsic_demote_if:
            case nir_intrinsic_demote_samples:
            case nir_intrinsic_terminate:
            case nir_intrinsic_terminate_if:
            case nir_intrinsic_sample_mask_agx:
               if (check_kill)
                  r->kills = true;
               break;
            default:
               /* Stores, atomics and barriers of any kind of memory */
               if (check_mem) {
                  r->memory_writes |=
                     !(nir_intrinsic_infos[op].flags &
                       NIR_INTRINSIC_CAN_ELIMINATE);
               }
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

struct src_edge_ctx {
   struct remat *r;
   nir_def *def;
   bool inside_enclosing_loop;
};

static bool
add_src_edge(nir_src *src, void *data)
{
   struct src_edge_ctx *ctx = data;
   struct remat *r = ctx->r;
   nir_def *sdef = src->ssa;
   const unsigned si = sdef->index;

   /* Values defined outside the current cf_list already dominate `r->after`
    * and cannot be cloned by copy_cf_list(cf_list). Pin their in-node to `s`
    * so push_need stops at them, and charge their register cost only if they
    * are not already held across the loop by an enclosing loop or loop use. */
   if (nir_def_block(sdef)->index < r->cf_first && !r->ext_seen[si]) {
      r->ext_seen[si] = true;
      add_edge(r, r->s, 2 * si, INF);
      unsigned cost = halves(sdef);
      if (ctx->inside_enclosing_loop ||
          classify(r, nir_def_instr(sdef)) == KIND_FREE) {
         cost = 0;
      } else {
         nir_foreach_use_including_if(u, sdef) {
            const unsigned ub = use_block(u)->index;
            if ((ub >= r->first && ub <= r->last && r->holds_across_loop[ub]) ||
                ub > r->cf_last) {
               cost = 0;
               break;
            }
         }
      }
      add_edge(r, 2 * si, 2 * si + 1, cost);
   }

   add_edge(r, 2 * si + 1, 2 * ctx->def->index, INF);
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

struct need_work {
   struct remat *r;
   struct util_dynarray stack;
};

static void
push_need(struct need_work *w, nir_def *def)
{
   struct remat *r = w->r;
   if (r->need[def->index] || r->held[def->index] || r->s_side[2 * def->index] ||
       nir_def_block(def)->index < r->cf_first)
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
copy_cf_list(struct remat *r, nir_builder *b, struct exec_list *list)
{
   nir_if *copied = NULL;

   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node == r->first_node || node->type == nir_cf_node_loop)
         break;

      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         bool any = false;
         nir_foreach_phi(phi, nir_cf_node_as_block(nir_cf_node_next(node)))
            any |= r->need[phi->def.index];

         copied = any ? nif : NULL;
         if (any) {
            nir_if *c = nir_push_if(b, mapped(r, nif->condition.ssa));
            c->control = nif->control;
            copy_cf_list(r, b, &nif->then_list);
            nir_push_else(b, c);
            copy_cf_list(r, b, &nif->else_list);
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

      if (nir_cf_node_as_block(node) == r->pre)
         break;
   }
}

static bool
impl_has_return(nir_function_impl *impl)
{
   nir_foreach_block(block, impl) {
      nir_instr *last = nir_block_last_instr(block);
      if (last && last->type == nir_instr_type_jump &&
          nir_instr_as_jump(last)->type == nir_jump_return)
         return true;
   }
   return false;
}

static bool
run_cf_list_single(nir_function_impl *impl, struct exec_list *cf_list,
                   nir_cf_node *parent_node, bool inside_enclosing_loop,
                   nir_loop *outermost_loop, unsigned load_cost,
                   unsigned min_gain)
{
   nir_cf_node *first = NULL, *last = NULL;
   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      if (cf_node_has_loop(node)) {
         last = node;
         first = first ? first : last;
      }
   }
   if (!first)
      return false;

   nir_shader *nir = impl->function->shader;
   bool have_divergence = (impl->valid_metadata & nir_metadata_divergence) != 0;
   if (!have_divergence && !impl_has_return(impl)) {
      nir_divergence_options opts =
         nir->options ? nir->options->divergence_analysis_options : 0;
      nir_divergence_analysis_impl(impl, opts);
      have_divergence = true;
   }
   nir_metadata_require(impl, nir_metadata_block_index | nir_metadata_dominance);
   nir_index_ssa_defs(impl);

   nir_block *pre = nir_cf_node_as_block(nir_cf_node_prev(first));
   nir_block *after = nir_cf_node_as_block(nir_cf_node_next(last));
   if (nir_block_is_unreachable(after))
      return false;

   nir_block *cf_first_blk =
      nir_cf_node_as_block(exec_node_data(nir_cf_node, exec_list_get_head(cf_list), node));
   nir_block *cf_last_blk =
      nir_cf_node_as_block(exec_node_data(nir_cf_node, exec_list_get_tail(cf_list), node));

   const unsigned defs = impl->ssa_alloc, s = 2 * defs, t = s + 1, n = t + 1;
   struct remat r = {
      .first_node = first,
      .pre = pre,
      .after = after,
      .cf_first = cf_first_blk->index,
      .cf_last = cf_last_blk->index,
      .first = pre->index + 1,
      .last = after->index - 1,
      .s = s,
      .edges = UTIL_DYNARRAY_INIT,
   };

   const unsigned kill_end =
      outermost_loop ? MAX2(r.last, nir_loop_last_block(outermost_loop)->index)
                     : r.last;
   if (outermost_loop)
      r.kills = true;
   scan_side_effects(&r, impl, r.cf_first, r.last, kill_end);

   void *ctx = ralloc_context(NULL);
   r.holds_across_loop = rzalloc_array(ctx, uint8_t, impl->num_blocks);
   r.held = rzalloc_array(ctx, uint8_t, defs);
   r.want = rzalloc_array(ctx, uint8_t, defs);
   r.inside = rzalloc_array(ctx, uint8_t, defs);
   r.need = rzalloc_array(ctx, uint8_t, defs);
   r.ext_seen = rzalloc_array(ctx, uint8_t, defs);
   r.s_side = rzalloc_array(ctx, uint8_t, n);
   r.copy = rzalloc_array(ctx, nir_def *, defs);
   r.head = ralloc_array(ctx, uint32_t, n);
   if (!r.holds_across_loop || !r.held || !r.want || !r.inside || !r.need ||
       !r.ext_seen || !r.s_side || !r.copy || !r.head) {
      ralloc_free(ctx);
      return false;
   }
   memset(r.head, 0xff, n * sizeof(uint32_t));

   bool seen_loop = false;
   for (nir_cf_node *node = first;; node = nir_cf_node_next(node)) {
      if (seen_loop) {
         mark_all_blocks(r.holds_across_loop, node);
      } else if (node->type == nir_cf_node_loop) {
         mark_all_blocks(r.holds_across_loop, node);
         seen_loop = true;
      } else if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         bool th = mark_holds_in_cf_list(r.holds_across_loop, &nif->then_list);
         bool el = mark_holds_in_cf_list(r.holds_across_loop, &nif->else_list);
         seen_loop |= th || el;
      }
      if (node == last)
         break;
   }

   struct util_dynarray uses = UTIL_DYNARRAY_INIT;
   unsigned now = 0;

   nir_foreach_block_reverse(block, impl) {
      if (block->index >= r.first)
         continue;
      if (block->index < r.cf_first)
         break;

      nir_foreach_instr_reverse(instr, block) {
         nir_def *def = nir_instr_def(instr);
         if (!def)
            continue;

         const unsigned i = def->index;
         nir_foreach_use_including_if(use, def) {
            nir_block *ub = use_block(use);
            const unsigned b = ub->index;
            if (b > r.last && b <= r.cf_last &&
                nir_block_dominates(r.after, ub)) {
               r.want[i] = true;
               struct use u = {use, def};
               util_dynarray_append(&uses, u);
            } else if (b > r.cf_last ||
                       (b > r.last && !nir_block_dominates(r.after, ub))) {
               r.held[i] = r.inside[i] = true;
            } else if (b >= r.first) {
               r.inside[i] = true;
               if (r.holds_across_loop[b])
                  r.held[i] = true;
            } else if (nir_src_is_if(use)) {
               /* Conservative: assume that something in the if stays */
               r.inside[i] = true;
            } else {
               nir_def *ud = nir_instr_def(nir_src_use_instr(use));
               r.inside[i] |= !ud || r.inside[ud->index];
            }
         }

         /* copy_cf_list() reaches an if only through the phis after it. What an
          * arm hands over in another way, because the other arm returns or
          * breaks, stays. */
         const bool dominates = nir_block_dominates(block, r.pre);
         const bool in_if = block->cf_node.parent != parent_node;
         const enum kind kind =
            dominates && in_if ? KIND_FIXED : classify(&r, instr);
         if (r.want[i] && !r.held[i] && kind != KIND_FREE)
            now += halves(def);

         add_edge(&r, 2 * i, 2 * i + 1,
                  r.held[i] ? 0 : (dominates ? halves(def) : INF));
         if (r.want[i])
            add_edge(&r, 2 * i + 1, t, INF);

         if (kind == KIND_FIXED) {
            add_edge(&r, s, 2 * i, INF);
         } else {
            if (kind == KIND_LOAD && r.inside[i]) {
               unsigned cost = load_cost;
               if (have_divergence && instr->type == nir_instr_type_intrinsic &&
                   !def->divergent)
                  cost = MIN2(cost, 1u);
               else if (in_if && cost > 1u)
                  cost = DIV_ROUND_UP(cost, 2u);
               add_edge(&r, s, 2 * i, cost);
            }
            struct src_edge_ctx sctx = {&r, def, inside_enclosing_loop};
            nir_foreach_src(instr, add_src_edge, &sctx);
            if (kind == KIND_PHI)
               add_src_edge(&phi_if(instr)->condition, &sctx);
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

      nir_builder b = nir_builder_at(nir_after_phis(r.after));
      copy_cf_list(&r, &b, cf_list);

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
run_cf_list(nir_function_impl *impl, struct exec_list *cf_list,
            nir_cf_node *parent_node, bool inside_enclosing_loop,
            nir_loop *outermost_loop, unsigned load_cost, unsigned min_gain)
{
   bool progress = false;
   if (run_cf_list_single(impl, cf_list, parent_node, inside_enclosing_loop,
                          outermost_loop, load_cost, min_gain)) {
      nir_progress(true, impl, nir_metadata_none);
      progress = true;
   }

   foreach_list_typed_safe(nir_cf_node, node, node, cf_list) {
      if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         progress |= run_cf_list(impl, &loop->body, &loop->cf_node, true,
                                 outermost_loop ? outermost_loop : loop,
                                 load_cost, min_gain);
      } else if (node->type == nir_cf_node_if && cf_node_has_loop(node)) {
         nir_if *nif = nir_cf_node_as_if(node);
         if (cf_list_has_loop(&nif->then_list)) {
            progress |= run_cf_list(impl, &nif->then_list, &nif->cf_node,
                                    inside_enclosing_loop, outermost_loop,
                                    load_cost, min_gain);
         }
         if (cf_list_has_loop(&nif->else_list)) {
            progress |= run_cf_list(impl, &nif->else_list, &nif->cf_node,
                                    inside_enclosing_loop, outermost_loop,
                                    load_cost, min_gain);
         }
      }
   }

   return progress;
}

bool
agx_nir_opt_remat_past_loops(nir_shader *nir, unsigned load_cost, unsigned min_gain)
{
   bool progress = false;
   nir_foreach_function_impl(impl, nir) {
      if (impl->function->is_preamble)
         continue;
      bool impl_progress = run_cf_list(impl, &impl->body, &impl->cf_node, false,
                                       NULL, load_cost, min_gain);
      if (!impl_progress)
         nir_no_progress(impl);
      progress |= impl_progress;
   }
   return progress;
}
