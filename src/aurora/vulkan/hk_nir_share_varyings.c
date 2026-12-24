/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "hk_nir_share_varyings.h"

#include "nir.h"
#include "nir_builder.h"

#include "util/hash_table.h"
#include "util/ralloc.h"

/* The components of VARYING_SLOT_VAR0..31. */
#define NUM_SLOTS (32 * 4)

/* When a value of the fragment shader is needed is a set of assignments to at
 * most six uniform conditions, one bit for each of the 64 assignments. */
#define MAX_CONDITIONS 6
#define ALWAYS         UINT64_MAX

static const uint64_t condition_true[MAX_CONDITIONS] = {
   UINT64_C(0xaaaaaaaaaaaaaaaa), UINT64_C(0xcccccccccccccccc),
   UINT64_C(0xf0f0f0f0f0f0f0f0), UINT64_C(0xff00ff00ff00ff00),
   UINT64_C(0xffff0000ffff0000), UINT64_C(0xffffffff00000000),
};

/* Properties of the values of the fragment shader */
#define DEF_UNIFORM BITFIELD_BIT(0) /* the vertex shader can compute it, too */
#define DEF_VARYING BITFIELD_BIT(1) /* arithmetic on interpolated inputs */

struct slot {
   /* Fragment shader: how the only kind of load interpolates, and when a load
    * is needed. */
   bool loaded;
   nir_intrinsic_op bary;
   enum glsl_interp_mode mode;
   unsigned base;
   uint64_t needed;

   /* Vertex shader: the only store, and where it is in the program */
   nir_intrinsic_instr *store;
   unsigned store_index;

   /* Either shader accesses the slot in a way that this pass leaves alone. */
   bool blocked;
};

struct group {
   unsigned count;
   uint8_t slots[NUM_SLOTS];
};

struct state {
   nir_shader *vs, *fs;
   bool soft_fault;

   uint8_t *props;   /* by nir_def::index */
   uint64_t *needed; /* by nir_def::index */

   unsigned num_conditions;
   nir_scalar conditions[MAX_CONDITIONS];

   struct slot slots[NUM_SLOTS];
};

static bool
is_top_level(const nir_instr *instr)
{
   return instr->block->cf_node.parent->type == nir_cf_node_function;
}

/* The slots that an I/O intrinsic may access */
static void
block_slots(struct state *s, const nir_intrinsic_instr *intr)
{
   const nir_io_semantics sem = nir_intrinsic_io_semantics(intr);

   for (unsigned i = 0; i < sem.num_slots; ++i) {
      const int var = (int)(sem.location + i) - VARYING_SLOT_VAR0;
      if (var < 0 || var >= 32)
         continue;
      for (unsigned c = 0; c < 4; ++c)
         s->slots[var * 4 + c].blocked = true;
   }
}

/* A 32-bit access of components of one generic varying, without anything that
 * ties it to that varying. */
static bool
is_plain_varying(const nir_intrinsic_instr *intr, unsigned bit_size,
                 const nir_src *offset)
{
   const nir_io_semantics sem = nir_intrinsic_io_semantics(intr);

   return bit_size == 32 && sem.location >= VARYING_SLOT_VAR0 &&
          sem.location <= VARYING_SLOT_VAR31 && sem.num_slots == 1 &&
          nir_src_is_const(*offset) && nir_src_as_uint(*offset) == 0 &&
          !sem.gs_streams && !sem.medium_precision && !sem.per_view &&
          !sem.high_16bits && !sem.high_dvec2 && !sem.no_varying &&
          !sem.interp_explicit_strict && !sem.clamp;
}

static unsigned
first_slot(const nir_intrinsic_instr *intr)
{
   return (nir_intrinsic_io_semantics(intr).location - VARYING_SLOT_VAR0) * 4 +
          nir_intrinsic_component(intr);
}

static bool
is_plain_load(const nir_intrinsic_instr *intr)
{
   if (intr->intrinsic != nir_intrinsic_load_interpolated_input ||
       !is_plain_varying(intr, intr->def.bit_size, &intr->src[1]))
      return false;

   const nir_intrinsic_instr *bary = nir_src_as_intrinsic(intr->src[0]);
   return bary && (bary->intrinsic == nir_intrinsic_load_barycentric_pixel ||
                   bary->intrinsic == nir_intrinsic_load_barycentric_centroid ||
                   bary->intrinsic == nir_intrinsic_load_barycentric_sample);
}

/* The memory that a constant load reads */
enum memory {
   MEMORY_UNKNOWN,
   MEMORY_DRIVER, /* the root table or a descriptor set, valid in every stage */
   MEMORY_BUFFER, /* a buffer whose descriptor is valid on every path */
};

static enum memory
pointed_memory(const struct state *s, nir_scalar ptr)
{
   while (nir_scalar_is_alu(ptr)) {
      const nir_op op = nir_scalar_alu_op(ptr);

      if (op == nir_op_iadd) {
         const nir_scalar a = nir_scalar_chase_alu_src(ptr, 0);
         const nir_scalar b = nir_scalar_chase_alu_src(ptr, 1);
         if (nir_scalar_is_const(b))
            ptr = a;
         else if (nir_scalar_is_const(a))
            ptr = b;
         else
            return MEMORY_UNKNOWN;
      } else if (op == nir_op_mov) {
         ptr = nir_scalar_chase_alu_src(ptr, 0);
      } else if (op == nir_op_pack_64_2x32) {
         const nir_alu_instr *alu = nir_def_as_alu(ptr.def);
         if (alu->src[0].swizzle[0] != 0 || alu->src[0].swizzle[1] != 1)
            return MEMORY_UNKNOWN;
         ptr = nir_get_scalar(alu->src[0].src.ssa, 0);
      } else if (op == nir_op_pack_64_2x32_split) {
         const nir_scalar lo = nir_scalar_chase_alu_src(ptr, 0);
         const nir_scalar hi = nir_scalar_chase_alu_src(ptr, 1);
         if (lo.def != hi.def || lo.comp != 0 || hi.comp != 1)
            return MEMORY_UNKNOWN;
         ptr = lo;
      } else {
         return MEMORY_UNKNOWN;
      }
   }

   if (!nir_scalar_is_intrinsic(ptr) || ptr.comp != 0)
      return MEMORY_UNKNOWN;

   const nir_intrinsic_instr *base = nir_def_as_intrinsic(ptr.def);
   switch (base->intrinsic) {
   case nir_intrinsic_load_root_agx:
   case nir_intrinsic_load_descriptor_set_agx:
      return MEMORY_DRIVER;

   case nir_intrinsic_load_global_constant:
   case nir_intrinsic_load_global_constant_offset: {
      /* Every fragment that runs reads the buffer (see is_uniform_intrinsic()),
       * but a draw may have no fragments. Its vertices may read the buffer only
       * if the descriptor is valid regardless, or a bad one does no harm. */
      const unsigned access = nir_intrinsic_access(base);
      return (access & ACCESS_BUFFER_DESCRIPTOR_AGX) ||
                   (s->soft_fault && (access & ACCESS_BUFFER_BINDING_AGX))
                ? MEMORY_BUFFER
                : MEMORY_UNKNOWN;
   }

   default:
      return MEMORY_UNKNOWN;
   }
}

static enum memory
loaded_memory(const struct state *s, const nir_intrinsic_instr *intr)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_load_global_constant:
   case nir_intrinsic_load_global_constant_offset:
   case nir_intrinsic_load_global_constant_bounded:
      return pointed_memory(s, nir_get_scalar(intr->src[0].ssa, 0));
   default:
      return MEMORY_UNKNOWN;
   }
}

static bool
is_uniform_src(nir_src *src, void *data)
{
   const struct state *s = data;
   return s->props[src->ssa->index] & DEF_UNIFORM;
}

static bool
is_uniform_intrinsic(const struct state *s, nir_intrinsic_instr *intr)
{
   if (intr->intrinsic == nir_intrinsic_load_root_agx ||
       intr->intrinsic == nir_intrinsic_load_descriptor_set_agx)
      return true;

   const enum memory memory = loaded_memory(s, intr);
   if (memory == MEMORY_UNKNOWN ||
       !nir_foreach_src(&intr->instr, is_uniform_src, (void *)s))
      return false;

   const unsigned access = nir_intrinsic_access(intr);
   if (access & (ACCESS_VOLATILE | ACCESS_COHERENT))
      return false;

   /* Below a branch the read may be out of bounds in a draw that does not take
    * the branch. */
   return is_top_level(&intr->instr) || (access & ACCESS_CAN_SPECULATE);
}

/* The two shaders are optimized on their own after this, but have to agree on
 * the conditions. So take no floating point operation that rounds: it could be
 * fused or reordered in one of them only. NIR makes a minimum or maximum out of
 * two comparisons with the same value. */
static bool
is_uniform_alu(const struct state *s, nir_alu_instr *alu)
{
   switch (alu->op) {
   case nir_op_b2f16:
   case nir_op_b2f32:
   case nir_op_fmin:
   case nir_op_fmax:
      break;
   default:
      if (nir_alu_type_get_base_type(nir_op_infos[alu->op].output_type) ==
          nir_type_float)
         return false;
      break;
   }

   return nir_foreach_src(&alu->instr, is_uniform_src, (void *)s);
}

static bool
is_varying_alu(const struct state *s, const nir_alu_instr *alu)
{
   for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; ++i) {
      if (s->props[alu->src[i].src.ssa->index] & DEF_VARYING)
         return true;
   }
   return false;
}

/* Find the loads and stores that can move, and the properties of the values of
 * the fragment shader. */
static bool
gather(struct state *s)
{
   nir_function_impl *fs = nir_shader_get_entrypoint(s->fs);
   nir_function_impl *vs = nir_shader_get_entrypoint(s->vs);
   unsigned num_loaded = 0;

   nir_foreach_block(block, fs) {
      nir_foreach_instr(instr, block) {
         nir_def *def = nir_instr_def(instr);

         switch (instr->type) {
         case nir_instr_type_load_const:
            s->props[def->index] = DEF_UNIFORM;
            break;

         case nir_instr_type_alu:
            if (is_uniform_alu(s, nir_instr_as_alu(instr)))
               s->props[def->index] = DEF_UNIFORM;
            else if (is_varying_alu(s, nir_instr_as_alu(instr)))
               s->props[def->index] = DEF_VARYING;
            break;

         case nir_instr_type_intrinsic: {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);

            if (is_plain_load(intr)) {
               const nir_intrinsic_instr *bary =
                  nir_src_as_intrinsic(intr->src[0]);
               const unsigned first = first_slot(intr);

               for (unsigned c = 0; c < intr->def.num_components; ++c) {
                  struct slot *slot = &s->slots[first + c];
                  if (!slot->loaded) {
                     slot->loaded = true;
                     slot->bary = bary->intrinsic;
                     slot->mode = nir_intrinsic_interp_mode(bary);
                     slot->base = nir_intrinsic_base(intr);
                     num_loaded++;
                  } else if (slot->bary != bary->intrinsic ||
                             slot->mode != nir_intrinsic_interp_mode(bary)) {
                     slot->blocked = true;
                  }
               }
               s->props[def->index] = DEF_VARYING;
            } else if (nir_intrinsic_has_io_semantics(intr) &&
                       nir_intrinsic_infos[intr->intrinsic].has_dest) {
               block_slots(s, intr);
            } else if (def && is_uniform_intrinsic(s, intr)) {
               s->props[def->index] = DEF_UNIFORM;
            }
            break;
         }

         default:
            break;
         }
      }
   }

   if (num_loaded < 2)
      return false;

   unsigned index = 0;
   nir_foreach_block(block, vs) {
      nir_foreach_instr(instr, block) {
         index++;
         if (instr->type != nir_instr_type_intrinsic)
            continue;

         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (!nir_intrinsic_has_io_semantics(intr) ||
             intr->intrinsic == nir_intrinsic_load_input)
            continue;

         if (intr->intrinsic != nir_intrinsic_store_output ||
             !is_plain_varying(intr, nir_src_bit_size(intr->src[0]),
                               &intr->src[1]) ||
             nir_instr_xfb_write_mask(intr) || !is_top_level(instr)) {
            block_slots(s, intr);
            continue;
         }

         const unsigned first = first_slot(intr);
         u_foreach_bit(c, nir_intrinsic_write_mask(intr)) {
            struct slot *slot = &s->slots[first + c];
            if (slot->store)
               slot->blocked = true;
            slot->store = intr;
            slot->store_index = index;
         }
      }
   }

   return true;
}

static bool
need_src(nir_src *src, void *data)
{
   struct state *s = data;
   s->needed[src->ssa->index] = ALWAYS;
   return true;
}

/* The set of assignments in which the condition of a select is true, or 0 if
 * it is not one of the conditions. Only selects between interpolated values
 * are worth one of the few conditions. */
static uint64_t
condition_set(struct state *s, nir_alu_instr *alu)
{
   if (alu->op != nir_op_bcsel || alu->def.num_components != 1 ||
       !(s->props[alu->src[0].src.ssa->index] & DEF_UNIFORM) ||
       !((s->props[alu->src[1].src.ssa->index] |
          s->props[alu->src[2].src.ssa->index]) &
         DEF_VARYING))
      return 0;

   const nir_scalar cond =
      nir_get_scalar(alu->src[0].src.ssa, alu->src[0].swizzle[0]);

   for (unsigned i = 0; i < s->num_conditions; ++i) {
      if (nir_scalar_equal(s->conditions[i], cond))
         return condition_true[i];
   }
   if (s->num_conditions == MAX_CONDITIONS)
      return 0;

   s->conditions[s->num_conditions] = cond;
   return condition_true[s->num_conditions++];
}

/* Find when the fragment shader needs each loaded component. */
static void
gather_needed(struct state *s)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(s->fs);

   /* Control flow needs its values always. A phi in a loop header comes before
    * some of its sources, so handle all of them up front. */
   nir_foreach_block(block, impl) {
      nir_foreach_phi(phi, block)
         nir_foreach_src(&phi->instr, need_src, s);

      nir_if *nif = nir_block_get_following_if(block);
      if (nif)
         need_src(&nif->condition, s);
   }

   nir_foreach_block_reverse(block, impl) {
      nir_foreach_instr_reverse(instr, block) {
         if (instr->type == nir_instr_type_phi)
            continue;

         if (instr->type != nir_instr_type_alu) {
            nir_foreach_src(instr, need_src, s);
            continue;
         }

         nir_alu_instr *alu = nir_instr_as_alu(instr);
         const uint64_t needed = s->needed[alu->def.index];
         const uint64_t cond = needed ? condition_set(s, alu) : 0;

         for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; ++i) {
            uint64_t src_needed = needed;
            if (cond && i > 0)
               src_needed &= i == 1 ? cond : ~cond;

            nir_def *src = alu->src[i].src.ssa;
            s->needed[src->index] |= src_needed;

            /* The components of an input are needed at different times. */
            nir_intrinsic_instr *load = nir_def_as_intrinsic_or_null(src);
            if (load && is_plain_load(load)) {
               const unsigned first = first_slot(load);
               for (unsigned c = 0;
                    c < nir_ssa_alu_instr_src_components(alu, i); ++c)
                  s->slots[first + alu->src[i].swizzle[c]].needed |= src_needed;
            }
         }
      }
   }

   /* Loads whose value goes anywhere else */
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic ||
             !is_plain_load(nir_instr_as_intrinsic(instr)))
            continue;

         nir_intrinsic_instr *load = nir_instr_as_intrinsic(instr);
         nir_foreach_use_including_if(use, &load->def) {
            if (!nir_src_is_if(use) &&
                nir_src_use_instr(use)->type == nir_instr_type_alu)
               continue;
            for (unsigned c = 0; c < load->def.num_components; ++c)
               s->slots[first_slot(load) + c].needed = ALWAYS;
         }
      }
   }
}

/* The members of the group that some assignment of the region needs */
static struct group
needed_members(const struct state *s, const struct group *g, uint64_t region)
{
   struct group out = {0};
   for (unsigned i = 0; i < g->count; ++i) {
      if (s->slots[g->slots[i]].needed & region)
         out.slots[out.count++] = g->slots[i];
   }
   return out;
}

/* A condition that divides the members of a group, or -1 if there is none */
static int
dividing_condition(const struct state *s, const struct group *g,
                   uint64_t region)
{
   for (unsigned i = 0; i < s->num_conditions; ++i) {
      const uint64_t cond = condition_true[i];
      const unsigned yes = needed_members(s, g, region & cond).count;
      const unsigned no = needed_members(s, g, region & ~cond).count;
      if (yes && no && yes < g->count && no < g->count)
         return i;
   }
   return -1;
}

/* Whether single conditions can pick the needed member of the group. They
 * cannot if two members are needed together. */
static bool
can_pick(const struct state *s, const struct group *g, uint64_t region)
{
   if (g->count <= 1)
      return true;

   const int i = dividing_condition(s, g, region);
   if (i < 0)
      return false;

   const uint64_t yes = region & condition_true[i];
   const uint64_t no = region & ~condition_true[i];
   const struct group g_yes = needed_members(s, g, yes);
   const struct group g_no = needed_members(s, g, no);
   return can_pick(s, &g_yes, yes) && can_pick(s, &g_no, no);
}

static bool
can_join(const struct state *s, const struct group *g, unsigned member)
{
   const struct slot *slot = &s->slots[member];
   const struct slot *leader = &s->slots[g->slots[0]];

   if (slot->bary != leader->bary || slot->mode != leader->mode)
      return false;

   struct group joined = *g;
   joined.slots[joined.count++] = member;
   return can_pick(s, &joined, ALWAYS);
}

struct vs_builder {
   struct state *s;
   nir_builder b;
   struct hash_table *remap;
};

static bool
clone_src(nir_src *src, void *data)
{
   struct vs_builder *vb = data;
   nir_instr *instr = nir_def_instr(src->ssa);

   if (_mesa_hash_table_search(vb->remap, src->ssa))
      return true;

   nir_foreach_src(instr, clone_src, vb);

   nir_instr *clone = nir_instr_clone_deep(vb->b.shader, instr, vb->remap);
   nir_builder_instr_insert(&vb->b, clone);

   /* Keep both copies from being optimized into something that treats NaN in
    * another way. */
   if (instr->type == nir_instr_type_alu) {
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      alu->fp_math_ctrl =
         nir_op_valid_fp_math_ctrl(alu->op, nir_fp_no_fast_math);
      nir_instr_as_alu(clone)->fp_math_ctrl = alu->fp_math_ctrl;
   } else if (instr->type == nir_instr_type_intrinsic &&
              loaded_memory(vb->s, nir_instr_as_intrinsic(instr)) ==
                 MEMORY_BUFFER) {
      vb->b.shader->info.vs.reads_fs_buffers = true;
   }
   return true;
}

/* The value of a condition of the fragment shader in the vertex shader */
static nir_def *
clone_condition(struct vs_builder *vb, nir_scalar cond)
{
   nir_src src = nir_src_for_ssa(cond.def);
   clone_src(&src, vb);

   struct hash_entry *entry = _mesa_hash_table_search(vb->remap, cond.def);
   return nir_channel(&vb->b, entry->data, cond.comp);
}

static nir_def *
stored_value(struct vs_builder *vb, unsigned member)
{
   nir_intrinsic_instr *store = vb->s->slots[member].store;
   return nir_channel(&vb->b, store->src[0].ssa, member - first_slot(store));
}

static nir_def *
pick_value(struct vs_builder *vb, const struct group *g, uint64_t region)
{
   const struct state *s = vb->s;

   if (g->count == 1)
      return stored_value(vb, g->slots[0]);

   const int i = dividing_condition(s, g, region);
   assert(i >= 0);

   const uint64_t yes = region & condition_true[i];
   const uint64_t no = region & ~condition_true[i];
   const struct group g_yes = needed_members(s, g, yes);
   const struct group g_no = needed_members(s, g, no);

   nir_def *cond = clone_condition(vb, s->conditions[i]);
   nir_def *if_yes = pick_value(vb, &g_yes, yes);
   nir_def *if_no = pick_value(vb, &g_no, no);
   return nir_bcsel(&vb->b, cond, if_yes, if_no);
}

/* Write the needed member of the group to the slot of the first. */
static void
write_group(struct state *s, const struct group *g)
{
   const unsigned leader = g->slots[0];
   nir_intrinsic_instr *old = s->slots[leader].store;
   nir_intrinsic_instr *last = old;
   unsigned last_index = s->slots[leader].store_index;
   bool no_signed_zero = true;

   for (unsigned i = 0; i < g->count; ++i) {
      const struct slot *slot = &s->slots[g->slots[i]];
      no_signed_zero &= nir_intrinsic_io_semantics(slot->store).no_signed_zero;
      if (slot->store_index > last_index) {
         last = slot->store;
         last_index = slot->store_index;
      }
   }

   struct vs_builder vb = {
      .s = s,
      .b = nir_builder_at(nir_after_instr(&last->instr)),
      .remap = _mesa_pointer_hash_table_create(NULL),
   };

   nir_def *value = pick_value(&vb, g, ALWAYS);

   nir_intrinsic_instr *store =
      nir_instr_as_intrinsic(nir_instr_clone(s->vs, &old->instr));
   nir_builder_instr_insert(&vb.b, &store->instr);
   nir_src_rewrite(&store->src[0], value);
   store->num_components = 1;
   nir_intrinsic_set_write_mask(store, 0x1);
   nir_intrinsic_set_component(store, leader % 4);
   nir_io_semantics sem = nir_intrinsic_io_semantics(store);
   sem.no_signed_zero = no_signed_zero;
   nir_intrinsic_set_io_semantics(store, sem);

   /* The other members lose their reader. nir_opt_varyings removes them. The
    * old store must not go away yet: another group may still take a value or
    * its place from it. */
   nir_intrinsic_set_write_mask(
      old,
      nir_intrinsic_write_mask(old) & ~BITFIELD_BIT(leader - first_slot(old)));

   _mesa_hash_table_destroy(vb.remap, NULL);
}

struct read_state {
   const struct state *s;
   int16_t leaders[NUM_SLOTS];
};

/* Make the loads of the members load the slot of the first. */
static bool
read_group(nir_builder *b, nir_intrinsic_instr *load, void *data)
{
   const struct read_state *read = data;

   if (!is_plain_load(load))
      return false;

   assert(load->def.num_components == 1);
   const int leader = read->leaders[first_slot(load)];
   if (leader < 0)
      return false;

   /* Members may disagree on whether the sign of zero matters. */
   nir_io_semantics sem = nir_intrinsic_io_semantics(load);
   sem.location = VARYING_SLOT_VAR0 + leader / 4;
   sem.no_signed_zero = false;
   nir_intrinsic_set_io_semantics(load, sem);
   nir_intrinsic_set_component(load, leader % 4);
   nir_intrinsic_set_base(load, read->s->slots[leader].base);
   return true;
}

static bool
is_one_function(const nir_shader *nir)
{
   unsigned count = 0;
   nir_foreach_function_impl(impl, nir)
      count++;
   return count == 1;
}

bool
hk_nir_share_exclusive_varyings(nir_shader *vs, nir_shader *fs, bool soft_fault)
{
   if (vs->info.stage != MESA_SHADER_VERTEX ||
       fs->info.stage != MESA_SHADER_FRAGMENT || !is_one_function(vs) ||
       !is_one_function(fs))
      return false;

   /* The shaders have to evaluate the conditions the same way. */
   if (vs->info.float_controls_execution_mode !=
       fs->info.float_controls_execution_mode)
      return false;

   nir_function_impl *impl = nir_shader_get_entrypoint(fs);
   nir_index_ssa_defs(impl);

   struct state *s = rzalloc(NULL, struct state);
   s->vs = vs;
   s->fs = fs;
   s->soft_fault = soft_fault;
   s->props = rzalloc_array(s, uint8_t, impl->ssa_alloc);
   s->needed = rzalloc_array(s, uint64_t, impl->ssa_alloc);

   if (!gather(s)) {
      ralloc_free(s);
      return false;
   }
   gather_needed(s);

   if (!s->num_conditions) {
      ralloc_free(s);
      return false;
   }

   /* Put each slot in the first group that has room for it, starting with the
    * slots that are needed most. */
   struct group *groups = rzalloc_array(s, struct group, NUM_SLOTS);
   unsigned num_groups = 0;
   bool progress = false;

   for (int size = 63; size > 0; --size) {
      for (unsigned i = 0; i < NUM_SLOTS; ++i) {
         const struct slot *slot = &s->slots[i];
         if (!slot->loaded || !slot->store || slot->blocked ||
             util_bitcount64(slot->needed) != size)
            continue;

         unsigned g = 0;
         while (g < num_groups && !can_join(s, &groups[g], i))
            g++;

         progress |= g < num_groups;
         num_groups = MAX2(num_groups, g + 1);
         groups[g].slots[groups[g].count++] = i;
      }
   }

   if (progress) {
      struct read_state read = {.s = s};
      memset(read.leaders, 0xff, sizeof(read.leaders));

      for (unsigned g = 0; g < num_groups; ++g) {
         if (groups[g].count < 2)
            continue;
         write_group(s, &groups[g]);
         for (unsigned i = 0; i < groups[g].count; ++i)
            read.leaders[groups[g].slots[i]] = groups[g].slots[0];
      }

      /* Loads of different members become the same, and linking merges them if
       * they are scalar. Otherwise the shader would interpolate the value again
       * for each vector that contains it. */
      nir_lower_io_to_scalar(fs, nir_var_shader_in, NULL, NULL);
      nir_shader_intrinsics_pass(fs, read_group, nir_metadata_control_flow,
                                 &read);

      /* Stores that lost all their components */
      nir_foreach_block(block, nir_shader_get_entrypoint(vs)) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic ==
                   nir_intrinsic_store_output &&
                !nir_intrinsic_write_mask(nir_instr_as_intrinsic(instr)))
               nir_instr_remove(instr);
         }
      }
   }

   nir_progress(progress, nir_shader_get_entrypoint(vs),
                nir_metadata_control_flow);
   ralloc_free(s);
   return progress;
}
