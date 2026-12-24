/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* hk_nir_share_exclusive_varyings(): the pixel has to get the same bits as
 * before for every value of the conditions, and inputs that the fragment
 * shader needs together, or that something else ties down, have to stay. */

#include "hk_nir_share_varyings.h"

#include "nir.h"
#include "nir_builder.h"

#include <stdio.h>
#include <stdlib.h>

#define CHECK(cond)                                                            \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "FAIL %s:%d: %s\n", __func__, __LINE__, #cond);       \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

#define NUM_VARYINGS 8
#define NUM_WORDS    8

static const nir_shader_compiler_options options = {0};

struct pair {
   nir_builder vs, fs;
   nir_def *bary;
};

static nir_io_semantics
varying(unsigned i)
{
   return (nir_io_semantics){.location = VARYING_SLOT_VAR0 + i / 4,
                             .num_slots = 1};
}

static struct pair
begin(void)
{
   struct pair p;
   p.vs = nir_builder_init_simple_shader(MESA_SHADER_VERTEX, &options, "vs");
   p.fs = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &options, "fs");
   p.vs.shader->info.io_lowered = p.fs.shader->info.io_lowered = true;
   p.vs.shader->info.next_stage = MESA_SHADER_FRAGMENT;
   p.fs.shader->info.prev_stage = MESA_SHADER_VERTEX;
   p.bary =
      nir_load_barycentric_pixel(&p.fs, 32, .interp_mode = INTERP_MODE_SMOOTH);

   /* Component i of the varyings is component i of the attributes. */
   for (unsigned v = 0; v < NUM_VARYINGS; v += 4) {
      nir_def *attrib = nir_load_input(
         &p.vs, 4, 32, nir_imm_int(&p.vs, 0),
         .io_semantics = {.location = VERT_ATTRIB_GENERIC0 + v / 4,
                          .num_slots = 1},
         .dest_type = nir_type_float32);
      nir_store_output(&p.vs, attrib, nir_imm_int(&p.vs, 0),
                       .io_semantics = varying(v), .write_mask = 0xf,
                       .src_type = nir_type_float32);
   }
   return p;
}

static void
end(struct pair *p)
{
   ralloc_free(p->vs.shader);
   ralloc_free(p->fs.shader);
}

static nir_def *
input_bary(struct pair *p, unsigned i, nir_def *bary)
{
   return nir_load_interpolated_input(
      &p->fs, 1, 32, bary, nir_imm_int(&p->fs, 0), .component = i % 4,
      .io_semantics = varying(i), .dest_type = nir_type_float32);
}

static nir_def *
input(struct pair *p, unsigned i)
{
   return input_bary(p, i, p->bary);
}

/* align_offset says to evaluate() which word a load reads. */
static nir_def *
load_word(nir_builder *b, nir_def *base, unsigned word)
{
   return nir_load_global_constant(
      b, 1, 32, nir_iadd_imm(b, base, word * 4), .align_mul = 64,
      .align_offset = word * 4,
      .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
}

static nir_def *
ubo_word_access(nir_builder *b, unsigned word, unsigned access)
{
   nir_def *desc = nir_load_global_constant(
      b, 4, 32, nir_load_descriptor_set_agx(b, .desc_set = 0), .align_mul = 16,
      .access = ACCESS_CAN_SPECULATE | access);
   return load_word(b, nir_pack_64_2x32(b, nir_trim_vector(b, desc, 2)), word);
}

static nir_def *
ubo_word(nir_builder *b, unsigned word)
{
   return ubo_word_access(
      b, word, ACCESS_BUFFER_DESCRIPTOR_AGX | ACCESS_BUFFER_BINDING_AGX);
}

/* A condition on a word of the uniform buffer: true if the word is 1.0 */
static nir_def *
cond(struct pair *p, unsigned word)
{
   return nir_fge_imm(&p->fs, ubo_word(&p->fs, word), 1.0);
}

static void
output(struct pair *p, nir_def *value)
{
   nir_store_output(
      &p->fs, nir_vec4(&p->fs, value, value, value, value),
      nir_imm_int(&p->fs, 0),
      .io_semantics = {.location = FRAG_RESULT_DATA0, .num_slots = 1},
      .write_mask = 0xf, .src_type = nir_type_float32);
}

static void
optimize(nir_shader *nir, void *data)
{
   bool progress;
   do {
      progress = false;
      NIR_PASS(progress, nir, nir_opt_copy_prop);
      NIR_PASS(progress, nir, nir_opt_dce);
      NIR_PASS(progress, nir, nir_opt_cse);
      NIR_PASS(progress, nir, nir_opt_algebraic);
      NIR_PASS(progress, nir, nir_opt_constant_folding);
   } while (progress);
}

static void
link_pair(struct pair *p)
{
   nir_shader *stages[] = {p->vs.shader, p->fs.shader};
   nir_opt_varyings_bulk(stages, ARRAY_SIZE(stages), true, UINT32_MAX,
                         UINT32_MAX, optimize, NULL, NULL);
   nir_validate_shader(p->vs.shader, "after linking");
   nir_validate_shader(p->fs.shader, "after linking");
}

static bool
share(struct pair *p, bool soft_fault)
{
   const bool progress =
      hk_nir_share_exclusive_varyings(p->vs.shader, p->fs.shader, soft_fault);
   nir_validate_shader(p->vs.shader, "after sharing");
   nir_validate_shader(p->fs.shader, "after sharing");
   return progress;
}

/* The components that the vertex shader writes for the fragment shader */
static unsigned
count_outputs(const struct pair *p)
{
   unsigned count = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(p->vs.shader)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_store_output)
            count += util_bitcount(nir_intrinsic_write_mask(intr));
      }
   }
   return count;
}

/* The components that the fragment shader interpolates */
static unsigned
count_inputs(const struct pair *p)
{
   unsigned count = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(p->fs.shader)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_load_interpolated_input)
            count += intr->def.num_components;
      }
   }
   return count;
}

struct values {
   float attribs[NUM_VARYINGS];
   float words[NUM_WORDS];
   nir_const_value varyings[32][4];
   uint32_t pixel;
};

static bool
evaluate_instr(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   struct values *v = data;
   nir_const_value c[NIR_MAX_VEC_COMPONENTS] = {0};

   if (intr->intrinsic == nir_intrinsic_load_input) {
      const unsigned first =
         (nir_intrinsic_io_semantics(intr).location - VERT_ATTRIB_GENERIC0) *
            4 +
         nir_intrinsic_component(intr);
      for (unsigned i = 0; i < intr->def.num_components; ++i)
         c[i].f32 = v->attribs[first + i];
   } else if (intr->intrinsic == nir_intrinsic_load_interpolated_input) {
      /* All vertices of the primitive have the same value. */
      const nir_const_value *slot =
         v->varyings[nir_intrinsic_io_semantics(intr).location -
                     VARYING_SLOT_VAR0];
      memcpy(c, slot + nir_intrinsic_component(intr),
             intr->def.num_components * sizeof(*c));
   } else if (intr->intrinsic == nir_intrinsic_load_global_constant &&
              intr->def.num_components == 1) {
      c[0].f32 = v->words[nir_intrinsic_align_offset(intr) / 4];
   } else {
      return false;
   }

   b->cursor = nir_before_instr(&intr->instr);
   nir_def_replace(&intr->def, nir_build_imm(b, intr->def.num_components,
                                             intr->def.bit_size, c));
   return true;
}

static void
evaluate_stage(const nir_shader *in, struct values *v)
{
   nir_shader *nir = nir_shader_clone(NULL, in);
   nir_shader_intrinsics_pass(nir, evaluate_instr, nir_metadata_none, v);
   optimize(nir, NULL);

   nir_foreach_block(block, nir_shader_get_entrypoint(nir)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_store_output)
            continue;
         CHECK(nir_src_is_const(intr->src[0]));

         const unsigned location = nir_intrinsic_io_semantics(intr).location;
         u_foreach_bit(c, nir_intrinsic_write_mask(intr)) {
            const nir_const_value value =
               nir_src_as_const_value(intr->src[0])[c];
            if (nir->info.stage == MESA_SHADER_VERTEX)
               v->varyings[location - VARYING_SLOT_VAR0]
                          [nir_intrinsic_component(intr) + c] = value;
            else
               v->pixel = value.u32;
         }
      }
   }
   ralloc_free(nir);
}

/* The bits of the pixel if word i of the buffer is 1.0 for bit i of mask */
static uint32_t
evaluate(const struct pair *p, unsigned mask)
{
   struct values v = {0};
   for (unsigned i = 0; i < NUM_VARYINGS; ++i)
      v.attribs[i] = 3.0f + 10.0f * i;
   for (unsigned i = 0; i < NUM_WORDS; ++i)
      v.words[i] = mask & BITFIELD_BIT(i) ? 1.0f : 0.0f;

   evaluate_stage(p->vs.shader, &v);
   evaluate_stage(p->fs.shader, &v);
   return v.pixel;
}

/* Link the pair, share, and check that the pixel stays the same. */
static bool
share_and_compare(struct pair *p, unsigned before, unsigned after)
{
   uint32_t pixels[BITFIELD_BIT(NUM_WORDS)];

   link_pair(p);
   CHECK(count_outputs(p) == before);
   for (unsigned mask = 0; mask < ARRAY_SIZE(pixels); ++mask)
      pixels[mask] = evaluate(p, mask);

   const bool progress = share(p, false);
   for (unsigned mask = 0; mask < ARRAY_SIZE(pixels); ++mask)
      CHECK(evaluate(p, mask) == pixels[mask]);

   /* No varying is interpolated twice. */
   link_pair(p);
   CHECK(count_outputs(p) == after);
   if (progress)
      CHECK(count_inputs(p) == after);
   for (unsigned mask = 0; mask < ARRAY_SIZE(pixels); ++mask)
      CHECK(evaluate(p, mask) == pixels[mask]);
   return progress;
}

/* Two fogs with a distance each. The mode of the fog says which of five
 * distances to take, and in one mode it is the maximum of two of them. */
static void
test_fog_modes(void)
{
   struct pair p = begin();
   nir_builder *b = &p.fs;

   nir_def *planar = cond(&p, 0), *square = cond(&p, 1), *round = cond(&p, 2);
   nir_def *max = nir_fmax(b, input(&p, 3), input(&p, 4));
   nir_def *a = nir_bcsel(b, square, input(&p, 2), input(&p, 1));
   nir_def *c = nir_bcsel(b, square, input(&p, 2),
                          nir_bcsel(b, round, input(&p, 1), input(&p, 0)));
   a = nir_bcsel(b, planar, max, a);
   c = nir_bcsel(b, planar, max, c);
   output(&p,
          nir_fadd(b, nir_fmul_imm(b, a, 0.5), nir_fmul(b, c, input(&p, 5))));

   CHECK(share_and_compare(&p, 6, 3));
   CHECK(p.vs.shader->info.vs.reads_fs_buffers);
   end(&p);
}

/* A condition that is itself a combination of words, as integers */
static void
test_combined_condition(void)
{
   struct pair p = begin();
   nir_builder *b = &p.fs;

   nir_def *both = nir_iand(b, cond(&p, 0), cond(&p, 1));
   output(&p, nir_bcsel(b, both, input(&p, 0),
                        nir_bcsel(b, nir_ine_imm(b, ubo_word(b, 2), 0),
                                  input(&p, 1), input(&p, 2))));

   CHECK(share_and_compare(&p, 3, 1));
   end(&p);
}

/* The root table holds the push constants. The driver writes it, so it needs no
 * barrier of the application. */
static void
test_push_constant(void)
{
   struct pair p = begin();
   nir_builder *b = &p.fs;

   nir_def *mode = load_word(b, nir_load_root_agx(b), 0);
   output(&p,
          nir_bcsel(b, nir_fge_imm(b, mode, 1.0), input(&p, 0), input(&p, 1)));

   CHECK(share_and_compare(&p, 2, 1));
   CHECK(!p.vs.shader->info.vs.reads_fs_buffers);
   end(&p);
}

/* More conditions than the pass follows. It must not mix up the rest. */
static void
test_many_conditions(void)
{
   struct pair p = begin();
   nir_builder *b = &p.fs;

   nir_def *value = input(&p, 7);
   for (int i = 6; i >= 0; --i)
      value = nir_bcsel(b, cond(&p, i), input(&p, i), value);
   output(&p, value);

   uint32_t pixels[BITFIELD_BIT(NUM_WORDS)];
   link_pair(&p);
   for (unsigned mask = 0; mask < ARRAY_SIZE(pixels); ++mask)
      pixels[mask] = evaluate(&p, mask);
   CHECK(count_outputs(&p) == 8);
   CHECK(share(&p, false));
   link_pair(&p);
   CHECK(count_outputs(&p) < 8);
   for (unsigned mask = 0; mask < ARRAY_SIZE(pixels); ++mask)
      CHECK(evaluate(&p, mask) == pixels[mask]);
   end(&p);
}

/* The condition that it does not follow is the only one that picks between two
 * of the inputs. */
static void
test_condition_too_many(void)
{
   struct pair p = begin();
   nir_builder *b = &p.fs;

   nir_def *value = nir_bcsel(b, cond(&p, 6), input(&p, 0), input(&p, 1));
   for (unsigned i = 0; i < 6; ++i)
      value = nir_fmul(b, value,
                       nir_bcsel(b, cond(&p, i), input(&p, 2), input(&p, 3)));
   output(&p, value);

   CHECK(!share_and_compare(&p, 4, 4));
   end(&p);
}

/* What the fragment shader does with inputs 0 and 1 */
enum use {
   USE_SELECT, /* cond ? in0 : in1: the one that can share */
   USE_BOTH,
   USE_BRANCH,
   USE_PHI,
   USE_DERIVATIVE,
   USE_VARYING_CONDITION,
   USE_FLOAT_MATH_CONDITION,
   USE_EITHER_WAY,
   USE_CENTROID,
   USE_FLAT_READ,
   USE_UNSURE_DESCRIPTOR,
   USE_READ_BELOW_BRANCH,
};

static void
build_use(struct pair *p, enum use use)
{
   nir_builder *b = &p->fs;
   nir_def *in0 = input(p, 0), *in1 = input(p, 1);
   nir_def *zero = nir_imm_float(b, 0.0);
   nir_def *c = NULL, *extra = NULL;

   if (use == USE_READ_BELOW_BRANCH) {
      /* The word may be out of bounds if in0 is negative. */
      nir_def *value;
      nir_push_if(b, nir_fge_imm(b, input(p, 2), 0.0));
      value = nir_bcsel(b, cond(p, 0), in0, in1);
      nir_pop_if(b, NULL);
      output(p, nir_if_phi(b, value, zero));
      return;
   }

   switch (use) {
   case USE_BOTH:
      extra = in0;
      break;
   case USE_BRANCH: {
      nir_push_if(b, nir_fge_imm(b, in0, 1.0));
      nir_def *one = nir_fsin(b, input(p, 2));
      nir_pop_if(b, NULL);
      extra = nir_if_phi(b, one, zero);
      break;
   }
   case USE_PHI: {
      nir_def *twice = nir_fadd(b, in0, in0);
      nir_push_if(b, nir_fge_imm(b, input(p, 2), 1.0));
      nir_pop_if(b, NULL);
      extra = nir_if_phi(b, twice, zero);
      break;
   }
   case USE_DERIVATIVE:
      extra = nir_ddx(b, in1);
      break;
   case USE_VARYING_CONDITION:
      c = nir_fge(b, input(p, 2), ubo_word(b, 0));
      break;
   case USE_FLOAT_MATH_CONDITION:
      /* The stages might fuse or reorder this in different ways. */
      c = nir_fge_imm(
         b, nir_ffma(b, ubo_word(b, 0), ubo_word(b, 1), ubo_word(b, 2)), 1.0);
      break;
   case USE_EITHER_WAY: {
      /* in0 if both or none of the conditions are true. The inputs are never
       * needed together, but no single condition tells them apart. */
      nir_def *c1 = cond(p, 1);
      output(p, nir_bcsel(b, cond(p, 0), nir_bcsel(b, c1, in0, in1),
                          nir_bcsel(b, c1, in1, in0)));
      return;
   }
   case USE_CENTROID:
      in1 = input_bary(p, 1,
                       nir_load_barycentric_centroid(
                          b, 32, .interp_mode = INTERP_MODE_SMOOTH));
      break;
   case USE_FLAT_READ:
      extra = nir_load_input_vertex(
         b, 1, 32, nir_imm_int(b, 0), nir_imm_int(b, 0), .component = 1,
         .io_semantics = varying(1), .dest_type = nir_type_float32);
      break;
   case USE_UNSURE_DESCRIPTOR:
      c = nir_fge_imm(b, ubo_word_access(b, 0, ACCESS_BUFFER_BINDING_AGX), 1.0);
      break;
   default:
      break;
   }

   nir_def *value = nir_bcsel(b, c ? c : cond(p, 0), in0, in1);
   output(p, extra ? nir_fadd(b, value, extra) : value);
}

static void
test_uses(void)
{
   for (enum use use = USE_SELECT; use <= USE_READ_BELOW_BRANCH; ++use) {
      struct pair p = begin();
      build_use(&p, use);
      optimize(p.fs.shader, NULL);
      const bool progress = share(&p, false);
      if (progress != (use == USE_SELECT)) {
         fprintf(stderr, "FAIL use %u: progress %u\n", use, progress);
         exit(1);
      }
      if (!progress)
         CHECK(!p.vs.shader->info.vs.reads_fs_buffers);
      end(&p);
   }

   /* A descriptor that may be bad does no harm where reads cannot fault. */
   struct pair p = begin();
   build_use(&p, USE_UNSURE_DESCRIPTOR);
   CHECK(share(&p, true));
   CHECK(p.vs.shader->info.vs.reads_fs_buffers);
   end(&p);
}

/* What keeps the outputs of the vertex shader in place */
static void
test_outputs(void)
{
   for (unsigned i = 0; i < 5; ++i) {
      struct pair p = begin();
      nir_builder *b = &p.vs;
      build_use(&p, USE_SELECT);

      nir_intrinsic_instr *store = NULL;
      nir_foreach_block(block, b->impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic ==
                   nir_intrinsic_store_output &&
                !store)
               store = nir_instr_as_intrinsic(instr);
         }
      }

      if (i == 1) {
         /* Transform feedback captures it. */
         nir_intrinsic_set_io_xfb(
            store, (nir_io_xfb){.out[1] = {.num_components = 1}});
      } else if (i == 2) {
         /* It is written twice. */
         nir_store_output(b, nir_imm_float(b, 1.0), nir_imm_int(b, 0),
                          .component = 1, .io_semantics = varying(1),
                          .write_mask = 0x1, .src_type = nir_type_float32);
      } else if (i == 3) {
         /* It is read back. */
         nir_load_output(b, 1, 32, nir_imm_int(b, 0), .component = 1,
                         .io_semantics = varying(1),
                         .dest_type = nir_type_float32);
      } else if (i == 4) {
         /* The stages treat denorms in different ways. */
         p.fs.shader->info.float_controls_execution_mode =
            FLOAT_CONTROLS_DENORM_PRESERVE_FP32;
      }

      CHECK(share(&p, false) == (i == 0));
      end(&p);
   }
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();

   test_fog_modes();
   test_combined_condition();
   test_push_constant();
   test_many_conditions();
   test_condition_too_many();
   test_uses();
   test_outputs();

   glsl_type_singleton_decref();
   puts("hk_share_varyings: ok");
   return 0;
}
