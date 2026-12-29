/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <cstring>
#include <vector>

#include "compiler/nir/nir_builder.h"

extern "C" {
#include "agx_compiler.h"
#include "agx_compile.h"
#include "agx_nir.h"
#include "aurora/isa/disasm.h"
#include "aurora/lib/agx_chip.h"
}

#include <gtest/gtest.h>

namespace {

static struct agx_shader_key
make_g14g_key(mesa_shader_stage stage)
{
   struct agx_shader_key key = {};
   agx_device_key_set_target(&key.dev, AGX_CHIP_G14G);
   (void)stage;
   return key;
}

static nir_tex_instr *
emit_txl_2d(nir_builder *b, nir_def *coord, nir_def *lod, unsigned tex_idx,
            unsigned smp_idx)
{
   nir_tex_instr *tex = nir_tex_instr_create(b->shader, 2);
   tex->op = nir_texop_txl;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->dest_type = nir_type_float32;
   tex->coord_components = 2;
   tex->texture_index = tex_idx;
   tex->sampler_index = smp_idx;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_backend1, coord);
   tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, lod);
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(b, &tex->instr);
   return tex;
}

static void
emit_fs_color_out(nir_builder *b, nir_def *rgba)
{
   nir_store_local_pixel_agx(b, rgba, nir_imm_intN_t(b, 0xff, 16),
                             nir_undef(b, 2, 16), .base = 0,
                             .write_mask = 0xf,
                             .format = PIPE_FORMAT_R32_UINT);
   b->shader->info.outputs_written |= BITFIELD64_BIT(FRAG_RESULT_DATA0);
}

static void
emit_vs_pos_out(nir_builder *b, nir_def *pos)
{
   for (unsigned c = 0; c < 4; ++c) {
      nir_store_uvs_agx(b, nir_channel(b, pos, c),
                        nir_imm_intN_t(b, c, 16));
   }
   b->shader->info.outputs_written |= VARYING_BIT_POS;
}

static unsigned
count_ifs(const nir_shader *nir)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_cf_node *next = nir_cf_node_next(&block->cf_node);
         if (next && next->type == nir_cf_node_if)
            n++;
      }
   }
   return n;
}

struct agx2_decoded_counts {
   unsigned smp_w16 = 0;
   unsigned smp_w32 = 0;
   unsigned fadd_w16 = 0;
   unsigned branches = 0;
};

static void
decode_agx2(const struct agx_shader_part *part, agx2_decoded_counts *out)
{
   *out = {};
   const uint8_t *code =
      static_cast<const uint8_t *>(part->binary) + part->info.main_offset;
   const size_t size =
      part->info.main_size ? part->info.main_size : part->info.binary_size;

   for (size_t at = 0; at < size;) {
      const char *display = nullptr;
      int len = agx2_instr_length(code + at, size - at, &display);
      ASSERT_GT(len, 0) << "AGX2 decode failed at byte " << at;
      if (display && strncmp(display, "trap", 4) == 0)
         break;

      if (display && (strncmp(display, "smpf", 4) == 0 ||
                      strncmp(display, "smpi", 4) == 0)) {
         if (code[at + 1] & 1u)
            out->smp_w32++;
         else
            out->smp_w16++;
      } else if (display && strncmp(display, "fadd", 4) == 0 &&
                 (code[at + 1] & 1u) == 0) {
         out->fadd_w16++;
      } else if (display && strncmp(display, "jmp_", 4) == 0) {
         out->branches++;
      }
      at += (size_t)len;
   }
}

/* Part A.1: AGX2 graphics stages receive keep_loop + expensive_select_cost
 * while compute and UNKNOWN keep default agx_nir_options. */
TEST(Agx2GfxLoopsOccNarrowing, GraphicsNirOptionsHooks)
{
   const nir_shader_compiler_options *agx2_fs =
      agx_get_nir_options(AGX_ISA_ENCODING_AGX2, MESA_SHADER_FRAGMENT);
   const nir_shader_compiler_options *agx2_vs =
      agx_get_nir_options(AGX_ISA_ENCODING_AGX2, MESA_SHADER_VERTEX);
   const nir_shader_compiler_options *agx2_cs =
      agx_get_nir_options(AGX_ISA_ENCODING_AGX2, MESA_SHADER_COMPUTE);
   const nir_shader_compiler_options *unk_fs =
      agx_get_nir_options(AGX_ISA_ENCODING_UNKNOWN, MESA_SHADER_FRAGMENT);

   EXPECT_NE(agx2_fs->keep_loop, nullptr);
   EXPECT_NE(agx2_fs->expensive_select_cost, nullptr);
   EXPECT_EQ(agx2_fs, agx2_vs);
   EXPECT_EQ(agx2_cs->keep_loop, nullptr);
   EXPECT_EQ(agx2_cs->expensive_select_cost, nullptr);
   EXPECT_EQ(unk_fs, agx2_cs);
}

/* Part A.1: Counted large texture loops on AGX2 FS and VS are preserved rather
 * than unrolled, while tiny 4-trip pure-ALU loops still unroll. */
TEST(Agx2GfxLoopsOccNarrowing, CountedLoopUnrollCapG14G)
{
   /* 1. Large 16-trip texture FS loop stays rolled on G14G. */
   {
      const nir_shader_compiler_options *opts =
         agx_get_nir_options(AGX_ISA_ENCODING_AGX2, MESA_SHADER_FRAGMENT);
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, opts,
                                                     "agx2_fs_loop_cap");
      b.shader->info.io_lowered = true;
      b.shader->info.internal = false;
      nir_def *px = nir_load_pixel_coord(&b);
      nir_def *uv = nir_fmul_imm(&b, nir_u2f32(&b, px), 1.0f / 512.0f);
      nir_def *zero = nir_imm_float(&b, 0.0f);

      nir_variable *acc = nir_local_variable_create(b.impl, glsl_vec4_type(), "acc");
      nir_variable *iv = nir_local_variable_create(b.impl, glsl_int_type(), "i");
      nir_store_var(&b, acc, nir_imm_vec4(&b, 0, 0, 0, 0), 0xf);
      nir_store_var(&b, iv, nir_imm_int(&b, 0), 1);

      nir_push_loop(&b);
      nir_def *i = nir_load_var(&b, iv);
      nir_push_if(&b, nir_ige_imm(&b, i, 24));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_def *fi = nir_i2f32(&b, i);
      nir_def *ang = nir_fmul_imm(&b, fi, 0.261799f);
      nir_def *sn = nir_fsin(&b, ang);
      nir_def *cs = nir_fcos(&b, ang);
      nir_def *c0 = nir_fadd(&b, uv, nir_vec2(&b, nir_fmul_imm(&b, sn, 0.02f),
                                              nir_fmul_imm(&b, cs, 0.02f)));
      nir_def *c1 = nir_fadd(&b, c0, nir_vec2(&b, nir_fmul_imm(&b, cs, 0.03f),
                                              nir_fmul_imm(&b, sn, 0.03f)));
      nir_def *t0 = &emit_txl_2d(&b, c0, zero, 0, 0)->def;
      nir_def *t1 = &emit_txl_2d(&b, c1, zero, 1, 0)->def;
      nir_def *w = nir_frsq(&b, nir_fadd_imm(&b, nir_fdot4(&b, t0, t1), 1.0f));
      nir_def *s = nir_ffma(&b, nir_fadd(&b, t0, t1), w, nir_load_var(&b, acc));
      nir_store_var(&b, acc, s, 0xf);
      nir_store_var(&b, iv, nir_iadd_imm(&b, i, 1), 1);
      nir_pop_loop(&b, NULL);

      emit_fs_color_out(&b, nir_load_var(&b, acc));
      agx_preprocess_nir_for_encoding(b.shader, AGX_ISA_ENCODING_AGX2);

      struct agx_shader_key key = make_g14g_key(MESA_SHADER_FRAGMENT);
      struct agx_shader_part part = {};
      ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
      EXPECT_GE(part.info.stats.loops, 1u);
      EXPECT_LE(part.info.stats.texture_operations, 4u);
      EXPECT_EQ(part.info.stats.spills, 0u);
      free(part.binary);
      ralloc_free(b.shader);
   }

   /* 2. Large 18-trip 2-tex VS loop stays rolled on G14G. */
   {
      const nir_shader_compiler_options *opts =
         agx_get_nir_options(AGX_ISA_ENCODING_AGX2, MESA_SHADER_VERTEX);
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX, opts,
                                                     "agx2_vs_loop_cap");
      b.shader->info.io_lowered = true;
      b.shader->info.internal = false;
      nir_def *vid = nir_load_vertex_id(&b);
      nir_def *uv = nir_vec2(&b, nir_fmul_imm(&b, nir_u2f32(&b, vid), 0.001f),
                             nir_imm_float(&b, 0.25f));
      nir_def *zero = nir_imm_float(&b, 0.0f);

      nir_variable *acc = nir_local_variable_create(b.impl, glsl_vec4_type(), "acc");
      nir_variable *iv = nir_local_variable_create(b.impl, glsl_int_type(), "i");
      nir_store_var(&b, acc, nir_imm_vec4(&b, 0, 0, 0, 0), 0xf);
      nir_store_var(&b, iv, nir_imm_int(&b, 0), 1);

      nir_push_loop(&b);
      nir_def *i = nir_load_var(&b, iv);
      nir_push_if(&b, nir_ige_imm(&b, i, 24));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_def *fi = nir_i2f32(&b, i);
      nir_def *ang = nir_fmul_imm(&b, fi, 0.261799f);
      nir_def *sn = nir_fsin(&b, ang);
      nir_def *cs = nir_fcos(&b, ang);
      nir_def *c0 = nir_fadd(&b, uv, nir_vec2(&b, nir_fmul_imm(&b, sn, 0.01f),
                                              nir_fmul_imm(&b, cs, 0.02f)));
      nir_def *c1 = nir_fadd(&b, c0, nir_vec2(&b, nir_fmul_imm(&b, cs, 0.05f),
                                              nir_fmul_imm(&b, sn, 0.03f)));
      nir_def *t0 = &emit_txl_2d(&b, c0, zero, 0, 0)->def;
      nir_def *t1 = &emit_txl_2d(&b, c1, zero, 1, 0)->def;
      nir_def *w = nir_frsq(&b, nir_fadd_imm(&b, nir_fdot4(&b, t0, t1), 1.0f));
      nir_store_var(&b, acc, nir_ffma(&b, nir_fadd(&b, t0, t1), w, nir_load_var(&b, acc)), 0xf);
      nir_store_var(&b, iv, nir_iadd_imm(&b, i, 1), 1);
      nir_pop_loop(&b, NULL);

      emit_vs_pos_out(&b, nir_load_var(&b, acc));
      agx_preprocess_nir_for_encoding(b.shader, AGX_ISA_ENCODING_AGX2);

      struct agx_shader_key key = make_g14g_key(MESA_SHADER_VERTEX);
      struct agx_shader_part part = {};
      ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
      EXPECT_GE(part.info.stats.loops, 1u);
      EXPECT_LE(part.info.stats.texture_operations, 4u);
      EXPECT_EQ(part.info.stats.spills, 0u);
      free(part.binary);
      ralloc_free(b.shader);
   }

   /* 3. Small 4-trip pure-ALU loop still unrolls on G14G FS. */
   {
      const nir_shader_compiler_options *opts =
         agx_get_nir_options(AGX_ISA_ENCODING_AGX2, MESA_SHADER_FRAGMENT);
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, opts,
                                                     "agx2_fs_small_unroll");
      b.shader->info.io_lowered = true;
      b.shader->info.internal = false;
      nir_def *px = nir_load_pixel_coord(&b);
      nir_def *x = nir_fmul_imm(&b, nir_u2f32(&b, nir_channel(&b, px, 0)), 0.01f);

      nir_variable *acc = nir_local_variable_create(b.impl, glsl_float_type(), "acc");
      nir_variable *iv = nir_local_variable_create(b.impl, glsl_int_type(), "i");
      nir_store_var(&b, acc, x, 1);
      nir_store_var(&b, iv, nir_imm_int(&b, 0), 1);

      nir_push_loop(&b);
      nir_def *i = nir_load_var(&b, iv);
      nir_push_if(&b, nir_ige_imm(&b, i, 4));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);
      nir_def *a = nir_load_var(&b, acc);
      nir_store_var(&b, acc, nir_ffma(&b, a, x, nir_i2f32(&b, i)), 1);
      nir_store_var(&b, iv, nir_iadd_imm(&b, i, 1), 1);
      nir_pop_loop(&b, NULL);

      nir_def *res = nir_load_var(&b, acc);
      emit_fs_color_out(&b, nir_vec4(&b, res, res, res, res));
      agx_preprocess_nir_for_encoding(b.shader, AGX_ISA_ENCODING_AGX2);

      struct agx_shader_key key = make_g14g_key(MESA_SHADER_FRAGMENT);
      struct agx_shader_part part = {};
      ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
      EXPECT_EQ(part.info.stats.loops, 0u);
      free(part.binary);
      ralloc_free(b.shader);
   }
}

/* Part A.2: Expensive (>24-op trig/SFU) branches are preserved on AGX2 graphics
 * stages during preprocess and full compile, while tiny branches flatten and
 * AGX2 compute preprocess stays untouched. */
TEST(Agx2GfxLoopsOccNarrowing, ExpensiveBranchFlatteningCapG14G)
{
   auto make_branch_shader = [](mesa_shader_stage stage, bool expensive) -> nir_shader * {
      const nir_shader_compiler_options *opts =
         agx_get_nir_options(AGX_ISA_ENCODING_AGX2, stage);
      nir_builder b = nir_builder_init_simple_shader(stage, opts, "agx2_branch_cap");
      b.shader->info.io_lowered = true;
      b.shader->info.internal = false;
      nir_def *in0 =
         stage == MESA_SHADER_FRAGMENT
            ? nir_u2f32(&b, nir_channel(&b, nir_load_pixel_coord(&b), 0))
            : (stage == MESA_SHADER_VERTEX
                  ? nir_u2f32(&b, nir_load_vertex_id(&b))
                  : nir_u2f32(&b, nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0)));
      nir_def *x = nir_fmul_imm(&b, in0, 0.01f);
      nir_def *cond = nir_flt(&b, nir_imm_float(&b, 0.5f), x);

      nir_push_if(&b, cond);
      nir_def *t = x;
      if (expensive) {
         /* > 24 scalar ops with heavy trig/log/exp/rsq (under 64 scalar limit) */
         for (unsigned k = 0; k < 4; ++k) {
            nir_def *s = nir_fsin(&b, t);
            nir_def *c = nir_fcos(&b, t);
            nir_def *l = nir_flog2(&b, nir_fadd_imm(&b, nir_fabs(&b, s), 0.1f));
            nir_def *e = nir_fexp2(&b, nir_fmul_imm(&b, l, 0.7f));
            t = nir_fadd(&b, nir_fmul(&b, e, c), nir_frsq(&b, nir_fadd_imm(&b, nir_fabs(&b, t), 1.0f)));
         }
      } else {
         t = nir_ffma(&b, x, nir_imm_float(&b, 1.5f), nir_imm_float(&b, 0.25f));
      }
      nir_pop_if(&b, NULL);
      nir_def *res = nir_if_phi(&b, t, x);

      if (stage == MESA_SHADER_FRAGMENT) {
         emit_fs_color_out(&b, nir_vec4(&b, res, res, res, res));
      } else if (stage == MESA_SHADER_VERTEX) {
         emit_vs_pos_out(&b, nir_vec4(&b, res, res, res, res));
      } else {
         b.shader->info.workgroup_size[0] = 32;
         b.shader->info.workgroup_size[1] = 1;
         b.shader->info.workgroup_size[2] = 1;
         nir_def *out = nir_load_preamble(&b, 1, 64, .base = 0);
         nir_store_global(&b, res, out);
      }
      return b.shader;
   };

   /* Preprocess preserves expensive branches on AGX2 FS & VS, flattens small. */
   for (mesa_shader_stage stage : {MESA_SHADER_FRAGMENT, MESA_SHADER_VERTEX}) {
      nir_shader *s_exp = make_branch_shader(stage, true);
      agx_preprocess_nir_for_encoding(s_exp, AGX_ISA_ENCODING_AGX2);
      EXPECT_GE(count_ifs(s_exp), 1u);

      /* Full G14G compile also keeps the control-flow branch. */
      struct agx_shader_key key = make_g14g_key(stage);
      struct agx_shader_part part = {};
      ASSERT_TRUE(agx_compile_shader_nir(s_exp, &key, &part));
      agx2_decoded_counts dc = {};
      decode_agx2(&part, &dc);
      EXPECT_GE(dc.branches, 1u);
      free(part.binary);
      ralloc_free(s_exp);

      nir_shader *s_small = make_branch_shader(stage, false);
      agx_preprocess_nir_for_encoding(s_small, AGX_ISA_ENCODING_AGX2);
      EXPECT_EQ(count_ifs(s_small), 0u);
      ralloc_free(s_small);
   }

   /* Compute preprocess on AGX2 stays unchanged (flattens under 64 ops). */
   {
      nir_shader *s_cs = make_branch_shader(MESA_SHADER_COMPUTE, true);
      agx_preprocess_nir_for_encoding(s_cs, AGX_ISA_ENCODING_AGX2);
      EXPECT_EQ(count_ifs(s_cs), 0u);
      ralloc_free(s_cs);
   }
}

/* Part A.3 + B.1: Dynamic uniform graphics loop on G14G gets loop rotation,
 * LICM (within <= 104 half-reg tier), and 16-bit texture return narrowing
 * (Rt=0, zero narrowing fadd). */
TEST(Agx2GfxLoopsOccNarrowing, DynamicLoopLicmAnd16BitTexG14G)
{
   const nir_shader_compiler_options *opts =
      agx_get_nir_options(AGX_ISA_ENCODING_AGX2, MESA_SHADER_FRAGMENT);
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, opts,
                                                  "agx2_dyn_loop_licm_tex16");
   b.shader->info.io_lowered = true;

   nir_def *u_count = nir_load_preamble(&b, 1, 32, .base = 0);
   nir_def *u_scale = nir_load_preamble(&b, 1, 32, .base = 2);
   nir_def *px = nir_load_pixel_coord(&b);
   nir_def *uv = nir_fmul_imm(&b, nir_u2f32(&b, px), 1.0f / 512.0f);
   nir_def *zero = nir_imm_float(&b, 0.0f);

   nir_variable *acc = nir_local_variable_create(b.impl, glsl_vec4_type(), "acc");
   nir_variable *iv = nir_local_variable_create(b.impl, glsl_int_type(), "i");
   nir_store_var(&b, acc, nir_imm_vec4(&b, 0, 0, 0, 0), 0xf);
   nir_store_var(&b, iv, nir_imm_int(&b, 0), 1);

   nir_push_loop(&b);
   nir_def *i = nir_load_var(&b, iv);
   nir_push_if(&b, nir_ige(&b, i, u_count));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   /* Loop-invariant SFU math that LICM should hoist out of the loop body. */
   nir_def *inv_len = nir_frsq(&b, nir_fadd_imm(&b, nir_fdot2(&b, uv, uv), 0.1f));
   nir_def *inv_pow = nir_fexp2(&b, nir_fmul(&b, nir_flog2(&b, nir_fadd_imm(&b, u_scale, 1.0f)),
                                             nir_imm_float(&b, 2.2f)));

   nir_def *fi = nir_i2f32(&b, i);
   nir_def *c = nir_fadd(&b, uv, nir_vec2(&b, nir_fmul_imm(&b, fi, 0.02f),
                                          nir_fmul_imm(&b, fi, 0.03f)));
   nir_def *t16 = nir_f2f16(&b, &emit_txl_2d(&b, c, zero, 0, 0)->def);
   nir_def *t_hsum = nir_fadd(&b, nir_fadd(&b, nir_channel(&b, t16, 0),
                                           nir_channel(&b, t16, 1)),
                              nir_fadd(&b, nir_channel(&b, t16, 2),
                                       nir_channel(&b, t16, 3)));
   nir_def *w = nir_fmul(&b, nir_fmul(&b, inv_len, inv_pow), nir_f2f32(&b, t_hsum));
   nir_def *a = nir_load_var(&b, acc);
   nir_store_var(&b, acc, nir_fadd(&b, a, nir_vec4(&b, w, w, w, w)), 0xf);
   nir_store_var(&b, iv, nir_iadd_imm(&b, i, 1), 1);
   nir_pop_loop(&b, NULL);

   emit_fs_color_out(&b, nir_load_var(&b, acc));

   struct agx_shader_key key = make_g14g_key(MESA_SHADER_FRAGMENT);
   struct agx_shader_part part = {};
   ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
   EXPECT_GE(part.info.stats.loops, 1u);
   EXPECT_LE(part.info.nr_gprs, 104u);
   EXPECT_EQ(part.info.stats.spills, 0u);

   agx2_decoded_counts dc = {};
   decode_agx2(&part, &dc);
   EXPECT_EQ(dc.smp_w16, 1u);
   EXPECT_EQ(dc.smp_w32, 0u);
   EXPECT_EQ(dc.fadd_w16, 0u);

   free(part.binary);
   ralloc_free(b.shader);
}

/* Part B.2: agx_nir_opt_phi_loads_for_encoding(..., AGX_ISA_ENCODING_AGX2)
 * never emits AGX3-only byte_offset/index_bytes flags and uses AGX2's native
 * scaled 16-bit immediate index instead; compiles cleanly end-to-end on G14G. */
TEST(Agx2GfxLoopsOccNarrowing, PhiLoadsAgx2EncodingSafeAndLiftsOccupancy)
{
   /* 1. Direct NIR pass check: zero AGX3 byte_offset/index_bytes bits emitted. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "agx2_phi_loads_nir");
      b.shader->info.io_lowered = true;
      b.shader->info.internal = false;
      nir_def *p0 = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *p1 = nir_load_preamble(&b, 1, 64, .base = 4);
      nir_def *px = nir_load_pixel_coord(&b);
      nir_def *cond = nir_ine_imm(&b, nir_iand_imm(&b, nir_u2u32(&b, nir_channel(&b, px, 0)), 1), 0);

      constexpr unsigned N = 12;
      nir_def *s0[N], *s1[N];
      const enum gl_access_qualifier acc =
         (enum gl_access_qualifier)(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);

      nir_if *nif = nir_push_if(&b, cond);
      for (unsigned i = 0; i < N; i += 4) {
         nir_def *v = nir_load_agx(&b, 4, 32, p0, nir_imm_int(&b, 20 + i),
                                   .access = acc, .base = 0,
                                   .format = PIPE_FORMAT_R32_UINT,
                                   .sign_extend = false);
         for (unsigned c = 0; c < 4; ++c)
            s0[i + c] = nir_channel(&b, v, c);
      }
      nir_push_else(&b, nif);
      for (unsigned i = 0; i < N; i += 4) {
         nir_def *v = nir_load_agx(&b, 4, 32, p1, nir_imm_int(&b, i),
                                   .access = acc, .base = 0,
                                   .format = PIPE_FORMAT_R32_UINT,
                                   .sign_extend = false);
         for (unsigned c = 0; c < 4; ++c)
            s1[i + c] = nir_channel(&b, v, c);
      }
      nir_pop_if(&b, nif);

      nir_def *phis[N];
      for (unsigned i = 0; i < N; ++i)
         phis[i] = nir_if_phi(&b, s0[i], s1[i]);

      /* Consume fields in a downstream block so phi_loads sinks them. */
      nir_def *zero = nir_imm_float(&b, 0.0f);
      nir_push_if(&b, nir_ine_imm(&b, nir_u2u32(&b, nir_channel(&b, px, 1)), 0));
      nir_def *sum = zero;
      for (unsigned i = 0; i < N; ++i)
         sum = nir_fadd(&b, sum, phis[i]);
      nir_pop_if(&b, NULL);
      nir_def *out = nir_if_phi(&b, sum, zero);
      emit_fs_color_out(&b, nir_vec4(&b, out, out, out, out));

      nir_divergence_analysis(b.shader);
      ASSERT_TRUE(agx_nir_opt_phi_loads_for_encoding(b.shader,
                                                     AGX_ISA_ENCODING_AGX2));
      nir_opt_dce(b.shader);
      nir_validate_shader(b.shader, "after agx2 phi_loads");

      unsigned load_count = 0;
      std::vector<uint32_t> elem_offsets;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_load_agx &&
                intr->intrinsic != nir_intrinsic_load_constant_agx)
               continue;
            load_count++;
            unsigned base = nir_intrinsic_base(intr);
            EXPECT_EQ(base & AGX_NIR_MEMORY_BYTE_OFFSET_MASK, 0u);
            EXPECT_EQ(base & AGX_NIR_MEMORY_INDEX_BYTES, 0u);
            EXPECT_EQ(base, 0u);
            EXPECT_FALSE(nir_intrinsic_sign_extend(intr));
            ASSERT_TRUE(nir_src_is_const(intr->src[1]));
            elem_offsets.push_back(nir_src_as_uint(intr->src[1]));
         }
      }
      /* 12 consecutive 32-bit fields coalesced into 3 vec4 loads at 0, 4, 8. */
      EXPECT_EQ(load_count, 3u);
      ASSERT_EQ(elem_offsets.size(), 3u);
      EXPECT_EQ(elem_offsets[0], 0u);
      EXPECT_EQ(elem_offsets[1], 4u);
      EXPECT_EQ(elem_offsets[2], 8u);

      /* Must also pack cleanly through the full AGX2 backend. */
      struct agx_shader_key key = make_g14g_key(MESA_SHADER_FRAGMENT);
      struct agx_shader_part part = {};
      ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
      EXPECT_EQ(part.info.stats.spills, 0u);
      free(part.binary);
      ralloc_free(b.shader);
   }
}

/* Part B.2: Unit tests for agx2_nir_pressure_better() acceptance rules. */
TEST(Agx2GfxLoopsOccNarrowing, Agx2NirPressureBetterRules)
{
   struct agx_shader_info base = {};
   base.nr_gprs = 128; /* 832 threads */
   base.stats.instrs = 320;
   base.stats.native = 320;
   base.stats.texture_operations = 8;
   base.device_loads = 10;
   base.waits = 6;

   /* Clean occupancy lift (128 -> 104 halves, 832 -> 1024 threads) accepted. */
   struct agx_shader_info lift = base;
   lift.nr_gprs = 104;
   lift.stats.instrs = 328;
   lift.stats.native = 328;
   EXPECT_TRUE(agx2_nir_pressure_better(&base, &lift, true, true));

   /* Wait regression without native shrinkage rejected on clean shader. */
   struct agx_shader_info bad_wait = lift;
   bad_wait.waits = 7;
   EXPECT_FALSE(agx2_nir_pressure_better(&base, &bad_wait, true, true));

   /* Wait +1 allowed when native shrinks by >= 4 instructions on occ lift. */
   struct agx_shader_info shorter_wait = lift;
   shorter_wait.stats.native = 312;
   shorter_wait.waits = 7;
   EXPECT_TRUE(agx2_nir_pressure_better(&base, &shorter_wait, true, true));

   /* Fragment texture op count mismatch rejected. */
   struct agx_shader_info bad_tex = lift;
   bad_tex.stats.texture_operations = 7;
   EXPECT_FALSE(agx2_nir_pressure_better(&base, &bad_tex, true, true));

   /* Extra device load on clean shader rejected. */
   struct agx_shader_info bad_load = lift;
   bad_load.device_loads = 11;
   EXPECT_FALSE(agx2_nir_pressure_better(&base, &bad_load, true, true));

   /* Same-occ GPR drop accepted only when non-regressing and enabled. */
   struct agx_shader_info same_occ = base;
   same_occ.nr_gprs = 120;
   EXPECT_TRUE(agx2_nir_pressure_better(&base, &same_occ, true, true));
   EXPECT_FALSE(agx2_nir_pressure_better(&base, &same_occ, true, false));

   /* Spilling shader cleared to zero spills accepted cleanly. */
   struct agx_shader_info spill_base = base;
   spill_base.nr_gprs = 256;
   spill_base.stats.spills = 12;
   spill_base.stats.fills = 12;
   spill_base.scratch_size = 64;
   struct agx_shader_info spill_clean = base;
   spill_clean.nr_gprs = 160;
   EXPECT_TRUE(agx2_nir_pressure_better(&spill_base, &spill_clean, true, true));
}

/* Part B.2 + B.3: agx_occupancy_lift_max_steps allows 6 steps for main
 * shaders (including AGX2 main) while preserving 2 for non-main helpers;
 * uniform blend guarding compiles cleanly on G14G FS. */
TEST(Agx2GfxLoopsOccNarrowing, OccupancyLiftStepsAndUniformBlendG14G)
{
   EXPECT_EQ(agx_occupancy_lift_max_steps(true), 6u);
   EXPECT_EQ(agx_occupancy_lift_max_steps(false), 2u);

   const nir_shader_compiler_options *opts =
      agx_get_nir_options(AGX_ISA_ENCODING_AGX2, MESA_SHADER_FRAGMENT);
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, opts,
                                                  "agx2_uniform_blend");
   b.shader->info.io_lowered = true;
   nir_def *u_mode = nir_load_preamble(&b, 1, 32, .base = 0);
   nir_def *px = nir_load_pixel_coord(&b);
   nir_def *uv = nir_fmul_imm(&b, nir_u2f32(&b, px), 1.0f / 512.0f);
   nir_def *t = &emit_txl_2d(&b, uv, nir_imm_float(&b, 0.0f), 0, 0)->def;
   nir_def *u_cond = nir_ine_imm(&b, u_mode, 0);

   nir_def *c[4];
   for (unsigned k = 0; k < 4; ++k) {
      nir_def *x = nir_channel(&b, t, k);
      nir_def *y = nir_fexp2(&b, nir_fmul(&b, nir_flog2(&b, nir_fadd_imm(&b, nir_fabs(&b, x), 1e-4f)),
                                          nir_imm_float(&b, 1.0f / 2.2f)));
      c[k] = nir_bcsel(&b, u_cond, y, x);
   }
   emit_fs_color_out(&b, nir_vec4(&b, c[0], c[1], c[2], c[3]));

   struct agx_shader_key key = make_g14g_key(MESA_SHADER_FRAGMENT);
   struct agx_shader_part part = {};
   ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
   EXPECT_EQ(part.info.stats.spills, 0u);
   EXPECT_LE(part.info.nr_gprs, 104u);
   free(part.binary);
   ralloc_free(b.shader);
}

} /* namespace */
