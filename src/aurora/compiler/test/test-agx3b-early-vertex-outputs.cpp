/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * End-to-end tests for pressure-aware early vertex output writeout and
 * unconditional-spine ST_VARY hoisting on 192-half AGX3B dynamic-caching GPUs.
 */

#include <gtest/gtest.h>
#include <stdlib.h>
#include <string.h>
#include <vector>

#include "compiler/nir/nir_builder.h"

extern "C" {
#include "agx3_vary_core.h"
#include "agx_compile.h"
#include "agx_nir.h"
}

namespace {

class Agx3bEarlyVertexOutputs : public ::testing::Test {
 protected:
   void SetUp() override { glsl_type_singleton_init_or_ref(); }
   void TearDown() override { glsl_type_singleton_decref(); }
};

static nir_shader *
build_high_varying_vs(unsigned nr_vec4s)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "high-varying-vs");
   b.shader->info.io_lowered = true;
   b.shader->info.outputs_written = VARYING_BIT_POS | VARYING_BIT_VAR(0);

   nir_def *buf0 = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *buf1 = nir_load_preamble(&b, 1, 64, .base = 4);
   nir_def *vid = nir_load_vertex_id(&b);
   nir_def *stride = nir_imul_imm(&b, vid, 256);

   /* Compute many independent per-vertex attributes; holding all of them live
    * until the end of the shader requires well over 72 half-registers. */
   for (unsigned v = 0; v < nr_vec4s; ++v) {
      nir_def *off = nir_u2u64(&b, nir_iadd_imm(&b, stride, v * 16));
      nir_def *a = nir_load_global(&b, 4, 32, nir_iadd(&b, buf0, off),
                                   .align_mul = 16);
      nir_def *c = nir_load_global(&b, 4, 32, nir_iadd(&b, buf1, off),
                                   .align_mul = 16);
      nir_def *res = nir_ffma(&b, a, c, nir_imm_float(&b, 0.25f * (v + 1)));
      for (unsigned ch = 0; ch < 4; ++ch) {
         nir_store_uvs_agx(&b, nir_channel(&b, res, ch),
                           nir_imm_intN_t(&b, v * 4 + ch, 16));
      }
   }

   return b.shader;
}

static nir_shader *
build_diamond_spine_vs(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "diamond-spine-vs");
   b.shader->info.io_lowered = true;
   b.shader->info.outputs_written = VARYING_BIT_POS | VARYING_BIT_VAR(0);

   nir_def *vbuf = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *mbuf = nir_load_preamble(&b, 1, 64, .base = 4);
   nir_def *limit = nir_load_preamble(&b, 1, 32, .base = 8);
   nir_def *vid = nir_load_vertex_id(&b);
   nir_def *iid = nir_load_instance_id(&b);

   /* Entry spine computes 24 varying components (48 halves) plus position. */
   nir_def *vbase = nir_u2u64(&b, nir_imul_imm(&b, vid, 128));
   nir_def *pos = nir_load_global(&b, 4, 32, nir_iadd(&b, vbuf, vbase),
                                  .align_mul = 16);
   std::vector<nir_def *> spine_vals;
   for (unsigned v = 0; v < 6; ++v) {
      nir_def *off = nir_u2u64(&b, nir_iadd_imm(&b, nir_imul_imm(&b, vid, 128),
                                                16 + v * 16));
      nir_def *attr = nir_load_global(&b, 4, 32, nir_iadd(&b, vbuf, off),
                                      .align_mul = 16);
      nir_def *scaled = nir_fadd_imm(&b, attr, 0.125f * (v + 1));
      for (unsigned ch = 0; ch < 4; ++ch)
         spine_vals.push_back(nir_channel(&b, scaled, ch));
   }

   /* Bounds-checked 4x4 matrix load in an if/else diamond (32 halves live
    * across the arm). Without hoisting the 24 spine outputs ahead of this
    * diamond, the shader stays well above 72 halves. */
   nir_def *m_rows[4];
   nir_def *in_bounds = nir_ult(&b, iid, limit);
   nir_push_if(&b, in_bounds);
   {
      nir_def *m_then[4];
      for (unsigned r = 0; r < 4; ++r) {
         nir_def *moff =
            nir_u2u64(&b, nir_iadd_imm(&b, nir_imul_imm(&b, iid, 64), r * 16));
         m_then[r] = nir_load_global(&b, 4, 32, nir_iadd(&b, mbuf, moff),
                                     .align_mul = 16);
      }
      nir_push_else(&b, NULL);
      nir_def *m_else[4];
      for (unsigned r = 0; r < 4; ++r) {
         float id[4] = {0.0f, 0.0f, 0.0f, 0.0f};
         id[r] = 1.0f;
         m_else[r] = nir_imm_vec4(&b, id[0], id[1], id[2], id[3]);
      }
      nir_pop_if(&b, NULL);
      for (unsigned r = 0; r < 4; ++r)
         m_rows[r] = nir_if_phi(&b, m_then[r], m_else[r]);
   }

   /* Emit position using the loaded matrix, then emit all spine varyings in
    * the final block (matching NIR output placement). */
   for (unsigned r = 0; r < 4; ++r) {
      nir_def *d = nir_fdot4(&b, pos, m_rows[r]);
      nir_store_uvs_agx(&b, d, nir_imm_intN_t(&b, r, 16));
   }
   for (unsigned i = 0; i < spine_vals.size(); ++i)
      nir_store_uvs_agx(&b, spine_vals[i], nir_imm_intN_t(&b, 4 + i, 16));

   return b.shader;
}

TEST_F(Agx3bEarlyVertexOutputs, HighVaryingVertexDropsTo72HalvesOnG16G)
{
   nir_shader *nir = build_high_varying_vs(8); /* 32 scalar outputs = 64h */

   struct agx_shader_key key = {};
   agx_device_key_set_target(&key.dev, AGX_CHIP_G16G);
   key.reserved_preamble = 16;
   key.g17p_uvs_reloc_base = 0;
   key.g17p_uvs_reloc_size = 32;

   agx_preprocess_nir_g17p(nir);
   struct agx_shader_part part = {};
   ASSERT_TRUE(agx_compile_shader_nir(nir, &key, &part));
   EXPECT_GT(part.info.main_size, 0u);
   EXPECT_LE(part.info.nr_gprs, 72u);
   EXPECT_EQ(part.info.ra_spill_ops, 0u);
   EXPECT_EQ(part.info.stats.spills, 0u);
   EXPECT_EQ(part.info.stats.fills, 0u);
   EXPECT_EQ(part.info.stats.carriers, 0u);
   EXPECT_EQ(part.info.stats.cf_drains, 0u);
   EXPECT_EQ(part.info.agx3_uvs_reloc_count, 32u);

   const uint8_t *relocs =
      (const uint8_t *)part.binary + part.info.agx3_uvs_relocs_offset;
   EXPECT_TRUE(agx3_vary_relocate_uvsw(
      AGX_ISA_ENCODING_AGX3B,
      (uint8_t *)part.binary + part.info.main_offset, part.info.main_size,
      relocs, part.info.agx3_uvs_reloc_count, NULL));

   free(part.binary);
   ralloc_free(nir);
}

TEST_F(Agx3bEarlyVertexOutputs, SpineHoistAcrossDiamondDropsTo72HalvesOnG16G)
{
   nir_shader *nir = build_diamond_spine_vs();

   struct agx_shader_key key = {};
   agx_device_key_set_target(&key.dev, AGX_CHIP_G16G);
   key.reserved_preamble = 16;
   key.g17p_uvs_reloc_base = 0;
   key.g17p_uvs_reloc_size = 28;

   agx_preprocess_nir_g17p(nir);
   struct agx_shader_part part = {};
   ASSERT_TRUE(agx_compile_shader_nir(nir, &key, &part));
   EXPECT_GT(part.info.main_size, 0u);
   EXPECT_LE(part.info.nr_gprs, 72u);
   EXPECT_EQ(part.info.ra_spill_ops, 0u);
   EXPECT_EQ(part.info.stats.spills, 0u);
   EXPECT_EQ(part.info.stats.fills, 0u);
   EXPECT_EQ(part.info.stats.carriers, 0u);
   EXPECT_EQ(part.info.stats.cf_drains, 0u);
   EXPECT_EQ(part.info.agx3_uvs_reloc_count, 28u);

   const uint8_t *relocs =
      (const uint8_t *)part.binary + part.info.agx3_uvs_relocs_offset;
   EXPECT_TRUE(agx3_vary_relocate_uvsw(
      AGX_ISA_ENCODING_AGX3B,
      (uint8_t *)part.binary + part.info.main_offset, part.info.main_size,
      relocs, part.info.agx3_uvs_reloc_count, NULL));

   free(part.binary);
   ralloc_free(nir);
}

TEST_F(Agx3bEarlyVertexOutputs, VertexWithTextureAheadOfOutputsPacksCleanly)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "tex-early-vs");
   b.shader->info.io_lowered = true;
   b.shader->info.outputs_written = VARYING_BIT_POS | VARYING_BIT_VAR(0);

   nir_def *buf0 = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *vid = nir_load_vertex_id(&b);
   nir_def *uv = nir_vec2(&b, nir_u2f32(&b, vid), nir_imm_float(&b, 0.5f));

   nir_tex_instr *tex = nir_tex_instr_create(b.shader, 2);
   tex->op = nir_texop_txl;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->coord_components = 2;
   tex->dest_type = nir_type_float32;
   tex->texture_index = 0;
   tex->sampler_index = 0;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, uv);
   tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float(&b, 0.0f));
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(&b, &tex->instr);

   nir_def *stride = nir_imul_imm(&b, vid, 256);
   for (unsigned v = 0; v < 8; ++v) {
      nir_def *off = nir_u2u64(&b, nir_iadd_imm(&b, stride, v * 16));
      nir_def *a = nir_load_global(&b, 4, 32, nir_iadd(&b, buf0, off),
                                   .align_mul = 16);
      nir_def *res = nir_fadd(&b, a, &tex->def);
      for (unsigned ch = 0; ch < 4; ++ch) {
         nir_store_uvs_agx(&b, nir_channel(&b, res, ch),
                           nir_imm_intN_t(&b, v * 4 + ch, 16));
      }
   }

   struct agx_shader_key key = {};
   agx_device_key_set_target(&key.dev, AGX_CHIP_G16G);
   key.reserved_preamble = 16;

   agx_nir_lower_texture_for_generation(b.shader, 9);
   agx_preprocess_nir_g17p(b.shader);
   struct agx_shader_part part = {};
   ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
   EXPECT_GT(part.info.main_size, 0u);
   EXPECT_LE(part.info.nr_gprs, 72u);
   EXPECT_EQ(part.info.stats.spills, 0u);
   EXPECT_EQ(part.info.stats.fills, 0u);

   free(part.binary);
   ralloc_free(b.shader);
}

TEST_F(Agx3bEarlyVertexOutputs, OtherChipsCompileCleanly)
{
   for (enum agx_chip chip : {AGX_CHIP_G17S, AGX_CHIP_G18G, AGX_CHIP_G14G}) {
      SCOPED_TRACE(chip);
      nir_shader *nir = build_high_varying_vs(6);
      struct agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, chip);
      key.reserved_preamble = 16;

      if (key.dev.encoding != AGX_ISA_ENCODING_AGX2)
         agx_preprocess_nir_g17p(nir);
      else
         agx_preprocess_nir(nir);

      struct agx_shader_part part = {};
      ASSERT_TRUE(agx_compile_shader_nir(nir, &key, &part));
      EXPECT_GT(part.info.main_size, 0u);
      free(part.binary);
      ralloc_free(nir);
   }
}

} /* namespace */
