/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * End-to-end tests for AGX3B (192-half Dynamic Caching) early vertex output
 * writeout and unconditional-spine ST_VARY hoisting across diamonds, loops,
 * texture reads, multi-use spine values, and uniform-reading scalar ALU cones.
 */

#include <gtest/gtest.h>
#include <stdlib.h>
#include <string.h>
#include <vector>

#include "compiler/nir/nir_builder.h"

extern "C" {
#include "agx3_compose/agx3_decode.h"
#include "agx3_transcode.h"
#include "agx3_vary_core.h"
#include "agx_compile.h"
#include "agx_nir.h"
#include "aurora/isa/disasm.h"
}

namespace {

class AGX3BEarlyVertexOutputs : public ::testing::Test {
 protected:
   void SetUp() override { glsl_type_singleton_init_or_ref(); }
   void TearDown() override { glsl_type_singleton_decref(); }
};

struct AGX3BUvswStats {
   unsigned total_uvsw;
   unsigned uvsw_before_first_cf;
   unsigned uvsw_before_first_tex;
};

static AGX3BUvswStats
scan_agx3b_uvsw(const struct agx_shader_part &part)
{
   AGX3BUvswStats st = {};
   const uint8_t *code =
      static_cast<const uint8_t *>(part.binary) + part.info.main_offset;
   const size_t size = part.info.main_size;
   bool saw_cf = false;
   bool saw_tex = false;
   for (size_t at = 0; at < size;) {
      const signed len = agx3b_instr_length(code + at, size - at, NULL);
      if (len <= 0)
         break;
      uint64_t f[AGX3_MAX_FIELDS] = {0};
      const int32_t form =
         agx3_decode(&agx3b_table, code + at, len, AGX3_MN_NONE, f);
      if (form >= 0) {
         const uint16_t mn = agx3b_table.forms[form].mnemonic;
         if (mn == AGX3_MN_uvsw) {
            st.total_uvsw++;
            if (!saw_cf)
               st.uvsw_before_first_cf++;
            if (!saw_tex)
               st.uvsw_before_first_tex++;
         } else if (mn == AGX3_MN_smp || mn == AGX3_MN_pack_smpir) {
            saw_tex = true;
         } else if (mn == AGX3_MN_b || mn == AGX3_MN_bn ||
                    mn == AGX3_MN_cndcf || mn == AGX3_MN_cndef ||
                    mn == AGX3_MN_cndend || mn == AGX3_MN_cndlt ||
                    mn == AGX3_MN_cndst) {
            saw_cf = true;
         }
      }
      at += len;
   }
   return st;
}

static nir_shader *
build_spine_diamond_loop_tex_vs(unsigned nr_spine_vec4s,
                                unsigned nr_matrix_rows = 4)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "agx3b-spine-diamond-loop-tex-vs");
   b.shader->info.io_lowered = true;
   b.shader->info.outputs_written = VARYING_BIT_POS | VARYING_BIT_VAR(0);

   nir_def *vbuf = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *mbuf = nir_load_preamble(&b, 1, 64, .base = 4);
   nir_def *limit = nir_load_preamble(&b, 1, 32, .base = 8);
   nir_def *iters = nir_load_preamble(&b, 1, 32, .base = 10);
   nir_def *u_scale = nir_load_preamble(&b, 1, 32, .base = 12);
   nir_def *u_bias = nir_load_preamble(&b, 1, 32, .base = 14);
   nir_def *vid = nir_load_vertex_id(&b);
   nir_def *iid = nir_load_instance_id(&b);

   nir_def *vbase = nir_u2u64(&b, nir_imul_imm(&b, vid, 64));
   nir_def *pos = nir_load_global(&b, 4, 32, nir_iadd(&b, vbuf, vbase),
                                  .align_mul = 16);
   nir_def *base_a = nir_load_global(
      &b, 4, 32, nir_iadd(&b, vbuf, nir_iadd_imm(&b, vbase, 16)),
      .align_mul = 16);
   nir_def *base_b = nir_load_global(
      &b, 4, 32, nir_iadd(&b, vbuf, nir_iadd_imm(&b, vbase, 32)),
      .align_mul = 16);
   std::vector<nir_def *> spine_vals;
   for (unsigned v = 0; v < nr_spine_vec4s; ++v) {
      nir_def *k = nir_imm_float(&b, 0.125f * (v + 1));
      nir_def *scaled = nir_ffma(&b, base_a, k, base_b);
      for (unsigned ch = 0; ch < 4; ++ch)
         spine_vals.push_back(nir_channel(&b, scaled, ch));
   }

   nir_def *uv = nir_vec2(&b, nir_u2f32(&b, vid), nir_imm_float(&b, 0.25f));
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

   nir_def *m_rows[4] = {};
   nir_def *in_bounds = nir_ult(&b, iid, limit);
   nir_push_if(&b, in_bounds);
   {
      nir_def *m_then[4] = {};
      for (unsigned r = 0; r < nr_matrix_rows; ++r) {
         nir_def *moff =
            nir_u2u64(&b, nir_iadd_imm(&b, nir_imul_imm(&b, iid, 64), r * 16));
         m_then[r] = nir_load_global(&b, 4, 32, nir_iadd(&b, mbuf, moff),
                                     .align_mul = 16);
      }
      nir_push_else(&b, NULL);
      nir_def *m_else[4] = {};
      for (unsigned r = 0; r < nr_matrix_rows; ++r) {
         float id[4] = {0.0f, 0.0f, 0.0f, 0.0f};
         id[r] = 1.0f;
         m_else[r] = nir_imm_vec4(&b, id[0], id[1], id[2], id[3]);
      }
      nir_pop_if(&b, NULL);
      for (unsigned r = 0; r < nr_matrix_rows; ++r)
         m_rows[r] = nir_if_phi(&b, m_then[r], m_else[r]);
   }

   nir_variable *acc_var =
      nir_local_variable_create(b.impl, glsl_vec4_type(), "acc");
   nir_variable *idx_var =
      nir_local_variable_create(b.impl, glsl_uint_type(), "idx");
   nir_store_var(&b, acc_var, nir_fadd(&b, pos, &tex->def), 0xf);
   nir_store_var(&b, idx_var, nir_imm_int(&b, 0), 0x1);
   nir_push_loop(&b);
   {
      nir_def *cur_i = nir_load_var(&b, idx_var);
      nir_push_if(&b, nir_uge(&b, cur_i, iters));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);
      nir_def *cur_a = nir_load_var(&b, acc_var);
      nir_def *loff = nir_u2u64(&b, nir_imul_imm(&b, cur_i, 16));
      nir_def *ld = nir_load_global(&b, 4, 32, nir_iadd(&b, mbuf, loff),
                                    .align_mul = 16);
      nir_store_var(&b, acc_var, nir_fadd(&b, cur_a, ld), 0xf);
      nir_store_var(&b, idx_var, nir_iadd_imm(&b, cur_i, 1), 0x1);
   }
   nir_pop_loop(&b, NULL);

   nir_def *final_pos = nir_load_var(&b, acc_var);
   for (unsigned r = 0; r < 4; ++r) {
      nir_def *d = r < nr_matrix_rows ? nir_fdot4(&b, final_pos, m_rows[r])
                                      : nir_channel(&b, final_pos, r);
      nir_store_uvs_agx(&b, d, nir_imm_intN_t(&b, r, 16));
   }
   /* Mix uniform-reading multi-op ALU cones, direct single-use spine values,
    * and shared multi-use spine values (emitted to two output slots). */
   for (unsigned i = 0; i < spine_vals.size(); ++i) {
      nir_def *v = spine_vals[i];
      if (i < 4) {
         nir_def *t = nir_ffma(&b, v, u_scale, u_bias);
         v = nir_fadd(&b, nir_fmul(&b, t, nir_imm_float(&b, 0.5f)), u_bias);
      }
      nir_store_uvs_agx(&b, v, nir_imm_intN_t(&b, 4 + i, 16));
   }
   /* Shared multi-use spine outputs: reuse spine_vals[4] and spine_vals[5]. */
   nir_store_uvs_agx(&b, spine_vals[4],
                     nir_imm_intN_t(&b, 4 + spine_vals.size(), 16));
   nir_store_uvs_agx(&b, spine_vals[5],
                     nir_imm_intN_t(&b, 5 + spine_vals.size(), 16));

   return b.shader;
}

/* Large exit block containing a mid-block texture read interleaved with
 * many attribute device loads and high scalar vertex output count. */
static nir_shader *
build_exit_block_tex_and_loads_vs(unsigned nr_vec4s)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "agx3b-exit-tex-loads-vs");
   b.shader->info.io_lowered = true;
   b.shader->info.outputs_written = VARYING_BIT_POS | VARYING_BIT_VAR(0);

   nir_def *buf0 = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *buf1 = nir_load_preamble(&b, 1, 64, .base = 4);
   nir_def *vid = nir_load_vertex_id(&b);
   nir_def *stride = nir_imul_imm(&b, vid, 256);

   std::vector<nir_def *> vals;
   for (unsigned v = 0; v < nr_vec4s / 2; ++v) {
      nir_def *off = nir_u2u64(&b, nir_iadd_imm(&b, stride, v * 16));
      nir_def *a = nir_load_global(&b, 4, 32, nir_iadd(&b, buf0, off),
                                   .align_mul = 16);
      nir_def *c = nir_load_global(&b, 4, 32, nir_iadd(&b, buf1, off),
                                   .align_mul = 16);
      nir_def *res = nir_ffma(&b, a, c, nir_imm_float(&b, 0.25f * (v + 1)));
      for (unsigned ch = 0; ch < 4; ++ch)
         vals.push_back(nir_channel(&b, res, ch));
   }

   /* Texture read in the middle of the output block (between earlier and later
    * attribute loads). */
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

   for (unsigned v = nr_vec4s / 2; v < nr_vec4s; ++v) {
      nir_def *off = nir_u2u64(&b, nir_iadd_imm(&b, stride, v * 16));
      nir_def *a = nir_load_global(&b, 4, 32, nir_iadd(&b, buf0, off),
                                   .align_mul = 16);
      nir_def *res = nir_fadd(&b, a, &tex->def);
      for (unsigned ch = 0; ch < 4; ++ch)
         vals.push_back(nir_channel(&b, res, ch));
   }

   for (unsigned i = 0; i < vals.size(); ++i)
      nir_store_uvs_agx(&b, vals[i], nir_imm_intN_t(&b, i, 16));

   return b.shader;
}

TEST_F(AGX3BEarlyVertexOutputs, SpineHoistAcrossDiamondLoopAndTexture)
{
   for (enum agx_chip chip : {AGX_CHIP_G15S, AGX_CHIP_G16G}) {
      SCOPED_TRACE(chip);
      nir_shader *nir = build_spine_diamond_loop_tex_vs(9);
      const unsigned expected_outputs = 4u + 36u + 2u;

      struct agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, chip);
      key.reserved_preamble = 16;
      key.g17p_uvs_reloc_base = 0;
      key.g17p_uvs_reloc_size = expected_outputs;

      agx_nir_lower_texture_for_generation(nir, 9);
      agx_preprocess_nir_g17p(nir);
      struct agx_shader_part part = {};
      ASSERT_TRUE(agx_compile_shader_nir(nir, &key, &part));

      AGX3BUvswStats st = scan_agx3b_uvsw(part);

      EXPECT_GT(part.info.main_size, 0u);
      EXPECT_LE(part.info.nr_gprs, 96u)
         << "gprs=" << part.info.nr_gprs << " cf_drains="
         << part.info.stats.cf_drains << " carriers="
         << part.info.stats.carriers << " uvsw=" << st.total_uvsw
         << " before_cf=" << st.uvsw_before_first_cf
         << " before_tex=" << st.uvsw_before_first_tex;
      EXPECT_EQ(part.info.ra_spill_ops, 0u);
      EXPECT_EQ(part.info.stats.spills, 0u);
      EXPECT_EQ(part.info.stats.fills, 0u);
      EXPECT_EQ(part.info.stats.loop_cf_drains, 0u);
      EXPECT_EQ(st.total_uvsw, expected_outputs);
      EXPECT_GT(st.uvsw_before_first_cf, 20u)
         << "gprs=" << part.info.nr_gprs << " before_cf="
         << st.uvsw_before_first_cf << " before_tex="
         << st.uvsw_before_first_tex;
      EXPECT_EQ(part.info.agx3_uvs_reloc_count, expected_outputs);

      const uint8_t *relocs =
         (const uint8_t *)part.binary + part.info.agx3_uvs_relocs_offset;
      EXPECT_TRUE(agx3_vary_relocate_uvsw(
         AGX_ISA_ENCODING_AGX3B,
         (uint8_t *)part.binary + part.info.main_offset, part.info.main_size,
         relocs, part.info.agx3_uvs_reloc_count, NULL));

      free(part.binary);
      ralloc_free(nir);
   }
}

TEST_F(AGX3BEarlyVertexOutputs, ExitBlockTextureAndHighOutputsDropTo72Halves)
{
   for (enum agx_chip chip : {AGX_CHIP_G15S, AGX_CHIP_G16G}) {
      SCOPED_TRACE(chip);
      nir_shader *nir = build_exit_block_tex_and_loads_vs(8); /* 32 outputs */

      struct agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, chip);
      key.reserved_preamble = 16;
      key.g17p_uvs_reloc_base = 0;
      key.g17p_uvs_reloc_size = 32;

      agx_nir_lower_texture_for_generation(nir, 9);
      agx_preprocess_nir_g17p(nir);
      struct agx_shader_part part = {};
      ASSERT_TRUE(agx_compile_shader_nir(nir, &key, &part));

      AGX3BUvswStats st = scan_agx3b_uvsw(part);

      EXPECT_GT(part.info.main_size, 0u);
      EXPECT_LE(part.info.nr_gprs, 72u)
         << "gprs=" << part.info.nr_gprs << " cf_drains="
         << part.info.stats.cf_drains << " carriers="
         << part.info.stats.carriers << " uvsw=" << st.total_uvsw
         << " before_tex=" << st.uvsw_before_first_tex;
      EXPECT_EQ(part.info.ra_spill_ops, 0u);
      EXPECT_EQ(part.info.stats.spills, 0u);
      EXPECT_EQ(part.info.stats.fills, 0u);
      EXPECT_EQ(st.total_uvsw, 32u);
      EXPECT_GT(st.uvsw_before_first_tex, 0u)
         << "gprs=" << part.info.nr_gprs
         << " before_tex=" << st.uvsw_before_first_tex;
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
}

TEST_F(AGX3BEarlyVertexOutputs, Sub72HalfTextureAndLoopPreservesOverlap)
{
   for (enum agx_chip chip : {AGX_CHIP_G15S, AGX_CHIP_G16G}) {
      SCOPED_TRACE(chip);
      nir_shader *nir = build_spine_diamond_loop_tex_vs(2, 1); /* 14 outputs */

      struct agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, chip);
      key.reserved_preamble = 16;

      agx_nir_lower_texture_for_generation(nir, 9);
      agx_preprocess_nir_g17p(nir);
      struct agx_shader_part part = {};
      ASSERT_TRUE(agx_compile_shader_nir(nir, &key, &part));
      EXPECT_GT(part.info.main_size, 0u);
      EXPECT_LE(part.info.nr_gprs, 72u);
      EXPECT_EQ(part.info.stats.spills, 0u);
      EXPECT_EQ(part.info.stats.fills, 0u);
      EXPECT_GT(part.info.nonloop_mem_overlaps, 0u);

      free(part.binary);
      ralloc_free(nir);
   }
}

} /* namespace */
