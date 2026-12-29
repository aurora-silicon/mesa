/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include <gtest/gtest.h>
#include "agx_test.h"
extern "C" {
#include "compiler/nir/nir_builder.h"
#include "agx_nir.h"
}

static void
check_payload(unsigned bits, unsigned heap = 24, bool g17p = true)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "preamble image payload width");
   nir_def *addr = agx_test_load_preamble(&b, 1, 64, 24);
   nir_def *payload = agx_test_load_global_constant(&b, 1, bits, addr, bits / 8,
                                                    (gl_access_qualifier)0);
   nir_def *handle = agx_test_bindless_image_agx(&b, payload, heap);
   nir_def *v = nir_load_vertex_id(&b);
   nir_def *coords = nir_vec4(&b, v, nir_imm_int(&b, 0), nir_undef(&b, 1, 32),
                              nir_undef(&b, 1, 32));
   nir_def *value = agx_test_bindless_image_load(
      &b, 4, 32, handle, coords, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
      GLSL_SAMPLER_DIM_2D, PIPE_FORMAT_R32_UINT,
      (gl_access_qualifier)(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER),
      nir_type_uint32);
   nir_store_uvs_agx(&b, nir_channel(&b, value, 0), nir_imm_int(&b, 0));
   /* Another independent expensive uniform expression makes a neighbouring
    * export live. Its slots must not overlap the descriptor payload. */
   nir_def *extra_addr = nir_iadd_imm(&b, addr, 16);
   nir_def *extra = agx_test_load_global_constant(&b, 1, 32, extra_addr, 4,
                                                  (gl_access_qualifier)0);
   nir_store_uvs_agx(&b, nir_iadd(&b, extra, v), nir_imm_int(&b, 1));
   nir_def *sampler_load =
      agx_test_load_preamble(&b, 1, 32, 28, nir_preamble_class_sampler);
   nir_def *image_load =
      agx_test_load_preamble(&b, 1, 32, 28, nir_preamble_class_image);
   nir_validate_shader(b.shader, "before preamble");
   unsigned sizes[] = {28, 1000, 1000};
   ASSERT_TRUE(agx_nir_opt_preamble(b.shader, sizes, g17p, false, NULL));
   bool occupied[512] = {};
   unsigned payload_stores = 0, payload_loads = 0, stores = 0;
   nir_foreach_function_impl(impl, b.shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *I = nir_instr_as_intrinsic(instr);
            if (I->intrinsic == nir_intrinsic_store_preamble) {
               unsigned base = nir_intrinsic_base(I);
               unsigned width = I->src[0].ssa->bit_size / 16;
               EXPECT_EQ(base % width, 0u);
               for (unsigned h = 0; h < width; ++h) {
                  EXPECT_FALSE(occupied[base + h]);
                  occupied[base + h] = true;
               }
               payload_stores += I->src[0].ssa->bit_size == bits;
               stores++;
            }
            if (!impl->function->is_preamble &&
                I->intrinsic == nir_intrinsic_bindless_image_agx) {
               EXPECT_EQ(I->src[0].ssa->bit_size, bits);
               EXPECT_EQ(I->def.bit_size, 32u);
               if (bits == 64) {
                  EXPECT_EQ(nir_intrinsic_base(nir_src_as_intrinsic(I->src[0])),
                            28u);
               }
               EXPECT_EQ(nir_intrinsic_desc_set(I), heap);
               payload_loads++;
            }
         }
      }
   }
   EXPECT_GT(payload_stores, 0u);
   EXPECT_GT(stores, 1u);
   EXPECT_EQ(payload_loads, 1u);
   EXPECT_EQ(sampler_load->bit_size, 32u);
   EXPECT_EQ(image_load->bit_size, 32u);
   nir_validate_shader(b.shader, "after preamble");
   ralloc_free(b.shader);
}
TEST(AGXPreamblePayload, Native64BitPayload)
{
   check_payload(64);
}
TEST(AGXPreamblePayload, Existing32BitPayload)
{
   check_payload(32);
}
TEST(AGXPreamblePayload, GeneralHeapAboveImageLimit)
{
   check_payload(64, 36);
}
TEST(AGXPreamblePayload, Legacy32BitCallback)
{
   check_payload(32, 24, false);
}

TEST(AGXPreamblePayload, LegacyImageClassSlots)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "legacy image class slots");
   nir_def *base = agx_test_load_preamble(&b, 1, 64, 24);
   nir_def *v = nir_load_vertex_id(&b);
   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *coords = nir_vec4(&b, v, zero, zero, zero);
   for (unsigned i = 0; i < 2; i++) {
      nir_def *payload = agx_test_load_global_constant(
         &b, 1, 32, nir_iadd_imm(&b, base, 16 * i), 4, (gl_access_qualifier)0);
      nir_def *handle = agx_test_bindless_image_agx(&b, payload, 24);
      nir_def *value = agx_test_bindless_image_load(
         &b, 4, 32, handle, coords, zero, zero, GLSL_SAMPLER_DIM_2D,
         PIPE_FORMAT_R32_UINT,
         (gl_access_qualifier)(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER),
         nir_type_uint32);
      nir_store_uvs_agx(&b, nir_channel(&b, value, 0), nir_imm_int(&b, i));
   }
   unsigned sizes[] = {28, 0, 0};
   ASSERT_TRUE(agx_nir_opt_preamble(b.shader, sizes, false, false, NULL));
   EXPECT_EQ(sizes[1], 4u);
   unsigned seen = 0;
   nir_foreach_function_impl(impl, b.shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *I = nir_instr_as_intrinsic(instr);
            if (I->intrinsic == nir_intrinsic_store_preamble &&
                nir_intrinsic_preamble_class(I) == nir_preamble_class_image) {
               EXPECT_EQ(I->src[0].ssa->bit_size, 32u);
               EXPECT_LT(nir_intrinsic_base(I), 4u);
               EXPECT_EQ(nir_intrinsic_base(I) % 2, 0u);
               seen |= 1u << (nir_intrinsic_base(I) / 2);
            }
         }
      }
   }
   EXPECT_EQ(seen, 3u);
   nir_validate_shader(b.shader, "legacy image class slots");
   ralloc_free(b.shader);
}

/* Constant-offset bindless_image_agx descriptors beyond the 16 texture state
 * registers must stay in main rather than spilling constant offsets into
 * general uniform slots. */
TEST(AGXPreamblePayload, ConstantOffsetOverflowAvoidsGeneralUniforms)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "const offset overflow");
   nir_def *uv = nir_channels(&b, nir_load_frag_coord(&b), 0x3);
   nir_def *acc = nir_imm_vec4(&b, 0, 0, 0, 0);
   nir_def *smp = nir_imm_int(&b, 0);
   for (unsigned i = 0; i < 20; ++i) {
      nir_def *tex_h =
         agx_test_bindless_image_agx(&b, nir_imm_int(&b, i * 64), 4);
      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 3);
      tex->op = nir_texop_tex;
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex->dest_type = nir_type_float32;
      tex->coord_components = 2;
      tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, uv);
      tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, tex_h);
      tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_sampler_offset, smp);
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(&b, &tex->instr);
      acc = nir_fadd(&b, acc, &tex->def);
   }
   nir_store_global(&b, acc, nir_imm_int64(&b, 0x1000));

   unsigned sizes[] = {8, 0, 0};
   ASSERT_TRUE(agx_nir_opt_preamble(b.shader, sizes, false, false, NULL));
   EXPECT_EQ(sizes[nir_preamble_class_image], 32u);
   EXPECT_EQ(sizes[nir_preamble_class_general], 8u);
   unsigned general_stores = 0;
   nir_foreach_block(block, nir_shader_get_preamble(b.shader)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *I = nir_instr_as_intrinsic(instr);
         if (I->intrinsic == nir_intrinsic_store_preamble &&
             nir_intrinsic_preamble_class(I) == nir_preamble_class_general)
            general_stores++;
      }
   }
   EXPECT_EQ(general_stores, 0u);
   nir_validate_shader(b.shader, "const offset overflow");
   ralloc_free(b.shader);
}

/* On AGX2, unconditional multi-tap textures must outbid cold-branch single-tap
 * textures for the 16 dedicated texture state register slots. */
TEST(AGXPreamblePayload, HotTexturesBeatColdTexturesOnAGX2)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "hot vs cold tex");
   nir_def *uv = nir_channels(&b, nir_load_frag_coord(&b), 0x3);
   nir_def *flags = nir_load_ubo(&b, 1, 32, nir_imm_int(&b, 0),
                                 nir_imm_int(&b, 0), .align_mul = 4,
                                 .range = 256);
   nir_def *smp = nir_imm_int(&b, 0);
   nir_def *zero4 = nir_imm_vec4(&b, 0, 0, 0, 0);
   nir_def *acc = zero4;

   /* 16 cold single-tap textures declared first. */
   for (unsigned i = 0; i < 16; ++i) {
      nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, flags, 1u << i), 0));
      nir_def *tex_h =
         agx_test_bindless_image_agx(&b, nir_imm_int(&b, (i + 1) * 64), 4);
      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 3);
      tex->op = nir_texop_tex;
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex->dest_type = nir_type_float32;
      tex->coord_components = 2;
      tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, uv);
      tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, tex_h);
      tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_sampler_offset, smp);
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(&b, &tex->instr);
      nir_def *r = &tex->def;
      nir_pop_if(&b, NULL);
      acc = nir_fadd(&b, acc, nir_if_phi(&b, r, zero4));
   }

   /* 4 unconditional 4-tap textures declared later (offsets 0x1000..0x10c0). */
   for (unsigned i = 0; i < 4; ++i) {
      nir_def *tex_h =
         agx_test_bindless_image_agx(&b, nir_imm_int(&b, 0x1000 + i * 64), 4);
      for (unsigned t = 0; t < 4; ++t) {
         nir_tex_instr *tex = nir_tex_instr_create(b.shader, 3);
         tex->op = nir_texop_tex;
         tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
         tex->dest_type = nir_type_float32;
         tex->coord_components = 2;
         tex->src[0] = nir_tex_src_for_ssa(
            nir_tex_src_coord, nir_fadd_imm(&b, uv, 0.01f * (float)t));
         tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, tex_h);
         tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_sampler_offset, smp);
         nir_def_init(&tex->instr, &tex->def, 4, 32);
         nir_builder_instr_insert(&b, &tex->instr);
         acc = nir_fadd(&b, acc, &tex->def);
      }
   }
   nir_store_global(&b, acc, nir_imm_int64(&b, 0x1000));

   static const nir_opt_peephole_select_options flatten = {
      .limit = 64,
      .expensive_alu_ok = true,
   };
   unsigned sizes[] = {8, 0, 0};
   ASSERT_TRUE(agx_nir_opt_preamble(b.shader, sizes, false, false, &flatten));
   EXPECT_EQ(sizes[nir_preamble_class_image], 32u);

   unsigned hot_hoisted = 0;
   nir_foreach_block(block, nir_shader_get_preamble(b.shader)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *I = nir_instr_as_intrinsic(instr);
         if (I->intrinsic == nir_intrinsic_bindless_image_agx &&
             nir_src_is_const(I->src[0]) &&
             nir_src_as_uint(I->src[0]) >= 0x1000u)
            hot_hoisted++;
      }
   }
   EXPECT_EQ(hot_hoisted, 4u);
   nir_validate_shader(b.shader, "hot vs cold tex");
   ralloc_free(b.shader);
}
