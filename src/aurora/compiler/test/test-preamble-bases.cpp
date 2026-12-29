/*
 * Copyright 2026 Joshua Warren
 * SPDX-License-Identifier: MIT
 */

#include <string>

#include "nir_builder.h"

extern "C" {
#include "aurora/isa/disasm.h"
#include "agx_compiler.h"
}

#include <gtest/gtest.h>

/*
 * Verify that agx_nir_place_preamble_bases_low() moves 64-bit load_agx base
 * pointers out of the high uniform half (>= 256 halfwords) into low uniform
 * slots (< 256 halfwords), prioritizing loop-nested base pointers first,
 * without overflowing a full 512-halfword uniform file.
 */
TEST(PreambleBasesLow, PacksHighLoopLoadBaseBelow256WithoutOverflow)
{
   static const nir_shader_compiler_options options = {};
   glsl_type_singleton_init_or_ref();
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &options,
                                                  "preamble bases low test");

   nir_function *preamble_fn = nir_function_create(b.shader, "preamble");
   preamble_fn->is_preamble = true;
   nir_function_impl *preamble = nir_function_impl_create(preamble_fn);
   b.impl->preamble = preamble_fn;

   nir_builder pb = nir_builder_at(nir_before_impl(preamble));

   const unsigned reserved = 8;
   unsigned offset = reserved;

   /* Pack 132 32-bit general preamble exports (264 halfwords -> offsets 8..272)
    * so subsequent 64-bit load bases sit above halfword 256.
    */
   nir_def *acc = nir_imm_int(&b, 0);
   for (unsigned i = 0; i < 132; ++i) {
      nir_store_preamble(&pb, nir_imm_int(&pb, i + 1), .base = (int)offset);
      nir_def *u = nir_load_preamble(&b, 1, 32, .base = (int)offset);
      acc = nir_iadd(&b, acc, u);
      offset += 2;
   }

   /* Outer (non-loop) 64-bit load base at offset 272 (aligned to 4). */
   const unsigned outer_base_off = offset;
   nir_store_preamble(&pb, nir_imm_int64(&pb, 0x100000), .base = (int)outer_base_off);
   offset += 4;

   /* Inner-loop 64-bit load base at offset 276. */
   const unsigned loop_base_off = offset;
   nir_store_preamble(&pb, nir_imm_int64(&pb, 0x200000), .base = (int)loop_base_off);
   offset += 4;

   /* Outer load */
   nir_def *outer_ptr = nir_load_preamble(&b, 1, 64, .base = (int)outer_base_off);
   nir_def *outer_val = nir_load_agx(&b, 1, 32, outer_ptr, nir_imm_int(&b, 0),
                                     .base = 0, .format = PIPE_FORMAT_R32_UINT);
   acc = nir_iadd(&b, acc, outer_val);

   /* Inner-loop load */
   nir_loop *loop = nir_push_loop(&b);
   (void)loop;
   nir_def *loop_ptr = nir_load_preamble(&b, 1, 64, .base = (int)loop_base_off);
   nir_def *loop_val = nir_load_agx(&b, 1, 32, loop_ptr, nir_imm_int(&b, 0),
                                    .base = 0, .format = PIPE_FORMAT_R32_UINT);
   acc = nir_iadd(&b, acc, loop_val);
   nir_jump(&b, nir_jump_break);
   nir_pop_loop(&b, loop);

   /* Sink acc via store_agx using outer_ptr so nothing is dead. */
   nir_store_agx(&b, acc, outer_ptr, nir_imm_int(&b, 4),
                 .base = 0, .format = PIPE_FORMAT_R32_UINT);

   nir_validate_shader(b.shader, "before agx_nir_place_preamble_bases_low");

   unsigned allocated = offset;
   ASSERT_TRUE(agx_nir_place_preamble_bases_low(b.shader, reserved, offset,
                                                &allocated));
   nir_validate_shader(b.shader, "after agx_nir_place_preamble_bases_low");

   EXPECT_LE(allocated, offset);

   nir_intrinsic_instr *outer_lp = nir_instr_as_intrinsic(nir_def_instr(outer_ptr));
   nir_intrinsic_instr *loop_lp = nir_instr_as_intrinsic(nir_def_instr(loop_ptr));
   EXPECT_LT(nir_intrinsic_base(loop_lp), 256u);
   EXPECT_LT(nir_intrinsic_base(outer_lp), 256u);
   /* Loop-nested base pointer must be placed ahead of outer base pointer. */
   EXPECT_EQ(nir_intrinsic_base(loop_lp), reserved);
   EXPECT_EQ(nir_intrinsic_base(outer_lp), reserved + 4);

   ralloc_free(b.shader);
}

/*
 * Verify that graphics stages (fragment and vertex) as well as compute are
 * admitted on AGX2 (and rejected on AGX3B/AGX3C), and that
 * agx_nir_place_preamble_bases_low() packs high 64-bit load bases below 256 in
 * fragment shaders while keeping bindless heaps and texture LOD/bias uniforms
 * below 256.
 */
TEST(PreambleBasesLow, AdmitsGraphicsStagesOnAgx2Only)
{
   static const nir_shader_compiler_options options = {};
   glsl_type_singleton_init_or_ref();
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &options,
                                                  "preamble bases fragment test");

   nir_function *preamble_fn = nir_function_create(b.shader, "preamble");
   preamble_fn->is_preamble = true;
   nir_function_impl *preamble = nir_function_impl_create(preamble_fn);
   b.impl->preamble = preamble_fn;

   nir_builder pb = nir_builder_at(nir_before_impl(preamble));

   const unsigned reserved = 8;
   unsigned offset = reserved;

   nir_def *acc = nir_imm_int(&b, 0);
   for (unsigned i = 0; i < 132; ++i) {
      nir_store_preamble(&pb, nir_imm_int(&pb, i + 1), .base = (int)offset);
      nir_def *u = nir_load_preamble(&b, 1, 32, .base = (int)offset);
      acc = nir_iadd(&b, acc, u);
      offset += 2;
   }

   const unsigned base_off = offset;
   nir_store_preamble(&pb, nir_imm_int64(&pb, 0x100000), .base = (int)base_off);
   offset += 4;

   nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = (int)base_off);
   nir_def *val = nir_load_agx(&b, 1, 32, ptr, nir_imm_int(&b, 0),
                               .base = 0, .format = PIPE_FORMAT_R32_UINT);
   acc = nir_iadd(&b, acc, val);
   nir_store_agx(&b, acc, ptr, nir_imm_int(&b, 4),
                 .base = 0, .format = PIPE_FORMAT_R32_UINT);

   nir_validate_shader(b.shader, "before fragment entry-point check");

   struct agx_shader_key key = {};
   key.reserved_preamble = reserved;
   key.dev.encoding = AGX_ISA_ENCODING_AGX2;
   key.dev.chip = AGX_CHIP_G14X;

   /* Entry-point gate accepts fragment, vertex, and compute on AGX2 chips,
    * rejecting AGX3B/AGX3C encodings. */
   EXPECT_TRUE(agx_should_place_preamble_bases_low(b.shader, &key, true, offset));
   b.shader->info.stage = MESA_SHADER_VERTEX;
   EXPECT_TRUE(agx_should_place_preamble_bases_low(b.shader, &key, true, offset));
   b.shader->info.stage = MESA_SHADER_COMPUTE;
   EXPECT_TRUE(agx_should_place_preamble_bases_low(b.shader, &key, true, offset));
   key.dev.chip = AGX_CHIP_G13G;
   EXPECT_TRUE(agx_should_place_preamble_bases_low(b.shader, &key, true, offset));
   key.dev.chip = AGX_CHIP_G13X;
   EXPECT_TRUE(agx_should_place_preamble_bases_low(b.shader, &key, true, offset));
   key.dev.chip = AGX_CHIP_G14G;
   EXPECT_TRUE(agx_should_place_preamble_bases_low(b.shader, &key, true, offset));
   key.dev.chip = AGX_CHIP_G14X;
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   EXPECT_FALSE(agx_should_place_preamble_bases_low(b.shader, &key, true, offset));
   key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   EXPECT_FALSE(agx_should_place_preamble_bases_low(b.shader, &key, true, offset));

   /* Helper packs high 64-bit load base below 256 in fragment shaders too. */
   b.shader->info.stage = MESA_SHADER_FRAGMENT;
   unsigned allocated = offset;
   ASSERT_TRUE(agx_nir_place_preamble_bases_low(b.shader, reserved, offset,
                                                &allocated));
   nir_validate_shader(b.shader, "after fragment base placement");
   EXPECT_LE(allocated, offset);
   nir_intrinsic_instr *lp = nir_instr_as_intrinsic(nir_def_instr(ptr));
   EXPECT_LT(nir_intrinsic_base(lp), 256u);
   EXPECT_EQ(nir_intrinsic_base(lp), reserved);

   ralloc_free(b.shader);
}

/*
 * Verify that agx_nir_place_preamble_bases_low() preserves bindless heap
 * descriptors (< 256, rewritten desc_set) and texture LOD/bias uniforms
 * (< 256), and packs a full 512-halfword uniform file without overflow even
 * when reserved % 4 == 2 (using alignment-gap backfill).
 */
TEST(PreambleBasesLow, PreservesBindlessHeapLodAndPacksOddReservedWithoutOverflow)
{
   static const nir_shader_compiler_options options = {};
   glsl_type_singleton_init_or_ref();
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &options, "preamble bases odd reserved test");

   nir_function *preamble_fn = nir_function_create(b.shader, "preamble");
   preamble_fn->is_preamble = true;
   nir_function_impl *preamble = nir_function_impl_create(preamble_fn);
   b.impl->preamble = preamble_fn;

   nir_builder pb = nir_builder_at(nir_before_impl(preamble));

   /* reserved = 10 (reserved % 4 == 2): placing a 4-aligned heap or base slot
    * first leaves a 2-half alignment gap [10..12) that must be backfilled by a
    * 2-half export so total size never exceeds 512. */
   const unsigned reserved = 10;
   unsigned offset = reserved;

   /* One 2-half scalar at 10..12 so the next slot starts at 4-aligned 12. */
   nir_store_preamble(&pb, nir_imm_int(&pb, 7), .base = (int)offset);
   nir_def *acc = nir_load_preamble(&b, 1, 32, .base = (int)offset);
   offset += 2;

   /* 4-half bindless heap slot at 12..16 (referred to via desc_set = 12). */
   const unsigned heap_off = offset;
   nir_store_preamble(&pb, nir_imm_int64(&pb, 0x300000), .base = (int)heap_off);
   offset += 4;

   /* 2-half texture LOD uniform at 16..18. */
   const unsigned lod_off = offset;
   nir_store_preamble(&pb, nir_imm_float(&pb, 1.5f), .base = (int)lod_off);
   offset += 2;

   /* Fill up to 508 with 32-bit exports (245 * 2 = 490 -> 18..508), then place
    * a 64-bit load_agx base pointer at 508..512 (>= 256, full 512/512 file). */
   for (unsigned i = 0; i < 245; ++i) {
      nir_store_preamble(&pb, nir_imm_int(&pb, i + 100), .base = (int)offset);
      nir_def *u = nir_load_preamble(&b, 1, 32, .base = (int)offset);
      acc = nir_iadd(&b, acc, u);
      offset += 2;
   }
   ASSERT_EQ(offset, 508u);

   const unsigned high_base_off = offset;
   nir_store_preamble(&pb, nir_imm_int64(&pb, 0x400000),
                      .base = (int)high_base_off);
   offset += 4;
   ASSERT_EQ(offset, 512u);

   /* Bindless image handle using heap_off via desc_set. */
   nir_def *hdl =
      nir_bindless_image_agx(&b, nir_imm_int(&b, 0), .desc_set = heap_off);
   nir_def *lod = nir_load_preamble(&b, 1, 32, .base = (int)lod_off);
   nir_tex_instr *tex = nir_tex_instr_create(b.shader, 3);
   tex->op = nir_texop_txl;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->dest_type = nir_type_float32;
   tex->coord_components = 2;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord,
                                     nir_imm_vec2(&b, 0.25f, 0.75f));
   tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, hdl);
   tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_lod, lod);
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(&b, &tex->instr);
   acc = nir_iadd(&b, acc, nir_channel(&b, &tex->def, 0));

   /* High 64-bit load base at 508. */
   nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = (int)high_base_off);
   nir_def *val = nir_load_agx(&b, 1, 32, ptr, nir_imm_int(&b, 0),
                               .base = 0, .format = PIPE_FORMAT_R32_UINT);
   acc = nir_iadd(&b, acc, val);
   nir_store_agx(&b, acc, ptr, nir_imm_int(&b, 4),
                 .base = 0, .format = PIPE_FORMAT_R32_UINT);

   nir_validate_shader(b.shader, "before odd reserved placement");
   unsigned allocated = offset;
   ASSERT_TRUE(agx_nir_place_preamble_bases_low(b.shader, reserved, offset,
                                                &allocated));
   nir_validate_shader(b.shader, "after odd reserved placement");

   EXPECT_LE(allocated, 512u);

   nir_intrinsic_instr *hdl_intr = nir_instr_as_intrinsic(nir_def_instr(hdl));
   nir_intrinsic_instr *ptr_lp = nir_instr_as_intrinsic(nir_def_instr(ptr));
   nir_intrinsic_instr *lod_lp = nir_instr_as_intrinsic(nir_def_instr(lod));

   const unsigned new_heap = nir_intrinsic_desc_set(hdl_intr);
   const unsigned new_ptr = nir_intrinsic_base(ptr_lp);
   const unsigned new_lod = nir_intrinsic_base(lod_lp);

   EXPECT_LT(new_heap, 256u);
   EXPECT_EQ(new_heap % 4u, 0u);
   EXPECT_LT(new_ptr, 256u);
   EXPECT_EQ(new_ptr % 4u, 0u);
   EXPECT_LT(new_lod, 256u);
   EXPECT_NE(new_heap, new_ptr);

   /* Verify the rewritten bindless heap store_preamble matches desc_set. */
   bool found_heap_store = false;
   nir_foreach_block(blk, preamble) {
      nir_foreach_instr(instr, blk) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *si = nir_instr_as_intrinsic(instr);
         if (si->intrinsic == nir_intrinsic_store_preamble &&
             (unsigned)nir_intrinsic_base(si) == new_heap &&
             si->src[0].ssa->bit_size == 64) {
            found_heap_store = true;
         }
      }
   }
   EXPECT_TRUE(found_heap_store);

   ralloc_free(b.shader);
}

/*
 * Verify AGX2 32x2 store_preamble pairing in @preamble:
 *  - Pairs contiguous even-aligned (2k, 2k+1) channels of a vec4 load.
 *  - Pairs nearby single-use scalar 32-bit defs.
 *  - Never mispairs odd half bases, base=510 (base+4>512), odd channel pairs
 *    (y,z), channels with live-after uses, or stores separated by an
 *    overlapping load_preamble.
 *  - Does not create an empty @preamble on a shader without one.
 *  - Compiles cleanly on G14G with paired 32x2 uniform_store instructions.
 */
TEST(PreambleStorePairing, PairsContiguousVecAndNearbyScalarsAndRespectsEdgeCases)
{
   static const nir_shader_compiler_options options = {};
   glsl_type_singleton_init_or_ref();

   /* 1. Shader without @preamble must return false and stay preamble-free. */
   {
      nir_builder nb = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &options, "no preamble test");
      nir_store_global(&nb, nir_imm_int(&nb, 1), nir_imm_int64(&nb, 0x1000));
      EXPECT_FALSE(agx_nir_pair_preamble_stores(nb.shader));
      EXPECT_EQ(nb.impl->preamble, nullptr);
      ralloc_free(nb.shader);
   }

   /* 2. Unit pass test covering positive pairing + negative edge cases. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &options, "preamble store pairing test");
   nir_function *preamble_fn = nir_function_create(b.shader, "preamble");
   preamble_fn->is_preamble = true;
   nir_function_impl *preamble = nir_function_impl_create(preamble_fn);
   b.impl->preamble = preamble_fn;

   nir_builder pb = nir_builder_at(nir_before_impl(preamble));
   nir_def *root = nir_load_preamble(&pb, 1, 64, .base = 0);

   /* Positive A: vec4 channels (x,y) -> [8..12) and (z,w) -> [12..16). */
   nir_def *v4 = nir_load_constant_agx(
      &pb, 4, 32, root, nir_imm_int(&pb, 0),
      .base = 2, .format = PIPE_FORMAT_R32_UINT);
   nir_store_preamble(&pb, nir_channel(&pb, v4, 0), .base = 8);
   nir_store_preamble(&pb, nir_channel(&pb, v4, 1), .base = 10);
   nir_store_preamble(&pb, nir_channel(&pb, v4, 2), .base = 12);
   nir_store_preamble(&pb, nir_channel(&pb, v4, 3), .base = 14);

   /* Positive B: nearby single-use scalar 32-bit defs at [20..24). */
   nir_def *in0 = nir_load_preamble(&pb, 1, 32, .base = 4);
   nir_def *s0 = nir_iadd_imm(&pb, in0, 3);
   nir_def *s1 = nir_iadd_imm(&pb, in0, 5);
   nir_store_preamble(&pb, s0, .base = 20);
   nir_store_preamble(&pb, s1, .base = 22);

   /* Negative 1: odd half bases (31, 33). */
   nir_store_preamble(&pb, nir_iadd_imm(&pb, in0, 11), .base = 31);
   nir_store_preamble(&pb, nir_iadd_imm(&pb, in0, 13), .base = 33);

   /* Negative 2: base = 510 (base + 4 > 512). */
   nir_store_preamble(&pb, nir_iadd_imm(&pb, in0, 17), .base = 508);
   nir_store_preamble(&pb, nir_iadd_imm(&pb, in0, 19), .base = 510);

   /* Negative 3: odd channel pair (y, z) of a vec4 at [40..44). */
   nir_def *v4_odd = nir_load_constant_agx(
      &pb, 4, 32, root, nir_imm_int(&pb, 4),
      .base = 2, .format = PIPE_FORMAT_R32_UINT);
   nir_store_preamble(&pb, nir_channel(&pb, v4_odd, 1), .base = 40);
   nir_store_preamble(&pb, nir_channel(&pb, v4_odd, 2), .base = 42);

   /* Negative 4: live-after channel at [50..54). */
   nir_def *v4_live = nir_load_constant_agx(
      &pb, 4, 32, root, nir_imm_int(&pb, 8),
      .base = 2, .format = PIPE_FORMAT_R32_UINT);
   nir_store_preamble(&pb, nir_channel(&pb, v4_live, 0), .base = 50);
   nir_store_preamble(&pb, nir_channel(&pb, v4_live, 1), .base = 52);
   nir_store_preamble(&pb, nir_iadd_imm(&pb, nir_channel(&pb, v4_live, 0), 1),
                      .base = 56);

   /* Negative 5: intervening overlapping load_preamble between 60 and 62. */
   nir_store_preamble(&pb, nir_iadd_imm(&pb, in0, 23), .base = 60);
   nir_def *re = nir_load_preamble(&pb, 1, 32, .base = 60);
   nir_store_preamble(&pb, nir_iadd_imm(&pb, re, 1), .base = 62);

   nir_store_global(&b, nir_load_preamble(&b, 1, 32, .base = 8),
                    nir_load_preamble(&b, 1, 64, .base = 0));

   nir_validate_shader(b.shader, "before agx_nir_pair_preamble_stores");
   ASSERT_TRUE(agx_nir_pair_preamble_stores(b.shader));
   nir_validate_shader(b.shader, "after agx_nir_pair_preamble_stores");

   bool paired_8 = false, paired_12 = false, paired_20 = false;
   bool paired_508 = false;
   unsigned scalar_31 = 0, scalar_33 = 0, scalar_40 = 0, scalar_42 = 0;
   unsigned scalar_50 = 0, scalar_52 = 0, scalar_60 = 0, scalar_62 = 0;
   unsigned scalar_510 = 0;

   nir_foreach_block(blk, preamble) {
      nir_foreach_instr(instr, blk) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *si = nir_instr_as_intrinsic(instr);
         if (si->intrinsic != nir_intrinsic_store_preamble)
            continue;
         const unsigned base = nir_intrinsic_base(si);
         const unsigned comps = si->src[0].ssa->num_components;
         if (base == 8 && comps == 2) paired_8 = true;
         if (base == 12 && comps == 2) paired_12 = true;
         if (base == 20 && comps == 2) paired_20 = true;
         if (base == 508 && comps == 2) paired_508 = true;
         if (base == 31 && comps == 1) scalar_31++;
         if (base == 33 && comps == 1) scalar_33++;
         if (base == 40 && comps == 1) scalar_40++;
         if (base == 42 && comps == 1) scalar_42++;
         if (base == 50 && comps == 1) scalar_50++;
         if (base == 52 && comps == 1) scalar_52++;
         if (base == 60 && comps == 1) scalar_60++;
         if (base == 62 && comps == 1) scalar_62++;
         if (base == 510 && comps == 1) scalar_510++;
      }
   }

   EXPECT_TRUE(paired_8);
   EXPECT_TRUE(paired_12);
   EXPECT_TRUE(paired_20);
   /* 508..512 is a valid 4-half range (508 + 4 <= 512), so (508, 510) pairs
    * into a single vec2 at 508 rather than leaving a 510+4 overflow. */
   EXPECT_TRUE(paired_508);
   EXPECT_EQ(scalar_510, 0u);
   EXPECT_EQ(scalar_31, 1u);
   EXPECT_EQ(scalar_33, 1u);
   EXPECT_EQ(scalar_40, 1u);
   EXPECT_EQ(scalar_42, 1u);
   EXPECT_EQ(scalar_50, 1u);
   EXPECT_EQ(scalar_52, 1u);
   EXPECT_EQ(scalar_60, 1u);
   EXPECT_EQ(scalar_62, 1u);

   ralloc_free(b.shader);

   /* 3. End-to-end G14G compilation: 4 scalar uniform loads from a preamble
    * root pointer should emit paired 32x2 uniform_store instructions with clean
    * disassembly (no XXX / decode errors). */
   nir_builder eb = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "e2e g14g store pairing");
   eb.shader->info.io_lowered = true;
   eb.shader->info.workgroup_size[0] = 32;
   eb.shader->info.workgroup_size[1] = 1;
   eb.shader->info.workgroup_size[2] = 1;

   nir_def *u_ptr = nir_load_preamble(&eb, 1, 64, .base = 0);
   nir_def *out_ptr = nir_load_preamble(&eb, 1, 64, .base = 4);
   nir_def *gid = nir_channel(&eb, nir_load_global_invocation_id(&eb, 32), 0);
   nir_def *sum = gid;
   for (unsigned i = 0; i < 4; ++i) {
      nir_def *ld = nir_load_constant_agx(
         &eb, 1, 32, u_ptr, nir_imm_int(&eb, i * 3u),
         .access = (gl_access_qualifier)(ACCESS_CAN_REORDER |
                                         ACCESS_CAN_SPECULATE),
         .base = 2, .format = PIPE_FORMAT_R32_UINT);
      sum = nir_iadd(&eb, sum, nir_imul(&eb, ld, nir_iadd_imm(&eb, gid, i + 1u)));
   }
   nir_store_agx(&eb, sum, out_ptr, gid, .base = 2,
                 .format = PIPE_FORMAT_R32_UINT);

   agx_shader_key key = {};
   key.dev.chip = AGX_CHIP_G14G;
   key.dev.encoding = AGX_ISA_ENCODING_AGX2;
   key.reserved_preamble = 8;

   agx_shader_part part = {};
   ASSERT_TRUE(agx_compile_shader_nir(eb.shader, &key, &part));
   ASSERT_TRUE(part.info.has_preamble);
   ASSERT_NE(part.binary, nullptr);

   char *text = nullptr;
   size_t len = 0;
   FILE *fp = open_memstream(&text, &len);
   EXPECT_FALSE(agx2_disassemble(
      static_cast<uint8_t *>(part.binary) + part.info.preamble_offset,
      part.info.preamble_size, fp));
   fclose(fp);
   std::string pre_asm(text, len);
   free(text);

   EXPECT_EQ(pre_asm.find("XXX"), std::string::npos);
   EXPECT_EQ(part.info.push_count, 16u);
   /* In AGX2 disassembly (AGX2.xml / disasm-internal.h), 64-bit paired
    * uniform_store displays as `mov <spaces> du<dest>, dr<src>`, whereas an
    * unpaired 32-bit uniform_store displays as `mov <spaces> u<dest>, ...`. */
   unsigned paired_uniform_stores = 0;
   unsigned unpaired_uniform_stores = 0;
   size_t line_start = 0;
   while (line_start < pre_asm.size()) {
      size_t line_end = pre_asm.find('\n', line_start);
      if (line_end == std::string::npos)
         line_end = pre_asm.size();
      std::string line = pre_asm.substr(line_start, line_end - line_start);
      size_t mov_pos = line.find("mov");
      if (mov_pos != std::string::npos &&
          (mov_pos == 0 || line[mov_pos - 1] == ' ' ||
           line[mov_pos - 1] == '\t')) {
         size_t p = mov_pos + 3;
         while (p < line.size() && (line[p] == ' ' || line[p] == '\t'))
            ++p;
         if (p > mov_pos + 3 && p + 2 < line.size() && line[p] == 'd' &&
             line[p + 1] == 'u' && line[p + 2] >= '0' && line[p + 2] <= '9') {
            size_t comma = line.find(',', p + 2);
            if (comma != std::string::npos) {
               size_t s = comma + 1;
               while (s < line.size() && (line[s] == ' ' || line[s] == '\t'))
                  ++s;
               if (s < line.size() && (line[s] == '^' || line[s] == '$'))
                  ++s;
               if (s + 2 < line.size() && line[s] == 'd' &&
                   line[s + 1] == 'r' && line[s + 2] >= '0' &&
                   line[s + 2] <= '9') {
                  paired_uniform_stores++;
               }
            }
         } else if (p > mov_pos + 3 && p + 1 < line.size() && line[p] == 'u' &&
                    line[p + 1] >= '0' && line[p + 1] <= '9') {
            unpaired_uniform_stores++;
         }
      }
      line_start = line_end + 1;
   }
   /* 4 scalar 32-bit preamble exports must pair into 2 64-bit uniform_stores
    * (`mov du<N>, dr<M>`) with 0 unpaired 32-bit uniform_stores. */
   EXPECT_EQ(paired_uniform_stores, 2u);
   EXPECT_EQ(unpaired_uniform_stores, 0u);

   free(part.binary);
   ralloc_free(eb.shader);
}

/*
 * Verify that when UBO loads spill to main on a saturated AGX2 shader,
 * granule-muxed 64-bit base pointers derived from ACCESS_BUFFER_BINDING_AGX
 * descriptors are hoisted into @preamble and placed below halfword 256 so
 * main reads the 64-bit base directly from a low uniform without recomputing
 * the descriptor load or emitting a high-uniform move.
 */
TEST(PreambleBasesLow, HoistsGranuleMuxedBasePointerBelow256OnSaturatedAgx2)
{
   glsl_type_singleton_init_or_ref();
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options,
      "agx2 saturated granule base hoist");
   b.shader->info.io_lowered = true;

   const unsigned reserved = 12;
   nir_def *desc_tbl = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *out_ptr = nir_load_preamble(&b, 1, 64, .base = 4);
   nir_def *tid = nir_f2u32(&b, nir_channel(&b, nir_load_frag_coord(&b), 0));
   nir_def *acc = tid;

   /* Saturate the preamble budget with 140 scalar uniform loads from a second
    * root pointer so the granule-muxed UBO loads below spill to main. */
   nir_def *sat_ptr = nir_load_preamble(&b, 1, 64, .base = 8);
   for (unsigned i = 0; i < 140; ++i) {
      nir_def *v = nir_load_constant_agx(
         &b, 1, 32, sat_ptr, nir_imm_int(&b, i),
         .access = (gl_access_qualifier)(ACCESS_CAN_REORDER |
                                         ACCESS_CAN_SPECULATE),
         .base = 2, .format = PIPE_FORMAT_R32_UINT);
      acc = nir_iadd(&b, acc, v);
   }

   /* Granule-muxed 64-bit UBO base pointer derived from an
    * ACCESS_BUFFER_BINDING_AGX descriptor feeding 4 vec4 granule loads. */
   nir_def *ubo_desc = nir_load_constant_agx(
      &b, 4, 32, desc_tbl, nir_imm_int(&b, 0),
      .access = (gl_access_qualifier)(ACCESS_CAN_SPECULATE |
                                      ACCESS_BUFFER_BINDING_AGX),
      .base = 0, .format = PIPE_FORMAT_R32_UINT);
   nir_def *in_bounds =
      nir_ult(&b, nir_imm_int(&b, 64u), nir_channel(&b, ubo_desc, 2));
   nir_def *lo = nir_bcsel(&b, in_bounds, nir_channel(&b, ubo_desc, 0),
                           nir_imm_int(&b, 0));
   nir_def *hi = nir_bcsel(&b, in_bounds, nir_channel(&b, ubo_desc, 1),
                           nir_imm_int(&b, 1));
   nir_def *safe_base = nir_pack_64_2x32_split(&b, lo, hi);

   for (unsigned i = 0; i < 4; ++i) {
      nir_def *v4 = nir_load_constant_agx(
         &b, 4, 32, safe_base, nir_imm_int(&b, i * 4u),
         .access = (gl_access_qualifier)(ACCESS_CAN_REORDER |
                                         ACCESS_CAN_SPECULATE |
                                         ACCESS_UBO_GRANULE_64_AGX),
         .base = 2, .format = PIPE_FORMAT_R32_UINT);
      acc = nir_iadd(&b, acc, nir_channel(&b, v4, 0));
      acc = nir_iadd(&b, acc, nir_channel(&b, v4, 1));
      acc = nir_iadd(&b, acc, nir_channel(&b, v4, 2));
      acc = nir_iadd(&b, acc, nir_channel(&b, v4, 3));
   }

   nir_store_agx(&b, acc, out_ptr, tid, .base = 2,
                 .format = PIPE_FORMAT_R32_UINT);

   nir_divergence_analysis(b.shader);

   unsigned sizes[nir_preamble_num_classes] = {reserved, 0, 1};
   /* Cap general budget tightly (280 halves) so the 4 vec4 UBO loads spill to
    * main while the granule-muxed 64-bit base pointer can still be hoisted. */
   ASSERT_TRUE(agx_nir_opt_preamble_capped_ex(
      b.shader, sizes, false /* g17p */, false /* agx3c */, false /* agx3d */,
      false /* soft_fault */, 280u, NULL, NULL));
   NIR_PASS(_, b.shader, nir_opt_dce);

   unsigned allocated = sizes[nir_preamble_class_general];
   agx_nir_place_preamble_bases_low(b.shader, reserved, allocated, &allocated);
   nir_validate_shader(b.shader, "after granule base hoist + low placement");

   unsigned main_granule_loads = 0;
   unsigned main_granule_low_preamble_bases = 0;
   unsigned main_binding_descs = 0;
   nir_foreach_block(blk, b.impl) {
      nir_foreach_instr(instr, blk) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_load_constant_agx) {
            const unsigned acc_flags = nir_intrinsic_access(intr);
            if (acc_flags & ACCESS_BUFFER_BINDING_AGX)
               main_binding_descs++;
            if (acc_flags & ACCESS_UBO_GRANULE_64_AGX) {
               main_granule_loads++;
               nir_instr *src_i = nir_def_instr(intr->src[0].ssa);
               if (src_i->type == nir_instr_type_intrinsic) {
                  nir_intrinsic_instr *lp = nir_instr_as_intrinsic(src_i);
                  if (lp->intrinsic == nir_intrinsic_load_preamble &&
                      lp->def.bit_size == 64 &&
                      (unsigned)nir_intrinsic_base(lp) < 256u) {
                     main_granule_low_preamble_bases++;
                  }
               }
            }
         }
      }
   }

   EXPECT_GT(main_granule_loads, 0u);
   EXPECT_EQ(main_granule_low_preamble_bases, main_granule_loads);
   EXPECT_EQ(main_binding_descs, 0u);

   ralloc_free(b.shader);
}
