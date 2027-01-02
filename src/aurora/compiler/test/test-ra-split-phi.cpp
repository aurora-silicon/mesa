/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <gtest/gtest.h>
#include "agx_test.h"

/*
 * Both arms of an if load a vector, and phis merge the vectors channel by
 * channel. Only the channels are in phi webs, not the vectors. The first arm
 * fixes the registers of the webs, at whatever place its vector got; the second
 * arm should load its vector there instead of into the lowest free registers.
 */

namespace {

agx_index
load(agx_builder *b, unsigned uniform, unsigned nr)
{
   agx_index vec = agx_vec_temp(b->shader, AGX_SIZE_32, nr);
   agx_device_load_to(b, vec, agx_uniform(uniform, AGX_SIZE_64), agx_zero(),
                      AGX_FORMAT_I32, BITFIELD_MASK(nr), 0, false);
   return vec;
}

void
split(agx_builder *b, agx_index *channels, agx_index vec, unsigned nr)
{
   agx_instr *I = agx_split(b, nr, vec);
   for (unsigned i = 0; i < nr; ++i)
      I->dest[i] = channels[i] = agx_temp(b->shader, AGX_SIZE_32);
}

unsigned
copies(agx_block *block)
{
   unsigned n = 0;
   agx_foreach_instr_in_block(block, I) {
      n += (I->op == AGX_OPCODE_MOV && I->src[0].type == AGX_INDEX_REGISTER) ||
           I->op == AGX_OPCODE_BITOP;
   }
   return n;
}

/* The copies in the second arm. `busy` values live only through the first arm
 * push its vector up; `reverse` merges the second vector back to front, so at
 * most one of its channels can stay in place. */
unsigned
second_arm_copies(unsigned nr, unsigned busy, bool reverse)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = AGX_CHIP_G17P;
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_COMPUTE;
   b->shader->nir = rzalloc(mem, nir_shader);
   b->shader->nir->info.stage = MESA_SHADER_COMPUTE;
   b->shader->any_cf = true;

   agx_block *entry = agx_start_block(b->shader);
   agx_block *then = agx_test_block(b->shader);
   agx_block *els = agx_test_block(b->shader);
   agx_block *merge = agx_test_block(b->shader);
   agx_block_add_successor(entry, then);
   agx_block_add_successor(entry, els);
   agx_block_add_successor(then, merge);
   agx_block_add_successor(els, merge);

   agx_index arm[2][4];

   b->cursor = agx_after_block(then);
   agx_index low[4];
   for (unsigned i = 0; i < busy; ++i)
      low[i] = agx_mov_imm(b, 32, 0x1000 + i);
   agx_index vec = load(b, 0, nr);
   for (unsigned i = 0; i < busy; ++i)
      agx_unit_test(b, low[i]);
   split(b, arm[0], vec, nr);

   b->cursor = agx_after_block(els);
   vec = load(b, 4, nr);
   split(b, arm[1], vec, nr);

   b->cursor = agx_after_block(merge);
   agx_index merged[4];
   for (unsigned i = 0; i < nr; ++i) {
      merged[i] = agx_temp(b->shader, AGX_SIZE_32);
      agx_instr *phi = agx_phi_to(b, merged[i], 2);
      phi->src[0] = arm[0][i];
      phi->src[1] = arm[1][reverse ? nr - 1 - i : i];
   }
   for (unsigned i = 0; i < nr; ++i)
      agx_unit_test(b, merged[i]);

   agx_ra(b->shader);
   EXPECT_FALSE(b->shader->ra_failed);

   const unsigned n = copies(els);
   ralloc_free(mem);
   return n;
}

} // namespace

TEST(RASplitPhi, SecondVectorLandsInThePhiRegisters)
{
   for (unsigned nr = 2; nr <= 4; ++nr) {
      for (unsigned busy = 0; busy <= 4; busy += 2)
         EXPECT_EQ(second_arm_copies(nr, busy, false), 0u)
            << nr << " channels, " << busy << " busy";
   }
}

TEST(RASplitPhi, PermutedChannelsStillAllocate)
{
   /* No placement lines up more than one channel. */
   for (unsigned nr = 2; nr <= 4; ++nr)
      EXPECT_GT(second_arm_copies(nr, 2, true), 0u) << nr << " channels";
}

TEST(RASplitPhi, CollectAffinityParityAcrossGenerations)
{
   /* A long-lived layer sibling sits at r4..r5 (slot 2 of base 0) and stays
    * live past a 3-channel coord collect while r0..r3 are free when killed
    * coords u/v are allocated. Across AGX2, AGX3B, AGX3C, and AGX3D (G18G),
    * unified pick_collect_affinity() refuses to anchor killed u/v onto base 0
    * (blocked by the live-across sibling at r4..r5), placing u/v at base 8 so
    * the collect coalesces with only 1 copy (for layer) instead of 3. */
   const enum agx_chip chips[] = {
      AGX_CHIP_G14G,
      AGX_CHIP_G17P,
      AGX_CHIP_G17S,
      AGX_CHIP_G18G,
   };

   for (enum agx_chip chip : chips) {
      SCOPED_TRACE(chip);
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, chip);
      b->shader->key = &key;
      b->shader->stage = MESA_SHADER_COMPUTE;
      b->shader->nir = rzalloc(mem, nir_shader);
      b->shader->nir->info.stage = MESA_SHADER_COMPUTE;

      /* Temporarily occupy r0..r3 so layer lands at r4..r5 (slot 2 of base 0),
       * then kill tmp0/tmp1 so r0..r3 become free before u/v are defined. */
      agx_index tmp0 = agx_fadd(b, agx_uniform(0, AGX_SIZE_32),
                                agx_uniform(2, AGX_SIZE_32));
      agx_index tmp1 = agx_fadd(b, agx_uniform(4, AGX_SIZE_32),
                                agx_uniform(6, AGX_SIZE_32));
      agx_index layer = agx_fadd(b, agx_uniform(8, AGX_SIZE_32),
                                 agx_uniform(10, AGX_SIZE_32));
      agx_unit_test(b, tmp0);
      agx_unit_test(b, tmp1);

      agx_index u = agx_fadd(b, agx_uniform(12, AGX_SIZE_32), layer);
      agx_index v = agx_fadd(b, agx_uniform(14, AGX_SIZE_32), layer);

      agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 3);
      agx_instr *col = agx_collect_to(b, coords, 3);
      col->src[0] = u;
      col->src[1] = v;
      col->src[2] = layer;

      agx_unit_test(b, coords);
      /* Keep layer live past the collect so base 0 cannot host coords. */
      agx_unit_test(b, layer);

      agx_ra(b->shader);
      EXPECT_FALSE(b->shader->ra_failed);
      EXPECT_LE(copies(agx_start_block(b->shader)), 1u);

      ralloc_free(mem);
   }
}

TEST(RASplitPhi, G18GSampleCoordRespectsCollectBank64)
{
   /* Negative/boundary bank test: even under >64h GPR pressure on G18G
    * (AGX3D), unified pick_collect_affinity() keeps texture sample coordinate
    * collect sources inside the 64-half sample-coord bank. */
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_shader_key key = {};
   agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_FRAGMENT;
   b->shader->nir = rzalloc(mem, nir_shader);
   b->shader->nir->info.stage = MESA_SHADER_FRAGMENT;

   agx_index live[30];
   for (unsigned i = 0; i < ARRAY_SIZE(live); ++i)
      live[i] = agx_mov_imm(b, 32, 0x3f800000u + i);

   agx_index cx = agx_fadd(b, live[0], live[1]);
   agx_index cy = agx_fadd(b, live[2], live[3]);
   agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
   agx_instr *col = agx_collect_to(b, coords, 2);
   col->src[0] = cx;
   col->src[1] = cy;

   /* Additional live values push total demand past the 64-half bank boundary
    * while coords remains pinned at or below half 64. */
   agx_index extra[2];
   for (unsigned i = 0; i < ARRAY_SIZE(extra); ++i)
      extra[i] = agx_mov_imm(b, 32, 0x40000000u + i);

   agx_index texel = agx_temp(b->shader, AGX_SIZE_32);
   agx_instr *smp = agx_texture_sample_to(
      b, texel, coords, agx_zero(), agx_zero(), agx_immediate(0),
      agx_immediate(0), agx_null(), AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN, 0x1,
      false, false, false, AGX_GATHER_NONE, false);

   agx_unit_test(b, texel);
   agx_instr *extra_use = agx_unit_test(b, extra[0]);
   agx_unit_test(b, extra[1]);
   for (unsigned i = 0; i < ARRAY_SIZE(live); ++i)
      agx_unit_test(b, live[i]);

   agx_ra(b->shader);
   EXPECT_FALSE(b->shader->ra_failed);
   EXPECT_GT(b->shader->max_reg, 63u);
   EXPECT_EQ(extra_use->src[0].type, AGX_INDEX_REGISTER);
   EXPECT_GE(extra_use->src[0].value, 64u);
   EXPECT_EQ(smp->src[0].type, AGX_INDEX_REGISTER);
   EXPECT_LE(smp->src[0].value + agx_index_size_16(smp->src[0]), 64u);

   ralloc_free(mem);
}

TEST(RASplitPhi, CollectCoalescesToMajorityBase)
{
   /* Four-channel collect where channel 0 sits alone at an aligned base r0
    * while channels 1..3 already occupy contiguous slots r10..r15 of base r8
    * (with r8..r9 free at the collect). Majority-vote coalescing selects base
    * r8 (3 matches -> 1 MOV) rather than first-source base r0 (1 match -> 3
    * MOVs). */
   const enum agx_chip chips[] = {
      AGX_CHIP_G14G,
      AGX_CHIP_G17P,
      AGX_CHIP_G17S,
      AGX_CHIP_G18G,
   };

   for (enum agx_chip chip : chips) {
      SCOPED_TRACE(chip);
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, chip);
      b->shader->key = &key;
      b->shader->stage = MESA_SHADER_COMPUTE;
      b->shader->nir = rzalloc(mem, nir_shader);
      b->shader->nir->info.stage = MESA_SHADER_COMPUTE;

      /* c0 gets r0..r1; pad occupies r2..r7 until before the collect so the
       * 4-channel load lands at aligned r8..r15. */
      agx_index c0 = agx_fadd(b, agx_uniform(0, AGX_SIZE_32),
                              agx_uniform(2, AGX_SIZE_32));
      agx_index pad[3];
      for (unsigned i = 0; i < 3; ++i)
         pad[i] = agx_fadd(b, agx_uniform(4 + 2 * i, AGX_SIZE_32), c0);

      agx_index vec = load(b, 16, 4);
      agx_index ch[4];
      split(b, ch, vec, 4);

      /* Kill pad[0..2] and ch[0] before the collect so BOTH base 0 (r0..r7)
       * and base 8 (r8..r15) are completely free for the collect. */
      for (unsigned i = 0; i < 3; ++i)
         agx_unit_test(b, pad[i]);
      agx_unit_test(b, ch[0]);

      agx_index out = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
      agx_instr *col = agx_collect_to(b, out, 4);
      col->src[0] = c0;
      col->src[1] = ch[1];
      col->src[2] = ch[2];
      col->src[3] = ch[3];
      agx_instr *use = agx_unit_test(b, out);

      agx_ra(b->shader);
      EXPECT_FALSE(b->shader->ra_failed);
      EXPECT_EQ(use->src[0].type, AGX_INDEX_REGISTER);
      EXPECT_EQ(use->src[0].value, 8u);
      EXPECT_LE(copies(agx_start_block(b->shader)), 1u);

      ralloc_free(mem);
   }

   /* Negative boundary: if a channel in base r8 (ch[2]) stays live past the
    * collect, collect_base_available() must reject base r8 so the live source
    * is never clobbered. */
   {
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, AGX_CHIP_G17S);
      b->shader->key = &key;
      b->shader->stage = MESA_SHADER_COMPUTE;
      b->shader->nir = rzalloc(mem, nir_shader);
      b->shader->nir->info.stage = MESA_SHADER_COMPUTE;

      agx_index c0 = agx_fadd(b, agx_uniform(0, AGX_SIZE_32),
                              agx_uniform(2, AGX_SIZE_32));
      agx_index pad[3];
      for (unsigned i = 0; i < 3; ++i)
         pad[i] = agx_fadd(b, agx_uniform(4 + 2 * i, AGX_SIZE_32), c0);

      agx_index vec = load(b, 16, 4);
      agx_index ch[4];
      split(b, ch, vec, 4);

      for (unsigned i = 0; i < 3; ++i)
         agx_unit_test(b, pad[i]);
      agx_unit_test(b, ch[0]);

      agx_index out = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
      agx_instr *col = agx_collect_to(b, out, 4);
      col->src[0] = c0;
      col->src[1] = ch[1];
      col->src[2] = ch[2];
      col->src[3] = ch[3];
      agx_instr *use = agx_unit_test(b, out);
      agx_unit_test(b, ch[2]);

      agx_ra(b->shader);
      EXPECT_FALSE(b->shader->ra_failed);
      EXPECT_EQ(use->src[0].type, AGX_INDEX_REGISTER);
      EXPECT_NE(use->src[0].value, 8u);

      ralloc_free(mem);
   }
}

TEST(RASplitPhi, PhiAffinitySurvivesLaterPostLoopCollect)
{
   /* A value (next) feeding both a loop-header PHI back-edge and a post-loop
    * COLLECT must retain its higher-priority in-loop PHI affinity so the
    * back-edge stays copy-free instead of getting clobbered by the later cold
    * COLLECT. Use a dedicated latch block so the CFG has no critical edges. */
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_shader_key key = {};
   agx_device_key_set_target(&key.dev, AGX_CHIP_G17S);
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_COMPUTE;
   b->shader->nir = rzalloc(mem, nir_shader);
   b->shader->nir->info.stage = MESA_SHADER_COMPUTE;
   b->shader->any_cf = true;

   agx_block *entry = agx_start_block(b->shader);
   agx_block *header = agx_test_block(b->shader);
   agx_block *latch = agx_test_block(b->shader);
   agx_block *exit = agx_test_block(b->shader);
   header->loop_header = true;
   agx_block_add_successor(entry, header);
   agx_block_add_successor(header, latch);
   agx_block_add_successor(header, exit);
   agx_block_add_successor(latch, header);

   b->cursor = agx_after_block(entry);
   /* Keep r0..r3 occupied across the loop so the loop PHI lands at r4..r5 while
    * post-loop exit has r0..r3 free for a 4-channel collect. */
   agx_index live0 = agx_fadd(b, agx_uniform(0, AGX_SIZE_32),
                              agx_uniform(2, AGX_SIZE_32));
   agx_index live1 = agx_fadd(b, agx_uniform(4, AGX_SIZE_32),
                              agx_uniform(6, AGX_SIZE_32));
   agx_index init = agx_fadd(b, agx_uniform(8, AGX_SIZE_32),
                             agx_uniform(10, AGX_SIZE_32));

   b->cursor = agx_after_block(header);
   agx_index acc = agx_temp(b->shader, AGX_SIZE_32);
   agx_instr *phi = agx_phi_to(b, acc, 2);
   phi->src[0] = init;

   agx_index next = agx_fadd(b, acc, live0);
   agx_unit_test(b, live1);
   phi->src[1] = next;

   b->cursor = agx_after_block(exit);
   /* Post-loop collect consumes next at lane 0 (would target base 0 / r0..r1
    * if it overwrote the in-loop PHI affinity for next). */
   agx_index z1 = agx_mov_imm(b, 32, 0x3f800000u);
   agx_index z2 = agx_mov_imm(b, 32, 0x40000000u);
   agx_index z3 = agx_mov_imm(b, 32, 0x40400000u);
   agx_index tup = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
   agx_instr *col = agx_collect_to(b, tup, 4);
   col->src[0] = next;
   col->src[1] = z1;
   col->src[2] = z2;
   col->src[3] = z3;
   agx_unit_test(b, tup);

   agx_ra(b->shader);
   EXPECT_FALSE(b->shader->ra_failed);
   EXPECT_EQ(copies(latch), 0u);
   EXPECT_EQ(copies(header), 0u);

   ralloc_free(mem);
}
