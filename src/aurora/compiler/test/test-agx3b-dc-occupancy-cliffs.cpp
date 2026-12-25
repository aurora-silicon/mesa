/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <array>
#include <vector>
#include "agx_test.h"
extern "C" {
#include "compiler/nir/nir_builder.h"
#include "agx_compile.h"
#include "agx_nir.h"
}

#include <gtest/gtest.h>

namespace {

static struct agx_device_key
make_dev(enum agx_chip chip)
{
   struct agx_device_key dev = {};
   agx_device_key_set_target(&dev, chip);
   return dev;
}

static unsigned
count_get_sr(agx_context *ctx, enum agx_sr sr)
{
   unsigned n = 0;
   agx_foreach_instr_global(ctx, I) {
      if (I->op == AGX_OPCODE_GET_SR && I->sr == sr)
         n++;
   }
   return n;
}

static void
build_cross_block_sr_remat_cfg(agx_builder *b, unsigned held_f32_count,
                               agx_index *imm_sr_out, agx_index *vol_sr_out)
{
   agx_context *ctx = b->shader;
   agx_block *entry = agx_start_block(ctx);
   agx_block *hot = agx_test_block(ctx);
   agx_block *tail = agx_test_block(ctx);

   agx_block_add_successor(entry, hot);
   agx_block_add_successor(hot, tail);

   b->cursor = agx_after_block(entry);
   agx_index base = agx_preload(b, agx_register(0, AGX_SIZE_64));
   agx_index sr_imm = agx_get_sr(b, 32, AGX_SR_THREAD_POSITION_IN_GRID_X);
   agx_index sr_vol = agx_get_sr(b, 32, AGX_SR_INPUT_SAMPLE_MASK);
   if (imm_sr_out)
      *imm_sr_out = sr_imm;
   if (vol_sr_out)
      *vol_sr_out = sr_vol;

   /* Hold live f32 loads across `hot` so `hot` exceeds the target cliff by
    * just 2-4 halves while `sr_imm` and `sr_vol` are live-through `hot`. */
   std::vector<agx_index> held;
   held.reserve(held_f32_count);
   for (unsigned i = 0; i < held_f32_count; ++i) {
      agx_index v = agx_temp(ctx, AGX_SIZE_32);
      agx_device_load_to(b, v, base, agx_immediate(i * 4), AGX_FORMAT_I32, 1, 0,
                         false);
      held.push_back(v);
   }
   agx_jmp_exec_any(b, hot);

   b->cursor = agx_after_block(hot);
   agx_index acc = agx_mov_imm(b, 32, 0);
   for (agx_index v : held)
      acc = agx_iadd(b, acc, v, 0);
   agx_jmp_exec_any(b, tail);

   b->cursor = agx_after_block(tail);
   agx_index res = agx_iadd(b, acc, sr_imm, 0);
   res = agx_iadd(b, res, sr_vol, 0);
   agx_device_store(b, res, base, agx_immediate(256), AGX_FORMAT_I32, 1, 0,
                    false);
   agx_stop(b);
}

static void
build_sub104_dc_compute_nir(nir_builder *b, unsigned nr_live,
                            unsigned nr_consts)
{
   b->shader->info.workgroup_size[0] = 32;
   b->shader->info.workgroup_size[1] = 1;
   b->shader->info.workgroup_size[2] = 1;

   nir_def *base_addr = agx_test_load_preamble(b, 1, 64, 0);
   nir_def *count = agx_test_load_preamble(b, 1, 32, 4);
   nir_def *tid = nir_channel(b, nir_load_local_invocation_id(b), 0);

   std::vector<nir_def *> live;
   live.reserve(nr_live);
   for (unsigned i = 0; i < nr_live; ++i) {
      nir_def *off = nir_imul_imm(b, nir_iadd_imm(b, tid, i * 17), 4);
      nir_def *ld =
         nir_load_global(b, 1, 32, nir_iadd(b, base_addr, nir_u2u64(b, off)));
      nir_intrinsic_set_align(nir_def_as_intrinsic(ld), 4, 0);
      live.push_back(ld);
   }

   std::vector<nir_def *> consts;
   consts.reserve(nr_consts);
   for (unsigned k = 0; k < nr_consts; ++k)
      consts.push_back(nir_imm_int(b, 0x3f800123u + k * 0x101u));

   nir_variable *acc_var =
      nir_local_variable_create(b->impl, glsl_float_type(), "acc");
   nir_variable *iter_var =
      nir_local_variable_create(b->impl, glsl_uint_type(), "i");
   nir_def *init_acc = nir_imm_float(b, 0.0f);
   for (unsigned k = 0; k < nr_consts; ++k)
      init_acc = nir_ffma(b, init_acc, consts[k], live[k % nr_live]);
   nir_store_var(b, acc_var, init_acc, 1);
   nir_store_var(b, iter_var, nir_imm_int(b, 0), 1);

   nir_push_loop(b);
   {
      nir_def *i = nir_load_var(b, iter_var);
      nir_push_if(b, nir_uge(b, i, count));
      nir_jump(b, nir_jump_break);
      nir_pop_if(b, NULL);

      nir_def *acc = nir_load_var(b, acc_var);
      nir_def *off = nir_imul_imm(b, nir_iadd(b, tid, i), 16);
      nir_def *vec =
         nir_load_global(b, 4, 32, nir_iadd(b, base_addr, nir_u2u64(b, off)));
      nir_intrinsic_set_align(nir_def_as_intrinsic(vec), 16, 0);
      nir_intrinsic_set_access(nir_def_as_intrinsic(vec), ACCESS_NON_WRITEABLE);
      nir_def *s0 = nir_fadd(b, nir_channel(b, vec, 0), nir_channel(b, vec, 1));
      nir_def *s1 = nir_fadd(b, nir_channel(b, vec, 2), nir_channel(b, vec, 3));
      acc = nir_fadd(b, acc, nir_fadd(b, s0, s1));
      for (unsigned k = 0; k < live.size(); ++k)
         acc = nir_ffma(b, acc, consts[k % nr_consts], live[k]);
      nir_store_var(b, acc_var, acc, 1);
      nir_store_var(b, iter_var, nir_iadd_imm(b, i, 1), 1);
   }
   nir_pop_loop(b, NULL);

   nir_def *res = nir_load_var(b, acc_var);
   for (unsigned k = 0; k < live.size(); ++k)
      res = nir_ffma(b, res, consts[k % nr_consts], live[k]);

   nir_def *dst =
      nir_iadd(b, base_addr, nir_u2u64(b, nir_imul_imm(b, tid, 4)));
   nir_intrinsic_instr *st = nir_store_global(b, res, dst);
   nir_intrinsic_set_align(st, 4, 0);
}

static void
build_sub104_dc_fragment_nir(nir_builder *b, unsigned nr_live,
                             unsigned nr_consts)
{
   nir_def *base_addr = agx_test_load_preamble(b, 1, 64, 0);
   nir_def *count = agx_test_load_preamble(b, 1, 32, 4);

   std::vector<nir_def *> live;
   live.reserve(nr_live);
   for (unsigned i = 0; i < nr_live; ++i) {
      nir_def *ld =
         nir_load_global(b, 1, 32, nir_iadd_imm(b, base_addr, 64 * i));
      nir_intrinsic_set_align(nir_def_as_intrinsic(ld), 4, 0);
      live.push_back(ld);
   }

   std::vector<nir_def *> consts;
   consts.reserve(nr_consts);
   for (unsigned k = 0; k < nr_consts; ++k)
      consts.push_back(nir_imm_int(b, 0x3f800123u + k * 0x101u));

   nir_variable *acc_var =
      nir_local_variable_create(b->impl, glsl_float_type(), "acc");
   nir_variable *iter_var =
      nir_local_variable_create(b->impl, glsl_uint_type(), "i");
   nir_def *init_acc = nir_imm_float(b, 0.0f);
   for (unsigned k = 0; k < nr_consts; ++k)
      init_acc = nir_ffma(b, init_acc, consts[k], live[k % nr_live]);
   nir_store_var(b, acc_var, init_acc, 1);
   nir_store_var(b, iter_var, nir_imm_int(b, 0), 1);

   nir_push_loop(b);
   {
      nir_def *i = nir_load_var(b, iter_var);
      nir_push_if(b, nir_uge(b, i, count));
      nir_jump(b, nir_jump_break);
      nir_pop_if(b, NULL);

      nir_def *acc = nir_load_var(b, acc_var);
      nir_def *off = nir_imul_imm(b, i, 16);
      nir_def *vec =
         nir_load_global(b, 4, 32, nir_iadd(b, base_addr, nir_u2u64(b, off)));
      nir_intrinsic_set_align(nir_def_as_intrinsic(vec), 16, 0);
      nir_intrinsic_set_access(nir_def_as_intrinsic(vec), ACCESS_NON_WRITEABLE);
      nir_def *s0 = nir_fadd(b, nir_channel(b, vec, 0), nir_channel(b, vec, 1));
      nir_def *s1 = nir_fadd(b, nir_channel(b, vec, 2), nir_channel(b, vec, 3));
      acc = nir_fadd(b, acc, nir_fadd(b, s0, s1));
      for (unsigned k = 0; k < live.size(); ++k)
         acc = nir_ffma(b, acc, consts[k % nr_consts], live[k]);
      nir_store_var(b, acc_var, acc, 1);
      nir_store_var(b, iter_var, nir_iadd_imm(b, i, 1), 1);
   }
   nir_pop_loop(b, NULL);

   nir_def *res = nir_load_var(b, acc_var);
   for (unsigned k = 0; k < live.size(); ++k)
      res = nir_ffma(b, res, consts[k % nr_consts], live[k]);

   nir_def *v = nir_f2f16(b, res);
   agx_test_store_local_pixel_agx(
      b, nir_vec4(b, v, v, v, v), nir_imm_intN_t(b, 0xff, 16),
      nir_undef(b, 2, 16), 0, 0xf, PIPE_FORMAT_R16_FLOAT);
   b->shader->info.outputs_written |= BITFIELD64_BIT(FRAG_RESULT_DATA0);
}

} // namespace

TEST(Agx3bDcOccupancyCliffs, TargetCapabilityAndNonDcInvariance)
{
   EXPECT_FALSE(agx_has_dynamic_caching_cliffs(NULL));

   /* 192-half AGX3B GPUs have sub-104 Dynamic Caching occupancy cliffs. */
   const enum agx_chip dc_chips[] = {
      AGX_CHIP_G15G,
      AGX_CHIP_G15S,
      AGX_CHIP_G16G,
      AGX_CHIP_G17P,
   };
   for (enum agx_chip chip : dc_chips) {
      struct agx_device_key dev = make_dev(chip);
      EXPECT_TRUE(agx_has_dynamic_caching_cliffs(&dev)) << "chip=" << chip;
   }

   /* Static-split (AGX2, AGX3D) and 252-half AGX3C keep the static table. */
   const enum agx_chip non_dc_chips[] = {
      AGX_CHIP_G13G,
      AGX_CHIP_G14G,
      AGX_CHIP_G17G,
      AGX_CHIP_G17S,
      AGX_CHIP_G18G,
   };
   for (enum agx_chip chip : non_dc_chips) {
      struct agx_device_key dev = make_dev(chip);
      EXPECT_FALSE(agx_has_dynamic_caching_cliffs(&dev)) << "chip=" << chip;
   }

   /* Even on a synthetic AGX3B key, emit_agx3d must disable DC cliffs. */
   struct agx_device_key agx3d_synth = {};
   agx3d_synth.encoding = AGX_ISA_ENCODING_AGX3B;
   agx3d_synth.chip = AGX_CHIP_G15S;
   agx3d_synth.emit_agx3d = true;
   EXPECT_FALSE(agx_has_dynamic_caching_cliffs(&agx3d_synth));
}

TEST(Agx3bDcOccupancyCliffs, TierTopPrevTierAndMonotonicRank)
{
   struct agx_device_key g15s = make_dev(AGX_CHIP_G15S);

   /* Exact tier top across every sub-104 DC cliff and static step above 104h. */
   struct TierExpect {
      unsigned regs;
      unsigned top;
      unsigned prev;
   };
   const TierExpect cases[] = {
      {0, 24, 0},     {1, 24, 0},     {24, 24, 0},
      {25, 40, 24},   {40, 40, 24},
      {41, 72, 40},   {72, 72, 40},
      {73, 104, 72},  {104, 104, 72},
      {105, 112, 104}, {112, 112, 104},
      {113, 128, 112}, {128, 128, 112},
      {129, 136, 128}, {136, 136, 128},
      {137, 144, 136}, {144, 144, 136},
      {145, 160, 144}, {160, 160, 144},
      {161, 184, 160}, {184, 184, 160},
      {185, 208, 184}, {192, 208, 184},
   };
   for (const TierExpect &c : cases) {
      EXPECT_EQ(agx_dc_occupancy_tier_top(&g15s, c.regs), c.top)
         << "regs=" << c.regs;
      EXPECT_EQ(agx_dc_prev_occupancy_tier_max(&g15s, c.regs), c.prev)
         << "regs=" << c.regs;
   }

   /* Monotonic occupancy rank: strictly drops at 24/40/72/104 and matches
    * agx_occupancy_for_register_count() everywhere above 104h. */
   const unsigned max_rank = agx_dc_max_occupancy_rank(&g15s);
   EXPECT_EQ(agx_dc_occupancy_rank(&g15s, 0), max_rank);
   EXPECT_EQ(agx_dc_occupancy_rank(&g15s, 24), max_rank);
   EXPECT_GT(agx_dc_occupancy_rank(&g15s, 24),
             agx_dc_occupancy_rank(&g15s, 25));
   EXPECT_EQ(agx_dc_occupancy_rank(&g15s, 25),
             agx_dc_occupancy_rank(&g15s, 40));
   EXPECT_GT(agx_dc_occupancy_rank(&g15s, 40),
             agx_dc_occupancy_rank(&g15s, 41));
   EXPECT_EQ(agx_dc_occupancy_rank(&g15s, 41),
             agx_dc_occupancy_rank(&g15s, 72));
   EXPECT_GT(agx_dc_occupancy_rank(&g15s, 72),
             agx_dc_occupancy_rank(&g15s, 73));
   EXPECT_EQ(agx_dc_occupancy_rank(&g15s, 73),
             agx_dc_occupancy_rank(&g15s, 104));
   EXPECT_GT(agx_dc_occupancy_rank(&g15s, 104),
             agx_dc_occupancy_rank(&g15s, 105));

   for (unsigned h = 1; h <= 256; ++h) {
      EXPECT_LE(agx_dc_occupancy_rank(&g15s, h),
                agx_dc_occupancy_rank(&g15s, h - 1))
         << "h=" << h;
      if (h > 104) {
         EXPECT_EQ(agx_dc_occupancy_rank(&g15s, h),
                   agx_occupancy_for_register_count(h).max_threads)
            << "h=" << h;
      }
   }

   /* Non-DC targets must match the static table at every register count. */
   const enum agx_chip non_dc[] = {AGX_CHIP_G13G, AGX_CHIP_G17S, AGX_CHIP_G18G};
   for (enum agx_chip chip : non_dc) {
      struct agx_device_key dev = make_dev(chip);
      for (unsigned h = 0; h <= 256; ++h) {
         const struct agx_occupancy occ = agx_occupancy_for_register_count(h);
         EXPECT_EQ(agx_dc_occupancy_tier_top(&dev, h), occ.max_registers)
            << "chip=" << chip << " h=" << h;
         EXPECT_EQ(agx_dc_occupancy_rank(&dev, h), occ.max_threads)
            << "chip=" << chip << " h=" << h;
         if (h <= 104) {
            EXPECT_EQ(agx_dc_prev_occupancy_tier_max(&dev, h), 0u)
               << "chip=" << chip << " h=" << h;
         }
      }
   }
}

TEST(Agx3bDcOccupancyCliffs, ImmutableSrRematScopedToSub104DcSplitTrial)
{
   /* Case 1: G15S compute_split_remat trial with target = 40 (< 104h).
    * Immutable invocation SR (THREAD_POSITION_IN_GRID_X) may be rematerialized
    * across the hot block to drop below 40h, while volatile subgroup SR
    * (ACTIVE_THREAD_INDEX_IN_SUBGROUP) must NEVER be rematerialized. */
   {
      void *mem = ralloc_context(NULL);
      agx_builder *tb = agx_test_builder(mem);
      agx_context *ctx = tb->shader;
      struct agx_shader_key key = {};
      struct agx_shader_info info = {};
      agx_device_key_set_target(&key.dev, AGX_CHIP_G15S);
      ctx->key = &key;
      ctx->out = &info;
      ctx->stage = MESA_SHADER_COMPUTE;
      ctx->nir = rzalloc(mem, nir_shader);
      ctx->nir->info.stage = MESA_SHADER_COMPUTE;
      ctx->nir->info.workgroup_size[0] = 64;
      ctx->nir->info.workgroup_size[1] = 1;
      ctx->nir->info.workgroup_size[2] = 1;
      ctx->compute_split_remat = true;
      ctx->occupancy_remat_cap = 40;

      /* base (4h) + 2 SRs (4h) + 17 f32s (34h) = 42h peak in `hot` (> 40h). */
      build_cross_block_sr_remat_cfg(tb, 17, NULL, NULL);
      agx_validate(ctx, "before sub-104 DC SR remat");

      EXPECT_TRUE(agx_remat_high_pressure_chains(ctx));
      agx_validate(ctx, "after sub-104 DC SR remat");

      EXPECT_EQ(count_get_sr(ctx, AGX_SR_THREAD_POSITION_IN_GRID_X), 2u);
      EXPECT_EQ(count_get_sr(ctx, AGX_SR_INPUT_SAMPLE_MASK), 1u);
      ralloc_free(mem);
   }

   /* Case 2: >=104h guard on G15S. When target >= 104h, immutable SRs must NOT
    * be cloned by the sub-104 DC path (prevents >104h regressions/spills). */
   {
      void *mem = ralloc_context(NULL);
      agx_builder *tb = agx_test_builder(mem);
      agx_context *ctx = tb->shader;
      struct agx_shader_key key = {};
      struct agx_shader_info info = {};
      agx_device_key_set_target(&key.dev, AGX_CHIP_G15S);
      ctx->key = &key;
      ctx->out = &info;
      ctx->stage = MESA_SHADER_COMPUTE;
      ctx->nir = rzalloc(mem, nir_shader);
      ctx->nir->info.stage = MESA_SHADER_COMPUTE;
      ctx->nir->info.workgroup_size[0] = 64;
      ctx->nir->info.workgroup_size[1] = 1;
      ctx->nir->info.workgroup_size[2] = 1;
      ctx->compute_split_remat = true;
      ctx->occupancy_remat_cap = 104;

      /* base (4h) + 2 SRs (4h) + 49 f32s (98h) = 106h peak (> 104h). */
      build_cross_block_sr_remat_cfg(tb, 49, NULL, NULL);
      agx_validate(ctx, "before >=104h SR remat guard");

      agx_remat_high_pressure_chains(ctx);
      agx_validate(ctx, "after >=104h SR remat guard");

      EXPECT_EQ(count_get_sr(ctx, AGX_SR_THREAD_POSITION_IN_GRID_X), 1u);
      EXPECT_EQ(count_get_sr(ctx, AGX_SR_INPUT_SAMPLE_MASK), 1u);
      ralloc_free(mem);
   }

   /* Case 3: Non-DC target (AGX3C / M5 G17S) must NOT trigger sub-104 SR remat. */
   {
      void *mem = ralloc_context(NULL);
      agx_builder *tb = agx_test_builder(mem);
      agx_context *ctx = tb->shader;
      struct agx_shader_key key = {};
      struct agx_shader_info info = {};
      agx_device_key_set_target(&key.dev, AGX_CHIP_G17S);
      ctx->key = &key;
      ctx->out = &info;
      ctx->stage = MESA_SHADER_COMPUTE;
      ctx->nir = rzalloc(mem, nir_shader);
      ctx->nir->info.stage = MESA_SHADER_COMPUTE;
      ctx->nir->info.workgroup_size[0] = 64;
      ctx->nir->info.workgroup_size[1] = 1;
      ctx->nir->info.workgroup_size[2] = 1;
      ctx->compute_split_remat = true;
      ctx->occupancy_remat_cap = 40;

      build_cross_block_sr_remat_cfg(tb, 17, NULL, NULL);
      agx_validate(ctx, "before non-DC SR remat guard");

      agx_remat_high_pressure_chains(ctx);
      agx_validate(ctx, "after non-DC SR remat guard");

      EXPECT_EQ(count_get_sr(ctx, AGX_SR_THREAD_POSITION_IN_GRID_X), 1u);
      EXPECT_EQ(count_get_sr(ctx, AGX_SR_INPUT_SAMPLE_MASK), 1u);
      ralloc_free(mem);
   }
}

TEST(Agx3bDcOccupancyCliffs, RaLicmCapPreservesSub104DcCliff)
{
   auto run_loop_ra = [](enum agx_chip chip, unsigned *nr_gprs_out) {
      void *mem = ralloc_context(NULL);
      agx_builder *tb = agx_test_builder(mem);
      agx_context *ctx = tb->shader;
      struct agx_shader_key key = {};
      struct agx_shader_info info = {};
      agx_device_key_set_target(&key.dev, chip);
      ctx->key = &key;
      ctx->out = &info;
      ctx->stage = MESA_SHADER_COMPUTE;
      ctx->nir = rzalloc(mem, nir_shader);
      ctx->nir->info.stage = MESA_SHADER_COMPUTE;
      ctx->nir->info.workgroup_size[0] = 64;
      ctx->nir->info.workgroup_size[1] = 1;
      ctx->nir->info.workgroup_size[2] = 1;

      agx_block *entry = agx_start_block(ctx);
      agx_block *body = agx_test_block(ctx);
      body->loop_header = true;
      agx_block *latch = agx_test_block(ctx);
      agx_block *exit = agx_test_block(ctx);
      agx_block_add_successor(entry, body);
      agx_block_add_successor(body, latch);
      agx_block_add_successor(latch, body);
      agx_block_add_successor(body, exit);

      tb->cursor = agx_after_block(entry);
      agx_index base = agx_preload(tb, agx_register(0, AGX_SIZE_64));
      agx_index a = agx_preload(tb, agx_register(4, AGX_SIZE_32));
      agx_index b_in = agx_preload(tb, agx_register(6, AGX_SIZE_32));
      std::vector<agx_index> held;
      /* base(4h) + a(2h) + b_in(2h) + 14*f32(28h) = 36h; inside the loop we
       * also need `acc`(2h) + 1 loop-invariant value(2h) = 40h. Hoisting two
       * loop-invariant values out of the loop would cross 40h -> 42h. */
      for (unsigned i = 0; i < 14; ++i) {
         agx_index v = agx_temp(ctx, AGX_SIZE_32);
         agx_device_load_to(tb, v, base, agx_immediate(i * 4), AGX_FORMAT_I32,
                            1, 0, false);
         held.push_back(v);
      }
      agx_jmp_exec_any(tb, body);

      tb->cursor = agx_after_block(body);
      agx_index inv1 = agx_iadd(tb, a, b_in, 0);
      agx_index inv2 = agx_xor(tb, a, b_in);
      agx_index inv3 = agx_iadd(tb, inv1, inv2, 0);
      agx_index acc = agx_iadd(tb, inv3, held[0], 0);
      for (unsigned i = 1; i < held.size(); ++i)
         acc = agx_iadd(tb, acc, held[i], 0);
      agx_device_store(tb, acc, base, agx_immediate(256), AGX_FORMAT_I32, 1, 0,
                       false);
      agx_jmp_exec_any(tb, latch);

      tb->cursor = agx_after_block(latch);
      agx_jmp_exec_any(tb, body);

      tb->cursor = agx_after_block(exit);
      agx_stop(tb);

      agx_validate(ctx, "before DC RA LICM test");
      agx_ra(ctx);
      *nr_gprs_out = ctx->max_reg + 1;
      EXPECT_EQ(info.stats.spills, 0u);
      ralloc_free(mem);
   };

   unsigned g15s_gprs = 0;
   unsigned g17s_gprs = 0;
   run_loop_ra(AGX_CHIP_G15S, &g15s_gprs);
   run_loop_ra(AGX_CHIP_G17S, &g17s_gprs);

   /* On G15S, the sub-104 DC LICM/CSE ceiling keeps allocation inside the
    * 40-half cliff rather than hoisting across 40h into 42-44h. */
   EXPECT_LE(g15s_gprs, 40u);
   EXPECT_GT(g17s_gprs, 0u);
}

TEST(Agx3bDcOccupancyCliffs, ComputeShaderLiftsSub104DcCliffZeroSpills)
{
   auto compile = [](enum agx_chip chip, unsigned nr_live, unsigned nr_consts,
                     struct agx_shader_info *info_out) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "agx3b_dc_cs");
      build_sub104_dc_compute_nir(&b, nr_live, nr_consts);
      agx_preprocess_nir(b.shader);

      agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, chip);
      key.no_preamble = true;
      key.reserved_preamble = 16;

      agx_shader_part part = {};
      bool ok = agx_compile_shader_nir(b.shader, &key, &part);
      *info_out = part.info;
      free(part.binary);
      ralloc_free(b.shader);
      return ok;
   };

   /* 24-half cliff: compact straight-line compute shader with 6 non-minifloat
    * constants held across 4 global loads sits above 24h without DC cliffs;
    * G15S lifts it cleanly to <= 24h with zero spills. */
   auto compile_compact_24 = [](enum agx_chip chip,
                                struct agx_shader_info *info_out) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "agx3b_dc_cs24");
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *base_addr = agx_test_load_preamble(&b, 1, 64, 0);
      nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);

      nir_def *consts[6];
      for (unsigned k = 0; k < ARRAY_SIZE(consts); ++k)
         consts[k] = nir_imm_int(&b, 0x3f800123u + k * 0x101u);

      nir_def *loads[4];
      for (unsigned i = 0; i < ARRAY_SIZE(loads); ++i) {
         nir_def *off = nir_imul_imm(&b, nir_iadd_imm(&b, tid, i * 17), 4);
         loads[i] = nir_load_global(
            &b, 1, 32, nir_iadd(&b, base_addr, nir_u2u64(&b, off)));
         nir_intrinsic_set_align(nir_def_as_intrinsic(loads[i]), 4, 0);
      }

      nir_def *acc = nir_imm_float(&b, 0.0f);
      for (unsigned k = 0; k < ARRAY_SIZE(consts); ++k)
         acc = nir_ffma(&b, acc, consts[k], loads[k % ARRAY_SIZE(loads)]);
      for (unsigned k = 0; k < ARRAY_SIZE(consts); ++k)
         acc = nir_ffma(&b, acc, consts[k], loads[(k + 1) % ARRAY_SIZE(loads)]);

      nir_def *dst =
         nir_iadd(&b, base_addr, nir_u2u64(&b, nir_imul_imm(&b, tid, 4)));
      nir_intrinsic_instr *st = nir_store_global(&b, acc, dst);
      nir_intrinsic_set_align(st, 4, 0);

      agx_preprocess_nir(b.shader);
      agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, chip);
      key.no_preamble = true;
      key.reserved_preamble = 16;

      agx_shader_part part = {};
      bool ok = agx_compile_shader_nir(b.shader, &key, &part);
      *info_out = part.info;
      free(part.binary);
      ralloc_free(b.shader);
      return ok;
   };

   struct agx_shader_info g15s_24 = {}, g17s_24 = {}, g18g_24 = {};
   ASSERT_TRUE(compile_compact_24(AGX_CHIP_G15S, &g15s_24));
   ASSERT_TRUE(compile_compact_24(AGX_CHIP_G17S, &g17s_24));
   ASSERT_TRUE(compile_compact_24(AGX_CHIP_G18G, &g18g_24));
   EXPECT_EQ(g15s_24.stats.spills, 0u);
   EXPECT_EQ(g15s_24.scratch_size, 0u);
   EXPECT_LE(g15s_24.nr_gprs, 24u);
   EXPECT_EQ(g17s_24.stats.spills, 0u);
   EXPECT_EQ(g18g_24.stats.spills, 0u);

   /* 40-half cliff: 4 live f32s + 8 non-minifloat constants sits above 40h on
    * non-DC targets; G15S lifts it cleanly to <= 40h with zero spills. */
   struct agx_shader_info g15s_40 = {}, g17s_40 = {}, g18g_40 = {};
   ASSERT_TRUE(compile(AGX_CHIP_G15S, 4, 8, &g15s_40));
   ASSERT_TRUE(compile(AGX_CHIP_G17S, 4, 8, &g17s_40));
   ASSERT_TRUE(compile(AGX_CHIP_G18G, 4, 8, &g18g_40));

   EXPECT_EQ(g15s_40.stats.spills, 0u);
   EXPECT_EQ(g15s_40.stats.fills, 0u);
   EXPECT_EQ(g15s_40.scratch_size, 0u);
   EXPECT_LE(g15s_40.nr_gprs, 40u);
   EXPECT_GT(g17s_40.nr_gprs, 40u);
   EXPECT_EQ(g17s_40.stats.spills, 0u);
   EXPECT_EQ(g18g_40.stats.spills, 0u);

   /* 72-half cliff: 22 live f32s + 8 non-minifloat constants sits above 72h on
    * non-DC targets; G15S lifts it cleanly to <= 72h with zero spills. */
   struct agx_shader_info g15s_72 = {}, g17s_72 = {}, g18g_72 = {};
   ASSERT_TRUE(compile(AGX_CHIP_G15S, 22, 8, &g15s_72));
   ASSERT_TRUE(compile(AGX_CHIP_G17S, 22, 8, &g17s_72));
   ASSERT_TRUE(compile(AGX_CHIP_G18G, 22, 8, &g18g_72));

   EXPECT_EQ(g15s_72.stats.spills, 0u);
   EXPECT_EQ(g15s_72.stats.fills, 0u);
   EXPECT_EQ(g15s_72.scratch_size, 0u);
   EXPECT_LE(g15s_72.nr_gprs, 72u);
   EXPECT_GT(g17s_72.nr_gprs, 72u);
   EXPECT_EQ(g17s_72.stats.spills, 0u);
   EXPECT_EQ(g18g_72.stats.spills, 0u);

   /* Above-104h guard: high-register compute shader (>104h) must compile with
    * zero spills across G15S/G17S/G18G without sub-104 DC clamping interference. */
   struct agx_shader_info g15s_hi = {}, g17s_hi = {}, g18g_hi = {};
   ASSERT_TRUE(compile(AGX_CHIP_G15S, 48, 8, &g15s_hi));
   ASSERT_TRUE(compile(AGX_CHIP_G17S, 48, 8, &g17s_hi));
   ASSERT_TRUE(compile(AGX_CHIP_G18G, 48, 8, &g18g_hi));
   EXPECT_GT(g15s_hi.nr_gprs, 104u);
   EXPECT_EQ(g15s_hi.stats.spills, 0u);
   EXPECT_EQ(g15s_hi.scratch_size, 0u);
   EXPECT_EQ(g17s_hi.stats.spills, 0u);
   EXPECT_EQ(g18g_hi.stats.spills, 0u);
}

TEST(Agx3bDcOccupancyCliffs, FragmentShaderLiftsSub104DcCliffZeroSpills)
{
   auto compile = [](enum agx_chip chip, unsigned nr_live, unsigned nr_consts,
                     struct agx_shader_info *info_out) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "agx3b_dc_fs");
      build_sub104_dc_fragment_nir(&b, nr_live, nr_consts);
      agx_preprocess_nir(b.shader);

      agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, chip);
      key.no_preamble = true;
      key.reserved_preamble = 16;
      key.fs.nr_samples = 1;
      BITSET_SET(key.g17p_tile_partitions, 0);

      agx_shader_part part = {};
      bool ok = agx_compile_shader_nir(b.shader, &key, &part);
      *info_out = part.info;
      free(part.binary);
      ralloc_free(b.shader);
      return ok;
   };

   /* 40-half cliff on fragment shader */
   struct agx_shader_info g15s_40 = {}, g17s_40 = {}, g18g_40 = {};
   ASSERT_TRUE(compile(AGX_CHIP_G15S, 4, 8, &g15s_40));
   ASSERT_TRUE(compile(AGX_CHIP_G17S, 4, 8, &g17s_40));
   ASSERT_TRUE(compile(AGX_CHIP_G18G, 4, 8, &g18g_40));
   EXPECT_EQ(g15s_40.stats.spills, 0u);
   EXPECT_EQ(g15s_40.scratch_size, 0u);
   EXPECT_LE(g15s_40.nr_gprs, 40u);
   EXPECT_GT(g17s_40.nr_gprs, 40u);
   EXPECT_EQ(g17s_40.stats.spills, 0u);
   EXPECT_EQ(g18g_40.stats.spills, 0u);

   /* 72-half cliff on fragment shader */
   struct agx_shader_info g15s = {}, g17s = {}, g18g = {};
   ASSERT_TRUE(compile(AGX_CHIP_G15S, 22, 8, &g15s));
   ASSERT_TRUE(compile(AGX_CHIP_G17S, 22, 8, &g17s));
   ASSERT_TRUE(compile(AGX_CHIP_G18G, 22, 8, &g18g));

   EXPECT_EQ(g15s.stats.spills, 0u);
   EXPECT_EQ(g15s.stats.fills, 0u);
   EXPECT_EQ(g15s.scratch_size, 0u);
   EXPECT_LE(g15s.nr_gprs, 72u);
   EXPECT_GT(g17s.nr_gprs, 72u);

   EXPECT_EQ(g17s.stats.spills, 0u);
   EXPECT_EQ(g18g.stats.spills, 0u);
}

TEST(Agx3bDcOccupancyCliffs, FragmentAbove104PreservesNonDcSchedule)
{
   /* Regression test for >104h invariance: a fragment shader whose
    * occupancy_remat_cap is >= 104h must NOT activate sub-104 DC clamping in
    * agx_ilp_schedule(). */
   auto run_frag_ilp = [](unsigned occ_cap) {
      void *mem = ralloc_context(NULL);
      agx_builder *tb = agx_test_builder(mem);
      agx_context *ctx = tb->shader;
      struct agx_shader_key key = {};
      struct agx_shader_info info = {};
      agx_device_key_set_target(&key.dev, AGX_CHIP_G15S);
      ctx->key = &key;
      ctx->out = &info;
      ctx->stage = MESA_SHADER_FRAGMENT;
      ctx->nir = rzalloc(mem, nir_shader);
      ctx->nir->info.stage = MESA_SHADER_FRAGMENT;
      ctx->occupancy_remat_cap = occ_cap;

      agx_block *b0 = agx_start_block(ctx);
      tb->cursor = agx_after_block(b0);
      agx_index base = agx_preload(tb, agx_register(0, AGX_SIZE_64));
      std::vector<agx_index> vals;
      /* 52 independent f32 loads -> >104h and <= 112h demand. */
      for (unsigned i = 0; i < 52; ++i) {
         agx_index v = agx_temp(ctx, AGX_SIZE_32);
         agx_device_load_to(tb, v, base, agx_immediate(i * 4), AGX_FORMAT_I32,
                            1, 0, false);
         vals.push_back(v);
      }
      agx_index acc = agx_mov_imm(tb, 32, 0);
      for (agx_index v : vals)
         acc = agx_iadd(tb, acc, v, 0);
      agx_device_store(tb, acc, base, agx_immediate(512), AGX_FORMAT_I32, 1, 0,
                       false);
      agx_stop(tb);

      agx_validate(ctx, "before >104h frag ILP test");
      agx_ilp_schedule(ctx);
      agx_validate(ctx, "after >104h frag ILP test");

      const unsigned demand = agx_calc_register_demand(ctx, false);
      ralloc_free(mem);
      return demand;
   };

   const unsigned base_demand = run_frag_ilp(0);
   const unsigned cap112_demand = run_frag_ilp(112);
   /* Cap >= 104h must not accidentally clamp into a sub-104 DC tier. */
   EXPECT_GT(base_demand, 104u);
   EXPECT_EQ(cap112_demand, base_demand);
}
