/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "agx_test.h"
#include "agx_test_check.h"
extern "C" {
#include "agx_debug.h"
}

#include <gtest/gtest.h>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

struct sample_shader {
   void *mem;
   agx_shader_key key;
   agx_builder *b;
   agx_block *entry;
   agx_block *body;
};

static void
sample_shader_init(sample_shader *s, enum agx_isa_encoding enc,
                   enum agx_chip chip, bool emit_agx3d = false)
{
   s->mem = ralloc_context(NULL);
   s->key = {};
   s->key.dev.encoding = enc;
   s->key.dev.chip = chip;
   s->key.dev.emit_agx3d = emit_agx3d;
   s->key.has_scratch = true;
   s->key.optional_spills = true;
   s->b = agx_test_builder(s->mem);
   s->b->shader->key = &s->key;
   s->b->shader->out = rzalloc(s->mem, agx_shader_info);
   s->b->shader->stage = MESA_SHADER_COMPUTE;
   s->b->shader->nir = rzalloc(s->mem, nir_shader);
   s->b->shader->nir->info.stage = MESA_SHADER_COMPUTE;
   s->b->shader->nir->info.workgroup_size[0] = 8;
   s->b->shader->nir->info.workgroup_size[1] = 8;
   s->b->shader->nir->info.workgroup_size[2] = 1;
   s->entry = agx_start_block(s->b->shader);
   s->body = agx_test_block(s->b->shader);
   agx_block_add_successor(s->entry, s->body);
}

/* Measure peak simultaneously unconsumed texture ops in a single block,
 * tracking through SPLIT renames to the first real ALU consumer. */
static unsigned
measure_max_inflight_samples(agx_block *blk)
{
   std::unordered_map<unsigned, unsigned> ssa_to_tex;
   std::unordered_set<unsigned> active;
   unsigned next_id = 1;
   unsigned max_inflight = 0;

   agx_foreach_instr_in_block(blk, I) {
      if (I->op == AGX_OPCODE_TEXTURE_LOAD ||
          I->op == AGX_OPCODE_TEXTURE_SAMPLE ||
          I->op == AGX_OPCODE_IMAGE_LOAD) {
         const unsigned id = next_id++;
         active.insert(id);
         if (active.size() > max_inflight)
            max_inflight = active.size();
         agx_foreach_ssa_dest(I, d)
            ssa_to_tex[I->dest[d].value] = id;
      } else if (I->op == AGX_OPCODE_SPLIT &&
                 I->src[0].type == AGX_INDEX_NORMAL) {
         auto it = ssa_to_tex.find(I->src[0].value);
         if (it != ssa_to_tex.end()) {
            const unsigned id = it->second;
            agx_foreach_ssa_dest(I, d)
               ssa_to_tex[I->dest[d].value] = id;
         }
      } else {
         agx_foreach_ssa_src(I, si) {
            auto it = ssa_to_tex.find(I->src[si].value);
            if (it != ssa_to_tex.end())
               active.erase(it->second);
         }
      }
   }
   return max_inflight;
}

static void
emit_multi_tex_block(sample_shader *s, unsigned nr_tex, unsigned nr_live_through)
{
   agx_builder *b = s->b;
   b->cursor = agx_after_block(s->entry);

   agx_index base_x = agx_preload(b, agx_register(2, AGX_SIZE_32));
   agx_index base_y = agx_preload(b, agx_register(4, AGX_SIZE_32));

   /* Build non-rematerializable live-in values in the entry block so body->live_in
    * holds true register pressure that agx_ra() cannot collapse via mov_imm remat. */
   std::vector<agx_index> live;
   live.reserve(nr_live_through);
   agx_index seed = agx_fadd(b, base_x, base_y);
   for (unsigned i = 0; i < nr_live_through; ++i) {
      seed = agx_fadd(b, seed, (i & 1u) ? base_y : base_x);
      live.push_back(seed);
   }
   agx_index acc = agx_fadd(b, base_x, base_y);

   b->cursor = agx_after_block(s->body);
   for (unsigned i = 0; i < nr_tex; ++i) {
      agx_index cx = agx_iadd(b, base_x, agx_immediate(i), 0);
      agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
      agx_instr *col = agx_collect_to(b, coords, 2);
      col->src[0] = cx;
      col->src[1] = base_y;

      agx_index tex = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
      agx_texture_load_to(b, tex, coords, agx_immediate(0), agx_immediate(0),
                          agx_uniform(8, AGX_SIZE_64), agx_immediate(0),
                          agx_null(), AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN, 0xf,
                          false, false);

      agx_instr *sp = agx_split(b, 4, tex);
      for (unsigned c = 0; c < 4; ++c)
         sp->dest[c] = agx_temp(b->shader, AGX_SIZE_32);

      agx_index s0 = agx_fadd(b, sp->dest[0], sp->dest[1]);
      agx_index s1 = agx_fadd(b, sp->dest[2], sp->dest[3]);
      acc = agx_ffma(b, s0, s1, acc);
   }

   for (agx_index v : live)
      acc = agx_fadd(b, acc, v);

   agx_unit_test(b, acc);
}

/* Straight-line multi-sample compute blocks on both AGX3B and AGX3C must
 * keep simultaneously in-flight texture fetches bounded to <= 6 while still
 * overlapping multiple fetches, protect the bounded schedule from later
 * uncapped agx_hoist_loads(), and stay at 1024 threads (<= 104 halves) with
 * zero spills. */
TEST(Agx3ComputeInflightSamples, StraightLineMultiSampleBoundedInFlight)
{
   const struct {
      enum agx_isa_encoding enc;
      enum agx_chip chip;
   } targets[] = {
      {AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P},
      {AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17S},
   };

   for (const auto &t : targets) {
      SCOPED_TRACE(t.chip);
      sample_shader s;
      sample_shader_init(&s, t.enc, t.chip);
      emit_multi_tex_block(&s, 14, 10);

      agx_context *ctx = s.b->shader;
      agx_ilp_schedule(ctx);
      agx_validate(ctx, "bounded compute samples ilp");

      const unsigned maxf = measure_max_inflight_samples(s.body);
      EXPECT_GE(maxf, 3u);
      EXPECT_LE(maxf, 6u);
      EXPECT_TRUE(s.body->no_hoist_tex);

      /* Uncapped agx_hoist_loads() must not re-inflate the bounded window. */
      ctx->m5_hoist_window = 64;
      EXPECT_FALSE(agx_hoist_loads(ctx));
      EXPECT_EQ(measure_max_inflight_samples(s.body), maxf);

      agx_ra(ctx);
      EXPECT_FALSE(ctx->ra_failed);
      EXPECT_EQ(ctx->out->stats.spills, 0u);
      EXPECT_LE(ctx->max_reg + 1u, 104u);
      EXPECT_EQ(agx_occupancy_for_register_count(ctx->max_reg + 1u).max_threads,
                1024u);
      ralloc_free(s.mem);
   }
}

/* Dense multi-sample compute shader on AGX3C under AGX_SAMPLED_CAP_DENSE
 * (136 halves) must stay within the 136-half dense tier with zero spills and
 * overlapped texture loads instead of hoisting 10+ fetches and overflowing
 * the dense register cap. */
TEST(Agx3ComputeInflightSamples, DenseCapRespectedWithoutOverflow)
{
   sample_shader s;
   sample_shader_init(&s, AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17S);
   /* 44 live-in f32 values (88h) + base/acc/tex -> ~110h baseline peak,
    * requiring a bounded step into <= 136h without overflowing the dense cap. */
   emit_multi_tex_block(&s, 16, 44);

   agx_context *ctx = s.b->shader;
   ctx->sampled_cap_level = AGX_SAMPLED_CAP_DENSE;

   agx_ilp_schedule(ctx);
   agx_validate(ctx, "dense compute samples ilp");

   const unsigned maxf = measure_max_inflight_samples(s.body);
   EXPECT_GE(maxf, 2u);
   EXPECT_LE(maxf, 6u);

   agx_ra(ctx);
   EXPECT_FALSE(ctx->ra_failed);
   EXPECT_EQ(ctx->out->stats.spills, 0u);
   EXPECT_LE(ctx->max_reg + 1u, 136u);
   EXPECT_GE(agx_occupancy_for_register_count(ctx->max_reg + 1u).max_threads,
             768u);
   ralloc_free(s.mem);
}

/* Explicit occupancy_remat_cap in AGX_M5_SAMPLE_SCHED_DEFAULT mode must cap
 * straight-line compute sample hoisting to <= occupancy_remat_cap while
 * preserving multi-sample overlap and zero spills. */
TEST(Agx3ComputeInflightSamples, OccupancyRematCapRespectedInDefaultMode)
{
   for (const auto &t : std::vector<std::pair<agx_isa_encoding, agx_chip>>{
           {AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P},
           {AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17S}}) {
      SCOPED_TRACE(t.second);
      sample_shader s;
      sample_shader_init(&s, t.first, t.second);
      /* 34 live-in f32 values (68h) + base/acc/tex -> ~90h baseline peak,
       * leaving room for >= 2 in-flight vec4 fetches inside 112h. */
      emit_multi_tex_block(&s, 14, 34);

      agx_context *ctx = s.b->shader;
      ctx->sample_sched_mode = agx_context::AGX_M5_SAMPLE_SCHED_DEFAULT;
      ctx->occupancy_remat_cap = 112;

      agx_ilp_schedule(ctx);
      agx_validate(ctx, "remat cap compute samples ilp");

      const unsigned maxf = measure_max_inflight_samples(s.body);
      EXPECT_GE(maxf, 2u);
      EXPECT_LE(maxf, 6u);

      agx_ra(ctx);
      EXPECT_FALSE(ctx->ra_failed);
      EXPECT_EQ(ctx->out->stats.spills, 0u);
      EXPECT_LE(ctx->max_reg + 1u, 112u);
      ralloc_free(s.mem);
   }
}

/* When baseline live-through pressure fills the 104-half tier, straight-line
 * tier-stepping steps up minimally (<= 128 halves) rather than blowing 10+
 * samples in flight across multiple tiers. */
TEST(Agx3ComputeInflightSamples, MinimalTierStepWhenCurrentTierFull)
{
   sample_shader s;
   sample_shader_init(&s, AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P);
   /* 42 live-in f32 values (84h) + base/acc/tex -> ~106h baseline peak
    * (inside the 112-half tier with < 8h headroom), requiring a minimal
    * tier step to <= 128 halves rather than unbounded multi-tier inflation. */
   emit_multi_tex_block(&s, 14, 42);

   agx_context *ctx = s.b->shader;
   agx_ilp_schedule(ctx);
   agx_validate(ctx, "minimal tier step ilp");

   const unsigned maxf = measure_max_inflight_samples(s.body);
   EXPECT_GE(maxf, 2u);
   EXPECT_LE(maxf, 6u);

   agx_ra(ctx);
   EXPECT_FALSE(ctx->ra_failed);
   EXPECT_EQ(ctx->out->stats.spills, 0u);
   EXPECT_LE(ctx->max_reg + 1u, 128u);
   EXPECT_GE(agx_occupancy_for_register_count(ctx->max_reg + 1u).max_threads,
             832u);
   ralloc_free(s.mem);
}

/* Negative controls: ray-traversal shaders and AGX3D (emit_agx3d) shaders are
 * excluded from the bounded compute sample ladder and keep their existing
 * schedule flags untouched. */
TEST(Agx3ComputeInflightSamples, NegativeControlsSkipTraversalAndAgx3d)
{
   /* Case 1: uses_ray_traversal == true. */
   {
      sample_shader s;
      sample_shader_init(&s, AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17S);
      s.b->shader->out->uses_ray_traversal = true;
      emit_multi_tex_block(&s, 10, 8);

      agx_ilp_schedule(s.b->shader);
      agx_validate(s.b->shader, "traversal control");
      EXPECT_FALSE(s.body->no_hoist_tex);
      ralloc_free(s.mem);
   }

   /* Case 2: emit_agx3d == true. */
   {
      sample_shader s;
      sample_shader_init(&s, AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G18G, true);
      emit_multi_tex_block(&s, 10, 8);

      agx_ilp_schedule(s.b->shader);
      agx_validate(s.b->shader, "agx3d control");
      EXPECT_FALSE(s.body->no_hoist_tex);
      ralloc_free(s.mem);
   }
}

} // namespace
