/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <algorithm>
#include <chrono>
#include <random>
#include <vector>
#include <gtest/gtest.h>
#include "agx_builder.h"
#include "agx_compiler.h"
#include "agx_test.h"

static unsigned
count_waits_before(agx_block *block, agx_instr *stop)
{
   unsigned waits = 0;
   agx_foreach_instr_in_block(block, I) {
      if (I == stop)
         break;
      if (I->op == AGX_OPCODE_WAIT)
         waits++;
   }
   return waits;
}

class InsertWaits : public testing::Test {
 protected:
   InsertWaits() { mem_ctx = ralloc_context(NULL); }
   ~InsertWaits() { ralloc_free(mem_ctx); }
   void *mem_ctx;
};

TEST_F(InsertWaits, ReorderableDeviceLoadStaysInFlightAcrossThreadgroupBarrier)
{
   agx_builder *b = agx_test_builder(mem_ctx);
   agx_block *blk = agx_start_block(b->shader);

   agx_index addr = agx_register(0, AGX_SIZE_64);
   agx_index off = agx_register(4, AGX_SIZE_32);
   agx_index dst = agx_register(6, AGX_SIZE_32);
   agx_index sum = agx_register(8, AGX_SIZE_32);

   agx_instr *ld =
      agx_device_load_to(b, dst, addr, off, AGX_FORMAT_I32, 0x1, 0, 0);
   ld->memory_can_reorder = true;
   agx_instr *barrier = agx_threadgroup_barrier(b);
   agx_instr *use = agx_iadd_to(b, sum, dst, off, 0);

   agx_insert_waits(b->shader);

   EXPECT_EQ(count_waits_before(blk, barrier), 0u);
   EXPECT_EQ(count_waits_before(blk, use), 1u);
}

TEST_F(InsertWaits, NonReorderableDeviceLoadDrainsAtThreadgroupBarrier)
{
   agx_builder *b = agx_test_builder(mem_ctx);
   agx_block *blk = agx_start_block(b->shader);

   agx_index addr = agx_register(0, AGX_SIZE_64);
   agx_index off = agx_register(4, AGX_SIZE_32);
   agx_index dst = agx_register(6, AGX_SIZE_32);
   agx_index sum = agx_register(8, AGX_SIZE_32);

   agx_instr *ld =
      agx_device_load_to(b, dst, addr, off, AGX_FORMAT_I32, 0x1, 0, 0);
   ld->memory_can_reorder = false;
   agx_instr *barrier = agx_threadgroup_barrier(b);
   agx_instr *use = agx_iadd_to(b, sum, dst, off, 0);

   agx_insert_waits(b->shader);

   EXPECT_EQ(count_waits_before(blk, barrier), 1u);
   EXPECT_EQ(count_waits_before(blk, use), 1u);
}

TEST_F(InsertWaits, ReorderableDeviceLoadDrainsAtMemoryBarrier)
{
   agx_builder *b = agx_test_builder(mem_ctx);
   agx_block *blk = agx_start_block(b->shader);

   agx_index addr = agx_register(0, AGX_SIZE_64);
   agx_index off = agx_register(4, AGX_SIZE_32);
   agx_index dst = agx_register(6, AGX_SIZE_32);
   agx_index sum = agx_register(8, AGX_SIZE_32);

   agx_instr *ld =
      agx_device_load_to(b, dst, addr, off, AGX_FORMAT_I32, 0x1, 0, 0);
   ld->memory_can_reorder = true;
   agx_instr *barrier = agx_memory_barrier(b);
   agx_instr *use = agx_iadd_to(b, sum, dst, off, 0);

   agx_insert_waits(b->shader);

   EXPECT_EQ(count_waits_before(blk, barrier), 1u);
   EXPECT_EQ(count_waits_before(blk, use), 1u);
}

static agx_instr *
emit_reg_load(agx_builder *b, unsigned reg_16)
{
   return agx_device_load_to(b, agx_register(reg_16, AGX_SIZE_32),
                             agx_uniform(0, AGX_SIZE_64), agx_immediate(0),
                             AGX_FORMAT_I32, 1, 0, false);
}

static unsigned
count_waits_before_first_alu(agx_block *blk)
{
   unsigned waits = 0;
   agx_foreach_instr_in_block(blk, I) {
      if (I->op == AGX_OPCODE_WAIT)
         waits++;
      else if (I->op != AGX_OPCODE_DEVICE_LOAD)
         break;
   }
   return waits;
}

TEST_F(InsertWaits, SmartWaitsAvoidsMidBurstOverflowOnG14X)
{
   auto build_case = [&](enum agx_chip chip, mesa_shader_stage stage) {
      agx_builder *b = agx_test_builder(mem_ctx);
      b->shader->stage = stage;
      struct agx_shader_key *key = rzalloc(mem_ctx, struct agx_shader_key);
      key->dev.chip = chip;
      b->shader->key = key;

      emit_reg_load(b, 0);
      for (unsigned i = 0; i < 8; ++i)
         emit_reg_load(b, 2 + 2 * i);
      emit_reg_load(b, 18);
      emit_reg_load(b, 20);

      agx_iadd_to(b, agx_register(30, AGX_SIZE_32),
                  agx_register(0, AGX_SIZE_32), agx_register(18, AGX_SIZE_32), 0);
      agx_iadd_to(b, agx_register(32, AGX_SIZE_32),
                  agx_register(30, AGX_SIZE_32), agx_register(20, AGX_SIZE_32), 0);

      for (unsigned i = 0; i < 70; ++i) {
         agx_iadd_to(b, agx_register(34, AGX_SIZE_32),
                     agx_register(34, AGX_SIZE_32), agx_immediate(1), 0);
      }

      for (unsigned i = 0; i < 8; ++i) {
         agx_iadd_to(b, agx_register(34, AGX_SIZE_32),
                     agx_register(34, AGX_SIZE_32),
                     agx_register(2 + 2 * i, AGX_SIZE_32), 0);
      }

      agx_insert_waits(b->shader);
      return b->shader;
   };

   agx_context *g13g = build_case(AGX_CHIP_G13G, MESA_SHADER_COMPUTE);
   agx_context *g13x = build_case(AGX_CHIP_G13X, MESA_SHADER_COMPUTE);
   agx_context *g14g = build_case(AGX_CHIP_G14G, MESA_SHADER_COMPUTE);
   agx_context *g14x = build_case(AGX_CHIP_G14X, MESA_SHADER_COMPUTE);
   agx_context *frag = build_case(AGX_CHIP_G14X, MESA_SHADER_FRAGMENT);

   agx_context *g13g_frag = build_case(AGX_CHIP_G13G, MESA_SHADER_FRAGMENT);

   EXPECT_EQ(count_waits_before_first_alu(agx_start_block(g13g)), 1u);
   EXPECT_EQ(count_waits_before_first_alu(agx_start_block(g13x)), 1u);
   EXPECT_EQ(count_waits_before_first_alu(agx_start_block(g14g)), 1u);
   EXPECT_EQ(count_waits_before_first_alu(agx_start_block(g14x)), 1u);
   EXPECT_TRUE(agx_shader_equal(g13g, g14x));
   EXPECT_TRUE(agx_shader_equal(g13x, g14x));
   EXPECT_TRUE(agx_shader_equal(g14g, g14x));

   /* Slot choice does not depend on the stage */
   EXPECT_EQ(count_waits_before_first_alu(agx_start_block(frag)), 1u);
   EXPECT_TRUE(agx_shader_equal(frag, g14x));
   EXPECT_TRUE(agx_shader_equal(frag, g13g_frag));
}

TEST_F(InsertWaits, SmartWaitsLinearOnLongIndependentLoadBlock)
{
   agx_builder *b = agx_test_builder(mem_ctx);
   b->shader->stage = MESA_SHADER_COMPUTE;
   struct agx_shader_key *key = rzalloc(mem_ctx, struct agx_shader_key);
   key->dev.chip = AGX_CHIP_G14X;
   b->shader->key = key;

   const unsigned num_loads = 512;
   for (unsigned i = 0; i < num_loads; ++i) {
      unsigned reg = (i % 64) * 2;
      emit_reg_load(b, reg);
      for (unsigned k = 0; k < 3; ++k) {
         agx_iadd_to(b, agx_register(140, AGX_SIZE_32),
                     agx_register(140, AGX_SIZE_32), agx_immediate(1), 0);
      }
   }
   for (unsigned r = 0; r < 64; ++r) {
      agx_iadd_to(b, agx_register(142, AGX_SIZE_32),
                  agx_register(142, AGX_SIZE_32),
                  agx_register(r * 2, AGX_SIZE_32), 0);
   }

   auto t0 = std::chrono::steady_clock::now();
   agx_insert_waits(b->shader);
   auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now() - t0)
                        .count();

   EXPECT_LT(elapsed_ms, 200);

   unsigned pending[2] = {0, 0};
   unsigned total_waits = 0;
   agx_foreach_instr_in_block(agx_start_block(b->shader), I) {
      if (I->op == AGX_OPCODE_WAIT) {
         pending[I->scoreboard] = 0;
         total_waits++;
      } else if (I->op == AGX_OPCODE_DEVICE_LOAD) {
         pending[I->scoreboard]++;
         EXPECT_LE(pending[I->scoreboard], 8u);
      }
   }
   EXPECT_GT(total_waits, 0u);
}

/*
 * Independent model of the scoreboard: tracks every message on its own, rather
 * than per slot like the pass, and reports whether each instruction is safe.
 */
struct Message {
   unsigned slot, first, count;
   bool tg_barrier;
};

static bool
is_async(const agx_instr *I)
{
   return agx_opcodes_info[I->op].immediates & AGX_IMMEDIATE_SCOREBOARD;
}

static bool
overlaps(const std::vector<Message> &pending, agx_index idx)
{
   if (idx.type != AGX_INDEX_REGISTER)
      return false;

   for (const Message &m : pending) {
      if (idx.value < m.first + m.count &&
          m.first < idx.value + agx_index_size_16(idx))
         return true;
   }
   return false;
}

static bool
waits_are_sufficient(agx_context *ctx, const agx_instr *ignored_wait = NULL)
{
   agx_foreach_block(ctx, block) {
      /* Predecessors must leave nothing in flight, so each block starts empty */
      std::vector<Message> pending;

      agx_foreach_instr_in_block(block, I) {
         if (I->op == AGX_OPCODE_WAIT) {
            if (I != ignored_wait) {
               pending.erase(std::remove_if(pending.begin(), pending.end(),
                                            [&](const Message &m) {
                                               return m.slot == I->scoreboard;
                                            }),
                             pending.end());
            }
            continue;
         }

         agx_foreach_src(I, s) {
            if (overlaps(pending, I->src[s]))
               return false;
         }
         agx_foreach_dest(I, d) {
            if (overlaps(pending, I->dest[d]))
               return false;
         }

         for (const Message &m : pending) {
            if (I->op == AGX_OPCODE_MEMORY_BARRIER ||
                (I->op == AGX_OPCODE_THREADGROUP_BARRIER && m.tg_barrier))
               return false;
         }

         if (is_async(I)) {
            Message m = {};
            m.slot = I->scoreboard;
            m.tg_barrier =
               I->op != AGX_OPCODE_DEVICE_LOAD || !I->memory_can_reorder;
            if (I->nr_dests && !agx_is_null(I->dest[0])) {
               m.first = I->dest[0].value;
               m.count = agx_index_size_16(I->dest[0]);
            }
            pending.push_back(m);

            unsigned nr_on_slot = 0;
            for (const Message &o : pending)
               nr_on_slot += o.slot == m.slot;
            if (nr_on_slot > 8)
               return false;
         }
      }

      bool exits = !block->successors[0] && !block->successors[1];
      if (!pending.empty() && (!exits || ctx->is_preamble))
         return false;
   }
   return true;
}

static unsigned
count_waits(agx_context *ctx)
{
   unsigned waits = 0;
   agx_foreach_instr_global(ctx, I)
      waits += I->op == AGX_OPCODE_WAIT;
   return waits;
}

/* Every hazard is covered, and dropping any one wait exposes one. The second
 * half also shows that the model can see each kind of missing wait.
 */
static void
check_waits(agx_context *ctx)
{
   ASSERT_TRUE(waits_are_sufficient(ctx));

   agx_foreach_instr_global(ctx, I) {
      if (I->op == AGX_OPCODE_WAIT) {
         ASSERT_FALSE(waits_are_sufficient(ctx, I)) << "redundant wait";
      }
   }
}

static agx_instr *
emit_reg_sample(agx_builder *b, unsigned reg_16)
{
   agx_index dst = agx_register(reg_16, AGX_SIZE_32);
   return agx_texture_sample_to(b, dst, agx_register(200, AGX_SIZE_32),
                                agx_immediate(0), agx_immediate(0),
                                agx_immediate(0), agx_immediate(0), agx_null(),
                                AGX_DIM_2D, AGX_LOD_MODE_AUTO_LOD, 0x1, false,
                                false, false, AGX_GATHER_NONE, false);
}

static agx_instr *
emit_alu(agx_builder *b, unsigned dst, unsigned src)
{
   return agx_iadd_to(b, agx_register(dst, AGX_SIZE_32),
                      agx_register(src, AGX_SIZE_32), agx_immediate(1), 0);
}

static void
emit_filler(agx_builder *b, unsigned count)
{
   for (unsigned i = 0; i < count; ++i)
      emit_alu(b, 180, 180);
}

/* A new sample must not join the slot that is about to be waited for */
TEST_F(InsertWaits, NewSampleAvoidsSlotAboutToBeWaitedFor)
{
   const mesa_shader_stage stages[] = {MESA_SHADER_VERTEX, MESA_SHADER_FRAGMENT,
                                       MESA_SHADER_COMPUTE};
   for (mesa_shader_stage stage : stages) {
      agx_builder *b = agx_test_builder(mem_ctx);
      b->shader->stage = stage;

      agx_instr *soon = emit_reg_sample(b, 0);
      emit_filler(b, 20);
      agx_instr *late = emit_reg_sample(b, 2);
      emit_filler(b, 20);
      agx_instr *next = emit_reg_sample(b, 4);
      agx_instr *use_soon = emit_alu(b, 100, 0);
      emit_filler(b, 150);
      agx_instr *use_late = emit_alu(b, 102, 2);
      agx_instr *use_next = emit_alu(b, 104, 4);

      agx_insert_waits(b->shader);
      check_waits(b->shader);

      agx_block *blk = agx_start_block(b->shader);
      EXPECT_NE(soon->scoreboard, late->scoreboard);
      EXPECT_EQ(next->scoreboard, late->scoreboard);
      EXPECT_EQ(count_waits_before(blk, use_soon), 1u);
      EXPECT_EQ(count_waits_before(blk, use_late), 2u);
      EXPECT_EQ(count_waits_before(blk, use_next), 2u);
   }
}

/* Results first needed together share one slot, and so one wait */
TEST_F(InsertWaits, ResultsUsedTogetherShareOneWait)
{
   agx_builder *b = agx_test_builder(mem_ctx);
   b->shader->stage = MESA_SHADER_FRAGMENT;

   agx_instr *first = emit_reg_sample(b, 0);
   agx_instr *second = emit_reg_sample(b, 2);
   agx_iadd_to(b, agx_register(100, AGX_SIZE_32), agx_register(0, AGX_SIZE_32),
               agx_register(2, AGX_SIZE_32), 0);

   agx_insert_waits(b->shader);
   check_waits(b->shader);

   EXPECT_EQ(first->scoreboard, second->scoreboard);
   EXPECT_EQ(count_waits(b->shader), 1u);
}

TEST_F(InsertWaits, OverwritingPendingResultWaits)
{
   agx_builder *b = agx_test_builder(mem_ctx);
   b->shader->stage = MESA_SHADER_FRAGMENT;

   emit_reg_sample(b, 0);
   agx_instr *alu = emit_alu(b, 0, 100);
   emit_reg_sample(b, 2);
   agx_instr *sample = emit_reg_sample(b, 2);

   agx_insert_waits(b->shader);
   check_waits(b->shader);

   agx_block *blk = agx_start_block(b->shader);
   EXPECT_EQ(count_waits_before(blk, alu), 1u);
   EXPECT_EQ(count_waits_before(blk, sample), 2u);
}

TEST_F(InsertWaits, NinthMessageDrainsAFullSlot)
{
   agx_builder *b = agx_test_builder(mem_ctx);
   b->shader->stage = MESA_SHADER_FRAGMENT;

   for (unsigned i = 0; i < 17; ++i)
      emit_reg_sample(b, 2 * i);
   for (unsigned i = 0; i < 17; ++i)
      emit_alu(b, 100, 2 * i);

   agx_insert_waits(b->shader);
   check_waits(b->shader);
}

/* An if/else inside a loop, with results produced in one block and consumed or
 * overwritten in another, including around the backedge.
 */
TEST_F(InsertWaits, ResultsDoNotEscapeBranchesOrLoops)
{
   for (bool preamble : {false, true}) {
      agx_builder *b = agx_test_builder(mem_ctx);
      agx_context *ctx = b->shader;
      ctx->stage = MESA_SHADER_FRAGMENT;
      ctx->is_preamble = preamble;

      agx_block *entry = agx_start_block(ctx);
      agx_block *header = agx_test_block(ctx);
      agx_block *then_block = agx_test_block(ctx);
      agx_block *else_block = agx_test_block(ctx);
      agx_block *latch = agx_test_block(ctx);
      agx_block *exit = agx_test_block(ctx);

      agx_block_add_successor(entry, header);
      agx_block_add_successor(header, then_block);
      agx_block_add_successor(header, else_block);
      agx_block_add_successor(then_block, latch);
      agx_block_add_successor(else_block, latch);
      agx_block_add_successor(latch, header);
      agx_block_add_successor(latch, exit);

      emit_reg_sample(b, 0);
      emit_reg_load(b, 2);

      b->cursor = agx_after_block(header);
      emit_alu(b, 100, 0);
      emit_reg_sample(b, 4);

      b->cursor = agx_after_block(then_block);
      emit_reg_load(b, 6);
      emit_alu(b, 4, 100);

      b->cursor = agx_after_block(else_block);
      emit_alu(b, 102, 4);
      emit_reg_sample(b, 6);
      emit_reg_load(b, 2);

      b->cursor = agx_after_block(latch);
      emit_alu(b, 104, 6);
      emit_reg_sample(b, 0);

      b->cursor = agx_after_block(exit);
      emit_alu(b, 106, 0);
      emit_reg_load(b, 8);

      agx_insert_waits(ctx);
      check_waits(ctx);

      agx_foreach_block(ctx, block) {
         bool drains = block != exit || preamble;
         EXPECT_EQ(agx_last_instr(block)->op == AGX_OPCODE_WAIT, drains);
      }
   }
}

TEST_F(InsertWaits, RandomProgramsHaveExactlyTheWaitsTheyNeed)
{
   std::mt19937 rng(0x5b);
   auto pick = [&](unsigned n) { return (unsigned)(rng() % n); };

   for (unsigned iter = 0; iter < 400; ++iter) {
      void *iter_ctx = ralloc_context(mem_ctx);
      agx_builder *b = agx_test_builder(iter_ctx);
      agx_context *ctx = b->shader;
      ctx->stage = MESA_SHADER_FRAGMENT;
      ctx->is_preamble = pick(8) == 0;

      agx_block *blocks[4] = {agx_start_block(ctx), agx_test_block(ctx),
                              agx_test_block(ctx), agx_test_block(ctx)};
      agx_block_add_successor(blocks[0], blocks[1]);
      agx_block_add_successor(blocks[1], blocks[2]);
      agx_block_add_successor(blocks[2], blocks[1]);
      agx_block_add_successor(blocks[2], blocks[3]);

      /* Few registers make hazards common, many make overflow common */
      unsigned regs = iter & 1 ? 6 : 48;
      for (agx_block *block : blocks) {
         b->cursor = agx_after_block(block);
         for (unsigned n = pick(80); n; --n) {
            unsigned dst = 2 * pick(regs), src = 2 * pick(regs);
            switch (pick(10)) {
            case 0:
            case 1:
            case 2:
               emit_reg_sample(b, dst);
               break;
            case 3:
            case 4:
               emit_reg_load(b, dst)->memory_can_reorder = pick(2);
               break;
            case 5:
               if (pick(8) == 0)
                  agx_threadgroup_barrier(b);
               else if (pick(8) == 0)
                  agx_memory_barrier(b);
               break;
            default:
               emit_alu(b, dst, src);
               break;
            }
         }
      }

      agx_insert_waits(ctx);
      check_waits(ctx);
      if (HasFatalFailure())
         FAIL() << "iteration " << iter;
      ralloc_free(iter_ctx);
   }
}

enum class SampleCase { Independent, Dependent, Full, Boundary };

static void
check_masked_sample(void *mem_ctx, SampleCase scenario)
{
   agx_builder *b = agx_test_builder(mem_ctx);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX2;
   key.dev.chip = AGX_CHIP_G13G;
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_COMPUTE;
   b->shader->nir = rzalloc(mem_ctx, nir_shader);
   b->shader->nir->info.stage = MESA_SHADER_COMPUTE;

   /* The coordinates die at the sample. Replacing them with its result
    * lets the floor overwrite the unused Y channel while X is pending.
    *
    * At the boundary, keep h0..95 live. Demand counts both the coordinates
    * and the result (108 halves). Sharing h96..103 keeps the shader in the
    * 104-half tier.
    */
   bool boundary = scenario == SampleCase::Boundary;
   unsigned base = boundary ? 96 : 0;
   agx_index phys = agx_register(base, AGX_SIZE_32);
   phys.channels_m1 = 1;
   agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
   agx_preload_to(b, coords, phys);

   /* For a full file, block each remaining aligned vector with a scalar. */
   agx_index live[48];
   unsigned nr_live = boundary ? ARRAY_SIZE(live) :
                      (scenario == SampleCase::Full ? 12 : 1);
   for (unsigned i = 0; i < nr_live; ++i) {
      unsigned reg = boundary ? 2 * i : 8 * (i + 1);
      live[i] = agx_preload(b, agx_register(reg, AGX_SIZE_32));
   }

   agx_index tex = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
   agx_texture_sample_to(b, tex, coords, agx_immediate(0), agx_immediate(0),
                         agx_immediate(0), agx_immediate(0), agx_null(),
                         AGX_DIM_2D, AGX_LOD_MODE_AUTO_LOD, 0x1, false, false,
                         false, AGX_GATHER_NONE, false);
   agx_instr *split = agx_split(b, 4, tex);
   split->dest[0] = agx_temp(b->shader, AGX_SIZE_32);
   for (unsigned i = 1; i < 4; ++i)
      split->dest[i] = agx_null();

   agx_index tmp = agx_temp(b->shader, AGX_SIZE_32);
   agx_index input =
      scenario == SampleCase::Dependent ? split->dest[0] : live[0];
   agx_instr *alu = agx_floor_to(b, tmp, input);
   agx_instr *use = agx_unit_test(b, split->dest[0]);
   agx_unit_test(b, tmp);
   for (unsigned i = 0; i < nr_live; ++i)
      agx_unit_test(b, live[i]);

   agx_ra(b->shader);
   ASSERT_FALSE(b->shader->ra_failed);
   agx_insert_waits(b->shader);
   agx_block *block = agx_start_block(b->shader);
   bool move = scenario == SampleCase::Independent;
   EXPECT_EQ(count_waits_before(block, alu), move ? 0u : 1u);
   EXPECT_EQ(count_waits_before(block, use), 1u);
   if (!move)
      EXPECT_EQ(use->src[0].value, base);
   EXPECT_LE(b->shader->max_reg + 1, 104u);
}

TEST_F(InsertWaits, MaskedSampleLeavesRoomForIndependentArithmetic)
{
   check_masked_sample(mem_ctx, SampleCase::Independent);
}

TEST_F(InsertWaits, MaskedSampleKeepsFirstFitForImmediateUse)
{
   check_masked_sample(mem_ctx, SampleCase::Dependent);
}

TEST_F(InsertWaits, MaskedSampleKeepsFirstFitWhenFull)
{
   check_masked_sample(mem_ctx, SampleCase::Full);
}

TEST_F(InsertWaits, MaskedSampleKeepsOccupancyAtBoundary)
{
   check_masked_sample(mem_ctx, SampleCase::Boundary);
}
