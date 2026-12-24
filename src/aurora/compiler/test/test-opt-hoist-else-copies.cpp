/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <array>
#include <random>
#include <vector>

#include <gtest/gtest.h>
#include "agx_nir.h"
#include "agx_test.h"

namespace {

/* head: if -> then | arm: else, copies, pop_exec -> join */
class HoistElseCopies : public testing::Test {
 protected:
   HoistElseCopies()
   {
      mem_ctx = ralloc_context(NULL);
      reset();
   }

   ~HoistElseCopies()
   {
      ralloc_free(mem_ctx);
   }

   void reset()
   {
      ctx = agx_test_builder(mem_ctx)->shader;
      head = agx_start_block(ctx);
      then = agx_test_block(ctx);
      arm = agx_test_block(ctx);
      join = agx_test_block(ctx);

      agx_block_add_successor(head, then);
      agx_block_add_successor(head, arm);
      agx_block_add_successor(then, join);
      agx_block_add_successor(arm, join);
   }

   agx_builder at_end(agx_block *block)
   {
      return agx_init_builder(ctx, agx_after_block(block));
   }

   void add_if(agx_index cond, unsigned nest = 1)
   {
      agx_builder b = at_end(head);
      agx_if_icmp(&b, cond, agx_zero(), nest, AGX_ICOND_UEQ, true, arm);
   }

   void add_else()
   {
      agx_builder b = at_end(arm);
      agx_else_fcmp(&b, agx_zero(), agx_zero(), 1, AGX_FCOND_EQ, false, arm);
   }

   void add_pop(unsigned nest = 1)
   {
      agx_builder b = at_end(arm);
      agx_pop_exec(&b, nest);
   }

   void imm(agx_block *block, agx_index dest, uint32_t value)
   {
      agx_builder b = at_end(block);
      agx_mov_imm_to(&b, dest, value);
   }

   void mov(agx_block *block, agx_index dest, agx_index src)
   {
      agx_builder b = at_end(block);
      agx_mov_to(&b, dest, src);
   }

   void use(agx_block *block, agx_index src)
   {
      agx_builder b = at_end(block);
      agx_unit_test(&b, src);
   }

   std::vector<agx_instr *> instrs(agx_block *block)
   {
      std::vector<agx_instr *> list;
      agx_foreach_instr_in_block(block, I)
         list.push_back(I);
      return list;
   }

   /* Nothing moved, and the pass reported the arm. */
   void expect_kept(size_t arm_size)
   {
      EXPECT_TRUE(agx_opt_hoist_else_copies(ctx));
      EXPECT_EQ(instrs(head).size(), 1u);
      EXPECT_EQ(instrs(arm).size(), arm_size);
   }

   /* Nothing moved, and the arm is not one the pass handles. */
   void expect_ignored(size_t arm_size)
   {
      EXPECT_FALSE(agx_opt_hoist_else_copies(ctx));
      EXPECT_EQ(instrs(head).size(), 1u);
      EXPECT_EQ(instrs(arm).size(), arm_size);
   }

   void *mem_ctx;
   agx_context *ctx;
   agx_block *head, *then, *arm, *join;
};

const agx_index cond = agx_register(2, AGX_SIZE_32);
const agx_index r4 = agx_register(8, AGX_SIZE_32);
const agx_index r5 = agx_register(10, AGX_SIZE_32);
const agx_index r6 = agx_register(12, AGX_SIZE_32);
const agx_index r7 = agx_register(14, AGX_SIZE_32);

} /* namespace */

TEST_F(HoistElseCopies, MovesCopiesInOrderAndDeletesElse)
{
   add_if(cond);
   imm(then, r4, 1);
   imm(then, r5, 2);
   imm(then, r6, 3);
   add_else();
   imm(arm, r4, 0);
   mov(arm, r5, agx_uniform(10, AGX_SIZE_32));
   mov(arm, r6, r7);
   add_pop();
   use(join, r4);
   use(join, r5);
   use(join, r6);

   EXPECT_FALSE(agx_opt_hoist_else_copies(ctx));

   const auto h = instrs(head);
   ASSERT_EQ(h.size(), 4u);
   EXPECT_EQ(h[0]->op, AGX_OPCODE_MOV_IMM);
   EXPECT_EQ(h[0]->dest[0].value, r4.value);
   EXPECT_EQ(h[1]->op, AGX_OPCODE_MOV);
   EXPECT_EQ(h[1]->dest[0].value, r5.value);
   EXPECT_EQ(h[2]->op, AGX_OPCODE_MOV);
   EXPECT_EQ(h[2]->dest[0].value, r6.value);
   EXPECT_EQ(h[3]->op, AGX_OPCODE_IF_ICMP);

   agx_opt_empty_else(ctx);
   ASSERT_EQ(instrs(arm).size(), 1u);
   EXPECT_EQ(instrs(arm)[0]->op, AGX_OPCODE_POP_EXEC);
}

TEST_F(HoistElseCopies, KeepsChainOfCopiesInOrder)
{
   add_if(cond);
   imm(then, r4, 1);
   imm(then, r5, 2);
   add_else();
   mov(arm, r4, r6);
   mov(arm, r5, r4);
   add_pop();
   use(join, r4);
   use(join, r5);

   EXPECT_FALSE(agx_opt_hoist_else_copies(ctx));

   const auto h = instrs(head);
   ASSERT_EQ(h.size(), 3u);
   EXPECT_EQ(h[0]->dest[0].value, r4.value);
   EXPECT_EQ(h[1]->dest[0].value, r5.value);
}

TEST_F(HoistElseCopies, KeepsRegisterTheThenSideReads)
{
   add_if(cond);
   mov(then, r5, r4);
   imm(then, r4, 1);
   add_else();
   imm(arm, r4, 0);
   add_pop();
   use(join, r4);

   expect_kept(3);
}

TEST_F(HoistElseCopies, KeepsRegisterThatPassesThroughTheThenSide)
{
   add_if(cond);
   imm(then, r5, 1);
   add_else();
   imm(arm, r4, 0);
   add_pop();
   use(join, r4);

   expect_kept(3);
}

TEST_F(HoistElseCopies, KeepsRegisterTheThenSideWritesInPart)
{
   /* The high half still comes from before the if. */
   add_if(cond);
   imm(then, agx_register(r4.value, AGX_SIZE_16), 1);
   add_else();
   imm(arm, r4, 0);
   add_pop();
   use(join, r4);

   expect_kept(3);
}

TEST_F(HoistElseCopies, KeepsRegisterOfTheCondition)
{
   add_if(cond);
   imm(then, cond, 1);
   add_else();
   imm(arm, cond, 0);
   add_pop();
   use(join, cond);

   expect_kept(3);
}

TEST_F(HoistElseCopies, KeepsHighHalfOfTheCondition)
{
   const agx_index high = agx_register(cond.value + 1, AGX_SIZE_16);

   add_if(cond);
   imm(then, high, 1);
   add_else();
   imm(arm, high, 0);
   add_pop();
   use(join, high);

   expect_kept(3);
}

TEST_F(HoistElseCopies, MovesAllCopiesOrNone)
{
   /* The else has to stay for r5, so moving r4 would only add work. */
   add_if(cond);
   imm(then, r4, 1);
   add_else();
   imm(arm, r4, 0);
   imm(arm, r5, 0);
   add_pop();
   use(join, r4);
   use(join, r5);

   expect_kept(4);
}

TEST_F(HoistElseCopies, MovesAtMostEightCopies)
{
   for (unsigned count : {8u, 9u}) {
      reset();
      add_if(cond);
      add_else();
      for (unsigned i = 0; i < count; ++i) {
         const agx_index reg = agx_register(8 + (2 * i), AGX_SIZE_32);
         imm(then, reg, i + 1);
         imm(arm, reg, 0);
         use(join, reg);
      }
      add_pop();

      EXPECT_FALSE(agx_opt_hoist_else_copies(ctx));
      EXPECT_EQ(instrs(head).size(), count == 8 ? 9u : 1u) << count;
      EXPECT_EQ(instrs(arm).size(), count == 8 ? 2u : 11u) << count;
   }
}

TEST_F(HoistElseCopies, IgnoresOtherInstructions)
{
   add_if(cond);
   imm(then, r4, 1);
   add_else();
   agx_builder b = at_end(arm);
   agx_fadd_to(&b, r4, r5, r6);
   add_pop();
   use(join, r4);

   expect_ignored(3);
}

TEST_F(HoistElseCopies, IgnoresExecutionMaskRegister)
{
   const agx_index mask = agx_register(0, AGX_SIZE_16);

   add_if(cond);
   imm(then, mask, 1);
   add_else();
   imm(arm, mask, 0);
   add_pop();
   use(join, mask);

   expect_ignored(3);
}

TEST_F(HoistElseCopies, IgnoresSpillCode)
{
   agx_index slot = r4;
   slot.memory = true;

   add_if(cond);
   imm(then, r5, 1);
   add_else();
   mov(arm, slot, r5);
   add_pop();
   expect_ignored(3);

   reset();
   add_if(cond);
   imm(then, r5, 1);
   add_else();
   mov(arm, r5, slot);
   add_pop();
   use(join, r5);
   expect_ignored(3);
}

TEST_F(HoistElseCopies, IgnoresArmsThatAlsoCloseAnotherLevel)
{
   add_if(cond);
   imm(then, r4, 1);
   add_else();
   imm(arm, r4, 0);
   add_pop(2);
   use(join, r4);
   expect_ignored(3);

   reset();
   add_if(cond, 2);
   imm(then, r4, 1);
   add_else();
   imm(arm, r4, 0);
   add_pop();
   use(join, r4);
   expect_ignored(3);
}

TEST_F(HoistElseCopies, IgnoresArmWithoutElse)
{
   /* Threads of both sides execute this copy. */
   add_if(cond);
   imm(then, r4, 1);
   imm(arm, r4, 0);
   add_pop();
   use(join, r4);

   expect_ignored(2);
}

namespace {

typedef std::array<uint16_t, 32> registers;

uint32_t
read_src(const registers &regs, agx_index src)
{
   if (src.type == AGX_INDEX_IMMEDIATE)
      return src.value;

   uint32_t value = regs[src.value];
   if (src.size == AGX_SIZE_32)
      value |= (uint32_t)regs[src.value + 1] << 16;
   return value;
}

/* What one thread writes. A thread does not execute the side it did not take,
 * and the registers it holds stay as they are meanwhile. */
void
run_block(agx_block *block, registers &regs, std::vector<uint32_t> &seen,
          bool *taken)
{
   agx_foreach_instr_in_block(block, I) {
      switch (I->op) {
      case AGX_OPCODE_MOV:
      case AGX_OPCODE_MOV_IMM: {
         const uint32_t value =
            I->op == AGX_OPCODE_MOV ? read_src(regs, I->src[0]) : I->imm;
         regs[I->dest[0].value] = value;
         if (I->dest[0].size == AGX_SIZE_32)
            regs[I->dest[0].value + 1] = value >> 16;
         break;
      }
      case AGX_OPCODE_IF_ICMP:
         *taken = read_src(regs, I->src[0]) & 1;
         break;
      case AGX_OPCODE_UNIT_TEST:
         seen.push_back(read_src(regs, I->src[0]));
         break;
      default:
         break;
      }
   }
}

} /* namespace */

/* Every thread has to see the same values with and without the pass. */
TEST_F(HoistElseCopies, RandomArmsKeepEveryValue)
{
   std::mt19937 rng(2077);
   auto pick = [&](unsigned n) { return (unsigned)(rng() % n); };
   /* Few registers, so that everything overlaps: half 1 to half 8 */
   auto reg = [&]() {
      return pick(3) ? agx_register(2 + (2 * pick(3)), AGX_SIZE_32)
                     : agx_register(1 + pick(7), AGX_SIZE_16);
   };
   auto copy_to = [&](agx_block *block, agx_index dest) {
      if (pick(2))
         imm(block, dest, 1 + pick(0xffff));
      else
         mov(block, dest, agx_register(8 + (2 * pick(2)), dest.size));
   };

   unsigned moved = 0, kept = 0;
   for (unsigned i = 0; i < 4000; ++i) {
      reset();
      add_if(agx_register(1 + pick(7), AGX_SIZE_16));
      add_else();
      for (unsigned c = 1 + pick(3); c > 0; --c) {
         const agx_index dest = reg();
         if (pick(8))
            copy_to(then, dest);
         copy_to(arm, dest);
      }
      if (!pick(4))
         use(then, reg());
      add_pop();
      for (unsigned c = 1 + pick(3); c > 0; --c)
         use(join, reg());

      registers start;
      for (uint16_t &half : start)
         half = rng();

      auto run = [&](bool flip) {
         std::vector<uint32_t> seen;
         registers regs = start;
         bool taken = false;
         if (flip) {
            for (uint16_t &half : regs)
               half ^= 1;
         }
         run_block(head, regs, seen, &taken);
         seen.push_back(taken);
         run_block(taken ? then : arm, regs, seen, &taken);
         run_block(join, regs, seen, &taken);
         return seen;
      };

      const std::vector<uint32_t> before[] = {run(false), run(true)};
      const size_t head_size = instrs(head).size();
      agx_opt_hoist_else_copies(ctx);
      agx_opt_empty_else(ctx);
      ASSERT_EQ(before[0], run(false)) << "program " << i;
      ASSERT_EQ(before[1], run(true)) << "program " << i;

      if (instrs(head).size() > head_size)
         ++moved;
      else
         ++kept;
   }

   /* Both outcomes have to be common for this to test anything. */
   EXPECT_GT(moved, 400u);
   EXPECT_GT(kept, 400u);
}

/* The product reuses the register of an operand, which the then side reads, so
 * the default can only move once register assignment avoids that. AGX2 programs
 * are not compiled again for this. */
TEST(ElseDefaults, CompilesWithoutElse)
{
   const agx_chip chips[] = {AGX_CHIP_G15S, AGX_CHIP_G16S, AGX_CHIP_G17S,
                             AGX_CHIP_G18G};
   for (agx_chip chip : chips) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "else_default");
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *buffer = agx_test_load_preamble(&b, 1, 64, 0);
      nir_def *id = nir_load_local_invocation_index(&b);
      nir_def *address =
         nir_iadd(&b, buffer, nir_u2u64(&b, nir_ishl_imm(&b, id, 4)));
      nir_def *in = nir_load_global(&b, 3, 32, address);
      nir_def *x = nir_channel(&b, in, 0), *y = nir_channel(&b, in, 1);
      nir_def *zero = nir_imm_float(&b, 0.0f);

      nir_push_if(&b, nir_flt(&b, x, nir_channel(&b, in, 2)));
      nir_def *value = nir_fmul(&b, x, y);
      /* Without a store, this would be a select. */
      nir_store_global(&b, y, nir_iadd_imm(&b, address, 12));
      nir_pop_if(&b, NULL);
      value = nir_if_phi(&b, value, zero);
      nir_store_global(&b, value, address);

      agx_preprocess_nir_native(b.shader, chip);
      agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, chip);
      key.reserved_preamble = 8;
      key.no_preamble = true;

      agx_shader_part part = {};
      ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part)) << chip;
      EXPECT_FALSE(part.info.else_copies_left) << chip;

      free(part.binary);
      ralloc_free(b.shader);
   }
}

TEST(ElseDefaultsBetter, AcceptsOnlyFewerInstructionsAtNoOtherCost)
{
   agx_shader_info base = {};
   base.nr_gprs = 112;
   base.scratch_size = 64;
   base.device_loads = 4;
   base.shared_loads = 4;
   base.stats.instrs = 1000;
   base.stats.native = 1100;
   base.stats.spills = 4;
   base.stats.fills = 4;
   base.stats.carriers = 4;
   base.stats.cf_drains = 4;
   base.stats.loop_cf_drains = 2;
   base.stats.texture_operations = 4;

   agx_shader_info good = base;
   good.stats.instrs--;
   good.stats.native--;
   EXPECT_TRUE(agx_else_defaults_better(&base, &good));
   EXPECT_FALSE(agx_else_defaults_better(&base, &base));

   agx_shader_info bad = good;
   bad.nr_gprs = 0;
   EXPECT_FALSE(agx_else_defaults_better(&base, &bad));

   bad = good;
   bad.nr_gprs = 136;
   EXPECT_FALSE(agx_else_defaults_better(&base, &bad));

   /* More registers within the same occupancy cost nothing. */
   agx_shader_info low = base;
   low.nr_gprs = 40;
   bad = good;
   bad.nr_gprs = 48;
   EXPECT_TRUE(agx_else_defaults_better(&low, &bad));

#define REJECT_MORE(field)                                                     \
   do {                                                                        \
      bad = good;                                                              \
      bad.field = base.field + 1;                                              \
      EXPECT_FALSE(agx_else_defaults_better(&base, &bad)) << #field;           \
   } while (0)

   REJECT_MORE(scratch_size);
   REJECT_MORE(device_loads);
   REJECT_MORE(shared_loads);
   REJECT_MORE(stats.instrs);
   REJECT_MORE(stats.native);
   REJECT_MORE(stats.spills);
   REJECT_MORE(stats.fills);
   REJECT_MORE(stats.carriers);
   REJECT_MORE(stats.cf_drains);
   REJECT_MORE(stats.loop_cf_drains);
   REJECT_MORE(stats.texture_operations);
#undef REJECT_MORE
}
