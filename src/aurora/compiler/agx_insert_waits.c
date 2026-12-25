/*
 * Copyright 2022 Alyssa Rosenzweig
 * SPDX-License-Identifier: MIT
 */

#include "agx_builder.h"
#include "agx_compiler.h"
#include "agx_debug.h"
#include "aurora/lib/agx_chip.h"

#define AGX_MAX_PENDING (8)

/*
 * Rough issue-to-result latencies, in instructions, used only to weigh one slot
 * against another. A wrong guess costs performance, never correctness.
 */
#define AGX_LATENCY_TEXTURE (128)
#define AGX_LATENCY_MEMORY  (96)
#define AGX_LATENCY_LOCAL   (16)

/*
 * Returns whether an instruction is asynchronous and needs a scoreboard slot
 */
static bool
instr_is_async(agx_instr *I)
{
   return agx_opcodes_info[I->op].immediates & AGX_IMMEDIATE_SCOREBOARD;
}

struct slot {
   /* Set of registers this slot is currently writing */
   BITSET_DECLARE(writes, AGX_NUM_REGS);

   /* Number of pending messages on this slot. Must not exceed
    * AGX_MAX_PENDING for correct results.
    */
   uint8_t nr_pending;

   /* Whether a threadgroup barrier must wait for this slot. Read-only
    * non-aliasing device loads write only private registers and cannot race
    * with threadgroup memory, so they may stay in flight across a
    * threadgroup_barrier until their destination registers are consumed (or a
    * memory_barrier/block exit is reached).
    */
   bool drain_on_tg_barrier;

   /* Position of the earliest instruction that must wait for this slot, and the
    * estimated position by which all of its messages have completed. Only
    * meaningful while messages are pending.
    */
   unsigned first_use, ready;
};

static unsigned
estimate_latency(const agx_instr *I)
{
   switch (I->op) {
   case AGX_OPCODE_TEXTURE_SAMPLE:
   case AGX_OPCODE_TEXTURE_LOAD:
   case AGX_OPCODE_IMAGE_LOAD:
      return AGX_LATENCY_TEXTURE;
   case AGX_OPCODE_DEVICE_LOAD:
   case AGX_OPCODE_ATOMIC:
      return AGX_LATENCY_MEMORY;
   default:
      return AGX_LATENCY_LOCAL;
   }
}

/*
 * Estimate the extra stall from issuing a message at pos on this slot rather
 * than on a slot of its own.
 *
 * A wait retires the whole slot, so the first use of either the message or the
 * slot's older messages stalls for all of them. That is free when whatever is
 * used first is also the last to complete, and expensive when a new message
 * joins a slot that is about to be waited for.
 */
static unsigned
slot_join_cost(const struct slot *slot, unsigned pos, unsigned first_use,
               unsigned ready)
{
   if (slot->nr_pending == 0)
      return 0;

   /* A full slot must drain before it can take another message */
   if (slot->nr_pending >= AGX_MAX_PENDING)
      return slot->ready > pos ? slot->ready - pos : 0;

   unsigned wait = MIN2(first_use, slot->first_use);
   unsigned needed = first_use <= slot->first_use ? ready : slot->ready;

   return MAX3(ready, slot->ready, wait) - MAX2(needed, wait);
}

/*
 * Insert waits within a block to stall after every async instruction. Useful
 * for debugging.
 */
static void
agx_insert_waits_trivial(agx_context *ctx, agx_block *block)
{
   agx_foreach_instr_in_block_safe(block, I) {
      if (instr_is_async(I)) {
         agx_builder b = agx_init_builder(ctx, agx_after_instr(I));
         agx_wait(&b, I->scoreboard);
      }
   }
}

/* Precompute the first-use (or next-draining-barrier) instruction index for
 * every instruction in the block in a single O(N) backward pass so slot
 * assignment runs in linear time even on long blocks with many independent
 * async loads.
 */
static unsigned *
compute_first_use_positions(agx_block *block, unsigned *stack_buf,
                            unsigned stack_cap, unsigned *count_out)
{
   unsigned n = 0;
   bool has_async = false;
   agx_foreach_instr_in_block(block, I) {
      if (instr_is_async(I))
         has_async = true;
      n++;
   }

   *count_out = n;
   if (!n || !has_async)
      return NULL;

   unsigned *first_use =
      n <= stack_cap ? stack_buf : malloc(n * sizeof(unsigned));
   if (!first_use)
      return NULL;

   unsigned next_use[AGX_NUM_REGS];
   for (unsigned r = 0; r < AGX_NUM_REGS; ++r)
      next_use[r] = n;
   unsigned next_mem_barrier = n;
   unsigned next_tg_barrier = n;

   unsigned pos = n;
   agx_foreach_instr_in_block_rev(block, I) {
      pos--;
      if (I->op == AGX_OPCODE_MEMORY_BARRIER) {
         first_use[pos] = pos;
         next_mem_barrier = pos;
         next_tg_barrier = pos;
         for (unsigned r = 0; r < AGX_NUM_REGS; ++r)
            next_use[r] = pos;
         continue;
      }
      if (I->op == AGX_OPCODE_THREADGROUP_BARRIER) {
         first_use[pos] = pos;
         next_tg_barrier = pos;
         continue;
      }

      if (instr_is_async(I)) {
         bool crosses_tg =
            (I->op == AGX_OPCODE_DEVICE_LOAD && I->memory_can_reorder);
         unsigned u = crosses_tg ? next_mem_barrier
                                 : MIN2(next_mem_barrier, next_tg_barrier);
         agx_foreach_dest(I, d) {
            if (agx_is_null(I->dest[d]) ||
                I->dest[d].type != AGX_INDEX_REGISTER)
               continue;
            unsigned end = I->dest[d].value + agx_index_size_16(I->dest[d]);
            for (unsigned r = I->dest[d].value; r < end && r < AGX_NUM_REGS; ++r) {
               if (next_use[r] < u)
                  u = next_use[r];
            }
         }
         first_use[pos] = u;
      } else {
         first_use[pos] = n;
      }

      agx_foreach_src(I, s) {
         if (I->src[s].type != AGX_INDEX_REGISTER)
            continue;
         unsigned end = I->src[s].value + agx_index_size_16(I->src[s]);
         for (unsigned r = I->src[s].value; r < end && r < AGX_NUM_REGS; ++r)
            next_use[r] = pos;
      }
      agx_foreach_dest(I, d) {
         if (I->dest[d].type != AGX_INDEX_REGISTER)
            continue;
         unsigned end = I->dest[d].value + agx_index_size_16(I->dest[d]);
         for (unsigned r = I->dest[d].value; r < end && r < AGX_NUM_REGS; ++r)
            next_use[r] = pos;
      }
   }

   return first_use;
}

/*
 * Assign scoreboard slots and insert waits within a block. This waits for
 * everything at the end of the block, rather than doing something more
 * intelligent/global. This should be optimized.
 *
 * XXX: Do any instructions read their sources asynchronously?
 */
static void
agx_insert_waits_local(agx_context *ctx, agx_block *block)
{
   struct slot slots[2] = {0};
   unsigned block_len = 0;
   unsigned stack_first_use[512];
   unsigned *first_use = compute_first_use_positions(
      block, stack_first_use, ARRAY_SIZE(stack_first_use), &block_len);
   unsigned pos = 0;

   agx_foreach_instr_in_block_safe(block, I) {
      uint8_t wait_mask = 0;

      if (slots[0].nr_pending || slots[1].nr_pending) {
         /* Check for read-after-write */
         agx_foreach_src(I, s) {
            if (I->src[s].type != AGX_INDEX_REGISTER)
               continue;

            unsigned nr_read = agx_index_size_16(I->src[s]);
            for (unsigned slot = 0; slot < ARRAY_SIZE(slots); ++slot) {
               if (slots[slot].nr_pending &&
                   BITSET_TEST_COUNT(slots[slot].writes, I->src[s].value,
                                     nr_read))
                  wait_mask |= BITSET_BIT(slot);
            }
         }

         /* Check for write-after-write */
         agx_foreach_dest(I, d) {
            if (I->dest[d].type != AGX_INDEX_REGISTER)
               continue;

            unsigned nr_writes = agx_index_size_16(I->dest[d]);
            for (unsigned slot = 0; slot < ARRAY_SIZE(slots); ++slot) {
               if (slots[slot].nr_pending &&
                   BITSET_TEST_COUNT(slots[slot].writes, I->dest[d].value,
                                     nr_writes))
                  wait_mask |= BITSET_BIT(slot);
            }
         }

         /* Check for barriers */
         if (I->op == AGX_OPCODE_THREADGROUP_BARRIER) {
            for (unsigned slot = 0; slot < ARRAY_SIZE(slots); ++slot) {
               if (slots[slot].nr_pending && slots[slot].drain_on_tg_barrier)
                  wait_mask |= BITSET_BIT(slot);
            }
         } else if (I->op == AGX_OPCODE_MEMORY_BARRIER) {
            for (unsigned slot = 0; slot < ARRAY_SIZE(slots); ++slot) {
               if (slots[slot].nr_pending)
                  wait_mask |= BITSET_BIT(slot);
            }
         }
      }

      /* Assign the slot expected to stall the least. On a tie, share a busy slot
       * so that one wait covers more messages and the other slot stays free.
       */
      unsigned my_use = block_len, my_ready = 0;
      if (instr_is_async(I)) {
         if (first_use)
            my_use = first_use[pos];
         my_ready = pos + estimate_latency(I);

         /* This instruction's own hazards drain these slots before it issues */
         u_foreach_bit(slot, wait_mask)
            slots[slot].nr_pending = 0;

         unsigned cost0 = slot_join_cost(&slots[0], pos, my_use, my_ready);
         unsigned cost1 = slot_join_cost(&slots[1], pos, my_use, my_ready);

         I->scoreboard = cost0 != cost1
                            ? cost1 < cost0
                            : slots[1].nr_pending > slots[0].nr_pending;
      }

      /* Check for slot overflow */
      if (instr_is_async(I) &&
          !(wait_mask & BITSET_BIT(I->scoreboard)) &&
          slots[I->scoreboard].nr_pending >= AGX_MAX_PENDING)
         wait_mask |= BITSET_BIT(I->scoreboard);

      /* Insert the appropriate waits, clearing the slots */
      u_foreach_bit(slot, wait_mask) {
         agx_builder b = agx_init_builder(ctx, agx_before_instr(I));
         agx_wait(&b, slot);

         BITSET_ZERO(slots[slot].writes);
         slots[slot].nr_pending = 0;
         slots[slot].drain_on_tg_barrier = false;
      }

      /* Record access */
      if (instr_is_async(I)) {
         agx_foreach_dest(I, d) {
            if (agx_is_null(I->dest[d]))
               continue;

            assert(I->dest[d].type == AGX_INDEX_REGISTER);
            BITSET_SET_COUNT(slots[I->scoreboard].writes, I->dest[d].value,
                             agx_index_size_16(I->dest[d]));
         }

         if (I->op != AGX_OPCODE_DEVICE_LOAD || !I->memory_can_reorder)
            slots[I->scoreboard].drain_on_tg_barrier = true;

         struct slot *slot = &slots[I->scoreboard];
         bool empty = slot->nr_pending++ == 0;
         slot->first_use = empty ? my_use : MIN2(slot->first_use, my_use);
         slot->ready = empty ? my_ready : MAX2(slot->ready, my_ready);
      }

      pos++;
   }

   if (first_use != stack_first_use)
      free(first_use);

   /* If there are outstanding messages, wait for them. An ordinary shader's
    * exit block does not need a wait because nothing executes afterward.
    * Preamble state stores are different: the main shader consumes their
    * architectural texture/sampler state after the preamble stops.
    */
   if (block != agx_exit_block(ctx) || ctx->is_preamble) {
      agx_builder b = agx_init_builder(ctx, agx_after_block_logical(block));

      for (unsigned slot = 0; slot < ARRAY_SIZE(slots); ++slot) {
         if (slots[slot].nr_pending)
            agx_wait(&b, slot);
      }
   }
}

/*
 * Assign scoreboard slots to asynchronous instructions and insert waits for the
 * appropriate hazard tracking.
 */
void
agx_insert_waits(agx_context *ctx)
{
   agx_foreach_block(ctx, block) {
      if (agx_compiler_debug & AGX_DBG_WAIT)
         agx_insert_waits_trivial(ctx, block);
      else
         agx_insert_waits_local(ctx, block);
   }
}
