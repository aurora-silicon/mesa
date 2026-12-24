/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "agx_compiler.h"
#include "agx_opcodes.h"

/*
 * An if that computes a value on one side often merges it with a default:
 *
 *    if_icmp a, b
 *       r5 = ...
 *    else_icmp
 *       r5 = mov_imm #0
 *    pop_exec
 *
 * The default is the lowering of a phi, and it alone keeps the else alive.
 * An instruction does not write the registers of a thread that is masked off,
 * so the default can be written before the if instead:
 *
 *    r5 = mov_imm #0
 *    if_icmp a, b
 *       r5 = ...
 *    else_icmp
 *    pop_exec
 *
 * Threads that take the then side overwrite it, the others keep it, and
 * agx_opt_empty_else() deletes the else. That needs the registers of the
 * defaults to be dead on entry to the then side and not read by the if.
 * Register assignment prefers such registers (see pick_else_default()).
 *
 * This must run before agx_insert_waits(): the moved copies may write a
 * register an unfinished load is still going to write.
 */

/* agx_opt_jmp_none() makes the else skippable from a cost of 10 up. Below that,
 * a subgroup with no thread in the else executes its copies anyway, so moving
 * them never adds work. */
#define MAX_COPIES 8

static bool
is_copy(const agx_instr *I)
{
   if (I->op != AGX_OPCODE_MOV && I->op != AGX_OPCODE_MOV_IMM)
      return false;

   /* r0l holds the execution mask stack */
   if (I->dest[0].type != AGX_INDEX_REGISTER || I->dest[0].memory ||
       I->dest[0].value == 0)
      return false;

   agx_foreach_src(I, s) {
      if (I->src[s].memory)
         return false;
   }

   return true;
}

/* The if of an else arm that ends its if, or NULL */
agx_instr *
agx_else_default_if(agx_block *arm)
{
   agx_instr *first = agx_first_instr(arm), *last = agx_last_instr(arm);

   if (!first || first->nest != 1 || last->nest != 1 ||
       (first->op != AGX_OPCODE_ELSE_ICMP &&
        first->op != AGX_OPCODE_ELSE_FCMP) ||
       last->op != AGX_OPCODE_POP_EXEC || arm->successors[1] ||
       agx_num_predecessors(arm) != 1)
      return NULL;

   agx_block *head = *util_dynarray_element(&arm->predecessors, agx_block *, 0);
   agx_instr *branch = agx_last_instr(head);

   if (!branch || branch->nest != 1 || head->successors[1] != arm ||
       (branch->op != AGX_OPCODE_IF_ICMP && branch->op != AGX_OPCODE_IF_FCMP))
      return NULL;

   return branch;
}

static bool
has_only_copies(agx_block *arm)
{
   agx_instr *first = agx_first_instr(arm), *last = agx_last_instr(arm);
   unsigned copies = 0;

   if (!agx_else_default_if(arm))
      return false;

   agx_foreach_instr_in_block(arm, I) {
      if (I != first && I != last && (++copies > MAX_COPIES || !is_copy(I)))
         return false;
   }

   return copies > 0;
}

static bool
hoist_arm(agx_block *arm)
{
   agx_instr *first = agx_first_instr(arm), *last = agx_last_instr(arm);
   agx_instr *branch = agx_else_default_if(arm);
   agx_block *head = *util_dynarray_element(&arm->predecessors, agx_block *, 0);

   BITSET_DECLARE(used, AGX_NUM_REGS);
   memcpy(used, head->successors[0]->reg_live_in, sizeof(used));

   agx_foreach_reg_src(branch, s) {
      BITSET_SET_COUNT(used, branch->src[s].value,
                       agx_index_size_16(branch->src[s]));
   }

   agx_foreach_instr_in_block(arm, I) {
      if (I != first && I != last &&
          BITSET_TEST_COUNT(used, I->dest[0].value,
                            agx_index_size_16(I->dest[0])))
         return false;
   }

   agx_foreach_instr_in_block_safe(arm, I) {
      if (I != first && I != last) {
         list_del(&I->link);
         list_addtail(&I->link, &branch->link);
      }
   }

   return true;
}

/* Returns whether an arm of only copies remains */
bool
agx_opt_hoist_else_copies(agx_context *ctx)
{
   bool candidate = false;
   agx_foreach_block(ctx, block)
      candidate |= has_only_copies(block);

   if (!candidate)
      return false;

   agx_postra_liveness(ctx);

   bool left = false;
   agx_foreach_block(ctx, block) {
      if (has_only_copies(block))
         left |= !hoist_arm(block);
   }

   return left;
}
