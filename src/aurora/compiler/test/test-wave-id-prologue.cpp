/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 */

#include <gtest/gtest.h>
#include "agx_test.h"
extern "C" {
#include "agx_compile.h"
#include "agx_nir.h"
#include "compiler/nir/nir_builder.h"
}

/* agx_nir_opt_wave_id_prologue() replaces a shared counter that numbers the
 * a single subgroup by subgroup_id. The default shader below is accepted,
 * and every refusal changes one thing about it.
 */

namespace {

enum init_guard {
   INIT_ALWAYS,
   INIT_FIRST_INVOCATION,
   INIT_FIRST_LANES,
   INIT_ELSE,
   INIT_NEVER,
   INIT_UNKNOWN,
};

enum atomic_form {
   /* if (elect) old = atomic(32) */
   ATOMIC_IF,
   /* old = atomic(elect ? 32 : 0) */
   ATOMIC_SELECT,
   /* old = atomic(32) in every lane */
   ATOMIC_ALL,
   /* if (elect) { if (true for all) old = atomic(32) } */
   ATOMIC_NESTED,
   ATOMIC_LOOP,
};

enum read_form {
   READ_FIRST,
   READ_FIRST_INVOCATION,
   READ_LANE,
   READ_RAW,
};

struct prologue {
   unsigned wg[3] = {32, 1, 1};
   bool wg_variable = false, internal = false, quads = false;
   unsigned subgroup_size = 32;

   unsigned shared_size = 516, counter = 512;
   /* Part of the counter address in BASE */
   unsigned counter_base = 0;

   bool init = true;
   enum init_guard init_guard = INIT_FIRST_INVOCATION;
   unsigned init_value = 0;

   bool barrier = true, barrier_before_init = false;
   mesa_scope exec = SCOPE_WORKGROUP;
   nir_variable_mode modes = nir_var_mem_shared;
   nir_memory_semantics sem = NIR_MEMORY_ACQ_REL;
   bool global_store_before_barrier = false;

   enum atomic_form atomic = ATOMIC_IF;
   nir_atomic_op op = nir_atomic_op_iadd;
   unsigned add = 32, lane = 0;
   enum read_form read = READ_FIRST_INVOCATION;
   unsigned read_lane = 0, num_reads = 1;

   /* Scratch, addressed by the wide lane index: base + (flat & mask) * 4. A
    * scratch_mask of ~0 leaves it unmasked, and 0 has no scratch.
    */
   unsigned scratch_mask = 63, scratch_base = 0;
   /* Index it by something the compiler knows nothing about instead. */
   bool scratch_unknown = false;
   bool scratch_before_barrier = false;
   bool counter_load = false, early_exit = false;
};

class WaveIdPrologue : public testing::Test {
 protected:
   WaveIdPrologue()
   {
      b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &agx_nir_options,
                                         "wave id");
   }

   ~WaveIdPrologue()
   {
      ralloc_free(b.shader);
   }

   nir_def *lane_is(unsigned lane)
   {
      return nir_ieq_imm(&b, nir_load_subgroup_invocation(&b), lane);
   }

   void store_shared(nir_def *value, nir_def *offset, unsigned base = 0)
   {
      nir_store_shared(&b, value, offset, .base = (int)base, .write_mask = 1,
                       .align_mul = 4);
   }

   void store_global(nir_def *value, unsigned slot)
   {
      nir_def *index = nir_load_local_invocation_index(&b);
      nir_def *offset = nir_iadd_imm(&b, nir_ishl_imm(&b, index, 4), slot * 4);
      nir_store_global(&b, value,
                       nir_iadd(&b, out, nir_u2u64(&b, offset)),
                       .align_mul = 4);
   }

   void emit_init(const prologue &p)
   {
      nir_def *zero = nir_imm_int(&b, p.init_value);
      nir_def *offset = nir_imm_int(&b, p.counter - p.counter_base);
      nir_def *index = nir_load_local_invocation_index(&b);
      nir_def *cond = NULL;

      switch (p.init_guard) {
      case INIT_ALWAYS:
         break;
      case INIT_FIRST_INVOCATION:
         cond = nir_ieq_imm(&b, index, 0);
         break;
      case INIT_FIRST_LANES:
         cond = nir_ieq_imm(&b, nir_load_subgroup_invocation(&b), 0);
         break;
      case INIT_ELSE:
         cond = nir_ine_imm(&b, index, 0);
         break;
      case INIT_NEVER:
         cond = nir_uge_imm(&b, index, p.wg[0] * p.wg[1] * p.wg[2]);
         break;
      case INIT_UNKNOWN:
         cond = nir_ieq_imm(&b, unknown, 0);
         break;
      }

      if (cond)
         nir_push_if(&b, cond);
      if (p.init_guard == INIT_ELSE)
         nir_push_else(&b, NULL);
      store_shared(zero, offset, p.counter_base);
      if (cond)
         nir_pop_if(&b, NULL);
   }

   nir_def *emit_atomic(const prologue &p, nir_def *data)
   {
      return nir_shared_atomic(&b, 32,
                               nir_imm_int(&b, p.counter - p.counter_base),
                               data, .base = (int)p.counter_base,
                               .atomic_op = p.op);
   }

   nir_def *emit_base(const prologue &p)
   {
      nir_def *add = nir_imm_int(&b, p.add);
      nir_def *elect = p.lane ? lane_is(p.lane) : nir_elect(&b, 1);
      nir_def *old = NULL;

      switch (p.atomic) {
      case ATOMIC_IF:
      case ATOMIC_NESTED: {
         nir_def *undef = nir_undef(&b, 1, 32);
         nir_push_if(&b, elect);
         if (p.atomic == ATOMIC_NESTED)
            nir_push_if(&b, nir_ieq_imm(&b, unknown, 0));
         nir_def *result = emit_atomic(p, add);
         if (p.atomic == ATOMIC_NESTED) {
            nir_pop_if(&b, NULL);
            result = nir_if_phi(&b, result, undef);
         }
         nir_pop_if(&b, NULL);
         old = nir_if_phi(&b, result, undef);
         break;
      }
      case ATOMIC_SELECT:
         old = emit_atomic(p, nir_bcsel(&b, elect, add, nir_imm_int(&b, 0)));
         break;
      case ATOMIC_ALL:
         old = emit_atomic(p, add);
         break;
      case ATOMIC_LOOP: {
         nir_loop *loop = nir_push_loop(&b);
         old = emit_atomic(p, nir_bcsel(&b, elect, add, nir_imm_int(&b, 0)));
         nir_break_if(&b, nir_ieq_imm(&b, old, 0));
         nir_pop_loop(&b, loop);
         break;
      }
      }

      switch (p.read) {
      case READ_FIRST:
         return nir_read_first_invocation(&b, old);
      case READ_FIRST_INVOCATION:
         return nir_read_invocation(&b, old, nir_first_invocation(&b));
      case READ_LANE:
         return nir_read_invocation(&b, old, nir_imm_int(&b, p.read_lane));
      case READ_RAW:
         return old;
      }
      UNREACHABLE("bad read form");
   }

   void build(const prologue &p)
   {
      shader_info *info = &b.shader->info;
      info->internal = p.internal;
      for (unsigned i = 0; i < 3; ++i)
         info->workgroup_size[i] = p.wg[i];
      info->workgroup_size_variable = p.wg_variable;
      info->min_subgroup_size = info->max_subgroup_size = p.subgroup_size;
      info->shared_size = p.shared_size;
      if (p.quads)
         info->derivative_group = DERIVATIVE_GROUP_QUADS;

      out = nir_load_preamble(&b, 1, 64, .base = 0);
      unknown = nir_load_preamble(&b, 1, 32, .base = 4);

      if (p.early_exit) {
         nir_push_if(&b, nir_ieq_imm(&b, unknown, 1));
         nir_jump(&b, nir_jump_halt);
         nir_pop_if(&b, NULL);
      }

      if (p.scratch_before_barrier)
         store_shared(unknown, nir_imm_int(&b, 0));
      if (p.global_store_before_barrier)
         store_global(unknown, 3);
      if (p.barrier && p.barrier_before_init)
         emit_barrier(p);
      if (p.init)
         emit_init(p);
      if (p.barrier && !p.barrier_before_init)
         emit_barrier(p);

      for (unsigned i = 0; i < p.num_reads; ++i) {
         /* All the reads are of the first atomic. */
         if (i == 0) {
            base = emit_base(p);
         } else {
            nir_instr *read = nir_def_instr(base);
            base = nir_read_invocation(
               &b, nir_instr_as_intrinsic(read)->src[0].ssa,
               nir_first_invocation(&b));
         }
         flat = nir_iadd(&b, base, nir_load_subgroup_invocation(&b));
         store_global(flat, i);
      }

      if (p.scratch_mask) {
         nir_def *index = p.scratch_unknown ? unknown : flat;
         if (p.scratch_mask != ~0u)
            index = nir_iand_imm(&b, index, p.scratch_mask);

         nir_def *offset =
            nir_iadd_imm(&b, nir_ishl_imm(&b, index, 2), p.scratch_base);
         store_shared(flat, offset);
         emit_barrier(prologue());
         store_global(nir_load_shared(&b, 1, 32, offset, .align_mul = 4), 2);
      }

      if (p.counter_load) {
         store_global(nir_load_shared(&b, 1, 32, nir_imm_int(&b, p.counter),
                                      .align_mul = 4), 3);
      }

      nir_validate_shader(b.shader, "built");
   }

   void emit_barrier(const prologue &p)
   {
      nir_barrier(&b, .execution_scope = p.exec,
                  .memory_scope = SCOPE_WORKGROUP, .memory_semantics = p.sem,
                  .memory_modes = p.modes);
   }

   unsigned count(nir_intrinsic_op op)
   {
      unsigned n = 0;
      nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
         nir_foreach_instr(instr, block) {
            n += instr->type == nir_instr_type_intrinsic &&
                 nir_instr_as_intrinsic(instr)->intrinsic == op;
         }
      }
      return n;
   }

   unsigned count_instrs()
   {
      unsigned n = 0;
      nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
         nir_foreach_instr(instr, block)
            n++;
      }
      return n;
   }

   void expect_opt(const prologue &p, unsigned barriers, unsigned shared_size)
   {
      build(p);
      ASSERT_TRUE(agx_nir_opt_wave_id_prologue(b.shader));
      nir_validate_shader(b.shader, "wave id");
      nir_opt_dce(b.shader);
      nir_opt_dead_cf(b.shader);
      nir_validate_shader(b.shader, "cleaned up");

      EXPECT_EQ(count(nir_intrinsic_shared_atomic), 0u);
      EXPECT_EQ(count(nir_intrinsic_read_invocation), 0u);
      EXPECT_EQ(count(nir_intrinsic_read_first_invocation), 0u);
      EXPECT_EQ(count(nir_intrinsic_barrier), barriers);
      EXPECT_EQ(b.shader->info.shared_size, shared_size);
      EXPECT_TRUE(BITSET_TEST(b.shader->info.system_values_read,
                              SYSTEM_VALUE_SUBGROUP_ID));

      nir_scalar s = nir_scalar_chase_alu_src(nir_get_scalar(flat, 0), 0);
      ASSERT_TRUE(nir_scalar_is_alu(s));
      ASSERT_EQ(nir_scalar_alu_op(s), nir_op_ishl);
      nir_scalar id = nir_scalar_chase_alu_src(s, 0);
      ASSERT_TRUE(nir_scalar_is_intrinsic(id));
      EXPECT_EQ(nir_scalar_intrinsic_op(id), nir_intrinsic_load_subgroup_id);
      EXPECT_EQ(nir_scalar_as_uint(nir_scalar_chase_alu_src(s, 1)), 5u);
   }

   void expect_refused(const prologue &p)
   {
      build(p);
      const unsigned instrs = count_instrs();
      const unsigned shared_size = b.shader->info.shared_size;
      nir_def *addend = nir_def_as_alu(flat)->src[0].src.ssa;

      EXPECT_FALSE(agx_nir_opt_wave_id_prologue(b.shader));
      nir_validate_shader(b.shader, "refused");

      /* Nothing may be left of the attempt. */
      EXPECT_EQ(count_instrs(), instrs);
      EXPECT_EQ(b.shader->info.shared_size, shared_size);
      EXPECT_EQ(nir_def_as_alu(flat)->src[0].src.ssa, addend);
      EXPECT_FALSE(BITSET_TEST(b.shader->info.system_values_read,
                               SYSTEM_VALUE_SUBGROUP_ID));
   }

   nir_builder b;
   nir_def *out, *unknown, *base, *flat;
};

TEST_F(WaveIdPrologue, If)
{
   /* The counter's barrier goes, the scratch's stays. */
   expect_opt(prologue(), 1, 128);
   EXPECT_EQ(count(nir_intrinsic_store_shared), 1u);
   EXPECT_EQ(count(nir_intrinsic_load_shared), 1u);
}

TEST_F(WaveIdPrologue, CounterOnly)
{
   prologue p;
   p.shared_size = 4;
   p.counter = 0;
   p.scratch_mask = 0;
   expect_opt(p, 0, 0);
   EXPECT_EQ(count(nir_intrinsic_store_shared), 0u);
}

TEST_F(WaveIdPrologue, Select)
{
   prologue p;
   p.atomic = ATOMIC_SELECT;
   expect_opt(p, 1, 128);
}

TEST_F(WaveIdPrologue, ReadFirst)
{
   prologue p;
   p.read = READ_FIRST;
   expect_opt(p, 1, 128);
}

TEST_F(WaveIdPrologue, OtherLane)
{
   prologue p;
   p.lane = p.read_lane = 7;
   p.read = READ_LANE;
   expect_opt(p, 1, 128);
}

TEST_F(WaveIdPrologue, SeveralReads)
{
   prologue p;
   p.num_reads = 3;
   expect_opt(p, 1, 128);
}

TEST_F(WaveIdPrologue, InitGuards)
{
   const enum init_guard guards[] = {INIT_FIRST_LANES, INIT_ELSE};
   for (enum init_guard guard : guards) {
      SCOPED_TRACE(guard);
      prologue p;
      p.init_guard = guard;
      expect_opt(p, 1, 128);
      ralloc_free(b.shader);
      b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &agx_nir_options,
                                         "wave id");
   }
}

TEST_F(WaveIdPrologue, RefuseRacingInitializers)
{
   prologue p;
   p.init_guard = INIT_ALWAYS;
   expect_refused(p);
}

TEST_F(WaveIdPrologue, RefuseMultipleSubgroups)
{
   prologue p;
   p.wg[0] = 64;
   expect_refused(p);
}

TEST_F(WaveIdPrologue, CounterInBase)
{
   prologue p;
   p.counter_base = 500;
   expect_opt(p, 1, 128);
}

TEST_F(WaveIdPrologue, OneSubgroup)
{
   prologue p;
   p.wg[0] = 8;
   p.wg[1] = 4;
   expect_opt(p, 1, 128);
}

/* The whole lane index addresses scratch; the single subgroup has a known base. */
TEST_F(WaveIdPrologue, ScratchBoundedByInduction)
{
   prologue p;
   p.scratch_mask = ~0u;
   expect_opt(p, 1, 128);
}

/* The counter is in front of the scratch, so the shared memory stays. */
TEST_F(WaveIdPrologue, CounterNotAtEnd)
{
   prologue p;
   p.counter = 0;
   p.scratch_base = 16;
   p.shared_size = 272;
   expect_opt(p, 1, 144);
}

TEST_F(WaveIdPrologue, UnknownScratchIndex)
{
   prologue p;
   p.scratch_unknown = true;
   expect_opt(p, 1, 256);
}

TEST_F(WaveIdPrologue, UnknownScratchIndexAfterCounter)
{
   prologue p;
   p.counter = 0;
   p.scratch_base = 16;
   p.scratch_unknown = true;
   p.shared_size = 272;
   expect_opt(p, 1, 272);
}

/* The barrier has something else to order. */
TEST_F(WaveIdPrologue, BarrierStays)
{
   prologue p;
   p.scratch_before_barrier = true;
   expect_opt(p, 2, 128);
}

TEST_F(WaveIdPrologue, BarrierStaysForGlobalStore)
{
   prologue p;
   p.global_store_before_barrier = true;
   expect_opt(p, 2, 128);
}

TEST_F(WaveIdPrologue, BarrierStaysForOtherModes)
{
   prologue p;
   p.modes = (nir_variable_mode)(nir_var_mem_shared | nir_var_mem_global);
   expect_opt(p, 2, 128);
}

TEST_F(WaveIdPrologue, RefuseScratchHitsCounter)
{
   /* flat * 4 reaches the counter at byte 124. */
   prologue p;
   p.counter = 124;
   p.scratch_mask = ~0u;
   expect_refused(p);
}

TEST_F(WaveIdPrologue, RefuseUnboundedScratch)
{
   prologue p;
   p.scratch_mask = ~0u;
   p.scratch_unknown = true;
   expect_refused(p);
}

/* The offset may wrap around to the counter. */
TEST_F(WaveIdPrologue, RefuseUnboundedScratchAfterCounter)
{
   prologue p;
   p.counter = 0;
   p.scratch_base = 16;
   p.scratch_mask = ~0u;
   p.scratch_unknown = true;
   expect_refused(p);
}

TEST_F(WaveIdPrologue, RefuseCounterRead)
{
   prologue p;
   p.counter_load = true;
   expect_refused(p);
}

TEST_F(WaveIdPrologue, RefuseScratchBeforeBarrierHitsCounter)
{
   prologue p;
   p.counter = 0;
   p.scratch_base = 16;
   p.scratch_before_barrier = true;
   expect_refused(p);
}

TEST_F(WaveIdPrologue, RefusePartialSubgroup)
{
   prologue p;
   p.wg[0] = 40;
   expect_refused(p);
}

TEST_F(WaveIdPrologue, RefuseVariableWorkgroup)
{
   prologue p;
   p.wg_variable = true;
   expect_refused(p);
}

TEST_F(WaveIdPrologue, RefuseInternal)
{
   prologue p;
   p.internal = true;
   expect_refused(p);
}

TEST_F(WaveIdPrologue, RefuseQuadDerivatives)
{
   prologue p;
   p.wg[0] = 8;
   p.wg[1] = 4;
   p.quads = true;
   expect_refused(p);
}

TEST_F(WaveIdPrologue, RefuseOtherSubgroupSize)
{
   prologue p;
   p.subgroup_size = 64;
   expect_refused(p);
}

TEST_F(WaveIdPrologue, RefuseEarlyExit)
{
   prologue p;
   p.early_exit = true;
   expect_refused(p);
}

TEST_F(WaveIdPrologue, RefuseMissingInit)
{
   prologue p;
   p.init = false;
   expect_refused(p);
}

TEST_F(WaveIdPrologue, RefuseInitMayNotRun)
{
   prologue p;
   p.init_guard = INIT_UNKNOWN;
   expect_refused(p);
}

TEST_F(WaveIdPrologue, RefuseInitNeverRuns)
{
   prologue p;
   p.init_guard = INIT_NEVER;
   expect_refused(p);
}

TEST_F(WaveIdPrologue, RefuseNonzeroInit)
{
   prologue p;
   p.init_value = 32;
   expect_refused(p);
}

TEST_F(WaveIdPrologue, RefuseMissingBarrier)
{
   prologue p;
   p.barrier = false;
   expect_refused(p);
}

TEST_F(WaveIdPrologue, RefuseBarrierBeforeInit)
{
   prologue p;
   p.barrier_before_init = true;
   expect_refused(p);
}

TEST_F(WaveIdPrologue, RefuseSubgroupBarrier)
{
   prologue p;
   p.exec = SCOPE_SUBGROUP;
   expect_refused(p);
}

TEST_F(WaveIdPrologue, RefuseOtherBarrierModes)
{
   prologue p;
   p.modes = nir_var_mem_ssbo;
   expect_refused(p);
}

TEST_F(WaveIdPrologue, RefuseHalfBarriers)
{
   const nir_memory_semantics sems[] = {
      NIR_MEMORY_ACQUIRE,
      NIR_MEMORY_RELEASE,
      (nir_memory_semantics)(NIR_MEMORY_RELEASE | NIR_MEMORY_CONTROL_ARRIVE),
      (nir_memory_semantics)(NIR_MEMORY_ACQUIRE | NIR_MEMORY_CONTROL_WAIT),
   };
   for (nir_memory_semantics sem : sems) {
      SCOPED_TRACE(sem);
      prologue p;
      p.sem = sem;
      expect_refused(p);
      ralloc_free(b.shader);
      b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &agx_nir_options,
                                         "wave id");
   }
}

TEST_F(WaveIdPrologue, RefuseOtherAtomic)
{
   prologue p;
   p.op = nir_atomic_op_umax;
   expect_refused(p);
}

TEST_F(WaveIdPrologue, RefuseOtherIncrement)
{
   prologue p;
   p.add = 1;
   expect_refused(p);
}

TEST_F(WaveIdPrologue, RefuseAtomicInEveryLane)
{
   prologue p;
   p.atomic = ATOMIC_ALL;
   expect_refused(p);
}

TEST_F(WaveIdPrologue, RefuseNestedAtomic)
{
   prologue p;
   p.atomic = ATOMIC_NESTED;
   expect_refused(p);
}

TEST_F(WaveIdPrologue, RefuseAtomicInLoop)
{
   prologue p;
   p.atomic = ATOMIC_LOOP;
   expect_refused(p);
}

TEST_F(WaveIdPrologue, RefuseReadOfOtherLane)
{
   prologue p;
   p.read = READ_LANE;
   p.read_lane = 3;
   expect_refused(p);
}

/* read_first_invocation reads lane 0, which did not do the atomic. */
TEST_F(WaveIdPrologue, RefuseReadFirstOfOtherLane)
{
   prologue p;
   p.lane = 7;
   p.read = READ_FIRST;
   expect_refused(p);
}

/* Without the broadcast each lane has its own value. */
TEST_F(WaveIdPrologue, RefuseMissingBroadcast)
{
   prologue p;
   p.atomic = ATOMIC_SELECT;
   p.read = READ_RAW;
   expect_refused(p);
}

/* S1 publishes a disjoint flag after obtaining its ticket. S0 observes
 * the flag before obtaining its ticket. The flag is also exported, so an
 * execution in which S0 observes 1 must give S1 ticket 0 and S0 ticket 32.
 * This spin-free litmus does not depend on subgroup forward progress.
 */
TEST_F(WaveIdPrologue, RefuseCrossSubgroupTicketOrdering)
{
   prologue p;
   p.wg[0] = 64;
   p.shared_size = 8;
   p.counter = 4;
   p.scratch_mask = 0;

   shader_info *info = &b.shader->info;
   info->workgroup_size[0] = 64;
   info->workgroup_size[1] = info->workgroup_size[2] = 1;
   info->min_subgroup_size = info->max_subgroup_size = 32;
   info->shared_size = 8;
   out = nir_load_preamble(&b, 1, 64, .base = 0);

   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *sg = nir_load_subgroup_id(&b);
   nir_push_if(&b, nir_ieq_imm(&b, nir_load_local_invocation_index(&b), 0));
   store_shared(zero, zero);
   store_shared(zero, nir_imm_int(&b, p.counter));
   nir_pop_if(&b, NULL);
   emit_barrier(p);

   /* All S0 lanes sample the flag with an atomic; each sampled value is
    * observable in its own output. Acquire/release are memory-only fences,
    * never an execution barrier in divergent control flow.
    */
   nir_push_if(&b, nir_ieq_imm(&b, sg, 0));
   nir_def *observed = nir_shared_atomic(
      &b, 32, zero, zero, .atomic_op = nir_atomic_op_iadd);
   nir_barrier(&b, .execution_scope = SCOPE_NONE,
               .memory_scope = SCOPE_WORKGROUP,
               .memory_semantics = NIR_MEMORY_ACQUIRE,
               .memory_modes = nir_var_mem_shared);
   nir_pop_if(&b, NULL);
   observed = nir_if_phi(&b, observed, zero);

   /* The same static lane-zero atomic and broadcast for both subgroups. */
   base = emit_base(p);

   nir_push_if(&b, nir_iand(&b, nir_ieq_imm(&b, sg, 1), lane_is(0)));
   nir_barrier(&b, .execution_scope = SCOPE_NONE,
               .memory_scope = SCOPE_WORKGROUP,
               .memory_semantics = NIR_MEMORY_RELEASE,
               .memory_modes = nir_var_mem_shared);
   nir_shared_atomic(&b, 32, zero, nir_imm_int(&b, 1),
                     .atomic_op = nir_atomic_op_iadd);
   nir_pop_if(&b, NULL);

   store_global(base, 0);
   store_global(observed, 1);
   nir_validate_shader(b.shader, "ordered ticket observations");
   const unsigned atomics = count(nir_intrinsic_shared_atomic);
   ASSERT_EQ(atomics, 3u);
   EXPECT_FALSE(agx_nir_opt_wave_id_prologue(b.shader));
   nir_validate_shader(b.shader, "must retain dynamic ticket");
   EXPECT_EQ(count(nir_intrinsic_shared_atomic), atomics);
}

/* The broadcasts look different once a target has lowered them, which is what
 * the compiler runs the pass on.
 */
TEST_F(WaveIdPrologue, LoweredSubgroups)
{
   const enum agx_chip chips[] = {AGX_CHIP_G13G, AGX_CHIP_G17P, AGX_CHIP_G17S};
   const enum atomic_form forms[] = {ATOMIC_IF, ATOMIC_SELECT};
   const enum read_form reads[] = {READ_FIRST, READ_FIRST_INVOCATION};

   for (enum agx_chip chip : chips) {
      for (enum atomic_form form : forms) {
         for (enum read_form read : reads) {
            SCOPED_TRACE(testing::Message()
                         << "chip " << chip << " form " << form << " read "
                         << read);
            prologue p;
            p.atomic = form;
            p.read = read;
            build(p);
            agx_preprocess_nir_native(b.shader, chip);
            EXPECT_EQ(count(nir_intrinsic_shared_atomic), 1u);
            EXPECT_TRUE(agx_nir_opt_wave_id_prologue(b.shader));
            nir_validate_shader(b.shader, "wave id");
            EXPECT_EQ(count(nir_intrinsic_shared_atomic), 0u);
            EXPECT_EQ(b.shader->info.shared_size, 128u);

            ralloc_free(b.shader);
            b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                               &agx_nir_options, "wave id");
         }
      }
   }
}

} // namespace
