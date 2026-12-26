/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Tests for agx_nir_opt_hoist_if_loads: what must move, how far, and what must
 * stay because some lane would then run a load that it did not run before.
 */

#include <stdio.h>
#include <stdlib.h>
#include "compiler/nir/nir_builder.h"
#include "agx_nir.h"

static unsigned failures;

#define CHECK(cond)                                                            \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "%s:%d: %s: CHECK(%s) failed\n", __FILE__, __LINE__,  \
                 b->shader->info.name, #cond);                                 \
         failures++;                                                           \
      }                                                                        \
   } while (0)

/* Loads at control flow depth `depth`, or all of them with depth < 0. */
static unsigned
count_loads(nir_builder *b, int depth)
{
   unsigned n = 0;
   nir_foreach_block(block, b->impl) {
      int d = 0;
      for (nir_cf_node *node = block->cf_node.parent;
           node->type != nir_cf_node_function; node = node->parent)
         d++;
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
         if ((op == nir_intrinsic_load_agx ||
              op == nir_intrinsic_load_constant_agx) &&
             (depth < 0 || d == depth))
            n++;
      }
   }
   return n;
}

static bool
run(nir_builder *b)
{
   nir_opt_cse(b->shader);
   nir_validate_shader(b->shader, "before the pass");
   const bool progress = agx_nir_opt_hoist_if_loads(b->shader);
   nir_validate_shader(b->shader, "after the pass");
   return progress;
}

static bool
run_no_cse(nir_builder *b)
{
   nir_validate_shader(b->shader, "before the pass");
   const bool progress = agx_nir_opt_hoist_if_loads(b->shader);
   nir_validate_shader(b->shader, "after the pass");
   return progress;
}

static nir_def *
load(nir_builder *b, nir_def *base, nir_def *index, unsigned comps)
{
   return nir_load_constant_agx(b, comps, 32, base, index,
                                .format = PIPE_FORMAT_R32_UINT);
}

/* What all arms share, from in front of all control flow: a number that differs
 * between lanes, so that conditions on it diverge, and an address. */
static nir_def *lane, *address;

static nir_builder
begin(mesa_shader_stage stage, const char *name)
{
   nir_builder b = nir_builder_init_simple_shader(stage, NULL, "%s", name);
   lane = stage == MESA_SHADER_FRAGMENT
             ? nir_u2u32(&b, nir_channel(&b, nir_load_pixel_coord(&b), 0))
             : nir_load_local_invocation_index(&b);
   address = nir_load_preamble(&b, 1, 64, .base = 0);
   return b;
}

static void
store(nir_builder *b, nir_def *value)
{
   nir_store_agx(b, value, nir_load_preamble(b, 1, 64, .base = 8), lane,
                 .format = PIPE_FORMAT_R32_UINT);
}

/* What the shaders behind a switch have in common: a pointer from the record,
 * then data behind it. `own` tells them apart. */
static nir_def *
shader_body(nir_builder *b, unsigned own)
{
   nir_def *record = load(b, address, nir_ishl_imm(b, lane, 2), 1);
   nir_def *index = nir_iadd_imm(b, nir_imul_imm(b, record, 12), 7);
   nir_def *data = load(b, address, index, 1);
   return nir_iadd_imm(b, nir_imul_imm(b, data, 3 + own), own);
}

/* Like the driver's switch: halves of [0, n), then one shader each. */
static nir_def *
emit_switch(nir_builder *b, nir_def *key, unsigned lo, unsigned n,
            bool null_last)
{
   if (n == 1)
      return null_last ? nir_imm_int(b, 0) : shader_body(b, lo);

   nir_push_if(b, nir_ult_imm(b, key, lo + n / 2));
   nir_def *x = emit_switch(b, key, lo, n / 2, false);
   nir_push_else(b, NULL);
   nir_def *y = emit_switch(b, key, lo + n / 2, n - n / 2, null_last);
   nir_pop_if(b, NULL);
   return nir_if_phi(b, x, y);
}

static void
test_switch(bool null_last)
{
   nir_builder builder =
      begin(MESA_SHADER_COMPUTE, null_last ? "null shader" : "switch");
   nir_builder *b = &builder;
   nir_def *key = nir_iand_imm(b, lane, 7);
   store(b, emit_switch(b, key, 0, 8, null_last));

   CHECK(count_loads(b, -1) == (null_last ? 14 : 16));
   CHECK(run(b));
   if (null_last) {
      /* The loads stay clear of the lanes that have no shader: they climb to
       * the top of [0, 4), of [4, 6), and not beyond the shader of 6. */
      CHECK(count_loads(b, 0) == 0);
      CHECK(count_loads(b, 1) == 2);
      CHECK(count_loads(b, 2) == 2);
      CHECK(count_loads(b, 3) == 2);
      CHECK(count_loads(b, -1) == 6);
   } else {
      CHECK(count_loads(b, 0) == 2);
      CHECK(count_loads(b, -1) == 2);
   }
   CHECK(!run(b));
   ralloc_free(b->shader);
}

enum arm {
   ARM_PLAIN,
   ARM_LATER_BLOCK,     /* behind an if that all lanes get past */
   ARM_AFTER_BREAK,     /* only for lanes that did not leave the loop */
   ARM_AFTER_LOOP,      /* behind a loop, which need not end */
   ARM_AFTER_TERMINATE, /* only for lanes that are still there */
   ARM_CONDITIONAL,     /* in an if of the arm */
   ARM_WRITABLE,        /* from memory that may change */
   ARM_OTHER_BASE,
   ARM_OTHER_ADDRESS,
   ARM_LOCAL_INPUT, /* from an address that differs behind a phi */
};

static nir_def *
emit_arm(nir_builder *b, enum arm kind, nir_def *x)
{
   switch (kind) {
   case ARM_LATER_BLOCK:
      nir_push_if(b, nir_ieq_imm(b, x, 77));
      store(b, x);
      nir_pop_if(b, NULL);
      break;
   case ARM_AFTER_BREAK:
      nir_push_if(b, nir_ieq_imm(b, x, 77));
      nir_jump(b, nir_jump_break);
      nir_pop_if(b, NULL);
      break;
   case ARM_AFTER_LOOP:
      nir_push_loop(b);
      nir_break_if(b,
                   nir_ieq_imm(b, load(b, address, nir_imm_int(b, 5), 1), 77));
      nir_pop_loop(b, NULL);
      break;
   case ARM_AFTER_TERMINATE:
      nir_terminate_if(b, nir_ieq_imm(b, x, 77));
      break;
   case ARM_CONDITIONAL: {
      nir_push_if(b, nir_ieq_imm(b, x, 77));
      nir_def *value = load(b, address, x, 1);
      nir_pop_if(b, NULL);
      return nir_if_phi(b, value, x);
   }
   case ARM_WRITABLE:
      return nir_load_agx(b, 1, 32, address, x, .format = PIPE_FORMAT_R32_UINT);
   case ARM_OTHER_BASE:
      return nir_load_constant_agx(b, 1, 32, address, x, .base = 1,
                                   .format = PIPE_FORMAT_R32_UINT);
   case ARM_OTHER_ADDRESS:
      x = nir_iadd_imm(b, x, 1);
      break;
   case ARM_LOCAL_INPUT: {
      nir_push_if(b, nir_ieq_imm(b, x, 77));
      nir_def *other = nir_iadd_imm(b, x, 5);
      nir_pop_if(b, NULL);
      x = nir_if_phi(b, other, x);
      break;
   }
   default:
      break;
   }

   return load(b, address, x, 1);
}

static void
test_arms(const char *name, enum arm t, enum arm e, bool divergent, bool expect)
{
   nir_builder builder = begin(
      t == ARM_AFTER_TERMINATE ? MESA_SHADER_FRAGMENT : MESA_SHADER_COMPUTE,
      name);
   nir_builder *b = &builder;
   nir_def *key = divergent ? lane : nir_load_preamble(b, 1, 32, .base = 16);

   nir_push_loop(b);
   nir_push_if(b, nir_ult_imm(b, key, 4));
   nir_def *vt = nir_iadd_imm(b, emit_arm(b, t, lane), 1);
   nir_push_else(b, NULL);
   nir_def *ve = nir_imul_imm(b, emit_arm(b, e, lane), 5);
   nir_pop_if(b, NULL);
   nir_def *value = nir_if_phi(b, vt, ve);
   store(b, value);
   nir_jump(b, nir_jump_break);
   nir_pop_loop(b, NULL);

   const unsigned before = count_loads(b, -1);
   CHECK(run(b) == expect);
   CHECK(count_loads(b, -1) == before - expect);
   CHECK(count_loads(b, 1) == expect);
   ralloc_free(b->shader);
}

/* Lanes that all take the same arm run only that one: nothing is gained, and
 * the results would be live for longer. Also next to an if that does gain. */
static void
test_uniform_beside_divergent(void)
{
   nir_builder builder = begin(MESA_SHADER_COMPUTE, "uniform beside divergent");
   nir_builder *b = &builder;
   nir_def *key[] = {lane, nir_load_preamble(b, 1, 32, .base = 16)};

   for (unsigned i = 0; i < 2; ++i) {
      nir_def *index = nir_iadd_imm(b, lane, 100 * i);
      nir_push_if(b, nir_ult_imm(b, key[i], 4));
      nir_def *x = nir_iadd_imm(b, load(b, address, index, 1), 1);
      nir_push_else(b, NULL);
      nir_def *y = nir_imul_imm(b, load(b, address, index, 1), 5);
      nir_pop_if(b, NULL);
      store(b, nir_if_phi(b, x, y));
   }

   CHECK(run(b));
   CHECK(count_loads(b, 0) == 1);
   CHECK(count_loads(b, 1) == 2);
   ralloc_free(b->shader);
}

/* Far more in common than there are registers for. */
static void
test_budget(void)
{
   nir_builder builder = begin(MESA_SHADER_COMPUTE, "budget");
   nir_builder *b = &builder;
   enum { LOADS = 24 };
   nir_def *sum[2];

   nir_push_if(b, nir_ult_imm(b, lane, 4));
   for (unsigned arm = 0; arm < 2; ++arm) {
      if (arm)
         nir_push_else(b, NULL);
      /* All are live at once: they are read last to first. */
      nir_def *value[LOADS];
      for (unsigned i = 0; i < LOADS; ++i)
         value[i] = load(b, address, nir_iadd_imm(b, lane, 16 * i), 4);
      sum[arm] = nir_imm_ivec4(b, arm, 0, 0, 0);
      for (unsigned i = LOADS; i-- > 0;)
         sum[arm] = arm ? nir_ixor(b, sum[arm], value[i])
                        : nir_iadd(b, sum[arm], value[i]);
   }
   nir_pop_if(b, NULL);
   store(b, nir_channel(b, nir_if_phi(b, sum[0], sum[1]), 0));

   /* Eight vectors of eight halves. */
   CHECK(run(b));
   CHECK(count_loads(b, 0) == 8);
   CHECK(count_loads(b, 1) == 2 * (LOADS - 8));
   ralloc_free(b->shader);
}

/* The arm needs most of the registers before it loads: a result that is live
 * from the start would come on top. */
static void
test_pressure(bool crowded)
{
   nir_builder builder =
      begin(MESA_SHADER_COMPUTE, crowded ? "crowded" : "roomy");
   nir_builder *b = &builder;
   nir_def *x = lane, *result[2];
   const unsigned count = crowded ? 56 : 8;

   nir_push_if(b, nir_ult_imm(b, x, 4));
   for (unsigned arm = 0; arm < 2; ++arm) {
      if (arm)
         nir_push_else(b, NULL);
      nir_def *value[56];
      for (unsigned i = 0; i < count; ++i)
         value[i] = nir_imul_imm(b, x, 3 + 2 * i + 1000 * arm);
      nir_def *sum = x;
      for (unsigned i = count; i-- > 0;)
         sum = nir_ixor(b, nir_ishl_imm(b, sum, 1), value[i]);
      nir_push_if(b, nir_ieq_imm(b, sum, 77));
      store(b, sum);
      nir_pop_if(b, NULL);
      result[arm] = nir_iadd(b, sum, load(b, address, x, 1));
   }
   nir_pop_if(b, NULL);
   store(b, nir_if_phi(b, result[0], result[1]));

   CHECK(run(b) == !crowded);
   CHECK(count_loads(b, 0) == !crowded);
   ralloc_free(b->shader);
}

/* Pre-dominating defs whose last uses inside both arms move to `pre` free
 * their registers before the if instead of inside it. If a surviving use (such
 * as after the if) keeps them alive, hoisting must not exceed the budget. */
static void
test_killed_pre_def(bool used_after)
{
   nir_builder builder = begin(
      MESA_SHADER_COMPUTE,
      used_after ? "killed pre-def kept alive" : "killed pre-def freed");
   nir_builder *b = &builder;

   enum { KEEP = 50, DEAD = 8 };
   nir_def *keep[KEEP], *dead[DEAD];
   for (unsigned i = 0; i < KEEP; ++i)
      keep[i] = nir_imul_imm(b, lane, 3 + 2 * i);
   for (unsigned i = 0; i < DEAD; ++i)
      dead[i] = nir_imul_imm(b, lane, 501 + 2 * i);

   /* Raise shader peak to 128 halves (RT register budget) so headroom at pre
    * is strictly < 8 halves (the size of the vec4 load), while freeing the
    * 16 halves of dead[0..7] yields negative net pressure. */
   nir_def *tmp0 = nir_iadd_imm(b, lane, 11);
   nir_def *tmp1 = nir_iadd_imm(b, lane, 13);
   nir_def *tmp2 = nir_iadd_imm(b, lane, 17);
   nir_def *extra = nir_ixor(b, nir_iadd(b, tmp0, tmp1), tmp2);

   nir_def *arm_res[2];
   nir_push_if(b, nir_ult_imm(b, lane, 4));
   for (unsigned arm = 0; arm < 2; ++arm) {
      if (arm)
         nir_push_else(b, NULL);
      /* Arm-specific work before the common load sets arm_peak above
       * s->out[pre] so a positive net live delta (+8) exceeds then_limit/
       * else_limit, whereas killing dead[0..7] (-16 + 8 = -8) fits. */
      nir_def *t0 = nir_imul_imm(b, extra, 3 + arm);
      nir_def *t1 = nir_imul_imm(b, extra, 5 + arm);
      nir_def *t2 = nir_imul_imm(b, extra, 7 + arm);
      nir_def *t3 = nir_imul_imm(b, extra, 11 + arm);
      nir_def *t4 = nir_imul_imm(b, extra, 13 + arm);
      nir_def *t5 = nir_imul_imm(b, extra, 17 + arm);
      nir_def *arm_pre = nir_ixor(b, nir_ixor(b, nir_iadd(b, t0, t1),
                                              nir_iadd(b, t2, t3)),
                                  nir_iadd(b, t4, t5));

      nir_def *a0 = nir_iadd(b, dead[0], dead[1]);
      nir_def *a1 = nir_iadd(b, dead[2], dead[3]);
      nir_def *a2 = nir_iadd(b, dead[4], dead[5]);
      nir_def *a3 = nir_iadd(b, dead[6], dead[7]);
      nir_def *idx = nir_iadd(b, nir_iadd(b, a0, a1), nir_iadd(b, a2, a3));
      nir_def *v = load(b, address, idx, 4);
      nir_def *s = nir_iadd(b, nir_channel(b, v, 0), nir_channel(b, v, 1));
      s = nir_iadd(b, s, nir_iadd(b, nir_channel(b, v, 2), nir_channel(b, v, 3)));
      arm_res[arm] = arm ? nir_ixor(b, s, arm_pre) : nir_iadd(b, s, arm_pre);
   }
   nir_pop_if(b, NULL);

   nir_def *out = nir_if_phi(b, arm_res[0], arm_res[1]);
   for (unsigned i = KEEP; i-- > 0;)
      out = nir_ixor(b, out, keep[i]);
   if (used_after) {
      for (unsigned i = DEAD; i-- > 0;)
         out = nir_ixor(b, out, dead[i]);
   }
   store(b, out);

   CHECK(run(b) == !used_after);
   CHECK(count_loads(b, 0) == !used_after);
   ralloc_free(b->shader);
}

/* More than MAX_TRIES (32) higher-live candidate prefixes must not starve a
 * lower-live prefix earlier in the arm. */
static void
test_smart_tries(void)
{
   nir_builder builder = begin(MESA_SHADER_COMPUTE, "smart tries");
   nir_builder *b = &builder;

   enum { EXTRA = 40, CROWD = 56 };
   nir_def *arm_res[2];
   nir_push_if(b, nir_ult_imm(b, lane, 4));
   for (unsigned arm = 0; arm < 2; ++arm) {
      if (arm)
         nir_push_else(b, NULL);

      /* First load: only 2 halves live — fits within arm headroom. */
      nir_def *v0 = load(b, address, lane, 1);

      /* Second load: 8 halves live across the crowded section — exceeds
       * headroom. Followed by 40 scalar loads folded into one accumulator so
       * every trailing prefix stays within MAX_LIVE_HALVES (64) at >= 10
       * halves live, creating > 32 failing prefixes ahead of v0. */
      nir_def *big = load(b, address, nir_iadd_imm(b, lane, 100), 4);
      nir_def *acc = nir_channel(b, big, 0);
      for (unsigned i = 0; i < EXTRA; ++i) {
         nir_def *li = load(b, address, nir_iadd_imm(b, lane, 200 + i), 1);
         acc = nir_ixor(b, acc, li);
      }

      /* Crowded section before the loads are consumed: leaves headroom for v0
       * (2 halves) but not for big + acc (10 halves). */
      nir_def *crowd[CROWD];
      for (unsigned i = 0; i < CROWD; ++i)
         crowd[i] = nir_imul_imm(b, lane, 3 + 2 * i + 1000 * arm);
      nir_def *csum = lane;
      for (unsigned i = CROWD; i-- > 0;)
         csum = nir_ixor(b, nir_ishl_imm(b, csum, 1), crowd[i]);

      nir_def *bsum = nir_iadd(
         b, nir_iadd(b, nir_channel(b, big, 0), nir_channel(b, big, 1)),
         nir_iadd(b, nir_channel(b, big, 2), nir_channel(b, big, 3)));
      nir_def *tot = nir_iadd(b, nir_iadd(b, v0, acc), nir_iadd(b, bsum, csum));
      arm_res[arm] = arm ? nir_ixor(b, tot, lane) : nir_iadd(b, tot, lane);
   }
   nir_pop_if(b, NULL);
   store(b, nir_if_phi(b, arm_res[0], arm_res[1]));

   CHECK(run(b));
   CHECK(count_loads(b, 0) == 1);
   ralloc_free(b->shader);
}

static unsigned
count_atomics(nir_builder *b, int depth)
{
   unsigned n = 0;
   nir_foreach_block(block, b->impl) {
      int d = 0;
      for (nir_cf_node *node = block->cf_node.parent;
           node->type != nir_cf_node_function; node = node->parent)
         d++;
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         if (nir_instr_as_intrinsic(instr)->intrinsic ==
                nir_intrinsic_global_atomic_agx &&
             (depth < 0 || d == depth))
            n++;
      }
   }
   return n;
}

static nir_def *
emit_guarded_switch(nir_builder *b, nir_def *key, nir_def *flag,
                    unsigned lo, unsigned n)
{
   if (n == 1) {
      nir_push_if(b, flag);
      nir_def *v = load(b, address, nir_ishl_imm(b, lane, 2), 1);
      nir_pop_if(b, NULL);
      nir_def *gv = nir_if_phi(b, v, nir_imm_int(b, 0));

      nir_push_if(b, flag);
      nir_global_atomic_agx(b, 32, address, lane, nir_imm_int(b, 1),
                            .atomic_op = nir_atomic_op_iadd);
      nir_pop_if(b, NULL);

      return nir_iadd_imm(b, nir_imul_imm(b, gv, 3 + lo), lo);
   }

   nir_push_if(b, nir_ult_imm(b, key, lo + n / 2));
   nir_def *x = emit_guarded_switch(b, key, flag, lo, n / 2);
   nir_push_else(b, NULL);
   nir_def *y = emit_guarded_switch(b, key, flag, lo + n / 2, n - n / 2);
   nir_pop_if(b, NULL);
   return nir_if_phi(b, x, y);
}

/* Identical leading single-block if diamonds containing guarded loads and
 * fire-and-forget commutative atomics climb a divergent switch tree. */
static void
test_leading_if_hoist(void)
{
   nir_builder builder = begin(MESA_SHADER_COMPUTE, "leading if hoist");
   nir_builder *b = &builder;
   nir_def *key = nir_iand_imm(b, lane, 3);
   nir_def *flag = nir_ine_imm(b, nir_iand_imm(b, lane, 8), 0);
   store(b, emit_guarded_switch(b, key, flag, 0, 4));

   CHECK(count_loads(b, -1) == 4);
   CHECK(count_atomics(b, -1) == 4);
   CHECK(run(b));
   /* Both guarded diamonds climb to depth 1 (inside their hoisted if at top). */
   CHECK(count_loads(b, -1) == 1);
   CHECK(count_loads(b, 1) == 1);
   CHECK(count_atomics(b, -1) == 1);
   CHECK(count_atomics(b, 1) == 1);
   CHECK(!run(b));
   ralloc_free(b->shader);
}

enum cf_neg_kind {
   CF_NEG_ATOMIC_USED,
   CF_NEG_ATOMIC_XCHG,
   CF_NEG_ATOMIC_VOLATILE,
   CF_NEG_WRITABLE_LOAD,
   CF_NEG_BARRIER,
   CF_NEG_DIFF_COND,
};

static void
test_leading_if_safety(const char *name, enum cf_neg_kind kind)
{
   nir_builder builder = begin(MESA_SHADER_COMPUTE, name);
   nir_builder *b = &builder;
   nir_def *flag0 = nir_ine_imm(b, nir_iand_imm(b, lane, 8), 0);
   nir_def *flag1 = nir_ine_imm(b, nir_iand_imm(b, lane, 16), 0);
   nir_def *arm_res[2];

   nir_push_if(b, nir_ult_imm(b, lane, 4));
   for (unsigned arm = 0; arm < 2; ++arm) {
      if (arm)
         nir_push_else(b, NULL);

      nir_def *cond = (kind == CF_NEG_DIFF_COND && arm) ? flag1 : flag0;
      nir_push_if(b, cond);
      nir_def *inner = nir_imm_int(b, 0);
      switch (kind) {
      case CF_NEG_ATOMIC_USED:
         inner = nir_global_atomic_agx(b, 32, address, lane, nir_imm_int(b, 1),
                                       .atomic_op = nir_atomic_op_iadd);
         break;
      case CF_NEG_ATOMIC_XCHG:
         nir_global_atomic_agx(b, 32, address, lane, nir_imm_int(b, 1),
                               .atomic_op = nir_atomic_op_xchg);
         break;
      case CF_NEG_ATOMIC_VOLATILE:
         nir_global_atomic_agx(b, 32, address, lane, nir_imm_int(b, 1),
                               .atomic_op = nir_atomic_op_iadd,
                               .access = ACCESS_VOLATILE);
         break;
      case CF_NEG_WRITABLE_LOAD:
         inner = nir_load_agx(b, 1, 32, address, lane,
                              .format = PIPE_FORMAT_R32_UINT);
         break;
      case CF_NEG_BARRIER:
         inner = load(b, address, lane, 1);
         nir_barrier(b, .execution_scope = SCOPE_SUBGROUP);
         break;
      case CF_NEG_DIFF_COND:
         inner = load(b, address, lane, 1);
         break;
      }
      nir_pop_if(b, NULL);
      nir_def *phi = nir_if_phi(b, inner, nir_imm_int(b, 0));
      arm_res[arm] = arm ? nir_imul_imm(b, phi, 5) : nir_iadd_imm(b, phi, 1);
   }
   nir_pop_if(b, NULL);
   store(b, nir_if_phi(b, arm_res[0], arm_res[1]));

   const unsigned loads_before = count_loads(b, -1);
   const unsigned atomics_before = count_atomics(b, -1);
   CHECK(!run(b));
   CHECK(count_loads(b, -1) == loads_before);
   CHECK(count_atomics(b, -1) == atomics_before);
   ralloc_free(b->shader);
}

/* Trigger 1: two distinct load_consts in ift_t / ift_e matching a single
 * shared load_const in be_lead must not pair the shared instruction twice or
 * double-remove it. */
static void
test_leading_if_no_double_remove(void)
{
   nir_builder builder =
      begin(MESA_SHADER_COMPUTE, "leading if no double remove");
   nir_builder *b = &builder;
   nir_def *flag = nir_ine_imm(b, nir_iand_imm(b, lane, 8), 0);
   nir_def *arm_res[2];

   nir_push_if(b, nir_ult_imm(b, lane, 4));
   {
      nir_push_if(b, flag);
      nir_def *sit1 = nir_imm_int(b, 42);
      nir_def *vt = nir_load_constant_agx(b, 1, 32, address, sit1, .base = 0,
                                          .format = PIPE_FORMAT_R32_UINT);
      nir_push_else(b, NULL);
      nir_def *sit2 = nir_imm_int(b, 42);
      nir_def *ve = nir_load_constant_agx(b, 1, 32, address, sit2, .base = 1,
                                          .format = PIPE_FORMAT_R32_UINT);
      nir_pop_if(b, NULL);
      nir_def *phi = nir_if_phi(b, vt, ve);
      arm_res[0] = nir_iadd_imm(b, phi, 1);
   }
   nir_push_else(b, NULL);
   {
      nir_def *sie = nir_imm_int(b, 42);
      nir_push_if(b, flag);
      nir_def *vt = nir_load_constant_agx(b, 1, 32, address, sie, .base = 0,
                                          .format = PIPE_FORMAT_R32_UINT);
      nir_push_else(b, NULL);
      nir_def *ve = nir_load_constant_agx(b, 1, 32, address, sie, .base = 1,
                                          .format = PIPE_FORMAT_R32_UINT);
      nir_pop_if(b, NULL);
      nir_def *phi = nir_if_phi(b, vt, ve);
      arm_res[1] = nir_imul_imm(b, phi, 5);
   }
   nir_pop_if(b, NULL);
   store(b, nir_if_phi(b, arm_res[0], arm_res[1]));

   const unsigned loads_before = count_loads(b, -1);
   CHECK(!run_no_cse(b));
   CHECK(count_loads(b, -1) == loads_before);
   ralloc_free(b->shader);
}

/* Trigger 2: arm-local %a matched against pre-dominating %a_pre must not
 * poison the pre-available map and allow %b = ineg %a (in ift_t) to hoist to
 * pre when matching %b_lead = ineg %a_pre (in be_lead). */
static void
test_leading_if_no_dom_violation(void)
{
   nir_builder builder =
      begin(MESA_SHADER_COMPUTE, "leading if no dom violation");
   nir_builder *b = &builder;
   nir_def *flag = nir_ine_imm(b, nir_iand_imm(b, lane, 8), 0);
   nir_def *a_pre = nir_imm_int(b, 1);
   nir_def *zero = nir_imm_int(b, 0);
   nir_def *arm_res[2];

   nir_push_if(b, nir_ult_imm(b, lane, 4));
   {
      nir_push_if(b, flag);
      nir_def *a = nir_imm_int(b, 1);
      nir_def *b_local = nir_ineg(b, a);
      nir_def *x1 = load(b, address, a, 1);
      nir_def *x2 = load(b, address, b_local, 1);
      nir_def *sum = nir_iadd(b, x1, x2);
      nir_pop_if(b, NULL);
      nir_def *phi = nir_if_phi(b, sum, zero);
      arm_res[0] = nir_iadd_imm(b, phi, 1);
   }
   nir_push_else(b, NULL);
   {
      nir_def *b_lead = nir_ineg(b, a_pre);
      nir_push_if(b, flag);
      nir_def *a_e = nir_imm_int(b, 1);
      nir_def *b_e = nir_ineg(b, a_e);
      (void)b_e;
      nir_def *x1 = load(b, address, a_pre, 1);
      nir_def *x2 = load(b, address, b_lead, 1);
      nir_def *sum = nir_iadd(b, x1, x2);
      nir_pop_if(b, NULL);
      nir_def *phi = nir_if_phi(b, sum, zero);
      arm_res[1] = nir_imul_imm(b, phi, 5);
   }
   nir_pop_if(b, NULL);
   store(b, nir_if_phi(b, arm_res[0], arm_res[1]));

   const unsigned loads_before = count_loads(b, -1);
   CHECK(!run_no_cse(b));
   CHECK(count_loads(b, -1) == loads_before);
   ralloc_free(b->shader);
}

/* Defensive guard: if the then-side atomic is unused but the else-side atomic
 * has a use, cf_hoist_intr_ok(ae) must reject hoisting. */
static void
test_leading_if_asymmetric_atomic_used(void)
{
   nir_builder builder =
      begin(MESA_SHADER_COMPUTE, "leading if asymmetric atomic used");
   nir_builder *b = &builder;
   nir_def *flag = nir_ine_imm(b, nir_iand_imm(b, lane, 8), 0);
   nir_def *zero = nir_imm_int(b, 0);
   nir_def *arm_res[2];

   nir_push_if(b, nir_ult_imm(b, lane, 4));
   {
      nir_push_if(b, flag);
      nir_global_atomic_agx(b, 32, address, lane, nir_imm_int(b, 1),
                            .atomic_op = nir_atomic_op_iadd);
      nir_pop_if(b, NULL);
      nir_def *phi = nir_if_phi(b, zero, zero);
      arm_res[0] = nir_iadd_imm(b, phi, 1);
   }
   nir_push_else(b, NULL);
   {
      nir_push_if(b, flag);
      nir_def *ret = nir_global_atomic_agx(b, 32, address, lane,
                                           nir_imm_int(b, 1),
                                           .atomic_op = nir_atomic_op_iadd);
      nir_pop_if(b, NULL);
      nir_def *phi = nir_if_phi(b, ret, zero);
      arm_res[1] = nir_imul_imm(b, phi, 5);
   }
   nir_pop_if(b, NULL);
   store(b, nir_if_phi(b, arm_res[0], arm_res[1]));

   const unsigned atomics_before = count_atomics(b, -1);
   CHECK(!run_no_cse(b));
   CHECK(count_atomics(b, -1) == atomics_before);
   ralloc_free(b->shader);
}

/* Cumulative live halves across consecutive hoisted leading diamonds at an if
 * are bounded by MAX_CF_HOIST_CUMULATIVE_HALVES (32 = four vec4 diamonds). */
static void
test_leading_if_cumulative_budget(void)
{
   nir_builder builder =
      begin(MESA_SHADER_COMPUTE, "leading if cumulative budget");
   nir_builder *b = &builder;
   nir_def *flag = nir_ine_imm(b, nir_iand_imm(b, lane, 8), 0);
   nir_def *zero = nir_imm_ivec4(b, 0, 0, 0, 0);
   enum { DIAMONDS = 6 };
   nir_def *arm_res[2];

   nir_push_if(b, nir_ult_imm(b, lane, 4));
   for (unsigned arm = 0; arm < 2; ++arm) {
      if (arm)
         nir_push_else(b, NULL);
      nir_def *vals[DIAMONDS];
      for (unsigned i = 0; i < DIAMONDS; ++i) {
         nir_push_if(b, flag);
         nir_def *v = load(b, address, nir_iadd_imm(b, lane, 16 * (i + 1)), 4);
         nir_pop_if(b, NULL);
         vals[i] = nir_if_phi(b, v, zero);
      }
      nir_def *acc = vals[0];
      for (unsigned i = 1; i < DIAMONDS; ++i)
         acc = arm ? nir_ixor(b, acc, vals[i]) : nir_iadd(b, acc, vals[i]);
      arm_res[arm] = nir_channel(b, acc, 0);
   }
   nir_pop_if(b, NULL);
   store(b, nir_if_phi(b, arm_res[0], arm_res[1]));

   CHECK(count_loads(b, -1) == 2 * DIAMONDS);
   CHECK(run(b));
   CHECK(count_loads(b, 1) == 4);
   CHECK(count_loads(b, 2) == 2 * (DIAMONDS - 4));
   CHECK(count_loads(b, -1) == 4 + 2 * (DIAMONDS - 4));
   ralloc_free(b->shader);
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();

   test_switch(false);
   test_switch(true);

   test_arms("plain", ARM_PLAIN, ARM_PLAIN, true, true);
   test_arms("later block", ARM_LATER_BLOCK, ARM_PLAIN, true, true);
   test_arms("later blocks", ARM_LATER_BLOCK, ARM_LATER_BLOCK, true, true);
   test_arms("uniform", ARM_PLAIN, ARM_PLAIN, false, false);
   test_arms("break, then", ARM_AFTER_BREAK, ARM_PLAIN, true, false);
   test_arms("break, else", ARM_PLAIN, ARM_AFTER_BREAK, true, false);
   test_arms("loop", ARM_AFTER_LOOP, ARM_PLAIN, true, false);
   test_arms("terminate", ARM_AFTER_TERMINATE, ARM_PLAIN, true, false);
   test_arms("conditional", ARM_CONDITIONAL, ARM_PLAIN, true, false);
   test_arms("writable", ARM_WRITABLE, ARM_WRITABLE, true, false);
   test_arms("other base", ARM_OTHER_BASE, ARM_PLAIN, true, false);
   test_arms("other address", ARM_OTHER_ADDRESS, ARM_PLAIN, true, false);
   test_arms("local input", ARM_LOCAL_INPUT, ARM_LOCAL_INPUT, true, false);

   test_uniform_beside_divergent();
   test_budget();
   test_pressure(false);
   test_pressure(true);
   test_killed_pre_def(false);
   test_killed_pre_def(true);
   test_smart_tries();
   test_leading_if_hoist();
   test_leading_if_safety("leading if atomic used", CF_NEG_ATOMIC_USED);
   test_leading_if_safety("leading if atomic xchg", CF_NEG_ATOMIC_XCHG);
   test_leading_if_safety("leading if atomic volatile", CF_NEG_ATOMIC_VOLATILE);
   test_leading_if_safety("leading if writable load", CF_NEG_WRITABLE_LOAD);
   test_leading_if_safety("leading if barrier", CF_NEG_BARRIER);
   test_leading_if_safety("leading if diff cond", CF_NEG_DIFF_COND);
   test_leading_if_no_double_remove();
   test_leading_if_no_dom_violation();
   test_leading_if_asymmetric_atomic_used();
   test_leading_if_cumulative_budget();

   glsl_type_singleton_decref();

   if (failures)
      fprintf(stderr, "%u checks failed\n", failures);
   return failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
