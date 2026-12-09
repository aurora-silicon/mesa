/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Tests for agx_nir_opt_bcsel_guard:
 *  - folds nested intra-block bcsel chains when inner bcsel is dead outside guard
 *  - propagates boolean implications through inot, iand, ior, and const-arm bcsel
 *  - folds bcsel proven by an enclosing nir_if branch condition
 *  - refuses to fold when a use escapes outside the guard or flows into udiv
 *  - preserves non-zero-pressure arms on surviving bcsels to avoid duplicating live ranges
 */

#include "agx_nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/format/u_format.h"
#include <stdio.h>
#include <stdlib.h>

static unsigned failures;

#define CHECK(cond)                                                          \
   do {                                                                      \
      if (!(cond)) {                                                         \
         fprintf(stderr, "%s:%d: CHECK(%s) failed\n", __FILE__, __LINE__,   \
                 #cond);                                                     \
         failures++;                                                         \
      }                                                                      \
   } while (0)

static unsigned
count_alu_op(const nir_shader *s, nir_op op)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_alu &&
                nir_instr_as_alu(instr)->op == op)
               n++;
         }
      }
   }
   return n;
}

static void
test_nested_intra_block_chain(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "bcsel_guard_nested");

   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *x = nir_channel(&b, gid, 0);
   nir_def *y = nir_channel(&b, gid, 1);
   nir_def *z = nir_channel(&b, gid, 2);
   nir_def *cond = nir_ine_imm(&b, x, 0);

   nir_def *inner = nir_bcsel(&b, cond, y, z);
   nir_def *sum = nir_iadd(&b, inner, x);
   nir_def *outer = nir_bcsel(&b, cond, x, sum);

   nir_store_agx(&b, outer, base, nir_imm_int(&b, 0),
                 .format = PIPE_FORMAT_R32_UINT);

   CHECK(count_alu_op(b.shader, nir_op_bcsel) == 2);
   bool progress = agx_nir_opt_bcsel_guard(b.shader);
   CHECK(progress);
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "nested");
   CHECK(count_alu_op(b.shader, nir_op_bcsel) == 1);

   ralloc_free(b.shader);
}

static void
test_boolean_implication_chain(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "bcsel_guard_implication");

   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *x = nir_channel(&b, gid, 0);
   nir_def *y = nir_channel(&b, gid, 1);
   nir_def *z = nir_channel(&b, gid, 2);
   nir_def *c1 = nir_ine_imm(&b, x, 0);
   nir_def *c2 = nir_ine_imm(&b, y, 0);

   /* conj = c1 ? c2 : false  ==>  conj == true implies c1 == true && c2 == true */
   nir_def *conj = nir_bcsel(&b, c1, c2, nir_imm_false(&b));
   nir_def *s1 = nir_bcsel(&b, c1, z, x);
   nir_def *s2 = nir_bcsel(&b, nir_inot(&b, c2), y, s1);
   nir_def *outer = nir_bcsel(&b, conj, nir_iadd(&b, s2, z), x);

   nir_store_agx(&b, outer, base, nir_imm_int(&b, 0),
                 .format = PIPE_FORMAT_R32_UINT);

   CHECK(count_alu_op(b.shader, nir_op_bcsel) == 4);
   bool progress = agx_nir_opt_bcsel_guard(b.shader);
   CHECK(progress);
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "implication");
   /* s1 and s2 both fold away, leaving only conj and outer. */
   CHECK(count_alu_op(b.shader, nir_op_bcsel) == 2);

   ralloc_free(b.shader);
}

static void
test_enclosing_if_guard(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "bcsel_guard_if");

   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *x = nir_channel(&b, gid, 0);
   nir_def *y = nir_channel(&b, gid, 1);
   nir_def *z = nir_channel(&b, gid, 2);
   nir_def *cond = nir_ine_imm(&b, x, 0);

   nir_push_if(&b, cond);
   {
      nir_def *sel = nir_bcsel(&b, cond, y, z);
      nir_store_agx(&b, sel, base, nir_imm_int(&b, 0),
                    .format = PIPE_FORMAT_R32_UINT);
   }
   nir_push_else(&b, NULL);
   {
      nir_def *sel = nir_bcsel(&b, cond, y, z);
      nir_store_agx(&b, sel, base, nir_imm_int(&b, 1),
                    .format = PIPE_FORMAT_R32_UINT);
   }
   nir_pop_if(&b, NULL);

   CHECK(count_alu_op(b.shader, nir_op_bcsel) == 2);
   bool progress = agx_nir_opt_bcsel_guard(b.shader);
   CHECK(progress);
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "if_guard");
   CHECK(count_alu_op(b.shader, nir_op_bcsel) == 0);

   ralloc_free(b.shader);
}

static void
test_safety_escape_and_div(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, NULL, "bcsel_guard_safety");

   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *x = nir_channel(&b, gid, 0);
   nir_def *y = nir_channel(&b, gid, 1);
   nir_def *z = nir_channel(&b, gid, 2);
   nir_def *cond = nir_ine_imm(&b, x, 0);

   /* 1. Escaped use + non-zero-pressure arm: inner survives and must NOT be
    *    bypassed to non-zero-pressure z (which would extend z's live range). */
   nir_def *inner = nir_bcsel(&b, cond, y, z);
   nir_store_agx(&b, inner, base, nir_imm_int(&b, 0),
                 .format = PIPE_FORMAT_R32_UINT);
   nir_def *outer = nir_bcsel(&b, cond, x, nir_iadd(&b, inner, x));
   nir_store_agx(&b, outer, base, nir_imm_int(&b, 1),
                 .format = PIPE_FORMAT_R32_UINT);

   /* 2. Division guard: divisor bcsel feeds udiv before outer bcsel; must NOT
    *    be folded to z (could divide by zero when cond is true). */
   nir_def *safe_div = nir_bcsel(&b, cond, nir_imm_int(&b, 1), z);
   nir_def *quot = nir_udiv(&b, y, safe_div);
   nir_def *guarded = nir_bcsel(&b, cond, x, quot);
   nir_store_agx(&b, guarded, base, nir_imm_int(&b, 2),
                 .format = PIPE_FORMAT_R32_UINT);

   CHECK(count_alu_op(b.shader, nir_op_bcsel) == 4);
   bool progress = agx_nir_opt_bcsel_guard(b.shader);
   CHECK(!progress);
   nir_validate_shader(b.shader, "safety");
   CHECK(count_alu_op(b.shader, nir_op_bcsel) == 4);

   ralloc_free(b.shader);
}

int
main(void)
{
   test_nested_intra_block_chain();
   test_boolean_implication_chain();
   test_enclosing_if_guard();
   test_safety_escape_and_div();
   if (failures) {
      fprintf(stderr, "test-opt-bcsel-guard: %u failure(s)\n", failures);
      return EXIT_FAILURE;
   }
   return EXIT_SUCCESS;
}
