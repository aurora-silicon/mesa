/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* agx_nir_lower_dot_4x8() against NIR's own constant evaluation of each packed
 * 4x8 dot opcode, over every mix of edge bytes and random words. */

#include "agx_nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_constant_expressions.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static const nir_op ops[] = {
   nir_op_udot_4x8_uadd,     nir_op_sdot_4x8_iadd,     nir_op_sudot_4x8_iadd,
   nir_op_udot_4x8_uadd_sat, nir_op_sdot_4x8_iadd_sat, nir_op_sudot_4x8_iadd_sat,
};

static const uint8_t edge[] = {0x00, 0x01, 0x7f, 0x80, 0x81, 0xff};
static const uint32_t accs[] = {
   0, 1, 2, 0xffffffff, 0xfffffffe, 0x7fffffff, 0x7ffffffe, 0x80000000,
   0x80000001, 0xfffc07fc, 0x7ffefe00, 0x8000fe00, 0x00010000, 0xffff0200,
};

#define N_RANDOM 4096
#define N_B      24
#define N_CASES  (6 * 6 * 6 * 6 * N_B + N_RANDOM)

static uint32_t
xorshift(uint32_t *s)
{
   *s ^= *s << 13;
   *s ^= *s >> 17;
   *s ^= *s << 5;
   return *s;
}

static uint32_t
edge_word(unsigned i)
{
   return edge[i % 6] | edge[(i / 6) % 6] << 8 | edge[(i / 36) % 6] << 16 |
          (uint32_t)edge[(i / 216) % 6] << 24;
}

static uint32_t
reference(nir_op op, uint32_t x, uint32_t y, uint32_t z)
{
   nir_const_value v[3] = {{.u32 = x}, {.u32 = y}, {.u32 = z}}, r;
   nir_const_value *src[3] = {&v[0], &v[1], &v[2]};
   uint16_t poison = 0;
   nir_eval_const_opcode(op, &r, &poison, 1, 32, src, 0);
   return r.u32;
}

static unsigned
check(nir_op op, const uint32_t (*cases)[3], bool half_operands)
{
   const nir_shader_compiler_options opts = {0};
   nir_builder b =
      nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &opts, "dot_4x8");

   /* A loaded zero keeps the opcode from folding before it is lowered. */
   nir_def *zero = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0));
   for (unsigned i = 0; i < N_CASES; ++i) {
      nir_def *r = nir_build_alu(&b, op, nir_iadd_imm(&b, zero, cases[i][0]),
                                 nir_imm_int(&b, cases[i][1]),
                                 nir_imm_int(&b, cases[i][2]), NULL);
      nir_store_global(&b, r, nir_imm_int64(&b, 4 * i));
   }

   if (!agx_nir_lower_dot_4x8(b.shader, half_operands)) {
      fprintf(stderr, "FAIL: %s was not lowered\n", nir_op_infos[op].name);
      exit(1);
   }
   nir_validate_shader(b.shader, "after agx_nir_lower_dot_4x8");

   nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);
   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_load_push_constant) {
            b.cursor = nir_before_instr(instr);
            nir_def_replace(&intr->def, nir_imm_int(&b, 0));
         }
      }
   }
   bool progress;
   do {
      progress = nir_opt_constant_folding(b.shader);
      progress |= nir_opt_dce(b.shader);
   } while (progress);

   unsigned i = 0, bad = 0;
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic ||
             nir_instr_as_intrinsic(instr)->intrinsic != nir_intrinsic_store_global)
            continue;
         nir_src *val = &nir_instr_as_intrinsic(instr)->src[0];
         if (!nir_src_is_const(*val)) {
            fprintf(stderr, "FAIL: %s (half_operands %d) did not fold\n",
                    nir_op_infos[op].name, half_operands);
            exit(1);
         }
         const uint32_t got = nir_src_as_uint(*val);
         const uint32_t want = reference(op, cases[i][0], cases[i][1], cases[i][2]);
         if (got != want && bad++ < 4)
            fprintf(stderr, "FAIL: %s(0x%08x, 0x%08x, 0x%08x) = 0x%08x, want 0x%08x (half_operands %d)\n",
                    nir_op_infos[op].name, cases[i][0], cases[i][1], cases[i][2],
                    got, want, half_operands);
         ++i;
      }
   }
   if (i != N_CASES) {
      fprintf(stderr, "FAIL: %u stores for %u cases\n", i, N_CASES);
      exit(1);
   }
   ralloc_free(b.shader);
   return bad;
}

static unsigned
count_alu_op(nir_shader *s, nir_op op)
{
   unsigned n = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(s)) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_alu &&
             nir_instr_as_alu(instr)->op == op)
            ++n;
      }
   }
   return n;
}

static unsigned
check_chain_case(nir_op op, unsigned len, const uint32_t *xs,
                 const uint32_t *ys, uint32_t acc_init, bool const_acc,
                 bool half_operands, bool check_structure)
{
   const nir_shader_compiler_options opts = {0};
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &opts,
                                                  "dot_4x8_chain");

   nir_def *zero = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0));
   nir_def *acc =
      const_acc ? nir_imm_int(&b, acc_init) : nir_iadd_imm(&b, zero, acc_init);
   uint32_t want = acc_init;

   for (unsigned i = 0; i < len; ++i) {
      nir_def *x = nir_iadd_imm(&b, zero, xs[i]);
      nir_def *y = nir_iadd_imm(&b, zero, ys[i]);
      acc = nir_build_alu(&b, op, x, y, acc, NULL);
      want = reference(op, xs[i], ys[i], want);
   }
   nir_store_global(&b, acc, nir_imm_int64(&b, 0));

   if (!agx_nir_lower_dot_4x8(b.shader, half_operands)) {
      fprintf(stderr, "FAIL: chain %s len=%u was not lowered\n",
              nir_op_infos[op].name, len);
      exit(1);
   }
   nir_validate_shader(b.shader, "after agx_nir_lower_dot_4x8 chain");

   if (check_structure && half_operands && len == 8) {
      if (op == nir_op_sudot_4x8_iadd) {
         unsigned shifts = count_alu_op(b.shader, nir_op_ishr);
         if (shifts != 1) {
            fprintf(stderr,
                    "FAIL: 8-term sudot chain emitted %u ishr (want 1)\n",
                    shifts);
            exit(1);
         }
      } else if (op == nir_op_sdot_4x8_iadd && const_acc && acc_init == 0) {
         unsigned adds = count_alu_op(b.shader, nir_op_iadd);
         /* 16 for -65536 + 16 for pair MACs + 15 for pair sums + 1 final +16
          * bias = 48 (down from 55 unchained), plus 16 from test harness
          * zero+imm inputs = 64. */
         if (adds != 64) {
            fprintf(stderr,
                    "FAIL: 8-term sdot chain emitted %u iadd (want 64)\n",
                    adds);
            exit(1);
         }
      }
   }

   nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);
   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_load_push_constant) {
            b.cursor = nir_before_instr(instr);
            nir_def_replace(&intr->def, nir_imm_int(&b, 0));
         }
      }
   }

   bool progress;
   do {
      progress = nir_opt_constant_folding(b.shader);
      progress |= nir_opt_dce(b.shader);
   } while (progress);

   unsigned bad = 0;
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic ||
             nir_instr_as_intrinsic(instr)->intrinsic !=
                nir_intrinsic_store_global)
            continue;
         nir_src *val = &nir_instr_as_intrinsic(instr)->src[0];
         if (!nir_src_is_const(*val)) {
            fprintf(stderr, "FAIL: chain %s len=%u did not fold\n",
                    nir_op_infos[op].name, len);
            exit(1);
         }
         uint32_t got = nir_src_as_uint(*val);
         if (got != want) {
            fprintf(stderr,
                    "FAIL: chain %s len=%u const_acc=%d acc=0x%08x: got "
                    "0x%08x, want 0x%08x\n",
                    nir_op_infos[op].name, len, const_acc, acc_init, got, want);
            ++bad;
         }
      }
   }

   ralloc_free(b.shader);
   return bad;
}

static unsigned
check_chains(void)
{
   unsigned bad = 0;
   uint32_t seed = 0x9e3779b9u;
   uint32_t xs[128], ys[128];

   /* sudot_4x8_iadd chains across chunk boundary (64 -> 65) and worst-case
    * signed*unsigned magnitude (-128 * 255 * 4 * 64 = -2,139,095,040). */
   static const unsigned sudot_lens[] = {1, 2, 4, 8, 64, 65};
   for (unsigned li = 0; li < ARRAY_SIZE(sudot_lens); ++li) {
      const unsigned len = sudot_lens[li];
      for (unsigned mode = 0; mode < 3; ++mode) {
         for (unsigned i = 0; i < len; ++i) {
            if (mode == 0) {
               xs[i] = 0x80808080u;
               ys[i] = 0xffffffffu;
            } else if (mode == 1) {
               xs[i] = 0x7f7f7f7fu;
               ys[i] = 0xffffffffu;
            } else {
               xs[i] = xorshift(&seed);
               ys[i] = xorshift(&seed);
            }
         }
         static const uint32_t init_accs[] = {0, 1, 0x7fffffffu, 0x80000000u,
                                              0xffffffffu};
         for (unsigned ai = 0; ai < ARRAY_SIZE(init_accs); ++ai) {
            for (unsigned ca = 0; ca < 2; ++ca) {
               bad += check_chain_case(nir_op_sudot_4x8_iadd, len, xs, ys,
                                       init_accs[ai], ca != 0, true,
                                       mode == 0 && ai == 0 && ca == 1);
            }
         }
      }
   }

   /* sdot_4x8_iadd chains across chunk boundary (127 -> 128), worst-case
    * (-128)*(-128) and (-128)*127 pairs, and bias-cancelling acc_init = -2*N. */
   static const unsigned sdot_lens[] = {1, 2, 4, 8, 16, 127, 128};
   for (unsigned li = 0; li < ARRAY_SIZE(sdot_lens); ++li) {
      const unsigned len = sdot_lens[li];
      for (unsigned mode = 0; mode < 3; ++mode) {
         for (unsigned i = 0; i < len; ++i) {
            if (mode == 0) {
               xs[i] = 0x80808080u;
               ys[i] = 0x80808080u;
            } else if (mode == 1) {
               xs[i] = 0x80808080u;
               ys[i] = 0x7f7f7f7fu;
            } else {
               xs[i] = xorshift(&seed);
               ys[i] = xorshift(&seed);
            }
         }
         const uint32_t init_accs[] = {0, 1, (uint32_t)-(int32_t)(2u * len),
                                       0x7fffffffu, 0x80000000u, 0xffffffffu};
         for (unsigned ai = 0; ai < ARRAY_SIZE(init_accs); ++ai) {
            for (unsigned ca = 0; ca < 2; ++ca) {
               bad += check_chain_case(nir_op_sdot_4x8_iadd, len, xs, ys,
                                       init_accs[ai], ca != 0, true,
                                       mode == 0 && ai == 0 && ca == 1);
            }
         }
      }
   }

   /* Multi-use intermediate must NOT break live intermediate values. */
   for (unsigned oi = 0; oi < 2; ++oi) {
      const nir_op op = oi ? nir_op_sdot_4x8_iadd : nir_op_sudot_4x8_iadd;
      const nir_shader_compiler_options opts = {0};
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &opts,
                                                     "dot_4x8_multiuse");
      nir_def *zero = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0));
      uint32_t x0 = 0x807f01ffu, y0 = 0xff807f01u;
      uint32_t x1 = 0x0180ff7fu, y1 = 0x7f0180ffu;
      nir_def *d0 = nir_build_alu(&b, op, nir_iadd_imm(&b, zero, x0),
                                  nir_iadd_imm(&b, zero, y0),
                                  nir_imm_int(&b, 17), NULL);
      nir_def *d1 = nir_build_alu(&b, op, nir_iadd_imm(&b, zero, x1),
                                  nir_iadd_imm(&b, zero, y1), d0, NULL);
      nir_store_global(&b, d0, nir_imm_int64(&b, 0));
      nir_store_global(&b, d1, nir_imm_int64(&b, 4));

      if (!agx_nir_lower_dot_4x8(b.shader, true)) {
         fprintf(stderr, "FAIL: multiuse %s was not lowered\n",
                 nir_op_infos[op].name);
         exit(1);
      }
      nir_validate_shader(b.shader, "after multiuse dot_4x8");

      nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);
      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic ==
                   nir_intrinsic_load_push_constant) {
               b.cursor = nir_before_instr(instr);
               nir_def_replace(&nir_instr_as_intrinsic(instr)->def,
                               nir_imm_int(&b, 0));
            }
         }
      }
      bool progress;
      do {
         progress = nir_opt_constant_folding(b.shader);
         progress |= nir_opt_dce(b.shader);
      } while (progress);

      uint32_t want0 = reference(op, x0, y0, 17);
      uint32_t want1 = reference(op, x1, y1, want0);
      uint32_t wants[2] = {want0, want1};
      unsigned idx = 0;
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic ||
                nir_instr_as_intrinsic(instr)->intrinsic !=
                   nir_intrinsic_store_global)
               continue;
            uint32_t got = nir_src_as_uint(nir_instr_as_intrinsic(instr)->src[0]);
            if (got != wants[idx]) {
               fprintf(stderr, "FAIL: multiuse %s[%u] got 0x%08x want 0x%08x\n",
                       nir_op_infos[op].name, idx, got, wants[idx]);
               ++bad;
            }
            ++idx;
         }
      }
      if (idx != 2) {
         fprintf(stderr, "FAIL: multiuse expected 2 stores, got %u\n", idx);
         exit(1);
      }
      ralloc_free(b.shader);
   }

   return bad;
}

static unsigned
check_nonneg_strength_reduction(void)
{
   unsigned bad = 0;
   const nir_shader_compiler_options opts = {0};

   /* 1. 8-term sdot_4x8_iadd chain with MMQ-style masked/shifted nibbles
    *    ((w >> 4) & 0x0f0f0f0f) must lower as a single-shift sudot chain and
    *    fold the outer mask + shift directly inside split_unsigned(). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &opts, "dot_4x8_nonneg_mmq_chain");
      nir_def *zero = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0));
      nir_def *acc = nir_imm_int(&b, 0);
      uint32_t want = 0;
      uint32_t seed = 0x13579bdfu;

      for (unsigned i = 0; i < 8; ++i) {
         uint32_t raw = (i < 4) ? edge_word(i * 173 + 7) : xorshift(&seed);
         uint32_t yv = (i < 4) ? edge_word(i * 211 + 31) : xorshift(&seed);
         nir_def *w = nir_iadd_imm(&b, zero, raw);
         nir_def *q = (i & 1) ? nir_iand_imm(&b, nir_ushr_imm(&b, w, 4), 0x0f0f0f0fu)
                              : nir_iand_imm(&b, w, 0x0f0f0f0fu);
         nir_def *y = nir_iadd_imm(&b, zero, yv);
         acc = nir_sdot_4x8_iadd(&b, q, y, acc);
         uint32_t qv = ((i & 1) ? (raw >> 4) : raw) & 0x0f0f0f0fu;
         want = reference(nir_op_sdot_4x8_iadd, qv, yv, want);
      }
      nir_store_global(&b, acc, nir_imm_int64(&b, 0));

      if (!agx_nir_lower_dot_4x8(b.shader, true)) {
         fprintf(stderr, "FAIL: nonneg mmq chain not lowered\n");
         exit(1);
      }
      nir_validate_shader(b.shader, "after nonneg mmq chain");
      nir_opt_dce(b.shader);

      unsigned ishrs = count_alu_op(b.shader, nir_op_ishr);
      if (ishrs != 1) {
         fprintf(stderr, "FAIL: nonneg mmq chain emitted %u ishr (want 1)\n",
                 ishrs);
         ++bad;
      }

      /* Fold and verify exact bit equality. */
      nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);
      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic ==
                   nir_intrinsic_load_push_constant) {
               b.cursor = nir_before_instr(instr);
               nir_def_replace(&nir_instr_as_intrinsic(instr)->def,
                               nir_imm_int(&b, 0));
            }
         }
      }
      bool progress;
      do {
         progress = nir_opt_constant_folding(b.shader);
         progress |= nir_opt_dce(b.shader);
      } while (progress);

      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic ==
                   nir_intrinsic_store_global) {
               uint32_t got = nir_src_as_uint(nir_instr_as_intrinsic(instr)->src[0]);
               if (got != want) {
                  fprintf(stderr,
                          "FAIL: nonneg mmq chain got 0x%08x want 0x%08x\n",
                          got, want);
                  ++bad;
               }
            }
         }
      }
      ralloc_free(b.shader);
   }

   /* 2. Both operands known non-negative (& 0x7f7f7f7f) -> shift-free udot
    *    lowering (0 ishr), including sdot_4x8_iadd_sat and sudot_4x8_iadd_sat. */
   {
      static const nir_op both_ops[] = {
         nir_op_sdot_4x8_iadd,
         nir_op_sdot_4x8_iadd_sat,
         nir_op_sudot_4x8_iadd,
         nir_op_sudot_4x8_iadd_sat,
      };
      for (unsigned oi = 0; oi < ARRAY_SIZE(both_ops); ++oi) {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &opts, "dot_4x8_both_nonneg");
         nir_def *zero = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0));
         uint32_t xs[] = {0x7f7f7f7fu, 0x01020304u, 0x7f007f00u, 0x00000000u};
         uint32_t ys[] = {0x7f7f7f7fu, 0x05060708u, 0x007f007fu, 0x7f7f7f7fu};
         uint32_t zs[] = {0u, 0x7ffffff0u, 0x80000000u, 42u};
         uint32_t wants[4];
         for (unsigned i = 0; i < 4; ++i) {
            nir_def *x = nir_iand_imm(&b, nir_iadd_imm(&b, zero, xs[i]), 0x7f7f7f7fu);
            nir_def *y = nir_iand_imm(&b, nir_iadd_imm(&b, zero, ys[i]), 0x7f7f7f7fu);
            nir_def *z = nir_iadd_imm(&b, zero, zs[i]);
            nir_def *r = nir_build_alu(&b, both_ops[oi], x, y, z, NULL);
            nir_store_global(&b, r, nir_imm_int64(&b, 4 * i));
            wants[i] = reference(both_ops[oi], xs[i], ys[i], zs[i]);
         }
         if (!agx_nir_lower_dot_4x8(b.shader, true))
            exit(1);
         nir_validate_shader(b.shader, "after both nonneg");
         if (count_alu_op(b.shader, nir_op_ishr) != 0) {
            fprintf(stderr, "FAIL: both-nonneg %s emitted ishr\n",
                    nir_op_infos[both_ops[oi]].name);
            ++bad;
         }
         nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);
         nir_foreach_block(block, impl) {
            nir_foreach_instr_safe(instr, block) {
               if (instr->type == nir_instr_type_intrinsic &&
                   nir_instr_as_intrinsic(instr)->intrinsic ==
                      nir_intrinsic_load_push_constant) {
                  b.cursor = nir_before_instr(instr);
                  nir_def_replace(&nir_instr_as_intrinsic(instr)->def,
                                  nir_imm_int(&b, 0));
               }
            }
         }
         bool progress;
         do {
            progress = nir_opt_constant_folding(b.shader);
            progress |= nir_opt_dce(b.shader);
         } while (progress);
         unsigned idx = 0;
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type == nir_instr_type_intrinsic &&
                   nir_instr_as_intrinsic(instr)->intrinsic ==
                      nir_intrinsic_store_global) {
                  uint32_t got = nir_src_as_uint(nir_instr_as_intrinsic(instr)->src[0]);
                  if (got != wants[idx]) {
                     fprintf(stderr, "FAIL: both-nonneg %s[%u] got 0x%08x want 0x%08x\n",
                             nir_op_infos[both_ops[oi]].name, idx, got, wants[idx]);
                     ++bad;
                  }
                  ++idx;
               }
            }
         }
         ralloc_free(b.shader);
      }
   }

   /* 3. Byte-splat ((u8 >> 4) * 0x01010101, as in MMQ Q2_K scale_m) must fold
    *    to sudot + bfi-pair without keeping imul 0x01010101, while an
    *    unrestricted u8 * 0x01010101 (can have bit 7 set = 0x80) must NOT
    *    miscompile as unsigned! */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &opts, "dot_4x8_byte_splat");
      nir_def *zero = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0));

      /* Safe: (0xf0 >> 4) = 0x0f in [0..15], bit 7 guaranteed 0 */
      nir_def *s_safe_u8 = nir_u2u8(&b, nir_iadd_imm(&b, zero, 0xf0u));
      nir_def *s_safe = nir_imul_imm(&b, nir_u2u32(&b, nir_ushr_imm(&b, s_safe_u8, 4)), 0x01010101u);
      nir_def *y0 = nir_iadd_imm(&b, zero, 0x80ff7f01u);
      nir_def *r0 = nir_sdot_4x8_iadd(&b, s_safe, y0, nir_imm_int(&b, 0));
      nir_store_global(&b, r0, nir_imm_int64(&b, 0));

      /* Unsafe negative control: u8 = 0x80 -> signed -128 per byte! */
      nir_def *s_neg_u8 = nir_u2u8(&b, nir_iadd_imm(&b, zero, 0x80u));
      nir_def *s_neg = nir_imul_imm(&b, nir_u2u32(&b, s_neg_u8), 0x01010101u);
      nir_def *r1 = nir_sdot_4x8_iadd(&b, s_neg, y0, nir_imm_int(&b, 0));
      nir_store_global(&b, r1, nir_imm_int64(&b, 4));

      /* Unsafe negative control: mask 0x8f8f8f8f allows bit 7 = 1! */
      nir_def *s_mask = nir_iand_imm(&b, nir_iadd_imm(&b, zero, 0x8f8180ffu), 0x8f8f8f8fu);
      nir_def *r2 = nir_sdot_4x8_iadd(&b, s_mask, y0, nir_imm_int(&b, 0));
      nir_store_global(&b, r2, nir_imm_int64(&b, 8));

      if (!agx_nir_lower_dot_4x8(b.shader, true))
         exit(1);
      nir_validate_shader(b.shader, "after byte splat");
      nir_opt_dce(b.shader);

      /* Exactly 1 ishr (only r0 lowered via sudot; r1 and r2 stayed sdot). */
      if (count_alu_op(b.shader, nir_op_ishr) != 1) {
         fprintf(stderr, "FAIL: byte splat test expected 1 ishr, got %u\n",
                 count_alu_op(b.shader, nir_op_ishr));
         ++bad;
      }

      nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);
      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic ==
                   nir_intrinsic_load_push_constant) {
               b.cursor = nir_before_instr(instr);
               nir_def_replace(&nir_instr_as_intrinsic(instr)->def,
                               nir_imm_int(&b, 0));
            }
         }
      }
      bool progress;
      do {
         progress = nir_opt_constant_folding(b.shader);
         progress |= nir_opt_dce(b.shader);
      } while (progress);

      uint32_t wants[3] = {
         reference(nir_op_sdot_4x8_iadd, 0x0f0f0f0fu, 0x80ff7f01u, 0),
         reference(nir_op_sdot_4x8_iadd, 0x80808080u, 0x80ff7f01u, 0),
         reference(nir_op_sdot_4x8_iadd, 0x8f8180ffu & 0x8f8f8f8fu, 0x80ff7f01u, 0),
      };
      unsigned idx = 0;
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic ==
                   nir_intrinsic_store_global) {
               uint32_t got = nir_src_as_uint(nir_instr_as_intrinsic(instr)->src[0]);
               if (got != wants[idx]) {
                  fprintf(stderr, "FAIL: byte splat[%u] got 0x%08x want 0x%08x\n",
                          idx, got, wants[idx]);
                  ++bad;
               }
               ++idx;
            }
         }
      }
      ralloc_free(b.shader);
   }

   /* 4. Mixed sdot chain crossing 65-term sudot chunk boundary + all 4 kinds
    *    (DOT_UDOT, DOT_SUDOT_YX, DOT_SUDOT_XY, DOT_SDOT). */
   for (unsigned const_acc = 0; const_acc < 2; ++const_acc) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &opts, "dot_4x8_mixed_chain");
      nir_def *zero = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0));
      uint32_t init = const_acc ? 12345u : 0xffffff00u;
      nir_def *acc =
         const_acc ? nir_imm_int(&b, init) : nir_iadd_imm(&b, zero, init);
      uint32_t want = init;
      uint32_t seed = 0xdeadbeefu ^ const_acc;

      for (unsigned i = 0; i < 70; ++i) {
         uint32_t xv = xorshift(&seed);
         uint32_t yv = xorshift(&seed);
         nir_def *x = nir_iadd_imm(&b, zero, xv);
         nir_def *y = nir_iadd_imm(&b, zero, yv);
         if (i < 2) {
            /* DOT_UDOT */
            x = nir_iand_imm(&b, x, 0x7f7f7f7fu);
            y = nir_iand_imm(&b, y, 0x7f7f7f7fu);
            xv &= 0x7f7f7f7fu;
            yv &= 0x7f7f7f7fu;
         } else if (i < 67) {
            /* 65-term DOT_SUDOT_YX / DOT_SUDOT_XY run */
            if (i & 1) {
               x = nir_iand_imm(&b, x, 0x0f0f0f0fu);
               xv &= 0x0f0f0f0fu;
            } else {
               y = nir_iand_imm(&b, y, 0x0f0f0f0fu);
               yv &= 0x0f0f0f0fu;
            }
         }
         /* i >= 67: full signed DOT_SDOT */
         acc = nir_sdot_4x8_iadd(&b, x, y, acc);
         want = reference(nir_op_sdot_4x8_iadd, xv, yv, want);
      }
      nir_store_global(&b, acc, nir_imm_int64(&b, 0));

      if (!agx_nir_lower_dot_4x8(b.shader, true))
         exit(1);
      nir_validate_shader(b.shader, "after mixed chain");

      nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);
      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic ==
                   nir_intrinsic_load_push_constant) {
               b.cursor = nir_before_instr(instr);
               nir_def_replace(&nir_instr_as_intrinsic(instr)->def,
                               nir_imm_int(&b, 0));
            }
         }
      }
      bool progress;
      do {
         progress = nir_opt_constant_folding(b.shader);
         progress |= nir_opt_dce(b.shader);
      } while (progress);

      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic ==
                   nir_intrinsic_store_global) {
               uint32_t got = nir_src_as_uint(nir_instr_as_intrinsic(instr)->src[0]);
               if (got != want) {
                  fprintf(stderr,
                          "FAIL: mixed chain (const_acc=%u) got 0x%08x want 0x%08x\n",
                          const_acc, got, want);
                  ++bad;
               }
            }
         }
      }
      ralloc_free(b.shader);
   }

   return bad;
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();

   uint32_t (*cases)[3] = malloc(sizeof(*cases) * N_CASES);
   uint32_t seed = 0x2545f491;
   unsigned n = 0;
   for (unsigned a = 0; a < 6 * 6 * 6 * 6; ++a) {
      for (unsigned k = 0; k < N_B; ++k) {
         cases[n][0] = edge_word(a);
         cases[n][1] = edge_word((a * 7 + k * 211) % 1296);
         cases[n][2] = accs[(a + k) % ARRAY_SIZE(accs)];
         ++n;
      }
   }
   for (unsigned k = 0; k < N_RANDOM; ++k, ++n) {
      cases[n][0] = xorshift(&seed);
      cases[n][1] = xorshift(&seed);
      cases[n][2] = (k & 1) ? xorshift(&seed) : accs[k % ARRAY_SIZE(accs)];
   }

   unsigned bad = 0;
   for (unsigned i = 0; i < ARRAY_SIZE(ops); ++i) {
      bad += check(ops[i], cases, true);
      bad += check(ops[i], cases, false);
   }
   bad += check_chains();
   bad += check_nonneg_strength_reduction();

   free(cases);
   glsl_type_singleton_decref();
   return bad ? 1 : 0;
}
