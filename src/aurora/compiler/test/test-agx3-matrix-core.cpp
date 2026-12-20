/*
 * Copyright 2026 Joshua Warren / Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * Standalone unit tests for the AGX3 matrix instruction encoders. The
 * M5-exclusive 16x16 GEMM (fGeMM16x16x16, agx3_matrix_encode_gemm16) must
 * encode only on the AGX3C encoding and round-trip through the AGX3C compose
 * decoder; the 8x8 matmad (agx3_matrix_encode_mma8) must enforce the AGX3B
 * six-bit wait ceiling versus the AGX3C eight-bit one, operand alignment,
 * the c-zero contract, and round-trip through the AGX3B decoder.
 *
 * Build (see meson: agx3_matrix_core_test) or standalone:
 *   python3 agx3_compose/gen_agx3_tables.py agx3_compose/agx3b_tables.txt -o agx3b_tables.c
 *   python3 agx3_compose/gen_agx3_tables.py agx3_compose/agx3c_tables.txt -o agx3c_tables.c
 *   (from src/aurora/compiler, then compile the C sources as C with
 *    -DHAVE_PTHREAD -DHAVE_THRD_CREATE -DHAVE_STRUCT_TIMESPEC and link)
 *   clang++ -std=c++17 -I . -I ../.. -I ../../../include -I agx3_compose \
 *       test/test-agx3-matrix-core.cpp agx3_matrix_core.c agx3_binder.c \
 *       agx3_compose/agx3_compose.c agx3_compose/agx3_decode.c \
 *       agx3b_tables.c agx3c_tables.c -lpthread \
 *       -o agx3_matrix_core_test
 */

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <set>
#include <string>

extern "C" {
#include "agx3_matrix_core.h"
#include "agx3_compose/agx3_compose.h"
#include "agx3_compose/agx3_mnemonics.h"
#include "agx3_compose/agx3_decode.h"
}

static int failures = 0;
static int checks = 0;

#define CHECK(cond)                                                          \
   do {                                                                      \
      ++checks;                                                              \
      if (!(cond)) {                                                         \
         ++failures;                                                         \
         fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);     \
      }                                                                      \
   } while (0)

#define CHECK_MSG(cond, msg)                                                 \
   do {                                                                      \
      ++checks;                                                              \
      if (!(cond)) {                                                         \
         ++failures;                                                         \
         fprintf(stderr, "FAIL %s:%d: %s (%s)\n", __FILE__, __LINE__,        \
                 #cond, (msg).c_str());                                      \
      }                                                                      \
   } while (0)

namespace {

struct Bytes {
   uint8_t data[16];
   uint8_t length = 0;

   std::string
   hex() const
   {
      std::string s;
      char buf[3];
      for (unsigned i = 0; i < length; ++i) {
         snprintf(buf, sizeof(buf), "%02x", data[i]);
         s += buf;
      }
      return s;
   }
};

struct agx3_matrix_gemm16_desc
gemm16_desc(enum agx3_matrix_input_type input, uint16_t dest, uint16_t a,
            uint16_t b)
{
   struct agx3_matrix_gemm16_desc d;
   memset(&d, 0, sizeof(d));
   d.dest = dest;
   d.a = a;
   d.b = b;
   d.input_type = input;
   d.b_input_type = input;
   return d;
}

struct agx3_matrix_mma8_desc
mma8_desc(enum agx3_matrix_input_type input, uint16_t dest, uint16_t a,
          uint16_t b, uint16_t c)
{
   struct agx3_matrix_mma8_desc d;
   memset(&d, 0, sizeof(d));
   d.dest = dest;
   d.a = a;
   d.b = b;
   d.c = c;
   d.input_type = input;
   return d;
}

} /* namespace */

int
main()
{
   /* The 16x16 GEMM is M5 (AGX3C) only: refuse AGX3B and AGX3D, accept
    * AGX3C with the documented 10-byte length. */
   {
   auto d = gemm16_desc(AGX3_MATRIX_INPUT_BF16, 0, 8, 16);
   Bytes e;
   CHECK(!agx3_matrix_encode_gemm16(AGX_ISA_ENCODING_AGX3B, &d, e.data, &e.length));
   CHECK(!agx3_matrix_encode_gemm16(AGX_ISA_ENCODING_AGX3D, &d, e.data, &e.length));
   CHECK(agx3_matrix_encode_gemm16(AGX_ISA_ENCODING_AGX3C, &d, e.data, &e.length));
   CHECK(e.length == 10);

   /* The fragment contract: dest is 16-register aligned, A/B are
    * 8-register aligned. Refuse violations. */
   auto bad_dest = gemm16_desc(AGX3_MATRIX_INPUT_BF16, 4, 8, 16);
   CHECK(!agx3_matrix_encode_gemm16(AGX_ISA_ENCODING_AGX3C, &bad_dest, e.data, &e.length));
   auto bad_a = gemm16_desc(AGX3_MATRIX_INPUT_BF16, 0, 2, 16);
   CHECK(!agx3_matrix_encode_gemm16(AGX_ISA_ENCODING_AGX3C, &bad_a, e.data, &e.length));
   auto bad_b = gemm16_desc(AGX3_MATRIX_INPUT_BF16, 0, 8, 4);
   CHECK(!agx3_matrix_encode_gemm16(AGX_ISA_ENCODING_AGX3C, &bad_b, e.data, &e.length));
}

   /* Every well-formed descriptor must produce bytes the AGX3C compose
    * decoder accepts as fGeMM16x16x16, and distinct descriptors must stay
    * distinguishable (no silent field aliasing). */
   {
      struct Case {
         enum agx3_matrix_input_type input, b_input;
         uint16_t dest, a, b;
         bool zero_accumulator, transpose_a, transpose_b;
         uint8_t wait_mask;
      } cases[] = {
      {AGX3_MATRIX_INPUT_BF16, AGX3_MATRIX_INPUT_BF16, 0, 8, 16, false, false, false, 0x00},
      {AGX3_MATRIX_INPUT_BF16, AGX3_MATRIX_INPUT_BF16, 64, 136, 248, true, false, false, 0x00},
      {AGX3_MATRIX_INPUT_F16, AGX3_MATRIX_INPUT_F16, 16, 24, 40, false, true, false, 0x00},
      {AGX3_MATRIX_INPUT_F16, AGX3_MATRIX_INPUT_BF16, 32, 40, 56, false, false, true, 0x00},
      {AGX3_MATRIX_INPUT_BF16, AGX3_MATRIX_INPUT_F16, 48, 64, 72, true, true, true, 0xff},
      {AGX3_MATRIX_INPUT_F16, AGX3_MATRIX_INPUT_F16, 80, 88, 104, false, false, false, 0xa5},
      };

      std::set<std::string> seen;
      for (const auto &c : cases) {
         auto d = gemm16_desc(c.input, c.dest, c.a, c.b);
         d.b_input_type = c.b_input;
         d.zero_accumulator = c.zero_accumulator;
         d.transpose_a = c.transpose_a;
         d.transpose_b = c.transpose_b;
         d.wait_mask = c.wait_mask;

         Bytes e;
         CHECK(agx3_matrix_encode_gemm16(AGX_ISA_ENCODING_AGX3C, &d, e.data, &e.length));
         CHECK(e.length == 10);

         uint64_t fields[AGX3_MAX_FIELDS] = {0};
         int32_t form = agx3_decode(&agx3c_table, e.data, e.length,
                                    AGX3_MN_fGeMM16x16x16, fields);
         CHECK_MSG(form >= 0, "encoded bytes did not decode as fGeMM16x16x16: " + e.hex());

         int32_t wrong = agx3_decode(&agx3c_table, e.data, e.length,
                                     AGX3_MN_iGeMM16x16x16, fields);
         CHECK_MSG(wrong < 0, "GEMM bytes decoded as iGeMM16x16x16: " + e.hex());

         seen.insert(e.hex());
      }
      CHECK(seen.size() == sizeof(cases) / sizeof(cases[0]));
   }
   /* INT8 inputs take the integer GEMM form: the same well-formedness
    * contract, but the AGX3C decoder must see iGeMM16x16x16 (and refuse
    * fGeMM16x16x16) - the inverse of the float block above. */
   {
      struct Case {
         enum agx3_matrix_input_type input, b_input;
         uint16_t dest, a, b;
         bool transpose_b;
      } cases[] = {
      {AGX3_MATRIX_INPUT_S8, AGX3_MATRIX_INPUT_S8, 0, 8, 16, false},
      {AGX3_MATRIX_INPUT_U8, AGX3_MATRIX_INPUT_S8, 64, 136, 248, false},
      {AGX3_MATRIX_INPUT_S8, AGX3_MATRIX_INPUT_U8, 16, 24, 40, true},
      };

      std::set<std::string> seen;
      for (const auto &c : cases) {
         auto d = gemm16_desc(c.input, c.dest, c.a, c.b);
         d.b_input_type = c.b_input;
         d.transpose_b = c.transpose_b;

         Bytes e;
         CHECK(agx3_matrix_encode_gemm16(AGX_ISA_ENCODING_AGX3C, &d, e.data, &e.length));
         CHECK(e.length == 10);

         uint64_t fields[AGX3_MAX_FIELDS] = {0};
         int32_t form = agx3_decode(&agx3c_table, e.data, e.length,
                                    AGX3_MN_iGeMM16x16x16, fields);
         CHECK_MSG(form >= 0, "int8 bytes did not decode as iGeMM16x16x16: " + e.hex());

         int32_t wrong = agx3_decode(&agx3c_table, e.data, e.length,
                                     AGX3_MN_fGeMM16x16x16, fields);
         CHECK_MSG(wrong < 0, "int8 bytes decoded as fGeMM16x16x16: " + e.hex());

         seen.insert(e.hex());
      }
      CHECK(seen.size() == sizeof(cases) / sizeof(cases[0]));

      /* The alignment contract holds for int8 too. */
      auto bad_dest = gemm16_desc(AGX3_MATRIX_INPUT_S8, 4, 8, 16);
      Bytes e;
      CHECK(!agx3_matrix_encode_gemm16(AGX_ISA_ENCODING_AGX3C, &bad_dest, e.data, &e.length));
   }

   /* The 8x8 matmad refuses an out-of-envelope input type on every
    * encoding that carries it. */
   {
   /* f16 accumulation (f16matmad8x8 on AGX3B): the flag changes the
    * emitted bytes, keeps the wait/alignment/c-zero contracts, and the
    * result still round-trips through the AGX3B decoder. */
   {
      auto base = mma8_desc(AGX3_MATRIX_INPUT_F16, 0, 2, 4, 8);
      base.wait_mask = 0x1f;

      Bytes plain, wide;
      CHECK(agx3_matrix_encode_mma8(AGX_ISA_ENCODING_AGX3B, &base, plain.data, &plain.length));

      auto accum = base;
      accum.f16_accumulate = true;
      CHECK(agx3_matrix_encode_mma8(AGX_ISA_ENCODING_AGX3B, &accum, wide.data, &wide.length));
      CHECK_MSG(plain.hex() != wide.hex(),
                "f16_accumulate did not change the encoded bytes: " + plain.hex());

      uint64_t fields[AGX3_MAX_FIELDS] = {0};
      int32_t form = agx3_decode(&agx3b_table, wide.data, wide.length,
                                 AGX3_MN_NONE, fields);
      CHECK_MSG(form >= 0, "f16-accumulated bytes did not decode on AGX3B: " + wide.hex());

      /* The contracts survive the wider accumulate: misaligned c still
       * refuses, and the wait ceiling is still six bits on AGX3B. */
      Bytes scratch;
      auto bad_c = accum;
      bad_c.c = 1;
      CHECK(!agx3_matrix_encode_mma8(AGX_ISA_ENCODING_AGX3B, &bad_c, scratch.data, &scratch.length));
      auto late = accum;
      late.wait_mask = 0x40;
      CHECK(!agx3_matrix_encode_mma8(AGX_ISA_ENCODING_AGX3B, &late, scratch.data, &scratch.length));
   }
      auto d = mma8_desc((enum agx3_matrix_input_type)3, 0, 2, 4, 8);
      Bytes e;
      CHECK(!agx3_matrix_encode_mma8(AGX_ISA_ENCODING_AGX3B, &d, e.data, &e.length));
      CHECK(!agx3_matrix_encode_mma8(AGX_ISA_ENCODING_AGX3C, &d, e.data, &e.length));
   }

   /* AGX3B carries a six-bit scoreboard wait; AGX3C keeps eight bits. */
   {
      auto d = mma8_desc(AGX3_MATRIX_INPUT_F32, 0, 2, 4, 8);
      Bytes e;
      d.wait_mask = 0x3f;
      CHECK(agx3_matrix_encode_mma8(AGX_ISA_ENCODING_AGX3B, &d, e.data, &e.length));
      d.wait_mask = 0x40;
      CHECK(!agx3_matrix_encode_mma8(AGX_ISA_ENCODING_AGX3B, &d, e.data, &e.length));
      d.wait_mask = 0xff;
      CHECK(agx3_matrix_encode_mma8(AGX_ISA_ENCODING_AGX3C, &d, e.data, &e.length));
      CHECK(!agx3_matrix_encode_mma8(AGX_ISA_ENCODING_AGX3D, &d, e.data, &e.length));
   }

   /* Operand alignment, range and the c-zero contract. */
   {
      Bytes e;
      auto bad_dest = mma8_desc(AGX3_MATRIX_INPUT_F16, 1, 2, 4, 8);
      CHECK(!agx3_matrix_encode_mma8(AGX_ISA_ENCODING_AGX3C, &bad_dest, e.data, &e.length));

      auto bad_a = mma8_desc(AGX3_MATRIX_INPUT_F32, 0, 3, 4, 8);
      CHECK(!agx3_matrix_encode_mma8(AGX_ISA_ENCODING_AGX3B, &bad_a, e.data, &e.length));

      auto bad_b = mma8_desc(AGX3_MATRIX_INPUT_F32, 0, 2, 5, 8);
      CHECK(!agx3_matrix_encode_mma8(AGX_ISA_ENCODING_AGX3B, &bad_b, e.data, &e.length));

      auto bad_c = mma8_desc(AGX3_MATRIX_INPUT_F32, 0, 2, 4, 254);
      CHECK(!agx3_matrix_encode_mma8(AGX_ISA_ENCODING_AGX3B, &bad_c, e.data, &e.length));

      auto bad_czero = mma8_desc(AGX3_MATRIX_INPUT_F32, 0, 2, 4, 8);
      bad_czero.c_zero = true;
      CHECK(!agx3_matrix_encode_mma8(AGX_ISA_ENCODING_AGX3B, &bad_czero, e.data, &e.length));

      auto bad_czero_cache = mma8_desc(AGX3_MATRIX_INPUT_F32, 0, 2, 4, 0);
      bad_czero_cache.c_zero = true;
      bad_czero_cache.cache[2] = true;
      CHECK(!agx3_matrix_encode_mma8(AGX_ISA_ENCODING_AGX3B, &bad_czero_cache, e.data, &e.length));

      auto good = mma8_desc(AGX3_MATRIX_INPUT_F32, 0, 2, 4, 8);
      CHECK(agx3_matrix_encode_mma8(AGX_ISA_ENCODING_AGX3B, &good, e.data, &e.length));
   }

   /* c_zero must be encoded differently from multiply-accumulate. */
   {
      auto with_c = mma8_desc(AGX3_MATRIX_INPUT_F32, 0, 2, 4, 8);
      auto zero_c = mma8_desc(AGX3_MATRIX_INPUT_F32, 0, 2, 4, 0);
      zero_c.c_zero = true;

      Bytes a, b;
      CHECK(agx3_matrix_encode_mma8(AGX_ISA_ENCODING_AGX3B, &with_c, a.data, &a.length));
      CHECK(agx3_matrix_encode_mma8(AGX_ISA_ENCODING_AGX3B, &zero_c, b.data, &b.length));
      CHECK(a.hex() != b.hex());
   }

   /* Round-trip: 8x8 matmad bytes must decode through the AGX3B compose
    * table. */
   {
      struct Case {
         enum agx3_matrix_input_type input;
         uint16_t dest, a, b, c;
         bool c_zero;
         uint8_t wait_mask;
      } cases[] = {
         {AGX3_MATRIX_INPUT_F32, 0, 2, 4, 8, false, 0x00},
         {AGX3_MATRIX_INPUT_F16, 4, 6, 8, 12, false, 0x01},
         {AGX3_MATRIX_INPUT_BF16, 8, 10, 12, 16, false, 0x1e},
         {AGX3_MATRIX_INPUT_F32, 12, 14, 16, 0, true, 0x3f},
      };

      for (const auto &c : cases) {
         auto d = mma8_desc(c.input, c.dest, c.a, c.b, c.c);
         d.c_zero = c.c_zero;
         d.wait_mask = c.wait_mask;

         Bytes e;
         CHECK(agx3_matrix_encode_mma8(AGX_ISA_ENCODING_AGX3B, &d, e.data, &e.length));
         CHECK(e.length > 0);

         uint64_t fields[AGX3_MAX_FIELDS] = {0};
         int32_t form = agx3_decode(&agx3b_table, e.data, e.length,
                                    AGX3_MN_NONE, fields);
         CHECK_MSG(form >= 0, "encoded bytes did not decode on AGX3B: " + e.hex());
      }
   }

   printf("agx3 matrix core: %d checks, %d failures\n", checks, failures);
   return failures ? 1 : 0;
}
