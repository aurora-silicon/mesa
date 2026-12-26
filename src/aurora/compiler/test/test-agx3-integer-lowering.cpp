/* SPDX-License-Identifier: MIT */
#include <gtest/gtest.h>
#include <string>
#include <utility>
#include "agx3_compose/agx3_decode.h"
#include "util/bitset.h"
extern "C" {
#include "aurora/isa/disasm.h"
}
#include "agx3_uniform_integer_instr.h"
#include "agx_builder.h"
#include "agx_test.h"

TEST(AGX3UniformInteger, LoweringRetainsNativeOperands)
{
   void *mem = ralloc_context(NULL);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   for (auto size : {AGX_SIZE_16, AGX_SIZE_32}) {
      for (unsigned op = 0; op < 10; ++op) {
         agx_builder *b = agx_test_builder(mem);
         b->shader->key = &key;
         agx_index r = agx_temp(b->shader, size);
         agx_index u = agx_uniform(504, size);
         agx_index dest = agx_temp(b->shader, size);
         agx_instr *I;
         if (op < 3) {
            agx_index rhs = r;
            rhs.neg = op == 1;
            I = agx_iadd_to(b, dest, u, rhs, op == 2 ? 3 : 0);
         } else if (op == 3) {
            I = agx_imad_to(b, dest, u, r, agx_uniform(508, size), 0);
         } else {
            const unsigned tables[] = {0x8, 0xe, 0x6, 0x7, 0x1, 0x2};
            I = agx_bitop_to(b, dest, u, r, tables[op - 4]);
         }
         agx_lower_uniform_sources(b->shader);
         ASSERT_EQ(I->src[0].type, AGX_INDEX_UNIFORM);
         EXPECT_EQ(I->src[0].value, 504u);
         if (op == 3) {
            EXPECT_EQ(I->src[2].type, AGX_INDEX_UNIFORM);
         }

         /* The preserved operation must remain encodable after allocation,
          * including register cache hints and a full dependency mask. */
         I->dest[0] = agx_register(2, size);
         I->src[1].type = AGX_INDEX_REGISTER;
         I->src[1].value = 0;
         I->src[1].cache = true;
         agx3_uniform_integer_desc d;
         ASSERT_TRUE(agx3_uniform_integer_instruction(I, true, &d));
         d.wait_mask = 63;
         uint8_t bytes[16], length;
         EXPECT_TRUE(
            agx3_uniform_integer_encode(key.dev.encoding, &d, bytes, &length));
      }
   }
   ralloc_free(mem);
}

/* The table decoder only accepts fields that recompose to the input bytes.
 * Also check the stream disassembler recognizes the entire instruction. */
static void
check_agx3b_uniform(const agx_instr *I, unsigned uniform, unsigned shift)
{
   const bool mad = I->op == AGX_OPCODE_IMAD;
   const unsigned width = I->dest[0].size == AGX_SIZE_16 ? 1 : 2;
   agx3_uniform_integer_desc d;
   ASSERT_TRUE(
      agx3_uniform_integer_for_encoding(AGX_ISA_ENCODING_AGX3B, I, true, &d));
   d.wait_mask = 63;
   uint8_t bytes[16], length;
   ASSERT_TRUE(
      agx3_uniform_integer_encode(AGX_ISA_ENCODING_AGX3B, &d, bytes, &length));
   ASSERT_EQ(length, mad ? 12 : 10);
   const char *display = nullptr;
   ASSERT_EQ(agx3b_instr_length(bytes, length, &display), length);
   ASSERT_NE(display, nullptr);
   EXPECT_EQ(std::string(display, strcspn(display, " ")),
             mad ? "imadd" : "iadd");

   uint64_t f[AGX3_MAX_FIELDS] = {};
   ASSERT_GE(agx3_decode(&agx3b_table, bytes, length,
                         mad ? AGX3_MN_imadd : AGX3_MN_iadd, f),
             0);
   EXPECT_EQ(f[2], 4u);
   EXPECT_EQ(f[10], width);
   EXPECT_EQ(f[24], width);
   EXPECT_EQ(f[39], width);
   EXPECT_EQ(f[38], AGX3_UI_REGISTER);
   EXPECT_EQ(f[31], 2u);
   EXPECT_EQ(f[42], 1u); /* discard */
   if (mad) {
      EXPECT_EQ(f[23], AGX3_UI_REGISTER);
      EXPECT_EQ(f[16], 0u);
      EXPECT_EQ(f[25], 1u); /* cache */
      EXPECT_EQ(f[53], AGX3_UI_UNIFORM);
      EXPECT_EQ(f[47], uniform);
      EXPECT_EQ(f[54], width);
   } else {
      EXPECT_EQ(f[23], AGX3_UI_UNIFORM);
      EXPECT_EQ(f[17], uniform);
      EXPECT_EQ(f[53], 0u);
      EXPECT_EQ(f[54], shift);
   }
   for (unsigned i = 0; i < 6; ++i)
      EXPECT_EQ(f[(mad ? 60 : 45) + i], 1u);

   EXPECT_FALSE(
      agx3_uniform_integer_encode(AGX_ISA_ENCODING_AGX3C, &d, bytes, &length));
   EXPECT_FALSE(
      agx3_uniform_integer_for_encoding(AGX_ISA_ENCODING_AGX3C, I, true, &d));
}

TEST(AGX3UniformInteger, ShiftedUniformAdd)
{
   void *mem = ralloc_context(NULL);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   for (auto size : {AGX_SIZE_16, AGX_SIZE_32}) {
      for (unsigned u : {12u, 504u}) {
         for (unsigned shift = 1; shift <= 4; ++shift) {
            SCOPED_TRACE(testing::Message()
                         << size << " u" << u << " <<" << shift);
            agx_builder *b = agx_test_builder(mem);
            b->shader->key = &key;
            agx_instr *I =
               agx_iadd_to(b, agx_temp(b->shader, size), agx_uniform(u, size),
                           agx_temp(b->shader, size), shift);
            agx_lower_uniform_sources(b->shader);
            ASSERT_EQ(I->src[0].type, AGX_INDEX_UNIFORM);
            I->dest[0] = agx_register(4, size);
            I->src[1] = agx_register(2, size);
            I->src[1].discard = true;
            check_agx3b_uniform(I, u, shift);
         }
      }
   }
   ralloc_free(mem);
}

TEST(AGX3UniformInteger, MadUniformAddend)
{
   void *mem = ralloc_context(NULL);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   for (auto size : {AGX_SIZE_16, AGX_SIZE_32}) {
      for (unsigned u : {12u, 508u, size == AGX_SIZE_16 ? 511u : 510u}) {
         SCOPED_TRACE(testing::Message() << size << " u" << u);
         agx_builder *b = agx_test_builder(mem);
         b->shader->key = &key;
         agx_instr *I =
            agx_imad_to(b, agx_temp(b->shader, size), agx_temp(b->shader, size),
                        agx_temp(b->shader, size), agx_uniform(u, size), 0);
         agx_lower_uniform_sources(b->shader);
         ASSERT_EQ(I->src[2].type, AGX_INDEX_UNIFORM);
         I->dest[0] = agx_register(4, size);
         I->src[0] = agx_register(0, size);
         I->src[0].cache = true;
         I->src[1] = agx_register(2, size);
         I->src[1].discard = true;
         check_agx3b_uniform(I, u, 0);
      }
   }
   ralloc_free(mem);
}

TEST(AGX3UniformInteger, RejectsInvalidMadAddend)
{
   const auto enc = AGX_ISA_ENCODING_AGX3B;
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_instr *I = agx_imad_to(
      b, agx_register(4, AGX_SIZE_32), agx_register(0, AGX_SIZE_32),
      agx_register(2, AGX_SIZE_32), agx_uniform(510, AGX_SIZE_32), 0);
   agx3_uniform_integer_desc d, unused;
   ASSERT_TRUE(agx3_uniform_integer_for_encoding(enc, I, true, &d));
   uint8_t bytes[16], length;
   for (unsigned invalid : {511u, 512u}) {
      I->src[2].value = d.src[2].value = invalid;
      EXPECT_FALSE(agx3_uniform_integer_for_encoding(enc, I, true, &unused));
      EXPECT_FALSE(agx3_uniform_integer_encode(enc, &d, bytes, &length));
   }

   I->src[2] = agx_register(6, AGX_SIZE_32);
   d.src[2] = {AGX3_UI_REGISTER, 6};
   EXPECT_FALSE(agx3_uniform_integer_for_encoding(enc, I, true, &unused));
   EXPECT_FALSE(agx3_uniform_integer_encode(enc, &d, bytes, &length));
   ralloc_free(mem);
}

TEST(AGX3UniformInteger, RejectsUnsupportedShifts)
{
   const auto enc = AGX_ISA_ENCODING_AGX3B;
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_index r = agx_register(2, AGX_SIZE_32);
   agx_index u = agx_uniform(12, AGX_SIZE_32);
   agx_instr *I = agx_iadd_to(b, agx_register(4, AGX_SIZE_32), u, r, 2);
   agx3_uniform_integer_desc d, unused;
   ASSERT_TRUE(agx3_uniform_integer_for_encoding(enc, I, true, &d));
   uint8_t bytes[16], length;
   I->shift = d.shift = 5;
   EXPECT_FALSE(agx3_uniform_integer_for_encoding(enc, I, true, &unused));
   EXPECT_FALSE(agx3_uniform_integer_encode(enc, &d, bytes, &length));

   I->shift = d.shift = 2;
   I->src[1].neg = true;
   d.op = AGX3_UI_SUB;
   EXPECT_FALSE(agx3_uniform_integer_for_encoding(enc, I, true, &unused));
   EXPECT_FALSE(agx3_uniform_integer_encode(enc, &d, bytes, &length));

   I->src[0] = r;
   I->src[1] = u;
   d.op = AGX3_UI_ADD;
   std::swap(d.src[0], d.src[1]);
   EXPECT_FALSE(agx3_uniform_integer_for_encoding(enc, I, true, &unused));
   EXPECT_FALSE(agx3_uniform_integer_encode(enc, &d, bytes, &length));
   ralloc_free(mem);
}

TEST(AGX3UniformInteger, PromotesMadAddendOnlyOnAGX3B)
{
   for (auto enc : {AGX_ISA_ENCODING_AGX3B, AGX_ISA_ENCODING_AGX3C}) {
      for (unsigned bits : {16u, 32u}) {
         for (bool late : {false, true}) {
            void *mem = ralloc_context(NULL);
            agx_shader_key key = {};
            key.dev.encoding = enc;
            SCOPED_TRACE(testing::Message()
                         << enc << " bits=" << bits << " late=" << late);
            agx_builder *b = agx_test_builder(mem);
            b->shader->key = &key;
            b->shader->out = rzalloc(mem, struct agx_shader_info);
            b->shader->out->push_count = 508;
            const auto size = bits == 16 ? AGX_SIZE_16 : AGX_SIZE_32;
            const uint32_t value = bits == 16 ? 0x4321 : 0x87654321;
            agx_index c = agx_mov_imm(b, bits, value);
            agx_instr *I = agx_imad_to(b, agx_temp(b->shader, size),
                                       agx_temp(b->shader, size),
                                       agx_temp(b->shader, size), c, 0);
            if (late)
               agx_opt_promote_m5_float_constants(b->shader);
            else
               agx_opt_promote_constants(b->shader);

            if (enc == AGX_ISA_ENCODING_AGX3B) {
               ASSERT_EQ(I->src[2].type, AGX_INDEX_UNIFORM);
               EXPECT_EQ(I->src[2].value, 508u);
               EXPECT_EQ(b->shader->out->rodata.base_uniform, 508u);
               EXPECT_EQ(memcmp(b->shader->rodata, &value, bits / 8), 0);
               agx_lower_uniform_sources(b->shader);
               EXPECT_EQ(I->src[2].type, AGX_INDEX_UNIFORM);
            } else {
               EXPECT_EQ(I->src[2].type, AGX_INDEX_NORMAL);
               EXPECT_EQ(b->shader->out->push_count, 508u);
            }
            ralloc_free(mem);
         }
      }
   }
}

TEST(AGX3UniformInteger, LoweringCopiesUnsupportedDomains)
{
   void *mem = ralloc_context(NULL);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   for (unsigned variant = 0; variant < 7; ++variant) {
      agx_builder *b = agx_test_builder(mem);
      b->shader->key = &key;
      agx_index r = agx_temp(b->shader, AGX_SIZE_32);
      agx_index u = agx_uniform(12, AGX_SIZE_32);
      if (variant == 0)
         u.size = AGX_SIZE_16;
      if (variant == 1)
         u.value = 511;
      if (variant == 2)
         r = agx_uniform(14, AGX_SIZE_32);
      if (variant == 3)
         u.neg = true;
      if (variant == 4)
         u.abs = true;
      agx_instr *I = agx_iadd_to(b, agx_temp(b->shader, AGX_SIZE_32), u, r,
                                 variant == 5 ? 5 : 0);
      if (variant == 6)
         I->saturate = true;
      agx3_uniform_integer_desc d;
      EXPECT_FALSE(agx3_uniform_integer_instruction(I, false, &d));
      agx_lower_uniform_sources(b->shader);
      EXPECT_NE(I->src[0].type, AGX_INDEX_UNIFORM);
   }
   ralloc_free(mem);
}


TEST(AGX3UniformInteger, M5MadNativeBytesAndDomains)
{
   struct Witness {
      const char *hex;
      unsigned dest, a, u, c, wait;
      bool c_uniform, a_cache, a_discard, c_discard;
   } cases[] = {
      {"3782041a2100a112988442000500", 10, 2, 18, 20, 0,
       true, true, false, false},
      {"2f00041a2100a102a88442000f00", 0, 0, 18, 14, 128,
       true, false, true, false},
      {"2708047a2500a1020880e0000400", 0, 0, 12, 4, 2,
       false, false, true, true},
   };
   for (const auto &w : cases) {
      void *mem = ralloc_context(NULL);
      agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
      agx_builder *b = agx_test_builder(mem);
      b->shader->key = &key;
      agx_index r = agx_temp(b->shader, AGX_SIZE_32);
      agx_index u = agx_uniform(w.u, AGX_SIZE_32);
      agx_index c = w.c_uniform ? agx_uniform(w.c, AGX_SIZE_32)
                               : agx_temp(b->shader, AGX_SIZE_32);
      agx_instr *I = agx_imad_to(b, agx_temp(b->shader, AGX_SIZE_32),
                                 w.c_uniform ? r : u,
                                 w.c_uniform ? u : r, c, 0);
      agx3_uniform_integer_desc d;
      ASSERT_TRUE(agx3_uniform_integer_for_encoding(key.dev.encoding, I,
                                                    false, &d));
      agx_lower_uniform_sources(b->shader);
      EXPECT_EQ(I->src[w.c_uniform ? 1 : 0].type, AGX_INDEX_UNIFORM);
      I->dest[0] = agx_register(w.dest, AGX_SIZE_32);
      unsigned slot = w.c_uniform ? 0 : 1;
      I->src[slot] = agx_register(w.a, AGX_SIZE_32);
      I->src[slot].cache = w.a_cache;
      I->src[slot].discard = w.a_discard;
      if (!w.c_uniform) {
         I->src[2] = agx_register(w.c, AGX_SIZE_32);
         I->src[2].discard = w.c_discard;
      }
      ASSERT_TRUE(agx3_uniform_integer_for_encoding(key.dev.encoding, I,
                                                    true, &d));
      d.wait_mask = w.wait;
      uint8_t bytes[16], length;
      ASSERT_TRUE(agx3_uniform_integer_encode(key.dev.encoding, &d, bytes,
                                              &length));
      ASSERT_EQ(length, 14);
      for (unsigned j = 0; j < length; j++) {
         unsigned expected;
         ASSERT_EQ(sscanf(w.hex + 2*j, "%2x", &expected), 1);
         EXPECT_EQ(bytes[j], expected) << "byte " << j << " witness " << w.hex;
      }
      auto invalid = d;
      invalid.half = true;
      EXPECT_FALSE(agx3_uniform_integer_encode(key.dev.encoding, &invalid,
                                               bytes, &length));
      invalid = d;
      invalid.src[2] = {AGX3_UI_ZERO, 0};
      EXPECT_FALSE(agx3_uniform_integer_encode(key.dev.encoding, &invalid,
                                               bytes, &length));
      invalid = d;
      invalid.shift = 3;
      EXPECT_FALSE(agx3_uniform_integer_encode(key.dev.encoding, &invalid,
                                               bytes, &length));
      ralloc_free(mem);
   }
}

/* Native G17S AND and OR with a uniform operand, from the instruction corpus
 * in agx3_compose_corpus_vectors.c. Both operations commute, so the uniform
 * may arrive in either source. */
TEST(AGX3UniformInteger, M5BitwiseNativeBytesAndDomains)
{
   struct Witness {
      const char *hex;
      unsigned table, dest, src, uniform;
      bool dest_cache;
   } cases[] = {
      {"3300078a38f0a11204a5", 0x8, 10, 60, 148, true},
      {"2302078238f0a10a84a2", 0x8, 4, 30, 138, true},
      {"330207883830a11284a2", 0x8, 10, 34, 138, true},
      {"330207803830a10284a2", 0x8, 2, 2, 138, true},
      {"3302078032b8a11204a4", 0xe, 10, 10, 144, false},
      {"3302078032b8a11204a2", 0xe, 10, 10, 136, false},
   };
   const auto enc = AGX_ISA_ENCODING_AGX3C;
   for (const auto &w : cases) {
      for (unsigned slot : {0u, 1u}) {
         SCOPED_TRACE(testing::Message() << w.hex << " uniform slot " << slot);
         void *mem = ralloc_context(NULL);
         agx_shader_key key = {};
         key.dev.encoding = enc;
         agx_builder *b = agx_test_builder(mem);
         b->shader->key = &key;
         agx_index src[2];
         src[slot] = agx_uniform(w.uniform, AGX_SIZE_32);
         src[!slot] = agx_temp(b->shader, AGX_SIZE_32);
         agx_instr *I = agx_bitop_to(b, agx_temp(b->shader, AGX_SIZE_32),
                                     src[0], src[1], w.table);
         agx_lower_uniform_sources(b->shader);
         ASSERT_EQ(I->src[slot].type, AGX_INDEX_UNIFORM);

         I->dest[0] = agx_register(w.dest, AGX_SIZE_32);
         I->dest[0].cache = w.dest_cache;
         I->src[!slot] = agx_register(w.src, AGX_SIZE_32);
         I->src[!slot].discard = true;
         agx3_uniform_integer_desc d;
         ASSERT_TRUE(agx3_uniform_integer_for_encoding(enc, I, true, &d));
         uint8_t bytes[16], length;
         ASSERT_TRUE(agx3_uniform_integer_encode(enc, &d, bytes, &length));
         ASSERT_EQ(length, 10);
         for (unsigned j = 0; j < length; j++) {
            unsigned expected;
            ASSERT_EQ(sscanf(w.hex + 2 * j, "%2x", &expected), 1);
            EXPECT_EQ(bytes[j], expected) << "byte " << j;
         }

         /* Every dependency slot, a cached source and the top of the uniform
          * file survive the round trip through the decoder. */
         d.wait_mask = 0xff;
         d.src[!slot].discard = false;
         d.src[!slot].cache = true;
         d.src[slot].value = 510;
         ASSERT_TRUE(agx3_uniform_integer_encode(enc, &d, bytes, &length));
         uint64_t f[AGX3_MAX_FIELDS] = {};
         ASSERT_GE(agx3_decode(&agx3c_table, bytes, length,
                               w.table == 0x8 ? AGX3_MN_bit_and
                                              : AGX3_MN_bit_or, f), 0);
         EXPECT_EQ(f[2], w.dest);
         EXPECT_EQ(f[16], w.src);
         EXPECT_EQ(f[25], 1u);
         EXPECT_EQ(f[27], 0u);
         EXPECT_EQ(f[31], 510u);
         EXPECT_EQ(f[37], AGX3_UI_UNIFORM);
         for (unsigned i = 0; i < 8; ++i)
            EXPECT_EQ(f[44 + i], 1u);

         /* No native witness: 16-bit, other operations, two uniforms. */
         auto invalid = d;
         invalid.half = true;
         EXPECT_FALSE(
            agx3_uniform_integer_encode(enc, &invalid, bytes, &length));
         invalid = d;
         invalid.src[!slot] = {AGX3_UI_UNIFORM, 12};
         EXPECT_FALSE(
            agx3_uniform_integer_encode(enc, &invalid, bytes, &length));
         for (auto op : {AGX3_UI_XOR, AGX3_UI_NAND, AGX3_UI_NOR,
                         AGX3_UI_ANDC}) {
            invalid = d;
            invalid.op = op;
            EXPECT_FALSE(
               agx3_uniform_integer_encode(enc, &invalid, bytes, &length));
         }
         ralloc_free(mem);
      }
   }
}

/* A mask that does not fit the 8-bit immediate belongs in the constant range
 * of the uniform file, not in a register loaded by every thread. */
TEST(AGX3UniformInteger, M5BitwisePromotesWideMasks)
{
   const struct {
      unsigned table, bits;
      bool promotes;
   } cases[] = {
      {0x8, 32, true},  {0xe, 32, true},  {0x6, 32, false},
      {0x2, 32, false}, {0x8, 16, false}, {0xe, 16, false},
   };
   for (const auto &c : cases) {
      for (bool late : {false, true}) {
         for (unsigned slot : {0u, 1u}) {
            SCOPED_TRACE(testing::Message() << "table " << c.table << " bits "
                                            << c.bits << " late " << late
                                            << " slot " << slot);
            void *mem = ralloc_context(NULL);
            agx_shader_key key = {};
            key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
            agx_builder *b = agx_test_builder(mem);
            b->shader->key = &key;
            b->shader->out = rzalloc(mem, struct agx_shader_info);
            b->shader->out->push_count = 16;
            const auto size = c.bits == 16 ? AGX_SIZE_16 : AGX_SIZE_32;
            const uint32_t mask = c.bits == 16 ? 0x7f80 : 0x7f800000;
            agx_index src[2];
            src[slot] = agx_mov_imm(b, c.bits, mask);
            src[!slot] = agx_temp(b->shader, size);
            agx_instr *I = agx_bitop_to(b, agx_temp(b->shader, size), src[0],
                                        src[1], c.table);
            if (late)
               agx_opt_promote_m5_float_constants(b->shader);
            else
               agx_opt_promote_constants(b->shader);
            agx_lower_uniform_sources(b->shader);

            ASSERT_EQ(I->src[slot].type,
                      c.promotes ? AGX_INDEX_UNIFORM : AGX_INDEX_NORMAL);
            if (c.promotes) {
               uint32_t value;
               memcpy(&value,
                      &b->shader->rodata[I->src[slot].value -
                                         b->shader->out->rodata.base_uniform],
                      sizeof(value));
               EXPECT_EQ(value, mask);
            }
            ralloc_free(mem);
         }
      }
   }
}

TEST(AGX3UniformInteger, M5MadPromotesBothConstantsTogether)
{
   for (bool constant_first : {false, true}) {
      void *mem = ralloc_context(NULL);
      agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
      agx_builder *b = agx_test_builder(mem);
      b->shader->key = &key;
      b->shader->out = rzalloc(mem, struct agx_shader_info);
      b->shader->out->push_count = 16;
      agx_index r = agx_temp(b->shader, AGX_SIZE_32);
      agx_index m = agx_mov_imm(b, 32, 1664525);
      agx_index c = agx_mov_imm(b, 32, 1013904223);
      agx_instr *I = agx_imad_to(b, agx_temp(b->shader, AGX_SIZE_32),
                                 constant_first ? m : r,
                                 constant_first ? r : m, c, 0);
      agx_opt_promote_constants(b->shader);
      unsigned ms = constant_first ? 0 : 1;
      ASSERT_EQ(I->src[ms].type, AGX_INDEX_UNIFORM);
      ASSERT_EQ(I->src[2].type, AGX_INDEX_UNIFORM);
      uint32_t value;
      memcpy(&value, &b->shader->rodata[I->src[ms].value -
                  b->shader->out->rodata.base_uniform], sizeof(value));
      EXPECT_EQ(value, 1664525u);
      memcpy(&value, &b->shader->rodata[I->src[2].value -
                  b->shader->out->rodata.base_uniform], sizeof(value));
      EXPECT_EQ(value, 1013904223u);
      agx3_uniform_integer_desc d;
      EXPECT_TRUE(agx3_uniform_integer_for_encoding(key.dev.encoding, I,
                                                   false, &d));
      ralloc_free(mem);
   }
}


TEST(AGX3UniformInteger, M5MadPromotionRefusesUnwitnessedDomains)
{
   for (unsigned variant = 0; variant < 6; variant++) {
      void *mem = ralloc_context(NULL);
      agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
      agx_builder *b = agx_test_builder(mem);
      b->shader->key = &key;
      b->shader->out = rzalloc(mem, struct agx_shader_info);
      b->shader->out->push_count = variant == 5 ? 510 : 16;
      auto size = variant == 0 ? AGX_SIZE_16 : AGX_SIZE_32;
      agx_index r = agx_temp(b->shader, size);
      agx_index m = agx_mov_imm(b, size == AGX_SIZE_16 ? 16 : 32, 1664525);
      agx_index c = agx_mov_imm(b, size == AGX_SIZE_16 ? 16 : 32, 1013904223);
      if (variant == 1)
         m.neg = true;
      if (variant == 2)
         c.abs = true;
      agx_instr *I = agx_imad_to(b, agx_temp(b->shader, size), r, m, c,
                                 variant == 3 ? 3 : 0);
      I->saturate = variant == 4;
      agx_opt_promote_constants(b->shader);
      EXPECT_NE(I->src[2].type, AGX_INDEX_UNIFORM) << variant;
      if (variant == 5) {
         EXPECT_EQ(I->src[1].type, AGX_INDEX_UNIFORM);
         agx3_uniform_integer_desc d;
         EXPECT_TRUE(agx3_uniform_integer_for_encoding(key.dev.encoding, I,
                                                      false, &d));
      } else {
         EXPECT_NE(I->src[1].type, AGX_INDEX_UNIFORM) << variant;
      }
      ralloc_free(mem);
   }
}

TEST(AGX3IntegerLowering, Agx3bLowersIabsToCompareSelect)
{
   glsl_type_singleton_init_or_ref();
   for (unsigned bits : {16u, 32u}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "agx3b lower iabs");
      nir_def *in = agx_test_load_preamble(&b, 1, 64, 0);
      nir_def *out = agx_test_load_preamble(&b, 1, 64, 4);
      nir_def *id = nir_load_subgroup_invocation(&b);
      nir_def *addr = nir_iadd(&b, in, nir_u2u64(&b, nir_ishl_imm(&b, id, 3)));
      nir_def *pair = nir_load_global(&b, 2, bits, addr);
      nir_def *diff =
         nir_isub(&b, nir_channel(&b, pair, 0), nir_channel(&b, pair, 1));
      nir_def *sad = nir_iabs(&b, diff);
      nir_def *single = nir_iabs(&b, nir_channel(&b, pair, 0));
      nir_store_global(&b, nir_iadd(&b, sad, single), out);

      struct agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      agx_preprocess_nir(b.shader);
      struct agx_shader_part part = {};
      ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part)) << bits;
      EXPECT_GT(part.info.stats.instrs, 0u) << bits;
      unsigned iabs_count = 0, ishr_count = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_op op = nir_instr_as_alu(instr)->op;
            if (op == nir_op_iabs)
               iabs_count++;
            else if (op == nir_op_ishr)
               ishr_count++;
         }
      }
      EXPECT_EQ(iabs_count, 0u) << bits;
      EXPECT_EQ(ishr_count, 0u) << bits;
      free(part.binary);
      ralloc_free(b.shader);
   }
   glsl_type_singleton_decref();
}
