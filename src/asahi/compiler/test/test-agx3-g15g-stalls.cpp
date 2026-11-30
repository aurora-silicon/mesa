/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * EXPERIMENT (lane RT-HVTRACE): G15G scheduling-stall pads, HK_G15G_STALLS.
 */
#include "agx_test.h"
#include "agx3_pack.h"
extern "C" {
#include "agx3_rt_gen1_aabb.h"
#include "agx3_rt_gen1_default.h"
#include "agx3_rt_gen1_triangle.h"
}
#include "agx3_rt_gen1_stall.h"
#include <gtest/gtest.h>
#include <stdlib.h>
#include <vector>

namespace {

/* nop(W) + three plain nops, W != 0, at an even offset. */
unsigned
count_rule_pads(const uint8_t *p, size_t size, unsigned *masked)
{
   unsigned n = 0;
   *masked = 0;
   for (size_t off = 0; off + 8 <= size; off += 2) {
      if (p[off] == 0x06 && p[off + 2] == 0x06 && !p[off + 3] &&
          p[off + 4] == 0x06 && !p[off + 5] && p[off + 6] == 0x06 &&
          !p[off + 7]) {
         n++;
         *masked += p[off + 1] != 0;
         off += 6;
      }
   }
   return n;
}

/* An SCS load and an ALU consumer of its result: the consumer waits. */
std::vector<uint8_t>
pack(enum agx_chip chip, const char *mode)
{
   if (mode)
      setenv("HK_G15G_STALLS", mode, 1);
   else
      unsetenv("HK_G15G_STALLS");
   void *memctx = ralloc_context(nullptr);
   agx_builder *b = agx_test_builder(memctx);
   agx_shader_key key = {};
   agx_shader_info info = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = chip;
   b->shader->key = &key;
   b->shader->out = &info;
   b->shader->nir = rzalloc(memctx, nir_shader);
   b->shader->nir->info.stage = MESA_SHADER_COMPUTE;
   b->shader->stage = info.stage = MESA_SHADER_COMPUTE;
   b->shader->max_reg = 32;
   agx_index result = agx_register(12, AGX_SIZE_32);
   agx_scs_load_register_indexed_agx3_to(
      b, result, agx_register(32, AGX_SIZE_32), agx_register(28, AGX_SIZE_32),
      512, AGX_FORMAT_I32, 1, 3, false, false);
   agx_iadd_to(b, agx_register(16, AGX_SIZE_32), result,
               agx_register(4, AGX_SIZE_32), 0);
   agx_scs_store_register_indexed_agx3(
      b, agx_register(16, AGX_SIZE_32), agx_register(32, AGX_SIZE_32),
      agx_register(28, AGX_SIZE_32), 0, AGX_FORMAT_I32, 1, 3);
   agx_stop(b);
   util_dynarray binary = UTIL_DYNARRAY_INIT;
   EXPECT_TRUE(agx3_pack_binary(b->shader, &binary));
   std::vector<uint8_t> out((uint8_t *)binary.data,
                            (uint8_t *)binary.data + binary.size);
   util_dynarray_fini(&binary);
   ralloc_free(memctx);
   unsetenv("HK_G15G_STALLS");
   return out;
}

} // namespace

TEST(G15GStalls, CompilerPadsWaitsOnG15GOnly)
{
   const std::vector<uint8_t> base = pack(AGX_CHIP_G15G, nullptr);
   const std::vector<uint8_t> zero = pack(AGX_CHIP_G15G, "0");
   const std::vector<uint8_t> rule = pack(AGX_CHIP_G15G, "rule");
   const std::vector<uint8_t> all = pack(AGX_CHIP_G15G, "all");
   unsigned masked;

   /* Default and "0" are today's bytes. */
   EXPECT_EQ(base, zero);
   EXPECT_EQ(count_rule_pads(base.data(), base.size(), &masked), 0u);

   /* rule: at least the consumer's wait gets nop(W) + 3 nops, 8 bytes each,
    * and nothing else changes size. */
   const unsigned pads = count_rule_pads(rule.data(), rule.size(), &masked);
   EXPECT_GE(masked, 1u);
   EXPECT_EQ(pads, masked);
   EXPECT_EQ(rule.size(), base.size() + 8 * pads);

   /* all pads every instruction, so it is larger still. */
   EXPECT_GT(all.size(), rule.size());

   /* No other chip pads, whatever the environment says. */
   for (enum agx_chip chip : {AGX_CHIP_G15S, AGX_CHIP_G16G, AGX_CHIP_G17P}) {
      const std::vector<uint8_t> off = pack(chip, nullptr);
      EXPECT_EQ(pack(chip, "rule"), off);
      EXPECT_EQ(pack(chip, "all"), off);
      EXPECT_EQ(count_rule_pads(off.data(), off.size(), &masked), 0u);
   }
}

TEST(G15GStalls, RuntimeProgramsPadAndFit)
{
   static uint64_t rows[AGX3_RT_GEN1_RUNTIME_MAP_ROWS][3];
   ASSERT_TRUE(agx3_rt_gen1_runtime_code_map(rows));
   static uint8_t body[3][3][0x10000];
   size_t len[3][3];
   const enum agx_stall_mode modes[] = {AGX_STALLS_OFF, AGX_STALLS_RULE,
                                        AGX_STALLS_ALL};
   for (unsigned m = 0; m < 3; ++m) {
      SCOPED_TRACE(m);
      agx3_rt_gen1_set_stall_mode(modes[m]);
      ASSERT_TRUE(agx3_rt_gen1_default_body_generate(body[m][0], &len[m][0]));
      ASSERT_TRUE(agx3_rt_gen1_triangle_body_generate(body[m][1], 0x10000,
                                                      &len[m][1]));
      ASSERT_TRUE(agx3_rt_gen1_aabb_body_generate(body[m][2], 0x10000,
                                                  &len[m][2]));
      /* OFF and RULE fit their slot bindings; ALL does not (the driver
       * uses RULE for the runtime programs under ALL). */
      if (modes[m] != AGX_STALLS_ALL) {
         EXPECT_LE(len[m][0], rows[0][1]);
         EXPECT_LE(len[m][1], rows[AGX3_RT_GEN1_TRIANGLE_SLOT * 3][1]);
         EXPECT_LE(len[m][2], rows[AGX3_RT_GEN1_AABB_SLOT * 3][1]);
      }
   }
   agx3_rt_gen1_set_stall_mode(AGX_STALLS_OFF);
   for (unsigned p = 0; p < 3; ++p) {
      unsigned masked;
      /* Off: no pad after the 64-byte constant-program prefix. */
      EXPECT_EQ(count_rule_pads(body[0][p] + 64, len[0][p] - 64, &masked), 0u);
      /* rule: only masked pads, 8 bytes each. */
      const unsigned pads =
         count_rule_pads(body[1][p] + 64, len[1][p] - 64, &masked);
      EXPECT_EQ(pads, masked);
      EXPECT_EQ(len[1][p], len[0][p] + 8 * pads);
      EXPECT_GT(len[2][p], len[1][p]);
   }
   /* The default traversal body waits on its rld/ldscs results. */
   unsigned masked;
   count_rule_pads(body[1][0] + 64, len[1][0] - 64, &masked);
   EXPECT_GE(masked, 1u);
}
