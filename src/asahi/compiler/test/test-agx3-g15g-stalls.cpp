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
#include "agx3_binder.h"
#include "agx3_atomic_core.h"
#include "agx3_mem_core.h"
#include <gtest/gtest.h>
#include <stdlib.h>
#include <string.h>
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

/* EXPERIMENT (RT-HVTRACE): HK_RT_TRI_MARK. Off is today's triangle body; on
 * adds the entry marker at body offset 64 and the exit marker just before the
 * final `end`, and the native body between them is unchanged. */
TEST(G15GStalls, TriangleMarkOnlyAddsEntryAndExit)
{
   static uint8_t off[0x10000], on[0x10000], off2[0x10000];
   size_t noff, non, noff2;
   const uint64_t va = UINT64_C(0x123456789000);
   for (enum agx_stall_mode m : {AGX_STALLS_OFF, AGX_STALLS_RULE}) {
      SCOPED_TRACE(m);
      agx3_rt_gen1_set_stall_mode(m);
      agx3_rt_gen1_triangle_set_mark(0);
      ASSERT_TRUE(agx3_rt_gen1_triangle_body_generate(off, sizeof(off), &noff));
      agx3_rt_gen1_triangle_set_mark(va);
      ASSERT_TRUE(agx3_rt_gen1_triangle_body_generate(on, sizeof(on), &non));
      agx3_rt_gen1_triangle_set_mark(0);
      ASSERT_TRUE(agx3_rt_gen1_triangle_body_generate(off2, sizeof(off2), &noff2));
      /* Off is deterministic and has no marker. */
      ASSERT_EQ(noff, noff2);
      EXPECT_EQ(memcmp(off, off2, noff), 0);
      /* Two equal-size markers: 3 ldimm + 1 atomicdev each. */
      ASSERT_GT(non, noff);
      ASSERT_EQ((non - noff) % 2, 0u);
      const size_t mk = (non - noff) / 2;
      EXPECT_EQ(memcmp(on, off, 64), 0);
      /* Native body = on[64+mk .. non-mk-tail) == off[64 .. noff-tail),
       * tail = the final `end` (it waits on nothing: no pad in RULE). */
      const size_t tail =
         agx3_bind_form_size(AGX_ISA_ENCODING_AGX3B, AGX3_MN_end, 0);
      ASSERT_GT(tail, 0u);
      EXPECT_EQ(memcmp(on + non - tail, off + noff - tail, tail), 0);
      EXPECT_EQ(memcmp(on + 64 + mk, off + 64, noff - 64 - tail), 0);
      /* Each marker is exactly: ldimm h40 = va lo, ldimm h42 = va hi,
       * ldimm h62 = 1, atomicdev add [h40:h43] += h62 (no return). Entry
       * at body offset 64; exit right before `end`, at va + 4. */
      for (unsigned k = 0; k < 2; ++k) {
         const uint64_t at = va + 4 * k;
         std::vector<uint8_t> want;
         const uint32_t imm[3][2] = {{40, (uint32_t)at}, {42, (uint32_t)(at >> 32)}, {62, 1}};
         for (auto &i : imm) {
            struct agx3_encoded_ldimm e;
            ASSERT_TRUE(agx3_pack_ldimm_u32(AGX_ISA_ENCODING_AGX3B, i[0], i[1], &e));
            want.insert(want.end(), e.bytes, e.bytes + e.length);
         }
         struct agx3_device_atomic_desc d = {};
         d.op = AGX3_ATOMIC_ADD;
         d.value = 62;
         d.base_kind = AGX3_ATOMIC_BASE_REGISTER;
         d.base = 40;
         d.index_kind = AGX3_ATOMIC_INDEX_IMMEDIATE;
         uint8_t ab[AGX3_ATOMIC_MAX_LENGTH], an;
         ASSERT_TRUE(agx3_atomic_encode_device(AGX_ISA_ENCODING_AGX3B, &d, ab, &an));
         want.insert(want.end(), ab, ab + an);
         ASSERT_EQ(want.size(), mk);
         const uint8_t *got = k ? on + non - tail - mk : on + 64;
         EXPECT_EQ(memcmp(got, want.data(), mk), 0) << "marker " << k;
      }
   }
   agx3_rt_gen1_set_stall_mode(AGX_STALLS_OFF);
}

/* EXPERIMENT (RT-HVTRACE): HK_RT_TRI_MARK=2 snapshot. =0 and =1 bodies are
 * unchanged by the snapshot switch; =2 generates, fits the slot, starts with
 * the entry dump (ldimm h40/h42 = va + 0x100, 13 stdev of h0..h99) and then
 * the =1 entry marker. */
TEST(G15GStalls, TriangleSnapshotKeepsMark0And1)
{
   static uint64_t rows[AGX3_RT_GEN1_RUNTIME_MAP_ROWS][3];
   ASSERT_TRUE(agx3_rt_gen1_runtime_code_map(rows));
   static uint8_t a[0x10000], b[0x10000], snap[0x10000];
   size_t na, nb, ns;
   const uint64_t va = UINT64_C(0x123456789000);
   for (enum agx_stall_mode m : {AGX_STALLS_OFF, AGX_STALLS_RULE}) {
      SCOPED_TRACE(m);
      agx3_rt_gen1_set_stall_mode(m);
      for (uint64_t mark : {UINT64_C(0), va}) {
         agx3_rt_gen1_triangle_set_mark(mark);
         agx3_rt_gen1_triangle_set_snapshot(false);
         ASSERT_TRUE(agx3_rt_gen1_triangle_body_generate(a, sizeof(a), &na));
         /* The switch alone does nothing without a mark VA. */
         agx3_rt_gen1_triangle_set_snapshot(!mark);
         ASSERT_TRUE(agx3_rt_gen1_triangle_body_generate(b, sizeof(b), &nb));
         ASSERT_EQ(na, nb);
         EXPECT_EQ(memcmp(a, b, na), 0);
      }
      agx3_rt_gen1_triangle_set_mark(va);
      agx3_rt_gen1_triangle_set_snapshot(true);
      ASSERT_TRUE(agx3_rt_gen1_triangle_body_generate(snap, sizeof(snap), &ns));
      EXPECT_GT(ns, nb);
      EXPECT_LE(ns, rows[AGX3_RT_GEN1_TRIANGLE_SLOT * 3][1]);
      std::vector<uint8_t> want(snap, snap + 64);
      const uint32_t imm[2][2] = {{40, (uint32_t)(va + AGX3_RT_GEN1_TRI_SNAP_ENTRY)},
                                  {42, (uint32_t)((va + AGX3_RT_GEN1_TRI_SNAP_ENTRY) >> 32)}};
      for (auto &i : imm) {
         struct agx3_encoded_ldimm e;
         ASSERT_TRUE(agx3_pack_ldimm_u32(AGX_ISA_ENCODING_AGX3B, i[0], i[1], &e));
         want.insert(want.end(), e.bytes, e.bytes + e.length);
      }
      for (unsigned k = 0; k < 13; ++k) {
         struct agx3_mem_desc d = {};
         d.data = 8 * k;
         d.width = AGX3_MEM_W32;
         d.mask = k < 12 ? 15 : 3;
         d.base = 40;
         d.idx_kind = AGX3_MEM_IDX_IMM;
         d.byte_off = 16 * k;
         uint8_t sb[AGX3_MEM_MAX_LENGTH], sn;
         ASSERT_TRUE(agx3_mem_encode_store(AGX_ISA_ENCODING_AGX3B, &d, sb, &sn));
         want.insert(want.end(), sb, sb + sn);
      }
      ASSERT_LE(want.size(), ns);
      EXPECT_EQ(memcmp(snap, want.data(), want.size()), 0);
      /* ... followed by the =1 entry marker, the =1 body's first bytes. */
      EXPECT_EQ(memcmp(snap + want.size(), b + 64, 38), 0);
      unsigned op, immv, data;
      EXPECT_TRUE(agx3_rt_gen1_triangle_snapshot_store(0, &op, &immv, &data));
      EXPECT_FALSE(agx3_rt_gen1_triangle_snapshot_store(AGX3_RT_GEN1_TRI_SNAP_STORES, &op, &immv, &data));
   }
   agx3_rt_gen1_triangle_set_snapshot(false);
   agx3_rt_gen1_triangle_set_mark(0);
   agx3_rt_gen1_set_stall_mode(AGX_STALLS_OFF);
}

/* EXPERIMENT (RT-HVTRACE): HK_RT_TRI_MARK=3/4 sweeps. The sweep switch alone
 * (no mark VA) and the =1/=2 bodies are unchanged; =3 and =4 generate, fit
 * the slot in OFF and RULE modes, keep the =1 body after the sweep, and =4
 * encodes at least the three SRs the body reads (7, 57, 58). */
TEST(G15GStalls, TriangleSweepKeepsMark0To2)
{
   static uint64_t rows[AGX3_RT_GEN1_RUNTIME_MAP_ROWS][3];
   ASSERT_TRUE(agx3_rt_gen1_runtime_code_map(rows));
   static uint8_t a[0x10000], b[0x10000], w[0x10000];
   size_t na, nb, nw;
   const uint64_t va = UINT64_C(0x123456789000);
   for (enum agx_stall_mode m : {AGX_STALLS_OFF, AGX_STALLS_RULE}) {
      SCOPED_TRACE(m);
      agx3_rt_gen1_set_stall_mode(m);
      for (int mode = 0; mode < 3; ++mode) {
         agx3_rt_gen1_triangle_set_mark(mode ? va : 0);
         agx3_rt_gen1_triangle_set_snapshot(mode == 2);
         agx3_rt_gen1_triangle_set_sweep(0);
         ASSERT_TRUE(agx3_rt_gen1_triangle_body_generate(a, sizeof(a), &na));
         agx3_rt_gen1_triangle_set_sweep(mode ? 0 : 5);
         ASSERT_TRUE(agx3_rt_gen1_triangle_body_generate(b, sizeof(b), &nb));
         ASSERT_EQ(na, nb);
         EXPECT_EQ(memcmp(a, b, na), 0);
      }
      agx3_rt_gen1_triangle_set_snapshot(false);
      agx3_rt_gen1_triangle_set_sweep(0);
      agx3_rt_gen1_triangle_set_mark(va);
      ASSERT_TRUE(agx3_rt_gen1_triangle_body_generate(a, sizeof(a), &na));
      for (unsigned mode : {3u, 4u, 5u}) {
         SCOPED_TRACE(mode);
         agx3_rt_gen1_triangle_set_sweep(mode);
         ASSERT_TRUE(agx3_rt_gen1_triangle_body_generate(w, sizeof(w), &nw));
         EXPECT_LE(nw, rows[AGX3_RT_GEN1_TRIANGLE_SLOT * 3][1]);
         ASSERT_GT(nw, na);
         /* Same prefix, then the sweep, then exactly the =1 body. */
         EXPECT_EQ(memcmp(w, a, 64), 0);
         EXPECT_EQ(memcmp(w + (nw - na) + 64, a + 64, na - 64), 0);
         if (mode == 4) {
            for (unsigned sr : {7u, 57u, 58u}) {
               const struct agx3_field_kv f[] = {{2, 4}, {9, 2}, {10, 1}, {12, 1},
                                                 {21, sr}, {23, 7}, {24, 1}, {38, 1}};
               uint8_t bytes[16], n;
               ASSERT_TRUE(agx3_bind_compose(AGX_ISA_ENCODING_AGX3B, AGX3_MN_rld, 0, f, 8,
                                             NULL, 0, bytes, &n));
               bool found = false;
               for (size_t i = 64; i + n <= nw - na + 64 && !found; i += 2)
                  found = !memcmp(w + i, bytes, n);
               EXPECT_TRUE(found) << "sr " << sr;
            }
         }
      }
   }
   agx3_rt_gen1_triangle_set_sweep(0);
   agx3_rt_gen1_triangle_set_mark(0);
   agx3_rt_gen1_set_stall_mode(AGX_STALLS_OFF);
}

/* EXPERIMENT (RT-HVTRACE): HK_RT_G15_LEAFPTR. Off is unchanged; on, the body
 * keeps its length and differs only in the byte immediates of the seven
 * lddevs through the candidate pointer, each by the requested offset. */
TEST(G15GStalls, TriangleLeafptrOnlyMovesPointerLoads)
{
   static uint8_t a[0x10000], b[0x10000], c[0x10000];
   size_t na, nb, nc;
   for (enum agx_stall_mode m : {AGX_STALLS_OFF, AGX_STALLS_RULE}) {
      SCOPED_TRACE(m);
      agx3_rt_gen1_set_stall_mode(m);
      agx3_rt_gen1_triangle_set_leafptr(0);
      ASSERT_TRUE(agx3_rt_gen1_triangle_body_generate(a, sizeof(a), &na));
      agx3_rt_gen1_triangle_set_leafptr(0x40);
      ASSERT_TRUE(agx3_rt_gen1_triangle_body_generate(b, sizeof(b), &nb));
      agx3_rt_gen1_triangle_set_leafptr(0);
      ASSERT_TRUE(agx3_rt_gen1_triangle_body_generate(c, sizeof(c), &nc));
      ASSERT_EQ(na, nc);
      EXPECT_EQ(memcmp(a, c, na), 0);
      ASSERT_EQ(na, nb);
      /* Differences are confined to 7 instructions of 14 bytes. */
      unsigned runs = 0;
      for (size_t i = 0; i < na; ++i)
         if (a[i] != b[i] && (i == 0 || a[i - 1] == b[i - 1]))
            runs++;
      EXPECT_GE(runs, 7u);
      EXPECT_LE(runs, 14u);
   }
   agx3_rt_gen1_set_stall_mode(AGX_STALLS_OFF);
}
