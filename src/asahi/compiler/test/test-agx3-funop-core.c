/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Byte-exact replay of Apple's own funop encodings.
 *
 * Every expected byte string below was decoded out of Apple's offline
 * translator output: the transcendental probe corpus
 * (research/gpu/transcendental-int-re/corpus/{g15g,g16g,g17s}, kernels) and
 * the fragment gradient corpus (corpus_frag, render pipelines). AGX3b bytes
 * are from g16g and are byte-identical on g15g (verified in the research
 * pass); AGX3c bytes are from g17s. If this core ever stops reproducing them
 * it is emitting something Apple never emitted.
 */

#include "agx3_funop_core.h"
#include "agx3_compose/agx3_decode.h"

#include <stdio.h>
#include <string.h>

static unsigned failures;
static unsigned checks;

static void
expect(const char *what, bool ok, const uint8_t *bytes, uint8_t len,
       const char *expected_hex)
{
   char got[2 * AGX3_FUNOP_MAX_LENGTH + 1] = {0};

   checks++;

   if (!ok) {
      fprintf(stderr, "%s: refused\n", what);
      failures++;
      return;
   }

   for (unsigned i = 0; i < len; ++i)
      snprintf(got + 2 * i, 3, "%02x", bytes[i]);

   if (strcmp(got, expected_hex) != 0) {
      fprintf(stderr, "%s: got %s, expected %s\n", what, got, expected_hex);
      failures++;
   }
}

static void
expect_refused(const char *what, bool ok)
{
   checks++;
   if (ok) {
      fprintf(stderr, "%s: accepted, expected refusal\n", what);
      failures++;
   }
}

static void
expect_cond(const char *what, bool cond)
{
   checks++;
   if (!cond) {
      fprintf(stderr, "%s: failed\n", what);
      failures++;
   }
}

static bool
runtime_eq(const struct agx3_funop_runtime *a,
           const struct agx3_funop_runtime *b)
{
   return a->dest_cache == b->dest_cache && a->src_cache == b->src_cache &&
          a->src_discard == b->src_discard && a->dest_16 == b->dest_16 &&
          a->src_16 == b->src_16;
}

static void
check_carries_wait_contract(void)
{
   static const enum agx3_funop ops[] = {
      AGX3_FUNOP_FLOOR, AGX3_FUNOP_CEIL, AGX3_FUNOP_TRUNC, AGX3_FUNOP_RINT,
      AGX3_FUNOP_LOG2,  AGX3_FUNOP_EXP2, AGX3_FUNOP_SINC,  AGX3_FUNOP_DFDX,
      AGX3_FUNOP_DFDY,  AGX3_FUNOP_RSQRT, AGX3_FUNOP_SQRT_STEP,
   };

   for (unsigned i = 0; i < sizeof(ops) / sizeof(ops[0]); ++i) {
      const enum agx3_funop op = ops[i];
      const bool waitable_b = op <= AGX3_FUNOP_EXP2;
      const bool waitable_g17 =
         op <= AGX3_FUNOP_EXP2 || op == AGX3_FUNOP_RSQRT ||
         op == AGX3_FUNOP_SQRT_STEP;

      expect_cond("carries_wait AGX3B",
                  agx3_funop_carries_wait(AGX_ISA_ENCODING_AGX3B, op) ==
                     waitable_b);
      expect_cond("carries_wait AGX3C",
                  agx3_funop_carries_wait(AGX_ISA_ENCODING_AGX3C, op) ==
                     waitable_g17);
      expect_cond("carries_wait AGX3D",
                  agx3_funop_carries_wait(AGX_ISA_ENCODING_AGX3D, op) ==
                     waitable_g17);
      expect_cond("carries_wait AGX2 refused",
                  !agx3_funop_carries_wait(AGX_ISA_ENCODING_AGX2, op));
   }

   expect_cond("carries_wait COUNT refused",
               !agx3_funop_carries_wait(AGX_ISA_ENCODING_AGX3C,
                                        AGX3_FUNOP_COUNT));
   expect_cond("carries_wait negative op refused",
               !agx3_funop_carries_wait(AGX_ISA_ENCODING_AGX3C,
                                        (enum agx3_funop)-1));
}

static void
check_aliasing_and_failure_preservation(void)
{
   uint8_t ref_b[AGX3_FUNOP_MAX_LENGTH] = {0};
   uint8_t ref_b_len = 0;
   uint8_t ref_c[AGX3_FUNOP_MAX_LENGTH] = {0};
   uint8_t ref_c_len = 0;
   uint8_t ref_d[AGX3_FUNOP_MAX_LENGTH] = {0};
   uint8_t ref_d_len = 0;
   const struct agx3_funop_runtime rt_half = {
      .dest_cache = true,
      .src_cache = true,
      .src_discard = false,
      .dest_16 = true,
      .src_16 = true,
   };

   expect_cond("ref AGX3B encode",
               agx3_funop_encode(AGX_ISA_ENCODING_AGX3B, AGX3_FUNOP_FLOOR, 4,
                                 6, false, false, false, 1u << 2, ref_b,
                                 &ref_b_len) &&
                  ref_b_len == AGX3_FUNOP_MAX_LENGTH);
   expect_cond("ref AGX3C runtime encode",
               agx3_funop_encode_g17g(AGX3_FUNOP_LOG2, 9, 0, false, false,
                                      false, 128, &rt_half, ref_c,
                                      &ref_c_len) &&
                  ref_c_len == AGX3_FUNOP_MAX_LENGTH);
   expect_cond("ref AGX3D runtime encode",
               agx3_funop_encode_runtime(AGX_ISA_ENCODING_AGX3D,
                                         AGX3_FUNOP_LOG2, 9, 0, false, false,
                                         false, 128, &rt_half, ref_d,
                                         &ref_d_len) &&
                  ref_d_len == AGX3_FUNOP_MAX_LENGTH);

   /* Adjacent non-overlapping layouts must succeed (off-by-one control). */
   {
      struct {
         uint8_t out[AGX3_FUNOP_MAX_LENGTH];
         uint8_t len;
      } adj_after;
      memset(&adj_after, 0xa5, sizeof(adj_after));
      expect_cond("adjacent out then len",
                  agx3_funop_encode(AGX_ISA_ENCODING_AGX3B, AGX3_FUNOP_FLOOR,
                                    4, 6, false, false, false, 1u << 2,
                                    adj_after.out, &adj_after.len) &&
                     adj_after.len == ref_b_len &&
                     memcmp(adj_after.out, ref_b, ref_b_len) == 0);

      struct {
         uint8_t len;
         uint8_t out[AGX3_FUNOP_MAX_LENGTH];
      } adj_before;
      memset(&adj_before, 0xa5, sizeof(adj_before));
      expect_cond("adjacent len then out",
                  agx3_funop_encode(AGX_ISA_ENCODING_AGX3B, AGX3_FUNOP_FLOOR,
                                    4, 6, false, false, false, 1u << 2,
                                    adj_before.out, &adj_before.len) &&
                     adj_before.len == ref_b_len &&
                     memcmp(adj_before.out, ref_b, ref_b_len) == 0);

      struct {
         struct agx3_funop_runtime runtime;
         uint8_t out[AGX3_FUNOP_MAX_LENGTH];
         uint8_t len;
      } adj_rt_first;
      adj_rt_first.runtime = rt_half;
      memset(adj_rt_first.out, 0xa5, sizeof(adj_rt_first.out));
      adj_rt_first.len = 0x5a;
      expect_cond("adjacent runtime then out then len",
                  agx3_funop_encode_runtime(AGX_ISA_ENCODING_AGX3D,
                                            AGX3_FUNOP_LOG2, 9, 0, false,
                                            false, false, 128,
                                            &adj_rt_first.runtime,
                                            adj_rt_first.out,
                                            &adj_rt_first.len) &&
                     adj_rt_first.len == ref_d_len &&
                     memcmp(adj_rt_first.out, ref_d, ref_d_len) == 0 &&
                     runtime_eq(&adj_rt_first.runtime, &rt_half));

      struct {
         uint8_t len;
         uint8_t out[AGX3_FUNOP_MAX_LENGTH];
         struct agx3_funop_runtime runtime;
      } adj_rt_last;
      adj_rt_last.len = 0x5a;
      memset(adj_rt_last.out, 0xa5, sizeof(adj_rt_last.out));
      adj_rt_last.runtime = rt_half;
      expect_cond("adjacent len then out then runtime",
                  agx3_funop_encode_g17g(AGX3_FUNOP_LOG2, 9, 0, false, false,
                                         false, 128, &adj_rt_last.runtime,
                                         adj_rt_last.out, &adj_rt_last.len) &&
                     adj_rt_last.len == ref_c_len &&
                     memcmp(adj_rt_last.out, ref_c, ref_c_len) == 0 &&
                     runtime_eq(&adj_rt_last.runtime, &rt_half));
   }

   /* Overlapping out/len at every byte offset across all 4 entry points must
    * fail closed without mutating caller memory. */
   for (unsigned off = 0; off < AGX3_FUNOP_MAX_LENGTH; ++off) {
      uint8_t buf[AGX3_FUNOP_MAX_LENGTH];
      uint8_t sentinel[AGX3_FUNOP_MAX_LENGTH];
      for (unsigned i = 0; i < AGX3_FUNOP_MAX_LENGTH; ++i)
         sentinel[i] = (uint8_t)(0x30u + off + i);

      memcpy(buf, sentinel, sizeof(buf));
      expect_cond("overlap out/len agx3_funop_encode refused",
                  !agx3_funop_encode(AGX_ISA_ENCODING_AGX3B, AGX3_FUNOP_FLOOR,
                                     4, 6, false, false, false, 0, buf,
                                     &buf[off]) &&
                     memcmp(buf, sentinel, sizeof(buf)) == 0);

      memcpy(buf, sentinel, sizeof(buf));
      expect_cond("overlap out/len source_lifetime refused",
                  !agx3_funop_encode_source_lifetime(AGX_ISA_ENCODING_AGX3B,
                                                     AGX3_FUNOP_LOG2, 4, 6,
                                                     false, false, false, 0,
                                                     true, buf, &buf[off]) &&
                     memcmp(buf, sentinel, sizeof(buf)) == 0);

      memcpy(buf, sentinel, sizeof(buf));
      expect_cond("overlap out/len g17g refused",
                  !agx3_funop_encode_g17g(AGX3_FUNOP_LOG2, 9, 0, false, false,
                                          false, 128, &rt_half, buf,
                                          &buf[off]) &&
                     memcmp(buf, sentinel, sizeof(buf)) == 0);

      memcpy(buf, sentinel, sizeof(buf));
      expect_cond("overlap out/len runtime AGX3D refused",
                  !agx3_funop_encode_runtime(AGX_ISA_ENCODING_AGX3D,
                                             AGX3_FUNOP_LOG2, 9, 0, false,
                                             false, false, 128, &rt_half, buf,
                                             &buf[off]) &&
                     memcmp(buf, sentinel, sizeof(buf)) == 0);
   }

   /* Overlapping runtime/out and runtime/len must fail closed without mutating
    * runtime, out, or len (preventing pre-validation memset from wiping out
    * *runtime or turning conflicting lifetime flags into valid {0}). */
   {
      union {
         struct agx3_funop_runtime runtime;
         uint8_t out[AGX3_FUNOP_MAX_LENGTH];
         struct {
            uint8_t pad[AGX3_FUNOP_MAX_LENGTH - 1];
            struct agx3_funop_runtime runtime;
         } rt_tail;
         struct {
            uint8_t pad[sizeof(struct agx3_funop_runtime) - 1];
            uint8_t out[AGX3_FUNOP_MAX_LENGTH];
         } out_tail;
      } alias;
      uint8_t len = 0x77;

      /* Exact start overlap with valid half-width runtime. */
      memset(&alias, 0x55, sizeof(alias));
      alias.runtime = rt_half;
      expect_cond("overlap runtime/out start refused",
                  !agx3_funop_encode_g17g(AGX3_FUNOP_LOG2, 9, 0, false, false,
                                          false, 128, &alias.runtime,
                                          alias.out, &len) &&
                     len == 0x77 && runtime_eq(&alias.runtime, &rt_half));

      /* Exact start overlap with conflicting runtime (src_cache && src_discard):
       * unmodified code zeroed alias.out before checking runtime and returned true! */
      const struct agx3_funop_runtime bad_rt = {
         .src_cache = true,
         .src_discard = true,
      };
      memset(&alias, 0x55, sizeof(alias));
      alias.runtime = bad_rt;
      expect_cond("overlap bad runtime/out start refused",
                  !agx3_funop_encode_g17g(AGX3_FUNOP_LOG2, 0, 2, false, false,
                                          false, 0, &alias.runtime, alias.out,
                                          &len) &&
                     len == 0x77 && runtime_eq(&alias.runtime, &bad_rt));

      /* Tail overlap: runtime begins at last byte of out. */
      memset(&alias, 0x55, sizeof(alias));
      alias.rt_tail.runtime = rt_half;
      expect_cond("overlap runtime at tail of out refused",
                  !agx3_funop_encode_runtime(AGX_ISA_ENCODING_AGX3D,
                                             AGX3_FUNOP_LOG2, 9, 0, false,
                                             false, false, 128,
                                             &alias.rt_tail.runtime, alias.out,
                                             &len) &&
                     len == 0x77 &&
                     runtime_eq(&alias.rt_tail.runtime, &rt_half));

      /* Forward overlap: out begins at last byte of runtime. */
      memset(&alias, 0x55, sizeof(alias));
      alias.runtime = rt_half;
      expect_cond("overlap out at tail of runtime refused",
                  !agx3_funop_encode_g17g(AGX3_FUNOP_LOG2, 9, 0, false, false,
                                          false, 128, &alias.runtime,
                                          alias.out_tail.out, &len) &&
                     len == 0x77 && runtime_eq(&alias.runtime, &rt_half));

      /* Overlap between runtime and len. */
      union {
         struct agx3_funop_runtime runtime;
         uint8_t bytes[sizeof(struct agx3_funop_runtime)];
      } rt_len;
      uint8_t out[AGX3_FUNOP_MAX_LENGTH];
      uint8_t sentinel[AGX3_FUNOP_MAX_LENGTH];
      memset(sentinel, 0xc3, sizeof(sentinel));
      for (unsigned off = 0; off < sizeof(struct agx3_funop_runtime); ++off) {
         memset(&rt_len, 0, sizeof(rt_len));
         rt_len.runtime = rt_half;
         memcpy(out, sentinel, sizeof(out));
         expect_cond("overlap runtime/len refused",
                     !agx3_funop_encode_g17g(AGX3_FUNOP_LOG2, 9, 0, false,
                                             false, false, 128,
                                             &rt_len.runtime, out,
                                             &rt_len.bytes[off]) &&
                        memcmp(out, sentinel, sizeof(out)) == 0 &&
                        runtime_eq(&rt_len.runtime, &rt_half));
      }
   }

   /* NULL pointers and validation failures must not clobber caller outputs. */
   {
      uint8_t out[AGX3_FUNOP_MAX_LENGTH];
      uint8_t sentinel[AGX3_FUNOP_MAX_LENGTH];
      memset(sentinel, 0x9b, sizeof(sentinel));
      uint8_t len = 0x42;

      memcpy(out, sentinel, sizeof(out));
      expect_cond("NULL len preserves out",
                  !agx3_funop_encode(AGX_ISA_ENCODING_AGX3B, AGX3_FUNOP_FLOOR,
                                     0, 0, false, false, false, 0, out, NULL) &&
                     memcmp(out, sentinel, sizeof(out)) == 0);

      expect_cond("NULL out preserves len",
                  !agx3_funop_encode(AGX_ISA_ENCODING_AGX3B, AGX3_FUNOP_FLOOR,
                                     0, 0, false, false, false, 0, NULL,
                                     &len) &&
                     len == 0x42);

      memcpy(out, sentinel, sizeof(out));
      expect_cond("NULL runtime preserves out/len",
                  !agx3_funop_encode_g17g(AGX3_FUNOP_LOG2, 0, 0, false, false,
                                          false, 0, NULL, out, &len) &&
                     len == 0x42 && memcmp(out, sentinel, sizeof(out)) == 0);

      memcpy(out, sentinel, sizeof(out));
      expect_cond("invalid encoding preserves out/len",
                  !agx3_funop_encode(AGX_ISA_ENCODING_AGX2, AGX3_FUNOP_FLOOR,
                                     0, 0, false, false, false, 0, out, &len) &&
                     len == 0x42 && memcmp(out, sentinel, sizeof(out)) == 0);

      memcpy(out, sentinel, sizeof(out));
      expect_cond("negative op preserves out/len",
                  !agx3_funop_encode(AGX_ISA_ENCODING_AGX3B,
                                     (enum agx3_funop)-1, 0, 0, false, false,
                                     false, 0, out, &len) &&
                     len == 0x42 && memcmp(out, sentinel, sizeof(out)) == 0);
   }
}

struct vec {
   const char *name;
   enum agx3_funop op;
   uint16_t dest, src;
   bool abs, neg, sat;
   const char *hex;
};

int
main(void)
{
   uint8_t b[AGX3_FUNOP_MAX_LENGTH];
   uint8_t len;

   /* Apple applegpu_g17g half/mixed-width arithmetic witnesses. These retain
    * the actual native precision and independently qualify odd half registers
    * and both widths of the square-root-step input. */
   static const struct {
      enum agx3_funop op;
      uint16_t dest, src, wait;
      bool dest_half, src_half, live, abs;
      const char *hex;
   } typed_vectors[] = {
      {AGX3_FUNOP_LOG2,0,0,128,1,1,0,0,"2f0004082230a4022800"},
      {AGX3_FUNOP_LOG2,1,1,0,1,1,0,0,"270104092230a4022800"},
      {AGX3_FUNOP_LOG2,9,0,128,1,1,1,0,"2f8004092a30a4120800"},
      {AGX3_FUNOP_LOG2,7,2,0,1,1,1,0,"378204092a30a40a0800"},
      {AGX3_FUNOP_EXP2,0,0,128,1,1,0,0,"2f0004082230a5022800"},
      {AGX3_FUNOP_EXP2,1,1,0,1,1,0,0,"270104092230a5022800"},
      {AGX3_FUNOP_EXP2,9,0,128,1,1,1,0,"2f8004092a30a5120800"},
      {AGX3_FUNOP_EXP2,7,2,0,1,1,1,0,"378204092a30a50a0800"},
      {AGX3_FUNOP_RSQRT,0,0,128,1,1,0,0,"2f0004122220a3022800"},
      {AGX3_FUNOP_RSQRT,1,1,0,1,1,0,0,"270104132220a3022800"},
      {AGX3_FUNOP_RSQRT,9,0,128,1,1,1,0,"2f8004132a20a3120800"},
      {AGX3_FUNOP_RSQRT,7,2,0,1,1,1,0,"378204132a20a30a0800"},
      {AGX3_FUNOP_RSQRT,0,0,128,0,0,0,0,"2f0004182220a3023000"},
      {AGX3_FUNOP_RSQRT,12,4,0,0,0,1,0,"278004382a20a31a1000"},
      {AGX3_FUNOP_SQRT_STEP,14,0,128,0,1,1,0,"3f8004182a20a21a0800"},
      {AGX3_FUNOP_SQRT_STEP,10,2,0,0,1,1,0,"378204182a20a2120800"},
      {AGX3_FUNOP_SQRT_STEP,14,0,128,0,0,1,0,"3f8004182a20a21a1000"},
      {AGX3_FUNOP_SQRT_STEP,12,4,0,0,0,1,0,"278004382a20a21a1000"},
      {AGX3_FUNOP_SQRT_STEP,14,0,128,0,0,1,1,"3f8004182a20a21a1040"},
      {AGX3_FUNOP_SQRT_STEP,10,2,0,0,1,1,1,"378204182a20a2120840"},
      {AGX3_FUNOP_LOG2,0,4,128,0,1,0,0,"2f00041a2220a4022800"},
      {AGX3_FUNOP_LOG2,2,5,0,0,1,0,0,"3701041a2220a4022800"},
      {AGX3_FUNOP_LOG2,0,0,128,1,0,0,0,"2f0004082230a4023000"},
      {AGX3_FUNOP_LOG2,1,2,0,1,0,0,0,"270204092230a4023000"},
      {AGX3_FUNOP_EXP2,0,4,128,0,1,0,0,"2f00041a2220a5022800"},
      {AGX3_FUNOP_EXP2,2,5,0,0,1,0,0,"3701041a2220a5022800"},
      {AGX3_FUNOP_EXP2,0,0,128,1,0,0,0,"2f0004082230a5023000"},
      {AGX3_FUNOP_EXP2,1,2,0,1,0,0,0,"270204092230a5023000"},
   };
   for (unsigned i = 0; i < sizeof(typed_vectors) / sizeof(typed_vectors[0]); ++i) {
      const struct agx3_funop_runtime runtime = {
         .dest_cache = typed_vectors[i].live,
         .src_cache = typed_vectors[i].live,
         .src_discard = !typed_vectors[i].live,
         .dest_16 = typed_vectors[i].dest_half,
         .src_16 = typed_vectors[i].src_half,
      };
      const bool ok = agx3_funop_encode_g17g(
         typed_vectors[i].op, typed_vectors[i].dest, typed_vectors[i].src,
         typed_vectors[i].abs, false, false, typed_vectors[i].wait,
         &runtime, b, &len);
      expect("G17G typed arithmetic", ok, b, len, typed_vectors[i].hex);
   }

   /* Independent applegpu_g17g Metal 27.1.5194.15 witnesses: the live
    * probes multiply the funop result by its input; the dead probes only
    * store the result. Registers are in half units. The second instruction
    * has no outstanding load, so it must not inherit the template's wait. */
   static const struct {
      enum agx3_funop op;
      uint16_t dest, src, wait;
      bool live;
      const char *hex;
   } runtime_vectors[] = {
      {AGX3_FUNOP_LOG2, 14, 0, 128, true, "3f80040a2a20a41a1000"},
      {AGX3_FUNOP_LOG2, 12, 4,   0, true, "2780041a2a20a41a1000"},
      {AGX3_FUNOP_LOG2,  0, 0, 128, false,"2f00040a2220a4023000"},
      {AGX3_FUNOP_LOG2,  2, 2,   0, false,"3702040a2220a4023000"},
      {AGX3_FUNOP_EXP2, 14, 0, 128, true, "3f80040a2a20a51a1000"},
      {AGX3_FUNOP_EXP2, 12, 4,   0, true, "2780041a2a20a51a1000"},
      {AGX3_FUNOP_EXP2,  0, 0, 128, false,"2f00040a2220a5023000"},
      {AGX3_FUNOP_EXP2,  2, 2,   0, false,"3702040a2220a5023000"},
      {AGX3_FUNOP_FLOOR,14,0,128, true, "3f8004182a20a01a5000"},
      {AGX3_FUNOP_FLOOR,12,4,  0, true, "278004382a20a01a5000"},
      {AGX3_FUNOP_CEIL, 14,0,128, true, "3f8004182a20a01a9000"},
      {AGX3_FUNOP_CEIL, 12,4,  0, true, "278004382a20a01a9000"},
      {AGX3_FUNOP_TRUNC,14,0,128, true, "3f8004182a20a01ad000"},
      {AGX3_FUNOP_TRUNC,12,4,  0, true, "278004382a20a01ad000"},
      {AGX3_FUNOP_RINT, 14,0,128, true, "3f8004182a20a01a1000"},
      {AGX3_FUNOP_RINT, 12,4,  0, true, "278004382a20a01a1000"},
   };
   for (unsigned i = 0; i < sizeof(runtime_vectors) / sizeof(runtime_vectors[0]); ++i) {
      const struct agx3_funop_runtime runtime = {
         .dest_cache = runtime_vectors[i].live,
         .src_cache = runtime_vectors[i].live,
         .src_discard = !runtime_vectors[i].live,
      };
      const bool ok = agx3_funop_encode_g17g(
         runtime_vectors[i].op, runtime_vectors[i].dest, runtime_vectors[i].src,
         false, false, false, runtime_vectors[i].wait, &runtime, b, &len);
      expect("G17G runtime lifetime", ok, b, len, runtime_vectors[i].hex);
   }

   const struct agx3_funop_runtime invalid_runtime = {
      .src_cache = true, .src_discard = true,
   };
   expect_refused("conflicting source lifetime", agx3_funop_encode_g17g(
      AGX3_FUNOP_LOG2, 0, 2, false, false, false, 0, &invalid_runtime, b, &len));

   /* AGX3b, corpus/g16g fu_* kernels and corpus_frag/g16g dfd_func1. */
   static const struct vec vb[] = {
      {"fu_floor", AGX3_FUNOP_FLOOR, 0, 0, false, false, false,
       "2f0056000200b0400200"},
      {"fu_floor_abs", AGX3_FUNOP_FLOOR, 0, 0, true, false, false,
       "2f0056000200b0c00200"},
      {"fu_floor_neg", AGX3_FUNOP_FLOOR, 0, 0, false, true, false,
       "2f0056000200b0400300"},
      {"fu_ceil", AGX3_FUNOP_CEIL, 0, 0, false, false, false,
       "2f0056000200b0400400"},
      {"fu_trunc", AGX3_FUNOP_TRUNC, 0, 0, false, false, false,
       "2f0056000200b0400600"},
      {"fu_rint", AGX3_FUNOP_RINT, 0, 0, false, false, false,
       "2f0056000200b0400000"},
      {"fu_log2", AGX3_FUNOP_LOG2, 0, 0, false, false, false,
       "2f0256000200b0400000"},
      {"fu_exp2", AGX3_FUNOP_EXP2, 0, 0, false, false, false,
       "af0256000200b0400000"},
      {"fu_sin sinc", AGX3_FUNOP_SINC, 4, 6, false, false, false,
       "2f035404030c92400000"},
      {"dfd_func1 dfdx r1<-r2", AGX3_FUNOP_DFDX, 2, 4, false, false, false,
       "37055402030892400000"},
      {"dfd_func1 dfdx r5<-r0", AGX3_FUNOP_DFDX, 10, 0, false, false, false,
       "3705540a030092400000"},
      {"dfd_func1 dfdy r2<-r2", AGX3_FUNOP_DFDY, 4, 4, false, false, false,
       "37075404030890400000"},
   };

   for (unsigned i = 0; i < sizeof(vb) / sizeof(vb[0]); ++i) {
      const bool ok =
         agx3_funop_encode(AGX_ISA_ENCODING_AGX3B, vb[i].op, vb[i].dest,
                           vb[i].src, vb[i].abs, vb[i].neg, vb[i].sat, 0, b,
                           &len);
      expect(vb[i].name, ok && len == 10, b, len, vb[i].hex);
   }

   /* AGX3c, corpus/g17s fu_* kernels and corpus_frag/g17s dfd_func1. */
   static const struct vec vc[] = {
      {"fu_floor", AGX3_FUNOP_FLOOR, 0, 0, false, false, false,
       "2f0004182220a0027000"},
      {"fu_floor_abs", AGX3_FUNOP_FLOOR, 0, 0, true, false, false,
       "2f0004182220a0027040"},
      {"fu_floor_neg", AGX3_FUNOP_FLOOR, 0, 0, false, true, false,
       "2f0004182228a0027000"},
      {"fu_floor_sat", AGX3_FUNOP_FLOOR, 0, 0, false, false, true,
       "2f0004182220a0027010"},
      {"fu_ceil", AGX3_FUNOP_CEIL, 0, 0, false, false, false,
       "2f0004182220a002b000"},
      {"fu_trunc", AGX3_FUNOP_TRUNC, 0, 0, false, false, false,
       "2f0004182220a002f000"},
      {"fu_rint", AGX3_FUNOP_RINT, 0, 0, false, false, false,
       "2f0004182220a0023000"},
      {"fu_log2", AGX3_FUNOP_LOG2, 0, 0, false, false, false,
       "2f00040a2220a4023000"},
      {"fu_exp2", AGX3_FUNOP_EXP2, 0, 0, false, false, false,
       "2f00040a2220a5023000"},
      {"fu_sin sinc", AGX3_FUNOP_SINC, 4, 6, false, false, false,
       "278204382a20a60a1000"},
      {"dfd_func1 dfdx r1<-r2", AGX3_FUNOP_DFDX, 2, 4, false, false, false,
       "3780001a2b20aa021000"},
      {"dfd_func1 dfdx r5<-r0", AGX3_FUNOP_DFDX, 10, 0, false, false, false,
       "3780000a2b20aa121000"},
      {"dfd_func1 dfdy r2<-r2", AGX3_FUNOP_DFDY, 4, 4, false, false, false,
       "2700001a2b20ae0a1000"},
   };

   for (unsigned i = 0; i < sizeof(vc) / sizeof(vc[0]); ++i) {
      const bool ok =
         agx3_funop_encode(AGX_ISA_ENCODING_AGX3C, vc[i].op, vc[i].dest,
                           vc[i].src, vc[i].abs, vc[i].neg, vc[i].sat, 0, b,
                           &len);
      expect(vc[i].name, ok && len == 10, b, len, vc[i].hex);
   }

   /* Depositing a wait bit must change the bytes but never the length, on
    * every op whose wait fields are grade A in the wait-field map. */
   static const enum agx3_funop waitable[] = {
      AGX3_FUNOP_FLOOR, AGX3_FUNOP_CEIL,  AGX3_FUNOP_TRUNC,
      AGX3_FUNOP_RINT,  AGX3_FUNOP_LOG2, AGX3_FUNOP_EXP2,
   };
   static const enum agx_isa_encoding encs[] = {AGX_ISA_ENCODING_AGX3B,
                                                AGX_ISA_ENCODING_AGX3C};
   for (unsigned e = 0; e < 2; ++e) {
      const unsigned nslots = e == 0 ? 6 : 8;
      for (unsigned i = 0; i < sizeof(waitable) / sizeof(waitable[0]); ++i) {
         uint8_t plain[AGX3_FUNOP_MAX_LENGTH], waited[AGX3_FUNOP_MAX_LENGTH];
         uint8_t plain_len, waited_len;
         checks++;
         if (!agx3_funop_encode(encs[e], waitable[i], 8, 6, false, false,
                                false, 0, plain, &plain_len) ||
             !agx3_funop_encode(encs[e], waitable[i], 8, 6, false, false,
                                false, 1u << 2, waited, &waited_len) ||
             plain_len != waited_len ||
             memcmp(plain, waited, plain_len) == 0) {
            fprintf(stderr, "wait deposit failed: enc %u op %u\n", e,
                    waitable[i]);
            failures++;
         }
         /* A wait bit past the encoding's slot count is refused. */
         expect_refused("wait past slot count",
                        agx3_funop_encode(encs[e], waitable[i], 8, 6, false,
                                          false, false, 1u << nslots, b,
                                          &len));
      }
   }

   /* Fail-closed domain edges. */
   struct agx3_funop_runtime typed = {.dest_16 = true, .src_16 = true};
   expect_refused("half rounding has no native witness",
                  agx3_funop_encode_g17g(AGX3_FUNOP_FLOOR, 0, 0, false,
                    false, false, 0, &typed, b, &len));
   expect_refused("sqrt step requires float result",
                  agx3_funop_encode_g17g(AGX3_FUNOP_SQRT_STEP, 0, 0, false,
                    false, false, 0, &typed, b, &len));
   typed.dest_16 = false;
   expect_refused("mixed-width rsqrt is not qualified",
                  agx3_funop_encode_g17g(AGX3_FUNOP_RSQRT, 0, 0, false,
                    false, false, 0, &typed, b, &len));
   expect_refused("odd float result beside half source",
                  agx3_funop_encode_g17g(AGX3_FUNOP_LOG2, 1, 3, false,
                    false, false, 0, &typed, b, &len));
   expect_refused("sqrt step negation is not qualified",
                  agx3_funop_encode_g17g(AGX3_FUNOP_SQRT_STEP, 0, 3, false,
                    true, false, 0, &typed, b, &len));
   typed.src_16 = false;
   typed.dest_16 = true;
   expect_refused("odd float source beside half result",
                  agx3_funop_encode_g17g(AGX3_FUNOP_LOG2, 1, 3, false,
                    false, false, 0, &typed, b, &len));
   expect_refused("b saturate (Apple lowers via f32add)",
                  agx3_funop_encode(AGX_ISA_ENCODING_AGX3B, AGX3_FUNOP_FLOOR,
                                    0, 0, false, false, true, 0, b, &len));
   expect_refused("sinc with wait (grade B wait fields)",
                  agx3_funop_encode(AGX_ISA_ENCODING_AGX3B, AGX3_FUNOP_SINC,
                                    0, 0, false, false, false, 1, b, &len));
   expect_refused("dfdx with wait (absent from wait map)",
                  agx3_funop_encode(AGX_ISA_ENCODING_AGX3C, AGX3_FUNOP_DFDX,
                                    0, 0, false, false, false, 1, b, &len));
   expect_refused("odd dest register",
                  agx3_funop_encode(AGX_ISA_ENCODING_AGX3B, AGX3_FUNOP_FLOOR,
                                    1, 0, false, false, false, 0, b, &len));
   expect_refused("odd src register",
                  agx3_funop_encode(AGX_ISA_ENCODING_AGX3B, AGX3_FUNOP_FLOOR,
                                    0, 3, false, false, false, 0, b, &len));
   expect_refused("register out of range",
                  agx3_funop_encode(AGX_ISA_ENCODING_AGX3B, AGX3_FUNOP_FLOOR,
                                    128, 0, false, false, false, 0, b, &len));

   /* The runtime path (G17G, G18G) takes every half register. Decode each
    * word with the G18G table and check the registers it names, so a field
    * bit the AGX3D encoding places differently from AGX3C fails here. */
   static const struct {
      enum agx3_funop op;
      enum agx3_mnemonic mnemonic;
      bool half;
   } high_ops[] = {
      {AGX3_FUNOP_FLOOR, AGX3_MN_f32rint, false},
      {AGX3_FUNOP_CEIL, AGX3_MN_f32rint, false},
      {AGX3_FUNOP_TRUNC, AGX3_MN_f32rint, false},
      {AGX3_FUNOP_LOG2, AGX3_MN_f32log2, false},
      {AGX3_FUNOP_EXP2, AGX3_MN_f32exp2, false},
      {AGX3_FUNOP_LOG2, AGX3_MN_f32log2, true},
      {AGX3_FUNOP_EXP2, AGX3_MN_f32exp2, true},
      {AGX3_FUNOP_RSQRT, AGX3_MN_f32rsqrt, false},
      {AGX3_FUNOP_RSQRT, AGX3_MN_f32rsqrt, true},
      {AGX3_FUNOP_SQRT_STEP, AGX3_MN_f32sqrtstep, false},
   };
   for (unsigned i = 0; i < sizeof(high_ops) / sizeof(high_ops[0]); ++i) {
      const unsigned step = high_ops[i].half ? 1 : 2;
      for (unsigned reg = 0; reg < 256; reg += step) {
         const uint16_t dest = reg, src = (reg + 130 * step) % 256;
         const struct agx3_funop_runtime runtime = {
            .src_cache = reg & 4,
            .dest_16 = high_ops[i].half,
            .src_16 = high_ops[i].half,
         };
         checks++;
         uint64_t fields[AGX3_MAX_FIELDS];
         if (!agx3_funop_encode_g17g(high_ops[i].op, dest, src, false, false,
                                     false, reg & 1 ? 0x80 : 0, &runtime, b,
                                     &len) ||
             agx3_decode(&agx3d_table, b, len, high_ops[i].mnemonic,
                         fields) < 0 ||
             fields[2] != dest || fields[18] != src) {
            fprintf(stderr, "%s dest %u src %u: not encoded for G18G\n",
                    agx3_mnemonic_name(high_ops[i].mnemonic), dest, src);
            failures++;
         }
      }
   }
   expect_refused("runtime register out of range",
                  agx3_funop_encode_g17g(AGX3_FUNOP_FLOOR, 256, 0, false,
                    false, false, 0, &(struct agx3_funop_runtime){0}, b,
                    &len));
   expect_refused("runtime 32-bit register pair past h255",
                  agx3_funop_encode_g17g(AGX3_FUNOP_FLOOR, 255, 0, false,
                    false, false, 0, &(struct agx3_funop_runtime){0}, b,
                    &len));

   check_carries_wait_contract();
   check_aliasing_and_failure_preservation();

   if (failures) {
      fprintf(stderr, "agx3_funop_core: %u/%u checks failed\n", failures,
              checks);
      return 1;
   }

   printf("agx3_funop_core: %u checks passed\n", checks);
   return 0;
}
