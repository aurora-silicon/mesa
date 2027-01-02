/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * A shader object keeps some NIR serialized in blobs of its own (sample
 * variant and twin sources, monolithic and local-read programs, the vertex
 * preamble) and deserializes it on first use. Those blobs come from shader
 * binaries and caches, so a blob that is cut short, carries extra bytes,
 * holds a shader of another stage, or has a broken object table must be
 * refused, not built from.
 */
#undef NDEBUG
#include "hk_shader.h"

#include "aurora/compiler/agx_compile.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_serialize.h"
#include "util/blob.h"
#include "util/u_atomic.h"
#include "c11/threads.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void
serialize(mesa_shader_stage stage, bool entrypoint, struct blob *blob)
{
   nir_builder b =
      nir_builder_init_simple_shader(stage, &agx_nir_options, "nested");
   nir_iadd_imm(&b, nir_imm_int(&b, 1), 2);
   if (!entrypoint)
      b.impl->function->is_entrypoint = false;

   blob_init(blob);
   nir_serialize(blob, b.shader, false);
   assert(!blob->out_of_memory);
   ralloc_free(b.shader);
}

static bool
accepts(const void *data, size_t size, mesa_shader_stage stage)
{
   void *mem = ralloc_context(NULL);
   nir_shader *nir = hk_deserialize_nested_nir(mem, data, size, stage);
   const bool ok = nir != NULL;
   if (nir)
      assert(nir->info.stage == stage && nir_shader_get_entrypoint(nir));
   ralloc_free(mem);
   return ok;
}

static void
check_live(uint64_t blobs, uint64_t bytes, uint64_t logical)
{
   const struct hk_nir_blob_stats s = hk_nir_blob_get_stats();
   assert(s.live_blobs == blobs);
   assert(s.allocated_bytes == bytes);
   assert(s.referenced_bytes == logical);
   assert(s.peak_bytes >= bytes);
   assert(s.compressed_bytes <= bytes);
   assert(s.compressed_referenced_bytes <= logical);
   assert(s.peak_compressed_bytes >= s.compressed_bytes);
}

static void
test_slot_accounting(void)
{
   uint8_t input[257] = {7};
   const void *slots[11];
   for (unsigned i = 0; i < ARRAY_SIZE(slots); ++i) {
      slots[i] = hk_nir_blob_intern(input, sizeof(input));
      assert(slots[i] && slots[i] == slots[0]);
      check_live(1, sizeof(input), (i + 1) * sizeof(input));
   }

   /* Equal sizes and prefixes do not imply equal NIR. */
   input[256]++;
   const void *other = hk_nir_blob_intern(input, sizeof(input));
   assert(other && other != slots[0]);
   assert(((const uint8_t *)slots[0])[256] == 0);
   check_live(2, 2 * sizeof(input), 12 * sizeof(input));
   assert(hk_nir_blob_get_stats().peak_bytes == 2 * sizeof(input));
   hk_nir_blob_unref(other);
   for (unsigned i = 0; i < ARRAY_SIZE(slots); ++i)
      hk_nir_blob_unref(slots[i]);
   check_live(0, 0, 0);
   assert(hk_nir_blob_get_stats().peak_bytes == 2 * sizeof(input));
}

static void
test_partial_transfer(void)
{
   const uint8_t bytes[64] = {42};
   for (unsigned cut = 0; cut <= 11; ++cut) {
      const void *pending[11], *installed[11] = {0};
      const void *source = hk_nir_blob_intern(bytes, sizeof(bytes));
      assert(source);
      for (unsigned i = 0; i < ARRAY_SIZE(pending); ++i)
         pending[i] = hk_nir_blob_ref(source);
      for (unsigned i = 0; i < cut; ++i) {
         installed[i] = pending[i];
         pending[i] = NULL;
      }
      assert(!hk_nir_blob_intern(bytes, SIZE_MAX));
      for (unsigned i = 0; i < ARRAY_SIZE(pending); ++i) {
         hk_nir_blob_unref(installed[i]);
         hk_nir_blob_unref(pending[i]);
      }
      check_live(1, sizeof(bytes), sizeof(bytes));
      assert(!memcmp(source, bytes, sizeof(bytes)));
      hk_nir_blob_unref(source);
      check_live(0, 0, 0);
   }
}

static void
test_packed_roundtrip(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "shared-snapshot");
   nir_def *v = nir_imm_int(&b, 1);
   for (unsigned i = 0; i < 64; ++i)
      v = nir_iadd_imm(&b, v, i + 1);

   void *wire = NULL;
   size_t size = 0;
   assert(hk_serialize_nested_nir(b.shader, &wire, &size));
   ralloc_free(b.shader);
   const void *a = hk_nir_blob_intern(wire, size);
   assert(a && a != wire && !memcmp(a, wire, size));
   free(wire);
   const void *copy = hk_nir_blob_ref(a);
   uint32_t magic;
   assert(size >= sizeof(magic));
   memcpy(&magic, copy, sizeof(magic));
   const struct hk_nir_blob_stats stats = hk_nir_blob_get_stats();
   assert(stats.compressed_bytes == (magic == 0x5A4E4952u ? size : 0));
   assert(stats.compressed_referenced_bytes == 2 * stats.compressed_bytes);
   hk_nir_blob_unref(a);
   assert(accepts(copy, size, MESA_SHADER_FRAGMENT));
   assert(!accepts(copy, size, MESA_SHADER_COMPUTE));
   check_live(1, size, size);
   hk_nir_blob_unref(copy);
   check_live(0, 0, 0);
}

struct stress {
   const void *pinned;
   uint32_t ready;
   uint32_t start;
};

static int
stress_worker(void *arg)
{
   struct stress *s = arg;
   uint8_t bytes[128] = {3};
   p_atomic_inc(&s->ready);
   while (!p_atomic_read(&s->start))
      thrd_yield();

   for (unsigned i = 0; i < 10000; ++i) {
      const void *a = hk_nir_blob_ref(s->pinned);
      assert(a == s->pinned);
      hk_nir_blob_unref(a);

      /* No permanent owner here. Race final release against weak lookup. */
      const void *b = hk_nir_blob_intern(bytes, sizeof(bytes));
      const void *c = hk_nir_blob_intern(bytes, sizeof(bytes));
      assert(b && b == c);
      hk_nir_blob_unref(b);
      assert(!memcmp(c, bytes, sizeof(bytes)));
      hk_nir_blob_unref(c);
   }
   return 0;
}

static void
test_concurrent_refs(void)
{
   const uint8_t bytes[128] = {2};
   struct stress s = {.pinned = hk_nir_blob_intern(bytes, sizeof(bytes))};
   assert(s.pinned);
   thrd_t workers[8];
   for (unsigned i = 0; i < ARRAY_SIZE(workers); ++i)
      assert(thrd_create(&workers[i], stress_worker, &s) == thrd_success);
   while (p_atomic_read(&s.ready) != ARRAY_SIZE(workers))
      thrd_yield();
   p_atomic_set(&s.start, 1);
   for (unsigned i = 0; i < ARRAY_SIZE(workers); ++i) {
      int result;
      assert(thrd_join(workers[i], &result) == thrd_success && result == 0);
   }
   check_live(1, sizeof(bytes), sizeof(bytes));
   hk_nir_blob_unref(s.pinned);
   check_live(0, 0, 0);
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();
   test_slot_accounting();
   test_partial_transfer();
   test_packed_roundtrip();
   test_concurrent_refs();

   struct blob blob;
   serialize(MESA_SHADER_FRAGMENT, true, &blob);
   assert(accepts(blob.data, blob.size, MESA_SHADER_FRAGMENT));

   /* A shader of another stage than the one it is built as. */
   assert(!accepts(blob.data, blob.size, MESA_SHADER_COMPUTE));
   assert(!accepts(blob.data, blob.size, MESA_SHADER_VERTEX));

   /* Cut short anywhere. */
   for (size_t size = 0; size < blob.size; ++size)
      assert(!accepts(blob.data, size, MESA_SHADER_FRAGMENT));

   /* Extra bytes after the shader. */
   struct blob longer;
   blob_init(&longer);
   blob_write_bytes(&longer, blob.data, blob.size);
   blob_write_uint32(&longer, 0);
   assert(!longer.out_of_memory);
   assert(!accepts(longer.data, longer.size, MESA_SHADER_FRAGMENT));
   blob_finish(&longer);

   /* An object table too small for the objects the blob holds. The blob
    * starts with its size. */
   uint32_t count;
   memcpy(&count, blob.data, sizeof(count));
   assert(count > 1);
   const uint32_t bad_counts[] = { 0, count - 1, UINT32_MAX };
   for (unsigned i = 0; i < ARRAY_SIZE(bad_counts); ++i) {
      memcpy(blob.data, &bad_counts[i], sizeof(count));
      assert(!accepts(blob.data, blob.size, MESA_SHADER_FRAGMENT));
   }
   memcpy(blob.data, &count, sizeof(count));
   assert(accepts(blob.data, blob.size, MESA_SHADER_FRAGMENT));
   blob_finish(&blob);

   /* A shader with no entrypoint. */
   serialize(MESA_SHADER_FRAGMENT, false, &blob);
   assert(!accepts(blob.data, blob.size, MESA_SHADER_FRAGMENT));
   blob_finish(&blob);

   /* Compressed round-trip, stage check, truncation and bit-flip refusal. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "nested-compressed");
      nir_def *v = nir_imm_int(&b, 1);
      for (unsigned i = 0; i < 64; ++i)
         v = nir_iadd(&b, v, nir_imm_int(&b, i + 1));

      void *packed = NULL;
      size_t packed_size = 0;
      assert(hk_serialize_nested_nir(b.shader, &packed, &packed_size));
      ralloc_free(b.shader);

      assert(accepts(packed, packed_size, MESA_SHADER_FRAGMENT));
      assert(!accepts(packed, packed_size, MESA_SHADER_COMPUTE));
      for (size_t cut = 0; cut < packed_size; ++cut)
         assert(!accepts(packed, cut, MESA_SHADER_FRAGMENT));

      uint8_t *bytes = packed;
      bytes[packed_size - 1] ^= 0xff;
      assert(!accepts(packed, packed_size, MESA_SHADER_FRAGMENT));
      bytes[packed_size - 1] ^= 0xff;
      assert(accepts(packed, packed_size, MESA_SHADER_FRAGMENT));
      free(packed);
   }

   glsl_type_singleton_decref();
   printf("hk_nested_nir: ok\n");
   return 0;
}
