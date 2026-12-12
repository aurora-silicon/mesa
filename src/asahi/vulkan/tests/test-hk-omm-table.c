/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Run the production OMM table kernels one invocation at a time on the
 * host. This covers the layout and the use of live directory entries.
 */
#include "compiler/libcl/libcl.h"
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#undef NDEBUG
#include <assert.h>

static struct {
   uint32_t x;
} cl_global_id;

#define KERNEL(x) static inline void
#define global
#define atomic_or(p, mask) (*(p) |= (mask))
#define atomic_inc(p) ((*(p))++)
#define min(a, b) ((a) < (b) ? (a) : (b))
#include "asahi/libagx/micromap.cl"
#undef min
#undef atomic_inc
#undef atomic_or
#undef global
#undef KERNEL

static void
test_micromap_image(void)
{
   /* A level-1 four-state triangle consumes one byte. End the input
    * immediately after its unaligned payload to catch full-word reads.
    */
   enum { data_word = (LIBAGX_MICROMAP_RECORDS + 16) / 4 };
   uint32_t image[data_word + 4] = {0};
   uint32_t scratch[LIBAGX_MICROMAP_BUCKETS + 1] = {0};
   struct libagx_micromap_bucket buckets[LIBAGX_MICROMAP_BUCKETS] = {0};
   const unsigned b = libagx_micromap_bucket_index(2, 1);
   buckets[b] = (struct libagx_micromap_bucket){
      .data_word = data_word, .slot_words = 1, .count = 1,
   };
   uint32_t triangle[] = {1, (2u << 16) | 1};
   uint8_t data[] = {0xff, 0xe4};
   scratch[b] = 1;
   for (cl_global_id.x = 0; cl_global_id.x < 32; ++cl_global_id.x)
      libagx_micromap_clear(scratch);
   for (cl_global_id.x = 0; cl_global_id.x < 32; ++cl_global_id.x)
      libagx_micromap_assign(image, (uint8_t *)triangle, sizeof(triangle),
                              scratch, buckets, 1, sizeof(image), data_word * 4);
   assert(image[LIBAGX_MICROMAP_RECORDS / 4] == data_word);
   assert(image[LIBAGX_MICROMAP_RECORDS / 4 + 1] == triangle[1]);
   for (cl_global_id.x = 0; cl_global_id.x < 32; ++cl_global_id.x)
      libagx_micromap_copy_data(image, (uint8_t *)triangle, sizeof(triangle),
                                 data, scratch, b, 0, 0, data_word, 1, 1, 1);
   assert(image[data_word] == 0xe4);

   uint32_t prefix[LIBAGX_MICROMAP_SERIAL_HEADER_BYTES / 4] = {1, 2, 3};
   uint32_t serialized[(sizeof(prefix) + sizeof(image)) / 4] = {0};
   uint64_t report;
   libagx_micromap_property(image, &report, 1);
   assert(report == sizeof(serialized));
   for (cl_global_id.x = 0; cl_global_id.x < 32; ++cl_global_id.x)
      libagx_micromap_copy(serialized + sizeof(prefix) / 4, image,
                            sizeof(image), serialized, prefix);
   assert(!memcmp(serialized, prefix, sizeof(prefix)));
   assert(!memcmp(serialized + sizeof(prefix) / 4, image, sizeof(image)));
}

static void
test_copy_and_size(void)
{
   uint32_t directory[12] = {0};
   uint32_t source[96] = {0}, dest[96];
   struct libagx_gen1_as_metadata src = {
      .resource_id = 1, .native_base = (uintptr_t)source, .storage_bytes = 200,
   };
   struct libagx_gen1_as_metadata dst = {
      .resource_id = 2, .native_base = (uintptr_t)dest, .storage_bytes = 200,
   };
   uint32_t *table = &source[64];
   uint32_t *from = omm_entry(directory, 1);
   uint32_t *to = omm_entry(directory, 2);
   uint16_t indices[] = {3, 0xfffe};
   struct libagx_omm_geometry_desc geometry[2] = {
      {.flags = LIBAGX_OMM_GEOMETRY_LINKED, .count = 2, .base_triangle = 9,
       .indices = (uintptr_t)indices, .index_type = LIBAGX_OMM_INDEX_U16,
       .stride = sizeof(indices[0])},
      {.flags = LIBAGX_OMM_GEOMETRY_LINKED, .count = 1, .base_triangle = 5},
   };
   uint64_t report = src.storage_bytes;
   libagx_omm_size_adjust(&report, directory, (uint64_t *)&src, 0);
   assert(report == 200);

   /* Publish the table after the first query. Its 60 bytes include a
    * partial last copy and its offset leaves a gap in the native image.
    */
   libagx_omm_table_init(table, (uintptr_t)table, geometry, 2, 3, NULL, 0, from);
   for (cl_global_id.x = 0; cl_global_id.x < 32; ++cl_global_id.x)
      libagx_omm_table_resolve(table, geometry, 3);
   assert(table[12] == 12 && table[13] == 0xfffffffeu && table[14] == 5);

   for (uint32_t compact = 0; compact < 2; ++compact) {
      const unsigned offset = compact ? 208 : 256;
      report = src.storage_bytes;
      libagx_omm_size_adjust(&report, directory, (uint64_t *)&src, compact);
      assert(report == offset + 60);
      memset(dest, 0xa5, sizeof(dest));
      for (cl_global_id.x = 0; cl_global_id.x < 32; ++cl_global_id.x)
         libagx_omm_table_copy(directory, (uint64_t *)&src, (uint64_t *)&dst,
                               report, compact);
      assert(omm_table_va(to) == dst.native_base + offset);
      assert(to[2] == 2 && to[3] == 3);
      assert(!memcmp(&dest[offset / 4], table, 60));
      assert(dest[offset / 4 - 1] == 0xa5a5a5a5u);
      assert(dest[report / 4] == 0xa5a5a5a5u);
   }

   /* A build without linkage supersedes the previous one. */
   libagx_omm_directory_write(from, 0, 0, 0);
   report = src.storage_bytes;
   libagx_omm_size_adjust(&report, directory, (uint64_t *)&src, 1);
   assert(report == 200);
   cl_global_id.x = 0;
   libagx_omm_table_copy(directory, (uint64_t *)&src, (uint64_t *)&dst,
                         report, 0);
   assert(!omm_table_va(to) && !to[2] && !to[3]);
}

static void
test_instance_scan(void)
{
   uint32_t directory[12] = {0};
   uint32_t *entry = omm_entry(directory, 2);
   uint64_t empty[LIBAGX_GEN1_AS_EMPTY_BYTES / 8] = {0};

   /* An empty TLAS has no instance array even with a nonzero bound. */
   empty[LIBAGX_GEN1_AS_POINTER_WORD] = sizeof(empty);
   for (cl_global_id.x = 0; cl_global_id.x < 32; ++cl_global_id.x)
      libagx_omm_tlas_scan(entry, (uint8_t *)empty, directory, NULL, 3);
   assert(!entry[2]);

   /* Only the last slot is active. Counting full records instead of slots
    * would miss it on copy. A replay with micromaps disabled must clear it.
    */
   enum {
      slots = 128,
      record_offset = 192,
      pointer_offset = record_offset + 128 + slots * 64,
   };
   uint64_t image[(pointer_offset + slots * 16 + 184) / 8] = {0};
   image[LIBAGX_GEN1_AS_SIZE_WORD] = sizeof(image);
   image[LIBAGX_GEN1_AS_POINTER_WORD] = pointer_offset;
   uint64_t *pointers = image + image[LIBAGX_GEN1_AS_POINTER_WORD] / 8;
   pointers[2 * (slots - 1)] = record_offset + 4;
   pointers[2 * (slots - 1) + 1] = 1;
   struct libagx_gen1_as_metadata live = {.geometry_type = 2, .leaf_bound = slots};
   libagx_omm_directory_write(omm_entry(directory, 1), 512, 1, 1);
   for (unsigned disabled = 0; disabled < 2; ++disabled) {
      uint32_t record[3] = {0, 1, disabled ? LIBAGX_OMM_INSTANCE_DISABLE : 0};
      memcpy((uint8_t *)image + record_offset, record, sizeof(record));
      for (unsigned copy = 0; copy < 2; ++copy) {
         libagx_omm_directory_write(entry, 0, 0, 0);
         const unsigned threads =
            copy ? libagx_omm_tlas_scan_threads(sizeof(image)) : slots;
         for (cl_global_id.x = 0; cl_global_id.x < threads; ++cl_global_id.x)
            libagx_omm_tlas_scan(entry, (uint8_t *)image, directory,
                                 copy ? (uint64_t *)&live : NULL, copy ? 0 : slots);
         assert(entry[2] == (disabled ? 0 : LIBAGX_OMM_TLAS_LINKED));
      }
   }
}

int
main(void)
{
   test_micromap_image();
   test_copy_and_size();
   test_instance_scan();
   puts("G17P micromap tables: ok");
   return 0;
}
