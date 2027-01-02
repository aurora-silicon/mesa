/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include "compiler/libcl/libcl.h"
#include "gen1_as.h"
#include "omm.h"

static inline bool
gen1_is_omm_image(global const uint64_t *image)
{
   return *(global const uint32_t *)image == LIBAGX_OMM_MAGIC;
}

static inline bool
gen1_serial_is_omm_block(uint64_t word6)
{
   return (word6 >> 32) == 0xffffffffu;
}

static inline uint64_t
gen1_serial_meta_offset(uint64_t word6, uint64_t word8)
{
   if (gen1_serial_is_omm_block(word6))
      return LIBAGX_GEN1_AS_SERIAL_HEADER_BYTES + 16u + 8u * word8;
   return LIBAGX_GEN1_AS_SERIAL_HEADER_BYTES + 8u * word6;
}

static inline uint64_t
gen1_serial_image_offset_any(uint64_t word6, uint64_t word8)
{
   if (gen1_serial_is_omm_block(word6))
      return LIBAGX_GEN1_AS_SERIAL_HEADER_BYTES + 16u + 8u * word8 +
             LIBAGX_GEN1_AS_METADATA_STRIDE;
   return libagx_gen1_as_serial_image_offset(word6);
}

static inline bool
gen1_uuid_matches_omm(global const uint64_t *serialized,
                      global const uint64_t *uuid)
{
   if (serialized[0] != uuid[0] || serialized[1] != uuid[1])
      return false;
   if (serialized[2] == uuid[2] && serialized[3] == uuid[3])
      return true;
   const uint8_t omm_fmt[16] = LIBAGX_OMM_SERIAL_FORMAT_UUID_BYTES;
   global const uint8_t *s_fmt = (global const uint8_t *)(serialized + 2);
   for (uint32_t i = 0u; i < 16u; ++i)
      if (s_fmt[i] != omm_fmt[i])
         return false;
   return true;
}

static inline uint64_t
gen1_blas_omm_table(global const uint64_t *image, uint64_t image_bytes,
                    uint64_t *offset_out)
{
   *offset_out = 0;
   if (image_bytes < LIBAGX_GEN1_AS_EMPTY_BYTES)
      return 0;
   uint64_t off = image[LIBAGX_GEN1_AS_BLAS_OMM_WORD];
   if (off < LIBAGX_GEN1_AS_EMPTY_BYTES || (off & 15u) != 0 ||
       off > image_bytes || image_bytes - off < LIBAGX_BLAS_OMM_HEADER_BYTES)
      return 0;
   global const struct libagx_blas_omm_header *hdr =
      (global const struct libagx_blas_omm_header *)((global const uint8_t *)image + off);
   if (hdr->magic != LIBAGX_BLAS_OMM_MAGIC ||
       hdr->total_bytes < LIBAGX_BLAS_OMM_HEADER_BYTES ||
       hdr->total_bytes > image_bytes - off)
      return 0;
   *offset_out = off;
   return hdr->total_bytes;
}

static inline uint64_t
gen1_blas_omm_handle_count(global const uint8_t *image, uint64_t omm_off,
                           uint64_t omm_bytes)
{
   global const struct libagx_blas_omm_header *hdr =
      (global const struct libagx_blas_omm_header *)(image + omm_off);
   uint64_t max_geoms =
      (omm_bytes - LIBAGX_BLAS_OMM_HEADER_BYTES) /
      sizeof(struct libagx_blas_omm_geom_desc);
   uint32_t geom_count = (uint32_t)min((uint64_t)hdr->geom_count, max_geoms);
   global const struct libagx_blas_omm_geom_desc *descs =
      (global const struct libagx_blas_omm_geom_desc *)(image + omm_off +
                                                        LIBAGX_BLAS_OMM_HEADER_BYTES);
   uint64_t handles = 0;
   for (uint32_t g = 0; g < geom_count; ++g)
      if (descs[g].omm_va != 0)
         ++handles;
   return handles;
}

static inline uint64_t
gen1_serial_handles(global uint64_t *image,
                    struct libagx_gen1_as_metadata live)
{
   if (live.geometry_type != 2u || image[LIBAGX_GEN1_AS_SIZE_WORD] == 0)
      return 0;
   return *(global uint32_t *)((global uint8_t *)image + image[14]);
}

/* The size of the vertex table that a structure's vertex directory entry
 * names, and its offset in the structure, or 0 if the entry names none: it
 * must lie inside the structure, past its image and retained jobs, with a
 * header that matches the entry. Builds without a table do not clear the
 * entry, so a stale one passes only while those bytes still hold the old
 * table, where copying it is harmless.
 */
static inline uint64_t
gen1_vertex_table(global uint32_t *entry, uint64_t image, uint64_t image_bytes,
                  struct libagx_gen1_as_metadata live, uint64_t *offset)
{
   if (!entry)
      return 0;
   uint64_t table = entry[0] | ((uint64_t)entry[1] << 32);
   uint32_t geometries = entry[2], primitives = entry[3];
   uint64_t vertices = (16 + 4 * (uint64_t)geometries + 15) & ~(uint64_t)15;
   uint64_t bytes = vertices + 36 * (uint64_t)primitives;
   if (table < image || (table & 15) || table - image < live.storage_bytes ||
       table - image > image_bytes || bytes > image_bytes - (table - image) ||
       vertices > UINT32_MAX)
      return 0;
   global uint32_t *header = (global uint32_t *)(uintptr_t)table;
   if (header[0] != LIBAGX_GEN1_VERTEX_TABLE_MAGIC || header[1] != geometries ||
       header[2] != vertices || header[3] != primitives)
      return 0;
   *offset = table - image;
   return bytes;
}

static inline uint64_t
gen1_compacted_table_offset(struct libagx_gen1_as_metadata live)
{
   return (libagx_gen1_as_compacted_span(&live) + 15) & ~(uint64_t)15;
}

/* kind 0: compacted storage; kind 1: current storage span. The image needs
 * no alignment prefix: it is valid at any slot-aligned destination.
 * Live GPU metadata includes retained topology, not CPU-last-recorded flags.
 * Both spans include the vertex table (gen1_vertex_table_copy()) or BLAS OMM
 * sidecar table.
 */
KERNEL(1)
libagx_gen1_as_property(global uint64_t *image, global uint64_t *metadata,
                       global uint64_t *report, uint32_t kind,
                       global uint32_t *table_entry, uint64_t image_bytes)
{
   if (image_bytes >= LIBAGX_OMM_HEADER_BYTES && gen1_is_omm_image(image)) {
      global const struct libagx_omm_header *hdr =
         (global const struct libagx_omm_header *)image;
      uint64_t total = hdr->total_bytes;
      if (kind == 2u)
         *report = LIBAGX_OMM_SERIAL_HEADER_BYTES + total;
      else if (kind == 3u)
         *report = 0ul;
      else
         *report = libagx_omm_align_up(total, LIBAGX_OMM_ALIGNMENT);
      return;
   }

   global struct libagx_gen1_as_metadata *entry =
      (global struct libagx_gen1_as_metadata *)metadata;
   struct libagx_gen1_as_metadata live = *entry;
   uint64_t handles = gen1_serial_handles(image, live);
   uint64_t omm_offset = 0;
   uint64_t omm_bytes = gen1_blas_omm_table(image, image_bytes, &omm_offset);
   uint64_t compacted_base = libagx_gen1_as_compacted_span(&live);
   uint64_t compacted_omm_off = (compacted_base + 15u) & ~(uint64_t)15u;
   uint64_t compacted_with_omm =
      omm_bytes ? (compacted_omm_off + omm_bytes) : compacted_base;

   if (kind == 2) {
      if (omm_bytes) {
         uint64_t omm_handles = gen1_blas_omm_handle_count(
            (global const uint8_t *)image, omm_offset, omm_bytes);
         uint64_t img_off = omm_handles
            ? (LIBAGX_GEN1_AS_SERIAL_HEADER_BYTES + 16u + 8u * omm_handles +
               LIBAGX_GEN1_AS_METADATA_STRIDE)
            : libagx_gen1_as_serial_image_offset(0);
         *report = img_off + compacted_with_omm;
      } else {
         *report = libagx_gen1_as_serial_size(&live, handles);
      }
   } else if (kind == 3) {
      *report = handles;
   } else if (omm_bytes) {
      *report = kind == 0 ? compacted_with_omm
                          : max(live.storage_bytes, omm_offset + omm_bytes);
   } else {
      uint64_t offset = 0;
      uint64_t table = gen1_vertex_table(table_entry, (uint64_t)(uintptr_t)image,
                                         image_bytes, live, &offset);
      if (kind == 0)
         *report = table ? gen1_compacted_table_offset(live) + table
                         : compacted_base;
      else
         *report = table ? max(live.storage_bytes, offset + table)
                         : live.storage_bytes;
   }
}

/* Find the source's vertex table and point the destination's directory entry
 * at its copy, or clear the entry if there is none: a clone keeps the table's
 * offset, a compacted copy puts it 16-aligned after the compacted span, as
 * libagx_gen1_as_property() sized it. Returns the size of the table, which the
 * caller copies from offset in the source to target in the destination.
 */
static inline uint64_t
gen1_vertex_table_copy(global uint32_t *destination, global uint32_t *source,
                       struct libagx_gen1_as_metadata live,
                       global uint32_t *destination_entry,
                       global uint32_t *source_entry,
                       uint64_t destination_bytes, uint64_t source_bytes,
                       uint32_t compact, uint64_t *offset, uint64_t *target)
{
   *offset = 0;
   uint64_t bytes = gen1_vertex_table(source_entry, (uint64_t)(uintptr_t)source,
                                      source_bytes, live, offset);
   *target = compact ? gen1_compacted_table_offset(live) : *offset;
   if (*target > destination_bytes || bytes > destination_bytes - *target)
      bytes = 0;
   if (cl_global_id.x == 0 && destination_entry) {
      uint64_t table = bytes ? (uint64_t)(uintptr_t)destination + *target : 0;
      destination_entry[0] = (uint32_t)table;
      destination_entry[1] = (uint32_t)(table >> 32);
      destination_entry[2] = bytes ? source_entry[2] : 0;
      destination_entry[3] = bytes ? source_entry[3] : 0;
   }
   return bytes;
}

/* Copy the 16-byte piece of a bytes long range that starts at first. */
static inline void
gen1_copy_piece(global uint32_t *destination, global uint32_t *source,
                uint64_t first, uint64_t bytes)
{
   for (uint64_t at = first; at < first + 16; at += 4) {
      if (at < bytes)
         destination[at / 4] = source[at / 4];
   }
}

static inline uint32_t
gen1_serial_id(global struct libagx_gen1_as_address *map, uint32_t count,
               uint64_t address, volatile global uint64_t *addresses,
               uint32_t id_bound)
{
   uint32_t low = 0, high = count;
   while (low < high) {
      uint32_t mid = low + (high - low) / 2;
      if (map[mid].address < address) low = mid + 1;
      else high = mid;
   }
   if (low < count && map[low].address == address &&
       addresses[map[low].resource_id] == address)
      return map[low].resource_id;
   for (uint32_t id = 1; id < id_bound; ++id)
      if (addresses[id] == address) return id;
   return 0;
}

KERNEL(32)
libagx_gen1_as_serialize(global uint64_t *serialized, global uint64_t *image,
                         global uint64_t *metadata, global uint64_t *uuid,
                         uint64_t source_bytes)
{
   if (source_bytes >= LIBAGX_OMM_HEADER_BYTES && gen1_is_omm_image(image)) {
      global const struct libagx_omm_header *hdr =
         (global const struct libagx_omm_header *)image;
      uint64_t total = min(hdr->total_bytes, source_bytes);
      global const uint32_t *src_w = (global const uint32_t *)image;
      global uint32_t *dst_w =
         (global uint32_t *)((global uint8_t *)serialized +
                             LIBAGX_OMM_SERIAL_HEADER_BYTES);
      uint64_t first = (uint64_t)cl_global_id.x * 4;
      for (uint32_t i = 0; i < 4; ++i) {
         uint64_t word = first + i;
         if (word * 4 < total)
            dst_w[word] = src_w[word];
      }
      if (cl_global_id.x == 0) {
         serialized[0] = uuid[0];
         serialized[1] = uuid[1];
         const uint8_t omm_fmt[16] = LIBAGX_OMM_SERIAL_FORMAT_UUID_BYTES;
         global uint8_t *dst_fmt = (global uint8_t *)(serialized + 2);
         for (uint32_t i = 0; i < 16u; ++i)
            dst_fmt[i] = omm_fmt[i];
         serialized[4] = LIBAGX_OMM_SERIAL_HEADER_BYTES + total;
         serialized[5] = libagx_omm_align_up(total, LIBAGX_OMM_ALIGNMENT);
         serialized[6] = 0ul;
      }
      return;
   }

   struct libagx_gen1_as_metadata live =
      *(global struct libagx_gen1_as_metadata *)metadata;
   if (live.version != LIBAGX_GEN1_AS_METADATA_VERSION ||
       live.image_bytes < LIBAGX_GEN1_AS_EMPTY_BYTES ||
       live.image_bytes > source_bytes || live.storage_bytes > source_bytes)
      return;
   uint64_t handles = gen1_serial_handles(image, live);
   if (handles > live.leaf_bound) return;

   uint64_t omm_src_off = 0;
   uint64_t omm_bytes = gen1_blas_omm_table(image, source_bytes, &omm_src_off);
   uint64_t omm_handles =
      omm_bytes ? gen1_blas_omm_handle_count((global const uint8_t *)image,
                                             omm_src_off, omm_bytes)
                : 0;
   uint64_t compacted_base = libagx_gen1_as_compacted_span(&live);
   uint64_t compacted_omm_off = (compacted_base + 15u) & ~(uint64_t)15u;
   uint64_t compacted_total =
      omm_bytes ? (compacted_omm_off + omm_bytes) : compacted_base;

   uint64_t meta_off = omm_handles
      ? (LIBAGX_GEN1_AS_SERIAL_HEADER_BYTES + 16u + 8u * omm_handles)
      : (LIBAGX_GEN1_AS_SERIAL_HEADER_BYTES + 8u * handles);
   uint64_t image_offset = omm_handles
      ? (meta_off + LIBAGX_GEN1_AS_METADATA_STRIDE)
      : libagx_gen1_as_serial_image_offset(handles);

   global uint32_t *output = (global uint32_t *)((global uint8_t *)serialized + image_offset);
   global uint32_t *input = (global uint32_t *)image;
   uint64_t first = (uint64_t)cl_global_id.x * 4;
   for (uint32_t i = 0; i < 4; ++i) {
      uint64_t word = first + i;
      if (word * 4 < live.image_bytes) {
         if (omm_bytes && word == LIBAGX_GEN1_AS_BLAS_OMM_WORD * 2u)
            output[word] = (uint32_t)compacted_omm_off;
         else if (omm_bytes && word == LIBAGX_GEN1_AS_BLAS_OMM_WORD * 2u + 1u)
            output[word] = (uint32_t)(compacted_omm_off >> 32);
         else
            output[word] = input[word];
      }
   }
   uint64_t retained = libagx_gen1_as_compacted_retained_offset(live.image_bytes);
   global uint32_t *src_ir = (global uint32_t *)((global uint8_t *)image + live.retained_offset);
   global uint32_t *dst_ir = (global uint32_t *)((global uint8_t *)output + retained);
   for (uint32_t i = 0; i < 4; ++i) {
      uint64_t word = first + i;
      if (word * 4 < live.retained_bytes) dst_ir[word] = src_ir[word];
   }
   if (omm_bytes) {
      global uint32_t *src_omm = (global uint32_t *)((global uint8_t *)image + omm_src_off);
      global uint32_t *dst_omm = (global uint32_t *)((global uint8_t *)output + compacted_omm_off);
      for (uint32_t i = 0; i < 4; ++i) {
         uint64_t word = first + i;
         if (word * 4 < omm_bytes) dst_omm[word] = src_omm[word];
      }
   }
   if (cl_global_id.x != 0) return;
   for (uint32_t i = 0; i < 4; ++i) serialized[i] = uuid[i];
   serialized[4] = image_offset + compacted_total;
   serialized[5] = compacted_total;
   if (omm_handles) {
      serialized[6] = (UINT64_C(0xffffffff) << 32) | 1ul;
      serialized[7] = 0ul; /* VK_ACCELERATION_STRUCTURE_SERIALIZED_BLOCK_TYPE_OPACITY_MICROMAP_KHR */
      serialized[8] = omm_handles;
      global const struct libagx_blas_omm_header *hdr =
         (global const struct libagx_blas_omm_header *)((global const uint8_t *)image + omm_src_off);
      uint64_t max_geoms =
         (omm_bytes - LIBAGX_BLAS_OMM_HEADER_BYTES) /
         sizeof(struct libagx_blas_omm_geom_desc);
      uint32_t geom_count = (uint32_t)min((uint64_t)hdr->geom_count, max_geoms);
      global const struct libagx_blas_omm_geom_desc *descs =
         (global const struct libagx_blas_omm_geom_desc *)((global const uint8_t *)image + omm_src_off +
                                                           LIBAGX_BLAS_OMM_HEADER_BYTES);
      uint64_t next = 0;
      for (uint32_t g = 0; g < geom_count && next < omm_handles; ++g) {
         if (descs[g].omm_va != 0)
            serialized[9 + next++] = descs[g].omm_va;
      }
   } else {
      serialized[6] = handles;
      global uint64_t *records = serialized + 7 + handles + LIBAGX_GEN1_AS_METADATA_STRIDE / 8;
      if (handles) {
         global uint64_t *pointers = (global uint64_t *)((global uint8_t *)image + image[16]);
         uint64_t next = 0;
         for (uint32_t i = 0; i < live.leaf_bound; ++i) {
            if (pointers[2*i + 1] != 1) continue;
            uint64_t offset = pointers[2*i] - 4;
            global uint32_t *record = (global uint32_t *)((global uint8_t *)image + offset);
            serialized[7 + next] = *(global uint64_t *)((global uint8_t *)record + 88);
            records[next++] = offset;
         }
      }
   }
   live.retained_offset = live.retained_bytes ? retained : 0;
   live.storage_bytes = compacted_base;
   *(global struct libagx_gen1_as_metadata *)((global uint8_t *)serialized + meta_off) = live;
}

KERNEL(32)
libagx_gen1_as_deserialize(global uint64_t *image, global uint64_t *serialized,
                           global uint64_t *metadata, global uint64_t *uuid,
                           uint64_t destination_bytes, uint32_t destination_id)
{
   if (!gen1_uuid_matches_omm(serialized, uuid))
      return;
   if (serialized[6] == 0 &&
       serialized[4] >= LIBAGX_OMM_SERIAL_HEADER_BYTES + LIBAGX_OMM_HEADER_BYTES &&
       *(global const uint32_t *)((global const uint8_t *)serialized +
                                  LIBAGX_OMM_SERIAL_HEADER_BYTES) == LIBAGX_OMM_MAGIC) {
      uint64_t payload = serialized[4] - LIBAGX_OMM_SERIAL_HEADER_BYTES;
      if (payload > destination_bytes)
         return;
      global const uint32_t *src_w =
         (global const uint32_t *)((global const uint8_t *)serialized +
                                   LIBAGX_OMM_SERIAL_HEADER_BYTES);
      global uint32_t *dst_w = (global uint32_t *)image;
      uint64_t first = (uint64_t)cl_global_id.x * 4;
      for (uint32_t i = 0; i < 4; ++i) {
         uint64_t word = first + i;
         if (word * 4 < payload)
            dst_w[word] = src_w[word];
      }
      return;
   }

   for (uint32_t i = 0; i < 4; ++i)
      if (serialized[i] != uuid[i]) return;
   bool is_omm_block = gen1_serial_is_omm_block(serialized[6]);
   uint64_t handles = is_omm_block ? 0ul : serialized[6];
   uint64_t omm_handles = is_omm_block ? serialized[8] : 0ul;
   if (!is_omm_block && handles > destination_bytes / 128u) return;
   if (is_omm_block && omm_handles > destination_bytes / 32u) return;
   uint64_t meta_off = gen1_serial_meta_offset(serialized[6], omm_handles);
   uint64_t image_offset = gen1_serial_image_offset_any(serialized[6], omm_handles);
   struct libagx_gen1_as_metadata live =
      *(global struct libagx_gen1_as_metadata *)((global uint8_t *)serialized + meta_off);
   if (live.version != LIBAGX_GEN1_AS_METADATA_VERSION ||
       live.image_bytes < LIBAGX_GEN1_AS_EMPTY_BYTES ||
       live.storage_bytes > destination_bytes ||
       handles > live.leaf_bound) return;
   if (serialized[4] < image_offset ||
       serialized[4] - image_offset < LIBAGX_GEN1_AS_EMPTY_BYTES)
      return;
   global uint64_t *input = (global uint64_t *)((global uint8_t *)serialized + image_offset);
   uint64_t omm_off = 0;
   uint64_t omm_bytes =
      gen1_blas_omm_table(input, min(serialized[4] - image_offset, destination_bytes),
                          &omm_off);
   uint64_t compacted_total =
      omm_bytes ? (omm_off + omm_bytes) : libagx_gen1_as_compacted_span(&live);
   if (compacted_total > destination_bytes ||
       serialized[4] != image_offset + compacted_total)
      return;
   uint64_t first = (uint64_t)cl_global_id.x * 2;
   uint64_t header_size = input[LIBAGX_GEN1_AS_SIZE_WORD];
   for (uint32_t i = 0; i < 2; ++i) {
      uint64_t word = first + i;
      if (word * 8 < live.image_bytes) {
         image[word] = libagx_gen1_as_relocate_word(input[word], word,
            header_size, (uint64_t)(uintptr_t)image, destination_id);
      }
   }
   global uint32_t *src_ir = (global uint32_t *)((global uint8_t *)input + live.retained_offset);
   global uint32_t *dst_ir = (global uint32_t *)((global uint8_t *)image + live.retained_offset);
   first = (uint64_t)cl_global_id.x * 4;
   for (uint32_t i = 0; i < 4; ++i) {
      uint64_t word = first + i;
      if (word * 4 < live.retained_bytes) dst_ir[word] = src_ir[word];
   }
   if (omm_bytes) {
      global uint32_t *src_omm = (global uint32_t *)((global uint8_t *)input + omm_off);
      global uint32_t *dst_omm = (global uint32_t *)((global uint8_t *)image + omm_off);
      for (uint32_t i = 0; i < 4; ++i) {
         uint64_t word = first + i;
         if (word * 4 < omm_bytes) dst_omm[word] = src_omm[word];
      }
   }
   if (cl_global_id.x == 0) {
      live.native_base = (uint64_t)(uintptr_t)image;
      live.resource_id = destination_id;
      *(global struct libagx_gen1_as_metadata *)metadata = live;
   }
}

KERNEL(32)
libagx_gen1_as_deserialize_references(global uint64_t *image,
   global uint64_t *serialized, global struct libagx_gen1_as_address *map,
   uint32_t map_count, volatile global uint64_t *addresses, uint32_t id_bound,
   global uint64_t *uuid, uint64_t destination_bytes)
{
   if (gen1_is_omm_image(image))
      return;
   for (uint32_t j = 0; j < 4; ++j)
      if (serialized[j] != uuid[j]) return;
   if (gen1_serial_is_omm_block(serialized[6])) {
      if (cl_global_id.x != 0)
         return;
      uint64_t omm_handles = serialized[8];
      if (omm_handles > destination_bytes / 32u)
         return;
      uint64_t omm_off = 0;
      uint64_t omm_bytes = gen1_blas_omm_table(image, destination_bytes, &omm_off);
      if (!omm_bytes)
         return;
      global struct libagx_blas_omm_header *hdr =
         (global struct libagx_blas_omm_header *)((global uint8_t *)image + omm_off);
      uint64_t max_geoms =
         (omm_bytes - LIBAGX_BLAS_OMM_HEADER_BYTES) /
         sizeof(struct libagx_blas_omm_geom_desc);
      uint32_t geom_count = (uint32_t)min((uint64_t)hdr->geom_count, max_geoms);
      global struct libagx_blas_omm_geom_desc *descs =
         (global struct libagx_blas_omm_geom_desc *)((global uint8_t *)image + omm_off +
                                                     LIBAGX_BLAS_OMM_HEADER_BYTES);
      uint64_t next = 0;
      for (uint32_t g = 0; g < geom_count && next < omm_handles; ++g) {
         if (descs[g].omm_va != 0)
            descs[g].omm_va = serialized[9 + next++];
      }
      return;
   }
   uint64_t count = serialized[6];
   if (count > destination_bytes / 128u) return;
   struct libagx_gen1_as_metadata live =
      *(global struct libagx_gen1_as_metadata *)(serialized + 7 + count);
   if (live.version != LIBAGX_GEN1_AS_METADATA_VERSION ||
       live.storage_bytes > destination_bytes ||
       count > live.leaf_bound ||
       serialized[4] != libagx_gen1_as_serial_size(&live, count)) return;
   global uint64_t *records = serialized + 7 + count + LIBAGX_GEN1_AS_METADATA_STRIDE / 8;
   uint64_t i = cl_global_id.x;
   if (i >= count) return;
   uint64_t address = serialized[7 + i];
   global uint32_t *record = (global uint32_t *)((global uint8_t *)image + records[i]);
   record[1] = gen1_serial_id(map, map_count, address, addresses, id_bound);
   *(global uint64_t *)((global uint8_t *)record + 88) = address;
}

/* Every invocation owns disjoint image/IR/vertex table pieces: every
 * threads-th one, where threads is the size of the launch. CLONE keeps the
 * retained offset; COMPACT places IR immediately after the encoded image. IR
 * is a u32 array: vk_ir_header is108 bytes, so a u64 tail copy would overrun
 * it. Later consumers use the existing command completion/barrier ordering.
 */
KERNEL(32)
libagx_gen1_as_copy(global uint64_t *destination, global uint64_t *source,
                  global uint64_t *destination_metadata,
                  global uint64_t *source_metadata, uint32_t destination_id,
                  uint32_t compact, global uint32_t *destination_table_entry,
                  global uint32_t *source_table_entry,
                  uint64_t destination_bytes, uint64_t source_bytes,
                  uint32_t threads)
{
   if (source_bytes >= LIBAGX_OMM_HEADER_BYTES && gen1_is_omm_image(source)) {
      global const struct libagx_omm_header *hdr =
         (global const struct libagx_omm_header *)source;
      uint64_t bytes = min(hdr->total_bytes, min(destination_bytes, source_bytes));
      global uint32_t *dst_w = (global uint32_t *)destination;
      global const uint32_t *src_w = (global const uint32_t *)source;
      for (uint64_t first = (uint64_t)cl_global_id.x * 16; first < bytes;
           first += (uint64_t)threads * 16) {
         gen1_copy_piece(dst_w, (global uint32_t *)src_w, first, bytes);
      }
      return;
   }

   struct libagx_gen1_as_metadata live =
      *(global struct libagx_gen1_as_metadata *)source_metadata;
   uint64_t table_source, table_target;
   uint64_t table_bytes = gen1_vertex_table_copy(
      (global uint32_t *)destination, (global uint32_t *)source, live,
      destination_table_entry, source_table_entry, destination_bytes,
      source_bytes, compact, &table_source, &table_target);
   uint64_t omm_source = 0;
   uint64_t omm_bytes = gen1_blas_omm_table(source, source_bytes, &omm_source);
   uint64_t omm_target = compact ? gen1_compacted_table_offset(live) : omm_source;
   if (omm_target > destination_bytes || omm_bytes > destination_bytes - omm_target)
      omm_bytes = 0;

   uint64_t retained_offset = compact
      ? libagx_gen1_as_compacted_retained_offset(live.image_bytes)
      : live.retained_offset;
   uint64_t size = source[LIBAGX_GEN1_AS_SIZE_WORD];
   global uint32_t *dst_ir = (global uint32_t *)((global uint8_t *)destination + retained_offset);
   global uint32_t *src_ir = (global uint32_t *)((global uint8_t *)source + live.retained_offset);
   global uint32_t *dst_table = (global uint32_t *)((global uint8_t *)destination + table_target);
   global uint32_t *src_table = (global uint32_t *)((global uint8_t *)source + table_source);
   global uint32_t *dst_omm = (global uint32_t *)((global uint8_t *)destination + omm_target);
   global uint32_t *src_omm = (global uint32_t *)((global uint8_t *)source + omm_source);
   /* No range is longer than the source, whatever the metadata says. */
   uint64_t span = min(max(max(max(live.image_bytes, live.retained_bytes),
                               table_bytes), omm_bytes),
                       source_bytes);
   for (uint64_t first = (uint64_t)cl_global_id.x * 16; first < span;
        first += (uint64_t)threads * 16) {
      for (uint32_t i = 0; i < 2; ++i) {
         uint64_t word = first / 8 + i;
         if (word * 8 < live.image_bytes) {
            uint64_t val = libagx_gen1_as_relocate_word(
               source[word], word, size, (uint64_t)(uintptr_t)destination, destination_id);
            if (word == LIBAGX_GEN1_AS_BLAS_OMM_WORD && omm_bytes)
               val = omm_target;
            destination[word] = val;
         }
      }
      gen1_copy_piece(dst_ir, src_ir, first, live.retained_bytes);
      gen1_copy_piece(dst_table, src_table, first, table_bytes);
      gen1_copy_piece(dst_omm, src_omm, first, omm_bytes);
   }
   if (cl_global_id.x == 0) {
      live.native_base = (uint64_t)(uintptr_t)destination;
      live.retained_offset = live.retained_bytes ? retained_offset : 0;
      live.storage_bytes = compact ? libagx_gen1_as_compacted_span(&live)
                                    : live.storage_bytes;
      live.resource_id = destination_id;
      *(global struct libagx_gen1_as_metadata *)destination_metadata = live;
   }
}

static inline global uint32_t *
gen1_rebase_image(global uint64_t *base, uint32_t serialized)
{
   if (!serialized)
      return (global uint32_t *)base;
   if (base[6] == 0 &&
       *(global const uint32_t *)((global const uint8_t *)base +
                                  LIBAGX_OMM_SERIAL_HEADER_BYTES) == LIBAGX_OMM_MAGIC)
      return (global uint32_t *)((global uint8_t *)base +
                                 LIBAGX_OMM_SERIAL_HEADER_BYTES);
   return (global uint32_t *)((global uint8_t *)base +
                              gen1_serial_image_offset_any(base[6], base[8]));
}

/* Moves an image to a structure whose traversal base is delta slots further
 * from its image (see gen1_as.h): adds delta to the child reference of every
 * node slot below the tail, of the at most max_slots that the structure has
 * room for. Each of the threads invocations takes every threads-th slot.
 * Serialized images are stored with delta 0. Instance images also need
 * libagx_gen1_as_restore_records afterwards.
 */
KERNEL(32)
libagx_gen1_as_rebase(global uint64_t *base, uint32_t serialized,
                      uint32_t delta, uint32_t max_slots, uint32_t threads)
{
   global uint32_t *image = gen1_rebase_image(base, serialized);
   if (image[0] == LIBAGX_OMM_MAGIC)
      return;
   global uint64_t *words = (global uint64_t *)image;
   if (!words[LIBAGX_GEN1_AS_SIZE_WORD])
      return;
   uint64_t slots = min(words[LIBAGX_GEN1_AS_TAIL_WORD] / LIBAGX_GEN1_AS_SLOT_BYTES,
                        (uint64_t)max_slots);
   for (uint64_t slot = cl_global_id.x; slot < slots; slot += threads) {
      global uint32_t *node = image + slot * (LIBAGX_GEN1_AS_SLOT_BYTES / 4);
      if (slot == 1 || slot == 2 || !libagx_gen1_as_is_node(node[0]))
         continue;
      uint32_t child = libagx_gen1_as_child_slot(node[10], node[12]) + delta;
      node[10] = (node[10] & 0xffff0000u) | (child >> 16);
      node[12] = (node[12] & 0xffff0000u) | (child & 0xffffu);
   }
}

/* The second slot of an instance record starts with the instance's lower x
 * bound, which libagx_gen1_as_rebase may have taken for a node marker. Rewrite
 * that slot of every instance, of the at most max_records that the structure
 * has room for, from the unmodified source. Each of the threads invocations
 * takes every threads-th instance.
 */
KERNEL(32)
libagx_gen1_as_restore_records(global uint64_t *base, uint32_t serialized,
                               global uint64_t *source_base,
                               uint32_t source_serialized,
                               global uint64_t *metadata,
                               uint32_t max_records, uint32_t threads)
{
   global uint8_t *image = (global uint8_t *)gen1_rebase_image(base, serialized);
   global uint8_t *source =
      (global uint8_t *)gen1_rebase_image(source_base, source_serialized);
   if (*(global uint32_t *)image == LIBAGX_OMM_MAGIC ||
       *(global uint32_t *)source == LIBAGX_OMM_MAGIC)
      return;
   struct libagx_gen1_as_metadata live =
      *(global struct libagx_gen1_as_metadata *)metadata;
   global uint64_t *words = (global uint64_t *)source;
   if (live.geometry_type != 2u || !words[LIBAGX_GEN1_AS_SIZE_WORD])
      return;
   global uint64_t *pointers =
      (global uint64_t *)(source + words[LIBAGX_GEN1_AS_POINTER_WORD]);
   uint64_t records = min(live.leaf_bound, max_records);
   for (uint64_t i = cl_global_id.x; i < records; i += threads) {
      if (pointers[2 * i + 1] != 1)
         continue;
      uint64_t offset = pointers[2 * i] - 4 + LIBAGX_GEN1_AS_SLOT_BYTES;
      global uint64_t *dst = (global uint64_t *)(image + offset);
      global uint64_t *src = (global uint64_t *)(source + offset);
      for (uint32_t w = 0; w < LIBAGX_GEN1_AS_SLOT_BYTES / 8; ++w)
         dst[w] = src[w];
   }
}

/* Replaces the existing empty-header GPU write; it is not another dispatch. */
KERNEL(1)
libagx_gen1_as_empty(global uint64_t *image, global uint64_t *metadata,
                    uint32_t resource_id, uint32_t build_flags, uint32_t geometry_type)
{
   global uint32_t *header = (global uint32_t *)image;
   for (uint32_t i = 0; i < LIBAGX_GEN1_AS_EMPTY_BYTES / 4; ++i)
      header[i] = i >= 20 && i < 26 ? 0x7fc00000u : 0;
   image[LIBAGX_GEN1_AS_BASE_WORD] = (uint64_t)(uintptr_t)image;
   image[LIBAGX_GEN1_AS_ID_WORD] = resource_id;
   struct libagx_gen1_as_metadata live = {
      .native_base = (uint64_t)(uintptr_t)image,
      .image_bytes = LIBAGX_GEN1_AS_EMPTY_BYTES,
      .storage_bytes = LIBAGX_GEN1_AS_EMPTY_BYTES,
      .build_flags = build_flags,
      .geometry_type = geometry_type,
      .resource_id = resource_id,
      .version = LIBAGX_GEN1_AS_METADATA_VERSION,
   };
   *(global struct libagx_gen1_as_metadata *)metadata = live;
}

/* Updates GPU-cached Gen1 AS table entries without CPU-mapping the table.
 * Each patch entry names a unique resource_id within the batch so invocations
 * write disjoint 16-byte table slots.
 */
KERNEL(32)
libagx_gen1_as_patch_table(global uint64_t *table,
                           global struct libagx_gen1_as_table_patch *patches,
                           uint32_t count)
{
   uint32_t i = cl_global_id.x;
   if (i >= count)
      return;
   uint64_t slot = (uint64_t)patches[i].resource_id * 2u;
   table[slot] = patches[i].base;
   table[slot + 1u] = 0;
}
