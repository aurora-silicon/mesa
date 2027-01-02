/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include "compiler/libcl/libcl.h"
#include "gen1_as.h"
#include "omm.h"

static inline uint32_t
omm_wg_scan_exclusive_u32(uint32_t val, local uint32_t *sh_buf,
                          uint32_t lid, uint32_t *total_out)
{
   sh_buf[lid] = val;
   barrier(CLK_LOCAL_MEM_FENCE);
   for (uint32_t stride = 1u; stride < LIBAGX_OMM_BUILD_BLOCK_SIZE; stride <<= 1u) {
      uint32_t add = lid >= stride ? sh_buf[lid - stride] : 0u;
      barrier(CLK_LOCAL_MEM_FENCE);
      sh_buf[lid] += add;
      barrier(CLK_LOCAL_MEM_FENCE);
   }
   uint32_t incl = sh_buf[lid];
   *total_out = sh_buf[LIBAGX_OMM_BUILD_BLOCK_SIZE - 1u];
   return incl - val;
}

static inline uint64_t
omm_wg_scan_exclusive_u64(uint64_t val, local uint64_t *sh_buf,
                          uint32_t lid, uint64_t *total_out)
{
   sh_buf[lid] = val;
   barrier(CLK_LOCAL_MEM_FENCE);
   for (uint32_t stride = 1u; stride < LIBAGX_OMM_BUILD_BLOCK_SIZE; stride <<= 1u) {
      uint64_t add = lid >= stride ? sh_buf[lid - stride] : 0ul;
      barrier(CLK_LOCAL_MEM_FENCE);
      sh_buf[lid] += add;
      barrier(CLK_LOCAL_MEM_FENCE);
   }
   uint64_t incl = sh_buf[lid];
   *total_out = sh_buf[LIBAGX_OMM_BUILD_BLOCK_SIZE - 1u];
   return incl - val;
}

/* Pass 1 of OMM build: compute per-triangle 4-byte-word data sizes, write
 * local prefix word offsets into dst_tris[], and write each 256-triangle
 * block sum (in 4-byte words) into scratch block_sums[]. Launched with
 * num_blocks * 256 threads.
 */
KERNEL(256)
libagx_omm_build_scan_blocks(global uint8_t *dst, global const uint8_t *tri_array,
                             uint64_t tri_stride, uint32_t tri_count,
                             global uint64_t *block_sums)
{
   local uint32_t sh_scan[LIBAGX_OMM_BUILD_BLOCK_SIZE];
   uint32_t gid = cl_global_id.x;
   uint32_t lid = cl_local_id.x;
   uint32_t wg = cl_group_id.x;

   uint32_t stored_words = 0u;
   uint16_t level = 0u;
   uint16_t format = LIBAGX_OMM_FORMAT_2_STATE;
   if (gid < tri_count) {
      global const struct libagx_omm_triangle *src_tri =
         (global const struct libagx_omm_triangle *)(tri_array + (uint64_t)gid * tri_stride);
      level = src_tri->subdivision_level;
      format = src_tri->format;
      stored_words = libagx_omm_tri_stored_bytes(level, format) >> 2;
   }

   uint32_t block_total_words = 0u;
   uint32_t local_word_off =
      omm_wg_scan_exclusive_u32(stored_words, sh_scan, lid, &block_total_words);

   if (gid < tri_count) {
      global struct libagx_omm_packed_triangle *dst_tris =
         (global struct libagx_omm_packed_triangle *)(dst + LIBAGX_OMM_HEADER_BYTES);
      dst_tris[gid].word_offset = local_word_off;
      dst_tris[gid].subdivision_level = level;
      dst_tris[gid].format = format;
   }
   if (lid == 0u)
      block_sums[wg] = (uint64_t)block_total_words;
}

/* Pass 2 of OMM build: single-workgroup exclusive prefix sum over block_sums[]
 * (in 4-byte words) and write the OMM header at dst + 0. Also handles
 * tri_count == 0 cleanly. Launched with 256 threads (1 workgroup).
 */
KERNEL(256)
libagx_omm_build_scan_sums(global uint8_t *dst, global uint64_t *block_sums,
                           uint32_t num_blocks, uint32_t tri_count,
                           uint32_t build_flags)
{
   local uint64_t sh_scan[LIBAGX_OMM_BUILD_BLOCK_SIZE];
   uint32_t lid = cl_local_id.x;
   uint64_t running_words = 0ul;

   for (uint32_t base = 0u; base < num_blocks; base += LIBAGX_OMM_BUILD_BLOCK_SIZE) {
      uint32_t idx = base + lid;
      uint64_t val = idx < num_blocks ? block_sums[idx] : 0ul;
      uint64_t chunk_total = 0ul;
      uint64_t excl = omm_wg_scan_exclusive_u64(val, sh_scan, lid, &chunk_total);
      if (idx < num_blocks)
         block_sums[idx] = running_words + excl;
      running_words += chunk_total;
      barrier(CLK_LOCAL_MEM_FENCE);
   }

   if (lid == 0u) {
      uint64_t data_off = libagx_omm_data_offset(tri_count);
      uint64_t data_bytes = running_words << 2;
      uint64_t total_bytes = libagx_omm_align_up(data_off + data_bytes, 16u);
      global struct libagx_omm_header *hdr = (global struct libagx_omm_header *)dst;
      hdr->magic = LIBAGX_OMM_MAGIC;
      hdr->version = LIBAGX_OMM_VERSION;
      hdr->triangle_count = tri_count;
      hdr->build_flags = build_flags;
      hdr->data_offset = data_off;
      hdr->data_bytes = data_bytes;
      hdr->total_bytes = total_bytes;
      for (uint32_t i = 0u; i < 6u; ++i)
         hdr->reserved[i] = 0u;
   }
}

/* Pass 3 of OMM build: add scanned block word offsets to dst_tris[].word_offset. */
KERNEL(64)
libagx_omm_build_finalize_tris(global uint8_t *dst, global const uint64_t *block_sums,
                               uint32_t tri_count)
{
   uint32_t gid = cl_global_id.x;
   if (gid >= tri_count)
      return;
   global struct libagx_omm_packed_triangle *dst_tris =
      (global struct libagx_omm_packed_triangle *)(dst + LIBAGX_OMM_HEADER_BYTES);
   dst_tris[gid].word_offset += (uint32_t)block_sums[gid / LIBAGX_OMM_BUILD_BLOCK_SIZE];
}

/* Pass 4 of OMM build: copy raw opacity bit payloads in parallel 4-byte output
 * words. Binary-searches strictly increasing dst_tris[].word_offset to locate
 * the owning triangle so both high-triangle-count and high-subdivision OMMs
 * parallelize evenly, while reading only exact raw_bytes from user src_data.
 */
KERNEL(64)
libagx_omm_build_copy_data(global uint8_t *dst, global const uint8_t *src_data,
                           global const uint8_t *tri_array, uint64_t tri_stride,
                           uint32_t threads)
{
   global const struct libagx_omm_header *hdr =
      (global const struct libagx_omm_header *)dst;
   uint32_t tri_count = hdr->triangle_count;
   uint64_t total_words = hdr->data_bytes >> 2;
   if (!tri_count || !total_words)
      return;

   global const struct libagx_omm_packed_triangle *dst_tris =
      (global const struct libagx_omm_packed_triangle *)(dst + LIBAGX_OMM_HEADER_BYTES);
   global uint32_t *dst_words = (global uint32_t *)(dst + hdr->data_offset);

   for (uint64_t word_idx = cl_global_id.x; word_idx < total_words;
        word_idx += threads) {
      uint32_t lo = 0u, hi = tri_count;
      while (lo + 1u < hi) {
         uint32_t mid = lo + ((hi - lo) >> 1);
         if ((uint64_t)dst_tris[mid].word_offset <= word_idx)
            lo = mid;
         else
            hi = mid;
      }
      uint32_t local_off = (uint32_t)((word_idx - (uint64_t)dst_tris[lo].word_offset) << 2);
      global const struct libagx_omm_triangle *src_tri =
         (global const struct libagx_omm_triangle *)(tri_array + (uint64_t)lo * tri_stride);
      uint32_t raw_bytes =
         libagx_omm_tri_raw_bytes(src_tri->subdivision_level, src_tri->format);
      global const uint8_t *src =
         src_data + (uint64_t)src_tri->data_offset + local_off;
      uint32_t word = 0u;
      if (local_off + 4u <= raw_bytes) {
         word = (uint32_t)src[0] | ((uint32_t)src[1] << 8) |
                ((uint32_t)src[2] << 16) | ((uint32_t)src[3] << 24);
      } else {
         for (uint32_t b = 0u; b < 4u && local_off + b < raw_bytes; ++b)
            word |= (uint32_t)src[b] << (b * 8u);
      }
      dst_words[word_idx] = word;
   }
}

/* Query OMM properties (shared by EXT micromap queries and KHR AS queries).
 * kind 0: compacted size, kind 1: current size, kind 2: serialization size,
 * kind 3: bottom-level pointers (always 0).
 */
KERNEL(1)
libagx_omm_property(global const uint8_t *omm, global uint64_t *report,
                    uint32_t kind)
{
   global const struct libagx_omm_header *hdr =
      (global const struct libagx_omm_header *)omm;
   uint64_t total = hdr->magic == LIBAGX_OMM_MAGIC ? hdr->total_bytes : LIBAGX_OMM_HEADER_BYTES;
   if (kind == 2u)
      *report = LIBAGX_OMM_SERIAL_HEADER_BYTES + total;
   else if (kind == 3u)
      *report = 0ul;
   else
      *report = libagx_omm_align_up(total, LIBAGX_OMM_ALIGNMENT);
}

/* Clone or compact an OMM (both layouts are already tightly packed). */
KERNEL(32)
libagx_omm_copy(global uint32_t *dst, global const uint32_t *src,
                uint64_t dst_bytes, uint64_t src_bytes, uint32_t threads)
{
   if (src_bytes < LIBAGX_OMM_HEADER_BYTES || dst_bytes < LIBAGX_OMM_HEADER_BYTES)
      return;
   global const struct libagx_omm_header *hdr =
      (global const struct libagx_omm_header *)src;
   if (hdr->magic != LIBAGX_OMM_MAGIC)
      return;
   uint64_t bytes = min(hdr->total_bytes, min(dst_bytes, src_bytes));
   uint64_t words = bytes >> 2;
   for (uint64_t w = cl_global_id.x; w < words; w += threads)
      dst[w] = src[w];
}

/* Serialize an OMM to memory (56-byte header + verbatim packed OMM). */
KERNEL(32)
libagx_omm_serialize(global uint64_t *serialized, global const uint32_t *src,
                     global const uint64_t *uuid, uint64_t src_bytes,
                     uint32_t threads)
{
   if (src_bytes < LIBAGX_OMM_HEADER_BYTES)
      return;
   global const struct libagx_omm_header *hdr =
      (global const struct libagx_omm_header *)src;
   if (hdr->magic != LIBAGX_OMM_MAGIC)
      return;
   uint64_t total = min(hdr->total_bytes, src_bytes);
   if (cl_global_id.x == 0u) {
      for (uint32_t i = 0u; i < 4u; ++i)
         serialized[i] = uuid[i];
      serialized[4] = LIBAGX_OMM_SERIAL_HEADER_BYTES + total;
      serialized[5] = libagx_omm_align_up(total, LIBAGX_OMM_ALIGNMENT);
      serialized[6] = 0ul;
   }
   global uint32_t *dst_words =
      (global uint32_t *)((global uint8_t *)serialized + LIBAGX_OMM_SERIAL_HEADER_BYTES);
   uint64_t words = total >> 2;
   for (uint64_t w = cl_global_id.x; w < words; w += threads)
      dst_words[w] = src[w];
}

/* Deserialize an OMM from memory. */
KERNEL(32)
libagx_omm_deserialize(global uint32_t *dst, global const uint64_t *serialized,
                       global const uint64_t *uuid, uint64_t dst_bytes,
                       uint32_t threads)
{
   for (uint32_t i = 0u; i < 4u; ++i)
      if (serialized[i] != uuid[i])
         return;
   uint64_t serial_size = serialized[4];
   if (serial_size < LIBAGX_OMM_SERIAL_HEADER_BYTES + LIBAGX_OMM_HEADER_BYTES)
      return;
   uint64_t payload = serial_size - LIBAGX_OMM_SERIAL_HEADER_BYTES;
   if (payload > dst_bytes)
      return;
   global const uint32_t *src_words =
      (global const uint32_t *)((global const uint8_t *)serialized +
                                LIBAGX_OMM_SERIAL_HEADER_BYTES);
   uint64_t words = payload >> 2;
   for (uint64_t w = cl_global_id.x; w < words; w += threads)
      dst[w] = src_words[w];
}

/* Build the BLAS OMM sidecar table at blas + omm_table_offset and publish the
 * offset in *(uint64_t *)(blas + 168). On UPDATE, dst_metadata supplies the
 * live storage_bytes so compacted-and-updated BLASes place the table inside
 * dst_size. Normalizes u8/u16/u32 per-triangle OMM indices into int32_t
 * (-1..-4 for special indices, base_triangle + raw for regular indices).
 */
KERNEL(64)
libagx_omm_build_blas_table(global uint8_t *blas, uint64_t dst_size,
                            global const uint64_t *dst_metadata,
                            uint64_t omm_table_offset,
                            uint64_t total_table_bytes, uint32_t geom_count,
                            global const struct libagx_blas_omm_build_geom *geoms,
                            global const uint8_t *indirect_ranges,
                            uint32_t indirect_stride, uint32_t total_indexed_prims,
                            uint32_t threads)
{
   if (dst_metadata) {
      struct libagx_gen1_as_metadata live =
         *(global const struct libagx_gen1_as_metadata *)dst_metadata;
      if (live.version == LIBAGX_GEN1_AS_METADATA_VERSION &&
          live.storage_bytes >= LIBAGX_GEN1_AS_EMPTY_BYTES)
         omm_table_offset = libagx_omm_align_up(live.storage_bytes, 16u);
   }
   if (omm_table_offset < LIBAGX_GEN1_AS_EMPTY_BYTES ||
       omm_table_offset > dst_size ||
       total_table_bytes > dst_size - omm_table_offset) {
      if (cl_global_id.x == 0u && dst_size >= LIBAGX_GEN1_AS_EMPTY_BYTES)
         *(global uint64_t *)(blas + LIBAGX_GEN1_AS_BLAS_OMM_OFFSET) = 0ul;
      return;
   }

   global uint8_t *table = blas + omm_table_offset;
   global struct libagx_blas_omm_geom_desc *descs =
      (global struct libagx_blas_omm_geom_desc *)(table + LIBAGX_BLAS_OMM_HEADER_BYTES);

   if (cl_global_id.x == 0u) {
      global struct libagx_blas_omm_header *hdr =
         (global struct libagx_blas_omm_header *)table;
      hdr->magic = LIBAGX_BLAS_OMM_MAGIC;
      hdr->geom_count = geom_count;
      hdr->total_bytes = total_table_bytes;
      *(global uint64_t *)(blas + LIBAGX_GEN1_AS_BLAS_OMM_OFFSET) = omm_table_offset;
   }

   for (uint32_t g = cl_global_id.x; g < geom_count; g += threads) {
      struct libagx_blas_omm_build_geom src = geoms[g];
      uint32_t prim_count = src.prim_count;
      if (indirect_ranges) {
         uint32_t ind = *(global const uint32_t *)(indirect_ranges + (uint64_t)g * indirect_stride);
         if (ind < prim_count)
            prim_count = ind;
      }
      descs[g].omm_va = src.omm_va;
      descs[g].indices_offset = src.indices_offset;
      descs[g].base_triangle = src.base_triangle;
      descs[g].prim_count = prim_count;
      descs[g].flags = src.flags;
      descs[g].reserved = 0u;
   }

   if (!total_indexed_prims || !geom_count)
      return;

   /* Grid-stride over flattened indexed primitives across geometries using
    * binary search on monotonic geoms[g].indexed_prim_end. */
   for (uint64_t flat = cl_global_id.x; flat < total_indexed_prims; flat += threads) {
      uint32_t lo = 0u, hi = geom_count;
      while (lo < hi) {
         uint32_t mid = lo + ((hi - lo) >> 1);
         if (geoms[mid].indexed_prim_end <= flat)
            lo = mid + 1u;
         else
            hi = mid;
      }
      if (lo >= geom_count)
         break;

      uint64_t start = lo > 0u ? geoms[lo - 1u].indexed_prim_end : 0ul;
      uint64_t rem = flat - start;
      struct libagx_blas_omm_build_geom src = geoms[lo];
      uint32_t actual_prims = src.prim_count;
      if (indirect_ranges) {
         uint32_t ind = *(global const uint32_t *)(indirect_ranges + (uint64_t)lo * indirect_stride);
         if (ind < actual_prims)
            actual_prims = ind;
      }
      if (rem >= actual_prims)
         continue;

      uint64_t elem_addr = src.index_buffer + rem * src.index_stride;
      int32_t normalized = -1;
      if (src.index_type == LIBAGX_OMM_INDEX_U8) {
         uint32_t raw = *(global const uint8_t *)(uintptr_t)elem_addr;
         normalized = raw >= 0xfcu ? (int32_t)(int8_t)raw
                                   : (int32_t)(src.base_triangle + raw);
      } else if (src.index_type == LIBAGX_OMM_INDEX_U16) {
         uint32_t raw = *(global const uint16_t *)(uintptr_t)elem_addr;
         normalized = raw >= 0xfffcu ? (int32_t)(int16_t)raw
                                     : (int32_t)(src.base_triangle + raw);
      } else {
         uint32_t raw = *(global const uint32_t *)(uintptr_t)elem_addr;
         normalized = raw >= 0xfffffffcu ? (int32_t)raw
                                         : (int32_t)(src.base_triangle + raw);
      }
      global int32_t *out = (global int32_t *)(table + src.indices_offset);
      out[rem] = normalized;
   }
}

/* Scan a freshly built/updated TLAS and set *(uint32_t *)(tlas + 164) = 1 if
 * any live instance references a BLAS with an OMM sidecar table.
 */
KERNEL(32)
libagx_omm_scan_tlas(global uint64_t *tlas, global const uint64_t *metadata,
                     uint32_t max_records, uint32_t threads)
{
   struct libagx_gen1_as_metadata live =
      *(global const struct libagx_gen1_as_metadata *)metadata;
   if (live.geometry_type != 2u || !tlas[LIBAGX_GEN1_AS_SIZE_WORD])
      return;
   global const uint64_t *pointers =
      (global const uint64_t *)((global const uint8_t *)tlas +
                                tlas[LIBAGX_GEN1_AS_POINTER_WORD]);
   uint64_t records = min((uint64_t)live.leaf_bound, (uint64_t)max_records);
   for (uint64_t i = cl_global_id.x; i < records; i += threads) {
      if (pointers[2 * i + 1] != 1ul)
         continue;
      uint64_t offset = pointers[2 * i] - 4ul;
      global const uint8_t *record = (global const uint8_t *)tlas + offset;
      uint64_t blas = *(global const uint64_t *)(record + 88);
      if (blas && *(global const uint64_t *)(uintptr_t)(blas + LIBAGX_GEN1_AS_BLAS_OMM_OFFSET)) {
         *(global uint32_t *)((global uint8_t *)tlas + LIBAGX_GEN1_AS_TLAS_OMM_OFFSET) = 1u;
      }
   }
}
