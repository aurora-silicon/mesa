/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#ifndef LIBAGX_OMM_H
#define LIBAGX_OMM_H

#ifndef __OPENCL_VERSION__
#include <stdbool.h>
#endif
#include <stdint.h>

/* Opacity micromap in-memory format shared by VK_EXT_opacity_micromap and
 * VK_KHR_opacity_micromap (VK_ACCELERATION_STRUCTURE_TYPE_OPACITY_MICROMAP_KHR).
 *
 * Layout:
 *   [0 .. 63]                    struct libagx_omm_header
 *   [64 .. 64 + 8*N - 1]         struct libagx_omm_packed_triangle[N]
 *   [data_offset .. total_bytes] 4-byte-aligned packed opacity bit data
 *
 * Magic low byte is 0x4b, which cannot collide with any Gen1 BVH root slot
 * marker (0xa0..0xa8 even, 0xe1, or 0x00 for empty AS). This lets GENERIC_KHR
 * acceleration structures holding an OMM self-identify on the GPU.
 */
#define LIBAGX_OMM_MAGIC 0x4d4d4f4bu
#define LIBAGX_OMM_VERSION 1u
#define LIBAGX_OMM_MAX_SUBDIV 12u
#define LIBAGX_OMM_MAX_TRIANGLES ((1u << 29) - 1u)
#define LIBAGX_OMM_HEADER_BYTES 64u
#define LIBAGX_OMM_ALIGNMENT 256u
#define LIBAGX_OMM_BUILD_BLOCK_SIZE 256u
#define LIBAGX_OMM_COPY_MAX_THREADS 65536u
#define LIBAGX_OMM_SERIAL_HEADER_BYTES 56u

#define LIBAGX_OMM_SERIAL_FORMAT_UUID_BYTES \
   {0x6f,0x6d,0x6d,0x2d,0x61,0x75,0x72,0x6f, \
    0x72,0x61,0x2d,0x67,0x31,0x37,0x70,0x01}

/* VkOpacityMicromapFormatKHR / EXT values */
#define LIBAGX_OMM_FORMAT_2_STATE 1u
#define LIBAGX_OMM_FORMAT_4_STATE 2u

struct libagx_omm_header {
   uint32_t magic;
   uint32_t version;
   uint32_t triangle_count;
   uint32_t build_flags;
   uint64_t data_offset;
   uint64_t data_bytes;
   uint64_t total_bytes;
   uint32_t reserved[6];
};

/* Binary-identical to VkMicromapTriangleEXT / VkMicromapTriangleKHR (input
 * byte offset in the application's data buffer). */
struct libagx_omm_triangle {
   uint32_t data_offset;
   uint16_t subdivision_level;
   uint16_t format;
};

/* Packed OMM triangle descriptor stored in dst + 64. word_offset is in 4-byte
 * words relative to dst + hdr->data_offset (covering up to 16 GiB of packed
 * opacity payload without 32-bit wrap on large level-12 4-state OMMs). */
struct libagx_omm_packed_triangle {
   uint32_t word_offset;
   uint16_t subdivision_level;
   uint16_t format;
};

/* BLAS OMM sidecar table stored after the BLAS image+retained data.
 * Its relative byte offset from the BLAS base is stored at *(uint64_t *)(blas + 168)
 * (Gen1 header word 21). Zero means the BLAS has no OMM attachments.
 *
 * TLAS flag: *(uint32_t *)(tlas + 164) is non-zero if any live instance in the
 * TLAS references a BLAS with *(uint64_t *)(blas + 168) != 0.
 */
#define LIBAGX_BLAS_OMM_MAGIC 0x4d4d4f42u
#define LIBAGX_BLAS_OMM_HEADER_BYTES 16u
#define LIBAGX_GEN1_AS_TLAS_OMM_OFFSET 164u
#define LIBAGX_GEN1_AS_BLAS_OMM_OFFSET 168u
#define LIBAGX_GEN1_AS_BLAS_OMM_WORD 21u

#define LIBAGX_BLAS_OMM_FLAG_HAS_OMM      (1u << 0)
#define LIBAGX_BLAS_OMM_FLAG_DIRECT_INDEX (1u << 1)
#define LIBAGX_BLAS_OMM_FLAG_GEOM_OPAQUE  (1u << 2)

/* Normalized index type encoding for libagx_blas_omm_build_geom. */
#define LIBAGX_OMM_INDEX_NONE 0u
#define LIBAGX_OMM_INDEX_U8   1u
#define LIBAGX_OMM_INDEX_U16  2u
#define LIBAGX_OMM_INDEX_U32  3u

struct libagx_blas_omm_header {
   uint32_t magic;
   uint32_t geom_count;
   uint64_t total_bytes;
};

/* Per-geometry descriptor in the BLAS OMM sidecar table (32 bytes). */
struct libagx_blas_omm_geom_desc {
   uint64_t omm_va;
   uint64_t indices_offset; /* relative to BLAS OMM table start; 0 if direct/no OMM */
   uint32_t base_triangle;
   uint32_t prim_count;
   uint32_t flags;
   uint32_t reserved;
};

/* CPU-uploaded build input per BLAS geometry for libagx_omm_build_blas_table. */
struct libagx_blas_omm_build_geom {
   uint64_t omm_va;
   uint64_t index_buffer;
   uint64_t index_stride;
   uint64_t indices_offset;
   uint64_t indexed_prim_end;
   uint32_t base_triangle;
   uint32_t prim_count;
   uint32_t index_type;
   uint32_t flags;
};

static inline uint64_t
libagx_omm_align_up(uint64_t v, uint64_t align)
{
   return (v + align - 1u) & ~(align - 1u);
}

static inline uint32_t
libagx_omm_tri_raw_bytes(uint32_t subdiv_level, uint32_t format)
{
   uint32_t level = subdiv_level > LIBAGX_OMM_MAX_SUBDIV ? LIBAGX_OMM_MAX_SUBDIV : subdiv_level;
   uint32_t bits_per_subtri = (format == LIBAGX_OMM_FORMAT_4_STATE) ? 2u : 1u;
   uint32_t bits = bits_per_subtri << (2u * level);
   return (bits + 7u) >> 3;
}

static inline uint32_t
libagx_omm_tri_stored_bytes(uint32_t subdiv_level, uint32_t format)
{
   return (libagx_omm_tri_raw_bytes(subdiv_level, format) + 3u) & ~3u;
}

static inline uint64_t
libagx_omm_data_offset(uint32_t triangle_count)
{
   return libagx_omm_align_up(
      (uint64_t)LIBAGX_OMM_HEADER_BYTES + (uint64_t)triangle_count * 8u, 16u);
}

#endif
