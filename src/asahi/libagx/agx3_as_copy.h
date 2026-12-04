/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#ifndef LIBAGX_AGX3_AS_COPY_H
#define LIBAGX_AGX3_AS_COPY_H

#include "compiler/libcl/libcl.h"
#include "m5_as_metadata.h"

#ifndef __OPENCL_VERSION__
#include <stdbool.h>
#include <string.h>
#endif

#define AGX3_AS_SERIAL_WORDS       7
#define AGX3_AS_SLACK              1023
#define AGX3_AS_COPY_CHUNK_BYTES   64
#define AGX3_AS_COPY_GROUP_SIZE    64
#define AGX3_AS_COPY_DIRECT_BYTES  (64 * 1024)
#define AGX3_AS_COPY_MAX_THREADS   (64 * 1024)

/* Indirect dispatch packet for native M5 AS copies. grid[0..2] sits at offset 0
 * (VkDispatchIndirectCommand ABI) followed by the checked span bounds computed
 * once by setup so every copy invocation avoids re-reading header and trailing
 * metadata. */
struct libagx_agx3_as_copy_indirect_packet {
   uint32_t grid[3];
   uint32_t relocate;
   uint64_t img_meta_bytes;
   uint64_t retained_offset;
   uint64_t retained_bytes;
   uint64_t pad;
};
static_assert(sizeof(struct libagx_agx3_as_copy_indirect_packet) == 48,
              "indirect AS copy packet must be 16-byte aligned");

struct libagx_agx3_as_copy_setup_entry {
   DEVICE(struct libagx_agx3_as_copy_indirect_packet) packet;
   DEVICE(const uint64_t) src;
   uint64_t img_limit;
   uint64_t base_limit;
};
static_assert(sizeof(struct libagx_agx3_as_copy_setup_entry) == 32,
              "batched AS copy setup entry must match device layout");

static inline uint64_t
agx3_as_bytes(GLOBAL const uint64_t *image)
{
   return image[9] ? image[9] : LIBAGX_M5_AS_EMPTY_IMAGE_BYTES;
}

static inline uint64_t
agx3_as_image_and_meta_bytes(GLOBAL const uint64_t *image, uint64_t img_limit)
{
   if (img_limit < 10 * sizeof(uint64_t))
      return 0;

   const uint64_t bytes = agx3_as_bytes(image);
   return MIN2(bytes + LIBAGX_M5_AS_METADATA_BYTES, img_limit);
}

static inline struct libagx_m5_as_metadata
agx3_as_metadata_checked(GLOBAL const uint64_t *image, uint64_t img_limit)
{
   struct libagx_m5_as_metadata zero = {0, 0};
   if (img_limit < 10 * sizeof(uint64_t))
      return zero;

   const uint64_t bytes = agx3_as_bytes(image);
   if ((bytes & 7) || bytes > img_limit ||
       img_limit - bytes < LIBAGX_M5_AS_METADATA_BYTES)
      return zero;

   return *(GLOBAL const struct libagx_m5_as_metadata *)(image + bytes / 8);
}

static inline uint64_t
agx3_as_retained_clamped(struct libagx_m5_as_metadata meta, uint64_t base_limit)
{
   if (!meta.retained_bytes || (meta.retained_offset & 7) ||
       meta.retained_offset > base_limit)
      return 0;

   return MIN2(meta.retained_bytes, base_limit - meta.retained_offset);
}

static inline uint32_t
agx3_as_copy_threads(uint64_t bytes)
{
   const uint64_t chunks = bytes / AGX3_AS_COPY_CHUNK_BYTES +
                           (bytes % AGX3_AS_COPY_CHUNK_BYTES != 0);
   return MIN2(chunks, (uint64_t)AGX3_AS_COPY_MAX_THREADS);
}

static inline void
agx3_as_copy_grid(GLOBAL uint32_t *grid, uint64_t bytes)
{
   grid[0] = (agx3_as_copy_threads(bytes) + AGX3_AS_COPY_GROUP_SIZE - 1) /
             AGX3_AS_COPY_GROUP_SIZE;
   grid[1] = grid[2] = 1;
}

static inline void
agx3_as_copy_fill_packet(GLOBAL struct libagx_agx3_as_copy_indirect_packet *pkt,
                         GLOBAL const uint64_t *image, uint64_t img_limit,
                         uint64_t base_limit, uint64_t handles)
{
   const uint64_t img_meta = agx3_as_image_and_meta_bytes(image, img_limit);
   const struct libagx_m5_as_metadata meta =
      agx3_as_metadata_checked(image, img_limit);
   const uint64_t ret = agx3_as_retained_clamped(meta, base_limit);
   const uint64_t work_bytes =
      MAX2(MAX2(img_meta, ret), handles * (uint64_t)AGX3_AS_COPY_CHUNK_BYTES);
   agx3_as_copy_grid(pkt->grid, work_bytes);
   pkt->relocate = (img_limit >= 10 * sizeof(uint64_t) && image[9] != 0) ? 1u : 0u;
   pkt->img_meta_bytes = img_meta;
   pkt->retained_offset = meta.retained_offset;
   pkt->retained_bytes = ret;
   pkt->pad = 0;
}

static inline void
agx3_as_copy_chunk(GLOBAL uint64_t *dst, GLOBAL const uint64_t *src,
                   uint64_t offset, uint64_t bytes, uint32_t dst_id,
                   bool relocate, bool aligned16)
{
   const uint64_t end =
      offset + MIN2(bytes - offset, (uint64_t)AGX3_AS_COPY_CHUNK_BYTES);
   const uintptr_t dst_addr = (uintptr_t)dst;
   const uint64_t base_at = 18 * sizeof(uint64_t); /* 144 */
   const uint64_t id_at = 22 * sizeof(uint64_t);   /* 176 */

   /* Both relocation fields (144 and 176) lie within the single 64-byte chunk
    * at offset 128. Every other full aligned chunk copies as a 4x uint4 burst
    * with no per-word branching. */
   if (end - offset == AGX3_AS_COPY_CHUNK_BYTES && aligned16 &&
       (!relocate || offset != 128)) {
#ifdef __OPENCL_VERSION__
      global const uint4 *in4 =
         (global const uint4 *)((global const uint8_t *)src + offset);
      global uint4 *out4 =
         (global uint4 *)((global uint8_t *)dst + offset);
      uint4 v0 = in4[0];
      uint4 v1 = in4[1];
      uint4 v2 = in4[2];
      uint4 v3 = in4[3];
      out4[0] = v0;
      out4[1] = v1;
      out4[2] = v2;
      out4[3] = v3;
#else
      memcpy((uint8_t *)dst + offset, (const uint8_t *)src + offset,
             AGX3_AS_COPY_CHUNK_BYTES);
#endif
      return;
   }

   for (uint64_t word = offset; word < end; word += 8) {
      if (end - word >= 8) {
         uint64_t value = src[word / 8];
         if (relocate && word == base_at)
            value = dst_addr;
         else if (relocate && word == id_at)
            value = (value & UINT64_C(0xffffffff00000000)) | dst_id;
         dst[word / 8] = value;
      } else {
         GLOBAL uint8_t *out = (GLOBAL uint8_t *)dst;
         GLOBAL const uint8_t *in = (GLOBAL const uint8_t *)src;
         for (uint32_t b = 0; b < end - word; ++b) {
            if (relocate && word == base_at)
               out[word + b] = (uint64_t)dst_addr >> (8 * b);
            else if (relocate && word == id_at && b < 4)
               out[word + b] = dst_id >> (8 * b);
            else
               out[word + b] = in[word + b];
         }
      }
   }
}

static inline void
agx3_as_copy_span(GLOBAL uint64_t *dst, GLOBAL const uint64_t *src,
                  uint32_t thread, uint64_t bytes, uint32_t dst_id,
                  bool relocate)
{
   const bool aligned16 = !(((uintptr_t)dst | (uintptr_t)src) & 15);
   const uint64_t stride =
      (uint64_t)AGX3_AS_COPY_MAX_THREADS * AGX3_AS_COPY_CHUNK_BYTES;
   for (uint64_t offset = (uint64_t)thread * AGX3_AS_COPY_CHUNK_BYTES;
        offset < bytes; offset += stride)
      agx3_as_copy_chunk(dst, src, offset, bytes, dst_id, relocate, aligned16);
}

#endif
