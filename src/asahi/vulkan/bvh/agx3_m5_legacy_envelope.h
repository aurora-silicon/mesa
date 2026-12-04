/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#ifndef AGX3_M5_LEGACY_ENVELOPE_H
#define AGX3_M5_LEGACY_ENVELOPE_H

#include "agx3_m5_legacy_scale.h"
#include "../../libagx/m5_as_metadata.h"

TYPE(libagx_m5_as_metadata, 8);

void
envelope_store32(uint64_t address, uint value)
{
   DEREF(REF(uint32_t)(address)) = value;
}

void
envelope_store64(uint64_t address, uint64_t value)
{
   envelope_store32(address, uint(value));
   envelope_store32(address + 4ul, uint(value >> 32));
}

uint
write_m5_envelope(hk_agx3_envelope_job job, libagx_m5_as_metadata metadata)
{
   if (job.primitive_count == 0 &&
       job.opaque_build_word == HK_AGX3_PLAN_EMPTY) {
      if (job.output_bvh == 0 || (job.output_bvh & 1023ul) != 0 ||
          job.output_bvh > (1ul << 48) - LIBAGX_M5_AS_EMPTY_IMAGE_BYTES -
                              LIBAGX_M5_AS_METADATA_BYTES) {
         return HK_AGX3_LEAF_RANGE;
      }
      for (uint i = 0; i < 32; ++i)
         envelope_store32(job.output_bvh + 64ul + uint64_t(i) * 4ul,
                          i >= 4 && i < 10 ? 0x7fc00000u : 0u);
      DEREF(REF(libagx_m5_as_metadata)(job.output_bvh +
         LIBAGX_M5_AS_EMPTY_IMAGE_BYTES)) = metadata;
      return HK_AGX3_LEAF_SUCCESS;
   }
   uint64_t tail = uint64_t(job.end_slot) * 64ul;
   bool instances = job.geometry_type == VK_GEOMETRY_TYPE_INSTANCES_KHR;
   bool aabbs = job.geometry_type == VK_GEOMETRY_TYPE_AABBS_KHR;
   uint64_t transform_offset = tail;
   uint64_t pointer_offset = tail + 64ul * uint64_t(job.leaf_bound);
   uint64_t descriptor_offset = instances
      ? pointer_offset + 16ul * uint64_t(job.leaf_bound) : tail;
   uint64_t size = descriptor_offset + 184ul;
   uint status = 0;
   if (job.end_slot < 3 || job.primitive_count == 0 || job.node_count == 0 ||
       job.depth == 0)
      status |= HK_AGX3_LEAF_INVALID_COUNT;
   if (job.output_bvh == 0 || (job.output_bvh & 63ul) != 0 ||
       job.output_bvh >= (1ul << 48) ||
       size + LIBAGX_M5_AS_METADATA_BYTES > (1ul << 48) - job.output_bvh)
      status |= HK_AGX3_LEAF_RANGE;
   vec3 lo = DEREF(job.bounds).aabb.min, hi = DEREF(job.bounds).aabb.max;
   for (uint a = 0; a < 3; ++a) {
      if (isnan(lo[a]) || isinf(lo[a]) || isnan(hi[a]) || isinf(hi[a]))
         status |= HK_AGX3_LEAF_NONFINITE;
      if (lo[a] > hi[a])
         status |= HK_AGX3_LEAF_RANGE;
   }
   uint inverse_bits = m5_envelope_scale(lo, hi);
   if (inverse_bits == 0x7f800000u)
      status |= HK_AGX3_LEAF_RANGE;
   if (status != 0)
      return status;
   uint64_t h = job.output_bvh + 64ul;
   for (uint i = 0; i < 32; ++i)
      envelope_store32(h + uint64_t(i) * 4ul, 0);
   envelope_store64(h, (instances ? 0x080000008000f032ul : 0x080000002000f032ul) |
               (3ul << 24));
   envelope_store64(h + 8ul, size);
   for (uint a = 0; a < 3; ++a) {
      envelope_store32(h + 16ul + uint64_t(a) * 4ul, floatBitsToUint(lo[a]));
      envelope_store32(h + 28ul + uint64_t(a) * 4ul, floatBitsToUint(hi[a]));
   }
   for (uint i = 40; i <= 88; i += 8) {
      uint64_t offset = tail;
      if (instances)
         offset = (i == 48 || i == 56) ? descriptor_offset :
                  i == 64 ? pointer_offset : transform_offset;
      envelope_store64(h + uint64_t(i), i == 80 ? job.output_bvh : offset);
   }
   envelope_store32(h + 96ul, 1);
   envelope_store32(h + 112ul, job.resource_id != 0 ? job.resource_id : 1);
   envelope_store32(h + 120ul, instances ? 0x41d00000u : job.opaque_build_word);
   envelope_store32(h + 124ul, 0x01000000);

   uint descriptor[46] =
      uint[46](job.primitive_count, job.primitive_count, 0, 0, job.node_count,
               job.depth, 1, 0, 1, 0, 0, 0, 0, 0x3f800000, 0, 0, 2, 1, 0, 0, 2,
               10, 0, 0, 0, 0, 0, inverse_bits, 0x01000000, 0x01000000,
               0x00000101, 0x00010000, 0x00010000, 0x00ff0001, 0x02000000,
               0x01000005, 0x03000000, 1, 0, 0x3f800000, 0, 0, 0, 0, 0, 0);
   if (aabbs) {
      /* Descriptor words 16 and 20 select the native geometry class: 4 = AABB,
       * 8 = instance, 0/2/10 = triangle. Remaining words keep the triangle
       * template (not independently verified for AABB descriptors).
       */
      descriptor[16] = 4;
      descriptor[20] = 4;
   }
   if (instances) {
      const uint template_words[46] = uint[46](
         0,0,0,0,0,0,0,0,1,0,0,0,0,0x3f800000,0,0,
         8,0,0,0,8,18,0,6,1,1,1,0,0x01000000,0,0x100,0x10000,
         0x10000,0x00ff0001,0x02000000,5,0x03000002,1,0,0x3f800000,
         0,0,0,0,0,0);
      for (uint i = 0; i < 46; ++i)
         descriptor[i] = template_words[i];
      descriptor[0] = job.primitive_count;
      descriptor[3] = job.primitive_count;
      descriptor[4] = job.node_count;
      descriptor[5] = job.depth;
      descriptor[7] = job.primitive_count;
      descriptor[27] = inverse_bits;
   }
   for (uint i = 0; i < 46; ++i)
      envelope_store32(job.output_bvh + descriptor_offset + uint64_t(i) * 4ul, descriptor[i]);
   DEREF(REF(libagx_m5_as_metadata)(job.output_bvh + size)) = metadata;
   return HK_AGX3_LEAF_SUCCESS;
}

#endif
