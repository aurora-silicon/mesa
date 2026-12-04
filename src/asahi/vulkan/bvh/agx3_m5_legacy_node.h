/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#ifndef AGX3_M5_LEGACY_NODE_H
#define AGX3_M5_LEGACY_NODE_H

#include "../../libagx/m5_as_metadata.h"

bool
finite(float x)
{
   return !isnan(x) && !isinf(x);
}
float
origin_down(float x)
{
   uint bits = floatBitsToUint(x);
   uint upper_bits = bits >> 16;
   if ((bits & 0x80000000u) != 0 && (bits & 65535u) != 0)
      ++upper_bits;
   return uintBitsToFloat(upper_bits << 16);
}

float
step(uint exponent)
{
   return uintBitsToFloat(exponent << 23);
}

bool
fit_root(vec3 lo, vec3 hi, out vec3 base, out uvec3 exponent)
{
   for (uint a = 0; a < 3; ++a) {
      base[a] = origin_down(lo[a]);
      precise float extent = hi[a] - base[a];
      if (!finite(base[a]) || !finite(extent))
         return false;
      precise float unit = extent / 127.0;
      uint bits = floatBitsToUint(unit);
      uint e = (bits >> 23) & 255u;
      if (e != 0 && (bits & 0x7fffffu) != 0)
         ++e;
      e = max(e, 1u);
      while (e < 255u && ceil(extent / step(e)) > 127.0)
         ++e;
      if (e == 255u)
         return false;
      exponent[a] = e;
   }
   return true;
}

/* Stores go through these helpers: glslang's precise propagation runs out
 * of memory on buffer-reference stores written out in main(). */
void
store32(uint64_t address, uint value)
{
   DEREF(REF(uint32_t)(address)) = value;
}

void
store_word64(uint64_t address, uint64_t value)
{
   DEREF(REF(uint64_t)(address)) = value;
}

void
store128(uint64_t address, uvec4 value)
{
   DEREF(REF(uvec4)(address)) = value;
}

/* Root word t of a node with `count` children: its header bits, then the
 * bounds of child t (lo, hi) quantized against the node's base and
 * exponent. Clears `ok` when the bounds do not fit. */
uint64_t
root_word(uint t, uint count, uint kind, uint triangle_type0, uint child_slot,
          vec3 base, uvec3 exponent, vec3 lo, vec3 hi, inout bool ok)
{
   bool leaf = kind == HK_AGX3_NODE_LEAF, instances = kind == HK_AGX3_NODE_INSTANCES;
   bool aabbs = kind == HK_AGX3_NODE_AABBS;
   uint capacity = min(count, 4u);
   uint64_t word = uint64_t(0);
   /* Word0 bits 5..7 select record stride (class 5 = 64B triangle, class 7 =
    * 128B instance, class 4 = 48B AABB). Non-QTB leaves have slot capacity 0
    * and must use indexed lane mode (bit 0); count mode rejects capacity 0
    * and breaks multi-AABB clusters. */
   if (t == 0)
      word = uint64_t((instances ? 0xe1u : aabbs ? 0x81u : 0xa0u) |
                      (leaf ? capacity << 1 : 0u) | (exponent.x << 8));
   else if (t <= 3)
      word = uint64_t(floatBitsToUint(base[t - 1u]) >> 16);
   else if (t == 4)
      word = uint64_t((exponent.y << 8) | exponent.z);
   else if (t == 5)
      word = uint64_t(child_slot >> 16);
   else if (t == 6)
      word = uint64_t(child_slot & 65535u);
   /* Leaf type 24 is the AABB record marker; bits 6..7 (0xc0) match
    * triangle roots, and QTB-only bit 14 stays clear. */
   else
      word = instances ? uint64_t(0x1a00u | (count == 8u ? 0x3fu : count << 3))
             : aabbs ? uint64_t(0x18c0u | (count == 8u ? 0x3fu : count << 3))
             : leaf ? uint64_t(0x40c0u | (triangle_type0 << 8) |
                                       (count == 8u ? 0x3fu : count << 3))
                    : uint64_t(0x1f00u | (count == 8u ? 0u : count));
   if (t < count) {
      const uint shifts[6] = uint[6](57, 50, 43, 36, 29, 22);
      if (leaf || instances || aabbs)
         word |= uint64_t((t << 16) | (1u << 20));
      for (uint a = 0; a < 3; ++a) {
         float s = step(exponent[a]);
         uint qlo = uint(clamp(floor((lo[a] - base[a]) / s), 0.0, 127.0));
         uint qhi = uint(clamp(ceil((hi[a] - base[a]) / s), 0.0, 127.0));
         precise float rlo = base[a] + float(qlo) * s;
         precise float rhi = base[a] + float(qhi) * s;
         while (rlo > lo[a] && qlo > 0u) {
            --qlo;
            rlo = base[a] + float(qlo) * s;
         }
         while (rhi < hi[a] && qhi < 127u) {
            ++qhi;
            rhi = base[a] + float(qhi) * s;
         }
         if (rlo > lo[a] || rhi < hi[a])
            ok = false;
         word |= uint64_t(qlo) << shifts[a];
         word |= uint64_t(qhi) << shifts[a + 3];
      }
   }
   return word;
}

mat3x4
invert_affine(mat3x4 otw)
{
   vec3 r0 = vec3(otw[0][0], otw[0][1], otw[0][2]);
   vec3 r1 = vec3(otw[1][0], otw[1][1], otw[1][2]);
   vec3 r2 = vec3(otw[2][0], otw[2][1], otw[2][2]);
   vec3 t = vec3(otw[0][3], otw[1][3], otw[2][3]);

   vec3 c0 = cross(r1, r2);
   vec3 c1 = cross(r2, r0);
   vec3 c2 = cross(r0, r1);

   float det = dot(r0, c0);
   /* A singular instance transform is undefined behaviour in Vulkan.  Fall
    * back to something finite so the traversal cannot fault on a NaN
    * address computation. */
   float inv_det = det == 0.0 ? 0.0 : 1.0 / det;

   /* Rows of R^-1 are the columns of the cofactor matrix, scaled. */
   vec3 i0 = vec3(c0.x, c1.x, c2.x) * inv_det;
   vec3 i1 = vec3(c0.y, c1.y, c2.y) * inv_det;
   vec3 i2 = vec3(c0.z, c1.z, c2.z) * inv_det;

   mat3x4 wto;
   wto[0] = vec4(i0, -dot(i0, t));
   wto[1] = vec4(i1, -dot(i1, t));
   wto[2] = vec4(i2, -dot(i2, t));
   return wto;
}

/* An instance's native record, its transform and its pointer pair, each
 * written as whole 16-byte words: every one starts 16-byte aligned (the
 * image is 1 KiB aligned; the transform table starts at a slot boundary;
 * records are 128 bytes apart, transforms 64, and pointers 16). */
void
encode_instance(hk_agx3_leaf_job job, uint lane, uint64_t transforms,
                uint64_t pointers)
{
   REF(vk_ir_instance_node) src = REF(vk_ir_instance_node)(
      OFFSET(job.intermediate_bvh, job.triangle_offsets[lane]));
   /* The IR keeps the application's reference (VK_BVH_AS_ADDRESS). */
   uint64_t reference = DEREF(src).base_ptr;
   uint64_t blas = LIBAGX_M5_AS_IMAGE_ADDRESS(reference);
   uint64_t record_offset = uint64_t(job.child_slot + 2u * lane) * 64ul;
   uint64_t record = job.output_bvh + record_offset;
   uint index = DEREF(src).instance_id;
   uint64_t transform = transforms + uint64_t(index) * 64ul;
   uint custom_and_mask = DEREF(src).custom_instance_and_mask;
   uint sbt = DEREF(src).sbt_offset_and_flags;
   mat3x4 otw = DEREF(src).otw_matrix;
   mat3x4 wto = invert_affine(otw);
   /* Both matrices go out a column at a time: word 3 * c + r of 12. */
   uint w[12], t[12];
   for (uint c = 0; c < 4; ++c)
      for (uint r = 0; r < 3; ++r) {
         w[c * 3u + r] = floatBitsToUint(wto[r][c]);
         t[c * 3u + r] = floatBitsToUint(otw[r][c]);
      }
   uint bounds[6];
   for (uint i = 0; i < 6; ++i)
      bounds[i] = blas != 0ul
                     ? DEREF(REF(uint32_t)(blas + 80ul + uint64_t(i) * 4ul))
                     : 0u;
   /* An ALLOW_UPDATE TLAS can retain an instance whose BLAS is empty (ready
    * word at +160 is zero, AS ID at +176 is zero). Make it unhittable with
    * mask 0 so hardware traversal never enters AS ID 0 until an update gives
    * it a non-empty BLAS. */
   uint blas_ready = blas != 0ul ? DEREF(REF(uint32_t)(blas + 160ul)) : 0u;
   uint blas_id = blas_ready != 0u ? DEREF(REF(uint32_t)(blas + 176ul)) : 0u;
   uint inst_mask = blas_id != 0u ? (custom_and_mask >> 24) : 0u;
   uvec2 blas_words = unpackUint2x32(blas);
   uvec2 relative = unpackUint2x32(transform - record_offset);
   store128(record, uvec4(26u, blas_id, sbt >> 24, inst_mask));
   store128(record + 16ul, uvec4(w[0], w[1], w[2], w[3]));
   store128(record + 32ul, uvec4(w[4], w[5], w[6], w[7]));
   store128(record + 48ul, uvec4(w[8], w[9], w[10], w[11]));
   store128(record + 64ul, uvec4(bounds[0], bounds[1], bounds[2], bounds[3]));
   store128(record + 80ul, uvec4(bounds[4], bounds[5], blas_words.x, blas_words.y));
   /* Native ray-tracing hardware reads user_instance_id from this independent
    * 32-bit field, at 100; Vulkan-only metadata lives outside the native
    * 128-byte instance record. */
   store128(record + 96ul, uvec4(custom_and_mask & 0xffffffu, index,
                                 relative.x, relative.y));
   store128(record + 112ul, uvec4(0u));
   /* The transform, then the instance's SBT word at 48 and the application's
    * reference at LIBAGX_M5_AS_TRANSFORM_REFERENCE_B (56). */
   uint64_t transform_address = job.output_bvh + transform;
   store128(transform_address, uvec4(t[0], t[1], t[2], t[3]));
   store128(transform_address + 16ul, uvec4(t[4], t[5], t[6], t[7]));
   store128(transform_address + 32ul, uvec4(t[8], t[9], t[10], t[11]));
   uvec2 reference_words = unpackUint2x32(reference);
   store128(transform_address + 48ul,
            uvec4(sbt, 0u, reference_words.x, reference_words.y));
   uvec2 pointer = unpackUint2x32(record_offset + 4ul);
   store128(job.output_bvh + pointers + 16ul * uint64_t(index),
            uvec4(pointer.x, pointer.y, 1u, 0u));
}

#endif
