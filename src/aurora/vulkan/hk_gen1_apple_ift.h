/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include "aurora/compiler/agx3_rt_gen1_aabb.h"
#include "aurora/compiler/agx3_rt_gen1_clique.h"
#include "aurora/compiler/agx3_rt_gen1_default.h"
#include "aurora/compiler/agx3_rt_gen1_instance_push.h"
#include "aurora/compiler/agx3_rt_gen1_runtime_tables.h"
#include "aurora/compiler/agx3_rt_gen1_triangle.h"
#include <string.h>

/* A second 16 KiB intersection table for Apple's GEN1 compute ABI. Keep
 * Vulkan's programs and entry addresses intact. Each generated entry lives
 * in a 16 KiB mapping of its own and uses at most 512 bytes. Put a second
 * entry and its aligned body after it, sharing the original constants and
 * register assignments. No new fixed VA bindings are needed. */
static bool
hk_gen1_apple_ift(uint8_t *code, const uint64_t rows[][3], uint8_t *tables)
{
   const unsigned entry = AGX3_RT_GEN1_ENTRY_MAX_SIZE;
   const unsigned body = 2 * entry;
   const unsigned capacity = AGX3_RT_GEN1_RUNTIME_MAP_BYTES - body;
   const unsigned slots[] = {
      AGX3B_RT_GEN1_COMPACT_TRIANGLE_SLOT, AGX3B_RT_GEN1_COMPACT_INSTANCE_PUSH_SLOT,
      147, /* compact instance restore */
      AGX3_RT_GEN1_TRIANGLE_SLOT, AGX3_RT_GEN1_AABB_SLOT,
      AGX3_RT_GEN1_INSTANCE_PUSH_SLOT,
      190, 197, /* queue check, instance restore */
   };
   uint8_t *ift = tables + AGX3_RT_GEN1_IFT_BYTES;
   memcpy(ift, tables, AGX3_RT_GEN1_IFT_BYTES);
   for (unsigned i = 0; i < sizeof(slots) / sizeof(slots[0]); ++i) {
      const unsigned slot = slots[i];
      const uint64_t *map = rows[slot * 3 + 2];
      uint8_t *base = code + map[0];
      size_t len;
      if (map[1] != AGX3_RT_GEN1_RUNTIME_MAP_BYTES ||
          !agx3_rt_gen1_runtime_entry_at(slot, map[2] + body, base + entry, &len) ||
          len > entry)
         return false;

      bool ok;
      switch (slot) {
      case AGX3B_RT_GEN1_COMPACT_TRIANGLE_SLOT:
      case AGX3_RT_GEN1_TRIANGLE_SLOT:
         ok = agx3_rt_gen1_apple_triangle_body_generate(
            slot == AGX3B_RT_GEN1_COMPACT_TRIANGLE_SLOT, false, base + body, capacity, &len);
         break;
      case AGX3B_RT_GEN1_COMPACT_INSTANCE_PUSH_SLOT:
      case AGX3_RT_GEN1_INSTANCE_PUSH_SLOT:
         ok = agx3_rt_gen1_apple_instance_push_body_generate(
            slot == AGX3B_RT_GEN1_COMPACT_INSTANCE_PUSH_SLOT, base + body, capacity, &len);
         break;
      case AGX3_RT_GEN1_AABB_SLOT:
         ok = agx3_rt_gen1_apple_aabb_body_generate(base + body, capacity, &len);
         break;
      default:
         ok = agx3_rt_gen1_apple_clique_body_generate(
            slot == 147 ? 197 : slot, slot == 147, base + body, capacity, &len);
         break;
      }
      if (!ok || len > capacity)
         return false;

      bool found = false;
      for (unsigned off = 0; off < AGX3_RT_GEN1_IFT_BYTES; off += 16) {
         uint64_t va;
         memcpy(&va, ift + off, sizeof(va));
         if (va == map[2]) {
            va += entry;
            memcpy(ift + off, &va, sizeof(va));
            found = true;
         }
      }
      if (!found)
         return false;
   }

   /* In each 8-block family the low profile index is 0/1 for primitive/
    * instance intersectors and 5/6 for queries (RIA1/2 intersection_query.next).
    * Borealis emits the instance-capable programs at 1 and 6 only. A primitive
    * intersector needs just the original compact hit fields. Use the unshifted
    * compact table there, so even its last lane fits the 88-byte allocation. */
   const unsigned families[] = {1, 9, 65, 73, 81, 89, 97};
   for (unsigned i = 0; i < sizeof(families) / sizeof(families[0]); ++i) {
      const unsigned first = families[i];
      memcpy(ift + first * 128, tables + (first + 1) * 128, 128);
      memcpy(ift + (first + 5) * 128, ift + (first + 6) * 128, 128);
   }
   /* Position 2 of blocks 1 and 6 is the primitive triangle callback.
    * Use spare space in those slots' entry mappings (5 and 85). Generate
    * the entry with the corresponding instance triangle slot's uniform
    * assignments and constants, leaving both original entries intact. */
   for (unsigned i = 0; i < 2; ++i) {
      const unsigned block = i ? 6 : 1;
      const unsigned source = i ? AGX3_RT_GEN1_TRIANGLE_SLOT :
                                  AGX3B_RT_GEN1_COMPACT_TRIANGLE_SLOT;
      const uint64_t *map = rows[(i ? 85 : 5) * 3 + 2];
      uint8_t *base = code + map[0];
      size_t len;
      if (map[1] != AGX3_RT_GEN1_RUNTIME_MAP_BYTES ||
          !agx3_rt_gen1_runtime_entry_at(source, map[2] + body, base + entry, &len) ||
          len > entry ||
          !agx3_rt_gen1_apple_triangle_body_generate(!i, true, base + body, capacity, &len) ||
          len > capacity)
         return false;
      const uint64_t va = map[2] + entry;
      memcpy(ift + block * 128 + 2 * 16, &va, sizeof(va));
   }
   return true;
}
