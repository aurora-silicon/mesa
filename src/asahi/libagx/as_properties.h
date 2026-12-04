/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include "compiler/libcl/libcl.h"
#include "m5_as_metadata.h"

#ifndef __OPENCL_VERSION__
#include "util/u_atomic.h"
#endif

#define AGX3_AS_PROP_SERIAL_WORDS  7
#define AGX3_AS_PROP_SLACK         1023

struct libagx_agx3_as_property {
   DEVICE(uint64_t) image;
   DEVICE(uint64_t) report;
   DEVICE(uint32_t) available;
};
static_assert(sizeof(struct libagx_agx3_as_property) == 24,
              "AS property entry must match the device layout");

static inline void
libagx_agx3_write_as_property(CONST struct libagx_agx3_as_property *entries,
                              uint32_t i, uint32_t count, uint32_t kind)
{
   if (i >= count)
      return;

   GLOBAL const uint64_t *image =
      (GLOBAL const uint64_t *)(uintptr_t)entries[i].image;
   GLOBAL uint64_t *report = (GLOBAL uint64_t *)(uintptr_t)entries[i].report;
   GLOBAL uint32_t *available =
      (GLOBAL uint32_t *)(uintptr_t)entries[i].available;

   uint32_t handles = 0;
   if (image[9] && ((image[8] >> 24) & 0xff) == 0x83)
      handles = (uint32_t)((image[14] - image[16]) / 16);

   if (kind == 2) {
      *report = handles;
   } else {
      uint64_t bytes = image[9] ? image[9] : LIBAGX_M5_AS_EMPTY_IMAGE_BYTES;
      struct libagx_m5_as_metadata metadata =
         *(GLOBAL const struct libagx_m5_as_metadata *)(image + bytes / 8);
      uint64_t img_meta = bytes + LIBAGX_M5_AS_METADATA_BYTES;
      if (kind == 1) {
         *report = (AGX3_AS_PROP_SERIAL_WORDS + (uint64_t)handles) * 8 +
                   img_meta + metadata.retained_bytes;
      } else {
         uint64_t a = img_meta + AGX3_AS_PROP_SLACK;
         uint64_t b = metadata.retained_offset + metadata.retained_bytes;
         *report = a > b ? a : b;
      }
   }

#ifdef __OPENCL_VERSION__
   atomic_store_explicit((volatile global atomic_uint *)available,
                         1u, memory_order_release, memory_scope_device);
#else
   p_atomic_set(available, 1u);
#endif
}
