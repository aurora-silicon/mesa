/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#ifndef LIBAGX_GEN1_AS_H
#define LIBAGX_GEN1_AS_H

#ifndef VULKAN
#ifndef __OPENCL_VERSION__
#include <stdbool.h>
#endif
#include <stdint.h>
#include "compiler/libcl/libcl.h"
#endif
#include "gen1_as_metadata.h"

/* agx3_envelope.comp publishes these offsets relative to the native root.
 *
 * G17P traversal takes a structure's BVH base from its AS table entry with
 * the low 14 address bits ignored, starts at the base's first 64-byte slot
 * and follows child references that are forward 64-byte slot indices from
 * that base. Place every native image in-place at its Vulkan address rounded
 * up to 16 KiB (LIBAGX_GEN1_AS_IMAGE_ADDRESS) and include LIBAGX_GEN1_AS_SLACK
 * in reported build/compacted/serialized sizes so traversal always enters the
 * root slot directly with zero trampoline hops and zero slot bias.
 */
#define LIBAGX_GEN1_AS_BASE_ALIGNMENT 16384u
#define LIBAGX_GEN1_AS_SLACK          (LIBAGX_GEN1_AS_BASE_ALIGNMENT - 1u)
/* The mask must be 64-bit: `ul` is only 32-bit in a 32-bit C build (the FEX
 * guest driver), where it would clear the top half of the address. GLSL and
 * OpenCL C have a 64-bit `ul` and no 32-bit long.
 */
#if defined(__SIZEOF_LONG__) && __SIZEOF_LONG__ < 8
#define LIBAGX_GEN1_AS_IMAGE_MASK (LIBAGX_GEN1_AS_BASE_ALIGNMENT - 1ull)
#else
#define LIBAGX_GEN1_AS_IMAGE_MASK (LIBAGX_GEN1_AS_BASE_ALIGNMENT - 1ul)
#endif
#define LIBAGX_GEN1_AS_IMAGE_ADDRESS(reference)                                \
   (((reference) + LIBAGX_GEN1_AS_IMAGE_MASK) & ~LIBAGX_GEN1_AS_IMAGE_MASK)

/* Word 11 of an instance record is the bottom-level image that traversal
 * enters. Word 13 is the byte offset from the record to its 64-byte transform
 * entry: the object-to-world matrix, the SBT word at 48 and, at 56, the
 * application's reference, which serialization reports as the instance's
 * bottom-level handle.
 */
#define LIBAGX_GEN1_AS_INSTANCE_IMAGE_WORD     11u
#define LIBAGX_GEN1_AS_INSTANCE_TRANSFORM_WORD 13u
#define LIBAGX_GEN1_AS_TRANSFORM_REFERENCE_B   56u

#define LIBAGX_GEN1_AS_SLOT_BYTES 64u
#define LIBAGX_GEN1_AS_EMPTY_BYTES 192u
#define LIBAGX_GEN1_AS_SIZE_WORD 9u
#define LIBAGX_GEN1_AS_TAIL_WORD 13u
#define LIBAGX_GEN1_AS_POINTER_WORD 16u
#define LIBAGX_GEN1_AS_BASE_WORD 18u
#define LIBAGX_GEN1_AS_ID_WORD 22u

#ifndef VULKAN
/* The most threads that one launch of libagx_gen1_as_copy() gets. How much
 * there is to copy is only known on the GPU, and the acceleration structure
 * object can be far larger: vkd3d-proton creates objects that reach to the end
 * of their buffer. So the launch does not grow with the object. Each thread
 * takes every threads-th piece until the live data ends. This is about what an
 * 18-core GPU holds at once, at 1024 threads per core, and costs next to
 * nothing when there is little to copy.
 */
#define LIBAGX_GEN1_AS_COPY_MAX_THREADS 16384u

/* Node slots (internal, triangle-leaf, AABB-leaf and instance-leaf) start
 * with one of these bytes; QTB, geometry, AABB and instance-record slots
 * start with 0x06, 0x48/0x50, 0x18 and 0x1a. Instance records' second slot
 * starts with a float and is excluded separately. */
static inline bool
libagx_gen1_as_is_node(uint32_t word)
{
   const uint32_t marker = word & 0xffu;
   return (marker >= 0xa0u && marker <= 0xa8u && !(marker & 1u)) ||
          marker == 0xe1u;
}

/* A node's first child slot is split across the low halves of its sixth and
 * seventh 64-bit words (32-bit words 10 and 12). */
static inline uint32_t
libagx_gen1_as_child_slot(uint32_t word10, uint32_t word12)
{
   return ((word10 & 0xffffu) << 16) | (word12 & 0xffffu);
}

#define LIBAGX_GEN1_AS_SERIAL_HEADER_BYTES 56u
#define LIBAGX_GEN1_AS_SERIAL_FORMAT_UUID_BYTES \
   {0x0e,0x8f,0x4b,0x53,0x91,0x1a,0x4c,0x50, \
    0x8a,0xb7,0x61,0x70,0x73,0x00,0x01,0x01}

struct libagx_gen1_as_address {
   uint64_t address;
   uint32_t resource_id;
   uint32_t reserved;
};

static inline GLOBAL uint64_t *
libagx_gen1_as_instance_reference(GLOBAL uint64_t *record)
{
   return (GLOBAL uint64_t *)((GLOBAL uint8_t *)record +
                              record[LIBAGX_GEN1_AS_INSTANCE_TRANSFORM_WORD] +
                              LIBAGX_GEN1_AS_TRANSFORM_REFERENCE_B);
}

/* Points an instance at the bottom-level structure the application
 * references. Returns its 16 KiB-aligned image address.
 */
static inline uint64_t
libagx_gen1_as_relink_instance(GLOBAL uint64_t *record, uint64_t reference)
{
   uint64_t image = LIBAGX_GEN1_AS_IMAGE_ADDRESS(reference);
   *libagx_gen1_as_instance_reference(record) = reference;
   record[LIBAGX_GEN1_AS_INSTANCE_IMAGE_WORD] = image;
   return image;
}

static inline uint64_t
libagx_gen1_as_serial_image_offset(uint64_t handles)
{
   return LIBAGX_GEN1_AS_SERIAL_HEADER_BYTES +
          LIBAGX_GEN1_AS_METADATA_STRIDE + 16u * handles;
}

static inline uint64_t
libagx_gen1_as_serial_size(const struct libagx_gen1_as_metadata *metadata,
                          uint64_t handles)
{
   return libagx_gen1_as_serial_image_offset(handles) +
          libagx_gen1_as_compacted_span(metadata);
}

static inline uint64_t
libagx_gen1_as_relocate_word(uint64_t value, uint64_t word,
                           uint64_t header_size, uint64_t destination,
                           uint32_t destination_id)
{
   /* Empty structures also retain their identity when used as instances. */
   (void)header_size;
   if (word == LIBAGX_GEN1_AS_BASE_WORD)
      return destination;
   if (word == LIBAGX_GEN1_AS_ID_WORD)
      return (value & ~(uint64_t)0xffffffffu) | destination_id;
   return value;
}
#endif

#endif
