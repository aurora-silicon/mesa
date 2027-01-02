/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include "hk_private.h"
#include "hk_native_descriptor.h"
#include "hk_native_descriptor_pack.h"
#include "hk_native_sampler.h"

#include "shader_enums.h"

/* VK_EXT_descriptor_heap descriptor sizes and alignments.
 * Every size meets the Vulkan specification upper bounds:
 *   samplerDescriptorSize <= 32, imageDescriptorSize <= 64,
 *   bufferDescriptorSize  <= 128.
 */
#define HK_HEAP_SAMPLER_DESCRIPTOR_SIZE  32u
#define HK_HEAP_SAMPLER_DESCRIPTOR_ALIGN 32u
#define HK_HEAP_EMBEDDED_SAMPLER_STRIDE  (2u * HK_HEAP_SAMPLER_DESCRIPTOR_SIZE)
#define HK_HEAP_IMAGE_DESCRIPTOR_SIZE    64u
#define HK_HEAP_IMAGE_DESCRIPTOR_ALIGN   32u
/* Buffer descriptors cover UBO, SSBO, acceleration structures, and texel
 * buffers (which are 64 bytes on AGX3). */
#define HK_HEAP_BUFFER_DESCRIPTOR_SIZE   64u
#define HK_HEAP_BUFFER_DESCRIPTOR_ALIGN  32u
#define HK_HEAP_ALIGNMENT                64u

/* Fixed descriptor-set slots in hk_root_descriptor_table::sets[] while a
 * descriptor-heap pipeline or shader object is executing. Descriptor-heap
 * shaders never use legacy descriptor sets.
 *   set 0: bound Resource Heap GPU VA
 *   set 1: bound Sampler Heap GPU VA
 *   set 2: device custom_border_colors table GPU VA
 *   set 3..7: per-stage embedded sampler table GPU VA (Task/Mesh share 3..4
 *             with VS/TCS because they are mutually exclusive in a draw)
 */
#define HK_DESC_HEAP_RESOURCE_SET      0u
#define HK_DESC_HEAP_SAMPLER_SET       1u
#define HK_DESC_HEAP_BORDER_SET        2u
#define HK_DESC_HEAP_EMBEDDED_SET_BASE 3u

static inline unsigned
hk_desc_heap_embedded_set_for_stage(mesa_shader_stage stage)
{
   switch (stage) {
   case MESA_SHADER_VERTEX:    return HK_DESC_HEAP_EMBEDDED_SET_BASE + 0;
   case MESA_SHADER_TESS_CTRL: return HK_DESC_HEAP_EMBEDDED_SET_BASE + 1;
   case MESA_SHADER_TESS_EVAL: return HK_DESC_HEAP_EMBEDDED_SET_BASE + 2;
   case MESA_SHADER_GEOMETRY:  return HK_DESC_HEAP_EMBEDDED_SET_BASE + 3;
   case MESA_SHADER_FRAGMENT:  return HK_DESC_HEAP_EMBEDDED_SET_BASE + 4;
   case MESA_SHADER_TASK:      return HK_DESC_HEAP_EMBEDDED_SET_BASE + 0;
   case MESA_SHADER_MESH:      return HK_DESC_HEAP_EMBEDDED_SET_BASE + 1;
   case MESA_SHADER_COMPUTE:   return HK_DESC_HEAP_EMBEDDED_SET_BASE + 0;
   default:                    return HK_DESC_HEAP_EMBEDDED_SET_BASE + 0;
   }
}

/* Reserved slots in dev->custom_border_colors for built-in emulated borders.
 * Application indices returned by vkRegisterCustomBorderColorEXT start at 0
 * and are stored in the table at (index + HK_BORDER_COLOR_IDX_APP_BASE).
 */
#define HK_BORDER_COLOR_IDX_FLOAT_OPAQUE_BLACK 0u
#define HK_BORDER_COLOR_IDX_INT_OPAQUE_BLACK   1u
#define HK_BORDER_COLOR_IDX_INT_OPAQUE_WHITE   2u
#define HK_BORDER_COLOR_IDX_APP_BASE           3u
#define HK_MAX_CUSTOM_BORDER_COLORS            (1u << 20)

/* Sampler descriptor flags in hk_heap_sampler_descriptor::flags:
 *   bits 0..11:  optional component swizzle (3 bits/ch, 0 = identity) when
 *                !border_swizzle_from_image
 *   bit  11:     unused (swizzle valid bit is bit 14)
 *   bits 12..13: HK_SAMPLER_REDUCTION_MODE_{MIN,MAX}
 *   bit  14:     has_swizzle (AGX2 border component mapping)
 */
#define HK_HEAP_SAMPLER_FLAG_HAS_SWIZZLE (1u << 14)

/* 32-byte sampler descriptor written by vkWriteSamplerDescriptorsEXT and for
 * per-shader embedded samplers. */
struct hk_heap_sampler_descriptor {
   uint16_t sampler_index;
   int16_t clamp_0_sampler_index_or_negative;
   uint16_t unbiased_sampler_index;
   uint16_t unbiased_clamp_0_sampler_index;
   float lod_bias;
   uint16_t lod_bias_fp16;
   uint16_t alt_clamp_1_sampler_index;
   uint16_t flags;
   uint16_t alt_unbiased_clamp_1_sampler_index;
   uint32_t border_color_index;
   struct agx_sampler_packed hw_word;
};
static_assert(sizeof(struct hk_heap_sampler_descriptor) ==
                 HK_HEAP_SAMPLER_DESCRIPTOR_SIZE,
              "hk_heap_sampler_descriptor must be 32 bytes");

/* 64-byte sampled image / input attachment descriptor in a Resource Heap.
 * Bytes 0..31 hold the native AGX3 (or 24-byte AGX2) texture descriptor so
 * AGX3 hardware indexes the resource heap directly with (heap_offset >> 5). */
struct hk_heap_sampled_image_descriptor {
   struct hk_native_texture_descriptor tex; /* 32 bytes */
   uint16_t min_lod_fp16;                   /* +32 */
   uint16_t min_lod_uint16;                 /* +34 */
   uint16_t scaled_conversion;              /* +36 */
   uint16_t _pad0;                          /* +38 */
   uint32_t border_swizzle_word;            /* +40 */
   uint32_t _pad1[5];                       /* +44..63 */
};
static_assert(sizeof(struct hk_heap_sampled_image_descriptor) ==
                 HK_HEAP_IMAGE_DESCRIPTOR_SIZE,
              "hk_heap_sampled_image_descriptor must be 64 bytes");

/* 64-byte storage image descriptor in a Resource Heap.
 * Bytes 0..31 hold the native texture descriptor; bytes 32..63 hold the native
 * PBE descriptor, with the 64-bit image-atomic software word stored in the
 * PBE's reserved word 3 (bytes 24..31 of PBE, i.e., bytes 56..63 of the
 * descriptor, matching AGX_GEN10_IMAGE_ATOMIC_SW_OFFSET). */
struct hk_heap_storage_image_descriptor {
   struct hk_native_texture_descriptor tex; /* 32 bytes */
   struct hk_native_pbe_descriptor pbe;     /* 32 bytes */
};
static_assert(sizeof(struct hk_heap_storage_image_descriptor) ==
                 HK_HEAP_IMAGE_DESCRIPTOR_SIZE,
              "hk_heap_storage_image_descriptor must be 64 bytes");

/* 64-byte uniform texel buffer descriptor in a Resource Heap.
 * Bytes 0..31 hold the native texture descriptor (dedicated to the exact view
 * base, with element count in tex Software word at byte 28..31); bytes 32..55
 * hold the 24-byte hk_g17p_buffer_texture_metadata. */
struct hk_heap_uniform_texel_descriptor {
   struct hk_native_texture_descriptor tex;     /* 32 bytes */
   struct hk_g17p_buffer_texture_metadata meta; /* 24 bytes */
   uint32_t _pad[2];                            /* 8 bytes */
};
static_assert(sizeof(struct hk_heap_uniform_texel_descriptor) ==
                 HK_HEAP_IMAGE_DESCRIPTOR_SIZE,
              "hk_heap_uniform_texel_descriptor must be 64 bytes");

/* 64-byte storage texel buffer descriptor in a Resource Heap.
 * Bytes 0..31 hold the native texture descriptor (with element count in the
 * texture's Software word at byte 28..31); bytes 32..63 hold the native PBE
 * descriptor (with compact buffer metadata in PBE reserved word 3 at byte
 * 24..31:
 *   low 32 bits  = (tail_offset_B & 0xf) | ((offset_el & 0xf) << 4) |
 *                  ((raw_kind & 0xff) << 8)
 *   high 32 bits = sparse residency word).
 */
struct hk_heap_storage_texel_descriptor {
   struct hk_native_texture_descriptor tex; /* 32 bytes */
   struct hk_native_pbe_descriptor pbe;     /* 32 bytes */
};
static_assert(sizeof(struct hk_heap_storage_texel_descriptor) ==
                 HK_HEAP_IMAGE_DESCRIPTOR_SIZE,
              "hk_heap_storage_texel_descriptor must be 64 bytes");

#define HK_HEAP_STORAGE_TEXEL_META_OFFSET    56u /* PBE + 24 */
#define HK_HEAP_STORAGE_TEXEL_SPARSE_OFFSET  60u /* PBE + 28 */
#define HK_HEAP_UNIFORM_TEXEL_META_OFFSET    32u
#define HK_HEAP_UNIFORM_TEXEL_SIZE_OFFSET    32u
#define HK_HEAP_UNIFORM_TEXEL_TAIL_OFFSET    36u
#define HK_HEAP_UNIFORM_TEXEL_ADDR_OFFSET    40u
#define HK_HEAP_UNIFORM_TEXEL_RAW_OFFSET     48u
#define HK_HEAP_UNIFORM_TEXEL_SPARSE_OFFSET  52u

struct hk_device;
struct hk_rc_sampler;
struct vk_sampler_state;

/* Owned hardware sampler slots and custom border slot for an embedded sampler
 * attached to a compiled/deserialized hk_api_shader. */
struct hk_embedded_sampler_refs {
   struct hk_rc_sampler *rc[6];
   uint8_t rc_count;
   /* Table index in dev->custom_border_colors, or 0 if not owned. */
   uint32_t owned_border_index;
};

VkResult hk_sampler_write_heap_descriptor_from_state(
   struct hk_device *dev, const struct vk_sampler_state *state,
   bool has_border_swizzle, bool has_inline_custom_border,
   unsigned max_planes, struct hk_heap_sampler_descriptor *out_descs,
   struct hk_embedded_sampler_refs *refs_out);

VkResult hk_sampler_write_heap_descriptor(
   struct hk_device *dev, const VkSamplerCreateInfo *info,
   struct hk_heap_sampler_descriptor *out);

void hk_embedded_sampler_refs_finish(struct hk_device *dev,
                                     struct hk_embedded_sampler_refs *refs);

VkResult hk_image_view_write_heap_descriptor(
   struct hk_device *dev, VkDescriptorType type,
   const VkImageDescriptorInfoEXT *desc_info, size_t out_size, void *out);

void hk_texel_buffer_write_heap_descriptor(
   struct hk_device *dev, const VkTexelBufferDescriptorInfoEXT *info,
   bool storage, void *out);
