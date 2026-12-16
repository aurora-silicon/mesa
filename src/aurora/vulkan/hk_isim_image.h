/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * isim native AGX (private): Apple's form of a resource set's texture, PBE and
 * heap-word descriptors, by Metal texture type. Shared by the bound-texture
 * tables of kernels (hk_isim_compute_ranges.h) and the Metal heaps of a set
 * (hk_isim_heaps.h), so a texture reads the same through either.
 */
#pragma once

#include "hk_descriptor_set.h"
#include "hk_native_descriptor_pack.h"
#include "hk_isim_compute_abi.h"
#include "agx_abi.h"
#include "util/u_math.h"

enum isim_metal_texture_type {
   ISIM_MTL_TEXTURE_1D = 0,
   ISIM_MTL_TEXTURE_1D_ARRAY = 1,
   ISIM_MTL_TEXTURE_2D = 2,
   ISIM_MTL_TEXTURE_2D_ARRAY = 3,
   ISIM_MTL_TEXTURE_2D_MS = 4,
   ISIM_MTL_TEXTURE_CUBE = 5,
   ISIM_MTL_TEXTURE_CUBE_ARRAY = 6,
   ISIM_MTL_TEXTURE_3D = 7,
   ISIM_MTL_TEXTURE_2D_MS_ARRAY = 8,
   ISIM_MTL_TEXTURE_BUFFER = 9,
};

/* A texture buffer: element `index` of set 1's uniform (read only) or
 * storage (written) texel buffer array, hk_buffer_view's 96-byte AGX3
 * record. Apple's kernels address element i at (i % 16384, i / 16384) of
 * its 2D texture and check i against the element count in the heap word
 * (bits 0-31; they read no element offset), so the texture must start at
 * the view: no sparse or raw path, and no tail. hk keeps a tail only for a
 * view that starts off a 16-byte boundary, which the descriptor's address
 * (in 16-byte units) cannot name, so such a view stays refused.
 * A nil texture reads zeros and drops its writes. Returns NULL, or why the
 * element has no such form. */
static const char *
isim_cs_texel_buffer(const struct hk_descriptor_set *set, enum agx_descriptor_generation gen,
                     uint32_t index, bool storage, struct hk_native_texture_descriptor *tex,
                     struct hk_native_pbe_descriptor *pbe, uint64_t *info)
{
   const unsigned binding = storage ? 6 : 5;
   struct hk_g17p_buffer_texture_metadata meta;
   const size_t size = AGX_G17P_BUFFER_TEXTURE_METADATA_OFFSET + sizeof(meta);
   static_assert(sizeof(*tex) == 32 && sizeof(*pbe) == 32, "AGX3 texel buffer record");
   if (set->layout->binding_count <= binding)
      return "set 1 has no texel buffer array";
   const struct hk_descriptor_set_binding_layout *b = &set->layout->binding[binding];
   const uint64_t offset = b->offset + (uint64_t)index * b->stride;
   if (b->type != (storage ? VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER
                           : VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER) ||
       index >= b->array_size || b->stride < size || offset > set->size ||
       set->size - offset < size)
      return "a texel buffer index past set 1's texel buffer array";
   *info = 0;
   if (!index)
      return hk_set_null_native_texture(gen, tex) &&
                   (!storage || hk_set_null_native_pbe(gen, pbe))
                ? NULL
                : "no null texture on this chip";

   const uint8_t *src = (const uint8_t *)set->mapped_ptr + offset;
   memcpy(tex, src, sizeof(*tex));
   if (storage)
      memcpy(pbe, src + sizeof(*tex), sizeof(*pbe));
   memcpy(&meta, src + AGX_G17P_BUFFER_TEXTURE_METADATA_OFFSET, sizeof(meta));
   if (meta.offset_el)
      return "a texture buffer that starts off a 16-byte boundary";
   if (meta.sparse)
      return "a sparse texture buffer";
   if (meta.rgb32 != AGX_G17P_BUFFER_TEXTURE_RAW_NONE &&
       meta.rgb32 != AGX_G17P_BUFFER_TEXTURE_RAW_RGBA32)
      return "a raw RGB32 texture buffer";
   *info = meta.elements;
   return NULL;
}

static enum agx_texture_dimension
isim_cs_dimension(uint32_t type, enum agx_texture_dimension dim, unsigned layers, bool gen9)
{
   const bool one_layer = dim == AGX_TEXTURE_DIMENSION_2D_ARRAY && layers == 1;
   if (type == ISIM_MTL_TEXTURE_1D && (dim == AGX_TEXTURE_DIMENSION_2D || one_layer))
      return AGX_TEXTURE_DIMENSION_1D;
   if (type == ISIM_MTL_TEXTURE_1D_ARRAY && dim == AGX_TEXTURE_DIMENSION_2D_ARRAY)
      return AGX_TEXTURE_DIMENSION_1D_ARRAY;
   if (gen9 && (type == ISIM_MTL_TEXTURE_2D || type == ISIM_MTL_TEXTURE_2D_MS) && one_layer)
      return AGX_TEXTURE_DIMENSION_2D;
   return dim;
}

/* A one-layer view that stops being an array drops its layer alignment. */
#define ISIM_CS_REDIMENSION(T, v)                                              \
   do {                                                                        \
      const enum agx_texture_dimension d_ =                                    \
         isim_cs_dimension(type, (v).dimension, (v).depth, gen9);              \
      if (d_ != (v).dimension) {                                               \
         if ((v).dimension == AGX_TEXTURE_DIMENSION_2D_ARRAY &&                \
             d_ != AGX_TEXTURE_DIMENSION_1D_ARRAY && !(v).extended &&          \
             !(v).compressed)                                                  \
            (v).page_aligned_layers = false;                                   \
         (v).dimension = d_;                                                   \
         AGX_##T##_pack(tex->opaque, &(v));                                    \
      }                                                                        \
   } while (0)

/* Gen9 (g15s, g16g, g17p) atomics on a 2D array, 3D or 1D array texture.
 * Apple's constant program for them is byte-identical on the three chips
 * and does not take a level offset from the heap word as the 2D form does:
 * it computes the view's level and layer addresses from the descriptor
 * (width W and height H of level 0, first level, page-aligned layers) and
 * takes two corrections from the word's low 32 bits. With
 *    A  = page-aligned layers ? 14 : 7,
 *    L0 = align(W * H * 4, 16 KiB)   (4: the R32 texel it is built for),
 *    q  = bits 16-31, lo = bits 0-15 (bits 32-63 are never read),
 * it addresses texel (x, y) of layer or slice z at
 *    base + z * stride + 4 * twiddle(x, y)
 * where
 *    stride = (q << A) + (A == 14 ? L0 : 0)
 *    base   = address + (first level ? L0 : 0) + (lo << A)  if lo <  0xae99
 *    base   = address + stride - ((lo - 0xae99) << 7)       if lo >= 0xae99
 * and twiddle() is the hardware's level tiling (64x64 tiles while both
 * sides are at least 64, then one power-of-two tile), which ail's GPU
 * layout follows. Describe hk's layer stride and level offset in those
 * terms, or refuse when they do not fit. */
static bool
isim_cs_gen9_layered_word(unsigned width, unsigned height, bool page, unsigned first_level,
                          uint64_t level_B, uint64_t stride_B, uint64_t *word)
{
   const uint64_t l0 = align64((uint64_t)width * height * 4, 16384);
   const unsigned shift = page ? 14 : 7;
   if (!stride_B || (page && stride_B < l0))
      return false;
   const uint64_t rest = page ? stride_B - l0 : stride_B;
   if ((rest & BITFIELD64_MASK(shift)) || (rest >> shift) > 0xffff || (level_B & 127) ||
       level_B >= stride_B)
      return false;
   const uint64_t base = first_level ? l0 : 0;
   uint64_t lo;
   if (level_B >= base && !((level_B - base) & BITFIELD64_MASK(shift)) &&
       ((level_B - base) >> shift) < 0xae99)
      lo = (level_B - base) >> shift;
   else if (((stride_B - level_B) >> 7) <= 0xffff - 0xae99)
      lo = 0xae99 + ((stride_B - level_B) >> 7);
   else
      return false;
   *word = (rest >> shift) << 16 | lo;
   return true;
}

/* Element index of set 1's sampled (read only) or storage (written) image
 * array. A nil texture reads zeros and drops its writes. Returns NULL, or
 * why this use of the element has no form Apple's code reads
 * (isim_cs_image() is the same as a boolean). */
static const char *
isim_cs_image_refusal(const struct hk_descriptor_set *set, enum agx_descriptor_generation gen,
                      uint64_t id, unsigned access, struct hk_native_texture_descriptor *tex,
                      struct hk_native_pbe_descriptor *pbe, uint64_t *info)
{
   const uint32_t index = id, type = id >> 32;
   const bool storage = access & ISIM_CS_ACCESS_WRITE;
   if (type == ISIM_MTL_TEXTURE_BUFFER)
      return isim_cs_texel_buffer(set, gen, index, storage, tex, pbe, info);
   /* Heap writes: g17s finds each texel through the texture unit, from
    * the descriptor alone; hk_image_view describes a storage view of an
    * array as the 2D array Apple's instructions name. Earlier chips address
    * it in software from the descriptor's words: their 2D atomics add the
    * heap word's level offset, 1D atomics read no word, and array and 3D
    * atomics take the corrections of isim_cs_gen9_layered_word(). Apple
    * compiles no cube atomics. */
   const bool atomic = access & ISIM_CS_ACCESS_HEAP_WRITE;
   const bool software = atomic && gen == AGX_DESCRIPTOR_GENERATION_9;
   const bool software_layered =
      software && (type == ISIM_MTL_TEXTURE_2D_ARRAY || type == ISIM_MTL_TEXTURE_3D ||
                   type == ISIM_MTL_TEXTURE_1D_ARRAY);
   if (software && type != ISIM_MTL_TEXTURE_2D && type != ISIM_MTL_TEXTURE_1D &&
       !software_layered)
      return "Gen9 atomics on a cube or multisampled texture";
   *info = 0;
   const unsigned binding = storage ? 1 : 0;
   const size_t size = storage ? sizeof(struct hk_storage_image_descriptor)
                               : sizeof(struct hk_sampled_image_descriptor);
   if (set->layout->binding_count <= binding || type > ISIM_MTL_TEXTURE_2D_MS_ARRAY)
      return "an unknown Metal texture type, or set 1 has no image array";
   const struct hk_descriptor_set_binding_layout *b = &set->layout->binding[binding];
   const uint64_t offset = b->offset + (uint64_t)index * b->stride;
   if (b->type != (storage ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
                           : VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE) ||
       index >= b->array_size || b->stride < size || offset > set->size ||
       set->size - offset < size)
      return "a texture index past set 1's image array";
   if (!index)
      return hk_set_null_native_texture(gen, tex) &&
                   (!storage || hk_set_null_native_pbe(gen, pbe))
                ? NULL
                : "no null texture on this chip";

   const uint8_t *src = (const uint8_t *)set->mapped_ptr + offset;
   uint64_t level = 0, layer_stride = 0;
   if (storage) {
      struct hk_storage_image_descriptor entry;
      memcpy(&entry, src, sizeof(entry));
      *tex = entry.tex;
      *pbe = entry.pbe;
      /* hk_pack_g17p_image_atomic_sw: the level offset in 128-byte units
       * in bits 0-26, the unit of Apple's 2D heap word, and the layer
       * stride in the same units in bits 35-61. */
      level = entry.atomic_sw & BITFIELD64_MASK(27);
      layer_stride = (entry.atomic_sw >> 35) & BITFIELD64_MASK(27);
      if (software && type == ISIM_MTL_TEXTURE_2D)
         *info = level;
   } else {
      struct hk_sampled_image_descriptor entry;
      memcpy(&entry, src, sizeof(entry));
      *tex = entry.tex;
   }

   /* Describe Metal's texture type to Apple's reads, which name the
    * dimension. hk_image_view describes 1D views as 2D, 1D arrays as 2D
    * arrays and samples 2D views as one-layer 2D arrays
    * (agx_nir_lower_g17p_2d_to_array). Real arrays, cubes, 3D and
    * multisampled views keep theirs. Apple's writes store a 1D texture as
    * the 2D (array) row y = 0, so the PBE keeps hk's dimension. */
   const bool gen9 = gen == AGX_DESCRIPTOR_GENERATION_9;
   const bool layered = type == ISIM_MTL_TEXTURE_1D_ARRAY ||
                        type == ISIM_MTL_TEXTURE_2D_ARRAY ||
                        type == ISIM_MTL_TEXTURE_CUBE ||
                        type == ISIM_MTL_TEXTURE_CUBE_ARRAY;
   if (gen9) {
      agx_unpack(NULL, tex->opaque, TEXTURE_GEN9, view);
      /* A descriptor is extended for compression, for a linear array's
       * layer stride, and for any mip chain: its first and last level live
       * in the extension (agx_native_descriptor.c), as in Apple's own
       * descriptor of a mipmapped texture. Apple never compresses a texture
       * of atomics, and only those two forms move its texels. */
      if (atomic && view.compressed)
         return "Gen9 atomics on a compressed texture";
      if (atomic && view.extended && view.layout == AGX_LAYOUT_LINEAR)
         return "Gen9 atomics on a linear array texture";
      /* Every level past 0 starts past offset 0: without its offset in the
       * sideband there is nothing to add. Apple's 1D atomics address texel
       * x at the descriptor's address plus x texels, which is level 0 only;
       * Metal makes no mipmapped 1D texture. */
      if (software && view.first_level && (!level || type == ISIM_MTL_TEXTURE_1D))
         return type == ISIM_MTL_TEXTURE_1D
                   ? "Gen9 atomics on a 1D view past level 0"
                   : "Gen9 atomics on a view past level 0 with no level offset";
      ISIM_CS_REDIMENSION(TEXTURE_GEN9, view);
      /* Apple's layered addressing counts 4-byte texels in the GPU tiling,
       * the tiling hk gives writeable images: refuse any other. */
      if (software_layered &&
          (view.layout != AGX_LAYOUT_GPU || view.channels != AGX_CHANNELS_R32))
         return "Gen9 layered atomics on a texture not in R32 GPU tiling";
      if (software_layered &&
          !isim_cs_gen9_layered_word(view.width, view.height, view.page_aligned_layers,
                                     view.first_level, level << 7, layer_stride << 7, info))
         return "Gen9 layered atomics whose layer stride or level offset has no word";
   } else {
      agx_unpack(NULL, tex->opaque, TEXTURE_GEN10, view);
      /* g17s atomics find texels through this descriptor, and Apple's
       * name the array: a layered image hk keeps as 3D has no such form. */
      if (atomic && view.compressed)
         return "atomics on a compressed texture";
      if (atomic && view.extended && view.layout == AGX_LAYOUT_LINEAR)
         return "atomics on a linear array texture";
      if (atomic && layered && view.dimension == AGX_TEXTURE_DIMENSION_3D)
         return "atomics on an array stored as 3D";
      ISIM_CS_REDIMENSION(TEXTURE_GEN10, view);
   }

   /* The M5 parts but the M5 Max store hk's layered images as 3D, a level
    * layers << level slices deep (layers_as_3d in hk_image_view.c). Apple's
    * array and cube stores name the array: describe the 2D array, editing
    * only the PBE's dimension (bits 0-3) and layers (minus one, bits
    * 108-123), so the atomic sideband stays. The linear store window and the
    * one-layer 2D description of a compressed image have no such form. */
   if (storage && layered && !gen9) {
      uint32_t *w = pbe->opaque;
      const enum agx_texture_dimension dim = w[0] & 0xf;
      if (dim == AGX_TEXTURE_DIMENSION_3D) {
         const unsigned level = (w[5] >> 12) & 0xf;
         const uint32_t slices = ((w[3] >> 12) & 0xffff) + 1;
         if (level && slices == (1u << 16))
            return "a layered store whose layer count is clamped";
         const uint32_t layers = slices >> level;
         if (!layers || layers << level != slices)
            return "a layered store whose slices are no layer count";
         w[0] = (w[0] & ~0xfu) | AGX_TEXTURE_DIMENSION_2D_ARRAY;
         w[3] = (w[3] & ~(0xffffu << 12)) | ((layers - 1) << 12);
      } else if (dim != AGX_TEXTURE_DIMENSION_2D_ARRAY) {
         return "a layered store not described as a 2D array";
      }
   }
   return NULL;
}

static inline bool
isim_cs_image(const struct hk_descriptor_set *set, enum agx_descriptor_generation gen,
              uint64_t id, unsigned access, struct hk_native_texture_descriptor *tex,
              struct hk_native_pbe_descriptor *pbe, uint64_t *info)
{
   return !isim_cs_image_refusal(set, gen, id, access, tex, pbe, info);
}
