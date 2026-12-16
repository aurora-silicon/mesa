/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * isim native AGX (private): Metal-shaped resource heaps of one descriptor set
 * (struct hk_isim_heaps), included by hk_descriptor_set.c only.
 *
 * Apple's bindless shaders read a texture or sampler from an argument buffer as
 * its MTLResourceID and name it as a zero-extended 64-bit index into dense
 * heaps whose bases the loader fills from pointer-table slots (hk_isim.h):
 *
 *  - the texture heap (graphics 47, kernels 42): 32-byte native texture
 *    descriptors, which SMP reads through uniform f83 and atomics on g17s
 *    address texels from;
 *  - the sampler heap (graphics 52, kernels 47): 32-byte native samplers, SMP's
 *    uniform f112;
 *  - the image heap (kernels 43): 32-byte PBE descriptors of the textures a
 *    kernel writes;
 *  - the info heap (kernels 46): one 64-bit word per texture, a texture
 *    buffer's element count (bounds and get_width) or, on descriptor
 *    generation 9, a 2D texture's level offset in 128-byte units, which its
 *    atomics add (hk_pack_g17p_image_atomic_sw keeps the same value).
 *
 * The runtime's resource ID of a texture, texture buffer or sampler is its
 * element index in its resource set's arrays (native builds reply the bare
 * index; a sampler's ID is its index plus HK_ISIM_HEAP_SAMPLER_FIRST), so entry
 * i of each heap is the native form of element i:
 *
 *  - entry 0 is the null texture and null PBE (Metal's nil);
 *  - a texture entry is the sampled-image element's descriptor, else the
 *    storage-image element's, else the texel-buffer element's 2D texture,
 *    with its dimension put back to the view's where hk_image_view lowered
 *    it: Apple's instructions name the dimension. A 1D view is 1D and a 1D
 *    array view 1D array on every generation; a one-layer 2D view is 2D on
 *    generation 9 (the rule of the bound-texture tables, isim_cs_image);
 *  - an image entry is the storage-image element's PBE (1D views likewise
 *    1D), else the storage texel-buffer element's;
 *  - sampler entry HK_ISIM_HEAP_SAMPLER_FIRST + i is element i's native sampler
 *    from the device sampler heap, zeros where the element names none; the
 *    entries before it are reserved for each stage's own sampler states. The
 *    runtime keeps a state's compare function only in its comparison array,
 *    so where that array's element i compares (with a function other than the
 *    default's NEVER) it is the entry, else the plain array's element i.
 *
 * An info word this mirror cannot state (a texel buffer with a software tail,
 * sparse or raw RGB path; on generation 9 a storage texture other than 2D or a
 * level-0 1D one, whose atomic word Apple splits in a way not decoded, or a
 * compressed or extended one) counts in info_unknown, and while any exists the
 * info heap reads as absent, so kernels that read it refuse.
 *
 * Only the first `textures` and `sampler_count` elements are mirrored: the
 * indices a resource ID reaches. The runtime keeps elements past them (second
 * texture elements, sampler variants, level runs) that no ID names.
 *
 * The runtime attaches the heaps right after it creates the set, before it
 * writes any Metal texture; every later vkUpdateDescriptorSets write of a
 * mirrored element refreshes that entry under the heaps' lock. A copy or a
 * template update into a mirrored element cannot carry the view type, so it
 * marks the mirror broken and work that reads it refuses.
 */
#pragma once

#include "hk_buffer_view.h"
#include "hk_descriptor_set.h"
#include "hk_device.h"
#include "hk_image_view.h"
#include "hk_native_descriptor_pack.h"
#include "hk_sampler_index.h"
#include "agx_abi.h"
#include "agx_bo.h"
#include "util/log.h"

#define HK_ISIM_HEAP_ENTRY 32u
#define HK_ISIM_HEAP_INFO_ENTRY 8u
#define HK_ISIM_HEAP_MAX (1u << 20)
#define HK_ISIM_HEAP_TEXEL_RECORD                                              \
   (AGX_G17P_BUFFER_TEXTURE_METADATA_OFFSET +                                  \
    sizeof(struct hk_g17p_buffer_texture_metadata))

static_assert(sizeof(struct hk_native_texture_descriptor) == HK_ISIM_HEAP_ENTRY,
              "Metal texture heap entry is one native texture descriptor");
static_assert(sizeof(struct hk_native_pbe_descriptor) == HK_ISIM_HEAP_ENTRY,
              "Metal image heap entry is one native PBE descriptor");
static_assert(sizeof(struct agx_native_sampler_descriptor) == HK_ISIM_HEAP_ENTRY,
              "Metal sampler heap entry is one native sampler descriptor");

/* The runtime's set 1 layout, as isim_metal_heaps() receives it. */
struct isim_metal_heap_layout {
   uint32_t size; /* sizeof(struct isim_metal_heap_layout) */
   uint32_t sampled, storage, uniform_texels, storage_texels;
   uint32_t samplers, compare_samplers;
   uint32_t textures, sampler_count;
};

static uint64_t
hk_isim_heaps_offset(const struct hk_isim_heaps *h, enum hk_isim_heap which)
{
   const uint64_t t = h->texture_count;
   const uint64_t s = HK_ISIM_HEAP_SAMPLER_FIRST + (uint64_t)h->sampler_count;
   switch (which) {
   case HK_ISIM_HEAP_TEXTURES: return 0;
   case HK_ISIM_HEAP_SAMPLERS: return t * HK_ISIM_HEAP_ENTRY;
   case HK_ISIM_HEAP_IMAGES: return (t + s) * HK_ISIM_HEAP_ENTRY;
   default: return (2 * t + s) * HK_ISIM_HEAP_ENTRY;
   }
}

static uint64_t
hk_isim_heaps_size(const struct hk_isim_heaps *h)
{
   return hk_isim_heaps_offset(h, HK_ISIM_HEAP_INFO) +
          (uint64_t)h->texture_count * HK_ISIM_HEAP_INFO_ENTRY;
}

/* Element `index` of binding `binding`, `size` bytes of it, or false where the
 * set does not hold that many. */
static bool
hk_isim_heaps_read(const struct hk_descriptor_set *set, uint32_t binding,
                   uint32_t index, void *out, size_t size)
{
   const struct hk_descriptor_set_binding_layout *b = &set->layout->binding[binding];
   const uint64_t offset = b->offset + (uint64_t)index * b->stride;
   if (b->stride < size || offset > set->size || set->size - offset < size)
      return false;
   memcpy(out, (const uint8_t *)set->mapped_ptr + offset, size);
   return true;
}

/* The dimension Apple's instructions expect for a view of `type` whose
 * descriptor hk_image_view gave dimension `dim` with `layers` layers. */
static enum agx_texture_dimension
hk_isim_heaps_dimension(VkImageViewType type, enum agx_texture_dimension dim,
                        unsigned layers, bool gen9)
{
   const bool one_layer = dim == AGX_TEXTURE_DIMENSION_2D_ARRAY && layers == 1;
   if (type == VK_IMAGE_VIEW_TYPE_1D &&
       (dim == AGX_TEXTURE_DIMENSION_2D || one_layer))
      return AGX_TEXTURE_DIMENSION_1D;
   if (type == VK_IMAGE_VIEW_TYPE_1D_ARRAY && dim == AGX_TEXTURE_DIMENSION_2D_ARRAY)
      return AGX_TEXTURE_DIMENSION_1D_ARRAY;
   if (gen9 && type == VK_IMAGE_VIEW_TYPE_2D && one_layer)
      return AGX_TEXTURE_DIMENSION_2D;
   return dim;
}

/* A one-layer view that stops being an array drops its layer alignment. */
#define HK_ISIM_HEAPS_REDIMENSION(T, v, tex, type, gen9)                       \
   do {                                                                        \
      const enum agx_texture_dimension d_ =                                    \
         hk_isim_heaps_dimension(type, (v).dimension, (v).depth, gen9);        \
      if (d_ != (v).dimension) {                                               \
         if ((v).dimension == AGX_TEXTURE_DIMENSION_2D_ARRAY &&                \
             d_ != AGX_TEXTURE_DIMENSION_1D_ARRAY && !(v).extended &&          \
             !(v).compressed)                                                  \
            (v).page_aligned_layers = false;                                   \
         (v).dimension = d_;                                                   \
         AGX_##T##_pack((tex)->opaque, &(v));                                  \
      }                                                                        \
   } while (0)

/* Put back the dimension of a view of `type` in `tex`; true where the
 * descriptor is compressed or extended. */
static bool
hk_isim_heaps_redimension(unsigned gen, struct hk_native_texture_descriptor *tex,
                          VkImageViewType type)
{
   if (gen == AGX_DESCRIPTOR_GENERATION_9) {
      agx_unpack(NULL, tex->opaque, TEXTURE_GEN9, v);
      const bool packed = v.compressed || v.extended;
      HK_ISIM_HEAPS_REDIMENSION(TEXTURE_GEN9, v, tex, type, true);
      return packed;
   } else {
      agx_unpack(NULL, tex->opaque, TEXTURE_GEN10, v);
      const bool packed = v.compressed || v.extended;
      HK_ISIM_HEAPS_REDIMENSION(TEXTURE_GEN10, v, tex, type, false);
      return packed;
   }
}

static void
hk_isim_heaps_unknown(struct hk_isim_heaps *h, uint32_t index, bool unknown)
{
   if (h->kinds[index].info_unknown == unknown)
      return;
   h->kinds[index].info_unknown = unknown;
   if (unknown)
      __atomic_add_fetch(&h->info_unknown, 1, __ATOMIC_ACQ_REL);
   else
      __atomic_sub_fetch(&h->info_unknown, 1, __ATOMIC_ACQ_REL);
}

/* Refresh texture, image and info entry `index` from the elements of the
 * sampled, storage and texel-buffer arrays at that index. */
static void
hk_isim_heaps_texture(const struct hk_descriptor_set *set,
                      struct hk_isim_heaps *h, uint32_t index)
{
   const unsigned gen = set->layout->descriptor_generation;
   const bool gen9 = gen == AGX_DESCRIPTOR_GENERATION_9;
   const struct hk_isim_heap_kind *k = &h->kinds[index];
   struct hk_native_texture_descriptor tex;
   struct hk_native_pbe_descriptor pbe;
   uint64_t info = 0;
   bool unknown = false;
   hk_set_null_native_texture(gen, &tex);
   hk_set_null_native_pbe(gen, &pbe);

   struct hk_sampled_image_descriptor sampled;
   struct hk_storage_image_descriptor storage;
   const bool have_sampled =
      index && k->sampled != HK_ISIM_HEAP_NO_VIEW &&
      hk_isim_heaps_read(set, h->sampled_binding, index, &sampled, sizeof(sampled));
   const bool have_storage =
      index && k->storage != HK_ISIM_HEAP_NO_VIEW &&
      hk_isim_heaps_read(set, h->storage_binding, index, &storage, sizeof(storage));

   if (have_sampled) {
      tex = sampled.tex;
      hk_isim_heaps_redimension(gen, &tex, k->sampled);
   } else if (have_storage) {
      tex = storage.tex;
      hk_isim_heaps_redimension(gen, &tex, k->storage);
   }

   if (have_storage) {
      /* Storage views are never lowered to arrays: only the dimension moves,
       * which both PBE generations keep in bits 0-3. */
      pbe = storage.pbe;
      const enum agx_texture_dimension d =
         hk_isim_heaps_dimension(k->storage, pbe.opaque[0] & 0xf, 0, false);
      pbe.opaque[0] = (pbe.opaque[0] & ~0xfu) | d;
      if (gen9) {
         struct hk_native_texture_descriptor own = storage.tex;
         const uint64_t level = storage.atomic_sw & BITFIELD64_MASK(27);
         unknown = hk_isim_heaps_redimension(gen, &own, k->storage);
         if (k->storage == VK_IMAGE_VIEW_TYPE_2D)
            info = level;
         else if (k->storage != VK_IMAGE_VIEW_TYPE_1D || level)
            unknown = true;
      }
   }

   if (index && !have_sampled && !have_storage &&
       (k->uniform_texels || k->storage_texels)) {
      uint8_t record[HK_ISIM_HEAP_TEXEL_RECORD];
      const uint32_t binding =
         k->uniform_texels ? h->uniform_texels_binding : h->storage_texels_binding;
      if (hk_isim_heaps_read(set, binding, index, record, sizeof(record))) {
         struct hk_g17p_buffer_texture_metadata meta;
         memcpy(&tex, record, sizeof(tex));
         memcpy(&meta, record + AGX_G17P_BUFFER_TEXTURE_METADATA_OFFSET, sizeof(meta));
         info = meta.elements;
         unknown = meta.offset_el || meta.sparse ||
                   (meta.rgb32 != AGX_G17P_BUFFER_TEXTURE_RAW_NONE &&
                    meta.rgb32 != AGX_G17P_BUFFER_TEXTURE_RAW_RGBA32);
      } else {
         unknown = true;
      }
      if (k->storage_texels &&
          hk_isim_heaps_read(set, h->storage_texels_binding, index, record,
                             sizeof(record)))
         memcpy(&pbe, record + sizeof(tex), sizeof(pbe));
      else if (k->storage_texels)
         unknown = true;
   }

   memcpy(h->map + hk_isim_heaps_offset(h, HK_ISIM_HEAP_TEXTURES) +
             (uint64_t)index * HK_ISIM_HEAP_ENTRY,
          &tex, sizeof(tex));
   memcpy(h->map + hk_isim_heaps_offset(h, HK_ISIM_HEAP_IMAGES) +
             (uint64_t)index * HK_ISIM_HEAP_ENTRY,
          &pbe, sizeof(pbe));
   memcpy(h->map + hk_isim_heaps_offset(h, HK_ISIM_HEAP_INFO) +
             (uint64_t)index * HK_ISIM_HEAP_INFO_ENTRY,
          &info, sizeof(info));
   hk_isim_heaps_unknown(h, index, unknown);
}

/* The native sampler element `index` of sampler binding `binding` names, or
 * false where it names none. */
static bool
hk_isim_heaps_native_sampler(struct hk_device *dev,
                             const struct hk_descriptor_set *set,
                             uint32_t binding, uint32_t index,
                             uint8_t smp[HK_ISIM_HEAP_ENTRY])
{
   struct hk_sampled_image_descriptor entry;
   if (!hk_isim_heaps_read(set, binding, index, &entry, sizeof(entry)))
      return false;
   const uint16_t heap = hk_sampler_heap_index(
      set->layout->native_sampler_indices, entry.sw.sampler_index);
   const void *src = heap == UINT16_MAX
                        ? NULL
                        : hk_descriptor_table_entry(&dev->samplers.table, heap);
   if (src)
      memcpy(smp, src, HK_ISIM_HEAP_ENTRY);
   return src != NULL;
}

/* Compare enable (bit 42) with a compare function (bits 39-41) other than
 * NEVER, the same bits in every AGX3 sampler word (genxml "Sampler",
 * "Sampler HAL200", "Sampler Gen5"). */
static bool
hk_isim_heaps_compares(const uint8_t smp[HK_ISIM_HEAP_ENTRY])
{
   uint64_t word;
   memcpy(&word, smp, sizeof(word));
   return ((word >> 42) & 1) && ((word >> 39) & 7) != AGX_COMPARE_FUNC_NEVER;
}

/* Refresh sampler entry `index`; `written` where a write after the attach
 * changed it, which raises the high-water mark of per-draw prefix copies. */
static void
hk_isim_heaps_sampler(struct hk_device *dev, const struct hk_descriptor_set *set,
                      struct hk_isim_heaps *h, uint32_t index, bool written)
{
   uint8_t smp[HK_ISIM_HEAP_ENTRY] = {0}, cmp[HK_ISIM_HEAP_ENTRY];
   if (hk_isim_heaps_native_sampler(dev, set, h->compare_binding, index, cmp) &&
       hk_isim_heaps_compares(cmp))
      memcpy(smp, cmp, sizeof(smp));
   else
      hk_isim_heaps_native_sampler(dev, set, h->sampler_binding, index, smp);
   const uint64_t entry = HK_ISIM_HEAP_SAMPLER_FIRST + (uint64_t)index;
   memcpy(h->map + hk_isim_heaps_offset(h, HK_ISIM_HEAP_SAMPLERS) +
             entry * HK_ISIM_HEAP_ENTRY,
          smp, sizeof(smp));
   memcpy(h->sampler_shadow + entry * HK_ISIM_HEAP_ENTRY, smp, sizeof(smp));
   if (written && index > h->sampler_high)
      h->sampler_high = index;
}

static uint8_t
hk_isim_heaps_view_type(VkImageView handle)
{
   VK_FROM_HANDLE(hk_image_view, view, handle);
   return view ? (uint8_t)view->vk.view_type : HK_ISIM_HEAP_NO_VIEW;
}

/* Refresh the entries a vkUpdateDescriptorSets write changed, following the
 * write into consecutive bindings as Vulkan does. */
static void
hk_isim_heaps_write(struct hk_descriptor_set *set,
                    const VkWriteDescriptorSet *write)
{
   struct hk_isim_heaps *h = set->isim_heaps;
   struct hk_device *dev = container_of(set->base.device, struct hk_device, vk);
   const VkDescriptorType type = write->descriptorType;
   const bool image = type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE ||
                      type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
   const bool texels = type == VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER ||
                       type == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER;
   if ((image || type == VK_DESCRIPTOR_TYPE_SAMPLER) ? !write->pImageInfo
       : texels                                     ? !write->pTexelBufferView
                                                    : true)
      return;

   simple_mtx_lock(&h->lock);
   uint32_t binding = write->dstBinding, elem = write->dstArrayElement;
   for (uint32_t k = 0; k < write->descriptorCount; k++, elem++) {
      while (binding < set->layout->binding_count &&
             elem >= set->layout->binding[binding].array_size) {
         elem -= set->layout->binding[binding].array_size;
         binding++;
      }
      if (binding >= set->layout->binding_count)
         break;
      if (type == VK_DESCRIPTOR_TYPE_SAMPLER) {
         if ((binding == h->sampler_binding || binding == h->compare_binding) &&
             elem < h->sampler_count)
            hk_isim_heaps_sampler(dev, set, h, elem, true);
         continue;
      }
      if (elem >= h->texture_count)
         continue;
      struct hk_isim_heap_kind *kind = &h->kinds[elem];
      if (type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE && binding == h->sampled_binding)
         kind->sampled = hk_isim_heaps_view_type(write->pImageInfo[k].imageView);
      else if (type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE &&
               binding == h->storage_binding)
         kind->storage = hk_isim_heaps_view_type(write->pImageInfo[k].imageView);
      else if (type == VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER &&
               binding == h->uniform_texels_binding)
         kind->uniform_texels = write->pTexelBufferView[k] != VK_NULL_HANDLE;
      else if (type == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER &&
               binding == h->storage_texels_binding)
         kind->storage_texels = write->pTexelBufferView[k] != VK_NULL_HANDLE;
      else
         continue;
      hk_isim_heaps_texture(set, h, elem);
   }
   simple_mtx_unlock(&h->lock);
}

static void
hk_isim_heaps_break(struct hk_isim_heaps *h)
{
   if (!__atomic_exchange_n(&h->broken, true, __ATOMIC_ACQ_REL))
      mesa_loge("isim: Metal heaps lost track of a descriptor copy or template "
                "update; bindless work will refuse");
}

static void
hk_isim_heaps_copy(struct hk_descriptor_set *dst, uint32_t binding)
{
   struct hk_isim_heaps *h = dst->isim_heaps;
   /* A copy may run into the following bindings: any at or after a mirrored
    * one may land in it. */
   const uint32_t last =
      MAX3(MAX3(h->sampled_binding, h->storage_binding, h->uniform_texels_binding),
           MAX2(h->storage_texels_binding, h->sampler_binding), h->compare_binding);
   if (binding <= last)
      hk_isim_heaps_break(h);
}

static void
hk_isim_heaps_destroy(struct hk_device *dev, struct hk_isim_heaps *h)
{
   agx_bo_unreference(&dev->dev, h->bo);
   simple_mtx_destroy(&h->lock);
   free(h->sampler_shadow);
   free(h->kinds);
   free(h);
}

static bool
hk_isim_heaps_binding(const struct hk_descriptor_set_layout *layout,
                      uint32_t binding, VkDescriptorType type, size_t size,
                      uint32_t count)
{
   if (binding >= layout->binding_count)
      return false;
   const struct hk_descriptor_set_binding_layout *b = &layout->binding[binding];
   return b->type == type && b->stride >= size && count <= b->array_size;
}

PUBLIC VkResult
isim_metal_heaps(VkDevice device, VkDescriptorSet descriptor_set,
                 const struct isim_metal_heap_layout *l, uint64_t out_va[4]);

PUBLIC VkResult
isim_metal_heaps(VkDevice device, VkDescriptorSet descriptor_set,
                 const struct isim_metal_heap_layout *l, uint64_t out_va[4])
{
   VK_FROM_HANDLE(hk_device, dev, device);
   VK_FROM_HANDLE(hk_descriptor_set, set, descriptor_set);
   if (!dev || !set || !set->layout || !set->mapped_ptr || !l || !out_va ||
       l->size != sizeof(*l))
      return VK_ERROR_INITIALIZATION_FAILED;

   const struct hk_descriptor_set_layout *layout = set->layout;
   const uint32_t bindings[] = {l->sampled, l->storage, l->uniform_texels,
                                l->storage_texels, l->samplers, l->compare_samplers};
   for (unsigned i = 0; i < ARRAY_SIZE(bindings); i++) {
      for (unsigned j = 0; j < i; j++) {
         if (bindings[i] == bindings[j])
            return VK_ERROR_FEATURE_NOT_PRESENT;
      }
   }
   if (!agx_descriptor_generation_is_agx3(layout->descriptor_generation) ||
       dev->samplers.table.desc_size != HK_ISIM_HEAP_ENTRY ||
       !l->textures || l->textures > HK_ISIM_HEAP_MAX || !l->sampler_count ||
       l->sampler_count > HK_ISIM_HEAP_MAX ||
       !hk_isim_heaps_binding(layout, l->sampled, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                              sizeof(struct hk_sampled_image_descriptor), l->textures) ||
       !hk_isim_heaps_binding(layout, l->storage, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                              sizeof(struct hk_storage_image_descriptor), l->textures) ||
       !hk_isim_heaps_binding(layout, l->uniform_texels,
                              VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
                              HK_ISIM_HEAP_TEXEL_RECORD, l->textures) ||
       !hk_isim_heaps_binding(layout, l->storage_texels,
                              VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER,
                              HK_ISIM_HEAP_TEXEL_RECORD, l->textures) ||
       !hk_isim_heaps_binding(layout, l->samplers, VK_DESCRIPTOR_TYPE_SAMPLER,
                              sizeof(struct hk_sampled_image_descriptor),
                              l->sampler_count) ||
       !hk_isim_heaps_binding(layout, l->compare_samplers, VK_DESCRIPTOR_TYPE_SAMPLER,
                              sizeof(struct hk_sampled_image_descriptor),
                              l->sampler_count))
      return VK_ERROR_FEATURE_NOT_PRESENT;

   struct hk_isim_heaps *h = __atomic_load_n(&set->isim_heaps, __ATOMIC_ACQUIRE);
   if (h) {
      if (h->sampled_binding != l->sampled || h->storage_binding != l->storage ||
          h->uniform_texels_binding != l->uniform_texels ||
          h->storage_texels_binding != l->storage_texels ||
          h->sampler_binding != l->samplers ||
          h->compare_binding != l->compare_samplers ||
          h->texture_count != l->textures || h->sampler_count != l->sampler_count)
         return VK_ERROR_INITIALIZATION_FAILED;
      memcpy(out_va, h->va, sizeof(h->va));
      return VK_SUCCESS;
   }

   h = calloc(1, sizeof(*h));
   if (!h)
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   h->sampled_binding = l->sampled;
   h->storage_binding = l->storage;
   h->uniform_texels_binding = l->uniform_texels;
   h->storage_texels_binding = l->storage_texels;
   h->sampler_binding = l->samplers;
   h->compare_binding = l->compare_samplers;
   h->texture_count = l->textures;
   h->sampler_count = l->sampler_count;
   h->sampler_shadow =
      calloc(HK_ISIM_HEAP_SAMPLER_FIRST + (size_t)h->sampler_count, HK_ISIM_HEAP_ENTRY);
   h->kinds = malloc((size_t)h->texture_count * sizeof(*h->kinds));
   h->bo = h->sampler_shadow && h->kinds
              ? agx_bo_create(&dev->dev, hk_isim_heaps_size(h), 0,
                              AGX_BO_ZERO_ON_REUSE, "isim Metal heaps")
              : NULL;
   h->map = h->bo ? agx_bo_map(h->bo) : NULL;
   if (!h->map || !h->bo->va) {
      if (h->bo)
         agx_bo_unreference(&dev->dev, h->bo);
      free(h->sampler_shadow);
      free(h->kinds);
      free(h);
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;
   }
   for (uint32_t i = 0; i < h->texture_count; i++) {
      h->kinds[i] = (struct hk_isim_heap_kind){
         .sampled = HK_ISIM_HEAP_NO_VIEW, .storage = HK_ISIM_HEAP_NO_VIEW,
      };
   }
   memset(h->map + hk_isim_heaps_offset(h, HK_ISIM_HEAP_SAMPLERS), 0,
          HK_ISIM_HEAP_SAMPLER_FIRST * HK_ISIM_HEAP_ENTRY);
   for (unsigned i = 0; i < ARRAY_SIZE(h->va); i++)
      h->va[i] = h->bo->va->addr + hk_isim_heaps_offset(h, i);
   simple_mtx_init(&h->lock, mtx_plain);

   /* Publish first, then fill under the lock: a concurrent write of a
    * mirrored element either sees no heaps (and is read back below) or
    * waits for the fill and refreshes its entry after it. */
   simple_mtx_lock(&h->lock);
   struct hk_isim_heaps *expected = NULL;
   if (!__atomic_compare_exchange_n(&set->isim_heaps, &expected, h, false,
                                    __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
      simple_mtx_unlock(&h->lock);
      hk_isim_heaps_destroy(dev, h);
      return isim_metal_heaps(device, descriptor_set, l, out_va);
   }
   /* Nothing names a Metal texture yet (the runtime's contract): every
    * texture, image and info entry starts null. Samplers carry no view
    * type, so read back whatever the set already holds. */
   for (uint32_t i = 0; i < h->texture_count; i++)
      hk_isim_heaps_texture(set, h, i);
   for (uint32_t i = 0; i < h->sampler_count; i++)
      hk_isim_heaps_sampler(dev, set, h, i, false);
   simple_mtx_unlock(&h->lock);

   memcpy(out_va, h->va, sizeof(h->va));
   return VK_SUCCESS;
}
