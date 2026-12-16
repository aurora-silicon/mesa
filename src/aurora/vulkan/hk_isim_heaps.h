/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * isim native AGX (private): Metal-shaped resource heaps of one descriptor set
 * (struct hk_isim_heaps), included by hk_descriptor_set.c only.
 *
 * Apple's bindless shaders read a texture or sampler from an argument buffer as
 * its MTLResourceID and name it to SMP as a zero-extended 64-bit index into the
 * texture heap whose base is in uniform f83 and the sampler heap whose base is
 * in f112 (aurora/compiler/agx3_tex_core.h). The loader fills those bases from
 * two pointer-table slots: 47 and 52 for vertex and fragment stages, 42 and 47
 * for kernels (hk_isim.h). Each heap is a dense array of 32-byte native
 * descriptors. The runtime's resource ID of a texture or sampler is its element
 * index in its resource set's sampled-image or sampler array (native builds
 * reply the bare index), so heap entry i is the native form of element i:
 *
 *  - texture entry 0 is the null texture (Metal's nil);
 *  - a texture entry is the element's native descriptor, with hk_image_view's
 *    2D-to-2D-array lowering undone on descriptor generation 9 where the view
 *    is 2D: Apple's 2D sample instructions need a true 2D descriptor (the same
 *    rule as the bound-texture tables, isim_cs_image);
 *  - sampler entry HK_ISIM_HEAP_SAMPLER_FIRST + i is element i's native sampler
 *    from the device sampler heap, zeros where the element names none; the
 *    entries before it are reserved for each stage's own sampler states. The
 *    runtime keeps a state's compare function only in its comparison array,
 *    so where that array's element i compares (with a function other than the
 *    default's NEVER) it is the entry, else the plain array's element i.
 *
 * Only the first texture_count and sampler_count elements are mirrored: the
 * indices a resource ID reaches. The runtime keeps elements past them (second
 * texture elements, sampler variants) that no ID names.
 *
 * The runtime attaches the heaps right after it creates the set, before it
 * writes any Metal texture; every later vkUpdateDescriptorSets write of a
 * mirrored element refreshes that entry under the heaps' lock. A copy or a
 * template update into a mirrored element cannot carry the view type, so it
 * marks the mirror broken and draws that read it refuse.
 */
#pragma once

#include "hk_descriptor_set.h"
#include "hk_device.h"
#include "hk_image_view.h"
#include "hk_sampler_index.h"
#include "agx_bo.h"
#include "util/log.h"

#define HK_ISIM_HEAP_ENTRY 32u
#define HK_ISIM_HEAP_MAX (1u << 20)

static_assert(sizeof(struct hk_native_texture_descriptor) == HK_ISIM_HEAP_ENTRY,
              "Metal texture heap entry is one native texture descriptor");
static_assert(sizeof(struct agx_native_sampler_descriptor) == HK_ISIM_HEAP_ENTRY,
              "Metal sampler heap entry is one native sampler descriptor");

static void
hk_isim_heaps_texture(const struct hk_descriptor_set *set,
                      struct hk_isim_heaps *h, uint32_t index,
                      const struct hk_image_view *view)
{
   const unsigned gen = set->layout->descriptor_generation;
   struct hk_native_texture_descriptor tex;
   const struct hk_descriptor_set_binding_layout *b =
      &set->layout->binding[h->texture_binding];
   struct hk_sampled_image_descriptor entry;
   const uint64_t offset = b->offset + (uint64_t)index * b->stride;

   if (!index || !view || offset + sizeof(entry) > set->size) {
      hk_set_null_native_texture(gen, &tex);
   } else {
      memcpy(&entry, (const uint8_t *)set->mapped_ptr + offset, sizeof(entry));
      tex = entry.tex;
      if (gen == AGX_DESCRIPTOR_GENERATION_9 &&
          view->vk.view_type == VK_IMAGE_VIEW_TYPE_2D) {
         agx_unpack(NULL, tex.opaque, TEXTURE_GEN9, v);
         if (v.dimension == AGX_TEXTURE_DIMENSION_2D_ARRAY && v.depth == 1) {
            v.dimension = AGX_TEXTURE_DIMENSION_2D;
            if (!v.extended && !v.compressed)
               v.page_aligned_layers = false;
            AGX_TEXTURE_GEN9_pack(tex.opaque, &v);
         }
      }
   }
   memcpy(h->map + (uint64_t)index * HK_ISIM_HEAP_ENTRY, &tex, sizeof(tex));
}

/* The native sampler element `index` of sampler binding `binding` names, or
 * false where it names none. */
static bool
hk_isim_heaps_native_sampler(struct hk_device *dev,
                             const struct hk_descriptor_set *set,
                             uint32_t binding, uint32_t index,
                             uint8_t smp[HK_ISIM_HEAP_ENTRY])
{
   const struct hk_descriptor_set_binding_layout *b = &set->layout->binding[binding];
   struct hk_sampled_image_descriptor entry;
   const uint64_t offset = b->offset + (uint64_t)index * b->stride;
   if (offset + sizeof(entry) > set->size)
      return false;
   memcpy(&entry, (const uint8_t *)set->mapped_ptr + offset, sizeof(entry));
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
   memcpy(h->map + ((uint64_t)h->texture_count + entry) * HK_ISIM_HEAP_ENTRY,
          smp, sizeof(smp));
   memcpy(h->sampler_shadow + entry * HK_ISIM_HEAP_ENTRY, smp, sizeof(smp));
   if (written && index > h->sampler_high)
      h->sampler_high = index;
}

/* Refresh the entries a vkUpdateDescriptorSets write changed, following the
 * write into consecutive bindings as Vulkan does. */
static void
hk_isim_heaps_write(struct hk_descriptor_set *set,
                    const VkWriteDescriptorSet *write)
{
   struct hk_isim_heaps *h = set->isim_heaps;
   struct hk_device *dev = container_of(set->base.device, struct hk_device, vk);
   const bool image = write->descriptorType == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
   if ((!image && write->descriptorType != VK_DESCRIPTOR_TYPE_SAMPLER) ||
       !write->pImageInfo)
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
      if (image && binding == h->texture_binding && elem < h->texture_count) {
         VK_FROM_HANDLE(hk_image_view, view, write->pImageInfo[k].imageView);
         hk_isim_heaps_texture(set, h, elem, view);
      } else if (!image &&
                 (binding == h->sampler_binding ||
                  binding == h->compare_binding) &&
                 elem < h->sampler_count) {
         hk_isim_heaps_sampler(dev, set, h, elem, true);
      }
   }
   simple_mtx_unlock(&h->lock);
}

static void
hk_isim_heaps_break(struct hk_isim_heaps *h)
{
   if (!__atomic_exchange_n(&h->broken, true, __ATOMIC_ACQ_REL))
      mesa_loge("isim: Metal heaps lost track of a descriptor copy or template "
                "update; bindless draws will refuse");
}

static void
hk_isim_heaps_copy(struct hk_descriptor_set *dst, uint32_t binding)
{
   struct hk_isim_heaps *h = dst->isim_heaps;
   /* A copy may run into the following bindings: any at or after a mirrored
    * one may land in it. */
   if (binding <= MAX3(h->texture_binding, h->sampler_binding,
                       h->compare_binding))
      hk_isim_heaps_break(h);
}

static void
hk_isim_heaps_destroy(struct hk_device *dev, struct hk_isim_heaps *h)
{
   agx_bo_unreference(&dev->dev, h->bo);
   simple_mtx_destroy(&h->lock);
   free(h->sampler_shadow);
   free(h);
}

PUBLIC VkResult
isim_metal_heaps(VkDevice device, VkDescriptorSet descriptor_set,
                 uint32_t texture_binding, uint32_t texture_count,
                 uint32_t sampler_binding, uint32_t compare_binding,
                 uint32_t sampler_count, uint64_t out_va[2]);

PUBLIC VkResult
isim_metal_heaps(VkDevice device, VkDescriptorSet descriptor_set,
                 uint32_t texture_binding, uint32_t texture_count,
                 uint32_t sampler_binding, uint32_t compare_binding,
                 uint32_t sampler_count, uint64_t out_va[2])
{
   VK_FROM_HANDLE(hk_device, dev, device);
   VK_FROM_HANDLE(hk_descriptor_set, set, descriptor_set);
   if (!dev || !set || !set->layout || !set->mapped_ptr || !out_va)
      return VK_ERROR_INITIALIZATION_FAILED;

   const struct hk_descriptor_set_layout *layout = set->layout;
   if (!agx_descriptor_generation_is_agx3(layout->descriptor_generation) ||
       texture_binding >= layout->binding_count ||
       sampler_binding >= layout->binding_count ||
       compare_binding >= layout->binding_count ||
       texture_binding == sampler_binding ||
       texture_binding == compare_binding ||
       sampler_binding == compare_binding ||
       dev->samplers.table.desc_size != HK_ISIM_HEAP_ENTRY)
      return VK_ERROR_FEATURE_NOT_PRESENT;
   const struct hk_descriptor_set_binding_layout *tb =
      &layout->binding[texture_binding];
   const struct hk_descriptor_set_binding_layout *sb =
      &layout->binding[sampler_binding];
   const struct hk_descriptor_set_binding_layout *cb =
      &layout->binding[compare_binding];
   if (tb->type != VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE ||
       sb->type != VK_DESCRIPTOR_TYPE_SAMPLER ||
       cb->type != VK_DESCRIPTOR_TYPE_SAMPLER ||
       tb->stride < sizeof(struct hk_sampled_image_descriptor) ||
       sb->stride < sizeof(struct hk_sampled_image_descriptor) ||
       cb->stride < sizeof(struct hk_sampled_image_descriptor) ||
       !texture_count || texture_count > tb->array_size ||
       texture_count > HK_ISIM_HEAP_MAX || !sampler_count ||
       sampler_count > sb->array_size || sampler_count > cb->array_size ||
       sampler_count > HK_ISIM_HEAP_MAX)
      return VK_ERROR_FEATURE_NOT_PRESENT;

   struct hk_isim_heaps *h = __atomic_load_n(&set->isim_heaps, __ATOMIC_ACQUIRE);
   if (h) {
      if (h->texture_binding != texture_binding ||
          h->texture_count != texture_count ||
          h->sampler_binding != sampler_binding ||
          h->compare_binding != compare_binding ||
          h->sampler_count != sampler_count)
         return VK_ERROR_INITIALIZATION_FAILED;
      out_va[0] = h->textures_va;
      out_va[1] = h->samplers_va;
      return VK_SUCCESS;
   }

   h = calloc(1, sizeof(*h));
   if (!h)
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   h->texture_binding = texture_binding;
   h->sampler_binding = sampler_binding;
   h->compare_binding = compare_binding;
   h->texture_count = texture_count;
   h->sampler_count = sampler_count;
   const uint64_t samplers = HK_ISIM_HEAP_SAMPLER_FIRST + (uint64_t)h->sampler_count;
   const uint64_t size = ((uint64_t)h->texture_count + samplers) * HK_ISIM_HEAP_ENTRY;
   h->sampler_shadow = calloc(samplers, HK_ISIM_HEAP_ENTRY);
   h->bo = h->sampler_shadow ? agx_bo_create(&dev->dev, size, 0, AGX_BO_ZERO_ON_REUSE,
                                             "isim Metal heaps")
                             : NULL;
   if (!h->bo) {
      free(h->sampler_shadow);
      free(h);
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;
   }
   h->map = agx_bo_map(h->bo);
   if (!h->map || !h->bo->va) {
      agx_bo_unreference(&dev->dev, h->bo);
      free(h->sampler_shadow);
      free(h);
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;
   }
   memset(h->map + (uint64_t)h->texture_count * HK_ISIM_HEAP_ENTRY, 0,
          HK_ISIM_HEAP_SAMPLER_FIRST * HK_ISIM_HEAP_ENTRY);
   h->textures_va = h->bo->va->addr;
   h->samplers_va = h->textures_va + (uint64_t)h->texture_count * HK_ISIM_HEAP_ENTRY;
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
      return isim_metal_heaps(device, descriptor_set, texture_binding,
                              texture_count, sampler_binding, compare_binding,
                              sampler_count, out_va);
   }
   /* Nothing names a Metal texture yet (the runtime's contract): every
    * texture entry starts as the null texture. Samplers carry no view
    * type, so read back whatever the set already holds. */
   for (uint32_t i = 0; i < h->texture_count; i++)
      hk_isim_heaps_texture(set, h, i, NULL);
   for (uint32_t i = 0; i < h->sampler_count; i++)
      hk_isim_heaps_sampler(dev, set, h, i, false);
   simple_mtx_unlock(&h->lock);

   out_va[0] = h->textures_va;
   out_va[1] = h->samplers_va;
   return VK_SUCCESS;
}
