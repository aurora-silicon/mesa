/* SPDX-License-Identifier: MIT
 *
 * Metal-indexed descriptor heaps for Apple-compiled argument-buffer stages.
 *
 * A stage that reads a tier-2 argument buffer is compiled in heap mode. Its
 * textures and samplers are 64-bit handles whose low word indexes the
 * texture heap (pointer slot 47) or the sampler heap (pointer slot 52). In
 * an argument buffer the handle is the guest's gpuResourceID, whose low word
 * is the resource's index in the runtime's set 1 (binding 0 textures,
 * binding 2 samplers), not hk's own heap index. The runtime therefore places
 * each texture and sampler here at its resource index as it places it in set
 * 1 (isim_heap_texture(), isim_heap_sampler()), and heap-mode draws point
 * slots 47 and 52 at these tables. Index 0 is nil: the null texture and a
 * default sampler.
 *
 * Through the sampler heap a stage also samples its own constant samplers
 * (GPU_LD_MD's constant sampler words): the handle of constant k is k. A
 * stage with constant samplers therefore reads a mirror of the sampler heap
 * that holds its constants at indices 0 .. count - 1, one mirror per
 * distinct constant list, written with every placement for as long as the
 * device lives. Consumers place samplers at ISIM_HEAP_FIRST_SAMPLER or above,
 * which no stage's constants reach.
 */
#pragma once

#include "hk_isim.h"
#include "hk_sampler.h"

#define ISIM_HEAP_TEXTURE_BYTES 32
#define ISIM_HEAP_SAMPLER_BYTES 32
#define ISIM_HEAP_SAMPLER_TABLE ((size_t)ISIM_HEAP_SAMPLERS * ISIM_HEAP_SAMPLER_BYTES)

static_assert(sizeof(struct agx_native_texture_descriptor) == ISIM_HEAP_TEXTURE_BYTES,
              "Metal-indexed texture heap stride");
static_assert(sizeof(struct agx_native_sampler_descriptor) == ISIM_HEAP_SAMPLER_BYTES,
              "Metal-indexed sampler heap stride");
static_assert(ISIM_HEAP_FIRST_SAMPLER >= ISIM_STAGE_CONSTANT_SAMPLERS,
              "constant samplers stay below the placed ones");

/* The default sampler of an index no sampler state holds: nearest, clamp to
 * edge, no mipmapping. A shader samples through it only with a nil handle. */
static bool
isim_heap_default_sampler(enum agx_chip chip, struct agx_native_sampler_descriptor *out)
{
   const struct agx_native_sampler_state state = {
      .maximum_lod = 1000.0f,
      .maximum_anisotropy = 1,
      .magnify = AGX_FILTER_NEAREST,
      .minify = AGX_FILTER_NEAREST,
      .mip_filter = AGX_MIP_FILTER_NONE,
      .wrap_s = AGX_WRAP_CLAMP_TO_EDGE,
      .wrap_t = AGX_WRAP_CLAMP_TO_EDGE,
      .wrap_r = AGX_WRAP_CLAMP_TO_EDGE,
      .compare_func = AGX_COMPARE_FUNC_LEQUAL,
      .border_colour = AGX_BORDER_COLOUR_TRANSPARENT_BLACK,
      .reduction_mode = AGX_NATIVE_SAMPLER_REDUCTION_WEIGHTED_AVERAGE,
   };
   return agx_pack_native_sampler(chip, out, &state);
}

/* Allocate both tables at full capacity on first use, so their addresses
 * never move: textures, then samplers. */
static bool
isim_heap_init_locked(struct hk_device *dev)
{
   simple_mtx_assert_locked(&dev->isim_heap.lock);
   if (dev->isim_heap.bo)
      return true;

   const enum agx_chip chip = dev->dev.chip;
   const enum agx_descriptor_generation gen = agx_chip_descriptor_generation(chip);
   struct agx_native_texture_descriptor null_texture;
   struct agx_native_sampler_descriptor sampler;
   if (!agx_descriptor_generation_is_agx3(gen) ||
       agx_chip_sampler_heap_element_size(chip) != ISIM_HEAP_SAMPLER_BYTES ||
       !hk_set_null_native_texture(gen, &null_texture) ||
       !isim_heap_default_sampler(chip, &sampler))
      return false;

   const size_t textures = (size_t)ISIM_HEAP_TEXTURES * ISIM_HEAP_TEXTURE_BYTES;
   struct agx_bo *bo = agx_bo_create(&dev->dev, textures + ISIM_HEAP_SAMPLER_TABLE, 0, 0,
                                     "iSim argument-buffer heaps");
   if (!bo)
      return false;
   uint8_t *map = agx_bo_map(bo);
   if (!map) {
      agx_bo_unreference(&dev->dev, bo);
      return false;
   }
   for (unsigned i = 0; i < ISIM_HEAP_TEXTURES; ++i)
      memcpy(map + (size_t)i * ISIM_HEAP_TEXTURE_BYTES, &null_texture, sizeof(null_texture));
   for (unsigned i = 0; i < ISIM_HEAP_SAMPLERS; ++i)
      memcpy(map + textures + (size_t)i * ISIM_HEAP_SAMPLER_BYTES, &sampler, sizeof(sampler));
   dev->isim_heap.map = map;
   dev->isim_heap.bo = bo;
   return true;
}

static uint8_t *
isim_heap_samplers_locked(struct hk_device *dev)
{
   return dev->isim_heap.map + (size_t)ISIM_HEAP_TEXTURES * ISIM_HEAP_TEXTURE_BYTES;
}

/* The sampler heap mirror for `constants`: the placed samplers, with the
 * constant samplers at 0 .. count - 1 and the default sampler up to
 * ISIM_HEAP_FIRST_SAMPLER. Made on first use, kept until the device goes. */
static uint64_t
isim_heap_mirror_locked(struct hk_device *dev, const uint64_t *constants, unsigned count)
{
   for (unsigned m = 0; m < dev->isim_heap.mirror_count; ++m) {
      if (dev->isim_heap.mirrors[m].count == count &&
          !memcmp(dev->isim_heap.mirrors[m].constants, constants, count * sizeof(constants[0])))
         return dev->isim_heap.mirrors[m].bo->va->addr;
   }

   struct agx_native_sampler_descriptor desc[ISIM_HEAP_FIRST_SAMPLER];
   if (dev->isim_heap.mirror_count >= ARRAY_SIZE(dev->isim_heap.mirrors) ||
       count > ARRAY_SIZE(dev->isim_heap.mirrors[0].constants) ||
       !isim_heap_default_sampler(dev->dev.chip, &desc[0]))
      return 0;
   for (unsigned i = 1; i < ARRAY_SIZE(desc); ++i)
      desc[i] = desc[0];
   for (unsigned i = 0; i < count; ++i) {
      if (!isim_const_sampler(dev->dev.chip, constants[i], &desc[i]))
         return 0;
   }

   struct agx_bo *bo = agx_bo_create(&dev->dev, ISIM_HEAP_SAMPLER_TABLE, 0, 0,
                                     "iSim constant sampler heap");
   uint8_t *map = bo ? agx_bo_map(bo) : NULL;
   if (!map) {
      agx_bo_unreference(&dev->dev, bo);
      return 0;
   }
   memcpy(map, isim_heap_samplers_locked(dev), ISIM_HEAP_SAMPLER_TABLE);
   memcpy(map, desc, sizeof(desc));

   unsigned m = dev->isim_heap.mirror_count++;
   memcpy(dev->isim_heap.mirrors[m].constants, constants, count * sizeof(constants[0]));
   dev->isim_heap.mirrors[m].count = count;
   dev->isim_heap.mirrors[m].bo = bo;
   dev->isim_heap.mirrors[m].map = map;
   return bo->va->addr;
}

/* The GPU address of the texture heap (sampler = false) or of the sampler
 * heap a stage with `count` constant samplers reads, or 0, which refuses the
 * draw: where the heaps cannot be allocated, where no consumer has placed a
 * resource (a runtime that does not place them, whose handles would all read
 * nil), and where a consumer offered a sampler index below
 * ISIM_HEAP_FIRST_SAMPLER (one that numbers samplers from 1, whose low
 * indices a stage's constant samplers shadow). */
static uint64_t
isim_heap_address(struct hk_device *dev, bool sampler, const uint64_t *constants,
                  unsigned count)
{
   uint64_t va = 0;
   simple_mtx_lock(&dev->isim_heap.lock);
   if (dev->isim_heap.placed && !dev->isim_heap.low_sampler && isim_heap_init_locked(dev)) {
      if (!sampler)
         va = dev->isim_heap.bo->va->addr;
      else if (count)
         va = isim_heap_mirror_locked(dev, constants, count);
      else
         va = dev->isim_heap.bo->va->addr + (uint64_t)ISIM_HEAP_TEXTURES * ISIM_HEAP_TEXTURE_BYTES;
   }
   simple_mtx_unlock(&dev->isim_heap.lock);
   return va;
}

static bool
isim_heap_write(struct hk_device *dev, bool sampler, uint32_t index, const void *desc)
{
   simple_mtx_lock(&dev->isim_heap.lock);
   const bool ok = isim_heap_init_locked(dev);
   dev->isim_heap.placed |= ok;
   if (ok && sampler) {
      const size_t offset = (size_t)index * ISIM_HEAP_SAMPLER_BYTES;
      memcpy(isim_heap_samplers_locked(dev) + offset, desc, ISIM_HEAP_SAMPLER_BYTES);
      if (index >= ISIM_HEAP_FIRST_SAMPLER) {
         for (unsigned m = 0; m < dev->isim_heap.mirror_count; ++m)
            memcpy(dev->isim_heap.mirrors[m].map + offset, desc, ISIM_HEAP_SAMPLER_BYTES);
      }
   } else if (ok) {
      memcpy(dev->isim_heap.map + (size_t)index * ISIM_HEAP_TEXTURE_BYTES, desc,
             ISIM_HEAP_TEXTURE_BYTES);
   }
   simple_mtx_unlock(&dev->isim_heap.lock);
   return ok;
}

static void
isim_heap_finish(struct hk_device *dev)
{
   for (unsigned m = 0; m < dev->isim_heap.mirror_count; ++m)
      agx_bo_unreference(&dev->dev, dev->isim_heap.mirrors[m].bo);
   agx_bo_unreference(&dev->dev, dev->isim_heap.bo);
   simple_mtx_destroy(&dev->isim_heap.lock);
}

/* Place the sampled descriptor of `view`'s first plane at texture resource
 * index `index` (1 .. ISIM_HEAP_TEXTURES - 1), or the null texture where
 * `view` is VK_NULL_HANDLE. The caller keeps an index that work in flight
 * reads unchanged, as it does for its set 1 element. */
PUBLIC bool
isim_heap_texture(VkDevice device, uint32_t index, VkImageView view);

PUBLIC bool
isim_heap_texture(VkDevice device, uint32_t index, VkImageView view)
{
   VK_FROM_HANDLE(hk_device, dev, device);
   VK_FROM_HANDLE(hk_image_view, iview, view);
   if (!dev || !index || index >= ISIM_HEAP_TEXTURES)
      return false;

   const enum agx_descriptor_generation gen =
      agx_chip_descriptor_generation(dev->dev.chip);
   struct agx_native_texture_descriptor tex;
   if (iview) {
      tex = iview->planes[0].sampled;
      if (!isim_metal_texture(
             gen, iview->vk.view_type == VK_IMAGE_VIEW_TYPE_2D_ARRAY, &tex))
         return false;
   } else if (!hk_set_null_native_texture(gen, &tex)) {
      return false;
   }
   return isim_heap_write(dev, false, index, &tex);
}

/* Place `sampler`'s native descriptor at sampler resource index `index`
 * (ISIM_HEAP_FIRST_SAMPLER .. ISIM_HEAP_SAMPLERS - 1), or the default
 * sampler where it is VK_NULL_HANDLE. Lower indices are refused: there a
 * stage's constant samplers answer. */
/* `metal` is the sampler state's word, the high half of its resource ID
 * (metal2vulkan SamplerWord): the pixel-coordinate and border-colour state
 * the Vulkan sampler leaves out, applied as a bound sampler's is
 * (isim_metal_sampler_word()). A comparing state is placed as its
 * comparison sampler, so its compare function is that sampler's already. */
PUBLIC bool
isim_heap_sampler(VkDevice device, uint32_t index, VkSampler sampler, uint32_t metal);

PUBLIC bool
isim_heap_sampler(VkDevice device, uint32_t index, VkSampler sampler, uint32_t metal)
{
   VK_FROM_HANDLE(hk_device, dev, device);
   VK_FROM_HANDLE(hk_sampler, state, sampler);
   if (!dev || index >= ISIM_HEAP_SAMPLERS)
      return false;
   if (index < ISIM_HEAP_FIRST_SAMPLER) {
      if (index) {
         simple_mtx_lock(&dev->isim_heap.lock);
         dev->isim_heap.low_sampler = true;
         simple_mtx_unlock(&dev->isim_heap.lock);
      }
      return false;
   }

   struct agx_native_sampler_descriptor desc;
   if (state) {
      const void *src = state->planes[0].hw && dev->samplers.table.desc_size == sizeof(desc)
         ? hk_descriptor_table_entry(&dev->samplers.table, state->planes[0].hw->index)
         : NULL;
      if (!src)
         return false;
      memcpy(&desc, src, sizeof(desc));
   } else if (!isim_heap_default_sampler(dev->dev.chip, &desc)) {
      return false;
   }
   isim_metal_sampler_word(dev->dev.chip, metal, false, &desc);
   return isim_heap_write(dev, true, index, &desc);
}
