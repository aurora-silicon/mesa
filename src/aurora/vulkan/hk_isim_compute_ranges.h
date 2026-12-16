/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Launch tables of an imported compute recipe (hk_isim_compute_abi.h),
 * included by hk_cmd_buffer.c after isim_const_sampler. The runtime pushes
 * one 64-bit word per resource: each buffer's biased address, the bounds of
 * each buffer a range loads from, each texture's index with its Metal
 * texture type and each bound sampler's index, then, for a kernel that reads
 * the stage-in region, the region as two uvec4 (origin, size, each with a
 * zero w). Everything else comes from the recipe and the dispatch.
 */
#include "hk_isim_compute_abi.h"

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
 * A nil texture reads zeros and drops its writes. */
static bool
isim_cs_texel_buffer(const struct hk_descriptor_set *set, enum agx_descriptor_generation gen,
                     uint32_t index, bool storage, struct hk_native_texture_descriptor *tex,
                     struct hk_native_pbe_descriptor *pbe, uint64_t *info)
{
   const unsigned binding = storage ? 6 : 5;
   struct hk_g17p_buffer_texture_metadata meta;
   const size_t size = AGX_G17P_BUFFER_TEXTURE_METADATA_OFFSET + sizeof(meta);
   static_assert(sizeof(*tex) == 32 && sizeof(*pbe) == 32, "AGX3 texel buffer record");
   if (set->layout->binding_count <= binding)
      return false;
   const struct hk_descriptor_set_binding_layout *b = &set->layout->binding[binding];
   const uint64_t offset = b->offset + (uint64_t)index * b->stride;
   if (b->type != (storage ? VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER
                           : VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER) ||
       index >= b->array_size || b->stride < size || offset > set->size ||
       set->size - offset < size)
      return false;
   *info = 0;
   if (!index)
      return hk_set_null_native_texture(gen, tex) &&
             (!storage || hk_set_null_native_pbe(gen, pbe));

   const uint8_t *src = (const uint8_t *)set->mapped_ptr + offset;
   memcpy(tex, src, sizeof(*tex));
   if (storage)
      memcpy(pbe, src + sizeof(*tex), sizeof(*pbe));
   memcpy(&meta, src + AGX_G17P_BUFFER_TEXTURE_METADATA_OFFSET, sizeof(meta));
   if (meta.offset_el || meta.sparse ||
       (meta.rgb32 != AGX_G17P_BUFFER_TEXTURE_RAW_NONE &&
        meta.rgb32 != AGX_G17P_BUFFER_TEXTURE_RAW_RGBA32))
      return false;
   *info = meta.elements;
   return true;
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
 * array. A nil texture reads zeros and drops its writes. */
static bool
isim_cs_image(const struct hk_descriptor_set *set, enum agx_descriptor_generation gen,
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
      return false;
   *info = 0;
   const unsigned binding = storage ? 1 : 0;
   const size_t size = storage ? sizeof(struct hk_storage_image_descriptor)
                               : sizeof(struct hk_sampled_image_descriptor);
   if (set->layout->binding_count <= binding || type > ISIM_MTL_TEXTURE_2D_MS_ARRAY)
      return false;
   const struct hk_descriptor_set_binding_layout *b = &set->layout->binding[binding];
   const uint64_t offset = b->offset + (uint64_t)index * b->stride;
   if (b->type != (storage ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
                           : VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE) ||
       index >= b->array_size || b->stride < size || offset > set->size ||
       set->size - offset < size)
      return false;
   if (!index)
      return hk_set_null_native_texture(gen, tex) &&
             (!storage || hk_set_null_native_pbe(gen, pbe));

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
      if (atomic && (view.compressed || view.extended))
         return false;
      /* Every level past 0 starts past offset 0: without its offset in the
       * sideband there is nothing to add. Apple's 1D atomics address texel
       * x at the descriptor's address plus x texels, which is level 0 only;
       * Metal makes no mipmapped 1D texture. */
      if (software && view.first_level && (!level || type == ISIM_MTL_TEXTURE_1D))
         return false;
      ISIM_CS_REDIMENSION(TEXTURE_GEN9, view);
      /* Apple's layered addressing counts 4-byte texels in the GPU tiling,
       * the tiling hk gives writeable images: refuse any other. */
      if (software_layered &&
          (view.layout != AGX_LAYOUT_GPU || view.channels != AGX_CHANNELS_R32 ||
           !isim_cs_gen9_layered_word(view.width, view.height, view.page_aligned_layers,
                                      view.first_level, level << 7, layer_stride << 7,
                                      info)))
         return false;
   } else {
      agx_unpack(NULL, tex->opaque, TEXTURE_GEN10, view);
      /* g17s atomics find texels through this descriptor, and Apple's
       * name the array: a layered image hk keeps as 3D has no such form. */
      if (atomic && (view.compressed || view.extended ||
                     (layered && view.dimension == AGX_TEXTURE_DIMENSION_3D)))
         return false;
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
            return false; /* clamped: the layer count is lost */
         const uint32_t layers = slices >> level;
         if (!layers || layers << level != slices)
            return false;
         w[0] = (w[0] & ~0xfu) | AGX_TEXTURE_DIMENSION_2D_ARRAY;
         w[3] = (w[3] & ~(0xffffu << 12)) | ((layers - 1) << 12);
      } else if (dim != AGX_TEXTURE_DIMENSION_2D_ARRAY) {
         return false;
      }
   }
   return true;
}

static bool
isim_cs_sampler(struct hk_device *dev, const struct hk_descriptor_set *set,
                uint32_t index, struct agx_native_sampler_descriptor *out)
{
   const unsigned binding = 2;
   if (set->layout->binding_count <= binding)
      return false;
   const struct hk_descriptor_set_binding_layout *b = &set->layout->binding[binding];
   const uint64_t offset = b->offset + (uint64_t)index * b->stride;
   struct hk_sampled_image_descriptor entry;
   if (b->type != VK_DESCRIPTOR_TYPE_SAMPLER || index >= b->array_size ||
       b->stride < sizeof(entry) || offset > set->size || set->size - offset < sizeof(entry))
      return false;
   memcpy(&entry, (const uint8_t *)set->mapped_ptr + offset, sizeof(entry));
   const uint16_t heap = hk_sampler_heap_index(set->layout->native_sampler_indices,
                                               entry.sw.sampler_index);
   if (heap == UINT16_MAX || dev->samplers.table.desc_size != sizeof(*out))
      return false;
   const void *src = hk_descriptor_table_entry(&dev->samplers.table, heap);
   if (!src)
      return false;
   memcpy(out, src, sizeof(*out));
   return true;
}

/* {m, s} with floor(n / d) == hi32(n * m + n) >> s for every n < 2^31: the
 * divisor Apple's kernels read per threads-per-threadgroup value d. */
static void
isim_cs_divider(uint32_t d, uint32_t out[2])
{
   if (d == 1) {
      out[0] = UINT32_MAX;
      out[1] = 0;
      return;
   }
   const unsigned shift = util_logbase2_ceil(d) - 1;
   out[0] = (uint32_t)(DIV_ROUND_UP(UINT64_C(1) << (32 + shift), d) - 1);
   out[1] = shift;
}

bool
hk_isim_compute_ranges(struct hk_cmd_buffer *cmd, const struct hk_shader *s,
                       struct agx3_ioto_uniform_range *ranges, size_t *count)
{
   if (!cmd)
      return false; /* No bound resources at prewarm time. */

   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const enum agx_chip chip = dev->dev.chip;
   const enum agx_descriptor_generation gen = agx_chip_descriptor_generation(chip);
   const struct isim_compute *c = isim_compute_for(s->info.isim_compute);
   struct hk_descriptor_state *desc = &cmd->state.cs.descriptors;
   if (!c || !agx_descriptor_generation_is_agx3(gen) ||
       agx_chip_sampler_heap_element_size(chip) != sizeof(struct agx_native_sampler_descriptor))
      return false;
   const uint64_t need = c->words == 32 ? UINT64_MAX : BITFIELD64_MASK(2 * c->words);
   if ((desc->push_written_dwords & need) != need)
      return false;
   uint64_t push[ISIM_CS_MAX_WORDS];
   memcpy(push, desc->root.push, 8 * c->words);

   /* Invert pipeline::address_word. BufferBounds is (bind offset, length). */
   uint64_t address[31], avail[31] = {0};
   unsigned w = 0;
   for (unsigned i = 0; i < c->nbuf; i++) {
      address[i] = push[w++] + (UINT64_C(1) << 31);
      if (address[i] >= (UINT64_C(1) << 48))
         return false;
   }
   for (unsigned i = 0; i < c->nbuf; i++) {
      if (c->buffers[i].access & ISIM_CS_ACCESS_BOUNDS) {
         const uint32_t lo = push[w], len = push[w] >> 32;
         avail[i] = lo <= len ? len - lo : 0;
         w++;
      }
   }

   uint64_t tables[4] = {0}; /* textures, images, samplers, heap words */
   const struct hk_descriptor_set *set = desc->sets[1];
   if ((c->ntex || c->nsmp) &&
       (!set || !set->layout || !set->mapped_ptr ||
        set->layout->descriptor_generation != gen ||
        (desc->buffer_active | desc->push_active) & BITFIELD_BIT(1)))
      return false;
   if (c->ntex) {
      struct hk_native_texture_descriptor tex[ISIM_CS_MAX_WORDS];
      struct hk_native_pbe_descriptor pbe[ISIM_CS_MAX_WORDS];
      uint64_t info[ISIM_CS_MAX_WORDS];
      memset(tex, 0, sizeof(tex[0]) * c->ntex);
      memset(pbe, 0, sizeof(pbe[0]) * c->ntex);
      bool images = false;
      for (unsigned i = 0; i < c->ntex; i++) {
         images |= !!(c->textures[i].access & ISIM_CS_ACCESS_WRITE);
         if (!isim_cs_image(set, gen, push[w++], c->textures[i].access, &tex[i], &pbe[i],
                            &info[i]))
            return false;
      }
      /* The texture and image tables double as the heap's descriptors:
       * all are in recipe order, which is each texture's heap index. */
      tables[0] = hk_pool_upload(cmd, tex, c->ntex * sizeof(tex[0]), 32);
      tables[3] = hk_pool_upload(cmd, info, c->ntex * sizeof(info[0]), 8);
      if (!tables[0] || !tables[3] ||
          (images && !(tables[1] = hk_pool_upload(cmd, pbe, c->ntex * sizeof(pbe[0]), 32))))
         return false;
   }
   if (c->nsmp + c->nword) {
      struct agx_native_sampler_descriptor smp[ISIM_CS_MAX_SAMPLERS];
      for (unsigned i = 0; i < c->nsmp; i++) {
         if (!isim_cs_sampler(dev, set, (uint32_t)push[w++], &smp[i]))
            return false;
      }
      for (unsigned i = 0; i < c->nword; i++) {
         if (!isim_const_sampler(chip, c->constexprs[i], &smp[c->nsmp + i]))
            return false;
      }
      tables[2] = hk_pool_upload(cmd, smp, (c->nsmp + c->nword) * sizeof(smp[0]), 32);
      if (!tables[2])
         return false;
   }
   /* Apple's fetch reads setStageInRegion's six words, origin then size. */
   uint64_t region = 0;
   if (c->flags & ISIM_CS_FLAG_STAGE_IN) {
      uint32_t pushed[8], words[ISIM_CS_STAGE_IN_BYTES / 4];
      memcpy(pushed, push + w, sizeof(pushed));
      w += ISIM_CS_STAGE_IN_WORDS;
      memcpy(words, pushed, 12);
      memcpy(words + 3, pushed + 4, 12);
      region = hk_pool_upload(cmd, words, sizeof(words), 16);
      if (!region)
         return false;
   }
   assert(w == c->words);

   /* threads per grid = A * B: (grid, 1) for dispatchThreads and
    * (threadgroups, threads per threadgroup) otherwise. An indirect
    * dispatch's group count is read by the GPU, where the root names it. */
   const uint16_t *local = s->b.info.workgroup_size;
   uint64_t grid[2] = {0}, divide = 0;
   for (unsigned i = 0; i < c->nptr; i++) {
      const unsigned src = c->pointers[i].source;
      if (src == ISIM_CS_GRID_A || src == ISIM_CS_GRID_B)
         grid[0] = 1;
      divide |= src == ISIM_CS_DIVIDE;
   }
   for (unsigned i = 0; i < c->nrange; i++) {
      if (c->ranges[i].kind == ISIM_CS_RANGE_LOAD &&
          (c->ranges[i].source == ISIM_CS_GRID_A || c->ranges[i].source == ISIM_CS_GRID_B))
         grid[0] = 1;
   }
   if (grid[0]) {
      static const uint32_t one[4] = {1, 1, 1, 0};
      const uint32_t shape[4] = {local[0], local[1], local[2], 0};
      if (cmd->state.cs.isim_threads_valid) {
         const uint32_t *t = cmd->state.cs.isim_threads;
         const uint32_t threads[4] = {t[0], t[1], t[2], 0};
         grid[0] = hk_pool_upload(cmd, threads, sizeof(threads), 16);
         grid[1] = hk_pool_upload(cmd, one, sizeof(one), 16);
      } else {
         grid[0] = desc->root.cs.group_count_addr;
         grid[1] = hk_pool_upload(cmd, shape, sizeof(shape), 16);
      }
      if (!grid[0] || (grid[0] & 3) || !grid[1])
         return false;
   }
   if (divide) {
      /* One table per command buffer, for every Metal threadgroup extent. */
      if (!cmd->state.cs.isim_divide) {
         /* Apple's kernels look an extent d up at d - 1. */
         uint32_t table[1024][2];
         for (unsigned d = 1; d <= 1024; d++)
            isim_cs_divider(d, table[d - 1]);
         cmd->state.cs.isim_divide = hk_pool_upload(cmd, table, sizeof(table), 16);
      }
      divide = cmd->state.cs.isim_divide;
      if (!divide || local[0] > 1024 || local[1] > 1024 || local[2] > 1024)
         return false;
   }

   const bool rt = c->flags & ISIM_CS_FLAG_RAY_TRACING;
   uint64_t runtime[HK_GEN1_RQ_APPLE_WORDS] = {0};
   if (rt && !hk_gen1_rq_apple_words(cmd, local, !s->info.agx3b_gen1_rq_compact, runtime))
      return false;

   size_t n = 0;
   if (c->table_bytes) {
      uint64_t table[ISIM_CS_MAX_POINTERS] = {0};
      static_assert(HK_GEN1_RQ_APPLE_WORDS * 8 == ISIM_CS_RT_TABLE_BYTES, "runtime words");
      if (rt)
         memcpy(table, runtime, sizeof(runtime));
      for (unsigned i = 0; i < c->nptr; i++) {
         const struct isim_compute_pointer *e = &c->pointers[i];
         uint64_t value;
         switch (e->source) {
         case ISIM_CS_GRID_A: value = grid[0]; break;
         case ISIM_CS_GRID_B: value = grid[1]; break;
         case ISIM_CS_DIVIDE: value = divide; break;
         case ISIM_CS_STAGE_IN: value = region; break;
         case ISIM_CS_TEXTURES:
         case ISIM_CS_HEAP_TEXTURES: value = tables[0]; break;
         case ISIM_CS_HEAP_INFO: value = tables[3]; break;
         case ISIM_CS_IMAGES:
         case ISIM_CS_HEAP_IMAGES: value = tables[1]; break;
         case ISIM_CS_SAMPLERS: value = tables[2]; break;
         case ISIM_CS_CALL_RECORD: {
            static const uint8_t record[64];
            value = hk_pool_upload(cmd, record, sizeof(record), 16);
            if (!value)
               return false;
            break;
         }
         default:
            value = address[isim_cs_buffer(c, e->source) - c->buffers];
            /* An acceleration structure bound in a buffer slot. Apple's code
             * takes its GEN1 id. A structure Apple's code cannot reach
             * through the AS table (no aligned image) fails the dispatch. */
            if (rt) {
               const uint32_t as_id = hk_gen1_as_id_at(dev, value);
               if (as_id == UINT32_MAX)
                  return false;
               if (as_id)
                  value = as_id;
            }
            break;
         }
         table[e->offset / 8] = value;
      }
      ranges[n] = (struct agx3_ioto_uniform_range){
         .start_halfs = c->table_start, .size_halfs = c->table_bytes / 2,
         .address = hk_pool_upload(cmd, table, c->table_bytes, 8),
      };
      if (!ranges[n++].address)
         return false;
   }

   uint64_t block = 0;
   if (c->block_bytes) {
      uint32_t values[256] = {0};
      for (unsigned i = 0; i < c->nconst; i++) {
         const struct isim_compute_constant *k = &c->constants[i];
         uint32_t v = 0;
         if (k->type == ISIM_CS_LOCAL_ARGUMENT_OFFSET) {
            v = c->tg_offset[k->index];
         } else {
            for (unsigned t = 0; t < c->ntex; t++) {
               if (c->textures[t].slot == k->index)
                  v = t;
            }
         }
         values[k->offset / 4] = v;
      }
      block = hk_pool_upload(cmd, values, c->block_bytes, 16);
      if (!block)
         return false;
   }
   for (unsigned i = 0; i < c->nrange; i++) {
      const struct isim_compute_range *e = &c->ranges[i];
      uint64_t address_of = 0;
      if (e->kind == ISIM_CS_RANGE_LITERAL) {
         address_of = hk_pool_upload(cmd, c->literals + e->offset, 2 * e->count, 4);
      } else if (e->source == ISIM_CS_RT_REQUEST) {
         address_of = runtime[6]; /* the request word, state + 0x40000 */
      } else if (e->source == ISIM_CS_RT_SCALAR) {
         static const uint32_t scalar = 0;
         address_of = hk_pool_upload(cmd, &scalar, sizeof(scalar), 4);
      } else if (e->kind == ISIM_CS_RANGE_CONSTANTS) {
         address_of = block + e->offset;
      } else if (e->source == ISIM_CS_GRID_A || e->source == ISIM_CS_GRID_B) {
         if (e->offset + 2 * e->count > 16)
            return false;
         address_of = grid[e->source == ISIM_CS_GRID_B] + e->offset;
      } else if (e->source == ISIM_CS_STAGE_IN) {
         address_of = region + e->offset; /* inside the region: decoded */
      } else {
         /* Metal leaves a read past the buffer undefined. Read zeros
          * instead of whatever memory follows it. */
         const unsigned b = isim_cs_buffer(c, e->source) - c->buffers;
         if ((address[b] + e->offset) & 3)
            return false;
         if (e->offset + 2 * e->count <= avail[b]) {
            address_of = address[b] + e->offset;
         } else {
            static const uint8_t zeros[1024];
            address_of = hk_pool_upload(cmd, zeros, 2 * e->count, 4);
         }
      }
      if (!address_of)
         return false;
      ranges[n++] = (struct agx3_ioto_uniform_range){
         .start_halfs = e->start, .size_halfs = e->count, .address = address_of,
      };
   }
   *count = n;
   return true;
}
