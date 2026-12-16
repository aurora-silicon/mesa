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
 * zero w, or an indirect region's address: hk_isim_compute_abi.h), then the
 * bind stride of each buffer a dynamic-stride layout fetches from. Everything
 * else comes from the recipe and the dispatch.
 */
#include "hk_isim_compute_abi.h"
#include "hk_isim_image.h"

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

   uint64_t tables[3] = {0}; /* textures, images, samplers */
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
      /* Bound textures read through the heaps take their entries in the
       * Metal heaps of set 1 (each texture's resource index, written to
       * its ImageHeapIndex constant below); the forms above only check
       * that this kernel's use of each has one. */
      tables[0] = hk_pool_upload(cmd, tex, c->ntex * sizeof(tex[0]), 32);
      if (!tables[0] ||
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
   /* Apple's fetch reads setStageInRegion's six words, origin then size:
    * the constant program from source 40's pointer and main from uniforms
    * a range loads from it, both by the GPU at launch. An indirect region
    * (MTLStageInRegionIndirectArguments, the same six words) is read where
    * the buffer holds it, after whatever wrote it. */
   uint64_t region = 0;
   if (c->flags & ISIM_CS_FLAG_STAGE_IN) {
      uint32_t pushed[8], words[ISIM_CS_STAGE_IN_BYTES / 4];
      memcpy(pushed, push + w, sizeof(pushed));
      w += ISIM_CS_STAGE_IN_WORDS;
      if (pushed[3] == ISIM_CS_STAGE_IN_INDIRECT) {
         region = pushed[0] | (uint64_t)pushed[1] << 32;
         if (!region || (region & 3) || region >= (UINT64_C(1) << 48) ||
             (pushed[2] | pushed[4] | pushed[5] | pushed[6] | pushed[7]))
            return false;
      } else {
         if (pushed[3] || pushed[7])
            return false;
         memcpy(words, pushed, 12);
         memcpy(words + 3, pushed + 4, 12);
         region = hk_pool_upload(cmd, words, sizeof(words), 16);
         if (!region)
            return false;
      }
   }
   /* A dynamic-stride layout's bind stride, in bytes (the low 32 bits of
    * attributeStride), by buffer. */
   uint32_t stride[31] = {0};
   for (unsigned i = 0; i < c->nbuf; i++) {
      if (c->buffers[i].access & ISIM_CS_ACCESS_STRIDE)
         stride[i] = (uint32_t)push[w++];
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
   /* Function table directory: table k's base, less the bias main adds. */
   uint64_t directory = 0;
   if (c->ntables) {
      uint64_t dir[ISIM_CS_MAX_TABLES];
      for (unsigned k = 0; k < c->ntables; k++) {
         const unsigned b = isim_cs_buffer(c, c->tables[k]) - c->buffers;
         dir[k] = address[b] - ISIM_CS_TABLE_BIAS;
      }
      directory = hk_pool_upload(cmd, dir, 8 * c->ntables, 8);
      if (!directory)
         return false;
   }

   size_t n = 0;
   if (c->table_bytes) {
      uint64_t table[ISIM_CS_MAX_POINTERS] = {0};
      static_assert(HK_GEN1_RQ_APPLE_WORDS * 8 == ISIM_CS_RT_TABLE_BYTES, "runtime words");
      if (rt)
         memcpy(table, runtime, sizeof(runtime));
      for (unsigned i = 0; i < c->nptr; i++) {
         const struct isim_compute_pointer *e = &c->pointers[i];
         uint64_t value;
         /* ISF1 kernels: the function call context (see the decoder). */
         const int slot = c->ntables ? isim_cs_table_slot(e->source) : -1;
         const bool context = c->ntables && (e->source == ISIM_CS_DIRECTORY || slot >= 0);
         switch (context ? ~0u : e->source) {
         case ~0u: value = slot >= 0 ? (uint64_t)slot : directory; break;
         case ISIM_CS_GRID_A: value = grid[0]; break;
         case ISIM_CS_GRID_B: value = grid[1]; break;
         case ISIM_CS_DIVIDE: value = divide; break;
         case ISIM_CS_STAGE_IN: value = region; break;
         case ISIM_CS_CALL_RECORD: {
            static const uint8_t record[64];
            value = hk_pool_upload(cmd, record, sizeof(record), 16);
            if (!value)
               return false;
            break;
         }
         case ISIM_CS_TEXTURES: value = tables[0]; break;
         case ISIM_CS_IMAGES: value = tables[1]; break;
         case ISIM_CS_SAMPLERS: value = tables[2]; break;
         case ISIM_CS_HEAP_TEXTURES:
         case ISIM_CS_HEAP_IMAGES:
         case ISIM_CS_HEAP_INFO:
         case ISIM_CS_HEAP_SAMPLERS:
            /* A kernel reading the sampler heap names its own sampler
             * states (constexpr, then implicit: its constexpr words) as
             * heap indices 0..n-1 and binds no samplers. */
            value = e->source == ISIM_CS_HEAP_TEXTURES
                       ? hk_isim_heap_va(desc->sets[1], HK_ISIM_HEAP_TEXTURES)
                    : e->source == ISIM_CS_HEAP_IMAGES
                       ? hk_isim_heap_va(desc->sets[1], HK_ISIM_HEAP_IMAGES)
                    : e->source == ISIM_CS_HEAP_INFO
                       ? hk_isim_heap_va(desc->sets[1], HK_ISIM_HEAP_INFO)
                       : (c->nsmp ? 0
                                  : isim_heap_samplers(cmd, desc->sets[1],
                                                       c->constexprs, c->nword));
            if (!value) {
               mesa_loge("isim: kernel reads a Metal heap set 1 has not, or "
                         "one with an entry it cannot state");
               return false;
            }
            break;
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
         } else if (k->type == ISIM_CS_ATTRIBUTE_STRIDE) {
            v = stride[isim_cs_buffer(c, k->index) - c->buffers]; /* decoded */
         } else {
            /* ImageHeapIndex: the texture's index in the Metal heaps, its
             * pushed resource index; 0 for the index nothing reads. An
             * element past the heaps (a level run) has no entry there. */
            for (unsigned t = 0; t < c->ntex; t++) {
               if (c->textures[t].slot == k->index)
                  v = (uint32_t)push[c->nbuf + c->nbounds + t];
            }
            if (v >= hk_isim_heap_textures(set))
               return false;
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
