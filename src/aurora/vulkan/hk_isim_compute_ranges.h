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
#include "aurora/lib/agx_scs_layout.h"

static_assert(ISIM_CS_MAX_RANGES <= HK_G17P_COMPUTE_MAX_RANGES,
              "a recipe's ranges and table fit a compute launch");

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

/*
 * The runtime words of an Apple-compiled G17S (AGX3C, RIA3) ray-tracing
 * compute kernel: bytes 0..167 of its pointer table, at the same positions
 * as on GEN1 but for slot 66 (byte 120), which AGX3C kernels do not request
 * (tests/metal/native/rt_layout.md, "g17s"). Apple's kernel copies them into
 * the per-USC traversal context at 0x6000 and its clique's 48-byte
 * descriptor at 0x6100, the state m5_hw_emit_prologue()
 * (hk_nir_lower_agx3c_ray_queries.c) writes for Borealis' own ray queries,
 * so each word takes the value Borealis writes at the same place:
 *
 *   byte  slot  kernel copies it to        Borealis' value there
 *     0    56   descriptor +24             0
 *     8    42   context 0x6010             zeroed scratch VA
 *    16    43   context 0x6018             zeroed scratch VA
 *    24    46   context 0x6020             zeroed scratch VA
 *    32    47   context 0x6028             zeroed scratch VA
 *    40    49   context 0x6068             record-end VA
 *    48    50   8 bytes DMA'd to the intersect_ray address operand: 0
 *    56    51   context 0x6038             zeroed scratch VA
 *    64    59   context 0x6030             M5 AS table (hk_m5_as_id_at())
 *    72    63   descriptor +16             0
 *    80    64   context 0x6078             zeroed scratch VA
 *   112    R3   context 0x6050             end[5] (stacks_end)
 *   136,160 67  descriptor +32             zeroed scratch VA
 *   144    61   a 48-byte record: +0 to context 0x6040, +16 to 0x6008,
 *               +40 to 0x6058: agx_scs_layout_gen2_parameters()
 *   slot 62     4 bytes DMA'd to descriptor +8: the packed layout's low word
 *
 * The kernels decoded so far (intersector<> with triangle_data) do not read
 * R0..R2 (bytes 88..104) or bytes 128: zero. The kick's SCS layout is the
 * Apple table's (hk_m5_rt_apple_layout()).
 *
 * The kernel's hits come from the leaf programs of the Apple table
 * (hk_m5_rt_build_apple_tri_program()), which its command binds
 * (hk_m5_rt_fill_compute()).
 */
static bool
hk_m5_rq_apple_words(struct hk_cmd_buffer *cmd,
                     uint64_t words[HK_GEN1_RQ_APPLE_WORDS], uint32_t *scalar)
{
   struct hk_device *dev = cmd ? hk_cmd_buffer_device(cmd) : NULL;
   const struct hk_m5_rt *rt = dev ? &dev->m5_rt : NULL;
   if (!rt || !words || !scalar || !rt->enabled || !rt->as_table_uniform ||
       !dev->m5_as_table_va)
      return false;
   const uint64_t *u = agx_bo_map(rt->as_table_uniform);
   struct agx_scs_layout_gen2 scs;
   if (!u || !u[0] || !u[1] || u[2] != dev->m5_as_table_va->addr ||
       !agx_scs_layout_gen2_init(hk_m5_rt_apple_layout(rt), &scs) ||
       scs.end[5] != rt->stacks_end || scs.end[10] > rt->driver_end)
      return false;

   uint8_t parameters[48];
   agx_scs_layout_gen2_parameters(&scs, parameters);
   static const uint64_t request = 0;
   const uint64_t record = hk_pool_upload(cmd, parameters, sizeof(parameters), 16);
   const uint64_t request_at = hk_pool_upload(cmd, &request, sizeof(request), 8);
   if (!record || !request_at)
      return false;

   const uint64_t zero_va = u[0], record_end = u[1], as_table = u[2];
   memset(words, 0, HK_GEN1_RQ_APPLE_WORDS * sizeof(*words));
   words[1] = words[2] = words[3] = words[4] = zero_va;
   words[5] = record_end;
   words[6] = request_at;
   words[7] = zero_va;
   words[8] = as_table;
   words[10] = zero_va;
   words[14] = scs.end[5];
   words[17] = zero_va;
   words[18] = record;
   words[20] = zero_va;
   *scalar = (uint32_t)scs.packed;
   hk_cmd_buffer_retain_bo(cmd, rt->as_table_uniform);
   return true;
}

/* A launch the recipe cannot make here, named: the caller fails the command
 * buffer (VK_ERROR_FEATURE_NOT_PRESENT), so the log says which part. */
#define ISIM_CS_REFUSE(...)                                                    \
   do {                                                                        \
      mesa_loge("isim: compute launch refused: " __VA_ARGS__);                 \
      return false;                                                            \
   } while (0)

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
      ISIM_CS_REFUSE("no recipe, or a chip without AGX3 descriptors");
   const uint64_t need = c->words == 32 ? UINT64_MAX : BITFIELD64_MASK(2 * c->words);
   if ((desc->push_written_dwords & need) != need)
      ISIM_CS_REFUSE("the runtime pushed fewer than the recipe's %u words", c->words);
   uint64_t push[ISIM_CS_MAX_WORDS];
   memcpy(push, desc->root.push, 8 * c->words);

   /* Invert pipeline::address_word. BufferBounds is (bind offset, length). */
   uint64_t address[31], avail[31] = {0};
   unsigned w = 0;
   for (unsigned i = 0; i < c->nbuf; i++) {
      address[i] = push[w++] + (UINT64_C(1) << 31);
      if (address[i] >= (UINT64_C(1) << 48))
         ISIM_CS_REFUSE("buffer %u's address is past 48 bits", c->buffers[i].slot);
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
      ISIM_CS_REFUSE("textures or samplers without the runtime's set 1");
   if (c->ntex) {
      struct hk_native_texture_descriptor tex[ISIM_CS_MAX_WORDS];
      struct hk_native_pbe_descriptor pbe[ISIM_CS_MAX_WORDS];
      uint64_t info[ISIM_CS_MAX_WORDS];
      memset(tex, 0, sizeof(tex[0]) * c->ntex);
      memset(pbe, 0, sizeof(pbe[0]) * c->ntex);
      bool images = false;
      for (unsigned i = 0; i < c->ntex; i++) {
         images |= !!(c->textures[i].access & ISIM_CS_ACCESS_WRITE);
         const uint64_t id = push[w++];
         const char *why = isim_cs_image_refusal(set, gen, id, c->textures[i].access,
                                                 &tex[i], &pbe[i], &info[i]);
         if (why)
            ISIM_CS_REFUSE("texture slot %u (resource %u, Metal type %u, access 0x%x): %s",
                           c->textures[i].slot, (uint32_t)id, (uint32_t)(id >> 32),
                           c->textures[i].access, why);
      }
      /* Bound textures read through the heaps take their entries in the
       * Metal heaps of set 1 (each texture's resource index, written to
       * its ImageHeapIndex constant below); the forms above only check
       * that this kernel's use of each has one. */
      tables[0] = hk_pool_upload(cmd, tex, c->ntex * sizeof(tex[0]), 32);
      if (!tables[0] ||
          (images && !(tables[1] = hk_pool_upload(cmd, pbe, c->ntex * sizeof(pbe[0]), 32))))
         ISIM_CS_REFUSE("out of upload memory for the texture tables");
   }
   if (c->nsmp + c->nword) {
      struct agx_native_sampler_descriptor smp[ISIM_CS_MAX_SAMPLERS];
      for (unsigned i = 0; i < c->nsmp; i++) {
         if (!isim_cs_sampler(dev, set, (uint32_t)push[w], &smp[i]))
            ISIM_CS_REFUSE("bound sampler %u (index %u) has no native sampler", i,
                           (uint32_t)push[w]);
         w++;
      }
      for (unsigned i = 0; i < c->nword; i++) {
         if (!isim_const_sampler(chip, c->constexprs[i], &smp[c->nsmp + i]))
            ISIM_CS_REFUSE("constexpr sampler %u has no native form on this chip", i);
      }
      tables[2] = hk_pool_upload(cmd, smp, (c->nsmp + c->nword) * sizeof(smp[0]), 32);
      if (!tables[2])
         ISIM_CS_REFUSE("out of upload memory for the sampler table");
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
            ISIM_CS_REFUSE("an indirect stage-in region at an unusable address");
      } else {
         if (pushed[3] || pushed[7])
            ISIM_CS_REFUSE("a stage-in region with nonzero w words");
         memcpy(words, pushed, 12);
         memcpy(words + 3, pushed + 4, 12);
         region = hk_pool_upload(cmd, words, sizeof(words), 16);
         if (!region)
            ISIM_CS_REFUSE("out of upload memory for the stage-in region");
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
         ISIM_CS_REFUSE("no grid words (or an unaligned indirect group count)");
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
         ISIM_CS_REFUSE("no divider table for a %ux%ux%u threadgroup", local[0], local[1],
                        local[2]);
   }

   const bool rt = c->flags & ISIM_CS_FLAG_RAY_TRACING;
   const bool rt_m5 = rt && dev->dev.chip == AGX_CHIP_G17S;
   uint64_t runtime[HK_GEN1_RQ_APPLE_WORDS] = {0};
   uint32_t rt_scalar = 0;
   if (rt && !(rt_m5 ? hk_m5_rq_apple_words(cmd, runtime, &rt_scalar)
                     : hk_gen1_rq_apple_words(cmd, local, !s->info.agx3b_gen1_rq_compact, runtime)))
      ISIM_CS_REFUSE("no ray-tracing runtime words on this device");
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
         ISIM_CS_REFUSE("out of upload memory for the function table directory");
   }

   /* A kernel that names its bound textures through the Metal heaps
    * (ImageHeapIndex: every bound texture has one, compute.py) reads the
    * texture, image and info heaps at those textures' entries, each of which
    * the loop above checked in this kernel's use: only those entries can stop
    * it. A kernel without one takes resource IDs from memory (bindless) and
    * may read any entry of the heaps it reads. */
   bool bound_heap = false;
   for (unsigned i = 0; i < c->nconst; i++)
      bound_heap |= c->constants[i].type == ISIM_CS_IMAGE_HEAP_INDEX;
   uint32_t entries[ISIM_CS_MAX_WORDS];
   for (unsigned t = 0; t < c->ntex; t++)
      entries[t] = (uint32_t)push[c->nbuf + c->nbounds + t];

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
               ISIM_CS_REFUSE("out of upload memory for the call record");
            break;
         }
         case ISIM_CS_TEXTURES: value = tables[0]; break;
         case ISIM_CS_IMAGES: value = tables[1]; break;
         case ISIM_CS_SAMPLERS: value = tables[2]; break;
         case ISIM_CS_HEAP_SAMPLERS:
            /* A kernel reading the sampler heap names its own sampler
             * states (constexpr, then implicit: its constexpr words) as
             * heap indices 0..n-1 and binds no samplers. */
            value = c->nsmp ? 0
                            : isim_heap_samplers(cmd, desc->sets[1], c->constexprs,
                                                 c->nword);
            if (!value)
               ISIM_CS_REFUSE("the kernel reads the Metal sampler heap, which set 1 has "
                              "not, or beside bound samplers");
            break;
         case ISIM_CS_HEAP_TEXTURES:
         case ISIM_CS_HEAP_IMAGES:
         case ISIM_CS_HEAP_INFO: {
            const enum hk_isim_heap heap =
               e->source == ISIM_CS_HEAP_TEXTURES ? HK_ISIM_HEAP_TEXTURES
               : e->source == ISIM_CS_HEAP_IMAGES ? HK_ISIM_HEAP_IMAGES
                                                  : HK_ISIM_HEAP_INFO;
            uint32_t bad = UINT32_MAX;
            value = bound_heap
                       ? hk_isim_heap_va_at(set, heap, entries, c->ntex, &bad)
                       : hk_isim_heap_va(set, heap);
            if (!value && !bound_heap)
               bad = hk_isim_heap_first_bad(set, heap);
            if (!value && bad != UINT32_MAX)
               ISIM_CS_REFUSE("the kernel reads Metal heap source %u%s, and set 1's entry "
                              "%u there has no native form (logged when set)",
                              e->source, bound_heap ? "" : " (bindless: any entry)", bad);
            if (!value)
               ISIM_CS_REFUSE("the kernel reads Metal heap source %u, which set 1 has "
                              "not (no heaps, or a descriptor copy or template update "
                              "broke their mirror)", e->source);
            break;
         }
         default:
            value = address[isim_cs_buffer(c, e->source) - c->buffers];
            /* An acceleration structure bound in a buffer slot. Apple's code
             * takes its GEN1 id. A structure Apple's code cannot reach
             * through the AS table (no aligned image) fails the dispatch. */
            if (rt) {
               const uint32_t as_id = rt_m5 ? hk_m5_as_id_at(dev, value)
                                            : hk_gen1_as_id_at(dev, value);
               if (as_id == UINT32_MAX)
                  ISIM_CS_REFUSE("an acceleration structure the AS table cannot reach");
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
         ISIM_CS_REFUSE("out of upload memory for the pointer table");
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
               ISIM_CS_REFUSE("texture slot %u names resource %u past the Metal heaps "
                              "(%u entries)", k->index, v, hk_isim_heap_textures(set));
         }
         values[k->offset / 4] = v;
      }
      block = hk_pool_upload(cmd, values, c->block_bytes, 16);
      if (!block)
         ISIM_CS_REFUSE("out of upload memory for the constant block");
   }
   for (unsigned i = 0; i < c->nrange; i++) {
      const struct isim_compute_range *e = &c->ranges[i];
      uint64_t address_of = 0;
      if (e->kind == ISIM_CS_RANGE_LITERAL) {
         address_of = hk_pool_upload(cmd, c->literals + e->offset, 2 * e->count, 4);
      } else if (e->source == ISIM_CS_RT_REQUEST) {
         address_of = runtime[6]; /* the request word: GEN1 state + 0x40000 */
      } else if (e->source == ISIM_CS_RT_SCALAR) {
         address_of = hk_pool_upload(cmd, &rt_scalar, sizeof(rt_scalar), 4);
      } else if (e->kind == ISIM_CS_RANGE_CONSTANTS) {
         address_of = block + e->offset;
      } else if (e->source == ISIM_CS_GRID_A || e->source == ISIM_CS_GRID_B) {
         if (e->offset + 2 * e->count > 16)
            ISIM_CS_REFUSE("a grid range past its 16 bytes");
         address_of = grid[e->source == ISIM_CS_GRID_B] + e->offset;
      } else if (e->source == ISIM_CS_STAGE_IN) {
         address_of = region + e->offset; /* inside the region: decoded */
      } else {
         /* Metal leaves a read past the buffer undefined. Read zeros
          * instead of whatever memory follows it. */
         const unsigned b = isim_cs_buffer(c, e->source) - c->buffers;
         if ((address[b] + e->offset) & 3)
            ISIM_CS_REFUSE("buffer %u's uniform range at a non-4-byte address",
                           c->buffers[b].slot);
         if (e->offset + 2 * e->count <= avail[b]) {
            address_of = address[b] + e->offset;
         } else {
            static const uint8_t zeros[1024];
            address_of = hk_pool_upload(cmd, zeros, 2 * e->count, 4);
         }
      }
      if (!address_of)
         ISIM_CS_REFUSE("out of upload memory for uniform range %u", i);
      ranges[n++] = (struct agx3_ioto_uniform_range){
         .start_halfs = e->start, .size_halfs = e->count, .address = address_of,
      };
   }
   *count = n;
   return true;
}

#undef ISIM_CS_REFUSE
