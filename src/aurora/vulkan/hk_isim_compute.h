/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Private native compute import, included after the shader lifecycle helpers.
 * The ISC1 recipe comes from tests/metal/native/compute.py, which derives it
 * from Apple's compute metadata. Decode it field by field, check every limit
 * again, and bind the executable to the recipe's BLAKE3 digest before any
 * allocation. Each pipeline variant fixes its threadgroup size and the
 * lengths of its dynamic threadgroup arguments.
 */
#include "hk_acceleration_structure.h"
#include "hk_isim_compute_abi.h"
#include "util/log.h"

static_assert(ISIM_CS_LIVE_WORDS == AGX3_CPROG_INPUT_WORDS, "live input words");

/* Whether this device launches an Apple-compiled kernel's imageblock exact:
 * the one test both the import below and the simulator's reported families
 * use. An imageblock kernel launches with agx_shader_info.imageblock_stride,
 * and its program's SPECLM describes the block as a fragment program
 * describes its tile: the native AGX3 launch (G15S, G16G, G17P,
 * agx3_compute_program.c) and the M5 launch (G17S, agx3c_graphics_program.c)
 * both do. Without that description the block stores are lost and its loads
 * read zeros (c_ib2 on M5 before the M5 launch described it). */
static inline bool
hk_isim_compute_imageblock(const struct hk_device *dev)
{
   return agx_chip_native_agx3(dev->dev.chip) || agx_chip_g17_m5(dev->dev.chip);
}

struct isim_cs_reader {
   const uint8_t *p;
   size_t left;
};

static const uint8_t *
isim_cs_take(struct isim_cs_reader *r, size_t n)
{
   if (n > r->left)
      return NULL;
   const uint8_t *p = r->p;
   r->p += n;
   r->left -= n;
   return p;
}

static uint16_t
isim_cs_u16(const uint8_t *p)
{
   return p[0] | (uint16_t)p[1] << 8;
}

static uint32_t
isim_cs_u32(const uint8_t *p)
{
   return isim_cs_u16(p) | (uint32_t)isim_cs_u16(p + 2) << 16;
}

static uint64_t
isim_cs_u64(const uint8_t *p)
{
   return isim_cs_u32(p) | (uint64_t)isim_cs_u32(p + 4) << 32;
}

static bool
isim_cs_reserve(uint8_t used[512], unsigned limit, unsigned start, unsigned count)
{
   if (!count || ((start | count) & 1) || start + count > limit)
      return false;
   for (unsigned i = start; i < start + count; i++) {
      if (used[i])
         return false;
      used[i] = 1;
   }
   return true;
}

/* The ISF1 trailer of a kernel with linked functions (tests/metal/native/
 * ftab.py): its table arguments, its callees' offsets from main and the
 * immediates that hold their addresses. Everything stays inside the body. */
static bool
isim_decode_functions(struct isim_cs_reader *r, struct isim_compute *c)
{
   const uint8_t *h = isim_cs_take(r, 8), *p;
   if (!h || memcmp(h, "ISF1", 4) || !c->pre_size)
      return false;
   c->ntables = h[4];
   c->npatch = h[5];
   c->nfunc = isim_cs_u16(h + 6);
   const uint32_t body = c->size - c->entry;
   if (!c->ntables || c->ntables > ISIM_CS_MAX_TABLES || c->npatch > ISIM_CS_MAX_PATCHES ||
       !c->nfunc || c->nfunc > ISIM_CS_MAX_FUNCTIONS || !(p = isim_cs_take(r, c->ntables)))
      return false;
   for (unsigned k = 0; k < c->ntables; k++) {
      c->tables[k] = p[k];
      if (p[k] >= 31 || (k && p[k] <= p[k - 1]) || !isim_cs_buffer(c, p[k]))
         return false;
   }
   if (!(p = isim_cs_take(r, 4 * c->nfunc)))
      return false;
   for (unsigned i = 0; i < c->nfunc; i++) {
      c->functions[i] = isim_cs_u32(p + 4 * i);
      if (!c->functions[i] || (c->functions[i] & 1) || c->functions[i] >= body)
         return false;
   }
   for (unsigned i = 0; i < c->npatch; i++) {
      if (!(p = isim_cs_take(r, 38)))
         return false;
      struct isim_compute_patch *e = &c->patches[i];
      e->at = isim_cs_u32(p);
      e->high = p[4];
      e->index = p[5];
      memcpy(e->bits, p + 6, 32);
      if (e->high > 1 || (e->high ? e->index != ISIM_CS_PATCH_HIGH_INDEX : e->index >= c->nfunc) ||
          (e->at & 1) || e->at >= body || body - e->at < 16)
         return false;
      uint64_t seen[2] = {0};
      for (unsigned b = 0; b < 32; b++) {
         if (e->bits[b] >= 128 || (seen[e->bits[b] / 64] & BITFIELD64_BIT(e->bits[b] % 64)))
            return false;
         seen[e->bits[b] / 64] |= BITFIELD64_BIT(e->bits[b] % 64);
      }
   }
   if (r->left)
      return false;

   /* The directory and exactly one index slot per table. */
   bool directory = false;
   unsigned slots = 0;
   for (unsigned i = 0; i < c->nptr; i++) {
      const int k = isim_cs_table_slot(c->pointers[i].source);
      directory |= c->pointers[i].source == ISIM_CS_DIRECTORY;
      if (k >= c->ntables)
         return false;
      if (k >= 0)
         slots |= 1u << k;
   }
   return directory && slots == BITFIELD_MASK(c->ntables);
}

static uint32_t
isim_cs_patch_value(const struct isim_compute_patch *e, const uint8_t *code)
{
   uint32_t v = 0;
   for (unsigned b = 0; b < 32; b++)
      v |= (uint32_t)((code[e->at + e->bits[b] / 8] >> (e->bits[b] % 8)) & 1) << b;
   return v;
}

/* Write each callee's address, base + offset, into the body's relocated
 * immediates. The worker left the offset in each low half and 0 in each
 * high half: check that first, so a patch never lands on anything else. */
static bool
isim_cs_relocate(const struct isim_compute *c, uint8_t *body, uint64_t base)
{
   const uint32_t size = c->size - c->entry;
   if (!base || (base >> 32) != ((base + size - 1) >> 32))
      return false;
   for (unsigned i = 0; i < c->npatch; i++) {
      const struct isim_compute_patch *e = &c->patches[i];
      const uint32_t old = e->high ? 0 : c->functions[e->index];
      const uint32_t value = e->high ? (uint32_t)(base >> 32)
                                     : (uint32_t)(base + c->functions[e->index]);
      if (isim_cs_patch_value(e, body) != old)
         return false;
      for (unsigned b = 0; b < 32; b++) {
         uint8_t *byte = &body[e->at + e->bits[b] / 8];
         const uint8_t bit = 1u << (e->bits[b] % 8);
         *byte = (value >> b) & 1 ? (*byte | bit) : (*byte & ~bit);
      }
   }
   return true;
}

static bool
isim_decode_compute(enum agx_chip chip, const uint8_t *blob, size_t len,
                    struct isim_compute *c)
{
   const char *name = chip == AGX_CHIP_G15S ? "g15s" :
                      chip == AGX_CHIP_G16G ? "g16g" :
                      chip == AGX_CHIP_G17P ? "g17p" :
                      chip == AGX_CHIP_G17S ? "g17s" : NULL;
   struct isim_cs_reader r = {blob, len};
   const uint8_t *h = isim_cs_take(&r, 94);
   if (!name || !h || memcmp(h, "ISC1", 4) || memcmp(h + 4, name, 4))
      return false;

   memcpy(c->digest, h + 8, 32);
   c->size = isim_cs_u32(h + 40);
   c->entry = isim_cs_u32(h + 44);
   c->pre_size = isim_cs_u32(h + 48);
   c->scratch = isim_cs_u32(h + 52);
   c->pre_scratch = isim_cs_u32(h + 56);
   c->shared = isim_cs_u32(h + 60);
   c->gprs = isim_cs_u16(h + 64);
   c->staging = isim_cs_u16(h + 66);
   c->pre_gprs = isim_cs_u16(h + 68);
   c->pre_staging = isim_cs_u16(h + 70);
   c->uniforms = isim_cs_u16(h + 72);
   c->max_threads = isim_cs_u16(h + 74);
   c->table_start = isim_cs_u16(h + 76);
   c->table_bytes = isim_cs_u16(h + 78);
   c->block_bytes = isim_cs_u16(h + 80);
   c->flags = h[84];
   c->nbuf = h[85];
   c->ntex = h[86];
   c->nsmp = h[87];
   c->nword = h[88];
   c->nlive = h[89];
   c->nptr = h[90];
   c->nrange = h[91];
   c->nconst = h[92];
   c->ntg = h[93];

   /* Header bytes 82..84: a ray-tracing kernel's SCS driver bytes, zero
    * otherwise. ISIM_CS_FLAG_LINKED: an ISF1 trailer of linked functions
    * follows the recipe; a ray-tracing kernel has none (compute.py encode). */
   const bool rt = c->flags & ISIM_CS_FLAG_RAY_TRACING;
   const bool linked = c->flags & ISIM_CS_FLAG_LINKED;
   c->rt_driver_bytes = isim_cs_u16(h + 82);
   /* The G17S worker checks GPU_LD_MD and the result accesses before
    * encoding the 72-byte static profile (rt_layout.md "g17s"). */
   const bool rt_m5 = chip == AGX_CHIP_G17S;
   if (rt != !!c->rt_driver_bytes || (rt && linked) ||
       (rt && rt_m5 && c->rt_driver_bytes != ISIM_CS_RT_M5_COMPACT_BYTES &&
        c->rt_driver_bytes != ISIM_CS_RT_M5_DRIVER_BYTES) ||
       c->rt_driver_bytes > ISIM_CS_RT_DRIVER_BYTES ||
       (c->rt_driver_bytes > ISIM_CS_RT_COMPACT_BYTES &&
        c->rt_driver_bytes != ISIM_CS_RT_INSTANCE_BYTES &&
        c->rt_driver_bytes != ISIM_CS_RT_QUERY_BYTES) ||
       (rt && ((!agx_chip_gen1_rt(chip) && !rt_m5) ||
               c->table_bytes < ISIM_CS_RT_TABLE_BYTES)))
      return false;
   if (!c->size || c->size > (1u << 20) ||
       ((c->size | c->entry | c->pre_size | c->uniforms) & 1) ||
       c->entry >= c->size || c->pre_size > c->entry || !c->pre_size != !c->pre_gprs ||
       !c->gprs || c->gprs > 256 || c->pre_gprs > 256 || c->uniforms > 512 ||
       (c->scratch & 3) || c->scratch > 262140 || c->pre_scratch > 4096 ||
       c->shared > 32768 || !c->max_threads || c->max_threads > 1024 ||
       c->max_threads > agx_occupancy_for_register_count(c->gprs).max_threads ||
       (c->flags & ~(0x7f | ISIM_CS_FLAG_IMAGEBLOCK)) || c->nbuf > 31 || c->ntex > ISIM_CS_MAX_WORDS ||
       c->nsmp > 16 || c->nword > 16 ||
       c->nsmp + c->nword > ISIM_CS_MAX_SAMPLERS ||
       c->nptr > ISIM_CS_MAX_POINTERS || c->nrange > ISIM_CS_MAX_RANGES ||
       c->nconst > ISIM_CS_MAX_CONSTANTS || c->ntg > 31 || (c->table_bytes & 7) ||
       (c->block_bytes & 3) || c->block_bytes > 1024)
      return false;

   const uint8_t *p = isim_cs_take(&r, 2 * (c->nbuf + c->ntex));
   if (!p)
      return false;
   for (unsigned i = 0; i < c->nbuf; i++) {
      c->buffers[i] = (struct isim_compute_resource){p[2 * i], p[2 * i + 1]};
      if (c->buffers[i].slot >= 31 || (i && c->buffers[i].slot <= c->buffers[i - 1].slot) ||
          !(c->buffers[i].access & ISIM_CS_ACCESS_READ) || (c->buffers[i].access & ~15))
         return false;
      c->nbounds += !!(c->buffers[i].access & ISIM_CS_ACCESS_BOUNDS);
      c->nstrides += !!(c->buffers[i].access & ISIM_CS_ACCESS_STRIDE);
   }
   p += 2 * c->nbuf;
   for (unsigned i = 0; i < c->ntex; i++) {
      c->textures[i] = (struct isim_compute_resource){p[2 * i], p[2 * i + 1]};
      const unsigned a = c->textures[i].access;
      if (c->textures[i].slot >= 128 || (i && c->textures[i].slot <= c->textures[i - 1].slot) ||
          !a || a > 7 || ((a & ISIM_CS_ACCESS_HEAP_WRITE) && !(a & ISIM_CS_ACCESS_WRITE)))
         return false;
   }
   if (!(p = isim_cs_take(&r, c->nsmp)))
      return false;
   for (unsigned i = 0; i < c->nsmp; i++) {
      c->samplers[i] = p[i];
      if (p[i] >= 16 || (i && p[i] <= p[i - 1]))
         return false;
   }
   const bool stage_in = c->flags & ISIM_CS_FLAG_STAGE_IN;
   c->words = c->nbuf + c->nbounds + c->ntex + c->nsmp +
              (stage_in ? ISIM_CS_STAGE_IN_WORDS : 0) + c->nstrides;
   if (c->words > ISIM_CS_MAX_WORDS || (c->nstrides && !stage_in) ||
       !(p = isim_cs_take(&r, 8 * c->nword)))
      return false;
   for (unsigned i = 0; i < c->nword; i++)
      c->constexprs[i] = isim_cs_u64(p + 8 * i);
   if (!(p = isim_cs_take(&r, 2 * c->nlive)))
      return false;
   for (unsigned i = 0; i < c->nlive; i++) {
      const unsigned half = isim_cs_u16(p + 2 * i);
      if (half >= c->uniforms || (i && half <= isim_cs_u16(p + 2 * i - 2)))
         return false;
      c->live[half / 64] |= BITFIELD64_BIT(half % 64);
   }

   uint8_t used[512] = {0};
   if (c->table_bytes && !isim_cs_reserve(used, c->uniforms, c->table_start,
                                          c->table_bytes / 2))
      return false;
   if (!c->table_bytes && (c->table_start || c->nptr))
      return false;
   bool written = false, heap_writes = false;
   for (unsigned i = 0; i < c->ntex; i++) {
      written |= c->textures[i].access == ISIM_CS_ACCESS_WRITE ||
                 c->textures[i].access == (ISIM_CS_ACCESS_READ | ISIM_CS_ACCESS_WRITE);
      heap_writes |= !!(c->textures[i].access & ISIM_CS_ACCESS_HEAP_WRITE);
   }
   bool heap = false, reads_region = false;
   for (unsigned i = 0; i < c->nptr; i++) {
      if (!(p = isim_cs_take(&r, 4)))
         return false;
      struct isim_compute_pointer *e = &c->pointers[i];
      *e = (struct isim_compute_pointer){p[0], p[3], isim_cs_u16(p + 1)};
      const struct isim_compute_resource *b = isim_cs_buffer(c, e->source);
      bool ok;
      /* A kernel with linked functions has no texture heap (the worker
       * refuses one), so its context sources mean the function call context;
       * every other kernel keeps the heap meanings. */
      const bool context = linked && (e->source == ISIM_CS_DIRECTORY ||
                                      isim_cs_table_slot(e->source) >= 0);
      switch (context ? ~0u : e->source) {
      case ~0u:
         ok = !e->flags;
         break;
      case ISIM_CS_GRID_A:
      case ISIM_CS_GRID_B:
      case ISIM_CS_DIVIDE:
         ok = !e->flags;
         break;
      case ISIM_CS_STAGE_IN:
         ok = !e->flags && stage_in;
         reads_region = true;
         break;
      case ISIM_CS_TEXTURES:
         ok = !e->flags && c->ntex;
         break;
      /* The Metal heaps of set 1 (hk_isim_heaps.h): bound textures name
       * their entries with ImageHeapIndex constants, bindless ones with
       * their resource IDs from argument buffers. */
      case ISIM_CS_HEAP_TEXTURES:
      case ISIM_CS_HEAP_INFO:
      case ISIM_CS_HEAP_SAMPLERS:
         ok = !e->flags;
         heap = true;
         break;
      case ISIM_CS_HEAP_IMAGES: /* written: Apple marks it so */
         ok = e->flags == 1;
         heap = true;
         break;
      case ISIM_CS_IMAGES:
         ok = e->flags == 1 && written;
         break;
      case ISIM_CS_SAMPLERS:
         ok = !e->flags && c->nsmp + c->nword;
         break;
      case ISIM_CS_CALL_RECORD:
         ok = !e->flags;
         break;
      default:
         ok = b && e->flags == !!(b->access & ISIM_CS_ACCESS_WRITE);
         break;
      }
      if (!ok || (e->offset & 7) || e->offset + 8 > c->table_bytes ||
          (rt && e->offset < ISIM_CS_RT_TABLE_BYTES))
         return false;
      for (unsigned j = 0; j < i; j++) {
         if (c->pointers[j].offset == e->offset || c->pointers[j].source == e->source)
            return false;
      }
   }

   unsigned rt_loads = 0;
   for (unsigned i = 0; i < c->nrange; i++) {
      if (!(p = isim_cs_take(&r, 10)))
         return false;
      struct isim_compute_range *e = &c->ranges[i];
      *e = (struct isim_compute_range){
         .kind = p[0], .source = p[1], .start = isim_cs_u16(p + 2),
         .count = isim_cs_u16(p + 4), .offset = isim_cs_u32(p + 6),
      };
      if (!isim_cs_reserve(used, c->uniforms, e->start, e->count))
         return false;
      if (e->kind == ISIM_CS_RANGE_LITERAL) {
         const unsigned n = 2 * e->count;
         if (e->source || e->offset || c->literal_bytes + n > sizeof(c->literals) ||
             !(p = isim_cs_take(&r, n)))
            return false;
         memcpy(c->literals + c->literal_bytes, p, n);
         e->offset = c->literal_bytes;
         c->literal_bytes += n;
      } else if (e->kind == ISIM_CS_RANGE_LOAD) {
         const struct isim_compute_resource *b = isim_cs_buffer(c, e->source);
         const unsigned bit = e->source == ISIM_CS_RT_REQUEST ? 1 :
                              e->source == ISIM_CS_RT_SCALAR ? 2 : 0;
         const bool region = e->source == ISIM_CS_STAGE_IN;
         if (bit) {
            /* Once each, whole: the request word and the scalar. */
            if (!rt || e->offset || (rt_loads & bit) ||
                e->count != (bit == 1 ? 4 : 2))
               return false;
            rt_loads |= bit;
         } else if ((e->offset & 3) || e->offset > (1u << 30) ||
             (region && (!stage_in || e->offset + 2 * e->count > ISIM_CS_STAGE_IN_BYTES)) ||
             !(e->source == ISIM_CS_GRID_A || e->source == ISIM_CS_GRID_B || region ||
               (b && (b->access & ISIM_CS_ACCESS_BOUNDS))))
            return false;
         reads_region |= region;
      } else if (e->kind != ISIM_CS_RANGE_CONSTANTS || e->source ||
                 e->offset + 2 * e->count > c->block_bytes) {
         return false;
      }
   }
   /* A primitive intersection_query builds the request in registers.
    * A missing slot 50 on an intersector can mean a user function table.
    * The region is pushed exactly for a recipe that reads it. */
   if (c->nrange + !!c->table_bytes > ISIM_CS_MAX_RANGES || reads_region != stage_in ||
       (rt && rt_loads != (c->rt_driver_bytes == ISIM_CS_RT_QUERY_BYTES ? 2 : 3)))
      return false;
   for (unsigned i = 0; i < c->uniforms; i++) {
      if ((c->live[i / 64] & BITFIELD64_BIT(i % 64)) && !used[i])
         return false;
   }

   unsigned indexed = 0, strided = 0;
   for (unsigned i = 0; i < c->nconst; i++) {
      if (!(p = isim_cs_take(&r, 4)))
         return false;
      struct isim_compute_constant *e = &c->constants[i];
      *e = (struct isim_compute_constant){p[0], p[1], isim_cs_u16(p + 2)};
      if ((e->offset & 3) || e->offset + 4 > c->block_bytes)
         return false;
      if (e->type == ISIM_CS_IMAGE_HEAP_INDEX) {
         /* Every texture has its index, and a texture is named once. */
         bool found = e->index == ISIM_CS_HEAP_EXTRA;
         for (unsigned t = 0; t < c->ntex; t++)
            found |= c->textures[t].slot == e->index;
         if (!found || !heap)
            return false;
         indexed += e->index != ISIM_CS_HEAP_EXTRA;
      } else if (e->type == ISIM_CS_ATTRIBUTE_STRIDE) {
         /* Names a buffer with a pushed stride: each such buffer once. */
         const struct isim_compute_resource *b = e->index < 31 ? isim_cs_buffer(c, e->index) : NULL;
         if (!b || !(b->access & ISIM_CS_ACCESS_STRIDE))
            return false;
         strided++;
      } else if (e->type != ISIM_CS_LOCAL_ARGUMENT_OFFSET || e->index >= 31) {
         return false;
      }
      for (unsigned j = 0; j < i; j++) {
         if (c->constants[j].offset == e->offset ||
             (c->constants[j].type == e->type && c->constants[j].index == e->index))
            return false;
      }
   }
   /* Linked kernels: 43/46/47/49 are the function call context, so no
    * texture, sampler or heap of any kind may be live (modern-argbuf owns
    * those sources everywhere else). */
   if (linked && (heap || heap_writes || indexed || c->ntex || c->nsmp || c->nword))
      return false;
   /* The heap names every texture; heap writes need it. */
   if ((heap ? indexed != c->ntex : heap_writes) || strided != c->nstrides)
      return false;
   if (!(p = isim_cs_take(&r, c->ntg)))
      return false;
   for (unsigned i = 0; i < c->ntg; i++) {
      c->threadgroups[i] = p[i];
      if (p[i] >= 31 || (i && p[i] <= p[i - 1]))
         return false;
   }
   if (c->flags & ISIM_CS_FLAG_IMAGEBLOCK) {
      /* Threadgroup memory beside the block keeps its usual layout (CT). */
      if (!(p = isim_cs_take(&r, 1)) || !p[0] || p[0] > ISIM_CS_MAX_IMAGEBLOCK_SAMPLE ||
          linked || (c->flags & ISIM_CS_FLAG_RAY_TRACING))
         return false;
      c->imageblock = p[0];
   }
   if (linked ? !isim_decode_functions(&r, c) : r.left != 0)
      return false;
   for (unsigned i = 0; i < c->nconst; i++) {
      if (c->constants[i].type == ISIM_CS_LOCAL_ARGUMENT_OFFSET &&
          !memchr(c->threadgroups, c->constants[i].index, c->ntg))
         return false;
   }
   bool block = false;
   for (unsigned i = 0; i < c->nrange; i++)
      block |= c->ranges[i].kind == ISIM_CS_RANGE_CONSTANTS;
   return block == !!c->block_bytes;
}

/* Variants are few. Keep their recipes for the lifetime of the ICD. */
static struct isim_compute *isim_compute_rows[4096];
static unsigned isim_compute_count;
static simple_mtx_t isim_compute_lock = SIMPLE_MTX_INITIALIZER;

const struct isim_compute *
isim_compute_for(unsigned id)
{
   if (!id || id > ARRAY_SIZE(isim_compute_rows))
      return NULL;
   simple_mtx_lock(&isim_compute_lock);
   const struct isim_compute *c = id <= isim_compute_count ? isim_compute_rows[id - 1] : NULL;
   simple_mtx_unlock(&isim_compute_lock);
   return c;
}

static unsigned
isim_register_compute(struct isim_compute *c)
{
   unsigned id = 0;
   simple_mtx_lock(&isim_compute_lock);
   for (unsigned i = 0; i < isim_compute_count; i++) {
      if (!memcmp(isim_compute_rows[i], c, sizeof(*c))) {
         id = i + 1;
         break;
      }
   }
   if (!id && isim_compute_count < ARRAY_SIZE(isim_compute_rows)) {
      struct isim_compute *row = malloc(sizeof(*row));
      if (row) {
         memcpy(row, c, sizeof(*row));
         isim_compute_rows[isim_compute_count++] = row;
         id = isim_compute_count;
      }
   }
   simple_mtx_unlock(&isim_compute_lock);
   return id;
}

/* base: where the callees run. 0 uploads them with this pipeline and
 * returns their address; a variant passes its first pipeline's base, which
 * must outlive it, so every variant calls the same code a table names. */
static VkResult
isim_create_compute_impl(VkDevice device, const uint8_t *recipe, size_t recipe_size,
                         const void *text, size_t size, const uint32_t local[3],
                         const uint32_t *lengths, uint32_t length_count,
                         uint64_t *base, uint64_t *functions, uint32_t function_count,
                         VkPipeline *out)
{
   VK_FROM_HANDLE(hk_device, dev, device);
   const enum agx_chip chip = dev->dev.chip;
   if (dev->vk.shader_ops != &hk_device_shader_ops || !recipe || !text ||
       !local || !out || (length_count && !lengths))
      return VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT;

   struct isim_compute *c = calloc(1, sizeof(*c));
   if (!c)
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   VkResult result = VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT;
   void *owned = NULL;
   if (!isim_decode_compute(chip, recipe, recipe_size, c)) {
      mesa_loge("isim: compute recipe refused: it does not decode, or asks for "
                "what this driver does not take (%zu bytes)", recipe_size);
      goto out;
   }
   if (size != c->size || length_count != c->ntg || !base != !c->nfunc ||
       (c->nfunc && (function_count != c->nfunc || !functions))) {
      mesa_loge("isim: compute pipeline refused: the call does not match its recipe "
                "(%zu of %u code bytes, %u of %u threadgroup lengths, %u of %u functions)",
                size, (unsigned)c->size, length_count, (unsigned)c->ntg,
                function_count, (unsigned)c->nfunc);
      goto out;
   }

   /* Authenticate a private copy, never memory the caller can change. */
   owned = malloc(size);
   if (!owned) {
      result = VK_ERROR_OUT_OF_HOST_MEMORY;
      goto out;
   }
   memcpy(owned, text, size);
   blake3_hash digest;
   _mesa_blake3_compute(owned, size, digest);
   if (memcmp(digest, c->digest, sizeof(digest))) {
      mesa_loge("isim: compute code refused: its digest is not its recipe's");
      goto out;
   }
   /* A variant relocates before upload; a first pipeline once it knows
    * where its code lives, before anything can run or link it. */
   if (c->nfunc && *base && !isim_cs_relocate(c, (uint8_t *)owned + c->entry, *base)) {
      mesa_loge("isim: compute code refused: its linked function calls do not relocate");
      goto out;
   }

   const struct vk_properties *limits = &dev->vk.physical->properties;
   uint64_t threads = 1;
   for (unsigned i = 0; i < 3; ++i) {
      if (!local[i] || local[i] > limits->maxComputeWorkGroupSize[i]) {
         mesa_loge("isim: kernel refused: threadgroup size %ux%ux%u past the device's %ux%ux%u",
                   local[0], local[1], local[2], limits->maxComputeWorkGroupSize[0],
                   limits->maxComputeWorkGroupSize[1], limits->maxComputeWorkGroupSize[2]);
         goto unsupported;
      }
      threads *= local[i];
   }
   if (threads > c->max_threads || threads > limits->maxComputeWorkGroupInvocations) {
      mesa_loge("isim: kernel refused: %llu threads per threadgroup, past the kernel's %u "
                "or the device's %u", (unsigned long long)threads, (unsigned)c->max_threads,
                limits->maxComputeWorkGroupInvocations);
      goto unsupported;
   }

   /* Static memory first, then each argument in index order, as the
    * runtime sizes it (Memory::bytes): 16-byte aligned lengths. */
   uint32_t shared = ALIGN_POT(c->shared, 16);
   for (unsigned i = 0; i < c->ntg; i++) {
      if (lengths[i] & 15 || lengths[i] > 32768) {
         mesa_loge("isim: kernel refused: threadgroup memory argument %u of %u bytes "
                   "(16-byte multiples up to 32768)", (unsigned)c->threadgroups[i], lengths[i]);
         goto unsupported;
      }
      c->tg_offset[c->threadgroups[i]] = shared;
      shared += lengths[i];
   }
   c->shared_total = shared;
   if (shared > limits->maxComputeSharedMemorySize) {
      mesa_loge("isim: kernel refused: %u bytes of threadgroup memory, past the device's %u",
                shared, limits->maxComputeSharedMemorySize);
      goto unsupported;
   }

   /* This choice drives the SCS parameters, the runtime words and the kick.
    * The payload variant within that allocation comes from intersect_ray.
    * Either kernel contract Borealis' own compute ray queries use works
    * (with or without per-kick resources).
    *
    * G17S (AGX3C) kernels use Apple's RIA3 runtime on the M5 intersector:
    * the Apple SCS layout, the runtime words of hk_m5_rq_apple_words(),
    * AS IDs of the M5 AS table (hk_m5_as_id_at()), and the intersection
    * table whose programs keep RIA3's ray-packet layout
    * (hk_m5_rt_build_apple_tri_program(), rt_layout.md "g17s"). The layout
    * must give each thread the driver bytes the kernel declares.
    *
    * agx_compute_ray_query(): drm/aurora takes the compute SCS layout and
    * intersection tables only with DRM_AURORA_FEAT_COMPUTE_RAY_QUERY; without
    * it every kick of this kernel would be refused at submit. */
   if (c->imageblock && !hk_isim_compute_imageblock(dev)) {
      mesa_loge("isim: imageblock kernel refused on %s: the HAL300 compute launch "
                "does not keep a kernel's imageblock (%u-byte samples)",
                chip == AGX_CHIP_G17S ? "g17s" : "this GPU", (unsigned)c->imageblock);
      goto unsupported;
   }

   const bool rt = c->flags & ISIM_CS_FLAG_RAY_TRACING;
   const bool compact = rt && c->rt_driver_bytes <= ISIM_CS_RT_COMPACT_BYTES;
   if (rt && chip == AGX_CHIP_G17S) {
      static_assert(ISIM_CS_RT_M5_DRIVER_BYTES == HK_M5_RT_APPLE_DRIVER_B,
                    "the Apple table must cover every admitted M5 payload");
      if (!agx_compute_ray_query(&dev->dev) || !dev->m5_rt.enabled || !dev->m5_rt.apple_pool ||
          !dev->m5_native_as || dev->m5_rt.layout.levels != 1 ||
          dev->m5_rt.layout.driver_B < HK_M5_RT_APPLE_DRIVER_B) {
         mesa_loge("isim: ray-tracing kernel refused on M5: kernel compute ray query %d, "
                   "M5 ray tracing %d, Apple table %d, M5 AS %d, %u of %u SCS driver bytes",
                   agx_compute_ray_query(&dev->dev), dev->m5_rt.enabled,
                   dev->m5_rt.apple_pool != NULL, dev->m5_native_as,
                   (unsigned)c->rt_driver_bytes, (unsigned)dev->m5_rt.layout.driver_B);
         goto unsupported;
      }
   } else if (rt && chip == AGX_CHIP_G15S) {
      /* G15S missed three rays in the static instance test (rt_layout.md). */
      mesa_loge("isim: ray-tracing kernel refused on g15s: Apple ray-query import unverified on this GPU");
      goto unsupported;
   } else if (rt && c->rt_driver_bytes != ISIM_CS_RT_PRIMITIVE_BYTES &&
              c->rt_driver_bytes != ISIM_CS_RT_INSTANCE_BYTES &&
              c->rt_driver_bytes != ISIM_CS_RT_QUERY_BYTES) {
      mesa_loge("isim: ray-tracing kernel refused on %s: triangle-leaf hit protocol unverified "
                "(rt_layout.md), %u SCS driver bytes",
                chip == AGX_CHIP_G16G ? "g16g" : "g17p", (unsigned)c->rt_driver_bytes);
      goto unsupported;
   } else if (rt &&
       (!agx_compute_ray_query(&dev->dev) || !dev->gen1_native_rq || !dev->gen1_rq_instances ||
        (compact ? !dev->gen1_rq_compact_state :
                   (!dev->gen1_rq_candidates || !dev->gen1_rq_state)) ||
        (hk_gen1_ray_query_scs_layout_for(dev, !compact) >> 48) < c->rt_driver_bytes)) {
      mesa_loge("isim: ray-tracing kernel refused: kernel compute ray query %d, native ray "
                "query %d (kernel ray-query features %d, resources %d), %s state %d, "
                "%u SCS driver bytes",
                agx_compute_ray_query(&dev->dev), dev->gen1_native_rq,
                hk_g17p_rt_enabled(&dev->dev),
                hk_gen1_rq_resources(&dev->dev), compact ? "compact" : "candidate",
                compact ? dev->gen1_rq_compact_state != NULL : dev->gen1_rq_state != NULL,
                (unsigned)c->rt_driver_bytes);
      goto unsupported;
   }

   const unsigned id = isim_register_compute(c);
   if (!id) {
      result = VK_ERROR_OUT_OF_HOST_MEMORY;
      goto out;
   }

   const mesa_shader_stage stage = MESA_SHADER_COMPUTE;
   struct hk_api_shader *obj = vk_shader_zalloc(
      &dev->vk, &hk_shader_ops, stage, NULL, hk_api_shader_size(stage, 0));
   if (!obj) {
      result = VK_ERROR_OUT_OF_HOST_MEMORY;
      goto out;
   }

   bool reads = false, storage = false, heap_writes = false, texels = false;
   for (unsigned i = 0; i < c->ntex; i++) {
      reads |= !!(c->textures[i].access & ISIM_CS_ACCESS_READ);
      storage |= (c->textures[i].access & 3) == (ISIM_CS_ACCESS_READ | ISIM_CS_ACCESS_WRITE) ||
                 (c->textures[i].access & ISIM_CS_ACCESS_HEAP_WRITE);
   }
   /* Bindless textures are in no texture list: the heaps they come from
    * say what the kernel does with images, for barriers and flushes. */
   for (unsigned i = 0; i < c->nptr; i++) {
      reads |= c->pointers[i].source == ISIM_CS_HEAP_TEXTURES;
      heap_writes |= c->pointers[i].source == ISIM_CS_HEAP_IMAGES;
      texels |= c->pointers[i].source == ISIM_CS_HEAP_INFO;
   }
   storage |= heap_writes;
   /* Apple's metadata marks only the buffer slots a kernel stores through.
    * Any buffer may hold a GPU address the kernel loads and stores through
    * (an argument buffer's pointers, as a uniform range or in main), which no
    * field records, so a kernel that reads one may write memory whatever a
    * recipe made before compute.py set ISIM_CS_FLAG_WRITES for it says. */
   struct hk_shader *s = &obj->variants[0];
   s->info = (struct hk_shader_info){
      .stage = stage, .set_count = 2, .isim_compute = id,
      .reads_external_memory = true,
      .writes_external_memory = !!(c->flags & ISIM_CS_FLAG_WRITES) || heap_writes || c->nbuf,
      .reads_images = reads, .reads_storage_images = storage,
      .writes_images = !!(c->flags & ISIM_CS_FLAG_WRITES_IMAGES) || heap_writes,
      .reads_texel_buffers = texels,
      .agx3_root_reads = HK_ROOT_READS_PUSH,
      .agx3b_gen1_rq_compact = compact,
      .agx3_push_read_dwords = c->words == 32 ? UINT64_MAX
                                              : BITFIELD64_MASK(2 * c->words),
   };
   s->root_descriptor_size = sizeof(struct hk_root_descriptor_table);
   s->b.info = (struct agx_shader_info){
      .stage = stage, .workgroup_size = {local[0], local[1], local[2]},
      .binary_size = size, .main_offset = c->entry, .main_size = size - c->entry,
      .nr_gprs = c->gprs, .scratch_size = c->scratch,
      .agx3_staging_known = true, .agx3_staging_halfs = c->staging,
      .push_count = c->uniforms, .local_size = shared,
      .imageblock_stride = c->imageblock,
      .uses_matrix16 = !!(c->flags & ISIM_CS_FLAG_MATRIX),
      .uses_ray_traversal = !!(c->flags & ISIM_CS_FLAG_RAY_TRACING),
      .ray_traversal_depth_nonzero = !!(c->flags & ISIM_CS_FLAG_RAY_TRACING),
   };
   result = hk_init_link_ht(s, stage);
   if (result != VK_SUCCESS)
      goto fail;
   if (c->pre_size) {
      struct agx_shader_info *i = &s->b.info;
      bool any = false;
      for (unsigned w = 0; w < ISIM_CS_LIVE_WORDS; w++)
         any |= c->live[w] != 0;
      i->has_preamble = true;
      i->preamble_size = c->pre_size;
      i->nr_preamble_gprs = c->pre_gprs;
      i->agx3_preamble_staging_known = true;
      i->agx3_preamble_staging_halfs = c->pre_staging;
      i->agx3_preamble_uniform_inputs = i->agx3_preamble_tps_inputs = any;
      if (!agx3_cprog_inputs_init(c->live, &i->agx3_preamble_inputs)) {
         result = VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT;
         goto fail;
      }
      i->preamble_scratch_size =
         MAX2(c->pre_scratch, i->agx3_preamble_inputs.storage_bytes);
      if (!hk_agx3_compute_cprog_supported(chip, agx_dev_native_compute_preamble(&dev->dev),
                                           stage, &s->info, i, 1u << 16)) {
         mesa_loge("isim: kernel refused: the native compute program does not take its "
                   "preamble (%u bytes, %u registers)", (unsigned)c->pre_size,
                   (unsigned)c->pre_gprs);
         result = VK_ERROR_FEATURE_NOT_PRESENT;
         goto fail;
      }
   }
   s->b.binary = owned;
   owned = NULL;
   s->code_ptr = s->b.binary;
   s->code_size = size;
   result = hk_upload_shader(dev, s);
   if (result != VK_SUCCESS)
      goto fail;
   if (c->nfunc && !*base) {
      /* The constant program keeps the whole text in s->bo: callees run
       * there, at fixed addresses, whatever body a dispatch links. */
      uint8_t *mapped = s->bo ? agx_bo_map(s->bo) : NULL;
      if (!mapped || !isim_cs_relocate(c, (uint8_t *)s->b.binary + c->entry,
                                       hk_shader_code_va(s) + c->entry)) {
         result = VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT;
         goto fail;
      }
      memcpy(mapped + s->bo_offset + c->entry, (const uint8_t *)s->b.binary + c->entry,
             size - c->entry);
      const uint64_t va = hk_shader_code_va(s) + c->entry;
      *base = va;
   }
   for (unsigned i = 0; i < c->nfunc; i++)
      functions[i] = *base + c->functions[i];
   s->compiled = true;
   /* Variants of one kernel differ in shape and memory, not in code. */
   struct mesa_blake3 key_ctx;
   blake3_hash key;
   _mesa_blake3_init(&key_ctx);
   _mesa_blake3_update(&key_ctx, digest, sizeof(digest));
   _mesa_blake3_update(&key_ctx, local, 3 * sizeof(local[0]));
   _mesa_blake3_update(&key_ctx, &id, sizeof(id));
   if (c->nfunc)
      _mesa_blake3_update(&key_ctx, base, sizeof(*base));
   _mesa_blake3_final(&key_ctx, key);
   vk_shader_init_cache_obj(&dev->vk, &obj->vk, key, sizeof(key));
   result = vk_create_imported_compute_pipeline(&dev->vk, &obj->vk, out);
   vk_shader_unref(&dev->vk, &obj->vk);
   goto out;

fail:
   hk_api_shader_destroy(&dev->vk, &obj->vk, NULL);
   goto out;
unsupported:
   result = VK_ERROR_FEATURE_NOT_PRESENT;
out:
   free(owned);
   free(c);
   return result;
}

/* MTLAccelerationStructure.gpuResourceID: the id of the structure at
 * address (its VkDeviceAddress) in the AS table Apple's compiled code indexes,
 * or 0 where that code cannot reach it (no such structure, or one without an
 * aligned image: 16 KiB on GEN1, 1024 bytes on M5). */
PUBLIC uint32_t
isim_acceleration_structure_id(VkDevice device, uint64_t address);

PUBLIC uint32_t
isim_acceleration_structure_id(VkDevice device, uint64_t address)
{
   VK_FROM_HANDLE(hk_device, dev, device);
   const uint32_t id = !dev ? 0
                       : dev->m5_native_as ? hk_m5_as_id_at(dev, address)
                                           : hk_gen1_as_id_at(dev, address);
   return id == UINT32_MAX ? 0 : id;
}

PUBLIC VkResult
isim_create_compute(VkDevice device, const uint8_t *recipe, size_t recipe_size,
                    const void *text, size_t size, const uint32_t local[3],
                    const uint32_t *lengths, uint32_t length_count,
                    VkPipeline *out);

PUBLIC VkResult
isim_create_compute(VkDevice device, const uint8_t *recipe, size_t recipe_size,
                    const void *text, size_t size, const uint32_t local[3],
                    const uint32_t *lengths, uint32_t length_count,
                    VkPipeline *out)
{
   return isim_create_compute_impl(device, recipe, recipe_size, text, size, local,
                                   lengths, length_count, NULL, NULL, 0, out);
}

/* A kernel with linked functions. *base is 0 for the first pipeline of a
 * pipeline state and returns where its callees live; later variants pass
 * it back. functions receives each linked function's address in request
 * order: the value a visible function table entry holds. */
PUBLIC VkResult
isim_create_compute_linked(VkDevice device, const uint8_t *recipe, size_t recipe_size,
                           const void *text, size_t size, const uint32_t local[3],
                           const uint32_t *lengths, uint32_t length_count,
                           uint64_t *base, uint64_t *functions, uint32_t function_count,
                           VkPipeline *out);

PUBLIC VkResult
isim_create_compute_linked(VkDevice device, const uint8_t *recipe, size_t recipe_size,
                           const void *text, size_t size, const uint32_t local[3],
                           const uint32_t *lengths, uint32_t length_count,
                           uint64_t *base, uint64_t *functions, uint32_t function_count,
                           VkPipeline *out)
{
   if (!base || !functions || !function_count)
      return VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT;
   return isim_create_compute_impl(device, recipe, recipe_size, text, size, local,
                                   lengths, length_count, base, functions,
                                   function_count, out);
}

/* Metal dispatchThreads: an exact grid, with partial threadgroups at its far
 * edges. The launch tables take the grid from here, not from the rounded
 * group count. */
PUBLIC void
isim_cmd_dispatch_threads(VkCommandBuffer commandBuffer, uint32_t x, uint32_t y,
                          uint32_t z);

PUBLIC void
isim_cmd_dispatch_threads(VkCommandBuffer commandBuffer, uint32_t x, uint32_t y,
                          uint32_t z)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   struct hk_api_shader *shader = cmd->state.cs.shader;
   if (!shader || !shader->variants[0].info.isim_compute || !x || !y || !z) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }
   cmd->state.cs.isim_threads[0] = x;
   cmd->state.cs.isim_threads[1] = y;
   cmd->state.cs.isim_threads[2] = z;
   cmd->state.cs.isim_threads_valid = true;
   hk_cmd_dispatch_unaligned(commandBuffer, x, y, z);
   cmd->state.cs.isim_threads_valid = false;
}
