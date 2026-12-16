/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* Host test of hk_isim_ranges.h: a recorded launch replays an iSim stage's
 * HK_G17P_RANGE_SOURCE_VB and _ISIM ranges to what collecting them again
 * computes, for ISR2's vertex-count load (ISIM_LOAD_VERTEX_COUNT) and
 * fragment depth-range pointer (ISIM_LOAD_DEPTH_RANGE) in particular, and
 * both refuse the same draw states. The texture/sampler tables a pointer
 * table names are what a fresh isim_stage_tables() builds, whichever of its
 * inputs changed (the Metal sampler word in a slot's high push dword among
 * them), also when the recipe packs its texture words 4 bytes apart
 * (isim_push_offset()). The blend-colour load (ISIM_LOAD_BLEND_CONSTANT), a
 * pointer table naming the texture or sampler heap, and heap-index,
 * mesh-grid and constant-data loads are collected again at every launch,
 * never recorded.
 *
 * The header is compiled against stand-ins for the draw state it reads
 * (struct hk_cmd_buffer, hk_pool_upload() into a fake GPU heap, and so on);
 * each mirrors only the members hk_isim_ranges.h uses. */

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <vulkan/vulkan_core.h>

#include "util/bitscan.h"
#include "util/macros.h"
#include "util/u_atomic.h"
#include "vk_limits.h"

#include "hk_isim.h"

#define CHECK(x) do { if (!(x)) { \
   fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); abort(); \
} } while (0)

/* ---- stand-ins for the driver state hk_isim_ranges.h reads ---- */

#define HK_AGX3_G17P_GRAPHICS_MAX_RANGES 19u
#define HK_MAX_PUSH_SIZE 256
#define AGX_MAX_VBUFS 32

typedef enum {
   MESA_SHADER_VERTEX = 0,
   MESA_SHADER_FRAGMENT = 4,
   MESA_SHADER_MESH = 7,
} gl_shader_stage;

enum pipe_format {
   PIPE_FORMAT_NONE = 0,
   PIPE_FORMAT_B8G8R8A8_UNORM,
};

enum hk_g17p_range_source {
   HK_G17P_RANGE_SOURCE_CONSTANT = 0,
   HK_G17P_RANGE_SOURCE_VB = 11,
   HK_G17P_RANGE_SOURCE_ISIM = 12,
   HK_G17P_RANGE_SOURCE_UPLOADED,
};

struct agx3_ioto_uniform_range {
   uint16_t start_halfs;
   uint16_t size_halfs;
   uint64_t address;
};

struct hk_addr_range {
   uint64_t addr;
   uint64_t range;
};

struct hk_descriptor_set {
   uint64_t addr;
   uint32_t update_seq;
};

struct hk_descriptor_state {
   struct {
      uint8_t push[256];
   } root;
   struct hk_descriptor_set *sets[8];
   uint32_t buffer_active, push_active;
   uint64_t push_written_dwords;
};

struct agx_tilebuffer_layout {
   bool spills;
   unsigned offset_B[8];
};

static bool
agx_tilebuffer_spills(const struct agx_tilebuffer_layout *tib)
{
   return tib->spills;
}

static unsigned
agx_tilebuffer_offset_B(const struct agx_tilebuffer_layout *tib, unsigned rt)
{
   return tib->offset_B[rt];
}

struct vk_dynamic_graphics_state {
   struct {
      uint32_t viewport_count;
      VkViewport viewports[MESA_VK_MAX_VIEWPORTS];
   } vp;
   struct {
      float blend_constants[4];
   } cb;
   uint16_t vi_binding_strides[MESA_VK_MAX_VERTEX_BINDINGS];
};

struct hk_graphics_state {
   struct hk_addr_range vb[32];
   uint64_t draw_params;
   struct {
      uint64_t grid;
   } mesh;
   struct hk_descriptor_state descriptors;
   struct {
      struct agx_tilebuffer_layout tilebuffer;
   } render;
};

struct hk_shader {
   struct {
      unsigned isim_recipe;
      gl_shader_stage stage;
      enum pipe_format isim_plane_format;
   } info;
};

/* As hk_cmd_buffer.h's struct hk_cmd_buffer::isim. */
#define HK_ISIM_UPLOAD_CACHE 32u
#define HK_ISIM_TABLE_CACHE 8u
struct hk_cmd_buffer {
   struct {
      struct vk_dynamic_graphics_state dynamic_graphics_state;
   } vk;
   struct {
      struct hk_graphics_state gfx;
   } state;
   struct hk_isim_cache {
      struct hk_isim_upload_entry {
         const void *tag;
         uint64_t addr;
         uint32_t size;
         uint64_t data[16];
      } upload[HK_ISIM_UPLOAD_CACHE];
      struct hk_isim_table_entry {
         const void *stage;
         const void *set;
         uint64_t set_addr;
         uint32_t seq;
         uint64_t ids[16];
         uint64_t tables[2];
      } table[HK_ISIM_TABLE_CACHE];
      const void *aux_shader;
      struct hk_isim_range_aux {
         uint64_t offset;
         uint16_t arg;
         uint8_t set;
      } aux[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
      bool used;
   } isim;
};

struct hk_g17p_launch {
   const struct hk_shader *s;
   uint8_t source[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
   uint8_t set[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
   uint16_t size_halfs[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
   uint16_t descriptor_B[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
   uint64_t offset[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
};

/* A fake GPU heap: every upload stays readable for the test's lifetime, as
 * an upload stays for the recording. */
#define GPU_BASE UINT64_C(0x4000000000)
static uint8_t gpu[1 << 22];
static size_t gpu_used;
static unsigned uploads;

static uint64_t
hk_pool_upload(struct hk_cmd_buffer *cmd, const void *data, uint32_t size,
               uint32_t align)
{
   (void)cmd;
   gpu_used = ALIGN_POT(gpu_used, MAX2(align, 1));
   CHECK(gpu_used + size <= sizeof(gpu));
   memcpy(gpu + gpu_used, data, size);
   const uint64_t addr = GPU_BASE + gpu_used;
   gpu_used += size;
   ++uploads;
   return addr;
}

static const void *
gpu_at(uint64_t addr, size_t size)
{
   CHECK(addr >= GPU_BASE && addr - GPU_BASE + size <= gpu_used);
   return gpu + (addr - GPU_BASE);
}

/* A stand-in for hk_cmd_buffer.c's isim_stage_tables(): it refuses as that
 * one does on the push and set state, and uploads a texture and a sampler
 * table whose words are every input that one reads: set 1's address and
 * update sequence (which stands for its records), each slot's pushed index,
 * a sampler slot's Metal word (the high dword, 0 unless written), the
 * constant sampler words and the stage's compare and 1D bits. A table cache
 * that misses one of them hands back words a fresh call does not build.
 * Each table starts with its length in words. */
static unsigned table_calls;

/* As hk_cmd_buffer.c's: a resource's push offset, texture words 4 bytes
 * apart once the recipe has more than ISIM_WIDE_RESOURCES resources. */
static unsigned
isim_push_offset(const struct isim_recipe *r, unsigned slot)
{
   unsigned n = 0, offset = 0;
   for (unsigned s = 0; s < 2; ++s)
      n += util_bitcount(r->stages[s].textures) + util_bitcount(r->stages[s].samplers);
   const unsigned step = n > ISIM_WIDE_RESOURCES ? 4 : 8;
   for (unsigned s = 0; s < 2; ++s) {
      const unsigned nt = util_bitcount(r->stages[s].textures);
      const unsigned ns = util_bitcount(r->stages[s].samplers);
      if (slot < nt)
         return offset + step * slot;
      offset += step * nt;
      slot -= nt;
      if (slot < ns)
         return offset + 8 * slot;
      offset += 8 * ns;
      slot -= ns;
   }
   return UINT32_MAX;
}

static bool
isim_stage_tables(struct hk_cmd_buffer *cmd, const struct hk_descriptor_state *desc,
                  const struct isim_recipe *r, unsigned first,
                  uint32_t textures, uint32_t samplers,
                  const uint64_t *constants, unsigned constant_count,
                  uint16_t compare, uint16_t one_d, uint16_t one_d_array,
                  uint64_t tables[2])
{
   const unsigned nt = util_bitcount(textures), ns = util_bitcount(samplers);
   const struct hk_descriptor_set *set = desc->sets[1];
   uint32_t tex[3 + 3 * ISIM_STAGE_TEXTURES], smp[3 + 3 * (ISIM_STAGE_SAMPLERS + ISIM_STAGE_CONSTANT_SAMPLERS)];
   unsigned t = 1, s = 1;

   ++table_calls;
   tables[0] = tables[1] = 0;
   if (first + nt + ns > ISIM_RESOURCE_WORDS || nt > ISIM_STAGE_TEXTURES ||
       ns > ISIM_STAGE_SAMPLERS || constant_count > ISIM_STAGE_CONSTANT_SAMPLERS ||
       ((nt || ns) && (!set || ((desc->buffer_active | desc->push_active) & BITFIELD_BIT(1)))))
      return false;
   tex[t++] = smp[s++] = set ? (uint32_t)set->addr : 0;
   tex[t++] = smp[s++] = set ? set->update_seq : 0;
   for (unsigned i = 0; i < nt + ns; ++i) {
      const bool image = i < nt;
      const unsigned at = isim_push_offset(r, first + i);
      uint32_t words[2] = {0, 0};
      if (at > HK_MAX_PUSH_SIZE - (image ? 4 : 8) ||
          !(desc->push_written_dwords & BITFIELD64_BIT(at / 4)))
         return false;
      memcpy(&words[0], desc->root.push + at, 4);
      if (image) {
         tex[t++] = words[0];
         tex[t++] = (one_d >> i) & 1;
         tex[t++] = (one_d_array >> i) & 1;
      } else {
         if (desc->push_written_dwords & BITFIELD64_BIT(at / 4 + 1))
            memcpy(&words[1], desc->root.push + at + 4, 4);
         smp[s++] = words[0];
         smp[s++] = words[1];
         smp[s++] = (compare >> (i - nt)) & 1;
      }
   }
   for (unsigned i = 0; i < constant_count; ++i) {
      smp[s++] = (uint32_t)constants[i];
      smp[s++] = (uint32_t)(constants[i] >> 32);
      smp[s++] = (compare >> (ns + i)) & 1;
   }
   tex[0] = t;
   smp[0] = s;
   tables[0] = hk_pool_upload(cmd, tex, t * 4, 4);
   tables[1] = hk_pool_upload(cmd, smp, s * 4, 4);
   return true;
}

/* As hk_cmd_buffer.c's: the low word of a pushed resource ID. */
static bool
isim_resource_index(struct hk_cmd_buffer *cmd, const struct isim_recipe *r,
                    unsigned slot, uint32_t *index)
{
   const struct hk_descriptor_state *desc = &cmd->state.gfx.descriptors;
   const unsigned offset = isim_push_offset(r, slot);
   if (offset > HK_MAX_PUSH_SIZE - 4 ||
       !(desc->push_written_dwords & BITFIELD64_BIT(offset / 4)))
      return false;
   memcpy(index, desc->root.push + offset, sizeof(*index));
   return true;
}

/* hk_isim_heap.h's heap addresses: a fixed address per heap, counted. */
struct hk_device;
static unsigned heap_calls;

static struct hk_device *
hk_cmd_buffer_device(struct hk_cmd_buffer *cmd)
{
   (void)cmd;
   return NULL;
}

static uint64_t
isim_heap_address(struct hk_device *dev, bool sampler, const uint64_t *constants,
                  unsigned constant_count)
{
   (void)dev, (void)constants, (void)constant_count;
   ++heap_calls;
   return sampler ? UINT64_C(0x7000020000) : UINT64_C(0x7000010000);
}

/* hk_cmd_buffer.c's pushed buffer k: a fixed address per buffer, counted. */
static unsigned pushed_calls;

static uint64_t
isim_pushed_buffer(struct hk_cmd_buffer *cmd, const struct isim_recipe *r, unsigned k)
{
   (void)cmd, (void)r;
   ++pushed_calls;
   return UINT64_C(0x7000030000) + 0x100 * k;
}

enum {
   R_VERTEX_COUNT = 1, /* VS: record VERTEX, a load-248 count and a VB load */
   R_DEPTH_RANGE,      /* FS: pointer table {244, vb 0} */
   R_VS_DEPTH_RANGE,   /* VS: pointer table {244}: refused */
   R_FS_COUNT,         /* FS: a load-248 count: refused */
   R_NO_LAYOUTS,       /* VS: a load-248 count, no record VERTEX: refused */
   R_TABLES,           /* FS: pointer table {49, 53}: textures, samplers, a constant */
   R_BLEND,            /* FS: a load-253 blend colour and a literal */
   R_VS_BLEND,         /* VS: a load-253 blend colour: refused */
   R_WIDE,             /* FS: pointer table {49, 53} in a recipe of 18 resources */
   R_HEAP,             /* FS: pointer table {texture heap, sampler heap}, a heap-index load */
   R_CALLS,            /* FS: pointer table {call record, pushed buffer 0, vb 0}, a function table */
   R_RECORD,           /* FS: pointer table {call record, vb 0} */
   R_STRIDE,           /* VS: a load-249 attribute stride, a load-248 count, record VERTEX of bound strides */
   R_FS_STRIDE,        /* FS: a load-249 attribute stride: refused */
   R_COUNT,
};
static struct isim_recipe recipes[R_COUNT - 1];

const struct isim_recipe *
isim_recipe_for(unsigned id)
{
   return id && id < R_COUNT ? &recipes[id - 1] : NULL;
}

#include "hk_isim_ranges.h"

/* ---- recording and replaying a launch ---- */

/* hk_g17p_launch_record() for the sources an iSim stage collects. */
static void
record(struct hk_cmd_buffer *cmd, const struct hk_shader *s,
       const struct agx3_ioto_uniform_range *ranges, const uint8_t *sources,
       size_t count, struct hk_g17p_launch *launch)
{
   memset(launch, 0, sizeof(*launch));
   launch->s = s;
   for (unsigned i = 0; i < count; ++i) {
      launch->source[i] = sources[i];
      launch->size_halfs[i] = ranges[i].size_halfs;
      switch (sources[i]) {
      case HK_G17P_RANGE_SOURCE_CONSTANT:
         launch->offset[i] = ranges[i].address;
         break;
      case HK_G17P_RANGE_SOURCE_VB:
      case HK_G17P_RANGE_SOURCE_ISIM:
         CHECK(cmd->isim.aux_shader == s);
         launch->set[i] = cmd->isim.aux[i].set;
         launch->descriptor_B[i] = cmd->isim.aux[i].arg;
         launch->offset[i] = cmd->isim.aux[i].offset;
         break;
      default:
         CHECK(!"source a launch cannot record");
      }
   }
}

/* hk_g17p_launch_replay_ex() for those sources: false where a range would
 * be collected again. */
static bool
replay(struct hk_cmd_buffer *cmd, const struct hk_g17p_launch *launch,
       size_t count, uint64_t *addresses)
{
   for (unsigned i = 0; i < count; ++i) {
      addresses[i] = launch->source[i] == HK_G17P_RANGE_SOURCE_CONSTANT
                        ? launch->offset[i]
                        : hk_isim_launch_address(cmd, launch, i);
      if (!addresses[i])
         return false;
   }
   return true;
}

static bool
collect(struct hk_cmd_buffer *cmd, struct hk_shader *s,
        struct agx3_ioto_uniform_range *ranges, uint8_t *sources, size_t *count)
{
   return isim_graphics_ranges(cmd, s, ranges, count, sources);
}

/* ---- references: what collecting the ranges computed before replay ---- */

struct layout {
   uint8_t binding;
   uint32_t stride;
};

/* The vertex ID bound of the load-248 count: elements every PerVertex buffer
 * holds, counting one that starts inside the range. */
static bool
ref_vertex_count_bound(const struct hk_addr_range *vb, const uint16_t *bound,
                       const struct layout *l, unsigned n, uint32_t *out)
{
   uint64_t elements = UINT32_MAX;
   if (!n)
      return false;
   for (unsigned i = 0; i < n; ++i) {
      const struct hk_addr_range b = vb[l[i].binding];
      const uint32_t stride = l[i].stride == ISIM_VERTEX_BIND_STRIDE
                                 ? bound[l[i].binding]
                                 : l[i].stride;
      if (!b.addr || !b.range)
         return false;
      if (stride) {
         const uint64_t range = b.range < UINT32_MAX ? b.range : UINT32_MAX;
         const uint64_t count = (range + stride - 1) / stride;
         if (count < elements)
            elements = count;
      }
   }
   *out = (uint32_t)elements;
   return true;
}

static bool
ref_vertex_count(const struct hk_addr_range *vb, const struct layout *l,
                 unsigned n, uint32_t *out)
{
   static const uint16_t none[MESA_VK_MAX_VERTEX_BINDINGS];
   return ref_vertex_count_bound(vb, none, l, n, out);
}

/* The depth-range table: u32 viewport count, then {min, max} per viewport. */
static unsigned
ref_depth_ranges(const struct vk_dynamic_graphics_state *dyn, uint32_t *words)
{
   const unsigned n = dyn->vp.viewport_count;
   if (!n || n > MESA_VK_MAX_VIEWPORTS)
      return 0;
   words[0] = n;
   for (unsigned i = 0; i < n; ++i) {
      const float a = dyn->vp.viewports[i].minDepth, b = dyn->vp.viewports[i].maxDepth;
      const float range[2] = {a < b ? a : b, a < b ? b : a};
      memcpy(&words[1 + 2 * i], range, sizeof(range));
   }
   return 1 + 2 * n;
}

/* ---- recipes ---- */

#define TABLES_FIRST 2
#define TABLES_SLOTS 4 /* two textures, two samplers */
#define WIDE_FIRST 15

static const struct layout vertex_layouts[] = {
   {.binding = 0, .stride = 16},
   {.binding = 2, .stride = 12},
   {.binding = 1, .stride = 0}, /* a constant-rate layout: bounds nothing */
};
#define CLAMP_HALF 10

/* Two layouts of MTLBufferLayoutStrideDynamic beside a constant-rate one. */
static const struct layout stride_layouts[] = {
   {.binding = 0, .stride = ISIM_VERTEX_BIND_STRIDE},
   {.binding = 2, .stride = ISIM_VERTEX_BIND_STRIDE},
   {.binding = 1, .stride = 0},
};
#define STRIDE_HALF 4

static void
set_vertex_record(struct isim_recipe *r, uint16_t guard, uint8_t reg,
                  uint8_t slot, uint16_t clamp, const struct layout *l,
                  unsigned n)
{
   uint8_t *p = r->vertex;
   p[0] = 1;
   p[1] = guard & 0xff, p[2] = guard >> 8;
   p[3] = reg, p[4] = slot;
   p[5] = clamp & 0xff, p[6] = clamp >> 8;
   p[7] = n;
   for (unsigned i = 0; i < n; ++i) {
      uint8_t *e = p + 8 + 5 * i;
      e[0] = l[i].binding;
      memcpy(e + 1, &l[i].stride, 4);
   }
   r->vertex_size = 8 + 5 * n;
}

static void
init_recipes(void)
{
   memset(recipes, 0, sizeof(recipes));

   struct isim_recipe *r = &recipes[R_VERTEX_COUNT - 1];
   r->buffers = 3;
   r->stages[0].uniforms = 64;
   r->stages[0].size = 64;
   r->stages[0].load_count = 2;
   r->stages[0].loads[0] = (struct isim_load){
      .start = CLAMP_HALF, .count = 2, .binding = ISIM_LOAD_VERTEX_COUNT,
   };
   r->stages[0].loads[1] = (struct isim_load){
      .start = 20, .count = 8, .binding = 1, .offset = 16,
   };
   set_vertex_record(r, 8, 4, 1, CLAMP_HALF, vertex_layouts,
                     ARRAY_SIZE(vertex_layouts));

   r = &recipes[R_DEPTH_RANGE - 1];
   r->buffers = 1;
   r->stages[1].uniforms = 16;
   r->stages[1].ptr_base = 0;
   r->stages[1].ptr_count = 2;
   r->stages[1].pointers[0] = ISIM_LOAD_DEPTH_RANGE;
   r->stages[1].pointers[1] = 0;
   r->flags = ISIM_RECIPE_WRITES_DEPTH;

   r = &recipes[R_VS_DEPTH_RANGE - 1];
   r->buffers = 1;
   r->stages[0].uniforms = 8;
   r->stages[0].ptr_count = 1;
   r->stages[0].pointers[0] = ISIM_LOAD_DEPTH_RANGE;

   r = &recipes[R_FS_COUNT - 1];
   r->buffers = 3;
   r->stages[1].uniforms = 16;
   r->stages[1].load_count = 1;
   r->stages[1].loads[0] = (struct isim_load){
      .start = CLAMP_HALF, .count = 2, .binding = ISIM_LOAD_VERTEX_COUNT,
   };
   set_vertex_record(r, 8, 4, 1, CLAMP_HALF, vertex_layouts,
                     ARRAY_SIZE(vertex_layouts));

   r = &recipes[R_NO_LAYOUTS - 1];
   r->buffers = 3;
   r->stages[0].uniforms = 64;
   r->stages[0].load_count = 1;
   r->stages[0].loads[0] = (struct isim_load){
      .start = CLAMP_HALF, .count = 2, .binding = ISIM_LOAD_VERTEX_COUNT,
   };

   /* Push slots 2-3 name textures, 4-5 samplers (the vertex stage's two
    * textures are slots 0-1); compare reads the first bound sampler and the
    * constant one (dense positions 0 and 2). */
   r = &recipes[R_TABLES - 1];
   r->buffers = 1;
   r->stages[0].textures = 0x3;
   r->stages[1].uniforms = 16;
   r->stages[1].ptr_count = 2;
   r->stages[1].pointers[0] = 49;
   r->stages[1].pointers[1] = 53;
   r->stages[1].first = TABLES_FIRST;
   r->stages[1].textures = 0x3;
   r->stages[1].samplers = 0x5;
   r->stages[1].constant_count = 1;
   r->stages[1].constants[0] = UINT64_C(0x80000000000001c0);
   r->stages[1].compare = 0x5;
   r->stages[1].one_d = 0x1;
   r->stages[1].one_d_array = 0x2;

   r = &recipes[R_BLEND - 1];
   r->buffers = 1;
   r->stages[1].uniforms = 16;
   r->stages[1].load_count = 2;
   r->stages[1].loads[0] = (struct isim_load){
      .start = 0, .count = 8, .binding = ISIM_LOAD_BLEND_CONSTANT,
   };
   r->stages[1].loads[1] = (struct isim_load){
      .start = 8, .count = 2, .binding = ISIM_LOAD_LITERAL,
      .literal = {1, 2, 3, 4},
   };
   r->flags = ISIM_RECIPE_BLEND_CONSTANT;

   r = &recipes[R_VS_BLEND - 1];
   r->buffers = 1;
   r->stages[0].uniforms = 16;
   r->stages[0].load_count = 1;
   r->stages[0].loads[0] = (struct isim_load){
      .start = 0, .count = 8, .binding = ISIM_LOAD_BLEND_CONSTANT,
   };

   /* 18 resources: texture words 4 bytes apart. The vertex stage's 15
    * textures take bytes 0-59; the fragment's textures 60 and 64, its
    * sampler 68 (index) and 72 (Metal word). */
   r = &recipes[R_WIDE - 1];
   r->buffers = 1;
   r->stages[0].textures = 0x7fff;
   r->stages[1].uniforms = 16;
   r->stages[1].ptr_count = 2;
   r->stages[1].pointers[0] = 49;
   r->stages[1].pointers[1] = 53;
   r->stages[1].first = WIDE_FIRST;
   r->stages[1].textures = 0x3;
   r->stages[1].samplers = 0x1;
   r->stages[1].compare = 0x1;

   r = &recipes[R_HEAP - 1];
   r->buffers = 1;
   r->stages[1].uniforms = 16;
   r->stages[1].ptr_count = 2;
   r->stages[1].pointers[0] = ISIM_POINTER_TEXTURE_HEAP;
   r->stages[1].pointers[1] = ISIM_POINTER_SAMPLER_HEAP;
   r->stages[1].textures = 0x1;
   r->stages[1].load_count = 1;
   r->stages[1].loads[0] = (struct isim_load){
      .start = 8, .count = 2, .binding = ISIM_LOAD_HEAP_INDEX, .literal = {0},
   };

   r = &recipes[R_CALLS - 1];
   r->buffers = 1;
   r->pushed_buffers = 1;
   r->stages[1].uniforms = 32;
   r->stages[1].ptr_count = 3;
   r->stages[1].pointers[0] = ISIM_POINTER_CALL_RECORD;
   r->stages[1].pointers[1] = ISIM_POINTER_PUSHED_BUFFER;
   r->stages[1].pointers[2] = 0;
   r->functions.count = 1;
   r->functions.ptr_base = 20;
   r->functions.ptr_count = 2;
   r->functions.bindings[0] = 0;
   r->functions.bindings[1] = 255;

   r = &recipes[R_RECORD - 1];
   r->buffers = 1;
   r->stages[1].uniforms = 16;
   r->stages[1].ptr_count = 2;
   r->stages[1].pointers[0] = ISIM_POINTER_CALL_RECORD;
   r->stages[1].pointers[1] = 0;

   /* Layouts 0 and 2 of MTLBufferLayoutStrideDynamic: Apple's AttributeStride
    * words at dwords 0 and 2 of the range (the low dword of each 64-bit
    * value; the range ends at the last one's low dword). */
   r = &recipes[R_STRIDE - 1];
   r->buffers = 3;
   r->stages[0].uniforms = 64;
   r->stages[0].size = 64;
   r->stages[0].load_count = 2;
   r->stages[0].loads[0] = (struct isim_load){
      .start = STRIDE_HALF, .count = 6, .binding = ISIM_LOAD_ATTRIBUTE_STRIDE,
      .literal = {0, 255, 2},
   };
   r->stages[0].loads[1] = (struct isim_load){
      .start = CLAMP_HALF, .count = 2, .binding = ISIM_LOAD_VERTEX_COUNT,
   };
   set_vertex_record(r, 8, 4, 1, CLAMP_HALF, stride_layouts,
                     ARRAY_SIZE(stride_layouts));

   r = &recipes[R_FS_STRIDE - 1];
   r->buffers = 3;
   r->stages[1].uniforms = 16;
   r->stages[1].load_count = 1;
   r->stages[1].loads[0] = (struct isim_load){
      .start = 0, .count = 2, .binding = ISIM_LOAD_ATTRIBUTE_STRIDE,
      .literal = {0},
   };
}

static uint32_t
word_at(uint64_t addr)
{
   uint32_t w;
   memcpy(&w, gpu_at(addr, 4), 4);
   return w;
}

static uint64_t rng = 0x9e3779b97f4a7c15ull;
static uint64_t
next(void)
{
   rng ^= rng << 13, rng ^= rng >> 7, rng ^= rng << 17;
   return rng;
}

/* ---- ISIM_LOAD_VERTEX_COUNT ---- */

/* Collect the vertex-count stage, record it, and check that the recorded
 * launch replays what a fresh collection and the reference compute for the
 * current buffers, or refuses as they do. */
static void
check_vertex_count_state(struct hk_cmd_buffer *cmd, struct hk_shader *vs,
                         const struct hk_g17p_launch *launch, size_t count)
{
   const struct hk_addr_range *vb = cmd->state.gfx.vb;
   uint32_t want = 0;
   const bool ok = ref_vertex_count(vb, vertex_layouts, ARRAY_SIZE(vertex_layouts),
                                    &want) &&
                   vb[1].addr && !(vb[1].addr & 3) && vb[1].range >= 32;

   uint64_t replayed[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
   const bool replay_ok = replay(cmd, launch, count, replayed);

   struct agx3_ioto_uniform_range ranges[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
   uint8_t sources[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
   size_t fresh_count = 0;
   const bool fresh_ok = collect(cmd, vs, ranges, sources, &fresh_count);

   CHECK(replay_ok == ok);
   CHECK(fresh_ok == ok);
   if (!ok)
      return;
   CHECK(fresh_count == count);
   CHECK(word_at(replayed[0]) == want);
   CHECK(word_at(ranges[0].address) == want);
   CHECK(replayed[1] == vb[1].addr + 16);
   CHECK(ranges[1].address == replayed[1]);
}

static void
test_vertex_count(void)
{
   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   struct hk_addr_range *vb = cmd->state.gfx.vb;
   struct hk_shader vs = {.info = {.isim_recipe = R_VERTEX_COUNT,
                                   .stage = MESA_SHADER_VERTEX}};
   vb[0] = (struct hk_addr_range){0x10000, 1000};
   vb[1] = (struct hk_addr_range){0x20000, 64};
   vb[2] = (struct hk_addr_range){0x30000, 120};

   struct agx3_ioto_uniform_range ranges[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
   uint8_t sources[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
   size_t count = 0;
   CHECK(collect(cmd, &vs, ranges, sources, &count));
   CHECK(count == 2);
   /* The count is rebuilt from the draw state; the buffer load follows vb[1]. */
   CHECK(sources[0] == HK_G17P_RANGE_SOURCE_ISIM);
   CHECK(cmd->isim.aux[0].set == HK_ISIM_RANGE_VERTEX_COUNT);
   CHECK(cmd->isim.aux[0].arg == 0);
   CHECK(ranges[0].start_halfs == CLAMP_HALF && ranges[0].size_halfs == 2);
   CHECK(sources[1] == HK_G17P_RANGE_SOURCE_VB);
   /* min(ceil(1000 / 16), ceil(120 / 12)); the stride-0 layout bounds nothing. */
   CHECK(word_at(ranges[0].address) == 10);

   struct hk_g17p_launch launch;
   record(cmd, &vs, ranges, sources, count, &launch);

   /* Unchanged buffers: the replay reuses the count's upload. */
   uint64_t replayed[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
   unsigned before = uploads;
   CHECK(replay(cmd, &launch, count, replayed));
   CHECK(replayed[0] == ranges[0].address && uploads == before);
   CHECK(replayed[1] == ranges[1].address);

   /* A resize of a bounding buffer is a new count, from replay and from a
    * fresh collection alike. */
   vb[2].range = 240;
   check_vertex_count_state(cmd, &vs, &launch, count);
   vb[0].range = 100; /* ceil(100 / 16) = 7 */
   check_vertex_count_state(cmd, &vs, &launch, count);
   CHECK(replay(cmd, &launch, count, replayed) && word_at(replayed[0]) == 7);
   vb[0].range = 17; /* an element that starts inside the range counts */
   check_vertex_count_state(cmd, &vs, &launch, count);
   CHECK(replay(cmd, &launch, count, replayed) && word_at(replayed[0]) == 2);
   vb[0].range = UINT64_C(1) << 40; /* clamped to 32 bits before dividing */
   vb[2].range = UINT64_C(1) << 40;
   check_vertex_count_state(cmd, &vs, &launch, count);
   CHECK(replay(cmd, &launch, count, replayed) &&
         word_at(replayed[0]) == DIV_ROUND_UP((uint64_t)UINT32_MAX, 16));

   /* A move without a resize keeps the count but not the VB load. */
   vb[0] = (struct hk_addr_range){0x10000, 1000};
   vb[2] = (struct hk_addr_range){0x30000, 120};
   CHECK(replay(cmd, &launch, count, replayed));
   const uint64_t count_addr = replayed[0];
   vb[1].addr = 0x50000;
   before = uploads;
   CHECK(replay(cmd, &launch, count, replayed));
   CHECK(replayed[0] == count_addr && uploads == before);
   CHECK(replayed[1] == 0x50000 + 16);

   /* Refusals: an unbound or empty buffer a layout names, the constant-rate
    * one included, refuses both. */
   vb[1].addr = 0;
   check_vertex_count_state(cmd, &vs, &launch, count);
   vb[1] = (struct hk_addr_range){0x20000, 0};
   check_vertex_count_state(cmd, &vs, &launch, count);
   vb[1] = (struct hk_addr_range){0x20000, 64};
   vb[2].addr = 0;
   check_vertex_count_state(cmd, &vs, &launch, count);
   vb[2] = (struct hk_addr_range){0x30000, 120};
   check_vertex_count_state(cmd, &vs, &launch, count);

   /* Random buffer states. */
   for (unsigned it = 0; it < 4000; ++it) {
      for (unsigned b = 0; b < 3; ++b) {
         const uint64_t r = next();
         switch (r & 7) {
         case 0: vb[b].addr = 0; break;
         case 1: vb[b].range = 0; break;
         case 2: vb[b].range = (r >> 8) & ((UINT64_C(1) << 36) - 1); break;
         default: vb[b].range = (r >> 8) & 0xfff; break;
         }
         if ((r & 7) != 0 && !vb[b].addr)
            vb[b].addr = 0x10000 * (b + 1);
         if ((r >> 60) == 1)
            vb[b].addr += 0x100;
      }
      check_vertex_count_state(cmd, &vs, &launch, count);
   }

   /* The count only applies to a vertex stage with a record VERTEX bound. */
   struct hk_shader fs = {.info = {.isim_recipe = R_FS_COUNT,
                                   .stage = MESA_SHADER_FRAGMENT}};
   vb[0] = (struct hk_addr_range){0x10000, 1000};
   vb[1] = (struct hk_addr_range){0x20000, 64};
   vb[2] = (struct hk_addr_range){0x30000, 120};
   CHECK(!collect(cmd, &fs, ranges, sources, &count));
   CHECK(!isim_range_address(cmd, &fs, HK_ISIM_RANGE_VERTEX_COUNT, 0));
   struct hk_shader bare = {.info = {.isim_recipe = R_NO_LAYOUTS,
                                     .stage = MESA_SHADER_VERTEX}};
   CHECK(!collect(cmd, &bare, ranges, sources, &count));
   CHECK(!isim_range_address(cmd, &bare, HK_ISIM_RANGE_VERTEX_COUNT, 0));
   /* A replay never computes the count of a load that is not one. */
   CHECK(!isim_range_address(cmd, &vs, HK_ISIM_RANGE_VERTEX_COUNT, 1));
   CHECK(!isim_range_address(cmd, &vs, HK_ISIM_RANGE_VERTEX_COUNT, 12));
   free(cmd);
}

/* ---- ISIM_LOAD_DEPTH_RANGE ---- */

/* The depth-range table the pointer table at addr names, against the
 * reference for the current viewports; vb[0] is the other pointer. */
static void
check_depth_pointers(const struct hk_cmd_buffer *cmd, uint64_t addr)
{
   uint64_t pointers[2];
   memcpy(pointers, gpu_at(addr, sizeof(pointers)), sizeof(pointers));
   CHECK(pointers[1] == cmd->state.gfx.vb[0].addr);
   uint32_t want[1 + 2 * MESA_VK_MAX_VIEWPORTS];
   const unsigned n = ref_depth_ranges(&cmd->vk.dynamic_graphics_state, want);
   CHECK(n);
   CHECK(!memcmp(gpu_at(pointers[0], n * 4), want, n * 4));
}

static void
check_depth_state(struct hk_cmd_buffer *cmd, struct hk_shader *fs,
                  const struct hk_g17p_launch *launch, size_t count)
{
   uint32_t want[1 + 2 * MESA_VK_MAX_VIEWPORTS];
   const struct hk_addr_range vb0 = cmd->state.gfx.vb[0];
   const bool ok = ref_depth_ranges(&cmd->vk.dynamic_graphics_state, want) &&
                   vb0.range && !(vb0.addr & 3) && vb0.addr;

   uint64_t replayed[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
   const bool replay_ok = replay(cmd, launch, count, replayed);
   struct agx3_ioto_uniform_range ranges[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
   uint8_t sources[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
   size_t fresh_count = 0;
   const bool fresh_ok = collect(cmd, fs, ranges, sources, &fresh_count);

   CHECK(replay_ok == ok);
   CHECK(fresh_ok == ok);
   if (!ok)
      return;
   CHECK(fresh_count == count);
   check_depth_pointers(cmd, replayed[0]);
   check_depth_pointers(cmd, ranges[0].address);
}

static void
set_viewports(struct hk_cmd_buffer *cmd, unsigned n, const float *depths)
{
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   dyn->vp.viewport_count = n;
   for (unsigned i = 0; i < n && i < MESA_VK_MAX_VIEWPORTS; ++i) {
      dyn->vp.viewports[i] = (VkViewport){
         .width = 64, .height = 64,
         .minDepth = depths[2 * i], .maxDepth = depths[2 * i + 1],
      };
   }
}

static void
test_depth_range(void)
{
   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   struct hk_shader fs = {.info = {.isim_recipe = R_DEPTH_RANGE,
                                   .stage = MESA_SHADER_FRAGMENT}};
   cmd->state.gfx.vb[0] = (struct hk_addr_range){0x10000, 64};
   set_viewports(cmd, 1, (const float[]){0.25f, 0.75f});

   struct agx3_ioto_uniform_range ranges[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
   uint8_t sources[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
   size_t count = 0;
   CHECK(collect(cmd, &fs, ranges, sources, &count));
   CHECK(count == 1);
   CHECK(sources[0] == HK_G17P_RANGE_SOURCE_ISIM);
   CHECK(cmd->isim.aux[0].set == HK_ISIM_RANGE_POINTERS);
   CHECK(ranges[0].start_halfs == 0 && ranges[0].size_halfs == 8);
   check_depth_pointers(cmd, ranges[0].address);

   struct hk_g17p_launch launch;
   record(cmd, &fs, ranges, sources, count, &launch);

   /* Unchanged viewports: the pointer table and its depth table are reused. */
   uint64_t replayed[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
   unsigned before = uploads;
   CHECK(replay(cmd, &launch, count, replayed));
   CHECK(replayed[0] == ranges[0].address && uploads == before);

   /* A new range is a new depth table, so a new pointer table. */
   set_viewports(cmd, 1, (const float[]){0.0f, 0.5f});
   check_depth_state(cmd, &fs, &launch, count);
   CHECK(replay(cmd, &launch, count, replayed) && replayed[0] != ranges[0].address);
   /* The cache keeps the latest table: going back uploads it again, and an
    * unchanged replay after that reuses it. */
   set_viewports(cmd, 1, (const float[]){0.25f, 0.75f});
   check_depth_state(cmd, &fs, &launch, count);
   CHECK(replay(cmd, &launch, count, replayed));
   const uint64_t again = replayed[0];
   before = uploads;
   CHECK(replay(cmd, &launch, count, replayed));
   CHECK(replayed[0] == again && uploads == before);

   /* Inverted ranges are ordered; several viewports; every viewport (past the
    * upload cache's 128 bytes). */
   set_viewports(cmd, 1, (const float[]){0.9f, 0.1f});
   check_depth_state(cmd, &fs, &launch, count);
   set_viewports(cmd, 3, (const float[]){0, 1, 0.5f, 0.25f, 1, 1});
   check_depth_state(cmd, &fs, &launch, count);
   float all[2 * MESA_VK_MAX_VIEWPORTS];
   for (unsigned i = 0; i < ARRAY_SIZE(all); ++i)
      all[i] = (float)i / ARRAY_SIZE(all);
   set_viewports(cmd, MESA_VK_MAX_VIEWPORTS, all);
   check_depth_state(cmd, &fs, &launch, count);

   /* A vertex buffer move rebuilds the other pointer. */
   set_viewports(cmd, 1, (const float[]){0.25f, 0.75f});
   cmd->state.gfx.vb[0].addr = 0x70000;
   check_depth_state(cmd, &fs, &launch, count);

   /* Refusals: no viewport, or an unusable buffer, refuses both. */
   cmd->vk.dynamic_graphics_state.vp.viewport_count = 0;
   check_depth_state(cmd, &fs, &launch, count);
   set_viewports(cmd, 1, (const float[]){0.25f, 0.75f});
   cmd->state.gfx.vb[0].range = 0;
   check_depth_state(cmd, &fs, &launch, count);
   cmd->state.gfx.vb[0] = (struct hk_addr_range){0x10002, 64};
   check_depth_state(cmd, &fs, &launch, count);
   cmd->state.gfx.vb[0] = (struct hk_addr_range){0x10000, 64};

   /* Random viewports. */
   for (unsigned it = 0; it < 4000; ++it) {
      float d[2 * MESA_VK_MAX_VIEWPORTS];
      const unsigned n = next() % (MESA_VK_MAX_VIEWPORTS + 1);
      for (unsigned i = 0; i < 2 * n; ++i)
         d[i] = (float)(next() % 9) / 8.0f;
      set_viewports(cmd, n, d);
      check_depth_state(cmd, &fs, &launch, count);
   }

   /* Only a fragment pointer table names the depth-range table. */
   struct hk_shader vs = {.info = {.isim_recipe = R_VS_DEPTH_RANGE,
                                   .stage = MESA_SHADER_VERTEX}};
   set_viewports(cmd, 1, (const float[]){0.25f, 0.75f});
   CHECK(!collect(cmd, &vs, ranges, sources, &count));
   CHECK(!isim_range_address(cmd, &vs, HK_ISIM_RANGE_POINTERS, 0));
   free(cmd);
}

/* ---- the texture/sampler tables of a pointer table ---- */

static bool
same_table(uint64_t a, uint64_t b)
{
   const uint32_t n = word_at(a);
   return n == word_at(b) && !memcmp(gpu_at(a, 4 * n), gpu_at(b, 4 * n), 4 * n);
}

/* Replay the tables stage and collect it again: both build the pointer
 * table of a fresh isim_stage_tables() call, or both refuse where it does. */
static void
check_tables_state(struct hk_cmd_buffer *cmd, struct hk_shader *fs,
                   const struct hk_g17p_launch *launch, size_t count)
{
   const struct isim_recipe *r = isim_recipe_for(fs->info.isim_recipe);
   const struct isim_stage *p = &r->stages[1];
   uint64_t want[2];
   const bool ok = isim_stage_tables(cmd, &cmd->state.gfx.descriptors, r, p->first,
                                     p->textures, p->samplers, p->constants,
                                     p->constant_count, p->compare, p->one_d,
                                     p->one_d_array, want);

   uint64_t replayed[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
   const bool replay_ok = replay(cmd, launch, count, replayed);
   struct agx3_ioto_uniform_range ranges[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
   uint8_t sources[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
   size_t fresh_count = 0;
   const bool fresh_ok = collect(cmd, fs, ranges, sources, &fresh_count);

   CHECK(replay_ok == ok);
   CHECK(fresh_ok == ok);
   if (!ok)
      return;
   CHECK(fresh_count == count && ranges[0].address == replayed[0]);
   uint64_t pointers[2];
   memcpy(pointers, gpu_at(replayed[0], sizeof(pointers)), sizeof(pointers));
   CHECK(same_table(pointers[0], want[0]));
   CHECK(same_table(pointers[1], want[1]));
}

static void
set_push(struct hk_cmd_buffer *cmd, unsigned slot, unsigned half, uint32_t word)
{
   struct hk_descriptor_state *desc = &cmd->state.gfx.descriptors;
   memcpy(desc->root.push + 8 * slot + 4 * half, &word, sizeof(word));
   desc->push_written_dwords |= BITFIELD64_BIT(2 * slot + half);
}

static void
test_tables(void)
{
   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   struct hk_descriptor_state *desc = &cmd->state.gfx.descriptors;
   struct hk_descriptor_set set = {.addr = 0x800000, .update_seq = 1};
   struct hk_shader fs = {.info = {.isim_recipe = R_TABLES,
                                   .stage = MESA_SHADER_FRAGMENT}};
   desc->sets[1] = &set;
   for (unsigned i = 0; i < TABLES_SLOTS; ++i) {
      set_push(cmd, TABLES_FIRST + i, 0, 10 + i);
      set_push(cmd, TABLES_FIRST + i, 1, 0x10000 * i);
   }

   struct agx3_ioto_uniform_range ranges[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
   uint8_t sources[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
   size_t count = 0;
   CHECK(collect(cmd, &fs, ranges, sources, &count));
   CHECK(count == 1);
   CHECK(sources[0] == HK_G17P_RANGE_SOURCE_ISIM);
   CHECK(cmd->isim.aux[0].set == HK_ISIM_RANGE_POINTERS);
   struct hk_g17p_launch launch;
   record(cmd, &fs, ranges, sources, count, &launch);
   check_tables_state(cmd, &fs, &launch, count);

   /* Unchanged state: the cached tables and pointer table are reused. */
   uint64_t replayed[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
   unsigned calls = table_calls, before = uploads;
   CHECK(replay(cmd, &launch, count, replayed));
   CHECK(table_calls == calls && uploads == before && replayed[0] == ranges[0].address);

   /* Only a sampler's Metal word (compare function, border, pixel
    * coordinates) changes: the tables are built again. */
   const unsigned sampler = TABLES_FIRST + 2;
   set_push(cmd, sampler, 1, 0x30021);
   calls = table_calls;
   CHECK(replay(cmd, &launch, count, replayed));
   CHECK(table_calls == calls + 1);
   check_tables_state(cmd, &fs, &launch, count);
   /* An unwritten Metal word reads as 0; written again, it counts again. */
   desc->push_written_dwords &= ~BITFIELD64_BIT(2 * sampler + 1);
   check_tables_state(cmd, &fs, &launch, count);
   set_push(cmd, sampler, 1, 0x30021);
   check_tables_state(cmd, &fs, &launch, count);
   /* The index, set 1's records and its address. */
   set_push(cmd, TABLES_FIRST, 0, 77);
   check_tables_state(cmd, &fs, &launch, count);
   set.update_seq++;
   check_tables_state(cmd, &fs, &launch, count);
   set.addr += 0x1000;
   check_tables_state(cmd, &fs, &launch, count);
   /* Refusals: an unwritten index, set 1 missing or bound as buffers. */
   desc->push_written_dwords &= ~BITFIELD64_BIT(2 * (TABLES_FIRST + 1));
   check_tables_state(cmd, &fs, &launch, count);
   set_push(cmd, TABLES_FIRST + 1, 0, 11);
   desc->sets[1] = NULL;
   check_tables_state(cmd, &fs, &launch, count);
   desc->sets[1] = &set;
   desc->buffer_active = BITFIELD_BIT(1);
   check_tables_state(cmd, &fs, &launch, count);
   desc->buffer_active = 0;

   /* Random words from small sets, so cached keys come round again. */
   for (unsigned it = 0; it < 4000; ++it) {
      const unsigned slot = TABLES_FIRST + next() % TABLES_SLOTS;
      switch (next() % 6) {
      case 0:
      case 1:
         set_push(cmd, slot, 0, 10 + next() % 3);
         break;
      case 2:
      case 3:
         set_push(cmd, slot, 1, (uint32_t)(next() % 3) << 16 | (next() % 2));
         break;
      case 4:
         desc->push_written_dwords ^= BITFIELD64_BIT(2 * slot + 1);
         break;
      default:
         set.update_seq += next() % 2;
         break;
      }
      check_tables_state(cmd, &fs, &launch, count);
   }
   free(cmd);
}

/* A recipe of more than ISIM_WIDE_RESOURCES resources packs its texture
 * words 4 bytes apart: the cached tables follow the words the tables are
 * built from, not 8-byte slots. */
static void
set_word(struct hk_cmd_buffer *cmd, unsigned offset, uint32_t word)
{
   struct hk_descriptor_state *desc = &cmd->state.gfx.descriptors;
   memcpy(desc->root.push + offset, &word, sizeof(word));
   desc->push_written_dwords |= BITFIELD64_BIT(offset / 4);
}

static void
test_wide_tables(void)
{
   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   struct hk_descriptor_state *desc = &cmd->state.gfx.descriptors;
   struct hk_descriptor_set set = {.addr = 0x900000, .update_seq = 1};
   struct hk_shader fs = {.info = {.isim_recipe = R_WIDE,
                                   .stage = MESA_SHADER_FRAGMENT}};
   const struct isim_recipe *r = &recipes[R_WIDE - 1];
   CHECK(isim_push_offset(r, WIDE_FIRST) == 60);
   CHECK(isim_push_offset(r, WIDE_FIRST + 1) == 64);
   CHECK(isim_push_offset(r, WIDE_FIRST + 2) == 68);
   desc->sets[1] = &set;
   for (unsigned w = 0; w < 19; ++w)
      set_word(cmd, 4 * w, 20 + w);

   struct agx3_ioto_uniform_range ranges[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
   uint8_t sources[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
   size_t count = 0;
   CHECK(collect(cmd, &fs, ranges, sources, &count));
   CHECK(count == 1 && sources[0] == HK_G17P_RANGE_SOURCE_ISIM);
   struct hk_g17p_launch launch;
   record(cmd, &fs, ranges, sources, count, &launch);
   check_tables_state(cmd, &fs, &launch, count);

   uint64_t replayed[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
   unsigned calls = table_calls;
   CHECK(replay(cmd, &launch, count, replayed));
   CHECK(table_calls == calls);
   /* Words the tables are not built from: still a hit. */
   set_word(cmd, 128, 999);
   set_word(cmd, 56, 999);
   CHECK(replay(cmd, &launch, count, replayed));
   CHECK(table_calls == calls);
   /* The second texture's word sits where an 8-byte slot layout would read
    * the first texture's high half. */
   set_word(cmd, 64, 77);
   CHECK(replay(cmd, &launch, count, replayed));
   CHECK(table_calls == calls + 1);
   check_tables_state(cmd, &fs, &launch, count);
   /* The sampler's index and Metal word. */
   set_word(cmd, 68, 5);
   check_tables_state(cmd, &fs, &launch, count);
   set_word(cmd, 72, 0x30021);
   check_tables_state(cmd, &fs, &launch, count);
   desc->push_written_dwords &= ~BITFIELD64_BIT(72 / 4);
   check_tables_state(cmd, &fs, &launch, count);
   /* Unwritten index: refused by both. */
   desc->push_written_dwords &= ~BITFIELD64_BIT(60 / 4);
   check_tables_state(cmd, &fs, &launch, count);
   set_word(cmd, 60, 20);

   for (unsigned it = 0; it < 4000; ++it) {
      static const unsigned offsets[] = {60, 64, 68, 72};
      const unsigned at = offsets[next() % ARRAY_SIZE(offsets)];
      switch (next() % 4) {
      case 0:
      case 1:
         set_word(cmd, at, 20 + next() % 3);
         break;
      case 2:
         desc->push_written_dwords ^= BITFIELD64_BIT(72 / 4);
         break;
      default:
         set.update_seq += next() % 2;
         break;
      }
      check_tables_state(cmd, &fs, &launch, count);
   }
   free(cmd);
}

/* ---- heap mode ---- */

/* A pointer table naming the texture or sampler heap, and a heap-index load,
 * are collected again at every launch (UPLOADED, never recorded), with the
 * heap addresses and the bound resources' indices of the current state. */
static void
test_heap_stage(void)
{
   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   struct hk_descriptor_state *desc = &cmd->state.gfx.descriptors;
   struct hk_shader fs = {.info = {.isim_recipe = R_HEAP,
                                   .stage = MESA_SHADER_FRAGMENT}};
   struct agx3_ioto_uniform_range ranges[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
   uint8_t sources[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
   size_t count = 0;

   /* The texture's index is unwritten: refused. */
   CHECK(!collect(cmd, &fs, ranges, sources, &count));
   for (unsigned it = 0; it < 16; ++it) {
      const uint32_t index = 1 + next() % 1000;
      memcpy(desc->root.push, &index, sizeof(index));
      desc->push_written_dwords |= BITFIELD64_BIT(0);
      const unsigned before = heap_calls;
      count = 0;
      CHECK(collect(cmd, &fs, ranges, sources, &count));
      CHECK(count == 2 && heap_calls == before + 2);
      CHECK(sources[0] == HK_G17P_RANGE_SOURCE_UPLOADED);
      CHECK(sources[1] == HK_G17P_RANGE_SOURCE_UPLOADED);
      uint64_t pointers[2];
      memcpy(pointers, gpu_at(ranges[0].address, sizeof(pointers)), sizeof(pointers));
      CHECK(pointers[0] == UINT64_C(0x7000010000) && pointers[1] == UINT64_C(0x7000020000));
      CHECK(word_at(ranges[1].address) == index);
   }
   free(cmd);
}

/* ---- the call record, pushed buffers and linked functions ---- */

/* A pointer table naming the call record (a fresh one per draw) or a pushed
 * buffer, and a fragment's linked-function table, are collected at every
 * launch (UPLOADED), never replayed. */
static void
test_calls_stage(void)
{
   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   struct hk_shader fs = {.info = {.isim_recipe = R_CALLS,
                                   .stage = MESA_SHADER_FRAGMENT}};
   struct agx3_ioto_uniform_range ranges[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
   uint8_t sources[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
   uint64_t record = 0;
   for (unsigned it = 0; it < 8; ++it) {
      cmd->state.gfx.vb[0] = (struct hk_addr_range){0x10000 + 0x100 * (it & 1), 64};
      const unsigned before = pushed_calls;
      size_t count = 0;
      memset(sources, 0xff, sizeof(sources));
      CHECK(collect(cmd, &fs, ranges, sources, &count));
      CHECK(count == 2 && pushed_calls == before + 1);
      CHECK(sources[0] == HK_G17P_RANGE_SOURCE_UPLOADED);
      CHECK(sources[1] == HK_G17P_RANGE_SOURCE_UPLOADED);
      uint64_t pointers[3];
      memcpy(pointers, gpu_at(ranges[0].address, sizeof(pointers)), sizeof(pointers));
      CHECK(pointers[0] && pointers[0] != record);
      record = pointers[0];
      CHECK(pointers[1] == UINT64_C(0x7000030000));
      CHECK(pointers[2] == cmd->state.gfx.vb[0].addr);
      CHECK(ranges[1].start_halfs == 20 && ranges[1].size_halfs == 8);
      uint64_t functions[2];
      memcpy(functions, gpu_at(ranges[1].address, sizeof(functions)), sizeof(functions));
      CHECK(functions[0] == cmd->state.gfx.vb[0].addr && functions[1] == 0);
   }
   /* The call record alone makes a table UPLOADED: a fresh record per draw. */
   struct hk_shader rs = {.info = {.isim_recipe = R_RECORD,
                                   .stage = MESA_SHADER_FRAGMENT}};
   for (unsigned it = 0; it < 4; ++it) {
      size_t count = 0;
      CHECK(collect(cmd, &rs, ranges, sources, &count));
      CHECK(count == 1 && sources[0] == HK_G17P_RANGE_SOURCE_UPLOADED);
      uint64_t pointers[2];
      memcpy(pointers, gpu_at(ranges[0].address, sizeof(pointers)), sizeof(pointers));
      CHECK(pointers[0] && pointers[0] != record);
      record = pointers[0];
      CHECK(pointers[1] == cmd->state.gfx.vb[0].addr);
   }
   /* An unbound function-table buffer is refused. */
   cmd->state.gfx.vb[0].range = 0;
   size_t count = 0;
   CHECK(!collect(cmd, &fs, ranges, sources, &count));
   free(cmd);
}

/* ---- ISIM_LOAD_BLEND_CONSTANT ---- */

/* The blend colour is collected again at every launch: its range is
 * UPLOADED, which hk_g17p_launch_record() does not record, and holds the
 * current setBlendColor floats. */
static void
test_blend_constant(void)
{
   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   struct hk_shader fs = {.info = {.isim_recipe = R_BLEND,
                                   .stage = MESA_SHADER_FRAGMENT}};
   struct agx3_ioto_uniform_range ranges[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
   uint8_t sources[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
   float *blend = cmd->vk.dynamic_graphics_state.cb.blend_constants;
   for (unsigned it = 0; it < 64; ++it) {
      for (unsigned c = 0; c < 4; ++c)
         blend[c] = (float)(next() % 5) / 4.0f;
      size_t count = 0;
      memset(sources, 0xff, sizeof(sources));
      CHECK(collect(cmd, &fs, ranges, sources, &count));
      CHECK(count == 2);
      CHECK(sources[0] == HK_G17P_RANGE_SOURCE_UPLOADED);
      CHECK(ranges[0].start_halfs == 0 && ranges[0].size_halfs == 8);
      CHECK(!memcmp(gpu_at(ranges[0].address, 16), blend, 16));
      CHECK(sources[1] == HK_G17P_RANGE_SOURCE_CONSTANT);
   }

   /* Only a fragment stage reads the blend colour. */
   struct hk_shader vs = {.info = {.isim_recipe = R_VS_BLEND,
                                   .stage = MESA_SHADER_VERTEX}};
   size_t count = 0;
   CHECK(!collect(cmd, &vs, ranges, sources, &count));
   free(cmd);
}

/* ---- ISIM_LOAD_ATTRIBUTE_STRIDE ---- */

/* Collect the attribute-stride stage, record it, and check that the recorded
 * launch replays what a fresh collection and the reference compute for the
 * current strides and buffers: the words are the bound strides of bindings 0
 * and 2 around a zero word, and the count divides by the bound strides. */
static void
check_stride_state(struct hk_cmd_buffer *cmd, struct hk_shader *vs,
                   const struct hk_g17p_launch *launch, size_t count)
{
   const uint16_t *bound = cmd->vk.dynamic_graphics_state.vi_binding_strides;
   uint32_t want = 0;
   const bool ok = ref_vertex_count_bound(cmd->state.gfx.vb, bound, stride_layouts,
                                          ARRAY_SIZE(stride_layouts), &want);
   const uint32_t words[3] = {bound[0], 0, bound[2]};

   uint64_t replayed[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
   const bool replay_ok = replay(cmd, launch, count, replayed);
   struct agx3_ioto_uniform_range ranges[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
   uint8_t sources[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
   size_t fresh_count = 0;
   const bool fresh_ok = collect(cmd, vs, ranges, sources, &fresh_count);

   CHECK(replay_ok == ok);
   CHECK(fresh_ok == ok);
   if (!ok)
      return;
   CHECK(fresh_count == count);
   CHECK(!memcmp(gpu_at(replayed[0], sizeof(words)), words, sizeof(words)));
   CHECK(!memcmp(gpu_at(ranges[0].address, sizeof(words)), words, sizeof(words)));
   CHECK(word_at(replayed[1]) == want);
   CHECK(word_at(ranges[1].address) == want);
}

static void
test_attribute_stride(void)
{
   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   struct hk_addr_range *vb = cmd->state.gfx.vb;
   uint16_t *bound = cmd->vk.dynamic_graphics_state.vi_binding_strides;
   struct hk_shader vs = {.info = {.isim_recipe = R_STRIDE,
                                   .stage = MESA_SHADER_VERTEX}};
   vb[0] = (struct hk_addr_range){0x10000, 1000};
   vb[1] = (struct hk_addr_range){0x20000, 64};
   vb[2] = (struct hk_addr_range){0x30000, 120};
   bound[0] = 16, bound[1] = 4, bound[2] = 20;

   struct agx3_ioto_uniform_range ranges[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
   uint8_t sources[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
   size_t count = 0;
   CHECK(collect(cmd, &vs, ranges, sources, &count));
   CHECK(count == 2);
   /* The words are rebuilt from the bound strides. */
   CHECK(sources[0] == HK_G17P_RANGE_SOURCE_ISIM);
   CHECK(cmd->isim.aux[0].set == HK_ISIM_RANGE_ATTRIBUTE_STRIDE);
   CHECK(cmd->isim.aux[0].arg == 0);
   CHECK(ranges[0].start_halfs == STRIDE_HALF && ranges[0].size_halfs == 6);
   CHECK(word_at(ranges[0].address) == 16);
   CHECK(word_at(ranges[0].address + 4) == 0);
   CHECK(word_at(ranges[0].address + 8) == 20);
   /* min(ceil(1000 / 16), ceil(120 / 20)); binding 1's bound stride is not
    * its layout's, which is constant-rate. */
   CHECK(sources[1] == HK_G17P_RANGE_SOURCE_ISIM);
   CHECK(cmd->isim.aux[1].set == HK_ISIM_RANGE_VERTEX_COUNT);
   CHECK(word_at(ranges[1].address) == 6);

   struct hk_g17p_launch launch;
   record(cmd, &vs, ranges, sources, count, &launch);

   /* Unchanged strides: the replay reuses both uploads. */
   uint64_t replayed[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
   unsigned before = uploads;
   CHECK(replay(cmd, &launch, count, replayed));
   CHECK(replayed[0] == ranges[0].address && replayed[1] == ranges[1].address);
   CHECK(uploads == before);

   /* A new bound stride is new words and a new count. */
   bound[2] = 12;
   check_stride_state(cmd, &vs, &launch, count);
   CHECK(replay(cmd, &launch, count, replayed) && word_at(replayed[0] + 8) == 12 &&
         word_at(replayed[1]) == 10);
   /* The stride of a binding the literal does not name changes nothing. */
   bound[1] = 64;
   before = uploads;
   CHECK(replay(cmd, &launch, count, replayed) && uploads == before);
   /* A bound stride of 0 bounds nothing. */
   bound[0] = 0;
   check_stride_state(cmd, &vs, &launch, count);
   CHECK(replay(cmd, &launch, count, replayed) && word_at(replayed[0]) == 0 &&
         word_at(replayed[1]) == 10);
   /* Vulkan's widest stride. */
   bound[0] = UINT16_MAX, bound[2] = UINT16_MAX;
   check_stride_state(cmd, &vs, &launch, count);
   CHECK(replay(cmd, &launch, count, replayed) && word_at(replayed[0]) == UINT16_MAX &&
         word_at(replayed[1]) == 1);

   /* Random strides and buffer states. */
   for (unsigned it = 0; it < 4000; ++it) {
      for (unsigned b = 0; b < 3; ++b) {
         const uint64_t r = next();
         switch (r & 7) {
         case 0: vb[b].addr = 0; break;
         case 1: vb[b].range = 0; break;
         case 2: vb[b].range = (r >> 8) & ((UINT64_C(1) << 36) - 1); break;
         default: vb[b].range = (r >> 8) & 0xfff; break;
         }
         if ((r & 7) != 0 && !vb[b].addr)
            vb[b].addr = 0x10000 * (b + 1);
         switch ((r >> 40) & 3) {
         case 0: bound[b] = 0; break;
         case 1: bound[b] = (r >> 44) & 0xffff; break;
         default: bound[b] = 4 * ((r >> 44) & 0x1ff); break;
         }
      }
      check_stride_state(cmd, &vs, &launch, count);
   }

   /* Only a vertex stage reads attribute strides. */
   struct hk_shader fs = {.info = {.isim_recipe = R_FS_STRIDE,
                                   .stage = MESA_SHADER_FRAGMENT}};
   vb[0] = (struct hk_addr_range){0x10000, 1000};
   vb[1] = (struct hk_addr_range){0x20000, 64};
   vb[2] = (struct hk_addr_range){0x30000, 120};
   CHECK(!collect(cmd, &fs, ranges, sources, &count));
   CHECK(!isim_range_address(cmd, &fs, HK_ISIM_RANGE_ATTRIBUTE_STRIDE, 0));
   /* A replay never fills the words of a load that is not one. */
   CHECK(isim_range_address(cmd, &vs, HK_ISIM_RANGE_ATTRIBUTE_STRIDE, 0));
   CHECK(!isim_range_address(cmd, &vs, HK_ISIM_RANGE_ATTRIBUTE_STRIDE, 1));
   CHECK(!isim_range_address(cmd, &vs, HK_ISIM_RANGE_ATTRIBUTE_STRIDE, 2));
   CHECK(!isim_range_address(cmd, &vs, HK_ISIM_RANGE_ATTRIBUTE_STRIDE, 12));
   free(cmd);
}

int
main(void)
{
   init_recipes();
   test_vertex_count();
   test_depth_range();
   test_tables();
   test_wide_tables();
   test_heap_stage();
   test_calls_stage();
   test_blend_constant();
   test_attribute_stride();
   printf("hk_isim_ranges: ok (%u uploads)\n", uploads);
   return 0;
}
