/* Private ABI of the tables generated from the applegpu-nt pipeline. */
#pragma once
#include <stdbool.h>
#include <stdint.h>

/* isim_load.binding values other than buffer slots. A texture-index load
 * fills one 32-bit word per literal byte with the bound resource index of that
 * dense texture (0 when the Metal slot is empty), or with 0 for
 * ISIM_NULL_TEXTURE, so Apple's is_null_texture() compares equal exactly for
 * empty slots. */
#define ISIM_LOAD_TEXTURE_INDEX 254
#define ISIM_LOAD_LITERAL 255
#define ISIM_NULL_TEXTURE 255
/* Reserved load bindings, one block per ISR2 owner (see tests/metal/native/ISR2.md):
 * 253 blend constants; 248-252 vertex fetch; 244-247 depth, stencil and samples;
 * 240-243 argument buffers. Values below 240 other than buffer slots stay invalid. */
#define ISIM_LOAD_BLEND_CONSTANT 253
#define ISIM_LOAD_VERTEX_FIRST 248
#define ISIM_LOAD_SAMPLE_FIRST 244
/* Owner (d): a fragment pointer-table entry for the viewport depth-range table
 * Apple's depth-writing fragments read (Apple driver slot 35) to clamp the
 * written depth: u32 viewport count, then {f32 min, f32 max} per viewport
 * from byte 4. */
#define ISIM_LOAD_DEPTH_RANGE ISIM_LOAD_SAMPLE_FIRST
#define ISIM_LOAD_ARGUMENT_FIRST 240
/* Mesh stage only (hk_isim_mesh.h): 4 uniform halves take the address of the
 * draw's {x, y, z} threadgroup grid. The worker rewrote the program's
 * payload-address reads to these uniforms, so a mesh that reads
 * threadgroups_per_grid finds the grid without an object payload. */
#define ISIM_LOAD_MESH_GRID 239

/* Argument buffers (owner g, record ARGUMENTS). A heap-mode stage indexes the
 * texture heap (pointer slot 47) and the sampler heap (52) with resource
 * indices (hk_isim_heap.h). ISIM_LOAD_HEAP_INDEX fills one 32-bit word per
 * literal byte: the resource index of dense texture k (byte k), of dense
 * sampler k (byte ISIM_HEAP_SAMPLER + k), or 0 (byte 255). The words of
 * ISIM_LOAD_CONSTANT_DATA take the address of its `offset` inline bytes. */
#define ISIM_LOAD_HEAP_INDEX       240
#define ISIM_LOAD_CONSTANT_DATA    241
#define ISIM_HEAP_SAMPLER          0x40
#define ISIM_POINTER_TEXTURE_HEAP  47
#define ISIM_POINTER_SAMPLER_HEAP  52
/* Dynamic library calls (owner compute-dylib, accept tag RC): a stage that
 * calls Metal dynamic library functions reads Apple's call record through
 * this pointer-table entry. Its constant program loads the record's word at
 * byte 20 on every draw. The recipe zeroes the call context flag, so main
 * skips the call stack prologue, and the record is 64 zero bytes. Every
 * other word of the call context is 255 (zero). */
#define ISIM_POINTER_CALL_RECORD   254
#define ISIM_ARGUMENTS_TEXTURE_HEAP (1u << 0)
#define ISIM_ARGUMENTS_SAMPLER_HEAP (1u << 1)
#define ISIM_HEAP_TEXTURES 131072
/* The runtime's sampler indices: 1..3999 for sampler states and constexpr
 * samplers, 4000..7999 for states bound with LOD clamps of their own. */
#define ISIM_HEAP_SAMPLERS 8192
/* A heap-mode stage samples its constant sampler k through the sampler heap
 * with handle k, so placed samplers start here (hk_isim_heap.h). */
#define ISIM_HEAP_FIRST_SAMPLER 16

/* Each draw pushes the resource IDs of both stages' textures and samplers,
 * dense from push offset 0: 8 bytes each while there are at most
 * ISIM_WIDE_RESOURCES, else their 4-byte low words, up to ISIM_RESOURCE_WORDS. */
#define ISIM_WIDE_RESOURCES 16
#define ISIM_RESOURCE_WORDS 64
#define ISIM_STAGE_TEXTURES 32
#define ISIM_STAGE_SAMPLERS 16
#define ISIM_STAGE_CONSTANT_SAMPLERS 16

#define ISIM_MAX_RTS 8
/* Dense buffer slots of both stages, bound as Vulkan vertex bindings, and
 * entries of one stage's pointer table. Load and pointer codes below
 * ISIM_MAX_BUFFERS name dense buffers; 45, 49 and 53 stay above them. */
#define ISIM_MAX_BUFFERS 32
#define ISIM_MAX_POINTERS 32
/* Record BUFFERS (owner l): Metal binds 31 buffers per stage, so up to 62
 * dense buffers; those past the ISIM_MAX_BUFFERS vertex bindings are pushed.
 * The draw writes pushed buffer k's address less 2^31 (metal2vulkan's
 * address word) at push offset isim_pushed_buffer_offset(): after the
 * resource IDs, 8 bytes each from the next multiple of 8. Pointer code
 * ISIM_POINTER_PUSHED_BUFFER + k reaches it; no load reads one. */
#define ISIM_STAGE_BUFFERS 31
#define ISIM_MAX_PUSHED_BUFFERS (2 * ISIM_STAGE_BUFFERS - ISIM_MAX_BUFFERS)
#define ISIM_POINTER_PUSHED_BUFFER 128

/* ISR2 recipe flags (record PIXEL). */
#define ISIM_RECIPE_WRITES_DEPTH       (1u << 0)
#define ISIM_RECIPE_WRITES_STENCIL     (1u << 1)
#define ISIM_RECIPE_WRITES_SAMPLE_MASK (1u << 2)
#define ISIM_RECIPE_ALPHA_TO_COVERAGE  (1u << 3)
#define ISIM_RECIPE_ALPHA_TO_ONE       (1u << 4)
#define ISIM_RECIPE_PER_SAMPLE         (1u << 5)
#define ISIM_RECIPE_DISCARD            (1u << 6)
#define ISIM_RECIPE_BLEND_CONSTANT     (1u << 7)
/* Apple's fragment stores to device buffers (accept form FW). It tests
 * late, or with EARLY_TESTS (Apple's depth mode UNCHANGED) before the stores
 * (accept form FD, which also takes a depth or stencil attachment). */
#define ISIM_RECIPE_WRITES_MEMORY      (1u << 8)
#define ISIM_RECIPE_EARLY_TESTS        (1u << 9)
/* Owner (q): the fragment owns the gate and every pixel class. Apple's
 * __GPU_METADATA_2 root field 1 is absent (0): the loader releases nothing,
 * the fragment opens with one PIXWAIT for the gate and every class and its
 * final PIXREL releases them (RealityKit's fsRealityPbr, 0x3ff). Record
 * PIXEL's release is 0 and the driver's loader has no PIXREL. The fragment
 * writes colour: CORE decodes a fragment stage from its classes. */
#define ISIM_RECIPE_OWNS_PIXEL         (1u << 10)
/* Owner (d): depth, stencil and sample state of the fragment. Depth, stencil
 * and coverage updates are fragment work under pixel class 1. */
#define ISIM_RECIPE_ZS_FLAGS                                                    \
   (ISIM_RECIPE_WRITES_DEPTH | ISIM_RECIPE_WRITES_STENCIL |                    \
    ISIM_RECIPE_WRITES_SAMPLE_MASK | ISIM_RECIPE_ALPHA_TO_COVERAGE |           \
    ISIM_RECIPE_ALPHA_TO_ONE | ISIM_RECIPE_PER_SAMPLE | ISIM_RECIPE_DISCARD)
#define ISIM_RECIPE_CLASS1_UPDATES                                              \
   (ISIM_RECIPE_WRITES_DEPTH | ISIM_RECIPE_WRITES_STENCIL |                    \
    ISIM_RECIPE_WRITES_SAMPLE_MASK | ISIM_RECIPE_DISCARD)

enum isim_tess {
   ISIM_TESS_NONE = 0,
   ISIM_TESS_TRIANGLE = 1,
   ISIM_TESS_QUAD = 2,
};

/* Per-patch stage_in layouts a TESS record may list. */
#define ISIM_TESS_LAYOUTS 31

/* Owner (d): a recipe has a fragment when it writes colour or its loader
 * releases pixel classes. A depth, stencil or alpha-tested fragment without
 * colour has classes 0 and release 0x2fe (or 0x2ff when it does nothing). */
#define isim_recipe_fragment(r)                                                \
   ((r)->classes || (r)->release || ((r)->flags & ISIM_RECIPE_OWNS_PIXEL))

/* Uniform loads of one native stage: HK_AGX3_G17P_GRAPHICS_MAX_RANGES less
 * the pointer table and the packed vertex clamp (hk_cmd_buffer.c asserts it).
 * A driver that accepts UL takes this many, older ones twelve. Mirrored as
 * MAX_LOADS in tests/metal/native/dynamic.py. */
#define ISIM_MAX_LOADS 26

/* Bytes a literal load (binding 255) or ISIM_LOAD_CONSTANT_DATA carries
 * past the 128-byte literal (accept form LD): a literal up to the stage's 512
 * uniform halves, constant data up to ISIM_MAX_LOAD_DATA bytes. */
#define ISIM_MAX_LOAD_DATA (64 * 1024)

struct isim_load {
   uint16_t start, count;
   uint8_t binding;
   uint32_t offset;
   uint8_t literal[128];
   /* Past 128 bytes, the decoder's interned copy (isim_intern_load_data()),
    * else NULL and the bytes are the literal. */
   const uint8_t *data;
};

static inline const uint8_t *
isim_load_bytes(const struct isim_load *op)
{
   return op->data ? op->data : op->literal;
}

struct isim_stage {
   char digest[65];
   uint32_t size, entry, pre_size, scratch, pre_scratch;
   uint16_t gprs, staging, pre_gprs, pre_staging, uniforms;
   uint64_t live;
   /* Record PREAMBLE (owner compute-dylib): the constant program's input
    * halves 64..511; bit i of word w is half 64 * (w + 1) + i. */
   uint64_t live_high[7];
   uint8_t ptr_base, ptr_count, pointers[ISIM_MAX_POINTERS], load_count;
   struct isim_load loads[ISIM_MAX_LOADS];
   uint32_t textures, samplers;
   uint8_t first, constant_count;
   uint64_t constants[16];
   /* Record SAMPLING: dense sampler positions (bound samplers, then the
    * constants) that a depth comparison reads, and dense texture positions
    * Apple's code reads as 1D and as 1D arrays. 32 bits: the dense tables
    * hold ISIM_STAGE_TEXTURES and ISIM_STAGE_SAMPLERS + constants. */
   uint32_t compare, one_d, one_d_array;
};

/* Record FUNCTIONS (owner modern-ftab, tests/metal/native/ISR2.md): a
 * fragment's linked functions. Its pointer table replaces the stage's CORE
 * table; count is 0 when the record is absent. Offsets count from the start
 * of the stage image; after upload each patch writes the low (index < count)
 * or high half of the image address + offsets[index] into the immediate at
 * byte at, bit k at instruction bit bits[bitmap][k]. */
#define ISIM_MAX_FUNCTIONS 16
#define ISIM_MAX_FUNCTION_PATCHES 32
#define ISIM_MAX_FUNCTION_BITS 4
struct isim_function_patch {
   uint32_t at;
   uint8_t high, index, bitmap;
};

struct isim_functions {
   uint16_t ptr_base;
   uint8_t ptr_count, count, nbits, npatch;
   /* Constant program inputs from uniform half 64 on: bit i is half 64 + i. */
   uint64_t live_high;
   /* A dense buffer slot, or 255 for a word the fragment never reads. */
   uint8_t bindings[ISIM_MAX_POINTERS];
   uint32_t offsets[ISIM_MAX_FUNCTIONS];
   uint8_t bits[ISIM_MAX_FUNCTION_BITS][32];
   struct isim_function_patch patches[ISIM_MAX_FUNCTION_PATCHES];
};

struct isim_recipe {
   struct isim_stage stages[2];
   /* Colour slots 0 .. rt_count - 1. A nil slot has PIPE_FORMAT_NONE and mask
    * 0. Masks are physical channel bits: R=1, G=2, B=4, A=8. */
   unsigned formats[ISIM_MAX_RTS];
   /* buffers: dense buffers bound as vertex bindings; pushed_buffers: those
    * past them (record BUFFERS). */
   uint8_t masks[ISIM_MAX_RTS], rt_count, samples, buffers, classes, pushed_buffers;
   uint16_t release;
   bool packed;
   /* Apple's tile-buffer byte offset and per-sample size of each colour slot,
    * valid when tile_sizes[rt] is nonzero (record TARGETS). */
   uint16_t tile_offsets[ISIM_MAX_RTS];
   uint8_t tile_sizes[ISIM_MAX_RTS];
   /* (e) Record TILES: the fragment's colour tile accesses sit at
    * tile_offsets, Apple's layout, and the fast link moves them to the pass's
    * (isim_link_tiles). Otherwise the code is placed for the pass already. */
   bool apple_tiles;
   /* PIPE_FORMAT_NONE when absent (record DEPTH). */
   unsigned depth_format, stencil_format;
   uint32_t flags;
   /* Record TESS (tests/metal/native/dynamic.py): the vertex stage is a
    * post-tessellation vertex program, drawn only by isim_cmd_draw_patches
    * (hk_isim_tess.h). ISIM_TESS_NONE when absent. Then the [[stage_in]]
    * per-patch layouts it fetches from with the patch ID: dense buffer
    * binding and bytes per patch, which the patch draw checks the bound
    * buffers against. */
   uint8_t tess, tess_layouts;
   uint8_t tess_bindings[ISIM_TESS_LAYOUTS];
   uint32_t tess_patch_bytes[ISIM_TESS_LAYOUTS];
   /* Raw payloads of owner-defined records, NULL when absent. */
   uint8_t vertex[256], vertex_size;
   uint8_t arguments[256], arguments_size;
   struct isim_functions functions;
};

const struct isim_recipe *isim_recipe_for(unsigned id);

/* Tile memory (modern-tile): pixel classes of programmable blending and raster
 * order groups. Apple's fragment __GPU_METADATA_2 field 1 (recipe release)
 * lists the classes its loader releases; the fragment's own PIXRELs release
 * the rest. Borealis' loader (agx_ioto_program_core.c) releases whole colour
 * partitions (12 << 2c), bit 0 unless the program owns it and bit 1 except in
 * the Xgc form 0x2f0. A partition of which Apple's loader keeps any class (a
 * read-only [[color(n)]] keeps one, raster_order_group(n) keeps partition n)
 * stays wholly with the fragment: the loader then releases a subset of Apple's
 * mask and the worker (tests/metal/native relocate.pixel_protocol) proves the
 * fragment releases every other class exactly once. Returns the owned
 * partitions (agx3_colour_link.colour_classes), 0 for a mask this loader
 * cannot reproduce. */
static inline unsigned
isim_release_partitions(uint16_t release)
{
   if ((release & ~0x2ffu) || !(release & 0x200u) ||
       (!(release & 2u) && release != 0x2f0))
      return 0;
   unsigned partitions = 0;
   for (unsigned c = 0; c < 3; ++c) {
      const unsigned part = 12u << (2 * c);
      if ((release & part) != part)
         partitions |= 1u << c;
   }
   return partitions;
}

/* Load binding 248: the number of elements every bound PerVertex buffer the
 * vertex stage fetches from holds (record VERTEX), as one u32. */
#define ISIM_LOAD_VERTEX_COUNT ISIM_LOAD_VERTEX_FIRST
#define ISIM_VERTEX_LAYOUTS 31
/* Load binding 249 (accept form VA, tests/metal/native/vertex.py): Apple's
 * AttributeStride constant words of a vertex stage that fetches a layout of
 * MTLBufferLayoutStrideDynamic. One literal byte per 32-bit word: the dense
 * vertex binding whose bound stride fills the word (the Vulkan binding stride
 * the runtime binds as dynamic state, VERTEX_INPUT_BINDING_STRIDE), or 255
 * for zero (the stride's high word). */
#define ISIM_LOAD_ATTRIBUTE_STRIDE (ISIM_LOAD_VERTEX_FIRST + 1)
/* Record VERTEX's stride of such a layout: the element count divides by the
 * stride bound at the draw. */
#define ISIM_VERTEX_BIND_STRIDE 0xffffffffu

/* Record VERTEX (owner f, tests/metal/native/vertex.py). Apple's compiler
 * builds the whole stage_in fetch into the vertex function, so the driver
 * only binds buffer addresses. It bounds the unchecked fetch by inserting one
 * select right after the shader's vertex ID read: `guard` bytes past the main
 * entry, register half `reg`, scoreboard slot `slot`, compared against the
 * load-248 uniform at half `clamp`. */
struct isim_vertex {
   uint16_t guard, clamp;
   uint8_t reg, slot, count;
   uint8_t bindings[ISIM_VERTEX_LAYOUTS];
   uint32_t strides[ISIM_VERTEX_LAYOUTS];
};

/* u8 version 1, u16 guard, u8 reg, u8 slot, u16 clamp, u8 count, then per
 * PerVertex layout u8 dense buffer binding, u32 stride (ISIM_VERTEX_BIND_STRIDE:
 * the binding's bound stride). An absent record decodes as no layouts and no
 * bound. */
static inline bool
isim_decode_vertex(const struct isim_recipe *r, struct isim_vertex *v)
{
   const uint8_t *p = r->vertex;
   const unsigned n = r->vertex_size;
   *v = (struct isim_vertex){0};
   if (!n)
      return true;
   if (n < 8 || p[0] != 1 || p[7] > ISIM_VERTEX_LAYOUTS || n != 8u + 5u * p[7])
      return false;
   v->guard = p[1] | (p[2] << 8);
   v->reg = p[3];
   v->slot = p[4];
   v->clamp = p[5] | (p[6] << 8);
   v->count = p[7];
   for (unsigned i = 0; i < v->count; i++) {
      const uint8_t *e = p + 8 + 5 * i;
      v->bindings[i] = e[0];
      v->strides[i] = e[1] | (e[2] << 8) | (e[3] << 16) | ((uint32_t)e[4] << 24);
      if (v->bindings[i] >= r->buffers)
         return false;
   }
   if (!v->guard)
      return !v->reg && !v->slot && !v->clamp;
   return v->count && !(v->reg & 1) && v->slot >= 1 && v->slot <= 8 &&
          !(v->clamp & 1) && v->clamp + 2 <= r->stages[0].uniforms;
}

/* Colour partitions (pixel class pairs) a fragment writing these slots
 * touches: slot s < 3 uses partition s, every later slot partition 0, as
 * agx3_g17p_mrt_class_pair and Apple's fragments do. */
static inline unsigned
isim_colour_partitions(unsigned written)
{
   return (written & 7) | ((written & ~7u) ? 1 : 0);
}

/* Fast link of an Apple fragment for one render pass: moves its colour tile
 * accesses to the pass's layout (hk_isim_tiles.h). 0: link the shader as it
 * is; 1: link *part, a copy of its main with the pass's offsets, then free
 * part->binary; -1: the pass cannot hold an attachment the code reaches. */
struct hk_shader;
struct agx_fs_epilog_key;
struct agx_shader_part;
int isim_link_tiles(const struct hk_shader *s, const struct agx_fs_epilog_key *key,
                    struct agx_shader_part *part);
