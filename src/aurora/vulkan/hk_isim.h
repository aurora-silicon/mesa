/* Private ABI of the tables generated from the applegpu-nt pipeline. */
#pragma once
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
#define ISIM_LOAD_ARGUMENT_FIRST 240

#define ISIM_MAX_RTS 8

/* ISR2 recipe flags (record PIXEL). */
#define ISIM_RECIPE_WRITES_DEPTH       (1u << 0)
#define ISIM_RECIPE_WRITES_STENCIL     (1u << 1)
#define ISIM_RECIPE_WRITES_SAMPLE_MASK (1u << 2)
#define ISIM_RECIPE_ALPHA_TO_COVERAGE  (1u << 3)
#define ISIM_RECIPE_ALPHA_TO_ONE       (1u << 4)
#define ISIM_RECIPE_PER_SAMPLE         (1u << 5)
#define ISIM_RECIPE_DISCARD            (1u << 6)
#define ISIM_RECIPE_BLEND_CONSTANT     (1u << 7)

struct isim_load {
   uint16_t start, count;
   uint8_t binding;
   uint32_t offset;
   uint8_t literal[128];
};

struct isim_stage {
   char digest[65];
   uint32_t size, entry, pre_size, scratch, pre_scratch;
   uint16_t gprs, staging, pre_gprs, pre_staging, uniforms;
   uint64_t live;
   uint8_t ptr_base, ptr_count, pointers[16], load_count;
   struct isim_load loads[12];
   uint32_t textures, samplers;
   uint8_t first, constant_count;
   uint64_t constants[16];
};

struct isim_recipe {
   struct isim_stage stages[2];
   /* Colour slots 0 .. rt_count - 1. A nil slot has PIPE_FORMAT_NONE and mask
    * 0. Masks are physical channel bits: R=1, G=2, B=4, A=8. */
   unsigned formats[ISIM_MAX_RTS];
   uint8_t masks[ISIM_MAX_RTS], rt_count, samples, buffers, classes;
   uint16_t release;
   bool packed;
   /* Apple's tile-buffer byte offset and per-sample size of each colour slot,
    * valid when tile_sizes[rt] is nonzero (record TARGETS). */
   uint16_t tile_offsets[ISIM_MAX_RTS];
   uint8_t tile_sizes[ISIM_MAX_RTS];
   /* PIPE_FORMAT_NONE when absent (record DEPTH). */
   unsigned depth_format, stencil_format;
   uint32_t flags;
   /* Raw payloads of owner-defined records, NULL when absent. */
   uint8_t vertex[256], vertex_size;
   uint8_t arguments[256], arguments_size;
};

const struct isim_recipe *isim_recipe_for(unsigned id);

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
