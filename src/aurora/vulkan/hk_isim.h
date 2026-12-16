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
   unsigned formats[2];
   uint8_t masks[2], samples, buffers, classes;
   uint16_t release;
   bool packed;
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
