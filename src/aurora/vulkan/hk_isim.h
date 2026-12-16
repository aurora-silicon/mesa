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

/* Graphics pointer-table sources besides Metal buffer slots: Apple's
 * pointer-table slots of the Metal texture and sampler heaps a bindless
 * vertex or fragment stage reads (hk_isim_heaps.h). */
#define ISIM_PTR_TEXTURE_HEAP 47
#define ISIM_PTR_SAMPLER_HEAP 52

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
