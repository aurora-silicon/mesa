/* SPDX-License-Identifier: MIT
 *
 * Private native recipe wire format. See tests/metal/native/dynamic.py.
 * Decode fields explicitly to keep the ABI independent of structure padding,
 * alignment and the driver's pipe_format numbering.
 */
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "hk_isim.h"
#include "util/format/u_formats.h"

struct isim_reader {
   const uint8_t *data;
   size_t left;
};

static const uint8_t *
isim_take(struct isim_reader *reader, size_t n)
{
   if (n > reader->left)
      return NULL;
   const uint8_t *p = reader->data;
   reader->data += n;
   reader->left -= n;
   return p;
}

static uint16_t
isim_u16(const uint8_t *p)
{
   return p[0] | ((uint16_t)p[1] << 8);
}

static uint32_t
isim_u32(const uint8_t *p)
{
   return isim_u16(p) | ((uint32_t)isim_u16(p + 2) << 16);
}

static uint64_t
isim_u64(const uint8_t *p)
{
   return isim_u32(p) | ((uint64_t)isim_u32(p + 4) << 32);
}

/* A DMA range is dword aligned and may not overwrite another input. */
static bool
isim_reserve_uniforms(bool used[512], unsigned limit, unsigned start, unsigned count)
{
   if (!count || ((start | count) & 1) || start + count > limit)
      return false;
   for (unsigned i = start; i < start + count; i++) {
      if (used[i])
         return false;
      used[i] = true;
   }
   return true;
}

static bool
isim_decode_stage(struct isim_reader *reader, struct isim_stage *s,
                  unsigned buffers, unsigned first, bool vertex, bool packed)
{
   /* <32s5I5HQII5B followed by pointer slots, sampler constants and loads. */
   const uint8_t *p = isim_take(reader, 83);
   if (!p)
      return false;

   static const char hex[] = "0123456789abcdef";
   for (unsigned i = 0; i < 32; i++) {
      s->digest[2 * i] = hex[p[i] >> 4];
      s->digest[2 * i + 1] = hex[p[i] & 15];
   }
   s->size = isim_u32(p + 32);
   s->entry = isim_u32(p + 36);
   s->pre_size = isim_u32(p + 40);
   s->scratch = isim_u32(p + 44);
   s->pre_scratch = isim_u32(p + 48);
   s->gprs = isim_u16(p + 52);
   s->staging = isim_u16(p + 54);
   s->pre_gprs = isim_u16(p + 56);
   s->pre_staging = isim_u16(p + 58);
   s->uniforms = isim_u16(p + 60);
   s->live = isim_u64(p + 62);
   s->textures = isim_u32(p + 70);
   s->samplers = isim_u32(p + 74);
   s->first = p[78];
   s->constant_count = p[79];
   s->ptr_base = p[80];
   s->ptr_count = p[81];
   s->load_count = p[82];

   const unsigned nt = __builtin_popcount(s->textures);
   const unsigned ns = __builtin_popcount(s->samplers);
   if (s->entry >= s->size || s->pre_size > s->entry ||
       ((s->size | s->entry | s->pre_size | s->uniforms) & 1) ||
       (!!s->entry != !!s->pre_size) || (s->live && !s->pre_size) ||
       !s->gprs || s->gprs > 256 || s->pre_gprs > 256 ||
       (s->pre_size && !s->pre_gprs) || s->scratch > 4096 ||
       s->pre_scratch > 4096 || s->uniforms > 512 ||
       (s->samplers >> 16) || first != s->first || first + nt + ns > 16 ||
       ns + s->constant_count > 16 || s->ptr_count > 16 ||
       s->load_count > 12 || (!s->ptr_count && s->ptr_base))
      return false;

   bool used[512] = {0};
   if (s->ptr_count) {
      p = isim_take(reader, s->ptr_count);
      if (!p || !isim_reserve_uniforms(used, s->uniforms, s->ptr_base, 4 * s->ptr_count))
         return false;
      for (unsigned i = 0; i < s->ptr_count; i++) {
         unsigned b = p[i];
         if (b >= buffers && b != 255 && !(vertex && b == 45) && !(b == 49 && nt) &&
             !(b == 53 && (ns || s->constant_count)) &&
             b != ISIM_PTR_TEXTURE_HEAP && b != ISIM_PTR_SAMPLER_HEAP)
            return false;
         s->pointers[i] = b;
      }
   }
   if (vertex && packed &&
       (s->ptr_count != 1 || s->pointers[0] || s->ptr_base || s->entry ||
        !isim_reserve_uniforms(used, s->uniforms, 4, 2)))
      return false;

   for (unsigned i = 0; i < s->constant_count; i++) {
      p = isim_take(reader, 8);
      if (!p)
         return false;
      s->constants[i] = isim_u64(p);
   }

   for (unsigned i = 0; i < s->load_count; i++) {
      p = isim_take(reader, 9);
      if (!p)
         return false;
      struct isim_load *op = &s->loads[i];
      op->start = isim_u16(p);
      op->count = isim_u16(p + 2);
      op->binding = p[4];
      op->offset = isim_u32(p + 5);
      if (!isim_reserve_uniforms(used, s->uniforms, op->start, op->count))
         return false;
      if (op->binding == 255) {
         size_t n = 2 * op->count;
         if (op->offset || n > sizeof(op->literal) || !(p = isim_take(reader, n)))
            return false;
         memcpy(op->literal, p, n);
      } else if (op->binding == ISIM_LOAD_TEXTURE_INDEX) {
         /* One byte per 32-bit word: a position in this stage's dense
          * texture table, or ISIM_NULL_TEXTURE for the sentinel. */
         size_t n = op->count / 2;
         if (op->offset || (op->count & 1) || n > sizeof(op->literal) ||
             !(p = isim_take(reader, n)))
            return false;
         for (unsigned k = 0; k < n; k++) {
            if (p[k] != ISIM_NULL_TEXTURE && p[k] >= nt)
               return false;
         }
         memcpy(op->literal, p, n);
      } else if (op->binding == 45) {
         if (!vertex || op->offset || op->count != 2)
            return false;
      } else if (op->binding >= buffers || (op->offset & 3)) {
         return false;
      }
   }
   for (unsigned i = 0; i < 64; i++) {
      if (((s->live >> i) & 1) && !used[i])
         return false;
   }
   return true;
}

static bool
isim_decode_recipe(struct isim_recipe *r, const uint8_t *blob, size_t size)
{
   static const unsigned formats[] = {
      PIPE_FORMAT_NONE, PIPE_FORMAT_B8G8R8A8_UNORM, PIPE_FORMAT_R16G16B16A16_FLOAT,
      PIPE_FORMAT_R16G16_FLOAT, PIPE_FORMAT_R8_UNORM, PIPE_FORMAT_R10G10B10A2_UNORM,
      PIPE_FORMAT_R16_FLOAT,
   };
   if (!r || !blob || size < 14 || memcmp(blob, "ISR1", 4))
      return false;

   struct isim_recipe out = {0};
   for (unsigned i = 0; i < 2; i++) {
      unsigned f = blob[4 + i], mask = blob[6 + i];
      if (f >= sizeof(formats) / sizeof(formats[0]) || (!f && (!i || mask)) ||
          (mask != 0 && mask != 1 && mask != 2 && !(mask == 3 && f == 3) && mask != 15))
         return false;
      out.formats[i] = formats[f];
      out.masks[i] = mask;
   }
   out.samples = blob[8];
   out.buffers = blob[9];
   out.classes = blob[10];
   out.release = isim_u16(blob + 12);
   if ((out.samples != 1 && out.samples != 4) || out.buffers > 16 ||
       blob[11] > 1 || out.classes != ((out.masks[0] ? 1 : 0) | (out.masks[1] ? 2 : 0)) ||
       !((out.classes == 0 && out.release == 0) ||
         (out.classes == 1 && (out.release == 0x2f3 || out.release == 0x2f2 || out.release == 0x2f0)) ||
         (out.classes == 2 && out.release == 0x2cf) ||
         (out.classes == 3 && out.release == 0x2c3)))
      return false;
   out.packed = blob[11];

   struct isim_reader reader = {blob + 14, size - 14};
   const struct isim_stage *vs = &out.stages[0];
   if (!isim_decode_stage(&reader, &out.stages[0], out.buffers, 0, true, out.packed))
      return false;
   unsigned first = __builtin_popcount(vs->textures) + __builtin_popcount(vs->samplers);
   if ((out.classes && !isim_decode_stage(&reader, &out.stages[1], out.buffers, first, false, out.packed)) ||
       reader.left)
      return false;

   *r = out;
   return true;
}
