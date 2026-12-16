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
       (s->samplers >> ISIM_STAGE_SAMPLERS) || first != s->first ||
       first + nt + ns > ISIM_RESOURCE_WORDS ||
       s->constant_count > ISIM_STAGE_CONSTANT_SAMPLERS || s->ptr_count > 16 ||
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
             !(!vertex && b == ISIM_LOAD_DEPTH_RANGE) && b != ISIM_POINTER_TEXTURE_HEAP &&
             b != ISIM_POINTER_SAMPLER_HEAP)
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
      } else if (op->binding == ISIM_LOAD_HEAP_INDEX) {
         /* One byte per 32-bit word: dense texture k, ISIM_HEAP_SAMPLER +
          * dense sampler k, or 255 for zero. */
         size_t n = op->count / 2;
         if (op->offset || (op->count & 1) || n > sizeof(op->literal) ||
             !(p = isim_take(reader, n)))
            return false;
         for (unsigned k = 0; k < n; k++) {
            if (p[k] != 255 && p[k] >= nt &&
                !(p[k] >= ISIM_HEAP_SAMPLER && p[k] - ISIM_HEAP_SAMPLER < ns))
               return false;
         }
         memcpy(op->literal, p, n);
      } else if (op->binding == ISIM_LOAD_CONSTANT_DATA) {
         /* A pointer to `offset` inline bytes of constant data. */
         if (op->count != 4 || !op->offset || op->offset > sizeof(op->literal) ||
             (op->offset & 3) || !(p = isim_take(reader, op->offset)))
            return false;
         memcpy(op->literal, p, op->offset);
      } else if (op->binding == 45 || op->binding == ISIM_LOAD_VERTEX_COUNT) {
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

/* Metal depth and stencil attachment formats (MTLPixelFormat). Owner (d). */
static unsigned
isim_pipe_depth_format(unsigned metal)
{
   switch (metal) {
   case 0: return PIPE_FORMAT_NONE;
   case 250: return PIPE_FORMAT_Z16_UNORM;            /* Depth16Unorm */
   case 252: return PIPE_FORMAT_Z32_FLOAT;            /* Depth32Float */
   case 253: return PIPE_FORMAT_S8_UINT;              /* Stencil8 */
   case 255: return PIPE_FORMAT_Z24_UNORM_S8_UINT;    /* Depth24Unorm_Stencil8 */
   case 260: return PIPE_FORMAT_Z32_FLOAT_S8X24_UINT; /* Depth32Float_Stencil8 */
   case 261: return PIPE_FORMAT_X32_S8X24_UINT;       /* X32_Stencil8 */
   case 262: return PIPE_FORMAT_X24S8_UINT;           /* X24_Stencil8 */
   default: return ~0u;
   }
}

static bool
isim_format_has_depth(unsigned format)
{
   return format == PIPE_FORMAT_Z16_UNORM || format == PIPE_FORMAT_Z32_FLOAT ||
          format == PIPE_FORMAT_Z24_UNORM_S8_UINT ||
          format == PIPE_FORMAT_Z32_FLOAT_S8X24_UINT;
}

static bool
isim_format_has_stencil(unsigned format)
{
   return format == PIPE_FORMAT_S8_UINT || format == PIPE_FORMAT_Z24_UNORM_S8_UINT ||
          format == PIPE_FORMAT_Z32_FLOAT_S8X24_UINT ||
          format == PIPE_FORMAT_X32_S8X24_UINT || format == PIPE_FORMAT_X24S8_UINT;
}

/* Metal pixel format numbers (MTLPixelFormat) used by ISR2 records. Owner (c)
 * extends this table; anything absent refuses the recipe. */
static unsigned
isim_pipe_format(unsigned metal)
{
   switch (metal) {
   case 0: return PIPE_FORMAT_NONE;
   case 10: return PIPE_FORMAT_R8_UNORM;
   case 25: return PIPE_FORMAT_R16_FLOAT;
   case 65: return PIPE_FORMAT_R16G16_FLOAT;
   case 80: return PIPE_FORMAT_B8G8R8A8_UNORM;
   case 81: return PIPE_FORMAT_B8G8R8A8_SRGB;
   case 90: return PIPE_FORMAT_R10G10B10A2_UNORM;
   case 115: return PIPE_FORMAT_R16G16B16A16_FLOAT;
   default: return ~0u;
   }
}

/* The ISR1 body after its magic: two legacy colour slots, the shared fields,
 * then the stages. ISR2 carries the same bytes as record CORE. */
static bool
isim_decode_core(struct isim_recipe *out, const uint8_t *body, size_t size)
{
   static const unsigned formats[] = {
      PIPE_FORMAT_NONE, PIPE_FORMAT_B8G8R8A8_UNORM, PIPE_FORMAT_R16G16B16A16_FLOAT,
      PIPE_FORMAT_R16G16_FLOAT, PIPE_FORMAT_R8_UNORM, PIPE_FORMAT_R10G10B10A2_UNORM,
      PIPE_FORMAT_R16_FLOAT,
   };
   if (size < 10 || body[7] > 1)
      return false;
   for (unsigned i = 0; i < 2; i++) {
      if (body[i] >= sizeof(formats) / sizeof(formats[0]))
         return false;
      out->formats[i] = formats[body[i]];
      out->masks[i] = body[2 + i];
   }
   out->rt_count = body[1] ? 2 : body[0] ? 1 : 0;
   out->samples = body[4];
   out->buffers = body[5];
   out->classes = body[6];
   out->packed = body[7];
   out->release = isim_u16(body + 8);
   out->depth_format = out->stencil_format = PIPE_FORMAT_NONE;
   if (out->buffers > 16)
      return false;

   struct isim_reader reader = {body + 10, size - 10};
   const struct isim_stage *vs = &out->stages[0];
   if (!isim_decode_stage(&reader, &out->stages[0], out->buffers, 0, true, out->packed))
      return false;
   unsigned first = __builtin_popcount(vs->textures) + __builtin_popcount(vs->samplers);
   return (!out->classes || isim_decode_stage(&reader, &out->stages[1], out->buffers, first,
                                               false, out->packed)) && !reader.left;
}

/* Record TARGETS: u8 count, then per slot u16 Metal format (0 for nil), u8
 * physical mask, u16 tile offset, u8 tile size. Replaces the CORE slots. */
static bool
isim_decode_targets(struct isim_recipe *out, const uint8_t *p, size_t n)
{
   if (n < 1 || !p[0] || p[0] > ISIM_MAX_RTS || n != 1 + 6u * p[0])
      return false;
   out->rt_count = p[0];
   memset(out->formats, 0, sizeof(out->formats));
   memset(out->masks, 0, sizeof(out->masks));
   for (unsigned i = 0; i < out->rt_count; i++) {
      const uint8_t *e = p + 1 + 6 * i;
      const unsigned format = isim_pipe_format(isim_u16(e));
      if (format == ~0u || e[2] > 15 || (format == PIPE_FORMAT_NONE && (e[2] || e[5])))
         return false;
      out->formats[i] = format;
      out->masks[i] = e[2];
      out->tile_offsets[i] = isim_u16(e + 3);
      out->tile_sizes[i] = e[5];
   }
   return true;
}

/* Record DEPTH: u16 Metal depth format, u16 Metal stencil format. */
static bool
isim_decode_depth(struct isim_recipe *out, const uint8_t *p, size_t n)
{
   if (n != 4)
      return false;
   out->depth_format = isim_pipe_depth_format(isim_u16(p));
   out->stencil_format = isim_pipe_depth_format(isim_u16(p + 2));
   return out->depth_format != ~0u && out->stencil_format != ~0u &&
          (out->depth_format == PIPE_FORMAT_NONE || isim_format_has_depth(out->depth_format)) &&
          (out->stencil_format == PIPE_FORMAT_NONE ||
           isim_format_has_stencil(out->stencil_format)) &&
          (out->depth_format != PIPE_FORMAT_NONE || out->stencil_format != PIPE_FORMAT_NONE);
}

/* Record PIXEL: u8 samples, u8 written colour slots, u16 release, u32 flags. */
static bool
isim_decode_pixel(struct isim_recipe *out, const uint8_t *p, size_t n)
{
   if (n != 8)
      return false;
   out->samples = p[0];
   out->classes = p[1];
   out->release = isim_u16(p + 2);
   memcpy(&out->flags, p + 4, 4);
   return true;
}

/* Owner (f): record VERTEX decodes, and the vertex stage has exactly one
 * load-248 element count, at the record's clamp half, when the record asks
 * for a bound and none otherwise. The legacy packed table carries no record. */
static bool
isim_validate_vertex(const struct isim_recipe *r)
{
   struct isim_vertex v;
   if (!isim_decode_vertex(r, &v) || (r->packed && r->vertex_size))
      return false;
   const struct isim_stage *vs = &r->stages[0];
   unsigned counts = 0;
   for (unsigned i = 0; i < vs->load_count; i++) {
      if (vs->loads[i].binding == ISIM_LOAD_VERTEX_COUNT) {
         if (vs->loads[i].start != v.clamp)
            return false;
         counts++;
      }
   }
   return counts == (v.guard ? 1 : 0) && v.guard < vs->size - vs->entry;
}

/* Record ARGUMENTS: u8 version 1, then the heaps (ISIM_ARGUMENTS_*) the
 * vertex and the fragment stage read. It is present exactly when a stage
 * reads a heap, and agrees with the stages' pointer slots. */
static bool
isim_validate_arguments(const struct isim_recipe *r)
{
   uint8_t heaps[2] = {0};
   for (unsigned s = 0; s < 2; s++) {
      for (unsigned i = 0; i < r->stages[s].ptr_count; i++) {
         const unsigned b = r->stages[s].pointers[i];
         heaps[s] |= b == ISIM_POINTER_TEXTURE_HEAP ? ISIM_ARGUMENTS_TEXTURE_HEAP :
                     b == ISIM_POINTER_SAMPLER_HEAP ? ISIM_ARGUMENTS_SAMPLER_HEAP : 0;
      }
   }
   if (!r->arguments_size)
      return !heaps[0] && !heaps[1];
   return r->arguments_size == 3 && r->arguments[0] == 1 &&
          r->arguments[1] == heaps[0] && r->arguments[2] == heaps[1] &&
          (heaps[0] || heaps[1]);
}

/* Rules every decoded recipe must satisfy. Owners relax their own clauses. */
static bool
isim_validate_recipe(const struct isim_recipe *r, bool legacy)
{
   unsigned written = 0;
   for (unsigned i = 0; i < r->rt_count; i++) {
      const unsigned mask = r->masks[i];
      if (mask)
         written |= 1u << i;
      if (legacy && ((r->formats[i] == PIPE_FORMAT_NONE && (!i || mask)) ||
                     (mask != 0 && mask != 1 && mask != 2 &&
                      !(mask == 3 && r->formats[i] == PIPE_FORMAT_R16G16_FLOAT) && mask != 15)))
         return false;
   }
   if (r->rt_count > 2 || r->classes != written ||
       !isim_validate_vertex(r) || !isim_validate_arguments(r))
      return false;
   /* (d) 1, 2, 4 or 8 samples (record PIXEL); depth and stencil formats were
    * checked by isim_decode_depth. Fragment flags need a fragment, and a
    * depth, stencil or coverage update owns pixel class 1, so the loader
    * must not release it. */
   if ((r->samples != 1 && r->samples != 2 && r->samples != 4 && r->samples != 8) ||
       (r->flags & ~ISIM_RECIPE_ZS_FLAGS) || (r->flags && !r->classes) ||
       ((r->flags & (ISIM_RECIPE_CLASS1_UPDATES | ISIM_RECIPE_ALPHA_TO_COVERAGE)) &&
        (r->release & 1)))
      return false;
   return (r->classes == 0 && r->release == 0) ||
          (r->classes == 1 && (r->release == 0x2f3 || r->release == 0x2f2 || r->release == 0x2f0)) ||
          (r->classes == 2 && r->release == 0x2cf) ||
          (r->classes == 3 && r->release == 0x2c3);
}

enum isim_record {
   ISIM_RECORD_CORE = 1,
   ISIM_RECORD_TARGETS = 0x10,
   ISIM_RECORD_DEPTH = 0x11,
   ISIM_RECORD_PIXEL = 0x12,
   ISIM_RECORD_VERTEX = 0x20,
   ISIM_RECORD_ARGUMENTS = 0x30,
};

/* ISR1: the CORE body after the magic. ISR2: u8 record count, then records of
 * u8 tag, u16 length and payload. CORE comes first; every other tag may
 * appear once and overrides the CORE fields it describes. Unknown tags
 * refuse the recipe, so an older driver never half-understands a response. */
static bool
isim_decode_recipe(struct isim_recipe *r, const uint8_t *blob, size_t size)
{
   if (!r || !blob || size < 5)
      return false;
   struct isim_recipe out = {0};
   if (!memcmp(blob, "ISR1", 4)) {
      if (!isim_decode_core(&out, blob + 4, size - 4) || !isim_validate_recipe(&out, true))
         return false;
      *r = out;
      return true;
   }
   if (memcmp(blob, "ISR2", 4))
      return false;
   const unsigned count = blob[4];
   size_t at = 5;
   uint64_t seen = 0;
   for (unsigned i = 0; i < count; i++) {
      if (size - at < 3)
         return false;
      const unsigned tag = blob[at], n = isim_u16(blob + at + 1);
      const uint8_t *p = blob + at + 3;
      at += 3;
      if (size - at < n || (tag == ISIM_RECORD_CORE) != !i || (seen & BITFIELD64_BIT(tag & 63)))
         return false;
      seen |= BITFIELD64_BIT(tag & 63);
      at += n;
      bool ok;
      switch (tag) {
      case ISIM_RECORD_CORE: ok = isim_decode_core(&out, p, n); break;
      case ISIM_RECORD_TARGETS: ok = isim_decode_targets(&out, p, n); break;
      case ISIM_RECORD_DEPTH: ok = isim_decode_depth(&out, p, n); break;
      case ISIM_RECORD_PIXEL: ok = isim_decode_pixel(&out, p, n); break;
      case ISIM_RECORD_VERTEX:
         ok = n && n <= sizeof(out.vertex);
         if (ok)
            memcpy(out.vertex, p, out.vertex_size = n);
         break;
      case ISIM_RECORD_ARGUMENTS:
         ok = n && n <= sizeof(out.arguments);
         if (ok)
            memcpy(out.arguments, p, out.arguments_size = n);
         break;
      default: ok = false;
      }
      if (!ok)
         return false;
   }
   const bool legacy = !(seen & BITFIELD64_BIT(ISIM_RECORD_TARGETS & 63));
   if (!count || at != size || !isim_validate_recipe(&out, legacy))
      return false;
   *r = out;
   return true;
}
