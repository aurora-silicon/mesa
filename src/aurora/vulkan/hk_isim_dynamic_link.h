/* Native Metal stage interface. Keep in sync with linkage.py. */
#pragma once

#include "hk_shader.h"
#include "hk_isim_mesh_link.h"

/* Version 1: version, flags, UVS words, CF registers, user binding count.
 * Bindings follow in CF order as (physical slot, mode * 4 + width - 1).
 * W, Z and point coordinates are implicit prefixes. UVSW indices must already
 * have been relocated for agx_assign_uvs() by the same link operation.
 */
static bool
isim_dynamic_link_v1(struct hk_shader *s, bool fs, const uint8_t *blob, size_t size)
{
   if (blob && size && blob[0] == 2)
      return isim_mesh_link(s, fs, blob, size);
   if (!s || !blob || size < 5 || blob[0] != 1 || (blob[1] & ~15u))
      return false;

   const bool point = blob[1] & 1;
   const bool w = blob[1] & 2;
   const bool coord = blob[1] & 4;
   const bool z = blob[1] & 8;
   const unsigned words = blob[2], nr_cf = blob[3], count = blob[4];
   if (count > 32 || size != 5 + 2 * count || (coord && (!w || !point || z)) ||
       words > 128 || count + w + z + coord > AGX_MAX_CF_BINDINGS)
      return false;

   /* Validate both sides first, even if loading only one stage. The physical
    * slots must form a permutation of [0, count). */
   const uint8_t *bindings = blob + 5;
   uint32_t seen = 0;
   unsigned user = 0;
   for (unsigned i = 0; i < count; ++i) {
      const unsigned slot = bindings[2 * i], spec = bindings[2 * i + 1];
      if (slot >= count || (seen & BITFIELD_BIT(slot)) ||
          spec >= 12 || (spec < 4 && !w))
         return false;

      seen |= BITFIELD_BIT(slot);
      user += (spec & 3) + 1;
   }
   if (words != 4 + point + user || nr_cf != w + z + 2 * coord + user)
      return false;

   if (fs) {
      struct agx_varyings_fs *cf = &s->b.info.varyings.fs;
      *cf = (struct agx_varyings_fs){0};
      unsigned n = 0, base = 0;
      if (w) {
         cf->bindings[n++] = (struct agx_cf_binding){
            .slot = VARYING_SLOT_POS, .offset = 3, .count = 1, .smooth = true,
         };
         base++;
      }
      if (z) {
         cf->reads_z = true;
         cf->bindings[n++] = (struct agx_cf_binding){
            .slot = VARYING_SLOT_POS, .cf_base = base, .offset = 2,
            .count = 1, .smooth = true,
         };
         base++;
      }
      if (coord) {
         cf->bindings[n++] = (struct agx_cf_binding){
            .slot = VARYING_SLOT_PNTC, .cf_base = base, .count = 2, .smooth = true,
         };
         base += 2;
      }
      uint64_t flat = 0, linear = 0;
      for (unsigned i = 0; i < count; ++i) {
         const unsigned slot = VARYING_SLOT_VAR0 + bindings[2 * i];
         const unsigned spec = bindings[2 * i + 1];
         const unsigned mode = spec >> 2, width = (spec & 3) + 1;
         cf->bindings[n++] = (struct agx_cf_binding){
            .slot = slot, .cf_base = base, .count = width,
            .smooth = mode != 1, .perspective = mode == 0,
         };
         if (mode == 1)
            flat |= BITFIELD64_BIT(slot);
         else if (mode == 2)
            linear |= BITFIELD64_BIT(slot);
         base += width;
      }
      cf->nr_cf = nr_cf;
      cf->nr_bindings = n;
      s->info.fs.interp.flat = flat;
      s->info.fs.interp.linear = linear;
   } else {
      struct agx_unlinked_uvs_layout *uvs = &s->info.uvs;
      *uvs = (struct agx_unlinked_uvs_layout){0};
      uvs->components[VARYING_SLOT_POS] = 4;
      uvs->components[VARYING_SLOT_PSIZ] = point;
      for (unsigned i = 0; i < count; ++i) {
         const unsigned slot = VARYING_SLOT_VAR0 + bindings[2 * i];
         uvs->components[slot] = (bindings[2 * i + 1] & 3) + 1;
         uvs->written |= BITFIELD64_BIT(slot);
      }
      s->b.info.outputs = VARYING_BIT_POS | uvs->written |
                          (point ? VARYING_BIT_PSIZ : 0);
      uvs->size = words;
      uvs->user_size = user;
      uvs->group_offs[UVS_VARYINGS] = 4;
      uvs->group_offs[UVS_PSIZ] = 4 + user;
      uvs->group_offs[UVS_LAYER_VIEWPORT] = words;
      uvs->group_offs[UVS_CLIP_DIST] = words;
      agx_pack(&uvs->osel, OUTPUT_SELECT, cfg) {
         cfg.point_size = point;
      }
      agx_pack(&uvs->vdm, VDM_STATE_VERTEX_OUTPUTS, cfg) {
         cfg.output_count_1 = cfg.output_count_2 = words;
      }
   }
   return true;
}

/* Version 2 header flags and the codes of the coefficient sources the
 * rasterizer generates. User varyings use their physical slot as the code. */
#define ISIM_LINK_POINT_SIZE 1u
#define ISIM_LINK_LAYER      2u
#define ISIM_LINK_VIEWPORT   4u
#define ISIM_LINK_W          0xf0u
#define ISIM_LINK_Z          0xf1u
#define ISIM_LINK_COORD      0xf2u
#define ISIM_LINK_PRIMITIVE  0xf3u
#define ISIM_LINK_16BIT      0x10u

/* Version 2: version, flags, UVS words, CF registers, user varying count,
 * clip distance count, binding count, then (code, spec) per binding in CF
 * order. spec is width - 1 | mode << 2 | 16-bit << 4 with mode 0
 * perspective, 1 flat, 2 linear. 1/W may only come first and Z only after
 * it; the point coordinate and primitive ID may follow anywhere.
 *
 * UVS words: position, 32-bit smooth/flat/linear, the 16-bit groups in the
 * same order packed in pairs and padded to words, point size, the
 * layer/viewport word, clip distances. 32-bit UVSW indices must already have
 * been relocated for agx_assign_uvs() by the same link operation; the
 * 16-bit ones are where agx_assign_uvs() expects them by construction.
 */
static bool
isim_dynamic_link_v2(struct hk_shader *s, bool fs, const uint8_t *blob, size_t size)
{
   if (!s || !blob || size < 7 || blob[0] != 2 ||
       (blob[1] & ~(ISIM_LINK_POINT_SIZE | ISIM_LINK_LAYER | ISIM_LINK_VIEWPORT)))
      return false;

   const bool point = blob[1] & ISIM_LINK_POINT_SIZE;
   const bool layer = blob[1] & ISIM_LINK_LAYER;
   const bool viewport = blob[1] & ISIM_LINK_VIEWPORT;
   const unsigned words = blob[2], nr_cf = blob[3], count = blob[4];
   const unsigned clip = blob[5], nr_bindings = blob[6];
   if (count > 32 || clip > 8 || words > 128 || nr_bindings > count + 4 ||
       nr_bindings > AGX_MAX_CF_BINDINGS || size != 7 + 2 * (size_t)nr_bindings)
      return false;

   /* Validate both sides first, even if loading only one stage. The physical
    * slots must form a permutation of [0, count). */
   const uint8_t *bindings = blob + 7;
   uint32_t seen = 0;
   unsigned specials = 0, cf_regs = 0;
   unsigned words_32 = 0, halves[3] = {0};
   for (unsigned i = 0; i < nr_bindings; ++i) {
      const unsigned code = bindings[2 * i], spec = bindings[2 * i + 1];
      if (code >= ISIM_LINK_W) {
         const unsigned bit = BITFIELD_BIT(code - ISIM_LINK_W);
         const bool ok =
            (code == ISIM_LINK_W && spec == 0 && i == 0) ||
            (code == ISIM_LINK_Z && spec == 0 &&
             i == !!(specials & BITFIELD_BIT(0))) ||
            (code == ISIM_LINK_COORD && spec == 1) ||
            (code == ISIM_LINK_PRIMITIVE && spec == 4);
         if (!ok || (specials & bit))
            return false;
         specials |= bit;
         cf_regs += (spec & 3) + 1;
         continue;
      }
      const unsigned mode = (spec >> 2) & 3, width = (spec & 3) + 1;
      if (code >= count || (seen & BITFIELD_BIT(code)) ||
          spec >= 32 || mode > 2 ||
          (mode == 0 && !(specials & BITFIELD_BIT(0))))
         return false;

      seen |= BITFIELD_BIT(code);
      cf_regs += width;
      if (spec & ISIM_LINK_16BIT)
         halves[mode] += width;
      else
         words_32 += width;
   }

   const unsigned user = words_32 + DIV_ROUND_UP(halves[0], 2) +
                         DIV_ROUND_UP(halves[1], 2) + DIV_ROUND_UP(halves[2], 2);
   const bool layer_word = layer || viewport;
   if (seen != BITFIELD_MASK(count) || nr_cf != cf_regs ||
       words != 4 + user + point + layer_word + clip)
      return false;

   if (fs) {
      struct agx_varyings_fs *cf = &s->b.info.varyings.fs;
      *cf = (struct agx_varyings_fs){0};
      uint64_t flat = 0, linear = 0;
      unsigned base = 0;
      for (unsigned i = 0; i < nr_bindings; ++i) {
         const unsigned code = bindings[2 * i], spec = bindings[2 * i + 1];
         const unsigned mode = (spec >> 2) & 3, width = (spec & 3) + 1;
         struct agx_cf_binding b = {.cf_base = base, .count = width};
         if (code == ISIM_LINK_W || code == ISIM_LINK_Z) {
            b.slot = VARYING_SLOT_POS;
            b.offset = code == ISIM_LINK_W ? 3 : 2;
            b.smooth = true;
            cf->reads_z |= code == ISIM_LINK_Z;
         } else if (code == ISIM_LINK_COORD) {
            b.slot = VARYING_SLOT_PNTC;
            b.smooth = true;
         } else if (code == ISIM_LINK_PRIMITIVE) {
            /* Flat, generated by the rasterizer: no vertex output names it. */
            b.slot = VARYING_SLOT_PRIMITIVE_ID;
         } else {
            b.slot = VARYING_SLOT_VAR0 + code;
            b.smooth = mode != 1;
            b.perspective = mode == 0;
            if (mode == 1)
               flat |= BITFIELD64_BIT(b.slot);
            else if (mode == 2)
               linear |= BITFIELD64_BIT(b.slot);
         }
         cf->bindings[i] = b;
         base += width;
      }
      cf->nr_cf = nr_cf;
      cf->nr_bindings = nr_bindings;
      s->info.fs.interp.flat = flat;
      s->info.fs.interp.linear = linear;
   } else {
      struct agx_unlinked_uvs_layout *uvs = &s->info.uvs;
      *uvs = (struct agx_unlinked_uvs_layout){0};
      uvs->components[VARYING_SLOT_POS] = 4;
      uvs->components[VARYING_SLOT_PSIZ] = point;
      for (unsigned i = 0; i < nr_bindings; ++i) {
         const unsigned code = bindings[2 * i], spec = bindings[2 * i + 1];
         if (code >= ISIM_LINK_W)
            continue;
         const unsigned slot = VARYING_SLOT_VAR0 + code;
         uvs->components[slot] = (spec & 3) + 1;
         uvs->written |= BITFIELD64_BIT(slot);
         if (spec & ISIM_LINK_16BIT)
            uvs->written_16 |= BITFIELD64_BIT(slot);
      }
      s->b.info.outputs = VARYING_BIT_POS | uvs->written |
                          (point ? VARYING_BIT_PSIZ : 0) |
                          (layer ? VARYING_BIT_LAYER : 0) |
                          (viewport ? VARYING_BIT_VIEWPORT : 0) |
                          (clip ? VARYING_BIT_CLIP_DIST0 : 0) |
                          (clip > 4 ? VARYING_BIT_CLIP_DIST1 : 0);
      s->info.clip_distance_array_size = clip;
      uvs->size = words;
      uvs->user_size = user;
      uvs->group_offs[UVS_VARYINGS] = 4;
      uvs->group_offs[UVS_PSIZ] = 4 + user;
      uvs->group_offs[UVS_LAYER_VIEWPORT] = 4 + user + point;
      uvs->group_offs[UVS_CLIP_DIST] = 4 + user + point + layer_word;
      /* Metal's vertex program writes the whole layer/viewport word, layer
       * in the low half and viewport in the high half, either one zero when
       * it is not an output. The hardware takes both or neither. */
      agx_pack(&uvs->osel, OUTPUT_SELECT, cfg) {
         cfg.point_size = point;
         cfg.viewport_target = cfg.render_target = layer_word;
      }
      uvs->osel.opaque[0] |= BITFIELD_MASK(clip);
      agx_pack(&uvs->vdm, VDM_STATE_VERTEX_OUTPUTS, cfg) {
         cfg.output_count_1 = cfg.output_count_2 = words;
      }
   }
   return true;
}

static bool
isim_dynamic_link(struct hk_shader *s, bool fs, const uint8_t *blob, size_t size)
{
   if (!blob || !size)
      return false;
   return blob[0] == 2 ? isim_dynamic_link_v2(s, fs, blob, size)
                       : isim_dynamic_link_v1(s, fs, blob, size);
}
