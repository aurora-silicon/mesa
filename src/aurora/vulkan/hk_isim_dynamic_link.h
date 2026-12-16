/* Native Metal stage interface. Keep in sync with linkage.py. */
#pragma once

#include "hk_shader.h"

/* Version 1: version, flags, UVS words, CF registers, user binding count.
 * Bindings follow in CF order as (physical slot, mode * 4 + width - 1).
 * W, Z and point coordinates are implicit prefixes. UVSW indices must already
 * have been relocated for agx_assign_uvs() by the same link operation.
 * Flag 16: the vertex stage writes the packed render target array index (low
 * half) and viewport index (high half) word after the point size, which is
 * where agx_nir_lower_uvs() places UVS_LAYER_VIEWPORT.
 */
static bool
isim_dynamic_link(struct hk_shader *s, bool fs, const uint8_t *blob, size_t size)
{
   if (!s || !blob || size < 5 || blob[0] != 1 || (blob[1] & ~31u))
      return false;

   const bool point = blob[1] & 1;
   const bool w = blob[1] & 2;
   const bool coord = blob[1] & 4;
   const bool z = blob[1] & 8;
   const bool layer = blob[1] & 16;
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
   if (words != 4 + point + layer + user || nr_cf != w + z + 2 * coord + user)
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
      uvs->group_offs[UVS_LAYER_VIEWPORT] = 4 + user + point;
      uvs->group_offs[UVS_CLIP_DIST] = words;
      agx_pack(&uvs->osel, OUTPUT_SELECT, cfg) {
         cfg.point_size = point;
         cfg.viewport_target = layer;
         cfg.render_target = layer;
      }
      agx_pack(&uvs->vdm, VDM_STATE_VERTEX_OUTPUTS, cfg) {
         cfg.output_count_1 = cfg.output_count_2 = words;
      }
   }
   return true;
}
