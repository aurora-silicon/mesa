/* Native Metal mesh stage interface (version 2 link blobs). Keep in sync
 * with isim tests/metal/native/mesh.py mesh_varyings(). */
#pragma once

#include "hk_shader.h"

/* Version 2 link blob (mesh.py mesh_varyings()): version, flags (2 W, 8 Z),
 * UVS words, CF registers, binding count, then bindings in CF order after W
 * and Z as (physical slot or 0xFF for the rasterizer-generated primitive
 * coefficient, mode * 4 + width - 1). With the PPP mesh primitive address
 * that coefficient is the primitive's record word offset in its storage page
 * (agx_nir_gen1_mesh.c load_primitive_record()). The primitive address word
 * is an ordinary flat user word at its Apple UVS offset. */
static bool
isim_mesh_link(struct hk_shader *s, bool fs, const uint8_t *blob, size_t size)
{
   if (!s || !blob || size < 5 || blob[0] != 2 || (blob[1] & ~10u))
      return false;
   const bool w = blob[1] & 2, z = blob[1] & 8;
   const unsigned words = blob[2], nr_cf = blob[3], count = blob[4];
   if (count > 33 || size != 5 + 2 * count || words > 128 ||
       count + w + z > AGX_MAX_CF_BINDINGS)
      return false;
   const uint8_t *bindings = blob + 5;
   uint64_t seen = 0;
   unsigned user = 0, slots = 0, primitive = 0;
   for (unsigned i = 0; i < count; ++i) {
      const unsigned slot = bindings[2 * i], spec = bindings[2 * i + 1];
      if (slot == 0xff) {
         if (spec != 4 || primitive++)
            return false;
         continue;
      }
      if (slot >= 32 || (seen & BITFIELD64_BIT(slot)) || spec >= 12 ||
          (spec < 4 && !w))
         return false;
      seen |= BITFIELD64_BIT(slot);
      user += (spec & 3) + 1;
      ++slots;
   }
   if (seen != BITFIELD64_MASK(slots) || words != 4 + user ||
       nr_cf != w + z + primitive + user)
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
      uint64_t flat = 0, linear = 0;
      for (unsigned i = 0; i < count; ++i) {
         const unsigned spec = bindings[2 * i + 1];
         const unsigned mode = spec >> 2, width = (spec & 3) + 1;
         if (bindings[2 * i] == 0xff) {
            cf->bindings[n++] = (struct agx_cf_binding){
               .slot = VARYING_SLOT_PRIMITIVE_ID, .cf_base = base, .count = 1,
            };
            base++;
            continue;
         }
         const unsigned slot = VARYING_SLOT_VAR0 + bindings[2 * i];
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
      for (unsigned i = 0; i < count; ++i) {
         if (bindings[2 * i] == 0xff)
            continue;
         const unsigned slot = VARYING_SLOT_VAR0 + bindings[2 * i];
         uvs->components[slot] = (bindings[2 * i + 1] & 3) + 1;
         uvs->written |= BITFIELD64_BIT(slot);
      }
      s->b.info.outputs = VARYING_BIT_POS | uvs->written;
      uvs->size = words;
      uvs->user_size = user;
      uvs->group_offs[UVS_VARYINGS] = 4;
      uvs->group_offs[UVS_PSIZ] = 4 + user;
      uvs->group_offs[UVS_LAYER_VIEWPORT] = words;
      uvs->group_offs[UVS_CLIP_DIST] = words;
      agx_pack(&uvs->osel, OUTPUT_SELECT, cfg) {
         cfg.point_size = false;
      }
      agx_pack(&uvs->vdm, VDM_STATE_VERTEX_OUTPUTS, cfg) {
         cfg.output_count_1 = cfg.output_count_2 = words;
      }
   }
   return true;
}
