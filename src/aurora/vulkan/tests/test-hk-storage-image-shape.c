/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include "agx_compile.h"
#include "hk_descriptor_set_layout.h"
#include "hk_native_descriptor.h"
#include "hk_shader.h"
#include "nir_builder.h"

#include <stdio.h>
#include <stdlib.h>

#define CHECK(cond)                                                            \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr,                                                       \
                 "%s:%d: gen %u agx3d %u m11 %u dim %u array %u: %s\n",        \
                 __func__, __LINE__, generation, agx3d, maintenance11, dim,    \
                 array, #cond);                                                \
         abort();                                                              \
      }                                                                        \
   } while (0)

/* On Gen9 and Gen10 M5 a 2D storage view is described as a 2D array, so a load
 * that is declared 1D or 2D reads layer 0 of an array. Under maintenance11,
 * AGX2 and Gen10 AGX3D (G18G) do the same for 1D/2D loads, and all generations
 * lower 2DMS loads to 2DMS_ARRAY layer 0. Everything else keeps the shape and
 * coordinate it was declared with. */
static void
check(unsigned generation, bool agx3d, bool maintenance11,
      enum glsl_sampler_dim dim, bool array)
{
   const struct hk_storage_image_descriptor_layout native =
      hk_storage_image_descriptor_layout(generation);
   struct hk_descriptor_set_layout *layout =
      calloc(1, sizeof(*layout) + sizeof(layout->binding[0]));
   CHECK(layout && native.stride);
   layout->descriptor_generation = generation;
   layout->binding_count = 1;
   layout->binding[0] = (struct hk_descriptor_set_binding_layout){
      .type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
      .array_size = 1,
      .stride = native.stride,
   };
   struct vk_descriptor_set_layout *layouts[1] = {&layout->vk};

   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "storage image shape");
   nir_variable *var = nir_variable_create(
      b.shader, nir_var_image, glsl_image_type(dim, array, GLSL_TYPE_UINT),
      "img");
   nir_def *img = &nir_build_deref_var(&b, var)->def;
   nir_def *coord = nir_imm_ivec4(&b, 11, 12, 13, 14);
   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *value =
      nir_image_deref_load(&b, 4, 32, img, coord, zero, zero, .image_dim = dim,
                           .image_array = array, .dest_type = nir_type_uint32);
   nir_image_deref_store(&b, img, coord, zero, value, zero, .image_dim = dim,
                         .image_array = array, .src_type = nir_type_uint32);

   CHECK(hk_nir_lower_descriptors_ex(b.shader, &vk_robustness_disabled, 1,
                                     layouts, false, false, false, false, 0,
                                     false, false, false, false, false, agx3d,
                                     false, false, false, false,
                                     maintenance11));
   nir_validate_shader(b.shader, "after hk_nir_lower_descriptors_ex");

   const bool flat_2d = !array && (dim == GLSL_SAMPLER_DIM_1D ||
                                   dim == GLSL_SAMPLER_DIM_2D);
   const bool flat_ms = !array && dim == GLSL_SAMPLER_DIM_MS;
   const bool load_2d_gen =
      generation == 9 || (generation == 10 && !agx3d) || maintenance11;
   const unsigned layer = dim == GLSL_SAMPLER_DIM_1D ? 1 : 2;
   unsigned loads = 0, stores = 0;

   nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         const bool load = intr->intrinsic == nir_intrinsic_bindless_image_load;
         if (!load && intr->intrinsic != nir_intrinsic_bindless_image_store)
            continue;

         const bool as_array =
            load && ((flat_2d && load_2d_gen) || (flat_ms && maintenance11));
         CHECK(nir_intrinsic_image_dim(intr) == dim);
         CHECK(nir_intrinsic_image_array(intr) == (array || as_array));
         for (unsigned c = 0; c < 4; ++c) {
            nir_scalar s = nir_scalar_resolved(intr->src[1].ssa, c);
            CHECK(nir_scalar_is_const(s));
            CHECK(nir_scalar_as_uint(s) ==
                  (as_array && c == layer ? 0 : 11 + c));
         }
         loads += load;
         stores += !load;
      }
   }
   CHECK(loads == 1 && stores == 1);

   ralloc_free(b.shader);
   free(layout);
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();
   const struct {
      unsigned generation;
      bool agx3d;
   } profiles[] = {
      {8, false},
      {9, false},
      {10, false},
      {10, true},
   };
   for (unsigned p = 0; p < ARRAY_SIZE(profiles); ++p) {
      for (unsigned m11 = 0; m11 < 2; ++m11) {
         for (unsigned array = 0; array < 2; ++array) {
            check(profiles[p].generation, profiles[p].agx3d, m11 != 0,
                  GLSL_SAMPLER_DIM_1D, array);
            check(profiles[p].generation, profiles[p].agx3d, m11 != 0,
                  GLSL_SAMPLER_DIM_2D, array);
            check(profiles[p].generation, profiles[p].agx3d, m11 != 0,
                  GLSL_SAMPLER_DIM_CUBE, array);
            check(profiles[p].generation, profiles[p].agx3d, m11 != 0,
                  GLSL_SAMPLER_DIM_MS, array);
         }
         check(profiles[p].generation, profiles[p].agx3d, m11 != 0,
               GLSL_SAMPLER_DIM_3D, false);
      }
   }
   glsl_type_singleton_decref();
   return 0;
}
