/* SPDX-License-Identifier: MIT */

#include "compiler/nir/nir_builder.h"
#include <gtest/gtest.h>
extern "C" {
#include "agx_compile.h"
#include "agx_nir.h"
#include "agx_shader_profile.h"
}

namespace {

TEST(ShaderProfile, MatchModuleAndStage)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "abddc9898e331cfc.dxil");
   nir_shader *nir = b.shader;
   nir->info.internal = false;
   EXPECT_FALSE(agx_profile_ray(nir));

   static const uint8_t module[32] = {
      0xce, 0xaf, 0x0f, 0xf8, 0x85, 0x4a, 0x19, 0x72,
      0x18, 0xd7, 0x34, 0xdd, 0x47, 0x75, 0xef, 0x70,
      0xe0, 0x91, 0xac, 0xfe, 0x0c, 0xee, 0x06, 0xb8,
      0x46, 0x1a, 0xa4, 0xab, 0x49, 0x7c, 0x1c, 0x23,
   };
   memcpy(nir->info.source_blake3, module, sizeof(module));
   EXPECT_EQ(agx_shader_profile(nir)->kind, AGX_PROFILE_RAY3);
   nir->info.internal = true;
   EXPECT_FALSE(agx_profile_ray(nir));
   nir->info.internal = false;
   nir->info.stage = MESA_SHADER_FRAGMENT;
   EXPECT_FALSE(agx_profile_ray(nir));
   nir->info.stage = MESA_SHADER_COMPUTE;
   ((uint8_t *)nir->info.source_blake3)[31] ^= 1;
   EXPECT_FALSE(agx_profile_ray(nir));
   ralloc_free(nir);
}

TEST(ShaderProfile, SkinnedShadowRequiresExactVertexModule)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "shadow");
   nir_shader *nir = b.shader;
   nir->info.internal = false;
   static const uint8_t module[32] = {
      0x74, 0x31, 0x58, 0x1b, 0x17, 0x9c, 0xec, 0x61,
      0x23, 0x0c, 0x56, 0x54, 0x3f, 0x9f, 0x93, 0x55,
      0xbd, 0x58, 0x9e, 0xe3, 0xea, 0x89, 0x84, 0xfd,
      0x10, 0xb5, 0xa8, 0x8e, 0xc5, 0x65, 0x55, 0x57,
   };
   memcpy(nir->info.source_blake3, module, sizeof(module));
   const auto *profile = agx_shader_profile(nir);
   EXPECT_EQ(profile->kind, AGX_PROFILE_SHADOW);
   EXPECT_TRUE(profile->skin_shadow);
   EXPECT_TRUE(profile->keep_order);
   EXPECT_TRUE(profile->guard_descriptor);
   EXPECT_FALSE(profile->volume_shadow);

   nir->info.stage = MESA_SHADER_FRAGMENT;
   EXPECT_EQ(agx_shader_profile(nir)->kind, AGX_PROFILE_DEFAULT);
   nir->info.stage = MESA_SHADER_VERTEX;
   ((uint8_t *)nir->info.source_blake3)[31] ^= 1;
   EXPECT_EQ(agx_shader_profile(nir)->kind, AGX_PROFILE_DEFAULT);
   ralloc_free(nir);
}

TEST(ShaderProfile, FogRecordReverseOrder)
{
   for (bool vol : {false, true}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "fog fields");
      nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *idx = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_loop *loop = nir_push_loop(&b);
      const unsigned access = ACCESS_CAN_SPECULATE | ACCESS_CAN_REORDER |
                              ACCESS_NON_WRITEABLE | ACCESS_ROBUST_PER_ELEMENT;
      auto field = [&](unsigned n, unsigned off, unsigned flags) {
         return nir_load_agx(&b, n, 32, base, idx,
                             .access = (enum gl_access_qualifier)flags,
                             .base = (int)(AGX_NIR_MEMORY_INDEX_BYTES |
                                           (off << AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT)),
                             .format = PIPE_FORMAT_R32_UINT);
      };
      nir_def *x = field(1, 60, access);
      nir_def *y = field(3, 48, vol ? ACCESS_VOLATILE : access);
      nir_intrinsic_instr *hi =
         nir_store_global(&b, x, nir_imm_int64(&b, 0x1000), .align_mul = 4);
      nir_intrinsic_instr *lo =
         nir_store_global(&b, y, nir_imm_int64(&b, 0x2000), .align_mul = 4);
      nir_jump(&b, nir_jump_break);
      nir_pop_loop(&b, loop);
      EXPECT_EQ(agx_pair_fog_loads(b.shader), !vol);
      nir_validate_shader(b.shader, "fog record load order");
      if (!vol) {
         nir_scalar last = nir_scalar_resolved(hi->src[0].ssa, 0);
         EXPECT_EQ(last.comp, 3u);
         EXPECT_EQ(last.def->num_components, 4);
         for (unsigned i = 0; i < 3; ++i) {
            nir_scalar v = nir_scalar_resolved(lo->src[0].ssa, i);
            EXPECT_EQ(v.def, last.def);
            EXPECT_EQ(v.comp, i);
         }
      }
      EXPECT_FALSE(agx_pair_fog_loads(b.shader));
      ralloc_free(b.shader);
   }
}

} // namespace
