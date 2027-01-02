/*
 * SPDX-License-Identifier: MIT
 */

#include <array>
#include <cstring>
#include <gtest/gtest.h>
#include "agx_test.h"
extern "C" {
#include "agx_nir.h"
#include "agx_nir_texture.h"
#include "agx_pack.h"
#include "aurora/lib/agx_abi.h"
}

namespace {

constexpr unsigned gens[] = {9, 10, 10 | AGX_NIR_TEXTURE_GENERATION_G18G};
constexpr unsigned sentinel = 0xfff0;

static void
fold(nir_shader *s)
{
   bool progress;
   do {
      progress = nir_opt_copy_prop(s);
      progress |= nir_opt_constant_folding(s);
      progress |= nir_opt_dead_cf(s);
      progress |= nir_opt_dce(s);
   } while (progress);
}

static uint32_t
component(nir_def *def, unsigned c)
{
   nir_scalar v = nir_scalar_resolved(def, c);
   EXPECT_TRUE(nir_scalar_is_const(v)) << "component " << c;
   return nir_scalar_is_const(v) ? nir_scalar_as_uint(v) : 0;
}

/* Lower with runtime inputs, then substitute descriptor bytes and fold the
 * actual NIR. Inspect the hardware operands independently of the fake texel
 * used to exercise any remaining software result predicate.
 */
struct Fetch {
   unsigned gen;
   glsl_sampler_dim dim = GLSL_SAMPLER_DIM_2D;
   bool array = false, linear = false, sparse = false, null_view = false;
   bool hw = true, no_clamp = false, constant = false, alpha_one = true;
   int offset = 0, min_lod = 0, samples = 4;
   int x = 3, y = 2, z = 1;

   unsigned words = 0, selects_after = 0;
   uint32_t out_x = 0, out_y = 0, out_z = 0, out_index = 0, packed_offset = 0;
   std::array<uint32_t, 4> result = {};

   explicit Fetch(unsigned generation): gen(generation)
   {
   }

   template <typename T> void describe(T &d)
   {
      const bool ms = dim == GLSL_SAMPLER_DIM_MS;
      d.layout = linear ? AGX_LAYOUT_LINEAR : AGX_LAYOUT_TWIDDLED;
      d.address = null_view ? AGX_ZERO_PAGE_ADDRESS : 0x123450000ull;
      d.width = d.height = d.depth = d.depth_linear = 1;
      if (null_view) {
         d.channels = AGX_CHANNELS_R8;
         d.type = AGX_TEXTURE_TYPE_UNORM;
         d.swizzle_r = d.swizzle_g = d.swizzle_b = d.swizzle_a = AGX_CHANNEL_0;
         return;
      }
      d.dimension =
         array ? AGX_TEXTURE_DIMENSION_2D_ARRAY : AGX_TEXTURE_DIMENSION_2D;
      if (ms && samples > 1)
         d.dimension = array ? AGX_TEXTURE_DIMENSION_2D_ARRAY_MULTISAMPLED
                             : AGX_TEXTURE_DIMENSION_2D_MULTISAMPLED;
      else if (dim == GLSL_SAMPLER_DIM_3D)
         d.dimension = AGX_TEXTURE_DIMENSION_3D;
      d.samples = samples == 8   ? AGX_SAMPLE_COUNT_8
                  : samples == 4 ? AGX_SAMPLE_COUNT_4
                                 : AGX_SAMPLE_COUNT_2;
      d.channels = alpha_one ? AGX_CHANNELS_R32 : AGX_CHANNELS_R32G32B32A32;
      d.type = AGX_TEXTURE_TYPE_UINT;
      d.swizzle_a = alpha_one ? AGX_CHANNEL_1 : AGX_CHANNEL_A;
      d.width = 32;
      d.height = 16;
      d.depth = dim == GLSL_SAMPLER_DIM_3D ? 8 : (array && !linear ? 3 : 1);
      d.extended = linear;
      d.depth_linear = linear ? 2 : 1;
      if (!ms && !linear) {
         d.first_level = 1;
         d.last_level = 3;
      }
   }

   void run(int index)
   {
      SCOPED_TRACE(::testing::Message()
                   << "gen=" << gen << " dim=" << dim << " index=" << index
                   << " xyz=" << x << "," << y << "," << z);
      words = selects_after = 0;
      uint32_t desc[8] = {};
      if (gen == 9) {
         struct AGX_TEXTURE_GEN9 d = {};
         describe(d);
         d.has_levels = d.last_level != 0;
         AGX_TEXTURE_GEN9_pack(desc, &d);
      } else {
         struct AGX_TEXTURE_GEN10 d = {};
         describe(d);
         d.unk_mipmapped = d.last_level != 0;
         AGX_TEXTURE_GEN10_pack(desc, &d);
      }

      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "hardware txf bounds");
      const bool ms = dim == GLSL_SAMPLER_DIM_MS;
      const bool one_d = dim == GLSL_SAMPLER_DIM_1D;
      nir_def *inputs = nir_load_global(&b, 3, 32, nir_imm_int64(&b, 0x8000));
      nir_def *idx =
         constant ? nir_imm_int(&b, index) : nir_channel(&b, inputs, 0);
      nir_def *layer =
         constant ? nir_imm_int(&b, z) : nir_channel(&b, inputs, 1);
      nir_def *cx = nir_imm_int(&b, x);
      nir_def *cy = nir_imm_int(&b, y);
      nir_def *coord = one_d ? (array ? nir_vec2(&b, cx, layer) : cx)
                       : (array || dim == GLSL_SAMPLER_DIM_3D)
                          ? nir_vec3(&b, cx, cy, layer)
                          : nir_vec2(&b, cx, cy);

      nir_def *guard = nullptr;
      if (min_lod) {
         nir_def *minimum = nir_channel(&b, inputs, 2);
         guard = ms ? nir_ine_imm(&b, minimum, 0) : nir_ult(&b, idx, minimum);
      }
      nir_tex_instr *tex = nir_tex_instr_create(b.shader, offset ? 4 : 3);
      tex->op = ms ? nir_texop_txf_ms : nir_texop_txf;
      tex->sampler_dim = dim;
      tex->is_array = array;
      tex->is_sparse = sparse;
      tex->backend_flags = no_clamp ? AGX_TEXTURE_FLAG_NO_CLAMP : 0;
      tex->dest_type = nir_type_uint32;
      tex->coord_components = coord->num_components;
      tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
      tex->src[1] = nir_tex_src_for_ssa(
         nir_tex_src_texture_handle,
         nir_bindless_image_agx(&b, nir_imm_int(&b, 64), .desc_set = 0));
      tex->src[2] =
         nir_tex_src_for_ssa(ms ? nir_tex_src_ms_index : nir_tex_src_lod, idx);
      if (offset) {
         nir_def *delta = one_d ? nir_imm_int(&b, offset)
                          : dim == GLSL_SAMPLER_DIM_3D
                             ? nir_imm_ivec3(&b, offset, offset, offset)
                             : nir_imm_ivec2(&b, offset, offset);
         tex->src[3] = nir_tex_src_for_ssa(nir_tex_src_offset, delta);
      }
      nir_def_init(&tex->instr, &tex->def, 4 + sparse, 32);
      nir_builder_instr_insert(&b, &tex->instr);
      nir_def *value = &tex->def;
      if (guard)
         value = nir_bcsel(&b, guard, nir_imm_zero(&b, 4, 32), value);
      if (sparse)
         value = nir_vector_insert_imm(&b, nir_trim_vector(&b, value, 4),
                                       nir_channel(&b, value, 4), 3);
      nir_intrinsic_instr *store =
         nir_store_global(&b, value, nir_imm_int64(&b, 0x9000));
      nir_validate_shader(b.shader, "before txf bounds");
      ASSERT_TRUE(agx_nir_lower_texture_with_buffer_metadata(
         b.shader, gen | (hw ? AGX_NIR_TEXTURE_HW_TXF_BOUNDS : 0), true, 0,
         false));
      nir_validate_shader(b.shader, "after txf bounds");
      EXPECT_EQ(tex->is_sparse, sparse);

      b.cursor = nir_before_impl(b.impl);
      if (!constant || min_lod)
         nir_def_rewrite_uses(inputs, nir_imm_ivec3(&b, index, z, min_lod));
      bool seen = false;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr == &tex->instr)
               seen = true;
            if (seen && instr->type == nir_instr_type_alu &&
                nir_instr_as_alu(instr)->op == nir_op_bcsel)
               selects_after++;
            if (instr->type == nir_instr_type_intrinsic) {
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic ==
                   nir_intrinsic_load_from_texture_handle_agx)
                  nir_def_rewrite_uses(&intr->def, nir_imm_int64(&b, 0x1000));
            }
         }
      }
      ASSERT_TRUE(seen);
      fold(b.shader);

      nir_foreach_block(block, b.impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_load_global_constant)
               continue;
            ASSERT_TRUE(nir_src_is_const(intr->src[0]));
            uint64_t off = nir_src_as_uint(intr->src[0]) - 0x1000;
            const unsigned size = intr->def.bit_size / 8;
            ASSERT_GT(size, 0u);
            ASSERT_LE(size, sizeof(uint64_t));
            ASSERT_LT(off, sizeof(desc));
            ASSERT_LE(off + size * intr->def.num_components, sizeof(desc));
            nir_const_value data[NIR_MAX_VEC_COMPONENTS] = {};
            for (unsigned i = 0; i < intr->def.num_components;
                 i++, off += size) {
               uint64_t v = 0;
               memcpy(&v, reinterpret_cast<uint8_t *>(desc) + off, size);
               data[i] = nir_const_value_for_uint(v, intr->def.bit_size);
               for (unsigned j = 0; j < size; j++)
                  words |= 1u << ((off + j) / 4);
            }
            b.cursor = nir_before_instr(instr);
            nir_def_replace(&intr->def,
                            nir_build_imm(&b, intr->def.num_components,
                                          intr->def.bit_size, data));
         }
      }
      fold(b.shader);

      int ci = nir_tex_instr_src_index(tex, nir_tex_src_backend1);
      ASSERT_GE(ci, 0);
      nir_def *backend = tex->src[ci].src.ssa;
      out_x = component(backend, 0);
      if (!one_d)
         out_y = component(backend, 1);
      if (ms) {
         uint32_t packed = component(backend, 2);
         out_index = packed & 0xffff;
         out_z = packed >> 16;
      } else {
         int li = nir_tex_instr_src_index(tex, nir_tex_src_lod);
         ASSERT_GE(li, 0);
         EXPECT_EQ(nir_src_bit_size(tex->src[li].src), 32u);
         out_index = component(tex->src[li].src.ssa, 0);
         if (array || dim == GLSL_SAMPLER_DIM_3D)
            out_z = component(backend, one_d ? 1 : 2);
      }
      if (offset) {
         int oi = nir_tex_instr_src_index(tex, nir_tex_src_backend2);
         ASSERT_GE(oi, 0);
         packed_offset = component(tex->src[oi].src.ssa, 0);
      }

      nir_const_value texel[5] = {};
      if (!null_view) {
         texel[0].u32 = 42;
         texel[3].u32 = alpha_one ? 1 : 17;
         texel[4].u32 = 0x1234;
      }
      b.cursor = nir_before_instr(&tex->instr);
      nir_def_replace(&tex->def, nir_build_imm(&b, 4 + sparse, 32, texel));
      fold(b.shader);
      for (unsigned c = 0; c < 4; ++c)
         result[c] = component(store->src[0].ssa, c);
      ralloc_free(b.shader);
   }
};

TEST(TxfHwBounds, RestrictedMipRange)
{
   for (unsigned gen : gens) {
      Fetch f(gen);
      for (int lod : {0, 1, 2, 3, -1, 65536, -65536, INT32_MIN}) {
         f.run(lod);
         bool valid = lod >= 0 && lod < 3;
         EXPECT_EQ(f.out_x, valid ? 3u : sentinel);
         EXPECT_EQ(f.out_y, 2u);
         EXPECT_EQ(f.out_index, valid ? unsigned(lod) : 0u);
         EXPECT_EQ(f.words, 1u << 5); /* No address or alpha word. */
         EXPECT_EQ(f.selects_after, 0u);
      }
   }
}

TEST(TxfHwBounds, ConstantZeroNeedsNoDescriptor)
{
   for (unsigned gen : gens) {
      Fetch f(gen);
      f.constant = f.array = true;
      f.z = 0;
      f.run(0);
      EXPECT_EQ(f.words, 0u);
      EXPECT_EQ(f.out_x, 3u);
      EXPECT_EQ(f.selects_after, 0u);
   }
}

TEST(TxfHwBounds, Gen9ArrayLayer)
{
   for (auto dim : {GLSL_SAMPLER_DIM_1D, GLSL_SAMPLER_DIM_2D}) {
      Fetch f(9);
      f.array = true;
      f.dim = dim;
      for (int layer : {0, 2, 3, -1, 65536, -65536}) {
         f.z = layer;
         f.run(2);
         bool valid = layer >= 0 && layer < 3;
         EXPECT_EQ(f.out_x, valid ? 3u : sentinel);
         EXPECT_EQ(f.out_z, valid ? unsigned(layer) : 0u);
         EXPECT_EQ(f.out_index, valid ? 2u : 0u);
         EXPECT_EQ(f.words & (1u << 2), 0u);
         EXPECT_EQ(f.selects_after, 0u);
      }
      f.z = 1;
      f.run(3);
      EXPECT_EQ(f.out_x, sentinel);
      EXPECT_EQ(f.out_z, 0u);
   }
}

TEST(TxfHwBounds, Gen9LinearArrayUsesLinearDepth)
{
   Fetch f(9);
   f.linear = f.array = f.constant = true;
   for (int layer : {1, 2}) {
      f.z = layer;
      f.run(0);
      EXPECT_EQ(f.out_x, layer == 1 ? 3u : sentinel);
      EXPECT_EQ(f.out_z, layer == 1 ? 1u : 0u);
      EXPECT_EQ(f.words, (1u << 0) | (1u << 3) | (1u << 4));
      EXPECT_EQ(f.selects_after, 0u);
   }
}

TEST(TxfHwBounds, SpatialCoordinatesStayFullWidth)
{
   for (unsigned gen : gens) {
      Fetch f(gen);
      f.dim = GLSL_SAMPLER_DIM_3D;
      /* At relative level 1, the restricted view is 8 x 4 x 2. */
      for (int v : {-65536, -1, 0, 2, 4, 8, 65536, INT32_MAX}) {
         f.x = f.y = f.z = v;
         f.run(1);
         EXPECT_EQ(f.out_x, uint32_t(v));
         EXPECT_EQ(f.out_y, uint32_t(v));
         EXPECT_EQ(f.out_z, uint32_t(v));
         EXPECT_EQ(f.out_index, 1u);
         EXPECT_EQ(f.words, 1u << 5);
         EXPECT_EQ(f.selects_after, 0u);
      }
      f.run(-1);
      EXPECT_EQ(f.out_x, sentinel);
      EXPECT_EQ(f.out_index, 0u);
   }
}

TEST(TxfHwBounds, OffsetExtremes)
{
   for (unsigned gen : gens) {
      for (auto dim : {GLSL_SAMPLER_DIM_1D, GLSL_SAMPLER_DIM_2D,
                       GLSL_SAMPLER_DIM_3D}) {
         Fetch f(gen);
         f.dim = dim;
         f.constant = true;
         unsigned mask = dim == GLSL_SAMPLER_DIM_1D   ? 0xf
                         : dim == GLSL_SAMPLER_DIM_2D ? 0xff
                                                      : 0xfff;
         for (bool array : {false, true}) {
            if (array && dim == GLSL_SAMPLER_DIM_3D)
               continue;

            f.array = array;
            for (int offset : {-8, 7}) {
               f.offset = offset;
               f.run(65536);
               EXPECT_EQ(f.out_index, 0u);
               EXPECT_EQ(f.out_x, sentinel);
               EXPECT_EQ(f.packed_offset,
                         mask & (offset == -8 ? 0x888u : 0x777u));
               EXPECT_GE(int(f.out_x) + offset, 32768);
               EXPECT_LE(int(f.out_x) + offset, 65535);
            }
         }
      }
   }
}

TEST(TxfHwBounds, Gen9LayerWithOffset)
{
   Fetch f(9);
   f.array = true;
   for (bool linear : {false, true}) {
      f.linear = linear;
      for (int offset : {-8, 7}) {
         f.offset = offset;
         for (int layer : {linear ? 2 : 3, -1, 65536}) {
            f.z = layer;
            f.run(0);
            EXPECT_EQ(f.out_x, sentinel);
            EXPECT_EQ(f.out_z, 0u);
            EXPECT_EQ(f.out_index, 0u);
            EXPECT_EQ(f.packed_offset, offset == -8 ? 0x88u : 0x77u);
            EXPECT_EQ(f.selects_after, 0u);
         }
      }
   }
}

TEST(TxfHwBounds, Gen10SampleAndArrayPacking)
{
   for (unsigned gen : {10u, 10 | AGX_NIR_TEXTURE_GENERATION_G18G}) {
      Fetch f(gen);
      f.dim = GLSL_SAMPLER_DIM_MS;
      for (bool array : {false, true}) {
         f.array = array;
         f.z = 2;
         for (int samples : {1, 2, 4, 8}) {
            f.samples = samples;
            for (int idx : {samples - 1, samples, -1, 65536, -65536}) {
               f.run(idx);
               EXPECT_EQ(f.out_x, idx == samples - 1 ? 3u : sentinel);
               EXPECT_EQ(f.out_y, 2u);
               EXPECT_EQ(f.out_z, array ? 2u : 0u);
               EXPECT_EQ(f.out_index, idx == samples - 1 ? unsigned(idx) : 0u);
               EXPECT_EQ(f.words, 3u); /* Dimension and samples only. */
               EXPECT_EQ(f.selects_after, 0u);
            }
         }
      }
      f.z = 65536;
      f.run(1);
      EXPECT_EQ(f.out_z, 65535u);
      EXPECT_EQ(f.out_index, 1u);
   }
}

TEST(TxfHwBounds, Gen10LeavesLayerBoundsToHardware)
{
   for (unsigned gen : {10u, 10 | AGX_NIR_TEXTURE_GENERATION_G18G}) {
      Fetch f(gen);
      f.array = true;
      f.alpha_one = false;
      f.x = -1;
      f.y = 65536;
      for (int layer : {2, 3, -1, 65536}) {
         f.z = layer;
         f.run(1);
         EXPECT_EQ(f.out_x, UINT32_MAX);
         EXPECT_EQ(f.out_y, 65536u);
         EXPECT_EQ(f.out_z,
                   layer >= 0 && layer < 65536 ? unsigned(layer) : 65535u);
         EXPECT_EQ(f.words, 1u << 5);
         EXPECT_EQ(f.selects_after, 0u);
         f.run(3);
         EXPECT_EQ(f.out_x, sentinel);
         EXPECT_EQ(f.out_index, 0u);
         EXPECT_EQ(f.selects_after, 0u);
      }
   }
}

TEST(TxfHwBounds, Gen9MultisampleKeepsSoftwareResult)
{
   Fetch f(9);
   f.dim = GLSL_SAMPLER_DIM_MS;
   f.array = true;
   for (int bad = 0; bad < 5; ++bad) {
      f.x = bad == 1 ? -1 : 3;
      f.y = bad == 2 ? 16 : 2;
      f.z = bad == 3 ? 3 : 1;
      f.run(bad == 4 ? 4 : 1);
      EXPECT_EQ(f.out_x, uint32_t(f.x));
      EXPECT_EQ(f.out_index, bad ? 0u : 1u);
      EXPECT_EQ(f.out_z, bad ? 0u : 1u);
      EXPECT_EQ(f.selects_after, 1u);
      EXPECT_EQ(f.result[0], bad ? 0u : 42u);
      EXPECT_EQ(f.result[3], 1u);
   }
   f.alpha_one = false;
   f.run(-1);
   EXPECT_EQ(f.result[3], 0u);
}

TEST(TxfHwBounds, IntegerMinLodZerosMissingAlpha)
{
   for (unsigned gen : gens) {
      Fetch f(gen);
      f.min_lod = 2;
      f.run(1);
      EXPECT_EQ(f.selects_after, 1u);
      EXPECT_EQ(f.words, 1u << 5);
      EXPECT_EQ(f.result, (std::array<uint32_t, 4>{}));
      f.min_lod = 4;
      f.run(3);
      EXPECT_EQ(f.out_x, sentinel);
      EXPECT_EQ(f.out_index, 0u);
      EXPECT_EQ(f.result, (std::array<uint32_t, 4>{}));
      f.min_lod = 2;
      f.run(2);
      EXPECT_EQ(f.result[0], 42u);
      EXPECT_EQ(f.result[3], 1u);
      f.dim = GLSL_SAMPLER_DIM_MS;
      f.run(4);
      EXPECT_EQ(f.result, (std::array<uint32_t, 4>{}));
   }
}

TEST(TxfHwBounds, NativeNullDescriptor)
{
   for (unsigned gen : gens) {
      Fetch f(gen);
      f.null_view = true;
      f.x = f.y = 0;
      for (int lod : {0, 5}) {
         f.run(lod);
         EXPECT_EQ(f.out_x, lod ? sentinel : 0u);
         EXPECT_EQ(f.out_index, 0u);
         EXPECT_EQ(f.words, 1u << 5);
         EXPECT_EQ(f.selects_after, 0u);
         EXPECT_EQ(f.result, (std::array<uint32_t, 4>{}));
      }
      if (gen == 9) {
         f.array = true;
         f.z = 1;
         f.run(0);
         EXPECT_EQ(f.out_x, sentinel);
         EXPECT_EQ(f.out_z, 0u);
         EXPECT_EQ(f.result, (std::array<uint32_t, 4>{}));
      } else {
         f.dim = GLSL_SAMPLER_DIM_MS;
         f.run(1);
         EXPECT_EQ(f.out_x, sentinel);
         EXPECT_EQ(f.out_index, 0u);
         EXPECT_EQ(f.result, (std::array<uint32_t, 4>{}));
      }
   }
}

TEST(TxfHwBounds, SparsePreservesResidency)
{
   for (unsigned gen : gens) {
      Fetch f(gen);
      f.sparse = f.array = true;
      for (auto dim : {GLSL_SAMPLER_DIM_2D, GLSL_SAMPLER_DIM_MS}) {
         f.dim = dim;
         for (int idx : {1, 5}) {
            f.run(idx);
            EXPECT_EQ(f.out_x, 3u);
            EXPECT_EQ(f.selects_after, 1u);
            EXPECT_EQ(f.out_index, idx == 1 ? 1u : 0u);
            EXPECT_EQ(f.result[3], idx == 1 ? 0x1234u : 0u);
         }
      }
   }
}

TEST(TxfHwBounds, DisabledBoundsAndNoClamp)
{
   for (unsigned gen : gens) {
      Fetch f(gen);
      f.hw = false;
      f.run(3);
      EXPECT_EQ(f.out_x, 0u);
      EXPECT_EQ(f.selects_after, 1u);
      EXPECT_EQ(f.result[0], 0u);
      EXPECT_EQ(f.result[3], 1u);
      f.hw = f.no_clamp = true;
      f.run(3);
      EXPECT_EQ(f.out_x, 3u);
      EXPECT_EQ(f.out_index, 3u);
      EXPECT_EQ(f.words, 0u);
      EXPECT_EQ(f.selects_after, 0u);
   }
}

} // namespace
