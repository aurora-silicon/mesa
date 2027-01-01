/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Verify Apple GPU NPOT small-mip texel-offset lowering across Gen0/Gen9/Gen10:
 * - compile-time skip for zero offsets and immutable non-repeat/mirror samplers
 * - guarded lowering for txl, tg4, tex, txb, txd (1D/2D/3D/2D_ARRAY, shadow,
 *   sparse, integer dest_type, dynamic offsets)
 * - uniform vs divergent derivative placement for implicit-LOD tex/txb
 * - branchless AGX_TEXTURE_FLAG_CLAMP_TO_0 lowering preserving
 *   hk_find_border_emulation() lazy border pruning
 * - full end-to-end compilation + post-RA metrics on G13G (M1) and G17G (M5)
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "aurora/compiler/agx_compile.h"
#include "aurora/compiler/agx_nir.h"
#include "aurora/compiler/agx_nir_texture.h"
#include "aurora/genxml/agx_pack.h"
#include "aurora/lib/agx_chip.h"
#include "aurora/lib/agx_device.h"
#include "aurora/vulkan/hk_agx3_vdm_decode.h"
#include "aurora/vulkan/hk_descriptor_set.h"
#include "aurora/vulkan/hk_descriptor_set_layout.h"
#include "aurora/vulkan/hk_device.h"
#include "aurora/vulkan/hk_instance.h"
#include "aurora/vulkan/hk_native_descriptor.h"
#include "aurora/vulkan/hk_nir_sampler_bias.h"
#include "aurora/vulkan/hk_physical_device.h"
#include "aurora/vulkan/hk_sampler.h"
#include "aurora/vulkan/hk_shader.h"
#include "compiler/glsl_types.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/blob.h"
#include "vk_pipeline.h"

#define CHECK(x)                                                               \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x);               \
         abort();                                                              \
      }                                                                        \
   } while (0)

struct fake_code_bo {
   struct agx_bo bo;
   struct agx_va va;
   uint8_t *data;
};

static struct fake_code_bo fake_code_storage[512];
static unsigned fake_code_next;

static void
free_fake_bos(void)
{
   for (unsigned i = 0; i < fake_code_next; ++i) {
      free(fake_code_storage[i].data);
      fake_code_storage[i].data = NULL;
   }
   fake_code_next = 0;
}

static struct agx_bo *
alloc_fake_bo(struct agx_device *dev, size_t size)
{
   CHECK(fake_code_next < ARRAY_SIZE(fake_code_storage));
   const size_t alloc_size = size ? ALIGN_POT(size, 4096) : 4096;
   struct fake_code_bo *slot = &fake_code_storage[fake_code_next++];
   memset(slot, 0, sizeof(*slot));
   slot->data = calloc(1, alloc_size);
   CHECK(slot->data);
   slot->va.addr =
      dev->shader_base + 0x100000 + (uint64_t)fake_code_next * 0x100000;
   slot->va.size_B = alloc_size;
   slot->bo.dev = dev;
   slot->bo.va = &slot->va;
   slot->bo.size = alloc_size;
   slot->bo._map = slot->data;
   p_atomic_set(&slot->bo.refcnt, 2);
   return &slot->bo;
}

struct agx_bo *__wrap_hk_code_alloc(struct hk_device *dev, size_t size,
                                    uint64_t *offset_out);
struct agx_bo *__wrap_agx_bo_create(struct agx_device *dev, unsigned size,
                                    unsigned align, enum agx_bo_flags flags,
                                    const char *label);
VkResult __wrap_hk_device_ensure_geometry_heap(struct hk_device *dev);

struct agx_bo *
__wrap_hk_code_alloc(struct hk_device *dev, size_t size, uint64_t *offset_out)
{
   *offset_out = 0;
   return alloc_fake_bo(&dev->dev, size);
}

struct agx_bo *
__wrap_agx_bo_create(struct agx_device *dev, unsigned size, unsigned align,
                     enum agx_bo_flags flags, const char *label)
{
   return alloc_fake_bo(dev, size);
}

VkResult
__wrap_hk_device_ensure_geometry_heap(struct hk_device *dev)
{
   return VK_SUCCESS;
}

struct test_immutable_sampler {
   struct hk_sampler sampler;
   struct hk_rc_sampler rc;
};

static void
init_immutable_sampler(struct test_immutable_sampler *s,
                       enum agx_wrap wrap_s, enum agx_wrap wrap_t,
                       enum agx_wrap wrap_r, bool pixel_coords)
{
   memset(s, 0, sizeof(*s));
   agx_pack(&s->rc.key, SAMPLER, cfg) {
      cfg.wrap_s = wrap_s;
      cfg.wrap_t = wrap_t;
      cfg.wrap_r = wrap_r;
      cfg.pixel_coordinates = pixel_coords;
      cfg.magnify = AGX_FILTER_LINEAR;
      cfg.minify = AGX_FILTER_LINEAR;
      cfg.mip_filter = AGX_MIP_FILTER_LINEAR;
      cfg.minimum_lod = 0.0f;
      cfg.maximum_lod = 14.0f;
   }
   s->sampler.planes[0].hw = &s->rc;
   s->sampler.plane_count = 1;
}

static struct hk_descriptor_set_layout *
make_layout(unsigned gen, unsigned array_size,
            struct hk_sampler **immutable_samplers)
{
   const struct hk_sampled_image_descriptor_layout native =
      hk_sampled_image_descriptor_layout(gen);
   CHECK(native.stride);

   struct hk_descriptor_set_layout *layout =
      calloc(1, sizeof(*layout) + sizeof(layout->binding[0]));
   CHECK(layout);
   layout->vk.base.type = VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT;
   layout->vk.ref_cnt = 1;
   layout->descriptor_generation = gen;
   layout->native_sampler_indices = (gen == 9 || gen == 10);
   layout->binding_count = 1;
   layout->binding[0] = (struct hk_descriptor_set_binding_layout){
      .type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      .array_size = array_size,
      .stride = native.stride,
      .offset = 0,
      .immutable_samplers = immutable_samplers,
   };
   return layout;
}

struct shader_stats {
   unsigned num_ifs;
   unsigned num_tex;
   unsigned num_tex_with_offset;
   unsigned num_tex_without_offset;
   unsigned num_txl;
   unsigned num_txd;
   unsigned num_txf;
   unsigned num_txs;
   unsigned num_ddx_top_level;
   unsigned num_ddx_in_if;
};

static void
count_cf_list(const struct exec_list *list, unsigned if_depth,
              struct shader_stats *st)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_if) {
         st->num_ifs++;
         nir_if *nif = nir_cf_node_as_if(node);
         count_cf_list(&nif->then_list, if_depth + 1, st);
         count_cf_list(&nif->else_list, if_depth + 1, st);
      } else if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         count_cf_list(&loop->body, if_depth + 1, st);
      } else if (node->type == nir_cf_node_block) {
         nir_block *block = nir_cf_node_as_block(node);
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_tex) {
               nir_tex_instr *tex = nir_instr_as_tex(instr);
               st->num_tex++;
               if (tex->op == nir_texop_txl)
                  st->num_txl++;
               else if (tex->op == nir_texop_txd)
                  st->num_txd++;
               else if (tex->op == nir_texop_txf)
                  st->num_txf++;
               else if (tex->op == nir_texop_txs)
                  st->num_txs++;
               if (nir_tex_instr_src_index(tex, nir_tex_src_offset) >= 0)
                  st->num_tex_with_offset++;
               else
                  st->num_tex_without_offset++;
            } else if (instr->type == nir_instr_type_intrinsic) {
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic == nir_intrinsic_ddx ||
                   intr->intrinsic == nir_intrinsic_ddy) {
                  if (if_depth == 0)
                     st->num_ddx_top_level++;
                  else
                     st->num_ddx_in_if++;
               }
            }
         }
      }
   }
}

static struct shader_stats
gather_stats(nir_shader *nir)
{
   struct shader_stats st = {0};
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   count_cf_list(&impl->body, 0, &st);
   return st;
}

static nir_shader *
build_tex_offset_shader(mesa_shader_stage stage, nir_texop op,
                        enum glsl_sampler_dim dim, bool is_array,
                        bool is_shadow, bool is_sparse, nir_alu_type dest_type,
                        bool dynamic_offset, const int off_vals[3],
                        bool dynamic_desc_idx, bool non_uniform_desc)
{
   nir_builder b =
      nir_builder_init_simple_shader(stage, &agx_nir_options, "npot_offset");

   enum glsl_base_type base =
      dest_type == nir_type_int32  ? GLSL_TYPE_INT
      : dest_type == nir_type_uint32 ? GLSL_TYPE_UINT
                                     : GLSL_TYPE_FLOAT;
   const struct glsl_type *stype =
      glsl_sampler_type(dim, is_shadow, is_array, base);
   if (dynamic_desc_idx)
      stype = glsl_array_type(stype, 4, 0);

   nir_variable *var =
      nir_variable_create(b.shader, nir_var_uniform, stype, "tex");
   var->data.descriptor_set = 0;
   var->data.binding = 0;

   nir_deref_instr *deref = nir_build_deref_var(&b, var);
   if (dynamic_desc_idx) {
      nir_def *idx;
      if (non_uniform_desc) {
         nir_variable *vin = nir_variable_create(
            b.shader, nir_var_shader_in, glsl_uint_type(), "idx");
         vin->data.location = VARYING_SLOT_VAR1;
         vin->data.interpolation = INTERP_MODE_FLAT;
         idx = nir_load_var(&b, vin);
      } else {
         idx = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0));
      }
      deref = nir_build_deref_array(&b, deref, idx);
   }

   const unsigned naxes =
      dim == GLSL_SAMPLER_DIM_1D ? 1 : (dim == GLSL_SAMPLER_DIM_3D ? 3 : 2);
   const unsigned coord_comps = naxes + (is_array ? 1 : 0);

   nir_def *coord;
   if (stage == MESA_SHADER_FRAGMENT) {
      nir_variable *vin = nir_variable_create(
         b.shader, nir_var_shader_in, glsl_vec_type(coord_comps), "uv");
      vin->data.location = VARYING_SLOT_VAR0;
      coord = nir_load_var(&b, vin);
   } else {
      nir_def *gid = nir_u2f32(&b, nir_load_global_invocation_id(&b, 32));
      nir_def *c[4] = {
         nir_fmul_imm(&b, nir_channel(&b, gid, 0), 0.125f),
         nir_fmul_imm(&b, nir_channel(&b, gid, 1), 0.125f),
         nir_fmul_imm(&b, nir_channel(&b, gid, 2), 0.125f),
         nir_imm_float(&b, 0.0f),
      };
      coord = nir_vec(&b, c, coord_comps);
   }

   nir_def *off;
   if (dynamic_offset) {
      nir_def *pc = nir_load_push_constant(&b, naxes, 32, nir_imm_int(&b, 16));
      off = pc;
   } else {
      nir_def *oc[3];
      for (unsigned a = 0; a < naxes; ++a)
         oc[a] = nir_imm_int(&b, off_vals[a]);
      off = nir_vec(&b, oc, naxes);
   }

   unsigned nsrcs = 4; /* texture, sampler, coord, offset */
   if (op == nir_texop_txl || op == nir_texop_txb)
      nsrcs++;
   else if (op == nir_texop_txd)
      nsrcs += 2;
   if (is_shadow)
      nsrcs++;

   nir_tex_instr *tex = nir_tex_instr_create(b.shader, nsrcs);
   tex->op = op;
   tex->sampler_dim = dim;
   tex->is_array = is_array;
   tex->is_shadow = is_shadow;
   tex->is_new_style_shadow = is_shadow && op != nir_texop_tg4;
   tex->is_sparse = is_sparse;
   tex->texture_non_uniform = non_uniform_desc;
   tex->sampler_non_uniform = non_uniform_desc;
   tex->coord_components = coord_comps;
   tex->dest_type = dest_type;

   unsigned s = 0;
   tex->src[s++] = nir_tex_src_for_ssa(nir_tex_src_texture_deref, &deref->def);
   tex->src[s++] = nir_tex_src_for_ssa(nir_tex_src_sampler_deref, &deref->def);
   tex->src[s++] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
   tex->src[s++] = nir_tex_src_for_ssa(nir_tex_src_offset, off);
   if (op == nir_texop_txl)
      tex->src[s++] =
         nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float(&b, 1.5f));
   else if (op == nir_texop_txb)
      tex->src[s++] =
         nir_tex_src_for_ssa(nir_tex_src_bias, nir_imm_float(&b, 0.5f));
   else if (op == nir_texop_txd) {
      nir_def *g[3] = {
         nir_imm_float(&b, 0.125f),
         nir_imm_float(&b, 0.125f),
         nir_imm_float(&b, 0.125f),
      };
      tex->src[s++] = nir_tex_src_for_ssa(nir_tex_src_ddx, nir_vec(&b, g, naxes));
      tex->src[s++] = nir_tex_src_for_ssa(nir_tex_src_ddy, nir_vec(&b, g, naxes));
   }
   if (is_shadow)
      tex->src[s++] =
         nir_tex_src_for_ssa(nir_tex_src_comparator, nir_imm_float(&b, 0.5f));
   CHECK(s == nsrcs);

   const unsigned base_comps = (is_shadow && op != nir_texop_tg4) ? 1 : 4;
   const unsigned total_comps = base_comps + (is_sparse ? 1 : 0);
   nir_def_init(&tex->instr, &tex->def, total_comps, 32);
   nir_builder_instr_insert(&b, &tex->instr);

   nir_def *val = nir_channel(&b, &tex->def, 0);
   if (is_sparse)
      val = nir_ior(&b, val, nir_channel(&b, &tex->def, base_comps));
   if (stage == MESA_SHADER_FRAGMENT) {
      nir_variable *out = nir_variable_create(
         b.shader, nir_var_shader_out, glsl_vec4_type(), "color");
      out->data.location = FRAG_RESULT_DATA0;
      nir_store_var(&b, out, nir_replicate(&b, val, 4), 0xf);
   } else {
      nir_store_global(&b, val, nir_imm_int64(&b, 0x10000), .align_mul = 4);
   }
   return b.shader;
}

static void
run_lower_desc(nir_shader *nir, struct hk_descriptor_set_layout *layout,
               bool sampler_has_lod_bias, bool gen5_shadow_gather_border)
{
   struct vk_descriptor_set_layout *layouts[1] = {&layout->vk};
   hk_nir_lower_descriptors_ex(
      nir, &vk_robustness_disabled, 1, layouts, false, false, false, false, 0,
      false, sampler_has_lod_bias, false, false, false, false,
      gen5_shadow_gather_border, layout->descriptor_generation == 10,
      layout->descriptor_generation == 10, false);
   nir_validate_shader(nir, "after hk_nir_lower_descriptors_ex");
}

static nir_shader *build_ntap_fragment(unsigned n_taps, nir_texop op);

static void
test_nir_lowering_matrix(void)
{
   const unsigned gens[3] = {
      agx_chip_descriptor_generation(AGX_CHIP_G13G),
      agx_chip_descriptor_generation(AGX_CHIP_G16G),
      agx_chip_descriptor_generation(AGX_CHIP_G17G),
   };
   const int off_pos[3] = {1, -1, 1};
   const int off_zero[3] = {0, 0, 0};
   const int off_x_only[3] = {1, 0, 0};
   const int off_y_only[3] = {0, 1, 0};

   for (unsigned g = 0; g < 3; ++g) {
      const unsigned gen = gens[g];
      const bool has_lod_bias = (gen == 10);
      struct hk_descriptor_set_layout *dyn_layout = make_layout(gen, 1, NULL);

      /* 1. Zero offset is skipped completely. */
      {
         nir_shader *nir = build_tex_offset_shader(
            MESA_SHADER_COMPUTE, nir_texop_txl, GLSL_SAMPLER_DIM_2D, false,
            false, false, nir_type_float32, false, off_zero, false, false);
         run_lower_desc(nir, dyn_layout, has_lod_bias, gen == 10);
         struct shader_stats st = gather_stats(nir);
         CHECK(st.num_ifs == 0);
         CHECK(st.num_tex == 1);
         CHECK(st.num_tex_with_offset == 1);
         ralloc_free(nir);
      }

      /* 2. Dynamic sampler txl lowers behind dont_flatten guard with shared
       *    fast loop-free txl path + cold guarded txf fallback, and prunes
       *    cleanly for BASIC and NONE modes. */
      {
         nir_shader *nir = build_tex_offset_shader(
            MESA_SHADER_COMPUTE, nir_texop_txl, GLSL_SAMPLER_DIM_2D, false,
            false, false, nir_type_float32, false, off_pos, false, false);
         run_lower_desc(nir, dyn_layout, has_lod_bias, gen == 10);
         CHECK(hk_nir_npot_offset_candidate_mask(nir) == HK_NPOT_OFFSET_MASK);
         struct shader_stats st = gather_stats(nir);
         CHECK(st.num_ifs == 7); /* needs_fix, any_bug, hw_clamps_any, need_L1, hw_clamps_L + 2 loop breaks */
         CHECK(st.num_tex_with_offset == 2); /* fast-path + unbugged else */
         CHECK(st.num_txl == 5); /* fast-path + unbugged + fast(L0,L1) + ploop txl */
         CHECK(st.num_txf == 1); /* single looped guarded txf fallback */

         nir_shader *nir_basic = nir_shader_clone(NULL, nir);
         CHECK(hk_nir_prune_npot_offset(nir_basic, HK_NPOT_OFFSET_BASIC));
         nir_validate_shader(nir_basic, "after prune BASIC");
         struct shader_stats st_b = gather_stats(nir_basic);
         CHECK(st_b.num_txf == 0);
         CHECK(st_b.num_ifs == 3); /* needs_fix, any_bug, need_L1 (0 loops) */
         CHECK(st_b.num_txl == 4);
         ralloc_free(nir_basic);

         CHECK(hk_nir_prune_npot_offset(nir, 0));
         nir_validate_shader(nir, "after prune NONE");
         struct shader_stats st_0 = gather_stats(nir);
         CHECK(st_0.num_ifs == 0);
         CHECK(st_0.num_txf == 0);
         CHECK(st_0.num_txl == 1);
         CHECK(st_0.num_tex_with_offset == 1);
         ralloc_free(nir);
      }

      /* 3. Dynamic sampler tg4 lowers to a single guard + shifted tg4 and
       *    only marks HK_NPOT_OFFSET_BASIC (never FRAC_LOD). */
      {
         nir_shader *nir = build_tex_offset_shader(
            MESA_SHADER_COMPUTE, nir_texop_tg4, GLSL_SAMPLER_DIM_2D, false,
            false, false, nir_type_float32, false, off_pos, false, false);
         run_lower_desc(nir, dyn_layout, has_lod_bias, gen == 10);
         CHECK(hk_nir_npot_offset_candidate_mask(nir) == HK_NPOT_OFFSET_BASIC);
         struct shader_stats st = gather_stats(nir);
         CHECK(st.num_ifs == 1);
         CHECK(st.num_tex_with_offset == 1);
         CHECK(st.num_tex_without_offset == 1);
         CHECK(hk_nir_prune_npot_offset(nir, 0));
         struct shader_stats st_0 = gather_stats(nir);
         CHECK(st_0.num_ifs == 0);
         CHECK(st_0.num_tex_with_offset == 1);
         ralloc_free(nir);
      }

      /* 4. Integer dest_type skips need_L1 2-tap branch. */
      {
         nir_shader *nir = build_tex_offset_shader(
            MESA_SHADER_COMPUTE, nir_texop_txl, GLSL_SAMPLER_DIM_2D, false,
            false, false, nir_type_uint32, false, off_pos, false, false);
         run_lower_desc(nir, dyn_layout, has_lod_bias, gen == 10);
         CHECK(hk_nir_npot_offset_candidate_mask(nir) == HK_NPOT_OFFSET_MASK);
         struct shader_stats st = gather_stats(nir);
         CHECK(st.num_ifs == 3); /* needs_fix, any_bug, hw_clamps_any */
         CHECK(st.num_txl == 3); /* fast-path + unbugged else + L0 */
         CHECK(st.num_txf == 1); /* single nearest txf fallback */
         CHECK(hk_nir_prune_npot_offset(nir, HK_NPOT_OFFSET_BASIC));
         struct shader_stats st_b = gather_stats(nir);
         CHECK(st_b.num_txf == 0);
         CHECK(st_b.num_ifs == 2); /* needs_fix, any_bug */
         ralloc_free(nir);
      }

      /* 5. 1D, 3D, 2D_ARRAY, txd, txb, shadow, sparse, dynamic offset. */
      const struct {
         mesa_shader_stage stage;
         nir_texop op;
         enum glsl_sampler_dim dim;
         bool array, shadow, sparse, dyn_off;
      } cases[] = {
         {MESA_SHADER_COMPUTE, nir_texop_txl, GLSL_SAMPLER_DIM_1D, false, false, false, false},
         {MESA_SHADER_COMPUTE, nir_texop_txl, GLSL_SAMPLER_DIM_3D, false, false, false, false},
         {MESA_SHADER_COMPUTE, nir_texop_txl, GLSL_SAMPLER_DIM_2D, true,  false, false, false},
         {MESA_SHADER_COMPUTE, nir_texop_txd, GLSL_SAMPLER_DIM_2D, false, false, false, false},
         {MESA_SHADER_COMPUTE, nir_texop_txl, GLSL_SAMPLER_DIM_2D, false, true,  false, false},
         {MESA_SHADER_COMPUTE, nir_texop_txl, GLSL_SAMPLER_DIM_2D, false, false, true,  false},
         {MESA_SHADER_COMPUTE, nir_texop_txl, GLSL_SAMPLER_DIM_2D, false, false, false, true},
         {MESA_SHADER_FRAGMENT, nir_texop_txb, GLSL_SAMPLER_DIM_2D, false, false, false, false},
         {MESA_SHADER_COMPUTE, nir_texop_tg4, GLSL_SAMPLER_DIM_2D, false, true,  false, false},
      };
      for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
         nir_shader *nir = build_tex_offset_shader(
            cases[i].stage, cases[i].op, cases[i].dim, cases[i].array,
            cases[i].shadow, cases[i].sparse, nir_type_float32,
            cases[i].dyn_off, off_pos, false, false);
         run_lower_desc(nir, dyn_layout, has_lod_bias, gen == 10);
         struct shader_stats st = gather_stats(nir);
         CHECK(st.num_ifs >= 1);
         CHECK(st.num_tex_without_offset >= 1);
         ralloc_free(nir);
      }

      /* 6. Fragment implicit-LOD derivative hoisting:
       *    - uniform descriptor: ddx/ddy stay inside if (needs_fix)
       *    - non-uniform descriptor: ddx/ddy hoist to top level */
      {
         struct hk_descriptor_set_layout *arr_layout = make_layout(gen, 4, NULL);

         nir_shader *unif = build_tex_offset_shader(
            MESA_SHADER_FRAGMENT, nir_texop_tex, GLSL_SAMPLER_DIM_2D, false,
            false, false, nir_type_float32, false, off_pos, true, false);
         run_lower_desc(unif, arr_layout, has_lod_bias, gen == 10);
         struct shader_stats st_u = gather_stats(unif);
         CHECK(st_u.num_ddx_top_level == 0 && st_u.num_ddx_in_if == 4);
         ralloc_free(unif);

         nir_shader *div = build_tex_offset_shader(
            MESA_SHADER_FRAGMENT, nir_texop_tex, GLSL_SAMPLER_DIM_2D, false,
            false, false, nir_type_float32, false, off_pos, true, true);
         run_lower_desc(div, arr_layout, has_lod_bias, gen == 10);
         struct shader_stats st_d = gather_stats(div);
         CHECK(st_d.num_ddx_top_level == 4 && st_d.num_ddx_in_if == 0);
         ralloc_free(div);

         free(arr_layout);
      }

      /* 7. Immutable sampler compile-time skip rules. */
      {
         struct test_immutable_sampler clamp_s, mixed_s, mirror_clamp_s, unnorm_s;
         init_immutable_sampler(&clamp_s, AGX_WRAP_CLAMP_TO_EDGE,
                                AGX_WRAP_CLAMP_TO_EDGE, AGX_WRAP_CLAMP_TO_EDGE,
                                false);
         init_immutable_sampler(&mixed_s, AGX_WRAP_CLAMP_TO_EDGE,
                                AGX_WRAP_REPEAT, AGX_WRAP_CLAMP_TO_EDGE, false);
         init_immutable_sampler(&mirror_clamp_s,
                                AGX_WRAP_MIRRORED_CLAMP_TO_EDGE,
                                AGX_WRAP_CLAMP_TO_EDGE, AGX_WRAP_CLAMP_TO_EDGE,
                                false);
         init_immutable_sampler(&unnorm_s, AGX_WRAP_REPEAT, AGX_WRAP_REPEAT,
                                AGX_WRAP_REPEAT, true);

         struct hk_sampler *imm_clamp[1] = {&clamp_s.sampler};
         struct hk_sampler *imm_mixed[1] = {&mixed_s.sampler};
         struct hk_sampler *imm_mclamp[1] = {&mirror_clamp_s.sampler};
         struct hk_sampler *imm_unnorm[1] = {&unnorm_s.sampler};

         struct hk_descriptor_set_layout *l_clamp =
            make_layout(gen, 1, imm_clamp);
         struct hk_descriptor_set_layout *l_mixed =
            make_layout(gen, 1, imm_mixed);
         struct hk_descriptor_set_layout *l_mclamp =
            make_layout(gen, 1, imm_mclamp);
         struct hk_descriptor_set_layout *l_unnorm =
            make_layout(gen, 1, imm_unnorm);

         /* CLAMP_TO_EDGE on all axes -> 0 ifs. */
         nir_shader *s_clamp = build_tex_offset_shader(
            MESA_SHADER_COMPUTE, nir_texop_txl, GLSL_SAMPLER_DIM_2D, false,
            false, false, nir_type_float32, false, off_pos, false, false);
         run_lower_desc(s_clamp, l_clamp, has_lod_bias, gen == 10);
         CHECK(gather_stats(s_clamp).num_ifs == 0);
         ralloc_free(s_clamp);

         /* Mixed (X=CLAMP, Y=REPEAT): offset (1,0) skipped, offset (0,1) lowered. */
         nir_shader *s_mx = build_tex_offset_shader(
            MESA_SHADER_COMPUTE, nir_texop_txl, GLSL_SAMPLER_DIM_2D, false,
            false, false, nir_type_float32, false, off_x_only, false, false);
         run_lower_desc(s_mx, l_mixed, has_lod_bias, gen == 10);
         CHECK(gather_stats(s_mx).num_ifs == 0);
         ralloc_free(s_mx);

         nir_shader *s_my = build_tex_offset_shader(
            MESA_SHADER_COMPUTE, nir_texop_txl, GLSL_SAMPLER_DIM_2D, false,
            false, false, nir_type_float32, false, off_y_only, false, false);
         run_lower_desc(s_my, l_mixed, has_lod_bias, gen == 10);
         CHECK(gather_stats(s_my).num_ifs > 0);
         ralloc_free(s_my);

         /* MIRRORED_CLAMP_TO_EDGE -> lowered. */
         nir_shader *s_mc = build_tex_offset_shader(
            MESA_SHADER_COMPUTE, nir_texop_txl, GLSL_SAMPLER_DIM_2D, false,
            false, false, nir_type_float32, false, off_x_only, false, false);
         run_lower_desc(s_mc, l_mclamp, has_lod_bias, gen == 10);
         CHECK(gather_stats(s_mc).num_ifs > 0);
         ralloc_free(s_mc);

         /* Unnormalized coordinates -> skipped. */
         nir_shader *s_un = build_tex_offset_shader(
            MESA_SHADER_COMPUTE, nir_texop_txl, GLSL_SAMPLER_DIM_2D, false,
            false, false, nir_type_float32, false, off_pos, false, false);
         run_lower_desc(s_un, l_unnorm, has_lod_bias, gen == 10);
         CHECK(gather_stats(s_un).num_ifs == 0);
         ralloc_free(s_un);

         free(l_clamp);
         free(l_mixed);
         free(l_mclamp);
         free(l_unnorm);
      }

      /* 8. AGX_TEXTURE_FLAG_CLAMP_TO_0 keeps all sampler-bearing tex ops
       *    directly in the surrounding block (preserving
       *    hk_find_border_emulation()), guards only the sampler-free txf
       *    fallback behind clamp_if, and prunes cleanly for BASIC and NONE. */
      {
         nir_shader *nir = build_tex_offset_shader(
            MESA_SHADER_COMPUTE, nir_texop_txl, GLSL_SAMPLER_DIM_2D, false,
            false, false, nir_type_float32, false, off_pos, false, false);
         nir_foreach_function_impl(impl, nir) {
            nir_foreach_block(block, impl) {
               nir_foreach_instr(instr, block) {
                  if (instr->type == nir_instr_type_tex)
                     nir_instr_as_tex(instr)->backend_flags |=
                        AGX_TEXTURE_FLAG_CLAMP_TO_0;
               }
            }
         }
         run_lower_desc(nir, dyn_layout, has_lod_bias, gen == 10);
         CHECK(hk_nir_npot_offset_candidate_mask(nir) == HK_NPOT_OFFSET_MASK);
         struct shader_stats st = gather_stats(nir);
         CHECK(st.num_ifs == 3); /* sampler-free clamp_if + 2 tloop breaks */
         CHECK(st.num_tex_with_offset == 1);
         CHECK(st.num_txl == 3);
         CHECK(st.num_txf == 2);

         nir_shader *nir_basic = nir_shader_clone(NULL, nir);
         CHECK(hk_nir_prune_npot_offset(nir_basic, HK_NPOT_OFFSET_BASIC));
         struct shader_stats st_b = gather_stats(nir_basic);
         CHECK(st_b.num_ifs == 0);
         CHECK(st_b.num_txf == 0);
         CHECK(st_b.num_txl == 3);
         ralloc_free(nir_basic);

         CHECK(hk_nir_prune_npot_offset(nir, 0));
         struct shader_stats st_0 = gather_stats(nir);
         CHECK(st_0.num_ifs == 0);
         CHECK(st_0.num_txf == 0);
         CHECK(st_0.num_txl == 1);
         CHECK(st_0.num_tex_with_offset == 1);
         ralloc_free(nir);
      }

      /* 8b. Fractional minLod/maxLod fallback emits guarded txf taps for
       *     mipmapped ops (including 2D_ARRAY txs layer clamping and shadow),
       *     while implicit-derivative fragment tex/txb lowers unbugged levels
       *     to txd to preserve anisotropic filtering. */
      {
         nir_shader *s_frag = build_tex_offset_shader(
            MESA_SHADER_FRAGMENT, nir_texop_tex, GLSL_SAMPLER_DIM_2D, false,
            false, false, nir_type_float32, false, off_pos, false, false);
         run_lower_desc(s_frag, dyn_layout, has_lod_bias, gen == 10);
         struct shader_stats st_f = gather_stats(s_frag);
         CHECK(st_f.num_txd == 1);
         CHECK(st_f.num_txf == 1);
         CHECK(st_f.num_txl == 3); /* fast(L0,L1) + ploop txl */
         ralloc_free(s_frag);

         nir_shader *s_txb = build_tex_offset_shader(
            MESA_SHADER_FRAGMENT, nir_texop_txb, GLSL_SAMPLER_DIM_2D, false,
            false, false, nir_type_float32, false, off_pos, false, false);
         run_lower_desc(s_txb, dyn_layout, has_lod_bias, gen == 10);
         struct shader_stats st_b = gather_stats(s_txb);
         CHECK(st_b.num_txd == 1);
         CHECK(st_b.num_txf == 1);
         ralloc_free(s_txb);

         nir_shader *s_arr = build_tex_offset_shader(
            MESA_SHADER_COMPUTE, nir_texop_txl, GLSL_SAMPLER_DIM_2D, true, true,
            true, nir_type_float32, false, off_pos, false, false);
         run_lower_desc(s_arr, dyn_layout, has_lod_bias, gen == 10);
         struct shader_stats st_a = gather_stats(s_arr);
         CHECK(st_a.num_txf > 0);
         CHECK(st_a.num_txs > 0);
         ralloc_free(s_arr);

         nir_shader *s_tg4 = build_tex_offset_shader(
            MESA_SHADER_COMPUTE, nir_texop_tg4, GLSL_SAMPLER_DIM_2D, false,
            false, false, nir_type_float32, false, off_pos, false, false);
         run_lower_desc(s_tg4, dyn_layout, has_lod_bias, gen == 10);
         struct shader_stats st_g = gather_stats(s_tg4);
         CHECK(st_g.num_txf == 0);
         ralloc_free(s_tg4);

         /* 8c. Multi-tap sharing: 9 textureOffset() taps sharing one
          *     descriptor + UV emit only ONE shared vec2 ddx/ddy pair (4
          *     scalar derivative intrinsics, not 9x4 = 36). */
         nir_shader *s_9 = build_ntap_fragment(9, nir_texop_tex);
         run_lower_desc(s_9, dyn_layout, has_lod_bias, gen == 10);
         struct shader_stats st_9 = gather_stats(s_9);
         CHECK(st_9.num_ddx_top_level == 0 && st_9.num_ddx_in_if == 4);
         ralloc_free(s_9);
      }

      /* 9. Eager Gen4 lod_bias (agx_nir_lower_texture_early(s, true)) already
       *    adds nir_texop_lod_bias to txl's lod without stamping
       *    AGX_TEXTURE_FLAG_LOD_BIAS_APPLIED; do not add api_bias twice. */
      if (!has_lod_bias) {
         nir_shader *nir = build_tex_offset_shader(
            MESA_SHADER_COMPUTE, nir_texop_txl, GLSL_SAMPLER_DIM_2D, false,
            false, false, nir_type_float32, false, off_pos, false, false);
         agx_nir_lower_texture_early(nir, true);
         run_lower_desc(nir, dyn_layout, false, false);
         nir_opt_constant_folding(nir);
         const struct hk_sampled_image_descriptor_layout native =
            hk_sampled_image_descriptor_layout(gen);
         unsigned lod_bias_loads = 0;
         nir_foreach_function_impl(impl, nir) {
            nir_foreach_block(block, impl) {
               nir_foreach_instr(instr, block) {
                  if (instr->type != nir_instr_type_intrinsic)
                     continue;
                  nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                  if (intr->intrinsic == nir_intrinsic_load_global_constant_offset &&
                      intr->def.bit_size == 16 &&
                      nir_src_is_const(intr->src[1]) &&
                      nir_src_as_uint(intr->src[1]) == native.lod_bias)
                     lod_bias_loads++;
               }
            }
         }
         /* Only the single load lowered from nir_texop_lod_bias, never a
          * second load inside lower_npot_texel_offset(). */
         CHECK(lod_bias_loads == 1);
         ralloc_free(nir);
      }

      /* 10. Emulated VK_EXT_sampler_filter_minmax (gens 7-9) and native
       *     reduction (gen 10) both apply fmin/fmax in BASIC mip-blend and
       *     FULL txf paths. */
      {
         nir_shader *nir = build_tex_offset_shader(
            MESA_SHADER_COMPUTE, nir_texop_txl, GLSL_SAMPLER_DIM_2D, false,
            false, false, nir_type_float32, false, off_pos, false, false);
         run_lower_desc(nir, dyn_layout, has_lod_bias, gen == 10);
         nir_opt_constant_folding(nir);
         const struct hk_sampled_image_descriptor_layout native =
            hk_sampled_image_descriptor_layout(gen);

         unsigned full_fmin = 0, full_fmax = 0, sw_minmax_loads = 0;
         unsigned swz_shifts_mask = 0;
         nir_foreach_function_impl(impl, nir) {
            nir_foreach_block(block, impl) {
               nir_foreach_instr(instr, block) {
                  if (instr->type == nir_instr_type_alu) {
                     nir_alu_instr *alu = nir_instr_as_alu(instr);
                     if (alu->op == nir_op_fmin)
                        full_fmin++;
                     else if (alu->op == nir_op_fmax)
                        full_fmax++;
                     else if (alu->op == nir_op_ushr &&
                              nir_src_is_const(alu->src[1].src)) {
                        unsigned sh = nir_src_as_uint(alu->src[1].src);
                        if (sh == 16 || sh == 19 || sh == 22 || sh == 25)
                           swz_shifts_mask |= BITFIELD_BIT((sh - 16) / 3);
                     }
                  } else if (instr->type == nir_instr_type_intrinsic) {
                     nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                     if (intr->intrinsic ==
                            nir_intrinsic_load_global_constant_offset &&
                         intr->def.bit_size == 32 &&
                         nir_src_is_const(intr->src[1]) &&
                         nir_src_as_uint(intr->src[1]) == native.min_lod_uint)
                        sw_minmax_loads++;
                  }
               }
            }
         }
         /* FULL has fmin/fmax in txf loop, ploop blend, and fast-path blend,
          * and swizzles OOB border colors through tw0[16:27] (all 4 channels). */
         CHECK(full_fmin >= 3 && full_fmax >= 3);
         CHECK(swz_shifts_mask == 0xfu);
         if (gen == 10)
            CHECK(sw_minmax_loads == 0);
         else
            CHECK(sw_minmax_loads >= 1);

         /* BASIC retains mip-blend fmin/fmax on all generations (including 7-9). */
         CHECK(hk_nir_prune_npot_offset(nir, HK_NPOT_OFFSET_BASIC));
         unsigned basic_fmin = 0, basic_fmax = 0;
         nir_foreach_function_impl(impl, nir) {
            nir_foreach_block(block, impl) {
               nir_foreach_instr(instr, block) {
                  if (instr->type == nir_instr_type_alu) {
                     nir_alu_instr *alu = nir_instr_as_alu(instr);
                     if (alu->op == nir_op_fmin)
                        basic_fmin++;
                     else if (alu->op == nir_op_fmax)
                        basic_fmax++;
                  }
               }
            }
         }
         CHECK(basic_fmin >= 1 && basic_fmax >= 1);
         ralloc_free(nir);
      }

      /* 11. Gen10 HK_TEXTURE_FLAG_CLAMP_TO_1_ALT selects OPAQUE_WHITE on the
       *     txf path when HK_BORDER_CLAMP_1_ALT_BIT is set. */
      if (gen == 10) {
         nir_shader *nir = build_tex_offset_shader(
            MESA_SHADER_COMPUTE, nir_texop_txl, GLSL_SAMPLER_DIM_2D, false,
            false, false, nir_type_float32, false, off_pos, false, false);
         nir_foreach_function_impl(impl, nir) {
            nir_foreach_block(block, impl) {
               nir_foreach_instr(instr, block) {
                  if (instr->type == nir_instr_type_tex)
                     nir_instr_as_tex(instr)->backend_flags |=
                        HK_TEXTURE_FLAG_CLAMP_TO_1_ALT;
               }
            }
         }
         run_lower_desc(nir, dyn_layout, has_lod_bias, true);
         unsigned alt_mask_checks = 0;
         nir_foreach_function_impl(impl, nir) {
            nir_foreach_block(block, impl) {
               nir_foreach_instr(instr, block) {
                  if (instr->type != nir_instr_type_alu)
                     continue;
                  nir_alu_instr *alu = nir_instr_as_alu(instr);
                  if (alu->op == nir_op_iand &&
                      ((nir_src_is_const(alu->src[1].src) &&
                        nir_src_as_uint(alu->src[1].src) ==
                           (0x8000u | HK_BORDER_CLAMP_1_ALT_BIT)) ||
                       (nir_src_is_const(alu->src[0].src) &&
                        nir_src_as_uint(alu->src[0].src) ==
                           (0x8000u | HK_BORDER_CLAMP_1_ALT_BIT))))
                     alt_mask_checks++;
               }
            }
         }
         CHECK(alt_mask_checks >= 1);
         ralloc_free(nir);
      }

      /* 12. Custom-border clamp-to-0 txf fallback forces TRANSPARENT_BLACK
       *     instead of reading OPAQUE_WHITE from sw1. */
      {
         nir_shader *nir = build_tex_offset_shader(
            MESA_SHADER_COMPUTE, nir_texop_txl, GLSL_SAMPLER_DIM_2D, false,
            false, false, nir_type_float32, false, off_pos, false, false);
         nir_foreach_function_impl(impl, nir) {
            nir_foreach_block(block, impl) {
               nir_foreach_instr(instr, block) {
                  if (instr->type == nir_instr_type_tex)
                     nir_instr_as_tex(instr)->backend_flags |=
                        AGX_TEXTURE_FLAG_CLAMP_TO_0;
               }
            }
         }
         run_lower_desc(nir, dyn_layout, has_lod_bias, gen == 10);
         nir_opt_constant_folding(nir);
         nir_opt_dce(nir);
         const unsigned border_shift = has_lod_bias ? 29 : 23;
         unsigned border_sw1_shifts = 0;
         nir_foreach_function_impl(impl, nir) {
            nir_foreach_block(block, impl) {
               nir_foreach_instr(instr, block) {
                  if (instr->type != nir_instr_type_alu)
                     continue;
                  nir_alu_instr *alu = nir_instr_as_alu(instr);
                  if (alu->op == nir_op_ushr &&
                      nir_src_is_const(alu->src[1].src) &&
                      nir_src_as_uint(alu->src[1].src) == border_shift) {
                     /* Shift 29 is also used for wrap_s (sw0 >> 29) and shift
                      * 23 for mag_filter (sw0 >> 23); border_code shifts sw1
                      * and feeds an iand with 3 followed by ieq with
                      * AGX_BORDER_COLOUR_OPAQUE_WHITE (2). */
                     nir_foreach_use(u, &alu->def) {
                        if (nir_src_is_if(u))
                           continue;
                        nir_instr *ui = nir_src_use_instr(u);
                        if (ui->type == nir_instr_type_alu &&
                            nir_instr_as_alu(ui)->op == nir_op_iand) {
                           nir_alu_instr *and_i = nir_instr_as_alu(ui);
                           nir_foreach_use(u2, &and_i->def) {
                              if (nir_src_is_if(u2))
                                 continue;
                              nir_instr *ui2 = nir_src_use_instr(u2);
                              if (ui2->type == nir_instr_type_alu &&
                                  nir_instr_as_alu(ui2)->op == nir_op_ieq &&
                                  ((nir_src_is_const(nir_instr_as_alu(ui2)->src[1].src) &&
                                    nir_src_as_uint(nir_instr_as_alu(ui2)->src[1].src) ==
                                       AGX_BORDER_COLOUR_OPAQUE_WHITE) ||
                                   (nir_src_is_const(nir_instr_as_alu(ui2)->src[0].src) &&
                                    nir_src_as_uint(nir_instr_as_alu(ui2)->src[0].src) ==
                                       AGX_BORDER_COLOUR_OPAQUE_WHITE)))
                                 border_sw1_shifts++;
                           }
                        }
                     }
                  }
               }
            }
         }
         CHECK(border_sw1_shifts == 0);
         ralloc_free(nir);
      }

      free(dyn_layout);
   }
}

static nir_shader *
build_guarded_ntap_fragment(unsigned n_taps, nir_texop op, unsigned nest_depth)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "guarded_ntap_offset");
   b.shader->info.internal = false;

   nir_variable *var = nir_variable_create(
      b.shader, nir_var_uniform,
      glsl_sampler_type(GLSL_SAMPLER_DIM_2D, false, false, GLSL_TYPE_FLOAT),
      "tex");
   var->data.descriptor_set = 0;
   var->data.binding = 0;
   nir_deref_instr *deref = nir_build_deref_var(&b, var);

   nir_variable *vin = nir_variable_create(b.shader, nir_var_shader_in,
                                           glsl_vec4_type(), "uv_flags");
   vin->data.location = VARYING_SLOT_VAR0;
   nir_def *in = nir_load_var(&b, vin);
   nir_def *uv = nir_trim_vector(&b, in, 2);
   nir_def *f1 = nir_fneu_imm(&b, nir_channel(&b, in, 2), 0.0f);
   nir_def *f2 = nir_fneu_imm(&b, nir_channel(&b, in, 3), 0.0f);

   nir_variable *res_var =
      nir_local_variable_create(b.impl, glsl_vec4_type(), "res");
   nir_store_var(&b, res_var, nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 1.0f), 0xf);

   nir_if *outer = nir_push_if(&b, f1);
   nir_if *inner = NULL;
   if (nest_depth >= 2)
      inner = nir_push_if(&b, f2);

   nir_def *sum = nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 0.0f);
   for (unsigned i = 0; i < n_taps; ++i) {
      const unsigned nsrcs = (op == nir_texop_txl) ? 5 : 4;
      nir_tex_instr *tex = nir_tex_instr_create(b.shader, nsrcs);
      tex->op = op;
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex->coord_components = 2;
      tex->dest_type = nir_type_float32;
      tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_deref, &deref->def);
      tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_sampler_deref, &deref->def);
      tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_coord, uv);
      tex->src[3] = nir_tex_src_for_ssa(nir_tex_src_offset,
                                        nir_imm_ivec2(&b, (int)i + 1, -1));
      if (op == nir_texop_txl)
         tex->src[4] =
            nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float(&b, 2.0f));
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(&b, &tex->instr);
      sum = nir_fadd(&b, sum, &tex->def);
   }
   nir_store_var(&b, res_var, sum, 0xf);

   if (inner)
      nir_pop_if(&b, inner);
   nir_pop_if(&b, outer);

   nir_variable *out = nir_variable_create(b.shader, nir_var_shader_out,
                                           glsl_vec4_type(), "color");
   out->data.location = FRAG_RESULT_DATA0;
   nir_store_var(&b, out, nir_load_var(&b, res_var), 0xf);
   return b.shader;
}

static nir_shader *
build_ntap_fragment(unsigned n_taps, nir_texop op)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "ntap_offset");
   b.shader->info.internal = false;

   nir_variable *var = nir_variable_create(
      b.shader, nir_var_uniform,
      glsl_sampler_type(GLSL_SAMPLER_DIM_2D, false, false, GLSL_TYPE_FLOAT),
      "tex");
   var->data.descriptor_set = 0;
   var->data.binding = 0;
   nir_deref_instr *deref = nir_build_deref_var(&b, var);

   nir_variable *vin = nir_variable_create(b.shader, nir_var_shader_in,
                                           glsl_vec2_type(), "uv");
   vin->data.location = VARYING_SLOT_VAR0;
   nir_def *uv = nir_load_var(&b, vin);

   const int side = (n_taps == 1) ? 1 : (n_taps == 4 ? 2 : (n_taps == 9 ? 3 : 5));
   const int half = side / 2;
   nir_def *sum = nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 0.0f);
   unsigned emitted = 0;
   for (int y = -half; y <= half && emitted < n_taps; ++y) {
      for (int x = -half; x <= half && emitted < n_taps; ++x) {
         const int ox = (x == 0 && y == 0 && n_taps == 1) ? 1 : x;
         const int oy = (x == 0 && y == 0 && n_taps == 1) ? -1 : y;
         const unsigned nsrcs = (op == nir_texop_txl) ? 5 : 4;
         nir_tex_instr *tex = nir_tex_instr_create(b.shader, nsrcs);
         tex->op = op;
         tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
         tex->coord_components = 2;
         tex->dest_type = nir_type_float32;
         tex->src[0] =
            nir_tex_src_for_ssa(nir_tex_src_texture_deref, &deref->def);
         tex->src[1] =
            nir_tex_src_for_ssa(nir_tex_src_sampler_deref, &deref->def);
         tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_coord, uv);
         tex->src[3] =
            nir_tex_src_for_ssa(nir_tex_src_offset, nir_imm_ivec2(&b, ox, oy));
         if (op == nir_texop_txl)
            tex->src[4] =
               nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float(&b, 2.0f));
         nir_def_init(&tex->instr, &tex->def, 4, 32);
         nir_builder_instr_insert(&b, &tex->instr);
         sum = nir_fadd(&b, sum, &tex->def);
         emitted++;
      }
   }

   nir_variable *out = nir_variable_create(b.shader, nir_var_shader_out,
                                           glsl_vec4_type(), "color");
   out->data.location = FRAG_RESULT_DATA0;
   nir_store_var(&b, out, nir_fmul_imm(&b, sum, 1.0f / (float)n_taps), 0xf);
   return b.shader;
}

static double
now_ms(void)
{
   struct timespec ts;
   clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
   return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static struct hk_api_shader *
compile_shader(struct hk_device *dev, mesa_shader_stage stage, nir_shader *nir,
               struct vk_descriptor_set_layout *const *layouts,
               uint32_t layout_count)
{
   struct vk_shader_compile_info info = {
      .stage = stage,
      .nir = nir,
      .robustness = &dev->vk.robustness_state,
      .set_layout_count = layout_count,
      .set_layouts = layouts,
   };
   struct vk_shader *vk_shader = NULL;
   VkResult res = hk_device_shader_ops.compile(
      &dev->vk, 1, &info, NULL, &dev->vk.enabled_features, &dev->vk.alloc,
      &vk_shader);
   CHECK(res == VK_SUCCESS && vk_shader != NULL);
   return container_of(vk_shader, struct hk_api_shader, vk);
}

static struct hk_api_shader *
roundtrip_shader(struct hk_device *dev, struct hk_api_shader *src,
                 VkResult *res_out)
{
   struct blob blob;
   blob_init(&blob);
   CHECK(src->vk.ops->serialize(&dev->vk, &src->vk, &blob));
   CHECK(!blob.out_of_memory);

   struct blob_reader reader;
   blob_reader_init(&reader, blob.data, blob.size);
   struct vk_shader *vk_out = NULL;
   VkResult res = hk_device_shader_ops.deserialize(
      &dev->vk, &reader, hk_shader_binary_version(dev->dev.chip),
      &dev->vk.alloc, &vk_out);
   blob_finish(&blob);
   if (res_out)
      *res_out = res;
   if (res != VK_SUCCESS)
      return NULL;
   return container_of(vk_out, struct hk_api_shader, vk);
}

static void
test_end_to_end_chip(enum agx_chip chip, const char *chip_name)
{
   struct hk_instance *instance = calloc(1, sizeof(*instance));
   struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
   struct hk_device *dev = calloc(1, sizeof(*dev));
   CHECK(instance && pdev && dev);

   instance->vk.base.type = VK_OBJECT_TYPE_INSTANCE;
   instance->vk.base.client_visible = true;
   instance->vk.app_info.api_version = VK_API_VERSION_1_4;
   list_inithead(&instance->vk.debug_utils.callbacks);
   list_inithead(&instance->vk.debug_utils.instance_callbacks);
   list_inithead(&instance->vk.debug_report.callbacks);

   pdev->vk.base.type = VK_OBJECT_TYPE_PHYSICAL_DEVICE;
   pdev->vk.instance = &instance->vk;
   pdev->dev.chip = chip;
   pdev->dev.params.num_clusters_total = 4;
   pdev->dev.params.num_cores_per_cluster = 10;
   pdev->dev.shader_base = UINT64_C(0x100000000);
   pdev->vk.properties.subgroupSize = 32;
   pdev->vk.properties.minSubgroupSize = 32;
   pdev->vk.properties.maxSubgroupSize = 32;
   pdev->vk.properties.subgroupSupportedOperations = 0x1ff;
   pdev->vk.properties.subgroupSupportedStages =
      VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
   pdev->vk.properties.shaderSignedZeroInfNanPreserveFloat16 = true;
   pdev->vk.properties.shaderSignedZeroInfNanPreserveFloat32 = true;
   memset(&pdev->vk.supported_features, 1, sizeof(pdev->vk.supported_features));
   memset(&pdev->vk.supported_extensions, 1,
          sizeof(pdev->vk.supported_extensions));

   dev->vk.base.type = VK_OBJECT_TYPE_DEVICE;
   dev->vk.base.device = &dev->vk;
   dev->vk.shader_ops = &hk_device_shader_ops;
   dev->vk.physical = &pdev->vk;
   dev->vk.alloc = *vk_default_allocator();
   dev->vk.robustness_state = vk_robustness_disabled;
   dev->vk.enabled_features.customBorderColors = true;
   dev->vk.enabled_features.customBorderColorWithoutFormat = true;
   dev->dev = pdev->dev;
   CHECK(hk_init_internal_shaders(&dev->prolog_epilog) == VK_SUCCESS);

   const unsigned gen = agx_chip_descriptor_generation(chip);

   struct test_immutable_sampler clamp_s;
   init_immutable_sampler(&clamp_s, AGX_WRAP_CLAMP_TO_EDGE,
                          AGX_WRAP_CLAMP_TO_EDGE, AGX_WRAP_CLAMP_TO_EDGE,
                          false);
   struct hk_sampler *imm_clamp[1] = {&clamp_s.sampler};

   struct hk_descriptor_set_layout *l_imm = make_layout(gen, 1, imm_clamp);
   struct hk_descriptor_set_layout *l_dyn = make_layout(gen, 1, NULL);
   struct vk_descriptor_set_layout *imm_layouts[1] = {&l_imm->vk};
   struct vk_descriptor_set_layout *dyn_layouts[1] = {&l_dyn->vk};

   p_atomic_set(&pdev->border_emulation, 0);
   p_atomic_set(&pdev->npot_offset_emulation, 0);

   /* 1. 4-tap PCF with immutable CLAMP_TO_EDGE sampler: completely unlowered,
    *    no npot_offset_source saved. */
   struct hk_api_shader *pcf_imm = compile_shader(
      dev, MESA_SHADER_FRAGMENT, build_ntap_fragment(4, nir_texop_tex),
      imm_layouts, 1);
   CHECK(pcf_imm->npot_offset_candidate_mask == 0);
   CHECK(pcf_imm->npot_offset_source == NULL);

   /* 2. 1-, 9-, 25-lookup textureOffset() across imm(no WA) / NONE / BASIC / FULL,
    *    plus 25-lookup textureLodOffset(). */
   const unsigned counts[3] = {1, 9, 25};
   const uint8_t modes[3] = {0, HK_NPOT_OFFSET_BASIC, HK_NPOT_OFFSET_MASK};
   const char *mode_names[3] = {"NONE", "BASIC", "FULL"};
   for (unsigned ci = 0; ci < ARRAY_SIZE(counts); ++ci) {
      const unsigned n = counts[ci];
      unsigned imm_instrs = 0;
      {
         p_atomic_set(&pdev->npot_offset_emulation, 0);
         const double t0 = now_ms();
         struct hk_api_shader *sh = compile_shader(
            dev, MESA_SHADER_FRAGMENT, build_ntap_fragment(n, nir_texop_tex),
            imm_layouts, 1);
         const double ms = now_ms() - t0;
         const struct agx_shader_info *si = &hk_only_variant(sh)->b.info;
         const struct agx_occupancy occ =
            agx_occupancy_for_register_count(si->nr_gprs);
         imm_instrs = si->stats.instrs;
         fprintf(stderr,
                 "%s %2u-tap texOffset IMM  : instrs=%5u gprs=%3u thr=%4u "
                 "spills=%u fills=%u compile=%.2fms\n",
                 chip_name, n, si->stats.instrs, si->nr_gprs, occ.max_threads,
                 si->stats.spills, si->stats.fills, ms);
         hk_api_shader_destroy(&dev->vk, &sh->vk, &dev->vk.alloc);
      }
      unsigned mode_instrs[3] = {0};
      for (unsigned mi = 0; mi < ARRAY_SIZE(modes); ++mi) {
         p_atomic_set(&pdev->npot_offset_emulation, modes[mi]);
         const double t0 = now_ms();
         struct hk_api_shader *sh = compile_shader(
            dev, MESA_SHADER_FRAGMENT, build_ntap_fragment(n, nir_texop_tex),
            dyn_layouts, 1);
         const double ms = now_ms() - t0;
         CHECK(!sh->border_emulating);
         CHECK(sh->npot_offset_candidate_mask == HK_NPOT_OFFSET_MASK);
         CHECK(sh->npot_offset_emulated_mask == modes[mi]);
         if (modes[mi] == HK_NPOT_OFFSET_MASK)
            CHECK(sh->npot_offset_source == NULL);
         else
            CHECK(sh->npot_offset_source != NULL);

         const struct agx_shader_info *si = &hk_only_variant(sh)->b.info;
         const struct agx_occupancy occ =
            agx_occupancy_for_register_count(si->nr_gprs);
         mode_instrs[mi] = si->stats.instrs;
         fprintf(stderr,
                 "%s %2u-tap texOffset %-5s: instrs=%5u gprs=%3u thr=%4u "
                 "spills=%u fills=%u compile=%.2fms\n",
                 chip_name, n, mode_names[mi], si->stats.instrs, si->nr_gprs,
                 occ.max_threads, si->stats.spills, si->stats.fills, ms);
         CHECK(si->stats.spills == 0);
         if (modes[mi] != HK_NPOT_OFFSET_MASK)
            CHECK(occ.max_threads == 1024);
         hk_api_shader_destroy(&dev->vk, &sh->vk, &dev->vk.alloc);
      }
      /* NONE matches baseline instruction count exactly; BASIC stays well
       * below FULL and keeps max 1024-thread occupancy. */
      CHECK(mode_instrs[0] == imm_instrs);
      CHECK(mode_instrs[0] < mode_instrs[1]);
      CHECK(mode_instrs[1] < mode_instrs[2]);
   }
   for (unsigned mi = 0; mi < ARRAY_SIZE(modes); ++mi) {
      p_atomic_set(&pdev->npot_offset_emulation, modes[mi]);
      const double t0 = now_ms();
      struct hk_api_shader *sh = compile_shader(
         dev, MESA_SHADER_FRAGMENT, build_ntap_fragment(25, nir_texop_txl),
         dyn_layouts, 1);
      const double ms = now_ms() - t0;
      const struct agx_shader_info *si = &hk_only_variant(sh)->b.info;
      const struct agx_occupancy occ =
         agx_occupancy_for_register_count(si->nr_gprs);
      fprintf(stderr,
              "%s 25-tap txlOffset %-5s: instrs=%5u gprs=%3u thr=%4u "
              "spills=%u fills=%u compile=%.2fms\n",
              chip_name, mode_names[mi], si->stats.instrs, si->nr_gprs,
              occ.max_threads, si->stats.spills, si->stats.fills, ms);
      CHECK(si->stats.spills == 0);
      hk_api_shader_destroy(&dev->vk, &sh->vk, &dev->vk.alloc);
   }

   /* 2b. Application-level if(f) { taps } and nested if(f) { if(g) { taps } }
    *     must NEVER be pruned in NONE mode; NONE instruction count must match
    *     the immutable-sampler (without workaround) baseline exactly. */
   const nir_texop guard_ops[2] = {nir_texop_tex, nir_texop_txl};
   for (unsigned oi = 0; oi < ARRAY_SIZE(guard_ops); ++oi) {
      for (unsigned depth = 1; depth <= 2; ++depth) {
         for (unsigned ntaps = 1; ntaps <= 2; ++ntaps) {
            p_atomic_set(&pdev->npot_offset_emulation, 0);
            struct hk_api_shader *s_imm = compile_shader(
               dev, MESA_SHADER_FRAGMENT,
               build_guarded_ntap_fragment(ntaps, guard_ops[oi], depth),
               imm_layouts, 1);
            struct hk_api_shader *s_none = compile_shader(
               dev, MESA_SHADER_FRAGMENT,
               build_guarded_ntap_fragment(ntaps, guard_ops[oi], depth),
               dyn_layouts, 1);
            const unsigned imm_i = hk_only_variant(s_imm)->b.info.stats.instrs;
            const unsigned none_i =
               hk_only_variant(s_none)->b.info.stats.instrs;
            CHECK(none_i == imm_i);
            CHECK(none_i > 12);
            hk_api_shader_destroy(&dev->vk, &s_imm->vk, &dev->vk.alloc);
            hk_api_shader_destroy(&dev->vk, &s_none->vk, &dev->vk.alloc);
         }
      }
   }

   /* 3. Lazy twin promotion NONE -> BASIC -> FULL + serialize/deserialize. */
   p_atomic_set(&pdev->npot_offset_emulation, 0);
   struct hk_api_shader *s_none = compile_shader(
      dev, MESA_SHADER_FRAGMENT, build_ntap_fragment(9, nir_texop_tex),
      dyn_layouts, 1);
   CHECK(s_none->npot_offset_emulated_mask == 0 && s_none->npot_offset_source);

   /* Roundtrip NONE at NONE stays NONE. */
   VkResult rt_res = VK_SUCCESS;
   struct hk_api_shader *rt_none = roundtrip_shader(dev, s_none, &rt_res);
   CHECK(rt_res == VK_SUCCESS && rt_none);
   CHECK(rt_none->npot_offset_emulated_mask == 0 &&
         rt_none->npot_offset_source != NULL);

   /* Promote live via hk_npot_offset_twin: NONE -> BASIC -> FULL. */
   p_atomic_set(&pdev->npot_offset_emulation, HK_NPOT_OFFSET_BASIC);
   struct hk_api_shader *t_basic = hk_npot_offset_twin(dev, s_none);
   CHECK(t_basic && t_basic != s_none);
   CHECK(t_basic->npot_offset_emulated_mask == HK_NPOT_OFFSET_BASIC);
   CHECK(t_basic->npot_offset_source != NULL);

   /* Deserializing NONE blob when device is BASIC promotes to BASIC. */
   struct hk_api_shader *rt_basic = roundtrip_shader(dev, s_none, &rt_res);
   CHECK(rt_res == VK_SUCCESS && rt_basic);
   CHECK(rt_basic->npot_offset_emulated_mask == HK_NPOT_OFFSET_BASIC);
   CHECK(rt_basic->npot_offset_source != NULL);

   /* Escalate to FULL: BASIC -> FULL. */
   p_atomic_set(&pdev->npot_offset_emulation, HK_NPOT_OFFSET_MASK);
   struct hk_api_shader *t_full = hk_npot_offset_twin(dev, t_basic);
   CHECK(t_full && t_full != t_basic);
   CHECK(t_full->npot_offset_emulated_mask == HK_NPOT_OFFSET_MASK);
   CHECK(t_full->npot_offset_source == NULL);

   /* Deserializing NONE blob when device is FULL promotes to FULL. */
   struct hk_api_shader *rt_full = roundtrip_shader(dev, s_none, &rt_res);
   CHECK(rt_res == VK_SUCCESS && rt_full);
   CHECK(rt_full->npot_offset_emulated_mask == HK_NPOT_OFFSET_MASK);
   CHECK(rt_full->npot_offset_source == NULL);

   /* Demotion refusal: deserializing BASIC blob when device is NONE fails. */
   p_atomic_set(&pdev->npot_offset_emulation, 0);
   struct hk_api_shader *rt_demote = roundtrip_shader(dev, rt_basic, &rt_res);
   CHECK(rt_res == VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT && rt_demote == NULL);

   hk_api_shader_destroy(&dev->vk, &rt_none->vk, &dev->vk.alloc);
   hk_api_shader_destroy(&dev->vk, &rt_basic->vk, &dev->vk.alloc);
   hk_api_shader_destroy(&dev->vk, &rt_full->vk, &dev->vk.alloc);
   hk_api_shader_destroy(&dev->vk, &s_none->vk, &dev->vk.alloc);
   hk_api_shader_destroy(&dev->vk, &pcf_imm->vk, &dev->vk.alloc);
   hk_destroy_internal_shaders(dev, &dev->prolog_epilog, true);
   free(l_imm);
   free(l_dyn);
   free_fake_bos();
   free(dev);
   free(pdev);
   free(instance);
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();
   test_nir_lowering_matrix();
   test_end_to_end_chip(AGX_CHIP_G13G, "G13G");
   test_end_to_end_chip(AGX_CHIP_G17G, "G17G");
   glsl_type_singleton_decref();
   printf("PASS hk_npot_texel_offset_test\n");
   return 0;
}
