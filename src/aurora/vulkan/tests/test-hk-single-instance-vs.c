/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Single-instance vertex shader specialization (hk_nir_vs_single_instance.h):
 * - NIR rate analysis, reorderable load detection, and bit-exact gl_Position
 *   FMA contraction guards;
 * - real compiler specialization and constant-program hoisting across
 *   BeamNG-shaped instance-rate SSBO workloads (72B, 76B, 96B pointer-chase,
 *   and static non-base-instance shaders) on AGX2/AGX3/AGX3D chips;
 * - shader binary serialization/deserialization roundtrip and fail-closed
 *   handling of truncated variant payloads.
 */
#include "aurora/compiler/agx_compile.h"
#include "compiler/glsl_types.h"
#include "compiler/nir/nir_builder.h"
#include "util/blob.h"
#include "hk_agx3_vdm_decode.h"
#include "hk_cmd_buffer.h"
#include "hk_descriptor_set_layout.h"
#include "hk_device.h"
#include "hk_instance.h"
#include "hk_nir_vs_single_instance.h"
#include "hk_physical_device.h"
#include "hk_shader.h"
#include "vk_alloc.h"
#include "vk_pipeline.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(x)                                                               \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr, "%s:%d: chip %d: check failed: %s\n", __FILE__,       \
                 __LINE__, current_chip, #x);                                  \
         abort();                                                              \
      }                                                                        \
   } while (0)

static enum agx_chip current_chip;

struct fake_bo {
   struct agx_bo bo;
   struct agx_va va;
};

static struct fake_bo bos[512];
static unsigned bo_count;

static struct agx_bo *
alloc_fake_bo(struct agx_device *dev, size_t size)
{
   CHECK(bo_count < ARRAY_SIZE(bos));
   struct fake_bo *fake = &bos[bo_count++];
   size = ALIGN_POT(MAX2(size, 1), 4096);
   fake->va = (struct agx_va){
      .addr = dev->shader_base + (uint64_t)bo_count * 0x100000,
      .size_B = size,
   };
   fake->bo = (struct agx_bo){
      .dev = dev, .va = &fake->va, .size = size, ._map = calloc(1, size)};
   CHECK(fake->bo._map);
   return &fake->bo;
}

struct agx_bo *__wrap_hk_code_alloc(struct hk_device *dev, size_t size,
                                    uint32_t *offset_out);
struct agx_bo *__wrap_agx_bo_create(struct agx_device *dev, unsigned size,
                                    unsigned align, enum agx_bo_flags flags,
                                    const char *label);
void __wrap_agx_bo_unreference(struct agx_device *dev, struct agx_bo *bo);

struct agx_bo *
__wrap_hk_code_alloc(struct hk_device *dev, size_t size, uint32_t *offset_out)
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

void
__wrap_agx_bo_unreference(struct agx_device *dev, struct agx_bo *bo)
{
}

static void
store_pos(nir_builder *b, nir_def *v)
{
   nir_store_output(b, v, nir_imm_int(b, 0), .write_mask = 0xf,
                    .io_semantics = {.location = VARYING_SLOT_POS,
                                     .num_slots = 1},
                    .src_type = nir_type_float32);
}

static void
store_var0(nir_builder *b, nir_def *v)
{
   nir_store_output(b, v, nir_imm_int(b, 0), .write_mask = 0xf,
                    .io_semantics = {.location = VARYING_SLOT_VAR0,
                                     .num_slots = 1},
                    .src_type = nir_type_float32);
}

static void
check_nir_analysis(void)
{
   /* 1. Reorderable SSBO load indexed by instance_id + base_instance. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "ssbo_ok");
      nir_def *idx =
         nir_iadd(&b, nir_load_instance_id(&b), nir_load_base_instance(&b));
      nir_def *off = nir_imul_imm(&b, idx, 64);
      nir_def *row0 = nir_load_ssbo(&b, 4, 32, nir_imm_int(&b, 0), off,
                                    .access = ACCESS_NON_WRITEABLE |
                                              ACCESS_CAN_REORDER);
      nir_def *v = nir_u2f32(&b, nir_load_vertex_id(&b));
      store_pos(&b, nir_fmul(&b, row0, nir_vec4(&b, v, v, v, v)));
      CHECK(!hk_nir_vs_wants_single_instance(b.shader, false));
      CHECK(hk_nir_vs_wants_single_instance(b.shader, true));
      CHECK(hk_nir_vs_fold_single_instance(b.shader));
      CHECK(!hk_nir_vs_wants_single_instance(b.shader, true));
      /* load_base_instance must remain intact after folding. */
      bool found_base = false, found_inst = false;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
            if (op == nir_intrinsic_load_base_instance)
               found_base = true;
            if (op == nir_intrinsic_load_instance_id)
               found_inst = true;
         }
      }
      CHECK(found_base && !found_inst);
      ralloc_free(b.shader);
   }

   /* 2. UBO load indexed by instance_id. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "ubo_ok");
      nir_def *off = nir_imul_imm(&b, nir_load_instance_id(&b), 16);
      nir_def *val = nir_load_ubo(&b, 4, 32, nir_imm_int(&b, 0), off,
                                  .range_base = 0, .range = 4096);
      store_pos(&b, val);
      CHECK(hk_nir_vs_wants_single_instance(b.shader, true));
      ralloc_free(b.shader);
   }

   /* 3. Texture fetch with instance-rate coordinates. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "tex_ok");
      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 2);
      tex->op = nir_texop_txf;
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex->dest_type = nir_type_float32;
      tex->coord_components = 2;
      tex->src[0] = nir_tex_src_for_ssa(
         nir_tex_src_coord,
         nir_vec2(&b, nir_load_instance_id(&b), nir_imm_int(&b, 0)));
      tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_int(&b, 0));
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(&b, &tex->instr);
      store_pos(&b, &tex->def);
      CHECK(hk_nir_vs_wants_single_instance(b.shader, true));
      ralloc_free(b.shader);
   }

   /* 4. No load_instance_id -> rejected. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "no_inst");
      nir_def *off = nir_imul_imm(&b, nir_load_base_instance(&b), 16);
      nir_def *val = nir_load_ubo(&b, 4, 32, nir_imm_int(&b, 0), off,
                                  .range_base = 0, .range = 4096);
      store_pos(&b, val);
      CHECK(!hk_nir_vs_wants_single_instance(b.shader, true));
      ralloc_free(b.shader);
   }

   /* 5. Pure ALU instance_id without any instance-rate load -> rejected. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "alu_only");
      nir_def *f = nir_u2f32(&b, nir_load_instance_id(&b));
      store_pos(&b, nir_vec4(&b, f, f, f, f));
      CHECK(!hk_nir_vs_wants_single_instance(b.shader, true));
      ralloc_free(b.shader);
   }

   /* 6. Non-reorderable SSBO load (coherent/mutable) -> rejected. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "non_reorder");
      nir_def *off = nir_imul_imm(&b, nir_load_instance_id(&b), 16);
      nir_def *val = nir_load_ssbo(&b, 4, 32, nir_imm_int(&b, 0), off,
                                   .access = ACCESS_COHERENT);
      store_pos(&b, val);
      CHECK(!hk_nir_vs_wants_single_instance(b.shader, true));
      ralloc_free(b.shader);
   }

   /* 7. Instance-rate SSBO store -> rejected. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "store_only");
      nir_def *off = nir_imul_imm(&b, nir_load_instance_id(&b), 16);
      nir_store_ssbo(&b, nir_imm_ivec4(&b, 1, 2, 3, 4), nir_imm_int(&b, 0), off,
                     .write_mask = 0xf);
      store_pos(&b, nir_imm_vec4(&b, 0, 0, 0, 1));
      CHECK(!hk_nir_vs_wants_single_instance(b.shader, true));
      ralloc_free(b.shader);
   }

   /* 8. gl_Position contractable fadd(fmul(inst, inst), vert) -> rejected
    * because hoisting fmul into the constant program splits the FMA. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "pos_fma_split");
      nir_def *off = nir_imul_imm(&b, nir_load_instance_id(&b), 32);
      nir_def *a = nir_load_ubo(&b, 4, 32, nir_imm_int(&b, 0), off,
                                .range_base = 0, .range = 4096);
      nir_def *c = nir_load_ubo(&b, 4, 32, nir_imm_int(&b, 0),
                                nir_iadd_imm(&b, off, 16), .range_base = 0,
                                .range = 4096);
      nir_def *v = nir_u2f32(&b, nir_load_vertex_id(&b));
      nir_def *p = nir_fadd(&b, nir_fmul(&b, a, c), nir_vec4(&b, v, v, v, v));
      store_pos(&b, p);
      CHECK(!hk_nir_vs_wants_single_instance(b.shader, true));
      ralloc_free(b.shader);
   }

   /* 9. Same pattern marked exact or no_contract -> accepted. */
   for (unsigned mode = 0; mode < 2; ++mode) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "pos_fma_nocontract");
      nir_def *off = nir_imul_imm(&b, nir_load_instance_id(&b), 32);
      nir_def *a = nir_load_ubo(&b, 4, 32, nir_imm_int(&b, 0), off,
                                .range_base = 0, .range = 4096);
      nir_def *c = nir_load_ubo(&b, 4, 32, nir_imm_int(&b, 0),
                                nir_iadd_imm(&b, off, 16), .range_base = 0,
                                .range = 4096);
      nir_def *v = nir_u2f32(&b, nir_load_vertex_id(&b));
      nir_def *mul = nir_fmul(&b, a, c);
      nir_def *p = nir_fadd(&b, mul, nir_vec4(&b, v, v, v, v));
      if (mode == 0)
         nir_def_as_alu(p)->fp_math_ctrl |= nir_fp_exact;
      else
         nir_def_as_alu(p)->fp_math_ctrl |= nir_fp_no_contract;
      store_pos(&b, p);
      CHECK(hk_nir_vs_wants_single_instance(b.shader, true));
      ralloc_free(b.shader);
   }

   /* 10. BeamNG matrix-vector pattern: fadd(fmul(inst_row, vert), inst_t)
    * keeps the product at vertex rate, so FMA contraction is identical -> ok. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "pos_mat_vec");
      nir_def *off = nir_imul_imm(&b, nir_load_instance_id(&b), 32);
      nir_def *row = nir_load_ubo(&b, 4, 32, nir_imm_int(&b, 0), off,
                                  .range_base = 0, .range = 4096);
      nir_def *tr = nir_load_ubo(&b, 4, 32, nir_imm_int(&b, 0),
                                 nir_iadd_imm(&b, off, 16), .range_base = 0,
                                 .range = 4096);
      nir_def *v = nir_u2f32(&b, nir_load_vertex_id(&b));
      store_pos(&b, nir_fadd(&b, nir_fmul(&b, row, nir_vec4(&b, v, v, v, v)), tr));
      CHECK(hk_nir_vs_wants_single_instance(b.shader, true));
      ralloc_free(b.shader);
   }

   /* 11. flrp in gl_Position feeding vertex+instance -> rejected conservatively. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "pos_flrp");
      nir_def *off = nir_imul_imm(&b, nir_load_instance_id(&b), 32);
      nir_def *a = nir_load_ubo(&b, 4, 32, nir_imm_int(&b, 0), off,
                                .range_base = 0, .range = 4096);
      nir_def *c = nir_load_ubo(&b, 4, 32, nir_imm_int(&b, 0),
                                nir_iadd_imm(&b, off, 16), .range_base = 0,
                                .range = 4096);
      nir_def *v = nir_u2f32(&b, nir_load_vertex_id(&b));
      store_pos(&b, nir_flrp(&b, nir_vec4(&b, v, v, v, v), a, c));
      CHECK(!hk_nir_vs_wants_single_instance(b.shader, true));
      ralloc_free(b.shader);
   }

   /* 12. Load under vertex-rate branch -> rejected (not uniform in preamble). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "div_branch");
      nir_def *v = nir_load_vertex_id(&b);
      nir_def *out_val = nir_imm_vec4(&b, 0, 0, 0, 1);
      nir_def *res = out_val;
      nir_push_if(&b, nir_ine_imm(&b, v, 0));
      nir_def *off = nir_imul_imm(&b, nir_load_instance_id(&b), 16);
      nir_def *ld = nir_load_ubo(&b, 4, 32, nir_imm_int(&b, 0), off,
                                 .range_base = 0, .range = 4096);
      nir_pop_if(&b, NULL);
      res = nir_if_phi(&b, ld, out_val);
      store_pos(&b, res);
      CHECK(!hk_nir_vs_wants_single_instance(b.shader, true));
      ralloc_free(b.shader);
   }
}

/* Descriptor set with 2 storage buffers (instance table + secondary chase
 * table) and 1 uniform buffer (camera view-projection). */
static struct hk_descriptor_set_layout *
make_beamng_set_layout(struct hk_device *dev)
{
   const unsigned generation = agx_chip_descriptor_generation(dev->dev.chip);
   struct hk_descriptor_set_layout *set = calloc(
      1, sizeof(*set) + 3 * sizeof(struct hk_descriptor_set_binding_layout));
   CHECK(set);
   set->vk.base.type = VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT;
   set->descriptor_generation = generation;
   set->native_sampler_indices = agx_chip_native_agx3(dev->dev.chip);
   set->binding_count = 3;
   const VkDescriptorType types[3] = {
      VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
   };
   uint32_t off = 0;
   for (unsigned i = 0; i < 3; ++i) {
      set->binding[i] = (struct hk_descriptor_set_binding_layout){
         .type = types[i],
         .stage_flags = VK_SHADER_STAGE_VERTEX_BIT,
         .offset = off,
         .array_size = 1,
         .stride = sizeof(struct hk_buffer_address),
      };
      off += sizeof(struct hk_buffer_address);
   }
   set->non_variable_descriptor_buffer_size = off;
   return set;
}

static nir_deref_instr *
ssbo_u32_array(nir_builder *b, enum agx_chip chip, unsigned binding)
{
   const nir_address_format ssbo_fmt = hk_buffer_addr_format(
      vk_robustness_disabled.storage_buffers, false, hk_ssbo_addr_has_map(chip),
      false);
   const unsigned comps = nir_address_format_num_components(ssbo_fmt);
   const unsigned bits = nir_address_format_bit_size(ssbo_fmt);
   nir_def *res = nir_vulkan_resource_index(
      b, comps, bits, nir_imm_int(b, 0), .desc_set = 0, .binding = binding,
      .desc_type = nir_descriptor_type_storage_buffer,
      .resource_type = nir_resource_type_read_only_storage_buffer);
   nir_def *desc = nir_load_vulkan_descriptor(
      b, comps, bits, res, .desc_type = nir_descriptor_type_storage_buffer);
   return nir_build_deref_cast(
      b, desc, nir_var_mem_ssbo, glsl_array_type(glsl_vec4_type(), 65536, 16),
      0);
}

static nir_def *
load_ssbo_vec4(nir_builder *b, nir_deref_instr *arr, nir_def *idx,
               enum gl_access_qualifier access)
{
   return nir_load_deref_with_access(b, nir_build_deref_array(b, arr, idx),
                                     access);
}

enum beamng_workload {
   WORKLOAD_72B_TRANSFORM,      /* vs-2e7521a8 / vs-dce6feb2: 5 loads, 72 B */
   WORKLOAD_96B_TERRAIN_CHASE,  /* vs-88d16060 / vs-b8cfd704: 7 loads, 96 B */
   WORKLOAD_76B_SKIN_MAT,       /* vs-de528734 / vs-a1822139: 6 loads, 76 B */
   WORKLOAD_72B_STATIC,         /* 5 loads, 72 B, no base_instance */
   WORKLOAD_NEG_COHERENT,       /* non-reorderable SSBO -> no SI variant */
   WORKLOAD_NEG_POS_FMA,        /* gl_Position FMA split -> no SI variant */
};

static const char *
workload_name(enum beamng_workload w)
{
   switch (w) {
   case WORKLOAD_72B_TRANSFORM:
      return "beamng-72B-transform";
   case WORKLOAD_96B_TERRAIN_CHASE:
      return "beamng-96B-terrain-chase";
   case WORKLOAD_76B_SKIN_MAT:
      return "beamng-76B-skin-mat";
   case WORKLOAD_72B_STATIC:
      return "beamng-72B-static";
   case WORKLOAD_NEG_COHERENT:
      return "neg-coherent-ssbo";
   case WORKLOAD_NEG_POS_FMA:
      return "neg-pos-fma-split";
   }
   return "unknown";
}

static struct hk_api_shader *
compile_beamng_vs(struct hk_device *dev, struct hk_descriptor_set_layout *set,
                  enum beamng_workload w)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "%s", workload_name(w));
   b.shader->info.internal = false;

   nir_variable *pos = nir_variable_create(b.shader, nir_var_shader_out,
                                           glsl_vec4_type(), "position");
   pos->data.location = VARYING_SLOT_POS;
   nir_variable *v0 = nir_variable_create(b.shader, nir_var_shader_out,
                                          glsl_vec4_type(), "v0");
   v0->data.location = VARYING_SLOT_VAR0;
   nir_variable *v1 = nir_variable_create(b.shader, nir_var_shader_out,
                                          glsl_vec4_type(), "v1");
   v1->data.location = VARYING_SLOT_VAR1;

   nir_deref_instr *ssbo0 = ssbo_u32_array(&b, dev->dev.chip, 0);
   nir_deref_instr *ssbo1 = ssbo_u32_array(&b, dev->dev.chip, 1);

   const enum gl_access_qualifier acc =
      w == WORKLOAD_NEG_COHERENT
         ? ACCESS_COHERENT
         : (ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);

   nir_def *inst = nir_load_instance_id(&b);
   if (w != WORKLOAD_72B_STATIC)
      inst = nir_iadd(&b, inst, nir_load_base_instance(&b));

   nir_def *vid = nir_load_vertex_id(&b);
   nir_def *vx = nir_u2f32(&b, nir_iand_imm(&b, vid, 255));
   nir_def *vy = nir_u2f32(&b, nir_ushr_imm(&b, vid, 8));
   nir_def *vz = nir_fmul_imm(&b, nir_fadd(&b, vx, vy), 0.5f);
   nir_def *vw = nir_imm_float(&b, 1.0f);

   nir_def *base = nir_imul_imm(&b, inst, 6);
   nir_def *r0 = load_ssbo_vec4(&b, ssbo0, base, acc);
   nir_def *r1 = load_ssbo_vec4(&b, ssbo0, nir_iadd_imm(&b, base, 1), acc);
   nir_def *r2 = load_ssbo_vec4(&b, ssbo0, nir_iadd_imm(&b, base, 2), acc);
   nir_def *r3 = load_ssbo_vec4(&b, ssbo0, nir_iadd_imm(&b, base, 3), acc);
   nir_def *meta = load_ssbo_vec4(&b, ssbo0, nir_iadd_imm(&b, base, 4), acc);

   if (w == WORKLOAD_NEG_POS_FMA) {
      /* Deliberate contractable fadd(fmul(inst, inst), vert) in gl_Position. */
      nir_def *prod = nir_fmul(&b, r0, r1);
      nir_def *p = nir_fadd(&b, prod, nir_vec4(&b, vx, vy, vz, vw));
      nir_store_var(&b, pos, p, 0xf);
      nir_store_var(&b, v0, r2, 0xf);
      nir_store_var(&b, v1, r3, 0xf);
   } else {
      nir_def *wx = nir_fadd(&b, nir_fmul(&b, r0, nir_vec4(&b, vx, vx, vx, vx)),
                             r3);
      nir_def *wy = nir_fadd(&b, nir_fmul(&b, r1, nir_vec4(&b, vy, vy, vy, vy)),
                             wx);
      nir_def *wp = nir_fadd(&b, nir_fmul(&b, r2, nir_vec4(&b, vz, vz, vz, vz)),
                             wy);

      if (w == WORKLOAD_96B_TERRAIN_CHASE) {
         /* Dependent pointer chase into secondary SSBO + reciprocal (like
          * vs-88d16060 / vs-b8cfd704: 7 loads, 96 B/vert). */
         nir_def *chase_idx =
            nir_iand_imm(&b, nir_channel(&b, meta, 0), 1023);
         nir_def *t0 = load_ssbo_vec4(&b, ssbo1, chase_idx, acc);
         nir_def *t1 = load_ssbo_vec4(&b, ssbo1,
                                      nir_iadd_imm(&b, chase_idx, 1), acc);
         nir_def *rcp = nir_frcp(&b, nir_channel(&b, t0, 3));
         nir_def *sc = nir_fmul(&b, nir_channel(&b, t1, 0), rcp);
         wp = nir_fadd(&b, nir_fmul(&b, wp, nir_vec4(&b, sc, sc, sc, sc)), t0);
         nir_store_var(&b, v0, nir_fmul(&b, t1, nir_vec4(&b, vx, vy, vz, vw)),
                       0xf);
         nir_store_var(&b, v1, meta, 0xf);
      } else if (w == WORKLOAD_76B_SKIN_MAT) {
         nir_def *extra =
            load_ssbo_vec4(&b, ssbo0, nir_iadd_imm(&b, base, 5), acc);
         nir_def *norm = nir_fadd(
            &b, nir_fmul(&b, r0, nir_vec4(&b, vx, vy, vz, vw)), extra);
         nir_store_var(&b, v0, norm, 0xf);
         nir_store_var(&b, v1, meta, 0xf);
      } else {
         nir_store_var(&b, v0, nir_fmul(&b, meta, nir_vec4(&b, vx, vy, vz, vw)),
                       0xf);
         nir_store_var(&b, v1, r3, 0xf);
      }
      nir_store_var(&b, pos, wp, 0xf);
   }

   nir_shader_gather_info(b.shader, b.impl);
   struct vk_descriptor_set_layout *sets[] = {&set->vk};
   struct vk_shader_compile_info info = {
      .stage = MESA_SHADER_VERTEX,
      .next_stage_mask = VK_SHADER_STAGE_FRAGMENT_BIT,
      .nir = b.shader,
      .robustness = &vk_robustness_disabled,
      .set_layout_count = 1,
      .set_layouts = sets,
   };
   const struct vk_features features = {0};
   struct hk_api_shader *api = NULL;
   CHECK(hk_compile_shader(dev, &info, NULL, &features, &dev->vk.alloc, &api) ==
         VK_SUCCESS);
   return api;
}

static void
check_serialize_roundtrip(struct hk_device *dev, struct hk_api_shader *api)
{
   const struct hk_shader *orig_hw = &api->variants[HK_VS_VARIANT_HW];
   const struct hk_shader *orig_si = orig_hw->single_instance_variant;
   CHECK(orig_si != NULL);

   struct blob blob;
   blob_init(&blob);
   CHECK(hk_shader_ops.serialize(&dev->vk, &api->vk, &blob));
   CHECK(!blob.out_of_memory && blob.size > 0);

   /* Full roundtrip must preserve single_instance_variant identically. */
   const uint32_t ver = hk_shader_binary_version(dev->dev.chip);
   struct blob_reader reader;
   blob_reader_init(&reader, blob.data, blob.size);
   struct vk_shader *deser_vk = NULL;
   CHECK(hk_device_shader_ops.deserialize(&dev->vk, &reader, ver, &dev->vk.alloc,
                                          &deser_vk) == VK_SUCCESS);
   CHECK(deser_vk != NULL);
   struct hk_api_shader *deser =
      container_of(deser_vk, struct hk_api_shader, vk);
   const struct hk_shader *deser_hw = &deser->variants[HK_VS_VARIANT_HW];
   const struct hk_shader *deser_si = deser_hw->single_instance_variant;
   CHECK(deser_si != NULL && deser_si->compiled);
   CHECK(deser_si->b.info.has_preamble == orig_si->b.info.has_preamble);
   CHECK(deser_si->b.info.preamble_size == orig_si->b.info.preamble_size);
   CHECK(deser_si->b.info.stats.instrs == orig_si->b.info.stats.instrs);
   CHECK(deser_si->b.info.device_loads == orig_si->b.info.device_loads);
   CHECK(deser_si->code_size == orig_si->code_size);
   CHECK(memcmp(deser_si->code_ptr, orig_si->code_ptr, orig_si->code_size) == 0);
   hk_api_shader_destroy(&dev->vk, deser_vk, &dev->vk.alloc);

   /* Truncated payload inside the variant tail must fail closed. */
   struct blob_reader trunc;
   blob_reader_init(&trunc, blob.data, blob.size - 16);
   struct vk_shader *bad_vk = NULL;
   CHECK(hk_device_shader_ops.deserialize(&dev->vk, &trunc, ver, &dev->vk.alloc,
                                          &bad_vk) != VK_SUCCESS);
   CHECK(bad_vk == NULL);

   blob_finish(&blob);
}

static void
check_chip(enum agx_chip chip, uint64_t dev_features, const char *chip_name)
{
   current_chip = chip;
   struct hk_instance *instance = calloc(1, sizeof(*instance));
   struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
   struct hk_device *dev = calloc(1, sizeof(*dev));
   CHECK(instance && pdev && dev);
   list_inithead(&instance->vk.debug_utils.callbacks);
   list_inithead(&instance->vk.debug_utils.instance_callbacks);
   mtx_init(&instance->vk.debug_utils.callbacks_mutex, mtx_plain);
   pdev->vk.instance = &instance->vk;
   pdev->dev.chip = chip;
   pdev->dev.params.features = dev_features;
   pdev->dev.params.num_clusters_total = 1;
   pdev->dev.params.num_cores_per_cluster = 10;
   pdev->dev.shader_base = UINT64_C(0x100000000);
   dev->vk.base.device = &dev->vk;
   dev->vk.physical = &pdev->vk;
   dev->vk.alloc = *vk_default_allocator();
   dev->dev = pdev->dev;
   CHECK(hk_init_internal_shaders(&dev->prolog_epilog) == VK_SUCCESS);

   struct hk_descriptor_set_layout *set = make_beamng_set_layout(dev);
   const bool has_vdm_link =
      agx_chip_has_record(chip, AGX_RECORD_VDM_STREAM_LINK);
   const bool allow_vs_cprog = hk_allow_vs_cprog(
      chip, agx_dev_native_graphics_preamble(&dev->dev),
      dev->dev.params.features, true, MESA_SHADER_VERTEX, false);

   const enum beamng_workload workloads[] = {
      WORKLOAD_72B_TRANSFORM,     WORKLOAD_96B_TERRAIN_CHASE,
      WORKLOAD_76B_SKIN_MAT,      WORKLOAD_72B_STATIC,
      WORKLOAD_NEG_COHERENT,      WORKLOAD_NEG_POS_FMA,
   };

   for (unsigned i = 0; i < ARRAY_SIZE(workloads); ++i) {
      const enum beamng_workload w = workloads[i];
      struct hk_api_shader *api = compile_beamng_vs(dev, set, w);
      const struct hk_shader *hw = &api->variants[HK_VS_VARIANT_HW];
      const struct hk_shader *si = hw->single_instance_variant;

      const bool positive =
         w != WORKLOAD_NEG_COHERENT && w != WORKLOAD_NEG_POS_FMA;

      if (!has_vdm_link || !positive || !allow_vs_cprog) {
         /* Non-hoisting modes (legacy G15G without 27.2 cprog, M5 stage-prefix
          * overlap on non-spilling VS, G18G without VS cprog) and negative
          * workloads must decline the variant with zero extra state/VDM cost. */
         CHECK(si == NULL);
      } else {
         CHECK(si != NULL && si->compiled);
         CHECK(si->b.info.has_preamble);
         CHECK(si->b.info.device_loads < hw->b.info.device_loads);
         CHECK(si->b.info.stats.instrs < hw->b.info.stats.instrs);
         CHECK(si->b.info.stats.threads >= hw->b.info.stats.threads);
         CHECK(si->b.info.main_size < hw->b.info.main_size);
         CHECK(si->info.vs.use_prolog == hw->info.vs.use_prolog);
         CHECK((si->info.vs.attribs_read & ~hw->info.vs.attribs_read) == 0);
         printf("chip=%-10s %-24s  instrs %3u->%3u (-%2.0f%%)  dev_loads %2u->%u  "
                "gprs %2u->%2u  threads %4u->%4u  main %4u->%3u B  cprog %3u B\n",
                chip_name, workload_name(w), hw->b.info.stats.instrs,
                si->b.info.stats.instrs,
                100.0 * (hw->b.info.stats.instrs - si->b.info.stats.instrs) /
                   MAX2(hw->b.info.stats.instrs, 1u),
                hw->b.info.device_loads, si->b.info.device_loads,
                hw->b.info.nr_gprs, si->b.info.nr_gprs,
                hw->b.info.stats.threads, si->b.info.stats.threads,
                hw->b.info.main_size, si->b.info.main_size,
                si->b.info.preamble_size);
         if (w == WORKLOAD_72B_TRANSFORM)
            check_serialize_roundtrip(dev, api);
      }

      hk_api_shader_destroy(&dev->vk, &api->vk, &dev->vk.alloc);
   }

   free(set);
   hk_destroy_internal_shaders(dev, &dev->prolog_epilog, true);
   while (bo_count)
      free(bos[--bo_count].bo._map);
   free(dev);
   free(pdev);
   mtx_destroy(&instance->vk.debug_utils.callbacks_mutex);
   free(instance);
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();
   check_nir_analysis();
   check_chip(AGX_CHIP_G15G, 0, "G15G");
   check_chip(AGX_CHIP_G15G, DRM_ASAHI_FEATURE_COMPUTE_TI_SPILL_LAUNCH,
              "G15G-27.2");
   check_chip(AGX_CHIP_G16G, 0, "G16G");
   check_chip(AGX_CHIP_G17P, 0, "G17P");
   check_chip(AGX_CHIP_G17S, 0, "G17S");
   check_chip(AGX_CHIP_G17S,
              DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS |
                 DRM_ASAHI_FEATURE_RENDER_STAGE_PREFIXES_V2,
              "G17S-pfx");
   check_chip(AGX_CHIP_G18G, 0, "G18G");
   glsl_type_singleton_decref();
   printf("hk_single_instance_vs: all checks passed\n");
   return 0;
}
