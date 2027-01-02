/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_instance.h"
#include "hk_physical_device.h"
#include "hk_shader.h"
#include "aurora/compiler/agx_compile.h"
#include "compiler/glsl_types.h"
#include "compiler/nir/nir_builder.h"
#include "vk_alloc.h"
#include "vk_pipeline.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(x) do { if (!(x)) { \
   fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); abort(); \
} } while (0)

struct fake_code_bo {
   struct agx_bo bo;
   struct agx_va va;
   uint8_t *data;
};

static struct fake_code_bo fake_code_storage[128];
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
   slot->va.addr = dev->shader_base + 0x100000 +
                   (uint64_t)fake_code_next * 0x100000;
   slot->va.size_B = alloc_size;
   slot->bo.dev = dev;
   slot->bo.va = &slot->va;
   slot->bo.size = alloc_size;
   slot->bo._map = slot->data;
   return &slot->bo;
}

struct agx_bo *__wrap_hk_code_alloc(struct hk_device *dev, size_t size,
                                    uint64_t *offset_out);
struct agx_bo *__wrap_agx_bo_create(struct agx_device *dev, unsigned size,
                                    unsigned align, enum agx_bo_flags flags,
                                    const char *label);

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

/* Compute shader with zero descriptor sets, zero push constants, no
 * gl_NumWorkGroups, a caller-chosen shared memory size, and one 64-bit shared
 * atomic whose result is stored to a literal buffer device address. */
static nir_shader *
build_shared_atomic64_cs(uint32_t shared_size)
{
   CHECK(shared_size >= 8u);
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options,
                                                  "shared_atomic64_root");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_variable *sarr = nir_variable_create(
      b.shader, nir_var_mem_shared,
      glsl_array_type(glsl_uint64_t_type(), shared_size / 8u, 8u), "sdata");
   const uint32_t rem = shared_size % 8u;
   nir_variable *spad = NULL;
   if (rem) {
      spad = nir_variable_create(
         b.shader, nir_var_mem_shared,
         glsl_array_type(glsl_uint8_t_type(), rem, 1u), "spad");
   }

   nir_def *lid = nir_load_local_invocation_index(&b);
   nir_deref_instr *elem0 =
      nir_build_deref_array_imm(&b, nir_build_deref_var(&b, sarr), 0);
   nir_def *old = nir_deref_atomic(&b, 64, &elem0->def, nir_u2u64(&b, lid),
                                   .atomic_op = nir_atomic_op_iadd);
   if (spad) {
      nir_deref_instr *p0 =
         nir_build_deref_array_imm(&b, nir_build_deref_var(&b, spad), 0);
      nir_store_deref(&b, p0, nir_u2u8(&b, lid), 1);
   }
   nir_def *out_va =
      nir_iadd(&b, nir_imm_int64(&b, UINT64_C(0x200000000)),
               nir_u2u64(&b, nir_ishl_imm(&b, lid, 3)));
   nir_store_global(&b, old, out_va, .align_mul = 8, .write_mask = 1);

   nir_shader_gather_info(b.shader, b.impl);
   return b.shader;
}

static void
check_case(enum agx_chip chip, uint32_t shared_size, bool expect_uses_root)
{
   fake_code_next = 0;

   struct hk_instance *instance = calloc(1, sizeof(*instance));
   struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
   struct hk_device *dev = calloc(1, sizeof(*dev));
   CHECK(instance && pdev && dev);
   pdev->vk.instance = &instance->vk;
   pdev->dev.chip = chip;
   pdev->dev.params.num_clusters_total = 1;
   pdev->dev.params.num_cores_per_cluster = 10;
   pdev->dev.shader_base = UINT64_C(0x100000000);
   dev->vk.base.device = &dev->vk;
   dev->vk.physical = &pdev->vk;
   dev->vk.alloc = *vk_default_allocator();
   dev->dev = pdev->dev;

   struct vk_shader_compile_info info = {
      .stage = MESA_SHADER_COMPUTE,
      .nir = build_shared_atomic64_cs(shared_size),
      .robustness = &vk_robustness_disabled,
      .set_layout_count = 0,
      .set_layouts = NULL,
   };
   struct vk_features vk_feats = {0};
   struct hk_api_shader *api_shader = NULL;
   VkResult res = hk_compile_shader(dev, &info, NULL, &vk_feats,
                                    &dev->vk.alloc, &api_shader);
   CHECK(res == VK_SUCCESS && api_shader != NULL);

   struct hk_shader *shader = &api_shader->variants[0];
   CHECK(shader->compiled);
   CHECK(shader->info.set_count == 0);
   CHECK(shader->info.agx3_uses_root == expect_uses_root);
   CHECK((shader->info.agx3_root_reads & HK_ROOT_PROVEN_CS_NO_GROUP_COUNT) != 0);
   CHECK((shader->info.agx3_root_reads & HK_ROOT_READS_ADDRESS) == 0);
   CHECK((shader->info.agx3_root_reads & HK_ROOT_PROVEN_WG_COALESCE_SAFE) == 0);
   if (expect_uses_root) {
      CHECK(shader->root_descriptor_size >=
            hk_root_descriptor_offset(shared_atomic64_locks) + sizeof(uint64_t));
   }

   shader->bo = NULL;
   if (shader->only_linked) {
      shader->only_linked->b.bo = NULL;
      if (shader->only_linked->g17p_layout)
         shader->only_linked->g17p_layout->bo = NULL;
      if (shader->only_linked->variant_source)
         shader->only_linked->variant_source->bo = NULL;
   }
   hk_api_shader_destroy(&dev->vk, &api_shader->vk, &dev->vk.alloc);
   free_fake_bos();
   free(dev);
   free(pdev);
   free(instance);
}

static nir_shader *
build_global_atomic64_shader(mesa_shader_stage stage, bool test_float64)
{
   nir_builder b = nir_builder_init_simple_shader(stage, &agx_nir_options,
                                                  "global_atomic64_root");
   if (stage == MESA_SHADER_COMPUTE) {
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
   }

   nir_def *base = nir_imm_int64(&b, UINT64_C(0x200000000));
   nir_def *lane = stage == MESA_SHADER_COMPUTE
                      ? nir_load_local_invocation_index(&b)
                      : nir_imm_int(&b, 1);
   nir_def *addr = nir_iadd(&b, base, nir_u2u64(&b, nir_ishl_imm(&b, lane, 3)));
   nir_def *res;

   if (test_float64) {
      nir_def *fval = nir_imm_double(&b, 1.5);
      nir_def *a = nir_global_atomic(&b, 64, addr, fval,
                                     .atomic_op = nir_atomic_op_fadd);
      nir_def *bmin = nir_global_atomic(&b, 64, nir_iadd_imm(&b, addr, 8), a,
                                        .atomic_op = nir_atomic_op_fmin);
      nir_def *bmax = nir_global_atomic(&b, 64, nir_iadd_imm(&b, addr, 16), bmin,
                                        .atomic_op = nir_atomic_op_fmax);
      res = nir_global_atomic(&b, 64, nir_iadd_imm(&b, addr, 24), bmax,
                              .atomic_op = nir_atomic_op_xchg);
   } else {
      nir_def *v64 = nir_u2u64(&b, lane);
      nir_def *a = nir_global_atomic(&b, 64, addr, v64,
                                     .atomic_op = nir_atomic_op_iadd);
      nir_def *swp = nir_global_atomic_swap(
         &b, 64, nir_iadd_imm(&b, addr, 8), a, nir_iadd_imm(&b, a, 1),
         .atomic_op = nir_atomic_op_cmpxchg);
      nir_def *ald = nir_load_global(&b, 1, 64, nir_iadd_imm(&b, addr, 16),
                                     .align_mul = 8,
                                     .access = ACCESS_ATOMIC | ACCESS_COHERENT);
      res = nir_iadd(&b, swp, ald);
      nir_store_global(&b, res, nir_iadd_imm(&b, addr, 24), .align_mul = 8,
                       .write_mask = 1,
                       .access = ACCESS_ATOMIC | ACCESS_COHERENT);
   }

   nir_store_global(&b, res, nir_iadd_imm(&b, addr, 1024), .align_mul = 8,
                    .write_mask = 1);

   nir_shader_gather_info(b.shader, b.impl);
   return b.shader;
}

static void
check_global_case(enum agx_chip chip, mesa_shader_stage stage,
                  bool test_float64)
{
   fake_code_next = 0;

   struct hk_instance *instance = calloc(1, sizeof(*instance));
   struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
   struct hk_device *dev = calloc(1, sizeof(*dev));
   CHECK(instance && pdev && dev);
   pdev->vk.instance = &instance->vk;
   pdev->dev.chip = chip;
   pdev->dev.params.num_clusters_total = 1;
   pdev->dev.params.num_cores_per_cluster = 10;
   pdev->dev.shader_base = UINT64_C(0x100000000);
   dev->vk.base.device = &dev->vk;
   dev->vk.physical = &pdev->vk;
   dev->vk.alloc = *vk_default_allocator();
   dev->dev = pdev->dev;
   simple_mtx_init(&pdev->float64_lock, mtx_plain);

   struct vk_shader_compile_info info = {
      .stage = stage,
      .nir = build_global_atomic64_shader(stage, test_float64),
      .robustness = &vk_robustness_disabled,
      .set_layout_count = 0,
      .set_layouts = NULL,
   };
   struct vk_features vk_feats = {0};
   struct hk_api_shader *api_shader = NULL;
   VkResult res = hk_compile_shader(dev, &info, NULL, &vk_feats,
                                    &dev->vk.alloc, &api_shader);
   CHECK(res == VK_SUCCESS && api_shader != NULL);

   struct hk_shader *shader = &api_shader->variants[0];
   CHECK(shader->compiled);
   CHECK(shader->b.info.uses_global_atomics);
   if (agx_chip_agx3_path(chip))
      CHECK(shader->info.agx3_uses_root);
   CHECK(shader->root_descriptor_size >=
         hk_root_descriptor_offset(shared_atomic64_locks) + sizeof(uint64_t));

   shader->bo = NULL;
   if (shader->only_linked) {
      shader->only_linked->b.bo = NULL;
      if (shader->only_linked->g17p_layout)
         shader->only_linked->g17p_layout->bo = NULL;
      if (shader->only_linked->variant_source)
         shader->only_linked->variant_source->bo = NULL;
   }
   hk_api_shader_destroy(&dev->vk, &api_shader->vk, &dev->vk.alloc);
   ralloc_free(pdev->float64_shader);
   simple_mtx_destroy(&pdev->float64_lock);
   free_fake_bos();
   free(dev);
   free(pdev);
   free(instance);
}

static nir_shader *
build_gs_float64_atomic_shader(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_GEOMETRY,
                                                  &agx_nir_options,
                                                  "gs_float64_atomic64");
   b.shader->info.gs.input_primitive = MESA_PRIM_POINTS;
   b.shader->info.gs.output_primitive = MESA_PRIM_POINTS;
   b.shader->info.gs.vertices_in = 1;
   b.shader->info.gs.vertices_out = 1;
   b.shader->info.gs.invocations = 1;
   b.shader->info.gs.active_stream_mask = 1;

   nir_variable *out_pos = nir_variable_create(
      b.shader, nir_var_shader_out, glsl_vec4_type(), "gl_Position");
   out_pos->data.location = VARYING_SLOT_POS;

   nir_def *addr = nir_imm_int64(&b, UINT64_C(0x200000000));
   nir_def *a = nir_global_atomic(&b, 64, addr, nir_imm_double(&b, 1.5),
                                  .atomic_op = nir_atomic_op_fadd);
   nir_def *bmin = nir_global_atomic(&b, 64, nir_iadd_imm(&b, addr, 8), a,
                                     .atomic_op = nir_atomic_op_fmin);
   nir_def *bmax = nir_global_atomic(&b, 64, nir_iadd_imm(&b, addr, 16), bmin,
                                     .atomic_op = nir_atomic_op_fmax);
   nir_store_global(&b, bmax, nir_iadd_imm(&b, addr, 256), .align_mul = 8,
                    .write_mask = 1);

   nir_store_var(&b, out_pos, nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 1.0f), 0xf);
   nir_emit_vertex(&b, .stream_id = 0);
   nir_end_primitive(&b, .stream_id = 0);

   nir_shader_gather_info(b.shader, b.impl);
   return b.shader;
}

static void
check_gs_float64_case(enum agx_chip chip)
{
   fake_code_next = 0;

   struct hk_instance *instance = calloc(1, sizeof(*instance));
   struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
   struct hk_device *dev = calloc(1, sizeof(*dev));
   CHECK(instance && pdev && dev);
   pdev->vk.instance = &instance->vk;
   pdev->dev.chip = chip;
   pdev->dev.params.num_clusters_total = 1;
   pdev->dev.params.num_cores_per_cluster = 10;
   pdev->dev.shader_base = UINT64_C(0x100000000);
   dev->vk.base.device = &dev->vk;
   dev->vk.physical = &pdev->vk;
   dev->vk.alloc = *vk_default_allocator();
   dev->dev = pdev->dev;
   dev->heap_slots[0] = alloc_fake_bo(&dev->dev, 4096);
   simple_mtx_init(&pdev->float64_lock, mtx_plain);

   struct vk_shader_compile_info info = {
      .stage = MESA_SHADER_GEOMETRY,
      .nir = build_gs_float64_atomic_shader(),
      .robustness = &vk_robustness_disabled,
      .set_layout_count = 0,
      .set_layouts = NULL,
   };
   struct vk_features vk_feats = {0};
   struct hk_api_shader *api_shader = NULL;
   VkResult res = hk_compile_shader(dev, &info, NULL, &vk_feats,
                                    &dev->vk.alloc, &api_shader);
   CHECK(res == VK_SUCCESS && api_shader != NULL);

   struct hk_shader *shader = &api_shader->variants[HK_GS_VARIANT_MAIN];
   CHECK(shader->compiled);
   CHECK(shader->b.info.uses_global_atomics);
   CHECK(shader->root_descriptor_size >=
         hk_root_descriptor_offset(shared_atomic64_locks) + sizeof(uint64_t));

   for (unsigned v = 0; v < HK_GS_VARIANTS; ++v) {
      struct hk_shader *s = &api_shader->variants[v];
      s->bo = NULL;
      if (s->only_linked) {
         s->only_linked->b.bo = NULL;
         if (s->only_linked->g17p_layout)
            s->only_linked->g17p_layout->bo = NULL;
         if (s->only_linked->variant_source)
            s->only_linked->variant_source->bo = NULL;
      }
   }
   hk_api_shader_destroy(&dev->vk, &api_shader->vk, &dev->vk.alloc);
   ralloc_free(pdev->float64_shader);
   simple_mtx_destroy(&pdev->float64_lock);
   free_fake_bos();
   free(dev);
   free(pdev);
   free(instance);
}

static void
check_m5_sparse_bda_atomic64_case(void)
{
   fake_code_next = 0;

   struct hk_instance *instance = calloc(1, sizeof(*instance));
   struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
   struct hk_device *dev = calloc(1, sizeof(*dev));
   CHECK(instance && pdev && dev);
   pdev->vk.instance = &instance->vk;
   pdev->dev.chip = AGX_CHIP_G17S;
   pdev->dev.params.num_clusters_total = 1;
   pdev->dev.params.num_cores_per_cluster = 10;
   pdev->dev.params.features = DRM_ASAHI_FEATURE_SOFT_FAULTS;
   pdev->dev.shader_base = UINT64_C(0x100000000);
   p_atomic_set(&pdev->sparse_bda_residency, 1);
   dev->vk.base.device = &dev->vk;
   dev->vk.physical = &pdev->vk;
   dev->vk.alloc = *vk_default_allocator();
   dev->vk.enabled_features.sparseResidencyBuffer = true;
   dev->vk.enabled_features.bufferDeviceAddress = true;
   dev->vk.enabled_features.shaderBufferInt64Atomics = true;
   dev->dev = pdev->dev;
   simple_mtx_init(&pdev->float64_lock, mtx_plain);

   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options,
                                                  "m5_sparse_bda_atomic64");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_deref_instr *ptr = nir_build_deref_cast(
      &b, nir_imm_int64(&b, UINT64_C(0x200000000)), nir_var_mem_global,
      glsl_uint64_t_type(), 8);
   nir_def *v = nir_load_deref_with_access(
      &b, ptr, ACCESS_ATOMIC | ACCESS_COHERENT);
   nir_store_global(&b, v, nir_imm_int64(&b, UINT64_C(0x300000000)),
                    .align_mul = 8, .write_mask = 1);
   nir_shader_gather_info(b.shader, b.impl);

   struct vk_shader_compile_info info = {
      .stage = MESA_SHADER_COMPUTE,
      .nir = b.shader,
      .robustness = &vk_robustness_disabled,
      .set_layout_count = 0,
      .set_layouts = NULL,
   };
   struct vk_features vk_feats = dev->vk.enabled_features;
   struct hk_api_shader *api_shader = NULL;
   VkResult res = hk_compile_shader(dev, &info, NULL, &vk_feats,
                                    &dev->vk.alloc, &api_shader);
   CHECK(res == VK_SUCCESS && api_shader != NULL);

   struct hk_shader *shader = &api_shader->variants[0];
   CHECK(shader->compiled);
   CHECK(shader->b.info.uses_global_atomics);
   CHECK(shader->root_descriptor_size >=
         hk_root_descriptor_offset(shared_atomic64_locks) + sizeof(uint64_t));

   shader->bo = NULL;
   if (shader->only_linked) {
      shader->only_linked->b.bo = NULL;
      if (shader->only_linked->g17p_layout)
         shader->only_linked->g17p_layout->bo = NULL;
      if (shader->only_linked->variant_source)
         shader->only_linked->variant_source->bo = NULL;
   }
   hk_api_shader_destroy(&dev->vk, &api_shader->vk, &dev->vk.alloc);
   ralloc_free(pdev->float64_shader);
   simple_mtx_destroy(&pdev->float64_lock);
   free_fake_bos();
   free(dev);
   free(pdev);
   free(instance);
}

static void
clear_linked_fake_bos(struct hk_linked_shader *linked)
{
   if (!linked)
      return;
   linked->b.bo = NULL;
   if (linked->g17p_layout)
      linked->g17p_layout->bo = NULL;
   if (linked->variant_source)
      linked->variant_source->bo = NULL;
}

static void
clear_shader_fake_bos(struct hk_shader *s)
{
   if (!s)
      return;
   s->bo = NULL;
   clear_linked_fake_bos(s->only_linked);
   if (s->uvs_linked) {
      hash_table_foreach(s->uvs_linked, entry)
         clear_linked_fake_bos(entry->data);
   }
   if (s->linked.ht) {
      hash_table_foreach(s->linked.ht, entry)
         clear_linked_fake_bos(entry->data);
   }
   clear_shader_fake_bos(s->preamble_cs);
}

/* Build a triangle mesh shader with a small shared-memory 64-bit atomic (uses
 * an in-shared lock word, not the overflow root lock buffer) and 20 live
 * 32-bit values across the atomic so uncapped register usage exceeds 24
 * half-GPRs. Compiling with EXT_conservative_rasterization enabled also builds
 * the software mesh compute variant (mesh_sw_nir), which must inherit
 * uses_sw_atomic64 and the AGX3B 24-half-GPR cap. */
static nir_shader *
build_sw_mesh_shared_atomic64_shader(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_MESH,
                                                  &agx_nir_options,
                                                  "sw_mesh_shared_atomic64");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.mesh.max_vertices_out = 3;
   b.shader->info.mesh.max_primitives_out = 1;
   b.shader->info.mesh.primitive_type = MESA_PRIM_TRIANGLES;

   nir_variable *sarr = nir_variable_create(
      b.shader, nir_var_mem_shared,
      glsl_array_type(glsl_uint64_t_type(), 8u, 8u), "sdata");

   nir_variable *pos = nir_variable_create(
      b.shader, nir_var_shader_out,
      glsl_array_type(glsl_vec4_type(), 3, 0), "gl_Position");
   pos->data.location = VARYING_SLOT_POS;

   nir_variable *idx = nir_variable_create(
      b.shader, nir_var_shader_out,
      glsl_array_type(glsl_vector_type(GLSL_TYPE_UINT, 3), 1, 0),
      "gl_PrimitiveTriangleIndicesEXT");
   idx->data.location = VARYING_SLOT_PRIMITIVE_INDICES;
   idx->data.per_primitive = true;

   nir_set_vertex_and_primitive_count(&b, nir_imm_int(&b, 3),
                                      nir_imm_int(&b, 1),
                                      nir_imm_int(&b, 0));

   nir_def *lid = nir_load_local_invocation_index(&b);
   nir_def *base = nir_imm_int64(&b, UINT64_C(0x200000000));
   nir_def *lane_off = nir_u2u64(&b, nir_ishl_imm(&b, lid, 2));

   nir_def *vals[20];
   for (unsigned i = 0; i < 20; ++i) {
      nir_def *p = nir_iadd(&b, nir_iadd_imm(&b, base, 0x1000 + i * 128),
                            lane_off);
      vals[i] = nir_load_global(&b, 1, 32, p, .align_mul = 4);
   }

   nir_deref_instr *elem =
      nir_build_deref_array(&b, nir_build_deref_var(&b, sarr),
                            nir_iand_imm(&b, lid, 7));
   nir_def *old = nir_deref_atomic(&b, 64, &elem->def, nir_u2u64(&b, lid),
                                   .atomic_op = nir_atomic_op_iadd);

   nir_def *acc = nir_unpack_64_2x32_split_x(&b, old);
   for (unsigned i = 0; i < 20; ++i)
      acc = nir_ixor(&b, acc, vals[i]);

   nir_store_global(&b, acc,
                    nir_iadd(&b, nir_iadd_imm(&b, base, 0x8000), lane_off),
                    .align_mul = 4, .write_mask = 1);

   nir_push_if(&b, nir_ult_imm(&b, lid, 3));
   {
      nir_def *f = nir_u2f32(&b, acc);
      nir_def *v4 = nir_vec4(&b, f, nir_imm_float(&b, 0.0f),
                             nir_imm_float(&b, 0.0f), nir_imm_float(&b, 1.0f));
      nir_store_deref(&b,
                      nir_build_deref_array(&b, nir_build_deref_var(&b, pos),
                                            lid),
                      v4, 0xf);
   }
   nir_pop_if(&b, NULL);

   nir_push_if(&b, nir_ieq_imm(&b, lid, 0));
   {
      nir_store_deref(
         &b,
         nir_build_deref_array_imm(&b, nir_build_deref_var(&b, idx), 0),
         nir_imm_ivec3(&b, 0, 1, 2), 0x7);
   }
   nir_pop_if(&b, NULL);

   b.shader->info.writes_memory = true;
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   return b.shader;
}

static void
check_sw_mesh_shared_atomic64_case(enum agx_chip chip, bool expect_reg_cap)
{
   fake_code_next = 0;

   struct hk_instance *instance = calloc(1, sizeof(*instance));
   struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
   struct hk_device *dev = calloc(1, sizeof(*dev));
   CHECK(instance && pdev && dev);
   pdev->vk.instance = &instance->vk;
   pdev->dev.chip = chip;
   pdev->dev.params.num_clusters_total = 1;
   pdev->dev.params.num_cores_per_cluster = 10;
   pdev->dev.shader_base = UINT64_C(0x100000000);
   dev->vk.base.device = &dev->vk;
   dev->vk.physical = &pdev->vk;
   dev->vk.alloc = *vk_default_allocator();
   dev->vk.enabled_extensions.EXT_conservative_rasterization = true;
   dev->dev = pdev->dev;
   CHECK(hk_init_internal_shaders(&dev->prolog_epilog) == VK_SUCCESS);

   struct vk_shader_compile_info info = {
      .stage = MESA_SHADER_MESH,
      .next_stage_mask = VK_SHADER_STAGE_FRAGMENT_BIT,
      .flags = VK_SHADER_CREATE_NO_TASK_SHADER_BIT_EXT,
      .nir = build_sw_mesh_shared_atomic64_shader(),
      .robustness = &vk_robustness_disabled,
      .set_layout_count = 0,
      .set_layouts = NULL,
   };
   hk_device_shader_ops.preprocess_nir(&pdev->vk, info.nir, NULL);
   struct vk_features vk_feats = {0};
   struct vk_shader *vk_shader = NULL;
   VkResult res = hk_device_shader_ops.compile(
      &dev->vk, 1, &info, NULL, &vk_feats, &dev->vk.alloc, &vk_shader);
   CHECK(res == VK_SUCCESS && vk_shader != NULL);

   struct hk_api_shader *api_shader =
      container_of(vk_shader, struct hk_api_shader, vk);

   struct hk_shader *mesh_hw = &api_shader->variants[HK_MESH_VARIANT_MAIN];
   struct hk_shader *mesh_sw = hk_sw_mesh_variant(api_shader);
   CHECK(mesh_hw->compiled);
   CHECK(mesh_sw->compiled);
   CHECK(mesh_hw->info.uses_sw_atomic64);
   CHECK(mesh_hw->b.info.uses_sw_atomic64);
   CHECK(mesh_sw->info.uses_sw_atomic64);
   CHECK(mesh_sw->b.info.uses_sw_atomic64);
   if (expect_reg_cap) {
      CHECK(mesh_hw->b.info.nr_gprs <= 24u);
      CHECK(mesh_sw->b.info.nr_gprs <= 24u);
      CHECK(mesh_sw->b.info.scratch_size > 0u);
   } else {
      CHECK(mesh_sw->b.info.nr_gprs > 24u);
   }

   for (unsigned v = 0; v < HK_MESH_VARIANTS; ++v)
      clear_shader_fake_bos(&api_shader->variants[v]);
   hk_api_shader_destroy(&dev->vk, &api_shader->vk, &dev->vk.alloc);
   hk_destroy_internal_shaders(dev, &dev->prolog_epilog, true);
   free_fake_bos();
   free(dev);
   free(pdev);
   free(instance);
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();
   const enum agx_chip chips[] = {
      AGX_CHIP_G17P,
      AGX_CHIP_G17G,
      AGX_CHIP_G18G,
   };

   for (unsigned i = 0; i < ARRAY_SIZE(chips); ++i) {
      /* 32764 B leaves 4 B for an in-shared lock word: no root read needed. */
      check_case(chips[i], 32764u, false);
      /* 32765 B (align(32765, 4) + 4 > 32768) and 32768 B take the overflow
       * lock buffer path, which emits load_root_agx and must set
       * agx3_uses_root so compute launches publish the root uniform range. */
      check_case(chips[i], 32765u, true);
      check_case(chips[i], 32768u, true);
   }

   const enum agx_chip all_chips[] = {
      AGX_CHIP_G13G,
      AGX_CHIP_G15S,
      AGX_CHIP_G16G,
      AGX_CHIP_G17P,
      AGX_CHIP_G17S,
      AGX_CHIP_G18G,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(all_chips); ++i) {
      check_global_case(all_chips[i], MESA_SHADER_COMPUTE, false);
      check_global_case(all_chips[i], MESA_SHADER_COMPUTE, true);
      check_global_case(all_chips[i], MESA_SHADER_FRAGMENT, false);
      check_global_case(all_chips[i], MESA_SHADER_FRAGMENT, true);
   }

   check_gs_float64_case(AGX_CHIP_G13G);
   check_gs_float64_case(AGX_CHIP_G17P);
   check_gs_float64_case(AGX_CHIP_G17S);
   check_m5_sparse_bda_atomic64_case();
   check_sw_mesh_shared_atomic64_case(AGX_CHIP_G16G, true);
   check_sw_mesh_shared_atomic64_case(AGX_CHIP_G17P, true);
   check_sw_mesh_shared_atomic64_case(AGX_CHIP_G17S, false);

   glsl_type_singleton_decref();
   printf("hk_shared_atomic64_root: OK\n");
   return 0;
}
