/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * A vertex shader that loads the constants of its instance has a second
 * program for draws of one instance (hk_shader::single_instance_variant):
 * - which shaders want it, and that position keeps its value;
 * - what is left of the instance ID in it;
 * - that it is cheaper and interchangeable with the main program;
 * - that it survives serialization;
 * - which of the two a draw binds.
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

static struct fake_bo bos[256];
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

/* The decision, on lowered shaders. */

static nir_def *
load_at(nir_builder *b, nir_def *index)
{
   nir_def *address = nir_iadd_imm(
      b, nir_u2u64(b, nir_imul_imm(b, index, 64)), UINT64_C(0x100000000));
   return nir_load_global_constant(b, 4, 32, address, .align_mul = 16);
}

static void
store(nir_builder *b, gl_varying_slot slot, nir_def *value)
{
   nir_store_output(b, value, nir_imm_int(b, 0), .write_mask = 0xf,
                    .io_semantics = {.location = slot, .num_slots = 1},
                    .src_type = nir_type_float32);
}

enum decision {
   PER_VERTEX_PRODUCT, /* position = vertex * k + k: one rounding pattern */
   SPLIT_PRODUCT,      /* position = k * k + vertex: may fuse in one only */
   SPLIT_NEGATED,      /* the same behind a negation */
   SPLIT_EXACT,        /* the same, never fused */
   SPLIT_VARYING,      /* the same, but not in position */
   SPLIT_IN_BRANCH,    /* the same, deciding whether position is written */
   NO_LOAD,            /* only arithmetic on the instance ID */
   VERTEX_ADDRESS,     /* the load needs the vertex as well */
   WRITABLE_MEMORY,    /* the constant program may not load it */
   NO_INSTANCE,
   DECISIONS,
};

static nir_shader *
build_decision(enum decision mode)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "decision");
   nir_def *vertex = nir_load_vertex_id(&b);
   nir_def *instance = nir_load_instance_id(&b);
   nir_def *v = nir_replicate(&b, nir_u2f32(&b, vertex), 4);
   nir_def *k;

   switch (mode) {
   case NO_LOAD:
      k = nir_replicate(&b, nir_u2f32(&b, instance), 4);
      break;
   case VERTEX_ADDRESS:
      k = load_at(&b, nir_iadd(&b, instance, vertex));
      break;
   case WRITABLE_MEMORY:
      k = nir_load_global(&b, 4, 32, nir_u2u64(&b, instance),
                          .align_mul = 16);
      break;
   case NO_INSTANCE:
      k = load_at(&b, nir_imm_int(&b, 3));
      break;
   default:
      k = load_at(&b, instance);
      break;
   }

   nir_def *plain = nir_fadd(&b, nir_fmul(&b, v, k), k);
   if (mode == SPLIT_EXACT)
      b.fp_math_ctrl = nir_fp_exact;
   nir_def *product = nir_fmul(&b, k, k);
   if (mode == SPLIT_NEGATED)
      product = nir_fneg(&b, product);
   nir_def *split = nir_fadd(&b, product, v);
   b.fp_math_ctrl = nir_fp_fast_math;

   if (mode == SPLIT_IN_BRANCH) {
      nir_push_if(&b, nir_flt_imm(&b, nir_channel(&b, split, 0), 1.0f));
      store(&b, VARYING_SLOT_POS, plain);
      nir_push_else(&b, NULL);
      store(&b, VARYING_SLOT_POS, v);
      nir_pop_if(&b, NULL);
   } else {
      store(&b, VARYING_SLOT_POS,
            mode == SPLIT_PRODUCT || mode == SPLIT_NEGATED ||
                  mode == SPLIT_EXACT ? split : plain);
   }
   store(&b, VARYING_SLOT_VAR0, mode == SPLIT_VARYING ? split : k);
   nir_shader_gather_info(b.shader, b.impl);
   return b.shader;
}

static unsigned
count_instance_ids(nir_shader *nir)
{
   unsigned count = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(nir)) {
      nir_foreach_instr(instr, block)
         count += instr->type == nir_instr_type_intrinsic &&
                  nir_instr_as_intrinsic(instr)->intrinsic ==
                     nir_intrinsic_load_instance_id;
   }
   return count;
}

static void
check_decisions(void)
{
   static const struct {
      /* With position evaluated in source order, and with no such promise */
      bool ordered, unordered;
   } expect[DECISIONS] = {
      [PER_VERTEX_PRODUCT] = {true, false},
      [SPLIT_EXACT] = {true, true},
      [SPLIT_VARYING] = {true, false},
   };

   for (enum decision mode = 0; mode < DECISIONS; ++mode) {
      nir_shader *nir = build_decision(mode);
      const bool ordered = hk_nir_vs_wants_single_instance(nir, true);
      const bool unordered = hk_nir_vs_wants_single_instance(nir, false);
      if (ordered != expect[mode].ordered ||
          unordered != expect[mode].unordered) {
         fprintf(stderr, "decision %u: got %u %u\n", mode, ordered, unordered);
         abort();
      }

      /* Without the instance ID there is nothing left to want. */
      const bool reads =
         BITSET_TEST(nir->info.system_values_read, SYSTEM_VALUE_INSTANCE_ID);
      CHECK(hk_nir_vs_fold_single_instance(nir) == reads);
      nir_validate_shader(nir, "after folding the instance ID");
      CHECK(count_instance_ids(nir) == 0);
      CHECK(!BITSET_TEST(nir->info.system_values_read,
                         SYSTEM_VALUE_INSTANCE_ID));
      CHECK(!hk_nir_vs_fold_single_instance(nir));
      CHECK(!hk_nir_vs_wants_single_instance(nir, true));
      ralloc_free(nir);
   }
}

/* The programs. */

/* instanced: the matrix is that of the instance, not always the same one.
 * precise: as with GLSL's precise, position math is not to be changed. */
static struct hk_api_shader *
compile_vs(struct hk_device *dev, bool instanced, bool precise)
{
   struct hk_descriptor_set_layout *set = calloc(
      1, sizeof(*set) + sizeof(struct hk_descriptor_set_binding_layout));
   CHECK(set);
   set->vk.base.type = VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT;
   set->descriptor_generation = agx_chip_descriptor_generation(dev->dev.chip);
   set->native_sampler_indices = agx_chip_native_agx3(dev->dev.chip);
   set->binding_count = 1;
   set->binding[0] = (struct hk_descriptor_set_binding_layout){
      .type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
      .stage_flags = VK_SHADER_STAGE_VERTEX_BIT,
      .array_size = 1,
      .stride = sizeof(struct hk_buffer_address),
   };
   set->non_variable_descriptor_buffer_size = set->binding[0].stride;

   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "instance transform");
   b.shader->info.internal = false;
   nir_variable *pos = nir_variable_create(b.shader, nir_var_shader_out,
                                           glsl_vec4_type(), "position");
   pos->data.location = VARYING_SLOT_POS;
   nir_variable *normal = nir_variable_create(b.shader, nir_var_shader_out,
                                              glsl_vec4_type(), "normal");
   normal->data.location = VARYING_SLOT_VAR0;

   nir_def *resource = nir_vulkan_resource_index(
      &b, 4, 32, nir_imm_int(&b, 0),
      .desc_type = nir_descriptor_type_uniform_buffer,
      .resource_type = nir_resource_type_uniform_buffer);
   nir_def *buffer = nir_load_vulkan_descriptor(
      &b, 4, 32, resource, .desc_type = nir_descriptor_type_uniform_buffer);
   nir_deref_instr *constants = nir_build_deref_cast(
      &b, buffer, nir_var_mem_ubo, glsl_array_type(glsl_vec4_type(), 4096, 16),
      0);

   /* A model matrix of the instance, and a normal scaled by its columns. */
   nir_def *vertex = nir_load_vertex_id(&b);
   nir_def *first = nir_imul_imm(
      &b, instanced ? nir_load_instance_id(&b) : nir_imm_int(&b, 1), 4);
   nir_def *sum = NULL, *n = NULL;
   for (unsigned i = 0; i < 4; ++i) {
      nir_def *column = nir_load_deref(
         &b, nir_build_deref_array(&b, constants, nir_iadd_imm(&b, first, i)));
      nir_def *x = nir_u2f32(&b, nir_ubfe_imm(&b, vertex, i * 4, 4));
      b.fp_math_ctrl = precise ? nir_fp_exact : nir_fp_fast_math;
      nir_def *term = nir_fmul(&b, column, nir_replicate(&b, x, 4));
      sum = sum ? nir_fadd(&b, sum, term) : term;
      b.fp_math_ctrl = nir_fp_fast_math;
      nir_def *scale = nir_frcp(&b, nir_fsqrt(&b, nir_fdot4(&b, column, column)));
      nir_def *part = nir_fmul(&b, term, nir_replicate(&b, scale, 4));
      n = n ? nir_fadd(&b, n, part) : part;
   }
   nir_store_var(&b, pos, sum, 0xf);
   nir_store_var(&b, normal, n, 0xf);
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
   free(set);
   return api;
}

/* The variant is the same shader to everything but the program itself. */
static void
check_variant(const struct hk_shader *hw)
{
   const struct hk_shader *one = hw->single_instance_variant;
   CHECK(one && hw->info.vs.has_single_instance_variant);
   CHECK(!one->single_instance_variant);
   CHECK(!one->info.vs.has_single_instance_variant);
   CHECK(one->compiled && one->info.stage == MESA_SHADER_VERTEX);

   const struct agx_shader_info *m = &hw->b.info, *v = &one->b.info;
   CHECK(v->stats.instrs <= m->stats.instrs);
   CHECK(v->device_loads <= m->device_loads);
   CHECK(v->stats.threads >= m->stats.threads);
   CHECK(v->stats.instrs < m->stats.instrs || v->device_loads < m->device_loads);

   CHECK(!memcmp(&one->info.uvs, &hw->info.uvs, sizeof(hw->info.uvs)));
   CHECK(v->outputs == m->outputs);
   CHECK(hk_shader_root_size(one) <= hk_shader_root_size(hw));
   CHECK(one->info.reads_external_memory == hw->info.reads_external_memory);
   CHECK(one->info.reads_ubo == hw->info.reads_ubo);
}

static struct hk_api_shader *
round_trip(struct hk_device *dev, struct hk_api_shader *api)
{
   struct blob blob, again;
   blob_init(&blob);
   CHECK(api->vk.ops->serialize(&dev->vk, &api->vk, &blob));
   CHECK(!blob.out_of_memory);

   struct blob_reader reader;
   struct vk_shader *loaded = NULL;
   blob_reader_init(&reader, blob.data, blob.size);
   CHECK(hk_device_shader_ops.deserialize(
            &dev->vk, &reader, hk_shader_binary_version(dev->dev.chip),
            &dev->vk.alloc, &loaded) == VK_SUCCESS);

   blob_init(&again);
   CHECK(loaded->ops->serialize(&dev->vk, loaded, &again));
   CHECK(again.size == blob.size && !memcmp(again.data, blob.data, blob.size));
   blob_finish(&again);

   /* A binary that ends early is refused. */
   for (unsigned eighths = 1; eighths < 8; ++eighths) {
      struct vk_shader *broken = NULL;
      blob_reader_init(&reader, blob.data, blob.size * eighths / 8);
      CHECK(hk_device_shader_ops.deserialize(
               &dev->vk, &reader, hk_shader_binary_version(dev->dev.chip),
               &dev->vk.alloc, &broken) != VK_SUCCESS);
   }
   blob_finish(&blob);
   return container_of(loaded, struct hk_api_shader, vk);
}

static void
check_binding(struct hk_api_shader *api, struct hk_api_shader *plain)
{
   struct hk_graphics_state *gfx = calloc(1, sizeof(*gfx));
   CHECK(gfx);
   struct hk_shader *hw = &api->variants[HK_VS_VARIANT_HW];
   struct hk_shader *one = hw->single_instance_variant;
   const uint32_t vs_bit = BITFIELD_BIT(MESA_SHADER_VERTEX);

   gfx->shaders[MESA_SHADER_VERTEX] = api;
   CHECK(hk_bound_hw_vs(gfx) == hw && hk_bound_sw_vs(gfx) == hw);

   /* A draw of one instance changes the program, the next one keeps it. */
   hk_set_single_instance_vs(gfx, true);
   CHECK(hk_bound_hw_vs(gfx) == (one ? one : hw));
   CHECK(hk_bound_sw_vs(gfx) == hk_bound_hw_vs(gfx));
   CHECK(gfx->shaders_dirty == (one ? vs_bit : 0));
   gfx->shaders_dirty = 0;
   hk_set_single_instance_vs(gfx, true);
   CHECK(gfx->shaders_dirty == 0);

   hk_set_single_instance_vs(gfx, false);
   CHECK(hk_bound_hw_vs(gfx) == hw && hk_bound_sw_vs(gfx) == hw);
   CHECK(gfx->shaders_dirty == (one ? vs_bit : 0));
   gfx->shaders_dirty = 0;

   /* A shader with one program is not linked again. */
   gfx->shaders[MESA_SHADER_VERTEX] = plain;
   hk_set_single_instance_vs(gfx, true);
   CHECK(gfx->shaders_dirty == 0);
   CHECK(hk_bound_hw_vs(gfx) == &plain->variants[HK_VS_VARIANT_HW]);

   /* No vertex shader, as with mesh shaders. */
   gfx->shaders[MESA_SHADER_VERTEX] = NULL;
   hk_set_single_instance_vs(gfx, false);
   hk_set_single_instance_vs(gfx, true);
   CHECK(gfx->shaders_dirty == 0);
   free(gfx);
}

static void
check_chip(enum agx_chip chip, bool precise, bool expect_variant)
{
   current_chip = chip;
   struct hk_instance *instance = calloc(1, sizeof(*instance));
   struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
   struct hk_device *dev = calloc(1, sizeof(*dev));
   CHECK(instance && pdev && dev);
   /* Refused binaries are logged. */
   list_inithead(&instance->vk.debug_report.callbacks);
   list_inithead(&instance->vk.debug_utils.callbacks);
   pdev->vk.instance = &instance->vk;
   pdev->dev.chip = chip;
   pdev->dev.params.num_clusters_total = 1;
   pdev->dev.params.num_cores_per_cluster = 10;
   pdev->dev.shader_base = UINT64_C(0x100000000);
   dev->vk.base.device = &dev->vk;
   dev->vk.physical = &pdev->vk;
   dev->vk.alloc = *vk_default_allocator();
   dev->dev = pdev->dev;
   CHECK(hk_init_internal_shaders(&dev->prolog_epilog) == VK_SUCCESS);

   struct hk_api_shader *plain = compile_vs(dev, false, precise);
   CHECK(!plain->variants[HK_VS_VARIANT_HW].single_instance_variant);

   struct hk_api_shader *api = compile_vs(dev, true, precise);
   const struct hk_shader *hw = &api->variants[HK_VS_VARIANT_HW];
   const struct hk_shader *one = hw->single_instance_variant;
   if (one) {
      printf("chip %d%s: %u -> %u instructions, %u -> %u loads\n", chip,
             precise ? " precise" : "",
             hw->b.info.stats.instrs, one->b.info.stats.instrs,
             hw->b.info.device_loads, one->b.info.device_loads);
      check_variant(hw);
   } else {
      printf("chip %d%s: one program\n", chip, precise ? " precise" : "");
   }
   CHECK(!!one == expect_variant);
   check_binding(api, plain);

   struct hk_api_shader *loaded = round_trip(dev, api);
   const struct hk_shader *loaded_hw = &loaded->variants[HK_VS_VARIANT_HW];
   CHECK(!!loaded_hw->single_instance_variant == !!one);
   if (one) {
      const struct hk_shader *loaded_one = loaded_hw->single_instance_variant;
      check_variant(loaded_hw);
      CHECK(loaded_one->code_size == one->code_size &&
            !memcmp(loaded_one->code_ptr, one->code_ptr, one->code_size));
   }
   check_binding(loaded, plain);

   hk_api_shader_destroy(&dev->vk, &loaded->vk, &dev->vk.alloc);
   hk_api_shader_destroy(&dev->vk, &api->vk, &dev->vk.alloc);
   hk_api_shader_destroy(&dev->vk, &plain->vk, &dev->vk.alloc);
   hk_destroy_internal_shaders(dev, &dev->prolog_epilog, true);
   while (bo_count)
      free(bos[--bo_count].bo._map);
   free(dev);
   free(pdev);
   free(instance);
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();
   check_decisions();

   /* AGX2 may reorder position math that is not precise. */
   check_chip(AGX_CHIP_G13G, false, false);
   check_chip(AGX_CHIP_G13G, true, true);
   for (unsigned precise = 0; precise < 2; ++precise) {
      check_chip(AGX_CHIP_G16G, precise, true);
      check_chip(AGX_CHIP_G17P, precise, true);
      check_chip(AGX_CHIP_G17S, precise, true);
   }

   glsl_type_singleton_decref();
   printf("hk_single_instance_vs: all checks passed\n");
   return 0;
}
