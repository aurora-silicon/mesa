/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include "hk_device.h"
#include "hk_native_descriptor.h"
#include "hk_shader.h"
#include "compiler/glsl_types.h"
#include "nir_builder.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(cond)                                                          \
   do {                                                                      \
      if (!(cond)) {                                                         \
         fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #cond);          \
         exit(1);                                                            \
      }                                                                      \
   } while (0)

static struct hk_device dev;

static void
set_device(enum agx_chip chip, unsigned clusters)
{
   memset(&dev, 0, sizeof(dev));
   dev.dev.chip = chip;
   dev.dev.params.num_clusters_total = clusters;
}

static bool
run_pass(nir_shader *nir)
{
   return hk_nir_opt_dead_tex_fences(nir, &dev);
}

static unsigned
count_fences(nir_shader *nir, nir_intrinsic_op op)
{
   unsigned count = 0;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic == op)
               count++;
         }
      }
   }
   return count;
}

static void
emit_tex_read(nir_builder *b)
{
   nir_tex_instr *tex = nir_tex_instr_create(b->shader, 1);
   tex->op = nir_texop_txf;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->dest_type = nir_type_uint32;
   tex->coord_components = 2;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, nir_imm_ivec2(b, 0, 0));
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(b, &tex->instr);
   nir_store_global(b, &tex->def, nir_imm_int64(b, 0x8000), .align_mul = 16,
                    .write_mask = 0xf);
}

static void
test_dead_tail_fences(void)
{
   static const nir_shader_compiler_options options = {0};
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &options,
                                                  "dead-tail-fences");
   /* A texture read BEFORE the fences does not keep trailing fences alive. */
   emit_tex_read(&b);
   nir_global_atomic(&b, 32, nir_imm_int64(&b, 0x4000), nir_imm_int(&b, 1),
                     .atomic_op = nir_atomic_op_iadd);
   nir_fence_mem_to_tex_agx(&b);
   nir_bindless_image_store(&b, nir_imm_int64(&b, 0),
                            nir_imm_ivec4(&b, 0, 0, 0, 0), nir_imm_int(&b, 0),
                            nir_imm_ivec4(&b, 1, 2, 3, 4), nir_imm_int(&b, 0),
                            .image_dim = GLSL_SAMPLER_DIM_2D,
                            .format = PIPE_FORMAT_R32G32B32A32_UINT,
                            .src_type = nir_type_uint32);
   nir_fence_pbe_to_tex_agx(&b);

   nir_validate_shader(b.shader, "before dead-tail");
   CHECK(run_pass(b.shader));
   nir_validate_shader(b.shader, "after dead-tail");
   /* mem-to-tex is kept because bindless_image_store follows it; trailing
    * pbe-to-tex has no consumer and is dropped. */
   CHECK(count_fences(b.shader, nir_intrinsic_fence_mem_to_tex_agx) == 1);
   CHECK(count_fences(b.shader, nir_intrinsic_fence_pbe_to_tex_agx) == 0);
   ralloc_free(b.shader);

   /* Pure trailing mem-to-tex after global atomic with no later image/tex op
    * is dropped, even when a descriptor load (load_from_texture_handle_agx)
    * follows it. */
   b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &options,
                                      "dead-tail-mem");
   emit_tex_read(&b);
   nir_global_atomic(&b, 32, nir_imm_int64(&b, 0x4000), nir_imm_int(&b, 1),
                     .atomic_op = nir_atomic_op_iadd);
   nir_fence_mem_to_tex_agx(&b);
   nir_def *desc = nir_load_from_texture_handle_agx(&b, nir_imm_int(&b, 0));
   nir_store_global(&b, desc, nir_imm_int64(&b, 0x9000), .align_mul = 8,
                    .write_mask = 0x1);
   CHECK(run_pass(b.shader));
   nir_validate_shader(b.shader, "after dead-tail-mem");
   CHECK(count_fences(b.shader, nir_intrinsic_fence_mem_to_tex_agx) == 0);
   ralloc_free(b.shader);
}

static void
test_pbe_before_global_atomic_kept(void)
{
   static const nir_shader_compiler_options options = {0};
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &options,
                                                  "pbe-before-atomic");
   nir_bindless_image_store(&b, nir_imm_int64(&b, 0),
                            nir_imm_ivec4(&b, 0, 0, 0, 0), nir_imm_int(&b, 0),
                            nir_imm_ivec4(&b, 1, 2, 3, 4), nir_imm_int(&b, 0),
                            .image_dim = GLSL_SAMPLER_DIM_2D,
                            .format = PIPE_FORMAT_R32G32B32A32_UINT,
                            .src_type = nir_type_uint32);
   nir_fence_pbe_to_tex_agx(&b);
   nir_global_atomic(&b, 32, nir_imm_int64(&b, 0x4000), nir_imm_int(&b, 1),
                     .atomic_op = nir_atomic_op_iadd);
   nir_fence_mem_to_tex_agx(&b);

   CHECK(run_pass(b.shader));
   nir_validate_shader(b.shader, "after pbe-before-atomic");
   /* pbe-to-tex must stay before global_atomic; trailing mem-to-tex drops. */
   CHECK(count_fences(b.shader, nir_intrinsic_fence_pbe_to_tex_agx) == 1);
   CHECK(count_fences(b.shader, nir_intrinsic_fence_mem_to_tex_agx) == 0);
   ralloc_free(b.shader);
}

static void
test_live_consumers_and_barrier(void)
{
   static const nir_shader_compiler_options options = {0};

   /* Barrier keeps both fences alive. */
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &options,
                                                  "barrier-keeps");
   nir_fence_mem_to_tex_agx(&b);
   nir_fence_pbe_to_tex_agx(&b);
   nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
               .memory_scope = SCOPE_WORKGROUP,
               .memory_semantics = NIR_MEMORY_ACQ_REL,
               .memory_modes = nir_var_image);
   CHECK(!run_pass(b.shader));
   CHECK(count_fences(b.shader, nir_intrinsic_fence_mem_to_tex_agx) == 1);
   CHECK(count_fences(b.shader, nir_intrinsic_fence_pbe_to_tex_agx) == 1);
   ralloc_free(b.shader);

   /* Loop back-edge from fence to tex read at loop header keeps fence alive. */
   b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &options,
                                      "loop-backedge");
   nir_def *cond = nir_ine_imm(
      &b,
      nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0), .base = 0,
                             .range = 4),
      0);
   nir_loop *loop = nir_push_loop(&b);
   emit_tex_read(&b);
   nir_fence_mem_to_tex_agx(&b);
   nir_break_if(&b, cond);
   nir_pop_loop(&b, loop);
   nir_fence_mem_to_tex_agx(&b);

   CHECK(run_pass(b.shader));
   nir_validate_shader(b.shader, "after loop-backedge");
   /* Inside-loop fence reaches header tex via back-edge; post-loop tail drops. */
   CHECK(count_fences(b.shader, nir_intrinsic_fence_mem_to_tex_agx) == 1);
   ralloc_free(b.shader);

   /* Branch fence with post-merge tex read stays; without one, drops. */
   for (unsigned with_tex = 0; with_tex < 2; with_tex++) {
      b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &options,
                                         "if-merge");
      nir_def *c = nir_ine_imm(
         &b,
         nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0), .base = 0,
                                .range = 4),
         0);
      nir_push_if(&b, c);
      nir_fence_mem_to_tex_agx(&b);
      nir_pop_if(&b, NULL);
      if (with_tex)
         emit_tex_read(&b);

      bool changed = run_pass(b.shader);
      nir_validate_shader(b.shader, "after if-merge");
      CHECK(changed == !with_tex);
      CHECK(count_fences(b.shader, nir_intrinsic_fence_mem_to_tex_agx) ==
            with_tex);
      ralloc_free(b.shader);
   }
}

static void
test_interlock_callee_and_global_consumers(void)
{
   static const nir_shader_compiler_options options = {0};

   /* Fragment shader interlock releases the pixel class at shader exit, so
    * tail fences inside an interlock shader must remain. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                     &options, "fs-interlock");
      b.shader->info.fs.sample_interlock_ordered = true;
      nir_begin_invocation_interlock(&b);
      nir_fence_pbe_to_tex_agx(&b);
      nir_fence_mem_to_tex_agx(&b);
      nir_end_invocation_interlock(&b);
      nir_fence_pbe_to_tex_agx(&b);

      CHECK(!run_pass(b.shader));
      nir_validate_shader(b.shader, "after fs-interlock");
      CHECK(count_fences(b.shader, nir_intrinsic_fence_pbe_to_tex_agx) == 2);
      CHECK(count_fences(b.shader, nir_intrinsic_fence_mem_to_tex_agx) == 1);
      ralloc_free(b.shader);
   }

   /* Non-entrypoint callees must keep tail fences because the caller may read
    * a texture after return. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &options, "callee-tail");
      nir_function *callee = nir_function_create(b.shader, "helper");
      nir_function_impl *callee_impl = nir_function_impl_create(callee);
      nir_builder cb = nir_builder_at(nir_before_impl(callee_impl));
      nir_fence_mem_to_tex_agx(&cb);
      nir_fence_pbe_to_tex_agx(&cb);

      nir_call_instr *call = nir_call_instr_create(b.shader, callee);
      nir_builder_instr_insert(&b, &call->instr);
      emit_tex_read(&b);

      CHECK(!run_pass(b.shader));
      nir_validate_shader(b.shader, "after callee-tail");
      unsigned callee_fences = 0;
      nir_foreach_block(block, callee_impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic) {
               nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
               if (op == nir_intrinsic_fence_mem_to_tex_agx ||
                   op == nir_intrinsic_fence_pbe_to_tex_agx)
                  callee_fences++;
            }
         }
      }
      CHECK(callee_fences == 2);
      ralloc_free(b.shader);
   }

   /* Bounded global loads and SSBO loads keep fence_pbe_to_tex_agx alive. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &options, "bounded-load");
      nir_fence_pbe_to_tex_agx(&b);
      nir_load_global_bounded(&b, 1, 32, nir_imm_int64(&b, 0x4000),
                              nir_imm_int(&b, 0), nir_imm_int(&b, 16),
                              .align_mul = 4);
      nir_fence_pbe_to_tex_agx(&b);
      nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
                    .align_mul = 4);
      nir_fence_pbe_to_tex_agx(&b);

      CHECK(run_pass(b.shader));
      nir_validate_shader(b.shader, "after bounded-load");
      CHECK(count_fences(b.shader, nir_intrinsic_fence_pbe_to_tex_agx) == 2);
      ralloc_free(b.shader);
   }

   /* Consecutive PBE stores must keep the intervening fence_pbe_to_tex_agx
    * alive (separate completion slots on AGX3B/AGX3C) while dropping the
    * trailing fence after the final store. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &options, "consecutive-pbe");
      nir_def *coord = nir_imm_ivec4(&b, 0, 0, 0, 0);
      nir_def *val1 = nir_imm_ivec4(&b, 1, 2, 3, 4);
      nir_def *val2 = nir_imm_ivec4(&b, 5, 6, 7, 8);
      nir_bindless_image_store(&b, nir_imm_int(&b, 0), coord, nir_imm_int(&b, 0),
                               val1, nir_imm_int(&b, 0),
                               .image_dim = GLSL_SAMPLER_DIM_2D,
                               .format = PIPE_FORMAT_R32G32B32A32_UINT,
                               .src_type = nir_type_uint32);
      nir_fence_pbe_to_tex_agx(&b);
      nir_bindless_image_store(&b, nir_imm_int(&b, 0), coord, nir_imm_int(&b, 0),
                               val2, nir_imm_int(&b, 0),
                               .image_dim = GLSL_SAMPLER_DIM_2D,
                               .format = PIPE_FORMAT_R32G32B32A32_UINT,
                               .src_type = nir_type_uint32);
      nir_fence_pbe_to_tex_agx(&b);

      CHECK(run_pass(b.shader));
      nir_validate_shader(b.shader, "after consecutive-pbe");
      CHECK(count_fences(b.shader, nir_intrinsic_fence_pbe_to_tex_agx) == 1);
      ralloc_free(b.shader);
   }
}

/* A shader's last fences go only where the command stream orders image writes
 * before the next dispatch or render pass. Elsewhere all of them stay: the
 * next dispatch reads the image through the texture cache with nothing but
 * this fence between the two. */
static void
test_tail_fences_follow_stream_flush(void)
{
   static const nir_shader_compiler_options options = {0};
   static const struct {
      enum agx_chip chip;
      unsigned clusters;
      bool stream_orders;
   } cases[] = {
      {AGX_CHIP_G13G, 1, true},
      {AGX_CHIP_G14G, 1, true},
      {AGX_CHIP_G15G, 1, true},
      {AGX_CHIP_G15S, 2, true},
      {AGX_CHIP_G15C, 4, true},
      {AGX_CHIP_G16G, 1, true},
      {AGX_CHIP_G17P, 1, true},
      {AGX_CHIP_G17P, 2, true},
      {AGX_CHIP_G17G, 1, true},
      {AGX_CHIP_G17S, 2, true},
      {AGX_CHIP_G17C, 4, true},
      {AGX_CHIP_G17D, 8, true},
      /* Multi-cluster AGX2: not shown to order PBE stores. */
      {AGX_CHIP_G13X, 2, false},
      {AGX_CHIP_G13X, 4, false},
      {AGX_CHIP_G13X, 8, false},
      {AGX_CHIP_G14X, 2, false},
      {AGX_CHIP_G14X, 4, false},
      {AGX_CHIP_G14X, 8, false},
      /* Standalone strong CDM flush verified on G18G. */
      {AGX_CHIP_G18G, 1, true},
      {AGX_CHIP_G18G, 2, true},
   };

   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      const bool drops = cases[i].stream_orders;
      set_device(cases[i].chip, cases[i].clusters);
      CHECK(hk_cdm_flush_orders_image_writes(&dev) == drops);

      /* Read-write image: sampled, then written by an atomic or a PBE store.
       * The first fence has a later consumer, the last ones have none. */
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &options, "stream-flush-compute");
      emit_tex_read(&b);
      nir_bindless_image_store(
         &b, nir_imm_int64(&b, 0), nir_imm_ivec4(&b, 0, 0, 0, 0),
         nir_imm_int(&b, 0), nir_imm_ivec4(&b, 1, 2, 3, 4), nir_imm_int(&b, 0),
         .image_dim = GLSL_SAMPLER_DIM_2D,
         .format = PIPE_FORMAT_R32G32B32A32_UINT, .src_type = nir_type_uint32);
      nir_fence_pbe_to_tex_agx(&b);
      nir_global_atomic(&b, 32, nir_imm_int64(&b, 0x4000), nir_imm_int(&b, 1),
                        .atomic_op = nir_atomic_op_iadd);
      nir_fence_mem_to_tex_agx(&b);
      nir_fence_pbe_to_tex_agx(&b);

      CHECK(run_pass(b.shader) == drops);
      nir_validate_shader(b.shader, "after stream-flush-compute");
      CHECK(count_fences(b.shader, nir_intrinsic_fence_pbe_to_tex_agx) ==
            (drops ? 1 : 2));
      CHECK(count_fences(b.shader, nir_intrinsic_fence_mem_to_tex_agx) ==
            (drops ? 0 : 1));
      ralloc_free(b.shader);

      /* A fence on one path only, in a stage that feeds a later draw. */
      b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &options,
                                         "stream-flush-fragment");
      nir_def *cond =
         nir_ine_imm(&b,
                     nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0),
                                            .base = 0, .range = 4),
                     0);
      nir_push_if(&b, cond);
      nir_fence_mem_to_tex_agx(&b);
      nir_pop_if(&b, NULL);

      CHECK(run_pass(b.shader) == drops);
      nir_validate_shader(b.shader, "after stream-flush-fragment");
      CHECK(count_fences(b.shader, nir_intrinsic_fence_mem_to_tex_agx) ==
            (drops ? 0 : 1));
      ralloc_free(b.shader);
   }
}

static void
emit_bindless_store(nir_builder *b, unsigned set, uint32_t off,
                    enum gl_access_qualifier access,
                    enum glsl_sampler_dim dim)
{
   nir_def *handle = nir_bindless_image_agx(b, nir_imm_int(b, off),
                                            .desc_set = set);
   nir_bindless_image_store(b, handle, nir_imm_ivec4(b, 0, 0, 0, 0),
                            nir_imm_int(b, 0), nir_imm_ivec4(b, 1, 2, 3, 4),
                            nir_imm_int(b, 0), .image_dim = dim,
                            .format = PIPE_FORMAT_R32G32B32A32_UINT,
                            .access = access, .src_type = nir_type_uint32);
}

static void
emit_bindless_load(nir_builder *b, unsigned set, nir_def *off)
{
   nir_def *handle = nir_bindless_image_agx(b, off, .desc_set = set);
   nir_def *v = nir_bindless_image_load(
      b, 4, 32, handle, nir_imm_ivec4(b, 0, 0, 0, 0), nir_imm_int(b, 0),
      nir_imm_int(b, 0), .image_dim = GLSL_SAMPLER_DIM_2D,
      .format = PIPE_FORMAT_R32G32B32A32_UINT, .dest_type = nir_type_uint32);
   nir_store_global(b, v, nir_imm_int64(b, 0x8000), .align_mul = 16,
                    .write_mask = 0xf);
}

static void
emit_bindless_tex(nir_builder *b, unsigned set, nir_def *off, bool sampled_txl)
{
   nir_def *tex_h = nir_bindless_image_agx(b, off, .desc_set = set);
   nir_tex_instr *tex = nir_tex_instr_create(b->shader, sampled_txl ? 4 : 2);
   tex->op = sampled_txl ? nir_texop_txl : nir_texop_txf;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->dest_type = sampled_txl ? nir_type_float32 : nir_type_uint32;
   tex->coord_components = 2;
   tex->src[0] = nir_tex_src_for_ssa(
      nir_tex_src_coord,
      sampled_txl ? nir_imm_vec2(b, 0.5f, 0.5f) : nir_imm_ivec2(b, 0, 0));
   tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, tex_h);
   if (sampled_txl) {
      tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float(b, 0.0f));
      tex->src[3] = nir_tex_src_for_ssa(
         nir_tex_src_sampler_handle,
         nir_bindless_sampler_agx(b, nir_imm_int(b, 0),
                                  nir_imm_intN_t(b, 0, 16), .desc_set = set));
   }
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(b, &tex->instr);
   nir_store_global(b, &tex->def, nir_imm_int64(b, 0x8040), .align_mul = 16,
                    .write_mask = 0xf);
}

static void
test_restrict_disjoint_pbe_fences_pruned(void)
{
   static const nir_shader_compiler_options options = {0};
   const struct hk_storage_image_descriptor_layout native =
      hk_storage_image_descriptor_layout(
         agx_chip_descriptor_generation(dev.dev.chip));
   const enum gl_access_qualifier wo_restrict =
      ACCESS_RESTRICT | ACCESS_NON_READABLE;

   /* 8 disjoint writeonly restrict bindless image2D stores -> 0 fences. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &options, "restrict-8-disjoint-stores");
      for (unsigned i = 0; i < 8; ++i) {
         emit_bindless_store(&b, 0, i * native.stride + native.pbe, wo_restrict,
                             GLSL_SAMPLER_DIM_2D);
         nir_fence_pbe_to_tex_agx(&b);
      }
      CHECK(run_pass(b.shader));
      nir_validate_shader(b.shader, "after restrict-8-disjoint-stores");
      CHECK(count_fences(b.shader, nir_intrinsic_fence_pbe_to_tex_agx) == 0);
      ralloc_free(b.shader);
   }

   /* ACCESS_RESTRICT store followed only by non-aliasing buffer loads/stores/
    * atomics, sampled txl, and shared-only barrier -> 0 fences. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &options, "restrict-non-aliasing-buffers");
      emit_bindless_store(&b, 0, native.pbe, ACCESS_RESTRICT,
                          GLSL_SAMPLER_DIM_2D);
      nir_fence_pbe_to_tex_agx(&b);
      nir_def *buf = nir_imm_int64(&b, 0x10000);
      nir_def *v0 = nir_load_agx(&b, 1, 32, buf, nir_imm_int(&b, 0),
                                 .format = PIPE_FORMAT_R32_UINT);
      nir_def *v1 = nir_load_constant_agx(&b, 1, 32, buf, nir_imm_int(&b, 4),
                                          .format = PIPE_FORMAT_R32_UINT);
      nir_def *v2 = nir_load_global_constant(&b, 1, 32, buf, .align_mul = 4);
      nir_def *v3 = nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 0),
                                  nir_imm_int(&b, 0), .align_mul = 4);
      nir_def *sum = nir_iadd(&b, nir_iadd(&b, v0, v1), nir_iadd(&b, v2, v3));
      nir_store_agx(&b, sum, buf, nir_imm_int(&b, 8),
                    .format = PIPE_FORMAT_R32_UINT);
      nir_global_atomic(&b, 32, buf, sum, .atomic_op = nir_atomic_op_iadd);
      emit_bindless_tex(&b, 0, nir_imm_int(&b, 0), true);
      nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                  .memory_scope = SCOPE_WORKGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_mem_shared);

      CHECK(run_pass(b.shader));
      nir_validate_shader(b.shader, "after restrict-non-aliasing-buffers");
      CHECK(count_fences(b.shader, nir_intrinsic_fence_pbe_to_tex_agx) == 0);
      ralloc_free(b.shader);
   }

   /* ACCESS_RESTRICT store(slot 0) + bindless_image_load(slot 1) +
    * txf(slot 1) + dynamic bindless_image_load in different desc_set -> 0. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &options, "restrict-disjoint-reads");
      emit_bindless_store(&b, 0, native.pbe, ACCESS_RESTRICT,
                          GLSL_SAMPLER_DIM_2D);
      nir_fence_pbe_to_tex_agx(&b);
      emit_bindless_load(&b, 0,
                         nir_imm_int(&b, native.stride + native.texture));
      emit_bindless_tex(&b, 0, nir_imm_int(&b, native.stride + native.texture),
                        false);
      nir_def *dyn_off = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0),
                                                .base = 0, .range = 4);
      emit_bindless_load(&b, 1, dyn_off);

      CHECK(run_pass(b.shader));
      nir_validate_shader(b.shader, "after restrict-disjoint-reads");
      CHECK(count_fences(b.shader, nir_intrinsic_fence_pbe_to_tex_agx) == 0);
      ralloc_free(b.shader);
   }

   /* Coalesce 3 disjoint ACCESS_RESTRICT stores before reading all 3 -> 1 fence. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &options, "restrict-coalesce-3");
      for (unsigned i = 0; i < 3; ++i) {
         emit_bindless_store(&b, 0, i * native.stride + native.pbe,
                             ACCESS_RESTRICT, GLSL_SAMPLER_DIM_2D);
         nir_fence_pbe_to_tex_agx(&b);
      }
      for (unsigned i = 0; i < 3; ++i)
         emit_bindless_load(&b, 0,
                            nir_imm_int(&b, i * native.stride + native.texture));

      CHECK(run_pass(b.shader));
      nir_validate_shader(b.shader, "after restrict-coalesce-3");
      CHECK(count_fences(b.shader, nir_intrinsic_fence_pbe_to_tex_agx) == 1);
      ralloc_free(b.shader);
   }

   /* store(A); F1; store(B); F2; load(A) -> exactly 1 fence survives between
    * store(A) and load(A) (two fences never mutually cancel each other). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &options, "restrict-no-mutual-cancel");
      emit_bindless_store(&b, 0, 0 * native.stride + native.pbe,
                          ACCESS_RESTRICT, GLSL_SAMPLER_DIM_2D);
      nir_fence_pbe_to_tex_agx(&b);
      emit_bindless_store(&b, 0, 1 * native.stride + native.pbe,
                          ACCESS_RESTRICT, GLSL_SAMPLER_DIM_2D);
      nir_fence_pbe_to_tex_agx(&b);
      emit_bindless_load(&b, 0,
                         nir_imm_int(&b, 0 * native.stride + native.texture));

      CHECK(run_pass(b.shader));
      nir_validate_shader(b.shader, "after restrict-no-mutual-cancel");
      CHECK(count_fences(b.shader, nir_intrinsic_fence_pbe_to_tex_agx) == 1);
      ralloc_free(b.shader);
   }

   /* Loop coalescing: read A & B, then store A; F1; store B; F2 -> 1 fence. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &options, "restrict-loop-coalesce");
      nir_def *cond = nir_ine_imm(
         &b,
         nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0), .base = 0,
                                .range = 4),
         0);
      nir_loop *loop = nir_push_loop(&b);
      emit_bindless_load(&b, 0,
                         nir_imm_int(&b, 0 * native.stride + native.texture));
      emit_bindless_load(&b, 0,
                         nir_imm_int(&b, 1 * native.stride + native.texture));
      emit_bindless_store(&b, 0, 0 * native.stride + native.pbe,
                          ACCESS_RESTRICT, GLSL_SAMPLER_DIM_2D);
      nir_fence_pbe_to_tex_agx(&b);
      emit_bindless_store(&b, 0, 1 * native.stride + native.pbe,
                          ACCESS_RESTRICT, GLSL_SAMPLER_DIM_2D);
      nir_fence_pbe_to_tex_agx(&b);
      nir_break_if(&b, cond);
      nir_pop_loop(&b, loop);

      CHECK(run_pass(b.shader));
      nir_validate_shader(b.shader, "after restrict-loop-coalesce");
      CHECK(count_fences(b.shader, nir_intrinsic_fence_pbe_to_tex_agx) == 1);
      ralloc_free(b.shader);
   }
}

static void
test_pbe_fences_kept_when_aliasing_possible(void)
{
   static const nir_shader_compiler_options options = {0};
   const struct hk_storage_image_descriptor_layout native =
      hk_storage_image_descriptor_layout(
         agx_chip_descriptor_generation(dev.dev.chip));

   /* Same-image ACCESS_RESTRICT store(pbe) -> bindless_image_load(tex) keeps fence. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &options, "same-image-load-keeps");
      emit_bindless_store(&b, 0, native.stride + native.pbe, ACCESS_RESTRICT,
                          GLSL_SAMPLER_DIM_2D);
      nir_fence_pbe_to_tex_agx(&b);
      emit_bindless_load(&b, 0,
                         nir_imm_int(&b, native.stride + native.texture));
      CHECK(!run_pass(b.shader));
      CHECK(count_fences(b.shader, nir_intrinsic_fence_pbe_to_tex_agx) == 1);
      ralloc_free(b.shader);
   }

   /* Same-image ACCESS_RESTRICT store(pbe) -> txf(tex) keeps fence. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &options, "same-image-txf-keeps");
      emit_bindless_store(&b, 0, native.stride + native.pbe, ACCESS_RESTRICT,
                          GLSL_SAMPLER_DIM_2D);
      nir_fence_pbe_to_tex_agx(&b);
      emit_bindless_tex(&b, 0, nir_imm_int(&b, native.stride + native.texture),
                        false);
      CHECK(!run_pass(b.shader));
      CHECK(count_fences(b.shader, nir_intrinsic_fence_pbe_to_tex_agx) == 1);
      ralloc_free(b.shader);
   }

   /* Non-ACCESS_RESTRICT store(slot 0) -> bindless_image_load(slot 1) keeps fence. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &options, "non-restrict-alias-keeps");
      emit_bindless_store(&b, 0, native.pbe, 0, GLSL_SAMPLER_DIM_2D);
      nir_fence_pbe_to_tex_agx(&b);
      emit_bindless_load(&b, 0,
                         nir_imm_int(&b, native.stride + native.texture));
      CHECK(!run_pass(b.shader));
      CHECK(count_fences(b.shader, nir_intrinsic_fence_pbe_to_tex_agx) == 1);
      ralloc_free(b.shader);
   }

   /* Non-ACCESS_RESTRICT store -> load_global_constant keeps fence. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &options, "non-restrict-global-load-keeps");
      emit_bindless_store(&b, 0, native.pbe, 0, GLSL_SAMPLER_DIM_2D);
      nir_fence_pbe_to_tex_agx(&b);
      nir_def *v = nir_load_global_constant(&b, 1, 32, nir_imm_int64(&b, 0x1000),
                                            .align_mul = 4);
      nir_store_global(&b, v, nir_imm_int64(&b, 0x2000), .align_mul = 4,
                       .write_mask = 1);
      CHECK(!run_pass(b.shader));
      CHECK(count_fences(b.shader, nir_intrinsic_fence_pbe_to_tex_agx) == 1);
      ralloc_free(b.shader);
   }

   /* Memory-path image alias (use_lowered_image_to_global) keeps fence before
    * global load even with ACCESS_RESTRICT. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &options, "lowered-global-image-keeps");
      b.shader->info.use_lowered_image_to_global = true;
      emit_bindless_store(&b, 0, native.pbe, ACCESS_RESTRICT,
                          GLSL_SAMPLER_DIM_2D);
      nir_fence_pbe_to_tex_agx(&b);
      nir_def *v = nir_load_global(&b, 1, 32, nir_imm_int64(&b, 0x1000),
                                   .align_mul = 4);
      nir_store_global(&b, v, nir_imm_int64(&b, 0x2000), .align_mul = 4,
                       .write_mask = 1);
      CHECK(!run_pass(b.shader));
      CHECK(count_fences(b.shader, nir_intrinsic_fence_pbe_to_tex_agx) == 1);
      ralloc_free(b.shader);
   }

   /* Raw texel-buffer read metadata bit keeps fence before global load. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &options, "texel-buf-global-keeps");
      BITSET_SET(b.shader->info.texture_buffers, 0);
      emit_bindless_store(&b, 0, native.pbe, ACCESS_RESTRICT,
                          GLSL_SAMPLER_DIM_2D);
      nir_fence_pbe_to_tex_agx(&b);
      nir_def *v = nir_load_global(&b, 1, 32, nir_imm_int64(&b, 0x1000),
                                   .align_mul = 4);
      nir_store_global(&b, v, nir_imm_int64(&b, 0x2000), .align_mul = 4,
                       .write_mask = 1);
      CHECK(!run_pass(b.shader));
      CHECK(count_fences(b.shader, nir_intrinsic_fence_pbe_to_tex_agx) == 1);
      ralloc_free(b.shader);
   }

   /* Dynamic-offset bindless_image_load in SAME desc_set keeps fence. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &options, "dynamic-same-set-keeps");
      emit_bindless_store(&b, 0, native.pbe, ACCESS_RESTRICT,
                          GLSL_SAMPLER_DIM_2D);
      nir_fence_pbe_to_tex_agx(&b);
      nir_def *dyn_off = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0),
                                                .base = 0, .range = 4);
      emit_bindless_load(&b, 0, dyn_off);
      CHECK(!run_pass(b.shader));
      CHECK(count_fences(b.shader, nir_intrinsic_fence_pbe_to_tex_agx) == 1);
      ralloc_free(b.shader);
   }

   /* Consecutive writeonly restrict stores to the SAME image keep intervening
    * fence (AGX3B/AGX3C completion-slot WAW ordering) and drop trailing fence. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &options, "same-image-waw-keeps");
      const enum gl_access_qualifier wo_restrict =
         ACCESS_RESTRICT | ACCESS_NON_READABLE;
      emit_bindless_store(&b, 0, native.pbe, wo_restrict, GLSL_SAMPLER_DIM_2D);
      nir_fence_pbe_to_tex_agx(&b);
      emit_bindless_store(&b, 0, native.pbe, wo_restrict, GLSL_SAMPLER_DIM_2D);
      nir_fence_pbe_to_tex_agx(&b);
      CHECK(run_pass(b.shader));
      nir_validate_shader(b.shader, "after same-image-waw-keeps");
      CHECK(count_fences(b.shader, nir_intrinsic_fence_pbe_to_tex_agx) == 1);
      ralloc_free(b.shader);
   }

   /* ACCESS_RESTRICT store -> image memory barrier keeps fence. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &options, "restrict-image-barrier-keeps");
      emit_bindless_store(&b, 0, native.pbe, ACCESS_RESTRICT,
                          GLSL_SAMPLER_DIM_2D);
      nir_fence_pbe_to_tex_agx(&b);
      nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                  .memory_scope = SCOPE_WORKGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_image);
      CHECK(!run_pass(b.shader));
      CHECK(count_fences(b.shader, nir_intrinsic_fence_pbe_to_tex_agx) == 1);
      ralloc_free(b.shader);
   }

   /* Texel buffer store (GLSL_SAMPLER_DIM_BUF) stays conservative before global
    * loads even with ACCESS_RESTRICT. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &options, "texel-buf-store-keeps");
      emit_bindless_store(&b, 0, native.pbe, ACCESS_RESTRICT,
                          GLSL_SAMPLER_DIM_BUF);
      nir_fence_pbe_to_tex_agx(&b);
      nir_def *v = nir_load_global(&b, 1, 32, nir_imm_int64(&b, 0x1000),
                                   .align_mul = 4);
      nir_store_global(&b, v, nir_imm_int64(&b, 0x2000), .align_mul = 4,
                       .write_mask = 1);
      CHECK(!run_pass(b.shader));
      CHECK(count_fences(b.shader, nir_intrinsic_fence_pbe_to_tex_agx) == 1);
      ralloc_free(b.shader);
   }
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();
   test_tail_fences_follow_stream_flush();

   /* The liveness rules, where the command stream orders image writes. */
   set_device(AGX_CHIP_G17P, 1);
   test_dead_tail_fences();
   test_pbe_before_global_atomic_kept();
   test_live_consumers_and_barrier();
   test_interlock_callee_and_global_consumers();
   test_restrict_disjoint_pbe_fences_pruned();
   test_pbe_fences_kept_when_aliasing_possible();
   glsl_type_singleton_decref();
   printf("brl_dead_tex_fences: OK\n");
   return 0;
}
