/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include "hk_device.h"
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
emit_pbe_store(nir_builder *b, enum glsl_sampler_dim dim, uint32_t tag)
{
   nir_bindless_image_store(
      b, nir_imm_int64(b, 0), nir_imm_ivec4(b, tag, 0, 0, 0), nir_imm_int(b, 0),
      nir_imm_ivec4(b, tag + 1, tag + 2, tag + 3, tag + 4), nir_imm_int(b, 0),
      .image_dim = dim, .format = PIPE_FORMAT_R32G32B32A32_UINT,
      .src_type = nir_type_uint32);
}

static void
emit_image_load(nir_builder *b)
{
   nir_def *val = nir_bindless_image_load(
      b, 4, 32, nir_imm_int64(b, 0), nir_imm_ivec4(b, 0, 0, 0, 0),
      nir_imm_int(b, 0), nir_imm_int(b, 0), .image_dim = GLSL_SAMPLER_DIM_2D,
      .format = PIPE_FORMAT_R32G32B32A32_UINT, .dest_type = nir_type_uint32);
   nir_store_global(b, val, nir_imm_int64(b, 0x8000), .align_mul = 16,
                    .write_mask = 0xf);
}

static void
test_pbe_before_global_atomic_kept(void)
{
   static const nir_shader_compiler_options options = {0};

   /* With lowered image-to-global ops (e.g. image atomic / memory-path image),
    * fence_pbe_to_tex_agx before global_atomic must stay; trailing mem-to-tex
    * drops. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &options,
                                                     "pbe-before-img-atomic");
      b.shader->info.use_lowered_image_to_global = true;
      emit_pbe_store(&b, GLSL_SAMPLER_DIM_2D, 0);
      nir_fence_pbe_to_tex_agx(&b);
      nir_global_atomic(&b, 32, nir_imm_int64(&b, 0x4000), nir_imm_int(&b, 1),
                        .atomic_op = nir_atomic_op_iadd);
      nir_fence_mem_to_tex_agx(&b);

      CHECK(run_pass(b.shader));
      nir_validate_shader(b.shader, "after pbe-before-img-atomic");
      CHECK(count_fences(b.shader, nir_intrinsic_fence_pbe_to_tex_agx) == 1);
      CHECK(count_fences(b.shader, nir_intrinsic_fence_mem_to_tex_agx) == 0);
      ralloc_free(b.shader);
   }

   /* Without memory-path image ops or texel-buffer writes, a plain SSBO/global
    * atomic cannot alias a 2D PBE image store, so both trailing fences drop. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &options,
                                                     "pbe-before-ssbo-atomic");
      emit_pbe_store(&b, GLSL_SAMPLER_DIM_2D, 0);
      nir_fence_pbe_to_tex_agx(&b);
      nir_global_atomic(&b, 32, nir_imm_int64(&b, 0x4000), nir_imm_int(&b, 1),
                        .atomic_op = nir_atomic_op_iadd);
      nir_fence_mem_to_tex_agx(&b);

      CHECK(run_pass(b.shader));
      nir_validate_shader(b.shader, "after pbe-before-ssbo-atomic");
      CHECK(count_fences(b.shader, nir_intrinsic_fence_pbe_to_tex_agx) == 0);
      CHECK(count_fences(b.shader, nir_intrinsic_fence_mem_to_tex_agx) == 0);
      ralloc_free(b.shader);
   }
}

static void
test_constant_loads_do_not_keep_pbe_fence(void)
{
   static const nir_shader_compiler_options options = {0};

   /* Immutable UBO/descriptor/constant loads can never alias PBE stores, even
    * when the shader also has memory-path image ops. */
   for (unsigned with_tex = 0; with_tex < 2; with_tex++) {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &options, "const-loads");
      b.shader->info.use_lowered_image_to_global = true;

      emit_pbe_store(&b, GLSL_SAMPLER_DIM_2D, 0);
      nir_fence_pbe_to_tex_agx(&b);
      nir_load_global_constant(&b, 1, 32, nir_imm_int64(&b, 0x4000),
                               .align_mul = 4);
      emit_pbe_store(&b, GLSL_SAMPLER_DIM_2D, 1);
      nir_fence_pbe_to_tex_agx(&b);
      nir_load_global_constant_bounded(&b, 1, 32, nir_imm_int64(&b, 0x4000),
                                       nir_imm_int(&b, 0), nir_imm_int(&b, 16),
                                       .align_mul = 4);
      emit_pbe_store(&b, GLSL_SAMPLER_DIM_2D, 2);
      nir_fence_pbe_to_tex_agx(&b);
      nir_load_global_constant_offset(&b, 1, 32, nir_imm_int64(&b, 0x4000),
                                      nir_imm_int(&b, 0), .align_mul = 4);
      emit_pbe_store(&b, GLSL_SAMPLER_DIM_2D, 3);
      nir_fence_pbe_to_tex_agx(&b);
      nir_load_constant_agx(&b, 1, 32, nir_imm_int64(&b, 0x4000),
                            nir_imm_int(&b, 0), .format = PIPE_FORMAT_R32_UINT);
      if (with_tex)
         emit_tex_read(&b);

      CHECK(run_pass(b.shader));
      nir_validate_shader(b.shader, "after const-loads");
      CHECK(count_fences(b.shader, nir_intrinsic_fence_pbe_to_tex_agx) ==
            with_tex);
      ralloc_free(b.shader);
   }
}

static void
test_consecutive_pbe_stores_coalesced(void)
{
   static const nir_shader_compiler_options options = {0};

   /* Trailing consecutive PBE stores with no consumer drop all fences. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &options,
                                                     "consecutive-pbe-tail");
      for (unsigned i = 0; i < 4; ++i) {
         emit_pbe_store(&b, GLSL_SAMPLER_DIM_2D, i);
         nir_fence_pbe_to_tex_agx(&b);
      }

      CHECK(run_pass(b.shader));
      nir_validate_shader(b.shader, "after consecutive-pbe-tail");
      CHECK(count_fences(b.shader, nir_intrinsic_fence_pbe_to_tex_agx) == 0);
      ralloc_free(b.shader);
   }

   /* Consecutive PBE stores followed by image_load coalesce to one fence
    * immediately before the read (after the last store). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &options, "consecutive-pbe-before-load");
      for (unsigned i = 0; i < 4; ++i) {
         emit_pbe_store(&b, GLSL_SAMPLER_DIM_2D, i);
         nir_fence_pbe_to_tex_agx(&b);
      }
      emit_image_load(&b);

      CHECK(run_pass(b.shader));
      nir_validate_shader(b.shader, "after consecutive-pbe-before-load");
      CHECK(count_fences(b.shader, nir_intrinsic_fence_pbe_to_tex_agx) == 1);

      /* Verify the surviving fence follows all 4 stores and precedes the load. */
      unsigned stores_before_fence = 0;
      bool saw_fence = false;
      bool load_after_fence = false;
      nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            const nir_intrinsic_op op =
               nir_instr_as_intrinsic(instr)->intrinsic;
            if (op == nir_intrinsic_bindless_image_store && !saw_fence)
               stores_before_fence++;
            else if (op == nir_intrinsic_fence_pbe_to_tex_agx)
               saw_fence = true;
            else if (op == nir_intrinsic_bindless_image_load && saw_fence)
               load_after_fence = true;
         }
      }
      CHECK(stores_before_fence == 4);
      CHECK(load_after_fence);
      ralloc_free(b.shader);
   }

   /* Store -> fence -> image_load -> store -> fence keeps only the fence
    * before image_load and drops the trailing fence. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &options,
                                                     "pbe-load-pbe-tail");
      emit_pbe_store(&b, GLSL_SAMPLER_DIM_2D, 0);
      nir_fence_pbe_to_tex_agx(&b);
      emit_image_load(&b);
      emit_pbe_store(&b, GLSL_SAMPLER_DIM_2D, 1);
      nir_fence_pbe_to_tex_agx(&b);

      CHECK(run_pass(b.shader));
      nir_validate_shader(b.shader, "after pbe-load-pbe-tail");
      CHECK(count_fences(b.shader, nir_intrinsic_fence_pbe_to_tex_agx) == 1);
      ralloc_free(b.shader);
   }

   /* Consecutive PBE stores before a barrier coalesce to one fence before the
    * barrier. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &options, "consecutive-pbe-barrier");
      emit_pbe_store(&b, GLSL_SAMPLER_DIM_2D, 0);
      nir_fence_pbe_to_tex_agx(&b);
      emit_pbe_store(&b, GLSL_SAMPLER_DIM_2D, 1);
      nir_fence_pbe_to_tex_agx(&b);
      nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                  .memory_scope = SCOPE_WORKGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_image);

      CHECK(run_pass(b.shader));
      nir_validate_shader(b.shader, "after consecutive-pbe-barrier");
      CHECK(count_fences(b.shader, nir_intrinsic_fence_pbe_to_tex_agx) == 1);
      ralloc_free(b.shader);
   }

   /* CFG branch cases:
    * 1) if (c) { store; F1; } store; F2; tex; -> F1 dropped, F2 kept.
    * 2) store; F1; if (c) { store; F2; } tex; -> both F1 and F2 kept (false
    *    arm bypasses F2).
    * 3) store; F1; if (c) { store; F2; } else { store; F3; } tex; -> F1
    *    dropped, F2 and F3 kept. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &options, "if-then-then-uncond-fence");
      nir_def *c = nir_ine_imm(
         &b,
         nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0), .base = 0,
                                .range = 4),
         0);
      nir_push_if(&b, c);
      emit_pbe_store(&b, GLSL_SAMPLER_DIM_2D, 0);
      nir_fence_pbe_to_tex_agx(&b);
      nir_pop_if(&b, NULL);
      emit_pbe_store(&b, GLSL_SAMPLER_DIM_2D, 1);
      nir_fence_pbe_to_tex_agx(&b);
      emit_tex_read(&b);

      CHECK(run_pass(b.shader));
      nir_validate_shader(b.shader, "after if-then-then-uncond-fence");
      CHECK(count_fences(b.shader, nir_intrinsic_fence_pbe_to_tex_agx) == 1);
      ralloc_free(b.shader);
   }

   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &options, "uncond-then-if-only-fence");
      nir_def *c = nir_ine_imm(
         &b,
         nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0), .base = 0,
                                .range = 4),
         0);
      emit_pbe_store(&b, GLSL_SAMPLER_DIM_2D, 0);
      nir_fence_pbe_to_tex_agx(&b);
      nir_push_if(&b, c);
      emit_pbe_store(&b, GLSL_SAMPLER_DIM_2D, 1);
      nir_fence_pbe_to_tex_agx(&b);
      nir_pop_if(&b, NULL);
      emit_tex_read(&b);

      CHECK(!run_pass(b.shader));
      nir_validate_shader(b.shader, "after uncond-then-if-only-fence");
      CHECK(count_fences(b.shader, nir_intrinsic_fence_pbe_to_tex_agx) == 2);
      ralloc_free(b.shader);
   }

   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &options, "uncond-then-if-else-fences");
      nir_def *c = nir_ine_imm(
         &b,
         nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0), .base = 0,
                                .range = 4),
         0);
      emit_pbe_store(&b, GLSL_SAMPLER_DIM_2D, 0);
      nir_fence_pbe_to_tex_agx(&b);
      nir_push_if(&b, c);
      emit_pbe_store(&b, GLSL_SAMPLER_DIM_2D, 1);
      nir_fence_pbe_to_tex_agx(&b);
      nir_push_else(&b, NULL);
      emit_pbe_store(&b, GLSL_SAMPLER_DIM_2D, 2);
      nir_fence_pbe_to_tex_agx(&b);
      nir_pop_if(&b, NULL);
      emit_tex_read(&b);

      CHECK(run_pass(b.shader));
      nir_validate_shader(b.shader, "after uncond-then-if-else-fences");
      CHECK(count_fences(b.shader, nir_intrinsic_fence_pbe_to_tex_agx) == 2);
      ralloc_free(b.shader);
   }

   /* Loop back-edge: two PBE stores after header tex read coalesce to one
    * fence before the back-edge; a break between the two stores before a
    * post-loop tex read must keep both fences; a consumerless loop drops all
    * fences. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &options, "loop-pbe-backedge");
      nir_def *cond = nir_ine_imm(
         &b,
         nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0), .base = 0,
                                .range = 4),
         0);
      nir_loop *loop = nir_push_loop(&b);
      emit_tex_read(&b);
      emit_pbe_store(&b, GLSL_SAMPLER_DIM_2D, 0);
      nir_fence_pbe_to_tex_agx(&b);
      emit_pbe_store(&b, GLSL_SAMPLER_DIM_2D, 1);
      nir_fence_pbe_to_tex_agx(&b);
      nir_break_if(&b, cond);
      nir_pop_loop(&b, loop);

      CHECK(run_pass(b.shader));
      nir_validate_shader(b.shader, "after loop-pbe-backedge");
      CHECK(count_fences(b.shader, nir_intrinsic_fence_pbe_to_tex_agx) == 1);
      ralloc_free(b.shader);
   }

   /* Loop early-break with a post-loop tex read and NO header consumer:
    * F2 on the back-edge is always followed by F1 on the next iteration before
    * the break can reach the post-loop tex read, so F2 drops and F1 stays. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &options, "loop-early-break-coalesces");
      nir_def *cond = nir_ine_imm(
         &b,
         nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0), .base = 0,
                                .range = 4),
         0);
      nir_loop *loop = nir_push_loop(&b);
      emit_pbe_store(&b, GLSL_SAMPLER_DIM_2D, 0);
      nir_fence_pbe_to_tex_agx(&b);
      nir_break_if(&b, cond);
      emit_pbe_store(&b, GLSL_SAMPLER_DIM_2D, 1);
      nir_fence_pbe_to_tex_agx(&b);
      nir_pop_loop(&b, loop);
      emit_tex_read(&b);

      CHECK(run_pass(b.shader));
      nir_validate_shader(b.shader, "after loop-early-break-coalesces");
      CHECK(count_fences(b.shader, nir_intrinsic_fence_pbe_to_tex_agx) == 1);
      ralloc_free(b.shader);
   }

   /* Loop early-break with BOTH a header tex read and a post-loop tex read:
    * F1 feeds the post-loop tex read on break, and F2 feeds the header tex
    * read on the back-edge, so BOTH fences must stay. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &options, "loop-early-break-keeps-both");
      nir_def *cond = nir_ine_imm(
         &b,
         nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0), .base = 0,
                                .range = 4),
         0);
      nir_loop *loop = nir_push_loop(&b);
      emit_tex_read(&b);
      emit_pbe_store(&b, GLSL_SAMPLER_DIM_2D, 0);
      nir_fence_pbe_to_tex_agx(&b);
      nir_break_if(&b, cond);
      emit_pbe_store(&b, GLSL_SAMPLER_DIM_2D, 1);
      nir_fence_pbe_to_tex_agx(&b);
      nir_pop_loop(&b, loop);
      emit_tex_read(&b);

      CHECK(!run_pass(b.shader));
      nir_validate_shader(b.shader, "after loop-early-break-keeps-both");
      CHECK(count_fences(b.shader, nir_intrinsic_fence_pbe_to_tex_agx) == 2);
      ralloc_free(b.shader);
   }

   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &options, "loop-pbe-no-consumer");
      nir_def *cond = nir_ine_imm(
         &b,
         nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0), .base = 0,
                                .range = 4),
         0);
      nir_loop *loop = nir_push_loop(&b);
      emit_pbe_store(&b, GLSL_SAMPLER_DIM_2D, 0);
      nir_fence_pbe_to_tex_agx(&b);
      emit_pbe_store(&b, GLSL_SAMPLER_DIM_2D, 1);
      nir_fence_pbe_to_tex_agx(&b);
      nir_break_if(&b, cond);
      nir_pop_loop(&b, loop);

      CHECK(run_pass(b.shader));
      nir_validate_shader(b.shader, "after loop-pbe-no-consumer");
      CHECK(count_fences(b.shader, nir_intrinsic_fence_pbe_to_tex_agx) == 0);
      ralloc_free(b.shader);
   }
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

   /* Plain 2D-image shaders without memory-path image ops or texel-buffer
    * writes do not keep fence_pbe_to_tex_agx alive for non-aliasing SSBO or
    * global buffer accesses. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &options, "plain-global-ssbo-no-alias");
      emit_pbe_store(&b, GLSL_SAMPLER_DIM_2D, 0);
      nir_fence_pbe_to_tex_agx(&b);
      nir_load_global(&b, 1, 32, nir_imm_int64(&b, 0x4000), .align_mul = 4);
      nir_fence_pbe_to_tex_agx(&b);
      nir_load_global_bounded(&b, 1, 32, nir_imm_int64(&b, 0x4000),
                              nir_imm_int(&b, 0), nir_imm_int(&b, 16),
                              .align_mul = 4);
      nir_fence_pbe_to_tex_agx(&b);
      nir_store_global(&b, nir_imm_int(&b, 7), nir_imm_int64(&b, 0x4000),
                       .align_mul = 4, .write_mask = 0x1);
      nir_fence_pbe_to_tex_agx(&b);
      nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
                    .align_mul = 4);
      nir_fence_pbe_to_tex_agx(&b);
      nir_store_ssbo(&b, nir_imm_int(&b, 9), nir_imm_int(&b, 0),
                     nir_imm_int(&b, 0), .align_mul = 4, .write_mask = 0x1);
      nir_fence_pbe_to_tex_agx(&b);
      nir_ssbo_atomic(&b, 32, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
                      nir_imm_int(&b, 1), .atomic_op = nir_atomic_op_iadd);
      nir_fence_pbe_to_tex_agx(&b);

      CHECK(run_pass(b.shader));
      nir_validate_shader(b.shader, "after plain-global-ssbo-no-alias");
      CHECK(count_fences(b.shader, nir_intrinsic_fence_pbe_to_tex_agx) == 0);
      ralloc_free(b.shader);
   }

   /* Memory-path image shaders (use_lowered_image_to_global) must keep
    * fence_pbe_to_tex_agx alive before bounded global loads and SSBO loads. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &options, "bounded-load-memory-path");
      b.shader->info.use_lowered_image_to_global = true;
      emit_pbe_store(&b, GLSL_SAMPLER_DIM_2D, 0);
      nir_fence_pbe_to_tex_agx(&b);
      nir_load_global_bounded(&b, 1, 32, nir_imm_int64(&b, 0x4000),
                              nir_imm_int(&b, 0), nir_imm_int(&b, 16),
                              .align_mul = 4);
      nir_fence_pbe_to_tex_agx(&b);
      nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
                    .align_mul = 4);
      nir_fence_pbe_to_tex_agx(&b);

      CHECK(run_pass(b.shader));
      nir_validate_shader(b.shader, "after bounded-load-memory-path");
      CHECK(count_fences(b.shader, nir_intrinsic_fence_pbe_to_tex_agx) == 2);
      ralloc_free(b.shader);
   }

   /* Storage texel buffer writers (GLSL_SAMPLER_DIM_BUF) can alias raw
    * global/SSBO accesses on the backing VkBuffer, so they must keep
    * fence_pbe_to_tex_agx alive before bounded global loads and SSBO loads
    * even when use_lowered_image_to_global is false. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &options, "bounded-load-texel-buf");
      emit_pbe_store(&b, GLSL_SAMPLER_DIM_BUF, 0);
      nir_fence_pbe_to_tex_agx(&b);
      nir_load_global_bounded(&b, 1, 32, nir_imm_int64(&b, 0x4000),
                              nir_imm_int(&b, 0), nir_imm_int(&b, 16),
                              .align_mul = 4);
      nir_fence_pbe_to_tex_agx(&b);
      nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
                    .align_mul = 4);
      nir_fence_pbe_to_tex_agx(&b);

      CHECK(run_pass(b.shader));
      nir_validate_shader(b.shader, "after bounded-load-texel-buf");
      CHECK(count_fences(b.shader, nir_intrinsic_fence_pbe_to_tex_agx) == 2);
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

      /* Read-write image: sampled, then written by a PBE store and a lowered
       * image atomic. The first fence has a later consumer, the last ones have
       * none. */
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &options, "stream-flush-compute");
      b.shader->info.use_lowered_image_to_global = true;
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

int
main(void)
{
   glsl_type_singleton_init_or_ref();
   test_tail_fences_follow_stream_flush();

   /* The liveness rules, where the command stream orders image writes. */
   set_device(AGX_CHIP_G17P, 1);
   test_dead_tail_fences();
   test_pbe_before_global_atomic_kept();
   test_constant_loads_do_not_keep_pbe_fence();
   test_consecutive_pbe_stores_coalesced();
   test_live_consumers_and_barrier();
   test_interlock_callee_and_global_consumers();
   glsl_type_singleton_decref();
   printf("brl_dead_tex_fences: OK\n");
   return 0;
}
