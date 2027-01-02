/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Offline drm-shim tests covering Gallium Aurora GL 4.6 / GLES 3.2 shader,
 * sampler, and texture extensions across AGX2 (G13G), Gen4_HAL200 (G17P),
 * and Gen5 (G17S, G18G):
 *  - GL_NV_shader_atomic_int64: batch recycling resets atomic64_locks and
 *    attaches screen->atomic64_locks BO on every draw/dispatch batch.
 *  - GL_ARB_texture_filter_minmax / GL_EXT_texture_filter_minmax: format
 *    support, software NIR lowering + custom border color on AGX2 & G17P
 *    (graphics + compute), and native SAMPLER_GEN5 packing on Gen5.
 *  - GL_ARB_post_depth_coverage: early_fragment_tests enforcement + lowering.
 *  - GL_NV_compute_shader_derivatives: quad & linear derivative groups.
 *  - GL_EXT_demote_to_helper_invocation: demote + SSBO helper guard.
 *  - GL_EXT_texture_compression_astc_decode_mode: UNORM vs FLOAT view format
 *    selection with sRGB preserved.
 */

#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "aurora/compiler/agx_compile.h"
#include "aurora/genxml/agx_pack.h"
#include "compiler/nir/nir_builder.h"
#include "pipe/p_context.h"
#include "pipe/p_screen.h"
#include "pipe/p_state.h"
#include "util/driconf.h"
#include "util/u_inlines.h"
#include "util/u_sampler.h"
#include "util/xmlconfig.h"
#include "agx_native_descriptor.h"
#include "agx_public.h"
#include "agx_state.h"

#define CHECK(expr)                                                            \
   do {                                                                        \
      if (!(expr)) {                                                           \
         fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__,      \
                 #expr);                                                       \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

static void *
create_simple_vs(struct pipe_context *pctx)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "gl-exts VS");
   b.shader->info.io_lowered = true;
   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *in = nir_load_input(&b, 2, 32, zero, .base = 0,
                                .io_semantics.location = VERT_ATTRIB_GENERIC0,
                                .io_semantics.num_slots = 1);
   nir_def *pos = nir_vec4(&b, nir_channel(&b, in, 0), nir_channel(&b, in, 1),
                           nir_imm_float(&b, 0.0f), nir_imm_float(&b, 1.0f));
   nir_store_output(&b, pos, zero, .base = 0, .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_POS);
   b.shader->info.inputs_read = VERT_BIT_GENERIC0;
   b.shader->info.outputs_written = VARYING_BIT_POS;
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));

   struct pipe_shader_state state = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = b.shader,
   };
   void *vs = pctx->create_vs_state(pctx, &state);
   CHECK(vs);
   return vs;
}

static void
draw_one_tri(struct pipe_context *pctx)
{
   struct pipe_draw_info info = {
      .mode = MESA_PRIM_TRIANGLES,
      .instance_count = 1,
   };
   struct pipe_draw_start_count_bias draw = {
      .start = 0,
      .count = 3,
   };
   pctx->draw_vbo(pctx, &info, 0, NULL, &draw, 1);
}

/* Verify GL_NV_shader_atomic_int64 attaches screen->atomic64_locks on every
 * batch, including recycled batch slots after > AGX_MAX_BATCHES flushes. */
static void
test_atomic_int64_batch_recycling(struct pipe_screen *screen,
                                  struct pipe_context *pctx, void *vs)
{
   struct agx_context *ctx = agx_context(pctx);
   struct agx_screen *agx_scr = agx_screen(screen);

   CHECK(screen->caps.shader_atomic_int64);
   CHECK(screen->caps.image_atomic_float_add);

   /* Compute shader doing a 64-bit SSBO atomic add. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "atomic64-cs");
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.num_ssbos = 1;
   nir_ssbo_atomic(&b, 64, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
                   nir_imm_int64(&b, 1), .atomic_op = nir_atomic_op_iadd);
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));

   struct pipe_compute_state cs_state = {
      .ir_type = PIPE_SHADER_IR_NIR,
      .prog = b.shader,
   };
   void *cs = pctx->create_compute_state(pctx, &cs_state);
   CHECK(cs);

   struct pipe_resource *ssbo =
      pipe_buffer_create(screen, PIPE_BIND_SHADER_BUFFER, PIPE_USAGE_DEFAULT,
                         256);
   CHECK(ssbo);
   struct pipe_shader_buffer sb = {
      .buffer = ssbo,
      .buffer_offset = 0,
      .buffer_size = 256,
   };
   pctx->set_shader_buffers(pctx, MESA_SHADER_COMPUTE, 0, 1, &sb, 0x1);
   pctx->bind_compute_state(pctx, cs);

   struct pipe_grid_info grid = {
      .block = {64, 1, 1},
      .grid = {1, 1, 1},
   };

   /* Run across AGX_MAX_BATCHES + 4 consecutive compute batches to force slot
    * reuse and verify atomic64_locks is reset and re-attached each time. */
   for (unsigned i = 0; i < AGX_MAX_BATCHES + 4; ++i) {
      pctx->launch_grid(pctx, &grid);
      struct agx_batch *batch = ctx->batch;
      CHECK(batch);
      CHECK(agx_scr->atomic64_locks != NULL);
      CHECK(batch->uniforms.atomic64_locks ==
            agx_scr->atomic64_locks->va->addr);
      CHECK(agx_batch_uses_bo(batch, agx_scr->atomic64_locks));
      pctx->flush(pctx, NULL, 0);
   }

   /* Also verify graphics draw path across recycled batches. */
   nir_builder fb = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "atomic64-fs");
   fb.shader->info.io_lowered = true;
   fb.shader->info.num_ssbos = 1;
   nir_ssbo_atomic(&fb, 64, nir_imm_int(&fb, 0), nir_imm_int(&fb, 0),
                   nir_imm_int64(&fb, 1), .atomic_op = nir_atomic_op_iadd);
   nir_store_output(&fb, nir_imm_vec4(&fb, 1, 0, 0, 1), nir_imm_int(&fb, 0),
                    .write_mask = 0xf, .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_DATA0);
   fb.shader->info.outputs_written = BITFIELD64_BIT(FRAG_RESULT_DATA0);
   nir_shader_gather_info(fb.shader, nir_shader_get_entrypoint(fb.shader));

   struct pipe_shader_state fs_state = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = fb.shader,
   };
   void *fs = pctx->create_fs_state(pctx, &fs_state);
   CHECK(fs);
   pctx->set_shader_buffers(pctx, MESA_SHADER_FRAGMENT, 0, 1, &sb, 0x1);
   pctx->bind_vs_state(pctx, vs);
   pctx->bind_fs_state(pctx, fs);
   for (unsigned i = 0; i < AGX_MAX_BATCHES + 4; ++i) {
      draw_one_tri(pctx);
      struct agx_batch *batch = ctx->batch;
      CHECK(batch);
      CHECK(batch->uniforms.atomic64_locks ==
            agx_scr->atomic64_locks->va->addr);
      CHECK(agx_batch_uses_bo(batch, agx_scr->atomic64_locks));
      pctx->flush(pctx, NULL, 0);
   }

   /* After flush, the next freshly initialized batch must start with
    * atomic64_locks == 0 so non-atomic64 batches don't retain stale state. */
   struct agx_batch *fresh = agx_get_batch(ctx);
   CHECK(fresh->uniforms.atomic64_locks == 0);
   pctx->flush(pctx, NULL, 0);

   pctx->bind_fs_state(pctx, NULL);
   pctx->bind_compute_state(pctx, NULL);
   pctx->set_shader_buffers(pctx, MESA_SHADER_FRAGMENT, 0, 1, NULL, 0);
   pctx->set_shader_buffers(pctx, MESA_SHADER_COMPUTE, 0, 1, NULL, 0);
   pctx->delete_fs_state(pctx, fs);
   pctx->delete_compute_state(pctx, cs);
   pipe_resource_reference(&ssbo, NULL);
}

/* Verify GL_ARB/EXT_texture_filter_minmax across Gen4 (AGX2), Gen4_HAL200
 * (G17P), and Gen5 (G17S/G18G), including custom border colors in both
 * fragment and compute shaders. */
static void
test_filter_minmax(struct pipe_screen *screen, struct pipe_context *pctx,
                   void *vs)
{
   struct agx_context *ctx = agx_context(pctx);
   const enum agx_chip chip = agx_device(screen)->chip;
   const bool native_minmax = agx_gallium_has_native_sampler_minmax(chip);

   CHECK(screen->caps.sampler_reduction_minmax);
   CHECK(screen->caps.sampler_reduction_minmax_arb);
   CHECK(screen->is_format_supported(screen, PIPE_FORMAT_R32G32B32A32_FLOAT,
                                     PIPE_TEXTURE_2D, 0, 0,
                                     PIPE_BIND_SAMPLER_REDUCTION_MINMAX));
   CHECK(screen->is_format_supported(screen, PIPE_FORMAT_R8G8B8A8_UNORM,
                                     PIPE_TEXTURE_2D, 0, 0,
                                     PIPE_BIND_SAMPLER_REDUCTION_MINMAX));
   CHECK(!screen->is_format_supported(screen, PIPE_FORMAT_R32_UINT,
                                      PIPE_TEXTURE_2D, 0, 0,
                                      PIPE_BIND_SAMPLER_REDUCTION_MINMAX));
   CHECK(!screen->is_format_supported(screen, PIPE_FORMAT_R32_SINT,
                                      PIPE_TEXTURE_2D, 0, 0,
                                      PIPE_BIND_SAMPLER_REDUCTION_MINMAX));

   const struct pipe_resource tex_templ = {
      .target = PIPE_TEXTURE_2D,
      .format = PIPE_FORMAT_R32G32B32A32_FLOAT,
      .width0 = 8,
      .height0 = 8,
      .depth0 = 1,
      .array_size = 1,
      .last_level = 2,
      .bind = PIPE_BIND_SAMPLER_VIEW,
   };
   struct pipe_resource *tex = screen->resource_create(screen, &tex_templ);
   CHECK(tex);
   struct pipe_sampler_view sv_templ;
   u_sampler_view_default_template(&sv_templ, tex, tex->format);
   struct pipe_sampler_view *sv = pctx->create_sampler_view(pctx, tex, &sv_templ);
   CHECK(sv);

   /* Min-reduction sampler with custom border color and trilinear filtering. */
   struct pipe_sampler_state smin_desc = {
      .wrap_s = PIPE_TEX_WRAP_CLAMP_TO_BORDER,
      .wrap_t = PIPE_TEX_WRAP_CLAMP_TO_BORDER,
      .wrap_r = PIPE_TEX_WRAP_CLAMP_TO_BORDER,
      .min_img_filter = PIPE_TEX_FILTER_LINEAR,
      .mag_img_filter = PIPE_TEX_FILTER_LINEAR,
      .min_mip_filter = PIPE_TEX_MIPFILTER_LINEAR,
      .min_lod = 0.0f,
      .max_lod = 2.0f,
      .reduction_mode = PIPE_TEX_REDUCTION_MIN,
      .border_color_format = PIPE_FORMAT_R32G32B32A32_FLOAT,
      .border_color.f = {0.25f, 12.0f, -3.0f, 1.0f},
   };
   struct agx_sampler_state *smin = pctx->create_sampler_state(pctx, &smin_desc);
   CHECK(smin && smin->uses_minmax && smin->uses_custom_border);

   if (native_minmax) {
      /* Gen5 packs reduction_mode directly into SAMPLER_GEN5. */
      agx_unpack(NULL, &smin->native[AGX_NATIVE_SAMPLER_API], SAMPLER_GEN5,
                 cfg);
      CHECK(!cfg.compare_mode);
      CHECK(cfg.reduction_mode == AGX_SAMPLER_REDUCTION_MODE_MINIMUM);
   } else if (agx_chip_native_agx3(chip)) {
      /* Gen4_HAL200 packs point + clamp companions with NEAREST mip filter. */
      CHECK(smin->native_packed & BITFIELD_BIT(AGX_NATIVE_SAMPLER_MINMAX_POINT));
      CHECK(smin->native_packed & BITFIELD_BIT(AGX_NATIVE_SAMPLER_MINMAX_CLAMP));
      agx_unpack(NULL, &smin->native[AGX_NATIVE_SAMPLER_MINMAX_POINT],
                 SAMPLER_HAL200, cfg);
      CHECK(cfg.magnify == AGX_FILTER_NEAREST);
      CHECK(cfg.minify == AGX_FILTER_NEAREST);
      CHECK(cfg.mip_filter == AGX_MIP_FILTER_NEAREST);
      CHECK(cfg.minimum_lod == 0.0f);
   } else {
      /* AGX2 packs point + clamp companions with NEAREST mip filter. */
      agx_unpack(NULL, &smin->desc_minmax_point, SAMPLER, cfg);
      CHECK(cfg.magnify == AGX_FILTER_NEAREST);
      CHECK(cfg.minify == AGX_FILTER_NEAREST);
      CHECK(cfg.mip_filter == AGX_MIP_FILTER_NEAREST);
      CHECK(cfg.minimum_lod == 0.0f);
      CHECK(cfg.border_colour == AGX_BORDER_COLOUR_OPAQUE_WHITE);
      agx_unpack(NULL, &smin->desc_minmax_clamp, SAMPLER, ccfg);
      CHECK(ccfg.border_colour == AGX_BORDER_COLOUR_TRANSPARENT_BLACK);
   }

   /* Fragment shader sampling with txl. */
   nir_builder fb = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "minmax-fs");
   fb.shader->info.io_lowered = true;
   fb.shader->info.num_textures = 1;
   BITSET_SET(fb.shader->info.textures_used, 0);
   BITSET_SET(fb.shader->info.samplers_used, 0);
   nir_tex_instr *ftex = nir_tex_instr_create(fb.shader, 2);
   ftex->op = nir_texop_txl;
   ftex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   ftex->coord_components = 2;
   ftex->dest_type = nir_type_float32;
   ftex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord,
                                      nir_imm_vec2(&fb, 0.5f, 0.5f));
   ftex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod,
                                      nir_imm_float(&fb, 0.5f));
   nir_def_init(&ftex->instr, &ftex->def, 4, 32);
   nir_builder_instr_insert(&fb, &ftex->instr);
   nir_store_output(&fb, &ftex->def, nir_imm_int(&fb, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_DATA0);
   fb.shader->info.outputs_written = BITFIELD64_BIT(FRAG_RESULT_DATA0);
   nir_shader_gather_info(fb.shader, nir_shader_get_entrypoint(fb.shader));

   struct pipe_shader_state fs_state = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = fb.shader,
   };
   void *fs = pctx->create_fs_state(pctx, &fs_state);
   CHECK(fs);

   void *samplers[1] = {smin};
   pctx->bind_vs_state(pctx, vs);
   pctx->bind_fs_state(pctx, fs);
   pctx->set_sampler_views(pctx, MESA_SHADER_FRAGMENT, 0, 1, 0, &sv);
   pctx->bind_sampler_states(pctx, MESA_SHADER_FRAGMENT, 0, 1, samplers);
   CHECK(ctx->stage[MESA_SHADER_FRAGMENT].minmax_samplers == !native_minmax);
   draw_one_tri(pctx);
   CHECK(ctx->fs && !ctx->fs->failed);

   if (!native_minmax) {
      struct agx_stage_uniforms *unif =
         &ctx->batch->stage_uniforms[MESA_SHADER_FRAGMENT];
      CHECK((unif->minmax_sampler[0].flags & AGX_MINMAX_FLAG_MODE_MASK) == 1u);
      CHECK(unif->minmax_sampler[0].flags & AGX_MINMAX_FLAG_MIP_LINEAR);
      CHECK(unif->minmax_sampler[0].flags & AGX_MINMAX_FLAG_HAS_CUSTOM_BORDER);
      CHECK((unif->minmax_sampler[0].handles & 0xffffu) != 0);
      CHECK((unif->minmax_sampler[0].handles >> 16) != 0);
      CHECK(!memcmp(unif->custom_border[0], smin->custom_border,
                    sizeof(smin->custom_border)));
   }
   pctx->flush(pctx, NULL, 0);

   /* Compute shader sampling with minmax + custom border (checks AGX2 too). */
   nir_builder cb = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "minmax-cs");
   cb.shader->info.workgroup_size[0] = 1;
   cb.shader->info.workgroup_size[1] = 1;
   cb.shader->info.workgroup_size[2] = 1;
   cb.shader->info.num_textures = 1;
   cb.shader->info.num_ssbos = 1;
   BITSET_SET(cb.shader->info.textures_used, 0);
   BITSET_SET(cb.shader->info.samplers_used, 0);
   nir_tex_instr *ctex = nir_tex_instr_create(cb.shader, 2);
   ctex->op = nir_texop_txl;
   ctex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   ctex->coord_components = 2;
   ctex->dest_type = nir_type_float32;
   ctex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord,
                                      nir_imm_vec2(&cb, 0.0f, 0.0f));
   ctex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod,
                                      nir_imm_float(&cb, 0.0f));
   nir_def_init(&ctex->instr, &ctex->def, 4, 32);
   nir_builder_instr_insert(&cb, &ctex->instr);
   nir_store_ssbo(&cb, &ctex->def, nir_imm_int(&cb, 0), nir_imm_int(&cb, 0),
                  .write_mask = 0xf, .align_mul = 16);
   nir_shader_gather_info(cb.shader, nir_shader_get_entrypoint(cb.shader));

   struct pipe_compute_state cs_state = {
      .ir_type = PIPE_SHADER_IR_NIR,
      .prog = cb.shader,
   };
   void *cs = pctx->create_compute_state(pctx, &cs_state);
   CHECK(cs);

   struct pipe_resource *ssbo =
      pipe_buffer_create(screen, PIPE_BIND_SHADER_BUFFER, PIPE_USAGE_DEFAULT,
                         64);
   CHECK(ssbo);
   struct pipe_shader_buffer sb = {
      .buffer = ssbo,
      .buffer_offset = 0,
      .buffer_size = 64,
   };
   /* Compute shader sampling with custom-border MIN sampler.
    * Skip on G18G where compute texture descriptors are not yet implemented. */
   if (!agx_chip_is_agx3d(chip)) {
      pctx->set_shader_buffers(pctx, MESA_SHADER_COMPUTE, 0, 1, &sb, 0x1);
      pctx->set_sampler_views(pctx, MESA_SHADER_COMPUTE, 0, 1, 0, &sv);
      pctx->bind_sampler_states(pctx, MESA_SHADER_COMPUTE, 0, 1, samplers);
      pctx->bind_compute_state(pctx, cs);
      struct pipe_grid_info grid = {.block = {1, 1, 1}, .grid = {1, 1, 1}};
      pctx->launch_grid(pctx, &grid);

      struct agx_uncompiled_shader *cs_so = cs;
      if (!native_minmax) {
         /* Must use custom_borders | minmax_samplers slot (index 3), even on AGX2! */
         CHECK(cs_so->cached_cs[3] != NULL && !cs_so->cached_cs[3]->failed);
         struct agx_stage_uniforms *unif =
            &ctx->batch->stage_uniforms[MESA_SHADER_COMPUTE];
         CHECK(unif->minmax_sampler[0].flags & AGX_MINMAX_FLAG_HAS_CUSTOM_BORDER);
         CHECK(!memcmp(unif->custom_border[0], smin->custom_border,
                       sizeof(smin->custom_border)));
      }
      pctx->flush(pctx, NULL, 0);
      pctx->bind_compute_state(pctx, NULL);
      pctx->bind_sampler_states(pctx, MESA_SHADER_COMPUTE, 0, 1, (void *[]){NULL});
      pctx->set_sampler_views(pctx, MESA_SHADER_COMPUTE, 0, 0, 1, NULL);
      pctx->set_shader_buffers(pctx, MESA_SHADER_COMPUTE, 0, 1, NULL, 0);
   }

   pctx->bind_fs_state(pctx, NULL);
   pctx->bind_sampler_states(pctx, MESA_SHADER_FRAGMENT, 0, 1,
                             (void *[]){NULL});
   pctx->set_sampler_views(pctx, MESA_SHADER_FRAGMENT, 0, 0, 1, NULL);
   pctx->delete_compute_state(pctx, cs);
   pctx->delete_fs_state(pctx, fs);
   pctx->delete_sampler_state(pctx, smin);
   pipe_sampler_view_reference(&sv, NULL);
   pipe_resource_reference(&ssbo, NULL);
   pipe_resource_reference(&tex, NULL);
}

/* Verify GL_ARB_post_depth_coverage, GL_EXT_demote_to_helper_invocation,
 * GL_NV_compute_shader_derivatives, and GL_EXT_texture_compression_astc_decode_mode. */
static void
test_other_extensions(struct pipe_screen *screen, struct pipe_context *pctx,
                      void *vs)
{
   struct agx_context *ctx = agx_context(pctx);
   const enum agx_chip chip = agx_device(screen)->chip;

   CHECK(screen->caps.post_depth_coverage);
   CHECK(screen->caps.demote_to_helper_invocation);
   CHECK(screen->caps.compute_shader_derivatives);
   CHECK(screen->caps.astc_decode_mode == agx_chip_has_astc_hdr(chip));

   /* 1. GL_ARB_post_depth_coverage: implicit early_fragment_tests + compile
    * at both 1x and 4x MSAA across all chip generations. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "pdc-fs");
      b.shader->info.io_lowered = true;
      b.shader->info.fs.post_depth_coverage = true;
      nir_def *mask = nir_load_sample_mask_in(&b);
      nir_def *f = nir_u2f32(&b, mask);
      nir_store_output(&b, nir_vec4(&b, f, f, f, nir_imm_float(&b, 1.0f)),
                       nir_imm_int(&b, 0), .write_mask = 0xf,
                       .src_type = nir_type_float32,
                       .io_semantics.location = FRAG_RESULT_DATA0);
      b.shader->info.outputs_written = BITFIELD64_BIT(FRAG_RESULT_DATA0);
      nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));

      struct pipe_shader_state state = {
         .type = PIPE_SHADER_IR_NIR,
         .ir.nir = b.shader,
      };
      void *fs = pctx->create_fs_state(pctx, &state);
      CHECK(fs);
      pctx->bind_vs_state(pctx, vs);
      pctx->bind_fs_state(pctx, fs);
      draw_one_tri(pctx);
      CHECK(ctx->fs && !ctx->fs->failed);
      CHECK(ctx->fs->b.info.early_fragment_tests);
      pctx->flush(pctx, NULL, 0);

      /* Also exercise 4x MSAA post_depth_coverage compilation. */
      struct pipe_framebuffer_state saved_fb = ctx->framebuffer;
      const struct pipe_resource msaa_templ = {
         .target = PIPE_TEXTURE_2D,
         .format = PIPE_FORMAT_R8G8B8A8_UNORM,
         .width0 = 64,
         .height0 = 64,
         .depth0 = 1,
         .array_size = 1,
         .nr_samples = 4,
         .nr_storage_samples = 4,
         .bind = PIPE_BIND_RENDER_TARGET,
      };
      struct pipe_resource *msaa_rt =
         screen->resource_create(screen, &msaa_templ);
      CHECK(msaa_rt);
      struct pipe_framebuffer_state msaa_fb = {
         .width = 64,
         .height = 64,
         .nr_cbufs = 1,
      };
      msaa_fb.cbufs[0].texture = msaa_rt;
      msaa_fb.cbufs[0].format = msaa_rt->format;
      pctx->set_framebuffer_state(pctx, &msaa_fb);
      draw_one_tri(pctx);
      CHECK(ctx->fs && !ctx->fs->failed);
      CHECK(ctx->fs->b.info.early_fragment_tests);
      pctx->flush(pctx, NULL, 0);

      pctx->set_framebuffer_state(pctx, &saved_fb);
      pipe_resource_reference(&msaa_rt, NULL);
      pctx->bind_fs_state(pctx, NULL);
      pctx->delete_fs_state(pctx, fs);
   }

   /* 2. GL_EXT_demote_to_helper_invocation: demote + SSBO store + helper query */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "demote-fs");
      b.shader->info.io_lowered = true;
      b.shader->info.num_ssbos = 1;
      nir_def *fc = nir_load_frag_coord(&b);
      nir_def *cond = nir_flt_imm(&b, nir_channel(&b, fc, 0), 2.0f);
      nir_demote_if(&b, cond);
      nir_def *h = nir_is_helper_invocation(&b, 1);
      nir_store_ssbo(&b, nir_b2i32(&b, h), nir_imm_int(&b, 0),
                     nir_imm_int(&b, 0), .write_mask = 1, .align_mul = 4);
      nir_def *dx = nir_ddx(&b, nir_channel(&b, fc, 0));
      nir_store_output(&b, nir_vec4(&b, dx, dx, dx, nir_imm_float(&b, 1.0f)),
                       nir_imm_int(&b, 0), .write_mask = 0xf,
                       .src_type = nir_type_float32,
                       .io_semantics.location = FRAG_RESULT_DATA0);
      b.shader->info.outputs_written = BITFIELD64_BIT(FRAG_RESULT_DATA0);
      nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));

      struct pipe_shader_state state = {
         .type = PIPE_SHADER_IR_NIR,
         .ir.nir = b.shader,
      };
      void *fs = pctx->create_fs_state(pctx, &state);
      CHECK(fs);
      struct pipe_resource *ssbo =
         pipe_buffer_create(screen, PIPE_BIND_SHADER_BUFFER, PIPE_USAGE_DEFAULT,
                            64);
      struct pipe_shader_buffer sb = {.buffer = ssbo, .buffer_size = 64};
      pctx->set_shader_buffers(pctx, MESA_SHADER_FRAGMENT, 0, 1, &sb, 0x1);
      pctx->bind_vs_state(pctx, vs);
      pctx->bind_fs_state(pctx, fs);
      draw_one_tri(pctx);
      CHECK(ctx->fs && !ctx->fs->failed);
      pctx->flush(pctx, NULL, 0);
      pctx->bind_fs_state(pctx, NULL);
      pctx->set_shader_buffers(pctx, MESA_SHADER_FRAGMENT, 0, 1, NULL, 0);
      pctx->delete_fs_state(pctx, fs);
      pipe_resource_reference(&ssbo, NULL);
   }

   /* 3. GL_NV_compute_shader_derivatives (quads & linear) */
   for (unsigned mode = 0; mode < 2; ++mode) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "cderiv-cs-%u", mode);
      b.shader->info.workgroup_size[0] = 6;
      b.shader->info.workgroup_size[1] = 6;
      b.shader->info.workgroup_size[2] = 1;
      b.shader->info.derivative_group =
         mode == 0 ? DERIVATIVE_GROUP_QUADS : DERIVATIVE_GROUP_LINEAR;
      b.shader->info.num_ssbos = 1;
      nir_def *lid = nir_load_local_invocation_id(&b);
      nir_def *v = nir_u2f32(&b, nir_channel(&b, lid, 0));
      nir_def *dx = nir_ddx(&b, v);
      nir_def *dy = nir_ddy(&b, v);
      nir_store_ssbo(&b, nir_vec2(&b, dx, dy), nir_imm_int(&b, 0),
                     nir_imm_int(&b, 0), .write_mask = 0x3, .align_mul = 8);
      nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));

      struct pipe_compute_state cs_state = {
         .ir_type = PIPE_SHADER_IR_NIR,
         .prog = b.shader,
      };
      void *cs = pctx->create_compute_state(pctx, &cs_state);
      CHECK(cs);
      struct pipe_resource *ssbo =
         pipe_buffer_create(screen, PIPE_BIND_SHADER_BUFFER, PIPE_USAGE_DEFAULT,
                            64);
      struct pipe_shader_buffer sb = {.buffer = ssbo, .buffer_size = 64};
      pctx->set_shader_buffers(pctx, MESA_SHADER_COMPUTE, 0, 1, &sb, 0x1);
      pctx->bind_compute_state(pctx, cs);
      struct pipe_grid_info grid = {.block = {6, 6, 1}, .grid = {1, 1, 1}};
      pctx->launch_grid(pctx, &grid);
      struct agx_uncompiled_shader *cs_so = cs;
      CHECK(cs_so->cached_cs[0] != NULL && !cs_so->cached_cs[0]->failed);
      pctx->flush(pctx, NULL, 0);
      pctx->bind_compute_state(pctx, NULL);
      pctx->set_shader_buffers(pctx, MESA_SHADER_COMPUTE, 0, 1, NULL, 0);
      pctx->delete_compute_state(pctx, cs);
      pipe_resource_reference(&ssbo, NULL);
   }

   /* 4. GL_EXT_texture_compression_astc_decode_mode */
   {
      const struct pipe_resource astc_templ = {
         .target = PIPE_TEXTURE_2D,
         .format = PIPE_FORMAT_ASTC_4x4,
         .width0 = 8,
         .height0 = 8,
         .depth0 = 1,
         .array_size = 1,
         .bind = PIPE_BIND_SAMPLER_VIEW,
      };
      struct pipe_resource *rsrc = screen->resource_create(screen, &astc_templ);
      CHECK(rsrc);

      struct pipe_sampler_view templ;
      u_sampler_view_default_template(&templ, rsrc, PIPE_FORMAT_ASTC_4x4_FLOAT);

      templ.astc_decode_format = PIPE_ASTC_DECODE_FORMAT_UNORM8;
      struct pipe_sampler_view *v_u8 = pctx->create_sampler_view(pctx, rsrc, &templ);
      CHECK(v_u8 &&
            ((struct agx_sampler_view *)v_u8)->format == PIPE_FORMAT_ASTC_4x4);

      templ.astc_decode_format = PIPE_ASTC_DECODE_FORMAT_FLOAT16;
      struct pipe_sampler_view *v_f16 = pctx->create_sampler_view(pctx, rsrc, &templ);
      CHECK(v_f16 && ((struct agx_sampler_view *)v_f16)->format ==
                        PIPE_FORMAT_ASTC_4x4_FLOAT);

      templ.format = PIPE_FORMAT_ASTC_4x4_SRGB;
      templ.astc_decode_format = PIPE_ASTC_DECODE_FORMAT_FLOAT16;
      struct pipe_sampler_view *v_srgb = pctx->create_sampler_view(pctx, rsrc, &templ);
      CHECK(v_srgb && ((struct agx_sampler_view *)v_srgb)->format ==
                         PIPE_FORMAT_ASTC_4x4_SRGB);

      pipe_sampler_view_reference(&v_u8, NULL);
      pipe_sampler_view_reference(&v_f16, NULL);
      pipe_sampler_view_reference(&v_srgb, NULL);
      pipe_resource_reference(&rsrc, NULL);
   }
}

int
main(void)
{
   int fd = open("/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
   CHECK(fd >= 0);

   static const driOptionDescription options[] = {
#include "driinfo_asahi.h"
   };
   driOptionCache info, cache;
   driParseOptionInfo(&info, options, ARRAY_SIZE(options));
   struct pipe_screen_config config = {.options = &cache, .options_info = &info};
   struct pipe_screen *screen = agx_screen_create(fd, NULL, &config);
   CHECK(screen);
   const char *chip_name = agx_chip_name(agx_device(screen)->chip);

   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);

   const struct pipe_resource rt_templ = {
      .target = PIPE_TEXTURE_2D,
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .width0 = 64,
      .height0 = 64,
      .depth0 = 1,
      .array_size = 1,
      .bind = PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW,
   };
   struct pipe_resource *rt = screen->resource_create(screen, &rt_templ);
   CHECK(rt);
   struct pipe_framebuffer_state fb = {
      .width = 64,
      .height = 64,
      .nr_cbufs = 1,
   };
   fb.cbufs[0].texture = rt;
   fb.cbufs[0].format = rt->format;
   pctx->set_framebuffer_state(pctx, &fb);

   const struct pipe_rasterizer_state rs_desc = {
      .fill_front = PIPE_POLYGON_MODE_FILL,
      .fill_back = PIPE_POLYGON_MODE_FILL,
      .depth_clip_near = true,
      .depth_clip_far = true,
   };
   const struct pipe_blend_state bl_desc = {
      .rt[0] = {.colormask = PIPE_MASK_RGBA},
   };
   const struct pipe_depth_stencil_alpha_state zs_desc = {0};
   const struct pipe_viewport_state vp = {
      .scale = {32.0f, 32.0f, 0.5f},
      .translate = {32.0f, 32.0f, 0.5f},
   };
   const struct pipe_scissor_state scissor = {
      .minx = 0, .miny = 0, .maxx = 64, .maxy = 64,
   };
   void *rs = pctx->create_rasterizer_state(pctx, &rs_desc);
   void *bl = pctx->create_blend_state(pctx, &bl_desc);
   void *zs = pctx->create_depth_stencil_alpha_state(pctx, &zs_desc);
   const struct pipe_vertex_element velem = {
      .src_format = PIPE_FORMAT_R32G32_FLOAT,
      .src_stride = 2 * sizeof(float),
   };
   void *ve = pctx->create_vertex_elements_state(pctx, 1, &velem);
   static const float verts[6] = {-1, -1, 3, -1, -1, 3};
   struct pipe_resource *vb = pipe_buffer_create(
      screen, PIPE_BIND_VERTEX_BUFFER, PIPE_USAGE_DEFAULT, sizeof(verts));
   CHECK(vb);
   pipe_buffer_write(pctx, vb, 0, sizeof(verts), verts);
   const struct pipe_vertex_buffer vbuf = {.buffer.resource = vb};
   pctx->set_vertex_buffers(pctx, 1, &vbuf);
   pctx->bind_rasterizer_state(pctx, rs);
   pctx->bind_blend_state(pctx, bl);
   pctx->bind_depth_stencil_alpha_state(pctx, zs);
   pctx->bind_vertex_elements_state(pctx, ve);
   pctx->set_viewport_states(pctx, 0, 1, &vp);
   pctx->set_scissor_states(pctx, 0, 1, &scissor);
   pctx->set_sample_mask(pctx, 0xf);

   void *vs = create_simple_vs(pctx);

   test_atomic_int64_batch_recycling(screen, pctx, vs);
   test_filter_minmax(screen, pctx, vs);
   test_other_extensions(screen, pctx, vs);

   pctx->flush(pctx, NULL, 0);
   pctx->bind_vs_state(pctx, NULL);
   pctx->bind_fs_state(pctx, NULL);
   pctx->bind_vertex_elements_state(pctx, NULL);
   pctx->bind_rasterizer_state(pctx, NULL);
   pctx->bind_blend_state(pctx, NULL);
   pctx->bind_depth_stencil_alpha_state(pctx, NULL);
   pctx->delete_vs_state(pctx, vs);
   pctx->delete_vertex_elements_state(pctx, ve);
   pctx->delete_rasterizer_state(pctx, rs);
   pctx->delete_blend_state(pctx, bl);
   pctx->delete_depth_stencil_alpha_state(pctx, zs);
   pctx->set_vertex_buffers(pctx, 0, NULL);
   pipe_resource_reference(&vb, NULL);
   pipe_resource_reference(&rt, NULL);
   pctx->destroy(pctx);
   screen->destroy(screen);
   driDestroyOptionInfo(&info);
   close(fd);

   printf("gl-exts (%s): ok\n", chip_name);
   return 0;
}
