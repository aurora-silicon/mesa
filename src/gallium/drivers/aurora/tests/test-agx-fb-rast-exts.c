/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* Under the no-op DRM shim, exercise Gallium Aurora framebuffer, MSRTT, and
 * rasterization extensions under assert-enabled (-Db_ndebug=false) builds:
 *  - GL_ARB_sample_locations / GL_NV_sample_locations (ppp_multisamplectl
 *    commit, mid-batch split on change, 1x default center)
 *  - GL_EXT_window_rectangles (8 rects hitting u_blitter save/restore bounds,
 *    GL_INCLUSIVE_EXT with 0 rects, blit save/restore and early no-op)
 *  - PIPE_FORMAT_R9G9B9E5_FLOAT render target + max_varyings / VS max_outputs
 *  - GL_EXT_multisampled_render_to_texture / 2 (direct TBDR, shadow seed +
 *    resolve, MSRTT2 2D depth shadow, and full-batch-table seed eviction)
 * This test does not execute GPU work.
 */
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "aurora/compiler/agx_compile.h"
#include "compiler/nir/nir_builder.h"
#include "pipe/p_context.h"
#include "pipe/p_screen.h"
#include "pipe/p_state.h"
#include "util/driconf.h"
#include "util/u_inlines.h"
#include "util/u_simple_shaders.h"
#include "util/xmlconfig.h"
#include "agx_public.h"
#include "agx_state.h"

#define CHECK(expr)                                                            \
   do {                                                                        \
      if (!(expr)) {                                                           \
         fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #expr);            \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

static void *
create_vs(struct pipe_context *pipe)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "fb-rast-exts VS");
   nir_store_output(&b, nir_imm_vec4(&b, 0, 0, 0, 1), nir_imm_int(&b, 0),
                    .base = 0, .write_mask = 0xf,
                    .io_semantics.location = VARYING_SLOT_POS);
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   struct pipe_shader_state state = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = b.shader,
   };
   void *vs = pipe->create_vs_state(pipe, &state);
   CHECK(vs);
   return vs;
}

static struct pipe_resource *
create_tex2d(struct pipe_screen *screen, enum pipe_format format,
             unsigned size, unsigned samples, unsigned bind)
{
   struct pipe_resource templ = {
      .target = PIPE_TEXTURE_2D,
      .format = format,
      .width0 = size,
      .height0 = size,
      .depth0 = 1,
      .array_size = 1,
      .nr_samples = samples,
      .nr_storage_samples = samples,
      .bind = bind,
   };
   struct pipe_resource *res = screen->resource_create(screen, &templ);
   CHECK(res);
   return res;
}

static void
bind_fb_color(struct pipe_context *pipe, struct pipe_resource *color,
              unsigned fb_samples, struct pipe_resource *zs,
              unsigned zs_samples)
{
   struct pipe_framebuffer_state fb = {
      .width = color->width0,
      .height = color->height0,
      .layers = 1,
      .samples = fb_samples,
      .nr_cbufs = 1,
   };
   fb.cbufs[0] = (struct pipe_surface){
      .texture = color,
      .format = color->format,
      .nr_samples = fb_samples,
   };
   if (zs) {
      fb.zsbuf = (struct pipe_surface){
         .texture = zs,
         .format = zs->format,
         .nr_samples = zs_samples,
      };
   }
   pipe->set_framebuffer_state(pipe, &fb);
}

static void
draw_tri(struct pipe_context *pipe)
{
   struct pipe_draw_info info = {
      .mode = MESA_PRIM_TRIANGLES,
      .instance_count = 1,
   };
   struct pipe_draw_start_count_bias range = {.count = 3};
   pipe->draw_vbo(pipe, &info, 0, NULL, &range, 1);
}

static void
test_sample_locations(struct pipe_screen *screen, struct pipe_context *pipe)
{
   struct agx_context *ctx = agx_context(pipe);
   struct agx_device *dev = agx_device(screen);

   const bool expected_cap =
      !agx_chip_is_agx3d(dev->chip) ||
      (dev->params.features & DRM_ASAHI_FEATURE_G18_SAMPLE_LOCATIONS) != 0;
   CHECK(screen->caps.programmable_sample_locations == expected_cap);

   unsigned gw = 0, gh = 0;
   screen->get_sample_pixel_grid(screen, 4, &gw, &gh);
   CHECK(gw == 1 && gh == 1);

   struct pipe_resource *ms4 = create_tex2d(
      screen, PIPE_FORMAT_R8G8B8A8_UNORM, 32, 4,
      PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW);
   bind_fb_color(pipe, ms4, 4, NULL, 0);

   const uint8_t locs_a[4] = {0x21, 0x63, 0xa5, 0xe7};
   const uint8_t locs_b[4] = {0x12, 0x34, 0x56, 0x78};

   pipe->set_sample_locations(pipe, sizeof(locs_a), locs_a);
   draw_tri(pipe);
   struct agx_batch *b1 = ctx->batch;
   CHECK(b1 && b1->has_sample_locations);
   CHECK(b1->uniforms.ppp_multisamplectl == 0xe7a56321u);

   /* Identical sample locations stay in the same batch. */
   draw_tri(pipe);
   CHECK(ctx->batch == b1);
   CHECK(b1->uniforms.ppp_multisamplectl == 0xe7a56321u);

   /* Changing sample locations mid-batch forces a batch split. */
   const uint64_t gen1 = b1->seqnum;
   pipe->set_sample_locations(pipe, sizeof(locs_b), locs_b);
   draw_tri(pipe);
   struct agx_batch *b2 = ctx->batch;
   CHECK(b2 && b2->has_sample_locations);
   CHECK(b2 != b1 || b2->seqnum != gen1);
   CHECK(b2->uniforms.ppp_multisamplectl == 0x78563412u);

   /* Disabling programmable locations splits and reverts to default 4x. */
   const uint64_t gen2 = b2->seqnum;
   pipe->set_sample_locations(pipe, 0, NULL);
   draw_tri(pipe);
   struct agx_batch *b3 = ctx->batch;
   CHECK(b3 && b3->has_sample_locations);
   CHECK(b3 != b2 || b3->seqnum != gen2);
   CHECK(b3->uniforms.ppp_multisamplectl == 0xeaa26e26u);
   pipe->flush(pipe, NULL, 0);

   /* Single-sampled FBO always keeps center sample position (0x88). */
   struct pipe_resource *s1 = create_tex2d(
      screen, PIPE_FORMAT_R8G8B8A8_UNORM, 32, 1,
      PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW);
   bind_fb_color(pipe, s1, 1, NULL, 0);
   pipe->set_sample_locations(pipe, sizeof(locs_a), locs_a);
   draw_tri(pipe);
   CHECK(ctx->batch && ctx->batch->uniforms.ppp_multisamplectl == 0x88u);
   pipe->set_sample_locations(pipe, 0, NULL);

   const struct pipe_framebuffer_state none = {0};
   pipe->set_framebuffer_state(pipe, &none);
   pipe->flush(pipe, NULL, 0);
   pipe_resource_reference(&ms4, NULL);
   pipe_resource_reference(&s1, NULL);
}

static void
test_window_rectangles(struct pipe_screen *screen, struct pipe_context *pipe)
{
   struct agx_context *ctx = agx_context(pipe);
   CHECK(screen->caps.max_window_rectangles == PIPE_MAX_WINDOW_RECTANGLES);

   struct pipe_resource *src = create_tex2d(
      screen, PIPE_FORMAT_R8G8B8A8_UNORM, 32, 1,
      PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW);
   struct pipe_resource *dst = create_tex2d(
      screen, PIPE_FORMAT_R8G8B8A8_UNORM, 32, 1,
      PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW);
   bind_fb_color(pipe, dst, 1, NULL, 0);

   /* 8 exclusive rects exercises PIPE_MAX_WINDOW_RECTANGLES and u_blitter
    * save/restore bounds assertion under -Db_ndebug=false. */
   struct pipe_scissor_state rects[PIPE_MAX_WINDOW_RECTANGLES];
   for (unsigned i = 0; i < PIPE_MAX_WINDOW_RECTANGLES; ++i) {
      rects[i] = (struct pipe_scissor_state){
         .minx = i * 4, .miny = 0, .maxx = i * 4 + 2, .maxy = 16,
      };
   }
   pipe->set_window_rectangles(pipe, false, PIPE_MAX_WINDOW_RECTANGLES, rects);
   draw_tri(pipe);
   CHECK(ctx->batch && ctx->batch->uniforms.discard_rects != 0);
   CHECK(ctx->num_window_rects == PIPE_MAX_WINDOW_RECTANGLES);
   CHECK(!ctx->window_rects_include);

   struct pipe_blit_info blit = {
      .src = {
         .resource = src,
         .format = src->format,
         .box = {.x = 0, .y = 0, .z = 0, .width = 32, .height = 32, .depth = 1},
      },
      .dst = {
         .resource = dst,
         .format = dst->format,
         .box = {.x = 0, .y = 0, .z = 0, .width = 32, .height = 32, .depth = 1},
      },
      .mask = PIPE_MASK_RGBA,
      .filter = PIPE_TEX_FILTER_NEAREST,
   };
   pipe->blit(pipe, &blit);
   CHECK(ctx->num_window_rects == PIPE_MAX_WINDOW_RECTANGLES);
   CHECK(!ctx->window_rects_include);

   /* Inclusive mode with 0 rectangles encodes 1 empty rect and survives blit. */
   pipe->set_window_rectangles(pipe, true, 0, NULL);
   draw_tri(pipe);
   CHECK(ctx->batch && ctx->batch->uniforms.discard_rects != 0);
   CHECK(ctx->window_rects_include && ctx->num_window_rects == 0);

   pipe->blit(pipe, &blit);
   CHECK(ctx->window_rects_include && ctx->num_window_rects == 0);

   /* Blit with inclusive-0 window rectangles is a no-op. */
   struct pipe_blit_info empty_blit = blit;
   empty_blit.window_rectangle_include = true;
   empty_blit.num_window_rectangles = 0;
   pipe->blit(pipe, &empty_blit);

   /* Clear window rectangles back to inactive. */
   pipe->set_window_rectangles(pipe, false, 0, NULL);
   draw_tri(pipe);
   CHECK(ctx->batch && ctx->batch->uniforms.discard_rects == 0);

   const struct pipe_framebuffer_state none = {0};
   pipe->set_framebuffer_state(pipe, &none);
   pipe->flush(pipe, NULL, 0);
   pipe_resource_reference(&src, NULL);
   pipe_resource_reference(&dst, NULL);
}

static void
test_rgb9e5_and_varyings(struct pipe_screen *screen, struct pipe_context *pipe)
{
   struct agx_device *dev = agx_device(screen);
   struct agx_context *ctx = agx_context(pipe);

   CHECK(screen->is_format_supported(
      screen, PIPE_FORMAT_R9G9B9E5_FLOAT, PIPE_TEXTURE_2D, 0, 0,
      PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW));

   const unsigned expected_vs_out =
      agx_chip_max_vgt_output_components(dev->chip) / 4;
   CHECK(screen->shader_caps[MESA_SHADER_VERTEX].max_outputs ==
         expected_vs_out);
   CHECK(screen->caps.max_varyings == expected_vs_out - 1);

   struct pipe_resource *rgb9e5 = create_tex2d(
      screen, PIPE_FORMAT_R9G9B9E5_FLOAT, 32, 1,
      PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW);
   bind_fb_color(pipe, rgb9e5, 1, NULL, 0);

   union pipe_color_union clear = {.f = {0.5f, 2.0f, 8.0f, 1.0f}};
   pipe->clear(pipe, PIPE_CLEAR_COLOR0, 0, 0, NULL, &clear, 0.0, 0);
   draw_tri(pipe);
   struct agx_batch *batch = ctx->batch;
   CHECK(batch && !batch->native_rejected);

   const struct pipe_framebuffer_state none = {0};
   pipe->set_framebuffer_state(pipe, &none);
   pipe->flush(pipe, NULL, 0);
   pipe_resource_reference(&rgb9e5, NULL);
}

static void
test_msrtt(struct pipe_screen *screen, struct pipe_context *pipe)
{
   struct agx_device *dev = agx_device(screen);
   struct agx_context *ctx = agx_context(pipe);
   CHECK(screen->caps.surface_sample_count);

   /* 1. Direct TBDR MSRTT (non-HAL300) vs shadow fallback (HAL300) on RGBA8. */
   struct pipe_resource *rgba8 = create_tex2d(
      screen, PIPE_FORMAT_R8G8B8A8_UNORM, 32, 1,
      PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW);
   agx_resource_set_valid(agx_resource(rgba8), 0);
   bind_fb_color(pipe, rgba8, 4, NULL, 0);
   draw_tri(pipe);
   struct agx_batch *b_direct = ctx->batch;
   CHECK(b_direct);
   if (agx_chip_hal300_path(dev->chip)) {
      CHECK(!b_direct->msrtt_direct && b_direct->msrtt_shadow_mask == 1);
   } else {
      CHECK(b_direct->msrtt_direct && b_direct->msrtt_shadow_mask == 0);
   }
   pipe->flush(pipe, NULL, 0);
   pipe_resource_reference(&rgba8, NULL);

   /* 2. Shadow MSRTT on RGBA32F with reload seed + post-submit resolve. */
   struct pipe_resource *rgba32f = create_tex2d(
      screen, PIPE_FORMAT_R32G32B32A32_FLOAT, 32, 1,
      PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW);
   agx_resource_set_valid(agx_resource(rgba32f), 0);
   bind_fb_color(pipe, rgba32f, 4, NULL, 0);
   draw_tri(pipe);
   struct agx_batch *b_shadow = ctx->batch;
   CHECK(b_shadow && !b_shadow->msrtt_direct);
   CHECK(b_shadow->msrtt_shadow_mask == BITFIELD_BIT(0));
   CHECK(b_shadow->msrtt_shadow[0].texture != NULL);
   CHECK(b_shadow->load & PIPE_CLEAR_COLOR0);
   pipe->flush(pipe, NULL, 0);
   pipe_resource_reference(&rgba32f, NULL);

   /* 3. MSRTT2 2D depth shadow + resolve. */
   struct pipe_resource *col_d = create_tex2d(
      screen, PIPE_FORMAT_R8G8B8A8_UNORM, 32, 1,
      PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW);
   struct pipe_resource *z32 = create_tex2d(
      screen, PIPE_FORMAT_Z32_FLOAT, 32, 1,
      PIPE_BIND_DEPTH_STENCIL | PIPE_BIND_SAMPLER_VIEW);
   bind_fb_color(pipe, col_d, 4, z32, 4);
   union pipe_color_union black = {.f = {0, 0, 0, 1}};
   pipe->clear(pipe, PIPE_CLEAR_COLOR0 | PIPE_CLEAR_DEPTH, 0, 0, NULL, &black,
               1.0, 0);
   draw_tri(pipe);
   struct agx_batch *b_zs = ctx->batch;
   CHECK(b_zs && !b_zs->msrtt_direct);
   CHECK(b_zs->msrtt_shadow_mask ==
         (BITFIELD_BIT(0) | BITFIELD_BIT(PIPE_MAX_COLOR_BUFS)));
   pipe->flush(pipe, NULL, 0);
   pipe_resource_reference(&col_d, NULL);
   pipe_resource_reference(&z32, NULL);

   /* 4. Full-batch-table MSRTT seed eviction: fill all AGX_MAX_BATCHES slots
    * with active batches where slot 0 (oldest) is a shadowed MSRTT batch that
    * requires a seed blit on flush. Flushing slot 0 must not recursively evict
    * itself or restore a stale ctx->batch pointer. */
   struct pipe_resource *pool_tex[AGX_MAX_BATCHES] = {0};
   pool_tex[0] = create_tex2d(screen, PIPE_FORMAT_R32G32B32A32_FLOAT, 16, 1,
                              PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW);
   agx_resource_set_valid(agx_resource(pool_tex[0]), 0);
   bind_fb_color(pipe, pool_tex[0], 4, NULL, 0);
   draw_tri(pipe);
   struct agx_batch *b0 = ctx->batch;
   CHECK(b0 && b0->msrtt_shadow_mask == BITFIELD_BIT(0));
   CHECK(b0->load & PIPE_CLEAR_COLOR0);

   for (unsigned i = 1; i < AGX_MAX_BATCHES; ++i) {
      pool_tex[i] = create_tex2d(
         screen, PIPE_FORMAT_R8G8B8A8_UNORM, 16, 1,
         PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW);
      bind_fb_color(pipe, pool_tex[i], 1, NULL, 0);
      draw_tri(pipe);
   }
   CHECK(BITSET_COUNT(ctx->batches.active) == AGX_MAX_BATCHES);
   CHECK(agx_batch_is_active(b0));

   /* Flush the oldest active batch while all AGX_MAX_BATCHES slots are full. */
   agx_flush_batch(ctx, b0);
   CHECK(!agx_batch_is_active(b0));
   CHECK(!ctx->batch || agx_batch_is_active(ctx->batch));
   CHECK(BITSET_IS_EMPTY(ctx->msrtt_preparing));
   CHECK(!ctx->in_msrtt_blit);

   const struct pipe_framebuffer_state none = {0};
   pipe->set_framebuffer_state(pipe, &none);
   pipe->flush(pipe, NULL, 0);
   for (unsigned i = 0; i < AGX_MAX_BATCHES; ++i)
      pipe_resource_reference(&pool_tex[i], NULL);
}

int
main(void)
{
   const char *chip = getenv("ASAHI_SHIM_CHIP");
   CHECK(chip);

   int fd = open("/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
   CHECK(fd >= 0);

   static const driOptionDescription descriptions[] = {
#include "driinfo_asahi.h"
   };
   driOptionCache dinfo = {0}, doptions = {0};
   driParseOptionInfo(&dinfo, descriptions, ARRAY_SIZE(descriptions));
   struct pipe_screen_config config = {
      .options = &doptions,
      .options_info = &dinfo,
   };
   struct pipe_screen *screen = agx_screen_create(fd, NULL, &config);
   CHECK(screen);

   struct pipe_context *pipe = screen->context_create(screen, NULL, 0);
   CHECK(pipe);

   struct pipe_viewport_state vp = {
      .scale = {16, 16, 0.5f},
      .translate = {16, 16, 0.5f},
   };
   pipe->set_viewport_states(pipe, 0, 1, &vp);

   struct pipe_blend_state blend = {0};
   blend.rt[0].colormask = PIPE_MASK_RGBA;
   void *blend_cso = pipe->create_blend_state(pipe, &blend);
   pipe->bind_blend_state(pipe, blend_cso);

   struct pipe_depth_stencil_alpha_state dsa = {0};
   void *dsa_cso = pipe->create_depth_stencil_alpha_state(pipe, &dsa);
   pipe->bind_depth_stencil_alpha_state(pipe, dsa_cso);

   struct pipe_rasterizer_state rs = {
      .depth_clip_near = true,
      .depth_clip_far = true,
      .multisample = true,
   };
   void *rs_cso = pipe->create_rasterizer_state(pipe, &rs);
   pipe->bind_rasterizer_state(pipe, rs_cso);

   void *elements = pipe->create_vertex_elements_state(pipe, 0, NULL);
   pipe->bind_vertex_elements_state(pipe, elements);
   void *vs = create_vs(pipe);
   void *fs = util_make_fragment_passthrough_shader(
      pipe, TGSI_SEMANTIC_COLOR, TGSI_INTERPOLATE_CONSTANT, true);
   pipe->bind_vs_state(pipe, vs);
   pipe->bind_fs_state(pipe, fs);

   test_sample_locations(screen, pipe);
   test_window_rectangles(screen, pipe);
   test_rgb9e5_and_varyings(screen, pipe);
   test_msrtt(screen, pipe);

   pipe->bind_rasterizer_state(pipe, NULL);
   pipe->delete_rasterizer_state(pipe, rs_cso);
   pipe->bind_vs_state(pipe, NULL);
   pipe->delete_vs_state(pipe, vs);
   pipe->bind_fs_state(pipe, NULL);
   pipe->delete_fs_state(pipe, fs);
   pipe->bind_blend_state(pipe, NULL);
   pipe->delete_blend_state(pipe, blend_cso);
   pipe->bind_depth_stencil_alpha_state(pipe, NULL);
   pipe->delete_depth_stencil_alpha_state(pipe, dsa_cso);
   pipe->bind_vertex_elements_state(pipe, NULL);
   pipe->delete_vertex_elements_state(pipe, elements);
   pipe->destroy(pipe);
   screen->destroy(screen);
   driDestroyOptionInfo(&dinfo);
   close(fd);
   printf("%s: fb/msrtt/rast extension checks passed (no GPU execution)\n",
          chip);
   return 0;
}
