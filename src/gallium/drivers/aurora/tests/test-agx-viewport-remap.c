/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Viewport remapping for viewports whose guard band reaches outside the
 * hardware window-coordinate range (run under the no-op DRM shim, one run per
 * chip).
 */
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "aurora/compiler/agx_compile.h"
#include "aurora/lib/agx3c_va.h"
#include "aurora/lib/agx_ppp_viewport_payload_core.h"
#include "aurora/lib/agx_vdm_ppp_state_core.h"
#include "aurora/lib/agx_vdm_state_update_core.h"
#include "compiler/nir/nir_builder.h"
#include "pipe/p_context.h"
#include "pipe/p_screen.h"
#include "pipe/p_state.h"
#include "util/driconf.h"
#include "util/u_inlines.h"
#include "util/u_math.h"
#include "util/u_simple_shaders.h"
#include "util/xmlconfig.h"
#include "agx_bo.h"
#include "agx_public.h"
#include "agx_state.h"

#define CHECK(cond)                                                            \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

#define SIZE 128

static struct pipe_context *pctx;
static enum agx_chip chip;

static const void *
batch_data(struct agx_batch *batch, uint64_t address, size_t size)
{
   util_dynarray_foreach(&batch->pool.bos, struct agx_bo *, bo) {
      const uint64_t base = (*bo)->va->addr;
      if (address >= base && address - base <= (*bo)->size &&
          size <= (*bo)->size - (address - base))
         return (const uint8_t *)agx_bo_map(*bo) + (address - base);
   }
   CHECK(!"address owned by batch pool");
   return NULL;
}

static bool
hal300_viewport(struct agx_batch *batch, const uint8_t *start,
                struct agx_ppp_viewport_payload_fields *out)
{
   const uint8_t *end = batch->vdm.current, *cur = start;
   bool found = false;

   for (; cur + AGX_VDM_STATE_UPDATE_LENGTH <= end; cur += 4) {
      uint32_t word;
      memcpy(&word, cur, sizeof(word));
      if (word == AGX_VDM_STATE_UPDATE_HEADER)
         break;
   }
   if (cur + AGX_VDM_STATE_UPDATE_LENGTH > end)
      return false;

   for (cur += AGX_VDM_STATE_UPDATE_LENGTH;
        cur + AGX_VDM_PPP_STATE_CORE_LENGTH <= end;
        cur += AGX_VDM_PPP_STATE_CORE_LENGTH) {
      uint64_t address;
      uint32_t words;
      if (!agx_vdm_ppp_state_core_unpack(
             chip, cur, AGX_VDM_PPP_STATE_CORE_LENGTH, &address, &words))
         break;

      if (agx_ppp_viewport_payload_core_unpack(
             chip, batch_data(batch, AGX_M5_DRIVER_BASE + address, words * 4),
             words * 4, out))
         return true;
   }
   return found;
}

static nir_shader *
build_gs_vp1(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_GEOMETRY, &agx_nir_options, "gs-vp1");
   b.shader->info.gs.input_primitive = MESA_PRIM_TRIANGLES;
   b.shader->info.gs.output_primitive = MESA_PRIM_TRIANGLE_STRIP;
   b.shader->info.gs.vertices_in = 3;
   b.shader->info.gs.vertices_out = 3;
   b.shader->info.gs.invocations = 1;
   b.shader->info.gs.active_stream_mask = 1;

   nir_variable *in_pos = nir_variable_create(
      b.shader, nir_var_shader_in,
      glsl_array_type(glsl_vec4_type(), 3, 0), "in_pos");
   in_pos->data.location = VARYING_SLOT_POS;

   nir_variable *out_pos = nir_create_variable_with_location(
      b.shader, nir_var_shader_out, VARYING_SLOT_POS, glsl_vec4_type());
   nir_variable *out_col = nir_create_variable_with_location(
      b.shader, nir_var_shader_out, VARYING_SLOT_VAR0, glsl_vec4_type());
   nir_variable *out_vp = nir_create_variable_with_location(
      b.shader, nir_var_shader_out, VARYING_SLOT_VIEWPORT, glsl_int_type());

   for (unsigned i = 0; i < 3; ++i) {
      nir_store_var(&b, out_pos, nir_load_array_var_imm(&b, in_pos, i), 0xf);
      nir_store_var(&b, out_col, nir_imm_vec4(&b, 1, 0, 0, 1), 0xf);
      nir_store_var(&b, out_vp, nir_imm_int(&b, 1), 0x1);
      nir_emit_vertex(&b, 0);
   }
   nir_end_primitive(&b, 0);

   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   return b.shader;
}

static struct pipe_viewport_state
make_vp(float x, float y, float w, float h)
{
   return (struct pipe_viewport_state){
      .scale = {0.5f * w, 0.5f * h, 0.5f},
      .translate = {x + 0.5f * w, y + 0.5f * h, 0.5f},
      .swizzle_x = PIPE_VIEWPORT_SWIZZLE_POSITIVE_X,
      .swizzle_y = PIPE_VIEWPORT_SWIZZLE_POSITIVE_Y,
      .swizzle_z = PIPE_VIEWPORT_SWIZZLE_POSITIVE_Z,
      .swizzle_w = PIPE_VIEWPORT_SWIZZLE_POSITIVE_W,
   };
}

static void
draw_one(struct agx_batch **batch_out, const uint8_t **start_out)
{
   struct agx_context *ctx = agx_context(pctx);
   struct agx_batch *batch = agx_get_batch(ctx);
   const unsigned draws = batch->draws, refused = batch->draws_refused;
   const uint8_t *start = batch->vdm.current;

   const struct pipe_draw_info info = {.mode = MESA_PRIM_TRIANGLES,
                                       .instance_count = 1};
   const struct pipe_draw_start_count_bias range = {.count = 3};
   pctx->draw_vbo(pctx, &info, 0, NULL, &range, 1);
   CHECK(ctx->batch == batch && batch->draws == draws + 1 &&
         batch->draws_refused == refused);

   if (batch_out)
      *batch_out = batch;
   if (start_out)
      *start_out = start;
}

static bool
feq(float a, float b)
{
   return fabsf(a - b) <= 1e-6f;
}

int
main(void)
{
   int fd = open("/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
   CHECK(fd >= 0);
   static const driOptionDescription descriptions[] = {
#include "driinfo_asahi.h"
   };
   driOptionCache info, options;
   driParseOptionInfo(&info, descriptions, ARRAY_SIZE(descriptions));
   struct pipe_screen_config config = {.options = &options,
                                       .options_info = &info};
   struct pipe_screen *screen = agx_screen_create(fd, NULL, &config);
   CHECK(screen);
   chip = agx_device(screen)->chip;
   pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);
   struct agx_context *ctx = agx_context(pctx);

   struct pipe_resource tmpl = {
      .target = PIPE_TEXTURE_2D,
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .width0 = SIZE,
      .height0 = SIZE,
      .depth0 = 1,
      .array_size = 1,
      .nr_samples = 1,
      .bind = PIPE_BIND_RENDER_TARGET,
   };
   struct pipe_resource *rt = screen->resource_create(screen, &tmpl);
   CHECK(rt);
   struct pipe_framebuffer_state fb = {
      .width = SIZE,
      .height = SIZE,
      .nr_cbufs = 1,
      .cbufs[0] = {.texture = rt, .format = rt->format},
   };
   pctx->set_framebuffer_state(pctx, &fb);

   static const float verts[3][8] = {
      {-1, -1, 0, 1, 1, 0, 0, 1},
      {1, -1, 0, 1, 1, 0, 0, 1},
      {0, 1, 0, 1, 1, 0, 0, 1},
   };
   struct pipe_resource *vb = pipe_buffer_create(
      screen, PIPE_BIND_VERTEX_BUFFER, PIPE_USAGE_DEFAULT, sizeof(verts));
   CHECK(vb);
   pipe_buffer_write(pctx, vb, 0, sizeof(verts), verts);
   const struct pipe_vertex_buffer vbuf = {.buffer.resource = vb};
   pctx->set_vertex_buffers(pctx, 1, &vbuf);
   const struct pipe_vertex_element velems[2] = {
      {.src_format = PIPE_FORMAT_R32G32B32A32_FLOAT, .src_stride = 32},
      {.src_offset = 16, .src_format = PIPE_FORMAT_R32G32B32A32_FLOAT, .src_stride = 32},
   };
   void *ve = pctx->create_vertex_elements_state(pctx, 2, velems);
   const enum tgsi_semantic sems[2] = {TGSI_SEMANTIC_POSITION,
                                       TGSI_SEMANTIC_GENERIC};
   const unsigned idxs[2] = {0, 0};
   void *vs = util_make_vertex_passthrough_shader(pctx, 2, sems, idxs, false);
   void *fs = util_make_fragment_passthrough_shader(
      pctx, TGSI_SEMANTIC_GENERIC, TGSI_INTERPOLATE_PERSPECTIVE, false);
   void *gs = pctx->create_gs_state(
      pctx, &(struct pipe_shader_state){.type = PIPE_SHADER_IR_NIR,
                                        .ir.nir = build_gs_vp1()});
   const struct pipe_blend_state blend = {.rt[0].colormask = PIPE_MASK_RGBA};
   void *bs = pctx->create_blend_state(pctx, &blend);
   const struct pipe_depth_stencil_alpha_state zsa = {0};
   void *zs = pctx->create_depth_stencil_alpha_state(pctx, &zsa);
   const struct pipe_rasterizer_state rast = {
      .front_ccw = true,
      .depth_clip_near = true,
      .depth_clip_far = true,
      .clip_halfz = true,
      .line_width = 1.0f,
   };
   void *rs = pctx->create_rasterizer_state(pctx, &rast);
   CHECK(ve && vs && fs && gs && bs && zs && rs);

   pctx->bind_vertex_elements_state(pctx, ve);
   pctx->bind_vs_state(pctx, vs);
   pctx->bind_fs_state(pctx, fs);
   pctx->bind_blend_state(pctx, bs);
   pctx->bind_depth_stencil_alpha_state(pctx, zs);
   pctx->bind_rasterizer_state(pctx, rs);
   pctx->set_sample_mask(pctx, 0xf);

   /* 1. Normal viewport: no remap, hardware gets exact API transform. */
   const struct pipe_viewport_state normal = make_vp(0, 0, SIZE, SIZE);
   pctx->set_viewport_states(pctx, 0, 1, &normal);
   CHECK(ctx->viewport_remap_mask == 0);
   struct agx_batch *batch = NULL;
   const uint8_t *start = NULL;
   draw_one(&batch, &start);
   CHECK(!ctx->vs_viewport_remap);
   CHECK(batch->uniforms.viewport_remap == 0);
   CHECK(batch->viewport_remap_count == 0);
   if (agx_chip_hal300_path(chip)) {
      struct agx_ppp_viewport_payload_fields vp = {0};
      CHECK(hal300_viewport(batch, start, &vp));
      CHECK(vp.viewport_count == 1);
      CHECK(vp.viewports[0].translate_x == fui(64.0f));
      CHECK(vp.viewports[0].scale_x == fui(64.0f));
      CHECK(vp.viewports[0].translate_y == fui(64.0f));
      CHECK(vp.viewports[0].scale_y == fui(64.0f));
   }

   /* 2. Far-negative X viewport (Y still fits): X remaps to [0, 16384], Y unchanged. */
   const struct pipe_viewport_state far1 = make_vp(-12000, -2000, 14000, 4000);
   pctx->set_viewport_states(pctx, 0, 1, &far1);
   CHECK(ctx->viewport_remap_mask == 1);
   draw_one(&batch, &start);
   CHECK(ctx->vs_viewport_remap);
   CHECK(batch->uniforms.viewport_remap != 0);
   CHECK(batch->viewport_remap_count == 1);
   const uint64_t addr1 = batch->uniforms.viewport_remap;
   const struct agx_viewport_remap *r1 =
      batch_data(batch, addr1, sizeof(*r1));
   CHECK(feq(r1->scale[0], 7000.0f / 8192.0f));
   CHECK(feq(r1->offset[0], (-5000.0f - 8192.0f) / 8192.0f));
   CHECK(feq(r1->scale[1], 1.0f) && feq(r1->offset[1], 0.0f));
   if (agx_chip_hal300_path(chip)) {
      struct agx_ppp_viewport_payload_fields vp = {0};
      CHECK(hal300_viewport(batch, start, &vp));
      CHECK(vp.viewport_count == 1);
      CHECK(vp.viewports[0].translate_x == fui(8192.0f));
      CHECK(vp.viewports[0].scale_x == fui(8192.0f));
      CHECK(vp.viewports[0].translate_y == fui(0.0f));
      CHECK(vp.viewports[0].scale_y == fui(2000.0f));
   }

   /* 3. Consecutive remapped pan: table address & contents must update. */
   const struct pipe_viewport_state far2 = make_vp(-9500, -1800, 12000, 3600);
   pctx->set_viewport_states(pctx, 0, 1, &far2);
   CHECK(ctx->viewport_remap_mask == 1);
   draw_one(&batch, &start);
   CHECK(ctx->vs_viewport_remap);
   CHECK(batch->uniforms.viewport_remap != 0);
   CHECK(batch->uniforms.viewport_remap != addr1);
   const struct agx_viewport_remap *r2 =
      batch_data(batch, batch->uniforms.viewport_remap, sizeof(*r2));
   CHECK(feq(r2->scale[0], 6000.0f / 8192.0f));
   CHECK(feq(r2->offset[0], (-3500.0f - 8192.0f) / 8192.0f));

   /* 3b. Flush and draw again in a fresh/reused batch without changing the
    *     viewport: the new batch must re-upload into its own pool. */
   pctx->flush(pctx, NULL, 0);
   draw_one(&batch, &start);
   CHECK(ctx->vs_viewport_remap);
   CHECK(batch->uniforms.viewport_remap != 0);
   CHECK(batch->viewport_remap_count == 1);
   const struct agx_viewport_remap *r2_reused =
      batch_data(batch, batch->uniforms.viewport_remap, sizeof(*r2_reused));
   CHECK(feq(r2_reused->scale[0], 6000.0f / 8192.0f));
   CHECK(feq(r2_reused->offset[0], (-3500.0f - 8192.0f) / 8192.0f));

   /* 4. Negative-scale (flipped-Y) out-of-range viewport. */
   const struct pipe_viewport_state flipped = make_vp(0, 10000, SIZE, -20000);
   pctx->set_viewport_states(pctx, 0, 1, &flipped);
   CHECK(ctx->viewport_remap_mask == 1);
   draw_one(&batch, &start);
   const struct agx_viewport_remap *rf =
      batch_data(batch, batch->uniforms.viewport_remap, sizeof(*rf));
   CHECK(feq(rf->scale[0], 1.0f) && feq(rf->offset[0], 0.0f));
   CHECK(feq(rf->scale[1], -10000.0f / 8192.0f));
   CHECK(feq(rf->offset[1], (0.0f - 8192.0f) / 8192.0f));
   if (agx_chip_hal300_path(chip)) {
      struct agx_ppp_viewport_payload_fields vp = {0};
      CHECK(hal300_viewport(batch, start, &vp));
      CHECK(vp.viewports[0].translate_y == fui(8192.0f));
      CHECK(vp.viewports[0].scale_y == fui(8192.0f));
   }

   /* 5. Multi-viewport: vp0 normal, vp1 disjoint in API space but remapped to
    *    [0, 16384] in hardware space (overlaps vp0 on G18G). */
   const struct pipe_viewport_state vps[2] = {
      make_vp(0, 0, SIZE, SIZE),
      make_vp(-12000, 0, 11000, SIZE),
   };
   pctx->set_viewport_states(pctx, 0, 2, vps);
   CHECK(ctx->viewport_remap_mask == 2);

   /* Single-viewport VS must ignore out-of-range vp1 and stay off remap. */
   draw_one(&batch, &start);
   CHECK(!ctx->vs_viewport_remap);
   CHECK(batch->uniforms.viewport_remap == 0);

   /* GS writing gl_ViewportIndex=1 must upload all 16 remap entries and, on
    * G18G, mark hardware viewports as overlapping (control bit 0). */
   if (!agx_chip_g17_m5(chip)) {
      pctx->bind_gs_state(pctx, gs);
      draw_one(&batch, &start);
      CHECK(batch->uniforms.viewport_remap != 0);
      CHECK(batch->viewport_remap_count == AGX_MAX_VIEWPORTS);
      const struct agx_viewport_remap *rm =
         batch_data(batch, batch->uniforms.viewport_remap,
                    AGX_MAX_VIEWPORTS * sizeof(*rm));
      CHECK(feq(rm[0].scale[0], 1.0f) && feq(rm[0].offset[0], 0.0f));
      CHECK(feq(rm[1].scale[0], 5500.0f / 8192.0f));
      CHECK(feq(rm[1].offset[0], (-6500.0f - 8192.0f) / 8192.0f));
      if (agx_chip_is_agx3d(chip)) {
         struct agx_ppp_viewport_payload_fields vp = {0};
         CHECK(hal300_viewport(batch, start, &vp));
         CHECK(vp.viewport_count == AGX_MAX_VIEWPORTS);
         CHECK(vp.viewports[1].translate_x == fui(8192.0f));
         CHECK(vp.viewports[1].scale_x == fui(8192.0f));
         CHECK(vp.viewport_control_raw == 1);
      }
      pctx->bind_gs_state(pctx, NULL);
   }

   /* 6. Return to all-normal viewports: remap clears cleanly. */
   const struct pipe_viewport_state both_normal[2] = {normal, normal};
   pctx->set_viewport_states(pctx, 0, 2, both_normal);
   CHECK(ctx->viewport_remap_mask == 0);
   draw_one(&batch, &start);
   CHECK(!ctx->vs_viewport_remap);
   CHECK(batch->uniforms.viewport_remap == 0);
   CHECK(batch->viewport_remap_count == 0);

   pctx->flush(pctx, NULL, 0);
   pctx->bind_vertex_elements_state(pctx, NULL);
   pctx->bind_vs_state(pctx, NULL);
   pctx->bind_fs_state(pctx, NULL);
   pctx->bind_blend_state(pctx, NULL);
   pctx->bind_depth_stencil_alpha_state(pctx, NULL);
   pctx->bind_rasterizer_state(pctx, NULL);
   pctx->delete_vertex_elements_state(pctx, ve);
   pctx->delete_vs_state(pctx, vs);
   pctx->delete_fs_state(pctx, fs);
   pctx->delete_gs_state(pctx, gs);
   pctx->delete_blend_state(pctx, bs);
   pctx->delete_depth_stencil_alpha_state(pctx, zs);
   pctx->delete_rasterizer_state(pctx, rs);
   pipe_resource_reference(&vb, NULL);
   pipe_resource_reference(&rt, NULL);
   pctx->destroy(pctx);
   screen->destroy(screen);
   close(fd);
   return 0;
}
