/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* The kernels of a tessellated draw go into the compute stream of the batch.
 * The stream has a fixed size. Draw more in one render than it holds and check,
 * in the streams as submitted, that every draw has all of its kernels.
 *
 * usage: asahi-tess-stream, under the no-op DRM shim
 */
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aurora/lib/agx3_cdm_decode_core.h"
#include "compiler/glsl_types.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "pipe/p_context.h"
#include "pipe/p_screen.h"
#include "pipe/p_state.h"
#include "util/driconf.h"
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

static struct pipe_context *pctx;
static struct agx_context *ctx;

static void
store_output(nir_builder *b, gl_varying_slot slot, nir_def *value)
{
   nir_variable *var = nir_create_variable_with_location(
      b->shader, nir_var_shader_out, slot, glsl_vec4_type());
   nir_store_var(b, var, value, 0xf);
}

static struct pipe_shader_state
finish(nir_builder *b)
{
   nir_shader_gather_info(b->shader, b->impl);
   return (struct pipe_shader_state){
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = b->shader,
   };
}

static void *
create_vs(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX,
                                                  &agx_nir_options, "vs");
   nir_def *id = nir_load_vertex_id(&b);
   nir_def *x = nir_u2f32(&b, id);
   store_output(&b, VARYING_SLOT_POS,
                nir_vec4(&b, x, x, nir_imm_float(&b, 0), nir_imm_float(&b, 1)));
   store_output(&b, VARYING_SLOT_VAR0, nir_replicate(&b, x, 4));
   struct pipe_shader_state state = finish(&b);
   return pctx->create_vs_state(pctx, &state);
}

static void *
create_tes(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_TESS_EVAL,
                                                  &agx_nir_options, "tes");
   b.shader->info.tess._primitive_mode = TESS_PRIMITIVE_TRIANGLES;
   b.shader->info.tess.spacing = TESS_SPACING_EQUAL;
   nir_def *coord = nir_load_tess_coord(&b);
   nir_def *pos =
      nir_vec4(&b, nir_channel(&b, coord, 0), nir_channel(&b, coord, 1),
               nir_imm_float(&b, 0), nir_imm_float(&b, 1));
   store_output(&b, VARYING_SLOT_POS, pos);
   store_output(&b, VARYING_SLOT_VAR0, pos);
   struct pipe_shader_state state = finish(&b);
   return pctx->create_tes_state(pctx, &state);
}

static void *
create_fs(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                  &agx_nir_options, "fs");
   nir_variable *in = nir_create_variable_with_location(
      b.shader, nir_var_shader_in, VARYING_SLOT_VAR0, glsl_vec4_type());
   nir_variable *out = nir_create_variable_with_location(
      b.shader, nir_var_shader_out, FRAG_RESULT_DATA0, glsl_vec4_type());
   nir_store_var(&b, out, nir_load_var(&b, in), 0xf);
   struct pipe_shader_state state = finish(&b);
   return pctx->create_fs_state(pctx, &state);
}

#define PATCHES 100

static void
draw(void)
{
   const struct pipe_draw_info info = {
      .mode = MESA_PRIM_PATCHES,
      .instance_count = 1,
   };
   const struct pipe_draw_start_count_bias direct = {.count = 3 * PATCHES};
   pctx->draw_vbo(pctx, &info, 0, NULL, &direct, 1);
}

/* How many draws have all their kernels in a stream */
static unsigned
count_draws(struct agx_bo *bo)
{
   const enum agx_chip chip = agx_device(pctx->screen)->chip;
   const uint8_t *p = agx_bo_map(bo), *end = p + bo->size;
   unsigned vs = 0, tcs = 0, tess = 0, sums = 0;
   struct agx3_cdm_decoded_record r;

   do {
      CHECK(agx3_cdm_decode_one(chip, p, end - p, &r));
      p += r.length;
      if (r.kind != AGX3_CDM_RECORD_LAUNCH)
         continue;
      const uint32_t x = r.data.launch.global_size[0];
      const uint32_t local = r.data.launch.local_size[0];
      sums += local == 1024 ? x / 1024 : 0;
      vs += local == 64 && x == 3 * PATCHES;
      tcs += local != 64 && x == 3 * PATCHES;
      tess += local == 64 && x == PATCHES;
   } while (r.kind != AGX3_CDM_RECORD_STREAM_TERMINATE);

   CHECK(vs == tcs && vs == sums && 2 * vs == tess);
   return vs;
}

static void
bind_target(struct pipe_resource *rt)
{
   const struct pipe_framebuffer_state fb = {
      .width = 64,
      .height = 64,
      .layers = 1,
      .nr_cbufs = 1,
      .cbufs[0] = {.texture = rt, .format = rt->format},
   };
   pctx->set_framebuffer_state(pctx, &fb);
}

static void
run(struct pipe_screen *screen)
{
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

   const struct pipe_rasterizer_state rast = {
      .depth_clip_near = true,
      .depth_clip_far = true,
      .point_size = 1,
      .line_width = 1,
   };
   const struct pipe_blend_state blend = {.rt[0].colormask = 0xf};
   const struct pipe_depth_stencil_alpha_state depth = {0};
   const struct pipe_viewport_state vp = {
      .scale = {32, 32, 0.5},
      .translate = {32, 32, 0.5},
   };
   pctx->bind_rasterizer_state(pctx,
                               pctx->create_rasterizer_state(pctx, &rast));
   pctx->bind_blend_state(pctx, pctx->create_blend_state(pctx, &blend));
   pctx->bind_depth_stencil_alpha_state(
      pctx, pctx->create_depth_stencil_alpha_state(pctx, &depth));
   pctx->bind_vertex_elements_state(
      pctx, pctx->create_vertex_elements_state(pctx, 0, NULL));
   pctx->set_viewport_states(pctx, 0, 1, &vp);
   pctx->set_sample_mask(pctx, ~0u);
   pctx->set_patch_vertices(pctx, 3);
   pctx->set_tess_state(pctx, (float[]){2, 2, 2, 2}, (float[]){2, 2});
   pctx->bind_vs_state(pctx, create_vs());
   pctx->bind_tes_state(pctx, create_tes());
   pctx->bind_fs_state(pctx, create_fs());
   bind_target(rt);

   /* More than the stream holds: a new batch goes on, and no draw is lost. */
   enum { MANY = 6000 };
   struct agx_bo *stream = NULL;
   unsigned streams = 0, found = 0;
   for (unsigned i = 0; i <= MANY; ++i) {
      if (i < MANY) {
         draw();
         CHECK(ctx->batch && !ctx->batch->native_rejected);
         CHECK(!agx_batch_alloc_failed(ctx->batch));
         if (ctx->batch->cdm.bo == stream)
            continue;
      } else {
         pctx->flush(pctx, NULL, 0);
      }
      if (stream) {
         found += count_draws(stream);
         agx_bo_unreference(agx_device(screen), stream);
      }
      if (i < MANY) {
         stream = ctx->batch->cdm.bo;
         agx_bo_reference(stream);
         streams++;
      }
   }
   printf("%u draws: found %u in %u streams\n", MANY, found, streams);
   CHECK(found == MANY && streams > 1);
   CHECK(pctx->get_device_reset_status(pctx) == PIPE_NO_RESET);
}

int
main(void)
{
   setvbuf(stdout, NULL, _IOLBF, 0);
   glsl_type_singleton_init_or_ref();
   const int fd = open("/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
   CHECK(fd >= 0);
   static const driOptionDescription descriptions[] = {
#include "driinfo_asahi.h"
   };
   driOptionCache info, options;
   driParseOptionInfo(&info, descriptions, ARRAY_SIZE(descriptions));
   driParseConfigFiles(&options, &info,
                       &(driConfigFileParseParams){.driverName = "asahi"});
   const struct pipe_screen_config config = {
      .options = &options,
      .options_info = &info,
   };
   struct pipe_screen *screen = agx_screen_create(fd, NULL, &config);
   CHECK(screen);
   pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);
   ctx = agx_context(pctx);
   run(screen);
   printf("tessellation stream: PASS\n");
   return 0;
}
