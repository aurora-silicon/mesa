/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* Regression test for out-of-memory handling in pipe_upload_constant_buffer0()
 * and u_upload_alloc() (aurora-silicon/mesa#4621):
 *
 * 1. pipe_upload_constant_buffer0() must not memcpy() through a NULL pointer
 *    when u_upload_alloc() fails on GEM_CREATE ENOMEM; it must unbind constant
 *    buffer 0 and report failure to its caller.
 * 2. u_upload_alloc() rollover OOM must release the detached old upload slab
 *    instead of leaking it, and must clear *outbuf to NULL so callers reusing
 *    a vertex/constant buffer struct do not observe a stale resource pointer.
 * 3. If a draw proceeds with an unbound cb0 on a shader that reads cb0 (such
 *    as the scissor clear-quad fragment shader), Aurora drops the batch cleanly
 *    with PIPE_UNKNOWN_CONTEXT_RESET and remains usable once memory returns.
 */
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <unistd.h>
#include <xf86drm.h>

#include "compiler/glsl_types.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "drm-uapi/asahi_drm.h"
#include "pipe/p_context.h"
#include "pipe/p_screen.h"
#include "pipe/p_state.h"
#include "util/driconf.h"
#include "util/u_inlines.h"
#include "util/u_upload_mgr.h"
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

static bool fail_gem_create;
static unsigned gem_create_failures;
static unsigned submits;

int
drmIoctl(int fd, unsigned long request, void *arg)
{
   if (request == DRM_IOCTL_ASAHI_GEM_CREATE && fail_gem_create) {
      gem_create_failures++;
      errno = ENOMEM;
      return -1;
   }

   int ret;
   do {
      ret = ioctl(fd, request, arg);
   } while (ret == -1 && (errno == EINTR || errno == EAGAIN));

   submits += request == DRM_IOCTL_ASAHI_SUBMIT && !ret;
   return ret;
}

static struct pipe_shader_state
finish_shader(nir_builder *b)
{
   nir_shader_gather_info(b->shader, b->impl);
   return (struct pipe_shader_state){
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = b->shader,
   };
}

static void *
create_vs(struct pipe_context *pctx)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX,
                                                  &agx_nir_options, "clear_vs");
   nir_def *x = nir_u2f32(&b, nir_load_vertex_id(&b));
   nir_variable *pos = nir_create_variable_with_location(
      b.shader, nir_var_shader_out, VARYING_SLOT_POS, glsl_vec4_type());
   nir_store_var(&b, pos,
                 nir_vec4(&b, x, x, nir_imm_float(&b, 0), nir_imm_float(&b, 1)),
                 0xf);
   struct pipe_shader_state state = finish_shader(&b);
   return pctx->create_vs_state(pctx, &state);
}

static void *
create_clearcolor_fs(struct pipe_context *pctx)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                  &agx_nir_options, "clear_fs");
   b.shader->info.num_ubos = 1;
   nir_def *color =
      nir_load_ubo(&b, 4, 32, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
                   .align_mul = 16, .align_offset = 0, .range_base = 0,
                   .range = 16);
   nir_variable *out = nir_create_variable_with_location(
      b.shader, nir_var_shader_out, FRAG_RESULT_DATA0, glsl_vec4_type());
   nir_store_var(&b, out, color, 0xf);
   struct pipe_shader_state state = finish_shader(&b);
   return pctx->create_fs_state(pctx, &state);
}

static void
test_pipe_upload_constbuf0_oom(struct pipe_screen *screen)
{
   CHECK(screen->caps.prefer_real_buffer_in_constbuf0);

   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);
   struct agx_context *ctx = agx_context(pctx);

   const float clear_color[4] = {0.25f, 0.5f, 0.75f, 1.0f};
   struct pipe_constant_buffer cb = {
      .user_buffer = clear_color,
      .buffer_size = sizeof(clear_color),
   };

   /* 1. Cold uploader OOM: exact 16-byte clear-color upload path from #4621. */
   agx_bo_cache_evict_all(agx_device(screen));
   struct pipe_resource *releasebuf = (struct pipe_resource *)(uintptr_t)0x1;
   gem_create_failures = 0;
   fail_gem_create = true;

   CHECK(!pipe_upload_constant_buffer0(pctx, MESA_SHADER_FRAGMENT, &cb,
                                       &releasebuf));

   fail_gem_create = false;
   CHECK(gem_create_failures > 0);
   CHECK(releasebuf == NULL);
   CHECK(!(ctx->stage[MESA_SHADER_FRAGMENT].cb_mask & BITFIELD_BIT(0)));

   /* 2. Bind a valid cb0, then force a rollover OOM on const_uploader.
    * The stale cb0 binding must be cleared and the old upload slab must not
    * be leaked when u_upload_alloc_buffer() fails. */
   releasebuf = NULL;
   CHECK(pipe_upload_constant_buffer0(pctx, MESA_SHADER_FRAGMENT, &cb,
                                      &releasebuf));
   CHECK(ctx->stage[MESA_SHADER_FRAGMENT].cb_mask & BITFIELD_BIT(0));
   struct pipe_resource *old_slab = NULL;
   pipe_resource_reference(&old_slab, ctx->stage[MESA_SHADER_FRAGMENT].cb[0].buffer);
   CHECK(old_slab != NULL);
   pipe_resource_release(pctx, releasebuf);

   /* Request more than the slab width so u_upload_alloc() must roll over. */
   const unsigned big_size = old_slab->width0 + 64;
   uint8_t *big_data = calloc(1, big_size);
   CHECK(big_data != NULL);
   struct pipe_constant_buffer big_cb = {
      .user_buffer = big_data,
      .buffer_size = big_size,
   };

   agx_bo_cache_evict_all(agx_device(screen));
   releasebuf = (struct pipe_resource *)(uintptr_t)0x1;
   fail_gem_create = true;

   CHECK(!pipe_upload_constant_buffer0(pctx, MESA_SHADER_FRAGMENT, &big_cb,
                                       &releasebuf));

   fail_gem_create = false;
   free(big_data);
   CHECK(releasebuf == NULL);
   CHECK(!(ctx->stage[MESA_SHADER_FRAGMENT].cb_mask & BITFIELD_BIT(0)));
   /* Both the uploader and cb0 binding must have dropped their references on
    * old_slab, leaving only our local reference. */
   CHECK(old_slab->reference.count == 1);
   pipe_resource_reference(&old_slab, NULL);

   pctx->destroy(pctx);
}

static void
test_u_upload_alloc_oom_state(struct pipe_screen *screen)
{
   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);

   /* Prime stream_uploader with a slab and keep an extra ref to detect leaks. */
   struct pipe_resource *slab = NULL;
   unsigned off = 0;
   void *ptr = NULL;
   u_upload_alloc_ref(pctx->stream_uploader, 0, 64, 16, &off, &slab, &ptr);
   CHECK(slab && ptr);
   u_upload_unmap(pctx->stream_uploader);
   CHECK(slab->reference.count >= 2);

   /* Trigger a rollover allocation that fails with ENOMEM while passing a
    * non-NULL stale outbuf pointer (as u_vbuf / vl_compositor can). */
   struct pipe_resource *outbuf = slab;
   struct pipe_resource *releasebuf = (struct pipe_resource *)(uintptr_t)0x1;
   void *fail_ptr = (void *)(uintptr_t)0x1;
   unsigned fail_off = 0;
   const unsigned big_size = slab->width0 + 64;

   agx_bo_cache_evict_all(agx_device(screen));
   fail_gem_create = true;
   u_upload_alloc(pctx->stream_uploader, 0, big_size, 16, &fail_off, &outbuf,
                  &releasebuf, &fail_ptr);
   fail_gem_create = false;

   CHECK(fail_ptr == NULL);
   CHECK(fail_off == ~0u);
   CHECK(outbuf == NULL);
   CHECK(releasebuf == NULL);
   /* The old slab must have been released on rollover failure, leaving only
    * our local reference. */
   CHECK(slab->reference.count == 1);

   pipe_resource_reference(&slab, NULL);
   pctx->destroy(pctx);
}

static void
test_clear_cb0_oom_recovery(struct pipe_screen *screen)
{
   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);
   struct agx_context *ctx = agx_context(pctx);

   const struct pipe_resource rt_templ = {
      .target = PIPE_TEXTURE_2D,
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .width0 = 64,
      .height0 = 64,
      .depth0 = 1,
      .array_size = 1,
      .bind = PIPE_BIND_RENDER_TARGET,
   };
   struct pipe_resource *rt = screen->resource_create(screen, &rt_templ);
   CHECK(rt);

   const struct pipe_rasterizer_state rast = {
      .depth_clip_near = true,
      .depth_clip_far = true,
      .point_size = 1,
      .line_width = 1,
   };
   const struct pipe_blend_state blend = {.max_rt = 0, .rt[0].colormask = 0xf};
   const struct pipe_depth_stencil_alpha_state depth = {0};
   const struct pipe_viewport_state vp = {
      .scale = {32, 32, 0.5},
      .translate = {32, 32, 0.5},
   };
   const struct pipe_framebuffer_state fb = {
      .width = 64,
      .height = 64,
      .layers = 1,
      .nr_cbufs = 1,
      .cbufs[0] = {.texture = rt, .format = rt->format},
   };

   void *cso_rast = pctx->create_rasterizer_state(pctx, &rast);
   void *cso_blend = pctx->create_blend_state(pctx, &blend);
   void *cso_depth = pctx->create_depth_stencil_alpha_state(pctx, &depth);
   void *cso_ve = pctx->create_vertex_elements_state(pctx, 0, NULL);
   void *vs = create_vs(pctx);
   void *fs = create_clearcolor_fs(pctx);
   CHECK(cso_rast && cso_blend && cso_depth && cso_ve && vs && fs);

   pctx->bind_rasterizer_state(pctx, cso_rast);
   pctx->bind_blend_state(pctx, cso_blend);
   pctx->bind_depth_stencil_alpha_state(pctx, cso_depth);
   pctx->bind_vertex_elements_state(pctx, cso_ve);
   pctx->set_framebuffer_state(pctx, &fb);
   pctx->set_viewport_states(pctx, 0, 1, &vp);
   pctx->set_sample_mask(pctx, ~0u);
   pctx->bind_vs_state(pctx, vs);
   pctx->bind_fs_state(pctx, fs);

   util_queue_finish(&agx_screen(screen)->shader_compiler_queue);
   agx_bo_cache_evict_all(agx_device(screen));

   const float clear_color[4] = {0.1f, 0.2f, 0.3f, 1.0f};
   struct pipe_constant_buffer cb = {
      .user_buffer = clear_color,
      .buffer_size = sizeof(clear_color),
   };
   struct pipe_resource *releasebuf = NULL;

   /* Simulate cb0 upload OOM followed by a draw on a cb0-reading FS. */
   fail_gem_create = true;
   CHECK(!pipe_upload_constant_buffer0(pctx, MESA_SHADER_FRAGMENT, &cb,
                                       &releasebuf));
   fail_gem_create = false;
   CHECK(!(ctx->stage[MESA_SHADER_FRAGMENT].cb_mask & BITFIELD_BIT(0)));

   const struct pipe_draw_info info = {
      .mode = MESA_PRIM_TRIANGLE_STRIP,
      .instance_count = 1,
   };
   const struct pipe_draw_start_count_bias direct = {.count = 4};
   pctx->draw_vbo(pctx, &info, 0, NULL, &direct, 1);
   pctx->flush(pctx, NULL, 0);

   CHECK(!p_atomic_read(&ctx->any_faults));
   CHECK(pctx->get_device_reset_status(pctx) == PIPE_UNKNOWN_CONTEXT_RESET);

   /* Once memory returns, uploading cb0 and drawing succeeds cleanly. */
   const unsigned before = submits;
   CHECK(pipe_upload_constant_buffer0(pctx, MESA_SHADER_FRAGMENT, &cb,
                                      &releasebuf));
   CHECK(ctx->stage[MESA_SHADER_FRAGMENT].cb_mask & BITFIELD_BIT(0));
   pctx->draw_vbo(pctx, &info, 0, NULL, &direct, 1);
   pctx->flush(pctx, NULL, 0);
   pipe_resource_release(pctx, releasebuf);
   CHECK(submits > before);
   CHECK(!p_atomic_read(&ctx->any_faults));

   pctx->bind_vs_state(pctx, NULL);
   pctx->bind_fs_state(pctx, NULL);
   pctx->delete_vs_state(pctx, vs);
   pctx->delete_fs_state(pctx, fs);
   pctx->delete_rasterizer_state(pctx, cso_rast);
   pctx->delete_blend_state(pctx, cso_blend);
   pctx->delete_depth_stencil_alpha_state(pctx, cso_depth);
   pctx->delete_vertex_elements_state(pctx, cso_ve);
   pipe_resource_reference(&rt, NULL);
   pctx->destroy(pctx);
}

int
main(int argc, char **argv)
{
   setvbuf(stdout, NULL, _IOLBF, 0);
   glsl_type_singleton_init_or_ref();
   int fd = open("/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
   CHECK(fd >= 0);

   static const driOptionDescription descriptions[] = {
#include "driinfo_asahi.h"
   };
   driOptionCache info, options;
   driParseOptionInfo(&info, descriptions, ARRAY_SIZE(descriptions));
   const struct pipe_screen_config config = {
      .options = &options,
      .options_info = &info,
   };
   struct pipe_screen *screen = agx_screen_create(fd, NULL, &config);
   CHECK(screen);

   test_pipe_upload_constbuf0_oom(screen);
   test_u_upload_alloc_oom_state(screen);
   test_clear_cb0_oom_recovery(screen);

   screen->destroy(screen);
   driDestroyOptionInfo(&info);
   glsl_type_singleton_decref();
   close(fd);
   fprintf(stderr, "upload oom: ok\n");
   return 0;
}
