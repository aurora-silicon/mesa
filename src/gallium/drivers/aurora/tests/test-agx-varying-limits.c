/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* Verify Gallium varying cap exposure and draw-path admission across GPU
 * generations under the no-op DRM shim:
 *  - caps.max_varyings matches the 24-vector VS->FS interface limit (96
 *    components, bounded by agx_chip_max_uvs_user_words() / 4) without
 *    altering the existing per-stage limits (VS 24, FS 32),
 *  - smooth vec4 varyings at 15, 16, 17, 23 and 24 vectors compile, link and
 *    encode without draw refusal on AGX2, native AGX3 (G15/G16/G17P), M5
 *    (HAL300) and M6 (G18G), while 25 vectors is cleanly rejected at GLSL ES
 *    link time against the advertised 24-vector / 96-component limit,
 *  - mixed interpolation (matching the WebGL 2 material layout: smooth, flat
 *    float/int and noperspective), gl_FragCoord.zw, gl_PointSize + 8
 *    gl_ClipDistance, unused vertex outputs > 64 words, all-flat /
 *    all-noperspective 24-vector layouts, 96-component flat-integer + smooth
 *    split layouts (matching two dmat3-sized flat blocks plus 15 smooth
 *    vec4s) and transform feedback (64 captured components from a 24-vector
 *    VS) all admit cleanly,
 *  - on M5, the HAL300 profile admits up to the hardware UVS/CF ceiling (31
 *    smooth vec4s = 124 user words, 125 CF registers) and cleanly refuses
 *    oversized layouts (32 smooth vec4s = 128 user words > 125).
 */
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_xfb_info.h"
#include "pipe/p_context.h"
#include "pipe/p_screen.h"
#include "pipe/p_state.h"
#include "util/driconf.h"
#include "util/u_inlines.h"
#include "util/xmlconfig.h"
#include "agx_public.h"
#include "agx_state.h"
#include "aurora/lib/agx_chip.h"
#ifdef HAVE_AGX_GLSL_LINKER
#include "varying-glsl-link.h"
#endif

#define CHECK(expr)                                                            \
   do {                                                                        \
      if (!(expr)) {                                                           \
         fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #expr);            \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

enum vary_mode {
   VARY_SMOOTH,
   VARY_FLAT,
   VARY_LINEAR,
};

struct vary_spec {
   unsigned comps;
   enum vary_mode mode;
   bool integer;
};

static nir_shader *
build_vs_from_specs(const char *name, const struct vary_spec *specs,
                    unsigned count, bool write_psiz, unsigned clip_count,
                    unsigned xfb_vec4_count)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX,
                                                  &agx_nir_options, "%s", name);
   nir_def *vid = nir_u2f32(&b, nir_load_vertex_id(&b));
   nir_store_output(&b,
                    nir_vec4(&b, vid, vid, nir_imm_float(&b, 0.25f),
                             nir_imm_float(&b, 1.0f)),
                    nir_imm_int(&b, 0), .base = 0, .write_mask = 0xf,
                    .io_semantics.location = VARYING_SLOT_POS,
                    .io_semantics.num_slots = 1,
                    .src_type = nir_type_float32);

   unsigned base = 1;
   for (unsigned i = 0; i < count; ++i) {
      nir_def *comps[4];
      for (unsigned c = 0; c < specs[i].comps; ++c) {
         if (specs[i].integer) {
            comps[c] = nir_iadd_imm(&b, nir_load_vertex_id(&b), i * 4 + c + 1);
         } else {
            comps[c] = nir_fadd_imm(&b, vid, (float)(i * 4 + c + 1) * 0.01f);
         }
      }
      nir_def *val = nir_vec(&b, comps, specs[i].comps);
      nir_io_xfb xfb = {0};
      if (i < xfb_vec4_count) {
         CHECK(specs[i].comps == 4);
         xfb.out[0].num_components = 4;
         xfb.out[0].buffer = 0;
         xfb.out[0].offset = i * 4;
      }
      nir_store_output(&b, val, nir_imm_int(&b, 0), .base = base++,
                       .write_mask = BITFIELD_MASK(specs[i].comps),
                       .io_semantics.location = VARYING_SLOT_VAR0 + i,
                       .io_semantics.num_slots = 1,
                       .io_xfb = xfb,
                       .src_type = specs[i].integer ? nir_type_int32
                                                    : nir_type_float32);
   }

   if (write_psiz) {
      nir_store_output(&b, nir_imm_float(&b, 4.0f), nir_imm_int(&b, 0),
                       .base = base++, .write_mask = 0x1,
                       .io_semantics.location = VARYING_SLOT_PSIZ,
                       .io_semantics.num_slots = 1,
                       .src_type = nir_type_float32);
   }

   if (clip_count) {
      b.shader->info.clip_distance_array_size = clip_count;
      for (unsigned c = 0; c < clip_count; ++c) {
         nir_def *d = nir_fadd_imm(&b, vid, 0.5f + 0.1f * c);
         nir_store_output(&b, d, nir_imm_int(&b, 0), .base = base + c / 4,
                          .component = c % 4, .write_mask = 0x1,
                          .io_semantics.location =
                             VARYING_SLOT_CLIP_DIST0 + c / 4,
                          .io_semantics.num_slots = 1,
                          .src_type = nir_type_float32);
      }
   }

   if (xfb_vec4_count) {
      b.shader->info.xfb_stride[0] = xfb_vec4_count * 4;
      nir_gather_xfb_info_from_intrinsics(b.shader);
   }

   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   return b.shader;
}

static nir_shader *
build_fs_from_specs(const char *name, const struct vary_spec *specs,
                    unsigned count, bool read_fragcoord_zw)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                  &agx_nir_options, "%s", name);
   nir_def *bary_smooth = NULL;
   nir_def *bary_linear = NULL;
   nir_def *sum = nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 1.0f);

   if (read_fragcoord_zw) {
      nir_def *fc = nir_load_frag_coord(&b);
      sum = nir_fadd(&b, sum, fc);
   }

   for (unsigned i = 0; i < count; ++i) {
      nir_def *in;
      if (specs[i].mode == VARY_FLAT) {
         in = nir_load_input(&b, specs[i].comps, 32, nir_imm_int(&b, 0),
                             .base = i,
                             .io_semantics.location = VARYING_SLOT_VAR0 + i,
                             .io_semantics.num_slots = 1,
                             .dest_type = specs[i].integer ? nir_type_int32
                                                           : nir_type_float32);
      } else if (specs[i].mode == VARY_LINEAR) {
         if (!bary_linear) {
            bary_linear = nir_load_barycentric_pixel(
               &b, 32, .interp_mode = INTERP_MODE_NOPERSPECTIVE);
         }
         in = nir_load_interpolated_input(
            &b, specs[i].comps, 32, bary_linear, nir_imm_int(&b, 0), .base = i,
            .io_semantics.location = VARYING_SLOT_VAR0 + i,
            .io_semantics.num_slots = 1, .dest_type = nir_type_float32);
      } else {
         if (!bary_smooth) {
            bary_smooth = nir_load_barycentric_pixel(
               &b, 32, .interp_mode = INTERP_MODE_SMOOTH);
         }
         in = nir_load_interpolated_input(
            &b, specs[i].comps, 32, bary_smooth, nir_imm_int(&b, 0), .base = i,
            .io_semantics.location = VARYING_SLOT_VAR0 + i,
            .io_semantics.num_slots = 1, .dest_type = nir_type_float32);
      }

      if (specs[i].integer)
         in = nir_i2f32(&b, in);

      nir_def *padded[4] = {
         nir_channel(&b, in, 0),
         specs[i].comps > 1 ? nir_channel(&b, in, 1) : nir_imm_float(&b, 0.0f),
         specs[i].comps > 2 ? nir_channel(&b, in, 2) : nir_imm_float(&b, 0.0f),
         specs[i].comps > 3 ? nir_channel(&b, in, 3) : nir_imm_float(&b, 0.0f),
      };
      sum = nir_fadd(&b, sum, nir_vec4(&b, padded[0], padded[1], padded[2],
                                       padded[3]));
   }

   nir_store_output(&b, sum, nir_imm_int(&b, 0), .base = 0, .write_mask = 0xf,
                    .io_semantics.location = FRAG_RESULT_DATA0,
                    .io_semantics.num_slots = 1,
                    .src_type = nir_type_float32);
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   return b.shader;
}

static void
run_draw_case(struct pipe_context *pipe, const char *label, nir_shader *vs_nir,
              nir_shader *fs_nir, const struct pipe_stream_output_info *so_info,
              uint32_t expected_counts_32, bool check_counts,
              bool expect_refused)
{
   struct pipe_shader_state vs_state = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = vs_nir,
   };
   if (so_info)
      vs_state.stream_output = *so_info;
   struct pipe_shader_state fs_state = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = fs_nir,
   };

   void *vs = pipe->create_vs_state(pipe, &vs_state);
   void *fs = pipe->create_fs_state(pipe, &fs_state);
   CHECK(vs && fs);
   pipe->bind_vs_state(pipe, vs);
   pipe->bind_fs_state(pipe, fs);

   struct agx_context *ctx = agx_context(pipe);
   struct agx_device *dev = agx_device(pipe->screen);
   struct agx_batch *batch = agx_get_batch(ctx);
   const unsigned draws_before = batch->draws;
   const unsigned refused_before = batch->draws_refused;

   struct pipe_draw_info info = {
      .mode = MESA_PRIM_TRIANGLES,
      .instance_count = 1,
   };
   struct pipe_draw_start_count_bias draw = {.count = 3};
   pipe->draw_vbo(pipe, &info, 0, NULL, &draw, 1);

   if (expect_refused) {
      CHECK(batch->draws_refused == refused_before + 1);
      CHECK(batch->draws == draws_before);
   } else {
      CHECK(ctx->batch == batch);
      CHECK(batch->draws_refused == refused_before);
      CHECK(!batch->native_rejected);
      CHECK(batch->draws == draws_before + 1);
      CHECK(ctx->vs != NULL);
      CHECK(ctx->vs->uvs.user_size <= agx_chip_max_uvs_user_words(dev->chip));
      CHECK(ctx->vs->uvs.size <= agx_chip_max_uvs_words(dev->chip));
      if (check_counts) {
         if (batch->linked_varyings.counts_32.opaque[0] != expected_counts_32) {
            fprintf(stderr, "%s: expected counts_32=%#x, got %#x\n", label,
                    expected_counts_32,
                    batch->linked_varyings.counts_32.opaque[0]);
            exit(1);
         }
         CHECK(batch->linked_varyings.counts_16.opaque[0] == 0);
      }
   }

   pipe->flush(pipe, NULL, 0);
   printf("%s: PASS%s\n", label, expect_refused ? " (cleanly refused)" : "");

   pipe->bind_vs_state(pipe, NULL);
   pipe->bind_fs_state(pipe, NULL);
   pipe->delete_vs_state(pipe, vs);
   pipe->delete_fs_state(pipe, fs);
}

static void
run_uniform_vec4_case(struct pipe_context *pipe, const char *label,
                      unsigned count, enum vary_mode mode,
                      bool read_fragcoord_zw, bool write_psiz,
                      unsigned clip_count, bool fs_unused,
                      bool expect_refused)
{
   struct vary_spec specs[32];
   CHECK(count <= ARRAY_SIZE(specs));
   for (unsigned i = 0; i < count; ++i) {
      specs[i] = (struct vary_spec){.comps = 4, .mode = mode};
   }

   nir_shader *vs =
      build_vs_from_specs(label, specs, count, write_psiz, clip_count, 0);
   nir_shader *fs = build_fs_from_specs(label, specs, fs_unused ? 0 : count,
                                        read_fragcoord_zw);
   const unsigned shift =
      mode == VARY_SMOOTH ? 0 : mode == VARY_FLAT ? 8 : 16;
   const uint32_t expected_counts = (count * 4u) << shift;
   run_draw_case(pipe, label, vs, fs, NULL, expected_counts,
                 !fs_unused && clip_count == 0, expect_refused);
}

static void
run_mixed_material_case(struct pipe_context *pipe)
{
   /* Mirrors the 21-varying (66-component) mixed material shader layout from
    * issue #5356, adding a noperspective vector so all three interpolation
    * modes coexist above the old 16-vector limit.
    */
   static const struct vary_spec specs[] = {
      {4, VARY_SMOOTH, false}, {2, VARY_SMOOTH, false}, {2, VARY_SMOOTH, false},
      {3, VARY_SMOOTH, false}, {3, VARY_SMOOTH, false}, {3, VARY_SMOOTH, false},
      {3, VARY_SMOOTH, false}, {4, VARY_SMOOTH, false}, {4, VARY_SMOOTH, false},
      {4, VARY_SMOOTH, false}, {4, VARY_SMOOTH, false}, {4, VARY_FLAT, false},
      {3, VARY_SMOOTH, false}, {3, VARY_LINEAR, false}, {2, VARY_FLAT, false},
      {4, VARY_FLAT, false},   {4, VARY_FLAT, true},    {3, VARY_SMOOTH, false},
      {3, VARY_SMOOTH, false}, {1, VARY_SMOOTH, false}, {3, VARY_SMOOTH, false},
   };

   unsigned smooth = 0, flat = 0, linear = 0;
   for (unsigned i = 0; i < ARRAY_SIZE(specs); ++i) {
      if (specs[i].mode == VARY_SMOOTH)
         smooth += specs[i].comps;
      else if (specs[i].mode == VARY_FLAT)
         flat += specs[i].comps;
      else
         linear += specs[i].comps;
   }
   CHECK(smooth == 49 && flat == 14 && linear == 3);

   nir_shader *vs =
      build_vs_from_specs("mixed_material_vs", specs, ARRAY_SIZE(specs), false,
                          0, 0);
   nir_shader *fs =
      build_fs_from_specs("mixed_material_fs", specs, ARRAY_SIZE(specs), true);
   const uint32_t expected_counts = smooth | (flat << 8) | (linear << 16);
   run_draw_case(pipe, "mixed-material-21var-66comp-fragcoord", vs, fs, NULL,
                 expected_counts, true, false);
}

static void
run_double_split_case(struct pipe_context *pipe)
{
   /* 9 flat ivec4 slots (36 32-bit components, matching the component budget
    * of two lowered dmat3 blocks) plus 15 smooth vec4 varyings (60
    * components) = 96 total user components.
    */
   struct vary_spec specs[24];
   unsigned n = 0;
   for (unsigned i = 0; i < 9; ++i)
      specs[n++] = (struct vary_spec){.comps = 4, .mode = VARY_FLAT, .integer = true};
   for (unsigned i = 0; i < 15; ++i)
      specs[n++] = (struct vary_spec){.comps = 4, .mode = VARY_SMOOTH, .integer = false};
   CHECK(n == 24);

   nir_shader *vs =
      build_vs_from_specs("double_split_vs", specs, n, false, 0, 0);
   nir_shader *fs = build_fs_from_specs("double_split_fs", specs, n, false);
   run_draw_case(pipe, "double-split-96comp", vs, fs, NULL,
                 60u | (36u << 8), true, false);
}

static void
run_xfb_24vec4_case(struct pipe_screen *screen, struct pipe_context *pipe)
{
   /* Output 24 vec4 varyings while capturing 16 vec4s (64 components =
    * PIPE_MAX_SO_OUTPUTS) via transform feedback.
    */
   struct vary_spec specs[24];
   for (unsigned i = 0; i < 24; ++i)
      specs[i] = (struct vary_spec){.comps = 4, .mode = VARY_SMOOTH};

   struct pipe_stream_output_info so_info = {
      .num_outputs = 16,
      .stride = {16 * 4},
   };
   for (unsigned i = 0; i < 16; ++i) {
      so_info.output[i] = (struct pipe_stream_output){
         .register_index = i + 1,
         .start_component = 0,
         .num_components = 4,
         .output_buffer = 0,
         .dst_offset = i * 4,
      };
   }

   const unsigned buf_size = 3 * 16 * 4 * sizeof(uint32_t);
   struct pipe_resource *xfb_buf = pipe_buffer_create(
      screen, PIPE_BIND_STREAM_OUTPUT, PIPE_USAGE_DEFAULT, buf_size);
   CHECK(xfb_buf);
   struct pipe_stream_output_target *so =
      pipe->create_stream_output_target(pipe, xfb_buf, 0, buf_size);
   CHECK(so);
   uint32_t offset = 0;
   pipe->set_stream_output_targets(pipe, 1, &so, &offset, MESA_PRIM_TRIANGLES);

   nir_shader *vs =
      build_vs_from_specs("xfb_24vec4_vs", specs, 24, false, 0, 16);
   nir_shader *fs = build_fs_from_specs("xfb_24vec4_fs", specs, 24, false);
   run_draw_case(pipe, "xfb-16cap-24vec4", vs, fs, &so_info, 96u, false, false);

   pipe->set_stream_output_targets(pipe, 0, NULL, NULL, MESA_PRIM_TRIANGLES);
   pipe_so_target_reference(&so, NULL);
   pipe_resource_reference(&xfb_buf, NULL);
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
   struct pipe_screen_config config = {
      .options = &options,
      .options_info = &info,
   };
   struct pipe_screen *screen = agx_screen_create(fd, NULL, &config);
   CHECK(screen);

   struct agx_device *dev = agx_device(screen);

   /* Advertised varying cap must match the VS->FS interface budget (24) while
    * preserving existing stage limits and staying within the chip's user UVS
    * capacity.
    */
   CHECK(screen->shader_caps[MESA_SHADER_VERTEX].max_outputs == 24);
   CHECK(screen->shader_caps[MESA_SHADER_FRAGMENT].max_inputs == 32);
   CHECK(screen->caps.max_varyings == 24);
   CHECK(screen->caps.max_varyings <=
         agx_chip_max_uvs_user_words(dev->chip) / 4);

   struct pipe_context *pipe = screen->context_create(screen, NULL, 0);
   CHECK(pipe);

   struct pipe_resource templ = {
      .target = PIPE_TEXTURE_2D,
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .width0 = 64,
      .height0 = 64,
      .depth0 = 1,
      .array_size = 1,
      .bind = PIPE_BIND_RENDER_TARGET,
   };
   struct pipe_resource *rt = screen->resource_create(screen, &templ);
   CHECK(rt);

   struct pipe_framebuffer_state fb = {
      .width = 64,
      .height = 64,
      .layers = 1,
      .nr_cbufs = 1,
      .cbufs[0] =
         {
            .texture = rt,
            .format = PIPE_FORMAT_R8G8B8A8_UNORM,
            .level = 0,
            .first_layer = 0,
            .last_layer = 0,
         },
   };
   pipe->set_framebuffer_state(pipe, &fb);

   struct pipe_viewport_state vp = {
      .scale = {32.0f, 32.0f, 0.5f},
      .translate = {32.0f, 32.0f, 0.5f},
   };
   pipe->set_viewport_states(pipe, 0, 1, &vp);

   struct pipe_rasterizer_state rast = {
      .depth_clip_near = 1,
      .depth_clip_far = 1,
      .front_ccw = 1,
   };
   void *rast_so = pipe->create_rasterizer_state(pipe, &rast);
   pipe->bind_rasterizer_state(pipe, rast_so);

   struct pipe_blend_state blend = {
      .rt[0].colormask = PIPE_MASK_RGBA,
   };
   void *blend_so = pipe->create_blend_state(pipe, &blend);
   pipe->bind_blend_state(pipe, blend_so);

   struct pipe_depth_stencil_alpha_state dsa = {0};
   void *dsa_so = pipe->create_depth_stencil_alpha_state(pipe, &dsa);
   pipe->bind_depth_stencil_alpha_state(pipe, dsa_so);

   void *ve = pipe->create_vertex_elements_state(pipe, 0, NULL);
   pipe->bind_vertex_elements_state(pipe, ve);

   const unsigned counts[] = {15, 16, 17, 23, 24};
   for (unsigned i = 0; i < ARRAY_SIZE(counts); ++i) {
      char label[64];
      snprintf(label, sizeof(label), "smooth-%u-vec4", counts[i]);
      run_uniform_vec4_case(pipe, label, counts[i], VARY_SMOOTH, false, false,
                            0, false, false);
   }

#ifdef HAVE_AGX_GLSL_LINKER
   /* Verify the GLSL ES linker boundary against screen->caps.max_varyings and
    * screen->shader_caps[MESA_SHADER_VERTEX].max_outputs: 15, 16, 17, 23 and
    * 24 vec4 varyings link cleanly, while 25 vec4s (100 output components >
    * 96) is rejected as the negative control.
    */
   for (unsigned i = 0; i < ARRAY_SIZE(counts); ++i) {
      char log[256] = {0};
      const bool linked = agx_test_glsl_link_vec4_varyings(
         screen, counts[i], true, 24, log, sizeof(log));
      if (!linked) {
         fprintf(stderr, "glsl-es3-link-%u-vec4 unexpectedly failed: %s\n",
                 counts[i], log);
         exit(1);
      }
      printf("glsl-es3-link-%u-vec4: PASS\n", counts[i]);
   }
   {
      char log[256] = {0};
      const bool linked = agx_test_glsl_link_vec4_varyings(
         screen, 25, true, 24, log, sizeof(log));
      CHECK(!linked);
      CHECK(strstr(log, "too many output vectors (25 > 24)") != NULL);
      printf("glsl-es3-link-25-vec4: PASS (cleanly rejected)\n");
   }
   {
      char log[256] = {0};
      CHECK(agx_test_glsl_link_vec4_varyings(screen, 24, false, 24, log,
                                             sizeof(log)));
      printf("glsl-es1-link-24-vec4-cap: PASS\n");
      CHECK(!agx_test_glsl_link_vec4_varyings(screen, 25, false, 24, log,
                                              sizeof(log)));
      CHECK(strstr(log, "too many output vectors (25 > 24)") != NULL);
      printf("glsl-es1-link-25-vec4: PASS (cleanly rejected)\n");
   }
#endif

   run_mixed_material_case(pipe);
   run_uniform_vec4_case(pipe, "smooth-24-vec4-fragcoord-zw", 24, VARY_SMOOTH,
                         true, false, 0, false, false);
   run_uniform_vec4_case(pipe, "smooth-24-vec4-psiz-8clip", 24, VARY_SMOOTH,
                         false, true, 8, false, false);
   run_uniform_vec4_case(pipe, "unused-24-vec4-outputs", 24, VARY_SMOOTH, false,
                         false, 0, true, false);
   run_uniform_vec4_case(pipe, "flat-24-vec4", 24, VARY_FLAT, false, false, 0,
                         false, false);
   run_uniform_vec4_case(pipe, "linear-24-vec4", 24, VARY_LINEAR, false, false,
                         0, false, false);
   run_double_split_case(pipe);
   run_xfb_24vec4_case(screen, pipe);

   if (agx_chip_g17_m5(dev->chip)) {
      /* Hardware UVS/CF ceiling on M5: 31 smooth vec4s (124 user words <= 125,
       * 125 CF registers <= 127) admit; a VS exporting 32 vec4s (128 user
       * words > 125) paired with a valid 1-vec4 FS reaches the M5 encoder and
       * is cleanly refused by the max_user_words check.
       */
      run_uniform_vec4_case(pipe, "m5-ceiling-31-vec4", 31, VARY_SMOOTH, false,
                            false, 0, false, false);

      struct vary_spec specs[32];
      for (unsigned i = 0; i < 32; ++i)
         specs[i] = (struct vary_spec){.comps = 4, .mode = VARY_SMOOTH};
      nir_shader *vs =
         build_vs_from_specs("m5_overflow_vs", specs, 32, false, 0, 0);
      nir_shader *fs =
         build_fs_from_specs("m5_overflow_fs", specs, 1, false);
      run_draw_case(pipe, "m5-overflow-128comp-vs", vs, fs, NULL, 0, false,
                    true);
   }

   pipe->bind_rasterizer_state(pipe, NULL);
   pipe->bind_blend_state(pipe, NULL);
   pipe->bind_depth_stencil_alpha_state(pipe, NULL);
   pipe->bind_vertex_elements_state(pipe, NULL);
   pipe->delete_rasterizer_state(pipe, rast_so);
   pipe->delete_blend_state(pipe, blend_so);
   pipe->delete_depth_stencil_alpha_state(pipe, dsa_so);
   pipe->delete_vertex_elements_state(pipe, ve);
   pipe_resource_reference(&rt, NULL);
   pipe->destroy(pipe);
   screen->destroy(screen);
   close(fd);
   return 0;
}
