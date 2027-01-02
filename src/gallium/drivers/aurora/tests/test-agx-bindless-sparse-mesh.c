/* Copyright 2027 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 */

/* Unit tests for Gallium aurora modern GL 4.6 / GLES 3.2 extensions:
 * - GL_ARB_bindless_texture: texture/image handles, custom border residency,
 *   share-group cross-context deletion while resident, bindless FS + CS draws
 * - GL_ARB_sparse_buffer & GL_ARB_sparse_texture{,2,_clamp}: virtual page size
 *   queries, sparse buffer/2D/3D allocation + commit/uncommit + invalid box
 *   rejection, sparse texture lookup draw
 * - GL_EXT_mesh_shader: capability gating across G13G (absent), G17P (SW task
 *   + >524k multi-launch), and G17S/G18G (M5 HW task + replay); direct mesh,
 *   direct task+mesh with payload + per-primitive outputs, indirect +
 *   multi-draw-count, and pipeline statistics queries
 *
 * Runs under the no-op DRM shim (with ASAHI_SHIM_M5_EXPECT_VALID=1 on G17S),
 * validating command-stream packing and VM_BIND calls without GPU execution.
 */

#include <fcntl.h>
#include <stdint.h>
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
#include "agx_bindless.h"
#include "agx_mesh.h"
#include "agx_public.h"
#include "agx_sparse.h"
#include "agx_state.h"

#define CHECK(expr)                                                            \
   do {                                                                        \
      if (!(expr)) {                                                           \
         fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__,      \
                 #expr);                                                       \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

static struct pipe_resource *
create_tex2d(struct pipe_screen *screen, unsigned w, unsigned h,
             unsigned last_level, unsigned bind, unsigned flags)
{
   const struct pipe_resource templ = {
      .target = PIPE_TEXTURE_2D,
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .width0 = w,
      .height0 = h,
      .depth0 = 1,
      .array_size = 1,
      .last_level = last_level,
      .nr_samples = 1,
      .nr_storage_samples = 1,
      .bind = bind,
      .flags = flags,
   };
   return screen->resource_create(screen, &templ);
}

static void *
create_bindless_fs(struct pipe_context *pipe)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "bindless FS");
   b.shader->info.internal = false;
   b.shader->info.io_lowered = true;
   b.shader->info.num_ubos = 1;

   nir_def *handle =
      nir_load_ubo(&b, 1, 64, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
                   .align_mul = 8, .range_base = 0, .range = 8);
   nir_def *uv = nir_imm_vec2(&b, 0.5f, 0.5f);

   nir_tex_instr *tex = nir_tex_instr_create(b.shader, 3);
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->op = nir_texop_tex;
   tex->dest_type = nir_type_float32;
   tex->coord_components = 2;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, uv);
   tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, handle);
   tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_sampler_handle, handle);
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(&b, &tex->instr);

   nir_store_output(&b, &tex->def, nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_DATA0);

   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));

   struct pipe_shader_state state = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = b.shader,
   };
   void *fs = pipe->create_fs_state(pipe, &state);
   CHECK(fs);
   return fs;
}

static void *
create_bindless_cs(struct pipe_context *pipe)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "bindless CS");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 1;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.num_ubos = 1;

   nir_def *handle =
      nir_load_ubo(&b, 1, 64, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
                   .align_mul = 8, .range_base = 0, .range = 8);
   nir_bindless_image_store(
      &b, handle, nir_imm_ivec4(&b, 0, 0, 0, 0), nir_imm_int(&b, 0),
      nir_imm_vec4(&b, 0.25f, 0.5f, 0.75f, 1.0f), nir_imm_int(&b, 0),
      .image_dim = GLSL_SAMPLER_DIM_2D, .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .src_type = nir_type_float32);

   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));

   struct pipe_compute_state state = {
      .ir_type = PIPE_SHADER_IR_NIR,
      .prog = b.shader,
   };
   void *cs = pipe->create_compute_state(pipe, &state);
   CHECK(cs);
   return cs;
}

static void *
create_sparse_fs(struct pipe_context *pipe)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "sparse lookup FS");
   b.shader->info.internal = false;
   b.shader->info.io_lowered = true;

   nir_tex_instr *tex = nir_tex_instr_create(b.shader, 1);
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->op = nir_texop_tex;
   tex->dest_type = nir_type_float32;
   tex->coord_components = 2;
   tex->texture_index = 0;
   tex->sampler_index = 0;
   tex->is_sparse = true;
   tex->src[0] =
      nir_tex_src_for_ssa(nir_tex_src_coord, nir_imm_vec2(&b, 0.25f, 0.25f));
   nir_def_init(&tex->instr, &tex->def, 5, 32);
   nir_builder_instr_insert(&b, &tex->instr);
   BITSET_SET(b.shader->info.textures_used, 0);

   nir_def *resident = nir_is_sparse_texels_resident(&b, 1,
                                                     nir_channel(&b, &tex->def, 4));
   nir_def *rgb = nir_channels(&b, &tex->def, 0x7);
   nir_def *alpha = nir_bcsel(&b, resident, nir_imm_float(&b, 1.0f),
                              nir_imm_float(&b, 0.0f));
   nir_def *out = nir_vec4(&b, nir_channel(&b, rgb, 0), nir_channel(&b, rgb, 1),
                           nir_channel(&b, rgb, 2), alpha);
   nir_store_output(&b, out, nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_DATA0);

   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));

   struct pipe_shader_state state = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = b.shader,
   };
   void *fs = pipe->create_fs_state(pipe, &state);
   CHECK(fs);
   return fs;
}

static void *
create_task_shader(struct pipe_context *pipe)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_TASK, &agx_nir_options, "test TS");
   b.shader->info.internal = false;
   b.shader->info.io_lowered = true;
   b.shader->info.workgroup_size[0] = 1;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.task_payload_size = 16;

   nir_store_task_payload(&b, nir_imm_vec4(&b, 0.25f, 0.5f, 0.75f, 1.0f),
                          nir_imm_int(&b, 0), .base = 0, .write_mask = 0xf,
                          .align_mul = 16);
   nir_launch_mesh_workgroups(&b, nir_imm_ivec3(&b, 1, 1, 1));

   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));

   struct pipe_shader_state state = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = b.shader,
   };
   void *ts = pipe->create_ts_state(pipe, &state);
   CHECK(ts);
   return ts;
}

static void *
create_mesh_shader(struct pipe_context *pipe, bool with_payload)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_MESH, &agx_nir_options,
      with_payload ? "test MS payload" : "test MS standalone");
   b.shader->info.internal = false;
   b.shader->info.io_lowered = true;
   b.shader->info.workgroup_size[0] = 1;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.mesh.max_vertices_out = 3;
   b.shader->info.mesh.max_primitives_out = 1;
   b.shader->info.mesh.primitive_type = MESA_PRIM_TRIANGLES;
   b.shader->info.task_payload_size = with_payload ? 16 : 0;

   nir_set_vertex_and_primitive_count(&b, nir_imm_int(&b, 3),
                                      nir_imm_int(&b, 1),
                                      nir_undef(&b, 1, 32));

   nir_def *p0 = nir_imm_vec4(&b, -1.0f, -1.0f, 0.0f, 1.0f);
   nir_def *p1 = nir_imm_vec4(&b, 3.0f, -1.0f, 0.0f, 1.0f);
   nir_def *p2 = nir_imm_vec4(&b, -1.0f, 3.0f, 0.0f, 1.0f);

   nir_store_per_vertex_output(
      &b, p0, nir_imm_int(&b, 0), nir_imm_int(&b, 0), .write_mask = 0xf,
      .src_type = nir_type_float32,
      .io_semantics = {.location = VARYING_SLOT_POS, .num_slots = 1});
   nir_store_per_vertex_output(
      &b, p1, nir_imm_int(&b, 1), nir_imm_int(&b, 0), .write_mask = 0xf,
      .src_type = nir_type_float32,
      .io_semantics = {.location = VARYING_SLOT_POS, .num_slots = 1});
   nir_store_per_vertex_output(
      &b, p2, nir_imm_int(&b, 2), nir_imm_int(&b, 0), .write_mask = 0xf,
      .src_type = nir_type_float32,
      .io_semantics = {.location = VARYING_SLOT_POS, .num_slots = 1});

   nir_store_per_primitive_output(
      &b, nir_imm_ivec3(&b, 0, 1, 2), nir_imm_int(&b, 0), nir_imm_int(&b, 0),
      .write_mask = 0x7, .src_type = nir_type_uint32,
      .io_semantics = {.location = VARYING_SLOT_PRIMITIVE_INDICES,
                       .num_slots = 1});

   nir_def *color =
      with_payload
         ? nir_load_task_payload(&b, 4, 32, nir_imm_int(&b, 0), .base = 0,
                                 .align_mul = 16)
         : nir_imm_vec4(&b, 1.0f, 0.0f, 0.5f, 1.0f);

   nir_store_per_primitive_output(
      &b, color, nir_imm_int(&b, 0), nir_imm_int(&b, 0), .write_mask = 0xf,
      .src_type = nir_type_float32,
      .io_semantics = {.location = VARYING_SLOT_VAR0, .num_slots = 1});
   nir_store_per_primitive_output(
      &b, nir_imm_int(&b, 7), nir_imm_int(&b, 0), nir_imm_int(&b, 0),
      .write_mask = 0x1, .src_type = nir_type_uint32,
      .io_semantics = {.location = VARYING_SLOT_PRIMITIVE_ID, .num_slots = 1});

   b.shader->info.outputs_written |=
      VARYING_BIT_POS | VARYING_BIT_PRIMITIVE_INDICES | VARYING_BIT_VAR(0) |
      VARYING_BIT_PRIMITIVE_ID;
   b.shader->info.per_primitive_outputs |=
      VARYING_BIT_PRIMITIVE_INDICES | VARYING_BIT_VAR(0) |
      VARYING_BIT_PRIMITIVE_ID;

   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));

   struct pipe_shader_state state = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = b.shader,
   };
   void *ms = pipe->create_ms_state(pipe, &state);
   CHECK(ms);
   return ms;
}

static void *
create_mesh_fs(struct pipe_context *pipe)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "test mesh FS");
   b.shader->info.internal = false;
   b.shader->info.io_lowered = true;

   nir_def *var0 = nir_load_per_primitive_input(
      &b, 4, 32, nir_imm_int(&b, 0), .dest_type = nir_type_float32,
      .io_semantics = {.location = VARYING_SLOT_VAR0, .num_slots = 1});
   nir_def *prim_id = nir_load_input(
      &b, 1, 32, nir_imm_int(&b, 0), .dest_type = nir_type_uint32,
      .io_semantics = {.location = VARYING_SLOT_PRIMITIVE_ID, .num_slots = 1});
   nir_def *scale = nir_fmin(&b, nir_u2f32(&b, prim_id), nir_imm_float(&b, 1.0f));
   nir_def *out = nir_fmul(&b, var0, scale);

   nir_store_output(&b, out, nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_DATA0);

   b.shader->info.inputs_read |= VARYING_BIT_VAR(0) | VARYING_BIT_PRIMITIVE_ID;
   b.shader->info.per_primitive_inputs |= VARYING_BIT_VAR(0);
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));

   struct pipe_shader_state state = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = b.shader,
   };
   void *fs = pipe->create_fs_state(pipe, &state);
   CHECK(fs);
   return fs;
}

static void
draw_triangle(struct pipe_context *pipe)
{
   struct pipe_draw_info info = {
      .mode = MESA_PRIM_TRIANGLES,
      .instance_count = 1,
   };
   struct pipe_draw_start_count_bias range = {.count = 3};
   pipe->draw_vbo(pipe, &info, 0, NULL, &range, 1);
}

static void
test_bindless(struct pipe_screen *screen, struct pipe_context *pipe,
              struct pipe_resource *rt)
{
   struct agx_context *ctx = agx_context(pipe);
   struct pipe_context *pipe2 = screen->context_create(screen, NULL, 0);
   CHECK(pipe2);

   struct pipe_resource *tex = create_tex2d(
      screen, 32, 32, 0, PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_SHADER_IMAGE, 0);
   CHECK(tex);

   struct pipe_sampler_view sv_tmpl = {
      .format = tex->format,
      .target = PIPE_TEXTURE_2D,
      .swizzle_r = PIPE_SWIZZLE_X,
      .swizzle_g = PIPE_SWIZZLE_Y,
      .swizzle_b = PIPE_SWIZZLE_Z,
      .swizzle_a = PIPE_SWIZZLE_W,
   };
   struct pipe_sampler_view *sv = pipe->create_sampler_view(pipe, tex, &sv_tmpl);
   CHECK(sv);

   struct pipe_sampler_state samp_default = {
      .wrap_s = PIPE_TEX_WRAP_CLAMP_TO_EDGE,
      .wrap_t = PIPE_TEX_WRAP_CLAMP_TO_EDGE,
      .wrap_r = PIPE_TEX_WRAP_CLAMP_TO_EDGE,
      .min_img_filter = PIPE_TEX_FILTER_LINEAR,
      .mag_img_filter = PIPE_TEX_FILTER_LINEAR,
   };
   struct pipe_sampler_state samp_border = samp_default;
   samp_border.wrap_s = PIPE_TEX_WRAP_CLAMP_TO_BORDER;
   samp_border.wrap_t = PIPE_TEX_WRAP_CLAMP_TO_BORDER;
   samp_border.border_color_format = PIPE_FORMAT_R8G8B8A8_UNORM;
   samp_border.border_color.f[0] = 0.25f;
   samp_border.border_color.f[1] = 0.5f;
   samp_border.border_color.f[2] = 0.75f;
   samp_border.border_color.f[3] = 1.0f;

   uint64_t h_tex = pipe->create_texture_handle(pipe, sv, &samp_default);
   uint64_t h_border = pipe->create_texture_handle(pipe, sv, &samp_border);
   CHECK(h_tex != 0 && h_border != 0 && h_tex != h_border);

   struct pipe_image_view iv = {
      .resource = tex,
      .format = tex->format,
      .access = PIPE_IMAGE_ACCESS_READ_WRITE,
      .shader_access = PIPE_IMAGE_ACCESS_READ_WRITE,
   };
   uint64_t h_img = pipe->create_image_handle(pipe, &iv);
   CHECK(h_img != 0);

   pipe->make_texture_handle_resident(pipe, h_tex, true);
   pipe->make_texture_handle_resident(pipe, h_border, true);
   CHECK(ctx->resident_tex_custom_borders == 1u);
   pipe->make_image_handle_resident(pipe, h_img, PIPE_IMAGE_ACCESS_READ_WRITE,
                                    true);

   /* Cross-context handle deletion in the same share group while resident on
    * pipe must clean up stale residency state safely on batch prepare. */
   pipe2->delete_texture_handle(pipe2, h_border);

   struct pipe_resource *ubo = pipe_buffer_create(
      screen, PIPE_BIND_CONSTANT_BUFFER, PIPE_USAGE_DEFAULT, 64);
   CHECK(ubo);
   pipe_buffer_write(pipe, ubo, 0, sizeof(h_tex), &h_tex);

   struct pipe_constant_buffer cb = {
      .buffer = ubo,
      .buffer_size = 64,
   };
   pipe->set_constant_buffer(pipe, MESA_SHADER_FRAGMENT, 0, &cb);

   void *fs = create_bindless_fs(pipe);
   pipe->bind_fs_state(pipe, fs);

   struct pipe_framebuffer_state fb = {
      .width = 64,
      .height = 64,
      .layers = 1,
      .samples = 1,
      .nr_cbufs = 1,
      .cbufs[0] = {.texture = rt, .format = rt->format},
   };
   pipe->set_framebuffer_state(pipe, &fb);
   draw_triangle(pipe);
   pipe->flush(pipe, NULL, 0);
   CHECK(ctx->resident_tex_custom_borders == 0);

   /* Bindless compute image store. */
   pipe_buffer_write(pipe, ubo, 0, sizeof(h_img), &h_img);
   pipe->set_constant_buffer(pipe, MESA_SHADER_COMPUTE, 0, &cb);
   void *cs = create_bindless_cs(pipe);
   pipe->bind_compute_state(pipe, cs);
   struct pipe_grid_info grid = {
      .block = {1, 1, 1},
      .grid = {1, 1, 1},
   };
   pipe->launch_grid(pipe, &grid);
   pipe->flush(pipe, NULL, 0);

   pipe->bind_compute_state(pipe, NULL);
   pipe->delete_compute_state(pipe, cs);
   pipe->bind_fs_state(pipe, NULL);
   pipe->delete_fs_state(pipe, fs);
   pipe->set_constant_buffer(pipe, MESA_SHADER_FRAGMENT, 0, NULL);
   pipe->set_constant_buffer(pipe, MESA_SHADER_COMPUTE, 0, NULL);
   pipe->make_image_handle_resident(pipe, h_img, PIPE_IMAGE_ACCESS_READ_WRITE,
                                    false);
   pipe->make_texture_handle_resident(pipe, h_tex, false);
   pipe->delete_image_handle(pipe, h_img);
   pipe->delete_texture_handle(pipe, h_tex);
   pipe_sampler_view_reference(&sv, NULL);
   pipe_resource_reference(&ubo, NULL);
   pipe_resource_reference(&tex, NULL);
   pipe2->destroy(pipe2);
}

static void
test_sparse(struct pipe_screen *screen, struct pipe_context *pipe,
            struct pipe_resource *rt)
{
   /* 1. Sparse buffer commit/uncommit + invalid box rejection. */
   const struct pipe_resource buf_tmpl = {
      .target = PIPE_BUFFER,
      .format = PIPE_FORMAT_R8_UNORM,
      .width0 = 256 * 1024,
      .height0 = 1,
      .depth0 = 1,
      .array_size = 1,
      .bind = PIPE_BIND_SHADER_BUFFER | PIPE_BIND_VERTEX_BUFFER,
      .flags = PIPE_RESOURCE_FLAG_SPARSE,
   };
   struct pipe_resource *sbuf = screen->resource_create(screen, &buf_tmpl);
   CHECK(sbuf);
   CHECK(agx_resource(sbuf)->sparse != NULL);

   struct pipe_box b0 = {.x = 0, .width = 64 * 1024, .height = 1, .depth = 1};
   struct pipe_box b1 = {
      .x = 128 * 1024, .width = 64 * 1024, .height = 1, .depth = 1};
   struct pipe_box bad = {.x = -16384, .width = 16384, .height = 1, .depth = 1};
   CHECK(pipe->resource_commit(pipe, sbuf, 0, &b0, true));
   CHECK(pipe->resource_commit(pipe, sbuf, 0, &b1, true));
   CHECK(!pipe->resource_commit(pipe, sbuf, 0, &bad, true));

   uint32_t pattern[4] = {1, 2, 3, 4};
   pipe_buffer_write(pipe, sbuf, 0, sizeof(pattern), pattern);
   CHECK(pipe->resource_commit(pipe, sbuf, 0, &b0, false));
   CHECK(pipe->resource_commit(pipe, sbuf, 0, &b1, false));
   pipe_resource_reference(&sbuf, NULL);

   /* 2. Sparse 2D texture virtual page query, commit, sparse lookup draw. */
   int px = 0, py = 0, pz = 0;
   int n_sizes = screen->get_sparse_texture_virtual_page_size(
      screen, PIPE_TEXTURE_2D, false, PIPE_FORMAT_R8G8B8A8_UNORM, 0, 1, &px,
      &py, &pz);
   CHECK(n_sizes >= 1 && px > 0 && py > 0 && pz == 1);
   CHECK((uint64_t)px * py * 4 == 65536);

   struct pipe_resource *stex = create_tex2d(
      screen, 512, 512, 4, PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_SHADER_IMAGE,
      PIPE_RESOURCE_FLAG_SPARSE);
   CHECK(stex);
   CHECK(agx_resource(stex)->sparse != NULL);

   struct pipe_box tbox = {.x = 0, .y = 0, .z = 0, .width = px, .height = py, .depth = 1};
   CHECK(pipe->resource_commit(pipe, stex, 0, &tbox, true));

   struct pipe_sampler_view sv_tmpl = {
      .format = stex->format,
      .target = PIPE_TEXTURE_2D,
      .swizzle_r = PIPE_SWIZZLE_X,
      .swizzle_g = PIPE_SWIZZLE_Y,
      .swizzle_b = PIPE_SWIZZLE_Z,
      .swizzle_a = PIPE_SWIZZLE_W,
   };
   struct pipe_sampler_view *sv = pipe->create_sampler_view(pipe, stex, &sv_tmpl);
   CHECK(sv);
   struct pipe_sampler_state samp = {
      .wrap_s = PIPE_TEX_WRAP_CLAMP_TO_EDGE,
      .wrap_t = PIPE_TEX_WRAP_CLAMP_TO_EDGE,
      .wrap_r = PIPE_TEX_WRAP_CLAMP_TO_EDGE,
      .min_img_filter = PIPE_TEX_FILTER_NEAREST,
      .mag_img_filter = PIPE_TEX_FILTER_NEAREST,
   };
   void *ss = pipe->create_sampler_state(pipe, &samp);
   CHECK(ss);
   pipe->set_sampler_views(pipe, MESA_SHADER_FRAGMENT, 0, 1, 0, &sv);
   pipe->bind_sampler_states(pipe, MESA_SHADER_FRAGMENT, 0, 1, &ss);

   void *fs = create_sparse_fs(pipe);
   pipe->bind_fs_state(pipe, fs);
   struct pipe_framebuffer_state fb = {
      .width = 64,
      .height = 64,
      .layers = 1,
      .samples = 1,
      .nr_cbufs = 1,
      .cbufs[0] = {.texture = rt, .format = rt->format},
   };
   pipe->set_framebuffer_state(pipe, &fb);
   draw_triangle(pipe);
   pipe->flush(pipe, NULL, 0);

   CHECK(pipe->resource_commit(pipe, stex, 0, &tbox, false));
   pipe->flush(pipe, NULL, 0);

   pipe->bind_fs_state(pipe, NULL);
   pipe->delete_fs_state(pipe, fs);
   pipe->set_sampler_views(pipe, MESA_SHADER_FRAGMENT, 0, 1, 0, NULL);
   pipe->bind_sampler_states(pipe, MESA_SHADER_FRAGMENT, 0, 1, NULL);
   pipe->delete_sampler_state(pipe, ss);
   pipe_sampler_view_reference(&sv, NULL);
   pipe_resource_reference(&stex, NULL);

   /* 3. Sparse 3D texture commit/uncommit when supported. */
   if (screen->caps.max_sparse_3d_texture_size > 0) {
      int x3 = 0, y3 = 0, z3 = 0;
      int n3 = screen->get_sparse_texture_virtual_page_size(
         screen, PIPE_TEXTURE_3D, false, PIPE_FORMAT_R8G8B8A8_UNORM, 0, 1, &x3,
         &y3, &z3);
      CHECK(n3 >= 1 && x3 > 0 && y3 > 0 && z3 > 0);
      const struct pipe_resource t3_tmpl = {
         .target = PIPE_TEXTURE_3D,
         .format = PIPE_FORMAT_R8G8B8A8_UNORM,
         .width0 = 128,
         .height0 = 128,
         .depth0 = 32,
         .array_size = 1,
         .last_level = 2,
         .nr_samples = 1,
         .nr_storage_samples = 1,
         .bind = PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_SHADER_IMAGE,
         .flags = PIPE_RESOURCE_FLAG_SPARSE,
      };
      struct pipe_resource *s3d = screen->resource_create(screen, &t3_tmpl);
      CHECK(s3d);
      struct pipe_box b3 = {.width = x3, .height = y3, .depth = z3};
      CHECK(pipe->resource_commit(pipe, s3d, 0, &b3, true));
      CHECK(pipe->resource_commit(pipe, s3d, 0, &b3, false));
      pipe_resource_reference(&s3d, NULL);
   }
}

static void
test_mesh_shader(struct pipe_screen *screen, struct pipe_context *pipe,
                 struct pipe_resource *rt)
{
   struct agx_device *dev = agx_device(screen);
   void *ts = create_task_shader(pipe);
   void *ms_only = create_mesh_shader(pipe, false);
   void *ms_payload = create_mesh_shader(pipe, true);
   void *fs = create_mesh_fs(pipe);

   struct pipe_framebuffer_state fb = {
      .width = 64,
      .height = 64,
      .layers = 1,
      .samples = 1,
      .nr_cbufs = 1,
      .cbufs[0] = {.texture = rt, .format = rt->format},
   };
   pipe->set_framebuffer_state(pipe, &fb);
   pipe->bind_fs_state(pipe, fs);

   /* 1. Direct mesh-only draw. */
   pipe->bind_ts_state(pipe, NULL);
   pipe->bind_ms_state(pipe, ms_only);
   struct pipe_grid_info direct_mesh = {
      .block = {1, 1, 1},
      .grid = {2, 1, 1},
   };
   pipe->draw_mesh_tasks(pipe, &direct_mesh);

   /* 2. Direct task + mesh draw with payload + pipeline statistics queries.
    * Exercises G17P SW task kernel on G17P and M5 HW task + replay on
    * G17S-kernel (M5 Pro). */
   pipe->bind_ts_state(pipe, ts);
   pipe->bind_ms_state(pipe, ms_payload);
   struct pipe_query *q_ts = pipe->create_query(
      pipe, PIPE_QUERY_PIPELINE_STATISTICS_SINGLE, PIPE_STAT_QUERY_TS_INVOCATIONS);
   struct pipe_query *q_ms = pipe->create_query(
      pipe, PIPE_QUERY_PIPELINE_STATISTICS_SINGLE, PIPE_STAT_QUERY_MS_INVOCATIONS);
   CHECK(q_ts && q_ms);
   CHECK(pipe->begin_query(pipe, q_ts));
   CHECK(pipe->begin_query(pipe, q_ms));
   struct pipe_grid_info direct_task = {
      .block = {1, 1, 1},
      .grid = {2, 1, 1},
   };
   pipe->draw_mesh_tasks(pipe, &direct_task);
   CHECK(pipe->end_query(pipe, q_ts));
   CHECK(pipe->end_query(pipe, q_ms));
   pipe->flush(pipe, NULL, 0);
   pipe->destroy_query(pipe, q_ts);
   pipe->destroy_query(pipe, q_ms);

   /* 3. Indirect mesh draw and multi-draw indirect count. */
   struct pipe_resource *ind = pipe_buffer_create(
      screen, PIPE_BIND_COMMAND_ARGS_BUFFER, PIPE_USAGE_DEFAULT, 64);
   struct pipe_resource *cnt = pipe_buffer_create(
      screen, PIPE_BIND_COMMAND_ARGS_BUFFER, PIPE_USAGE_DEFAULT, 16);
   CHECK(ind && cnt);
   const uint32_t cmds[6] = {1, 1, 1, 2, 1, 1};
   const uint32_t draw_cnt = 2;
   pipe_buffer_write(pipe, ind, 0, sizeof(cmds), cmds);
   pipe_buffer_write(pipe, cnt, 0, sizeof(draw_cnt), &draw_cnt);

   struct pipe_grid_info ind_info = {
      .block = {1, 1, 1},
      .indirect = ind,
      .indirect_offset = 0,
      .indirect_stride = 12,
      .draw_count = 1,
   };
   pipe->draw_mesh_tasks(pipe, &ind_info);

   struct pipe_grid_info mdi_info = {
      .block = {1, 1, 1},
      .indirect = ind,
      .indirect_offset = 0,
      .indirect_stride = 12,
      .indirect_draw_count = cnt,
      .indirect_draw_count_offset = 0,
      .draw_count = 2,
   };
   pipe->draw_mesh_tasks(pipe, &mdi_info);

   /* 4. Multi-launch >524,287 workgroups on G17P (no HW task). */
   if (!(dev->params.features & DRM_ASAHI_FEATURE_TASK_MESH_STORAGE)) {
      pipe->bind_ts_state(pipe, NULL);
      pipe->bind_ms_state(pipe, ms_only);
      struct pipe_grid_info huge = {
         .block = {1, 1, 1},
         .grid = {60000, 10, 1},
      };
      pipe->draw_mesh_tasks(pipe, &huge);
   }

   pipe->flush(pipe, NULL, 0);

   pipe->bind_ts_state(pipe, NULL);
   pipe->bind_ms_state(pipe, NULL);
   pipe->bind_fs_state(pipe, NULL);
   pipe->delete_ts_state(pipe, ts);
   pipe->delete_ms_state(pipe, ms_only);
   pipe->delete_ms_state(pipe, ms_payload);
   pipe->delete_fs_state(pipe, fs);
   pipe_resource_reference(&ind, NULL);
   pipe_resource_reference(&cnt, NULL);
}

int
main(void)
{
   int fd = open("/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
   CHECK(fd >= 0);

   static const driOptionDescription descriptions[] = {
#include "driinfo_asahi.h"
   };
   driOptionCache info = {0}, options = {0};
   driParseOptionInfo(&info, descriptions, ARRAY_SIZE(descriptions));
   struct pipe_screen_config config = {.options = &options,
                                       .options_info = &info};
   struct pipe_screen *screen = agx_screen_create(fd, NULL, &config);
   CHECK(screen);

   struct agx_device *dev = agx_device(screen);
   CHECK(screen->caps.bindless_texture);
   const bool expect_sparse =
      agx_chip_has_sparse_binding(dev->chip) && !dev->is_virtio;
   CHECK((screen->caps.sparse_buffer_page_size > 0) == expect_sparse);
   const bool expect_mesh = agx_has_mesh_shader(dev);
   CHECK(screen->caps.mesh_shader == expect_mesh);

   struct pipe_context *pipe = screen->context_create(screen, NULL, 0);
   CHECK(pipe);

   const float vertices[3][4] = {
      {-1.0f, -1.0f, 0.0f, 1.0f},
      {3.0f, -1.0f, 0.0f, 1.0f},
      {-1.0f, 3.0f, 0.0f, 1.0f},
   };
   struct pipe_resource *vbo = pipe_buffer_create(
      screen, PIPE_BIND_VERTEX_BUFFER, PIPE_USAGE_DEFAULT, sizeof(vertices));
   CHECK(vbo);
   pipe_buffer_write(pipe, vbo, 0, sizeof(vertices), vertices);
   struct pipe_vertex_buffer vb = {.buffer.resource = vbo};
   pipe->set_vertex_buffers(pipe, 1, &vb);
   struct pipe_vertex_element ve = {
      .src_format = PIPE_FORMAT_R32G32B32A32_FLOAT,
      .src_stride = 16,
   };
   void *ve_state = pipe->create_vertex_elements_state(pipe, 1, &ve);
   CHECK(ve_state);
   pipe->bind_vertex_elements_state(pipe, ve_state);

   void *vs = util_make_vertex_passthrough_shader(
      pipe, 1, (enum tgsi_semantic[]){TGSI_SEMANTIC_POSITION},
      (unsigned[]){0}, false);
   CHECK(vs);
   pipe->bind_vs_state(pipe, vs);

   struct pipe_blend_state blend = {
      .rt[0] = {.colormask = PIPE_MASK_RGBA},
   };
   void *blend_state = pipe->create_blend_state(pipe, &blend);
   CHECK(blend_state);
   pipe->bind_blend_state(pipe, blend_state);

   struct pipe_depth_stencil_alpha_state zs = {0};
   void *zs_state = pipe->create_depth_stencil_alpha_state(pipe, &zs);
   CHECK(zs_state);
   pipe->bind_depth_stencil_alpha_state(pipe, zs_state);

   struct pipe_rasterizer_state rast = {
      .depth_clip_near = true,
      .depth_clip_far = true,
      .half_pixel_center = true,
      .bottom_edge_rule = true,
      .multisample = true,
   };
   void *rast_state = pipe->create_rasterizer_state(pipe, &rast);
   CHECK(rast_state);
   pipe->bind_rasterizer_state(pipe, rast_state);

   struct pipe_viewport_state vp = {
      .scale = {32.0f, 32.0f, 0.5f},
      .translate = {32.0f, 32.0f, 0.5f},
   };
   pipe->set_viewport_states(pipe, 0, 1, &vp);

   struct pipe_resource *rt = create_tex2d(
      screen, 64, 64, 0, PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW, 0);
   CHECK(rt);

   test_bindless(screen, pipe, rt);
   if (expect_sparse)
      test_sparse(screen, pipe, rt);
   if (expect_mesh)
      test_mesh_shader(screen, pipe, rt);

   struct pipe_framebuffer_state none = {0};
   pipe->set_framebuffer_state(pipe, &none);
   pipe_resource_reference(&rt, NULL);
   pipe->bind_blend_state(pipe, NULL);
   pipe->delete_blend_state(pipe, blend_state);
   pipe->bind_rasterizer_state(pipe, NULL);
   pipe->delete_rasterizer_state(pipe, rast_state);
   pipe->bind_depth_stencil_alpha_state(pipe, NULL);
   pipe->delete_depth_stencil_alpha_state(pipe, zs_state);
   pipe->bind_vs_state(pipe, NULL);
   pipe->delete_vs_state(pipe, vs);
   pipe->bind_vertex_elements_state(pipe, NULL);
   pipe->delete_vertex_elements_state(pipe, ve_state);
   pipe->set_vertex_buffers(pipe, 0, NULL);
   pipe_resource_reference(&vbo, NULL);
   pipe->destroy(pipe);
   screen->destroy(screen);
   driDestroyOptionCache(&options);
   driDestroyOptionInfo(&info);
   close(fd);
   return 0;
}
