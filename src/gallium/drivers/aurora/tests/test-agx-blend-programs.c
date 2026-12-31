/* Copyright 2026 Averiun
 * SPDX-License-Identifier: MIT
 *
 * A fragment shader and the blending behind it are compiled as one program on
 * the native AGX3 parts (agx_compile_inline_blend_part()). That compile takes
 * as long as the shader's own, and it is only known at the draw what to
 * compile. Under the no-op DRM shim:
 *
 *  - the disk cache keeps the program, one for each blend state, and a second
 *    life of the shader compiles nothing;
 *  - a cached program is the same, byte for byte;
 *  - a draw does not wait for a compile: the split link draws until the
 *    program is there, and then the program takes over;
 *  - the shader can go while its program is being compiled.
 */

#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "compiler/glsl_types.h"
#include "compiler/nir/nir_builder.h"
#include "pipe/p_context.h"
#include "pipe/p_screen.h"
#include "util/disk_cache.h"
#include "util/driconf.h"
#include "util/xmlconfig.h"
#include "agx_public.h"
#include "agx_state.h"

#define CHECK(x)                                                               \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr, "%s:%d: CHECK(%s) failed\n", __FILE__, __LINE__, #x); \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

/* The disk cache's memory */
static struct {
   uint8_t key[64];
   signed long key_size, size;
   void *data;
} store[256];
static unsigned stored, writes, misses;
static simple_mtx_t store_lock = SIMPLE_MTX_INITIALIZER;

static int
find(const void *key, signed long key_size)
{
   for (unsigned i = 0; i < stored; ++i) {
      if (store[i].key_size == key_size && !memcmp(store[i].key, key, key_size))
         return i;
   }
   return -1;
}

static void
cache_put(const void *key, signed long key_size, const void *value,
          signed long size)
{
   simple_mtx_lock(&store_lock);
   writes++;
   if (find(key, key_size) < 0) {
      CHECK(stored < ARRAY_SIZE(store) && key_size <= sizeof(store[0].key));
      memcpy(store[stored].key, key, key_size);
      store[stored].key_size = key_size;
      store[stored].size = size;
      store[stored].data = malloc(size);
      memcpy(store[stored].data, value, size);
      stored++;
   }
   simple_mtx_unlock(&store_lock);
}

static signed long
cache_get(const void *key, signed long key_size, void *value, signed long size)
{
   simple_mtx_lock(&store_lock);
   const int i = find(key, key_size);
   const signed long have = i < 0 ? 0 : store[i].size;
   if (i < 0)
      misses++;
   else if (value && size >= have)
      memcpy(value, store[i].data, have);
   simple_mtx_unlock(&store_lock);
   return have;
}

static struct pipe_screen *screen;
static struct pipe_context *pctx;

static void *
create_vs(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "blend programs VS");
   b.shader->info.io_lowered = true;
   nir_def *id = nir_load_vertex_id(&b);
   nir_def *x = nir_i2f32(&b, nir_iand_imm(&b, id, 1));
   nir_def *y = nir_i2f32(&b, nir_ushr_imm(&b, id, 1));
   nir_def *pos = nir_vec4(&b, x, y, nir_imm_float(&b, 0.5f),
                           nir_imm_float(&b, 1.0f));
   nir_store_output(&b, pos, nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_POS);
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   const struct pipe_shader_state state = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = b.shader,
   };
   return pctx->create_vs_state(pctx, &state);
}

/* A colour that depends on a constant buffer and on the pixel. */
static void *
create_fs(float scale)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "blend programs FS");
   /* A program's own shader: the driver's never blend inline. */
   b.shader->info.internal = false;
   b.shader->info.io_lowered = true;
   b.shader->info.num_ubos = 1;
   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *k = nir_load_ubo(&b, 4, 32, zero, zero, .align_mul = 16,
                             .range = 16);
   nir_def *at = nir_fmul_imm(&b, nir_load_frag_coord(&b), scale);
   nir_store_output(&b, nir_fmul(&b, k, at), zero, .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_DATA0);
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   const struct pipe_shader_state state = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = b.shader,
   };
   return pctx->create_fs_state(pctx, &state);
}

static struct agx_linked_shader *
draw(void)
{
   const struct pipe_draw_info info = {
      .mode = MESA_PRIM_TRIANGLES,
      .instance_count = 1,
   };
   const struct pipe_draw_start_count_bias range = {.count = 3};
   pctx->draw_vbo(pctx, &info, 0, NULL, &range, 1);
   CHECK(agx_context(pctx)->linked.fs);
   return agx_context(pctx)->linked.fs;
}

/* All compiles are done, and all that is on its way to the cache is there. */
static void
settle(void)
{
   util_queue_finish(&agx_screen(screen)->shader_compiler_queue);
   if (util_queue_is_initialized(&agx_screen(screen)->inline_blend_queue))
      util_queue_finish(&agx_screen(screen)->inline_blend_queue);
   disk_cache_wait_for_idle(agx_screen(screen)->disk_cache);
}

static void *vs, *blend[2];

/* The driver looks for a finished program where it looks at the state. */
static struct agx_linked_shader *
draw_again(void *state)
{
   pctx->bind_blend_state(pctx, blend[state == blend[0]]);
   pctx->bind_blend_state(pctx, state);
   return draw();
}

static void
set_up(void)
{
   const struct pipe_resource templ = {
      .target = PIPE_TEXTURE_2D,
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .width0 = 128,
      .height0 = 64,
      .depth0 = 1,
      .array_size = 1,
      .bind = PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW,
   };
   struct pipe_framebuffer_state fb = {.width = 128, .height = 64};
   fb.nr_cbufs = 1;
   fb.cbufs[0].texture = screen->resource_create(screen, &templ);
   fb.cbufs[0].format = templ.format;
   CHECK(fb.cbufs[0].texture);
   pctx->set_framebuffer_state(pctx, &fb);

   const struct pipe_rasterizer_state rs = {
      .depth_clip_near = true,
      .depth_clip_far = true,
   };
   const struct pipe_depth_stencil_alpha_state zs = {0};
   const struct pipe_viewport_state vp = {
      .scale = {64.0f, 32.0f, 0.5f},
      .translate = {64.0f, 32.0f, 0.5f},
   };
   const struct pipe_blend_state plain = {.rt[0].colormask = PIPE_MASK_RGBA};
   const struct pipe_blend_state over = {
      .rt[0] = {
         .blend_enable = true,
         .rgb_func = PIPE_BLEND_ADD,
         .rgb_src_factor = PIPE_BLENDFACTOR_SRC_ALPHA,
         .rgb_dst_factor = PIPE_BLENDFACTOR_INV_SRC_ALPHA,
         .alpha_func = PIPE_BLEND_ADD,
         .alpha_src_factor = PIPE_BLENDFACTOR_ONE,
         .alpha_dst_factor = PIPE_BLENDFACTOR_INV_SRC_ALPHA,
         .colormask = PIPE_MASK_RGBA,
      },
   };
   blend[0] = pctx->create_blend_state(pctx, &plain);
   blend[1] = pctx->create_blend_state(pctx, &over);
   pctx->bind_rasterizer_state(pctx, pctx->create_rasterizer_state(pctx, &rs));
   pctx->bind_depth_stencil_alpha_state(
      pctx, pctx->create_depth_stencil_alpha_state(pctx, &zs));
   pctx->bind_vertex_elements_state(
      pctx, pctx->create_vertex_elements_state(pctx, 0, NULL));
   pctx->set_viewport_states(pctx, 0, 1, &vp);
   pctx->set_sample_mask(pctx, 1);

   struct pipe_resource *ubo = pipe_buffer_create(
      screen, PIPE_BIND_CONSTANT_BUFFER, PIPE_USAGE_DEFAULT, 16);
   const struct pipe_constant_buffer cb = {.buffer = ubo, .buffer_size = 16};
   pctx->set_constant_buffer(pctx, MESA_SHADER_FRAGMENT, 0, &cb);
   vs = create_vs();
   CHECK(vs);
   pctx->bind_vs_state(pctx, vs);
}

static void
test_cache(void)
{
   struct {
      void *code;
      size_t size;
   } first[2];

   void *fs = create_fs(1.0f / 128.0f);
   CHECK(fs);
   pctx->bind_fs_state(pctx, fs);
   for (unsigned i = 0; i < 2; ++i) {
      settle();
      const unsigned before = writes;
      pctx->bind_blend_state(pctx, blend[i]);
      draw();
      settle();
      const struct agx_linked_shader *linked = draw_again(blend[i]);
      CHECK(linked->inline_blend_fs);
      CHECK(writes - before == 1);
      const struct agx_shader_part *b = &linked->inline_blend_fs->b;
      first[i].size = b->info.binary_size;
      first[i].code = malloc(first[i].size);
      memcpy(first[i].code, b->binary, first[i].size);
   }
   CHECK(first[0].size != first[1].size ||
         memcmp(first[0].code, first[1].code, first[0].size));

   /* The same shader once more, as in the program's next run. */
   pctx->bind_fs_state(pctx, NULL);
   pctx->delete_fs_state(pctx, fs);
   fs = create_fs(1.0f / 128.0f);
   pctx->bind_fs_state(pctx, fs);
   settle();
   const unsigned before = writes;
   misses = 0;
   for (unsigned i = 0; i < 2; ++i) {
      pctx->bind_blend_state(pctx, blend[i]);
      const struct agx_linked_shader *linked = draw();
      if (!kept) {
         settle();
         linked = draw_again(blend[i]);
      }
      CHECK(linked->inline_blend_fs);
      const struct agx_shader_part *b = &linked->inline_blend_fs->b;
      CHECK(b->info.binary_size == first[i].size);
      CHECK(!memcmp(b->binary, first[i].code, first[i].size));
      free(first[i].code);
   }
   settle();
   CHECK(misses == 0 && writes == before);
   pctx->bind_fs_state(pctx, NULL);
   pctx->delete_fs_state(pctx, fs);
}

static void
test_threads(void)
{
   void *fs = create_fs(1.0f / 64.0f);
   pctx->bind_fs_state(pctx, fs);
   settle();

   pctx->bind_blend_state(pctx, blend[1]);
   const struct agx_linked_shader *split = draw();
   CHECK(split->inline_blend_job && !split->inline_blend_fs);

   settle();
   const struct agx_linked_shader *linked = draw_again(blend[1]);
   CHECK(linked != split && linked->split == split);
   CHECK(linked->inline_blend_fs && !linked->inline_blend_job);
   CHECK(!split->inline_blend_job);
   CHECK(draw_again(blend[1]) == linked);

   /* Gone at every stage of a compile */
   for (unsigned i = 0; i < 40; ++i) {
      void *next = create_fs(1.0f + i);
      pctx->bind_fs_state(pctx, next);
      CHECK(draw());
      if (i % 4 == 3)
         usleep(i * 50);
      pctx->bind_fs_state(pctx, fs);
      pctx->delete_fs_state(pctx, next);
   }
   CHECK(draw_again(blend[1]) == linked);
   settle();
}

int
main(int argc, char **argv)
{
   glsl_type_singleton_init_or_ref();
   const int fd = open("/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
   CHECK(fd >= 0);
   static const driOptionDescription options[] = {
#include "driinfo_asahi.h"
   };
   driOptionCache info, cache;
   driParseOptionInfo(&info, options, ARRAY_SIZE(options));
   driParseConfigFiles(&cache, &info,
                       &(driConfigFileParseParams){.driverName = "asahi"});
   const struct pipe_screen_config config = {
      .options = &cache,
      .options_info = &info,
   };
   screen = agx_screen_create(fd, NULL, &config);
   CHECK(screen);
   struct disk_cache *memory = disk_cache_create("blend-programs", "0", 0);
   CHECK(memory);
   disk_cache_set_callbacks(memory, cache_put, cache_get);
   agx_screen(screen)->disk_cache = memory;
   pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);
   set_up();

   test_cache();
   test_threads();

   printf("blend programs: PASS\n");
   return 0;
}
