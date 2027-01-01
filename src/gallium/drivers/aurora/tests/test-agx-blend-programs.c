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

#include "c11/threads.h"
#include "compiler/glsl_types.h"
#include "compiler/nir/nir_builder.h"
#include "pipe/p_context.h"
#include "pipe/p_screen.h"
#include "util/disk_cache.h"
#include "util/driconf.h"
#include "util/xmlconfig.h"
#include "agx_disk_cache.h"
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
} store[2048];
static unsigned stored, writes, misses;
static simple_mtx_t store_lock;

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

/* A colour that depends on a constant buffer (and on the pixel on non-M5;
 * M5 inline-blends single-sample uniform-colour mains). */
static void *
create_fs_on(struct pipe_context *ctx, float scale)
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
   nir_def *colour;
   if (agx_chip_g17_m5(agx_device(screen)->chip)) {
      colour = nir_fmul_imm(&b, k, scale);
   } else {
      nir_def *at = nir_fmul_imm(&b, nir_load_frag_coord(&b), scale);
      colour = nir_fmul(&b, k, at);
   }
   nir_store_output(&b, colour, zero, .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_DATA0);
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   const struct pipe_shader_state state = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = b.shader,
   };
   return ctx->create_fs_state(ctx, &state);
}

static void *
create_fs(float scale)
{
   return create_fs_on(pctx, scale);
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

static void *vs, *blend[2], *rs_cso, *zs_cso, *ve_cso;
static struct pipe_resource *fb_rt, *fs_ubo;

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
   fb_rt = screen->resource_create(screen, &templ);
   fb.cbufs[0].texture = fb_rt;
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
   const struct pipe_blend_state add = {
      .rt[0] = {
         .blend_enable = true,
         .rgb_func = PIPE_BLEND_ADD,
         .rgb_src_factor = PIPE_BLENDFACTOR_ONE,
         .rgb_dst_factor = PIPE_BLENDFACTOR_ONE,
         .alpha_func = PIPE_BLEND_ADD,
         .alpha_src_factor = PIPE_BLENDFACTOR_ONE,
         .alpha_dst_factor = PIPE_BLENDFACTOR_ONE,
         .colormask = PIPE_MASK_RGBA,
      },
   };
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
   /* M5 uniform-blend programs require an actual blend (LD_TILE + ST_TILE);
    * opaque draws keep the split link and negative-cache an empty entry. */
   blend[0] = pctx->create_blend_state(
      pctx, agx_chip_g17_m5(agx_device(screen)->chip) ? &add : &plain);
   blend[1] = pctx->create_blend_state(pctx, &over);
   rs_cso = pctx->create_rasterizer_state(pctx, &rs);
   zs_cso = pctx->create_depth_stencil_alpha_state(pctx, &zs);
   ve_cso = pctx->create_vertex_elements_state(pctx, 0, NULL);
   pctx->bind_rasterizer_state(pctx, rs_cso);
   pctx->bind_depth_stencil_alpha_state(pctx, zs_cso);
   pctx->bind_vertex_elements_state(pctx, ve_cso);
   pctx->set_viewport_states(pctx, 0, 1, &vp);
   pctx->set_sample_mask(pctx, 1);

   fs_ubo = pipe_buffer_create(
      screen, PIPE_BIND_CONSTANT_BUFFER, PIPE_USAGE_DEFAULT, 16);
   const struct pipe_constant_buffer cb = {.buffer = fs_ubo, .buffer_size = 16};
   pctx->set_constant_buffer(pctx, MESA_SHADER_FRAGMENT, 0, &cb);
   vs = create_vs();
   CHECK(vs);
   pctx->bind_vs_state(pctx, vs);

   /* Warm the shared VS variant (e.g. M5's g17g_link_uvs key) so test_cache()
    * observes only the fragment inline-blend cache writes it measures. */
   void *warm_fs = create_fs(0.0f);
   CHECK(warm_fs);
   pctx->bind_fs_state(pctx, warm_fs);
   pctx->bind_blend_state(pctx, blend[0]);
   draw();
   settle();
   pctx->bind_fs_state(pctx, NULL);
   pctx->delete_fs_state(pctx, warm_fs);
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
      /* Cache hits must supply the inline program on the first draw. */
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

   /* Steady-state draws resolve in the per-context L1 cache without taking
    * so->linked_lock. Verify the finalized linked shader sits in L1, and
    * prove asahi_fast_link() does not acquire so->linked_lock on an L1 hit
    * by forcing agx_update_fs() while holding the non-recursive lock. */
   struct agx_context *ctx = agx_context(pctx);
   struct agx_uncompiled_shader *fs_so = fs;
   bool in_l1 = false;
   CHECK(ctx->fast_link_cache != NULL);
   for (unsigned i = 0; i < AGX_FAST_LINK_CACHE_SIZE; ++i) {
      if (ctx->fast_link_cache[i].shader_id == fs_so->id &&
          ctx->fast_link_cache[i].linked == linked) {
         in_l1 = true;
         break;
      }
   }
   CHECK(in_l1);
   simple_mtx_lock(&fs_so->linked_lock);
   ctx->dirty |= AGX_DIRTY_BLEND;
   CHECK(draw() == linked);
   simple_mtx_unlock(&fs_so->linked_lock);

   pctx->bind_fs_state(pctx, NULL);
   pctx->delete_fs_state(pctx, fs);
}

/* Interior padding in struct agx_fs_epilog_key must not perturb disk-cache
 * keys, and unlaunchable non-empty cache blobs must be rejected on retrieve. */
static void
test_cache_validation(void)
{
   struct agx_screen *ascreen = agx_screen(screen);
   void *fs = create_fs(1.0f / 32.0f);
   CHECK(fs);
   pctx->bind_fs_state(pctx, fs);
   pctx->bind_blend_state(pctx, blend[1]);
   draw();
   settle();
   const struct agx_linked_shader *linked = draw_again(blend[1]);
   CHECK(linked->inline_blend_fs);

   struct agx_uncompiled_shader *so = fs;
   struct agx_compiled_shader *main = agx_context(pctx)->fs;
   CHECK(main && main->has_disk_key);

   const struct agx_fast_link_key *fkey = NULL;
   hash_table_foreach(so->linked_shaders, ent) {
      if (ent->data == linked) {
         fkey = ent->key;
         break;
      }
   }
   CHECK(fkey != NULL);

   /* Dirty interior/tail padding bytes and blend.rt[].pad differently in two
    * copies of the same logical epilog key: both must hit the cached part. */
   struct agx_fs_epilog_key dirty_aa, dirty_55;
   memset(&dirty_aa, 0xaa, sizeof(dirty_aa));
   memset(&dirty_55, 0x55, sizeof(dirty_55));
   /* Assign every field into pre-poisoned storage (preserving padding). */
   struct agx_fs_epilog_key clean;
   agx_fs_epilog_key_copy_clean(&clean, &fkey->epilog.fs);
   dirty_aa = clean;
   dirty_55 = clean;
   /* Explicitly poison known interior padding holes and reserved pad bit. */
   ((uint8_t *)&dirty_aa)[offsetof(struct agx_fs_epilog_key, rt_formats) - 1] = 0xaa;
   ((uint8_t *)&dirty_55)[offsetof(struct agx_fs_epilog_key, rt_formats) - 1] = 0x55;
   ((uint8_t *)&dirty_aa)[offsetof(struct agx_fs_epilog_key, max_bytes_per_tile) - 1] = 0xaa;
   ((uint8_t *)&dirty_55)[offsetof(struct agx_fs_epilog_key, max_bytes_per_tile) - 1] = 0x55;
   ((uint8_t *)&dirty_aa)[offsetof(struct agx_fs_epilog_key, viewport_cut_root_B) - 1] = 0xaa;
   ((uint8_t *)&dirty_55)[offsetof(struct agx_fs_epilog_key, viewport_cut_root_B) - 1] = 0x55;
   dirty_aa.blend.rt[0].pad = 1;
   dirty_55.blend.rt[0].pad = 0;

   struct agx_shader_part part_a, part_b;
   CHECK(agx_disk_cache_retrieve_inline_blend(
      ascreen->disk_cache, ascreen->dev.chip, main, &dirty_aa, &part_a));
   CHECK(agx_disk_cache_retrieve_inline_blend(
      ascreen->disk_cache, ascreen->dev.chip, main, &dirty_55, &part_b));
   CHECK(part_a.info.binary_size > 0 &&
         part_a.info.binary_size == part_b.info.binary_size);
   CHECK(!memcmp(part_a.binary, part_b.binary, part_a.info.binary_size));
   free(part_b.binary);

   /* Store a synthetic part whose uniform footprint overflows the native
    * blend-constant range, and another whose scratch_size exceeds main's:
    * retrieve must re-validate agx_inline_blend_fs_launchable() and reject. */
   struct agx_fs_epilog_key overflow_epilog = clean;
   overflow_epilog.blend_constant_base = 16;
   struct agx_shader_part bad = part_a;
   bad.info.push_count = 600;
   agx_disk_cache_store_inline_blend(ascreen->disk_cache, main,
                                     &overflow_epilog, &bad);
   settle();
   struct agx_shader_part rejected;
   CHECK(!agx_disk_cache_retrieve_inline_blend(
      ascreen->disk_cache, ascreen->dev.chip, main, &overflow_epilog,
      &rejected));
   CHECK(rejected.binary == NULL && rejected.info.binary_size == 0);

   struct agx_fs_epilog_key scratch_epilog = clean;
   scratch_epilog.blend_constant_base = 24;
   bad = part_a;
   bad.info.scratch_size = main->b.info.scratch_size + 64;
   agx_disk_cache_store_inline_blend(ascreen->disk_cache, main,
                                     &scratch_epilog, &bad);
   settle();
   CHECK(!agx_disk_cache_retrieve_inline_blend(
      ascreen->disk_cache, ascreen->dev.chip, main, &scratch_epilog,
      &rejected));
   CHECK(rejected.binary == NULL && rejected.info.binary_size == 0);

   free(part_a.binary);
   pctx->bind_fs_state(pctx, NULL);
   pctx->delete_fs_state(pctx, fs);
}

#define SHARED_THREADS 4
#define SHARED_SHADERS 12
#define SHARED_BLENDS  6
#define SHARED_FB_SHAPES 10

struct shared_worker_args {
   unsigned tid;
   void *shared_vs;
   void **shaders;
   struct pipe_context *ctx;
   uint32_t *started;
   struct agx_linked_shader *vs_linked;
   struct agx_linked_shader *final_links[SHARED_SHADERS][SHARED_BLENDS];
};

static struct pipe_resource *
create_rt(enum pipe_format fmt, unsigned samples)
{
   const struct pipe_resource templ = {
      .target = PIPE_TEXTURE_2D,
      .format = fmt,
      .width0 = 64,
      .height0 = 64,
      .depth0 = 1,
      .array_size = 1,
      .nr_samples = samples,
      .nr_storage_samples = samples,
      .bind = PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW,
   };
   struct pipe_resource *rt = screen->resource_create(screen, &templ);
   CHECK(rt);
   return rt;
}

static int
shared_worker_run(void *data)
{
   struct shared_worker_args *a = data;
   struct pipe_context *ctx = a->ctx;

   /* 10 distinct (align(sample_size_B, 8), nr_samples) imageblock shapes on the
    * shared VS so native AGX3 exceeds AGX_G17P_GRAPHICS_TEMPLATE_LIMIT (8) and
    * exercises the unpublished fallback concurrently with repeat draws. On M5
    * (which uses m5_graphics_templates), keep single-RT targets to avoid
    * unrelated compressed-MRT spilling paths. */
   const bool m5 = agx_chip_g17_m5(agx_device(screen)->chip);
   const unsigned nr_fb_shapes = m5 ? 6 : SHARED_FB_SHAPES;
   static const struct {
      unsigned samples;
      unsigned nr_cbufs;
      enum pipe_format fmts[3];
   } fb_cfgs[SHARED_FB_SHAPES] = {
      {1, 1, {PIPE_FORMAT_R8G8B8A8_UNORM, PIPE_FORMAT_NONE, PIPE_FORMAT_NONE}},
      {1, 1, {PIPE_FORMAT_R32G32B32A32_FLOAT, PIPE_FORMAT_NONE, PIPE_FORMAT_NONE}},
      {2, 1, {PIPE_FORMAT_R8G8B8A8_UNORM, PIPE_FORMAT_NONE, PIPE_FORMAT_NONE}},
      {2, 1, {PIPE_FORMAT_R32G32B32A32_FLOAT, PIPE_FORMAT_NONE, PIPE_FORMAT_NONE}},
      {4, 1, {PIPE_FORMAT_R8G8B8A8_UNORM, PIPE_FORMAT_NONE, PIPE_FORMAT_NONE}},
      {4, 1, {PIPE_FORMAT_R32G32B32A32_FLOAT, PIPE_FORMAT_NONE, PIPE_FORMAT_NONE}},
      {1, 2, {PIPE_FORMAT_R32G32B32A32_FLOAT, PIPE_FORMAT_R16G16B16A16_FLOAT, PIPE_FORMAT_NONE}},
      {1, 2, {PIPE_FORMAT_R32G32B32A32_FLOAT, PIPE_FORMAT_R32G32B32A32_FLOAT, PIPE_FORMAT_NONE}},
      {1, 3, {PIPE_FORMAT_R32G32B32A32_FLOAT, PIPE_FORMAT_R32G32B32A32_FLOAT, PIPE_FORMAT_R16G16B16A16_FLOAT}},
      {1, 3, {PIPE_FORMAT_R32G32B32A32_FLOAT, PIPE_FORMAT_R32G32B32A32_FLOAT, PIPE_FORMAT_R32G32B32A32_FLOAT}},
   };
   struct pipe_resource *rts[SHARED_FB_SHAPES][3] = {{0}};
   struct pipe_framebuffer_state fbs[SHARED_FB_SHAPES];
   for (unsigned f = 0; f < nr_fb_shapes; ++f) {
      memset(&fbs[f], 0, sizeof(fbs[f]));
      fbs[f].width = 64;
      fbs[f].height = 64;
      fbs[f].nr_cbufs = fb_cfgs[f].nr_cbufs;
      for (unsigned c = 0; c < fb_cfgs[f].nr_cbufs; ++c) {
         rts[f][c] = create_rt(fb_cfgs[f].fmts[c], fb_cfgs[f].samples);
         fbs[f].cbufs[c].texture = rts[f][c];
         fbs[f].cbufs[c].format = fb_cfgs[f].fmts[c];
      }
   }
   ctx->set_framebuffer_state(ctx, &fbs[0]);

   const struct pipe_rasterizer_state rs = {
      .depth_clip_near = true,
      .depth_clip_far = true,
   };
   const struct pipe_depth_stencil_alpha_state zs = {0};
   const struct pipe_viewport_state vp = {
      .scale = {32.0f, 32.0f, 0.5f},
      .translate = {32.0f, 32.0f, 0.5f},
   };
   void *w_rs = ctx->create_rasterizer_state(ctx, &rs);
   void *w_zs = ctx->create_depth_stencil_alpha_state(ctx, &zs);
   void *w_ve = ctx->create_vertex_elements_state(ctx, 0, NULL);
   ctx->bind_rasterizer_state(ctx, w_rs);
   ctx->bind_depth_stencil_alpha_state(ctx, w_zs);
   ctx->bind_vertex_elements_state(ctx, w_ve);
   ctx->set_viewport_states(ctx, 0, 1, &vp);
   ctx->set_sample_mask(ctx, ~0u);

   struct pipe_resource *ubo = pipe_buffer_create(
      screen, PIPE_BIND_CONSTANT_BUFFER, PIPE_USAGE_DEFAULT, 16);
   const struct pipe_constant_buffer cb = {.buffer = ubo, .buffer_size = 16};
   ctx->set_constant_buffer(ctx, MESA_SHADER_FRAGMENT, 0, &cb);
   ctx->bind_vs_state(ctx, a->shared_vs);

   static const struct pipe_blend_state blend_states[SHARED_BLENDS] = {
      {.rt[0].colormask = PIPE_MASK_RGBA},
      {.rt[0] = {
          .blend_enable = true,
          .rgb_func = PIPE_BLEND_ADD,
          .rgb_src_factor = PIPE_BLENDFACTOR_SRC_ALPHA,
          .rgb_dst_factor = PIPE_BLENDFACTOR_INV_SRC_ALPHA,
          .alpha_func = PIPE_BLEND_ADD,
          .alpha_src_factor = PIPE_BLENDFACTOR_ONE,
          .alpha_dst_factor = PIPE_BLENDFACTOR_INV_SRC_ALPHA,
          .colormask = PIPE_MASK_RGBA,
       }},
      {.rt[0] = {
          .blend_enable = true,
          .rgb_func = PIPE_BLEND_ADD,
          .rgb_src_factor = PIPE_BLENDFACTOR_ONE,
          .rgb_dst_factor = PIPE_BLENDFACTOR_ONE,
          .alpha_func = PIPE_BLEND_ADD,
          .alpha_src_factor = PIPE_BLENDFACTOR_ONE,
          .alpha_dst_factor = PIPE_BLENDFACTOR_ONE,
          .colormask = PIPE_MASK_RGBA,
       }},
      {.rt[0] = {
          .blend_enable = true,
          .rgb_func = PIPE_BLEND_ADD,
          .rgb_src_factor = PIPE_BLENDFACTOR_DST_COLOR,
          .rgb_dst_factor = PIPE_BLENDFACTOR_ZERO,
          .alpha_func = PIPE_BLEND_ADD,
          .alpha_src_factor = PIPE_BLENDFACTOR_DST_ALPHA,
          .alpha_dst_factor = PIPE_BLENDFACTOR_ZERO,
          .colormask = PIPE_MASK_RGBA,
       }},
      {.rt[0] = {
          .blend_enable = true,
          .rgb_func = PIPE_BLEND_SUBTRACT,
          .rgb_src_factor = PIPE_BLENDFACTOR_ONE,
          .rgb_dst_factor = PIPE_BLENDFACTOR_SRC_ALPHA,
          .alpha_func = PIPE_BLEND_ADD,
          .alpha_src_factor = PIPE_BLENDFACTOR_ONE,
          .alpha_dst_factor = PIPE_BLENDFACTOR_ZERO,
          .colormask = PIPE_MASK_RGBA,
       }},
      {.rt[0] = {
          .blend_enable = true,
          .rgb_func = PIPE_BLEND_ADD,
          .rgb_src_factor = PIPE_BLENDFACTOR_ONE,
          .rgb_dst_factor = PIPE_BLENDFACTOR_INV_SRC_ALPHA,
          .alpha_func = PIPE_BLEND_ADD,
          .alpha_src_factor = PIPE_BLENDFACTOR_ONE,
          .alpha_dst_factor = PIPE_BLENDFACTOR_INV_SRC_ALPHA,
          .colormask = PIPE_MASK_RGB,
       }},
   };
   void *w_blends[SHARED_BLENDS];
   for (unsigned b = 0; b < SHARED_BLENDS; ++b) {
      w_blends[b] = ctx->create_blend_state(ctx, &blend_states[b]);
      CHECK(w_blends[b]);
   }

   const struct pipe_draw_info info = {
      .mode = MESA_PRIM_TRIANGLES,
      .instance_count = 1,
   };
   const struct pipe_draw_start_count_bias range = {.count = 3};

   /* Thread 0 starts drawing while num_contexts == 1 (populating repeat.plan
    * and running agx_draw_vbo_repeat()), then signals main to create contexts
    * 2..N mid-flight so the 1 -> N transition is raced concurrently. */
   if (a->started) {
      ctx->bind_fs_state(ctx, a->shaders[0]);
      ctx->bind_blend_state(ctx, w_blends[0]);
      for (unsigned i = 0; i < 4; ++i) {
         ctx->draw_vbo(ctx, &info, 0, NULL, &range, 1);
         CHECK(agx_context(ctx)->linked.vs != NULL);
         CHECK(agx_context(ctx)->linked.fs != NULL);
      }
      p_atomic_set(a->started, 1);
   }

   /* Phase 1: Race job creation, table growth, completion claim, L1 hits,
    * repeat draws, and >8 graphics template shapes across shared VS/FS CSOs. */
   for (unsigned round = 0; round < 6; ++round) {
      ctx->bind_fs_state(ctx, a->shaders[0]);
      ctx->bind_blend_state(ctx, w_blends[0]);
      for (unsigned f = 0; f < nr_fb_shapes; ++f) {
         const unsigned fi = (f + round + a->tid) % nr_fb_shapes;
         ctx->set_framebuffer_state(ctx, &fbs[fi]);
         /* Two back-to-back identical draws exercise agx_draw_vbo_repeat(). */
         ctx->draw_vbo(ctx, &info, 0, NULL, &range, 1);
         ctx->draw_vbo(ctx, &info, 0, NULL, &range, 1);
         CHECK(agx_context(ctx)->linked.vs != NULL);
      }

      ctx->set_framebuffer_state(ctx, &fbs[0]);
      for (unsigned s = 0; s < SHARED_SHADERS; ++s) {
         const unsigned si = (s + a->tid) % SHARED_SHADERS;
         ctx->bind_fs_state(ctx, a->shaders[si]);
         for (unsigned b = 0; b < SHARED_BLENDS; ++b) {
            const unsigned bi = (b + round + a->tid) % SHARED_BLENDS;
            ctx->bind_blend_state(ctx, w_blends[bi]);
            ctx->draw_vbo(ctx, &info, 0, NULL, &range, 1);
            CHECK(agx_context(ctx)->linked.fs != NULL);
         }
      }
      if (round == 2)
         util_queue_finish(&agx_screen(screen)->inline_blend_queue);
   }

   /* Phase 2: Drain all inline-blend compiles and verify every shared (so, key)
    * converges on a finalized link (inline_blend_fs where admitted). */
   util_queue_finish(&agx_screen(screen)->inline_blend_queue);
   ctx->set_framebuffer_state(ctx, &fbs[0]);
   for (unsigned s = 0; s < SHARED_SHADERS; ++s) {
      ctx->bind_fs_state(ctx, a->shaders[s]);
      for (unsigned b = 0; b < SHARED_BLENDS; ++b) {
         ctx->bind_blend_state(ctx, w_blends[b]);
         agx_context(ctx)->dirty |= AGX_DIRTY_BLEND;
         ctx->draw_vbo(ctx, &info, 0, NULL, &range, 1);
         struct agx_linked_shader *linked = agx_context(ctx)->linked.fs;
         CHECK(linked && !linked->inline_blend_job);
         if (!m5 || (b >= 1 && b <= 4))
            CHECK(linked->inline_blend_fs);
         a->final_links[s][b] = linked;
      }
   }
   a->vs_linked = agx_context(ctx)->linked.vs;
   CHECK(a->vs_linked != NULL);

   ctx->flush(ctx, NULL, 0);
   ctx->bind_fs_state(ctx, NULL);
   ctx->bind_vs_state(ctx, NULL);
   ctx->bind_blend_state(ctx, NULL);
   ctx->bind_rasterizer_state(ctx, NULL);
   ctx->bind_depth_stencil_alpha_state(ctx, NULL);
   ctx->bind_vertex_elements_state(ctx, NULL);
   ctx->set_constant_buffer(ctx, MESA_SHADER_FRAGMENT, 0, NULL);
   struct pipe_framebuffer_state empty_fb = {0};
   ctx->set_framebuffer_state(ctx, &empty_fb);
   for (unsigned b = 0; b < SHARED_BLENDS; ++b)
      ctx->delete_blend_state(ctx, w_blends[b]);
   ctx->delete_rasterizer_state(ctx, w_rs);
   ctx->delete_depth_stencil_alpha_state(ctx, w_zs);
   ctx->delete_vertex_elements_state(ctx, w_ve);
   pipe_resource_reference(&ubo, NULL);
   for (unsigned f = 0; f < SHARED_FB_SHAPES; ++f) {
      for (unsigned c = 0; c < 3; ++c)
         pipe_resource_reference(&rts[f][c], NULL);
   }
   return 0;
}

/* Multiple contexts sharing agx_uncompiled_shader CSOs across threads must
 * synchronize linked_shaders lookup/insert, inline_blend_job claims, and
 * immutable g17p_graphics_templates cleanly — including across a mid-flight
 * num_contexts 1 -> N transition and >8 template shapes. */
static void
test_shared_shader_threads(void)
{
   CHECK(p_atomic_read(&screen->num_contexts) == 1);

   void *shared_vs = create_vs();
   CHECK(shared_vs);
   void *shared_fs[SHARED_SHADERS];
   for (unsigned s = 0; s < SHARED_SHADERS; ++s) {
      shared_fs[s] = create_fs(100.0f + s);
      CHECK(shared_fs[s]);
   }
   settle();

   struct shared_worker_args args[SHARED_THREADS];
   thrd_t threads[SHARED_THREADS];
   uint32_t t0_started = 0;

   /* Start Thread 0 on the sole existing context (num_contexts == 1). */
   memset(&args[0], 0, sizeof(args[0]));
   args[0].tid = 0;
   args[0].shared_vs = shared_vs;
   args[0].shaders = shared_fs;
   args[0].ctx = pctx;
   args[0].started = &t0_started;
   CHECK(thrd_create(&threads[0], shared_worker_run, &args[0]) == thrd_success);

   /* Wait until Thread 0 is actively drawing under num_contexts == 1, then
    * create additional contexts mid-flight (num_contexts: 1 -> SHARED_THREADS). */
   while (!p_atomic_read(&t0_started))
      thrd_yield();

   for (unsigned t = 1; t < SHARED_THREADS; ++t) {
      memset(&args[t], 0, sizeof(args[t]));
      args[t].tid = t;
      args[t].shared_vs = shared_vs;
      args[t].shaders = shared_fs;
      args[t].ctx = screen->context_create(screen, NULL, 0);
      CHECK(args[t].ctx);
      CHECK(thrd_create(&threads[t], shared_worker_run, &args[t]) ==
            thrd_success);
   }

   for (unsigned t = 0; t < SHARED_THREADS; ++t)
      CHECK(thrd_join(threads[t], NULL) == thrd_success);

   /* Every context must have converged to the exact same finalized linked
    * shader pointer for the shared VS and each shared (FS, blend) pair. */
   const enum agx_chip chip = agx_device(screen)->chip;
   const bool m5 = agx_chip_g17_m5(chip);
   CHECK(args[0].vs_linked != NULL);
   for (unsigned t = 1; t < SHARED_THREADS; ++t)
      CHECK(args[t].vs_linked == args[0].vs_linked);
   if (agx_chip_native_agx3(chip)) {
      CHECK(p_atomic_read(&args[0].vs_linked->g17p_graphics_templates_generated) ==
            8);
   }

   for (unsigned s = 0; s < SHARED_SHADERS; ++s) {
      for (unsigned b = 0; b < SHARED_BLENDS; ++b) {
         struct agx_linked_shader *expected = args[0].final_links[s][b];
         CHECK(expected);
         if (!m5 || (b >= 1 && b <= 4))
            CHECK(expected->inline_blend_fs);
         for (unsigned t = 1; t < SHARED_THREADS; ++t)
            CHECK(args[t].final_links[s][b] == expected);
      }
   }

   for (unsigned t = 1; t < SHARED_THREADS; ++t)
      args[t].ctx->destroy(args[t].ctx);

   pctx->delete_vs_state(pctx, shared_vs);
   for (unsigned s = 0; s < SHARED_SHADERS; ++s)
      pctx->delete_fs_state(pctx, shared_fs[s]);
   settle();
}

int
main(int argc, char **argv)
{
   simple_mtx_init(&store_lock, mtx_plain);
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
   disk_cache_destroy(agx_screen(screen)->disk_cache);
   agx_screen(screen)->disk_cache = memory;
   pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);
   set_up();

   test_cache();
   test_threads();
   test_cache_validation();
   test_shared_shader_threads();

   pctx->flush(pctx, NULL, 0);
   pctx->bind_fs_state(pctx, NULL);
   pctx->bind_vs_state(pctx, NULL);
   pctx->bind_blend_state(pctx, NULL);
   pctx->bind_rasterizer_state(pctx, NULL);
   pctx->bind_depth_stencil_alpha_state(pctx, NULL);
   pctx->bind_vertex_elements_state(pctx, NULL);
   pctx->set_constant_buffer(pctx, MESA_SHADER_FRAGMENT, 0, NULL);
   struct pipe_framebuffer_state empty_fb = {0};
   pctx->set_framebuffer_state(pctx, &empty_fb);
   pctx->delete_blend_state(pctx, blend[0]);
   pctx->delete_blend_state(pctx, blend[1]);
   pctx->delete_vs_state(pctx, vs);
   pctx->delete_rasterizer_state(pctx, rs_cso);
   pctx->delete_depth_stencil_alpha_state(pctx, zs_cso);
   pctx->delete_vertex_elements_state(pctx, ve_cso);
   pipe_resource_reference(&fs_ubo, NULL);
   pipe_resource_reference(&fb_rt, NULL);
   pctx->destroy(pctx);
   screen->destroy(screen);
   for (unsigned i = 0; i < stored; ++i)
      free(store[i].data);
   driDestroyOptionCache(&cache);
   driDestroyOptionInfo(&info);
   close(fd);
   glsl_type_singleton_decref();
   simple_mtx_destroy(&store_lock);

   printf("blend programs: PASS\n");
   return 0;
}
