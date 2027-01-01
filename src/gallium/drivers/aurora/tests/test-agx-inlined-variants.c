/* Copyright 2027 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* A fragment shader that selects its path with uniforms gets variants with the
 * values compiled in (agx_fs_inline_uniforms). They compile on a queue of their
 * own. Verify that
 *  - a draw does not wait for one: with every thread of the queue blocked it
 *    uses the variant compiled ahead, and the next draw with unchanged state
 *    after the compile uses the new one,
 *  - each set of values is queued once, and no more than the cap are queued,
 *  - a variant that cannot be compiled leaves the draws to the other one,
 *  - deleting the shader drops what has not started,
 *  - contexts that share the shader share the variants,
 *  - with a synchronous debug callback the first draw still compiles. */
#include <fcntl.h>
#include <pthread.h>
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
#include "util/hash_table.h"
#include "util/u_inlines.h"
#include "util/u_queue.h"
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

/* Occupies every thread of the queue until it is opened. */
#define MAX_THREADS 64
static struct {
   struct util_queue_fence open;
   struct util_queue_fence done[MAX_THREADS];
   uint32_t waiting;
   unsigned threads;
} gate;

static void
gate_job(UNUSED void *job, UNUSED void *gdata, UNUSED int thread_index)
{
   p_atomic_inc(&gate.waiting);
   util_queue_fence_wait(&gate.open);
}

static void
close_gate(struct util_queue *queue)
{
   gate.threads = queue->max_threads;
   CHECK(gate.threads && gate.threads <= MAX_THREADS);
   gate.waiting = 0;
   util_queue_fence_init(&gate.open);
   util_queue_fence_reset(&gate.open);
   for (unsigned i = 0; i < gate.threads; ++i) {
      util_queue_fence_init(&gate.done[i]);
      util_queue_add_job(queue, &gate, &gate.done[i], gate_job, NULL, 0);
   }
   while (p_atomic_read(&gate.waiting) != gate.threads)
      usleep(100);
}

static void
open_gate(void)
{
   util_queue_fence_signal(&gate.open);
   for (unsigned i = 0; i < gate.threads; ++i) {
      util_queue_fence_wait(&gate.done[i]);
      util_queue_fence_destroy(&gate.done[i]);
   }
   util_queue_fence_destroy(&gate.open);
}

static void *
create_vs(struct pipe_context *pctx)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "inlined variants vs");
   nir_store_output(&b, nir_imm_vec4(&b, 0, 0, 0, 1), nir_imm_int(&b, 0),
                    .base = 0, .write_mask = 0xf,
                    .io_semantics.location = VARYING_SLOT_POS);
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   struct pipe_shader_state state = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = b.shader,
   };
   return pctx->create_vs_state(pctx, &state);
}

/* if (mode == 1) color = sin(sin(..x)) else color = x * y, with a branch that
 * is too long to become a select. */
static struct agx_uncompiled_shader *
create_fs(struct pipe_context *pctx)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "inlined variants fs");
   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *mode = nir_load_ubo(&b, 1, 32, zero, zero, .align_mul = 16,
                                .align_offset = 0, .range = 16);
   nir_def *fc = nir_load_frag_coord(&b);
   nir_def *x = nir_channel(&b, fc, 0), *y = nir_channel(&b, fc, 1);
   nir_push_if(&b, nir_ieq_imm(&b, mode, 1));
   nir_def *a = x;
   for (unsigned i = 0; i < 12; ++i)
      a = nir_fsin(&b, nir_fmul(&b, a, y));
   nir_push_else(&b, NULL);
   nir_def *c = nir_fmul(&b, x, y);
   nir_pop_if(&b, NULL);
   nir_store_output(&b, nir_replicate(&b, nir_if_phi(&b, a, c), 4), zero,
                    .base = 0, .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_DATA0);
   b.shader->info.num_ubos = 1;
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   struct pipe_shader_state state = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = b.shader,
   };
   struct agx_uncompiled_shader *so = pctx->create_fs_state(pctx, &state);
   CHECK(so);
   agx_shader_wait_ready(so);
   CHECK(so->info.nr_inlinable_uniforms == 1);
   return so;
}

struct draw_state {
   struct pipe_context *pctx;
   void *vs, *rast, *blend, *depth, *ve;
   struct pipe_resource *rt;
};

static struct draw_state
create_state(struct pipe_screen *screen)
{
   struct draw_state s = {.pctx = screen->context_create(screen, NULL, 0)};
   struct pipe_context *pctx = s.pctx;
   CHECK(pctx);

   struct pipe_rasterizer_state rast = {
      .depth_clip_near = true,
      .depth_clip_far = true,
      .point_size = 1,
      .line_width = 1,
   };
   struct pipe_blend_state blend = {.rt[0].colormask = 0xf};
   struct pipe_depth_stencil_alpha_state depth = {0};
   s.vs = create_vs(pctx);
   s.rast = pctx->create_rasterizer_state(pctx, &rast);
   s.blend = pctx->create_blend_state(pctx, &blend);
   s.depth = pctx->create_depth_stencil_alpha_state(pctx, &depth);
   s.ve = pctx->create_vertex_elements_state(pctx, 0, NULL);

   struct pipe_resource templ = {
      .target = PIPE_TEXTURE_2D,
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .width0 = 16,
      .height0 = 16,
      .depth0 = 1,
      .array_size = 1,
      .bind = PIPE_BIND_RENDER_TARGET,
   };
   s.rt = screen->resource_create(screen, &templ);
   CHECK(s.vs && s.rast && s.blend && s.depth && s.ve && s.rt);

   pctx->bind_vs_state(pctx, s.vs);
   pctx->bind_rasterizer_state(pctx, s.rast);
   pctx->bind_blend_state(pctx, s.blend);
   pctx->bind_depth_stencil_alpha_state(pctx, s.depth);
   pctx->bind_vertex_elements_state(pctx, s.ve);

   struct pipe_framebuffer_state fb = {
      .width = 16,
      .height = 16,
      .layers = 1,
      .nr_cbufs = 1,
      .cbufs[0] = {.texture = s.rt, .format = s.rt->format},
   };
   struct pipe_viewport_state vp = {
      .scale = {8, 8, 0.5},
      .translate = {8, 8, 0.5},
   };
   pctx->set_framebuffer_state(pctx, &fb);
   pctx->set_viewport_states(pctx, 0, 1, &vp);
   pctx->set_sample_mask(pctx, ~0u);
   return s;
}

static void
destroy_state(struct draw_state *s)
{
   struct pipe_context *pctx = s->pctx;
   pctx->bind_vs_state(pctx, NULL);
   pctx->bind_fs_state(pctx, NULL);
   pctx->bind_rasterizer_state(pctx, NULL);
   pctx->bind_blend_state(pctx, NULL);
   pctx->bind_depth_stencil_alpha_state(pctx, NULL);
   pctx->bind_vertex_elements_state(pctx, NULL);
   pctx->delete_vs_state(pctx, s->vs);
   pctx->delete_rasterizer_state(pctx, s->rast);
   pctx->delete_blend_state(pctx, s->blend);
   pctx->delete_depth_stencil_alpha_state(pctx, s->depth);
   pctx->delete_vertex_elements_state(pctx, s->ve);
   pipe_resource_reference(&s->rt, NULL);
   pctx->destroy(pctx);
}

static void
set_mode(struct pipe_context *pctx, uint32_t mode)
{
   const uint32_t data[4] = {mode};
   struct pipe_constant_buffer cb = {
      .buffer_size = sizeof(data),
      .user_buffer = data,
   };
   pctx->set_constant_buffer(pctx, MESA_SHADER_FRAGMENT, 0, &cb);
}

/* Draw and return the key of the fragment variant that it used. */
static const struct asahi_fs_shader_key *
draw(struct pipe_context *pctx, struct agx_uncompiled_shader *so)
{
   struct pipe_draw_info info = {
      .mode = MESA_PRIM_TRIANGLES,
      .instance_count = 1,
   };
   struct pipe_draw_start_count_bias d = {.count = 3};
   pctx->draw_vbo(pctx, &info, 0, NULL, &d, 1);

   struct agx_compiled_shader *fs = agx_context(pctx)->fs;
   CHECK(fs && !fs->failed);
   const struct asahi_fs_shader_key *key = NULL;
   simple_mtx_lock(&so->lock);
   hash_table_foreach(so->variants, ent) {
      if (ent->data == fs)
         key = ent->key;
   }
   simple_mtx_unlock(&so->lock);
   CHECK(key);
   return key;
}

static bool
uses(const struct asahi_fs_shader_key *key, uint32_t mode)
{
   return key->inline_uniforms && key->inlined_uniforms[0] == mode;
}

static void
debug_message(UNUSED void *data, UNUSED unsigned *id,
              UNUSED enum util_debug_type type, UNUSED const char *fmt,
              UNUSED va_list args)
{
}

struct racer {
   struct draw_state s;
   struct agx_uncompiled_shader *so;
   pthread_barrier_t *barrier;
};

static void *
race(void *data)
{
   struct racer *r = data;
   r->s.pctx->bind_fs_state(r->s.pctx, r->so);
   for (uint32_t i = 0; i < 3; ++i) {
      set_mode(r->s.pctx, i);
      pthread_barrier_wait(r->barrier);
      draw(r->s.pctx, r->so);
   }
   r->s.pctx->bind_fs_state(r->s.pctx, NULL);
   return NULL;
}

static void
check_race(struct pipe_screen *screen, const struct util_debug_callback *cb)
{
   struct racer r[4];
   pthread_t threads[ARRAY_SIZE(r)];
   pthread_barrier_t barrier;
   pthread_barrier_init(&barrier, NULL, ARRAY_SIZE(r));
   for (unsigned i = 0; i < ARRAY_SIZE(r); ++i) {
      r[i] = (struct racer){.s = create_state(screen), .barrier = &barrier};
      r[i].s.pctx->set_debug_callback(r[i].s.pctx, cb);
   }

   for (unsigned round = 0; round < 8; ++round) {
      struct agx_uncompiled_shader *so = create_fs(r[0].s.pctx);
      for (unsigned i = 0; i < ARRAY_SIZE(r); ++i) {
         r[i].so = so;
         CHECK(!pthread_create(&threads[i], NULL, race, &r[i]));
      }
      for (unsigned i = 0; i < ARRAY_SIZE(r); ++i)
         pthread_join(threads[i], NULL);
      CHECK(so->nr_inlined == 3);
      r[0].s.pctx->delete_fs_state(r[0].s.pctx, so);
   }

   for (unsigned i = 0; i < ARRAY_SIZE(r); ++i) {
      r[i].s.pctx->set_debug_callback(r[i].s.pctx, NULL);
      destroy_state(&r[i].s);
   }
   pthread_barrier_destroy(&barrier);
}

/* A debug callback that blocks the compile which reports to it. */
static struct {
   struct util_queue_fence reached, go;
} hold;

static void
hold_message(UNUSED void *data, UNUSED unsigned *id,
             UNUSED enum util_debug_type type, UNUSED const char *fmt,
             UNUSED va_list args)
{
   if (!util_queue_fence_is_signalled(&hold.reached))
      util_queue_fence_signal(&hold.reached);
   util_queue_fence_wait(&hold.go);
}

static void *
draw_thread(void *data)
{
   struct racer *r = data;
   CHECK(uses(draw(r->s.pctx, r->so), 1));
   return NULL;
}

/* A context whose own draw compiles a variant takes the place first. Another
 * one that drew meanwhile, and changes no state, must still get the variant. */
static void
check_debug_first(struct pipe_screen *screen)
{
   /* M6 sends no message from this compile, so nothing can hold it. */
   if (agx_chip_is_agx3d(agx_screen(screen)->dev.chip))
      return;

   struct racer debug = {.s = create_state(screen)};
   struct draw_state s = create_state(screen);
   const struct util_debug_callback cb = {.debug_message = hold_message};

   debug.so = create_fs(s.pctx);
   s.pctx->bind_fs_state(s.pctx, debug.so);
   set_mode(s.pctx, 2);
   draw(s.pctx, debug.so);
   util_queue_finish(&agx_screen(screen)->inlined_variant_queue);

   /* One draw first, so that only the variant is left to compile. */
   util_queue_fence_init(&hold.reached);
   util_queue_fence_init(&hold.go);
   debug.s.pctx->bind_fs_state(debug.s.pctx, debug.so);
   debug.s.pctx->set_debug_callback(debug.s.pctx, &cb);
   set_mode(debug.s.pctx, 2);
   CHECK(uses(draw(debug.s.pctx, debug.so), 2));
   util_queue_fence_reset(&hold.reached);
   util_queue_fence_reset(&hold.go);
   set_mode(debug.s.pctx, 1);

   pthread_t thread;
   CHECK(!pthread_create(&thread, NULL, draw_thread, &debug));
   util_queue_fence_wait(&hold.reached);
   CHECK(debug.so->nr_inlined == 2);
   set_mode(s.pctx, 1);
   CHECK(!draw(s.pctx, debug.so)->inline_uniforms);
   util_queue_fence_signal(&hold.go);
   pthread_join(thread, NULL);
   CHECK(debug.so->nr_inlined == 2);
   CHECK(uses(draw(s.pctx, debug.so), 1));

   debug.s.pctx->set_debug_callback(debug.s.pctx, NULL);
   debug.s.pctx->bind_fs_state(debug.s.pctx, NULL);
   s.pctx->bind_fs_state(s.pctx, NULL);
   s.pctx->delete_fs_state(s.pctx, debug.so);
   util_queue_fence_destroy(&hold.reached);
   util_queue_fence_destroy(&hold.go);
   destroy_state(&s);
   destroy_state(&debug.s);
}

static void
check(struct pipe_screen *screen)
{
   struct util_queue *queue = &agx_screen(screen)->inlined_variant_queue;
   CHECK(util_queue_is_initialized(queue));
   struct draw_state s = create_state(screen), s2 = create_state(screen);
   struct pipe_context *pctx = s.pctx;

   /* A draw uses the variant compiled ahead and does not wait. */
   struct agx_uncompiled_shader *so = create_fs(pctx);
   pctx->bind_fs_state(pctx, so);
   close_gate(queue);
   set_mode(pctx, 1);
   CHECK(!draw(pctx, so)->inline_uniforms);
   CHECK(so->nr_inlined == 1);

   /* The same values again, here and in another context, queue nothing. */
   set_mode(pctx, 1);
   CHECK(!draw(pctx, so)->inline_uniforms);
   s2.pctx->bind_fs_state(s2.pctx, so);
   set_mode(s2.pctx, 1);
   CHECK(!draw(s2.pctx, so)->inline_uniforms);
   CHECK(so->nr_inlined == 1);

   /* Once it is done, a draw that changes no state takes it. */
   open_gate();
   util_queue_finish(queue);
   CHECK(uses(draw(pctx, so), 1));
   CHECK(uses(draw(s2.pctx, so), 1));
   CHECK(uses(draw(pctx, so), 1));

   /* Values past the cap queue nothing, those before it keep their variant. */
   for (uint32_t i = 1; i <= AGX_MAX_INLINED_VARIANTS + 3; ++i) {
      set_mode(pctx, i);
      draw(pctx, so);
   }
   CHECK(so->nr_inlined == AGX_MAX_INLINED_VARIANTS);
   util_queue_finish(queue);
   for (uint32_t i = 1; i <= AGX_MAX_INLINED_VARIANTS + 3; ++i) {
      set_mode(pctx, i);
      const struct asahi_fs_shader_key *key = draw(pctx, so);
      CHECK(i <= AGX_MAX_INLINED_VARIANTS ? uses(key, i)
                                          : !key->inline_uniforms);
   }

   /* A variant that could not be compiled does not cost the draw. */
   set_mode(pctx, 2);
   CHECK(uses(draw(pctx, so), 2));
   struct agx_compiled_shader *refused = agx_context(pctx)->fs;
   refused->failed = true;
   set_mode(pctx, 2);
   CHECK(!draw(pctx, so)->inline_uniforms);
   refused->failed = false;

   s2.pctx->bind_fs_state(s2.pctx, NULL);
   pctx->bind_fs_state(pctx, NULL);
   pctx->delete_fs_state(pctx, so);

   /* Deleting a shader drops its queued compiles: with the gate closed this
    * would hang if it waited for them. */
   so = create_fs(pctx);
   pctx->bind_fs_state(pctx, so);
   close_gate(queue);
   for (uint32_t i = 0; i < 3; ++i) {
      set_mode(pctx, i);
      CHECK(!draw(pctx, so)->inline_uniforms);
   }
   CHECK(so->nr_inlined == 3);
   pctx->bind_fs_state(pctx, NULL);
   pctx->delete_fs_state(pctx, so);
   open_gate();

   /* And one that is deleted while they run waits for them. */
   for (unsigned i = 0; i < 20; ++i) {
      so = create_fs(pctx);
      pctx->bind_fs_state(pctx, so);
      for (uint32_t j = 0; j < 3; ++j) {
         set_mode(pctx, j);
         draw(pctx, so);
      }
      pctx->bind_fs_state(pctx, NULL);
      pctx->delete_fs_state(pctx, so);
   }

   /* Debug messages arrive during the call that causes them. */
   const struct util_debug_callback cb = {.debug_message = debug_message};
   pctx->set_debug_callback(pctx, &cb);
   so = create_fs(pctx);
   pctx->bind_fs_state(pctx, so);
   set_mode(pctx, 1);
   CHECK(uses(draw(pctx, so), 1));
   CHECK(so->nr_inlined == 1);
   pctx->bind_fs_state(pctx, NULL);
   pctx->delete_fs_state(pctx, so);
   pctx->set_debug_callback(pctx, NULL);

   /* Contexts that compile the same set at once take one place, whether their
    * draws compile or the queue does. */
   check_race(screen, &cb);
   check_race(screen, NULL);
   check_debug_first(screen);

   destroy_state(&s2);
   destroy_state(&s);
}

int
main(void)
{
   /* Every variant has to be compiled, not read from an earlier run. */
   setenv("MESA_SHADER_CACHE_DISABLE", "true", 1);

   const int fd = open("/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
   CHECK(fd >= 0);

   static const driOptionDescription options[] = {
#include "driinfo_asahi.h"
   };
   driOptionCache info, cache;
   driParseOptionInfo(&info, options, ARRAY_SIZE(options));
   struct pipe_screen_config config = {
      .options = &cache,
      .options_info = &info,
   };
   struct pipe_screen *screen = agx_screen_create(fd, NULL, &config);
   CHECK(screen);
   check(screen);
   screen->destroy(screen);
   driDestroyOptionInfo(&info);
   close(fd);
   puts("inlined uniform variants passed");
   return 0;
}
