/* Copyright 2027 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* A fragment shader that selects its path with uniforms gets variants with the
 * values compiled in (agx_fs_inline_uniforms). They compile on two queues of
 * their own, and draws wait for one of them, but only briefly. Verify that
 *  - the first draw with a set of values decides which program draws with them,
 *    for every later draw, every context and every shader with this source,
 *  - a draw does not wait longer than the screen allows,
 *  - what a draw waits for compiles at normal priority, and not behind what
 *    compiles in the background,
 *  - a variant that was late is there from the first draw of the next start,
 *  - each set takes one place, also if several contexts draw with it at once,
 *    and no more sets get a variant than there are places,
 *  - a variant that cannot be compiled leaves the draws to the other program,
 *  - deleting the shader drops what has not started,
 *  - with a synchronous debug callback the first draw compiles. */
#include <fcntl.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <unistd.h>

#include "aurora/compiler/agx_compile.h"
#include "compiler/nir/nir_builder.h"
#include "pipe/p_context.h"
#include "pipe/p_screen.h"
#include "pipe/p_state.h"
#include "util/disk_cache.h"
#include "util/driconf.h"
#include "util/hash_table.h"
#include "util/os_time.h"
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

/* Occupies every thread of a queue until it is opened. */
#define MAX_THREADS 64
struct gate {
   struct util_queue_fence open;
   struct util_queue_fence done[MAX_THREADS];
   uint32_t waiting;
   unsigned threads;
};

static void
gate_job(void *job, UNUSED void *gdata, UNUSED int thread_index)
{
   struct gate *gate = job;
   p_atomic_inc(&gate->waiting);
   util_queue_fence_wait(&gate->open);
}

static void
close_gate(struct gate *gate, struct util_queue *queue)
{
   gate->threads = queue->max_threads;
   CHECK(gate->threads && gate->threads <= MAX_THREADS);
   gate->waiting = 0;
   util_queue_fence_init(&gate->open);
   util_queue_fence_reset(&gate->open);
   for (unsigned i = 0; i < gate->threads; ++i) {
      util_queue_fence_init(&gate->done[i]);
      util_queue_add_job(queue, gate, &gate->done[i], gate_job, NULL, 0);
   }
   while (p_atomic_read(&gate->waiting) != gate->threads)
      usleep(100);
}

static void
open_gate(struct gate *gate)
{
   util_queue_fence_signal(&gate->open);
   for (unsigned i = 0; i < gate->threads; ++i) {
      util_queue_fence_wait(&gate->done[i]);
      util_queue_fence_destroy(&gate->done[i]);
   }
   util_queue_fence_destroy(&gate->open);
}

/* One for the variants that draws wait for, one for the others */
static struct gate wait_gate, variant_gate;

static void
close_gates(struct pipe_screen *screen)
{
   close_gate(&wait_gate, &agx_screen(screen)->inlined_wait_queue);
   close_gate(&variant_gate, &agx_screen(screen)->inlined_variant_queue);
}

/* Open both and wait for what was queued behind them. */
static void
open_gates(struct pipe_screen *screen)
{
   open_gate(&wait_gate);
   open_gate(&variant_gate);
   util_queue_finish(&agx_screen(screen)->inlined_wait_queue);
   util_queue_finish(&agx_screen(screen)->inlined_variant_queue);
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

/* The screen takes the file. */
static struct pipe_screen *
create_screen(void)
{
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
   driDestroyOptionInfo(&info);
   CHECK(screen);
   return screen;
}

static struct agx_uncompiled_shader *
bind_new_fs(struct pipe_context *pctx)
{
   struct agx_uncompiled_shader *so = create_fs(pctx);
   pctx->bind_fs_state(pctx, so);
   return so;
}

static void
delete_fs(struct pipe_context *pctx, struct agx_uncompiled_shader *so)
{
   pctx->bind_fs_state(pctx, NULL);
   pctx->delete_fs_state(pctx, so);
}

static void
set_wait(struct pipe_screen *screen, int64_t ns)
{
   struct agx_screen *s = agx_screen(screen);
   simple_mtx_lock(&s->inlined_choices_lock);
   s->inlined_wait_left = ns;
   simple_mtx_unlock(&s->inlined_choices_lock);
}

/* Forget all decisions, as a new start does. No shader may be alive. */
static void
forget(struct pipe_screen *screen)
{
   agx_destroy_inlined_choices(agx_screen(screen));
   agx_init_inlined_choices(agx_screen(screen));
}

static void
nice_job(void *job, UNUSED void *gdata, UNUSED int thread_index)
{
   *(int *)job = getpriority(PRIO_PROCESS, 0);
}

static int
get_nice(struct util_queue *queue)
{
   struct util_queue_fence done;
   int nice = -100;
   util_queue_fence_init(&done);
   util_queue_add_job(queue, &nice, &done, nice_job, NULL, 0);
   util_queue_fence_wait(&done);
   util_queue_fence_destroy(&done);
   return nice;
}

/* A draw waits for a thread with the priority of its own, whatever compiles in
 * the background. */
static void
check_queues(struct pipe_screen *screen)
{
   struct util_queue *wait = &agx_screen(screen)->inlined_wait_queue;
   struct util_queue *background = &agx_screen(screen)->inlined_variant_queue;
#ifdef __linux__
   CHECK(get_nice(wait) == getpriority(PRIO_PROCESS, 0));
   CHECK(get_nice(background) == 19);
#endif

   struct draw_state s = create_state(screen);
   struct agx_uncompiled_shader *so = bind_new_fs(s.pctx);
   close_gate(&variant_gate, background);
   set_wait(screen, INT64_MAX / 2);
   set_mode(s.pctx, 1);
   CHECK(uses(draw(s.pctx, so), 1));
   open_gate(&variant_gate);

   delete_fs(s.pctx, so);
   destroy_state(&s);
   forget(screen);
}

/* A variant that is not there at the first draw stays away. */
static void
check_late(struct pipe_screen *screen)
{
   struct draw_state s = create_state(screen), s2 = create_state(screen);
   struct pipe_context *pctx = s.pctx;
   struct agx_uncompiled_shader *so = bind_new_fs(pctx);

   /* With every thread blocked, the draw gives up in time. */
   close_gates(screen);
   set_wait(screen, 20 * 1000 * 1000);
   const int64_t start = os_time_get_nano();
   set_mode(pctx, 1);
   CHECK(!draw(pctx, so)->inline_uniforms);
   CHECK(os_time_get_nano() - start >= 20 * 1000 * 1000);
   CHECK(agx_screen(screen)->inlined_wait_left == 0);
   CHECK(so->nr_inlined_jobs == 1 && so->inlined_choices->nr == 1);
   open_gates(screen);
   CHECK(_mesa_hash_table_num_entries(so->variants) >= 2);

   /* The variant is in the table by now, and the time is there again. */
   set_wait(screen, INT64_MAX / 2);
   for (unsigned i = 0; i < 2; ++i) {
      CHECK(!draw(pctx, so)->inline_uniforms);
      set_mode(pctx, 1);
   }
   s2.pctx->bind_fs_state(s2.pctx, so);
   set_mode(s2.pctx, 1);
   CHECK(!draw(s2.pctx, so)->inline_uniforms);

   /* The same source again, here and in another context. */
   struct agx_uncompiled_shader *again = bind_new_fs(pctx);
   set_mode(pctx, 1);
   CHECK(!draw(pctx, again)->inline_uniforms);
   CHECK(again->inlined_choices == so->inlined_choices);
   CHECK(so->inlined_choices->nr == 1);

   /* Other values are another set. */
   set_mode(pctx, 2);
   CHECK(uses(draw(pctx, again), 2));
   CHECK(so->inlined_choices->nr == 2);
   set_wait(screen, 0);
   set_mode(s2.pctx, 2);
   CHECK(uses(draw(s2.pctx, so), 2));

   s2.pctx->bind_fs_state(s2.pctx, NULL);
   delete_fs(pctx, again);
   pctx->delete_fs_state(pctx, so);
   destroy_state(&s2);
   destroy_state(&s);
   forget(screen);
}

static void
check_sets(struct pipe_screen *screen)
{
   struct draw_state s = create_state(screen);
   struct pipe_context *pctx = s.pctx;
   struct agx_uncompiled_shader *so = bind_new_fs(pctx);
   set_wait(screen, INT64_MAX / 2);

   /* Sets that find no place never get a variant, also after linking again. */
   for (unsigned pass = 0; pass < 3; ++pass) {
      for (uint32_t i = 1; i <= AGX_MAX_INLINED_VARIANTS + 3; ++i) {
         const uint32_t mode = pass == 2 ? AGX_MAX_INLINED_VARIANTS + 4 - i : i;
         set_mode(pctx, mode);
         const struct asahi_fs_shader_key *key = draw(pctx, so);
         CHECK(mode <= AGX_MAX_INLINED_VARIANTS ? uses(key, mode)
                                                : !key->inline_uniforms);
      }
      if (pass == 1) {
         delete_fs(pctx, so);
         so = bind_new_fs(pctx);
      }
   }
   CHECK(so->inlined_choices->nr == AGX_MAX_INLINED_VARIANTS);
   delete_fs(pctx, so);
   forget(screen);

   /* A variant that the first draw finds refused is not used then either. */
   so = bind_new_fs(pctx);
   set_wait(screen, INT64_MAX / 2);
   set_mode(pctx, 1);
   CHECK(uses(draw(pctx, so), 1));
   struct agx_compiled_shader *refused = agx_context(pctx)->fs;
   refused->failed = true;
   so->inlined_choices->nr = 0;
   set_mode(pctx, 1);
   CHECK(!draw(pctx, so)->inline_uniforms);
   CHECK(so->inlined_choices->nr == 1 && !so->inlined_choices->sets[0].inlined);
   delete_fs(pctx, so);
   forget(screen);

   /* Debug messages arrive during the call that causes them. */
   const struct util_debug_callback cb = {.debug_message = debug_message};
   pctx->set_debug_callback(pctx, &cb);
   so = bind_new_fs(pctx);
   set_wait(screen, 0);
   set_mode(pctx, 1);
   CHECK(uses(draw(pctx, so), 1));
   CHECK(so->nr_inlined_jobs == 0 && so->inlined_choices->nr == 1);
   delete_fs(pctx, so);
   pctx->set_debug_callback(pctx, NULL);
   destroy_state(&s);
   forget(screen);
}

static void
check_delete(struct pipe_screen *screen)
{
   struct draw_state s = create_state(screen);
   struct pipe_context *pctx = s.pctx;

   /* With the gates closed this would hang if it waited for the compiles. */
   struct agx_uncompiled_shader *so = bind_new_fs(pctx);
   close_gates(screen);
   for (uint32_t i = 0; i < 3; ++i) {
      set_wait(screen, 1);
      set_mode(pctx, i);
      CHECK(!draw(pctx, so)->inline_uniforms);
   }
   CHECK(so->nr_inlined_jobs == 3);
   delete_fs(pctx, so);
   open_gates(screen);
   forget(screen);

   /* And one that is deleted while they run waits for them. */
   for (unsigned i = 0; i < 20; ++i) {
      so = bind_new_fs(pctx);
      for (uint32_t j = 0; j < 3; ++j) {
         set_wait(screen, 1);
         set_mode(pctx, j);
         draw(pctx, so);
      }
      delete_fs(pctx, so);
      forget(screen);
   }
   destroy_state(&s);
}

struct racer {
   struct draw_state s;
   struct agx_uncompiled_shader *so;
   pthread_barrier_t *barrier;
   bool inlined[3];
};

static void *
race(void *data)
{
   struct racer *r = data;
   r->s.pctx->bind_fs_state(r->s.pctx, r->so);
   for (uint32_t i = 0; i < ARRAY_SIZE(r->inlined); ++i) {
      set_mode(r->s.pctx, i);
      pthread_barrier_wait(r->barrier);
      r->inlined[i] = draw(r->s.pctx, r->so)->inline_uniforms;
      set_mode(r->s.pctx, i);
      CHECK(draw(r->s.pctx, r->so)->inline_uniforms == r->inlined[i]);
   }
   r->s.pctx->bind_fs_state(r->s.pctx, NULL);
   return NULL;
}

/* Contexts that draw with the same new set at once agree. */
static void
check_race(struct pipe_screen *screen)
{
   struct racer r[4];
   pthread_t threads[ARRAY_SIZE(r)];
   pthread_barrier_t barrier;
   pthread_barrier_init(&barrier, NULL, ARRAY_SIZE(r));
   for (unsigned i = 0; i < ARRAY_SIZE(r); ++i)
      r[i] = (struct racer){.s = create_state(screen), .barrier = &barrier};

   for (unsigned round = 0; round < 24; ++round) {
      /* Two shaders with one source, each used by two contexts. */
      for (unsigned i = 0; i < ARRAY_SIZE(r); ++i)
         r[i].so = i < 2 ? create_fs(r[i].s.pctx) : r[i - 2].so;

      /* No time, hardly any, or plenty */
      set_wait(screen, round % 3 == 0   ? 0
                       : round % 3 == 1 ? 300 * 1000
                                        : INT64_MAX / 2);
      for (unsigned i = 0; i < ARRAY_SIZE(r); ++i)
         CHECK(!pthread_create(&threads[i], NULL, race, &r[i]));
      for (unsigned i = 0; i < ARRAY_SIZE(r); ++i)
         pthread_join(threads[i], NULL);

      CHECK(r[0].so->inlined_choices->nr == ARRAY_SIZE(r[0].inlined));
      for (unsigned i = 1; i < ARRAY_SIZE(r); ++i)
         CHECK(!memcmp(r[i].inlined, r[0].inlined, sizeof(r[0].inlined)));

      for (unsigned i = 0; i < 2; ++i)
         r[i].s.pctx->delete_fs_state(r[i].s.pctx, r[i].so);
      forget(screen);
   }
   for (unsigned i = 0; i < ARRAY_SIZE(r); ++i)
      destroy_state(&r[i].s);
   pthread_barrier_destroy(&barrier);
}

struct waiter {
   struct draw_state s;
   struct agx_uncompiled_shader *so;
   pthread_barrier_t *barrier;
   uint32_t mode;
   int64_t ns;
};

static void *
wait_thread(void *data)
{
   struct waiter *w = data;
   w->s.pctx->bind_fs_state(w->s.pctx, w->so);
   set_mode(w->s.pctx, w->mode);
   pthread_barrier_wait(w->barrier);
   const int64_t start = os_time_get_nano();
   CHECK(!draw(w->s.pctx, w->so)->inline_uniforms);
   w->ns = os_time_get_nano() - start;
   w->s.pctx->bind_fs_state(w->s.pctx, NULL);
   return NULL;
}

/* The limit is one for all contexts that wait at once, not one for each. */
static void
check_limit(struct pipe_screen *screen)
{
   const int64_t limit = 300 * 1000 * 1000;
   struct waiter w[4];
   pthread_t threads[ARRAY_SIZE(w)];
   pthread_barrier_t barrier;
   pthread_barrier_init(&barrier, NULL, ARRAY_SIZE(w));
   for (unsigned i = 0; i < ARRAY_SIZE(w); ++i) {
      w[i] = (struct waiter){
         .s = create_state(screen), .barrier = &barrier, .mode = i + 1};
      w[i].so = i ? w[0].so : create_fs(w[0].s.pctx);

      /* Leave nothing else to compile. */
      w[i].s.pctx->bind_fs_state(w[i].s.pctx, w[i].so);
      set_wait(screen, INT64_MAX / 2);
      set_mode(w[i].s.pctx, 9);
      draw(w[i].s.pctx, w[i].so);
   }

   close_gates(screen);
   set_wait(screen, limit);
   for (unsigned i = 0; i < ARRAY_SIZE(w); ++i)
      CHECK(!pthread_create(&threads[i], NULL, wait_thread, &w[i]));
   int64_t total = 0;
   for (unsigned i = 0; i < ARRAY_SIZE(w); ++i) {
      pthread_join(threads[i], NULL);
      total += w[i].ns;
   }
   CHECK(total >= limit && total < 2 * limit);
   CHECK(agx_screen(screen)->inlined_wait_left == 0);
   open_gates(screen);

   w[0].s.pctx->delete_fs_state(w[0].s.pctx, w[0].so);
   for (unsigned i = 0; i < ARRAY_SIZE(w); ++i)
      destroy_state(&w[i].s);
   pthread_barrier_destroy(&barrier);
   forget(screen);
}

/* What was late in one start is there from the first draw of the next. */
static void
check_next_start(void)
{
   for (unsigned start = 0; start < 2; ++start) {
      struct pipe_screen *screen = create_screen();
      struct disk_cache *cache = agx_screen(screen)->disk_cache;
      if (!cache) {
         /* M6 has none (agx_disk_cache_init). */
         CHECK(agx_chip_is_agx3d(agx_screen(screen)->dev.chip));
         screen->destroy(screen);
         return;
      }
      struct draw_state s = create_state(screen);
      set_wait(screen, 0);
      for (unsigned again = 0; again < 2; ++again) {
         struct agx_uncompiled_shader *so = bind_new_fs(s.pctx);

         /* Without the gate, the compile could end before the draw looks. */
         close_gates(screen);
         set_mode(s.pctx, 1);
         CHECK(draw(s.pctx, so)->inline_uniforms == (start == 1));
         CHECK(so->nr_inlined_jobs == (start == 0 && again == 0));
         open_gates(screen);
         disk_cache_wait_for_idle(cache);
         delete_fs(s.pctx, so);
      }

      /* A draw without time left leaves the thread to those that have some. */
      struct agx_uncompiled_shader *so = bind_new_fs(s.pctx);
      close_gate(&wait_gate, &agx_screen(screen)->inlined_wait_queue);
      set_mode(s.pctx, 2 + start);
      CHECK(!draw(s.pctx, so)->inline_uniforms);
      CHECK(so->nr_inlined_jobs == 1);
      util_queue_finish(&agx_screen(screen)->inlined_variant_queue);
      CHECK(_mesa_hash_table_num_entries(so->variants) >= 2);
      open_gate(&wait_gate);

      /* This would hang if it waited for the compile. */
      close_gates(screen);
      set_mode(s.pctx, 4);
      CHECK(!draw(s.pctx, so)->inline_uniforms);
      CHECK(so->nr_inlined_jobs == 2);
      delete_fs(s.pctx, so);
      open_gates(screen);
      destroy_state(&s);
      screen->destroy(screen);
   }
}

int
main(void)
{
   setenv("MESA_SHADER_CACHE_DISABLE", "true", 1);
   struct pipe_screen *screen = create_screen();
   CHECK(util_queue_is_initialized(&agx_screen(screen)->inlined_wait_queue));
   CHECK(util_queue_is_initialized(&agx_screen(screen)->inlined_variant_queue));
   check_queues(screen);
   check_late(screen);
   check_sets(screen);
   check_delete(screen);
   check_race(screen);
   check_limit(screen);
   screen->destroy(screen);

   char dir[] = "/tmp/agx-inlined-variants-XXXXXX";
   CHECK(mkdtemp(dir));
   setenv("MESA_SHADER_CACHE_DIR", dir, 1);
   setenv("MESA_SHADER_CACHE_DISABLE", "false", 1);
   check_next_start();
   char command[sizeof(dir) + 16];
   snprintf(command, sizeof(command), "rm -rf %s", dir);
   CHECK(system(command) == 0);

   puts("inlined uniform variants passed");
   return 0;
}
