/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * Host test for the order of a present and the frame drawn after it, on
 * Windows (agx_d3dkmt_present_fence()). It compiles the real
 * agx_device_d3dkmt.c against a few stand-ins for Windows (win32-host).
 *
 * First the calls themselves. Then a small model of Windows' scheduler plays
 * what the driver queued, after event traces of a game and a test program:
 *
 *  - A node takes two packets. While it is full no other context gets a turn,
 *    not even for a present that never goes there.
 *  - The context that had its turn keeps it until it has to wait.
 *  - But a signal that releases another context hands the turn over at once,
 *    and what is behind it in its own queue has to wait for the next one.
 *
 * Without the order every second present comes a whole packet of the next frame
 * too late, and just so with the signal ahead of the present.
 *
 * Not built by meson, as agx_d3dkmt_core_tests.c. From the top of the tree,
 * with a build folder for the generated headers and libmesa_util:
 *   cc -D_WIN32 -Isrc/aurora/lib/tests/win32-host -I<KMD contract headers> ...
 *      src/aurora/lib/tests/test-d3dkmt-present-order.c
 *      src/aurora/lib/agx_d3dkmt_core.c <KMD>/agxw_contract.c
 *      <build>/src/util/libmesa_util.a
 * Functions of other files that the test does not reach stay undefined; tell
 * the linker to accept that.
 */

#undef NDEBUG
#include <windows.h>
#include "util/simple_mtx.h"

static simple_mtx_t *g_counted_ws_lock;
static unsigned g_ws_lock_count;
static unsigned g_lock_at_signal;
static unsigned g_lock_at_wait;

static inline void
test_counted_simple_mtx_lock(simple_mtx_t *mtx)
{
   if (g_counted_ws_lock != NULL && mtx == g_counted_ws_lock)
      g_ws_lock_count++;
   simple_mtx_lock(mtx);
}
#define simple_mtx_lock(m) test_counted_simple_mtx_lock(m)

#include "../agx_device_d3dkmt.c"

#undef simple_mtx_lock

#include "gallium/frontends/aurora_d3d11/aurora_present_order.h"
#include <assert.h>

#define CHECK(cond)                                                            \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__,    \
                 #cond);                                                       \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

bool agx_perfstats_on;
struct agx_perfstats agx_perfstats;
_Thread_local uint8_t agx_perf_tls_site;
_Thread_local uint8_t agx_perf_tls_kind;

UINT
GetWriteWatch(DWORD flags, PVOID base, SIZE_T size, PVOID *addrs,
              ULONG_PTR *count, DWORD *gran)
{
   (void)flags; (void)base; (void)size; (void)addrs;
   *gran = 4096u;
   *count = 0u;
   return 0u;
}

UINT
ResetWriteWatch(LPVOID base, SIZE_T size)
{
   (void)base; (void)size;
   return 0u;
}

void
agx_bo_unreference(struct agx_device *dev, struct agx_bo *bo)
{
   (void)dev; (void)bo;
}

bool
agx_bridge_vma_winsys_healthy(const struct agx_d3dkmt_winsys *ws)
{
   (void)ws;
   return true;
}

/* -------------------------------------------------------------------------
 * What the driver queued
 * ------------------------------------------------------------------------- */
enum kind { DRAW, WAIT, SIGNAL, PRESENT };
struct packet {
   enum kind kind;
   uint32_t fence;
   uint64_t value;
   double length; /* of a draw, ms */
   unsigned frame;
};
#define DRAWING 0x11u
#define PRESENTING 0x22u
#define MAX_PACKETS 4096u
struct queue {
   struct packet p[MAX_PACKETS];
   unsigned count, next;
};
static struct queue g_drawing, g_presenting;
static unsigned g_fences, g_destroyed, g_contexts_destroyed;
static uint64_t g_cpu[8];
static bool g_refuse_wait;

static struct packet *
put(uint32_t context, enum kind kind, uint32_t fence, uint64_t value)
{
   struct queue *q = context == DRAWING ? &g_drawing : &g_presenting;
   CHECK(context == DRAWING || context == PRESENTING);
   CHECK(q->count < MAX_PACKETS);
   struct packet *p = &q->p[q->count++];
   *p = (struct packet){.kind = kind, .fence = fence, .value = value};
   return p;
}

static agx_kmt_status AGX_KMT_API
fake_create_sync(struct agx_kmt_createsyncobj2 *c)
{
   CHECK(c->Info.Type == AGX_KMT_SYNC_MONITORED_FENCE);
   CHECK(++g_fences < ARRAY_SIZE(g_cpu));
   c->hSyncObject = 0x100u + g_fences;
   c->Info.MonitoredFence.FenceValueCPUVirtualAddress = &g_cpu[g_fences];
   return 0;
}

static agx_kmt_status AGX_KMT_API
fake_destroy_sync(const struct agx_kmt_destroysyncobj *d)
{
   CHECK(d->hSyncObject != 0);
   g_destroyed++;
   return 0;
}

static agx_kmt_status AGX_KMT_API
fake_destroy_context(const struct agx_kmt_destroycontext *d)
{
   CHECK(d->hContext == DRAWING);
   g_contexts_destroyed++;
   return 0;
}

static agx_kmt_status AGX_KMT_API
fake_wait(const struct agx_kmt_waitsyncfromgpu *w)
{
   g_lock_at_wait = g_ws_lock_count;
   CHECK(w->ObjectCount == 1);
   if (g_refuse_wait)
      return (agx_kmt_status)0xC000000Du;
   put(w->hContext, WAIT, w->ObjectHandleArray[0], w->MonitoredFenceValueArray[0]);
   return 0;
}

static agx_kmt_status AGX_KMT_API
fake_submit(const struct agx_kmt_submitcommand *c)
{
   CHECK(c->BroadcastContextCount == 1);
   put(c->BroadcastContext[0], DRAW, 0, 0);
   return 0;
}

static agx_kmt_status AGX_KMT_API
fake_signal(const struct agx_kmt_signalsyncfromgpu *c)
{
   g_lock_at_signal = g_ws_lock_count;
   CHECK(c->ObjectCount == 1); /* no other fence was asked for */
   put(c->hContext, SIGNAL, c->ObjectHandleArray[0], c->MonitoredFenceValueArray[0]);
   return 0;
}

static agx_kmt_status AGX_KMT_API
fake_invalidate(const struct agx_kmt_invalidatecache *c)
{
   (void)c;
   return 0;
}

static struct agx_device g_dev;
static struct drm_asahi_params_global g_params;
static struct agx_d3dkmt_winsys_ext *g_ext;
static struct agx_d3dkmt_winsys *g_ws;
static struct agx_d3dkmt_ctx g_contexts[2];
static uint64_t g_drawn; /* the CPU's view of the drawing context's fence */
static uint8_t g_ring_memory[AGX_D3DKMT_STAGING_RING * AGX_D3DKMT_STAGING_SLOT_SIZE];

static void
finish(void)
{
   g_counted_ws_lock = NULL;
   if (g_ext == NULL)
      return;
   for (unsigned i = 0; i < ARRAY_SIZE(g_contexts); ++i) {
      free(g_contexts[i].priv_scratch);
      free(g_contexts[i].defer_cmdbuf);
   }
   util_sparse_array_finish(&g_dev.bo_map);
   simple_mtx_destroy(&g_ws->explicit_dirty_lock);
   simple_mtx_destroy(&g_ws->lock);
   simple_mtx_destroy(&g_ext->deferred_destroy_lock);
   simple_mtx_destroy(&g_ws->ww_lock);
   simple_mtx_destroy(&g_dev.bo_map_lock);
   free(g_ext);
   g_ext = NULL;
   g_ws = NULL;
}

static void
start(void)
{
   finish();
   g_ext = calloc(1, sizeof(*g_ext));
   CHECK(g_ext != NULL);
   g_ws = &g_ext->base;
   memset(g_contexts, 0, sizeof(g_contexts));
   memset(&g_dev, 0, sizeof(g_dev));
   memset(&g_drawing, 0, sizeof(g_drawing));
   memset(&g_presenting, 0, sizeof(g_presenting));
   memset(g_cpu, 0, sizeof(g_cpu));
   g_fences = g_destroyed = g_contexts_destroyed = 0;
   g_refuse_wait = false;
   g_dev.hdev = g_ws;
   g_dev.is_d3dkmt = true;
   g_ws->dev = &g_dev;
   g_ws->device = 0x40000040u;
   g_ws->fns.CreateSynchronizationObject2 = fake_create_sync;
   g_ws->fns.DestroySynchronizationObject = fake_destroy_sync;
   g_ws->fns.DestroyContext = fake_destroy_context;
   g_ws->fns.WaitForSynchronizationObjectFromGpu = fake_wait;
   g_ws->fns.SignalSynchronizationObjectFromGpu = fake_signal;
   g_ws->fns.SubmitCommand = fake_submit;
   g_ws->fns.InvalidateCache = fake_invalidate;
   g_params.max_commands_per_submission = 64;
   g_dev.params = g_params;
   g_ws->params = &g_params;
   g_ws->policy = agx_d3dkmt_policy_default();
   g_ws->policy.needs_residency = false;
   g_ws->ws_instance_id = 1;
   g_ws->explicit_dirty_cache_epoch = 1;
   simple_mtx_init(&g_dev.bo_map_lock, mtx_plain);
   util_sparse_array_init(&g_dev.bo_map, sizeof(struct agx_bo), 512);
   simple_mtx_init(&g_ws->ww_lock, mtx_plain);
   simple_mtx_init(&g_ext->deferred_destroy_lock, mtx_plain);
   static struct agx_va va;
   static struct agx_bo ring;
   va = (struct agx_va){.addr = g_ws->policy.layout.user_start + (1u << 26),
                        .size_B = sizeof(g_ring_memory)};
   ring = (struct agx_bo){.va = &va, .size = sizeof(g_ring_memory), .dev = &g_dev,
                          ._map = g_ring_memory, .refcnt = 1, .uapi_handle = 1,
                          .flags = AGX_BO_NO_AMBIENT_CPU_READ | AGX_BO_NO_CONSERVATIVE_WRITE};
   g_contexts[0].staging_ring = &ring;
   g_contexts[0].fence_cpu = &g_drawn;
   g_drawn = 0;
   simple_mtx_init(&g_ws->lock, mtx_plain);
   simple_mtx_init(&g_ws->explicit_dirty_lock, mtx_plain);
   g_contexts[0].hContext = DRAWING;
   g_contexts[0].fence = 0x99u;
   g_ws->ctxs = g_contexts;
   g_ws->ctx_capacity = 2;
}

/* The driver's two ways to Windows, by turns: at once, and collected first. */
static void
submit(double length, unsigned frame)
{
   static unsigned turn;
   struct { struct drm_asahi_cmd_header header; uint8_t body[16]; } command = {
      .header = {.cmd_type = DRM_ASAHI_CMD_RENDER, .size = 16},
   };
   struct drm_asahi_submit s = {
      .queue_id = 1,
      .cmdbuf = (uintptr_t)&command,
      .cmdbuf_size = sizeof(command),
   };
   struct agx_submit_virt later = {.defer_submit = true};
   const unsigned before = g_drawing.count;
   if (turn++ & 1) {
      CHECK(d3dkmt_submit(&g_dev, &s, NULL) == 0);
   } else {
      /* An idle GPU gets it at the fourth command, a busy one later. */
      CHECK(d3dkmt_submit(&g_dev, &s, &later) == 0);
      CHECK(g_drawing.count == before);
      CHECK(agx_d3dkmt_flush_queue(&g_dev, 1) == 0);
   }
   struct packet *p = &g_drawing.p[before];
   CHECK(g_drawing.count >= before + 2 && p->kind == DRAW);
   p->length = length;
   p->frame = frame;
}

/* Where the signal is. BEHIND is what the frontend does. */
enum order { NONE, AHEAD, BEHIND };

/* As submit_present() of the Direct3D 11 frontend. */
static void
present(enum order order, unsigned frame)
{
   agx_kmt_handle fence = 0;
   uint64_t value = 0;
   put(PRESENTING, WAIT, 0x99u, g_ws->ctxs[0].fence_next);
   if (order)
      CHECK(agx_d3dkmt_present_fence(&g_dev, 1, &fence, &value));
   if (order == AHEAD)
      put(PRESENTING, SIGNAL, fence, value);
   put(PRESENTING, PRESENT, 0, 0)->frame = frame;
   if (order == BEHIND)
      put(PRESENTING, SIGNAL, fence, value);
   if (order)
      agx_d3dkmt_present_signalled(&g_dev, 1, value);
}

/* -------------------------------------------------------------------------
 * 1. The calls
 * ------------------------------------------------------------------------- */
static void
test_calls(void)
{
   agx_kmt_handle fence = 0, again = 0;
   uint64_t value = 0;

   start();
   CHECK(!agx_d3dkmt_present_fence(&g_dev, 0, &fence, &value));
   CHECK(!agx_d3dkmt_present_fence(&g_dev, 2, &fence, &value));
   CHECK(!agx_d3dkmt_present_fence(NULL, 1, &fence, &value));
   CHECK(!agx_d3dkmt_present_fence(&g_dev, 1, NULL, &value));
   CHECK(!agx_d3dkmt_present_fence(&g_dev, 1, &fence, NULL));
   CHECK(g_fences == 0);

   /* A value that was handed out but never signalled holds nobody up. */
   CHECK(agx_d3dkmt_present_fence(&g_dev, 1, &fence, &value) && value == 1);
   submit(1, 0);
   CHECK(g_drawing.count == 2);

   /* One wait, behind the first submission, not before it, and only one. */
   CHECK(agx_d3dkmt_present_fence(&g_dev, 1, &again, &value) && value == 2);
   CHECK(again == fence && g_fences == 1);
   agx_d3dkmt_present_signalled(&g_dev, 1, value);
   CHECK(g_drawing.count == 2);
   submit(1, 1);
   submit(1, 1);
   CHECK(g_drawing.count == 7);
   CHECK(g_drawing.p[2].kind == DRAW && g_drawing.p[3].kind == SIGNAL);
   CHECK(g_drawing.p[4].kind == WAIT && g_drawing.p[4].fence == fence &&
         g_drawing.p[4].value == 2);
   CHECK(g_drawing.p[5].kind == DRAW);

   /* Two presents before the next drawing: the later one counts. */
   for (unsigned i = 0; i < 2; ++i) {
      CHECK(agx_d3dkmt_present_fence(&g_dev, 1, &fence, &value));
      agx_d3dkmt_present_signalled(&g_dev, 1, value);
   }
   submit(1, 2);
   CHECK(g_drawing.count == 10 && g_drawing.p[9].value == 4);

   /* The present had its turn already. */
   CHECK(agx_d3dkmt_present_fence(&g_dev, 1, &fence, &value));
   agx_d3dkmt_present_signalled(&g_dev, 1, value);
   g_cpu[1] = value;
   submit(1, 3);
   CHECK(g_drawing.count == 12);

   /* A value nobody handed out would never come. */
   agx_d3dkmt_present_signalled(&g_dev, 1, value + 1);
   submit(1, 3);
   CHECK(g_drawing.count == 14);

   /* A refused wait costs the order, not the device, and rate-limits logs. */
   g_refuse_wait = true;
   for (unsigned i = 0; i < 12; ++i) {
      CHECK(agx_d3dkmt_present_fence(&g_dev, 1, &fence, &value));
      agx_d3dkmt_present_signalled(&g_dev, 1, value);
      submit(1, 4);
   }
   g_refuse_wait = false;
   CHECK(!g_ws->device_lost && !g_ws->ctxs[0].submit_failed);
   CHECK(g_ws->present_wait_err_logged == 8u);
   const unsigned after_refused = g_drawing.count;
   submit(1, 4);
   CHECK(g_drawing.count == after_refused + 2);

   /* A lost device hands out nothing. */
   g_ws->device_lost = true;
   CHECK(!agx_d3dkmt_present_fence(&g_dev, 1, &fence, &value));
   g_ws->device_lost = false;

   /* The fence goes with its queue. */
   struct drm_asahi_queue_destroy destroy = {.queue_id = 1};
   CHECK(d3dkmt_queue_destroy(&g_dev, &destroy) == 0);
   CHECK(g_contexts_destroyed == 1 && g_destroyed == 2);
   agx_d3dkmt_present_signalled(&g_dev, 1, 1);
}

/* -------------------------------------------------------------------------
 * 2. The scheduler
 * ------------------------------------------------------------------------- */
#define FRAMES 200u
struct played {
   double presented[FRAMES], drawn[FRAMES];
   double called[FRAMES]; /* the program calls Present */
   double idle;           /* of the GPU between the first and the last packet */
};

/* What a program does for each frame: its packets, when it hands them over and
 * when it calls Present. */
struct program {
   const char *name;
   unsigned count;
   struct { double at, length; } packet[6];
   double cpu;
   double compositor; /* ms of the GPU, 120 times a second, before all others */
};

static uint64_t g_reached[2]; /* the drawing's fence, the present's */

static uint64_t *
reached(uint32_t fence)
{
   return &g_reached[fence == 0x99u ? 0 : 1];
}

static bool
ready(const struct queue *q)
{
   const struct packet *p = &q->p[q->next];
   return q->next < q->count &&
          (p->kind != WAIT || *reached(p->fence) >= p->value);
}

/* It starts a frame when the present of the last but one has had its turn, as
 * DXGI has it with a frame latency of two. */
struct game {
   const struct program *program;
   enum order order;
   unsigned frame, step;
   double from; /* < 0: waits for a present */
};

/* Returns when it does the next thing. */
static double
game_step(struct game *g, struct played *out, double t)
{
   const struct program *p = g->program;
   while (g->frame < FRAMES) {
      if (g->from < 0) {
         if (g->frame >= 2 && out->presented[g->frame - 2] == 0)
            return 1e30;
         g->from = t;
      }
      const double at = g->from + (g->step < p->count ? p->packet[g->step].at : p->cpu);
      if (at > t)
         return at;
      if (g->step < p->count) {
         submit(p->packet[g->step++].length, g->frame);
         continue;
      }
      out->called[g->frame] = t;
      present(g->order, g->frame++);
      g->step = 0;
      g->from = -1;
   }
   return 1e30;
}

#define SEEN 0.07 /* the end of a packet, by Windows */
#define TURN 0.01 /* a present */

static void
play(struct played *out, const struct program *program, enum order order)
{
   start();
   struct { struct packet *p; double end; } node[2] = {{0}};
   unsigned on_node = 0;
   struct queue *turn = &g_drawing;
   struct game game = {.program = program, .order = order, .from = -1};
   static struct packet compositor = {.kind = DRAW, .frame = ~0u};
   double t = 0, gpu_free = 0, compose = 3;
   memset(out, 0, sizeof(*out));
   memset(g_reached, 0, sizeof(g_reached));

   while (game.frame < FRAMES || on_node || ready(&g_drawing) || ready(&g_presenting)) {
      double next = game_step(&game, out, t);
      struct packet *p = NULL;
      struct queue *q = NULL;
      if (program->compositor > 0 && compose <= t && on_node < 2) {
         compositor.length = program->compositor;
         p = &compositor;
         compose += 1000.0 / 120;
      }
      for (unsigned n = 0; n < 2 && !p; ++n) {
         q = !n ? turn : turn == &g_drawing ? &g_presenting : &g_drawing;
         if (ready(q) && (on_node < 2 || (!n && q->p[q->next].kind != DRAW)))
            p = &q->p[q->next];
      }
      if (p) {
         if (p != &compositor) {
            q->next++;
            turn = q;
         }
         if (p->kind == DRAW) {
            const double begin = MAX2(gpu_free, t);
            out->idle += gpu_free > 0 ? begin - gpu_free : 0;
            gpu_free = begin + p->length;
            node[on_node].p = p;
            node[on_node++].end = gpu_free;
         } else if (p->kind == SIGNAL && q == &g_presenting) {
            const bool waited = !ready(&g_drawing);
            *reached(p->fence) = g_cpu[1] = p->value;
            if (waited && ready(&g_drawing))
               turn = &g_drawing;
         } else if (p->kind == PRESENT) {
            out->presented[p->frame] = t += TURN;
         } /* else the drawing's own signal: reached when its packet ends */
         continue;
      }

      if (on_node)
         next = MIN2(next, node[0].end + SEEN);
      if (program->compositor > 0 && compose > t)
         next = MIN2(next, compose);
      CHECK(next < 1e30); /* or both wait for each other */
      t = MAX2(t, next);
      if (on_node && node[0].end + SEEN <= t) {
         p = node[0].p;
         if (p != &compositor) {
            out->drawn[p->frame] = t;
            g_drawn = *reached(0x99u) = p[1].value;
         }
         node[0] = node[1];
         node[1].p = NULL;
         node[1].end = 0;
         on_node--;
      }
   }
   /* Nobody waits for ever. */
   CHECK(g_drawing.next == g_drawing.count && g_presenting.next == g_presenting.count);
}

struct result {
   double rate, correlation, change;
   unsigned late; /* presents more than 1 ms behind the drawing, percent */
};

static struct result
judge(const struct played *p)
{
   struct result r = {0};
   double d[FRAMES], mean = 0, sum = 0, both = 0;
   const unsigned from = 20, n = FRAMES - from;
   for (unsigned f = from; f < FRAMES; ++f) {
      CHECK(p->presented[f] >= p->drawn[f]);
      CHECK(p->presented[f] >= p->presented[f - 1]);
      r.late += p->presented[f] - p->drawn[f] > 1;
      mean += d[f] = p->called[f] - p->called[f - 1];
   }
   mean /= n;
   for (unsigned f = from; f < FRAMES; ++f) {
      sum += (d[f] - mean) * (d[f] - mean);
      if (f > from) {
         both += (d[f] - mean) * (d[f - 1] - mean);
         r.change += fabs(d[f] - d[f - 1]) / (n - 1);
      }
   }
   r.correlation = sum / n > 1e-4 ? both / sum : 0;
   r.rate = 1000 / mean;
   r.late = r.late * 100 / n;
   return r;
}

static const struct program g_programs[] = {
   {"three packets, as a test program's trace", 3, {{3.6, 6}, {3.94, 1.4}, {3.96, .06}}, 4, .35},
   {"six packets, as a game's menu", 6, {{.9, .6}, {1.7, .8}, {2.6, 1.5}, {3.3, 5.2}, {3.4, .1}, {3.65, .2}}, 3.7, .35},
   {"one packet of 8 ms", 1, {{3.96, 8}}, 4, .35},
   {"one packet of 8 ms, a long compositor", 1, {{3.96, 7.5}}, 4, 1.0},
   {"limited by the processor", 3, {{9, 6}, {9.9, 1.4}, {9.95, .06}}, 10, .35},
};

static void
test_scheduler(void)
{
   static struct played played;
   static const char *const names[] = {"none", "ahead", "behind"};
   for (unsigned i = 0; i < ARRAY_SIZE(g_programs); ++i) {
      struct result r[3];
      printf("%s\n", g_programs[i].name);
      for (enum order o = NONE; o <= BEHIND; ++o) {
         play(&played, &g_programs[i], o);
         r[o] = judge(&played);
         printf("   %-7s %6.1f fps, neighbours %+.2f, change %5.2f ms, late %3u %%, idle %5.1f ms\n",
                names[o], r[o].rate, r[o].correlation, r[o].change, r[o].late, played.idle);
      }
      CHECK(r[BEHIND].rate > r[NONE].rate * 0.985);
      if (i < 2) {
         /* The fault, that a signal ahead of the present does not mend it,
          * and that one behind it does. */
         CHECK(r[NONE].late > 40 && r[NONE].correlation < -0.9);
         CHECK(r[AHEAD].late > 40 && r[AHEAD].correlation < -0.9);
         /* Now and then the compositor joins the first packet on the node. */
         CHECK(r[BEHIND].late < 10 && r[BEHIND].change < 1);
         CHECK(r[BEHIND].rate > r[NONE].rate * 1.04);
      }
   }
}

/* -------------------------------------------------------------------------
 * 3. Hot-path lock count and Blt/MSAA present classification
 * ------------------------------------------------------------------------- */
static void
test_zero_lock_reacquire(void)
{
   start();
   struct { struct drm_asahi_cmd_header header; uint8_t body[16]; } command = {
      .header = {.cmd_type = DRM_ASAHI_CMD_RENDER, .size = 16},
   };
   struct drm_asahi_submit s = {
      .queue_id = 1,
      .cmdbuf = (uintptr_t)&command,
      .cmdbuf_size = sizeof(command),
   };
   struct agx_submit_virt later = {.defer_submit = true};

   /* Direct submit without a pending present: 5 ws->lock acquisitions
    * (empty defer check, acquire refs, build signals/retire, commit staging +
    * snapshot present_wait, drop refs). Only 2 locks occur after signal
    * (commit + drop refs), proving zero re-lock in d3dkmt_wait_for_present(). */
   g_counted_ws_lock = &g_ws->lock;
   g_ws_lock_count = 0;
   CHECK(d3dkmt_submit(&g_dev, &s, NULL) == 0);
   CHECK(g_ws_lock_count == 5u);
   CHECK(g_ws_lock_count - g_lock_at_signal == 2u);

   /* Direct submit WITH a pending present takes the exact same 5 locks and
    * only 1 lock between signal and present wait (the commit lock). */
   agx_kmt_handle fence = 0;
   uint64_t value = 0;
   CHECK(agx_d3dkmt_present_fence(&g_dev, 1, &fence, &value));
   agx_d3dkmt_present_signalled(&g_dev, 1, value);
   g_ws_lock_count = 0;
   g_lock_at_wait = 0;
   CHECK(d3dkmt_submit(&g_dev, &s, NULL) == 0);
   CHECK(g_ws_lock_count == 5u);
   CHECK(g_lock_at_wait - g_lock_at_signal == 1u);
   CHECK(g_ws_lock_count - g_lock_at_signal == 2u);
   CHECK(g_drawing.p[g_drawing.count - 1].kind == WAIT &&
         g_drawing.p[g_drawing.count - 1].value == value);

   /* Deferred flush without a pending present: 4 ws->lock acquisitions
    * (claim defer_flushing, advance retire, commit+snapshot, drop refs),
    * only 2 after signal. */
   CHECK(d3dkmt_submit(&g_dev, &s, &later) == 0);
   g_ws_lock_count = 0;
   CHECK(agx_d3dkmt_flush_queue(&g_dev, 1) == 0);
   CHECK(g_ws_lock_count == 4u);
   CHECK(g_ws_lock_count - g_lock_at_signal == 2u);

   /* Deferred flush WITH a pending present takes the exact same 4 locks and
    * only 1 lock between signal and present wait. */
   CHECK(agx_d3dkmt_present_fence(&g_dev, 1, &fence, &value));
   agx_d3dkmt_present_signalled(&g_dev, 1, value);
   CHECK(d3dkmt_submit(&g_dev, &s, &later) == 0);
   g_ws_lock_count = 0;
   g_lock_at_wait = 0;
   CHECK(agx_d3dkmt_flush_queue(&g_dev, 1) == 0);
   CHECK(g_ws_lock_count == 4u);
   CHECK(g_lock_at_wait - g_lock_at_signal == 1u);
   CHECK(g_ws_lock_count - g_lock_at_signal == 2u);
   CHECK(g_drawing.p[g_drawing.count - 1].kind == WAIT &&
         g_drawing.p[g_drawing.count - 1].value == value);

   g_counted_ws_lock = NULL;
}

static void
test_present_classification(void)
{
   /* Exhaustive single-step classification over all boolean & alloc inputs. */
   const uint32_t allocs[] = {0u, 0x10u, 0x20u};
   for (unsigned flip = 0; flip < 2; ++flip)
      for (unsigned dwm = 0; dwm < 2; ++dwm)
         for (unsigned has_dst = 0; has_dst < 2; ++has_dst)
            for (unsigned d_i = 0; d_i < 2; ++d_i)
               for (unsigned resolve = 0; resolve < 2; ++resolve)
                  for (unsigned rot = 0; rot < 2; ++rot)
                     for (unsigned s_i = 1; s_i < ARRAY_SIZE(allocs); ++s_i)
                        for (unsigned l_i = 0; l_i < ARRAY_SIZE(allocs); ++l_i) {
                           const uint32_t dst_alloc = d_i ? 0x30u : 0u;
                           const uint32_t src_alloc = allocs[s_i];
                           const uint32_t initial_last = allocs[l_i];
                           uint32_t last = initial_last;
                           const bool got = aurora_present_classify_flip_model(
                              flip, dwm, has_dst, dst_alloc, resolve, rot,
                              src_alloc, &last);
                           const bool expect_candidate =
                              !flip && !dwm && !has_dst && dst_alloc == 0u &&
                              !resolve;
                           const bool expect_flip =
                              expect_candidate &&
                              (rot || src_alloc != initial_last);
                           CHECK(got == expect_flip);
                           CHECK(last == (expect_candidate ? src_alloc : initial_last));
                        }

   /* E2E sequence through D3DKMT submission:
    * 1. Explicit-dst Blt (with dst_alloc != 0 and dst_alloc == 0) on frame 1
    *    and multi-swapchain alternating src_alloc never queues an order wait
    *    and never mutates last_alloc.
    * 2. Windowed MSAA Blt-resolve (dst == NULL, blt_resolve_prsrc != NULL)
    *    never queues an order wait and never mutates last_alloc.
    * 3. Intervening Blt / MSAA / Flip / DWM between same-buffer Blt presents
    *    leaves last_alloc intact so the second same-buffer Blt does not stall.
    * 4. Flip-model rotating/alternating buffers DO queue the order wait. */
   start();
   uint32_t last_alloc = 0u;

   /* Explicit-dst Blt on frame 1 and alternating swapchains (dst_alloc != 0). */
   CHECK(!aurora_present_classify_flip_model(false, false, true, 0x50u, false,
                                             false, 0x10u, &last_alloc));
   CHECK(last_alloc == 0u);
   CHECK(!aurora_present_classify_flip_model(false, false, true, 0x51u, false,
                                             true, 0x20u, &last_alloc));
   CHECK(last_alloc == 0u);

   /* Explicit-dst object with dst_alloc == 0 still excluded. */
   CHECK(!aurora_present_classify_flip_model(false, false, true, 0u, false,
                                             false, 0x20u, &last_alloc));
   CHECK(last_alloc == 0u);

   /* Windowed MSAA Blt-resolve (dst == NULL, dst_alloc == 0, resolve == true). */
   CHECK(!aurora_present_classify_flip_model(false, false, false, 0u, true,
                                             false, 0x30u, &last_alloc));
   CHECK(last_alloc == 0u);
   present(NONE, 0);
   submit(1, 0);
   CHECK(g_drawing.count == 2u); /* DRAW + SIGNAL only, no WAIT */

   /* Same-buffer Blt candidate frame 1 records last_alloc = 0x10, then
    * intervening explicit-dst Blt, MSAA resolve, real Flip, and DWM leave
    * last_alloc == 0x10 so frame 2 on 0x10 stays non-flip-model. */
   CHECK(aurora_present_classify_flip_model(false, false, false, 0u, false,
                                            false, 0x10u, &last_alloc));
   CHECK(last_alloc == 0x10u);
   CHECK(!aurora_present_classify_flip_model(false, false, true, 0x60u, false,
                                             false, 0x99u, &last_alloc));
   CHECK(!aurora_present_classify_flip_model(false, false, false, 0u, true,
                                             false, 0x98u, &last_alloc));
   CHECK(!aurora_present_classify_flip_model(true, false, false, 0u, false,
                                             true, 0x97u, &last_alloc));
   CHECK(!aurora_present_classify_flip_model(false, true, false, 0u, false,
                                             true, 0x96u, &last_alloc));
   CHECK(last_alloc == 0x10u);
   CHECK(!aurora_present_classify_flip_model(false, false, false, 0u, false,
                                             false, 0x10u, &last_alloc));
   CHECK(last_alloc == 0x10u);
   present(NONE, 1);
   submit(1, 1);
   CHECK(g_drawing.count == 4u); /* Still no WAIT */

   /* Rotating flip-model buffer queues ordering fence and next submit waits. */
   CHECK(aurora_present_classify_flip_model(false, false, false, 0u, false,
                                            true, 0x10u, &last_alloc));
   present(BEHIND, 2);
   submit(1, 2);
   CHECK(g_drawing.count == 7u && g_drawing.p[6].kind == WAIT);
}

int
main(void)
{
   test_calls();
   test_zero_lock_reacquire();
   test_present_classification();
   test_scheduler();
   finish();
   printf("test-d3dkmt-present-order: ok\n");
   return 0;
}
