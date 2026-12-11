/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Steady-state counters for DWM's D3D11 path and the two D3DKMT tunings
 * that remove per-frame kernel work (see agx_perfstats.h for the counters).
 *
 * Switches (environment first, then a REG_DWORD on the active adapter's
 * Display class key, then the default):
 *
 *   AURORA_D3D11_PERFSTATS / AuroraD3D11PerfStats              default 0
 *      1: append one line every ~2 s to
 *         C:\AuroraSilicon\d3d11-perfstats-<pid>.txt
 *   AURORA_D3D11_BO_CACHE_FLOOR_MB / AuroraD3D11BoCacheFloorMB default 64
 *      cached BOs never age out while a device's BO cache holds at most
 *      this many MiB (0 restores the plain 15 s ageing).
 *   AURORA_D3D11_ASYNC_RESIDENCY / AuroraD3D11AsyncResidency   default 1
 *      0: CPU-wait every MakeResident paging fence and pending VA map, as
 *         before. AGX_D3DKMT_SYNC_RESIDENCY=1 forces the same in the winsys.
 *
 * Off costs one predictable branch per flush and per tagged DDI.
 */

#include "aurora_d3d11.h"
#include "util/os_time.h"

#include <stdarg.h>
#include <stdio.h>
#include <string.h>

#define AURORA_PERF_PERIOD_NS (2000ll * 1000ll * 1000ll)
#define AURORA_PERF_DEFAULT_FLOOR_MB 64u

uint64_t aurora_perf_presents;

static INIT_ONCE perf_once = INIT_ONCE_STATIC_INIT;
static SRWLOCK perf_lock = SRWLOCK_INIT;
static struct agx_perfstats perf_prev;
static uint64_t perf_prev_presents;
static uint64_t perf_flushes;
static uint64_t perf_prev_flushes;
static int64_t perf_start_ns;
static int64_t perf_last_ns;
static HANDLE perf_file = INVALID_HANDLE_VALUE;
static bool perf_file_failed;
static unsigned perf_floor_mb = AURORA_PERF_DEFAULT_FLOOR_MB;
static bool perf_async = true;

static const char *const site_names[AGX_PERF_SITE_COUNT] = {
   "other", "create", "destroy", "map", "update",
   "copy", "draw", "flush", "present",
};
static const char *const kind_names[AGX_PERF_KIND_COUNT] = {
   "none", "resource", "rename", "staging",
   "batch", "shader", "runtime", "other",
};
static const char *const miss_names[AGX_PERF_MISS_COUNT] = {
   "inelig", "empty", "flags", "small", "large", "align",
};
static const char *const free_names[AGX_PERF_FREE_COUNT] = {
   "uncache", "capacity", "stale", "evictall", "other",
};
static const char *const wait_names[AGX_PERF_WAIT_COUNT] = {
   "paging", "va_map", "va_unmap", "ring", "syncobj", "other",
};
static const char *const disc_names[AGX_PERF_DISCARD_COUNT] = {
   "maps", "inplace", "renamed", "fallback",
};

/* -1 when unset or not a number. */
static long long
env_number(const WCHAR *name)
{
   WCHAR buf[24] = {0};
   DWORD n = GetEnvironmentVariableW(name, buf, ARRAY_SIZE(buf));
   if (n == 0 || n >= ARRAY_SIZE(buf))
      return -1;
   long long v = 0;
   for (DWORD i = 0; i < n; ++i) {
      if (buf[i] < L'0' || buf[i] > L'9')
         return -1;
      v = v * 10 + (buf[i] - L'0');
      if (v > 0x7fffffffll)
         return -1;
   }
   return v;
}

static DWORD
setting(const WCHAR *env, const WCHAR *reg, DWORD dflt)
{
   long long v = env_number(env);
   if (v >= 0)
      return (DWORD)v;
   return aurora_gate_reg_dword(reg, dflt);
}

/* DWM's composition thread runs about 1-2 ms of CPU work per 120 Hz frame
 * (DWM's own CPU clip geometry for rounded corners, D2D, our DDIs). On the
 * M3 Max the scheduler often places it on the 2.6 GHz efficiency cores:
 * Boot 20 measured Settings drag at 94-97 Hz unpinned, 105-107 Hz with DWM
 * on the performance cores, and 82-83 Hz on efficiency cores only. The
 * "prefer performant" heterogeneous scheduling policy did not change it.
 * So, inside dwm.exe only, keep the process on the highest efficiency class
 * (like a per-app driver profile). Boot 20b showed the soft form
 * (SetProcessDefaultCpuSets) does not change placement (93 Hz), so mode 1 sets
 * a hard process affinity mask over those processors; mode 2 keeps the soft
 * CPU-set form for comparison.
 * Switch: AURORA_D3D11_DWM_PERF_CORES / AuroraD3D11DwmPerfCores:
 * 0 = off, 1 = affinity mask (default), 2 = default CPU sets. */
typedef BOOL (WINAPI *PFN_GetSystemCpuSetInformation)(PSYSTEM_CPU_SET_INFORMATION, ULONG, PULONG, HANDLE, ULONG);
typedef BOOL (WINAPI *PFN_SetProcessDefaultCpuSets)(HANDLE, const ULONG *, ULONG);

static void
apply_dwm_perf_cores(void)
{
   WCHAR path[MAX_PATH];
   DWORD n = GetModuleFileNameW(NULL, path, ARRAY_SIZE(path));
   if (n == 0 || n >= ARRAY_SIZE(path))
      return;
   const WCHAR *base = path;
   for (DWORD i = 0; i < n; ++i)
      if (path[i] == L'\\' || path[i] == L'/')
         base = &path[i + 1];
   if (_wcsicmp(base, L"dwm.exe") != 0)
      return;
   const DWORD mode = setting(L"AURORA_D3D11_DWM_PERF_CORES", L"AuroraD3D11DwmPerfCores", 1u);
   if (mode == 0u) {
      aurora_log("dwm perf cores: off by switch");
      return;
   }

   HMODULE k32 = GetModuleHandleW(L"kernel32.dll");
   PFN_GetSystemCpuSetInformation get_info = k32 ?
      (PFN_GetSystemCpuSetInformation)(void *)GetProcAddress(k32, "GetSystemCpuSetInformation") : NULL;
   PFN_SetProcessDefaultCpuSets set_default = k32 ?
      (PFN_SetProcessDefaultCpuSets)(void *)GetProcAddress(k32, "SetProcessDefaultCpuSets") : NULL;
   if (!get_info || !set_default)
      return;

   ULONG len = 0;
   get_info(NULL, 0, &len, GetCurrentProcess(), 0);
   if (len == 0 || len > 64 * 1024)
      return;
   uint8_t *buf = malloc(len);
   if (!buf)
      return;
   if (!get_info((PSYSTEM_CPU_SET_INFORMATION)buf, len, &len, GetCurrentProcess(), 0)) {
      free(buf);
      return;
   }

   ULONG ids[256];
   unsigned total = 0, count = 0;
   BYTE best = 0;
   DWORD_PTR mask = 0;
   for (int pass = 0; pass < 2; ++pass) {
      for (ULONG off = 0; off + sizeof(DWORD) * 2 <= len;) {
         const SYSTEM_CPU_SET_INFORMATION *e = (const SYSTEM_CPU_SET_INFORMATION *)(buf + off);
         if (e->Size == 0)
            break;
         if (e->Type == CpuSetInformation) {
            if (pass == 0) {
               total++;
               if (e->CpuSet.EfficiencyClass > best)
                  best = e->CpuSet.EfficiencyClass;
            } else if (e->CpuSet.EfficiencyClass == best && count < ARRAY_SIZE(ids)) {
               ids[count++] = e->CpuSet.Id;
               if (e->CpuSet.Group == 0 && e->CpuSet.LogicalProcessorIndex < sizeof(DWORD_PTR) * 8)
                  mask |= (DWORD_PTR)1 << e->CpuSet.LogicalProcessorIndex;
            }
         }
         off += e->Size;
      }
   }
   free(buf);

   /* Homogeneous machine, or nothing to prefer: leave the scheduler alone. */
   if (count == 0 || count >= total) {
      aurora_log("dwm perf cores: homogeneous (%u sets), unchanged", total);
      return;
   }
   if (mode == 2u) {
      BOOL ok = set_default(GetCurrentProcess(), ids, count);
      aurora_log("dwm perf cores: cpu sets %s, %u of %u (efficiency class %u)",
                 ok ? "applied" : "refused", count, total, (unsigned)best);
      return;
   }
   if (mask == 0)
      return;
   BOOL ok = SetProcessAffinityMask(GetCurrentProcess(), mask);
   aurora_log("dwm perf cores: affinity 0x%llx %s, %u of %u (efficiency class %u)",
              (unsigned long long)mask, ok ? "applied" : "refused", count, total,
              (unsigned)best);
}

static BOOL CALLBACK
perf_init_once(PINIT_ONCE once, PVOID param, PVOID *ctx)
{
   (void)once; (void)param; (void)ctx;

   apply_dwm_perf_cores();

   perf_floor_mb = setting(L"AURORA_D3D11_BO_CACHE_FLOOR_MB",
                           L"AuroraD3D11BoCacheFloorMB",
                           AURORA_PERF_DEFAULT_FLOOR_MB);
   if (perf_floor_mb > 4096u)
      perf_floor_mb = 4096u;
   perf_async = setting(L"AURORA_D3D11_ASYNC_RESIDENCY",
                        L"AuroraD3D11AsyncResidency", 1u) != 0u;

   if (setting(L"AURORA_D3D11_PERFSTATS", L"AuroraD3D11PerfStats", 0u) == 0u)
      return TRUE;

   perf_start_ns = os_time_get_nano();
   perf_last_ns = perf_start_ns;
   memset(&perf_prev, 0, sizeof(perf_prev));
   /* Publish last: every counter site tests this flag first. */
   __atomic_store_n(&agx_perfstats_on, true, __ATOMIC_RELEASE);
   aurora_log("perfstats: on (floor %u MiB, async residency %d)",
              perf_floor_mb, (int)perf_async);
   return TRUE;
}

void
aurora_perfstats_init(void)
{
   InitOnceExecuteOnce(&perf_once, perf_init_once, NULL, NULL);
}

void
aurora_perfstats_tune_screen(struct pipe_screen *screen)
{
   aurora_perfstats_init();
   if (!screen)
      return;
   agx_screen_tune_d3dkmt(screen, (uint64_t)perf_floor_mb << 20, perf_async);
}

/* ---------------------------------------------------------------------- */

struct perf_line {
   char buf[8192];
   size_t len;
};

static void
put(struct perf_line *l, const char *fmt, ...)
{
   if (l->len >= sizeof(l->buf) - 1)
      return;
   va_list ap;
   va_start(ap, fmt);
   int n = vsnprintf(l->buf + l->len, sizeof(l->buf) - l->len, fmt, ap);
   va_end(ap);
   if (n > 0)
      l->len = MIN2(l->len + (size_t)n, sizeof(l->buf) - 1);
}

static void
perf_snapshot(struct agx_perfstats *out)
{
   const uint64_t *src = (const uint64_t *)&agx_perfstats;
   uint64_t *dst = (uint64_t *)out;
   for (size_t i = 0; i < sizeof(*out) / sizeof(uint64_t); ++i)
      dst[i] = __atomic_load_n(&src[i], __ATOMIC_RELAXED);
}

static bool
perf_open_file(void)
{
   if (perf_file != INVALID_HANDLE_VALUE)
      return true;
   if (perf_file_failed)
      return false;

   CreateDirectoryW(L"C:\\AuroraSilicon", NULL);
   WCHAR path[MAX_PATH];
   _snwprintf(path, ARRAY_SIZE(path),
              L"C:\\AuroraSilicon\\d3d11-perfstats-%lu.txt",
              (unsigned long)GetCurrentProcessId());
   path[ARRAY_SIZE(path) - 1] = L'\0';
   perf_file = CreateFileW(path, FILE_APPEND_DATA,
                           FILE_SHARE_READ | FILE_SHARE_WRITE |
                              FILE_SHARE_DELETE,
                           NULL, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
   if (perf_file == INVALID_HANDLE_VALUE) {
      perf_file_failed = true;
      aurora_log_err("perfstats: cannot open %ls (error %lu)", path,
                     (unsigned long)GetLastError());
      return false;
   }

   WCHAR exe[MAX_PATH] = {0};
   GetModuleFileNameW(NULL, exe, ARRAY_SIZE(exe));
   struct perf_line l = {0};
   put(&l, "# aurora-d3d11 perfstats v1 pid=%lu exe=%ls period_ms=%lld "
           "floor_mib=%u async_residency=%d\n",
       (unsigned long)GetCurrentProcessId(), exe,
       AURORA_PERF_PERIOD_NS / 1000000ll, perf_floor_mb, (int)perf_async);
   DWORD wr = 0;
   WriteFile(perf_file, l.buf, (DWORD)l.len, &wr, NULL);
   return true;
}

static void
perf_format(struct perf_line *l, const struct agx_perfstats *d,
            double t_s, double dt_s, uint64_t presents, uint64_t flushes)
{
   put(l, "T=%.1f dt=%.2f presents=%llu flushes=%llu", t_s, dt_s,
       (unsigned long long)presents, (unsigned long long)flushes);

   put(l, " | alloc");
   for (unsigned s = 0; s < AGX_PERF_SITE_COUNT; ++s)
      for (unsigned k = 0; k < AGX_PERF_KIND_COUNT; ++k)
         if (d->kalloc[s][k])
            put(l, " %s/%s=%llu:%lluK", site_names[s], kind_names[k],
                (unsigned long long)d->kalloc[s][k],
                (unsigned long long)(d->kalloc_bytes[s][k] >> 10));

   put(l, " | asize");
   for (unsigned k = 0; k < AGX_PERF_KIND_COUNT; ++k) {
      uint64_t any = 0;
      for (unsigned c = 0; c < AGX_PERF_SIZE_CLASSES; ++c)
         any |= d->kalloc_size[k][c];
      if (!any)
         continue;
      put(l, " %s=", kind_names[k]);
      for (unsigned c = 0; c < AGX_PERF_SIZE_CLASSES; ++c)
         put(l, c ? ",%llu" : "%llu", (unsigned long long)d->kalloc_size[k][c]);
   }

   put(l, " | free");
   for (unsigned s = 0; s < AGX_PERF_SITE_COUNT; ++s)
      for (unsigned r = 0; r < AGX_PERF_FREE_COUNT; ++r)
         if (d->kfree[s][r])
            put(l, " %s/%s=%llu", site_names[s], free_names[r],
                (unsigned long long)d->kfree[s][r]);
   for (unsigned r = 0; r < AGX_PERF_FREE_COUNT; ++r)
      if (d->kfree_bytes[r])
         put(l, " %sK=%llu", free_names[r],
             (unsigned long long)(d->kfree_bytes[r] >> 10));

   put(l, " | hit");
   for (unsigned k = 0; k < AGX_PERF_KIND_COUNT; ++k)
      if (d->cache_hit[k])
         put(l, " %s=%llu", kind_names[k], (unsigned long long)d->cache_hit[k]);

   put(l, " | miss");
   for (unsigned k = 0; k < AGX_PERF_KIND_COUNT; ++k)
      for (unsigned m = 0; m < AGX_PERF_MISS_COUNT; ++m)
         if (d->cache_miss[k][m])
            put(l, " %s/%s=%llu", kind_names[k], miss_names[m],
                (unsigned long long)d->cache_miss[k][m]);

   put(l, " | wait");
   for (unsigned s = 0; s < AGX_PERF_SITE_COUNT; ++s)
      for (unsigned w = 0; w < AGX_PERF_WAIT_COUNT; ++w)
         if (d->wait_count[s][w])
            put(l, " %s/%s=%llu:%lluus", site_names[s], wait_names[w],
                (unsigned long long)d->wait_count[s][w],
                (unsigned long long)(d->wait_ns[s][w] / 1000u));

   put(l, " | gpuwait");
   for (unsigned w = 0; w < AGX_PERF_WAIT_COUNT; ++w)
      if (d->gpu_wait[w])
         put(l, " %s=%llu", wait_names[w], (unsigned long long)d->gpu_wait[w]);

   put(l, " | disc");
   for (unsigned s = 0; s < AGX_PERF_SITE_COUNT; ++s) {
      uint64_t any = 0;
      for (unsigned x = 0; x < AGX_PERF_DISCARD_COUNT; ++x)
         any |= d->discard[s][x];
      if (!any)
         continue;
      put(l, " %s:", site_names[s]);
      for (unsigned x = 0; x < AGX_PERF_DISCARD_COUNT; ++x)
         put(l, "%s%s=%llu", x ? "," : "", disc_names[x],
             (unsigned long long)d->discard[s][x]);
   }

   put(l, " | k ca=%llu da=%llu mr=%llu vamap=%llu vaunmap=%llu submits=%llu"
          " rs=%llu:%lluus rtalloc=%llu rtfree=%llu dsync=%llu\n",
       (unsigned long long)d->create_allocation,
       (unsigned long long)d->destroy_allocation,
       (unsigned long long)d->make_resident,
       (unsigned long long)d->va_map_ops,
       (unsigned long long)d->va_unmap_ops,
       (unsigned long long)d->submits,
       (unsigned long long)d->readset_rebuilds,
       (unsigned long long)(d->readset_rebuild_ns / 1000u),
       (unsigned long long)d->runtime_alloc,
       (unsigned long long)d->runtime_dealloc,
       (unsigned long long)d->destroy_sync);
}

void
aurora_perfstats_tick_slow(void)
{
   p_atomic_inc(&perf_flushes);

   int64_t now = os_time_get_nano();
   if (now - __atomic_load_n(&perf_last_ns, __ATOMIC_RELAXED) <
       AURORA_PERF_PERIOD_NS)
      return;
   /* Never block a render thread on another device's dump. */
   if (!TryAcquireSRWLockExclusive(&perf_lock))
      return;
   if (now - perf_last_ns < AURORA_PERF_PERIOD_NS) {
      ReleaseSRWLockExclusive(&perf_lock);
      return;
   }

   struct agx_perfstats cur, delta;
   perf_snapshot(&cur);
   const uint64_t *c = (const uint64_t *)&cur;
   const uint64_t *p = (const uint64_t *)&perf_prev;
   uint64_t *o = (uint64_t *)&delta;
   for (size_t i = 0; i < sizeof(cur) / sizeof(uint64_t); ++i)
      o[i] = c[i] - p[i];

   uint64_t presents = p_atomic_read(&aurora_perf_presents);
   uint64_t flushes = p_atomic_read(&perf_flushes);

   static struct perf_line line; /* under perf_lock */
   line.len = 0;
   perf_format(&line, &delta, (double)(now - perf_start_ns) / 1e9,
               (double)(now - perf_last_ns) / 1e9,
               presents - perf_prev_presents, flushes - perf_prev_flushes);

   perf_prev = cur;
   perf_prev_presents = presents;
   perf_prev_flushes = flushes;
   __atomic_store_n(&perf_last_ns, now, __ATOMIC_RELAXED);

   if (perf_open_file()) {
      DWORD wr = 0;
      WriteFile(perf_file, line.buf, (DWORD)line.len, &wr, NULL);
   }
   ReleaseSRWLockExclusive(&perf_lock);
}
