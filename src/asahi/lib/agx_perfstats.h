/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * Opt-in steady-state cost counters (kernel allocations and frees, BO cache
 * hits and misses, CPU waits on the GPU, discard renames).
 *
 * Off by default: every hook is one load of agx_perfstats_on and a branch.
 * A frontend turns it on (aurora_d3d11: AURORA_D3D11_PERFSTATS=1) and owns
 * the periodic dump. Counters are process-global, relaxed atomics; each DLL
 * links its own copy of this library, so they never mix two drivers.
 *
 * Attribution uses two thread-local tags:
 *  - site: the API entry point the thread is in (set by the frontend);
 *  - kind: what the driver is allocating for (resource, rename, staging,
 *    batch-internal), set by the driver around the allocation.
 */
#pragma once

#include <stdbool.h>
#include <stdint.h>
#include "util/macros.h"
#include "util/u_atomic.h"

#ifdef __cplusplus
extern "C" {
#endif

enum agx_perf_site {
   AGX_PERF_SITE_OTHER = 0,
   AGX_PERF_SITE_CREATE,   /* CreateResource / OpenResource / views */
   AGX_PERF_SITE_DESTROY,  /* DestroyResource */
   AGX_PERF_SITE_MAP,      /* Map / Unmap */
   AGX_PERF_SITE_UPDATE,   /* UpdateSubresource */
   AGX_PERF_SITE_COPY,     /* Copy / CopyRegion / Resolve */
   AGX_PERF_SITE_DRAW,     /* Draw / Dispatch / Clear */
   AGX_PERF_SITE_FLUSH,    /* Flush DDI */
   AGX_PERF_SITE_PRESENT,  /* Present / Blt */
   AGX_PERF_SITE_COUNT,
};

enum agx_perf_kind {
   AGX_PERF_KIND_NONE = 0, /* unset: classified by BO label */
   AGX_PERF_KIND_RESOURCE, /* resource backing (CreateResource) */
   AGX_PERF_KIND_RENAME,   /* discard rename (agx_shadow) */
   AGX_PERF_KIND_STAGING,  /* transfer staging / upload buffers */
   AGX_PERF_KIND_BATCH,    /* encoder, batch pools, sampler heap, cmdbuf */
   AGX_PERF_KIND_SHADER,   /* shader binaries */
   AGX_PERF_KIND_RUNTIME,  /* pfnAllocateCb surfaces (shared/present) */
   AGX_PERF_KIND_OTHER,
   AGX_PERF_KIND_COUNT,
};

enum agx_perf_miss {
   AGX_PERF_MISS_INELIGIBLE = 0, /* flags/size never cacheable */
   AGX_PERF_MISS_EMPTY,          /* no cached BO in the searched buckets */
   AGX_PERF_MISS_FLAGS,          /* sizes fit, flags differ */
   AGX_PERF_MISS_SMALL,          /* flags match, every entry too small */
   AGX_PERF_MISS_LARGE,          /* flags match, every entry > 2x */
   AGX_PERF_MISS_ALIGN,          /* flags and size match, alignment not */
   AGX_PERF_MISS_COUNT,
};

enum agx_perf_free {
   AGX_PERF_FREE_UNCACHEABLE = 0, /* put refused (shared/no-cache/size) */
   AGX_PERF_FREE_CAPACITY,        /* evicted to make room */
   AGX_PERF_FREE_STALE,           /* aged out of the cache */
   AGX_PERF_FREE_EVICT_ALL,       /* agx_bo_cache_evict_all */
   AGX_PERF_FREE_OTHER,
   AGX_PERF_FREE_COUNT,
};

enum agx_perf_wait {
   AGX_PERF_WAIT_PAGING = 0, /* MakeResident paging fence */
   AGX_PERF_WAIT_VA_MAP,     /* pending UpdateGpuVirtualAddress MAP */
   AGX_PERF_WAIT_VA_UNMAP,   /* synchronous UNMAP on BO free */
   AGX_PERF_WAIT_RING,       /* command staging ring slot reuse */
   AGX_PERF_WAIT_SYNCOBJ,    /* batch / fence sync (syncobj wait) */
   AGX_PERF_WAIT_OTHER,
   AGX_PERF_WAIT_COUNT,
};

enum agx_perf_discard {
   AGX_PERF_DISCARD_MAPS = 0, /* Map(WRITE_DISCARD) calls */
   AGX_PERF_DISCARD_INPLACE,  /* no batch used it: written in place */
   AGX_PERF_DISCARD_RENAMED,  /* storage renamed (agx_shadow) */
   AGX_PERF_DISCARD_SYNCED,   /* could not rename: waited for the GPU */
   AGX_PERF_DISCARD_COUNT,
};

#define AGX_PERF_SIZE_CLASSES 6 /* <=64K <=256K <=1M <=4M <=16M >16M */

struct agx_perfstats {
   /* Kernel allocations that missed the BO cache (D3DKMT: CreateAllocation2
    * + MakeResident + UpdateGpuVirtualAddress MAP), by site and kind. */
   uint64_t kalloc[AGX_PERF_SITE_COUNT][AGX_PERF_KIND_COUNT];
   uint64_t kalloc_bytes[AGX_PERF_SITE_COUNT][AGX_PERF_KIND_COUNT];
   uint64_t kalloc_size[AGX_PERF_KIND_COUNT][AGX_PERF_SIZE_CLASSES];

   /* BO frees that reach the kernel, by site and reason. */
   uint64_t kfree[AGX_PERF_SITE_COUNT][AGX_PERF_FREE_COUNT];
   uint64_t kfree_bytes[AGX_PERF_FREE_COUNT];

   /* BO cache. */
   uint64_t cache_hit[AGX_PERF_KIND_COUNT];
   uint64_t cache_miss[AGX_PERF_KIND_COUNT][AGX_PERF_MISS_COUNT];

   /* CPU waits that did not complete on the first fence probe. */
   uint64_t wait_count[AGX_PERF_SITE_COUNT][AGX_PERF_WAIT_COUNT];
   uint64_t wait_ns[AGX_PERF_SITE_COUNT][AGX_PERF_WAIT_COUNT];
   /* GPU-side waits queued instead of CPU waits (deferred residency). */
   uint64_t gpu_wait[AGX_PERF_WAIT_COUNT];

   uint64_t discard[AGX_PERF_SITE_COUNT][AGX_PERF_DISCARD_COUNT];

   /* Winsys kernel-call counts. */
   uint64_t create_allocation;   /* every CreateAllocation2 */
   uint64_t destroy_allocation;  /* every DestroyAllocation2 */
   uint64_t make_resident;
   uint64_t va_map_ops;
   uint64_t va_unmap_ops;
   uint64_t submits;
   uint64_t readset_rebuilds;
   uint64_t readset_rebuild_ns;
   uint64_t runtime_alloc;       /* frontend pfnAllocateCb */
   uint64_t runtime_dealloc;     /* frontend pfnDeallocateCb */
   uint64_t destroy_sync;        /* DestroyResource waited for batches */
};

extern bool agx_perfstats_on;
extern struct agx_perfstats agx_perfstats;
extern _Thread_local uint8_t agx_perf_tls_site;
extern _Thread_local uint8_t agx_perf_tls_kind;

static inline unsigned
agx_perf_size_class(uint64_t size)
{
   if (size <= (64u << 10))
      return 0;
   if (size <= (256u << 10))
      return 1;
   if (size <= (1u << 20))
      return 2;
   if (size <= (4u << 20))
      return 3;
   if (size <= (16u << 20))
      return 4;
   return 5;
}

#define AGX_PERF_ADD(field, v)                                                \
   do {                                                                       \
      if (unlikely(agx_perfstats_on))                                         \
         p_atomic_add(&agx_perfstats.field, (uint64_t)(v));                   \
   } while (0)

#define AGX_PERF_INC(field) AGX_PERF_ADD(field, 1)

static inline unsigned
agx_perf_site(void)
{
   return agx_perf_tls_site < AGX_PERF_SITE_COUNT ? agx_perf_tls_site : 0;
}

/* Scoped tags. The previous value comes back when the scope ends, so nested
 * entry points (a Copy that creates a staging resource) attribute to the
 * innermost tag. NONE (0xff) means perfstats was off at entry. */
static inline uint8_t
agx_perf_site_enter(uint8_t site)
{
   if (likely(!agx_perfstats_on))
      return 0xff;
   uint8_t old = agx_perf_tls_site;
   agx_perf_tls_site = site;
   return old;
}

static inline void
agx_perf_site_leave(uint8_t *old)
{
   if (*old != 0xff)
      agx_perf_tls_site = *old;
}

/* The kind tag only takes effect when the thread has none yet: a staging
 * resource created for a transfer stays "staging", not "resource". */
static inline uint8_t
agx_perf_kind_enter(uint8_t kind)
{
   if (likely(!agx_perfstats_on))
      return 0xff;
   uint8_t old = agx_perf_tls_kind;
   if (old == AGX_PERF_KIND_NONE)
      agx_perf_tls_kind = kind;
   return old;
}

static inline void
agx_perf_kind_leave(uint8_t *old)
{
   if (*old != 0xff)
      agx_perf_tls_kind = *old;
}

#define AGX_PERF_CONCAT2(a, b) a##b
#define AGX_PERF_CONCAT(a, b)  AGX_PERF_CONCAT2(a, b)

#define AGX_PERF_SITE_SCOPE(site)                                             \
   uint8_t AGX_PERF_CONCAT(agx_perf_site_saved_, __LINE__)                    \
      __attribute__((cleanup(agx_perf_site_leave), unused)) =                 \
         agx_perf_site_enter(site)

#define AGX_PERF_KIND_SCOPE(kind)                                             \
   uint8_t AGX_PERF_CONCAT(agx_perf_kind_saved_, __LINE__)                    \
      __attribute__((cleanup(agx_perf_kind_leave), unused)) =                 \
         agx_perf_kind_enter(kind)

/* Kind for an allocation: the thread's tag, else a guess from the BO label
 * (only evaluated while perfstats is on). */
unsigned agx_perf_kind_for_label(const char *label);

/* Record a CPU wait that went past the fast probe. */
void agx_perf_record_wait(unsigned what, int64_t ns);

#ifdef __cplusplus
}
#endif
