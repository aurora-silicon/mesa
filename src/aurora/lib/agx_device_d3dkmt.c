#include "agx_d3dkmt_bridge.h"
#include "agx_bridge_vma.h"
/*
 * Copyright 2026 the Asahi Linux contributors
 * SPDX-License-Identifier: MIT
 */

/*
 * agx_device_ops_t over D3DKMT. See agx_device_d3dkmt.h for why, and
 * agx_d3dkmt.h's CONTRACT ASSUMPTIONS block for every kernel-side guess this
 * file makes, tagged with the contract question it answers.
 *
 * Each op below is annotated with the AGX ioctl it replaces and with the one
 * thing that changes semantically, because in three places the change is real
 * rather than cosmetic:
 *
 *   VM_BIND    DRM binds synchronously; WDDM page-table updates complete on a
 *              paging fence. This file restores synchrony by waiting.
 *   SUBMIT     DRM submits waits, work and signals as one atomic ioctl; WDDM
 *              has no sync list on SubmitCommand and expresses the same thing
 *              as three ordered calls on one context.
 *   GEM handle DRM GEM handles are dense small integers; D3DKMT handles are
 *              not, and agx_device.c iterates the handle space.
 *
 * Runtime-verified on Windows ARM64 against AppleAgxWddm.sys (M1-M6); the
 * pure state-machine core in agx_d3dkmt_core.c is additionally covered by the
 * native host tests in agx_d3dkmt_core_tests.c.
 */

#include "agx_device_d3dkmt.h"
#include "agx_d3dkmt_priv.h"

#include <errno.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <winternl.h>
#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#endif

#include "util/macros.h"
#include "util/u_math.h"
#include "util/u_atomic.h"
#include "util/os_time.h"
#include "agx_bo.h"
#include "agx_perfstats.h"
#include "agx_va_runtime_hole.h"
#include "layout.h"

/* GPU virtual-address reservations are owned by dxgkrnl's process/adapter
 * address space, not by an individual D3DKMT device.  Vulkan keeps a
 * physical-device winsys alive while creating one or more logical-device
 * winsyses, so blindly reserving the fixed Honeykrisp layout for every
 * winsys collides with the first reservation.  Keep an exact process-local
 * lease keyed by adapter LUID and release it only after the last winsys.
 *
 * A partially failed last release is retained with a per-range mask.  The
 * next acquire repairs only the missing ranges before publishing a new
 * reference, so a FreeGpuVirtualAddress failure cannot turn into an ABA hole.
 */
struct agx_d3dkmt_va_lease {
   uint32_t in_use;
   struct agx_kmt_luid luid;
   struct agx_d3dkmt_va_range ranges[AGX_D3DKMT_MAX_VA_LEASE_RANGES];
   uint32_t range_count;
   uint32_t reserved_mask;
   uint32_t references;
};

#define AGX_D3DKMT_PROC_VA_MAX 8u
#define AGX_D3DKMT_PROC_BOOT_MAX 16u
#define AGX_D3DKMT_PROC_SHARED_MAGIC 0x41475856u /* 'AGXV' */
#define AGX_D3DKMT_PROC_SHARED_VERSION 1u

struct agx_d3dkmt_proc_boot_entry {
   uint32_t in_use;
   uint32_t bind_flags;
   uint64_t vm_key;
   uint64_t addr;
   uint64_t size;
   uint32_t refs;
};

/* Process-shared flat POD table mapped via Local\AuroraAgxProcVa_<PID> so
 * independent Mesa DLLs in the same process (e.g. vulkan_asahi.dll and
 * AuroraD3D11.dll under Win32 WSI DXGI) share one WDDM VA reservation lease
 * without cross-DLL function pointers. Keep the v1 layout unchanged for ABI
 * compatibility across mixed UMD builds. */
struct agx_d3dkmt_proc_shared {
   uint32_t magic;
   uint32_t version;
   struct agx_d3dkmt_va_lease leases[AGX_D3DKMT_PROC_VA_MAX];
   struct agx_d3dkmt_proc_boot_entry boot[AGX_D3DKMT_PROC_BOOT_MAX];
};

/* Dedicated v2 process-shared section (Local\AuroraAgxProcBoot2_<PID>, guarded
 * by Local\AuroraAgxProcLock_<PID>) for cross-DLL fixed bootstrap mappings
 * (zero page, scratch page, render context store, USC stage helpers at
 * shader_base).
 *
 * Single-DLL processes bind their own BO with zero extra KMD VM slots. The
 * moment a second independent DLL in the same process claims an already-bound
 * fixed VA (e.g. Taskmgr.exe loading both AuroraD3D11 and AuroraD3D12), the
 * entry is lazily promoted to one process-scoped raw-D3DKMT holder whose
 * kernel handles live in dxgkrnl.sys independent of every UMD DLL and D3D
 * runtime device. Closing or unloading either DLL in any order leaves the
 * live TTBR0 PTE intact until the final process-wide claimant releases. */
#define AGX_D3DKMT_PROC_BOOT_MAGIC 0x41475842u /* 'AGXB' */
#define AGX_D3DKMT_PROC_BOOT_VERSION 2u
#define AGX_D3DKMT_PROC_BOOT_HOLDERS 8u
#define AGX_D3DKMT_PROC_BOOT_ENTRIES 32u

struct agx_d3dkmt_proc_boot_holder {
   uint32_t in_use;
   struct agx_kmt_luid luid;
   uint64_t vm_key;
   agx_kmt_handle adapter;
   agx_kmt_handle device;
   agx_kmt_handle paging_queue;
   agx_kmt_handle paging_fence;
   uint64_t paging_fence_cpu_va;
   agx_kmt_handle va_context;
   agx_kmt_handle va_fence;
   uint64_t va_fence_cpu_va;
   uint64_t va_fence_next;
   uint32_t m5_guard_required;
   uint32_t needs_residency;
   uint32_t node_ordinal;
   uint32_t live_entries;
   uint64_t usc_base;
   uint64_t usc_size;
   struct agxw_va_layout layout;
};

struct agx_d3dkmt_proc_boot_entry2 {
   uint32_t in_use;
   uint32_t bind_flags;
   uint64_t vm_key;
   uint64_t addr;
   uint64_t size;
   uint64_t alloc_size;
   uint32_t refs;
   uint32_t holder_idx;
   agx_kmt_handle holder_alloc;
   uint32_t reserved;
   uint64_t owner_cookie;
};

struct agx_d3dkmt_proc_boot_shared {
   uint32_t magic;
   uint32_t version;
   struct agx_d3dkmt_proc_boot_holder holders[AGX_D3DKMT_PROC_BOOT_HOLDERS];
   struct agx_d3dkmt_proc_boot_entry2 entries[AGX_D3DKMT_PROC_BOOT_ENTRIES];
};

struct agx_d3dkmt_device_lease {
   struct agx_kmt_luid luid;
   agx_kmt_handle device;
   uint32_t references;
   struct agx_d3dkmt_device_lease *next;
};

static SRWLOCK agx_d3dkmt_proc_init_lock = SRWLOCK_INIT;
static HANDLE agx_d3dkmt_proc_mutex;
static HANDLE agx_d3dkmt_proc_mapping;
static struct agx_d3dkmt_proc_shared *agx_d3dkmt_proc_table;
static struct agx_d3dkmt_proc_shared agx_d3dkmt_proc_fallback;
static HANDLE agx_d3dkmt_proc_boot_mapping;
static struct agx_d3dkmt_proc_boot_shared *agx_d3dkmt_proc_boot_table;
static struct agx_d3dkmt_proc_boot_shared agx_d3dkmt_proc_boot_fallback;
static SRWLOCK agx_d3dkmt_proc_fallback_lock = SRWLOCK_INIT;
static SRWLOCK agx_d3dkmt_device_lease_lock = SRWLOCK_INIT;
static struct agx_d3dkmt_device_lease *agx_d3dkmt_device_leases;

/* -------------------------------------------------------------------------
 * Per-winsys private extension + process-local deferred VA-unmap / BO-destroy
 * reclaim structures (Wave G3.2b).
 *
 * Lock hierarchy (strict one-way DAG):
 *   bo_cache.lock -> bo_map_lock -> vma_lock/arena->lock
 *     -> { ext->va_op_lock, ext->deferred_destroy_lock } (disjoint)
 *     -> g_pending_unmap_lock -> ext->va_life_lock (shared) -> ws->lock
 *     -> { ws->explicit_dirty_lock, ws->sync_avail_lock } (pure leaf)
 *     -> bridge g_device_gate -> g_ctx_slot_lock[i] -> g_ctx_lock (pure leaf)
 *
 * d3dkmt_wait_overlapping_unmaps() and d3dkmt_wait_foreign_pending_unmaps()
 * hold ext->va_life_lock (shared) across d3dkmt_wait_fence_for() ->
 * agx_d3dkmt_wait_bridge_fences() -> ws->lock, so ws->lock must never acquire
 * ext->va_life_lock.
 * ext->va_op_lock serializes ws->va_context and ws->va_fence_next across
 * kernel D3DKMTUpdateGpuVirtualAddress syscalls without holding ws->lock.
 * Neither ext->deferred_destroy_lock nor g_pending_unmap_lock is ever held
 * across a kernel syscall or blocking fence wait.
 * ------------------------------------------------------------------------- */
#define AGX_D3DKMT_DEFERRED_DESTROY_CAP 128u
#define AGX_D3DKMT_PENDING_UNMAP_CAP 256u

struct agx_d3dkmt_deferred_destroy {
   struct agx_d3dkmt_allocation_record record;
   uint64_t va_fence;
};

struct agx_d3dkmt_winsys_ext {
   struct agx_d3dkmt_winsys base;
   simple_mtx_t va_op_lock;
   SRWLOCK va_life_lock;
   bool va_closing;
   uint64_t last_unmap_fence;
   simple_mtx_t deferred_destroy_lock;
   struct agx_d3dkmt_deferred_destroy
      deferred_destroys[AGX_D3DKMT_DEFERRED_DESTROY_CAP];
   uint32_t deferred_head;
   uint32_t deferred_count;
   uint32_t deferred_count_atomic;
   uint64_t deferred_bytes;
};

static_assert(offsetof(struct agx_d3dkmt_winsys_ext, base) == 0,
              "agx_d3dkmt_winsys_ext must embed agx_d3dkmt_winsys at offset 0");

static inline struct agx_d3dkmt_winsys_ext *
d3dkmt_ws_ext(struct agx_d3dkmt_winsys *ws)
{
   return (struct agx_d3dkmt_winsys_ext *)ws;
}

static inline uint64_t
d3dkmt_ws_vm_key(const struct agx_d3dkmt_winsys *ws)
{
   return (uint64_t)(uint32_t)ws->luid.LowPart |
          ((uint64_t)(uint32_t)ws->luid.HighPart << 32);
}

struct agx_d3dkmt_pending_unmap {
   struct agx_d3dkmt_winsys_ext *owner;
   uint64_t vm_key;
   uint64_t start;
   uint64_t end;
   uint64_t va_fence;
};

static SRWLOCK g_pending_unmap_lock = SRWLOCK_INIT;
static struct agx_d3dkmt_pending_unmap
   g_pending_unmaps[AGX_D3DKMT_PENDING_UNMAP_CAP];
static uint32_t g_pending_unmap_count;
static uint32_t g_pending_unmap_count_atomic;

static struct agx_d3dkmt_proc_shared *
d3dkmt_proc_lock(bool *used_mutex)
{
   if (agx_d3dkmt_proc_table == NULL) {
      AcquireSRWLockExclusive(&agx_d3dkmt_proc_init_lock);
      if (agx_d3dkmt_proc_table == NULL) {
         DWORD pid = GetCurrentProcessId();
         wchar_t mname[96], sname[96], bname[96];
         _snwprintf(mname, ARRAY_SIZE(mname), L"Local\\AuroraAgxProcLock_%lu",
                    (unsigned long)pid);
         _snwprintf(sname, ARRAY_SIZE(sname), L"Local\\AuroraAgxProcVa_%lu",
                    (unsigned long)pid);
         _snwprintf(bname, ARRAY_SIZE(bname), L"Local\\AuroraAgxProcBoot2_%lu",
                    (unsigned long)pid);
         mname[ARRAY_SIZE(mname) - 1] = L'\0';
         sname[ARRAY_SIZE(sname) - 1] = L'\0';
         bname[ARRAY_SIZE(bname) - 1] = L'\0';
         HANDLE mtx = CreateMutexW(NULL, FALSE, mname);
         HANDLE map = mtx ? CreateFileMappingW(
            INVALID_HANDLE_VALUE, NULL, PAGE_READWRITE, 0,
            (DWORD)sizeof(struct agx_d3dkmt_proc_shared), sname) : NULL;
         void *view = map ? MapViewOfFile(map, FILE_MAP_ALL_ACCESS, 0, 0,
                                          sizeof(struct agx_d3dkmt_proc_shared))
                          : NULL;
         if (mtx && map && view) {
            HANDLE bmap = CreateFileMappingW(
               INVALID_HANDLE_VALUE, NULL, PAGE_READWRITE, 0,
               (DWORD)sizeof(struct agx_d3dkmt_proc_boot_shared), bname);
            void *bview = bmap ? MapViewOfFile(
               bmap, FILE_MAP_ALL_ACCESS, 0, 0,
               sizeof(struct agx_d3dkmt_proc_boot_shared)) : NULL;
            WaitForSingleObject(mtx, INFINITE);
            struct agx_d3dkmt_proc_shared *s =
               (struct agx_d3dkmt_proc_shared *)view;
            if (s->magic != AGX_D3DKMT_PROC_SHARED_MAGIC ||
                s->version != AGX_D3DKMT_PROC_SHARED_VERSION) {
               memset(s, 0, sizeof(*s));
               s->magic = AGX_D3DKMT_PROC_SHARED_MAGIC;
               s->version = AGX_D3DKMT_PROC_SHARED_VERSION;
            }
            if (bmap && bview) {
               struct agx_d3dkmt_proc_boot_shared *b =
                  (struct agx_d3dkmt_proc_boot_shared *)bview;
               if (b->magic != AGX_D3DKMT_PROC_BOOT_MAGIC ||
                   b->version != AGX_D3DKMT_PROC_BOOT_VERSION) {
                  memset(b, 0, sizeof(*b));
                  b->magic = AGX_D3DKMT_PROC_BOOT_MAGIC;
                  b->version = AGX_D3DKMT_PROC_BOOT_VERSION;
               }
               agx_d3dkmt_proc_boot_mapping = bmap;
               agx_d3dkmt_proc_boot_table = b;
            } else {
               if (bview) UnmapViewOfFile(bview);
               if (bmap) CloseHandle(bmap);
               agx_d3dkmt_proc_boot_table = &agx_d3dkmt_proc_boot_fallback;
            }
            ReleaseMutex(mtx);
            agx_d3dkmt_proc_mutex = mtx;
            agx_d3dkmt_proc_mapping = map;
            agx_d3dkmt_proc_table = s;
         } else {
            if (view) UnmapViewOfFile(view);
            if (map) CloseHandle(map);
            if (mtx) CloseHandle(mtx);
            agx_d3dkmt_proc_boot_table = &agx_d3dkmt_proc_boot_fallback;
            agx_d3dkmt_proc_table = &agx_d3dkmt_proc_fallback;
         }
      }
      ReleaseSRWLockExclusive(&agx_d3dkmt_proc_init_lock);
   }
   if (agx_d3dkmt_proc_mutex != NULL) {
      WaitForSingleObject(agx_d3dkmt_proc_mutex, INFINITE);
      *used_mutex = true;
   } else {
      AcquireSRWLockExclusive(&agx_d3dkmt_proc_fallback_lock);
      *used_mutex = false;
   }
   return agx_d3dkmt_proc_table;
}

static void
d3dkmt_proc_unlock(bool used_mutex)
{
   if (used_mutex)
      ReleaseMutex(agx_d3dkmt_proc_mutex);
   else
      ReleaseSRWLockExclusive(&agx_d3dkmt_proc_fallback_lock);
}

/* The mirrored constants in agx_d3dkmt_core.h must equal the real ones. This
 * is the tripwire that keeps the Mesa-free core honest. */
static_assert(AGX_D3DKMT_BIND_UNBIND == DRM_ASAHI_BIND_UNBIND, "BIND_UNBIND");
static_assert(AGX_D3DKMT_BIND_READ == DRM_ASAHI_BIND_READ, "BIND_READ");
static_assert(AGX_D3DKMT_BIND_WRITE == DRM_ASAHI_BIND_WRITE, "BIND_WRITE");
static_assert(AGX_D3DKMT_BIND_SINGLE_PAGE == DRM_ASAHI_BIND_SINGLE_PAGE,
              "BIND_SINGLE_PAGE");
static_assert(AGX_D3DKMT_BO_SHARED == AGX_BO_SHARED, "BO_SHARED");
static_assert(AGX_D3DKMT_BO_LOW_VA == AGX_BO_LOW_VA, "BO_LOW_VA");
static_assert(AGX_D3DKMT_BO_EXEC == AGX_BO_EXEC, "BO_EXEC");
static_assert(AGX_D3DKMT_BO_WRITEBACK == AGX_BO_WRITEBACK, "BO_WRITEBACK");
static_assert(AGX_D3DKMT_BO_SHAREABLE == AGX_BO_SHAREABLE, "BO_SHAREABLE");
static_assert(AGX_D3DKMT_BO_READONLY == AGX_BO_READONLY, "BO_READONLY");
static_assert(AGX_D3DKMT_BO_PRIMARY == AGX_BO_PRIMARY, "BO_PRIMARY");
static_assert(AGX_D3DKMT_BO_NO_CPU_MAP == AGX_BO_NO_CPU_MAP, "BO_NO_CPU_MAP");
static_assert(AGX_D3DKMT_BO_EXPLICIT_CPU_SYNC == AGX_BO_EXPLICIT_CPU_SYNC,
              "BO_EXPLICIT_CPU_SYNC");
static_assert(AGX_D3DKMT_BO_NO_AMBIENT_CPU_READ == AGX_BO_NO_AMBIENT_CPU_READ,
              "BO_NO_AMBIENT_CPU_READ");
static_assert(AGX_D3DKMT_BO_NO_CONSERVATIVE_WRITE ==
                 AGX_BO_NO_CONSERVATIVE_WRITE,
              "BO_NO_CONSERVATIVE_WRITE");
static_assert(AGX_D3DKMT_BO_EXTERNAL_CPU_MAP == AGX_BO_EXTERNAL_CPU_MAP,
              "BO_EXTERNAL_CPU_MAP");
static_assert(AGX_D3DKMT_BO_GPU_CACHED == AGX_BO_GPU_CACHED,
              "BO_GPU_CACHED");
static_assert(AGX_D3DKMT_PAGE_SIZE == AIL_PAGESIZE, "page size");
static_assert(
   AGX_D3DKMT_PARAMS_GLOBAL_SIZE ==
      offsetof(struct drm_asahi_params_global, client_memory_limit) +
         sizeof(((struct drm_asahi_params_global *)0)->client_memory_limit),
   "GET_PARAMS escape payload size matches prefix through client_memory_limit");
static_assert(AGX_D3DKMT_PARAMS_GLOBAL_SIZE <=
                 sizeof(struct drm_asahi_params_global),
              "GET_PARAMS escape payload fits in drm_asahi_params_global");
static_assert((AGX_D3DKMT_SUPPORTED_FEATURES & DRM_ASAHI_FEATURE_SOFT_FAULTS) ==
                 DRM_ASAHI_FEATURE_SOFT_FAULTS,
              "base D3DKMT features include SOFT_FAULTS");
static_assert(AGX_D3DKMT_G17_FEATURE_VM_STATUS == DRM_ASAHI_FEATURE_VM_STATUS,
              "G17 VM_STATUS feature bit");
static_assert(AGX_D3DKMT_G17_FEATURE_PER_COMMAND_INPUT_SYNCS ==
                 DRM_ASAHI_FEATURE_PER_COMMAND_INPUT_SYNCS,
              "G17 PER_COMMAND_INPUT_SYNCS feature bit");
static_assert(AGX_D3DKMT_G17_FEATURE_FRAGMENT_BARRIERS ==
                 DRM_ASAHI_FEATURE_FRAGMENT_BARRIERS,
              "G17 FRAGMENT_BARRIERS feature bit");
static_assert(AGX_D3DKMT_G17_FEATURE_RENDER_RESOURCES ==
                 DRM_ASAHI_FEATURE_RENDER_RESOURCES,
              "G17 RENDER_RESOURCES feature bit");
static_assert(AGX_D3DKMT_G17_FEATURE_RENDER_RESOURCES_V2 ==
                 DRM_ASAHI_FEATURE_RENDER_RESOURCES_V2,
              "G17 RENDER_RESOURCES_V2 feature bit");
static_assert(AGX_D3DKMT_G17_FEATURE_COMPUTE_MATRIX ==
                 DRM_ASAHI_FEATURE_COMPUTE_MATRIX,
              "G17 COMPUTE_MATRIX feature bit");
static_assert(AGX_D3DKMT_G17_FEATURE_TASK_MESH_STORAGE ==
                 DRM_ASAHI_FEATURE_TASK_MESH_STORAGE,
              "G17 TASK_MESH_STORAGE feature bit");
static_assert(AGX_D3DKMT_G17_FEATURE_RENDER_SHADER_WRITES ==
                 DRM_ASAHI_FEATURE_RENDER_SHADER_WRITES,
              "G17 RENDER_SHADER_WRITES feature bit");
static_assert(AGX_D3DKMT_G17_FEATURE_M5_DEPTH_MSAA_COMPRESSION ==
                 DRM_ASAHI_FEATURE_M5_DEPTH_MSAA_COMPRESSION,
              "G17 M5_DEPTH_MSAA_COMPRESSION feature bit");
static_assert(AGX_D3DKMT_G17_FEATURE_COMPUTE_STAGE_BARRIERS ==
                 DRM_ASAHI_FEATURE_COMPUTE_STAGE_BARRIERS,
              "G17 COMPUTE_STAGE_BARRIERS feature bit");
static_assert(AGX_D3DKMT_G17_FEATURE_RENDER_STAGE_PREFIXES ==
                 DRM_ASAHI_FEATURE_RENDER_STAGE_PREFIXES,
              "G17 RENDER_STAGE_PREFIXES feature bit");
static_assert(AGX_D3DKMT_G17_FEATURE_M5_STENCIL_MSAA_COMPRESSION ==
                 DRM_ASAHI_FEATURE_M5_STENCIL_MSAA_COMPRESSION,
              "G17 M5_STENCIL_MSAA_COMPRESSION feature bit");
static_assert(AGX_D3DKMT_G17_FEATURE_WHOLE_ATTACHMENT_RENDERS ==
                 DRM_ASAHI_FEATURE_WHOLE_ATTACHMENT_RENDERS,
              "G17 WHOLE_ATTACHMENT_RENDERS feature bit");
static_assert(AGX_D3DKMT_G17_FEATURE_COMPUTE_RESOURCES ==
                 DRM_ASAHI_FEATURE_COMPUTE_RESOURCES,
              "G17 COMPUTE_RESOURCES feature bit");
static_assert(AGX_D3DKMT_G17_FEATURE_G18_GRAPHICS_SCRATCH ==
                 DRM_ASAHI_FEATURE_G18_GRAPHICS_SCRATCH,
              "G17 G18_GRAPHICS_SCRATCH feature bit");
static_assert(AGX_D3DKMT_G17_FEATURE_G18_NATIVE_TILE_SAMPLES ==
                 DRM_ASAHI_FEATURE_G18_NATIVE_TILE_SAMPLES,
              "G17 G18_NATIVE_TILE_SAMPLES feature bit");
static_assert(AGX_D3DKMT_G17_FEATURE_COMPUTE_VISIBLE_COMPLETION ==
                 DRM_ASAHI_FEATURE_COMPUTE_VISIBLE_COMPLETION,
              "G17 COMPUTE_VISIBLE_COMPLETION feature bit");
static_assert(AGX_D3DKMT_G17_FEATURE_VDM_USC_INVALIDATE ==
                 DRM_ASAHI_FEATURE_VDM_USC_INVALIDATE,
              "G17 VDM_USC_INVALIDATE feature bit");
static_assert(AGX_D3DKMT_G17_FEATURE_ORDERED_FRAGMENT_BARRIERS ==
                 DRM_ASAHI_FEATURE_ORDERED_FRAGMENT_BARRIERS,
              "G17 ORDERED_FRAGMENT_BARRIERS feature bit");
static_assert(AGX_D3DKMT_G17_FEATURE_TILE_BUFFER_48K ==
                 DRM_ASAHI_FEATURE_TILE_BUFFER_48K,
              "G17 TILE_BUFFER_48K feature bit");
static_assert(AGX_D3DKMT_G17_FEATURE_M5_MSAA_8X ==
                 DRM_ASAHI_FEATURE_M5_MSAA_8X,
              "G17 M5_MSAA_8X feature bit");
static_assert(AGX_D3DKMT_G17_FEATURE_SCHEDULED_VERTEX_SCRATCH ==
                 DRM_ASAHI_FEATURE_SCHEDULED_VERTEX_SCRATCH,
              "G17 SCHEDULED_VERTEX_SCRATCH feature bit");
static_assert(AGX_D3DKMT_G17_FEATURE_G18_COMPUTE_RESOURCES ==
                 DRM_ASAHI_FEATURE_G18_COMPUTE_RESOURCES,
              "G17 G18_COMPUTE_RESOURCES feature bit");
static_assert(AGX_D3DKMT_G17_FEATURE_G18_SAMPLE_LOCATIONS ==
                 DRM_ASAHI_FEATURE_G18_SAMPLE_LOCATIONS,
              "G17 G18_SAMPLE_LOCATIONS feature bit");
static_assert(AGX_D3DKMT_G17_FEATURE_G18_LAYERED_MSAA_48B ==
                 DRM_ASAHI_FEATURE_G18_LAYERED_MSAA_48B,
              "G17 G18_LAYERED_MSAA_48B feature bit");
static_assert(AGX_D3DKMT_G17_FEATURE_G18_PARTIAL_DEPTH_STORE ==
                 DRM_ASAHI_FEATURE_G18_PARTIAL_DEPTH_STORE,
              "G17 G18_PARTIAL_DEPTH_STORE feature bit");
static_assert(AGX_D3DKMT_G17_FEATURE_RAY_QUERY_RESOURCES ==
                 DRM_ASAHI_FEATURE_RAY_QUERY_RESOURCES,
              "G17 RAY_QUERY_RESOURCES feature bit");
static_assert(AGX_D3DKMT_G17_FEATURE_ZLS_DEPTH_ONLY ==
                 DRM_ASAHI_FEATURE_ZLS_DEPTH_ONLY,
              "G17 ZLS_DEPTH_ONLY feature bit");
static_assert(AGX_D3DKMT_G17_FEATURE_SPLIT_EMPTY_TILES ==
                 DRM_ASAHI_FEATURE_SPLIT_EMPTY_TILES,
              "G17 SPLIT_EMPTY_TILES feature bit");
static_assert(AGX_D3DKMT_G17_FEATURE_G18_GRAPHICS_SCRATCH_WIDE ==
                 DRM_ASAHI_FEATURE_G18_GRAPHICS_SCRATCH_WIDE,
              "G17 G18_GRAPHICS_SCRATCH_WIDE feature bit");
static_assert(AGX_D3DKMT_PARAM_GROUP_VM_STATUS ==
                 DRM_ASAHI_PARAM_GROUP_VM_STATUS,
              "GET_PARAMS group VM_STATUS");
static_assert(sizeof(struct agx_d3dkmt_vm_status) ==
                 sizeof(struct drm_asahi_vm_status),
              "VM status escape payload is drm_asahi_vm_status");
static_assert(offsetof(struct agx_d3dkmt_vm_status, vm_id) ==
                 offsetof(struct drm_asahi_vm_status, vm_id) &&
              offsetof(struct agx_d3dkmt_vm_status, flags) ==
                 offsetof(struct drm_asahi_vm_status, flags) &&
              offsetof(struct agx_d3dkmt_vm_status, error) ==
                 offsetof(struct drm_asahi_vm_status, error),
              "VM status escape payload layout");
static_assert(AGX_D3DKMT_BO_SCANOUT_DONOR == AGX_BO_SCANOUT_DONOR,
              "BO_SCANOUT_DONOR");
static_assert(AGX_D3DKMT_BO_NO_CPU_MAP == AGX_BO_NO_CPU_MAP,
              "BO_NO_CPU_MAP");
static_assert(AGX_D3DKMT_BO_EXPLICIT_CPU_SYNC == AGX_BO_EXPLICIT_CPU_SYNC,
              "BO_EXPLICIT_CPU_SYNC");
static_assert(AGXW_GET_TIME_SIZE == sizeof(struct drm_asahi_get_time),
              "GET_TIME escape payload size");
static_assert((int)AGXW_SYNC_BINARY == (int)DRM_ASAHI_SYNC_SYNCOBJ,
              "SYNC_SYNCOBJ");
static_assert((int)AGXW_SYNC_TIMELINE == (int)DRM_ASAHI_SYNC_TIMELINE_SYNCOBJ,
              "SYNC_TIMELINE_SYNCOBJ");
static_assert(sizeof(struct agxw_sync) == sizeof(struct drm_asahi_sync),
              "agxw_sync mirrors drm_asahi_sync");
static_assert((int)AGXW_PRIORITY_LOW == (int)DRM_ASAHI_PRIORITY_LOW,
              "priority LOW");
static_assert((int)AGXW_PRIORITY_REALTIME == (int)DRM_ASAHI_PRIORITY_REALTIME,
              "priority REALTIME");

/* -------------------------------------------------------------------------
 * Diagnostics.
 *
 * Every stderr line this winsys writes is flushed as it is written, so the
 * line survives a bugcheck that follows it; stderr's buffering is otherwise
 * whatever the application set (setvbuf). errno is kept for callers that
 * report it after logging.
 * ------------------------------------------------------------------------- */
static bool enum_log_enabled(void);

static void PRINTFLIKE(1, 2)
d3dkmt_log_flushed(const char *fmt, ...)
{
   const int saved_errno = errno;
   va_list ap;
   va_start(ap, fmt);
   vfprintf(stderr, fmt, ap);
   va_end(ap);
   fflush(stderr);
   errno = saved_errno;
}

/* -------------------------------------------------------------------------
 * Error mapping and waits.
 * ------------------------------------------------------------------------- */
int
agx_d3dkmt_fail(agx_kmt_status st)
{
   switch ((uint32_t)st) {
   case 0xC0000017u: /* STATUS_NO_MEMORY */
   case 0xC000009Au: /* STATUS_INSUFFICIENT_RESOURCES */
      errno = ENOMEM;
      break;
   case 0xC000000Du: /* STATUS_INVALID_PARAMETER */
   case 0xC0000008u: /* STATUS_INVALID_HANDLE */
      errno = EINVAL;
      break;
   case 0xC0000022u: /* STATUS_ACCESS_DENIED */
      errno = EACCES;
      break;
   case 0x00000102u: /* STATUS_TIMEOUT */
      errno = ETIME;
      break;
   case 0xC00000BBu: /* STATUS_NOT_SUPPORTED */
      errno = ENOTSUP;
      break;
   case 0xC01E0116u: /* STATUS_GRAPHICS_ALLOCATION_INVALID */
   case 0xC01E0110u: /* STATUS_GRAPHICS_NO_VIDEO_MEMORY */
      errno = ENOMEM;
      break;
   default:
      errno = EIO;
      break;
   }

   return -1;
}

int
agx_d3dkmt_poll_cpu_fences(const volatile uint64_t *const *current,
                           const uint64_t *wanted, uint32_t count,
                           bool wait_any, uint32_t timeout_ms,
                           uint32_t *first_signaled)
{
   if (timeout_ms == AGX_D3DKMT_INFINITE) {
      errno = EINVAL;
      return -1;
   }

   ULONGLONG start = GetTickCount64();
   LARGE_INTEGER qpc_freq = {0}, spin_start = {0};
   bool spin_active = false;
   LONGLONG spin_budget = 0;
   unsigned yield_spins = 0;
   HANDLE hr_timer = NULL;
   bool hr_timer_tried = false;
   int ret = -1;
   if (timeout_ms > 0 && QueryPerformanceFrequency(&qpc_freq) &&
       qpc_freq.QuadPart > 0) {
      QueryPerformanceCounter(&spin_start);
      spin_budget = (qpc_freq.QuadPart * 500ll) / 1000000ll;
      spin_active = spin_budget > 0;
   }
   for (;;) {
      enum agx_d3dkmt_cpu_wait_state state = agx_d3dkmt_cpu_wait_probe(
         current, wanted, count, wait_any, first_signaled);
      if (state == AGX_D3DKMT_CPU_WAIT_SATISFIED) {
         MemoryBarrier();
         ret = 0;
         break;
      }
      if (state == AGX_D3DKMT_CPU_WAIT_INVALID) {
         errno = EIO;
         ret = -1;
         break;
      }

      if (timeout_ms == 0 || GetTickCount64() - start >= timeout_ms) {
         errno = ETIME;
         ret = -1;
         break;
      }

      if (spin_active) {
         LARGE_INTEGER now_qpc;
         QueryPerformanceCounter(&now_qpc);
         if (now_qpc.QuadPart - spin_start.QuadPart < spin_budget) {
            YieldProcessor();
            continue;
         }
         spin_active = false;
      }

      if (yield_spins < 16u) {
         yield_spins++;
         if (!SwitchToThread())
            YieldProcessor();
         continue;
      }

      if (!SwitchToThread()) {
#ifndef CREATE_WAITABLE_TIMER_HIGH_RESOLUTION
#define CREATE_WAITABLE_TIMER_HIGH_RESOLUTION 0x00000002u
#endif
         if (!hr_timer_tried) {
            hr_timer_tried = true;
            hr_timer = CreateWaitableTimerExW(
               NULL, NULL, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
               TIMER_ALL_ACCESS);
         }
         if (hr_timer != NULL) {
            LARGE_INTEGER due;
            due.QuadPart = -2500ll; /* 250 us high-res wait instead of 15.6 ms Sleep(1) */
            if (SetWaitableTimer(hr_timer, &due, 0, NULL, NULL, FALSE)) {
               WaitForSingleObject(hr_timer, 1);
               continue;
            }
         }
         Sleep(1);
      }
   }
   if (hr_timer != NULL)
      CloseHandle(hr_timer);
   return ret;
}

int
agx_d3dkmt_wait_cpu_event(struct agx_d3dkmt_winsys *ws,
                          const agx_kmt_handle *kmt,
                          const volatile uint64_t *const *current,
                          const uint64_t *values, uint32_t count,
                          bool wait_any, uint32_t timeout_ms,
                          uint32_t *first_signaled)
{
   if (timeout_ms == AGX_D3DKMT_INFINITE) {
      errno = EINVAL;
      return -1;
   }

   if (agxw_bridge_is_sentinel(ws->device) && timeout_ms > 250u)
      return agx_d3dkmt_wait_bridge_fences(ws, kmt, current, values, count,
                                           wait_any, timeout_ms,
                                           first_signaled);

   int slot = -1;
   HANDLE ev = NULL;
   simple_mtx_lock(&ws->lock);
   for (uint32_t i = 0; i < AGX_D3DKMT_WAIT_EVENT_POOL; i++) {
      if (ws->wait_events[i].in_use)
         continue;
      if (ws->wait_events[i].timed_out) {
         if (ws->wait_events[i].ev == NULL ||
             WaitForSingleObject(ws->wait_events[i].ev, 0) != WAIT_OBJECT_0)
            continue;
         ws->wait_events[i].timed_out = false;
      }
      if (ws->wait_events[i].ev == NULL) {
         ws->wait_events[i].ev = CreateEventW(NULL, TRUE, FALSE, NULL);
         if (ws->wait_events[i].ev == NULL)
            break;
      }
      ResetEvent(ws->wait_events[i].ev);
      ws->wait_events[i].in_use = true;
      slot = (int)i;
      ev = ws->wait_events[i].ev;
      break;
   }
   simple_mtx_unlock(&ws->lock);

   if (slot < 0)
      return agx_d3dkmt_poll_cpu_fences(current, values, count, wait_any,
                                        timeout_ms, first_signaled);

   struct agx_kmt_waitsyncfromcpu wait = {
      .hDevice = ws->device,
      .ObjectCount = count,
      .ObjectHandleArray = kmt,
      .FenceValueArray = values,
      .hAsyncEvent = ev,
      .Flags = wait_any ? AGX_KMT_WAITCPU_WAITANY : 0,
   };

   agx_kmt_status st = ws->fns.WaitForSynchronizationObjectFromCpu(&wait);
   if (!AGX_KMT_SUCCESS(st)) {
      simple_mtx_lock(&ws->lock);
      ws->wait_events[slot].in_use = false;
      ws->wait_events[slot].timed_out = false;
      simple_mtx_unlock(&ws->lock);
      if ((uint32_t)st == 0xC00000BBu || (uint32_t)st == 0xC000000Du)
         return agx_d3dkmt_poll_cpu_fences(current, values, count, wait_any,
                                           timeout_ms, first_signaled);
      return agx_d3dkmt_fail(st);
   }

   DWORD wr = WaitForSingleObject(ev, timeout_ms);
   if (wr == WAIT_OBJECT_0) {
      simple_mtx_lock(&ws->lock);
      ws->wait_events[slot].in_use = false;
      ws->wait_events[slot].timed_out = false;
      simple_mtx_unlock(&ws->lock);

      MemoryBarrier();
      enum agx_d3dkmt_cpu_wait_state state = agx_d3dkmt_cpu_wait_probe(
         current, values, count, wait_any, first_signaled);
      if (state == AGX_D3DKMT_CPU_WAIT_SATISFIED)
         return 0;
      errno = EIO;
      return -1;
   }

   /* Timed out or unexpected wait failure: keep handle open and never reuse
    * this slot until dxgkrnl signals it (or winsys teardown closes it after
    * DestroyDevice). */
   simple_mtx_lock(&ws->lock);
   ws->wait_events[slot].in_use = false;
   ws->wait_events[slot].timed_out = true;
   simple_mtx_unlock(&ws->lock);

   enum agx_d3dkmt_cpu_wait_state state = agx_d3dkmt_cpu_wait_probe(
      current, values, count, wait_any, first_signaled);
   if (state == AGX_D3DKMT_CPU_WAIT_SATISFIED) {
      MemoryBarrier();
      return 0;
   }
   errno = (wr == WAIT_TIMEOUT) ? ETIME : EIO;
   return -1;
}

/* The driver can be replaced while a wait is pending (live update). Windows then
 * drops the device without completing the fences, and the runtime answers every
 * callback of that device with success and does nothing, so neither the event
 * nor a callback status ends the wait. The adapter's LUID does change: opening
 * the one this winsys was opened with fails once that adapter is gone. Any other
 * failure (a sandbox, for example) says nothing about the device. */
static bool
agx_d3dkmt_bridge_adapter_gone(struct agx_d3dkmt_winsys *ws)
{
   if (ws->fns.OpenAdapterFromLuid == NULL || ws->fns.CloseAdapter == NULL)
      return false;

   struct agx_kmt_openadapterfromluid open = {.AdapterLuid = ws->luid};

   agx_kmt_status st = ws->fns.OpenAdapterFromLuid(&open);
   if (AGX_KMT_SUCCESS(st)) {
      const struct agx_kmt_closeadapter close = {.hAdapter = open.hAdapter};
      ws->fns.CloseAdapter(&close);
      return false;
   }
   if ((uint32_t)st != 0xC000000Du && (uint32_t)st != 0xC00002B6u)
      return false;

   agx_d3dkmt_mark_device_lost(ws, NULL);
   return true;
}

static int
agx_d3dkmt_poll_bridge_fences(struct agx_d3dkmt_winsys *ws,
                              const volatile uint64_t *const *current,
                              const uint64_t *values, uint32_t count,
                              bool wait_any, uint32_t timeout_ms,
                              uint32_t *first_signaled)
{
   ULONGLONG start_ms = (timeout_ms != AGX_D3DKMT_INFINITE) ? GetTickCount64() : 0;
   for (;;) {
      bool lost = __atomic_load_n(&ws->device_lost, __ATOMIC_ACQUIRE);
      if (!lost && !agx_bridge_vma_winsys_healthy(ws)) {
         agx_d3dkmt_mark_device_lost(ws, NULL);
         lost = true;
      }
      if (lost) {
         enum agx_d3dkmt_cpu_wait_state state = agx_d3dkmt_cpu_wait_probe(
            current, values, count, wait_any, first_signaled);
         if (state == AGX_D3DKMT_CPU_WAIT_SATISFIED) {
            MemoryBarrier();
            return 0;
         }
         errno = EIO;
         return -1;
      }
      uint32_t slice = 250u;
      if (timeout_ms != AGX_D3DKMT_INFINITE) {
         ULONGLONG elapsed = GetTickCount64() - start_ms;
         if (elapsed >= timeout_ms) {
            enum agx_d3dkmt_cpu_wait_state state = agx_d3dkmt_cpu_wait_probe(
               current, values, count, wait_any, first_signaled);
            if (state == AGX_D3DKMT_CPU_WAIT_SATISFIED) {
               MemoryBarrier();
               return 0;
            }
            errno = ETIME;
            return -1;
         }
         uint32_t rem = (uint32_t)(timeout_ms - elapsed);
         if (rem < slice)
            slice = rem;
      }
      if (agx_d3dkmt_poll_cpu_fences(current, values, count, wait_any,
                                     slice, first_signaled) == 0)
         return 0;
      if (errno != ETIME)
         return -1;
      /* Marks the device lost; the next turn returns. */
      (void)agx_d3dkmt_bridge_adapter_gone(ws);
   }
}

int
agx_d3dkmt_wait_bridge_fences(struct agx_d3dkmt_winsys *ws,
                              const agx_kmt_handle *kmt,
                              const volatile uint64_t *const *current,
                              const uint64_t *values, uint32_t count,
                              bool wait_any, uint32_t timeout_ms,
                              uint32_t *first_signaled)
{
   ULONGLONG start_ms = (timeout_ms != AGX_D3DKMT_INFINITE) ? GetTickCount64() : 0;
   int slot = -1;
   HANDLE ev = NULL;
   simple_mtx_lock(&ws->lock);
   bool lost = __atomic_load_n(&ws->device_lost, __ATOMIC_ACQUIRE);
   if (!lost) {
      for (uint32_t i = 0; i < AGX_D3DKMT_WAIT_EVENT_POOL; i++) {
         if (ws->wait_events[i].in_use)
            continue;
         if (ws->wait_events[i].timed_out) {
            if (ws->wait_events[i].ev == NULL ||
                WaitForSingleObject(ws->wait_events[i].ev, 0) != WAIT_OBJECT_0)
               continue;
            ws->wait_events[i].timed_out = false;
         }
         if (ws->wait_events[i].ev == NULL) {
            ws->wait_events[i].ev = CreateEventW(NULL, TRUE, FALSE, NULL);
            if (ws->wait_events[i].ev == NULL)
               break;
         }
         ResetEvent(ws->wait_events[i].ev);
         ws->wait_events[i].in_use = true;
         slot = (int)i;
         ev = ws->wait_events[i].ev;
         break;
      }
   }
   simple_mtx_unlock(&ws->lock);

   if (!lost && !agx_bridge_vma_winsys_healthy(ws)) {
      agx_d3dkmt_mark_device_lost(ws, NULL);
      lost = true;
   }
   if (lost) {
      if (slot >= 0) {
         simple_mtx_lock(&ws->lock);
         ws->wait_events[slot].in_use = false;
         ws->wait_events[slot].timed_out = false;
         simple_mtx_unlock(&ws->lock);
      }
      enum agx_d3dkmt_cpu_wait_state state = agx_d3dkmt_cpu_wait_probe(
         current, values, count, wait_any, first_signaled);
      if (state == AGX_D3DKMT_CPU_WAIT_SATISFIED) {
         MemoryBarrier();
         return 0;
      }
      errno = EIO;
      return -1;
   }

   if (slot < 0)
      return agx_d3dkmt_poll_bridge_fences(ws, current, values, count,
                                           wait_any, timeout_ms,
                                           first_signaled);

   struct agx_kmt_waitsyncfromcpu wait = {
      .hDevice = ws->device,
      .ObjectCount = count,
      .ObjectHandleArray = kmt,
      .FenceValueArray = values,
      .hAsyncEvent = ev,
      .Flags = wait_any ? AGX_KMT_WAITCPU_WAITANY : 0,
   };

   agx_kmt_status st = ws->fns.WaitForSynchronizationObjectFromCpu(&wait);
   if (!AGX_KMT_SUCCESS(st)) {
      simple_mtx_lock(&ws->lock);
      ws->wait_events[slot].in_use = false;
      ws->wait_events[slot].timed_out = false;
      simple_mtx_unlock(&ws->lock);
      if ((uint32_t)st == 0xC00000BBu || (uint32_t)st == 0xC000000Du)
         return agx_d3dkmt_poll_bridge_fences(ws, current, values, count,
                                              wait_any, timeout_ms,
                                              first_signaled);
      return agx_d3dkmt_fail(st);
   }

   for (;;) {
      DWORD slice = 250u;
      if (timeout_ms != AGX_D3DKMT_INFINITE) {
         ULONGLONG elapsed = GetTickCount64() - start_ms;
         if (elapsed >= timeout_ms) {
            simple_mtx_lock(&ws->lock);
            ws->wait_events[slot].in_use = false;
            ws->wait_events[slot].timed_out = true;
            simple_mtx_unlock(&ws->lock);

            enum agx_d3dkmt_cpu_wait_state state = agx_d3dkmt_cpu_wait_probe(
               current, values, count, wait_any, first_signaled);
            if (state == AGX_D3DKMT_CPU_WAIT_SATISFIED) {
               MemoryBarrier();
               return 0;
            }
            errno = ETIME;
            return -1;
         }
         DWORD rem = (DWORD)(timeout_ms - elapsed);
         if (rem < slice)
            slice = rem;
      }

      DWORD wr = WaitForSingleObject(ev, slice);
      if (wr == WAIT_OBJECT_0) {
         simple_mtx_lock(&ws->lock);
         ws->wait_events[slot].in_use = false;
         ws->wait_events[slot].timed_out = false;
         simple_mtx_unlock(&ws->lock);

         MemoryBarrier();
         enum agx_d3dkmt_cpu_wait_state state = agx_d3dkmt_cpu_wait_probe(
            current, values, count, wait_any, first_signaled);
         if (state == AGX_D3DKMT_CPU_WAIT_SATISFIED)
            return 0;
         errno = EIO;
         return -1;
      }

      lost = __atomic_load_n(&ws->device_lost, __ATOMIC_ACQUIRE);
      if (!lost && !agx_bridge_vma_winsys_healthy(ws)) {
         agx_d3dkmt_mark_device_lost(ws, NULL);
         lost = true;
      }
      if (wr == WAIT_TIMEOUT && !lost &&
          agx_d3dkmt_cpu_wait_probe(current, values, count, wait_any, NULL) ==
             AGX_D3DKMT_CPU_WAIT_PENDING &&
          !agx_d3dkmt_bridge_adapter_gone(ws))
         continue;

      /* Aborting early before WAIT_OBJECT_0: pin this slot until dxgkrnl
       * signals the event (or winsys teardown closes it). */
      simple_mtx_lock(&ws->lock);
      ws->wait_events[slot].in_use = false;
      ws->wait_events[slot].timed_out = true;
      simple_mtx_unlock(&ws->lock);

      enum agx_d3dkmt_cpu_wait_state state = agx_d3dkmt_cpu_wait_probe(
         current, values, count, wait_any, first_signaled);
      if (state == AGX_D3DKMT_CPU_WAIT_SATISFIED) {
         MemoryBarrier();
         return 0;
      }
      errno = EIO;
      return -1;
   }
}

int
agx_d3dkmt_wait_fence(struct agx_d3dkmt_winsys *ws, agx_kmt_handle fence,
                      const volatile uint64_t *fence_cpu, uint64_t value,
                      uint32_t timeout_ms)
{
   const agx_kmt_handle handles[1] = {fence};
   const uint64_t values[1] = {value};
   const volatile uint64_t *current[1] = {fence_cpu};

   enum agx_d3dkmt_cpu_wait_state state =
      agx_d3dkmt_cpu_wait_probe(current, values, 1, true, NULL);
   if (state == AGX_D3DKMT_CPU_WAIT_SATISFIED) {
      MemoryBarrier();
      return 0;
   }
   if (state == AGX_D3DKMT_CPU_WAIT_INVALID) {
      errno = EIO;
      return -1;
   }

   if (timeout_ms == 0) {
      errno = ETIME;
      return -1;
   }

   ULONGLONG start_ms = (timeout_ms != AGX_D3DKMT_INFINITE) ? GetTickCount64() : 0;
   {
      static LONGLONG cached_qpc_freq = 0;
      LONGLONG freq = cached_qpc_freq;
      if (freq <= 0) {
         LARGE_INTEGER qf = {0};
         if (QueryPerformanceFrequency(&qf) && qf.QuadPart > 0) {
            freq = qf.QuadPart;
            cached_qpc_freq = freq;
         }
      }
      if (freq > 0) {
         LARGE_INTEGER spin_start = {0};
         QueryPerformanceCounter(&spin_start);
         LONGLONG spin_us = agxw_bridge_is_sentinel(ws->device) ? 200ll : 500ll;
         LONGLONG spin_budget = (freq * spin_us) / 1000000ll;
         for (;;) {
            state = agx_d3dkmt_cpu_wait_probe(current, values, 1, true, NULL);
            if (state == AGX_D3DKMT_CPU_WAIT_SATISFIED) {
               MemoryBarrier();
               return 0;
            }
            if (state == AGX_D3DKMT_CPU_WAIT_INVALID) {
               errno = EIO;
               return -1;
            }
            LARGE_INTEGER now_qpc;
            QueryPerformanceCounter(&now_qpc);
            if (now_qpc.QuadPart - spin_start.QuadPart >= spin_budget)
               break;
            YieldProcessor();
         }
      }
   }

   if (timeout_ms != AGX_D3DKMT_INFINITE) {
      ULONGLONG elapsed = GetTickCount64() - start_ms;
      if (elapsed >= timeout_ms) {
         errno = ETIME;
         return -1;
      }
      return agx_d3dkmt_wait_cpu_event(ws, handles, current, values, 1, true,
                                       (uint32_t)(timeout_ms - elapsed), NULL);
   }

   if (agxw_bridge_is_sentinel(ws->device))
      return agx_d3dkmt_wait_bridge_fences(ws, handles, current, values,
                                           1, true, AGX_D3DKMT_INFINITE, NULL);

   if (__atomic_load_n(&ws->device_lost, __ATOMIC_ACQUIRE)) {
      errno = EIO;
      return -1;
   }

   struct agx_kmt_waitsyncfromcpu wait = {
      .hDevice = ws->device,
      .ObjectCount = 1,
      .ObjectHandleArray = handles,
      .FenceValueArray = values,
      .hAsyncEvent = NULL,
   };

   /*
    * D3DKMTWaitForSynchronizationObjectFromCpu has no timeout parameter at
    * all. Its NULL-event form is a synchronous, per-call wait. The event form
    * is intentionally unused: there is no documented cancellation API, so an
    * event cannot safely be closed or reused after a caller-side timeout.
    */
   agx_kmt_status st = ws->fns.WaitForSynchronizationObjectFromCpu(&wait);
   if (!AGX_KMT_SUCCESS(st))
      return agx_d3dkmt_fail(st);

   MemoryBarrier();
   if (agx_d3dkmt_cpu_wait_probe(current, values, 1, true, NULL) ==
       AGX_D3DKMT_CPU_WAIT_SATISFIED)
      return 0;

   errno = EIO;
   return -1;
}

/* agx_d3dkmt_wait_fence() with perfstats attribution: a wait that is not
 * already satisfied is timed and recorded under `what` and the thread's API
 * site. Costs one load and a branch when perfstats is off. */
static int
d3dkmt_wait_fence_for(struct agx_d3dkmt_winsys *ws, unsigned what,
                      agx_kmt_handle fence, const volatile uint64_t *fence_cpu,
                      uint64_t value, uint32_t timeout_ms)
{
   if (likely(!agx_perfstats_on) ||
       (fence_cpu != NULL && *fence_cpu >= value))
      return agx_d3dkmt_wait_fence(ws, fence, fence_cpu, value, timeout_ms);

   const int64_t t0 = os_time_get_nano();
   int ret = agx_d3dkmt_wait_fence(ws, fence, fence_cpu, value, timeout_ms);
   agx_perf_record_wait(what, os_time_get_nano() - t0);
   return ret;
}

int
agx_d3dkmt_wait_paging(struct agx_d3dkmt_winsys *ws, uint64_t value)
{
   if (value == 0)
      return 0;

   /* Fast path: the paging fence has a CPU-visible value, so most waits cost
    * a load rather than a kernel transition. */
   if (ws->paging_fence_cpu != NULL && *ws->paging_fence_cpu >= value)
      return 0;

   return d3dkmt_wait_fence_for(ws, AGX_PERF_WAIT_PAGING, ws->paging_fence,
                                ws->paging_fence_cpu, value,
                                AGX_D3DKMT_INFINITE);
}

/* Raise *target to at least value (lock-free). */
static void
d3dkmt_atomic_max_u64(uint64_t *target, uint64_t value)
{
   uint64_t cur = __atomic_load_n(target, __ATOMIC_ACQUIRE);
   while (cur < value &&
          !__atomic_compare_exchange_n(target, &cur, value, true,
                                       __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
   }
}

/* Deferred residency: CPU access to a BO needs every MakeResident issued so
 * far to have completed (the allocation's own value is not tracked, so wait
 * for the newest; that is never later than the old per-allocation wait). */
static int
d3dkmt_wait_pending_paging(struct agx_d3dkmt_winsys *ws)
{
   if (!ws->async_residency)
      return 0;
   const uint64_t want =
      __atomic_load_n(&ws->pending_paging_fence, __ATOMIC_ACQUIRE);
   return agx_d3dkmt_wait_paging(ws, want);
}

void
agx_d3dkmt_set_async_residency(struct agx_device *dev, bool enable)
{
   if (dev == NULL || !dev->is_d3dkmt || dev->hdev == NULL)
      return;
   struct agx_d3dkmt_winsys *ws = agx_d3dkmt_ws(dev);
   const char *force_sync = getenv("AGX_D3DKMT_SYNC_RESIDENCY");
   if (force_sync && force_sync[0] && force_sync[0] != '0')
      enable = false;
   /* Both fences need CPU-visible values to know what is outstanding. */
   if (ws->paging_fence_cpu == NULL || ws->paging_fence == 0 ||
       ws->va_fence_cpu == NULL)
      enable = false;
   simple_mtx_lock(&ws->lock);
   ws->async_residency = enable;
   simple_mtx_unlock(&ws->lock);
}

/* -------------------------------------------------------------------------
 * Monitored fences.
 *
 * VidMm maps each monitored fence's value page into the process GPU VA at an
 * address it picks itself (FenceValueGPUVirtualAddress), at the first free
 * address it finds. On G17 that must never be the driver window
 * [0x10_0000_0000, 0x18_0000_0000): the KMD reserves all of it per process
 * except the 32 MiB head, which d3dkmt_vm_create() reserves before any fence
 * exists (the guard). The KMD paging guard stays the enforcement; this is the
 * winsys's own fail-closed check and its log of where every page went.
 * ------------------------------------------------------------------------- */
int
agx_d3dkmt_create_monitored_fence(struct agx_d3dkmt_winsys *ws,
                                  struct agx_kmt_createsyncobj2 *create,
                                  const char *what)
{
   if (ws->m5_guard_required && !ws->m5_guard_reserved) {
      d3dkmt_log_flushed(
              "D3DKMT: refusing monitored fence (%s) before the G17 "
              "driver-window guard [0x%llx, 0x%llx) is reserved\n",
              what, (unsigned long long)AGX_M5_DRIVER_BASE,
              (unsigned long long)AGX_D3DKMT_M5_GUARD_END);
      errno = EINVAL;
      return -1;
   }

   agx_kmt_status st = ws->fns.CreateSynchronizationObject2(create);
   if (!AGX_KMT_SUCCESS(st))
      return agx_d3dkmt_fail(st);

   p_atomic_inc(&ws->monitored_fences_created);
   if (!ws->m5_guard_required)
      return 0;

   const uint64_t gpu_va = create->Info.MonitoredFence.FenceValueGPUVirtualAddress;
   const bool in_driver_window =
      gpu_va >= AGX_M5_DRIVER_BASE &&
      gpu_va - AGX_M5_DRIVER_BASE < AGX_M5_DRIVER_SIZE;

   if (in_driver_window ||
       ((ws->v6_log || enum_log_enabled()) &&
        ws->monitored_fences_created <= 16u)) {
      d3dkmt_log_flushed(
              "D3DKMT: monitored fence (%s) 0x%08x GPU VA 0x%llx%s\n", what,
              (unsigned)create->hSyncObject, (unsigned long long)gpu_va,
              in_driver_window ? " INSIDE the driver window: refused" : "");
   }
   if (in_driver_window) {
      struct agx_kmt_destroysyncobj d = {.hSyncObject = create->hSyncObject};
      ws->fns.DestroySynchronizationObject(&d);
      create->hSyncObject = 0;
      errno = EFAULT;
      return -1;
   }

   return 0;
}

/* -------------------------------------------------------------------------
 * Contexts.
 * ------------------------------------------------------------------------- */
static struct agx_d3dkmt_ctx *
ctx_get(struct agx_d3dkmt_winsys *ws, uint32_t queue_id)
{
   if (queue_id == 0 || queue_id > ws->ctx_capacity)
      return NULL;

   struct agx_d3dkmt_ctx *ctx = &ws->ctxs[queue_id - 1];
   return ctx->hContext ? ctx : NULL;
}

/* Wave D: wait for any deferred async MAP UpdateGpuVirtualAddress operations
 * before submitting GPU work or tearing down allocations/device. Fast-path
 * returns immediately when the monitored fence has already retired. */
static int
d3dkmt_wait_pending_va(struct agx_d3dkmt_winsys *ws)
{
   if (ws == NULL || ws->va_fence == 0)
      return 0;

   const uint64_t want =
      __atomic_load_n(&ws->pending_va_fence, __ATOMIC_ACQUIRE);
   if (want == 0)
      return 0;
   if (ws->va_fence_cpu != NULL && *ws->va_fence_cpu >= want)
      return 0;

   int ret = d3dkmt_wait_fence_for(ws, AGX_PERF_WAIT_VA_MAP, ws->va_fence,
                                   ws->va_fence_cpu, want,
                                   AGX_D3DKMT_INFINITE);
   if (ret != 0) {
      d3dkmt_log_flushed("agxw-v6: wait_pending_va failed want=%llu cur=%llu errno=%d\n",
                         (unsigned long long)want,
                         (unsigned long long)(ws->va_fence_cpu ? *ws->va_fence_cpu : 0ull),
                         errno);
      agx_d3dkmt_mark_device_lost(ws, NULL);
   }
   return ret;
}

static int d3dkmt_wait_foreign_pending_unmaps(struct agx_d3dkmt_winsys *ws);

/* Make `hContext` safe to run work that uses BOs created since the last
 * submit. Without deferred residency this is the CPU wait for pending VA MAP
 * updates it always was. With it, the context waits on the GPU for the
 * outstanding paging and VA fences instead, so the submitting thread never
 * blocks on VidMm; if the kernel refuses the GPU wait, fall back to the CPU
 * waits. */
static int
d3dkmt_sync_residency_for_submit(struct agx_d3dkmt_winsys *ws,
                                 agx_kmt_handle hContext)
{
   if (d3dkmt_wait_foreign_pending_unmaps(ws) != 0)
      return -1;

   if (!ws->async_residency)
      return d3dkmt_wait_pending_va(ws);

   agx_kmt_handle objs[2];
   uint64_t vals[2];
   uint32_t n = 0;

   const uint64_t va =
      __atomic_load_n(&ws->pending_va_fence, __ATOMIC_ACQUIRE);
   if (va != 0 && ws->va_fence != 0 && *ws->va_fence_cpu < va) {
      objs[n] = ws->va_fence;
      vals[n++] = va;
   }
   const uint64_t pg =
      __atomic_load_n(&ws->pending_paging_fence, __ATOMIC_ACQUIRE);
   if (pg != 0 && *ws->paging_fence_cpu < pg) {
      objs[n] = ws->paging_fence;
      vals[n++] = pg;
   }
   if (n == 0)
      return 0;

   struct agx_kmt_waitsyncfromgpu wait = {
      .hContext = hContext,
      .ObjectCount = n,
      .ObjectHandleArray = objs,
      .MonitoredFenceValueArray = vals,
   };
   agx_kmt_status st = ws->fns.WaitForSynchronizationObjectFromGpu(&wait);
   if (AGX_KMT_SUCCESS(st)) {
      if (unlikely(agx_perfstats_on)) {
         for (uint32_t i = 0; i < n; ++i)
            p_atomic_inc(&agx_perfstats.gpu_wait[objs[i] == ws->paging_fence
                                                    ? AGX_PERF_WAIT_PAGING
                                                    : AGX_PERF_WAIT_VA_MAP]);
      }
      return 0;
   }

   static uint32_t logged;
   if (__atomic_fetch_add(&logged, 1u, __ATOMIC_RELAXED) < 4u)
      d3dkmt_log_flushed("D3DKMT: residency GPU wait refused status=0x%08x "
                         "ctx=0x%x objects=%u; waiting on the CPU\n",
                         (unsigned)st, (unsigned)hContext, n);
   if (d3dkmt_wait_pending_va(ws) != 0)
      return -1;
   return agx_d3dkmt_wait_paging(ws, pg);
}

/* -------------------------------------------------------------------------
 * Pending VA-unmap tracker + fence-deferred BO destruction (Rule A safe).
 * ------------------------------------------------------------------------- */
static bool
d3dkmt_uop_overlaps_interval(const struct agx_kmt_updategpuva_op *op,
                             uint64_t start, uint64_t end)
{
   switch (op->OperationType) {
   case AGX_KMT_UPDATEGPUVA_MAP:
      return op->Map.SizeInBytes > 0 && op->Map.BaseAddress < end &&
             start < op->Map.BaseAddress + op->Map.SizeInBytes;
   case AGX_KMT_UPDATEGPUVA_MAP_PROTECT:
      return op->MapProtect.SizeInBytes > 0 &&
             op->MapProtect.BaseAddress < end &&
             start < op->MapProtect.BaseAddress + op->MapProtect.SizeInBytes;
   case AGX_KMT_UPDATEGPUVA_UNMAP:
      return op->Unmap.SizeInBytes > 0 && op->Unmap.BaseAddress < end &&
             start < op->Unmap.BaseAddress + op->Unmap.SizeInBytes;
   case AGX_KMT_UPDATEGPUVA_COPY: {
      bool src_ov = op->Copy.SizeInBytes > 0 &&
                    op->Copy.SourceAddress < end &&
                    start < op->Copy.SourceAddress + op->Copy.SizeInBytes;
      bool dst_ov = op->Copy.SizeInBytes > 0 &&
                    op->Copy.DestAddress < end &&
                    start < op->Copy.DestAddress + op->Copy.SizeInBytes;
      return src_ov || dst_ov;
   }
   default:
      return false;
   }
}

static void
d3dkmt_pending_unmaps_reap_locked(void)
{
   uint32_t w = 0;
   for (uint32_t i = 0; i < g_pending_unmap_count; ++i) {
      const struct agx_d3dkmt_pending_unmap *e = &g_pending_unmaps[i];
      const volatile uint64_t *cpu = e->owner->base.va_fence_cpu;
      if (cpu != NULL && *cpu >= e->va_fence)
         continue;
      if (w != i)
         g_pending_unmaps[w] = *e;
      w++;
   }
   g_pending_unmap_count = w;
   __atomic_store_n(&g_pending_unmap_count_atomic, w, __ATOMIC_RELEASE);
}

static void
d3dkmt_pending_unmaps_remove_owner(struct agx_d3dkmt_winsys_ext *ext)
{
   if (__atomic_load_n(&g_pending_unmap_count_atomic, __ATOMIC_ACQUIRE) == 0)
      return;
   AcquireSRWLockExclusive(&g_pending_unmap_lock);
   uint32_t w = 0;
   for (uint32_t i = 0; i < g_pending_unmap_count; ++i) {
      if (g_pending_unmaps[i].owner == ext)
         continue;
      if (w != i)
         g_pending_unmaps[w] = g_pending_unmaps[i];
      w++;
   }
   g_pending_unmap_count = w;
   __atomic_store_n(&g_pending_unmap_count_atomic, w, __ATOMIC_RELEASE);
   ReleaseSRWLockExclusive(&g_pending_unmap_lock);
}

static bool
d3dkmt_pending_unmaps_record(struct agx_d3dkmt_winsys_ext *ext,
                             const struct agx_kmt_updategpuva_op *uops,
                             uint32_t nops, uint64_t completion_value)
{
   uint32_t need = 0;
   for (uint32_t i = 0; i < nops; ++i) {
      if (uops[i].OperationType == AGX_KMT_UPDATEGPUVA_UNMAP &&
          uops[i].Unmap.SizeInBytes > 0)
         need++;
   }
   if (need == 0)
      return true;
   if (need > AGX_D3DKMT_PENDING_UNMAP_CAP || ext->base.va_fence_cpu == NULL)
      return false;

   const uint64_t vm_key = d3dkmt_ws_vm_key(&ext->base);
   AcquireSRWLockExclusive(&g_pending_unmap_lock);
   d3dkmt_pending_unmaps_reap_locked();
   if (g_pending_unmap_count + need > AGX_D3DKMT_PENDING_UNMAP_CAP) {
      ReleaseSRWLockExclusive(&g_pending_unmap_lock);
      return false;
   }
   for (uint32_t i = 0; i < nops; ++i) {
      if (uops[i].OperationType != AGX_KMT_UPDATEGPUVA_UNMAP ||
          uops[i].Unmap.SizeInBytes == 0)
         continue;
      g_pending_unmaps[g_pending_unmap_count++] =
         (struct agx_d3dkmt_pending_unmap){
            .owner = ext,
            .vm_key = vm_key,
            .start = uops[i].Unmap.BaseAddress,
            .end = uops[i].Unmap.BaseAddress + uops[i].Unmap.SizeInBytes,
            .va_fence = completion_value,
         };
   }
   __atomic_store_n(&g_pending_unmap_count_atomic, g_pending_unmap_count,
                    __ATOMIC_RELEASE);
   ReleaseSRWLockExclusive(&g_pending_unmap_lock);
   return true;
}

static bool
d3dkmt_has_overlapping_unmap(struct agx_d3dkmt_winsys *ws,
                             const struct agx_kmt_updategpuva_op *uops,
                             uint32_t nops)
{
   if (__atomic_load_n(&g_pending_unmap_count_atomic, __ATOMIC_ACQUIRE) == 0)
      return false;

   const uint64_t vm_key = d3dkmt_ws_vm_key(ws);
   bool overlap = false;
   AcquireSRWLockExclusive(&g_pending_unmap_lock);
   d3dkmt_pending_unmaps_reap_locked();
   for (uint32_t i = 0; i < g_pending_unmap_count && !overlap; ++i) {
      const struct agx_d3dkmt_pending_unmap *e = &g_pending_unmaps[i];
      if (e->vm_key != vm_key)
         continue;
      for (uint32_t j = 0; j < nops; ++j) {
         if (d3dkmt_uop_overlaps_interval(&uops[j], e->start, e->end)) {
            overlap = true;
            break;
         }
      }
   }
   ReleaseSRWLockExclusive(&g_pending_unmap_lock);
   return overlap;
}

/* Wait for any unretired deferred UNMAP (on this device OR any sibling device
 * sharing the same process TTBR0 / vm_key) whose GPU VA interval overlaps any
 * operation in uops[]. Never called while holding va_op_lock or ws->lock. */
static int
d3dkmt_wait_overlapping_unmaps(struct agx_d3dkmt_winsys *ws,
                               const struct agx_kmt_updategpuva_op *uops,
                               uint32_t nops)
{
   if (__atomic_load_n(&g_pending_unmap_count_atomic, __ATOMIC_ACQUIRE) == 0)
      return 0;

   const uint64_t vm_key = d3dkmt_ws_vm_key(ws);
   for (;;) {
      struct agx_d3dkmt_winsys_ext *target = NULL;
      uint64_t wait_fence = 0;

      AcquireSRWLockExclusive(&g_pending_unmap_lock);
      d3dkmt_pending_unmaps_reap_locked();
      for (uint32_t i = 0; i < g_pending_unmap_count; ++i) {
         const struct agx_d3dkmt_pending_unmap *e = &g_pending_unmaps[i];
         if (e->vm_key != vm_key)
            continue;
         bool hits = false;
         for (uint32_t j = 0; j < nops; ++j) {
            if (d3dkmt_uop_overlaps_interval(&uops[j], e->start, e->end)) {
               hits = true;
               break;
            }
         }
         if (!hits)
            continue;
         if (target == NULL) {
            target = e->owner;
            wait_fence = e->va_fence;
         } else if (target == e->owner && e->va_fence > wait_fence) {
            wait_fence = e->va_fence;
         }
      }
      if (target != NULL)
         AcquireSRWLockShared(&target->va_life_lock);
      ReleaseSRWLockExclusive(&g_pending_unmap_lock);

      if (target == NULL)
         return 0;

      int ret = d3dkmt_wait_fence_for(&target->base, AGX_PERF_WAIT_VA_UNMAP,
                                      target->base.va_fence,
                                      target->base.va_fence_cpu, wait_fence,
                                      AGX_D3DKMT_INFINITE);
      ReleaseSRWLockShared(&target->va_life_lock);
      if (ret != 0)
         return -1;
   }
}

/* Before a GPU submit on `ws`, ensure any unretired deferred UNMAP queued by a
 * DIFFERENT winsys sharing the same process TTBR0 (`vm_key`) has retired so
 * unbound sparse VAs allocated from the shared bridge arena can never read a
 * stale PTE from a sibling device's pending UNMAP. Own-device UNMAPs are
 * already covered by ws->pending_va_fence in d3dkmt_sync_residency_for_submit. */
static int
d3dkmt_wait_foreign_pending_unmaps(struct agx_d3dkmt_winsys *ws)
{
   if (__atomic_load_n(&g_pending_unmap_count_atomic, __ATOMIC_ACQUIRE) == 0)
      return 0;

   struct agx_d3dkmt_winsys_ext *self = d3dkmt_ws_ext(ws);
   const uint64_t vm_key = d3dkmt_ws_vm_key(ws);
   for (;;) {
      struct agx_d3dkmt_winsys_ext *target = NULL;
      uint64_t wait_fence = 0;

      AcquireSRWLockExclusive(&g_pending_unmap_lock);
      d3dkmt_pending_unmaps_reap_locked();
      for (uint32_t i = 0; i < g_pending_unmap_count; ++i) {
         const struct agx_d3dkmt_pending_unmap *e = &g_pending_unmaps[i];
         if (e->vm_key != vm_key || e->owner == self)
            continue;
         if (target == NULL) {
            target = e->owner;
            wait_fence = e->va_fence;
         } else if (target == e->owner && e->va_fence > wait_fence) {
            wait_fence = e->va_fence;
         }
      }
      if (target != NULL)
         AcquireSRWLockShared(&target->va_life_lock);
      ReleaseSRWLockExclusive(&g_pending_unmap_lock);

      if (target == NULL)
         return 0;

      int ret = d3dkmt_wait_fence_for(&target->base, AGX_PERF_WAIT_VA_UNMAP,
                                      target->base.va_fence,
                                      target->base.va_fence_cpu, wait_fence,
                                      AGX_D3DKMT_INFINITE);
      ReleaseSRWLockShared(&target->va_life_lock);
      if (ret != 0)
         return -1;
   }
}

static void
d3dkmt_destroy_allocation_now(
   struct agx_d3dkmt_winsys *ws,
   const struct agx_d3dkmt_allocation_record *record)
{
   const agx_kmt_handle list[1] = {record->allocation};
   struct agx_kmt_destroyallocation2 destroy = {
      .hDevice = ws->device,
      .hResource = record->resource,
      .phAllocationList = record->resource ? NULL : list,
      .AllocationCount = record->resource ? 0 : 1,
   };

   agx_kmt_status st = ws->fns.DestroyAllocation2(&destroy);
   AGX_PERF_INC(destroy_allocation);
   if (!AGX_KMT_SUCCESS(st))
      agx_d3dkmt_fail(st);
}

/* Reap fence-ordered deferred BO destructions whose va_fence UNMAP has
 * retired. When `drain_all` is true (OOM retry or device teardown), waits on
 * ws->va_fence until every queued allocation is destroyed and clears this
 * device's pending-unmap entries. Returns the number of allocations destroyed. */
static uint32_t
d3dkmt_deferred_reap(struct agx_d3dkmt_winsys *ws, bool drain_all)
{
   struct agx_d3dkmt_winsys_ext *ext = d3dkmt_ws_ext(ws);
   uint32_t total_reaped = 0;

   if (!drain_all &&
       __atomic_load_n(&ext->deferred_count_atomic, __ATOMIC_ACQUIRE) == 0)
      return 0;

   for (;;) {
      struct agx_d3dkmt_allocation_record batch[32];
      uint32_t n = 0;
      uint64_t wait_fence = 0;
      bool more_ready = false;

      simple_mtx_lock(&ext->deferred_destroy_lock);
      const uint64_t done =
         (ws->va_fence_cpu != NULL) ? *ws->va_fence_cpu : 0ull;
      while (ext->deferred_count > 0 && n < ARRAY_SIZE(batch)) {
         const struct agx_d3dkmt_deferred_destroy *head =
            &ext->deferred_destroys[ext->deferred_head];
         if (ws->va_fence == 0 ||
             (ws->va_fence_cpu != NULL && done >= head->va_fence)) {
            batch[n++] = head->record;
            if (ext->deferred_bytes >= head->record.size_bytes)
               ext->deferred_bytes -= head->record.size_bytes;
            else
               ext->deferred_bytes = 0;
            ext->deferred_head =
               (ext->deferred_head + 1u) % AGX_D3DKMT_DEFERRED_DESTROY_CAP;
            ext->deferred_count--;
         } else {
            if (drain_all) {
               uint32_t tail_idx =
                  (ext->deferred_head + ext->deferred_count - 1u) %
                  AGX_D3DKMT_DEFERRED_DESTROY_CAP;
               wait_fence = ext->deferred_destroys[tail_idx].va_fence;
            }
            break;
         }
      }
      if (!drain_all && n == ARRAY_SIZE(batch) && ext->deferred_count > 0) {
         const struct agx_d3dkmt_deferred_destroy *head =
            &ext->deferred_destroys[ext->deferred_head];
         if (ws->va_fence == 0 ||
             (ws->va_fence_cpu != NULL && done >= head->va_fence))
            more_ready = true;
      }
      __atomic_store_n(&ext->deferred_count_atomic, ext->deferred_count,
                       __ATOMIC_RELEASE);
      simple_mtx_unlock(&ext->deferred_destroy_lock);

      for (uint32_t i = 0; i < n; ++i) {
         d3dkmt_destroy_allocation_now(ws, &batch[i]);
         total_reaped++;
      }

      if (wait_fence != 0) {
         int wret = d3dkmt_wait_fence_for(ws, AGX_PERF_WAIT_VA_UNMAP,
                                          ws->va_fence, ws->va_fence_cpu,
                                          wait_fence, AGX_D3DKMT_INFINITE);
         if (wret != 0) {
            /* Device lost or fence unreadable: drain remaining records without
             * spinning so handles never leak on teardown or TDR. */
            for (;;) {
               uint32_t dn = 0;
               simple_mtx_lock(&ext->deferred_destroy_lock);
               while (ext->deferred_count > 0 && dn < ARRAY_SIZE(batch)) {
                  const struct agx_d3dkmt_allocation_record *rec =
                     &ext->deferred_destroys[ext->deferred_head].record;
                  batch[dn++] = *rec;
                  if (ext->deferred_bytes >= rec->size_bytes)
                     ext->deferred_bytes -= rec->size_bytes;
                  else
                     ext->deferred_bytes = 0;
                  ext->deferred_head = (ext->deferred_head + 1u) %
                                       AGX_D3DKMT_DEFERRED_DESTROY_CAP;
                  ext->deferred_count--;
               }
               __atomic_store_n(&ext->deferred_count_atomic,
                                ext->deferred_count, __ATOMIC_RELEASE);
               simple_mtx_unlock(&ext->deferred_destroy_lock);
               if (dn == 0)
                  break;
               for (uint32_t i = 0; i < dn; ++i) {
                  d3dkmt_destroy_allocation_now(ws, &batch[i]);
                  total_reaped++;
               }
            }
            break;
         }
         continue;
      }

      if (drain_all) {
         if (__atomic_load_n(&ext->deferred_count_atomic, __ATOMIC_ACQUIRE) == 0)
            break;
         continue;
      }
      if (!more_ready)
         break;
   }

   if (drain_all) {
      (void)d3dkmt_wait_pending_va(ws);
      d3dkmt_pending_unmaps_remove_owner(ext);
   }
   return total_reaped;
}

/* -------------------------------------------------------------------------
 * GEM_CREATE / GEM_CLOSE.
 * ------------------------------------------------------------------------- */
static void
d3dkmt_destroy_record_ex(struct agx_d3dkmt_winsys *ws,
                         const struct agx_d3dkmt_allocation_record *record,
                         bool was_bound)
{
   if (record == NULL ||
       (record->allocation == 0 && record->resource == 0))
      return;

   struct agx_d3dkmt_winsys_ext *ext = d3dkmt_ws_ext(ws);

   /* Non-blocking opportunistic reap of retired deferred destroys. */
   (void)d3dkmt_deferred_reap(ws, false);

   /* The outer D3D runtime owns same-process imports. This winsys owns only
    * the BO wrapper and GPUVA binding, so stop before DestroyAllocation2.
    * Do not Evict to balance MakeResident either: a BO is often freed after
    * the runtime destroyed the allocation, and dxgkrnl answers an Evict of a
    * dead handle by failing the whole device. Destruction drops residency.
    *
    * Because the runtime caller may invoke pfnDeallocateCb immediately after
    * agx_bo_unreference() returns, wait for any unretired UNMAP on this winsys
    * before returning so Rule A is strictly preserved for borrowed handles. */
   if (record->borrowed) {
      if (was_bound && ws->va_fence != 0) {
         const uint64_t want =
            __atomic_load_n(&ext->last_unmap_fence, __ATOMIC_ACQUIRE);
         if (want != 0 &&
             (ws->va_fence_cpu == NULL || *ws->va_fence_cpu < want)) {
            if (d3dkmt_wait_fence_for(ws, AGX_PERF_WAIT_VA_UNMAP, ws->va_fence,
                                      ws->va_fence_cpu, want,
                                      AGX_D3DKMT_INFINITE) != 0)
               agx_d3dkmt_mark_device_lost(ws, NULL);
         }
      }
      return;
   }

   /* Allocations destroyed on error paths before any UpdateGpuVirtualAddress
    * bind was issued need no va_fence wait. */
   if (!was_bound) {
      d3dkmt_destroy_allocation_now(ws, record);
      return;
   }

   /* Resource-backed / shared allocations (including Triton bridge tokens) and
    * teardown paths destroy synchronously after waiting for pending VA ops so
    * external owners and bridge resource counters stay strictly coherent. */
   if (record->resource != 0 || ws->va_fence == 0 ||
       ws->va_fence_cpu == NULL ||
       __atomic_load_n(&ext->va_closing, __ATOMIC_ACQUIRE) ||
       __atomic_load_n(&ws->device_lost, __ATOMIC_ACQUIRE)) {
      (void)d3dkmt_wait_pending_va(ws);
      d3dkmt_destroy_allocation_now(ws, record);
      return;
   }

   /* Private BO destruction fast path: enqueue onto the fence-ordered deferred
    * reclaim ring if ws->pending_va_fence has not yet retired, guaranteeing
    * zero synchronous ws->va_fence stalls on transient resource destruction
    * while preserving Rule A before DestroyAllocation2. */
   /* Cap total deferred-destroy bytes (32 MiB on <= 20 GiB Macs, 128 MiB on
    * larger systems) so 128 large destroyed buffers/textures cannot stay pinned
    * in KMD UmaLive/ShdBnd and starve the OS working set. */
   static uint64_t cached_deferred_cap = 0;
   uint64_t deferred_byte_cap =
      __atomic_load_n(&cached_deferred_cap, __ATOMIC_ACQUIRE);
   if (unlikely(deferred_byte_cap == 0)) {
      uint64_t total_ram_B = 0;
      deferred_byte_cap =
         (os_get_total_physical_memory(&total_ram_B) &&
          total_ram_B <= (20ull << 30))
            ? (32ull * 1024ull * 1024ull)
            : (128ull * 1024ull * 1024ull);
      __atomic_store_n(&cached_deferred_cap, deferred_byte_cap,
                       __ATOMIC_RELEASE);
   }

   for (unsigned attempt = 0; attempt < 4; ++attempt) {
      uint64_t wait_head_fence = 0;

      simple_mtx_lock(&ext->deferred_destroy_lock);
      /* Read pending_va_fence under deferred_destroy_lock so enqueued entries
       * are guaranteed monotonically non-decreasing in va_fence order. */
      const uint64_t need_fence =
         __atomic_load_n(&ws->pending_va_fence, __ATOMIC_ACQUIRE);
      if (need_fence == 0 || *ws->va_fence_cpu >= need_fence) {
         simple_mtx_unlock(&ext->deferred_destroy_lock);
         d3dkmt_destroy_allocation_now(ws, record);
         return;
      }
      if (ext->deferred_count < AGX_D3DKMT_DEFERRED_DESTROY_CAP &&
          (ext->deferred_count == 0 ||
           (record->size_bytes <= deferred_byte_cap &&
            ext->deferred_bytes <= deferred_byte_cap - record->size_bytes))) {
         const uint32_t tail = (ext->deferred_head + ext->deferred_count) %
                               AGX_D3DKMT_DEFERRED_DESTROY_CAP;
         ext->deferred_destroys[tail] = (struct agx_d3dkmt_deferred_destroy){
            .record = *record,
            .va_fence = need_fence,
         };
         ext->deferred_count++;
         ext->deferred_bytes += record->size_bytes;
         __atomic_store_n(&ext->deferred_count_atomic, ext->deferred_count,
                          __ATOMIC_RELEASE);
         simple_mtx_unlock(&ext->deferred_destroy_lock);
         return;
      }
      wait_head_fence = ext->deferred_destroys[ext->deferred_head].va_fence;
      simple_mtx_unlock(&ext->deferred_destroy_lock);

      /* Ring full or byte cap exceeded: wait for the oldest entry's fence and
       * reap retired entries immediately. */
      if (d3dkmt_wait_fence_for(ws, AGX_PERF_WAIT_VA_UNMAP, ws->va_fence,
                                ws->va_fence_cpu, wait_head_fence,
                                AGX_D3DKMT_INFINITE) != 0)
         break;
      (void)d3dkmt_deferred_reap(ws, false);
   }

   /* Fallback if wait failed (device lost): wait best-effort and destroy now. */
   (void)d3dkmt_wait_pending_va(ws);
   d3dkmt_destroy_allocation_now(ws, record);
}

static void
d3dkmt_destroy_record(struct agx_d3dkmt_winsys *ws,
                      const struct agx_d3dkmt_allocation_record *record)
{
   d3dkmt_destroy_record_ex(ws, record, false);
}

static bool
d3dkmt_make_resident_ex(struct agx_d3dkmt_winsys *ws,
                        agx_kmt_handle allocation, bool allow_async)
{
   if (!ws->policy.needs_residency)
      return true;

   const agx_kmt_handle list[1] = {allocation};
   struct agx_kmt_makeresident mr = {
      .hPagingQueue = ws->paging_queue,
      .NumAllocations = 1,
      .AllocationList = list,
   };

   agx_kmt_status st = ws->fns.MakeResident(&mr);
   AGX_PERF_INC(make_resident);
   if (!AGX_KMT_SUCCESS(st) && d3dkmt_deferred_reap(ws, true) > 0) {
      mr.PagingFenceValue = 0;
      mr.NumBytesToTrim = 0;
      st = ws->fns.MakeResident(&mr);
      AGX_PERF_INC(make_resident);
   }
   if (!AGX_KMT_SUCCESS(st)) {
      /* Loud on purpose, matching the UpdateGpuVirtualAddress diagnostic
       * below: MakeResident was the only kernel refusal on this path that
       * failed without naming itself, which cost a hardware cycle. A
       * 0xC000000D here for an allocation this winsys did not create is
       * dxgkrnl's per-device handle scoping, not a KMD or VidMm failure. */
      d3dkmt_log_flushed(
              "D3DKMTMakeResident failed status=0x%08x paging_queue=0x%08x "
              "allocation=0x%08x\n",
              (unsigned)st, (unsigned)ws->paging_queue,
              (unsigned)allocation);
      agx_d3dkmt_fail(st);
      return false;
   }

   /* Deferred residency: the GPU waits for the paging fence at the next
    * submit, a CPU map waits for it in d3dkmt_bo_mmap(). */
   if (allow_async && ws->async_residency && mr.PagingFenceValue != 0 &&
       *ws->paging_fence_cpu < mr.PagingFenceValue) {
      d3dkmt_atomic_max_u64(&ws->pending_paging_fence, mr.PagingFenceValue);
      return true;
   }

   return agx_d3dkmt_wait_paging(ws, mr.PagingFenceValue) == 0;
}

/* Imports and external opens keep the synchronous wait: those surfaces can
 * be touched by the runtime or another process outside this winsys. */
static bool
d3dkmt_make_resident(struct agx_d3dkmt_winsys *ws, agx_kmt_handle allocation)
{
   return d3dkmt_make_resident_ex(ws, allocation, false);
}

static bool
d3dkmt_ww_invalidate_wb_fallback(struct agx_d3dkmt_winsys *ws,
                                 agx_kmt_handle uapi_handle, size_t offset,
                                 size_t length, size_t bo_size);

static bool
d3dkmt_bo_try_reference(struct agx_bo *bo)
{
   int32_t cur = p_atomic_read(&bo->refcnt);
   while (cur > 0) {
      int32_t prev = p_atomic_cmpxchg(&bo->refcnt, cur, cur + 1);
      if (prev == cur)
         return true;
      cur = prev;
   }
   return false;
}

static bool
d3dkmt_bo_try_unreference_nonzero(struct agx_bo *bo)
{
   int32_t cur = p_atomic_read(&bo->refcnt);
   while (cur > 1) {
      int32_t prev = p_atomic_cmpxchg(&bo->refcnt, cur, cur - 1);
      if (prev == cur)
         return true;
      cur = prev;
   }
   return false;
}

static bool
d3dkmt_create_allocation(struct agx_d3dkmt_winsys *ws, uint64_t size,
                         enum agx_bo_flags flags,
                         enum agx_d3dkmt_external_memory_type external_type,
                         struct agx_d3dkmt_allocation_record *record)
{
   const uint64_t allocation_granularity = UINT64_C(0x10000);
   if (size == 0 || size > UINT64_MAX - (allocation_granularity - 1)) {
      errno = EINVAL;
      return false;
   }
   size = ALIGN_POT(size, allocation_granularity);

   /*
    * CONTRACT.md SS12.1: the private-data size is pinned, and treated as a
    * memory-safety property rather than a convenience, because the D3D
    * runtime does not validate what the UMD claims against what the kernel
    * reads. Assert the width; never infer it.
    */
   struct agxw_alloc_private priv = {
      .version = AGXW_ALLOC_PRIVATE_VERSION,
      .struct_size = sizeof(priv),
      .size = size,
      .flags = agx_d3dkmt_agxw_alloc_flags((uint32_t)flags),
      .align_log2 = 16,
   };
   static_assert(sizeof(priv) == AGXW_ALLOC_PRIVATE_SIZE,
                 "allocation private data width");

   struct agx_kmt_allocationinfo2 info = {
      .pPrivateDriverData = &priv,
      .PrivateDriverDataSize = sizeof(priv),
   };

   /* Honeykrisp has no resource/allocation split at this layer, so the
    * resource-level blob is absent -- explicitly legal (CONTRACT.md SS3.2). */
   const uint32_t base_create_flags =
      agx_d3dkmt_create_flags_external((uint32_t)flags, external_type);
   /* On hardware IO-coherent GPUs (ws->direct_wb_coherent, e.g. G15/G17/G18),
    * direct-mapped WB pages need no CPU cache maintenance and KMD sweeps any
    * Aperture-shadowed WB pages via AGXW_SUBMIT_SYNC_WB_SHADOWS without
    * per-page WriteWatch soft faults (which cost ~15% in dense compute
    * workloads such as Geekbench 7 Vulkan). Keep native WriteWatch active on
    * non-IO-coherent GPUs (G13/G14) and on large (>= 1 MiB) WC buffers. */
   bool want_ww =
      ws->dev != NULL && ws->dev->primary_write_contract &&
      !agxw_bridge_is_sentinel(ws->device) &&
      !((flags & AGX_BO_WRITEBACK) != 0 && ws->direct_wb_coherent) &&
      agx_d3dkmt_bo_wants_write_watch(size, (uint32_t)flags, external_type);
   struct agx_kmt_createallocation create = {
      .hDevice = ws->device,
      .NumAllocations = 1,
      .pAllocationInfo2 = &info,
      .Flags = base_create_flags |
               (want_ww ? AGX_KMT_CREATEALLOC_WRITEWATCH : 0u),
   };

   /* Reclaim any already-retired deferred BO destroys before asking VidMm for
    * fresh backing; under memory pressure, drain all pending deferred destroys
    * and retry CreateAllocation2 once (never retrying a consumed bridge
    * resource handoff). */
   (void)d3dkmt_deferred_reap(ws, false);

   agx_kmt_status st = ws->fns.CreateAllocation2(&create);
   if (!AGX_KMT_SUCCESS(st) && want_ww) {
      want_ww = false;
      info.hAllocation = 0;
      create.hResource = 0;
      create.hGlobalShare = 0;
      create.Flags = base_create_flags;
      st = ws->fns.CreateAllocation2(&create);
   }
   AGX_PERF_INC(create_allocation);
   if (!AGX_KMT_SUCCESS(st) &&
       (external_type == AGX_D3DKMT_EXTERNAL_MEMORY_NONE ||
        !agxw_bridge_is_sentinel(ws->device)) &&
       d3dkmt_deferred_reap(ws, true) > 0) {
      info.hAllocation = 0;
      create.hResource = 0;
      create.hGlobalShare = 0;
      st = ws->fns.CreateAllocation2(&create);
      AGX_PERF_INC(create_allocation);
   }
   if (!AGX_KMT_SUCCESS(st)) {
      d3dkmt_log_flushed(
         "D3DKMTCreateAllocation2 fail: st=0x%08x size=0x%llx bo_flags=0x%x "
         "priv_flags=0x%x ext=%d create_flags=0x%x\n",
         (unsigned)st, (unsigned long long)size, (unsigned)flags,
         (unsigned)priv.flags, (int)external_type, (unsigned)create.Flags);
      agx_d3dkmt_fail(st);
      return false;
   }

   *record = (struct agx_d3dkmt_allocation_record){
      .allocation = info.hAllocation,
      .resource = create.hResource,
      .global_share = create.hGlobalShare,
      .external_type = external_type,
      .cpu_mapping_forbidden = (priv.flags & AGXW_ALLOC_NO_CPU_MAP) != 0,
      .write_watch = want_ww,
      .wb_initial_cleaned = false,
      .size_bytes = size,
   };

   bool expected_resource =
      external_type != AGX_D3DKMT_EXTERNAL_MEMORY_NONE;
   bool expected_global =
      external_type == AGX_D3DKMT_EXTERNAL_MEMORY_OPAQUE_WIN32_KMT;
   /* Bridge-mode export degrade (degraded-create tolerance): an exportable
    * create with NO Triton resource handoff pending is converted by the
    * bridge into a plain VM-private allocation rather than refused
    * (0.1.339: 475x REFUSED no-handoff was every compositor allocation
    * failure). The record is then legitimately resourceless; accept it and
    * drop the external type so a later export attempt fails cleanly at
    * bo_export (record.resource == 0) instead of here. Non-bridge builds
    * keep the strict shape check. */
   if (agxw_bridge_is_sentinel(ws->device) && expected_resource &&
       record->allocation != 0 && record->resource == 0 &&
       record->global_share == 0) {
      record->external_type = AGX_D3DKMT_EXTERNAL_MEMORY_NONE;
      expected_resource = false;
      expected_global = false;
   }
   if (record->allocation == 0 || (!!record->resource != expected_resource) ||
       (!!record->global_share != expected_global)) {
      d3dkmt_log_flushed(
         "D3DKMTCreateAllocation2 shape fail: size=0x%llx ext=%d alloc=0x%08x "
         "res=0x%08x(want=%d) global=0x%08x(want=%d) dev=0x%08x\n",
         (unsigned long long)size, (int)external_type,
         (unsigned)record->allocation, (unsigned)record->resource,
         expected_resource ? 1 : 0, (unsigned)record->global_share,
         expected_global ? 1 : 0, (unsigned)ws->device);
      errno = EIO;
      d3dkmt_destroy_record(ws, record);
      memset(record, 0, sizeof(*record));
      return false;
   }

   const bool wb_mappable =
      (flags & AGX_BO_WRITEBACK) != 0 &&
      (flags & (AGX_BO_PRIMARY | AGX_BO_NO_CPU_MAP)) == 0;
   const bool need_wb_init_clean =
      wb_mappable && !ws->direct_wb_coherent &&
      ws->fns.InvalidateCache != NULL && size <= SIZE_MAX;

   /* Private allocations only: an exportable one can be opened elsewhere
    * before this process submits anything. Also wait synchronously when we
    * are about to clean newly allocated OS-zeroed WB pages to PoC before GPU
    * VA bind / BO publication. */
   if (!d3dkmt_make_resident_ex(ws, record->allocation,
                                external_type ==
                                   AGX_D3DKMT_EXTERNAL_MEMORY_NONE &&
                                !need_wb_init_clean)) {
      d3dkmt_destroy_record(ws, record);
      memset(record, 0, sizeof(*record));
      return false;
   }

   if (wb_mappable && ws->direct_wb_coherent) {
      /* On hardware IO-coherent chips (G15/G17/G18), OS-zeroed direct WB pages
       * are already coherent with the GPU: skip initial D3DKMTInvalidateCache
       * while keeping WriteWatch registration enabled in d3dkmt_bo_mmap(). */
      record->wb_initial_cleaned = true;
   } else if (need_wb_init_clean) {
      /* AppleAgxWddm's direct paging path (AGXW_LEAF_TRANSACTION_DIRECT) does
       * not clean newly allocated OS-zeroed MmCached pages to PoC on create or
       * map. Clean+invalidate the fresh allocation once here, BEFORE GPU VA
       * bind / BO publication, so:
       *  1. No unmapped or lazily-mapped WB BO can ever carry stale OS-zeroed
       *     dirty CPU cache lines over later GPU writes (no TOCTOU race
       *     against concurrent submits).
       *  2. d3dkmt_bo_mmap() can safely ResetWriteWatch() on WB WriteWatch
       *     allocations without issuing DC CIVAC after GPU work may already
       *     have targeted the BO. */
      if (d3dkmt_ww_invalidate_wb_fallback(ws, record->allocation, 0u,
                                           (size_t)size, (size_t)size)) {
         record->wb_initial_cleaned = true;
      } else {
         static bool logged_init_clean_fail = false;
         if (!logged_init_clean_fail) {
            logged_init_clean_fail = true;
            d3dkmt_log_flushed(
               "agxw-v6: initial WB InvalidateCache failed alloc=0x%08x size=0x%llx\n",
               (unsigned)record->allocation, (unsigned long long)size);
         }
      }
   }

   return true;
}

static struct agx_bo *
d3dkmt_adopt_allocation(
   struct agx_device *dev, size_t size, size_t align, enum agx_bo_flags flags,
   const struct agx_d3dkmt_allocation_record *record, struct agx_va *va)
{
   struct agx_d3dkmt_winsys *ws = agx_d3dkmt_ws(dev);
   struct agx_d3dkmt_allocation_record rec = *record;
   struct agx_bo *bo;

   rec.is_primary = (flags & AGX_BO_PRIMARY) != 0;

   simple_mtx_lock(&ws->lock);
   uint32_t handle = agx_d3dkmt_pool_alloc_record(&ws->pool, &rec);
   if (handle != 0 && rec.is_primary)
      __atomic_add_fetch(&ws->primary_bo_count, 1u, __ATOMIC_RELEASE);
   simple_mtx_unlock(&ws->lock);

   if (handle == 0) {
      d3dkmt_destroy_record(ws, record);
      agx_va_free(dev, va, false);
      return NULL;
   }

   simple_mtx_lock(&dev->bo_map_lock);
   bo = agx_lookup_bo(dev, handle);
   agx_include_bo_handle(dev, handle);
   simple_mtx_unlock(&dev->bo_map_lock);

   /* util_sparse_array_get grows its node tree on demand and returns NULL on
    * allocation failure; release builds compile the zero-slot assert out, so
    * without this guard the field writes below would be the process's first
    * dereference of NULL (adopt-null-bo hardening). Fail cleanly instead. */
   if (bo == NULL) {
      simple_mtx_lock(&ws->lock);
      struct agx_d3dkmt_allocation_record released;
      bool found =
         agx_d3dkmt_pool_release_record(&ws->pool, handle, &released);
      if (found && released.is_primary)
         __atomic_sub_fetch(&ws->primary_bo_count, 1u, __ATOMIC_RELEASE);
      simple_mtx_unlock(&ws->lock);
      if (found)
         d3dkmt_destroy_record(ws, &released);
      agx_va_free(dev, va, false);
      d3dkmt_log_flushed("d3dkmt_adopt_allocation: BO map slot unavailable\n");
      return NULL;
   }

   assert(!memcmp(bo, &((struct agx_bo){}), sizeof(*bo)));
   if (record->cpu_mapping_forbidden)
      flags |= AGX_BO_NO_CPU_MAP;
   bo->dev = dev;
   bo->size = size;
   bo->align = align;
   bo->flags = flags;
   bo->handle = handle;
   bo->uapi_handle = record->allocation;
   bo->prime_fd = -1;
   if ((flags & AGX_BO_WRITEBACK) != 0 &&
       (flags & (AGX_BO_PRIMARY | AGX_BO_NO_CPU_MAP)) == 0 &&
       (!record->wb_initial_cleaned ||
        (flags & (AGX_BO_SHARED | AGX_BO_SHAREABLE |
                  AGX_BO_EXTERNAL_CPU_MAP)) != 0))
      bo->d3dkmt_wb_cpu_dirty = true;

   /* Separate GPU read-only BOs (command streams, descriptors, rodata) into the
    * bottom-up AGX_VA_LOW end of main_heap so they can never reuse a recently
    * freed writable BO's VA while another queue has a conservative write-set in
    * flight in VidSch. */
   enum agx_va_flags va_flags =
      (flags & AGX_BO_LOW_VA) ? AGX_VA_USC :
      ((flags & AGX_BO_READONLY) ? AGX_VA_LOW : 0);
   bo->va = va ?: agx_va_alloc(dev, size, bo->align, va_flags, 0);
   if (!bo->va) {
      d3dkmt_log_flushed("Failed to allocate BO VMA\n");
      agx_bo_free(dev, bo);
      return NULL;
   }

   uint32_t bind = DRM_ASAHI_BIND_READ;
   if (!(flags & AGX_BO_READONLY))
      bind |= DRM_ASAHI_BIND_WRITE;

   if (agx_bo_bind(dev, bo, bo->va->addr, bo->size, 0, bind)) {
      agx_bo_free(dev, bo);
      return NULL;
   }

   __atomic_add_fetch(&dev->bo_table_gen, 1u, __ATOMIC_RELEASE);
   return bo;
}

/*
 * Clone of agx_bo_alloc()/win_bo_alloc() with GEM_CREATE replaced by
 * D3DKMTCreateAllocation2. The handle split is the only structural change:
 * bo->handle stays a dense index into dev->bo_map (see agx_d3dkmt_core.h),
 * bo->uapi_handle carries the D3DKMT allocation handle that every kernel-
 * facing call site already passes.
 */
static int d3dkmt_query_allocation(struct agx_d3dkmt_winsys *ws,
                                   agx_kmt_handle allocation,
                                   struct agx_d3dkmt_allocation_info *info);

/* Normalize BO creation flags before BO-cache lookup and allocation so cached
 * BOs match caller queries instead of missing 100% on AGX_BO_EXEC pools.
 * On 42-bit unified AGX3+ adapters (gpu_generation >= 15), KMD Local Segment 2
 * maps non-primary UMD BOs write-combined anyway, so keeping EXEC
 * write-combined avoids unnecessary D3DKMTInvalidateCache syscalls on both
 * Local Segment 2 and aperture fallback. */
static inline bool
agx_d3dkmt_identity_is_unified_v6(const struct agxw_adapter_identity *id)
{
   return id != NULL &&
          id->gpu_generation >= 13u &&
          id->submit_private_max_version >= AGXW_AGREE_SUBMIT_VERSION;
}

static enum agx_bo_flags
d3dkmt_bo_normalize_flags(struct agx_device *dev, enum agx_bo_flags flags)
{
   if (dev != NULL &&
       (dev->params.gpu_generation >= 15u || dev->primary_write_contract))
      return flags;
   return (enum agx_bo_flags)agx_d3dkmt_cpu_visible_flags((uint32_t)flags);
}

static struct agx_bo *
d3dkmt_bo_alloc(struct agx_device *dev, size_t size, size_t align,
                enum agx_bo_flags flags, struct agx_va *va)
{
   struct agx_d3dkmt_winsys *ws = agx_d3dkmt_ws(dev);

   /* executable implies low va */
   assert(!(flags & AGX_BO_EXEC) || (flags & AGX_BO_LOW_VA));
   flags = d3dkmt_bo_normalize_flags(dev, flags);

   struct agx_d3dkmt_allocation_record record;
   enum agx_d3dkmt_external_memory_type external_type =
      (flags & AGX_BO_SHAREABLE)
         ? AGX_D3DKMT_EXTERNAL_MEMORY_OPAQUE_WIN32
         : AGX_D3DKMT_EXTERNAL_MEMORY_NONE;
   if (!d3dkmt_create_allocation(ws, size, flags,
                                 external_type, &record)) {
      d3dkmt_log_flushed("D3DKMTCreateAllocation2 failed\n");
      agx_va_free(dev, va, false);
      return NULL;
   }

   if (external_type != AGX_D3DKMT_EXTERNAL_MEMORY_NONE) {
      struct agx_d3dkmt_allocation_info kmd;
      if (d3dkmt_query_allocation(ws, record.allocation, &kmd) == 0) {
         if (kmd.flags & (AGXW_ALLOC_PRIMARY | AGXW_ALLOC_DIRECT_SCANOUT))
            flags |= AGX_BO_PRIMARY;
         if (kmd.flags & AGXW_ALLOC_NO_CPU_MAP) {
            record.cpu_mapping_forbidden = true;
            flags |= AGX_BO_NO_CPU_MAP;
         }
      }
   }

   struct agx_bo *bo =
      d3dkmt_adopt_allocation(dev, size, align, flags, &record, va);
   return bo;
}

/*
 * GEM_CLOSE. Takes the DENSE handle, because agx_bo_free() memsets struct
 * agx_bo to zero before calling this (agx_device.c:100-105, deliberately, to
 * avoid a lookup race) -- so bo->uapi_handle is already gone and the pool is
 * the only remaining way to recover the D3DKMT handle.
 */
static void
d3dkmt_bo_free(struct agx_device *dev, uint32_t handle)
{
   struct agx_d3dkmt_winsys *ws = agx_d3dkmt_ws(dev);

   if (__atomic_load_n(&ws->ww_active_count, __ATOMIC_ACQUIRE) != 0u) {
      simple_mtx_lock(&ws->ww_lock);
      for (uint32_t i = 0; i < ws->ww_count; ++i) {
         if (ws->ww_entries[i].handle == handle) {
            ws->ww_entries[i] = ws->ww_entries[ws->ww_count - 1u];
            ws->ww_count--;
            __atomic_store_n(&ws->ww_active_count, ws->ww_count,
                             __ATOMIC_RELEASE);
            break;
         }
      }
      simple_mtx_unlock(&ws->ww_lock);
   }

   simple_mtx_lock(&ws->lock);
   struct agx_d3dkmt_allocation_record record;
   bool found = agx_d3dkmt_pool_release_record(&ws->pool, handle, &record);
   if (found && record.is_primary)
      __atomic_sub_fetch(&ws->primary_bo_count, 1u, __ATOMIC_RELEASE);
   simple_mtx_unlock(&ws->lock);
   __atomic_add_fetch(&dev->bo_table_gen, 1u, __ATOMIC_RELEASE);

   if (!found)
      return;

   d3dkmt_destroy_record_ex(ws, &record, true);
}

/* A shared resource opened here may have been created by the outer D3D
 * runtime (pfnAllocateCb with an hResource) or by the OS as a standard
 * allocation. Both attach blobs Honeykrisp never consumes: the runtime's
 * resource metadata and the UMD/KMD resource-level driver blob. They must be
 * received (dxgkrnl requires the open buffers to match the queried sizes
 * exactly) but carry no meaning here, so they are size-bounded and dropped.
 * The load-bearing validation stays the KMD's pinned 32-byte AGXW allocation
 * blob, checked in d3dkmt_external_open(). */
#define AGX_D3DKMT_FOREIGN_BLOB_MAX 4096u

static int d3dkmt_query_allocation(struct agx_d3dkmt_winsys *ws,
                                   agx_kmt_handle allocation,
                                   struct agx_d3dkmt_allocation_info *info);

struct agx_d3dkmt_external_sizes {
   uint32_t runtime_size;
   uint32_t resource_driver_size;
};

static bool
d3dkmt_external_query(struct agx_d3dkmt_winsys *ws, uintptr_t handle,
                      enum agx_d3dkmt_external_memory_type external_type,
                      struct agx_d3dkmt_external_sizes *sizes)
{
   uint32_t runtime_size = 0;
   uint32_t total_driver_size = 0;
   uint32_t resource_driver_size = 0;
   uint32_t allocation_count = 0;
   agx_kmt_status st;

   if (external_type == AGX_D3DKMT_EXTERNAL_MEMORY_OPAQUE_WIN32) {
      if (handle == 0)
         return false;
      struct agx_kmt_queryresourceinfofromnthandle query = {
         .hDevice = ws->device,
         .hNtHandle = (void *)handle,
      };
      st = ws->fns.QueryResourceInfoFromNtHandle(&query);
      runtime_size = query.PrivateRuntimeDataSize;
      total_driver_size = query.TotalPrivateDriverDataSize;
      resource_driver_size = query.ResourcePrivateDriverDataSize;
      allocation_count = query.NumAllocations;
   } else if (external_type ==
              AGX_D3DKMT_EXTERNAL_MEMORY_OPAQUE_WIN32_KMT) {
      if (handle == 0 || handle > UINT32_MAX)
         return false;
      struct agx_kmt_queryresourceinfo query = {
         .hDevice = ws->device,
         .hGlobalShare = (agx_kmt_handle)handle,
      };
      st = ws->fns.QueryResourceInfo(&query);
      runtime_size = query.PrivateRuntimeDataSize;
      total_driver_size = query.TotalPrivateDriverDataSize;
      resource_driver_size = query.ResourcePrivateDriverDataSize;
      allocation_count = query.NumAllocations;
   } else {
      errno = EINVAL;
      return false;
   }

   if (!AGX_KMT_SUCCESS(st)) {
      agx_d3dkmt_fail(st);
      return false;
   }

   /* This miniport's source-pinned contract is one allocation per resource
    * carrying exactly one AGXW allocation blob. Runtime and resource-level
    * blobs are tolerated within a hard bound so that D3D-runtime-created and
    * standard-allocation shared resources can be adopted; their content is
    * never interpreted. Refuse anything else before supplying output buffers
    * to OpenResource. */
   if (allocation_count != AGXW_MAX_ALLOCATIONS_PER_RESOURCE ||
       runtime_size > AGX_D3DKMT_FOREIGN_BLOB_MAX ||
       resource_driver_size > AGX_D3DKMT_FOREIGN_BLOB_MAX ||
       total_driver_size != AGXW_ALLOC_PRIVATE_SIZE) {
      errno = EINVAL;
      return false;
   }

   sizes->runtime_size = runtime_size;
   sizes->resource_driver_size = resource_driver_size;
   return true;
}

static bool
d3dkmt_external_open(
   struct agx_d3dkmt_winsys *ws, uintptr_t handle,
   enum agx_d3dkmt_external_memory_type external_type,
   struct agx_d3dkmt_allocation_record *record,
   struct agxw_alloc_private *private_data)
{
   struct agx_d3dkmt_external_sizes sizes = {0};
   if (!d3dkmt_external_query(ws, handle, external_type, &sizes))
      return false;

   uint8_t total_driver_data[AGXW_ALLOC_PRIVATE_SIZE] = {0};
   struct agx_kmt_openallocationinfo2 info = {0};
   agx_kmt_handle resource = 0;
   agx_kmt_status st;

   /* dxgkrnl refuses an open whose receive buffers do not match the queried
    * blob sizes, so the foreign blobs are received into bounded scratch and
    * then discarded unread. Heap, not stack: this runs inside
    * vkAllocateMemory, and DWM is known to call in on threads whose stacks
    * cannot take multi-KiB frames (see 0054-heap-agx-parallel-copy-context).
    */
   uint8_t *foreign_blobs = NULL;
   if (sizes.runtime_size > 0 || sizes.resource_driver_size > 0) {
      foreign_blobs = calloc(
         1, (size_t)sizes.runtime_size + sizes.resource_driver_size);
      if (foreign_blobs == NULL) {
         errno = ENOMEM;
         return false;
      }
   }
   void *runtime_buf = sizes.runtime_size ? foreign_blobs : NULL;
   void *resource_buf =
      sizes.resource_driver_size ? foreign_blobs + sizes.runtime_size : NULL;

   if (external_type == AGX_D3DKMT_EXTERNAL_MEMORY_OPAQUE_WIN32) {
      struct agx_kmt_openresourcefromnthandle open = {
         .hDevice = ws->device,
         .hNtHandle = (void *)handle,
         .NumAllocations = AGXW_MAX_ALLOCATIONS_PER_RESOURCE,
         .pOpenAllocationInfo2 = &info,
         .PrivateRuntimeDataSize = sizes.runtime_size,
         .pPrivateRuntimeData = runtime_buf,
         .ResourcePrivateDriverDataSize = sizes.resource_driver_size,
         .pResourcePrivateDriverData = resource_buf,
         .TotalPrivateDriverDataBufferSize = sizeof(total_driver_data),
         .pTotalPrivateDriverDataBuffer = total_driver_data,
      };
      st = ws->fns.OpenResourceFromNtHandle(&open);
      resource = open.hResource;
      if (AGX_KMT_SUCCESS(st) &&
          (open.hKeyedMutex != 0 || open.hSyncObject != 0)) {
         errno = ENOTSUP;
         st = (agx_kmt_status)0xc00000bbu; /* STATUS_NOT_SUPPORTED */
      }
   } else {
      struct agx_kmt_openresource open = {
         .hDevice = ws->device,
         .hGlobalShare = (agx_kmt_handle)handle,
         .NumAllocations = AGXW_MAX_ALLOCATIONS_PER_RESOURCE,
         .pOpenAllocationInfo2 = &info,
         .pPrivateRuntimeData = runtime_buf,
         .PrivateRuntimeDataSize = sizes.runtime_size,
         .pResourcePrivateDriverData = resource_buf,
         .ResourcePrivateDriverDataSize = sizes.resource_driver_size,
         .pTotalPrivateDriverDataBuffer = total_driver_data,
         .TotalPrivateDriverDataBufferSize = sizeof(total_driver_data),
      };
      st = ws->fns.OpenResource(&open);
      resource = open.hResource;
   }

   free(foreign_blobs);

   if (!AGX_KMT_SUCCESS(st)) {
      d3dkmt_log_flushed(
              "D3DKMT external open failed status=0x%08x type=%d "
              "runtime_size=%u resource_driver_size=%u\n",
              (unsigned)st, (int)external_type, sizes.runtime_size,
              sizes.resource_driver_size);
      if (resource != 0) {
         const struct agx_d3dkmt_allocation_record opened = {
            .allocation = info.hAllocation,
            .resource = resource,
         };
         d3dkmt_destroy_record(ws, &opened);
      }
      agx_d3dkmt_fail(st);
      return false;
   }

   const uintptr_t data_begin = (uintptr_t)total_driver_data;
   const uintptr_t data_end = data_begin + sizeof(total_driver_data);
   const uintptr_t private_begin = (uintptr_t)info.pPrivateDriverData;
   if (resource == 0 || info.hAllocation == 0 ||
       info.PrivateDriverDataSize != AGXW_ALLOC_PRIVATE_SIZE ||
       private_begin < data_begin || private_begin > data_end ||
       AGXW_ALLOC_PRIVATE_SIZE > data_end - private_begin) {
      errno = EINVAL;
      const struct agx_d3dkmt_allocation_record opened = {
         .allocation = info.hAllocation,
         .resource = resource,
      };
      d3dkmt_destroy_record(ws, &opened);
      return false;
   }

   memcpy(private_data, info.pPrivateDriverData, sizeof(*private_data));
   if (agxw_alloc_private_validate(private_data, sizeof(*private_data)) != 0 ||
       !(private_data->flags & AGXW_ALLOC_SHAREABLE) ||
       (private_data->flags & AGXW_ALLOC_VM_PRIVATE) ||
       private_data->size == 0 ||
       private_data->size > SIZE_MAX - (AIL_PAGESIZE - 1)) {
      errno = EINVAL;
      const struct agx_d3dkmt_allocation_record opened = {
         .allocation = info.hAllocation,
         .resource = resource,
      };
      d3dkmt_destroy_record(ws, &opened);
      return false;
   }

   *record = (struct agx_d3dkmt_allocation_record){
      .allocation = info.hAllocation,
      .resource = resource,
      .global_share =
         external_type == AGX_D3DKMT_EXTERNAL_MEMORY_OPAQUE_WIN32_KMT
            ? (agx_kmt_handle)handle
            : 0,
      .external_type = external_type,
   };

   if (!d3dkmt_make_resident(ws, record->allocation)) {
      d3dkmt_destroy_record(ws, record);
      memset(record, 0, sizeof(*record));
      return false;
   }

   return true;
}

struct agx_bo *
agx_d3dkmt_bo_create_external(
   struct agx_device *dev, size_t size, unsigned align,
   enum agx_bo_flags flags,
   enum agx_d3dkmt_external_memory_type external_type, const char *label)
{
   if (external_type == AGX_D3DKMT_EXTERNAL_MEMORY_NONE ||
       external_type > AGX_D3DKMT_EXTERNAL_MEMORY_OPAQUE_WIN32_KMT ||
       size == 0 || size > SIZE_MAX - (AIL_PAGESIZE - 1)) {
      errno = EINVAL;
      return NULL;
   }

   size = ALIGN_POT(size, AIL_PAGESIZE);
   align = MAX2(align, AIL_PAGESIZE);
   flags |= AGX_BO_SHARED | AGX_BO_SHAREABLE;
   flags = d3dkmt_bo_normalize_flags(dev, flags);

   struct agx_d3dkmt_winsys *ws = agx_d3dkmt_ws(dev);
   struct agx_d3dkmt_allocation_record record;
   if (!d3dkmt_create_allocation(ws, size, flags, external_type, &record))
      return NULL;

   {
      struct agx_d3dkmt_allocation_info kmd;
      if (d3dkmt_query_allocation(ws, record.allocation, &kmd) == 0) {
         if (kmd.flags & (AGXW_ALLOC_PRIMARY | AGXW_ALLOC_DIRECT_SCANOUT))
            flags |= AGX_BO_PRIMARY;
         if (kmd.flags & AGXW_ALLOC_NO_CPU_MAP) {
            record.cpu_mapping_forbidden = true;
            flags |= AGX_BO_NO_CPU_MAP;
         }
      }
   }

   struct agx_bo *bo =
      d3dkmt_adopt_allocation(dev, size, align, flags, &record, NULL);
   if (bo != NULL) {
      bo->label = label;
      p_atomic_set(&bo->refcnt, 1);
      __atomic_add_fetch(&dev->bo_table_gen, 1u, __ATOMIC_RELEASE);
   }
   return bo;
}

struct agx_bo *
agx_d3dkmt_bo_import_external(
   struct agx_device *dev, uintptr_t handle,
   enum agx_d3dkmt_external_memory_type external_type, const char *label)
{
   struct agx_d3dkmt_winsys *ws = agx_d3dkmt_ws(dev);
   struct agx_d3dkmt_allocation_record record;
   struct agxw_alloc_private private_data;
   if (!d3dkmt_external_open(ws, handle, external_type, &record,
                             &private_data))
      return NULL;

   enum agx_bo_flags flags = AGX_BO_SHARED | AGX_BO_SHAREABLE;
   if (private_data.flags & AGXW_ALLOC_WRITEBACK)
      flags |= AGX_BO_WRITEBACK;

   /* private_data.size is the sharer's claim. Size the BO, its CPU lock and
    * its GPU VA only from a claim the KMD's own allocation confirms. */
   struct agx_d3dkmt_allocation_info kmd;
   uint64_t checked_size = 0;
   if (d3dkmt_query_allocation(ws, record.allocation, &kmd) != 0 ||
       agx_d3dkmt_import_size(&private_data, &kmd, record.allocation,
                              &checked_size) != AGX_D3DKMT_OK ||
       checked_size > SIZE_MAX) {
      d3dkmt_log_flushed(
              "D3DKMT import refused: allocation=0x%08x claimed=%llu "
              "kmd_requested=%llu kmd_size=%llu\n",
              (unsigned)record.allocation,
              (unsigned long long)private_data.size,
              (unsigned long long)kmd.requested_size,
              (unsigned long long)kmd.allocation_size);
      d3dkmt_destroy_record(ws, &record);
      errno = EINVAL;
      return NULL;
   }
   const size_t size = (size_t)checked_size;
   record.cpu_mapping_forbidden =
      (kmd.flags & AGXW_ALLOC_NO_CPU_MAP) != 0;
   if (kmd.flags & AGXW_ALLOC_NO_CPU_MAP)
      flags |= AGX_BO_NO_CPU_MAP;
   if (kmd.flags & (AGXW_ALLOC_PRIMARY | AGXW_ALLOC_DIRECT_SCANOUT))
      flags |= AGX_BO_PRIMARY;

   struct agx_bo *bo =
      d3dkmt_adopt_allocation(dev, size, AIL_PAGESIZE, flags, &record, NULL);
   if (bo != NULL) {
      bo->d3dkmt_kmd_explicit_sync =
         (kmd.flags & AGXW_ALLOC_EXPLICIT_CPU_SYNC) != 0;
      bo->label = label;
      p_atomic_set(&bo->refcnt, 1);
      __atomic_add_fetch(&dev->bo_table_gen, 1u, __ATOMIC_RELEASE);
   }
   return bo;
}

struct agx_bo *
agx_d3dkmt_bo_import_local_known(struct agx_device *dev,
                                 agx_kmt_handle allocation, size_t size,
                                 uint32_t kmd_flags, const char *label)
{
   if (allocation == 0 || size == 0 ||
       size > SIZE_MAX - (AIL_PAGESIZE - 1)) {
      errno = EINVAL;
      return NULL;
   }

   struct agx_d3dkmt_winsys *ws = agx_d3dkmt_ws(dev);
   struct agx_d3dkmt_allocation_record record = {
      .allocation = allocation,
      .external_type = AGX_D3DKMT_EXTERNAL_MEMORY_OPAQUE_WIN32_KMT,
      .borrowed = true,
      .cpu_mapping_forbidden = (kmd_flags & AGXW_ALLOC_NO_CPU_MAP) != 0,
   };

   if (!d3dkmt_make_resident(ws, allocation)) {
      d3dkmt_log_flushed(
              "borrowed local known import: MakeResident refused "
              "allocation=0x%08x errno=%d\n",
              (unsigned)allocation, errno);
      return NULL;
   }

   enum agx_bo_flags flags = AGX_BO_NO_CACHE;
   if (kmd_flags & (AGXW_ALLOC_SHAREABLE | AGXW_ALLOC_PRIMARY |
                    AGXW_ALLOC_DIRECT_SCANOUT)) {
      flags |= AGX_BO_SHARED;
   } else if ((kmd_flags & AGXW_ALLOC_NO_CPU_MAP) == 0) {
      flags |= AGX_BO_SHARED;
   }
   if (kmd_flags & AGXW_ALLOC_SHAREABLE)
      flags |= AGX_BO_SHAREABLE;
   if (kmd_flags & AGXW_ALLOC_WRITEBACK)
      flags |= AGX_BO_WRITEBACK;
   if (kmd_flags & AGXW_ALLOC_NO_CPU_MAP)
      flags |= AGX_BO_NO_CPU_MAP;
   if (kmd_flags & (AGXW_ALLOC_PRIMARY | AGXW_ALLOC_DIRECT_SCANOUT))
      flags |= AGX_BO_PRIMARY;
   struct agx_bo *bo = d3dkmt_adopt_allocation(
      dev, size, AIL_PAGESIZE, flags, &record, NULL);
   if (bo == NULL) {
      d3dkmt_log_flushed(
              "borrowed local known import: adopt/bind failed for "
              "allocation=0x%08x errno=%d\n",
              (unsigned)allocation, errno);
   }
   if (bo != NULL) {
      bo->d3dkmt_kmd_explicit_sync =
         (kmd_flags & AGXW_ALLOC_EXPLICIT_CPU_SYNC) != 0;
      bo->label = label;
      p_atomic_set(&bo->refcnt, 1);
      __atomic_add_fetch(&dev->bo_table_gen, 1u, __ATOMIC_RELEASE);
   }
   return bo;
}

struct agx_bo *
agx_d3dkmt_bo_import_local(struct agx_device *dev,
                           agx_kmt_handle allocation, size_t size,
                           const char *label)
{
   if (allocation == 0 || size == 0 ||
       size > SIZE_MAX - (AIL_PAGESIZE - 1)) {
      errno = EINVAL;
      return NULL;
   }

   struct agx_d3dkmt_winsys *ws = agx_d3dkmt_ws(dev);
   struct agx_d3dkmt_allocation_record record = {
      .allocation = allocation,
      .external_type = AGX_D3DKMT_EXTERNAL_MEMORY_OPAQUE_WIN32_KMT,
      .borrowed = true,
   };

   /* The only size claim here is the application's allocationSize for a
    * foreign allocation. It must fit inside what the KMD allocated. */
   struct agx_d3dkmt_allocation_info kmd;
   uint64_t checked_size = 0;
   if (d3dkmt_query_allocation(ws, allocation, &kmd) != 0 ||
       agx_d3dkmt_borrowed_import_size(size, &kmd, allocation,
                                       &checked_size) != AGX_D3DKMT_OK ||
       checked_size > SIZE_MAX) {
      d3dkmt_log_flushed(
              "borrowed local import refused: allocation=0x%08x claimed=%zu "
              "kmd_size=%llu\n",
              (unsigned)allocation, size,
              (unsigned long long)kmd.allocation_size);
      errno = EINVAL;
      return NULL;
   }
   size = (size_t)checked_size;
   record.cpu_mapping_forbidden =
      (kmd.flags & AGXW_ALLOC_NO_CPU_MAP) != 0;

   if (!d3dkmt_make_resident(ws, allocation)) {
      d3dkmt_log_flushed(
              "borrowed local import: MakeResident refused foreign "
              "allocation=0x%08x errno=%d\n",
              (unsigned)allocation, errno);
      return NULL;
   }

   enum agx_bo_flags flags = AGX_BO_NO_CACHE;
   if (kmd.flags & (AGXW_ALLOC_SHAREABLE | AGXW_ALLOC_PRIMARY |
                    AGXW_ALLOC_DIRECT_SCANOUT)) {
      flags |= AGX_BO_SHARED;
   } else if ((kmd.flags & AGXW_ALLOC_NO_CPU_MAP) == 0) {
      flags |= AGX_BO_SHARED;
   }
   if (kmd.flags & AGXW_ALLOC_SHAREABLE)
      flags |= AGX_BO_SHAREABLE;
   if (kmd.flags & AGXW_ALLOC_WRITEBACK)
      flags |= AGX_BO_WRITEBACK;
   if (kmd.flags & AGXW_ALLOC_NO_CPU_MAP)
      flags |= AGX_BO_NO_CPU_MAP;
   if (kmd.flags & (AGXW_ALLOC_PRIMARY | AGXW_ALLOC_DIRECT_SCANOUT))
      flags |= AGX_BO_PRIMARY;
   struct agx_bo *bo = d3dkmt_adopt_allocation(
      dev, size, AIL_PAGESIZE, flags, &record, NULL);
   if (bo == NULL) {
      d3dkmt_log_flushed(
              "borrowed local import: adopt/bind failed for foreign "
              "allocation=0x%08x errno=%d\n",
              (unsigned)allocation, errno);
   }
   if (bo != NULL) {
      bo->d3dkmt_kmd_explicit_sync =
         (kmd.flags & AGXW_ALLOC_EXPLICIT_CPU_SYNC) != 0;
      bo->label = label;
      p_atomic_set(&bo->refcnt, 1);
      __atomic_add_fetch(&dev->bo_table_gen, 1u, __ATOMIC_RELEASE);
   }
   return bo;
}

int
agx_d3dkmt_bo_export_external(
   struct agx_device *dev, struct agx_bo *bo,
   enum agx_d3dkmt_external_memory_type external_type, uintptr_t *handle)
{
   if (bo == NULL || handle == NULL ||
       external_type == AGX_D3DKMT_EXTERNAL_MEMORY_NONE ||
       external_type > AGX_D3DKMT_EXTERNAL_MEMORY_OPAQUE_WIN32_KMT) {
      errno = EINVAL;
      return -1;
   }

   struct agx_d3dkmt_winsys *ws = agx_d3dkmt_ws(dev);
   struct agx_d3dkmt_allocation_record record;
   simple_mtx_lock(&ws->lock);
   bool found =
      agx_d3dkmt_pool_get_record(&ws->pool, bo->handle, &record);
   simple_mtx_unlock(&ws->lock);
   if (!found || record.allocation != bo->uapi_handle ||
       record.external_type != external_type || record.resource == 0) {
      errno = EINVAL;
      return -1;
   }

   if (external_type == AGX_D3DKMT_EXTERNAL_MEMORY_OPAQUE_WIN32_KMT) {
      if (record.global_share == 0) {
         errno = EINVAL;
         return -1;
      }
      simple_mtx_lock(&dev->bo_map_lock);
      if ((bo->flags & AGX_BO_SHARED) == 0) {
         bo->flags |= AGX_BO_SHARED;
         __atomic_add_fetch(&dev->bo_table_gen, 1u, __ATOMIC_RELEASE);
      }
      simple_mtx_unlock(&dev->bo_map_lock);
      /* Non-owning by Vulkan definition: return the stable identifier itself,
       * not a duplicated/closable kernel handle. */
      *handle = (uintptr_t)record.global_share;
      return 0;
   }

   OBJECT_ATTRIBUTES attributes;
   InitializeObjectAttributes(&attributes, NULL, 0, NULL, NULL);
   void *nt_handle = NULL;
   agx_kmt_status st = ws->fns.ShareObjects(
      1, &record.resource, &attributes,
      AGX_KMT_SHARED_ALLOCATION_ALL_ACCESS, &nt_handle);
   if (!AGX_KMT_SUCCESS(st) || nt_handle == NULL) {
      if (AGX_KMT_SUCCESS(st))
         errno = EIO;
      else
         agx_d3dkmt_fail(st);
      return -1;
   }

   simple_mtx_lock(&dev->bo_map_lock);
   if ((bo->flags & AGX_BO_SHARED) == 0) {
      bo->flags |= AGX_BO_SHARED;
      __atomic_add_fetch(&dev->bo_table_gen, 1u, __ATOMIC_RELEASE);
   }
   simple_mtx_unlock(&dev->bo_map_lock);

   /* The caller owns this NT handle and closes it. The BO retains no copy. */
   *handle = (uintptr_t)nt_handle;
   return 0;
}

/* -------------------------------------------------------------------------
 * VM_BIND.
 * ------------------------------------------------------------------------- */

/*
 * This path runs only for an invariant that would otherwise cross into VidMm
 * and can bugcheck the machine.  Emit the same bounded record to stderr and
 * OutputDebugString, then best-effort append the first failure in a process
 * to ProgramData.  The file is intentionally fixed and append-only so a DWM
 * failure remains inspectable after that process is restarted.
 */
static void
d3dkmt_gpuva_guard_report(const char *reason, const struct agx_device *dev,
                          const struct agx_d3dkmt_winsys *ws,
                          const struct agx_d3dkmt_bind *binds,
                          uint32_t bind_count,
                          const struct agx_kmt_updategpuva_op *ops,
                          uint32_t op_count)
{
   static volatile LONG persisted;
   const struct agx_d3dkmt_bind *bind = bind_count > 0 ? &binds[0] : NULL;
   const struct agx_kmt_updategpuva_op *op = op_count > 0 ? &ops[0] : NULL;
   SYSTEMTIME now;
   char message[1024];

   GetSystemTime(&now);
   int length = snprintf(
      message, sizeof(message),
      "NTAGX_GPUVA_GUARD utc=%04u-%02u-%02uT%02u:%02u:%02u.%03uZ "
      "pid=%lu tid=%lu reason=%s shader=0x%llx policy_base=0x%llx "
      "policy_size=0x%llx binds=%u bind0_addr=0x%llx "
      "bind0_range=0x%llx bind0_flags=0x%x ops=%u op0_type=%d "
      "op0_base=0x%llx op0_size=0x%llx op0_prot=0x%llx "
      "op0_driver=0x%llx\n",
      (unsigned)now.wYear, (unsigned)now.wMonth, (unsigned)now.wDay,
      (unsigned)now.wHour, (unsigned)now.wMinute, (unsigned)now.wSecond,
      (unsigned)now.wMilliseconds, (unsigned long)GetCurrentProcessId(),
      (unsigned long)GetCurrentThreadId(), reason,
      (unsigned long long)(dev ? dev->shader_base : 0),
      (unsigned long long)(ws ? ws->policy.usc_base : 0),
      (unsigned long long)(ws ? ws->policy.usc_size : 0), bind_count,
      (unsigned long long)(bind ? bind->addr : 0),
      (unsigned long long)(bind ? bind->range : 0), bind ? bind->flags : 0,
      op_count, op ? op->OperationType : -1,
      (unsigned long long)(op ? op->MapProtect.BaseAddress : 0),
      (unsigned long long)(op ? op->MapProtect.SizeInBytes : 0),
      (unsigned long long)(op ? op->MapProtect.Protection.Value : 0),
      (unsigned long long)(op ? op->MapProtect.DriverProtection : 0));
   if (length < 0)
      return;

   const DWORD bytes =
      (DWORD)MIN2((size_t)length, sizeof(message) - (size_t)1);
   fputs(message, stderr);
   fflush(stderr);
   OutputDebugStringA(message);

   if (InterlockedCompareExchange(&persisted, 1, 0) != 0)
      return;

   const char directory[] = "C:\\ProgramData\\AuroraSilicon";
   const char path[] =
      "C:\\ProgramData\\AuroraSilicon\\honeykrisp-gpuva-guard.log";
   if (!CreateDirectoryA(directory, NULL) &&
       GetLastError() != ERROR_ALREADY_EXISTS)
      return;

   HANDLE file = CreateFileA(path, FILE_APPEND_DATA,
                             FILE_SHARE_READ | FILE_SHARE_WRITE |
                                FILE_SHARE_DELETE,
                             NULL, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
   if (file == INVALID_HANDLE_VALUE)
      return;

   DWORD written;
   (void)WriteFile(file, message, bytes, &written, NULL);
   CloseHandle(file);
}

static int
d3dkmt_va_update_init(struct agx_d3dkmt_winsys *ws)
{
   if (ws->va_context != 0 && ws->va_fence != 0)
      return 0;
   if (ws->va_context != 0 || ws->va_fence != 0 ||
       ws->policy.usc_size == 0) {
      errno = EINVAL;
      return -1;
   }

   struct agx_kmt_createsyncobj2 fence = {
      .hDevice = ws->device,
      .Info = {
         .Type = AGX_KMT_SYNC_MONITORED_FENCE,
         .MonitoredFence = {
            .InitialFenceValue = 0,
            .EngineAffinity = 1,
         },
      },
   };
   if (agx_d3dkmt_create_monitored_fence(ws, &fence, "VA interlock") != 0)
      return -1;

   struct agxw_context_private priv = {
      .version = AGXW_CONTEXT_PRIVATE_VERSION,
      .struct_size = sizeof(priv),
      .priority = AGXW_PRIORITY_MEDIUM,
      .flags = AGXW_CONTEXT_PRIVATE_FLAG_VA_INTERLOCK,
      .usc_exec_base = ws->policy.usc_base,
   };
   if (agxw_context_private_validate_layout(
          &priv, sizeof(priv), ws->policy.usc_base, ws->policy.usc_size,
          &ws->policy.layout) != 0) {
      struct agx_kmt_destroysyncobj d = {.hSyncObject = fence.hSyncObject};
      ws->fns.DestroySynchronizationObject(&d);
      errno = EINVAL;
      return -1;
   }

   /* CreateContextVirtual itself selects the GPU-VA KMD context. Do not set
    * SynchronizationOnly: AppleAgxWddm intentionally admits the same real
    * virtual-addressing context shape used by Honeykrisp queues, and
    * UpdateGpuVirtualAddress requires such a rendering context. */
   struct agx_kmt_createcontextvirtual create = {
      .hDevice = ws->device,
      .NodeOrdinal = ws->policy.node_ordinal,
      .EngineAffinity = 1,
      .pPrivateDriverData = &priv,
      .PrivateDriverDataSize = sizeof(priv),
   };
   agx_kmt_status st = ws->fns.CreateContextVirtual(&create);
   if (!AGX_KMT_SUCCESS(st)) {
      struct agx_kmt_destroysyncobj d = {.hSyncObject = fence.hSyncObject};
      ws->fns.DestroySynchronizationObject(&d);
      return agx_d3dkmt_fail(st);
   }

   ws->va_context = create.hContext;
   ws->va_fence = fence.hSyncObject;
   ws->va_fence_cpu =
      (const volatile uint64_t *)fence.Info.MonitoredFence
         .FenceValueCPUVirtualAddress;
   ws->va_fence_next = 0;
   if (enum_log_enabled())
      d3dkmt_log_flushed(
              "NTAGX_ENUM va_update_context=0x%08x fence=0x%08x cpu=%p\n",
              (unsigned)ws->va_context, (unsigned)ws->va_fence,
              (const void *)ws->va_fence_cpu);
   return 0;
}

static void d3dkmt_explicit_dirty_invalidate(struct agx_d3dkmt_winsys *ws,
                                             uint64_t gpu_va, uint64_t size);

static uint64_t
d3dkmt_uop_base_addr(const struct agx_kmt_updategpuva_op *op)
{
   switch (op->OperationType) {
   case AGX_KMT_UPDATEGPUVA_MAP:
      return op->Map.BaseAddress;
   case AGX_KMT_UPDATEGPUVA_MAP_PROTECT:
      return op->MapProtect.BaseAddress;
   case AGX_KMT_UPDATEGPUVA_UNMAP:
      return op->Unmap.BaseAddress;
   case AGX_KMT_UPDATEGPUVA_COPY:
      return op->Copy.DestAddress;
   default:
      return 0;
   }
}

static int
d3dkmt_va_range_index(const struct agx_d3dkmt_winsys *ws, uint64_t addr)
{
   for (uint32_t r = 0; r < ws->va_count; ++r) {
      if (addr >= ws->va[r].base && addr - ws->va[r].base < ws->va[r].size)
         return (int)r;
   }
   return -1;
}

static bool
d3dkmt_uop_touches_fixed_alias(const struct agx_device *dev,
                               const struct agx_kmt_updategpuva_op *op)
{
   /* Fixed process-shared bootstrap aliases (zero/scratch/ctx-store/USC base)
    * and Gen1 RT fixed windows may be handed over across independent DLLs
    * sharing one TTBR0; keep both MAP and UNMAP synchronous on them. */
   if (dev->shader_base != 0 &&
       d3dkmt_uop_overlaps_interval(op, dev->shader_base,
                                    dev->shader_base + AIL_PAGESIZE))
      return true;
   if (d3dkmt_uop_overlaps_interval(op, 0u, UINT64_C(0x1000100000)))
      return true;
   if (d3dkmt_uop_overlaps_interval(op, UINT64_C(0x10010000000),
                                    UINT64_C(0x1002c000000)))
      return true;
   if (d3dkmt_uop_overlaps_interval(op, UINT64_C(0x10040000000),
                                    UINT64_C(0x10044000000)))
      return true;
   return false;
}

static uint64_t
d3dkmt_expected_usc_size(const struct agx_device *dev)
{
   if (agx_chip_d3dkmt_t8122_layout(dev->chip)) {
      if (dev->shader_base >= AGX_T8122_RUNTIME_WINDOW_HIGH)
         return 0;
      return AGX_T8122_RUNTIME_WINDOW_HIGH - dev->shader_base;
   }
   return AGX_D3DKMT_USC_SIZE;
}

static int
d3dkmt_bo_bind(struct agx_device *dev, struct drm_asahi_gem_bind_op *ops,
               uint32_t count)
{
   struct agx_d3dkmt_winsys *ws = agx_d3dkmt_ws(dev);
   struct agx_d3dkmt_winsys_ext *ext = d3dkmt_ws_ext(ws);
   struct agx_d3dkmt_policy bind_policy;
   struct agx_d3dkmt_bind stack_binds[8];
   struct agx_kmt_updategpuva_op stack_ops[16];
   struct agx_d3dkmt_bind *binds = stack_binds;
   struct agx_kmt_updategpuva_op *uops = stack_ops;
   uint32_t nops = 0;
   int ret = -1;

   if (count == 0)
      return 0;

   if (count > ARRAY_SIZE(stack_binds)) {
      binds = malloc(count * sizeof(*binds));
      if (!binds) {
         errno = ENOMEM;
         return -1;
      }
   }

   for (uint32_t i = 0; i < count; ++i) {
      const uint64_t granularity = UINT64_C(0x10000);
      uint64_t range = ops[i].range;

      if ((ops[i].addr & (granularity - 1)) != 0 ||
          (ops[i].offset & (granularity - 1)) != 0 || range == 0 ||
          range > UINT64_MAX - (granularity - 1)) {
         d3dkmt_log_flushed(
            "d3dkmt_bo_bind align fail: i=%u addr=0x%llx offset=0x%llx range=0x%llx\n",
            i, (unsigned long long)ops[i].addr,
            (unsigned long long)ops[i].offset, (unsigned long long)range);
         errno = EINVAL;
         goto out;
      }
      range = ALIGN_POT(range, granularity);
      if ((ops[i].flags & (DRM_ASAHI_BIND_SINGLE_PAGE | DRM_ASAHI_BIND_WRITE)) ==
          (DRM_ASAHI_BIND_SINGLE_PAGE | DRM_ASAHI_BIND_WRITE)) {
         d3dkmt_log_flushed(
            "d3dkmt_bo_bind WARN writable SINGLE_PAGE: i=%u addr=0x%llx range=0x%llx handle=0x%08x flags=0x%x\n",
            i, (unsigned long long)ops[i].addr, (unsigned long long)range,
            (unsigned)ops[i].handle, ops[i].flags);
      }
      binds[i] = (struct agx_d3dkmt_bind){
         .flags = ops[i].flags,
         .kmt_handle = ops[i].handle,
         .offset = ops[i].offset,
         .range = range,
         .addr = ops[i].addr,
      };
   }

   if (agx_d3dkmt_bind_policy(dev->shader_base, d3dkmt_expected_usc_size(dev),
                              &ws->policy, &bind_policy) != AGX_D3DKMT_OK) {
      d3dkmt_gpuva_guard_report("policy", dev, ws, binds, count, NULL, 0);
      errno = EIO;
      goto out;
   }

   if (agx_d3dkmt_translate_binds(binds, count, &bind_policy, NULL, 0,
                                  &nops) != AGX_D3DKMT_OK) {
      d3dkmt_log_flushed(
         "d3dkmt_bo_bind translate fail: count=%u addr0=0x%llx range0=0x%llx flags0=0x%x kmt0=0x%08x\n",
         count, (unsigned long long)binds[0].addr,
         (unsigned long long)binds[0].range, binds[0].flags,
         (unsigned)binds[0].kmt_handle);
      errno = EINVAL;
      goto out;
   }

   if (nops > ARRAY_SIZE(stack_ops)) {
      uops = malloc((size_t)nops * sizeof(*uops));
      if (!uops) {
         errno = ENOMEM;
         goto out;
      }
   }

   if (agx_d3dkmt_translate_binds(binds, count, &bind_policy, uops, nops,
                                  &nops) != AGX_D3DKMT_OK) {
      errno = EINVAL;
      goto out;
   }

   if (unlikely(agx_perfstats_on)) {
      for (uint32_t i = 0; i < nops; ++i) {
         if (uops[i].OperationType == AGX_KMT_UPDATEGPUVA_MAP ||
             uops[i].OperationType == AGX_KMT_UPDATEGPUVA_MAP_PROTECT)
            p_atomic_inc(&agx_perfstats.va_map_ops);
         else
            p_atomic_inc(&agx_perfstats.va_unmap_ops);
      }
   }

   bool has_unmap = false;
   bool force_sync = false;
   for (uint32_t i = 0; i < nops; ++i) {
      if (uops[i].OperationType == AGX_KMT_UPDATEGPUVA_UNMAP) {
         has_unmap = true;
      } else if (uops[i].OperationType != AGX_KMT_UPDATEGPUVA_MAP &&
                 uops[i].OperationType != AGX_KMT_UPDATEGPUVA_MAP_PROTECT) {
         force_sync = true;
      }
      if (d3dkmt_uop_touches_fixed_alias(dev, &uops[i]))
         force_sync = true;
   }

   /* Ensure any still-unretired deferred UNMAP overlapping any VA range in
    * uops[] (on this device or a sibling sharing the process TTBR0) has
    * completed before issuing new page-table updates. */
   if (d3dkmt_wait_overlapping_unmaps(ws, uops, nops) != 0) {
      agx_d3dkmt_mark_device_lost(ws, NULL);
      goto out;
   }

   /*
    * Serialize ws->va_context and ws->va_fence_next under dedicated
    * ext->va_op_lock — NEVER holding ws->lock across kernel VidMm paging so
    * concurrent submits, syncobj operations, and pool lookups are never
    * blocked by UpdateGpuVirtualAddress.
    *
    * Both pure MAP/MAP_PROTECT and ordinary dynamic UNMAP operations defer
    * their ws->va_fence wait:
    *   - MAP waits are synchronized on the next submit via ws->pending_va_fence
    *     (GPU-side when async_residency is enabled, CPU-side otherwise).
    *   - UNMAP ranges are tracked in g_pending_unmaps until ws->va_fence
    *     retires so any overlapping reuse (same-device or sibling-device)
    *     waits before re-binding, while private DestroyAllocation2 calls are
    *     deferred onto ext->deferred_destroys[] to preserve KMD Rule A with
    *     zero synchronous stalls on transient resource destruction.
    */
   for (;;) {
      simple_mtx_lock(&ext->va_op_lock);
      if (d3dkmt_has_overlapping_unmap(ws, uops, nops)) {
         simple_mtx_unlock(&ext->va_op_lock);
         if (d3dkmt_wait_overlapping_unmaps(ws, uops, nops) != 0) {
            agx_d3dkmt_mark_device_lost(ws, NULL);
            goto out;
         }
         continue;
      }
      break;
   }

   struct agx_d3dkmt_policy submit_policy;
   if (agx_d3dkmt_bind_policy(dev->shader_base, d3dkmt_expected_usc_size(dev),
                              &ws->policy, &submit_policy) != AGX_D3DKMT_OK ||
       agx_d3dkmt_validate_translated_binds(
          binds, count, &submit_policy, uops, nops) != AGX_D3DKMT_OK) {
      simple_mtx_unlock(&ext->va_op_lock);
      d3dkmt_gpuva_guard_report("pre-submit", dev, ws, binds, count, uops,
                                nops);
      errno = EIO;
      goto out;
   }
   const bool device_lost = __atomic_load_n(&ws->device_lost, __ATOMIC_ACQUIRE);
   if (device_lost || ws->va_context == 0 || ws->va_fence == 0 ||
       ws->va_fence_next >= UINT64_MAX - (AGX_D3DKMT_MAX_VA_LEASE_RANGES + 2u)) {
      simple_mtx_unlock(&ext->va_op_lock);
      errno = device_lost ? EIO : EINVAL;
      goto out;
   }

   /* WDDM VidMm requires every operation in a single UpdateGpuVirtualAddress
    * call to fall within one ReserveGpuVirtualAddress range. Fast path when
    * all ops share one reservation; otherwise partition by reservation index
    * (e.g. M5 data heap 0x40.. vs USC shader heap 0x100..) and wait once on
    * the final fence. */
   int first_range = d3dkmt_va_range_index(ws, d3dkmt_uop_base_addr(&uops[0]));
   bool multi_range = false;
   for (uint32_t i = 1; i < nops; ++i) {
      if (d3dkmt_va_range_index(ws, d3dkmt_uop_base_addr(&uops[i])) != first_range) {
         multi_range = true;
         break;
      }
   }

   bool wait_now = force_sync ||
                   __atomic_load_n(&ext->va_closing, __ATOMIC_ACQUIRE) ||
                   ws->va_fence_cpu == NULL;
   agx_kmt_status st = 0;
   uint64_t completion_value = 0;
   struct agx_kmt_updategpuva update = {
      .hDevice = ws->device,
      .hContext = ws->va_context,
      .hFenceObject = ws->va_fence,
      .NumOperations = nops,
      .Operations = uops,
      .FenceValue = ws->va_fence_next,
      .Flags = 1u, /* D3DKMT_UPDATEGPUVIRTUALADDRESS::DoNotWait */
   };
   if (!multi_range) {
      uint64_t fence_value = ws->va_fence_next;
      uint64_t next_completion = fence_value + 1;
      update.FenceValue = fence_value;
      st = ws->fns.UpdateGpuVirtualAddress(&update);
      if (AGX_KMT_SUCCESS(st)) {
         ws->va_fence_next = next_completion;
         completion_value = next_completion;
         __atomic_store_n(&ws->pending_va_fence, completion_value,
                          __ATOMIC_RELEASE);
      }
   } else {
      struct agx_kmt_updategpuva_op sub_stack[64];
      struct agx_kmt_updategpuva_op *sub_ops = sub_stack;
      if (nops > ARRAY_SIZE(sub_stack)) {
         sub_ops = malloc((size_t)nops * sizeof(*sub_ops));
         if (!sub_ops) {
            simple_mtx_unlock(&ext->va_op_lock);
            errno = ENOMEM;
            goto out;
         }
      }
      int seen_ranges[AGX_D3DKMT_MAX_VA_LEASE_RANGES + 1];
      uint32_t num_ranges = 0;
      for (uint32_t i = 0; i < nops; ++i) {
         int r = d3dkmt_va_range_index(ws, d3dkmt_uop_base_addr(&uops[i]));
         bool found = false;
         for (uint32_t j = 0; j < num_ranges; ++j) {
            if (seen_ranges[j] == r) {
               found = true;
               break;
            }
         }
         if (!found && num_ranges < ARRAY_SIZE(seen_ranges))
            seen_ranges[num_ranges++] = r;
      }
      for (uint32_t ri = 0; ri < num_ranges; ++ri) {
         uint32_t sub_n = 0;
         for (uint32_t i = 0; i < nops; ++i) {
            if (d3dkmt_va_range_index(ws, d3dkmt_uop_base_addr(&uops[i])) ==
                seen_ranges[ri])
               sub_ops[sub_n++] = uops[i];
         }
         if (sub_n == 0)
            continue;
         uint64_t fence_value = ws->va_fence_next;
         uint64_t next_completion = fence_value + 1;
         update.NumOperations = sub_n;
         update.Operations = sub_ops;
         update.FenceValue = fence_value;
         st = ws->fns.UpdateGpuVirtualAddress(&update);
         if (!AGX_KMT_SUCCESS(st))
            break;
         ws->va_fence_next = next_completion;
         completion_value = next_completion;
         __atomic_store_n(&ws->pending_va_fence, completion_value,
                          __ATOMIC_RELEASE);
      }
      if (sub_ops != sub_stack)
         free(sub_ops);
   }

   if (AGX_KMT_SUCCESS(st)) {
      /* Invalidate any stale dirty-read ranges covering unmapped or remapped
       * VAs so a later submit cannot pass a freed VA after VidMm reuses it for
       * an incompatible (e.g. GPU write-only) mapping. */
      for (uint32_t i = 0; i < nops; ++i) {
         if (uops[i].OperationType == AGX_KMT_UPDATEGPUVA_UNMAP) {
            d3dkmt_explicit_dirty_invalidate(ws, uops[i].Unmap.BaseAddress,
                                             uops[i].Unmap.SizeInBytes);
         } else if (uops[i].OperationType == AGX_KMT_UPDATEGPUVA_MAP ||
                    uops[i].OperationType == AGX_KMT_UPDATEGPUVA_MAP_PROTECT) {
            d3dkmt_explicit_dirty_invalidate(ws, uops[i].MapProtect.BaseAddress,
                                             uops[i].MapProtect.SizeInBytes);
         }
      }
      if (!wait_now && completion_value > 0 && ws->va_fence_cpu != NULL) {
         const uint64_t done = *ws->va_fence_cpu;
         if (completion_value > done && completion_value - done >= 32u)
            wait_now = true;
      }
      if (has_unmap && completion_value > 0) {
         d3dkmt_atomic_max_u64(&ext->last_unmap_fence, completion_value);
         if (!wait_now &&
             (ws->va_fence_cpu == NULL || *ws->va_fence_cpu < completion_value) &&
             !d3dkmt_pending_unmaps_record(ext, uops, nops, completion_value))
            wait_now = true;
      }
   }
   simple_mtx_unlock(&ext->va_op_lock);

   if (!AGX_KMT_SUCCESS(st)) {
      /* Preserve Rule A for any earlier range sub-batch that succeeded. */
      if (completion_value > 0 &&
          (ws->va_fence_cpu == NULL || *ws->va_fence_cpu < completion_value)) {
         (void)d3dkmt_wait_fence_for(ws,
                                     has_unmap ? AGX_PERF_WAIT_VA_UNMAP
                                               : AGX_PERF_WAIT_VA_MAP,
                                     ws->va_fence, ws->va_fence_cpu,
                                     completion_value, AGX_D3DKMT_INFINITE);
      }
      d3dkmt_log_flushed(
              "D3DKMTUpdateGpuVirtualAddress failed status=0x%08x "
              "device=0x%08x context=0x%08x fence=0x%08x "
              "fence_value=%llu nops=%u flags=0x%08x\n",
              (unsigned)st, (unsigned)update.hDevice,
              (unsigned)update.hContext, (unsigned)update.hFenceObject,
              (unsigned long long)update.FenceValue, update.NumOperations,
              update.Flags);
      for (uint32_t i = 0; i < nops; ++i) {
         d3dkmt_log_flushed(
                 "D3DKMTUpdateGpuVirtualAddress op[%u] type=%d "
                 "base=0x%llx size=0x%llx alloc=0x%08x "
                 "offset=0x%llx alloc_size=0x%llx prot=0x%llx "
                 "driver=0x%llx\n",
                 i, uops[i].OperationType,
                 (unsigned long long)uops[i].MapProtect.BaseAddress,
                 (unsigned long long)uops[i].MapProtect.SizeInBytes,
                 (unsigned)uops[i].MapProtect.hAllocation,
                 (unsigned long long)uops[i].MapProtect.AllocationOffsetInBytes,
                 (unsigned long long)uops[i].MapProtect.AllocationSizeInBytes,
                 (unsigned long long)uops[i].MapProtect.Protection.Value,
                 (unsigned long long)uops[i].MapProtect.DriverProtection);
      }
      ret = agx_d3dkmt_fail(st);
      goto out;
   }

   if (wait_now && completion_value > 0 &&
       (ws->va_fence_cpu == NULL || *ws->va_fence_cpu < completion_value))
      ret = d3dkmt_wait_fence_for(ws,
                                  has_unmap ? AGX_PERF_WAIT_VA_UNMAP
                                            : AGX_PERF_WAIT_VA_MAP,
                                  ws->va_fence, ws->va_fence_cpu,
                                  completion_value, AGX_D3DKMT_INFINITE);
   else
      ret = 0;
   if (ret != 0)
      agx_d3dkmt_mark_device_lost(ws, NULL);
   else if (has_unmap || wait_now)
      (void)d3dkmt_deferred_reap(ws, false);

   if (ws->v6_log && count == 1 && ops[0].range >= (16u << 20)) {
      static uint32_t large_bind_events;
      if (__atomic_fetch_add(&large_bind_events, 1, __ATOMIC_RELAXED) < 128)
         d3dkmt_log_flushed("agxw-v6: bind ctx=0x%x flags=0x%x allocation=0x%x "
                            "va=0x%llx len=0x%llx fence=%llu result=%d\n",
                            (unsigned)ws->va_context, ops[0].flags, ops[0].handle,
                            (unsigned long long)ops[0].addr,
                            (unsigned long long)ops[0].range,
                            (unsigned long long)completion_value, ret);
   }

out:
   if (binds != stack_binds)
      free(binds);
   if (uops != stack_ops)
      free(uops);
   return ret;
}

/* -------------------------------------------------------------------------
 * GEM_MMAP / GEM_MUNMAP.
 *
 * Linux does GEM_MMAP_OFFSET plus mmap(2); the AGXKMD port invented a
 * GEM_MMAP ioctl. WDDM already has the operation: D3DKMTLock2 returns a CPU
 * mapping of an allocation. It does NOT accept a placement hint, which is why
 * VK_EXT_map_memory_placed stays disabled on Windows (already the case,
 * patch 0007) -- agx_bo_map_placed()'s fixed_addr is unusable here and is
 * asserted away rather than silently ignored.
 * ------------------------------------------------------------------------- */
static bool d3dkmt_mark_va_cpu_written_tracked(struct agx_device *dev,
                                               uint64_t gpu_va, uint64_t size,
                                               uint64_t bo_va, uint64_t bo_end,
                                               bool is_explicit_sync,
                                               bool is_writeback);
static void d3dkmt_mark_va_cpu_written(struct agx_device *dev, uint64_t gpu_va,
                                       uint64_t size, uint64_t bo_va,
                                       uint64_t bo_end, bool is_explicit_sync,
                                       bool is_writeback);

static inline void
d3dkmt_ww_publish_barrier(bool is_wb)
{
#if defined(_MSC_VER) && !defined(__clang__)
#if defined(_M_ARM64) || defined(_M_ARM64EC)
   if (is_wb)
      __dsb(_ARM64_BARRIER_ISHST);
   else
      __dsb(_ARM64_BARRIER_SY);
#else
   (void)is_wb;
   MemoryBarrier();
#endif
#elif defined(__aarch64__) || defined(__arm64ec__)
   if (is_wb)
      __asm__ volatile("dsb ishst" ::: "memory");
   else
      __asm__ volatile("dsb sy" ::: "memory");
#else
   (void)is_wb;
   MemoryBarrier();
#endif
}

static bool
d3dkmt_ww_invalidate_wb_fallback(struct agx_d3dkmt_winsys *ws,
                                 agx_kmt_handle uapi_handle, size_t offset,
                                 size_t length, size_t bo_size)
{
   if (ws == NULL || ws->fns.InvalidateCache == NULL || uapi_handle == 0 ||
       bo_size == 0 || offset >= bo_size || length == 0)
      return false;
   if (length > bo_size - offset)
      length = bo_size - offset;
   const struct agx_kmt_invalidatecache inv = {
      .hDevice = ws->device,
      .hAllocation = uapi_handle,
      .Offset = offset,
      .Length = length,
   };
   return AGX_KMT_SUCCESS(ws->fns.InvalidateCache(&inv));
}

/* Caller holds ws->ww_lock. Drains dirty 4 KiB pages from a native WDDM
 * WriteWatch mapping into ws->explicit_dirty (coalesced to 16 KiB UAT pages).
 * WriteWatch bits are reset in d3dkmt_bo_mmap() before bo->_map is published,
 * so Submit #1 drains only pages the CPU actually dirtied. If ws->explicit_dirty
 * overflows on a WB BO after WRITE_WATCH_FLAG_RESET, clean the dropped WB range
 * directly via D3DKMTInvalidateCache so direct-mapped WB pages never lose EL1
 * DC CVAC. */
static int
d3dkmt_ww_ptr_cmp(const void *a, const void *b)
{
   const uintptr_t pa = (uintptr_t)(*(void *const *)a);
   const uintptr_t pb = (uintptr_t)(*(void *const *)b);
   return (pa > pb) - (pa < pb);
}

static void
d3dkmt_ww_drain_entry_locked(struct agx_device *dev,
                             struct agx_d3dkmt_winsys *ws,
                             struct agx_d3dkmt_ww_entry *e, bool unmapping)
{
   struct agx_bo *bo = e->bo;
   if (bo == NULL || e->map == NULL || e->size == 0u || e->bo_end <= e->bo_va)
      return;
   /* bo cannot be freed while registered in ws->ww_entries because
    * d3dkmt_bo_munmap() acquires ws->ww_lock to unregister it before freeing.
    * Avoid reading bo->va, bo->_map, or bo->flags without dev->bo_map_lock;
    * use only the immutable geometry/attributes snapshotted at registration
    * and an atomic refcnt load to skip idle BO-cache entries on submits. */
   if (!unmapping && p_atomic_read(&bo->refcnt) <= 0)
      return;

   const uint64_t bo_va = e->bo_va;
   const uint64_t bo_sz = e->bo_end - e->bo_va;
   const uint64_t bo_end = e->bo_end;

   if (ws->ww_addrs == NULL) {
      const size_t want_cap = 16384u;
      void **buf = malloc(want_cap * sizeof(*buf));
      if (buf != NULL) {
         ws->ww_addrs = buf;
         ws->ww_addrs_cap = want_cap;
      }
   }
   void *stack_addrs[512];
   void **addrs = ws->ww_addrs ? ws->ww_addrs : stack_addrs;
   const size_t cap = ws->ww_addrs ? ws->ww_addrs_cap : ARRAY_SIZE(stack_addrs);

   const unsigned max_passes =
      (unsigned)((uint64_t)e->size / ((uint64_t)cap * UINT64_C(4096))) + 4u;
   bool fenced = false;
   bool completed = false;
   for (unsigned pass = 0u; pass < max_passes; ++pass) {
      ULONG_PTR count = (ULONG_PTR)cap;
      DWORD gran = 0u;
      UINT rc = GetWriteWatch(WRITE_WATCH_FLAG_RESET, e->map, (SIZE_T)e->size,
                              addrs, &count, &gran);
      if (rc != 0u) {
         (void)ResetWriteWatch(e->map, (SIZE_T)e->size);
         if (e->is_wb)
            __atomic_store_n(&bo->d3dkmt_wb_cpu_dirty, true, __ATOMIC_RELEASE);
         d3dkmt_ww_publish_barrier(e->is_wb);
         if (!d3dkmt_mark_va_cpu_written_tracked(dev, bo_va, bo_sz, bo_va,
                                                 bo_end, false, e->is_wb) &&
             e->is_wb && !ws->direct_wb_coherent &&
             !ws->kmd_wb_overflow_clean) {
            d3dkmt_ww_invalidate_wb_fallback(ws, e->uapi_handle, 0u, e->size,
                                             e->size);
         }
         return;
      }
      if (count == 0u) {
         completed = true;
         break;
      }
      if (e->is_wb)
         __atomic_store_n(&bo->d3dkmt_wb_cpu_dirty, true, __ATOMIC_RELEASE);
      if (!fenced) {
         d3dkmt_ww_publish_barrier(e->is_wb);
         fenced = true;
      }
      bool addrs_sorted = true;
      for (size_t i = 1u; i < (size_t)count; ++i) {
         if ((uintptr_t)addrs[i] < (uintptr_t)addrs[i - 1u]) {
            addrs_sorted = false;
            break;
         }
      }
      if (!addrs_sorted)
         qsort(addrs, (size_t)count, sizeof(void *), d3dkmt_ww_ptr_cmp);
      /* Coalesce in chunks of <= 256 addresses so agx_d3dkmt_coalesce_write_watch_pages()
       * never folds trailing disjoint 16 KiB UAT spans across untouched
       * suballocation gaps. */
      bool dirty_table_full = false;
      for (size_t off = 0u; off < (size_t)count; ) {
         struct agx_d3dkmt_ww_span spans[256];
         const size_t chunk = MIN2(ARRAY_SIZE(spans), (size_t)count - off);
         size_t nspans = agx_d3dkmt_coalesce_write_watch_pages(
            (uintptr_t)e->map, bo_sz, (uint32_t)gran, addrs + off, chunk,
            spans, ARRAY_SIZE(spans));
         off += chunk;
         for (size_t s = 0u; s < nspans; ++s) {
            if (!dirty_table_full &&
                !d3dkmt_mark_va_cpu_written_tracked(
                   dev, bo_va + spans[s].offset, spans[s].length, bo_va, bo_end,
                   false, e->is_wb)) {
               dirty_table_full = true;
            }
            if (dirty_table_full) {
               if (e->is_wb && !ws->direct_wb_coherent &&
                   !ws->kmd_wb_overflow_clean) {
                  d3dkmt_ww_invalidate_wb_fallback(ws, e->uapi_handle,
                                                   (size_t)spans[s].offset,
                                                   (size_t)spans[s].length,
                                                   e->size);
               } else {
                  off = (size_t)count;
                  break;
               }
            }
         }
      }
      if ((size_t)count < cap) {
         completed = true;
         break;
      }
   }
   if (!completed) {
      (void)ResetWriteWatch(e->map, (SIZE_T)e->size);
      if (e->is_wb)
         __atomic_store_n(&bo->d3dkmt_wb_cpu_dirty, true, __ATOMIC_RELEASE);
      d3dkmt_ww_publish_barrier(e->is_wb);
      if (!d3dkmt_mark_va_cpu_written_tracked(dev, bo_va, bo_sz, bo_va, bo_end,
                                              false, e->is_wb) &&
          e->is_wb && !ws->direct_wb_coherent && !ws->kmd_wb_overflow_clean) {
         d3dkmt_ww_invalidate_wb_fallback(ws, e->uapi_handle, 0u, e->size,
                                          e->size);
      }
   }
}

static void
d3dkmt_ww_drain_all(struct agx_device *dev, struct agx_d3dkmt_winsys *ws)
{
   if (__atomic_load_n(&ws->ww_active_count, __ATOMIC_ACQUIRE) == 0u)
      return;

   simple_mtx_lock(&ws->ww_lock);
   for (uint32_t i = 0u; i < ws->ww_count; ++i)
      d3dkmt_ww_drain_entry_locked(dev, ws, &ws->ww_entries[i], false);
   simple_mtx_unlock(&ws->ww_lock);
}

static void
d3dkmt_bo_mmap(struct agx_device *dev, struct agx_bo *bo, void *fixed_addr,
               size_t length)
{
   struct agx_d3dkmt_winsys *ws = agx_d3dkmt_ws(dev);

   assert(bo->_map == NULL && "not double mapped");
   assert(fixed_addr == NULL &&
          "placed maps need VK_EXT_map_memory_placed, disabled on Windows");
   (void)fixed_addr;

   struct agx_d3dkmt_allocation_record record;
   simple_mtx_lock(&ws->lock);
   const bool found =
      agx_d3dkmt_pool_get_record(&ws->pool, bo->handle, &record);
   simple_mtx_unlock(&ws->lock);
   if (!found || record.allocation != bo->uapi_handle ||
       record.cpu_mapping_forbidden) {
      bo->_map = NULL;
      bo->_map_size = 0;
      errno = found && record.allocation == bo->uapi_handle
                 ? EACCES : EINVAL;
      return;
   }

   /* Lock2 always maps the whole allocation, so a shorter request is
    * satisfied by it and a longer one cannot be. */
   if (length > bo->size) {
      bo->_map = NULL;
      bo->_map_size = 0;
      errno = EINVAL;
      return;
   }

   /* Deferred residency: the CPU must not touch pages a paging operation
    * may still be filling. */
   if (d3dkmt_wait_pending_paging(ws) != 0) {
      bo->_map = NULL;
      bo->_map_size = 0;
      errno = EIO;
      return;
   }

   struct agx_kmt_lock2 lock = {
      .hDevice = ws->device,
      .hAllocation = bo->uapi_handle,
   };

   agx_kmt_status st = ws->fns.Lock2(&lock);
   if (!AGX_KMT_SUCCESS(st)) {
      bo->_map = NULL;
      bo->_map_size = 0;
      agx_d3dkmt_fail(st);
      d3dkmt_log_flushed("D3DKMTLock2 failed: handle=%u st=0x%08x\n",
                         bo->uapi_handle, (unsigned)st);
      return;
   }

   bo->_map_size = bo->size;

   const enum agx_bo_flags bo_flags =
      __atomic_load_n(&bo->flags, __ATOMIC_ACQUIRE);
   const bool is_wb = (bo_flags & AGX_BO_WRITEBACK) != 0;
   bool ww_registered = false;
   if (record.write_watch && lock.pData != NULL && bo->va != NULL &&
       bo->size >= 4096u &&
       (bo_flags & (AGX_BO_NO_AMBIENT_CPU_READ | AGX_BO_EXPLICIT_CPU_SYNC |
                    AGX_BO_READONLY | AGX_BO_EXEC | AGX_BO_SHARED |
                    AGX_BO_SHAREABLE | AGX_BO_EXTERNAL_CPU_MAP)) == 0) {
      void *probe_addr = NULL;
      ULONG_PTR probe_cnt = 1u;
      DWORD probe_gran = 0u;
      /* Probe WriteWatch and clear initial all-dirty bits BEFORE publishing
       * bo->_map so Submit #1 drains only pages actually dirtied by the CPU
       * (avoiding > 256 MiB untouched-page publishes that could defer past the
       * v6 read_ranges cap). For WRITEBACK BOs, require that freshly allocated
       * OS-zeroed MmCached pages were already cleaned+invalidated in
       * d3dkmt_create_allocation() before GPU VA bind; never issue DC CIVAC
       * here where concurrent submits could already have targeted this BO. If
       * initial clean failed or WriteWatch probe/reset fails, keep ambient
       * tracking. */
      const bool wb_ready =
         !is_wb || ws->direct_wb_coherent || record.wb_initial_cleaned;
      if (wb_ready &&
          GetWriteWatch(0u, lock.pData, 4096u, &probe_addr, &probe_cnt,
                        &probe_gran) == 0u &&
          ResetWriteWatch(lock.pData, (SIZE_T)bo->size) == 0u) {
         const struct agx_d3dkmt_ww_entry new_entry = {
            .bo = bo,
            .handle = bo->handle,
            .uapi_handle = bo->uapi_handle,
            .map = lock.pData,
            .size = bo->size,
            .bo_va = bo->va->addr,
            .bo_end = bo->va->addr + bo->size,
            .is_wb = is_wb,
         };
         simple_mtx_lock(&ws->ww_lock);
         if ((__atomic_load_n(&bo->flags, __ATOMIC_ACQUIRE) &
              (AGX_BO_NO_AMBIENT_CPU_READ | AGX_BO_SHARED | AGX_BO_SHAREABLE |
               AGX_BO_EXTERNAL_CPU_MAP)) == 0) {
            bool registered = false;
            for (uint32_t i = 0u; i < ws->ww_count; ++i) {
               if (ws->ww_entries[i].handle == bo->handle) {
                  ws->ww_entries[i] = new_entry;
                  registered = true;
                  break;
               }
            }
            if (!registered) {
               if (ws->ww_count == ws->ww_cap) {
                  uint32_t next_cap = 0u;
                  if (ws->ww_cap == 0u)
                     next_cap = 16u;
                  else if (ws->ww_cap <= UINT32_MAX / 2u)
                     next_cap = ws->ww_cap * 2u;
                  if (next_cap > ws->ww_cap &&
                      (size_t)next_cap <= SIZE_MAX / sizeof(*ws->ww_entries)) {
                     struct agx_d3dkmt_ww_entry *p =
                        realloc(ws->ww_entries, (size_t)next_cap * sizeof(*p));
                     if (p != NULL) {
                        ws->ww_entries = p;
                        ws->ww_cap = next_cap;
                     }
                  }
               }
               if (ws->ww_count < ws->ww_cap) {
                  ws->ww_entries[ws->ww_count++] = new_entry;
                  __atomic_store_n(&ws->ww_active_count, ws->ww_count,
                                   __ATOMIC_RELEASE);
                  registered = true;
               }
            }
            if (registered) {
               __atomic_store_n(&bo->d3dkmt_ww_tracked, true, __ATOMIC_RELEASE);
               ww_registered = true;
            }
         }
         simple_mtx_unlock(&ws->ww_lock);
      }
   }

   if (is_wb && !ww_registered)
      __atomic_store_n(&bo->d3dkmt_wb_cpu_dirty, true, __ATOMIC_RELEASE);

   p_atomic_set(&bo->_map, lock.pData);
   __atomic_add_fetch(&dev->bo_table_gen, 1u, __ATOMIC_RELEASE);
}

static int
d3dkmt_bo_reuse_prepare(struct agx_device *dev, struct agx_bo *bo)
{
   if (bo == NULL || (bo->flags & (AGX_BO_PRIMARY | AGX_BO_NO_CPU_MAP)) != 0)
      return 0;

   struct agx_d3dkmt_winsys *ws = agx_d3dkmt_ws(dev);
   const bool is_wb = (bo->flags & AGX_BO_WRITEBACK) != 0;
   bool ww = __atomic_load_n(&bo->d3dkmt_ww_tracked, __ATOMIC_ACQUIRE);

   if (!is_wb || ws->direct_wb_coherent) {
      /* Serialize with any concurrent d3dkmt_ww_drain_all() that may have
       * observed refcnt > 0 from Lifetime 1 before caching, and reset stale
       * Lifetime 1 WriteWatch dirty bits while refcnt == 0 so a Lifetime 1
       * WRITE_WATCH_FLAG_RESET cannot race with Lifetime 2 publication/writes.
       * On the zero_on_reuse path, agx_bo_sync_for_device() /
       * mark_va_cpu_written() already published [0, bo->size) to
       * explicit_dirty, so resetting WriteWatch here is also lossless.
       * When ws->direct_wb_coherent is true, direct-mapped WB pages are
       * hardware IO-coherent with the GPU and need no D3DKMTInvalidateCache. */
      if (ww) {
         simple_mtx_lock(&ws->ww_lock);
         for (uint32_t i = 0u; i < ws->ww_count; ++i) {
            if (ws->ww_entries[i].handle == bo->handle) {
               if (ws->ww_entries[i].map != NULL &&
                   ws->ww_entries[i].size > 0u &&
                   ResetWriteWatch(ws->ww_entries[i].map,
                                   (SIZE_T)ws->ww_entries[i].size) != 0u) {
                  ws->ww_entries[i] = ws->ww_entries[ws->ww_count - 1u];
                  ws->ww_count--;
                  __atomic_store_n(&ws->ww_active_count, ws->ww_count,
                                   __ATOMIC_RELEASE);
                  __atomic_store_n(&bo->d3dkmt_ww_tracked, false,
                                   __ATOMIC_RELEASE);
                  ww = false;
               }
               break;
            }
         }
         simple_mtx_unlock(&ws->ww_lock);
      }
      if (is_wb) {
         const bool ext_dirty =
            (bo->flags & (AGX_BO_SHARED | AGX_BO_SHAREABLE |
                          AGX_BO_EXTERNAL_CPU_MAP)) != 0;
         const bool keep_dirty = (bo->_map != NULL && !ww) || ext_dirty;
         __atomic_store_n(&bo->d3dkmt_wb_cpu_dirty, keep_dirty,
                          __ATOMIC_RELEASE);
      }
      return 0;
   }

   bool need_clean =
      __atomic_load_n(&bo->d3dkmt_wb_cpu_dirty, __ATOMIC_ACQUIRE);
   const bool ext_dirty =
      (bo->flags & (AGX_BO_SHARED | AGX_BO_SHAREABLE |
                    AGX_BO_EXTERNAL_CPU_MAP)) != 0;
   if (!need_clean && !ww) {
      if (bo->_map != NULL || ext_dirty)
         __atomic_store_n(&bo->d3dkmt_wb_cpu_dirty, true, __ATOMIC_RELEASE);
      return 0;
   }

   /* Exclusively owned, unreferenced BO being recycled from agx_bo_cache before
    * agx_bo_publish(). Probe and reset any prior-lifetime WriteWatch dirty bits
    * and clean+invalidate to PoC while no GPU submit can reference this BO, so:
    *  1. Skipping refcnt==0 cached BOs during overflow_wb_direct can never leak
    *     uncleaned dirty WB lines across cache reuse.
    *  2. Recycled WriteWatch/unmapped WB BOs start with d3dkmt_wb_cpu_dirty =
    *     false so GPU-only or read-only reuse is not whole-BO DC CIVAC'd on
    *     table saturation. */
   if (ww) {
      simple_mtx_lock(&ws->ww_lock);
      for (uint32_t i = 0u; i < ws->ww_count; ++i) {
         if (ws->ww_entries[i].handle == bo->handle) {
            if (ws->ww_entries[i].map != NULL && ws->ww_entries[i].size > 0u) {
               void *probe = NULL;
               ULONG_PTR cnt = 1u;
               DWORD gran = 0u;
               UINT rc = GetWriteWatch(0u, ws->ww_entries[i].map,
                                       (SIZE_T)ws->ww_entries[i].size,
                                       &probe, &cnt, &gran);
               if (rc != 0u || cnt > 0u)
                  need_clean = true;
               if (ResetWriteWatch(ws->ww_entries[i].map,
                                   (SIZE_T)ws->ww_entries[i].size) != 0u) {
                  need_clean = true;
                  ws->ww_entries[i] = ws->ww_entries[ws->ww_count - 1u];
                  ws->ww_count--;
                  __atomic_store_n(&ws->ww_active_count, ws->ww_count,
                                   __ATOMIC_RELEASE);
                  __atomic_store_n(&bo->d3dkmt_ww_tracked, false,
                                   __ATOMIC_RELEASE);
                  ww = false;
               }
            }
            break;
         }
      }
      simple_mtx_unlock(&ws->ww_lock);
   }

   if (need_clean && bo->size > 0u) {
      d3dkmt_ww_publish_barrier(true);
      if (!d3dkmt_ww_invalidate_wb_fallback(ws, bo->uapi_handle, 0u,
                                            bo->size, bo->size)) {
         errno = EIO;
         return -1;
      }
   }

   const bool keep_dirty =
      (bo->_map != NULL && !ww) || ext_dirty;
   __atomic_store_n(&bo->d3dkmt_wb_cpu_dirty, keep_dirty, __ATOMIC_RELEASE);
   return 0;
}

static void
d3dkmt_bo_munmap(struct agx_device *dev, struct agx_bo *bo)
{
   struct agx_d3dkmt_winsys *ws = agx_d3dkmt_ws(dev);

   if (__atomic_load_n(&bo->d3dkmt_ww_tracked, __ATOMIC_ACQUIRE)) {
      simple_mtx_lock(&ws->ww_lock);
      for (uint32_t i = 0u; i < ws->ww_count; ++i) {
         if (ws->ww_entries[i].handle == bo->handle) {
            /* Drain and publish the final dirty pages BEFORE removing the entry
             * and storing ww_active_count so a concurrent submit in
             * d3dkmt_ww_drain_all() cannot observe ww_active_count == 0 and
             * bypass ws->ww_lock before those pages reach explicit_dirty. */
            d3dkmt_ww_drain_entry_locked(dev, ws, &ws->ww_entries[i], true);
            ws->ww_entries[i] = ws->ww_entries[ws->ww_count - 1u];
            ws->ww_count--;
            __atomic_store_n(&ws->ww_active_count, ws->ww_count,
                             __ATOMIC_RELEASE);
            __atomic_store_n(&bo->d3dkmt_ww_tracked, false, __ATOMIC_RELEASE);
            break;
         }
      }
      simple_mtx_unlock(&ws->ww_lock);
   }

   struct agx_kmt_unlock2 unlock = {
      .hDevice = ws->device,
      .hAllocation = bo->uapi_handle,
   };

   ws->fns.Unlock2(&unlock);
   bo->_map = NULL;
   bo->_map_size = 0;
   __atomic_add_fetch(&dev->bo_table_gen, 1u, __ATOMIC_RELEASE);
}

/* Reset WriteWatch on a whole-BO sync and record [bo_va, bo_end) in
 * ws->explicit_dirty under ws->ww_lock (legal order: ws->ww_lock ->
 * ws->explicit_dirty_lock) so the next submit's d3dkmt_ww_drain_all() does not
 * re-drain already-flushed pages while no concurrent write prior to
 * ResetWriteWatch can ever be lost across a concurrent submit. */
static bool
d3dkmt_ww_reset_and_mark_whole_bo(struct agx_device *dev,
                                  struct agx_d3dkmt_winsys *ws,
                                  struct agx_bo *bo, bool is_explicit,
                                  bool is_wb, bool *reset_failed_out)
{
   bool recorded = true;
   bool reset_failed = false;
   bool did_mark = false;

   simple_mtx_lock(&ws->ww_lock);
   for (uint32_t i = 0u; i < ws->ww_count; ++i) {
      if (ws->ww_entries[i].handle == bo->handle) {
         void *map = ws->ww_entries[i].map;
         const size_t map_size = ws->ww_entries[i].size;
         const uint64_t entry_va = ws->ww_entries[i].bo_va;
         const uint64_t entry_end = ws->ww_entries[i].bo_end;
         if (map != NULL && map_size > 0u) {
            if (ResetWriteWatch(map, (SIZE_T)map_size) != 0u) {
               reset_failed = true;
               ws->ww_entries[i] = ws->ww_entries[ws->ww_count - 1u];
               ws->ww_count--;
               __atomic_store_n(&ws->ww_active_count, ws->ww_count,
                                __ATOMIC_RELEASE);
               __atomic_store_n(&bo->d3dkmt_ww_tracked, false,
                                __ATOMIC_RELEASE);
            }
            d3dkmt_ww_publish_barrier(is_wb);
            if (entry_end > entry_va) {
               recorded = d3dkmt_mark_va_cpu_written_tracked(
                  dev, entry_va, entry_end - entry_va, entry_va, entry_end,
                  is_explicit, is_wb);
               did_mark = true;
            }
         }
         break;
      }
   }
   simple_mtx_unlock(&ws->ww_lock);

   if (!did_mark &&
       (is_explicit ||
        __atomic_load_n(&bo->d3dkmt_ww_tracked, __ATOMIC_ACQUIRE)) &&
       bo->va != NULL) {
      recorded = d3dkmt_mark_va_cpu_written_tracked(
         dev, bo->va->addr, bo->size, bo->va->addr, bo->va->addr + bo->size,
         is_explicit, is_wb);
   }
   if (reset_failed_out != NULL)
      *reset_failed_out = reset_failed;
   return recorded;
}

static int
d3dkmt_bo_sync_for_device(struct agx_device *dev, struct agx_bo *bo,
                          size_t offset, size_t size)
{
   struct agx_d3dkmt_winsys *ws = agx_d3dkmt_ws(dev);

   if (bo == NULL || bo->uapi_handle == 0 || offset > bo->size ||
       size > bo->size - offset) {
      errno = EINVAL;
      return -1;
   }
   if (size == 0)
      return 0;

   /* Write-combined BOs (everything without AGX_BO_WRITEBACK) are guaranteed
    * uncached (FlagsWddm2.Cached == 0) in KMD across all segments/chips.
    * When KMD advertises AGXW_IDENTITY_FEAT_DIRECT_WB_COHERENT (hardware
    * IO-coherent chips), direct-mapped WB pages also need no
    * D3DKMTInvalidateCache (explicit dirty ranges are still recorded for KMD
    * shadow sync). When KMD advertises AGXW_IDENTITY_FEAT_DIRECT_WB_CLEAN
    * alongside v6 primary_write_contract, live (refcnt > 0) EXPLICIT_CPU_SYNC
    * WRITEBACK BOs also skip per-flush D3DKMTInvalidateCache: KMD reads
    * MmCached shadow sources via Inner Shareable snoop and batch-cleans direct
    * WB pages in EL1 (DC CVAC) from v6 read_ranges on submit. Unreferenced BOs
    * (refcnt <= 0, e.g. zero_on_reuse before agx_bo_publish()) on non-coherent
    * chips must clean immediately via D3DKMTInvalidateCache so a concurrent
    * overflow_wb_direct submit cannot skip refcnt==0 while pruning their
    * explicit_dirty gen. */
   const bool bo_live = p_atomic_read(&bo->refcnt) > 0;
   const bool is_wb = (bo->flags & AGX_BO_WRITEBACK) != 0;
   const bool is_explicit = (bo->flags & AGX_BO_EXPLICIT_CPU_SYNC) != 0;
   const bool is_ww =
      __atomic_load_n(&bo->d3dkmt_ww_tracked, __ATOMIC_ACQUIRE);
   if (!is_wb || ws->direct_wb_coherent ||
       (dev->direct_wb_clean_supported && is_explicit && bo_live)) {
      if (is_wb && !ws->direct_wb_coherent)
         __atomic_store_n(&bo->d3dkmt_wb_cpu_dirty, true, __ATOMIC_RELEASE);
      d3dkmt_ww_publish_barrier(is_wb);
      bool recorded = true;
      if (offset == 0u && size == bo->size && is_ww) {
         bool reset_failed = false;
         recorded = d3dkmt_ww_reset_and_mark_whole_bo(
            dev, ws, bo, is_explicit, is_wb, &reset_failed);
         if (!bo_live && is_wb && ws->direct_wb_coherent)
            __atomic_store_n(&bo->d3dkmt_wb_cpu_dirty, reset_failed,
                             __ATOMIC_RELEASE);
      } else if ((is_explicit || is_ww) && bo->va != NULL) {
         recorded = d3dkmt_mark_va_cpu_written_tracked(
            dev, bo->va->addr + offset, size, bo->va->addr,
            bo->va->addr + bo->size, is_explicit, is_wb);
      }
      if (!recorded && is_wb && !ws->direct_wb_coherent &&
          !ws->kmd_wb_overflow_clean) {
         d3dkmt_ww_invalidate_wb_fallback(ws, bo->uapi_handle, offset, size,
                                          bo->size);
      }
      return 0;
   }

   if (ws->fns.InvalidateCache == NULL) {
      errno = EIO;
      return -1;
   }
   d3dkmt_ww_publish_barrier(true);
   const struct agx_kmt_invalidatecache invalidate = {
      .hDevice = ws->device,
      .hAllocation = bo->uapi_handle,
      .Offset = offset,
      .Length = size,
   };
   agx_kmt_status st = ws->fns.InvalidateCache(&invalidate);
   if (!AGX_KMT_SUCCESS(st)) {
      agx_d3dkmt_mark_device_lost(ws, NULL);
      return agx_d3dkmt_fail(st);
   }
   if (offset == 0u && size == bo->size && is_ww &&
       (!bo_live || dev->direct_wb_clean_supported)) {
      /* Whole-BO sync: reset WriteWatch and publish [0, bo->size) under
       * ws->ww_lock so neither bo_reuse_prepare() (for !bo_live) nor the next
       * submit's d3dkmt_ww_drain_all() (for bo_live, e.g. hk_UnmapMemory2KHR)
       * re-drains already-flushed pages. */
      bool reset_failed = false;
      (void)d3dkmt_ww_reset_and_mark_whole_bo(dev, ws, bo, is_explicit, true,
                                              &reset_failed);
      if (!bo_live)
         __atomic_store_n(&bo->d3dkmt_wb_cpu_dirty, reset_failed,
                          __ATOMIC_RELEASE);
   } else {
      if (!bo_live && offset == 0u && size == bo->size)
         __atomic_store_n(&bo->d3dkmt_wb_cpu_dirty, false, __ATOMIC_RELEASE);
      if ((is_explicit || is_ww) && bo->va != NULL)
         d3dkmt_mark_va_cpu_written(dev, bo->va->addr + offset, size,
                                    bo->va->addr, bo->va->addr + bo->size,
                                    is_explicit, true);
   }
   return 0;
}

/* Build the coherency declaration from the complete set of live CPU-writable
 * mappings, not from one shader or one command type.  A CPU cannot modify an
 * ordinary BO without Lock2 mapping it; imported/shareable BOs are included
 * even when this winsys did not create the CPU mapping because another API or
 * process may own it.  Whole-BO ranges deliberately trade a bounded amount of
 * cache maintenance for completeness across executable pools, command pools,
 * descriptors, vertex/index/uniform/texture/indirect data, events and buffer
 * device addresses.
 *
 * That is the version-3 rule. Under the version-6 primary-write contract
 * (dev->primary_write_contract) the list names only shared and shareable BOs,
 * whole: on the J813 path the kernel uses the v6 read list for nothing but
 * standard primaries (always shareable), copying each named one in at
 * publication, and refuses a submit when any declared page is unmapped at
 * acquire or remapped before publication. The selection is the one predicate
 * agx_d3dkmt_read_set_names_*() (agx_d3dkmt_core.c, host-tested), so the v3
 * list is exactly what it was. *named_bos counts the BOs named. */
/* 16 KiB pages a sorted range vector touches (the validator's own count). */
static uint64_t
d3dkmt_v6_pages(const struct agxw_submit_read_range *r, uint32_t n)
{
   uint64_t pages = 0;
   for (uint32_t i = 0; i < n; i++)
      pages += ((r[i].gpu_va + r[i].length - 1u) >> 14) - (r[i].gpu_va >> 14) + 1u;
   return pages;
}

static uint64_t
d3dkmt_v6_pw_pages(const struct agx_primary_write_range *r, uint32_t n)
{
   uint64_t pages = 0;
   for (uint32_t i = 0; i < n; i++) {
      if (r[i].size == 0 || r[i].address > UINT64_MAX - r[i].size)
         continue;
      pages += ((r[i].address + r[i].size - 1u) >> 14) - (r[i].address >> 14) + 1u;
   }
   return pages;
}

struct d3dkmt_read_bo_bounds {
   uint64_t bo_va;
   uint64_t bo_end;
};

static inline uint64_t
d3dkmt_range_pages(uint64_t gpu_va, uint64_t length)
{
   return ((gpu_va + length - 1u) >> 14) - (gpu_va >> 14) + 1u;
}

static uint64_t
d3dkmt_v6_cpu_read_pages(const struct agx_cpu_read_range *r, uint32_t n)
{
   uint64_t pages = 0;
   for (uint32_t i = 0; i < n; i++) {
      if (r[i].size == 0 || r[i].address > UINT64_MAX - r[i].size)
         continue;
      pages += d3dkmt_range_pages(r[i].address, r[i].size);
   }
   return pages;
}

static bool
d3dkmt_tracked_read_insert(const struct agxw_va_layout *layout,
                           struct agxw_submit_read_range *ranges,
                           struct d3dkmt_read_bo_bounds *range_bo,
                           uint32_t *count, uint64_t *read_pages,
                           uint64_t gpu_va, uint64_t length,
                           uint64_t bo_va, uint64_t bo_end)
{
   if (length == 0 || gpu_va > UINT64_MAX - length ||
       !agxw_va_layout_range_is_user(layout, gpu_va, length))
      return false;

   const uint64_t new_end = gpu_va + length;
   const bool valid_bo =
      bo_end > bo_va && bo_va <= gpu_va && bo_end >= new_end;
   uint32_t first = 0;
   while (first < *count &&
          ranges[first].gpu_va + ranges[first].length < gpu_va)
      first++;

   /* Fast path: already fully covered by an existing range. */
   if (first < *count && ranges[first].gpu_va <= gpu_va &&
       ranges[first].gpu_va + ranges[first].length >= new_end)
      return true;

   /* Disjoint insertion (requires 1 free slot). */
   if (first == *count || new_end < ranges[first].gpu_va) {
      if (*count >= AGXW_MAX_READ_RANGES_PER_SUBMIT)
         return false;
      const uint64_t add_pages = d3dkmt_range_pages(gpu_va, length);
      if (*read_pages + add_pages > AGXW_MAX_PRIMARY_WRITE_PAGES) {
         *read_pages = d3dkmt_v6_pages(ranges, *count);
         if (*read_pages + add_pages > AGXW_MAX_PRIMARY_WRITE_PAGES)
            return false;
      }
      memmove(&ranges[first + 1], &ranges[first],
              (size_t)(*count - first) * sizeof(*ranges));
      memmove(&range_bo[first + 1], &range_bo[first],
              (size_t)(*count - first) * sizeof(*range_bo));
      ranges[first] = (struct agxw_submit_read_range){gpu_va, length};
      range_bo[first] = valid_bo
                           ? (struct d3dkmt_read_bo_bounds){bo_va, bo_end}
                           : (struct d3dkmt_read_bo_bounds){0, 0};
      (*count)++;
      *read_pages += add_pages;
      return true;
   }

   /* Adjacent or overlapping merge with [first..last): never increases *count. */
   uint64_t merged_start = MIN2(gpu_va, ranges[first].gpu_va);
   uint64_t merged_end =
      MAX2(new_end, ranges[first].gpu_va + ranges[first].length);
   uint64_t old_pages =
      d3dkmt_range_pages(ranges[first].gpu_va, ranges[first].length);
   uint32_t last = first + 1;
   while (last < *count && ranges[last].gpu_va <= merged_end) {
      old_pages += d3dkmt_range_pages(ranges[last].gpu_va, ranges[last].length);
      uint64_t end = ranges[last].gpu_va + ranges[last].length;
      if (end > merged_end)
         merged_end = end;
      last++;
   }
   const uint64_t new_span_pages =
      d3dkmt_range_pages(merged_start, merged_end - merged_start);
   const uint64_t next_pages =
      (*read_pages >= old_pages ? (*read_pages - old_pages) : 0u) + new_span_pages;
   if (next_pages > AGXW_MAX_PRIMARY_WRITE_PAGES) {
      *read_pages = d3dkmt_v6_pages(ranges, *count);
      if ((*read_pages >= old_pages ? (*read_pages - old_pages) : 0u) +
             new_span_pages >
          AGXW_MAX_PRIMARY_WRITE_PAGES)
         return false;
   }

   struct d3dkmt_read_bo_bounds merged_bo = {0, 0};
   if (valid_bo && merged_start >= bo_va && merged_end <= bo_end) {
      merged_bo = (struct d3dkmt_read_bo_bounds){bo_va, bo_end};
   } else if (range_bo[first].bo_end > range_bo[first].bo_va &&
              merged_start >= range_bo[first].bo_va &&
              merged_end <= range_bo[first].bo_end) {
      merged_bo = range_bo[first];
   }
   ranges[first].gpu_va = merged_start;
   ranges[first].length = merged_end - merged_start;
   range_bo[first] = merged_bo;
   if (last > first + 1) {
      memmove(&ranges[first + 1], &ranges[last],
              (size_t)(*count - last) * sizeof(*ranges));
      memmove(&range_bo[first + 1], &range_bo[last],
              (size_t)(*count - last) * sizeof(*range_bo));
      *count -= last - (first + 1);
   }
   *read_pages =
      (*read_pages >= old_pages ? (*read_pages - old_pages) : 0u) + new_span_pages;
   return true;
}

static bool
d3dkmt_tracked_read_add(const struct agxw_va_layout *layout,
                        struct agxw_submit_read_range *ranges,
                        struct d3dkmt_read_bo_bounds *range_bo,
                        uint32_t *count, uint64_t *read_pages,
                        uint64_t gpu_va, uint64_t length,
                        uint64_t bo_va, uint64_t bo_end)
{
   if (d3dkmt_tracked_read_insert(layout, ranges, range_bo, count, read_pages,
                                  gpu_va, length, bo_va, bo_end))
      return true;

   if (*count < AGXW_MAX_READ_RANGES_PER_SUBMIT || length == 0 ||
       gpu_va > UINT64_MAX - length ||
       !agxw_va_layout_range_is_user(layout, gpu_va, length))
      return false;

   /* 256-slot table is full. First try merging incoming into the closest
    * existing range belonging to the SAME BO (never bridging across BOs). */
   const uint64_t e_end = gpu_va + length;
   if (bo_end > bo_va && bo_va <= gpu_va && bo_end >= e_end) {
      uint32_t best_k = UINT32_MAX;
      uint64_t best_gap = UINT64_MAX;
      for (uint32_t k = 0; k < *count; ++k) {
         const uint64_t r0 = ranges[k].gpu_va;
         const uint64_t r1 = r0 + ranges[k].length;
         if (r0 < bo_va || r1 > bo_end)
            continue;
         uint64_t gap = (r1 <= gpu_va) ? (gpu_va - r1)
                                       : ((e_end <= r0) ? (r0 - e_end) : 0);
         if (gap < best_gap) {
            best_gap = gap;
            best_k = k;
         }
      }
      if (best_k != UINT32_MAX) {
         uint64_t lo = MIN2(ranges[best_k].gpu_va, gpu_va);
         uint64_t hi = MAX2(ranges[best_k].gpu_va + ranges[best_k].length, e_end);
         if (d3dkmt_tracked_read_insert(layout, ranges, range_bo, count,
                                        read_pages, lo, hi - lo, bo_va, bo_end))
            return true;
      }
   }

   /* Incoming BO is not yet in ranges[]. Coalesce the closest adjacent pair
    * ALREADY in ranges[] that share the SAME BO to free a slot without ever
    * bridging across unrelated BOs or unmapped VA holes. */
   const uint64_t incoming_pages = d3dkmt_range_pages(gpu_va, length);
   uint32_t best_pair = UINT32_MAX;
   uint64_t best_pair_gap_pages = UINT64_MAX;
   for (uint32_t k = 0; k + 1u < *count; ++k) {
      if (range_bo[k].bo_end <= range_bo[k].bo_va ||
          range_bo[k].bo_va != range_bo[k + 1u].bo_va ||
          range_bo[k].bo_end != range_bo[k + 1u].bo_end)
         continue;
      const uint64_t a0 = ranges[k].gpu_va;
      const uint64_t b1 = ranges[k + 1u].gpu_va + ranges[k + 1u].length;
      if (b1 <= a0 || !agxw_va_layout_range_is_user(layout, a0, b1 - a0))
         continue;
      const uint64_t old_p =
         d3dkmt_range_pages(ranges[k].gpu_va, ranges[k].length) +
         d3dkmt_range_pages(ranges[k + 1u].gpu_va, ranges[k + 1u].length);
      const uint64_t merged_p = d3dkmt_range_pages(a0, b1 - a0);
      const uint64_t gap_p = merged_p > old_p ? (merged_p - old_p) : 0u;
      if (*read_pages + gap_p + incoming_pages > AGXW_MAX_PRIMARY_WRITE_PAGES)
         continue;
      if (gap_p < best_pair_gap_pages) {
         best_pair_gap_pages = gap_p;
         best_pair = k;
      }
   }
   if (best_pair == UINT32_MAX)
      return false;

   ranges[best_pair].length =
      (ranges[best_pair + 1u].gpu_va + ranges[best_pair + 1u].length) -
      ranges[best_pair].gpu_va;
   memmove(&ranges[best_pair + 1u], &ranges[best_pair + 2u],
           (size_t)(*count - (best_pair + 2u)) * sizeof(*ranges));
   memmove(&range_bo[best_pair + 1u], &range_bo[best_pair + 2u],
           (size_t)(*count - (best_pair + 2u)) * sizeof(*range_bo));
   (*count)--;
   *read_pages = d3dkmt_v6_pages(ranges, *count);

   return d3dkmt_tracked_read_insert(layout, ranges, range_bo, count,
                                     read_pages, gpu_va, length, bo_va, bo_end);
}

static bool
d3dkmt_cpu_reads_can_merge(const struct agx_cpu_read_range *dst,
                           uint32_t dst_count,
                           const struct agx_cpu_read_range *src,
                           uint32_t src_count)
{
   if (src_count == 0)
      return true;
   /* Leave headroom in the 256-range / 256 MiB v6 read_ranges budget so
    * deferred batch coalescing never crowds out primary_reads or
    * explicit_dirty ranges into a full KMD CpuAuthShadow sweep. */
   const uint32_t defer_range_cap = AGXW_MAX_READ_RANGES_PER_SUBMIT / 2u;
   const uint64_t defer_page_cap = AGXW_MAX_PRIMARY_WRITE_PAGES / 2u;
   uint32_t extra = 0;
   uint64_t total_pages = d3dkmt_v6_cpu_read_pages(dst, dst_count);
   for (uint32_t i = 0; i < src_count; ++i) {
      if (src[i].size == 0 || src[i].address > UINT64_MAX - src[i].size)
         continue;
      const uint64_t s = src[i].address;
      const uint64_t e = s + src[i].size;
      bool covered = false;
      bool overlaps = false;
      for (uint32_t j = 0; j < dst_count; ++j) {
         const uint64_t ds = dst[j].address;
         const uint64_t de = ds + dst[j].size;
         if (s >= ds && e <= de) {
            covered = true;
            break;
         }
         if (s <= de && e >= ds) {
            overlaps = true;
         }
      }
      if (covered)
         continue;
      if (!overlaps) {
         extra++;
         total_pages += ((e - 1u) >> 14) - (s >> 14) + 1u;
      } else {
         /* Conservative page bound for partial overlaps. */
         total_pages += ((e - 1u) >> 14) - (s >> 14) + 1u;
      }
      if (dst_count + extra > defer_range_cap || total_pages > defer_page_cap)
         return false;
   }
   return true;
}

static void
d3dkmt_cpu_reads_merge_inplace(struct agx_cpu_read_range *dst,
                               uint32_t *dst_count, uint32_t cap,
                               const struct agx_cpu_read_range *src,
                               uint32_t src_count)
{
   for (uint32_t i = 0; i < src_count; ++i) {
      uint64_t start = src[i].address;
      uint64_t size = src[i].size;
      if (!start || !size || size > UINT64_MAX - start)
         continue;
      uint64_t end = start + size;
      uint64_t bo_va = src[i].bo_va;
      uint64_t bo_end = src[i].bo_end;
      bool explicit_sync = src[i].explicit_sync;
      uint32_t first = 0;
      while (first < *dst_count &&
             dst[first].address + dst[first].size < start)
         first++;
      uint32_t last = first;
      while (last < *dst_count && dst[last].address <= end) {
         if (dst[last].address < start)
            start = dst[last].address;
         uint64_t tail = dst[last].address + dst[last].size;
         if (tail > end)
            end = tail;
         explicit_sync = explicit_sync || dst[last].explicit_sync;
         if (!(bo_end > bo_va && dst[last].bo_va == bo_va &&
               dst[last].bo_end == bo_end)) {
            bo_va = 0;
            bo_end = 0;
         }
         last++;
      }
      if (first == last && *dst_count == cap)
         continue;
      memmove(&dst[first + 1], &dst[last],
              (size_t)(*dst_count - last) * sizeof(dst[0]));
      dst[first] = (struct agx_cpu_read_range){
         .address = start,
         .size = end - start,
         .bo_va = (bo_end > bo_va && start >= bo_va && end <= bo_end) ? bo_va : start,
         .bo_end = (bo_end > bo_va && start >= bo_va && end <= bo_end) ? bo_end : end,
         .explicit_sync = explicit_sync,
      };
      *dst_count = *dst_count - (last - first) + 1u;
   }
}

static bool
d3dkmt_cached_range_push(struct agxw_submit_read_range **vec, uint32_t *count,
                         uint32_t *cap, uint64_t addr, uint64_t size)
{
   if (*count == *cap) {
      uint32_t next_cap = *cap ? (*cap * 2u) : 64u;
      struct agxw_submit_read_range *p =
         realloc(*vec, (size_t)next_cap * sizeof(*p));
      if (p == NULL)
         return false;
      *vec = p;
      *cap = next_cap;
   }
   (*vec)[(*count)++] = (struct agxw_submit_read_range){addr, size};
   return true;
}

static bool
d3dkmt_cached_wb_push(struct agx_d3dkmt_cached_wb **vec, uint32_t *count,
                      uint32_t *cap, uint64_t addr, uint64_t size,
                      uint32_t handle, bool private_wb,
                      bool kmd_explicit_sync)
{
   if (*count == *cap) {
      uint32_t next_cap = *cap ? (*cap * 2u) : 64u;
      struct agx_d3dkmt_cached_wb *p =
         realloc(*vec, (size_t)next_cap * sizeof(*p));
      if (p == NULL)
         return false;
      *vec = p;
      *cap = next_cap;
   }
   (*vec)[(*count)++] = (struct agx_d3dkmt_cached_wb){
      addr, size, handle, private_wb, kmd_explicit_sync};
   return true;
}

static inline bool
d3dkmt_bo_is_conservative_writable(const struct agx_d3dkmt_winsys *ws,
                                   const struct agx_bo *bo)
{
   if (bo->refcnt <= 0 || bo->va == NULL || bo->size == 0)
      return false;
   return agx_d3dkmt_bo_is_conservative_writable(
      &ws->policy, bo->flags, bo->_map != NULL, bo->va->addr, bo->size);
}

/* Rebuild the compact live BO interval arrays once per dev->bo_table_gen
 * mutation while holding dev->bo_map_lock, eliminating O(max_handle) scans
 * from steady-state submits. */
static bool
d3dkmt_ensure_bo_cache_locked(struct agx_device *dev,
                              struct agx_d3dkmt_winsys *ws)
{
   uint64_t gen = __atomic_load_n(&dev->bo_table_gen, __ATOMIC_ACQUIRE);
   if (ws->bo_cache_valid && ws->bo_cache_gen == gen)
      return true;

   const int64_t perf_t0 = unlikely(agx_perfstats_on) ? os_time_get_nano() : 0;

   ws->cached_primary_count = 0;
   ws->cached_shader_readable_primary_count = 0;
   ws->cached_mappable_wb_count = 0;
   ws->cached_mappable_wc_count = 0;
   ws->cached_ambient_wb_has_kmd_explicit = false;
   ws->cached_ambient_wc_has_kmd_explicit = false;
   ws->cached_writable_shared_count = 0;
   ws->cached_writable_cpu_count = 0;
   ws->cached_ambient_valid = false;
   ws->cached_ambient_count = 0;
   ws->cached_ambient_pages = 0;
   ws->cached_ambient_dropped_wc = 0;
   ws->cached_ambient_wc_pages = 0;
   ws->cached_ambient_named = 0;

   for (uint32_t handle = 0; handle < dev->max_handle; handle++) {
      struct agx_bo *bo = agx_lookup_bo(dev, handle);
      if (bo->refcnt <= 0 || bo->va == NULL || bo->size == 0)
         continue;
      const uint64_t addr = bo->va->addr;
      const uint64_t size = bo->size;
      if ((bo->flags & AGX_BO_PRIMARY) != 0) {
         if (!d3dkmt_cached_range_push(&ws->cached_primaries,
                                       &ws->cached_primary_count,
                                       &ws->cached_primary_cap, addr, size)) {
            ws->bo_cache_valid = false;
            return false;
         }
         if ((bo->flags & AGX_BO_PRIMARY_SHADER_READABLE) != 0) {
            if (!d3dkmt_cached_range_push(
                   &ws->cached_shader_readable_primaries,
                   &ws->cached_shader_readable_primary_count,
                   &ws->cached_shader_readable_primary_cap, addr, size)) {
               ws->bo_cache_valid = false;
               return false;
            }
         }
         continue;
      }
      if ((bo->flags & AGX_BO_NO_CPU_MAP) != 0)
         continue;
      const bool mapped =
         bo->_map != NULL || (bo->flags & AGX_BO_EXTERNAL_CPU_MAP) != 0;
      const bool shared = (bo->flags & AGX_BO_SHARED) != 0;
      if (d3dkmt_bo_is_conservative_writable(ws, bo)) {
         const bool is_shared_wr =
            (bo->flags & (AGX_BO_SHARED | AGX_BO_SHAREABLE |
                          AGX_BO_EXTERNAL_CPU_MAP)) != 0;
         if (is_shared_wr) {
            if (!d3dkmt_cached_range_push(&ws->cached_writable_shared,
                                          &ws->cached_writable_shared_count,
                                          &ws->cached_writable_shared_cap,
                                          addr, size)) {
               ws->bo_cache_valid = false;
               return false;
            }
         } else {
            if (!d3dkmt_cached_range_push(&ws->cached_writable_cpu,
                                          &ws->cached_writable_cpu_count,
                                          &ws->cached_writable_cpu_cap,
                                          addr, size)) {
               ws->bo_cache_valid = false;
               return false;
            }
         }
      }
      if ((bo->flags & (AGX_BO_READONLY | AGX_BO_EXEC |
                        AGX_BO_EXPLICIT_CPU_SYNC |
                        AGX_BO_NO_AMBIENT_CPU_READ)) == 0 &&
          !__atomic_load_n(&bo->d3dkmt_ww_tracked, __ATOMIC_ACQUIRE) &&
          (mapped || shared)) {
         if ((bo->flags & AGX_BO_WRITEBACK) != 0) {
            const bool private_wb =
               (bo->flags & (AGX_BO_SHARED | AGX_BO_SHAREABLE)) == 0;
            const bool kmd_exp = bo->d3dkmt_kmd_explicit_sync;
            if (kmd_exp)
               ws->cached_ambient_wb_has_kmd_explicit = true;
            if (!d3dkmt_cached_wb_push(&ws->cached_mappable_wb,
                                       &ws->cached_mappable_wb_count,
                                       &ws->cached_mappable_wb_cap,
                                       addr, size, handle, private_wb,
                                       kmd_exp)) {
               ws->bo_cache_valid = false;
               return false;
            }
         } else {
            if (bo->d3dkmt_kmd_explicit_sync)
               ws->cached_ambient_wc_has_kmd_explicit = true;
            if (!d3dkmt_cached_range_push(&ws->cached_mappable_wc,
                                          &ws->cached_mappable_wc_count,
                                          &ws->cached_mappable_wc_cap,
                                          addr, size)) {
               ws->bo_cache_valid = false;
               return false;
            }
         }
      }
   }

   ws->bo_cache_gen = gen;
   ws->bo_cache_valid = true;
   __atomic_store_n(&ws->shader_readable_primary_count,
                    ws->cached_shader_readable_primary_count, __ATOMIC_RELEASE);
   /* Always pre-coalesce ambient WC mappable BOs once per bo_table_gen
    * (independent of wb_track: ambient WB BOs are walked per-submit before
    * merging ambient WC so dirty/untracked direct-mapped WB pages always
    * enter read_ranges for EL1 DC CVAC even when WC exceeds the 256-slot /
    * 16384-page cap). */
   {
      struct d3dkmt_read_bo_bounds amb_bo[AGXW_MAX_READ_RANGES_PER_SUBMIT];
      memset(amb_bo, 0, sizeof(amb_bo));
      uint32_t amb_count = 0u;
      uint64_t amb_pages = 0u;
      uint32_t amb_dropped_wc = 0u;
      uint64_t amb_wc_pages = 0u;
      uint32_t amb_named = 0u;
      for (uint32_t i = ws->cached_mappable_wc_count; i-- > 0;) {
         amb_wc_pages += d3dkmt_range_pages(ws->cached_mappable_wc[i].gpu_va,
                                            ws->cached_mappable_wc[i].length);
         if (d3dkmt_tracked_read_add(
                &ws->policy.layout, ws->cached_ambient_ranges, amb_bo,
                &amb_count, &amb_pages, ws->cached_mappable_wc[i].gpu_va,
                ws->cached_mappable_wc[i].length,
                ws->cached_mappable_wc[i].gpu_va,
                ws->cached_mappable_wc[i].gpu_va +
                   ws->cached_mappable_wc[i].length))
            amb_named++;
         else
            amb_dropped_wc++;
      }
      ws->cached_ambient_count = amb_count;
      ws->cached_ambient_pages = d3dkmt_v6_pages(ws->cached_ambient_ranges, amb_count);
      ws->cached_ambient_dropped_wc = amb_dropped_wc;
      ws->cached_ambient_wc_pages = amb_wc_pages;
      ws->cached_ambient_named = amb_named;
      ws->cached_ambient_valid = true;
   }
   if (perf_t0) {
      p_atomic_inc(&agx_perfstats.readset_rebuilds);
      p_atomic_add(&agx_perfstats.readset_rebuild_ns,
                   (uint64_t)(os_time_get_nano() - perf_t0));
   }
   return true;
}

static int
d3dkmt_read_range_add_coalescing(const struct agxw_va_layout *layout,
                                 struct agxw_submit_read_range *ranges,
                                 uint32_t *count, uint32_t capacity,
                                 uint64_t gpu_va, uint64_t length)
{
   int rc = agx_d3dkmt_read_range_add_layout(layout, ranges, count, capacity,
                                             gpu_va, length);
   if (rc != AGX_D3DKMT_ERR_NOSPACE || *count < 2u)
      return rc;

   uint32_t best = UINT32_MAX;
   uint64_t best_gap = UINT64_MAX;
   for (uint32_t i = 0; i + 1u < *count; ++i) {
      uint64_t end0 = ranges[i].gpu_va + ranges[i].length;
      uint64_t end1 = ranges[i + 1u].gpu_va + ranges[i + 1u].length;
      if (ranges[i + 1u].gpu_va < end0)
         continue;
      uint64_t gap = ranges[i + 1u].gpu_va - end0;
      uint64_t merged_len = end1 - ranges[i].gpu_va;
      if (gap < best_gap &&
          agxw_va_layout_range_is_user(layout, ranges[i].gpu_va, merged_len)) {
         best_gap = gap;
         best = i;
      }
   }
   if (best == UINT32_MAX)
      return rc;

   uint64_t end1 = ranges[best + 1u].gpu_va + ranges[best + 1u].length;
   ranges[best].length = end1 - ranges[best].gpu_va;
   memmove(&ranges[best + 1u], &ranges[best + 2u],
           (size_t)(*count - best - 2u) * sizeof(*ranges));
   (*count)--;
   return agx_d3dkmt_read_range_add_layout(layout, ranges, count, capacity,
                                           gpu_va, length);
}

struct d3dkmt_wb_sync_entry {
   uint32_t handle;
   uint32_t gen;
};

void
agx_d3dkmt_bo_set_cpu_producer(struct agx_device *dev, struct agx_bo *bo,
                               bool enable)
{
   if (dev == NULL || bo == NULL || dev->hdev == NULL)
      return;
   struct agx_d3dkmt_winsys *ws = agx_d3dkmt_ws(dev);
   const uint32_t h = bo->handle;
   simple_mtx_lock(&dev->bo_map_lock);
   if (enable) {
      if (h >= ws->wb_track_cap) {
         uint32_t ncap = ws->wb_track_cap ? ws->wb_track_cap : 256u;
         while (ncap <= h)
            ncap *= 2u;
         void *p = realloc(ws->wb_track, ncap * sizeof(*ws->wb_track));
         if (p == NULL) {
            simple_mtx_unlock(&dev->bo_map_lock);
            return;
         }
         memset((char *)p + ws->wb_track_cap * sizeof(*ws->wb_track), 0,
                (ncap - ws->wb_track_cap) * sizeof(*ws->wb_track));
         ws->wb_track = p;
         ws->wb_track_cap = ncap;
      }
      ws->wb_track[h].cpu_producer = true;
      ws->wb_track[h].flush_gen = 1u;
      ws->wb_track[h].synced_gen = 0u;
   } else if (h < ws->wb_track_cap) {
      ws->wb_track[h].cpu_producer = false;
      ws->wb_track[h].flush_gen = 1u;
      ws->wb_track[h].synced_gen = 0u;
   }
   simple_mtx_unlock(&dev->bo_map_lock);
}

void
agx_d3dkmt_bo_flush_cpu_producer(struct agx_device *dev, struct agx_bo *bo)
{
   if (dev == NULL || bo == NULL || dev->hdev == NULL)
      return;
   struct agx_d3dkmt_winsys *ws = agx_d3dkmt_ws(dev);
   const uint32_t h = bo->handle;
   simple_mtx_lock(&dev->bo_map_lock);
   if (h < ws->wb_track_cap && ws->wb_track[h].cpu_producer)
      ws->wb_track[h].flush_gen++;
   simple_mtx_unlock(&dev->bo_map_lock);
}

void
agx_d3dkmt_bo_set_ambient_cpu_read(struct agx_device *dev, struct agx_bo *bo,
                                   bool enable, bool mark_dirty_once)
{
   if (dev == NULL || bo == NULL || dev->hdev == NULL)
      return;
   struct agx_d3dkmt_winsys *ws = agx_d3dkmt_ws(dev);
   uint64_t dirty_va = 0;
   uint64_t dirty_sz = 0;
   bool dirty_wb = false;
   bool dirty_explicit = false;
   bool changed = false;

   simple_mtx_lock(&dev->bo_map_lock);
   if (enable) {
      enum agx_bo_flags next_flags = bo->flags;
      if ((next_flags & AGX_BO_NO_AMBIENT_CPU_READ) != 0) {
         next_flags &= ~AGX_BO_NO_AMBIENT_CPU_READ;
         changed = true;
      }
      if ((next_flags & AGX_BO_EXTERNAL_CPU_MAP) == 0) {
         next_flags |= AGX_BO_EXTERNAL_CPU_MAP;
         changed = true;
      }
      if (changed)
         __atomic_store_n(&bo->flags, next_flags, __ATOMIC_RELEASE);
      if ((next_flags & AGX_BO_WRITEBACK) != 0)
         __atomic_store_n(&bo->d3dkmt_wb_cpu_dirty, true, __ATOMIC_RELEASE);
      /* Serialize with d3dkmt_bo_mmap()'s WriteWatch registration under
       * ws->ww_lock (legal order: dev->bo_map_lock -> ws->ww_lock ->
       * ws->explicit_dirty_lock) so an externally CPU-mapped BO can never
       * stay WriteWatch-tracked and suppress ambient tracking. */
      simple_mtx_lock(&ws->ww_lock);
      for (uint32_t i = 0u; i < ws->ww_count; ++i) {
         if (ws->ww_entries[i].handle == bo->handle) {
            d3dkmt_ww_drain_entry_locked(dev, ws, &ws->ww_entries[i], true);
            ws->ww_entries[i] = ws->ww_entries[ws->ww_count - 1u];
            ws->ww_count--;
            __atomic_store_n(&ws->ww_active_count, ws->ww_count,
                             __ATOMIC_RELEASE);
            __atomic_store_n(&bo->d3dkmt_ww_tracked, false, __ATOMIC_RELEASE);
            changed = true;
            break;
         }
      }
      simple_mtx_unlock(&ws->ww_lock);
   } else {
      enum agx_bo_flags next_flags = bo->flags;
      if ((next_flags & AGX_BO_NO_AMBIENT_CPU_READ) == 0) {
         next_flags |= AGX_BO_NO_AMBIENT_CPU_READ;
         changed = true;
      }
      if ((next_flags & AGX_BO_EXTERNAL_CPU_MAP) != 0) {
         next_flags &= ~AGX_BO_EXTERNAL_CPU_MAP;
         changed = true;
      }
      if (changed)
         __atomic_store_n(&bo->flags, next_flags, __ATOMIC_RELEASE);
      if (mark_dirty_once && bo->va != NULL && bo->size > 0) {
         dirty_va = bo->va->addr;
         dirty_sz = bo->size;
         dirty_wb = (next_flags & AGX_BO_WRITEBACK) != 0;
         dirty_explicit = (next_flags & AGX_BO_EXPLICIT_CPU_SYNC) != 0 ||
                          bo->d3dkmt_kmd_explicit_sync;
         if (dirty_wb)
            __atomic_store_n(&bo->d3dkmt_wb_cpu_dirty, true, __ATOMIC_RELEASE);
      }
   }
   if (changed)
      __atomic_add_fetch(&dev->bo_table_gen, 1u, __ATOMIC_RELEASE);
   simple_mtx_unlock(&dev->bo_map_lock);

   if (dirty_sz > 0)
      d3dkmt_mark_va_cpu_written(dev, dirty_va, dirty_sz, dirty_va,
                                 dirty_va + dirty_sz, dirty_explicit, dirty_wb);
}

void
agx_d3dkmt_bo_set_conservative_write(struct agx_device *dev, struct agx_bo *bo,
                                     bool enable)
{
   if (dev == NULL || bo == NULL || dev->hdev == NULL)
      return;
   bool changed = false;
   simple_mtx_lock(&dev->bo_map_lock);
   if (enable) {
      if ((bo->flags & AGX_BO_NO_CONSERVATIVE_WRITE) != 0) {
         bo->flags &= ~AGX_BO_NO_CONSERVATIVE_WRITE;
         changed = true;
      }
   } else {
      if ((bo->flags & AGX_BO_NO_CONSERVATIVE_WRITE) == 0) {
         bo->flags |= AGX_BO_NO_CONSERVATIVE_WRITE;
         changed = true;
      }
   }
   if (changed)
      __atomic_add_fetch(&dev->bo_table_gen, 1u, __ATOMIC_RELEASE);
   simple_mtx_unlock(&dev->bo_map_lock);
}

void
agx_d3dkmt_bo_mark_primary_shader_readable(struct agx_device *dev,
                                           struct agx_bo *bo)
{
   if (dev == NULL || bo == NULL || dev->hdev == NULL)
      return;
   if ((bo->flags & AGX_BO_PRIMARY) == 0 ||
       (bo->flags & AGX_BO_PRIMARY_SHADER_READABLE) != 0)
      return;
   struct agx_d3dkmt_winsys *ws = agx_d3dkmt_ws(dev);
   simple_mtx_lock(&dev->bo_map_lock);
   if ((bo->flags & AGX_BO_PRIMARY) != 0 &&
       (bo->flags & AGX_BO_PRIMARY_SHADER_READABLE) == 0) {
      bo->flags |= AGX_BO_PRIMARY_SHADER_READABLE;
      __atomic_add_fetch(&ws->shader_readable_primary_count, 1u,
                         __ATOMIC_RELEASE);
      __atomic_add_fetch(&dev->bo_table_gen, 1u, __ATOMIC_RELEASE);
   }
   simple_mtx_unlock(&dev->bo_map_lock);
}

static void
d3dkmt_wb_sync_commit(struct agx_device *dev,
                      const struct d3dkmt_wb_sync_entry *entries,
                      uint32_t count)
{
   if (count == 0u)
      return;
   struct agx_d3dkmt_winsys *ws = agx_d3dkmt_ws(dev);
   simple_mtx_lock(&dev->bo_map_lock);
   for (uint32_t i = 0; i < count; i++) {
      uint32_t h = entries[i].handle;
      if (h >= ws->wb_track_cap || !ws->wb_track[h].cpu_producer)
         continue;
      if ((int32_t)(entries[i].gen - ws->wb_track[h].synced_gen) > 0)
         ws->wb_track[h].synced_gen = entries[i].gen;
   }
   simple_mtx_unlock(&dev->bo_map_lock);
}

static inline void
d3dkmt_explicit_dirty_note_overflow_locked(struct agx_d3dkmt_winsys *ws,
                                           bool explicit_sync,
                                           bool is_writeback, uint64_t gen)
{
   if (explicit_sync) {
      if (gen > ws->explicit_dirty_overflow_explicit_gen)
         ws->explicit_dirty_overflow_explicit_gen = gen;
   } else if (is_writeback) {
      if (gen > ws->explicit_dirty_overflow_wb_gen)
         ws->explicit_dirty_overflow_wb_gen = gen;
   } else {
      if (gen > ws->explicit_dirty_overflow_wc_gen)
         ws->explicit_dirty_overflow_wc_gen = gen;
   }
   if (is_writeback && gen > ws->explicit_dirty_overflow_wb_direct_gen)
      ws->explicit_dirty_overflow_wb_direct_gen = gen;
}

static void
d3dkmt_explicit_dirty_invalidate(struct agx_d3dkmt_winsys *ws,
                                 uint64_t gpu_va, uint64_t size)
{
   if (ws == NULL || size == 0 || gpu_va > UINT64_MAX - size)
      return;
   const uint64_t inv_start = gpu_va & ~UINT64_C(0x3fff);
   const uint64_t raw_end = gpu_va + size;
   if (raw_end > UINT64_MAX - UINT64_C(0x3fff))
      return;
   const uint64_t inv_end = (raw_end + UINT64_C(0x3fff)) & ~UINT64_C(0x3fff);
   if (inv_end <= inv_start)
      return;

   simple_mtx_lock(&ws->explicit_dirty_lock);
   if (ws->explicit_dirty_count == 0) {
      simple_mtx_unlock(&ws->explicit_dirty_lock);
      return;
   }
   uint32_t w = 0;
   const uint32_t orig_count = ws->explicit_dirty_count;
   struct agx_d3dkmt_dirty_range splits[32];
   uint32_t split_count = 0;
   for (uint32_t i = 0; i < orig_count; ++i) {
      struct agx_d3dkmt_dirty_range e = ws->explicit_dirty[i];
      const uint64_t e_start = e.gpu_va;
      const uint64_t e_end = e_start + e.length;
      if (e_end <= inv_start || e_start >= inv_end) {
         ws->explicit_dirty[w++] = e;
         continue;
      }
      if (inv_start <= e_start && inv_end >= e_end) {
         continue;
      }
      if (inv_start <= e_start) {
         e.gpu_va = inv_end;
         e.length = e_end - inv_end;
         ws->explicit_dirty[w++] = e;
      } else if (inv_end >= e_end) {
         e.length = inv_start - e_start;
         ws->explicit_dirty[w++] = e;
      } else {
         e.length = inv_start - e_start;
         ws->explicit_dirty[w++] = e;
         if (split_count < ARRAY_SIZE(splits)) {
            splits[split_count++] = (struct agx_d3dkmt_dirty_range){
               .gpu_va = inv_end,
               .length = e_end - inv_end,
               .bo_va = e.bo_va,
               .bo_end = e.bo_end,
               .gen = e.gen,
               .explicit_sync = e.explicit_sync,
               .is_writeback = e.is_writeback,
            };
         } else {
            d3dkmt_explicit_dirty_note_overflow_locked(
               ws, e.explicit_sync, e.is_writeback, e.gen);
         }
      }
   }
   /* Insert splits while preserving ascending gen order in explicit_dirty[]. */
   for (uint32_t s = 0; s < split_count; ++s) {
      if (w < AGX_D3DKMT_EXPLICIT_DIRTY_MAX) {
         uint32_t pos = w;
         while (pos > 0 && ws->explicit_dirty[pos - 1u].gen > splits[s].gen)
            pos--;
         if (pos < w) {
            memmove(&ws->explicit_dirty[pos + 1u], &ws->explicit_dirty[pos],
                    (size_t)(w - pos) * sizeof(ws->explicit_dirty[0]));
         }
         ws->explicit_dirty[pos] = splits[s];
         w++;
      } else {
         d3dkmt_explicit_dirty_note_overflow_locked(
            ws, splits[s].explicit_sync, splits[s].is_writeback, splits[s].gen);
      }
   }
   ws->explicit_dirty_count = w;
   __atomic_add_fetch(&ws->explicit_dirty_cache_epoch, 1u, __ATOMIC_SEQ_CST);
   simple_mtx_unlock(&ws->explicit_dirty_lock);
}

#define D3DKMT_DIRTY_MAX_ENTRY_BYTES (UINT64_C(64) * 1024u * 1024u)
#define D3DKMT_TLS_DIRTY_SLOTS 8u

struct d3dkmt_tls_dirty_slot {
   uint64_t ws_id;
   uint64_t epoch;
   uint64_t start;
   uint64_t end;
   uint8_t explicit_sync;
   uint8_t is_writeback;
};

static uint64_t g_d3dkmt_ws_instance_seq = 0;
static __thread struct d3dkmt_tls_dirty_slot
   tls_dirty_cache[D3DKMT_TLS_DIRTY_SLOTS];
static __thread uint32_t tls_dirty_next = 0;

static inline bool
d3dkmt_tls_dirty_cache_hit(uint64_t ws_id, uint64_t epoch,
                           uint64_t start, uint64_t end,
                           bool is_explicit_sync, bool is_writeback)
{
   uint8_t ex = is_explicit_sync ? 1u : 0u;
   uint8_t wb = is_writeback ? 1u : 0u;
   for (uint32_t i = 0; i < D3DKMT_TLS_DIRTY_SLOTS; i++) {
      const struct d3dkmt_tls_dirty_slot *s = &tls_dirty_cache[i];
      if (s->ws_id == ws_id && s->epoch == epoch && s->explicit_sync == ex &&
          s->is_writeback == wb && start >= s->start && end <= s->end)
         return true;
   }
   return false;
}

static inline void
d3dkmt_tls_dirty_cache_store(uint64_t ws_id, uint64_t epoch,
                             uint64_t start, uint64_t end,
                             bool is_explicit_sync, bool is_writeback)
{
   uint8_t ex = is_explicit_sync ? 1u : 0u;
   uint8_t wb = is_writeback ? 1u : 0u;
   for (uint32_t i = 0; i < D3DKMT_TLS_DIRTY_SLOTS; i++) {
      struct d3dkmt_tls_dirty_slot *s = &tls_dirty_cache[i];
      if (s->ws_id == ws_id && s->epoch == epoch && s->explicit_sync == ex &&
          s->is_writeback == wb && !(end < s->start || start > s->end)) {
         if (start < s->start) s->start = start;
         if (end > s->end) s->end = end;
         return;
      }
   }
   uint32_t idx = tls_dirty_next++ & (D3DKMT_TLS_DIRTY_SLOTS - 1u);
   tls_dirty_cache[idx] = (struct d3dkmt_tls_dirty_slot){
      .ws_id = ws_id,
      .epoch = epoch,
      .start = start,
      .end = end,
      .explicit_sync = ex,
      .is_writeback = wb,
   };
}

static int
d3dkmt_dirty_cmp_bo(const void *pa, const void *pb)
{
   const struct agx_d3dkmt_dirty_range *a = pa;
   const struct agx_d3dkmt_dirty_range *b = pb;
   if (a->explicit_sync != b->explicit_sync)
      return a->explicit_sync ? -1 : 1;
   if (a->bo_va != b->bo_va)
      return (a->bo_va < b->bo_va) ? -1 : 1;
   if (a->bo_end != b->bo_end)
      return (a->bo_end < b->bo_end) ? -1 : 1;
   if (a->gpu_va != b->gpu_va)
      return (a->gpu_va < b->gpu_va) ? -1 : 1;
   return (a->gen < b->gen) ? -1 : (a->gen > b->gen ? 1 : 0);
}

static int
d3dkmt_dirty_cmp_gen(const void *pa, const void *pb)
{
   const struct agx_d3dkmt_dirty_range *a = pa;
   const struct agx_d3dkmt_dirty_range *b = pb;
   return (a->gen < b->gen) ? -1 : (a->gen > b->gen ? 1 : 0);
}

static bool
d3dkmt_mark_va_cpu_written_chunk(struct agx_device *dev, uint64_t gpu_va,
                                 uint64_t size, uint64_t bo_va,
                                 uint64_t bo_end, bool is_explicit_sync,
                                 bool is_writeback)
{
   struct agx_d3dkmt_winsys *ws = agx_d3dkmt_ws(dev);
   if (gpu_va > UINT64_MAX - size)
      return true;
   const uint64_t start = gpu_va & ~UINT64_C(0x3fff);
   const uint64_t raw_end = gpu_va + size;
   if (raw_end > UINT64_MAX - UINT64_C(0x3fff))
      return true;
   const uint64_t end = (raw_end + UINT64_C(0x3fff)) & ~UINT64_C(0x3fff);
   const uint64_t length = end - start;
   if (length == 0 ||
       !agxw_va_layout_range_is_user(&ws->policy.layout, start, length))
      return true;

   /* Lock-free TLS fast path: if this thread already marked [start, end) in
    * the current drain/invalidate epoch, the unsubmitted entry is already live
    * in ws->explicit_dirty[]. Full SEQ_CST fence orders prior CPU writes to
    * [start, end) before loading explicit_dirty_cache_epoch so a concurrent
    * drain cannot race past our stores on weakly-ordered ARM64. */
   __atomic_thread_fence(__ATOMIC_SEQ_CST);
   const uint64_t cur_epoch =
      __atomic_load_n(&ws->explicit_dirty_cache_epoch, __ATOMIC_ACQUIRE);
   if (d3dkmt_tls_dirty_cache_hit(ws->ws_instance_id, cur_epoch, start, end,
                                  is_explicit_sync, is_writeback))
      return true;

   uint64_t norm_bo_va = 0u;
   uint64_t norm_bo_end = 0u;
   if (bo_end > bo_va) {
      norm_bo_va = bo_va & ~UINT64_C(0x3fff);
      norm_bo_end = (bo_end <= UINT64_MAX - UINT64_C(0x3fff))
                       ? ((bo_end + UINT64_C(0x3fff)) & ~UINT64_C(0x3fff))
                       : end;
      if (norm_bo_va > start)
         norm_bo_va = start;
      if (norm_bo_end < end)
         norm_bo_end = end;
   }

   simple_mtx_lock(&ws->explicit_dirty_lock);
   const uint64_t retired = ws->explicit_dirty_retired_gen;
   const uint64_t freeze = MAX2(ws->explicit_dirty_submitted_gen,
                                ws->explicit_dirty_clean_freeze_gen);
   /* In-lock fast path: if another thread already recorded an unsubmitted
    * entry covering [start, end) in the same sync/cache class, cache it in TLS
    * and return without bumping explicit_dirty_gen or compacting the table. */
   for (uint32_t i = 0; i < ws->explicit_dirty_count; ++i) {
      const struct agx_d3dkmt_dirty_range *e = &ws->explicit_dirty[i];
      if (e->gen > retired && e->gen > freeze &&
          e->explicit_sync == is_explicit_sync &&
          e->is_writeback == is_writeback &&
          e->gpu_va <= start && e->gpu_va + e->length >= end) {
         const uint64_t post_epoch =
            __atomic_load_n(&ws->explicit_dirty_cache_epoch, __ATOMIC_RELAXED);
         const uint64_t e_start = e->gpu_va;
         const uint64_t e_end = e->gpu_va + e->length;
         simple_mtx_unlock(&ws->explicit_dirty_lock);
         d3dkmt_tls_dirty_cache_store(ws->ws_instance_id, post_epoch,
                                      e_start, e_end, is_explicit_sync,
                                      is_writeback);
         return true;
      }
   }
   const uint64_t gen = ++ws->explicit_dirty_gen;
   uint64_t m_start = start;
   uint64_t m_end = end;
   /* Coalesce adjacent/overlapping unsubmitted entries within the same BO (or
    * adjacent fallback ranges lacking BO bounds) up to 64 MiB so sequential
    * descriptor, command, and upload writes during a frame stay compact without
    * ever merging across already-submitted frames, bridging unmapped VA holes,
    * or forming an entry too large for a single 256 MiB v6 read_ranges budget. */
   bool grew;
   do {
      grew = false;
      for (uint32_t i = 0; i < ws->explicit_dirty_count; ++i) {
         struct agx_d3dkmt_dirty_range *e = &ws->explicit_dirty[i];
         if (e->gen <= retired || e->gen <= freeze ||
             e->explicit_sync != is_explicit_sync ||
             e->is_writeback != is_writeback)
            continue;
         const uint64_t e_end = e->gpu_va + e->length;
         if (e->gpu_va > m_end || m_start > e_end)
            continue;
         const bool same_bo = (norm_bo_end > norm_bo_va &&
                               e->bo_va == norm_bo_va && e->bo_end == norm_bo_end);
         const bool e_is_point = (e->bo_end <= e->bo_va ||
                                  (e->bo_va == e->gpu_va && e->bo_end == e_end));
         const bool m_is_point = (norm_bo_end <= norm_bo_va ||
                                  (norm_bo_va == m_start && norm_bo_end == m_end));
         if (!same_bo && !e_is_point && !m_is_point)
            continue;
         uint64_t new_start = MIN2(m_start, e->gpu_va);
         uint64_t new_end = MAX2(m_end, e_end);
         if (new_end - new_start > D3DKMT_DIRTY_MAX_ENTRY_BYTES)
            continue;
         if (!same_bo) {
            if (!m_is_point && new_start >= norm_bo_va && new_end <= norm_bo_end) {
               /* Keep m's real BO bounds when e lies inside it. */
            } else if (!e_is_point && new_start >= e->bo_va && new_end <= e->bo_end) {
               norm_bo_va = e->bo_va;
               norm_bo_end = e->bo_end;
            } else {
               norm_bo_va = 0u;
               norm_bo_end = 0u;
            }
         }
         if (new_start != m_start || new_end != m_end) {
            m_start = new_start;
            m_end = new_end;
            grew = true;
         }
      }
   } while (grew);

   uint32_t write_idx = 0;
   /* Prune already-retired entries and drop entries completely superseded by
    * [m_start, m_end). Preserves ascending gen order. */
   for (uint32_t i = 0; i < ws->explicit_dirty_count; ++i) {
      struct agx_d3dkmt_dirty_range *e = &ws->explicit_dirty[i];
      if (e->gen <= retired)
         continue;
      if (e->explicit_sync == is_explicit_sync &&
          e->is_writeback == is_writeback) {
         const uint64_t e_end = e->gpu_va + e->length;
         if (e->gpu_va >= m_start && e_end <= m_end)
            continue;
      }
      if (write_idx != i)
         ws->explicit_dirty[write_idx] = *e;
      write_idx++;
   }
   ws->explicit_dirty_count = write_idx;

   bool cache_in_tls = false;
   bool recorded = true;
   if (ws->explicit_dirty_count < AGX_D3DKMT_EXPLICIT_DIRTY_MAX) {
      ws->explicit_dirty[ws->explicit_dirty_count++] =
         (struct agx_d3dkmt_dirty_range){
            .gpu_va = m_start,
            .length = m_end - m_start,
            .bo_va = norm_bo_va,
            .bo_end = norm_bo_end,
            .gen = gen,
            .explicit_sync = is_explicit_sync,
            .is_writeback = is_writeback,
         };
      cache_in_tls = true;
   } else {
      __atomic_add_fetch(&ws->explicit_dirty_cache_epoch, 1u, __ATOMIC_SEQ_CST);
      /* Table full: first try coalescing incoming into the closest existing
       * entry of the SAME BO and same sync/cache class (bounded to 64 MiB),
       * then pair-coalescing the closest two existing entries sharing a BO to
       * free a slot — always preserving strictly ascending gen order so
       * d3dkmt_explicit_dirty_drain() can never starve an older gen. */
      uint32_t same_idx = UINT32_MAX;
      uint64_t same_gap = UINT64_MAX;
      if (norm_bo_end > norm_bo_va) {
         for (uint32_t i = 0; i < ws->explicit_dirty_count; ++i) {
            struct agx_d3dkmt_dirty_range *e = &ws->explicit_dirty[i];
            if (e->explicit_sync != is_explicit_sync ||
                e->is_writeback != is_writeback ||
                e->bo_va != norm_bo_va || e->bo_end != norm_bo_end)
               continue;
            uint64_t e0 = e->gpu_va, e1 = e0 + e->length;
            uint64_t lo = MIN2(e0, m_start);
            uint64_t hi = MAX2(e1, m_end);
            if (hi - lo > D3DKMT_DIRTY_MAX_ENTRY_BYTES)
               continue;
            uint64_t gap = (e1 <= m_start) ? (m_start - e1) :
                           ((m_end <= e0) ? (e0 - m_end) : 0);
            if (gap < same_gap) {
               same_gap = gap;
               same_idx = i;
            }
         }
      }
      if (same_idx != UINT32_MAX) {
         struct agx_d3dkmt_dirty_range merged = ws->explicit_dirty[same_idx];
         uint64_t lo = MIN2(merged.gpu_va, m_start);
         uint64_t hi = MAX2(merged.gpu_va + merged.length, m_end);
         merged.gpu_va = lo;
         merged.length = hi - lo;
         merged.gen = gen;
         const uint32_t cnt = ws->explicit_dirty_count;
         if (same_idx + 1u < cnt) {
            memmove(&ws->explicit_dirty[same_idx],
                    &ws->explicit_dirty[same_idx + 1u],
                    (size_t)(cnt - same_idx - 1u) * sizeof(ws->explicit_dirty[0]));
         }
         ws->explicit_dirty[cnt - 1u] = merged;
      } else {
         uint32_t best_a = UINT32_MAX, best_b = UINT32_MAX;
         uint64_t best_gap = UINT64_MAX;
         for (uint32_t i = 0; i < ws->explicit_dirty_count; ++i) {
            const struct agx_d3dkmt_dirty_range *a = &ws->explicit_dirty[i];
            if (a->bo_end <= a->bo_va)
               continue;
            for (uint32_t j = i + 1; j < ws->explicit_dirty_count; ++j) {
               const struct agx_d3dkmt_dirty_range *b = &ws->explicit_dirty[j];
               if (a->explicit_sync != b->explicit_sync ||
                   a->is_writeback != b->is_writeback ||
                   a->bo_va != b->bo_va || a->bo_end != b->bo_end)
                  continue;
               uint64_t a0 = a->gpu_va, a1 = a0 + a->length;
               uint64_t b0 = b->gpu_va, b1 = b0 + b->length;
               uint64_t lo = MIN2(a0, b0);
               uint64_t hi = MAX2(a1, b1);
               if (hi - lo > D3DKMT_DIRTY_MAX_ENTRY_BYTES)
                  continue;
               uint64_t gap = (a1 <= b0) ? (b0 - a1) : ((b1 <= a0) ? (a0 - b1) : 0);
               if (gap < best_gap) {
                  best_gap = gap;
                  best_a = i;
                  best_b = j;
               }
            }
         }
         if (best_a != UINT32_MAX) {
            /* best_a < best_b so best_b.gen >= best_a.gen; merge into best_b
             * to preserve ascending gen order, remove best_a, append incoming
             * at tail with the new highest gen. */
            uint64_t a0 = ws->explicit_dirty[best_a].gpu_va;
            uint64_t a1 = a0 + ws->explicit_dirty[best_a].length;
            uint64_t b0 = ws->explicit_dirty[best_b].gpu_va;
            uint64_t b1 = b0 + ws->explicit_dirty[best_b].length;
            uint64_t lo = MIN2(a0, b0);
            uint64_t hi = MAX2(a1, b1);
            ws->explicit_dirty[best_b].gpu_va = lo;
            ws->explicit_dirty[best_b].length = hi - lo;
            if (ws->explicit_dirty[best_a].gen > ws->explicit_dirty[best_b].gen)
               ws->explicit_dirty[best_b].gen = ws->explicit_dirty[best_a].gen;
            const uint32_t cnt = ws->explicit_dirty_count;
            if (best_a + 1u < cnt) {
               memmove(&ws->explicit_dirty[best_a],
                       &ws->explicit_dirty[best_a + 1u],
                       (size_t)(cnt - best_a - 1u) * sizeof(ws->explicit_dirty[0]));
            }
            ws->explicit_dirty[cnt - 1u] = (struct agx_d3dkmt_dirty_range){
               .gpu_va = m_start,
               .length = m_end - m_start,
               .bo_va = norm_bo_va,
               .bo_end = norm_bo_end,
               .gen = gen,
               .explicit_sync = is_explicit_sync,
               .is_writeback = is_writeback,
            };
         } else if (!is_writeback) {
            /* Non-WB (WC) ranges do not need EL1 DC CVAC on direct pages;
             * failing closed via the class-specific overflow generation causes
             * the next submit to request only the matching KMD shadow sweep
             * without evicting WB ranges. */
            if (is_explicit_sync)
               ws->explicit_dirty_overflow_explicit_gen = gen;
            else
               ws->explicit_dirty_overflow_wc_gen = gen;
            recorded = false;
         } else {
            /* WB ranges may reside on direct-mapped WB pages that require EL1
             * DC CVAC via read_ranges: evict non-WB entries (which are covered
             * by the matching KMD shadow sweep) to make room for this WB entry
             * while keeping WB entries in gen order. */
            uint32_t kept = 0;
            bool evicted_explicit = false;
            bool evicted_wc = false;
            for (uint32_t i = 0; i < ws->explicit_dirty_count; ++i) {
               if (ws->explicit_dirty[i].is_writeback) {
                  if (kept != i)
                     ws->explicit_dirty[kept] = ws->explicit_dirty[i];
                  kept++;
               } else if (ws->explicit_dirty[i].explicit_sync) {
                  evicted_explicit = true;
               } else {
                  evicted_wc = true;
               }
            }
            if (evicted_explicit)
               ws->explicit_dirty_overflow_explicit_gen = gen;
            if (evicted_wc)
               ws->explicit_dirty_overflow_wc_gen = gen;
            if (kept < ws->explicit_dirty_count) {
               ws->explicit_dirty_count = kept;
               ws->explicit_dirty[ws->explicit_dirty_count++] =
                  (struct agx_d3dkmt_dirty_range){
                     .gpu_va = m_start,
                     .length = m_end - m_start,
                     .bo_va = norm_bo_va,
                     .bo_end = norm_bo_end,
                     .gen = gen,
                     .explicit_sync = is_explicit_sync,
                     .is_writeback = true,
                  };
            } else {
               /* All AGX_D3DKMT_EXPLICIT_DIRTY_MAX slots hold WB entries.
                * Under WB saturation, relax the same-BO merge cap from 64 MiB
                * to 128 MiB (half the 256 MiB v6 read_ranges budget so a single
                * entry still coexists with primary/command ranges) and collapse
                * scattered same-BO WB ranges in O(N log N) instead of dropping
                * direct-mapped WB spans after WRITE_WATCH_FLAG_RESET. */
               const uint64_t wb_collapse_max =
                  D3DKMT_DIRTY_MAX_ENTRY_BYTES * UINT64_C(2);
               uint32_t wb_same_idx = UINT32_MAX;
               uint64_t wb_same_gap = UINT64_MAX;
               if (norm_bo_end > norm_bo_va) {
                  for (uint32_t i = 0; i < ws->explicit_dirty_count; ++i) {
                     const struct agx_d3dkmt_dirty_range *e = &ws->explicit_dirty[i];
                     if (e->explicit_sync != is_explicit_sync ||
                         e->bo_va != norm_bo_va || e->bo_end != norm_bo_end)
                        continue;
                     uint64_t e0 = e->gpu_va, e1 = e0 + e->length;
                     uint64_t lo = MIN2(e0, m_start);
                     uint64_t hi = MAX2(e1, m_end);
                     if (hi - lo > wb_collapse_max)
                        continue;
                     uint64_t gap = (e1 <= m_start) ? (m_start - e1) :
                                    ((m_end <= e0) ? (e0 - m_end) : 0);
                     if (gap < wb_same_gap) {
                        wb_same_gap = gap;
                        wb_same_idx = i;
                     }
                  }
               }
               if (wb_same_idx != UINT32_MAX) {
                  struct agx_d3dkmt_dirty_range merged =
                     ws->explicit_dirty[wb_same_idx];
                  uint64_t lo = MIN2(merged.gpu_va, m_start);
                  uint64_t hi = MAX2(merged.gpu_va + merged.length, m_end);
                  merged.gpu_va = lo;
                  merged.length = hi - lo;
                  merged.gen = gen;
                  const uint32_t cnt = ws->explicit_dirty_count;
                  if (wb_same_idx + 1u < cnt) {
                     memmove(&ws->explicit_dirty[wb_same_idx],
                             &ws->explicit_dirty[wb_same_idx + 1u],
                             (size_t)(cnt - wb_same_idx - 1u) *
                                sizeof(ws->explicit_dirty[0]));
                  }
                  ws->explicit_dirty[cnt - 1u] = merged;
               } else {
                  qsort(ws->explicit_dirty, ws->explicit_dirty_count,
                        sizeof(ws->explicit_dirty[0]), d3dkmt_dirty_cmp_bo);
                  uint32_t out = 0;
                  for (uint32_t i = 0; i < ws->explicit_dirty_count; ++i) {
                     struct agx_d3dkmt_dirty_range cur = ws->explicit_dirty[i];
                     if (out > 0) {
                        struct agx_d3dkmt_dirty_range *prev =
                           &ws->explicit_dirty[out - 1u];
                        if (prev->explicit_sync == cur.explicit_sync &&
                            prev->bo_end > prev->bo_va &&
                            prev->bo_va == cur.bo_va &&
                            prev->bo_end == cur.bo_end) {
                           uint64_t p0 = prev->gpu_va;
                           uint64_t p1 = p0 + prev->length;
                           uint64_t c1 = cur.gpu_va + cur.length;
                           uint64_t hi = MAX2(p1, c1);
                           if (hi - p0 <= wb_collapse_max) {
                              prev->length = hi - p0;
                              if (cur.gen > prev->gen)
                                 prev->gen = cur.gen;
                              continue;
                           }
                        }
                     }
                     ws->explicit_dirty[out++] = cur;
                  }
                  ws->explicit_dirty_count = out;
                  qsort(ws->explicit_dirty, ws->explicit_dirty_count,
                        sizeof(ws->explicit_dirty[0]), d3dkmt_dirty_cmp_gen);
                  if (ws->explicit_dirty_count < AGX_D3DKMT_EXPLICIT_DIRTY_MAX) {
                     ws->explicit_dirty[ws->explicit_dirty_count++] =
                        (struct agx_d3dkmt_dirty_range){
                           .gpu_va = m_start,
                           .length = m_end - m_start,
                           .bo_va = norm_bo_va,
                           .bo_end = norm_bo_end,
                           .gen = gen,
                           .explicit_sync = is_explicit_sync,
                           .is_writeback = true,
                        };
                  } else {
                     /* > 4096 distinct WB BOs/128 MiB buckets saturated the
                      * table: flag direct-WB overflow so callers and the next
                      * submit clean direct-mapped WB pages via InvalidateCache
                      * in addition to KMD's shadow sweep. */
                     ws->explicit_dirty_overflow_wb_direct_gen = gen;
                     if (is_explicit_sync)
                        ws->explicit_dirty_overflow_explicit_gen = gen;
                     else
                        ws->explicit_dirty_overflow_wb_gen = gen;
                     recorded = false;
                  }
               }
            }
         }
      }
   }
   const uint64_t post_epoch =
      __atomic_load_n(&ws->explicit_dirty_cache_epoch, __ATOMIC_RELAXED);
   simple_mtx_unlock(&ws->explicit_dirty_lock);
   if (cache_in_tls) {
      d3dkmt_tls_dirty_cache_store(ws->ws_instance_id, post_epoch,
                                   m_start, m_end, is_explicit_sync,
                                   is_writeback);
   }
   return recorded;
}

static bool
d3dkmt_mark_va_cpu_written_tracked(struct agx_device *dev, uint64_t gpu_va,
                                   uint64_t size, uint64_t bo_va,
                                   uint64_t bo_end, bool is_explicit_sync,
                                   bool is_writeback)
{
   if (dev == NULL || !dev->primary_write_contract || dev->hdev == NULL ||
       size == 0 || gpu_va > UINT64_MAX - size)
      return true;
   const uint64_t start = gpu_va & ~UINT64_C(0x3fff);
   const uint64_t raw_end = gpu_va + size;
   if (raw_end > UINT64_MAX - UINT64_C(0x3fff))
      return true;
   const uint64_t end = (raw_end + UINT64_C(0x3fff)) & ~UINT64_C(0x3fff);
   uint64_t cur = start;
   bool all_recorded = true;
   while (cur < end) {
      uint64_t rem = end - cur;
      uint64_t chunk = rem > D3DKMT_DIRTY_MAX_ENTRY_BYTES
                          ? D3DKMT_DIRTY_MAX_ENTRY_BYTES
                          : rem;
      if (!d3dkmt_mark_va_cpu_written_chunk(dev, cur, chunk, bo_va, bo_end,
                                            is_explicit_sync, is_writeback))
         all_recorded = false;
      cur += chunk;
   }
   return all_recorded;
}

static void
d3dkmt_mark_va_cpu_written(struct agx_device *dev, uint64_t gpu_va,
                           uint64_t size, uint64_t bo_va, uint64_t bo_end,
                           bool is_explicit_sync, bool is_writeback)
{
   (void)d3dkmt_mark_va_cpu_written_tracked(dev, gpu_va, size, bo_va, bo_end,
                                            is_explicit_sync, is_writeback);
}

struct d3dkmt_skipped_wb_span {
   uint64_t gpu_va;
   uint64_t length;
   uint64_t bo_va;
   uint64_t bo_end;
   uint64_t gen;
};

struct d3dkmt_skipped_wb_list {
   struct d3dkmt_skipped_wb_span *items;
   uint32_t count;
   uint32_t cap;
   bool oom;
};

static bool
d3dkmt_skipped_wb_push(struct d3dkmt_skipped_wb_list *list,
                       const struct agx_d3dkmt_dirty_range *e)
{
   if (list->count == list->cap) {
      uint32_t next_cap = list->cap ? (list->cap * 2u) : 64u;
      if (next_cap <= list->cap ||
          (size_t)next_cap > SIZE_MAX / sizeof(*list->items)) {
         list->oom = true;
         return false;
      }
      struct d3dkmt_skipped_wb_span *p =
         realloc(list->items, (size_t)next_cap * sizeof(*p));
      if (p == NULL) {
         list->oom = true;
         return false;
      }
      list->items = p;
      list->cap = next_cap;
   }
   list->items[list->count++] = (struct d3dkmt_skipped_wb_span){
      .gpu_va = e->gpu_va,
      .length = e->length,
      .bo_va = e->bo_va,
      .bo_end = e->bo_end,
      .gen = e->gen,
   };
   return true;
}

static int
d3dkmt_skipped_wb_cmp_va(const void *a_, const void *b_)
{
   const struct d3dkmt_skipped_wb_span *a = a_;
   const struct d3dkmt_skipped_wb_span *b = b_;
   if (a->gpu_va < b->gpu_va)
      return -1;
   if (a->gpu_va > b->gpu_va)
      return 1;
   if (a->length < b->length)
      return -1;
   if (a->length > b->length)
      return 1;
   return 0;
}

struct d3dkmt_wb_clean_req {
   agx_kmt_handle uapi_handle;
   size_t offset;
   size_t length;
   size_t bo_size;
};

static bool
d3dkmt_bo_ptr_reserve(struct agx_bo ***ptrs, size_t count, size_t *cap)
{
   if (count < *cap)
      return true;
   size_t next_cap = (*cap != 0u) ? (*cap * 2u) : 64u;
   if (next_cap <= *cap || next_cap > SIZE_MAX / sizeof(**ptrs))
      return false;
   struct agx_bo **p = realloc(*ptrs, next_cap * sizeof(*p));
   if (p == NULL)
      return false;
   *ptrs = p;
   *cap = next_cap;
   return true;
}

static bool
d3dkmt_wb_clean_req_reserve(struct d3dkmt_wb_clean_req **reqs, size_t count,
                            size_t *cap)
{
   if (count < *cap)
      return true;
   size_t next_cap = (*cap != 0u) ? (*cap * 2u) : 32u;
   if (next_cap <= *cap || next_cap > SIZE_MAX / sizeof(**reqs))
      return false;
   struct d3dkmt_wb_clean_req *p = realloc(*reqs, next_cap * sizeof(*p));
   if (p == NULL)
      return false;
   *reqs = p;
   *cap = next_cap;
   return true;
}

static void
d3dkmt_explicit_dirty_drain(struct agx_d3dkmt_winsys *ws,
                            const struct agx_d3dkmt_ctx *ctx,
                            struct agxw_submit_read_range *ranges,
                            struct d3dkmt_read_bo_bounds *range_bo,
                            uint32_t *count, uint64_t *read_pages,
                            uint32_t *named,
                            bool *overflow_explicit,
                            bool *overflow_wb,
                            bool *overflow_wb_direct,
                            bool *overflow_wb_direct_table,
                            bool *overflow_wc,
                            uint32_t *fallback_reason,
                            uint32_t *exp_dirty_out,
                            uint32_t *nonexp_dirty_out,
                            uint64_t *snapshot_gen_out,
                            uint64_t *full_snapshot_gen_out,
                            struct d3dkmt_skipped_wb_list *skipped_wb)
{
   simple_mtx_lock(&ws->explicit_dirty_lock);
   const uint64_t snap = ws->explicit_dirty_gen;
   if (snapshot_gen_out)
      *snapshot_gen_out = snap;
   if (full_snapshot_gen_out)
      *full_snapshot_gen_out = snap;
   if (exp_dirty_out)
      *exp_dirty_out = 0;
   if (nonexp_dirty_out)
      *nonexp_dirty_out = 0;
   uint64_t synced = ctx ? ctx->explicit_dirty_synced_gen : 0u;
   if (ws->explicit_dirty_retired_gen > synced)
      synced = ws->explicit_dirty_retired_gen;
   if (snap <= synced) {
      simple_mtx_unlock(&ws->explicit_dirty_lock);
      return;
   }
   uint64_t min_skipped_wb_gen = UINT64_MAX;
   uint64_t min_skipped_nonwb_gen = UINT64_MAX;
   if (ws->explicit_dirty_overflow_explicit_gen > synced && overflow_explicit) {
      *overflow_explicit = true;
      if (fallback_reason)
         *fallback_reason |= (1u << 2);
   }
   if (ws->explicit_dirty_overflow_wb_gen > synced && overflow_wb) {
      *overflow_wb = true;
      if (fallback_reason)
         *fallback_reason |= (1u << 2);
   }
   if (ws->explicit_dirty_overflow_wb_direct_gen > synced) {
      if (overflow_wb_direct)
         *overflow_wb_direct = true;
      if (overflow_wb_direct_table)
         *overflow_wb_direct_table = true;
      /* Cap snapshot_gen below explicit_dirty_overflow_wb_direct_gen until
       * D3DKMTInvalidateCache succeeds in d3dkmt_build_read_set() so a missing
       * or failing InvalidateCache can never retire table-saturation overflow. */
      if (ws->explicit_dirty_overflow_wb_direct_gen < min_skipped_wb_gen)
         min_skipped_wb_gen = ws->explicit_dirty_overflow_wb_direct_gen;
   }
   if (ws->explicit_dirty_overflow_wc_gen > synced && overflow_wc) {
      *overflow_wc = true;
      if (fallback_reason)
         *fallback_reason |= (1u << 2);
   }

   /* Pass 1A: Drain AGX_BO_WRITEBACK + explicit_sync ranges FIRST so a large
    * non-explicit WB WriteWatch pool (e.g. > 256 MiB published whole on first
    * submit) can never starve or hold back newer explicit descriptor writes.
    * Pass 1B: Drain non-WB explicit_sync ranges next for the same reason.
    * Pass 2: Drain non-explicit WB ranges in ascending gen order, collecting
    * any skipped WB spans for targeted unlocked D3DKMTInvalidateCache before
    * the current submit runs.
    * Pass 3: Drain non-explicit WC ranges without capping snapshot_gen. */
   uint32_t exp_cnt = 0, nonexp_cnt = 0;
   uint32_t pass1a_fail_idx = ws->explicit_dirty_count;
   uint32_t pass2_fail_idx = ws->explicit_dirty_count;
   for (uint32_t i = 0; i < ws->explicit_dirty_count; ++i) {
      const struct agx_d3dkmt_dirty_range *e = &ws->explicit_dirty[i];
      if (!e->is_writeback || !e->explicit_sync || e->gen <= synced)
         continue;
      exp_cnt++;
      if (d3dkmt_tracked_read_add(&ws->policy.layout, ranges, range_bo, count,
                                  read_pages, e->gpu_va, e->length, e->bo_va,
                                  e->bo_end)) {
         (*named)++;
      } else {
         pass1a_fail_idx = i;
         if (overflow_explicit)
            *overflow_explicit = true;
         if (fallback_reason)
            *fallback_reason |= (1u << 3);
         if (e->gen < min_skipped_wb_gen)
            min_skipped_wb_gen = e->gen;
         break;
      }
   }

   if (!(overflow_explicit && *overflow_explicit)) {
      for (uint32_t i = 0; i < ws->explicit_dirty_count; ++i) {
         const struct agx_d3dkmt_dirty_range *e = &ws->explicit_dirty[i];
         if (e->is_writeback || !e->explicit_sync || e->gen <= synced)
            continue;
         exp_cnt++;
         if (d3dkmt_tracked_read_add(&ws->policy.layout, ranges, range_bo,
                                     count, read_pages, e->gpu_va, e->length,
                                     e->bo_va, e->bo_end)) {
            (*named)++;
         } else if (overflow_explicit) {
            *overflow_explicit = true;
            if (fallback_reason)
               *fallback_reason |= (1u << 3);
            break;
         } else {
            if (e->gen < min_skipped_nonwb_gen)
               min_skipped_nonwb_gen = e->gen;
            break;
         }
      }
   }

   for (uint32_t i = 0; i < ws->explicit_dirty_count; ++i) {
      const struct agx_d3dkmt_dirty_range *e = &ws->explicit_dirty[i];
      if (!e->is_writeback || e->explicit_sync || e->gen <= synced)
         continue;
      nonexp_cnt++;
      if (d3dkmt_tracked_read_add(&ws->policy.layout, ranges, range_bo, count,
                                  read_pages, e->gpu_va, e->length, e->bo_va,
                                  e->bo_end)) {
         (*named)++;
      } else {
         pass2_fail_idx = i;
         if (overflow_wb)
            *overflow_wb = true;
         if (fallback_reason)
            *fallback_reason |= (1u << 4);
         if (e->gen < min_skipped_wb_gen)
            min_skipped_wb_gen = e->gen;
         break;
      }
   }

   if (!(overflow_wc && *overflow_wc)) {
      for (uint32_t i = 0; i < ws->explicit_dirty_count; ++i) {
         const struct agx_d3dkmt_dirty_range *e = &ws->explicit_dirty[i];
         if (e->is_writeback || e->explicit_sync || e->gen <= synced)
            continue;
         nonexp_cnt++;
         if (d3dkmt_tracked_read_add(&ws->policy.layout, ranges, range_bo,
                                     count, read_pages, e->gpu_va, e->length,
                                     e->bo_va, e->bo_end)) {
            (*named)++;
         } else if (overflow_wc) {
            *overflow_wc = true;
            if (fallback_reason)
               *fallback_reason |= (1u << 4);
            break;
         } else {
            if (e->gen < min_skipped_nonwb_gen)
               min_skipped_nonwb_gen = e->gen;
            break;
         }
      }
   }

   if (skipped_wb != NULL &&
       !(overflow_wb_direct_table && *overflow_wb_direct_table) &&
       (pass1a_fail_idx < ws->explicit_dirty_count ||
        pass2_fail_idx < ws->explicit_dirty_count)) {
      uint32_t start_idx = MIN2(pass1a_fail_idx, pass2_fail_idx);
      for (uint32_t i = start_idx; i < ws->explicit_dirty_count; ++i) {
         const struct agx_d3dkmt_dirty_range *e = &ws->explicit_dirty[i];
         if (!e->is_writeback || e->gen <= synced)
            continue;
         if ((e->explicit_sync && i >= pass1a_fail_idx) ||
             (!e->explicit_sync && i >= pass2_fail_idx)) {
            if (!d3dkmt_skipped_wb_push(skipped_wb, e))
               break;
         }
      }
   }

   if (exp_dirty_out)
      *exp_dirty_out = exp_cnt;
   if (nonexp_dirty_out)
      *nonexp_dirty_out = nonexp_cnt;
   if (min_skipped_wb_gen != UINT64_MAX) {
      if (overflow_wb_direct)
         *overflow_wb_direct = true;
      static bool logged_skip = false;
      if (!logged_skip) {
         logged_skip = true;
         d3dkmt_log_flushed(
            "agxw-v6: deferred wb dirty drain: ranges=%u pages=%llu exp=%u nonexp=%u\n",
            *count, (unsigned long long)*read_pages, exp_cnt, nonexp_cnt);
      }
   }
   const uint64_t min_skipped_cap_gen =
      MIN2(min_skipped_wb_gen, min_skipped_nonwb_gen);
   if (min_skipped_cap_gen != UINT64_MAX && snapshot_gen_out) {
      uint64_t capped = min_skipped_cap_gen > 0 ? min_skipped_cap_gen - 1 : 0;
      if (capped < *snapshot_gen_out)
         *snapshot_gen_out = capped;
   }
   uint64_t eff_snap = snapshot_gen_out ? *snapshot_gen_out : snap;
   if (eff_snap > ws->explicit_dirty_submitted_gen)
      ws->explicit_dirty_submitted_gen = eff_snap;
   __atomic_add_fetch(&ws->explicit_dirty_cache_epoch, 1u, __ATOMIC_SEQ_CST);
   simple_mtx_unlock(&ws->explicit_dirty_lock);
}

/* Caller holds ws->lock. Advances ctx's FIFO synced watermark immediately and
 * prunes global dirty ranges once at least one context's submit covering them
 * has retired on the GPU (proving VidSchiWorkerThread already copied them into
 * the shared UMA shadow slabs for all contexts on this device). */
static void
d3dkmt_explicit_dirty_commit_locked(struct agx_d3dkmt_winsys *ws,
                                    struct agx_d3dkmt_ctx *ctx,
                                    uint64_t snapshot_gen, uint64_t retire)
{
   if (snapshot_gen == 0 && ws->explicit_dirty_count == 0 &&
       ws->explicit_dirty_overflow_explicit_gen <= ws->explicit_dirty_retired_gen &&
       ws->explicit_dirty_overflow_wb_gen <= ws->explicit_dirty_retired_gen &&
       ws->explicit_dirty_overflow_wb_direct_gen <= ws->explicit_dirty_retired_gen &&
       ws->explicit_dirty_overflow_wc_gen <= ws->explicit_dirty_retired_gen)
      return;

   uint64_t max_retired = 0;
   for (uint32_t i = 0; i < ws->ctx_capacity; ++i) {
      struct agx_d3dkmt_ctx *c = &ws->ctxs[i];
      if (c->hContext == 0 || c->explicit_dirty_pending_count == 0 ||
          c->fence_cpu == NULL)
         continue;
      const uint64_t done = *c->fence_cpu;
      while (c->explicit_dirty_pending_count > 0) {
         const uint32_t h = c->explicit_dirty_pending_head;
         if (done < c->explicit_dirty_pending[h].fence)
            break;
         if (c->explicit_dirty_pending[h].gen > max_retired)
            max_retired = c->explicit_dirty_pending[h].gen;
         c->explicit_dirty_pending_head =
            (h + 1u) % AGX_D3DKMT_DIRTY_PENDING_RING;
         c->explicit_dirty_pending_count--;
      }
   }

   simple_mtx_lock(&ws->explicit_dirty_lock);
   if (max_retired > ws->explicit_dirty_retired_gen) {
      ws->explicit_dirty_retired_gen = max_retired;
      __atomic_add_fetch(&ws->explicit_dirty_cache_epoch, 1u, __ATOMIC_SEQ_CST);
   }
   if (ctx != NULL && snapshot_gen > ctx->explicit_dirty_synced_gen) {
      ctx->explicit_dirty_synced_gen = snapshot_gen;
      if (snapshot_gen > ws->explicit_dirty_submitted_gen) {
         ws->explicit_dirty_submitted_gen = snapshot_gen;
         __atomic_add_fetch(&ws->explicit_dirty_cache_epoch, 1u,
                            __ATOMIC_SEQ_CST);
      }
      if (snapshot_gen > ws->explicit_dirty_retired_gen) {
         if (ctx->explicit_dirty_pending_count < AGX_D3DKMT_DIRTY_PENDING_RING) {
            uint32_t tail =
               (ctx->explicit_dirty_pending_head +
                ctx->explicit_dirty_pending_count) %
               AGX_D3DKMT_DIRTY_PENDING_RING;
            ctx->explicit_dirty_pending[tail].gen = snapshot_gen;
            ctx->explicit_dirty_pending[tail].fence = retire;
            ctx->explicit_dirty_pending_count++;
         } else {
            /* Ring full: replace newest tail entry, keeping oldest head intact
             * so the earliest in-flight fence still retires promptly. */
            uint32_t last =
               (ctx->explicit_dirty_pending_head +
                AGX_D3DKMT_DIRTY_PENDING_RING - 1u) %
               AGX_D3DKMT_DIRTY_PENDING_RING;
            ctx->explicit_dirty_pending[last].gen = snapshot_gen;
            ctx->explicit_dirty_pending[last].fence = retire;
         }
      }
   }
   if (ws->explicit_dirty_count > 0 && ws->explicit_dirty_retired_gen > 0) {
      uint32_t w = 0;
      for (uint32_t i = 0; i < ws->explicit_dirty_count; ++i) {
         if (ws->explicit_dirty[i].gen > ws->explicit_dirty_retired_gen) {
            if (w != i)
               ws->explicit_dirty[w] = ws->explicit_dirty[i];
            w++;
         }
      }
      ws->explicit_dirty_count = w;
   }
   simple_mtx_unlock(&ws->explicit_dirty_lock);
}

static int
d3dkmt_build_read_set(struct agx_device *dev, const struct agx_d3dkmt_ctx *ctx,
                      struct agx_bo *staging,
                      const struct agx_primary_write_set *primary_reads,
                      bool include_ambient_reads,
                      const struct agx_cpu_read_range *cpu_reads,
                      uint32_t cpu_read_count, bool cpu_reads_overflow,
                      struct agxw_submit_read_range *ranges,
                      uint32_t *range_count, uint32_t *named_bos,
                      struct d3dkmt_wb_sync_entry *wb_syncs,
                      uint32_t *wb_sync_count, uint32_t wb_sync_cap,
                      uint32_t *sync_flags_out,
                      uint64_t *dirty_snapshot_gen)
{
   const bool v6 = dev->primary_write_contract;
   struct agx_d3dkmt_winsys *ws = agx_d3dkmt_ws(dev);
   uint32_t count = 0, named = 0;
   uint64_t staging_va = staging->va->addr;
   uint32_t fallback_reason = cpu_reads_overflow ? 1u : 0u;
   bool overflow_explicit = cpu_reads_overflow;
   bool overflow_wb = cpu_reads_overflow;
   bool overflow_wb_direct = cpu_reads_overflow;
   bool overflow_wb_direct_table = cpu_reads_overflow;
   bool overflow_wc = cpu_reads_overflow;

   if (sync_flags_out)
      *sync_flags_out = 0u;
   if (dirty_snapshot_gen)
      *dirty_snapshot_gen = 0;

   if (v6) {
      d3dkmt_ww_drain_all(dev, ws);
      const bool have_primaries =
         __atomic_load_n(&ws->primary_bo_count, __ATOMIC_ACQUIRE) != 0u;
      if (have_primaries) {
         if (primary_reads && primary_reads->observed &&
             !primary_reads->conservative_primaries && !primary_reads->incomplete) {
            for (uint32_t i = 0; i < primary_reads->count; i++) {
               if (agx_d3dkmt_read_range_add_layout(
                      &ws->policy.layout, ranges, &count,
                      AGXW_MAX_READ_RANGES_PER_SUBMIT,
                      primary_reads->ranges[i].address,
                      primary_reads->ranges[i].size) != AGX_D3DKMT_OK) {
                  errno = ENOSPC;
                  return -1;
               }
               named++;
            }
            if (__atomic_load_n(&ws->shader_readable_primary_count,
                                __ATOMIC_ACQUIRE) != 0u) {
               simple_mtx_lock(&dev->bo_map_lock);
               if (d3dkmt_ensure_bo_cache_locked(dev, ws)) {
                  for (uint32_t i = 0;
                       i < ws->cached_shader_readable_primary_count; i++) {
                     if (agx_d3dkmt_read_range_add_layout(
                            &ws->policy.layout, ranges, &count,
                            AGXW_MAX_READ_RANGES_PER_SUBMIT,
                            ws->cached_shader_readable_primaries[i].gpu_va,
                            ws->cached_shader_readable_primaries[i].length) !=
                         AGX_D3DKMT_OK) {
                        simple_mtx_unlock(&dev->bo_map_lock);
                        errno = ENOSPC;
                        return -1;
                     }
                     named++;
                  }
               } else {
                  for (uint32_t handle = 0; handle < dev->max_handle; handle++) {
                     struct agx_bo *bo = agx_lookup_bo(dev, handle);
                     if (bo->refcnt <= 0 || bo->va == NULL || bo->size == 0 ||
                         (bo->flags & (AGX_BO_PRIMARY |
                                       AGX_BO_PRIMARY_SHADER_READABLE)) !=
                            (AGX_BO_PRIMARY | AGX_BO_PRIMARY_SHADER_READABLE))
                        continue;
                     if (agx_d3dkmt_read_range_add_layout(
                            &ws->policy.layout, ranges, &count,
                            AGXW_MAX_READ_RANGES_PER_SUBMIT,
                            bo->va->addr, bo->size) != AGX_D3DKMT_OK) {
                        simple_mtx_unlock(&dev->bo_map_lock);
                        errno = ENOSPC;
                        return -1;
                     }
                     named++;
                  }
               }
               simple_mtx_unlock(&dev->bo_map_lock);
            }
         } else {
            simple_mtx_lock(&dev->bo_map_lock);
            if (d3dkmt_ensure_bo_cache_locked(dev, ws)) {
               for (uint32_t i = 0; i < ws->cached_primary_count; i++) {
                  if (agx_d3dkmt_read_range_add_layout(
                         &ws->policy.layout, ranges, &count,
                         AGXW_MAX_READ_RANGES_PER_SUBMIT,
                         ws->cached_primaries[i].gpu_va,
                         ws->cached_primaries[i].length) != AGX_D3DKMT_OK) {
                     simple_mtx_unlock(&dev->bo_map_lock);
                     errno = ENOSPC;
                     return -1;
                  }
                  named++;
               }
            } else {
               for (uint32_t handle = 0; handle < dev->max_handle; handle++) {
                  struct agx_bo *bo = agx_lookup_bo(dev, handle);
                  if (bo->refcnt <= 0 || bo->va == NULL || bo->size == 0 ||
                      (bo->flags & AGX_BO_PRIMARY) == 0)
                     continue;
                  if (agx_d3dkmt_read_range_add_layout(
                         &ws->policy.layout, ranges, &count,
                         AGXW_MAX_READ_RANGES_PER_SUBMIT,
                         bo->va->addr, bo->size) != AGX_D3DKMT_OK) {
                     simple_mtx_unlock(&dev->bo_map_lock);
                     errno = ENOSPC;
                     return -1;
                  }
                  named++;
               }
            }
            simple_mtx_unlock(&dev->bo_map_lock);
         }
      }

      /* Append non-primary CPU-written BO ranges strictly within the v6 range
       * and per-vector page caps so KMD can sync any 16 KiB UMA shadow slabs
       * leased for fragmented private/shared BOs without ever failing a submit
       * due to non-primary ranges. Prioritize this submission's command-memory
       * ranges (streams, roots, USC, VDM/Ioto, and main pool uploads) ahead of
       * ambient/explicit-dirty data ranges so command/indirect descriptors are
       * never starved when read_ranges is under pressure. */
      struct d3dkmt_read_bo_bounds range_bo[AGXW_MAX_READ_RANGES_PER_SUBMIT];
      memset(range_bo, 0, sizeof(range_bo));
      uint64_t read_pages = d3dkmt_v6_pages(ranges, count);
      const uint64_t prim_pages = read_pages;
      const bool kmd_wb_overflow =
         (ws->kmd_wb_overflow_clean || ws->direct_wb_coherent) &&
         sync_flags_out != NULL;
      struct d3dkmt_skipped_wb_list skipped_wb = {0};
      for (uint32_t i = 0; i < cpu_read_count; i++) {
         if (d3dkmt_tracked_read_add(
                &ws->policy.layout, ranges, range_bo, &count, &read_pages,
                cpu_reads[i].address, cpu_reads[i].size,
                cpu_reads[i].bo_va, cpu_reads[i].bo_end)) {
            named++;
         } else {
            overflow_wb_direct = true;
            if (!kmd_wb_overflow) {
               const struct agx_d3dkmt_dirty_range dropped = {
                  .gpu_va = cpu_reads[i].address,
                  .length = cpu_reads[i].size,
                  .bo_va = cpu_reads[i].bo_va,
                  .bo_end = cpu_reads[i].bo_end,
               };
               d3dkmt_skipped_wb_push(&skipped_wb, &dropped);
            }
            if (sync_flags_out != NULL) {
               if (cpu_reads[i].explicit_sync) {
                  overflow_explicit = true;
               } else {
                  overflow_wb = true;
                  overflow_wc = true;
               }
               fallback_reason |= (1u << 1);
            }
         }
      }
      const uint64_t after_cpu_pages = read_pages;
      uint32_t exp_dirty = 0, nonexp_dirty = 0;
      uint64_t full_dirty_snap = 0;
      d3dkmt_explicit_dirty_drain(ws, ctx, ranges, range_bo, &count,
                                  &read_pages, &named,
                                  sync_flags_out ? &overflow_explicit : NULL,
                                  sync_flags_out ? &overflow_wb : NULL,
                                  &overflow_wb_direct,
                                  &overflow_wb_direct_table,
                                  sync_flags_out ? &overflow_wc : NULL,
                                  &fallback_reason, &exp_dirty, &nonexp_dirty,
                                  dirty_snapshot_gen, &full_dirty_snap,
                                  kmd_wb_overflow ? NULL : &skipped_wb);
      if (overflow_wb_direct) {
         /* Freeze in-lock fast-path reuse for gens <= full_dirty_snap BEFORE
          * cleaning CPU caches or delegating WB overflow to KMD so concurrent
          * writes must allocate a fresh gen > full_dirty_snap. Do NOT advance
          * explicit_dirty_submitted_gen here: it advances only once this
          * submit commits in d3dkmt_explicit_dirty_commit_locked(). */
         simple_mtx_lock(&ws->explicit_dirty_lock);
         if (full_dirty_snap > ws->explicit_dirty_clean_freeze_gen) {
            ws->explicit_dirty_clean_freeze_gen = full_dirty_snap;
            __atomic_add_fetch(&ws->explicit_dirty_cache_epoch, 1u,
                               __ATOMIC_SEQ_CST);
         }
         simple_mtx_unlock(&ws->explicit_dirty_lock);

         if (kmd_wb_overflow) {
            /* KMD cleans both shadowed and direct-mapped WB pages on WB
             * overflow (or direct WB is hardware IO-coherent): arm overflow_wb
             * (overflow_explicit is already armed if Pass 1A overflowed) and
             * skip the O(max_handle) BO-pinning walk & InvalidateCache loop. */
            overflow_wb = true;
            free(skipped_wb.items);
            if (dirty_snapshot_gen != NULL &&
                full_dirty_snap > *dirty_snapshot_gen) {
               *dirty_snapshot_gen = full_dirty_snap;
            }
         } else {
            /* Legacy KMD fallback: either cpu_reads[]/ws->explicit_dirty
             * saturated (or dropped a split WB fragment) or >256 MiB / >256
             * ranges of dirty data exceeded this submit's v6 read_ranges cap.
             * Clean only the exact skipped WB subranges (on read_ranges cap
             * overflow) or live CPU-dirty WB BOs (on table/split/cpu_reads
             * saturation) via unlocked D3DKMTInvalidateCache calls before this
             * submit executes, and fail closed if InvalidateCache fails. */
            d3dkmt_ww_publish_barrier(true);

            const bool use_exact_spans =
               !overflow_wb_direct_table && !skipped_wb.oom &&
               skipped_wb.count > 0u;
            if (use_exact_spans) {
               qsort(skipped_wb.items, skipped_wb.count,
                     sizeof(*skipped_wb.items), d3dkmt_skipped_wb_cmp_va);
               uint32_t out = 0u;
               for (uint32_t i = 0u; i < skipped_wb.count; ++i) {
                  struct d3dkmt_skipped_wb_span cur = skipped_wb.items[i];
                  if (cur.length == 0u || cur.gpu_va > UINT64_MAX - cur.length)
                     continue;
                  if (out > 0u) {
                     struct d3dkmt_skipped_wb_span *prev =
                        &skipped_wb.items[out - 1u];
                     const uint64_t prev_end = prev->gpu_va + prev->length;
                     const uint64_t cur_end = cur.gpu_va + cur.length;
                     const bool same_bo =
                        prev->bo_end > prev->bo_va && prev->bo_va == cur.bo_va &&
                        prev->bo_end == cur.bo_end;
                     if (cur.gpu_va < prev_end ||
                         (same_bo && cur.gpu_va == prev_end)) {
                        if (cur_end > prev_end)
                           prev->length = cur_end - prev->gpu_va;
                        if (cur.gen < prev->gen)
                           prev->gen = cur.gen;
                        continue;
                     }
                  }
                  skipped_wb.items[out++] = cur;
               }
               skipped_wb.count = out;
            }

            struct agx_bo **pinned = NULL;
            size_t pinned_count = 0u;
            size_t pinned_cap = 0u;
            struct d3dkmt_wb_clean_req *reqs = NULL;
            size_t req_count = 0u;
            size_t req_cap = 0u;
            bool alloc_failed = false;

            /* Pin each live BO with CAS try-ref FIRST before reading bo->va,
             * bo->flags, bo->size, or bo->uapi_handle (preventing UAF or races
             * against concurrent adoption/free of refcnt==0 BOs). Immediately
             * release refs for non-WB or non-matching BOs whenever refcnt > 1
             * so pinned[] stays bounded to BOs needing InvalidateCache. */
            simple_mtx_lock(&dev->bo_map_lock);
            for (uint32_t handle = 0; handle < dev->max_handle && !alloc_failed;
                 handle++) {
               struct agx_bo *bo = agx_lookup_bo(dev, handle);
               if (p_atomic_read(&bo->refcnt) <= 0)
                  continue;
               if (!d3dkmt_bo_ptr_reserve(&pinned, pinned_count, &pinned_cap)) {
                  alloc_failed = true;
                  break;
               }
               if (!d3dkmt_bo_try_reference(bo))
                  continue;
               const size_t req_before = req_count;

               if (bo->uapi_handle != 0 && bo->size != 0 &&
                   (bo->flags & AGX_BO_WRITEBACK) != 0 &&
                   (bo->flags & (AGX_BO_PRIMARY | AGX_BO_NO_CPU_MAP)) == 0) {
                  if (use_exact_spans) {
                     if (bo->va != NULL &&
                         bo->va->addr <= UINT64_MAX - bo->size) {
                        const uint64_t bo_start = bo->va->addr;
                        const uint64_t bo_end = bo_start + bo->size;
                        uint32_t lo = 0u, hi = skipped_wb.count;
                        while (lo < hi) {
                           uint32_t mid = lo + (hi - lo) / 2u;
                           if (skipped_wb.items[mid].gpu_va +
                                  skipped_wb.items[mid].length <=
                               bo_start)
                              lo = mid + 1u;
                           else
                              hi = mid;
                        }
                        for (uint32_t s = lo; s < skipped_wb.count; ++s) {
                           const struct d3dkmt_skipped_wb_span *sp =
                              &skipped_wb.items[s];
                           if (sp->gpu_va >= bo_end)
                              break;
                           const uint64_t span_start =
                              MAX2(sp->gpu_va, bo_start);
                           const uint64_t span_end =
                              MIN2(sp->gpu_va + sp->length, bo_end);
                           if (span_end <= span_start)
                              continue;
                           if (!d3dkmt_wb_clean_req_reserve(&reqs, req_count,
                                                            &req_cap)) {
                              alloc_failed = true;
                              break;
                           }
                           reqs[req_count++] = (struct d3dkmt_wb_clean_req){
                              .uapi_handle = bo->uapi_handle,
                              .offset = (size_t)(span_start - bo_start),
                              .length = (size_t)(span_end - span_start),
                              .bo_size = bo->size,
                           };
                        }
                     }
                  } else if (__atomic_load_n(&bo->d3dkmt_wb_cpu_dirty,
                                             __ATOMIC_ACQUIRE) ||
                             (bo->flags & (AGX_BO_SHARED | AGX_BO_SHAREABLE |
                                           AGX_BO_EXTERNAL_CPU_MAP)) != 0) {
                     if (!d3dkmt_wb_clean_req_reserve(&reqs, req_count,
                                                      &req_cap)) {
                        alloc_failed = true;
                     } else {
                        reqs[req_count++] = (struct d3dkmt_wb_clean_req){
                           .uapi_handle = bo->uapi_handle,
                           .offset = 0u,
                           .length = bo->size,
                           .bo_size = bo->size,
                        };
                     }
                  }
               }
               if (req_count > req_before ||
                   !d3dkmt_bo_try_unreference_nonzero(bo)) {
                  pinned[pinned_count++] = bo;
               }
            }
            simple_mtx_unlock(&dev->bo_map_lock);

            bool all_cleaned =
               !alloc_failed &&
               (req_count == 0u || ws->fns.InvalidateCache != NULL);
            for (size_t i = 0u; i < req_count && all_cleaned; ++i) {
               if (!d3dkmt_ww_invalidate_wb_fallback(ws, reqs[i].uapi_handle,
                                                     reqs[i].offset,
                                                     reqs[i].length,
                                                     reqs[i].bo_size)) {
                  all_cleaned = false;
               }
            }
            for (size_t i = 0u; i < pinned_count; ++i)
               agx_bo_unreference(dev, pinned[i]);
            free(pinned);
            free(reqs);
            free(skipped_wb.items);

            if (!all_cleaned) {
               /* Direct-mapped WB spans were either dropped from
                * ws->explicit_dirty[] or exceeded the v6 read_ranges cap and
                * could not be cleaned via D3DKMTInvalidateCache before this
                * submit. Fail closed so the current submit never executes on
                * the GPU with uncleaned direct-WB dirty pages and
                * explicit_dirty watermarks remain unretired. */
               errno = EIO;
               return -1;
            }
            if (sync_flags_out != NULL && dirty_snapshot_gen != NULL &&
                full_dirty_snap > *dirty_snapshot_gen) {
               *dirty_snapshot_gen = full_dirty_snap;
            }
         }
      } else {
         free(skipped_wb.items);
      }
      if (include_ambient_reads || !(primary_reads && primary_reads->observed)) {
         struct agx_bo **amb_pinned = NULL;
         size_t amb_pinned_count = 0u;
         size_t amb_pinned_cap = 0u;
         struct d3dkmt_wb_clean_req *amb_reqs = NULL;
         size_t amb_req_count = 0u;
         size_t amb_req_cap = 0u;
         bool amb_alloc_failed = false;

         simple_mtx_lock(&dev->bo_map_lock);
         uint32_t dropped_wb = 0;
         uint32_t dropped_wc = 0;
         bool dropped_kmd_explicit = false;
         uint64_t wc_total_pages = 0;
         uint32_t wc_total_count = 0;
         if (d3dkmt_ensure_bo_cache_locked(dev, ws)) {
            /* Always append dirty/untracked ambient WB BOs first so direct-
             * mapped MmCached pages always receive EL1 DC CVAC even when
             * ambient WC BOs exceed the 256-slot / 16384-page cap. When KMD
             * handles WB overflow directly (KMD_WB_OVERFLOW_CLEAN or hardware
             * IO-coherent DIRECT_WB_COHERENT), short-circuit immediately when
             * overflow_wb is already armed, active ambient WB count exceeds
             * remaining ranges[] capacity, or a single WB BO drops — keeping
             * ranges[] compact for ambient WC BOs and eliminating per-submit
             * D3DKMTInvalidateCache() storms. */
            if (kmd_wb_overflow && ws->cached_mappable_wb_count > 0u) {
               const uint32_t rem_slots =
                  AGXW_MAX_READ_RANGES_PER_SUBMIT - count;
               bool short_circuit_wb = overflow_wb;
               uint32_t active_wb = 0u;
               if (!short_circuit_wb) {
                  if (ws->wb_track_cap == 0u) {
                     active_wb = ws->cached_mappable_wb_count;
                     if (active_wb > rem_slots)
                        short_circuit_wb = true;
                  } else if (ws->cached_mappable_wb_count > rem_slots) {
                     for (uint32_t i = 0; i < ws->cached_mappable_wb_count; i++) {
                        const uint32_t handle = ws->cached_mappable_wb[i].handle;
                        if (ws->cached_mappable_wb[i].private_wb &&
                            handle < ws->wb_track_cap &&
                            ws->wb_track[handle].cpu_producer &&
                            ws->wb_track[handle].flush_gen ==
                               ws->wb_track[handle].synced_gen)
                           continue;
                        if (++active_wb > rem_slots) {
                           short_circuit_wb = true;
                           break;
                        }
                     }
                  } else {
                     active_wb = ws->cached_mappable_wb_count;
                  }
               }
               if (short_circuit_wb) {
                  overflow_wb = true;
                  if (ws->cached_ambient_wb_has_kmd_explicit)
                     dropped_kmd_explicit = true;
                  dropped_wb = active_wb > 0u ? active_wb
                                              : ws->cached_mappable_wb_count;
                  if (ws->wb_track_cap > 0u && wb_syncs != NULL &&
                      wb_sync_count != NULL) {
                     for (uint32_t i = 0;
                          i < ws->cached_mappable_wb_count &&
                          *wb_sync_count < wb_sync_cap;
                          i++) {
                        const uint32_t handle = ws->cached_mappable_wb[i].handle;
                        if (ws->cached_mappable_wb[i].private_wb &&
                            handle < ws->wb_track_cap &&
                            ws->wb_track[handle].cpu_producer &&
                            ws->wb_track[handle].flush_gen !=
                               ws->wb_track[handle].synced_gen) {
                           wb_syncs[*wb_sync_count].handle = handle;
                           wb_syncs[*wb_sync_count].gen =
                              ws->wb_track[handle].flush_gen;
                           (*wb_sync_count)++;
                        }
                     }
                  }
               } else if (active_wb > 0u) {
                  const uint32_t saved_count = count;
                  const uint64_t saved_read_pages = read_pages;
                  const uint32_t saved_named = named;
                  struct agxw_submit_read_range
                     saved_ranges[AGXW_MAX_READ_RANGES_PER_SUBMIT];
                  struct d3dkmt_read_bo_bounds
                     saved_range_bo[AGXW_MAX_READ_RANGES_PER_SUBMIT];
                  if (saved_count > 0u) {
                     memcpy(saved_ranges, ranges,
                            (size_t)saved_count * sizeof(*ranges));
                     memcpy(saved_range_bo, range_bo,
                            (size_t)saved_count * sizeof(*range_bo));
                  }
                  for (uint32_t i = 0; i < ws->cached_mappable_wb_count; i++) {
                     const uint32_t handle = ws->cached_mappable_wb[i].handle;
                     bool wb_tracked = false;
                     uint32_t wb_fgen = 0;
                     if (ws->cached_mappable_wb[i].private_wb &&
                         handle < ws->wb_track_cap &&
                         ws->wb_track[handle].cpu_producer) {
                        wb_fgen = ws->wb_track[handle].flush_gen;
                        if (wb_fgen == ws->wb_track[handle].synced_gen)
                           continue;
                        wb_tracked = true;
                     }
                     if (d3dkmt_tracked_read_add(
                            &ws->policy.layout, ranges, range_bo, &count,
                            &read_pages, ws->cached_mappable_wb[i].gpu_va,
                            ws->cached_mappable_wb[i].length,
                            ws->cached_mappable_wb[i].gpu_va,
                            ws->cached_mappable_wb[i].gpu_va +
                               ws->cached_mappable_wb[i].length)) {
                        if (wb_tracked && wb_syncs != NULL &&
                            wb_sync_count != NULL &&
                            *wb_sync_count < wb_sync_cap) {
                           wb_syncs[*wb_sync_count].handle = handle;
                           wb_syncs[*wb_sync_count].gen = wb_fgen;
                           (*wb_sync_count)++;
                        }
                        named++;
                     } else {
                        /* First WB drop: roll back partial ambient WB entries
                         * so ranges[] stays compact for ambient WC BOs and let
                         * KMD handle the WB sweep in one pass. */
                        overflow_wb = true;
                        if (ws->cached_ambient_wb_has_kmd_explicit)
                           dropped_kmd_explicit = true;
                        dropped_wb++;
                        if (saved_count > 0u) {
                           memcpy(ranges, saved_ranges,
                                  (size_t)saved_count * sizeof(*ranges));
                           memcpy(range_bo, saved_range_bo,
                                  (size_t)saved_count * sizeof(*range_bo));
                        }
                        count = saved_count;
                        read_pages = saved_read_pages;
                        named = saved_named;
                        if (ws->wb_track_cap > 0u && wb_syncs != NULL &&
                            wb_sync_count != NULL) {
                           for (uint32_t j = i;
                                j < ws->cached_mappable_wb_count &&
                                *wb_sync_count < wb_sync_cap;
                                j++) {
                              const uint32_t h2 =
                                 ws->cached_mappable_wb[j].handle;
                              if (ws->cached_mappable_wb[j].private_wb &&
                                  h2 < ws->wb_track_cap &&
                                  ws->wb_track[h2].cpu_producer &&
                                  ws->wb_track[h2].flush_gen !=
                                     ws->wb_track[h2].synced_gen) {
                                 wb_syncs[*wb_sync_count].handle = h2;
                                 wb_syncs[*wb_sync_count].gen =
                                    ws->wb_track[h2].flush_gen;
                                 (*wb_sync_count)++;
                              }
                           }
                        }
                        break;
                     }
                  }
               }
            } else {
               for (uint32_t i = 0; i < ws->cached_mappable_wb_count; i++) {
                  const uint32_t handle = ws->cached_mappable_wb[i].handle;
                  bool wb_tracked = false;
                  uint32_t wb_fgen = 0;
                  if (ws->cached_mappable_wb[i].private_wb &&
                      handle < ws->wb_track_cap &&
                      ws->wb_track[handle].cpu_producer) {
                     wb_fgen = ws->wb_track[handle].flush_gen;
                     if (wb_fgen == ws->wb_track[handle].synced_gen)
                        continue;
                     wb_tracked = true;
                  }
                  if (d3dkmt_tracked_read_add(
                         &ws->policy.layout, ranges, range_bo, &count,
                         &read_pages, ws->cached_mappable_wb[i].gpu_va,
                         ws->cached_mappable_wb[i].length,
                         ws->cached_mappable_wb[i].gpu_va,
                         ws->cached_mappable_wb[i].gpu_va +
                            ws->cached_mappable_wb[i].length)) {
                     if (wb_tracked && wb_syncs != NULL &&
                         wb_sync_count != NULL &&
                         *wb_sync_count < wb_sync_cap) {
                        wb_syncs[*wb_sync_count].handle = handle;
                        wb_syncs[*wb_sync_count].gen = wb_fgen;
                        (*wb_sync_count)++;
                     }
                     named++;
                  } else {
                     dropped_wb++;
                     if (ws->cached_mappable_wb[i].kmd_explicit_sync)
                        dropped_kmd_explicit = true;
                     struct agx_bo *bo = agx_lookup_bo(dev, handle);
                     if (p_atomic_read(&bo->refcnt) > 0) {
                        if (!d3dkmt_bo_ptr_reserve(&amb_pinned,
                                                   amb_pinned_count,
                                                   &amb_pinned_cap) ||
                            !d3dkmt_wb_clean_req_reserve(&amb_reqs,
                                                         amb_req_count,
                                                         &amb_req_cap)) {
                           amb_alloc_failed = true;
                        } else if (d3dkmt_bo_try_reference(bo)) {
                           amb_pinned[amb_pinned_count++] = bo;
                           if (bo->uapi_handle != 0 && bo->size > 0) {
                              amb_reqs[amb_req_count++] =
                                 (struct d3dkmt_wb_clean_req){
                                    .uapi_handle = bo->uapi_handle,
                                    .offset = 0u,
                                    .length = bo->size,
                                    .bo_size = bo->size,
                                 };
                              if (wb_tracked && wb_syncs != NULL &&
                                  wb_sync_count != NULL &&
                                  *wb_sync_count < wb_sync_cap) {
                                 wb_syncs[*wb_sync_count].handle = handle;
                                 wb_syncs[*wb_sync_count].gen = wb_fgen;
                                 (*wb_sync_count)++;
                              }
                           }
                        }
                     }
                  }
               }
            }
            wc_total_count = ws->cached_mappable_wc_count;
            if (ws->cached_ambient_valid) {
               wc_total_pages = ws->cached_ambient_wc_pages;
               dropped_wc = ws->cached_ambient_dropped_wc;
               const bool wc_shadow_sweep_armed =
                  dropped_wc > 0u || overflow_wc ||
                  (!ws->granular_shadow_sync &&
                   (dropped_wb > 0u || overflow_explicit || overflow_wb));
               if (wc_shadow_sweep_armed &&
                   sync_flags_out != NULL &&
                   dev->params.gpu_generation >= 13u) {
                  /* Ambient WC BOs already exceed the 256-slot / 16384-page cap
                   * (or a WC-covering KMD shadow sweep is already armed), so
                   * KMD will sweep all WC shadow slabs directly (O(1) no-op
                   * when zero shadows exist), while direct-mapped WC pages
                   * need no EL1 DC CVAC (ordered by dsb sy before submit).
                   * Ambient WB BOs were already appended above (with dropped
                   * direct-WB BOs pinned for unlocked D3DKMTInvalidateCache);
                   * skip packing redundant ambient WC entries every submit.
                   * Fail closed for KMD-explicit WC BOs skipped here even when
                   * cached_ambient_dropped_wc == 0. */
                  if (ws->cached_ambient_wc_has_kmd_explicit)
                     overflow_explicit = true;
               } else if (count == 0u) {
                  if (ws->cached_ambient_count > 0u) {
                     memcpy(ranges, ws->cached_ambient_ranges,
                            (size_t)ws->cached_ambient_count * sizeof(*ranges));
                  }
                  count = ws->cached_ambient_count;
                  read_pages = ws->cached_ambient_pages;
                  named += ws->cached_ambient_named;
               } else if (ws->cached_ambient_count > 0u) {
                  if (count + ws->cached_ambient_count <=
                         AGXW_MAX_READ_RANGES_PER_SUBMIT &&
                      read_pages + ws->cached_ambient_pages <=
                         AGXW_MAX_PRIMARY_WRITE_PAGES) {
                     /* Single O(N+M) sorted merge when everything fits comfortably
                      * within the 256-slot and 16384-page caps. */
                     struct agxw_submit_read_range
                        merged[AGXW_MAX_READ_RANGES_PER_SUBMIT];
                     uint32_t out_n = 0u;
                     uint64_t out_pages = 0u;
                     uint64_t rem_a_pages = 0u;
                     for (uint32_t k = 0u; k < count; k++)
                        rem_a_pages +=
                           d3dkmt_range_pages(ranges[k].gpu_va, ranges[k].length);
                     uint32_t ia = 0u, ib = 0u;
                     const uint32_t na = count;
                     const uint32_t nb = ws->cached_ambient_count;
                     while (ia < na || ib < nb) {
                        bool take_a =
                           (ia < na) &&
                           (ib >= nb ||
                            ranges[ia].gpu_va <=
                               ws->cached_ambient_ranges[ib].gpu_va);
                        const struct agxw_submit_read_range r =
                           take_a ? ranges[ia++]
                                  : ws->cached_ambient_ranges[ib++];
                        const uint64_t r_pages =
                           d3dkmt_range_pages(r.gpu_va, r.length);
                        if (take_a) {
                           rem_a_pages =
                              (rem_a_pages >= r_pages) ? (rem_a_pages - r_pages) : 0u;
                        }
                        const uint64_t r_end = r.gpu_va + r.length;
                        if (out_n > 0u &&
                            r.gpu_va <=
                               merged[out_n - 1u].gpu_va +
                                  merged[out_n - 1u].length) {
                           const uint64_t prev_va = merged[out_n - 1u].gpu_va;
                           const uint64_t prev_len = merged[out_n - 1u].length;
                           const uint64_t prev_end = prev_va + prev_len;
                           if (r_end <= prev_end) {
                              if (!take_a)
                                 named++;
                              continue;
                           }
                           const uint64_t old_p =
                              d3dkmt_range_pages(prev_va, prev_len);
                           const uint64_t new_p =
                              d3dkmt_range_pages(prev_va, r_end - prev_va);
                           const uint64_t cand_p =
                              (out_pages >= old_p ? (out_pages - old_p) : 0u) +
                              new_p;
                           if (take_a ||
                               cand_p + rem_a_pages <=
                                  AGXW_MAX_PRIMARY_WRITE_PAGES) {
                              merged[out_n - 1u].length = r_end - prev_va;
                              out_pages = cand_p;
                              if (!take_a)
                                 named++;
                           } else {
                              dropped_wc++;
                           }
                        } else if (take_a) {
                           merged[out_n++] = r;
                           out_pages += r_pages;
                        } else {
                           const uint32_t rem_a = na - ia;
                           if (out_n + rem_a < AGXW_MAX_READ_RANGES_PER_SUBMIT &&
                               out_pages + rem_a_pages + r_pages <=
                                  AGXW_MAX_PRIMARY_WRITE_PAGES) {
                              merged[out_n++] = r;
                              out_pages += r_pages;
                              named++;
                           } else {
                              dropped_wc++;
                           }
                        }
                     }
                     memcpy(ranges, merged, (size_t)out_n * sizeof(*ranges));
                     count = out_n;
                     read_pages = out_pages;
                  } else if (sync_flags_out != NULL &&
                             dev->params.gpu_generation >= 13u) {
                     /* Near the 256-slot / 16384-page cap: insert ambient WC
                      * ranges into a scratch copy so same-BO slab spans can
                      * coalesce using range_bo[], while an overflow leaves
                      * ranges[0..count-1] free of redundant DirectWc entries
                      * and arms AGXW_SUBMIT_SYNC_EXPLICIT_CPU_SHADOWS. */
                     struct agxw_submit_read_range
                        cand_ranges[AGXW_MAX_READ_RANGES_PER_SUBMIT];
                     struct d3dkmt_read_bo_bounds
                        cand_bo[AGXW_MAX_READ_RANGES_PER_SUBMIT];
                     memcpy(cand_ranges, ranges, (size_t)count * sizeof(*ranges));
                     memcpy(cand_bo, range_bo, (size_t)count * sizeof(*range_bo));
                     uint32_t cand_count = count;
                     uint64_t cand_pages = read_pages;
                     uint32_t cand_named = 0u;
                     uint32_t cand_dropped_wc = 0u;
                     for (uint32_t ib = 0u; ib < ws->cached_ambient_count; ib++) {
                        const struct agxw_submit_read_range r =
                           ws->cached_ambient_ranges[ib];
                        if (d3dkmt_tracked_read_add(
                               &ws->policy.layout, cand_ranges, cand_bo,
                               &cand_count, &cand_pages, r.gpu_va, r.length,
                               r.gpu_va, r.gpu_va + r.length)) {
                           cand_named++;
                        } else {
                           cand_dropped_wc++;
                           break;
                        }
                     }
                     if (cand_dropped_wc == 0u) {
                        memcpy(ranges, cand_ranges,
                               (size_t)cand_count * sizeof(*ranges));
                        memcpy(range_bo, cand_bo,
                               (size_t)cand_count * sizeof(*range_bo));
                        count = cand_count;
                        read_pages = cand_pages;
                        named += cand_named;
                     } else {
                        dropped_wc += cand_dropped_wc;
                     }
                  } else {
                     /* Near the 256-slot cap: insert ambient WC ranges through
                      * d3dkmt_tracked_read_add so same-BO slab spans in ranges[]
                      * coalesce using range_bo[] instead of dropping an ambient
                      * BO and triggering a KMD WC shadow sweep. */
                     for (uint32_t ib = 0u; ib < ws->cached_ambient_count; ib++) {
                        const struct agxw_submit_read_range r =
                           ws->cached_ambient_ranges[ib];
                        if (d3dkmt_tracked_read_add(
                               &ws->policy.layout, ranges, range_bo, &count,
                               &read_pages, r.gpu_va, r.length, r.gpu_va,
                               r.gpu_va + r.length)) {
                           named++;
                        } else {
                           dropped_wc++;
                        }
                     }
                  }
               }
            } else {
               /* Walk newest WC mappable BOs first so recently allocated command/upload
                * BOs (most likely to spill to Aperture Segment 1 under VRAM pressure)
                * are never starved behind older Local Segment 2 allocations. */
               for (uint32_t i = ws->cached_mappable_wc_count; i-- > 0;) {
                  wc_total_pages += d3dkmt_range_pages(
                     ws->cached_mappable_wc[i].gpu_va,
                     ws->cached_mappable_wc[i].length);
                  if (d3dkmt_tracked_read_add(
                         &ws->policy.layout, ranges, range_bo, &count, &read_pages,
                         ws->cached_mappable_wc[i].gpu_va,
                         ws->cached_mappable_wc[i].length,
                         ws->cached_mappable_wc[i].gpu_va,
                         ws->cached_mappable_wc[i].gpu_va +
                            ws->cached_mappable_wc[i].length))
                     named++;
                  else
                     dropped_wc++;
               }
            }
         } else {
            for (int pass = 0; pass < 2; pass++) {
               if (pass == 0 && kmd_wb_overflow && overflow_wb) {
                  /* Fallback loop (OOM in bo_cache): skipped ambient WB BOs
                   * may include KMD-explicit BOs, so fail closed. */
                  overflow_explicit = true;
                  continue;
               }
               for (uint32_t handle = 0; handle < dev->max_handle; handle++) {
                  struct agx_bo *bo = agx_lookup_bo(dev, handle);
                  if (p_atomic_read(&bo->refcnt) <= 0 || bo->va == NULL ||
                      bo->size == 0 ||
                      (bo->flags & (AGX_BO_PRIMARY | AGX_BO_NO_CPU_MAP |
                                    AGX_BO_READONLY | AGX_BO_EXEC |
                                    AGX_BO_EXPLICIT_CPU_SYNC |
                                    AGX_BO_NO_AMBIENT_CPU_READ)) != 0 ||
                      __atomic_load_n(&bo->d3dkmt_ww_tracked, __ATOMIC_ACQUIRE))
                     continue;
                  if (bo->_map == NULL &&
                      (bo->flags & (AGX_BO_SHARED | AGX_BO_EXTERNAL_CPU_MAP)) == 0)
                     continue;
                  const bool is_wb = (bo->flags & AGX_BO_WRITEBACK) != 0;
                  if ((pass == 0) != is_wb)
                     continue;
                  bool wb_tracked = false;
                  uint32_t wb_fgen = 0;
                  if (is_wb && handle < ws->wb_track_cap &&
                      ws->wb_track[handle].cpu_producer &&
                      (bo->flags & (AGX_BO_SHARED | AGX_BO_SHAREABLE)) == 0) {
                     wb_fgen = ws->wb_track[handle].flush_gen;
                     if (wb_fgen == ws->wb_track[handle].synced_gen)
                        continue;
                     wb_tracked = true;
                  }
                  if (!is_wb) {
                     wc_total_count++;
                     wc_total_pages += d3dkmt_range_pages(bo->va->addr, bo->size);
                  }
                  if (d3dkmt_tracked_read_add(
                         &ws->policy.layout, ranges, range_bo, &count,
                         &read_pages, bo->va->addr, bo->size, bo->va->addr,
                         bo->va->addr + bo->size)) {
                     if (wb_tracked && wb_syncs != NULL &&
                         wb_sync_count != NULL && *wb_sync_count < wb_sync_cap) {
                        wb_syncs[*wb_sync_count].handle = handle;
                        wb_syncs[*wb_sync_count].gen = wb_fgen;
                        (*wb_sync_count)++;
                     }
                     named++;
                  } else if (is_wb) {
                     dropped_wb++;
                     if (bo->d3dkmt_kmd_explicit_sync)
                        dropped_kmd_explicit = true;
                     if (kmd_wb_overflow) {
                        /* Fallback loop (OOM in bo_cache): later unvisited WB
                         * BOs may be KMD-explicit, so fail closed. */
                        overflow_wb = true;
                        dropped_kmd_explicit = true;
                        if (wb_tracked && wb_syncs != NULL &&
                            wb_sync_count != NULL &&
                            *wb_sync_count < wb_sync_cap) {
                           wb_syncs[*wb_sync_count].handle = handle;
                           wb_syncs[*wb_sync_count].gen = wb_fgen;
                           (*wb_sync_count)++;
                        }
                        break;
                     }
                     if (!d3dkmt_bo_ptr_reserve(&amb_pinned, amb_pinned_count,
                                                &amb_pinned_cap) ||
                         !d3dkmt_wb_clean_req_reserve(&amb_reqs, amb_req_count,
                                                      &amb_req_cap)) {
                        amb_alloc_failed = true;
                     } else if (d3dkmt_bo_try_reference(bo)) {
                        amb_pinned[amb_pinned_count++] = bo;
                        if (bo->uapi_handle != 0 && bo->size > 0) {
                           amb_reqs[amb_req_count++] =
                              (struct d3dkmt_wb_clean_req){
                                 .uapi_handle = bo->uapi_handle,
                                 .offset = 0u,
                                 .length = bo->size,
                                 .bo_size = bo->size,
                              };
                           if (wb_tracked && wb_syncs != NULL &&
                               wb_sync_count != NULL &&
                               *wb_sync_count < wb_sync_cap) {
                              wb_syncs[*wb_sync_count].handle = handle;
                              wb_syncs[*wb_sync_count].gen = wb_fgen;
                              (*wb_sync_count)++;
                           }
                        }
                     }
                  } else {
                     dropped_wc++;
                     if (bo->d3dkmt_kmd_explicit_sync)
                        dropped_kmd_explicit = true;
                  }
               }
            }
         }
         if (dropped_wc > 0 && ws->cached_ambient_wc_has_kmd_explicit)
            dropped_kmd_explicit = true;
         simple_mtx_unlock(&dev->bo_map_lock);

         if (!kmd_wb_overflow && (dropped_wb > 0u || amb_alloc_failed)) {
            /* Dropped ambient WB BOs may reside on direct-mapped WB pages that
             * require EL1 DC CVAC in addition to KMD's shadow sweep. Clean all
             * pinned dropped ambient WB BOs unlocked via D3DKMTInvalidateCache
             * and fail closed if InvalidateCache is unavailable, OOM, or fails. */
            bool amb_cleaned =
               !amb_alloc_failed && ws->fns.InvalidateCache != NULL;
            if (amb_cleaned && amb_req_count > 0u)
               d3dkmt_ww_publish_barrier(true);
            for (size_t i = 0u; i < amb_req_count && amb_cleaned; ++i) {
               if (!d3dkmt_ww_invalidate_wb_fallback(
                      ws, amb_reqs[i].uapi_handle, amb_reqs[i].offset,
                      amb_reqs[i].length, amb_reqs[i].bo_size)) {
                  amb_cleaned = false;
               }
            }
            for (size_t i = 0u; i < amb_pinned_count; ++i)
               agx_bo_unreference(dev, amb_pinned[i]);
            free(amb_pinned);
            free(amb_reqs);
            if (!amb_cleaned) {
               errno = EIO;
               return -1;
            }
         } else {
            free(amb_pinned);
            free(amb_reqs);
         }
         if (dropped_wb > 0 || dropped_wc > 0) {
            /* Fail closed: never drop CPU-visible mapped WC/WB BOs from the
             * shadow sync set when read_ranges hits its 256-range or 16384-page
             * cap. Request only the overflowing cache class's shadow sweep. */
            if (dropped_wb > 0)
               overflow_wb = true;
            if (dropped_wc > 0)
               overflow_wc = true;
            if (dropped_kmd_explicit)
               overflow_explicit = true;
            fallback_reason |= (1u << 5);
            static bool logged_drop = false;
            if (!logged_drop) {
               logged_drop = true;
               d3dkmt_log_flushed(
                  "agxw-v6: non-primary mappable read_ranges capped: dropped_wc=%u/%u (wc_pages=%llu) dropped_wb=%u ranges=%u pages=%llu\n",
                  dropped_wc, wc_total_count, (unsigned long long)wc_total_pages,
                  dropped_wb, count, (unsigned long long)read_pages);
            }
         }
      }

      const uint32_t sync_flags = agx_d3dkmt_submit_sync_flags(
         ws->granular_shadow_sync, overflow_explicit, overflow_wb, overflow_wc);
      if (sync_flags_out)
         *sync_flags_out = sync_flags;

      if (sync_flags != 0u) {
         static uint32_t logged_fb = 0;
         if (logged_fb < 4u || (unlikely(agx_perfstats_on) && (logged_fb & 31u) == 0u)) {
            d3dkmt_log_flushed(
               "agxw-v6: shadow_sync_fallback #%u flags=0x%x reason=0x%x ranges=%u pages=%llu (prim=%llu cpu=%llu) cpu_reads=%u exp=%u nonexp=%u\n",
               logged_fb, sync_flags, fallback_reason, count,
               (unsigned long long)read_pages,
               (unsigned long long)prim_pages,
               (unsigned long long)(after_cpu_pages - prim_pages),
               cpu_read_count, exp_dirty, nonexp_dirty);
         }
         logged_fb++;
      }

      *range_count = count;
      if (named_bos)
         *named_bos = named;
      return 0;
   }

   if (agx_d3dkmt_read_set_names_staging(v6) &&
       agx_d3dkmt_read_range_add_layout(
          &ws->policy.layout, ranges, &count,
          AGXW_MAX_READ_RANGES_PER_SUBMIT,
          staging_va, staging->size) != AGX_D3DKMT_OK)
      return -1;

   simple_mtx_lock(&dev->bo_map_lock);
   for (uint32_t handle = 0; handle < dev->max_handle; handle++) {
      struct agx_bo *bo = agx_lookup_bo(dev, handle);
      uint64_t gpu_va;

      if (bo->refcnt <= 0 || bo->va == NULL || bo->size == 0 ||
          !agx_d3dkmt_read_set_names_bo(
             v6, bo->_map != NULL,
             (bo->flags & (AGX_BO_SHARED | AGX_BO_SHAREABLE)) != 0))
         continue;
      bool wb_tracked = false;
      uint32_t wb_fgen = 0;
      if (handle < ws->wb_track_cap && ws->wb_track[handle].cpu_producer &&
          (bo->flags & (AGX_BO_WRITEBACK | AGX_BO_SHARED | AGX_BO_SHAREABLE)) ==
             AGX_BO_WRITEBACK) {
         wb_fgen = ws->wb_track[handle].flush_gen;
         if (wb_fgen == ws->wb_track[handle].synced_gen)
            continue;
         wb_tracked = true;
      }
      gpu_va = bo->va->addr;
      if (d3dkmt_read_range_add_coalescing(
             &ws->policy.layout, ranges, &count,
             AGXW_MAX_READ_RANGES_PER_SUBMIT,
             gpu_va, bo->size) != AGX_D3DKMT_OK) {
         simple_mtx_unlock(&dev->bo_map_lock);
         errno = ENOSPC;
         return -1;
      }
      if (wb_tracked && wb_syncs != NULL && wb_sync_count != NULL &&
          *wb_sync_count < wb_sync_cap) {
         wb_syncs[*wb_sync_count].handle = handle;
         wb_syncs[*wb_sync_count].gen = wb_fgen;
         (*wb_sync_count)++;
      }
      named++;
   }
   simple_mtx_unlock(&dev->bo_map_lock);
   *range_count = count;
   if (named_bos)
      *named_bos = named;
   return 0;
}

/* The per-submit line: only the first 4 submits to avoid per-frame stderr flushes. */
static bool
d3dkmt_v6_sample(struct agx_d3dkmt_winsys *ws, uint32_t n)
{
   return ws->v6_log && n <= 4u;
}

/* -------------------------------------------------------------------------
 * GET_PARAMS.
 *
 * KMTQAITYPE_UMDRIVERPRIVATE is the WDDM-native miniport->UMD capability
 * channel (it is what DxgkDdiQueryAdapterInfo(DXGKQAITYPE_UMDRIVERPRIVATE)
 * exists to serve, and what every vendor UMD uses for exactly this). It is
 * queried once at open; this op is a copy out of that cached blob.
 * ------------------------------------------------------------------------- */
static int
d3dkmt_escape(struct agx_d3dkmt_winsys *ws, uint32_t op, void *payload,
              uint32_t payload_size)
{
   /*
    * CONTRACT.md SS8: exactly two escapes exist, both pure device-property
    * reads with no WDDM equivalent -- GET_PARAMS and GET_TIME. Nothing that
    * allocates, binds, submits or synchronises goes through one, because an
    * escape for any of those would rebuild the private-side-channel split
    * this whole port exists to remove.
    */
   const uint32_t total = (uint32_t)sizeof(struct agxw_escape_header) +
                          payload_size;
   uint8_t *blob = malloc(total);
   if (blob == NULL) {
      errno = ENOMEM;
      return -1;
   }

   struct agxw_escape_header hdr = {
      .magic = AGXW_ESCAPE_MAGIC,
      .version = AGXW_ESCAPE_VERSION,
      .op = op,
      .payload_size = payload_size,
      .status = -ENODEV,
   };
   memcpy(blob, &hdr, sizeof(hdr));
   memset(blob + sizeof(hdr), 0, payload_size);

   struct agx_kmt_escape escape = {
      .hAdapter = ws->adapter,
      .pPrivateDriverData = blob,
      .PrivateDriverDataSize = total,
   };

   agx_kmt_status st = ws->fns.Escape(&escape);
   if (!AGX_KMT_SUCCESS(st)) {
      free(blob);
      return agx_d3dkmt_fail(st);
   }

   memcpy(&hdr, blob, sizeof(hdr));
   if (hdr.status != 0) {
      free(blob);
      errno = -hdr.status;
      return -1;
   }

   memcpy(payload, blob + sizeof(hdr), payload_size);
   free(blob);
   return 0;
}

/*
 * The KMD's own geometry for an allocation this device has opened (see
 * agx_d3dkmt_core.h, "Imported allocation geometry"). Unlike the device
 * property escapes above it carries an input -- the allocation handle -- and
 * is issued on ws->device so the KMD resolves that handle in this process.
 * Any failure, including a KMD that does not know the op, leaves *info zeroed
 * and returns -1, which the import paths treat as "no KMD size": fail closed.
 */
static int
d3dkmt_query_allocation(struct agx_d3dkmt_winsys *ws, agx_kmt_handle allocation,
                        struct agx_d3dkmt_allocation_info *info)
{
   struct {
      struct agxw_escape_header hdr;
      struct agx_d3dkmt_allocation_info info;
   } blob;
   static_assert(sizeof(blob) == sizeof(struct agxw_escape_header) +
                                    sizeof(struct agx_d3dkmt_allocation_info),
                 "allocation query escape is header + payload, unpadded");

   memset(info, 0, sizeof(*info));
   memset(&blob, 0, sizeof(blob));
   blob.hdr = (struct agxw_escape_header){
      .magic = AGXW_ESCAPE_MAGIC,
      .version = AGXW_ESCAPE_VERSION,
      .op = AGX_D3DKMT_ESC_QUERY_ALLOCATION,
      .payload_size = sizeof(blob.info),
   };
   blob.info = (struct agx_d3dkmt_allocation_info){
      .version = AGX_D3DKMT_ALLOCATION_INFO_VERSION,
      .struct_size = sizeof(blob.info),
      .allocation = allocation,
   };

   struct agx_kmt_escape escape = {
      .hAdapter = ws->adapter,
      .hDevice = ws->device,
      .pPrivateDriverData = &blob,
      .PrivateDriverDataSize = sizeof(blob),
   };

   agx_kmt_status st = ws->fns.Escape(&escape);
   if (!AGX_KMT_SUCCESS(st)) {
      errno = ENOTSUP;
      return -1;
   }
   if (blob.hdr.status != 0) {
      errno = -blob.hdr.status;
      return -1;
   }

   *info = blob.info;
   return 0;
}

/*
 * GET_PARAMS. One of the two escapes -- the AGX global parameter block has no
 * WDDM equivalent at all, and KMTQAITYPE_UMDRIVERPRIVATE is spoken for by the
 * adapter identity blob (CONTRACT.md SS2.4, SS8).
 *
 * Fetched once at open, because agx_open_device() calls this before anything
 * else and the values never change; this op is a copy out of that cache.
 */
static ssize_t
d3dkmt_get_params(struct agx_device *dev, void *buf, size_t size)
{
   struct agx_d3dkmt_winsys *ws = agx_d3dkmt_ws(dev);

   memset(buf, 0, size);

   if (ws->params == NULL || ws->params_size == 0)
      return -EINVAL;

   memcpy(buf, ws->params, MIN2(size, (size_t)ws->params_size));
   return (ssize_t)ws->params_size;
}

/* -------------------------------------------------------------------------
 * GEM_BIND_OBJECT (timestamp objects).
 *
 * AGX registers a BO with the firmware's timestamp-object table and gets back
 * a firmware-scoped handle that goes into drm_asahi_cmd_render::ts_vtx /
 * ts_frag.
 *
 * CONTRACT.md SS3.5 puts this on AGXW_ALLOC_TIMESTAMP: the KMD does the
 * context-0 bind at ALLOCATION time and returns object_handle in the output
 * private data. That is the right shape, and it is not an escape -- but it
 * does not fit the current call flow, and this is a contract gap to close
 * rather than something the UMD can paper over:
 *
 *   1. struct agxw_alloc_private has no object_handle field. It is
 *      {version, struct_size, size, flags, align_log2, reserved}, so there is
 *      nowhere for SS3.5's promised output to go.
 *   2. hk_query_pool.c:287 calls agx_bind_timestamps() on a BO that
 *      agx_bo_create() has ALREADY created, so the winsys cannot know at
 *      create time that an allocation will be a timestamp buffer. Making it
 *      knowable means a new agx_bo_flags bit plumbed through
 *      hk_create_query_pool -- small, but a Honeykrisp change, not a winsys
 *      one.
 *
 * Until both are settled this op is an identity: the "object handle" IS the
 * allocation handle, which is a value the miniport already has and can map to
 * a firmware slot lazily when it parses ts_vtx/ts_frag out of the command
 * stream. That is still not an escape, and it keeps timestamp queries on the
 * same allocator as everything else.
 * ------------------------------------------------------------------------- */
static int
d3dkmt_bo_bind_object(struct agx_device *dev,
                      struct drm_asahi_gem_bind_object *bind)
{
   (void)dev;

   if (bind->op != DRM_ASAHI_BIND_OBJECT_OP_BIND) {
      errno = EINVAL;
      return -1;
   }

   if (bind->handle == 0) {
      errno = EINVAL;
      return -1;
   }

   bind->object_handle = bind->handle;
   return 0;
}

static int
d3dkmt_bo_unbind_object(struct agx_device *dev, uint32_t object_handle)
{
   (void)dev;
   (void)object_handle;
   return 0;
}

/* -------------------------------------------------------------------------
 * SUBMIT.
 * ------------------------------------------------------------------------- */
static struct agx_bo *
staging_for(struct agx_device *dev, struct agx_d3dkmt_ctx *ctx, uint32_t size,
            size_t *out_offset)
{
   struct agx_d3dkmt_winsys *ws = agx_d3dkmt_ws(dev);
   unsigned slot = ctx->staging_slot;

   if (ctx->staging_retire[slot] != 0) {
      /* Wait for this ring slot to retire before overwriting its memory. */
      if (d3dkmt_wait_fence_for(ws, AGX_PERF_WAIT_RING, ctx->fence,
                                ctx->fence_cpu, ctx->staging_retire[slot],
                                AGX_D3DKMT_INFINITE))
         return NULL;
   }

   if (size <= AGX_D3DKMT_STAGING_SLOT_SIZE) {
      if (ctx->staging_ring == NULL) {
         /* KMD explicitly syncs [DmaBufferVirtualAddress, +DmaBufferSize) before
          * reading the ADM1 command header (AgxwSubmitG17Locked) and the GPU
          * never reads or writes the DMA staging ring, so keep it out of
          * ambient per-submit v6 read_ranges and conservative write sets. */
         ctx->staging_ring = agx_bo_create(
            dev, (size_t)AGX_D3DKMT_STAGING_RING * AGX_D3DKMT_STAGING_SLOT_SIZE,
            0, AGX_BO_NO_AMBIENT_CPU_READ | AGX_BO_NO_CONSERVATIVE_WRITE,
            "D3DKMT cmdbuf ring");
         if (ctx->staging_ring == NULL)
            return NULL;
      }
      *out_offset = (size_t)slot * AGX_D3DKMT_STAGING_SLOT_SIZE;
      return ctx->staging_ring;
   }

   struct agx_bo *bo = ctx->staging[slot];
   if (bo != NULL && bo->size < size) {
      agx_bo_unreference(dev, bo);
      bo = ctx->staging[slot] = NULL;
   }

   if (bo == NULL) {
      size_t alloc = ALIGN_POT(MAX2((size_t)size, (size_t)AIL_PAGESIZE),
                               AIL_PAGESIZE);
      /* CPU only writes the DMA header + cmdbuf sequentially and never reads
       * it back; write-combined avoids per-submit D3DKMTInvalidateCache.
       * KMD syncs the active DMA slice directly, so keep out of ambient v6
       * read_ranges and conservative write sets. */
      bo = agx_bo_create(
         dev, alloc, 0,
         AGX_BO_NO_AMBIENT_CPU_READ | AGX_BO_NO_CONSERVATIVE_WRITE,
         "D3DKMT cmdbuf");
      if (bo == NULL)
         return NULL;
      ctx->staging[slot] = bo;
   }

   *out_offset = 0;
   return bo;
}

static uint32_t
d3dkmt_count_hw_cmds(const uint8_t *cmdbuf, uint32_t size)
{
   uint32_t off = 0;
   uint32_t hw = 0;

   while (off < size) {
      if ((uint64_t)off + sizeof(struct drm_asahi_cmd_header) > (uint64_t)size)
         return 0;
      struct drm_asahi_cmd_header hdr;
      memcpy(&hdr, cmdbuf + off, sizeof(hdr));
      if ((uint64_t)off + sizeof(hdr) + hdr.size > (uint64_t)size)
         return 0;
      if (hdr.cmd_type == DRM_ASAHI_CMD_RENDER ||
          hdr.cmd_type == DRM_ASAHI_CMD_COMPUTE) {
         hw++;
      } else if (hdr.cmd_type != DRM_ASAHI_SET_RENDER_RESOURCES &&
                 hdr.cmd_type != DRM_ASAHI_SET_COMPUTE_RESOURCES &&
                 hdr.cmd_type != DRM_ASAHI_SET_VERTEX_ATTACHMENTS &&
                 hdr.cmd_type != DRM_ASAHI_SET_FRAGMENT_ATTACHMENTS &&
                 hdr.cmd_type != DRM_ASAHI_SET_COMPUTE_ATTACHMENTS) {
         return 0;
      }
      off += (uint32_t)sizeof(hdr) + hdr.size;
   }
   return hw;
}

/* Rebase ioctl-relative VDM/CDM barrier indices when appending commands into a
 * coalesced submission (base_vdm / base_cdm > 0), and enforce full ordering
 * against all preceding commands of this context when an in-flight same-context
 * semaphore wait was elided (elided_self_wait).
 *
 * On multi-subqueue hardware with EXACT_PRIOR_BARRIERS (e.g. G15S/G15C), VDM
 * and CDM execute on concurrent firmware rings; eliding a same-context
 * WaitForSynchronizationObjectFromGpu without upgrading BARRIER_NONE (0xffff)
 * to base_vdm / base_cdm (0 for prior submissions, or the coalesced prefix
 * count) allows a command on one subqueue to race ahead of an earlier
 * submission's command on the other subqueue.
 *
 * Reads only from cached src and writes modified fields into dst (which may
 * alias src or point to write-combined staging memory). */
static void
d3dkmt_patch_cmdbuf_barriers(const uint8_t *src, uint8_t *dst, uint32_t size,
                             uint16_t base_vdm, uint16_t base_cdm,
                             bool elided_self_wait,
                             uint16_t *out_add_vdm, uint16_t *out_add_cdm)
{
   uint16_t add_vdm = 0, add_cdm = 0;

   for (uint32_t off = 0; off + sizeof(struct drm_asahi_cmd_header) <= size;) {
      struct drm_asahi_cmd_header hdr;
      memcpy(&hdr, src + off, sizeof(hdr));
      uint32_t step = (uint32_t)sizeof(hdr) + hdr.size;
      if (step > size - off)
         break;
      if (hdr.cmd_type == DRM_ASAHI_CMD_RENDER ||
          hdr.cmd_type == DRM_ASAHI_CMD_COMPUTE) {
         bool hdr_changed = false;
         if (hdr.vdm_barrier != DRM_ASAHI_BARRIER_NONE) {
            if (base_vdm > 0) {
               hdr.vdm_barrier += base_vdm;
               hdr_changed = true;
            }
         } else if (elided_self_wait) {
            hdr.vdm_barrier = base_vdm;
            hdr_changed = true;
         }
         if (hdr.cdm_barrier != DRM_ASAHI_BARRIER_NONE) {
            if (base_cdm > 0) {
               hdr.cdm_barrier += base_cdm;
               hdr_changed = true;
            }
         } else if (elided_self_wait) {
            hdr.cdm_barrier = base_cdm;
            hdr_changed = true;
         }
         if (hdr_changed)
            memcpy(dst + off, &hdr, sizeof(hdr));

         if (hdr.cmd_type == DRM_ASAHI_CMD_RENDER &&
             hdr.size >= sizeof(struct drm_asahi_cmd_render)) {
            const uint32_t pay_off = off + (uint32_t)sizeof(hdr);
            uint32_t flags;
            memcpy(&flags,
                   src + pay_off + offsetof(struct drm_asahi_cmd_render, flags),
                   sizeof(flags));
            if (elided_self_wait && (flags & DRM_ASAHI_RENDER_FRAGMENT_BARRIERS)) {
               flags &= ~(uint32_t)DRM_ASAHI_RENDER_FRAGMENT_BARRIERS;
               memcpy(dst + pay_off + offsetof(struct drm_asahi_cmd_render, flags),
                      &flags, sizeof(flags));
            }
            if ((flags & DRM_ASAHI_RENDER_STAGE_PREFIXES) &&
                (hdr.size == sizeof(struct drm_asahi_cmd_render_with_stage_prefixes) ||
                 hdr.size == sizeof(struct drm_asahi_cmd_render_staged))) {
               const uint32_t sp_off =
                  pay_off + hdr.size -
                  (uint32_t)sizeof(struct drm_asahi_render_stage_prefixes);
               struct drm_asahi_render_stage_prefixes sp;
               memcpy(&sp, src + sp_off, sizeof(sp));
               bool sp_changed = false;
               if (sp.ta_vdm_barrier != DRM_ASAHI_BARRIER_NONE) {
                  if (base_vdm > 0) {
                     sp.ta_vdm_barrier += base_vdm;
                     sp_changed = true;
                  }
               } else if (elided_self_wait) {
                  sp.ta_vdm_barrier = base_vdm;
                  sp_changed = true;
               }
               if (sp.ta_cdm_barrier != DRM_ASAHI_BARRIER_NONE) {
                  if (base_cdm > 0) {
                     sp.ta_cdm_barrier += base_cdm;
                     sp_changed = true;
                  }
               } else if (elided_self_wait) {
                  sp.ta_cdm_barrier = base_cdm;
                  sp_changed = true;
               }
               if (sp_changed)
                  memcpy(dst + sp_off, &sp, sizeof(sp));
            } else if ((flags & DRM_ASAHI_RENDER_COMPUTE_STAGE_BARRIERS) &&
                       hdr.size == sizeof(struct drm_asahi_cmd_render_with_stage_prior)) {
               const uint32_t ta_off =
                  pay_off +
                  offsetof(struct drm_asahi_cmd_render_with_stage_prior,
                           ta_cdm_barrier);
               uint16_t ta_cdm;
               memcpy(&ta_cdm, src + ta_off, sizeof(ta_cdm));
               bool ta_changed = false;
               if (ta_cdm != DRM_ASAHI_BARRIER_NONE) {
                  if (base_cdm > 0) {
                     ta_cdm += base_cdm;
                     ta_changed = true;
                  }
               } else if (elided_self_wait) {
                  ta_cdm = base_cdm;
                  ta_changed = true;
               }
               if (ta_changed)
                  memcpy(dst + ta_off, &ta_cdm, sizeof(ta_cdm));
            }
         }
         if (hdr.cmd_type == DRM_ASAHI_CMD_RENDER)
            add_vdm++;
         else
            add_cdm++;
      }
      off += step;
   }
   if (out_add_vdm)
      *out_add_vdm = add_vdm;
   if (out_add_cdm)
      *out_add_cdm = add_cdm;
}

struct d3dkmt_present_wait {
   agx_kmt_handle hContext;
   agx_kmt_handle fence;
   const volatile uint64_t *cpu;
   uint64_t due;
};

/* Snapshot and consume pending present-order state while ws->lock is already
 * held so non-present submissions pay a single predicted-not-taken branch and
 * zero extra lock acquisitions. */
static inline struct d3dkmt_present_wait
d3dkmt_take_present_wait_locked(struct agx_d3dkmt_ctx *ctx)
{
   const uint64_t due = ctx->present_due;
   if (likely(due == 0))
      return (struct d3dkmt_present_wait){0};
   ctx->present_due = 0;
   return (struct d3dkmt_present_wait){
      .hContext = ctx->hContext,
      .fence = ctx->present_fence,
      .cpu = ctx->present_cpu,
      .due = due,
   };
}

/* The caller has just submitted to `ctx`, snapshotted `w` under ws->lock, and
 * still holds `ctx->submit_refs` so `w->fence` / `w->cpu` stay live. */
static void
d3dkmt_wait_for_present(struct agx_d3dkmt_winsys *ws,
                        const struct d3dkmt_present_wait *w)
{
   if (w->due == 0 || w->fence == 0 ||
       (w->cpu != NULL && *w->cpu >= w->due))
      return;

   const agx_kmt_handle fence[1] = {w->fence};
   const uint64_t value[1] = {w->due};
   const struct agx_kmt_waitsyncfromgpu wait = {
      .hContext = w->hContext,
      .ObjectCount = 1,
      .ObjectHandleArray = fence,
      .MonitoredFenceValueArray = value,
   };
   agx_kmt_status st = ws->fns.WaitForSynchronizationObjectFromGpu(&wait);
   /* Only the order is lost, no picture depends on it. */
   if (!AGX_KMT_SUCCESS(st)) {
      if (__atomic_load_n(&ws->present_wait_err_logged, __ATOMIC_RELAXED) < 8u &&
          __atomic_fetch_add(&ws->present_wait_err_logged, 1u,
                             __ATOMIC_RELAXED) < 8u) {
         d3dkmt_log_flushed(
            "present order: wait failed status=0x%08x ctx=0x%x\n",
            (unsigned)st, (unsigned)w->hContext);
      }
   }
}

static int
d3dkmt_flush_ctx(struct agx_device *dev, uint32_t queue_id)
{
   struct agx_d3dkmt_winsys *ws = agx_d3dkmt_ws(dev);
   if (ws == NULL)
      return 0;

   struct agx_d3dkmt_ctx *ctx = NULL;
   for (;;) {
      AcquireSRWLockExclusive(&ws->sync_avail_lock);
      uint64_t seq = ws->sync_avail_seq;
      ReleaseSRWLockExclusive(&ws->sync_avail_lock);

      simple_mtx_lock(&ws->lock);
      ctx = ctx_get(ws, queue_id);
      if (ctx == NULL) {
         simple_mtx_unlock(&ws->lock);
         return 0;
      }
      if (!ctx->defer_flushing && ctx->submit_refs == 0) {
         if (ctx->defer_hw_cmds == 0) {
            simple_mtx_unlock(&ws->lock);
            return 0;
         }
         if (ws->device_lost || ctx->submit_failed) {
            simple_mtx_unlock(&ws->lock);
            errno = EIO;
            return -1;
         }
         ctx->submit_refs = 1;
         ctx->defer_flushing = true;
         ws->active_submits++;
         break;
      }
      if (ws->device_lost || ctx->submit_failed) {
         simple_mtx_unlock(&ws->lock);
         errno = EIO;
         return -1;
      }
      simple_mtx_unlock(&ws->lock);

      AcquireSRWLockExclusive(&ws->sync_avail_lock);
      if (ws->sync_avail_seq == seq)
         SleepConditionVariableSRW(&ws->sync_avail_cv, &ws->sync_avail_lock, 5, 0);
      ReleaseSRWLockExclusive(&ws->sync_avail_lock);
   }

   const unsigned staging_slot = ctx->staging_slot;
   const uint32_t cmdbuf_size = ctx->defer_cmdbuf_size;
   const uint32_t flushed_hw_cmds = ctx->defer_hw_cmds;
   if (unlikely(agx_perfstats_on)) {
      p_atomic_inc(&agx_perfstats.defer_flushes);
      p_atomic_add(&agx_perfstats.defer_cmds_total, flushed_hw_cmds);
   }
   const uint32_t submit_flags = ctx->defer_flags;
   const struct agx_primary_write_set primary_writes = ctx->defer_primary_writes;
   const struct agx_primary_write_set primary_reads = ctx->defer_primary_reads;
   const bool include_ambient_reads = ctx->defer_include_ambient_reads;
   const uint32_t cpu_read_count = ctx->defer_cpu_read_count;
   const uint32_t n_wait = ctx->defer_wait_count;
   agx_kmt_handle waits[AGX_D3DKMT_DEFER_MAX_WAITS];
   uint64_t wait_values[AGX_D3DKMT_DEFER_MAX_WAITS];
   if (n_wait > 0) {
      memcpy(waits, ctx->defer_waits, n_wait * sizeof(waits[0]));
      memcpy(wait_values, ctx->defer_wait_values, n_wait * sizeof(wait_values[0]));
   }
   const uint32_t n_out = ctx->defer_sig_count;
   uint32_t sig_handles[AGX_D3DKMT_DEFER_MAX_OUT_SYNCS];
   agx_kmt_handle signals[AGX_D3DKMT_DEFER_MAX_OUT_SYNCS + 1];
   uint64_t signal_values[AGX_D3DKMT_DEFER_MAX_OUT_SYNCS + 1];
   for (uint32_t i = 0; i < n_out; ++i) {
      sig_handles[i] = ctx->defer_sigs[i].handle;
      signals[i] = ctx->defer_sigs[i].kmt;
      signal_values[i] = ctx->defer_sigs[i].val;
   }
   const agx_kmt_handle hContext = ctx->hContext;
   d3dkmt_explicit_dirty_commit_locked(ws, NULL, 0, 0);
   simple_mtx_unlock(&ws->lock);

   int ret = -1;
   size_t staging_offset = 0;
   struct agx_bo *staging =
      staging_for(dev, ctx,
                  (uint32_t)sizeof(struct agxw_dma_header) + cmdbuf_size,
                  &staging_offset);
   if (staging == NULL) {
      errno = ENOMEM;
      goto out;
   }

   uint8_t *map_base = agx_bo_map(staging);
   if (map_base == NULL) {
      errno = ENOMEM;
      goto out;
   }
   uint8_t *map = map_base + staging_offset;

   struct agxw_dma_header dma = {
      .magic = AGXW_DMA_MAGIC,
      .header_size = sizeof(dma),
      .cmdbuf_size = cmdbuf_size,
   };
   memcpy(map, &dma, sizeof(dma));
   memcpy(map + sizeof(dma), ctx->defer_cmdbuf, cmdbuf_size);

   const size_t priv_capacity = sizeof(struct agxw_submit_private_v3) +
      (AGXW_MAX_READ_RANGES_PER_SUBMIT +
       (dev->primary_write_contract ? AGXW_MAX_PRIMARY_WRITE_RANGES : 0)) *
         sizeof(struct agxw_submit_read_range);
   if (ctx->priv_scratch_cap < priv_capacity) {
      void *buf = malloc(priv_capacity);
      if (buf == NULL) {
         errno = ENOMEM;
         goto out;
      }
      free(ctx->priv_scratch);
      ctx->priv_scratch = buf;
      ctx->priv_scratch_cap = priv_capacity;
   }
   struct agxw_submit_private_v3 *priv =
      (struct agxw_submit_private_v3 *)ctx->priv_scratch;
   memset(priv, 0, sizeof(*priv));
   struct agxw_submit_read_range *read_ranges =
      (struct agxw_submit_read_range *)(priv + 1);
   uint32_t named_bos = 0;
   struct d3dkmt_wb_sync_entry wb_syncs[64];
   uint32_t wb_sync_count = 0;
   uint32_t submit_sync_flags = 0u;
   uint64_t dirty_snapshot_gen = 0;
   if (d3dkmt_build_read_set(
          dev, ctx, staging, primary_reads.observed ? &primary_reads : NULL,
          include_ambient_reads,
          ctx->defer_cpu_reads, cpu_read_count, false,
          read_ranges, &priv->read_range_count, &named_bos,
          wb_syncs, &wb_sync_count, 64u, &submit_sync_flags,
          &dirty_snapshot_gen) != 0) {
      if (agx_d3dkmt_v6_first(ws, AGX_D3DKMT_V6_READ_SET))
         d3dkmt_log_flushed("agxw-v6: refused kind=read-set errno=%d (more than %u ranges, "
                            "or a range outside the user window)\n",
                            errno, AGXW_MAX_READ_RANGES_PER_SUBMIT);
      goto out;
   }
   priv->base.version = AGXW_SUBMIT_PRIVATE_VERSION_V3;
   priv->base.struct_size = sizeof(*priv);
   priv->base.in_sync_count = 0;
   priv->base.out_sync_count = 0;
   priv->base.flags = AGXW_SUBMIT_READ_SET_COMPLETE |
      ((submit_flags & AGX_SUBMIT_WRITE_SET_COMPLETE)
          ? AGXW_SUBMIT_WRITE_SET_COMPLETE : 0);
   uint32_t priv_size = (uint32_t)sizeof(*priv) +
      priv->read_range_count * sizeof(*read_ranges);
   if (dev->primary_write_contract) {
      struct agxw_submit_private_v6 *v6 = (void *)priv;
      v6->base.version = AGXW_AGREE_SUBMIT_VERSION;
      v6->base.flags = AGXW_AGREE_V6_FLAGS | AGXW_SUBMIT_HOST_WRITES_RELEASED |
         submit_sync_flags;
      v6->primary_write_range_count = primary_writes.count;
      struct agxw_submit_read_range *writes = read_ranges + v6->read_range_count;
      for (unsigned i = 0; i < primary_writes.count; i++)
         writes[i] = (struct agxw_submit_read_range){
            primary_writes.ranges[i].address, primary_writes.ranges[i].size};
      priv_size += primary_writes.count * sizeof(*writes);
   }
   if (agxw_submit_private_validate_layout(&priv->base, priv_size,
                                           &ws->policy.layout) != 0) {
      if (agx_d3dkmt_v6_first(ws, AGX_D3DKMT_V6_VALIDATOR)) {
         const uint32_t w = dev->primary_write_contract ? primary_writes.count : 0;
         const struct agxw_submit_read_range *wvec = read_ranges + priv->read_range_count;
         d3dkmt_log_flushed("agxw-v6: refused kind=validator-defer reads=%u read_pages=%llu "
                            "writes=%u write_pages=%llu bytes=%u w0=0x%llx+0x%llx\n",
                            priv->read_range_count,
                            (unsigned long long)d3dkmt_v6_pages(read_ranges, priv->read_range_count),
                            w,
                            (unsigned long long)d3dkmt_v6_pages(wvec, w),
                            priv_size,
                            (unsigned long long)(w ? wvec[0].gpu_va : 0ull),
                            (unsigned long long)(w ? wvec[0].length : 0ull));
      }
      errno = EINVAL;
      goto out;
   }
   if (agx_bo_sync_for_device(
          staging, staging_offset,
          (size_t)sizeof(struct agxw_dma_header) + cmdbuf_size))
      goto out;

   if (d3dkmt_sync_residency_for_submit(ws, hContext) != 0)
      goto out;

   /* Advance ctx->fence_next only after all fallible pre-submit work
    * (staging, read-set, layout validation, cache sync, residency paging)
    * succeeds, mirroring d3dkmt_submit() so transient errors never strand
    * ctx->fence_next ahead of any queued SignalSynchronizationObject. */
   simple_mtx_lock(&ws->lock);
   const uint64_t retire = ++ctx->fence_next;
   signals[n_out] = ctx->fence;
   signal_values[n_out] = retire;
   const uint32_t n_sig = n_out + 1;
   simple_mtx_unlock(&ws->lock);

   if (n_wait > 0) {
      struct agx_kmt_waitsyncfromgpu wait = {
         .hContext = hContext,
         .ObjectCount = n_wait,
         .ObjectHandleArray = waits,
         .MonitoredFenceValueArray = wait_values,
      };
      agx_kmt_status st = ws->fns.WaitForSynchronizationObjectFromGpu(&wait);
      if (!AGX_KMT_SUCCESS(st)) {
         d3dkmt_log_flushed("agxw-v6: defer-flush gpu-wait failed status=0x%08x objects=%u ctx=0x%x\n",
                            (unsigned)st, n_wait, (unsigned)hContext);
         ret = agx_d3dkmt_fail(st);
         agx_d3dkmt_mark_device_lost(ws, ctx);
         goto out;
      }
   }

   struct agx_kmt_submitcommand cmd = {
      .Commands = staging->va->addr + staging_offset,
      .CommandLength = (uint32_t)sizeof(struct agxw_dma_header) + cmdbuf_size,
      .pPrivateDriverData = priv,
      .PrivateDriverDataSize = priv_size,
      .BroadcastContextCount = 1,
      .BroadcastContext = {hContext},
   };
   agx_kmt_status st = ws->fns.SubmitCommand(&cmd);
   AGX_PERF_INC(submits);
   if (!AGX_KMT_SUCCESS(st)) {
      const struct agxw_submit_private_v6 *v6p = (const void *)priv;
      d3dkmt_log_flushed("agxw-v6: defer-flush SubmitCommand failed status=0x%08x ctx=0x%x "
                         "cmdLen=%u privLen=%u reads=%u writes=%u\n",
                         (unsigned)st, (unsigned)hContext, cmd.CommandLength,
                         cmd.PrivateDriverDataSize, v6p->read_range_count,
                         dev->primary_write_contract ? v6p->primary_write_range_count : 0u);
      ret = agx_d3dkmt_fail(st);
      agx_d3dkmt_mark_device_lost(ws, ctx);
      goto out;
   }
   d3dkmt_wb_sync_commit(dev, wb_syncs, wb_sync_count);

   struct agx_kmt_signalsyncfromgpu signal = {
      .hContext = hContext,
      .ObjectCount = n_sig,
      .ObjectHandleArray = signals,
      .MonitoredFenceValueArray = signal_values,
   };
   st = ws->fns.SignalSynchronizationObjectFromGpu(&signal);
   if (!AGX_KMT_SUCCESS(st)) {
      d3dkmt_log_flushed("agxw-v6: defer-flush gpu-signal failed status=0x%08x objects=%u ctx=0x%x\n",
                         (unsigned)st, n_sig, (unsigned)hContext);
      ret = agx_d3dkmt_fail(st);
      agx_d3dkmt_mark_completion_unknown(ws, ctx);
      goto out;
   }

   simple_mtx_lock(&ws->lock);
   for (uint32_t i = 0; i < n_out; ++i) {
      struct agx_d3dkmt_sync *e =
         agx_d3dkmt_sync_table_get(&ws->syncs, sig_handles[i]);
      if (e != NULL && signal_values[i] > e->submitted)
         e->submitted = signal_values[i];
   }
   ctx->staging_retire[staging_slot] = retire;
   ctx->staging_slot = (staging_slot + 1) % AGX_D3DKMT_STAGING_RING;
   d3dkmt_explicit_dirty_commit_locked(ws, ctx, dirty_snapshot_gen, retire);
   const struct d3dkmt_present_wait present_wait =
      d3dkmt_take_present_wait_locked(ctx);
   simple_mtx_unlock(&ws->lock);
   if (unlikely(present_wait.due != 0))
      d3dkmt_wait_for_present(ws, &present_wait);
   ret = 0;

out:
   simple_mtx_lock(&ws->lock);
   if (ret != 0) {
      /* This deferred batch was already accepted by d3dkmt_submit(); failing
       * to flush it leaves its output syncobjs unsignalled forever, so mark
       * the device lost to wake all waiters fail-closed. */
      __atomic_store_n(&ws->device_lost, true, __ATOMIC_RELEASE);
      ctx->submit_failed = true;
   }
   ctx->defer_cmdbuf_size = 0;
   ctx->defer_hw_cmds = 0;
   ctx->defer_vdm_cmds = 0;
   ctx->defer_cdm_cmds = 0;
   ctx->defer_flags = 0;
   ctx->defer_sig_count = 0;
   ctx->defer_wait_count = 0;
   memset(&ctx->defer_primary_writes, 0, sizeof(ctx->defer_primary_writes));
   memset(&ctx->defer_primary_reads, 0, sizeof(ctx->defer_primary_reads));
   ctx->defer_cpu_read_count = 0;
   ctx->defer_flushing = false;
   assert(ws->deferred_ctxs > 0);
   __atomic_fetch_sub(&ws->deferred_ctxs, 1u, __ATOMIC_RELEASE);
   assert(ctx->submit_refs == 1 && ws->active_submits > 0);
   ctx->submit_refs = 0;
   ws->active_submits--;
   simple_mtx_unlock(&ws->lock);
   agx_d3dkmt_notify_sync_avail(ws);
   return ret;
}

int
agx_d3dkmt_flush_queue(struct agx_device *dev, uint32_t queue_id)
{
   if (dev == NULL)
      return 0;
   struct agx_d3dkmt_winsys *ws = agx_d3dkmt_ws(dev);
   if (ws == NULL)
      return 0;
   if (queue_id != 0) {
      if (unlikely(agx_perfstats_on)) {
         bool non_empty = false;
         simple_mtx_lock(&ws->lock);
         struct agx_d3dkmt_ctx *c = ctx_get(ws, queue_id);
         non_empty = c && c->defer_hw_cmds > 0;
         simple_mtx_unlock(&ws->lock);
         if (non_empty)
            p_atomic_inc(&agx_perfstats.defer_qflush[agx_perf_site()]);
      }
      return d3dkmt_flush_ctx(dev, queue_id);
   }

   uint32_t ids[64];
   uint32_t count = 0;
   simple_mtx_lock(&ws->lock);
   for (uint32_t i = 0; i < ws->ctx_capacity && count < ARRAY_SIZE(ids); ++i) {
      if (ws->ctxs[i].hContext != 0 &&
          (ws->ctxs[i].defer_hw_cmds > 0 || ws->ctxs[i].defer_flushing))
         ids[count++] = i + 1;
   }
   simple_mtx_unlock(&ws->lock);

   if (unlikely(agx_perfstats_on) && count > 0)
      p_atomic_add(&agx_perfstats.defer_qflush[agx_perf_site()], count);

   int ret = 0;
   for (uint32_t i = 0; i < count; ++i) {
      if (d3dkmt_flush_ctx(dev, ids[i]) != 0)
         ret = -1;
   }
   return ret;
}

int
agx_d3dkmt_flush_hcontext(struct agx_d3dkmt_winsys *ws, agx_kmt_handle hContext)
{
   if (ws == NULL || ws->dev == NULL)
      return 0;
   if (hContext == 0)
      return agx_d3dkmt_flush_queue(ws->dev, 0);

   uint32_t queue_id = 0;
   simple_mtx_lock(&ws->lock);
   for (uint32_t i = 0; i < ws->ctx_capacity; ++i) {
      if (ws->ctxs[i].hContext == hContext) {
         if (ws->ctxs[i].defer_hw_cmds > 0 || ws->ctxs[i].defer_flushing)
            queue_id = i + 1;
         break;
      }
   }
   simple_mtx_unlock(&ws->lock);

   return queue_id != 0 ? d3dkmt_flush_ctx(ws->dev, queue_id) : 0;
}

/*
 * DRM_IOCTL_ASAHI_SUBMIT carries in-syncs, the command stream and out-syncs in
 * ONE ioctl. Under the contract that becomes:
 *
 *   1. D3DKMTWaitForSynchronizationObjectFromGpu on the context, for the
 *      in-syncs. NOT the submit private data's in_sync_count, which
 *      CONTRACT.md SS7.3 requires to be 0 in contract version 1 -- AppleAgxGpu
 *      rejects a non-zero one (submit.c:629-630) and the WDDM front end
 *      inherits that gap. The contract notes this is the idiomatic shape
 *      regardless, and stays the recommendation after the gap closes.
 *   2. D3DKMTSubmitCommand, with Commands pointing at an AGXW_DMA_HEADER
 *      followed by the verbatim AGX command stream. No allocation list, no
 *      patch locations: final GPU VAs are already in the stream, exactly as on
 *      Linux (CONTRACT.md SS7.2 item 3).
 *   3. D3DKMTSignalSynchronizationObjectFromGpu, on the same context, for
 *      every out-sync and the staging-retire fence. This queues an ordered
 *      dxgkrnl software signal packet behind the submitted DMA. D3DKMT sync
 *      handles are dxgkrnl handles and MUST NOT appear in KMD private data.
 *
 * A D3DKMT context is a strictly serial queue, so (1)-(3) are equivalent
 * to the atomic ioctl PROVIDED nothing fails in between -- a failure after the
 * wait would leave a dangling dependency on the context. Everything under
 * UMD control (context lookup, staging allocation, sync resolution, blob
 * sizing) is therefore done BEFORE the first D3DKMT call. A thunk failure
 * after sync values are reserved poisons the context fail-closed.
 */
static int
d3dkmt_submit(struct agx_device *dev, struct drm_asahi_submit *submit,
              struct agx_submit_virt *virt)
{
   struct agx_d3dkmt_winsys *ws = agx_d3dkmt_ws(dev);
   if (!agx_bridge_vma_winsys_healthy(ws)) {
      /* agx_d3dkmt_mark_device_lost acquires ws->lock internally (non-recursive
       * futex mutex on Windows); do not pre-lock here. */
      agx_d3dkmt_mark_device_lost(ws, NULL);
      errno = EIO;
      return -1;
   }
   const struct drm_asahi_sync *syncs =
      (const struct drm_asahi_sync *)(uintptr_t)submit->syncs;
   agx_kmt_handle stack_waits[8];
   uint64_t stack_wait_values[8];
   agx_kmt_handle stack_signals[8];
   uint64_t stack_signal_values[8];
   agx_kmt_handle *waits = stack_waits;
   uint64_t *wait_values = stack_wait_values;
   agx_kmt_handle *signals = stack_signals;
   uint64_t *signal_values = stack_signal_values;
   struct agxw_submit_private_v3 *priv = NULL;
   uint32_t priv_size = 0;
   int ret = -1;

   const struct agx_primary_write_set *primary = virt ? virt->primary_writes : NULL;
   struct agx_primary_write_set resolved_primary = {0};
   if (dev->primary_write_contract) {
      if (!primary || !primary->observed || primary->incomplete ||
          (!primary->conservative_primaries &&
           primary->count > AGX_PRIMARY_WRITE_RANGES)) {
         if (agx_d3dkmt_v6_first(ws, AGX_D3DKMT_V6_WRITE_SET))
            d3dkmt_log_flushed("agxw-v6: refused kind=write-set where=winsys set=%s observed=%d "
                               "incomplete=%d causes=0x%x ranges=%u\n",
                               primary ? "yes" : "none", primary ? (int)primary->observed : 0,
                               primary ? (int)primary->incomplete : 0,
                               primary ? (unsigned)primary->causes : 0u,
                               primary ? (unsigned)primary->count : 0u);
         errno = ENOTSUP;
         return -1;
      }
      if (primary->conservative_primaries) {
         resolved_primary.observed = true;
         simple_mtx_lock(&dev->bo_map_lock);
         const bool have_cache = d3dkmt_ensure_bo_cache_locked(dev, ws);
         if (ws->primary_bo_count != 0) {
            if (have_cache) {
               for (uint32_t i = 0; i < ws->cached_primary_count; i++) {
                  if (agxw_va_layout_range_is_user(
                         &ws->policy.layout, ws->cached_primaries[i].gpu_va,
                         ws->cached_primaries[i].length))
                     agx_primary_write_add(&resolved_primary,
                                           ws->cached_primaries[i].gpu_va,
                                           ws->cached_primaries[i].length);
               }
            } else {
               for (uint32_t handle = 0; handle < dev->max_handle; handle++) {
                  struct agx_bo *bo = agx_lookup_bo(dev, handle);
                  if (bo->refcnt <= 0 || bo->va == NULL || bo->size == 0 ||
                      (bo->flags & AGX_BO_PRIMARY) == 0)
                     continue;
                  if (agxw_va_layout_range_is_user(&ws->policy.layout,
                                                   bo->va->addr, bo->size))
                     agx_primary_write_add(&resolved_primary, bo->va->addr,
                                           bo->size);
               }
            }
         }
         /* Also include fitting shared/external-map writable BOs (e.g. WSI
          * swapchain images and shared surfaces) FIRST so a large private
          * HOST_VISIBLE heap (e.g. a 256 MiB ring buffer) can never starve
          * shared surfaces out of the v6 256 MiB primary_write_ranges cap;
          * then pack private CPU-mapped BOs newest-first into remaining budget. */
         if (!resolved_primary.incomplete) {
            if (have_cache) {
               for (int pass = 0; pass < 2; pass++) {
                  const struct agxw_submit_read_range *vec =
                     pass == 0 ? ws->cached_writable_shared
                               : ws->cached_writable_cpu;
                  const uint32_t vcount =
                     pass == 0 ? ws->cached_writable_shared_count
                               : ws->cached_writable_cpu_count;
                  for (uint32_t k = vcount; k-- > 0;) {
                     uint64_t addr = vec[k].gpu_va;
                     uint64_t size = vec[k].length;
                     if (!agxw_va_layout_range_is_user(&ws->policy.layout, addr,
                                                       size))
                        continue;
                     struct agx_primary_write_set trial = resolved_primary;
                     agx_primary_write_add(&trial, addr, size);
                     if (!trial.incomplete &&
                         trial.count <= AGX_PRIMARY_WRITE_RANGES &&
                         d3dkmt_v6_pw_pages(trial.ranges, trial.count) <=
                            AGXW_MAX_PRIMARY_WRITE_PAGES)
                        resolved_primary = trial;
                  }
               }
            } else {
               for (int pass = 0; pass < 2; pass++) {
                  for (uint32_t handle = dev->max_handle; handle-- > 0;) {
                     struct agx_bo *bo = agx_lookup_bo(dev, handle);
                     if (!d3dkmt_bo_is_conservative_writable(ws, bo))
                        continue;
                     const bool is_shared_wr =
                        (bo->flags & (AGX_BO_SHARED | AGX_BO_SHAREABLE |
                                      AGX_BO_EXTERNAL_CPU_MAP)) != 0;
                     if ((pass == 0) != is_shared_wr)
                        continue;
                     if (!agxw_va_layout_range_is_user(&ws->policy.layout,
                                                       bo->va->addr, bo->size))
                        continue;
                     struct agx_primary_write_set trial = resolved_primary;
                     agx_primary_write_add(&trial, bo->va->addr, bo->size);
                     if (!trial.incomplete &&
                         trial.count <= AGX_PRIMARY_WRITE_RANGES &&
                         d3dkmt_v6_pw_pages(trial.ranges, trial.count) <=
                            AGXW_MAX_PRIMARY_WRITE_PAGES)
                        resolved_primary = trial;
                  }
               }
            }
         }
         simple_mtx_unlock(&dev->bo_map_lock);
         if (resolved_primary.incomplete ||
             resolved_primary.count > AGX_PRIMARY_WRITE_RANGES) {
            if (agx_d3dkmt_v6_first(ws, AGX_D3DKMT_V6_WRITE_SET))
               d3dkmt_log_flushed("agxw-v6: refused kind=write-set where=conservative "
                                  "causes=0x%x ranges=%u\n",
                                  (unsigned)resolved_primary.causes,
                                  (unsigned)resolved_primary.count);
            errno = ENOTSUP;
            return -1;
         }
         primary = &resolved_primary;
      } else {
         /* Under the v6 contract, each vector is capped at
          * AGXW_MAX_PRIMARY_WRITE_PAGES (256 MiB). Large device-local writes
          * (e.g. a 512 MiB RT positions pool copy/fill) are never primaries,
          * so narrow oversized or out-of-layout write sets to actual
          * overlapping AGX_BO_PRIMARY BOs plus fitting CPU-visible BOs. */
         bool needs_narrow =
            d3dkmt_v6_pw_pages(primary->ranges, primary->count) >
            AGXW_MAX_PRIMARY_WRITE_PAGES;
         if (!needs_narrow) {
            for (uint32_t i = 0; i < primary->count; ++i) {
               if (!agxw_va_layout_range_is_user(&ws->policy.layout,
                                                 primary->ranges[i].address,
                                                 primary->ranges[i].size) ||
                   agx_d3dkmt_range_in_usc(&ws->policy,
                                           primary->ranges[i].address,
                                           primary->ranges[i].size)) {
                  needs_narrow = true;
                  break;
               }
            }
         }
         if (needs_narrow) {
            resolved_primary.observed = true;
            simple_mtx_lock(&dev->bo_map_lock);
            const bool have_cache = d3dkmt_ensure_bo_cache_locked(dev, ws);
            if (ws->primary_bo_count != 0) {
               if (have_cache) {
                  for (uint32_t k = 0; k < ws->cached_primary_count; k++) {
                     uint64_t bstart = ws->cached_primaries[k].gpu_va;
                     uint64_t bend = bstart + ws->cached_primaries[k].length;
                     for (uint32_t i = 0; i < primary->count; ++i) {
                        uint64_t rstart = primary->ranges[i].address;
                        uint64_t rend = rstart + primary->ranges[i].size;
                        if (bstart < rend && rstart < bend) {
                           uint64_t ostart = MAX2(bstart, rstart);
                           uint64_t oend = MIN2(bend, rend);
                           if (agxw_va_layout_range_is_user(&ws->policy.layout,
                                                            ostart, oend - ostart))
                              agx_primary_write_add(&resolved_primary, ostart,
                                                    oend - ostart);
                        }
                     }
                  }
               } else {
                  for (uint32_t handle = 0; handle < dev->max_handle; handle++) {
                     struct agx_bo *bo = agx_lookup_bo(dev, handle);
                     if (bo->refcnt <= 0 || bo->va == NULL || bo->size == 0 ||
                         (bo->flags & AGX_BO_PRIMARY) == 0)
                        continue;
                     uint64_t bstart = bo->va->addr;
                     uint64_t bend = bstart + bo->size;
                     for (uint32_t i = 0; i < primary->count; ++i) {
                        uint64_t rstart = primary->ranges[i].address;
                        uint64_t rend = rstart + primary->ranges[i].size;
                        if (bstart < rend && rstart < bend) {
                           uint64_t ostart = MAX2(bstart, rstart);
                           uint64_t oend = MIN2(bend, rend);
                           if (agxw_va_layout_range_is_user(&ws->policy.layout,
                                                            ostart, oend - ostart))
                              agx_primary_write_add(&resolved_primary, ostart,
                                                    oend - ostart);
                        }
                     }
                  }
               }
            }
            if (!resolved_primary.incomplete) {
               if (have_cache) {
                  for (int pass = 0; pass < 2; pass++) {
                     const struct agxw_submit_read_range *vec =
                        pass == 0 ? ws->cached_writable_shared
                                  : ws->cached_writable_cpu;
                     const uint32_t vcount =
                        pass == 0 ? ws->cached_writable_shared_count
                                  : ws->cached_writable_cpu_count;
                     for (uint32_t k = 0; k < vcount; k++) {
                        uint64_t bstart = vec[k].gpu_va;
                        uint64_t bend = bstart + vec[k].length;
                        for (uint32_t i = 0; i < primary->count; ++i) {
                           uint64_t rstart = primary->ranges[i].address;
                           uint64_t rend = rstart + primary->ranges[i].size;
                           if (bstart < rend && rstart < bend) {
                              uint64_t ostart = MAX2(bstart, rstart);
                              uint64_t oend = MIN2(bend, rend);
                              if (!agxw_va_layout_range_is_user(&ws->policy.layout,
                                                                ostart, oend - ostart))
                                 continue;
                              struct agx_primary_write_set trial = resolved_primary;
                              agx_primary_write_add(&trial, ostart, oend - ostart);
                              if (!trial.incomplete &&
                                  d3dkmt_v6_pw_pages(trial.ranges, trial.count) <=
                                     AGXW_MAX_PRIMARY_WRITE_PAGES)
                                 resolved_primary = trial;
                           }
                        }
                     }
                  }
               } else {
                  for (int pass = 0; pass < 2; pass++) {
                     for (uint32_t handle = 0; handle < dev->max_handle; handle++) {
                        struct agx_bo *bo = agx_lookup_bo(dev, handle);
                        if (!d3dkmt_bo_is_conservative_writable(ws, bo))
                           continue;
                        const bool is_shared_wr =
                           (bo->flags & (AGX_BO_SHARED | AGX_BO_SHAREABLE |
                                         AGX_BO_EXTERNAL_CPU_MAP)) != 0;
                        if ((pass == 0) != is_shared_wr)
                           continue;
                        uint64_t bstart = bo->va->addr;
                        uint64_t bend = bstart + bo->size;
                        for (uint32_t i = 0; i < primary->count; ++i) {
                           uint64_t rstart = primary->ranges[i].address;
                           uint64_t rend = rstart + primary->ranges[i].size;
                           if (bstart < rend && rstart < bend) {
                              uint64_t ostart = MAX2(bstart, rstart);
                              uint64_t oend = MIN2(bend, rend);
                              if (!agxw_va_layout_range_is_user(&ws->policy.layout,
                                                                ostart, oend - ostart))
                                 continue;
                              struct agx_primary_write_set trial = resolved_primary;
                              agx_primary_write_add(&trial, ostart, oend - ostart);
                              if (!trial.incomplete &&
                                  d3dkmt_v6_pw_pages(trial.ranges, trial.count) <=
                                     AGXW_MAX_PRIMARY_WRITE_PAGES)
                                 resolved_primary = trial;
                           }
                        }
                     }
                  }
               }
            }
            simple_mtx_unlock(&dev->bo_map_lock);
            if (resolved_primary.incomplete ||
                d3dkmt_v6_pw_pages(resolved_primary.ranges,
                                   resolved_primary.count) >
                   AGXW_MAX_PRIMARY_WRITE_PAGES) {
               if (agx_d3dkmt_v6_first(ws, AGX_D3DKMT_V6_WRITE_SET))
                  d3dkmt_log_flushed("agxw-v6: refused kind=write-set where=narrow "
                                     "ranges=%u pages=%llu\n",
                                     (unsigned)resolved_primary.count,
                                     (unsigned long long)d3dkmt_v6_pw_pages(
                                        resolved_primary.ranges,
                                        resolved_primary.count));
               errno = ENOTSUP;
               return -1;
            }
            primary = &resolved_primary;
         }
      }
   }

   const uint32_t n_in = submit->in_sync_count;
   const uint32_t n_out = submit->out_sync_count;

   /* +1 for the winsys's own staging-retire fence. */
   if ((uint64_t)n_in + n_out + 1 > AGXW_MAX_SYNCS_PER_SUBMIT ||
       submit->cmdbuf_size > AGXW_MAX_CMDBUF_BYTES) {
      errno = EINVAL;
      return -1;
   }

   if (submit->flags & ~AGX_SUBMIT_WRITE_SET_COMPLETE) {
      errno = EINVAL;
      return -1;
   }

   /* Wave C: coalesce sequential deferred submits on the same FIFO context
    * into one multi-command KMD submission (up to max_commands_per_submission). */
   const uint32_t max_cmds =
      MIN2(dev->params.max_commands_per_submission, AGX_D3DKMT_DEFER_MAX_CMDS);
   const uint32_t hw_cmds =
      (virt && virt->defer_submit && max_cmds >= 2 &&
       !virt->cpu_reads_overflow &&
       (virt->cpu_read_count == 0u ||
        d3dkmt_cpu_reads_can_merge(NULL, 0u, virt->cpu_read_ranges,
                                   virt->cpu_read_count)) &&
       submit->cmdbuf_size > 0 &&
       submit->cmdbuf_size <= AGX_D3DKMT_DEFER_MAX_BYTES &&
       n_out <= AGX_D3DKMT_DEFER_MAX_OUT_SYNCS)
         ? d3dkmt_count_hw_cmds((const uint8_t *)(uintptr_t)submit->cmdbuf,
                                submit->cmdbuf_size)
         : 0u;
   if (hw_cmds > 0 && hw_cmds <= max_cmds) {
      const struct agx_primary_write_set *preads = virt ? virt->primary_reads : NULL;
      const struct agx_cpu_read_range *creads = virt ? virt->cpu_read_ranges : NULL;
      const uint32_t cread_count = virt ? virt->cpu_read_count : 0u;
      for (unsigned attempt = 0; attempt < 4; ++attempt) {
         simple_mtx_lock(&ws->lock);
         struct agx_d3dkmt_ctx *dctx = ctx_get(ws, submit->queue_id);
         if (dctx == NULL) {
            simple_mtx_unlock(&ws->lock);
            errno = EINVAL;
            return -1;
         }
         if (dctx->defer_flushing) {
            simple_mtx_unlock(&ws->lock);
            if (d3dkmt_flush_ctx(dev, submit->queue_id) != 0)
               return -1;
            continue;
         }
         if (ws->device_lost || dctx->submit_failed || dctx->submit_refs != 0) {
            simple_mtx_unlock(&ws->lock);
            errno = (ws->device_lost || dctx->submit_failed) ? EIO : EBUSY;
            return -1;
         }

         uint32_t dn_wait = 0;
         agx_kmt_handle dwaits[AGX_D3DKMT_DEFER_MAX_WAITS];
         uint64_t dwait_vals[AGX_D3DKMT_DEFER_MAX_WAITS];
         bool too_many_waits = false;
         bool elided_self_wait = false;
         agx_kmt_handle foreign_to_flush = 0;
         for (uint32_t i = 0; i < n_in; ++i) {
            struct agx_d3dkmt_sync *s =
               agx_d3dkmt_sync_table_get(&ws->syncs, syncs[i].handle);
            if (s == NULL) {
               simple_mtx_unlock(&ws->lock);
               errno = EINVAL;
               return -1;
            }
            if (s->last_signal_ctx != 0 && s->last_signal_ctx != dctx->hContext &&
                agx_d3dkmt_hcontext_has_deferred_locked(ws, s->last_signal_ctx)) {
               foreign_to_flush = s->last_signal_ctx;
               break;
            }
            uint64_t wval = syncs[i].sync_type == DRM_ASAHI_SYNC_TIMELINE_SYNCOBJ
                               ? (s->timeline_offset + syncs[i].timeline_value)
                               : agx_d3dkmt_binary_wait_value(s);
            if (s->cpu_va != NULL && *s->cpu_va >= wval)
               continue;
            const bool foreign_done =
               s->foreign_signal_val == 0 ||
               (s->cpu_va != NULL && *s->cpu_va >= s->foreign_signal_val);
            if (!s->shared && s->last_signal_ctx == dctx->hContext &&
                wval <= s->last_signal_val && foreign_done) {
               elided_self_wait = true;
               continue;
            }
            if (dn_wait >= AGX_D3DKMT_DEFER_MAX_WAITS) {
               too_many_waits = true;
               break;
            }
            dwaits[dn_wait] = s->kmt;
            dwait_vals[dn_wait] = wval;
            dn_wait++;
         }
         if (foreign_to_flush != 0) {
            simple_mtx_unlock(&ws->lock);
            if (agx_d3dkmt_flush_hcontext(ws, foreign_to_flush) != 0)
               return -1;
            continue;
         }
         if (too_many_waits) {
            simple_mtx_unlock(&ws->lock);
            break; /* flush deferred below and execute direct path */
         }

         /* Validate out_sync handles and count non-duplicate slots needed. */
         uint32_t extra_sigs = 0;
         for (uint32_t i = 0; i < n_out; ++i) {
            struct agx_d3dkmt_sync *e =
               agx_d3dkmt_sync_table_get(&ws->syncs, syncs[n_in + i].handle);
            if (e == NULL) {
               simple_mtx_unlock(&ws->lock);
               errno = EINVAL;
               return -1;
            }
            if (e->last_signal_ctx != 0 && e->last_signal_ctx != dctx->hContext &&
                agx_d3dkmt_hcontext_has_deferred_locked(ws, e->last_signal_ctx)) {
               foreign_to_flush = e->last_signal_ctx;
               break;
            }
            bool found = false;
            for (uint32_t j = 0; j < dctx->defer_sig_count; ++j) {
               if (dctx->defer_sigs[j].kmt == e->kmt) {
                  found = true;
                  break;
               }
            }
            if (!found)
               extra_sigs++;
         }
         if (foreign_to_flush != 0) {
            simple_mtx_unlock(&ws->lock);
            if (agx_d3dkmt_flush_hcontext(ws, foreign_to_flush) != 0)
               return -1;
            continue;
         }

         struct agx_primary_write_set merged_writes;
         struct agx_primary_write_set merged_reads;
         bool need_flush_first = false;
         if (dctx->defer_hw_cmds > 0) {
            merged_writes = dctx->defer_primary_writes;
            if (dev->primary_write_contract && primary != NULL)
               agx_primary_write_merge(&merged_writes, primary);
            merged_reads = dctx->defer_primary_reads;
            if (preads && preads->observed && merged_reads.observed) {
               if (!preads->conservative_primaries && !preads->incomplete &&
                   !merged_reads.conservative_primaries &&
                   !merged_reads.incomplete) {
                  agx_primary_write_merge(&merged_reads, preads);
                  if (merged_reads.incomplete) {
                     merged_reads.conservative_primaries = true;
                     merged_reads.incomplete = false;
                  }
               } else {
                  merged_reads.conservative_primaries = true;
                  merged_reads.incomplete = false;
               }
            } else {
               memset(&merged_reads, 0, sizeof(merged_reads));
            }
            const bool bad_wait = dn_wait > 0;
            const bool bad_cmds =
               dctx->defer_hw_cmds + hw_cmds > max_cmds ||
               dctx->defer_cmdbuf_size + submit->cmdbuf_size > AGX_D3DKMT_DEFER_MAX_BYTES;
            const bool bad_flags = dctx->defer_flags != submit->flags;
            const bool bad_pw =
               dev->primary_write_contract &&
               (merged_writes.incomplete ||
                d3dkmt_v6_pw_pages(merged_writes.ranges, merged_writes.count) >
                   AGXW_MAX_PRIMARY_WRITE_PAGES);
            const bool bad_creads =
               dev->primary_write_contract &&
               !d3dkmt_cpu_reads_can_merge(dctx->defer_cpu_reads,
                                           dctx->defer_cpu_read_count,
                                           creads, cread_count);
            const bool bad_sigs =
               dctx->defer_sig_count + extra_sigs > AGX_D3DKMT_DEFER_MAX_OUT_SYNCS;
            if (bad_wait || bad_cmds || bad_flags || bad_pw || bad_creads || bad_sigs) {
               if (unlikely(agx_perfstats_on)) {
                  if (bad_wait)
                     p_atomic_inc(&agx_perfstats.defer_need_wait);
                  else if (bad_cmds)
                     p_atomic_inc(&agx_perfstats.defer_need_cmds);
                  else if (bad_flags)
                     p_atomic_inc(&agx_perfstats.defer_need_flags);
                  else if (bad_pw)
                     p_atomic_inc(&agx_perfstats.defer_need_pw);
                  else if (bad_creads)
                     p_atomic_inc(&agx_perfstats.defer_need_creads);
                  else
                     p_atomic_inc(&agx_perfstats.defer_need_sigs);
               }
               need_flush_first = true;
            }
         } else {
            if (dev->primary_write_contract && primary != NULL)
               merged_writes = *primary;
            else
               memset(&merged_writes, 0, sizeof(merged_writes));
            if (preads && preads->observed)
               merged_reads = *preads;
            else
               memset(&merged_reads, 0, sizeof(merged_reads));
         }

         if (need_flush_first) {
            simple_mtx_unlock(&ws->lock);
            if (d3dkmt_flush_ctx(dev, submit->queue_id) != 0)
               return -1;
            continue;
         }

         if (dctx->defer_cmdbuf == NULL) {
            dctx->defer_cmdbuf = malloc(AGX_D3DKMT_DEFER_MAX_BYTES);
            if (dctx->defer_cmdbuf == NULL) {
               simple_mtx_unlock(&ws->lock);
               break;
            }
         }
         if (dctx->defer_hw_cmds == 0) {
            dctx->defer_flags = submit->flags;
            dctx->defer_include_ambient_reads = false;
            dctx->defer_vdm_cmds = 0;
            dctx->defer_cdm_cmds = 0;
            dctx->defer_wait_count = dn_wait;
            if (dn_wait > 0) {
               memcpy(dctx->defer_waits, dwaits, dn_wait * sizeof(dwaits[0]));
               memcpy(dctx->defer_wait_values, dwait_vals, dn_wait * sizeof(dwait_vals[0]));
            }
            dctx->defer_cpu_read_count = 0;
         }
         dctx->defer_primary_writes = merged_writes;
         dctx->defer_primary_reads = merged_reads;
         if (virt && virt->include_ambient_reads)
            dctx->defer_include_ambient_reads = true;
         if (dev->primary_write_contract && cread_count > 0) {
            d3dkmt_cpu_reads_merge_inplace(
               dctx->defer_cpu_reads, &dctx->defer_cpu_read_count,
               AGXW_MAX_READ_RANGES_PER_SUBMIT, creads, cread_count);
         }
         const uint32_t append_off = dctx->defer_cmdbuf_size;
         memcpy(dctx->defer_cmdbuf + append_off,
                (const void *)(uintptr_t)submit->cmdbuf, submit->cmdbuf_size);
         /* Rebase ioctl-relative VDM/CDM barrier indices for appended commands
          * and enforce full VDM/CDM ordering when an in-flight self-wait was
          * elided (including when base_vdm/base_cdm == 0, referencing prior
          * already-flushed submissions on this context). */
         {
            uint16_t add_vdm = 0, add_cdm = 0;
            d3dkmt_patch_cmdbuf_barriers(
               dctx->defer_cmdbuf + append_off, dctx->defer_cmdbuf + append_off,
               submit->cmdbuf_size, dctx->defer_vdm_cmds, dctx->defer_cdm_cmds,
               elided_self_wait, &add_vdm, &add_cdm);
            dctx->defer_vdm_cmds += add_vdm;
            dctx->defer_cdm_cmds += add_cdm;
         }
         dctx->defer_cmdbuf_size += submit->cmdbuf_size;
         if (dctx->defer_hw_cmds == 0)
            __atomic_fetch_add(&ws->deferred_ctxs, 1u, __ATOMIC_RELEASE);
         dctx->defer_hw_cmds += hw_cmds;

         bool has_waiter = false;
         for (uint32_t i = 0; i < n_out; ++i) {
            const struct drm_asahi_sync *src = &syncs[n_in + i];
            struct agx_d3dkmt_sync *e =
               agx_d3dkmt_sync_table_get(&ws->syncs, src->handle);
            uint64_t v;
            if (src->sync_type == DRM_ASAHI_SYNC_TIMELINE_SYNCOBJ) {
               v = e->timeline_offset + src->timeline_value;
            } else {
               e->base = agx_d3dkmt_binary_reset_base(e);
               v = agx_d3dkmt_binary_signal_value(e, NULL);
            }
            if (v > e->last_request)
               e->last_request = v;
            if (e->last_signal_ctx != 0 && e->last_signal_ctx != dctx->hContext &&
                e->last_signal_val > e->foreign_signal_val)
               e->foreign_signal_val = e->last_signal_val;
            e->last_signal_ctx = dctx->hContext;
            e->last_signal_val = v;
            if (e->waiter_count > 0)
               has_waiter = true;

            bool updated = false;
            for (uint32_t j = 0; j < dctx->defer_sig_count; ++j) {
               if (dctx->defer_sigs[j].kmt == e->kmt) {
                  if (v > dctx->defer_sigs[j].val) {
                     dctx->defer_sigs[j].val = v;
                     dctx->defer_sigs[j].handle = src->handle;
                  }
                  updated = true;
                  break;
               }
            }
            if (!updated && dctx->defer_sig_count < AGX_D3DKMT_DEFER_MAX_OUT_SYNCS) {
               dctx->defer_sigs[dctx->defer_sig_count++] =
                  (struct agx_d3dkmt_deferred_sig){
                     .handle = src->handle,
                     .kmt = e->kmt,
                     .val = v,
                  };
            }
         }

         const bool gpu_idle =
            dctx->fence_cpu != NULL && *dctx->fence_cpu >= dctx->fence_next;
         const uint32_t kick_cmds =
            MIN2(max_cmds, gpu_idle ? AGX_D3DKMT_DEFER_IDLE_KICK_CMDS
                                    : AGX_D3DKMT_DEFER_KICK_CMDS);
         /* Keep primary-writing render passes buffered up to kick_cmds (while
          * staying within one zero-alloc AIL_PAGESIZE staging_ring slot) so
          * multi-pass compositors coalesce into fewer multi-command submits
          * without VidSch 2-packet starvation bubbles. Flush immediately
          * whenever any thread is already waiting on one of our out_syncs. */
         const bool flush_now =
            has_waiter || (dctx->defer_hw_cmds >= kick_cmds) ||
            (dctx->defer_cmdbuf_size >= (AGX_D3DKMT_STAGING_SLOT_SIZE - 1024u));
         if (unlikely(agx_perfstats_on) && flush_now) {
            if (has_waiter)
               p_atomic_inc(&agx_perfstats.defer_waiter);
            else
               p_atomic_inc(&agx_perfstats.defer_kick);
         }
         simple_mtx_unlock(&ws->lock);

         if (flush_now)
            return d3dkmt_flush_ctx(dev, submit->queue_id);
         return 0;
      }
   }

   AGX_PERF_INC(defer_direct);

   /* Direct submit path: flush any prior deferred commands on this context first
    * to preserve strict FIFO ordering, and flush any foreign deferred contexts
    * that signaled our input or output syncobjs before issuing WDDM waits. */
   if (d3dkmt_flush_ctx(dev, submit->queue_id) != 0)
      return -1;
   if (__atomic_load_n(&ws->deferred_ctxs, __ATOMIC_ACQUIRE) != 0 &&
       (n_in + n_out) > 0) {
      for (unsigned attempt = 0; attempt < 8; ++attempt) {
         agx_kmt_handle foreign_to_flush = 0;
         simple_mtx_lock(&ws->lock);
         struct agx_d3dkmt_ctx *c0 = ctx_get(ws, submit->queue_id);
         agx_kmt_handle self_ctx = c0 ? c0->hContext : 0;
         for (uint32_t i = 0; i < n_in + n_out; ++i) {
            struct agx_d3dkmt_sync *s =
               agx_d3dkmt_sync_table_get(&ws->syncs, syncs[i].handle);
            if (s != NULL && s->last_signal_ctx != 0 &&
                s->last_signal_ctx != self_ctx &&
                agx_d3dkmt_hcontext_has_deferred_locked(ws, s->last_signal_ctx)) {
               foreign_to_flush = s->last_signal_ctx;
               break;
            }
         }
         simple_mtx_unlock(&ws->lock);
         if (foreign_to_flush == 0)
            break;
         if (agx_d3dkmt_flush_hcontext(ws, foreign_to_flush) != 0)
            return -1;
      }
   }

   simple_mtx_lock(&ws->lock);
   struct agx_d3dkmt_ctx *ctx = ctx_get(ws, submit->queue_id);
   if (ctx == NULL) {
      simple_mtx_unlock(&ws->lock);
      errno = EINVAL;
      return -1;
   }
   if (ws->device_lost || ctx->submit_failed || ctx->submit_refs != 0) {
      simple_mtx_unlock(&ws->lock);
      errno = (ws->device_lost || ctx->submit_failed) ? EIO : EBUSY;
      return -1;
   }
   ctx->submit_refs = 1;
   ws->active_submits++;
   const unsigned staging_slot = ctx->staging_slot;
   d3dkmt_explicit_dirty_commit_locked(ws, NULL, 0, 0);
   simple_mtx_unlock(&ws->lock);

   if (n_out + 1 > ARRAY_SIZE(stack_signals)) {
      signals = malloc((size_t)(n_out + 1) * sizeof(*signals));
      signal_values = malloc((size_t)(n_out + 1) * sizeof(*signal_values));
      if (signals == NULL || signal_values == NULL) {
         errno = ENOMEM;
         goto out;
      }
   }
   if (n_in > ARRAY_SIZE(stack_waits)) {
      waits = malloc((size_t)n_in * sizeof(*waits));
      wait_values = malloc((size_t)n_in * sizeof(*wait_values));
      if (waits == NULL || wait_values == NULL) {
         errno = ENOMEM;
         goto out;
      }
   }

   /* The DMA buffer: header + verbatim AGX command stream, in a BO this
    * winsys owns and has already mapped to GPU VA. */
   size_t staging_offset = 0;
   struct agx_bo *staging =
      staging_for(dev, ctx,
                  (uint32_t)sizeof(struct agxw_dma_header) +
                     submit->cmdbuf_size,
                  &staging_offset);
   if (staging == NULL) {
      errno = ENOMEM;
      goto out;
   }

   uint8_t *map_base = agx_bo_map(staging);
   if (map_base == NULL) {
      errno = ENOMEM;
      goto out;
   }
   uint8_t *map = map_base + staging_offset;

   struct agxw_dma_header dma = {
      .magic = AGXW_DMA_MAGIC,
      .header_size = sizeof(dma),
      .cmdbuf_size = submit->cmdbuf_size,
   };
   memcpy(map, &dma, sizeof(dma));
   memcpy(map + sizeof(dma), (const void *)(uintptr_t)submit->cmdbuf,
          submit->cmdbuf_size);

   const size_t priv_capacity = sizeof(*priv) +
      (AGXW_MAX_READ_RANGES_PER_SUBMIT +
       (dev->primary_write_contract ? AGXW_MAX_PRIMARY_WRITE_RANGES : 0)) *
         sizeof(struct agxw_submit_read_range);
   if (ctx->priv_scratch_cap < priv_capacity) {
      void *buf = malloc(priv_capacity);
      if (buf == NULL) {
         errno = ENOMEM;
         goto out;
      }
      free(ctx->priv_scratch);
      ctx->priv_scratch = buf;
      ctx->priv_scratch_cap = priv_capacity;
   }
   priv = (struct agxw_submit_private_v3 *)ctx->priv_scratch;
   memset(priv, 0, sizeof(*priv));
   struct agxw_submit_read_range *read_ranges =
      (struct agxw_submit_read_range *)(priv + 1);
   uint32_t named_bos = 0;
   struct d3dkmt_wb_sync_entry wb_syncs[64];
   uint32_t wb_sync_count = 0;
   uint32_t submit_sync_flags = 0u;
   uint64_t dirty_snapshot_gen = 0;
   if (d3dkmt_build_read_set(
          dev, ctx, staging, virt ? virt->primary_reads : NULL,
          virt ? virt->include_ambient_reads : false,
          virt ? virt->cpu_read_ranges : NULL,
          virt ? virt->cpu_read_count : 0u,
          virt ? virt->cpu_reads_overflow : false,
          read_ranges, &priv->read_range_count, &named_bos,
          wb_syncs, &wb_sync_count, 64u, &submit_sync_flags,
          &dirty_snapshot_gen) != 0) {
      if (agx_d3dkmt_v6_first(ws, AGX_D3DKMT_V6_READ_SET))
         d3dkmt_log_flushed("agxw-v6: refused kind=read-set errno=%d (more than %u ranges, "
                            "or a range outside the user window)\n",
                            errno, AGXW_MAX_READ_RANGES_PER_SUBMIT);
      goto out;
   }
   /* The record built here is the v3 shape (base + read ranges). Name that
    * version explicitly: the contract's current AGXW_SUBMIT_PRIVATE_VERSION
    * has moved on to v5 (split clean set), and tagging a v3 struct with it
    * makes the shared validator refuse every submit. */
   priv->base.version = AGXW_SUBMIT_PRIVATE_VERSION_V3;
   priv->base.struct_size = sizeof(*priv);
   priv->base.in_sync_count = 0;
   priv->base.out_sync_count = 0;
   priv->base.flags = AGXW_SUBMIT_READ_SET_COMPLETE |
      ((submit->flags & AGX_SUBMIT_WRITE_SET_COMPLETE)
          ? AGXW_SUBMIT_WRITE_SET_COMPLETE : 0);
   priv_size = (uint32_t)sizeof(*priv) +
      priv->read_range_count * sizeof(*read_ranges);
   if (dev->primary_write_contract) {
      static_assert(sizeof(struct agxw_submit_private_v3) ==
                    sizeof(struct agxw_submit_private_v6), "v6 vector offset");
      static_assert(AGX_PRIMARY_WRITE_RANGES == AGXW_MAX_PRIMARY_WRITE_RANGES,
                    "primary write capacity");
      struct agxw_submit_private_v6 *v6 = (void *)priv;
      /* drivers/AppleAgxWddm/core/agxw_agreement.h, section 2. */
      v6->base.version = AGXW_AGREE_SUBMIT_VERSION;
      v6->base.flags = AGXW_AGREE_V6_FLAGS | AGXW_SUBMIT_HOST_WRITES_RELEASED |
         submit_sync_flags;
      v6->primary_write_range_count = primary->count;
      struct agxw_submit_read_range *writes = read_ranges + v6->read_range_count;
      for (unsigned i = 0; i < primary->count; i++)
         writes[i] = (struct agxw_submit_read_range){
            primary->ranges[i].address, primary->ranges[i].size};
      priv_size += primary->count * sizeof(*writes);
   }
   if (agxw_submit_private_validate_layout(&priv->base, priv_size,
                                           &ws->policy.layout) != 0) {
      if (agx_d3dkmt_v6_first(ws, AGX_D3DKMT_V6_VALIDATOR)) {
         const uint32_t w = dev->primary_write_contract ? primary->count : 0;
         const struct agxw_submit_read_range *wvec = read_ranges + priv->read_range_count;
         d3dkmt_log_flushed("agxw-v6: refused kind=validator reads=%u read_pages=%llu "
                            "writes=%u write_pages=%llu bytes=%u w0=0x%llx+0x%llx\n",
                            priv->read_range_count,
                            (unsigned long long)d3dkmt_v6_pages(read_ranges, priv->read_range_count),
                            w,
                            (unsigned long long)d3dkmt_v6_pages(wvec, w),
                            priv_size,
                            (unsigned long long)(w ? wvec[0].gpu_va : 0ull),
                            (unsigned long long)(w ? wvec[0].length : 0ull));
      }
      errno = EINVAL;
      goto out;
   }
   if (agx_bo_sync_for_device(
          staging, staging_offset,
          (size_t)sizeof(struct agxw_dma_header) + submit->cmdbuf_size))
      goto out;

   /* Complete pending residency/VA paging before claiming output syncobj
    * epochs or advancing ctx->fence_next, so a residency failure cannot
    * strand ctx->fence_next ahead of any queued SignalSynchronizationObject. */
   if (d3dkmt_sync_residency_for_submit(ws, ctx->hContext) != 0)
      goto out;

   /* Resolve every syncobj handle before the first D3DKMT call. */
   uint32_t n_wait = 0;
   uint32_t n_sig = 0;
   uint64_t retire;
   bool elided_self_wait = false;

   simple_mtx_lock(&ws->lock);
   for (uint32_t i = 0; i < n_in; ++i) {
      struct agx_d3dkmt_sync *s =
         agx_d3dkmt_sync_table_get(&ws->syncs, syncs[i].handle);
      if (s == NULL) {
         simple_mtx_unlock(&ws->lock);
         errno = EINVAL;
         goto out;
      }
      uint64_t wval = syncs[i].sync_type == DRM_ASAHI_SYNC_TIMELINE_SYNCOBJ
                         ? (s->timeline_offset + syncs[i].timeline_value)
                         : agx_d3dkmt_binary_wait_value(s);
      /* Elide redundant GPU waits: already signaled on CPU, or queued on this
       * exact WDDM context (avoids VidSch wait-queue stalls; when eliding an
       * in-flight same-context wait, upgrade BARRIER_NONE commands to 0 below
       * so concurrent VDM/CDM firmware subqueues still honor submission order). */
      if (s->cpu_va != NULL && *s->cpu_va >= wval)
         continue;
      const bool foreign_done =
         s->foreign_signal_val == 0 ||
         (s->cpu_va != NULL && *s->cpu_va >= s->foreign_signal_val);
      if (!s->shared && s->last_signal_ctx == ctx->hContext &&
          wval <= s->last_signal_val && foreign_done) {
         elided_self_wait = true;
         continue;
      }
      waits[n_wait] = s->kmt;
      wait_values[n_wait] = wval;
      n_wait++;
   }

   for (uint32_t i = 0; i < n_out; ++i) {
      const struct drm_asahi_sync *src = &syncs[n_in + i];
      struct agx_d3dkmt_sync *e =
         agx_d3dkmt_sync_table_get(&ws->syncs, src->handle);
      if (e == NULL) {
         simple_mtx_unlock(&ws->lock);
         errno = EINVAL;
         goto out;
      }

      uint64_t v;
      if (src->sync_type == DRM_ASAHI_SYNC_TIMELINE_SYNCOBJ) {
         v = e->timeline_offset + src->timeline_value;
      } else {
         /* DRM binary out_sync replaces any prior fence without requiring an
          * explicit reset (drm_syncobj_replace_fence). Advance the epoch past
          * any signaled or in-flight value so reused batch syncobjs block
          * until this submission retires. */
         e->base = agx_d3dkmt_binary_reset_base(e);
         v = agx_d3dkmt_binary_signal_value(e, NULL);
      }

      signals[n_sig] = e->kmt;
      signal_values[n_sig] = v;
      if (v > e->last_request)
         e->last_request = v;
      if (e->last_signal_ctx != 0 && e->last_signal_ctx != ctx->hContext &&
          e->last_signal_val > e->foreign_signal_val)
         e->foreign_signal_val = e->last_signal_val;
      e->last_signal_ctx = ctx->hContext;
      e->last_signal_val = v;
      n_sig++;
   }

   retire = ++ctx->fence_next;
   signals[n_sig] = ctx->fence;
   signal_values[n_sig] = retire;
   n_sig++;
   simple_mtx_unlock(&ws->lock);

   if (elided_self_wait && submit->cmdbuf_size > 0) {
      d3dkmt_patch_cmdbuf_barriers((const uint8_t *)(uintptr_t)submit->cmdbuf,
                                   map + sizeof(dma), submit->cmdbuf_size,
                                   0, 0, true, NULL, NULL);
      if (agx_bo_sync_for_device(staging, staging_offset + sizeof(dma),
                                 submit->cmdbuf_size)) {
         agx_d3dkmt_mark_device_lost(ws, ctx);
         goto out;
      }
   }

   if (n_wait > 0) {
      struct agx_kmt_waitsyncfromgpu wait = {
         .hContext = ctx->hContext,
         .ObjectCount = n_wait,
         .ObjectHandleArray = waits,
         .MonitoredFenceValueArray = wait_values,
      };
      agx_kmt_status st = ws->fns.WaitForSynchronizationObjectFromGpu(&wait);
      if (!AGX_KMT_SUCCESS(st)) {
         if (agx_d3dkmt_v6_first(ws, AGX_D3DKMT_V6_GPU_WAIT))
            d3dkmt_log_flushed("agxw-v6: refused kind=gpu-wait status=0x%08x objects=%u\n",
                               (unsigned)st, n_wait);
         ret = agx_d3dkmt_fail(st);
         agx_d3dkmt_mark_device_lost(ws, ctx);
         goto out;
      }
   }

   struct agx_kmt_submitcommand cmd = {
      .Commands = staging->va->addr + staging_offset,
      .CommandLength =
         (uint32_t)sizeof(struct agxw_dma_header) + submit->cmdbuf_size,
      .pPrivateDriverData = priv,
      .PrivateDriverDataSize = priv_size,
      .BroadcastContextCount = 1,
      .BroadcastContext = {ctx->hContext},
   };

   agx_kmt_status st = ws->fns.SubmitCommand(&cmd);
   AGX_PERF_INC(submits);
   if (ws->v6_log) {
      const uint32_t n = __atomic_add_fetch(&ws->v6_submits, 1u, __ATOMIC_RELAXED);
      const struct agxw_submit_private_v6 *v6p = (const void *)priv;
      const struct agxw_submit_read_range *w = read_ranges + v6p->read_range_count;
      if (d3dkmt_v6_sample(ws, n)) {
         d3dkmt_log_flushed("agxw-v6: submit n=%u version=%u reads=%u read_pages=%llu "
                            "shared_bos=%u writes=%u write_pages=%llu status=0x%08x\n",
                            n, v6p->base.version, v6p->read_range_count,
                            (unsigned long long)d3dkmt_v6_pages(read_ranges, v6p->read_range_count),
                            named_bos, v6p->primary_write_range_count,
                            (unsigned long long)d3dkmt_v6_pages(w, v6p->primary_write_range_count),
                            (unsigned)st);
         for (uint32_t i = 0; i < v6p->read_range_count; i++)
            d3dkmt_log_flushed("agxw-v6:   read[%u] va=0x%llx len=0x%llx\n", i,
                               (unsigned long long)read_ranges[i].gpu_va,
                               (unsigned long long)read_ranges[i].length);
         for (uint32_t i = 0; i < v6p->primary_write_range_count; i++)
            d3dkmt_log_flushed("agxw-v6:   write[%u] va=0x%llx len=0x%llx\n", i,
                               (unsigned long long)w[i].gpu_va,
                               (unsigned long long)w[i].length);
      }
      if (!AGX_KMT_SUCCESS(st) && agx_d3dkmt_v6_first(ws, AGX_D3DKMT_V6_SUBMIT))
         d3dkmt_log_flushed("agxw-v6: refused kind=submit n=%u status=0x%08x reads=%u writes=%u\n",
                            n, (unsigned)st, v6p->read_range_count,
                            v6p->primary_write_range_count);
   }
   if (!AGX_KMT_SUCCESS(st)) {
      const struct agxw_submit_private_v6 *v6p = (const void *)priv;
      d3dkmt_log_flushed("agxw-v6: direct SubmitCommand failed status=0x%08x ctx=0x%x "
                         "cmdLen=%u privLen=%u reads=%u writes=%u\n",
                         (unsigned)st, (unsigned)ctx->hContext, cmd.CommandLength,
                         cmd.PrivateDriverDataSize, v6p->read_range_count,
                         dev->primary_write_contract ? v6p->primary_write_range_count : 0u);
      ret = agx_d3dkmt_fail(st);
      agx_d3dkmt_mark_device_lost(ws, ctx);
      goto out;
   }
   d3dkmt_wb_sync_commit(dev, wb_syncs, wb_sync_count);

   struct agx_kmt_signalsyncfromgpu signal = {
      .hContext = ctx->hContext,
      .ObjectCount = n_sig,
      .ObjectHandleArray = signals,
      .MonitoredFenceValueArray = signal_values,
   };
   st = ws->fns.SignalSynchronizationObjectFromGpu(&signal);
   if (!AGX_KMT_SUCCESS(st)) {
      if (agx_d3dkmt_v6_first(ws, AGX_D3DKMT_V6_SIGNAL))
         d3dkmt_log_flushed("agxw-v6: refused kind=signal status=0x%08x objects=%u\n",
                            (unsigned)st, n_sig);
      /* The DMA is already in flight but its completion signals were not
       * queued. Poison the context so staging can never be reused unsafely. */
      ret = agx_d3dkmt_fail(st);
      agx_d3dkmt_mark_completion_unknown(ws, ctx);
      goto out;
   }

   simple_mtx_lock(&ws->lock);
   for (uint32_t i = 0; i < n_out; ++i) {
      struct agx_d3dkmt_sync *e =
         agx_d3dkmt_sync_table_get(&ws->syncs, syncs[n_in + i].handle);
      if (e != NULL && signal_values[i] > e->submitted)
         e->submitted = signal_values[i];
   }
   ctx->staging_retire[staging_slot] = retire;
   ctx->staging_slot = (staging_slot + 1) % AGX_D3DKMT_STAGING_RING;
   d3dkmt_explicit_dirty_commit_locked(ws, ctx, dirty_snapshot_gen, retire);
   const struct d3dkmt_present_wait present_wait =
      d3dkmt_take_present_wait_locked(ctx);
   simple_mtx_unlock(&ws->lock);
   if (unlikely(present_wait.due != 0))
      d3dkmt_wait_for_present(ws, &present_wait);
   if (n_out > 0)
      agx_d3dkmt_notify_sync_avail(ws);
   ret = 0;

out:
   simple_mtx_lock(&ws->lock);
   assert(ctx->submit_refs == 1 && ws->active_submits > 0);
   ctx->submit_refs = 0;
   ws->active_submits--;
   simple_mtx_unlock(&ws->lock);
   agx_d3dkmt_notify_sync_avail(ws);
   if (waits != stack_waits)
      free(waits);
   if (wait_values != stack_wait_values)
      free(wait_values);
   if (signals != stack_signals)
      free(signals);
   if (signal_values != stack_signal_values)
      free(signal_values);
   return ret;
}

/* -------------------------------------------------------------------------
 * simple_ioctl: VM_CREATE, QUEUE_CREATE, QUEUE_DESTROY, GET_TIME.
 * ------------------------------------------------------------------------- */
static int
d3dkmt_reserve(struct agx_d3dkmt_winsys *ws, uint64_t base, uint64_t size)
{
   struct agx_kmt_reservegpuva reserve = {
      .hPagingQueue = ws->paging_queue,
      .BaseAddress = base,
      .MinimumAddress = base,
      .MaximumAddress = base + size,
      .Size = size,
      .ReservationType = AGX_KMT_GPUVA_RESERVE_NO_ACCESS,
   };

   agx_kmt_status st = ws->fns.ReserveGpuVirtualAddress(&reserve);
   if (!AGX_KMT_SUCCESS(st)) {
      d3dkmt_log_flushed("D3DKMTReserveGpuVirtualAddress(0x%llx, 0x%llx) failed\n",
              (unsigned long long)base, (unsigned long long)size);
      return agx_d3dkmt_fail(st);
   }

   /*
    * CONTRACT.md SS4.3 item 2 decides that a non-zero BaseAddress is
    * MANDATORY, not advisory -- but flags it as the one place it wants a
    * hardware datum, because whether VidMm passes BaseAddress through rather
    * than overriding it is unproven. This check is the seam: if VidMm
    * relocates, exactly one call site fails loudly here instead of every GPU
    * address in the driver being silently wrong. Honeykrisp's VA layout is
    * not relocatable -- shader_base, the zero page at 2^32 and the printf
    * buffer at 2^36 are baked into precompiled shaders
    * (agx_device.c:580-600, LIBAGX_PRINTF_BUFFER_ADDRESS) -- so a driver that
    * cannot pin its own addresses cannot run at all, and saying so on the
    * first reservation is the cheapest possible discovery.
    */
   if (reserve.VirtualAddress != base) {
      d3dkmt_log_flushed(
              "D3DKMTReserveGpuVirtualAddress ignored the base hint "
              "(wanted 0x%llx, got 0x%llx); Honeykrisp's VA layout is fixed\n",
              (unsigned long long)base,
              (unsigned long long)reserve.VirtualAddress);
      /* Do not leave the misplaced reservation behind: the caller's rollback
       * only knows the ranges it asked for. */
      struct agx_kmt_freegpuva misplaced = {
         .hAdapter = ws->adapter,
         .BaseAddress = reserve.VirtualAddress,
         .Size = size,
      };
      if (reserve.VirtualAddress != 0)
         ws->fns.FreeGpuVirtualAddress(&misplaced);
      errno = ENOTSUP;
      return -1;
   }

   return agx_d3dkmt_wait_paging(ws, reserve.PagingFenceValue);
}

static bool
d3dkmt_luid_equal(struct agx_kmt_luid a, struct agx_kmt_luid b)
{
   return a.LowPart == b.LowPart && a.HighPart == b.HighPart;
}

static bool
d3dkmt_ranges_equal(const struct agx_d3dkmt_va_lease *lease,
                    const struct agx_d3dkmt_va_range *ranges, uint32_t count)
{
   if (lease->range_count != count)
      return false;

   for (uint32_t i = 0; i < count; ++i) {
      if (lease->ranges[i].base != ranges[i].base ||
          lease->ranges[i].size != ranges[i].size)
         return false;
   }

   return true;
}

static int
d3dkmt_free_va_range(struct agx_d3dkmt_winsys *ws,
                     const struct agx_d3dkmt_va_range *range)
{
   struct agx_kmt_freegpuva free_va = {
      .hAdapter = ws->adapter,
      .BaseAddress = range->base,
      .Size = range->size,
   };
   agx_kmt_status st = ws->fns.FreeGpuVirtualAddress(&free_va);

   if (!AGX_KMT_SUCCESS(st)) {
      d3dkmt_log_flushed(
              "D3DKMTFreeGpuVirtualAddress(0x%llx, 0x%llx) failed "
              "status=0x%08x\n",
              (unsigned long long)range->base,
              (unsigned long long)range->size, (unsigned)st);
      return agx_d3dkmt_fail(st);
   }

   return 0;
}

static int
d3dkmt_acquire_va_lease(struct agx_d3dkmt_winsys *ws,
                        const struct agx_d3dkmt_va_range *ranges,
                        uint32_t count)
{
   struct agx_d3dkmt_va_lease *lease = NULL;
   uint32_t acquired_mask = 0;
   int saved_errno = 0;
   bool used_mutex = false;

   if (count == 0 || count > ARRAY_SIZE(ws->va)) {
      errno = EINVAL;
      return -1;
   }

   struct agx_d3dkmt_proc_shared *tbl = d3dkmt_proc_lock(&used_mutex);
   int free_idx = -1;
   for (uint32_t i = 0; i < AGX_D3DKMT_PROC_VA_MAX; ++i) {
      if (tbl->leases[i].in_use) {
         if (d3dkmt_luid_equal(tbl->leases[i].luid, ws->luid)) {
            lease = &tbl->leases[i];
            break;
         }
      } else if (free_idx < 0) {
         free_idx = (int)i;
      }
   }

   if (lease != NULL) {
      if (!d3dkmt_ranges_equal(lease, ranges, count) ||
          lease->references != 0) {
         if (!d3dkmt_ranges_equal(lease, ranges, count)) {
            d3dkmt_proc_unlock(used_mutex);
            errno = EINVAL;
            return -1;
         }

         lease->references++;
         memcpy(ws->va, ranges, count * sizeof(ranges[0]));
         ws->va_count = count;
         d3dkmt_proc_unlock(used_mutex);
         return 0;
      }
   } else {
      if (free_idx < 0) {
         d3dkmt_proc_unlock(used_mutex);
         errno = ENOMEM;
         return -1;
      }
      lease = &tbl->leases[free_idx];
      memset(lease, 0, sizeof(*lease));
      lease->in_use = 1u;
      lease->luid = ws->luid;
      lease->range_count = count;
      memcpy(lease->ranges, ranges, count * sizeof(ranges[0]));
   }

   /* references==0 means a prior final release either completed or retained
    * only the ranges whose free failed. Rebuild the missing subset exactly. */
   for (uint32_t i = 0; i < count; ++i) {
      const uint32_t bit = 1u << i;
      if ((lease->reserved_mask & bit) != 0)
         continue;
      if (d3dkmt_reserve(ws, ranges[i].base, ranges[i].size)) {
         saved_errno = errno;
         goto rollback;
      }
      lease->reserved_mask |= bit;
      acquired_mask |= bit;
   }

   lease->references = 1;
   memcpy(ws->va, ranges, count * sizeof(ranges[0]));
   ws->va_count = count;
   d3dkmt_proc_unlock(used_mutex);
   return 0;

rollback:
   for (uint32_t i = 0; i < count; ++i) {
      const uint32_t bit = 1u << i;
      if ((acquired_mask & bit) != 0 &&
          d3dkmt_free_va_range(ws, &ranges[i]) == 0)
         lease->reserved_mask &= ~bit;
   }
   if (lease->reserved_mask == 0)
      memset(lease, 0, sizeof(*lease));
   d3dkmt_proc_unlock(used_mutex);
   errno = saved_errno;
   return -1;
}

static void
d3dkmt_release_va_lease(struct agx_d3dkmt_winsys *ws)
{
   struct agx_d3dkmt_va_lease *lease = NULL;
   bool used_mutex = false;

   if (ws->va_count == 0)
      return;

   struct agx_d3dkmt_proc_shared *tbl = d3dkmt_proc_lock(&used_mutex);
   for (uint32_t i = 0; i < AGX_D3DKMT_PROC_VA_MAX; ++i) {
      if (tbl->leases[i].in_use &&
          d3dkmt_luid_equal(tbl->leases[i].luid, ws->luid)) {
         lease = &tbl->leases[i];
         break;
      }
   }
   if (lease == NULL || !d3dkmt_ranges_equal(lease, ws->va, ws->va_count) ||
       lease->references == 0) {
      d3dkmt_log_flushed("D3DKMT GPUVA lease invariant failure\n");
      d3dkmt_proc_unlock(used_mutex);
      ws->va_count = 0;
      return;
   }

   lease->references--;
   if (lease->references != 0) {
      d3dkmt_proc_unlock(used_mutex);
      ws->va_count = 0;
      return;
   }

   for (uint32_t i = 0; i < lease->range_count; ++i) {
      const uint32_t bit = 1u << i;
      if ((lease->reserved_mask & bit) != 0 &&
          d3dkmt_free_va_range(ws, &lease->ranges[i]) == 0)
         lease->reserved_mask &= ~bit;
   }
   if (lease->reserved_mask == 0)
      memset(lease, 0, sizeof(*lease));
   d3dkmt_proc_unlock(used_mutex);
   ws->va_count = 0;
}

uint64_t
agx_d3dkmt_device_vm_key(const struct agx_device *dev)
{
   if (dev == NULL || !dev->is_d3dkmt || dev->hdev == NULL)
      return 0;
   const struct agx_d3dkmt_winsys *ws =
      (const struct agx_d3dkmt_winsys *)dev->hdev;
   return (uint64_t)(uint32_t)ws->luid.LowPart |
          ((uint64_t)(uint32_t)ws->luid.HighPart << 32);
}

static int
d3dkmt_raw_wait_fence(const struct agx_d3dkmt_fns *fns, agx_kmt_handle device,
                      agx_kmt_handle fence,
                      const volatile uint64_t *fence_cpu, uint64_t value)
{
   if (value == 0 || fence == 0)
      return 0;
   if (fence_cpu != NULL && *fence_cpu >= value) {
      MemoryBarrier();
      return 0;
   }

   LARGE_INTEGER qf = {0}, spin_start = {0};
   if (fence_cpu != NULL && QueryPerformanceFrequency(&qf) && qf.QuadPart > 0) {
      QueryPerformanceCounter(&spin_start);
      LONGLONG spin_budget = (qf.QuadPart * 500ll) / 1000000ll;
      for (;;) {
         if (*fence_cpu >= value) {
            MemoryBarrier();
            return 0;
         }
         LARGE_INTEGER now_qpc;
         QueryPerformanceCounter(&now_qpc);
         if (now_qpc.QuadPart - spin_start.QuadPart >= spin_budget)
            break;
         YieldProcessor();
      }
   }

   const agx_kmt_handle handles[1] = {fence};
   const uint64_t values[1] = {value};
   struct agx_kmt_waitsyncfromcpu wait = {
      .hDevice = device,
      .ObjectCount = 1,
      .ObjectHandleArray = handles,
      .FenceValueArray = values,
      .hAsyncEvent = NULL,
   };
   agx_kmt_status st = fns->WaitForSynchronizationObjectFromCpu(&wait);
   if (!AGX_KMT_SUCCESS(st))
      return -1;
   MemoryBarrier();
   if (fence_cpu != NULL && *fence_cpu < value)
      return -1;
   return 0;
}

static void
d3dkmt_proc_boot_holder_policy(const struct agx_d3dkmt_proc_boot_holder *h,
                               struct agx_d3dkmt_policy *out)
{
   *out = (struct agx_d3dkmt_policy){
      .needs_residency = h->needs_residency != 0u,
      .node_ordinal = h->node_ordinal,
      .usc_base = h->usc_base,
      .usc_size = h->usc_size,
      .layout = h->layout,
   };
}

static void
d3dkmt_proc_boot_holder_destroy(const struct agx_d3dkmt_fns *fns,
                                struct agx_d3dkmt_proc_boot_holder *h)
{
   if (h->va_context != 0) {
      struct agx_kmt_destroycontext dc = {.hContext = h->va_context};
      (void)fns->DestroyContext(&dc);
   }
   if (h->va_fence != 0) {
      struct agx_kmt_destroysyncobj ds = {.hSyncObject = h->va_fence};
      (void)fns->DestroySynchronizationObject(&ds);
   }
   if (h->paging_queue != 0) {
      struct agx_kmt_destroypagingqueue dpq = {.hPagingQueue = h->paging_queue};
      (void)fns->DestroyPagingQueue(&dpq);
   }
   if (h->device != 0) {
      struct agx_kmt_destroydevice dd = {.hDevice = h->device};
      (void)fns->DestroyDevice(&dd);
   }
   if (h->adapter != 0) {
      struct agx_kmt_closeadapter ca = {.hAdapter = h->adapter};
      (void)fns->CloseAdapter(&ca);
   }
   memset(h, 0, sizeof(*h));
}

static int
d3dkmt_proc_boot_holder_update_va(const struct agx_d3dkmt_fns *fns,
                                  struct agx_d3dkmt_proc_boot_holder *h,
                                  uint64_t addr, uint64_t range,
                                  agx_kmt_handle alloc, uint32_t bind_flags)
{
   struct agx_d3dkmt_policy policy;
   d3dkmt_proc_boot_holder_policy(h, &policy);
   struct agx_d3dkmt_bind bind = {
      .flags = bind_flags,
      .kmt_handle = alloc,
      .offset = 0,
      .range = range,
      .addr = addr,
   };
   struct agx_kmt_updategpuva_op op;
   uint32_t nops = 0;
   if (agx_d3dkmt_translate_binds(&bind, 1, &policy, &op, 1, &nops) !=
          AGX_D3DKMT_OK ||
       nops != 1 ||
       agx_d3dkmt_validate_translated_binds(&bind, 1, &policy, &op, 1) !=
          AGX_D3DKMT_OK)
      return -1;
   if (h->va_context == 0 || h->va_fence == 0 || h->va_fence_next == UINT64_MAX)
      return -1;

   uint64_t fence_value = h->va_fence_next;
   uint64_t completion_value = fence_value + 1u;
   struct agx_kmt_updategpuva update = {
      .hDevice = h->device,
      .hContext = h->va_context,
      .hFenceObject = h->va_fence,
      .NumOperations = 1,
      .Operations = &op,
      .FenceValue = fence_value,
      .Flags = 1u, /* D3DKMT_UPDATEGPUVIRTUALADDRESS::DoNotWait */
   };
   agx_kmt_status st = fns->UpdateGpuVirtualAddress(&update);
   if (!AGX_KMT_SUCCESS(st))
      return -1;
   h->va_fence_next = completion_value;
   const volatile uint64_t *va_cpu =
      (const volatile uint64_t *)(uintptr_t)h->va_fence_cpu_va;
   return d3dkmt_raw_wait_fence(fns, h->device, h->va_fence, va_cpu,
                                completion_value);
}

static struct agx_d3dkmt_proc_boot_holder *
d3dkmt_proc_boot_holder_get_or_create(
   struct agx_d3dkmt_proc_boot_shared *btbl, const struct agx_d3dkmt_fns *fns,
   const struct agx_d3dkmt_winsys *ws, uint64_t vm_key, uint32_t *out_idx)
{
   int free_idx = -1;
   for (uint32_t i = 0; i < AGX_D3DKMT_PROC_BOOT_HOLDERS; ++i) {
      if (btbl->holders[i].in_use) {
         if (btbl->holders[i].vm_key == vm_key) {
            *out_idx = i;
            return &btbl->holders[i];
         }
      } else if (free_idx < 0) {
         free_idx = (int)i;
      }
   }
   if (free_idx < 0 || ws->policy.usc_size == 0)
      return NULL;

   struct agx_d3dkmt_proc_boot_holder *h = &btbl->holders[free_idx];
   memset(h, 0, sizeof(*h));
   h->luid = ws->luid;
   h->vm_key = vm_key;
   h->m5_guard_required = ws->m5_guard_required ? 1u : 0u;
   h->needs_residency = ws->policy.needs_residency ? 1u : 0u;
   h->node_ordinal = ws->policy.node_ordinal;
   h->usc_base = ws->policy.usc_base;
   h->usc_size = ws->policy.usc_size;
   h->layout = ws->policy.layout;

   struct agx_kmt_openadapterfromluid oa = {.AdapterLuid = ws->luid};
   if (!AGX_KMT_SUCCESS(fns->OpenAdapterFromLuid(&oa)))
      goto fail;
   h->adapter = oa.hAdapter;

   struct agx_kmt_createdevice cd = {.hAdapter = h->adapter};
   if (!AGX_KMT_SUCCESS(fns->CreateDevice(&cd)))
      goto fail;
   h->device = cd.hDevice;

   struct agx_kmt_createpagingqueue pq = {.hDevice = h->device};
   if (!AGX_KMT_SUCCESS(fns->CreatePagingQueue(&pq)))
      goto fail;
   h->paging_queue = pq.hPagingQueue;
   h->paging_fence = pq.hSyncObject;
   h->paging_fence_cpu_va = (uint64_t)(uintptr_t)pq.FenceValueCPUVirtualAddress;

   struct agx_kmt_createsyncobj2 fence = {
      .hDevice = h->device,
      .Info = {
         .Type = AGX_KMT_SYNC_MONITORED_FENCE,
         .MonitoredFence = {
            .InitialFenceValue = 0,
            .EngineAffinity = 1,
         },
      },
   };
   if (!AGX_KMT_SUCCESS(fns->CreateSynchronizationObject2(&fence)))
      goto fail;
   h->va_fence = fence.hSyncObject;
   h->va_fence_cpu_va =
      (uint64_t)(uintptr_t)fence.Info.MonitoredFence.FenceValueCPUVirtualAddress;
   if (h->m5_guard_required) {
      const uint64_t gpu_va =
         fence.Info.MonitoredFence.FenceValueGPUVirtualAddress;
      if (gpu_va >= AGX_M5_DRIVER_BASE &&
          gpu_va - AGX_M5_DRIVER_BASE < AGX_M5_DRIVER_SIZE)
         goto fail;
   }

   struct agxw_context_private priv = {
      .version = AGXW_CONTEXT_PRIVATE_VERSION,
      .struct_size = sizeof(priv),
      .priority = AGXW_PRIORITY_MEDIUM,
      .flags = AGXW_CONTEXT_PRIVATE_FLAG_VA_INTERLOCK,
      .usc_exec_base = h->usc_base,
   };
   if (agxw_context_private_validate_layout(&priv, sizeof(priv), h->usc_base,
                                            h->usc_size, &h->layout) != 0)
      goto fail;

   struct agx_kmt_createcontextvirtual ccv = {
      .hDevice = h->device,
      .NodeOrdinal = h->node_ordinal,
      .EngineAffinity = 1,
      .pPrivateDriverData = &priv,
      .PrivateDriverDataSize = sizeof(priv),
   };
   if (!AGX_KMT_SUCCESS(fns->CreateContextVirtual(&ccv)))
      goto fail;
   h->va_context = ccv.hContext;
   h->va_fence_next = 0;
   h->live_entries = 0;
   h->in_use = 1u;
   *out_idx = (uint32_t)free_idx;
   return h;

fail:
   d3dkmt_proc_boot_holder_destroy(fns, h);
   return NULL;
}

static bool
d3dkmt_proc_boot_holder_promote_entry(
   struct agx_d3dkmt_proc_boot_shared *btbl,
   struct agx_d3dkmt_proc_boot_entry2 *e, const struct agx_device *dev,
   const struct agx_bo *bo, const void *src_map, uint64_t bo_offset)
{
   const struct agx_d3dkmt_winsys *ws =
      (const struct agx_d3dkmt_winsys *)dev->hdev;
   if (ws == NULL || bo == NULL || src_map == NULL)
      return false;

   struct agx_d3dkmt_policy bind_policy;
   if (agx_d3dkmt_bind_policy(dev->shader_base, d3dkmt_expected_usc_size(dev),
                              &ws->policy, &bind_policy) != AGX_D3DKMT_OK)
      return false;

   struct agx_d3dkmt_fns raw_fns;
   if (!agx_d3dkmt_load(&raw_fns))
      return false;

   uint32_t hi = 0;
   struct agx_d3dkmt_proc_boot_holder *h =
      d3dkmt_proc_boot_holder_get_or_create(btbl, &raw_fns, ws, e->vm_key, &hi);
   if (h == NULL)
      return false;

   const uint64_t gran = UINT64_C(0x10000);
   if (e->size == 0 || e->size > UINT64_MAX - (gran - 1u))
      goto fail_holder;
   const uint64_t alloc_size = ALIGN_POT(e->size, gran);
   const enum agx_bo_flags bo_flags =
      bo->flags & ~(AGX_BO_SHAREABLE | AGX_BO_SHARED | AGX_BO_PRIMARY |
                    AGX_BO_EXPLICIT_CPU_SYNC);

   struct agxw_alloc_private priv = {
      .version = AGXW_ALLOC_PRIVATE_VERSION,
      .struct_size = sizeof(priv),
      .size = alloc_size,
      .flags = agx_d3dkmt_agxw_alloc_flags((uint32_t)bo_flags),
      .align_log2 = 16,
   };
   struct agx_kmt_allocationinfo2 info = {
      .pPrivateDriverData = &priv,
      .PrivateDriverDataSize = sizeof(priv),
   };
   struct agx_kmt_createallocation create = {
      .hDevice = h->device,
      .NumAllocations = 1,
      .pAllocationInfo2 = &info,
      .Flags = agx_d3dkmt_create_flags_external(
         (uint32_t)bo_flags, AGX_D3DKMT_EXTERNAL_MEMORY_NONE),
   };
   if (!AGX_KMT_SUCCESS(raw_fns.CreateAllocation2(&create)) ||
       info.hAllocation == 0)
      goto fail_holder;
   const agx_kmt_handle hAlloc = info.hAllocation;

   if (h->needs_residency) {
      const agx_kmt_handle list[1] = {hAlloc};
      struct agx_kmt_makeresident mr = {
         .hPagingQueue = h->paging_queue,
         .NumAllocations = 1,
         .AllocationList = list,
      };
      if (!AGX_KMT_SUCCESS(raw_fns.MakeResident(&mr)))
         goto fail_alloc;
      const volatile uint64_t *pg_cpu =
         (const volatile uint64_t *)(uintptr_t)h->paging_fence_cpu_va;
      if (d3dkmt_raw_wait_fence(&raw_fns, h->device, h->paging_fence, pg_cpu,
                                mr.PagingFenceValue) != 0)
         goto fail_alloc;
   }

   struct agx_kmt_lock2 lock = {
      .hDevice = h->device,
      .hAllocation = hAlloc,
   };
   if (!AGX_KMT_SUCCESS(raw_fns.Lock2(&lock)) || lock.pData == NULL)
      goto fail_alloc;
   memset(lock.pData, 0, (size_t)alloc_size);
   if (bo_offset < bo->size) {
      const size_t copy_bytes =
         (size_t)MIN2(alloc_size, (uint64_t)(bo->size - bo_offset));
      memcpy(lock.pData, (const uint8_t *)src_map + bo_offset, copy_bytes);
   }
   MemoryBarrier();
   struct agx_kmt_unlock2 unlock = {
      .hDevice = h->device,
      .hAllocation = hAlloc,
   };
   (void)raw_fns.Unlock2(&unlock);

   /* Atomically replace the live TTBR0 PTE with our process-scoped resident
    * allocation whose bytes are identical to the first claimant's page. */
   int ret = d3dkmt_proc_boot_holder_update_va(&raw_fns, h, e->addr, alloc_size,
                                               hAlloc, e->bind_flags);
   if (ret != 0) {
      (void)d3dkmt_proc_boot_holder_update_va(&raw_fns, h, e->addr, alloc_size,
                                              0, AGX_D3DKMT_BIND_UNBIND);
      ret = d3dkmt_proc_boot_holder_update_va(&raw_fns, h, e->addr, alloc_size,
                                              hAlloc, e->bind_flags);
   }
   if (ret != 0)
      goto fail_alloc;

   e->holder_alloc = hAlloc;
   e->holder_idx = hi;
   e->alloc_size = alloc_size;
   h->live_entries++;
   return true;

fail_alloc: {
   const agx_kmt_handle list[1] = {hAlloc};
   struct agx_kmt_destroyallocation2 da = {
      .hDevice = h->device,
      .phAllocationList = list,
      .AllocationCount = 1,
   };
   (void)raw_fns.DestroyAllocation2(&da);
}
fail_holder:
   if (h->live_entries == 0)
      d3dkmt_proc_boot_holder_destroy(&raw_fns, h);
   return false;
}

static inline uint64_t
d3dkmt_proc_boot_dll_cookie(void)
{
   return (uint64_t)(uintptr_t)&agx_d3dkmt_proc_init_lock;
}

enum agx_d3dkmt_proc_bootstrap_state
agx_d3dkmt_proc_bootstrap_acquire(struct agx_device *dev, struct agx_bo *bo,
                                  uint64_t vm_key, uint64_t addr,
                                  uint64_t size, uint64_t bo_offset,
                                  uint32_t bind_flags)
{
   if (vm_key == 0 || size == 0 || dev == NULL || !dev->is_d3dkmt ||
       dev->hdev == NULL)
      return AGX_D3DKMT_PROC_BOOT_BIND_CALLER;

   /* Map the caller's initialized BO outside Local\AuroraAgxProcLock_<PID> so
    * bridge Lock2 callbacks never execute under the process-wide mutex. */
   const void *src_map = bo != NULL ? agx_bo_map(bo) : NULL;

   bool used_mutex = false;
   (void)d3dkmt_proc_lock(&used_mutex);
   struct agx_d3dkmt_proc_boot_shared *btbl = agx_d3dkmt_proc_boot_table;
   int free_idx = -1;
   for (uint32_t i = 0; i < AGX_D3DKMT_PROC_BOOT_ENTRIES; ++i) {
      struct agx_d3dkmt_proc_boot_entry2 *e = &btbl->entries[i];
      if (e->in_use) {
         if (e->vm_key == vm_key && e->addr == addr && e->size == size) {
            if (e->holder_alloc == 0) {
               if (!d3dkmt_proc_boot_holder_promote_entry(
                      btbl, e, dev, bo, src_map, bo_offset)) {
                  d3dkmt_log_flushed(
                     "D3DKMT: cross-DLL bootstrap holder promotion failed "
                     "addr=0x%llx size=0x%llx; retaining existing PTE\n",
                     (unsigned long long)addr, (unsigned long long)size);
               }
            }
            e->refs++;
            d3dkmt_proc_unlock(used_mutex);
            return AGX_D3DKMT_PROC_BOOT_HELD;
         }
      } else if (free_idx < 0) {
         free_idx = (int)i;
      }
   }
   if (free_idx >= 0) {
      struct agx_d3dkmt_proc_boot_entry2 *e = &btbl->entries[free_idx];
      memset(e, 0, sizeof(*e));
      e->in_use = 1u;
      e->vm_key = vm_key;
      e->addr = addr;
      e->size = size;
      e->alloc_size = ALIGN_POT(size, UINT64_C(0x10000));
      e->bind_flags = bind_flags;
      e->refs = 1u;
      e->owner_cookie = d3dkmt_proc_boot_dll_cookie();
   }
   d3dkmt_proc_unlock(used_mutex);
   return AGX_D3DKMT_PROC_BOOT_BIND_CALLER;
}

void
agx_d3dkmt_proc_bootstrap_commit(uint64_t vm_key, uint64_t addr, uint64_t size)
{
   if (vm_key == 0 || size == 0)
      return;
   bool used_mutex = false;
   (void)d3dkmt_proc_lock(&used_mutex);
   struct agx_d3dkmt_proc_boot_shared *btbl = agx_d3dkmt_proc_boot_table;
   for (uint32_t i = 0; i < AGX_D3DKMT_PROC_BOOT_ENTRIES; ++i) {
      struct agx_d3dkmt_proc_boot_entry2 *e = &btbl->entries[i];
      if (e->in_use && e->vm_key == vm_key && e->addr == addr &&
          e->size == size) {
         /* If another DLL raced in and promoted this alias to the process
          * holder while our initial single-DLL bind was in flight, ensure
          * the holder's allocation is the final active PTE before we return. */
         if (e->holder_alloc != 0 &&
             e->holder_idx < AGX_D3DKMT_PROC_BOOT_HOLDERS) {
            struct agx_d3dkmt_proc_boot_holder *h =
               &btbl->holders[e->holder_idx];
            struct agx_d3dkmt_fns raw_fns;
            if (h->in_use && agx_d3dkmt_load(&raw_fns)) {
               if (d3dkmt_proc_boot_holder_update_va(
                      &raw_fns, h, e->addr, e->alloc_size, e->holder_alloc,
                      e->bind_flags) != 0) {
                  (void)d3dkmt_proc_boot_holder_update_va(
                     &raw_fns, h, e->addr, e->alloc_size, 0,
                     AGX_D3DKMT_BIND_UNBIND);
                  (void)d3dkmt_proc_boot_holder_update_va(
                     &raw_fns, h, e->addr, e->alloc_size, e->holder_alloc,
                     e->bind_flags);
               }
            }
         }
         break;
      }
   }
   d3dkmt_proc_unlock(used_mutex);
}

bool
agx_d3dkmt_proc_bootstrap_is_holder_owned(uint64_t vm_key, uint64_t addr,
                                          uint64_t size)
{
   if (vm_key == 0 || size == 0)
      return false;
   bool used_mutex = false;
   (void)d3dkmt_proc_lock(&used_mutex);
   struct agx_d3dkmt_proc_boot_shared *btbl = agx_d3dkmt_proc_boot_table;
   bool held = false;
   const uint64_t my_cookie = d3dkmt_proc_boot_dll_cookie();
   for (uint32_t i = 0; i < AGX_D3DKMT_PROC_BOOT_ENTRIES; ++i) {
      const struct agx_d3dkmt_proc_boot_entry2 *e = &btbl->entries[i];
      if (e->in_use && e->vm_key == vm_key && e->addr == addr &&
          e->size == size) {
         held = e->holder_alloc != 0 ||
                (e->refs > 1u && e->owner_cookie != my_cookie);
         break;
      }
   }
   d3dkmt_proc_unlock(used_mutex);
   return held;
}

enum agx_d3dkmt_proc_bootstrap_release_state
agx_d3dkmt_proc_bootstrap_release(uint64_t vm_key, uint64_t addr, uint64_t size)
{
   if (vm_key == 0 || size == 0)
      return AGX_D3DKMT_PROC_BOOT_RELEASE_CALLER_UNBIND;
   bool used_mutex = false;
   (void)d3dkmt_proc_lock(&used_mutex);
   struct agx_d3dkmt_proc_boot_shared *btbl = agx_d3dkmt_proc_boot_table;
   enum agx_d3dkmt_proc_bootstrap_release_state result =
      AGX_D3DKMT_PROC_BOOT_RELEASE_CALLER_UNBIND;
   for (uint32_t i = 0; i < AGX_D3DKMT_PROC_BOOT_ENTRIES; ++i) {
      struct agx_d3dkmt_proc_boot_entry2 *e = &btbl->entries[i];
      if (e->in_use && e->vm_key == vm_key && e->addr == addr &&
          e->size == size) {
         if (e->refs > 1u) {
            e->refs--;
            result = AGX_D3DKMT_PROC_BOOT_RELEASE_STILL_HELD;
         } else if (e->holder_alloc != 0 &&
                    e->holder_idx < AGX_D3DKMT_PROC_BOOT_HOLDERS) {
            struct agx_d3dkmt_proc_boot_holder *h =
               &btbl->holders[e->holder_idx];
            struct agx_d3dkmt_fns raw_fns;
            if (h->in_use && agx_d3dkmt_load(&raw_fns)) {
               (void)d3dkmt_proc_boot_holder_update_va(
                  &raw_fns, h, e->addr, e->alloc_size, 0,
                  AGX_D3DKMT_BIND_UNBIND);
               const agx_kmt_handle list[1] = {e->holder_alloc};
               struct agx_kmt_destroyallocation2 da = {
                  .hDevice = h->device,
                  .phAllocationList = list,
                  .AllocationCount = 1,
               };
               (void)raw_fns.DestroyAllocation2(&da);
               if (h->live_entries > 0)
                  h->live_entries--;
               if (h->live_entries == 0)
                  d3dkmt_proc_boot_holder_destroy(&raw_fns, h);
            }
            memset(e, 0, sizeof(*e));
            result = AGX_D3DKMT_PROC_BOOT_RELEASE_UNBOUND_BY_HOLDER;
         } else {
            memset(e, 0, sizeof(*e));
            result = AGX_D3DKMT_PROC_BOOT_RELEASE_CALLER_UNBIND;
         }
         break;
      }
   }
   d3dkmt_proc_unlock(used_mutex);
   return result;
}

static int
d3dkmt_vm_create(struct agx_device *dev, struct drm_asahi_vm_create *vm)
{
   struct agx_d3dkmt_winsys *ws = agx_d3dkmt_ws(dev);

   /*
    * There is no VM object to create: CONTRACT.md SS5.1 makes the AGX VM the
    * D3DKMT device, which agx_d3dkmt_open_device() already made. What DOES
    * have to happen here, and can only happen here, is reserving the user VA
    * window: D3DKMTMapGpuVirtualAddress can only map inside a reservation,
    * and vm_create is the moment Honeykrisp has decided where its heaps go.
    *
    * vm->kernel_start/kernel_end are INPUTS on DRM -- userspace picks where
    * the kernel's slice sits. Under WDDM the miniport owns its own kernel VA
    * (it lives in TTBR1 and is not part of the WDDM VA space at all,
    * CONTRACT.md SS4.2), so they are advisory here and only the window below
    * kernel_start is claimed.
    */
   struct agx_d3dkmt_va_range ranges[AGX_D3DKMT_MAX_VA_LEASE_RANGES];
   uint32_t n;
   uint32_t guard_count = 0;

   /*
    * G17: reserve the head of the driver window, [0x10_0000_0000,
    * 0x10_0200_0000), NO_ACCESS, as the FIRST range of the lease -- the first
    * address-space action after the D3DKMT device and the paging queue exist,
    * ahead of the three binding windows and of every monitored fence and
    * context. VidMm places a monitored fence's value page at the first free
    * address it finds; on boot 105 that was 0x10_0029_0000, just past the
    * triangle client's reservations. The KMD reserves the rest of the driver
    * window per process ([0x10_0200_0000, 0x18_0000_0000)), so with this the
    * whole window is closed to VidMm. Nothing maps here: it is not a binding
    * window, and Honeykrisp's heaps all lie in the plan's windows.
    *
    * Fail closed, no fallback: a fence that already exists may already sit in
    * the head, the layout must be the one the guard was derived from, and
    * d3dkmt_reserve() refuses both a failed reservation and a moved base.
    */
   if (ws->m5_guard_required !=
       (agx_chip_g17_m5(dev->chip) || agx_chip_is_agx3d(dev->chip))) {
      d3dkmt_log_flushed("D3DKMT: G17 guard decision disagrees with the chip\n");
      errno = EINVAL;
      return -1;
   }
   if (ws->m5_guard_required) {
      const struct agxw_va_layout *l = &ws->policy.layout;

      if (p_atomic_read(&ws->monitored_fences_created) != 0) {
         d3dkmt_log_flushed(
                 "D3DKMT: %u monitored fence(s) exist before the G17 "
                 "driver-window guard; refusing VM_CREATE\n",
                 (unsigned)p_atomic_read(&ws->monitored_fences_created));
         errno = EBUSY;
         return -1;
      }
      if (vm->kernel_start != AGX_D3DKMT_M5_GUARD_BASE ||
          vm->kernel_end < AGX_D3DKMT_M5_GUARD_END ||
          l->user_start > AGX_D3DKMT_M5_GUARD_BASE ||
          l->user_end < AGX_D3DKMT_M5_GUARD_END ||
          l->internal_start <= AGX_D3DKMT_M5_GUARD_BASE ||
          l->internal_start >= AGX_D3DKMT_M5_GUARD_END ||
          l->internal_end < AGX_D3DKMT_M5_GUARD_END) {
         d3dkmt_log_flushed(
                 "D3DKMT: the G17 driver-window guard [0x%llx, 0x%llx) does "
                 "not fit driver range [0x%llx, 0x%llx), user VA [0x%llx, "
                 "0x%llx), KMD range [0x%llx, 0x%llx)\n",
                 (unsigned long long)AGX_D3DKMT_M5_GUARD_BASE,
                 (unsigned long long)AGX_D3DKMT_M5_GUARD_END,
                 (unsigned long long)vm->kernel_start,
                 (unsigned long long)vm->kernel_end,
                 (unsigned long long)l->user_start,
                 (unsigned long long)l->user_end,
                 (unsigned long long)l->internal_start,
                 (unsigned long long)l->internal_end);
         errno = EINVAL;
         return -1;
      }
      ranges[0].base = AGX_D3DKMT_M5_GUARD_BASE;
      ranges[0].size = AGX_D3DKMT_M5_GUARD_END - AGX_D3DKMT_M5_GUARD_BASE;
      guard_count = 1;
   }

   if (agx_chip_native_agx3(dev->chip) ||
       agx_chip_g17_m5(dev->chip) || agx_chip_is_agx3d(dev->chip)) {
      struct agx_d3dkmt_vm_plan plan;
      const bool native_agx3 = agx_chip_native_agx3(dev->chip);
      const bool reserve_t8122_holes = agx_chip_d3dkmt_t8122_layout(dev->chip);
      const uint64_t usc_size = d3dkmt_expected_usc_size(dev);
      const int plan_rc = native_agx3
         ? agx_d3dkmt_plan_native_agx3_vm_ex(&ws->policy.layout,
                                             dev->params.vm_start,
                                             dev->params.vm_end,
                                             dev->shader_base, usc_size,
                                             reserve_t8122_holes, vm->kernel_start,
                                             vm->kernel_end, &plan)
         : agx_d3dkmt_plan_m5_vm(&ws->policy.layout, dev->params.vm_start,
                                 dev->params.vm_end,
                                 dev->params.vm_kernel_min_size,
                                 dev->shader_base, vm->kernel_start,
                                 vm->kernel_end, &plan);
      if (plan_rc != AGX_D3DKMT_OK) {
         d3dkmt_log_flushed(
                 "D3DKMT: the %s address layout (USC 0x%llx, driver range "
                 "[0x%llx, 0x%llx)) does not fit the adapter's VM [0x%llx, "
                 "0x%llx)\n",
                 native_agx3 ? "AGX3" : "M5",
                 (unsigned long long)dev->shader_base,
                 (unsigned long long)vm->kernel_start,
                 (unsigned long long)vm->kernel_end,
                 (unsigned long long)ws->policy.layout.user_start,
                 (unsigned long long)ws->policy.layout.user_end);
         errno = EINVAL;
         return -1;
      }
      for (uint32_t i = 0; i < plan.outside_count; ++i) {
         d3dkmt_log_flushed(
                 "D3DKMT: Honeykrisp binds [0x%llx, 0x%llx) but the adapter's "
                 "user VA is [0x%llx, 0x%llx); those binds will fail\n",
                 (unsigned long long)plan.outside[i].base,
                 (unsigned long long)(plan.outside[i].base +
                                      plan.outside[i].size),
                 (unsigned long long)ws->policy.layout.user_start,
                 (unsigned long long)ws->policy.layout.user_end);
      }
      memcpy(ranges + guard_count, plan.ranges,
             plan.count * sizeof(ranges[0]));
      n = guard_count + plan.count;
      if (agx_chip_has_native_render_context(dev->chip)) {
         /* The low mapping of the render context's slots */
         if (n >= ARRAY_SIZE(ranges)) {
            errno = EINVAL;
            return -1;
         }
         ranges[n].base = AGX_G17P_RENDER_CONTEXT_LOW_START;
         ranges[n].size =
            AGX_G17P_RENDER_CONTEXT_SIZE - AGX_G17P_RENDER_CONTEXT_LOW_START;
         n++;
      }
   } else {
      uint64_t base = dev->params.vm_start;
      uint64_t end = vm->kernel_start;

      if (end <= base) {
         errno = EINVAL;
         return -1;
      }

      /*
       * CONTRACT.md SS4.2: a single 16 KiB kernel/firmware page sits in the
       * MIDDLE of the user window. Reserving across it would ask VidMm for a
       * range that includes an address it has declared internal, so the
       * window is reserved as the one or two sub-ranges that avoid it.
       */
      n = agx_d3dkmt_va_split_carveout(base, end - base, ranges);
      if (n == 0) {
         errno = EINVAL;
         return -1;
      }
   }

   if (d3dkmt_acquire_va_lease(ws, ranges, n)) {
      if (guard_count != 0)
         d3dkmt_log_flushed(
                 "D3DKMT: reserving the G17 driver-window guard and windows "
                 "failed (errno %d); device creation fails\n",
                 errno);
      return -1;
   }
   /* The lease holds exactly `ranges`, guard first, whether this call
    * reserved them or another device in the process already had. */
   ws->m5_guard_reserved = guard_count != 0;
   if (guard_count != 0 && (ws->v6_log || enum_log_enabled()))
      d3dkmt_log_flushed(
              "D3DKMT: G17 driver-window guard [0x%llx, 0x%llx) held\n",
              (unsigned long long)ranges[0].base,
              (unsigned long long)(ranges[0].base + ranges[0].size));

   /*
    * CONTRACT.md SS3.3: AGX_BO_EXEC is a MAPPING protection, not an
    * allocation flag, and a bind op carries no execute bit -- so the winsys
    * derives it from the address. agx_open_device() has already chosen
    * shader_base and the 4 GiB USC heap above it (agx_device.c:596-612)
    * before it calls VM_CREATE, so this is the first and only place the
    * window is knowable.
    */
   ws->policy.usc_base = dev->shader_base;
   ws->policy.usc_size = d3dkmt_expected_usc_size(dev);

   /* UpdateGpuVirtualAddress is defined against a real rendering context and
    * its monitored fence. Establish that interlock after the VA reservations
    * and USC policy exist, but before agx_open_device() performs its first
    * zero-page bind. */
   if (d3dkmt_va_update_init(ws) != 0) {
      /* Drop only this device's reference: another device in the process
       * may hold the same lease, and freeing the ranges directly would pull
       * its reservations (and the guard) out from under it. */
      int saved_errno = errno;
      d3dkmt_release_va_lease(ws);
      ws->m5_guard_reserved = false;
      errno = saved_errno;
      return -1;
   }

   /* One VM per device; the id is never interpreted by the kernel here. */
   vm->vm_id = 1;
   return 0;
}

static int
d3dkmt_queue_create(struct agx_device *dev, struct drm_asahi_queue_create *q)
{
   struct agx_d3dkmt_winsys *ws = agx_d3dkmt_ws(dev);
   int ret = -1;

   simple_mtx_lock(&ws->lock);

   uint32_t slot = 0;
   while (slot < ws->ctx_capacity && ws->ctxs[slot].hContext != 0)
      slot++;

   if (slot == ws->ctx_capacity) {
      /* A realloc would invalidate a ctx pointer held by submit(). */
      if (ws->active_submits != 0) {
         errno = EBUSY;
         goto out;
      }
      uint32_t cap = ws->ctx_capacity ? ws->ctx_capacity * 2 : 64;
      struct agx_d3dkmt_ctx *ctxs =
         realloc(ws->ctxs, (size_t)cap * sizeof(*ctxs));
      if (ctxs == NULL) {
         errno = ENOMEM;
         goto out;
      }
      memset(ctxs + ws->ctx_capacity, 0,
             (size_t)(cap - ws->ctx_capacity) * sizeof(*ctxs));
      ws->ctxs = ctxs;
      ws->ctx_capacity = cap;
   }

   struct agx_d3dkmt_ctx *ctx = &ws->ctxs[slot];
   memset(ctx, 0, sizeof(*ctx));

   /* Per-context completion fence, used for staging-ring recycling and
    * optional cross-device GPU-ordered WSI presentation. Share with NT
    * security sharing on standalone D3DKMT devices (Vulkan) so D3D11 WSI can
    * open it via ID3D11Device5::OpenSharedFence; fall back to private on
    * failure or on runtime-bridged devices. */
   struct agx_kmt_createsyncobj2 fence = {
      .hDevice = ws->device,
      .Info = {.Type = AGX_KMT_SYNC_MONITORED_FENCE},
   };
   bool fence_shared = false;
   if (!agxw_bridge_is_sentinel(ws->device) && ws->fns.ShareObjects != NULL) {
      /* Set NoGPUAccess so D3D11's ID3D11Device5::OpenSharedFence +
       * ID3D11DeviceContext4::Wait (packet-based VidSch WaitFromGpu via
       * pfnAcquireResourceCb) accepts the fence instead of failing with
       * STATUS_INVALID_PARAMETER (E_INVALIDARG / 0x80070057). Neither
       * Vulkan nor D3D11 accesses FenceValueGPUVirtualAddress on this
       * completion fence -- only CPU VA polling and packet-based Signal/Wait
       * are used. */
      fence.Info.Flags =
         AGX_KMT_SYNC_FLAG_SHARED | AGX_KMT_SYNC_FLAG_NT_SECURITY_SHARING |
         AGX_KMT_SYNC_FLAG_NO_GPU_ACCESS;
      if (agx_d3dkmt_create_monitored_fence(ws, &fence, "queue context shared") == 0) {
         fence_shared = true;
      } else {
         memset(&fence, 0, sizeof(fence));
         fence.hDevice = ws->device;
         fence.Info.Type = AGX_KMT_SYNC_MONITORED_FENCE;
         if (agx_d3dkmt_create_monitored_fence(ws, &fence, "queue context") != 0)
            goto out;
      }
   } else if (agx_d3dkmt_create_monitored_fence(ws, &fence, "queue context") != 0) {
      goto out;
   }
   agx_kmt_status st;

   struct agxw_context_private priv = {
      .version = AGXW_CONTEXT_PRIVATE_VERSION,
      .struct_size = sizeof(priv),
      .priority = q->priority,
      .usc_exec_base = q->usc_exec_base,
   };

   /* Pre-validate with the miniport's own validator rather than a private
    * copy of the rules, so a rejection here means the same thing it would
    * mean in the kernel (CONTRACT.md SS5.2). */
   if (agxw_context_private_validate_layout(
          &priv, sizeof(priv), ws->policy.usc_base, ws->policy.usc_size,
          &ws->policy.layout) != 0) {
      struct agx_kmt_destroysyncobj d = {.hSyncObject = fence.hSyncObject};
      ws->fns.DestroySynchronizationObject(&d);
      errno = EINVAL;
      goto out;
   }

   struct agx_kmt_createcontextvirtual create = {
      .hDevice = ws->device,
      .NodeOrdinal = ws->policy.node_ordinal,
      .EngineAffinity = 1,
      .pPrivateDriverData = &priv,
      .PrivateDriverDataSize = sizeof(priv),
   };

   st = ws->fns.CreateContextVirtual(&create);
   if (!AGX_KMT_SUCCESS(st)) {
      struct agx_kmt_destroysyncobj d = {.hSyncObject = fence.hSyncObject};
      ws->fns.DestroySynchronizationObject(&d);
      ret = agx_d3dkmt_fail(st);
      goto out;
   }

   ctx->hContext = create.hContext;
   ctx->fence = fence.hSyncObject;
   ctx->fence_shared = fence_shared;
   ctx->fence_cpu =
      (const volatile uint64_t *)fence.Info.MonitoredFence
         .FenceValueCPUVirtualAddress;
   simple_mtx_lock(&ws->explicit_dirty_lock);
   ctx->explicit_dirty_synced_gen = ws->explicit_dirty_retired_gen;
   ctx->explicit_dirty_pending_head = 0;
   ctx->explicit_dirty_pending_count = 0;
   simple_mtx_unlock(&ws->explicit_dirty_lock);

   /* queue_id is a dense slot index, not the D3DKMT context handle: it is
    * stored in drm_asahi_submit::queue_id and looked up on every submit. */
   q->queue_id = slot + 1;
   ret = 0;

out:
   simple_mtx_unlock(&ws->lock);
   if (ret == 0) {
      /* Pre-allocate and map the 64 x 16 KiB command staging ring BO while the
       * GPU is idle so pipelined submits never trigger mid-frame UpdateGpuVA
       * drains or wraparound fence waits. */
      struct agx_bo *ring = agx_bo_create(
         dev, (size_t)AGX_D3DKMT_STAGING_RING * AGX_D3DKMT_STAGING_SLOT_SIZE,
         0, AGX_BO_NO_AMBIENT_CPU_READ | AGX_BO_NO_CONSERVATIVE_WRITE,
         "D3DKMT cmdbuf ring");
      if (ring != NULL) {
         (void)agx_bo_map(ring);
         simple_mtx_lock(&ws->lock);
         struct agx_d3dkmt_ctx *live = ctx_get(ws, q->queue_id);
         if (live != NULL && live->staging_ring == NULL) {
            live->staging_ring = ring;
            ring = NULL;
         }
         simple_mtx_unlock(&ws->lock);
         if (ring != NULL)
            agx_bo_unreference(dev, ring);
      }
   }
   return ret;
}

bool
agx_d3dkmt_queue_last_fence(struct agx_device *dev, uint32_t queue_id,
                            agx_kmt_handle *out_sync, uint64_t *out_value)
{
   if (dev == NULL || out_sync == NULL || out_value == NULL)
      return false;
   struct agx_d3dkmt_winsys *ws = agx_d3dkmt_ws(dev);
   if (ws == NULL)
      return false;

   *out_sync = 0;
   *out_value = 0;

   (void)agx_d3dkmt_flush_queue(dev, queue_id);

   simple_mtx_lock(&ws->lock);
   struct agx_d3dkmt_ctx *ctx = ctx_get(ws, queue_id);
   bool pending = false;
   if (ctx != NULL && !ws->device_lost && !ctx->submit_failed &&
       ctx->fence != 0 && ctx->fence_next != 0) {
      if (ctx->fence_cpu == NULL || *ctx->fence_cpu < ctx->fence_next) {
         *out_sync = ctx->fence;
         *out_value = ctx->fence_next;
         pending = true;
      }
   }
   simple_mtx_unlock(&ws->lock);
   return pending;
}

bool
agx_d3dkmt_present_fence(struct agx_device *dev, uint32_t queue_id,
                         agx_kmt_handle *out_sync, uint64_t *out_value)
{
   if (dev == NULL || out_sync == NULL || out_value == NULL)
      return false;
   struct agx_d3dkmt_winsys *ws = agx_d3dkmt_ws(dev);
   if (ws == NULL)
      return false;

   *out_sync = 0;
   *out_value = 0;

   bool ok = false;
   simple_mtx_lock(&ws->lock);
   struct agx_d3dkmt_ctx *ctx = ctx_get(ws, queue_id);
   if (ctx != NULL && !ws->device_lost && !ctx->submit_failed) {
      if (ctx->present_fence == 0) {
         struct agx_kmt_createsyncobj2 fence = {
            .hDevice = ws->device,
            .Info = {
               .Type = AGX_KMT_SYNC_MONITORED_FENCE,
               .MonitoredFence = {.InitialFenceValue = 0, .EngineAffinity = 1},
            },
         };
         if (agx_d3dkmt_create_monitored_fence(ws, &fence, "present order") == 0) {
            ctx->present_fence = fence.hSyncObject;
            ctx->present_cpu = (const volatile uint64_t *)fence.Info
                                  .MonitoredFence.FenceValueCPUVirtualAddress;
         }
      }
      if (ctx->present_fence != 0) {
         *out_sync = ctx->present_fence;
         *out_value = ++ctx->present_next;
         ok = true;
      }
   }
   simple_mtx_unlock(&ws->lock);
   return ok;
}

void
agx_d3dkmt_present_signalled(struct agx_device *dev, uint32_t queue_id,
                             uint64_t value)
{
   struct agx_d3dkmt_winsys *ws = dev != NULL ? agx_d3dkmt_ws(dev) : NULL;
   if (ws == NULL)
      return;

   simple_mtx_lock(&ws->lock);
   struct agx_d3dkmt_ctx *ctx = ctx_get(ws, queue_id);
   if (ctx != NULL && value <= ctx->present_next)
      ctx->present_due = MAX2(ctx->present_due, value);
   simple_mtx_unlock(&ws->lock);
}

static int
d3dkmt_queue_destroy(struct agx_device *dev, struct drm_asahi_queue_destroy *q)
{
   struct agx_d3dkmt_winsys *ws = agx_d3dkmt_ws(dev);

   (void)agx_d3dkmt_flush_queue(dev, q->queue_id);

   simple_mtx_lock(&ws->lock);
   struct agx_d3dkmt_ctx *ctx = ctx_get(ws, q->queue_id);
   if (ctx == NULL) {
      simple_mtx_unlock(&ws->lock);
      errno = EINVAL;
      return -1;
   }
   if (ctx->submit_refs != 0 || ctx->completion_unknown) {
      simple_mtx_unlock(&ws->lock);
      errno = EBUSY;
      return -1;
   }

   d3dkmt_explicit_dirty_commit_locked(ws, NULL, 0, 0);
   struct agx_d3dkmt_ctx local = *ctx;
   memset(ctx, 0, sizeof(*ctx));
   simple_mtx_unlock(&ws->lock);

   struct agx_kmt_destroycontext destroy = {.hContext = local.hContext};
   agx_kmt_status destroy_status = ws->fns.DestroyContext(&destroy);
   if (enum_log_enabled())
      d3dkmt_log_flushed(
              "NTAGX_ENUM destroy_context queue=%u context=0x%08x status=0x%08x\n",
              q->queue_id, (unsigned)local.hContext,
              (unsigned)destroy_status);

   if (local.staging_ring != NULL)
      agx_bo_unreference(dev, local.staging_ring);
   for (unsigned i = 0; i < AGX_D3DKMT_STAGING_RING; ++i) {
      if (local.staging[i] != NULL)
         agx_bo_unreference(dev, local.staging[i]);
   }
   free(local.priv_scratch);
   free(local.defer_cmdbuf);

   struct agx_kmt_destroysyncobj d = {.hSyncObject = local.fence};
   ws->fns.DestroySynchronizationObject(&d);
   if (local.present_fence != 0) {
      d.hSyncObject = local.present_fence;
      ws->fns.DestroySynchronizationObject(&d);
   }
   return 0;
}

/*
 * GET_TIME. The second and last escape.
 *
 * D3DKMTQueryClockCalibration exists and is the obvious WDDM-native candidate,
 * but it reports an engine tick whose relationship to AGX's
 * command_timestamp_frequency_hz is unspecified, and Honeykrisp converts this
 * value with exactly that frequency (agx_gpu_timestamp_to_ns, agx_device.h).
 * The contract routes it through the escape so the KMD answers from the same
 * timebase source that serves the ioctl today, which is the property that
 * actually matters (CONTRACT.md SS8).
 */
static int
d3dkmt_get_time(struct agx_device *dev, struct drm_asahi_get_time *t)
{
   struct agx_d3dkmt_winsys *ws = agx_d3dkmt_ws(dev);

   return d3dkmt_escape(ws, AGXW_ESC_GET_TIME, t, AGXW_GET_TIME_SIZE);
}

/*
 * GET_PARAMS group VM_STATUS (KMD side: escape op 3; agx_d3dkmt_core.h "VM
 * status"). The sticky error is per device, so the escape names ws->device
 * as well as the adapter. Reached only when the KMD advertised the feature
 * bit: hk_check_status asks only then, and agx_d3dkmt_query_vm_status
 * refuses otherwise without issuing anything.
 */
static int
d3dkmt_vm_status_escape(void *ctx, void *blob, uint32_t size)
{
   struct agx_d3dkmt_winsys *ws = ctx;
   struct agx_kmt_escape escape = {
      .hAdapter = ws->adapter,
      .hDevice = ws->device,
      .pPrivateDriverData = blob,
      .PrivateDriverDataSize = size,
   };

   agx_kmt_status st = ws->fns.Escape(&escape);
   if (!AGX_KMT_SUCCESS(st)) {
      agx_d3dkmt_fail(st);
      return -errno;
   }
   return 0;
}

static int
d3dkmt_get_params_group(struct agx_device *dev, struct drm_asahi_get_params *gp)
{
   if (gp->param_group == DRM_ASAHI_PARAM_GROUP_QUEUE_LIMITS &&
       (dev->params.features & DRM_ASAHI_FEATURE_INDEPENDENT_QUEUES)) {
      struct drm_asahi_queue_limits limits = {
         .max_queues = 32,
         .max_in_flight_per_queue = 8,
         .flags = 0,
         .pad = 0,
      };
      if (gp->size < sizeof(limits) || gp->pointer == 0) {
         errno = EINVAL;
         return -1;
      }
      memcpy((void *)(uintptr_t)gp->pointer, &limits, sizeof(limits));
      return 0;
   }

   int ret = agx_d3dkmt_query_vm_status(
      dev->params.features, gp->param_group, gp->size,
      (void *)(uintptr_t)gp->pointer, d3dkmt_vm_status_escape,
      agx_d3dkmt_ws(dev));
   if (ret != AGX_D3DKMT_OK) {
      errno = ret == AGX_D3DKMT_ERR_INVAL ? EINVAL : -ret;
      return -1;
   }
   return 0;
}

static int
d3dkmt_simple_ioctl(struct agx_device *dev, unsigned cmd, void *req)
{
   /* agx_create_command_queue_with_render_scs() encodes QUEUE_CREATE with the
    * pre-render-SCS struct size when it has no layout to pass. The WDDM
    * context-private record has no render SCS layout field, so a request
    * that carries one is refused rather than silently dropped. */
   const unsigned queue_create_legacy =
      _IOC(_IOC_READ | _IOC_WRITE, DRM_IOCTL_BASE,
           DRM_COMMAND_BASE + DRM_ASAHI_QUEUE_CREATE,
           offsetof(struct drm_asahi_queue_create, render_scs_layout));
   if (cmd == queue_create_legacy)
      return d3dkmt_queue_create(dev, req);

   switch (cmd) {
   case DRM_IOCTL_ASAHI_VM_CREATE:
      return d3dkmt_vm_create(dev, req);
   case DRM_IOCTL_ASAHI_QUEUE_CREATE: {
      const struct drm_asahi_queue_create *q = req;
      if ((q->render_scs_layout[0] != 0 || q->render_scs_layout[1] != 0) &&
          !(dev->params.features & DRM_ASAHI_FEATURE_RENDER_RAY_QUERY)) {
         errno = EINVAL;
         return -1;
      }
      return d3dkmt_queue_create(dev, req);
   }
   case DRM_IOCTL_ASAHI_QUEUE_DESTROY:
      return d3dkmt_queue_destroy(dev, req);
   case DRM_IOCTL_ASAHI_GET_TIME:
      return d3dkmt_get_time(dev, req);
   case DRM_IOCTL_ASAHI_GET_PARAMS:
      return d3dkmt_get_params_group(dev, req);
   default:
      errno = EINVAL;
      return -1;
   }
}

const agx_device_ops_t agx_device_d3dkmt_ops = {
   .bo_alloc = d3dkmt_bo_alloc,
   .bo_bind = d3dkmt_bo_bind,
   .bo_mmap = d3dkmt_bo_mmap,
   .get_params = d3dkmt_get_params,
   .submit = d3dkmt_submit,
   .bo_bind_object = d3dkmt_bo_bind_object,
   .bo_unbind_object = d3dkmt_bo_unbind_object,
   .simple_ioctl = d3dkmt_simple_ioctl,
   .bo_munmap = d3dkmt_bo_munmap,
   .bo_sync_for_device = d3dkmt_bo_sync_for_device,
   .mark_va_cpu_written = d3dkmt_mark_va_cpu_written,
   .bo_normalize_flags = d3dkmt_bo_normalize_flags,
   .bo_reuse_prepare = d3dkmt_bo_reuse_prepare,
   .bo_free = d3dkmt_bo_free,
};

/* -------------------------------------------------------------------------
 * Adapter enumeration and device open.
 * ------------------------------------------------------------------------- */
/*
 * Is this D3DKMT adapter ours?
 *
 * CONTRACT.md SS2.3 is explicit that VendorId/DeviceId are NOT reliable here:
 * the adapter is ACPI-enumerated (ACPI\NTAS0023), there is no PCI config
 * space, and whether dxgkrnl even calls DxgkDdiGetVendorAndDevice for a
 * non-PCI adapter is unproven. The identity blob is the only supported
 * discriminator, and getting it wrong means claiming another vendor's GPU.
 */
static bool
enum_log_enabled(void)
{
#if AGX_GPU_DIAG >= 2
   const char *value = getenv("NTAGX_ENUM_LOG");
   return value != NULL && value[0] != '\0' && value[0] != '0';
#else
   return false;
#endif
}

/* One line per process for an AppleAgxWddm adapter this driver cannot use,
 * whatever the diagnostic level: it is the answer to "why zero devices". */
static void
d3dkmt_report_unusable(unsigned reason, const char *fmt, ...)
{
   static uint32_t reported[4];
   if (reason >= ARRAY_SIZE(reported) || p_atomic_xchg(&reported[reason], 1u))
      return;

   /* One line in three writes, flushed once it is complete. */
   const int saved_errno = errno;
   va_list args;
   va_start(args, fmt);
   fprintf(stderr, "honeykrisp: AppleAgxWddm adapter not usable: ");
   vfprintf(stderr, fmt, args);
   fputc('\n', stderr);
   va_end(args);
   fflush(stderr);
   errno = saved_errno;
}

static bool
query_identity(const struct agx_d3dkmt_fns *fns, agx_kmt_handle adapter,
               struct agx_d3dkmt_policy *policy,
               struct agxw_adapter_identity *out)
{
   struct agxw_adapter_identity blob;

   memset(&blob, 0, sizeof(blob));

   struct agx_kmt_queryadapterinfo query = {
      .hAdapter = adapter,
      .Type = AGX_KMT_QAITYPE_UMDRIVERPRIVATE,
      .pPrivateDriverData = &blob,
      .PrivateDriverDataSize = sizeof(blob),
   };

   agx_kmt_status status = fns->QueryAdapterInfo(&query);
   if (!AGX_KMT_SUCCESS(status)) {
      if (enum_log_enabled())
         d3dkmt_log_flushed(
                 "NTAGX_ENUM identity adapter=0x%08x query=0x%08x\n",
                 (unsigned)adapter, (unsigned)status);
      return false;
   }

   int parsed =
      agx_d3dkmt_parse_identity(&blob, sizeof(blob), policy, out);
   if (parsed != AGX_D3DKMT_OK && blob.magic == AGXW_ADAPTER_IDENTITY_MAGIC &&
       blob.params_blob_size != AGX_D3DKMT_PARAMS_GLOBAL_SIZE) {
      d3dkmt_report_unusable(
         0, "it announces a %u-byte device parameter block (G%u%c, chip "
            "0x%04x); this driver needs the %u-byte layout with USC/HAL "
            "generations and memory limits",
         blob.params_blob_size, blob.gpu_generation,
         (char)blob.gpu_variant, blob.chip_id, AGX_D3DKMT_PARAMS_GLOBAL_SIZE);
   }
   if (enum_log_enabled())
      d3dkmt_log_flushed(
              "NTAGX_ENUM identity adapter=0x%08x query=0x%08x "
              "magic=0x%08x version=%u size=%u chip=0x%04x gen=%u "
              "variant=0x%02x revision=0x%02x contract=%u params=%u "
              "submit_private_max=%u parse=%d\n",
              (unsigned)adapter, (unsigned)status, blob.magic, blob.version,
              blob.struct_size, blob.chip_id, blob.gpu_generation,
              blob.gpu_variant, blob.gpu_revision, blob.contract_version,
              blob.params_blob_size, blob.submit_private_max_version, parsed);
   return parsed == AGX_D3DKMT_OK;
}

static bool
d3dkmt_enumerate_adapters_common(struct agx_kmt_luid *luids_out,
                                 struct agx_d3dkmt_adapter_desc *descs_out,
                                 uint32_t capacity, uint32_t *count)
{
   struct agx_d3dkmt_fns fns;
   struct agx_kmt_adapterinfo *infos = NULL;
   uint32_t found = 0;

   if (count == NULL)
      return false;
   *count = 0;
   if (capacity > 0 && luids_out == NULL && descs_out == NULL)
      return false;

   if (!agx_d3dkmt_load(&fns)) {
      if (enum_log_enabled())
         d3dkmt_log_flushed("NTAGX_ENUM load=failed\n");
      return false;
   }

   struct agx_kmt_enumadapters2 e = {0};
   agx_kmt_status status = fns.EnumAdapters2(&e);
   if (enum_log_enabled())
      d3dkmt_log_flushed("NTAGX_ENUM count status=0x%08x adapters=%u\n",
              (unsigned)status, e.NumAdapters);
   if (!AGX_KMT_SUCCESS(status))
      return false;
   if (e.NumAdapters == 0)
      return true;

   infos = calloc(e.NumAdapters, sizeof(*infos));
   if (infos == NULL)
      return false;

   e.pAdapters = infos;
   status = fns.EnumAdapters2(&e);
   if (enum_log_enabled())
      d3dkmt_log_flushed("NTAGX_ENUM fill status=0x%08x adapters=%u\n",
              (unsigned)status, e.NumAdapters);
   if (!AGX_KMT_SUCCESS(status)) {
      free(infos);
      return false;
   }

   for (uint32_t i = 0; i < e.NumAdapters; ++i) {
      struct agx_d3dkmt_policy policy;
      struct agxw_adapter_identity id;
      struct agx_kmt_adaptertype type = {0};
      struct agx_kmt_queryadapterinfo type_q = {
         .hAdapter = infos[i].hAdapter,
         .Type = AGX_KMT_QAITYPE_ADAPTERTYPE,
         .pPrivateDriverData = &type,
         .PrivateDriverDataSize = sizeof(type),
      };
      agx_kmt_status type_status = fns.QueryAdapterInfo(&type_q);

      if (enum_log_enabled())
         d3dkmt_log_flushed(
                 "NTAGX_ENUM candidate=%u adapter=0x%08x "
                 "luid=%08x:%08x type_st=0x%08x type=0x%08x\n",
                 i, (unsigned)infos[i].hAdapter,
                 (unsigned)infos[i].AdapterLuid.HighPart,
                 (unsigned)infos[i].AdapterLuid.LowPart,
                 (unsigned)type_status, type.Value);

      /* Skip software and display-only/indirect-display adapters (e.g. IddCx
       * IndirectKmd). dxgkrnl forwards KMTQAITYPE_UMDRIVERPRIVATE from an
       * indirect display adapter to its render adapter, so query_identity()
       * alone would accept the non-render LUID before GET_PARAMS hits
       * IndirectKmd and fails. */
      if (AGX_KMT_SUCCESS(type_status) &&
          (!(type.Value & AGX_KMT_ADAPTERTYPE_RENDERSUPPORTED) ||
           (type.Value & AGX_KMT_ADAPTERTYPE_SOFTWAREDEVICE) ||
           (type.Value & AGX_KMT_ADAPTERTYPE_INDIRECTDISPLAYDEVICE))) {
         continue;
      }

      /* A foreign adapter's UMDRIVERPRIVATE blob fails the magic/version/
       * contract-version check and is skipped. */
      if (!query_identity(&fns, infos[i].hAdapter, &policy, &id))
         continue;

      if (found < capacity) {
         if (luids_out != NULL)
            luids_out[found] = infos[i].AdapterLuid;
         if (descs_out != NULL) {
            descs_out[found] = (struct agx_d3dkmt_adapter_desc){
               .luid = infos[i].AdapterLuid,
               .chip_id = id.chip_id,
               .gpu_generation = id.gpu_generation,
               .gpu_variant = id.gpu_variant,
               .gpu_revision = id.gpu_revision,
               .features = id.features,
            };
         }
      }
      found++;
   }

   for (uint32_t i = 0; i < e.NumAdapters; ++i) {
      if (infos[i].hAdapter != 0) {
         struct agx_kmt_closeadapter ca = {.hAdapter = infos[i].hAdapter};
         fns.CloseAdapter(&ca);
      }
   }

   free(infos);
   *count = found;
   if (enum_log_enabled())
      d3dkmt_log_flushed("NTAGX_ENUM accepted=%u capacity=%u\n", found,
              capacity);
   return true;
}

bool
agx_d3dkmt_enumerate_adapters(struct agx_kmt_luid *out, uint32_t capacity,
                              uint32_t *count)
{
   return d3dkmt_enumerate_adapters_common(out, NULL, capacity, count);
}

bool
agx_d3dkmt_enumerate_adapters_ex(struct agx_d3dkmt_adapter_desc *out,
                                 uint32_t capacity, uint32_t *count)
{
   return d3dkmt_enumerate_adapters_common(NULL, out, capacity, count);
}

static bool
d3dkmt_device_lease_acquire(struct agx_d3dkmt_winsys *ws)
{
   struct agx_d3dkmt_device_lease **link;
   struct agx_d3dkmt_device_lease *lease;
   struct agx_kmt_createdevice create = {.hAdapter = ws->adapter};
   agx_kmt_status status;

   AcquireSRWLockExclusive(&agx_d3dkmt_device_lease_lock);
   for (link = &agx_d3dkmt_device_leases; *link != NULL;
        link = &(*link)->next) {
      if (d3dkmt_luid_equal((*link)->luid, ws->luid))
         break;
   }
   lease = *link;
   if (lease != NULL) {
      if (lease->references == 0 || lease->references == UINT32_MAX) {
         ReleaseSRWLockExclusive(&agx_d3dkmt_device_lease_lock);
         errno = EIO;
         return false;
      }
      lease->references++;
      ws->device = lease->device;
      ws->device_lease_held = true;
      ReleaseSRWLockExclusive(&agx_d3dkmt_device_lease_lock);
      return true;
   }

   lease = calloc(1, sizeof(*lease));
   if (lease == NULL) {
      ReleaseSRWLockExclusive(&agx_d3dkmt_device_lease_lock);
      errno = ENOMEM;
      return false;
   }
   status = ws->fns.CreateDevice(&create);
   if (!AGX_KMT_SUCCESS(status)) {
      free(lease);
      ReleaseSRWLockExclusive(&agx_d3dkmt_device_lease_lock);
      agx_d3dkmt_fail(status);
      return false;
   }
   lease->luid = ws->luid;
   lease->device = create.hDevice;
   lease->references = 1;
   lease->next = agx_d3dkmt_device_leases;
   agx_d3dkmt_device_leases = lease;
   ws->device = create.hDevice;
   ws->device_lease_held = true;
   ReleaseSRWLockExclusive(&agx_d3dkmt_device_lease_lock);
   return true;
}

static void
d3dkmt_device_lease_release(struct agx_d3dkmt_winsys *ws)
{
   struct agx_d3dkmt_device_lease **link;
   struct agx_d3dkmt_device_lease *lease;

   if (!ws->device_lease_held)
      return;
   AcquireSRWLockExclusive(&agx_d3dkmt_device_lease_lock);
   for (link = &agx_d3dkmt_device_leases; *link != NULL;
        link = &(*link)->next) {
      if (d3dkmt_luid_equal((*link)->luid, ws->luid))
         break;
   }
   lease = *link;
   if (lease == NULL || lease->device != ws->device ||
       lease->references == 0) {
      d3dkmt_log_flushed("D3DKMT device lease invariant failure\n");
      ReleaseSRWLockExclusive(&agx_d3dkmt_device_lease_lock);
      ws->device_lease_held = false;
      return;
   }
   lease->references--;
   if (lease->references == 0) {
      struct agx_kmt_destroydevice destroy = {.hDevice = lease->device};
      agx_kmt_status status = ws->fns.DestroyDevice(&destroy);

      if (AGX_KMT_SUCCESS(status)) {
         *link = lease->next;
         free(lease);
      } else {
         d3dkmt_log_flushed("D3DKMTDestroyDevice failed status=0x%08x\n",
                 (unsigned)status);
      }
   }
   ReleaseSRWLockExclusive(&agx_d3dkmt_device_lease_lock);
   ws->device_lease_held = false;
}

bool
agx_d3dkmt_open_device_rt(struct agx_device *dev, const struct agx_kmt_luid *luid,
                          const void *rt_bridge)
{
   struct agx_d3dkmt_winsys_ext *ext = calloc(1, sizeof(*ext));
   if (ext == NULL)
      return false;
   struct agx_d3dkmt_winsys *ws = &ext->base;
   simple_mtx_init(&ext->va_op_lock, mtx_plain);
   simple_mtx_init(&ext->deferred_destroy_lock, mtx_plain);
   InitializeSRWLock(&ext->va_life_lock);

   if (!agx_d3dkmt_load(&ws->fns))
      goto fail_alloc;

   ws->policy = agx_d3dkmt_policy_default();
   ws->luid = *luid;

   struct agx_kmt_openadapterfromluid open = {.AdapterLuid = *luid};
   if (!AGX_KMT_SUCCESS(ws->fns.OpenAdapterFromLuid(&open)))
      goto fail_alloc;
   ws->adapter = open.hAdapter;

   struct agxw_adapter_identity identity;
   if (!query_identity(&ws->fns, ws->adapter, &ws->policy, &identity))
      goto fail_adapter;

   /* GET_PARAMS is an escape (CONTRACT.md SS8) and its payload never
    * changes, so it is fetched once here and agx_open_device()'s
    * ops.get_params() copies out of this. */
   ws->params_size = identity.params_blob_size;
   ws->params = calloc(1, MAX2((size_t)ws->params_size,
                               sizeof(struct drm_asahi_params_global)));
   if (ws->params == NULL)
      goto fail_adapter;
   int params_status =
      d3dkmt_escape(ws, AGXW_ESC_GET_PARAMS, ws->params, ws->params_size);
   if (enum_log_enabled())
      d3dkmt_log_flushed("NTAGX_ENUM get_params result=%d errno=%d size=%u\n",
              params_status, errno, ws->params_size);
   if (params_status != 0) {
      d3dkmt_report_unusable(
         1, "GET_PARAMS failed (errno %d) for G%u%c chip 0x%04x; the KMD "
            "publishes no device parameters for this GPU",
         errno, identity.gpu_generation, (char)identity.gpu_variant,
         identity.chip_id);
      goto fail_params;
   }

   /* parse_identity pinned params_blob_size to the 616-byte prefix through
    * client_memory_limit; any newer optional tail stays zero-initialized. */
   struct drm_asahi_params_global *params = ws->params;
   static_assert(
      AGX_D3DKMT_PARAMS_GLOBAL_SIZE ==
         offsetof(struct drm_asahi_params_global, client_memory_limit) +
            sizeof(params->client_memory_limit) &&
      AGX_D3DKMT_PARAMS_GLOBAL_SIZE <= sizeof(*params),
      "identity-announced params layout");
   if (!agx_d3dkmt_params_match_identity(&identity, params->chip_id,
                                         params->gpu_generation,
                                         params->gpu_variant,
                                         params->gpu_revision)) {
      d3dkmt_report_unusable(
         2, "GET_PARAMS describes chip 0x%04x G%u variant 0x%02x revision "
            "0x%02x but the adapter identity says chip 0x%04x G%u variant "
            "0x%02x revision 0x%02x",
         params->chip_id, params->gpu_generation, params->gpu_variant,
         params->gpu_revision, identity.chip_id, identity.gpu_generation,
         identity.gpu_variant, identity.gpu_revision);
      errno = ENODEV;
      goto fail_params;
   }

   /* Every bind, read range, USC window and context/submit record is checked
    * against the user VA this reply publishes: the 42-bit AGX3+ window minus
    * its fixed driver range, or the fixed G14 window before G15. */
   if (agxw_va_layout_from_params_ex(params->gpu_generation, params->gpu_variant,
                                     params->vm_start, params->vm_end,
                                     params->vm_kernel_min_size,
                                     &ws->policy.layout) != 0) {
      d3dkmt_report_unusable(
         3, "GET_PARAMS VM window [0x%llx, 0x%llx) with a 0x%llx-byte driver "
            "range is not a well-formed 42-bit AGX layout",
         (unsigned long long)params->vm_start,
         (unsigned long long)params->vm_end,
         (unsigned long long)params->vm_kernel_min_size);
      errno = ENODEV;
      goto fail_params;
   }

   /* G17: no monitored fence before VM_CREATE has reserved the driver-window
    * guard (agx_d3dkmt_create_monitored_fence, d3dkmt_vm_create). Decided
    * from the same params agx_open_device() derives dev->chip from;
    * d3dkmt_vm_create() refuses if the two ever disagree. */
   const enum agx_chip opened_chip = agx_chip_from_params(params);
   const bool is_agx3_42bit = (params->gpu_generation >= 15u);
   ws->m5_guard_required =
      agx_chip_g17_m5(opened_chip) || agx_chip_is_agx3d(opened_chip);
   /* Runtime-bridge mode requires a unified v6 adapter (42-bit AGX3+ or
    * 39-bit G13/G14 implementing the v6 primary-write contract). */
   if ((rt_bridge != NULL || agx_d3dkmt_bridge_enabled()) &&
       ((!is_agx3_42bit && params->gpu_generation != 13u &&
         params->gpu_generation != 14u) ||
        !agx_d3dkmt_identity_is_unified_v6(&identity)))
      goto fail_params;


   /* Hide every feature whose interface this winsys does not translate, so
    * the driver takes the paths that only need the verbatim command stream.
    * VM_STATUS stays when a 42-bit unified KMD advertises it:
    * d3dkmt_simple_ioctl answers its GET_PARAMS group via VM_STATUS escape. */
   params->features = agx_d3dkmt_published_features(
      params->features, is_agx3_42bit);
   /* Unified WDDM adapters (42-bit AGX3+ and unified-v6 39-bit G13/G14)
    * support up to AGXW_MAX_CONTEXTS (256) virtual contexts per VM via
    * D3DKMTCreateContextVirtual; advertise independent queues so Honeykrisp
    * exposes Graphics, Compute, and Transfer queue families to vkd3d-proton
    * and native Vulkan apps. */
   if (is_agx3_42bit || agx_d3dkmt_identity_is_unified_v6(&identity)) {
      params->features |= DRM_ASAHI_FEATURE_INDEPENDENT_QUEUES;
   }
   if (is_agx3_42bit) {
      if (!params->max_mesh_workgroups) {
         const uint32_t cores =
            params->num_clusters_total * params->num_cores_per_cluster;
         const uint32_t scaled = cores * 16u;
         params->max_mesh_workgroups = scaled > 256u ? scaled : 256u;
      }
      /* Ensure d3dkmt_get_params() exposes tail fields populated above
       * (max_mesh_workgroups sits at offset 616 past the 616-byte KMD prefix). */
      if (ws->params_size < sizeof(*params))
         ws->params_size = (uint32_t)sizeof(*params);
   }
   /* max_commands_per_submission is the KMD's, unmodified: like the M5
    * Linux kernel, the G17 KMD publishes 1, and hk's queue_submit_looped()
    * then issues one SubmitCommand per hardware command in stream order,
    * with the input waits on the first and the output signals on the last
    * (d3dkmt_submit() places them exactly where the ioctl carries
    * them). The winsys neither splits nor rewrites the stream. */

   bool device_status =
      rt_bridge != NULL
         ? agx_d3dkmt_bridge_install_direct(ws, rt_bridge)
         : (agx_d3dkmt_bridge_enabled() ? agx_d3dkmt_bridge_install(ws)
                                        : d3dkmt_device_lease_acquire(ws));
   if (enum_log_enabled())
      d3dkmt_log_flushed(
              "NTAGX_ENUM create_device status=%u device=0x%08x shared=%u\n",
              device_status ? 0u : 1u, (unsigned)ws->device,
              (unsigned)ws->device_lease_held);
   if (!device_status)
      goto fail_params;

   struct agx_kmt_createpagingqueue pq = {.hDevice = ws->device};
   agx_kmt_status paging_status = ws->fns.CreatePagingQueue(&pq);
   if (enum_log_enabled())
      d3dkmt_log_flushed(
              "NTAGX_ENUM paging_queue status=0x%08x device=0x%08x "
              "queue=0x%08x fence=0x%08x cpu=%p\n",
              (unsigned)paging_status, (unsigned)ws->device,
              (unsigned)pq.hPagingQueue, (unsigned)pq.hSyncObject,
              pq.FenceValueCPUVirtualAddress);
   if (!AGX_KMT_SUCCESS(paging_status))
      goto fail_device;
   ws->paging_queue = pq.hPagingQueue;
   ws->paging_fence = pq.hSyncObject;
   ws->paging_fence_cpu =
      (const volatile uint64_t *)pq.FenceValueCPUVirtualAddress;

   simple_mtx_init(&ws->lock, mtx_plain);
   simple_mtx_init(&ws->ww_lock, mtx_plain);
   simple_mtx_init(&ws->explicit_dirty_lock, mtx_plain);
   ws->ws_instance_id =
      __atomic_add_fetch(&g_d3dkmt_ws_instance_seq, 1u, __ATOMIC_RELAXED);
   ws->explicit_dirty_cache_epoch = 1u;
   InitializeSRWLock(&ws->sync_avail_lock);
   InitializeConditionVariable(&ws->sync_avail_cv);
   agx_d3dkmt_pool_init(&ws->pool);
   agx_d3dkmt_sync_table_init(&ws->syncs);

   ws->dev = dev;
   dev->hdev = ws;
   dev->fd = -1;
   dev->is_virtio = false;
   dev->is_d3dkmt = true;
   dev->ops = agx_device_d3dkmt_ops;
   dev->write_set_contract = true;
   /* agxw_agreement.h, section 2 (WHEN v6) and section 3: the shader window
    * this driver lays out is the one the kernel and our D3D11 DLL use. */
#ifdef AGXW_42BIT_USC_EXEC_BASE
   static_assert(AGX_M5_SHADER_BASE == AGXW_42BIT_USC_EXEC_BASE,
                 "agreement: 42-bit shader window base");
   static_assert(AGX_G17P_USC_WINDOW_BASE == AGXW_42BIT_USC_EXEC_BASE,
                 "agreement: AGX3 USC window base");
#else
   static_assert(AGX_M5_SHADER_BASE == AGXW_J813_USC_EXEC_BASE,
                 "agreement: 42-bit shader window base");
   static_assert(AGX_G17P_USC_WINDOW_BASE == AGXW_J813_USC_EXEC_BASE,
                 "agreement: AGX3 USC window base");
#endif
   dev->primary_write_contract =
      agx_d3dkmt_identity_is_unified_v6(&identity);
   dev->direct_wb_clean_supported =
      dev->primary_write_contract &&
      (identity.features & AGXW_IDENTITY_FEAT_DIRECT_WB_CLEAN) != 0;
   ws->granular_shadow_sync =
      dev->primary_write_contract &&
      (identity.features & AGXW_IDENTITY_FEAT_GRANULAR_SHADOW_SYNC) != 0;
   ws->direct_wb_coherent =
      dev->primary_write_contract &&
      (identity.features & AGXW_IDENTITY_FEAT_DIRECT_WB_COHERENT) != 0;
   ws->kmd_wb_overflow_clean =
      dev->primary_write_contract &&
      (identity.features & AGXW_IDENTITY_FEAT_KMD_WB_OVERFLOW_CLEAN) != 0;
   {
      const char *v6_env = getenv("AGX_D3DKMT_V6_LOG");
      ws->v6_log = dev->primary_write_contract && v6_env && v6_env[0] && v6_env[0] != '0';
   }
   if (ws->v6_log) {
      d3dkmt_log_flushed("agxw-v6: package %s\n", AGXW_PACKAGE_VERSION_STRING);
      d3dkmt_log_flushed("agxw-v6: device contract=%s direct_wb_clean=%u wb_coherent=%u wb_overflow=%u chip=0x%x gen=%u variant=%c max_version=%u\n",
                         dev->primary_write_contract ? "v6" : "off",
                         dev->direct_wb_clean_supported ? 1u : 0u,
                         ws->direct_wb_coherent ? 1u : 0u,
                         ws->kmd_wb_overflow_clean ? 1u : 0u,
                         (unsigned)identity.chip_id, (unsigned)identity.gpu_generation,
                         identity.gpu_variant >= 0x20 && identity.gpu_variant < 0x7f
                            ? (int)identity.gpu_variant : '?',
                         (unsigned)identity.submit_private_max_version);
   }
   if (enum_log_enabled())
      d3dkmt_log_flushed("NTAGX_ENUM open_device=ready\n");
   return true; /* caller then runs agx_open_device() */

fail_device:;
   __atomic_store_n(&ext->va_closing, true, __ATOMIC_RELEASE);
   (void)d3dkmt_deferred_reap(ws, true);
   AcquireSRWLockExclusive(&ext->va_life_lock);
   ReleaseSRWLockExclusive(&ext->va_life_lock);

   agx_d3dkmt_bridge_wait_teardown(ws);
   agx_d3dkmt_bridge_uninstall(ws);
   d3dkmt_device_lease_release(ws);
fail_params:
   free(ws->params);
fail_adapter:;
   struct agx_kmt_closeadapter ca = {.hAdapter = ws->adapter};
   ws->fns.CloseAdapter(&ca);
fail_alloc:
   simple_mtx_destroy(&ext->deferred_destroy_lock);
   simple_mtx_destroy(&ext->va_op_lock);
   free(ext);
   return false;
}

bool
agx_d3dkmt_open_device(struct agx_device *dev, const struct agx_kmt_luid *luid)
{
   return agx_d3dkmt_open_device_rt(dev, luid, NULL);
}

void
agx_d3dkmt_close_device(struct agx_device *dev)
{
   struct agx_d3dkmt_winsys *ws = agx_d3dkmt_ws(dev);
   if (ws == NULL)
      return;
   struct agx_d3dkmt_winsys_ext *ext = d3dkmt_ws_ext(ws);

   /* Stop deferring new VA unmaps / BO destroys during teardown and drain all
    * currently queued deferred destructions before tearing down contexts. */
   simple_mtx_lock(&ext->va_op_lock);
   __atomic_store_n(&ext->va_closing, true, __ATOMIC_RELEASE);
   simple_mtx_unlock(&ext->va_op_lock);
   (void)d3dkmt_deferred_reap(ws, true);

   agx_d3dkmt_bridge_wait_teardown(ws);

   /* Adapter teardown is the forced-retirement boundary for a transfer
    * context or render context whose completion became unknowable. */
   if (ws->xfer_ctx != 0) {
      struct agx_kmt_destroycontext dc = {.hContext = ws->xfer_ctx};
      agx_kmt_status status = ws->fns.DestroyContext(&dc);
      if (enum_log_enabled())
         d3dkmt_log_flushed(
                 "NTAGX_ENUM destroy_context xfer context=0x%08x status=0x%08x\n",
                 (unsigned)dc.hContext, (unsigned)status);
      ws->xfer_ctx = 0;
   }

   for (uint32_t i = 0; i < ws->ctx_capacity; ++i) {
      if (ws->ctxs[i].hContext == 0)
         continue;

      struct agx_kmt_destroycontext dc = {.hContext = ws->ctxs[i].hContext};
      agx_kmt_status status = ws->fns.DestroyContext(&dc);
      if (enum_log_enabled())
         d3dkmt_log_flushed(
                 "NTAGX_ENUM destroy_context close slot=%u context=0x%08x status=0x%08x\n",
                 i, (unsigned)dc.hContext, (unsigned)status);

      if (ws->ctxs[i].staging_ring != NULL)
         agx_bo_unreference(dev, ws->ctxs[i].staging_ring);
      for (unsigned slot = 0; slot < AGX_D3DKMT_STAGING_RING; ++slot) {
         if (ws->ctxs[i].staging[slot] != NULL)
            agx_bo_unreference(dev, ws->ctxs[i].staging[slot]);
      }
      free(ws->ctxs[i].priv_scratch);
      free(ws->ctxs[i].defer_cmdbuf);

      struct agx_kmt_destroysyncobj ds = {.hSyncObject = ws->ctxs[i].fence};
      ws->fns.DestroySynchronizationObject(&ds);
      if (ws->ctxs[i].present_fence != 0) {
         ds.hSyncObject = ws->ctxs[i].present_fence;
         ws->fns.DestroySynchronizationObject(&ds);
      }
   }
   free(ws->wb_track);
   ws->wb_track = NULL;
   ws->wb_track_cap = 0;
   free(ws->ctxs);

   /* Final drain after staging-ring BO unrefs and before destroying va_fence /
    * va_context / device, then cycle va_life_lock exclusive so any sibling
    * device waiting on our va_fence finishes before we destroy it. */
   (void)d3dkmt_deferred_reap(ws, true);
   AcquireSRWLockExclusive(&ext->va_life_lock);
   ReleaseSRWLockExclusive(&ext->va_life_lock);

   if (ws->va_context != 0) {
      struct agx_kmt_destroycontext dc = {.hContext = ws->va_context};
      ws->fns.DestroyContext(&dc);
      ws->va_context = 0;
   }
   if (ws->va_fence != 0) {
      struct agx_kmt_destroysyncobj ds = {.hSyncObject = ws->va_fence};
      ws->fns.DestroySynchronizationObject(&ds);
      ws->va_fence = 0;
   }

   d3dkmt_release_va_lease(ws);

   struct agx_kmt_destroypagingqueue dpq = {.hPagingQueue = ws->paging_queue};
   ws->fns.DestroyPagingQueue(&dpq);

   agx_d3dkmt_bridge_uninstall(ws);
   d3dkmt_device_lease_release(ws);

   struct agx_kmt_closeadapter ca = {.hAdapter = ws->adapter};
   ws->fns.CloseAdapter(&ca);

   for (uint32_t i = 0; i < ws->sync_cache_count; ++i) {
      struct agx_kmt_destroysyncobj ds = {.hSyncObject = ws->sync_cache[i].kmt};
      ws->fns.DestroySynchronizationObject(&ds);
   }
   ws->sync_cache_count = 0;

   for (uint32_t i = 0; i < AGX_D3DKMT_WAIT_EVENT_POOL; ++i) {
      if (ws->wait_events[i].ev != NULL) {
         CloseHandle(ws->wait_events[i].ev);
         ws->wait_events[i].ev = NULL;
      }
   }

   agx_d3dkmt_pool_finish(&ws->pool);
   agx_d3dkmt_sync_table_finish(&ws->syncs);
   simple_mtx_destroy(&ext->deferred_destroy_lock);
   simple_mtx_destroy(&ext->va_op_lock);
   simple_mtx_destroy(&ws->explicit_dirty_lock);
   simple_mtx_destroy(&ws->ww_lock);
   simple_mtx_destroy(&ws->lock);
   free(ws->ww_entries);
   free(ws->ww_addrs);
   free(ws->cached_primaries);
   free(ws->cached_shader_readable_primaries);
   free(ws->cached_mappable_wb);
   free(ws->cached_mappable_wc);
   free(ws->cached_writable_shared);
   free(ws->cached_writable_cpu);
   free(ws->params);
   free(ext);

   dev->hdev = NULL;
}

struct agx_kmt_luid
agx_d3dkmt_device_luid(const struct agx_device *dev)
{
   const struct agx_d3dkmt_winsys *ws =
      (const struct agx_d3dkmt_winsys *)dev->hdev;

   return ws ? ws->luid : (struct agx_kmt_luid){0, 0};
}
