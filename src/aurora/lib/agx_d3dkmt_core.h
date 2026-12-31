/*
 * Copyright 2026 the Asahi Linux contributors
 * SPDX-License-Identifier: MIT
 */
#pragma once

/*
 * The portable half of the D3DKMT winsys: everything that is a decision
 * rather than a syscall.
 *
 * This file and agx_d3dkmt_core.c depend on nothing but <stdint.h>,
 * <stdbool.h>, <stddef.h>, the vendored D3DKMT ABI (agx_d3dkmt.h) and the
 * miniport's own contract header (drivers/AppleAgxWddm/core/agxw_contract.h).
 * No Mesa headers, no <windows.h>, no generated headers. That is what lets
 * gpu/honeykrisp-port/tests/run-host-tests.sh compile and run every rule below
 * natively on macOS, with no Windows, no GPU and no miniport; the Windows-only
 * half (agx_device_d3dkmt.c, agx_sync_d3dkmt.c) is then a shell whose only
 * untested content is the D3DKMT calls themselves.
 *
 * agxw_contract.h is INCLUDED, not transcribed. Every constant, struct and
 * validator the kernel side uses is the same object file's worth of source on
 * both sides of the boundary, so a contract bump is a compile error here
 * rather than a silent disagreement at runtime.
 *
 * Four things live here because all four are places an AGX concept and a WDDM
 * concept fail to line up, where a wrong answer is silent rather than a
 * compile error:
 *
 *   1. handle spaces      -- AGX handles are dense small integers used as
 *                            array indices; D3DKMT handles are not.
 *   2. VM_BIND translation -- flags split across three different WDDM fields.
 *   3. binary syncobjs    -- DRM binary syncobjs can be reset; WDDM monitored
 *                            fences are monotonic and cannot.
 *   4. wait timeouts      -- DRM passes an absolute CLOCK_MONOTONIC deadline;
 *                            Win32 waits take a relative millisecond count.
 *
 * plus one the contract surfaced: the user GPU VA window is NOT contiguous.
 */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "agx_d3dkmt.h"
#include "agxw_contract.h"

#ifdef __cplusplus
extern "C" {
#endif

/* AGX UAT page size. From the contract, not from ail, so this file stays
 * Mesa-free; agx_device_d3dkmt.c static_asserts the two agree. */
#define AGX_D3DKMT_PAGE_SIZE AGXW_PAGE_SIZE

/* Fallback definitions when built against an older Glass contract header:
 *  - bit 55: direct-mapped WB pages are hardware IO-coherent with the GPU
 *  - bit 56: KMD WB/explicit overflow sweep cleans direct-mapped WB pages
 *  - bit 57: KMD supports granular WC/WB/explicit shadow-sync submit flags
 *  - bit 58: KMD cleans direct-mapped MmCached pages listed in v6 read_ranges */
#ifndef AGXW_IDENTITY_FEAT_DIRECT_WB_COHERENT
#define AGXW_IDENTITY_FEAT_DIRECT_WB_COHERENT    (UINT64_C(1) << 55)
#endif
#ifndef AGXW_IDENTITY_FEAT_KMD_WB_OVERFLOW_CLEAN
#define AGXW_IDENTITY_FEAT_KMD_WB_OVERFLOW_CLEAN (UINT64_C(1) << 56)
#endif
#ifndef AGXW_IDENTITY_FEAT_GRANULAR_SHADOW_SYNC
#define AGXW_IDENTITY_FEAT_GRANULAR_SHADOW_SYNC (UINT64_C(1) << 57)
#endif
#ifndef AGXW_IDENTITY_FEAT_DIRECT_WB_CLEAN
#define AGXW_IDENTITY_FEAT_DIRECT_WB_CLEAN (UINT64_C(1) << 58)
#endif
#ifndef AGXW_SUBMIT_SYNC_WC_SHADOWS
#define AGXW_SUBMIT_SYNC_WC_SHADOWS    0x00000040u
#endif
#ifndef AGXW_SUBMIT_SYNC_WB_SHADOWS
#define AGXW_SUBMIT_SYNC_WB_SHADOWS    0x00000080u
#endif
#ifndef AGXW_SUBMIT_SYNC_EXPLICIT_ONLY
#define AGXW_SUBMIT_SYNC_EXPLICIT_ONLY 0x00000100u
#endif

/* sizeof(struct drm_asahi_params_global) in the Mesa UAPI this winsys is
 * built against (agx_device_d3dkmt.c static_asserts it): the 592-byte G13/G14
 * block plus usc_generation, gpu_hal_generation, memory_limit and
 * client_memory_limit, which G17 needs. The KMD's GET_PARAMS escape must
 * return exactly this layout, and its adapter identity must announce this
 * size; anything else fails adapter discovery closed. The contract's
 * AGXW_PARAMS_GLOBAL_SIZE still names the 592-byte layout. */
#define AGX_D3DKMT_PARAMS_GLOBAL_SIZE 616u

/* drm_asahi_feature bits the D3DKMT winsys can carry. The command stream is
 * passed to the KMD verbatim, but every other feature either needs a
 * DRM_IOCTL_ASAHI_GET_PARAMS parameter group (VM_STATUS, its mirror, queue
 * limits), a sync type (cumulative signals), a per-command sync layout or a
 * bind flag this winsys does not translate. Anything outside this mask is
 * dropped from the params the driver sees. VM_STATUS alone is carried on G17
 * when the KMD advertises it (agx_d3dkmt_published_features, "VM status"
 * below). */
#define AGX_D3DKMT_SUPPORTED_FEATURES                                          \
   (UINT64_C(0x1) /* SOFT_FAULTS */ |                                          \
    AGX_D3DKMT_G17_FEATURE_VM_STATUS |                                         \
    AGX_D3DKMT_G17_FEATURE_EXACT_PRIOR_BARRIERS |                              \
    AGX_D3DKMT_G17_FEATURE_FEW_PRIMITIVES |                                    \
    AGX_D3DKMT_G17_FEATURE_FRAGMENT_BARRIERS |                                 \
    AGX_D3DKMT_G17_FEATURE_ORDERED_FRAGMENT_BARRIERS |                         \
    AGX_D3DKMT_G17_FEATURE_ORDERED_PARTIAL_RENDERS |                           \
    AGX_D3DKMT_G17_FEATURE_TILE_BUFFER_48K |                                   \
    AGX_D3DKMT_G17_FEATURE_SUBMIT_REFUSAL_UNTOUCHED |                          \
    AGX_D3DKMT_G17_FEATURE_SCHEDULED_VERTEX_SCRATCH |                          \
    AGX_D3DKMT_G17_FEATURE_RETIRED_RENDER_STAMPS |                             \
    AGX_D3DKMT_G17_FEATURE_GPU_TIMESTAMPS_PUBLISHED)

/* D3DDDI_RESERVEGPUVIRTUALADDRESS is a Windows UMD ABI rather than an AGX
 * page-table ABI: BaseAddress, MinimumAddress, MaximumAddress and Size are
 * all required to be 64 KiB aligned even though AGX maps native 16 KiB
 * pages. Keep that distinction at the D3DKMT boundary. */
#define AGX_D3DKMT_RESERVATION_GRANULARITY UINT64_C(0x10000)

/*
 * Honeykrisp reserves the first 64 GiB for robust zero-extended indexing and
 * the following 16 KiB for its fixed printf buffer.  The executable heap is
 * therefore the next 4 GiB-aligned window.  Keep these invariants in the
 * Windows-free core so a corrupted runtime policy can be rejected before it
 * becomes DriverProtection metadata consumed by VidMm.
 */
#define AGX_D3DKMT_USC_ALIGNMENT UINT64_C(0x100000000)
#define AGX_D3DKMT_USC_SIZE      UINT64_C(0x100000000)
#define AGX_D3DKMT_USC_MIN_BASE  UINT64_C(0x1100000000)

/*
 * Runtime policy: contract answers that may legitimately differ per adapter or
 * per contract revision, kept out of the call sites so reconciling them is a
 * data change.
 */
struct agx_d3dkmt_policy {
   /* CONTRACT.md SS7.2 item 3: residency is expressed by D3DKMTMakeResident.
    * SS4.8 notes the v0.1 aperture never evicts, so the paging fence is
    * normally already signalled -- but the call is not optional. */
   bool needs_residency;
   /* CONTRACT.md SS5.3: one node, both 3D and compute. */
   uint32_t node_ordinal;
   /*
    * The USC window (Mesa's AGX_BO_LOW_VA heap), reserved separately with
    * Minimum/MaximumAddress. Binds landing inside it get Protection.Execute
    * and DriverProtection AGXW_VAPROT_USC.
    *
    * CONTRACT.md SS3.3: LOW_VA and EXEC are NOT allocation flags -- they are a
    * VA-placement property and a mapping-protection property respectively, on
    * AGX exactly as on WDDM. This is where that lands in the UMD: the winsys
    * derives execute permission from the address, which is the only
    * information a bind op carries (drm_asahi_gem_bind_op has no exec bit,
    * asahi_drm.h:366-399).
    */
   uint64_t usc_base;
   uint64_t usc_size;
   /* The user GPU VA the adapter publishes (agxw_va_layout_from_params on
    * the GET_PARAMS reply). Binds, read ranges, the USC window and context
    * and submit records are checked against it. The default is the G14
    * layout every pre-J813 adapter has. */
   struct agxw_va_layout layout;
};

static inline struct agx_d3dkmt_policy
agx_d3dkmt_policy_default(void)
{
   struct agx_d3dkmt_policy policy = {
      .needs_residency = true,
      .node_ordinal = AGXW_NODE_3D,
      .usc_base = 0,
      .usc_size = 0,
   };
   agxw_va_layout_g14(&policy.layout);
   return policy;
}

/* -------------------------------------------------------------------------
 * 1. Handle spaces.
 *
 * agx_device.c uses BO handles as dense array indices in two places that are
 * linear in the handle VALUE, not the handle COUNT:
 *
 *   agx_device.c:835  for (uint32_t handle = 0; handle < dev->max_handle; ...)
 *   agx_bo.c:245      for (uint32_t handle = 0; handle < dev->max_handle; ...)
 *
 * and both bodies call agx_lookup_bo() -> util_sparse_array_get(), which
 * ALLOCATES the node for any index it is handed. The Linux/virtio backends are
 * safe because DRM GEM handles are dense from 1. D3DKMT handles are not:
 * dxgkrnl mints them from a handle table with type and instance bits in the
 * upper half, so a single allocation can set dev->max_handle near 2^31 and
 * turn either loop into an out-of-memory walk.
 *
 * So the winsys keeps AGX's dense space for bo->handle (the bo_map index) and
 * puts the D3DKMT handle in bo->uapi_handle -- which is what uapi_handle
 * already exists for ("Handle to refer to this BO in uAPI calls", agx_bo.h:94)
 * and is already what every kernel-facing call site passes (agx_device.c:139,
 * :157, hk_queue.c:473, hk_buffer.c:85). bo->handle is used only as a bo_map
 * index, by drmPrimeHandleToFD (Linux-only) and as the argument to
 * ops.bo_free -- which is why this pool must also answer "what D3DKMT handle
 * did dense handle N have" AFTER agx_bo_free() has zeroed the struct agx_bo.
 * ------------------------------------------------------------------------- */
enum agx_d3dkmt_external_memory_type {
   AGX_D3DKMT_EXTERNAL_MEMORY_NONE = 0,
   AGX_D3DKMT_EXTERNAL_MEMORY_OPAQUE_WIN32 = 1,
   AGX_D3DKMT_EXTERNAL_MEMORY_OPAQUE_WIN32_KMT = 2,
};

/* Private in-process bridge between Aurora's renamed DXVK UMD and
 * Honeykrisp. A normal KMT handle is a zero-extended 32-bit global-share
 * identifier. This tag instead carries a process-local D3DKMT allocation in
 * the low word, and is accepted only by hk_AllocateMemory for KMT imports. */
#define AGX_D3DKMT_LOCAL_ALLOCATION_TAG  UINT64_C(0x4157584c00000000)
#define AGX_D3DKMT_LOCAL_ALLOCATION_MASK UINT64_C(0xffffffff00000000)

static inline bool
agx_d3dkmt_is_local_allocation_handle(uintptr_t handle)
{
   return (uint64_t)handle != 0 &&
          ((uint64_t)handle & AGX_D3DKMT_LOCAL_ALLOCATION_MASK) ==
             AGX_D3DKMT_LOCAL_ALLOCATION_TAG &&
          ((uint32_t)handle != 0);
}

static inline agx_kmt_handle
agx_d3dkmt_local_allocation_handle(uintptr_t handle)
{
   return agx_d3dkmt_is_local_allocation_handle(handle)
             ? (agx_kmt_handle)(uint32_t)handle
             : 0;
}

/* Every local allocation handle has exactly one lifetime owner. A non-zero
 * resource owns the allocation and is destroyed as a resource; otherwise the
 * allocation itself is destroyed. global_share is only the non-owning KMT
 * identifier and must never be closed or treated as a reference. */
struct agx_d3dkmt_allocation_record {
   agx_kmt_handle allocation;
   agx_kmt_handle resource;
   agx_kmt_handle global_share;
   enum agx_d3dkmt_external_memory_type external_type;
   bool borrowed;
   /* Validated KMD metadata, never an importer-provided mapping hint. */
   bool cpu_mapping_forbidden;
   bool is_primary;
   /* Created with D3DKMT_CREATEALLOCATIONFLAGS.WriteWatch. */
   bool write_watch;
   /* True once freshly allocated OS-zeroed MmCached pages were cleaned+invalidated
    * to PoC in d3dkmt_create_allocation() prior to GPU VA bind / publication. */
   bool wb_initial_cleaned;
   uint64_t size_bytes;
};

struct agx_d3dkmt_handle_pool {
   struct agx_d3dkmt_allocation_record *records;
   uint32_t *freelist;
   uint32_t capacity;
   uint32_t next;  /* lowest dense handle never yet handed out */
   uint32_t nfree; /* entries in freelist */
};

void agx_d3dkmt_pool_init(struct agx_d3dkmt_handle_pool *pool);
void agx_d3dkmt_pool_finish(struct agx_d3dkmt_handle_pool *pool);

/*
 * Bind `kmt` (non-zero) to a fresh dense handle. Returns the dense handle, or
 * 0 on allocation failure. Dense handles start at 1 because agx_bo_bind() uses
 * handle 0 as "no BO" (agx_device.c:139).
 */
uint32_t agx_d3dkmt_pool_alloc(struct agx_d3dkmt_handle_pool *pool,
                               agx_kmt_handle kmt);

uint32_t agx_d3dkmt_pool_alloc_record(
   struct agx_d3dkmt_handle_pool *pool,
   const struct agx_d3dkmt_allocation_record *record);

/* The D3DKMT handle for `dense`, or 0 if `dense` is not live. */
agx_kmt_handle agx_d3dkmt_pool_get(const struct agx_d3dkmt_handle_pool *pool,
                                   uint32_t dense);

bool agx_d3dkmt_pool_get_record(
   const struct agx_d3dkmt_handle_pool *pool, uint32_t dense,
   struct agx_d3dkmt_allocation_record *record);

/*
 * Release `dense` and return the D3DKMT handle it held (0 if not live). The
 * dense handle becomes reusable, which keeps dev->max_handle proportional to
 * live BOs rather than to BOs ever created.
 */
agx_kmt_handle agx_d3dkmt_pool_release(struct agx_d3dkmt_handle_pool *pool,
                                       uint32_t dense);

bool agx_d3dkmt_pool_release_record(
   struct agx_d3dkmt_handle_pool *pool, uint32_t dense,
   struct agx_d3dkmt_allocation_record *record);

/* -------------------------------------------------------------------------
 * 2. VM_BIND translation.
 * ------------------------------------------------------------------------- */

/* enum drm_asahi_bind_flags, mirrored so this file needs no uapi header.
 * agx_device_d3dkmt.c static_asserts these against the real values. */
#define AGX_D3DKMT_BIND_UNBIND      (1u << 0)
#define AGX_D3DKMT_BIND_READ        (1u << 1)
#define AGX_D3DKMT_BIND_WRITE       (1u << 2)
#define AGX_D3DKMT_BIND_SINGLE_PAGE (1u << 3)

/* enum agx_bo_flags (agx_bo.h:17-39), likewise mirrored and static_asserted. */
#define AGX_D3DKMT_BO_SHARED    (1u << 0)
#define AGX_D3DKMT_BO_LOW_VA    (1u << 1)
#define AGX_D3DKMT_BO_EXEC      (1u << 2)
#define AGX_D3DKMT_BO_WRITEBACK (1u << 3)
#define AGX_D3DKMT_BO_SHAREABLE (1u << 4)
#define AGX_D3DKMT_BO_READONLY  (1u << 5)
#define AGX_D3DKMT_BO_SCANOUT_DONOR         (1u << 9)
#define AGX_D3DKMT_BO_PRIMARY               (1u << 10)
#define AGX_D3DKMT_BO_NO_CPU_MAP            (1u << 11)
#define AGX_D3DKMT_BO_EXPLICIT_CPU_SYNC     (1u << 12)
#define AGX_D3DKMT_BO_NO_AMBIENT_CPU_READ   (1u << 13)
#define AGX_D3DKMT_BO_NO_CONSERVATIVE_WRITE (1u << 14)
#define AGX_D3DKMT_BO_EXTERNAL_CPU_MAP      (1u << 15)
#define AGX_D3DKMT_BO_GPU_CACHED            (1u << 18)

/* A drm_asahi_gem_bind_op with the GEM handle already resolved to D3DKMT. */
struct agx_d3dkmt_bind {
   uint32_t flags; /* AGX_D3DKMT_BIND_* */
   agx_kmt_handle kmt_handle;
   uint64_t offset;
   uint64_t range;
   uint64_t addr;
};

#define AGX_D3DKMT_OK          0
#define AGX_D3DKMT_ERR_INVAL   (-1)
#define AGX_D3DKMT_ERR_NOSPACE (-2)

/*
 * Translate `count` binds into exactly `count` D3DKMT page-table operations
 * (CONTRACT.md SS4.4: D3DKMTUpdateGpuVirtualAddress' operation array is the
 * structural match for drm_asahi_vm_bind's num_binds x stride array, and
 * preserves VM_BIND's atomicity expectation).
 *
 * Every AGX bind flag has a home, and the contract put each in the right one:
 *
 *   BIND_UNBIND       -> UNMAP with Protection.NoAccess.
 *   BIND_READ only    -> MAP_PROTECT, Protection.Write = 0.
 *   BIND_READ|WRITE   -> MAP_PROTECT, Protection.Write = 1.
 *   BIND_WRITE only   -> Protection.Write = 1 plus DriverProtection
 *                        AGXW_VAPROT_WRITE_ONLY. WDDM has no write-only
 *                        encoding; AGX's AP bits do (CONTRACT.md SS4.7).
 *   BIND_SINGLE_PAGE  -> DriverProtection AGXW_VAPROT_SINGLE_PAGE, ONE
 *                        operation covering the whole range. This is the
 *                        contract's answer and it is much better than the
 *                        alternative: expanding a 1 GiB sparse scratch bind
 *                        (hk_bind_scratch(), hk_buffer.c:81-99) into 65536
 *                        per-page MAP operations, or into 17 COPY operations
 *                        with a page-table-doubling trick. The AGX UAT can
 *                        alias one physical page across a range natively, so
 *                        the honest expression is one op with a driver bit.
 *   USC range         -> Protection.Execute plus AGXW_VAPROT_USC. Derived from
 *                        the ADDRESS, because that is the only signal a bind
 *                        op carries; see policy.usc_base.
 *
 * Call with out == NULL to size (*out_count receives the requirement); passing
 * too small a buffer returns AGX_D3DKMT_ERR_NOSPACE with the requirement.
 * Ranges are validated against contract rule G1 (16 KiB alignment everywhere)
 * and against the user VA window including the kernel carve-out, using the
 * miniport's own agxw_va_range_is_bindable/agxw_va_range_is_user.
 */
/* Returns true if [addr, addr + range) lies inside the read-only/executable
 * USC window (excluding the writable Gen1 RT vertex directory hole), matching
 * the exact predicate agx_d3dkmt_translate_binds() uses to strip
 * AGX_KMT_GPUVA_PROT_WRITE. */
bool agx_d3dkmt_range_in_usc(const struct agx_d3dkmt_policy *policy,
                             uint64_t addr, uint64_t range);

/* Returns true when a live BO may enter v6 conservative/narrow primary write
 * ranges. Excludes primaries (handled separately), non-CPU-mappable,
 * read-only, executable, explicit-sync, upload-only BOs, and any VA range
 * inside the executable USC window where agx_d3dkmt_translate_binds() strips
 * AGX_KMT_GPUVA_PROT_WRITE for VidMm W^X. */
bool agx_d3dkmt_bo_is_conservative_writable(
   const struct agx_d3dkmt_policy *policy, uint32_t agx_bo_flags,
   bool cpu_mapped, uint64_t gpu_va, uint64_t size);

int agx_d3dkmt_translate_binds(const struct agx_d3dkmt_bind *binds,
                               uint32_t count,
                               const struct agx_d3dkmt_policy *policy,
                               struct agx_kmt_updategpuva_op *out,
                               uint32_t out_capacity, uint32_t *out_count);

/*
 * Rebuild the bind-time executable policy from the independently derived
 * USC window (shader_base, usc_size) and require the long-lived winsys copy
 * to agree exactly.  The returned object is a caller-local snapshot:
 * translation never trusts mutable USC bounds directly out of the winsys.
 * usc_size is 4 GiB (AGX_D3DKMT_USC_SIZE) on most chips and 2 GiB on
 * T8122 (base M3, G15G), where the kernel runtime reserves the upper half.
 */
int agx_d3dkmt_bind_policy(uint64_t shader_base, uint64_t usc_size,
                           const struct agx_d3dkmt_policy *runtime,
                           struct agx_d3dkmt_policy *out);

/*
 * Last-boundary validation for the exact operation array handed to
 * D3DKMTUpdateGpuVirtualAddress.  It catches mutation, stale stack contents,
 * and any USC bit outside the immutable production window before dxgkrnl can
 * turn a malformed request into a paging callback.
 */
int agx_d3dkmt_validate_translated_binds(
   const struct agx_d3dkmt_bind *binds, uint32_t count,
   const struct agx_d3dkmt_policy *policy,
   const struct agx_kmt_updategpuva_op *ops, uint32_t op_count);

/* -------------------------------------------------------------------------
 * 2b. The user VA window is not contiguous.
 *
 * CONTRACT.md SS4.2: a single 16 KiB kernel/firmware page is carved out of the
 * MIDDLE of the user window at AGXW_VM_KERNEL_CARVEOUT_BASE. The miniport
 * reports it through DXGK_DRIVERCAPS::InternalGpuVirtualAddressRange so VidMm
 * never hands it out -- but a reservation spanning it would still be asking
 * for a range that includes it.
 *
 * Align [base, base+size) inward to the WDDM 64 KiB reservation ABI, then
 * split it around the 64 KiB reservation block containing the 16 KiB AGX
 * carve-out. Writes 1 or 2 sub-ranges into out[] and returns the count;
 * returns 0 when no complete WDDM reservation block remains. out must have
 * room for 2.
 */
struct agx_d3dkmt_va_range {
   uint64_t base;
   uint64_t size;
};

uint32_t agx_d3dkmt_va_split_carveout(uint64_t base, uint64_t size,
                                      struct agx_d3dkmt_va_range out[2]);

/* -------------------------------------------------------------------------
 * 3. Binary syncobjs over monotonic monitored fences.
 *
 * CONTRACT.md SS6.4: the miniport deliberately does NOT emulate DRM's reset in
 * the kernel, and points at a userspace epoch. This is that epoch.
 *
 *   signal()  -> signal base + 1, unless the fence is already there
 *                (signalling twice without an intervening reset is legal in
 *                DRM and must not become an illegal fence rewind here).
 *   reset()   -> base = the fence's CURRENT value, which makes base + 1
 *                unreached again without touching the fence.
 *   wait()    -> wait for base + 1.
 *
 * Timeline use never calls reset(), so base stays 0 and every timeline point
 * maps to the identical fence value; the two uses coexist in one object
 * exactly as they do in DRM.
 *
 * KNOWN LIMIT, reported back to the miniport: the epoch is process-local. A
 * syncobj shared with another process and then reset would leave the two
 * processes disagreeing about which value means "signalled". No Honeykrisp
 * path does that today -- the fd import/export slots are hard stubs on
 * Windows, so no syncobj can be shared at all -- but it is the constraint that
 * VK_KHR_external_semaphore_win32 would have to be designed around.
 * ------------------------------------------------------------------------- */
struct agx_d3dkmt_sync {
   agx_kmt_handle kmt;    /* monitored fence handle; 0 = free slot */
   uint64_t base;         /* binary epoch */
   uint64_t last_request; /* highest raw value we have asked anyone to signal */
   uint64_t submitted;    /* highest raw value whose signal is submitted to dxgkrnl */
   uint64_t timeline_offset; /* raw offset when recycling a pooled monitored fence */
   agx_kmt_handle last_signal_ctx; /* WDDM context that queued last_signal_val */
   uint64_t last_signal_val;       /* raw value queued by last_signal_ctx */
   uint64_t foreign_signal_val;    /* highest raw value queued by a different ctx */
   uint32_t waiter_count;          /* active CPU waiters (under ws->lock) */
   bool shared;                    /* true if shared/imported or aliased to a shared fence */
   /* CONTRACT.md SS6.3: guaranteed non-NULL by the miniport. Kept optional
    * here so the degradation is explicit rather than a crash if it ever
    * isn't. */
   const volatile uint64_t *cpu_va;
};

struct agx_d3dkmt_sync_table {
   struct agx_d3dkmt_sync *slots;
   uint32_t *freelist;
   uint32_t capacity;
   uint32_t next;
   uint32_t nfree;
};

void agx_d3dkmt_sync_table_init(struct agx_d3dkmt_sync_table *t);
void agx_d3dkmt_sync_table_finish(struct agx_d3dkmt_sync_table *t);

/* Returns a dense syncobj handle (>= 1), or 0 on allocation failure. */
uint32_t agx_d3dkmt_sync_table_add(struct agx_d3dkmt_sync_table *t,
                                   agx_kmt_handle kmt,
                                   const volatile uint64_t *cpu_va,
                                   uint64_t initial_value);
struct agx_d3dkmt_sync *
agx_d3dkmt_sync_table_get(struct agx_d3dkmt_sync_table *t, uint32_t handle);
/* Removes `handle`, returning the D3DKMT fence handle (0 if not live). */
agx_kmt_handle agx_d3dkmt_sync_table_remove(struct agx_d3dkmt_sync_table *t,
                                            uint32_t handle);

/* Returns true if any live slot in `t` still references `kmt`. Used when
 * removing or replacing a shared/aliased syncobj so the underlying monitored
 * fence is only destroyed once the last alias is gone. */
bool agx_d3dkmt_sync_table_kmt_in_use(const struct agx_d3dkmt_sync_table *t,
                                      agx_kmt_handle kmt);

struct agx_d3dkmt_sync_move_result {
   /* Displaced kernel fence handle with no remaining live aliases in the sync
    * table; caller must recycle (when !retired_shared && retired_cpu_va) or
    * destroy it. Zero when nothing was displaced or the old kmt is still
    * referenced by another live slot. */
   agx_kmt_handle retired_kmt;
   const volatile uint64_t *retired_cpu_va;
   uint64_t retired_min_ready;
   bool retired_shared;
   /* True when dst is a distinct shared syncobj (dst_is_shared &&
    * dst->kmt != src->kmt) whose kernel fence cannot be replaced; caller must
    * transfer src's binary payload into dst and reset src instead. */
   bool need_transfer;
};

/* Move the current binary payload from `src_handle` into `dst_handle` and
 * reset `src_handle` without sync_file export/import. When moving from a
 * shared binary semaphore into a temporary (`!dst_is_shared`), aliases `dst`
 * onto `src`'s monitored fence at `src`'s current binary epoch; when restoring
 * back to the same shared semaphore (`dst->kmt == src->kmt`), restores `dst`'s
 * epoch cleanly with zero kernel calls. */
int agx_d3dkmt_sync_table_move_binary(struct agx_d3dkmt_sync_table *t,
                                      uint32_t dst_handle,
                                      uint32_t src_handle,
                                      bool dst_is_shared,
                                      struct agx_d3dkmt_sync_move_result *res);

/* Current fence watermark for signalling/reset decisions: max of the kernel's
 * CPU-visible fence and the last value we requested. */
uint64_t agx_d3dkmt_sync_current(const struct agx_d3dkmt_sync *s);

/* Completed (signalled) fence value: the kernel's CPU-visible monitored fence
 * when mapped (never inflated by an in-flight last_request), else the last
 * value we requested. */
uint64_t agx_d3dkmt_sync_completed(const struct agx_d3dkmt_sync *s);

/*
 * Value to signal for a binary signal(). Sets *skip when the fence has already
 * reached it, in which case no D3DKMT call must be made -- issuing one would
 * be a fence rewind.
 */
uint64_t agx_d3dkmt_binary_signal_value(const struct agx_d3dkmt_sync *s,
                                        bool *skip);

/* Value to wait for in a binary wait(). */
uint64_t agx_d3dkmt_binary_wait_value(const struct agx_d3dkmt_sync *s);

/* New epoch base for a binary reset(). */
uint64_t agx_d3dkmt_binary_reset_base(const struct agx_d3dkmt_sync *s);

/* Translate DRM syncobj-transfer points to monotonic D3DKMT fence values.
 * Point zero denotes the binary payload; non-zero points are timeline
 * values. */
void agx_d3dkmt_sync_transfer_values(const struct agx_d3dkmt_sync *src,
                                     const struct agx_d3dkmt_sync *dst,
                                     uint64_t src_point, uint64_t dst_point,
                                     uint64_t *src_value,
                                     uint64_t *dst_value);

/* -------------------------------------------------------------------------
 * 4. Timeouts and wait bookkeeping.
 * ------------------------------------------------------------------------- */
#define AGX_D3DKMT_INFINITE 0xFFFFFFFFu

/*
 * DRM syncobj waits take an ABSOLUTE CLOCK_MONOTONIC deadline in nanoseconds
 * (drm.h:930-931), with INT64_MAX meaning "forever". Win32 waits take a
 * RELATIVE millisecond count with 0xFFFFFFFF meaning INFINITE. Rounding is up
 * so a sub-millisecond deadline never becomes a zero-length poll, and the
 * result saturates one below INFINITE so a long-but-finite wait can never be
 * misread as an infinite one.
 */
uint32_t agx_d3dkmt_timeout_to_ms(int64_t abs_timeout_nsec, int64_t now_nsec);

/*
 * D3DKMTWaitForSynchronizationObjectFromCpu reports only that the wait was
 * satisfied, never which object satisfied it, while DRM's wait reports
 * `first_signaled`. Recompute it by re-reading the fence values -- free, given
 * CONTRACT.md SS6.3's CPU-visible fence storage. Returns the index of the
 * first object whose current value has reached its wait point, or UINT32_MAX.
 */
uint32_t agx_d3dkmt_first_signaled(const uint64_t *current,
                                   const uint64_t *wanted, uint32_t count);

enum agx_d3dkmt_cpu_wait_state {
   AGX_D3DKMT_CPU_WAIT_INVALID = -1,
   AGX_D3DKMT_CPU_WAIT_PENDING = 0,
   AGX_D3DKMT_CPU_WAIT_SATISFIED = 1,
};

/*
 * Probe the actual CPU-visible monitored-fence storage for a wait condition.
 * This is deliberately stateless: a D3DKMT async wait has no cancellation
 * API, so finite waits poll the mappings instead of sharing/reusing an event
 * that dxgkrnl may still signal after a timeout.  `first_signaled` is written
 * only for a satisfied wait and may be NULL.
 */
enum agx_d3dkmt_cpu_wait_state agx_d3dkmt_cpu_wait_probe(
   const volatile uint64_t *const *current, const uint64_t *wanted,
   uint32_t count, bool wait_any, uint32_t *first_signaled);

/* -------------------------------------------------------------------------
 * Contract blob helpers.
 * ------------------------------------------------------------------------- */

/*
 * Validate a KMTQAITYPE_UMDRIVERPRIVATE reply as a struct
 * agxw_adapter_identity this port understands, and seed `policy` from it.
 * Returns AGX_D3DKMT_OK, or AGX_D3DKMT_ERR_INVAL for a blob that is not ours
 * (a foreign vendor's adapter) or is a contract version we did not compile
 * against. Nothing is written on failure.
 *
 * This is the whole of adapter recognition: CONTRACT.md SS2.3 is explicit that
 * VendorId/DeviceId are not reliable on an ACPI-enumerated adapter with no PCI
 * config space, so the identity blob is the only supported discriminator.
 */
int agx_d3dkmt_parse_identity(const void *blob, uint32_t blob_size,
                              struct agx_d3dkmt_policy *policy,
                              struct agxw_adapter_identity *out);

/*
 * The GET_PARAMS reply must describe the adapter the identity named: the same
 * chip, generation, variant and revision. A mismatch means the two queries
 * were answered from different state, so the adapter is refused.
 */
bool agx_d3dkmt_params_match_identity(const struct agxw_adapter_identity *id,
                                      uint32_t chip_id, uint32_t generation,
                                      uint32_t variant, uint32_t revision);

/*
 * enum agx_bo_flags -> enum agxw_alloc_flags, for
 * D3DDDI_ALLOCATIONINFO2::pPrivateDriverData.
 *
 * Note what is NOT here: LOW_VA and EXEC. CONTRACT.md SS3.3 is right that they
 * are not allocation properties -- drm_asahi_gem_flags has exactly WRITEBACK
 * and VM_PRIVATE (kmd_uapi.h:258-261), and Mesa's LOW_VA/EXEC never reach the
 * Linux kernel either. They are handled at bind time; see policy.usc_base.
 */
uint32_t agx_d3dkmt_agxw_alloc_flags(uint32_t agx_bo_flags);

/* CPU-authored executable storage is persistent-mapped on Windows.  Give it
 * a cacheable mapping so D3DKMTInvalidateCache can establish the required
 * CPU-write -> GPU-read ownership transition. */
uint32_t agx_d3dkmt_cpu_visible_flags(uint32_t agx_bo_flags);

/* enum agx_bo_flags -> D3DKMT_CREATEALLOCATIONFLAGS. */
uint32_t agx_d3dkmt_create_flags(uint32_t agx_bo_flags);

uint32_t agx_d3dkmt_create_flags_external(
   uint32_t agx_bo_flags,
   enum agx_d3dkmt_external_memory_type external_type);

/* Insert one GPU range into a sorted, overlap-free vector, coalescing
 * overlap and adjacency.  This is shared by the Windows winsys and host ABI
 * tests so a range-count overflow fails before SubmitCommand. */
int agx_d3dkmt_read_range_add(struct agxw_submit_read_range *ranges,
                              uint32_t *count, uint32_t capacity,
                              uint64_t gpu_va, uint64_t length);

/* agx_d3dkmt_read_range_add against the adapter's layout; the function above
 * is this with the G14 layout. */
int agx_d3dkmt_read_range_add_layout(const struct agxw_va_layout *layout,
                                     struct agxw_submit_read_range *ranges,
                                     uint32_t *count, uint32_t capacity,
                                     uint64_t gpu_va, uint64_t length);

/* Which BOs a submit's read list names. Version 3 (and every kernel without
 * the primary-write contract): the staging DMA BO, every CPU-mapped BO and
 * every shared or shareable BO -- the complete coherency declaration.
 * Version 6 (primary_write_contract): shared and shareable BOs only. On the
 * J813 path the kernel uses the v6 read list for standard primaries alone,
 * which are always shareable; declaring anything else costs page walks, the
 * 16,384-page vector cap and residency-change refusals, and buys nothing. */
bool agx_d3dkmt_read_set_names_staging(bool primary_write_contract);
bool agx_d3dkmt_read_set_names_bo(bool primary_write_contract, bool cpu_mapped,
                                  bool shared_or_shareable);

/* -------------------------------------------------------------------------
 * J813 (M5) VM reservations.
 *
 * D3DKMTMapGpuVirtualAddress maps only inside a reservation, so VM_CREATE
 * reserves every window Honeykrisp's M5 address layout binds
 * (agx_open_device(), agx_m5_va.h): the fixed zero and scratch pages, the
 * data window holding the main heap and its read-only alias, and the USC
 * window at shader_base. Each is widened to the 64 KiB reservation
 * granularity. The driver range VM_CREATE names [kernel_start, kernel_end)
 * and the layout's internal range are never reserved: a window touching
 * either is refused.
 *
 * A window the published layout does not contain is not reserved but listed
 * in `outside`, so the caller can say which binds will fail. The data and
 * USC windows must be reservable, or the plan fails.
 * ------------------------------------------------------------------------- */
#define AGX_D3DKMT_MAX_VM_RESERVATIONS 6u

struct agx_d3dkmt_vm_plan {
   struct agx_d3dkmt_va_range ranges[AGX_D3DKMT_MAX_VM_RESERVATIONS];
   uint32_t count;
   struct agx_d3dkmt_va_range outside[AGX_D3DKMT_MAX_VM_RESERVATIONS];
   uint32_t outside_count;
};

int agx_d3dkmt_plan_m5_vm(const struct agxw_va_layout *layout,
                          uint64_t vm_start, uint64_t vm_end,
                          uint64_t vm_kernel_min_size, uint64_t shader_base,
                          uint64_t kernel_start, uint64_t kernel_end,
                          struct agx_d3dkmt_vm_plan *plan);
int agx_d3dkmt_plan_native_agx3_vm_ex(const struct agxw_va_layout *layout,
                                      uint64_t vm_start, uint64_t vm_end,
                                      uint64_t shader_base,
                                      uint64_t shader_size,
                                      bool reserve_t8122_holes,
                                      uint64_t kernel_start,
                                      uint64_t kernel_end,
                                      struct agx_d3dkmt_vm_plan *plan);

int agx_d3dkmt_plan_native_agx3_vm(const struct agxw_va_layout *layout,
                                   uint64_t vm_start, uint64_t vm_end,
                                   uint64_t shader_base, uint64_t kernel_start,
                                   uint64_t kernel_end,
                                   struct agx_d3dkmt_vm_plan *plan);
static inline int
agx_d3dkmt_plan_g15c_vm(const struct agxw_va_layout *layout,
                        uint64_t vm_start, uint64_t vm_end,
                        uint64_t shader_base, uint64_t kernel_start,
                        uint64_t kernel_end,
                        struct agx_d3dkmt_vm_plan *plan)
{
   return agx_d3dkmt_plan_native_agx3_vm(layout, vm_start, vm_end, shader_base,
                                         kernel_start, kernel_end, plan);
}

/* -------------------------------------------------------------------------
 * Imported allocation geometry.
 *
 * The 32-byte allocation blob an opener receives from D3DKMTOpenResource is
 * the one the SHARER's user-mode driver wrote at CreateAllocation time. Its
 * `size` is a claim by another process, not a fact about the allocation, so
 * it must never size this process's BO, CPU lock range or GPU VA range on its
 * own. The size an import may use is decided against geometry the KMD
 * reports for the allocation it actually created.
 *
 * The KMD reports it through one escape, issued on the importing device for
 * an allocation handle that device has opened:
 *
 *    op      = AGX_D3DKMT_ESC_QUERY_ALLOCATION (4)
 *    payload = struct agx_d3dkmt_allocation_info (32 bytes)
 *
 * AppleAgxWddm's contract (agxw_contract.h) does not define this escape yet.
 * Until it does, its escape validator refuses op 4 and every external import
 * fails closed. Builds up to and including p2 (vulkan_asahi.dll 6d315a6c)
 * sent it as op 3, which is AGX_D3DKMT_ESC_VM_STATUS below; the KMD's
 * exact payload size (32 here, 16 there) refuses those queries, so an old
 * DLL's imports still fail closed. The KMD side must:
 *   - resolve `allocation` with DxgkCbAcquireHandleData(DXGK_HANDLE_ALLOCATION)
 *     in the calling process and refuse a handle it cannot resolve;
 *   - echo `allocation`, and return the allocation plan's `flags`,
 *     `requested_size` and `allocation_size` (the value it reported as
 *     DXGK_ALLOCATIONINFO::Size).
 * ------------------------------------------------------------------------- */
#define AGX_D3DKMT_ESC_QUERY_ALLOCATION     4u
#define AGX_D3DKMT_ALLOCATION_INFO_VERSION  1u

struct agx_d3dkmt_allocation_info {
   uint32_t version;         /* in:  AGX_D3DKMT_ALLOCATION_INFO_VERSION */
   uint32_t struct_size;     /* in:  sizeof(struct agx_d3dkmt_allocation_info) */
   uint32_t allocation;      /* in:  D3DKMT allocation handle; out: echoed */
   uint32_t flags;           /* out: enum agxw_alloc_flags of the KMD plan */
   uint64_t requested_size;  /* out: bytes the creating blob asked for */
   uint64_t allocation_size; /* out: bytes the KMD allocated (64 KiB units) */
};

#ifdef __cplusplus
static_assert(sizeof(struct agx_d3dkmt_allocation_info) == 32,
              "allocation info payload width");
#else
_Static_assert(sizeof(struct agx_d3dkmt_allocation_info) == 32,
               "allocation info payload width");
#endif

/* -------------------------------------------------------------------------
 * VM status. KMD side: AppleAgxWddm codex/j813-unified-fences (2026-11-17)
 * defines AGXW_ESC_VM_STATUS (3), struct agxw_escape_vm_status (16 bytes,
 * AGXW_VM_STATUS_SIZE) and sets AGXW_G17_FEATURE_VM_STATUS in the G17
 * features word. Older AppleAgxWddm trees define neither; the asserts below
 * check the two layouts only when the contract header carries them.
 *
 * A G17 submit the KMD refuses inside its DDI still lets dxgkrnl retire the
 * packet and run the signal queued behind it, so the application's fence
 * signals for work that never ran. The KMD side to come stores the refusal
 * as a sticky per-device error and reports it through one escape, issued on
 * the device (Escape.hDevice):
 *
 *    op      = AGX_D3DKMT_ESC_VM_STATUS (3)       -- AGXW_ESC_VM_STATUS
 *    payload = struct agx_d3dkmt_vm_status (16 bytes, drm_asahi_vm_status)
 *
 * and advertises it with AGX_D3DKMT_G17_FEATURE_VM_STATUS (bit 1) in the
 * GET_PARAMS features word -- AGXW_G17_FEATURE_VM_STATUS, which
 * core/agxw_g17_params.h already names for this bit. It equals
 * DRM_ASAHI_FEATURE_VM_STATUS, so the driver's existing consumer
 * (hk_check_status after every fence wait) asks GET_PARAMS group VM_STATUS,
 * which the winsys answers through this escape. Without the bit the winsys
 * publishes exactly the features it did before and refuses the query, so
 * the escape never reaches a KMD that does not know it.
 *
 * Op 3 is VM_STATUS alone from this build on. Up to p2 the pending
 * allocation query (above, now op 4) was op 3 too, with a 32-byte payload:
 * the KMD must keep requiring op 3's exact 16-byte payload so such a query
 * from an old DLL is refused rather than answered as a VM status.
 * ------------------------------------------------------------------------- */
#define AGX_D3DKMT_ESC_VM_STATUS            3u
#define AGX_D3DKMT_G17_FEATURE_VM_STATUS    (UINT64_C(1) << 1)
#define AGX_D3DKMT_G17_FEATURE_PER_COMMAND_INPUT_SYNCS (UINT64_C(1) << 10)
#define AGX_D3DKMT_G17_FEATURE_EXACT_PRIOR_BARRIERS (UINT64_C(1) << 12)
#define AGX_D3DKMT_G17_FEATURE_FEW_PRIMITIVES (UINT64_C(1) << 13)
#define AGX_D3DKMT_G17_FEATURE_FRAGMENT_BARRIERS (UINT64_C(1) << 14)
#define AGX_D3DKMT_G17_FEATURE_RENDER_RAY_QUERY (UINT64_C(1) << 15)
#define AGX_D3DKMT_G17_FEATURE_BOUNDED_AS_BUILD (UINT64_C(1) << 16)
#define AGX_D3DKMT_G17_FEATURE_RENDER_RESOURCES (UINT64_C(1) << 17)
#define AGX_D3DKMT_G17_FEATURE_RENDER_RESOURCES_V2 (UINT64_C(1) << 18)
#define AGX_D3DKMT_G17_FEATURE_COMPUTE_MATRIX (UINT64_C(1) << 20)
#define AGX_D3DKMT_G17_FEATURE_TASK_MESH_STORAGE (UINT64_C(1) << 21)
#define AGX_D3DKMT_G17_FEATURE_RENDER_SHADER_WRITES (UINT64_C(1) << 22)
#define AGX_D3DKMT_G17_FEATURE_M5_DEPTH_MSAA_COMPRESSION (UINT64_C(1) << 23)
#define AGX_D3DKMT_G17_FEATURE_COMPUTE_STAGE_BARRIERS (UINT64_C(1) << 24)
#define AGX_D3DKMT_G17_FEATURE_RENDER_STAGE_PREFIXES (UINT64_C(1) << 25)
#define AGX_D3DKMT_G17_FEATURE_M5_STENCIL_MSAA_COMPRESSION (UINT64_C(1) << 26)
#define AGX_D3DKMT_G17_FEATURE_WHOLE_ATTACHMENT_RENDERS (UINT64_C(1) << 27)
#define AGX_D3DKMT_G17_FEATURE_COMPUTE_RESOURCES (UINT64_C(1) << 28)
#define AGX_D3DKMT_G17_FEATURE_COMPUTE_NO_QUERY_ACCESS (UINT64_C(1) << 30)
#define AGX_D3DKMT_G17_FEATURE_G18_GRAPHICS_SCRATCH (UINT64_C(1) << 31)
#define AGX_D3DKMT_G17_FEATURE_G18_NATIVE_TILE_SAMPLES (UINT64_C(1) << 32)
#define AGX_D3DKMT_G17_FEATURE_RENDER_STAGE_PREFIXES_V2 (UINT64_C(1) << 33)
#define AGX_D3DKMT_G17_FEATURE_COMPUTE_VISIBLE_COMPLETION (UINT64_C(1) << 34)
#define AGX_D3DKMT_G17_FEATURE_RENDER_MESH_OUTPUT (UINT64_C(1) << 38)
#define AGX_D3DKMT_G17_FEATURE_VDM_USC_INVALIDATE (UINT64_C(1) << 40)
#define AGX_D3DKMT_G17_FEATURE_ORDERED_FRAGMENT_BARRIERS (UINT64_C(1) << 44)
#define AGX_D3DKMT_G17_FEATURE_ORDERED_PARTIAL_RENDERS (UINT64_C(1) << 45)
#define AGX_D3DKMT_G17_FEATURE_TILE_BUFFER_48K (UINT64_C(1) << 46)
#define AGX_D3DKMT_G17_FEATURE_COMPUTE_TI_SPILL_LAUNCH (UINT64_C(1) << 47)
#define AGX_D3DKMT_G17_FEATURE_SUBMIT_REFUSAL_UNTOUCHED (UINT64_C(1) << 48)
#define AGX_D3DKMT_G17_FEATURE_M5_MSAA_8X (UINT64_C(1) << 50)
#define AGX_D3DKMT_G17_FEATURE_SCHEDULED_VERTEX_SCRATCH (UINT64_C(1) << 51)
#define AGX_D3DKMT_G17_FEATURE_G18_COMPUTE_RESOURCES (UINT64_C(1) << 52)
#define AGX_D3DKMT_G17_FEATURE_RETIRED_RENDER_STAMPS (UINT64_C(1) << 53)
#define AGX_D3DKMT_G17_FEATURE_G18_SAMPLE_LOCATIONS (UINT64_C(1) << 54)
#define AGX_D3DKMT_G17_FEATURE_G18_LAYERED_MSAA_48B (UINT64_C(1) << 55)
#define AGX_D3DKMT_G17_FEATURE_G18_PARTIAL_DEPTH_STORE (UINT64_C(1) << 56)
#define AGX_D3DKMT_G17_FEATURE_RAY_QUERY_RESOURCES (UINT64_C(1) << 57)
#define AGX_D3DKMT_G17_FEATURE_ZLS_DEPTH_ONLY (UINT64_C(1) << 58)
#define AGX_D3DKMT_G17_FEATURE_SPLIT_EMPTY_TILES (UINT64_C(1) << 59)
#define AGX_D3DKMT_G17_FEATURE_G18_GRAPHICS_SCRATCH_WIDE (UINT64_C(1) << 60)
#define AGX_D3DKMT_G17_FEATURE_GPU_TIMESTAMPS_PUBLISHED (UINT64_C(1) << 63)
#define AGX_D3DKMT_G17_SUPPORTED_FEATURES                                      \
   (AGX_D3DKMT_G17_FEATURE_VM_STATUS |                                         \
    AGX_D3DKMT_G17_FEATURE_PER_COMMAND_INPUT_SYNCS |                           \
    AGX_D3DKMT_G17_FEATURE_EXACT_PRIOR_BARRIERS |                              \
    AGX_D3DKMT_G17_FEATURE_FEW_PRIMITIVES |                                    \
    AGX_D3DKMT_G17_FEATURE_FRAGMENT_BARRIERS |                                 \
    AGX_D3DKMT_G17_FEATURE_RENDER_RAY_QUERY |                                  \
    AGX_D3DKMT_G17_FEATURE_BOUNDED_AS_BUILD |                                  \
    AGX_D3DKMT_G17_FEATURE_RENDER_RESOURCES |                                  \
    AGX_D3DKMT_G17_FEATURE_RENDER_RESOURCES_V2 |                               \
    AGX_D3DKMT_G17_FEATURE_COMPUTE_MATRIX |                                    \
    AGX_D3DKMT_G17_FEATURE_TASK_MESH_STORAGE |                                 \
    AGX_D3DKMT_G17_FEATURE_RENDER_SHADER_WRITES |                              \
    AGX_D3DKMT_G17_FEATURE_M5_DEPTH_MSAA_COMPRESSION |                         \
    AGX_D3DKMT_G17_FEATURE_COMPUTE_STAGE_BARRIERS |                            \
    AGX_D3DKMT_G17_FEATURE_RENDER_STAGE_PREFIXES |                             \
    AGX_D3DKMT_G17_FEATURE_M5_STENCIL_MSAA_COMPRESSION |                       \
    AGX_D3DKMT_G17_FEATURE_WHOLE_ATTACHMENT_RENDERS |                          \
    AGX_D3DKMT_G17_FEATURE_COMPUTE_RESOURCES |                                 \
    AGX_D3DKMT_G17_FEATURE_COMPUTE_NO_QUERY_ACCESS |                           \
    AGX_D3DKMT_G17_FEATURE_G18_GRAPHICS_SCRATCH |                              \
    AGX_D3DKMT_G17_FEATURE_G18_NATIVE_TILE_SAMPLES |                           \
    AGX_D3DKMT_G17_FEATURE_RENDER_STAGE_PREFIXES_V2 |                          \
    AGX_D3DKMT_G17_FEATURE_COMPUTE_VISIBLE_COMPLETION |                        \
    AGX_D3DKMT_G17_FEATURE_RENDER_MESH_OUTPUT |                                \
    AGX_D3DKMT_G17_FEATURE_VDM_USC_INVALIDATE |                                \
    AGX_D3DKMT_G17_FEATURE_ORDERED_FRAGMENT_BARRIERS |                         \
    AGX_D3DKMT_G17_FEATURE_ORDERED_PARTIAL_RENDERS |                           \
    AGX_D3DKMT_G17_FEATURE_TILE_BUFFER_48K |                                   \
    AGX_D3DKMT_G17_FEATURE_COMPUTE_TI_SPILL_LAUNCH |                           \
    AGX_D3DKMT_G17_FEATURE_SUBMIT_REFUSAL_UNTOUCHED |                          \
    AGX_D3DKMT_G17_FEATURE_M5_MSAA_8X |                                        \
    AGX_D3DKMT_G17_FEATURE_SCHEDULED_VERTEX_SCRATCH |                          \
    AGX_D3DKMT_G17_FEATURE_G18_COMPUTE_RESOURCES |                             \
    AGX_D3DKMT_G17_FEATURE_RETIRED_RENDER_STAMPS |                             \
    AGX_D3DKMT_G17_FEATURE_G18_SAMPLE_LOCATIONS |                              \
    AGX_D3DKMT_G17_FEATURE_G18_LAYERED_MSAA_48B |                              \
    AGX_D3DKMT_G17_FEATURE_G18_PARTIAL_DEPTH_STORE |                           \
    AGX_D3DKMT_G17_FEATURE_RAY_QUERY_RESOURCES |                               \
    AGX_D3DKMT_G17_FEATURE_ZLS_DEPTH_ONLY |                                    \
    AGX_D3DKMT_G17_FEATURE_SPLIT_EMPTY_TILES |                                 \
    AGX_D3DKMT_G17_FEATURE_G18_GRAPHICS_SCRATCH_WIDE |                         \
    AGX_D3DKMT_G17_FEATURE_GPU_TIMESTAMPS_PUBLISHED)
/* DRM_ASAHI_PARAM_GROUP_VM_STATUS (agx_device_d3dkmt.c static_asserts it). */
#define AGX_D3DKMT_PARAM_GROUP_VM_STATUS    1u

struct agx_d3dkmt_vm_status {
   uint32_t vm_id; /* in: the VM asked about; out: as the KMD returns it */
   uint32_t flags; /* MBZ */
   int32_t error;  /* out: 0, or the device's sticky error (negative errno) */
   uint32_t pad;   /* MBZ */
};

struct agx_d3dkmt_vm_status_escape {
   struct agxw_escape_header hdr;
   struct agx_d3dkmt_vm_status status;
};

#ifdef __cplusplus
static_assert(sizeof(struct agx_d3dkmt_vm_status) == 16, "VM status payload");
static_assert(sizeof(struct agx_d3dkmt_vm_status) !=
                 sizeof(struct agx_d3dkmt_allocation_info),
              "p2 sent both as op 3: payload sizes must differ");
static_assert(AGX_D3DKMT_ESC_VM_STATUS != AGX_D3DKMT_ESC_QUERY_ALLOCATION,
              "distinct escape ops");
#else
_Static_assert(sizeof(struct agx_d3dkmt_vm_status) == 16, "VM status payload");
_Static_assert(sizeof(struct agx_d3dkmt_vm_status) !=
                  sizeof(struct agx_d3dkmt_allocation_info),
               "p2 sent both as op 3: payload sizes must differ");
_Static_assert(AGX_D3DKMT_ESC_VM_STATUS != AGX_D3DKMT_ESC_QUERY_ALLOCATION,
               "distinct escape ops");
#endif

#ifdef AGXW_VM_STATUS_SIZE
/* The KMD's contract (agxw_contract.h) carries VM_STATUS: one wire format. */
#ifdef __cplusplus
static_assert(AGX_D3DKMT_ESC_VM_STATUS == AGXW_ESC_VM_STATUS, "VM_STATUS op");
static_assert(sizeof(struct agx_d3dkmt_vm_status) == AGXW_VM_STATUS_SIZE &&
                 sizeof(struct agxw_escape_vm_status) == AGXW_VM_STATUS_SIZE,
              "VM_STATUS payload size");
static_assert(offsetof(struct agx_d3dkmt_vm_status, vm_id) ==
                    offsetof(struct agxw_escape_vm_status, vm_id) &&
                 offsetof(struct agx_d3dkmt_vm_status, flags) ==
                    offsetof(struct agxw_escape_vm_status, flags) &&
                 offsetof(struct agx_d3dkmt_vm_status, error) ==
                    offsetof(struct agxw_escape_vm_status, error) &&
                 offsetof(struct agx_d3dkmt_vm_status, pad) ==
                    offsetof(struct agxw_escape_vm_status, pad),
              "VM_STATUS payload layout");
#else
_Static_assert(AGX_D3DKMT_ESC_VM_STATUS == AGXW_ESC_VM_STATUS, "VM_STATUS op");
_Static_assert(sizeof(struct agx_d3dkmt_vm_status) == AGXW_VM_STATUS_SIZE &&
                  sizeof(struct agxw_escape_vm_status) == AGXW_VM_STATUS_SIZE,
               "VM_STATUS payload size");
_Static_assert(offsetof(struct agx_d3dkmt_vm_status, vm_id) ==
                     offsetof(struct agxw_escape_vm_status, vm_id) &&
                  offsetof(struct agx_d3dkmt_vm_status, flags) ==
                     offsetof(struct agxw_escape_vm_status, flags) &&
                  offsetof(struct agx_d3dkmt_vm_status, error) ==
                     offsetof(struct agxw_escape_vm_status, error) &&
                  offsetof(struct agx_d3dkmt_vm_status, pad) ==
                     offsetof(struct agxw_escape_vm_status, pad),
               "VM_STATUS payload layout");
#endif
#endif

/* The GET_PARAMS features word the winsys publishes for the KMD's: the bits
 * in AGX_D3DKMT_SUPPORTED_FEATURES, plus VM_STATUS and AGX3 features when a
 * 42-bit unified KMD advertises them. Every other bit is dropped. */
uint64_t agx_d3dkmt_published_features(uint64_t kmd_features, bool unified_42bit);

/* Zero the escape and set its header and vm_id. */
void agx_d3dkmt_vm_status_escape_init(struct agx_d3dkmt_vm_status_escape *esc,
                                      uint32_t vm_id);

/* Issue `size` bytes at `blob` as an escape on the winsys device. Returns 0
 * when the thunk succeeded, else a negative errno. */
typedef int (*agx_d3dkmt_escape_fn)(void *ctx, void *blob, uint32_t size);

/*
 * DRM_IOCTL_ASAHI_GET_PARAMS for `group` with a `size`-byte reply at
 * `pointer` (a struct drm_asahi_vm_status). Only group VM_STATUS, only when
 * `published_features` carries AGX_D3DKMT_G17_FEATURE_VM_STATUS, only a
 * 16-byte reply: otherwise AGX_D3DKMT_ERR_INVAL without any escape. Issues
 * one VM_STATUS escape through `escape`; returns AGX_D3DKMT_OK with the
 * reply copied out, the escape's negative errno, or the reply header's
 * nonzero status (a negative errno).
 */
int agx_d3dkmt_query_vm_status(uint64_t published_features, uint32_t group,
                               uint64_t size, void *pointer,
                               agx_d3dkmt_escape_fn escape, void *ctx);

/*
 * Size a resource-backed import (OPAQUE_WIN32 / OPAQUE_WIN32_KMT).
 *
 * `blob` is the opened allocation's private data; `kmd` is the KMD's reply
 * for `allocation`, or NULL when the KMD gave none. The one-allocation
 * resource shape is exact: the blob must restate the KMD's requested size and
 * flags byte for byte, the allocation must be shareable, and the native-page
 * aligned size must fit inside what the KMD allocated. On success *size_out
 * is that aligned size. Returns AGX_D3DKMT_ERR_INVAL for any mismatch or
 * missing reply; nothing is written on failure.
 */
int agx_d3dkmt_import_size(const struct agxw_alloc_private *blob,
                           const struct agx_d3dkmt_allocation_info *kmd,
                           uint32_t allocation, uint64_t *size_out);

/*
 * Size a borrowed local-allocation import, whose only size claim is the
 * importing application's allocationSize. Same KMD reply checks as above;
 * the aligned claim must fit inside the allocation.
 */
int agx_d3dkmt_borrowed_import_size(uint64_t claimed_size,
                                    const struct agx_d3dkmt_allocation_info *kmd,
                                    uint32_t allocation, uint64_t *size_out);

/* -------------------------------------------------------------------------
 * WDDM Video Node 1 (Video Decode) / Node 2 (Video Encode) utilization
 * bracket wire contract shared with AppleAgxWddm.
 *
 * Guarded against agxw_contract.h so that if the miniport contract header
 * also defines these constants/structs, both sides remain compile-time
 * verified with zero redefinition conflict.
 * ------------------------------------------------------------------------- */
#ifndef AGXW_NODE_VIDEO_DECODE
#define AGXW_NODE_VIDEO_DECODE 1u
#endif
#ifndef AGXW_NODE_VIDEO_ENCODE
#define AGXW_NODE_VIDEO_ENCODE 2u
#endif

#ifndef AGXW_VIDEO_DMA_MAGIC
#define AGXW_VIDEO_DMA_MAGIC    0x56444D41u /* 'VDMA' */
#define AGXW_VIDEO_DMA_VERSION  1u
#define AGXW_VIDEO_DMA_OP_BEGIN 1u

struct agxw_video_dma_private {
   uint32_t magic;
   uint32_t version;
   uint32_t op;
   uint32_t timeout_ms;
   uint64_t tag;
};

#ifndef AGXW_ESC_VIDEO_COMPLETE
#define AGXW_ESC_VIDEO_COMPLETE 7u
#endif

struct agxw_video_complete {
   uint32_t node_ordinal;
   uint32_t flags;
   uint64_t tag;
};
#endif /* AGXW_VIDEO_DMA_MAGIC */

struct agx_d3dkmt_video_complete_escape {
   struct agxw_escape_header hdr;
   struct agxw_video_complete body;
};

#ifdef __cplusplus
static_assert(sizeof(struct agxw_video_dma_private) == 24,
              "video dma private payload width");
static_assert(sizeof(struct agxw_video_complete) == 16,
              "video complete payload width");
static_assert(sizeof(struct agx_d3dkmt_video_complete_escape) == 40,
              "video complete escape total width");
#else
_Static_assert(sizeof(struct agxw_video_dma_private) == 24,
               "video dma private payload width");
_Static_assert(sizeof(struct agxw_video_complete) == 16,
               "video complete payload width");
_Static_assert(sizeof(struct agx_d3dkmt_video_complete_escape) == 40,
               "video complete escape total width");
#endif

/* -------------------------------------------------------------------------
 * Multi-adapter identity/LUID matching, Triton bridge probe ordering,
 * D3D11/D3D12 pre-device capability gating, and AppleAvd revision helpers.
 * ------------------------------------------------------------------------- */
enum agx_d3dkmt_bridge_arch {
   AGX_D3DKMT_BRIDGE_ARCH_ARM64 = 0,
   AGX_D3DKMT_BRIDGE_ARCH_ARM64EC = 1,
   AGX_D3DKMT_BRIDGE_ARCH_X86 = 2,
   AGX_D3DKMT_BRIDGE_ARCH_OTHER = 3,
};

/* Populate the ordered Triton bridge DLL probe list (4 entries): base module
 * first (preserving single-DLL Triton installs), followed by the active
 * architecture's suffixed DLL before cross-arch fallbacks. */
size_t agx_d3dkmt_bridge_module_names(enum agx_d3dkmt_bridge_arch arch,
                                      const char *base_module,
                                      const char *out_names[4]);

struct agx_d3dkmt_pdev_candidate {
   bool is_d3dkmt;
   bool has_luid;
   struct agx_kmt_luid luid;
   uint32_t chip_id;
   uint32_t gpu_generation;
   uint32_t gpu_variant;
   uint32_t gpu_revision;
};

bool agx_d3dkmt_adapter_identity_matches(
   const struct agx_d3dkmt_adapter_desc *cand, uint32_t chip_id,
   uint32_t gpu_generation, uint32_t gpu_variant, uint32_t gpu_revision);

/* Resolve the adapter LUID when exactly one enumerated Apple AGX render
 * adapter matches the validated identity tuple. Returns false when zero or
 * multiple adapters match (never guesses an ambiguous LUID). */
bool agx_d3dkmt_resolve_unique_adapter_luid(
   const struct agx_d3dkmt_adapter_desc *descs, uint32_t count,
   uint32_t chip_id, uint32_t gpu_generation, uint32_t gpu_variant,
   uint32_t gpu_revision, struct agx_kmt_luid *luid_out);

/* Match an enumerated D3DKMT adapter by exact LUID when has_luid is true and
 * by full identity tuple when has_identity is true (requiring both when both
 * are present). Admits any non-NULL candidate when neither is present. */
bool agx_d3dkmt_adapter_matches_luid_or_identity(
   const struct agx_d3dkmt_adapter_desc *cand, bool has_luid,
   struct agx_kmt_luid luid, bool has_identity, uint32_t chip_id,
   uint32_t gpu_generation, uint32_t gpu_variant, uint32_t gpu_revision);

/* Select matching physical device index in [0, count), or -1 if none matches.
 * When has_luid is true, requires exact LUID match (plus full identity tuple
 * match when has_identity is also true), preferring is_d3dkmt candidates and
 * failing closed (-1) if none matches. When has_luid is false and has_identity
 * is true, requires full (chip_id, gpu_generation, gpu_variant, gpu_revision)
 * match, preferring is_d3dkmt candidates, and fails closed (-1) if none
 * matches. When neither is true, prefers the first is_d3dkmt candidate and
 * falls back to index 0. */
int agx_d3dkmt_select_pdev_luid(const struct agx_d3dkmt_pdev_candidate *cands,
                                uint32_t count, bool has_luid,
                                struct agx_kmt_luid luid, bool has_identity,
                                uint32_t chip_id, uint32_t gpu_generation,
                                uint32_t gpu_variant, uint32_t gpu_revision);

int agx_d3dkmt_select_pdev(const struct agx_d3dkmt_pdev_candidate *cands,
                           uint32_t count, bool has_identity,
                           uint32_t chip_id, uint32_t gpu_generation,
                           uint32_t gpu_variant, uint32_t gpu_revision);

/* Per-generation D3D11 MaxGPUVirtualAddressBitsPerResource: 39 on 42-bit
 * AGX3+ (G15..G18), 36 on 39-bit AGX2 (G13/G14) or unknown identity. */
uint32_t agx_d3dkmt_d3d11_gpuva_bits(bool has_identity,
                                     uint32_t gpu_generation);

/* Honest pre-device D3D12 MeshShaderTier / RaytracingTier gating from adapter
 * UMDRIVERPRIVATE identity and KMD feature bits (never defaults unknown
 * identity to G15). */
bool agx_d3dkmt_d3d12_mesh_supported_pre_device(bool has_identity,
                                                uint32_t gpu_generation,
                                                uint32_t gpu_variant,
                                                uint64_t kmd_features);

bool agx_d3dkmt_d3d12_dxr_supported_pre_device(bool has_identity,
                                               bool env_enabled,
                                               uint32_t gpu_generation,
                                               uint32_t gpu_variant);

bool agx_d3dkmt_d3d12_dxr_supported_pre_device_ex(bool has_identity,
                                                  bool env_enabled,
                                                  uint32_t gpu_generation,
                                                  uint32_t gpu_variant,
                                                  uint64_t kmd_features);

/* Honest D3D12 ProgrammableSamplePositionsTier gating matching Honeykrisp's
 * hk_dev_has_sample_locations(): pre-G18 adapters (G13..G17) unconditionally
 * support Tier 1; G18+ requires AGX_D3DKMT_G17_FEATURE_G18_SAMPLE_LOCATIONS. */
bool agx_d3dkmt_d3d12_sample_positions_supported(bool has_identity,
                                                 uint32_t gpu_generation,
                                                 uint64_t kmd_features);

/* AppleAvd hardware revision start-flag and readiness helpers matching
 * AppleAvdIoctl.h across pre-Rev4 (M1/M2) and Rev4+ (M3/M4/M5/M6) hardware. */
#define AGX_AVD_OP_EXEC_START_REV1 (1u << 8)
#define AGX_AVD_OP_EXEC_START_REV4 (1u << 9)
#define AGX_AVD_QUIRK_DIRECT_HOST  (1u << 6)

uint32_t agx_d3dkmt_avd_exec_start_flag(uint32_t hw_version);
bool agx_d3dkmt_avd_caps_ready(uint32_t ready, uint32_t qfw_active,
                               uint32_t quirks);

/* Minimum sizes for opting private CPU-mappable WDDM allocations into native
 * D3DKMT_CREATEALLOCATIONFLAGS.WriteWatch dirty-page tracking. Smaller BOs fit
 * trivially in v6 read_ranges without a GetWriteWatch syscall. */
#define AGX_D3DKMT_WW_MIN_WB_BYTES (UINT64_C(256) * 1024u)
#define AGX_D3DKMT_WW_MIN_WC_BYTES (UINT64_C(1024) * 1024u)

bool agx_d3dkmt_bo_wants_write_watch(
   uint64_t size, uint32_t agx_bo_flags,
   enum agx_d3dkmt_external_memory_type external_type);

/* Compute the v6 submit shadow-sweep flags for the exact overflow classes
 * observed while building read_ranges. Falls back to legacy all-inclusive
 * AGXW_SUBMIT_SYNC_EXPLICIT_CPU_SHADOWS when the KMD does not advertise
 * AGXW_IDENTITY_FEAT_GRANULAR_SHADOW_SYNC. */
uint32_t agx_d3dkmt_submit_sync_flags(bool granular_supported,
                                      bool overflow_explicit,
                                      bool overflow_wb, bool overflow_wc);

struct agx_d3dkmt_ww_span {
   uint64_t offset;
   uint64_t length;
};

/* Sort (when needed) and coalesce Win32 GetWriteWatch() page addresses into
 * sorted, disjoint, 16 KiB UAT-aligned spans clamped to [0, bo_size). Returns
 * the number of spans written (at most out_cap; if more spans exist, the tail
 * span is extended to cover remaining pages so no dirty page is ever lost). */
size_t agx_d3dkmt_coalesce_write_watch_pages(
   uintptr_t base, uint64_t bo_size, uint32_t granularity,
   void **addrs, size_t addr_count,
   struct agx_d3dkmt_ww_span *out_spans, size_t out_cap);

#ifdef __cplusplus
}
#endif
