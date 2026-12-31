/*
 * Copyright 2026 the Asahi Linux contributors
 * SPDX-License-Identifier: MIT
 */
#pragma once

/*
 * The Windows winsys backend for agx_device_ops_t, talking D3DKMT to a WDDM
 * miniport instead of DeviceIoControl to a private ioctl node.
 *
 * WHY: a private ioctl node (\\.\AGXKMD) and dxgkrnl are two kernel
 * interfaces to one GPU. That means two allocators, two GPU VA regimes and
 * two handle namespaces, so a Vulkan image and a D3D texture can never be the
 * same object, no primary can be shared, and DXGI interop is structurally
 * impossible. Vendor Vulkan ICDs on ordinary Windows go through D3DKMT for
 * exactly this reason -- it is what makes VK_KHR_external_memory_win32 and
 * D3D<->Vulkan interop work at all. This backend puts Honeykrisp behind the
 * same kernel interface a D3D UMD uses.
 *
 * LAYERING: everything here lives in src/aurora/lib, the layer Borealis and
 * the Gallium `aurora` driver share, and nothing in it is Vulkan-shaped. D3D
 * consumers (AuroraD3D11 over Gallium aurora and AuroraD3D12 over Borealis)
 * use the same entry points below.
 *
 * OPEN CONTRACT: opening is done HERE, keyed by adapter LUID, rather than
 * taking a pre-opened NT HANDLE from CreateFileW. The reasons are structural,
 * not stylistic:
 *
 *   - "opening" is now five D3DKMT calls plus a caps parse
 *     (EnumAdapters2 -> QueryAdapterInfo -> OpenAdapterFromLuid ->
 *     CreateDevice -> CreatePagingQueue -> ReserveGpuVirtualAddress), not one
 *     CreateFileW. Duplicating that in every consumer guarantees drift.
 *   - the LUID is the identifier a D3D consumer already has. DXGI hands
 *     IDXGIAdapter::GetDesc().AdapterLuid to the UMD, and the D3D10/11 UMD
 *     DDI is given its adapter by the runtime. Keying on LUID means the D3D
 *     path calls agx_d3dkmt_open_device() with an identifier it was given,
 *     while Honeykrisp -- which is handed nothing -- calls
 *     agx_d3dkmt_enumerate_adapters() first.
 *   - the LUID is also the identity Vulkan must report
 *     (VkPhysicalDeviceIDProperties::deviceLUID), which is what lets an
 *     application match a VkPhysicalDevice to a D3D device. A raw NT file
 *     handle carries no such identity.
 */

#include <stdbool.h>
#include <stdint.h>

#include "agx_d3dkmt.h"
#include "agx_d3dkmt_core.h"
#include "agx_device.h"

struct util_sync_provider;

/*
 * Fill `out` with the LUIDs of every WDDM adapter whose
 * KMTQAITYPE_UMDRIVERPRIVATE caps blob identifies it as an AGX GPU this
 * winsys understands. Writes at most `capacity` entries; *count always
 * receives the number found (which may exceed `capacity`). Returns false only
 * if D3DKMT itself is unavailable -- "no AGX adapter present" is a successful
 * enumeration of zero.
 */
bool agx_d3dkmt_enumerate_adapters(struct agx_kmt_luid *out, uint32_t capacity,
                                   uint32_t *count);

/*
 * Extended adapter enumeration returning both the adapter LUID and its
 * validated KMD UMDRIVERPRIVATE identity (chip_id, gpu_generation,
 * gpu_variant, gpu_revision, features) so multi-adapter UMD callers can match
 * the exact runtime adapter without assuming index 0.
 */
bool agx_d3dkmt_enumerate_adapters_ex(struct agx_d3dkmt_adapter_desc *out,
                                      uint32_t capacity, uint32_t *count);

bool agx_d3dkmt_adapter_identity_matches(
   const struct agx_d3dkmt_adapter_desc *cand, uint32_t chip_id,
   uint32_t gpu_generation, uint32_t gpu_variant, uint32_t gpu_revision);

uint32_t agx_d3dkmt_d3d11_gpuva_bits(bool has_identity,
                                     uint32_t gpu_generation);

/*
 * Open `luid` and install the D3DKMT ops on `dev`. Mirrors
 * agx_virtio_open_device()'s contract: on success the caller runs
 * agx_open_device(memctx, dev) next for the backend-agnostic bring-up
 * (GET_PARAMS, VM_CREATE, zero/scratch/printf BOs, ...).
 */
bool agx_d3dkmt_open_device(struct agx_device *dev,
                            const struct agx_kmt_luid *luid);

/*
 * Open `luid` directly on an in-process D3D11 runtime device (rt_bridge points
 * to an AuroraGpuBridge struct, or NULL to fall back to agx_d3dkmt_open_device).
 */
bool agx_d3dkmt_open_device_rt(struct agx_device *dev,
                               const struct agx_kmt_luid *luid,
                               const void *rt_bridge);

/*
 * Tear down what agx_d3dkmt_open_device() built. Call AFTER
 * agx_close_device(), which still owns the BO cache and VMA heaps.
 */
void agx_d3dkmt_close_device(struct agx_device *dev);

/* The adapter LUID `dev` was opened from, for VkPhysicalDeviceIDProperties
 * and for matching against a D3D adapter. */
struct agx_kmt_luid agx_d3dkmt_device_luid(const struct agx_device *dev);

/* Resource-backed external memory. `handle` is an owning NT HANDLE for
 * OPAQUE_WIN32 and the zero-extended, non-owning hGlobalShare identifier for
 * OPAQUE_WIN32_KMT. Import never closes either kind. Export returns a fresh
 * owning NT HANDLE for OPAQUE_WIN32 and the retained identifier for KMT. */
struct agx_bo *agx_d3dkmt_bo_create_external(
   struct agx_device *dev, size_t size, unsigned align,
   enum agx_bo_flags flags,
   enum agx_d3dkmt_external_memory_type external_type, const char *label);

struct agx_bo *agx_d3dkmt_bo_import_external(
   struct agx_device *dev, uintptr_t handle,
   enum agx_d3dkmt_external_memory_type external_type, const char *label);

/* Same-process import of a runtime-owned allocation. The returned BO owns
 * only its GPUVA binding and wrapper; allocation destruction remains with the
 * D3D runtime that created `allocation`. */
struct agx_bo *agx_d3dkmt_bo_import_local(
   struct agx_device *dev, agx_kmt_handle allocation, size_t size,
   const char *label);

/* Fast path for same-process import when the caller just created the
 * allocation via pfnAllocateCb and already knows its exact size and KMD
 * allocation flags, skipping the redundant D3DKMTEscape(QUERY_ALLOCATION). */
struct agx_bo *agx_d3dkmt_bo_import_local_known(
   struct agx_device *dev, agx_kmt_handle allocation, size_t size,
   uint32_t kmd_flags, const char *label);

int agx_d3dkmt_bo_export_external(
   struct agx_device *dev, struct agx_bo *bo,
   enum agx_d3dkmt_external_memory_type external_type, uintptr_t *handle);

/*
 * The Windows util_sync_provider, backed by D3DKMT monitored fences.
 *
 * Built from `dev` rather than from a bare handle because it MUST share the
 * syncobj table with the winsys: drm_asahi_submit carries syncobj handles, so
 * submit() has to be able to resolve the same handles this provider mints.
 * The provider does not own `dev` and must be finalized before
 * agx_d3dkmt_close_device().
 */
struct util_sync_provider *util_sync_provider_d3dkmt(struct agx_device *dev);

/* Windows-only query flag for internal progress/reap polls (hk_queue_query_done,
 * pack-ring/cmd-pending reaping): read the already-retired GPU monitored fence
 * without forcing a Wave C deferred-submit flush on every submission. */
#define AGX_D3DKMT_SYNCOBJ_QUERY_NO_FLUSH (1u << 31)

/* Windows-only wait flag for internal non-blocking retirement polls
 * (agx_cleanup_batches, agx_poll_batch): probe already-retired monitored fences
 * without flushing pending Wave C deferred submits. */
#define AGX_D3DKMT_SYNCOBJ_WAIT_NO_FLUSH (1u << 31)

/* Query the per-context monitored fence for the most recent submit on
 * `queue_id`. Returns true if GPU work is still in flight (CPU VA < value)
 * so callers (e.g. DXGI Present on a separate context) can queue an async
 * GPU-to-GPU WaitForSynchronizationObjectFromGpu instead of stalling the CPU. */
bool agx_d3dkmt_queue_last_fence(struct agx_device *dev, uint32_t queue_id,
                                 agx_kmt_handle *out_sync,
                                 uint64_t *out_value);

/* Keeps a present on another context ahead of the frame drawn after it.
 *
 * Windows gives a node two packets at a time and turns to no other context while
 * it is full. A present waits for its frame's drawing; the moment that is done,
 * the drawing context can put the next frame's second packet on the node, and
 * the present stays behind until a packet of that frame is through. The program
 * then learns of two finished frames at once.
 *
 *    presenting:   wait for the drawing | present | signal this fence
 *    drawing:      first packet of the next frame | wait for this fence | rest
 *
 * The first packet can still queue up behind the frame before it, so the GPU
 * gets no pause.
 *
 * The signal has to be behind the present. It releases the drawing context, and
 * Windows goes there at once, before whatever is still in the queue it comes
 * from. So this is only for presents that never wait in their queue themselves,
 * not for a flip that waits for the display.
 *
 * agx_d3dkmt_present_fence() returns the fence and the value to signal, or
 * false without a queue. After that signal was queued, and only then,
 * agx_d3dkmt_present_signalled() has the queue wait for it. */
bool agx_d3dkmt_present_fence(struct agx_device *dev, uint32_t queue_id,
                              agx_kmt_handle *out_sync, uint64_t *out_value);
void agx_d3dkmt_present_signalled(struct agx_device *dev, uint32_t queue_id,
                                  uint64_t value);

/* Flush any deferred coalesced commands queued on `queue_id` (or all queues
 * when `queue_id == 0`) down to KMD as a single multi-command submission. */
int agx_d3dkmt_flush_queue(struct agx_device *dev, uint32_t queue_id);

/* Non-blocking empty-submit wait-and-signal bridge. Advances output targets
 * synchronously and offloads waiting on already-submitted same-queue fences
 * plus CPU-signaling outputs to a background worker thread. Returns 0 if
 * accepted (or completed inline), -1 if caller must fall back to sync wait. */
int agx_d3dkmt_async_empty_submit(
   struct agx_device *dev, uint32_t queue_id, uint32_t queue_syncobj,
   uint64_t queue_point, const uint32_t *wait_handles,
   const uint64_t *wait_points, uint32_t wait_count,
   const uint32_t *sig_handles, const uint64_t *sig_points,
   uint32_t sig_count);

/* Wait until all in-flight async empty-submit signals have been published. */
void agx_d3dkmt_async_empty_drain(struct agx_device *dev);

/* Query (and optionally NT-handle export) the shared monitored fence for
 * `queue_id` covering `queue_syncobj`/`queue_point` and `wait_handles` so a
 * D3D11/DXGI WSI presenter can GPU-wait via ID3D11DeviceContext4::Wait instead
 * of stalling the presentation worker on WaitForFences. Returns true when
 * `*out_wait_val` on `*out_fence_id` strictly covers all producer work
 * (`*out_wait_val == 0` means already complete on GPU). */
bool agx_d3dkmt_queue_present_sync(
   struct agx_device *dev, uint32_t queue_id, uint32_t queue_syncobj,
   uint64_t queue_point, const uint32_t *wait_handles,
   const uint64_t *wait_points, uint32_t wait_count,
   uint64_t *out_fence_id, uint64_t *out_wait_val,
   uintptr_t *out_nt_handle);

/* Deferred residency, off by default. When on, a new allocation's
 * MakeResident and its VA MAP are not waited for on the CPU: the next submit
 * makes its context wait for the paging and VA fences on the GPU, and the
 * first CPU map waits for the paging fence. AGX_D3DKMT_SYNC_RESIDENCY=1 in
 * the environment keeps the CPU waits regardless. No-op for other winsys. */
void agx_d3dkmt_set_async_residency(struct agx_device *dev, bool enable);

/* Cross-DLL process-shared coordination for D3DKMT GPU VA root (shared TTBR0
 * when AuroraD3D11.dll, AuroraD3D12_*.dll, and vulkan_asahi.dll coexist in
 * one process). */
enum agx_d3dkmt_proc_bootstrap_state {
   /* Sole process-wide claimant: caller binds its own BO and calls commit(). */
   AGX_D3DKMT_PROC_BOOT_BIND_CALLER = 0,
   /* Process-shared holder (or surviving peer on fallback) owns the live
    * TTBR0 PTE: caller must not overwrite it with its own BO. */
   AGX_D3DKMT_PROC_BOOT_HELD = 1,
};

enum agx_d3dkmt_proc_bootstrap_release_state {
   /* Another DLL/claimant in this process still references the alias. */
   AGX_D3DKMT_PROC_BOOT_RELEASE_STILL_HELD = 0,
   /* Last claimant released and the process-shared holder already unbound and
    * destroyed its backing. */
   AGX_D3DKMT_PROC_BOOT_RELEASE_UNBOUND_BY_HOLDER = 1,
   /* Last claimant released a single-DLL caller-owned mapping: caller must
    * unbind the fixed VA before destroying its BO. */
   AGX_D3DKMT_PROC_BOOT_RELEASE_CALLER_UNBIND = 2,
};

uint64_t agx_d3dkmt_device_vm_key(const struct agx_device *dev);
enum agx_d3dkmt_proc_bootstrap_state
agx_d3dkmt_proc_bootstrap_acquire(struct agx_device *dev, struct agx_bo *bo,
                                  uint64_t vm_key, uint64_t addr,
                                  uint64_t size, uint64_t bo_offset,
                                  uint32_t bind_flags);
void agx_d3dkmt_proc_bootstrap_commit(uint64_t vm_key, uint64_t addr,
                                      uint64_t size);
bool agx_d3dkmt_proc_bootstrap_is_holder_owned(uint64_t vm_key, uint64_t addr,
                                               uint64_t size);
enum agx_d3dkmt_proc_bootstrap_release_state
agx_d3dkmt_proc_bootstrap_release(uint64_t vm_key, uint64_t addr,
                                  uint64_t size);

/* Cooperative CPU-producer writeback BO dirty tracking (0x7ff8415a):
 * lets callers opt private WB staging BOs into flush-generation tracking so
 * clean staging BOs can be omitted from the KMD submit read-set. */
void agx_d3dkmt_bo_set_cpu_producer(struct agx_device *dev, struct agx_bo *bo,
                                    bool enable);
void agx_d3dkmt_bo_flush_cpu_producer(struct agx_device *dev,
                                      struct agx_bo *bo);

/* Toggle ambient per-submit CPU->GPU read-set inclusion on an externally
 * mapped local-import BO (e.g. D3D12 MapHeap/UnmapHeap via pfnLock2Cb).
 * When disabling after a CPU write, pass mark_dirty_once=true to schedule a
 * single non-explicit dirty-range sync on the next GPU submit. */
void agx_d3dkmt_bo_set_ambient_cpu_read(struct agx_device *dev,
                                        struct agx_bo *bo,
                                        bool enable,
                                        bool mark_dirty_once);

/* Toggle inclusion of a local-import BO in conservative_primaries GPU write
 * tracking (ws->cached_writable_cpu). Pass enable=false for CPU-upload-only
 * heaps (e.g. D3D12 UPLOAD) that are never written by the GPU. */
void agx_d3dkmt_bo_set_conservative_write(struct agx_device *dev,
                                          struct agx_bo *bo,
                                          bool enable);

/* Mark an AGX_BO_PRIMARY BO as reachable by shader reads (SAMPLED/STORAGE/
 * INPUT_ATTACHMENT image view or buffer binding) so precise v6 primary_reads
 * always keeps it pinned in KMD submit read_ranges while alive. */
void agx_d3dkmt_bo_mark_primary_shader_readable(struct agx_device *dev,
                                                struct agx_bo *bo);

extern const agx_device_ops_t agx_device_d3dkmt_ops;
