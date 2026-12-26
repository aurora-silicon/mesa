/*
 * Copyright 2026 The Mesa Authors
 * SPDX-License-Identifier: MIT
 */

/*
 * The D3DKMT winsys entry points, for Windows builds without that winsys (no
 * ntagx_kmd_uapi_core / ntagx_wddm_contract_core cross-file property, see
 * src/asahi/lib/meson.build). Enumeration finds no adapter, so no device of
 * this backend ever exists. agx_device.c, agx_va.c and hk still call the
 * runtime-device bridge helpers on every Windows device; with no bridge arena
 * registered each one takes the path the real implementation takes for a
 * device of another backend.
 */

#include <errno.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>

#include "agx_bridge_vma.h"
#include "agx_d3dkmt_bridge.h"
#include "agx_device.h"
#include "agx_device_d3dkmt.h"

const agx_device_ops_t agx_device_d3dkmt_ops = {0};

bool
agx_d3dkmt_enumerate_adapters(struct agx_kmt_luid *out, uint32_t capacity,
                              uint32_t *count)
{
   (void)out, (void)capacity;
   if (count)
      *count = 0;
   return false;
}

bool
agx_d3dkmt_enumerate_adapters_ex(struct agx_d3dkmt_adapter_desc *out,
                                 uint32_t capacity, uint32_t *count)
{
   (void)out, (void)capacity;
   if (count)
      *count = 0;
   return false;
}

bool
agx_d3dkmt_adapter_identity_matches(const struct agx_d3dkmt_adapter_desc *cand,
                                    uint32_t chip_id, uint32_t gpu_generation,
                                    uint32_t gpu_variant, uint32_t gpu_revision)
{
   (void)cand, (void)chip_id, (void)gpu_generation, (void)gpu_variant,
      (void)gpu_revision;
   return false;
}

uint32_t
agx_d3dkmt_d3d11_gpuva_bits(bool has_identity, uint32_t gpu_generation)
{
   return (has_identity && gpu_generation >= 15u) ? 39u : 36u;
}

bool
agx_d3dkmt_open_device(struct agx_device *dev, const struct agx_kmt_luid *luid)
{
   (void)dev, (void)luid;
   errno = ENODEV;
   return false;
}

bool
agx_d3dkmt_open_device_rt(struct agx_device *dev,
                          const struct agx_kmt_luid *luid,
                          const void *rt_bridge)
{
   (void)dev, (void)luid, (void)rt_bridge;
   errno = ENODEV;
   return false;
}

void
agx_d3dkmt_close_device(struct agx_device *dev)
{
   (void)dev;
}

struct agx_kmt_luid
agx_d3dkmt_device_luid(const struct agx_device *dev)
{
   (void)dev;
   return (struct agx_kmt_luid){0};
}

struct agx_bo *
agx_d3dkmt_bo_create_external(struct agx_device *dev, size_t size,
                              unsigned align, enum agx_bo_flags flags,
                              enum agx_d3dkmt_external_memory_type external_type,
                              const char *label)
{
   (void)dev, (void)size, (void)align, (void)flags, (void)external_type,
      (void)label;
   errno = EOPNOTSUPP;
   return NULL;
}

struct agx_bo *
agx_d3dkmt_bo_import_external(struct agx_device *dev, uintptr_t handle,
                              enum agx_d3dkmt_external_memory_type external_type,
                              const char *label)
{
   (void)dev, (void)handle, (void)external_type, (void)label;
   errno = EOPNOTSUPP;
   return NULL;
}

struct agx_bo *
agx_d3dkmt_bo_import_local(struct agx_device *dev, agx_kmt_handle allocation,
                           size_t size, const char *label)
{
   (void)dev, (void)allocation, (void)size, (void)label;
   errno = EOPNOTSUPP;
   return NULL;
}

struct agx_bo *
agx_d3dkmt_bo_import_local_known(struct agx_device *dev,
                                 agx_kmt_handle allocation, size_t size,
                                 uint32_t kmd_flags, const char *label)
{
   (void)dev, (void)allocation, (void)size, (void)kmd_flags, (void)label;
   errno = EOPNOTSUPP;
   return NULL;
}

int
agx_d3dkmt_bo_export_external(struct agx_device *dev, struct agx_bo *bo,
                              enum agx_d3dkmt_external_memory_type external_type,
                              uintptr_t *handle)
{
   (void)dev, (void)bo, (void)external_type, (void)handle;
   errno = EOPNOTSUPP;
   return -1;
}

struct util_sync_provider *
util_sync_provider_d3dkmt(struct agx_device *dev)
{
   (void)dev;
   return NULL;
}

bool
agx_d3dkmt_queue_last_fence(struct agx_device *dev, uint32_t queue_id,
                            agx_kmt_handle *out_sync, uint64_t *out_value)
{
   (void)dev, (void)queue_id;
   if (out_sync)
      *out_sync = 0;
   if (out_value)
      *out_value = 0;
   return false;
}

int
agx_d3dkmt_flush_queue(struct agx_device *dev, uint32_t queue_id)
{
   (void)dev, (void)queue_id;
   return 0;
}

int
agx_d3dkmt_async_empty_submit(
   struct agx_device *dev, uint32_t queue_id, uint32_t queue_syncobj,
   uint64_t queue_point, const uint32_t *wait_handles,
   const uint64_t *wait_points, uint32_t wait_count,
   const uint32_t *sig_handles, const uint64_t *sig_points,
   uint32_t sig_count)
{
   (void)dev, (void)queue_id, (void)queue_syncobj, (void)queue_point,
      (void)wait_handles, (void)wait_points, (void)wait_count,
      (void)sig_handles, (void)sig_points, (void)sig_count;
   return -1;
}

void
agx_d3dkmt_async_empty_drain(struct agx_device *dev)
{
   (void)dev;
}

bool
agx_d3dkmt_queue_present_sync(
   struct agx_device *dev, uint32_t queue_id, uint32_t queue_syncobj,
   uint64_t queue_point, const uint32_t *wait_handles,
   const uint64_t *wait_points, uint32_t wait_count,
   uint64_t *out_fence_id, uint64_t *out_wait_val,
   uintptr_t *out_nt_handle)
{
   (void)dev, (void)queue_id, (void)queue_syncobj, (void)queue_point,
      (void)wait_handles, (void)wait_points, (void)wait_count;
   if (out_fence_id)
      *out_fence_id = 0;
   if (out_wait_val)
      *out_wait_val = 0;
   if (out_nt_handle)
      *out_nt_handle = 0;
   return false;
}

uint64_t
agx_d3dkmt_device_vm_key(const struct agx_device *dev)
{
   (void)dev;
   return 0;
}

enum agx_d3dkmt_proc_bootstrap_state
agx_d3dkmt_proc_bootstrap_acquire(struct agx_device *dev, struct agx_bo *bo,
                                  uint64_t vm_key, uint64_t addr,
                                  uint64_t size, uint64_t bo_offset,
                                  uint32_t bind_flags)
{
   (void)dev, (void)bo, (void)vm_key, (void)addr, (void)size, (void)bo_offset,
      (void)bind_flags;
   return AGX_D3DKMT_PROC_BOOT_BIND_CALLER;
}

void
agx_d3dkmt_proc_bootstrap_commit(uint64_t vm_key, uint64_t addr, uint64_t size)
{
   (void)vm_key, (void)addr, (void)size;
}

bool
agx_d3dkmt_proc_bootstrap_is_holder_owned(uint64_t vm_key, uint64_t addr,
                                          uint64_t size)
{
   (void)vm_key, (void)addr, (void)size;
   return false;
}

enum agx_d3dkmt_proc_bootstrap_release_state
agx_d3dkmt_proc_bootstrap_release(uint64_t vm_key, uint64_t addr, uint64_t size)
{
   (void)vm_key, (void)addr, (void)size;
   return AGX_D3DKMT_PROC_BOOT_RELEASE_CALLER_UNBIND;
}

void
agx_d3dkmt_bo_set_cpu_producer(struct agx_device *dev, struct agx_bo *bo,
                               bool enable)
{
   (void)dev, (void)bo, (void)enable;
}

void
agx_d3dkmt_bo_flush_cpu_producer(struct agx_device *dev, struct agx_bo *bo)
{
   (void)dev, (void)bo;
}

bool
agx_d3dkmt_bridge_enabled(void)
{
   return false;
}

bool
agx_bridge_valog_enabled(void)
{
   return false;
}

void
agx_bridge_valog(const char *fmt, ...)
{
   (void)fmt;
}

void
agx_bridge_vma_set_partition(uint32_t slot)
{
   (void)slot;
}

bool
agx_bridge_vma_register(struct agx_device *dev, uint64_t main_start,
                        uint64_t main_size, uint64_t usc_start,
                        uint64_t usc_size)
{
   (void)dev, (void)main_start, (void)main_size, (void)usc_start,
      (void)usc_size;
   return true;
}

void
agx_bridge_vma_unregister(struct agx_device *dev)
{
   (void)dev;
}

bool
agx_bridge_vma_registered(const struct agx_device *dev)
{
   (void)dev;
   return false;
}

uint64_t
agx_bridge_vma_alloc(struct agx_device *dev, uint64_t size_B,
                     uint64_t align_B, unsigned flags, uint64_t fixed_va)
{
   (void)dev, (void)size_B, (void)align_B, (void)flags, (void)fixed_va;
   return 0;
}

void
agx_bridge_vma_free(struct agx_device *dev, uint64_t addr, uint64_t size_B,
                    unsigned flags)
{
   (void)dev, (void)addr, (void)size_B, (void)flags;
}

uint64_t
agx_bridge_vma_alloc_vdm_alias(struct agx_device *dev, uint64_t size_B,
                               uint64_t align_B)
{
   (void)dev, (void)size_B, (void)align_B;
   return 0;
}

void
agx_bridge_vma_free_vdm_alias(struct agx_device *dev, uint64_t addr,
                              uint64_t size_B)
{
   (void)dev, (void)addr, (void)size_B;
}

int
agx_bridge_vma_bootstrap_bind(struct agx_device *dev, struct agx_bo *bo,
                              uint64_t addr, uint64_t size_B,
                              uint64_t bo_offset, unsigned bind_flags,
                              const char *label)
{
   (void)label;
   return agx_bo_bind(dev, bo, addr, size_B, bo_offset, bind_flags);
}

void
agx_bridge_vma_bootstrap_unbind_all(struct agx_device *dev)
{
   (void)dev;
}

void
agx_bridge_vma_wait_teardown(struct agx_device *dev)
{
   (void)dev;
}

bool
agx_bridge_vma_winsys_healthy(const struct agx_d3dkmt_winsys *ws)
{
   (void)ws;
   return false;
}

void
agx_d3dkmt_bo_set_ambient_cpu_read(struct agx_device *dev, struct agx_bo *bo,
                                   bool enable, bool mark_dirty_once)
{
   (void)dev, (void)bo, (void)enable, (void)mark_dirty_once;
}

void
agx_d3dkmt_bo_set_conservative_write(struct agx_device *dev, struct agx_bo *bo,
                                     bool enable)
{
   (void)dev, (void)bo, (void)enable;
}

void
agx_d3dkmt_bo_mark_primary_shader_readable(struct agx_device *dev,
                                           struct agx_bo *bo)
{
   (void)dev, (void)bo;
}
