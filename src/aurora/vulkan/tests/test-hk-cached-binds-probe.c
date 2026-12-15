/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#undef NDEBUG

#include "aurora/lib/agx_bo.h"
#include "aurora/lib/agx_device.h"
#include "hk_physical_device.h"

#include <assert.h>
#include <errno.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>

/* hk_cached_binds_supported() may only ask the VM on a backend whose bind
 * path honors DRM_ASAHI_BIND_CACHED per op. The aurora v2 adapter sets
 * DRM_AURORA_VM_PROT_CACHED from AURORA_GPU_CACHED / AURORA_GPU_UNCACHED on
 * every map op and never reads the flag, so there a bind that succeeds with
 * the flag is no evidence of a cached mapping. */

extern const agx_device_ops_t agx_device_drm_ops;
extern const agx_device_ops_t agx_aurora_v2_ops;

__typeof__(agx_va_alloc) __wrap_agx_va_alloc;
__typeof__(agx_va_free) __wrap_agx_va_free;
__typeof__(agx_bo_create) __wrap_agx_bo_create;
__typeof__(agx_bo_unreference) __wrap_agx_bo_unreference;
__typeof__(agx_bo_bind) __wrap_agx_bo_bind;

static struct agx_va fake_va = { .addr = 0x10000 };
static struct agx_bo fake_bo;
static unsigned va_allocs, va_frees, bo_creates, binds;
static int bind_result;
static uint32_t last_bind_flags;

struct agx_va *
__wrap_agx_va_alloc(struct agx_device *dev, uint64_t size_B, uint64_t align_B,
                    enum agx_va_flags flags, uint64_t fixed_va)
{
   va_allocs++;
   return &fake_va;
}

void
__wrap_agx_va_free(struct agx_device *dev, struct agx_va *va, bool unbind)
{
   va_frees++;
}

struct agx_bo *
__wrap_agx_bo_create(struct agx_device *dev, size_t size, unsigned align,
                     enum agx_bo_flags flags, const char *label)
{
   bo_creates++;
   return &fake_bo;
}

void
__wrap_agx_bo_unreference(struct agx_device *dev, struct agx_bo *bo)
{
}

int
__wrap_agx_bo_bind(struct agx_device *dev, struct agx_bo *bo, uint64_t addr,
                   size_t size_B, uint64_t offset_B, uint32_t flags)
{
   binds++;
   last_bind_flags = flags;
   return bind_result;
}

int
main(void)
{
   struct agx_device dev = {0};

   /* aurora v2: nothing reaches the VM, whatever a bind would return. */
   dev.ops = agx_aurora_v2_ops;
   bind_result = 0;
   assert(!hk_cached_binds_supported(&dev));
   assert(va_allocs == 0 && bo_creates == 0 && binds == 0);

   /* drm/asahi: the kernel's answer to a read-only cached bind decides. */
   dev.ops = agx_device_drm_ops;
   bind_result = 0;
   assert(hk_cached_binds_supported(&dev));
   assert(binds == 1 && bo_creates == 1 && va_allocs == 1 && va_frees == 1);
   assert(last_bind_flags == (DRM_ASAHI_BIND_READ | DRM_ASAHI_BIND_CACHED));

   bind_result = -EOPNOTSUPP;
   assert(!hk_cached_binds_supported(&dev));
   assert(binds == 2 && va_frees == 2);
   assert(!dev.quiet_vm_bind_errors);

   puts("hk_cached_binds_probe: ok");
   return 0;
}
