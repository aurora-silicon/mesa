/*
 * Copyright (C) Aurora Silicon Contributors
 * SPDX-License-Identifier: MIT
 *
 * Mesa v2.0 UAPI backend for drivers/gpu/drm/aurora (aurora_drm.h).
 */

#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "drm-uapi/aurora_drm.h"
#include "agx_device.h"

#define AGX_AURORA_V2_MAX_QUEUES 128

/* The kernel does not check two whole-attachment renders for overlap.
 * Require a known range for every write after the later of the two
 * prefixes, all from this submission. Entry i describes ordinal i + 1.
 */
static inline bool
agx_aurora_disjoint_suffix(const struct drm_asahi_attachment *recent,
                           unsigned capacity, const struct drm_asahi_attachment *cur,
                           uint64_t base, uint64_t ord, uint64_t ta, uint64_t frag)
{
   if (ta == 1 || frag == 1 || !(ta | frag) || !cur->size ||
       cur->pointer > UINT64_MAX - cur->size)
      return false;

   uint64_t n = (ta > frag ? ta : frag) & ~DRM_AURORA_PRIOR_ORDINAL;
   if (n < base || n >= ord || ord - n > capacity)
      return false;
   for (uint64_t i = n; i < ord; ++i) {
      const struct drm_asahi_attachment *a = &recent[i % capacity];
      if (!a->size || a->pointer > UINT64_MAX - a->size ||
          (a->pointer < cur->pointer + cur->size &&
           cur->pointer < a->pointer + a->size))
         return false;
   }
   return true;
}

struct agx_aurora_v2_queue {
   bool active;
   uint32_t queue_id;
   uint32_t ring_bytes;
   uint32_t prod_bytes;
   uint8_t *ring; /* ring_bytes of command packets */
   const struct drm_aurora_queue_progress *progress;
   /* The render packets of the ring before prod_bytes since the queue was
    * made: the kernel's ordinal of the last of them
    * (DRM_AURORA_FEAT_EXACT_RENDER_PREFIX). */
   uint64_t render_ord;
   /* A failed KICK left render_ord unknown: the queue's compute commands wait
    * for every earlier render (prior_render 1) from then on. */
   bool render_ord_lost;
   simple_mtx_t lock;
};

struct agx_aurora_v2_state {
   struct drm_aurora_device_info info;
   const struct drm_aurora_vm_status_page *vm_status;
   size_t vm_status_size;
   uint32_t vm_status_vm_id;
   bool gpu_cached;
   simple_mtx_t queues_lock;
   struct agx_aurora_v2_queue queues[AGX_AURORA_V2_MAX_QUEUES];
   /* Optional ioctl override for host unit tests (NULL uses drmIoctl). */
   int (*ioctl_fn)(int fd, unsigned long req, void *arg, void *user);
   void *ioctl_user;
};

extern const agx_device_ops_t agx_aurora_v2_ops;

bool agx_aurora_v2_open_device(struct agx_device *dev);
void agx_aurora_v2_close_device(struct agx_device *dev);
bool agx_aurora_v2_vm_failed(struct agx_device *dev, int32_t *error);
uint64_t agx_aurora_v2_prior_render(bool exact, uint64_t base, uint64_t cur,
                                    uint16_t barrier, uint64_t prior);
const int32_t *agx_aurora_v2_vm_status_word(struct agx_device *dev);
int agx_aurora_v2_bo_userptr(struct agx_device *dev, void *ptr, size_t size,
                             bool read_only, uint32_t *handle);
int agx_aurora_v2_bo_set_resident(struct agx_device *dev, uint32_t handle,
                                  bool keep);
