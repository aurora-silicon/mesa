/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include "brl_private.h"

#include "aurora/lib/agx_bo.h"
#include "vk_device_memory.h"

#include "util/list.h"

struct brl_device;
struct brl_image_plane;

struct brl_device_memory {
   struct vk_device_memory vk;

   struct agx_bo *bo;

   void *map;

   /* map is this object's own mapping of map_size bytes rather than the
    * BO's shared one: the BO may be aliased by other memory objects. */
   size_t map_size;
   bool map_owned;

   /* The mapping host image copies go through (brl_device_memory_copy_map()),
    * NULL until the first copy. It covers the whole BO and lives until
    * vkFreeMemory. */
   void *copy_map;

   /* Residency preference the kernel accepted (memory priority 1.0). */
   bool keep_resident;

   /* An untracked import the GPU may write that another import can map at a
    * second address too (fd/dma-buf, or a writable host import under the
    * static M5 rule): counted in brl_device::va_alias_resources while it lives. */
   bool alias_import;

   /* A host import tracked in brl_device::host_alias.imports; counts in
    * brl_device::va_alias_resources (and brl_device::alias_live with
    * host_alias.dynamic) only while it may alias. */
   bool host_alias_tracked;
   /* An fd or dma-buf import, counted in brl_device::alias_live for its
    * lifetime (brl_device_alias_get()). */
   bool alias_fd;

   /* Atomic flags tracking whether an image or buffer has ever been bound to
    * this memory object. Used by exact-alias dependency tracking so optimal
    * placed images in image-only heaps do not force BRL_SYNC_GFX_MEM. */
   bool has_image_binding;
   bool has_buffer_binding;
};

VK_DEFINE_NONDISP_HANDLE_CASTS(brl_device_memory, vk.base, VkDeviceMemory,
                               VK_OBJECT_TYPE_DEVICE_MEMORY)

/* The device address of the start of the memory object */
static inline uint64_t
brl_device_memory_addr(const struct brl_device_memory *mem)
{
   return mem->bo->va->addr;
}

void *brl_device_memory_copy_map(struct brl_device_memory *mem);

/* The free system memory vkAllocateMemory keeps, max(1 GiB, 2% of RAM). */
uint64_t brl_memory_reserve(void);

extern const VkExternalMemoryProperties brl_opaque_fd_mem_props;
extern const VkExternalMemoryProperties brl_dma_buf_mem_props;
extern const VkExternalMemoryProperties brl_host_ptr_mem_props;
