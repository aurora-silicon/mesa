/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include "brl_private.h"

#include "vk_object.h"

struct brl_device;
struct brl_event_slab;

struct brl_event {
   struct vk_object_base base;
   struct agx_bo *bo;
   struct brl_event_slab *slab;
   uint32_t slot;
   uint32_t ts_handle;
   uint32_t ts_offset_B;

   uint64_t addr;
   uint64_t *status;
};

VK_DEFINE_NONDISP_HANDLE_CASTS(brl_event, base, VkEvent, VK_OBJECT_TYPE_EVENT)

void brl_events_init(struct brl_device *dev);
void brl_events_finish(struct brl_device *dev);
