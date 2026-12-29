/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * Isolated Asahi BO helper for AuroraD3D11 video Node 1 WDDM DMA brackets.
 * Kept separate from Windows/D3D11 DDI headers to avoid macro collisions.
 */

#include "aurora/agx_state.h"

#include <stdint.h>
#include <string.h>

struct agx_bo *aurora_video_alloc_dummy_dma_bo(struct pipe_screen *pscreen,
                                               uint64_t *out_gpu_va);
void aurora_video_free_dummy_dma_bo(struct pipe_screen *pscreen,
                                    struct agx_bo *bo);

struct agx_bo *
aurora_video_alloc_dummy_dma_bo(struct pipe_screen *pscreen,
                                uint64_t *out_gpu_va)
{
   if (out_gpu_va)
      *out_gpu_va = 0u;
   if (!pscreen)
      return NULL;

   struct agx_device *agx_dev = agx_device(pscreen);
   if (!agx_dev)
      return NULL;

   struct agx_bo *bo =
      agx_bo_create(agx_dev, 4096u, 4096u,
                    AGX_BO_WRITEBACK | AGX_BO_EXPLICIT_CPU_SYNC |
                    AGX_BO_NO_AMBIENT_CPU_READ,
                    "AVD Node1 DMA");
   if (!bo)
      return NULL;
   if (!bo->va || bo->va->addr == 0u) {
      agx_bo_unreference(agx_dev, bo);
      return NULL;
   }

   /* Mapping waits for pending MakeResident paging and zeroes the dummy DMA payload. */
   void *cpu = agx_bo_map(bo);
   if (cpu) {
      memset(cpu, 0, 64u);
      agx_bo_mark_cpu_written(bo, 0, 64u);
   }

   if (out_gpu_va)
      *out_gpu_va = bo->va->addr;
   return bo;
}

void
aurora_video_free_dummy_dma_bo(struct pipe_screen *pscreen, struct agx_bo *bo)
{
   if (!pscreen || !bo)
      return;
   struct agx_device *agx_dev = agx_device(pscreen);
   if (agx_dev)
      agx_bo_unreference(agx_dev, bo);
}
