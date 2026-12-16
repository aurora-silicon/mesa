/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Private isim ABI: Metal patch draws on the hardware tessellator.
 *
 * Apple compiles a post-tessellation vertex function to a vertex program
 * (linker stage "post-tessellation-vertex-hw") that reads the tessellator's
 * outputs: SR 47 the patch id, SR 48/49 the domain coordinates. The program
 * is imported like any isim vertex program; ISR2 record TESS names its
 * domain. A patch draw replaces the Index List with the VDM tessellation
 * state record and a direct VDM Tessellate record (agx_vdm_tessellate_core).
 * The enums are Metal's, which are also the hardware's.
 */
#pragma once

#include <stdint.h>
#include <vulkan/vulkan_core.h>

#define ISIM_PATCH_DRAW_VERSION 1

struct isim_patch_draw {
   uint32_t version;   /* ISIM_PATCH_DRAW_VERSION */
   uint32_t partition; /* MTLTessellationPartitionMode: 0 pow2, 1 integer,
                          2 fractional odd, 3 fractional even */
   uint32_t step;      /* MTLTessellationFactorStepFunction: 0 constant,
                          1 per patch, 2 per instance, 3 both */
   uint32_t format;    /* MTLTessellationFactorFormat: 0 half */
   uint32_t max_factor; /* maxTessellationFactor, 1..64 */
   uint32_t winding;   /* MTLWinding: 0 clockwise, 1 counter-clockwise */
   uint32_t control_point_index_type; /* MTLTessellationControlPointIndexType:
                                         0 none (others refused) */
   uint32_t control_points; /* numberOfPatchControlPoints of the draw */
   float scale;        /* setTessellationFactorScale; 1.0 when the pipeline's
                          tessellationFactorScaleEnabled is NO */
   uint32_t instance_stride; /* setTessellationFactorBuffer, bytes */
   VkBuffer factor_buffer;
   VkDeviceSize factor_offset;
   uint32_t patch_start, patch_count, instance_count, base_instance;
};

/* Records one patch draw with the bound native isim pipeline, which must have
 * a post-tessellation vertex stage. A refusal returns
 * VK_ERROR_FEATURE_NOT_PRESENT and logs the reason; nothing is recorded. */
VkResult isim_cmd_draw_patches(VkCommandBuffer commandBuffer,
                               const struct isim_patch_draw *draw);
