/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Verify the GEN1 (AGX3B) single-dispatch bottom-up direct triangle BLAS refit
 * shader (agx3_direct_refit.comp) and its GPU grid-sizing pass
 * (hk_agx3_refit_direct_grid) on a Vulkan CPU device against full GEN1 builds:
 *   - both leaf layouts (blocks-first for G16/G17 and records-first for G15),
 *   - all three vertex-fetch modes (generic + transform, aligned f32, aligned f16),
 *   - empty, single-WG (<= 4 leaves), medium, deep skewed (> 16 levels), and
 *     large (> 8192 leaves) trees,
 *   - mixed-size multi-BLAS batches with multi-slice indirect grids,
 *   - non-zero slot_bias and production status == 0,
 *   - back-to-back refits with NaN inactive triangles, huge surface areas, and
 *     overflowing/refused bounds followed by clean recovery,
 *   - exact bit-for-bit image and metadata parity plus zeroed retained arrival
 *     counters after every refit (including refused updates).
 */

#undef NDEBUG
#include <assert.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "bvh/hk_build_interface.h"
#include "hk_agx3_as_layout.h"
#include "libagx/gen1_as_metadata.h"
#include "util/half_float.h"
#include "vulkan/runtime/bvh/vk_bvh_defines.h"

#define VK_OK(expr) do { \
   VkResult status = (expr); \
   if (status != VK_SUCCESS) { \
      fprintf(stderr, "%s failed (%d)\n", #expr, status); \
      abort(); \
   } \
} while (0)

static const uint32_t gen1_leaf_spv[] = {
#include "bvh/hk_agx3_gen1_leaf.spv.h"
};
static const uint32_t gen1_leaf_rf_spv[] = {
#include "bvh/hk_agx3_gen1_leaf_records_first.spv.h"
};
static const uint32_t gen1_leaf_pairs_spv[] = {
#include "bvh/hk_agx3_gen1_leaf_pairs.spv.h"
};
static const uint32_t gen1_leaf_pairs_rf_spv[] = {
#include "bvh/hk_agx3_gen1_leaf_pairs_records_first.spv.h"
};
static const uint32_t gen1_plan_fused_pairs_area_spv[] = {
#include "bvh/hk_agx3_gen1_plan_fused_pairs_area.spv.h"
};
static const uint32_t gen1_envelope_spv[] = {
#include "bvh/hk_agx3_gen1_envelope.spv.h"
};
static const uint32_t gen1_refit_spv[] = {
#include "bvh/hk_agx3_refit.spv.h"
};
static const uint32_t gen1_refit_leaf_spv[] = {
#include "bvh/hk_agx3_refit_leaf.spv.h"
};
static const uint32_t gen1_refit_encode_spv[] = {
#include "bvh/hk_agx3_refit_encode.spv.h"
};
static const uint32_t gen1_refit_encode_rf_spv[] = {
#include "bvh/hk_agx3_refit_encode_records_first.spv.h"
};
static const uint32_t gen1_refit_encode_tri_spv[] = {
#include "bvh/hk_agx3_refit_encode_triangles.spv.h"
};
static const uint32_t gen1_refit_encode_tri_rf_spv[] = {
#include "bvh/hk_agx3_refit_encode_triangles_records_first.spv.h"
};
static const uint32_t gen1_refit_top_spv[] = {
#include "bvh/hk_agx3_refit_top.spv.h"
};
static const uint32_t gen1_direct_grid_spv[] = {
#include "bvh/hk_agx3_refit_direct_grid.spv.h"
};
static const uint32_t gen1_direct_generic_spv[] = {
#include "bvh/hk_agx3_direct_refit.spv.h"
};
static const uint32_t gen1_direct_f32_spv[] = {
#include "bvh/hk_agx3_direct_refit_f32.spv.h"
};
static const uint32_t gen1_direct_f16_spv[] = {
#include "bvh/hk_agx3_direct_refit_f16.spv.h"
};
static const uint32_t gen1_direct_rf_generic_spv[] = {
#include "bvh/hk_agx3_direct_refit_records_first.spv.h"
};
static const uint32_t gen1_direct_rf_f32_spv[] = {
#include "bvh/hk_agx3_direct_refit_records_first_f32.spv.h"
};
static const uint32_t gen1_direct_rf_f16_spv[] = {
#include "bvh/hk_agx3_direct_refit_records_first_f16.spv.h"
};

enum refit_mode { MODE_GENERIC, MODE_F32, MODE_F16, MODE_COUNT };
enum {
   ARENA_BYTES = 128 * 1024 * 1024,
   REFIT_GROUP_LIMIT = 17,
   BUILD_FLAGS = VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR,
};

struct context {
   VkInstance instance;
   VkPhysicalDevice physical;
   VkDevice device;
   VkQueue queue;
   VkCommandPool pool;
   VkCommandBuffer cmd;
   VkBuffer buffer;
   VkDeviceMemory memory;
   VkPipelineLayout layout;
   VkPipeline leaf[2];
   VkPipeline leaf_pairs[2];
   VkPipeline plan_fused_pairs_area;
   VkPipeline envelope;
   VkPipeline refit;
   VkPipeline refit_leaf;
   VkPipeline refit_encode[2];
   VkPipeline refit_encode_tri[2];
   VkPipeline refit_top;
   VkPipeline direct_grid;
   VkPipeline direct[2][MODE_COUNT];
   VkPipeline tiny[2][MODE_COUNT];
   uint8_t *map;
   uint64_t address;
   size_t used;
};

static VkPipeline
make_pipeline_variant(struct context *ctx, const uint32_t *spv, size_t bytes,
                      bool tiny)
{
   const VkShaderModuleCreateInfo module_info = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = bytes, .pCode = spv,
   };
   VkShaderModule module;
   VK_OK(vkCreateShaderModule(ctx->device, &module_info, NULL, &module));
   const VkBool32 enabled = VK_TRUE;
   const VkSpecializationMapEntry entry = {
      .constantID = HK_AGX3_REFIT_TINY_ID, .size = sizeof(enabled),
   };
   const VkSpecializationInfo spec = {
      .mapEntryCount = 1, .pMapEntries = &entry,
      .dataSize = sizeof(enabled), .pData = &enabled,
   };
   const VkComputePipelineCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = module, .pName = "main",
         .pSpecializationInfo = tiny ? &spec : NULL,
      },
      .layout = ctx->layout,
   };
   VkPipeline result;
   VK_OK(vkCreateComputePipelines(ctx->device, VK_NULL_HANDLE, 1, &info,
                                  NULL, &result));
   vkDestroyShaderModule(ctx->device, module, NULL);
   return result;
}

static VkPipeline
make_pipeline(struct context *ctx, const uint32_t *spv, size_t bytes)
{
   return make_pipeline_variant(ctx, spv, bytes, false);
}

static bool
select_device(struct context *ctx, uint32_t *family)
{
   uint32_t count;
   VK_OK(vkEnumeratePhysicalDevices(ctx->instance, &count, NULL));
   VkPhysicalDevice *devices = calloc(count, sizeof(*devices));
   assert(devices || !count);
   if (count)
      VK_OK(vkEnumeratePhysicalDevices(ctx->instance, &count, devices));

   const VkSubgroupFeatureFlags required =
      VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_VOTE_BIT |
      VK_SUBGROUP_FEATURE_ARITHMETIC_BIT | VK_SUBGROUP_FEATURE_BALLOT_BIT |
      VK_SUBGROUP_FEATURE_SHUFFLE_BIT | VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT |
      VK_SUBGROUP_FEATURE_CLUSTERED_BIT;

   for (uint32_t i = 0; i < count && !ctx->physical; ++i) {
      VkPhysicalDeviceSubgroupProperties subgroup = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES,
      };
      VkPhysicalDeviceProperties2 props = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
         .pNext = &subgroup,
      };
      VkPhysicalDeviceVulkan12Features f12 = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      };
      VkPhysicalDeviceVulkan11Features f11 = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
         .pNext = &f12,
      };
      VkPhysicalDeviceFeatures2 features = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
         .pNext = &f11,
      };
      vkGetPhysicalDeviceProperties2(devices[i], &props);
      vkGetPhysicalDeviceFeatures2(devices[i], &features);
      if (props.properties.deviceType != VK_PHYSICAL_DEVICE_TYPE_CPU ||
          props.properties.apiVersion < VK_API_VERSION_1_2 ||
          !(subgroup.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) ||
          (subgroup.supportedOperations & required) != required ||
          subgroup.subgroupSize < 8 || subgroup.subgroupSize > 32 ||
          !features.features.shaderInt16 || !features.features.shaderInt64 ||
          !f11.storageBuffer16BitAccess || !f12.storageBuffer8BitAccess ||
          !f12.shaderFloat16 || !f12.shaderInt8 || !f12.bufferDeviceAddress ||
          !f12.scalarBlockLayout || !f12.vulkanMemoryModel ||
          !f12.vulkanMemoryModelAvailabilityVisibilityChains)
         continue;

      uint32_t queue_count;
      vkGetPhysicalDeviceQueueFamilyProperties(devices[i], &queue_count, NULL);
      VkQueueFamilyProperties *queues = calloc(queue_count, sizeof(*queues));
      assert(queues || !queue_count);
      if (queue_count)
         vkGetPhysicalDeviceQueueFamilyProperties(devices[i], &queue_count, queues);
      for (uint32_t q = 0; q < queue_count; ++q) {
         if (queues[q].queueFlags & VK_QUEUE_COMPUTE_BIT) {
            *family = q;
            ctx->physical = devices[i];
            printf("Executing GEN1 direct refit SPIR-V on %s\n",
                   props.properties.deviceName);
            break;
         }
      }
      free(queues);
   }

   free(devices);
   return ctx->physical != VK_NULL_HANDLE;
}

static bool
init(struct context *ctx)
{
   const VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .apiVersion = VK_API_VERSION_1_2,
   };
   const VkInstanceCreateInfo instance_info = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app,
   };
   if (vkCreateInstance(&instance_info, NULL, &ctx->instance) != VK_SUCCESS)
      return false;

   uint32_t family = 0;
   if (!select_device(ctx, &family)) {
      vkDestroyInstance(ctx->instance, NULL);
      return false;
   }

   const float priority = 1.0f;
   const VkDeviceQueueCreateInfo queue_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueFamilyIndex = family, .queueCount = 1, .pQueuePriorities = &priority,
   };
   VkPhysicalDeviceVulkan12Features f12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .storageBuffer8BitAccess = VK_TRUE,
      .shaderFloat16 = VK_TRUE,
      .shaderInt8 = VK_TRUE,
      .scalarBlockLayout = VK_TRUE,
      .bufferDeviceAddress = VK_TRUE,
      .vulkanMemoryModel = VK_TRUE,
      .vulkanMemoryModelAvailabilityVisibilityChains = VK_TRUE,
   };
   VkPhysicalDeviceVulkan11Features f11 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
      .pNext = &f12,
      .storageBuffer16BitAccess = VK_TRUE,
   };
   VkPhysicalDeviceFeatures2 features = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
      .pNext = &f11,
      .features = { .shaderInt16 = VK_TRUE, .shaderInt64 = VK_TRUE },
   };
   const VkDeviceCreateInfo device_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &features,
      .queueCreateInfoCount = 1, .pQueueCreateInfos = &queue_info,
   };
   VK_OK(vkCreateDevice(ctx->physical, &device_info, NULL, &ctx->device));
   vkGetDeviceQueue(ctx->device, family, 0, &ctx->queue);

   const VkCommandPoolCreateInfo pool_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
      .queueFamilyIndex = family,
   };
   VK_OK(vkCreateCommandPool(ctx->device, &pool_info, NULL, &ctx->pool));
   const VkCommandBufferAllocateInfo cmd_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = ctx->pool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   VK_OK(vkAllocateCommandBuffers(ctx->device, &cmd_info, &ctx->cmd));

   const VkBufferCreateInfo buffer_info = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = ARENA_BYTES,
      .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
               VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
   };
   VK_OK(vkCreateBuffer(ctx->device, &buffer_info, NULL, &ctx->buffer));
   VkMemoryRequirements req;
   vkGetBufferMemoryRequirements(ctx->device, ctx->buffer, &req);
   VkPhysicalDeviceMemoryProperties props;
   vkGetPhysicalDeviceMemoryProperties(ctx->physical, &props);
   uint32_t type = UINT32_MAX;
   const VkMemoryPropertyFlags want =
      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
   for (uint32_t i = 0; i < props.memoryTypeCount; ++i) {
      if ((req.memoryTypeBits & (1u << i)) &&
          (props.memoryTypes[i].propertyFlags & want) == want) {
         type = i;
         break;
      }
   }
   assert(type != UINT32_MAX);
   const VkMemoryAllocateFlagsInfo flags_info = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
      .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
   };
   const VkMemoryAllocateInfo alloc_info = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .pNext = &flags_info, .allocationSize = req.size, .memoryTypeIndex = type,
   };
   VK_OK(vkAllocateMemory(ctx->device, &alloc_info, NULL, &ctx->memory));
   VK_OK(vkBindBufferMemory(ctx->device, ctx->buffer, ctx->memory, 0));
   VK_OK(vkMapMemory(ctx->device, ctx->memory, 0, ARENA_BYTES, 0,
                     (void **)&ctx->map));
   const VkBufferDeviceAddressInfo addr_info = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
      .buffer = ctx->buffer,
   };
   ctx->address = vkGetBufferDeviceAddress(ctx->device, &addr_info);

   const VkPushConstantRange push = {
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .size = 256,
   };
   const VkPipelineLayoutCreateInfo layout_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .pushConstantRangeCount = 1, .pPushConstantRanges = &push,
   };
   VK_OK(vkCreatePipelineLayout(ctx->device, &layout_info, NULL, &ctx->layout));

   ctx->leaf[0] = make_pipeline(ctx, gen1_leaf_spv, sizeof(gen1_leaf_spv));
   ctx->leaf[1] = make_pipeline(ctx, gen1_leaf_rf_spv, sizeof(gen1_leaf_rf_spv));
   ctx->leaf_pairs[0] =
      make_pipeline(ctx, gen1_leaf_pairs_spv, sizeof(gen1_leaf_pairs_spv));
   ctx->leaf_pairs[1] =
      make_pipeline(ctx, gen1_leaf_pairs_rf_spv, sizeof(gen1_leaf_pairs_rf_spv));
   ctx->plan_fused_pairs_area =
      make_pipeline(ctx, gen1_plan_fused_pairs_area_spv,
                    sizeof(gen1_plan_fused_pairs_area_spv));
   ctx->envelope = make_pipeline(ctx, gen1_envelope_spv, sizeof(gen1_envelope_spv));
   ctx->refit = make_pipeline(ctx, gen1_refit_spv, sizeof(gen1_refit_spv));
   ctx->refit_leaf =
      make_pipeline(ctx, gen1_refit_leaf_spv, sizeof(gen1_refit_leaf_spv));
   ctx->refit_encode[0] =
      make_pipeline(ctx, gen1_refit_encode_spv, sizeof(gen1_refit_encode_spv));
   ctx->refit_encode[1] =
      make_pipeline(ctx, gen1_refit_encode_rf_spv, sizeof(gen1_refit_encode_rf_spv));
   ctx->refit_encode_tri[0] =
      make_pipeline(ctx, gen1_refit_encode_tri_spv, sizeof(gen1_refit_encode_tri_spv));
   ctx->refit_encode_tri[1] =
      make_pipeline(ctx, gen1_refit_encode_tri_rf_spv, sizeof(gen1_refit_encode_tri_rf_spv));
   ctx->refit_top =
      make_pipeline(ctx, gen1_refit_top_spv, sizeof(gen1_refit_top_spv));
   ctx->direct_grid =
      make_pipeline(ctx, gen1_direct_grid_spv, sizeof(gen1_direct_grid_spv));
   const struct {
      const uint32_t *spv;
      size_t size;
   } variants[2][MODE_COUNT] = {
      {
         {gen1_direct_generic_spv, sizeof(gen1_direct_generic_spv)},
         {gen1_direct_f32_spv, sizeof(gen1_direct_f32_spv)},
         {gen1_direct_f16_spv, sizeof(gen1_direct_f16_spv)},
      },
      {
         {gen1_direct_rf_generic_spv, sizeof(gen1_direct_rf_generic_spv)},
         {gen1_direct_rf_f32_spv, sizeof(gen1_direct_rf_f32_spv)},
         {gen1_direct_rf_f16_spv, sizeof(gen1_direct_rf_f16_spv)},
      },
   };
   for (unsigned rf = 0; rf < 2; ++rf) {
      for (unsigned m = 0; m < MODE_COUNT; ++m) {
         ctx->direct[rf][m] = make_pipeline_variant(
            ctx, variants[rf][m].spv, variants[rf][m].size, false);
         ctx->tiny[rf][m] = make_pipeline_variant(
            ctx, variants[rf][m].spv, variants[rf][m].size, true);
      }
   }
   return true;
}

static void
finish(struct context *ctx)
{
   for (unsigned rf = 0; rf < 2; ++rf) {
      vkDestroyPipeline(ctx->device, ctx->leaf[rf], NULL);
      vkDestroyPipeline(ctx->device, ctx->leaf_pairs[rf], NULL);
      vkDestroyPipeline(ctx->device, ctx->refit_encode[rf], NULL);
      vkDestroyPipeline(ctx->device, ctx->refit_encode_tri[rf], NULL);
      for (unsigned m = 0; m < MODE_COUNT; ++m) {
         vkDestroyPipeline(ctx->device, ctx->direct[rf][m], NULL);
         vkDestroyPipeline(ctx->device, ctx->tiny[rf][m], NULL);
      }
   }
   vkDestroyPipeline(ctx->device, ctx->plan_fused_pairs_area, NULL);
   vkDestroyPipeline(ctx->device, ctx->envelope, NULL);
   vkDestroyPipeline(ctx->device, ctx->refit, NULL);
   vkDestroyPipeline(ctx->device, ctx->refit_leaf, NULL);
   vkDestroyPipeline(ctx->device, ctx->refit_top, NULL);
   vkDestroyPipeline(ctx->device, ctx->direct_grid, NULL);
   vkDestroyPipelineLayout(ctx->device, ctx->layout, NULL);
   vkUnmapMemory(ctx->device, ctx->memory);
   vkDestroyBuffer(ctx->device, ctx->buffer, NULL);
   vkFreeMemory(ctx->device, ctx->memory, NULL);
   vkDestroyCommandPool(ctx->device, ctx->pool, NULL);
   vkDestroyDevice(ctx->device, NULL);
   vkDestroyInstance(ctx->instance, NULL);
}

static void *
reserve(struct context *ctx, size_t bytes, size_t align)
{
   size_t offset = align_uintptr(ctx->used, align);
   assert(offset + bytes <= ARENA_BYTES);
   ctx->used = offset + bytes;
   memset(ctx->map + offset, 0, bytes);
   return ctx->map + offset;
}

static uint64_t
va(const struct context *ctx, const void *ptr)
{
   return ctx->address + (uint64_t)((const uint8_t *)ptr - ctx->map);
}

static void
begin(struct context *ctx)
{
   VK_OK(vkResetCommandBuffer(ctx->cmd, 0));
   const VkCommandBufferBeginInfo info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
   };
   VK_OK(vkBeginCommandBuffer(ctx->cmd, &info));
}

static void
barrier(struct context *ctx)
{
   const VkMemoryBarrier mem = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
      .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
      .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
   };
   vkCmdPipelineBarrier(ctx->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mem,
                        0, NULL, 0, NULL);
}

static void
bind_push(struct context *ctx, VkPipeline pipe, const void *push, size_t bytes)
{
   vkCmdBindPipeline(ctx->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
   vkCmdPushConstants(ctx->cmd, ctx->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                      bytes, push);
}

static void
submit(struct context *ctx)
{
   VK_OK(vkEndCommandBuffer(ctx->cmd));
   const VkSubmitInfo info = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1, .pCommandBuffers = &ctx->cmd,
   };
   VK_OK(vkQueueSubmit(ctx->queue, 1, &info, VK_NULL_HANDLE));
   VK_OK(vkQueueWaitIdle(ctx->queue));
}

static void
triangle_coords(uint32_t prim, uint32_t phase, float scale, bool make_nan,
                float out[3][3])
{
   if (make_nan) {
      out[0][0] = NAN;
      out[0][1] = 0.0f;
      out[0][2] = 0.0f;
      out[1][0] = 1.0f;
      out[1][1] = 2.0f;
      out[1][2] = 3.0f;
      out[2][0] = 4.0f;
      out[2][1] = 5.0f;
      out[2][2] = 6.0f;
      return;
   }
   const float bx = (float)((int32_t)(prim % 37u) - 18) * 1.25f + (float)phase * 0.5f;
   const float by = (float)((int32_t)((prim / 37u) % 29u) - 14) * 1.5f - (float)phase * 0.25f;
   const float bz = (float)((int32_t)((prim / 1073u) % 19u) - 9) * 2.0f + (float)phase * 0.75f;
   const float dx = 0.375f + 0.0625f * (float)((prim + phase) & 7u);
   const float dy = 0.25f + 0.125f * (float)((prim * 3u + phase) & 3u);
   const float dz = 0.5f + 0.0625f * (float)((prim * 5u + phase) & 7u);
   out[0][0] = bx * scale;
   out[0][1] = by * scale;
   out[0][2] = bz * scale;
   out[1][0] = (bx + dx) * scale;
   out[1][1] = (by + dy * 0.5f) * scale;
   out[1][2] = bz * scale;
   out[2][0] = bx * scale;
   out[2][1] = (by + dy) * scale;
   out[2][2] = (bz + dz) * scale;
}

static void
write_geom_vertices(void *dst, bool half, uint32_t count, uint32_t first_prim,
                    bool reversed_index, uint32_t phase, float scale,
                    bool include_nans)
{
   for (uint32_t p = 0; p < count; ++p) {
      const uint32_t prim = first_prim + p;
      const bool is_nan = include_nans && ((prim + phase) % 19u == 5u);
      float tri[3][3];
      triangle_coords(prim, phase, scale, is_nan, tri);
      for (uint32_t v = 0; v < 3; ++v) {
         const uint32_t idx =
            reversed_index ? (count * 3u - 1u - (p * 3u + v)) : (p * 3u + v);
         if (half) {
            uint16_t *h = (uint16_t *)dst + idx * 4u;
            h[0] = _mesa_float_to_half(tri[v][0]);
            h[1] = _mesa_float_to_half(tri[v][1]);
            h[2] = _mesa_float_to_half(tri[v][2]);
            h[3] = _mesa_float_to_half(1.0f);
         } else {
            float *f = (float *)dst + idx * 4u;
            f[0] = tri[v][0];
            f[1] = tri[v][1];
            f[2] = tri[v][2];
            f[3] = 1.0f;
         }
      }
   }
}

struct gen1_as {
   uint32_t active;
   uint32_t capacity;
   uint32_t clusters;
   uint32_t jobs;
   uint32_t nodes;
   uint32_t next_slot;
   uint32_t depth;
   uint32_t root_offset;
   uint32_t slot_bias;
   uint32_t resource_id;
   uint32_t geometry_count;
   bool skewed;
   bool half0, half1;
   uint32_t n0, n1;
   void *vertices0, *vertices1;
   struct vk_bvh_geometry_data *geoms;
   float *transform;

   uint8_t *image;
   uint8_t *ref_image;
   uint64_t retained_offset;
   uint64_t total_bytes;
   struct libagx_gen1_as_metadata *meta;
   struct libagx_gen1_as_metadata *ref_meta;

   /* Scratch & retained build artifacts */
   uint8_t *ir;
   struct vk_ir_header *header;
   struct hk_agx3_plan_node *plan_nodes;
   struct hk_agx3_leaf_job *plan_jobs;
   struct hk_agx3_plan_state *plan_state;
   struct hk_agx3_envelope_job *env_job;
   struct vk_aabb *bounds;
   uint32_t *status;
   uint32_t *env_status;
   uint32_t *ref_status;
   uint32_t *ref_env_status;
};

static void
populate_ir_from_geoms(const struct gen1_as *as)
{
   struct vk_ir_triangle_node *leaves = (void *)as->ir;
   for (uint32_t p = 0; p < as->active; ++p) {
      const bool second = as->geometry_count > 1 && p >= as->n0;
      const struct vk_bvh_geometry_data *g = &as->geoms[second ? 1 : 0];
      const uint32_t local = p - g->first_id;
      const bool half = second ? as->half1 : as->half0;
      const void *vbuf = second ? as->vertices1 : as->vertices0;
      const uint32_t n = second ? as->n1 : as->n0;
      const bool reversed = g->index_format != VK_INDEX_TYPE_NONE_KHR;

      float coords[3][3];
      bool inactive = false;
      for (uint32_t v = 0; v < 3; ++v) {
         const uint32_t idx =
            reversed ? (n * 3u - 1u - (local * 3u + v)) : (local * 3u + v);
         float p4[4];
         if (half) {
            const uint16_t *h = (const uint16_t *)vbuf + idx * 4u;
            for (unsigned a = 0; a < 4; ++a)
               p4[a] = _mesa_half_to_float(h[a]);
         } else {
            const float *f = (const float *)vbuf + idx * 4u;
            for (unsigned a = 0; a < 4; ++a)
               p4[a] = f[a];
         }
         if (g->transform) {
            const float *m = as->transform;
            float tx = m[0] * p4[0] + m[1] * p4[1] + m[2] * p4[2] + m[3];
            float ty = m[4] * p4[0] + m[5] * p4[1] + m[6] * p4[2] + m[7];
            float tz = m[8] * p4[0] + m[9] * p4[1] + m[10] * p4[2] + m[11];
            coords[v][0] = tx;
            coords[v][1] = ty;
            coords[v][2] = tz;
         } else {
            coords[v][0] = p4[0];
            coords[v][1] = p4[1];
            coords[v][2] = p4[2];
         }
         if (isnan(coords[v][0]) || isnan(coords[v][1]) || isnan(coords[v][2]))
            inactive = true;
      }
      if (inactive)
         memset(coords, 0, sizeof(coords));

      struct vk_ir_triangle_node *leaf = &leaves[p];
      memset(leaf, 0, sizeof(*leaf));
      float lo3[3], hi3[3];
      for (unsigned a = 0; a < 3; ++a) {
         lo3[a] = fminf(coords[0][a], fminf(coords[1][a], coords[2][a]));
         hi3[a] = fmaxf(coords[0][a], fmaxf(coords[1][a], coords[2][a]));
      }
      memcpy(&leaf->base.aabb.min, lo3, sizeof(lo3));
      memcpy(&leaf->base.aabb.max, hi3, sizeof(hi3));
      for (unsigned v = 0; v < 3; ++v)
         for (unsigned a = 0; a < 3; ++a)
            leaf->coords[v][a] = coords[v][a];
      leaf->triangle_id = local;
      leaf->geometry_id_and_flags = g->geometry_id;
   }

   /* Propagate binary/cluster box bounds bottom-up into internal IR boxes. */
   struct vk_ir_box_node *boxes = (void *)(as->ir + as->root_offset);
   for (uint32_t id = 0; id < as->jobs; ++id) {
      const uint32_t job_id = as->jobs - 1u - id;
      const struct hk_agx3_leaf_job *job = &as->plan_jobs[job_id];
      float lo[3] = { INFINITY, INFINITY, INFINITY };
      float hi[3] = { -INFINITY, -INFINITY, -INFINITY };
      for (uint32_t c = 0; c < job->child_count; ++c) {
         const struct vk_ir_node *child =
            (const void *)(as->ir + job->triangle_offsets[c]);
         float clo[3], chi[3];
         memcpy(clo, &child->aabb.min, sizeof(clo));
         memcpy(chi, &child->aabb.max, sizeof(chi));
         for (unsigned a = 0; a < 3; ++a) {
            lo[a] = fminf(lo[a], clo[a]);
            hi[a] = fmaxf(hi[a], chi[a]);
         }
      }
      memcpy(&boxes[id].base.aabb.min, lo, sizeof(lo));
      memcpy(&boxes[id].base.aabb.max, hi, sizeof(hi));
   }
   as->header->active_leaf_count = as->active;
   as->header->ir_internal_node_count = as->jobs;
}

static void
setup_as(struct context *ctx, struct gen1_as *as, enum refit_mode mode,
         uint32_t active, uint32_t capacity, bool multiple, bool skewed,
         uint32_t slot_bias, uint32_t resource_id, bool records_first)
{
   memset(as, 0, sizeof(*as));
   as->active = active;
   as->capacity = capacity;
   as->skewed = skewed;
   as->slot_bias = slot_bias;
   as->resource_id = resource_id;
   as->clusters = DIV_ROUND_UP(active, 8u);
   as->jobs = as->clusters ? as->clusters * 2u - 1u : 0u;

   struct hk_agx3_as_layout layout;
   assert(hk_gen1_as_layout_init_no_qtb(capacity, records_first, &layout));
   as->nodes = layout.node_bound;
   as->root_offset = capacity * sizeof(struct vk_ir_triangle_node);
   const uint32_t box_bytes =
      (as->nodes - capacity) * sizeof(struct vk_ir_box_node);
   as->retained_offset = align64(layout.as_bytes, 8);
   const uint64_t retained_bytes =
      HK_AGX3_RETAINED_BYTES((uint64_t)as->nodes, (uint64_t)capacity);
   as->total_bytes = as->retained_offset + retained_bytes;

   as->image = reserve(ctx, as->total_bytes, 64);
   as->ref_image = reserve(ctx, as->total_bytes, 64);
   as->meta = reserve(ctx, sizeof(*as->meta), 8);
   as->ref_meta = reserve(ctx, sizeof(*as->ref_meta), 8);
   as->ir = reserve(ctx, MAX2(as->root_offset + box_bytes, 64u), 16);
   as->header = reserve(ctx, sizeof(*as->header), 16);
   as->plan_nodes = reserve(ctx, MAX2(as->nodes, 1u) * sizeof(*as->plan_nodes), 16);
   as->plan_jobs = reserve(ctx, MAX2(as->nodes, 1u) * sizeof(*as->plan_jobs), 16);
   as->plan_state = reserve(ctx, sizeof(*as->plan_state), 16);
   as->env_job = reserve(ctx, sizeof(*as->env_job), 16);
   as->bounds = reserve(ctx, MAX2(as->nodes, 1u) * sizeof(*as->bounds), 16);
   as->status = reserve(ctx, MAX2(as->nodes, 1u) * sizeof(uint32_t), 16);
   as->env_status = reserve(ctx, sizeof(uint32_t), 16);
   as->ref_status = reserve(ctx, MAX2(as->nodes, 1u) * sizeof(uint32_t), 16);
   as->ref_env_status = reserve(ctx, sizeof(uint32_t), 16);

   as->geoms = reserve(ctx, 2 * sizeof(*as->geoms), 8);
   as->transform = reserve(ctx, 12 * sizeof(float), 16);
   as->transform[0] = 1.0f;
   as->transform[5] = 1.0f;
   as->transform[10] = 1.0f;
   as->transform[3] = 0.25f;
   as->transform[7] = -0.125f;
   as->transform[11] = 0.5f;

   as->geometry_count = (multiple && capacity > 1) ? 2u : 1u;
   as->n0 = as->geometry_count > 1 ? capacity / 2u : capacity;
   as->n1 = capacity - as->n0;
   as->half0 = mode == MODE_F16;
   as->half1 = mode == MODE_F16;
   as->vertices0 = reserve(ctx, MAX2(as->n0, 1u) * (as->half0 ? 24u : 48u), 16);
   as->vertices1 = reserve(ctx, MAX2(as->n1, 1u) * (as->half1 ? 24u : 48u), 16);

   const bool use_u16 = multiple && as->n0 > 0 && as->n0 * 3u <= UINT16_MAX;
   uint16_t *indices0 = reserve(ctx, MAX2(as->n0, 1u) * 3u * sizeof(uint16_t), 4);
   uint32_t *indices1 = reserve(ctx, MAX2(as->n1, 1u) * 3u * sizeof(uint32_t), 4);
   for (uint32_t v = 0; v < as->n0 * 3u && use_u16; ++v)
      indices0[v] = (uint16_t)(as->n0 * 3u - 1u - v);
   for (uint32_t v = 0; v < as->n1 * 3u; ++v)
      indices1[v] = as->n1 * 3u - 1u - v;

   as->geoms[0] = (struct vk_bvh_geometry_data){
      .data = va(ctx, as->vertices0),
      .geometry_id = VK_GEOMETRY_OPAQUE,
      .transform = mode == MODE_GENERIC ? va(ctx, as->transform) : 0,
      .stride = as->half0 ? 8 : 16,
      .indices = use_u16 ? va(ctx, indices0) : 0,
      .index_format = use_u16 ? VK_INDEX_TYPE_UINT16 : VK_INDEX_TYPE_NONE_KHR,
      .vertex_format = as->half0 ? VK_FORMAT_R16G16B16A16_SFLOAT
                                 : VK_FORMAT_R32G32B32A32_SFLOAT,
      .first_id = 0,
   };
   as->geoms[1] = (struct vk_bvh_geometry_data){
      .data = va(ctx, as->vertices1),
      .geometry_id = 3u,
      .transform = 0,
      .stride = as->half1 ? 8 : 16,
      .indices = va(ctx, indices1),
      .index_format = VK_INDEX_TYPE_UINT32,
      .vertex_format = as->half1 ? VK_FORMAT_R16G16B16A16_SFLOAT
                                 : VK_FORMAT_R32G32B32A32_SFLOAT,
      .first_id = as->n0,
   };

   assert(as->jobs <= as->nodes - capacity || as->jobs == 0);
   memset(as->plan_nodes, 0xff, MAX2(as->nodes, 1u) * sizeof(*as->plan_nodes));

   uint32_t next_slot = as->jobs ? MAX2(3u, as->jobs + 2u) : 3u;
   for (uint32_t id = 0; id < as->jobs; ++id) {
      const uint32_t job_id = as->jobs - 1u - id;
      const uint32_t root = capacity + id;
      as->plan_nodes[root].job = job_id;
      struct hk_agx3_leaf_job *job = &as->plan_jobs[job_id];
      job->intermediate_bvh = va(ctx, as->ir);
      job->output_bvh = va(ctx, as->image);
      job->root_slot = job_id == 0 ? 0 : job_id + 2u;
      if (id < as->clusters) {
         job->node_kind = HK_AGX3_NODE_LEAF;
         job->child_count = MIN2(8u, active - id * 8u);
         job->child_slot = next_slot;
         next_slot += job->child_count +
                      (records_first ? 0u : DIV_ROUND_UP(job->child_count, 4u));
         for (uint32_t c = 0; c < job->child_count; ++c)
            job->triangle_offsets[c] =
               (id * 8u + c) * sizeof(struct vk_ir_triangle_node);
      } else {
         const uint32_t n = id - as->clusters;
         const uint32_t left = (skewed && n) ? id - 1u : n * 2u;
         const uint32_t right = (skewed && n) ? n + 1u : left + 1u;
         as->plan_nodes[capacity + left].parent = root;
         as->plan_nodes[capacity + right].parent = root;
         job->node_kind = HK_AGX3_NODE_INNER;
         job->child_count = 2u;
         /* Inner node child_slot points at the first child's root_slot.
          * Give each inner job consecutive child root_slots? No: plan_jobs
          * only needs valid child_slot for root_word encoding, matching full
          * build bit-for-bit. */
         job->child_slot = (as->jobs - 1u - left) + 2u;
         job->triangle_offsets[0] =
            as->root_offset + left * sizeof(struct vk_ir_box_node);
         job->triangle_offsets[1] =
            as->root_offset + right * sizeof(struct vk_ir_box_node);
      }
   }
   as->next_slot = next_slot;
   as->depth = as->jobs ? (skewed ? as->clusters : 8u) : 0u;
   *as->plan_state = (struct hk_agx3_plan_state){
      .job_count = as->jobs, .groups_y = 1, .groups_z = 1,
      .next_slot = next_slot, .depth = as->depth,
   };
   *as->env_job = (struct hk_agx3_envelope_job){
      .bounds = va(ctx, as->ir) + as->root_offset +
                (as->jobs ? as->jobs - 1u : 0u) * sizeof(struct vk_ir_box_node),
      .output_bvh = va(ctx, as->image),
      .end_slot = next_slot,
      .primitive_count = active,
      .node_count = as->jobs,
      .depth = as->depth,
      .opaque_build_word = as->jobs ? 0u : HK_AGX3_PLAN_EMPTY,
      .resource_id = resource_id,
      .geometry_type = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
      .leaf_bound = capacity,
   };

   /* Run initial GEN1 full build + retained save phases. */
   write_geom_vertices(as->vertices0, as->half0, as->n0, 0, use_u16, 0, 1.0f, false);
   if (as->geometry_count > 1)
      write_geom_vertices(as->vertices1, as->half1, as->n1, as->n0, true, 0, 1.0f, false);
   populate_ir_from_geoms(as);

   uint32_t *save_ids = reserve(ctx, MAX2(as->nodes, 1u) * sizeof(uint32_t), 4);
   memset(as->image + as->retained_offset, 0x5a, retained_bytes);

   begin(ctx);
   if (as->jobs) {
      const struct hk_agx3_leaf_args leaf_args = {
         .jobs = va(ctx, as->plan_jobs),
         .status = va(ctx, as->status),
         .job_count = as->jobs,
         .counts = va(ctx, as->plan_state),
         .leaf_bound = capacity,
         .slot_bias = slot_bias,
      };
      bind_push(ctx, ctx->leaf[records_first], &leaf_args, sizeof(leaf_args));
      vkCmdDispatch(ctx->cmd, DIV_ROUND_UP(as->jobs, HK_AGX3_NODE_JOBS_PER_GROUP), 1, 1);
      barrier(ctx);
   }
   const struct hk_agx3_envelope_args env_args = {
      .jobs = va(ctx, as->env_job),
      .status = va(ctx, as->env_status),
      .job_count = 1,
      .reserved = 2,
      .metadata = va(ctx, as->meta),
      .ir_header = va(ctx, as->header),
      .retained_offset = as->retained_offset,
      .build_flags = BUILD_FLAGS,
      .node_bound = as->nodes,
      .keep_retained = 0,
      .refit = 0,
   };
   bind_push(ctx, ctx->envelope, &env_args, sizeof(env_args));
   vkCmdDispatch(ctx->cmd, 1, 1, 1);
   barrier(ctx);

   {
      static const uint32_t phases[] = {
         HK_AGX3_REFIT_SAVE, HK_AGX3_REFIT_NUMBER,
         HK_AGX3_REFIT_COUNT_LEVELS, HK_AGX3_REFIT_LIST_LEVELS,
      };
      for (unsigned p = 0; p < ARRAY_SIZE(phases); ++p) {
         const struct hk_agx3_refit_args rargs = {
            .retained = va(ctx, as->image) + as->retained_offset,
            .intermediate_bvh = va(ctx, as->ir),
            .header = va(ctx, as->header),
            .plan_nodes = va(ctx, as->plan_nodes),
            .plan_jobs = va(ctx, as->plan_jobs),
            .plan_state = va(ctx, as->plan_state),
            .output_bvh = va(ctx, as->image),
            .root_offset = as->root_offset,
            .leaf_bound = capacity,
            .node_bound = as->nodes,
            .phase = phases[p],
            .geometry_type = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
            .status = va(ctx, save_ids),
         };
         bind_push(ctx, ctx->refit, &rargs, sizeof(rargs));
         vkCmdDispatch(ctx->cmd, DIV_ROUND_UP(MAX2(as->nodes, 1u), HK_AGX3_REFIT_GROUP_SIZE), 1, 1);
         barrier(ctx);
      }
   }
   submit(ctx);

   assert(*as->env_status == HK_AGX3_LEAF_SUCCESS);
   for (uint32_t j = 0; j < as->jobs; ++j)
      assert(as->status[j] == HK_AGX3_LEAF_SUCCESS);

   /* Verify save() zeroed every arrival counter word in retained storage. */
   if (as->jobs) {
      const uint32_t *arrivals = (const uint32_t *)(as->image + as->retained_offset +
         HK_AGX3_RETAINED_ARRIVALS(as->jobs, as->active));
      for (uint32_t j = 0; j < as->jobs; ++j)
         assert(arrivals[j] == 0u);
   }
}

static void
run_reference_build(struct context *ctx, struct gen1_as *as, bool records_first)
{
   populate_ir_from_geoms(as);
   for (uint32_t j = 0; j < as->jobs; ++j)
      as->plan_jobs[j].output_bvh = va(ctx, as->ref_image);
   as->env_job->output_bvh = va(ctx, as->ref_image);
   memset(as->ref_image, 0, as->retained_offset);
   memset(as->ref_status, 0xff, MAX2(as->nodes, 1u) * sizeof(uint32_t));
   *as->ref_env_status = UINT32_MAX;

   begin(ctx);
   if (as->jobs) {
      const struct hk_agx3_leaf_args leaf_args = {
         .jobs = va(ctx, as->plan_jobs),
         .status = va(ctx, as->ref_status),
         .job_count = as->jobs,
         .counts = va(ctx, as->plan_state),
         .leaf_bound = as->capacity,
         .slot_bias = as->slot_bias,
      };
      bind_push(ctx, ctx->leaf[records_first], &leaf_args, sizeof(leaf_args));
      vkCmdDispatch(ctx->cmd, DIV_ROUND_UP(as->jobs, HK_AGX3_NODE_JOBS_PER_GROUP), 1, 1);
      barrier(ctx);
   }
   const struct hk_agx3_envelope_args env_args = {
      .jobs = va(ctx, as->env_job),
      .status = va(ctx, as->ref_env_status),
      .job_count = 1,
      .reserved = 2,
      .metadata = va(ctx, as->ref_meta),
      .ir_header = va(ctx, as->header),
      .retained_offset = as->retained_offset,
      .build_flags = BUILD_FLAGS,
      .node_bound = as->nodes,
      .keep_retained = 0,
      .refit = 0,
   };
   bind_push(ctx, ctx->envelope, &env_args, sizeof(env_args));
   vkCmdDispatch(ctx->cmd, 1, 1, 1);
   submit(ctx);

   /* Restore output_bvh pointers on plan_jobs / env_job. */
   for (uint32_t j = 0; j < as->jobs; ++j)
      as->plan_jobs[j].output_bvh = va(ctx, as->image);
   as->env_job->output_bvh = va(ctx, as->image);
}

static void
verify_arrivals_zero(const struct gen1_as *as)
{
   if (!as->jobs)
      return;
   const uint32_t *arrivals = (const uint32_t *)(as->image + as->retained_offset +
      HK_AGX3_RETAINED_ARRIVALS(as->jobs, as->active));
   for (uint32_t j = 0; j < as->jobs; ++j) {
      if (arrivals[j] != 0u) {
         fprintf(stderr, "LEAKED arrival[%u]=%u (active=%u jobs=%u)\n",
                 j, arrivals[j], as->active, as->jobs);
         abort();
      }
   }
}

static void
verify_image_matches_ref(const struct context *ctx, const struct gen1_as *as)
{
   assert(*as->env_status == HK_AGX3_LEAF_SUCCESS);
   assert(*as->ref_env_status == HK_AGX3_LEAF_SUCCESS);
   assert(as->meta->image_bytes == as->ref_meta->image_bytes);
   assert(as->meta->retained_offset == as->ref_meta->retained_offset);
   assert(as->meta->retained_bytes == as->ref_meta->retained_bytes);
   assert(as->meta->storage_bytes == as->ref_meta->storage_bytes);
   assert(as->meta->build_flags == as->ref_meta->build_flags);
   assert(as->meta->leaf_bound == as->ref_meta->leaf_bound);
   assert(as->meta->node_bound == as->ref_meta->node_bound);
   assert(as->meta->geometry_type == as->ref_meta->geometry_type);
   assert(as->meta->resource_id == as->ref_meta->resource_id);
   assert(as->meta->version == as->ref_meta->version);
   assert(as->meta->native_base == va(ctx, as->image));

   const uint64_t image_bytes = as->meta->image_bytes;
   const uint64_t *got = (const uint64_t *)as->image;
   const uint64_t *ref = (const uint64_t *)as->ref_image;
   assert(image_bytes % 8u == 0u);
   for (uint64_t w = 0; w < image_bytes / 8u; ++w) {
      if (w == 18u) {
         /* Offset +144 holds the image's own native base address. */
         assert(got[w] == va(ctx, as->image));
         assert(ref[w] == va(ctx, as->ref_image));
         continue;
      }
      if (got[w] != ref[w]) {
         fprintf(stderr,
                 "MISMATCH active=%u jobs=%u byte=+%llu: got=0x%016llx ref=0x%016llx\n",
                 as->active, as->jobs, (unsigned long long)(w * 8u),
                 (unsigned long long)got[w], (unsigned long long)ref[w]);
         abort();
      }
   }
}

static void
run_batch_refit(struct context *ctx, struct gen1_as *ases, uint32_t count,
                enum refit_mode mode, bool records_first, bool use_grid,
                bool null_status, uint32_t group_limit)
{
   struct hk_agx3_refit_direct_task *tasks =
      reserve(ctx, count * sizeof(*tasks), 8);
   uint32_t *group_ends = reserve(ctx, count * sizeof(uint32_t), 8);
   uint64_t worst_groups = 0;
   for (uint32_t i = 0; i < count; ++i) {
      struct gen1_as *as = &ases[i];
      memset(as->status, 0xff, MAX2(as->nodes, 1u) * sizeof(uint32_t));
      *as->env_status = UINT32_MAX;
      memset(as->image, 0xcc, as->retained_offset);
      tasks[i] = (struct hk_agx3_refit_direct_task){
         .metadata = va(ctx, as->meta),
         .bounds = va(ctx, as->bounds),
         .output_bvh = va(ctx, as->image),
         .status = null_status ? 0 : va(ctx, as->status),
         .envelope_status = va(ctx, as->env_status),
         .geometries = va(ctx, as->geoms),
         .geometry_count = as->geometry_count,
         .slot_bias = as->slot_bias,
         .leaf_bound = as->capacity,
         .node_bound = as->nodes,
         .resource_id = as->resource_id,
         .build_flags = BUILD_FLAGS,
      };
      worst_groups += MAX2(1u, DIV_ROUND_UP(as->capacity, HK_AGX3_NODE_JOBS_PER_GROUP));
   }

   if (!use_grid) {
      assert(count == 1u);
      const struct hk_agx3_refit_direct_batch_args push = {
         .tasks = va(ctx, tasks),
         .group_ends = 0,
         .count = 1u,
         .base_group = 0u,
      };
      begin(ctx);
      bind_push(ctx, ctx->tiny[records_first][mode], &push, sizeof(push));
      vkCmdDispatch(ctx->cmd, 1, 1, 1);
      submit(ctx);
      return;
   }

   const uint32_t grid_count =
      (uint32_t)DIV_ROUND_UP(worst_groups, (uint64_t)group_limit);
   uint32_t *grids = reserve(ctx, grid_count * HK_AGX3_REFIT_GRID_BYTES, 16);
   const struct hk_agx3_refit_direct_grid_args grid_args = {
      .tasks = va(ctx, tasks),
      .group_ends = va(ctx, group_ends),
      .grid = va(ctx, grids),
      .count = count,
      .max_groups = group_limit,
      .grid_count = grid_count,
   };
   begin(ctx);
   bind_push(ctx, ctx->direct_grid, &grid_args, sizeof(grid_args));
   vkCmdDispatch(ctx->cmd, 1, 1, 1);
   submit(ctx);

   uint32_t expected_total = 0;
   for (uint32_t i = 0; i < count; ++i) {
      const uint32_t expected =
         MAX2(1u, DIV_ROUND_UP(ases[i].clusters, HK_AGX3_NODE_JOBS_PER_GROUP));
      const struct hk_agx3_refit_direct_source *src = &tasks[i].source;
      assert(src->first_group == expected_total);
      assert(src->retained == (ases[i].meta->retained_bytes
                                 ? va(ctx, ases[i].image) + ases[i].retained_offset
                                 : 0));
      assert(src->job_count == ases[i].jobs);
      assert(src->active_leaves == ases[i].active);
      assert(src->leaf_jobs == ases[i].clusters);
      expected_total += expected;
      assert(group_ends[i] == expected_total);
   }

   begin(ctx);
   for (uint32_t s = 0; s < grid_count; ++s) {
      const uint32_t *g = grids + s * (HK_AGX3_REFIT_GRID_BYTES / 4u);
      const uint32_t start = s * group_limit;
      const uint32_t expect_groups =
         expected_total > start ? MIN2(expected_total - start, group_limit) : 0u;
      assert(g[0] == expect_groups * HK_AGX3_REFIT_ENCODE_GROUP_SIZE);
      assert(g[1] == 1u && g[2] == 1u);
      assert(g[3] == HK_AGX3_REFIT_ENCODE_GROUP_SIZE);
      assert(g[4] == 1u && g[5] == 1u);
      if (expect_groups) {
         const struct hk_agx3_refit_direct_batch_args push = {
            .tasks = va(ctx, tasks),
            .group_ends = va(ctx, group_ends),
            .count = count,
            .base_group = start,
         };
         bind_push(ctx, ctx->direct[records_first][mode], &push, sizeof(push));
         vkCmdDispatch(ctx->cmd, expect_groups, 1, 1);
      }
   }
   submit(ctx);
}

static void
update_vertices(struct gen1_as *as, uint32_t phase, float scale, bool include_nans)
{
   const bool rev0 = as->geoms[0].index_format != VK_INDEX_TYPE_NONE_KHR;
   write_geom_vertices(as->vertices0, as->half0, as->n0, 0, rev0, phase, scale,
                       include_nans);
   if (as->geometry_count > 1)
      write_geom_vertices(as->vertices1, as->half1, as->n1, as->n0, true, phase,
                          scale, include_nans);
}

static void
test_single_tiny_no_grid(struct context *ctx, enum refit_mode mode,
                         bool records_first)
{
   ctx->used = 0;
   struct gen1_as as;
   setup_as(ctx, &as, mode, 4, 4, false, false, 7, 11, records_first);
   for (uint32_t phase = 1; phase <= 3; ++phase) {
      update_vertices(&as, phase, 1.0f, phase == 2);
      run_reference_build(ctx, &as, records_first);
      run_batch_refit(ctx, &as, 1, mode, records_first, false, phase == 3, 17);
      verify_arrivals_zero(&as);
      verify_image_matches_ref(ctx, &as);
      if (phase != 3)
         assert(as.status[0] == HK_AGX3_LEAF_SUCCESS);
   }
}

static void
test_mixed_size_batch(struct context *ctx, enum refit_mode mode,
                      bool records_first)
{
   ctx->used = 0;
   enum { NUM = 5 };
   static const struct {
      uint32_t active, capacity, slot_bias, res_id;
      bool multiple, skewed;
   } specs[NUM] = {
      {    0,    8,  0,  3, false, false },
      {    1,    1,  5,  4, false, false },
      {   13,   13, 13,  5, true,  false },
      {  257,  257,  9,  6, true,  true  }, /* depth 33 (> 16 levels!) */
      { 8500, 8500, 21,  7, true,  false }, /* > 8192 leaves! */
   };
   struct gen1_as ases[NUM];
   for (unsigned i = 0; i < NUM; ++i) {
      setup_as(ctx, &ases[i], mode, specs[i].active, specs[i].capacity,
               specs[i].multiple, specs[i].skewed, specs[i].slot_bias,
               specs[i].res_id, records_first);
   }

   /* Three consecutive refits (phase 2 tests NaN inactive triangles, phase 3
    * tests production status == 0). */
   for (uint32_t phase = 1; phase <= 3; ++phase) {
      for (unsigned i = 0; i < NUM; ++i) {
         update_vertices(&ases[i], phase, 1.0f, phase == 2);
         run_reference_build(ctx, &ases[i], records_first);
      }
      run_batch_refit(ctx, ases, NUM, mode, records_first, true,
                      phase == 3, REFIT_GROUP_LIMIT);
      for (unsigned i = 0; i < NUM; ++i) {
         verify_arrivals_zero(&ases[i]);
         verify_image_matches_ref(ctx, &ases[i]);
         if (phase != 3) {
            for (uint32_t j = 0; j < ases[i].jobs; ++j)
               assert(ases[i].status[j] == HK_AGX3_LEAF_SUCCESS);
         }
      }
   }
   printf("gen1_direct_refit batch ok: records_first=%u mode=%u (0, 1, 13, 257 skewed, 8500)\n",
          records_first, mode);
}

/* Cross both the subgroup search window and the 64-task grid scan.
 * Uneven work counts and slices exercise starts in the middle of a task. */
static void
test_multi_chunk_batch(struct context *ctx)
{
   ctx->used = 0;
   enum { NUM = HK_AGX3_REFIT_GROUP_SIZE + 3 };
   struct gen1_as ases[NUM];
   for (unsigned i = 0; i < NUM; ++i) {
      const uint32_t n = 1 + (i * 17) % 97;
      setup_as(ctx, &ases[i], MODE_F32, n, n, false, false, i, i + 1, true);
      update_vertices(&ases[i], 1, 1.0f, false);
      run_reference_build(ctx, &ases[i], true);
   }
   run_batch_refit(ctx, ases, NUM, MODE_F32, true, true, true, REFIT_GROUP_LIMIT);
   for (unsigned i = 0; i < NUM; ++i) {
      verify_arrivals_zero(&ases[i]);
      verify_image_matches_ref(ctx, &ases[i]);
   }
}

static void
test_refused_and_recovery(struct context *ctx, bool records_first)
{
   ctx->used = 0;
   struct gen1_as as;
   setup_as(ctx, &as, MODE_F32, 257, 257, true, true, 3, 19, records_first);

   /* Huge surface area (area overflows f32 -> clamped reciprocal). */
   update_vertices(&as, 1, 1e19f, false);
   run_reference_build(ctx, &as, records_first);
   run_batch_refit(ctx, &as, 1, MODE_F32, records_first, true, false, REFIT_GROUP_LIMIT);
   verify_arrivals_zero(&as);
   verify_image_matches_ref(ctx, &as);

   /* Overflowing bounds (hi - origin_down(lo) == +inf -> refused header,
    * readiness == 0, NaN bounds, AND every arrival counter still reset to 0!). */
   update_vertices(&as, 2, 1e38f, false);
   run_batch_refit(ctx, &as, 1, MODE_F32, records_first, true, false, REFIT_GROUP_LIMIT);
   assert(*as.env_status != HK_AGX3_LEAF_SUCCESS);
   const uint32_t *hdr = (const uint32_t *)as.image;
   assert(hdr[160 / 4] == 0u); /* readiness == 0 */
   for (unsigned i = 0; i < 6; ++i)
      assert(hdr[80 / 4 + i] == 0x7fc00000u); /* NaN bounds */
   verify_arrivals_zero(&as);

   /* Immediate valid refit on the same BLAS recovers cleanly bit-for-bit! */
   update_vertices(&as, 3, 1.0f, true);
   run_reference_build(ctx, &as, records_first);
   run_batch_refit(ctx, &as, 1, MODE_F32, records_first, true, false, REFIT_GROUP_LIMIT);
   verify_arrivals_zero(&as);
   verify_image_matches_ref(ctx, &as);
   printf("gen1_direct_refit refused+recovery ok: records_first=%u\n", records_first);
}

static void
test_invalid_metadata_and_bounds(struct context *ctx)
{
   for (unsigned mode_case = 0; mode_case < 3; ++mode_case) {
      for (unsigned use_grid = 0; use_grid < 2; ++use_grid) {
         ctx->used = 0;
         struct gen1_as as;
         setup_as(ctx, &as, MODE_F32, 8, 8, false, false, 1, 7, true);
         if (mode_case == 0)
            as.meta->version = 0;
         else if (mode_case == 1)
            as.meta->native_base = 0;
         else {
            struct hk_agx3_retained_state *saved =
               (void *)(as.image + as.retained_offset);
            saved->job_count = as.nodes + 1;
         }

         struct hk_agx3_refit_direct_task *task =
            reserve(ctx, sizeof(*task), 8);
         uint32_t *group_ends = reserve(ctx, sizeof(uint32_t), 8);
         uint32_t *grid = reserve(ctx, HK_AGX3_REFIT_GRID_BYTES, 8);
         *as.env_status = UINT32_MAX;
         memset(as.image, 0xcc, as.retained_offset);
         *task = (struct hk_agx3_refit_direct_task){
            .metadata = va(ctx, as.meta),
            .bounds = va(ctx, as.bounds),
            .output_bvh = va(ctx, as.image),
            .status = va(ctx, as.status),
            .envelope_status = va(ctx, as.env_status),
            .geometries = va(ctx, as.geoms),
            .geometry_count = as.geometry_count,
            .slot_bias = as.slot_bias,
            .leaf_bound = as.capacity,
            .node_bound = as.nodes,
            .resource_id = as.resource_id,
            .build_flags = BUILD_FLAGS,
         };

         if (use_grid) {
            const struct hk_agx3_refit_direct_grid_args gargs = {
               .tasks = va(ctx, task),
               .group_ends = va(ctx, group_ends),
               .grid = va(ctx, grid),
               .count = 1u,
               .max_groups = REFIT_GROUP_LIMIT,
               .grid_count = 1u,
            };
            begin(ctx);
            bind_push(ctx, ctx->direct_grid, &gargs, sizeof(gargs));
            vkCmdDispatch(ctx->cmd, 1, 1, 1);
            barrier(ctx);
            const struct hk_agx3_refit_direct_batch_args bargs = {
               .tasks = va(ctx, task),
               .group_ends = va(ctx, group_ends),
               .count = 1u,
               .base_group = 0u,
            };
            bind_push(ctx, ctx->direct[1][MODE_F32], &bargs, sizeof(bargs));
            vkCmdDispatch(ctx->cmd, 1, 1, 1);
            submit(ctx);
            assert(task->source.retained == 0);
            assert(task->source.job_count == 0);
            assert(task->source.leaf_jobs == 0);
         } else {
            const struct hk_agx3_refit_direct_batch_args bargs = {
               .tasks = va(ctx, task),
               .group_ends = 0,
               .count = 1u,
               .base_group = 0u,
            };
            begin(ctx);
            bind_push(ctx, ctx->tiny[1][MODE_F32], &bargs, sizeof(bargs));
            vkCmdDispatch(ctx->cmd, 1, 1, 1);
            submit(ctx);
         }
         assert(*as.env_status == HK_AGX3_LEAF_SUCCESS);
         const uint32_t *hdr = (const uint32_t *)as.image;
         assert(hdr[160 / 4] == 0u);
         for (unsigned i = 0; i < 6; ++i)
            assert(hdr[80 / 4 + i] == 0x7fc00000u);
      }
   }
   puts("gen1_direct_refit invalid metadata+bounds ok");
}

static void
write_pair_vertex(void *dst, bool half, uint32_t idx, float x, float y, float z)
{
   if (half) {
      uint16_t *h = (uint16_t *)dst + idx * 4u;
      h[0] = _mesa_float_to_half(x);
      h[1] = _mesa_float_to_half(y);
      h[2] = _mesa_float_to_half(z);
      h[3] = _mesa_float_to_half(1.0f);
   } else {
      float *f = (float *)dst + idx * 4u;
      f[0] = x;
      f[1] = y;
      f[2] = z;
      f[3] = 1.0f;
   }
}

static void
read_pair_vertex(const void *src, bool half, uint32_t idx, const float *xform,
                 float out[3])
{
   float p[3];
   if (half) {
      const uint16_t *h = (const uint16_t *)src + idx * 4u;
      p[0] = _mesa_half_to_float(h[0]);
      p[1] = _mesa_half_to_float(h[1]);
      p[2] = _mesa_half_to_float(h[2]);
   } else {
      const float *f = (const float *)src + idx * 4u;
      p[0] = f[0];
      p[1] = f[1];
      p[2] = f[2];
   }
   if (xform) {
      out[0] = xform[0] * p[0] + xform[1] * p[1] + xform[2] * p[2] + xform[3];
      out[1] = xform[4] * p[0] + xform[5] * p[1] + xform[6] * p[2] + xform[7];
      out[2] = xform[8] * p[0] + xform[9] * p[1] + xform[10] * p[2] + xform[11];
   } else {
      out[0] = p[0];
      out[1] = p[1];
      out[2] = p[2];
   }
}

static void
verify_images_bit_exact(const uint8_t *img_a, uint64_t va_a,
                        const struct libagx_gen1_as_metadata *meta_a,
                        const uint8_t *img_b, uint64_t va_b,
                        const struct libagx_gen1_as_metadata *meta_b,
                        const char *tag)
{
   assert(meta_a->image_bytes == meta_b->image_bytes);
   assert(meta_a->retained_offset == meta_b->retained_offset);
   assert(meta_a->retained_bytes == meta_b->retained_bytes);
   assert(meta_a->storage_bytes == meta_b->storage_bytes);
   assert(meta_a->build_flags == meta_b->build_flags);
   assert(meta_a->leaf_bound == meta_b->leaf_bound);
   assert(meta_a->node_bound == meta_b->node_bound);
   assert(meta_a->geometry_type == meta_b->geometry_type);
   assert(meta_a->resource_id == meta_b->resource_id);
   assert(meta_a->version == meta_b->version);
   assert(meta_a->native_base == va_a);
   assert(meta_b->native_base == va_b);

   const uint64_t *a = (const uint64_t *)img_a;
   const uint64_t *b = (const uint64_t *)img_b;
   assert(meta_a->image_bytes % 8u == 0u);
   for (uint64_t w = 0; w < meta_a->image_bytes / 8u; ++w) {
      if (w == 18u) {
         assert(a[w] == va_a && b[w] == va_b);
         continue;
      }
      if (a[w] != b[w]) {
         fprintf(stderr, "PAIRED MISMATCH [%s] byte=+%llu: a=0x%016llx b=0x%016llx\n",
                 tag, (unsigned long long)(w * 8u),
                 (unsigned long long)a[w], (unsigned long long)b[w]);
         abort();
      }
   }
}

/* End-to-end paired-quad refit test on GEN1 (blocks-first and records-first):
 *   - 32 triangles across 2 geometries:
 *       geom 0 (UINT16 indexed, opaque, 24 tris):
 *         - 9 indexed shared-edge quads covering all 9 (ea, eb) edge rotations,
 *         - 1 split-seam pair with coincident build-time coords but distinct
 *           vertex indices (must NOT be paired so diverging refits stay exact),
 *         - 4 unpaired singletons;
 *       geom 1 (VK_INDEX_TYPE_NONE_KHR, non-opaque, 8 tris):
 *         - 4 coincident-coordinate pairs (must NOT be paired).
 *   - Runs the real fused planner with pair_geometries, initial paired leaf
 *     encode + retained save, then 4 refit phases (vertex deformation +
 *     transform update + split-seam divergence, single-side & both-side NaN
 *     deactivation, recovery, and null status).
 *   - Verifies bit-exact parity across direct refit, placed-triangle refit
 *     (agx3_refit_leaf + agx3_leaf REFIT_TRIANGLES + agx3_refit_top), IR refit
 *     (agx3_leaf REFIT + agx3_refit_top), and full reference rebuilds. */
static void
test_paired_quad_refit(struct context *ctx, enum refit_mode mode,
                       bool records_first)
{
   ctx->used = 0;
   enum {
      LEAVES = 32,
      G0_PRIMS = 24,
      G1_PRIMS = 8,
      G0_VERTS = 9 * 4 + 6 + 4 * 3, /* 54 indexed vertices */
      G1_VERTS = G1_PRIMS * 3,      /* 24 non-indexed vertices */
      INTERNAL = LEAVES - 1,
      QUAD_FLAGS = VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR |
                   VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR,
   };
   const bool half = mode == MODE_F16;
   const uint32_t slot_bias = 5;
   const uint32_t resource_id = 23;

   struct hk_agx3_as_layout layout;
   assert(hk_gen1_as_layout_init_no_qtb(LEAVES, records_first, &layout));
   const uint32_t nodes = layout.node_bound;
   const uint32_t root_offset = LEAVES * sizeof(struct vk_ir_triangle_node);
   const uint32_t box_bytes = (nodes - LEAVES) * sizeof(struct vk_ir_box_node);
   const uint64_t retained_offset = align64(layout.as_bytes, 8);
   const uint64_t retained_bytes = HK_AGX3_RETAINED_BYTES((uint64_t)nodes, LEAVES);
   const uint64_t total_bytes = retained_offset + retained_bytes;

   uint8_t *img_direct = reserve(ctx, total_bytes, 64);
   uint8_t *img_placed = reserve(ctx, total_bytes, 64);
   uint8_t *img_ir = reserve(ctx, total_bytes, 64);
   uint8_t *img_ref = reserve(ctx, total_bytes, 64);
   struct libagx_gen1_as_metadata *meta_direct = reserve(ctx, sizeof(*meta_direct), 8);
   struct libagx_gen1_as_metadata *meta_placed = reserve(ctx, sizeof(*meta_placed), 8);
   struct libagx_gen1_as_metadata *meta_ir = reserve(ctx, sizeof(*meta_ir), 8);
   struct libagx_gen1_as_metadata *meta_ref = reserve(ctx, sizeof(*meta_ref), 8);

   uint8_t *ir = reserve(ctx, root_offset + box_bytes, 16);
   struct vk_ir_header *header = reserve(ctx, sizeof(*header), 16);
   struct hk_agx3_plan_node *plan_nodes = reserve(ctx, nodes * sizeof(*plan_nodes), 16);
   struct hk_agx3_leaf_job *plan_jobs = reserve(ctx, nodes * sizeof(*plan_jobs), 16);
   struct hk_agx3_plan_state *plan_state = reserve(ctx, sizeof(*plan_state), 16);
   struct hk_agx3_envelope_job *env_job = reserve(ctx, sizeof(*env_job), 16);
   struct vk_aabb *bounds = reserve(ctx, nodes * sizeof(*bounds), 16);
   uint32_t *status = reserve(ctx, nodes * sizeof(uint32_t), 16);
   uint32_t *env_status = reserve(ctx, sizeof(uint32_t), 16);
   uint32_t *ref_env_status = reserve(ctx, sizeof(uint32_t), 16);
   uint32_t *save_ids = reserve(ctx, nodes * sizeof(uint32_t), 4);
   uint32_t *counters = reserve(ctx, nodes * sizeof(uint32_t), 4);
   struct hk_agx3_refit_state *refit_state = reserve(ctx, sizeof(*refit_state), 16);
   struct hk_agx3_refit_triangle *placed_tris =
      reserve(ctx, LEAVES * sizeof(*placed_tris), 16);

   void *verts0 = reserve(ctx, G0_VERTS * (half ? 8u : 16u), 16);
   void *verts1 = reserve(ctx, G1_VERTS * (half ? 8u : 16u), 16);
   uint16_t *idx0 = reserve(ctx, G0_PRIMS * 3u * sizeof(uint16_t), 4);
   float *xform = reserve(ctx, 12 * sizeof(float), 16);

   /* Build index buffer for geom 0: 9 quads (all 9 ea/eb rotations), 1 split-seam
    * pair with distinct indices, 4 unpaired singletons. */
   for (uint32_t q = 0; q < 9; ++q) {
      const uint32_t ea = q / 3u, eb = q % 3u;
      const uint16_t base = (uint16_t)(q * 4u);
      uint16_t *ia = &idx0[(q * 2u) * 3u];
      uint16_t *ib = &idx0[(q * 2u + 1u) * 3u];
      ia[(ea + 2u) % 3u] = base + 0u;
      ia[ea]             = base + 1u;
      ia[(ea + 1u) % 3u] = base + 2u;
      ib[eb]             = base + 2u;
      ib[(eb + 1u) % 3u] = base + 1u;
      ib[(eb + 2u) % 3u] = base + 3u;
   }
   for (uint32_t i = 0; i < 6; ++i)
      idx0[18u * 3u + i] = (uint16_t)(36u + i);
   for (uint32_t s = 0; s < 4; ++s) {
      for (uint32_t v = 0; v < 3; ++v)
         idx0[(20u + s) * 3u + v] = (uint16_t)(42u + s * 3u + v);
   }

   struct vk_bvh_geometry_data *geoms = reserve(ctx, 2 * sizeof(*geoms), 8);
   geoms[0] = (struct vk_bvh_geometry_data){
      .data = va(ctx, verts0),
      .geometry_id = 0u | VK_GEOMETRY_OPAQUE,
      .transform = mode == MODE_GENERIC ? va(ctx, xform) : 0,
      .stride = half ? 8 : 16,
      .indices = va(ctx, idx0),
      .index_format = VK_INDEX_TYPE_UINT16,
      .vertex_format = half ? VK_FORMAT_R16G16B16A16_SFLOAT
                            : VK_FORMAT_R32G32B32A32_SFLOAT,
      .first_id = 0,
   };
   geoms[1] = (struct vk_bvh_geometry_data){
      .data = va(ctx, verts1),
      .geometry_id = 1u,
      .transform = 0,
      .stride = half ? 8 : 16,
      .indices = 0,
      .index_format = VK_INDEX_TYPE_NONE_KHR,
      .vertex_format = half ? VK_FORMAT_R16G16B16A16_SFLOAT
                            : VK_FORMAT_R32G32B32A32_SFLOAT,
      .first_id = G0_PRIMS,
   };

   struct hk_agx3_pair_geometry *pair_geoms =
      reserve(ctx, 2 * sizeof(*pair_geoms), 8);
   pair_geoms[0] = (struct hk_agx3_pair_geometry){
      .indices = va(ctx, idx0),
      .index_format = VK_INDEX_TYPE_UINT16,
   };
   pair_geoms[1] = (struct hk_agx3_pair_geometry){
      .indices = 0,
      .index_format = VK_INDEX_TYPE_NONE_KHR,
   };

   /* Populate vertices + IR for a given phase (0 = initial build, 1..4 = refits). */
   for (uint32_t phase = 0; phase <= 4; ++phase) {
      const float shift = (float)phase * 0.75f;
      const float diverge = phase == 0 ? 0.0f : 0.375f * (float)phase;
      xform[0] = 1.0f + 0.125f * (float)phase;
      xform[1] = 0.0f;
      xform[2] = 0.0f;
      xform[3] = 0.5f * (float)phase;
      xform[4] = 0.0f;
      xform[5] = 1.0f;
      xform[6] = 0.0f;
      xform[7] = -0.25f * (float)phase;
      xform[8] = 0.0f;
      xform[9] = 0.0f;
      xform[10] = 1.0f;
      xform[11] = 0.25f * (float)phase;

      /* 9 indexed quads (4 unique vertices each). */
      for (uint32_t q = 0; q < 9; ++q) {
         const float bx = (float)q * 4.0f + shift;
         const float by = (float)(q % 3u) * 2.5f - shift * 0.5f;
         const float bz = (float)(q / 3u) * 3.0f + shift * 0.25f;
         float v[4][3] = {
            { bx,        by,        bz        },
            { bx + 1.0f, by + 0.25f, bz + 0.5f },
            { bx + 0.5f, by + 1.5f, bz + 0.25f },
            { bx + 1.75f, by + 1.25f, bz + 1.0f },
         };
         if (phase == 2) {
            if (q == 0 || q == 5)
               v[0][0] = NAN; /* A inactive, B active */
            if (q == 1 || q == 7)
               v[3][0] = NAN; /* A active, B inactive */
            if (q == 2)
               v[1][0] = NAN; /* shared edge NaN -> both inactive */
            if (q == 4) {
               v[0][0] = NAN; /* both outer vertices NaN -> both inactive */
               v[3][0] = NAN;
            }
         }
         for (uint32_t k = 0; k < 4; ++k)
            write_pair_vertex(verts0, half, q * 4u + k, v[k][0], v[k][1], v[k][2]);
      }

      /* Split-seam pair (prims 18, 19): coincident at phase 0, diverging later. */
      write_pair_vertex(verts0, half, 36, 40.0f + shift, 0.0f, 0.0f);
      write_pair_vertex(verts0, half, 37, 41.0f + shift, 0.0f, 0.0f);
      write_pair_vertex(verts0, half, 38, 40.5f + shift, 1.0f, 0.0f);
      write_pair_vertex(verts0, half, 39, 40.5f + shift + diverge, 1.0f, 0.0f);
      write_pair_vertex(verts0, half, 40, 41.0f + shift + diverge, 0.0f, 0.0f);
      write_pair_vertex(verts0, half, 41, 41.5f + shift + diverge, 1.0f, 0.5f);

      /* 4 unpaired singletons (prims 20..23). */
      for (uint32_t s = 0; s < 4; ++s) {
         const float bx = 50.0f + (float)s * 3.0f + shift;
         const bool nan_s = phase == 2 && s == 0;
         write_pair_vertex(verts0, half, 42 + s * 3u + 0u,
                           nan_s ? NAN : bx, 0.0f, 0.0f);
         write_pair_vertex(verts0, half, 42 + s * 3u + 1u, bx + 1.0f, 0.25f, 0.0f);
         write_pair_vertex(verts0, half, 42 + s * 3u + 2u, bx + 0.25f, 1.0f, 0.5f);
      }

      /* Geom 1 (non-indexed): 4 coincident pairs at phase 0, diverging later. */
      for (uint32_t p = 0; p < 4; ++p) {
         const float bx = -20.0f - (float)p * 4.0f - shift;
         const uint32_t base = p * 6u;
         write_pair_vertex(verts1, half, base + 0u, bx,        0.0f, 0.0f);
         write_pair_vertex(verts1, half, base + 1u, bx + 1.0f, 0.0f, 0.0f);
         write_pair_vertex(verts1, half, base + 2u, bx + 0.5f, 1.0f, 0.0f);
         write_pair_vertex(verts1, half, base + 3u, bx + 0.5f, 1.0f + diverge, 0.0f);
         write_pair_vertex(verts1, half, base + 4u, bx + 1.0f, 0.0f + diverge, 0.0f);
         write_pair_vertex(verts1, half, base + 5u, bx + 1.5f, 1.0f + diverge, 0.5f);
      }

      /* Rebuild IR leaves + balanced binary internal boxes (children preserved). */
      struct vk_ir_triangle_node *ir_tris = (void *)ir;
      for (uint32_t p = 0; p < LEAVES; ++p) {
         const bool g1 = p >= G0_PRIMS;
         const uint32_t local = g1 ? (p - G0_PRIMS) : p;
         float coords[3][3];
         bool inactive = false;
         for (uint32_t v = 0; v < 3; ++v) {
            const uint32_t vi = g1 ? (local * 3u + v) : idx0[local * 3u + v];
            read_pair_vertex(g1 ? verts1 : verts0, half, vi,
                             (!g1 && mode == MODE_GENERIC) ? xform : NULL,
                             coords[v]);
            if (isnan(coords[v][0]) || isnan(coords[v][1]) || isnan(coords[v][2]))
               inactive = true;
         }
         if (inactive)
            memset(coords, 0, sizeof(coords));
         struct vk_ir_triangle_node *leaf = &ir_tris[p];
         memset(leaf, 0, sizeof(*leaf));
         float lo3[3], hi3[3];
         for (unsigned a = 0; a < 3; ++a) {
            lo3[a] = fminf(coords[0][a], fminf(coords[1][a], coords[2][a]));
            hi3[a] = fmaxf(coords[0][a], fmaxf(coords[1][a], coords[2][a]));
         }
         memcpy(&leaf->base.aabb.min, lo3, sizeof(lo3));
         memcpy(&leaf->base.aabb.max, hi3, sizeof(hi3));
         for (unsigned v = 0; v < 3; ++v)
            for (unsigned a = 0; a < 3; ++a)
               leaf->coords[v][a] = coords[v][a];
         leaf->triangle_id = local;
         leaf->geometry_id_and_flags = g1 ? 1u : (0u | VK_GEOMETRY_OPAQUE);
      }

      /* Balanced binary tree over 32 leaves:
       *   level 0: boxes 0..15 over leaves (0,1)..(30,31)
       *   level 1: boxes 16..23 over boxes (0,1)..(14,15)
       *   level 2: boxes 24..27 over boxes (16,17)..(22,23)
       *   level 3: boxes 28..29 over boxes (24,25)..(26,27)
       *   level 4: box 30 (root) over boxes (28,29). */
      struct vk_ir_box_node *boxes = (void *)(ir + root_offset);
      for (uint32_t b = 0; b < INTERNAL; ++b) {
         uint32_t c0, c1;
         if (b < 16u) {
            c0 = (b * 2u) * sizeof(struct vk_ir_triangle_node) | vk_ir_node_triangle;
            c1 = (b * 2u + 1u) * sizeof(struct vk_ir_triangle_node) | vk_ir_node_triangle;
         } else {
            const uint32_t base = (b - 16u) * 2u;
            c0 = (root_offset + base * sizeof(struct vk_ir_box_node)) | vk_ir_node_internal;
            c1 = (root_offset + (base + 1u) * sizeof(struct vk_ir_box_node)) | vk_ir_node_internal;
         }
         const struct vk_ir_node *n0 = (const void *)(ir + (c0 & ~3u));
         const struct vk_ir_node *n1 = (const void *)(ir + (c1 & ~3u));
         float lo[3], hi[3];
         for (unsigned a = 0; a < 3; ++a) {
            lo[a] = fminf(n0->aabb.min.x * (a == 0) + n0->aabb.min.y * (a == 1) + n0->aabb.min.z * (a == 2),
                          n1->aabb.min.x * (a == 0) + n1->aabb.min.y * (a == 1) + n1->aabb.min.z * (a == 2));
            hi[a] = fmaxf(n0->aabb.max.x * (a == 0) + n0->aabb.max.y * (a == 1) + n0->aabb.max.z * (a == 2),
                          n1->aabb.max.x * (a == 0) + n1->aabb.max.y * (a == 1) + n1->aabb.max.z * (a == 2));
         }
         if (phase == 0) {
            memset(&boxes[b], 0, sizeof(boxes[b]));
            boxes[b].children[0] = c0;
            boxes[b].children[1] = c1;
            boxes[b].bvh_offset = VK_UNKNOWN_BVH_OFFSET;
         }
         boxes[b].base.aabb.min.x = lo[0];
         boxes[b].base.aabb.min.y = lo[1];
         boxes[b].base.aabb.min.z = lo[2];
         boxes[b].base.aabb.max.x = hi[0];
         boxes[b].base.aabb.max.y = hi[1];
         boxes[b].base.aabb.max.z = hi[2];
      }
      header->active_leaf_count = LEAVES;
      header->ir_internal_node_count = INTERNAL;

      if (phase == 0) {
         /* Initial build: run fused planner (pairs + area + pair_geometries),
          * paired leaf encode, envelope, and retained save. */
         const struct hk_agx3_plan_args pargs = {
            .intermediate_bvh = va(ctx, ir),
            .header = va(ctx, header),
            .nodes = va(ctx, plan_nodes),
            .jobs = va(ctx, plan_jobs),
            .envelope = va(ctx, env_job),
            .state = va(ctx, plan_state),
            .output_bvh = va(ctx, img_direct),
            .root_offset = root_offset,
            .leaf_bound = LEAVES,
            .node_bound = nodes,
            .slot_bound = layout.slot_bound,
            .phase = 0,
            .resource_id = resource_id,
            .geometry_type = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
            .build_flags = QUAD_FLAGS,
            .metadata = va(ctx, meta_direct),
            .retained_offset = retained_offset,
            .pair_geometries = va(ctx, pair_geoms),
            .keep_retained = 0,
            .pairs = 1,
            .homogeneous_opacity = 0,
            .records_first = records_first ? 1u : 0u,
         };
         memset(img_direct + retained_offset, 0x5a, retained_bytes);
         begin(ctx);
         bind_push(ctx, ctx->plan_fused_pairs_area, &pargs, sizeof(pargs));
         vkCmdDispatch(ctx->cmd, 1, 1, 1);
         barrier(ctx);
         submit(ctx);

         assert(plan_state->error == 0u);
         assert(plan_state->job_count > 0u);

         /* Exactly the 9 indexed shared-edge quads must be paired; split-seam
          * and non-indexed coincident pairs must stay unpaired. */
         uint32_t paired_children = 0;
         for (uint32_t j = 0; j < plan_state->job_count; ++j) {
            if (plan_jobs[j].node_kind != HK_AGX3_NODE_LEAF)
               continue;
            for (uint32_t c = 0; c < plan_jobs[j].child_count; ++c) {
               if (plan_jobs[j].triangle_offsets[c] & HK_AGX3_LEAF_PAIR_OFFSET)
                  ++paired_children;
            }
         }
         assert(paired_children == 9u);

         begin(ctx);
         const struct hk_agx3_leaf_args largs = {
            .jobs = va(ctx, plan_jobs),
            .status = va(ctx, status),
            .job_count = plan_state->job_count,
            .counts = va(ctx, plan_state),
            .leaf_bound = LEAVES,
            .slot_bias = slot_bias,
         };
         bind_push(ctx, ctx->leaf_pairs[records_first], &largs, sizeof(largs));
         vkCmdDispatch(ctx->cmd,
                       DIV_ROUND_UP(plan_state->job_count, HK_AGX3_NODE_JOBS_PER_GROUP),
                       1, 1);
         barrier(ctx);
         const struct hk_agx3_envelope_args eargs = {
            .jobs = va(ctx, env_job),
            .status = va(ctx, env_status),
            .job_count = 1,
            .reserved = 2,
            .metadata = va(ctx, meta_direct),
            .ir_header = va(ctx, header),
            .retained_offset = retained_offset,
            .build_flags = QUAD_FLAGS,
            .node_bound = nodes,
            .keep_retained = 0,
            .refit = 0,
         };
         bind_push(ctx, ctx->envelope, &eargs, sizeof(eargs));
         vkCmdDispatch(ctx->cmd, 1, 1, 1);
         barrier(ctx);

         static const uint32_t phases[] = {
            HK_AGX3_REFIT_SAVE, HK_AGX3_REFIT_NUMBER,
            HK_AGX3_REFIT_COUNT_LEVELS, HK_AGX3_REFIT_LIST_LEVELS,
         };
         for (unsigned p = 0; p < ARRAY_SIZE(phases); ++p) {
            const struct hk_agx3_refit_args rargs = {
               .retained = va(ctx, img_direct) + retained_offset,
               .intermediate_bvh = va(ctx, ir),
               .header = va(ctx, header),
               .plan_nodes = va(ctx, plan_nodes),
               .plan_jobs = va(ctx, plan_jobs),
               .plan_state = va(ctx, plan_state),
               .output_bvh = va(ctx, img_direct),
               .root_offset = root_offset,
               .leaf_bound = LEAVES,
               .node_bound = nodes,
               .phase = phases[p],
               .geometry_type = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
               .status = va(ctx, save_ids),
            };
            bind_push(ctx, ctx->refit, &rargs, sizeof(rargs));
            vkCmdDispatch(ctx->cmd,
                          DIV_ROUND_UP(nodes, HK_AGX3_REFIT_GROUP_SIZE), 1, 1);
            barrier(ctx);
         }
         submit(ctx);

         assert(*env_status == HK_AGX3_LEAF_SUCCESS);
         assert(plan_state->saved_offsets == LEAVES);
         const struct hk_agx3_retained_state *saved =
            (const void *)(img_direct + retained_offset);
         assert(saved->active_leaves == LEAVES);
         assert(saved->job_count == plan_state->job_count);
         const struct hk_agx3_retained_job *recs =
            (const void *)(img_direct + retained_offset +
                           HK_AGX3_RETAINED_STATE_BYTES);
         uint32_t mask_bits = 0;
         for (uint32_t j = 0; j < saved->leaf_jobs; ++j)
            mask_bits += __builtin_popcount((recs[j].kind_count >> 8) & 0xffu);
         assert(mask_bits == 9u);

         /* Copy initial image + metadata for the two non-direct refit arms. */
         memcpy(img_placed, img_direct, total_bytes);
         memcpy(img_ir, img_direct, total_bytes);
         *meta_placed = *meta_direct;
         meta_placed->native_base = va(ctx, img_placed);
         *meta_ir = *meta_direct;
         meta_ir->native_base = va(ctx, img_ir);
         continue;
      }

      const uint32_t jobs = plan_state->job_count;
      const struct hk_agx3_retained_state *saved =
         (const void *)(img_direct + retained_offset);
      const uint32_t leaf_jobs = saved->leaf_jobs;

      /* 1. Direct refit (agx3_direct_refit.comp). */
      struct hk_agx3_refit_direct_task *dtask = reserve(ctx, sizeof(*dtask), 8);
      uint32_t *dends = reserve(ctx, sizeof(uint32_t), 8);
      uint32_t *dgrid = reserve(ctx, HK_AGX3_REFIT_GRID_BYTES, 16);
      memset(img_direct, 0xcc, retained_offset);
      memset(status, 0xff, nodes * sizeof(uint32_t));
      *env_status = UINT32_MAX;
      *dtask = (struct hk_agx3_refit_direct_task){
         .metadata = va(ctx, meta_direct),
         .bounds = va(ctx, bounds),
         .output_bvh = va(ctx, img_direct),
         .status = phase == 4 ? 0 : va(ctx, status),
         .envelope_status = va(ctx, env_status),
         .geometries = va(ctx, geoms),
         .geometry_count = 2,
         .slot_bias = slot_bias,
         .leaf_bound = LEAVES,
         .node_bound = nodes,
         .resource_id = resource_id,
         .build_flags = QUAD_FLAGS,
      };
      const struct hk_agx3_refit_direct_grid_args dg_args = {
         .tasks = va(ctx, dtask),
         .group_ends = va(ctx, dends),
         .grid = va(ctx, dgrid),
         .count = 1,
         .max_groups = REFIT_GROUP_LIMIT,
         .grid_count = 1,
      };
      const struct hk_agx3_refit_direct_batch_args db_args = {
         .tasks = va(ctx, dtask),
         .group_ends = va(ctx, dends),
         .count = 1,
         .base_group = 0,
      };
      begin(ctx);
      bind_push(ctx, ctx->direct_grid, &dg_args, sizeof(dg_args));
      vkCmdDispatch(ctx->cmd, 1, 1, 1);
      barrier(ctx);
      bind_push(ctx, ctx->direct[records_first][mode], &db_args, sizeof(db_args));
      vkCmdDispatch(ctx->cmd,
                    MAX2(1u, DIV_ROUND_UP(leaf_jobs, HK_AGX3_NODE_JOBS_PER_GROUP)),
                    1, 1);
      submit(ctx);
      assert(*env_status == HK_AGX3_LEAF_SUCCESS);
      if (phase != 4) {
         for (uint32_t j = 0; j < jobs; ++j)
            assert(status[j] == HK_AGX3_LEAF_SUCCESS);
      }
      const uint32_t *arrivals =
         (const uint32_t *)(img_direct + retained_offset +
                            HK_AGX3_RETAINED_ARRIVALS(jobs, LEAVES));
      for (uint32_t j = 0; j < jobs; ++j)
         assert(arrivals[j] == 0u);

      /* 2. Non-direct placed-triangle refit:
       *    PREPARE -> agx3_refit_leaf (both geoms) -> agx3_leaf REFIT_TRIANGLES
       *    -> agx3_refit_top. */
      memset(img_placed, 0xcc, retained_offset);
      memset(status, 0xff, nodes * sizeof(uint32_t));
      *env_status = UINT32_MAX;
      begin(ctx);
      const struct hk_agx3_refit_args prep_placed = {
         .retained = va(ctx, img_placed) + retained_offset,
         .metadata = va(ctx, meta_placed),
         .intermediate_bvh = va(ctx, ir),
         .header = va(ctx, header),
         .output_bvh = va(ctx, img_placed),
         .refit = va(ctx, refit_state),
         .counters = va(ctx, counters),
         .bounds = va(ctx, bounds),
         .leaf_bound = LEAVES,
         .node_bound = nodes,
         .phase = HK_AGX3_REFIT_PREPARE,
         .geometry_type = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
         .resource_id = resource_id,
      };
      bind_push(ctx, ctx->refit, &prep_placed, sizeof(prep_placed));
      vkCmdDispatch(ctx->cmd, DIV_ROUND_UP(nodes, HK_AGX3_REFIT_GROUP_SIZE), 1, 1);
      barrier(ctx);
      for (unsigned g = 0; g < 2; ++g) {
         const struct hk_agx3_refit_leaf_args rl_args = {
            .metadata = va(ctx, meta_placed),
            .triangles = va(ctx, placed_tris),
            .geometry = geoms[g],
            .primitive_count = g == 0 ? G0_PRIMS : G1_PRIMS,
         };
         bind_push(ctx, ctx->refit_leaf, &rl_args, sizeof(rl_args));
         vkCmdDispatch(ctx->cmd, 1, 1, 1);
      }
      barrier(ctx);
      const struct hk_agx3_refit_encode_args enc_placed = {
         .refit = va(ctx, refit_state),
         .intermediate_bvh = va(ctx, ir),
         .output_bvh = va(ctx, img_placed),
         .bounds = va(ctx, bounds),
         .status = va(ctx, status),
         .triangles = va(ctx, placed_tris),
         .slot_bias = slot_bias,
      };
      bind_push(ctx, ctx->refit_encode_tri[records_first], &enc_placed,
                sizeof(enc_placed));
      vkCmdDispatch(ctx->cmd,
                    MAX2(1u, DIV_ROUND_UP(leaf_jobs, HK_AGX3_NODE_JOBS_PER_GROUP)),
                    1, 1);
      barrier(ctx);
      const struct hk_agx3_refit_top_args top_placed = {
         .refit = va(ctx, refit_state),
         .counters = va(ctx, counters),
         .bounds = va(ctx, bounds),
         .output_bvh = va(ctx, img_placed),
         .status = va(ctx, status),
         .envelope_status = va(ctx, env_status),
         .metadata = va(ctx, meta_placed),
         .header = va(ctx, header),
         .retained_offset = retained_offset,
         .leaf_bound = LEAVES,
         .node_bound = nodes,
         .slot_bias = slot_bias,
         .resource_id = resource_id,
         .geometry_type = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
         .build_flags = QUAD_FLAGS,
         .top_levels = HK_AGX3_REFIT_LEVELS,
         .flags = HK_AGX3_REFIT_TOP_KEEP_RETAINED | HK_AGX3_REFIT_TOP_NO_LEAVES,
      };
      bind_push(ctx, ctx->refit_top, &top_placed, sizeof(top_placed));
      vkCmdDispatch(ctx->cmd, 1, 1, 1);
      submit(ctx);
      assert(*env_status == HK_AGX3_LEAF_SUCCESS);
      verify_images_bit_exact(img_direct, va(ctx, img_direct), meta_direct,
                              img_placed, va(ctx, img_placed), meta_placed,
                              "direct vs placed");

      /* 3. Non-direct IR-leaf refit (triangles == 0, indirect fallback path):
       *    PREPARE -> agx3_leaf REFIT (reading IR leaves) -> agx3_refit_top. */
      memset(img_ir, 0xcc, retained_offset);
      memset(status, 0xff, nodes * sizeof(uint32_t));
      *env_status = UINT32_MAX;
      begin(ctx);
      const struct hk_agx3_refit_args prep_ir = {
         .retained = va(ctx, img_ir) + retained_offset,
         .metadata = va(ctx, meta_ir),
         .intermediate_bvh = va(ctx, ir),
         .header = va(ctx, header),
         .output_bvh = va(ctx, img_ir),
         .refit = va(ctx, refit_state),
         .counters = va(ctx, counters),
         .bounds = va(ctx, bounds),
         .leaf_bound = LEAVES,
         .node_bound = nodes,
         .phase = HK_AGX3_REFIT_PREPARE,
         .geometry_type = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
         .resource_id = resource_id,
      };
      bind_push(ctx, ctx->refit, &prep_ir, sizeof(prep_ir));
      vkCmdDispatch(ctx->cmd, DIV_ROUND_UP(nodes, HK_AGX3_REFIT_GROUP_SIZE), 1, 1);
      barrier(ctx);
      const struct hk_agx3_refit_encode_args enc_ir = {
         .refit = va(ctx, refit_state),
         .intermediate_bvh = va(ctx, ir),
         .output_bvh = va(ctx, img_ir),
         .bounds = va(ctx, bounds),
         .status = va(ctx, status),
         .triangles = 0,
         .slot_bias = slot_bias,
      };
      bind_push(ctx, ctx->refit_encode[records_first], &enc_ir, sizeof(enc_ir));
      vkCmdDispatch(ctx->cmd,
                    MAX2(1u, DIV_ROUND_UP(leaf_jobs, HK_AGX3_NODE_JOBS_PER_GROUP)),
                    1, 1);
      barrier(ctx);
      const struct hk_agx3_refit_top_args top_ir = {
         .refit = va(ctx, refit_state),
         .counters = va(ctx, counters),
         .bounds = va(ctx, bounds),
         .output_bvh = va(ctx, img_ir),
         .status = va(ctx, status),
         .envelope_status = va(ctx, env_status),
         .metadata = va(ctx, meta_ir),
         .header = va(ctx, header),
         .retained_offset = retained_offset,
         .leaf_bound = LEAVES,
         .node_bound = nodes,
         .slot_bias = slot_bias,
         .resource_id = resource_id,
         .geometry_type = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
         .build_flags = QUAD_FLAGS,
         .top_levels = HK_AGX3_REFIT_LEVELS,
         .flags = HK_AGX3_REFIT_TOP_KEEP_RETAINED,
      };
      bind_push(ctx, ctx->refit_top, &top_ir, sizeof(top_ir));
      vkCmdDispatch(ctx->cmd, 1, 1, 1);
      submit(ctx);
      assert(*env_status == HK_AGX3_LEAF_SUCCESS);
      verify_images_bit_exact(img_direct, va(ctx, img_direct), meta_direct,
                              img_ir, va(ctx, img_ir), meta_ir,
                              "direct vs ir");

      /* 4. On all-active phases, compare against a fresh paired full build! */
      if (phase != 2) {
         for (uint32_t j = 0; j < jobs; ++j)
            plan_jobs[j].output_bvh = va(ctx, img_ref);
         env_job->output_bvh = va(ctx, img_ref);
         memset(img_ref, 0, retained_offset);
         memset(status, 0xff, nodes * sizeof(uint32_t));
         *ref_env_status = UINT32_MAX;
         begin(ctx);
         const struct hk_agx3_leaf_args ref_largs = {
            .jobs = va(ctx, plan_jobs),
            .status = va(ctx, status),
            .job_count = jobs,
            .counts = va(ctx, plan_state),
            .leaf_bound = LEAVES,
            .slot_bias = slot_bias,
         };
         bind_push(ctx, ctx->leaf_pairs[records_first], &ref_largs,
                   sizeof(ref_largs));
         vkCmdDispatch(ctx->cmd,
                       DIV_ROUND_UP(jobs, HK_AGX3_NODE_JOBS_PER_GROUP), 1, 1);
         barrier(ctx);
         const struct hk_agx3_envelope_args ref_eargs = {
            .jobs = va(ctx, env_job),
            .status = va(ctx, ref_env_status),
            .job_count = 1,
            .reserved = 2,
            .metadata = va(ctx, meta_ref),
            .ir_header = va(ctx, header),
            .retained_offset = retained_offset,
            .build_flags = QUAD_FLAGS,
            .node_bound = nodes,
            .keep_retained = 0,
            .refit = 0,
         };
         bind_push(ctx, ctx->envelope, &ref_eargs, sizeof(ref_eargs));
         vkCmdDispatch(ctx->cmd, 1, 1, 1);
         submit(ctx);
         assert(*ref_env_status == HK_AGX3_LEAF_SUCCESS);
         verify_images_bit_exact(img_direct, va(ctx, img_direct), meta_direct,
                                 img_ref, va(ctx, img_ref), meta_ref,
                                 "direct vs fresh full paired build");
         for (uint32_t j = 0; j < jobs; ++j)
            plan_jobs[j].output_bvh = va(ctx, img_direct);
         env_job->output_bvh = va(ctx, img_direct);
      } else {
         /* Phase 2: explicitly inspect emitted 64B records for half-inactive
          * and both-inactive quads to verify exact primitive IDs, rotations,
          * and repeated-v2 degenerate half-quads. */
         const struct hk_agx3_retained_job *recs =
            (const void *)(img_direct + retained_offset +
                           HK_AGX3_RETAINED_STATE_BYTES);
         const uint32_t *offs =
            (const void *)(img_direct + retained_offset +
                           HK_AGX3_RETAINED_OFFSETS(jobs));
         unsigned checked_quads = 0;
         for (uint32_t j = 0; j < leaf_jobs; ++j) {
            const uint32_t cnt = recs[j].kind_count & 15u;
            const uint32_t pmask = (recs[j].kind_count >> 8) & 0xffu;
            const uint32_t blocks =
               records_first ? 0u : HK_AGX3_M5_QTB_BLOCK_COUNT(cnt);
            uint32_t cursor = recs[j].first;
            for (uint32_t lane = 0; lane < cnt; ++lane) {
               if (!((pmask >> lane) & 1u)) {
                  ++cursor;
                  continue;
               }
               const uint32_t r0 = offs[cursor];
               const uint32_t r1 = offs[cursor + 1u];
               cursor += 2u;
               const uint32_t ea = r0 & 3u, eb = r1 & 3u;
               const uint32_t p0 = (r0 & ~3u) / sizeof(struct vk_ir_triangle_node);
               const uint32_t p1 = (r1 & ~3u) / sizeof(struct vk_ir_triangle_node);
               const uint32_t q = p0 / 2u;
               assert(p0 == q * 2u && p1 == q * 2u + 1u);
               const uint32_t slot =
                  recs[j].child_slot +
                  (records_first
                      ? HK_AGX3_LEAF_RECORD_SLOT_RECORDS_FIRST(0u, lane)
                      : HK_AGX3_LEAF_RECORD_SLOT_BLOCKS_FIRST(blocks, lane));
               const uint32_t *rec = (const uint32_t *)(img_direct + slot * 64u);
               const uint32_t prim0 = rec[14], prim1 = rec[15];
               if (q == 0 || q == 5) {
                  /* A inactive, B active: stored as unpaired B with rot eb. */
                  assert(prim0 == (p1 | (eb << 30)) && prim1 == prim0);
                  assert(rec[3] == rec[4] && rec[7] == rec[8] && rec[11] == rec[12]);
               } else if (q == 1 || q == 7) {
                  /* A active, B inactive: stored as unpaired A with rot (ea+2)%3. */
                  assert(prim0 == (p0 | (((ea + 2u) % 3u) << 30)) && prim1 == prim0);
                  assert(rec[3] == rec[4] && rec[7] == rec[8] && rec[11] == rec[12]);
               } else if (q == 2 || q == 4) {
                  /* Both inactive: zeroed record. */
                  assert(prim0 == p0 && prim1 == p0);
                  for (unsigned w = 1; w <= 12; ++w)
                     assert(rec[w] == 0u);
               } else {
                  /* Both active: full paired quad. */
                  assert(prim0 == (p0 | (((ea + 2u) % 3u) << 30)));
                  assert(prim1 == (p1 | (eb << 30)));
               }
               ++checked_quads;
            }
         }
         assert(checked_quads == 9u);
      }
   }
   printf("gen1_paired_quad_refit ok: records_first=%u mode=%u\n",
          records_first, mode);
}

int
main(void)
{
   struct context ctx = {0};
   if (!init(&ctx)) {
      puts("A Vulkan CPU device with clustered subgroups of 8 to 32 lanes is required");
      return 77;
   }

   for (unsigned rf = 0; rf < 2; ++rf) {
      for (enum refit_mode mode = MODE_GENERIC; mode < MODE_COUNT; ++mode) {
         test_single_tiny_no_grid(&ctx, mode, rf != 0);
         test_mixed_size_batch(&ctx, mode, rf != 0);
         test_paired_quad_refit(&ctx, mode, rf != 0);
      }
      test_refused_and_recovery(&ctx, rf != 0);
   }

   test_multi_chunk_batch(&ctx);
   test_invalid_metadata_and_bounds(&ctx);
   finish(&ctx);
   puts("PASS hk_gen1_direct_refit");
   return 0;
}
