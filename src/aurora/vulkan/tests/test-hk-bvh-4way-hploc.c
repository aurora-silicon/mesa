/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * End-to-end SPIR-V execution test for:
 *  1. 4-way merge Morton sort (key32, key64, packed64; phase_dispatch &
 *     persistent modes; random, duplicate, all-equal, reverse, inactive keys).
 *  2. H-PLOC shared-edge quad pairing & mixed-opacity separation (valid tree,
 *     zero presplit self-pairing, higher quad pairing, fewer mixed clusters).
 *  3. TLAS instances-only range-batched leaf builder bit-for-bit parity with
 *     the generic range-batched leaf builder.
 */
#undef NDEBUG
#include "bvh/hk_build_interface.h"
#include "bvh/vk_bvh_defines.h"
#include "hk_agx3_as_layout.h"
#include "libagx/gen1_as_metadata.h"
#include "util/half_float.h"
#include "util/macros.h"
#include "util/u_math.h"
#include <assert.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

static const uint32_t morton_sort_32_spv[] = {
#include "vulkan/runtime/bvh/morton_sort_32.spv.h"
};
static const uint32_t morton_sort_64_spv[] = {
#include "vulkan/runtime/bvh/morton_sort_64.spv.h"
};
static const uint32_t morton_sort_packed64_spv[] = {
#include "vulkan/runtime/bvh/morton_sort_packed64.spv.h"
};
static const uint32_t hploc_spv[] = {
#include "vulkan/runtime/bvh/hploc_internal.spv.h"
};
static const uint32_t hploc_shuffle_spv[] = {
#include "vulkan/runtime/bvh/hploc_internal_shuffle.spv.h"
};
static const uint32_t gen1_range_batch_leaf_spv[] = {
#include "bvh/hk_agx3_gen1_range_batch_build_leaf.spv.h"
};
static const uint32_t gen1_range_batch_leaf_instances_spv[] = {
#include "bvh/hk_agx3_gen1_range_batch_build_leaf_instances.spv.h"
};
static const uint32_t gen1_plan_spv[] = {
#include "bvh/hk_agx3_gen1_plan.spv.h"
};
static const uint32_t gen1_plan_pairs_spv[] = {
#include "bvh/hk_agx3_gen1_plan_pairs.spv.h"
};
static const uint32_t gen1_plan_collapse_spv[] = {
#include "bvh/hk_agx3_gen1_plan_collapse.spv.h"
};
static const uint32_t gen1_plan_fused_area_spv[] = {
#include "bvh/hk_agx3_gen1_plan_fused_area.spv.h"
};
static const uint32_t gen1_plan_fused_pairs_area_spv[] = {
#include "bvh/hk_agx3_gen1_plan_fused_pairs_area.spv.h"
};
static const uint32_t gen1_leaf_spv[] = {
#include "bvh/hk_agx3_gen1_leaf.spv.h"
};
static const uint32_t gen1_leaf_pairs_spv[] = {
#include "bvh/hk_agx3_gen1_leaf_pairs.spv.h"
};
static const uint32_t gen1_leaf_rf_spv[] = {
#include "bvh/hk_agx3_gen1_leaf_records_first.spv.h"
};
static const uint32_t gen1_leaf_pairs_rf_spv[] = {
#include "bvh/hk_agx3_gen1_leaf_pairs_records_first.spv.h"
};
static const uint32_t gen1_envelope_spv[] = {
#include "bvh/hk_agx3_gen1_envelope.spv.h"
};
static const uint32_t gen1_refit_spv[] = {
#include "bvh/hk_agx3_refit.spv.h"
};
static const uint32_t gen1_direct_spv[] = {
#include "bvh/hk_agx3_direct_refit.spv.h"
};
static const uint32_t gen1_direct_f32_spv[] = {
#include "bvh/hk_agx3_direct_refit_f32.spv.h"
};
static const uint32_t gen1_direct_f16_spv[] = {
#include "bvh/hk_agx3_direct_refit_f16.spv.h"
};
static const uint32_t gen1_direct_rf_spv[] = {
#include "bvh/hk_agx3_direct_refit_records_first.spv.h"
};
static const uint32_t gen1_direct_rf_f32_spv[] = {
#include "bvh/hk_agx3_direct_refit_records_first_f32.spv.h"
};
static const uint32_t gen1_direct_rf_f16_spv[] = {
#include "bvh/hk_agx3_direct_refit_records_first_f16.spv.h"
};

#define VK_OK(call) do { VkResult _r = (call); assert(_r == VK_SUCCESS); } while (0)
#define ARENA_BYTES (64u * 1024u * 1024u)
#define PUSH_BYTES  256u

struct hk_leaf_geom_task {
   struct leaf_args leaf;
   uint32_t count;
   uint32_t pad;
};

struct hk_leaf_range_batch_consts {
   uint64_t tasks;
   uint64_t group_ends;
   uint32_t task_count;
   uint32_t base_group;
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
   uint8_t *map;
   uint64_t address;
   size_t used;
   uint32_t subgroup_size;
   uint32_t max_shared_bytes;
   bool is_cpu;
};

static uint32_t
rng_next(uint32_t *state)
{
   uint32_t x = *state;
   x ^= x << 13;
   x ^= x >> 17;
   x ^= x << 5;
   *state = x;
   return x;
}

static float
rng_f01(uint32_t *state)
{
   return (float)(rng_next(state) >> 8) * (1.0f / 16777216.0f);
}

static int32_t
to_emulated_float(float f)
{
   uint32_t bits;
   memcpy(&bits, &f, sizeof(bits));
   if (bits & 0x80000000u)
      bits ^= 0x7fffffffu;
   return (int32_t)bits;
}

static uint32_t
pack_ir_id(uint32_t offset, uint32_t type)
{
   assert((offset & 3u) == 0u);
   return offset | (type & 3u);
}

static uint32_t
ir_id_offset(uint32_t id)
{
   return id & ~3u;
}

static uint32_t
ir_id_type(uint32_t id)
{
   return id & 3u;
}

static void *
alloc_arena(struct context *ctx, size_t bytes, size_t align, uint64_t *gpu)
{
   const uint64_t aligned = ALIGN_POT(ctx->address + ctx->used, align);
   const size_t offset = (size_t)(aligned - ctx->address);
   assert(offset + bytes <= ARENA_BYTES);
   ctx->used = offset + bytes;
   *gpu = aligned;
   return memset(ctx->map + offset, 0, bytes);
}

#define GUARD_WORDS 8u
#define MAX_GUARDS 64u

struct guard_rec {
   uint64_t *pre;
   uint64_t *post;
   uint64_t pattern;
   const char *name;
};

struct guard_set {
   struct guard_rec recs[MAX_GUARDS];
   unsigned count;
};

static void *
alloc_guarded(struct context *ctx, size_t bytes, size_t align, uint64_t *gpu,
              struct guard_set *guards, const char *name)
{
   assert(guards->count < MAX_GUARDS);
   const size_t guard_bytes = MAX2(align, (size_t)GUARD_WORDS * sizeof(uint64_t));
   const size_t payload_bytes = ALIGN_POT(MAX2(bytes, (size_t)8u), 8u);
   const size_t total = guard_bytes + payload_bytes + guard_bytes;
   uint64_t base_gpu = 0;
   uint8_t *base = alloc_arena(ctx, total, MAX2(align, (size_t)64u), &base_gpu);
   uint64_t *pre = (uint64_t *)(base + guard_bytes - GUARD_WORDS * sizeof(uint64_t));
   uint64_t *post = (uint64_t *)(base + guard_bytes + payload_bytes);
   const uint64_t pat =
      0xdeadbeefcafebabeULL ^ ((uint64_t)(guards->count + 1u) * 0x9e3779b97f4a7c15ULL);
   for (unsigned i = 0; i < GUARD_WORDS; ++i) {
      pre[i] = pat ^ (uint64_t)i;
      post[i] = ~pat ^ (uint64_t)i;
   }
   guards->recs[guards->count++] = (struct guard_rec){
      .pre = pre,
      .post = post,
      .pattern = pat,
      .name = name,
   };
   *gpu = base_gpu + guard_bytes;
   return base + guard_bytes;
}

static void
check_guards(const struct guard_set *guards)
{
   for (unsigned g = 0; g < guards->count; ++g) {
      const struct guard_rec *r = &guards->recs[g];
      for (unsigned i = 0; i < GUARD_WORDS; ++i) {
         if (r->pre[i] != (r->pattern ^ (uint64_t)i)) {
            fprintf(stderr, "GUARD PRE-OOB on %s word %u: got 0x%016llx expect 0x%016llx\n",
                    r->name, i, (unsigned long long)r->pre[i],
                    (unsigned long long)(r->pattern ^ (uint64_t)i));
            abort();
         }
         if (r->post[i] != (~r->pattern ^ (uint64_t)i)) {
            fprintf(stderr, "GUARD POST-OOB on %s word %u: got 0x%016llx expect 0x%016llx\n",
                    r->name, i, (unsigned long long)r->post[i],
                    (unsigned long long)(~r->pattern ^ (uint64_t)i));
            abort();
         }
      }
   }
}

static bool
device_usable(VkPhysicalDevice dev, bool require_cpu, uint32_t *family,
              uint32_t *subgroup_size, uint32_t *max_shared, bool *is_cpu)
{
   const VkSubgroupFeatureFlags required =
      VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT |
      VK_SUBGROUP_FEATURE_BALLOT_BIT | VK_SUBGROUP_FEATURE_SHUFFLE_BIT |
      VK_SUBGROUP_FEATURE_CLUSTERED_BIT | VK_SUBGROUP_FEATURE_VOTE_BIT;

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
   vkGetPhysicalDeviceProperties2(dev, &props);
   vkGetPhysicalDeviceFeatures2(dev, &features);

   if (require_cpu && props.properties.deviceType != VK_PHYSICAL_DEVICE_TYPE_CPU)
      return false;
   if (props.properties.apiVersion < VK_API_VERSION_1_2 ||
       props.properties.limits.maxPushConstantsSize < PUSH_BYTES ||
       props.properties.limits.maxComputeWorkGroupSize[0] < 512 ||
       props.properties.limits.maxComputeWorkGroupInvocations < 512 ||
       props.properties.limits.maxComputeSharedMemorySize < 16384 ||
       !(subgroup.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) ||
       (subgroup.supportedOperations & required) != required ||
       subgroup.subgroupSize < 8 || subgroup.subgroupSize > 64 ||
       !features.features.shaderInt16 || !features.features.shaderInt64 ||
       !f11.storageBuffer16BitAccess || !f12.storageBuffer8BitAccess ||
       !f12.shaderInt8 || !f12.bufferDeviceAddress || !f12.scalarBlockLayout ||
       !f12.vulkanMemoryModel || !f12.vulkanMemoryModelDeviceScope ||
       !f12.vulkanMemoryModelAvailabilityVisibilityChains)
      return false;

   uint32_t qcount = 0;
   vkGetPhysicalDeviceQueueFamilyProperties(dev, &qcount, NULL);
   VkQueueFamilyProperties *queues = calloc(qcount, sizeof(*queues));
   assert(queues || !qcount);
   if (qcount)
      vkGetPhysicalDeviceQueueFamilyProperties(dev, &qcount, queues);
   bool found = false;
   for (uint32_t q = 0; q < qcount; ++q) {
      if (queues[q].queueFlags & VK_QUEUE_COMPUTE_BIT) {
         *family = q;
         *subgroup_size = subgroup.subgroupSize;
         *max_shared = props.properties.limits.maxComputeSharedMemorySize;
         *is_cpu = props.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU;
         printf("Executing BVH 4-way/H-PLOC SPIR-V on %s (subgroupSize=%u, shared=%uB)\n",
                props.properties.deviceName, subgroup.subgroupSize, *max_shared);
         found = true;
         break;
      }
   }
   free(queues);
   return found;
}

static bool
init(struct context *ctx)
{
   const VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .apiVersion = VK_API_VERSION_1_2,
   };
   const VkInstanceCreateInfo inst = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app,
   };
   if (vkCreateInstance(&inst, NULL, &ctx->instance) != VK_SUCCESS)
      return false;

   uint32_t count = 0;
   VK_OK(vkEnumeratePhysicalDevices(ctx->instance, &count, NULL));
   VkPhysicalDevice *devices = calloc(count, sizeof(*devices));
   assert(devices || !count);
   if (count)
      VK_OK(vkEnumeratePhysicalDevices(ctx->instance, &count, devices));

   uint32_t family = 0;
   /* Prefer Lavapipe CPU (CI), fall back to any conformant Vulkan 1.2 device. */
   for (unsigned pass = 0; pass < 2 && !ctx->physical; ++pass) {
      for (uint32_t i = 0; i < count && !ctx->physical; ++i) {
         if (device_usable(devices[i], pass == 0, &family, &ctx->subgroup_size,
                           &ctx->max_shared_bytes, &ctx->is_cpu))
            ctx->physical = devices[i];
      }
   }
   free(devices);
   if (!ctx->physical) {
      vkDestroyInstance(ctx->instance, NULL);
      return false;
   }

   const float prio = 1.0f;
   const VkDeviceQueueCreateInfo qinfo = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueFamilyIndex = family,
      .queueCount = 1,
      .pQueuePriorities = &prio,
   };
   const VkPhysicalDeviceVulkan12Features f12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .storageBuffer8BitAccess = VK_TRUE,
      .shaderInt8 = VK_TRUE,
      .bufferDeviceAddress = VK_TRUE,
      .scalarBlockLayout = VK_TRUE,
      .vulkanMemoryModel = VK_TRUE,
      .vulkanMemoryModelDeviceScope = VK_TRUE,
      .vulkanMemoryModelAvailabilityVisibilityChains = VK_TRUE,
   };
   const VkPhysicalDeviceVulkan11Features f11 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
      .pNext = (void *)&f12,
      .storageBuffer16BitAccess = VK_TRUE,
   };
   const VkPhysicalDeviceFeatures features = {
      .shaderInt16 = VK_TRUE,
      .shaderInt64 = VK_TRUE,
   };
   const VkDeviceCreateInfo dinfo = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &f11,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &qinfo,
      .pEnabledFeatures = &features,
   };
   VK_OK(vkCreateDevice(ctx->physical, &dinfo, NULL, &ctx->device));
   vkGetDeviceQueue(ctx->device, family, 0, &ctx->queue);

   const VkCommandPoolCreateInfo pinfo = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .queueFamilyIndex = family,
      .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
   };
   VK_OK(vkCreateCommandPool(ctx->device, &pinfo, NULL, &ctx->pool));
   const VkCommandBufferAllocateInfo ainfo = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = ctx->pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   VK_OK(vkAllocateCommandBuffers(ctx->device, &ainfo, &ctx->cmd));

   const VkBufferCreateInfo binfo = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = ARENA_BYTES,
      .usage = VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
               VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
   };
   VK_OK(vkCreateBuffer(ctx->device, &binfo, NULL, &ctx->buffer));
   VkMemoryRequirements req;
   VkPhysicalDeviceMemoryProperties mem;
   vkGetBufferMemoryRequirements(ctx->device, ctx->buffer, &req);
   vkGetPhysicalDeviceMemoryProperties(ctx->physical, &mem);
   const VkMemoryPropertyFlags want =
      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
   uint32_t mtype = 0;
   while (mtype < mem.memoryTypeCount &&
          (!(req.memoryTypeBits & (1u << mtype)) ||
           (mem.memoryTypes[mtype].propertyFlags & want) != want))
      ++mtype;
   assert(mtype < mem.memoryTypeCount);
   const VkMemoryAllocateFlagsInfo mflags = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
      .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
   };
   const VkMemoryAllocateInfo minfo = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .pNext = &mflags,
      .allocationSize = req.size,
      .memoryTypeIndex = mtype,
   };
   VK_OK(vkAllocateMemory(ctx->device, &minfo, NULL, &ctx->memory));
   VK_OK(vkBindBufferMemory(ctx->device, ctx->buffer, ctx->memory, 0));
   VK_OK(vkMapMemory(ctx->device, ctx->memory, 0, ARENA_BYTES, 0,
                     (void **)&ctx->map));
   const VkBufferDeviceAddressInfo addr_info = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
      .buffer = ctx->buffer,
   };
   ctx->address = vkGetBufferDeviceAddress(ctx->device, &addr_info);
   assert(ctx->address != 0);

   const VkPushConstantRange pc = {
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      .offset = 0,
      .size = PUSH_BYTES,
   };
   const VkPipelineLayoutCreateInfo linfo = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .pushConstantRangeCount = 1,
      .pPushConstantRanges = &pc,
   };
   VK_OK(vkCreatePipelineLayout(ctx->device, &linfo, NULL, &ctx->layout));
   return true;
}

static void
fini(struct context *ctx)
{
   vkDestroyPipelineLayout(ctx->device, ctx->layout, NULL);
   vkUnmapMemory(ctx->device, ctx->memory);
   vkFreeMemory(ctx->device, ctx->memory, NULL);
   vkDestroyBuffer(ctx->device, ctx->buffer, NULL);
   vkDestroyCommandPool(ctx->device, ctx->pool, NULL);
   vkDestroyDevice(ctx->device, NULL);
   vkDestroyInstance(ctx->instance, NULL);
}

static VkPipeline
make_bvh_pipeline(struct context *ctx, const uint32_t *spv, size_t bytes,
                  uint32_t build_flags, uint32_t morton_wg_size,
                  uint32_t morton_kvs_per_thread, bool phase_dispatch)
{
   const VkShaderModuleCreateInfo mod_info = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = bytes,
      .pCode = spv,
   };
   VkShaderModule mod;
   VK_OK(vkCreateShaderModule(ctx->device, &mod_info, NULL, &mod));

   const uint32_t values[7] = {
      ctx->subgroup_size,
      0x50u,
      build_flags,
      0u,
      morton_wg_size,
      morton_kvs_per_thread,
      phase_dispatch ? 1u : 0u,
   };
   const VkSpecializationMapEntry entries[7] = {
      {SUBGROUP_SIZE_ID,              0, 4},
      {BVH_BOUNDS_OFFSET_ID,          4, 4},
      {BUILD_FLAGS_ID,                8, 4},
      {ROOT_FLAGS_OFFSET_ID,         12, 4},
      {MORTON_SORT_WORKGROUP_SIZE_ID,16, 4},
      {MORTON_SORT_KVS_PER_THREAD_ID,20, 4},
      {MORTON_PHASE_DISPATCH_ID,     24, 4},
   };
   const VkSpecializationInfo spec = {
      .mapEntryCount = ARRAY_SIZE(entries),
      .pMapEntries = entries,
      .dataSize = sizeof(values),
      .pData = values,
   };
   const VkComputePipelineCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_COMPUTE_BIT,
         .module = mod,
         .pName = "main",
         .pSpecializationInfo = &spec,
      },
      .layout = ctx->layout,
   };
   VkPipeline pipe;
   VK_OK(vkCreateComputePipelines(ctx->device, VK_NULL_HANDLE, 1, &info, NULL,
                                  &pipe));
   vkDestroyShaderModule(ctx->device, mod, NULL);
   return pipe;
}

static void
dispatch_passes(struct context *ctx, VkPipeline pipe, const void *push_array,
                size_t push_size, uint32_t pass_count, uint32_t groups)
{
   VK_OK(vkResetCommandBuffer(ctx->cmd, 0));
   const VkCommandBufferBeginInfo begin = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
   };
   const VkMemoryBarrier barrier = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
      .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
      .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
   };
   VK_OK(vkBeginCommandBuffer(ctx->cmd, &begin));
   vkCmdBindPipeline(ctx->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
   for (uint32_t p = 0; p < pass_count; ++p) {
      vkCmdPushConstants(ctx->cmd, ctx->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                         push_size, (const uint8_t *)push_array + p * push_size);
      vkCmdDispatch(ctx->cmd, groups, 1, 1);
      if (p + 1 < pass_count) {
         vkCmdPipelineBarrier(ctx->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                              VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1,
                              &barrier, 0, NULL, 0, NULL);
      }
   }
   VK_OK(vkEndCommandBuffer(ctx->cmd));
   const VkSubmitInfo submit = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1,
      .pCommandBuffers = &ctx->cmd,
   };
   VK_OK(vkQueueSubmit(ctx->queue, 1, &submit, VK_NULL_HANDLE));
   VK_OK(vkQueueWaitIdle(ctx->queue));
}

enum key_kind {
   KEY_KIND_32,
   KEY_KIND_64,
   KEY_KIND_PACKED64,
};

enum key_dist {
   DIST_RANDOM_WITH_INACTIVE,
   DIST_HEAVY_DUPES,
   DIST_ALL_EQUAL,
   DIST_REVERSE,
   DIST_ALL_INACTIVE,
};

static void
verify_morton_sort_case(struct context *ctx, enum key_kind kind,
                        uint32_t leaf_count, enum key_dist dist,
                        uint32_t wg_size, uint32_t kvs_per_thread,
                        bool phase_dispatch)
{
   if (kind == KEY_KIND_PACKED64 && leaf_count > VK_PACKED64_MAX_LEAVES)
      return;

   ctx->used = 0;
   struct guard_set guards = {0};
   const uint32_t kvs_per_wg = wg_size * kvs_per_thread;
   const uint32_t wgs = DIV_ROUND_UP(leaf_count, kvs_per_wg);
   const uint32_t passes = ((util_logbase2_ceil(wgs) + 1) >> 1) + 1;

   uint32_t build_flags = VK_BUILD_FLAG_UNIFORM_MORTON;
   const uint32_t *spv = morton_sort_32_spv;
   size_t spv_size = sizeof(morton_sort_32_spv);
   size_t key_bytes = sizeof(struct key32_id_pair);
   if (kind == KEY_KIND_64) {
      build_flags |= VK_BUILD_FLAG_64BIT_KEYS;
      spv = morton_sort_64_spv;
      spv_size = sizeof(morton_sort_64_spv);
      key_bytes = sizeof(struct key64_id_pair);
   } else if (kind == KEY_KIND_PACKED64) {
      build_flags |= VK_BUILD_FLAG_PACKED_64BIT_KEYS;
      if (leaf_count <= VK_PACKED64_MORTON17_MAX_LEAVES)
         build_flags |= VK_BUILD_FLAG_PACKED_64BIT_MORTON17;
      spv = morton_sort_packed64_spv;
      spv_size = sizeof(morton_sort_packed64_spv);
      key_bytes = sizeof(struct key_packed64_pair);
   }

   uint64_t hdr_gpu, bvh_gpu, even_gpu, odd_gpu, counts_gpu, ranges_gpu;
   struct vk_ir_header *hdr =
      alloc_guarded(ctx, sizeof(*hdr), 64, &hdr_gpu, &guards, "sort_hdr");
   struct vk_ir_triangle_node *nodes =
      alloc_guarded(ctx, (size_t)leaf_count * sizeof(*nodes), 64, &bvh_gpu, &guards, "sort_bvh");
   uint8_t *even_buf =
      alloc_guarded(ctx, (size_t)leaf_count * key_bytes, 64, &even_gpu, &guards, "sort_even");
   uint8_t *odd_buf =
      alloc_guarded(ctx, (size_t)leaf_count * key_bytes, 64, &odd_gpu, &guards, "sort_odd");
   struct morton_ready_count *counts =
      alloc_guarded(ctx, (size_t)passes * sizeof(*counts), 64, &counts_gpu, &guards, "sort_counts");
   uint32_t *ranges =
      alloc_guarded(ctx, (size_t)MAX2(leaf_count, 2u) * sizeof(uint32_t), 64, &ranges_gpu, &guards, "sort_ranges");
   (void)counts;

   uint32_t seed = 0x12345678u ^ (leaf_count * 2654435761u) ^ ((uint32_t)dist << 16) ^
                   ((uint32_t)kind << 24);
   uint32_t *init_ids = (uint32_t *)even_buf;
   bool *active = calloc(leaf_count, sizeof(bool));
   assert(active);
   uint32_t active_count = 0;

   float bmin[3] = {INFINITY, INFINITY, INFINITY};
   float bmax[3] = {-INFINITY, -INFINITY, -INFINITY};
   for (uint32_t i = 0; i < leaf_count; ++i) {
      bool is_active = dist != DIST_ALL_INACTIVE;
      if (dist == DIST_RANDOM_WITH_INACTIVE && (rng_next(&seed) % 10u == 0u))
         is_active = false;
      active[i] = is_active;
      if (!is_active) {
         init_ids[i] = VK_BVH_INVALID_NODE;
         continue;
      }
      active_count++;
      init_ids[i] = pack_ir_id(i * (uint32_t)sizeof(*nodes), vk_ir_node_triangle);

      float cx, cy, cz;
      if (dist == DIST_ALL_EQUAL) {
         cx = 3.0f; cy = -2.0f; cz = 5.0f;
      } else if (dist == DIST_HEAVY_DUPES) {
         uint32_t bucket = rng_next(&seed) % 7u;
         cx = (float)bucket * 10.0f;
         cy = (float)((bucket * 3u) % 7u) * 10.0f;
         cz = (float)((bucket * 5u) % 7u) * 10.0f;
      } else if (dist == DIST_REVERSE) {
         float t = (float)(leaf_count - 1u - i);
         cx = t; cy = t * 0.5f; cz = t * 0.25f;
      } else {
         cx = (rng_f01(&seed) - 0.5f) * 1000.0f;
         cy = (rng_f01(&seed) - 0.5f) * 1000.0f;
         cz = (rng_f01(&seed) - 0.5f) * 1000.0f;
      }
      nodes[i].base.aabb.min = (vec3){cx - 0.5f, cy - 0.5f, cz - 0.5f};
      nodes[i].base.aabb.max = (vec3){cx + 0.5f, cy + 0.5f, cz + 0.5f};
      for (unsigned a = 0; a < 3; ++a) {
         float lo = ((float *)&nodes[i].base.aabb.min)[a];
         float hi = ((float *)&nodes[i].base.aabb.max)[a];
         if (lo < bmin[a]) bmin[a] = lo;
         if (hi > bmax[a]) bmax[a] = hi;
      }
   }
   if (active_count == 0) {
      bmin[0] = bmin[1] = bmin[2] = 0.0f;
      bmax[0] = bmax[1] = bmax[2] = 1.0f;
   }
   hdr->active_leaf_count = active_count;
   for (unsigned a = 0; a < 3; ++a) {
      hdr->min_bounds[a] = to_emulated_float(bmin[a]);
      hdr->max_bounds[a] = to_emulated_float(bmax[a]);
   }

   VkPipeline pipe = make_bvh_pipeline(ctx, spv, spv_size, build_flags, wg_size,
                                       kvs_per_thread, phase_dispatch);
   if (phase_dispatch) {
      struct morton_sort_args push[16];
      assert(passes <= ARRAY_SIZE(push));
      for (uint32_t p = 0; p < passes; ++p) {
         push[p] = (struct morton_sort_args){
            .bvh = bvh_gpu,
            .header = hdr_gpu,
            .ids_even = even_gpu,
            .ids_odd = odd_gpu,
            .counts = counts_gpu,
            .hploc_ranges = (p == 0 && leaf_count > 1) ? ranges_gpu : 0,
            .leaf_count = leaf_count,
            .pass = p,
         };
      }
      dispatch_passes(ctx, pipe, push, sizeof(push[0]), passes, wgs);
   } else {
      struct morton_sort_args push = {
         .bvh = bvh_gpu,
         .header = hdr_gpu,
         .ids_even = even_gpu,
         .ids_odd = odd_gpu,
         .counts = counts_gpu,
         .hploc_ranges = leaf_count > 1 ? ranges_gpu : 0,
         .leaf_count = leaf_count,
         .pass = UINT32_MAX,
      };
      dispatch_passes(ctx, pipe, &push, sizeof(push), 1, wgs);
   }
   vkDestroyPipeline(ctx->device, pipe, NULL);
   check_guards(&guards);

   /* Verify hploc_ranges initialized to 0xffffffffu. */
   for (uint32_t i = 0; i + 1 < leaf_count; ++i)
      assert(ranges[i] == 0xffffffffu);

   /* Final output buffer matches parity of passes. */
   const uint8_t *out = (passes & 1u) ? odd_buf : even_buf;
   bool *seen = calloc(leaf_count, sizeof(bool));
   assert(seen);
   uint32_t seen_active = 0;
   uint32_t seen_inactive = 0;

   if (kind == KEY_KIND_32) {
      const struct key32_id_pair *kv = (const struct key32_id_pair *)out;
      for (uint32_t i = 0; i < leaf_count; ++i) {
         if (i > 0)
            assert(kv[i - 1].key <= kv[i].key);
         if (kv[i].id == VK_BVH_INVALID_NODE) {
            assert(kv[i].key == 0xffffffffu);
            seen_inactive++;
         } else {
            assert(seen_inactive == 0);
            assert(ir_id_type(kv[i].id) == vk_ir_node_triangle);
            const uint32_t idx = ir_id_offset(kv[i].id) / (uint32_t)sizeof(*nodes);
            assert(idx < leaf_count && active[idx] && !seen[idx]);
            seen[idx] = true;
            seen_active++;
         }
      }
   } else if (kind == KEY_KIND_64) {
      const struct key64_id_pair *kv = (const struct key64_id_pair *)out;
      for (uint32_t i = 0; i < leaf_count; ++i) {
         const uint64_t k = ((uint64_t)kv[i].key_hi << 32) | kv[i].key_lo;
         if (i > 0) {
            const uint64_t prev = ((uint64_t)kv[i - 1].key_hi << 32) | kv[i - 1].key_lo;
            assert(prev <= k);
         }
         if (kv[i].id == VK_BVH_INVALID_NODE) {
            assert(k == UINT64_MAX);
            seen_inactive++;
         } else {
            assert(seen_inactive == 0);
            assert(ir_id_type(kv[i].id) == vk_ir_node_triangle);
            const uint32_t idx = ir_id_offset(kv[i].id) / (uint32_t)sizeof(*nodes);
            assert(idx < leaf_count && active[idx] && !seen[idx]);
            seen[idx] = true;
            seen_active++;
         }
      }
   } else {
      const struct key_packed64_pair *kv = (const struct key_packed64_pair *)out;
      const uint32_t idx_mask = (leaf_count <= VK_PACKED64_MORTON17_MAX_LEAVES)
                                   ? VK_PACKED64_MORTON17_LEAF_MASK
                                   : 0xffffu;
      for (uint32_t i = 0; i < leaf_count; ++i) {
         const uint64_t k = ((uint64_t)kv[i].hi << 32) | kv[i].lo;
         if (i > 0) {
            const uint64_t prev = ((uint64_t)kv[i - 1].hi << 32) | kv[i - 1].lo;
            assert(prev <= k);
         }
         if (k == UINT64_MAX) {
            seen_inactive++;
         } else {
            assert(seen_inactive == 0);
            const uint32_t idx = kv[i].lo & idx_mask;
            assert(idx < leaf_count && active[idx] && !seen[idx]);
            seen[idx] = true;
            seen_active++;
         }
      }
   }

   assert(seen_active == active_count);
   assert(seen_active + seen_inactive == leaf_count);
   free(seen);
   free(active);
}

static void
test_morton_sort_4way(struct context *ctx)
{
   /* Test with wg_size=256, kvs=4 (1024/WG, fits 16 KiB shared for key64 too)
    * across all 1-WG, 2-WG, 3-WG, 4-WG, 5-WG, 16-WG, 17-WG, 36-WG, 65-WG
    * boundaries, plus production Gen1 config (wg_size=512, kvs=4 = 2048/WG). */
   static const uint32_t edge_sizes[] = {
      1, 2, 3, 17, 257, 1023, 1024, 1025, 2047, 2048, 2049, 3072, 4095, 4096,
      4097, 5000, 16384, 16385, 36709, 65534, 65537, 70000,
   };
   unsigned cases_run = 0;
   for (unsigned k = 0; k < 3; ++k) {
      const enum key_kind kind = (enum key_kind)k;
      for (unsigned s = 0; s < ARRAY_SIZE(edge_sizes); ++s) {
         const uint32_t n = edge_sizes[s];
         if (kind == KEY_KIND_PACKED64 && n > VK_PACKED64_MAX_LEAVES)
            continue;
         verify_morton_sort_case(ctx, kind, n, DIST_RANDOM_WITH_INACTIVE,
                                 256, 4, true);
         cases_run++;
         if (n == 1 || n == 2 || n == 3 || n == 17 || n == 257 || n == 2049) {
            verify_morton_sort_case(ctx, kind, n, DIST_ALL_INACTIVE, 256, 4, true);
            cases_run++;
         }
         if (n == 4096 || n == 5000 || n == 16385 || n == 36709) {
            verify_morton_sort_case(ctx, kind, n, DIST_HEAVY_DUPES, 256, 4, true);
            verify_morton_sort_case(ctx, kind, n, DIST_ALL_EQUAL, 256, 4, true);
            verify_morton_sort_case(ctx, kind, n, DIST_REVERSE, 256, 4, true);
            cases_run += 3;
         } else if (n == 70000) {
            verify_morton_sort_case(ctx, kind, n, DIST_HEAVY_DUPES, 256, 4, true);
            cases_run++;
         }
      }
   }

   /* Production Gen1 workgroup shape (512 * 4 = 2048 keys/WG) at CP2077 TLAS
    * size (36709, 18 WGs -> 4 passes), 65534 (32 WGs -> 4 passes), and 70000
    * (35 WGs, 64-bit key fallback). */
   static const uint32_t prod_sizes[] = {2049, 4096, 8193, 36709, 65534, 70000};
   for (unsigned s = 0; s < ARRAY_SIZE(prod_sizes); ++s) {
      if (prod_sizes[s] <= VK_PACKED64_MAX_LEAVES) {
         verify_morton_sort_case(ctx, KEY_KIND_PACKED64, prod_sizes[s],
                                 DIST_RANDOM_WITH_INACTIVE, 512, 4, true);
         verify_morton_sort_case(ctx, KEY_KIND_PACKED64, prod_sizes[s],
                                 DIST_HEAVY_DUPES, 512, 4, true);
         cases_run += 2;
      } else {
         verify_morton_sort_case(ctx, KEY_KIND_64, prod_sizes[s],
                                 DIST_RANDOM_WITH_INACTIVE, 256, 4, true);
         cases_run++;
      }
      verify_morton_sort_case(ctx, KEY_KIND_32, prod_sizes[s],
                              DIST_RANDOM_WITH_INACTIVE, 512, 4, true);
      cases_run++;
   }

   /* Persistent single-dispatch mode (phase_dispatch=false) for W = 1..4. */
   static const uint32_t persist_sizes[] = {500, 1500, 2500, 4096};
   for (unsigned k = 0; k < 3; ++k) {
      for (unsigned s = 0; s < ARRAY_SIZE(persist_sizes); ++s) {
         verify_morton_sort_case(ctx, (enum key_kind)k, persist_sizes[s],
                                 DIST_RANDOM_WITH_INACTIVE, 256, 4, false);
         verify_morton_sort_case(ctx, (enum key_kind)k, persist_sizes[s],
                                 DIST_HEAVY_DUPES, 256, 4, false);
         cases_run += 2;
      }
   }

   printf("morton_sort 4-way: %u sort cases passed (key32/key64/packed64, phase & persistent)\n",
          cases_run);
}

/* Reversed shared edge check matching hk_agx3_shared_edge() and hploc_internal. */
static bool
tris_share_edge(const struct vk_ir_triangle_node *a,
                const struct vk_ir_triangle_node *b)
{
   if (a->geometry_id_and_flags != b->geometry_id_and_flags ||
       a->triangle_id == b->triangle_id)
      return false;
   for (unsigned ea = 0; ea < 3; ++ea) {
      const float *a0 = a->coords[ea];
      const float *a1 = a->coords[(ea + 1) % 3];
      for (unsigned eb = 0; eb < 3; ++eb) {
         const float *b0 = b->coords[eb];
         const float *b1 = b->coords[(eb + 1) % 3];
         if (a0[0] == b1[0] && a0[1] == b1[1] && a0[2] == b1[2] &&
             a1[0] == b0[0] && a1[1] == b0[1] && a1[2] == b0[2])
            return true;
      }
   }
   return false;
}

struct hploc_metrics {
   uint32_t shared_edge_pairs;
   uint32_t presplit_self_pairs;
   uint32_t mixed_small_clusters;
   uint32_t visited_leaves;
   uint32_t visited_internal;
};

struct hploc_walk_info {
   uint32_t leaves;
   uint32_t opacity_mask;
   struct vk_aabb box;
};

static struct hploc_walk_info
walk_ir_tree(const uint8_t *bvh, uint32_t node_id, uint32_t leaf_count,
             uint32_t internal_base, uint32_t internal_count,
             bool *leaf_seen, bool *internal_seen,
             struct hploc_metrics *metrics)
{
   const uint32_t type = ir_id_type(node_id);
   const uint32_t off = ir_id_offset(node_id);
   if (type == vk_ir_node_triangle) {
      const uint32_t idx = off / (uint32_t)sizeof(struct vk_ir_triangle_node);
      assert(idx < leaf_count && !leaf_seen[idx]);
      leaf_seen[idx] = true;
      metrics->visited_leaves++;
      const struct vk_ir_triangle_node *tri =
         (const struct vk_ir_triangle_node *)(bvh + off);
      return (struct hploc_walk_info){
         .leaves = 1,
         .opacity_mask = (tri->geometry_id_and_flags & VK_GEOMETRY_OPAQUE) ? 2u : 1u,
         .box = tri->base.aabb,
      };
   }

   assert(type == vk_ir_node_internal);
   assert(off >= internal_base);
   const uint32_t idx = (off - internal_base) / (uint32_t)sizeof(struct vk_ir_box_node);
   assert(idx < internal_count && !internal_seen[idx]);
   internal_seen[idx] = true;
   metrics->visited_internal++;

   const struct vk_ir_box_node *box = (const struct vk_ir_box_node *)(bvh + off);
   const uint32_t c0 = box->children[0];
   const uint32_t c1 = box->children[1];
   assert(c0 != VK_BVH_INVALID_NODE && c1 != VK_BVH_INVALID_NODE);

   if (ir_id_type(c0) == vk_ir_node_triangle &&
       ir_id_type(c1) == vk_ir_node_triangle) {
      const struct vk_ir_triangle_node *t0 =
         (const struct vk_ir_triangle_node *)(bvh + ir_id_offset(c0));
      const struct vk_ir_triangle_node *t1 =
         (const struct vk_ir_triangle_node *)(bvh + ir_id_offset(c1));
      if (t0->geometry_id_and_flags == t1->geometry_id_and_flags &&
          t0->triangle_id == t1->triangle_id)
         metrics->presplit_self_pairs++;
      if (tris_share_edge(t0, t1))
         metrics->shared_edge_pairs++;
   }

   const struct hploc_walk_info l =
      walk_ir_tree(bvh, c0, leaf_count, internal_base, internal_count,
                   leaf_seen, internal_seen, metrics);
   const struct hploc_walk_info r =
      walk_ir_tree(bvh, c1, leaf_count, internal_base, internal_count,
                   leaf_seen, internal_seen, metrics);

   const struct hploc_walk_info out = {
      .leaves = l.leaves + r.leaves,
      .opacity_mask = l.opacity_mask | r.opacity_mask,
      .box = {
         .min = {
            fminf(l.box.min.x, r.box.min.x),
            fminf(l.box.min.y, r.box.min.y),
            fminf(l.box.min.z, r.box.min.z),
         },
         .max = {
            fmaxf(l.box.max.x, r.box.max.x),
            fmaxf(l.box.max.y, r.box.max.y),
            fmaxf(l.box.max.z, r.box.max.z),
         },
      },
   };
   /* Parent box must tightly enclose both children. */
   assert(box->base.aabb.min.x <= out.box.min.x + 1e-5f);
   assert(box->base.aabb.min.y <= out.box.min.y + 1e-5f);
   assert(box->base.aabb.min.z <= out.box.min.z + 1e-5f);
   assert(box->base.aabb.max.x >= out.box.max.x - 1e-5f);
   assert(box->base.aabb.max.y >= out.box.max.y - 1e-5f);
   assert(box->base.aabb.max.z >= out.box.max.z - 1e-5f);

   if (out.leaves <= 8u && out.opacity_mask == 3u)
      metrics->mixed_small_clusters++;
   return out;
}

static struct hploc_metrics
run_hploc_grid(struct context *ctx, bool use_shuffle, uint32_t grid_w,
               uint32_t grid_h, uint32_t hploc_extra_flags)
{
   ctx->used = 0;
   struct guard_set guards = {0};
   /* 2 parallel sheared-quad layers (4 tris per cell) + 8 presplit duplicate
    * copies. Each sheared quad's two triangles have offset AABBs so a close
    * parallel layer has a tighter union box than the true shared-edge mate;
    * TRIANGLE_PAIRS must prefer the shared-edge mate while MIXED_OPACITY
    * separates alternating opaque/non-opaque cells. */
   const uint32_t quad_tris = grid_w * grid_h * 4u;
   const uint32_t presplit_dups = 8u;
   const uint32_t leaf_count = quad_tris + presplit_dups;
   const uint32_t internal_count = leaf_count - 1u;
   const uint32_t internal_base = leaf_count * (uint32_t)sizeof(struct vk_ir_triangle_node);
   const size_t bvh_bytes =
      (size_t)internal_base + (size_t)internal_count * sizeof(struct vk_ir_box_node);

   uint64_t hdr_gpu, bvh_gpu, even_gpu, odd_gpu, counts_gpu, ranges_gpu, cids_gpu;
   struct vk_ir_header *hdr =
      alloc_guarded(ctx, sizeof(*hdr), 64, &hdr_gpu, &guards, "hploc_hdr");
   uint8_t *bvh =
      alloc_guarded(ctx, bvh_bytes, 64, &bvh_gpu, &guards, "hploc_bvh");
   uint8_t *even_buf =
      alloc_guarded(ctx, (size_t)leaf_count * sizeof(struct key_packed64_pair), 64, &even_gpu, &guards, "hploc_even");
   alloc_guarded(ctx, (size_t)leaf_count * sizeof(struct key_packed64_pair), 64, &odd_gpu, &guards, "hploc_odd");
   alloc_guarded(ctx, 16 * sizeof(struct morton_ready_count), 64, &counts_gpu, &guards, "hploc_counts");
   alloc_guarded(ctx, (size_t)leaf_count * sizeof(uint32_t), 64, &ranges_gpu, &guards, "hploc_ranges");
   uint32_t *cids =
      alloc_guarded(ctx, (size_t)leaf_count * sizeof(uint32_t), 64, &cids_gpu, &guards, "hploc_cids");

   struct vk_ir_triangle_node *tris = (struct vk_ir_triangle_node *)bvh;
   uint32_t *init_ids = (uint32_t *)even_buf;
   float bmin[3] = {INFINITY, INFINITY, INFINITY};
   float bmax[3] = {-INFINITY, -INFINITY, -INFINITY};

   uint32_t idx = 0;
   for (uint32_t y = 0; y < grid_h; ++y) {
      for (uint32_t x = 0; x < grid_w; ++x) {
         const bool opaque = ((x + y) & 1u) == 0u;
         const float ox = (float)x * 0.75f;
         const float oy = (float)y * 0.75f;
         const uint32_t gflags = opaque ? (0u | VK_GEOMETRY_OPAQUE) : 1u;

         for (uint32_t layer = 0; layer < 2u; ++layer) {
            const float z = (float)layer * 0.02f + (opaque ? 0.0f : 0.005f);
            const float p0[3] = {ox, oy, z};
            const float p1[3] = {ox + 1.0f, oy + 0.2f, z};
            const float p2[3] = {ox + 1.2f, oy + 1.2f, z};
            const float p3[3] = {ox + 0.2f, oy + 1.0f, z};

            /* Triangle 0: (p0, p1, p3) — shared edge p1->p3 */
            struct vk_ir_triangle_node *t0 = &tris[idx];
            memcpy(t0->coords[0], p0, sizeof(p0));
            memcpy(t0->coords[1], p1, sizeof(p1));
            memcpy(t0->coords[2], p3, sizeof(p3));
            t0->base.aabb.min = (vec3){ox, oy, z};
            t0->base.aabb.max = (vec3){ox + 1.0f, oy + 1.0f, z};
            t0->triangle_id = idx;
            t0->geometry_id_and_flags = gflags;
            init_ids[idx] = pack_ir_id(idx * (uint32_t)sizeof(*t0), vk_ir_node_triangle);
            idx++;

            /* Triangle 1: (p1, p2, p3) — reversed shared edge p3->p1 */
            struct vk_ir_triangle_node *t1 = &tris[idx];
            memcpy(t1->coords[0], p1, sizeof(p1));
            memcpy(t1->coords[1], p2, sizeof(p2));
            memcpy(t1->coords[2], p3, sizeof(p3));
            t1->base.aabb.min = (vec3){ox + 0.2f, oy + 0.2f, z};
            t1->base.aabb.max = (vec3){ox + 1.2f, oy + 1.2f, z};
            t1->triangle_id = idx;
            t1->geometry_id_and_flags = gflags;
            init_ids[idx] = pack_ir_id(idx * (uint32_t)sizeof(*t1), vk_ir_node_triangle);
            idx++;
         }
      }
   }

   /* Append presplit copies sharing identical triangle_id and reversed edges
    * (must NEVER be paired with their twin!). */
   for (uint32_t d = 0; d < presplit_dups; ++d) {
      struct vk_ir_triangle_node *dst = &tris[idx];
      *dst = tris[d * 2u];
      /* Offset clip box slightly; keep identical triangle_id & geom flags. */
      dst->base.aabb.min.x += 0.25f;
      dst->base.aabb.max.x += 0.25f;
      init_ids[idx] = pack_ir_id(idx * (uint32_t)sizeof(*dst), vk_ir_node_triangle);
      idx++;
   }
   assert(idx == leaf_count);

   for (uint32_t i = 0; i < leaf_count; ++i) {
      for (unsigned a = 0; a < 3; ++a) {
         float lo = ((float *)&tris[i].base.aabb.min)[a];
         float hi = ((float *)&tris[i].base.aabb.max)[a];
         if (lo < bmin[a]) bmin[a] = lo;
         if (hi > bmax[a]) bmax[a] = hi;
      }
   }
   hdr->active_leaf_count = leaf_count;
   for (unsigned a = 0; a < 3; ++a) {
      hdr->min_bounds[a] = to_emulated_float(bmin[a]);
      hdr->max_bounds[a] = to_emulated_float(bmax[a]);
   }

   uint32_t sort_flags = VK_BUILD_FLAG_PACKED_64BIT_KEYS | VK_BUILD_FLAG_UNIFORM_MORTON;
   if (leaf_count <= VK_PACKED64_MORTON17_MAX_LEAVES)
      sort_flags |= VK_BUILD_FLAG_PACKED_64BIT_MORTON17;
   const uint32_t wg_size = 256u;
   const uint32_t kvs = 4u;
   const uint32_t wgs = DIV_ROUND_UP(leaf_count, wg_size * kvs);
   const uint32_t passes = ((util_logbase2_ceil(wgs) + 1) >> 1) + 1;

   VkPipeline sort_pipe = make_bvh_pipeline(ctx, morton_sort_packed64_spv,
                                            sizeof(morton_sort_packed64_spv),
                                            sort_flags, wg_size, kvs, true);
   struct morton_sort_args spush[8];
   for (uint32_t p = 0; p < passes; ++p) {
      spush[p] = (struct morton_sort_args){
         .bvh = bvh_gpu,
         .header = hdr_gpu,
         .ids_even = even_gpu,
         .ids_odd = odd_gpu,
         .counts = counts_gpu,
         .hploc_ranges = p == 0 ? ranges_gpu : 0,
         .leaf_count = leaf_count,
         .pass = p,
      };
   }
   dispatch_passes(ctx, sort_pipe, spush, sizeof(spush[0]), passes, wgs);
   vkDestroyPipeline(ctx->device, sort_pipe, NULL);

   const uint64_t sorted_ids_gpu = (passes & 1u) ? odd_gpu : even_gpu;
   const uint32_t hploc_flags =
      (sort_flags & VK_PACKED_64BIT_BUILD_FLAGS) | hploc_extra_flags;
   const uint32_t *hspv = use_shuffle ? hploc_shuffle_spv : hploc_spv;
   const size_t hspv_size = use_shuffle ? sizeof(hploc_shuffle_spv) : sizeof(hploc_spv);
   VkPipeline hpipe = make_bvh_pipeline(ctx, hspv, hspv_size, hploc_flags,
                                        wg_size, kvs, true);
   const struct hploc_args hpush = {
      .header = hdr_gpu,
      .bvh = bvh_gpu,
      .ids = sorted_ids_gpu,
      .ranges = ranges_gpu,
      .cluster_ids = cids_gpu,
      .internal_node_base = internal_base,
      .ir_leaf_stride = sizeof(struct vk_ir_triangle_node),
      .ir_leaf_type = vk_ir_node_triangle,
   };
   const uint32_t h_wgs = DIV_ROUND_UP(leaf_count, ctx->subgroup_size);
   dispatch_passes(ctx, hpipe, &hpush, sizeof(hpush), 1, h_wgs);
   vkDestroyPipeline(ctx->device, hpipe, NULL);
   check_guards(&guards);

   assert(hdr->ir_internal_node_count == internal_count);

   bool *leaf_seen = calloc(leaf_count, sizeof(bool));
   bool *internal_seen = calloc(internal_count, sizeof(bool));
   assert(leaf_seen && internal_seen);
   struct hploc_metrics m = {0};
   const uint32_t root_id = cids[0];
   assert(ir_id_type(root_id) == vk_ir_node_internal);
   walk_ir_tree(bvh, root_id, leaf_count, internal_base, internal_count,
                leaf_seen, internal_seen, &m);
   assert(m.visited_leaves == leaf_count);
   assert(m.visited_internal == internal_count);
   free(leaf_seen);
   free(internal_seen);
   return m;
}

static void
test_hploc_pairs_and_opacity(struct context *ctx)
{
   for (unsigned shuf = 0; shuf < 2; ++shuf) {
      /* On Lavapipe (subgroupSize=8), HPLOC_SHUFFLE_SEARCH still runs cleanly. */
      const uint32_t gw = shuf ? 8u : 12u;
      const uint32_t gh = shuf ? 8u : 12u;
      const struct hploc_metrics base =
         run_hploc_grid(ctx, shuf != 0, gw, gh, VK_BUILD_FLAG_HPLOC_MERGE_CREDIT);
      const struct hploc_metrics opt =
         run_hploc_grid(ctx, shuf != 0, gw, gh,
                        VK_BUILD_FLAG_HPLOC_MERGE_CREDIT |
                           VK_BUILD_FLAG_HPLOC_TRIANGLE_PAIRS |
                           VK_BUILD_FLAG_HPLOC_MIXED_OPACITY);
      printf("hploc%s (%ux%u grid): pairs %u -> %u, mixed<=8 %u -> %u, presplit_self=%u\n",
             shuf ? "_shuffle" : "", gw, gh, base.shared_edge_pairs,
             opt.shared_edge_pairs, base.mixed_small_clusters,
             opt.mixed_small_clusters, opt.presplit_self_pairs);
      assert(opt.presplit_self_pairs == 0);
      assert(opt.shared_edge_pairs >= base.shared_edge_pairs);
      assert(opt.mixed_small_clusters <= base.mixed_small_clusters);
      /* On 32-lane subgroups, verify strict improvement on both axes. */
      if (ctx->subgroup_size >= 32) {
         assert(opt.shared_edge_pairs > base.shared_edge_pairs);
         assert(opt.mixed_small_clusters < base.mixed_small_clusters);
      }
   }
}

static void
test_leaf_instances_parity(struct context *ctx)
{
   if (ctx->subgroup_size != 32) {
      printf("Skipping range-batch instances leaf parity: requires subgroupSize=32 (got %u)\n",
             ctx->subgroup_size);
      return;
   }

   const uint32_t flags_list[] = {
      VK_BUILD_FLAG_FINITE_INSTANCE_BOUNDS,
      VK_BUILD_FLAG_FINITE_INSTANCE_BOUNDS | VK_BUILD_FLAG_ALWAYS_ACTIVE,
      VK_BUILD_FLAG_FINITE_INSTANCE_BOUNDS | VK_BUILD_FLAG_ALWAYS_ACTIVE |
         VK_BUILD_FLAG_PROPAGATE_CULL_FLAGS,
   };

   for (unsigned f = 0; f < ARRAY_SIZE(flags_list); ++f) {
      ctx->used = 0;
      struct guard_set guards = {0};
      const uint32_t n0 = 137u, n1 = 83u, total = n0 + n1;
      uint64_t blas_gpu, empty_blas_gpu, inst0_gpu, inst1_gpu, ptrs_gpu;
      /* Minimal valid GEN1 BLAS header with a 2-child root node at offset 0
       * (exercising hk_agx3_fine_instance_bounds) and bounds at offset 0x50. */
      uint8_t *blas = alloc_arena(ctx, 512, 64, &blas_gpu);
      uint32_t *root_w = (uint32_t *)blas;
      const uint32_t base_hi = 0xbf80u; /* -1.0f */
      const uint32_t exp = 122u;        /* 2^-5 = 1/32, span ~4 */
      root_w[0] = 0xa0u | (exp << 8);
      root_w[2] = base_hi;
      root_w[4] = base_hi;
      root_w[6] = base_hi;
      root_w[8] = (exp << 8) | exp;
      root_w[14] = 0x1f02u; /* 2 inner children */
      /* Child 0: lo=(0,0,0), hi=(48,48,48); Child 1: lo=(48,48,48), hi=(96,96,96) */
      root_w[0] |= (48u << 22);
      root_w[1] = (48u << 25) | (48u << 18) | (48u << 11) | (48u << 4) | (48u >> 3);
      root_w[2] |= (96u << 22);
      root_w[3] = (48u << 25) | (48u << 18) | (48u << 11) | (96u << 4) | (96u >> 3);
      struct vk_aabb blas_box = { .min = {-1.0f, -1.0f, -1.0f}, .max = {2.0f, 2.0f, 2.0f} };
      memcpy(blas + 0x50, &blas_box, sizeof(blas_box));

      /* Empty GEN1 BLAS header matching agx3_envelope.comp empty output
       * (NaN bounds at 0x50..0x67, self-pointer at 144). */
      uint8_t *empty_blas = alloc_arena(ctx, 256, 64, &empty_blas_gpu);
      uint32_t *ew = (uint32_t *)empty_blas;
      for (unsigned w = 20u; w < 26u; ++w)
         ew[w] = 0x7fc00000u;
      memcpy(empty_blas + 144, &empty_blas_gpu, sizeof(empty_blas_gpu));

      VkAccelerationStructureInstanceKHR *inst0 =
         alloc_arena(ctx, (n0 + 4u) * sizeof(*inst0), 64, &inst0_gpu);
      VkAccelerationStructureInstanceKHR *inst1 =
         alloc_arena(ctx, (n1 + 4u) * sizeof(*inst1), 64, &inst1_gpu);
      uint64_t *ptrs = alloc_arena(ctx, (n1 + 4u) * sizeof(uint64_t), 64, &ptrs_gpu);

      uint32_t seed = 0xdeadbeefu ^ f;
      for (uint32_t i = 0; i < total; ++i) {
         VkAccelerationStructureInstanceKHR *dst =
            i < n0 ? &inst0[i + 2u] : &inst1[i - n0 + 2u];
         memset(dst, 0, sizeof(*dst));
         if ((i & 3u) == 0u) {
            /* 45-degree rotation triggers fine instance bounds refinement. */
            const float c = 0.70710678f;
            dst->transform.matrix[0][0] = c;
            dst->transform.matrix[0][1] = -c;
            dst->transform.matrix[1][0] = c;
            dst->transform.matrix[1][1] = c;
            dst->transform.matrix[2][2] = 1.0f;
         } else {
            dst->transform.matrix[0][0] = 1.0f + rng_f01(&seed);
            dst->transform.matrix[0][1] = rng_f01(&seed) - 0.5f;
            dst->transform.matrix[1][1] = 1.0f + rng_f01(&seed);
            dst->transform.matrix[2][2] = 1.0f;
         }
         dst->transform.matrix[0][3] = (rng_f01(&seed) - 0.5f) * 200.0f;
         dst->transform.matrix[1][3] = (rng_f01(&seed) - 0.5f) * 200.0f;
         dst->transform.matrix[2][3] = (rng_f01(&seed) - 0.5f) * 200.0f;
         dst->instanceCustomIndex = i & 0xffffffu;
         dst->mask = (i % 13u == 0u) ? 0u : 0xffu;
         dst->instanceShaderBindingTableRecordOffset = i & 0xfu;
         dst->flags = (i % 5u == 0u) ? VK_GEOMETRY_INSTANCE_FORCE_OPAQUE_BIT_KHR : 0u;
         if (i % 17u == 0u)
            dst->accelerationStructureReference = 0ul;
         else if (i % 19u == 0u)
            dst->accelerationStructureReference = empty_blas_gpu;
         else
            dst->accelerationStructureReference = blas_gpu;
         if (i == 42u)
            dst->transform.matrix[0][3] = INFINITY;
         if (i >= n0)
            ptrs[i - n0 + 2u] = inst1_gpu + (uint64_t)(i - n0 + 2u) * sizeof(*inst1);
      }

      /* Run direct build + indirect sparse + indirect dense (with primitiveOffset
       * and primitiveCount < max, plus an empty geometry range). */
      uint64_t ind_gpu;
      VkAccelerationStructureBuildRangeInfoKHR *ind =
         alloc_arena(ctx, 3u * sizeof(*ind), 16, &ind_gpu);
      ind[0] = (VkAccelerationStructureBuildRangeInfoKHR){
         .primitiveCount = n0 - 23u,
         .primitiveOffset = 2u * sizeof(*inst0),
      };
      ind[1] = (VkAccelerationStructureBuildRangeInfoKHR){
         .primitiveCount = 0u,
         .primitiveOffset = 0u,
      };
      ind[2] = (VkAccelerationStructureBuildRangeInfoKHR){
         .primitiveCount = n1 - 19u,
         .primitiveOffset = 2u * sizeof(uint64_t),
      };

      for (unsigned mode = 0; mode < 3u; ++mode) {
         const bool is_indirect = mode > 0u;
         const bool is_dense = mode == 2u;
         const uint32_t g2_max = 17u;
         const uint32_t total_mode = is_indirect ? (n0 + g2_max + n1) : total;
         const uint32_t task_cnt = is_indirect ? 3u : 2u;

         uint64_t bvh_gpu[2], hdr_gpu[2], ids_gpu[2], tasks_gpu[2], ends_gpu;
         uint8_t *bvh[2];
         struct vk_ir_header *hdr[2];
         uint32_t *ids[2];
         const size_t bvh_sz = (size_t)total_mode * sizeof(struct vk_ir_instance_node);
         const size_t ids_sz = (size_t)total_mode * sizeof(uint32_t);

         uint32_t *ends = alloc_arena(ctx, task_cnt * sizeof(uint32_t), 4, &ends_gpu);
         if (is_indirect) {
            ends[0] = DIV_ROUND_UP(n0, 32u);
            ends[1] = ends[0] + DIV_ROUND_UP(g2_max, 32u);
            ends[2] = ends[1] + DIV_ROUND_UP(n1, 32u);
         } else {
            ends[0] = DIV_ROUND_UP(n0, 32u);
            ends[1] = ends[0] + DIV_ROUND_UP(n1, 32u);
         }

         for (unsigned p = 0; p < 2; ++p) {
            bvh[p] = alloc_guarded(ctx, bvh_sz, 64, &bvh_gpu[p], &guards, "inst_bvh");
            hdr[p] = alloc_guarded(ctx, sizeof(*hdr[p]), 64, &hdr_gpu[p], &guards, "inst_hdr");
            ids[p] = alloc_guarded(ctx, ids_sz, 64, &ids_gpu[p], &guards, "inst_ids");
            memset(bvh[p], 0x55, bvh_sz);
            memset(ids[p], 0xaa, ids_sz);
            for (unsigned a = 0; a < 3; ++a) {
               hdr[p]->min_bounds[a] = 0x7fffffff;
               hdr[p]->max_bounds[a] = (int32_t)0x80000000u;
            }
            struct hk_leaf_geom_task *tasks =
               alloc_arena(ctx, task_cnt * sizeof(*tasks), 8, &tasks_gpu[p]);
            tasks[0] = (struct hk_leaf_geom_task){
               .leaf = {
                  .bvh = bvh_gpu[p],
                  .header = hdr_gpu[p],
                  .ids = ids_gpu[p],
                  .geom_data = {
                     .data = is_indirect ? inst0_gpu : (inst0_gpu + 2u * sizeof(*inst0)),
                     .geometry_id = 0,
                     .geometry_type = VK_GEOMETRY_TYPE_INSTANCES_KHR,
                     .first_id = 0,
                     .stride = sizeof(VkAccelerationStructureInstanceKHR),
                  },
                  .indirect = is_indirect ? ind_gpu : 0ul,
                  .leaf_count = is_dense ? total_mode : 0u,
                  .indirect_stride = is_indirect ? (uint32_t)sizeof(*ind) : 0u,
               },
               .count = n0,
            };
            if (is_indirect) {
               tasks[1] = (struct hk_leaf_geom_task){
                  .leaf = {
                     .bvh = bvh_gpu[p],
                     .header = hdr_gpu[p],
                     .ids = ids_gpu[p],
                     .geom_data = {
                        .data = inst0_gpu,
                        .geometry_id = 1,
                        .geometry_type = VK_GEOMETRY_TYPE_INSTANCES_KHR,
                        .first_id = n0,
                        .stride = sizeof(VkAccelerationStructureInstanceKHR),
                     },
                     .indirect = ind_gpu + sizeof(*ind),
                     .leaf_count = is_dense ? total_mode : 0u,
                     .indirect_stride = (uint32_t)sizeof(*ind),
                  },
                  .count = g2_max,
               };
               tasks[2] = (struct hk_leaf_geom_task){
                  .leaf = {
                     .bvh = bvh_gpu[p],
                     .header = hdr_gpu[p],
                     .ids = ids_gpu[p],
                     .geom_data = {
                        .data = ptrs_gpu,
                        .geometry_id = 2,
                        .geometry_type = VK_GEOMETRY_TYPE_INSTANCES_KHR,
                        .first_id = n0 + g2_max,
                        .stride = 8, /* arrayOfPointers */
                     },
                     .indirect = ind_gpu + 2u * sizeof(*ind),
                     .leaf_count = is_dense ? total_mode : 0u,
                     .indirect_stride = (uint32_t)sizeof(*ind),
                  },
                  .count = n1,
               };
            } else {
               tasks[1] = (struct hk_leaf_geom_task){
                  .leaf = {
                     .bvh = bvh_gpu[p],
                     .header = hdr_gpu[p],
                     .ids = ids_gpu[p],
                     .geom_data = {
                        .data = ptrs_gpu + 2u * sizeof(uint64_t),
                        .geometry_id = 1,
                        .geometry_type = VK_GEOMETRY_TYPE_INSTANCES_KHR,
                        .first_id = n0,
                        .stride = 8, /* arrayOfPointers */
                     },
                  },
                  .count = n1,
               };
            }

            const uint32_t *spv = p == 0 ? gen1_range_batch_leaf_spv
                                         : gen1_range_batch_leaf_instances_spv;
            const size_t spv_sz = p == 0 ? sizeof(gen1_range_batch_leaf_spv)
                                         : sizeof(gen1_range_batch_leaf_instances_spv);
            VkPipeline pipe = make_bvh_pipeline(ctx, spv, spv_sz, flags_list[f],
                                                512, 4, true);
            const struct hk_leaf_range_batch_consts push = {
               .tasks = tasks_gpu[p],
               .group_ends = ends_gpu,
               .task_count = task_cnt,
               .base_group = 0,
            };
            dispatch_passes(ctx, pipe, &push, sizeof(push), 1, ends[task_cnt - 1u]);
            vkDestroyPipeline(ctx->device, pipe, NULL);
         }

         check_guards(&guards);
         assert(hdr[0]->active_leaf_count > 0);
         assert(memcmp(hdr[0], hdr[1], sizeof(*hdr[0])) == 0);
         assert(memcmp(ids[0], ids[1], ids_sz) == 0);
         assert(memcmp(bvh[0], bvh[1], bvh_sz) == 0);
         if (is_dense) {
            /* Unused trailing dense slots must all be VK_BVH_INVALID_NODE. */
            const uint32_t real_total = ind[0].primitiveCount + ind[1].primitiveCount +
                                        ind[2].primitiveCount;
            for (uint32_t k = real_total; k < total_mode; ++k)
               assert(ids[0][k] == VK_BVH_INVALID_NODE);
         }
         guards.count = 0;
      }
   }

   printf("leaf_range_batch_instances: bit-for-bit parity passed (direct, indirect sparse/dense, empty BLAS, fine bounds & cull flags)\n");
}

static VkPipeline
make_plain_pipeline(struct context *ctx, const uint32_t *spv, size_t spv_size)
{
   VkShaderModuleCreateInfo mod_info = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = spv_size,
      .pCode = spv,
   };
   VkShaderModule mod;
   VK_OK(vkCreateShaderModule(ctx->device, &mod_info, NULL, &mod));
   VkComputePipelineCreateInfo pinfo = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_COMPUTE_BIT,
         .module = mod,
         .pName = "main",
      },
      .layout = ctx->layout,
   };
   VkPipeline pipe;
   VK_OK(vkCreateComputePipelines(ctx->device, VK_NULL_HANDLE, 1, &pinfo, NULL, &pipe));
   vkDestroyShaderModule(ctx->device, mod, NULL);
   return pipe;
}

static void
test_gen1_plan_triangle_split_and_parity(struct context *ctx)
{
   /* Build a 10-triangle IR tree where one 6-leaf subtree bridges two tight
    * 3-tri subclusters separated by 60 units (must split rather than collapse
    * into one bloated 6-tri leaf!) and another 4-leaf subtree is tight.
    * Verify fused vs unfused bit-for-bit parity for both pairs=0 and pairs=1. */
   const uint32_t leaf_count = 10u;
   const uint32_t leaf_stride = sizeof(struct vk_ir_triangle_node);
   const uint32_t root_off = leaf_count * leaf_stride;
   struct hk_agx3_as_layout layout;
   assert(hk_gen1_as_layout_init(leaf_count, &layout));

   for (unsigned pairs = 0; pairs < 2u; ++pairs) {
      ctx->used = 0;
      uint64_t ir_gpu, hdr_gpu;
      uint8_t *ir = alloc_arena(ctx, root_off + (leaf_count - 1u) * sizeof(struct vk_ir_box_node), 64, &ir_gpu);
      struct vk_ir_header *hdr = alloc_arena(ctx, sizeof(*hdr), 64, &hdr_gpu);
      struct vk_ir_triangle_node *tris = (struct vk_ir_triangle_node *)ir;
      for (uint32_t i = 0; i < leaf_count; ++i) {
         float bx = (i < 3u) ? (float)i * 0.2f :
                    (i < 6u) ? 60.0f + (float)(i - 3u) * 0.2f :
                               120.0f + (float)(i - 6u) * 0.2f;
         tris[i].coords[0][0] = bx;        tris[i].coords[0][1] = 0.0f; tris[i].coords[0][2] = 0.0f;
         tris[i].coords[1][0] = bx + 0.5f; tris[i].coords[1][1] = 0.0f; tris[i].coords[1][2] = 0.0f;
         tris[i].coords[2][0] = bx;        tris[i].coords[2][1] = 0.5f; tris[i].coords[2][2] = 0.0f;
         tris[i].base.aabb.min = (vec3){bx, 0.0f, 0.0f};
         tris[i].base.aabb.max = (vec3){bx + 0.5f, 0.5f, 0.0f};
         tris[i].triangle_id = i;
         tris[i].geometry_id_and_flags = VK_GEOMETRY_OPAQUE;
      }
      struct vk_ir_box_node *boxes = (struct vk_ir_box_node *)(ir + root_off);
      /* Helper macro to build internal IR box at index `bi` from children (c0, c1). */
      const uint32_t pairs_spec[9][2] = {
         /* 0..1: subcluster A (tris 0,1,2) */
         { pack_ir_id(0u * leaf_stride, vk_ir_node_triangle), pack_ir_id(1u * leaf_stride, vk_ir_node_triangle) },
         { pack_ir_id(root_off + 0u * (uint32_t)sizeof(struct vk_ir_box_node), vk_ir_node_internal), pack_ir_id(2u * leaf_stride, vk_ir_node_triangle) },
         /* 2..3: subcluster B (tris 3,4,5) */
         { pack_ir_id(3u * leaf_stride, vk_ir_node_triangle), pack_ir_id(4u * leaf_stride, vk_ir_node_triangle) },
         { pack_ir_id(root_off + 2u * (uint32_t)sizeof(struct vk_ir_box_node), vk_ir_node_internal), pack_ir_id(5u * leaf_stride, vk_ir_node_triangle) },
         /* 4: loose 6-tri bridge of A and B */
         { pack_ir_id(root_off + 1u * (uint32_t)sizeof(struct vk_ir_box_node), vk_ir_node_internal), pack_ir_id(root_off + 3u * (uint32_t)sizeof(struct vk_ir_box_node), vk_ir_node_internal) },
         /* 5..7: tight 4-tri subcluster C (tris 6,7,8,9) */
         { pack_ir_id(6u * leaf_stride, vk_ir_node_triangle), pack_ir_id(7u * leaf_stride, vk_ir_node_triangle) },
         { pack_ir_id(8u * leaf_stride, vk_ir_node_triangle), pack_ir_id(9u * leaf_stride, vk_ir_node_triangle) },
         { pack_ir_id(root_off + 5u * (uint32_t)sizeof(struct vk_ir_box_node), vk_ir_node_internal), pack_ir_id(root_off + 6u * (uint32_t)sizeof(struct vk_ir_box_node), vk_ir_node_internal) },
         /* 8: root */
         { pack_ir_id(root_off + 4u * (uint32_t)sizeof(struct vk_ir_box_node), vk_ir_node_internal), pack_ir_id(root_off + 7u * (uint32_t)sizeof(struct vk_ir_box_node), vk_ir_node_internal) },
      };
      for (uint32_t bi = 0; bi < 9u; ++bi) {
         boxes[bi].children[0] = pairs_spec[bi][0];
         boxes[bi].children[1] = pairs_spec[bi][1];
         const struct vk_ir_node *c0 = (const struct vk_ir_node *)(ir + ir_id_offset(pairs_spec[bi][0]));
         const struct vk_ir_node *c1 = (const struct vk_ir_node *)(ir + ir_id_offset(pairs_spec[bi][1]));
         boxes[bi].base.aabb.min = (vec3){
            fminf(c0->aabb.min.x, c1->aabb.min.x),
            fminf(c0->aabb.min.y, c1->aabb.min.y),
            fminf(c0->aabb.min.z, c1->aabb.min.z),
         };
         boxes[bi].base.aabb.max = (vec3){
            fmaxf(c0->aabb.max.x, c1->aabb.max.x),
            fmaxf(c0->aabb.max.y, c1->aabb.max.y),
            fmaxf(c0->aabb.max.z, c1->aabb.max.z),
         };
      }
      hdr->active_leaf_count = leaf_count;
      hdr->ir_internal_node_count = 9u;

      uint64_t nodes_gpu[2], jobs_gpu[2], env_gpu[2], state_gpu[2], out_gpu;
      alloc_arena(ctx, layout.as_bytes, 64, &out_gpu);
      struct hk_agx3_plan_state *states[2];
      struct hk_agx3_leaf_job *jobs[2];
      struct hk_agx3_envelope_job *envs[2];
      for (unsigned m = 0; m < 2u; ++m) {
         alloc_arena(ctx, layout.node_bound * sizeof(struct hk_agx3_plan_node), 16, &nodes_gpu[m]);
         jobs[m] = alloc_arena(ctx, layout.node_bound * sizeof(struct hk_agx3_leaf_job), 16, &jobs_gpu[m]);
         envs[m] = alloc_arena(ctx, sizeof(struct hk_agx3_envelope_job), 16, &env_gpu[m]);
         states[m] = alloc_arena(ctx, sizeof(struct hk_agx3_plan_state) + 64u, 16, &state_gpu[m]);

         struct hk_agx3_plan_args pargs = {
            .intermediate_bvh = ir_gpu,
            .header = hdr_gpu,
            .nodes = nodes_gpu[m],
            .jobs = jobs_gpu[m],
            .envelope = env_gpu[m],
            .state = state_gpu[m],
            .output_bvh = out_gpu,
            .root_offset = root_off,
            .leaf_bound = leaf_count,
            .node_bound = layout.node_bound,
            .slot_bound = layout.slot_bound,
            .resource_id = 1u,
            .geometry_type = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
            .build_flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR,
            .pairs = pairs,
            .homogeneous_opacity = 1u,
         };
         if (m == 0u) {
            /* Unfused multi-phase plan + area collapse */
            VkPipeline p_plan = make_plain_pipeline(ctx,
               pairs ? gen1_plan_pairs_spv : gen1_plan_spv,
               pairs ? sizeof(gen1_plan_pairs_spv) : sizeof(gen1_plan_spv));
            VkPipeline p_col = make_plain_pipeline(ctx, gen1_plan_collapse_spv,
                                                   sizeof(gen1_plan_collapse_spv));
            static const uint32_t phases[] = {0u, 1u, HK_AGX3_PLAN_COLLAPSE, 2u, 3u, 4u};
            for (unsigned p = 0; p < ARRAY_SIZE(phases); ++p) {
               pargs.phase = phases[p];
               uint32_t threads = phases[p] == 4u ? 1u :
                  (phases[p] == 1u || phases[p] == 2u || phases[p] == HK_AGX3_PLAN_COLLAPSE)
                     ? (layout.node_bound - leaf_count) : layout.node_bound;
               dispatch_passes(ctx, phases[p] == HK_AGX3_PLAN_COLLAPSE ? p_col : p_plan,
                               &pargs, sizeof(pargs), 1, DIV_ROUND_UP(threads, 64u));
            }
            vkDestroyPipeline(ctx->device, p_plan, NULL);
            vkDestroyPipeline(ctx->device, p_col, NULL);
         } else {
            /* Single-WG fused planner */
            VkPipeline p_fused = make_plain_pipeline(ctx,
               pairs ? gen1_plan_fused_pairs_area_spv : gen1_plan_fused_area_spv,
               pairs ? sizeof(gen1_plan_fused_pairs_area_spv) : sizeof(gen1_plan_fused_area_spv));
            pargs.phase = 0u;
            dispatch_passes(ctx, p_fused, &pargs, sizeof(pargs), 1, 1);
            vkDestroyPipeline(ctx->device, p_fused, NULL);
         }
      }

      /* Verify bit-for-bit parity and that the loose 6-tri subtree split into
       * two 3-tri leaf jobs (root inner + 3 leaf jobs => job_count == 4). */
      assert(memcmp(states[0], states[1], sizeof(struct hk_agx3_plan_state)) == 0);
      assert(states[0]->job_count == 4u);
      assert(memcmp(jobs[0], jobs[1], states[0]->job_count * sizeof(struct hk_agx3_leaf_job)) == 0);
      assert(memcmp(envs[0], envs[1], sizeof(struct hk_agx3_envelope_job)) == 0);
   }
   printf("gen1_plan triangle-split & fused parity: passed (pairs=0 & pairs=1, loose 6-tri cluster split into 3 leaf jobs)\n");
}

static void
test_gen1_direct_refit_bit_exact(struct context *ctx)
{
   /* Verify all 6 agx3_direct_refit variants (blocks-first & records-first x
    * generic/f32/f16) produce bit-for-bit identical native GEN1 BVH images and
    * metadata against full reference gen1_leaf + gen1_envelope builds. */
   const uint32_t n_tris = 12u;
   struct hk_agx3_as_layout layout;
   assert(hk_gen1_as_layout_init(n_tris, &layout));
   const uint32_t root_off = n_tris * (uint32_t)sizeof(struct vk_ir_triangle_node);
   const uint64_t retained_off = ALIGN_POT(layout.as_bytes, 8u);
   const uint64_t retained_bytes = HK_AGX3_RETAINED_BYTES((uint64_t)layout.node_bound, (uint64_t)n_tris);
   const uint64_t total_bytes = retained_off + retained_bytes;

   const uint32_t *direct_spvs[2][3] = {
      { gen1_direct_spv, gen1_direct_f32_spv, gen1_direct_f16_spv },
      { gen1_direct_rf_spv, gen1_direct_rf_f32_spv, gen1_direct_rf_f16_spv },
   };
   const size_t direct_sizes[2][3] = {
      { sizeof(gen1_direct_spv), sizeof(gen1_direct_f32_spv), sizeof(gen1_direct_f16_spv) },
      { sizeof(gen1_direct_rf_spv), sizeof(gen1_direct_rf_f32_spv), sizeof(gen1_direct_rf_f16_spv) },
   };

   for (unsigned rf = 0; rf < 2u; ++rf) {
      for (unsigned mode = 0; mode < 3u; ++mode) {
         ctx->used = 0;
         uint64_t img_gpu, ref_img_gpu, meta_gpu, ref_meta_gpu, ir_gpu, hdr_gpu;
         uint64_t pnodes_gpu, pjobs_gpu, pstate_gpu, env_gpu, bounds_gpu;
         uint64_t status_gpu, estatus_gpu, rstatus_gpu, restatus_gpu, save_ids_gpu;
         uint64_t geom_gpu, vbuf_gpu, task_gpu, ends_gpu;

         uint8_t *img = alloc_arena(ctx, total_bytes, 64, &img_gpu);
         uint8_t *ref_img = alloc_arena(ctx, total_bytes, 64, &ref_img_gpu);
         struct libagx_gen1_as_metadata *meta = alloc_arena(ctx, sizeof(*meta), 8, &meta_gpu);
         struct libagx_gen1_as_metadata *ref_meta = alloc_arena(ctx, sizeof(*ref_meta), 8, &ref_meta_gpu);
         uint8_t *ir = alloc_arena(ctx, root_off + layout.node_bound * sizeof(struct vk_ir_box_node), 16, &ir_gpu);
         struct vk_ir_header *hdr = alloc_arena(ctx, sizeof(*hdr), 16, &hdr_gpu);
         struct hk_agx3_plan_node *pnodes = alloc_arena(ctx, layout.node_bound * sizeof(*pnodes), 16, &pnodes_gpu);
         struct hk_agx3_leaf_job *pjobs = alloc_arena(ctx, layout.node_bound * sizeof(*pjobs), 16, &pjobs_gpu);
         struct hk_agx3_plan_state *pstate = alloc_arena(ctx, sizeof(*pstate) + 64u, 16, &pstate_gpu);
         struct hk_agx3_envelope_job *env_job = alloc_arena(ctx, sizeof(*env_job), 16, &env_gpu);
         alloc_arena(ctx, layout.node_bound * sizeof(struct vk_aabb), 16, &bounds_gpu);
         uint32_t *status = alloc_arena(ctx, layout.node_bound * sizeof(uint32_t), 16, &status_gpu);
         uint32_t *estatus = alloc_arena(ctx, sizeof(uint32_t), 16, &estatus_gpu);
         uint32_t *rstatus = alloc_arena(ctx, layout.node_bound * sizeof(uint32_t), 16, &rstatus_gpu);
         uint32_t *restatus = alloc_arena(ctx, sizeof(uint32_t), 16, &restatus_gpu);
         alloc_arena(ctx, layout.node_bound * sizeof(uint32_t), 16, &save_ids_gpu);
         struct vk_bvh_geometry_data *geom = alloc_arena(ctx, sizeof(*geom), 8, &geom_gpu);
         uint8_t *vbuf = alloc_arena(ctx, n_tris * 3u * 16u, 16, &vbuf_gpu);
         struct hk_agx3_refit_direct_task *task = alloc_arena(ctx, sizeof(*task), 8, &task_gpu);
         uint32_t *ends = alloc_arena(ctx, sizeof(uint32_t), 4, &ends_gpu);

         const bool is_f16 = (mode == 2u);
         *geom = (struct vk_bvh_geometry_data){
            .data = vbuf_gpu,
            .geometry_id = VK_GEOMETRY_OPAQUE,
            .stride = is_f16 ? 8u : 16u,
            .index_format = VK_INDEX_TYPE_NONE_KHR,
            .vertex_format = is_f16 ? VK_FORMAT_R16G16B16A16_SFLOAT
                                    : VK_FORMAT_R32G32B32A32_SFLOAT,
            .first_id = 0u,
         };

         /* 2 leaf jobs (6 tris each) + 1 inner root job = 3 jobs total.
          * Matches test-hk-gen1-direct-refit layout: id=0..1 are leaves at
          * job_id 2 and 1, id=2 is root inner at job_id 0 (root_slot=0). */
         memset(pnodes, 0xff, layout.node_bound * sizeof(*pnodes));
         pnodes[n_tris + 0u].job = 2u;
         pnodes[n_tris + 0u].parent = n_tris + 2u;
         pnodes[n_tris + 1u].job = 1u;
         pnodes[n_tris + 1u].parent = n_tris + 2u;
         pnodes[n_tris + 2u].job = 0u;

         uint32_t next_slot = 5u;
         pjobs[2] = (struct hk_agx3_leaf_job){
            .intermediate_bvh = ir_gpu, .output_bvh = img_gpu,
            .root_slot = 4u, .child_slot = next_slot, .child_count = 6u,
            .node_kind = HK_AGX3_NODE_LEAF,
         };
         next_slot += 6u + DIV_ROUND_UP(6u, 4u);
         pjobs[1] = (struct hk_agx3_leaf_job){
            .intermediate_bvh = ir_gpu, .output_bvh = img_gpu,
            .root_slot = 3u, .child_slot = next_slot, .child_count = 6u,
            .node_kind = HK_AGX3_NODE_LEAF,
         };
         next_slot += 6u + DIV_ROUND_UP(6u, 4u);
         pjobs[0] = (struct hk_agx3_leaf_job){
            .intermediate_bvh = ir_gpu, .output_bvh = img_gpu,
            .root_slot = 0u, .child_slot = 3u, .child_count = 2u,
            .node_kind = HK_AGX3_NODE_INNER,
            .triangle_offsets = { root_off + 0u * (uint32_t)sizeof(struct vk_ir_box_node),
                                  root_off + 1u * (uint32_t)sizeof(struct vk_ir_box_node) },
         };
         for (uint32_t c = 0; c < 6u; ++c) {
            pjobs[2].triangle_offsets[c] = c * (uint32_t)sizeof(struct vk_ir_triangle_node);
            pjobs[1].triangle_offsets[c] = (6u + c) * (uint32_t)sizeof(struct vk_ir_triangle_node);
         }

         *pstate = (struct hk_agx3_plan_state){
            .job_count = 3u, .groups_y = 1u, .groups_z = 1u,
            .next_slot = next_slot, .depth = 2u,
         };
         *env_job = (struct hk_agx3_envelope_job){
            .bounds = ir_gpu + root_off + 2u * (uint32_t)sizeof(struct vk_ir_box_node),
            .output_bvh = img_gpu,
            .end_slot = next_slot,
            .primitive_count = n_tris,
            .node_count = 3u,
            .depth = 2u,
            .opaque_build_word = 0u,
            .resource_id = 7u,
            .geometry_type = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
            .leaf_bound = n_tris,
         };

         /* Populate vertex buffer + IR triangles + IR boxes for two vertex poses:
          * pose 0 builds initial retained image, pose 1 tests direct refit vs reference. */
         VkPipeline p_leaf = make_plain_pipeline(ctx, rf ? gen1_leaf_rf_spv : gen1_leaf_spv,
                                                 rf ? sizeof(gen1_leaf_rf_spv) : sizeof(gen1_leaf_spv));
         VkPipeline p_env = make_plain_pipeline(ctx, gen1_envelope_spv, sizeof(gen1_envelope_spv));
         VkPipeline p_refit = make_plain_pipeline(ctx, gen1_refit_spv, sizeof(gen1_refit_spv));
         VkPipeline p_direct = make_plain_pipeline(ctx, direct_spvs[rf][mode], direct_sizes[rf][mode]);

         for (unsigned pose = 0; pose < 2u; ++pose) {
            const float shift = pose ? 3.5f : 0.0f;
            struct vk_ir_triangle_node *leaves = (struct vk_ir_triangle_node *)ir;
            for (uint32_t t = 0; t < n_tris; ++t) {
               const float bx = (float)t * 1.25f - 4.0f + shift;
               const float by = (float)(t % 3u) * 0.75f - 1.0f;
               const float bz = (float)(t % 4u) * 0.5f - shift * 0.25f;
               const float pts[3][3] = {
                  { bx, by, bz },
                  { bx + 0.75f, by + 0.25f, bz },
                  { bx + 0.25f, by + 0.875f, bz + 0.5f },
               };
               float c[3][3];
               for (unsigned v = 0; v < 3u; ++v) {
                  for (unsigned a = 0; a < 3u; ++a) {
                     if (is_f16) {
                        uint16_t h = _mesa_float_to_half(pts[v][a]);
                        ((uint16_t *)vbuf)[(t * 3u + v) * 4u + a] = h;
                        c[v][a] = _mesa_half_to_float(h);
                     } else {
                        ((float *)vbuf)[(t * 3u + v) * 4u + a] = pts[v][a];
                        c[v][a] = pts[v][a];
                     }
                  }
               }
               leaves[t].triangle_id = t;
               leaves[t].geometry_id_and_flags = VK_GEOMETRY_OPAQUE;
               memcpy(leaves[t].coords, c, sizeof(c));
               leaves[t].base.aabb.min = (vec3){
                  fminf(c[0][0], fminf(c[1][0], c[2][0])),
                  fminf(c[0][1], fminf(c[1][1], c[2][1])),
                  fminf(c[0][2], fminf(c[1][2], c[2][2])),
               };
               leaves[t].base.aabb.max = (vec3){
                  fmaxf(c[0][0], fmaxf(c[1][0], c[2][0])),
                  fmaxf(c[0][1], fmaxf(c[1][1], c[2][1])),
                  fmaxf(c[0][2], fmaxf(c[1][2], c[2][2])),
               };
            }
            struct vk_ir_box_node *boxes = (struct vk_ir_box_node *)(ir + root_off);
            for (uint32_t id = 0; id < 3u; ++id) {
               const uint32_t job_id = 2u - id;
               vec3 lo = {INFINITY, INFINITY, INFINITY}, hi = {-INFINITY, -INFINITY, -INFINITY};
               for (uint32_t cc = 0; cc < pjobs[job_id].child_count; ++cc) {
                  const struct vk_ir_node *cn = (const struct vk_ir_node *)(ir + pjobs[job_id].triangle_offsets[cc]);
                  lo.x = fminf(lo.x, cn->aabb.min.x); lo.y = fminf(lo.y, cn->aabb.min.y); lo.z = fminf(lo.z, cn->aabb.min.z);
                  hi.x = fmaxf(hi.x, cn->aabb.max.x); hi.y = fmaxf(hi.y, cn->aabb.max.y); hi.z = fmaxf(hi.z, cn->aabb.max.z);
               }
               boxes[id].base.aabb.min = lo;
               boxes[id].base.aabb.max = hi;
            }
            hdr->active_leaf_count = n_tris;
            hdr->ir_internal_node_count = 3u;

            const bool is_ref = (pose == 1u);
            for (uint32_t j = 0; j < 3u; ++j)
               pjobs[j].output_bvh = is_ref ? ref_img_gpu : img_gpu;
            env_job->output_bvh = is_ref ? ref_img_gpu : img_gpu;

            const struct hk_agx3_leaf_args largs = {
               .jobs = pjobs_gpu,
               .status = is_ref ? rstatus_gpu : status_gpu,
               .job_count = 3u,
               .counts = pstate_gpu,
               .leaf_bound = n_tris,
               .slot_bias = 0u,
            };
            dispatch_passes(ctx, p_leaf, &largs, sizeof(largs), 1, 1);

            const struct hk_agx3_envelope_args eargs = {
               .jobs = env_gpu,
               .status = is_ref ? restatus_gpu : estatus_gpu,
               .job_count = 1u,
               .reserved = 2u,
               .metadata = is_ref ? ref_meta_gpu : meta_gpu,
               .ir_header = hdr_gpu,
               .retained_offset = retained_off,
               .build_flags = VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR,
               .node_bound = layout.node_bound,
            };
            dispatch_passes(ctx, p_env, &eargs, sizeof(eargs), 1, 1);

            if (pose == 0u) {
               /* Save retained structure for direct refit. */
               static const uint32_t rphases[] = {
                  HK_AGX3_REFIT_SAVE, HK_AGX3_REFIT_NUMBER,
                  HK_AGX3_REFIT_COUNT_LEVELS, HK_AGX3_REFIT_LIST_LEVELS,
               };
               for (unsigned rp = 0; rp < ARRAY_SIZE(rphases); ++rp) {
                  const struct hk_agx3_refit_args rargs = {
                     .retained = img_gpu + retained_off,
                     .intermediate_bvh = ir_gpu,
                     .header = hdr_gpu,
                     .plan_nodes = pnodes_gpu,
                     .plan_jobs = pjobs_gpu,
                     .plan_state = pstate_gpu,
                     .output_bvh = img_gpu,
                     .root_offset = root_off,
                     .leaf_bound = n_tris,
                     .node_bound = layout.node_bound,
                     .phase = rphases[rp],
                     .geometry_type = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
                     .status = save_ids_gpu,
                  };
                  dispatch_passes(ctx, p_refit, &rargs, sizeof(rargs), 1,
                                  DIV_ROUND_UP(layout.node_bound, HK_AGX3_REFIT_GROUP_SIZE));
               }
            } else {
               /* Run single-dispatch direct refit on pose 1 and compare bit-for-bit! */
               memset(img, 0xcc, retained_off);
               memset(status, 0xff, layout.node_bound * sizeof(uint32_t));
               *estatus = UINT32_MAX;
               *task = (struct hk_agx3_refit_direct_task){
                  .metadata = meta_gpu,
                  .bounds = bounds_gpu,
                  .output_bvh = img_gpu,
                  .status = status_gpu,
                  .envelope_status = estatus_gpu,
                  .geometries = geom_gpu,
                  .geometry_count = 1u,
                  .slot_bias = 0u,
                  .leaf_bound = n_tris,
                  .node_bound = layout.node_bound,
                  .resource_id = 7u,
                  .build_flags = VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR,
               };
               ends[0] = 1u;
               const struct hk_agx3_refit_direct_batch_args bargs = {
                  .tasks = task_gpu,
                  .group_ends = ends_gpu,
                  .count = 1u,
                  .base_group = 0u,
               };
               dispatch_passes(ctx, p_direct, &bargs, sizeof(bargs), 1, 1);

               assert(*restatus == HK_AGX3_LEAF_SUCCESS);
               assert(*estatus == HK_AGX3_LEAF_SUCCESS);
               for (uint32_t j = 0; j < 3u; ++j) {
                  assert(rstatus[j] == HK_AGX3_LEAF_SUCCESS);
                  assert(status[j] == HK_AGX3_LEAF_SUCCESS);
               }
               assert(meta->native_base == img_gpu);
               assert(meta->image_bytes == ref_meta->image_bytes);
               assert(meta->storage_bytes == ref_meta->storage_bytes);
               assert(meta->build_flags == ref_meta->build_flags);
               assert(meta->geometry_type == ref_meta->geometry_type);
               assert(meta->resource_id == ref_meta->resource_id);
               assert(meta->version == ref_meta->version);

               const uint64_t *got = (const uint64_t *)img;
               const uint64_t *ref = (const uint64_t *)ref_img;
               for (uint64_t w = 0; w < meta->image_bytes / 8u; ++w) {
                  if (w == 18u) {
                     assert(got[w] == img_gpu && ref[w] == ref_img_gpu);
                     continue;
                  }
                  assert(got[w] == ref[w]);
               }
               const uint32_t *arr = (const uint32_t *)(img + retained_off +
                  HK_AGX3_RETAINED_ARRIVALS(3u, n_tris));
               for (uint32_t j = 0; j < 3u; ++j)
                  assert(arr[j] == 0u);
            }
         }
         vkDestroyPipeline(ctx->device, p_leaf, NULL);
         vkDestroyPipeline(ctx->device, p_env, NULL);
         vkDestroyPipeline(ctx->device, p_refit, NULL);
         vkDestroyPipeline(ctx->device, p_direct, NULL);
      }
   }
   printf("gen1_direct_refit (6 variants: blocks/records-first x generic/f32/f16): bit-for-bit parity passed\n");
}

static void
run_gen1_end_to_end_case(struct context *ctx, uint32_t active_tris,
                         uint32_t leaf_bound, bool pairs, bool mixed_opacity,
                         bool records_first, bool use_shuffle, uint32_t seed)
{
   assert(leaf_bound >= MAX2(active_tris, 1u));
   ctx->used = 0;
   struct guard_set guards = {0};

   struct hk_agx3_as_layout layout;
   assert(hk_gen1_as_layout_init(leaf_bound, &layout));
   const uint32_t leaf_stride = sizeof(struct vk_ir_triangle_node);
   const uint32_t root_off = leaf_bound * leaf_stride;
   const uint32_t max_internal = layout.node_bound - leaf_bound;
   const size_t ir_bytes =
      (size_t)root_off + (size_t)max_internal * sizeof(struct vk_ir_box_node);

   uint64_t hdr_gpu, ir_gpu, even_gpu, odd_gpu, counts_gpu, ranges_gpu, cids_gpu;
   uint64_t pnodes_gpu, pjobs_gpu, env_gpu, pstate_gpu, out_gpu, meta_gpu;
   uint64_t lstatus_gpu, estatus_gpu;

   struct vk_ir_header *hdr =
      alloc_guarded(ctx, sizeof(*hdr), 64, &hdr_gpu, &guards, "e2e_hdr");
   uint8_t *ir =
      alloc_guarded(ctx, ir_bytes, 64, &ir_gpu, &guards, "e2e_ir");
   uint8_t *even_buf =
      alloc_guarded(ctx, (size_t)leaf_bound * sizeof(struct key_packed64_pair), 64,
                    &even_gpu, &guards, "e2e_even");
   alloc_guarded(ctx, (size_t)leaf_bound * sizeof(struct key_packed64_pair), 64,
                 &odd_gpu, &guards, "e2e_odd");
   alloc_guarded(ctx, 16u * sizeof(struct morton_ready_count), 64,
                 &counts_gpu, &guards, "e2e_counts");
   alloc_guarded(ctx, (size_t)MAX2(leaf_bound, 2u) * sizeof(uint32_t), 64,
                 &ranges_gpu, &guards, "e2e_ranges");
   alloc_guarded(ctx, (size_t)MAX2(leaf_bound, 2u) * sizeof(uint32_t), 64,
                 &cids_gpu, &guards, "e2e_cids");
   alloc_guarded(ctx, (size_t)layout.node_bound * sizeof(struct hk_agx3_plan_node), 16,
                 &pnodes_gpu, &guards, "e2e_pnodes");
   alloc_guarded(ctx, (size_t)layout.node_bound * sizeof(struct hk_agx3_leaf_job), 16,
                 &pjobs_gpu, &guards, "e2e_pjobs");
   alloc_guarded(ctx, sizeof(struct hk_agx3_envelope_job), 16,
                 &env_gpu, &guards, "e2e_env");
   struct hk_agx3_plan_state *pstate =
      alloc_guarded(ctx, sizeof(*pstate) + 64u, 16, &pstate_gpu, &guards, "e2e_pstate");
   uint8_t *out_bvh =
      alloc_guarded(ctx, layout.as_bytes, 64, &out_gpu, &guards, "e2e_out");
   struct libagx_gen1_as_metadata *meta =
      alloc_guarded(ctx, sizeof(*meta), 8, &meta_gpu, &guards, "e2e_meta");
   uint32_t *lstatus =
      alloc_guarded(ctx, (size_t)layout.node_bound * sizeof(uint32_t), 16,
                    &lstatus_gpu, &guards, "e2e_lstatus");
   uint32_t *estatus =
      alloc_guarded(ctx, sizeof(uint32_t), 16, &estatus_gpu, &guards, "e2e_estatus");
   memset(out_bvh, 0xcd, layout.as_bytes);
   memset(meta, 0xee, sizeof(*meta));
   memset(lstatus, 0xff, (size_t)layout.node_bound * sizeof(uint32_t));
   *estatus = UINT32_MAX;

   struct vk_ir_triangle_node *tris = (struct vk_ir_triangle_node *)ir;
   uint32_t *init_ids = (uint32_t *)even_buf;
   float bmin[3] = {INFINITY, INFINITY, INFINITY};
   float bmax[3] = {-INFINITY, -INFINITY, -INFINITY};

   /* Build sheared quads with deliberate cluster gaps so collapse() exercises
    * both merged and split leaf clusters alongside paired triangles. */
   for (uint32_t i = 0; i < leaf_bound; ++i) {
      if (i >= active_tris) {
         init_ids[i] = VK_BVH_INVALID_NODE;
         continue;
      }
      const uint32_t quad = i >> 1;
      const bool second = (i & 1u) != 0u;
      const uint32_t island = quad / 3u;
      const uint32_t local = quad % 3u;
      const float gap = ((island & 1u) ? 50.0f : 0.0f) + (float)(island >> 1) * 8.0f;
      const float ox = gap + (float)local * 1.1f + (rng_f01(&seed) - 0.5f) * 0.05f;
      const float oy = (float)((island * 7u) % 19u) * 4.0f + (float)(local & 1u) * 0.5f;
      const float oz = (float)((island * 3u) % 11u) * 2.0f;
      const uint32_t gflags =
         (mixed_opacity && ((quad % 5u) == 0u)) ? 1u : (0u | VK_GEOMETRY_OPAQUE);

      const float p0[3] = {ox, oy, oz};
      const float p1[3] = {ox + 1.0f, oy + 0.1f, oz};
      const float p2[3] = {ox + 1.1f, oy + 1.1f, oz};
      const float p3[3] = {ox + 0.1f, oy + 1.0f, oz};

      struct vk_ir_triangle_node *t = &tris[i];
      if (!second) {
         memcpy(t->coords[0], p0, sizeof(p0));
         memcpy(t->coords[1], p1, sizeof(p1));
         memcpy(t->coords[2], p3, sizeof(p3));
      } else {
         memcpy(t->coords[0], p1, sizeof(p1));
         memcpy(t->coords[1], p2, sizeof(p2));
         memcpy(t->coords[2], p3, sizeof(p3));
      }
      t->base.aabb.min = (vec3){
         fminf(t->coords[0][0], fminf(t->coords[1][0], t->coords[2][0])),
         fminf(t->coords[0][1], fminf(t->coords[1][1], t->coords[2][1])),
         fminf(t->coords[0][2], fminf(t->coords[1][2], t->coords[2][2])),
      };
      t->base.aabb.max = (vec3){
         fmaxf(t->coords[0][0], fmaxf(t->coords[1][0], t->coords[2][0])),
         fmaxf(t->coords[0][1], fmaxf(t->coords[1][1], t->coords[2][1])),
         fmaxf(t->coords[0][2], fmaxf(t->coords[1][2], t->coords[2][2])),
      };
      t->triangle_id = i;
      t->geometry_id_and_flags = gflags;
      init_ids[i] = pack_ir_id(i * leaf_stride, vk_ir_node_triangle);

      for (unsigned a = 0; a < 3; ++a) {
         float lo = ((float *)&t->base.aabb.min)[a];
         float hi = ((float *)&t->base.aabb.max)[a];
         if (lo < bmin[a]) bmin[a] = lo;
         if (hi > bmax[a]) bmax[a] = hi;
      }
   }
   if (active_tris == 0u) {
      bmin[0] = bmin[1] = bmin[2] = 0.0f;
      bmax[0] = bmax[1] = bmax[2] = 1.0f;
   }
   hdr->active_leaf_count = active_tris;
   for (unsigned a = 0; a < 3; ++a) {
      hdr->min_bounds[a] = to_emulated_float(bmin[a]);
      hdr->max_bounds[a] = to_emulated_float(bmax[a]);
   }

   /* 1. 4-way Morton sort (packed64). */
   uint32_t sort_flags = VK_BUILD_FLAG_PACKED_64BIT_KEYS | VK_BUILD_FLAG_UNIFORM_MORTON;
   if (leaf_bound <= VK_PACKED64_MORTON17_MAX_LEAVES)
      sort_flags |= VK_BUILD_FLAG_PACKED_64BIT_MORTON17;
   const uint32_t wg_size = 256u, kvs = 4u;
   const uint32_t sort_wgs = DIV_ROUND_UP(leaf_bound, wg_size * kvs);
   const uint32_t sort_passes = ((util_logbase2_ceil(sort_wgs) + 1) >> 1) + 1;
   VkPipeline p_sort = make_bvh_pipeline(ctx, morton_sort_packed64_spv,
                                         sizeof(morton_sort_packed64_spv),
                                         sort_flags, wg_size, kvs, true);
   struct morton_sort_args spush[8];
   for (uint32_t p = 0; p < sort_passes; ++p) {
      spush[p] = (struct morton_sort_args){
         .bvh = ir_gpu,
         .header = hdr_gpu,
         .ids_even = even_gpu,
         .ids_odd = odd_gpu,
         .counts = counts_gpu,
         .hploc_ranges = (p == 0 && leaf_bound > 1u) ? ranges_gpu : 0ul,
         .leaf_count = leaf_bound,
         .pass = p,
      };
   }
   dispatch_passes(ctx, p_sort, spush, sizeof(spush[0]), sort_passes, sort_wgs);
   vkDestroyPipeline(ctx->device, p_sort, NULL);

   /* 2. H-PLOC with shared-edge triangle pairing & mixed-opacity separation. */
   const uint64_t sorted_gpu = (sort_passes & 1u) ? odd_gpu : even_gpu;
   uint32_t hploc_flags = (sort_flags & VK_PACKED_64BIT_BUILD_FLAGS) |
                          VK_BUILD_FLAG_HPLOC_MERGE_CREDIT |
                          VK_BUILD_FLAG_HPLOC_TRIANGLE_PAIRS;
   if (mixed_opacity)
      hploc_flags |= VK_BUILD_FLAG_HPLOC_MIXED_OPACITY;
   VkPipeline p_hploc = make_bvh_pipeline(
      ctx, use_shuffle ? hploc_shuffle_spv : hploc_spv,
      use_shuffle ? sizeof(hploc_shuffle_spv) : sizeof(hploc_spv),
      hploc_flags, wg_size, kvs, true);
   const struct hploc_args hpush = {
      .header = hdr_gpu,
      .bvh = ir_gpu,
      .ids = sorted_gpu,
      .ranges = ranges_gpu,
      .cluster_ids = cids_gpu,
      .internal_node_base = root_off,
      .ir_leaf_stride = leaf_stride,
      .ir_leaf_type = vk_ir_node_triangle,
   };
   const uint32_t h_wgs = DIV_ROUND_UP(MAX2(active_tris, 1u), ctx->subgroup_size);
   dispatch_passes(ctx, p_hploc, &hpush, sizeof(hpush), 1, h_wgs);
   vkDestroyPipeline(ctx->device, p_hploc, NULL);

   assert(hdr->ir_internal_node_count == (active_tris <= 1u ? 1u : active_tris - 1u));

   /* 3. Unfused multi-WG agx3_plan (phases 0, 1, COLLAPSE, 2, 3, 4). */
   struct hk_agx3_plan_args pargs = {
      .intermediate_bvh = ir_gpu,
      .header = hdr_gpu,
      .nodes = pnodes_gpu,
      .jobs = pjobs_gpu,
      .envelope = env_gpu,
      .state = pstate_gpu,
      .output_bvh = out_gpu,
      .root_offset = root_off,
      .leaf_bound = leaf_bound,
      .node_bound = layout.node_bound,
      .slot_bound = layout.slot_bound,
      .resource_id = 42u,
      .geometry_type = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
      .build_flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR,
      .pairs = pairs ? 1u : 0u,
      .homogeneous_opacity = mixed_opacity ? 0u : 1u,
   };
   VkPipeline p_plan = make_plain_pipeline(
      ctx, pairs ? gen1_plan_pairs_spv : gen1_plan_spv,
      pairs ? sizeof(gen1_plan_pairs_spv) : sizeof(gen1_plan_spv));
   VkPipeline p_col = make_plain_pipeline(ctx, gen1_plan_collapse_spv,
                                          sizeof(gen1_plan_collapse_spv));
   static const uint32_t phases[] = {0u, 1u, HK_AGX3_PLAN_COLLAPSE, 2u, 3u, 4u};
   for (unsigned p = 0; p < ARRAY_SIZE(phases); ++p) {
      pargs.phase = phases[p];
      uint32_t threads = phases[p] == 4u ? 1u :
         (phases[p] == 1u || phases[p] == 2u || phases[p] == HK_AGX3_PLAN_COLLAPSE)
            ? max_internal : layout.node_bound;
      dispatch_passes(ctx, phases[p] == HK_AGX3_PLAN_COLLAPSE ? p_col : p_plan,
                      &pargs, sizeof(pargs), 1, DIV_ROUND_UP(threads, 64u));
   }
   vkDestroyPipeline(ctx->device, p_plan, NULL);
   vkDestroyPipeline(ctx->device, p_col, NULL);

   if (active_tris == 0u) {
      assert(pstate->error == HK_AGX3_PLAN_EMPTY);
      assert(pstate->job_count == 0u);
   } else {
      assert(pstate->error == 0u);
      assert(pstate->job_count > 0u && pstate->job_count <= layout.node_bound);
      assert(pstate->next_slot >= 3u && pstate->next_slot <= layout.slot_bound);
   }

   /* 4. Native leaf encoder (matching pairs & records-first mode). */
   if (pstate->job_count > 0u) {
      const uint32_t *lspv = records_first
         ? (pairs ? gen1_leaf_pairs_rf_spv : gen1_leaf_rf_spv)
         : (pairs ? gen1_leaf_pairs_spv : gen1_leaf_spv);
      const size_t lsz = records_first
         ? (pairs ? sizeof(gen1_leaf_pairs_rf_spv) : sizeof(gen1_leaf_rf_spv))
         : (pairs ? sizeof(gen1_leaf_pairs_spv) : sizeof(gen1_leaf_spv));
      VkPipeline p_leaf = make_plain_pipeline(ctx, lspv, lsz);
      const struct hk_agx3_leaf_args largs = {
         .jobs = pjobs_gpu,
         .status = lstatus_gpu,
         .job_count = pstate->job_count,
         .counts = pstate_gpu,
         .leaf_bound = leaf_bound,
         .slot_bias = 0u,
      };
      dispatch_passes(ctx, p_leaf, &largs, sizeof(largs), 1,
                      DIV_ROUND_UP(pstate->job_count, HK_AGX3_NODE_JOBS_PER_GROUP));
      vkDestroyPipeline(ctx->device, p_leaf, NULL);
      for (uint32_t j = 0; j < pstate->job_count; ++j)
         assert(lstatus[j] == HK_AGX3_LEAF_SUCCESS);
   }

   /* 5. Native envelope & metadata publication. */
   VkPipeline p_env = make_plain_pipeline(ctx, gen1_envelope_spv, sizeof(gen1_envelope_spv));
   const struct hk_agx3_envelope_args eargs = {
      .jobs = env_gpu,
      .status = estatus_gpu,
      .job_count = 1u,
      .reserved = 2u,
      .metadata = meta_gpu,
      .ir_header = hdr_gpu,
      .build_flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR,
      .node_bound = layout.node_bound,
   };
   dispatch_passes(ctx, p_env, &eargs, sizeof(eargs), 1, 1);
   vkDestroyPipeline(ctx->device, p_env, NULL);

   check_guards(&guards);
   assert(*estatus == HK_AGX3_LEAF_SUCCESS);
   assert(meta->native_base == out_gpu);
   assert(meta->version == LIBAGX_GEN1_AS_METADATA_VERSION);
   assert(meta->resource_id == 42u);
   assert(meta->geometry_type == VK_GEOMETRY_TYPE_TRIANGLES_KHR);
   assert(meta->image_bytes >= 192u && meta->image_bytes <= layout.as_bytes);
   if (active_tris == 0u) {
      assert(meta->image_bytes == 192u);
   } else {
      uint64_t self_ptr = 0;
      memcpy(&self_ptr, out_bvh + 144, sizeof(self_ptr));
      assert(self_ptr == out_gpu);
   }
}

static void
test_gen1_plan_unfused_multiwg_stress(struct context *ctx)
{
   /* End-to-end sort -> H-PLOC -> unfused multi-WG plan -> leaf -> envelope
    * across empty, tiny, mid, and large meshes (exercising concurrent cross-WG
    * classify() with paired triangles + split_clusters() on real GPU hardware). */
   static const uint32_t counts[] = { 0, 1, 2, 3, 17, 257, 1024, 1500, 4096, 5000 };
   unsigned runs = 0;
   for (unsigned i = 0; i < ARRAY_SIZE(counts); ++i) {
      const uint32_t n = counts[i];
      const uint32_t lb = n == 0u ? 1u : n;
      for (unsigned pairs = 0; pairs < 2u; ++pairs) {
         run_gen1_end_to_end_case(ctx, n, lb, pairs != 0, false, (i & 1u) != 0,
                                  (i & 2u) != 0, 0x71a7b206u ^ (i * 131u) ^ pairs);
         runs++;
      }
      if (n == 17u || n == 257u || n == 1500u || n == 4096u) {
         run_gen1_end_to_end_case(ctx, n, lb, true, true, true, true,
                                  0x51fc55a1u ^ n);
         runs++;
      }
   }

   /* Repeated multi-WG concurrency race stress on 1500 & 4096 paired triangles
    * (8x on discrete GPU hardware, 1x extra on Lavapipe CPU). */
   const unsigned iters = ctx->is_cpu ? 1u : 8u;
   for (unsigned it = 0; it < iters; ++it) {
      run_gen1_end_to_end_case(ctx, 1500u, 1500u, true, (it & 1u) != 0,
                               (it & 2u) != 0, true, 0xc0ffee00u + it);
      run_gen1_end_to_end_case(ctx, 4096u, 4096u, true, (it & 1u) != 0,
                               (it & 2u) != 0, false, 0xbaadf00du + it);
      runs += 2;
   }

   /* Negative control for collapse_budget() on an orphaned subtree containing
    * a solved triangle cluster with split_clusters() active: must report
    * HK_AGX3_PLAN_INDEX, never HK_AGX3_PLAN_CYCLE. */
   for (unsigned pairs = 0; pairs < 2u; ++pairs) {
      ctx->used = 0;
      struct guard_set guards = {0};
      const uint32_t leaf_count = 6u;
      const uint32_t leaf_stride = sizeof(struct vk_ir_triangle_node);
      const uint32_t root_off = leaf_count * leaf_stride;
      struct hk_agx3_as_layout layout;
      assert(hk_gen1_as_layout_init(leaf_count, &layout));

      uint64_t ir_gpu, hdr_gpu, nodes_gpu, jobs_gpu, env_gpu, state_gpu, out_gpu;
      uint8_t *ir = alloc_guarded(ctx, root_off + (leaf_count - 1u) * sizeof(struct vk_ir_box_node),
                                  64, &ir_gpu, &guards, "orphan_ir");
      struct vk_ir_header *hdr = alloc_guarded(ctx, sizeof(*hdr), 64, &hdr_gpu, &guards, "orphan_hdr");
      alloc_guarded(ctx, layout.node_bound * sizeof(struct hk_agx3_plan_node), 16, &nodes_gpu, &guards, "orphan_nodes");
      alloc_guarded(ctx, layout.node_bound * sizeof(struct hk_agx3_leaf_job), 16, &jobs_gpu, &guards, "orphan_jobs");
      alloc_guarded(ctx, sizeof(struct hk_agx3_envelope_job), 16, &env_gpu, &guards, "orphan_env");
      struct hk_agx3_plan_state *pstate =
         alloc_guarded(ctx, sizeof(*pstate) + 64u, 16, &state_gpu, &guards, "orphan_state");
      alloc_guarded(ctx, layout.as_bytes, 64, &out_gpu, &guards, "orphan_out");

      struct vk_ir_triangle_node *tris = (struct vk_ir_triangle_node *)ir;
      for (uint32_t i = 0; i < leaf_count; ++i) {
         float bx = (float)i * 2.0f;
         tris[i].coords[0][0] = bx;        tris[i].coords[0][1] = 0.0f; tris[i].coords[0][2] = 0.0f;
         tris[i].coords[1][0] = bx + 1.0f; tris[i].coords[1][1] = 0.0f; tris[i].coords[1][2] = 0.0f;
         tris[i].coords[2][0] = bx;        tris[i].coords[2][1] = 1.0f; tris[i].coords[2][2] = 0.0f;
         tris[i].base.aabb.min = (vec3){bx, 0.0f, 0.0f};
         tris[i].base.aabb.max = (vec3){bx + 1.0f, 1.0f, 0.0f};
         tris[i].triangle_id = i;
         tris[i].geometry_id_and_flags = VK_GEOMETRY_OPAQUE;
      }
      struct vk_ir_box_node *boxes = (struct vk_ir_box_node *)(ir + root_off);
      /* Box 0 = (t0, t1), Box 1 = (box0, t2) — orphaned subtree (not referenced
       * by root box 4!). Box 2 = (t3, t4), Box 3 = (box2, t5), Box 4 (root) = (box3, t0)
       * Wait: don't reuse t0 (would trigger DUPLICATE); make box 4 = (box2, t5) and
       * box 3 = (box0, t2) so box 1 & box 3 are orphaned with distinct leaves! */
      const uint32_t b_children[5][2] = {
         { pack_ir_id(0u * leaf_stride, vk_ir_node_triangle), pack_ir_id(1u * leaf_stride, vk_ir_node_triangle) },
         { pack_ir_id(root_off + 0u * (uint32_t)sizeof(struct vk_ir_box_node), vk_ir_node_internal), pack_ir_id(2u * leaf_stride, vk_ir_node_triangle) },
         { pack_ir_id(3u * leaf_stride, vk_ir_node_triangle), pack_ir_id(4u * leaf_stride, vk_ir_node_triangle) },
         { pack_ir_id(root_off + 1u * (uint32_t)sizeof(struct vk_ir_box_node), vk_ir_node_internal), VK_BVH_INVALID_NODE },
         { pack_ir_id(root_off + 2u * (uint32_t)sizeof(struct vk_ir_box_node), vk_ir_node_internal), pack_ir_id(5u * leaf_stride, vk_ir_node_triangle) },
      };
      for (uint32_t bi = 0; bi < 5u; ++bi) {
         boxes[bi].children[0] = b_children[bi][0];
         boxes[bi].children[1] = b_children[bi][1];
         boxes[bi].base.aabb.min = (vec3){0.0f, 0.0f, 0.0f};
         boxes[bi].base.aabb.max = (vec3){12.0f, 1.0f, 0.0f};
      }
      hdr->active_leaf_count = leaf_count;
      hdr->ir_internal_node_count = 5u;

      struct hk_agx3_plan_args pargs = {
         .intermediate_bvh = ir_gpu, .header = hdr_gpu,
         .nodes = nodes_gpu, .jobs = jobs_gpu, .envelope = env_gpu,
         .state = state_gpu, .output_bvh = out_gpu,
         .root_offset = root_off, .leaf_bound = leaf_count,
         .node_bound = layout.node_bound, .slot_bound = layout.slot_bound,
         .resource_id = 1u, .geometry_type = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
         .build_flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR,
         .pairs = pairs, .homogeneous_opacity = 1u,
      };
      VkPipeline p_plan = make_plain_pipeline(
         ctx, pairs ? gen1_plan_pairs_spv : gen1_plan_spv,
         pairs ? sizeof(gen1_plan_pairs_spv) : sizeof(gen1_plan_spv));
      VkPipeline p_col = make_plain_pipeline(ctx, gen1_plan_collapse_spv,
                                             sizeof(gen1_plan_collapse_spv));
      static const uint32_t phases[] = {0u, 1u, HK_AGX3_PLAN_COLLAPSE, 2u, 3u, 4u};
      for (unsigned p = 0; p < ARRAY_SIZE(phases); ++p) {
         pargs.phase = phases[p];
         dispatch_passes(ctx, phases[p] == HK_AGX3_PLAN_COLLAPSE ? p_col : p_plan,
                         &pargs, sizeof(pargs), 1, 1);
      }
      vkDestroyPipeline(ctx->device, p_plan, NULL);
      vkDestroyPipeline(ctx->device, p_col, NULL);
      check_guards(&guards);
      assert(pstate->error == HK_AGX3_PLAN_INDEX);
   }

   printf("gen1_plan unfused multi-WG end-to-end stress: %u full builds + orphan negative controls passed (0..5000 tris)\n",
          runs);
}

static void
test_gen1_updatable_split_direct_refit(struct context *ctx)
{
   /* Plan an updatable 10-triangle BLAS whose loose 6-tri bridge splits via
    * split_clusters() under both unfused and fused agx3_plan, save retained
    * jobs via agx3_refit, run agx3_direct_refit on a moved pose, and verify
    * bit-for-bit parity against a fresh gen1_leaf + gen1_envelope reference. */
   const uint32_t leaf_count = 10u;
   const uint32_t leaf_stride = sizeof(struct vk_ir_triangle_node);
   const uint32_t root_off = leaf_count * leaf_stride;
   struct hk_agx3_as_layout layout;
   assert(hk_gen1_as_layout_init(leaf_count, &layout));
   const uint64_t retained_off = ALIGN_POT(layout.as_bytes, 8u);
   const uint64_t retained_bytes =
      HK_AGX3_RETAINED_BYTES((uint64_t)layout.node_bound, (uint64_t)leaf_count);
   const uint64_t total_bytes = retained_off + retained_bytes;

   const uint32_t pairs_spec[9][2] = {
      { pack_ir_id(0u * leaf_stride, vk_ir_node_triangle), pack_ir_id(1u * leaf_stride, vk_ir_node_triangle) },
      { pack_ir_id(root_off + 0u * (uint32_t)sizeof(struct vk_ir_box_node), vk_ir_node_internal), pack_ir_id(2u * leaf_stride, vk_ir_node_triangle) },
      { pack_ir_id(3u * leaf_stride, vk_ir_node_triangle), pack_ir_id(4u * leaf_stride, vk_ir_node_triangle) },
      { pack_ir_id(root_off + 2u * (uint32_t)sizeof(struct vk_ir_box_node), vk_ir_node_internal), pack_ir_id(5u * leaf_stride, vk_ir_node_triangle) },
      { pack_ir_id(root_off + 1u * (uint32_t)sizeof(struct vk_ir_box_node), vk_ir_node_internal), pack_ir_id(root_off + 3u * (uint32_t)sizeof(struct vk_ir_box_node), vk_ir_node_internal) },
      { pack_ir_id(6u * leaf_stride, vk_ir_node_triangle), pack_ir_id(7u * leaf_stride, vk_ir_node_triangle) },
      { pack_ir_id(8u * leaf_stride, vk_ir_node_triangle), pack_ir_id(9u * leaf_stride, vk_ir_node_triangle) },
      { pack_ir_id(root_off + 5u * (uint32_t)sizeof(struct vk_ir_box_node), vk_ir_node_internal), pack_ir_id(root_off + 6u * (uint32_t)sizeof(struct vk_ir_box_node), vk_ir_node_internal) },
      { pack_ir_id(root_off + 4u * (uint32_t)sizeof(struct vk_ir_box_node), vk_ir_node_internal), pack_ir_id(root_off + 7u * (uint32_t)sizeof(struct vk_ir_box_node), vk_ir_node_internal) },
   };

   for (unsigned fused = 0; fused < 2u; ++fused) {
      for (unsigned rf = 0; rf < 2u; ++rf) {
         ctx->used = 0;
         struct guard_set guards = {0};
         uint64_t img_gpu, ref_img_gpu, meta_gpu, ref_meta_gpu, ir_gpu, hdr_gpu;
         uint64_t pnodes_gpu, pjobs_gpu, pstate_gpu, env_gpu, bounds_gpu;
         uint64_t status_gpu, estatus_gpu, rstatus_gpu, restatus_gpu, save_ids_gpu;
         uint64_t geom_gpu, vbuf_gpu, task_gpu, ends_gpu;

         uint8_t *img = alloc_guarded(ctx, total_bytes, 64, &img_gpu, &guards, "up_img");
         uint8_t *ref_img = alloc_guarded(ctx, total_bytes, 64, &ref_img_gpu, &guards, "up_ref_img");
         struct libagx_gen1_as_metadata *meta =
            alloc_guarded(ctx, sizeof(*meta), 8, &meta_gpu, &guards, "up_meta");
         struct libagx_gen1_as_metadata *ref_meta =
            alloc_guarded(ctx, sizeof(*ref_meta), 8, &ref_meta_gpu, &guards, "up_ref_meta");
         uint8_t *ir = alloc_guarded(ctx, root_off + 9u * sizeof(struct vk_ir_box_node),
                                     64, &ir_gpu, &guards, "up_ir");
         struct vk_ir_header *hdr =
            alloc_guarded(ctx, sizeof(*hdr), 64, &hdr_gpu, &guards, "up_hdr");
         alloc_guarded(ctx, layout.node_bound * sizeof(struct hk_agx3_plan_node),
                       16, &pnodes_gpu, &guards, "up_pnodes");
         struct hk_agx3_leaf_job *pjobs =
            alloc_guarded(ctx, layout.node_bound * sizeof(*pjobs), 16, &pjobs_gpu, &guards, "up_pjobs");
         struct hk_agx3_plan_state *pstate =
            alloc_guarded(ctx, sizeof(*pstate) + 64u, 16, &pstate_gpu, &guards, "up_pstate");
         struct hk_agx3_envelope_job *env_job =
            alloc_guarded(ctx, sizeof(*env_job), 16, &env_gpu, &guards, "up_env");
         alloc_guarded(ctx, layout.node_bound * sizeof(struct vk_aabb), 16, &bounds_gpu, &guards, "up_bounds");
         uint32_t *status = alloc_guarded(ctx, layout.node_bound * sizeof(uint32_t), 16, &status_gpu, &guards, "up_status");
         uint32_t *estatus = alloc_guarded(ctx, sizeof(uint32_t), 16, &estatus_gpu, &guards, "up_estatus");
         uint32_t *rstatus = alloc_guarded(ctx, layout.node_bound * sizeof(uint32_t), 16, &rstatus_gpu, &guards, "up_rstatus");
         uint32_t *restatus = alloc_guarded(ctx, sizeof(uint32_t), 16, &restatus_gpu, &guards, "up_restatus");
         alloc_guarded(ctx, layout.node_bound * sizeof(uint32_t), 16, &save_ids_gpu, &guards, "up_save");
         struct vk_bvh_geometry_data *geom = alloc_guarded(ctx, sizeof(*geom), 8, &geom_gpu, &guards, "up_geom");
         float *vbuf = alloc_guarded(ctx, leaf_count * 3u * 4u * sizeof(float), 16, &vbuf_gpu, &guards, "up_vbuf");
         struct hk_agx3_refit_direct_task *task = alloc_guarded(ctx, sizeof(*task), 8, &task_gpu, &guards, "up_task");
         uint32_t *ends = alloc_guarded(ctx, sizeof(uint32_t), 4, &ends_gpu, &guards, "up_ends");

         *geom = (struct vk_bvh_geometry_data){
            .data = vbuf_gpu,
            .geometry_id = VK_GEOMETRY_OPAQUE,
            .stride = 16u,
            .index_format = VK_INDEX_TYPE_NONE_KHR,
            .vertex_format = VK_FORMAT_R32G32B32A32_SFLOAT,
            .first_id = 0u,
         };

         VkPipeline p_leaf = make_plain_pipeline(ctx, rf ? gen1_leaf_rf_spv : gen1_leaf_spv,
                                                 rf ? sizeof(gen1_leaf_rf_spv) : sizeof(gen1_leaf_spv));
         VkPipeline p_env = make_plain_pipeline(ctx, gen1_envelope_spv, sizeof(gen1_envelope_spv));
         VkPipeline p_refit = make_plain_pipeline(ctx, gen1_refit_spv, sizeof(gen1_refit_spv));
         VkPipeline p_direct = make_plain_pipeline(ctx, rf ? gen1_direct_rf_f32_spv : gen1_direct_f32_spv,
                                                   rf ? sizeof(gen1_direct_rf_f32_spv) : sizeof(gen1_direct_f32_spv));

         for (unsigned pose = 0; pose < 2u; ++pose) {
            const float dx = pose ? 2.25f : 0.0f;
            const float dy = pose ? -1.5f : 0.0f;
            struct vk_ir_triangle_node *tris = (struct vk_ir_triangle_node *)ir;
            for (uint32_t i = 0; i < leaf_count; ++i) {
               float bx = ((i < 3u) ? (float)i * 0.2f :
                           (i < 6u) ? 60.0f + (float)(i - 3u) * 0.2f :
                                      120.0f + (float)(i - 6u) * 0.2f) + dx;
               float by = dy;
               float bz = (float)(i % 3u) * 0.125f;
               const float pts[3][3] = {
                  { bx, by, bz },
                  { bx + 0.5f, by, bz },
                  { bx, by + 0.5f, bz + 0.25f },
               };
               for (unsigned v = 0; v < 3u; ++v) {
                  vbuf[(i * 3u + v) * 4u + 0u] = pts[v][0];
                  vbuf[(i * 3u + v) * 4u + 1u] = pts[v][1];
                  vbuf[(i * 3u + v) * 4u + 2u] = pts[v][2];
                  vbuf[(i * 3u + v) * 4u + 3u] = 1.0f;
               }
               memcpy(tris[i].coords, pts, sizeof(pts));
               tris[i].base.aabb.min = (vec3){bx, by, bz};
               tris[i].base.aabb.max = (vec3){bx + 0.5f, by + 0.5f, bz + 0.25f};
               tris[i].triangle_id = i;
               tris[i].geometry_id_and_flags = VK_GEOMETRY_OPAQUE;
            }
            struct vk_ir_box_node *boxes = (struct vk_ir_box_node *)(ir + root_off);
            for (uint32_t bi = 0; bi < 9u; ++bi) {
               boxes[bi].children[0] = pairs_spec[bi][0];
               boxes[bi].children[1] = pairs_spec[bi][1];
               const struct vk_ir_node *c0 = (const struct vk_ir_node *)(ir + ir_id_offset(pairs_spec[bi][0]));
               const struct vk_ir_node *c1 = (const struct vk_ir_node *)(ir + ir_id_offset(pairs_spec[bi][1]));
               boxes[bi].base.aabb.min = (vec3){
                  fminf(c0->aabb.min.x, c1->aabb.min.x),
                  fminf(c0->aabb.min.y, c1->aabb.min.y),
                  fminf(c0->aabb.min.z, c1->aabb.min.z),
               };
               boxes[bi].base.aabb.max = (vec3){
                  fmaxf(c0->aabb.max.x, c1->aabb.max.x),
                  fmaxf(c0->aabb.max.y, c1->aabb.max.y),
                  fmaxf(c0->aabb.max.z, c1->aabb.max.z),
               };
            }
            hdr->active_leaf_count = leaf_count;
            hdr->ir_internal_node_count = 9u;

            if (pose == 0u) {
               /* Run real agx3_plan (unfused or fused) with ALLOW_UPDATE. */
               struct hk_agx3_plan_args pargs = {
                  .intermediate_bvh = ir_gpu, .header = hdr_gpu,
                  .nodes = pnodes_gpu, .jobs = pjobs_gpu, .envelope = env_gpu,
                  .state = pstate_gpu, .output_bvh = img_gpu,
                  .root_offset = root_off, .leaf_bound = leaf_count,
                  .node_bound = layout.node_bound, .slot_bound = layout.slot_bound,
                  .resource_id = 9u, .geometry_type = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
                  .build_flags = VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR,
                  .pairs = 0u, .homogeneous_opacity = 1u,
               };
               if (fused) {
                  VkPipeline p_fused = make_plain_pipeline(ctx, gen1_plan_fused_area_spv,
                                                           sizeof(gen1_plan_fused_area_spv));
                  dispatch_passes(ctx, p_fused, &pargs, sizeof(pargs), 1, 1);
                  vkDestroyPipeline(ctx->device, p_fused, NULL);
               } else {
                  VkPipeline p_plan = make_plain_pipeline(ctx, gen1_plan_spv, sizeof(gen1_plan_spv));
                  VkPipeline p_col = make_plain_pipeline(ctx, gen1_plan_collapse_spv,
                                                         sizeof(gen1_plan_collapse_spv));
                  static const uint32_t phases[] = {0u, 1u, HK_AGX3_PLAN_COLLAPSE, 2u, 3u, 4u};
                  for (unsigned p = 0; p < ARRAY_SIZE(phases); ++p) {
                     pargs.phase = phases[p];
                     dispatch_passes(ctx, phases[p] == HK_AGX3_PLAN_COLLAPSE ? p_col : p_plan,
                                     &pargs, sizeof(pargs), 1, 1);
                  }
                  vkDestroyPipeline(ctx->device, p_plan, NULL);
                  vkDestroyPipeline(ctx->device, p_col, NULL);
               }
               /* Verify the loose 6-tri cluster split into 2 leaves (4 jobs total). */
               assert(pstate->error == 0u);
               assert(pstate->job_count == 4u);
            }

            const bool is_ref = (pose == 1u);
            for (uint32_t j = 0; j < pstate->job_count; ++j)
               pjobs[j].output_bvh = is_ref ? ref_img_gpu : img_gpu;
            env_job->output_bvh = is_ref ? ref_img_gpu : img_gpu;

            const struct hk_agx3_leaf_args largs = {
               .jobs = pjobs_gpu,
               .status = is_ref ? rstatus_gpu : status_gpu,
               .job_count = pstate->job_count,
               .counts = pstate_gpu,
               .leaf_bound = leaf_count,
               .slot_bias = 0u,
            };
            dispatch_passes(ctx, p_leaf, &largs, sizeof(largs), 1, 1);

            const struct hk_agx3_envelope_args eargs = {
               .jobs = env_gpu,
               .status = is_ref ? restatus_gpu : estatus_gpu,
               .job_count = 1u,
               .reserved = 2u,
               .metadata = is_ref ? ref_meta_gpu : meta_gpu,
               .ir_header = hdr_gpu,
               .retained_offset = retained_off,
               .build_flags = VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR,
               .node_bound = layout.node_bound,
            };
            dispatch_passes(ctx, p_env, &eargs, sizeof(eargs), 1, 1);

            if (pose == 0u) {
               static const uint32_t rphases[] = {
                  HK_AGX3_REFIT_SAVE, HK_AGX3_REFIT_NUMBER,
                  HK_AGX3_REFIT_COUNT_LEVELS, HK_AGX3_REFIT_LIST_LEVELS,
               };
               for (unsigned rp = 0; rp < ARRAY_SIZE(rphases); ++rp) {
                  const struct hk_agx3_refit_args rargs = {
                     .retained = img_gpu + retained_off,
                     .intermediate_bvh = ir_gpu,
                     .header = hdr_gpu,
                     .plan_nodes = pnodes_gpu,
                     .plan_jobs = pjobs_gpu,
                     .plan_state = pstate_gpu,
                     .output_bvh = img_gpu,
                     .root_offset = root_off,
                     .leaf_bound = leaf_count,
                     .node_bound = layout.node_bound,
                     .phase = rphases[rp],
                     .geometry_type = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
                     .status = save_ids_gpu,
                  };
                  dispatch_passes(ctx, p_refit, &rargs, sizeof(rargs), 1,
                                  DIV_ROUND_UP(layout.node_bound, HK_AGX3_REFIT_GROUP_SIZE));
               }
            } else {
               memset(img, 0xcc, retained_off);
               memset(status, 0xff, layout.node_bound * sizeof(uint32_t));
               *estatus = UINT32_MAX;
               *task = (struct hk_agx3_refit_direct_task){
                  .metadata = meta_gpu,
                  .bounds = bounds_gpu,
                  .output_bvh = img_gpu,
                  .status = status_gpu,
                  .envelope_status = estatus_gpu,
                  .geometries = geom_gpu,
                  .geometry_count = 1u,
                  .slot_bias = 0u,
                  .leaf_bound = leaf_count,
                  .node_bound = layout.node_bound,
                  .resource_id = 9u,
                  .build_flags = VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR,
               };
               ends[0] = 1u;
               const struct hk_agx3_refit_direct_batch_args bargs = {
                  .tasks = task_gpu,
                  .group_ends = ends_gpu,
                  .count = 1u,
                  .base_group = 0u,
               };
               dispatch_passes(ctx, p_direct, &bargs, sizeof(bargs), 1, 1);

               check_guards(&guards);
               assert(*restatus == HK_AGX3_LEAF_SUCCESS);
               assert(*estatus == HK_AGX3_LEAF_SUCCESS);
               for (uint32_t j = 0; j < pstate->job_count; ++j) {
                  assert(rstatus[j] == HK_AGX3_LEAF_SUCCESS);
                  assert(status[j] == HK_AGX3_LEAF_SUCCESS);
               }
               assert(meta->native_base == img_gpu);
               assert(meta->image_bytes == ref_meta->image_bytes);
               assert(meta->storage_bytes == ref_meta->storage_bytes);
               const uint64_t *got = (const uint64_t *)img;
               const uint64_t *ref = (const uint64_t *)ref_img;
               for (uint64_t w = 0; w < meta->image_bytes / 8u; ++w) {
                  if (w == 18u) {
                     assert(got[w] == img_gpu && ref[w] == ref_img_gpu);
                     continue;
                  }
                  assert(got[w] == ref[w]);
               }
            }
         }
         vkDestroyPipeline(ctx->device, p_leaf, NULL);
         vkDestroyPipeline(ctx->device, p_env, NULL);
         vkDestroyPipeline(ctx->device, p_refit, NULL);
         vkDestroyPipeline(ctx->device, p_direct, NULL);
      }
   }
   printf("gen1_updatable_split_direct_refit (unfused/fused x blocks/records-first): bit-for-bit parity passed\n");
}

int
main(void)
{
   struct context ctx = {0};
   if (!init(&ctx)) {
      printf("Skipping BVH 4-way/H-PLOC test: no conformant Vulkan 1.2 device\n");
      return 77;
   }

   test_morton_sort_4way(&ctx);
   test_hploc_pairs_and_opacity(&ctx);
   test_leaf_instances_parity(&ctx);
   test_gen1_plan_triangle_split_and_parity(&ctx);
   test_gen1_plan_unfused_multiwg_stress(&ctx);
   test_gen1_direct_refit_bit_exact(&ctx);
   test_gen1_updatable_split_direct_refit(&ctx);

   fini(&ctx);
   return 0;
}
