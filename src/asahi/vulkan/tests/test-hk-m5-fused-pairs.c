/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Execute M5 planners and their indirect node and envelope encoders
 * on common IR fixtures using Vulkan compute.
 */
#undef NDEBUG
#include <assert.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#include "hk_agx3_as_layout.h"
#include "lib/agx_rt_bvh.h"
#include "libagx/agx3_as_copy.h"
#include "libagx/as_properties.h"

static const uint32_t phased_spv[] = {
#include "bvh/hk_agx3_m5_legacy_plan_pairs.spv.h"
};
static const uint32_t fused_spv[] = {
#include "bvh/hk_agx3_m5_legacy_plan_fused_pairs.spv.h"
};
static const uint32_t node_spv[] = {
#include "bvh/hk_agx3_m5_legacy_leaf_pairs.spv.h"
};
static const uint32_t sah_phased_pairs_spv[] = {
#include "bvh/hk_agx3_m5_legacy_plan_sah_pairs.spv.h"
};
static const uint32_t sah_fused_pairs_spv[] = {
#include "bvh/hk_agx3_m5_legacy_plan_sah_fused_pairs.spv.h"
};
static const uint32_t sah_phased_spv[] = {
#include "bvh/hk_agx3_m5_legacy_plan_sah.spv.h"
};
static const uint32_t sah_fused_spv[] = {
#include "bvh/hk_agx3_m5_legacy_plan_sah_fused.spv.h"
};
static const uint32_t phased_single_spv[] = {
#include "bvh/hk_agx3_m5_legacy_plan.spv.h"
};
static const uint32_t fused_single_spv[] = {
#include "bvh/hk_agx3_m5_legacy_plan_fused.spv.h"
};
static const uint32_t node_single_spv[] = {
#include "bvh/hk_agx3_m5_legacy_leaf.spv.h"
};
static const uint32_t tlas_fused_spv[] = {
#include "bvh/hk_agx3_m5_legacy_tlas_fused.spv.h"
};
static const uint32_t tlas_sah_fused_spv[] = {
#include "bvh/hk_agx3_m5_legacy_tlas_sah_fused.spv.h"
};
static const uint32_t sah_instances_spv[] = {
#include "bvh/hk_agx3_m5_legacy_plan_sah_instances.spv.h"
};
static const uint32_t sah_instances_fused_spv[] = {
#include "bvh/hk_agx3_m5_legacy_plan_sah_instances_fused.spv.h"
};
static const uint32_t envelope_spv[] = {
#include "bvh/hk_agx3_m5_legacy_envelope.spv.h"
};

#define VK_CHECK(call) do {                                                  \
   VkResult result = (call);                                                 \
   if (result != VK_SUCCESS) {                                               \
      fprintf(stderr, "%s failed: %d\n", #call, result);                     \
      abort();                                                               \
   }                                                                         \
} while (0)

enum {
   MAX_LEAVES = 8191,
   MAX_NODES = 2 * MAX_LEAVES,
   MAX_SLOTS = 4 * MAX_LEAVES + 1,
   MAX_BATCH = 3,
};

struct input {
   struct vk_ir_header header;
   _Alignas(8) uint32_t ir[MAX_LEAVES * sizeof(struct vk_ir_triangle_node) / 4 +
               MAX_LEAVES * sizeof(struct vk_ir_box_node) / 4];
};

struct output {
   struct hk_agx3_plan_node nodes[MAX_NODES];
   struct hk_agx3_leaf_job jobs[MAX_NODES];
   struct hk_agx3_envelope_job envelope;
   struct hk_agx3_plan_state state;
   VkDispatchIndirectCommand dispatch;
   uint32_t node_status[MAX_NODES];
   uint32_t envelope_status;
   uint64_t image[MAX_SLOTS * 8 + 160];
};

struct fixture {
   struct input inputs[MAX_BATCH];
   struct output outputs[MAX_BATCH][2];
};

enum planner {
   LEGACY,
   SAH,
   PLANNERS,
};

struct context {
   VkDevice dev;
   VkQueue queue;
   VkCommandPool pool;
   VkCommandBuffer cmd;
   VkBuffer buffer;
   VkDeviceMemory memory;
   VkDeviceAddress address;
   struct fixture *map;
   VkPipelineLayout layout;
   VkPipeline plan[PLANNERS][2][2]; /* planner, pairs, fused */
   VkPipeline node[2], envelope;
   VkPipeline tlas[PLANNERS], sah_instances[2];
};

static VkPipeline
create_pipeline(VkDevice dev, VkPipelineLayout layout, const uint32_t *spv,
                size_t bytes)
{
   VkShaderModule module;
   const VkShaderModuleCreateInfo shader = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = bytes, .pCode = spv,
   };
   VK_CHECK(vkCreateShaderModule(dev, &shader, NULL, &module));
   const VkComputePipelineCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = module, .pName = "main",
      },
      .layout = layout,
   };
   VkPipeline pipeline;
   VK_CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &info, NULL, &pipeline));
   vkDestroyShaderModule(dev, module, NULL);
   return pipeline;
}

static bool
init_context(struct context *ctx, VkInstance instance)
{
   uint32_t count = 0;
   VkResult result = vkEnumeratePhysicalDevices(instance, &count, NULL);
   if (result == VK_ERROR_INITIALIZATION_FAILED || !count)
      return false;
   assert(result == VK_SUCCESS);
   VkPhysicalDevice *devices = calloc(count, sizeof(*devices));
   assert(devices);
   VK_CHECK(vkEnumeratePhysicalDevices(instance, &count, devices));

   VkPhysicalDevice phys = VK_NULL_HANDLE;
   VkPhysicalDeviceProperties selected = {0};
   for (uint32_t i = 0; i < count; i++) {
      VkPhysicalDeviceSubgroupProperties subgroup = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES,
      };
      VkPhysicalDeviceProperties2 props = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
         .pNext = &subgroup,
      };
      vkGetPhysicalDeviceProperties2(devices[i], &props);
      const VkSubgroupFeatureFlags ops =
         VK_SUBGROUP_FEATURE_CLUSTERED_BIT | VK_SUBGROUP_FEATURE_SHUFFLE_BIT |
         VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT;
      if (props.properties.apiVersion >= VK_API_VERSION_1_2 &&
          props.properties.limits.maxComputeWorkGroupInvocations >=
             HK_AGX3_PLAN_FUSED_GROUP_SIZE &&
          subgroup.subgroupSize >= 8 && (subgroup.supportedOperations & ops) == ops) {
         phys = devices[i];
         selected = props.properties;
         break;
      }
   }
   free(devices);
   if (!phys)
      return false;

   uint32_t families = 0;
   vkGetPhysicalDeviceQueueFamilyProperties(phys, &families, NULL);
   VkQueueFamilyProperties *queues = calloc(families, sizeof(*queues));
   vkGetPhysicalDeviceQueueFamilyProperties(phys, &families, queues);
   uint32_t family = 0;
   while (family < families && !(queues[family].queueFlags & VK_QUEUE_COMPUTE_BIT))
      family++;
   free(queues);
   assert(family < families);

   VkPhysicalDeviceVulkan12Features features12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
   };
   VkPhysicalDeviceFeatures2 features = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &features12,
   };
   vkGetPhysicalDeviceFeatures2(phys, &features);
   if (!features.features.shaderInt64 || !features.features.shaderInt16 ||
       !features12.shaderInt8 || !features12.bufferDeviceAddress ||
       !features12.scalarBlockLayout)
      return false;

   const bool tlas = features12.vulkanMemoryModel &&
      selected.limits.maxPushConstantsSize >= sizeof(struct hk_m5_tlas_fused_args);
   printf("Vulkan compute device %s\n", selected.deviceName);

   const VkPhysicalDeviceVulkan12Features enable12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .shaderInt8 = VK_TRUE, .bufferDeviceAddress = VK_TRUE,
      .scalarBlockLayout = VK_TRUE, .vulkanMemoryModel = tlas,
   };
   const float priority = 1.0f;
   const VkDeviceQueueCreateInfo q = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueFamilyIndex = family, .queueCount = 1, .pQueuePriorities = &priority,
   };
   const VkDeviceCreateInfo dev = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = &enable12,
      .queueCreateInfoCount = 1, .pQueueCreateInfos = &q,
      .pEnabledFeatures = &(VkPhysicalDeviceFeatures) {
         .shaderInt64 = VK_TRUE, .shaderInt16 = VK_TRUE,
      },
   };
   VK_CHECK(vkCreateDevice(phys, &dev, NULL, &ctx->dev));
   vkGetDeviceQueue(ctx->dev, family, 0, &ctx->queue);
   VK_CHECK(vkCreateCommandPool(ctx->dev, &(VkCommandPoolCreateInfo) {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .queueFamilyIndex = family,
   }, NULL, &ctx->pool));
   VK_CHECK(vkAllocateCommandBuffers(ctx->dev, &(VkCommandBufferAllocateInfo) {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = ctx->pool, .commandBufferCount = 1,
   }, &ctx->cmd));

   VK_CHECK(vkCreateBuffer(ctx->dev, &(VkBufferCreateInfo) {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = sizeof(struct fixture),
      .usage = VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
               VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
   }, NULL, &ctx->buffer));
   VkMemoryRequirements req;
   vkGetBufferMemoryRequirements(ctx->dev, ctx->buffer, &req);
   VkPhysicalDeviceMemoryProperties mem;
   vkGetPhysicalDeviceMemoryProperties(phys, &mem);
   VkMemoryPropertyFlags coherent =
      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
   uint32_t type = 0;
   while (type < mem.memoryTypeCount &&
          (!(req.memoryTypeBits & (1u << type)) ||
           (mem.memoryTypes[type].propertyFlags & coherent) != coherent))
      type++;
   assert(type < mem.memoryTypeCount);
   VK_CHECK(vkAllocateMemory(ctx->dev, &(VkMemoryAllocateInfo) {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .pNext = &(VkMemoryAllocateFlagsInfo) {
         .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
         .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
      },
      .allocationSize = req.size, .memoryTypeIndex = type,
   }, NULL, &ctx->memory));
   VK_CHECK(vkBindBufferMemory(ctx->dev, ctx->buffer, ctx->memory, 0));
   void *map;
   VK_CHECK(vkMapMemory(ctx->dev, ctx->memory, 0, VK_WHOLE_SIZE, 0, &map));
   ctx->map = map;
   ctx->address = vkGetBufferDeviceAddress(ctx->dev, &(VkBufferDeviceAddressInfo) {
      .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, .buffer = ctx->buffer,
   });

   const VkPushConstantRange range = {
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      .size = tlas ? sizeof(struct hk_m5_tlas_fused_args) : sizeof(struct hk_agx3_plan_args),
   };
   VK_CHECK(vkCreatePipelineLayout(ctx->dev, &(VkPipelineLayoutCreateInfo) {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .pushConstantRangeCount = 1, .pPushConstantRanges = &range,
   }, NULL, &ctx->layout));
#define PIPELINE(spv) create_pipeline(ctx->dev, ctx->layout, spv, sizeof(spv))
   ctx->plan[LEGACY][0][0] = PIPELINE(phased_single_spv);
   ctx->plan[LEGACY][0][1] = PIPELINE(fused_single_spv);
   ctx->plan[LEGACY][1][0] = PIPELINE(phased_spv);
   ctx->plan[LEGACY][1][1] = PIPELINE(fused_spv);
   ctx->plan[SAH][0][0] = PIPELINE(sah_phased_spv);
   ctx->plan[SAH][0][1] = PIPELINE(sah_fused_spv);
   ctx->plan[SAH][1][0] = PIPELINE(sah_phased_pairs_spv);
   ctx->plan[SAH][1][1] = PIPELINE(sah_fused_pairs_spv);
   if (tlas) {
      ctx->tlas[LEGACY] = PIPELINE(tlas_fused_spv);
      ctx->tlas[SAH] = PIPELINE(tlas_sah_fused_spv);
      ctx->sah_instances[0] = PIPELINE(sah_instances_spv);
      ctx->sah_instances[1] = PIPELINE(sah_instances_fused_spv);
   }
   ctx->node[0] = PIPELINE(node_single_spv);
   ctx->node[1] = PIPELINE(node_spv);
#undef PIPELINE
   ctx->envelope = create_pipeline(ctx->dev, ctx->layout, envelope_spv, sizeof(envelope_spv));
   return true;
}

static void
fini_context(const struct context *ctx)
{
   vkDestroyPipeline(ctx->dev, ctx->envelope, NULL);
   for (unsigned i = 0; i < PLANNERS; i++)
      vkDestroyPipeline(ctx->dev, ctx->tlas[i], NULL);
   for (unsigned i = 0; i < 2; i++)
      vkDestroyPipeline(ctx->dev, ctx->sah_instances[i], NULL);
   for (unsigned plan = 0; plan < PLANNERS; plan++)
      for (unsigned pairs = 0; pairs < 2; pairs++)
         for (unsigned fused = 0; fused < 2; fused++)
            vkDestroyPipeline(ctx->dev, ctx->plan[plan][pairs][fused], NULL);
   for (unsigned pairs = 0; pairs < 2; pairs++)
      vkDestroyPipeline(ctx->dev, ctx->node[pairs], NULL);
   vkDestroyPipelineLayout(ctx->dev, ctx->layout, NULL);
   vkDestroyCommandPool(ctx->dev, ctx->pool, NULL);
   vkUnmapMemory(ctx->dev, ctx->memory);
   vkDestroyBuffer(ctx->dev, ctx->buffer, NULL);
   vkFreeMemory(ctx->dev, ctx->memory, NULL);
   vkDestroyDevice(ctx->dev, NULL);
}

enum geometry {
   SHARED_EDGE,
   DEGENERATE,
   DIFFERENT_GEOMETRY,
   MIXED_OPACITY,
};

enum topology {
   STRIP,
   GRID,
   COMB,
   SCENE,
};

struct sample {
   uint32_t leaves, active, node_bound;
   enum geometry geometry;
   unsigned a_rotation, b_rotation;
   bool opaque, extra_root, unpaired, updateable, instances, retained;
   enum topology topology;
   unsigned pairs, jobs;
};

static struct vk_aabb
union_aabb(struct vk_aabb a, struct vk_aabb b)
{
   return (struct vk_aabb) {
      .min = {fminf(a.min.x, b.min.x), fminf(a.min.y, b.min.y), fminf(a.min.z, b.min.z)},
      .max = {fmaxf(a.max.x, b.max.x), fmaxf(a.max.y, b.max.y), fmaxf(a.max.z, b.max.z)},
   };
}

static uint32_t
add_box(struct input *input, uint32_t root_offset, uint32_t a, uint32_t b)
{
   uint32_t offset = root_offset +
      input->header.ir_internal_node_count++ * sizeof(struct vk_ir_box_node);
   struct vk_ir_box_node box = {
      .children = {a, b},
   };
   assert(a != VK_BVH_INVALID_NODE);
   memcpy(&box.base, &input->ir[(a & ~3u) / 4], sizeof(box.base));
   if (b != VK_BVH_INVALID_NODE) {
      struct vk_ir_node other;
      memcpy(&other, &input->ir[(b & ~3u) / 4], sizeof(other));
      box.base.aabb = union_aabb(box.base.aabb, other.aabb);
   }
   memcpy(&input->ir[offset / 4], &box, sizeof(box));
   return offset | vk_ir_node_internal;
}

static uint32_t
make_subtree(struct input *input, uint32_t root_offset, unsigned first,
             unsigned count, enum topology topology)
{
   if (count == 1)
      return first * sizeof(struct vk_ir_triangle_node);
   /* Keep the two triangles of each square as siblings. */
   unsigned left = count <= 2 ? 1 : 2 * ((count + 1) / 4);
   if (topology == COMB && count > 2)
      left = 2;
   if (topology == SCENE && count > 16)
      left = 2 * ((count + 5) / 8);
   uint32_t a = make_subtree(input, root_offset, first, left, topology);
   uint32_t b = make_subtree(input, root_offset, first + left, count - left, topology);
   return add_box(input, root_offset, a, b);
}

/* Morton-ordered tiles and a multilevel scene with uneven object groups.
 * Each tile's two triangles share an edge. Scaled and layered groups vary
 * AABB area and put multiple hit distances along the same ray. */
static void
place_vertex(float v[3], unsigned tile, enum topology topology)
{
   unsigned x = 0, y = 0;
   if (topology == STRIP || topology == COMB) {
      v[0] += tile * 2;
      return;
   }

   for (unsigned bit = 0, morton = tile; morton != 0; bit++, morton >>= 2) {
      x |= (morton & 1u) << bit;
      y |= ((morton >> 1) & 1u) << bit;
   }
   if (topology == GRID) {
      v[0] += x * 2;
      v[1] += y * 2;
      return;
   }

   unsigned group = tile / 32;
   float size = 1u << (group % 3);
   v[0] = (v[0] + (x % 8) * 2) * size + (group % 8) * 64;
   v[1] = (v[1] + (y % 4) * 2) * size + ((group / 8) % 4) * 48;
   v[2] += (group / 32) * 5 + (x % 3);
}

static void
make_input(struct input *input, const struct sample *sample)
{
   const float coord[2][3][3] = {
      {{0, 0, 1}, {1, 0, 1}, {0, 1, 1}},
      {{0, 1, 1}, {1, 0, 1}, {1, 1, 1}},
   };
   input->header.active_leaf_count = sample->active;
   for (unsigned i = 0; i < sample->active; i++) {
      unsigned side = i % 2, rotation = side ? sample->b_rotation : sample->a_rotation;
      struct vk_ir_triangle_node tri = {
         .triangle_id = i,
         .geometry_id_and_flags = 7 | (sample->opaque ? VK_GEOMETRY_OPAQUE : 0),
      };
      if (side && sample->geometry == DIFFERENT_GEOMETRY)
         tri.geometry_id_and_flags++;
      if (side && sample->geometry == MIXED_OPACITY)
         tri.geometry_id_and_flags ^= VK_GEOMETRY_OPAQUE;
      for (unsigned v = 0; v < 3; v++) {
         unsigned src = (v + rotation) % 3;
         memcpy(tri.coords[v], coord[side][src], sizeof(tri.coords[v]));
         if (side && src == 2 && sample->geometry == DEGENERATE)
            tri.coords[v][0] = tri.coords[v][1] = 0.5f;
         place_vertex(tri.coords[v], i / 2, sample->topology);
         vec3 p = {tri.coords[v][0], tri.coords[v][1], tri.coords[v][2]};
         struct vk_aabb point = {.min = p, .max = p};
         tri.base.aabb = v == 0 ? point : union_aabb(tri.base.aabb, point);
      }
      memcpy(&input->ir[i * sizeof(tri) / 4], &tri, sizeof(tri));
   }
   uint32_t root_offset = sample->leaves * sizeof(struct vk_ir_triangle_node);
   if (sample->active == 1)
      add_box(input, root_offset, 0, VK_BVH_INVALID_NODE);
   else if (sample->active) {
      uint32_t root = make_subtree(input, root_offset, 0, sample->active, sample->topology);
      if (sample->extra_root)
         add_box(input, root_offset, root, VK_BVH_INVALID_NODE);
   }
   assert(input->header.ir_internal_node_count <= sample->node_bound - sample->leaves);
}

static VkDeviceAddress
address(const struct context *ctx, const void *mem)
{
   return ctx->address + ((const char *)mem - (const char *)ctx->map);
}

static struct hk_agx3_plan_args
plan_args(const struct context *ctx, const struct sample *sample, unsigned item,
          unsigned mode)
{
   struct input *in = &ctx->map->inputs[item];
   struct output *out = &ctx->map->outputs[item][mode];
   struct hk_agx3_as_layout layout;
   assert(hk_agx3_as_layout_init(sample->leaves, &layout));
   const uint32_t leaf_size = sample->instances ? sizeof(struct vk_ir_instance_node)
                                                : sizeof(struct vk_ir_triangle_node);
   return (struct hk_agx3_plan_args) {
      .intermediate_bvh = address(ctx, in->ir),
      .header = address(ctx, &in->header), .nodes = address(ctx, out->nodes),
      .jobs = address(ctx, out->jobs), .envelope = address(ctx, &out->envelope),
      .state = address(ctx, &out->state),
      .output_bvh = (address(ctx, out->image) + 1023) & ~UINT64_C(1023),
      .root_offset = sample->leaves * leaf_size,
      .leaf_bound = sample->leaves, .node_bound = sample->node_bound,
      .slot_bound = sample->instances ? layout.slot_bound : MAX_SLOTS,
      .resource_id = 19,
      .geometry_type = sample->instances ? VK_GEOMETRY_TYPE_INSTANCES_KHR
                                         : VK_GEOMETRY_TYPE_TRIANGLES_KHR,
      .pairs = !sample->instances && !sample->unpaired,
   };
}

static void
barrier(const struct context *ctx, bool indirect)
{
   VkMemoryBarrier mem = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
      .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
      .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
   };
   VkPipelineStageFlags dst = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
   if (indirect) {
      mem.dstAccessMask |= VK_ACCESS_INDIRECT_COMMAND_READ_BIT;
      dst |= VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT;
   }
   vkCmdPipelineBarrier(ctx->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                        dst, 0, 1, &mem, 0, NULL, 0, NULL);
}

static void
bind(const struct context *ctx, VkPipeline pipeline, unsigned bytes, const void *args)
{
   vkCmdBindPipeline(ctx->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
   vkCmdPushConstants(ctx->cmd, ctx->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, bytes, args);
}

static void
run_batch(const struct context *ctx, const struct sample *samples, unsigned count,
          unsigned mode, enum planner planner, bool try_fused,
          unsigned expected_barriers, unsigned expected_dispatches)
{
   VK_CHECK(vkResetCommandPool(ctx->dev, ctx->pool, 0));
   VK_CHECK(vkBeginCommandBuffer(ctx->cmd, &(VkCommandBufferBeginInfo) {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   }));
   struct hk_agx3_plan_args args[MAX_BATCH];
   unsigned phases[MAX_BATCH], plan_phases = 1, dispatches = 0;
   bool fused_tlas[MAX_BATCH];
   for (unsigned i = 0; i < count; i++) {
      args[i] = plan_args(ctx, &samples[i], i, mode);
      args[i].build_flags = planner == SAH || samples[i].instances
         ? VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR
         : VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR;
      if (samples[i].updateable || samples[i].retained) {
         args[i].build_flags = VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR |
                               VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
      }
      const bool sah = m5_plan_use_sah(&args[i], planner == LEGACY, planner == LEGACY);
      assert(sah == (planner == SAH));
      phases[i] = try_fused ? m5_plan_phase_count(&args[i], sah) : 5u + sah;
      fused_tlas[i] = phases[i] == 1 && samples[i].instances && !samples[i].retained;
      if (phases[i] > plan_phases)
         plan_phases = phases[i];
   }
   for (unsigned phase = 0; phase < plan_phases; phase++) {
      for (unsigned i = 0; i < count; i++) {
         if (phase >= phases[i])
            continue;
         bool fused = phases[i] == 1;
         args[i].phase = phase;
         struct output *out = &ctx->map->outputs[i][mode];
         if (fused_tlas[i]) {
            const struct hk_m5_tlas_fused_args push = {
               .plan = args[i], .node_status = address(ctx, out->node_status),
               .envelope_status = address(ctx, &out->envelope_status),
            };
            bind(ctx, ctx->tlas[planner], sizeof(push), &push);
         } else {
            VkPipeline pipeline = samples[i].instances && planner == SAH
               ? ctx->sah_instances[fused] : ctx->plan[planner][args[i].pairs][fused];
            bind(ctx, pipeline, sizeof(args[i]), &args[i]);
         }
         /* An all-inactive reference still runs lane zero in phase 0. */
         unsigned groups = (args[i].node_bound + 63) / 64;
         vkCmdDispatch(ctx->cmd, fused || phase + 1 == phases[i] || !groups ? 1 : groups, 1, 1);
         dispatches++;
      }
      barrier(ctx, phase + 1 == plan_phases);
   }
   assert(plan_phases - 1 == expected_barriers);
   assert(dispatches == expected_dispatches);

   for (unsigned i = 0; i < count; i++) {
      if (fused_tlas[i])
         continue;
      struct output *out = &ctx->map->outputs[i][mode];
      const struct hk_agx3_leaf_args node = {
         .jobs = args[i].jobs, .status = address(ctx, out->node_status),
         .job_count = args[i].node_bound, .counts = args[i].state,
         .leaf_bound = args[i].leaf_bound,
      };
      bind(ctx, ctx->node[args[i].pairs], sizeof(node), &node);
      assert(address(ctx, &out->dispatch) == args[i].state + HK_AGX3_PLAN_ENCODE_DISPATCH);
      vkCmdDispatchIndirect(ctx->cmd, ctx->buffer, address(ctx, &out->dispatch) - ctx->address);
      const struct hk_m5_envelope_args env = {
         .jobs = args[i].envelope, .status = address(ctx, &out->envelope_status),
         .job_count = 1,
      };
      bind(ctx, ctx->envelope, sizeof(env), &env);
      vkCmdDispatch(ctx->cmd, 1, 1, 1);
   }

   const VkMemoryBarrier host = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
      .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT, .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
   };
   vkCmdPipelineBarrier(ctx->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                        VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &host, 0, NULL, 0, NULL);
   VK_CHECK(vkEndCommandBuffer(ctx->cmd));
   VK_CHECK(vkQueueSubmit(ctx->queue, 1, &(VkSubmitInfo) {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1,
      .pCommandBuffers = &ctx->cmd,
   }, VK_NULL_HANDLE));
   VK_CHECK(vkQueueWaitIdle(ctx->queue));
}

struct comparison {
   const struct context *ctx;
   const struct sample *sample;
   const struct output *out[2];
   const uint64_t *image[2];
   const struct input *input;
   unsigned job_for_slot[2][MAX_SLOTS];
   unsigned jobs, inner, leaves, pairs, primitives;
};

/* A ray along -Z at (x, y) hits the front-facing triangle at z = 1
 * when its projection is strictly inside all three oriented edges. */
static bool
hits_square_triangle(const float vertices[4][3], const unsigned order[3],
                     float x, float y)
{
   for (unsigned i = 0; i < 3; i++) {
      const float *a = vertices[order[i]], *b = vertices[order[(i + 1) % 3]];
      assert(a[2] == 1.0f);
      if ((b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0]) <= 0)
         return false;
   }
   return true;
}

static void
check_leaf_records(struct comparison *cmp, const struct hk_agx3_leaf_job *job,
                   const uint64_t *children)
{
   unsigned blocks = (job->child_count + 3) / 4;
   for (unsigned i = 0; i < job->child_count; i++) {
      uint32_t offset = job->triangle_offsets[i];
      bool paired = offset & HK_AGX3_LEAF_PAIR_OFFSET;
      unsigned a = offset, b = offset;
      if (paired) {
         struct vk_ir_box_node box;
         memcpy(&box, &cmp->input->ir[(offset & ~3u) / 4], sizeof(box));
         a = box.children[0];
         b = box.children[1];
         cmp->pairs++;
      }
      assert(a < cmp->sample->leaves * sizeof(struct vk_ir_triangle_node));
      assert(b < cmp->sample->leaves * sizeof(struct vk_ir_triangle_node));
      struct vk_ir_triangle_node tri;
      memcpy(&tri, &cmp->input->ir[a / 4], sizeof(tri));
      uint32_t records[16];
      memcpy(records, &children[(blocks + i) * 8], sizeof(records));
      assert(records[0] == (tri.geometry_id_and_flags & VK_GEOMETRY_OPAQUE ? 0x48 : 0x50));
      assert(records[13] == (tri.geometry_id_and_flags & ~VK_GEOMETRY_OPAQUE));
      unsigned rotation_a = paired ? (3 - cmp->sample->a_rotation) % 3 : 0;
      unsigned rotation_b = paired ? (3 - cmp->sample->b_rotation) % 3 : 0;
      assert(records[14] == (a / sizeof(tri) | (rotation_a << 30)));
      assert(records[15] == (b / sizeof(tri) | (rotation_b << 30)));
      if (paired && cmp->sample->topology == STRIP) {
         float vertices[4][3];
         for (unsigned axis = 0; axis < 3; axis++)
            for (unsigned v = 0; v < 4; v++)
               memcpy(&vertices[v][axis], &records[1 + axis * 4 + v], sizeof(float));
         const unsigned order_a[] = {0, 1, 2}, order_b[] = {2, 1, 3};
         const float x = (a / sizeof(tri) / 2) * 2;
         assert(hits_square_triangle(vertices, order_a, x + 0.25f, 0.25f));
         assert(!hits_square_triangle(vertices, order_b, x + 0.25f, 0.25f));
         assert(!hits_square_triangle(vertices, order_a, x + 0.75f, 0.75f));
         assert(hits_square_triangle(vertices, order_b, x + 0.75f, 0.75f) ==
                (cmp->sample->geometry != DEGENERATE));
      }
      cmp->primitives += paired ? 2 : 1;
   }
}

static void
compare_jobs(struct comparison *cmp, unsigned phased_slot, unsigned fused_slot)
{
   assert(++cmp->jobs <= cmp->out[0]->state.job_count);
   unsigned slots[2] = {phased_slot, fused_slot};
   struct hk_agx3_leaf_job jobs[2];
   uint64_t words[2][8];
   const uint64_t *children[2];
   unsigned child_slot[2];
   for (unsigned i = 0; i < 2; i++) {
      assert(slots[i] < cmp->out[i]->state.next_slot);
      unsigned index = cmp->job_for_slot[i][slots[i]];
      assert(index < cmp->out[i]->state.job_count);
      jobs[i] = cmp->out[i]->jobs[index];
      assert(jobs[i].intermediate_bvh == address(cmp->ctx, cmp->input->ir));
      assert(jobs[i].output_bvh == address(cmp->ctx, cmp->image[i]));
      child_slot[i] = jobs[i].child_slot;
      children[i] = &cmp->image[i][child_slot[i] * 8];
      assert(jobs[i].root_slot == slots[i] && child_slot[i] >= 3);
      assert(jobs[i].child_count > 0 && jobs[i].child_count <= 8);
      assert(child_slot[i] + jobs[i].child_count <= cmp->out[i]->state.next_slot);

      /* Job IDs and child slots are allocated by atomics. Resolve the two
       * layouts by walking in left-to-right order, and compare all other
       * input fields without masking any flags or changing their order. */
      jobs[i].output_bvh = 0;
      jobs[i].root_slot = 0;
      jobs[i].child_slot = 0;
      memcpy(words[i], &cmp->image[i][slots[i] * 8], sizeof(words[i]));

      assert(cmp->out[i]->node_status[index] == HK_AGX3_LEAF_SUCCESS);
      uint32_t encoded_slot = ((words[i][5] & 0xffff) << 16) | (words[i][6] & 0xffff);
      assert(encoded_slot == child_slot[i]);
      words[i][5] &= ~UINT64_C(0xffff);
      words[i][6] &= ~UINT64_C(0xffff);
      if (jobs[i].node_kind == HK_AGX3_NODE_INNER) {
         assert((words[i][0] & 0xff) == 0xa0);
         assert((words[i][7] & 0xffff) == (0x1f00 | (jobs[i].child_count % 8)));
      } else {
         assert(jobs[i].node_kind == HK_AGX3_NODE_LEAF);
      }
   }
   assert(memcmp(&jobs[0], &jobs[1], sizeof(jobs[0])) == 0);
   assert(memcmp(words[0], words[1], sizeof(words[0])) == 0);
   if (jobs[0].node_kind == HK_AGX3_NODE_INNER) {
      cmp->inner++;
      for (unsigned c = 0; c < jobs[0].child_count; c++)
         compare_jobs(cmp, child_slot[0] + c, child_slot[1] + c);
   } else {
      cmp->leaves++;
      unsigned bytes = 64 * (jobs[0].child_count + (jobs[0].child_count + 3) / 4);
      assert(memcmp(children[0], children[1], bytes) == 0);
      check_leaf_records(cmp, &jobs[0], children[0]);
   }
}

static void
compare_sample(const struct context *ctx, const struct sample *sample, unsigned item)
{
   struct comparison cmp = {
      .ctx = ctx, .sample = sample,
      .out = {&ctx->map->outputs[item][0], &ctx->map->outputs[item][1]},
      .input = &ctx->map->inputs[item],
   };
   assert(memcmp(&cmp.out[0]->state, &cmp.out[1]->state, sizeof(cmp.out[0]->state)) == 0);
   assert(memcmp(&cmp.out[0]->dispatch, &cmp.out[1]->dispatch, sizeof(cmp.out[0]->dispatch)) == 0);
   unsigned jobs = cmp.out[0]->state.job_count;
   if (sample->jobs || !sample->active)
      assert(jobs == sample->jobs);
   assert(cmp.out[0]->state.error == (sample->active ? 0 : HK_AGX3_PLAN_EMPTY));
   assert(cmp.out[0]->dispatch.x == (jobs + HK_AGX3_NODE_JOBS_PER_GROUP - 1) /
                                    HK_AGX3_NODE_JOBS_PER_GROUP);
   assert(cmp.out[0]->dispatch.y == 1 && cmp.out[0]->dispatch.z == 1);

   struct hk_agx3_envelope_job env[2];
   uint64_t envelope[2][16];
   for (unsigned i = 0; i < 2; i++) {
      const struct output *out = cmp.out[i];
      const struct hk_agx3_plan_args args = plan_args(ctx, sample, item, i);
      cmp.image[i] = (const uint64_t *)((const char *)ctx->map +
                                       args.output_bvh - ctx->address);
      assert(out->envelope_status == HK_AGX3_LEAF_SUCCESS);
      env[i] = out->envelope;
      assert(env[i].output_bvh == args.output_bvh);
      uint32_t bounds_offset = sample->active ? args.root_offset +
         (cmp.input->header.ir_internal_node_count - 1) * sizeof(struct vk_ir_box_node) : 0;
      assert(env[i].bounds == args.intermediate_bvh + bounds_offset);
      assert(env[i].primitive_count == sample->active && env[i].node_count == jobs);
      assert(env[i].end_slot == out->state.next_slot);
      env[i].output_bvh = 0;

      memset(cmp.job_for_slot[i], 0xff, sizeof(cmp.job_for_slot[i]));
      for (unsigned j = 0; j < jobs; j++) {
         unsigned slot = out->jobs[j].root_slot;
         assert(slot < MAX_SLOTS && cmp.job_for_slot[i][slot] == ~0u);
         cmp.job_for_slot[i][slot] = j;
      }
      memcpy(envelope[i], cmp.image[i] + 8, sizeof(envelope[i]));
      if (sample->active) {
         assert(envelope[i][1] == env[i].end_slot * 64 + 184);
         assert(envelope[i][10] == args.output_bvh);
         envelope[i][10] = 0;
         struct vk_ir_node root;
         memcpy(&root, &cmp.input->ir[bounds_offset / 4], sizeof(root));
         assert(memcmp(&envelope[i][2], &root.aabb, sizeof(root.aabb)) == 0);
      }
   }
   assert(memcmp(env, env + 1, sizeof(env[0])) == 0);
   assert(memcmp(envelope, envelope + 1, sizeof(envelope[0])) == 0);
   if (sample->active) {
      assert(memcmp(cmp.image[0] + env[0].end_slot * 8,
                    cmp.image[1] + env[1].end_slot * 8,
                    184 + LIBAGX_M5_AS_METADATA_BYTES) == 0);
      compare_jobs(&cmp, 0, 0);
   }
   if (sample->geometry == MIXED_OPACITY && sample->active == 2)
      assert(cmp.inner == 1 && cmp.leaves == 2);
   assert(cmp.jobs == jobs && cmp.pairs == sample->pairs &&
          cmp.primitives == sample->active);
}

static void
check_batch(const struct context *ctx, const struct sample *samples, unsigned count,
            unsigned expected_barriers, unsigned expected_dispatches)
{
   assert(count <= MAX_BATCH);
   memset(ctx->map, 0, sizeof(*ctx->map));
   for (unsigned i = 0; i < count; i++)
      make_input(&ctx->map->inputs[i], &samples[i]);
   run_batch(ctx, samples, count, 0, LEGACY, false, 4, 5 * count);
   run_batch(ctx, samples, count, 1, LEGACY, true,
             expected_barriers, expected_dispatches);
   for (unsigned i = 0; i < count; i++)
      compare_sample(ctx, &samples[i], i);
}

struct quality {
   unsigned nodes, inner, inner_children, children, depth, records;
   uint64_t bytes;
   double area_sum;
};

static double
half_area(struct vk_aabb box)
{
   double x = (double)box.max.x - box.min.x;
   double y = (double)box.max.y - box.min.y;
   double z = (double)box.max.z - box.min.z;
   return x * y + y * z + z * x;
}

static struct vk_aabb
source_bounds(const struct input *input, uint32_t offset)
{
   struct vk_ir_node node;
   memcpy(&node, &input->ir[(offset & ~3u) / 4], sizeof(node));
   return node.aabb;
}

static bool
decode_node(const uint64_t *image, unsigned slot,
            struct agx_rt_bvh_gen1_header *header, unsigned *count,
            unsigned *first)
{
   assert(agx_rt_bvh_gen1_header_unpack(image + slot * 8, header));
   assert(agx_rt_bvh_gen1_branching_layout_valid(header));
   unsigned inner = agx_rt_bvh_gen1_inner_child_count(header);
   *count = inner + agx_rt_bvh_gen1_leaf_box_count(header);
   *first = agx_rt_bvh_gen1_child_space_slot(header);
   assert(*count >= 1 && *count <= 8);
   return inner != 0;
}

static unsigned
decode_triangle(const uint64_t *record, unsigned part, float vertices[3][3])
{
   uint32_t words[16];
   memcpy(words, record, sizeof(words));
   const unsigned indices[2][3] = {{0, 1, 2}, {2, 1, 3}};
   unsigned rotation = words[14 + part] >> 30;
   assert(rotation <= 2);
   for (unsigned v = 0; v < 3; v++)
      for (unsigned a = 0; a < 3; a++)
         vertices[(v + rotation) % 3][a] =
            agx_rt_bvh_bitcast_u32_to_f32(words[1 + a * 4 + indices[part][v]]);
   return words[14 + part] & 0x3fffffffu;
}

static void
measure_node(const struct input *input, const struct output *out,
             const uint64_t *image, const struct hk_agx3_leaf_job **job_by_slot,
             unsigned slot, unsigned depth, bool seen[MAX_LEAVES],
             struct quality *quality)
{
   assert(slot < out->state.next_slot && job_by_slot[slot]);
   const struct hk_agx3_leaf_job *job = job_by_slot[slot];
   job_by_slot[slot] = NULL; /* One parent per job. */

   struct agx_rt_bvh_gen1_header header;
   unsigned count, first;
   bool inner = decode_node(image, slot, &header, &count, &first);
   assert(count == job->child_count && first == job->child_slot);
   assert(inner == (job->node_kind == HK_AGX3_NODE_INNER));
   assert(first + count + (inner ? 0 : (count + 3) / 4) <= out->state.next_slot);
   quality->nodes++;
   quality->children += count;
   quality->depth = depth > quality->depth ? depth : quality->depth;
   if (inner) {
      quality->inner++;
      quality->inner_children += count;
   }

   for (unsigned c = 0; c < count; c++) {
      uint32_t offset = job->triangle_offsets[c];
      struct vk_aabb exact = source_bounds(input, offset);
      float lo[3], hi[3];
      assert(agx_rt_bvh_gen1_child_bounds(&header, c, lo, hi));
      assert(lo[0] <= exact.min.x && lo[1] <= exact.min.y && lo[2] <= exact.min.z);
      assert(hi[0] >= exact.max.x && hi[1] >= exact.max.y && hi[2] >= exact.max.z);
      if (inner) {
         quality->area_sum += half_area(exact);
         measure_node(input, out, image, job_by_slot, first + c, depth + 1,
                      seen, quality);
      } else {
         const uint64_t *record = image + (first + (count + 3) / 4 + c) * 8;
         struct vk_ir_box_node pair;
         bool paired = offset & HK_AGX3_LEAF_PAIR_OFFSET;
         if (paired)
            memcpy(&pair, &input->ir[(offset & ~3u) / 4], sizeof(pair));
         for (unsigned p = 0; p < 1u + paired; p++) {
            struct vk_ir_triangle_node tri;
            uint32_t source = paired ? pair.children[p] : offset;
            memcpy(&tri, &input->ir[source / 4], sizeof(tri));
            float vertices[3][3];
            unsigned id = decode_triangle(record, p, vertices);
            assert(id == tri.triangle_id && id < input->header.active_leaf_count);
            assert(!seen[id]);
            seen[id] = true;
            assert(memcmp(vertices, tri.coords, sizeof(vertices)) == 0);
            uint32_t words[16];
            memcpy(words, record, sizeof(words));
            assert(words[13] == (tri.geometry_id_and_flags & ~VK_GEOMETRY_OPAQUE));
            assert(words[0] == (tri.geometry_id_and_flags & VK_GEOMETRY_OPAQUE
                                  ? 0x48 : 0x50));
         }
         quality->records++;
      }
   }
}

struct ray {
   float x, y, z; /* Orthographic, directed down the Z axis. */
};

struct hit {
   float distance;
   unsigned id;
};

static void
trace_triangle(const struct ray *ray, const float v[3][3], unsigned id,
               struct hit *hit)
{
   float distance = ray->z - v[0][2];
   if (distance < 0 || distance > hit->distance ||
       (distance == hit->distance && id >= hit->id))
      return;
   assert(v[0][2] == v[1][2] && v[0][2] == v[2][2]);
   for (unsigned i = 0; i < 3; i++) {
      const float *a = v[i], *b = v[(i + 1) % 3];
      if ((b[0] - a[0]) * (ray->y - a[1]) -
          (b[1] - a[1]) * (ray->x - a[0]) <= 0)
         return;
   }
   *hit = (struct hit){distance, id};
}

static void
trace_image(const uint64_t *image, unsigned slot, const struct ray *ray,
            struct hit *hit)
{
   struct agx_rt_bvh_gen1_header header;
   unsigned count, first;
   bool inner = decode_node(image, slot, &header, &count, &first);
   for (unsigned c = 0; c < count; c++) {
      float lo[3], hi[3];
      assert(agx_rt_bvh_gen1_child_bounds(&header, c, lo, hi));
      if (ray->x < lo[0] || ray->x > hi[0] || ray->y < lo[1] || ray->y > hi[1] ||
          ray->z < lo[2] || ray->z - hi[2] > hit->distance)
         continue;
      if (inner) {
         trace_image(image, first + c, ray, hit);
      } else {
         const uint64_t *record = image + (first + (count + 3) / 4 + c) * 8;
         float v[3][3];
         unsigned id = decode_triangle(record, 0, v);
         trace_triangle(ray, v, id, hit);
         unsigned second = decode_triangle(record, 1, v);
         if (second != id)
            trace_triangle(ray, v, second, hit);
      }
   }
}

static void
trace_check(const struct input *input, struct vk_aabb bounds,
            const uint64_t *image, unsigned leaves)
{
   uint32_t random = 1;
   for (unsigned i = 0; i < 256; i++) {
      unsigned x = i & 15, y = i >> 4;
      struct ray ray = {
         .x = bounds.min.x + (bounds.max.x - bounds.min.x) * ((x + 0.25f) / 16),
         .y = bounds.min.y + (bounds.max.y - bounds.min.y) * ((y + 0.25f) / 16),
         .z = bounds.max.z + 2,
      };
      if (i & 1) {
         random = 1664525u * random + 1013904223u;
         unsigned id = random % leaves;
         struct vk_aabb b = source_bounds(input, id * sizeof(struct vk_ir_triangle_node));
         ray.x = b.min.x + (b.max.x - b.min.x) * ((i & 2) ? 0.75f : 0.25f);
         ray.y = b.min.y + (b.max.y - b.min.y) * ((i & 2) ? 0.75f : 0.25f);
      }
      struct hit expected = {INFINITY, ~0u}, actual = expected;
      for (unsigned t = 0; t < leaves; t++) {
         struct vk_ir_triangle_node tri;
         memcpy(&tri, &input->ir[t * sizeof(tri) / 4], sizeof(tri));
         trace_triangle(&ray, tri.coords, tri.triangle_id, &expected);
      }
      trace_image(image, 0, &ray, &actual);
      assert(actual.id == expected.id && actual.distance == expected.distance);
   }
}

static void
copy_check(const struct input *input, struct vk_aabb bounds,
           const uint64_t *image, unsigned leaves, uint64_t bytes)
{
   uint64_t compact_bytes, serial_bytes;
   uint32_t available = 0;
   struct libagx_agx3_as_property entry = {
      .image = (uintptr_t)image, .report = (uintptr_t)&compact_bytes,
      .available = (uintptr_t)&available,
   };
   libagx_agx3_write_as_property(&entry, 0, 1, 0);
   assert(available && compact_bytes == bytes + AGX3_AS_SLACK);
   entry.report = (uintptr_t)&serial_bytes;
   libagx_agx3_write_as_property(&entry, 0, 1, 1);
   assert(serial_bytes == bytes + AGX3_AS_SERIAL_WORDS * 8);
   uint64_t *compact = aligned_alloc(1024, (compact_bytes + 1023) & ~1023ull);
   uint64_t *serial = calloc(1, serial_bytes);
   assert(compact && serial);

   for (unsigned t = 0; t < agx3_as_copy_threads(bytes); t++)
      agx3_as_copy_span(compact, image, t, bytes, 23, true);
   assert(compact[18] == (uintptr_t)compact && (uint32_t)compact[22] == 23);
   assert(memcmp(compact + 24, image + 24, bytes - 24 * 8) == 0);

   /* Serialize the compact image with the empty instance table of a
    * static BLAS, then relocate the serialized image on restore. */
   serial[4] = serial_bytes;
   serial[5] = compact_bytes;
   for (unsigned t = 0; t < agx3_as_copy_threads(bytes); t++)
      agx3_as_copy_span(serial + AGX3_AS_SERIAL_WORDS, compact, t, bytes, 0, false);
   const uint64_t *body = serial + AGX3_AS_SERIAL_WORDS + serial[6];
   assert(agx3_as_image_and_meta_bytes(body, bytes) == bytes);
   memset(compact, 0, bytes);
   for (unsigned t = 0; t < agx3_as_copy_threads(bytes); t++)
      agx3_as_copy_span(compact, body, t, bytes, 23, true);
   assert(compact[18] == (uintptr_t)compact && (uint32_t)compact[22] == 23);
   compact[18] = image[18];
   compact[22] = image[22];
   assert(memcmp(compact, image, bytes) == 0);
   trace_check(input, bounds, compact, leaves);
   free(serial);
   free(compact);
}

static struct quality
measure(const struct context *ctx, const struct sample *sample, unsigned mode,
        bool check_copy)
{
   const struct output *out = &ctx->map->outputs[0][mode];
   const struct input *input = &ctx->map->inputs[0];
   const struct hk_agx3_plan_args args = plan_args(ctx, sample, 0, mode);
   const uint64_t *image = (const void *)((const char *)ctx->map +
                                         args.output_bvh - ctx->address);
   assert(out->state.error == 0 && out->envelope_status == HK_AGX3_LEAF_SUCCESS);
   const struct hk_agx3_leaf_job *job_by_slot[MAX_SLOTS] = {0};
   for (unsigned j = 0; j < out->state.job_count; j++) {
      unsigned slot = out->jobs[j].root_slot;
      assert(slot < MAX_SLOTS && !job_by_slot[slot]);
      assert(out->node_status[j] == HK_AGX3_LEAF_SUCCESS);
      job_by_slot[slot] = &out->jobs[j];
   }

   bool seen[MAX_LEAVES] = {0};
   struct quality quality = {.bytes = image[9] + LIBAGX_M5_AS_METADATA_BYTES};
   assert(quality.bytes == out->state.next_slot * 64 + 184 + LIBAGX_M5_AS_METADATA_BYTES);
   measure_node(input, out, image, job_by_slot, 0, 1, seen, &quality);
   assert(quality.nodes == out->state.job_count);
   assert(quality.records == sample->active - sample->pairs);
   for (unsigned i = 0; i < sample->active; i++)
      assert(seen[i]);
   unsigned root = args.root_offset +
      (input->header.ir_internal_node_count - 1) * sizeof(struct vk_ir_box_node);
   struct vk_aabb bounds = source_bounds(input, root);
   double area = half_area(bounds);
   quality.area_sum = area > 0 ? quality.area_sum / area : 0;
   trace_check(input, bounds, image, sample->active);
   if (check_copy)
      copy_check(input, bounds, image, sample->active, quality.bytes);
   return quality;
}

static void
check_quality(const struct context *ctx, const struct sample *sample)
{
   memset(ctx->map, 0, sizeof(*ctx->map));
   make_input(&ctx->map->inputs[0], sample);
   run_batch(ctx, sample, 1, 0, LEGACY, false, 4, 5);
   run_batch(ctx, sample, 1, 1, SAH, false, 5, 6);
   struct quality before = measure(ctx, sample, 0, false);
   struct quality after = measure(ctx, sample, 1, true);
   if (sample->topology == COMB && sample->active >= 100) {
      assert(after.inner < before.inner);
      assert(after.inner_children * before.inner > before.inner_children * after.inner);
      assert(after.area_sum < before.area_sum * 0.85);
   }
   if (sample->updateable && sample->topology == SCENE) {
      assert(after.nodes < before.nodes);
      assert(after.area_sum < before.area_sum);
   }
   assert(after.depth == ctx->map->outputs[0][1].state.depth);

   printf("%-5s %4u %s%s%s  nodes %5u -> %-5u  bytes %7llu -> %-7llu  "
          "inner occupancy %4.2f -> %.2f  all occupancy %4.2f -> %.2f  "
          "SAH %.5f -> %.5f\n",
          (const char *[]){"strip", "grid", "comb", "scene"}[sample->topology],
          sample->active, sample->unpaired ? "single" : "paired",
          sample->extra_root ? " unary-root" : "",
          sample->updateable ? " updateable" : "", before.nodes, after.nodes, (unsigned long long)before.bytes,
          (unsigned long long)after.bytes,
          before.inner ? (double)before.inner_children / before.inner : 0.0,
          after.inner ? (double)after.inner_children / after.inner : 0.0,
          (double)before.children / before.nodes, (double)after.children / after.nodes,
          before.area_sum, after.area_sum);

   if (m5_plan_can_fuse(&(struct hk_agx3_plan_args) {
          .node_bound = sample->node_bound, .leaf_bound = sample->leaves,
          .pairs = !sample->unpaired,
       })) {
      memset(&ctx->map->outputs[0][0], 0, sizeof(struct output));
      run_batch(ctx, sample, 1, 0, SAH, true, 0, 1);
      compare_sample(ctx, sample, 0);
   }
}

struct tlas_scene {
   const uint64_t *blas[2];
   VkDeviceAddress blas_va[2];
};

static uint32_t
instance_subtree(struct input *input, unsigned root_offset,
                 const uint32_t *leaves, unsigned count)
{
   if (count == 1)
      return leaves[0];

   /* Uneven spatial groups make collapse quality depend on which child
    * splits, even with the same binary topology and leaf clusters. */
   unsigned left = count < 16 ? count / 2 : count / 4;
   uint32_t a = instance_subtree(input, root_offset, leaves, left);
   uint32_t b = instance_subtree(input, root_offset, leaves + left, count - left);
   return add_box(input, root_offset, a, b);
}

static void
make_instance_input(struct input *input, const struct sample *sample,
                    const struct tlas_scene *scene, bool overlap)
{
   uint32_t leaves[MAX_LEAVES];
   unsigned active = 0;
   for (unsigned i = 0; i < sample->leaves; i++) {
      const unsigned offset = i * sizeof(struct vk_ir_instance_node);
      if (i % 23 == 0)
         continue; /* Null BLAS references never enter the common tree. */

      unsigned group = i / 64, tile = i % 64;
      unsigned x = (tile & 1) | ((tile >> 1) & 2) | ((tile >> 2) & 4);
      unsigned y = ((tile >> 1) & 1) | ((tile >> 2) & 2) | ((tile >> 3) & 4);
      float scale = 1u << (group % 3);
      float pitch = overlap ? 0.25f : 2.0f;
      float tx = (group % 8) * (overlap ? 8 : 72) + x * pitch * scale;
      float ty = (group / 8) * (overlap ? 8 : 72) + y * pitch * scale;
      float tz = (float)i * 0.125f;
      bool rotate = i & 1;
      float min_x = rotate ? tx - scale : tx;
      float max_x = rotate ? tx : tx + scale;
      unsigned flags = (const unsigned[]){
         0, VK_GEOMETRY_INSTANCE_FORCE_OPAQUE_BIT_KHR,
         VK_GEOMETRY_INSTANCE_FORCE_NO_OPAQUE_BIT_KHR,
      }[(i / 2) % 3];
      unsigned mask = i % 7 == 0 ? 0 : 1u << (i % 4);
      struct vk_ir_instance_node instance = {
         .base.aabb = {{min_x, ty, tz + 1}, {max_x, ty + scale, tz + 1}},
         .base_ptr = scene->blas_va[i & 1],
         .custom_instance_and_mask = (mask << 24) | (i * 5 + 3),
         .sbt_offset_and_flags = (flags << 24) | (i * 3 + 7),
         .otw_matrix.values = {
            {rotate ? 0 : scale, rotate ? -scale : 0, 0, tx},
            {rotate ? scale : 0, rotate ? 0 : scale, 0, ty},
            {0, 0, 1, tz},
         },
         .instance_id = i,
      };
      memcpy(&input->ir[offset / 4], &instance, sizeof(instance));
      leaves[active++] = offset | vk_ir_node_instance;
   }
   input->header.active_leaf_count = active;
   instance_subtree(input, sample->leaves * sizeof(struct vk_ir_instance_node),
                    leaves, active);
}

static unsigned
instance_blas(const struct tlas_scene *scene, uint64_t address)
{
   assert(address == scene->blas_va[0] || address == scene->blas_va[1]);
   return address == scene->blas_va[1];
}

static double
measure_tlas(const struct input *input, const struct output *out,
             const uint64_t *image, const struct hk_agx3_plan_args *args,
             const struct tlas_scene *scene, bool retained)
{
   assert(out->state.error == 0 && out->envelope_status == HK_AGX3_LEAF_SUCCESS);
   uint64_t transforms = (uint64_t)out->state.next_slot * 64u;
   uint64_t pointers = transforms + args->leaf_bound * 64u;
   uint64_t desc_offset = pointers + args->leaf_bound * 16u;
   assert(image[9] == desc_offset + 184 && image[13] == transforms);
   assert(image[14] == desc_offset && image[15] == desc_offset);
   assert(image[16] == pointers && image[18] == args->output_bvh);
   uint32_t desc[8];
   memcpy(desc, image + desc_offset / 8, sizeof(desc));
   assert(desc[0] == input->header.active_leaf_count);
   assert(desc[4] == out->state.job_count && desc[5] == out->state.depth);
   assert(desc_offset + 184 + LIBAGX_M5_AS_METADATA_BYTES <=
          args->slot_bound * UINT64_C(64) + 184 + args->leaf_bound * UINT64_C(80) +
          LIBAGX_M5_AS_METADATA_BYTES);

   double area = 0;
   bool seen[MAX_LEAVES] = {0};
   bool roots[MAX_SLOTS] = {0}, children[MAX_SLOTS] = {0};
   for (unsigned j = 0; j < out->state.job_count; j++) {
      const struct hk_agx3_leaf_job *job = &out->jobs[j];
      assert(out->node_status[j] == HK_AGX3_LEAF_SUCCESS);
      assert(job->root_slot < out->state.next_slot && !roots[job->root_slot]);
      roots[job->root_slot] = true;
      struct agx_rt_bvh_gen1_header header;
      unsigned count, first;
      bool inner = decode_node(image, job->root_slot, &header, &count, &first);
      assert(count == job->child_count && first == job->child_slot);
      assert(job->node_kind == (inner ? HK_AGX3_NODE_INNER : HK_AGX3_NODE_INSTANCES));
      assert(first + count * (inner ? 1 : 2) <= out->state.next_slot);
      for (unsigned c = 0; c < count; c++) {
         uint32_t offset = job->triangle_offsets[c];
         struct vk_aabb exact = source_bounds(input, offset);
         float lo[3], hi[3];
         assert(agx_rt_bvh_gen1_child_bounds(&header, c, lo, hi));
         assert(lo[0] <= exact.min.x && lo[1] <= exact.min.y && lo[2] <= exact.min.z);
         assert(hi[0] >= exact.max.x && hi[1] >= exact.max.y && hi[2] >= exact.max.z);
         if (inner) {
            area += half_area(exact);
            assert(!children[first + c]);
            children[first + c] = true;
            continue;
         }

         struct vk_ir_instance_node source;
         memcpy(&source, &input->ir[offset / 4], sizeof(source));
         unsigned id = source.instance_id;
         assert(source.base_ptr && id < args->leaf_bound && !seen[id]);
         seen[id] = true;
         if (retained) {
            unsigned n = id;
            for (unsigned step = 0; out->nodes[n].job == UINT32_MAX; step++) {
               assert(step < args->node_bound);
               n = out->nodes[n].parent;
               assert(n < args->node_bound);
            }
            assert(out->nodes[n].job == j);
         }

         uint64_t record_offset = (first + 2u * c) * UINT64_C(64);
         const uint64_t *record = image + record_offset / 8;
         uint32_t words[32], transform[13];
         memcpy(words, record, sizeof(words));
         memcpy(transform, image + transforms / 8 + id * 8, sizeof(transform));
         unsigned blas = instance_blas(scene, record[11]);
         assert(record[11] == source.base_ptr);
         assert(words[0] == 26 && words[1] == (uint32_t)scene->blas[blas][22]);
         assert(words[2] == source.sbt_offset_and_flags >> 24);
         assert(words[3] == source.custom_instance_and_mask >> 24);
         assert(words[24] == (source.custom_instance_and_mask & 0xffffff));
         assert(words[25] == id);
         assert(record_offset + record[13] == transforms + 64u * id);
         assert(image[pointers / 8 + id * 2] == record_offset + 4);
         assert(image[pointers / 8 + id * 2 + 1] == 1);
         assert(transform[12] == source.sbt_offset_and_flags);
         assert(memcmp(&words[16], scene->blas[blas] + 10, 6 * sizeof(uint32_t)) == 0);
         const float (*matrix)[4] = source.otw_matrix.values;
         for (unsigned r = 0; r < 3; r++) {
            for (unsigned k = 0; k < 4; k++) {
               assert(agx_rt_bvh_bitcast_u32_to_f32(transform[3 * k + r]) == matrix[r][k]);
               float v = k == 3 ? agx_rt_bvh_bitcast_u32_to_f32(words[13 + r]) : 0;
               for (unsigned t = 0; t < 3; t++)
                  v += agx_rt_bvh_bitcast_u32_to_f32(words[4 + 3 * t + r]) * matrix[t][k];
               assert(v == (k == r ? 1.0f : 0.0f));
            }
         }
      }
   }

   assert(roots[0] && !children[0]);
   for (unsigned i = 1; i < out->state.next_slot; i++)
      assert(roots[i] == children[i]);
   for (unsigned i = 0; i < args->leaf_bound; i++)
      assert(seen[i] == (i % 23 != 0));

   unsigned root = args->root_offset +
      (input->header.ir_internal_node_count - 1) * sizeof(struct vk_ir_box_node);
   struct vk_aabb bounds = source_bounds(input, root), envelope_bounds;
   memcpy(&envelope_bounds, image + 10, sizeof(envelope_bounds));
   assert(memcmp(&bounds, &envelope_bounds, sizeof(bounds)) == 0);
   return area / half_area(bounds);
}

/* Opaque triangles commit immediately. Non-opaque triangles go through
 * the fixture's deterministic candidate acceptance rule. */
static bool
accept_instance(unsigned flags, bool opaque_blas, unsigned custom)
{
   bool opaque = flags & VK_GEOMETRY_INSTANCE_FORCE_OPAQUE_BIT_KHR ||
      (opaque_blas && !(flags & VK_GEOMETRY_INSTANCE_FORCE_NO_OPAQUE_BIT_KHR));
   return opaque || (custom & 2);
}

static bool
trace_tlas(const uint64_t *image, unsigned slot, const struct tlas_scene *scene,
           const struct ray *ray, unsigned mask, bool any, struct hit *hit,
           unsigned *visits)
{
   struct agx_rt_bvh_gen1_header header;
   unsigned count, first;
   bool inner = decode_node(image, slot, &header, &count, &first);
   ++*visits;
   for (unsigned c = 0; c < count; c++) {
      float lo[3], hi[3];
      assert(agx_rt_bvh_gen1_child_bounds(&header, c, lo, hi));
      if (ray->x < lo[0] || ray->x > hi[0] || ray->y < lo[1] || ray->y > hi[1] ||
          ray->z < lo[2] || ray->z - hi[2] > hit->distance)
         continue;
      if (inner) {
         if (trace_tlas(image, first + c, scene, ray, mask, any, hit, visits) && any)
            return true;
         continue;
      }
      const uint64_t *record = image + (first + 2 * c) * 8;
      uint32_t words[32];
      memcpy(words, record, sizeof(words));
      if (!(words[3] & mask))
         continue;
      unsigned blas = instance_blas(scene, record[11]);
      if (!accept_instance(words[2], blas == 0, words[24]))
         continue;
      float inv[12];
      memcpy(inv, &words[4], sizeof(inv));
      struct ray local = {
         inv[0] * ray->x + inv[3] * ray->y + inv[9],
         inv[1] * ray->x + inv[4] * ray->y + inv[10],
         ray->z + inv[11],
      };
      struct hit triangle = {.distance = hit->distance, .id = UINT32_MAX};
      trace_image(scene->blas[blas], 0, &local, &triangle);
      if (triangle.id != UINT32_MAX) {
         if (triangle.distance < hit->distance || words[25] < hit->id)
            *hit = (struct hit){triangle.distance, words[25]};
         if (any)
            return true;
      }
   }
   return hit->id != UINT32_MAX;
}

static void
check_tlas_rays(const struct input *input, unsigned leaves, const uint64_t *images[2],
                const struct tlas_scene *scene, unsigned visits[2][2])
{
   unsigned hits = 0, misses = 0;
   for (unsigned r = 0; r < 1024; r++) {
      unsigned target = (r * 257) % leaves;
      struct vk_ir_instance_node source;
      memcpy(&source, &input->ir[target * sizeof(source) / 4], sizeof(source));
      const float (*m)[4] = source.otw_matrix.values;
      float u = r % 5 ? 0.25f : 0.875f;
      struct ray ray = {
         m[0][0] * u + m[0][1] * u + m[0][3],
         m[1][0] * u + m[1][1] * u + m[1][3],
         leaves * 0.125f + 2,
      };
      unsigned mask = r & 8 ? 0xff : 1u << (r % 4);
      struct hit expected = {INFINITY, UINT32_MAX};
      for (unsigned i = 0; i < leaves; i++) {
         memcpy(&source, &input->ir[i * sizeof(source) / 4], sizeof(source));
         if (!source.base_ptr || !(mask & (source.custom_instance_and_mask >> 24)))
            continue;
         unsigned flags = source.sbt_offset_and_flags >> 24;
         if (!accept_instance(flags, (i & 1) == 0, source.custom_instance_and_mask & 0xffffff))
            continue;
         const float (*f)[4] = source.otw_matrix.values;
         float vertices[3][3] = {
            {f[0][3], f[1][3], f[2][3] + 1},
            {f[0][0] + f[0][3], f[1][0] + f[1][3], f[2][3] + 1},
            {f[0][1] + f[0][3], f[1][1] + f[1][3], f[2][3] + 1},
         };
         trace_triangle(&ray, vertices, i, &expected);
      }
      bool exists = expected.id != UINT32_MAX;
      hits += exists;
      misses += !exists;
      for (unsigned mode = 0; mode < 2; mode++) {
         struct hit closest = {INFINITY, UINT32_MAX}, any = closest;
         assert(trace_tlas(images[mode], 0, scene, &ray, mask, false, &closest,
                           &visits[mode][0]) == exists);
         assert(closest.distance == expected.distance && closest.id == expected.id);
         assert(trace_tlas(images[mode], 0, scene, &ray, mask, true, &any,
                           &visits[mode][1]) == exists);
      }
   }
   assert(hits && misses);
}

static void
check_tlas_quality(const struct context *ctx)
{
   const struct sample blas[3] = {
      {.leaves = 1, .active = 1, .node_bound = 2},
      {.leaves = 1, .active = 1, .node_bound = 2, .unpaired = true, .opaque = true},
      {.leaves = 1, .active = 1, .node_bound = 2, .unpaired = true},
   };
   memset(ctx->map, 0, sizeof(*ctx->map));
   for (unsigned i = 0; i < 3; i++)
      make_input(&ctx->map->inputs[i], &blas[i]);
   run_batch(ctx, blas, 3, 0, LEGACY, true, 0, 3);

   struct tlas_scene scene;
   for (unsigned i = 0; i < 2; i++) {
      scene.blas_va[i] = plan_args(ctx, &blas[i + 1], i + 1, 0).output_bvh;
      scene.blas[i] = (const void *)((const char *)ctx->map + scene.blas_va[i] - ctx->address);
   }

   const unsigned bound = HK_AGX3_PLAN_FUSED_MAX_NODES / 2;
   const struct {
      bool phased, overlap, retained;
   } cases[] = {
      {0, 0, 0}, {0, 1, 0}, {1, 0, 0}, {1, 1, 0},
      {0, 0, 1}, {1, 1, 1},
   };
   for (unsigned test = 0; test < sizeof(cases) / sizeof(cases[0]); test++) {
      bool overlap = cases[test].overlap;
      bool retained = cases[test].retained;
      unsigned leaves = bound + cases[test].phased;
      struct sample tlas = {
         .leaves = leaves, .node_bound = 2 * leaves - 1,
         .instances = true, .retained = retained,
      };
      struct input *input = &ctx->map->inputs[0];
      memset(input, 0, sizeof(*input));
      memset(ctx->map->outputs[0], 0, sizeof(ctx->map->outputs[0]));
      make_instance_input(input, &tlas, &scene, overlap);

      bool fused = leaves <= bound;
      run_batch(ctx, &tlas, 1, 0, LEGACY, true, fused ? 0 : 4, fused ? 1 : 5);
      run_batch(ctx, &tlas, 1, 1, SAH, true, fused ? 0 : 5, fused ? 1 : 6);
      double score[2];
      const uint64_t *image[2];
      for (unsigned mode = 0; mode < 2; mode++) {
         struct hk_agx3_plan_args args = plan_args(ctx, &tlas, 0, mode);
         const struct output *out = &ctx->map->outputs[0][mode];
         image[mode] = (const void *)((const char *)ctx->map + args.output_bvh - ctx->address);
         score[mode] = measure_tlas(input, out, image[mode], &args, &scene, retained);
      }
      assert(score[1] < score[0]);
      assert(ctx->map->outputs[0][1].state.job_count <
             ctx->map->outputs[0][0].state.job_count);
      unsigned visits[2][2] = {{0}};
      check_tlas_rays(input, leaves, image, &scene, visits);
      printf("TLAS %s %s%s (%u/%u active): SAH %.5f -> %.5f, nodes %u -> %u, "
             "closest visits %u -> %u, any-hit visits %u -> %u (1024 rays each)\n",
             fused ? "fused" : "phased", overlap ? "overlapping" : "clustered",
             retained ? " retained" : "", input->header.active_leaf_count, leaves,
             score[0], score[1], ctx->map->outputs[0][0].state.job_count,
             ctx->map->outputs[0][1].state.job_count,
             visits[0][0], visits[1][0], visits[0][1], visits[1][1]);
   }
}

int
main(void)
{
   VkInstance instance;
   VkResult result = vkCreateInstance(&(VkInstanceCreateInfo) {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &(VkApplicationInfo) {
         .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_2,
      },
   }, NULL, &instance);
   if (result == VK_ERROR_INCOMPATIBLE_DRIVER)
      return 77;
   assert(result == VK_SUCCESS);
   struct context ctx;
   if (!init_context(&ctx, instance)) {
      puts("Requires Vulkan 1.2 with buffer device address and clustered subgroups");
      vkDestroyInstance(instance, NULL);
      return 77;
   }

   for (unsigned a = 0; a < 3; a++) {
      struct sample rotations[3];
      for (unsigned b = 0; b < 3; b++) {
         rotations[b] = (struct sample) {
            .leaves = 2, .active = 2, .node_bound = 3, .opaque = (a + b) % 2,
            .a_rotation = a, .b_rotation = b, .pairs = 1, .jobs = 1,
         };
      }
      check_batch(&ctx, rotations, 3, 0, 3);
   }

   const struct sample inactive[] = {
      {.node_bound = 1},
      {.leaves = 2, .node_bound = 3},
      {.leaves = 2, .active = 1, .node_bound = 3, .jobs = 1},
   };
   check_batch(&ctx, inactive, 3, 0, 3);

   const struct sample flags[] = {
      {.leaves = 2, .active = 2, .node_bound = 3, .geometry = DEGENERATE, .pairs = 1, .jobs = 1},
      {.leaves = 2, .active = 2, .node_bound = 3, .geometry = DIFFERENT_GEOMETRY, .jobs = 1},
      {.leaves = 2, .active = 2, .node_bound = 3, .geometry = MIXED_OPACITY, .jobs = 3},
   };
   check_batch(&ctx, flags, 3, 0, 3);

   const struct sample folds[] = {
      {.leaves = 16, .active = 16, .node_bound = 31, .pairs = 8, .jobs = 1},
      {.leaves = 17, .active = 17, .node_bound = 33, .pairs = 8, .jobs = 3},
   };
   check_batch(&ctx, folds, 2, 0, 2);

   const unsigned n = HK_M5_PLAN_FUSED_PAIRS_MAX_NODES;
   const unsigned k = HK_M5_PLAN_FUSED_PAIRS_MAX_INTERNALS;
   const struct sample node_limits[] = {
      {.leaves = k, .active = k, .node_bound = n - 1, .pairs = k / 2},
      {.leaves = k, .active = k, .node_bound = n, .extra_root = true, .pairs = k / 2},
      {.leaves = k + 1, .active = k + 1, .node_bound = n + 1, .pairs = k / 2},
   };
   check_batch(&ctx, node_limits, 3, 4, 7);

   const struct sample internal_limits[] = {
      {.leaves = k - 1, .active = k - 1, .node_bound = n - 2, .pairs = (k - 1) / 2},
      {.leaves = k - 1, .active = k - 1, .node_bound = n - 1, .pairs = (k - 1) / 2},
      {.leaves = k - 1, .active = k - 1, .node_bound = n, .pairs = (k - 1) / 2},
   };
   check_batch(&ctx, internal_limits, 3, 4, 7);

   struct hk_agx3_plan_args gating = {
      .geometry_type = VK_GEOMETRY_TYPE_TRIANGLES_KHR, .leaf_bound = 4,
   };
   assert(m5_plan_use_sah(&gating, false, false));
   gating.build_flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR;
   assert(!m5_plan_use_sah(&gating, false, false));
   gating.leaf_bound = 5;
   assert(m5_plan_use_sah(&gating, false, false));
   gating.leaf_bound = 4;
   gating.build_flags = VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR;
   assert(!m5_plan_use_sah(&gating, false, false));
   gating.leaf_bound = 5;
   assert(m5_plan_use_sah(&gating, false, false));
   assert(!m5_plan_use_sah(&gating, true, false));
   gating.pairs = true;
   assert(!m5_plan_use_sah(&gating, false, false));
   gating.pairs = false;
   gating.build_flags |= VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
   assert(m5_plan_use_sah(&gating, false, false));
   gating.build_flags |= VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR;
   assert(m5_plan_use_sah(&gating, false, false));
   gating.leaf_bound = 4;
   assert(!m5_plan_use_sah(&gating, false, false));
   gating.leaf_bound = 9;
   gating.build_flags = VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR;
   gating.geometry_type = VK_GEOMETRY_TYPE_AABBS_KHR;
   assert(!m5_plan_use_sah(&gating, false, false));
   gating.geometry_type = VK_GEOMETRY_TYPE_INSTANCES_KHR;
   gating.build_flags = 0;
   gating.leaf_bound = 8;
   assert(!m5_plan_use_sah(&gating, false, false));
   gating.leaf_bound++;
   assert(m5_plan_use_sah(&gating, false, false));
   assert(!m5_plan_use_sah(&gating, false, true));
   gating.build_flags = VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR;
   assert(m5_plan_use_sah(&gating, false, false));
   gating.build_flags |= VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR;
   assert(!m5_plan_use_sah(&gating, false, false));

   const struct sample quality[] = {
      {.leaves = 1, .active = 1, .node_bound = 2, .topology = GRID},
      {.leaves = 2, .active = 2, .node_bound = 3, .topology = GRID, .pairs = 1,
       .geometry = DEGENERATE},
      {.leaves = 7, .active = 7, .node_bound = 13, .topology = GRID, .unpaired = true},
      {.leaves = 8, .active = 8, .node_bound = 15, .topology = GRID, .unpaired = true},
      {.leaves = 9, .active = 9, .node_bound = 17, .topology = GRID, .unpaired = true},
      {.leaves = 16, .active = 16, .node_bound = 31, .topology = GRID, .pairs = 8},
      {.leaves = 100, .active = 100, .node_bound = 199, .topology = GRID, .pairs = 50},
      {.leaves = 100, .active = 100, .node_bound = 199, .topology = COMB, .pairs = 50},
      {.leaves = 100, .active = 100, .node_bound = 200, .topology = COMB, .pairs = 50,
       .extra_root = true},
      {.leaves = 100, .active = 100, .node_bound = 199, .topology = SCENE,
       .geometry = MIXED_OPACITY},
      {.leaves = k, .active = k, .node_bound = n, .topology = SCENE,
       .pairs = k / 2, .extra_root = true},
      {.leaves = 1024, .active = 1024, .node_bound = 2047, .topology = GRID,
       .unpaired = true},
      {.leaves = 1024, .active = 1024, .node_bound = 2047, .topology = SCENE, .pairs = 512},
      {.leaves = 8191, .active = 8191, .node_bound = 16381, .topology = COMB, .pairs = 4095},
      {.leaves = 8191, .active = 8191, .node_bound = 16381, .topology = SCENE, .pairs = 4095},
      {.leaves = 1024, .active = 1024, .node_bound = 2047, .topology = GRID,
       .unpaired = true, .updateable = true},
      {.leaves = 2048, .active = 2048, .node_bound = 4095, .topology = SCENE,
       .unpaired = true, .updateable = true},
      {.leaves = 2049, .active = 2049, .node_bound = 4097, .topology = SCENE,
       .geometry = DEGENERATE, .unpaired = true, .updateable = true},
   };
   for (unsigned i = 0; i < sizeof(quality) / sizeof(quality[0]); i++)
      check_quality(&ctx, &quality[i]);

   if (ctx.tlas[SAH])
      check_tlas_quality(&ctx);
   else
      puts("TLAS fixtures require the Vulkan memory model and 136 bytes of push constants");

   fini_context(&ctx);
   vkDestroyInstance(instance, NULL);
   printf("Compared 23 paired controls and %zu SAH fixtures through the M5 planners and encoders\n",
          sizeof(quality) / sizeof(quality[0]));
   return 0;
}
