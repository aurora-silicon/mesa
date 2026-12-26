/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * End-to-end device test (run under libasahi_noop_drm_shim) for the wavefront
 * coherent closest-hit ray-tracing pipeline split:
 *   1. Positive multi-CHIT (6 distinct heavy CHITs + subgroupAny vote +
 *      SKIP_CLOSEST_HIT shadow ray): verifies wf != NULL, zero ray traversal in
 *      CHITs, lower register pressure / code size vs monolithic megakernel,
 *      overlapped CHIT launches with zero intermediate barriers, exact G15S
 *      wide-visibility indirect flush, multi-chunk tiling, small/indirect/
 *      simultaneous-use monolithic fallbacks, and pipeline binary round-trip
 *      + corruption rejection.
 *   2. Positive single-ubershader CHIT (>= 2000 NIR instrs): verifies
 *      wf->chit_count == 1 and scatter elision (hit_bucket_off == 0,
 *      sorted_hit_off == 0).
 *   3. Negative / fail-closed pipelines: loop trace, two CHIT-bearing trace
 *      sites, recursive depth > 1, small CHIT below threshold, CHIT subgroup
 *      op, intersection shader, multi-raygen -> all produce wf == NULL and
 *      compile/submit cleanly via monolithic fallback.
 */

#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_ray_tracing_pipeline.h"
#include "hk_shader.h"
#include "util/mesa-blake3.h"

#include "test-hk-rt-wavefront-shaders.h"

#undef NDEBUG
#include <assert.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(cond)                                                            \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
vk_icdGetInstanceProcAddr(VkInstance instance, const char *pName);

static VkDevice g_device;
static PFN_vkGetDeviceProcAddr g_gdpa;

static PFN_vkVoidFunction
proc(const char *name)
{
   PFN_vkVoidFunction p = g_gdpa(g_device, name);
   if (!p) {
      fprintf(stderr, "FAIL no %s\n", name);
      exit(1);
   }
   return p;
}
#define PROC(name) ((PFN_vk##name)proc("vk" #name))

struct chunk {
   uint64_t addr;
   const uint32_t *map;
   size_t size;
};

struct cdm_walk {
   unsigned streams;
   unsigned launches;
   unsigned direct_launches;
   unsigned indirect_launches;
   unsigned bare_adjacent_launches;
   unsigned weak_barriers;
   unsigned strong_flushes;
   unsigned wide_flushes;
   unsigned max_bare_run;
};

static const uint32_t *
find_chunk(const struct chunk *chunks, unsigned count, uint64_t addr)
{
   for (unsigned i = 0; i < count; ++i) {
      if (addr >= chunks[i].addr && addr - chunks[i].addr < chunks[i].size)
         return chunks[i].map + (addr - chunks[i].addr) / 4;
   }
   return NULL;
}

static bool
is_barrier_word(uint32_t w, struct cdm_walk *walk)
{
   switch (w) {
   case 0x60000160u:
   case 0x600201feu:
   case 0x60000170u:
      walk->weak_barriers++;
      return true;
   case 0x60001560u:
   case 0x6000157cu:
   case 0x60000960u:
      walk->strong_flushes++;
      return true;
   case 0x600215feu:
      walk->strong_flushes++;
      walk->wide_flushes++;
      return true;
   default:
      return false;
   }
}

static void
walk_stream(const struct chunk *chunks, unsigned count, uint64_t addr,
            struct cdm_walk *walk)
{
   const uint32_t *w = find_chunk(chunks, count, addr);
   CHECK(w);
   bool prev_was_launch = false;
   unsigned cur_bare_run = 0;

   for (unsigned records = 0; records < 65536; ++records) {
      if (is_barrier_word(w[0], walk)) {
         prev_was_launch = false;
         cur_bare_run = 0;
         w++;
         continue;
      }
      if (w[0] == 0x40000000u)
         return;
      if ((w[0] & 0xffff0000u) == 0x20000000u) {
         w = find_chunk(chunks, count, ((uint64_t)(w[0] & 0xffffu) << 32) | w[1]);
         CHECK(w);
         continue;
      }
      if ((w[0] & 0xffff0000u) == 0x30000000u) {
         prev_was_launch = false;
         cur_bare_run = 0;
         w += 2;
         continue;
      }

      static const unsigned mode_words[] = {10, 9, 6};
      const unsigned mode = (w[0] >> 27) & 3;
      if ((w[0] >> 29) != 0 || mode >= ARRAY_SIZE(mode_words)) {
         fprintf(stderr, "FAIL unexpected CDM word %08x %08x %08x %08x\n",
                 w[0], w[1], w[2], w[3]);
         exit(1);
      }

      if (prev_was_launch) {
         walk->bare_adjacent_launches++;
         cur_bare_run++;
         if (cur_bare_run > walk->max_bare_run)
            walk->max_bare_run = cur_bare_run;
      } else {
         cur_bare_run = 0;
      }
      prev_was_launch = true;

      walk->launches++;
      if (mode == 0)
         walk->direct_launches++;
      else
         walk->indirect_launches++;
      w += mode_words[mode];
   }
   fprintf(stderr, "FAIL CDM stream did not terminate\n");
   exit(1);
}

static struct cdm_walk
walk_cb(VkCommandBuffer cb)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
   struct chunk chunks[64];
   unsigned count = 0;
   list_for_each_entry(struct hk_cs, cs, &cmd->control_streams, node) {
      if (cs->type != HK_CS_CDM)
         continue;
      CHECK(count + 2 <= ARRAY_SIZE(chunks));
      chunks[count++] = (struct chunk){cs->addr, cs->start, cs->root_size};
      if (cs->chunk.gpu != cs->addr) {
         chunks[count++] = (struct chunk){
            cs->chunk.gpu,
            cs->chunk.cpu,
            (const uint8_t *)cs->end - (const uint8_t *)cs->chunk.cpu,
         };
      }
   }

   struct cdm_walk walk = {0};
   list_for_each_entry(struct hk_cs, cs, &cmd->control_streams, node) {
      if (cs->type == HK_CS_CDM) {
         walk.streams++;
         walk_stream(chunks, count, cs->addr, &walk);
      }
   }
   return walk;
}

static VkShaderModule
make_module(const uint32_t *words, size_t size_B)
{
   const VkShaderModuleCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = size_B,
      .pCode = words,
   };
   VkShaderModule mod = VK_NULL_HANDLE;
   CHECK(PROC(CreateShaderModule)(g_device, &ci, NULL, &mod) == VK_SUCCESS);
   return mod;
}

static void
print_shader_stats(const char *label, const struct hk_api_shader *api)
{
   CHECK(api);
   const struct hk_shader *s = &api->variants[0];
   const struct hk_linked_shader *l = s->only_linked;
   const uint32_t nr_gprs = l ? l->b.nr_gprs : s->b.info.nr_gprs;
   const uint32_t scratch =
      l ? MAX2(s->b.info.scratch_size, l->b.scratch_size)
        : s->b.info.scratch_size;
   const uint32_t code_B = l ? l->b.size : s->b.info.main_size;
   printf("  %-14s gprs=%3u scratch=%5u B code=%6u B rq=%u compact=%u\n",
          label, nr_gprs, scratch, code_B, s->b.info.uses_ray_traversal,
          s->info.agx3b_gen1_rq_compact);
}

static uint32_t
shader_gprs(const struct hk_api_shader *api)
{
   const struct hk_shader *s = &api->variants[0];
   return s->only_linked ? s->only_linked->b.nr_gprs : s->b.info.nr_gprs;
}

static uint32_t
shader_code_size(const struct hk_api_shader *api)
{
   const struct hk_shader *s = &api->variants[0];
   return s->only_linked ? s->only_linked->b.size : s->b.info.main_size;
}

static void
submit_and_wait(VkQueue queue, VkCommandBuffer cb)
{
   const VkSubmitInfo si = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1,
      .pCommandBuffers = &cb,
   };
   CHECK(PROC(QueueSubmit)(queue, 1, &si, VK_NULL_HANDLE) == VK_SUCCESS);
   CHECK(PROC(DeviceWaitIdle)(g_device) == VK_SUCCESS);
}

static void
record_and_submit(VkQueue queue, VkCommandPool pool, VkPipelineLayout layout,
                  VkDescriptorSet dset, VkPipeline pipe, VkDeviceAddress addr,
                  VkCommandBufferUsageFlags usage, int form,
                  uint32_t w, uint32_t h, uint32_t d,
                  struct cdm_walk *out_walk, bool *out_has_wf_bo)
{
   const VkCommandBufferAllocateInfo cai = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   VkCommandBuffer cb = VK_NULL_HANDLE;
   CHECK(PROC(AllocateCommandBuffers)(g_device, &cai, &cb) == VK_SUCCESS);
   const VkCommandBufferBeginInfo bi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = usage,
   };
   CHECK(PROC(BeginCommandBuffer)(cb, &bi) == VK_SUCCESS);
   const struct {
      uint64_t ptr;
      uint32_t flags;
      uint32_t pad;
   } pc = {addr, 1u, 0u};
   PROC(CmdPushConstants)(cb, layout,
                          VK_SHADER_STAGE_RAYGEN_BIT_KHR |
                             VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR,
                          0, sizeof(pc), &pc);
   PROC(CmdBindDescriptorSets)(cb, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR,
                               layout, 0, 1, &dset, 0, NULL);
   PROC(CmdBindPipeline)(cb, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, pipe);

   const VkStridedDeviceAddressRegionKHR rgen = {addr + 1024, 64, 64};
   const VkStridedDeviceAddressRegionKHR miss = {addr + 2048, 128, 64};
   const VkStridedDeviceAddressRegionKHR hit = {addr + 4096, 512, 64};
   const VkStridedDeviceAddressRegionKHR call = {0};

   if (form == 0) {
      PROC(CmdTraceRaysKHR)(cb, &rgen, &miss, &hit, &call, w, h, d);
   } else if (form == 1) {
      PROC(CmdTraceRaysIndirectKHR)(cb, &rgen, &miss, &hit, &call, addr);
   } else {
      PROC(CmdTraceRaysIndirect2KHR)(cb, addr);
   }
   CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);

   if (out_walk)
      *out_walk = walk_cb(cb);
   if (out_has_wf_bo) {
      VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
      bool found = false;
      list_for_each_entry(struct hk_cs, cs, &cmd->control_streams, node) {
         if (cs->type == HK_CS_CDM && cs->rt_wavefront_bo)
            found = true;
      }
      *out_has_wf_bo = found;
   }

   submit_and_wait(queue, cb);
   PROC(FreeCommandBuffers)(g_device, pool, 1, &cb);
}

int
main(void)
{
   setvbuf(stdout, NULL, _IOLBF, 0);

   PFN_vkGetInstanceProcAddr gipa = vk_icdGetInstanceProcAddr;
   PFN_vkCreateInstance create_instance =
      (PFN_vkCreateInstance)gipa(VK_NULL_HANDLE, "vkCreateInstance");
   const VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .apiVersion = VK_API_VERSION_1_3,
   };
   const VkInstanceCreateInfo ici = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app,
   };
   VkInstance instance = VK_NULL_HANDLE;
   CHECK(create_instance(&ici, NULL, &instance) == VK_SUCCESS);
#define IPROC(name) ((PFN_vk##name)gipa(instance, "vk" #name))

   uint32_t count = 1;
   VkPhysicalDevice pdev = VK_NULL_HANDLE;
   CHECK(IPROC(EnumeratePhysicalDevices)(instance, &count, &pdev) >=
            VK_SUCCESS &&
         count == 1);

   VkPhysicalDevicePipelineBinaryFeaturesKHR pbin_feat = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_BINARY_FEATURES_KHR,
      .pipelineBinaries = VK_TRUE,
   };
   VkPhysicalDeviceRayTracingMaintenance1FeaturesKHR rt_m1 = {
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_MAINTENANCE_1_FEATURES_KHR,
      .pNext = &pbin_feat,
      .rayTracingMaintenance1 = VK_TRUE,
      .rayTracingPipelineTraceRaysIndirect2 = VK_TRUE,
   };
   VkPhysicalDeviceRayTracingPipelineFeaturesKHR rt_pipe = {
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR,
      .pNext = &rt_m1,
      .rayTracingPipeline = VK_TRUE,
      .rayTracingPipelineTraceRaysIndirect = VK_TRUE,
   };
   VkPhysicalDeviceAccelerationStructureFeaturesKHR as_feat = {
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR,
      .pNext = &rt_pipe,
      .accelerationStructure = VK_TRUE,
   };
   VkPhysicalDeviceVulkan12Features f12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .pNext = &as_feat,
      .bufferDeviceAddress = VK_TRUE,
   };
   const VkPhysicalDeviceFeatures2 feats = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
      .pNext = &f12,
   };
   const float prio = 1.0f;
   const VkDeviceQueueCreateInfo qci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueCount = 1,
      .pQueuePriorities = &prio,
   };
   static const char *const exts[] = {
      VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME,
      VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME,
      VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME,
      VK_KHR_RAY_TRACING_MAINTENANCE_1_EXTENSION_NAME,
      VK_KHR_PIPELINE_BINARY_EXTENSION_NAME,
   };
   const VkDeviceCreateInfo dci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &feats,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &qci,
      .enabledExtensionCount = ARRAY_SIZE(exts),
      .ppEnabledExtensionNames = exts,
   };
   CHECK(IPROC(CreateDevice)(pdev, &dci, NULL, &g_device) == VK_SUCCESS);
   g_gdpa = IPROC(GetDeviceProcAddr);
   VkQueue queue = VK_NULL_HANDLE;
   PROC(GetDeviceQueue)(g_device, 0, 0, &queue);

   struct hk_device *hk_dev = hk_device_from_handle(g_device);
   const enum agx_chip chip = hk_dev->dev.chip;
   const bool native_groups = agx_dev_native_indirect_groups(&hk_dev->dev);
   const bool g15_wide_flush =
      agx_chip_indirect_geometry_flush(chip) && native_groups;
   const bool single_die_weak = agx_chip_cdm_pure_ssbo_weak(chip);
   printf("chip=%s native_groups=%u g15_wide_flush=%u single_die_weak=%u\n",
          agx_chip_name(chip), native_groups, g15_wide_flush, single_die_weak);

   /* Buffer for SBT + indirect args + output. */
   const VkBufferCreateInfo bci = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = 65536,
      .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
               VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
               VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
               VK_BUFFER_USAGE_SHADER_BINDING_TABLE_BIT_KHR |
               VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR,
   };
   VkBuffer buf = VK_NULL_HANDLE;
   CHECK(PROC(CreateBuffer)(g_device, &bci, NULL, &buf) == VK_SUCCESS);
   VkMemoryRequirements req;
   PROC(GetBufferMemoryRequirements)(g_device, buf, &req);
   const VkMemoryAllocateFlagsInfo mafi = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
      .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
   };
   const VkMemoryAllocateInfo mai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .pNext = &mafi,
      .allocationSize = req.size,
      .memoryTypeIndex = ffs(req.memoryTypeBits) - 1,
   };
   VkDeviceMemory mem = VK_NULL_HANDLE;
   CHECK(PROC(AllocateMemory)(g_device, &mai, NULL, &mem) == VK_SUCCESS);
   CHECK(PROC(BindBufferMemory)(g_device, buf, mem, 0) == VK_SUCCESS);
   const VkBufferDeviceAddressInfo bdai = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
      .buffer = buf,
   };
   const VkDeviceAddress addr = PROC(GetBufferDeviceAddress)(g_device, &bdai);

   /* Dummy TLAS handle + descriptor set (set 0, binding 0). */
   const VkAccelerationStructureCreateInfoKHR asci = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR,
      .buffer = buf,
      .offset = 16384,
      .size = 4096,
      .type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
   };
   VkAccelerationStructureKHR tlas = VK_NULL_HANDLE;
   CHECK(PROC(CreateAccelerationStructureKHR)(g_device, &asci, NULL, &tlas) ==
         VK_SUCCESS);

   const VkDescriptorSetLayoutBinding dslb = {
      .binding = 0,
      .descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
      .descriptorCount = 1,
      .stageFlags = VK_SHADER_STAGE_RAYGEN_BIT_KHR,
   };
   const VkDescriptorSetLayoutCreateInfo dslci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 1,
      .pBindings = &dslb,
   };
   VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
   CHECK(PROC(CreateDescriptorSetLayout)(g_device, &dslci, NULL, &dsl) ==
         VK_SUCCESS);

   const VkDescriptorPoolSize dps = {
      .type = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
      .descriptorCount = 1,
   };
   const VkDescriptorPoolCreateInfo dpci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .maxSets = 1,
      .poolSizeCount = 1,
      .pPoolSizes = &dps,
   };
   VkDescriptorPool dpool = VK_NULL_HANDLE;
   CHECK(PROC(CreateDescriptorPool)(g_device, &dpci, NULL, &dpool) ==
         VK_SUCCESS);
   const VkDescriptorSetAllocateInfo dsai = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = dpool,
      .descriptorSetCount = 1,
      .pSetLayouts = &dsl,
   };
   VkDescriptorSet dset = VK_NULL_HANDLE;
   CHECK(PROC(AllocateDescriptorSets)(g_device, &dsai, &dset) == VK_SUCCESS);
   const VkWriteDescriptorSetAccelerationStructureKHR wdsas = {
      .sType =
         VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR,
      .accelerationStructureCount = 1,
      .pAccelerationStructures = &tlas,
   };
   const VkWriteDescriptorSet wds = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .pNext = &wdsas,
      .dstSet = dset,
      .dstBinding = 0,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
   };
   PROC(UpdateDescriptorSets)(g_device, 1, &wds, 0, NULL);

   const VkPushConstantRange pcr = {
      .stageFlags = VK_SHADER_STAGE_RAYGEN_BIT_KHR |
                    VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR,
      .offset = 0,
      .size = 16,
   };
   const VkPipelineLayoutCreateInfo plci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1,
      .pSetLayouts = &dsl,
      .pushConstantRangeCount = 1,
      .pPushConstantRanges = &pcr,
   };
   VkPipelineLayout layout = VK_NULL_HANDLE;
   CHECK(PROC(CreatePipelineLayout)(g_device, &plci, NULL, &layout) ==
         VK_SUCCESS);

   const VkCommandPoolCreateInfo cpci = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
   };
   VkCommandPool cpool = VK_NULL_HANDLE;
   CHECK(PROC(CreateCommandPool)(g_device, &cpci, NULL, &cpool) == VK_SUCCESS);

   VkShaderModule mod_rgen = make_module(wf_rgen_main_spv, sizeof(wf_rgen_main_spv));
   VkShaderModule mod_miss = make_module(wf_miss_main_spv, sizeof(wf_miss_main_spv));
   VkShaderModule mod_msh = make_module(wf_miss_shadow_spv, sizeof(wf_miss_shadow_spv));
   VkShaderModule mod_chit_heavy = make_module(wf_chit_heavy_spv, sizeof(wf_chit_heavy_spv));
   VkShaderModule mod_chit_uber = make_module(wf_chit_uber_spv, sizeof(wf_chit_uber_spv));
   VkShaderModule mod_chit_tiny = make_module(wf_chit_tiny_spv, sizeof(wf_chit_tiny_spv));
   VkShaderModule mod_chit_sg = make_module(wf_chit_subgroup_spv, sizeof(wf_chit_subgroup_spv));
   VkShaderModule mod_chit_rec = make_module(wf_chit_recursive_spv, sizeof(wf_chit_recursive_spv));
   VkShaderModule mod_rgen_loop = make_module(wf_rgen_loop_spv, sizeof(wf_rgen_loop_spv));
   VkShaderModule mod_rgen_two = make_module(wf_rgen_two_traces_spv, sizeof(wf_rgen_two_traces_spv));
   VkShaderModule mod_isec = make_module(wf_isec_dummy_spv, sizeof(wf_isec_dummy_spv));

   /* =====================================================================
    * CASE 1: Positive 6-CHIT multi-material pipeline + trailing shadow ray
    * ===================================================================== */
   printf("\n[Case 1] Multi-CHIT (6 distinct CHITs + subgroupAny + shadow ray)\n");
   {
      enum { NCHIT = 6 };
      uint32_t mat_ids[NCHIT];
      VkSpecializationMapEntry spec_entries[NCHIT];
      VkSpecializationInfo spec_infos[NCHIT];
      VkPipelineShaderStageCreateInfo stages[3 + NCHIT];
      VkRayTracingShaderGroupCreateInfoKHR groups[3 + NCHIT];

      stages[0] = (VkPipelineShaderStageCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_RAYGEN_BIT_KHR,
         .module = mod_rgen,
         .pName = "main",
      };
      stages[1] = (VkPipelineShaderStageCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_MISS_BIT_KHR,
         .module = mod_miss,
         .pName = "main",
      };
      stages[2] = (VkPipelineShaderStageCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_MISS_BIT_KHR,
         .module = mod_msh,
         .pName = "main",
      };
      for (unsigned i = 0; i < 3; ++i) {
         groups[i] = (VkRayTracingShaderGroupCreateInfoKHR){
            .sType = VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR,
            .type = VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR,
            .generalShader = i,
            .closestHitShader = VK_SHADER_UNUSED_KHR,
            .anyHitShader = VK_SHADER_UNUSED_KHR,
            .intersectionShader = VK_SHADER_UNUSED_KHR,
         };
      }
      for (unsigned c = 0; c < NCHIT; ++c) {
         mat_ids[c] = c + 1u;
         spec_entries[c] = (VkSpecializationMapEntry){0, 0, sizeof(uint32_t)};
         spec_infos[c] = (VkSpecializationInfo){
            .mapEntryCount = 1,
            .pMapEntries = &spec_entries[c],
            .dataSize = sizeof(uint32_t),
            .pData = &mat_ids[c],
         };
         stages[3 + c] = (VkPipelineShaderStageCreateInfo){
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR,
            .module = mod_chit_heavy,
            .pName = "main",
            .pSpecializationInfo = &spec_infos[c],
         };
         groups[3 + c] = (VkRayTracingShaderGroupCreateInfoKHR){
            .sType = VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR,
            .type = VK_RAY_TRACING_SHADER_GROUP_TYPE_TRIANGLES_HIT_GROUP_KHR,
            .generalShader = VK_SHADER_UNUSED_KHR,
            .closestHitShader = 3 + c,
            .anyHitShader = VK_SHADER_UNUSED_KHR,
            .intersectionShader = VK_SHADER_UNUSED_KHR,
         };
      }

      const VkPipelineCreateFlags2CreateInfoKHR flags2 = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO_KHR,
         .flags = VK_PIPELINE_CREATE_2_CAPTURE_DATA_BIT_KHR,
      };
      const VkRayTracingPipelineCreateInfoKHR pci = {
         .sType = VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR,
         .pNext = &flags2,
         .stageCount = ARRAY_SIZE(stages),
         .pStages = stages,
         .groupCount = ARRAY_SIZE(groups),
         .pGroups = groups,
         .maxPipelineRayRecursionDepth = 1,
         .layout = layout,
      };
      VkPipeline pipe = VK_NULL_HANDLE;
      CHECK(PROC(CreateRayTracingPipelinesKHR)(
               g_device, VK_NULL_HANDLE, VK_NULL_HANDLE, 1, &pci, NULL, &pipe) ==
            VK_SUCCESS);

      VK_FROM_HANDLE(hk_ray_tracing_pipeline, rt, pipe);
      CHECK(rt->kernel_count == 1);
      const struct hk_rt_wavefront *wf = rt->kernels[0].wf;
      CHECK(wf != NULL);
      CHECK(wf->chit_count == NCHIT);
      CHECK(wf->trace != NULL && wf->resume != NULL);
      CHECK(wf->hit_bucket_off >= HK_RT_WF_HEADER_SIZE);
      CHECK(wf->sorted_hit_off > wf->hit_bucket_off);
      CHECK(wf->max_chunk_rays >= HK_RT_WF_MIN_CHUNK_RAYS &&
            wf->max_chunk_rays <= HK_RT_WF_MAX_CHUNK_RAYS);

      print_shader_stats("monolithic", rt->kernels[0].shader);
      print_shader_stats("wf.trace", wf->trace);
      print_shader_stats("wf.resume", wf->resume);
      for (unsigned c = 0; c < NCHIT; ++c) {
         CHECK(wf->chits[c] != NULL);
         CHECK(!wf->chits[c]->variants[0].b.info.uses_ray_traversal);
         char label[24];
         snprintf(label, sizeof(label), "wf.chit[%u]", c);
         if (c == 0 || c == NCHIT - 1)
            print_shader_stats(label, wf->chits[c]);
         CHECK(shader_code_size(wf->chits[c]) <
               shader_code_size(rt->kernels[0].shader));
         CHECK(shader_gprs(wf->chits[c]) <=
               shader_gprs(rt->kernels[0].shader));
      }
      CHECK(shader_code_size(wf->trace) <
            shader_code_size(rt->kernels[0].shader));
      CHECK(shader_code_size(wf->resume) <
            shader_code_size(rt->kernels[0].shader));

      /* 1a. Direct single-chunk launch (64x64 = 4096 >= 1024). */
      struct cdm_walk w1 = {0};
      bool has_wf_bo = false;
      record_and_submit(queue, cpool, layout, dset, pipe, addr, 0, 0,
                        64, 64, 1, &w1, &has_wf_bo);
      CHECK(has_wf_bo);
      /* Expected 1-chunk sequence (with native indirect groups / M5):
       * init (dir), trace (dir), prepare (dir), scatter (ind),
       * 6 x chit (ind, overlapped -> >= 5 bare adjacent!), resume (ind).
       * Total = 3 direct + (1 + NCHIT + 1) indirect = 11 launches. */
      printf("  direct 64x64: streams=%u launches=%u (dir=%u ind=%u) bare=%u "
             "max_bare_run=%u weak=%u strong=%u wide=%u\n",
             w1.streams, w1.launches, w1.direct_launches, w1.indirect_launches,
             w1.bare_adjacent_launches, w1.max_bare_run, w1.weak_barriers,
             w1.strong_flushes, w1.wide_flushes);
      CHECK(w1.indirect_launches >= 1 + NCHIT + 1);
      CHECK(w1.max_bare_run >= NCHIT - 1);
      if (g15_wide_flush) {
         CHECK(w1.wide_flushes == 1);
         CHECK(w1.strong_flushes == 1);
      } else if (single_die_weak) {
         CHECK(w1.strong_flushes == 0);
      }

      /* 1b. Direct multi-chunk launch (1024x512 = 524,288 > max_chunk_rays). */
      struct cdm_walk w_multi = {0};
      record_and_submit(queue, cpool, layout, dset, pipe, addr, 0, 0,
                        1024, 512, 1, &w_multi, &has_wf_bo);
      CHECK(has_wf_bo);
      CHECK(w_multi.launches >= 2 * w1.launches);
      printf("  direct 1024x512 (multi-chunk): launches=%u ind=%u strong=%u\n",
             w_multi.launches, w_multi.indirect_launches, w_multi.strong_flushes);

      /* 1c. Small direct launch (16x16 = 256 < 1024) -> monolithic fallback! */
      struct cdm_walk w_small = {0};
      record_and_submit(queue, cpool, layout, dset, pipe, addr, 0, 0,
                        16, 16, 1, &w_small, &has_wf_bo);
      CHECK(!has_wf_bo);
      CHECK(w_small.launches == 1 && w_small.direct_launches == 1);

      /* 1d. Indirect launch -> monolithic fallback! */
      struct cdm_walk w_ind = {0};
      record_and_submit(queue, cpool, layout, dset, pipe, addr, 0, 1,
                        64, 64, 1, &w_ind, &has_wf_bo);
      CHECK(!has_wf_bo);
      CHECK(w_ind.launches <= 3);

      /* 1e. Simultaneous-use CB -> monolithic fallback! */
      struct cdm_walk w_sim = {0};
      record_and_submit(queue, cpool, layout, dset, pipe, addr,
                        VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT, 0,
                        64, 64, 1, &w_sim, &has_wf_bo);
      CHECK(!has_wf_bo);
      CHECK(w_sim.launches == 1);

      /* 1f. Pipeline binary v4 serialize / deserialize round-trip + corruption! */
      const VkPipelineBinaryCreateInfoKHR pbci = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_CREATE_INFO_KHR,
         .pipeline = pipe,
      };
      VkPipelineBinaryKHR bin = VK_NULL_HANDLE;
      VkPipelineBinaryHandlesInfoKHR handles = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_HANDLES_INFO_KHR,
         .pipelineBinaryCount = 1,
         .pPipelineBinaries = &bin,
      };
      CHECK(PROC(CreatePipelineBinariesKHR)(g_device, &pbci, NULL, &handles) ==
            VK_SUCCESS);
      CHECK(bin != VK_NULL_HANDLE);

      const VkPipelineBinaryInfoKHR load_bin = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_INFO_KHR,
         .binaryCount = 1,
         .pPipelineBinaries = &bin,
      };
      VkRayTracingPipelineCreateInfoKHR load_pci = pci;
      load_pci.pNext = &load_bin;
      load_pci.pStages = NULL;
      VkPipeline loaded = VK_NULL_HANDLE;
      CHECK(PROC(CreateRayTracingPipelinesKHR)(
               g_device, VK_NULL_HANDLE, VK_NULL_HANDLE, 1, &load_pci, NULL,
               &loaded) == VK_SUCCESS);
      VK_FROM_HANDLE(hk_ray_tracing_pipeline, rt2, loaded);
      CHECK(rt2->kernel_count == 1 && rt2->kernels[0].wf != NULL);
      CHECK(rt2->kernels[0].wf->chit_count == wf->chit_count);
      CHECK(rt2->kernels[0].wf->bo_size == wf->bo_size);
      CHECK(rt2->kernels[0].wf->max_chunk_rays == wf->max_chunk_rays);
      CHECK(rt2->kernels[0].wf->rg_stride == wf->rg_stride);
      CHECK(rt2->kernels[0].wf->hit_stride == wf->hit_stride);

      struct cdm_walk w_reloaded = {0};
      record_and_submit(queue, cpool, layout, dset, loaded, addr, 0, 0,
                        64, 64, 1, &w_reloaded, &has_wf_bo);
      CHECK(has_wf_bo && w_reloaded.launches == w1.launches);

      /* Truncated wavefront binary must fail cleanly. */
      const VkPipelineBinaryDataInfoKHR dinfo = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_DATA_INFO_KHR,
         .pipelineBinary = bin,
      };
      VkPipelineBinaryKeyKHR key = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_KEY_KHR,
      };
      size_t raw_size = 0;
      CHECK(PROC(GetPipelineBinaryDataKHR)(g_device, &dinfo, &key, &raw_size,
                                           NULL) == VK_SUCCESS);
      uint8_t *raw = malloc(raw_size);
      CHECK(raw);
      CHECK(PROC(GetPipelineBinaryDataKHR)(g_device, &dinfo, &key, &raw_size,
                                           raw) == VK_SUCCESS);
      size_t bad_size = raw_size - 16;
      VkPipelineBinaryKeyKHR bad_key = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_KEY_KHR,
         .keySize = BLAKE3_OUT_LEN,
      };
      _mesa_blake3_compute(raw, bad_size, bad_key.key);
      VkPipelineBinaryDataKHR bad_data = {.dataSize = bad_size, .pData = raw};
      VkPipelineBinaryKeysAndDataKHR bad_knd = {
         .binaryCount = 1,
         .pPipelineBinaryKeys = &bad_key,
         .pPipelineBinaryData = &bad_data,
      };
      VkPipelineBinaryCreateInfoKHR bad_imp = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_CREATE_INFO_KHR,
         .pKeysAndDataInfo = &bad_knd,
      };
      VkPipelineBinaryKHR bad_bin = VK_NULL_HANDLE;
      VkPipelineBinaryHandlesInfoKHR bad_out = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_HANDLES_INFO_KHR,
         .pipelineBinaryCount = 1,
         .pPipelineBinaries = &bad_bin,
      };
      CHECK(PROC(CreatePipelineBinariesKHR)(g_device, &bad_imp, NULL,
                                            &bad_out) == VK_SUCCESS);
      const VkPipelineBinaryInfoKHR bad_load = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_INFO_KHR,
         .binaryCount = 1,
         .pPipelineBinaries = &bad_bin,
      };
      load_pci.pNext = &bad_load;
      VkPipeline bad_pipe = VK_NULL_HANDLE;
      CHECK(PROC(CreateRayTracingPipelinesKHR)(
               g_device, VK_NULL_HANDLE, VK_NULL_HANDLE, 1, &load_pci, NULL,
               &bad_pipe) != VK_SUCCESS);
      CHECK(bad_pipe == VK_NULL_HANDLE);

      PROC(DestroyPipelineBinaryKHR)(g_device, bad_bin, NULL);
      free(raw);
      PROC(DestroyPipeline)(g_device, loaded, NULL);
      PROC(DestroyPipelineBinaryKHR)(g_device, bin, NULL);
      PROC(DestroyPipeline)(g_device, pipe, NULL);
   }

   /* =====================================================================
    * CASE 2: Positive single ubershader CHIT (>= 2000 instrs -> scatter elided)
    * ===================================================================== */
   printf("\n[Case 2] Single ubershader CHIT (scatter elided)\n");
   {
      VkPipelineShaderStageCreateInfo stages[4] = {
         {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
          .stage = VK_SHADER_STAGE_RAYGEN_BIT_KHR,
          .module = mod_rgen,
          .pName = "main"},
         {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
          .stage = VK_SHADER_STAGE_MISS_BIT_KHR,
          .module = mod_miss,
          .pName = "main"},
         {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
          .stage = VK_SHADER_STAGE_MISS_BIT_KHR,
          .module = mod_msh,
          .pName = "main"},
         {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
          .stage = VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR,
          .module = mod_chit_uber,
          .pName = "main"},
      };
      VkRayTracingShaderGroupCreateInfoKHR groups[4] = {
         {.sType = VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR,
          .type = VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR,
          .generalShader = 0,
          .closestHitShader = VK_SHADER_UNUSED_KHR,
          .anyHitShader = VK_SHADER_UNUSED_KHR,
          .intersectionShader = VK_SHADER_UNUSED_KHR},
         {.sType = VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR,
          .type = VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR,
          .generalShader = 1,
          .closestHitShader = VK_SHADER_UNUSED_KHR,
          .anyHitShader = VK_SHADER_UNUSED_KHR,
          .intersectionShader = VK_SHADER_UNUSED_KHR},
         {.sType = VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR,
          .type = VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR,
          .generalShader = 2,
          .closestHitShader = VK_SHADER_UNUSED_KHR,
          .anyHitShader = VK_SHADER_UNUSED_KHR,
          .intersectionShader = VK_SHADER_UNUSED_KHR},
         {.sType = VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR,
          .type = VK_RAY_TRACING_SHADER_GROUP_TYPE_TRIANGLES_HIT_GROUP_KHR,
          .generalShader = VK_SHADER_UNUSED_KHR,
          .closestHitShader = 3,
          .anyHitShader = VK_SHADER_UNUSED_KHR,
          .intersectionShader = VK_SHADER_UNUSED_KHR},
      };
      const VkRayTracingPipelineCreateInfoKHR pci = {
         .sType = VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR,
         .stageCount = 4,
         .pStages = stages,
         .groupCount = 4,
         .pGroups = groups,
         .maxPipelineRayRecursionDepth = 1,
         .layout = layout,
      };
      VkPipeline pipe = VK_NULL_HANDLE;
      CHECK(PROC(CreateRayTracingPipelinesKHR)(
               g_device, VK_NULL_HANDLE, VK_NULL_HANDLE, 1, &pci, NULL, &pipe) ==
            VK_SUCCESS);
      VK_FROM_HANDLE(hk_ray_tracing_pipeline, rt, pipe);
      CHECK(rt->kernel_count == 1 && rt->kernels[0].wf != NULL);
      const struct hk_rt_wavefront *wf = rt->kernels[0].wf;
      CHECK(wf->chit_count == 1);
      CHECK(wf->hit_bucket_off == 0 && wf->sorted_hit_off == 0);
      CHECK(!wf->chits[0]->variants[0].b.info.uses_ray_traversal);

      print_shader_stats("monolithic", rt->kernels[0].shader);
      print_shader_stats("wf.trace", wf->trace);
      print_shader_stats("wf.chit[0]", wf->chits[0]);
      print_shader_stats("wf.resume", wf->resume);

      struct cdm_walk w = {0};
      bool has_wf_bo = false;
      record_and_submit(queue, cpool, layout, dset, pipe, addr, 0, 0,
                        64, 64, 1, &w, &has_wf_bo);
      CHECK(has_wf_bo);
      /* init (dir), trace (dir), prepare (dir), chit[0] (ind), resume (ind):
       * scatter is skipped when chit_count == 1! */
      printf("  ubershader 64x64: launches=%u (dir=%u ind=%u) strong=%u wide=%u\n",
             w.launches, w.direct_launches, w.indirect_launches,
             w.strong_flushes, w.wide_flushes);
      CHECK(w.indirect_launches == 2);
      if (native_groups || agx_chip_g17_m5(chip))
         CHECK(w.launches == 5);

      PROC(DestroyPipeline)(g_device, pipe, NULL);
   }

   /* =====================================================================
    * CASE 3: Negative / fail-closed pipelines (all MUST produce wf == NULL)
    * ===================================================================== */
   printf("\n[Case 3] Negative / fail-closed eligibility checks\n");
   struct {
      const char *name;
      VkShaderModule rgen;
      VkShaderModule chit;
      VkShaderModule isec;
      uint32_t max_depth;
      uint32_t extra_rgen;
      uint32_t extra_heavy_chits;
   } neg_cases[] = {
      {"trace inside loop", mod_rgen_loop, mod_chit_uber, VK_NULL_HANDLE, 1, 0, 0},
      {"two CHIT-bearing traces", mod_rgen_two, mod_chit_uber, VK_NULL_HANDLE, 1, 0, 0},
      {"recursive CHIT depth 2", mod_rgen, mod_chit_rec, VK_NULL_HANDLE, 2, 0, 1},
      {"small CHIT below threshold", mod_rgen, mod_chit_tiny, VK_NULL_HANDLE, 1, 0, 0},
      {"CHIT with subgroup op", mod_rgen, mod_chit_sg, VK_NULL_HANDLE, 1, 0, 1},
      {"procedural intersection", mod_rgen, mod_chit_uber, mod_isec, 1, 0, 0},
      {"multi-raygen pipeline", mod_rgen, mod_chit_uber, VK_NULL_HANDLE, 1, 1, 0},
   };

   for (unsigned i = 0; i < ARRAY_SIZE(neg_cases); ++i) {
      VkPipelineShaderStageCreateInfo stages[8];
      VkRayTracingShaderGroupCreateInfoKHR groups[8];
      uint32_t ns = 0, ng = 0;

      stages[ns++] = (VkPipelineShaderStageCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_RAYGEN_BIT_KHR,
         .module = neg_cases[i].rgen,
         .pName = "main",
      };
      groups[ng++] = (VkRayTracingShaderGroupCreateInfoKHR){
         .sType = VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR,
         .type = VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR,
         .generalShader = 0,
         .closestHitShader = VK_SHADER_UNUSED_KHR,
         .anyHitShader = VK_SHADER_UNUSED_KHR,
         .intersectionShader = VK_SHADER_UNUSED_KHR,
      };
      if (neg_cases[i].extra_rgen) {
         uint32_t idx = ns;
         stages[ns++] = (VkPipelineShaderStageCreateInfo){
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_RAYGEN_BIT_KHR,
            .module = neg_cases[i].rgen,
            .pName = "main",
         };
         groups[ng++] = (VkRayTracingShaderGroupCreateInfoKHR){
            .sType = VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR,
            .type = VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR,
            .generalShader = idx,
            .closestHitShader = VK_SHADER_UNUSED_KHR,
            .anyHitShader = VK_SHADER_UNUSED_KHR,
            .intersectionShader = VK_SHADER_UNUSED_KHR,
         };
      }
      uint32_t miss_idx = ns;
      stages[ns++] = (VkPipelineShaderStageCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_MISS_BIT_KHR,
         .module = mod_miss,
         .pName = "main",
      };
      groups[ng++] = (VkRayTracingShaderGroupCreateInfoKHR){
         .sType = VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR,
         .type = VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR,
         .generalShader = miss_idx,
         .closestHitShader = VK_SHADER_UNUSED_KHR,
         .anyHitShader = VK_SHADER_UNUSED_KHR,
         .intersectionShader = VK_SHADER_UNUSED_KHR,
      };
      uint32_t msh_idx = ns;
      stages[ns++] = (VkPipelineShaderStageCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_MISS_BIT_KHR,
         .module = mod_msh,
         .pName = "main",
      };
      groups[ng++] = (VkRayTracingShaderGroupCreateInfoKHR){
         .sType = VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR,
         .type = VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR,
         .generalShader = msh_idx,
         .closestHitShader = VK_SHADER_UNUSED_KHR,
         .anyHitShader = VK_SHADER_UNUSED_KHR,
         .intersectionShader = VK_SHADER_UNUSED_KHR,
      };
      uint32_t chit_idx = ns;
      stages[ns++] = (VkPipelineShaderStageCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR,
         .module = neg_cases[i].chit,
         .pName = "main",
      };
      uint32_t isec_idx = VK_SHADER_UNUSED_KHR;
      if (neg_cases[i].isec != VK_NULL_HANDLE) {
         isec_idx = ns;
         stages[ns++] = (VkPipelineShaderStageCreateInfo){
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_INTERSECTION_BIT_KHR,
            .module = neg_cases[i].isec,
            .pName = "main",
         };
      }
      groups[ng++] = (VkRayTracingShaderGroupCreateInfoKHR){
         .sType = VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR,
         .type = isec_idx != VK_SHADER_UNUSED_KHR
                    ? VK_RAY_TRACING_SHADER_GROUP_TYPE_PROCEDURAL_HIT_GROUP_KHR
                    : VK_RAY_TRACING_SHADER_GROUP_TYPE_TRIANGLES_HIT_GROUP_KHR,
         .generalShader = VK_SHADER_UNUSED_KHR,
         .closestHitShader = chit_idx,
         .anyHitShader = VK_SHADER_UNUSED_KHR,
         .intersectionShader = isec_idx,
      };
      if (neg_cases[i].extra_heavy_chits) {
         uint32_t uber_idx = ns;
         stages[ns++] = (VkPipelineShaderStageCreateInfo){
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR,
            .module = mod_chit_uber,
            .pName = "main",
         };
         groups[ng++] = (VkRayTracingShaderGroupCreateInfoKHR){
            .sType = VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR,
            .type = VK_RAY_TRACING_SHADER_GROUP_TYPE_TRIANGLES_HIT_GROUP_KHR,
            .generalShader = VK_SHADER_UNUSED_KHR,
            .closestHitShader = uber_idx,
            .anyHitShader = VK_SHADER_UNUSED_KHR,
            .intersectionShader = VK_SHADER_UNUSED_KHR,
         };
      }

      const VkRayTracingPipelineCreateInfoKHR pci = {
         .sType = VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR,
         .stageCount = ns,
         .pStages = stages,
         .groupCount = ng,
         .pGroups = groups,
         .maxPipelineRayRecursionDepth = neg_cases[i].max_depth,
         .layout = layout,
      };
      VkPipeline pipe = VK_NULL_HANDLE;
      CHECK(PROC(CreateRayTracingPipelinesKHR)(
               g_device, VK_NULL_HANDLE, VK_NULL_HANDLE, 1, &pci, NULL, &pipe) ==
            VK_SUCCESS);
      VK_FROM_HANDLE(hk_ray_tracing_pipeline, rt, pipe);
      for (uint32_t k = 0; k < rt->kernel_count; ++k)
         CHECK(rt->kernels[k].wf == NULL);

      bool has_wf_bo = true;
      record_and_submit(queue, cpool, layout, dset, pipe, addr, 0, 0,
                        64, 64, 1, NULL, &has_wf_bo);
      CHECK(!has_wf_bo);
      printf("  ok: %-28s -> wf == NULL (monolithic fallback)\n",
             neg_cases[i].name);
      PROC(DestroyPipeline)(g_device, pipe, NULL);
   }

   PROC(DestroyShaderModule)(g_device, mod_rgen, NULL);
   PROC(DestroyShaderModule)(g_device, mod_miss, NULL);
   PROC(DestroyShaderModule)(g_device, mod_msh, NULL);
   PROC(DestroyShaderModule)(g_device, mod_chit_heavy, NULL);
   PROC(DestroyShaderModule)(g_device, mod_chit_uber, NULL);
   PROC(DestroyShaderModule)(g_device, mod_chit_tiny, NULL);
   PROC(DestroyShaderModule)(g_device, mod_chit_sg, NULL);
   PROC(DestroyShaderModule)(g_device, mod_chit_rec, NULL);
   PROC(DestroyShaderModule)(g_device, mod_rgen_loop, NULL);
   PROC(DestroyShaderModule)(g_device, mod_rgen_two, NULL);
   PROC(DestroyShaderModule)(g_device, mod_isec, NULL);
   PROC(DestroyCommandPool)(g_device, cpool, NULL);
   PROC(DestroyPipelineLayout)(g_device, layout, NULL);
   PROC(DestroyDescriptorPool)(g_device, dpool, NULL);
   PROC(DestroyDescriptorSetLayout)(g_device, dsl, NULL);
   PROC(DestroyAccelerationStructureKHR)(g_device, tlas, NULL);
   PROC(DestroyBuffer)(g_device, buf, NULL);
   PROC(FreeMemory)(g_device, mem, NULL);
   IPROC(DestroyDevice)(g_device, NULL);
   IPROC(DestroyInstance)(instance, NULL);
   printf("\nALL WAVEFRONT RT CHECKS PASSED\n");
   return 0;
}
