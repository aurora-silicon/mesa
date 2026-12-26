/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * Sparse residency buffer transfer destination guards and unmapped-VA cache
 * writeback (run under the no-op DRM shim, one run per chip).
 *
 * On soft-fault AGX3 chips with single-VA sparse residency, unbound pages are
 * left unmapped in GPU page tables and device alias_live stays 0, so a
 * subsequent TRANSFER -> COMPUTE barrier may stay weak or omit memory-scoped
 * writeback. An unguarded global store to an unmapped VA still populates dirty
 * GPU cache lines that a later compute read hits before MMU eviction, causing
 * dEQP-VK.sparse_resources.buffer.non_resident_buffer_strict_copy_dest_alloc_*
 * to read back written bytes instead of zero.
 *
 * Verify that:
 *  - vkCmdCopyBuffer, vkCmdFillBuffer, and vkCmdUpdateBuffer targeting a
 *    sparse residency buffer dispatch residency-guarded copy/fill meta shaders
 *    instead of unguarded vk_meta_copy_buffer_addresses /
 *    vk_meta_fill_buffer_addr / imm_writes, while ordinary buffers keep their
 *    fast paths.
 *  - vkCmdCopyImageToBuffer and vkCmdCopyQueryPoolResults targeting a sparse
 *    residency buffer on soft-fault unmapped chips emit a memory-scoped CDM
 *    flush to evict any dirty unmapped lines through the MMU.
 *  - Single-VA sparse residency keeps dev->alias_live == 0 throughout.
 */
#include "hk_buffer.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_device_memory.h"
#include "vk_meta.h"

#undef NDEBUG
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

#define CHECK(cond)                                                            \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
vk_icdGetInstanceProcAddr(VkInstance instance, const char *pName);

static unsigned copy_addr_calls;
static unsigned fill_addr_calls;

void __real_vk_meta_copy_buffer_addresses(struct vk_command_buffer *cmd,
                                          struct vk_meta_device *meta,
                                          VkDeviceAddress src_addr,
                                          VkDeviceAddress dst_addr,
                                          VkDeviceSize size);
void __wrap_vk_meta_copy_buffer_addresses(struct vk_command_buffer *cmd,
                                          struct vk_meta_device *meta,
                                          VkDeviceAddress src_addr,
                                          VkDeviceAddress dst_addr,
                                          VkDeviceSize size);

void
__wrap_vk_meta_copy_buffer_addresses(struct vk_command_buffer *cmd,
                                     struct vk_meta_device *meta,
                                     VkDeviceAddress src_addr,
                                     VkDeviceAddress dst_addr,
                                     VkDeviceSize size)
{
   copy_addr_calls++;
   __real_vk_meta_copy_buffer_addresses(cmd, meta, src_addr, dst_addr, size);
}

void __real_vk_meta_fill_buffer_addr(struct vk_command_buffer *cmd,
                                     struct vk_meta_device *meta,
                                     VkDeviceAddress address, VkDeviceSize size,
                                     uint32_t data);
void __wrap_vk_meta_fill_buffer_addr(struct vk_command_buffer *cmd,
                                     struct vk_meta_device *meta,
                                     VkDeviceAddress address, VkDeviceSize size,
                                     uint32_t data);

void
__wrap_vk_meta_fill_buffer_addr(struct vk_command_buffer *cmd,
                                struct vk_meta_device *meta,
                                VkDeviceAddress address, VkDeviceSize size,
                                uint32_t data)
{
   fill_addr_calls++;
   __real_vk_meta_fill_buffer_addr(cmd, meta, address, size, data);
}

/* layout(set = 0, binding = 0) buffer B { uint v[]; } b;
 * void main() { b.v[0] = b.v[1]; } */
static const uint32_t read_word_spv[] = {
   0x07230203, 0x00010000, 0x0008000b, 0x00000015, 0x00000000, 0x00020011,
   0x00000001, 0x0006000b, 0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e,
   0x00000000, 0x0003000e, 0x00000000, 0x00000001, 0x0005000f, 0x00000005,
   0x00000004, 0x6e69616d, 0x00000000, 0x00060010, 0x00000004, 0x00000011,
   0x00000001, 0x00000001, 0x00000001, 0x00040047, 0x00000007, 0x00000006,
   0x00000004, 0x00030047, 0x00000008, 0x00000003, 0x00050048, 0x00000008,
   0x00000000, 0x00000023, 0x00000000, 0x00040047, 0x0000000a, 0x00000021,
   0x00000000, 0x00040047, 0x0000000a, 0x00000022, 0x00000000, 0x00040047,
   0x00000014, 0x0000000b, 0x00000019, 0x00020013, 0x00000002, 0x00030021,
   0x00000003, 0x00000002, 0x00040015, 0x00000006, 0x00000020, 0x00000000,
   0x0003001d, 0x00000007, 0x00000006, 0x0003001e, 0x00000008, 0x00000007,
   0x00040020, 0x00000009, 0x00000002, 0x00000008, 0x0004003b, 0x00000009,
   0x0000000a, 0x00000002, 0x00040015, 0x0000000b, 0x00000020, 0x00000001,
   0x0004002b, 0x0000000b, 0x0000000c, 0x00000000, 0x0004002b, 0x0000000b,
   0x0000000d, 0x00000001, 0x00040020, 0x0000000e, 0x00000002, 0x00000006,
   0x00040017, 0x00000012, 0x00000006, 0x00000003, 0x0004002b, 0x00000006,
   0x00000013, 0x00000001, 0x0006002c, 0x00000012, 0x00000014, 0x00000013,
   0x00000013, 0x00000013, 0x00050036, 0x00000002, 0x00000004, 0x00000000,
   0x00000003, 0x000200f8, 0x00000005, 0x00060041, 0x0000000e, 0x0000000f,
   0x0000000a, 0x0000000c, 0x0000000d, 0x0004003d, 0x00000006, 0x00000010,
   0x0000000f, 0x00060041, 0x0000000e, 0x00000011, 0x0000000a, 0x0000000c,
   0x0000000c, 0x0003003e, 0x00000011, 0x00000010, 0x000100fd, 0x00010038,
};

static VkDevice device;
static PFN_vkGetDeviceProcAddr gdpa;
#define PROC(name) ((PFN_vk##name)gdpa(device, "vk" #name))

static VkDeviceMemory memory[8];
static unsigned nr_memory;
static VkCommandPool pool;
static VkCommandBuffer cb;
static VkDescriptorSet set;
static VkPipelineLayout layout;
static VkPipeline pipeline;
static bool failed;

static VkDeviceMemory
allocate(const VkMemoryRequirements *req)
{
   CHECK(nr_memory < ARRAY_SIZE(memory));
   const VkMemoryAllocateInfo info = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = req->size,
      .memoryTypeIndex = ffs(req->memoryTypeBits) - 1,
   };
   VkDeviceMemory mem;
   CHECK(PROC(AllocateMemory)(device, &info, NULL, &mem) == VK_SUCCESS);
   memory[nr_memory++] = mem;
   return mem;
}

static VkBuffer
create_ordinary_buffer(VkDeviceSize size)
{
   const VkBufferCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = size,
      .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
               VK_BUFFER_USAGE_TRANSFER_DST_BIT |
               VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
   };
   VkBuffer buf;
   CHECK(PROC(CreateBuffer)(device, &info, NULL, &buf) == VK_SUCCESS);
   VkMemoryRequirements req;
   PROC(GetBufferMemoryRequirements)(device, buf, &req);
   CHECK(PROC(BindBufferMemory)(device, buf, allocate(&req), 0) == VK_SUCCESS);
   return buf;
}

static VkBuffer
create_sparse_residency_buffer(VkDeviceSize size)
{
   const VkBufferCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .flags = VK_BUFFER_CREATE_SPARSE_BINDING_BIT |
               VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT,
      .size = size,
      .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
               VK_BUFFER_USAGE_TRANSFER_DST_BIT |
               VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
   };
   VkBuffer buf;
   CHECK(PROC(CreateBuffer)(device, &info, NULL, &buf) == VK_SUCCESS);
   CHECK(hk_buffer_from_handle(buf)->sparse_map != NULL);
   return buf;
}

static VkImage
create_src_image(void)
{
   const VkImageCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .extent = {16, 16, 1},
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
               VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
   };
   VkImage img;
   CHECK(PROC(CreateImage)(device, &info, NULL, &img) == VK_SUCCESS);
   VkMemoryRequirements req;
   PROC(GetImageMemoryRequirements)(device, img, &req);
   CHECK(PROC(BindImageMemory)(device, img, allocate(&req), 0) == VK_SUCCESS);
   return img;
}

static void
create_pipeline(VkBuffer target_buf, VkDescriptorPool *set_pool,
                VkDescriptorSetLayout *set_layout)
{
   const VkDescriptorSetLayoutBinding binding = {
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .descriptorCount = 1,
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
   };
   const VkDescriptorSetLayoutCreateInfo set_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 1,
      .pBindings = &binding,
   };
   CHECK(PROC(CreateDescriptorSetLayout)(device, &set_info, NULL,
                                         set_layout) == VK_SUCCESS);
   const VkDescriptorPoolSize size = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1};
   const VkDescriptorPoolCreateInfo pool_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .maxSets = 1,
      .poolSizeCount = 1,
      .pPoolSizes = &size,
   };
   CHECK(PROC(CreateDescriptorPool)(device, &pool_info, NULL, set_pool) ==
         VK_SUCCESS);
   const VkDescriptorSetAllocateInfo allocate_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = *set_pool,
      .descriptorSetCount = 1,
      .pSetLayouts = set_layout,
   };
   CHECK(PROC(AllocateDescriptorSets)(device, &allocate_info, &set) ==
         VK_SUCCESS);
   const VkDescriptorBufferInfo buffer_info = {target_buf, 0, VK_WHOLE_SIZE};
   const VkWriteDescriptorSet write = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = set,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .pBufferInfo = &buffer_info,
   };
   PROC(UpdateDescriptorSets)(device, 1, &write, 0, NULL);

   const VkPipelineLayoutCreateInfo layout_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1,
      .pSetLayouts = set_layout,
   };
   CHECK(PROC(CreatePipelineLayout)(device, &layout_info, NULL, &layout) ==
         VK_SUCCESS);
   const VkShaderModuleCreateInfo module_info = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = sizeof(read_word_spv),
      .pCode = read_word_spv,
   };
   VkShaderModule module;
   CHECK(PROC(CreateShaderModule)(device, &module_info, NULL, &module) ==
         VK_SUCCESS);
   const VkComputePipelineCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage =
         {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT,
            .module = module,
            .pName = "main",
         },
      .layout = layout,
   };
   CHECK(PROC(CreateComputePipelines)(device, VK_NULL_HANDLE, 1, &info, NULL,
                                      &pipeline) == VK_SUCCESS);
   PROC(DestroyShaderModule)(device, module, NULL);
}

static void
begin_cb(void)
{
   const VkCommandBufferAllocateInfo cai = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   CHECK(PROC(AllocateCommandBuffers)(device, &cai, &cb) == VK_SUCCESS);
   const VkCommandBufferBeginInfo bi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   };
   CHECK(PROC(BeginCommandBuffer)(cb, &bi) == VK_SUCCESS);
}

static void
end_cb(const char *name, bool ok)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
   CHECK(!vk_command_buffer_has_error(&cmd->vk));
   CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
   PROC(FreeCommandBuffers)(device, pool, 1, &cb);
   printf("%s %s\n", ok ? "ok  " : "FAIL", name);
   failed |= !ok;
}

static unsigned
cmd_cs_cmds(void)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
   unsigned total = 0;
   list_for_each_entry(struct hk_cs, cs, &cmd->control_streams, node) {
      if (cs->type == HK_CS_CDM)
         total += cs->stats.cmds;
   }
   return total;
}

static void
cts_transfer_to_compute_barrier(VkBuffer buf)
{
   const VkBufferMemoryBarrier barrier = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
      .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
      .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .buffer = buf,
      .offset = 0,
      .size = VK_WHOLE_SIZE,
   };
   PROC(CmdPipelineBarrier)(cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, NULL, 1,
                            &barrier, 0, NULL);
}

static void
dispatch_read(void)
{
   PROC(CmdBindPipeline)(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
   PROC(CmdBindDescriptorSets)
   (cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, NULL);
   PROC(CmdDispatch)(cb, 1, 1, 1);
}

int
main(void)
{
   PFN_vkGetInstanceProcAddr gipa = vk_icdGetInstanceProcAddr;
   PFN_vkCreateInstance create_instance =
      (PFN_vkCreateInstance)gipa(VK_NULL_HANDLE, "vkCreateInstance");
   const VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .apiVersion = VK_API_VERSION_1_3,
   };
   const VkInstanceCreateInfo instance_info = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app,
   };
   VkInstance instance;
   CHECK(create_instance(&instance_info, NULL, &instance) == VK_SUCCESS);
#define IPROC(name) ((PFN_vk##name)gipa(instance, "vk" #name))
   uint32_t count = 1;
   VkPhysicalDevice pdev;
   CHECK(IPROC(EnumeratePhysicalDevices)(instance, &count, &pdev) >=
            VK_SUCCESS &&
         count == 1);

   const float priority = 1.0f;
   const VkDeviceQueueCreateInfo queue_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueCount = 1,
      .pQueuePriorities = &priority,
   };
   const VkPhysicalDeviceFeatures features = {
      .sparseBinding = VK_TRUE,
      .sparseResidencyBuffer = VK_TRUE,
   };
   const VkDeviceCreateInfo device_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &queue_info,
      .pEnabledFeatures = &features,
   };
   CHECK(IPROC(CreateDevice)(pdev, &device_info, NULL, &device) == VK_SUCCESS);
   gdpa = IPROC(GetDeviceProcAddr);

   struct hk_device *dev = hk_device_from_handle(device);
   const enum agx_chip chip = dev->dev.chip;
   const bool unmapped = hk_sparse_buffer_unmapped(&dev->dev);
   const bool single_va = dev->host_alias.dynamic && unmapped;
   printf("%s (unmapped=%d single_va=%d)\n", agx_chip_name(chip), unmapped,
          single_va);
   if (chip == AGX_CHIP_G17P || chip == AGX_CHIP_G17S)
      CHECK(single_va);

   VkQueue queue;
   PROC(GetDeviceQueue)(device, 0, 0, &queue);

   const VkCommandPoolCreateInfo pool_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
   };
   CHECK(PROC(CreateCommandPool)(device, &pool_info, NULL, &pool) ==
         VK_SUCCESS);

   VkBuffer input_buf = create_ordinary_buffer(65536);
   VkBuffer ordinary_dst = create_ordinary_buffer(65536);
   VkBuffer sparse_1024 = create_sparse_residency_buffer(1024);
   VkBuffer sparse_none = create_sparse_residency_buffer(65536);
   VkBuffer sparse_partial = create_sparse_residency_buffer(65536);
   VkBuffer sparse_src = create_sparse_residency_buffer(65536);
   VkImage src_img = create_src_image();

   /* Bind only page 0 of sparse_partial (matches alloc_partial_*). */
   VkMemoryRequirements partial_req;
   PROC(GetBufferMemoryRequirements)(device, sparse_partial, &partial_req);
   partial_req.size = AIL_PAGESIZE;
   VkDeviceMemory partial_mem = allocate(&partial_req);
   const VkSparseMemoryBind partial_bind = {
      .resourceOffset = 0,
      .size = AIL_PAGESIZE,
      .memory = partial_mem,
   };
   const VkSparseBufferMemoryBindInfo partial_buf_bind = {
      .buffer = sparse_partial,
      .bindCount = 1,
      .pBinds = &partial_bind,
   };
   const VkBindSparseInfo bind_info = {
      .sType = VK_STRUCTURE_TYPE_BIND_SPARSE_INFO,
      .bufferBindCount = 1,
      .pBufferBinds = &partial_buf_bind,
   };
   CHECK(PROC(QueueBindSparse)(queue, 1, &bind_info, VK_NULL_HANDLE) ==
         VK_SUCCESS);
   CHECK(PROC(QueueWaitIdle)(queue) == VK_SUCCESS);

   if (single_va)
      CHECK(p_atomic_read(&dev->alias_live) == 0);

   VkDescriptorPool set_pool;
   VkDescriptorSetLayout set_layout;
   create_pipeline(sparse_none, &set_pool, &set_layout);

   const VkQueryPoolCreateInfo qpool_info = {
      .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
      .queryType = VK_QUERY_TYPE_OCCLUSION,
      .queryCount = 4,
   };
   VkQueryPool qpool;
   CHECK(PROC(CreateQueryPool)(device, &qpool_info, NULL, &qpool) ==
         VK_SUCCESS);

   /* 1. Exact CTS sequence: non_resident_buffer_strict_copy_dest_alloc_none_1024 */
   begin_cb();
   copy_addr_calls = 0;
   const VkBufferCopy r1024 = {0, 0, 1024};
   PROC(CmdCopyBuffer)(cb, input_buf, sparse_1024, 1, &r1024);
   unsigned after_copy = cmd_cs_cmds();
   cts_transfer_to_compute_barrier(sparse_1024);
   dispatch_read();
   end_cb("copy ordinary -> sparse_none (1024 B) uses guarded shader",
          copy_addr_calls == 0 && after_copy > 0);

   /* 2. Exact CTS sequence: non_resident_buffer_strict_copy_dest_alloc_none_65536 */
   begin_cb();
   copy_addr_calls = 0;
   const VkBufferCopy r64k = {0, 0, 65536};
   PROC(CmdCopyBuffer)(cb, input_buf, sparse_none, 1, &r64k);
   after_copy = cmd_cs_cmds();
   cts_transfer_to_compute_barrier(sparse_none);
   dispatch_read();
   end_cb("copy ordinary -> sparse_none (65536 B) uses guarded shader",
          copy_addr_calls == 0 && after_copy > 0);

   /* 3. Exact CTS sequence: non_resident_buffer_strict_copy_dest_alloc_partial_65536 */
   begin_cb();
   copy_addr_calls = 0;
   PROC(CmdCopyBuffer)(cb, input_buf, sparse_partial, 1, &r64k);
   after_copy = cmd_cs_cmds();
   cts_transfer_to_compute_barrier(sparse_partial);
   dispatch_read();
   end_cb("copy ordinary -> sparse_partial (65536 B) uses guarded shader",
          copy_addr_calls == 0 && after_copy > 0);

   /* 4. Bulk + unaligned scalar tail into sparse residency destination */
   begin_cb();
   copy_addr_calls = 0;
   const VkBufferCopy rtail = {0, 0, 1029};
   PROC(CmdCopyBuffer)(cb, input_buf, sparse_none, 1, &rtail);
   after_copy = cmd_cs_cmds();
   end_cb("copy ordinary -> sparse_none (1029 B bulk+tail) uses guarded shader",
          copy_addr_calls == 0 && after_copy >= 2);

   /* 5. Sparse residency source -> sparse residency destination compiles a
    *    distinct SRC|DST guarded pipeline rather than reusing SRC-only. */
   begin_cb();
   copy_addr_calls = 0;
   PROC(CmdCopyBuffer)(cb, sparse_src, ordinary_dst, 1, &r64k);
   const uint32_t meta_entries_after_src_only = dev->meta.cache->entries;
   PROC(CmdCopyBuffer)(cb, sparse_src, sparse_none, 1, &r64k);
   after_copy = cmd_cs_cmds();
   const uint32_t meta_entries_after_src_dst = dev->meta.cache->entries;
   end_cb("copy sparse_src -> sparse_none uses distinct SRC|DST guarded shader",
          copy_addr_calls == 0 && after_copy >= 2 &&
             meta_entries_after_src_dst > meta_entries_after_src_only);

   /* 6. Control: ordinary -> ordinary copy still uses unguarded fast path */
   begin_cb();
   copy_addr_calls = 0;
   const VkBufferCopy r256 = {0, 0, 256};
   PROC(CmdCopyBuffer)(cb, input_buf, ordinary_dst, 1, &r256);
   CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
   PROC(FreeCommandBuffers)(device, pool, 1, &cb);
   {
      const bool ok = copy_addr_calls == 1;
      printf("%s copy ordinary -> ordinary keeps unguarded fast path\n",
             ok ? "ok  " : "FAIL");
      failed |= !ok;
   }

   /* 7. vkCmdFillBuffer into sparse residency destination (aligned & bulk+tail) */
   begin_cb();
   fill_addr_calls = 0;
   PROC(CmdFillBuffer)(cb, sparse_none, 0, 65536, 0x11223344);
   unsigned after_fill_aligned = cmd_cs_cmds();
   PROC(CmdFillBuffer)(cb, sparse_partial, 0, 20, 0x55667788);
   unsigned after_fill_tail = cmd_cs_cmds();
   cts_transfer_to_compute_barrier(sparse_none);
   dispatch_read();
   end_cb("fill sparse residency (aligned + bulk/tail) uses guarded shader",
          fill_addr_calls == 0 && after_fill_aligned > 0 &&
             after_fill_tail > after_fill_aligned);

   /* 8. Control: vkCmdFillBuffer into ordinary buffer keeps unguarded fast path */
   begin_cb();
   fill_addr_calls = 0;
   PROC(CmdFillBuffer)(cb, ordinary_dst, 0, 256, 0x11223344);
   end_cb("fill ordinary buffer keeps unguarded fast path",
          fill_addr_calls == 1);

   /* 9. vkCmdUpdateBuffer into sparse residency: small (no imm_writes) & large */
   static const uint32_t upd_data[512] = {1, 2, 3, 4};
   begin_cb();
   copy_addr_calls = 0;
   PROC(CmdUpdateBuffer)(cb, sparse_none, 0, 64, upd_data);
   VK_FROM_HANDLE(hk_cmd_buffer, upd_cmd, cb);
   const bool small_no_imm =
      !upd_cmd->current_cs.cs || upd_cmd->current_cs.cs->imm_writes.size == 0;
   const unsigned after_small_upd = cmd_cs_cmds();
   PROC(CmdUpdateBuffer)(cb, sparse_none, 64, 276, upd_data);
   const unsigned after_tail_upd = cmd_cs_cmds();
   PROC(CmdUpdateBuffer)(cb, sparse_none, 512, 2048, upd_data);
   const unsigned after_large_upd = cmd_cs_cmds();
   end_cb("update sparse residency skips imm_writes and uses guarded shader",
          copy_addr_calls == 0 && small_no_imm && after_small_upd > 0 &&
             after_tail_upd > after_small_upd &&
             after_large_upd > after_tail_upd);

   /* 10. Control: small vkCmdUpdateBuffer into ordinary buffer keeps imm_writes */
   begin_cb();
   PROC(CmdUpdateBuffer)(cb, ordinary_dst, 0, 64, upd_data);
   VK_FROM_HANDLE(hk_cmd_buffer, ord_upd_cmd, cb);
   const bool ord_uses_imm =
      ord_upd_cmd->current_cs.cs &&
      ord_upd_cmd->current_cs.cs->imm_writes.size > 0;
   end_cb("small update ordinary buffer keeps imm_writes fast path",
          ord_uses_imm);

   /* 11. vkCmdCopyImageToBuffer into sparse residency emits memory flush on
    *     soft-fault unmapped chips. */
   begin_cb();
   const VkBufferImageCopy img_region = {
      .bufferOffset = 0,
      .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
      .imageExtent = {16, 16, 1},
   };
   PROC(CmdCopyImageToBuffer)(cb, src_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                              sparse_none, 1, &img_region);
   {
      VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
      struct hk_cs *cs = cmd->current_cs.cs;
      const bool ok =
         cs && cs->stats.cmds > 0 &&
         (!unmapped || cs->g18_dispatch_sealed ||
          cs->memory_flush_end == cs->current);
      end_cb("copyImageToBuffer -> sparse residency flushes memory when unmapped",
             ok);
   }

   /* 12. vkCmdCopyQueryPoolResults into sparse residency emits memory flush on
    *     soft-fault unmapped chips. */
   begin_cb();
   PROC(CmdResetQueryPool)(cb, qpool, 0, 4);
   PROC(CmdCopyQueryPoolResults)(cb, qpool, 0, 4, sparse_none, 0, 8,
                                 VK_QUERY_RESULT_64_BIT |
                                    VK_QUERY_RESULT_WAIT_BIT);
   {
      VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
      struct hk_cs *cs = cmd->current_cs.cs;
      const bool ok =
         cs && cs->stats.cmds > 0 &&
         (!unmapped || cs->g18_dispatch_sealed ||
          cs->memory_flush_end == cs->current);
      end_cb("copyQueryPoolResults -> sparse residency flushes memory when unmapped",
             ok);
   }

   /* 13. Single-VA sparse residency fast path (#4512) stays intact. */
   if (single_va) {
      const bool ok = p_atomic_read(&dev->alias_live) == 0;
      printf("%s single-VA sparse residency keeps alias_live == 0\n",
             ok ? "ok  " : "FAIL");
      failed |= !ok;
   }

   PROC(DestroyQueryPool)(device, qpool, NULL);
   PROC(DestroyPipeline)(device, pipeline, NULL);
   PROC(DestroyPipelineLayout)(device, layout, NULL);
   PROC(DestroyDescriptorPool)(device, set_pool, NULL);
   PROC(DestroyDescriptorSetLayout)(device, set_layout, NULL);
   PROC(DestroyImage)(device, src_img, NULL);
   PROC(DestroyBuffer)(device, sparse_src, NULL);
   PROC(DestroyBuffer)(device, sparse_partial, NULL);
   PROC(DestroyBuffer)(device, sparse_none, NULL);
   PROC(DestroyBuffer)(device, sparse_1024, NULL);
   PROC(DestroyBuffer)(device, ordinary_dst, NULL);
   PROC(DestroyBuffer)(device, input_buf, NULL);
   for (unsigned i = 0; i < nr_memory; ++i)
      PROC(FreeMemory)(device, memory[i], NULL);
   PROC(DestroyCommandPool)(device, pool, NULL);
   IPROC(DestroyDevice)(device, NULL);
   IPROC(DestroyInstance)(instance, NULL);
   return failed;
}
