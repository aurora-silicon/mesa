/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * Drives the heap mapping and command recording DDIs of a write-watched
 * WRITE_COMBINE heap against a fake allocation and a fake GPU: whatever the
 * GPU writes while the heap stays mapped must be there after the next Map.
 *
 * Links the driver's own objects; the fake GPU implements the few Vulkan
 * commands they record, and runs them when the test submits.
 */

#undef NDEBUG
#include "aurora_d3d12.h"
#include "hk_cmd_buffer.h"
#include "vk_drm_syncobj.h"

#include <stdio.h>

#define HEAP_SIZE   (1024u * 1024u)
#define RES_OFFSET  (128u * 1024u)
#define RES_SIZE    (512u * 1024u)
#define HEAP_VA     UINT64_C(0x1000000000)
#define SRC_VA      UINT64_C(0x2000000000)

static const char *test_name;
static unsigned failures;

#define CHECK(cond)                                                            \
   do {                                                                        \
      if (!(cond)) {                                                           \
         printf("FAIL %s: line %d: %s\n", test_name, __LINE__, #cond);         \
         failures++;                                                           \
      }                                                                        \
   } while (0)

/* =========================================================================
 * Driver parts these tests do not reach
 * ========================================================================= */
void aurora_d3d12_log(const char *fmt, ...) { (void)fmt; }

VkPipeline
aurora_d3d12_pso_get_pipeline(struct aurora_d3d12_pso *pso, VkFormat dsv,
                              uint32_t view_mask, int single_vi)
{
   (void)pso; (void)dsv; (void)view_mask; (void)single_vi;
   abort();
}

void aurora_d3d12_queue_sync_pending(struct aurora_d3d12_queue *q) { (void)q; }

void
aurora_d3d12_video_probe_live_caps(bool *avd_ready, uint32_t *avd_caps,
                                   bool *ave_ready, uint32_t *ave_caps)
{
   *avd_ready = *ave_ready = false;
   *avd_caps = *ave_caps = 0;
}

void
aurora_d3d12_rt_dispatch_rays(struct aurora_d3d12_cmdlist *cmd,
                              const D3D12DDIARG_DISPATCH_RAYS_0054 *args)
{
   (void)cmd; (void)args;
   abort();
}

void
aurora_d3d12_rt_execute_indirect(struct aurora_d3d12_cmdlist *cmd,
                                 uint64_t args_va, uint32_t max_count,
                                 uint32_t stride, bool has_count_buffer)
{
   (void)cmd; (void)args_va; (void)max_count; (void)stride;
   (void)has_count_buffer;
   abort();
}

void
aurora_d3d12_rt_set_pso1(struct aurora_d3d12_cmdlist *cmd,
                         struct aurora_d3d12_state_object *so)
{
   (void)cmd; (void)so;
}

void aurora_d3d12_rt_pipeline_fill_device_0054(D3D12DDI_DEVICE_FUNCS_CORE_0054 *f) { (void)f; }
void aurora_d3d12_rt_pipeline_fill_device_0075(D3D12DDI_DEVICE_FUNCS_CORE_0075 *f) { (void)f; }
void aurora_d3d12_rt_pipeline_fill_device_0088(D3D12DDI_DEVICE_FUNCS_CORE_0088 *f) { (void)f; }
void aurora_d3d12_rt_pipeline_fill_cmdlist_0054(D3D12DDI_COMMAND_LIST_FUNCS_3D_0054 *f) { (void)f; }
void aurora_d3d12_rt_pipeline_fill_cmdlist_0074(D3D12DDI_COMMAND_LIST_FUNCS_3D_0074 *f) { (void)f; }
void aurora_d3d12_rt_pipeline_fill_cmdlist_0094(D3D12DDI_COMMAND_LIST_FUNCS_3D_0094 *f) { (void)f; }

bool
hk_CmdDrawIndirectStateAURORA(VkCommandBuffer cmd,
                              const struct hk_indirect_state_info *info,
                              uint32_t *fail_line_out)
{
   (void)cmd; (void)info; (void)fail_line_out;
   abort();
}

void
vk_drm_syncobj_finish(struct vk_device *device, struct vk_sync *sync)
{
   (void)device; (void)sync;
   abort();
}

void
agx_d3dkmt_bo_set_ambient_cpu_read(struct agx_device *dev, struct agx_bo *bo,
                                   bool enable, bool mark_dirty_once)
{
   (void)dev; (void)bo; (void)enable; (void)mark_dirty_once;
}

void
agx_d3dkmt_bo_set_conservative_write(struct agx_device *dev, struct agx_bo *bo,
                                     bool enable)
{
   (void)dev; (void)bo; (void)enable;
}

/* =========================================================================
 * Fake allocation and fake GPU
 * ========================================================================= */
static struct {
   struct aurora_d3d12_device *dev;
   struct aurora_d3d12_cmdlist *cmd;
   struct aurora_d3d12_heap heap, src_heap, image_heap;
   struct aurora_d3d12_resource res, src, image;
   struct agx_device *agx;
   struct agx_bo bo;
   struct agx_va va;
   uint8_t *alloc;     /* What the GPU sees (or CPU-cached wc_ptr on WB test) */
   uint8_t *src_alloc;
   uint8_t *wb_ram;    /* Backing RAM for write-back cache-line model test */
   uint8_t *wb_snap;   /* Last clean snapshot of w.alloc for 64B DC CIVAC */
   uint64_t wb_watch_off;
   uint32_t wb_watch_expected_pre;
   bool wb_watch_active;
   bool wb_pre_invalidate_seen;
   int locks;
   uint64_t marked_lo, marked_hi; /* Bytes reported to the KMD as CPU writes */
} w;

/* Commands wait here until submit(). */
static struct {
   uint8_t *dst;
   const uint8_t *src; /* NULL: fill with `value` */
   uint64_t size;
   uint8_t value;
} gpu_ops[4096];
static unsigned num_gpu_ops;
static uint8_t gpu_pattern;

static void
gpu_op(uint8_t *dst, const uint8_t *src, uint64_t size)
{
   assert(num_gpu_ops < ARRAY_SIZE(gpu_ops));
   assert(dst >= w.alloc && dst + size <= w.alloc + HEAP_SIZE);
   gpu_pattern = gpu_pattern == 0xff ? 1 : gpu_pattern + 1;
   gpu_ops[num_gpu_ops].dst = dst;
   gpu_ops[num_gpu_ops].src = src;
   gpu_ops[num_gpu_ops].size = size;
   gpu_ops[num_gpu_ops++].value = gpu_pattern;
}

static uint8_t *
va_to_cpu(uint64_t va)
{
   assert(va >= HEAP_VA && va < HEAP_VA + HEAP_SIZE);
   return w.alloc + (va - HEAP_VA);
}

/* A fake VkBuffer is the address of its memory. */
static uint8_t *
buf_to_cpu(VkBuffer buffer)
{
   return (uint8_t *)(uintptr_t)buffer;
}

static VKAPI_ATTR void VKAPI_CALL
fake_CmdCopyBuffer(VkCommandBuffer cmd, VkBuffer src, VkBuffer dst,
                   uint32_t n, const VkBufferCopy *r)
{
   for (uint32_t i = 0; i < n; i++)
      gpu_op(buf_to_cpu(dst) + r[i].dstOffset, buf_to_cpu(src) + r[i].srcOffset,
             r[i].size);
}

static VKAPI_ATTR void VKAPI_CALL
fake_CmdFillBuffer(VkCommandBuffer cmd, VkBuffer dst, VkDeviceSize off,
                   VkDeviceSize size, uint32_t data)
{
   gpu_op(buf_to_cpu(dst) + off, NULL, size);
}

static VKAPI_ATTR void VKAPI_CALL
fake_CmdCopyQueryPoolResults(VkCommandBuffer cmd, VkQueryPool pool,
                             uint32_t first, uint32_t count, VkBuffer dst,
                             VkDeviceSize off, VkDeviceSize stride,
                             VkQueryResultFlags flags)
{
   for (uint32_t i = 0; i < count; i++)
      gpu_op(buf_to_cpu(dst) + off + i * stride, NULL, sizeof(uint64_t));
}

static VKAPI_ATTR void VKAPI_CALL
fake_CmdCopyImageToBuffer(VkCommandBuffer cmd, VkImage src,
                          VkImageLayout layout, VkBuffer dst, uint32_t n,
                          const VkBufferImageCopy *r)
{
   for (uint32_t i = 0; i < n; i++) {
      const uint64_t row = r[i].bufferRowLength * 4u;
      const uint64_t slice = row * r[i].bufferImageHeight;
      for (uint32_t z = 0; z < r[i].imageExtent.depth; z++) {
         for (uint32_t y = 0; y < r[i].imageExtent.height; y++)
            gpu_op(buf_to_cpu(dst) + r[i].bufferOffset + z * slice + y * row,
                   NULL, r[i].imageExtent.width * 4u);
      }
   }
}

static VKAPI_ATTR void VKAPI_CALL
fake_CmdPipelineBarrier(VkCommandBuffer cmd, VkPipelineStageFlags src,
                        VkPipelineStageFlags dst, VkDependencyFlags flags,
                        uint32_t nm, const VkMemoryBarrier *m, uint32_t nb,
                        const VkBufferMemoryBarrier *b, uint32_t ni,
                        const VkImageMemoryBarrier *im)
{
}

static VKAPI_ATTR void VKAPI_CALL
fake_CmdPipelineBarrier2(VkCommandBuffer cmd, const VkDependencyInfo *dep)
{
}

static VKAPI_ATTR void VKAPI_CALL
fake_UpdateDescriptorSets(VkDevice dev, uint32_t nw,
                          const VkWriteDescriptorSet *writes, uint32_t nc,
                          const VkCopyDescriptorSet *copies)
{
}

#define FAKE_AS_SIZE      9000u
#define FAKE_SCRATCH_SIZE 21000u

static VKAPI_ATTR void VKAPI_CALL
fake_GetAccelerationStructureBuildSizesKHR(
   VkDevice dev, VkAccelerationStructureBuildTypeKHR type,
   const VkAccelerationStructureBuildGeometryInfoKHR *info,
   const uint32_t *max, VkAccelerationStructureBuildSizesInfoKHR *sizes)
{
   sizes->accelerationStructureSize = FAKE_AS_SIZE;
   sizes->buildScratchSize = FAKE_SCRATCH_SIZE;
   sizes->updateScratchSize = 64;
}

static VKAPI_ATTR VkResult VKAPI_CALL
fake_CreateAccelerationStructureKHR(
   VkDevice dev, const VkAccelerationStructureCreateInfoKHR *ci,
   const VkAllocationCallbacks *cb, VkAccelerationStructureKHR *out)
{
   *out = (VkAccelerationStructureKHR)(uintptr_t)(buf_to_cpu(ci->buffer) +
                                                  ci->offset);
   return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL
fake_DestroyAccelerationStructureKHR(VkDevice dev, VkAccelerationStructureKHR as,
                                     const VkAllocationCallbacks *cb)
{
}

static VKAPI_ATTR void VKAPI_CALL
fake_CmdBuildAccelerationStructuresKHR(
   VkCommandBuffer cmd, uint32_t n,
   const VkAccelerationStructureBuildGeometryInfoKHR *info,
   const VkAccelerationStructureBuildRangeInfoKHR *const *ranges)
{
   for (uint32_t i = 0; i < n; i++) {
      gpu_op((uint8_t *)(uintptr_t)info[i].dstAccelerationStructure, NULL,
             FAKE_AS_SIZE);
      gpu_op(va_to_cpu(info[i].scratchData.deviceAddress), NULL,
             FAKE_SCRATCH_SIZE);
   }
}

static VKAPI_ATTR void VKAPI_CALL
fake_CmdCopyAccelerationStructureToMemoryKHR(
   VkCommandBuffer cmd, const VkCopyAccelerationStructureToMemoryInfoKHR *info)
{
   gpu_op(va_to_cpu(info->dst.deviceAddress), NULL, FAKE_AS_SIZE + 64);
}

static VKAPI_ATTR VkResult VKAPI_CALL
fake_CreateQueryPool(VkDevice dev, const VkQueryPoolCreateInfo *ci,
                     const VkAllocationCallbacks *cb, VkQueryPool *out)
{
   *out = (VkQueryPool)(uintptr_t)1;
   return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL
fake_DestroyQueryPool(VkDevice dev, VkQueryPool pool,
                      const VkAllocationCallbacks *cb)
{
}

static VKAPI_ATTR void VKAPI_CALL
fake_CmdResetQueryPool(VkCommandBuffer cmd, VkQueryPool pool, uint32_t first,
                       uint32_t count)
{
}

static VKAPI_ATTR void VKAPI_CALL
fake_CmdWriteAccelerationStructuresPropertiesKHR(
   VkCommandBuffer cmd, uint32_t n, const VkAccelerationStructureKHR *as,
   VkQueryType type, VkQueryPool pool, uint32_t first)
{
}

static uint64_t fake_semaphore_value;

static VKAPI_ATTR VkResult VKAPI_CALL
fake_GetSemaphoreCounterValue(VkDevice dev, VkSemaphore sem, uint64_t *value)
{
   *value = fake_semaphore_value;
   return VK_SUCCESS;
}

static const struct vk_device_dispatch_table fake_vkt = {
   .CmdCopyBuffer = fake_CmdCopyBuffer,
   .CmdFillBuffer = fake_CmdFillBuffer,
   .CmdCopyQueryPoolResults = fake_CmdCopyQueryPoolResults,
   .CmdCopyImageToBuffer = fake_CmdCopyImageToBuffer,
   .CmdPipelineBarrier = fake_CmdPipelineBarrier,
   .CmdPipelineBarrier2 = fake_CmdPipelineBarrier2,
   .UpdateDescriptorSets = fake_UpdateDescriptorSets,
   .GetAccelerationStructureBuildSizesKHR =
      fake_GetAccelerationStructureBuildSizesKHR,
   .CreateAccelerationStructureKHR = fake_CreateAccelerationStructureKHR,
   .DestroyAccelerationStructureKHR = fake_DestroyAccelerationStructureKHR,
   .CmdBuildAccelerationStructuresKHR = fake_CmdBuildAccelerationStructuresKHR,
   .CmdCopyAccelerationStructureToMemoryKHR =
      fake_CmdCopyAccelerationStructureToMemoryKHR,
   .CreateQueryPool = fake_CreateQueryPool,
   .DestroyQueryPool = fake_DestroyQueryPool,
   .CmdResetQueryPool = fake_CmdResetQueryPool,
   .CmdWriteAccelerationStructuresPropertiesKHR =
      fake_CmdWriteAccelerationStructuresPropertiesKHR,
   .GetSemaphoreCounterValue = fake_GetSemaphoreCounterValue,
};

static HRESULT APIENTRY CALLBACK
fake_Lock2(HANDLE dev, D3DDDICB_LOCK2 *args)
{
   assert(args->hAllocation == w.heap.km_alloc);
   args->pData = w.alloc;
   w.locks++;
   return S_OK;
}

static HRESULT APIENTRY CALLBACK
fake_Unlock2(HANDLE dev, CONST D3DDDICB_UNLOCK2 *args)
{
   assert(args->hAllocation == w.heap.km_alloc && w.locks > 0);
   w.locks--;
   return S_OK;
}

static void
wb_clean_and_invalidate(uint64_t off, uint64_t len)
{
   /* Model ARM64 DC CIVAC at 64-byte cache-line granularity: dirty CPU lines
    * (where w.alloc diverged from w.wb_snap) write their full 64-byte line
    * back to w.wb_ram, while clean lines are discarded and reload from
    * w.wb_ram. */
   const uint64_t start = off & ~UINT64_C(63);
   uint64_t end = (off + len + 63u) & ~UINT64_C(63);
   if (end > HEAP_SIZE)
      end = HEAP_SIZE;
   for (uint64_t l = start; l < end; l += 64u) {
      if (memcmp(w.alloc + l, w.wb_snap + l, 64u) != 0)
         memcpy(w.wb_ram + l, w.alloc + l, 64u);
      else
         memcpy(w.alloc + l, w.wb_ram + l, 64u);
      memcpy(w.wb_snap + l, w.alloc + l, 64u);
   }
}

static HRESULT APIENTRY CALLBACK
fake_InvalidateCache(HANDLE dev, CONST D3DDDICB_INVALIDATECACHE *args)
{
   assert(args->hAllocation == w.heap.km_alloc);
   if (w.wb_ram && w.wb_snap && args->Offset < HEAP_SIZE) {
      const uint64_t off = (uint64_t)args->Offset;
      uint64_t len = (uint64_t)args->Length;
      if (len > HEAP_SIZE - off)
         len = HEAP_SIZE - off;
      if (w.wb_watch_active &&
          w.wb_watch_off >= off && w.wb_watch_off + 4u <= off + len) {
         uint32_t cur = 0;
         memcpy(&cur, w.alloc + w.wb_watch_off, sizeof(cur));
         /* InvalidateCache must run BEFORE aurora_ww_push_words() stores the
          * CPU word into the cached line. */
         CHECK(cur == w.wb_watch_expected_pre);
         w.wb_pre_invalidate_seen = true;
         w.wb_watch_active = false;
      }
      wb_clean_and_invalidate(off, len);
   }
   return S_OK;
}

static void
fake_mark_va_cpu_written(struct agx_device *dev, uint64_t va, uint64_t size,
                         uint64_t bo_va, uint64_t bo_end, bool explicit_sync,
                         bool is_writeback)
{
   (void)dev; (void)bo_va; (void)bo_end; (void)explicit_sync; (void)is_writeback;
   assert(va >= HEAP_VA && va + size <= HEAP_VA + HEAP_SIZE);
   w.marked_lo = MIN2(w.marked_lo, va - HEAP_VA);
   w.marked_hi = MAX2(w.marked_hi, va - HEAP_VA + size);
}

static void
clear_marked(void)
{
   w.marked_lo = UINT64_MAX;
   w.marked_hi = 0;
}

/* =========================================================================
 * The application's side
 * ========================================================================= */
static D3D12DDI_DEVICE_FUNCS_CORE_0088 ddi;
static D3D12DDI_COMMAND_LIST_FUNCS_3D_0094 cl;

static void
init_buffer(struct aurora_d3d12_resource *res, struct aurora_d3d12_heap *heap,
            uint8_t *mem, uint64_t heap_offset, uint64_t size, uint64_t va)
{
   res->dev = w.dev;
   res->heap = heap;
   res->desc.ResourceType = D3D12DDI_RT_BUFFER;
   res->desc.Width = size;
   res->heap_offset = heap_offset;
   res->size = size;
   res->gpu_va = va;
   res->is_buffer = true;
   res->vk_buffer = (VkBuffer)(uintptr_t)(mem + heap_offset);
   res->vk_buffer_size = size;
   res->next = w.dev->res_list;
   w.dev->res_list = res;
}

static void
setup(const char *name)
{
   test_name = name;
   memset(&w, 0, sizeof(w));
   num_gpu_ops = 0;
   clear_marked();
   w.alloc = calloc(1, HEAP_SIZE);
   w.src_alloc = malloc(HEAP_SIZE);
   w.dev = calloc(1, sizeof(*w.dev));
   w.cmd = calloc(1, sizeof(*w.cmd));
   w.agx = calloc(1, sizeof(*w.agx));
   assert(w.alloc && w.src_alloc && w.dev && w.cmd && w.agx);
   for (uint32_t i = 0; i < HEAP_SIZE; i++)
      w.src_alloc[i] = (uint8_t)(i % 251u + 1u);

   w.dev->vkt = &fake_vkt;
   w.dev->hk_ready = true;
   w.dev->hk_using_rt_bridge = true;
   w.dev->res_va_overflow = true; /* Look resources up in res_list */
   w.dev->vk_caps.ext_accel_struct = true;
   w.dev->kt_callbacks.pfnLock2Cb = fake_Lock2;
   w.dev->kt_callbacks.pfnUnlock2Cb = fake_Unlock2;
   w.dev->kt_callbacks.pfnInvalidateCacheCb = fake_InvalidateCache;
   w.cmd->dev = w.dev;
   w.cmd->vk_cmd = (VkCommandBuffer)(uintptr_t)1;

   w.agx->ops.mark_va_cpu_written = fake_mark_va_cpu_written;
   w.va.addr = HEAP_VA;
   w.va.size_B = HEAP_SIZE;
   w.bo.dev = w.agx;
   w.bo.size = HEAP_SIZE;
   w.bo.va = &w.va;

   /* As alloc_heap_backing() leaves a private WRITE_COMBINE heap. */
   w.heap.dev = w.dev;
   w.heap.km_alloc = 1;
   w.heap.size = HEAP_SIZE;
   w.heap.gpu_va = HEAP_VA;
   w.heap.agx_bo = &w.bo;
   w.heap.use_write_watch = true;
   w.heap.desc.CPUPageProperty = D3D12DDI_CPU_PAGE_PROPERTY_WRITE_COMBINE;
   w.src_heap.dev = w.dev;
   w.src_heap.size = HEAP_SIZE;
   init_buffer(&w.res, &w.heap, w.alloc, RES_OFFSET, RES_SIZE,
               HEAP_VA + RES_OFFSET);
   init_buffer(&w.src, &w.src_heap, w.src_alloc, 0, HEAP_SIZE, SRC_VA);
}

static void
teardown(void)
{
   D3D12DDI_HDEVICE dev = { w.dev };
   D3D12DDI_HHEAP heap = { &w.heap };
   D3D12DDI_HRESOURCE none = { NULL };
   aurora_d3d12_destroy_all_accel_structs(w.dev);
   ddi.pfnDestroyHeapAndResource(dev, heap, none);
   CHECK(w.locks == 0);
   CHECK(w.heap.ww_ptr == NULL && w.heap.cpu_ptr == NULL);
   free(w.agx);
   free(w.cmd);
   free(w.dev);
   free(w.src_alloc);
   free(w.wb_snap);
   free(w.wb_ram);
   free(w.alloc);
}

/* ID3D12Resource::Map of `res`. The DDI has no read range. */
static volatile uint8_t *
map(void)
{
   void *p = NULL;
   HRESULT hr = ddi.pfnMapHeap((D3D12DDI_HDEVICE){ w.dev },
                               (D3D12DDI_HHEAP){ &w.heap }, &p);
   assert(SUCCEEDED(hr) && p);
   return (uint8_t *)p + RES_OFFSET;
}

static void
unmap(void)
{
   ddi.pfnUnmapHeap((D3D12DDI_HDEVICE){ w.dev }, (D3D12DDI_HHEAP){ &w.heap });
}

static uint32_t
read32(const volatile uint8_t *p)
{
   return *(const volatile uint32_t *)p;
}

static void
write32(volatile uint8_t *p, uint32_t value)
{
   *(volatile uint32_t *)p = value;
}

/* ExecuteCommandLists, then wait for the fence. */
static void
submit(void)
{
   aurora_d3d12_flush_ww_heaps(w.dev);
   aurora_d3d12_flush_deferred_descriptors(w.cmd);
   for (unsigned i = 0; i < num_gpu_ops; i++) {
      if (gpu_ops[i].src)
         memcpy(gpu_ops[i].dst, gpu_ops[i].src, gpu_ops[i].size);
      else
         memset(gpu_ops[i].dst, gpu_ops[i].value, gpu_ops[i].size);
   }
   num_gpu_ops = 0;
}

static void
copy_from_src(uint64_t dst_off, uint64_t src_off, uint64_t size)
{
   D3D12DDIARG_BUFFER_PLACEMENT dst = { 0 }, src = { 0 };
   dst.BaseAddress.UMD.hResource.pDrvPrivate = &w.res;
   dst.BaseAddress.UMD.Offset = dst_off;
   src.BaseAddress.UMD.hResource.pDrvPrivate = &w.src;
   src.BaseAddress.UMD.Offset = src_off;
   cl.pfnCopyBufferRegion((D3D12DDI_HCOMMANDLIST){ w.cmd }, dst, src, size);
}

/* =========================================================================
 * Tests
 * ========================================================================= */

/* mesa#3694, step by step. */
static void
test_issue_3694(void)
{
   setup("issue 3694");
   const uint32_t nonzero = read32(w.src_alloc + 16);
   CHECK(nonzero != 0);

   volatile uint8_t *persistent = map();
   write32(persistent, 0);
   copy_from_src(0, 16, 4);
   submit();
   CHECK(read32(w.alloc + RES_OFFSET) == nonzero); /* The GPU did its part */

   volatile uint8_t *nested = map(); /* Read range [0, 4) */
   CHECK(nested == persistent);
   CHECK(read32(nested) == nonzero);
   CHECK(read32(persistent) == nonzero);

   unmap();
   CHECK(w.heap.cpu_ptr != NULL && w.heap.map_count == 1);
   CHECK(read32(persistent) == nonzero);
   unmap();
   CHECK(w.heap.cpu_ptr == NULL && w.heap.map_count == 0);
   CHECK(w.heap.ww_ptr == NULL && w.locks == 0);
   CHECK(read32(w.alloc + RES_OFFSET) == nonzero);

   /* From now on the heap maps the allocation itself. */
   volatile uint8_t *direct = map();
   CHECK(direct == w.alloc + RES_OFFSET && read32(direct) == nonzero);
   unmap();
   teardown();
}

/* The heap stays mapped for many frames and both sides keep writing. */
static void
test_frames(void)
{
   setup("frames");
   volatile uint8_t *p = map();
   for (uint32_t frame = 0; frame < 8; frame++) {
      write32(p, 0);
      write32(p + 256, 0xa0000000 | frame); /* CPU data in the same page */
      write32(p + 65536, 0xb0000000 | frame);
      copy_from_src(0, frame * 4, 4);
      submit();
      CHECK(read32(w.alloc + RES_OFFSET + 256) == (0xa0000000 | frame));
      CHECK(read32(w.alloc + RES_OFFSET + 65536) == (0xb0000000 | frame));

      /* Written after the submit, so only the shadow has it. */
      write32(p + 512, 0xc0000000 | frame);
      clear_marked();
      volatile uint8_t *q = map();
      CHECK(q == p);
      CHECK(read32(q) == read32(w.src_alloc + frame * 4));
      CHECK(read32(q + 256) == (0xa0000000 | frame));
      CHECK(read32(q + 512) == (0xc0000000 | frame));
      unmap();

      /* That write still reaches the GPU, and the KMD hears about it. */
      submit();
      CHECK(read32(w.alloc + RES_OFFSET + 512) == (0xc0000000 | frame));
      CHECK(w.marked_lo <= RES_OFFSET + 512 && w.marked_hi >= RES_OFFSET + 516);
   }
   unmap();
   teardown();
}

/* A nested Map must not leave its own copy behind for a later submit. */
static void
test_map_does_not_undo_newer_gpu_writes(void)
{
   setup("newer GPU writes");
   volatile uint8_t *p = map();
   copy_from_src(0, 0, 4);
   submit();
   map();
   copy_from_src(0, 100, 4);
   submit();
   submit();
   CHECK(read32(w.alloc + RES_OFFSET) == read32(w.src_alloc + 100));
   map();
   CHECK(read32(p) == read32(w.src_alloc + 100));
   unmap();
   unmap();
   unmap();
   CHECK(read32(w.alloc + RES_OFFSET) == read32(w.src_alloc + 100));
   teardown();
}

/* The CPU stores the value the shadow still holds, and something in the heap is
 * mapped before the submit. */
static void
test_reset_survives_map(void)
{
   setup("reset, then Map");
   volatile uint8_t *p = map();
   write32(p, 0);
   copy_from_src(0, 0, 4);
   submit();
   write32(p, 0);
   map();
   CHECK(read32(p) == 0);
   submit();
   CHECK(read32(w.alloc + RES_OFFSET) == 0);
   unmap();
   unmap();
   CHECK(read32(w.alloc + RES_OFFSET) == 0);
   teardown();
}

/* A submit uploads CPU data without undoing GPU writes in the same page. */
static void
test_submit_keeps_gpu_data_in_page(void)
{
   setup("GPU and CPU data in one page");
   volatile uint8_t *p = map();
   write32(p, 0);
   for (uint32_t frame = 0; frame < 4; frame++) {
      const uint32_t gpu_value = read32(w.src_alloc + 100 * frame);
      copy_from_src(0, 100 * frame, 4);
      submit();
      write32(p + 256, 0xd0000000 | frame);
      submit();
      CHECK(read32(w.alloc + RES_OFFSET) == gpu_value);
      CHECK(read32(w.alloc + RES_OFFSET + 256) == (0xd0000000 | frame));
      if (frame & 1)
         continue;
      map();
      CHECK(read32(p) == gpu_value);
      CHECK(read32(p + 256) == (0xd0000000 | frame));
      unmap();
   }
   unmap();
   CHECK(read32(w.alloc + RES_OFFSET) == read32(w.src_alloc + 300));
   teardown();
}

/* Reading the allocation is slow: once a Map has seen everything the GPU did,
 * the next one waits for a submit before it looks again. */
static void
test_idle_map_does_not_read_back(void)
{
   setup("Map while idle");
   struct aurora_d3d12_retire_timeline *tl = &w.dev->retire_timelines[0];
   InitializeSRWLock(&tl->prep_lock);
   tl->sem = (VkSemaphore)(uintptr_t)1;
   w.dev->retire_timeline_count = 1;
   w.dev->vk_device = (VkDevice)(uintptr_t)1;

   uint8_t *gpu = w.alloc + RES_OFFSET;
   volatile uint8_t *p = map();
   copy_from_src(0, 0, 4);
   submit();

   /* In flight: the GPU may write at any time. */
   tl->submitted_seq = 1;
   fake_semaphore_value = 0;
   for (uint32_t i = 1; i < 3; i++) {
      write32(gpu, i);
      map();
      CHECK(read32(p) == i);
   }

   /* Finished, but another thread is about to submit. */
   fake_semaphore_value = 1;
   tl->active_prep_count = 1;
   for (uint32_t i = 3; i < 5; i++) {
      write32(gpu, i);
      map();
      CHECK(read32(p) == i);
   }

   /* Idle: the first Map still has to look. */
   tl->active_prep_count = 0;
   write32(gpu, 5);
   map();
   CHECK(read32(p) == 5);
   write32(gpu, 6);
   map();
   CHECK(read32(p) == 5);

   /* Pages the driver first hears of now may hold older GPU writes. */
   write32(gpu + 8192, 8);
   copy_from_src(8192 + 64, 0, 4);
   map();
   CHECK(read32(p + 8192) == 8);

   /* A Map that does not look leaves CPU writes to the submit. */
   write32(p + 4, 7);
   map();
   submit();
   CHECK(read32(gpu + 4) == 7);
   map();
   CHECK(read32(p) == 6);
   while (w.heap.map_count)
      unmap();
   teardown();
}

/* Upload heaps the GPU only reads keep their write watch. */
static void
test_upload_heap(void)
{
   setup("upload heap");
   volatile uint8_t *p = map();
   write32(p + 100, 1234);
   map();
   CHECK(w.heap.use_write_watch && !w.heap.ww_demoted);
   CHECK(read32(p + 100) == 1234);
   unmap();
   submit();
   CHECK(read32(w.alloc + RES_OFFSET + 100) == 1234);
   write32(p + 100, 4321);
   unmap();
   CHECK(read32(w.alloc + RES_OFFSET + 100) == 4321);
   CHECK(map() == p);
   CHECK(read32(p + 100) == 4321);
   unmap();
   teardown();
}

static void
test_gpu_write_before_map(void)
{
   setup("GPU write before Map");
   copy_from_src(8, 0, 4);
   submit();
   volatile uint8_t *p = map();
   CHECK(p == w.alloc + RES_OFFSET);
   CHECK(read32(p + 8) == read32(w.src_alloc));
   unmap();
   teardown();
}

/* While recording, the driver reads what the application wrote last, even if
 * the value is the one the shadow already had. */
static void
test_driver_reads_do_not_pull(void)
{
   setup("driver reads");
   volatile uint8_t *p = map();
   write32(p, 0);
   copy_from_src(0, 0, 4);
   submit();
   write32(p, 0);
   const uint8_t *r = aurora_d3d12_resource_map_cpu(w.dev, &w.res);
   CHECK(r && read32(r) == 0);
   aurora_d3d12_resource_unmap_cpu(w.dev, &w.res);
   submit();
   CHECK(read32(w.alloc + RES_OFFSET) == 0);
   unmap();
   teardown();
}

static void
test_destroy_while_mapped(void)
{
   setup("destroy while mapped");
   map();
   copy_from_src(0, 0, 70000);
   submit();
   map();
   teardown();
}

/* On AURORA_AGXW_ALLOC_WRITEBACK heaps, wc_ptr is CPU-cached memory. Verify
 * that tracked dirty pages are invalidated BEFORE aurora_ww_push_words() stores
 * CPU updates into wc_ptr on submit, nested Map, and UnmapHeap, so a GPU write
 * to word A and a CPU write to word B in the same 64-byte cache line both
 * survive. */
static void
test_writeback_cacheline_pre_invalidate(void)
{
   setup("write-back cache-line pre-invalidate");
   w.heap.kmd_flags |= AURORA_AGXW_ALLOC_WRITEBACK;
   w.wb_ram = calloc(1, HEAP_SIZE);
   w.wb_snap = calloc(1, HEAP_SIZE);
   assert(w.wb_ram && w.wb_snap);

   volatile uint8_t *p = map();
   write32(p + 0, 0x11111111u);
   write32(p + 4, 0x22222222u);
   /* Track page 0 of res as GPU-writable and sync initial values to wb_ram. */
   copy_from_src(0, 0, 4);
   submit();
   memcpy(w.wb_ram, w.alloc, HEAP_SIZE);
   memcpy(w.wb_snap, w.alloc, HEAP_SIZE);
   /* Nested Map pulls page 0 into CPU cache (w.alloc holds clean cached copy). */
   map();
   const uint32_t init_a = read32(p + 0);
   CHECK(read32(p + 4) == 0x22222222u);

   /* 1. Submit path: GPU writes word A to RAM (stale init_a remains in w.alloc),
    *    CPU writes word B (same 64B cache line, +4) to ww_ptr, then submits. */
   const uint32_t gpu_a1 = 0xaaaa1111u;
   const uint32_t cpu_b1 = 0xbbbb1111u;
   memcpy(w.wb_ram + RES_OFFSET + 0, &gpu_a1, 4);
   CHECK(read32(w.alloc + RES_OFFSET + 0) == init_a);
   write32(p + 4, cpu_b1);
   w.wb_watch_off = RES_OFFSET + 4;
   w.wb_watch_expected_pre = 0x22222222u;
   w.wb_watch_active = true;
   w.wb_pre_invalidate_seen = false;
   aurora_d3d12_flush_ww_heaps(w.dev);
   CHECK(w.wb_pre_invalidate_seen);
   /* Simulate KMD EL1 DC CVAC cleaning dirty CPU lines to RAM on submit. */
   wb_clean_and_invalidate(RES_OFFSET, AURORA_WW_PAGE);
   CHECK(read32(w.wb_ram + RES_OFFSET + 0) == gpu_a1);
   CHECK(read32(w.wb_ram + RES_OFFSET + 4) == cpu_b1);

   /* 2. Nested Map path: GPU writes word A in RAM, CPU writes word B in the
    *    same 64B cache line, then calls nested Map. */
   const uint32_t gpu_a2 = 0xaaaa2222u;
   const uint32_t cpu_b2 = 0xbbbb2222u;
   memcpy(w.wb_ram + RES_OFFSET + 0, &gpu_a2, 4);
   CHECK(read32(w.alloc + RES_OFFSET + 0) == gpu_a1);
   write32(p + 4, cpu_b2);
   w.wb_watch_off = RES_OFFSET + 4;
   w.wb_watch_expected_pre = cpu_b1;
   w.wb_watch_active = true;
   w.wb_pre_invalidate_seen = false;
   map();
   CHECK(w.wb_pre_invalidate_seen);
   CHECK(read32(p + 0) == gpu_a2);
   CHECK(read32(p + 4) == cpu_b2);
   CHECK(read32(w.wb_ram + RES_OFFSET + 0) == gpu_a2);
   CHECK(read32(w.wb_ram + RES_OFFSET + 4) == cpu_b2);

   /* 3. UnmapHeap path: GPU writes word A in RAM, CPU writes word B in the
    *    same 64B cache line, then performs final UnmapHeap. */
   const uint32_t gpu_a3 = 0xaaaa3333u;
   const uint32_t cpu_b3 = 0xbbbb3333u;
   memcpy(w.wb_ram + RES_OFFSET + 0, &gpu_a3, 4);
   CHECK(read32(w.alloc + RES_OFFSET + 0) == gpu_a2);
   write32(p + 4, cpu_b3);
   w.wb_watch_off = RES_OFFSET + 4;
   w.wb_watch_expected_pre = cpu_b2;
   w.wb_watch_active = true;
   w.wb_pre_invalidate_seen = false;
   unmap();
   unmap();
   unmap();
   CHECK(w.wb_pre_invalidate_seen);
   wb_clean_and_invalidate(RES_OFFSET, AURORA_WW_PAGE);
   CHECK(read32(w.wb_ram + RES_OFFSET + 0) == gpu_a3);
   CHECK(read32(w.wb_ram + RES_OFFSET + 4) == cpu_b3);
   teardown();
}

/* Every kind of GPU write. Each records its commands; the whole allocation
 * must then be visible through the mapping, so a write whose range is reported
 * too small, or not at all, shows up as a difference. */
static void
write_copy_buffer(void)
{
   copy_from_src(12345, 77, 9001);
}

static void
write_resource_copy(void)
{
   w.src.desc.Width = 70001;
   cl.pfnResourceCopy((D3D12DDI_HCOMMANDLIST){ w.cmd },
                      (D3D12DDI_HRESOURCE){ &w.res },
                      (D3D12DDI_HRESOURCE){ &w.src });
}

static void
write_buffer_immediate(void)
{
   const D3D12DDI_WRITEBUFFERIMMEDIATE_PARAMETER_0032 params[] = {
      { w.res.gpu_va + 4, 1 },
      { w.res.gpu_va + 8192, 2 },
      { w.res.gpu_va + RES_SIZE - 4, 3 },
   };
   cl.pfnWriteBufferImmediate((D3D12DDI_HCOMMANDLIST){ w.cmd },
                              ARRAY_SIZE(params), params, NULL);
}

static void
write_query_data(void)
{
   static struct aurora_d3d12_query_heap qh;
   qh.dev = w.dev;
   qh.count = 200;
   qh.vk_pool = (VkQueryPool)(uintptr_t)1;
   qh.vk_type = VK_QUERY_TYPE_PIPELINE_STATISTICS;
   cl.pfnResolveQueryData((D3D12DDI_HCOMMANDLIST){ w.cmd },
                          (D3D12DDI_HQUERYHEAP){ &qh },
                          D3D12DDI_QUERY_TYPE_PIPELINE_STATISTICS, 3, 150,
                          (D3D12DDI_HRESOURCE){ &w.res }, 4088);
}

static void
copy_image(UINT depth, UINT x, UINT y, UINT z)
{
   w.image.dev = w.dev;
   w.image.desc.ResourceType =
      depth > 1 ? D3D12DDI_RT_TEXTURE3D : D3D12DDI_RT_TEXTURE2D;
   w.image.desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
   w.image.desc.Width = 100;
   w.image.desc.Height = 60;
   w.image.desc.DepthOrArraySize = (UINT16)depth;
   w.image.desc.MipLevels = 1;
   w.image.vk_format = VK_FORMAT_R8G8B8A8_UNORM;
   w.image.vk_image = (VkImage)(uintptr_t)1;

   const D3D12DDIARG_PHYSICAL_SUBRESOURCE_PITCHED_LAYOUT pitched = {
      .Format = DXGI_FORMAT_R8G8B8A8_UNORM,
      .PhysicalWidth = 100,
      .PhysicalHeight = 60,
      .PhysicalDepth = depth,
      .Pitch = 512,
      .SlicePitch = 512 * 60,
   };
   D3D12DDIARG_BUFFER_PLACEMENT dst = { 0 }, src = { 0 };
   dst.BaseAddress.UMD.hResource.pDrvPrivate = &w.res;
   dst.BaseAddress.UMD.Offset = 65536;
   src.BaseAddress.UMD.hResource.pDrvPrivate = &w.image;
   const D3D12DDIARG_PLACED_RESOURCE dst_layout = {
      D3D12DDI_RL_PLACED_PHYSICAL_SUBRESOURCE_PITCHED, &pitched
   };
   const D3D12DDIARG_PLACED_RESOURCE src_layout = {
      D3D12DDI_RL_SELECT_SUBRESOURCE, NULL
   };
   cl.pfnCopyTextureRegion((D3D12DDI_HCOMMANDLIST){ w.cmd }, &dst, dst_layout,
                           x, y, z, &src, src_layout, NULL);
}

static void write_copy_texture(void) { copy_image(1, 0, 0, 0); }
static void write_copy_texture_offset(void) { copy_image(1, 3, 20, 0); }
static void write_copy_texture_3d(void) { copy_image(5, 0, 0, 1); }

/* The rest of the GPU's writes come from shaders, so play the shader. */
static void
write_uav_view(void)
{
   struct aurora_d3d12_descriptor slot;
   memset(&slot, 0, sizeof(slot));
   D3D12DDIARG_CREATE_UNORDERED_ACCESS_VIEW_0002 desc;
   memset(&desc, 0, sizeof(desc));
   desc.hDrvResource.pDrvPrivate = &w.res;
   desc.ResourceDimension = D3D12DDI_RD_BUFFER;
   desc.Buffer.FirstElement = 1000;
   desc.Buffer.NumElements = 3000;
   desc.Buffer.StructureByteStride = 20;
   desc.Buffer.hDrvCounterResource.pDrvPrivate = &w.res;
   desc.Buffer.CounterOffsetInBytes = 200 * 1024;
   ddi.pfnCreateUnorderedAccessView(
      (D3D12DDI_HDEVICE){ w.dev }, &desc,
      (D3D12DDI_CPU_DESCRIPTOR_HANDLE){ (SIZE_T)(uintptr_t)&slot });
   gpu_op(w.alloc + RES_OFFSET + 20000, NULL, 60000);
   gpu_op(w.alloc + RES_OFFSET + 200 * 1024, NULL, 4);
}

static void
write_root_uav(void)
{
   static struct aurora_d3d12_root_binding root;
   static struct aurora_d3d12_deferred_dset dset;
   static struct aurora_d3d12_pso *pso;
   if (!pso)
      pso = calloc(1, sizeof(*pso));
   assert(pso);
   pso->bindings[0].vk_type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
   pso->bindings[0].static_sampler_idx = -1;
   pso->bindings[0].table_offset = UINT32_MAX;
   pso->bindings[0].range_type = D3D12DDI_DESCRIPTOR_RANGE_TYPE_UAV;
   root.gpu_va = w.res.gpu_va + 300 * 1024;
   pso->num_bindings = 1;
   dset.dset = (VkDescriptorSet)(uintptr_t)1;
   dset.pso = pso;
   dset.num_roots = 1;
   dset.roots = &root;
   w.cmd->deferred_dsets = &dset;
   w.cmd->deferred_dset_count = 1;
   gpu_op(w.alloc + RES_OFFSET + 300 * 1024, NULL, 8);
   gpu_op(w.alloc + RES_OFFSET + RES_SIZE - 8, NULL, 8);
}

static void
write_both_ends(void)
{
   gpu_op(w.alloc + RES_OFFSET, NULL, 1);
   gpu_op(w.alloc + RES_OFFSET + RES_SIZE - 1, NULL, 1);
}

static void
legacy_transition(D3D12DDI_RESOURCE_STATES before, D3D12DDI_RESOURCE_STATES after)
{
   D3D12DDIARG_RESOURCE_BARRIER_0022 b;
   memset(&b, 0, sizeof(b));
   b.Type = D3D12DDI_RESOURCE_BARRIER_TYPE_TRANSITION;
   b.Transition.hResource.pDrvPrivate = &w.res;
   b.Transition.StateBefore = before;
   b.Transition.StateAfter = after;
   cl.pfnResourceBarrier((D3D12DDI_HCOMMANDLIST){ w.cmd }, 1, &b);
}

static void
write_after_legacy_barrier(void)
{
   legacy_transition(D3D12DDI_RESOURCE_STATE_COMMON,
                     D3D12DDI_RESOURCE_STATE_UNORDERED_ACCESS);
   write_both_ends();
}

static void
write_before_legacy_barrier(void)
{
   write_both_ends();
   legacy_transition(D3D12DDI_RESOURCE_STATE_UNORDERED_ACCESS,
                     D3D12DDI_RESOURCE_STATE_COPY_SOURCE);
}

static void
write_before_uav_barrier(void)
{
   write_both_ends();
   D3D12DDIARG_RESOURCE_BARRIER_0022 b;
   memset(&b, 0, sizeof(b));
   b.Type = D3D12DDI_RESOURCE_BARRIER_TYPE_UAV;
   b.UAV.hResource.pDrvPrivate = &w.res;
   cl.pfnResourceBarrier((D3D12DDI_HCOMMANDLIST){ w.cmd }, 1, &b);
}

static void
enhanced_barrier(D3D12DDI_BARRIER_ACCESS before, D3D12DDI_BARRIER_ACCESS after)
{
   D3D12DDIARG_BARRIER_0094 b;
   memset(&b, 0, sizeof(b));
   b.Type = D3D12DDI_BARRIER_TYPE_BUFFER;
   b.BufferBarrier.hResource.pDrvPrivate = &w.res;
   b.BufferBarrier.AccessBefore = before;
   b.BufferBarrier.AccessAfter = after;
   cl.pfnBarrier((D3D12DDI_HCOMMANDLIST){ w.cmd }, 1, &b);
}

static void
write_after_enhanced_barrier(void)
{
   enhanced_barrier(D3D12DDI_BARRIER_ACCESS_COMMON,
                    D3D12DDI_BARRIER_ACCESS_UNORDERED_ACCESS);
   write_both_ends();
}

static void
write_before_enhanced_barrier(void)
{
   write_both_ends();
   enhanced_barrier(D3D12DDI_BARRIER_ACCESS_UNORDERED_ACCESS,
                    D3D12DDI_BARRIER_ACCESS_COPY_SOURCE);
}

static void
build_as(void)
{
   D3D12DDI_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC_0054 post;
   memset(&post, 0, sizeof(post));
   post.DestBuffer = w.res.gpu_va + 256 * 1024;
   post.InfoType =
      D3D12DDI_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_COMPACTED_SIZE;
   D3D12DDIARG_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_0054 args;
   memset(&args, 0, sizeof(args));
   args.DestAccelerationStructureData = w.res.gpu_va + 4096 - 256;
   args.ScratchAccelerationStructureData = w.res.gpu_va + 128 * 1024;
   args.Inputs.Type = D3D12DDI_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL;
   args.Inputs.NumDescs = 1;
   args.Inputs.InstanceDescs = SRC_VA;
   args.NumPostbuildInfoDescs = 1;
   args.pPostbuildInfoDescs = &post;
   cl.pfnBuildRaytracingAccelerationStructure(
      (D3D12DDI_HCOMMANDLIST){ w.cmd }, &args);
}

static void
serialize_as(void)
{
   build_as();
   D3D12DDIARG_COPY_RAYTRACING_ACCELERATION_STRUCTURE_0054 args;
   memset(&args, 0, sizeof(args));
   args.DestAccelerationStructureData = w.res.gpu_va + 384 * 1024;
   args.SourceAccelerationStructureData = w.res.gpu_va + 4096 - 256;
   args.Mode = D3D12DDI_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_SERIALIZE;
   cl.pfnCopyRaytracingAccelerationStructure(
      (D3D12DDI_HCOMMANDLIST){ w.cmd }, &args);
}

static const struct {
   const char *name;
   void (*record)(void);
} gpu_writes[] = {
   { "CopyBufferRegion", write_copy_buffer },
   { "CopyResource", write_resource_copy },
   { "WriteBufferImmediate", write_buffer_immediate },
   { "ResolveQueryData", write_query_data },
   { "CopyTextureRegion to buffer", write_copy_texture },
   { "CopyTextureRegion to buffer at x,y", write_copy_texture_offset },
   { "CopyTextureRegion 3D to buffer", write_copy_texture_3d },
   { "UAV and counter", write_uav_view },
   { "root UAV", write_root_uav },
   { "UAV by address after a legacy barrier", write_after_legacy_barrier },
   { "UAV by address before a legacy barrier", write_before_legacy_barrier },
   { "UAV by address before a UAV barrier", write_before_uav_barrier },
   { "UAV by address after an enhanced barrier", write_after_enhanced_barrier },
   { "UAV by address before an enhanced barrier", write_before_enhanced_barrier },
   { "acceleration structure build", build_as },
   { "acceleration structure serialize", serialize_as },
};

static void
test_gpu_write(const char *name, void (*record)(void))
{
   setup(name);
   volatile uint8_t *p = map();
   write32(p + 32 * 1024, 0x12345678);
   record();
   CHECK(num_gpu_ops > 0);
   submit();
   map();
   uint32_t stale = 0;
   for (uint32_t i = 0; i < HEAP_SIZE; i++)
      stale += (p - RES_OFFSET)[i] != w.alloc[i];
   if (stale)
      printf("FAIL %s: %u stale bytes after Map\n", name, stale);
   failures += stale != 0;
   unmap();
   unmap();
   w.cmd->deferred_dset_count = 0;
   teardown();
}

int
main(void)
{
   setvbuf(stdout, NULL, _IONBF, 0);
   aurora_d3d12_fill_memory_funcs_0088(&ddi);
   aurora_d3d12_fill_descriptor_funcs_0088(&ddi);
   aurora_d3d12_fill_cmdlist_table_0094(&cl);
   aurora_d3d12_fill_rt_cmdlist_funcs_0094(&cl);

   test_issue_3694();
   test_frames();
   test_map_does_not_undo_newer_gpu_writes();
   test_reset_survives_map();
   test_submit_keeps_gpu_data_in_page();
   test_idle_map_does_not_read_back();
   test_upload_heap();
   test_gpu_write_before_map();
   test_driver_reads_do_not_pull();
   test_destroy_while_mapped();
   test_writeback_cacheline_pre_invalidate();
   for (unsigned i = 0; i < ARRAY_SIZE(gpu_writes); i++)
      test_gpu_write(gpu_writes[i].name, gpu_writes[i].record);

   if (failures)
      printf("%u checks failed\n", failures);
   else
      puts("ok");
   return failures != 0;
}
