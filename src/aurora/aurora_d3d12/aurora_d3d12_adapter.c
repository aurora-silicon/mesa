/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * AuroraD3D12 adapter entry point (OpenAdapter12), capability reporting,
 * DDI 0025..0094 table dispatch, WDDM 2.x callback trampolines, and in-process
 * Honeykrisp Vulkan 1.4 multi-queue initialization sharing D3D12's WDDM VM.
 */

#include "aurora_d3d12.h"
#include "agx_bridge_vma.h"
#include "vk_pipeline_cache.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Verify exact WDK table layouts & strict size uniqueness across advertised DDI versions */
_Static_assert(sizeof(D3D12DDI_DEVICE_FUNCS_CORE_0025) == 92u * sizeof(void *), "DEVICE_CORE_0025 ptr count");
_Static_assert(sizeof(D3D12DDI_DEVICE_FUNCS_CORE_0040) == 96u * sizeof(void *), "DEVICE_CORE_0040 ptr count");
_Static_assert(sizeof(D3D12DDI_DEVICE_FUNCS_CORE_0054) == 114u * sizeof(void *), "DEVICE_CORE_0054 ptr count");
_Static_assert(sizeof(D3D12DDI_DEVICE_FUNCS_CORE_0075) == 121u * sizeof(void *), "DEVICE_CORE_0075 ptr count");
_Static_assert(sizeof(D3D12DDI_DEVICE_FUNCS_CORE_0088) == 122u * sizeof(void *), "DEVICE_CORE_0088 ptr count");

_Static_assert(sizeof(D3D12DDI_COMMAND_LIST_FUNCS_3D_0025) == 53u * sizeof(void *), "CMDLIST_3D_0025 ptr count");
_Static_assert(sizeof(D3D12DDI_COMMAND_LIST_FUNCS_3D_0040) == 58u * sizeof(void *), "CMDLIST_3D_0040 ptr count");
_Static_assert(sizeof(D3D12DDI_COMMAND_LIST_FUNCS_3D_0054) == 65u * sizeof(void *), "CMDLIST_3D_0054 ptr count");
_Static_assert(sizeof(D3D12DDI_COMMAND_LIST_FUNCS_3D_0074) == 68u * sizeof(void *), "CMDLIST_3D_0074 ptr count");
_Static_assert(sizeof(D3D12DDI_COMMAND_LIST_FUNCS_3D_0094) == 70u * sizeof(void *), "CMDLIST_3D_0094 ptr count");

_Static_assert(sizeof(D3D12DDI_COMMAND_QUEUE_FUNCS_CORE_0001) == 7u * sizeof(void *), "CMDQUEUE_0001 ptr count");
_Static_assert(sizeof(D3D12DDI_RENDER_PASS_FUNCS_0043) == 2u * sizeof(void *), "RENDER_PASS_0043 ptr count");
_Static_assert(sizeof(D3D12DDI_RENDER_PASS_FUNCS_0053) == 2u * sizeof(void *), "RENDER_PASS_0053 ptr count");
_Static_assert(sizeof(D3D12DDI_D3D12_OPTIONS_DATA_0089) == 124u, "OPTIONS_DATA_0089 size");
_Static_assert(sizeof(D3D12DDI_SHADER_CAPS_0084) == 64u, "SHADER_CAPS_0084 size");
_Static_assert(sizeof(D3D12DDIARG_BARRIER_0094) == 72u, "BARRIER_0094 stride");

/* =========================================================================
 * Bounded diagnostic logger (C:\Windows\Temp\aurora_d3d12.log)
 * ========================================================================= */
static SRWLOCK g_log_lock = SRWLOCK_INIT;
static uint32_t g_log_lines = 0;
static volatile LONG g_log_enabled = -1; /* -1=uninit, 0=off, 1=on */
#define AURORA_D3D12_MAX_LOG_LINES 16384u

void
aurora_d3d12_log(const char *fmt, ...)
{
   LONG en = InterlockedCompareExchange(&g_log_enabled, -1, -1);
   if (en < 0) {
      char env[16];
      DWORD len = GetEnvironmentVariableA("AURORA_D3D12_LOG", env, sizeof(env));
      en = (len > 0 && env[0] != '0') ? 1 : 0;
      InterlockedExchange(&g_log_enabled, en);
   }
   if (en == 0)
      return;

   AcquireSRWLockExclusive(&g_log_lock);
   if (g_log_lines >= AURORA_D3D12_MAX_LOG_LINES) {
      ReleaseSRWLockExclusive(&g_log_lock);
      return;
   }
   g_log_lines++;

   char buf[1024];
   va_list ap;
   va_start(ap, fmt);
   int n = vsnprintf(buf, sizeof(buf), fmt, ap);
   va_end(ap);
   if (n < 0)
      n = 0;

   HANDLE h = CreateFileA("C:\\Windows\\Temp\\aurora_d3d12.log",
                          FILE_APPEND_DATA,
                          FILE_SHARE_READ | FILE_SHARE_WRITE,
                          NULL, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
   if (h != INVALID_HANDLE_VALUE) {
      char line[1152];
      int m = snprintf(line, sizeof(line), "[pid=%lu tid=%lu] %s\r\n",
                       (unsigned long)GetCurrentProcessId(),
                       (unsigned long)GetCurrentThreadId(),
                       buf);
      if (m > 0) {
         DWORD written = 0;
         WriteFile(h, line, (DWORD)m, &written, NULL);
      }
      CloseHandle(h);
   }
   ReleaseSRWLockExclusive(&g_log_lock);
}

/* =========================================================================
 * Device registry for D3DDDI_DEVICECALLBACKS -> D3D12 CoreLayer trampolines
 * ========================================================================= */
#define AURORA_MAX_DEVICES 64u
static SRWLOCK g_dev_table_lock = SRWLOCK_INIT;
static struct aurora_d3d12_device *g_dev_table[AURORA_MAX_DEVICES];

static void
register_device(struct aurora_d3d12_device *dev)
{
   AcquireSRWLockExclusive(&g_dev_table_lock);
   for (uint32_t i = 0; i < AURORA_MAX_DEVICES; i++) {
      if (g_dev_table[i] == NULL) {
         g_dev_table[i] = dev;
         break;
      }
   }
   ReleaseSRWLockExclusive(&g_dev_table_lock);
}

static void
unregister_device(struct aurora_d3d12_device *dev)
{
   AcquireSRWLockExclusive(&g_dev_table_lock);
   for (uint32_t i = 0; i < AURORA_MAX_DEVICES; i++) {
      if (g_dev_table[i] == dev) {
         g_dev_table[i] = NULL;
         break;
      }
   }
   ReleaseSRWLockExclusive(&g_dev_table_lock);
}

static struct aurora_d3d12_device *
lookup_device(HANDLE hRTDevice)
{
   struct aurora_d3d12_device *found = NULL;
   AcquireSRWLockShared(&g_dev_table_lock);
   for (uint32_t i = 0; i < AURORA_MAX_DEVICES; i++) {
      if (g_dev_table[i] && g_dev_table[i]->rt_device.handle == hRTDevice) {
         found = g_dev_table[i];
         break;
      }
   }
   ReleaseSRWLockShared(&g_dev_table_lock);
   return found;
}

/* =========================================================================
 * Trampolines bridging NULL slots in D3D12's pKTCallbacks to p12UMCallbacks
 * ========================================================================= */
static HRESULT APIENTRY CALLBACK
tramp_AllocateCb(HANDLE hDevice, D3DDDICB_ALLOCATE *pData)
{
   struct aurora_d3d12_device *dev = lookup_device(hDevice);
   if (!dev || !dev->rt_callbacks.pfnAllocateCb || !pData)
      return E_INVALIDARG;

   if (pData->NumAllocations == 0 || pData->NumAllocations > 16)
      return E_INVALIDARG;

   D3D12DDI_ALLOCATION_INFO_0022 infos[16];
   memset(infos, 0, sizeof(infos));
   for (UINT i = 0; i < pData->NumAllocations; i++) {
      if (pData->pAllocationInfo2) {
         infos[i].pSystemMem = pData->pAllocationInfo2[i].pSystemMem;
         infos[i].pPrivateDriverData =
            (VOID *)pData->pAllocationInfo2[i].pPrivateDriverData;
         infos[i].PrivateDriverDataSize =
            pData->pAllocationInfo2[i].PrivateDriverDataSize;
         infos[i].VidPnSourceId = pData->pAllocationInfo2[i].VidPnSourceId;
         infos[i].Flags = (D3D12DDI_ALLOCATION_INFO_FLAGS_0022)
            (pData->pAllocationInfo2[i].Flags.Primary
                ? D3D12DDI_ALLOCATION_INFO_FLAGS_0022_PRIMARY
                : D3D12DDI_ALLOCATION_INFO_FLAGS_0022_NONE);
         infos[i].GpuVirtualAddress =
            pData->pAllocationInfo2[i].GpuVirtualAddress;
         infos[i].Priority = pData->pAllocationInfo2[i].Priority;
      } else if (pData->pAllocationInfo) {
         infos[i].pSystemMem = pData->pAllocationInfo[i].pSystemMem;
         infos[i].pPrivateDriverData =
            (VOID *)pData->pAllocationInfo[i].pPrivateDriverData;
         infos[i].PrivateDriverDataSize =
            pData->pAllocationInfo[i].PrivateDriverDataSize;
         infos[i].VidPnSourceId = pData->pAllocationInfo[i].VidPnSourceId;
         infos[i].Flags = (D3D12DDI_ALLOCATION_INFO_FLAGS_0022)
            (pData->pAllocationInfo[i].Flags.Primary
                ? D3D12DDI_ALLOCATION_INFO_FLAGS_0022_PRIMARY
                : D3D12DDI_ALLOCATION_INFO_FLAGS_0022_NONE);
      }
   }

   D3D12DDICB_ALLOCATE_0022 a12;
   memset(&a12, 0, sizeof(a12));
   a12.pPrivateDriverData = pData->pPrivateDriverData;
   a12.PrivateDriverDataSize = pData->PrivateDriverDataSize;
   a12.hResource = pData->hResource;
   a12.hKMResource = pData->hKMResource;
   a12.NumAllocations = pData->NumAllocations;
   a12.pAllocationInfo = infos;

   HRESULT hr = dev->rt_callbacks.pfnAllocateCb(dev->rt_device, &a12);
   if (SUCCEEDED(hr)) {
      pData->hResource = a12.hResource;
      pData->hKMResource = a12.hKMResource;
      for (UINT i = 0; i < pData->NumAllocations; i++) {
         if (pData->pAllocationInfo2) {
            pData->pAllocationInfo2[i].hAllocation = infos[i].hAllocation;
            pData->pAllocationInfo2[i].GpuVirtualAddress =
               infos[i].GpuVirtualAddress;
         } else if (pData->pAllocationInfo) {
            pData->pAllocationInfo[i].hAllocation = infos[i].hAllocation;
         }
      }
   } else {
      aurora_d3d12_log("tramp_AllocateCb failed hr=0x%08x num=%u",
                       (unsigned)hr, pData->NumAllocations);
   }
   return hr;
}

static HRESULT APIENTRY CALLBACK
tramp_Deallocate2Cb(HANDLE hDevice, CONST D3DDDICB_DEALLOCATE2 *pData)
{
   struct aurora_d3d12_device *dev = lookup_device(hDevice);
   if (!dev || !dev->rt_callbacks.pfnDeallocateCb || !pData)
      return E_INVALIDARG;

   D3D12DDICB_DEALLOCATE_0022 d12;
   memset(&d12, 0, sizeof(d12));
   d12.hResource = pData->hResource;
   d12.NumAllocations = pData->NumAllocations;
   d12.HandleList = pData->HandleList;
   if (pData->Flags.AssumeNotInUse)
      d12.Flags |= D3D12DDI_DEALLOCATE_FLAGS_0022_ASSUME_NOT_IN_USE;
   if (pData->Flags.SynchronousDestroy)
      d12.Flags |= D3D12DDI_DEALLOCATE_FLAGS_0022_SYNCHRONOUS_DESTROY;

   return dev->rt_callbacks.pfnDeallocateCb(dev->rt_device, &d12);
}

static HRESULT APIENTRY CALLBACK
tramp_MakeResidentCb(HANDLE hDevice, D3DDDI_MAKERESIDENT *pData)
{
   struct aurora_d3d12_device *dev = lookup_device(hDevice);
   if (!dev || !dev->rt_callbacks.pfnMakeResidentCb || !pData)
      return E_INVALIDARG;

   D3D12DDI_HRTPAGINGQUEUE pq = { NULL };
   HRESULT hr = dev->rt_callbacks.pfnMakeResidentCb(dev->rt_device, pq, pData);
   if (FAILED(hr) && hr != E_PENDING)
      aurora_d3d12_log("tramp_MakeResidentCb hr=0x%08x num=%u pq=0x%x",
                       (unsigned)hr, pData->NumAllocations,
                       (unsigned)pData->hPagingQueue);
   return hr;
}

static HRESULT APIENTRY CALLBACK
tramp_EvictCb(HANDLE hDevice, D3DDDICB_EVICT *pData)
{
   struct aurora_d3d12_device *dev = lookup_device(hDevice);
   if (!dev || !dev->rt_callbacks.pfnEvictCb || !pData)
      return E_INVALIDARG;
   return dev->rt_callbacks.pfnEvictCb(dev->rt_device, pData);
}

static HRESULT APIENTRY CALLBACK
tramp_CreateContextVirtualCb(HANDLE hDevice, D3DDDICB_CREATECONTEXTVIRTUAL *pData)
{
   struct aurora_d3d12_device *dev = lookup_device(hDevice);
   if (!dev || !dev->rt_callbacks.pfnCreateContextVirtualCb || !pData)
      return E_INVALIDARG;
   D3D12DDI_HRTCOMMANDQUEUE q = { NULL };
   HRESULT hr = dev->rt_callbacks.pfnCreateContextVirtualCb(q, pData);
   aurora_d3d12_log("tramp_CreateContextVirtualCb hr=0x%08x hCtx=%p",
                    (unsigned)hr, pData->hContext);
   return hr;
}

static HRESULT APIENTRY CALLBACK
tramp_DestroyContextCb(HANDLE hDevice, CONST D3DDDICB_DESTROYCONTEXT *pData)
{
   struct aurora_d3d12_device *dev = lookup_device(hDevice);
   if (!dev || !dev->rt_callbacks.pfnDestroyContextCb || !pData)
      return E_INVALIDARG;
   D3D12DDI_HRTCOMMANDQUEUE q = { NULL };
   return dev->rt_callbacks.pfnDestroyContextCb(q, pData);
}

static HRESULT APIENTRY CALLBACK
tramp_CreatePagingQueueCb(HANDLE hDevice, D3DDDICB_CREATEPAGINGQUEUE *pData)
{
   struct aurora_d3d12_device *dev = lookup_device(hDevice);
   if (!dev || !dev->rt_callbacks.pfnCreatePagingQueueCb || !pData)
      return E_INVALIDARG;
   D3D12DDI_HRTCOMMANDQUEUE q = { NULL };
   HRESULT hr = dev->rt_callbacks.pfnCreatePagingQueueCb(q, pData);
   aurora_d3d12_log("tramp_CreatePagingQueueCb hr=0x%08x hPQ=0x%x hSync=0x%x",
                    (unsigned)hr, (unsigned)pData->hPagingQueue,
                    (unsigned)pData->hSyncObject);
   return hr;
}

static HRESULT APIENTRY CALLBACK
tramp_DestroyPagingQueueCb(HANDLE hDevice, CONST D3DDDI_DESTROYPAGINGQUEUE *pData)
{
   struct aurora_d3d12_device *dev = lookup_device(hDevice);
   if (!dev || !dev->rt_callbacks.pfnDestroyPagingQueueCb || !pData)
      return E_INVALIDARG;
   D3D12DDI_HRTCOMMANDQUEUE q = { NULL };
   return dev->rt_callbacks.pfnDestroyPagingQueueCb(q, pData);
}

/* Thread-local GPU-side wait injected right before Honeykrisp's next WDDM
 * SubmitCommand on this thread so D3D12 Queue::Wait(fence) orders Honeykrisp
 * submissions strictly after D3D12Core's queue WDDM context. */
static _Thread_local struct aurora_d3d12_device *g_tls_wait_dev;
static _Thread_local D3DKMT_HANDLE g_tls_wait_sync;
static _Thread_local uint64_t g_tls_wait_val;
static _Thread_local const volatile uint64_t *g_tls_wait_cpu_va;
static _Thread_local HANDLE g_tls_wait_seen_ctxs[8];
static _Thread_local uint32_t g_tls_wait_seen_count;
static _Thread_local bool g_tls_wait_consumed;
static _Thread_local struct aurora_d3d12_device *g_tls_cap_dev;
static _Thread_local HANDLE g_tls_cap_ctxs[8];
static _Thread_local uint32_t g_tls_cap_count;

void
aurora_d3d12_set_pending_submit_wait(struct aurora_d3d12_device *dev,
                                     D3DKMT_HANDLE sync_obj,
                                     uint64_t value,
                                     const volatile uint64_t *cpu_va)
{
   g_tls_wait_dev = dev;
   g_tls_wait_sync = sync_obj;
   g_tls_wait_val = value;
   g_tls_wait_cpu_va = cpu_va;
   g_tls_wait_seen_count = 0;
   g_tls_wait_consumed = false;
}

bool
aurora_d3d12_clear_pending_submit_wait(void)
{
   bool consumed = g_tls_wait_consumed;
   g_tls_wait_dev = NULL;
   g_tls_wait_sync = 0;
   g_tls_wait_val = 0;
   g_tls_wait_cpu_va = NULL;
   g_tls_wait_seen_count = 0;
   g_tls_wait_consumed = false;
   return consumed;
}

void
aurora_d3d12_begin_submit_ctx_capture(struct aurora_d3d12_device *dev)
{
   g_tls_cap_dev = dev;
   g_tls_cap_count = 0;
}

uint32_t
aurora_d3d12_end_submit_ctx_capture(HANDLE *out_ctxs, uint32_t max_ctxs)
{
   uint32_t n = g_tls_cap_count;
   if (n > max_ctxs)
      n = max_ctxs;
   if (out_ctxs && n > 0)
      memcpy(out_ctxs, g_tls_cap_ctxs, n * sizeof(HANDLE));
   g_tls_cap_dev = NULL;
   g_tls_cap_count = 0;
   return n;
}

static HRESULT APIENTRY CALLBACK
tramp_SubmitCommandCb(HANDLE hDevice, CONST D3DDDICB_SUBMITCOMMAND *pData)
{
   struct aurora_d3d12_device *dev = lookup_device(hDevice);
   if (!dev || !dev->kt_callbacks.pfnSubmitCommandCb)
      return E_INVALIDARG;

   HANDLE ctx = (pData && pData->BroadcastContextCount > 0)
                   ? pData->BroadcastContext[0] : NULL;

   if (g_tls_wait_dev == dev && g_tls_wait_sync != 0 &&
       ctx && dev->kt_callbacks.pfnWaitForSynchronizationObjectFromGpuCb) {
      bool already_waited = false;
      for (uint32_t i = 0; i < g_tls_wait_seen_count; i++) {
         if (g_tls_wait_seen_ctxs[i] == ctx) {
            already_waited = true;
            break;
         }
      }
      if (!already_waited) {
         /* Fast path: if the WDDM queue context already signaled past
          * g_tls_wait_val, skip the kernel WaitForSyncFromGpu transition. */
         if (!g_tls_wait_cpu_va || *g_tls_wait_cpu_va < g_tls_wait_val) {
            D3DKMT_HANDLE sync_arr[1] = { g_tls_wait_sync };
            UINT64 val_arr[1] = { g_tls_wait_val };
            D3DDDICB_WAITFORSYNCHRONIZATIONOBJECTFROMGPU w;
            memset(&w, 0, sizeof(w));
            w.hContext = ctx;
            w.ObjectCount = 1;
            w.ObjectHandleArray = sync_arr;
            w.MonitoredFenceValueArray = val_arr;
            HRESULT whr = dev->kt_callbacks.pfnWaitForSynchronizationObjectFromGpuCb(
               dev->rt_device.handle, &w);
            if (FAILED(whr)) {
               aurora_d3d12_log("tramp_SubmitCommandCb WaitForSyncFromGpu failed hr=0x%08x",
                                (unsigned)whr);
            }
         }
         if (g_tls_wait_seen_count < ARRAY_SIZE(g_tls_wait_seen_ctxs))
            g_tls_wait_seen_ctxs[g_tls_wait_seen_count++] = ctx;
         g_tls_wait_consumed = true;
      }
   }

   HRESULT hr = dev->kt_callbacks.pfnSubmitCommandCb(hDevice, pData);
   if (SUCCEEDED(hr) && g_tls_cap_dev == dev && ctx) {
      bool dup = false;
      for (uint32_t i = 0; i < g_tls_cap_count; i++) {
         if (g_tls_cap_ctxs[i] == ctx) {
            dup = true;
            break;
         }
      }
      if (!dup && g_tls_cap_count < ARRAY_SIZE(g_tls_cap_ctxs))
         g_tls_cap_ctxs[g_tls_cap_count++] = ctx;
   }
   return hr;
}

/* =========================================================================
 * Helper: dynamic extension matching & pNext feature chaining
 * ========================================================================= */
static bool
has_ext(const VkExtensionProperties *avail, uint32_t avail_count,
        const char *name)
{
   for (uint32_t i = 0; i < avail_count; i++) {
      if (strcmp(avail[i].extensionName, name) == 0)
         return true;
   }
   return false;
}

static bool
try_enable_ext(const VkExtensionProperties *avail, uint32_t avail_count,
               const char **out_exts, uint32_t *out_count, uint32_t max_exts,
               const char *name)
{
   if (*out_count >= max_exts)
      return false;
   if (!has_ext(avail, avail_count, name))
      return false;
   for (uint32_t i = 0; i < *out_count; i++) {
      if (strcmp(out_exts[i], name) == 0)
         return true;
   }
   out_exts[(*out_count)++] = name;
   return true;
}

/* DXR stays opt-in (AURORA_D3D12_DXR=1) until hardware runs prove it. The
 * Vulkan ray-tracing extensions are enabled on the device only then: on G15
 * an RT-enabled Honeykrisp device sets up the Gen1 ray-query program image,
 * whose fixed USC alias (0x100_1000_0000) and 630 code binds cost every
 * CreateDevice and, before agx_bridge_vma.c learned to grant that window,
 * failed the runtime-bridge device with VK_ERROR_INITIALIZATION_FAILED. A
 * failed bridge device falls back to the standalone winsys, where every
 * runtime heap import is refused and heaps get a second, private backing. */
/* "0" turns a default-on device feature off, "1" turns a default-off one on;
 * read once per process. */
static bool
aurora_d3d12_env_bool(const char *name, bool dflt)
{
   char env[8];
   DWORD len = GetEnvironmentVariableA(name, env, sizeof(env));
   if (len == 1 && (env[0] == '0' || env[0] == '1'))
      return env[0] == '1';
   return dflt;
}

static bool
aurora_d3d12_dxr_env_enabled(void)
{
   static volatile LONG enabled = -1;
   LONG en = InterlockedCompareExchange(&enabled, -1, -1);
   if (en < 0) {
      en = aurora_d3d12_env_bool("AURORA_D3D12_DXR", true) ? 1 : 0;
      InterlockedExchange(&enabled, en);
   }
   return en != 0;
}

static void
chain_pnext(VkBaseOutStructure *head, void *node)
{
   VkBaseOutStructure *n = (VkBaseOutStructure *)node;
   n->pNext = head->pNext;
   head->pNext = n;
}

static VKAPI_ATTR VkResult VKAPI_CALL
aurora_d3d12_wrap_create_graphics_pipelines(
   VkDevice vk_device, VkPipelineCache pipelineCache, uint32_t createInfoCount,
   const VkGraphicsPipelineCreateInfo *pCreateInfos,
   const VkAllocationCallbacks *pAllocator, VkPipeline *pPipelines)
{
   struct aurora_d3d12_device *dev = NULL;
   PFN_vkCreateGraphicsPipelines real_fn = NULL;
   bool need_cons_rast = false;
   bool need_depth_bounds = false;

   AcquireSRWLockShared(&g_dev_table_lock);
   for (uint32_t i = 0; i < AURORA_MAX_DEVICES; i++) {
      if (g_dev_table[i] && g_dev_table[i]->vk_device == vk_device) {
         dev = g_dev_table[i];
         real_fn = dev->real_create_graphics_pipelines;
         need_cons_rast = dev->vk_caps.ext_conservative_rasterization &&
                          dev->vk_caps.eds3_conservative_rasterization_mode;
         need_depth_bounds = dev->vk_caps.depth_bounds;
         break;
      }
   }
   ReleaseSRWLockShared(&g_dev_table_lock);

   if (!real_fn) {
      struct hk_device *hk_dev = hk_device_from_handle(vk_device);
      real_fn = hk_dev ? hk_dev->vk.dispatch_table.CreateGraphicsPipelines : NULL;
   }
   if (!real_fn)
      return VK_ERROR_INITIALIZATION_FAILED;
   if ((!need_cons_rast && !need_depth_bounds) || createInfoCount == 0 || !pCreateInfos) {
      return real_fn(vk_device, pipelineCache, createInfoCount, pCreateInfos,
                     pAllocator, pPipelines);
   }

   /* Append dynamic conservative rasterization and/or depth bounds states so
    * compile_graphics_vk_pipeline() gets full FL 12_1 state without touching
    * aurora_d3d12_shader.c. Borealis compiles conservative SW VS lazily on the
    * first OVERESTIMATE draw, so ordinary pipelines pay zero compile cost. */
   if (createInfoCount == 1 &&
       (!pCreateInfos[0].pDynamicState ||
        pCreateInfos[0].pDynamicState->dynamicStateCount <= 28u)) {
      VkGraphicsPipelineCreateInfo ci = pCreateInfos[0];
      VkDynamicState states[32];
      uint32_t cnt = 0;
      if (ci.pDynamicState && ci.pDynamicState->pDynamicStates) {
         cnt = ci.pDynamicState->dynamicStateCount;
         memcpy(states, ci.pDynamicState->pDynamicStates, cnt * sizeof(states[0]));
      }
      bool has_cr = false, has_db = false, has_dbe = false;
      for (uint32_t i = 0; i < cnt; i++) {
         if (states[i] == VK_DYNAMIC_STATE_CONSERVATIVE_RASTERIZATION_MODE_EXT)
            has_cr = true;
         else if (states[i] == VK_DYNAMIC_STATE_DEPTH_BOUNDS)
            has_db = true;
         else if (states[i] == VK_DYNAMIC_STATE_DEPTH_BOUNDS_TEST_ENABLE)
            has_dbe = true;
      }
      if (need_cons_rast && !has_cr)
         states[cnt++] = VK_DYNAMIC_STATE_CONSERVATIVE_RASTERIZATION_MODE_EXT;
      if (need_depth_bounds && !has_db)
         states[cnt++] = VK_DYNAMIC_STATE_DEPTH_BOUNDS;
      if (need_depth_bounds && !has_dbe)
         states[cnt++] = VK_DYNAMIC_STATE_DEPTH_BOUNDS_TEST_ENABLE;
      VkPipelineDynamicStateCreateInfo dyn = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
         .pNext = ci.pDynamicState ? ci.pDynamicState->pNext : NULL,
         .flags = ci.pDynamicState ? ci.pDynamicState->flags : 0,
         .dynamicStateCount = cnt,
         .pDynamicStates = states,
      };
      ci.pDynamicState = &dyn;
      return real_fn(vk_device, pipelineCache, 1, &ci, pAllocator, pPipelines);
   }

   VkGraphicsPipelineCreateInfo *cis =
      (VkGraphicsPipelineCreateInfo *)malloc(createInfoCount * sizeof(*cis));
   VkPipelineDynamicStateCreateInfo *dyns =
      (VkPipelineDynamicStateCreateInfo *)calloc(createInfoCount, sizeof(*dyns));
   VkDynamicState **state_arrs =
      (VkDynamicState **)calloc(createInfoCount, sizeof(*state_arrs));
   if (!cis || !dyns || !state_arrs) {
      free(cis); free(dyns); free(state_arrs);
      return real_fn(vk_device, pipelineCache, createInfoCount, pCreateInfos,
                     pAllocator, pPipelines);
   }

   for (uint32_t k = 0; k < createInfoCount; k++) {
      cis[k] = pCreateInfos[k];
      uint32_t old_cnt = (cis[k].pDynamicState && cis[k].pDynamicState->pDynamicStates)
                            ? cis[k].pDynamicState->dynamicStateCount : 0u;
      VkDynamicState *arr =
         (VkDynamicState *)malloc((old_cnt + 3u) * sizeof(VkDynamicState));
      if (!arr)
         continue;
      state_arrs[k] = arr;
      if (old_cnt > 0)
         memcpy(arr, cis[k].pDynamicState->pDynamicStates, old_cnt * sizeof(VkDynamicState));
      uint32_t cnt = old_cnt;
      bool has_cr = false, has_db = false, has_dbe = false;
      for (uint32_t i = 0; i < cnt; i++) {
         if (arr[i] == VK_DYNAMIC_STATE_CONSERVATIVE_RASTERIZATION_MODE_EXT)
            has_cr = true;
         else if (arr[i] == VK_DYNAMIC_STATE_DEPTH_BOUNDS)
            has_db = true;
         else if (arr[i] == VK_DYNAMIC_STATE_DEPTH_BOUNDS_TEST_ENABLE)
            has_dbe = true;
      }
      if (need_cons_rast && !has_cr)
         arr[cnt++] = VK_DYNAMIC_STATE_CONSERVATIVE_RASTERIZATION_MODE_EXT;
      if (need_depth_bounds && !has_db)
         arr[cnt++] = VK_DYNAMIC_STATE_DEPTH_BOUNDS;
      if (need_depth_bounds && !has_dbe)
         arr[cnt++] = VK_DYNAMIC_STATE_DEPTH_BOUNDS_TEST_ENABLE;
      dyns[k] = (VkPipelineDynamicStateCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
         .pNext = cis[k].pDynamicState ? cis[k].pDynamicState->pNext : NULL,
         .flags = cis[k].pDynamicState ? cis[k].pDynamicState->flags : 0,
         .dynamicStateCount = cnt,
         .pDynamicStates = arr,
      };
      cis[k].pDynamicState = &dyns[k];
   }

   VkResult vr = real_fn(vk_device, pipelineCache, createInfoCount, cis,
                         pAllocator, pPipelines);
   for (uint32_t k = 0; k < createInfoCount; k++)
      free(state_arrs[k]);
   free(state_arrs);
   free(dyns);
   free(cis);
   return vr;
}

/* =========================================================================
 * In-process Honeykrisp Vulkan 1.4 Multi-Queue Bring-up
 * ========================================================================= */
static bool
aurora_d3d12_init_honeykrisp(struct aurora_d3d12_device *dev)
{
   /* Claim AuroraD3D12's slot-1 VMA partition BEFORE hk_CreateInstance so
    * EnumeratePhysicalDevices's internal pdev->dev and CreateDevice's dev->dev
    * share the exact same slot-1 arena ([1/8, 1/4) + rq_hole + vdir_hole). */
   agx_bridge_vma_set_partition(1u);

   VkApplicationInfo app_info = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .pApplicationName = "AuroraD3D12",
      .applicationVersion = 1,
      .pEngineName = "AuroraD3D12",
      .engineVersion = 1,
      .apiVersion = VK_API_VERSION_1_4,
   };
   VkInstanceCreateInfo inst_ci = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app_info,
   };

   VkResult res = hk_CreateInstance(&inst_ci, NULL, &dev->vk_instance);
   if (res != VK_SUCCESS) {
      app_info.apiVersion = VK_API_VERSION_1_3;
      res = hk_CreateInstance(&inst_ci, NULL, &dev->vk_instance);
      if (res != VK_SUCCESS) {
         aurora_d3d12_log("hk_CreateInstance failed: %d", (int)res);
         return false;
      }
   }

   struct hk_instance *hk_inst = hk_instance_from_handle(dev->vk_instance);
   dev->vki = &hk_inst->vk.dispatch_table;

   uint32_t pd_count = 8;
   VkPhysicalDevice pds[8];
   res = dev->vki->EnumeratePhysicalDevices(dev->vk_instance, &pd_count, pds);
   if ((res != VK_SUCCESS && res != VK_INCOMPLETE) || pd_count == 0) {
      aurora_d3d12_log("EnumeratePhysicalDevices failed: res=%d count=%u",
                       (int)res, pd_count);
      return false;
   }
   if (pd_count > ARRAY_SIZE(pds))
      pd_count = (uint32_t)ARRAY_SIZE(pds);

   struct agx_d3dkmt_pdev_candidate cands[8];
   for (uint32_t i = 0; i < pd_count; i++) {
      struct hk_physical_device *cand = hk_physical_device_from_handle(pds[i]);
      cands[i] = (struct agx_d3dkmt_pdev_candidate){
         .is_d3dkmt = cand->d3dkmt,
         .has_luid = cand->d3dkmt,
         .luid = cand->adapter_luid,
         .chip_id = cand->dev.params.chip_id,
         .gpu_generation = cand->dev.params.gpu_generation,
         .gpu_variant = cand->dev.params.gpu_variant,
         .gpu_revision = cand->dev.params.gpu_revision,
      };
   }
   const bool has_luid = dev->adapter && dev->adapter->has_luid;
   const struct agx_kmt_luid adapter_luid =
      has_luid ? dev->adapter->luid : (struct agx_kmt_luid){0, 0};
   const bool has_identity = dev->adapter && dev->adapter->has_identity;
   int chosen = agx_d3dkmt_select_pdev_luid(
      cands, pd_count, has_luid, adapter_luid, has_identity,
      has_identity ? dev->adapter->identity.chip_id : 0u,
      has_identity ? dev->adapter->identity.gpu_generation : 0u,
      has_identity ? dev->adapter->identity.gpu_variant : 0u,
      has_identity ? dev->adapter->identity.gpu_revision : 0u);
   if (chosen < 0) {
      aurora_d3d12_log("No VkPhysicalDevice matches adapter "
                       "luid=%08x:%08x(valid=%d) chip=0x%04x gen=%u var=0x%02x "
                       "rev=0x%02x (count=%u)",
                       (unsigned)adapter_luid.HighPart,
                       (unsigned)adapter_luid.LowPart, has_luid ? 1 : 0,
                       has_identity ? dev->adapter->identity.chip_id : 0u,
                       has_identity ? dev->adapter->identity.gpu_generation : 0u,
                       has_identity ? dev->adapter->identity.gpu_variant : 0u,
                       has_identity ? dev->adapter->identity.gpu_revision : 0u,
                       pd_count);
      return false;
   }
   dev->vk_pdev = pds[chosen];

   struct hk_physical_device *hk_pdev = hk_physical_device_from_handle(dev->vk_pdev);

   /* Query physical device properties (Vulkan version, subgroup, RT, AS). */
   VkPhysicalDeviceProperties base_props;
   memset(&base_props, 0, sizeof(base_props));
   hk_pdev->vk.dispatch_table.GetPhysicalDeviceProperties(dev->vk_pdev, &base_props);
   struct aurora_d3d12_vk_caps *caps = &dev->vk_caps;
   memset(caps, 0, sizeof(*caps));
   caps->api_version = base_props.apiVersion;
   caps->max_sampler_anisotropy =
      (uint32_t)base_props.limits.maxSamplerAnisotropy;
   caps->timestamp_period = base_props.limits.timestampPeriod;
   caps->subgroup_size = 32u;

   /* Discover all available Honeykrisp queue families (Direct / Compute / Copy). */
   uint32_t qf_count = 0;
   hk_pdev->vk.dispatch_table.GetPhysicalDeviceQueueFamilyProperties(
      dev->vk_pdev, &qf_count, NULL);
   if (qf_count > 8) qf_count = 8;
   VkQueueFamilyProperties qf_props[8];
   memset(qf_props, 0, sizeof(qf_props));
   if (qf_count > 0) {
      hk_pdev->vk.dispatch_table.GetPhysicalDeviceQueueFamilyProperties(
         dev->vk_pdev, &qf_count, qf_props);
   }

   uint32_t fam_direct = 0;
   uint32_t fam_compute = UINT32_MAX;
   uint32_t fam_copy = UINT32_MAX;
   for (uint32_t i = 0; i < qf_count; i++) {
      VkQueueFlags fl = qf_props[i].queueFlags;
      if (fl & VK_QUEUE_GRAPHICS_BIT)
         fam_direct = i;
      else if ((fl & VK_QUEUE_COMPUTE_BIT) && fam_compute == UINT32_MAX)
         fam_compute = i;
      else if ((fl & VK_QUEUE_TRANSFER_BIT) && !(fl & VK_QUEUE_COMPUTE_BIT) &&
               fam_copy == UINT32_MAX)
         fam_copy = i;
   }
   if (fam_compute == UINT32_MAX) fam_compute = fam_direct;
   if (fam_copy == UINT32_MAX) fam_copy = fam_compute;

   dev->vk_queue_family = fam_direct;
   caps->has_sparse_queue =
      (qf_count > fam_direct &&
       (qf_props[fam_direct].queueFlags & VK_QUEUE_SPARSE_BINDING_BIT) != 0);
   dev->qfam[AURORA_QCLASS_DIRECT] = fam_direct;
   dev->qfam[AURORA_QCLASS_COMPUTE] = fam_compute;
   dev->qfam[AURORA_QCLASS_COPY] = fam_copy;
   dev->qfam[AURORA_QCLASS_VIDEO_DECODE] = fam_copy;
   dev->qfam[AURORA_QCLASS_VIDEO_ENCODE] = fam_copy;

   /* Request queues across all distinct families (total <= 8 so every queue gets
    * a dedicated hardware WDDM context in Honeykrisp without emulated sharing). */
   static const float prios[AURORA_D3D12_MAX_QUEUES_PER_FAM] = {
      1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f
   };
   VkDeviceQueueCreateInfo qcis[AURORA_QCLASS_COUNT];
   uint32_t qci_count = 0;
   uint32_t fam_counts[8] = { 0 };

   if (qf_count > 0) {
      bool distinct_comp = (fam_compute != fam_direct);
      bool distinct_copy = (fam_copy != fam_direct && fam_copy != fam_compute);
      /* Keep total requested queues <= Borealis's independent kernel queue
       * budget (6 on D3DKMT: max_queues=32 / (1 + HK_QUEUE_SIBLINGS_MAX=4))
       * so Direct, Compute, and Copy queues each get a dedicated hardware
       * WDDM context instead of spilling Copy queues onto emulated sharing.
       * When distinct compute/copy families exist, request a single graphics
       * VkQueue so Honeykrisp enables single-queue geometry-heap slot leasing,
       * idle-slot trimming, and dynamic slot growth instead of permanently
       * pinning 8 full geometry-heap slots. Multi-DIRECT-queue Wait-before-
       * Signal chains stay deadlock-free via the async submit worker. */
      uint32_t want_dir = (distinct_comp && distinct_copy) ? 1u
                        : (distinct_comp || distinct_copy) ? 4u : 6u;
      uint32_t want_comp = distinct_comp ? 2u : 0u;
      uint32_t want_copy = distinct_copy ? 2u : 0u;

      fam_counts[fam_direct] = qf_props[fam_direct].queueCount < want_dir
                                  ? qf_props[fam_direct].queueCount : want_dir;
      if (fam_counts[fam_direct] == 0) fam_counts[fam_direct] = 1;

      if (distinct_comp) {
         fam_counts[fam_compute] = qf_props[fam_compute].queueCount < want_comp
                                      ? qf_props[fam_compute].queueCount : want_comp;
         if (fam_counts[fam_compute] == 0) fam_counts[fam_compute] = 1;
      }
      if (distinct_copy) {
         fam_counts[fam_copy] = qf_props[fam_copy].queueCount < want_copy
                                   ? qf_props[fam_copy].queueCount : want_copy;
         if (fam_counts[fam_copy] == 0) fam_counts[fam_copy] = 1;
      }

      for (uint32_t f = 0; f < qf_count && qci_count < AURORA_QCLASS_COUNT; f++) {
         if (fam_counts[f] > 0) {
            qcis[qci_count++] = (VkDeviceQueueCreateInfo){
               .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
               .queueFamilyIndex = f,
               .queueCount = fam_counts[f],
               .pQueuePriorities = prios,
            };
         }
      }
   }
   if (qci_count == 0) {
      fam_counts[0] = 1;
      qcis[qci_count++] = (VkDeviceQueueCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
         .queueFamilyIndex = 0,
         .queueCount = 1,
         .pQueuePriorities = prios,
      };
   }

   /* Query supported device extensions and enable every supported Honeykrisp ext. */
   uint32_t avail_count = 0;
   hk_pdev->vk.dispatch_table.EnumerateDeviceExtensionProperties(
      dev->vk_pdev, NULL, &avail_count, NULL);
   VkExtensionProperties *avail = avail_count
      ? (VkExtensionProperties *)calloc(avail_count, sizeof(*avail))
      : NULL;
   if (avail) {
      hk_pdev->vk.dispatch_table.EnumerateDeviceExtensionProperties(
         dev->vk_pdev, NULL, &avail_count, avail);
   }

   const char *exts[96];
   uint32_t ext_count = 0;
   const uint32_t max_exts = (uint32_t)(sizeof(exts) / sizeof(exts[0]));

   try_enable_ext(avail, avail_count, exts, &ext_count, max_exts,
                  VK_KHR_EXTERNAL_MEMORY_WIN32_EXTENSION_NAME);

   caps->ext_robustness2 =
      try_enable_ext(avail, avail_count, exts, &ext_count, max_exts,
                     VK_KHR_ROBUSTNESS_2_EXTENSION_NAME) ||
      try_enable_ext(avail, avail_count, exts, &ext_count, max_exts,
                     VK_EXT_ROBUSTNESS_2_EXTENSION_NAME);
   caps->ext_custom_border_color =
      try_enable_ext(avail, avail_count, exts, &ext_count, max_exts,
                     VK_EXT_CUSTOM_BORDER_COLOR_EXTENSION_NAME);
   caps->ext_vertex_attribute_divisor =
      try_enable_ext(avail, avail_count, exts, &ext_count, max_exts,
                     VK_KHR_VERTEX_ATTRIBUTE_DIVISOR_EXTENSION_NAME) ||
      try_enable_ext(avail, avail_count, exts, &ext_count, max_exts,
                     VK_EXT_VERTEX_ATTRIBUTE_DIVISOR_EXTENSION_NAME);
   caps->ext_eds1 = try_enable_ext(avail, avail_count, exts, &ext_count, max_exts,
                                   VK_EXT_EXTENDED_DYNAMIC_STATE_EXTENSION_NAME);
   caps->ext_eds2 = try_enable_ext(avail, avail_count, exts, &ext_count, max_exts,
                                   VK_EXT_EXTENDED_DYNAMIC_STATE_2_EXTENSION_NAME);
   caps->ext_eds3 = try_enable_ext(avail, avail_count, exts, &ext_count, max_exts,
                                   VK_EXT_EXTENDED_DYNAMIC_STATE_3_EXTENSION_NAME);
   caps->ext_transform_feedback =
      try_enable_ext(avail, avail_count, exts, &ext_count, max_exts,
                     VK_EXT_TRANSFORM_FEEDBACK_EXTENSION_NAME);
   caps->ext_conditional_rendering =
      try_enable_ext(avail, avail_count, exts, &ext_count, max_exts,
                     VK_EXT_CONDITIONAL_RENDERING_EXTENSION_NAME);
   caps->ext_sample_locations =
      try_enable_ext(avail, avail_count, exts, &ext_count, max_exts,
                     VK_EXT_SAMPLE_LOCATIONS_EXTENSION_NAME);
   caps->ext_buffer_marker =
      try_enable_ext(avail, avail_count, exts, &ext_count, max_exts,
                     VK_AMD_BUFFER_MARKER_EXTENSION_NAME);
   caps->ext_barycentric =
      try_enable_ext(avail, avail_count, exts, &ext_count, max_exts,
                     VK_KHR_FRAGMENT_SHADER_BARYCENTRIC_EXTENSION_NAME);
   caps->ext_descriptor_buffer =
      try_enable_ext(avail, avail_count, exts, &ext_count, max_exts,
                     VK_EXT_DESCRIPTOR_BUFFER_EXTENSION_NAME);
   caps->ext_unified_image_layouts =
      try_enable_ext(avail, avail_count, exts, &ext_count, max_exts,
                     VK_KHR_UNIFIED_IMAGE_LAYOUTS_EXTENSION_NAME);
   caps->ext_image_format_list =
      try_enable_ext(avail, avail_count, exts, &ext_count, max_exts,
                     VK_KHR_IMAGE_FORMAT_LIST_EXTENSION_NAME);
   caps->ext_dynamic_rendering_local_read =
      try_enable_ext(avail, avail_count, exts, &ext_count, max_exts,
                     VK_KHR_DYNAMIC_RENDERING_LOCAL_READ_EXTENSION_NAME);
   caps->ext_depth_stencil_resolve =
      try_enable_ext(avail, avail_count, exts, &ext_count, max_exts,
                     VK_KHR_DEPTH_STENCIL_RESOLVE_EXTENSION_NAME);
   caps->ext_nested_cmd_buffer =
      try_enable_ext(avail, avail_count, exts, &ext_count, max_exts,
                     VK_EXT_NESTED_COMMAND_BUFFER_EXTENSION_NAME);
   caps->ext_mesh_shader =
      try_enable_ext(avail, avail_count, exts, &ext_count, max_exts,
                     VK_EXT_MESH_SHADER_EXTENSION_NAME);
   const bool is_rt_gen =
      !dev->adapter || !dev->adapter->has_identity ||
      dev->adapter->identity.gpu_generation >= 15u;
   const bool want_rt = is_rt_gen && aurora_d3d12_dxr_env_enabled();
   caps->ext_deferred_host_ops =
      want_rt &&
      try_enable_ext(avail, avail_count, exts, &ext_count, max_exts,
                     VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME);
   caps->ext_accel_struct =
      caps->ext_deferred_host_ops &&
      try_enable_ext(avail, avail_count, exts, &ext_count, max_exts,
                     VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME);
   caps->ext_ray_query =
      caps->ext_accel_struct &&
      try_enable_ext(avail, avail_count, exts, &ext_count, max_exts,
                     VK_KHR_RAY_QUERY_EXTENSION_NAME);
   caps->ext_ray_tracing_pipeline =
      caps->ext_accel_struct &&
      try_enable_ext(avail, avail_count, exts, &ext_count, max_exts,
                     VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME);
   caps->ext_rt_maintenance1 =
      caps->ext_accel_struct &&
      try_enable_ext(avail, avail_count, exts, &ext_count, max_exts,
                     VK_KHR_RAY_TRACING_MAINTENANCE_1_EXTENSION_NAME);
   caps->ext_int_dot_product =
      try_enable_ext(avail, avail_count, exts, &ext_count, max_exts,
                     VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME);
   caps->ext_float_controls2 =
      try_enable_ext(avail, avail_count, exts, &ext_count, max_exts,
                     VK_KHR_SHADER_FLOAT_CONTROLS_2_EXTENSION_NAME);
   caps->ext_compute_derivatives =
      try_enable_ext(avail, avail_count, exts, &ext_count, max_exts,
                     VK_KHR_COMPUTE_SHADER_DERIVATIVES_EXTENSION_NAME);
   caps->ext_quad_control =
      try_enable_ext(avail, avail_count, exts, &ext_count, max_exts,
                     VK_KHR_SHADER_QUAD_CONTROL_EXTENSION_NAME);
   caps->ext_maximal_reconvergence =
      try_enable_ext(avail, avail_count, exts, &ext_count, max_exts,
                     VK_KHR_SHADER_MAXIMAL_RECONVERGENCE_EXTENSION_NAME);
   caps->ext_list_restart =
      try_enable_ext(avail, avail_count, exts, &ext_count, max_exts,
                     VK_EXT_PRIMITIVE_TOPOLOGY_LIST_RESTART_EXTENSION_NAME);
   caps->ext_depth_clip_enable =
      try_enable_ext(avail, avail_count, exts, &ext_count, max_exts,
                     VK_EXT_DEPTH_CLIP_ENABLE_EXTENSION_NAME);
   caps->ext_depth_bias_control =
      try_enable_ext(avail, avail_count, exts, &ext_count, max_exts,
                     VK_EXT_DEPTH_BIAS_CONTROL_EXTENSION_NAME);
   caps->ext_color_write_enable =
      try_enable_ext(avail, avail_count, exts, &ext_count, max_exts,
                     VK_EXT_COLOR_WRITE_ENABLE_EXTENSION_NAME);
   caps->ext_image_2d_view_of_3d =
      try_enable_ext(avail, avail_count, exts, &ext_count, max_exts,
                     VK_EXT_IMAGE_2D_VIEW_OF_3D_EXTENSION_NAME);
   caps->ext_sliced_view_of_3d =
      try_enable_ext(avail, avail_count, exts, &ext_count, max_exts,
                     VK_EXT_IMAGE_SLICED_VIEW_OF_3D_EXTENSION_NAME);
   caps->ext_4444_formats =
      try_enable_ext(avail, avail_count, exts, &ext_count, max_exts,
                     VK_EXT_4444_FORMATS_EXTENSION_NAME);
   caps->ext_shader_stencil_export =
      try_enable_ext(avail, avail_count, exts, &ext_count, max_exts,
                     VK_EXT_SHADER_STENCIL_EXPORT_EXTENSION_NAME);
   caps->ext_image_view_min_lod =
      try_enable_ext(avail, avail_count, exts, &ext_count, max_exts,
                     VK_EXT_IMAGE_VIEW_MIN_LOD_EXTENSION_NAME);
   caps->ext_conservative_rasterization =
      try_enable_ext(avail, avail_count, exts, &ext_count, max_exts,
                     VK_EXT_CONSERVATIVE_RASTERIZATION_EXTENSION_NAME);
   caps->ext_fragment_shader_interlock =
      try_enable_ext(avail, avail_count, exts, &ext_count, max_exts,
                     VK_EXT_FRAGMENT_SHADER_INTERLOCK_EXTENSION_NAME);
   caps->ext_shader_image_atomic_int64 =
      try_enable_ext(avail, avail_count, exts, &ext_count, max_exts,
                     VK_EXT_SHADER_IMAGE_ATOMIC_INT64_EXTENSION_NAME);
   caps->ext_device_generated_commands =
      try_enable_ext(avail, avail_count, exts, &ext_count, max_exts,
                     VK_EXT_DEVICE_GENERATED_COMMANDS_EXTENSION_NAME);
   /* Ensure core 1.2/1.3 extensions are also listed if advertised */
   try_enable_ext(avail, avail_count, exts, &ext_count, max_exts,
                  VK_KHR_DYNAMIC_RENDERING_EXTENSION_NAME);
   try_enable_ext(avail, avail_count, exts, &ext_count, max_exts,
                  VK_KHR_SYNCHRONIZATION_2_EXTENSION_NAME);
   try_enable_ext(avail, avail_count, exts, &ext_count, max_exts,
                  VK_KHR_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME);
   try_enable_ext(avail, avail_count, exts, &ext_count, max_exts,
                  VK_EXT_SCALAR_BLOCK_LAYOUT_EXTENSION_NAME);
   try_enable_ext(avail, avail_count, exts, &ext_count, max_exts,
                  VK_EXT_DESCRIPTOR_INDEXING_EXTENSION_NAME);
   try_enable_ext(avail, avail_count, exts, &ext_count, max_exts,
                  VK_KHR_SPIRV_1_4_EXTENSION_NAME);
   free(avail);

   /* Query extended properties (RT handles, AS alignment, sample locations, subgroups) */
   VkPhysicalDeviceProperties2 props2 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
   };
   VkPhysicalDeviceSubgroupProperties sg_props = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES,
   };
   chain_pnext((VkBaseOutStructure *)&props2, &sg_props);

   VkPhysicalDeviceRayTracingPipelinePropertiesKHR rt_props = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_PROPERTIES_KHR,
   };
   if (caps->ext_ray_tracing_pipeline)
      chain_pnext((VkBaseOutStructure *)&props2, &rt_props);

   VkPhysicalDeviceAccelerationStructurePropertiesKHR as_props = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR,
   };
   if (caps->ext_accel_struct)
      chain_pnext((VkBaseOutStructure *)&props2, &as_props);

   VkPhysicalDeviceSampleLocationsPropertiesEXT sl_props = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SAMPLE_LOCATIONS_PROPERTIES_EXT,
   };
   if (caps->ext_sample_locations)
      chain_pnext((VkBaseOutStructure *)&props2, &sl_props);

   VkPhysicalDeviceDeviceGeneratedCommandsPropertiesEXT dgc_props = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEVICE_GENERATED_COMMANDS_PROPERTIES_EXT,
   };
   if (caps->ext_device_generated_commands)
      chain_pnext((VkBaseOutStructure *)&props2, &dgc_props);

   hk_pdev->vk.dispatch_table.GetPhysicalDeviceProperties2(dev->vk_pdev, &props2);
   memcpy(dev->pipeline_cache_uuid, props2.properties.pipelineCacheUUID,
          VK_UUID_SIZE);
   caps->max_bound_descriptor_sets = props2.properties.limits.maxBoundDescriptorSets;
   if (caps->max_bound_descriptor_sets == 0)
      caps->max_bound_descriptor_sets = 8u;
   if (sg_props.subgroupSize > 0)
      caps->subgroup_size = sg_props.subgroupSize;
   if (caps->ext_ray_tracing_pipeline) {
      caps->rt_shader_group_handle_size = rt_props.shaderGroupHandleSize;
      caps->rt_shader_group_base_alignment = rt_props.shaderGroupBaseAlignment;
      caps->rt_shader_group_handle_alignment = rt_props.shaderGroupHandleAlignment;
   }
   if (caps->ext_accel_struct)
      caps->as_min_scratch_alignment = as_props.minAccelerationStructureScratchOffsetAlignment;
   if (caps->ext_sample_locations)
      caps->variable_sample_locations = sl_props.variableSampleLocations != VK_FALSE;
   if (caps->ext_device_generated_commands) {
      caps->dgc_max_sequences = dgc_props.maxIndirectSequenceCount;
      caps->dgc_max_tokens = dgc_props.maxIndirectCommandsTokenCount;
      caps->dgc_max_token_offset = dgc_props.maxIndirectCommandsTokenOffset;
      caps->dgc_max_stride = dgc_props.maxIndirectCommandsIndirectStride;
      caps->dgc_supported_stages = dgc_props.supportedIndirectCommandsShaderStages;
      caps->dgc_input_modes = dgc_props.supportedIndirectCommandsInputModes;
   }

   /* Query ALL supported features dynamically via GetPhysicalDeviceFeatures2 */
   VkPhysicalDeviceFeatures2 f2 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
   };
   VkPhysicalDeviceVulkan11Features f11 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
   };
   VkPhysicalDeviceVulkan12Features f12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
   };
   VkPhysicalDeviceVulkan13Features f13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
   };
   VkPhysicalDeviceVulkan14Features f14 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_FEATURES,
   };
   bool has_vk14 = (caps->api_version >= VK_API_VERSION_1_4);
   chain_pnext((VkBaseOutStructure *)&f2, &f11);
   chain_pnext((VkBaseOutStructure *)&f2, &f12);
   chain_pnext((VkBaseOutStructure *)&f2, &f13);
   if (has_vk14)
      chain_pnext((VkBaseOutStructure *)&f2, &f14);

   /* Extension feature structs (only non-1.4-promoted ones when has_vk14 is true) */
   VkPhysicalDeviceRobustness2FeaturesEXT f_rob2 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ROBUSTNESS_2_FEATURES_EXT,
   };
   VkPhysicalDeviceCustomBorderColorFeaturesEXT f_cbc = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUSTOM_BORDER_COLOR_FEATURES_EXT,
   };
   VkPhysicalDeviceVertexAttributeDivisorFeaturesKHR f_vad = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_FEATURES_KHR,
   };
   VkPhysicalDeviceExtendedDynamicStateFeaturesEXT f_eds1 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_FEATURES_EXT,
   };
   VkPhysicalDeviceExtendedDynamicState2FeaturesEXT f_eds2 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_2_FEATURES_EXT,
   };
   VkPhysicalDeviceExtendedDynamicState3FeaturesEXT f_eds3 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_FEATURES_EXT,
   };
   VkPhysicalDeviceTransformFeedbackFeaturesEXT f_xfb = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TRANSFORM_FEEDBACK_FEATURES_EXT,
   };
   VkPhysicalDeviceConditionalRenderingFeaturesEXT f_cond = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CONDITIONAL_RENDERING_FEATURES_EXT,
   };
   VkPhysicalDeviceFragmentShaderBarycentricFeaturesKHR f_bary = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADER_BARYCENTRIC_FEATURES_KHR,
   };
   VkPhysicalDeviceDescriptorBufferFeaturesEXT f_dbuf = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_FEATURES_EXT,
   };
   VkPhysicalDeviceUnifiedImageLayoutsFeaturesKHR f_uil = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_UNIFIED_IMAGE_LAYOUTS_FEATURES_KHR,
   };
   VkPhysicalDeviceDynamicRenderingLocalReadFeaturesKHR f_drlr = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_LOCAL_READ_FEATURES_KHR,
   };
   VkPhysicalDeviceNestedCommandBufferFeaturesEXT f_nested = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_NESTED_COMMAND_BUFFER_FEATURES_EXT,
   };
   VkPhysicalDeviceMeshShaderFeaturesEXT f_mesh = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT,
   };
   VkPhysicalDeviceAccelerationStructureFeaturesKHR f_as = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR,
   };
   VkPhysicalDeviceRayQueryFeaturesKHR f_rq = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR,
   };
   VkPhysicalDeviceRayTracingPipelineFeaturesKHR f_rtp = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR,
   };
   VkPhysicalDeviceRayTracingMaintenance1FeaturesKHR f_rtm1 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_MAINTENANCE_1_FEATURES_KHR,
   };
   VkPhysicalDeviceShaderFloatControls2FeaturesKHR f_fc2 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT_CONTROLS_2_FEATURES_KHR,
   };
   VkPhysicalDeviceComputeShaderDerivativesFeaturesKHR f_csd = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_FEATURES_KHR,
   };
   VkPhysicalDeviceShaderQuadControlFeaturesKHR f_quad = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_QUAD_CONTROL_FEATURES_KHR,
   };
   VkPhysicalDeviceShaderMaximalReconvergenceFeaturesKHR f_maxr = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MAXIMAL_RECONVERGENCE_FEATURES_KHR,
   };
   VkPhysicalDevicePrimitiveTopologyListRestartFeaturesEXT f_lr = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRIMITIVE_TOPOLOGY_LIST_RESTART_FEATURES_EXT,
   };
   VkPhysicalDeviceDepthClipEnableFeaturesEXT f_dce = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLIP_ENABLE_FEATURES_EXT,
   };
   VkPhysicalDeviceDepthBiasControlFeaturesEXT f_dbc = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_BIAS_CONTROL_FEATURES_EXT,
   };
   VkPhysicalDeviceColorWriteEnableFeaturesEXT f_cwe = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COLOR_WRITE_ENABLE_FEATURES_EXT,
   };
   VkPhysicalDeviceImage2DViewOf3DFeaturesEXT f_2d3d = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_2D_VIEW_OF_3D_FEATURES_EXT,
   };
   VkPhysicalDeviceImageSlicedViewOf3DFeaturesEXT f_s3d = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_SLICED_VIEW_OF_3D_FEATURES_EXT,
   };
   VkPhysicalDevice4444FormatsFeaturesEXT f_4444 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_4444_FORMATS_FEATURES_EXT,
   };
   VkPhysicalDeviceImageViewMinLodFeaturesEXT f_min_lod = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_VIEW_MIN_LOD_FEATURES_EXT,
   };
   VkPhysicalDeviceFragmentShaderInterlockFeaturesEXT f_fsi = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADER_INTERLOCK_FEATURES_EXT,
   };
   VkPhysicalDeviceShaderImageAtomicInt64FeaturesEXT f_img_i64 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_IMAGE_ATOMIC_INT64_FEATURES_EXT,
   };
   VkPhysicalDeviceDeviceGeneratedCommandsFeaturesEXT f_dgc = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEVICE_GENERATED_COMMANDS_FEATURES_EXT,
   };

   if (caps->ext_robustness2) chain_pnext((VkBaseOutStructure *)&f2, &f_rob2);
   if (caps->ext_custom_border_color) chain_pnext((VkBaseOutStructure *)&f2, &f_cbc);
   if (!has_vk14 && caps->ext_vertex_attribute_divisor)
      chain_pnext((VkBaseOutStructure *)&f2, &f_vad);
   if (caps->ext_eds1) chain_pnext((VkBaseOutStructure *)&f2, &f_eds1);
   if (caps->ext_eds2) chain_pnext((VkBaseOutStructure *)&f2, &f_eds2);
   if (caps->ext_eds3) chain_pnext((VkBaseOutStructure *)&f2, &f_eds3);
   if (caps->ext_transform_feedback) chain_pnext((VkBaseOutStructure *)&f2, &f_xfb);
   if (caps->ext_conditional_rendering) chain_pnext((VkBaseOutStructure *)&f2, &f_cond);
   if (caps->ext_barycentric) chain_pnext((VkBaseOutStructure *)&f2, &f_bary);
   if (caps->ext_descriptor_buffer) chain_pnext((VkBaseOutStructure *)&f2, &f_dbuf);
   if (caps->ext_unified_image_layouts) chain_pnext((VkBaseOutStructure *)&f2, &f_uil);
   if (!has_vk14 && caps->ext_dynamic_rendering_local_read)
      chain_pnext((VkBaseOutStructure *)&f2, &f_drlr);
   if (caps->ext_nested_cmd_buffer) chain_pnext((VkBaseOutStructure *)&f2, &f_nested);
   if (caps->ext_mesh_shader) chain_pnext((VkBaseOutStructure *)&f2, &f_mesh);
   if (caps->ext_accel_struct) chain_pnext((VkBaseOutStructure *)&f2, &f_as);
   if (caps->ext_ray_query) chain_pnext((VkBaseOutStructure *)&f2, &f_rq);
   if (caps->ext_ray_tracing_pipeline) chain_pnext((VkBaseOutStructure *)&f2, &f_rtp);
   if (caps->ext_rt_maintenance1) chain_pnext((VkBaseOutStructure *)&f2, &f_rtm1);
   if (!has_vk14 && caps->ext_float_controls2)
      chain_pnext((VkBaseOutStructure *)&f2, &f_fc2);
   if (caps->ext_compute_derivatives) chain_pnext((VkBaseOutStructure *)&f2, &f_csd);
   if (caps->ext_quad_control) chain_pnext((VkBaseOutStructure *)&f2, &f_quad);
   if (caps->ext_maximal_reconvergence) chain_pnext((VkBaseOutStructure *)&f2, &f_maxr);
   if (caps->ext_list_restart) chain_pnext((VkBaseOutStructure *)&f2, &f_lr);
   if (caps->ext_depth_clip_enable) chain_pnext((VkBaseOutStructure *)&f2, &f_dce);
   if (caps->ext_depth_bias_control) chain_pnext((VkBaseOutStructure *)&f2, &f_dbc);
   if (caps->ext_color_write_enable) chain_pnext((VkBaseOutStructure *)&f2, &f_cwe);
   if (caps->ext_image_2d_view_of_3d) chain_pnext((VkBaseOutStructure *)&f2, &f_2d3d);
   if (caps->ext_sliced_view_of_3d) chain_pnext((VkBaseOutStructure *)&f2, &f_s3d);
   if (caps->ext_4444_formats) chain_pnext((VkBaseOutStructure *)&f2, &f_4444);
   if (caps->ext_image_view_min_lod) chain_pnext((VkBaseOutStructure *)&f2, &f_min_lod);
   if (caps->ext_fragment_shader_interlock) chain_pnext((VkBaseOutStructure *)&f2, &f_fsi);
   if (caps->ext_shader_image_atomic_int64) chain_pnext((VkBaseOutStructure *)&f2, &f_img_i64);
   if (caps->ext_device_generated_commands) chain_pnext((VkBaseOutStructure *)&f2, &f_dgc);

   hk_pdev->vk.dispatch_table.GetPhysicalDeviceFeatures2(dev->vk_pdev, &f2);

   /* D3D12 defines out-of-bounds view access: reads return zero, writes are
    * dropped (test_buffers_oob_behavior*, test_uav_robustness_*), and
    * vkd3d-proton gets that from robustness2. Keep both on unless
    * AURORA_D3D12_ROBUST_BUFFERS=0 / AURORA_D3D12_ROBUST_IMAGES=0 asks for the
    * overhead-free behavior. robustBufferAccess2 requires robustBufferAccess. */
   const bool rob_buf = caps->ext_robustness2 && f_rob2.robustBufferAccess2 &&
                        f2.features.robustBufferAccess &&
                        aurora_d3d12_env_bool("AURORA_D3D12_ROBUST_BUFFERS", true);
   const bool rob_img = caps->ext_robustness2 && f_rob2.robustImageAccess2 &&
                        aurora_d3d12_env_bool("AURORA_D3D12_ROBUST_IMAGES", true);

   /* Keep queried Borealis sparse residency features enabled (real VA-only
    * CreateReservedResource + vkQueueBindSparse whenever supported); only
    * disable capture-replay bits. */
   f2.features.robustBufferAccess = rob_buf ? VK_TRUE : VK_FALSE;
   f12.bufferDeviceAddressCaptureReplay = VK_FALSE;
   f12.bufferDeviceAddressMultiDevice = VK_FALSE;
   f13.robustImageAccess = rob_img ? f13.robustImageAccess : VK_FALSE;
   f_rob2.robustBufferAccess2 = rob_buf ? VK_TRUE : VK_FALSE;
   f_rob2.robustImageAccess2 = rob_img ? VK_TRUE : VK_FALSE;
   aurora_d3d12_log("robustness2: buffers=%d images=%d null_descriptor=%d",
                    rob_buf, rob_img,
                    caps->ext_robustness2 && f_rob2.nullDescriptor);
   f_dbuf.descriptorBufferCaptureReplay = VK_FALSE;
   f_as.accelerationStructureCaptureReplay = VK_FALSE;
   /* rayTracingPipelineShaderGroupHandleCaptureReplay stays as queried:
    * aurora_d3d12_rt_pipeline.c gives every DXR shader identifier a
    * process-unique replay handle so collections and the pipelines built
    * from them return the same identifier. */
   f_rtp.rayTracingPipelineShaderGroupHandleCaptureReplayMixed = VK_FALSE;

   /* Record verified capabilities */
   caps->shader_float16 = f12.shaderFloat16 != VK_FALSE;
   caps->shader_int16 = f2.features.shaderInt16 != VK_FALSE;
   caps->shader_int8 = f12.shaderInt8 != VK_FALSE;
   caps->shader_int64 = f2.features.shaderInt64 != VK_FALSE;
   caps->storage_16bit = f11.storageBuffer16BitAccess != VK_FALSE &&
                         f11.uniformAndStorageBuffer16BitAccess != VK_FALSE;
   caps->storage_io_16bit = f11.storageInputOutput16 != VK_FALSE;
   caps->multiview = f11.multiview != VK_FALSE;
   caps->draw_indirect_count = f12.drawIndirectCount != VK_FALSE;
   caps->scalar_block_layout = f12.scalarBlockLayout != VK_FALSE;
   caps->buffer_device_address = f12.bufferDeviceAddress != VK_FALSE;
   caps->descriptor_indexing = f12.descriptorIndexing != VK_FALSE;
   caps->timeline_semaphore = f12.timelineSemaphore != VK_FALSE;
   caps->host_query_reset = f12.hostQueryReset != VK_FALSE;
   caps->separate_depth_stencil_layouts = f12.separateDepthStencilLayouts != VK_FALSE;
   caps->imageless_framebuffer = f12.imagelessFramebuffer != VK_FALSE;
   caps->subgroup_extended_types = f12.shaderSubgroupExtendedTypes != VK_FALSE;
   caps->shared_int64_atomics = f12.shaderSharedInt64Atomics != VK_FALSE;
   caps->buffer_int64_atomics = f12.shaderBufferInt64Atomics != VK_FALSE;
   caps->image_int64_atomics =
      caps->ext_shader_image_atomic_int64 &&
      f_img_i64.shaderImageInt64Atomics != VK_FALSE;
   caps->sparse_binding = f2.features.sparseBinding != VK_FALSE;
   caps->sparse_residency_buffer = f2.features.sparseResidencyBuffer != VK_FALSE;
   caps->sparse_residency_image_2d = f2.features.sparseResidencyImage2D != VK_FALSE;
   caps->sparse_residency_image_3d = f2.features.sparseResidencyImage3D != VK_FALSE;
   caps->sparse_residency_aliased = f2.features.sparseResidencyAliased != VK_FALSE;
   caps->shader_resource_residency = f2.features.shaderResourceResidency != VK_FALSE;
   caps->dynamic_rendering = f13.dynamicRendering != VK_FALSE;
   caps->synchronization2 = f13.synchronization2 != VK_FALSE;
   caps->demote_to_helper = f13.shaderDemoteToHelperInvocation != VK_FALSE;
   caps->inline_uniform_block = f13.inlineUniformBlock != VK_FALSE;
   caps->maintenance4 = f13.maintenance4 != VK_FALSE;
   caps->depth_bounds = f2.features.depthBounds != VK_FALSE;
   caps->logic_op = f2.features.logicOp != VK_FALSE;
   caps->dual_src_blend = f2.features.dualSrcBlend != VK_FALSE;
   caps->independent_blend = f2.features.independentBlend != VK_FALSE;
   caps->geometry_shader = f2.features.geometryShader != VK_FALSE;
   caps->tessellation_shader = f2.features.tessellationShader != VK_FALSE;
   caps->sampler_anisotropy = f2.features.samplerAnisotropy != VK_FALSE;
   caps->image_cube_array = f2.features.imageCubeArray != VK_FALSE;
   caps->multi_draw_indirect = f2.features.multiDrawIndirect != VK_FALSE;
   caps->draw_indirect_first_instance = f2.features.drawIndirectFirstInstance != VK_FALSE;
   caps->occlusion_query_precise = f2.features.occlusionQueryPrecise != VK_FALSE;
   caps->pipeline_statistics_query = f2.features.pipelineStatisticsQuery != VK_FALSE;
   caps->fragment_stores_and_atomics = f2.features.fragmentStoresAndAtomics != VK_FALSE;
   caps->vertex_stores_and_atomics = f2.features.vertexPipelineStoresAndAtomics != VK_FALSE;
   caps->storage_image_read_without_format =
      f2.features.shaderStorageImageReadWithoutFormat != VK_FALSE;
   caps->storage_image_write_without_format =
      f2.features.shaderStorageImageWriteWithoutFormat != VK_FALSE;

   caps->null_descriptor = caps->ext_robustness2 && f_rob2.nullDescriptor != VK_FALSE;
   caps->ext_custom_border_color =
      caps->ext_custom_border_color && f_cbc.customBorderColors != VK_FALSE;
   caps->ext_vertex_attribute_divisor =
      has_vk14 ? (f14.vertexAttributeInstanceRateDivisor != VK_FALSE)
               : (caps->ext_vertex_attribute_divisor &&
                  f_vad.vertexAttributeInstanceRateDivisor != VK_FALSE);
   caps->ext_transform_feedback =
      caps->ext_transform_feedback && f_xfb.transformFeedback != VK_FALSE;
   caps->ext_conditional_rendering =
      caps->ext_conditional_rendering && f_cond.conditionalRendering != VK_FALSE;
   caps->ext_barycentric =
      caps->ext_barycentric && f_bary.fragmentShaderBarycentric != VK_FALSE;
   caps->ext_descriptor_buffer =
      caps->ext_descriptor_buffer && f_dbuf.descriptorBuffer != VK_FALSE;
   caps->ext_eds2_patch_control_points =
      caps->ext_eds2 && f_eds2.extendedDynamicState2PatchControlPoints != VK_FALSE;
   caps->ext_mesh_shader = caps->ext_mesh_shader && f_mesh.meshShader != VK_FALSE;
   caps->ext_task_shader = caps->ext_mesh_shader && f_mesh.taskShader != VK_FALSE;
   caps->mesh_shader_queries =
      caps->ext_mesh_shader && f_mesh.meshShaderQueries != VK_FALSE;
   caps->ext_accel_struct = caps->ext_accel_struct && f_as.accelerationStructure != VK_FALSE;
   caps->ext_ray_query = caps->ext_ray_query && f_rq.rayQuery != VK_FALSE;
   caps->ext_ray_tracing_pipeline =
      caps->ext_ray_tracing_pipeline && f_rtp.rayTracingPipeline != VK_FALSE;
   caps->ext_rt_maintenance1 =
      caps->ext_rt_maintenance1 &&
      f_rtm1.rayTracingMaintenance1 != VK_FALSE &&
      f_rtm1.rayTracingPipelineTraceRaysIndirect2 != VK_FALSE;
   caps->ext_float_controls2 =
      has_vk14 ? (f14.shaderFloatControls2 != VK_FALSE)
               : (caps->ext_float_controls2 && f_fc2.shaderFloatControls2 != VK_FALSE);
   caps->ext_compute_derivatives =
      caps->ext_compute_derivatives &&
      (f_csd.computeDerivativeGroupQuads != VK_FALSE ||
       f_csd.computeDerivativeGroupLinear != VK_FALSE);
   caps->ext_quad_control =
      caps->ext_quad_control && f_quad.shaderQuadControl != VK_FALSE;
   caps->ext_maximal_reconvergence =
      caps->ext_maximal_reconvergence && f_maxr.shaderMaximalReconvergence != VK_FALSE;
   caps->ext_list_restart =
      caps->ext_list_restart && f_lr.primitiveTopologyListRestart != VK_FALSE;
   caps->ext_depth_clip_enable =
      caps->ext_depth_clip_enable && f_dce.depthClipEnable != VK_FALSE;
   caps->ext_depth_bias_control =
      caps->ext_depth_bias_control && f_dbc.depthBiasControl != VK_FALSE;
   caps->ext_image_2d_view_of_3d =
      caps->ext_image_2d_view_of_3d && f_2d3d.image2DViewOf3D != VK_FALSE;
   caps->ext_sliced_view_of_3d =
      caps->ext_sliced_view_of_3d && f_s3d.imageSlicedViewOf3D != VK_FALSE;
   caps->ext_4444_formats =
      caps->ext_4444_formats && f_4444.formatA4R4G4B4 != VK_FALSE;
   caps->ext_image_view_min_lod =
      caps->ext_image_view_min_lod && f_min_lod.minLod != VK_FALSE;
   caps->eds3_conservative_rasterization_mode =
      caps->ext_eds3 &&
      f_eds3.extendedDynamicState3ConservativeRasterizationMode != VK_FALSE;
   caps->ext_fragment_shader_interlock =
      caps->ext_fragment_shader_interlock &&
      f_fsi.fragmentShaderPixelInterlock != VK_FALSE &&
      f_fsi.fragmentShaderSampleInterlock != VK_FALSE;
   caps->ext_device_generated_commands =
      caps->ext_device_generated_commands &&
      f_dgc.deviceGeneratedCommands != VK_FALSE;

   VkDeviceCreateInfo dci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &f2,
      .queueCreateInfoCount = qci_count,
      .pQueueCreateInfos = qcis,
      .enabledExtensionCount = ext_count,
      .ppEnabledExtensionNames = exts,
   };

   /* First attempt: direct runtime-device bridge sharing D3D12Core's WDDM VM. */
   agx_bridge_vma_set_partition(1u);
   hk_set_thread_rt_bridge(&dev->bridge);
   res = hk_pdev->vk.dispatch_table.CreateDevice(dev->vk_pdev, &dci, NULL,
                                                 &dev->vk_device);
   if (res != VK_SUCCESS &&
       (caps->ext_deferred_host_ops || caps->ext_accel_struct ||
        caps->ext_ray_query || caps->ext_ray_tracing_pipeline ||
        caps->ext_rt_maintenance1)) {
      /* Another live device in this process may already own the single fixed
       * ray-query / vertex-directory VA window (agx_bridge_vma). Retry on the
       * direct runtime bridge WITHOUT RT extensions before falling back to
       * standalone winsys so multi-device apps never lose shared VM heaps. */
      uint32_t filtered_count = 0;
      for (uint32_t i = 0; i < ext_count; i++) {
         if (strcmp(exts[i], VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME) == 0 ||
             strcmp(exts[i], VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME) == 0 ||
             strcmp(exts[i], VK_KHR_RAY_QUERY_EXTENSION_NAME) == 0 ||
             strcmp(exts[i], VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME) == 0 ||
             strcmp(exts[i], VK_KHR_RAY_TRACING_MAINTENANCE_1_EXTENSION_NAME) == 0)
            continue;
         exts[filtered_count++] = exts[i];
      }
      ext_count = filtered_count;
      dci.enabledExtensionCount = ext_count;

      /* Unlink RT feature structs from f2's pNext chain. */
      VkBaseOutStructure *prev = (VkBaseOutStructure *)&f2;
      while (prev && prev->pNext) {
         VkBaseOutStructure *cur = prev->pNext;
         if (cur->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR ||
             cur->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR ||
             cur->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR ||
             cur->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_MAINTENANCE_1_FEATURES_KHR) {
            prev->pNext = cur->pNext;
         } else {
            prev = cur;
         }
      }
      caps->ext_deferred_host_ops = false;
      caps->ext_accel_struct = false;
      caps->ext_ray_query = false;
      caps->ext_ray_tracing_pipeline = false;
      caps->ext_rt_maintenance1 = false;

      aurora_d3d12_log("hk_CreateDevice bridge with RT failed (%d); "
                       "retrying direct RT bridge without RT extensions",
                       (int)res);
      agx_bridge_vma_set_partition(1u);
      hk_set_thread_rt_bridge(&dev->bridge);
      res = hk_pdev->vk.dispatch_table.CreateDevice(dev->vk_pdev, &dci, NULL,
                                                    &dev->vk_device);
   }
   if (res == VK_SUCCESS) {
      dev->hk_using_rt_bridge = true;
      aurora_d3d12_log("hk_CreateDevice SUCCEEDED (vk 0x%x, exts=%u, qfams=%u, rt=%d, mesh=%d)",
                       caps->api_version, ext_count, qci_count,
                       caps->ext_ray_tracing_pipeline ? 1 : 0,
                       caps->ext_mesh_shader ? 1 : 0);
   } else {
      aurora_d3d12_log("hk_CreateDevice via direct RT bridge failed (%d); "
                       "retrying standalone D3DKMT winsys", (int)res);
      hk_set_thread_rt_bridge(NULL);
      res = hk_pdev->vk.dispatch_table.CreateDevice(dev->vk_pdev, &dci, NULL,
                                                    &dev->vk_device);
      if (res != VK_SUCCESS) {
         aurora_d3d12_log("hk_CreateDevice standalone ALSO failed (%d)", (int)res);
         return false;
      }
      dev->hk_using_rt_bridge = false;
   }

   struct hk_device *hk_dev = hk_device_from_handle(dev->vk_device);
   if (hk_dev)
      hk_dev->d3d12_finite_float_clamp = true;
   dev->vkt_storage = hk_dev->vk.dispatch_table;
   dev->real_create_graphics_pipelines =
      hk_dev->vk.dispatch_table.CreateGraphicsPipelines;
   dev->vkt_storage.CreateGraphicsPipelines =
      aurora_d3d12_wrap_create_graphics_pipelines;
   dev->vkt = &dev->vkt_storage;

   /* Retrieve handles for ALL created queues across Direct / Compute / Copy families */
   for (uint32_t c = 0; c < AURORA_QCLASS_COUNT; c++) {
      uint32_t fam = dev->qfam[c];
      uint32_t cnt = fam_counts[fam];
      if (cnt == 0) cnt = 1;
      if (cnt > AURORA_D3D12_MAX_QUEUES_PER_FAM)
         cnt = AURORA_D3D12_MAX_QUEUES_PER_FAM;
      dev->qcount[c] = cnt;
      dev->qnext[c] = 0;
      for (uint32_t q = 0; q < cnt; q++) {
         VkQueue vkq = VK_NULL_HANDLE;
         dev->vkt->GetDeviceQueue(dev->vk_device, fam, q, &vkq);
         dev->vk_queues[c][q] = vkq;
         /* When Borealis exposes a single queue family/queue or shares a
          * backing kernel queue via vk_queue_set_emulated(), multiple D3D12
          * queue classes (Direct, Compute, Copy) can alias the same underlying
          * real_queue. Share ONE SRWLOCK per distinct real_queue so concurrent
          * submissions never race inside hk_queue_submit/d3dkmt_flush. */
         struct vk_queue *vk_q = vk_queue_from_handle(vkq);
         struct vk_queue *real_q = (vk_q && vk_q->real_queue) ? vk_q->real_queue : vk_q;
         SRWLOCK *shared_lock = NULL;
         uint32_t shared_tidx = 0;
         for (uint32_t pc = 0; pc <= c && !shared_lock; pc++) {
            uint32_t limit = (pc < c) ? dev->qcount[pc] : q;
            for (uint32_t pq = 0; pq < limit; pq++) {
               if (!dev->vk_queues[pc][pq] || !dev->vk_queue_lock_ptrs[pc][pq])
                  continue;
               struct vk_queue *pvk_q = vk_queue_from_handle(dev->vk_queues[pc][pq]);
               struct vk_queue *preal_q = (pvk_q && pvk_q->real_queue) ? pvk_q->real_queue : pvk_q;
               if (preal_q == real_q) {
                  shared_lock = dev->vk_queue_lock_ptrs[pc][pq];
                  shared_tidx = dev->vk_queue_retire_idx[pc][pq];
                  break;
               }
            }
         }
         if (shared_lock) {
            dev->vk_queue_lock_ptrs[c][q] = shared_lock;
            dev->vk_queue_retire_idx[c][q] = shared_tidx;
         } else {
            InitializeSRWLock(&dev->vk_queue_locks[c][q]);
            dev->vk_queue_lock_ptrs[c][q] = &dev->vk_queue_locks[c][q];
            uint32_t tidx = dev->retire_timeline_count++;
            dev->vk_queue_retire_idx[c][q] = tidx;
            struct aurora_d3d12_retire_timeline *tl = &dev->retire_timelines[tidx];
            memset(tl, 0, sizeof(*tl));
            InitializeSRWLock(&tl->prep_lock);
            tl->active_preps = tl->inline_preps;
            tl->active_prep_cap = AURORA_RETIRE_INLINE_PREPS;
            VkSemaphoreTypeCreateInfo stci = {
               .sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
               .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE,
               .initialValue = 0,
            };
            VkSemaphoreCreateInfo sci = {
               .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
               .pNext = &stci,
            };
            VkSemaphore sem = VK_NULL_HANDLE;
            if (dev->vkt->CreateSemaphore(dev->vk_device, &sci, NULL, &sem) == VK_SUCCESS)
               tl->sem = sem;
         }
      }
   }
   dev->vk_queue = dev->vk_queues[AURORA_QCLASS_DIRECT][0];

   VkPhysicalDeviceMemoryProperties mp;
   memset(&mp, 0, sizeof(mp));
   hk_pdev->vk.dispatch_table.GetPhysicalDeviceMemoryProperties(dev->vk_pdev, &mp);

   dev->mem_type_local_import = 0;
   dev->mem_type_device = 0;
   dev->mem_type_upload = 0;
   dev->mem_type_readback = 0;

   bool found_import = false;
   bool found_upload = false;
   bool found_readback = false;
   for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
      VkMemoryPropertyFlags pf = mp.memoryTypes[i].propertyFlags;
      if (!found_import &&
          (pf & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) &&
          !(pf & VK_MEMORY_PROPERTY_HOST_CACHED_BIT)) {
         dev->mem_type_local_import = i;
         dev->mem_type_device = i;
         found_import = true;
      }
      if (!found_upload &&
          (pf & (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                 VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) ==
             (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
              VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) &&
          !(pf & VK_MEMORY_PROPERTY_HOST_CACHED_BIT)) {
         dev->mem_type_upload = i;
         found_upload = true;
      }
      if (!found_readback &&
          (pf & (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                 VK_MEMORY_PROPERTY_HOST_CACHED_BIT)) ==
             (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
              VK_MEMORY_PROPERTY_HOST_CACHED_BIT)) {
         dev->mem_type_readback = i;
         found_readback = true;
      }
   }

   /* Shared empty descriptor set layout, default sampler, cache, fallback pool. */
   VkDescriptorSetLayoutCreateInfo dsl_ci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
   };
   dev->vkt->CreateDescriptorSetLayout(dev->vk_device, &dsl_ci, NULL,
                                       &dev->empty_dsl);

   if (caps->descriptor_indexing) {
      static const VkDescriptorType kBindlessTypes[AURORA_BINDLESS_SLOT_COUNT] = {
         [AURORA_BINDLESS_UBO]           = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
         [AURORA_BINDLESS_SSBO]          = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
         [AURORA_BINDLESS_SAMPLED_IMAGE] = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
         [AURORA_BINDLESS_STORAGE_IMAGE] = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
         [AURORA_BINDLESS_SAMPLER]       = VK_DESCRIPTOR_TYPE_SAMPLER,
         [AURORA_BINDLESS_UTB]           = VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
         [AURORA_BINDLESS_STB]           = VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER,
         [AURORA_BINDLESS_ACCEL]         = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
      };
      VkShaderStageFlags all_stages =
         VK_SHADER_STAGE_ALL_GRAPHICS | VK_SHADER_STAGE_COMPUTE_BIT;
      if (caps->ext_mesh_shader)
         all_stages |= VK_SHADER_STAGE_TASK_BIT_EXT | VK_SHADER_STAGE_MESH_BIT_EXT;
      if (caps->ext_ray_tracing_pipeline) {
         all_stages |= VK_SHADER_STAGE_RAYGEN_BIT_KHR |
                       VK_SHADER_STAGE_ANY_HIT_BIT_KHR |
                       VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR |
                       VK_SHADER_STAGE_MISS_BIT_KHR |
                       VK_SHADER_STAGE_INTERSECTION_BIT_KHR |
                       VK_SHADER_STAGE_CALLABLE_BIT_KHR;
      }
      VkDescriptorBindingFlags bf =
         VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT |
         VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT |
         VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT |
         VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT;
      VkDescriptorSetLayoutBindingFlagsCreateInfo bf_ci = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
         .bindingCount = 1,
         .pBindingFlags = &bf,
      };
      for (uint32_t s = 0; s < AURORA_BINDLESS_SLOT_COUNT; s++) {
         if (s == AURORA_BINDLESS_ACCEL && !caps->ext_accel_struct)
            continue;
         VkDescriptorSetLayoutBinding b = {
            .binding = 0,
            .descriptorType = kBindlessTypes[s],
            .descriptorCount = AURORA_D3D12_MAX_BINDLESS_COUNT,
            .stageFlags = all_stages,
            .pImmutableSamplers = NULL,
         };
         VkDescriptorSetLayoutCreateInfo bdsl_ci = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            .pNext = &bf_ci,
            .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT,
            .bindingCount = 1,
            .pBindings = &b,
         };
         dev->vkt->CreateDescriptorSetLayout(dev->vk_device, &bdsl_ci, NULL,
                                             &dev->bindless_dsl[s]);
      }
   }

   VkSamplerCreateInfo sci = {
      .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
      .magFilter = VK_FILTER_LINEAR,
      .minFilter = VK_FILTER_LINEAR,
      .mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR,
      .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
      .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
      .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
      .maxLod = VK_LOD_CLAMP_NONE,
   };
   dev->vkt->CreateSampler(dev->vk_device, &sci, NULL, &dev->default_sampler);

   InitializeSRWLock(&dev->pipeline_cache_lock);
   VkPipelineCacheCreateInfo pc_ci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
   };
   dev->vkt->CreatePipelineCache(dev->vk_device, &pc_ci, NULL,
                                 &dev->pipeline_cache);

   VkDescriptorPoolSize pool_sizes[8] = {
      { VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1024 },
      { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2048 },
      { VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1024 },
      { VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1024 },
      { VK_DESCRIPTOR_TYPE_SAMPLER, 512 },
      { VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 512 },
      { VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, 512 },
      { VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 64 },
   };
   uint32_t ps_count = caps->ext_accel_struct ? 8u : 7u;
   VkDescriptorPoolCreateInfo dp_ci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT |
               VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT,
      .maxSets = 1024,
      .poolSizeCount = ps_count,
      .pPoolSizes = pool_sizes,
   };
   dev->vkt->CreateDescriptorPool(dev->vk_device, &dp_ci, NULL,
                                  &dev->fallback_desc_pool);
   if (dev->fallback_desc_pool && dev->empty_dsl) {
      VkDescriptorSetAllocateInfo eai = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
         .descriptorPool = dev->fallback_desc_pool,
         .descriptorSetCount = 1,
         .pSetLayouts = &dev->empty_dsl,
      };
      dev->vkt->AllocateDescriptorSets(dev->vk_device, &eai, &dev->empty_dset);
   }

   /* Zeroed 256-byte dummy buffer for null VBVs (test_null_vbv) and fallback reads */
   VkBufferCreateInfo zb_ci = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = 256u,
      .usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
               VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
               VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT |
               VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
               VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT |
               VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT |
               VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
               VK_BUFFER_USAGE_TRANSFER_DST_BIT,
      .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
   };
   if (dev->vkt->CreateBuffer(dev->vk_device, &zb_ci, NULL, &dev->zero_buf) == VK_SUCCESS) {
      VkMemoryRequirements zmr;
      dev->vkt->GetBufferMemoryRequirements(dev->vk_device, dev->zero_buf, &zmr);
      VkMemoryAllocateInfo zmai = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
         .allocationSize = zmr.size < 4096u ? 4096u : zmr.size,
         .memoryTypeIndex = dev->mem_type_upload,
      };
      if (dev->vkt->AllocateMemory(dev->vk_device, &zmai, NULL, &dev->zero_buf_mem) == VK_SUCCESS) {
         dev->vkt->BindBufferMemory(dev->vk_device, dev->zero_buf, dev->zero_buf_mem, 0);
         void *zptr = NULL;
         if (dev->vkt->MapMemory(dev->vk_device, dev->zero_buf_mem, 0, 256u, 0, &zptr) == VK_SUCCESS && zptr) {
            memset(zptr, 0, 256u);
            aurora_d3d12_cpu_dsb();
            dev->vkt->UnmapMemory(dev->vk_device, dev->zero_buf_mem);
         }
         VkBufferViewCreateInfo bvci = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO,
            .buffer = dev->zero_buf,
            .format = VK_FORMAT_R32_UINT,
            .offset = 0,
            .range = 256u,
         };
         dev->vkt->CreateBufferView(dev->vk_device, &bvci, NULL, &dev->zero_buf_view_r32u);
      }
   }

   InitializeSRWLock(&dev->uav_clear.lock);
   dev->hk_ready = true;
   aurora_d3d12_shader_cache_init(dev);
   return true;
}

/* =========================================================================
 * D3D12DDI_ADAPTERFUNCS callbacks
 * ========================================================================= */
static SIZE_T APIENTRY
aurora_d3d12_CalcPrivateDeviceSize(
   D3D12DDI_HADAPTER hAdapter,
   CONST D3D12DDIARG_CALCPRIVATEDEVICESIZE *pArgs)
{
   (void)hAdapter;
   (void)pArgs;
   return sizeof(struct aurora_d3d12_device);
}

static HRESULT APIENTRY
aurora_d3d12_CreateDevice(
   D3D12DDI_HADAPTER hAdapter,
   CONST D3D12DDIARG_CREATEDEVICE_0003 *pArgs)
{
   struct aurora_d3d12_adapter *adapter =
      (struct aurora_d3d12_adapter *)hAdapter.pDrvPrivate;
   struct aurora_d3d12_device *dev =
      (struct aurora_d3d12_device *)pArgs->hDrvDevice.pDrvPrivate;

   if (!adapter || !dev || !pArgs->pKTCallbacks || !pArgs->p12UMCallbacks_0022)
      return E_INVALIDARG;

   memset(dev, 0, sizeof(*dev));
   dev->adapter = adapter;
   dev->rt_device = pArgs->hRTDevice;
   dev->ddi_version = ((uint64_t)pArgs->Interface << 32) | (uint64_t)pArgs->Version;
   adapter->negotiated_ddi_version = dev->ddi_version;
   dev->kt_callbacks = *pArgs->pKTCallbacks;
   dev->bridge_kt_callbacks = *pArgs->pKTCallbacks;

   /* Copy CoreLayer callbacks safely according to negotiated DDI version */
   if (dev->ddi_version >= D3D12DDI_SUPPORTED_0062 && pArgs->p12UMCallbacks_0062) {
      dev->rt_callbacks = *pArgs->p12UMCallbacks_0062;
   } else if (dev->ddi_version >= D3D12DDI_SUPPORTED_0050 && pArgs->p12UMCallbacks_0050) {
      memcpy(&dev->rt_callbacks, pArgs->p12UMCallbacks_0050,
             sizeof(D3D12DDI_CORELAYER_DEVICECALLBACKS_0050));
   } else {
      memcpy(&dev->rt_callbacks, pArgs->p12UMCallbacks_0022,
             sizeof(D3D12DDI_CORELAYER_DEVICECALLBACKS_0022));
   }

   InitializeSRWLock(&dev->res_lock);
   InitializeSRWLock(&dev->desc_lock);
   for (uint32_t s = 0; s < AURORA_DESC_LOCK_SHARDS; s++)
      InitializeSRWLock(&dev->desc_slot_locks[s].lock);
   InitializeSRWLock(&dev->cmdalloc_list_lock);
   InitializeSRWLock(&dev->as_lock);
   InitializeSRWLock(&dev->queue_lock);
   InitializeSRWLock(&dev->ww_lock);
   dev->ww_addrs = (void **)malloc(16384u * sizeof(void *));

   const D3D12DDI_CORELAYER_DEVICECALLBACKS_0062 *um = &dev->rt_callbacks;
   aurora_d3d12_log("CreateDevice iface=0x%x ver=0x%x full=0x%016llx hRTDev=%p",
                    pArgs->Interface, pArgs->Version,
                    (unsigned long long)dev->ddi_version,
                    dev->rt_device.handle);

   /* Fill any NULL slots in bridge_kt_callbacks via D3D12 CoreLayer trampolines. */
   if (!dev->bridge_kt_callbacks.pfnAllocateCb && um->pfnAllocateCb)
      dev->bridge_kt_callbacks.pfnAllocateCb = tramp_AllocateCb;
   if (!dev->bridge_kt_callbacks.pfnDeallocate2Cb && um->pfnDeallocateCb)
      dev->bridge_kt_callbacks.pfnDeallocate2Cb = tramp_Deallocate2Cb;
   if (!dev->bridge_kt_callbacks.pfnMakeResidentCb && um->pfnMakeResidentCb)
      dev->bridge_kt_callbacks.pfnMakeResidentCb = tramp_MakeResidentCb;
   if (!dev->bridge_kt_callbacks.pfnEvictCb && um->pfnEvictCb)
      dev->bridge_kt_callbacks.pfnEvictCb = tramp_EvictCb;
   if (!dev->bridge_kt_callbacks.pfnCreateContextVirtualCb &&
       um->pfnCreateContextVirtualCb)
      dev->bridge_kt_callbacks.pfnCreateContextVirtualCb =
         tramp_CreateContextVirtualCb;
   if (!dev->bridge_kt_callbacks.pfnDestroyContextCb && um->pfnDestroyContextCb)
      dev->bridge_kt_callbacks.pfnDestroyContextCb = tramp_DestroyContextCb;
   if (!dev->bridge_kt_callbacks.pfnCreatePagingQueueCb &&
       um->pfnCreatePagingQueueCb)
      dev->bridge_kt_callbacks.pfnCreatePagingQueueCb =
         tramp_CreatePagingQueueCb;
   if (!dev->bridge_kt_callbacks.pfnDestroyPagingQueueCb &&
       um->pfnDestroyPagingQueueCb)
      dev->bridge_kt_callbacks.pfnDestroyPagingQueueCb =
         tramp_DestroyPagingQueueCb;
   /* Always intercept SubmitCommandCb to inject inbound WDDM->HK waits. */
   if (dev->kt_callbacks.pfnSubmitCommandCb)
      dev->bridge_kt_callbacks.pfnSubmitCommandCb = tramp_SubmitCommandCb;

   register_device(dev);

   dev->bridge_alive = 1;
   dev->bridge_in_flight = 0;
   dev->bridge.struct_size = sizeof(dev->bridge);
   dev->bridge.abi_version = AURORA_GPU_BRIDGE_ABI_VERSION;
   dev->bridge.callbacks = &dev->bridge_kt_callbacks;
   dev->bridge.hRTDevice = dev->rt_device.handle;
   dev->bridge.alive = &dev->bridge_alive;
   dev->bridge.alive_value = 1;
   dev->bridge.in_flight = &dev->bridge_in_flight;
   dev->bridge.hRTAdapter = adapter->rt_adapter.handle;
   dev->bridge.query_adapter_info =
      (const void *)adapter->callbacks.pfnQueryAdapterInfoCb;

   if (!aurora_d3d12_init_honeykrisp(dev)) {
      unregister_device(dev);
      return E_FAIL;
   }

   /* Best-effort preopen of \\.\AppleAvd and \\.\AppleAve before any LPAC
    * sandbox lowers its token; completely non-fatal if drivers are stopped. */
   aurora_d3d12_video_preopen_devices();

   aurora_d3d12_log("CreateDevice DONE hk_ready=%d rt_bridge=%d",
                    dev->hk_ready ? 1 : 0, dev->hk_using_rt_bridge ? 1 : 0);
   return S_OK;
}

static VOID APIENTRY
aurora_d3d12_DestroyDevice(D3D12DDI_HDEVICE hDevice)
{
   struct aurora_d3d12_device *dev =
      (struct aurora_d3d12_device *)hDevice.pDrvPrivate;
   if (!dev)
      return;

   aurora_d3d12_log("DestroyDevice hRTDev=%p", dev->rt_device.handle);

   if (dev->hk_ready && dev->vk_device && dev->vkt) {
      dev->vkt->DeviceWaitIdle(dev->vk_device);
      aurora_d3d12_shader_cache_destroy(dev);
      aurora_d3d12_destroy_all_accel_structs(dev);
      aurora_d3d12_destroy_uav_clear_state(dev);
      if (dev->zero_buf_view_r32u)
         dev->vkt->DestroyBufferView(dev->vk_device, dev->zero_buf_view_r32u, NULL);
      if (dev->zero_buf)
         dev->vkt->DestroyBuffer(dev->vk_device, dev->zero_buf, NULL);
      if (dev->zero_buf_mem)
         dev->vkt->FreeMemory(dev->vk_device, dev->zero_buf_mem, NULL);
      if (dev->fallback_desc_pool)
         dev->vkt->DestroyDescriptorPool(dev->vk_device,
                                         dev->fallback_desc_pool, NULL);
      if (dev->pipeline_cache)
         dev->vkt->DestroyPipelineCache(dev->vk_device,
                                        dev->pipeline_cache, NULL);
      if (dev->default_sampler)
         dev->vkt->DestroySampler(dev->vk_device, dev->default_sampler, NULL);
      for (uint32_t s = 0; s < AURORA_BINDLESS_SLOT_COUNT; s++) {
         if (dev->bindless_dsl[s])
            dev->vkt->DestroyDescriptorSetLayout(dev->vk_device,
                                                 dev->bindless_dsl[s], NULL);
      }
      if (dev->empty_dsl)
         dev->vkt->DestroyDescriptorSetLayout(dev->vk_device,
                                              dev->empty_dsl, NULL);
      for (uint32_t t = 0; t < dev->retire_timeline_count; t++) {
         struct aurora_d3d12_retire_timeline *tl = &dev->retire_timelines[t];
         if (tl->sem) {
            dev->vkt->DestroySemaphore(dev->vk_device, tl->sem, NULL);
            tl->sem = VK_NULL_HANDLE;
         }
         if (tl->active_preps && tl->active_preps != tl->inline_preps)
            free(tl->active_preps);
         tl->active_preps = NULL;
         tl->active_prep_count = 0;
         tl->active_prep_cap = 0;
      }
      dev->vkt->DestroyDevice(dev->vk_device, NULL);
      dev->vk_device = VK_NULL_HANDLE;
   }

   if (dev->vk_instance && dev->vki) {
      dev->vki->DestroyInstance(dev->vk_instance, NULL);
      dev->vk_instance = VK_NULL_HANDLE;
   }

   InterlockedIncrement(&dev->bridge_alive);
   while (InterlockedCompareExchange(&dev->bridge_in_flight, 0, 0) != 0)
      SwitchToThread();

   free(dev->res_va_entries);
   dev->res_va_entries = NULL;
   free(dev->desc_heap_spans);
   dev->desc_heap_spans = NULL;
   dev->desc_heap_span_count = 0;
   dev->desc_heap_span_cap = 0;
   free(dev->ww_addrs);
   dev->ww_addrs = NULL;
   dev->res_va_count = 0;
   dev->res_va_cap = 0;

   unregister_device(dev);
}

static HRESULT APIENTRY
aurora_d3d12_CloseAdapter(D3D12DDI_HADAPTER hAdapter)
{
   struct aurora_d3d12_adapter *adapter =
      (struct aurora_d3d12_adapter *)hAdapter.pDrvPrivate;
   aurora_d3d12_log("CloseAdapter adapter=%p", adapter);
   free(adapter);
   return S_OK;
}

static HRESULT APIENTRY
aurora_d3d12_GetSupportedVersions(
   D3D12DDI_HADAPTER hAdapter,
   UINT32 *puEntries,
   UINT64 *pSupportedDDIInterfaceVersions)
{
   (void)hAdapter;
   /* Strictly distinct table sizes across every advertised DDI version:
    *   0094: DEVICE_0088 (122 ptrs), CMDLIST_0094 (70 ptrs)
    *   0075: DEVICE_0075 (121 ptrs), CMDLIST_0074 (68 ptrs)
    *   0054: DEVICE_0054 (114 ptrs), CMDLIST_0054 (65 ptrs)
    *   0040: DEVICE_0040 ( 96 ptrs), CMDLIST_0040 (58 ptrs)
    *   0025: DEVICE_0025 ( 92 ptrs), CMDLIST_0025 (53 ptrs)
    */
   static const UINT64 kVersions[] = {
      D3D12DDI_SUPPORTED_0094,
      D3D12DDI_SUPPORTED_0075,
      D3D12DDI_SUPPORTED_0054,
      D3D12DDI_SUPPORTED_0040,
      D3D12DDI_SUPPORTED_0025,
   };
   const UINT32 count = (UINT32)(sizeof(kVersions) / sizeof(kVersions[0]));

   if (!puEntries)
      return E_INVALIDARG;

   if (!pSupportedDDIInterfaceVersions) {
      *puEntries = count;
      return S_OK;
   }

   UINT32 to_copy = *puEntries < count ? *puEntries : count;
   memcpy(pSupportedDDIInterfaceVersions, kVersions, to_copy * sizeof(UINT64));
   *puEntries = count;
   aurora_d3d12_log("GetSupportedVersions -> top=0x%016llx (count=%u)",
                    (unsigned long long)kVersions[0], count);
   return S_OK;
}

/* DXR Tier 1.1 (aurora_d3d12_rt.c, aurora_d3d12_rt_pipeline.c): AGX3+
 * (G15..G18) gated on adapter->has_identity, KMD RT feature support, and
 * AURORA_D3D12_DXR (default on). Once a device of this adapter is up without
 * the Vulkan ray tracing pipeline, ray query or ray tracing maintenance1
 * (indirect DispatchRays) features, DXR is not reported. */
static bool
aurora_d3d12_dxr_supported(const struct aurora_d3d12_adapter *adapter)
{
   if (!adapter ||
       !agx_d3dkmt_d3d12_dxr_supported_pre_device_ex(
          adapter->has_identity, aurora_d3d12_dxr_env_enabled(),
          adapter->identity.gpu_generation, adapter->identity.gpu_variant,
          adapter->identity.features))
      return false;

   bool ok = true;
   AcquireSRWLockShared(&g_dev_table_lock);
   for (uint32_t i = 0; i < AURORA_MAX_DEVICES; i++) {
      const struct aurora_d3d12_device *dev = g_dev_table[i];
      if (dev && dev->adapter == adapter && dev->hk_ready &&
          !(dev->vk_caps.ext_ray_tracing_pipeline && dev->vk_caps.ext_ray_query &&
            dev->vk_caps.ext_rt_maintenance1))
         ok = false;
   }
   ReleaseSRWLockShared(&g_dev_table_lock);
   return ok;
}

static BOOL
aurora_d3d12_barycentrics_supported(const struct aurora_d3d12_adapter *adapter)
{
   bool ok = true;
   AcquireSRWLockShared(&g_dev_table_lock);
   for (uint32_t i = 0; i < AURORA_MAX_DEVICES; i++) {
      const struct aurora_d3d12_device *dev = g_dev_table[i];
      if (dev && dev->adapter == adapter && dev->hk_ready &&
          !dev->vk_caps.ext_barycentric)
         ok = false;
   }
   ReleaseSRWLockShared(&g_dev_table_lock);
   return ok ? TRUE : FALSE;
}

static bool
aurora_d3d12_mesh_supported(const struct aurora_d3d12_adapter *adapter)
{
   if (!adapter ||
       !agx_d3dkmt_d3d12_mesh_supported_pre_device(
          adapter->has_identity, adapter->identity.gpu_generation,
          adapter->identity.gpu_variant, adapter->identity.features))
      return false;

   bool ok = true;
   AcquireSRWLockShared(&g_dev_table_lock);
   for (uint32_t i = 0; i < AURORA_MAX_DEVICES; i++) {
      const struct aurora_d3d12_device *dev = g_dev_table[i];
      if (dev && dev->adapter == adapter && dev->hk_ready &&
          !(dev->vk_caps.ext_mesh_shader && dev->vk_caps.ext_task_shader))
         ok = false;
   }
   ReleaseSRWLockShared(&g_dev_table_lock);
   return ok;
}

static bool
aurora_d3d12_sample_positions_supported(
   const struct aurora_d3d12_adapter *adapter)
{
   if (!adapter ||
       !agx_d3dkmt_d3d12_sample_positions_supported(
          adapter->has_identity, adapter->identity.gpu_generation,
          adapter->identity.features))
      return false;

   bool ok = true;
   AcquireSRWLockShared(&g_dev_table_lock);
   for (uint32_t i = 0; i < AURORA_MAX_DEVICES; i++) {
      const struct aurora_d3d12_device *dev = g_dev_table[i];
      if (dev && dev->adapter == adapter && dev->hk_ready &&
          !dev->vk_caps.ext_sample_locations)
         ok = false;
   }
   ReleaseSRWLockShared(&g_dev_table_lock);
   return ok;
}

static D3D12DDI_TILED_RESOURCES_TIER
aurora_d3d12_tiled_tier(const struct aurora_d3d12_adapter *adapter)
{
   char env[16];
   DWORD len = GetEnvironmentVariableA("AURORA_D3D12_TILED_TIER", env, sizeof(env));
   if (len > 0) {
      if (env[0] == '0') return D3D12DDI_TILED_RESOURCES_TIER_NOT_SUPPORTED;
      if (env[0] == '1') return D3D12DDI_TILED_RESOURCES_TIER_1;
      if (env[0] == '2') return D3D12DDI_TILED_RESOURCES_TIER_2;
      if (env[0] == '3') return D3D12DDI_TILED_RESOURCES_TIER_3;
   }

   /* Optional strict conformance mode: require real Borealis sparse residency
    * for both buffers and 2D images (currently blocked on Win32 images pending
    * KMD writable SINGLE_PAGE scratch support in AppleAgxWddmPaging.c). Once
    * KMD lifts that gate, images promote to real VA-only sparse automatically
    * with zero Mesa changes. Default Policy B uses real VA-only sparse +
    * vkQueueBindSparse for every supported resource type and keeps TIER_2 so
    * FL 12_0/12_1 AAA workloads never regress on M1-M6. */
   if (aurora_d3d12_env_bool("AURORA_D3D12_STRICT_TILED", false)) {
      bool real_sparse = false;
      AcquireSRWLockShared(&g_dev_table_lock);
      for (uint32_t i = 0; i < AURORA_MAX_DEVICES; i++) {
         const struct aurora_d3d12_device *dev = g_dev_table[i];
         if (dev && dev->adapter == adapter && dev->hk_ready) {
            real_sparse = dev->vk_caps.sparse_binding &&
                          dev->vk_caps.sparse_residency_buffer &&
                          dev->vk_caps.sparse_residency_image_2d &&
                          dev->vk_caps.has_sparse_queue;
            break;
         }
      }
      ReleaseSRWLockShared(&g_dev_table_lock);
      return real_sparse ? D3D12DDI_TILED_RESOURCES_TIER_2
                         : D3D12DDI_TILED_RESOURCES_TIER_NOT_SUPPORTED;
   }

   return D3D12DDI_TILED_RESOURCES_TIER_2;
}

static D3D12DDI_CONSERVATIVE_RASTERIZATION_TIER
aurora_d3d12_cons_rast_tier(const struct aurora_d3d12_adapter *adapter)
{
   char env[16];
   DWORD len = GetEnvironmentVariableA("AURORA_D3D12_CONS_RAST", env, sizeof(env));
   if (len > 0) {
      if (env[0] == '0') return D3D12DDI_CONSERVATIVE_RASTERIZATION_TIER_NOT_SUPPORTED;
      if (env[0] == '1') return D3D12DDI_CONSERVATIVE_RASTERIZATION_TIER_1;
      if (env[0] == '2') return D3D12DDI_CONSERVATIVE_RASTERIZATION_TIER_2;
      if (env[0] == '3') return D3D12DDI_CONSERVATIVE_RASTERIZATION_TIER_3;
   }

   /* Borealis exposes VK_EXT_conservative_rasterization (0.5 px overestimation,
    * degenerateTrianglesRasterized = false) + dynamic mode via EDS3 -> Tier 1. */
   bool ok = true;
   AcquireSRWLockShared(&g_dev_table_lock);
   for (uint32_t i = 0; i < AURORA_MAX_DEVICES; i++) {
      const struct aurora_d3d12_device *dev = g_dev_table[i];
      if (dev && dev->adapter == adapter && dev->hk_ready &&
          !(dev->vk_caps.ext_conservative_rasterization &&
            dev->vk_caps.eds3_conservative_rasterization_mode))
         ok = false;
   }
   ReleaseSRWLockShared(&g_dev_table_lock);
   return ok ? D3D12DDI_CONSERVATIVE_RASTERIZATION_TIER_1
             : D3D12DDI_CONSERVATIVE_RASTERIZATION_TIER_NOT_SUPPORTED;
}

static BOOL
aurora_d3d12_rovs_supported(const struct aurora_d3d12_adapter *adapter)
{
   char env[16];
   DWORD len = GetEnvironmentVariableA("AURORA_D3D12_ROVS", env, sizeof(env));
   if (len > 0 && (env[0] == '0' || env[0] == '1'))
      return env[0] == '1' ? TRUE : FALSE;

   bool ok = true;
   AcquireSRWLockShared(&g_dev_table_lock);
   for (uint32_t i = 0; i < AURORA_MAX_DEVICES; i++) {
      const struct aurora_d3d12_device *dev = g_dev_table[i];
      if (dev && dev->adapter == adapter && dev->hk_ready &&
          !dev->vk_caps.ext_fragment_shader_interlock)
         ok = false;
   }
   ReleaseSRWLockShared(&g_dev_table_lock);
   return ok ? TRUE : FALSE;
}

static BOOL
aurora_d3d12_depth_bounds_supported(const struct aurora_d3d12_adapter *adapter)
{
   bool ok = false;
   AcquireSRWLockShared(&g_dev_table_lock);
   for (uint32_t i = 0; i < AURORA_MAX_DEVICES; i++) {
      const struct aurora_d3d12_device *dev = g_dev_table[i];
      if (dev && dev->adapter == adapter && dev->hk_ready) {
         ok = dev->vk_caps.depth_bounds;
         break;
      }
   }
   ReleaseSRWLockShared(&g_dev_table_lock);
   return ok ? TRUE : FALSE;
}

static BOOL
aurora_d3d12_int64_typed_atomics_supported(
   const struct aurora_d3d12_adapter *adapter)
{
   bool ok = true;
   AcquireSRWLockShared(&g_dev_table_lock);
   for (uint32_t i = 0; i < AURORA_MAX_DEVICES; i++) {
      const struct aurora_d3d12_device *dev = g_dev_table[i];
      if (dev && dev->adapter == adapter && dev->hk_ready &&
          !(dev->vk_caps.buffer_int64_atomics && dev->vk_caps.image_int64_atomics))
         ok = false;
   }
   ReleaseSRWLockShared(&g_dev_table_lock);
   return ok ? TRUE : FALSE;
}

static BOOL
aurora_d3d12_int64_shared_atomics_supported(
   const struct aurora_d3d12_adapter *adapter, bool is_agx3)
{
   bool found = false;
   bool ok = is_agx3;
   AcquireSRWLockShared(&g_dev_table_lock);
   for (uint32_t i = 0; i < AURORA_MAX_DEVICES; i++) {
      const struct aurora_d3d12_device *dev = g_dev_table[i];
      if (dev && dev->adapter == adapter && dev->hk_ready) {
         if (!found) {
            ok = dev->vk_caps.shared_int64_atomics;
            found = true;
         } else {
            ok = ok && dev->vk_caps.shared_int64_atomics;
         }
      }
   }
   ReleaseSRWLockShared(&g_dev_table_lock);
   return ok ? TRUE : FALSE;
}

static bool
aurora_d3d12_sm67_supported(const struct aurora_d3d12_adapter *adapter)
{
   char env[16];
   DWORD len = GetEnvironmentVariableA("AURORA_D3D12_SM67", env, sizeof(env));
   if (len > 0 && (env[0] == '0' || env[0] == '1'))
      return env[0] == '1';

   if (adapter && adapter->negotiated_ddi_version != 0 &&
       adapter->negotiated_ddi_version < D3D12DDI_SUPPORTED_0093)
      return false;

   bool ok = true;
   AcquireSRWLockShared(&g_dev_table_lock);
   for (uint32_t i = 0; i < AURORA_MAX_DEVICES; i++) {
      const struct aurora_d3d12_device *dev = g_dev_table[i];
      if (dev && dev->adapter == adapter && dev->hk_ready &&
          !(dev->vk_caps.ext_quad_control && dev->vk_caps.ext_maximal_reconvergence))
         ok = false;
   }
   ReleaseSRWLockShared(&g_dev_table_lock);
   return ok;
}

static D3D12DDI_3DPIPELINELEVEL
aurora_d3d12_max_feature_level(const struct aurora_d3d12_adapter *adapter)
{
   char env[16];
   DWORD len = GetEnvironmentVariableA("AURORA_D3D12_FL", env, sizeof(env));
   if (len > 0) {
      if (strcmp(env, "11_1") == 0)
         return D3D12DDI_3DPIPELINELEVEL_11_1;
      if (strcmp(env, "12_0") == 0)
         return D3D12DDI_3DPIPELINELEVEL_12_0;
      if (strcmp(env, "12_1") == 0)
         return D3D12DDI_3DPIPELINELEVEL_12_1;
      if (strcmp(env, "12_2") == 0)
         return D3D12DDI_3DPIPELINELEVEL_12_2;
   }

   /* Match d3d12core.dll validation requirements:
    *  - FL 12_0 requires TiledResourcesTier >= 2, ResourceBindingTier >= 2,
    *    TypedUAVLoadAdditionalFormats == TRUE.
    *  - FL 12_1 additionally requires ConservativeRasterizationTier >= 1 and
    *    ROVs == TRUE. */
   if (aurora_d3d12_tiled_tier(adapter) < D3D12DDI_TILED_RESOURCES_TIER_2)
      return D3D12DDI_3DPIPELINELEVEL_11_1;
   if (aurora_d3d12_cons_rast_tier(adapter) >=
          D3D12DDI_CONSERVATIVE_RASTERIZATION_TIER_1 &&
       aurora_d3d12_rovs_supported(adapter))
      return D3D12DDI_3DPIPELINELEVEL_12_1;
   return D3D12DDI_3DPIPELINELEVEL_12_0;
}

static HRESULT APIENTRY
aurora_d3d12_GetCaps(
   D3D12DDI_HADAPTER hAdapter,
   CONST D3D12DDIARG_GETCAPS *pArgs)
{
   struct aurora_d3d12_adapter *adapter =
      (struct aurora_d3d12_adapter *)hAdapter.pDrvPrivate;
   uint32_t gpu_gen = (adapter && adapter->has_identity)
                         ? adapter->identity.gpu_generation : 0u;
   bool is_agx3 = (gpu_gen >= 15u);

   if (!pArgs || !pArgs->pData)
      return E_INVALIDARG;

   HRESULT hr = S_OK;
   switch (pArgs->Type) {
   case D3D12DDICAPS_TYPE_MEMORY_ARCHITECTURE: {
      if (pArgs->DataSize < sizeof(D3D12DDI_MEMORY_ARCHITECTURE_CAPS)) {
         hr = E_INVALIDARG; break;
      }
      memset(pArgs->pData, 0, pArgs->DataSize);
      D3D12DDI_MEMORY_ARCHITECTURE_CAPS *c =
         (D3D12DDI_MEMORY_ARCHITECTURE_CAPS *)pArgs->pData;
      /* Report discrete memory architecture (L1 Local VRAM + L0 Aperture):
       * Honeykrisp exposes zero CPU swizzle layouts (LayoutCount = 0) and only
       * supports linear tiling for single-mip, single-layer 2D color images.
       * Advertising UMA = TRUE causes D3D12 apps (e.g. GTA V Enhanced) to place
       * opaque multi-mip/arrayed/BC textures in CPU-visible CUSTOM heaps and
       * call Map(), failing with E_OUTOFMEMORY in D3D12Core's
       * GetOrCreateSubresourceSwizzleLayout. With UMA = FALSE, apps use the
       * standard UPLOAD staging buffer + CopyTextureRegion path into NO_CPU_MAP
       * DEFAULT (L1) VRAM. */
      c->UMA = FALSE;
      c->IOCoherent = TRUE;
      /* Apple Silicon UAT AttrIndex-2 is NOT CPU-cache-snooping */
      c->CacheCoherent = FALSE;
      if (pArgs->DataSize >= sizeof(D3D12DDI_MEMORY_ARCHITECTURE_CAPS_0041)) {
         D3D12DDI_MEMORY_ARCHITECTURE_CAPS_0041 *c41 =
            (D3D12DDI_MEMORY_ARCHITECTURE_CAPS_0041 *)pArgs->pData;
         c41->HeapSerializationTier = D3D12DDI_HEAP_SERIALIZATION_TIER_0041_0;
         c41->ResourceSerializationTier = D3D12DDI_RESOURCE_SERIALIZATION_TIER_0041_0;
      }
      break;
   }

   case D3D12DDICAPS_TYPE_ARCHITECTURE_INFO: {
      if (pArgs->DataSize < sizeof(D3D12DDI_ARCHITECTURE_INFO_DATA)) {
         hr = E_INVALIDARG; break;
      }
      D3D12DDI_ARCHITECTURE_INFO_DATA *c =
         (D3D12DDI_ARCHITECTURE_INFO_DATA *)pArgs->pData;
      c->TileBasedDeferredRenderer = TRUE;
      break;
   }

   case D3D12DDICAPS_TYPE_SHADER: {
      if (pArgs->DataSize < sizeof(D3D12DDI_SHADER_CAPS_0003)) {
         hr = E_INVALIDARG; break;
      }
      memset(pArgs->pData, 0, pArgs->DataSize);
      D3D12DDI_SHADER_CAPS_0084 full;
      memset(&full, 0, sizeof(full));
      full.MinPrecision = D3D12DDI_SHADER_MIN_PRECISION_16_BIT;
      full.DoubleOps = FALSE;
      full.ShaderSpecifiedStencilRef = TRUE;
      full.TypedUAVLoadAdditionalFormats = TRUE;
      full.ROVs = aurora_d3d12_rovs_supported(adapter);
      full.WaveOps = TRUE;
      full.WaveLaneCountMin = 32;
      full.WaveLaneCountMax = 32;
      full.TotalLaneCount = 1024;
      full.Int64Ops = TRUE;
      full.Native16BitOps = TRUE;
      full.AtomicInt64OnTypedResource =
         aurora_d3d12_int64_typed_atomics_supported(adapter);
      full.AtomicInt64OnGroupShared =
         aurora_d3d12_int64_shared_atomics_supported(adapter, is_agx3);
      full.DerivativesInMeshAndAmplificationShaders =
         aurora_d3d12_mesh_supported(adapter) ? TRUE : FALSE;
      full.WaveMMATier = D3D12DDI_WAVE_MMA_TIER_NOT_SUPPORTED;
      full.AtomicInt64OnDescriptorHeapResource =
         aurora_d3d12_int64_typed_atomics_supported(adapter);

      SIZE_T copy_sz = pArgs->DataSize < sizeof(full) ? pArgs->DataSize : sizeof(full);
      memcpy(pArgs->pData, &full, copy_sz);
      break;
   }

   case D3D12DDICAPS_TYPE_0011_SHADER_MODELS: {
      if (pArgs->DataSize < sizeof(D3D12DDI_D3D12_SHADER_MODELS_DATA_0011)) {
         hr = E_INVALIDARG; break;
      }
      D3D12DDI_D3D12_SHADER_MODELS_DATA_0011 *m =
         (D3D12DDI_D3D12_SHADER_MODELS_DATA_0011 *)pArgs->pData;
      static const D3D12DDI_SHADER_MODEL kModels[] = {
         D3D12DDI_SHADER_MODEL_5_1_RELEASE_0011,
         D3D12DDI_SHADER_MODEL_6_0_RELEASE_0011,
         D3D12DDI_SHADER_MODEL_6_1_RELEASE_0033,
         D3D12DDI_SHADER_MODEL_6_2_RELEASE_0042,
         D3D12DDI_SHADER_MODEL_6_3_RELEASE_0054,
         D3D12DDI_SHADER_MODEL_6_4_RELEASE_0062,
         D3D12DDI_SHADER_MODEL_6_5_RELEASE_0071,
         D3D12DDI_SHADER_MODEL_6_6_RELEASE_0082,
         D3D12DDI_SHADER_MODEL_6_7_RELEASE_0093,
      };
      const UINT max_count = (UINT)(sizeof(kModels) / sizeof(kModels[0]));
      const UINT count = aurora_d3d12_sm67_supported(adapter)
                            ? max_count : (max_count - 1u);
      if (!m->pNumShaderModelsSupported) { hr = E_INVALIDARG; break; }
      if (!m->pShaderModelsSupported) {
         *m->pNumShaderModelsSupported = count;
         break;
      }
      UINT n = *m->pNumShaderModelsSupported < count ?
         *m->pNumShaderModelsSupported : count;
      memcpy(m->pShaderModelsSupported, kModels,
             n * sizeof(D3D12DDI_SHADER_MODEL));
      *m->pNumShaderModelsSupported = count;
      break;
   }

   case D3D12DDICAPS_TYPE_D3D12_OPTIONS: {
      if (pArgs->DataSize < sizeof(D3D12DDI_D3D12_OPTIONS_DATA_0003)) {
         hr = E_INVALIDARG; break;
      }
      memset(pArgs->pData, 0, pArgs->DataSize);
      D3D12DDI_D3D12_OPTIONS_DATA_0089 o;
      memset(&o, 0, sizeof(o));
      o.ResourceBindingTier = D3D12DDI_RESOURCE_BINDING_TIER_3;
      o.ConservativeRasterizationTier = aurora_d3d12_cons_rast_tier(adapter);
      o.TiledResourcesTier = aurora_d3d12_tiled_tier(adapter);
      o.CrossNodeSharingTier = D3D12DDI_CROSS_NODE_SHARING_TIER_NOT_SUPPORTED;
      o.VPAndRTArrayIndexFromAnyShaderFeedingRasterizerSupportedWithoutGSEmulation = TRUE;
      o.OutputMergerLogicOp = TRUE;
      o.ResourceHeapTier = D3D12DDI_RESOURCE_HEAP_TIER_2;
      /* Truthful: reflects live Borealis depthBounds capability */
      o.DepthBoundsTestSupported = aurora_d3d12_depth_bounds_supported(adapter);
      /* Honeykrisp reports maxSampleLocationGridSize = {1, 1} (Tier 1; Tier 2
       * requires 2x2). On G18+ (AGX3D), sample locations stay gated off unless
       * the kernel advertises G18_SAMPLE_LOCATIONS. */
      o.ProgrammableSamplePositionsTier =
         aurora_d3d12_sample_positions_supported(adapter)
            ? D3D12DDI_PROGRAMMABLE_SAMPLE_POSITIONS_TIER_1
            : D3D12DDI_PROGRAMMABLE_SAMPLE_POSITIONS_TIER_NOT_SUPPORTED;
      o.CopyQueueTimestampQueriesSupported = TRUE;
      o.WriteBufferImmediateQueueFlags =
         D3D12DDI_COMMAND_QUEUE_FLAG_3D |
         D3D12DDI_COMMAND_QUEUE_FLAG_COMPUTE |
         D3D12DDI_COMMAND_QUEUE_FLAG_COPY;
      o.ViewInstancingTier = D3D12DDI_VIEW_INSTANCING_TIER_1;
      o.BarycentricsSupported = aurora_d3d12_barycentrics_supported(adapter);
      o.ReservedBufferPlacementSupported = FALSE;
      o.Deterministic64KBUndefinedSwizzle = FALSE;
      o.SRVOnlyTiledResourceTier3 = FALSE;
      o.RenderPassTier = D3D12DDI_RENDER_PASS_TIER_2;
      /* Acceleration structures (aurora_d3d12_rt.c), state objects,
       * DispatchRays, indirect DispatchRays, AddToStateObject and inline
       * RayQuery (aurora_d3d12_rt_pipeline.c, dxil-spirv): Tier 1.1 when
       * aurora_d3d12_dxr_supported() allows it. */
      o.RaytracingTier = aurora_d3d12_dxr_supported(adapter)
                            ? D3D12DDI_RAYTRACING_TIER_1_1
                            : D3D12DDI_RAYTRACING_TIER_NOT_SUPPORTED;
      o.VariableShadingRateTier = D3D12DDI_VARIABLE_SHADING_RATE_TIER_NOT_SUPPORTED;
      o.PerPrimitiveShadingRateSupportedWithViewportIndexing = FALSE;
      o.AdditionalShadingRatesSupported = FALSE;
      o.ShadingRateImageTileSize = 0;
      o.BackgroundProcessingSupported = FALSE;
      o.MeshShaderTier = aurora_d3d12_mesh_supported(adapter)
                            ? D3D12DDI_MESH_SHADER_TIER_1
                            : D3D12DDI_MESH_SHADER_TIER_NOT_SUPPORTED;
      o.SamplerFeedbackTier = D3D12DDI_SAMPLER_FEEDBACK_TIER_NOT_SUPPORTED;
      o.DriverManagedShaderCachePresent = TRUE;
      o.MeshShaderSupportsFullRangeRenderTargetArrayIndex = FALSE;
      o.VariableRateShadingSumCombinerSupported = FALSE;
      o.MeshShaderPerPrimitiveShadingRateSupported = FALSE;
      o.MSPrimitivesPipelineStatisticIncludesCulledPrimitives = FALSE;
      o.EnhancedBarriersSupported = TRUE;

      SIZE_T copy_sz = pArgs->DataSize < sizeof(o) ? pArgs->DataSize : sizeof(o);
      memcpy(pArgs->pData, &o, copy_sz);
      if (adapter && pArgs->DataSize >= sizeof(D3D12DDI_D3D12_OPTIONS_DATA_0053))
         adapter->runtime_supports_render_pass = true;
      /* D3D12 Video decode/encode command-list execution is not implemented
       * yet; keep runtime_supports_video false so clients fall back cleanly
       * to D3D11VA / Media Foundation instead of executing no-op video stubs. */
      break;
   }

   case D3D12DDICAPS_TYPE_OPTIONS_0090: {
      if (pArgs->DataSize < sizeof(D3D12DDI_OPTIONS_DATA_0090)) {
         hr = E_INVALIDARG; break;
      }
      D3D12DDI_OPTIONS_DATA_0090 *o90 = (D3D12DDI_OPTIONS_DATA_0090 *)pArgs->pData;
      o90->RelaxedFormatCastingSupported = TRUE;
      break;
   }

   case D3D12DDICAPS_TYPE_OPTIONS_0091: {
      if (pArgs->DataSize < sizeof(D3D12DDI_OPTIONS_DATA_0091)) {
         hr = E_INVALIDARG; break;
      }
      D3D12DDI_OPTIONS_DATA_0091 *o91 = (D3D12DDI_OPTIONS_DATA_0091 *)pArgs->pData;
      memset(o91, 0, sizeof(*o91));
      break;
   }

   case D3D12DDICAPS_TYPE_OPTIONS_0093: {
      if (pArgs->DataSize < sizeof(D3D12DDI_OPTIONS_DATA_0093)) {
         hr = E_INVALIDARG; break;
      }
      D3D12DDI_OPTIONS_DATA_0093 *o93 = (D3D12DDI_OPTIONS_DATA_0093 *)pArgs->pData;
      memset(o93, 0, sizeof(*o93));
      break;
   }

   case D3D12DDICAPS_TYPE_3DPIPELINESUPPORT: {
      if (pArgs->DataSize < sizeof(D3D12DDI_3DPIPELINELEVEL)) {
         hr = E_INVALIDARG; break;
      }
      *(D3D12DDI_3DPIPELINELEVEL *)pArgs->pData =
         aurora_d3d12_max_feature_level(adapter);
      break;
   }

   case D3D12DDICAPS_TYPE_0081_3DPIPELINESUPPORT1: {
      if (pArgs->DataSize < sizeof(D3D12DDI_3DPIPELINESUPPORT1_DATA_0081)) {
         hr = E_INVALIDARG; break;
      }
      D3D12DDI_3DPIPELINESUPPORT1_DATA_0081 *p =
         (D3D12DDI_3DPIPELINESUPPORT1_DATA_0081 *)pArgs->pData;
      p->MaximumDriverSupportedFeatureLevel =
         aurora_d3d12_max_feature_level(adapter);
      break;
   }

   case D3D12DDICAPS_TYPE_GPUVA_CAPS: {
      if (pArgs->DataSize < sizeof(D3D12DDI_GPUVA_CAPS_0004)) {
         hr = E_INVALIDARG; break;
      }
      D3D12DDI_GPUVA_CAPS_0004 *g = (D3D12DDI_GPUVA_CAPS_0004 *)pArgs->pData;
      g->MaxGPUVirtualAddressBitsPerResource = 38;
      break;
   }

   case D3D12DDICAPS_TYPE_TEXTURE_LAYOUT:
   case D3D12DDICAPS_TYPE_TEXTURE_LAYOUT1:
   case D3D12DDICAPS_TYPE_0022_TEXTURE_LAYOUT: {
      if (pArgs->pInfo == NULL) {
         if (pArgs->DataSize >= sizeof(D3D12DDI_TEXTURE_LAYOUT_CAPS_0026)) {
            D3D12DDI_TEXTURE_LAYOUT_CAPS_0026 *tl =
               (D3D12DDI_TEXTURE_LAYOUT_CAPS_0026 *)pArgs->pData;
            memset(tl, 0, pArgs->DataSize);
            tl->SupportsRowMajorTexture = TRUE;
            break;
         }
         if (pArgs->DataSize >= sizeof(D3D12DDI_TEXTURE_LAYOUT_CAPS_0001)) {
            D3D12DDI_TEXTURE_LAYOUT_CAPS_0001 *tl =
               (D3D12DDI_TEXTURE_LAYOUT_CAPS_0001 *)pArgs->pData;
            memset(tl, 0, pArgs->DataSize);
            tl->SupportsRowMajorTexture = TRUE;
            break;
         }
         if (pArgs->DataSize >= sizeof(D3D12DDI_TEXTURE_LAYOUT_CAPS)) {
            D3D12DDI_TEXTURE_LAYOUT_CAPS *tl =
               (D3D12DDI_TEXTURE_LAYOUT_CAPS *)pArgs->pData;
            memset(tl, 0, pArgs->DataSize);
            break;
         }
         hr = E_INVALIDARG; break;
      }
      hr = E_INVALIDARG; break;
   }

   case D3D12DDICAPS_TYPE_TEXTURE_LAYOUT_SETS: {
      if (pArgs->DataSize < sizeof(D3D12DDI_ROW_MAJOR_LAYOUT_CAPS)) {
         hr = E_INVALIDARG; break;
      }
      D3D12DDI_ROW_MAJOR_LAYOUT_CAPS *rm =
         (D3D12DDI_ROW_MAJOR_LAYOUT_CAPS *)pArgs->pData;
      memset(rm, 0, sizeof(*rm));
      rm->SubCaps[0].MaxElementSize = 16;
      rm->SubCaps[0].BaseOffsetAlignment = 64;
      rm->SubCaps[0].PitchAlignment = 64;
      rm->SubCaps[0].DepthPitchAlignment = 64;
      rm->Flags = D3D12DDI_ROW_MAJOR_LAYOUT_FLAG_FLEXIBLE_DEPTH_PITCH;
      break;
   }

   case D3D12DDICAPS_TYPE_0022_CPU_PAGE_TABLE_FALSE_POSITIVES: {
      if (pArgs->DataSize < sizeof(D3D12DDI_COMMAND_QUEUE_FLAGS)) {
         hr = E_INVALIDARG; break;
      }
      *(D3D12DDI_COMMAND_QUEUE_FLAGS *)pArgs->pData =
         D3D12DDI_COMMAND_QUEUE_FLAG_NONE;
      break;
   }

   case D3D12DDICAPS_TYPE_0023_UMD_BASED_COMMAND_QUEUE_PRIORITY: {
      if (pArgs->DataSize <
          sizeof(D3D12DDICAPS_UMD_BASED_COMMAND_QUEUE_PRIORITY_DATA_0023)) {
         hr = E_INVALIDARG; break;
      }
      D3D12DDICAPS_UMD_BASED_COMMAND_QUEUE_PRIORITY_DATA_0023 *p =
         (D3D12DDICAPS_UMD_BASED_COMMAND_QUEUE_PRIORITY_DATA_0023 *)pArgs->pData;
      p->SupportedQueueFlagsForGlobalRealtimeQueues =
         D3D12DDI_COMMAND_QUEUE_FLAG_NONE;
      break;
   }

   case D3D12DDICAPS_TYPE_0030_PROTECTED_RESOURCE_SESSION_SUPPORT: {
      if (pArgs->DataSize <
          sizeof(D3D12DDI_PROTECTED_RESOURCE_SESSION_SUPPORT_DATA_0030)) {
         hr = E_INVALIDARG; break;
      }
      D3D12DDI_PROTECTED_RESOURCE_SESSION_SUPPORT_DATA_0030 *p =
         (D3D12DDI_PROTECTED_RESOURCE_SESSION_SUPPORT_DATA_0030 *)pArgs->pData;
      p->Support = D3D12DDI_PROTECTED_RESOURCE_SESSION_SUPPORT_FLAG_0030_NONE;
      break;
   }

   case D3D12DDICAPS_TYPE_0033_ADAPTER_COMPUTE_ONLY: {
      if (pArgs->DataSize < sizeof(BOOL)) { hr = E_INVALIDARG; break; }
      *(BOOL *)pArgs->pData = FALSE;
      break;
   }

   case D3D12DDICAPS_TYPE_0050_HARDWARE_SCHEDULING_CAPS: {
      if (pArgs->DataSize < sizeof(D3D12DDICAPS_HARDWARE_SCHEDULING_CAPS_0050)) {
         hr = E_INVALIDARG; break;
      }
      D3D12DDICAPS_HARDWARE_SCHEDULING_CAPS_0050 *p =
         (D3D12DDICAPS_HARDWARE_SCHEDULING_CAPS_0050 *)pArgs->pData;
      p->ComputeQueuesPer3DQueue = 0u;
      break;
   }

   case D3D12DDICAPS_TYPE_EXECUTECOMMANDLISTS_PARALLELISM: {
      if (pArgs->DataSize < sizeof(BOOL)) { hr = E_INVALIDARG; break; }
      *(BOOL *)pArgs->pData = TRUE;
      break;
   }

   case D3D12DDICAPS_TYPE_0073_SUPPORT_BATCHED_MARKERS: {
      if (pArgs->DataSize < sizeof(BOOL)) { hr = E_INVALIDARG; break; }
      *(BOOL *)pArgs->pData = FALSE;
      break;
   }

   case D3D12DDICAPS_TYPE_0074_PROTECTED_RESOURCE_SESSION_TYPE_COUNT: {
      if (pArgs->DataSize <
          sizeof(D3D12DDI_PROTECTED_RESOURCE_SESSION_TYPE_COUNT_DATA_0074)) {
         hr = E_INVALIDARG; break;
      }
      D3D12DDI_PROTECTED_RESOURCE_SESSION_TYPE_COUNT_DATA_0074 *p =
         (D3D12DDI_PROTECTED_RESOURCE_SESSION_TYPE_COUNT_DATA_0074 *)pArgs->pData;
      p->Count = 0;
      break;
   }

   case D3D12DDICAPS_TYPE_0074_PROTECTED_RESOURCE_SESSION_TYPES: {
      if (pArgs->DataSize <
          sizeof(D3D12DDI_PROTECTED_RESOURCE_SESSION_TYPES_DATA_0074)) {
         hr = E_INVALIDARG; break;
      }
      break;
   }

   default:
      hr = E_INVALIDARG;
      break;
   }

   aurora_d3d12_log("GetCaps type=%u size=%u pInfo=%p -> hr=0x%08x",
                    (unsigned)pArgs->Type, pArgs->DataSize, pArgs->pInfo,
                    (unsigned)hr);
   return hr;
}

static HRESULT APIENTRY
aurora_d3d12_GetOptionalDDITables(
   D3D12DDI_HADAPTER hAdapter,
   UINT32 *puEntries,
   D3D12DDI_TABLE_REQUEST *pTableRequests)
{
   struct aurora_d3d12_adapter *adapter =
      (struct aurora_d3d12_adapter *)hAdapter.pDrvPrivate;
   if (!puEntries)
      return E_INVALIDARG;

   D3D12DDI_TABLE_REQUEST reqs[8];
   UINT32 count = 0u;
   if (adapter &&
       (adapter->runtime_supports_render_pass ||
        adapter->negotiated_ddi_version >= D3D12DDI_SUPPORTED_0054)) {
      reqs[count].tableType = D3D12DDI_TABLE_TYPE_0043_RENDER_PASS;
      reqs[count].numTables = 1u;
      count++;
   }
   if (adapter && adapter->enabled_video_version != 0u) {
      reqs[count].tableType = D3D12DDI_TABLE_TYPE_0020_DEVICE_VIDEO;
      reqs[count].numTables = 1u;
      count++;
      reqs[count].tableType = D3D12DDI_TABLE_TYPE_0022_COMMAND_QUEUE_VIDEO_DECODE;
      reqs[count].numTables = 1u;
      count++;
      reqs[count].tableType = D3D12DDI_TABLE_TYPE_0022_COMMAND_LIST_VIDEO_DECODE;
      reqs[count].numTables = 1u;
      count++;
      reqs[count].tableType = D3D12DDI_TABLE_TYPE_0053_COMMAND_QUEUE_VIDEO_ENCODE;
      reqs[count].numTables = 1u;
      count++;
      reqs[count].tableType = D3D12DDI_TABLE_TYPE_0053_COMMAND_LIST_VIDEO_ENCODE;
      reqs[count].numTables = 1u;
      count++;
   }

   if (pTableRequests && count > 0u) {
      UINT32 to_copy = *puEntries < count ? *puEntries : count;
      memcpy(pTableRequests, reqs, to_copy * sizeof(reqs[0]));
   }
   *puEntries = count;
   return S_OK;
}

static HRESULT APIENTRY
aurora_d3d12_GetSupportedExtendedFeatures(
   D3D12DDI_HDEVICE hDevice, UINT32 *puFeatures,
   D3D12DDI_FEATURE_0020 *pFeatures)
{
   (void)hDevice;
   if (!puFeatures)
      return E_INVALIDARG;
   /* Do not advertise D3D12DDI_FEATURE_0020_VIDEO while DecodeFrame and
    * EncodeFrame are unimplemented no-ops; clients should fall back to
    * D3D11VA (AppleAvd) and Media Foundation (AppleAve). */
   static const D3D12DDI_FEATURE_0020 kFeats[] = {
      D3D12DDI_FEATURE_0043_RENDER_PASS,
      D3D12DDI_FEATURE_0021_SHADERCACHING,
   };
   const UINT32 count = (UINT32)(sizeof(kFeats) / sizeof(kFeats[0]));
   if (!pFeatures) {
      *puFeatures = count;
      return S_OK;
   }
   UINT32 n = *puFeatures < count ? *puFeatures : count;
   memcpy(pFeatures, kFeats, n * sizeof(kFeats[0]));
   *puFeatures = count;
   return S_OK;
}

static HRESULT APIENTRY
aurora_d3d12_GetSupportedExtendedFeatureVersions(
   D3D12DDI_HDEVICE hDevice, D3D12DDI_FEATURE_0020 Feature,
   UINT32 *puVersions, UINT32 *pVersions)
{
   (void)hDevice;
   if (!puVersions)
      return E_INVALIDARG;
   if (Feature == D3D12DDI_FEATURE_0043_RENDER_PASS) {
      static const UINT32 kVers[] = {
         D3D12DDI_FEATURE_VERSION_RENDER_PASS_0053_0,
         D3D12DDI_FEATURE_VERSION_RENDER_PASS_0043_0,
      };
      const UINT32 count = 2u;
      if (!pVersions) {
         *puVersions = count;
         return S_OK;
      }
      UINT32 n = *puVersions < count ? *puVersions : count;
      memcpy(pVersions, kVers, n * sizeof(UINT32));
      *puVersions = count;
      return S_OK;
   }
   if (Feature == D3D12DDI_FEATURE_0021_SHADERCACHING) {
      static const UINT32 kCacheVers[] = {
         D3D12DDI_FEATURE_VERSION_SHADERCACHE_0021_0,
      };
      const UINT32 count = 1u;
      if (!pVersions) {
         *puVersions = count;
         return S_OK;
      }
      UINT32 n = *puVersions < count ? *puVersions : count;
      memcpy(pVersions, kCacheVers, n * sizeof(UINT32));
      *puVersions = count;
      return S_OK;
   }
   if (Feature == D3D12DDI_FEATURE_0020_VIDEO) {
      *puVersions = 0u;
      return S_OK;
   }
   *puVersions = 0;
   return S_OK;
}

static HRESULT APIENTRY
aurora_d3d12_EnableExtendedFeature(
   D3D12DDI_HDEVICE hDevice, D3D12DDI_FEATURE_0020 Feature, UINT32 Version)
{
   struct aurora_d3d12_device *dev =
      (struct aurora_d3d12_device *)hDevice.pDrvPrivate;
   aurora_d3d12_log("EnableExtendedFeature feat=%u ver=%u", (unsigned)Feature, Version);
   if (dev && dev->adapter) {
      if (Feature == D3D12DDI_FEATURE_0043_RENDER_PASS)
         dev->adapter->enabled_render_pass_version = Version;
      else if (Feature == D3D12DDI_FEATURE_0021_SHADERCACHING)
         dev->shader_cache_ext_enabled = true;
      else if (Feature == D3D12DDI_FEATURE_0020_VIDEO)
         return E_NOTIMPL;
   }
   return S_OK;
}

static HRESULT APIENTRY
aurora_d3d12_SetExtendedFeatureCallbacks(
   D3D12DDI_HDEVICE hDevice, D3D12DDI_TABLE_TYPE Table,
   const void *pTable, SIZE_T TableSize)
{
   struct aurora_d3d12_device *dev =
      (struct aurora_d3d12_device *)hDevice.pDrvPrivate;
   aurora_d3d12_log("SetExtendedFeatureCallbacks table=%u size=%zu",
                    (unsigned)Table, TableSize);
   if (dev && Table == D3D12DDI_TABLE_TYPE_0021_SHADERCACHE_CALLBACKS &&
       pTable && TableSize >= sizeof(D3D12DDI_SHADERCACHE_CALLBACKS_0021)) {
      dev->shader_cache_cbs =
         *(const D3D12DDI_SHADERCACHE_CALLBACKS_0021 *)pTable;
   }
   return S_OK;
}

/* =========================================================================
 * Auxiliary Device Core Callbacks (0052 MetaCommands, 0063 BgProc, 0080 Cache)
 * ========================================================================= */
static HRESULT APIENTRY
aurora_d3d12_EnumerateMetaCommands(D3D12DDI_HDEVICE hDevice,
                                   UINT *pNumMetaCommands,
                                   D3D12DDIARG_META_COMMAND_DESC *pDescs)
{
   (void)hDevice; (void)pDescs;
   if (pNumMetaCommands) *pNumMetaCommands = 0;
   return S_OK;
}

static HRESULT APIENTRY
aurora_d3d12_EnumerateMetaCommandParameters(
   D3D12DDI_HDEVICE hDevice, GUID CommandId,
   D3D12DDI_META_COMMAND_PARAMETER_STAGE Stage,
   UINT *pParameterCount,
   D3D12DDIARG_META_COMMAND_PARAMETER_DESC *pParameterDescs)
{
   (void)hDevice; (void)CommandId; (void)Stage; (void)pParameterDescs;
   if (pParameterCount) *pParameterCount = 0;
   return E_INVALIDARG;
}

static SIZE_T APIENTRY
aurora_d3d12_CalcPrivateMetaCommandSize(D3D12DDI_HDEVICE hDevice, GUID CommandId,
                                        UINT NodeMask, CONST void *pParams,
                                        SIZE_T ParamsSize)
{
   (void)hDevice; (void)CommandId; (void)NodeMask; (void)pParams; (void)ParamsSize;
   return 16;
}

static HRESULT APIENTRY
aurora_d3d12_CreateMetaCommand(D3D12DDI_HDEVICE hDevice, GUID CommandId,
                               UINT NodeMask, CONST void *pParams,
                               SIZE_T ParamsSize, D3D12DDI_HMETACOMMAND_0052 hMC,
                               D3D12DDI_HRTMETACOMMAND_0052 hRTMC)
{
   (void)hDevice; (void)CommandId; (void)NodeMask; (void)pParams;
   (void)ParamsSize; (void)hMC; (void)hRTMC;
   return E_NOTIMPL;
}

static VOID APIENTRY
aurora_d3d12_DestroyMetaCommand(D3D12DDI_HDEVICE hDevice,
                                D3D12DDI_HMETACOMMAND_0052 hMC)
{
   (void)hDevice; (void)hMC;
}

static VOID APIENTRY
aurora_d3d12_GetMetaCommandRequiredParameterInfo(
   D3D12DDI_HMETACOMMAND_0052 hMC,
   D3D12DDI_META_COMMAND_PARAMETER_STAGE Stage,
   UINT ParameterIndex,
   D3D12DDIARG_META_COMMAND_REQUIRED_PARAMETER_INFO *pInfo)
{
   (void)hMC; (void)Stage; (void)ParameterIndex;
   if (pInfo) memset(pInfo, 0, sizeof(*pInfo));
}

static VOID APIENTRY
aurora_d3d12_SetBackgroundProcessingMode_0063(
   D3D12DDI_HDEVICE hDevice,
   D3D12DDI_BACKGROUND_PROCESSING_MODE_0062 Mode,
   D3D12DDI_MEASUREMENTS_ACTION_0062 Action,
   BOOL *pbFurtherMeasurementsDesired)
{
   (void)hDevice; (void)Mode; (void)Action;
   if (pbFurtherMeasurementsDesired) *pbFurtherMeasurementsDesired = FALSE;
}

static VOID APIENTRY
aurora_d3d12_ImplicitShaderCacheControl_0080(
   D3D12DDI_HDEVICE hDevice,
   D3D12DDI_IMPLICIT_SHADER_CACHE_CONTROL_FLAGS_0080 Flags)
{
   struct aurora_d3d12_device *dev =
      (struct aurora_d3d12_device *)hDevice.pDrvPrivate;
   if (!dev)
      return;

   if (Flags & D3D12DDI_IMPLICIT_SHADER_CACHE_CONTROL_FLAG_0080_CLEAR) {
      InterlockedIncrement(&dev->cache_epoch);
      aurora_d3d12_shader_cache_clear(dev);
      if (dev->hk_ready && dev->vk_device && dev->vkt) {
         AcquireSRWLockExclusive(&dev->pipeline_cache_lock);
         VkPipelineCache old_pc = dev->pipeline_cache;
         VkPipelineCache new_pc = VK_NULL_HANDLE;
         VkPipelineCacheCreateInfo pc_ci = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
         };
         if (dev->vkt->CreatePipelineCache(dev->vk_device, &pc_ci, NULL,
                                           &new_pc) == VK_SUCCESS && new_pc) {
            if (InterlockedCompareExchange(&dev->implicit_cache_disabled, 0, 0) != 0) {
               struct vk_pipeline_cache *vk_pc = vk_pipeline_cache_from_handle(new_pc);
               if (vk_pc)
                  vk_pc->skip_disk_cache = true;
            }
            dev->pipeline_cache = new_pc;
            if (old_pc)
               dev->vkt->DestroyPipelineCache(dev->vk_device, old_pc, NULL);
         }
         ReleaseSRWLockExclusive(&dev->pipeline_cache_lock);
      }
   }

   if (Flags & D3D12DDI_IMPLICIT_SHADER_CACHE_CONTROL_FLAG_0080_DISABLE) {
      InterlockedExchange(&dev->implicit_cache_disabled, 1);
      if (dev->hk_ready && dev->pipeline_cache) {
         AcquireSRWLockExclusive(&dev->pipeline_cache_lock);
         struct vk_pipeline_cache *vk_pc =
            dev->pipeline_cache ? vk_pipeline_cache_from_handle(dev->pipeline_cache) : NULL;
         if (vk_pc)
            vk_pc->skip_disk_cache = true;
         ReleaseSRWLockExclusive(&dev->pipeline_cache_lock);
      }
   } else if (Flags & D3D12DDI_IMPLICIT_SHADER_CACHE_CONTROL_FLAG_0080_ENABLE) {
      InterlockedExchange(&dev->implicit_cache_disabled, 0);
      if (dev->hk_ready && dev->pipeline_cache) {
         AcquireSRWLockExclusive(&dev->pipeline_cache_lock);
         struct vk_pipeline_cache *vk_pc =
            dev->pipeline_cache ? vk_pipeline_cache_from_handle(dev->pipeline_cache) : NULL;
         if (vk_pc)
            vk_pc->skip_disk_cache = false;
         ReleaseSRWLockExclusive(&dev->pipeline_cache_lock);
      }
   }
}

static void
verify_no_null_slots(const char *name, const void *table, size_t size)
{
   const void *const *ptrs = (const void *const *)table;
   size_t nptrs = size / sizeof(void *);
   for (size_t i = 0; i < nptrs; i++) {
      if (ptrs[i] == NULL)
         aurora_d3d12_log("WARNING: %s slot %zu is NULL!", name, i);
   }
}

static HRESULT APIENTRY
aurora_d3d12_FillDDITable(
   D3D12DDI_HADAPTER hAdapter,
   D3D12DDI_TABLE_TYPE tableType,
   VOID *pTable,
   SIZE_T tableSize,
   UINT tableIndex,
   D3D12DDI_HRTTABLE hRTTable)
{
   struct aurora_d3d12_adapter *adapter =
      (struct aurora_d3d12_adapter *)hAdapter.pDrvPrivate;

   aurora_d3d12_log("FillDDITable type=%u size=%zu idx=%u hRTTbl=%p",
                    (unsigned)tableType, tableSize, tableIndex,
                    hRTTable.handle);

   if (!pTable)
      return E_INVALIDARG;

   switch (tableType) {
   case D3D12DDI_TABLE_TYPE_DEVICE_CORE: {
      memset(pTable, 0, tableSize);
      if (tableSize == sizeof(D3D12DDI_DEVICE_FUNCS_CORE_0088)) {
         D3D12DDI_DEVICE_FUNCS_CORE_0088 *f =
            (D3D12DDI_DEVICE_FUNCS_CORE_0088 *)pTable;
         f->pfnCheckFormatSupport = aurora_d3d12_CheckFormatSupport;
         f->pfnCheckMultisampleQualityLevels = aurora_d3d12_CheckMultisampleQualityLevels;
         f->pfnGetMipPacking = aurora_d3d12_GetMipPacking;
         aurora_d3d12_fill_memory_funcs_0088(f);
         aurora_d3d12_fill_descriptor_funcs_0088(f);
         aurora_d3d12_fill_shader_pso_funcs_0088(f);
         aurora_d3d12_fill_cmdpool_funcs_0088(f);
         aurora_d3d12_fill_queue_device_funcs_0088(f);
         aurora_d3d12_fill_rt_device_funcs_0088(f);
         f->pfnEnumerateMetaCommands = aurora_d3d12_EnumerateMetaCommands;
         f->pfnEnumerateMetaCommandParameters = aurora_d3d12_EnumerateMetaCommandParameters;
         f->pfnCalcPrivateMetaCommandSize = aurora_d3d12_CalcPrivateMetaCommandSize;
         f->pfnCreateMetaCommand = aurora_d3d12_CreateMetaCommand;
         f->pfnDestroyMetaCommand = aurora_d3d12_DestroyMetaCommand;
         f->pfnGetMetaCommandRequiredParameterInfo =
            aurora_d3d12_GetMetaCommandRequiredParameterInfo;
         f->pfnSetBackgroundProcessingMode = aurora_d3d12_SetBackgroundProcessingMode_0063;
         f->pfnImplicitShaderCacheControl = aurora_d3d12_ImplicitShaderCacheControl_0080;
         verify_no_null_slots("DEVICE_CORE_0088", f, sizeof(*f));
         return S_OK;
      }
      if (tableSize == sizeof(D3D12DDI_DEVICE_FUNCS_CORE_0075)) {
         D3D12DDI_DEVICE_FUNCS_CORE_0075 *f =
            (D3D12DDI_DEVICE_FUNCS_CORE_0075 *)pTable;
         f->pfnCheckFormatSupport = aurora_d3d12_CheckFormatSupport;
         f->pfnCheckMultisampleQualityLevels = aurora_d3d12_CheckMultisampleQualityLevels;
         f->pfnGetMipPacking = aurora_d3d12_GetMipPacking;
         aurora_d3d12_fill_memory_funcs_0075(f);
         aurora_d3d12_fill_descriptor_funcs_0075(f);
         aurora_d3d12_fill_shader_pso_funcs_0075(f);
         aurora_d3d12_fill_cmdpool_funcs_0075(f);
         aurora_d3d12_fill_queue_device_funcs_0075(f);
         aurora_d3d12_fill_rt_device_funcs_0075(f);
         f->pfnEnumerateMetaCommands = aurora_d3d12_EnumerateMetaCommands;
         f->pfnEnumerateMetaCommandParameters = aurora_d3d12_EnumerateMetaCommandParameters;
         f->pfnCalcPrivateMetaCommandSize = aurora_d3d12_CalcPrivateMetaCommandSize;
         f->pfnCreateMetaCommand = aurora_d3d12_CreateMetaCommand;
         f->pfnDestroyMetaCommand = aurora_d3d12_DestroyMetaCommand;
         f->pfnGetMetaCommandRequiredParameterInfo =
            aurora_d3d12_GetMetaCommandRequiredParameterInfo;
         f->pfnSetBackgroundProcessingMode = aurora_d3d12_SetBackgroundProcessingMode_0063;
         verify_no_null_slots("DEVICE_CORE_0075", f, sizeof(*f));
         return S_OK;
      }
      if (tableSize == sizeof(D3D12DDI_DEVICE_FUNCS_CORE_0054)) {
         D3D12DDI_DEVICE_FUNCS_CORE_0054 *f =
            (D3D12DDI_DEVICE_FUNCS_CORE_0054 *)pTable;
         f->pfnCheckFormatSupport = aurora_d3d12_CheckFormatSupport;
         f->pfnCheckMultisampleQualityLevels = aurora_d3d12_CheckMultisampleQualityLevels;
         f->pfnGetMipPacking = aurora_d3d12_GetMipPacking;
         aurora_d3d12_fill_memory_funcs_0054(f);
         aurora_d3d12_fill_descriptor_funcs_0054(f);
         aurora_d3d12_fill_shader_pso_funcs_0054(f);
         aurora_d3d12_fill_cmdpool_funcs_0054(f);
         aurora_d3d12_fill_queue_device_funcs_0054(f);
         aurora_d3d12_fill_rt_device_funcs_0054(f);
         f->pfnEnumerateMetaCommands = aurora_d3d12_EnumerateMetaCommands;
         f->pfnEnumerateMetaCommandParameters = aurora_d3d12_EnumerateMetaCommandParameters;
         f->pfnCalcPrivateMetaCommandSize = aurora_d3d12_CalcPrivateMetaCommandSize;
         f->pfnCreateMetaCommand = aurora_d3d12_CreateMetaCommand;
         f->pfnDestroyMetaCommand = aurora_d3d12_DestroyMetaCommand;
         f->pfnGetMetaCommandRequiredParameterInfo =
            aurora_d3d12_GetMetaCommandRequiredParameterInfo;
         verify_no_null_slots("DEVICE_CORE_0054", f, sizeof(*f));
         return S_OK;
      }
      if (tableSize == sizeof(D3D12DDI_DEVICE_FUNCS_CORE_0040)) {
         D3D12DDI_DEVICE_FUNCS_CORE_0040 *f =
            (D3D12DDI_DEVICE_FUNCS_CORE_0040 *)pTable;
         f->pfnCheckFormatSupport = aurora_d3d12_CheckFormatSupport;
         f->pfnCheckMultisampleQualityLevels = aurora_d3d12_CheckMultisampleQualityLevels;
         f->pfnGetMipPacking = aurora_d3d12_GetMipPacking;
         aurora_d3d12_fill_memory_funcs_0040(f);
         aurora_d3d12_fill_descriptor_funcs_0040(f);
         aurora_d3d12_fill_shader_pso_funcs_0040(f);
         aurora_d3d12_fill_cmdpool_funcs_0040(f);
         aurora_d3d12_fill_queue_device_funcs_0040(f);
         verify_no_null_slots("DEVICE_CORE_0040", f, sizeof(*f));
         return S_OK;
      }
      if (tableSize >= sizeof(D3D12DDI_DEVICE_FUNCS_CORE_0025)) {
         D3D12DDI_DEVICE_FUNCS_CORE_0025 *f =
            (D3D12DDI_DEVICE_FUNCS_CORE_0025 *)pTable;
         f->pfnCheckFormatSupport = aurora_d3d12_CheckFormatSupport;
         f->pfnCheckMultisampleQualityLevels = aurora_d3d12_CheckMultisampleQualityLevels;
         f->pfnGetMipPacking = aurora_d3d12_GetMipPacking;
         aurora_d3d12_fill_memory_funcs_0025(f);
         aurora_d3d12_fill_descriptor_funcs_0025(f);
         aurora_d3d12_fill_shader_pso_funcs_0025(f);
         aurora_d3d12_fill_cmdalloc_funcs_0025(f);
         aurora_d3d12_fill_queue_device_funcs_0025(f);
         verify_no_null_slots("DEVICE_CORE_0025", f, sizeof(*f));
         return S_OK;
      }
      return E_INVALIDARG;
   }

   case D3D12DDI_TABLE_TYPE_COMMAND_LIST_3D: {
      memset(pTable, 0, tableSize);
      if (adapter && tableIndex < 4)
         adapter->cmdlist_rt_table[tableIndex] = hRTTable;

      if (tableSize == sizeof(D3D12DDI_COMMAND_LIST_FUNCS_3D_0094)) {
         D3D12DDI_COMMAND_LIST_FUNCS_3D_0094 *f =
            (D3D12DDI_COMMAND_LIST_FUNCS_3D_0094 *)pTable;
         aurora_d3d12_fill_cmdlist_table_0094(f);
         aurora_d3d12_fill_rt_cmdlist_funcs_0094(f);
         verify_no_null_slots("CMDLIST_3D_0094", f, sizeof(*f));
         return S_OK;
      }
      if (tableSize == sizeof(D3D12DDI_COMMAND_LIST_FUNCS_3D_0074)) {
         D3D12DDI_COMMAND_LIST_FUNCS_3D_0074 *f =
            (D3D12DDI_COMMAND_LIST_FUNCS_3D_0074 *)pTable;
         aurora_d3d12_fill_cmdlist_table_0074(f);
         aurora_d3d12_fill_rt_cmdlist_funcs_0074(f);
         verify_no_null_slots("CMDLIST_3D_0074", f, sizeof(*f));
         return S_OK;
      }
      if (tableSize == sizeof(D3D12DDI_COMMAND_LIST_FUNCS_3D_0054)) {
         D3D12DDI_COMMAND_LIST_FUNCS_3D_0054 *f =
            (D3D12DDI_COMMAND_LIST_FUNCS_3D_0054 *)pTable;
         aurora_d3d12_fill_cmdlist_table_0054(f);
         aurora_d3d12_fill_rt_cmdlist_funcs_0054(f);
         verify_no_null_slots("CMDLIST_3D_0054", f, sizeof(*f));
         return S_OK;
      }
      if (tableSize == sizeof(D3D12DDI_COMMAND_LIST_FUNCS_3D_0040)) {
         D3D12DDI_COMMAND_LIST_FUNCS_3D_0040 *f =
            (D3D12DDI_COMMAND_LIST_FUNCS_3D_0040 *)pTable;
         aurora_d3d12_fill_cmdlist_table_0040(f);
         verify_no_null_slots("CMDLIST_3D_0040", f, sizeof(*f));
         return S_OK;
      }
      if (tableSize >= sizeof(D3D12DDI_COMMAND_LIST_FUNCS_3D_0025)) {
         D3D12DDI_COMMAND_LIST_FUNCS_3D_0025 *f =
            (D3D12DDI_COMMAND_LIST_FUNCS_3D_0025 *)pTable;
         aurora_d3d12_fill_cmdlist_table_0025(f);
         verify_no_null_slots("CMDLIST_3D_0025", f, sizeof(*f));
         return S_OK;
      }
      return E_INVALIDARG;
   }

   case D3D12DDI_TABLE_TYPE_COMMAND_QUEUE_3D: {
      if (tableSize < sizeof(D3D12DDI_COMMAND_QUEUE_FUNCS_CORE_0001))
         return E_INVALIDARG;
      D3D12DDI_COMMAND_QUEUE_FUNCS_CORE_0001 *f =
         (D3D12DDI_COMMAND_QUEUE_FUNCS_CORE_0001 *)pTable;
      memset(f, 0, tableSize);
      aurora_d3d12_fill_queue_table(f);
      return S_OK;
   }

   case D3D12DDI_TABLE_TYPE_DXGI:
      return aurora_d3d12_fill_dxgi_table(
         pTable, tableSize, adapter ? adapter->negotiated_ddi_version : 0);

   case D3D12DDI_TABLE_TYPE_0020_EXTENDED_FEATURES: {
      if (tableSize >= sizeof(D3D12DDI_EXTENDED_FEATURES_FUNCS_0021)) {
         D3D12DDI_EXTENDED_FEATURES_FUNCS_0021 *f =
            (D3D12DDI_EXTENDED_FEATURES_FUNCS_0021 *)pTable;
         f->pfnGetSupportedExtendedFeatures =
            aurora_d3d12_GetSupportedExtendedFeatures;
         f->pfnGetSupportedExtendedFeatureVersions =
            aurora_d3d12_GetSupportedExtendedFeatureVersions;
         f->pfnEnableExtendedFeature = aurora_d3d12_EnableExtendedFeature;
         f->pfnSetExtendedFeatureCallbacks =
            aurora_d3d12_SetExtendedFeatureCallbacks;
         return S_OK;
      }
      if (tableSize >= sizeof(D3D12DDI_EXTENDED_FEATURES_FUNCS_0020)) {
         D3D12DDI_EXTENDED_FEATURES_FUNCS_0020 *f =
            (D3D12DDI_EXTENDED_FEATURES_FUNCS_0020 *)pTable;
         f->pfnGetSupportedExtendedFeatures =
            aurora_d3d12_GetSupportedExtendedFeatures;
         f->pfnGetSupportedExtendedFeatureVersions =
            aurora_d3d12_GetSupportedExtendedFeatureVersions;
         f->pfnEnableExtendedFeature = aurora_d3d12_EnableExtendedFeature;
         return S_OK;
      }
      return E_INVALIDARG;
   }

   case D3D12DDI_TABLE_TYPE_0043_RENDER_PASS: {
      if (tableSize < sizeof(D3D12DDI_RENDER_PASS_FUNCS_0043))
         return E_INVALIDARG;
      memset(pTable, 0, tableSize);
      if (adapter)
         adapter->renderpass_rt_table = hRTTable;
      if (adapter &&
          adapter->enabled_render_pass_version ==
             D3D12DDI_FEATURE_VERSION_RENDER_PASS_0043_0) {
         aurora_d3d12_fill_render_pass_table_0043(
            (D3D12DDI_RENDER_PASS_FUNCS_0043 *)pTable);
      } else {
         aurora_d3d12_fill_render_pass_table_0053(
            (D3D12DDI_RENDER_PASS_FUNCS_0053 *)pTable);
      }
      return S_OK;
   }

   case D3D12DDI_TABLE_TYPE_0020_DEVICE_VIDEO: {
      memset(pTable, 0, tableSize);
      if (tableSize == sizeof(D3D12DDI_DEVICE_FUNCS_VIDEO_0082_0)) {
         D3D12DDI_DEVICE_FUNCS_VIDEO_0082_0 *f =
            (D3D12DDI_DEVICE_FUNCS_VIDEO_0082_0 *)pTable;
         aurora_d3d12_fill_device_video_table_0082_0(f);
         verify_no_null_slots("DEVICE_VIDEO_0082_0", f, sizeof(*f));
         return S_OK;
      }
      return E_INVALIDARG;
   }

   case D3D12DDI_TABLE_TYPE_0022_COMMAND_QUEUE_VIDEO_DECODE:
   case D3D12DDI_TABLE_TYPE_0053_COMMAND_QUEUE_VIDEO_ENCODE:
   case D3D12DDI_TABLE_TYPE_0022_COMMAND_QUEUE_VIDEO_PROCESS: {
      if (tableSize < sizeof(D3D12DDI_COMMAND_QUEUE_FUNCS_VIDEO_0020))
         return E_INVALIDARG;
      D3D12DDI_COMMAND_QUEUE_FUNCS_VIDEO_0020 *f =
         (D3D12DDI_COMMAND_QUEUE_FUNCS_VIDEO_0020 *)pTable;
      memset(f, 0, tableSize);
      aurora_d3d12_fill_video_queue_table(f);
      verify_no_null_slots("CMDQUEUE_VIDEO_0020", f, sizeof(*f));
      return S_OK;
   }

   case D3D12DDI_TABLE_TYPE_0022_COMMAND_LIST_VIDEO_DECODE: {
      memset(pTable, 0, tableSize);
      if (adapter)
         adapter->video_decode_cmdlist_rt_table = hRTTable;
      if (tableSize == sizeof(D3D12DDI_COMMAND_LIST_FUNCS_VIDEO_DECODE_0094)) {
         D3D12DDI_COMMAND_LIST_FUNCS_VIDEO_DECODE_0094 *f =
            (D3D12DDI_COMMAND_LIST_FUNCS_VIDEO_DECODE_0094 *)pTable;
         aurora_d3d12_fill_cmdlist_video_decode_0094(f);
         verify_no_null_slots("CMDLIST_VIDEO_DECODE_0094", f, sizeof(*f));
         return S_OK;
      }
      if (tableSize == sizeof(D3D12DDI_COMMAND_LIST_FUNCS_VIDEO_DECODE_0063)) {
         D3D12DDI_COMMAND_LIST_FUNCS_VIDEO_DECODE_0063 *f =
            (D3D12DDI_COMMAND_LIST_FUNCS_VIDEO_DECODE_0063 *)pTable;
         aurora_d3d12_fill_cmdlist_video_decode_0063(f);
         verify_no_null_slots("CMDLIST_VIDEO_DECODE_0063", f, sizeof(*f));
         return S_OK;
      }
      return E_INVALIDARG;
   }

   case D3D12DDI_TABLE_TYPE_0053_COMMAND_LIST_VIDEO_ENCODE: {
      memset(pTable, 0, tableSize);
      if (adapter)
         adapter->video_encode_cmdlist_rt_table = hRTTable;
      if (tableSize == sizeof(D3D12DDI_COMMAND_LIST_FUNCS_VIDEO_ENCODE_0094)) {
         D3D12DDI_COMMAND_LIST_FUNCS_VIDEO_ENCODE_0094 *f =
            (D3D12DDI_COMMAND_LIST_FUNCS_VIDEO_ENCODE_0094 *)pTable;
         aurora_d3d12_fill_cmdlist_video_encode_0094(f);
         verify_no_null_slots("CMDLIST_VIDEO_ENCODE_0094", f, sizeof(*f));
         return S_OK;
      }
      if (tableSize == sizeof(D3D12DDI_COMMAND_LIST_FUNCS_VIDEO_ENCODE_0082_0)) {
         D3D12DDI_COMMAND_LIST_FUNCS_VIDEO_ENCODE_0082_0 *f =
            (D3D12DDI_COMMAND_LIST_FUNCS_VIDEO_ENCODE_0082_0 *)pTable;
         aurora_d3d12_fill_cmdlist_video_encode_0082_0(f);
         verify_no_null_slots("CMDLIST_VIDEO_ENCODE_0082_0", f, sizeof(*f));
         return S_OK;
      }
      return E_INVALIDARG;
   }

   case D3D12DDI_TABLE_TYPE_0022_COMMAND_LIST_VIDEO_PROCESS: {
      memset(pTable, 0, tableSize);
      if (adapter)
         adapter->video_process_cmdlist_rt_table = hRTTable;
      if (tableSize == sizeof(D3D12DDI_COMMAND_LIST_FUNCS_VIDEO_PROCESS_0094)) {
         D3D12DDI_COMMAND_LIST_FUNCS_VIDEO_PROCESS_0094 *f =
            (D3D12DDI_COMMAND_LIST_FUNCS_VIDEO_PROCESS_0094 *)pTable;
         aurora_d3d12_fill_cmdlist_video_process_0094(f);
         verify_no_null_slots("CMDLIST_VIDEO_PROCESS_0094", f, sizeof(*f));
         return S_OK;
      }
      if (tableSize == sizeof(D3D12DDI_COMMAND_LIST_FUNCS_VIDEO_PROCESS_0063)) {
         D3D12DDI_COMMAND_LIST_FUNCS_VIDEO_PROCESS_0063 *f =
            (D3D12DDI_COMMAND_LIST_FUNCS_VIDEO_PROCESS_0063 *)pTable;
         aurora_d3d12_fill_cmdlist_video_process_0063(f);
         verify_no_null_slots("CMDLIST_VIDEO_PROCESS_0063", f, sizeof(*f));
         return S_OK;
      }
      return E_INVALIDARG;
   }

   default:
      aurora_d3d12_log("FillDDITable unsupported type=%u", (unsigned)tableType);
      return E_INVALIDARG;
   }
}

/* =========================================================================
 * Exported entry point: OpenAdapter12
 * ========================================================================= */
__declspec(dllexport) HRESULT APIENTRY OpenAdapter12(D3D12DDIARG_OPENADAPTER *pOpenData);

__declspec(dllexport) HRESULT APIENTRY
OpenAdapter12(D3D12DDIARG_OPENADAPTER *pOpenData)
{
   aurora_d3d12_log("OpenAdapter12 ENTER pOpenData=%p", pOpenData);
   if (!pOpenData || !pOpenData->pAdapterCallbacks || !pOpenData->pAdapterFuncs)
      return E_INVALIDARG;

   struct aurora_d3d12_adapter *adapter =
      (struct aurora_d3d12_adapter *)calloc(1, sizeof(*adapter));
   if (!adapter)
      return E_OUTOFMEMORY;

   adapter->rt_adapter = pOpenData->hRTAdapter;
   adapter->callbacks = *pOpenData->pAdapterCallbacks;

   if (adapter->callbacks.pfnQueryAdapterInfoCb) {
      D3DDDICB_QUERYADAPTERINFO qai;
      memset(&qai, 0, sizeof(qai));
      qai.pPrivateDriverData = &adapter->identity;
      qai.PrivateDriverDataSize = sizeof(adapter->identity);
      HRESULT hr = adapter->callbacks.pfnQueryAdapterInfoCb(
         adapter->rt_adapter.handle, &qai);
      if (SUCCEEDED(hr) &&
          adapter->identity.magic == AGXW_ADAPTER_IDENTITY_MAGIC &&
          adapter->identity.version == AGXW_ADAPTER_IDENTITY_VERSION &&
          adapter->identity.struct_size == sizeof(adapter->identity)) {
         adapter->has_identity = true;
         struct agx_d3dkmt_adapter_desc descs[8];
         uint32_t desc_count = 0;
         if (agx_d3dkmt_enumerate_adapters_ex(descs, ARRAY_SIZE(descs),
                                              &desc_count)) {
            uint32_t n = desc_count < ARRAY_SIZE(descs)
                            ? desc_count
                            : (uint32_t)ARRAY_SIZE(descs);
            adapter->has_luid = agx_d3dkmt_resolve_unique_adapter_luid(
               descs, n, adapter->identity.chip_id,
               adapter->identity.gpu_generation,
               adapter->identity.gpu_variant,
               adapter->identity.gpu_revision, &adapter->luid);
         }
         aurora_d3d12_log("OpenAdapter12 AGXW chip=0x%x gen=%u var=%u rev=%u "
                          "luid=%08x:%08x(valid=%d)",
                          adapter->identity.chip_id,
                          adapter->identity.gpu_generation,
                          adapter->identity.gpu_variant,
                          adapter->identity.gpu_revision,
                          (unsigned)adapter->luid.HighPart,
                          (unsigned)adapter->luid.LowPart,
                          adapter->has_luid ? 1 : 0);
      }
   }

   D3D12DDI_ADAPTERFUNCS *af = pOpenData->pAdapterFuncs;
   af->pfnCalcPrivateDeviceSize = aurora_d3d12_CalcPrivateDeviceSize;
   af->pfnCreateDevice = aurora_d3d12_CreateDevice;
   af->pfnCloseAdapter = aurora_d3d12_CloseAdapter;
   af->pfnGetSupportedVersions = aurora_d3d12_GetSupportedVersions;
   af->pfnGetCaps = aurora_d3d12_GetCaps;
   af->pfnGetOptionalDDITables = aurora_d3d12_GetOptionalDDITables;
   af->pfnFillDDITable = aurora_d3d12_FillDDITable;
   af->pfnDestroyDevice = aurora_d3d12_DestroyDevice;

   pOpenData->hAdapter.pDrvPrivate = adapter;
   return S_OK;
}

BOOL WINAPI
DllMain(HINSTANCE hinst, DWORD reason, LPVOID reserved)
{
   (void)hinst;
   (void)reserved;
   if (reason == DLL_PROCESS_ATTACH)
      DisableThreadLibraryCalls(hinst);
   return TRUE;
}
