/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * AuroraD3D12 adapter entry point (OpenAdapter12), capability reporting,
 * DDI table dispatch, WDDM 2.1 callback trampolines, and in-process
 * Honeykrisp device initialization sharing the D3D12 runtime's WDDM VM.
 */

#include "aurora_d3d12.h"
#include "agx_bridge_vma.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* =========================================================================
 * Bounded diagnostic logger (C:\Windows\Temp\aurora_d3d12.log)
 * ========================================================================= */
static SRWLOCK g_log_lock = SRWLOCK_INIT;
static uint32_t g_log_lines = 0;
static volatile LONG g_log_enabled = -1; /* -1=uninit, 0=off, 1=on */
#define AURORA_D3D12_MAX_LOG_LINES 4096u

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

/* =========================================================================
 * In-process Honeykrisp bring-up
 * ========================================================================= */
static bool
aurora_d3d12_init_honeykrisp(struct aurora_d3d12_device *dev)
{
   VkApplicationInfo app_info = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .pApplicationName = "AuroraD3D12",
      .applicationVersion = 1,
      .pEngineName = "AuroraD3D12",
      .engineVersion = 1,
      .apiVersion = VK_API_VERSION_1_3,
   };
   VkInstanceCreateInfo inst_ci = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app_info,
   };

   VkResult res = hk_CreateInstance(&inst_ci, NULL, &dev->vk_instance);
   if (res != VK_SUCCESS) {
      aurora_d3d12_log("hk_CreateInstance failed: %d", (int)res);
      return false;
   }

   struct hk_instance *hk_inst = hk_instance_from_handle(dev->vk_instance);
   dev->vki = &hk_inst->vk.dispatch_table;

   uint32_t pd_count = 4;
   VkPhysicalDevice pds[4];
   res = dev->vki->EnumeratePhysicalDevices(dev->vk_instance, &pd_count, pds);
   if ((res != VK_SUCCESS && res != VK_INCOMPLETE) || pd_count == 0) {
      aurora_d3d12_log("EnumeratePhysicalDevices failed: res=%d count=%u",
                       (int)res, pd_count);
      return false;
   }
   dev->vk_pdev = pds[0];
   dev->vk_queue_family = 0;

   float prio = 1.0f;
   VkDeviceQueueCreateInfo qci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueFamilyIndex = dev->vk_queue_family,
      .queueCount = 1,
      .pQueuePriorities = &prio,
   };

   const char *wanted_exts[] = {
      VK_KHR_EXTERNAL_MEMORY_WIN32_EXTENSION_NAME,
      VK_KHR_DYNAMIC_RENDERING_EXTENSION_NAME,
      VK_KHR_SYNCHRONIZATION_2_EXTENSION_NAME,
      VK_KHR_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME,
      VK_EXT_SCALAR_BLOCK_LAYOUT_EXTENSION_NAME,
      VK_EXT_DESCRIPTOR_INDEXING_EXTENSION_NAME,
      VK_EXT_EXTENDED_DYNAMIC_STATE_EXTENSION_NAME,
      VK_EXT_EXTENDED_DYNAMIC_STATE_2_EXTENSION_NAME,
      VK_EXT_EXTENDED_DYNAMIC_STATE_3_EXTENSION_NAME,
      VK_EXT_VERTEX_INPUT_DYNAMIC_STATE_EXTENSION_NAME,
   };

   struct hk_physical_device *hk_pdev = hk_physical_device_from_handle(dev->vk_pdev);

   /* Query supported extensions and enable only what Honeykrisp advertises. */
   const char *exts[16];
   uint32_t ext_count = 0;
   uint32_t avail_count = 0;
   hk_pdev->vk.dispatch_table.EnumerateDeviceExtensionProperties(
      dev->vk_pdev, NULL, &avail_count, NULL);
   VkExtensionProperties *avail = avail_count
      ? (VkExtensionProperties *)calloc(avail_count, sizeof(*avail))
      : NULL;
   if (avail) {
      hk_pdev->vk.dispatch_table.EnumerateDeviceExtensionProperties(
         dev->vk_pdev, NULL, &avail_count, avail);
      for (uint32_t i = 0; i < sizeof(wanted_exts) / sizeof(wanted_exts[0]); i++) {
         for (uint32_t j = 0; j < avail_count; j++) {
            if (strcmp(avail[j].extensionName, wanted_exts[i]) == 0) {
               exts[ext_count++] = wanted_exts[i];
               break;
            }
         }
      }
      free(avail);
   }

   /* Query exact supported Vulkan 1.0/1.2/1.3/EDS features so CreateDevice
    * never fails with VK_ERROR_FEATURE_NOT_PRESENT (-8) on any AGX gen. */
   VkPhysicalDeviceExtendedDynamicStateFeaturesEXT eds1 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_FEATURES_EXT,
   };
   VkPhysicalDeviceVulkan13Features f13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .pNext = &eds1,
   };
   VkPhysicalDeviceVulkan12Features f12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .pNext = &f13,
   };
   VkPhysicalDeviceFeatures2 f2 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
      .pNext = &f12,
   };
   hk_pdev->vk.dispatch_table.GetPhysicalDeviceFeatures2(dev->vk_pdev, &f2);
   /* Disable sparse/robustness/variable-rate features that might add overhead */
   f2.features.robustBufferAccess = VK_FALSE;
   f2.features.sparseBinding = VK_FALSE;
   f2.features.sparseResidencyBuffer = VK_FALSE;
   f2.features.sparseResidencyImage2D = VK_FALSE;
   f2.features.sparseResidencyImage3D = VK_FALSE;
   f2.features.sparseResidency2Samples = VK_FALSE;
   f2.features.sparseResidency4Samples = VK_FALSE;
   f2.features.sparseResidency8Samples = VK_FALSE;
   f2.features.sparseResidency16Samples = VK_FALSE;
   f2.features.sparseResidencyAliased = VK_FALSE;
   f12.bufferDeviceAddressCaptureReplay = VK_FALSE;
   f12.bufferDeviceAddressMultiDevice = VK_FALSE;

   VkDeviceCreateInfo dci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &f2,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &qci,
      .enabledExtensionCount = ext_count,
      .ppEnabledExtensionNames = exts,
   };

   /* First attempt: direct runtime-device bridge sharing D3D12Core's WDDM VM.
    * Claim bridge VMA partition 1 ([1/8, 1/4)) so AuroraD3D12 never collides
    * with AuroraD3D11 ([0, 1/8)) in processes loading both (e.g. Taskmgr). */
   agx_bridge_vma_set_partition(1u);
   hk_set_thread_rt_bridge(&dev->bridge);
   res = hk_pdev->vk.dispatch_table.CreateDevice(dev->vk_pdev, &dci, NULL,
                                                 &dev->vk_device);
   if (res == VK_SUCCESS) {
      dev->hk_using_rt_bridge = true;
      aurora_d3d12_log("hk_CreateDevice SUCCEEDED via direct RT bridge!");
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
      aurora_d3d12_log("hk_CreateDevice SUCCEEDED via standalone D3DKMT winsys");
   }

   struct hk_device *hk_dev = hk_device_from_handle(dev->vk_device);
   dev->vkt = &hk_dev->vk.dispatch_table;
   dev->vkt->GetDeviceQueue(dev->vk_device, dev->vk_queue_family, 0,
                            &dev->vk_queue);

   VkPhysicalDeviceMemoryProperties mp;
   memset(&mp, 0, sizeof(mp));
   hk_pdev->vk.dispatch_table.GetPhysicalDeviceMemoryProperties(dev->vk_pdev,
                                                                &mp);

   dev->mem_type_local_import = 0;
   dev->mem_type_device = 0;
   dev->mem_type_upload = 0;
   dev->mem_type_readback = 0;

   bool found_import = false;
   bool found_upload = false;
   bool found_readback = false;
   for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
      VkMemoryPropertyFlags pf = mp.memoryTypes[i].propertyFlags;
      aurora_d3d12_log("  vk memType[%u]: flags=0x%x heap=%u",
                       i, (unsigned)pf, mp.memoryTypes[i].heapIndex);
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

   VkPipelineCacheCreateInfo pc_ci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
   };
   dev->vkt->CreatePipelineCache(dev->vk_device, &pc_ci, NULL,
                                 &dev->pipeline_cache);

   VkDescriptorPoolSize pool_sizes[] = {
      { VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 512 },
      { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1024 },
      { VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 512 },
      { VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 512 },
      { VK_DESCRIPTOR_TYPE_SAMPLER, 256 },
      { VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 256 },
      { VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, 256 },
   };
   VkDescriptorPoolCreateInfo dp_ci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT,
      .maxSets = 512,
      .poolSizeCount = (uint32_t)(sizeof(pool_sizes) / sizeof(pool_sizes[0])),
      .pPoolSizes = pool_sizes,
   };
   dev->vkt->CreateDescriptorPool(dev->vk_device, &dp_ci, NULL,
                                  &dev->fallback_desc_pool);

   dev->hk_ready = true;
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
   dev->kt_callbacks = *pArgs->pKTCallbacks;
   dev->bridge_kt_callbacks = *pArgs->pKTCallbacks;
   dev->rt_callbacks = *pArgs->p12UMCallbacks_0022;
   InitializeSRWLock(&dev->res_lock);
   InitializeSRWLock(&dev->queue_lock);

   const D3DDDI_DEVICECALLBACKS *kt = pArgs->pKTCallbacks;
   const D3D12DDI_CORELAYER_DEVICECALLBACKS_0022 *um =
      pArgs->p12UMCallbacks_0022;

   uint32_t kt_mask = 0;
   if (kt->pfnAllocateCb) kt_mask |= (1u << 0);
   if (kt->pfnDeallocate2Cb) kt_mask |= (1u << 1);
   if (kt->pfnCreateContextVirtualCb) kt_mask |= (1u << 2);
   if (kt->pfnDestroyContextCb) kt_mask |= (1u << 3);
   if (kt->pfnCreatePagingQueueCb) kt_mask |= (1u << 4);
   if (kt->pfnDestroyPagingQueueCb) kt_mask |= (1u << 5);
   if (kt->pfnMakeResidentCb) kt_mask |= (1u << 6);
   if (kt->pfnEvictCb) kt_mask |= (1u << 7);
   if (kt->pfnCreateSynchronizationObject2Cb) kt_mask |= (1u << 8);
   if (kt->pfnDestroySynchronizationObjectCb) kt_mask |= (1u << 9);
   if (kt->pfnEscapeCb) kt_mask |= (1u << 10);
   if (kt->pfnReserveGpuVirtualAddressCb) kt_mask |= (1u << 11);
   if (kt->pfnFreeGpuVirtualAddressCb) kt_mask |= (1u << 12);
   if (kt->pfnMapGpuVirtualAddressCb) kt_mask |= (1u << 13);
   if (kt->pfnUpdateGpuVirtualAddressCb) kt_mask |= (1u << 14);
   if (kt->pfnLock2Cb) kt_mask |= (1u << 15);
   if (kt->pfnUnlock2Cb) kt_mask |= (1u << 16);
   if (kt->pfnInvalidateCacheCb) kt_mask |= (1u << 17);
   if (kt->pfnSubmitCommandCb) kt_mask |= (1u << 18);
   if (kt->pfnSignalSynchronizationObjectFromCpuCb) kt_mask |= (1u << 19);
   if (kt->pfnSignalSynchronizationObjectFromGpuCb) kt_mask |= (1u << 20);
   if (kt->pfnWaitForSynchronizationObjectFromCpuCb) kt_mask |= (1u << 21);
   if (kt->pfnWaitForSynchronizationObjectFromGpuCb) kt_mask |= (1u << 22);

   uint32_t um_mask = 0;
   if (um->pfnAllocateCb) um_mask |= (1u << 0);
   if (um->pfnDeallocateCb) um_mask |= (1u << 1);
   if (um->pfnCreateContextVirtualCb) um_mask |= (1u << 2);
   if (um->pfnDestroyContextCb) um_mask |= (1u << 3);
   if (um->pfnCreatePagingQueueCb) um_mask |= (1u << 4);
   if (um->pfnDestroyPagingQueueCb) um_mask |= (1u << 5);
   if (um->pfnMakeResidentCb) um_mask |= (1u << 6);
   if (um->pfnEvictCb) um_mask |= (1u << 7);

   aurora_d3d12_log("CreateDevice iface=0x%x ver=0x%x flags=0x%x hRTDev=%p "
                    "kt_mask=0x%06x um_mask=0x%02x",
                    pArgs->Interface, pArgs->Version, (unsigned)pArgs->Flags,
                    dev->rt_device.handle, kt_mask, um_mask);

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
      if (dev->fallback_desc_pool)
         dev->vkt->DestroyDescriptorPool(dev->vk_device,
                                         dev->fallback_desc_pool, NULL);
      if (dev->pipeline_cache)
         dev->vkt->DestroyPipelineCache(dev->vk_device,
                                        dev->pipeline_cache, NULL);
      if (dev->default_sampler)
         dev->vkt->DestroySampler(dev->vk_device, dev->default_sampler, NULL);
      if (dev->empty_dsl)
         dev->vkt->DestroyDescriptorSetLayout(dev->vk_device,
                                              dev->empty_dsl, NULL);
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
   static const UINT64 kVersions[] = {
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
   aurora_d3d12_log("GetSupportedVersions -> 0x%016llx (count=%u)",
                    (unsigned long long)kVersions[0], count);
   return S_OK;
}

static HRESULT APIENTRY
aurora_d3d12_GetCaps(
   D3D12DDI_HADAPTER hAdapter,
   CONST D3D12DDIARG_GETCAPS *pArgs)
{
   struct aurora_d3d12_adapter *adapter =
      (struct aurora_d3d12_adapter *)hAdapter.pDrvPrivate;
   (void)adapter;

   if (!pArgs || !pArgs->pData)
      return E_INVALIDARG;

   HRESULT hr = S_OK;
   switch (pArgs->Type) {
   case D3D12DDICAPS_TYPE_MEMORY_ARCHITECTURE: {
      if (pArgs->DataSize < sizeof(D3D12DDI_MEMORY_ARCHITECTURE_CAPS)) {
         hr = E_INVALIDARG; break;
      }
      D3D12DDI_MEMORY_ARCHITECTURE_CAPS *c =
         (D3D12DDI_MEMORY_ARCHITECTURE_CAPS *)pArgs->pData;
      memset(c, 0, pArgs->DataSize);
      c->UMA = TRUE;
      c->IOCoherent = TRUE;
      c->CacheCoherent = TRUE;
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
      if (pArgs->DataSize >= sizeof(D3D12DDI_SHADER_CAPS_0012)) {
         D3D12DDI_SHADER_CAPS_0012 *c =
            (D3D12DDI_SHADER_CAPS_0012 *)pArgs->pData;
         memset(c, 0, pArgs->DataSize);
         c->MinPrecision = D3D12DDI_SHADER_MIN_PRECISION_16_BIT;
         c->Doubles = FALSE;
         c->ShaderSpecifiedStencilRef = TRUE;
         c->TypedUAVLoadAdditionalFormats = TRUE;
         c->ROVs = FALSE;
         c->WaveOps = TRUE;
         c->WaveLaneCountMin = 32;
         c->WaveLaneCountMax = 32;
         c->TotalLaneCount = 1024;
         break;
      }
      memset(pArgs->pData, 0, pArgs->DataSize);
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
      };
      const UINT count = (UINT)(sizeof(kModels) / sizeof(kModels[0]));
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
      if (pArgs->DataSize < sizeof(D3D12DDI_D3D12_OPTIONS_DATA_0025)) {
         hr = E_INVALIDARG; break;
      }
      D3D12DDI_D3D12_OPTIONS_DATA_0025 *o =
         (D3D12DDI_D3D12_OPTIONS_DATA_0025 *)pArgs->pData;
      memset(o, 0, pArgs->DataSize);
      o->ResourceBindingTier = D3D12DDI_RESOURCE_BINDING_TIER_3;
      o->ConservativeRasterizationTier =
         D3D12DDI_CONSERVATIVE_RASTERIZATION_TIER_NOT_SUPPORTED;
      o->TiledResourcesTier = D3D12DDI_TILED_RESOURCES_TIER_NOT_SUPPORTED;
      o->CrossNodeSharingTier = D3D12DDI_CROSS_NODE_SHARING_TIER_NOT_SUPPORTED;
      o->VPAndRTArrayIndexFromAnyShaderFeedingRasterizerSupportedWithoutGSEmulation = TRUE;
      o->OutputMergerLogicOp = TRUE;
      o->ResourceHeapTier = D3D12DDI_RESOURCE_HEAP_TIER_2;
      o->DepthBoundsTestSupported = TRUE;
      break;
   }

   case D3D12DDICAPS_TYPE_3DPIPELINESUPPORT: {
      if (pArgs->DataSize < sizeof(D3D12DDI_3DPIPELINELEVEL)) {
         hr = E_INVALIDARG; break;
      }
      *(D3D12DDI_3DPIPELINELEVEL *)pArgs->pData = D3D12DDI_3DPIPELINELEVEL_11_1;
      break;
   }

   case D3D12DDICAPS_TYPE_0081_3DPIPELINESUPPORT1: {
      if (pArgs->DataSize < sizeof(D3D12DDI_3DPIPELINESUPPORT1_DATA_0081)) {
         hr = E_INVALIDARG; break;
      }
      D3D12DDI_3DPIPELINESUPPORT1_DATA_0081 *p =
         (D3D12DDI_3DPIPELINESUPPORT1_DATA_0081 *)pArgs->pData;
      p->MaximumDriverSupportedFeatureLevel = D3D12DDI_3DPIPELINELEVEL_11_1;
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
         if (pArgs->DataSize >= sizeof(D3D12DDI_TEXTURE_LAYOUT_CAPS_0001)) {
            D3D12DDI_TEXTURE_LAYOUT_CAPS_0001 *tl =
               (D3D12DDI_TEXTURE_LAYOUT_CAPS_0001 *)pArgs->pData;
            tl->DeviceDependentLayoutCount = 0;
            tl->DeviceDependentSwizzleCount = 0;
            tl->Supports64KStandardSwizzle = FALSE;
            tl->SupportsRowMajorTexture = FALSE;
            break;
         }
         if (pArgs->DataSize >= sizeof(D3D12DDI_TEXTURE_LAYOUT_CAPS)) {
            D3D12DDI_TEXTURE_LAYOUT_CAPS *tl =
               (D3D12DDI_TEXTURE_LAYOUT_CAPS *)pArgs->pData;
            tl->DeviceDependentLayoutCount = 0;
            tl->DeviceDependentSwizzleCount = 0;
            tl->Supports64KStandardSwizzle = FALSE;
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
      const UINT *info = (const UINT *)pArgs->pInfo;
      if (info) {
         aurora_d3d12_log("  TEXTURE_LAYOUT_SETS layout=%u funcUnit=%u",
                          info[0], info[1]);
      }
      D3D12DDI_ROW_MAJOR_LAYOUT_CAPS *rm =
         (D3D12DDI_ROW_MAJOR_LAYOUT_CAPS *)pArgs->pData;
      memset(rm, 0, sizeof(*rm));
      /* Single tier covering all element sizes up to 16 bytes; SubCaps[1]
       * MUST remain zeroed (D3D12Core rejects non-increasing MaxElementSize). */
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
   (void)hAdapter;
   (void)pTableRequests;
   if (!puEntries)
      return E_INVALIDARG;
   aurora_d3d12_log("GetOptionalDDITables pReq=%p in=%u",
                    pTableRequests, *puEntries);
   *puEntries = 0;
   return S_OK;
}

static HRESULT APIENTRY
aurora_d3d12_GetSupportedExtendedFeatures(
   D3D12DDI_HDEVICE hDevice, UINT32 *puFeatures,
   D3D12DDI_FEATURE_0020 *pFeatures)
{
   (void)hDevice; (void)pFeatures;
   aurora_d3d12_log("GetSupportedExtendedFeatures pFeat=%p", pFeatures);
   if (puFeatures) *puFeatures = 0;
   return S_OK;
}

static HRESULT APIENTRY
aurora_d3d12_GetSupportedExtendedFeatureVersions(
   D3D12DDI_HDEVICE hDevice, D3D12DDI_FEATURE_0020 Feature,
   UINT32 *puVersions, UINT32 *pVersions)
{
   (void)hDevice; (void)pVersions;
   aurora_d3d12_log("GetSupportedExtendedFeatureVersions feat=%u", (unsigned)Feature);
   if (puVersions) *puVersions = 0;
   return S_OK;
}

static HRESULT APIENTRY
aurora_d3d12_EnableExtendedFeature(
   D3D12DDI_HDEVICE hDevice, D3D12DDI_FEATURE_0020 Feature, UINT32 Version)
{
   (void)hDevice;
   aurora_d3d12_log("EnableExtendedFeature feat=%u ver=%u", (unsigned)Feature, Version);
   return S_OK;
}

static HRESULT APIENTRY
aurora_d3d12_SetExtendedFeatureCallbacks(
   D3D12DDI_HDEVICE hDevice, D3D12DDI_TABLE_TYPE Table,
   const void *pTable, SIZE_T TableSize)
{
   (void)hDevice; (void)pTable;
   aurora_d3d12_log("SetExtendedFeatureCallbacks table=%u size=%zu",
                    (unsigned)Table, TableSize);
   return S_OK;
}

static HRESULT APIENTRY
aurora_d3d12_FillDDITable(
   D3D12DDI_HADAPTER hAdapter,
   D3D12DDI_TABLE_TYPE tableType,
   VOID *pTable,
   SIZE_T tableSize,
   UINT ddiVersion,
   D3D12DDI_HRTTABLE hRTTable)
{
   struct aurora_d3d12_adapter *adapter =
      (struct aurora_d3d12_adapter *)hAdapter.pDrvPrivate;

   aurora_d3d12_log("FillDDITable type=%u size=%zu ver=0x%x hRTTbl=%p",
                    (unsigned)tableType, tableSize, ddiVersion,
                    hRTTable.handle);

   if (!pTable)
      return E_INVALIDARG;

   switch (tableType) {
   case D3D12DDI_TABLE_TYPE_DEVICE_CORE: {
      if (tableSize < sizeof(D3D12DDI_DEVICE_FUNCS_CORE_0025)) {
         aurora_d3d12_log("FillDDITable DEVICE_CORE too small (%zu < %zu)",
                          tableSize, sizeof(D3D12DDI_DEVICE_FUNCS_CORE_0025));
         return E_INVALIDARG;
      }
      D3D12DDI_DEVICE_FUNCS_CORE_0025 *f =
         (D3D12DDI_DEVICE_FUNCS_CORE_0025 *)pTable;
      memset(f, 0, tableSize);
      f->pfnCheckFormatSupport = aurora_d3d12_CheckFormatSupport;
      f->pfnCheckMultisampleQualityLevels =
         aurora_d3d12_CheckMultisampleQualityLevels;
      f->pfnGetMipPacking = aurora_d3d12_GetMipPacking;
      aurora_d3d12_fill_memory_funcs(f);
      aurora_d3d12_fill_descriptor_funcs(f);
      aurora_d3d12_fill_shader_pso_funcs(f);
      aurora_d3d12_fill_cmdalloc_funcs(f);
      aurora_d3d12_fill_queue_device_funcs(f);

      /* Verify no NULL slots remain in DEVICE_CORE_0025. */
      const void *const *ptrs = (const void *const *)f;
      size_t nptrs = sizeof(*f) / sizeof(void *);
      for (size_t i = 0; i < nptrs; i++) {
         if (ptrs[i] == NULL)
            aurora_d3d12_log("WARNING: DEVICE_CORE_0025 slot %zu is NULL!", i);
      }
      return S_OK;
   }

   case D3D12DDI_TABLE_TYPE_COMMAND_LIST_3D: {
      if (tableSize < sizeof(D3D12DDI_COMMAND_LIST_FUNCS_3D_0025)) {
         aurora_d3d12_log("FillDDITable CMDLIST_3D too small (%zu < %zu)",
                          tableSize,
                          sizeof(D3D12DDI_COMMAND_LIST_FUNCS_3D_0025));
         return E_INVALIDARG;
      }
      D3D12DDI_COMMAND_LIST_FUNCS_3D_0025 *f =
         (D3D12DDI_COMMAND_LIST_FUNCS_3D_0025 *)pTable;
      memset(f, 0, tableSize);
      aurora_d3d12_fill_cmdlist_table(f);
      if (adapter && ddiVersion < 4)
         adapter->cmdlist_rt_table[ddiVersion] = hRTTable;
      const void *const *ptrs = (const void *const *)f;
      size_t nptrs = sizeof(*f) / sizeof(void *);
      for (size_t i = 0; i < nptrs; i++) {
         if (ptrs[i] == NULL)
            aurora_d3d12_log("WARNING: CMDLIST_3D_0025 slot %zu is NULL!", i);
      }
      return S_OK;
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
      return aurora_d3d12_fill_dxgi_table(pTable, tableSize);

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
          adapter->identity.magic == AURORA_AGXW_IDENTITY_MAGIC) {
         adapter->has_identity = true;
         aurora_d3d12_log("OpenAdapter12 AGXW chip=0x%x gen=%u var=%u rev=%u",
                          adapter->identity.chip_id,
                          adapter->identity.gpu_generation,
                          adapter->identity.gpu_variant,
                          adapter->identity.gpu_revision);
      } else {
         aurora_d3d12_log("OpenAdapter12 QueryAdapterInfoCb hr=0x%08x magic=0x%08x",
                          (unsigned)hr, adapter->identity.magic);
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
   aurora_d3d12_log("OpenAdapter12 OK adapter=%p", adapter);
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
