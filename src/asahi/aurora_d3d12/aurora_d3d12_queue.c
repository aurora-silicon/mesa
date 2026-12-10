/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * D3D12 Command Queues, WDDM 2.1 Context & Monitored-Fence Sync Bridge,
 * Fences, Query Heaps, Command Signatures, and DXGI DDI Base Table.
 */

#include "aurora_d3d12.h"

#include <stdlib.h>
#include <string.h>

/* =========================================================================
 * Command Queue Lifecycle & Execution
 * ========================================================================= */
static SIZE_T APIENTRY
aurora_d3d12_CalcPrivateCommandQueueSize(
   D3D12DDI_HDEVICE hDevice, CONST D3D12DDIARG_CREATECOMMANDQUEUE_0023 *pArgs)
{
   (void)hDevice; (void)pArgs;
   return sizeof(struct aurora_d3d12_queue);
}

static HRESULT APIENTRY
aurora_d3d12_CreateCommandQueue(
   D3D12DDI_HDEVICE hDevice,
   CONST D3D12DDIARG_CREATECOMMANDQUEUE_0023 *pArgs,
   D3D12DDI_HCOMMANDQUEUE hQueue,
   D3D12DDI_HRTCOMMANDQUEUE hRTQueue)
{
   struct aurora_d3d12_device *dev =
      (struct aurora_d3d12_device *)hDevice.pDrvPrivate;
   struct aurora_d3d12_queue *q =
      (struct aurora_d3d12_queue *)hQueue.pDrvPrivate;
   if (!dev || !q || !pArgs)
      return E_INVALIDARG;

   memset(q, 0, sizeof(*q));
   q->dev = dev;
   q->rt_queue = hRTQueue;
   q->flags = pArgs->QueueFlags;

   /* Create a WDDM 2.1 virtual context bound to hRTCommandQueue so D3D12Core
    * routes ID3D12CommandQueue::Signal/Wait and DXGI Present through it.
    * AppleAgxWddm requires the versioned 24-byte agxw_context_private ABI. */
   if (dev->rt_callbacks.pfnCreateContextVirtualCb) {
      struct aurora_agxw_context_private priv;
      memset(&priv, 0, sizeof(priv));
      priv.version = AURORA_AGXW_CONTEXT_PRIVATE_VERSION;
      priv.struct_size = sizeof(priv);
      priv.priority = AURORA_AGXW_PRIORITY_MEDIUM;
      priv.flags = AURORA_AGXW_CONTEXT_FLAG_VA_INTERLOCK;
      priv.usc_exec_base =
         (dev->adapter && dev->adapter->has_identity &&
          dev->adapter->identity.gpu_generation >= 15u)
            ? AURORA_AGXW_42BIT_USC_EXEC_BASE
            : AURORA_AGXW_VM_USER_START;

      D3DDDICB_CREATECONTEXTVIRTUAL ccv;
      memset(&ccv, 0, sizeof(ccv));
      ccv.NodeOrdinal = 0; /* AGXW_NODE_3D */
      ccv.EngineAffinity = 1;
      ccv.pPrivateDriverData = &priv;
      ccv.PrivateDriverDataSize = sizeof(priv);
      HRESULT hr = dev->rt_callbacks.pfnCreateContextVirtualCb(hRTQueue, &ccv);
      if (SUCCEEDED(hr) && ccv.hContext) {
         q->wddm_ctx_handle = ccv.hContext;
         q->has_wddm_ctx = true;
         aurora_d3d12_log("CreateCommandQueue flags=0x%x gen=%u usc=0x%llx hCtx=%p",
                          (unsigned)q->flags,
                          dev->adapter ? dev->adapter->identity.gpu_generation : 0u,
                          (unsigned long long)priv.usc_exec_base,
                          q->wddm_ctx_handle);
      } else {
         aurora_d3d12_log("CreateCommandQueue CreateContextVirtualCb failed hr=0x%08x flags=0x%x gen=%u usc=0x%llx",
                          (unsigned)hr, (unsigned)q->flags,
                          dev->adapter ? dev->adapter->identity.gpu_generation : 0u,
                          (unsigned long long)priv.usc_exec_base);
      }
   }
   return S_OK;
}

static VOID APIENTRY
aurora_d3d12_DestroyCommandQueue(D3D12DDI_HDEVICE hDevice,
                                 D3D12DDI_HCOMMANDQUEUE hQueue)
{
   struct aurora_d3d12_device *dev =
      (struct aurora_d3d12_device *)hDevice.pDrvPrivate;
   struct aurora_d3d12_queue *q =
      (struct aurora_d3d12_queue *)hQueue.pDrvPrivate;
   if (!dev || !q)
      return;
   if (q->has_wddm_ctx && q->wddm_ctx_handle &&
       dev->rt_callbacks.pfnDestroyContextCb) {
      D3DDDICB_DESTROYCONTEXT dc;
      memset(&dc, 0, sizeof(dc));
      dc.hContext = q->wddm_ctx_handle;
      dev->rt_callbacks.pfnDestroyContextCb(q->rt_queue, &dc);
      q->wddm_ctx_handle = NULL;
      q->has_wddm_ctx = false;
   }
}

static VOID APIENTRY
aurora_d3d12_ExecuteCommandLists(D3D12DDI_HCOMMANDQUEUE hQueue,
                                 UINT Count,
                                 CONST D3D12DDI_HCOMMANDLIST *pCmdLists)
{
   struct aurora_d3d12_queue *q =
      (struct aurora_d3d12_queue *)hQueue.pDrvPrivate;
   if (!q || !q->dev || !q->dev->hk_ready || !pCmdLists || Count == 0)
      return;

   struct aurora_d3d12_device *dev = q->dev;
   VkCommandBufferSubmitInfo cbs[64];
   bool submitted_any = false;
   VkResult vr = VK_SUCCESS;

   AcquireSRWLockExclusive(&dev->queue_lock);

   UINT idx = 0;
   while (idx < Count) {
      UINT n = 0;
      while (idx < Count && n < 64) {
         struct aurora_d3d12_cmdlist *cmd =
            (struct aurora_d3d12_cmdlist *)pCmdLists[idx++].pDrvPrivate;
         if (cmd && cmd->vk_cmd && cmd->has_commands) {
            memset(&cbs[n], 0, sizeof(cbs[n]));
            cbs[n].sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
            cbs[n].commandBuffer = cmd->vk_cmd;
            n++;
         }
      }
      if (n == 0)
         continue;
      VkSubmitInfo2 si = {
         .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
         .commandBufferInfoCount = n,
         .pCommandBufferInfos = cbs,
      };
      vr = dev->vkt->QueueSubmit2(dev->vk_queue, 1, &si, VK_NULL_HANDLE);
      if (vr != VK_SUCCESS) {
         aurora_d3d12_log("ExecuteCommandLists QueueSubmit2 failed vr=%d count=%u",
                          (int)vr, n);
         break;
      }
      submitted_any = true;
   }
   if (!submitted_any) {
      ReleaseSRWLockExclusive(&dev->queue_lock);
      return;
   }
   if (vr == VK_SUCCESS) {
      struct hk_device *hk_dev = hk_device_from_handle(dev->vk_device);
      struct hk_queue *hk_q = container_of(vk_queue_from_handle(dev->vk_queue),
                                           struct hk_queue, vk);
      agx_d3dkmt_flush_queue(&hk_dev->dev, hk_q->drm.id);

      /* Order D3D12Core's queue WDDM context (which handles Signal/Wait &
       * Present) strictly after Honeykrisp's GPU submission! */
      agx_kmt_handle hk_sync = 0;
      uint64_t hk_fence_val = 0;
      bool synced_gpu = false;
      if (dev->hk_using_rt_bridge && q->has_wddm_ctx && q->wddm_ctx_handle &&
          dev->kt_callbacks.pfnWaitForSynchronizationObjectFromGpuCb &&
          agx_d3dkmt_queue_last_fence(&hk_dev->dev, hk_q->drm.id,
                                      &hk_sync, &hk_fence_val) &&
          hk_sync != 0) {
         D3DKMT_HANDLE sync_arr[1] = { hk_sync };
         UINT64 val_arr[1] = { hk_fence_val };
         D3DDDICB_WAITFORSYNCHRONIZATIONOBJECTFROMGPU w;
         memset(&w, 0, sizeof(w));
         w.hContext = q->wddm_ctx_handle;
         w.ObjectCount = 1;
         w.ObjectHandleArray = sync_arr;
         w.MonitoredFenceValueArray = val_arr;
         HRESULT hr = dev->kt_callbacks.pfnWaitForSynchronizationObjectFromGpuCb(
            dev->rt_device.handle, &w);
         if (SUCCEEDED(hr))
            synced_gpu = true;
         else
            aurora_d3d12_log("WaitForSyncFromGpu bridge failed hr=0x%08x; falling back to QueueWaitIdle",
                             (unsigned)hr);
      }
      if (!synced_gpu) {
         /* Guaranteed completion ordering even if standalone or bridge wait failed */
         dev->vkt->QueueWaitIdle(dev->vk_queue);
      }
   }

   ReleaseSRWLockExclusive(&dev->queue_lock);
}

static VOID APIENTRY
aurora_d3d12_UpdateTileMappings(
   D3D12DDI_HCOMMANDQUEUE hQ, D3D12DDI_HRESOURCE hRes, UINT NumRegions,
   const D3D12DDI_TILED_RESOURCE_COORDINATE *pCoords,
   const D3D12DDI_TILE_REGION_SIZE *pSizes, D3D12DDI_HHEAP hHeap,
   UINT NumRanges, const D3D12DDI_TILE_RANGE_FLAGS *pFlags,
   const UINT *pHeapOffs, const UINT *pCounts,
   D3D12DDI_TILE_MAPPING_FLAGS Flags)
{
   (void)hQ; (void)hRes; (void)NumRegions; (void)pCoords; (void)pSizes;
   (void)hHeap; (void)NumRanges; (void)pFlags; (void)pHeapOffs; (void)pCounts;
   (void)Flags;
}

static VOID APIENTRY
aurora_d3d12_CopyTileMappings(
   D3D12DDI_HCOMMANDQUEUE hQ, D3D12DDI_HRESOURCE hDst,
   const D3D12DDI_TILED_RESOURCE_COORDINATE *pDstC, D3D12DDI_HRESOURCE hSrc,
   const D3D12DDI_TILED_RESOURCE_COORDINATE *pSrcC,
   const D3D12DDI_TILE_REGION_SIZE *pSize, D3D12DDI_TILE_MAPPING_FLAGS Flags)
{
   (void)hQ; (void)hDst; (void)pDstC; (void)hSrc; (void)pSrcC;
   (void)pSize; (void)Flags;
}

static void APIENTRY
aurora_d3d12_SignalFence(D3D12DDI_HCOMMANDQUEUE hQ,
                         D3D12DDIARG_FENCE_OPERATION *pOp)
{
   (void)hQ;
   if (pOp)
      pOp->PhysicalAdapterMask = 1;
}

static void APIENTRY
aurora_d3d12_WaitForFence(D3D12DDI_HCOMMANDQUEUE hQ,
                          D3D12DDIARG_FENCE_OPERATION *pOp)
{
   (void)hQ;
   if (pOp)
      pOp->PhysicalAdapterMask = 1;
}

/* =========================================================================
 * Fences, Query Heaps, Command Signatures, Misc Device Callbacks
 * ========================================================================= */
static SIZE_T APIENTRY
aurora_d3d12_CalcPrivateFenceSize(D3D12DDI_HDEVICE hDevice,
                                  CONST D3D12DDIARG_CREATE_FENCE *pArgs)
{
   (void)hDevice; (void)pArgs;
   return sizeof(struct aurora_d3d12_fence);
}

static HRESULT APIENTRY
aurora_d3d12_CreateFence(D3D12DDI_HDEVICE hDevice, D3D12DDI_HFENCE hFence,
                         CONST D3D12DDIARG_CREATE_FENCE *pArgs)
{
   struct aurora_d3d12_fence *f =
      (struct aurora_d3d12_fence *)hFence.pDrvPrivate;
   if (!f) return E_INVALIDARG;
   memset(f, 0, sizeof(*f));
   f->dev = (struct aurora_d3d12_device *)hDevice.pDrvPrivate;
   if (pArgs && pArgs->FenceCount > 0 && pArgs->Fences)
      f->desc = pArgs->Fences[0];
   return S_OK;
}

static VOID APIENTRY
aurora_d3d12_DestroyFence(D3D12DDI_HDEVICE hDevice, D3D12DDI_HFENCE hFence)
{
   (void)hDevice; (void)hFence;
}

static SIZE_T APIENTRY
aurora_d3d12_CalcPrivateQueryHeapSize(
   D3D12DDI_HDEVICE hDevice, CONST D3D12DDIARG_CREATE_QUERY_HEAP_0001 *pArgs)
{
   (void)hDevice; (void)pArgs;
   return sizeof(struct aurora_d3d12_query_heap);
}

static HRESULT APIENTRY
aurora_d3d12_CreateQueryHeap(D3D12DDI_HDEVICE hDevice,
                             CONST D3D12DDIARG_CREATE_QUERY_HEAP_0001 *pArgs,
                             D3D12DDI_HQUERYHEAP hQH)
{
   struct aurora_d3d12_query_heap *qh =
      (struct aurora_d3d12_query_heap *)hQH.pDrvPrivate;
   if (!qh || !pArgs) return E_INVALIDARG;
   memset(qh, 0, sizeof(*qh));
   qh->dev = (struct aurora_d3d12_device *)hDevice.pDrvPrivate;
   qh->type = pArgs->Type;
   qh->count = pArgs->Count;
   return S_OK;
}

static VOID APIENTRY
aurora_d3d12_DestroyQueryHeap(D3D12DDI_HDEVICE hDevice, D3D12DDI_HQUERYHEAP hQH)
{
   (void)hDevice; (void)hQH;
}

static SIZE_T APIENTRY
aurora_d3d12_CalcPrivateCommandSignatureSize(
   D3D12DDI_HDEVICE hDevice,
   CONST D3D12DDIARG_CREATE_COMMAND_SIGNATURE_0001 *pArgs)
{
   (void)hDevice; (void)pArgs;
   return sizeof(struct aurora_d3d12_cmd_sig);
}

static HRESULT APIENTRY
aurora_d3d12_CreateCommandSignature(
   D3D12DDI_HDEVICE hDevice,
   CONST D3D12DDIARG_CREATE_COMMAND_SIGNATURE_0001 *pArgs,
   D3D12DDI_HCOMMANDSIGNATURE hSig)
{
   struct aurora_d3d12_cmd_sig *sig =
      (struct aurora_d3d12_cmd_sig *)hSig.pDrvPrivate;
   if (!sig || !pArgs) return E_INVALIDARG;
   memset(sig, 0, sizeof(*sig));
   sig->dev = (struct aurora_d3d12_device *)hDevice.pDrvPrivate;
   sig->byte_stride = pArgs->ByteStride;
   sig->num_args = pArgs->NumArgumentDescs;
   if (sig->num_args > 0 && pArgs->pArgumentDescs) {
      sig->args = (D3D12DDI_INDIRECT_ARGUMENT_DESC *)malloc(
         sig->num_args * sizeof(*sig->args));
      if (sig->args)
         memcpy(sig->args, pArgs->pArgumentDescs,
                sig->num_args * sizeof(*sig->args));
   }
   return S_OK;
}

static VOID APIENTRY
aurora_d3d12_DestroyCommandSignature(D3D12DDI_HDEVICE hDevice,
                                     D3D12DDI_HCOMMANDSIGNATURE hSig)
{
   (void)hDevice;
   struct aurora_d3d12_cmd_sig *sig =
      (struct aurora_d3d12_cmd_sig *)hSig.pDrvPrivate;
   if (sig) { free(sig->args); sig->args = NULL; }
}

static UINT APIENTRY
aurora_d3d12_GetImplicitPhysicalAdapterMask(D3D12DDI_HDEVICE hDevice)
{
   (void)hDevice;
   aurora_d3d12_log("GetImplicitPhysicalAdapterMask -> 1");
   return 1u;
}

static UINT APIENTRY
aurora_d3d12_GetPresentPrivateDriverDataSize(
   D3D12DDI_HDEVICE hDevice, CONST D3D12DDIARG_PRESENT_0001 *pArgs)
{
   (void)hDevice; (void)pArgs;
   aurora_d3d12_log("GetPresentPrivateDriverDataSize -> 0");
   return 0u;
}

static VOID APIENTRY
aurora_d3d12_QueryNodeMap(D3D12DDI_HDEVICE hDevice, UINT NumPhysicalAdapters,
                          UINT *pMap)
{
   (void)hDevice;
   aurora_d3d12_log("QueryNodeMap num=%u pMap=%p", NumPhysicalAdapters, pMap);
   if (pMap) {
      for (UINT i = 0; i < NumPhysicalAdapters; i++)
         pMap[i] = i;
   }
}

static HRESULT APIENTRY
aurora_d3d12_RetrieveShaderComment(D3D12DDI_HDEVICE hDevice,
                                   D3D12DDI_HPIPELINESTATE hPSO,
                                   WCHAR *pBuffer,
                                   SIZE_T *pCharCount)
{
   (void)hDevice; (void)hPSO;
   if (pCharCount) {
      if (pBuffer && *pCharCount > 0)
         pBuffer[0] = L'\0';
      *pCharCount = 1;
   }
   return S_OK;
}

void
aurora_d3d12_fill_queue_device_funcs(D3D12DDI_DEVICE_FUNCS_CORE_0025 *f)
{
   f->pfnCalcPrivateCommandQueueSize = aurora_d3d12_CalcPrivateCommandQueueSize;
   f->pfnCreateCommandQueue = aurora_d3d12_CreateCommandQueue;
   f->pfnDestroyCommandQueue = aurora_d3d12_DestroyCommandQueue;

   f->pfnCalcPrivateFenceSize = aurora_d3d12_CalcPrivateFenceSize;
   f->pfnCreateFence = aurora_d3d12_CreateFence;
   f->pfnDestroyFence = aurora_d3d12_DestroyFence;

   f->pfnCalcPrivateQueryHeapSize = aurora_d3d12_CalcPrivateQueryHeapSize;
   f->pfnCreateQueryHeap = aurora_d3d12_CreateQueryHeap;
   f->pfnDestroyQueryHeap = aurora_d3d12_DestroyQueryHeap;

   f->pfnCalcPrivateCommandSignatureSize =
      aurora_d3d12_CalcPrivateCommandSignatureSize;
   f->pfnCreateCommandSignature = aurora_d3d12_CreateCommandSignature;
   f->pfnDestroyCommandSignature = aurora_d3d12_DestroyCommandSignature;

   f->pfnGetImplicitPhysicalAdapterMask =
      aurora_d3d12_GetImplicitPhysicalAdapterMask;
   f->pfnGetPresentPrivateDriverDataSize =
      aurora_d3d12_GetPresentPrivateDriverDataSize;
   f->pfnQueryNodeMap = aurora_d3d12_QueryNodeMap;
   f->pfnRetrieveShaderComment = aurora_d3d12_RetrieveShaderComment;
}

void
aurora_d3d12_fill_queue_table(D3D12DDI_COMMAND_QUEUE_FUNCS_CORE_0001 *f)
{
   f->pfnExecuteCommandLists = aurora_d3d12_ExecuteCommandLists;
   f->pfnUpdateTileMappings = aurora_d3d12_UpdateTileMappings;
   f->pfnCopyTileMappings = aurora_d3d12_CopyTileMappings;
   f->pfnSignalFence = aurora_d3d12_SignalFence;
   f->pfnWaitForFence = aurora_d3d12_WaitForFence;
}

/* =========================================================================
 * DXGI DDI Base Table (used by dxgi.dll for D3D12 swapchains & color spaces)
 * ========================================================================= */
static HRESULT __stdcall dxgi_Present(DXGI_DDI_ARG_PRESENT *p)
{ (void)p; return S_OK; }
static HRESULT __stdcall dxgi_GetGammaCaps(DXGI_DDI_ARG_GET_GAMMA_CONTROL_CAPS *p)
{
   if (p && p->pGammaCapabilities) {
      memset(p->pGammaCapabilities, 0, sizeof(*p->pGammaCapabilities));
      p->pGammaCapabilities->ScaleAndOffsetSupported = FALSE;
      p->pGammaCapabilities->MaxConvertedValue = 1.0f;
      p->pGammaCapabilities->MinConvertedValue = 0.0f;
      p->pGammaCapabilities->NumGammaControlPoints = 0;
   }
   return S_OK;
}
static HRESULT __stdcall dxgi_SetDisplayMode(DXGI_DDI_ARG_SETDISPLAYMODE *p)
{ (void)p; return S_OK; }
static HRESULT __stdcall dxgi_SetResourcePriority(DXGI_DDI_ARG_SETRESOURCEPRIORITY *p)
{ (void)p; return S_OK; }
static HRESULT __stdcall dxgi_QueryResourceResidency(DXGI_DDI_ARG_QUERYRESOURCERESIDENCY *p)
{
   if (p && p->pStatus) {
      for (UINT i = 0; i < p->Resources; i++)
         p->pStatus[i] = DXGI_DDI_RESIDENCY_FULLY_RESIDENT;
   }
   return S_OK;
}
static HRESULT __stdcall dxgi_RotateResourceIdentities(DXGI_DDI_ARG_ROTATE_RESOURCE_IDENTITIES *p)
{ (void)p; return S_OK; }
static HRESULT __stdcall dxgi_Blt(DXGI_DDI_ARG_BLT *p)
{ (void)p; return S_OK; }
static HRESULT __stdcall dxgi_ResolveSharedResource(DXGI_DDI_ARG_RESOLVESHAREDRESOURCE *p)
{ (void)p; return S_OK; }
static HRESULT __stdcall dxgi_Blt1(DXGI_DDI_ARG_BLT1 *p)
{ (void)p; return S_OK; }
static HRESULT __stdcall dxgi_OfferResources(DXGI_DDI_ARG_OFFERRESOURCES *p)
{ (void)p; return S_OK; }
static HRESULT __stdcall dxgi_OfferResources1(DXGI_DDI_ARG_OFFERRESOURCES1 *p)
{ (void)p; return S_OK; }
static HRESULT __stdcall dxgi_ReclaimResources(DXGI_DDI_ARG_RECLAIMRESOURCES *p)
{
   if (p && p->pDiscarded) {
      for (UINT i = 0; i < p->Resources; i++)
         p->pDiscarded[i] = FALSE;
   }
   return S_OK;
}
static HRESULT __stdcall dxgi_ReclaimResources1(DXGI_DDI_ARG_RECLAIMRESOURCES1 *p)
{
   if (p && p->pResults) {
      for (UINT i = 0; i < p->Resources; i++)
         p->pResults[i] = D3DDDI_RECLAIM_RESULT_OK;
   }
   return S_OK;
}
static HRESULT __stdcall dxgi_GetMPOCaps(DXGI_DDI_ARG_GETMULTIPLANEOVERLAYCAPS *p)
{
   if (p) memset(&p->MultiplaneOverlayCaps, 0, sizeof(p->MultiplaneOverlayCaps));
   return S_OK;
}
static HRESULT __stdcall dxgi_GetMPOGroupCaps(DXGI_DDI_ARG_GETMULTIPLANEOVERLAYGROUPCAPS *p)
{ (void)p; return E_NOTIMPL; }
static HRESULT __stdcall dxgi_PresentMPO(DXGI_DDI_ARG_PRESENTMULTIPLANEOVERLAY *p)
{ (void)p; return E_NOTIMPL; }
static HRESULT __stdcall dxgi_Present1(DXGI_DDI_ARG_PRESENT1 *p)
{ (void)p; return S_OK; }
static HRESULT __stdcall dxgi_CheckPresentDurationSupport(DXGI_DDI_ARG_CHECKPRESENTDURATIONSUPPORT *p)
{
   if (p) { p->ClosestSmallerDuration = 0; p->ClosestLargerDuration = 0; }
   return S_OK;
}
static HRESULT __stdcall dxgi_TrimResidencySet(DXGI_DDI_ARG_TRIMRESIDENCYSET *p)
{ (void)p; return S_OK; }
static HRESULT __stdcall dxgi_CheckMPOColorSpaceSupport(DXGI_DDI_ARG_CHECKMULTIPLANEOVERLAYCOLORSPACESUPPORT *p)
{
   if (p) p->Supported = FALSE;
   return S_OK;
}
static HRESULT __stdcall dxgi_PresentMPO1(DXGI_DDI_ARG_PRESENTMULTIPLANEOVERLAY1 *p)
{ (void)p; return E_NOTIMPL; }

HRESULT
aurora_d3d12_fill_dxgi_table(void *pTable, SIZE_T tableSize)
{
   if (!pTable || tableSize < sizeof(DXGI_DDI_BASE_FUNCTIONS))
      return E_INVALIDARG;

   memset(pTable, 0, tableSize);

   if (tableSize >= sizeof(DXGI1_5_DDI_BASE_FUNCTIONS)) {
      DXGI1_5_DDI_BASE_FUNCTIONS *f = (DXGI1_5_DDI_BASE_FUNCTIONS *)pTable;
      f->pfnPresent = dxgi_Present;
      f->pfnGetGammaCaps = dxgi_GetGammaCaps;
      f->pfnSetDisplayMode = dxgi_SetDisplayMode;
      f->pfnSetResourcePriority = dxgi_SetResourcePriority;
      f->pfnQueryResourceResidency = dxgi_QueryResourceResidency;
      f->pfnRotateResourceIdentities = dxgi_RotateResourceIdentities;
      f->pfnBlt = dxgi_Blt;
      f->pfnResolveSharedResource = dxgi_ResolveSharedResource;
      f->pfnBlt1 = dxgi_Blt1;
      f->pfnOfferResources1 = dxgi_OfferResources1;
      f->pfnReclaimResources = dxgi_ReclaimResources;
      f->pfnGetMultiplaneOverlayCaps = dxgi_GetMPOCaps;
      f->pfnGetMultiplaneOverlayGroupCaps = dxgi_GetMPOGroupCaps;
      f->pfnPresentMultiplaneOverlay = dxgi_PresentMPO;
      f->pfnPresent1 = dxgi_Present1;
      f->pfnCheckPresentDurationSupport = dxgi_CheckPresentDurationSupport;
      f->pfnTrimResidencySet = dxgi_TrimResidencySet;
      f->pfnCheckMultiplaneOverlayColorSpaceSupport =
         dxgi_CheckMPOColorSpaceSupport;
      f->pfnPresentMultiplaneOverlay1 = dxgi_PresentMPO1;
      f->pfnReclaimResources1 = dxgi_ReclaimResources1;
      return S_OK;
   }

   if (tableSize >= sizeof(DXGI1_4_DDI_BASE_FUNCTIONS)) {
      DXGI1_4_DDI_BASE_FUNCTIONS *f = (DXGI1_4_DDI_BASE_FUNCTIONS *)pTable;
      f->pfnPresent = dxgi_Present;
      f->pfnGetGammaCaps = dxgi_GetGammaCaps;
      f->pfnSetDisplayMode = dxgi_SetDisplayMode;
      f->pfnSetResourcePriority = dxgi_SetResourcePriority;
      f->pfnQueryResourceResidency = dxgi_QueryResourceResidency;
      f->pfnRotateResourceIdentities = dxgi_RotateResourceIdentities;
      f->pfnBlt = dxgi_Blt;
      f->pfnResolveSharedResource = dxgi_ResolveSharedResource;
      f->pfnBlt1 = dxgi_Blt1;
      f->pfnOfferResources = dxgi_OfferResources;
      f->pfnReclaimResources = dxgi_ReclaimResources;
      f->pfnGetMultiplaneOverlayCaps = dxgi_GetMPOCaps;
      f->pfnGetMultiplaneOverlayGroupCaps = dxgi_GetMPOGroupCaps;
      f->pfnPresentMultiplaneOverlay = dxgi_PresentMPO;
      f->pfnPresent1 = dxgi_Present1;
      f->pfnCheckPresentDurationSupport = dxgi_CheckPresentDurationSupport;
      f->pfnTrimResidencySet = dxgi_TrimResidencySet;
      f->pfnCheckMultiplaneOverlayColorSpaceSupport =
         dxgi_CheckMPOColorSpaceSupport;
      f->pfnPresentMultiplaneOverlay1 = dxgi_PresentMPO1;
      return S_OK;
   }

   DXGI_DDI_BASE_FUNCTIONS *f = (DXGI_DDI_BASE_FUNCTIONS *)pTable;
   f->pfnPresent = dxgi_Present;
   f->pfnGetGammaCaps = dxgi_GetGammaCaps;
   f->pfnSetDisplayMode = dxgi_SetDisplayMode;
   f->pfnSetResourcePriority = dxgi_SetResourcePriority;
   f->pfnQueryResourceResidency = dxgi_QueryResourceResidency;
   f->pfnRotateResourceIdentities = dxgi_RotateResourceIdentities;
   f->pfnBlt = dxgi_Blt;
   return S_OK;
}
