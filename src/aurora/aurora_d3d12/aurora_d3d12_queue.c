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
 * Scheduling Groups (DDI 0050+) & Multi-Queue Command Queue Lifecycle
 * ========================================================================= */
static SIZE_T APIENTRY
aurora_d3d12_CalcPrivateSchedulingGroupSize_0050(
   D3D12DDI_HDEVICE hDevice,
   CONST D3D12DDIARG_CREATESCHEDULINGGROUP_0050 *pArgs)
{
   (void)hDevice; (void)pArgs;
   return sizeof(struct aurora_d3d12_sched_group);
}

static HRESULT APIENTRY
aurora_d3d12_CreateSchedulingGroup_0050(
   D3D12DDI_HDEVICE hDevice,
   CONST D3D12DDIARG_CREATESCHEDULINGGROUP_0050 *pArgs,
   D3D12DDI_HSCHEDULINGGROUP_0050 hGroup,
   D3D12DDI_HRTSCHEDULINGGROUP_0050 hRTGroup)
{
   (void)pArgs;
   struct aurora_d3d12_sched_group *sg =
      (struct aurora_d3d12_sched_group *)hGroup.pDrvPrivate;
   if (!sg)
      return E_INVALIDARG;
   sg->dev = (struct aurora_d3d12_device *)hDevice.pDrvPrivate;
   sg->rt_group = hRTGroup;
   return S_OK;
}

static VOID APIENTRY
aurora_d3d12_DestroySchedulingGroup_0050(
   D3D12DDI_HDEVICE hDevice,
   D3D12DDI_HSCHEDULINGGROUP_0050 hGroup)
{
   (void)hDevice;
   struct aurora_d3d12_sched_group *sg =
      (struct aurora_d3d12_sched_group *)hGroup.pDrvPrivate;
   if (sg)
      memset(sg, 0, sizeof(*sg));
}

static HRESULT
create_command_queue_common(struct aurora_d3d12_device *dev,
                            struct aurora_d3d12_queue *q,
                            D3D12DDI_HRTCOMMANDQUEUE hRTQueue,
                            D3D12DDI_COMMAND_QUEUE_FLAGS queue_flags,
                            struct aurora_d3d12_sched_group *sched_group)
{
   memset(q, 0, sizeof(*q));
   InitializeSRWLock(&q->exec_lock);
   InitializeSRWLock(&q->async_lock);
   InitializeConditionVariable(&q->async_cv);
   q->dev = dev;
   q->rt_queue = hRTQueue;
   q->flags = queue_flags;
   q->qclass = aurora_d3d12_queue_flags_to_qclass(queue_flags);
   q->has_pending_wddm_wait = 1;

   if (dev->hk_ready) {
      uint32_t cnt = dev->qcount[q->qclass];
      if (cnt == 0)
         cnt = 1u;
      uint32_t slot = ((uint32_t)InterlockedIncrement(
         (volatile LONG *)&dev->qnext[q->qclass]) - 1u) % cnt;
      q->vk_queue_family = dev->qfam[q->qclass];
      q->vk_queue_slot = slot;
      q->retire_idx = dev->vk_queue_retire_idx[q->qclass][slot];
      q->vk_queue = dev->vk_queues[q->qclass][slot];
      q->vk_queue_lock = dev->vk_queue_lock_ptrs[q->qclass][slot]
                            ? dev->vk_queue_lock_ptrs[q->qclass][slot]
                            : &dev->vk_queue_locks[q->qclass][slot];
   }

   /* Bind a WDDM 2.x virtual context to hRTQueue:
    *   - Direct/Compute/Copy -> AGXW Node 0 (3D/Compute)
    *   - Video Decode        -> AGXW Node 1 (AGXW_NODE_VIDEO_DECODE), graceful fallback to Node 0
    *   - Video Encode        -> AGXW Node 2 (AGXW_NODE_VIDEO_ENCODE), graceful fallback to Node 0 */
   UINT target_node = AGXW_NODE_3D;
   if (q->qclass == AURORA_QCLASS_VIDEO_DECODE)
      target_node = AGXW_NODE_VIDEO_DECODE;
   else if (q->qclass == AURORA_QCLASS_VIDEO_ENCODE)
      target_node = AGXW_NODE_VIDEO_ENCODE;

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
   UINT actual_node = target_node;
   HRESULT hr = E_FAIL;

   for (int attempt = 0; attempt < 2; attempt++) {
      UINT try_node = (attempt == 0) ? target_node : AGXW_NODE_3D;
      if (attempt == 1 && target_node == AGXW_NODE_3D)
         break;
      memset(&ccv, 0, sizeof(ccv));
      ccv.NodeOrdinal = try_node;
      ccv.EngineAffinity = 1;
      ccv.pPrivateDriverData = &priv;
      ccv.PrivateDriverDataSize = sizeof(priv);
      hr = E_FAIL;
      if (dev->rt_callbacks.pfnCreateContextVirtualCb)
         hr = dev->rt_callbacks.pfnCreateContextVirtualCb(hRTQueue, &ccv);
      if ((FAILED(hr) || !ccv.hContext) &&
          sched_group && sched_group->rt_group.handle &&
          dev->rt_callbacks.pfnCreateSchedulingGroupContextVirtualCb) {
         memset(&ccv, 0, sizeof(ccv));
         ccv.NodeOrdinal = try_node;
         ccv.EngineAffinity = 1;
         ccv.pPrivateDriverData = &priv;
         ccv.PrivateDriverDataSize = sizeof(priv);
         hr = dev->rt_callbacks.pfnCreateSchedulingGroupContextVirtualCb(
            sched_group->rt_group, &ccv);
      }
      if (SUCCEEDED(hr) && ccv.hContext) {
         actual_node = try_node;
         break;
      }
      if (attempt == 0 && target_node != AGXW_NODE_3D) {
         aurora_d3d12_log("CreateCommandQueue node=%u failed hr=0x%08x; falling back to node 0",
                          (unsigned)target_node, (unsigned)hr);
      }
   }

   if (SUCCEEDED(hr) && ccv.hContext) {
      q->wddm_ctx_handle = ccv.hContext;
      q->wddm_node_ordinal = actual_node;
      q->has_wddm_ctx = true;
      if (dev->hk_using_rt_bridge &&
          dev->kt_callbacks.pfnCreateSynchronizationObject2Cb) {
         D3DDDICB_CREATESYNCHRONIZATIONOBJECT2 cso;
         memset(&cso, 0, sizeof(cso));
         cso.Info.Type = D3DDDI_MONITORED_FENCE;
         cso.Info.MonitoredFence.InitialFenceValue = 0;
         HRESULT shr = dev->kt_callbacks.pfnCreateSynchronizationObject2Cb(
            dev->rt_device.handle, &cso);
         if (SUCCEEDED(shr) && cso.hSyncObject) {
            q->inbound_sync = cso.hSyncObject;
            q->inbound_cpu_va =
               (const volatile uint64_t *)cso.Info.MonitoredFence.FenceValueCPUVirtualAddress;
         } else {
            aurora_d3d12_log("CreateCommandQueue inbound_sync failed hr=0x%08x",
                             (unsigned)shr);
         }

         memset(&cso, 0, sizeof(cso));
         cso.Info.Type = D3DDDI_MONITORED_FENCE;
         cso.Info.MonitoredFence.InitialFenceValue = 0;
         shr = dev->kt_callbacks.pfnCreateSynchronizationObject2Cb(
            dev->rt_device.handle, &cso);
         if (SUCCEEDED(shr) && cso.hSyncObject) {
            q->outbound_sync = cso.hSyncObject;
         } else {
            aurora_d3d12_log("CreateCommandQueue outbound_sync failed hr=0x%08x",
                             (unsigned)shr);
         }
      }
      aurora_d3d12_log("CreateCommandQueue flags=0x%x qclass=%u fam=%u slot=%u hCtx=%p inSync=0x%x",
                       (unsigned)q->flags, (unsigned)q->qclass,
                       q->vk_queue_family, q->vk_queue_slot, q->wddm_ctx_handle,
                       (unsigned)q->inbound_sync);
   } else {
      aurora_d3d12_log("CreateCommandQueue CreateContextVirtual failed hr=0x%08x flags=0x%x",
                       (unsigned)hr, (unsigned)q->flags);
   }
   return S_OK;
}

static SIZE_T APIENTRY
aurora_d3d12_CalcPrivateCommandQueueSize_0023(
   D3D12DDI_HDEVICE hDevice, CONST D3D12DDIARG_CREATECOMMANDQUEUE_0023 *pArgs)
{
   (void)hDevice; (void)pArgs;
   return sizeof(struct aurora_d3d12_queue);
}

static HRESULT APIENTRY
aurora_d3d12_CreateCommandQueue_0023(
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
   return create_command_queue_common(dev, q, hRTQueue, pArgs->QueueFlags, NULL);
}

static SIZE_T APIENTRY
aurora_d3d12_CalcPrivateCommandQueueSize_0050(
   D3D12DDI_HDEVICE hDevice, CONST D3D12DDIARG_CREATECOMMANDQUEUE_0050 *pArgs)
{
   (void)hDevice; (void)pArgs;
   return sizeof(struct aurora_d3d12_queue);
}

static HRESULT APIENTRY
aurora_d3d12_CreateCommandQueue_0050(
   D3D12DDI_HDEVICE hDevice,
   CONST D3D12DDIARG_CREATECOMMANDQUEUE_0050 *pArgs,
   D3D12DDI_HCOMMANDQUEUE hQueue,
   D3D12DDI_HRTCOMMANDQUEUE hRTQueue)
{
   struct aurora_d3d12_device *dev =
      (struct aurora_d3d12_device *)hDevice.pDrvPrivate;
   struct aurora_d3d12_queue *q =
      (struct aurora_d3d12_queue *)hQueue.pDrvPrivate;
   if (!dev || !q || !pArgs)
      return E_INVALIDARG;
   struct aurora_d3d12_sched_group *sg =
      (struct aurora_d3d12_sched_group *)pArgs->SchedulingGroup.pDrvPrivate;
   return create_command_queue_common(dev, q, hRTQueue, pArgs->QueueFlags, sg);
}

static void retire_prep_end(struct aurora_d3d12_device *dev, uint32_t tidx,
                            uint64_t prep_id, uint64_t submitted_new_seq);
static void signal_outbound_from_cpu(struct aurora_d3d12_device *dev,
                                     struct aurora_d3d12_queue *q,
                                     uint64_t out_val);

static void
async_submit_free(struct aurora_d3d12_async_submit *item)
{
   if (!item)
      return;
   if (item->kind == AURORA_ASYNC_SPARSE_BIND) {
      for (uint32_t i = 0; i < item->sparse.buf_info_count; i++)
         free(item->sparse.buf_bind_arrays ? item->sparse.buf_bind_arrays[i] : NULL);
      free(item->sparse.buf_bind_arrays);
      free(item->sparse.buf_infos);
      for (uint32_t i = 0; i < item->sparse.opaque_info_count; i++)
         free(item->sparse.opaque_bind_arrays ? item->sparse.opaque_bind_arrays[i] : NULL);
      free(item->sparse.opaque_bind_arrays);
      free(item->sparse.opaque_infos);
      for (uint32_t i = 0; i < item->sparse.img_info_count; i++)
         free(item->sparse.img_bind_arrays ? item->sparse.img_bind_arrays[i] : NULL);
      free(item->sparse.img_bind_arrays);
      free(item->sparse.img_infos);
      aurora_d3d12_res_ref_release(item->sparse.res_ref);
   }
   free(item);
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
   if (q->async_thread) {
      AcquireSRWLockExclusive(&q->async_lock);
      InterlockedExchange(&q->async_shutdown, 1);
      if (q->async_shutdown_event)
         SetEvent(q->async_shutdown_event);
      WakeAllConditionVariable(&q->async_cv);
      ReleaseSRWLockExclusive(&q->async_lock);
      WaitForSingleObject(q->async_thread, 5000);
      CloseHandle(q->async_thread);
      q->async_thread = NULL;
   }
   while (q->async_head) {
      struct aurora_d3d12_async_submit *item = q->async_head;
      q->async_head = item->next;
      if (item->out_val != 0u)
         signal_outbound_from_cpu(dev, q, item->out_val);
      if (item->retire_prep_id != 0u) {
         retire_prep_end(dev, item->retire_idx, item->retire_prep_id, 0u);
         item->retire_prep_id = 0u;
      }
      async_submit_free(item);
   }
   q->async_tail = NULL;
   if (q->async_fence_event) {
      CloseHandle(q->async_fence_event);
      q->async_fence_event = NULL;
   }
   if (q->async_shutdown_event) {
      CloseHandle(q->async_shutdown_event);
      q->async_shutdown_event = NULL;
   }
   aurora_d3d12_queue_sync_pending(q);
   if (q->outbound_sync && dev->kt_callbacks.pfnDestroySynchronizationObjectCb) {
      D3DDDICB_DESTROYSYNCHRONIZATIONOBJECT dso;
      memset(&dso, 0, sizeof(dso));
      dso.hSyncObject = q->outbound_sync;
      dev->kt_callbacks.pfnDestroySynchronizationObjectCb(
         dev->rt_device.handle, &dso);
      q->outbound_sync = 0;
   }
   if (q->inbound_sync && dev->kt_callbacks.pfnDestroySynchronizationObjectCb) {
      D3DDDICB_DESTROYSYNCHRONIZATIONOBJECT dso;
      memset(&dso, 0, sizeof(dso));
      dso.hSyncObject = q->inbound_sync;
      dev->kt_callbacks.pfnDestroySynchronizationObjectCb(
         dev->rt_device.handle, &dso);
      q->inbound_sync = 0;
      q->inbound_cpu_va = NULL;
   }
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

static void
flush_vkq_d3dkmt_locked(struct aurora_d3d12_device *dev, VkQueue vkq)
{
   struct hk_device *hk_dev = hk_device_from_handle(dev->vk_device);
   struct vk_queue *vk_q = vk_queue_from_handle(vkq);
   if (vk_q && vk_q->real_queue)
      vk_q = vk_q->real_queue;
   if (!hk_dev || !vk_q)
      return;
   struct hk_queue *hk_q = container_of(vk_q, struct hk_queue, vk);

   uint32_t primary_id = p_atomic_read(&hk_q->drm.id);
   if (primary_id != UINT32_MAX)
      agx_d3dkmt_flush_queue(&hk_dev->dev, primary_id);
   uint32_t sib_cnt = hk_q->sib.count;
   if (sib_cnt > HK_QUEUE_SIBLINGS_MAX)
      sib_cnt = HK_QUEUE_SIBLINGS_MAX;
   for (uint32_t s = 1; s < sib_cnt; s++) {
      uint32_t sid = hk_q->sib.id[s];
      if (sid != UINT32_MAX)
         agx_d3dkmt_flush_queue(&hk_dev->dev, sid);
   }
}

static uint32_t
flush_and_collect_vkq_fences(struct aurora_d3d12_device *dev,
                             VkQueue vkq,
                             D3DKMT_HANDLE *out_syncs,
                             UINT64 *out_vals,
                             uint32_t max_fences)
{
   struct hk_device *hk_dev = hk_device_from_handle(dev->vk_device);
   struct vk_queue *vk_q = vk_queue_from_handle(vkq);
   if (vk_q && vk_q->real_queue)
      vk_q = vk_q->real_queue;
   struct hk_queue *hk_q = container_of(vk_q, struct hk_queue, vk);

   /* Flush AND collect fences from BOTH the primary kernel queue (drm.id) AND
    * all live G15+/G17P sibling compute queues (sib.id[1..count-1]). Pure-CDM
    * submits (copies, clears, compute dispatches) round-robin across sibling
    * contexts, so missing any sibling lets WDDM signal D3D12 fences early! */
   uint32_t qids[HK_QUEUE_SIBLINGS_MAX + 1];
   uint32_t n_qids = 0;
   uint32_t primary_id = p_atomic_read(&hk_q->drm.id);
   if (primary_id != UINT32_MAX)
      qids[n_qids++] = primary_id;
   uint32_t sib_cnt = hk_q->sib.count;
   if (sib_cnt > HK_QUEUE_SIBLINGS_MAX)
      sib_cnt = HK_QUEUE_SIBLINGS_MAX;
   for (uint32_t s = 1; s < sib_cnt; s++) {
      uint32_t sid = hk_q->sib.id[s];
      if (sid != UINT32_MAX && n_qids < ARRAY_SIZE(qids))
         qids[n_qids++] = sid;
   }

   for (uint32_t i = 0; i < n_qids; i++)
      agx_d3dkmt_flush_queue(&hk_dev->dev, qids[i]);

   uint32_t n_fences = 0;
   for (uint32_t i = 0; i < n_qids; i++) {
      agx_kmt_handle hk_sync = 0;
      uint64_t hk_fence_val = 0;
      if (!agx_d3dkmt_queue_last_fence(&hk_dev->dev, qids[i],
                                       &hk_sync, &hk_fence_val) ||
          hk_sync == 0)
         continue;
      bool merged = false;
      for (uint32_t j = 0; j < n_fences; j++) {
         if (out_syncs[j] == hk_sync) {
            if (hk_fence_val > out_vals[j])
               out_vals[j] = hk_fence_val;
            merged = true;
            break;
         }
      }
      if (!merged && n_fences < max_fences) {
         out_syncs[n_fences] = hk_sync;
         out_vals[n_fences] = hk_fence_val;
         n_fences++;
      }
   }
   return n_fences;
}

static void
sync_vkq_to_wddm_ctx(struct aurora_d3d12_device *dev,
                     struct aurora_d3d12_queue *q,
                     VkQueue vkq)
{
   D3DKMT_HANDLE sync_arr[HK_QUEUE_SIBLINGS_MAX + 1];
   UINT64 val_arr[HK_QUEUE_SIBLINGS_MAX + 1];
   uint32_t n_fences = flush_and_collect_vkq_fences(
      dev, vkq, sync_arr, val_arr, ARRAY_SIZE(sync_arr));

   /* Order D3D12Core's queue WDDM context (Signal/Wait/Present) strictly after
    * Honeykrisp's latest GPU submission(s) across primary + sibling queues. */
   if (dev->hk_using_rt_bridge && q->has_wddm_ctx && q->wddm_ctx_handle &&
       dev->kt_callbacks.pfnWaitForSynchronizationObjectFromGpuCb) {
      if (n_fences > 0) {
         D3DDDICB_WAITFORSYNCHRONIZATIONOBJECTFROMGPU w;
         memset(&w, 0, sizeof(w));
         w.hContext = q->wddm_ctx_handle;
         w.ObjectCount = n_fences;
         w.ObjectHandleArray = sync_arr;
         w.MonitoredFenceValueArray = val_arr;
         HRESULT hr = dev->kt_callbacks.pfnWaitForSynchronizationObjectFromGpuCb(
            dev->rt_device.handle, &w);
         if (FAILED(hr)) {
            aurora_d3d12_log("WaitForSyncFromGpu bridge failed hr=0x%08x (n=%u); fallback QueueWaitIdle",
                             (unsigned)hr, n_fences);
            dev->vkt->QueueWaitIdle(vkq);
         }
      }
      /* If n_fences == 0, all work on primary + sibling queues already retired. */
   } else {
      dev->vkt->QueueWaitIdle(vkq);
   }
}

/* Flush any deferred HK queue work onto q->wddm_ctx_handle before D3D12Core
 * submits a WDDM Fence Signal, Wait, Present, or destroys the queue. */
static void
sync_pending_vkq_exec_locked(struct aurora_d3d12_device *dev,
                             struct aurora_d3d12_queue *q)
{
   if (!q->pending_sync_vkq)
      return;
   VkQueue vkq = q->pending_sync_vkq;
   SRWLOCK *lock = q->pending_sync_lock;
   q->pending_sync_vkq = VK_NULL_HANDLE;
   q->pending_sync_lock = NULL;
   InterlockedExchange(&q->pending_sync_dirty, 0);
   if (lock)
      AcquireSRWLockExclusive(lock);
   sync_vkq_to_wddm_ctx(dev, q, vkq);
   if (lock)
      ReleaseSRWLockExclusive(lock);
}

void
aurora_d3d12_queue_sync_pending(struct aurora_d3d12_queue *q)
{
   if (!q || !q->dev || !q->dev->hk_ready)
      return;
   if (InterlockedCompareExchange(&q->pending_sync_dirty, 0, 0) == 0)
      return;
   AcquireSRWLockExclusive(&q->exec_lock);
   sync_pending_vkq_exec_locked(q->dev, q);
   ReleaseSRWLockExclusive(&q->exec_lock);
}

static uint64_t
retire_prep_begin(struct aurora_d3d12_device *dev, uint32_t tidx)
{
   if (!dev || tidx >= dev->retire_timeline_count)
      return 0u;
   struct aurora_d3d12_retire_timeline *tl = &dev->retire_timelines[tidx];
   AcquireSRWLockExclusive(&tl->prep_lock);
   uint64_t id = ++tl->next_prep_id;
   if (id == UINT64_MAX)
      id = ++tl->next_prep_id;
   if (id == 0u)
      id = ++tl->next_prep_id;
   if (tl->active_prep_count == tl->active_prep_cap) {
      uint32_t ncap = tl->active_prep_cap ? tl->active_prep_cap * 2u
                                          : AURORA_RETIRE_INLINE_PREPS * 2u;
      uint64_t *narr = NULL;
      if (tl->active_preps == tl->inline_preps) {
         narr = (uint64_t *)malloc(ncap * sizeof(*narr));
         if (narr)
            memcpy(narr, tl->inline_preps,
                   tl->active_prep_count * sizeof(*narr));
      } else {
         narr = (uint64_t *)realloc(tl->active_preps, ncap * sizeof(*narr));
      }
      if (!narr) {
         tl->oom_active_preps++;
         ReleaseSRWLockExclusive(&tl->prep_lock);
         return UINT64_MAX;
      }
      tl->active_preps = narr;
      tl->active_prep_cap = ncap;
   }
   tl->active_preps[tl->active_prep_count++] = id;
   ReleaseSRWLockExclusive(&tl->prep_lock);
   return id;
}

static void
retire_prep_end(struct aurora_d3d12_device *dev, uint32_t tidx,
                uint64_t prep_id, uint64_t submitted_new_seq)
{
   if (!dev || tidx >= dev->retire_timeline_count)
      return;
   if (prep_id == 0u && submitted_new_seq == 0u)
      return;
   struct aurora_d3d12_retire_timeline *tl = &dev->retire_timelines[tidx];
   AcquireSRWLockExclusive(&tl->prep_lock);
   if (submitted_new_seq > tl->submitted_seq)
      tl->submitted_seq = submitted_new_seq;
   if (prep_id == UINT64_MAX) {
      if (tl->oom_active_preps > 0u)
         tl->oom_active_preps--;
   } else if (prep_id != 0u) {
      for (uint32_t i = 0; i < tl->active_prep_count; i++) {
         if (tl->active_preps[i] == prep_id) {
            tl->active_preps[i] = tl->active_preps[--tl->active_prep_count];
            break;
         }
      }
   }
   ReleaseSRWLockExclusive(&tl->prep_lock);
}

static void
queue_record_submitted_seq(struct aurora_d3d12_queue *q, uint32_t retire_idx,
                           uint64_t seq, bool has_sig)
{
   if (!q)
      return;
   if (!has_sig) {
      InterlockedExchange(&q->submitted_without_retire_sem, 1);
      return;
   }
   if (retire_idx >= ARRAY_SIZE(q->submitted_retire_seq) || seq == 0u)
      return;
   uint64_t cur = __atomic_load_n(&q->submitted_retire_seq[retire_idx],
                                  __ATOMIC_RELAXED);
   while (seq > cur) {
      if (__atomic_compare_exchange_n(&q->submitted_retire_seq[retire_idx],
                                      &cur, seq, true, __ATOMIC_RELEASE,
                                      __ATOMIC_RELAXED))
         break;
   }
}

static void
signal_outbound_from_cpu(struct aurora_d3d12_device *dev,
                         struct aurora_d3d12_queue *q,
                         uint64_t out_val)
{
   if (!dev->kt_callbacks.pfnSignalSynchronizationObjectFromCpuCb ||
       !q->outbound_sync)
      return;
   D3DKMT_HANDLE sync_arr[1] = { q->outbound_sync };
   UINT64 val_arr[1] = { out_val };
   D3DDDICB_SIGNALSYNCHRONIZATIONOBJECTFROMCPU sc;
   memset(&sc, 0, sizeof(sc));
   sc.ObjectCount = 1;
   sc.ObjectHandleArray = sync_arr;
   sc.FenceValueArray = val_arr;
   dev->kt_callbacks.pfnSignalSynchronizationObjectFromCpuCb(
      dev->rt_device.handle, &sc);
}

static uint32_t
sparse_collect_queue_waits(struct aurora_d3d12_device *dev,
                           struct aurora_d3d12_queue *q,
                           VkSemaphore *wait_sems,
                           uint64_t *wait_vals,
                           bool *need_wait_idle_out)
{
   uint32_t wait_cnt = 0;
   bool need_wait_idle = false;
   if (q) {
      need_wait_idle =
         InterlockedCompareExchange(&q->submitted_without_retire_sem, 0, 0) != 0;
      uint32_t tl_cnt = dev->retire_timeline_count;
      if (tl_cnt > ARRAY_SIZE(q->submitted_retire_seq))
         tl_cnt = ARRAY_SIZE(q->submitted_retire_seq);
      for (uint32_t t = 0; t < tl_cnt; t++) {
         uint64_t seq = __atomic_load_n(&q->submitted_retire_seq[t],
                                        __ATOMIC_ACQUIRE);
         if (seq == 0u)
            continue;
         VkSemaphore sem = dev->retire_timelines[t].sem;
         if (sem != VK_NULL_HANDLE) {
            wait_sems[wait_cnt] = sem;
            wait_vals[wait_cnt] = seq;
            wait_cnt++;
         } else {
            need_wait_idle = true;
         }
      }
   }
   if (need_wait_idle_out)
      *need_wait_idle_out = need_wait_idle;
   return wait_cnt;
}

static void
sparse_execute_binds_on_vk(struct aurora_d3d12_device *dev,
                           struct aurora_d3d12_queue *q,
                           const VkBindSparseInfo *bind_info,
                           bool check_shutdown)
{
   if (!dev || !dev->hk_ready || !dev->vkt || !dev->vkt->QueueBindSparse)
      return;
   VkQueue sq = dev->vk_queues[AURORA_QCLASS_DIRECT][0];
   SRWLOCK *slock = dev->vk_queue_lock_ptrs[AURORA_QCLASS_DIRECT][0];
   if (!sq || !slock)
      return;

   VkSemaphore wait_sems[AURORA_QCLASS_COUNT * AURORA_D3D12_MAX_QUEUES_PER_FAM];
   uint64_t wait_vals[AURORA_QCLASS_COUNT * AURORA_D3D12_MAX_QUEUES_PER_FAM];
   bool need_wait_idle = false;
   uint32_t wait_cnt =
      sparse_collect_queue_waits(dev, q, wait_sems, wait_vals, &need_wait_idle);

   if (need_wait_idle && q && q->vk_queue && q->vk_queue_lock &&
       dev->vkt->QueueWaitIdle) {
      AcquireSRWLockExclusive(q->vk_queue_lock);
      dev->vkt->QueueWaitIdle(q->vk_queue);
      ReleaseSRWLockExclusive(q->vk_queue_lock);
   }

   if (wait_cnt > 0 && dev->vkt->WaitSemaphores) {
      VkSemaphoreWaitInfo wi = {
         .sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
         .semaphoreCount = wait_cnt,
         .pSemaphores = wait_sems,
         .pValues = wait_vals,
      };
      if (check_shutdown && q) {
         while (!InterlockedCompareExchange(&q->async_shutdown, 0, 0)) {
            VkResult wr = dev->vkt->WaitSemaphores(dev->vk_device, &wi, 50000000ull);
            if (wr == VK_SUCCESS)
               break;
            if (wr != VK_TIMEOUT) {
               aurora_d3d12_log("async sparse WaitSemaphores failed vr=%d",
                                (int)wr);
               return;
            }
         }
         if (InterlockedCompareExchange(&q->async_shutdown, 0, 0) != 0)
            return;
      } else {
         VkResult wr = dev->vkt->WaitSemaphores(dev->vk_device, &wi, UINT64_MAX);
         if (wr != VK_SUCCESS) {
            aurora_d3d12_log("sparse_submit_binds WaitSemaphores failed vr=%d",
                             (int)wr);
            if (wr == VK_ERROR_DEVICE_LOST)
               return;
         }
      }
   }

   VkBindSparseInfo bsi = *bind_info;
   VkTimelineSemaphoreSubmitInfo tsi;
   if (wait_cnt > 0) {
      tsi = (VkTimelineSemaphoreSubmitInfo){
         .sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
         .pNext = bsi.pNext,
         .waitSemaphoreValueCount = wait_cnt,
         .pWaitSemaphoreValues = wait_vals,
      };
      bsi.pNext = &tsi;
      bsi.waitSemaphoreCount = wait_cnt;
      bsi.pWaitSemaphores = wait_sems;
   }

   AcquireSRWLockExclusive(slock);
   VkResult vr = dev->vkt->QueueBindSparse(sq, 1, &bsi, VK_NULL_HANDLE);
   ReleaseSRWLockExclusive(slock);
   if (vr != VK_SUCCESS)
      aurora_d3d12_log("QueueBindSparse failed vr=%d", (int)vr);
}

static DWORD WINAPI
async_submit_worker_proc(LPVOID param)
{
   struct aurora_d3d12_queue *q = (struct aurora_d3d12_queue *)param;
   struct aurora_d3d12_device *dev = q->dev;

   for (;;) {
      AcquireSRWLockExclusive(&q->async_lock);
      while (!q->async_head && !InterlockedCompareExchange(&q->async_shutdown, 0, 0))
         SleepConditionVariableSRW(&q->async_cv, &q->async_lock, INFINITE, 0);
      struct aurora_d3d12_async_submit *item = q->async_head;
      if (!item) {
         ReleaseSRWLockExclusive(&q->async_lock);
         break;
      }
      q->async_head = item->next;
      if (!q->async_head)
         q->async_tail = NULL;
      ReleaseSRWLockExclusive(&q->async_lock);

      /* Wait for q->wddm_ctx_handle to reach item->in_val (past any prior
       * Wait-Before-Signal Queue::Wait) BEFORE touching submit_vkq's finite
       * AGX_D3DKMT_STAGING_RING, so the app CPU thread never deadlocks. */
      while (!InterlockedCompareExchange(&q->async_shutdown, 0, 0) &&
             q->inbound_cpu_va && *q->inbound_cpu_va < item->in_val) {
         bool reached = false;
         for (int spin = 0; spin < 128; spin++) {
            if (*q->inbound_cpu_va >= item->in_val ||
                InterlockedCompareExchange(&q->async_shutdown, 0, 0)) {
               reached = true;
               break;
            }
            YieldProcessor();
         }
         if (reached)
            break;

         ResetEvent(q->async_fence_event);
         if (*q->inbound_cpu_va >= item->in_val)
            break;

         D3DKMT_HANDLE sync_arr[1] = { q->inbound_sync };
         UINT64 val_arr[1] = { item->in_val };
         D3DDDICB_WAITFORSYNCHRONIZATIONOBJECTFROMCPU wc;
         memset(&wc, 0, sizeof(wc));
         wc.ObjectCount = 1;
         wc.ObjectHandleArray = sync_arr;
         wc.FenceValueArray = val_arr;
         wc.hAsyncEvent = q->async_fence_event;
         HRESULT whr = dev->kt_callbacks.pfnWaitForSynchronizationObjectFromCpuCb(
            dev->rt_device.handle, &wc);
         if (SUCCEEDED(whr)) {
            HANDLE evs[2] = { q->async_fence_event, q->async_shutdown_event };
            WaitForMultipleObjects(2, evs, FALSE, 50);
         } else {
            Sleep(1);
         }
      }

      if (!InterlockedCompareExchange(&q->async_shutdown, 0, 0)) {
         if (item->kind == AURORA_ASYNC_SPARSE_BIND) {
            if (!item->sparse.res_ref ||
                aurora_d3d12_res_ref_live(item->sparse.res_ref)) {
               VkBindSparseInfo bsi = {
                  .sType = VK_STRUCTURE_TYPE_BIND_SPARSE_INFO,
                  .bufferBindCount = item->sparse.buf_info_count,
                  .pBufferBinds = item->sparse.buf_infos,
                  .imageOpaqueBindCount = item->sparse.opaque_info_count,
                  .pImageOpaqueBinds = item->sparse.opaque_infos,
                  .imageBindCount = item->sparse.img_info_count,
                  .pImageBinds = item->sparse.img_infos,
               };
               sparse_execute_binds_on_vk(dev, q, &bsi, true);
            }
            signal_outbound_from_cpu(dev, q, item->out_val);
         } else {
            AcquireSRWLockExclusive(item->submit_lock);
            aurora_d3d12_begin_submit_ctx_capture(dev);
            VkSemaphoreSubmitInfo sig_info = {0};
            uint64_t next_seq = 0;
            bool has_sig = false;
            if (item->retire_idx < dev->retire_timeline_count &&
                dev->retire_timelines[item->retire_idx].sem) {
               next_seq = dev->retire_timelines[item->retire_idx].submitted_seq + 1u;
               sig_info = (VkSemaphoreSubmitInfo){
                  .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
                  .semaphore = dev->retire_timelines[item->retire_idx].sem,
                  .value = next_seq,
                  .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
               };
               has_sig = true;
            }
            VkSubmitInfo2 si = {
               .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
               .commandBufferInfoCount = item->count,
               .pCommandBufferInfos = item->cbs,
               .signalSemaphoreInfoCount = has_sig ? 1u : 0u,
               .pSignalSemaphoreInfos = has_sig ? &sig_info : NULL,
            };
            VkResult vr = dev->vkt->QueueSubmit2(item->submit_vkq, 1, &si, VK_NULL_HANDLE);
            if (vr == VK_SUCCESS)
               queue_record_submitted_seq(q, item->retire_idx, next_seq, has_sig);
            retire_prep_end(dev, item->retire_idx, item->retire_prep_id,
                            (vr == VK_SUCCESS && has_sig) ? next_seq : 0u);
            item->retire_prep_id = 0u;
            D3DKMT_HANDLE sync_arr[HK_QUEUE_SIBLINGS_MAX + 1];
            UINT64 val_arr[HK_QUEUE_SIBLINGS_MAX + 1];
            uint32_t n_fences = 0;
            if (vr == VK_SUCCESS) {
               n_fences = flush_and_collect_vkq_fences(
                  dev, item->submit_vkq, sync_arr, val_arr, ARRAY_SIZE(sync_arr));
            }
            HANDLE cap_ctxs[8];
            uint32_t n_ctxs = aurora_d3d12_end_submit_ctx_capture(cap_ctxs, ARRAY_SIZE(cap_ctxs));

            bool signaled = false;
            if (vr == VK_SUCCESS && n_ctxs >= 1 &&
                dev->kt_callbacks.pfnSignalSynchronizationObjectFromGpuCb) {
               bool wait_ok = true;
               if (n_fences > 1 &&
                   dev->kt_callbacks.pfnWaitForSynchronizationObjectFromGpuCb) {
                  D3DDDICB_WAITFORSYNCHRONIZATIONOBJECTFROMGPU wg;
                  memset(&wg, 0, sizeof(wg));
                  wg.hContext = cap_ctxs[0];
                  wg.ObjectCount = n_fences;
                  wg.ObjectHandleArray = sync_arr;
                  wg.MonitoredFenceValueArray = val_arr;
                  if (FAILED(dev->kt_callbacks.pfnWaitForSynchronizationObjectFromGpuCb(
                         dev->rt_device.handle, &wg)))
                     wait_ok = false;
               } else if (n_fences > 1) {
                  wait_ok = false;
               }
               if (wait_ok) {
                  D3DKMT_HANDLE osync[1] = { q->outbound_sync };
                  UINT64 oval[1] = { item->out_val };
                  D3DDDICB_SIGNALSYNCHRONIZATIONOBJECTFROMGPU sg;
                  memset(&sg, 0, sizeof(sg));
                  sg.hContext = cap_ctxs[0];
                  sg.ObjectCount = 1;
                  sg.ObjectHandleArray = osync;
                  sg.MonitoredFenceValueArray = oval;
                  if (SUCCEEDED(dev->kt_callbacks.pfnSignalSynchronizationObjectFromGpuCb(
                         dev->rt_device.handle, &sg))) {
                     signaled = true;
                  }
               }
            }
            if (!signaled) {
               if (vr == VK_SUCCESS && n_fences > 0)
                  dev->vkt->QueueWaitIdle(item->submit_vkq);
               signal_outbound_from_cpu(dev, q, item->out_val);
            }
            ReleaseSRWLockExclusive(item->submit_lock);
         }
      } else {
         signal_outbound_from_cpu(dev, q, item->out_val);
      }

      if (item->retire_prep_id != 0u) {
         retire_prep_end(dev, item->retire_idx, item->retire_prep_id, 0u);
         item->retire_prep_id = 0u;
      }
      async_submit_free(item);
      InterlockedDecrement(&q->async_pending);
   }
   return 0;
}

static bool
ensure_async_worker(struct aurora_d3d12_queue *q)
{
   if (q->async_thread)
      return true;
   if (!q->async_fence_event)
      q->async_fence_event = CreateEventW(NULL, FALSE, FALSE, NULL);
   if (!q->async_shutdown_event)
      q->async_shutdown_event = CreateEventW(NULL, TRUE, FALSE, NULL);
   if (!q->async_fence_event || !q->async_shutdown_event)
      return false;
   q->async_thread = CreateThread(NULL, 0, async_submit_worker_proc, q, 0, NULL);
   return q->async_thread != NULL;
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
   aurora_d3d12_cpu_dsb();

   VkQueue default_vkq = q->vk_queue ? q->vk_queue : dev->vk_queue;
   SRWLOCK *default_lock = q->vk_queue_lock ? q->vk_queue_lock : &dev->queue_lock;

   /* Serialize per-queue ExecuteCommandLists (EXECUTECOMMANDLISTS_PARALLELISM)
    * and always acquire q->exec_lock before submit_lock to prevent inversions. */
   AcquireSRWLockExclusive(&q->exec_lock);

   /* Register a monotonic prep_id per QueueSubmit2 batch BEFORE materializing
    * descriptors so concurrent bindless view retirements wait until every
    * preparer that could have observed the displaced slot has submitted (or
    * unwound) before snapshotting submitted_seq. */
   struct aurora_d3d12_batch_prep {
      uint32_t tidx;
      uint64_t prep_id;
   };
   struct aurora_d3d12_batch_prep stack_preps[64];
   struct aurora_d3d12_batch_prep *batch_preps = stack_preps;
   uint32_t total_batches = 0;
   uint64_t oom_tl_preps[AURORA_QCLASS_COUNT * AURORA_D3D12_MAX_QUEUES_PER_FAM];
   memset(oom_tl_preps, 0, sizeof(oom_tl_preps));
   {
      UINT scan = 0;
      while (scan < Count) {
         struct aurora_d3d12_cmdlist *first = NULL;
         while (scan < Count) {
            struct aurora_d3d12_cmdlist *c =
               (struct aurora_d3d12_cmdlist *)pCmdLists[scan].pDrvPrivate;
            if (c && c->vk_cmd && c->has_commands) {
               first = c;
               break;
            }
            scan++;
         }
         if (!first)
            break;
         uint32_t tfam = dev->qfam[first->qclass];
         UINT bn = 0;
         while (scan < Count && bn < 64) {
            struct aurora_d3d12_cmdlist *cmd =
               (struct aurora_d3d12_cmdlist *)pCmdLists[scan].pDrvPrivate;
            if (!cmd || !cmd->vk_cmd || !cmd->has_commands) {
               scan++;
               continue;
            }
            if (dev->qfam[cmd->qclass] != tfam)
               break;
            bn++;
            scan++;
         }
         if (bn > 0)
            total_batches++;
      }
   }
   if (total_batches > ARRAY_SIZE(stack_preps)) {
      batch_preps = (struct aurora_d3d12_batch_prep *)malloc(
         total_batches * sizeof(*batch_preps));
   }
   {
      UINT scan = 0;
      uint32_t bi = 0;
      while (scan < Count) {
         struct aurora_d3d12_cmdlist *first = NULL;
         while (scan < Count) {
            struct aurora_d3d12_cmdlist *c =
               (struct aurora_d3d12_cmdlist *)pCmdLists[scan].pDrvPrivate;
            if (c && c->vk_cmd && c->has_commands) {
               first = c;
               break;
            }
            scan++;
         }
         if (!first)
            break;
         uint32_t tfam = dev->qfam[first->qclass];
         uint32_t tidx = (tfam != q->vk_queue_family)
                            ? dev->vk_queue_retire_idx[first->qclass][0]
                            : q->retire_idx;
         UINT bn = 0;
         while (scan < Count && bn < 64) {
            struct aurora_d3d12_cmdlist *cmd =
               (struct aurora_d3d12_cmdlist *)pCmdLists[scan].pDrvPrivate;
            if (!cmd || !cmd->vk_cmd || !cmd->has_commands) {
               scan++;
               continue;
            }
            if (dev->qfam[cmd->qclass] != tfam)
               break;
            bn++;
            scan++;
         }
         if (bn > 0) {
            if (batch_preps && bi < total_batches) {
               batch_preps[bi].tidx = tidx;
               batch_preps[bi].prep_id = retire_prep_begin(dev, tidx);
            } else if (tidx < dev->retire_timeline_count &&
                       tidx < ARRAY_SIZE(oom_tl_preps) &&
                       oom_tl_preps[tidx] == 0u) {
               oom_tl_preps[tidx] = retire_prep_begin(dev, tidx);
            }
            bi++;
         }
      }
   }

   /* Flush dirty 4 KiB pages from MEM_WRITE_WATCH UPLOAD heaps into WC backing
    * and mark only modified UAT ranges for KMD shadow sync before submit. */
   aurora_d3d12_flush_ww_heaps(dev);

   /* Materialize deferred UPDATE_AFTER_BIND descriptor sets before submit. */
   for (UINT i = 0; i < Count; i++) {
      struct aurora_d3d12_cmdlist *cmd =
         (struct aurora_d3d12_cmdlist *)pCmdLists[i].pDrvPrivate;
      if (cmd && cmd->has_commands)
         aurora_d3d12_flush_deferred_descriptors(cmd);
   }

   VkCommandBufferSubmitInfo cbs[64];
   UINT idx = 0;
   uint32_t batch_idx = 0;
   while (idx < Count) {
      /* Batch consecutive command buffers targeting the same Vulkan queue family. */
      struct aurora_d3d12_cmdlist *first = NULL;
      while (idx < Count) {
         struct aurora_d3d12_cmdlist *c =
            (struct aurora_d3d12_cmdlist *)pCmdLists[idx].pDrvPrivate;
         if (c && c->vk_cmd && c->has_commands) {
            first = c;
            break;
         }
         idx++;
      }
      if (!first)
         break;

      uint32_t target_fam = dev->qfam[first->qclass];
      VkQueue submit_vkq = default_vkq;
      SRWLOCK *submit_lock = default_lock;
      uint32_t batch_retire_idx = q->retire_idx;
      if (target_fam != q->vk_queue_family) {
         submit_vkq = dev->vk_queues[first->qclass][0];
         submit_lock = dev->vk_queue_lock_ptrs[first->qclass][0]
                          ? dev->vk_queue_lock_ptrs[first->qclass][0]
                          : &dev->vk_queue_locks[first->qclass][0];
         batch_retire_idx = dev->vk_queue_retire_idx[first->qclass][0];
      }

      UINT n = 0;
      bool batch_has_present = false;
      struct aurora_d3d12_cmdlist *batch_cmds[64];
      while (idx < Count && n < 64) {
         struct aurora_d3d12_cmdlist *cmd =
            (struct aurora_d3d12_cmdlist *)pCmdLists[idx].pDrvPrivate;
         if (!cmd || !cmd->vk_cmd || !cmd->has_commands) {
            idx++;
            continue;
         }
         if (dev->qfam[cmd->qclass] != target_fam)
            break;
         if (cmd->is_present_cmd)
            batch_has_present = true;
         memset(&cbs[n], 0, sizeof(cbs[n]));
         cbs[n].sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
         cbs[n].commandBuffer = cmd->vk_cmd;
         batch_cmds[n] = cmd;
         n++;
         idx++;
      }
      if (n == 0)
         continue;
      const uint32_t cur_batch_idx = batch_idx++;

      /* Bidirectional WDDM <-> HK queue sync:
       * Once D3D12Core has proven it invokes pfnSignalFence / pfnWaitForFence
       * on this device, consecutive ExecuteCommandLists on the same VkQueue
       * without an intervening Queue::Wait / Present stay pipelined directly
       * on Borealis without draining through q->wddm_ctx_handle or forcing
       * per-ECL Wave-C flushes. Until fence DDIs are observed (or when a
       * WDDM Wait, Present, async overflow, or queue-family switch occurred),
       * bridge bidirectionally through q->wddm_ctx_handle. */
      bool fence_ddi_live =
         (InterlockedCompareExchange(&dev->ddi_fence_ops_observed, 0, 0) != 0);
      bool family_switched = false;
      if (q->pending_sync_vkq && q->pending_sync_vkq != submit_vkq) {
         sync_pending_vkq_exec_locked(dev, q);
         family_switched = true;
      }
      LONG had_wait = InterlockedExchange(&q->has_pending_wddm_wait, 0);
      bool has_async =
         (InterlockedCompareExchange(&q->async_pending, 0, 0) != 0);
      bool need_inbound =
         !fence_ddi_live || (had_wait != 0) || has_async || family_switched;
      bool armed_wait = false;
      uint64_t sig_val = 0;
      if (need_inbound && dev->hk_using_rt_bridge &&
          q->has_wddm_ctx && q->wddm_ctx_handle && q->inbound_sync &&
          dev->kt_callbacks.pfnSignalSynchronizationObjectFromGpuCb) {
         if (q->pending_sync_vkq)
            sync_pending_vkq_exec_locked(dev, q);
         sig_val = ++q->inbound_val;
         D3DKMT_HANDLE sync_arr[1] = { q->inbound_sync };
         UINT64 val_arr[1] = { sig_val };
         D3DDDICB_SIGNALSYNCHRONIZATIONOBJECTFROMGPU sig;
         memset(&sig, 0, sizeof(sig));
         sig.hContext = q->wddm_ctx_handle;
         sig.ObjectCount = 1;
         sig.ObjectHandleArray = sync_arr;
         sig.MonitoredFenceValueArray = val_arr;
         HRESULT shr = dev->kt_callbacks.pfnSignalSynchronizationObjectFromGpuCb(
            dev->rt_device.handle, &sig);
         if (SUCCEEDED(shr)) {
            uint64_t done = q->inbound_cpu_va ? *q->inbound_cpu_va : sig_val;
            bool need_async =
               (InterlockedCompareExchange(&q->async_pending, 0, 0) != 0) ||
               (sig_val > done + 64u);
            if (batch_preps && cur_batch_idx < total_batches &&
                need_async && q->outbound_sync && q->inbound_cpu_va &&
                dev->kt_callbacks.pfnWaitForSynchronizationObjectFromGpuCb &&
                dev->kt_callbacks.pfnWaitForSynchronizationObjectFromCpuCb &&
                dev->kt_callbacks.pfnSignalSynchronizationObjectFromCpuCb &&
                ensure_async_worker(q)) {
               struct aurora_d3d12_async_submit *item =
                  (struct aurora_d3d12_async_submit *)calloc(1, sizeof(*item));
               if (item) {
                  uint64_t out_val = ++q->outbound_val;
                  D3DKMT_HANDLE osync[1] = { q->outbound_sync };
                  UINT64 oval[1] = { out_val };
                  D3DDDICB_WAITFORSYNCHRONIZATIONOBJECTFROMGPU ow;
                  memset(&ow, 0, sizeof(ow));
                  ow.hContext = q->wddm_ctx_handle;
                  ow.ObjectCount = 1;
                  ow.ObjectHandleArray = osync;
                  ow.MonitoredFenceValueArray = oval;
                  HRESULT whr = dev->kt_callbacks.pfnWaitForSynchronizationObjectFromGpuCb(
                     dev->rt_device.handle, &ow);
                  if (SUCCEEDED(whr)) {
                     item->submit_vkq = submit_vkq;
                     item->submit_lock = submit_lock;
                     item->retire_idx = batch_retire_idx;
                     /* Transfer this batch's pre-registered active prep_id to the async worker. */
                     item->retire_prep_id = batch_preps[cur_batch_idx].prep_id;
                     batch_preps[cur_batch_idx].prep_id = 0u;
                     item->in_val = sig_val;
                     item->out_val = out_val;
                     item->count = n;
                     memcpy(item->cbs, cbs, n * sizeof(cbs[0]));
                     for (UINT k = 0; k < n; k++)
                        batch_cmds[k]->multi_queue_submitted = true;
                     AcquireSRWLockExclusive(&q->async_lock);
                     InterlockedIncrement(&q->async_pending);
                     if (q->async_tail)
                        q->async_tail->next = item;
                     else
                        q->async_head = item;
                     q->async_tail = item;
                     WakeConditionVariable(&q->async_cv);
                     ReleaseSRWLockExclusive(&q->async_lock);
                     continue;
                  }
                  free(item);
               }
            }
            armed_wait = true;
         } else {
            aurora_d3d12_log("ExecuteCommandLists inbound SignalFromGpu failed hr=0x%08x",
                             (unsigned)shr);
         }
      }

      AcquireSRWLockExclusive(submit_lock);
      if (!armed_wait && q->inbound_sync && q->inbound_val > 0 &&
          q->inbound_cpu_va && *q->inbound_cpu_va < q->inbound_val) {
         struct vk_queue *vk_q = vk_queue_from_handle(submit_vkq);
         if (vk_q && vk_q->real_queue)
            vk_q = vk_q->real_queue;
         if (vk_q) {
            struct hk_queue *hk_q = container_of(vk_q, struct hk_queue, vk);
            if (hk_q->sib.count > 1) {
               sig_val = q->inbound_val;
               armed_wait = true;
            }
         }
      }
      if (armed_wait) {
         /* Flush any pre-wait deferred D3DKMT commands on submit_vkq BEFORE
          * arming g_tls_wait_sync so earlier work is never stalled behind
          * q->inbound_sync, then arm the wait for this batch. */
         flush_vkq_d3dkmt_locked(dev, submit_vkq);
         aurora_d3d12_set_pending_submit_wait(dev, q->inbound_sync, sig_val,
                                              q->inbound_cpu_va);
      }
      VkSemaphoreSubmitInfo sig_info = {0};
      uint64_t next_seq = 0;
      bool has_sig = false;
      if (batch_retire_idx < dev->retire_timeline_count &&
          dev->retire_timelines[batch_retire_idx].sem) {
         next_seq = dev->retire_timelines[batch_retire_idx].submitted_seq + 1u;
         sig_info = (VkSemaphoreSubmitInfo){
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
            .semaphore = dev->retire_timelines[batch_retire_idx].sem,
            .value = next_seq,
            .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
         };
         has_sig = true;
      }
      VkSubmitInfo2 si = {
         .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
         .commandBufferInfoCount = n,
         .pCommandBufferInfos = cbs,
         .signalSemaphoreInfoCount = has_sig ? 1u : 0u,
         .pSignalSemaphoreInfos = has_sig ? &sig_info : NULL,
      };
      VkResult vr = dev->vkt->QueueSubmit2(submit_vkq, 1, &si, VK_NULL_HANDLE);
      if (armed_wait) {
         /* Borealis may defer QueueSubmit2() into D3DKMT Wave-C without
          * invoking tramp_SubmitCommandCb() yet. Flush submit_vkq (primary +
          * siblings) while g_tls_wait_sync is still armed so the WDDM
          * WaitForSynchronizationObjectFromGpu(q->inbound_sync, sig_val)
          * bridge is never silently dropped before clearing TLS. If the batch
          * emitted zero GPU submits, keep has_pending_wddm_wait armed for the
          * next real GPU submit. */
         if (vr == VK_SUCCESS)
            flush_vkq_d3dkmt_locked(dev, submit_vkq);
         if (!aurora_d3d12_clear_pending_submit_wait())
            InterlockedExchange(&q->has_pending_wddm_wait, 1);
      }
      if (vr == VK_SUCCESS)
         queue_record_submitted_seq(q, batch_retire_idx, next_seq, has_sig);
      uint64_t cur_prep_id = 0u;
      if (batch_preps && cur_batch_idx < total_batches) {
         cur_prep_id = batch_preps[cur_batch_idx].prep_id;
         batch_preps[cur_batch_idx].prep_id = 0u;
      }
      retire_prep_end(dev, batch_retire_idx, cur_prep_id,
                      (vr == VK_SUCCESS && has_sig) ? next_seq : 0u);
      for (UINT k = 0; k < n; k++) {
         struct aurora_d3d12_cmdlist *sc = batch_cmds[k];
         if (vr == VK_SUCCESS && has_sig) {
            if (sc->last_retire_seq == 0u) {
               sc->last_retire_idx = batch_retire_idx;
               sc->last_retire_seq = next_seq;
            } else if (sc->last_retire_idx == batch_retire_idx) {
               if (next_seq > sc->last_retire_seq)
                  sc->last_retire_seq = next_seq;
            } else {
               sc->multi_queue_submitted = true;
            }
         } else {
            sc->multi_queue_submitted = true;
         }
      }
      if (vr == VK_SUCCESS) {
         if (!fence_ddi_live || batch_has_present) {
            sync_vkq_to_wddm_ctx(dev, q, submit_vkq);
            q->pending_sync_vkq = VK_NULL_HANDLE;
            q->pending_sync_lock = NULL;
            InterlockedExchange(&q->pending_sync_dirty, 0);
         } else {
            q->pending_sync_vkq = submit_vkq;
            q->pending_sync_lock = submit_lock;
            q->pending_sync_fam = target_fam;
            InterlockedExchange(&q->pending_sync_dirty, 1);
         }
      } else {
         aurora_d3d12_log("ExecuteCommandLists QueueSubmit2 failed vr=%d count=%u",
                          (int)vr, n);
         if (vr == VK_ERROR_DEVICE_LOST && dev->rt_callbacks.pfnSetErrorCb) {
            D3D10DDI_HRTDEVICE hrt = { dev->rt_device.handle };
            dev->rt_callbacks.pfnSetErrorCb(hrt, D3DDDIERR_DEVICEREMOVED);
         }
      }
      ReleaseSRWLockExclusive(submit_lock);

      if (vr != VK_SUCCESS)
         break;
   }

   if (batch_preps) {
      for (uint32_t b = 0; b < total_batches; b++) {
         if (batch_preps[b].prep_id != 0u)
            retire_prep_end(dev, batch_preps[b].tidx, batch_preps[b].prep_id, 0u);
      }
      if (batch_preps != stack_preps)
         free(batch_preps);
   }
   for (uint32_t t = 0; t < dev->retire_timeline_count && t < ARRAY_SIZE(oom_tl_preps); t++) {
      if (oom_tl_preps[t] != 0u)
         retire_prep_end(dev, t, oom_tl_preps[t], 0u);
   }

   ReleaseSRWLockExclusive(&q->exec_lock);
}

struct aurora_tile_range_iter {
   struct aurora_d3d12_heap *heap;
   UINT num_ranges;
   const D3D12DDI_TILE_RANGE_FLAGS *flags;
   const UINT *heap_offs;
   const UINT *counts;
   UINT idx;
   UINT rem;
   UINT cur_heap_tile;
   D3D12DDI_TILE_RANGE_FLAGS cur_flag;
   bool started;
};

static void
tile_range_iter_init(struct aurora_tile_range_iter *it,
                     struct aurora_d3d12_heap *heap, UINT num_ranges,
                     const D3D12DDI_TILE_RANGE_FLAGS *flags,
                     const UINT *heap_offs, const UINT *counts)
{
   memset(it, 0, sizeof(*it));
   it->heap = heap;
   it->num_ranges = num_ranges;
   it->flags = flags;
   it->heap_offs = heap_offs;
   it->counts = counts;
}

static bool
tile_range_iter_next(struct aurora_tile_range_iter *it, bool *out_skip,
                     VkDeviceMemory *out_mem, uint64_t *out_off)
{
   *out_skip = false;
   *out_mem = VK_NULL_HANDLE;
   *out_off = 0;

   if (it->num_ranges == 0) {
      if (!it->started) {
         it->started = true;
         it->cur_heap_tile = 0;
      }
      if (!it->heap || !it->heap->vk_mem) {
         return true;
      }
      uint64_t off = (uint64_t)it->cur_heap_tile * 65536u;
      it->cur_heap_tile++;
      if (off + 65536u <= it->heap->size) {
         *out_mem = it->heap->vk_mem;
         *out_off = off;
      }
      return true;
   }

   while (!it->started || it->rem == 0) {
      if (it->started)
         it->idx++;
      if (it->idx >= it->num_ranges)
         return false;
      it->started = true;
      it->cur_flag = it->flags ? it->flags[it->idx] : D3D12DDI_TILE_RANGE_FLAG_NONE;
      it->cur_heap_tile = it->heap_offs ? it->heap_offs[it->idx] : 0u;
      it->rem = it->counts ? it->counts[it->idx] : UINT32_MAX;
   }

   it->rem--;
   if (it->cur_flag & D3D12DDI_TILE_RANGE_FLAG_SKIP) {
      *out_skip = true;
      return true;
   }
   if ((it->cur_flag & D3D12DDI_TILE_RANGE_FLAG_NULL) ||
       !it->heap || !it->heap->vk_mem) {
      return true;
   }
   uint64_t off = (uint64_t)it->cur_heap_tile * 65536u;
   if (!(it->cur_flag & D3D12DDI_TILE_RANGE_FLAG_REUSE_SINGLE_TILE))
      it->cur_heap_tile++;
   if (off + 65536u <= it->heap->size) {
      *out_mem = it->heap->vk_mem;
      *out_off = off;
   }
   return true;
}

static uint32_t
sparse_img_subresource_tile_dims(const struct aurora_d3d12_resource *res,
                                 uint32_t subresource, uint32_t *out_tx,
                                 uint32_t *out_ty, uint32_t *out_tz,
                                 uint32_t *out_mip, uint32_t *out_layer,
                                 uint32_t *out_mw, uint32_t *out_mh,
                                 uint32_t *out_md, bool *out_packed)
{
   const uint32_t mips = res->desc.MipLevels ? res->desc.MipLevels : 1u;
   const bool is_3d = (res->desc.ResourceType == D3D12DDI_RT_TEXTURE3D);
   const uint32_t arrays =
      is_3d ? 1u : (res->desc.DepthOrArraySize ? res->desc.DepthOrArraySize : 1u);
   const uint32_t mip = subresource % mips;
   const uint32_t layer = subresource / mips;
   const uint32_t tw = res->sparse_tile_w ? res->sparse_tile_w : 1u;
   const uint32_t th = res->sparse_tile_h ? res->sparse_tile_h : 1u;
   const uint32_t td = res->sparse_tile_d ? res->sparse_tile_d : 1u;
   const uint32_t w0 = (uint32_t)(res->desc.Width ? res->desc.Width : 1u);
   const uint32_t h0 = res->desc.Height ? res->desc.Height : 1u;
   const uint32_t d0 =
      is_3d ? (res->desc.DepthOrArraySize ? res->desc.DepthOrArraySize : 1u) : 1u;

   if (out_mip) *out_mip = mip;
   if (out_layer) *out_layer = layer < arrays ? layer : (arrays - 1u);

   if (mip >= res->sparse_first_packed_mip) {
      if (out_packed) *out_packed = true;
      if (out_tx) *out_tx = res->sparse_packed_tiles;
      if (out_ty) *out_ty = 1u;
      if (out_tz) *out_tz = 1u;
      if (out_mw) *out_mw = 1u;
      if (out_mh) *out_mh = 1u;
      if (out_md) *out_md = 1u;
      return res->sparse_packed_tiles;
   }

   uint32_t mw = w0 >> mip; if (mw < 1u) mw = 1u;
   uint32_t mh = h0 >> mip; if (mh < 1u) mh = 1u;
   uint32_t md = is_3d ? (d0 >> mip) : 1u; if (md < 1u) md = 1u;
   uint32_t tx = (mw + tw - 1u) / tw;
   uint32_t ty = (mh + th - 1u) / th;
   uint32_t tz = (md + td - 1u) / td;
   if (out_packed) *out_packed = false;
   if (out_tx) *out_tx = tx;
   if (out_ty) *out_ty = ty;
   if (out_tz) *out_tz = tz;
   if (out_mw) *out_mw = mw;
   if (out_mh) *out_mh = mh;
   if (out_md) *out_md = md;
   return tx * ty * tz;
}

static uint32_t
sparse_img_linear_tile_index(const struct aurora_d3d12_resource *res,
                             uint32_t subresource, uint32_t x, uint32_t y,
                             uint32_t z)
{
   const uint32_t mips = res->desc.MipLevels ? res->desc.MipLevels : 1u;
   const bool is_3d = (res->desc.ResourceType == D3D12DDI_RT_TEXTURE3D);
   const uint32_t arrays =
      is_3d ? 1u : (res->desc.DepthOrArraySize ? res->desc.DepthOrArraySize : 1u);
   const uint32_t mip = subresource % mips;
   const uint32_t layer = subresource / mips;
   if (layer >= arrays)
      return UINT32_MAX;

   uint64_t std_per_slice = 0;
   uint64_t mip_off = 0;
   for (uint32_t m = 0; m < res->sparse_first_packed_mip && m < mips; m++) {
      uint32_t tx, ty, tz;
      uint32_t cnt = sparse_img_subresource_tile_dims(
         res, m, &tx, &ty, &tz, NULL, NULL, NULL, NULL, NULL, NULL);
      if (m == mip)
         mip_off = std_per_slice;
      std_per_slice += cnt;
   }

   if (mip >= res->sparse_first_packed_mip) {
      if (x >= res->sparse_packed_tiles)
         return UINT32_MAX;
      uint64_t tail_base = std_per_slice * arrays;
      uint64_t slice_off = res->sparse_mip_tail_single
                              ? 0u : (uint64_t)layer * res->sparse_packed_tiles;
      uint64_t idx = tail_base + slice_off + x;
      return idx < res->tile_count ? (uint32_t)idx : UINT32_MAX;
   }

   uint32_t tx, ty, tz;
   sparse_img_subresource_tile_dims(res, subresource, &tx, &ty, &tz, NULL, NULL,
                                    NULL, NULL, NULL, NULL);
   if (x >= tx || y >= ty || z >= tz)
      return UINT32_MAX;
   uint64_t idx = (uint64_t)layer * std_per_slice + mip_off +
                  ((uint64_t)z * ty + y) * tx + x;
   return idx < res->tile_count ? (uint32_t)idx : UINT32_MAX;
}

static bool
sparse_buf_append_bind(VkSparseMemoryBind **arr, uint32_t *cnt, uint32_t *cap,
                       uint64_t res_off, VkDeviceMemory mem, uint64_t mem_off)
{
   if (*cnt > 0) {
      VkSparseMemoryBind *prev = &(*arr)[*cnt - 1u];
      if (prev->resourceOffset + prev->size == res_off &&
          prev->memory == mem &&
          (mem == VK_NULL_HANDLE || prev->memoryOffset + prev->size == mem_off)) {
         prev->size += 65536u;
         return true;
      }
   }
   if (*cnt == *cap) {
      uint32_t ncap = *cap ? *cap * 2u : 32u;
      VkSparseMemoryBind *narr = (VkSparseMemoryBind *)realloc(
         *arr, (size_t)ncap * sizeof(*narr));
      if (!narr)
         return false;
      *arr = narr;
      *cap = ncap;
   }
   (*arr)[(*cnt)++] = (VkSparseMemoryBind){
      .resourceOffset = res_off,
      .size = 65536u,
      .memory = mem,
      .memoryOffset = mem ? mem_off : 0u,
      .flags = 0,
   };
   return true;
}

static bool
sparse_img_append_bind(VkSparseImageMemoryBind **arr, uint32_t *cnt,
                       uint32_t *cap, const VkSparseImageMemoryBind *b)
{
   if (*cnt == *cap) {
      uint32_t ncap = *cap ? *cap * 2u : 32u;
      VkSparseImageMemoryBind *narr = (VkSparseImageMemoryBind *)realloc(
         *arr, (size_t)ncap * sizeof(*narr));
      if (!narr)
         return false;
      *arr = narr;
      *cap = ncap;
   }
   (*arr)[(*cnt)++] = *b;
   return true;
}

static bool
sparse_queue_has_open_work_locked(struct aurora_d3d12_device *dev,
                                  struct aurora_d3d12_queue *q)
{
   if (!q)
      return false;
   if (InterlockedCompareExchange(&q->async_pending, 0, 0) != 0)
      return true;
   if (InterlockedCompareExchange(&dev->ddi_fence_ops_observed, 0, 0) == 0)
      return true;
   if (InterlockedCompareExchange(&q->has_pending_wddm_wait, 0, 0) != 0)
      return true;
   if (q->inbound_cpu_va && *q->inbound_cpu_va < q->inbound_val)
      return true;
   if (InterlockedCompareExchange(&q->submitted_without_retire_sem, 0, 0) != 0)
      return true;

   uint32_t tl_cnt = dev->retire_timeline_count;
   if (tl_cnt > ARRAY_SIZE(q->submitted_retire_seq))
      tl_cnt = ARRAY_SIZE(q->submitted_retire_seq);
   for (uint32_t t = 0; t < tl_cnt; t++) {
      uint64_t seq = __atomic_load_n(&q->submitted_retire_seq[t],
                                     __ATOMIC_ACQUIRE);
      if (seq == 0u)
         continue;
      VkSemaphore sem = dev->retire_timelines[t].sem;
      if (sem == VK_NULL_HANDLE || !dev->vkt->GetSemaphoreCounterValue)
         return true;
      uint64_t done = 0;
      if (dev->vkt->GetSemaphoreCounterValue(dev->vk_device, sem, &done) !=
             VK_SUCCESS ||
          done < seq)
         return true;
   }
   return false;
}

static struct aurora_d3d12_async_submit *
sparse_clone_async_item(const VkBindSparseInfo *bind_info,
                        struct aurora_d3d12_resource *res)
{
   struct aurora_d3d12_async_submit *item =
      (struct aurora_d3d12_async_submit *)calloc(1, sizeof(*item));
   if (!item)
      return NULL;
   item->kind = AURORA_ASYNC_SPARSE_BIND;

   if (bind_info->bufferBindCount > 0 && bind_info->pBufferBinds) {
      uint32_t n = bind_info->bufferBindCount;
      item->sparse.buf_infos = (VkSparseBufferMemoryBindInfo *)calloc(
         n, sizeof(*item->sparse.buf_infos));
      item->sparse.buf_bind_arrays = (VkSparseMemoryBind **)calloc(
         n, sizeof(*item->sparse.buf_bind_arrays));
      if (!item->sparse.buf_infos || !item->sparse.buf_bind_arrays)
         goto fail;
      item->sparse.buf_info_count = n;
      for (uint32_t i = 0; i < n; i++) {
         item->sparse.buf_infos[i] = bind_info->pBufferBinds[i];
         item->sparse.buf_infos[i].pBinds = NULL;
         uint32_t bc = bind_info->pBufferBinds[i].bindCount;
         if (bc > 0 && bind_info->pBufferBinds[i].pBinds) {
            VkSparseMemoryBind *copy =
               (VkSparseMemoryBind *)malloc((size_t)bc * sizeof(*copy));
            if (!copy)
               goto fail;
            memcpy(copy, bind_info->pBufferBinds[i].pBinds,
                   (size_t)bc * sizeof(*copy));
            item->sparse.buf_bind_arrays[i] = copy;
            item->sparse.buf_infos[i].pBinds = copy;
         }
      }
   }

   if (bind_info->imageOpaqueBindCount > 0 && bind_info->pImageOpaqueBinds) {
      uint32_t n = bind_info->imageOpaqueBindCount;
      item->sparse.opaque_infos = (VkSparseImageOpaqueMemoryBindInfo *)calloc(
         n, sizeof(*item->sparse.opaque_infos));
      item->sparse.opaque_bind_arrays = (VkSparseMemoryBind **)calloc(
         n, sizeof(*item->sparse.opaque_bind_arrays));
      if (!item->sparse.opaque_infos || !item->sparse.opaque_bind_arrays)
         goto fail;
      item->sparse.opaque_info_count = n;
      for (uint32_t i = 0; i < n; i++) {
         item->sparse.opaque_infos[i] = bind_info->pImageOpaqueBinds[i];
         item->sparse.opaque_infos[i].pBinds = NULL;
         uint32_t bc = bind_info->pImageOpaqueBinds[i].bindCount;
         if (bc > 0 && bind_info->pImageOpaqueBinds[i].pBinds) {
            VkSparseMemoryBind *copy =
               (VkSparseMemoryBind *)malloc((size_t)bc * sizeof(*copy));
            if (!copy)
               goto fail;
            memcpy(copy, bind_info->pImageOpaqueBinds[i].pBinds,
                   (size_t)bc * sizeof(*copy));
            item->sparse.opaque_bind_arrays[i] = copy;
            item->sparse.opaque_infos[i].pBinds = copy;
         }
      }
   }

   if (bind_info->imageBindCount > 0 && bind_info->pImageBinds) {
      uint32_t n = bind_info->imageBindCount;
      item->sparse.img_infos = (VkSparseImageMemoryBindInfo *)calloc(
         n, sizeof(*item->sparse.img_infos));
      item->sparse.img_bind_arrays = (VkSparseImageMemoryBind **)calloc(
         n, sizeof(*item->sparse.img_bind_arrays));
      if (!item->sparse.img_infos || !item->sparse.img_bind_arrays)
         goto fail;
      item->sparse.img_info_count = n;
      for (uint32_t i = 0; i < n; i++) {
         item->sparse.img_infos[i] = bind_info->pImageBinds[i];
         item->sparse.img_infos[i].pBinds = NULL;
         uint32_t bc = bind_info->pImageBinds[i].bindCount;
         if (bc > 0 && bind_info->pImageBinds[i].pBinds) {
            VkSparseImageMemoryBind *copy =
               (VkSparseImageMemoryBind *)malloc((size_t)bc * sizeof(*copy));
            if (!copy)
               goto fail;
            memcpy(copy, bind_info->pImageBinds[i].pBinds,
                   (size_t)bc * sizeof(*copy));
            item->sparse.img_bind_arrays[i] = copy;
            item->sparse.img_infos[i].pBinds = copy;
         }
      }
   }

   if (res && res->ref) {
      aurora_d3d12_res_ref_add(res->ref);
      item->sparse.res_ref = res->ref;
   }
   return item;

fail:
   async_submit_free(item);
   return NULL;
}

/* Enqueue a sparse bind onto q's async worker list (caller holds q->exec_lock).
 * Orders the bind on q->wddm_ctx_handle strictly after all prior Wait/ECL/
 * sparse items via q->inbound_sync and holds subsequent WDDM Signal/ECL/sparse
 * items behind q->outbound_sync without ever blocking the calling CPU thread. */
static bool
sparse_enqueue_async_locked(struct aurora_d3d12_device *dev,
                            struct aurora_d3d12_queue *q,
                            struct aurora_d3d12_resource *res,
                            const VkBindSparseInfo *bind_info)
{
   if (!dev->hk_using_rt_bridge || !q->has_wddm_ctx || !q->wddm_ctx_handle ||
       !q->inbound_sync || !q->outbound_sync || !q->inbound_cpu_va ||
       !dev->kt_callbacks.pfnSignalSynchronizationObjectFromGpuCb ||
       !dev->kt_callbacks.pfnWaitForSynchronizationObjectFromGpuCb ||
       !dev->kt_callbacks.pfnWaitForSynchronizationObjectFromCpuCb ||
       !dev->kt_callbacks.pfnSignalSynchronizationObjectFromCpuCb)
      return false;

   struct aurora_d3d12_async_submit *item =
      sparse_clone_async_item(bind_info, res);
   if (!item)
      return false;

   if (!ensure_async_worker(q)) {
      async_submit_free(item);
      return false;
   }

   uint64_t sig_val = q->inbound_val + 1u;
   D3DKMT_HANDLE isync[1] = { q->inbound_sync };
   UINT64 ival[1] = { sig_val };
   D3DDDICB_SIGNALSYNCHRONIZATIONOBJECTFROMGPU sig;
   memset(&sig, 0, sizeof(sig));
   sig.hContext = q->wddm_ctx_handle;
   sig.ObjectCount = 1;
   sig.ObjectHandleArray = isync;
   sig.MonitoredFenceValueArray = ival;
   HRESULT shr = dev->kt_callbacks.pfnSignalSynchronizationObjectFromGpuCb(
      dev->rt_device.handle, &sig);
   if (FAILED(shr)) {
      aurora_d3d12_log("sparse async inbound SignalFromGpu failed hr=0x%08x",
                       (unsigned)shr);
      async_submit_free(item);
      return false;
   }
   q->inbound_val = sig_val;

   uint64_t out_val = q->outbound_val + 1u;
   D3DKMT_HANDLE osync[1] = { q->outbound_sync };
   UINT64 oval[1] = { out_val };
   D3DDDICB_WAITFORSYNCHRONIZATIONOBJECTFROMGPU ow;
   memset(&ow, 0, sizeof(ow));
   ow.hContext = q->wddm_ctx_handle;
   ow.ObjectCount = 1;
   ow.ObjectHandleArray = osync;
   ow.MonitoredFenceValueArray = oval;
   HRESULT whr = dev->kt_callbacks.pfnWaitForSynchronizationObjectFromGpuCb(
      dev->rt_device.handle, &ow);
   if (FAILED(whr)) {
      aurora_d3d12_log("sparse async outbound WaitFromGpu failed hr=0x%08x",
                       (unsigned)whr);
      async_submit_free(item);
      return false;
   }
   q->outbound_val = out_val;

   InterlockedExchange(&q->has_pending_wddm_wait, 0);
   item->in_val = sig_val;
   item->out_val = out_val;

   AcquireSRWLockExclusive(&q->async_lock);
   InterlockedIncrement(&q->async_pending);
   if (q->async_tail)
      q->async_tail->next = item;
   else
      q->async_head = item;
   q->async_tail = item;
   WakeConditionVariable(&q->async_cv);
   ReleaseSRWLockExclusive(&q->async_lock);
   return true;
}

static void
sparse_submit_binds(struct aurora_d3d12_device *dev,
                    struct aurora_d3d12_queue *q,
                    struct aurora_d3d12_resource *res,
                    const VkBindSparseInfo *bind_info)
{
   if (!dev || !dev->hk_ready || !dev->vkt || !dev->vkt->QueueBindSparse)
      return;
   VkQueue sq = dev->vk_queues[AURORA_QCLASS_DIRECT][0];
   SRWLOCK *slock = dev->vk_queue_lock_ptrs[AURORA_QCLASS_DIRECT][0];
   if (!sq || !slock)
      return;

   /* D3D12 orders UpdateTileMappings/CopyTileMappings strictly after earlier
    * Wait/ExecuteCommandLists/sparse ops on `q` and strictly before later ones,
    * while forbidding blocking the caller thread on a Wait-Before-Signal fence.
    * When `q` is completely idle, execute QueueBindSparse inline under exec_lock
    * with zero copies or waits; otherwise enqueue onto `q`'s async worker list
    * bridged through inbound_sync / outbound_sync on q->wddm_ctx_handle. */
   if (q) {
      AcquireSRWLockExclusive(&q->exec_lock);
      sync_pending_vkq_exec_locked(dev, q);
      if (!sparse_queue_has_open_work_locked(dev, q)) {
         AcquireSRWLockExclusive(slock);
         VkResult vr = dev->vkt->QueueBindSparse(sq, 1, bind_info, VK_NULL_HANDLE);
         ReleaseSRWLockExclusive(slock);
         ReleaseSRWLockExclusive(&q->exec_lock);
         if (vr != VK_SUCCESS)
            aurora_d3d12_log("QueueBindSparse failed vr=%d", (int)vr);
         return;
      }
      if (sparse_enqueue_async_locked(dev, q, res, bind_info)) {
         ReleaseSRWLockExclusive(&q->exec_lock);
         return;
      }
      ReleaseSRWLockExclusive(&q->exec_lock);
   }

   sparse_execute_binds_on_vk(dev, q, bind_info, false);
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
   (void)Flags;
   struct aurora_d3d12_queue *q = (struct aurora_d3d12_queue *)hQ.pDrvPrivate;
   struct aurora_d3d12_resource *res =
      (struct aurora_d3d12_resource *)hRes.pDrvPrivate;
   struct aurora_d3d12_heap *heap =
      (struct aurora_d3d12_heap *)hHeap.pDrvPrivate;
   if (!q || !q->dev || !res || !res->is_sparse_vk || NumRegions == 0) {
      if (q)
         aurora_d3d12_queue_sync_pending(q);
      return;
   }

   struct aurora_d3d12_device *dev = q->dev;
   struct aurora_tile_range_iter it;
   tile_range_iter_init(&it, heap, NumRanges, pFlags, pHeapOffs, pCounts);

   AcquireSRWLockExclusive(&res->tile_lock);
   if (res->is_buffer && res->vk_buffer) {
      VkSparseMemoryBind *binds = NULL;
      uint32_t bind_cnt = 0, bind_cap = 0;

      for (UINT r = 0; r < NumRegions; r++) {
         uint32_t start_t = pCoords ? pCoords[r].X : 0u;
         uint32_t count_t = pSizes
            ? pSizes[r].NumTiles
            : (res->tile_count > start_t ? res->tile_count - start_t : 0u);
         for (uint32_t i = 0; i < count_t; i++) {
            bool skip = false;
            VkDeviceMemory mem = VK_NULL_HANDLE;
            uint64_t moff = 0;
            if (!tile_range_iter_next(&it, &skip, &mem, &moff))
               break;
            uint32_t t = start_t + i;
            if (skip || t >= res->tile_count)
               continue;
            if (res->tile_bindings) {
               res->tile_bindings[t].vk_mem = mem;
               res->tile_bindings[t].mem_offset = mem ? moff : 0u;
            }
            if (!sparse_buf_append_bind(&binds, &bind_cnt, &bind_cap,
                                        (uint64_t)t * 65536u, mem, moff))
               break;
         }
      }

      if (bind_cnt > 0) {
         VkSparseBufferMemoryBindInfo sbi = {
            .buffer = res->vk_buffer,
            .bindCount = bind_cnt,
            .pBinds = binds,
         };
         VkBindSparseInfo bsi = {
            .sType = VK_STRUCTURE_TYPE_BIND_SPARSE_INFO,
            .bufferBindCount = 1,
            .pBufferBinds = &sbi,
         };
         sparse_submit_binds(dev, q, res, &bsi);
      }
      free(binds);
   } else if (!res->is_buffer && res->vk_image) {
      const uint32_t mips = res->desc.MipLevels ? res->desc.MipLevels : 1u;
      const bool is_3d = (res->desc.ResourceType == D3D12DDI_RT_TEXTURE3D);
      const uint32_t arrays =
         is_3d ? 1u : (res->desc.DepthOrArraySize ? res->desc.DepthOrArraySize : 1u);
      const uint32_t total_subs = mips * arrays;
      const VkImageAspectFlags aspect =
         aurora_d3d12_format_is_depth_stencil(res->desc.Format)
            ? (VK_IMAGE_ASPECT_DEPTH_BIT |
               (aurora_d3d12_format_has_stencil(res->desc.Format)
                   ? VK_IMAGE_ASPECT_STENCIL_BIT : 0u))
            : VK_IMAGE_ASPECT_COLOR_BIT;
      const uint32_t tw = res->sparse_tile_w ? res->sparse_tile_w : 1u;
      const uint32_t th = res->sparse_tile_h ? res->sparse_tile_h : 1u;
      const uint32_t td = res->sparse_tile_d ? res->sparse_tile_d : 1u;

      VkSparseImageMemoryBind *img_binds = NULL;
      uint32_t img_cnt = 0, img_cap = 0;
      VkSparseMemoryBind *op_binds = NULL;
      uint32_t op_cnt = 0, op_cap = 0;

      for (UINT r = 0; r < NumRegions; r++) {
         uint32_t sub = pCoords ? pCoords[r].Subresource : 0u;
         uint32_t sx = pCoords ? pCoords[r].X : 0u;
         uint32_t sy = pCoords ? pCoords[r].Y : 0u;
         uint32_t sz = pCoords ? pCoords[r].Z : 0u;
         const bool use_box = pSizes && pSizes[r].UseBox;

         if (use_box) {
            uint32_t bw = pSizes[r].Width;
            uint32_t bh = pSizes[r].Height ? pSizes[r].Height : 1u;
            uint32_t bd = pSizes[r].Depth ? pSizes[r].Depth : 1u;
            uint32_t tx, ty, tz, mip, layer, mw, mh, md;
            bool packed = false;
            sparse_img_subresource_tile_dims(
               res, sub, &tx, &ty, &tz, &mip, &layer, &mw, &mh, &md, &packed);
            for (uint32_t dz = 0; dz < bd; dz++) {
               for (uint32_t dy = 0; dy < bh; dy++) {
                  for (uint32_t dx = 0; dx < bw; dx++) {
                     bool skip = false;
                     VkDeviceMemory mem = VK_NULL_HANDLE;
                     uint64_t moff = 0;
                     if (!tile_range_iter_next(&it, &skip, &mem, &moff))
                        goto done_img_update;
                     if (skip || sub >= total_subs)
                        continue;
                     uint32_t cx = sx + dx, cy = sy + dy, cz = sz + dz;
                     uint32_t lin = sparse_img_linear_tile_index(res, sub, cx, cy, cz);
                     if (lin == UINT32_MAX)
                        continue;
                     if (res->tile_bindings) {
                        res->tile_bindings[lin].vk_mem = mem;
                        res->tile_bindings[lin].mem_offset = mem ? moff : 0u;
                     }
                     if (packed) {
                        uint64_t roff = res->sparse_mip_tail_offset +
                           (res->sparse_mip_tail_single
                               ? 0u : (uint64_t)layer * res->sparse_mip_tail_stride) +
                           (uint64_t)cx * 65536u;
                        sparse_buf_append_bind(&op_binds, &op_cnt, &op_cap, roff, mem, moff);
                     } else {
                        uint32_t ox = cx * tw, oy = cy * th, oz = cz * td;
                        VkSparseImageMemoryBind sb = {
                           .subresource = { aspect, mip, layer },
                           .offset = { (int32_t)ox, (int32_t)oy, (int32_t)oz },
                           .extent = {
                              ox + tw <= mw ? tw : (mw - ox),
                              oy + th <= mh ? th : (mh - oy),
                              oz + td <= md ? td : (md - oz),
                           },
                           .memory = mem,
                           .memoryOffset = mem ? moff : 0u,
                           .flags = 0,
                        };
                        sparse_img_append_bind(&img_binds, &img_cnt, &img_cap, &sb);
                     }
                  }
               }
            }
         } else {
            uint32_t rem = pSizes ? pSizes[r].NumTiles : res->tile_count;
            uint32_t cx = sx, cy = sy, cz = sz;
            while (rem > 0 && sub < total_subs) {
               uint32_t tx, ty, tz, mip, layer, mw, mh, md;
               bool packed = false;
               sparse_img_subresource_tile_dims(
                  res, sub, &tx, &ty, &tz, &mip, &layer, &mw, &mh, &md, &packed);
               if (tx == 0 || ty == 0 || tz == 0 || cx >= tx || cy >= ty || cz >= tz) {
                  sub = packed ? ((layer + 1u) * mips) : (sub + 1u);
                  cx = cy = cz = 0;
                  continue;
               }
               bool skip = false;
               VkDeviceMemory mem = VK_NULL_HANDLE;
               uint64_t moff = 0;
               if (!tile_range_iter_next(&it, &skip, &mem, &moff))
                  goto done_img_update;
               rem--;
               uint32_t lin = sparse_img_linear_tile_index(res, sub, cx, cy, cz);
               if (!skip && lin != UINT32_MAX) {
                  if (res->tile_bindings) {
                     res->tile_bindings[lin].vk_mem = mem;
                     res->tile_bindings[lin].mem_offset = mem ? moff : 0u;
                  }
                  if (packed) {
                     uint64_t roff = res->sparse_mip_tail_offset +
                        (res->sparse_mip_tail_single
                            ? 0u : (uint64_t)layer * res->sparse_mip_tail_stride) +
                        (uint64_t)cx * 65536u;
                     sparse_buf_append_bind(&op_binds, &op_cnt, &op_cap, roff, mem, moff);
                  } else {
                     uint32_t ox = cx * tw, oy = cy * th, oz = cz * td;
                     VkSparseImageMemoryBind sb = {
                        .subresource = { aspect, mip, layer },
                        .offset = { (int32_t)ox, (int32_t)oy, (int32_t)oz },
                        .extent = {
                           ox + tw <= mw ? tw : (mw - ox),
                           oy + th <= mh ? th : (mh - oy),
                           oz + td <= md ? td : (md - oz),
                        },
                        .memory = mem,
                        .memoryOffset = mem ? moff : 0u,
                        .flags = 0,
                     };
                     sparse_img_append_bind(&img_binds, &img_cnt, &img_cap, &sb);
                  }
               }
               if (++cx >= tx) {
                  cx = 0;
                  if (++cy >= ty) {
                     cy = 0;
                     if (++cz >= tz) {
                        cz = 0;
                        sub = packed ? ((layer + 1u) * mips) : (sub + 1u);
                     }
                  }
               }
            }
         }
      }

   done_img_update:
      if (img_cnt > 0 || op_cnt > 0) {
         VkSparseImageMemoryBindInfo simbi = {
            .image = res->vk_image,
            .bindCount = img_cnt,
            .pBinds = img_binds,
         };
         VkSparseImageOpaqueMemoryBindInfo siobi = {
            .image = res->vk_image,
            .bindCount = op_cnt,
            .pBinds = op_binds,
         };
         VkBindSparseInfo bsi = {
            .sType = VK_STRUCTURE_TYPE_BIND_SPARSE_INFO,
            .imageOpaqueBindCount = op_cnt > 0 ? 1u : 0u,
            .pImageOpaqueBinds = op_cnt > 0 ? &siobi : NULL,
            .imageBindCount = img_cnt > 0 ? 1u : 0u,
            .pImageBinds = img_cnt > 0 ? &simbi : NULL,
         };
         sparse_submit_binds(dev, q, res, &bsi);
      }
      free(img_binds);
      free(op_binds);
   }
   ReleaseSRWLockExclusive(&res->tile_lock);
}

static VOID APIENTRY
aurora_d3d12_CopyTileMappings(
   D3D12DDI_HCOMMANDQUEUE hQ, D3D12DDI_HRESOURCE hDst,
   const D3D12DDI_TILED_RESOURCE_COORDINATE *pDstC, D3D12DDI_HRESOURCE hSrc,
   const D3D12DDI_TILED_RESOURCE_COORDINATE *pSrcC,
   const D3D12DDI_TILE_REGION_SIZE *pSize, D3D12DDI_TILE_MAPPING_FLAGS Flags)
{
   (void)Flags;
   struct aurora_d3d12_queue *q = (struct aurora_d3d12_queue *)hQ.pDrvPrivate;
   struct aurora_d3d12_resource *dst =
      (struct aurora_d3d12_resource *)hDst.pDrvPrivate;
   struct aurora_d3d12_resource *src =
      (struct aurora_d3d12_resource *)hSrc.pDrvPrivate;
   if (!q || !q->dev || !dst || !src || !dst->is_sparse_vk || !src->is_sparse_vk ||
       !dst->tile_bindings || !src->tile_bindings || dst->is_buffer != src->is_buffer) {
      if (q)
         aurora_d3d12_queue_sync_pending(q);
      return;
   }

   struct aurora_d3d12_device *dev = q->dev;
   if (dst == src) {
      AcquireSRWLockExclusive(&dst->tile_lock);
   } else if ((uintptr_t)dst < (uintptr_t)src) {
      AcquireSRWLockExclusive(&dst->tile_lock);
      AcquireSRWLockShared(&src->tile_lock);
   } else {
      AcquireSRWLockShared(&src->tile_lock);
      AcquireSRWLockExclusive(&dst->tile_lock);
   }

   if (dst->is_buffer && dst->vk_buffer) {
      uint32_t dstart = pDstC ? pDstC->X : 0u;
      uint32_t sstart = pSrcC ? pSrcC->X : 0u;
      uint32_t count = pSize ? pSize->NumTiles : dst->tile_count;
      if (dstart < dst->tile_count && sstart < src->tile_count && count > 0) {
         if (count > dst->tile_count - dstart)
            count = dst->tile_count - dstart;
         if (count > src->tile_count - sstart)
            count = src->tile_count - sstart;

         /* Snapshot source bindings before mutating (handles dst == src overlap). */
         struct aurora_d3d12_tile_binding *snap =
            (struct aurora_d3d12_tile_binding *)malloc(count * sizeof(*snap));
         VkSparseMemoryBind *binds = NULL;
         uint32_t bind_cnt = 0, bind_cap = 0;
         if (snap) {
            memcpy(snap, &src->tile_bindings[sstart], count * sizeof(*snap));
            for (uint32_t i = 0; i < count; i++) {
               uint32_t dt = dstart + i;
               dst->tile_bindings[dt] = snap[i];
               if (!sparse_buf_append_bind(&binds, &bind_cnt, &bind_cap,
                                           (uint64_t)dt * 65536u,
                                           snap[i].vk_mem, snap[i].mem_offset))
                  break;
            }
            if (bind_cnt > 0) {
               VkSparseBufferMemoryBindInfo sbi = {
                  .buffer = dst->vk_buffer,
                  .bindCount = bind_cnt,
                  .pBinds = binds,
               };
               VkBindSparseInfo bsi = {
                  .sType = VK_STRUCTURE_TYPE_BIND_SPARSE_INFO,
                  .bufferBindCount = 1,
                  .pBufferBinds = &sbi,
               };
               sparse_submit_binds(dev, q, dst, &bsi);
            }
            free(binds);
            free(snap);
         }
      }
   } else if (!dst->is_buffer && dst->vk_image) {
      const uint32_t dmips = dst->desc.MipLevels ? dst->desc.MipLevels : 1u;
      const bool d3d = (dst->desc.ResourceType == D3D12DDI_RT_TEXTURE3D);
      const uint32_t darr =
         d3d ? 1u : (dst->desc.DepthOrArraySize ? dst->desc.DepthOrArraySize : 1u);
      const uint32_t dsubs = dmips * darr;
      const VkImageAspectFlags aspect =
         aurora_d3d12_format_is_depth_stencil(dst->desc.Format)
            ? (VK_IMAGE_ASPECT_DEPTH_BIT |
               (aurora_d3d12_format_has_stencil(dst->desc.Format)
                   ? VK_IMAGE_ASPECT_STENCIL_BIT : 0u))
            : VK_IMAGE_ASPECT_COLOR_BIT;
      const uint32_t tw = dst->sparse_tile_w ? dst->sparse_tile_w : 1u;
      const uint32_t th = dst->sparse_tile_h ? dst->sparse_tile_h : 1u;
      const uint32_t td = dst->sparse_tile_d ? dst->sparse_tile_d : 1u;

      uint32_t dsub = pDstC ? pDstC->Subresource : 0u;
      uint32_t dx0 = pDstC ? pDstC->X : 0u;
      uint32_t dy0 = pDstC ? pDstC->Y : 0u;
      uint32_t dz0 = pDstC ? pDstC->Z : 0u;
      uint32_t ssub = pSrcC ? pSrcC->Subresource : 0u;
      uint32_t sx0 = pSrcC ? pSrcC->X : 0u;
      uint32_t sy0 = pSrcC ? pSrcC->Y : 0u;
      uint32_t sz0 = pSrcC ? pSrcC->Z : 0u;
      const bool use_box = pSize && pSize->UseBox;
      uint32_t bw = use_box ? pSize->Width : (pSize ? pSize->NumTiles : dst->tile_count);
      uint32_t bh = (use_box && pSize->Height) ? pSize->Height : 1u;
      uint32_t bd = (use_box && pSize->Depth) ? pSize->Depth : 1u;

      /* Snapshot src tile table when dst == src to avoid overlapping corruption. */
      struct aurora_d3d12_tile_binding *src_copy = NULL;
      const struct aurora_d3d12_tile_binding *src_tbl = src->tile_bindings;
      if (dst == src && src->tile_count > 0) {
         src_copy = (struct aurora_d3d12_tile_binding *)malloc(
            src->tile_count * sizeof(*src_copy));
         if (src_copy) {
            memcpy(src_copy, src->tile_bindings, src->tile_count * sizeof(*src_copy));
            src_tbl = src_copy;
         }
      }

      VkSparseImageMemoryBind *img_binds = NULL;
      uint32_t img_cnt = 0, img_cap = 0;
      VkSparseMemoryBind *op_binds = NULL;
      uint32_t op_cnt = 0, op_cap = 0;

      if (use_box && dsub < dsubs) {
         uint32_t dtx, dty, dtz, dmip, dlayer, dmw, dmh, dmd;
         bool dpacked = false;
         sparse_img_subresource_tile_dims(
            dst, dsub, &dtx, &dty, &dtz, &dmip, &dlayer, &dmw, &dmh, &dmd, &dpacked);
         for (uint32_t oz = 0; oz < bd; oz++) {
            for (uint32_t oy = 0; oy < bh; oy++) {
               for (uint32_t ox = 0; ox < bw; ox++) {
                  uint32_t dlin = sparse_img_linear_tile_index(
                     dst, dsub, dx0 + ox, dy0 + oy, dz0 + oz);
                  uint32_t slin = sparse_img_linear_tile_index(
                     src, ssub, sx0 + ox, sy0 + oy, sz0 + oz);
                  if (dlin == UINT32_MAX || slin == UINT32_MAX)
                     continue;
                  struct aurora_d3d12_tile_binding b = src_tbl[slin];
                  dst->tile_bindings[dlin] = b;
                  if (dpacked) {
                     uint64_t roff = dst->sparse_mip_tail_offset +
                        (dst->sparse_mip_tail_single
                            ? 0u : (uint64_t)dlayer * dst->sparse_mip_tail_stride) +
                        (uint64_t)(dx0 + ox) * 65536u;
                     sparse_buf_append_bind(&op_binds, &op_cnt, &op_cap,
                                            roff, b.vk_mem, b.mem_offset);
                  } else {
                     uint32_t px = (dx0 + ox) * tw, py = (dy0 + oy) * th, pz = (dz0 + oz) * td;
                     VkSparseImageMemoryBind sb = {
                        .subresource = { aspect, dmip, dlayer },
                        .offset = { (int32_t)px, (int32_t)py, (int32_t)pz },
                        .extent = {
                           px + tw <= dmw ? tw : (dmw - px),
                           py + th <= dmh ? th : (dmh - py),
                           pz + td <= dmd ? td : (dmd - pz),
                        },
                        .memory = b.vk_mem,
                        .memoryOffset = b.vk_mem ? b.mem_offset : 0u,
                        .flags = 0,
                     };
                     sparse_img_append_bind(&img_binds, &img_cnt, &img_cap, &sb);
                  }
               }
            }
         }
      } else if (!use_box) {
         uint32_t dlin0 = sparse_img_linear_tile_index(dst, dsub, dx0, dy0, dz0);
         uint32_t slin0 = sparse_img_linear_tile_index(src, ssub, sx0, sy0, sz0);
         uint32_t rem = bw;
         if (dlin0 != UINT32_MAX && slin0 != UINT32_MAX) {
            uint32_t dcx = dx0, dcy = dy0, dcz = dz0;
            uint32_t cur_s = slin0;
            while (rem > 0 && dsub < dsubs && cur_s < src->tile_count) {
               uint32_t dtx, dty, dtz, dmip, dlayer, dmw, dmh, dmd;
               bool dpacked = false;
               sparse_img_subresource_tile_dims(
                  dst, dsub, &dtx, &dty, &dtz, &dmip, &dlayer, &dmw, &dmh, &dmd, &dpacked);
               if (dtx == 0 || dty == 0 || dtz == 0 || dcx >= dtx || dcy >= dty || dcz >= dtz) {
                  dsub = dpacked ? ((dlayer + 1u) * dmips) : (dsub + 1u);
                  dcx = dcy = dcz = 0;
                  continue;
               }
               uint32_t dlin = sparse_img_linear_tile_index(dst, dsub, dcx, dcy, dcz);
               if (dlin != UINT32_MAX) {
                  struct aurora_d3d12_tile_binding b = src_tbl[cur_s];
                  dst->tile_bindings[dlin] = b;
                  if (dpacked) {
                     uint64_t roff = dst->sparse_mip_tail_offset +
                        (dst->sparse_mip_tail_single
                            ? 0u : (uint64_t)dlayer * dst->sparse_mip_tail_stride) +
                        (uint64_t)dcx * 65536u;
                     sparse_buf_append_bind(&op_binds, &op_cnt, &op_cap,
                                            roff, b.vk_mem, b.mem_offset);
                  } else {
                     uint32_t px = dcx * tw, py = dcy * th, pz = dcz * td;
                     VkSparseImageMemoryBind sb = {
                        .subresource = { aspect, dmip, dlayer },
                        .offset = { (int32_t)px, (int32_t)py, (int32_t)pz },
                        .extent = {
                           px + tw <= dmw ? tw : (dmw - px),
                           py + th <= dmh ? th : (dmh - py),
                           pz + td <= dmd ? td : (dmd - pz),
                        },
                        .memory = b.vk_mem,
                        .memoryOffset = b.vk_mem ? b.mem_offset : 0u,
                        .flags = 0,
                     };
                     sparse_img_append_bind(&img_binds, &img_cnt, &img_cap, &sb);
                  }
               }
               cur_s++;
               rem--;
               if (++dcx >= dtx) {
                  dcx = 0;
                  if (++dcy >= dty) {
                     dcy = 0;
                     if (++dcz >= dtz) {
                        dcz = 0;
                        dsub = dpacked ? ((dlayer + 1u) * dmips) : (dsub + 1u);
                     }
                  }
               }
            }
         }
      }

      if (img_cnt > 0 || op_cnt > 0) {
         VkSparseImageMemoryBindInfo simbi = {
            .image = dst->vk_image,
            .bindCount = img_cnt,
            .pBinds = img_binds,
         };
         VkSparseImageOpaqueMemoryBindInfo siobi = {
            .image = dst->vk_image,
            .bindCount = op_cnt,
            .pBinds = op_binds,
         };
         VkBindSparseInfo bsi = {
            .sType = VK_STRUCTURE_TYPE_BIND_SPARSE_INFO,
            .imageOpaqueBindCount = op_cnt > 0 ? 1u : 0u,
            .pImageOpaqueBinds = op_cnt > 0 ? &siobi : NULL,
            .imageBindCount = img_cnt > 0 ? 1u : 0u,
            .pImageBinds = img_cnt > 0 ? &simbi : NULL,
         };
         sparse_submit_binds(dev, q, dst, &bsi);
      }
      free(img_binds);
      free(op_binds);
      free(src_copy);
   }

   if (dst == src) {
      ReleaseSRWLockExclusive(&dst->tile_lock);
   } else if ((uintptr_t)dst < (uintptr_t)src) {
      ReleaseSRWLockShared(&src->tile_lock);
      ReleaseSRWLockExclusive(&dst->tile_lock);
   } else {
      ReleaseSRWLockExclusive(&dst->tile_lock);
      ReleaseSRWLockShared(&src->tile_lock);
   }
}

static void APIENTRY
aurora_d3d12_SignalFence(D3D12DDI_HCOMMANDQUEUE hQ,
                         D3D12DDIARG_FENCE_OPERATION *pOp)
{
   struct aurora_d3d12_queue *q = (struct aurora_d3d12_queue *)hQ.pDrvPrivate;
   if (q) {
      if (q->dev &&
          InterlockedExchange(&q->dev->ddi_fence_ops_observed, 1) == 0) {
         aurora_d3d12_log("SignalFence observed on q=%p (deferred WDDM sync active)",
                          q);
      }
      aurora_d3d12_queue_sync_pending(q);
   }
   if (pOp)
      pOp->PhysicalAdapterMask = 1;
}

static void APIENTRY
aurora_d3d12_WaitForFence(D3D12DDI_HCOMMANDQUEUE hQ,
                          D3D12DDIARG_FENCE_OPERATION *pOp)
{
   struct aurora_d3d12_queue *q = (struct aurora_d3d12_queue *)hQ.pDrvPrivate;
   if (q) {
      if (q->dev &&
          InterlockedExchange(&q->dev->ddi_fence_ops_observed, 1) == 0) {
         aurora_d3d12_log("WaitForFence observed on q=%p (deferred WDDM sync active)",
                          q);
      }
      aurora_d3d12_queue_sync_pending(q);
      InterlockedExchange(&q->has_pending_wddm_wait, 1);
   }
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
   struct aurora_d3d12_device *dev =
      (struct aurora_d3d12_device *)hDevice.pDrvPrivate;
   qh->dev = dev;
   qh->type = pArgs->Type;
   qh->count = pArgs->Count;
   qh->resolve_words64 = 1;

   /* Every query heap is backed by a VkQueryPool: Begin/End/ResolveQueryData
    * record real Vulkan query commands against it. */
   VkQueryPoolCreateInfo qpci = {
      .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
      .queryCount = pArgs->Count,
   };
   bool supported = true;
   switch (pArgs->Type) {
   case D3D12DDI_QUERY_HEAP_TYPE_OCCLUSION:
      qpci.queryType = VK_QUERY_TYPE_OCCLUSION;
      break;
   case D3D12DDI_QUERY_HEAP_TYPE_TIMESTAMP:
   case D3D12DDI_QUERY_HEAP_TYPE_0032_COPY_QUEUE_TIMESTAMP:
      qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
      break;
   case D3D12DDI_QUERY_HEAP_TYPE_PIPELINE_STATISTICS:
      /* D3D12_QUERY_DATA_PIPELINE_STATISTICS is IAVertices, IAPrimitives,
       * VS, GS, GSPrimitives, CInvocations, CPrimitives, PS, HS, DS, CS:
       * exactly Vulkan's bit order 0x1..0x400, so the pool's results land
       * in D3D12 layout. */
      qpci.queryType = VK_QUERY_TYPE_PIPELINE_STATISTICS;
      qpci.pipelineStatistics = 0x7ffu;
      qh->resolve_words64 = 11;
      supported = dev && dev->vk_caps.pipeline_statistics_query;
      break;
   case D3D12DDI_QUERY_HEAP_TYPE_PIPELINE_STATISTICS1:
      /* PIPELINE_STATISTICS1 appends ASInvocations, MSInvocations (Vulkan bits
       * 0x800, 0x1000) and MSPrimitives (companion MESH_PRIMITIVES_GENERATED_EXT
       * query pool written to word 13 during ResolveQueryData). */
      qpci.queryType = VK_QUERY_TYPE_PIPELINE_STATISTICS;
      qpci.pipelineStatistics = 0x7ffu;
      if (dev && dev->vk_caps.mesh_shader_queries) {
         qpci.pipelineStatistics |=
            VK_QUERY_PIPELINE_STATISTIC_TASK_SHADER_INVOCATIONS_BIT_EXT |
            VK_QUERY_PIPELINE_STATISTIC_MESH_SHADER_INVOCATIONS_BIT_EXT;
      }
      qh->resolve_words64 = 14;
      supported = dev && dev->vk_caps.pipeline_statistics_query;
      break;
   case D3D12DDI_QUERY_HEAP_TYPE_SO_STATISTICS:
      /* {NumPrimitivesWritten, PrimitivesStorageNeeded} == Vulkan's
       * transform feedback stream query result order. */
      qpci.queryType = VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT;
      qh->resolve_words64 = 2;
      supported = dev && dev->vk_caps.ext_transform_feedback;
      break;
   default:
      supported = false;
      break;
   }

   if (!supported || pArgs->Count == 0 || !dev || !dev->hk_ready || !dev->vkt)
      return S_OK;

   VkQueryPool pool = VK_NULL_HANDLE;
   VkResult vr = dev->vkt->CreateQueryPool(dev->vk_device, &qpci, NULL, &pool);
   if (vr != VK_SUCCESS) {
      aurora_d3d12_log("CreateQueryHeap: vkCreateQueryPool type=%u count=%u "
                       "failed vr=%d", (unsigned)pArgs->Type,
                       (unsigned)pArgs->Count, (int)vr);
      return (vr == VK_ERROR_OUT_OF_HOST_MEMORY ||
              vr == VK_ERROR_OUT_OF_DEVICE_MEMORY) ? E_OUTOFMEMORY : S_OK;
   }

   /* D3D12 queries need no reset before first use and a never-issued query
    * must resolve without stalling: start every query reset (unavailable). */
   if (dev->vk_caps.host_query_reset)
      dev->vkt->ResetQueryPool(dev->vk_device, pool, 0, pArgs->Count);

   qh->vk_pool = pool;
   qh->vk_type = qpci.queryType;

   if (pArgs->Type == D3D12DDI_QUERY_HEAP_TYPE_PIPELINE_STATISTICS1 &&
       dev->vk_caps.mesh_shader_queries) {
      VkQueryPoolCreateInfo mpci = {
         .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
         .queryType = VK_QUERY_TYPE_MESH_PRIMITIVES_GENERATED_EXT,
         .queryCount = pArgs->Count,
      };
      VkQueryPool mpool = VK_NULL_HANDLE;
      if (dev->vkt->CreateQueryPool(dev->vk_device, &mpci, NULL, &mpool) ==
             VK_SUCCESS && mpool) {
         if (dev->vk_caps.host_query_reset)
            dev->vkt->ResetQueryPool(dev->vk_device, mpool, 0, pArgs->Count);
         qh->vk_mesh_prims_pool = mpool;
      }
   }
   return S_OK;
}

static VOID APIENTRY
aurora_d3d12_DestroyQueryHeap(D3D12DDI_HDEVICE hDevice, D3D12DDI_HQUERYHEAP hQH)
{
   struct aurora_d3d12_device *dev =
      (struct aurora_d3d12_device *)hDevice.pDrvPrivate;
   struct aurora_d3d12_query_heap *qh =
      (struct aurora_d3d12_query_heap *)hQH.pDrvPrivate;
   if (!qh)
      return;
   if (qh->vk_mesh_prims_pool && dev && dev->vkt)
      dev->vkt->DestroyQueryPool(dev->vk_device, qh->vk_mesh_prims_pool, NULL);
   qh->vk_mesh_prims_pool = VK_NULL_HANDLE;
   if (qh->vk_pool && dev && dev->vkt)
      dev->vkt->DestroyQueryPool(dev->vk_device, qh->vk_pool, NULL);
   qh->vk_pool = VK_NULL_HANDLE;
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
   if (!sig || !pArgs || !pArgs->pArgumentDescs || pArgs->NumArgumentDescs == 0)
      return E_INVALIDARG;
   memset(sig, 0, sizeof(*sig));

   /* Validate D3D12 command signature rules: there must be exactly one action
    * argument (Draw/DrawIndexed/Dispatch/DispatchMesh/DispatchRays), and it
    * must be the last argument. Accept state-changing arguments (root
    * constants, root CBV/SRV/UAV, VB/IB views) rather than returning E_NOTIMPL,
    * which causes Windows D3D12Core to permanently remove the device
    * (DXGI_ERROR_DEVICE_REMOVED). */
   uint32_t action_count = 0;
   bool has_state = false;
   for (UINT i = 0; i < pArgs->NumArgumentDescs; i++) {
      bool is_action = false;
      switch (pArgs->pArgumentDescs[i].Type) {
      case D3D12DDI_INDIRECT_ARGUMENT_TYPE_DRAW:
      case D3D12DDI_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED:
      case D3D12DDI_INDIRECT_ARGUMENT_TYPE_DISPATCH:
      case D3D12DDI_INDIRECT_ARGUMENT_TYPE_DISPATCH_RAYS:
      case D3D12DDI_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH:
         is_action = true;
         action_count++;
         break;
      case D3D12DDI_INDIRECT_ARGUMENT_TYPE_VERTEX_BUFFER_VIEW:
      case D3D12DDI_INDIRECT_ARGUMENT_TYPE_INDEX_BUFFER_VIEW:
      case D3D12DDI_INDIRECT_ARGUMENT_TYPE_CONSTANT:
      case D3D12DDI_INDIRECT_ARGUMENT_TYPE_CONSTANT_BUFFER_VIEW:
      case D3D12DDI_INDIRECT_ARGUMENT_TYPE_SHADER_RESOURCE_VIEW:
      case D3D12DDI_INDIRECT_ARGUMENT_TYPE_UNORDERED_ACCESS_VIEW:
         has_state = true;
         break;
      default:
         return E_INVALIDARG;
      }
      if (is_action && i + 1u != pArgs->NumArgumentDescs)
         return E_INVALIDARG;
   }
   if (action_count != 1u)
      return E_INVALIDARG;

   sig->dev = (struct aurora_d3d12_device *)hDevice.pDrvPrivate;
   sig->byte_stride = pArgs->ByteStride;
   sig->num_args = pArgs->NumArgumentDescs;
   sig->has_state_args = has_state;
   InitializeSRWLock(&sig->dgc_lock);
   sig->args = (D3D12DDI_INDIRECT_ARGUMENT_DESC *)malloc(
      sig->num_args * sizeof(*sig->args));
   if (!sig->args)
      return E_OUTOFMEMORY;
   memcpy(sig->args, pArgs->pArgumentDescs,
          sig->num_args * sizeof(*sig->args));
   return S_OK;
}

static VOID APIENTRY
aurora_d3d12_DestroyCommandSignature(D3D12DDI_HDEVICE hDevice,
                                     D3D12DDI_HCOMMANDSIGNATURE hSig)
{
   struct aurora_d3d12_device *dev =
      (struct aurora_d3d12_device *)hDevice.pDrvPrivate;
   struct aurora_d3d12_cmd_sig *sig =
      (struct aurora_d3d12_cmd_sig *)hSig.pDrvPrivate;
   if (!sig)
      return;
   AcquireSRWLockExclusive(&sig->dgc_lock);
   if (dev && dev->hk_ready && dev->vkt &&
       dev->vkt->DestroyIndirectCommandsLayoutEXT) {
      for (uint32_t i = 0; i < sig->dgc_cache_count; i++) {
         if (sig->dgc_cache[i].layout) {
            dev->vkt->DestroyIndirectCommandsLayoutEXT(
               dev->vk_device, sig->dgc_cache[i].layout, NULL);
            sig->dgc_cache[i].layout = VK_NULL_HANDLE;
         }
      }
   }
   free(sig->dgc_cache);
   sig->dgc_cache = NULL;
   sig->dgc_cache_count = 0;
   sig->dgc_cache_cap = 0;
   ReleaseSRWLockExclusive(&sig->dgc_lock);
   free(sig->args);
   sig->args = NULL;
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

/* Slots whose signatures are identical in every device table version. */
#define FILL_QUEUE_COMMON(f) do { \
   (f)->pfnDestroyCommandQueue = aurora_d3d12_DestroyCommandQueue; \
   (f)->pfnCalcPrivateFenceSize = aurora_d3d12_CalcPrivateFenceSize; \
   (f)->pfnCreateFence = aurora_d3d12_CreateFence; \
   (f)->pfnDestroyFence = aurora_d3d12_DestroyFence; \
   (f)->pfnCalcPrivateQueryHeapSize = aurora_d3d12_CalcPrivateQueryHeapSize; \
   (f)->pfnCreateQueryHeap = aurora_d3d12_CreateQueryHeap; \
   (f)->pfnDestroyQueryHeap = aurora_d3d12_DestroyQueryHeap; \
   (f)->pfnCalcPrivateCommandSignatureSize = \
      aurora_d3d12_CalcPrivateCommandSignatureSize; \
   (f)->pfnCreateCommandSignature = aurora_d3d12_CreateCommandSignature; \
   (f)->pfnDestroyCommandSignature = aurora_d3d12_DestroyCommandSignature; \
   (f)->pfnGetImplicitPhysicalAdapterMask = \
      aurora_d3d12_GetImplicitPhysicalAdapterMask; \
   (f)->pfnGetPresentPrivateDriverDataSize = \
      aurora_d3d12_GetPresentPrivateDriverDataSize; \
   (f)->pfnQueryNodeMap = aurora_d3d12_QueryNodeMap; \
   (f)->pfnRetrieveShaderComment = aurora_d3d12_RetrieveShaderComment; \
} while (0)

/* DDI 0050 moved queue creation to the _0050 argument block and added
 * scheduling groups; every table from 0054 on carries both. */
#define FILL_QUEUE_0050(f) do { \
   FILL_QUEUE_COMMON(f); \
   (f)->pfnCalcPrivateCommandQueueSize = \
      aurora_d3d12_CalcPrivateCommandQueueSize_0050; \
   (f)->pfnCreateCommandQueue = aurora_d3d12_CreateCommandQueue_0050; \
   (f)->pfnCalcPrivateSchedulingGroupSize = \
      aurora_d3d12_CalcPrivateSchedulingGroupSize_0050; \
   (f)->pfnCreateSchedulingGroup = aurora_d3d12_CreateSchedulingGroup_0050; \
   (f)->pfnDestroySchedulingGroup = aurora_d3d12_DestroySchedulingGroup_0050; \
} while (0)

void
aurora_d3d12_fill_queue_device_funcs_0025(D3D12DDI_DEVICE_FUNCS_CORE_0025 *f)
{
   FILL_QUEUE_COMMON(f);
   f->pfnCalcPrivateCommandQueueSize =
      aurora_d3d12_CalcPrivateCommandQueueSize_0023;
   f->pfnCreateCommandQueue = aurora_d3d12_CreateCommandQueue_0023;
}

void
aurora_d3d12_fill_queue_device_funcs_0040(D3D12DDI_DEVICE_FUNCS_CORE_0040 *f)
{
   FILL_QUEUE_COMMON(f);
   f->pfnCalcPrivateCommandQueueSize =
      aurora_d3d12_CalcPrivateCommandQueueSize_0023;
   f->pfnCreateCommandQueue = aurora_d3d12_CreateCommandQueue_0023;
}

void
aurora_d3d12_fill_queue_device_funcs_0054(D3D12DDI_DEVICE_FUNCS_CORE_0054 *f)
{
   FILL_QUEUE_0050(f);
}

void
aurora_d3d12_fill_queue_device_funcs_0075(D3D12DDI_DEVICE_FUNCS_CORE_0075 *f)
{
   FILL_QUEUE_0050(f);
}

void
aurora_d3d12_fill_queue_device_funcs_0088(D3D12DDI_DEVICE_FUNCS_CORE_0088 *f)
{
   FILL_QUEUE_0050(f);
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

void
aurora_d3d12_fill_video_queue_table(D3D12DDI_COMMAND_QUEUE_FUNCS_VIDEO_0020 *f)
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
aurora_d3d12_fill_dxgi_table(void *pTable, SIZE_T tableSize,
                             uint64_t ddi_version)
{
   if (!pTable || tableSize < sizeof(DXGI_DDI_BASE_FUNCTIONS))
      return E_INVALIDARG;

   aurora_d3d12_log("FillDXGITable size=%zu ddi=0x%llx", (size_t)tableSize,
                    (unsigned long long)ddi_version);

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
