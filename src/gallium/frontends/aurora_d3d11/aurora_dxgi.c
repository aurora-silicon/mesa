/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * Native DXGI 1.0..1.5 DDI callbacks (Present, Present1, MPO, SetDisplayMode,
 * RotateResourceIdentities, Blt/Blt1, ResolveSharedResource, Offer/Reclaim).
 */
#include "aurora_d3d11.h"
#include "aurora_present_order.h"

#include <string.h>

/* =========================================================================
 * Direct-Scanout & Standard Present Submission
 * ========================================================================= */
static HRESULT
submit_present(struct aurora_device *dev, struct aurora_resource *src,
               UINT src_sub, struct aurora_resource *dst, UINT dst_sub,
               DXGI_DDI_PRESENT_FLAGS flags, const RECT *dirty_rects,
               UINT dirty_count, void *dxgi_ctx, const char *tag)
{
   AGX_PERF_SITE_SCOPE(AGX_PERF_SITE_PRESENT);
   static volatile LONG log_count = 0;
   if (!dev || !src)
      return E_INVALIDARG;
   if (!aurora_gate_present_real())
      return DXGI_ERROR_UNSUPPORTED;
   if (unlikely(agx_perfstats_on))
      p_atomic_inc(&aurora_perf_presents);

   InterlockedIncrement(&dev->present_in_flight);
   if (!dev->hKMContext)
      aurora_ensure_present_context(dev);

   /* For windowed Blt-model MSAA backbuffers (DXGI_SWAP_EFFECT_DISCARD with
    * SampleDesc.Count > 1 and dst == NULL), lazily attach a 1x linear
    * shareable WDDM allocation so we can GPU-resolve into it before handing
    * it to pfnPresentCb -> KMD DxgkDdiPresent(Flags.Blt=1). */
   if (flags.Blt && !dst && src->hKMAllocation == 0u &&
       src->sample_count > 1u && src->prsrc) {
      aurora_lock(dev);
      (void)aurora_ensure_blt_resolve_locked(dev, src);
      aurora_unlock(dev);
   }

   D3DKMT_HANDLE src_alloc = src->hKMAllocation;
   D3DKMT_HANDLE dst_alloc = dst ? dst->hKMAllocation : 0u;
   /* For Blt-model MSAA backbuffers with an explicit DWM/primary destination,
    * src has no linear WDDM allocation; the resolved destination surface
    * carries the shareable allocation. */
   if (src_alloc == 0u && flags.Blt && dst_alloc != 0u)
      src_alloc = dst_alloc;
   if (!dev->hKMContext || !dev->pfnPresentCb || src_alloc == 0u) {
      InterlockedDecrement(&dev->present_in_flight);
      aurora_log_err("present(%s): refused ctx=%p cb=%p alloc=%u dst_alloc=%u flags=0x%x", tag,
                     dev->hKMContext, (void *)dev->pfnPresentCb,
                     (unsigned)src->hKMAllocation, (unsigned)dst_alloc,
                     (unsigned)flags.Value);
      return DXGI_ERROR_UNSUPPORTED;
   }

   /* Flush pending GPU commands targeting the presented surface.
    * - Blt-model redirected presents with explicit dst != src: copy/resolve
    *   src into dst on the GPU before flushing.
    * - Blt-model windowed MSAA presents with dst == NULL: resolve src into
    *   src->blt_resolve_prsrc on the GPU before KMD DxgkDdiPresent(Flags.Blt=1)
    *   copies it into the window's DWM redirection surface.
    * - Direct-scanout primaries: flush() synchronously submits DMA with
    *   primary_writes marking the BO gpu_dirty in KMD; KMD's hardware IRQ
    *   retires it before DCP scanout.
    * - Windowed/shared swapchain backbuffers: flush() non-blocking, then queue
    *   a native WDDM 2.0 GPU-to-GPU WaitForSynchronizationObjectFromGpu on
    *   dev->hKMContext against the render queue's monitored fence so dxgkrnl
    *   orders DWM/Present strictly after GPU completion with ZERO CPU stall
    *   (falling back to aurora_flush_and_wait only if the callback fails). */
   uint32_t wait_sync = 0u;
   uint64_t wait_val = 0u;
   bool need_cpu_wait = false;
   aurora_lock(dev);
   if (dev->pctx) {
      if (flags.Blt && !dst && src->blt_resolve_prsrc && src->prsrc) {
         aurora_flush_pending_clears_for_res_locked(dev, src);
         UINT src_level = src_sub % MAX2(src->mip_levels, 1u);
         UINT src_layer = src_sub / MAX2(src->mip_levels, 1u);
         struct pipe_blit_info info;
         memset(&info, 0, sizeof(info));
         info.dst.resource = src->blt_resolve_prsrc;
         info.dst.level = 0u;
         info.dst.format = util_format_linear(src->blt_resolve_prsrc->format);
         info.dst.box.width = (int)src->width;
         info.dst.box.height = (int)src->height;
         info.dst.box.z = 0;
         info.dst.box.depth = 1;
         info.src.resource = src->prsrc;
         info.src.level = src_level;
         info.src.format = util_format_linear(src->prsrc->format);
         info.src.box.width = (int)src->width;
         info.src.box.height = (int)src->height;
         info.src.box.z = (int)src_layer;
         info.src.box.depth = 1;
         info.mask = PIPE_MASK_RGBA;
         info.filter = PIPE_TEX_FILTER_NEAREST;
         dev->pctx->blit(dev->pctx, &info);
         dev->has_unflushed_work = true;
      } else if (flags.Blt && dst && dst != src && src->prsrc && dst->prsrc) {
         aurora_flush_pending_clears_for_res_locked(dev, src);
         aurora_flush_pending_clears_for_res_locked(dev, dst);
         UINT src_level = src_sub % MAX2(src->mip_levels, 1u);
         UINT src_layer = src_sub / MAX2(src->mip_levels, 1u);
         UINT dst_level = dst_sub % MAX2(dst->mip_levels, 1u);
         UINT dst_layer = dst_sub / MAX2(dst->mip_levels, 1u);
         struct pipe_blit_info info;
         memset(&info, 0, sizeof(info));
         info.dst.resource = dst->prsrc;
         info.dst.level = dst_level;
         info.dst.format = util_format_linear(dst->prsrc->format);
         info.dst.box.width = (int)dst->width;
         info.dst.box.height = (int)dst->height;
         info.dst.box.z = (int)dst_layer;
         info.dst.box.depth = 1;
         info.src.resource = src->prsrc;
         info.src.level = src_level;
         info.src.format = util_format_linear(src->prsrc->format);
         info.src.box.width = (int)src->width;
         info.src.box.height = (int)src->height;
         info.src.box.z = (int)src_layer;
         info.src.box.depth = 1;
         info.mask = PIPE_MASK_RGBA;
         info.filter = (src->width == dst->width && src->height == dst->height)
                          ? PIPE_TEX_FILTER_NEAREST
                          : PIPE_TEX_FILTER_LINEAR;
         if (dirty_rects && dirty_count > 0u &&
             src->width == dst->width && src->height == dst->height) {
            for (UINT ri = 0; ri < dirty_count; ++ri) {
               LONG l = CLAMP(dirty_rects[ri].left, 0, (LONG)src->width);
               LONG t = CLAMP(dirty_rects[ri].top, 0, (LONG)src->height);
               LONG r = CLAMP(dirty_rects[ri].right, 0, (LONG)src->width);
               LONG b = CLAMP(dirty_rects[ri].bottom, 0, (LONG)src->height);
               if (r <= l || b <= t)
                  continue;
               info.src.box.x = (int)l;
               info.src.box.y = (int)t;
               info.src.box.width = (int)(r - l);
               info.src.box.height = (int)(b - t);
               info.dst.box.x = (int)l;
               info.dst.box.y = (int)t;
               info.dst.box.width = (int)(r - l);
               info.dst.box.height = (int)(b - t);
               dev->pctx->blit(dev->pctx, &info);
            }
         } else {
            dev->pctx->blit(dev->pctx, &info);
         }
         dev->has_unflushed_work = true;
      }
      aurora_flush_locked(dev, NULL);
      if (agx_context_get_last_submit_fence(dev->pctx, &wait_sync, &wait_val)) {
         if (!dev->kt_callbacks.pfnWaitForSynchronizationObjectFromGpuCb)
            need_cpu_wait = true;
      }
   }
   if (need_cpu_wait) {
      aurora_flush_and_wait(dev);
      wait_sync = 0u;
   }
   /* This present must get its turn before most of the next frame is on the GPU,
    * or two frames end at once for the program: agx_d3dkmt_present_fence().
    * Not in the compositor, whose frames are short and follow the display. The
    * flags do not tell the flip model: its presents come here as blits without a
    * destination, and only Windows knows that nothing will be copied. But its
    * buffers rotate. A real copy or flip takes time in the queue, and the next
    * frame must not wait for that. */
   uint32_t order_sync = 0u;
   uint64_t order_val = 0u;
   const bool flip_model = aurora_present_classify_flip_model(
      flags.Flip, dev->is_dwm, dst != NULL, dst_alloc,
      src->blt_resolve_prsrc != NULL, src->rotates, src_alloc,
      &dev->present_alloc);
   if (wait_sync != 0u && flip_model &&
       dev->kt_callbacks.pfnSignalSynchronizationObjectFromGpuCb &&
       !agx_context_present_fence(dev->pctx, &order_sync, &order_val))
      order_sync = 0u;
   aurora_unlock(dev);

   DXGIDDICB_PRESENT cb;
   memset(&cb, 0, sizeof(cb));
   cb.hSrcAllocation = src_alloc;
   cb.hDstAllocation = dst_alloc;
   cb.pDXGIContext = dxgi_ctx;
   cb.hContext = dev->hKMContext;

   if (dev->locks_init)
      EnterCriticalSection(&dev->km_ctx_lock);
   if (wait_sync != 0u && dev->kt_callbacks.pfnWaitForSynchronizationObjectFromGpuCb) {
      D3DKMT_HANDLE sync_arr[1] = { (D3DKMT_HANDLE)wait_sync };
      UINT64 val_arr[1] = { wait_val };
      D3DDDICB_WAITFORSYNCHRONIZATIONOBJECTFROMGPU wcb;
      memset(&wcb, 0, sizeof(wcb));
      wcb.hContext = dev->hKMContext;
      wcb.ObjectCount = 1u;
      wcb.ObjectHandleArray = sync_arr;
      wcb.MonitoredFenceValueArray = val_arr;
      HRESULT whr = dev->kt_callbacks.pfnWaitForSynchronizationObjectFromGpuCb(
         dev->hRTDevice.handle, &wcb);
      if (FAILED(whr)) {
         if (dev->locks_init)
            LeaveCriticalSection(&dev->km_ctx_lock);
         aurora_lock(dev);
         aurora_flush_and_wait(dev);
         aurora_unlock(dev);
         order_sync = 0u;
         if (dev->locks_init)
            EnterCriticalSection(&dev->km_ctx_lock);
      }
   }
   HRESULT hr = dev->pfnPresentCb(dev->hRTDevice.handle, &cb);
   /* Behind the present, also behind one that failed: Windows leaves this queue
    * at once when the signal releases the drawing. */
   if (order_sync != 0u) {
      const D3DKMT_HANDLE sync_arr[1] = { (D3DKMT_HANDLE)order_sync };
      const UINT64 val_arr[1] = { order_val };
      D3DDDICB_SIGNALSYNCHRONIZATIONOBJECTFROMGPU scb;
      memset(&scb, 0, sizeof(scb));
      scb.hContext = dev->hKMContext;
      scb.ObjectCount = 1u;
      scb.ObjectHandleArray = sync_arr;
      scb.MonitoredFenceValueArray = val_arr;
      HRESULT shr = dev->kt_callbacks.pfnSignalSynchronizationObjectFromGpuCb(
         dev->hRTDevice.handle, &scb);
      if (FAILED(shr)) {
         /* Nobody would ever wake a queue that waits for it. */
         aurora_log_err("present(%s): no signal for the next frame, hr=0x%08lx",
                        tag, (unsigned long)shr);
         order_sync = 0u;
      }
   }
   if (dev->locks_init)
      LeaveCriticalSection(&dev->km_ctx_lock);

   if (order_sync != 0u) {
      aurora_lock(dev);
      if (dev->pctx)
         agx_context_present_signalled(dev->pctx, order_val);
      aurora_unlock(dev);
   }

   InterlockedDecrement(&dev->present_in_flight);
   aurora_perform_amortized_processing(dev);
   LONG n = InterlockedIncrement(&log_count);
   if (FAILED(hr)) {
      aurora_log_err("present(%s) #%ld alloc=%u dst=%u flags=0x%x %ux%u direct=%u hr=0x%08lx", tag,
                     (long)n, (unsigned)src_alloc, (unsigned)dst_alloc,
                     (unsigned)flags.Value, (unsigned)src->width,
                     (unsigned)src->height, src->is_direct_scanout ? 1u : 0u,
                     (unsigned long)hr);
   } else if (n <= 8) {
      aurora_log("present(%s) #%ld alloc=%u dst=%u flags=0x%x %ux%u direct=%u hr=0x%08lx", tag,
                 (long)n, (unsigned)src_alloc, (unsigned)dst_alloc,
                 (unsigned)flags.Value, (unsigned)src->width,
                 (unsigned)src->height, src->is_direct_scanout ? 1u : 0u,
                 (unsigned long)hr);
   }
   return hr;
}

static HRESULT APIENTRY
aurora_DxgiPresent(DXGI_DDI_ARG_PRESENT *args)
{
   AGX_PERF_SITE_SCOPE(AGX_PERF_SITE_PRESENT);
   if (!args)
      return E_INVALIDARG;
   return submit_present((struct aurora_device *)(uintptr_t)args->hDevice,
                         (struct aurora_resource *)(uintptr_t)args->hSurfaceToPresent,
                         args->SrcSubResourceIndex,
                         (struct aurora_resource *)(uintptr_t)args->hDstResource,
                         args->DstSubResourceIndex,
                         args->Flags, NULL, 0u, args->pDXGIContext, "Present");
}

static HRESULT APIENTRY
aurora_DxgiPresent1(DXGI_DDI_ARG_PRESENT1 *args)
{
   AGX_PERF_SITE_SCOPE(AGX_PERF_SITE_PRESENT);
   if (!args || !args->phSurfacesToPresent || args->SurfacesToPresent == 0u)
      return E_INVALIDARG;
   return submit_present(
      (struct aurora_device *)(uintptr_t)args->hDevice,
      (struct aurora_resource *)(uintptr_t)args->phSurfacesToPresent[0].hSurface,
      args->phSurfacesToPresent[0].SubResourceIndex,
      (struct aurora_resource *)(uintptr_t)args->hDstResource,
      args->DstSubResourceIndex,
      args->Flags, args->pDirtyRects, args->DirtyRects,
      args->pDXGIContext, "Present1");
}

static HRESULT APIENTRY
aurora_DxgiGetGammaCaps(DXGI_DDI_ARG_GET_GAMMA_CONTROL_CAPS *args)
{
   if (!args || !args->pGammaCapabilities)
      return E_INVALIDARG;
   memset(args->pGammaCapabilities, 0, sizeof(*args->pGammaCapabilities));
   args->pGammaCapabilities->MinConvertedValue = 0.0f;
   args->pGammaCapabilities->MaxConvertedValue = 1.0f;
   return S_OK;
}

static HRESULT APIENTRY
aurora_DxgiSetDisplayMode(DXGI_DDI_ARG_SETDISPLAYMODE *args)
{
   if (!args)
      return E_INVALIDARG;
   struct aurora_device *dev = (struct aurora_device *)(uintptr_t)args->hDevice;
   struct aurora_resource *res = (struct aurora_resource *)(uintptr_t)args->hResource;
   if (!dev || !res || res->hKMAllocation == 0u ||
       !dev->kt_callbacks.pfnSetDisplayModeCb)
      return DXGI_ERROR_UNSUPPORTED;

   aurora_lock(dev);
   aurora_flush_and_wait(dev);
   aurora_unlock(dev);

   D3DDDICB_SETDISPLAYMODE cb;
   memset(&cb, 0, sizeof(cb));
   cb.hPrimaryAllocation = res->hKMAllocation;
   HRESULT hr = dev->kt_callbacks.pfnSetDisplayModeCb(dev->hRTDevice.handle, &cb);
   aurora_log("SetDisplayMode alloc=%u %ux%u hr=0x%08lx",
              (unsigned)res->hKMAllocation, (unsigned)res->width,
              (unsigned)res->height, (unsigned long)hr);
   return hr;
}

static HRESULT APIENTRY
aurora_DxgiSetResourcePriority(DXGI_DDI_ARG_SETRESOURCEPRIORITY *args)
{
   (void)args;
   return S_OK;
}

static HRESULT APIENTRY
aurora_DxgiQueryResourceResidency(DXGI_DDI_ARG_QUERYRESOURCERESIDENCY *args)
{
   if (!args || !args->pStatus)
      return E_INVALIDARG;
   for (SIZE_T i = 0; i < args->Resources; ++i)
      args->pStatus[i] = DXGI_DDI_RESIDENCY_FULLY_RESIDENT;
   return S_OK;
}

static HRESULT APIENTRY
aurora_DxgiRotateResourceIdentities(DXGI_DDI_ARG_ROTATE_RESOURCE_IDENTITIES *args)
{
   if (!args)
      return E_INVALIDARG;
   struct aurora_device *dev = (struct aurora_device *)(uintptr_t)args->hDevice;
   if (!dev || args->Resources < 2u || !args->pResources)
      return S_OK;

   aurora_lock(dev);
   for (UINT i = 0; i < args->Resources; ++i) {
      struct aurora_resource *r =
         (struct aurora_resource *)(uintptr_t)args->pResources[i];
      if (!r || !r->prsrc) {
         aurora_unlock(dev);
         return E_INVALIDARG;
      }
   }
   for (UINT i = 0; i < args->Resources; ++i) {
      struct aurora_resource *r =
         (struct aurora_resource *)(uintptr_t)args->pResources[i];
      aurora_flush_pending_clears_for_res_locked(dev, r);
      r->rotates = true;
   }

   /* WDDM RotateResourceIdentities rotates the underlying backing storage
    * (Gallium pipe_resource and D3DKMT allocation handles) across driver
    * resources, while leaving hRTResource FIXED to its original DDI wrapper:
    * d3d11.dll rotates each CResource's internal kernel-resource binding in
    * lockstep, so DestroyResource MUST pass that resource's own hRTResource to
    * pfnDeallocateCb. Rotating hRTResource caused DestroyResource on an
    * odd-rotated swapchain (e.g. ResizeBuffers) to deallocate a sibling or
    * already-freed CResource, triggering DXGI_ERROR_DEVICE_RESET (0x887A0007). */
   struct aurora_resource *first =
      (struct aurora_resource *)(uintptr_t)args->pResources[0];
   struct pipe_resource *saved_prsrc = first->prsrc;
   struct pipe_resource *saved_blt_resolve = first->blt_resolve_prsrc;
   struct pipe_resource *saved_yuv_uv = first->yuv_uv_prsrc;
   uint8_t *saved_yuv_cpu = first->yuv_cpu;
   uint32_t saved_yuv_rp = first->yuv_row_pitch;
   uint32_t saved_yuv_sp = first->yuv_slice_pitch;
   bool saved_yuv_mw = first->yuv_mapped_write;
   bool saved_yuv_dirty = first->yuv_gpu_dirty;
   bool saved_yuv_gpu_written = first->yuv_ever_gpu_written;
   uint64_t saved_yuv_gen[AURORA_YUV_MAX_TRACKED_SLICES];
   memcpy(saved_yuv_gen, first->yuv_slice_gpu_gen, sizeof(saved_yuv_gen));
   struct pipe_resource *saved_bc7_prsrc = first->bc7_sample_prsrc;
   bool saved_bc7_res = first->bc7_has_reserved;
   bool saved_bc7_dirty = first->bc7_sample_dirty;
   D3DKMT_HANDLE saved_km_res = first->hKMResource;
   D3DKMT_HANDLE saved_km_alloc = first->hKMAllocation;
   uint64_t saved_alloc_size = first->alloc_size;
   uint32_t saved_row_pitch = first->row_pitch;
   bool saved_primary = first->is_primary;
   bool saved_direct = first->is_direct_scanout;
   bool saved_shared = first->is_shared;
   bool saved_owns_km = first->owns_km_resource;

   for (UINT i = 0; i + 1u < args->Resources; ++i) {
      struct aurora_resource *a =
         (struct aurora_resource *)(uintptr_t)args->pResources[i];
      struct aurora_resource *b =
         (struct aurora_resource *)(uintptr_t)args->pResources[i + 1u];
      a->prsrc = b->prsrc;
      a->blt_resolve_prsrc = b->blt_resolve_prsrc;
      a->yuv_uv_prsrc = b->yuv_uv_prsrc;
      a->yuv_cpu = b->yuv_cpu;
      a->yuv_row_pitch = b->yuv_row_pitch;
      a->yuv_slice_pitch = b->yuv_slice_pitch;
      a->yuv_mapped_write = b->yuv_mapped_write;
      a->yuv_gpu_dirty = b->yuv_gpu_dirty;
      a->yuv_ever_gpu_written = b->yuv_ever_gpu_written;
      memcpy(a->yuv_slice_gpu_gen, b->yuv_slice_gpu_gen,
             sizeof(a->yuv_slice_gpu_gen));
      a->bc7_sample_prsrc = b->bc7_sample_prsrc;
      a->bc7_has_reserved = b->bc7_has_reserved;
      a->bc7_sample_dirty = b->bc7_sample_dirty;
      a->hKMResource = b->hKMResource;
      a->hKMAllocation = b->hKMAllocation;
      a->alloc_size = b->alloc_size;
      a->row_pitch = b->row_pitch;
      a->is_primary = b->is_primary;
      a->is_direct_scanout = b->is_direct_scanout;
      a->is_shared = b->is_shared;
      a->owns_km_resource = b->owns_km_resource;
      a->gen++;
   }

   struct aurora_resource *last =
      (struct aurora_resource *)(uintptr_t)args->pResources[args->Resources - 1u];
   last->prsrc = saved_prsrc;
   last->blt_resolve_prsrc = saved_blt_resolve;
   last->yuv_uv_prsrc = saved_yuv_uv;
   last->yuv_cpu = saved_yuv_cpu;
   last->yuv_row_pitch = saved_yuv_rp;
   last->yuv_slice_pitch = saved_yuv_sp;
   last->yuv_mapped_write = saved_yuv_mw;
   last->yuv_gpu_dirty = saved_yuv_dirty;
   last->yuv_ever_gpu_written = saved_yuv_gpu_written;
   memcpy(last->yuv_slice_gpu_gen, saved_yuv_gen, sizeof(last->yuv_slice_gpu_gen));
   last->bc7_sample_prsrc = saved_bc7_prsrc;
   last->bc7_has_reserved = saved_bc7_res;
   last->bc7_sample_dirty = saved_bc7_dirty;
   last->hKMResource = saved_km_res;
   last->hKMAllocation = saved_km_alloc;
   last->alloc_size = saved_alloc_size;
   last->row_pitch = saved_row_pitch;
   last->is_primary = saved_primary;
   last->is_direct_scanout = saved_direct;
   last->is_shared = saved_shared;
   last->owns_km_resource = saved_owns_km;
   last->gen++;

   /* Mark framebuffer + SRVs + UAVs dirty so views refresh lazily against new prsrc. */
   dev->fb_dirty = true;
   for (unsigned st = 0; st < AURORA_STAGE_COUNT; ++st) {
      dev->srv_dirty[st] = true;
      dev->uav_dirty[st] = true;
   }

   aurora_unlock(dev);
   return S_OK;
}

static HRESULT
dxgi_blt_common(DXGI_DDI_HDEVICE hDevice, DXGI_DDI_HRESOURCE hDst,
                UINT dstSub, UINT dstLeft, UINT dstTop, UINT dstRight,
                UINT dstBottom, DXGI_DDI_HRESOURCE hSrc, UINT srcSub,
                UINT srcLeft, UINT srcTop, UINT srcRight, UINT srcBottom,
                DXGI_DDI_ARG_BLT_FLAGS flags, DXGI_DDI_MODE_ROTATION rotate)
{
   struct aurora_device *dev = (struct aurora_device *)(uintptr_t)hDevice;
   struct aurora_resource *dst = (struct aurora_resource *)(uintptr_t)hDst;
   struct aurora_resource *src = (struct aurora_resource *)(uintptr_t)hSrc;
   if (!dev || !dev->pctx || !dst || !src || !dst->prsrc || !src->prsrc)
      return E_INVALIDARG;
   if (rotate != DXGI_DDI_MODE_ROTATION_IDENTITY)
      return DXGI_ERROR_UNSUPPORTED;
   if (srcRight <= srcLeft || srcBottom <= srcTop ||
       dstRight <= dstLeft || dstBottom <= dstTop)
      return E_INVALIDARG;

   UINT src_level = srcSub % MAX2(src->mip_levels, 1u);
   UINT src_layer = srcSub / MAX2(src->mip_levels, 1u);
   UINT dst_level = dstSub % MAX2(dst->mip_levels, 1u);
   UINT dst_layer = dstSub / MAX2(dst->mip_levels, 1u);

   aurora_lock(dev);
   aurora_flush_pending_clears_for_res_locked(dev, src);
   aurora_flush_pending_clears_for_res_locked(dev, dst);
   bool can_blit =
      dev->screen != NULL &&
      !util_format_is_depth_or_stencil(dst->prsrc->format) &&
      !util_format_is_depth_or_stencil(src->prsrc->format) &&
      !util_format_is_compressed(dst->prsrc->format) &&
      !util_format_is_compressed(src->prsrc->format) &&
      dev->screen->is_format_supported(dev->screen, dst->prsrc->format,
                                       dst->prsrc->target, dst->prsrc->nr_samples,
                                       dst->prsrc->nr_storage_samples,
                                       PIPE_BIND_RENDER_TARGET) &&
      dev->screen->is_format_supported(dev->screen, src->prsrc->format,
                                       src->prsrc->target, src->prsrc->nr_samples,
                                       src->prsrc->nr_storage_samples,
                                       PIPE_BIND_SAMPLER_VIEW);
   if (!can_blit && dst->prsrc->format == src->prsrc->format &&
       dst->prsrc->nr_samples == src->prsrc->nr_samples &&
       (dstRight - dstLeft) == (srcRight - srcLeft) &&
       (dstBottom - dstTop) == (srcBottom - srcTop)) {
      struct pipe_box box = {
         .x = (int)srcLeft, .y = (int)srcTop, .z = (int)src_layer,
         .width = (int)(srcRight - srcLeft),
         .height = (int)(srcBottom - srcTop),
         .depth = 1,
      };
      dev->pctx->resource_copy_region(dev->pctx, dst->prsrc, dst_level,
                                      dstLeft, dstTop, dst_layer,
                                      src->prsrc, src_level, &box);
      dev->has_unflushed_work = true;
   } else if (can_blit) {
      struct pipe_blit_info info;
      memset(&info, 0, sizeof(info));
      info.dst.resource = dst->prsrc;
      info.dst.level = dst_level;
      info.dst.format = dst->prsrc->format;
      info.dst.box.x = (int)dstLeft;
      info.dst.box.y = (int)dstTop;
      info.dst.box.z = (int)dst_layer;
      info.dst.box.width = (int)(dstRight - dstLeft);
      info.dst.box.height = (int)(dstBottom - dstTop);
      info.dst.box.depth = 1;

      info.src.resource = src->prsrc;
      info.src.level = src_level;
      info.src.format = src->prsrc->format;
      info.src.box.x = (int)srcLeft;
      info.src.box.y = (int)srcTop;
      info.src.box.z = (int)src_layer;
      info.src.box.width = (int)(srcRight - srcLeft);
      info.src.box.height = (int)(srcBottom - srcTop);
      info.src.box.depth = 1;

      info.mask = PIPE_MASK_RGBA;
      info.filter = flags.Stretch ? PIPE_TEX_FILTER_LINEAR : PIPE_TEX_FILTER_NEAREST;
      dev->pctx->blit(dev->pctx, &info);
      dev->has_unflushed_work = true;
   }
   if (flags.Present)
      aurora_flush_locked(dev, NULL);
   aurora_unlock(dev);
   if (flags.Present)
      aurora_perform_amortized_processing(dev);
   return S_OK;
}

static HRESULT APIENTRY
aurora_DxgiBlt(DXGI_DDI_ARG_BLT *args)
{
   AGX_PERF_SITE_SCOPE(AGX_PERF_SITE_PRESENT);
   if (!args)
      return E_INVALIDARG;
   struct aurora_resource *src =
      (struct aurora_resource *)(uintptr_t)args->hSrcResource;
   if (!src)
      return E_INVALIDARG;
   return dxgi_blt_common(args->hDevice, args->hDstResource, args->DstSubresource,
                          args->DstLeft, args->DstTop, args->DstRight, args->DstBottom,
                          args->hSrcResource, args->SrcSubresource,
                          0u, 0u, src->width, src->height,
                          args->Flags, args->Rotate);
}

static HRESULT APIENTRY
aurora_DxgiBlt1(DXGI_DDI_ARG_BLT1 *args)
{
   AGX_PERF_SITE_SCOPE(AGX_PERF_SITE_PRESENT);
   if (!args)
      return E_INVALIDARG;
   return dxgi_blt_common(args->hDevice, args->hDstResource, args->DstSubresource,
                          args->DstLeft, args->DstTop, args->DstRight, args->DstBottom,
                          args->hSrcResource, args->SrcSubresource,
                          args->SrcLeft, args->SrcTop, args->SrcRight, args->SrcBottom,
                          args->Flags, args->Rotate);
}

static HRESULT APIENTRY
aurora_DxgiResolveSharedResource(DXGI_DDI_ARG_RESOLVESHAREDRESOURCE *args)
{
   AGX_PERF_SITE_SCOPE(AGX_PERF_SITE_PRESENT);
   if (!args)
      return E_INVALIDARG;
   struct aurora_device *dev = (struct aurora_device *)(uintptr_t)args->hDevice;
   if (!dev)
      return E_INVALIDARG;
   struct aurora_resource *res =
      (struct aurora_resource *)(uintptr_t)args->hResource;
   /* Flush through aurora_flush_locked() so pending clears on the shared
    * resource are emitted, all deferred EVENT/TIMESTAMP queries
    * (dev->pending_event_head) are sealed against the submitted fence, and
    * dev->has_unflushed_work is cleared.
    *
    * On WDDM 2.0/2.1 devices whose Gallium render queue is registered with
    * d3d11.dll (render_hctx != NULL), submitting asynchronously to KMD without
    * a CPU fence_finish wait lets IDXGIKeyedMutex::ReleaseSync / WDDM 2.1
    * ReleaseResource / DComp monitored fences serialize cross-process GPU
    * readers directly on render_hctx without stalling the submitting CPU
    * thread.
    *
    * Fall back to a synchronous GPU wait only when cross-engine/CPU visibility
    * requires it:
    *   - res == NULL (unknown target resource; unconditionally calls
    *     aurora_flush_and_wait() even after an earlier async Flush());
    *   - GDI-compatible surfaces (D3D11_RESOURCE_MISC_GDI_COMPATIBLE = 0x200),
    *     where IDXGISurface1::GetDC() reads the surface on the CPU/win32k path
    *     without queueing a GPU wait on render_hctx;
    *   - Legacy non-WDDM2.0 devices where d3d11.dll has no registered
    *     render_hctx to attach a GPU signal to. */
   aurora_lock(dev);
   if (dev->pctx) {
      if (!res) {
         aurora_flush_and_wait(dev);
      } else {
         aurora_flush_pending_clears_for_res_locked(dev, res);
         if (dev->has_unflushed_work || dev->pending_clear_count > 0u ||
             dev->pending_event_head != NULL) {
            aurora_flush_locked(dev, NULL);
         } else {
            agx_context_flush_deferred(dev->pctx);
         }
         /* Check render_hctx after flushing so the very first submit has
          * already created and registered the Gallium render queue. */
         bool has_render_ctx = aurora_device_has_registered_render_ctx(dev);
         bool is_gdi = (res->misc_flags & 0x200u) != 0u;
         if (!has_render_ctx || is_gdi) {
            if (res->prsrc || res->yuv_uv_prsrc) {
               if (res->prsrc)
                  agx_context_sync_resource(dev->pctx, res->prsrc);
               if (res->yuv_uv_prsrc)
                  agx_context_sync_resource(dev->pctx, res->yuv_uv_prsrc);
            } else {
               aurora_flush_and_wait(dev);
            }
         }
      }
   }
   aurora_unlock(dev);
   return S_OK;
}

static HRESULT APIENTRY
aurora_DxgiOfferResources(DXGI_DDI_ARG_OFFERRESOURCES *args)
{
   (void)args;
   return S_OK;
}

static HRESULT APIENTRY
aurora_DxgiOfferResources1(DXGI_DDI_ARG_OFFERRESOURCES1 *args)
{
   (void)args;
   return S_OK;
}

static HRESULT APIENTRY
aurora_DxgiReclaimResources(DXGI_DDI_ARG_RECLAIMRESOURCES *args)
{
   if (!args)
      return E_INVALIDARG;
   if (args->pDiscarded) {
      for (UINT i = 0; i < args->Resources; ++i)
         args->pDiscarded[i] = FALSE;
   }
   return S_OK;
}

static HRESULT APIENTRY
aurora_DxgiReclaimResources1(DXGI_DDI_ARG_RECLAIMRESOURCES1 *args)
{
   if (!args)
      return E_INVALIDARG;
   if (args->pResults) {
      for (UINT i = 0; i < args->Resources; ++i)
         args->pResults[i] = D3DDDI_RECLAIM_RESULT_OK;
   }
   return S_OK;
}

static HRESULT APIENTRY
aurora_DxgiCheckPresentDurationSupport(
   DXGI_DDI_ARG_CHECKPRESENTDURATIONSUPPORT *args)
{
   if (!args)
      return E_INVALIDARG;
   args->ClosestSmallerDuration = 0u;
   args->ClosestLargerDuration = 0u;
   return S_OK;
}

static HRESULT APIENTRY
aurora_DxgiTrimResidencySet(DXGI_DDI_ARG_TRIMRESIDENCYSET *args)
{
   (void)args;
   return S_OK;
}

/* =========================================================================
 * Multiplane Overlay (MPO)
 *
 * The desktop is the top layer. With a kernel driver that offers it, one video
 * picture lies under it, read and scaled by the display instead of the GPU.
 * ========================================================================= */
#define AURORA_MPO_PLANES 2u

static HRESULT APIENTRY
aurora_DxgiGetMultiplaneOverlayCaps(
   DXGI_DDI_ARG_GETMULTIPLANEOVERLAYCAPS *args)
{
   if (!args || args->VidPnSourceId != 0u)
      return E_INVALIDARG;
   const struct aurora_device *dev =
      (const struct aurora_device *)(uintptr_t)args->hDevice;
   const UINT planes = aurora_video_plane_offered(dev) ? AURORA_MPO_PLANES : 1u;
   memset(&args->MultiplaneOverlayCaps, 0, sizeof(args->MultiplaneOverlayCaps));
   args->MultiplaneOverlayCaps.MaxPlanes = planes;
   /* One group for the desktop, one for the video. */
   args->MultiplaneOverlayCaps.NumCapabilityGroups = planes;
   return S_OK;
}

static HRESULT APIENTRY
aurora_DxgiGetMultiplaneOverlayGroupCaps(
   DXGI_DDI_ARG_GETMULTIPLANEOVERLAYGROUPCAPS *args)
{
   if (!args || args->VidPnSourceId != 0u)
      return E_INVALIDARG;
   const struct aurora_device *dev =
      (const struct aurora_device *)(uintptr_t)args->hDevice;
   if (args->GroupIndex >= (aurora_video_plane_offered(dev) ? 2u : 1u))
      return E_INVALIDARG;
   memset(&args->MultiplaneOverlayGroupCaps, 0,
          sizeof(args->MultiplaneOverlayGroupCaps));
   args->MultiplaneOverlayGroupCaps.NumPlanes = 1u;
   if (args->GroupIndex == 0u) {
      args->MultiplaneOverlayGroupCaps.MaxStretchFactor = 1.0f;
      args->MultiplaneOverlayGroupCaps.MaxShrinkFactor = 1.0f;
      args->MultiplaneOverlayGroupCaps.OverlayCaps =
         DXGI_DDI_MULTIPLANE_OVERLAY_FEATURE_CAPS_RGB;
   } else {
      /* What the kernel driver answers for the same question. Both factors
       * are the size on the screen divided by the size of the video. */
      args->MultiplaneOverlayGroupCaps.MaxStretchFactor = 4.0f;
      args->MultiplaneOverlayGroupCaps.MaxShrinkFactor = 0.5f;
      args->MultiplaneOverlayGroupCaps.OverlayCaps =
         DXGI_DDI_MULTIPLANE_OVERLAY_FEATURE_CAPS_YUV |
         DXGI_DDI_MULTIPLANE_OVERLAY_FEATURE_CAPS_BILINEAR_FILTER;
   }
   return S_OK;
}

/* The colours the display converts itself. Anything else, HDR included, is
 * composed by the GPU. */
static bool
mpo_video_color_supported(D3DDDI_COLOR_SPACE_TYPE color)
{
   switch (color) {
   case D3DDDI_COLOR_SPACE_YCBCR_STUDIO_G22_LEFT_P601:
   case D3DDDI_COLOR_SPACE_YCBCR_FULL_G22_LEFT_P601:
   case D3DDDI_COLOR_SPACE_YCBCR_STUDIO_G22_LEFT_P709:
   case D3DDDI_COLOR_SPACE_YCBCR_FULL_G22_LEFT_P709:
   case D3DDDI_COLOR_SPACE_YCBCR_STUDIO_G24_LEFT_P709:
      return true;
   default:
      return false;
   }
}

static HRESULT APIENTRY
aurora_DxgiCheckMpoColorSpaceSupport(
   DXGI_DDI_ARG_CHECKMULTIPLANEOVERLAYCOLORSPACESUPPORT *args)
{
   if (!args || args->VidPnSourceId != 0u)
      return E_INVALIDARG;
   if (args->Format == DXGI_FORMAT_NV12 || args->Format == DXGI_FORMAT_P010) {
      args->Supported =
         aurora_video_plane_offered(
            (const struct aurora_device *)(uintptr_t)args->hDevice) &&
         mpo_video_color_supported(args->ColorSpace);
      return S_OK;
   }
   args->Supported =
      (args->Format == DXGI_FORMAT_B8G8R8A8_UNORM ||
       args->Format == DXGI_FORMAT_B8G8R8X8_UNORM ||
       args->Format == DXGI_FORMAT_B8G8R8A8_UNORM_SRGB) &&
      args->ColorSpace == D3DDDI_COLOR_SPACE_RGB_FULL_G22_NONE_P709;
   return S_OK;
}

static bool
mpo_rect_matches(const RECT *r, const struct aurora_resource *res)
{
   return r && res && r->left == 0 && r->top == 0 &&
          r->right == (LONG)res->width && r->bottom == (LONG)res->height;
}

/* One layer of a present, whichever version of the call it came with. */
struct mpo_layer {
   UINT index;
   bool enabled;
   struct aurora_resource *res;
   UINT subresource;
   UINT flags;
   DXGI_DDI_MODE_ROTATION rotation;
   DXGI_DDI_MULTIPLANE_OVERLAY_BLEND blend;
   const RECT *src, *dst, *clip;
   bool rgb_color_ok, video_color_ok;
};

static bool
mpo_layer_valid(const struct aurora_device *dev, const struct mpo_layer *l)
{
   const bool video_offered = aurora_video_plane_offered(dev);

   if (l->index >= (video_offered ? AURORA_MPO_PLANES : 1u))
      return false;
   if (!l->enabled)
      return true;
   if (!l->res || !l->res->is_direct_scanout || l->res->hKMAllocation == 0u ||
       l->subresource != 0u || l->flags != 0u ||
       l->rotation != DXGI_DDI_MODE_ROTATION_IDENTITY)
      return false;
   /* The kernel driver has checked, and checks again, where a video goes. */
   if (l->index != 0u)
      return l->res->yuv_uv_prsrc && l->video_color_ok &&
             l->blend == DXGI_DDI_MULTIPLANE_OVERLAY_BLEND_OPAQUE;
   /* Over a video the desktop is see-through where the video shows. */
   return !l->res->yuv_uv_prsrc && l->rgb_color_ok &&
          (l->blend == DXGI_DDI_MULTIPLANE_OVERLAY_BLEND_OPAQUE ||
           (video_offered &&
            l->blend == DXGI_DDI_MULTIPLANE_OVERLAY_BLEND_ALPHABLEND)) &&
          mpo_rect_matches(l->src, l->res) &&
          mpo_rect_matches(l->dst, l->res) && mpo_rect_matches(l->clip, l->res);
}

static HRESULT
submit_mpo(struct aurora_device *dev, const struct mpo_layer *layers,
           UINT count, void *dxgi_ctx)
{
   static volatile LONG mpo_log_count = 0;
   if (!dev)
      return E_INVALIDARG;
   bool enabled = false;
   for (UINT i = 0; i < count; ++i) {
      if (!mpo_layer_valid(dev, &layers[i]))
         return E_INVALIDARG;
      enabled |= layers[i].enabled;
   }
   if (!aurora_gate_present_real())
      return DXGI_ERROR_UNSUPPORTED;

   InterlockedIncrement(&dev->present_in_flight);
   if (!dev->hKMContext)
      aurora_ensure_present_context(dev);
   if (!dev->hKMContext || !dev->pfnPresentMpoCb) {
      InterlockedDecrement(&dev->present_in_flight);
      return DXGI_ERROR_UNSUPPORTED;
   }

   uint32_t wait_sync = 0u;
   uint64_t wait_val = 0u;
   bool need_cpu_wait = false;
   if (enabled) {
      aurora_lock(dev);
      if (dev->pctx) {
         aurora_flush_locked(dev, NULL);
         if (agx_context_get_last_submit_fence(dev->pctx, &wait_sync, &wait_val)) {
            if (!dev->kt_callbacks.pfnWaitForSynchronizationObjectFromGpuCb)
               need_cpu_wait = true;
         }
      }
      if (need_cpu_wait) {
         aurora_flush_and_wait(dev);
         wait_sync = 0u;
      }
      aurora_unlock(dev);
   }

   DXGIDDICB_PRESENT_MULTIPLANE_OVERLAY cb;
   memset(&cb, 0, sizeof(cb));
   cb.pDXGIContext = dxgi_ctx;
   cb.hContext = dev->hKMContext;
   if (enabled) {
      /* An entry for each layer of the call, in its order: a layer that is
       * turned off keeps its place, without an allocation. */
      cb.AllocationInfoCount = count;
      for (UINT i = 0; i < count; ++i) {
         if (!layers[i].enabled)
            continue;
         cb.AllocationInfo[i].PresentAllocation = layers[i].res->hKMAllocation;
         cb.AllocationInfo[i].SubResourceIndex = layers[i].subresource;
      }
   }

   if (dev->locks_init)
      EnterCriticalSection(&dev->km_ctx_lock);
   if (wait_sync != 0u && dev->kt_callbacks.pfnWaitForSynchronizationObjectFromGpuCb) {
      D3DKMT_HANDLE sync_arr[1] = { (D3DKMT_HANDLE)wait_sync };
      UINT64 val_arr[1] = { wait_val };
      D3DDDICB_WAITFORSYNCHRONIZATIONOBJECTFROMGPU wcb;
      memset(&wcb, 0, sizeof(wcb));
      wcb.hContext = dev->hKMContext;
      wcb.ObjectCount = 1u;
      wcb.ObjectHandleArray = sync_arr;
      wcb.MonitoredFenceValueArray = val_arr;
      HRESULT whr = dev->kt_callbacks.pfnWaitForSynchronizationObjectFromGpuCb(
         dev->hRTDevice.handle, &wcb);
      if (FAILED(whr)) {
         if (dev->locks_init)
            LeaveCriticalSection(&dev->km_ctx_lock);
         aurora_lock(dev);
         aurora_flush_and_wait(dev);
         aurora_unlock(dev);
         if (dev->locks_init)
            EnterCriticalSection(&dev->km_ctx_lock);
      }
   }
   HRESULT hr = dev->pfnPresentMpoCb(dev->hRTDevice.handle, &cb);
   if (dev->locks_init)
      LeaveCriticalSection(&dev->km_ctx_lock);

   InterlockedDecrement(&dev->present_in_flight);
   aurora_perform_amortized_processing(dev);
   LONG n = InterlockedIncrement(&mpo_log_count);
   if (n <= 8 || FAILED(hr)) {
      for (UINT i = 0; i < count; ++i) {
         const struct aurora_resource *res =
            layers[i].enabled ? layers[i].res : NULL;
         aurora_log("present(MPO) #%ld layer=%u enabled=%u alloc=%u %ux%u fmt=%u hr=0x%08lx",
                    (long)n, (unsigned)layers[i].index, res ? 1u : 0u,
                    res ? (unsigned)res->hKMAllocation : 0u,
                    res ? (unsigned)res->width : 0u,
                    res ? (unsigned)res->height : 0u,
                    res ? (unsigned)res->dxgi_format : 0u, (unsigned long)hr);
      }
   }
   return hr;
}

static HRESULT APIENTRY
aurora_DxgiPresentMpo(DXGI_DDI_ARG_PRESENTMULTIPLANEOVERLAY *args)
{
   AGX_PERF_SITE_SCOPE(AGX_PERF_SITE_PRESENT);
   if (!args || args->VidPnSourceId != 0u ||
       args->PresentPlaneCount > AURORA_MPO_PLANES ||
       (args->PresentPlaneCount != 0u && !args->pPresentPlanes))
      return E_INVALIDARG;
   struct mpo_layer layers[AURORA_MPO_PLANES];
   for (UINT i = 0; i < args->PresentPlaneCount; ++i) {
      const DXGI_DDI_PRESENT_MULTIPLANE_OVERLAY *pl = &args->pPresentPlanes[i];
      const UINT ycbcr = pl->PlaneAttributes.YCbCrFlags;
      layers[i] = (struct mpo_layer){
         .index = pl->LayerIndex,
         .enabled = pl->Enabled,
         .res = (struct aurora_resource *)(uintptr_t)pl->hResource,
         .subresource = pl->SubResourceIndex,
         .flags = pl->PlaneAttributes.Flags,
         .rotation = pl->PlaneAttributes.Rotation,
         .blend = pl->PlaneAttributes.Blend,
         .src = &pl->PlaneAttributes.SrcRect,
         .dst = &pl->PlaneAttributes.DstRect,
         .clip = &pl->PlaneAttributes.ClipRect,
         .rgb_color_ok = true,
         .video_color_ok =
            (ycbcr & DXGI_DDI_MULTIPLANE_OVERLAY_YCbCr_FLAG_xvYCC) == 0u,
      };
   }
   return submit_mpo((struct aurora_device *)(uintptr_t)args->hDevice, layers,
                     args->PresentPlaneCount, args->pDXGIContext);
}

static HRESULT APIENTRY
aurora_DxgiPresentMpo1(DXGI_DDI_ARG_PRESENTMULTIPLANEOVERLAY1 *args)
{
   AGX_PERF_SITE_SCOPE(AGX_PERF_SITE_PRESENT);
   if (!args || args->VidPnSourceId != 0u ||
       args->PresentPlaneCount > AURORA_MPO_PLANES ||
       (args->PresentPlaneCount != 0u && !args->pPresentPlanes))
      return E_INVALIDARG;
   struct mpo_layer layers[AURORA_MPO_PLANES];
   for (UINT i = 0; i < args->PresentPlaneCount; ++i) {
      const DXGI_DDI_PRESENT_MULTIPLANE_OVERLAY1 *pl = &args->pPresentPlanes[i];
      const D3DDDI_COLOR_SPACE_TYPE color = pl->PlaneAttributes.ColorSpace;
      layers[i] = (struct mpo_layer){
         .index = pl->LayerIndex,
         .enabled = pl->Enabled,
         .res = (struct aurora_resource *)(uintptr_t)pl->hResource,
         .subresource = pl->SubResourceIndex,
         .flags = pl->PlaneAttributes.Flags,
         .rotation = pl->PlaneAttributes.Rotation,
         .blend = pl->PlaneAttributes.Blend,
         .src = &pl->PlaneAttributes.SrcRect,
         .dst = &pl->PlaneAttributes.DstRect,
         .clip = &pl->PlaneAttributes.ClipRect,
         .rgb_color_ok = color == D3DDDI_COLOR_SPACE_RGB_FULL_G22_NONE_P709,
         .video_color_ok = mpo_video_color_supported(color),
      };
   }
   return submit_mpo((struct aurora_device *)(uintptr_t)args->hDevice, layers,
                     args->PresentPlaneCount, args->pDXGIContext);
}

static HRESULT APIENTRY
aurora_DxgiGetMultiplaneOverlayFilterRange(void *p)
{
   (void)p;
   return S_OK;
}

static HRESULT APIENTRY
aurora_DxgiCheckMultiplaneOverlaySupport(DXGI_DDI_ARG_CHECKMULTIPLANEOVERLAYSUPPORT *args)
{
   if (!args)
      return E_INVALIDARG;
   args->Supported = (args->NumPlaneInfo == 1u) ? TRUE : FALSE;
   return S_OK;
}

/* =========================================================================
 * DXGI Table Installation (Base / 1.1 / 1.2 / 1.3 / 1.4 / 1.5)
 * ========================================================================= */
void
aurora_install_dxgi_funcs(struct aurora_device *dev,
                          const D3D10DDIARG_CREATEDEVICE *args)
{
   if (!args || !args->DXGIBaseDDI.pDXGIDDIBaseFunctions)
      return;
   if (dev && args->DXGIBaseDDI.pDXGIBaseCallbacks) {
      dev->pfnPresentCb = args->DXGIBaseDDI.pDXGIBaseCallbacks->pfnPresentCb;
      dev->pfnPresentMpoCb =
         args->DXGIBaseDDI.pDXGIBaseCallbacks->pfnPresentMultiplaneOverlayCb;
   }

   if (IS_DXGI1_5_BASE_FUNCTIONS(args->Interface, args->Version)) {
      DXGI1_5_DDI_BASE_FUNCTIONS *p = args->DXGIBaseDDI.pDXGIDDIBaseFunctions6;
      memset(p, 0, sizeof(*p));
      p->pfnPresent                              = aurora_DxgiPresent;
      p->pfnGetGammaCaps                         = aurora_DxgiGetGammaCaps;
      p->pfnSetDisplayMode                       = aurora_DxgiSetDisplayMode;
      p->pfnSetResourcePriority                  = aurora_DxgiSetResourcePriority;
      p->pfnQueryResourceResidency               = aurora_DxgiQueryResourceResidency;
      p->pfnRotateResourceIdentities             = aurora_DxgiRotateResourceIdentities;
      p->pfnBlt                                  = aurora_DxgiBlt;
      p->pfnResolveSharedResource                = aurora_DxgiResolveSharedResource;
      p->pfnBlt1                                 = aurora_DxgiBlt1;
      p->pfnOfferResources1                      = aurora_DxgiOfferResources1;
      p->pfnReclaimResources                     = aurora_DxgiReclaimResources;
      p->pfnGetMultiplaneOverlayCaps             = aurora_DxgiGetMultiplaneOverlayCaps;
      p->pfnGetMultiplaneOverlayGroupCaps        = aurora_DxgiGetMultiplaneOverlayGroupCaps;
      p->pfnPresentMultiplaneOverlay             = aurora_DxgiPresentMpo;
      p->pfnPresent1                             = aurora_DxgiPresent1;
      p->pfnCheckPresentDurationSupport          = aurora_DxgiCheckPresentDurationSupport;
      p->pfnTrimResidencySet                     = aurora_DxgiTrimResidencySet;
      p->pfnCheckMultiplaneOverlayColorSpaceSupport = aurora_DxgiCheckMpoColorSpaceSupport;
      p->pfnPresentMultiplaneOverlay1            = aurora_DxgiPresentMpo1;
      p->pfnReclaimResources1                    = aurora_DxgiReclaimResources1;
   } else if (IS_DXGI1_4_BASE_FUNCTIONS(args->Interface, args->Version)) {
      DXGI1_4_DDI_BASE_FUNCTIONS *p = args->DXGIBaseDDI.pDXGIDDIBaseFunctions5;
      memset(p, 0, sizeof(*p));
      p->pfnPresent                              = aurora_DxgiPresent;
      p->pfnGetGammaCaps                         = aurora_DxgiGetGammaCaps;
      p->pfnSetDisplayMode                       = aurora_DxgiSetDisplayMode;
      p->pfnSetResourcePriority                  = aurora_DxgiSetResourcePriority;
      p->pfnQueryResourceResidency               = aurora_DxgiQueryResourceResidency;
      p->pfnRotateResourceIdentities             = aurora_DxgiRotateResourceIdentities;
      p->pfnBlt                                  = aurora_DxgiBlt;
      p->pfnResolveSharedResource                = aurora_DxgiResolveSharedResource;
      p->pfnBlt1                                 = aurora_DxgiBlt1;
      p->pfnOfferResources                       = aurora_DxgiOfferResources;
      p->pfnReclaimResources                     = aurora_DxgiReclaimResources;
      p->pfnGetMultiplaneOverlayCaps             = aurora_DxgiGetMultiplaneOverlayCaps;
      p->pfnGetMultiplaneOverlayGroupCaps        = aurora_DxgiGetMultiplaneOverlayGroupCaps;
      p->pfnPresentMultiplaneOverlay             = aurora_DxgiPresentMpo;
      p->pfnPresent1                             = aurora_DxgiPresent1;
      p->pfnCheckPresentDurationSupport          = aurora_DxgiCheckPresentDurationSupport;
      p->pfnTrimResidencySet                     = aurora_DxgiTrimResidencySet;
      p->pfnCheckMultiplaneOverlayColorSpaceSupport = aurora_DxgiCheckMpoColorSpaceSupport;
      p->pfnPresentMultiplaneOverlay1            = aurora_DxgiPresentMpo1;
   } else if (IS_DXGI1_3_BASE_FUNCTIONS(args->Interface, args->Version)) {
      DXGI1_3_DDI_BASE_FUNCTIONS *p = args->DXGIBaseDDI.pDXGIDDIBaseFunctions4;
      memset(p, 0, sizeof(*p));
      p->pfnPresent                  = aurora_DxgiPresent;
      p->pfnGetGammaCaps             = aurora_DxgiGetGammaCaps;
      p->pfnSetDisplayMode           = aurora_DxgiSetDisplayMode;
      p->pfnSetResourcePriority      = aurora_DxgiSetResourcePriority;
      p->pfnQueryResourceResidency   = aurora_DxgiQueryResourceResidency;
      p->pfnRotateResourceIdentities = aurora_DxgiRotateResourceIdentities;
      p->pfnBlt                      = aurora_DxgiBlt;
      p->pfnResolveSharedResource    = aurora_DxgiResolveSharedResource;
      p->pfnBlt1                     = aurora_DxgiBlt1;
      p->pfnOfferResources           = aurora_DxgiOfferResources;
      p->pfnReclaimResources         = aurora_DxgiReclaimResources;
      p->pfnGetMultiplaneOverlayCaps = aurora_DxgiGetMultiplaneOverlayCaps;
      p->pfnGetMultiplaneOverlayGroupCaps = aurora_DxgiGetMultiplaneOverlayGroupCaps;
      p->pfnPresentMultiplaneOverlay = aurora_DxgiPresentMpo;
      p->pfnPresent1                 = aurora_DxgiPresent1;
      p->pfnCheckPresentDurationSupport = aurora_DxgiCheckPresentDurationSupport;
   } else if (IS_DXGI1_2_BASE_FUNCTIONS(args->Interface, args->Version)) {
      DXGI1_2_DDI_BASE_FUNCTIONS *p = args->DXGIBaseDDI.pDXGIDDIBaseFunctions3;
      p->pfnPresent                  = aurora_DxgiPresent;
      p->pfnGetGammaCaps             = aurora_DxgiGetGammaCaps;
      p->pfnSetDisplayMode           = aurora_DxgiSetDisplayMode;
      p->pfnSetResourcePriority      = aurora_DxgiSetResourcePriority;
      p->pfnQueryResourceResidency   = aurora_DxgiQueryResourceResidency;
      p->pfnRotateResourceIdentities = aurora_DxgiRotateResourceIdentities;
      p->pfnBlt                      = aurora_DxgiBlt;
      p->pfnResolveSharedResource    = aurora_DxgiResolveSharedResource;
      p->pfnBlt1                     = aurora_DxgiBlt1;
      p->pfnOfferResources           = aurora_DxgiOfferResources;
      p->pfnReclaimResources         = aurora_DxgiReclaimResources;
      if (IS_DXGI_MULTIPLANE_OVERLAY_FUNCTIONS(args->Interface, args->Version)) {
         p->pfnGetMultiplaneOverlayCaps        = aurora_DxgiGetMultiplaneOverlayCaps;
         p->pfnGetMultiplaneOverlayFilterRange = aurora_DxgiGetMultiplaneOverlayFilterRange;
         p->pfnCheckMultiplaneOverlaySupport   = aurora_DxgiCheckMultiplaneOverlaySupport;
         p->pfnPresentMultiplaneOverlay        = aurora_DxgiPresentMpo;
      }
   } else if (IS_DXGI1_1_BASE_FUNCTIONS(args->Interface, args->Version)) {
      DXGI1_1_DDI_BASE_FUNCTIONS *p = args->DXGIBaseDDI.pDXGIDDIBaseFunctions2;
      memset(p, 0, sizeof(*p));
      p->pfnPresent                  = aurora_DxgiPresent;
      p->pfnGetGammaCaps             = aurora_DxgiGetGammaCaps;
      p->pfnSetDisplayMode           = aurora_DxgiSetDisplayMode;
      p->pfnSetResourcePriority      = aurora_DxgiSetResourcePriority;
      p->pfnQueryResourceResidency   = aurora_DxgiQueryResourceResidency;
      p->pfnRotateResourceIdentities = aurora_DxgiRotateResourceIdentities;
      p->pfnBlt                      = aurora_DxgiBlt;
      p->pfnResolveSharedResource    = aurora_DxgiResolveSharedResource;
   } else {
      DXGI_DDI_BASE_FUNCTIONS *p = args->DXGIBaseDDI.pDXGIDDIBaseFunctions;
      memset(p, 0, sizeof(*p));
      p->pfnPresent                  = aurora_DxgiPresent;
      p->pfnGetGammaCaps             = aurora_DxgiGetGammaCaps;
      p->pfnSetDisplayMode           = aurora_DxgiSetDisplayMode;
      p->pfnSetResourcePriority      = aurora_DxgiSetResourcePriority;
      p->pfnQueryResourceResidency   = aurora_DxgiQueryResourceResidency;
      p->pfnRotateResourceIdentities = aurora_DxgiRotateResourceIdentities;
      p->pfnBlt                      = aurora_DxgiBlt;
   }
}
