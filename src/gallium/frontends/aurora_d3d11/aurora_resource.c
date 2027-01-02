/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * Native D3D11 Resource management directly over Gallium Asahi + D3DKMT
 * (including zero-copy direct-scanout primaries and linear shared surfaces).
 */
#include "aurora_d3d11.h"
#include "aurora_format.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifndef DXGI_DDI_PRIMARY_INDIRECT
#define DXGI_DDI_PRIMARY_INDIRECT 0x8u
#endif

static bool
is_direct_scanout_candidate(const D3D11DDIARG_CREATERESOURCE *args,
                            UINT width, UINT height)
{
   if (!args || !args->pPrimaryDesc)
      return false;
   const DXGI_DDI_PRIMARY_DESC *p = args->pPrimaryDesc;
   /* Indirect display primaries (IddCx) are never scanned out by DCP on this
    * adapter; keep them off the bounded noncached primary scanout pool so
    * external display modes and resolution changes never starve internal
    * panel primaries. */
   if ((p->Flags & DXGI_DDI_PRIMARY_INDIRECT) != 0u)
      return false;
   if ((args->BindFlags & (D3D10_DDI_BIND_PRESENT | D3D10_DDI_BIND_RENDER_TARGET)) !=
          (D3D10_DDI_BIND_PRESENT | D3D10_DDI_BIND_RENDER_TARGET) ||
       args->ResourceDimension != D3D10DDIRESOURCE_TEXTURE2D ||
       args->pInitialDataUP != NULL || args->MipLevels != 1u ||
       args->ArraySize != 1u || args->SampleDesc.Count > 1u ||
       args->Usage != D3D10_DDI_USAGE_DEFAULT ||
       width == 0u || height == 0u ||
       width != p->ModeDesc.Width || height != p->ModeDesc.Height ||
       args->Format != p->ModeDesc.Format ||
       p->VidPnSourceId == D3DDDI_ID_UNINITIALIZED)
      return false;

   return args->Format == DXGI_FORMAT_B8G8R8A8_UNORM ||
          args->Format == DXGI_FORMAT_B8G8R8A8_UNORM_SRGB ||
          args->Format == DXGI_FORMAT_B8G8R8X8_UNORM ||
          args->Format == DXGI_FORMAT_B8G8R8X8_UNORM_SRGB;
}

/* Can the panel read this video picture itself, as a layer under the desktop?
 * Only a flip-model buffer is ever shown that way, and only a kernel driver
 * that says so takes one. */
static bool
is_video_plane_candidate(const struct aurora_device *dev,
                         const D3D11DDIARG_CREATERESOURCE *args)
{
   const DXGI_DDI_PRIMARY_DESC *p = args->pPrimaryDesc;

   return p && aurora_video_plane_offered(dev) &&
          (p->Flags & DXGI_DDI_PRIMARY_INDIRECT) == 0u &&
          p->VidPnSourceId != D3DDDI_ID_UNINITIALIZED &&
          args->ResourceDimension == D3D10DDIRESOURCE_TEXTURE2D &&
          args->MipLevels == 1u && args->ArraySize == 1u &&
          args->SampleDesc.Count <= 1u && args->pInitialDataUP == NULL &&
          args->Usage == D3D10_DDI_USAGE_DEFAULT &&
          (args->Format == DXGI_FORMAT_NV12 ||
           args->Format == DXGI_FORMAT_P010);
}

static HRESULT
allocate_runtime_surface(struct aurora_device *dev,
                         D3D10DDI_HRTRESOURCE hRTResource,
                         uint64_t alloc_size, uint32_t alloc_flags,
                         uint64_t standard_desc, bool is_primary,
                         UINT vidpn_source_id,
                         D3DKMT_HANDLE *out_km_res,
                         D3DKMT_HANDLE *out_km_alloc)
{
   if (!dev || !hRTResource.handle || !dev->kt_callbacks.pfnAllocateCb ||
       !dev->kt_callbacks.pfnDeallocateCb || alloc_size == 0u)
      return E_INVALIDARG;

   struct aurora_agxw_resource_private res_priv;
   memset(&res_priv, 0, sizeof(res_priv));
   res_priv.version = AURORA_AGXW_RESOURCE_PRIVATE_VERSION;
   res_priv.struct_size = sizeof(res_priv);
   res_priv.allocation_count = 1u;

   struct aurora_agxw_alloc_private alloc_priv;
   memset(&alloc_priv, 0, sizeof(alloc_priv));
   alloc_priv.version = AURORA_AGXW_ALLOC_PRIVATE_VERSION;
   alloc_priv.struct_size = sizeof(alloc_priv);
   alloc_priv.size = alloc_size;
   alloc_priv.flags = alloc_flags;
   alloc_priv.align_log2 = AURORA_AGXW_WDDM_LARGE_PAGE_BITS;
   alloc_priv.reserved = standard_desc;

   D3DDDI_ALLOCATIONINFO2 info;
   memset(&info, 0, sizeof(info));
   info.pPrivateDriverData = &alloc_priv;
   info.PrivateDriverDataSize = sizeof(alloc_priv);
   if (is_primary) {
      info.Flags.Primary = 1u;
      info.VidPnSourceId = vidpn_source_id;
   }

   D3DDDICB_ALLOCATE alloc;
   memset(&alloc, 0, sizeof(alloc));
   alloc.pPrivateDriverData = &res_priv;
   alloc.PrivateDriverDataSize = sizeof(res_priv);
   alloc.hResource = hRTResource.handle;
   alloc.NumAllocations = 1u;
   alloc.pAllocationInfo2 = &info;

   HRESULT hr = dev->kt_callbacks.pfnAllocateCb(dev->hRTDevice.handle, &alloc);
   if (unlikely(agx_perfstats_on) && SUCCEEDED(hr)) {
      const unsigned site = agx_perf_site();
      AGX_PERF_INC(runtime_alloc);
      AGX_PERF_INC(kalloc[site][AGX_PERF_KIND_RUNTIME]);
      AGX_PERF_ADD(kalloc_bytes[site][AGX_PERF_KIND_RUNTIME], alloc_size);
      AGX_PERF_INC(kalloc_size[AGX_PERF_KIND_RUNTIME]
                              [agx_perf_size_class(alloc_size)]);
   }
   if (FAILED(hr) || info.hAllocation == 0u) {
      if (SUCCEEDED(hr)) {
         D3DDDICB_DEALLOCATE dealloc;
         memset(&dealloc, 0, sizeof(dealloc));
         dealloc.hResource = hRTResource.handle;
         dev->kt_callbacks.pfnDeallocateCb(dev->hRTDevice.handle, &dealloc);
      }
      return FAILED(hr) ? hr : E_FAIL;
   }
   *out_km_res = alloc.hKMResource;
   *out_km_alloc = info.hAllocation;
   return S_OK;
}

static void
build_pipe_template(const D3D11DDIARG_CREATERESOURCE *args,
                    struct pipe_resource *templ)
{
   memset(templ, 0, sizeof(*templ));
   UINT w = args->pMipInfoList ? args->pMipInfoList[0].TexelWidth : 1u;
   UINT h = args->pMipInfoList ? args->pMipInfoList[0].TexelHeight : 1u;
   UINT d = args->pMipInfoList ? args->pMipInfoList[0].TexelDepth : 1u;
   if (w == 0u) w = 1u;
   if (h == 0u) h = 1u;
   if (d == 0u) d = 1u;

   switch (args->ResourceDimension) {
   case D3D10DDIRESOURCE_BUFFER:
      templ->target = PIPE_BUFFER;
      templ->format = PIPE_FORMAT_R8_UNORM;
      templ->width0 = w;
      templ->height0 = 1;
      templ->depth0 = 1;
      templ->array_size = 1;
      templ->last_level = 0;
      break;
   case D3D10DDIRESOURCE_TEXTURE1D:
      templ->target = (args->ArraySize > 1u) ? PIPE_TEXTURE_1D_ARRAY : PIPE_TEXTURE_1D;
      templ->format = aurora_dxgi_to_pipe_format(args->Format);
      templ->width0 = w;
      templ->height0 = 1;
      templ->depth0 = 1;
      templ->array_size = MAX2(args->ArraySize, 1u);
      templ->last_level = args->MipLevels > 0u ? args->MipLevels - 1u : 0u;
      break;
   case D3D10DDIRESOURCE_TEXTURE2D:
      if (args->MiscFlags & 0x4u /* D3D11_RESOURCE_MISC_TEXTURECUBE */) {
         templ->target = (args->ArraySize > 6u) ? PIPE_TEXTURE_CUBE_ARRAY : PIPE_TEXTURE_CUBE;
         templ->array_size = MAX2(args->ArraySize, 6u);
      } else {
         templ->target = (args->ArraySize > 1u) ? PIPE_TEXTURE_2D_ARRAY : PIPE_TEXTURE_2D;
         templ->array_size = MAX2(args->ArraySize, 1u);
      }
      templ->format = aurora_dxgi_to_pipe_format(args->Format);
      templ->width0 = w;
      templ->height0 = h;
      templ->depth0 = 1;
      templ->last_level = args->MipLevels > 0u ? args->MipLevels - 1u : 0u;
      templ->nr_samples = args->SampleDesc.Count > 1u ? args->SampleDesc.Count : 0u;
      templ->nr_storage_samples = templ->nr_samples;
      break;
   case D3D10DDIRESOURCE_TEXTURECUBE:
      templ->target = (args->ArraySize > 6u) ? PIPE_TEXTURE_CUBE_ARRAY : PIPE_TEXTURE_CUBE;
      templ->format = aurora_dxgi_to_pipe_format(args->Format);
      templ->width0 = w;
      templ->height0 = h;
      templ->depth0 = 1;
      templ->array_size = MAX2(args->ArraySize, 6u);
      templ->last_level = args->MipLevels > 0u ? args->MipLevels - 1u : 0u;
      break;
   case D3D10DDIRESOURCE_TEXTURE3D:
      templ->target = PIPE_TEXTURE_3D;
      templ->format = aurora_dxgi_to_pipe_format(args->Format);
      templ->width0 = w;
      templ->height0 = h;
      templ->depth0 = d;
      templ->array_size = 1;
      templ->last_level = args->MipLevels > 0u ? args->MipLevels - 1u : 0u;
      break;
   default:
      templ->target = PIPE_BUFFER;
      templ->format = PIPE_FORMAT_R8_UNORM;
      templ->width0 = w;
      templ->height0 = 1;
      templ->depth0 = 1;
      templ->array_size = 1;
      break;
   }

   /* Depth/stencil typeless parent needs depth format when BIND_DEPTH_STENCIL is set. */
   bool is_ds = (args->BindFlags & D3D10_DDI_BIND_DEPTH_STENCIL) != 0u ||
                util_format_is_depth_or_stencil(templ->format);
   if (args->BindFlags & D3D10_DDI_BIND_DEPTH_STENCIL) {
      templ->format = aurora_dxgi_to_pipe_format_dsv(args->Format);
      templ->bind |= PIPE_BIND_DEPTH_STENCIL;
   } else if (is_ds) {
      /* Keep staging/non-DSV depth textures twiddled so AGX ZLS blit/copy
       * paths never see a linear depth resource. */
      templ->bind |= PIPE_BIND_DEPTH_STENCIL;
   }
   if (is_ds) {
      /* Force AGX_BO_WRITEBACK on depth/stencil BOs so Windows KMD shadow-IO
       * tracking always flushes GPU writes back to CPU-visible pages. */
      templ->flags |= PIPE_RESOURCE_FLAG_MAP_COHERENT;
   }
   if (args->BindFlags & D3D10_DDI_BIND_RENDER_TARGET)
      templ->bind |= PIPE_BIND_RENDER_TARGET;
   if (args->BindFlags & D3D10_DDI_BIND_SHADER_RESOURCE)
      templ->bind |= PIPE_BIND_SAMPLER_VIEW;
   if (args->BindFlags & D3D11_DDI_BIND_UNORDERED_ACCESS)
      templ->bind |= PIPE_BIND_SHADER_IMAGE | PIPE_BIND_SHADER_BUFFER;
   if (args->BindFlags & D3D10_DDI_BIND_VERTEX_BUFFER)
      templ->bind |= PIPE_BIND_VERTEX_BUFFER;
   if (args->BindFlags & D3D10_DDI_BIND_INDEX_BUFFER)
      templ->bind |= PIPE_BIND_INDEX_BUFFER;
   if (args->BindFlags & D3D10_DDI_BIND_CONSTANT_BUFFER)
      templ->bind |= PIPE_BIND_CONSTANT_BUFFER;
   if (args->BindFlags & D3D10_DDI_BIND_STREAM_OUTPUT)
      templ->bind |= PIPE_BIND_STREAM_OUTPUT;
   /* Asahi cannot lay out multisampled or mipmapped surfaces linearly, and
    * agx_twiddled_allowed() refuses PIPE_BIND_DISPLAY_TARGET. Only single-mip
    * 1x presentable textures can be direct display targets; MSAA swapchain
    * backbuffers are resolved via GPU blit during Present/Blt. */
   if ((args->BindFlags & D3D10_DDI_BIND_PRESENT) &&
       templ->nr_samples <= 1u && templ->last_level == 0u)
      templ->bind |= PIPE_BIND_SCANOUT | PIPE_BIND_DISPLAY_TARGET;

   /* Asahi only allows PIPE_BIND_LINEAR on single-mip, single-slice, 1x,
    * non-depth, non-compressed, non-image 2D textures. Setting it on mipmapped,
    * array, cube, 3D, compressed, or depth resources causes agx_resource_create
    * to fail with NULL (E_OUTOFMEMORY). */
   bool can_be_linear_2d =
      templ->target == PIPE_TEXTURE_2D &&
      templ->last_level == 0u &&
      templ->array_size == 1u &&
      templ->depth0 == 1u &&
      templ->nr_samples <= 1u &&
      templ->format != PIPE_FORMAT_NONE &&
      !is_ds &&
      !util_format_is_compressed(templ->format) &&
      !(templ->bind & (PIPE_BIND_DEPTH_STENCIL | PIPE_BIND_SHADER_IMAGE));

   /* D3D11_RESOURCE_MISC_GDI_COMPATIBLE (0x200): keep linear so IDXGISurface1::GetDC()
    * / Map(READWRITE) maps directly without per-frame staging texture alloc + GPU blit
    * or CPU ail_detile/ail_tile (critical for Notepad RichEdit / D2D GDI interop). */
   if ((args->MiscFlags & 0x200u) != 0u && can_be_linear_2d) {
      templ->bind |= PIPE_BIND_LINEAR;
   }

   if (args->Usage == D3D10_DDI_USAGE_STAGING) {
      templ->usage = PIPE_USAGE_STAGING;
      /* Do NOT force PIPE_BIND_LINEAR unconditionally: agx_select_best_modifier()
       * automatically selects LINEAR whenever legal for PIPE_USAGE_STAGING and
       * cleanly falls back to twiddled for mipmapped/array/cube/3D/BC/depth. */
      if (can_be_linear_2d) {
         /* Allow GPU-side blit into/from 2D staging textures when copying
          * from non-CPU-visible shared or direct-scanout allocations. */
         templ->bind |= PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW;
      }
   } else if (args->Usage == D3D10_DDI_USAGE_DYNAMIC) {
      templ->usage = PIPE_USAGE_STREAM;
      /* Keep CPU-written dynamic 2D textures (DWrite/D2D glyph & UI atlases)
       * linear so Map(WRITE_DISCARD) writes directly to a shadowed BO without
       * allocating a heap staging buffer + running CPU ail_tile() on Unmap. */
      if (can_be_linear_2d &&
          !(args->BindFlags & (D3D10_DDI_BIND_RENDER_TARGET | D3D10_DDI_BIND_DEPTH_STENCIL))) {
         templ->bind |= PIPE_BIND_LINEAR;
      }
   } else if (args->Usage == D3D10_DDI_USAGE_IMMUTABLE) {
      templ->usage = PIPE_USAGE_IMMUTABLE;
   } else {
      templ->usage = PIPE_USAGE_DEFAULT;
   }
}

void
aurora_mark_cb_dirty_locked(struct aurora_device *dev, struct aurora_resource *r)
{
   r->cb_ver++;
   for (unsigned st = 0; st < AURORA_STAGE_COUNT; ++st) {
      for (unsigned s = 0; s < AURORA_MAX_CBS; ++s) {
         if (dev->cb_res[st][s] == r) {
            dev->cb_dirty[st] = true;
            break;
         }
      }
   }
}

static bool
is_cpu_shadowed_cb(const struct aurora_resource *r, bool is_shared,
                   bool is_primary)
{
   if (r->dim == D3D10DDIRESOURCE_BUFFER &&
       (r->bind_flags & D3D11_DDI_BIND_DECODER) != 0u &&
       !is_shared && !is_primary && r->width > 0u) {
      return true;
   }
   return r->dim == D3D10DDIRESOURCE_BUFFER &&
          r->bind_flags == D3D10_DDI_BIND_CONSTANT_BUFFER &&
          r->misc_flags == 0u &&
          !is_shared && !is_primary &&
          r->usage != D3D10_DDI_USAGE_STAGING &&
          r->width > 0u && r->width <= 65536u;
}

static void
copy_yuv_slice(uint8_t *dst_base, uint32_t dst_pitch, uint32_t dst_h,
               const uint8_t *src_base, uint32_t src_pitch, uint32_t src_h,
               uint32_t copy_w_px, uint32_t copy_h_px, uint32_t bpp,
               uint32_t dst_x, uint32_t dst_y, uint32_t src_x, uint32_t src_y)
{
   const uint32_t row_bytes = copy_w_px * bpp;
   for (uint32_t y = 0; y < copy_h_px; ++y) {
      memcpy(dst_base + (size_t)(dst_y + y) * dst_pitch + dst_x * bpp,
             src_base + (size_t)(src_y + y) * src_pitch + src_x * bpp,
             row_bytes);
   }
   const uint8_t *src_uv = src_base + (size_t)src_h * src_pitch;
   uint8_t *dst_uv = dst_base + (size_t)dst_h * dst_pitch;
   const uint32_t uv_copy_h = (copy_h_px + 1u) / 2u;
   const uint32_t dst_uv_y = dst_y / 2u;
   const uint32_t src_uv_y = src_y / 2u;
   const uint32_t uv_x_dst = (dst_x & ~1u) * bpp;
   const uint32_t uv_x_src = (src_x & ~1u) * bpp;
   const uint32_t uv_row_bytes = ((copy_w_px + 1u) & ~1u) * bpp;
   for (uint32_t y = 0; y < uv_copy_h; ++y) {
      memcpy(dst_uv + (size_t)(dst_uv_y + y) * dst_pitch + uv_x_dst,
             src_uv + (size_t)(src_uv_y + y) * src_pitch + uv_x_src,
             uv_row_bytes);
   }
}

bool
aurora_yuv_ensure_cpu_locked(struct aurora_resource *r)
{
   if (!r || !aurora_is_planar_yuv_format(r->dxgi_format))
      return false;
   if (r->yuv_cpu)
      return true;
   size_t total = (size_t)r->yuv_slice_pitch * (size_t)MAX2(r->array_size, 1u);
   if (total == 0u)
      return false;
   r->yuv_cpu = (uint8_t *)calloc(1, total);
   return r->yuv_cpu != NULL;
}

static void
yuv_upload_plane_locked(struct aurora_device *dev, struct pipe_resource *plane,
                        UINT slice, unsigned map_flags,
                        const uint8_t *src, uint32_t src_pitch,
                        uint32_t dst_x, uint32_t dst_y,
                        uint32_t copy_w, uint32_t copy_h,
                        uint32_t elem_bytes, bool prefer_direct_map)
{
   struct pipe_box box = {
      .x = (int)dst_x, .y = (int)dst_y, .z = (int)slice,
      .width = (int)copy_w, .height = (int)copy_h, .depth = 1,
   };

   if (prefer_direct_map ||
       (map_flags & (PIPE_MAP_UNSYNCHRONIZED | PIPE_MAP_DISCARD_WHOLE_RESOURCE))) {
      struct pipe_transfer *xfer = NULL;
      uint8_t *dst = (uint8_t *)dev->pctx->texture_map(
         dev->pctx, plane, 0, map_flags, &box, &xfer);
      if (dst && xfer) {
         size_t row_bytes = (size_t)copy_w * (size_t)elem_bytes;
         if (dst_x == 0u && copy_w == plane->width0 &&
             src_pitch == xfer->stride) {
            size_t total =
               (size_t)xfer->stride * (size_t)(copy_h - 1u) + row_bytes;
            memcpy(dst, src, total);
         } else {
            for (uint32_t y = 0; y < copy_h; ++y) {
               memcpy(dst + (size_t)y * xfer->stride,
                      src + (size_t)y * src_pitch, row_bytes);
            }
         }
         dev->pctx->texture_unmap(dev->pctx, xfer);
         return;
      }
   }

   dev->pctx->texture_subdata(dev->pctx, plane, 0, map_flags,
                              &box, src, src_pitch, 0u);
}

void
aurora_yuv_upload_planes_locked(struct aurora_device *dev,
                                struct aurora_resource *r, UINT slice,
                                const uint8_t *src_y, uint32_t src_y_pitch,
                                const uint8_t *src_uv, uint32_t src_uv_pitch,
                                uint32_t dst_x, uint32_t dst_y,
                                uint32_t copy_w, uint32_t copy_h)
{
   if (!dev || !dev->pctx || !r || !r->prsrc || !r->yuv_uv_prsrc)
      return;
   if (slice >= MAX2(r->array_size, 1u))
      return;
   if (dst_x >= r->width || dst_y >= r->height)
      return;
   uint32_t cw = MIN2(copy_w, r->width - dst_x);
   uint32_t ch = MIN2(copy_h, r->height - dst_y);
   if (cw == 0u || ch == 0u)
      return;

   bool flushed_clear = aurora_flush_pending_clears_for_res_locked(dev, r);

   uint32_t bpp = (r->dxgi_format == DXGI_FORMAT_P010) ? 2u : 1u;
   bool is_linear_private =
      !r->is_shared && r->mip_levels <= 1u &&
      !(r->bind_flags & D3D11_DDI_BIND_UNORDERED_ACCESS) &&
      (r->array_size <= 1u ||
       (r->yuv_uv_prsrc->height0 >= 2u && r->yuv_uv_prsrc->width0 >= 32u));

   unsigned map_flags = PIPE_MAP_WRITE;
   if (!r->is_shared && r->array_size <= 1u &&
       dst_x == 0u && dst_y == 0u && cw >= r->width && ch >= r->height) {
      map_flags |= PIPE_MAP_DISCARD_WHOLE_RESOURCE;
   } else if (r->array_size > 1u && is_linear_private &&
              !flushed_clear && !r->yuv_ever_gpu_written &&
              slice < AURORA_YUV_MAX_TRACKED_SLICES) {
      if (r->yuv_slice_gpu_gen[slice] > dev->completed_submit_seq)
         aurora_poll_completed_submits_locked(dev);
      if (r->yuv_slice_gpu_gen[slice] <= dev->completed_submit_seq)
         map_flags |= PIPE_MAP_UNSYNCHRONIZED;
   }

   if (src_y && src_y_pitch > 0u) {
      yuv_upload_plane_locked(dev, r->prsrc, slice, map_flags,
                              src_y, src_y_pitch, dst_x, dst_y, cw, ch,
                              bpp, is_linear_private);
   }

   if (src_uv && src_uv_pitch > 0u) {
      uint32_t uv_x = dst_x / 2u;
      uint32_t uv_y = dst_y / 2u;
      uint32_t uv_max_w = r->yuv_uv_prsrc->width0;
      uint32_t uv_max_h = r->yuv_uv_prsrc->height0;
      if (uv_x < uv_max_w && uv_y < uv_max_h) {
         uint32_t uv_w = MIN2(MAX2((cw + 1u) / 2u, 1u), uv_max_w - uv_x);
         uint32_t uv_h = MIN2(MAX2((ch + 1u) / 2u, 1u), uv_max_h - uv_y);
         yuv_upload_plane_locked(dev, r->yuv_uv_prsrc, slice, map_flags,
                                 src_uv, src_uv_pitch, uv_x, uv_y, uv_w, uv_h,
                                 bpp * 2u, is_linear_private);
      }
   }

   if (!(map_flags & PIPE_MAP_UNSYNCHRONIZED)) {
      dev->has_unflushed_work = true;
      /* A non-unsync upload to a busy Texture2DArray slice may have queued an
       * async GPU staging blit touching this slice; stamp its generation so a
       * follow-up upload cannot race that staging blit. */
      if (r->array_size > 1u)
         aurora_yuv_mark_slice_gpu_use_locked(dev, r, slice, 1u);
   }
}

static void
yuv_read_gpu_region_to_buf_locked(struct aurora_device *dev,
                                  struct aurora_resource *src, UINT src_slice,
                                  uint8_t *dst_base, uint32_t dst_pitch,
                                  uint32_t dst_h, uint32_t dst_x, uint32_t dst_y,
                                  uint32_t src_x, uint32_t src_y,
                                  uint32_t copy_w, uint32_t copy_h)
{
   if (!dev || !dev->pctx || !src || !src->prsrc || !src->yuv_uv_prsrc || !dst_base)
      return;
   if (src_slice >= MAX2(src->array_size, 1u) ||
       src_x >= src->width || src_y >= src->height)
      return;
   uint32_t cw = MIN2(copy_w, src->width - src_x);
   uint32_t ch = MIN2(copy_h, src->height - src_y);
   if (cw == 0u || ch == 0u)
      return;

   aurora_flush_pending_clears_for_res_locked(dev, src);
   if (dev->yuv_has_unflushed_use && dev->has_unflushed_work)
      aurora_flush_locked(dev, NULL);
   uint32_t bpp = (src->dxgi_format == DXGI_FORMAT_P010) ? 2u : 1u;

   struct pipe_box ybox = {
      .x = (int)src_x, .y = (int)src_y, .z = (int)src_slice,
      .width = (int)cw, .height = (int)ch, .depth = 1,
   };
   struct pipe_transfer *yxfer = NULL;
   const uint8_t *yptr = (const uint8_t *)dev->pctx->texture_map(
      dev->pctx, src->prsrc, 0, PIPE_MAP_READ, &ybox, &yxfer);
   if (yptr && yxfer) {
      uint32_t row_bytes = cw * bpp;
      for (uint32_t y = 0; y < ch; ++y) {
         memcpy(dst_base + (size_t)(dst_y + y) * dst_pitch + (size_t)dst_x * bpp,
                yptr + (size_t)y * yxfer->stride, row_bytes);
      }
      dev->pctx->texture_unmap(dev->pctx, yxfer);
   }

   uint32_t src_uv_x = src_x / 2u;
   uint32_t src_uv_y = src_y / 2u;
   uint32_t uv_max_w = src->yuv_uv_prsrc->width0;
   uint32_t uv_max_h = src->yuv_uv_prsrc->height0;
   if (src_uv_x < uv_max_w && src_uv_y < uv_max_h) {
      uint32_t uv_w = MIN2(MAX2((cw + 1u) / 2u, 1u), uv_max_w - src_uv_x);
      uint32_t uv_h = MIN2(MAX2((ch + 1u) / 2u, 1u), uv_max_h - src_uv_y);
      struct pipe_box uvbox = {
         .x = (int)src_uv_x, .y = (int)src_uv_y, .z = (int)src_slice,
         .width = (int)uv_w, .height = (int)uv_h, .depth = 1,
      };
      struct pipe_transfer *uvxfer = NULL;
      const uint8_t *uvptr = (const uint8_t *)dev->pctx->texture_map(
         dev->pctx, src->yuv_uv_prsrc, 0, PIPE_MAP_READ, &uvbox, &uvxfer);
      if (uvptr && uvxfer) {
         uint8_t *dst_uv = dst_base + (size_t)dst_h * dst_pitch;
         uint32_t dst_uv_y = dst_y / 2u;
         uint32_t dst_uv_x_bytes = (dst_x & ~1u) * bpp;
         uint32_t uv_row_bytes = uv_w * 2u * bpp;
         if (dst_uv_x_bytes < dst_pitch) {
            uv_row_bytes = MIN2(uv_row_bytes, dst_pitch - dst_uv_x_bytes);
            for (uint32_t y = 0; y < uv_h; ++y) {
               memcpy(dst_uv + (size_t)(dst_uv_y + y) * dst_pitch + dst_uv_x_bytes,
                      uvptr + (size_t)y * uvxfer->stride, uv_row_bytes);
            }
         }
         dev->pctx->texture_unmap(dev->pctx, uvxfer);
      }
   }
}

void
aurora_yuv_sync_gpu_to_cpu_locked(struct aurora_device *dev,
                                  struct aurora_resource *r)
{
   if (!dev || !dev->pctx || !r || !r->prsrc || !r->yuv_uv_prsrc)
      return;
   if (!r->yuv_gpu_dirty && r->yuv_cpu)
      return;
   if (!aurora_yuv_ensure_cpu_locked(r))
      return;
   UINT slices = MAX2(r->array_size, 1u);
   for (UINT s = 0; s < slices; ++s) {
      yuv_read_gpu_region_to_buf_locked(
         dev, r, s,
         r->yuv_cpu + (size_t)s * r->yuv_slice_pitch,
         r->yuv_row_pitch, r->height,
         0u, 0u, 0u, 0u, r->width, r->height);
   }
   r->yuv_gpu_dirty = false;
}

/* DXGI D24_UNORM_S8_UINT-family textures are backed by
 * PIPE_FORMAT_Z32_FLOAT_S8X24_UINT (see aurora_format.c). Gallium's CPU view
 * of that format is 8 bytes/texel (float depth, then stencil in the low byte
 * of the second dword); D3D11 callers expect 4 bytes/texel with 24-bit unorm
 * depth in bits 0-23 and stencil in bits 24-31. Only CPU-visible paths
 * (Map/Unmap, initial data, UpdateSubresource) repack; GPU state and copies
 * are unchanged. */
static bool
aurora_res_is_d24s8_on_z32s8(const struct aurora_resource *r)
{
   if (!r || !r->prsrc || r->dim == D3D10DDIRESOURCE_BUFFER ||
       r->prsrc->format != PIPE_FORMAT_Z32_FLOAT_S8X24_UINT)
      return false;
   switch (r->dxgi_format) {
   case DXGI_FORMAT_R24G8_TYPELESS:
   case DXGI_FORMAT_D24_UNORM_S8_UINT:
   case DXGI_FORMAT_R24_UNORM_X8_TYPELESS:
   case DXGI_FORMAT_X24_TYPELESS_G8_UINT:
      return true;
   default:
      return false;
   }
}

static inline uint32_t
aurora_float_to_unorm24(float z)
{
   if (!(z > 0.0f)) /* also NaN */
      return 0u;
   if (z >= 1.0f)
      return 0xffffffu;
   return (uint32_t)((double)z * 16777215.0 + 0.5);
}

static void
aurora_z32s8_to_d24s8(uint8_t *dst, size_t dst_stride,
                      const uint8_t *src, size_t src_stride,
                      unsigned width, unsigned height)
{
   for (unsigned y = 0; y < height; ++y) {
      const uint8_t *s = src + (size_t)y * src_stride;
      uint8_t *d = dst + (size_t)y * dst_stride;
      for (unsigned x = 0; x < width; ++x) {
         float z;
         uint32_t st, v;
         memcpy(&z, s + (size_t)x * 8u, 4u);
         memcpy(&st, s + (size_t)x * 8u + 4u, 4u);
         v = aurora_float_to_unorm24(z) | ((st & 0xffu) << 24);
         memcpy(d + (size_t)x * 4u, &v, 4u);
      }
   }
}

static void
aurora_d24s8_to_z32s8(uint8_t *dst, size_t dst_stride,
                      const uint8_t *src, size_t src_stride,
                      unsigned width, unsigned height)
{
   for (unsigned y = 0; y < height; ++y) {
      const uint8_t *s = src + (size_t)y * src_stride;
      uint8_t *d = dst + (size_t)y * dst_stride;
      for (unsigned x = 0; x < width; ++x) {
         uint32_t v, st;
         float z;
         memcpy(&v, s + (size_t)x * 4u, 4u);
         z = (float)((double)(v & 0xffffffu) / 16777215.0);
         st = v >> 24;
         memcpy(d + (size_t)x * 8u, &z, 4u);
         memcpy(d + (size_t)x * 8u + 4u, &st, 4u);
      }
   }
}

/* texture_subdata for caller data in the D3D D24S8 layout. */
static void
aurora_d24s8_texture_subdata(struct pipe_context *pctx,
                             struct pipe_resource *prsrc, unsigned level,
                             unsigned usage, const struct pipe_box *box,
                             const void *data, size_t stride,
                             size_t layer_stride)
{
   if (box->width <= 0 || box->height <= 0 || box->depth <= 0)
      return;
   size_t dst_stride = (size_t)box->width * 8u;
   size_t dst_layer = dst_stride * (size_t)box->height;
   uint8_t *tmp = (uint8_t *)malloc(dst_layer * (size_t)box->depth);
   if (!tmp)
      return;
   for (int z = 0; z < box->depth; ++z) {
      aurora_d24s8_to_z32s8(tmp + (size_t)z * dst_layer, dst_stride,
                            (const uint8_t *)data + (size_t)z * layer_stride,
                            stride, (unsigned)box->width,
                            (unsigned)box->height);
   }
   pctx->texture_subdata(pctx, prsrc, level, usage, box, tmp,
                         (unsigned)dst_stride, dst_layer);
   free(tmp);
}

static inline bool
aurora_is_bc7_pipe_format(enum pipe_format pf)
{
   return pf == PIPE_FORMAT_BPTC_RGBA_UNORM || pf == PIPE_FORMAT_BPTC_SRGBA;
}

static bool
aurora_bc7_data_has_reserved(const void *data, const struct pipe_box *box,
                             unsigned stride, uintptr_t layer_stride)
{
   if (!data || box->width <= 0 || box->height <= 0 || box->depth <= 0)
      return false;
   const unsigned bw = DIV_ROUND_UP((unsigned)box->width, 4u);
   const unsigned bh = DIV_ROUND_UP((unsigned)box->height, 4u);
   const unsigned bd = (unsigned)box->depth;
   const uint8_t *src = (const uint8_t *)data;
   for (unsigned z = 0; z < bd; ++z) {
      for (unsigned y = 0; y < bh; ++y) {
         const uint8_t *row =
            src + (size_t)z * layer_stride + (size_t)y * stride;
         for (unsigned x = 0; x < bw; ++x) {
            if (row[(size_t)x * 16u] == 0u)
               return true;
         }
      }
   }
   return false;
}

static void
aurora_mark_bc7_srv_dirty_locked(struct aurora_device *dev,
                                 struct aurora_resource *r)
{
   r->bc7_sample_dirty = true;
   for (unsigned st = 0; st < AURORA_STAGE_COUNT; ++st) {
      UINT lim = MIN2(dev->max_srv_slot[st], AURORA_MAX_SRVS);
      for (UINT i = 0; i < lim; ++i) {
         if (dev->srvs[st][i] && dev->srvs[st][i]->res == r) {
            dev->srv_dirty[st] = true;
            break;
         }
      }
   }
}

void
aurora_sync_bc7_sample_locked(struct aurora_device *dev,
                              struct aurora_resource *r)
{
   if (!dev || !dev->pctx || !dev->screen || !r || !r->prsrc ||
       !aurora_is_bc7_pipe_format(r->prsrc->format)) {
      if (r)
         r->bc7_sample_dirty = false;
      return;
   }

   if (!r->bc7_sample_prsrc) {
      struct pipe_resource templ = *r->prsrc;
      templ.bind = PIPE_BIND_SAMPLER_VIEW;
      templ.usage = PIPE_USAGE_DEFAULT;
      templ.flags &= ~PIPE_RESOURCE_FLAG_MAP_COHERENT;
      r->bc7_sample_prsrc = dev->screen->resource_create(dev->screen, &templ);
      if (!r->bc7_sample_prsrc)
         return;
   }

   UINT mips = MAX2(r->prsrc->last_level + 1u, 1u);
   for (UINT m = 0; m < mips; ++m) {
      UINT w = u_minify(r->prsrc->width0, m);
      UINT h = u_minify(r->prsrc->height0, m);
      UINT d = (r->prsrc->target == PIPE_TEXTURE_3D)
                  ? u_minify(r->prsrc->depth0, m)
                  : MAX2(r->prsrc->array_size, 1u);
      struct pipe_box box = {
         .x = 0, .y = 0, .z = 0,
         .width = (int)w, .height = (int)h, .depth = (int)d,
      };
      struct pipe_transfer *xfer = NULL;
      void *ptr = dev->pctx->texture_map(dev->pctx, r->prsrc, m, PIPE_MAP_READ,
                                         &box, &xfer);
      if (!ptr || !xfer)
         continue;
      const unsigned bw = DIV_ROUND_UP(w, 4u);
      const unsigned bh = DIV_ROUND_UP(h, 4u);
      const size_t row_bytes = (size_t)bw * 16u;
      const size_t slice_bytes = row_bytes * bh;
      uint8_t *tmp = (uint8_t *)malloc(slice_bytes * d);
      if (tmp) {
         const uint8_t *src = (const uint8_t *)ptr;
         for (UINT z = 0; z < d; ++z) {
            for (unsigned y = 0; y < bh; ++y) {
               uint8_t *drow =
                  tmp + (size_t)z * slice_bytes + (size_t)y * row_bytes;
               memcpy(drow,
                      src + (size_t)z * xfer->layer_stride +
                         (size_t)y * xfer->stride,
                      row_bytes);
               for (unsigned x = 0; x < bw; ++x) {
                  uint8_t *blk = drow + (size_t)x * 16u;
                  if (blk[0] == 0u) {
                     memset(blk, 0, 16u);
                     blk[0] = 0x40u; /* mode 6, all zero -> transparent black */
                  }
               }
            }
         }
         dev->pctx->texture_unmap(dev->pctx, xfer);
         dev->pctx->texture_subdata(dev->pctx, r->bc7_sample_prsrc, m,
                                    PIPE_MAP_WRITE, &box, tmp,
                                    (unsigned)row_bytes, slice_bytes);
         free(tmp);
      } else {
         dev->pctx->texture_unmap(dev->pctx, xfer);
      }
   }
   r->bc7_sample_dirty = false;
   dev->has_unflushed_work = true;
}

static void
upload_initial_data(struct aurora_device *dev, struct aurora_resource *r,
                    const D3D10_DDIARG_SUBRESOURCE_UP *init)
{
   if (!init)
      return;
   if (r->cb_cpu) {
      if (init[0].pSysMem) {
         memcpy(r->cb_cpu, init[0].pSysMem, r->width);
         r->cb_ver++;
      }
      return;
   }
   if (!r->prsrc)
      return;
   if (r->dim == D3D10DDIRESOURCE_BUFFER) {
      if (init[0].pSysMem) {
         dev->pctx->buffer_subdata(dev->pctx, r->prsrc, PIPE_MAP_WRITE,
                                   0, r->width, init[0].pSysMem);
         dev->has_unflushed_work = true;
      }
      return;
   }
   UINT mips = MAX2(r->mip_levels, 1u);
   UINT slices = (r->dim == D3D10DDIRESOURCE_TEXTURE3D) ? 1u : MAX2(r->array_size, 1u);
   for (UINT s = 0; s < slices; ++s) {
      for (UINT m = 0; m < mips; ++m) {
         UINT sub = m + s * mips;
         if (!init[sub].pSysMem)
            continue;
         struct pipe_box box = {
            .x = 0, .y = 0,
            .z = (r->dim == D3D10DDIRESOURCE_TEXTURE3D) ? 0 : (int)s,
            .width = (int)u_minify(r->width, m),
            .height = (int)u_minify(r->height, m),
            .depth = (r->dim == D3D10DDIRESOURCE_TEXTURE3D)
                        ? (int)u_minify(r->depth, m) : 1,
         };
         if (aurora_res_is_d24s8_on_z32s8(r))
            aurora_d24s8_texture_subdata(dev->pctx, r->prsrc, m,
                                         PIPE_MAP_WRITE, &box,
                                         init[sub].pSysMem,
                                         init[sub].SysMemPitch,
                                         init[sub].SysMemSlicePitch);
         else {
            dev->pctx->texture_subdata(dev->pctx, r->prsrc, m, PIPE_MAP_WRITE,
                                       &box, init[sub].pSysMem,
                                       init[sub].SysMemPitch,
                                       init[sub].SysMemSlicePitch);
            if (aurora_is_bc7_pipe_format(r->prsrc->format) &&
                (r->bc7_has_reserved ||
                 aurora_bc7_data_has_reserved(init[sub].pSysMem, &box,
                                              init[sub].SysMemPitch,
                                              init[sub].SysMemSlicePitch))) {
               r->bc7_has_reserved = true;
               r->bc7_sample_dirty = true;
            }
         }
         dev->has_unflushed_work = true;
      }
   }
}

SIZE_T APIENTRY
aurora_CalcPrivateResourceSize(D3D10DDI_HDEVICE hDevice,
                               const D3D11DDIARG_CREATERESOURCE *pArgs)
{
   (void)hDevice; (void)pArgs;
   return sizeof(struct aurora_resource);
}

SIZE_T APIENTRY
aurora_CalcPrivateOpenedResourceSize(D3D10DDI_HDEVICE hDevice,
                                     const D3D10DDIARG_OPENRESOURCE *pArgs)
{
   (void)hDevice; (void)pArgs;
   return sizeof(struct aurora_resource);
}

void APIENTRY
aurora_CreateResource(D3D10DDI_HDEVICE hDevice,
                      const D3D11DDIARG_CREATERESOURCE *pArgs,
                      D3D10DDI_HRESOURCE hResource,
                      D3D10DDI_HRTRESOURCE hRTResource)
{
   AGX_PERF_SITE_SCOPE(AGX_PERF_SITE_CREATE);
   struct aurora_device *dev = (struct aurora_device *)hDevice.pDrvPrivate;
   struct aurora_resource *r = (struct aurora_resource *)hResource.pDrvPrivate;
   if (!dev || !dev->screen || !dev->pctx || !pArgs || !r) {
      aurora_set_error(dev, E_INVALIDARG);
      return;
   }
   memset(r, 0, sizeof(*r));

   if (aurora_is_planar_yuv_format(pArgs->Format) &&
       pArgs->ResourceDimension == D3D10DDIRESOURCE_TEXTURE2D) {
      UINT w = MAX2(pArgs->pMipInfoList ? pArgs->pMipInfoList[0].TexelWidth : 2u, 2u);
      UINT h = MAX2(pArgs->pMipInfoList ? pArgs->pMipInfoList[0].TexelHeight : 2u, 2u);
      UINT uv_w = MAX2((w + 1u) / 2u, 1u);
      UINT uv_h = MAX2((h + 1u) / 2u, 1u);
      UINT arr = MAX2(pArgs->ArraySize, 1u);
      UINT mips = MAX2(pArgs->MipLevels, 1u);
      UINT bpp = (pArgs->Format == DXGI_FORMAT_P010) ? 2u : 1u;
      enum pipe_format y_pf =
         (pArgs->Format == DXGI_FORMAT_P010) ? PIPE_FORMAT_R16_UNORM : PIPE_FORMAT_R8_UNORM;
      enum pipe_format uv_pf =
         (pArgs->Format == DXGI_FORMAT_P010) ? PIPE_FORMAT_R16G16_UNORM : PIPE_FORMAT_R8G8_UNORM;
      uint32_t row_pitch = ((((w + 1u) & ~1u) * bpp) + 255u) & ~255u;
      uint32_t slice_pitch = row_pitch * (h + uv_h);

      r->dim = pArgs->ResourceDimension;
      r->dxgi_format = pArgs->Format;
      r->pipe_format = y_pf;
      r->width = w;
      r->height = h;
      r->depth = 1u;
      r->mip_levels = mips;
      r->array_size = arr;
      r->sample_count = 1u;
      r->bind_flags = pArgs->BindFlags;
      r->misc_flags = pArgs->MiscFlags;
      r->usage = pArgs->Usage;
      r->map_flags = pArgs->MapFlags;
      r->hRTResource = hRTResource;
      r->num_subresources = mips * arr;
      r->yuv_row_pitch = row_pitch;
      r->yuv_slice_pitch = slice_pitch;

      if (pArgs->Usage == D3D10_DDI_USAGE_STAGING) {
         if (!aurora_yuv_ensure_cpu_locked(r)) {
            aurora_set_error(dev, E_OUTOFMEMORY);
            return;
         }
         if (pArgs->pInitialDataUP) {
            for (UINT s = 0; s < arr; ++s) {
               UINT sub = s * mips;
               if (pArgs->pInitialDataUP[sub].pSysMem) {
                  copy_yuv_slice(r->yuv_cpu + (size_t)s * slice_pitch, row_pitch, h,
                                 (const uint8_t *)pArgs->pInitialDataUP[sub].pSysMem,
                                 pArgs->pInitialDataUP[sub].SysMemPitch
                                    ? pArgs->pInitialDataUP[sub].SysMemPitch
                                    : w * bpp,
                                 h, w, h, bpp, 0, 0, 0, 0);
               }
            }
         }
         return;
      }

      /* Non-staging planar YUV (DEFAULT / DYNAMIC / IMMUTABLE): allocate real
       * GPU-backed Y (R8/R16) and UV (R8G8/R16G16) planes so ANGLE/Chromium
       * RTVs, SRVs, CopyResource/CopySubresourceRegion, and D3D11VA hardware
       * video decode all execute natively on the GPU. */
      struct pipe_resource y_templ;
      memset(&y_templ, 0, sizeof(y_templ));
      y_templ.target = (arr > 1u) ? PIPE_TEXTURE_2D_ARRAY : PIPE_TEXTURE_2D;
      y_templ.format = y_pf;
      y_templ.width0 = w;
      y_templ.height0 = h;
      y_templ.depth0 = 1u;
      y_templ.array_size = arr;
      y_templ.last_level = mips - 1u;
      y_templ.bind = PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_RENDER_TARGET;
      if (pArgs->BindFlags & D3D11_DDI_BIND_UNORDERED_ACCESS)
         y_templ.bind |= PIPE_BIND_SHADER_IMAGE;
      if (mips == 1u &&
          !(pArgs->BindFlags & D3D11_DDI_BIND_UNORDERED_ACCESS) &&
          (arr == 1u || (uv_h >= 2u && uv_w >= 32u))) {
         y_templ.bind |= PIPE_BIND_LINEAR;
      }
      if (pArgs->Usage == D3D10_DDI_USAGE_DYNAMIC)
         y_templ.usage = PIPE_USAGE_STREAM;
      else if (pArgs->Usage == D3D10_DDI_USAGE_IMMUTABLE)
         y_templ.usage = PIPE_USAGE_IMMUTABLE;
      else
         y_templ.usage = PIPE_USAGE_DEFAULT;

      struct pipe_resource uv_templ = y_templ;
      uv_templ.format = uv_pf;
      uv_templ.width0 = uv_w;
      uv_templ.height0 = uv_h;

      bool yuv_shared = (pArgs->MiscFlags & D3D10_DDI_RESOURCE_MISC_SHARED) != 0u;
      bool yuv_presentable =
         (pArgs->BindFlags & D3D10_DDI_BIND_PRESENT) != 0u ||
         (pArgs->MiscFlags & D3DWDDM2_0DDI_RESOURCE_MISC_DISPLAYABLE_SURFACE) != 0u;

      if (pArgs->pPrimaryDesc)
         pArgs->pPrimaryDesc->DriverFlags = DXGI_DDI_PRIMARY_DRIVER_FLAG_NO_SCANOUT;

      /* Allocate GPU backing via thread-safe pipe_screen / WDDM callbacks
       * outside dev->lock so background creation never blocks immediate draws. */
      if ((yuv_shared || yuv_presentable) &&
          arr == 1u && mips == 1u && hRTResource.handle != NULL) {
         uint32_t d3d_fmt = aurora_dxgi_to_d3dddi_format(pArgs->Format);
         uint32_t shared_pitch = ((((w + 1u) & ~1u) * bpp) + 127u) & ~127u;
         uint64_t y_bytes = (uint64_t)shared_pitch * (uint64_t)h;
         uint64_t uv_bytes = (uint64_t)shared_pitch * (uint64_t)uv_h;
         uint64_t alloc_size =
            (y_bytes + uv_bytes + AURORA_AGXW_WDDM_LARGE_PAGE_MASK) &
            ~AURORA_AGXW_WDDM_LARGE_PAGE_MASK;
         if (alloc_size == 0u)
            alloc_size = AURORA_AGXW_WDDM_LARGE_PAGE_SIZE;
         uint32_t alloc_flags =
            AURORA_AGXW_ALLOC_SHAREABLE | AURORA_AGXW_ALLOC_PITCH_ALIGN128;
         uint64_t std_desc = 0u;
         bool scanout = is_video_plane_candidate(dev, pArgs);
         if (d3d_fmt != 0u &&
             aurora_agxw_standard_desc_pack(w, h, d3d_fmt, &std_desc) == 0) {
            D3DKMT_HANDLE km_res = 0u, km_alloc = 0u;
            HRESULT hr = E_FAIL;
            if (scanout) {
               const uint32_t scanout_flags =
                  alloc_flags | AURORA_AGXW_ALLOC_PRIMARY |
                  AURORA_AGXW_ALLOC_DIRECT_SCANOUT | AURORA_AGXW_ALLOC_NO_CPU_MAP;
               hr = allocate_runtime_surface(
                  dev, hRTResource, alloc_size, scanout_flags, std_desc, true,
                  pArgs->pPrimaryDesc->VidPnSourceId, &km_res, &km_alloc);
               /* The memory the panel can read is bounded. A picture that does
                * not fit is still a good picture: the GPU composes it. */
               scanout = SUCCEEDED(hr) && km_alloc != 0u;
               if (scanout)
                  alloc_flags = scanout_flags;
               else
                  aurora_log("CreateResource: YUV %ux%u fmt=%u not for scanout, hr=0x%08lx",
                             (unsigned)w, (unsigned)h, (unsigned)pArgs->Format,
                             (unsigned long)hr);
            }
            if (!scanout)
               hr = allocate_runtime_surface(
                  dev, hRTResource, alloc_size, alloc_flags, std_desc,
                  false, 0u, &km_res, &km_alloc);
            if (SUCCEEDED(hr) && km_alloc != 0u) {
               y_templ.bind |= PIPE_BIND_LINEAR | PIPE_BIND_SHARED;
               uv_templ.bind |= PIPE_BIND_LINEAR | PIPE_BIND_SHARED;
               r->prsrc = agx_resource_from_d3dkmt_allocation_known(
                  dev->screen, &y_templ, km_alloc, (size_t)alloc_size,
                  shared_pitch, true, scanout, alloc_flags);
               if (r->prsrc) {
                  r->yuv_uv_prsrc = agx_resource_create_plane_alias(
                     dev->screen, r->prsrc, &uv_templ, shared_pitch, y_bytes);
               }
               if (!r->prsrc || !r->yuv_uv_prsrc) {
                  pipe_resource_reference(&r->yuv_uv_prsrc, NULL);
                  pipe_resource_reference(&r->prsrc, NULL);
                  D3DDDICB_DEALLOCATE dealloc;
                  memset(&dealloc, 0, sizeof(dealloc));
                  dealloc.hResource = hRTResource.handle;
                  dev->kt_callbacks.pfnDeallocateCb(dev->hRTDevice.handle, &dealloc);
                  aurora_log_err("CreateResource: shared planar YUV import FAILED %ux%u fmt=%u",
                                 (unsigned)w, (unsigned)h, (unsigned)pArgs->Format);
                  aurora_set_error(dev, E_OUTOFMEMORY);
                  return;
               }
               r->hKMResource = km_res;
               r->hKMAllocation = km_alloc;
               r->alloc_size = alloc_size;
               r->row_pitch = shared_pitch;
               r->is_shared = true;
               r->is_primary = scanout;
               r->is_direct_scanout = scanout;
               r->owns_km_resource = true;
               if (scanout)
                  pArgs->pPrimaryDesc->DriverFlags = 0u;
               aurora_log("CreateResource: %s %ux%u fmt=%u alloc=%u pitch=%u size=%llu",
                          scanout ? "DIRECT-YUV" : "SHARED-YUV", (unsigned)w, (unsigned)h, (unsigned)pArgs->Format,
                          (unsigned)km_alloc, (unsigned)shared_pitch,
                          (unsigned long long)alloc_size);
            } else {
               aurora_log_err("CreateResource: shared planar YUV AllocateCb FAILED hr=0x%08lx %ux%u fmt=%u",
                              (unsigned long)hr, (unsigned)w, (unsigned)h, (unsigned)pArgs->Format);
               aurora_set_error(dev, FAILED(hr) ? hr : E_OUTOFMEMORY);
               return;
            }
         }
      }

      if (!r->prsrc) {
         if ((y_templ.bind & PIPE_BIND_LINEAR) != 0u &&
             !yuv_shared && !yuv_presentable) {
            /* Request AGX_BO_WRITEBACK on private linear planar YUV textures:
             * avoids ~130 MB/s uncached WC stalls on CPU readback (CopyResource
             * to staging, IMFSourceReader, capture/canvas) and avoids WriteWatch
             * soft faults on >= 1 MiB uploads on IO-coherent M3-M6 GPUs. Never
             * set on shared, primary, or MPO3 surfaces. */
            y_templ.flags |= PIPE_RESOURCE_FLAG_MAP_COHERENT;
            uv_templ.flags |= PIPE_RESOURCE_FLAG_MAP_COHERENT;
         }
         r->prsrc = dev->screen->resource_create(dev->screen, &y_templ);
         if (r->prsrc)
            r->yuv_uv_prsrc = dev->screen->resource_create(dev->screen, &uv_templ);
         if (!r->prsrc || !r->yuv_uv_prsrc) {
            pipe_resource_reference(&r->yuv_uv_prsrc, NULL);
            pipe_resource_reference(&r->prsrc, NULL);
            aurora_log_err("CreateResource: planar YUV GPU alloc FAILED %ux%u arr=%u fmt=%u",
                           (unsigned)w, (unsigned)h, (unsigned)arr, (unsigned)pArgs->Format);
            aurora_set_error(dev, E_OUTOFMEMORY);
            return;
         }
      }

      if (pArgs->pInitialDataUP) {
         aurora_lock(dev);
         for (UINT s = 0; s < arr; ++s) {
            UINT sub = s * mips;
            if (pArgs->pInitialDataUP[sub].pSysMem) {
               const uint8_t *sy = (const uint8_t *)pArgs->pInitialDataUP[sub].pSysMem;
               uint32_t sp = pArgs->pInitialDataUP[sub].SysMemPitch
                                ? pArgs->pInitialDataUP[sub].SysMemPitch
                                : w * bpp;
               const uint8_t *suv = sy + (size_t)h * sp;
               aurora_yuv_upload_planes_locked(dev, r, s, sy, sp, suv, sp, 0u, 0u, w, h);
               r->yuv_gpu_dirty = true;
            }
         }
         aurora_unlock(dev);
      }
      return;
   }

   struct pipe_resource templ;
   build_pipe_template(pArgs, &templ);
   if (templ.format == PIPE_FORMAT_NONE) {
      aurora_log("CreateResource: unsupported DXGI format %u dim=%u",
                 (unsigned)pArgs->Format, (unsigned)pArgs->ResourceDimension);
      aurora_set_error(dev, E_INVALIDARG);
      return;
   }

   r->dim = pArgs->ResourceDimension;
   r->dxgi_format = pArgs->Format;
   r->pipe_format = templ.format;
   r->width = templ.width0;
   r->height = templ.height0;
   r->depth = templ.depth0;
   r->mip_levels = MAX2(pArgs->MipLevels, 1u);
   r->array_size = MAX2(pArgs->ArraySize, 1u);
   r->sample_count = MAX2(pArgs->SampleDesc.Count, 1u);
   r->bind_flags = pArgs->BindFlags;
   r->misc_flags = pArgs->MiscFlags;
   r->usage = pArgs->Usage;
   r->map_flags = pArgs->MapFlags;
   r->structure_stride = pArgs->ByteStride;
   r->hRTResource = hRTResource;
   r->num_subresources =
      (r->dim == D3D10DDIRESOURCE_TEXTURE3D) ? r->mip_levels
                                             : (r->mip_levels * r->array_size);

   bool is_shared = (pArgs->MiscFlags & D3D10_DDI_RESOURCE_MISC_SHARED) != 0u;
   bool is_presentable =
      (pArgs->BindFlags & D3D10_DDI_BIND_PRESENT) != 0u ||
      (pArgs->MiscFlags & D3DWDDM2_0DDI_RESOURCE_MISC_DISPLAYABLE_SURFACE) != 0u;
   bool is_primary = (pArgs->pPrimaryDesc != NULL);
   bool direct_scanout = is_direct_scanout_candidate(pArgs, r->width, r->height);
   /* Only native-mode BGRA 1x surfaces can be handed to KMD/DCP as hardware
    * scanout primaries. Other pPrimaryDesc requests (e.g. R8G8B8A8_UNORM,
    * R10G10B10A2_UNORM, R16G16B16A16_FLOAT, non-native dimensions, or MSAA
    * swapchain backbuffers) report NO_SCANOUT per WDDM DXGI DDI and back
    * onto a standard shareable/composed surface so DXGI composites or blits
    * them cleanly instead of removing the device. */
   bool km_primary = direct_scanout;
   uint32_t d3d_fmt = aurora_dxgi_to_d3dddi_format(pArgs->Format);

   if (is_primary) {
      pArgs->pPrimaryDesc->DriverFlags =
         direct_scanout ? 0u : DXGI_DDI_PRIMARY_DRIVER_FLAG_NO_SCANOUT;
   }

   /* Run pure pipe_screen / WDDM allocation & import completely outside
    * dev->lock; acquire dev->lock below only if immediate-context upload or
    * deferred RT zero-init is required. */
   if ((is_primary || is_shared || is_presentable) &&
       r->dim == D3D10DDIRESOURCE_TEXTURE2D &&
       r->mip_levels == 1u && r->array_size == 1u && r->sample_count <= 1u &&
       d3d_fmt != 0u && hRTResource.handle != NULL) {
      uint64_t std_desc = 0u;
      uint32_t bpp = util_format_get_blocksize(templ.format);
      uint32_t alloc_flags = AURORA_AGXW_ALLOC_SHAREABLE;
      if (direct_scanout) {
         /* agxw_contract.c:251: DIRECT_SCANOUT requires PRIMARY | SHAREABLE |
          * NO_CPU_MAP and tight pitch; WRITEBACK, VM_PRIVATE, PITCH_ALIGN128
          * are refused. */
         alloc_flags |= AURORA_AGXW_ALLOC_PRIMARY |
                        AURORA_AGXW_ALLOC_DIRECT_SCANOUT |
                        AURORA_AGXW_ALLOC_NO_CPU_MAP;
      } else {
         /* Windowed Blt-model swapchain backbuffers (DXGI_SWAP_EFFECT_DISCARD /
          * SEQUENTIAL) are read by KMD's AgxwExecuteUserBltPresent CPU blitter
          * on every Present(). On Apple Silicon, Normal-NC (MmWriteCombined)
          * CPU reads throttle to ~135-620 MB/s even across 8 P-cores, causing
          * 35-163 ms stalls and display flicker. Requesting WRITEBACK (Normal-WB)
          * lets KMD map the backbuffer MmCached on 16-resource unified platforms
          * (~1 ms WB->WB copy) while keeping FLIP-model shared swapchains WC. */
         if (is_presentable && !is_primary && !is_shared)
            alloc_flags |= AURORA_AGXW_ALLOC_WRITEBACK;
         if (((r->width * bpp) & 15u) != 0u) {
            /* AGX linear texture strides must be 16-byte aligned (ail_initialize_linear). */
            alloc_flags |= AURORA_AGXW_ALLOC_PITCH_ALIGN128;
         }
      }
      uint32_t row_bytes = aurora_agxw_alloc_pitch_bpp(r->width, bpp, alloc_flags);
      uint64_t used_bytes = (uint64_t)row_bytes * (uint64_t)r->height;
      uint64_t alloc_size = (used_bytes + AURORA_AGXW_WDDM_LARGE_PAGE_MASK) &
                            ~AURORA_AGXW_WDDM_LARGE_PAGE_MASK;
      if (alloc_size == 0u)
         alloc_size = AURORA_AGXW_WDDM_LARGE_PAGE_SIZE;

      if ((row_bytes & 15u) == 0u &&
          aurora_agxw_standard_desc_pack(r->width, r->height, d3d_fmt, &std_desc) == 0) {
         D3DKMT_HANDLE km_res = 0u, km_alloc = 0u;
         UINT vidpn = km_primary ? pArgs->pPrimaryDesc->VidPnSourceId : 0u;
         HRESULT hr = allocate_runtime_surface(
            dev, hRTResource, alloc_size, alloc_flags, std_desc,
            km_primary, vidpn, &km_res, &km_alloc);
         if (SUCCEEDED(hr) && km_alloc != 0u) {
            r->prsrc = agx_resource_from_d3dkmt_allocation_known(
               dev->screen, &templ, km_alloc, (size_t)alloc_size,
               row_bytes, true /* linear */, km_primary, alloc_flags);
            if (!r->prsrc) {
               D3DDDICB_DEALLOCATE dealloc;
               memset(&dealloc, 0, sizeof(dealloc));
               dealloc.hResource = hRTResource.handle;
               dev->kt_callbacks.pfnDeallocateCb(dev->hRTDevice.handle, &dealloc);
               aurora_log("CreateResource: agx_resource_from_d3dkmt_allocation FAILED alloc=%u %ux%u",
                          (unsigned)km_alloc, (unsigned)r->width, (unsigned)r->height);
               aurora_set_error(dev, E_OUTOFMEMORY);
               return;
            }
            r->hKMResource = km_res;
            r->hKMAllocation = km_alloc;
            r->alloc_size = alloc_size;
            r->row_pitch = row_bytes;
            r->is_primary = km_primary;
            r->is_direct_scanout = direct_scanout;
            r->is_shared = is_shared || is_primary || is_presentable;
            r->owns_km_resource = true;
            aurora_log("CreateResource: %s %ux%u fmt=%u alloc=%u pitch=%u size=%llu",
                       direct_scanout ? "DIRECT-PRIMARY"
                                      : (is_primary ? "COMPOSED-PRIMARY"
                                                    : (is_shared ? "SHARED" : "PRESENT")),
                       (unsigned)r->width, (unsigned)r->height,
                       (unsigned)r->dxgi_format, (unsigned)km_alloc,
                       (unsigned)row_bytes, (unsigned long long)alloc_size);
         } else {
            aurora_log_err("CreateResource: runtime AllocateCb FAILED hr=0x%08lx %ux%u primary=%u direct=%u pFlags=0x%x flags=0x%x fmt=%u",
                           (unsigned long)hr, (unsigned)r->width, (unsigned)r->height,
                           km_primary ? 1u : 0u, direct_scanout ? 1u : 0u,
                           pArgs->pPrimaryDesc ? (unsigned)pArgs->pPrimaryDesc->Flags : 0u,
                           (unsigned)alloc_flags, (unsigned)r->dxgi_format);
            aurora_set_error(dev, FAILED(hr) ? hr : E_OUTOFMEMORY);
            return;
         }
      }
   } else if (is_shared || (is_presentable && r->sample_count <= 1u)) {
      static volatile LONG fallthrough_log_count = 0;
      if (InterlockedIncrement(&fallthrough_log_count) <= 8) {
         aurora_log_err("CreateResource: SHARED fallthrough (no AllocateCb) dim=%u %ux%u fmt=%u mips=%u arr=%u smp=%u misc=0x%x bind=0x%x usage=%u hRT=%p",
                        (unsigned)r->dim, (unsigned)r->width, (unsigned)r->height,
                        (unsigned)r->dxgi_format, (unsigned)r->mip_levels,
                        (unsigned)r->array_size, (unsigned)r->sample_count,
                        (unsigned)pArgs->MiscFlags, (unsigned)pArgs->BindFlags,
                        (unsigned)pArgs->Usage, hRTResource.handle);
      }
   }

   if (!r->prsrc && is_cpu_shadowed_cb(r, is_shared, is_primary)) {
      r->cb_cpu = (uint8_t *)calloc(1, r->width);
      if (!r->cb_cpu) {
         aurora_set_error(dev, E_OUTOFMEMORY);
         return;
      }
      r->cb_ver = 1u;
   } else if (!r->prsrc) {
      r->prsrc = dev->screen->resource_create(dev->screen, &templ);
      if (!r->prsrc) {
         aurora_log("CreateResource: screen->resource_create FAILED dim=%u %ux%u fmt=%u",
                    (unsigned)r->dim, (unsigned)r->width, (unsigned)r->height,
                    (unsigned)r->dxgi_format);
         aurora_set_error(dev, E_OUTOFMEMORY);
         return;
      }
   }

   if (pArgs->pInitialDataUP) {
      if (r->cb_cpu) {
         upload_initial_data(dev, r, pArgs->pInitialDataUP);
      } else {
         aurora_lock(dev);
         upload_initial_data(dev, r, pArgs->pInitialDataUP);
         aurora_unlock(dev);
      }
   } else if ((pArgs->BindFlags & D3D10_DDI_BIND_RENDER_TARGET) &&
            r->usage != D3D10_DDI_USAGE_STAGING &&
            /* A8 render targets used by the IME (Windows.TextInputHost):
             * old IMM32 path uses a plain shared A8 render target, modern
             * TSF path uses an A8 surface that is also presentable/primary
             * (BindFlags PRESENT / DISPLAYABLE_SURFACE / pPrimaryDesc).
             * All of them are alpha masks whose untouched region must read
             * zero, so zero-initialize every A8 render target regardless of
             * sharing/present/primary flags. Every other resource keeps the
             * old rules: shared, presented, primary, remote, keyed-mutex,
             * GDI-compatible, cross-adapter, tiled or protected surfaces keep
             * their contents exactly as allocated, since a deferred clear
             * could land after another device's writes. Plain private
             * resources still zero-init as before. */
            (pArgs->Format == DXGI_FORMAT_A8_UNORM ||
             (!(pArgs->BindFlags & D3D10_DDI_BIND_PRESENT) &&
              !is_presentable && !is_primary && !is_shared &&
              (pArgs->MiscFlags & ~(UINT)(D3D10_DDI_RESOURCE_AUTO_GEN_MIP_MAP |
                                          0x4u /* TEXTURECUBE */ |
                                          D3D11_DDI_RESOURCE_MISC_RESOURCE_CLAMP)) == 0u))) {
      aurora_lock(dev);
      aurora_zero_init_render_target_locked(dev, r);
      aurora_unlock(dev);
   }
}

void APIENTRY
aurora_OpenResource(D3D10DDI_HDEVICE hDevice,
                    const D3D10DDIARG_OPENRESOURCE *pArgs,
                    D3D10DDI_HRESOURCE hResource,
                    D3D10DDI_HRTRESOURCE hRTResource)
{
   AGX_PERF_SITE_SCOPE(AGX_PERF_SITE_CREATE);
   struct aurora_device *dev = (struct aurora_device *)hDevice.pDrvPrivate;
   struct aurora_resource *r = (struct aurora_resource *)hResource.pDrvPrivate;
   if (!dev || !dev->screen || !pArgs || !r ||
       pArgs->NumAllocations != 1u || !pArgs->pOpenAllocationInfo2) {
      aurora_set_error(dev, E_INVALIDARG);
      return;
   }
   memset(r, 0, sizeof(*r));

   const D3DDDI_OPENALLOCATIONINFO2 *oi = &pArgs->pOpenAllocationInfo2[0];
   const struct aurora_agxw_alloc_private *priv =
      (const struct aurora_agxw_alloc_private *)oi->pPrivateDriverData;

   uint32_t width = 0, height = 0, d3d_fmt = 0;
   if (oi->hAllocation == 0u || !priv ||
       oi->PrivateDriverDataSize < sizeof(*priv) ||
       priv->version != AURORA_AGXW_ALLOC_PRIVATE_VERSION ||
       priv->struct_size < sizeof(*priv) ||
       (priv->flags & AURORA_AGXW_ALLOC_SHAREABLE) == 0u ||
       aurora_agxw_standard_desc_unpack(priv->reserved, &width, &height, &d3d_fmt) != 0) {
      aurora_log_err("OpenResource: rejected alloc=%u priv=%p psz=%u flags=0x%x resv=0x%llx",
                     (unsigned)oi->hAllocation, (const void *)priv,
                     (unsigned)oi->PrivateDriverDataSize,
                     priv ? (unsigned)priv->flags : 0u,
                     priv ? (unsigned long long)priv->reserved : 0ull);
      aurora_set_error(dev, DXGI_ERROR_UNSUPPORTED);
      return;
   }

   DXGI_FORMAT dxgi_fmt = aurora_d3dddi_to_dxgi_format(d3d_fmt);
   if (aurora_is_planar_yuv_format(dxgi_fmt)) {
      UINT bpp = (dxgi_fmt == DXGI_FORMAT_P010) ? 2u : 1u;
      UINT uv_w = MAX2((width + 1u) / 2u, 1u);
      UINT uv_h = MAX2((height + 1u) / 2u, 1u);
      enum pipe_format y_pf =
         (dxgi_fmt == DXGI_FORMAT_P010) ? PIPE_FORMAT_R16_UNORM : PIPE_FORMAT_R8_UNORM;
      enum pipe_format uv_pf =
         (dxgi_fmt == DXGI_FORMAT_P010) ? PIPE_FORMAT_R16G16_UNORM : PIPE_FORMAT_R8G8_UNORM;
      uint32_t shared_pitch = ((((width + 1u) & ~1u) * bpp) + 127u) & ~127u;
      uint64_t y_bytes = (uint64_t)shared_pitch * (uint64_t)height;
      uint32_t cpu_pitch = ((((width + 1u) & ~1u) * bpp) + 255u) & ~255u;

      struct pipe_resource y_templ;
      memset(&y_templ, 0, sizeof(y_templ));
      y_templ.target = PIPE_TEXTURE_2D;
      y_templ.format = y_pf;
      y_templ.width0 = width;
      y_templ.height0 = height;
      y_templ.depth0 = 1u;
      y_templ.array_size = 1u;
      y_templ.last_level = 0u;
      y_templ.bind = PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW |
                     PIPE_BIND_SHARED | PIPE_BIND_LINEAR;

      struct pipe_resource uv_templ = y_templ;
      uv_templ.format = uv_pf;
      uv_templ.width0 = uv_w;
      uv_templ.height0 = uv_h;

      /* Pipe-screen D3DKMT import is thread-safe; runs outside dev->lock. */
      const bool scanout = (priv->flags & AURORA_AGXW_ALLOC_DIRECT_SCANOUT) != 0u;
      r->prsrc = agx_resource_from_d3dkmt_allocation_known(
         dev->screen, &y_templ, oi->hAllocation, (size_t)priv->size,
         shared_pitch, true, scanout, priv->flags);
      if (r->prsrc) {
         r->yuv_uv_prsrc = agx_resource_create_plane_alias(
            dev->screen, r->prsrc, &uv_templ, shared_pitch, y_bytes);
      }
      if (!r->prsrc || !r->yuv_uv_prsrc) {
         pipe_resource_reference(&r->yuv_uv_prsrc, NULL);
         pipe_resource_reference(&r->prsrc, NULL);
         aurora_log_err("OpenResource: planar YUV import FAILED alloc=%u %ux%u fmt=%u",
                        (unsigned)oi->hAllocation, (unsigned)width, (unsigned)height,
                        (unsigned)dxgi_fmt);
         aurora_set_error(dev, E_OUTOFMEMORY);
         return;
      }

      r->dim = D3D10DDIRESOURCE_TEXTURE2D;
      r->dxgi_format = dxgi_fmt;
      r->pipe_format = y_pf;
      r->width = width;
      r->height = height;
      r->depth = 1u;
      r->mip_levels = 1u;
      r->array_size = 1u;
      r->sample_count = 1u;
      r->bind_flags = D3D10_DDI_BIND_RENDER_TARGET | D3D10_DDI_BIND_SHADER_RESOURCE;
      r->misc_flags = D3D10_DDI_RESOURCE_MISC_SHARED;
      r->hRTResource = hRTResource;
      r->hKMResource = pArgs->hKMResource.handle;
      r->hKMAllocation = oi->hAllocation;
      r->alloc_size = priv->size;
      r->row_pitch = shared_pitch;
      r->yuv_row_pitch = cpu_pitch;
      r->yuv_slice_pitch = cpu_pitch * (height + uv_h);
      r->yuv_gpu_dirty = true;
      r->is_shared = true;
      r->is_primary = scanout;
      r->is_direct_scanout = scanout;
      /* WDDM D3D10/11 contract: OpenResource receives a per-device kernel
       * resource handle bound to hRTResource; DestroyResource MUST call
       * pfnDeallocateCb(hResource = hRTResource) to close this process's
       * opened kernel resource and release its VidMm mappings. */
      r->owns_km_resource = (hRTResource.handle != NULL);
      r->num_subresources = 1u;
      aurora_log("OpenResource: OK-YUV alloc=%u %ux%u fmt=%u",
                 (unsigned)oi->hAllocation, (unsigned)width, (unsigned)height,
                 (unsigned)dxgi_fmt);
      return;
   }

   enum pipe_format pf = aurora_dxgi_to_pipe_format(dxgi_fmt);
   if (pf == PIPE_FORMAT_NONE) {
      aurora_log_err("OpenResource: unsupported d3d_fmt=%u dxgi_fmt=%u %ux%u",
                     (unsigned)d3d_fmt, (unsigned)dxgi_fmt, (unsigned)width, (unsigned)height);
      aurora_set_error(dev, DXGI_ERROR_UNSUPPORTED);
      return;
   }

   bool is_primary =
      (priv->flags & (AURORA_AGXW_ALLOC_PRIMARY | AURORA_AGXW_ALLOC_DIRECT_SCANOUT)) != 0u;
   bool is_direct = (priv->flags & AURORA_AGXW_ALLOC_DIRECT_SCANOUT) != 0u;
   uint32_t bpp = util_format_get_blocksize(pf);
   uint32_t row_pitch = aurora_agxw_alloc_pitch_bpp(width, bpp, priv->flags);

   struct pipe_resource templ;
   memset(&templ, 0, sizeof(templ));
   templ.target = PIPE_TEXTURE_2D;
   templ.format = pf;
   templ.width0 = width;
   templ.height0 = height;
   templ.depth0 = 1;
   templ.array_size = 1;
   templ.last_level = 0;
   templ.bind = PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_SHARED;
   if (is_primary)
      templ.bind |= PIPE_BIND_SCANOUT | PIPE_BIND_DISPLAY_TARGET;

   /* Pipe-screen D3DKMT import is thread-safe; runs outside dev->lock. */
   r->prsrc = agx_resource_from_d3dkmt_allocation_known(
      dev->screen, &templ, oi->hAllocation, (size_t)priv->size,
      row_pitch, true /* linear */, is_primary, priv->flags);

   if (!r->prsrc) {
      aurora_log("OpenResource: import FAILED alloc=%u %ux%u",
                 (unsigned)oi->hAllocation, (unsigned)width, (unsigned)height);
      aurora_set_error(dev, E_OUTOFMEMORY);
      return;
   }

   r->dim = D3D10DDIRESOURCE_TEXTURE2D;
   r->dxgi_format = dxgi_fmt;
   r->pipe_format = pf;
   r->width = width;
   r->height = height;
   r->depth = 1u;
   r->mip_levels = 1u;
   r->array_size = 1u;
   r->sample_count = 1u;
   r->bind_flags = D3D10_DDI_BIND_RENDER_TARGET | D3D10_DDI_BIND_SHADER_RESOURCE;
   r->misc_flags = D3D10_DDI_RESOURCE_MISC_SHARED;
   r->hRTResource = hRTResource;
   r->hKMResource = pArgs->hKMResource.handle;
   r->hKMAllocation = oi->hAllocation;
   r->alloc_size = priv->size;
   r->row_pitch = row_pitch;
   r->is_primary = is_primary;
   r->is_direct_scanout = is_direct;
   r->is_shared = true;
   /* WDDM D3D10/11 contract: OpenResource receives a per-device kernel
    * resource handle bound to hRTResource; DestroyResource MUST call
    * pfnDeallocateCb(hResource = hRTResource) to close this process's
    * opened kernel resource and release its VidMm mappings. */
   r->owns_km_resource = (hRTResource.handle != NULL);
   r->num_subresources = 1u;

   aurora_log("OpenResource: OK alloc=%u %ux%u fmt=%u primary=%u direct=%u",
              (unsigned)oi->hAllocation, (unsigned)width, (unsigned)height,
              (unsigned)dxgi_fmt, is_primary ? 1u : 0u, is_direct ? 1u : 0u);
}

bool
aurora_ensure_blt_resolve_locked(struct aurora_device *dev,
                                 struct aurora_resource *r)
{
   if (!dev || !dev->screen || !r || !r->prsrc)
      return false;
   if (r->blt_resolve_prsrc && r->hKMAllocation != 0u)
      return true;
   if (r->hKMAllocation != 0u || r->dim != D3D10DDIRESOURCE_TEXTURE2D ||
       r->sample_count <= 1u || !r->hRTResource.handle)
      return false;

   uint32_t d3d_fmt = aurora_dxgi_to_d3dddi_format(r->dxgi_format);
   if (d3d_fmt == 0u)
      return false;

   struct pipe_resource templ;
   memset(&templ, 0, sizeof(templ));
   templ.target = PIPE_TEXTURE_2D;
   templ.format = util_format_linear(r->prsrc->format);
   templ.width0 = r->width;
   templ.height0 = r->height;
   templ.depth0 = 1u;
   templ.array_size = 1u;
   templ.last_level = 0u;
   templ.nr_samples = 0u;
   templ.nr_storage_samples = 0u;
   templ.usage = PIPE_USAGE_DEFAULT;
   templ.bind = PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW |
                PIPE_BIND_SHARED | PIPE_BIND_LINEAR;

   uint32_t bpp = util_format_get_blocksize(templ.format);
   uint32_t alloc_flags = AURORA_AGXW_ALLOC_SHAREABLE | AURORA_AGXW_ALLOC_WRITEBACK;
   if (((r->width * bpp) & 15u) != 0u)
      alloc_flags |= AURORA_AGXW_ALLOC_PITCH_ALIGN128;
   uint32_t row_bytes = aurora_agxw_alloc_pitch_bpp(r->width, bpp, alloc_flags);
   uint64_t used_bytes = (uint64_t)row_bytes * (uint64_t)r->height;
   uint64_t alloc_size = (used_bytes + AURORA_AGXW_WDDM_LARGE_PAGE_MASK) &
                         ~AURORA_AGXW_WDDM_LARGE_PAGE_MASK;
   if (alloc_size == 0u)
      alloc_size = AURORA_AGXW_WDDM_LARGE_PAGE_SIZE;

   uint64_t std_desc = 0u;
   if ((row_bytes & 15u) != 0u ||
       aurora_agxw_standard_desc_pack(r->width, r->height, d3d_fmt, &std_desc) != 0)
      return false;

   D3DKMT_HANDLE km_res = 0u, km_alloc = 0u;
   HRESULT hr = allocate_runtime_surface(
      dev, r->hRTResource, alloc_size, alloc_flags, std_desc,
      false, 0u, &km_res, &km_alloc);
   if (FAILED(hr) || km_alloc == 0u) {
      aurora_log_err("BltResolve: AllocateCb FAILED hr=0x%08lx %ux%u fmt=%u",
                     (unsigned long)hr, (unsigned)r->width, (unsigned)r->height,
                     (unsigned)r->dxgi_format);
      return false;
   }

   struct pipe_resource *res1x = agx_resource_from_d3dkmt_allocation_known(
      dev->screen, &templ, km_alloc, (size_t)alloc_size,
      row_bytes, true /* linear */, false, alloc_flags);
   if (!res1x) {
      D3DDDICB_DEALLOCATE dealloc;
      memset(&dealloc, 0, sizeof(dealloc));
      dealloc.hResource = r->hRTResource.handle;
      dev->kt_callbacks.pfnDeallocateCb(dev->hRTDevice.handle, &dealloc);
      return false;
   }

   r->blt_resolve_prsrc = res1x;
   r->hKMResource = km_res;
   r->hKMAllocation = km_alloc;
   r->alloc_size = alloc_size;
   r->row_pitch = row_bytes;
   r->is_shared = true;
   r->owns_km_resource = true;
   aurora_log("BltResolve: MSAA %ux %ux%u fmt=%u -> alloc=%u pitch=%u",
              (unsigned)r->sample_count, (unsigned)r->width, (unsigned)r->height,
              (unsigned)r->dxgi_format, (unsigned)km_alloc, (unsigned)row_bytes);
   return true;
}

void APIENTRY
aurora_DestroyResource(D3D10DDI_HDEVICE hDevice, D3D10DDI_HRESOURCE hResource)
{
   AGX_PERF_SITE_SCOPE(AGX_PERF_SITE_DESTROY);
   struct aurora_device *dev = (struct aurora_device *)hDevice.pDrvPrivate;
   struct aurora_resource *r = (struct aurora_resource *)hResource.pDrvPrivate;
   if (!dev || !r)
      return;

   aurora_lock(dev);
   aurora_cancel_pending_clears_for_res_locked(dev, r);
   if (r->transfers && dev->pctx) {
      for (UINT i = 0; i < r->num_subresources; ++i) {
         if (r->transfers[i]) {
            if (r->dim == D3D10DDIRESOURCE_BUFFER)
               dev->pctx->buffer_unmap(dev->pctx, r->transfers[i]);
            else
               dev->pctx->texture_unmap(dev->pctx, r->transfers[i]);
            r->transfers[i] = NULL;
         }
      }
   }
   free(r->transfers);
   r->transfers = NULL;
   if (r->d24_shadow) {
      for (UINT i = 0; i < MAX2(r->num_subresources, 1u); ++i)
         free(r->d24_shadow[i]);
   }
   free(r->d24_shadow);
   free(r->d24_gpu_ptr);
   r->d24_shadow = NULL;
   r->d24_gpu_ptr = NULL;

   /* Unbind if currently referenced as index buffer, vertex buffer, CB,
    * RTV/DSV, SRV, or UAV. */
   if (dev->ib_res == r)
      dev->ib_res = NULL;
   for (unsigned i = 0; i < AURORA_MAX_VBS; ++i) {
      if (r->prsrc && dev->vbs[i].buffer.resource == r->prsrc) {
         pipe_resource_reference(&dev->vbs[i].buffer.resource, NULL);
         dev->vb_dirty = true;
      }
   }
   for (unsigned i = 0; i < AURORA_MAX_RTVS; ++i) {
      if (dev->rtvs[i] && dev->rtvs[i]->res == r) {
         dev->rtvs[i] = NULL;
         dev->fb_dirty = true;
      }
   }
   if (dev->dsv && dev->dsv->res == r) {
      dev->dsv = NULL;
      dev->fb_dirty = true;
   }
   for (unsigned st = 0; st < AURORA_STAGE_COUNT; ++st) {
      for (unsigned s = 0; s < AURORA_MAX_CBS; ++s) {
         if (dev->cb_res[st][s] == r) {
            dev->cb_res[st][s] = NULL;
            dev->cb_off[st][s] = 0u;
            dev->cb_sz[st][s] = 0u;
            dev->cb_bound_ver[st][s] = 0u;
            pipe_resource_reference(&dev->cbs[st][s].buffer, NULL);
            dev->cbs[st][s].buffer_offset = 0u;
            dev->cbs[st][s].buffer_size = 0u;
            dev->cbs[st][s].user_buffer = NULL;
            if (dev->pctx)
               dev->pctx->set_constant_buffer(dev->pctx, aurora_stage_to_mesa(st), s, NULL);
         }
      }
      for (unsigned s = 0; s < dev->max_srv_slot[st]; ++s) {
         if (dev->srvs[st][s] && dev->srvs[st][s]->res == r) {
            dev->srvs[st][s] = NULL;
            dev->srv_dirty[st] = true;
         }
      }
   }
   for (unsigned i = 0; i < AURORA_MAX_UAVS; ++i) {
      if (dev->om_uavs[i] && dev->om_uavs[i]->res == r) {
         dev->om_uavs[i] = NULL;
         dev->uav_dirty[AURORA_STAGE_PS] = true;
      }
      if (dev->cs_uavs[i] && dev->cs_uavs[i]->res == r) {
         dev->cs_uavs[i] = NULL;
         dev->uav_dirty[AURORA_STAGE_CS] = true;
      }
   }
   pipe_resource_reference(&r->cb_gpu_buf, NULL);
   free(r->cb_cpu);
   r->cb_cpu = NULL;
   free(r->yuv_cpu);
   r->yuv_cpu = NULL;

   /* For runtime-backed WDDM allocations (PRIMARY / SHARED / PRESENT), push
    * any pending lazy unbinds to Gallium and wait+reap ONLY batches that
    * actually reference r->prsrc BEFORE releasing r->prsrc and calling
    * DeallocateCb. Using targeted agx_context_sync_resource() preserves the
    * KMD Rule-A unmap invariant while eliminating full-context GPU stalls on
    * unrelated work during WinUI 3 / Settings / DComp window resizes. */
   if ((r->owns_km_resource || r->hKMAllocation != 0u) && dev->pctx) {
      if (dev->fb_dirty)
         aurora_sync_framebuffer(dev);
      for (unsigned st = 0; st < AURORA_STAGE_COUNT; ++st) {
         if (dev->srv_dirty[st] || dev->uav_dirty[st] || dev->ssbo_dirty[st])
            aurora_sync_stage_resources(dev, (enum aurora_stage)st);
      }
      if (dev->vb_dirty) {
         dev->pctx->set_vertex_buffers(dev->pctx, dev->max_vb_slot, dev->vbs);
         dev->vb_dirty = false;
      }
      if (r->prsrc)
         agx_context_sync_resource(dev->pctx, r->prsrc);
      if (r->blt_resolve_prsrc)
         agx_context_sync_resource(dev->pctx, r->blt_resolve_prsrc);
      if (r->yuv_uv_prsrc)
         agx_context_sync_resource(dev->pctx, r->yuv_uv_prsrc);
      agx_context_flush_deferred(dev->pctx);
   }

   /* Drop Gallium pipe_resource FIRST (unmaps GPU VA + evicts residency),
    * THEN deallocate the runtime allocation if we own it. */
   pipe_resource_reference(&r->bc7_sample_prsrc, NULL);
   pipe_resource_reference(&r->blt_resolve_prsrc, NULL);
   pipe_resource_reference(&r->yuv_uv_prsrc, NULL);
   pipe_resource_reference(&r->prsrc, NULL);
   aurora_unlock(dev);

   if (r->owns_km_resource &&
       (dev->kt_callbacks.pfnDeallocate2Cb || dev->kt_callbacks.pfnDeallocateCb)) {
      HANDLE hRes = r->hRTResource.handle;
      D3DKMT_HANDLE hAlloc = r->hKMAllocation;
      if (hRes || hAlloc != 0u) {
         HRESULT dhr = S_OK;
         if (dev->kt_callbacks.pfnDeallocate2Cb) {
            D3DDDICB_DEALLOCATE2 dealloc2;
            memset(&dealloc2, 0, sizeof(dealloc2));
            if (hRes) {
               dealloc2.hResource = hRes;
            } else {
               dealloc2.NumAllocations = 1u;
               dealloc2.HandleList = &hAlloc;
            }
            dhr = dev->kt_callbacks.pfnDeallocate2Cb(dev->hRTDevice.handle, &dealloc2);
         } else {
            D3DDDICB_DEALLOCATE dealloc;
            memset(&dealloc, 0, sizeof(dealloc));
            if (hRes) {
               dealloc.hResource = hRes;
            } else {
               dealloc.NumAllocations = 1u;
               dealloc.HandleList = &hAlloc;
            }
            dhr = dev->kt_callbacks.pfnDeallocateCb(dev->hRTDevice.handle, &dealloc);
         }
         if (FAILED(dhr)) {
            aurora_log_err("DestroyResource: DeallocateCb FAILED hr=0x%08lx hRT=%p alloc=%u",
                           (unsigned long)dhr, r->hRTResource.handle,
                           (unsigned)r->hKMAllocation);
         }
         AGX_PERF_INC(runtime_dealloc);
      }
      r->owns_km_resource = false;
      r->hRTResource.handle = NULL;
      r->hKMAllocation = 0u;
      r->hKMResource = 0u;
   }
}

void APIENTRY
aurora_ResourceMap(D3D10DDI_HDEVICE hDevice, D3D10DDI_HRESOURCE hResource,
                   UINT Subresource, D3D10_DDI_MAP DDIMap, UINT Flags,
                   D3D10DDI_MAPPED_SUBRESOURCE *pMapped)
{
   AGX_PERF_SITE_SCOPE(AGX_PERF_SITE_MAP);
   struct aurora_device *dev = (struct aurora_device *)hDevice.pDrvPrivate;
   struct aurora_resource *r = (struct aurora_resource *)hResource.pDrvPrivate;
   if (!dev || !dev->pctx || !r || (!r->prsrc && !r->cb_cpu && !r->yuv_cpu) || !pMapped) {
      aurora_set_error(dev, E_INVALIDARG);
      return;
   }
   memset(pMapped, 0, sizeof(*pMapped));
   if (Subresource >= MAX2(r->num_subresources, 1u)) {
      aurora_set_error(dev, E_INVALIDARG);
      return;
   }

   if (aurora_is_planar_yuv_format(r->dxgi_format)) {
      UINT mips = MAX2(r->mip_levels, 1u);
      UINT slice = Subresource / mips;
      if (slice >= MAX2(r->array_size, 1u))
         slice = 0u;
      aurora_lock(dev);
      if (r->prsrc && r->yuv_uv_prsrc) {
         if (DDIMap == D3D10_DDI_MAP_READ || DDIMap == D3D10_DDI_MAP_READWRITE) {
            aurora_yuv_sync_gpu_to_cpu_locked(dev, r);
         } else {
            aurora_yuv_ensure_cpu_locked(r);
         }
         r->yuv_mapped_write = (DDIMap != D3D10_DDI_MAP_READ);
      }
      if (!r->yuv_cpu) {
         aurora_unlock(dev);
         aurora_set_error(dev, E_OUTOFMEMORY);
         return;
      }
      pMapped->pData = r->yuv_cpu + (size_t)slice * r->yuv_slice_pitch;
      pMapped->RowPitch = r->yuv_row_pitch;
      pMapped->DepthPitch = r->yuv_slice_pitch;
      aurora_unlock(dev);
      return;
   }

   if (r->cb_cpu) {
      aurora_lock(dev);
      r->cb_mapped_write = (DDIMap != D3D10_DDI_MAP_READ);
      pMapped->pData = r->cb_cpu;
      pMapped->RowPitch = r->width;
      pMapped->DepthPitch = r->width;
      aurora_unlock(dev);
      return;
   }

   unsigned usage = 0u;
   switch (DDIMap) {
   case D3D10_DDI_MAP_READ:
      usage = PIPE_MAP_READ;
      break;
   case D3D10_DDI_MAP_WRITE:
      usage = PIPE_MAP_WRITE;
      break;
   case D3D10_DDI_MAP_READWRITE:
      usage = PIPE_MAP_READ | PIPE_MAP_WRITE;
      break;
   case D3D10_DDI_MAP_WRITE_DISCARD:
      usage = PIPE_MAP_WRITE | PIPE_MAP_DISCARD_WHOLE_RESOURCE;
      AGX_PERF_INC(discard[AGX_PERF_SITE_MAP][AGX_PERF_DISCARD_MAPS]);
      break;
   case D3D10_DDI_MAP_WRITE_NOOVERWRITE:
      usage = PIPE_MAP_WRITE | PIPE_MAP_UNSYNCHRONIZED;
      break;
   default:
      aurora_set_error(dev, E_INVALIDARG);
      return;
   }
   if (Flags & D3D10_DDI_MAP_FLAG_DONOTWAIT)
      usage |= PIPE_MAP_DONTBLOCK;

   const bool d24_shadow = aurora_res_is_d24s8_on_z32s8(r);
   if (d24_shadow && !(usage & PIPE_MAP_DISCARD_WHOLE_RESOURCE)) {
      /* The whole shadow is written back on Unmap, so it must start with
       * the current contents even for MAP_WRITE. */
      usage |= PIPE_MAP_READ;
      usage &= ~PIPE_MAP_UNSYNCHRONIZED;
   }

   aurora_lock(dev);
   bool flushed_clear = aurora_flush_pending_clears_for_res_locked(dev, r);
   if ((usage & PIPE_MAP_READ) && !(usage & PIPE_MAP_DONTBLOCK) &&
       dev->yuv_has_unflushed_use && dev->has_unflushed_work) {
      aurora_flush_locked(dev, NULL);
   }
   if (flushed_clear ||
       (r->dim != D3D10DDIRESOURCE_BUFFER &&
        (usage & PIPE_MAP_UNSYNCHRONIZED) &&
        agx_resource_has_pending_writer(dev->pctx, r->prsrc))) {
      /* Never let an unsynchronized CPU map race ahead of a flushed deferred
       * clear (e.g. CreateResource zero-init) or an in-flight GPU texture
       * writer: on a TBDR GPU the clear/EOT store would overwrite the CPU
       * writes when it executes. */
      usage &= ~PIPE_MAP_UNSYNCHRONIZED;
   }
   if (d24_shadow && !r->d24_shadow) {
      r->d24_shadow = (uint8_t **)calloc(MAX2(r->num_subresources, 1u),
                                         sizeof(uint8_t *));
      r->d24_gpu_ptr = (uint8_t **)calloc(MAX2(r->num_subresources, 1u),
                                          sizeof(uint8_t *));
      if (!r->d24_shadow || !r->d24_gpu_ptr) {
         free(r->d24_shadow);
         free(r->d24_gpu_ptr);
         r->d24_shadow = NULL;
         r->d24_gpu_ptr = NULL;
         aurora_unlock(dev);
         aurora_set_error(dev, E_OUTOFMEMORY);
         return;
      }
   }
   if (!r->transfers) {
      r->transfers = (struct pipe_transfer **)calloc(
         MAX2(r->num_subresources, 1u), sizeof(struct pipe_transfer *));
      if (!r->transfers) {
         aurora_unlock(dev);
         aurora_set_error(dev, E_OUTOFMEMORY);
         return;
      }
   }

   void *ptr = NULL;
   struct pipe_transfer *xfer = NULL;
   if (r->dim == D3D10DDIRESOURCE_BUFFER) {
      struct pipe_box box = { .x = 0, .y = 0, .z = 0,
                              .width = (int)r->width, .height = 1, .depth = 1 };
      ptr = dev->pctx->buffer_map(dev->pctx, r->prsrc, 0, usage, &box, &xfer);
   } else {
      UINT mips = MAX2(r->mip_levels, 1u);
      UINT level = Subresource % mips;
      UINT slice = Subresource / mips;
      struct pipe_box box = {
         .x = 0, .y = 0,
         .z = (r->dim == D3D10DDIRESOURCE_TEXTURE3D) ? 0 : (int)slice,
         .width = (int)u_minify(r->width, level),
         .height = (int)u_minify(r->height, level),
         .depth = (r->dim == D3D10DDIRESOURCE_TEXTURE3D)
                     ? (int)u_minify(r->depth, level) : 1,
      };
      ptr = dev->pctx->texture_map(dev->pctx, r->prsrc, level, usage, &box, &xfer);
   }

   if (!ptr || !xfer) {
      aurora_unlock(dev);
      aurora_set_error(dev, (Flags & D3D10_DDI_MAP_FLAG_DONOTWAIT)
                               ? DXGI_DDI_ERR_WASSTILLDRAWING
                               : E_FAIL);
      return;
   }

   if (d24_shadow) {
      unsigned w = (unsigned)MAX2(xfer->box.width, 1);
      unsigned h = (unsigned)MAX2(xfer->box.height, 1);
      unsigned d = (unsigned)MAX2(xfer->box.depth, 1);
      size_t pitch = (size_t)w * 4u;
      size_t slice = pitch * h;
      uint8_t *shadow = (uint8_t *)calloc(slice * d, 1);
      if (!shadow) {
         dev->pctx->texture_unmap(dev->pctx, xfer);
         aurora_unlock(dev);
         aurora_set_error(dev, E_OUTOFMEMORY);
         return;
      }
      if (usage & PIPE_MAP_READ) {
         for (unsigned z = 0; z < d; ++z)
            aurora_z32s8_to_d24s8(shadow + z * slice, pitch,
                                  (const uint8_t *)ptr +
                                     (size_t)z * xfer->layer_stride,
                                  xfer->stride, w, h);
      }
      free(r->d24_shadow[Subresource]);
      r->d24_shadow[Subresource] = shadow;
      r->d24_gpu_ptr[Subresource] = (uint8_t *)ptr;
      r->transfers[Subresource] = xfer;
      pMapped->pData = shadow;
      pMapped->RowPitch = (UINT)pitch;
      pMapped->DepthPitch = (UINT)slice;
      aurora_unlock(dev);
      return;
   }

   r->transfers[Subresource] = xfer;
   pMapped->pData = ptr;
   pMapped->RowPitch = xfer->stride;
   pMapped->DepthPitch = xfer->layer_stride;
   aurora_unlock(dev);
}

void APIENTRY
aurora_ResourceUnmap(D3D10DDI_HDEVICE hDevice, D3D10DDI_HRESOURCE hResource,
                     UINT Subresource)
{
   AGX_PERF_SITE_SCOPE(AGX_PERF_SITE_MAP);
   struct aurora_device *dev = (struct aurora_device *)hDevice.pDrvPrivate;
   struct aurora_resource *r = (struct aurora_resource *)hResource.pDrvPrivate;
   if (!dev || !dev->pctx || !r || Subresource >= MAX2(r->num_subresources, 1u))
      return;

   if (aurora_is_planar_yuv_format(r->dxgi_format)) {
      aurora_lock(dev);
      if (r->yuv_mapped_write && r->prsrc && r->yuv_uv_prsrc && r->yuv_cpu) {
         r->yuv_mapped_write = false;
         UINT mips = MAX2(r->mip_levels, 1u);
         UINT slice = Subresource / mips;
         if (slice < MAX2(r->array_size, 1u)) {
            const uint8_t *base = r->yuv_cpu + (size_t)slice * r->yuv_slice_pitch;
            const uint8_t *uv = base + (size_t)r->height * r->yuv_row_pitch;
            aurora_yuv_upload_planes_locked(dev, r, slice,
                                            base, r->yuv_row_pitch,
                                            uv, r->yuv_row_pitch,
                                            0u, 0u, r->width, r->height);
         }
      }
      aurora_unlock(dev);
      return;
   }

   if (r->cb_cpu) {
      aurora_lock(dev);
      if (r->cb_mapped_write) {
         r->cb_mapped_write = false;
         aurora_mark_cb_dirty_locked(dev, r);
      }
      aurora_unlock(dev);
      return;
   }
   if (!r->transfers)
      return;

   aurora_lock(dev);
   struct pipe_transfer *xfer = r->transfers[Subresource];
   if (xfer && r->d24_shadow && r->d24_shadow[Subresource]) {
      uint8_t *shadow = r->d24_shadow[Subresource];
      uint8_t *gpu = r->d24_gpu_ptr[Subresource];
      if ((xfer->usage & PIPE_MAP_WRITE) && gpu) {
         unsigned w = (unsigned)MAX2(xfer->box.width, 1);
         unsigned h = (unsigned)MAX2(xfer->box.height, 1);
         unsigned d = (unsigned)MAX2(xfer->box.depth, 1);
         size_t pitch = (size_t)w * 4u;
         size_t slice = pitch * h;
         for (unsigned z = 0; z < d; ++z)
            aurora_d24s8_to_z32s8(gpu + (size_t)z * xfer->layer_stride,
                                  xfer->stride, shadow + z * slice, pitch,
                                  w, h);
      }
      free(shadow);
      r->d24_shadow[Subresource] = NULL;
      r->d24_gpu_ptr[Subresource] = NULL;
   }
   if (xfer) {
      unsigned xfer_usage = xfer->usage;
      r->transfers[Subresource] = NULL;
      if (r->dim == D3D10DDIRESOURCE_BUFFER)
         dev->pctx->buffer_unmap(dev->pctx, xfer);
      else
         dev->pctx->texture_unmap(dev->pctx, xfer);
      if ((xfer_usage & PIPE_MAP_WRITE) && r->prsrc &&
          aurora_is_bc7_pipe_format(r->prsrc->format)) {
         r->bc7_has_reserved = true;
         aurora_mark_bc7_srv_dirty_locked(dev, r);
      }
      /* Pure CPU staging unmaps do not record GPU commands; avoid defeating
       * D3D11_1DDI_FLUSH_UNLESS_NO_COMMANDS on subsequent idle flushes. */
      if (r->usage != D3D10_DDI_USAGE_STAGING)
         dev->has_unflushed_work = true;
   }
   aurora_unlock(dev);
}

BOOL APIENTRY
aurora_ResourceIsStagingBusy(D3D10DDI_HDEVICE hDevice,
                             D3D10DDI_HRESOURCE hResource)
{
   struct aurora_device *dev = (struct aurora_device *)hDevice.pDrvPrivate;
   struct aurora_resource *r = (struct aurora_resource *)hResource.pDrvPrivate;
   if (!dev || !r || !dev->screen)
      return FALSE;
   aurora_lock(dev);
   BOOL busy = FALSE;
   if (dev->has_unflushed_work) {
      busy = TRUE;
   } else if (dev->last_flush_fence &&
              !dev->screen->fence_finish(dev->screen, dev->pctx,
                                         dev->last_flush_fence, 0)) {
      busy = TRUE;
   }
   aurora_unlock(dev);
   return busy;
}

static void
update_subresource_common(struct aurora_device *dev, struct aurora_resource *r,
                          UINT Subresource, const D3D10_DDI_BOX *pDstBox,
                          const VOID *pSysMemUP, UINT RowPitch, UINT DepthPitch,
                          UINT CopyFlags)
{
   if (!dev || !dev->pctx || !r || (!r->prsrc && !r->cb_cpu && !r->yuv_cpu) || !pSysMemUP)
      return;

   if (aurora_is_planar_yuv_format(r->dxgi_format)) {
      UINT mips = MAX2(r->mip_levels, 1u);
      UINT slice = Subresource / mips;
      if (slice < MAX2(r->array_size, 1u)) {
         uint32_t bpp = (r->dxgi_format == DXGI_FORMAT_P010) ? 2u : 1u;
         uint32_t x = pDstBox ? pDstBox->left : 0u;
         uint32_t y = pDstBox ? pDstBox->top : 0u;
         uint32_t cw = pDstBox ? (pDstBox->right - pDstBox->left) : r->width;
         uint32_t ch = pDstBox ? (pDstBox->bottom - pDstBox->top) : r->height;
         uint32_t sp = RowPitch ? RowPitch : cw * bpp;
         if (x < r->width && y < r->height) {
            uint32_t clamped_w = MIN2(cw, r->width - x);
            uint32_t clamped_h = MIN2(ch, r->height - y);
            aurora_lock(dev);
            if (r->prsrc && r->yuv_uv_prsrc) {
               const uint8_t *sy = (const uint8_t *)pSysMemUP;
               const uint8_t *suv = sy + (size_t)ch * sp;
               aurora_yuv_upload_planes_locked(dev, r, slice, sy, sp, suv, sp,
                                               x, y, clamped_w, clamped_h);
               r->yuv_gpu_dirty = true;
            } else if (r->yuv_cpu) {
               copy_yuv_slice(r->yuv_cpu + (size_t)slice * r->yuv_slice_pitch,
                              r->yuv_row_pitch, r->height,
                              (const uint8_t *)pSysMemUP, sp, ch,
                              clamped_w, clamped_h, bpp, x, y, 0u, 0u);
            }
            aurora_unlock(dev);
         }
      }
      return;
   }

   if (r->cb_cpu) {
      UINT offset = pDstBox ? pDstBox->left : 0u;
      UINT size = pDstBox ? (pDstBox->right - pDstBox->left) : r->width;
      if (offset < r->width && size > 0u) {
         if (size > r->width - offset)
            size = r->width - offset;
         aurora_lock(dev);
         memcpy(r->cb_cpu + offset, pSysMemUP, size);
         aurora_mark_cb_dirty_locked(dev, r);
         aurora_unlock(dev);
      }
      return;
   }

   unsigned map_flags = PIPE_MAP_WRITE;
   if (CopyFlags & D3D11_1DDI_COPY_DISCARD)
      map_flags |= PIPE_MAP_DISCARD_WHOLE_RESOURCE;
   else if (CopyFlags & D3D11_1DDI_COPY_NO_OVERWRITE)
      map_flags |= PIPE_MAP_UNSYNCHRONIZED;

   aurora_lock(dev);
   if (r->dim == D3D10DDIRESOURCE_BUFFER) {
      if (pDstBox &&
          (pDstBox->left >= pDstBox->right || pDstBox->left >= r->width)) {
         aurora_unlock(dev);
         return;
      }
      if (aurora_flush_pending_clears_for_res_locked(dev, r))
         map_flags &= ~PIPE_MAP_UNSYNCHRONIZED;
      UINT offset = pDstBox ? pDstBox->left : 0u;
      UINT size = pDstBox ? (pDstBox->right - pDstBox->left) : r->width;
      if (size > r->width - offset)
         size = r->width - offset;
      if (size > 0u) {
         if (!(CopyFlags & D3D11_1DDI_COPY_NO_OVERWRITE) &&
             offset == 0u && size == r->width) {
            /* Whole-buffer UpdateSubresource replaces every byte: mark
             * DISCARD_WHOLE_RESOURCE so agx_shadow skips uncached readback
             * copies, avoids promoting WC buffers to AGX_BO_WRITEBACK, and
             * never trips MAX_TOTAL_SHADOW_BYTES sync stalls. */
            map_flags |= PIPE_MAP_DISCARD_WHOLE_RESOURCE;
         }
         dev->pctx->buffer_subdata(dev->pctx, r->prsrc, map_flags,
                                   offset, size, pSysMemUP);
         dev->has_unflushed_work = true;
      }
   } else {
      UINT mips = MAX2(r->mip_levels, 1u);
      UINT level = Subresource % mips;
      UINT slice = Subresource / mips;
      UINT mip_w = u_minify(r->width, level);
      UINT mip_h = u_minify(r->height, level);
      UINT mip_d = (r->dim == D3D10DDIRESOURCE_TEXTURE3D) ? u_minify(r->depth, level) : 1u;
      struct pipe_box box;
      if (pDstBox) {
         /* Per D3D11 spec, an empty or inverted box on ANY axis (including
          * front >= back even on 1D/2D textures) is a silent no-op. */
         if (pDstBox->left >= pDstBox->right ||
             pDstBox->top >= pDstBox->bottom ||
             pDstBox->front >= pDstBox->back ||
             pDstBox->left >= mip_w || pDstBox->top >= mip_h ||
             pDstBox->front >= mip_d ||
             pDstBox->right > mip_w || pDstBox->bottom > mip_h ||
             pDstBox->back > mip_d) {
            aurora_unlock(dev);
            return;
         }
         box.x = (int)pDstBox->left;
         box.y = (int)pDstBox->top;
         box.z = (r->dim == D3D10DDIRESOURCE_TEXTURE3D)
                    ? (int)pDstBox->front : (int)slice;
         box.width = (int)(pDstBox->right - pDstBox->left);
         box.height = (int)(pDstBox->bottom - pDstBox->top);
         box.depth = (r->dim == D3D10DDIRESOURCE_TEXTURE3D)
                        ? (int)(pDstBox->back - pDstBox->front) : 1;
      } else {
         box.x = 0; box.y = 0;
         box.z = (r->dim == D3D10DDIRESOURCE_TEXTURE3D) ? 0 : (int)slice;
         box.width = (int)mip_w;
         box.height = (int)mip_h;
         box.depth = (int)mip_d;
         if (!(CopyFlags & D3D11_1DDI_COPY_NO_OVERWRITE) &&
             mips == 1u && r->array_size <= 1u)
            map_flags |= PIPE_MAP_DISCARD_WHOLE_RESOURCE;
      }
      if (box.width > 0 && box.height > 0 && box.depth > 0) {
         if (r->dim != D3D10DDIRESOURCE_TEXTURE3D &&
             !util_format_is_depth_or_stencil(r->prsrc->format) &&
             box.x == 0 && box.y == 0 &&
             (UINT)box.width >= mip_w && (UINT)box.height >= mip_h) {
            aurora_cancel_pending_clear_subres_locked(dev, r, false, level, slice);
         }
         bool flushed_clear = aurora_flush_pending_clears_for_res_locked(dev, r);
         if (flushed_clear ||
             ((map_flags & PIPE_MAP_UNSYNCHRONIZED) &&
              agx_resource_has_pending_writer(dev->pctx, r->prsrc))) {
            /* A deferred clear (including CreateResource zero-init) or an
             * active/in-flight GPU writer batch on this texture must complete
             * before a CPU texture_subdata writes into the BO; otherwise
             * PIPE_MAP_UNSYNCHRONIZED skips writer sync and the GPU clear/EOT
             * later overwrites the uploaded texels (e.g. DWM's 2048x8 D2D
             * brush LUT updated with D3D11_COPY_NO_OVERWRITE). */
            map_flags &= ~PIPE_MAP_UNSYNCHRONIZED;
         }
         if (aurora_res_is_d24s8_on_z32s8(r))
            aurora_d24s8_texture_subdata(dev->pctx, r->prsrc, level,
                                         map_flags, &box, pSysMemUP,
                                         RowPitch, DepthPitch);
         else {
            dev->pctx->texture_subdata(dev->pctx, r->prsrc, level, map_flags,
                                       &box, pSysMemUP, RowPitch, DepthPitch);
            if (aurora_is_bc7_pipe_format(r->prsrc->format) &&
                (r->bc7_has_reserved ||
                 aurora_bc7_data_has_reserved(pSysMemUP, &box,
                                              RowPitch, DepthPitch))) {
               r->bc7_has_reserved = true;
               aurora_mark_bc7_srv_dirty_locked(dev, r);
            }
         }
         dev->has_unflushed_work = true;
      }
   }
   aurora_unlock(dev);
}

void APIENTRY
aurora_ResourceUpdateSubresourceUP(D3D10DDI_HDEVICE hDevice,
                                   D3D10DDI_HRESOURCE hDstResource,
                                   UINT DstSubresource,
                                   const D3D10_DDI_BOX *pDstBox,
                                   const VOID *pSysMemUP,
                                   UINT RowPitch, UINT DepthPitch)
{
   AGX_PERF_SITE_SCOPE(AGX_PERF_SITE_UPDATE);
   update_subresource_common((struct aurora_device *)hDevice.pDrvPrivate,
                             (struct aurora_resource *)hDstResource.pDrvPrivate,
                             DstSubresource, pDstBox, pSysMemUP,
                             RowPitch, DepthPitch, 0u);
}

void APIENTRY
aurora_ResourceUpdateSubresourceUP_11_1(D3D10DDI_HDEVICE hDevice,
                                        D3D10DDI_HRESOURCE hDstResource,
                                        UINT DstSubresource,
                                        const D3D10_DDI_BOX *pDstBox,
                                        const VOID *pSysMemUP,
                                        UINT RowPitch, UINT DepthPitch,
                                        UINT CopyFlags)
{
   AGX_PERF_SITE_SCOPE(AGX_PERF_SITE_UPDATE);
   update_subresource_common((struct aurora_device *)hDevice.pDrvPrivate,
                             (struct aurora_resource *)hDstResource.pDrvPrivate,
                             DstSubresource, pDstBox, pSysMemUP,
                             RowPitch, DepthPitch, CopyFlags);
}

static DXGI_FORMAT
dxgi_format_copy_group(DXGI_FORMAT fmt)
{
   switch (fmt) {
   case DXGI_FORMAT_R32G32B32A32_TYPELESS:
   case DXGI_FORMAT_R32G32B32A32_FLOAT:
   case DXGI_FORMAT_R32G32B32A32_UINT:
   case DXGI_FORMAT_R32G32B32A32_SINT:
      return DXGI_FORMAT_R32G32B32A32_TYPELESS;
   case DXGI_FORMAT_R32G32B32_TYPELESS:
   case DXGI_FORMAT_R32G32B32_FLOAT:
   case DXGI_FORMAT_R32G32B32_UINT:
   case DXGI_FORMAT_R32G32B32_SINT:
      return DXGI_FORMAT_R32G32B32_TYPELESS;
   case DXGI_FORMAT_R16G16B16A16_TYPELESS:
   case DXGI_FORMAT_R16G16B16A16_FLOAT:
   case DXGI_FORMAT_R16G16B16A16_UNORM:
   case DXGI_FORMAT_R16G16B16A16_UINT:
   case DXGI_FORMAT_R16G16B16A16_SNORM:
   case DXGI_FORMAT_R16G16B16A16_SINT:
      return DXGI_FORMAT_R16G16B16A16_TYPELESS;
   case DXGI_FORMAT_R32G32_TYPELESS:
   case DXGI_FORMAT_R32G32_FLOAT:
   case DXGI_FORMAT_R32G32_UINT:
   case DXGI_FORMAT_R32G32_SINT:
      return DXGI_FORMAT_R32G32_TYPELESS;
   case DXGI_FORMAT_R32G8X24_TYPELESS:
   case DXGI_FORMAT_D32_FLOAT_S8X24_UINT:
   case DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS:
   case DXGI_FORMAT_X32_TYPELESS_G8X24_UINT:
      return DXGI_FORMAT_R32G8X24_TYPELESS;
   case DXGI_FORMAT_R10G10B10A2_TYPELESS:
   case DXGI_FORMAT_R10G10B10A2_UNORM:
   case DXGI_FORMAT_R10G10B10A2_UINT:
   case DXGI_FORMAT_R10G10B10_XR_BIAS_A2_UNORM:
      return DXGI_FORMAT_R10G10B10A2_TYPELESS;
   case DXGI_FORMAT_R8G8B8A8_TYPELESS:
   case DXGI_FORMAT_R8G8B8A8_UNORM:
   case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB:
   case DXGI_FORMAT_R8G8B8A8_UINT:
   case DXGI_FORMAT_R8G8B8A8_SNORM:
   case DXGI_FORMAT_R8G8B8A8_SINT:
      return DXGI_FORMAT_R8G8B8A8_TYPELESS;
   case DXGI_FORMAT_R16G16_TYPELESS:
   case DXGI_FORMAT_R16G16_FLOAT:
   case DXGI_FORMAT_R16G16_UNORM:
   case DXGI_FORMAT_R16G16_UINT:
   case DXGI_FORMAT_R16G16_SNORM:
   case DXGI_FORMAT_R16G16_SINT:
      return DXGI_FORMAT_R16G16_TYPELESS;
   case DXGI_FORMAT_R32_TYPELESS:
   case DXGI_FORMAT_D32_FLOAT:
   case DXGI_FORMAT_R32_FLOAT:
   case DXGI_FORMAT_R32_UINT:
   case DXGI_FORMAT_R32_SINT:
   case DXGI_FORMAT_R9G9B9E5_SHAREDEXP:
      return DXGI_FORMAT_R32_TYPELESS;
   case DXGI_FORMAT_R24G8_TYPELESS:
   case DXGI_FORMAT_D24_UNORM_S8_UINT:
   case DXGI_FORMAT_R24_UNORM_X8_TYPELESS:
   case DXGI_FORMAT_X24_TYPELESS_G8_UINT:
      return DXGI_FORMAT_R24G8_TYPELESS;
   case DXGI_FORMAT_R8G8_TYPELESS:
   case DXGI_FORMAT_R8G8_UNORM:
   case DXGI_FORMAT_R8G8_UINT:
   case DXGI_FORMAT_R8G8_SNORM:
   case DXGI_FORMAT_R8G8_SINT:
      return DXGI_FORMAT_R8G8_TYPELESS;
   case DXGI_FORMAT_R16_TYPELESS:
   case DXGI_FORMAT_R16_FLOAT:
   case DXGI_FORMAT_D16_UNORM:
   case DXGI_FORMAT_R16_UNORM:
   case DXGI_FORMAT_R16_UINT:
   case DXGI_FORMAT_R16_SNORM:
   case DXGI_FORMAT_R16_SINT:
      return DXGI_FORMAT_R16_TYPELESS;
   case DXGI_FORMAT_R8_TYPELESS:
   case DXGI_FORMAT_R8_UNORM:
   case DXGI_FORMAT_R8_UINT:
   case DXGI_FORMAT_R8_SNORM:
   case DXGI_FORMAT_R8_SINT:
      return DXGI_FORMAT_R8_TYPELESS;
   case DXGI_FORMAT_B8G8R8A8_TYPELESS:
   case DXGI_FORMAT_B8G8R8A8_UNORM:
   case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB:
      return DXGI_FORMAT_B8G8R8A8_TYPELESS;
   case DXGI_FORMAT_B8G8R8X8_TYPELESS:
   case DXGI_FORMAT_B8G8R8X8_UNORM:
   case DXGI_FORMAT_B8G8R8X8_UNORM_SRGB:
      return DXGI_FORMAT_B8G8R8X8_TYPELESS;
   case DXGI_FORMAT_BC1_TYPELESS:
   case DXGI_FORMAT_BC1_UNORM:
   case DXGI_FORMAT_BC1_UNORM_SRGB:
      return DXGI_FORMAT_BC1_TYPELESS;
   case DXGI_FORMAT_BC2_TYPELESS:
   case DXGI_FORMAT_BC2_UNORM:
   case DXGI_FORMAT_BC2_UNORM_SRGB:
      return DXGI_FORMAT_BC2_TYPELESS;
   case DXGI_FORMAT_BC3_TYPELESS:
   case DXGI_FORMAT_BC3_UNORM:
   case DXGI_FORMAT_BC3_UNORM_SRGB:
      return DXGI_FORMAT_BC3_TYPELESS;
   case DXGI_FORMAT_BC4_TYPELESS:
   case DXGI_FORMAT_BC4_UNORM:
   case DXGI_FORMAT_BC4_SNORM:
      return DXGI_FORMAT_BC4_TYPELESS;
   case DXGI_FORMAT_BC5_TYPELESS:
   case DXGI_FORMAT_BC5_UNORM:
   case DXGI_FORMAT_BC5_SNORM:
      return DXGI_FORMAT_BC5_TYPELESS;
   case DXGI_FORMAT_BC6H_TYPELESS:
   case DXGI_FORMAT_BC6H_UF16:
   case DXGI_FORMAT_BC6H_SF16:
      return DXGI_FORMAT_BC6H_TYPELESS;
   case DXGI_FORMAT_BC7_TYPELESS:
   case DXGI_FORMAT_BC7_UNORM:
   case DXGI_FORMAT_BC7_UNORM_SRGB:
      return DXGI_FORMAT_BC7_TYPELESS;
   default:
      return fmt;
   }
}

static bool
aurora_formats_copy_compatible(const struct aurora_resource *dst,
                               const struct aurora_resource *src)
{
   if (dst->dim == D3D10DDIRESOURCE_BUFFER && src->dim == D3D10DDIRESOURCE_BUFFER)
      return true;
   if (dst->dxgi_format == src->dxgi_format)
      return true;
   if (dxgi_format_copy_group(dst->dxgi_format) ==
       dxgi_format_copy_group(src->dxgi_format))
      return true;
   /* D3D10.1+ allows bit-exact copy between block-compressed BCn and
    * uncompressed 64-bit / 128-bit formats of matching block byte size. */
   if (dst->prsrc && src->prsrc) {
      bool dst_bc = util_format_is_compressed(dst->prsrc->format);
      bool src_bc = util_format_is_compressed(src->prsrc->format);
      if (dst_bc != src_bc &&
          util_format_get_blocksize(dst->prsrc->format) ==
          util_format_get_blocksize(src->prsrc->format))
         return true;
   }
   return false;
}

static bool
should_gpu_blit_copy(struct aurora_device *dev,
                     const struct aurora_resource *dst,
                     const struct aurora_resource *src,
                     UINT dst_lvl, UINT src_lvl, UINT dst_lyr, UINT src_lyr,
                     UINT depth)
{
   if (!dev || !dev->screen || !dst || !src || !dst->prsrc || !src->prsrc)
      return false;
   if (dst->dim != D3D10DDIRESOURCE_TEXTURE2D ||
       src->dim != D3D10DDIRESOURCE_TEXTURE2D)
      return false;
   if (dst->prsrc->nr_samples > 1 || src->prsrc->nr_samples > 1)
      return false;
   if (util_format_is_depth_or_stencil(dst->prsrc->format) ||
       util_format_is_depth_or_stencil(src->prsrc->format) ||
       util_format_is_compressed(dst->prsrc->format) ||
       util_format_is_compressed(src->prsrc->format))
      return false;
   /* D3D11 CopyResource/CopySubresourceRegion is strictly bit-exact: only use
    * GPU blit when the linear formats match (e.g. UNORM <-> UNORM_SRGB).
    * Cross-type copies (e.g. R8G8B8A8_UNORM_SRGB <-> R8G8B8A8_UINT) must go
    * through resource_copy_region so no float/int conversion occurs. */
   if (util_format_linear(dst->prsrc->format) !=
       util_format_linear(src->prsrc->format))
      return false;
   if (!dev->screen->is_format_supported(dev->screen, dst->prsrc->format,
                                         PIPE_TEXTURE_2D, 0, 0,
                                         PIPE_BIND_RENDER_TARGET) ||
       !dev->screen->is_format_supported(dev->screen, src->prsrc->format,
                                         PIPE_TEXTURE_2D, 0, 0,
                                         PIPE_BIND_SAMPLER_VIEW))
      return false;
   /* Shared and direct-scanout primaries always prefer GPU blit (NO_CPU_MAP). */
   if (src->is_shared || dst->is_shared ||
       src->is_direct_scanout || dst->is_direct_scanout)
      return true;
   /* Private 2D color copies on G17G: keep level-0 single-slice renderable/
    * samplable copies on the GPU instead of stalling + CPU detiling/retiling. */
   if (dst_lvl != 0u || src_lvl != 0u || dst_lyr != 0u || src_lyr != 0u || depth != 1u)
      return false;
   /* Allow GPU-side blit for 2D STAGING -> DEFAULT uploads (staging textures
    * already carry PIPE_BIND_SAMPLER_VIEW from build_pipe_template) to avoid
    * stalling the CPU on in-flight GPU work touching dst. Keep DEFAULT ->
    * STAGING readbacks on the existing path unless src is shared/scanout. */
   if (dst->usage == D3D10_DDI_USAGE_STAGING)
      return false;
   return true;
}

/* Same-layout integer format for a float format, so a GPU copy blit moves
 * bits instead of values (a float blit canonicalizes NaNs and may flush
 * denormals; D3D11 copies are bit-exact). */
static enum pipe_format
aurora_float_copy_view_format(enum pipe_format f)
{
   switch (f) {
   case PIPE_FORMAT_R16_FLOAT:          return PIPE_FORMAT_R16_UINT;
   case PIPE_FORMAT_R16G16_FLOAT:       return PIPE_FORMAT_R16G16_UINT;
   case PIPE_FORMAT_R16G16B16A16_FLOAT: return PIPE_FORMAT_R16G16B16A16_UINT;
   case PIPE_FORMAT_R32_FLOAT:          return PIPE_FORMAT_R32_UINT;
   case PIPE_FORMAT_R32G32_FLOAT:       return PIPE_FORMAT_R32G32_UINT;
   case PIPE_FORMAT_R32G32B32A32_FLOAT: return PIPE_FORMAT_R32G32B32A32_UINT;
   default:                             return PIPE_FORMAT_NONE;
   }
}

static void
gpu_blit_2d_locked(struct aurora_device *dev, struct pipe_resource *dst,
                   unsigned dst_lvl, unsigned dstx, unsigned dsty, unsigned dstz,
                   struct pipe_resource *src, unsigned src_lvl,
                   const struct pipe_box *box)
{
   enum pipe_format dst_fmt = dst->format;
   enum pipe_format src_fmt = src->format;
   /* D3D11 CopyResource / CopySubresourceRegion is a bit-exact copy (never an
    * sRGB<->linear gamma conversion). Use the linear view formats when either
    * side is sRGB so copies stay bit-exact and GPU-accelerated on G17G. */
   if (util_format_is_srgb(dst_fmt) || util_format_is_srgb(src_fmt)) {
      enum pipe_format lin_dst = util_format_linear(dst_fmt);
      enum pipe_format lin_src = util_format_linear(src_fmt);
      if (dev->screen &&
          dev->screen->is_format_supported(dev->screen, lin_dst,
                                           PIPE_TEXTURE_2D, 0, 0,
                                           PIPE_BIND_RENDER_TARGET) &&
          dev->screen->is_format_supported(dev->screen, lin_src,
                                           PIPE_TEXTURE_2D, 0, 0,
                                           PIPE_BIND_SAMPLER_VIEW)) {
         dst_fmt = lin_dst;
         src_fmt = lin_src;
      }
   }
   /* Float formats: copy through the matching UINT view. Presentation
    * surfaces (shared / scanout / display target, i.e. DWM's swapchain
    * buffers) keep the float path unchanged. */
   const unsigned present_binds =
      PIPE_BIND_SHARED | PIPE_BIND_SCANOUT | PIPE_BIND_DISPLAY_TARGET;
   if (dst_fmt == src_fmt && !(dst->bind & present_binds) &&
       !(src->bind & present_binds)) {
      enum pipe_format ui = aurora_float_copy_view_format(dst_fmt);
      if (ui != PIPE_FORMAT_NONE && dev->screen &&
          dev->screen->is_format_supported(dev->screen, ui, PIPE_TEXTURE_2D,
                                           0, 0, PIPE_BIND_RENDER_TARGET) &&
          dev->screen->is_format_supported(dev->screen, ui, PIPE_TEXTURE_2D,
                                           0, 0, PIPE_BIND_SAMPLER_VIEW)) {
         dst_fmt = ui;
         src_fmt = ui;
      }
   }

   struct pipe_blit_info info;
   memset(&info, 0, sizeof(info));
   info.dst.resource = dst;
   info.dst.level = dst_lvl;
   info.dst.format = dst_fmt;
   info.dst.box.x = (int)dstx;
   info.dst.box.y = (int)dsty;
   info.dst.box.z = (int)dstz;
   info.dst.box.width = box->width;
   info.dst.box.height = box->height;
   info.dst.box.depth = box->depth;

   info.src.resource = src;
   info.src.level = src_lvl;
   info.src.format = src_fmt;
   info.src.box = *box;

   info.mask = PIPE_MASK_RGBA;
   info.filter = PIPE_TEX_FILTER_NEAREST;
   dev->pctx->blit(dev->pctx, &info);
   dev->has_unflushed_work = true;
}

void APIENTRY
aurora_ResourceCopy(D3D10DDI_HDEVICE hDevice, D3D10DDI_HRESOURCE hDst,
                    D3D10DDI_HRESOURCE hSrc)
{
   AGX_PERF_SITE_SCOPE(AGX_PERF_SITE_COPY);
   struct aurora_device *dev = (struct aurora_device *)hDevice.pDrvPrivate;
   struct aurora_resource *dst = (struct aurora_resource *)hDst.pDrvPrivate;
   struct aurora_resource *src = (struct aurora_resource *)hSrc.pDrvPrivate;
   if (!dev || !dev->pctx || !dst || !src)
      return;

   if (aurora_is_planar_yuv_format(dst->dxgi_format) &&
       aurora_is_planar_yuv_format(src->dxgi_format)) {
      uint32_t bpp = (dst->dxgi_format == DXGI_FORMAT_P010) ? 2u : 1u;
      UINT layers = MIN2(MAX2(dst->array_size, 1u), MAX2(src->array_size, 1u));
      uint32_t cw = MIN2(dst->width, src->width);
      uint32_t ch = MIN2(dst->height, src->height);
      aurora_lock(dev);
      if (dst->prsrc && dst->yuv_uv_prsrc && src->prsrc && src->yuv_uv_prsrc) {
         aurora_flush_pending_clears_for_res_locked(dev, src);
         aurora_flush_pending_clears_for_res_locked(dev, dst);
         uint32_t uv_cw = MIN2(dst->yuv_uv_prsrc->width0, src->yuv_uv_prsrc->width0);
         uint32_t uv_ch = MIN2(dst->yuv_uv_prsrc->height0, src->yuv_uv_prsrc->height0);
         for (UINT s = 0; s < layers; ++s) {
            struct pipe_box ybox = {
               .x = 0, .y = 0, .z = (int)s,
               .width = (int)cw, .height = (int)ch, .depth = 1,
            };
            struct pipe_box uvbox = {
               .x = 0, .y = 0, .z = (int)s,
               .width = (int)uv_cw, .height = (int)uv_ch, .depth = 1,
            };
            gpu_blit_2d_locked(dev, dst->prsrc, 0, 0, 0, s, src->prsrc, 0, &ybox);
            gpu_blit_2d_locked(dev, dst->yuv_uv_prsrc, 0, 0, 0, s, src->yuv_uv_prsrc, 0, &uvbox);
         }
         aurora_yuv_mark_slice_gpu_use_locked(dev, src, 0u, layers);
         aurora_yuv_mark_slice_gpu_use_locked(dev, dst, 0u, layers);
         dst->yuv_gpu_dirty = true;
         dst->yuv_ever_gpu_written = true;
      } else if (src->prsrc && src->yuv_uv_prsrc && dst->yuv_cpu) {
         for (UINT s = 0; s < layers; ++s) {
            yuv_read_gpu_region_to_buf_locked(
               dev, src, s,
               dst->yuv_cpu + (size_t)s * dst->yuv_slice_pitch,
               dst->yuv_row_pitch, dst->height,
               0u, 0u, 0u, 0u, cw, ch);
         }
      } else if (dst->prsrc && dst->yuv_uv_prsrc && src->yuv_cpu) {
         for (UINT s = 0; s < layers; ++s) {
            const uint8_t *base = src->yuv_cpu + (size_t)s * src->yuv_slice_pitch;
            const uint8_t *uv = base + (size_t)src->height * src->yuv_row_pitch;
            aurora_yuv_upload_planes_locked(dev, dst, s,
                                            base, src->yuv_row_pitch,
                                            uv, src->yuv_row_pitch,
                                            0u, 0u, cw, ch);
         }
         dst->yuv_gpu_dirty = true;
      } else if (dst->yuv_cpu && src->yuv_cpu) {
         for (UINT s = 0; s < layers; ++s) {
            copy_yuv_slice(dst->yuv_cpu + (size_t)s * dst->yuv_slice_pitch,
                           dst->yuv_row_pitch, dst->height,
                           src->yuv_cpu + (size_t)s * src->yuv_slice_pitch,
                           src->yuv_row_pitch, src->height,
                           cw, ch, bpp, 0u, 0u, 0u, 0u);
         }
      }
      aurora_unlock(dev);
      return;
   }

   if (dst->cb_cpu || src->cb_cpu) {
      UINT bytes = MIN2(dst->width, src->width);
      if (bytes == 0u)
         return;
      aurora_lock(dev);
      if (dst->cb_cpu && src->cb_cpu) {
         memcpy(dst->cb_cpu, src->cb_cpu, bytes);
         aurora_mark_cb_dirty_locked(dev, dst);
      } else if (src->cb_cpu && dst->prsrc) {
         unsigned flags = PIPE_MAP_WRITE;
         if (bytes == dst->width)
            flags |= PIPE_MAP_DISCARD_WHOLE_RESOURCE;
         dev->pctx->buffer_subdata(dev->pctx, dst->prsrc, flags,
                                   0, bytes, src->cb_cpu);
         dev->has_unflushed_work = true;
      } else if (dst->cb_cpu && src->prsrc) {
         struct pipe_transfer *xfer = NULL;
         struct pipe_box box = { .x = 0, .y = 0, .z = 0,
                                 .width = (int)bytes, .height = 1, .depth = 1 };
         void *ptr = dev->pctx->buffer_map(dev->pctx, src->prsrc, 0,
                                           PIPE_MAP_READ, &box, &xfer);
         if (ptr && xfer) {
            memcpy(dst->cb_cpu, ptr, bytes);
            dev->pctx->buffer_unmap(dev->pctx, xfer);
            aurora_mark_cb_dirty_locked(dev, dst);
         }
      }
      aurora_unlock(dev);
      return;
   }
   if (!dst->prsrc || !src->prsrc)
      return;
   if (!aurora_formats_copy_compatible(dst, src))
      return;

   aurora_lock(dev);
   aurora_flush_pending_clears_for_res_locked(dev, src);
   if (dst != src && dst->dim != D3D10DDIRESOURCE_BUFFER &&
       src->width >= dst->width && src->height >= dst->height &&
       MAX2(src->mip_levels, 1u) >= MAX2(dst->mip_levels, 1u) &&
       ((dst->dim == D3D10DDIRESOURCE_TEXTURE3D)
           ? (src->depth >= dst->depth)
           : (MAX2(src->array_size, 1u) >= MAX2(dst->array_size, 1u)))) {
      aurora_cancel_pending_clears_for_res_locked(dev, dst);
   } else {
      aurora_flush_pending_clears_for_res_locked(dev, dst);
   }
   if (dst->dim == D3D10DDIRESOURCE_BUFFER) {
      struct pipe_box box = { .x = 0, .y = 0, .z = 0,
                              .width = (int)MIN2(dst->width, src->width),
                              .height = 1, .depth = 1 };
      dev->pctx->resource_copy_region(dev->pctx, dst->prsrc, 0, 0, 0, 0,
                                      src->prsrc, 0, &box);
      dev->has_unflushed_work = true;
   } else {
      UINT mips = MIN2(MAX2(dst->mip_levels, 1u), MAX2(src->mip_levels, 1u));
      UINT layers = (dst->dim == D3D10DDIRESOURCE_TEXTURE3D)
                       ? 1u : MIN2(MAX2(dst->array_size, 1u), MAX2(src->array_size, 1u));
      for (UINT m = 0; m < mips; ++m) {
         struct pipe_box box = {
            .x = 0, .y = 0, .z = 0,
            .width = (int)u_minify(src->width, m),
            .height = (int)u_minify(src->height, m),
            .depth = (dst->dim == D3D10DDIRESOURCE_TEXTURE3D)
                        ? (int)u_minify(src->depth, m) : (int)layers,
         };
         if (should_gpu_blit_copy(dev, dst, src, m, m, 0u, 0u, (UINT)box.depth)) {
            gpu_blit_2d_locked(dev, dst->prsrc, m, 0, 0, 0, src->prsrc, m, &box);
         } else {
            dev->pctx->resource_copy_region(dev->pctx, dst->prsrc, m, 0, 0, 0,
                                            src->prsrc, m, &box);
            dev->has_unflushed_work = true;
         }
      }
      if (aurora_is_bc7_pipe_format(dst->prsrc->format) &&
          (dst->bc7_has_reserved || src->bc7_has_reserved ||
           !aurora_is_bc7_pipe_format(src->prsrc->format))) {
         dst->bc7_has_reserved = true;
         aurora_mark_bc7_srv_dirty_locked(dev, dst);
      }
   }
   aurora_unlock(dev);
}

void APIENTRY
aurora_ResourceCopyRegion(D3D10DDI_HDEVICE hDevice, D3D10DDI_HRESOURCE hDst,
                          UINT DstSubresource, UINT DstX, UINT DstY, UINT DstZ,
                          D3D10DDI_HRESOURCE hSrc, UINT SrcSubresource,
                          const D3D10_DDI_BOX *pSrcBox)
{
   AGX_PERF_SITE_SCOPE(AGX_PERF_SITE_COPY);
   struct aurora_device *dev = (struct aurora_device *)hDevice.pDrvPrivate;
   struct aurora_resource *dst = (struct aurora_resource *)hDst.pDrvPrivate;
   struct aurora_resource *src = (struct aurora_resource *)hSrc.pDrvPrivate;
   if (!dev || !dev->pctx || !dst || !src)
      return;
   /* An empty or inverted source box on any axis is a no-op for every
    * resource type, buffers included (D3D11 CopySubresourceRegion). */
   if (pSrcBox && (pSrcBox->left >= pSrcBox->right ||
                   pSrcBox->top >= pSrcBox->bottom ||
                   pSrcBox->front >= pSrcBox->back))
      return;

   if (aurora_is_planar_yuv_format(dst->dxgi_format) &&
       aurora_is_planar_yuv_format(src->dxgi_format)) {
      UINT dst_mips = MAX2(dst->mip_levels, 1u);
      UINT src_mips = MAX2(src->mip_levels, 1u);
      UINT dst_lyr = DstSubresource / dst_mips;
      UINT src_lyr = SrcSubresource / src_mips;
      if (dst_lyr < MAX2(dst->array_size, 1u) && src_lyr < MAX2(src->array_size, 1u)) {
         uint32_t bpp = (dst->dxgi_format == DXGI_FORMAT_P010) ? 2u : 1u;
         uint32_t sx = pSrcBox ? pSrcBox->left : 0u;
         uint32_t sy = pSrcBox ? pSrcBox->top : 0u;
         uint32_t cw = pSrcBox ? (pSrcBox->right - pSrcBox->left) : src->width;
         uint32_t ch = pSrcBox ? (pSrcBox->bottom - pSrcBox->top) : src->height;
         if (sx < src->width && sy < src->height && DstX < dst->width && DstY < dst->height) {
            cw = MIN2(cw, MIN2(src->width - sx, dst->width - DstX));
            ch = MIN2(ch, MIN2(src->height - sy, dst->height - DstY));
            if (cw > 0u && ch > 0u) {
               aurora_lock(dev);
               if (dst->prsrc && dst->yuv_uv_prsrc && src->prsrc && src->yuv_uv_prsrc) {
                  aurora_flush_pending_clears_for_res_locked(dev, src);
                  aurora_flush_pending_clears_for_res_locked(dev, dst);
                  struct pipe_box ybox = {
                     .x = (int)sx, .y = (int)sy, .z = (int)src_lyr,
                     .width = (int)cw, .height = (int)ch, .depth = 1,
                  };
                  gpu_blit_2d_locked(dev, dst->prsrc, 0, DstX, DstY, dst_lyr,
                                     src->prsrc, 0, &ybox);
                  uint32_t suv_x = sx / 2u;
                  uint32_t suv_y = sy / 2u;
                  uint32_t duv_x = DstX / 2u;
                  uint32_t duv_y = DstY / 2u;
                  if (suv_x < src->yuv_uv_prsrc->width0 &&
                      suv_y < src->yuv_uv_prsrc->height0 &&
                      duv_x < dst->yuv_uv_prsrc->width0 &&
                      duv_y < dst->yuv_uv_prsrc->height0) {
                     uint32_t uv_cw = MIN2(MAX2((cw + 1u) / 2u, 1u),
                                           MIN2(src->yuv_uv_prsrc->width0 - suv_x,
                                                dst->yuv_uv_prsrc->width0 - duv_x));
                     uint32_t uv_ch = MIN2(MAX2((ch + 1u) / 2u, 1u),
                                           MIN2(src->yuv_uv_prsrc->height0 - suv_y,
                                                dst->yuv_uv_prsrc->height0 - duv_y));
                     if (uv_cw > 0u && uv_ch > 0u) {
                        struct pipe_box uvbox = {
                           .x = (int)suv_x, .y = (int)suv_y, .z = (int)src_lyr,
                           .width = (int)uv_cw, .height = (int)uv_ch, .depth = 1,
                        };
                        gpu_blit_2d_locked(dev, dst->yuv_uv_prsrc, 0, duv_x, duv_y, dst_lyr,
                                           src->yuv_uv_prsrc, 0, &uvbox);
                     }
                  }
                  aurora_yuv_mark_slice_gpu_use_locked(dev, src, src_lyr, 1u);
                  aurora_yuv_mark_slice_gpu_use_locked(dev, dst, dst_lyr, 1u);
                  dst->yuv_gpu_dirty = true;
                  dst->yuv_ever_gpu_written = true;
               } else if (src->prsrc && src->yuv_uv_prsrc && dst->yuv_cpu) {
                  yuv_read_gpu_region_to_buf_locked(
                     dev, src, src_lyr,
                     dst->yuv_cpu + (size_t)dst_lyr * dst->yuv_slice_pitch,
                     dst->yuv_row_pitch, dst->height,
                     DstX, DstY, sx, sy, cw, ch);
               } else if (dst->prsrc && dst->yuv_uv_prsrc && src->yuv_cpu) {
                  const uint8_t *sbase = src->yuv_cpu + (size_t)src_lyr * src->yuv_slice_pitch;
                  const uint8_t *sy_ptr = sbase + (size_t)sy * src->yuv_row_pitch + (size_t)sx * bpp;
                  const uint8_t *suv_ptr = sbase + (size_t)src->height * src->yuv_row_pitch +
                                           (size_t)(sy / 2u) * src->yuv_row_pitch +
                                           (size_t)(sx & ~1u) * bpp;
                  aurora_yuv_upload_planes_locked(dev, dst, dst_lyr,
                                                  sy_ptr, src->yuv_row_pitch,
                                                  suv_ptr, src->yuv_row_pitch,
                                                  DstX, DstY, cw, ch);
                  dst->yuv_gpu_dirty = true;
               } else if (dst->yuv_cpu && src->yuv_cpu) {
                  copy_yuv_slice(dst->yuv_cpu + (size_t)dst_lyr * dst->yuv_slice_pitch,
                                 dst->yuv_row_pitch, dst->height,
                                 src->yuv_cpu + (size_t)src_lyr * src->yuv_slice_pitch,
                                 src->yuv_row_pitch, src->height,
                                 cw, ch, bpp, DstX, DstY, sx, sy);
               }
               aurora_unlock(dev);
            }
         }
      }
      return;
   }

   if (dst->cb_cpu || src->cb_cpu) {
      UINT src_off = pSrcBox ? pSrcBox->left : 0u;
      UINT bytes = pSrcBox ? (pSrcBox->right - pSrcBox->left) : src->width;
      if (src_off >= src->width || DstX >= dst->width || bytes == 0u)
         return;
      if (bytes > src->width - src_off)
         bytes = src->width - src_off;
      if (bytes > dst->width - DstX)
         bytes = dst->width - DstX;
      aurora_lock(dev);
      if (dst->cb_cpu && src->cb_cpu) {
         memmove(dst->cb_cpu + DstX, src->cb_cpu + src_off, bytes);
         aurora_mark_cb_dirty_locked(dev, dst);
      } else if (src->cb_cpu && dst->prsrc) {
         unsigned flags = PIPE_MAP_WRITE;
         if (DstX == 0u && bytes == dst->width)
            flags |= PIPE_MAP_DISCARD_WHOLE_RESOURCE;
         dev->pctx->buffer_subdata(dev->pctx, dst->prsrc, flags,
                                   DstX, bytes, src->cb_cpu + src_off);
         dev->has_unflushed_work = true;
      } else if (dst->cb_cpu && src->prsrc) {
         struct pipe_transfer *xfer = NULL;
         struct pipe_box box = { .x = (int)src_off, .y = 0, .z = 0,
                                 .width = (int)bytes, .height = 1, .depth = 1 };
         void *ptr = dev->pctx->buffer_map(dev->pctx, src->prsrc, 0,
                                           PIPE_MAP_READ, &box, &xfer);
         if (ptr && xfer) {
            memcpy(dst->cb_cpu + DstX, ptr, bytes);
            dev->pctx->buffer_unmap(dev->pctx, xfer);
            aurora_mark_cb_dirty_locked(dev, dst);
         }
      }
      aurora_unlock(dev);
      return;
   }
   if (!dst->prsrc || !src->prsrc)
      return;
   if (!aurora_formats_copy_compatible(dst, src))
      return;

   UINT dst_mips = MAX2(dst->mip_levels, 1u);
   UINT src_mips = MAX2(src->mip_levels, 1u);
   UINT dst_lvl = (dst->dim == D3D10DDIRESOURCE_BUFFER) ? 0u : (DstSubresource % dst_mips);
   UINT dst_lyr = (dst->dim == D3D10DDIRESOURCE_BUFFER || dst->dim == D3D10DDIRESOURCE_TEXTURE3D)
                     ? DstZ : (DstSubresource / dst_mips);
   UINT src_lvl = (src->dim == D3D10DDIRESOURCE_BUFFER) ? 0u : (SrcSubresource % src_mips);
   UINT src_lyr = (src->dim == D3D10DDIRESOURCE_BUFFER || src->dim == D3D10DDIRESOURCE_TEXTURE3D)
                     ? 0u : (SrcSubresource / src_mips);

   UINT src_w = u_minify(src->width, src_lvl);
   UINT src_h = (src->dim == D3D10DDIRESOURCE_BUFFER) ? 1u : u_minify(src->height, src_lvl);
   UINT src_d = (src->dim == D3D10DDIRESOURCE_TEXTURE3D) ? u_minify(src->depth, src_lvl) : 1u;

   struct pipe_box box;
   if (pSrcBox) {
      if (src->dim == D3D10DDIRESOURCE_BUFFER) {
         if (pSrcBox->left >= pSrcBox->right || pSrcBox->left >= src_w)
            return;
         box.x = (int)pSrcBox->left;
         box.y = 0;
         box.z = 0;
         box.width = (int)MIN2(pSrcBox->right - pSrcBox->left, src_w - pSrcBox->left);
         box.height = 1;
         box.depth = 1;
      } else {
         /* Per D3D11 spec, an empty/inverted box on any axis (including
          * front >= back on 1D/2D textures) is a silent no-op. */
         if (pSrcBox->left >= pSrcBox->right ||
             pSrcBox->top >= pSrcBox->bottom ||
             pSrcBox->front >= pSrcBox->back ||
             pSrcBox->left >= src_w || pSrcBox->top >= src_h ||
             pSrcBox->front >= src_d)
            return;
         box.x = (int)pSrcBox->left;
         box.y = (int)pSrcBox->top;
         box.z = (src->dim == D3D10DDIRESOURCE_TEXTURE3D)
                    ? (int)pSrcBox->front : (int)src_lyr;
         box.width = (int)MIN2(pSrcBox->right - pSrcBox->left, src_w - pSrcBox->left);
         box.height = (int)MIN2(pSrcBox->bottom - pSrcBox->top, src_h - pSrcBox->top);
         box.depth = (src->dim == D3D10DDIRESOURCE_TEXTURE3D)
                        ? (int)MIN2(pSrcBox->back - pSrcBox->front, src_d - pSrcBox->front)
                        : 1;
      }
   } else {
      box.x = 0; box.y = 0; box.z = (int)src_lyr;
      box.width = (int)src_w;
      box.height = (int)src_h;
      box.depth = (int)src_d;
   }
   if (box.width <= 0 || box.height <= 0 || box.depth <= 0)
      return;

   /* Per D3D11 spec, partial CopySubresourceRegion on a depth/stencil resource
    * is invalid (must copy the whole subresource at dst (0,0,0)). */
   bool any_ds =
      (src->bind_flags & D3D10_DDI_BIND_DEPTH_STENCIL) != 0u ||
      (dst->bind_flags & D3D10_DDI_BIND_DEPTH_STENCIL) != 0u ||
      util_format_is_depth_or_stencil(src->prsrc->format) ||
      util_format_is_depth_or_stencil(dst->prsrc->format);
   if (any_ds && src->dim != D3D10DDIRESOURCE_BUFFER) {
      if (DstX != 0u || DstY != 0u || DstZ != 0u ||
          box.x != 0 || box.y != 0 ||
          (src->dim == D3D10DDIRESOURCE_TEXTURE3D && box.z != 0) ||
          (UINT)box.width != src_w || (UINT)box.height != src_h ||
          (UINT)box.depth != src_d)
         return;
   }

   aurora_lock(dev);
   aurora_flush_pending_clears_for_res_locked(dev, src);
   if (dst != src && dst->dim != D3D10DDIRESOURCE_BUFFER && !any_ds &&
       DstX == 0u && DstY == 0u && box.depth == 1 &&
       (UINT)box.width >= u_minify(dst->width, dst_lvl) &&
       (UINT)box.height >= u_minify(dst->height, dst_lvl)) {
      aurora_cancel_pending_clear_subres_locked(dev, dst, false, dst_lvl, dst_lyr);
   }
   aurora_flush_pending_clears_for_res_locked(dev, dst);
   if (should_gpu_blit_copy(dev, dst, src, dst_lvl, src_lvl, dst_lyr,
                            (UINT)box.z, (UINT)box.depth)) {
      const bool same_subresource =
         dst->prsrc == src->prsrc && dst_lvl == src_lvl &&
         dst_lyr < (UINT)box.z + (UINT)box.depth &&
         (UINT)box.z < dst_lyr + (UINT)box.depth;
      struct pipe_resource *tmp = NULL;
      if (same_subresource && dev->screen && box.width > 0 && box.height > 0 &&
          box.depth > 0) {
         struct pipe_resource tmpl;
         memset(&tmpl, 0, sizeof(tmpl));
         tmpl.target = (box.depth > 1) ? PIPE_TEXTURE_2D_ARRAY : PIPE_TEXTURE_2D;
         tmpl.format = dst->prsrc->format;
         tmpl.width0 = (unsigned)box.width;
         tmpl.height0 = (unsigned)box.height;
         tmpl.depth0 = 1u;
         tmpl.array_size = (unsigned)box.depth;
         tmpl.usage = PIPE_USAGE_DEFAULT;
         tmpl.bind = PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW;
         tmp = dev->screen->resource_create(dev->screen, &tmpl);
      }
      if (tmp) {
         struct pipe_box tmp_box = {
            .x = 0, .y = 0, .z = 0,
            .width = box.width, .height = box.height, .depth = box.depth,
         };
         gpu_blit_2d_locked(dev, tmp, 0, 0, 0, 0, src->prsrc, src_lvl, &box);
         gpu_blit_2d_locked(dev, dst->prsrc, dst_lvl, DstX, DstY, dst_lyr,
                            tmp, 0, &tmp_box);
         pipe_resource_reference(&tmp, NULL);
      } else {
         gpu_blit_2d_locked(dev, dst->prsrc, dst_lvl, DstX, DstY, dst_lyr,
                            src->prsrc, src_lvl, &box);
      }
   } else {
      dev->pctx->resource_copy_region(dev->pctx, dst->prsrc, dst_lvl,
                                      DstX, DstY, dst_lyr,
                                      src->prsrc, src_lvl, &box);
      dev->has_unflushed_work = true;
   }
   if (aurora_is_bc7_pipe_format(dst->prsrc->format) &&
       (dst->bc7_has_reserved || src->bc7_has_reserved ||
        !aurora_is_bc7_pipe_format(src->prsrc->format))) {
      dst->bc7_has_reserved = true;
      aurora_mark_bc7_srv_dirty_locked(dev, dst);
   }
   aurora_unlock(dev);
}

void APIENTRY
aurora_ResourceCopyRegion_11_1(D3D10DDI_HDEVICE hDevice, D3D10DDI_HRESOURCE hDst,
                               UINT DstSubresource, UINT DstX, UINT DstY, UINT DstZ,
                               D3D10DDI_HRESOURCE hSrc, UINT SrcSubresource,
                               const D3D10_DDI_BOX *pSrcBox, UINT CopyFlags)
{
   AGX_PERF_SITE_SCOPE(AGX_PERF_SITE_COPY);
   (void)CopyFlags;
   aurora_ResourceCopyRegion(hDevice, hDst, DstSubresource, DstX, DstY, DstZ,
                             hSrc, SrcSubresource, pSrcBox);
}

void APIENTRY
aurora_ResourceResolveSubresource(D3D10DDI_HDEVICE hDevice,
                                  D3D10DDI_HRESOURCE hDst, UINT DstSubresource,
                                  D3D10DDI_HRESOURCE hSrc, UINT SrcSubresource,
                                  DXGI_FORMAT ResolveFormat)
{
   AGX_PERF_SITE_SCOPE(AGX_PERF_SITE_COPY);
   struct aurora_device *dev = (struct aurora_device *)hDevice.pDrvPrivate;
   struct aurora_resource *dst = (struct aurora_resource *)hDst.pDrvPrivate;
   struct aurora_resource *src = (struct aurora_resource *)hSrc.pDrvPrivate;
   if (!dev || !dev->pctx || !dst || !src || !dst->prsrc || !src->prsrc)
      return;

   enum pipe_format pf = aurora_dxgi_to_pipe_format(ResolveFormat);
   if (pf == PIPE_FORMAT_NONE)
      pf = dst->prsrc->format;

   UINT dst_mips = MAX2(dst->mip_levels, 1u);
   UINT src_mips = MAX2(src->mip_levels, 1u);
   UINT dst_lvl = DstSubresource % dst_mips;
   UINT dst_lyr = DstSubresource / dst_mips;
   UINT src_lvl = SrcSubresource % src_mips;
   UINT src_lyr = SrcSubresource / src_mips;

   struct pipe_blit_info info;
   memset(&info, 0, sizeof(info));
   info.dst.resource = dst->prsrc;
   info.dst.level = dst_lvl;
   info.dst.format = pf;
   info.dst.box.z = (int)dst_lyr;
   info.dst.box.width = (int)u_minify(dst->width, dst_lvl);
   info.dst.box.height = (int)u_minify(dst->height, dst_lvl);
   info.dst.box.depth = 1;

   info.src.resource = src->prsrc;
   info.src.level = src_lvl;
   info.src.format = pf;
   info.src.box.z = (int)src_lyr;
   info.src.box.width = (int)u_minify(src->width, src_lvl);
   info.src.box.height = (int)u_minify(src->height, src_lvl);
   info.src.box.depth = 1;

   info.mask = PIPE_MASK_RGBA;
   info.filter = PIPE_TEX_FILTER_NEAREST;

   aurora_lock(dev);
   aurora_flush_pending_clears_for_res_locked(dev, src);
   aurora_flush_pending_clears_for_res_locked(dev, dst);
   dev->pctx->blit(dev->pctx, &info);
   dev->has_unflushed_work = true;
   aurora_unlock(dev);
}

/* The runtime routes CopyResource between reinterpret-compatible formats of
 * different typeless families (BCn <-> 64/128-bit uncompressed) here. Like
 * ResourceConvertRegion it is a whole-resource bit copy, never a resolve or a
 * value conversion: a blit cannot render into a BC destination at all. */
void APIENTRY
aurora_ResourceConvert(D3D10DDI_HDEVICE hDevice, D3D10DDI_HRESOURCE hDst,
                       D3D10DDI_HRESOURCE hSrc)
{
   AGX_PERF_SITE_SCOPE(AGX_PERF_SITE_COPY);
   aurora_ResourceCopy(hDevice, hDst, hSrc);
}

void APIENTRY
aurora_ResourceConvertRegion(D3D10DDI_HDEVICE hDevice, D3D10DDI_HRESOURCE hDst,
                             UINT DstSubresource, UINT DstX, UINT DstY, UINT DstZ,
                             D3D10DDI_HRESOURCE hSrc, UINT SrcSubresource,
                             const D3D10_DDI_BOX *pSrcBox)
{
   AGX_PERF_SITE_SCOPE(AGX_PERF_SITE_COPY);
   aurora_ResourceCopyRegion(hDevice, hDst, DstSubresource, DstX, DstY, DstZ,
                             hSrc, SrcSubresource, pSrcBox);
}

void APIENTRY
aurora_ResourceConvertRegion_11_1(D3D10DDI_HDEVICE hDevice, D3D10DDI_HRESOURCE hDst,
                                  UINT DstSubresource, UINT DstX, UINT DstY, UINT DstZ,
                                  D3D10DDI_HRESOURCE hSrc, UINT SrcSubresource,
                                  const D3D10_DDI_BOX *pSrcBox, UINT CopyFlags)
{
   AGX_PERF_SITE_SCOPE(AGX_PERF_SITE_COPY);
   aurora_ResourceCopyRegion_11_1(hDevice, hDst, DstSubresource, DstX, DstY, DstZ,
                                  hSrc, SrcSubresource, pSrcBox, CopyFlags);
}

void APIENTRY
aurora_ResourceReadAfterWriteHazard(D3D10DDI_HDEVICE hDevice, D3D10DDI_HRESOURCE hRes)
{
   struct aurora_device *dev = (struct aurora_device *)hDevice.pDrvPrivate;
   struct aurora_resource *res = (struct aurora_resource *)hRes.pDrvPrivate;
   /* Asahi tracks coherent render-target / copy RAW/WAR/WAW hazards per BO in
    * agx_batch_reads() and agx_batch_compute_barriers(). Only incoherent shader
    * writes (UAV) and streamout need a full memory_barrier() epoch bump here;
    * calling memory_barrier(PIPE_BARRIER_ALL) on every RTV->SRV bind poisons
    * barrier_seqnum across disjoint compositor passes. */
   if (res && !(res->bind_flags & (D3D11_DDI_BIND_UNORDERED_ACCESS |
                                   D3D10_DDI_BIND_STREAM_OUTPUT)))
      return;
   if (dev && dev->pctx && dev->pctx->memory_barrier) {
      aurora_lock(dev);
      dev->pctx->memory_barrier(dev->pctx, PIPE_BARRIER_ALL);
      aurora_unlock(dev);
   }
}

void APIENTRY
aurora_SRVReadAfterWriteHazard(D3D10DDI_HDEVICE hDevice,
                               D3D10DDI_HSHADERRESOURCEVIEW hSRV,
                               D3D10DDI_HRESOURCE hRes)
{
   (void)hSRV;
   aurora_ResourceReadAfterWriteHazard(hDevice, hRes);
}
void APIENTRY
aurora_SetResourceMinLOD(D3D10DDI_HDEVICE hDevice,
                         D3D10DDI_HRESOURCE hResource, FLOAT MinLOD)
{
   struct aurora_device *dev = (struct aurora_device *)hDevice.pDrvPrivate;
   struct aurora_resource *r = (struct aurora_resource *)hResource.pDrvPrivate;
   if (!dev || !r || r->dim == D3D10DDIRESOURCE_BUFFER)
      return;

   float clamped = (isnan(MinLOD) || MinLOD <= 0.0f) ? 0.0f : MinLOD;
   float max_lod = (r->mip_levels > 1u) ? (float)(r->mip_levels - 1u) : 0.0f;
   if (clamped > max_lod)
      clamped = max_lod;

   aurora_lock(dev);
   if (r->min_lod != clamped) {
      r->min_lod = clamped;
      r->min_lod_gen++;
      for (unsigned st = 0; st < AURORA_STAGE_COUNT; ++st) {
         UINT lim = MIN2(dev->max_srv_slot[st], AURORA_MAX_SRVS);
         for (UINT i = 0; i < lim; ++i) {
            if (dev->srvs[st][i] && dev->srvs[st][i]->res == r) {
               dev->srv_dirty[st] = true;
               break;
            }
         }
      }
   }
   aurora_unlock(dev);
}
void APIENTRY aurora_GetResourceLayout(D3D10DDI_HDEVICE d, D3D10DDI_HRESOURCE r, UINT count,
                                       D3DKMT_HANDLE *alloc, D3DWDDM2_0DDI_TEXTURE_LAYOUT *layout,
                                       UINT *trans, D3DWDDM2_0DDI_SUBRESOURCE_LAYOUT *subs)
{
   (void)d; (void)r;
   if (alloc) *alloc = 0;
   if (layout) *layout = D3DWDDM2_0DDI_TL_UNDEFINED;
   if (trans) *trans = 0;
   if (subs && count) memset(subs, 0, count * sizeof(*subs));
}
void APIENTRY aurora_GetMipPacking(D3D10DDI_HDEVICE d, D3D10DDI_HRESOURCE r, UINT *p, UINT *t)
{ (void)d; (void)r; if (p) *p = 0; if (t) *t = 0; }
void APIENTRY aurora_UpdateTileMappings(D3D10DDI_HDEVICE d, D3D10DDI_HRESOURCE r, UINT a,
                                        const D3DWDDM1_3DDI_TILED_RESOURCE_COORDINATE *b,
                                        const D3DWDDM1_3DDI_TILE_REGION_SIZE *c, D3D10DDI_HRESOURCE e,
                                        UINT f, const UINT *g, const UINT *h, const UINT *i, UINT j)
{ (void)d;(void)r;(void)a;(void)b;(void)c;(void)e;(void)f;(void)g;(void)h;(void)i;(void)j; }
void APIENTRY aurora_CopyTileMappings(D3D10DDI_HDEVICE d, D3D10DDI_HRESOURCE a,
                                      const D3DWDDM1_3DDI_TILED_RESOURCE_COORDINATE *b,
                                      D3D10DDI_HRESOURCE c,
                                      const D3DWDDM1_3DDI_TILED_RESOURCE_COORDINATE *e,
                                      const D3DWDDM1_3DDI_TILE_REGION_SIZE *f, UINT g)
{ (void)d;(void)a;(void)b;(void)c;(void)e;(void)f;(void)g; }
void APIENTRY aurora_CopyTiles(D3D10DDI_HDEVICE d, D3D10DDI_HRESOURCE a,
                               const D3DWDDM1_3DDI_TILED_RESOURCE_COORDINATE *b,
                               const D3DWDDM1_3DDI_TILE_REGION_SIZE *c,
                               D3D10DDI_HRESOURCE e, UINT64 f, UINT g)
{ (void)d;(void)a;(void)b;(void)c;(void)e;(void)f;(void)g; }
void APIENTRY aurora_UpdateTiles(D3D10DDI_HDEVICE d, D3D10DDI_HRESOURCE a,
                                 const D3DWDDM1_3DDI_TILED_RESOURCE_COORDINATE *b,
                                 const D3DWDDM1_3DDI_TILE_REGION_SIZE *c, const VOID *e, UINT f)
{ (void)d;(void)a;(void)b;(void)c;(void)e;(void)f; }
void APIENTRY aurora_TiledResourceBarrier(D3D10DDI_HDEVICE d, D3D11DDI_HANDLETYPE a, VOID *b,
                                          D3D11DDI_HANDLETYPE c, VOID *e)
{ (void)d;(void)a;(void)b;(void)c;(void)e; }
void APIENTRY aurora_ResizeTilePool(D3D10DDI_HDEVICE d, D3D10DDI_HRESOURCE r, UINT64 s)
{ (void)d; (void)r; (void)s; }
