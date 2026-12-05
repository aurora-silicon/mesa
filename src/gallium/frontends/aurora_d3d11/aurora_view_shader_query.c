/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * Native D3D11 Views (RTV/DSV/SRV/UAV), Clears, GenMips, SM4/5 Shaders ->
 * NIR -> Gallium Asahi, Queries, Predication, and Flush.
 */
#include "aurora_d3d11.h"
#include "aurora_format.h"
#include "compiler/glsl_types.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_xfb_info.h"
#include "util/u_inlines.h"

#include <stdlib.h>
#include <string.h>

/* =========================================================================
 * Render Target Views (10 & WDDM 2.0)
 * ========================================================================= */
SIZE_T APIENTRY
aurora_CalcPrivateRTVSize(D3D10DDI_HDEVICE d, const D3D10DDIARG_CREATERENDERTARGETVIEW *p)
{ (void)d; (void)p; return sizeof(struct aurora_rtv); }

SIZE_T APIENTRY
aurora_CalcPrivateRTVSize_WDDM2_0(D3D10DDI_HDEVICE d, const D3DWDDM2_0DDIARG_CREATERENDERTARGETVIEW *p)
{ (void)d; (void)p; return sizeof(struct aurora_rtv); }

static void
create_rtv_common(struct aurora_device *dev, struct aurora_rtv *rtv,
                  struct aurora_resource *res, DXGI_FORMAT fmt,
                  D3D10DDIRESOURCE_TYPE dim, UINT mip, UINT first_layer,
                  UINT array_size, UINT plane_slice)
{
   memset(rtv, 0, sizeof(*rtv));
   bool is_uv = aurora_view_selects_uv_plane(res, fmt, plane_slice);
   struct pipe_resource *plane_res = aurora_res_plane_prsrc(res, is_uv);
   if (!res || !plane_res) {
      /* Per D3D11 UMD DDI contract, CreateRTV may only report E_OUTOFMEMORY
       * (never E_INVALIDARG, which causes d3d11.dll to remove the device). */
      aurora_set_error(dev, E_OUTOFMEMORY);
      return;
   }
   enum pipe_format pf = aurora_dxgi_to_pipe_format(fmt);
   if (pf == PIPE_FORMAT_NONE)
      pf = plane_res->format;

   rtv->res = res;
   rtv->dxgi_format = fmt;
   rtv->dim = dim;
   rtv->is_uv_plane = is_uv;
   rtv->surf.format = pf;
   rtv->surf.level = mip;
   rtv->surf.first_layer = first_layer;
   rtv->surf.last_layer =
      (array_size == (UINT)-1 || array_size == 0u)
         ? (MAX2(res->array_size, 1u) - 1u)
         : (first_layer + array_size - 1u);
   rtv->surf.texture = plane_res;
}

void APIENTRY
aurora_CreateRTV(D3D10DDI_HDEVICE hDevice,
                 const D3D10DDIARG_CREATERENDERTARGETVIEW *pArgs,
                 D3D10DDI_HRENDERTARGETVIEW hRTV,
                 D3D10DDI_HRTRENDERTARGETVIEW hRTRTV)
{
   (void)hRTRTV;
   struct aurora_device *dev = (struct aurora_device *)hDevice.pDrvPrivate;
   struct aurora_rtv *rtv = (struct aurora_rtv *)hRTV.pDrvPrivate;
   if (!dev || !pArgs || !rtv)
      return;
   struct aurora_resource *res =
      (struct aurora_resource *)pArgs->hDrvResource.pDrvPrivate;
   UINT mip = 0, first = 0, count = 1;
   switch (pArgs->ResourceDimension) {
   case D3D10DDIRESOURCE_TEXTURE1D:
      mip = pArgs->Tex1D.MipSlice;
      first = pArgs->Tex1D.FirstArraySlice;
      count = pArgs->Tex1D.ArraySize;
      break;
   case D3D10DDIRESOURCE_TEXTURE2D:
      mip = pArgs->Tex2D.MipSlice;
      first = pArgs->Tex2D.FirstArraySlice;
      count = pArgs->Tex2D.ArraySize;
      break;
   case D3D10DDIRESOURCE_TEXTURE3D:
      mip = pArgs->Tex3D.MipSlice;
      first = pArgs->Tex3D.FirstW;
      count = pArgs->Tex3D.WSize;
      break;
   default:
      break;
   }
   create_rtv_common(dev, rtv, res, pArgs->Format, pArgs->ResourceDimension,
                     mip, first, count, 0u);
}

void APIENTRY
aurora_CreateRTV_WDDM2_0(D3D10DDI_HDEVICE hDevice,
                         const D3DWDDM2_0DDIARG_CREATERENDERTARGETVIEW *pArgs,
                         D3D10DDI_HRENDERTARGETVIEW hRTV,
                         D3D10DDI_HRTRENDERTARGETVIEW hRTRTV)
{
   (void)hRTRTV;
   struct aurora_device *dev = (struct aurora_device *)hDevice.pDrvPrivate;
   struct aurora_rtv *rtv = (struct aurora_rtv *)hRTV.pDrvPrivate;
   if (!dev || !pArgs || !rtv)
      return;
   struct aurora_resource *res =
      (struct aurora_resource *)pArgs->hDrvResource.pDrvPrivate;
   UINT mip = 0, first = 0, count = 1, plane = 0;
   switch (pArgs->ResourceDimension) {
   case D3D10DDIRESOURCE_TEXTURE1D:
      mip = pArgs->Tex1D.MipSlice;
      first = pArgs->Tex1D.FirstArraySlice;
      count = pArgs->Tex1D.ArraySize;
      break;
   case D3D10DDIRESOURCE_TEXTURE2D:
      mip = pArgs->Tex2D.MipSlice;
      first = pArgs->Tex2D.FirstArraySlice;
      count = pArgs->Tex2D.ArraySize;
#if D3D11DDI_MINOR_HEADER_VERSION >= 6
      plane = pArgs->Tex2D.PlaneSlice;
#else
      plane = pArgs->Tex2D.PlaneIndex;
#endif
      break;
   case D3D10DDIRESOURCE_TEXTURE3D:
      mip = pArgs->Tex3D.MipSlice;
      first = pArgs->Tex3D.FirstW;
      count = pArgs->Tex3D.WSize;
      break;
   default:
      break;
   }
   create_rtv_common(dev, rtv, res, pArgs->Format, pArgs->ResourceDimension,
                     mip, first, count, plane);
}

void APIENTRY
aurora_DestroyRTV(D3D10DDI_HDEVICE hDevice, D3D10DDI_HRENDERTARGETVIEW hRTV)
{
   struct aurora_device *dev = (struct aurora_device *)hDevice.pDrvPrivate;
   struct aurora_rtv *rtv = (struct aurora_rtv *)hRTV.pDrvPrivate;
   if (!dev || !rtv)
      return;
   aurora_lock(dev);
   for (UINT i = 0; i < AURORA_MAX_RTVS; ++i) {
      if (dev->rtvs[i] == rtv) {
         dev->rtvs[i] = NULL;
         dev->fb_dirty = true;
      }
   }
   rtv->res = NULL;
   rtv->surf.texture = NULL;
   aurora_unlock(dev);
}

bool
aurora_rtv_fill_surface(struct aurora_rtv *rtv, struct pipe_surface *out)
{
   struct pipe_resource *tex =
      rtv ? aurora_res_plane_prsrc(rtv->res, rtv->is_uv_plane) : NULL;
   if (!rtv || !rtv->res || !tex || !out)
      return false;
   *out = rtv->surf;
   /* Always pull current plane prsrc so RotateResourceIdentities works transparently! */
   out->texture = tex;
   return true;
}

/* =========================================================================
 * Depth/Stencil Views
 * ========================================================================= */
SIZE_T APIENTRY
aurora_CalcPrivateDSVSize(D3D10DDI_HDEVICE d, const D3D11DDIARG_CREATEDEPTHSTENCILVIEW *p)
{ (void)d; (void)p; return sizeof(struct aurora_dsv); }

void APIENTRY
aurora_CreateDSV(D3D10DDI_HDEVICE hDevice,
                 const D3D11DDIARG_CREATEDEPTHSTENCILVIEW *pArgs,
                 D3D10DDI_HDEPTHSTENCILVIEW hDSV,
                 D3D10DDI_HRTDEPTHSTENCILVIEW hRTDSV)
{
   (void)hRTDSV;
   struct aurora_device *dev = (struct aurora_device *)hDevice.pDrvPrivate;
   struct aurora_dsv *dsv = (struct aurora_dsv *)hDSV.pDrvPrivate;
   if (!dev || !pArgs || !dsv)
      return;
   memset(dsv, 0, sizeof(*dsv));

   struct aurora_resource *res =
      (struct aurora_resource *)pArgs->hDrvResource.pDrvPrivate;
   if (!res || !res->prsrc) {
      aurora_set_error(dev, E_INVALIDARG);
      return;
   }

   enum pipe_format pf = aurora_dxgi_to_pipe_format_dsv(pArgs->Format);
   if (pf == PIPE_FORMAT_NONE)
      pf = res->prsrc->format;

   UINT mip = 0, first = 0, count = 1;
   if (pArgs->ResourceDimension == D3D10DDIRESOURCE_TEXTURE1D) {
      mip = pArgs->Tex1D.MipSlice;
      first = pArgs->Tex1D.FirstArraySlice;
      count = pArgs->Tex1D.ArraySize;
   } else if (pArgs->ResourceDimension == D3D10DDIRESOURCE_TEXTURE2D) {
      mip = pArgs->Tex2D.MipSlice;
      first = pArgs->Tex2D.FirstArraySlice;
      count = pArgs->Tex2D.ArraySize;
   }

   dsv->res = res;
   dsv->dxgi_format = pArgs->Format;
   dsv->flags = pArgs->Flags;
   dsv->surf.format = pf;
   dsv->surf.level = mip;
   dsv->surf.first_layer = first;
   dsv->surf.last_layer =
      (count == (UINT)-1 || count == 0u)
         ? (MAX2(res->array_size, 1u) - 1u)
         : (first + count - 1u);
   dsv->surf.texture = res->prsrc;
}

void APIENTRY
aurora_DestroyDSV(D3D10DDI_HDEVICE hDevice, D3D10DDI_HDEPTHSTENCILVIEW hDSV)
{
   struct aurora_device *dev = (struct aurora_device *)hDevice.pDrvPrivate;
   struct aurora_dsv *dsv = (struct aurora_dsv *)hDSV.pDrvPrivate;
   if (!dev || !dsv)
      return;
   aurora_lock(dev);
   if (dev->dsv == dsv) {
      dev->dsv = NULL;
      dev->fb_dirty = true;
   }
   dsv->res = NULL;
   dsv->surf.texture = NULL;
   aurora_unlock(dev);
}

bool
aurora_dsv_fill_surface(struct aurora_dsv *dsv, struct pipe_surface *out)
{
   if (!dsv || !dsv->res || !dsv->res->prsrc || !out)
      return false;
   *out = dsv->surf;
   out->texture = dsv->res->prsrc;
   return true;
}

/* =========================================================================
 * Shader Resource Views (11 & WDDM 2.0)
 * ========================================================================= */
SIZE_T APIENTRY
aurora_CalcPrivateSRVSize(D3D10DDI_HDEVICE d, const D3D11DDIARG_CREATESHADERRESOURCEVIEW *p)
{ (void)d; (void)p; return sizeof(struct aurora_srv); }

SIZE_T APIENTRY
aurora_CalcPrivateSRVSize_WDDM2_0(D3D10DDI_HDEVICE d, const D3DWDDM2_0DDIARG_CREATESHADERRESOURCEVIEW *p)
{ (void)d; (void)p; return sizeof(struct aurora_srv); }

static void
create_srv_common(struct aurora_device *dev, struct aurora_srv *srv,
                  struct aurora_resource *res, DXGI_FORMAT fmt,
                  D3D10DDIRESOURCE_TYPE dim,
                  UINT first_elem, UINT num_elems, UINT buf_flags,
                  UINT most_detailed_mip, UINT mip_levels,
                  UINT first_array, UINT array_size, UINT plane_slice)
{
   memset(srv, 0, sizeof(*srv));
   bool is_uv = aurora_view_selects_uv_plane(res, fmt, plane_slice);
   struct pipe_resource *plane_res = aurora_res_plane_prsrc(res, is_uv);
   if (!dev || !dev->pctx || !res || !plane_res) {
      /* Per D3D11 UMD DDI contract, CreateSRV may only report E_OUTOFMEMORY
       * (never E_INVALIDARG, which causes d3d11.dll to remove the device). */
      aurora_set_error(dev, E_OUTOFMEMORY);
      return;
   }

   srv->res = res;
   srv->res_gen = res->gen;
   srv->dxgi_format = fmt;
   srv->dim = dim;
   srv->is_uv_plane = is_uv;

   /* Raw or Structured Buffer SRV -> Gallium SSBO slot (AURORA_SSBO_SRV_BASE + t#) */
   if (dim == D3D11DDIRESOURCE_BUFFEREX &&
       (buf_flags & D3D11_DDI_BUFFEREX_SRV_FLAG_RAW)) {
      srv->is_raw_or_struct = true;
      srv->buf_offset = first_elem * 4u;
      srv->buf_size = num_elems * 4u;
      return;
   }
   if ((dim == D3D10DDIRESOURCE_BUFFER || dim == D3D11DDIRESOURCE_BUFFEREX) &&
       res->structure_stride > 0u && fmt == DXGI_FORMAT_UNKNOWN) {
      srv->is_raw_or_struct = true;
      srv->buf_offset = first_elem * res->structure_stride;
      srv->buf_size = num_elems * res->structure_stride;
      return;
   }

   enum pipe_format pf = aurora_dxgi_to_pipe_format_srv(fmt);
   if (pf == PIPE_FORMAT_NONE)
      pf = plane_res->format;

   struct pipe_sampler_view *t = &srv->templ;
   memset(t, 0, sizeof(*t));
   t->format = pf;
   t->swizzle_r = PIPE_SWIZZLE_X;
   t->swizzle_g = PIPE_SWIZZLE_Y;
   t->swizzle_b = PIPE_SWIZZLE_Z;
   t->swizzle_a = PIPE_SWIZZLE_W;

   DXGI_FORMAT eff_fmt = (fmt != DXGI_FORMAT_UNKNOWN) ? fmt : res->dxgi_format;
   /* D3D11 depth/stencil view formats replicate depth/stencil into .r / .g properly. */
   if (eff_fmt == DXGI_FORMAT_X32_TYPELESS_G8X24_UINT ||
       eff_fmt == DXGI_FORMAT_X24_TYPELESS_G8_UINT) {
      t->swizzle_r = PIPE_SWIZZLE_0;
      t->swizzle_g = PIPE_SWIZZLE_X;
      t->swizzle_b = PIPE_SWIZZLE_0;
      t->swizzle_a = PIPE_SWIZZLE_1;
   } else if (eff_fmt == DXGI_FORMAT_B8G8R8X8_UNORM ||
              eff_fmt == DXGI_FORMAT_B8G8R8X8_UNORM_SRGB) {
      t->swizzle_a = PIPE_SWIZZLE_1;
   } else if (eff_fmt == DXGI_FORMAT_A8_UNORM) {
      /* Backed by PIPE_FORMAT_R8_UNORM; expose D3D11 A8_UNORM as (0,0,0,r). */
      t->swizzle_r = PIPE_SWIZZLE_0;
      t->swizzle_g = PIPE_SWIZZLE_0;
      t->swizzle_b = PIPE_SWIZZLE_0;
      t->swizzle_a = PIPE_SWIZZLE_X;
   }

   if (dim == D3D10DDIRESOURCE_BUFFER || dim == D3D11DDIRESOURCE_BUFFEREX) {
      unsigned elem_size = util_format_get_blocksize(pf);
      t->target = PIPE_BUFFER;
      t->u.buf.offset = first_elem * elem_size;
      t->u.buf.size = num_elems * elem_size;
   } else {
      switch (dim) {
      case D3D10DDIRESOURCE_TEXTURE1D:
         t->target = (res->array_size > 1u) ? PIPE_TEXTURE_1D_ARRAY : PIPE_TEXTURE_1D;
         break;
      case D3D10DDIRESOURCE_TEXTURE2D:
         t->target = (res->array_size > 1u) ? PIPE_TEXTURE_2D_ARRAY : PIPE_TEXTURE_2D;
         break;
      case D3D10DDIRESOURCE_TEXTURE3D:
         t->target = PIPE_TEXTURE_3D;
         break;
      case D3D10DDIRESOURCE_TEXTURECUBE:
         t->target = (array_size > 6u || res->array_size > 6u)
                        ? PIPE_TEXTURE_CUBE_ARRAY : PIPE_TEXTURE_CUBE;
         break;
      default:
         t->target = plane_res->target;
         break;
      }
      t->u.tex.first_level = most_detailed_mip;
      UINT max_lvl = res->mip_levels > 0u ? (res->mip_levels - 1u) : 0u;
      t->u.tex.last_level =
         (mip_levels == (UINT)-1 || mip_levels == 0u)
            ? max_lvl
            : MIN2(most_detailed_mip + mip_levels - 1u, max_lvl);
      t->u.tex.first_layer = first_array;
      UINT max_lyr = res->array_size > 0u ? (res->array_size - 1u) : 0u;
      if (dim == D3D10DDIRESOURCE_TEXTURECUBE) {
         UINT cubes = (array_size == (UINT)-1 || array_size == 0u) ? 1u : array_size;
         t->u.tex.last_layer = MIN2(first_array + cubes * 6u - 1u, max_lyr);
      } else if (dim == D3D10DDIRESOURCE_TEXTURE3D) {
         t->u.tex.first_layer = 0;
         t->u.tex.last_layer = 0;
      } else {
         t->u.tex.last_layer =
            (array_size == (UINT)-1 || array_size == 0u)
               ? max_lyr
               : MIN2(first_array + array_size - 1u, max_lyr);
      }
   }

   aurora_lock(dev);
   srv->view = dev->pctx->create_sampler_view(dev->pctx, plane_res, &srv->templ);
   aurora_unlock(dev);
}

void APIENTRY
aurora_CreateSRV(D3D10DDI_HDEVICE hDevice,
                 const D3D11DDIARG_CREATESHADERRESOURCEVIEW *pArgs,
                 D3D10DDI_HSHADERRESOURCEVIEW hSRV,
                 D3D10DDI_HRTSHADERRESOURCEVIEW hRTSRV)
{
   (void)hRTSRV;
   struct aurora_device *dev = (struct aurora_device *)hDevice.pDrvPrivate;
   struct aurora_srv *srv = (struct aurora_srv *)hSRV.pDrvPrivate;
   if (!dev || !pArgs || !srv)
      return;
   struct aurora_resource *res =
      (struct aurora_resource *)pArgs->hDrvResource.pDrvPrivate;
   UINT fe = 0, ne = 0, bf = 0, mdm = 0, ml = 1, fa = 0, as = 1;
   switch (pArgs->ResourceDimension) {
   case D3D10DDIRESOURCE_BUFFER:
      fe = pArgs->Buffer.FirstElement;
      ne = pArgs->Buffer.NumElements;
      break;
   case D3D11DDIRESOURCE_BUFFEREX:
      fe = pArgs->BufferEx.FirstElement;
      ne = pArgs->BufferEx.NumElements;
      bf = pArgs->BufferEx.Flags;
      break;
   case D3D10DDIRESOURCE_TEXTURE1D:
      mdm = pArgs->Tex1D.MostDetailedMip;
      ml = pArgs->Tex1D.MipLevels;
      fa = pArgs->Tex1D.FirstArraySlice;
      as = pArgs->Tex1D.ArraySize;
      break;
   case D3D10DDIRESOURCE_TEXTURE2D:
      mdm = pArgs->Tex2D.MostDetailedMip;
      ml = pArgs->Tex2D.MipLevels;
      fa = pArgs->Tex2D.FirstArraySlice;
      as = pArgs->Tex2D.ArraySize;
      break;
   case D3D10DDIRESOURCE_TEXTURE3D:
      mdm = pArgs->Tex3D.MostDetailedMip;
      ml = pArgs->Tex3D.MipLevels;
      break;
   case D3D10DDIRESOURCE_TEXTURECUBE:
      mdm = pArgs->TexCube.MostDetailedMip;
      ml = pArgs->TexCube.MipLevels;
      fa = pArgs->TexCube.First2DArrayFace;
      as = pArgs->TexCube.NumCubes;
      break;
   default:
      break;
   }
   create_srv_common(dev, srv, res, pArgs->Format, pArgs->ResourceDimension,
                     fe, ne, bf, mdm, ml, fa, as, 0u);
}

void APIENTRY
aurora_CreateSRV_WDDM2_0(D3D10DDI_HDEVICE hDevice,
                         const D3DWDDM2_0DDIARG_CREATESHADERRESOURCEVIEW *pArgs,
                         D3D10DDI_HSHADERRESOURCEVIEW hSRV,
                         D3D10DDI_HRTSHADERRESOURCEVIEW hRTSRV)
{
   (void)hRTSRV;
   struct aurora_device *dev = (struct aurora_device *)hDevice.pDrvPrivate;
   struct aurora_srv *srv = (struct aurora_srv *)hSRV.pDrvPrivate;
   if (!dev || !pArgs || !srv)
      return;
   struct aurora_resource *res =
      (struct aurora_resource *)pArgs->hDrvResource.pDrvPrivate;
   UINT fe = 0, ne = 0, bf = 0, mdm = 0, ml = 1, fa = 0, as = 1, plane = 0;
   switch (pArgs->ResourceDimension) {
   case D3D10DDIRESOURCE_BUFFER:
      fe = pArgs->Buffer.FirstElement;
      ne = pArgs->Buffer.NumElements;
      break;
   case D3D11DDIRESOURCE_BUFFEREX:
      fe = pArgs->BufferEx.FirstElement;
      ne = pArgs->BufferEx.NumElements;
      bf = pArgs->BufferEx.Flags;
      break;
   case D3D10DDIRESOURCE_TEXTURE1D:
      mdm = pArgs->Tex1D.MostDetailedMip;
      ml = pArgs->Tex1D.MipLevels;
      fa = pArgs->Tex1D.FirstArraySlice;
      as = pArgs->Tex1D.ArraySize;
      break;
   case D3D10DDIRESOURCE_TEXTURE2D:
      mdm = pArgs->Tex2D.MostDetailedMip;
      ml = pArgs->Tex2D.MipLevels;
      fa = pArgs->Tex2D.FirstArraySlice;
      as = pArgs->Tex2D.ArraySize;
#if D3D11DDI_MINOR_HEADER_VERSION >= 6
      plane = pArgs->Tex2D.PlaneSlice;
#else
      plane = pArgs->Tex2D.PlaneIndex;
#endif
      break;
   case D3D10DDIRESOURCE_TEXTURE3D:
      mdm = pArgs->Tex3D.MostDetailedMip;
      ml = pArgs->Tex3D.MipLevels;
      break;
   case D3D10DDIRESOURCE_TEXTURECUBE:
      mdm = pArgs->TexCube.MostDetailedMip;
      ml = pArgs->TexCube.MipLevels;
      fa = pArgs->TexCube.First2DArrayFace;
      as = pArgs->TexCube.NumCubes;
      break;
   default:
      break;
   }
   create_srv_common(dev, srv, res, pArgs->Format, pArgs->ResourceDimension,
                     fe, ne, bf, mdm, ml, fa, as, plane);
}

void APIENTRY
aurora_DestroySRV(D3D10DDI_HDEVICE hDevice, D3D10DDI_HSHADERRESOURCEVIEW hSRV)
{
   struct aurora_device *dev = (struct aurora_device *)hDevice.pDrvPrivate;
   struct aurora_srv *srv = (struct aurora_srv *)hSRV.pDrvPrivate;
   if (!dev || !srv)
      return;
   aurora_lock(dev);
   for (unsigned st = 0; st < AURORA_STAGE_COUNT; ++st) {
      UINT limit = MIN2(dev->max_srv_slot[st], AURORA_MAX_SRVS);
      bool cleared = false;
      for (UINT i = 0; i < limit; ++i) {
         if (dev->srvs[st][i] == srv) {
            dev->srvs[st][i] = NULL;
            dev->srv_dirty[st] = true;
            cleared = true;
         }
      }
      if (cleared) {
         UINT hi = limit;
         while (hi > 0u && !dev->srvs[st][hi - 1u])
            --hi;
         dev->max_srv_slot[st] = hi;
      }
   }
   if (srv->view && dev->pctx) {
      pipe_sampler_view_reference(&srv->view, NULL);
   }
   srv->res = NULL;
   aurora_unlock(dev);
}

struct pipe_sampler_view *
aurora_srv_get_view(struct aurora_device *dev, struct aurora_srv *srv)
{
   struct pipe_resource *tex =
      srv ? aurora_res_plane_prsrc(srv->res, srv->is_uv_plane) : NULL;
   if (!dev || !dev->pctx || !srv || !srv->res || !tex)
      return NULL;
   if (srv->res_gen != srv->res->gen || !srv->view) {
      pipe_sampler_view_reference(&srv->view, NULL);
      srv->view = dev->pctx->create_sampler_view(dev->pctx, tex, &srv->templ);
      srv->res_gen = srv->res->gen;
   }
   return srv->view;
}

/* =========================================================================
 * Unordered Access Views (11 & WDDM 2.0)
 * ========================================================================= */
SIZE_T APIENTRY
aurora_CalcPrivateUAVSize(D3D10DDI_HDEVICE d, const D3D11DDIARG_CREATEUNORDEREDACCESSVIEW *p)
{ (void)d; (void)p; return sizeof(struct aurora_uav); }

SIZE_T APIENTRY
aurora_CalcPrivateUAVSize_WDDM2_0(D3D10DDI_HDEVICE d, const D3DWDDM2_0DDIARG_CREATEUNORDEREDACCESSVIEW *p)
{ (void)d; (void)p; return sizeof(struct aurora_uav); }

static void
create_uav_common(struct aurora_device *dev, struct aurora_uav *uav,
                  struct aurora_resource *res, DXGI_FORMAT fmt,
                  D3D10DDIRESOURCE_TYPE dim,
                  UINT first_elem, UINT num_elems, UINT buf_flags,
                  UINT mip, UINT first_layer, UINT array_size,
                  UINT plane_slice)
{
   memset(uav, 0, sizeof(*uav));
   bool is_uv = aurora_view_selects_uv_plane(res, fmt, plane_slice);
   struct pipe_resource *plane_res = aurora_res_plane_prsrc(res, is_uv);
   if (!res || !plane_res) {
      aurora_set_error(dev, E_OUTOFMEMORY);
      return;
   }
   uav->res = res;
   uav->res_gen = res->gen;
   uav->dxgi_format = fmt;
   uav->dim = dim;
   uav->is_uv_plane = is_uv;

   if (dim == D3D10DDIRESOURCE_BUFFER) {
      uav->is_buffer = true;
      uav->buf_flags = buf_flags;
      if ((buf_flags & (D3D11_DDI_BUFFER_UAV_FLAG_APPEND |
                        D3D11_DDI_BUFFER_UAV_FLAG_COUNTER)) &&
          dev->pctx) {
         uint32_t zero = 0u;
         aurora_lock(dev);
         uav->counter_res = pipe_buffer_create_with_data(
            dev->pctx, PIPE_BIND_SHADER_BUFFER, PIPE_USAGE_DEFAULT,
            sizeof(zero), &zero);
         aurora_unlock(dev);
      }
      if (buf_flags & D3D11_DDI_BUFFER_UAV_FLAG_RAW) {
         uav->is_raw_or_struct = true;
         uav->buf_offset = first_elem * 4u;
         uav->buf_size = num_elems * 4u;
         return;
      }
      if (res->structure_stride > 0u && fmt == DXGI_FORMAT_UNKNOWN) {
         uav->is_raw_or_struct = true;
         uav->buf_offset = first_elem * res->structure_stride;
         uav->buf_size = num_elems * res->structure_stride;
         return;
      }
      enum pipe_format pf = aurora_dxgi_to_pipe_format(fmt);
      unsigned elem_sz = util_format_get_blocksize(pf);
      uav->img_templ.resource = plane_res;
      uav->img_templ.format = pf;
      uav->img_templ.access = PIPE_IMAGE_ACCESS_READ_WRITE;
      uav->img_templ.shader_access = PIPE_IMAGE_ACCESS_READ_WRITE;
      uav->img_templ.u.buf.offset = first_elem * elem_sz;
      uav->img_templ.u.buf.size = num_elems * elem_sz;
      return;
   }

   enum pipe_format pf = aurora_dxgi_to_pipe_format(fmt);
   if (pf == PIPE_FORMAT_NONE)
      pf = plane_res->format;
   uav->img_templ.resource = plane_res;
   uav->img_templ.format = pf;
   uav->img_templ.access = PIPE_IMAGE_ACCESS_READ_WRITE;
   uav->img_templ.shader_access = PIPE_IMAGE_ACCESS_READ_WRITE;
   uav->img_templ.u.tex.level = mip;
   uav->img_templ.u.tex.first_layer = first_layer;
   UINT max_lyr = (dim == D3D10DDIRESOURCE_TEXTURE3D)
                     ? (u_minify(res->depth, mip) - 1u)
                     : (MAX2(res->array_size, 1u) - 1u);
   uav->img_templ.u.tex.last_layer =
      (array_size == (UINT)-1 || array_size == 0u)
         ? max_lyr
         : MIN2(first_layer + array_size - 1u, max_lyr);
}

void APIENTRY
aurora_CreateUAV(D3D10DDI_HDEVICE hDevice,
                 const D3D11DDIARG_CREATEUNORDEREDACCESSVIEW *pArgs,
                 D3D11DDI_HUNORDEREDACCESSVIEW hUAV,
                 D3D11DDI_HRTUNORDEREDACCESSVIEW hRTUAV)
{
   (void)hRTUAV;
   struct aurora_device *dev = (struct aurora_device *)hDevice.pDrvPrivate;
   struct aurora_uav *uav = (struct aurora_uav *)hUAV.pDrvPrivate;
   if (!dev || !pArgs || !uav)
      return;
   struct aurora_resource *res =
      (struct aurora_resource *)pArgs->hDrvResource.pDrvPrivate;
   UINT fe = 0, ne = 0, bf = 0, mip = 0, fl = 0, as = 1;
   switch (pArgs->ResourceDimension) {
   case D3D10DDIRESOURCE_BUFFER:
      fe = pArgs->Buffer.FirstElement;
      ne = pArgs->Buffer.NumElements;
      bf = pArgs->Buffer.Flags;
      break;
   case D3D10DDIRESOURCE_TEXTURE1D:
      mip = pArgs->Tex1D.MipSlice;
      fl = pArgs->Tex1D.FirstArraySlice;
      as = pArgs->Tex1D.ArraySize;
      break;
   case D3D10DDIRESOURCE_TEXTURE2D:
      mip = pArgs->Tex2D.MipSlice;
      fl = pArgs->Tex2D.FirstArraySlice;
      as = pArgs->Tex2D.ArraySize;
      break;
   case D3D10DDIRESOURCE_TEXTURE3D:
      mip = pArgs->Tex3D.MipSlice;
      fl = pArgs->Tex3D.FirstW;
      as = pArgs->Tex3D.WSize;
      break;
   default:
      break;
   }
   create_uav_common(dev, uav, res, pArgs->Format, pArgs->ResourceDimension,
                     fe, ne, bf, mip, fl, as, 0u);
}

void APIENTRY
aurora_CreateUAV_WDDM2_0(D3D10DDI_HDEVICE hDevice,
                         const D3DWDDM2_0DDIARG_CREATEUNORDEREDACCESSVIEW *pArgs,
                         D3D11DDI_HUNORDEREDACCESSVIEW hUAV,
                         D3D11DDI_HRTUNORDEREDACCESSVIEW hRTUAV)
{
   (void)hRTUAV;
   struct aurora_device *dev = (struct aurora_device *)hDevice.pDrvPrivate;
   struct aurora_uav *uav = (struct aurora_uav *)hUAV.pDrvPrivate;
   if (!dev || !pArgs || !uav)
      return;
   struct aurora_resource *res =
      (struct aurora_resource *)pArgs->hDrvResource.pDrvPrivate;
   UINT fe = 0, ne = 0, bf = 0, mip = 0, fl = 0, as = 1, plane = 0;
   switch (pArgs->ResourceDimension) {
   case D3D10DDIRESOURCE_BUFFER:
      fe = pArgs->Buffer.FirstElement;
      ne = pArgs->Buffer.NumElements;
      bf = pArgs->Buffer.Flags;
      break;
   case D3D10DDIRESOURCE_TEXTURE1D:
      mip = pArgs->Tex1D.MipSlice;
      fl = pArgs->Tex1D.FirstArraySlice;
      as = pArgs->Tex1D.ArraySize;
      break;
   case D3D10DDIRESOURCE_TEXTURE2D:
      mip = pArgs->Tex2D.MipSlice;
      fl = pArgs->Tex2D.FirstArraySlice;
      as = pArgs->Tex2D.ArraySize;
#if D3D11DDI_MINOR_HEADER_VERSION >= 6
      plane = pArgs->Tex2D.PlaneSlice;
#else
      plane = pArgs->Tex2D.PlaneIndex;
#endif
      break;
   case D3D10DDIRESOURCE_TEXTURE3D:
      mip = pArgs->Tex3D.MipSlice;
      fl = pArgs->Tex3D.FirstW;
      as = pArgs->Tex3D.WSize;
      break;
   default:
      break;
   }
   create_uav_common(dev, uav, res, pArgs->Format, pArgs->ResourceDimension,
                     fe, ne, bf, mip, fl, as, plane);
}

void APIENTRY
aurora_DestroyUAV(D3D10DDI_HDEVICE hDevice, D3D11DDI_HUNORDEREDACCESSVIEW hUAV)
{
   struct aurora_device *dev = (struct aurora_device *)hDevice.pDrvPrivate;
   struct aurora_uav *uav = (struct aurora_uav *)hUAV.pDrvPrivate;
   if (!dev || !uav)
      return;
   aurora_lock(dev);
   for (UINT i = 0; i < AURORA_MAX_UAVS; ++i) {
      if (dev->cs_uavs[i] == uav) {
         dev->cs_uavs[i] = NULL;
         dev->uav_dirty[AURORA_STAGE_CS] = true;
      }
      if (dev->om_uavs[i] == uav) {
         dev->om_uavs[i] = NULL;
         dev->uav_dirty[AURORA_STAGE_PS] = true;
      }
   }
   pipe_resource_reference(&uav->counter_res, NULL);
   uav->res = NULL;
   aurora_unlock(dev);
}

/* =========================================================================
 * Clears, Discard, GenerateMips
 *
 * Gallium Asahi implements pctx->clear (hardware tile-memory fast clear) and
 * pctx->clear_buffer, NOT clear_render_target / clear_depth_stencil /
 * clear_texture. We map full-surface RTV/DSV clears directly to pctx->clear
 * (reusing the active framebuffer when already bound so the clear merges into
 * the tile render pass with zero extra pass!), and partial-rect ClearView to a
 * cached NIR fullscreen-triangle scissored clear pass.
 * ========================================================================= */
static bool
surfaces_match(const struct pipe_surface *a, const struct pipe_surface *b)
{
   return a->texture == b->texture &&
          a->format == b->format &&
          a->level == b->level &&
          a->first_layer == b->first_layer &&
          a->last_layer == b->last_layer;
}

static bool
aurora_res_is_bound_in_fb_locked(const struct aurora_device *dev,
                                 const struct aurora_resource *res)
{
   if (!dev || !res)
      return false;
   for (UINT i = 0; i < dev->num_rtvs; ++i) {
      if (dev->rtvs[i] && dev->rtvs[i]->res == res)
         return true;
   }
   if (dev->dsv && dev->dsv->res == res)
      return true;
   return false;
}

static void
remove_pending_clear_slot_locked(struct aurora_device *dev, UINT idx)
{
   if (!dev || idx >= AURORA_MAX_PENDING_CLEARS || !dev->pending_clears[idx].active)
      return;
   dev->pending_clears[idx].active = false;
   dev->pending_clears[idx].res = NULL;
   dev->pending_clears[idx].surf.texture = NULL;
   if (dev->pending_clear_count > 0u)
      dev->pending_clear_count--;
}

static void
emit_pending_clear_standalone_locked(struct aurora_device *dev,
                                     const struct aurora_pending_clear *pc)
{
   struct pipe_resource *tex =
      pc ? aurora_res_plane_prsrc(pc->res, pc->is_uv_plane) : NULL;
   if (!dev || !dev->pctx || !pc || !pc->res || !tex)
      return;
   struct pipe_surface surf = pc->surf;
   surf.texture = tex;
   struct pipe_framebuffer_state fb;
   memset(&fb, 0, sizeof(fb));
   fb.width = u_minify(surf.texture->width0, surf.level);
   fb.height = u_minify(surf.texture->height0, surf.level);
   if (pc->is_dsv) {
      union pipe_color_union zero;
      memset(&zero, 0, sizeof(zero));
      fb.nr_cbufs = 0;
      fb.zsbuf = surf;
      dev->pctx->set_framebuffer_state(dev->pctx, &fb);
      dev->pctx->clear(dev->pctx, pc->clear_flags, 0u, 0xffu, NULL, &zero,
                       pc->depth, pc->stencil);
   } else {
      fb.nr_cbufs = 1;
      fb.cbufs[0] = surf;
      dev->pctx->set_framebuffer_state(dev->pctx, &fb);
      dev->pctx->clear(dev->pctx, PIPE_CLEAR_COLOR0, 0xfu, 0u, NULL,
                       &pc->color, 0.0, 0u);
   }
   dev->fb_dirty = true;
   dev->has_unflushed_work = true;
}

void
aurora_flush_all_pending_clears_locked(struct aurora_device *dev)
{
   if (!dev || dev->pending_clear_count == 0u)
      return;
   struct aurora_pending_clear local[AURORA_MAX_PENDING_CLEARS];
   UINT count = 0u;
   for (UINT i = 0; i < AURORA_MAX_PENDING_CLEARS; ++i) {
      if (dev->pending_clears[i].active) {
         local[count++] = dev->pending_clears[i];
         remove_pending_clear_slot_locked(dev, i);
      }
   }
   for (UINT i = 0; i < count; ++i)
      emit_pending_clear_standalone_locked(dev, &local[i]);
}

void
aurora_flush_pending_clears_for_res_locked(struct aurora_device *dev,
                                           struct aurora_resource *res)
{
   if (!dev || !res || dev->pending_clear_count == 0u)
      return;
   struct aurora_pending_clear local[AURORA_MAX_PENDING_CLEARS];
   UINT count = 0u;
   for (UINT i = 0; i < AURORA_MAX_PENDING_CLEARS; ++i) {
      if (dev->pending_clears[i].active && dev->pending_clears[i].res == res) {
         local[count++] = dev->pending_clears[i];
         remove_pending_clear_slot_locked(dev, i);
      }
   }
   for (UINT i = 0; i < count; ++i)
      emit_pending_clear_standalone_locked(dev, &local[i]);
}

void
aurora_cancel_pending_clears_for_res_locked(struct aurora_device *dev,
                                            struct aurora_resource *res)
{
   if (!dev || !res || dev->pending_clear_count == 0u)
      return;
   for (UINT i = 0; i < AURORA_MAX_PENDING_CLEARS; ++i) {
      if (dev->pending_clears[i].active && dev->pending_clears[i].res == res)
         remove_pending_clear_slot_locked(dev, i);
   }
}

static void
cancel_pending_clear_for_surf_locked(struct aurora_device *dev,
                                     const struct pipe_surface *surf,
                                     bool is_dsv, unsigned clear_flags)
{
   if (!dev || !surf || dev->pending_clear_count == 0u)
      return;
   for (UINT i = 0; i < AURORA_MAX_PENDING_CLEARS; ++i) {
      struct aurora_pending_clear *pc = &dev->pending_clears[i];
      struct pipe_resource *tex =
         pc->active ? aurora_res_plane_prsrc(pc->res, pc->is_uv_plane) : NULL;
      if (!pc->active || pc->is_dsv != is_dsv || !pc->res || !tex)
         continue;
      struct pipe_surface ps = pc->surf;
      ps.texture = tex;
      if (!surfaces_match(&ps, surf))
         continue;
      if (!is_dsv) {
         remove_pending_clear_slot_locked(dev, i);
      } else {
         pc->clear_flags &= ~clear_flags;
         if (!pc->clear_flags)
            remove_pending_clear_slot_locked(dev, i);
      }
   }
}

static bool
pending_clear_can_fold_into_fb(const struct aurora_pending_clear *pc,
                               const struct pipe_framebuffer_state *fb)
{
   struct pipe_resource *tex =
      (pc && pc->active) ? aurora_res_plane_prsrc(pc->res, pc->is_uv_plane) : NULL;
   if (!pc || !pc->active || !pc->res || !tex || !fb)
      return false;
   struct pipe_surface ps = pc->surf;
   ps.texture = tex;
   UINT sw = u_minify(ps.texture->width0, ps.level);
   UINT sh = u_minify(ps.texture->height0, ps.level);
   if (fb->width != sw || fb->height != sh)
      return false;
   if (pc->is_dsv) {
      return fb->zsbuf.texture != NULL && surfaces_match(&fb->zsbuf, &ps);
   }
   for (unsigned i = 0; i < fb->nr_cbufs; ++i) {
      if (fb->cbufs[i].texture && surfaces_match(&fb->cbufs[i], &ps))
         return true;
   }
   return false;
}

void
aurora_flush_mismatched_pending_clears_for_fb_locked(
   struct aurora_device *dev, const struct pipe_framebuffer_state *fb)
{
   if (!dev || !fb || dev->pending_clear_count == 0u)
      return;
   struct aurora_pending_clear local[AURORA_MAX_PENDING_CLEARS];
   UINT count = 0u;
   for (UINT i = 0; i < AURORA_MAX_PENDING_CLEARS; ++i) {
      struct aurora_pending_clear *pc = &dev->pending_clears[i];
      if (!pc->active)
         continue;
      struct pipe_resource *tex = aurora_res_plane_prsrc(pc->res, pc->is_uv_plane);
      if (!tex) {
         remove_pending_clear_slot_locked(dev, i);
         continue;
      }
      bool tex_in_fb = (fb->zsbuf.texture == tex);
      for (unsigned cb = 0; !tex_in_fb && cb < fb->nr_cbufs; ++cb) {
         if (fb->cbufs[cb].texture == tex)
            tex_in_fb = true;
      }
      if (tex_in_fb && !pending_clear_can_fold_into_fb(pc, fb)) {
         local[count++] = *pc;
         remove_pending_clear_slot_locked(dev, i);
      }
   }
   for (UINT i = 0; i < count; ++i)
      emit_pending_clear_standalone_locked(dev, &local[i]);
}

void
aurora_apply_pending_clears_for_fb_locked(
   struct aurora_device *dev, const struct pipe_framebuffer_state *fb)
{
   if (!dev || !dev->pctx || !fb || dev->pending_clear_count == 0u)
      return;

   for (unsigned cb = 0; cb < fb->nr_cbufs; ++cb) {
      if (!fb->cbufs[cb].texture)
         continue;
      UINT sw = u_minify(fb->cbufs[cb].texture->width0, fb->cbufs[cb].level);
      UINT sh = u_minify(fb->cbufs[cb].texture->height0, fb->cbufs[cb].level);
      if (fb->width != sw || fb->height != sh)
         continue;
      for (UINT i = 0; i < AURORA_MAX_PENDING_CLEARS; ++i) {
         struct aurora_pending_clear *pc = &dev->pending_clears[i];
         struct pipe_resource *tex =
            pc->active ? aurora_res_plane_prsrc(pc->res, pc->is_uv_plane) : NULL;
         if (!pc->active || pc->is_dsv || !pc->res || !tex)
            continue;
         struct pipe_surface ps = pc->surf;
         ps.texture = tex;
         if (!surfaces_match(&fb->cbufs[cb], &ps))
            continue;
         struct aurora_pending_clear copy = *pc;
         remove_pending_clear_slot_locked(dev, i);
         dev->pctx->clear(dev->pctx, PIPE_CLEAR_COLOR0 << cb, 0xfu, 0u, NULL,
                          &copy.color, 0.0, 0u);
         dev->has_unflushed_work = true;
         break;
      }
   }

   if (fb->zsbuf.texture) {
      UINT sw = u_minify(fb->zsbuf.texture->width0, fb->zsbuf.level);
      UINT sh = u_minify(fb->zsbuf.texture->height0, fb->zsbuf.level);
      if (fb->width == sw && fb->height == sh) {
         for (UINT i = 0; i < AURORA_MAX_PENDING_CLEARS; ++i) {
            struct aurora_pending_clear *pc = &dev->pending_clears[i];
            struct pipe_resource *tex =
               pc->active ? aurora_res_plane_prsrc(pc->res, pc->is_uv_plane) : NULL;
            if (!pc->active || !pc->is_dsv || !pc->res || !tex)
               continue;
            struct pipe_surface ps = pc->surf;
            ps.texture = tex;
            if (!surfaces_match(&fb->zsbuf, &ps))
               continue;
            struct aurora_pending_clear copy = *pc;
            remove_pending_clear_slot_locked(dev, i);
            union pipe_color_union zero;
            memset(&zero, 0, sizeof(zero));
            dev->pctx->clear(dev->pctx, copy.clear_flags, 0u, 0xffu, NULL,
                             &zero, copy.depth, copy.stencil);
            dev->has_unflushed_work = true;
            break;
         }
      }
   }
}

static void
clear_rtv_full_locked(struct aurora_device *dev, struct aurora_resource *res,
                      const struct pipe_surface *surf,
                      const union pipe_color_union *color, bool allow_defer)
{
   /* Fast path: if this RTV is already bound in the current framebuffer, sync
    * FB and clear that exact color attachment without breaking the batch! */
   for (UINT i = 0; i < dev->num_rtvs; ++i) {
      struct pipe_surface bound;
      if (dev->rtvs[i] && aurora_rtv_fill_surface(dev->rtvs[i], &bound) &&
          surfaces_match(&bound, surf)) {
         cancel_pending_clear_for_surf_locked(dev, surf, false, 0u);
         aurora_sync_framebuffer(dev);
         dev->pctx->clear(dev->pctx, PIPE_CLEAR_COLOR0 << i, 0xfu, 0u,
                          NULL, color, 0.0, 0u);
         dev->has_unflushed_work = true;
         return;
      }
   }

   /* Unbound RTV with no active writer: defer until OMSetRenderTargets binds
    * it (or any hazard/flush occurs) so ClearRTV + ClearDSV + Draw fold into
    * one tile render pass with zero "Multiple writers" split. */
   if (allow_defer && res && res->dim != D3D10DDIRESOURCE_BUFFER &&
       !dev->predication_active &&
       !aurora_res_is_bound_in_fb_locked(dev, res) &&
       !agx_resource_has_active_writer(dev->pctx, surf->texture)) {
      bool is_uv = (res->yuv_uv_prsrc && surf->texture == res->yuv_uv_prsrc);
      for (UINT i = 0; i < AURORA_MAX_PENDING_CLEARS; ++i) {
         struct aurora_pending_clear *pc = &dev->pending_clears[i];
         if (pc->active && !pc->is_dsv && pc->res == res && pc->is_uv_plane == is_uv) {
            struct pipe_surface ps = pc->surf;
            ps.texture = aurora_res_plane_prsrc(res, is_uv);
            if (surfaces_match(&ps, surf)) {
               pc->color = *color;
               dev->has_unflushed_work = true;
               return;
            }
         }
      }
      /* Flush any other pending clear on a different view of the same res. */
      aurora_flush_pending_clears_for_res_locked(dev, res);
      if (dev->pending_clear_count >= AURORA_MAX_PENDING_CLEARS) {
         struct aurora_pending_clear evict = dev->pending_clears[0];
         remove_pending_clear_slot_locked(dev, 0u);
         emit_pending_clear_standalone_locked(dev, &evict);
      }
      for (UINT i = 0; i < AURORA_MAX_PENDING_CLEARS; ++i) {
         if (!dev->pending_clears[i].active) {
            struct aurora_pending_clear *pc = &dev->pending_clears[i];
            memset(pc, 0, sizeof(*pc));
            pc->active = true;
            pc->is_dsv = false;
            pc->is_uv_plane = is_uv;
            pc->res = res;
            pc->surf = *surf;
            pc->color = *color;
            dev->pending_clear_count++;
            dev->has_unflushed_work = true;
            return;
         }
      }
   }

   cancel_pending_clear_for_surf_locked(dev, surf, false, 0u);
   if (res)
      aurora_flush_pending_clears_for_res_locked(dev, res);

   /* Unbound RTV: temporarily bind a 1-target framebuffer and fast-clear. */
   struct pipe_framebuffer_state fb;
   memset(&fb, 0, sizeof(fb));
   fb.width = u_minify(surf->texture->width0, surf->level);
   fb.height = u_minify(surf->texture->height0, surf->level);
   fb.nr_cbufs = 1;
   fb.cbufs[0] = *surf;
   dev->pctx->set_framebuffer_state(dev->pctx, &fb);
   dev->pctx->clear(dev->pctx, PIPE_CLEAR_COLOR0, 0xfu, 0u, NULL, color, 0.0, 0u);
   dev->fb_dirty = true;
   dev->has_unflushed_work = true;
}

static void
clear_dsv_full_locked(struct aurora_device *dev, struct aurora_resource *res,
                      const struct pipe_surface *surf,
                      unsigned clear_flags, double depth, unsigned stencil,
                      bool allow_defer)
{
   union pipe_color_union zero;
   memset(&zero, 0, sizeof(zero));

   struct pipe_surface bound;
   if (dev->dsv && aurora_dsv_fill_surface(dev->dsv, &bound) &&
       surfaces_match(&bound, surf)) {
      cancel_pending_clear_for_surf_locked(dev, surf, true, clear_flags);
      aurora_sync_framebuffer(dev);
      dev->pctx->clear(dev->pctx, clear_flags, 0u, 0xffu, NULL, &zero,
                       depth, stencil);
      dev->has_unflushed_work = true;
      return;
   }

   if (allow_defer && res && res->dim != D3D10DDIRESOURCE_BUFFER &&
       !dev->predication_active &&
       !aurora_res_is_bound_in_fb_locked(dev, res) &&
       !agx_resource_has_active_writer(dev->pctx, surf->texture)) {
      for (UINT i = 0; i < AURORA_MAX_PENDING_CLEARS; ++i) {
         struct aurora_pending_clear *pc = &dev->pending_clears[i];
         if (pc->active && pc->is_dsv && pc->res == res) {
            struct pipe_surface ps = pc->surf;
            ps.texture = res->prsrc;
            if (surfaces_match(&ps, surf)) {
               if (clear_flags & PIPE_CLEAR_DEPTH)
                  pc->depth = depth;
               if (clear_flags & PIPE_CLEAR_STENCIL)
                  pc->stencil = stencil;
               pc->clear_flags |= clear_flags;
               dev->has_unflushed_work = true;
               return;
            }
         }
      }
      aurora_flush_pending_clears_for_res_locked(dev, res);
      if (dev->pending_clear_count >= AURORA_MAX_PENDING_CLEARS) {
         struct aurora_pending_clear evict = dev->pending_clears[0];
         remove_pending_clear_slot_locked(dev, 0u);
         emit_pending_clear_standalone_locked(dev, &evict);
      }
      for (UINT i = 0; i < AURORA_MAX_PENDING_CLEARS; ++i) {
         if (!dev->pending_clears[i].active) {
            struct aurora_pending_clear *pc = &dev->pending_clears[i];
            memset(pc, 0, sizeof(*pc));
            pc->active = true;
            pc->is_dsv = true;
            pc->res = res;
            pc->surf = *surf;
            pc->clear_flags = clear_flags;
            pc->depth = depth;
            pc->stencil = stencil;
            dev->pending_clear_count++;
            dev->has_unflushed_work = true;
            return;
         }
      }
   }

   cancel_pending_clear_for_surf_locked(dev, surf, true, clear_flags);
   if (res)
      aurora_flush_pending_clears_for_res_locked(dev, res);

   struct pipe_framebuffer_state fb;
   memset(&fb, 0, sizeof(fb));
   fb.width = u_minify(surf->texture->width0, surf->level);
   fb.height = u_minify(surf->texture->height0, surf->level);
   fb.nr_cbufs = 0;
   fb.zsbuf = *surf;
   dev->pctx->set_framebuffer_state(dev->pctx, &fb);
   dev->pctx->clear(dev->pctx, clear_flags, 0u, 0xffu, NULL, &zero,
                    depth, stencil);
   dev->fb_dirty = true;
   dev->has_unflushed_work = true;
}

static bool
ensure_clear_pipeline_locked(struct aurora_device *dev)
{
   if (dev->clear_vs_cso && dev->clear_fs_cso &&
       dev->clear_blend_cso && dev->clear_dsa_cso && dev->clear_rast_cso)
      return true;

   const nir_shader_compiler_options *vs_opts =
      dev->screen->nir_options[MESA_SHADER_VERTEX];
   const nir_shader_compiler_options *fs_opts =
      dev->screen->nir_options[MESA_SHADER_FRAGMENT];
   if (!vs_opts || !fs_opts)
      return false;

   if (!dev->clear_vs_cso) {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX, vs_opts,
                                                     "aurora_clear_vs");
      nir_variable *pos = nir_variable_create(b.shader, nir_var_shader_out,
                                              glsl_vec4_type(), "gl_Position");
      pos->data.location = VARYING_SLOT_POS;
      nir_def *vid = nir_load_vertex_id(&b);
      /* Fullscreen triangle: (0)->(-1,-1), (1)->(3,-1), (2)->(-1,3) */
      nir_def *x = nir_bcsel(&b, nir_ieq_imm(&b, vid, 1),
                             nir_imm_float(&b, 3.0f), nir_imm_float(&b, -1.0f));
      nir_def *y = nir_bcsel(&b, nir_ieq_imm(&b, vid, 2),
                             nir_imm_float(&b, 3.0f), nir_imm_float(&b, -1.0f));
      nir_store_var(&b, pos, nir_vec4(&b, x, y, nir_imm_float(&b, 0.0f),
                                      nir_imm_float(&b, 1.0f)), 0xf);
      nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
      struct pipe_shader_state st;
      memset(&st, 0, sizeof(st));
      st.type = PIPE_SHADER_IR_NIR;
      st.ir.nir = b.shader;
      dev->clear_vs_cso = dev->pctx->create_vs_state(dev->pctx, &st);
   }

   if (!dev->clear_fs_cso) {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, fs_opts,
                                                     "aurora_clear_fs");
      b.shader->info.num_ubos = 1;
      nir_variable *out = nir_variable_create(b.shader, nir_var_shader_out,
                                              glsl_vec4_type(), "out_color");
      out->data.location = FRAG_RESULT_DATA0;
      nir_def *col = nir_load_ubo(&b, 4, 32, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
                                  .align_mul = 16, .align_offset = 0,
                                  .range_base = 0, .range = 16);
      nir_store_var(&b, out, col, 0xf);
      nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
      struct pipe_shader_state st;
      memset(&st, 0, sizeof(st));
      st.type = PIPE_SHADER_IR_NIR;
      st.ir.nir = b.shader;
      dev->clear_fs_cso = dev->pctx->create_fs_state(dev->pctx, &st);
   }

   if (!dev->clear_blend_cso) {
      struct pipe_blend_state bs;
      memset(&bs, 0, sizeof(bs));
      bs.rt[0].colormask = PIPE_MASK_RGBA;
      dev->clear_blend_cso = dev->pctx->create_blend_state(dev->pctx, &bs);
   }
   if (!dev->clear_dsa_cso) {
      struct pipe_depth_stencil_alpha_state ds;
      memset(&ds, 0, sizeof(ds));
      dev->clear_dsa_cso =
         dev->pctx->create_depth_stencil_alpha_state(dev->pctx, &ds);
   }
   if (!dev->clear_rast_cso) {
      struct pipe_rasterizer_state rs;
      memset(&rs, 0, sizeof(rs));
      rs.flatshade_first = 1;
      rs.clip_halfz = 1;
      rs.half_pixel_center = 1;
      rs.depth_clip_near = 1;
      rs.depth_clip_far = 1;
      rs.cull_face = PIPE_FACE_NONE;
      rs.fill_front = PIPE_POLYGON_MODE_FILL;
      rs.fill_back = PIPE_POLYGON_MODE_FILL;
      rs.scissor = 1;
      rs.line_width = 1.0f;
      rs.point_size = 1.0f;
      dev->clear_rast_cso = dev->pctx->create_rasterizer_state(dev->pctx, &rs);
   }

   return dev->clear_vs_cso && dev->clear_fs_cso &&
          dev->clear_blend_cso && dev->clear_dsa_cso && dev->clear_rast_cso;
}

static void
clear_rtv_rects_locked(struct aurora_device *dev, struct aurora_resource *res,
                       const struct pipe_surface *surf,
                       const FLOAT Color[4], const D3D10_DDI_RECT *pRects,
                       UINT NumRects)
{
   if (res)
      aurora_flush_pending_clears_for_res_locked(dev, res);
   if (!ensure_clear_pipeline_locked(dev))
      return;

   UINT sw = u_minify(surf->texture->width0, surf->level);
   UINT sh = u_minify(surf->texture->height0, surf->level);

   /* Fast path: if surf is already bound as the sole color target (cbufs[0])
    * and any bound DSV does not shrink the framebuffer below sw x sh, reuse
    * the active framebuffer instead of splitting the batch. clear_dsa_cso
    * disables all depth/stencil test and writes, so zsbuf is untouched. */
   bool reuse_fb = false;
   if (dev->num_rtvs == 1u && dev->rtvs[0]) {
      struct pipe_surface bound;
      if (aurora_rtv_fill_surface(dev->rtvs[0], &bound) &&
          surfaces_match(&bound, surf)) {
         bool dims_ok = true;
         if (dev->dsv) {
            struct pipe_surface dsv_surf;
            if (aurora_dsv_fill_surface(dev->dsv, &dsv_surf)) {
               UINT dw = u_minify(dsv_surf.texture->width0, dsv_surf.level);
               UINT dh = u_minify(dsv_surf.texture->height0, dsv_surf.level);
               if (dw < sw || dh < sh)
                  dims_ok = false;
            }
         }
         if (dims_ok) {
            aurora_sync_framebuffer(dev);
            reuse_fb = true;
         }
      }
   }
   if (!reuse_fb) {
      struct pipe_framebuffer_state fb;
      memset(&fb, 0, sizeof(fb));
      fb.width = sw;
      fb.height = sh;
      fb.nr_cbufs = 1;
      fb.cbufs[0] = *surf;
      dev->pctx->set_framebuffer_state(dev->pctx, &fb);
   }

   struct pipe_viewport_state vp;
   memset(&vp, 0, sizeof(vp));
   vp.scale[0] = 0.5f * (float)sw;
   vp.scale[1] = -0.5f * (float)sh;
   vp.scale[2] = 1.0f;
   vp.translate[0] = 0.5f * (float)sw;
   vp.translate[1] = 0.5f * (float)sh;
   vp.translate[2] = 0.0f;
   vp.swizzle_x = PIPE_VIEWPORT_SWIZZLE_POSITIVE_X;
   vp.swizzle_y = PIPE_VIEWPORT_SWIZZLE_POSITIVE_Y;
   vp.swizzle_z = PIPE_VIEWPORT_SWIZZLE_POSITIVE_Z;
   vp.swizzle_w = PIPE_VIEWPORT_SWIZZLE_POSITIVE_W;
   bool vp_changed =
      !(dev->num_viewports == 1u &&
        memcmp(&dev->viewports[0], &vp, sizeof(vp)) == 0);
   if (vp_changed)
      dev->pctx->set_viewport_states(dev->pctx, 0, 1, &vp);

   void *saved_velems = dev->bound_velems_cso;
   void *saved_vs = dev->bound_vs_cso;
   void *saved_fs = dev->bound_fs_cso;
   void *saved_blend = dev->bound_blend_cso;
   aurora_bind_vs_locked(dev, dev->clear_vs_cso);
   aurora_bind_fs_locked(dev, dev->clear_fs_cso);
   aurora_bind_blend_locked(dev, dev->clear_blend_cso);
   aurora_bind_dsa_locked(dev, dev->clear_dsa_cso);
   aurora_bind_rast_locked(dev, dev->clear_rast_cso);
   aurora_bind_velems_locked(dev, dev->empty_velems_cso);
   bool sample_mask_changed = (dev->sample_mask != 0xffffffffu);
   if (sample_mask_changed)
      dev->pctx->set_sample_mask(dev->pctx, 0xffffffffu);

   struct pipe_constant_buffer cb;
   memset(&cb, 0, sizeof(cb));
   cb.user_buffer = Color;
   cb.buffer_size = sizeof(float) * 4u;
   dev->pctx->set_constant_buffer(dev->pctx, MESA_SHADER_FRAGMENT, 0, &cb);

   struct pipe_draw_info info;
   memset(&info, 0, sizeof(info));
   info.mode = MESA_PRIM_TRIANGLES;
   info.instance_count = 1;
   struct pipe_draw_start_count_bias draw = { .start = 0, .count = 3, .index_bias = 0 };

   for (UINT i = 0; i < NumRects; ++i) {
      LONG l = CLAMP(pRects[i].left, 0, (LONG)sw);
      LONG t = CLAMP(pRects[i].top, 0, (LONG)sh);
      LONG r = CLAMP(pRects[i].right, 0, (LONG)sw);
      LONG b = CLAMP(pRects[i].bottom, 0, (LONG)sh);
      if (r <= l || b <= t)
         continue;
      struct pipe_scissor_state sc = {
         .minx = (unsigned)l, .miny = (unsigned)t,
         .maxx = (unsigned)r, .maxy = (unsigned)b,
      };
      dev->pctx->set_scissor_states(dev->pctx, 0, 1, &sc);
      dev->pctx->draw_vbo(dev->pctx, &info, 0, NULL, &draw, 1);
      dev->has_unflushed_work = true;
   }

   /* Restore caller's pipeline state. */
   aurora_bind_vs_locked(dev, saved_vs ? saved_vs : (dev->vs ? dev->vs->cso : NULL));
   aurora_bind_fs_locked(dev, saved_fs);
   aurora_bind_blend_locked(dev,
      saved_blend ? saved_blend
                  : ((dev->blend && dev->blend->cso) ? dev->blend->cso
                                                     : dev->default_blend_cso));
   aurora_bind_dsa_locked(dev,
      !dev->dsv ? dev->no_depth_dsa_cso
                : ((dev->dsa && dev->dsa->cso) ? dev->dsa->cso : dev->default_dsa_cso));
   aurora_bind_rast_locked(dev,
      (dev->rast && dev->rast->cso) ? dev->rast->cso : dev->default_rast_cso);
   if (saved_velems)
      aurora_bind_velems_locked(dev, saved_velems);
   else
      dev->velems_dirty = true;
   if (sample_mask_changed)
      dev->pctx->set_sample_mask(dev->pctx, dev->sample_mask);
   dev->pctx->set_constant_buffer(dev->pctx, MESA_SHADER_FRAGMENT, 0,
      dev->cbs[AURORA_STAGE_PS][0].buffer ? &dev->cbs[AURORA_STAGE_PS][0] : NULL);
   if (vp_changed && dev->num_viewports > 0u)
      dev->pctx->set_viewport_states(dev->pctx, 0, dev->num_viewports, dev->viewports);
   if (dev->num_scissors > 0u)
      dev->pctx->set_scissor_states(dev->pctx, 0, dev->num_scissors, dev->scissors);
   if (!reuse_fb)
      dev->fb_dirty = true;
}

void APIENTRY
aurora_ClearRenderTargetView(D3D10DDI_HDEVICE hDevice,
                             D3D10DDI_HRENDERTARGETVIEW hRTV, FLOAT Color[4])
{
   struct aurora_device *dev = (struct aurora_device *)hDevice.pDrvPrivate;
   struct aurora_rtv *rtv = (struct aurora_rtv *)hRTV.pDrvPrivate;
   if (!dev || !dev->pctx || !rtv || !Color)
      return;

   aurora_lock(dev);
   struct pipe_surface surf;
   if (aurora_rtv_fill_surface(rtv, &surf)) {
      if (aurora_is_planar_yuv_format(rtv->res->dxgi_format))
         rtv->res->yuv_gpu_dirty = true;
      union pipe_color_union c;
      if (aurora_rtv_is_a8(rtv)) {
         c.f[0] = Color[3];
         c.f[1] = Color[3];
         c.f[2] = Color[3];
         c.f[3] = Color[3];
      } else {
         memcpy(c.f, Color, sizeof(float) * 4u);
      }
      clear_rtv_full_locked(dev, rtv->res, &surf, &c, true);
   }
   aurora_unlock(dev);
}

void APIENTRY
aurora_ClearDepthStencilView(D3D10DDI_HDEVICE hDevice,
                             D3D10DDI_HDEPTHSTENCILVIEW hDSV,
                             UINT Flags, FLOAT Depth, UINT8 Stencil)
{
   struct aurora_device *dev = (struct aurora_device *)hDevice.pDrvPrivate;
   struct aurora_dsv *dsv = (struct aurora_dsv *)hDSV.pDrvPrivate;
   if (!dev || !dev->pctx || !dsv)
      return;

   unsigned clear_flags = 0u;
   if (Flags & D3D10_DDI_CLEAR_DEPTH)
      clear_flags |= PIPE_CLEAR_DEPTH;
   if (Flags & D3D10_DDI_CLEAR_STENCIL)
      clear_flags |= PIPE_CLEAR_STENCIL;
   if (!clear_flags)
      return;

   aurora_lock(dev);
   struct pipe_surface surf;
   if (aurora_dsv_fill_surface(dsv, &surf)) {
      clear_dsv_full_locked(dev, dsv->res, &surf, clear_flags, (double)Depth,
                            Stencil, true);
   }
   aurora_unlock(dev);
}

void APIENTRY
aurora_ClearView(D3D10DDI_HDEVICE hDevice, D3D11DDI_HANDLETYPE ViewType,
                 VOID *hView, const FLOAT Color[4],
                 const D3D10_DDI_RECT *pRects, UINT NumRects)
{
   struct aurora_device *dev = (struct aurora_device *)hDevice.pDrvPrivate;
   if (!dev || !dev->pctx || !hView || !Color)
      return;

   aurora_lock(dev);
   if (ViewType == D3D10DDI_HT_RENDERTARGETVIEW) {
      struct aurora_rtv *rtv = (struct aurora_rtv *)hView;
      struct pipe_surface surf;
      if (aurora_rtv_fill_surface(rtv, &surf)) {
         if (aurora_is_planar_yuv_format(rtv->res->dxgi_format))
            rtv->res->yuv_gpu_dirty = true;
         FLOAT a8_col[4];
         const FLOAT *clr = Color;
         if (aurora_rtv_is_a8(rtv)) {
            a8_col[0] = Color[3];
            a8_col[1] = Color[3];
            a8_col[2] = Color[3];
            a8_col[3] = Color[3];
            clr = a8_col;
         }
         UINT sw = u_minify(surf.texture->width0, surf.level);
         UINT sh = u_minify(surf.texture->height0, surf.level);
         bool full = (!pRects || NumRects == 0u ||
                      (NumRects == 1u &&
                       pRects[0].left <= 0 && pRects[0].top <= 0 &&
                       pRects[0].right >= (LONG)sw &&
                       pRects[0].bottom >= (LONG)sh));
         if (full) {
            union pipe_color_union c;
            memcpy(c.f, clr, sizeof(float) * 4u);
            clear_rtv_full_locked(dev, rtv->res, &surf, &c, true);
         } else {
            clear_rtv_rects_locked(dev, rtv->res, &surf, clr, pRects, NumRects);
         }
      }
   } else if (ViewType == D3D10DDI_HT_DEPTHSTENCILVIEW) {
      struct aurora_dsv *dsv = (struct aurora_dsv *)hView;
      struct pipe_surface surf;
      if (aurora_dsv_fill_surface(dsv, &surf)) {
         clear_dsv_full_locked(dev, dsv->res, &surf, PIPE_CLEAR_DEPTH,
                               (double)Color[0], 0u, true);
      }
   }
   aurora_unlock(dev);
}

void APIENTRY
aurora_ClearUAVUint(D3D10DDI_HDEVICE hDevice, D3D11DDI_HUNORDEREDACCESSVIEW hUAV,
                    const UINT Values[4])
{
   struct aurora_device *dev = (struct aurora_device *)hDevice.pDrvPrivate;
   struct aurora_uav *uav = (struct aurora_uav *)hUAV.pDrvPrivate;
   struct pipe_resource *tex =
      uav ? aurora_res_plane_prsrc(uav->res, uav->is_uv_plane) : NULL;
   if (!dev || !dev->pctx || !uav || !uav->res || !tex || !Values)
      return;

   aurora_lock(dev);
   if (aurora_is_planar_yuv_format(uav->res->dxgi_format))
      uav->res->yuv_gpu_dirty = true;
   if (uav->is_buffer) {
      aurora_flush_pending_clears_for_res_locked(dev, uav->res);
      UINT off = uav->is_raw_or_struct ? uav->buf_offset : uav->img_templ.u.buf.offset;
      UINT sz = uav->is_raw_or_struct ? uav->buf_size : uav->img_templ.u.buf.size;
      if (dev->pctx->clear_buffer && sz > 0u) {
         dev->pctx->clear_buffer(dev->pctx, tex, off, sz,
                                 &Values[0], sizeof(uint32_t));
         dev->has_unflushed_work = true;
      }
   } else {
      struct pipe_surface surf;
      memset(&surf, 0, sizeof(surf));
      surf.texture = tex;
      surf.format = uav->img_templ.format;
      surf.level = uav->img_templ.u.tex.level;
      surf.first_layer = uav->img_templ.u.tex.first_layer;
      surf.last_layer = uav->img_templ.u.tex.last_layer;
      union pipe_color_union c;
      memcpy(c.ui, Values, sizeof(c.ui));
      clear_rtv_full_locked(dev, uav->res, &surf, &c, false);
   }
   aurora_unlock(dev);
}

void APIENTRY
aurora_ClearUAVFloat(D3D10DDI_HDEVICE hDevice, D3D11DDI_HUNORDEREDACCESSVIEW hUAV,
                     const FLOAT Values[4])
{
   UINT u[4];
   if (!Values)
      return;
   memcpy(u, Values, sizeof(u));
   aurora_ClearUAVUint(hDevice, hUAV, u);
}

void APIENTRY
aurora_CopyStructureCount(D3D10DDI_HDEVICE hDevice, D3D10DDI_HRESOURCE hDst,
                          UINT DstOffset, D3D11DDI_HUNORDEREDACCESSVIEW hUAV)
{
   struct aurora_device *dev = (struct aurora_device *)hDevice.pDrvPrivate;
   struct aurora_resource *dst = (struct aurora_resource *)hDst.pDrvPrivate;
   struct aurora_uav *uav = (struct aurora_uav *)hUAV.pDrvPrivate;
   if (!dev || !dev->pctx || !dst || !uav || !uav->counter_res)
      return;

   aurora_lock(dev);
   if (dst->cb_cpu) {
      if (DstOffset + 4u <= dst->width) {
         uint32_t cnt = 0u;
         pipe_buffer_read(dev->pctx, uav->counter_res, 0, sizeof(cnt), &cnt);
         memcpy(dst->cb_cpu + DstOffset, &cnt, sizeof(cnt));
         aurora_mark_cb_dirty_locked(dev, dst);
      }
   } else if (dst->prsrc && DstOffset + 4u <= dst->width) {
      struct pipe_box box = { .x = 0, .y = 0, .z = 0,
                              .width = 4, .height = 1, .depth = 1 };
      dev->pctx->resource_copy_region(dev->pctx, dst->prsrc, 0, DstOffset, 0, 0,
                                      uav->counter_res, 0, &box);
      dev->has_unflushed_work = true;
   }
   aurora_unlock(dev);
}

void APIENTRY
aurora_Discard(D3D10DDI_HDEVICE hDevice, D3D11DDI_HANDLETYPE ResourceType,
               VOID *hResourceOrView, const D3D10_DDI_RECT *pRects, UINT NumRects)
{
   (void)pRects;
   struct aurora_device *dev = (struct aurora_device *)hDevice.pDrvPrivate;
   if (!dev || !dev->pctx || !dev->pctx->invalidate_resource ||
       !hResourceOrView || NumRects != 0u)
      return;

   struct aurora_resource *res = NULL;
   bool view_is_uv = false;
   switch (ResourceType) {
   case D3D10DDI_HT_RESOURCE:
      res = (struct aurora_resource *)hResourceOrView;
      break;
   case D3D10DDI_HT_RENDERTARGETVIEW:
      res = ((struct aurora_rtv *)hResourceOrView)->res;
      view_is_uv = ((struct aurora_rtv *)hResourceOrView)->is_uv_plane;
      break;
   case D3D10DDI_HT_DEPTHSTENCILVIEW:
      res = ((struct aurora_dsv *)hResourceOrView)->res;
      break;
   case D3D10DDI_HT_SHADERRESOURCEVIEW:
      res = ((struct aurora_srv *)hResourceOrView)->res;
      view_is_uv = ((struct aurora_srv *)hResourceOrView)->is_uv_plane;
      break;
   case D3D11DDI_HT_UNORDEREDACCESSVIEW:
      res = ((struct aurora_uav *)hResourceOrView)->res;
      view_is_uv = ((struct aurora_uav *)hResourceOrView)->is_uv_plane;
      break;
   default:
      return;
   }
   struct pipe_resource *plane_res =
      (ResourceType == D3D10DDI_HT_RESOURCE)
         ? (res ? res->prsrc : NULL)
         : aurora_res_plane_prsrc(res, view_is_uv);
   if (!res || !plane_res || res->is_primary || res->is_direct_scanout)
      return;

   aurora_lock(dev);
   if (dev->pending_clear_count > 0u) {
      if (ResourceType == D3D10DDI_HT_RESOURCE) {
         aurora_cancel_pending_clears_for_res_locked(dev, res);
      } else if (ResourceType == D3D10DDI_HT_RENDERTARGETVIEW) {
         struct pipe_surface surf;
         if (aurora_rtv_fill_surface((struct aurora_rtv *)hResourceOrView, &surf))
            cancel_pending_clear_for_surf_locked(dev, &surf, false, 0u);
      } else if (ResourceType == D3D10DDI_HT_DEPTHSTENCILVIEW) {
         struct pipe_surface surf;
         if (aurora_dsv_fill_surface((struct aurora_dsv *)hResourceOrView, &surf))
            cancel_pending_clear_for_surf_locked(dev, &surf, true,
                                                 PIPE_CLEAR_DEPTHSTENCIL);
      } else if (res->mip_levels <= 1u && res->array_size <= 1u) {
         aurora_cancel_pending_clears_for_res_locked(dev, res);
      } else {
         aurora_flush_pending_clears_for_res_locked(dev, res);
      }
   }
   dev->pctx->invalidate_resource(dev->pctx, plane_res);
   if (ResourceType == D3D10DDI_HT_RESOURCE && res->yuv_uv_prsrc)
      dev->pctx->invalidate_resource(dev->pctx, res->yuv_uv_prsrc);
   aurora_unlock(dev);
}

void APIENTRY
aurora_GenerateMips(D3D10DDI_HDEVICE hDevice, D3D10DDI_HSHADERRESOURCEVIEW hSRV)
{
   struct aurora_device *dev = (struct aurora_device *)hDevice.pDrvPrivate;
   struct aurora_srv *srv = (struct aurora_srv *)hSRV.pDrvPrivate;
   struct pipe_resource *res =
      srv ? aurora_res_plane_prsrc(srv->res, srv->is_uv_plane) : NULL;
   if (!dev || !dev->pctx || !srv || !srv->res || !res)
      return;

   aurora_lock(dev);
   aurora_flush_pending_clears_for_res_locked(dev, srv->res);
   unsigned first_lvl = srv->templ.u.tex.first_level;
   unsigned last_lvl = srv->templ.u.tex.last_level;
   unsigned first_lyr = srv->templ.u.tex.first_layer;
   unsigned last_lyr = srv->templ.u.tex.last_layer;

   for (unsigned lvl = first_lvl; lvl < last_lvl; ++lvl) {
      struct pipe_blit_info info;
      memset(&info, 0, sizeof(info));
      info.src.resource = res;
      info.src.level = lvl;
      info.src.format = srv->templ.format;
      info.src.box.z = (int)first_lyr;
      info.src.box.width = (int)u_minify(res->width0, lvl);
      info.src.box.height = (int)u_minify(res->height0, lvl);
      info.src.box.depth = (int)(last_lyr - first_lyr + 1u);

      info.dst.resource = res;
      info.dst.level = lvl + 1u;
      info.dst.format = srv->templ.format;
      info.dst.box.z = (int)first_lyr;
      info.dst.box.width = (int)u_minify(res->width0, lvl + 1u);
      info.dst.box.height = (int)u_minify(res->height0, lvl + 1u);
      info.dst.box.depth = (int)(last_lyr - first_lyr + 1u);

      info.mask = PIPE_MASK_RGBA;
      info.filter = PIPE_TEX_FILTER_LINEAR;
      dev->pctx->blit(dev->pctx, &info);
      dev->has_unflushed_work = true;
   }
   aurora_unlock(dev);
}

/* =========================================================================
 * Shaders: SM4.0/SM4.1/SM5.0 DDI Token Stream -> NIR -> Gallium Asahi
 * ========================================================================= */
SIZE_T APIENTRY
aurora_CalcPrivateShaderSize(D3D10DDI_HDEVICE d, const UINT *code, const VOID *sigs)
{ (void)d; (void)code; (void)sigs; return sizeof(struct aurora_shader); }

SIZE_T APIENTRY
aurora_CalcPrivateTessShaderSize(D3D10DDI_HDEVICE d, const UINT *code, const VOID *sigs)
{ (void)d; (void)code; (void)sigs; return sizeof(struct aurora_shader); }

SIZE_T APIENTRY
aurora_CalcPrivateGSWithSOSize(D3D10DDI_HDEVICE d, const VOID *p)
{ (void)d; (void)p; return sizeof(struct aurora_shader); }

static void
extract_signatures(const struct aurora_device *dev, mesa_shader_stage stage,
                   const VOID *pSigs,
                   struct aurora_sm5_sig_elem *in_elems, unsigned *num_in,
                   struct aurora_sm5_sig_elem *out_elems, unsigned *num_out,
                   struct aurora_sm5_sig_elem *patch_elems, unsigned *num_patch)
{
   *num_in = 0;
   *num_out = 0;
   *num_patch = 0;
   if (!pSigs)
      return;

   bool is_tess = (stage == MESA_SHADER_TESS_CTRL || stage == MESA_SHADER_TESS_EVAL);

   if (dev->interface_version >= D3D11_1_DDI_INTERFACE_VERSION) {
      if (is_tess) {
         const D3D11_1DDIARG_TESSELLATION_IO_SIGNATURES *s =
            (const D3D11_1DDIARG_TESSELLATION_IO_SIGNATURES *)pSigs;
         UINT ni = MIN2(s->NumInputSignatureEntries, 32u);
         for (UINT i = 0; i < ni; ++i) {
            in_elems[i].reg = s->pInputSignature[i].Register;
            in_elems[i].sysval = (uint32_t)s->pInputSignature[i].SystemValue;
            in_elems[i].mask = s->pInputSignature[i].Mask;
         }
         *num_in = ni;
         UINT no = MIN2(s->NumOutputSignatureEntries, 32u);
         for (UINT i = 0; i < no; ++i) {
            out_elems[i].reg = s->pOutputSignature[i].Register;
            out_elems[i].sysval = (uint32_t)s->pOutputSignature[i].SystemValue;
            out_elems[i].mask = s->pOutputSignature[i].Mask;
         }
         *num_out = no;
         UINT np = MIN2(s->NumPatchConstantSignatureEntries, 32u);
         for (UINT i = 0; i < np; ++i) {
            patch_elems[i].reg = s->pPatchConstantSignature[i].Register;
            patch_elems[i].sysval = (uint32_t)s->pPatchConstantSignature[i].SystemValue;
            patch_elems[i].mask = s->pPatchConstantSignature[i].Mask;
         }
         *num_patch = np;
      } else {
         const D3D11_1DDIARG_STAGE_IO_SIGNATURES *s =
            (const D3D11_1DDIARG_STAGE_IO_SIGNATURES *)pSigs;
         UINT ni = MIN2(s->NumInputSignatureEntries, 32u);
         for (UINT i = 0; i < ni; ++i) {
            in_elems[i].reg = s->pInputSignature[i].Register;
            in_elems[i].sysval = (uint32_t)s->pInputSignature[i].SystemValue;
            in_elems[i].mask = s->pInputSignature[i].Mask;
         }
         *num_in = ni;
         UINT no = MIN2(s->NumOutputSignatureEntries, 32u);
         for (UINT i = 0; i < no; ++i) {
            out_elems[i].reg = s->pOutputSignature[i].Register;
            out_elems[i].sysval = (uint32_t)s->pOutputSignature[i].SystemValue;
            out_elems[i].mask = s->pOutputSignature[i].Mask;
         }
         *num_out = no;
      }
   } else {
      if (is_tess) {
         const D3D11DDIARG_TESSELLATION_IO_SIGNATURES *s =
            (const D3D11DDIARG_TESSELLATION_IO_SIGNATURES *)pSigs;
         UINT ni = MIN2(s->NumInputSignatureEntries, 32u);
         for (UINT i = 0; i < ni; ++i) {
            in_elems[i].reg = s->pInputSignature[i].Register;
            in_elems[i].sysval = (uint32_t)s->pInputSignature[i].SystemValue;
            in_elems[i].mask = s->pInputSignature[i].Mask;
         }
         *num_in = ni;
         UINT no = MIN2(s->NumOutputSignatureEntries, 32u);
         for (UINT i = 0; i < no; ++i) {
            out_elems[i].reg = s->pOutputSignature[i].Register;
            out_elems[i].sysval = (uint32_t)s->pOutputSignature[i].SystemValue;
            out_elems[i].mask = s->pOutputSignature[i].Mask;
         }
         *num_out = no;
         UINT np = MIN2(s->NumPatchConstantSignatureEntries, 32u);
         for (UINT i = 0; i < np; ++i) {
            patch_elems[i].reg = s->pPatchConstantSignature[i].Register;
            patch_elems[i].sysval = (uint32_t)s->pPatchConstantSignature[i].SystemValue;
            patch_elems[i].mask = s->pPatchConstantSignature[i].Mask;
         }
         *num_patch = np;
      } else {
         const D3D10DDIARG_STAGE_IO_SIGNATURES *s =
            (const D3D10DDIARG_STAGE_IO_SIGNATURES *)pSigs;
         UINT ni = MIN2(s->NumInputSignatureEntries, 32u);
         for (UINT i = 0; i < ni; ++i) {
            in_elems[i].reg = s->pInputSignature[i].Register;
            in_elems[i].sysval = (uint32_t)s->pInputSignature[i].SystemValue;
            in_elems[i].mask = s->pInputSignature[i].Mask;
         }
         *num_in = ni;
         UINT no = MIN2(s->NumOutputSignatureEntries, 32u);
         for (UINT i = 0; i < no; ++i) {
            out_elems[i].reg = s->pOutputSignature[i].Register;
            out_elems[i].sysval = (uint32_t)s->pOutputSignature[i].SystemValue;
            out_elems[i].mask = s->pOutputSignature[i].Mask;
         }
         *num_out = no;
      }
   }
}

static void
create_shader_common(struct aurora_device *dev, mesa_shader_stage stage,
                     const UINT *pCode, struct aurora_shader *sh,
                     const VOID *pSigs)
{
   memset(sh, 0, sizeof(*sh));
   sh->stage = stage;
   if (!dev || !dev->screen || !dev->pctx || !pCode) {
      aurora_set_error(dev, E_INVALIDARG);
      return;
   }

   struct aurora_sm5_sig_elem in_sig[32], out_sig[32], patch_sig[32];
   unsigned num_in = 0, num_out = 0, num_patch = 0;
   extract_signatures(dev, stage, pSigs, in_sig, &num_in,
                      out_sig, &num_out, patch_sig, &num_patch);

   const nir_shader_compiler_options *opts =
      dev->screen->nir_options[stage];
   if (!opts) {
      aurora_log_err("CreateShader(stage=%d): missing nir_options", (int)stage);
      aurora_set_error(dev, E_FAIL);
      return;
   }

   /* DDI shader token streams start with [VerTok, LenTok, ...]. */
   size_t num_dwords = pCode[1];
   nir_shader *nir = aurora_sm5_to_nir_ex(pCode, num_dwords, in_sig, num_in,
                                          out_sig, num_out, patch_sig, num_patch,
                                          opts, &sh->info);
   if (!nir) {
      aurora_log_err("CreateShader(stage=%d): SM5->NIR failed ver=0x%08x len=%u err=%s",
                     (int)stage, pCode[0], pCode[1], sh->info.err);
      aurora_set_error(dev, E_FAIL);
      return;
   }

   aurora_lock(dev);
   if (stage == MESA_SHADER_COMPUTE) {
      struct pipe_compute_state cso;
      memset(&cso, 0, sizeof(cso));
      cso.ir_type = PIPE_SHADER_IR_NIR;
      cso.prog = nir;
      cso.static_shared_mem = nir->info.shared_size;
      sh->cso = dev->pctx->create_compute_state(dev->pctx, &cso);
   } else {
      struct pipe_shader_state cso;
      memset(&cso, 0, sizeof(cso));
      cso.type = PIPE_SHADER_IR_NIR;
      cso.ir.nir = nir;
      if (stage == MESA_SHADER_VERTEX)
         sh->cso = dev->pctx->create_vs_state(dev->pctx, &cso);
      else if (stage == MESA_SHADER_FRAGMENT) {
         sh->ps_nir = nir_shader_clone(NULL, nir);
         sh->cso = dev->pctx->create_fs_state(dev->pctx, &cso);
      } else if (stage == MESA_SHADER_GEOMETRY && dev->pctx->create_gs_state)
         sh->cso = dev->pctx->create_gs_state(dev->pctx, &cso);
      else if (stage == MESA_SHADER_TESS_CTRL && dev->pctx->create_tcs_state)
         sh->cso = dev->pctx->create_tcs_state(dev->pctx, &cso);
      else if (stage == MESA_SHADER_TESS_EVAL && dev->pctx->create_tes_state)
         sh->cso = dev->pctx->create_tes_state(dev->pctx, &cso);
      else
         ralloc_free(nir);
   }
   aurora_unlock(dev);

   if (!sh->cso) {
      if (sh->ps_nir) {
         ralloc_free(sh->ps_nir);
         sh->ps_nir = NULL;
      }
      aurora_log_err("CreateShader(stage=%d): Gallium Asahi create state FAILED", (int)stage);
      aurora_set_error(dev, E_FAIL);
   }
}

static bool
lower_a8_store_deref(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_store_deref)
      return false;

   uint8_t a8_mask = *(const uint8_t *)data;
   nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
   if (!deref || deref->modes != nir_var_shader_out)
      return false;

   nir_variable *var = nir_deref_instr_get_variable(deref);
   if (!var || var->data.location < FRAG_RESULT_DATA0 ||
       var->data.location >= FRAG_RESULT_DATA0 + AURORA_MAX_RTVS)
      return false;

   unsigned rt = (unsigned)(var->data.location - FRAG_RESULT_DATA0);
   if (!(a8_mask & (1u << rt)))
      return false;

   nir_def *val = intr->src[1].ssa;
   if (!val || val->num_components < 4)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def *a = nir_channel(b, val, 3);
   nir_def *aaaa = nir_vec4(b, a, a, a, a);
   nir_src_rewrite(&intr->src[1], aaaa);
   nir_intrinsic_set_write_mask(intr, 0xfu);
   return true;
}

void *
aurora_get_ps_a8_cso_locked(struct aurora_device *dev,
                            struct aurora_shader *sh, uint8_t a8_mask)
{
   if (!dev || !dev->pctx || !sh)
      return NULL;
   if (!a8_mask || sh->stage != MESA_SHADER_FRAGMENT || !sh->ps_nir)
      return sh->cso;
   if (sh->a8_cso && sh->a8_mask == a8_mask)
      return sh->a8_cso;

   if (sh->a8_cso) {
      if (dev->bound_fs_cso == sh->a8_cso)
         aurora_bind_fs_locked(dev, NULL);
      dev->pctx->delete_fs_state(dev->pctx, sh->a8_cso);
      sh->a8_cso = NULL;
      sh->a8_mask = 0;
   }

   nir_shader *nir = nir_shader_clone(NULL, sh->ps_nir);
   if (!nir)
      return sh->cso;
   nir_shader_intrinsics_pass(nir, lower_a8_store_deref,
                              nir_metadata_control_flow, &a8_mask);

   struct pipe_shader_state cso;
   memset(&cso, 0, sizeof(cso));
   cso.type = PIPE_SHADER_IR_NIR;
   cso.ir.nir = nir;
   sh->a8_cso = dev->pctx->create_fs_state(dev->pctx, &cso);
   if (!sh->a8_cso)
      return sh->cso;
   sh->a8_mask = a8_mask;
   return sh->a8_cso;
}

void APIENTRY
aurora_CreateVertexShader(D3D10DDI_HDEVICE hDevice, const UINT *pCode,
                          D3D10DDI_HSHADER hShader, D3D10DDI_HRTSHADER hRTShader,
                          const VOID *pSigs)
{
   (void)hRTShader;
   create_shader_common((struct aurora_device *)hDevice.pDrvPrivate,
                        MESA_SHADER_VERTEX, pCode,
                        (struct aurora_shader *)hShader.pDrvPrivate, pSigs);
}

void APIENTRY
aurora_CreatePixelShader(D3D10DDI_HDEVICE hDevice, const UINT *pCode,
                         D3D10DDI_HSHADER hShader, D3D10DDI_HRTSHADER hRTShader,
                         const VOID *pSigs)
{
   (void)hRTShader;
   create_shader_common((struct aurora_device *)hDevice.pDrvPrivate,
                        MESA_SHADER_FRAGMENT, pCode,
                        (struct aurora_shader *)hShader.pDrvPrivate, pSigs);
}

void APIENTRY
aurora_CreateComputeShader(D3D10DDI_HDEVICE hDevice, const UINT *pCode,
                           D3D10DDI_HSHADER hShader, D3D10DDI_HRTSHADER hRTShader)
{
   (void)hRTShader;
   create_shader_common((struct aurora_device *)hDevice.pDrvPrivate,
                        MESA_SHADER_COMPUTE, pCode,
                        (struct aurora_shader *)hShader.pDrvPrivate, NULL);
}

void APIENTRY
aurora_CreateGeometryShader(D3D10DDI_HDEVICE hDevice, const UINT *pCode,
                            D3D10DDI_HSHADER hShader, D3D10DDI_HRTSHADER hRT,
                            const VOID *pSigs)
{
   (void)hRT;
   create_shader_common((struct aurora_device *)hDevice.pDrvPrivate,
                        MESA_SHADER_GEOMETRY, pCode,
                        (struct aurora_shader *)hShader.pDrvPrivate, pSigs);
}

void APIENTRY
aurora_CreateGSWithSO(D3D10DDI_HDEVICE hDevice,
                      const D3D11DDIARG_CREATEGEOMETRYSHADERWITHSTREAMOUTPUT *pArgs,
                      D3D10DDI_HSHADER hShader, D3D10DDI_HRTSHADER hRT,
                      const VOID *pSigs)
{
   (void)hRT;
   struct aurora_device *dev = (struct aurora_device *)hDevice.pDrvPrivate;
   struct aurora_shader *sh = (struct aurora_shader *)hShader.pDrvPrivate;
   if (!sh)
      return;
   memset(sh, 0, sizeof(*sh));
   sh->stage = MESA_SHADER_GEOMETRY;
   if (!dev || !dev->screen || !dev->pctx || !pArgs || !pArgs->pShaderCode)
      return;

   sh->so_no_rasterized_stream = (pArgs->RasterizedStream == 0xffffffffu);

   struct aurora_sm5_sig_elem in_sig[32], out_sig[32], patch_sig[32];
   unsigned num_in = 0, num_out = 0, num_patch = 0;
   extract_signatures(dev, MESA_SHADER_GEOMETRY, pSigs, in_sig, &num_in,
                      out_sig, &num_out, patch_sig, &num_patch);

   const nir_shader_compiler_options *opts =
      dev->screen->nir_options[MESA_SHADER_GEOMETRY];
   if (!opts) {
      aurora_set_error(dev, E_FAIL);
      return;
   }

   size_t num_dwords = pArgs->pShaderCode[1];
   nir_shader *nir = aurora_sm5_to_nir_ex(pArgs->pShaderCode, num_dwords,
                                          in_sig, num_in, out_sig, num_out,
                                          patch_sig, num_patch, opts, &sh->info);
   if (!nir) {
      aurora_log_err("CreateGSWithSO: SM5->NIR failed err=%s", sh->info.err);
      aurora_set_error(dev, E_FAIL);
      return;
   }

   struct pipe_shader_state cso;
   memset(&cso, 0, sizeof(cso));
   cso.type = PIPE_SHADER_IR_NIR;
   cso.ir.nir = nir;

   if (pArgs->NumEntries > 0u && pArgs->pOutputStreamDecl) {
      uint32_t cur_off[PIPE_MAX_SO_BUFFERS] = {0};
      unsigned valid_outputs = 0u;
      for (UINT i = 0; i < pArgs->NumEntries; ++i) {
         const D3D11DDIARG_STREAM_OUTPUT_DECLARATION_ENTRY *e =
            &pArgs->pOutputStreamDecl[i];
         if (e->OutputSlot >= PIPE_MAX_SO_BUFFERS)
            continue;
         uint8_t mask = e->RegisterMask & 0xfu;
         if (!mask)
            continue;
         if (e->RegisterIndex == 0xffffffffu)
            continue; /* gap entry */
         valid_outputs++;
      }

      nir_xfb_info *xfb =
         rzalloc_size(nir, nir_xfb_info_size(MAX2(valid_outputs, 1u)));
      unsigned out_idx = 0u;
      for (UINT i = 0; i < pArgs->NumEntries; ++i) {
         const D3D11DDIARG_STREAM_OUTPUT_DECLARATION_ENTRY *e =
            &pArgs->pOutputStreamDecl[i];
         if (e->OutputSlot >= PIPE_MAX_SO_BUFFERS)
            continue;
         uint8_t mask = e->RegisterMask & 0xfu;
         if (!mask)
            continue;
         unsigned start_comp = ffs(mask) - 1u;
         unsigned num_comps = util_bitcount(mask);
         if (e->RegisterIndex == 0xffffffffu) {
            cur_off[e->OutputSlot] += num_comps * 4u;
            continue;
         }
         int loc = VARYING_SLOT_VAR0 + (int)e->RegisterIndex;
         nir_foreach_shader_out_variable(var, nir) {
            if (var->data.driver_location == e->RegisterIndex) {
               loc = var->data.location;
               break;
            }
         }
         unsigned b = e->OutputSlot;
         unsigned stream = MIN2(e->Stream, 3u);
         xfb->buffers_written |= (1u << b);
         xfb->streams_written |= (1u << stream);
         xfb->buffer_to_stream[b] = (uint8_t)stream;
         xfb->buffers[b].varying_count++;

         nir_xfb_output_info *xo = &xfb->outputs[out_idx];
         xo->location = (uint8_t)loc;
         xo->component_offset = (uint8_t)start_comp;
         xo->component_mask = mask;
         xo->buffer = (uint8_t)b;
         xo->offset = (uint16_t)cur_off[b];

         if (out_idx < PIPE_MAX_SO_OUTPUTS) {
            struct pipe_stream_output *po = &cso.stream_output.output[out_idx];
            po->register_index =
               util_bitcount64(nir->info.outputs_written & BITFIELD64_MASK(loc));
            po->start_component = start_comp;
            po->num_components = num_comps;
            po->output_buffer = b;
            po->dst_offset = cur_off[b] / 4u;
            po->stream = stream;
         }
         cur_off[b] += num_comps * 4u;
         out_idx++;
      }
      xfb->output_count = (uint16_t)out_idx;
      cso.stream_output.num_outputs = MIN2(out_idx, (unsigned)PIPE_MAX_SO_OUTPUTS);

      for (unsigned b = 0; b < PIPE_MAX_SO_BUFFERS; ++b) {
         uint32_t stride_b =
            (pArgs->BufferStridesInBytes && b < pArgs->NumStrides &&
             pArgs->BufferStridesInBytes[b] > 0u)
               ? pArgs->BufferStridesInBytes[b]
               : cur_off[b];
         xfb->buffers[b].stride = (uint16_t)stride_b;
         nir->info.xfb_stride[b] = (uint16_t)(stride_b / 4u);
         cso.stream_output.stride[b] = (uint16_t)(stride_b / 4u);
      }
      nir->xfb_info = xfb;
   }

   aurora_lock(dev);
   if (dev->pctx->create_gs_state)
      sh->cso = dev->pctx->create_gs_state(dev->pctx, &cso);
   else
      ralloc_free(nir);
   aurora_unlock(dev);

   if (!sh->cso) {
      aurora_log_err("CreateGSWithSO: Gallium Asahi create_gs_state FAILED");
      aurora_set_error(dev, E_FAIL);
   }
}

void APIENTRY
aurora_CreateHullShader(D3D10DDI_HDEVICE hDevice, const UINT *pCode,
                        D3D10DDI_HSHADER hShader, D3D10DDI_HRTSHADER hRT,
                        const VOID *pSigs)
{
   (void)hRT;
   create_shader_common((struct aurora_device *)hDevice.pDrvPrivate,
                        MESA_SHADER_TESS_CTRL, pCode,
                        (struct aurora_shader *)hShader.pDrvPrivate, pSigs);
}

void APIENTRY
aurora_CreateDomainShader(D3D10DDI_HDEVICE hDevice, const UINT *pCode,
                          D3D10DDI_HSHADER hShader, D3D10DDI_HRTSHADER hRT,
                          const VOID *pSigs)
{
   (void)hRT;
   create_shader_common((struct aurora_device *)hDevice.pDrvPrivate,
                        MESA_SHADER_TESS_EVAL, pCode,
                        (struct aurora_shader *)hShader.pDrvPrivate, pSigs);
}

void APIENTRY
aurora_DestroyShader(D3D10DDI_HDEVICE hDevice, D3D10DDI_HSHADER hShader)
{
   struct aurora_device *dev = (struct aurora_device *)hDevice.pDrvPrivate;
   struct aurora_shader *sh = (struct aurora_shader *)hShader.pDrvPrivate;
   if (!dev || !dev->pctx || !sh)
      return;

   aurora_lock(dev);
   if (sh->stage == MESA_SHADER_FRAGMENT) {
      if (dev->ps == sh ||
          (sh->cso && dev->bound_fs_cso == sh->cso) ||
          (sh->a8_cso && dev->bound_fs_cso == sh->a8_cso)) {
         aurora_bind_fs_locked(dev, NULL);
         if (dev->ps == sh)
            dev->ps = NULL;
      }
      if (sh->a8_cso) {
         dev->pctx->delete_fs_state(dev->pctx, sh->a8_cso);
         sh->a8_cso = NULL;
         sh->a8_mask = 0;
      }
      if (sh->cso) {
         dev->pctx->delete_fs_state(dev->pctx, sh->cso);
         sh->cso = NULL;
      }
      if (sh->ps_nir) {
         ralloc_free(sh->ps_nir);
         sh->ps_nir = NULL;
      }
   } else if (sh->cso) {
      if (sh->stage == MESA_SHADER_VERTEX) {
         if (dev->vs == sh || (sh->cso && dev->bound_vs_cso == sh->cso)) {
            aurora_bind_vs_locked(dev, NULL);
            if (dev->vs == sh)
               dev->vs = NULL;
         }
         dev->pctx->delete_vs_state(dev->pctx, sh->cso);
      } else if (sh->stage == MESA_SHADER_GEOMETRY) {
         if (dev->gs == sh) {
            if (dev->pctx->bind_gs_state)
               dev->pctx->bind_gs_state(dev->pctx, NULL);
            dev->gs = NULL;
         }
         if (dev->pctx->delete_gs_state)
            dev->pctx->delete_gs_state(dev->pctx, sh->cso);
      } else if (sh->stage == MESA_SHADER_TESS_CTRL) {
         if (dev->hs == sh) {
            if (dev->pctx->bind_tcs_state)
               dev->pctx->bind_tcs_state(dev->pctx, NULL);
            dev->hs = NULL;
         }
         if (dev->pctx->delete_tcs_state)
            dev->pctx->delete_tcs_state(dev->pctx, sh->cso);
      } else if (sh->stage == MESA_SHADER_TESS_EVAL) {
         if (dev->ds == sh) {
            if (dev->pctx->bind_tes_state)
               dev->pctx->bind_tes_state(dev->pctx, NULL);
            dev->ds = NULL;
         }
         if (dev->pctx->delete_tes_state)
            dev->pctx->delete_tes_state(dev->pctx, sh->cso);
      } else if (sh->stage == MESA_SHADER_COMPUTE) {
         if (dev->cs == sh || (sh->cso && dev->bound_cs_cso == sh->cso)) {
            aurora_bind_cs_locked(dev, NULL);
            if (dev->cs == sh)
               dev->cs = NULL;
         }
         dev->pctx->delete_compute_state(dev->pctx, sh->cso);
      }
      sh->cso = NULL;
   }
   aurora_unlock(dev);
}

void APIENTRY
aurora_VsSetShader(D3D10DDI_HDEVICE hDevice, D3D10DDI_HSHADER hShader)
{
   struct aurora_device *dev = (struct aurora_device *)hDevice.pDrvPrivate;
   struct aurora_shader *sh = (struct aurora_shader *)hShader.pDrvPrivate;
   if (!dev || !dev->pctx)
      return;
   aurora_lock(dev);
   if (dev->vs != sh || dev->bound_vs_cso != (sh ? sh->cso : NULL)) {
      dev->vs = sh;
      aurora_bind_vs_locked(dev, sh ? sh->cso : NULL);
   }
   aurora_unlock(dev);
}

void APIENTRY
aurora_PsSetShader(D3D10DDI_HDEVICE hDevice, D3D10DDI_HSHADER hShader)
{
   struct aurora_device *dev = (struct aurora_device *)hDevice.pDrvPrivate;
   struct aurora_shader *sh = (struct aurora_shader *)hShader.pDrvPrivate;
   if (!dev || !dev->pctx)
      return;
   aurora_lock(dev);
   if (dev->ps == sh &&
       (dev->bound_fs_cso == (sh ? sh->cso : NULL) ||
        (sh && sh->a8_cso && dev->bound_fs_cso == sh->a8_cso))) {
      aurora_unlock(dev);
      return;
   }
   dev->ps = sh;
   aurora_bind_fs_locked(dev, sh ? sh->cso : NULL);
   aurora_unlock(dev);
}

void APIENTRY
aurora_CsSetShader(D3D10DDI_HDEVICE hDevice, D3D10DDI_HSHADER hShader)
{
   struct aurora_device *dev = (struct aurora_device *)hDevice.pDrvPrivate;
   struct aurora_shader *sh = (struct aurora_shader *)hShader.pDrvPrivate;
   if (!dev || !dev->pctx)
      return;
   aurora_lock(dev);
   if (dev->cs != sh || dev->bound_cs_cso != (sh ? sh->cso : NULL)) {
      dev->cs = sh;
      aurora_bind_cs_locked(dev, sh ? sh->cso : NULL);
   }
   aurora_unlock(dev);
}

void APIENTRY
aurora_GsSetShader(D3D10DDI_HDEVICE hDevice, D3D10DDI_HSHADER hShader)
{
   struct aurora_device *dev = (struct aurora_device *)hDevice.pDrvPrivate;
   struct aurora_shader *sh = (struct aurora_shader *)hShader.pDrvPrivate;
   if (!dev || !dev->pctx)
      return;
   aurora_lock(dev);
   if (dev->gs != sh) {
      dev->gs = sh;
      if (dev->pctx->bind_gs_state)
         dev->pctx->bind_gs_state(dev->pctx, sh ? sh->cso : NULL);
   }
   aurora_unlock(dev);
}

void APIENTRY
aurora_HsSetShader(D3D10DDI_HDEVICE hDevice, D3D10DDI_HSHADER hShader)
{
   struct aurora_device *dev = (struct aurora_device *)hDevice.pDrvPrivate;
   struct aurora_shader *sh = (struct aurora_shader *)hShader.pDrvPrivate;
   if (!dev || !dev->pctx)
      return;
   aurora_lock(dev);
   if (dev->hs != sh) {
      dev->hs = sh;
      if (dev->pctx->bind_tcs_state)
         dev->pctx->bind_tcs_state(dev->pctx, sh ? sh->cso : NULL);
   }
   aurora_unlock(dev);
}

void APIENTRY
aurora_DsSetShader(D3D10DDI_HDEVICE hDevice, D3D10DDI_HSHADER hShader)
{
   struct aurora_device *dev = (struct aurora_device *)hDevice.pDrvPrivate;
   struct aurora_shader *sh = (struct aurora_shader *)hShader.pDrvPrivate;
   if (!dev || !dev->pctx)
      return;
   aurora_lock(dev);
   if (dev->ds != sh) {
      dev->ds = sh;
      if (dev->pctx->bind_tes_state)
         dev->pctx->bind_tes_state(dev->pctx, sh ? sh->cso : NULL);
   }
   aurora_unlock(dev);
}

HRESULT APIENTRY
aurora_RetrieveShaderComment(D3D10DDI_HDEVICE d, D3D10DDI_HSHADER s,
                             WCHAR *buf, SIZE_T *sz)
{
   (void)d; (void)s; (void)buf;
   if (sz) *sz = 0;
   return S_OK;
}

void APIENTRY
aurora_AssignDebugBinary(D3D10DDI_HDEVICE d, D3D10DDI_HSHADER s,
                         UINT sz, const VOID *data)
{ (void)d; (void)s; (void)sz; (void)data; }

/* =========================================================================
 * Queries, Predication, Flush, Counters, Direct Flip Check
 * ========================================================================= */
SIZE_T APIENTRY
aurora_CalcPrivateQuerySize(D3D10DDI_HDEVICE d, const D3D10DDIARG_CREATEQUERY *p)
{ (void)d; (void)p; return sizeof(struct aurora_query); }

SIZE_T APIENTRY
aurora_CalcPrivateQuerySize_WDDM2_0(D3D10DDI_HDEVICE d, const D3DWDDM2_0DDIARG_CREATEQUERY *p)
{ (void)d; (void)p; return sizeof(struct aurora_query); }

static void
create_query_common(struct aurora_device *dev, struct aurora_query *q,
                    D3D10DDI_QUERY ddi_type, UINT misc_flags)
{
   memset(q, 0, sizeof(*q));
   q->ddi_type = ddi_type;
   q->misc_flags = misc_flags;
   if (!dev || !dev->pctx)
      return;

   aurora_lock(dev);
   switch (ddi_type) {
   case D3D10DDI_QUERY_OCCLUSION:
      q->pq = dev->pctx->create_query(dev->pctx, PIPE_QUERY_OCCLUSION_COUNTER, 0);
      break;
   case D3D10DDI_QUERY_OCCLUSIONPREDICATE:
      q->pq = dev->pctx->create_query(dev->pctx, PIPE_QUERY_OCCLUSION_PREDICATE, 0);
      break;
   case D3D10DDI_QUERY_TIMESTAMP:
      q->pq = dev->pctx->create_query(dev->pctx, PIPE_QUERY_TIMESTAMP, 0);
      break;
   case D3D10DDI_QUERY_TIMESTAMPDISJOINT:
      if (dev->screen->caps.query_timestamp)
         q->pq = dev->pctx->create_query(dev->pctx, PIPE_QUERY_TIMESTAMP_DISJOINT, 0);
      break;
   case D3D10DDI_QUERY_PIPELINESTATS:
   case D3D11DDI_QUERY_PIPELINESTATS:
      q->pq = dev->pctx->create_query(dev->pctx, PIPE_QUERY_PIPELINE_STATISTICS, 0);
      break;
   default:
      break;
   }
   aurora_unlock(dev);
}

void APIENTRY
aurora_CreateQuery(D3D10DDI_HDEVICE hDevice, const D3D10DDIARG_CREATEQUERY *pArgs,
                   D3D10DDI_HQUERY hQuery, D3D10DDI_HRTQUERY hRTQuery)
{
   (void)hRTQuery;
   if (!pArgs)
      return;
   create_query_common((struct aurora_device *)hDevice.pDrvPrivate,
                       (struct aurora_query *)hQuery.pDrvPrivate,
                       pArgs->Query, pArgs->MiscFlags);
}

void APIENTRY
aurora_CreateQuery_WDDM2_0(D3D10DDI_HDEVICE hDevice,
                           const D3DWDDM2_0DDIARG_CREATEQUERY *pArgs,
                           D3D10DDI_HQUERY hQuery, D3D10DDI_HRTQUERY hRTQuery)
{
   (void)hRTQuery;
   if (!pArgs)
      return;
   create_query_common((struct aurora_device *)hDevice.pDrvPrivate,
                       (struct aurora_query *)hQuery.pDrvPrivate,
                       pArgs->Query, pArgs->MiscFlags);
}

static UINT64
aurora_next_qpc_locked(struct aurora_device *dev)
{
   LARGE_INTEGER now;
   QueryPerformanceCounter(&now);
   UINT64 ts = (UINT64)now.QuadPart;
   if (ts <= dev->last_qpc_timestamp)
      ts = dev->last_qpc_timestamp + 1u;
   dev->last_qpc_timestamp = ts;
   return ts;
}

static void
aurora_pending_event_unlink_locked(struct aurora_device *dev,
                                   struct aurora_query *q)
{
   if (!dev || !q || !q->pending_flush)
      return;
   if (q->pending_prev)
      q->pending_prev->pending_next = q->pending_next;
   else
      dev->pending_event_head = q->pending_next;
   if (q->pending_next)
      q->pending_next->pending_prev = q->pending_prev;
   else
      dev->pending_event_tail = q->pending_prev;
   q->pending_prev = NULL;
   q->pending_next = NULL;
   q->pending_flush = false;
}

static void
aurora_pending_event_enqueue_locked(struct aurora_device *dev,
                                    struct aurora_query *q)
{
   if (!dev || !q)
      return;
   if (q->pending_flush)
      aurora_pending_event_unlink_locked(dev, q);
   q->pending_prev = dev->pending_event_tail;
   q->pending_next = NULL;
   if (dev->pending_event_tail)
      dev->pending_event_tail->pending_next = q;
   else
      dev->pending_event_head = q;
   dev->pending_event_tail = q;
   q->pending_flush = true;
}

void
aurora_seal_pending_event_queries_locked(struct aurora_device *dev,
                                         struct pipe_fence_handle *fence)
{
   if (!dev)
      return;
   struct aurora_query *q = dev->pending_event_head;
   dev->pending_event_head = NULL;
   dev->pending_event_tail = NULL;
   while (q) {
      struct aurora_query *next = q->pending_next;
      q->pending_prev = NULL;
      q->pending_next = NULL;
      q->pending_flush = false;
      if (dev->screen)
         dev->screen->fence_reference(dev->screen, &q->event_fence, fence);
      if (q->ddi_type == D3D10DDI_QUERY_TIMESTAMP && !q->pq && !fence)
         q->timestamp_ready = true;
      q = next;
   }
}

void
aurora_flush_locked(struct aurora_device *dev,
                    struct pipe_fence_handle **out_fence)
{
   if (out_fence)
      *out_fence = NULL;
   if (!dev)
      return;
   aurora_flush_all_pending_clears_locked(dev);
   if (!dev->pctx || !dev->screen) {
      aurora_seal_pending_event_queries_locked(dev, NULL);
      dev->has_unflushed_work = false;
      return;
   }
   struct pipe_fence_handle *fence = NULL;
   bool need_fence = (out_fence != NULL) ||
                     (dev->pending_event_head != NULL) ||
                     dev->has_unflushed_work;
   if (!need_fence)
      return;
   dev->pctx->flush(dev->pctx, &fence, 0);
   dev->has_unflushed_work = false;
   if (need_fence) {
      dev->screen->fence_reference(dev->screen, &dev->last_flush_fence, fence);
      aurora_seal_pending_event_queries_locked(dev, fence);
   }
   if (out_fence) {
      *out_fence = fence;
   } else if (fence) {
      dev->screen->fence_reference(dev->screen, &fence, NULL);
   }
}

void APIENTRY
aurora_DestroyQuery(D3D10DDI_HDEVICE hDevice, D3D10DDI_HQUERY hQuery)
{
   struct aurora_device *dev = (struct aurora_device *)hDevice.pDrvPrivate;
   struct aurora_query *q = (struct aurora_query *)hQuery.pDrvPrivate;
   if (!dev || !q)
      return;
   aurora_lock(dev);
   aurora_pending_event_unlink_locked(dev, q);
   if (q->pq && dev->pctx) {
      dev->pctx->destroy_query(dev->pctx, q->pq);
      q->pq = NULL;
   }
   if (q->event_fence && dev->screen)
      dev->screen->fence_reference(dev->screen, &q->event_fence, NULL);
   aurora_unlock(dev);
}

void APIENTRY
aurora_QueryBegin(D3D10DDI_HDEVICE hDevice, D3D10DDI_HQUERY hQuery)
{
   struct aurora_device *dev = (struct aurora_device *)hDevice.pDrvPrivate;
   struct aurora_query *q = (struct aurora_query *)hQuery.pDrvPrivate;
   if (!dev || !dev->pctx || !q)
      return;
   aurora_lock(dev);
   aurora_pending_event_unlink_locked(dev, q);
   if (q->event_fence && dev->screen)
      dev->screen->fence_reference(dev->screen, &q->event_fence, NULL);
   q->begun = true;
   q->ended = false;
   q->timestamp_ready = false;
   if (q->pq)
      dev->pctx->begin_query(dev->pctx, q->pq);
   aurora_unlock(dev);
}

void APIENTRY
aurora_QueryEnd(D3D10DDI_HDEVICE hDevice, D3D10DDI_HQUERY hQuery)
{
   struct aurora_device *dev = (struct aurora_device *)hDevice.pDrvPrivate;
   struct aurora_query *q = (struct aurora_query *)hQuery.pDrvPrivate;
   if (!dev || !dev->pctx || !q)
      return;
   aurora_lock(dev);
   q->ended = true;
   if (q->ddi_type == D3D10DDI_QUERY_EVENT) {
      aurora_pending_event_unlink_locked(dev, q);
      if (dev->screen)
         dev->screen->fence_reference(dev->screen, &q->event_fence, NULL);
      if (dev->has_unflushed_work || dev->pending_clear_count > 0u) {
         aurora_pending_event_enqueue_locked(dev, q);
      } else if (dev->last_flush_fence && dev->screen) {
         if (dev->screen->fence_finish(dev->screen, dev->pctx,
                                       dev->last_flush_fence, 0)) {
            dev->screen->fence_reference(dev->screen, &dev->last_flush_fence, NULL);
         } else {
            dev->screen->fence_reference(dev->screen, &q->event_fence,
                                         dev->last_flush_fence);
         }
      }
   } else if (q->ddi_type == D3D10DDI_QUERY_TIMESTAMP && !q->pq) {
      aurora_pending_event_unlink_locked(dev, q);
      if (dev->screen)
         dev->screen->fence_reference(dev->screen, &q->event_fence, NULL);
      /* Record strictly monotonic QPC at QueryEnd so t0->Draw->t1 stays
       * strictly ordered (t1 > t0) even when sealed by the same flush or
       * polled out of order in QueryGetData. */
      q->timestamp_val = aurora_next_qpc_locked(dev);
      q->timestamp_ready = false;
      if (dev->has_unflushed_work || dev->pending_clear_count > 0u) {
         aurora_pending_event_enqueue_locked(dev, q);
      } else if (dev->last_flush_fence && dev->screen) {
         if (dev->screen->fence_finish(dev->screen, dev->pctx,
                                       dev->last_flush_fence, 0)) {
            dev->screen->fence_reference(dev->screen, &dev->last_flush_fence, NULL);
            q->timestamp_ready = true;
         } else {
            dev->screen->fence_reference(dev->screen, &q->event_fence,
                                         dev->last_flush_fence);
         }
      } else {
         q->timestamp_ready = true;
      }
   } else if (q->pq) {
      dev->pctx->end_query(dev->pctx, q->pq);
   }
   aurora_unlock(dev);
}

void APIENTRY
aurora_QueryGetData(D3D10DDI_HDEVICE hDevice, D3D10DDI_HQUERY hQuery,
                    VOID *pData, UINT DataSize, UINT Flags)
{
   struct aurora_device *dev = (struct aurora_device *)hDevice.pDrvPrivate;
   struct aurora_query *q = (struct aurora_query *)hQuery.pDrvPrivate;
   if (!dev || !dev->pctx || !dev->screen || !q)
      return;

   bool dont_flush = (Flags & D3D10_DDI_GET_DATA_DO_NOT_FLUSH) != 0u;
   aurora_lock(dev);

   if (q->ddi_type == D3D10DDI_QUERY_EVENT) {
      if (q->pending_flush) {
         if (dont_flush) {
            aurora_unlock(dev);
            aurora_set_error(dev, DXGI_DDI_ERR_WASSTILLDRAWING);
            return;
         }
         aurora_flush_locked(dev, NULL);
      }
      bool done = true;
      if (q->event_fence) {
         done = dev->screen->fence_finish(dev->screen, dev->pctx,
                                          q->event_fence, 0);
         if (done)
            dev->screen->fence_reference(dev->screen, &q->event_fence, NULL);
      }
      aurora_unlock(dev);
      if (!done) {
         aurora_set_error(dev, DXGI_DDI_ERR_WASSTILLDRAWING);
         return;
      }
      if (pData && DataSize >= sizeof(BOOL))
         *(BOOL *)pData = TRUE;
      return;
   }

   if (q->ddi_type == D3D10DDI_QUERY_TIMESTAMP && !q->pq) {
      if (q->pending_flush) {
         if (dont_flush) {
            aurora_unlock(dev);
            aurora_set_error(dev, DXGI_DDI_ERR_WASSTILLDRAWING);
            return;
         }
         aurora_flush_locked(dev, NULL);
      }
      if (!q->timestamp_ready) {
         bool done = true;
         if (q->event_fence) {
            done = dev->screen->fence_finish(dev->screen, dev->pctx,
                                             q->event_fence, 0);
            if (done)
               dev->screen->fence_reference(dev->screen, &q->event_fence, NULL);
         }
         if (!done) {
            aurora_unlock(dev);
            aurora_set_error(dev, DXGI_DDI_ERR_WASSTILLDRAWING);
            return;
         }
         q->timestamp_ready = true;
      }
      UINT64 val = q->timestamp_val;
      aurora_unlock(dev);
      if (pData && DataSize >= sizeof(UINT64))
         *(UINT64 *)pData = val;
      return;
   }

   if (q->ddi_type == D3D10DDI_QUERY_TIMESTAMPDISJOINT && !q->pq) {
      aurora_unlock(dev);
      if (pData && DataSize >= sizeof(D3D10_DDI_QUERY_DATA_TIMESTAMP_DISJOINT)) {
         LARGE_INTEGER freq;
         QueryPerformanceFrequency(&freq);
         D3D10_DDI_QUERY_DATA_TIMESTAMP_DISJOINT *td =
            (D3D10_DDI_QUERY_DATA_TIMESTAMP_DISJOINT *)pData;
         td->Frequency = freq.QuadPart > 0 ? (UINT64)freq.QuadPart : 24000000ULL;
         td->Disjoint = FALSE;
      }
      return;
   }

   if (q->pq) {
      union pipe_query_result res;
      memset(&res, 0, sizeof(res));
      /* agx_get_query_result() already flushes only the active writer batch(es)
       * of q->pq without calling agx_flush_all(); honor DO_NOT_FLUSH by polling
       * without submitting active writers. */
      bool ready = dont_flush
         ? agx_get_query_result_no_submit(dev->pctx, q->pq, &res)
         : dev->pctx->get_query_result(dev->pctx, q->pq, false, &res);
      aurora_unlock(dev);
      if (!ready) {
         aurora_set_error(dev, DXGI_DDI_ERR_WASSTILLDRAWING);
         return;
      }
      if (!pData)
         return;
      switch (q->ddi_type) {
      case D3D10DDI_QUERY_OCCLUSION:
      case D3D10DDI_QUERY_TIMESTAMP:
         if (DataSize >= sizeof(UINT64))
            *(UINT64 *)pData = res.u64;
         break;
      case D3D10DDI_QUERY_OCCLUSIONPREDICATE:
         if (DataSize >= sizeof(BOOL))
            *(BOOL *)pData = res.b ? TRUE : FALSE;
         break;
      case D3D10DDI_QUERY_TIMESTAMPDISJOINT:
         if (DataSize >= sizeof(D3D10_DDI_QUERY_DATA_TIMESTAMP_DISJOINT)) {
            D3D10_DDI_QUERY_DATA_TIMESTAMP_DISJOINT *td =
               (D3D10_DDI_QUERY_DATA_TIMESTAMP_DISJOINT *)pData;
            td->Frequency = res.timestamp_disjoint.frequency
                               ? res.timestamp_disjoint.frequency : 1000000000ULL;
            td->Disjoint = res.timestamp_disjoint.disjoint ? TRUE : FALSE;
         }
         break;
      default:
         memset(pData, 0, DataSize);
         break;
      }
      return;
   }

   aurora_unlock(dev);
   if (pData && DataSize)
      memset(pData, 0, DataSize);
}

void APIENTRY
aurora_SetPredication(D3D10DDI_HDEVICE hDevice, D3D10DDI_HQUERY hPred,
                      BOOL PredicateValue)
{
   struct aurora_device *dev = (struct aurora_device *)hDevice.pDrvPrivate;
   struct aurora_query *q = (struct aurora_query *)hPred.pDrvPrivate;
   if (!dev || !dev->pctx)
      return;
   aurora_lock(dev);
   if (q && q->pq)
      aurora_flush_all_pending_clears_locked(dev);
   dev->predication_active = (q && q->pq);
   dev->pctx->render_condition(dev->pctx, q ? q->pq : NULL,
                               PredicateValue != FALSE,
                               PIPE_RENDER_COND_NO_WAIT);
   aurora_unlock(dev);
}

void APIENTRY
aurora_Flush(D3D10DDI_HDEVICE hDevice)
{
   struct aurora_device *dev = (struct aurora_device *)hDevice.pDrvPrivate;
   if (!dev || !dev->pctx)
      return;
   aurora_lock(dev);
   aurora_flush_locked(dev, NULL);
   aurora_unlock(dev);
}

BOOL APIENTRY
aurora_Flush11_1(D3D10DDI_HDEVICE hDevice, UINT FlushFlags)
{
   struct aurora_device *dev = (struct aurora_device *)hDevice.pDrvPrivate;
   if (!dev || !dev->pctx)
      return FALSE;
   aurora_lock(dev);
   /* D3D11_1DDI_FLUSH_UNLESS_NO_COMMANDS (0x1): skip flush when idle. */
   if ((FlushFlags & 0x1u) && !dev->has_unflushed_work &&
       dev->pending_clear_count == 0u && dev->pending_event_head == NULL) {
      aurora_unlock(dev);
      return FALSE;
   }
   aurora_flush_locked(dev, NULL);
   aurora_unlock(dev);
   return TRUE;
}

BOOL APIENTRY
aurora_Flush_WDDM2_0(D3D10DDI_HDEVICE hDevice, UINT FlushFlags, UINT ContextType)
{
   (void)ContextType;
   return aurora_Flush11_1(hDevice, FlushFlags);
}

void APIENTRY
aurora_CheckCounterInfo(D3D10DDI_HDEVICE hDevice,
                        D3D10DDI_COUNTER_INFO *pCounterInfo)
{
   (void)hDevice;
   if (pCounterInfo)
      memset(pCounterInfo, 0, sizeof(*pCounterInfo));
}

void APIENTRY
aurora_CheckCounter(D3D10DDI_HDEVICE hDevice, D3D10DDI_QUERY Query,
                    D3D10DDI_COUNTER_TYPE *pCounterType,
                    UINT *pActiveCounters, LPSTR pName, UINT *pNameLength,
                    LPSTR pUnits, UINT *pUnitsLength,
                    LPSTR pDescription, UINT *pDescriptionLength)
{
   (void)Query; (void)pCounterType; (void)pActiveCounters;
   (void)pName; (void)pNameLength; (void)pUnits; (void)pUnitsLength;
   (void)pDescription; (void)pDescriptionLength;
   aurora_set_error((struct aurora_device *)hDevice.pDrvPrivate,
                    DXGI_ERROR_UNSUPPORTED);
}

void APIENTRY
aurora_CheckDirectFlipSupport(D3D10DDI_HDEVICE hDevice,
                              D3D10DDI_HRESOURCE hRes1,
                              D3D10DDI_HRESOURCE hRes2,
                              UINT CheckDirectFlipFlags,
                              BOOL *pSupported)
{
   (void)hDevice; (void)CheckDirectFlipFlags;
   if (!pSupported)
      return;
   struct aurora_resource *r1 = (struct aurora_resource *)hRes1.pDrvPrivate;
   struct aurora_resource *r2 = (struct aurora_resource *)hRes2.pDrvPrivate;
   *pSupported = (r1 && r2 && r1->is_direct_scanout && r2->is_direct_scanout &&
                  r1->width == r2->width && r1->height == r2->height &&
                  r1->dxgi_format == r2->dxgi_format)
                    ? TRUE : FALSE;
}
