/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * Native D3D11 Views (RTV/DSV/SRV/UAV), Clears, GenMips, SM4/5 Shaders ->
 * NIR -> Gallium Asahi, Queries, Predication, and Flush.
 */
#include "aurora_d3d11.h"
#include "aurora_format.h"
#include "sm5_tokens.h"
#include "compiler/glsl_types.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_constant_expressions.h"
#include "compiler/nir/nir_xfb_info.h"
#include "util/u_inlines.h"

#include <math.h>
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
   if (!dev || !res) {
      aurora_set_error(dev, E_OUTOFMEMORY);
      return;
   }
   aurora_lock(dev);
   bool is_uv = aurora_view_selects_uv_plane(res, fmt, plane_slice);
   struct pipe_resource *plane_res = aurora_res_plane_prsrc(res, is_uv);
   if (!plane_res) {
      aurora_unlock(dev);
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
   rtv->surf.texture = plane_res;
   if (dim == D3D10DDIRESOURCE_BUFFER) {
      rtv->buf_first_elem = first_layer;
      rtv->buf_num_elems = array_size;
      rtv->surf.level = 0;
      rtv->surf.first_layer = 0;
      rtv->surf.last_layer = 0;
   } else {
      rtv->surf.level = mip;
      rtv->surf.first_layer = first_layer;
      UINT max_layer = (dim == D3D10DDIRESOURCE_TEXTURE3D)
                          ? (u_minify(res->depth, mip) - 1u)
                          : (MAX2(res->array_size, 1u) - 1u);
      rtv->surf.last_layer =
         (array_size == (UINT)-1 || array_size == 0u)
            ? max_layer
            : MIN2(first_layer + array_size - 1u, max_layer);
   }
   aurora_unlock(dev);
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
   case D3D10DDIRESOURCE_BUFFER:
      first = pArgs->Buffer.FirstElement;
      count = pArgs->Buffer.NumElements;
      break;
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
   case D3D10DDIRESOURCE_TEXTURECUBE:
      mip = pArgs->TexCube.MipSlice;
      first = pArgs->TexCube.FirstArraySlice;
      count = pArgs->TexCube.ArraySize;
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
   case D3D10DDIRESOURCE_BUFFER:
      first = pArgs->Buffer.FirstElement;
      count = pArgs->Buffer.NumElements;
      break;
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
   case D3D10DDIRESOURCE_TEXTURECUBE:
      mip = pArgs->TexCube.MipSlice;
      first = pArgs->TexCube.FirstArraySlice;
      count = pArgs->TexCube.ArraySize;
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
   if (!res) {
      aurora_set_error(dev, E_OUTOFMEMORY);
      return;
   }
   aurora_lock(dev);
   if (!res->prsrc) {
      aurora_unlock(dev);
      /* Per D3D11 UMD DDI contract, CreateDSV may only report E_OUTOFMEMORY. */
      aurora_set_error(dev, E_OUTOFMEMORY);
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
   } else if (pArgs->ResourceDimension == D3D10DDIRESOURCE_TEXTURECUBE) {
      mip = pArgs->TexCube.MipSlice;
      first = pArgs->TexCube.FirstArraySlice;
      count = pArgs->TexCube.ArraySize;
   }

   dsv->res = res;
   dsv->dxgi_format = pArgs->Format;
   dsv->flags = pArgs->Flags;
   dsv->surf.format = pf;
   dsv->surf.level = mip;
   dsv->surf.first_layer = first;
   {
      UINT max_layer = MAX2(res->array_size, 1u) - 1u;
      dsv->surf.last_layer =
         (count == (UINT)-1 || count == 0u)
            ? max_layer
            : MIN2(first + count - 1u, max_layer);
   }
   dsv->surf.texture = res->prsrc;
   aurora_unlock(dev);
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
aurora_srv_apply_min_lod(const struct pipe_sampler_view *base, float res_min_lod,
                         struct pipe_sampler_view *out)
{
   *out = *base;
   if (out->target == PIPE_BUFFER || !(res_min_lod > 0.0f))
      return;
   unsigned orig_first = out->u.tex.first_level;
   unsigned orig_last = out->u.tex.last_level;
   unsigned min_lvl = (unsigned)floorf(res_min_lod);
   if (min_lvl > orig_first)
      out->u.tex.first_level = MIN2(min_lvl, orig_last);
   out->u.tex.min_lod_clamp =
      CLAMP(res_min_lod, (float)orig_first, (float)orig_last);
}

static void
create_srv_common(struct aurora_device *dev, struct aurora_srv *srv,
                  struct aurora_resource *res, DXGI_FORMAT fmt,
                  D3D10DDIRESOURCE_TYPE dim,
                  UINT first_elem, UINT num_elems, UINT buf_flags,
                  UINT most_detailed_mip, UINT mip_levels,
                  UINT first_array, UINT array_size, UINT plane_slice)
{
   memset(srv, 0, sizeof(*srv));
   if (!dev || !dev->pctx || !res) {
      aurora_set_error(dev, E_OUTOFMEMORY);
      return;
   }

   bool is_uv = aurora_view_selects_uv_plane(res, fmt, plane_slice);
   struct pipe_resource *plane_res = NULL;
   uint64_t snap_gen = 0u;
   uint64_t snap_min_lod_gen = 0u;
   float snap_min_lod = 0.0f;

   /* Briefly snapshot plane_res (with a refcount guard against concurrent
    * RotateResourceIdentities) and SetResourceMinLOD state, then run template
    * construction and agx_create_sampler_view outside dev->lock. */
   aurora_lock(dev);
   struct pipe_resource *cur_plane = aurora_res_plane_prsrc(res, is_uv);
   if (cur_plane) {
      pipe_resource_reference(&plane_res, cur_plane);
      snap_gen = res->gen;
      snap_min_lod = res->min_lod;
      snap_min_lod_gen = res->min_lod_gen;
   }
   aurora_unlock(dev);

   if (!plane_res) {
      /* Per D3D11 UMD DDI contract, CreateSRV may only report E_OUTOFMEMORY
       * (never E_INVALIDARG, which causes d3d11.dll to remove the device). */
      aurora_set_error(dev, E_OUTOFMEMORY);
      return;
   }

   srv->res = res;
   srv->res_gen = snap_gen;
   srv->res_min_lod_gen = snap_min_lod_gen;
   srv->dxgi_format = fmt;
   srv->dim = dim;
   srv->is_uv_plane = is_uv;

   /* Raw or Structured Buffer SRV -> dynamically mapped Gallium SSBO slot */
   if (dim == D3D11DDIRESOURCE_BUFFEREX &&
       (buf_flags & D3D11_DDI_BUFFEREX_SRV_FLAG_RAW)) {
      srv->is_raw_or_struct = true;
      srv->buf_offset = first_elem * 4u;
      srv->buf_size = num_elems * 4u;
      pipe_resource_reference(&plane_res, NULL);
      return;
   }
   if ((dim == D3D10DDIRESOURCE_BUFFER || dim == D3D11DDIRESOURCE_BUFFEREX) &&
       res->structure_stride > 0u && fmt == DXGI_FORMAT_UNKNOWN) {
      srv->is_raw_or_struct = true;
      srv->buf_offset = first_elem * res->structure_stride;
      srv->buf_size = num_elems * res->structure_stride;
      pipe_resource_reference(&plane_res, NULL);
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
      case D3D10DDIRESOURCE_TEXTURECUBE: {
         UINT cubes = (array_size == (UINT)-1 || array_size == 0u)
                         ? MAX2(res->array_size / 6u, 1u) : array_size;
         t->target = (cubes > 1u || res->array_size > 6u)
                        ? PIPE_TEXTURE_CUBE_ARRAY : PIPE_TEXTURE_CUBE;
         break;
      }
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
         UINT cubes = (array_size == (UINT)-1 || array_size == 0u)
                         ? MAX2(res->array_size / 6u, 1u) : array_size;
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

   struct pipe_sampler_view effective;
   aurora_srv_apply_min_lod(&srv->templ, snap_min_lod, &effective);
   /* agx_create_sampler_view only allocates a standalone view and increments
    * the atomic pipe_resource refcount without mutating pctx. */
   srv->view = dev->pctx->create_sampler_view(dev->pctx, plane_res, &effective);
   pipe_resource_reference(&plane_res, NULL);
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
   if (srv->alt_view && dev->pctx) {
      pipe_sampler_view_reference(&srv->alt_view, NULL);
   }
   srv->alt_target = PIPE_BUFFER;
   srv->res = NULL;
   aurora_unlock(dev);
}

static enum pipe_texture_target
aurora_srv_target_for_shader_dim(enum pipe_texture_target base_target,
                                 uint8_t sm5_dim)
{
   switch (sm5_dim) {
   case SM5_DIM_TEXTURE1D:
      if (base_target == PIPE_TEXTURE_1D_ARRAY)
         return PIPE_TEXTURE_1D;
      break;
   case SM5_DIM_TEXTURE1DARRAY:
      if (base_target == PIPE_TEXTURE_1D)
         return PIPE_TEXTURE_1D_ARRAY;
      break;
   case SM5_DIM_TEXTURE2D:
   case SM5_DIM_TEXTURE2DMS:
      if (base_target == PIPE_TEXTURE_2D_ARRAY)
         return PIPE_TEXTURE_2D;
      break;
   case SM5_DIM_TEXTURE2DARRAY:
   case SM5_DIM_TEXTURE2DMSARRAY:
      if (base_target == PIPE_TEXTURE_2D)
         return PIPE_TEXTURE_2D_ARRAY;
      break;
   case SM5_DIM_TEXTURECUBE:
      if (base_target == PIPE_TEXTURE_CUBE_ARRAY)
         return PIPE_TEXTURE_CUBE;
      break;
   case SM5_DIM_TEXTURECUBEARRAY:
      if (base_target == PIPE_TEXTURE_CUBE)
         return PIPE_TEXTURE_CUBE_ARRAY;
      break;
   default:
      break;
   }
   return base_target;
}

static void
aurora_mark_srv_dirty_on_shader_change_locked(struct aurora_device *dev,
                                              enum aurora_stage stage,
                                              const struct aurora_shader *sh)
{
   if (!dev || !sh || dev->srv_dirty[stage])
      return;
   UINT limit = MIN2(dev->max_srv_slot[stage], PIPE_MAX_SHADER_SAMPLER_VIEWS);
   limit = MIN2(limit, AURORA_MAX_SRV_SLOTS);
   for (UINT i = 0; i < limit; ++i) {
      struct aurora_srv *srv = dev->srvs[stage][i];
      if (!srv || srv->is_raw_or_struct)
         continue;
      enum pipe_texture_target want =
         aurora_srv_target_for_shader_dim(srv->templ.target, sh->info.srv_dim[i]);
      if (want != srv->templ.target || srv->alt_view != NULL) {
         dev->srv_dirty[stage] = true;
         return;
      }
   }
}

struct pipe_sampler_view *
aurora_srv_get_view_for_dim(struct aurora_device *dev, struct aurora_srv *srv,
                            uint8_t shader_srv_dim)
{
   struct pipe_resource *tex =
      srv ? aurora_res_plane_prsrc(srv->res, srv->is_uv_plane) : NULL;
   if (!dev || !dev->pctx || !srv || !srv->res || !tex)
      return NULL;
   if (srv->res->bc7_has_reserved && !srv->is_uv_plane &&
       (srv->templ.format == PIPE_FORMAT_BPTC_RGBA_UNORM ||
        srv->templ.format == PIPE_FORMAT_BPTC_SRGBA)) {
      if (!srv->res->bc7_sample_prsrc || srv->res->bc7_sample_dirty)
         aurora_sync_bc7_sample_locked(dev, srv->res);
      if (srv->res->bc7_sample_prsrc)
         tex = srv->res->bc7_sample_prsrc;
   }
   if (srv->res_gen != srv->res->gen ||
       srv->res_min_lod_gen != srv->res->min_lod_gen ||
       (srv->view && srv->view->texture != tex) ||
       (srv->alt_view && srv->alt_view->texture != tex)) {
      pipe_sampler_view_reference(&srv->view, NULL);
      pipe_sampler_view_reference(&srv->alt_view, NULL);
      srv->alt_target = PIPE_BUFFER;
      srv->res_gen = srv->res->gen;
      srv->res_min_lod_gen = srv->res->min_lod_gen;
   }

   enum pipe_texture_target want_target =
      aurora_srv_target_for_shader_dim(srv->templ.target, shader_srv_dim);
   if (want_target == srv->templ.target) {
      if (!srv->view) {
         struct pipe_sampler_view effective;
         aurora_srv_apply_min_lod(&srv->templ, srv->res->min_lod, &effective);
         srv->view = dev->pctx->create_sampler_view(dev->pctx, tex, &effective);
      }
      return srv->view;
   }

   if (!srv->alt_view || srv->alt_target != want_target) {
      pipe_sampler_view_reference(&srv->alt_view, NULL);
      struct pipe_sampler_view effective;
      aurora_srv_apply_min_lod(&srv->templ, srv->res->min_lod, &effective);
      effective.target = want_target;
      if (want_target == PIPE_TEXTURE_1D || want_target == PIPE_TEXTURE_2D) {
         effective.u.tex.last_layer = effective.u.tex.first_layer;
      } else if (want_target == PIPE_TEXTURE_CUBE) {
         UINT max_layer = MAX2(tex->array_size, 1u) - 1u;
         effective.u.tex.last_layer =
            MIN2(effective.u.tex.first_layer + 5u, max_layer);
      }
      srv->alt_view = dev->pctx->create_sampler_view(dev->pctx, tex, &effective);
      srv->alt_target = want_target;
   }
   return srv->alt_view;
}

struct pipe_sampler_view *
aurora_srv_get_view(struct aurora_device *dev, struct aurora_srv *srv)
{
   return aurora_srv_get_view_for_dim(dev, srv, 0u);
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
   if (!dev || !res) {
      aurora_set_error(dev, E_OUTOFMEMORY);
      return;
   }
   aurora_lock(dev);
   bool is_uv = aurora_view_selects_uv_plane(res, fmt, plane_slice);
   struct pipe_resource *plane_res = aurora_res_plane_prsrc(res, is_uv);
   if (!plane_res) {
      aurora_unlock(dev);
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
      bool need_counter =
         (buf_flags & (D3D11_DDI_BUFFER_UAV_FLAG_APPEND |
                       D3D11_DDI_BUFFER_UAV_FLAG_COUNTER)) != 0u;
      if (buf_flags & D3D11_DDI_BUFFER_UAV_FLAG_RAW) {
         uav->is_raw_or_struct = true;
         uav->buf_offset = first_elem * 4u;
         uav->buf_size = num_elems * 4u;
      } else if (res->structure_stride > 0u && fmt == DXGI_FORMAT_UNKNOWN) {
         uav->is_raw_or_struct = true;
         uav->buf_offset = first_elem * res->structure_stride;
         uav->buf_size = num_elems * res->structure_stride;
      } else {
         enum pipe_format pf = aurora_dxgi_to_pipe_format(fmt);
         if (pf == PIPE_FORMAT_NONE) {
            aurora_log_err("CreateUAV: unsupported typed buffer format %u",
                           (unsigned)fmt);
            aurora_unlock(dev);
            aurora_set_error(dev, E_OUTOFMEMORY);
            return;
         }
         unsigned elem_sz = util_format_get_blocksize(pf);
         uav->img_templ.resource = plane_res;
         uav->img_templ.format = pf;
         uav->img_templ.access = PIPE_IMAGE_ACCESS_READ_WRITE;
         uav->img_templ.shader_access = PIPE_IMAGE_ACCESS_READ_WRITE;
         uav->img_templ.u.buf.offset = first_elem * elem_sz;
         uav->img_templ.u.buf.size = num_elems * elem_sz;
      }
      aurora_unlock(dev);
      if (need_counter && dev->screen && dev->pctx) {
         /* Allocate counter BO via thread-safe pipe_screen outside dev->lock,
          * then briefly acquire dev->lock only to zero-initialize via pctx. */
         struct pipe_resource *ctr = pipe_buffer_create(
            dev->screen, PIPE_BIND_SHADER_BUFFER, PIPE_USAGE_DEFAULT,
            sizeof(uint32_t));
         if (ctr) {
            uint32_t zero = 0u;
            aurora_lock(dev);
            pipe_buffer_write(dev->pctx, ctr, 0, sizeof(zero), &zero);
            dev->has_unflushed_work = true;
            aurora_unlock(dev);
            uav->counter_res = ctr;
         }
      }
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
   aurora_unlock(dev);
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
   bool om_changed = false;
   for (UINT i = 0; i < AURORA_MAX_UAVS; ++i) {
      if (dev->cs_uavs[i] == uav) {
         dev->cs_uavs[i] = NULL;
         dev->uav_dirty[AURORA_STAGE_CS] = true;
      }
      if (dev->om_uavs[i] == uav) {
         dev->om_uavs[i] = NULL;
         om_changed = true;
      }
   }
   if (om_changed) {
      bool any_om = false;
      for (UINT i = 0; i < AURORA_MAX_UAVS; ++i) {
         if (dev->om_uavs[i]) { any_om = true; break; }
      }
      dev->has_om_uavs = any_om;
      dev->uav_dirty[AURORA_STAGE_VS] = true;
      dev->uav_dirty[AURORA_STAGE_PS] = true;
      dev->uav_dirty[AURORA_STAGE_GS] = true;
      dev->uav_dirty[AURORA_STAGE_HS] = true;
      dev->uav_dirty[AURORA_STAGE_DS] = true;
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
clear_surface_layers_standalone_locked(struct aurora_device *dev,
                                       const struct pipe_surface *surf,
                                       bool is_dsv,
                                       const union pipe_color_union *color,
                                       unsigned clear_flags, double depth,
                                       unsigned stencil)
{
   struct pipe_framebuffer_state fb;
   memset(&fb, 0, sizeof(fb));
   fb.width = u_minify(surf->texture->width0, surf->level);
   fb.height = u_minify(surf->texture->height0, surf->level);

   unsigned first = surf->first_layer;
   unsigned last = MAX2(surf->last_layer, first);
   for (unsigned lyr = first; lyr <= last; ++lyr) {
      struct pipe_surface s = *surf;
      s.first_layer = lyr;
      s.last_layer = lyr;
      if (is_dsv) {
         union pipe_color_union zero;
         memset(&zero, 0, sizeof(zero));
         fb.nr_cbufs = 0;
         fb.zsbuf = s;
         dev->pctx->set_framebuffer_state(dev->pctx, &fb);
         dev->pctx->clear(dev->pctx, clear_flags, 0u, 0xffu, NULL, &zero,
                          depth, stencil);
      } else {
         fb.nr_cbufs = 1;
         fb.cbufs[0] = s;
         fb.zsbuf.texture = NULL;
         dev->pctx->set_framebuffer_state(dev->pctx, &fb);
         dev->pctx->clear(dev->pctx, PIPE_CLEAR_COLOR0, 0xfu, 0u, NULL,
                          color, 0.0, 0u);
      }
   }
   dev->fb_dirty = true;
   dev->has_unflushed_work = true;
}

static void
emit_pending_clear_standalone_locked(struct aurora_device *dev,
                                     const struct aurora_pending_clear *pc)
{
   struct pipe_resource *tex =
      pc ? aurora_res_plane_prsrc(pc->res, pc->is_uv_plane) : NULL;
   if (!dev || !dev->pctx || !pc || !pc->res || !tex)
      return;
   if (!pc->is_dsv && aurora_is_planar_yuv_format(pc->res->dxgi_format)) {
      UINT cnt = (pc->surf.last_layer >= pc->surf.first_layer)
                    ? (pc->surf.last_layer - pc->surf.first_layer + 1u)
                    : 1u;
      pc->res->yuv_gpu_dirty = true;
      pc->res->yuv_ever_gpu_written = true;
      aurora_yuv_mark_slice_gpu_use_locked(dev, pc->res,
                                           pc->surf.first_layer, cnt);
   }
   struct pipe_surface surf = pc->surf;
   surf.texture = tex;
   clear_surface_layers_standalone_locked(dev, &surf, pc->is_dsv, &pc->color,
                                          pc->clear_flags, pc->depth,
                                          pc->stencil);
}

static inline bool
aurora_res_externally_visible(const struct aurora_resource *res)
{
   return res && (res->is_shared || res->is_primary || res->is_direct_scanout);
}

static bool
aurora_has_shared_pending_clears_locked(const struct aurora_device *dev)
{
   if (!dev || dev->pending_clear_count == 0u)
      return false;
   for (UINT i = 0; i < AURORA_MAX_PENDING_CLEARS; ++i) {
      if (dev->pending_clears[i].active &&
          aurora_res_externally_visible(dev->pending_clears[i].res))
         return true;
   }
   return false;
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

/* On Flush / Present / ResolveSharedResource, only externally visible
 * resources (shared, primary, direct-scanout) can be observed outside this
 * device. Private resources keep their deferred clears queued across frame
 * boundaries so freshly allocated / cleared pool textures fold into their
 * first render pass (clr without reload) instead of emitting standalone
 * clear-only passes at Present. */
void
aurora_flush_shared_pending_clears_locked(struct aurora_device *dev)
{
   if (!dev || dev->pending_clear_count == 0u)
      return;
   struct aurora_pending_clear local[AURORA_MAX_PENDING_CLEARS];
   UINT count = 0u;
   for (UINT i = 0; i < AURORA_MAX_PENDING_CLEARS; ++i) {
      if (dev->pending_clears[i].active &&
          aurora_res_externally_visible(dev->pending_clears[i].res)) {
         local[count++] = dev->pending_clears[i];
         remove_pending_clear_slot_locked(dev, i);
      }
   }
   for (UINT i = 0; i < count; ++i)
      emit_pending_clear_standalone_locked(dev, &local[i]);
}

bool
aurora_flush_pending_clears_for_res_locked(struct aurora_device *dev,
                                           struct aurora_resource *res)
{
   if (!dev || !res || dev->pending_clear_count == 0u)
      return false;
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
   return count > 0u;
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

void
aurora_cancel_pending_clear_subres_locked(struct aurora_device *dev,
                                          struct aurora_resource *res,
                                          bool is_uv_plane,
                                          UINT level, UINT layer)
{
   if (!dev || !res || dev->pending_clear_count == 0u)
      return;
   for (UINT i = 0; i < AURORA_MAX_PENDING_CLEARS; ++i) {
      struct aurora_pending_clear *pc = &dev->pending_clears[i];
      if (pc->active && pc->res == res && !pc->is_dsv &&
          pc->is_uv_plane == is_uv_plane &&
          pc->surf.level == level &&
          pc->surf.first_layer == layer &&
          pc->surf.last_layer == layer) {
         remove_pending_clear_slot_locked(dev, i);
      }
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
         if (!copy.is_dsv &&
             aurora_is_planar_yuv_format(copy.res->dxgi_format)) {
            UINT cnt = (copy.surf.last_layer >= copy.surf.first_layer)
                          ? (copy.surf.last_layer - copy.surf.first_layer + 1u)
                          : 1u;
            copy.res->yuv_gpu_dirty = true;
            copy.res->yuv_ever_gpu_written = true;
            aurora_yuv_mark_slice_gpu_use_locked(dev, copy.res,
                                                 copy.surf.first_layer, cnt);
         }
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
   /* Fast path: if this single-layer RTV is already bound in the current
    * framebuffer, sync FB and clear that exact color attachment without
    * breaking the batch! Multi-layer RTVs clear each slice explicitly below. */
   if (surf->first_layer == surf->last_layer) {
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
   }

   /* Unbound single-layer RTV with no active writer: defer until
    * OMSetRenderTargets binds it (or any hazard/flush occurs) so ClearRTV +
    * ClearDSV + Draw fold into one tile render pass with zero split. */
   if (allow_defer && surf->first_layer == surf->last_layer &&
       res && res->dim != D3D10DDIRESOURCE_BUFFER &&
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
               if (aurora_res_externally_visible(res))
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
            if (aurora_res_externally_visible(res))
               dev->has_unflushed_work = true;
            return;
         }
      }
   }

   cancel_pending_clear_for_surf_locked(dev, surf, false, 0u);
   if (res)
      aurora_flush_pending_clears_for_res_locked(dev, res);

   /* Unbound or multi-layer RTV: clear each slice explicitly via 1-target FB. */
   clear_surface_layers_standalone_locked(dev, surf, false, color, 0u, 0.0, 0u);
}

/* Give a new render-target texture created without initial data the zeroed
 * contents WDDM drivers provide (a recycled BO, or its compression metadata,
 * otherwise reads back stale). Each subresource gets an ordinary deferred
 * zero clear, last first so level 0 / layer 0 stays pending: it folds into
 * the first render pass as a load-op clear, is dropped when the application
 * clears that view itself, and is only emitted on its own when the texture is
 * read, copied or mapped first. */
#define AURORA_ZERO_INIT_MAX_SUBRESOURCES 16u
void
aurora_zero_init_render_target_locked(struct aurora_device *dev,
                                      struct aurora_resource *res)
{
   if (!dev || !dev->pctx || !res || !res->prsrc ||
       res->dim == D3D10DDIRESOURCE_BUFFER ||
       ((res->is_shared || res->is_primary) &&
        res->dxgi_format != DXGI_FORMAT_A8_UNORM) ||
       res->yuv_uv_prsrc ||
       aurora_is_planar_yuv_format(res->dxgi_format) ||
       util_format_is_depth_or_stencil(res->prsrc->format) ||
       util_format_is_compressed(res->prsrc->format))
      return;
   const UINT mips = MAX2(res->mip_levels, 1u);
   UINT subresources = 0u;
   for (UINT m = 0; m < mips; ++m) {
      subresources += (res->dim == D3D10DDIRESOURCE_TEXTURE3D)
                         ? u_minify(res->depth, m)
                         : MAX2(res->array_size, 1u);
   }
   if (subresources > AURORA_ZERO_INIT_MAX_SUBRESOURCES)
      return;

   union pipe_color_union zero;
   memset(&zero, 0, sizeof(zero));
   for (UINT m = mips; m-- > 0u;) {
      const UINT layers = (res->dim == D3D10DDIRESOURCE_TEXTURE3D)
                             ? u_minify(res->depth, m)
                             : MAX2(res->array_size, 1u);
      for (UINT l = layers; l-- > 0u;) {
         struct pipe_surface surf;
         memset(&surf, 0, sizeof(surf));
         surf.texture = res->prsrc;
         surf.format = res->prsrc->format;
         surf.level = (uint8_t)m;
         surf.first_layer = (uint16_t)l;
         surf.last_layer = (uint16_t)l;
         clear_rtv_full_locked(dev, res, &surf, &zero, true);
      }
   }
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
   if (surf->first_layer == surf->last_layer &&
       dev->dsv && aurora_dsv_fill_surface(dev->dsv, &bound) &&
       surfaces_match(&bound, surf)) {
      cancel_pending_clear_for_surf_locked(dev, surf, true, clear_flags);
      aurora_sync_framebuffer(dev);
      dev->pctx->clear(dev->pctx, clear_flags, 0u, 0xffu, NULL, &zero,
                       depth, stencil);
      dev->has_unflushed_work = true;
      return;
   }

   if (allow_defer && surf->first_layer == surf->last_layer &&
       res && res->dim != D3D10DDIRESOURCE_BUFFER &&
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
               if (aurora_res_externally_visible(res))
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
            if (aurora_res_externally_visible(res))
               dev->has_unflushed_work = true;
            return;
         }
      }
   }

   cancel_pending_clear_for_surf_locked(dev, surf, true, clear_flags);
   if (res)
      aurora_flush_pending_clears_for_res_locked(dev, res);

   clear_surface_layers_standalone_locked(dev, surf, true, &zero, clear_flags,
                                          depth, stencil);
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
      rs.multisample = 1;
      rs.line_width = 1.0f;
      rs.point_size = 1.0f;
      dev->clear_rast_cso = dev->pctx->create_rasterizer_state(dev->pctx, &rs);
   }

   return dev->clear_vs_cso && dev->clear_fs_cso &&
          dev->clear_blend_cso && dev->clear_dsa_cso && dev->clear_rast_cso;
}

static bool
ensure_clear_dsv_pipeline_locked(struct aurora_device *dev)
{
   if (!ensure_clear_pipeline_locked(dev))
      return false;
   if (dev->clear_dsv_vs_cso && dev->clear_dsv_dsa_cso)
      return true;
   const nir_shader_compiler_options *vs_opts =
      dev->screen->nir_options[MESA_SHADER_VERTEX];
   if (!vs_opts)
      return false;
   if (!dev->clear_dsv_vs_cso) {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX, vs_opts,
                                                     "aurora_clear_dsv_vs");
      b.shader->info.num_ubos = 1;
      nir_variable *pos = nir_variable_create(b.shader, nir_var_shader_out,
                                              glsl_vec4_type(), "gl_Position");
      pos->data.location = VARYING_SLOT_POS;
      nir_def *vid = nir_load_vertex_id(&b);
      nir_def *x = nir_bcsel(&b, nir_ieq_imm(&b, vid, 1),
                             nir_imm_float(&b, 3.0f), nir_imm_float(&b, -1.0f));
      nir_def *y = nir_bcsel(&b, nir_ieq_imm(&b, vid, 2),
                             nir_imm_float(&b, 3.0f), nir_imm_float(&b, -1.0f));
      nir_def *z = nir_load_ubo(&b, 1, 32, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
                                .align_mul = 16, .align_offset = 0,
                                .range_base = 0, .range = 16);
      nir_store_var(&b, pos, nir_vec4(&b, x, y, z, nir_imm_float(&b, 1.0f)), 0xf);
      nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
      struct pipe_shader_state st;
      memset(&st, 0, sizeof(st));
      st.type = PIPE_SHADER_IR_NIR;
      st.ir.nir = b.shader;
      dev->clear_dsv_vs_cso = dev->pctx->create_vs_state(dev->pctx, &st);
   }
   if (!dev->clear_dsv_dsa_cso) {
      struct pipe_depth_stencil_alpha_state ds;
      memset(&ds, 0, sizeof(ds));
      ds.depth_enabled = 1;
      ds.depth_writemask = 1;
      ds.depth_func = PIPE_FUNC_ALWAYS;
      dev->clear_dsv_dsa_cso =
         dev->pctx->create_depth_stencil_alpha_state(dev->pctx, &ds);
   }
   return dev->clear_dsv_vs_cso && dev->clear_dsv_dsa_cso;
}

static void
aurora_float_to_pipe_color(enum pipe_format pf, const FLOAT Color[4],
                           union pipe_color_union *out)
{
   memset(out, 0, sizeof(*out));
   if (util_format_is_pure_uint(pf)) {
      for (unsigned k = 0; k < 4u; ++k) {
         double v = (double)Color[k];
         if (v <= 0.0 || v != v)
            out->ui[k] = 0u;
         else if (v >= (double)UINT32_MAX)
            out->ui[k] = UINT32_MAX;
         else
            out->ui[k] = (uint32_t)v;
      }
   } else if (util_format_is_pure_sint(pf)) {
      for (unsigned k = 0; k < 4u; ++k) {
         double v = (double)Color[k];
         if (v != v)
            out->i[k] = 0;
         else if (v <= (double)INT32_MIN)
            out->i[k] = INT32_MIN;
         else if (v >= (double)INT32_MAX)
            out->i[k] = INT32_MAX;
         else
            out->i[k] = (int32_t)v;
      }
   } else {
      memcpy(out->f, Color, sizeof(float) * 4u);
      /* D3D11 Spec §3.2.3.4 / §3.2.3.5: clamp finite overflow to max finite
       * while preserving +/-Inf and NaN (and negative -> 0 on R11G11B10_FLOAT). */
      if (pf == PIPE_FORMAT_R11G11B10_FLOAT) {
         const float max_c[3] = { 65024.0f, 65024.0f, 64512.0f };
         for (unsigned k = 0; k < 3u; ++k) {
            float v = out->f[k];
            if (v < INFINITY) {
               if (v < 0.0f)
                  v = 0.0f;
               else if (v > max_c[k])
                  v = max_c[k];
               out->f[k] = v;
            }
         }
      } else if (pf == PIPE_FORMAT_R16_FLOAT ||
                 pf == PIPE_FORMAT_R16G16_FLOAT ||
                 pf == PIPE_FORMAT_R16G16B16A16_FLOAT) {
         for (unsigned k = 0; k < 4u; ++k) {
            float v = out->f[k];
            if (isfinite(v)) {
               if (v > 65504.0f)
                  v = 65504.0f;
               else if (v < -65504.0f)
                  v = -65504.0f;
               out->f[k] = v;
            }
         }
      }
   }
}

static enum pipe_format
aurora_raw_uint_format_for_bpp(unsigned bpp)
{
   switch (bpp) {
   case 1u:  return PIPE_FORMAT_R8_UINT;
   case 2u:  return PIPE_FORMAT_R16_UINT;
   case 4u:  return PIPE_FORMAT_R32_UINT;
   case 8u:  return PIPE_FORMAT_R32G32_UINT;
   case 16u: return PIPE_FORMAT_R32G32B32A32_UINT;
   default:  return PIPE_FORMAT_NONE;
   }
}

/* Pack the low N bits of Values[0..3] per channel directly into the raw
 * memory bit layout of pipe_format pf (D3D11 ClearUnorderedAccessViewUint). */
static unsigned
aurora_pack_uav_uint_raw(enum pipe_format pf, const UINT Values[4],
                         uint32_t out_words[4])
{
   memset(out_words, 0, sizeof(uint32_t) * 4u);
   const struct util_format_description *desc = util_format_description(pf);
   if (!desc || desc->block.width != 1 || desc->block.height != 1 ||
       desc->block.bits == 0 || (desc->block.bits % 8u) != 0u) {
      out_words[0] = Values[0];
      return 4u;
   }
   unsigned bpp = desc->block.bits / 8u;
   if (bpp > 16u) {
      out_words[0] = Values[0];
      return 4u;
   }
   uint8_t bytes[16] = {0};
   for (unsigned comp = 0; comp < 4u; ++comp) {
      unsigned sw = desc->swizzle[comp];
      if (sw > PIPE_SWIZZLE_W)
         continue;
      const struct util_format_channel_description *ch = &desc->channel[sw];
      if (ch->size == 0)
         continue;
      uint32_t val = Values[comp];
      if (ch->size < 32u)
         val &= (1u << ch->size) - 1u;
      unsigned bit_pos = ch->shift;
      unsigned rem = ch->size;
      unsigned shift_v = 0u;
      while (rem > 0u) {
         unsigned byte_idx = bit_pos / 8u;
         unsigned bit_in_byte = bit_pos % 8u;
         unsigned take = MIN2(rem, 8u - bit_in_byte);
         uint8_t chunk = (uint8_t)((val >> shift_v) & ((1u << take) - 1u));
         if (byte_idx < sizeof(bytes))
            bytes[byte_idx] |= (uint8_t)(chunk << bit_in_byte);
         bit_pos += take;
         shift_v += take;
         rem -= take;
      }
   }
   memcpy(out_words, bytes, bpp);
   return bpp;
}

/* Pack float clear values into raw pixel bytes according to pf (D3D11
 * ClearUnorderedAccessViewFloat / ClearView). */
static unsigned
aurora_pack_float_raw(enum pipe_format pf, const FLOAT Values[4],
                      uint32_t out_words[4])
{
   memset(out_words, 0, sizeof(uint32_t) * 4u);
   const struct util_format_description *desc = util_format_description(pf);
   if (!desc || desc->block.width != 1 || desc->block.height != 1 ||
       desc->block.bits == 0 || (desc->block.bits % 8u) != 0u ||
       desc->block.bits > 128u) {
      memcpy(&out_words[0], &Values[0], sizeof(uint32_t));
      return 4u;
   }
   unsigned bpp = desc->block.bits / 8u;
   if (util_format_is_pure_integer(pf)) {
      union pipe_color_union c;
      aurora_float_to_pipe_color(pf, Values, &c);
      return aurora_pack_uav_uint_raw(pf, c.ui, out_words);
   }
   uint8_t bytes[16] = {0};
   util_format_pack_rgba(pf, bytes, Values, 1);
   memcpy(out_words, bytes, bpp);
   return bpp;
}

static void
clear_uav_raw_locked(struct aurora_device *dev, struct aurora_uav *uav,
                     struct pipe_resource *tex, const uint32_t words[4],
                     unsigned bpp)
{
   aurora_flush_pending_clears_for_res_locked(dev, uav->res);
   if (uav->is_buffer) {
      UINT off = uav->is_raw_or_struct ? uav->buf_offset : uav->img_templ.u.buf.offset;
      UINT sz = uav->is_raw_or_struct ? uav->buf_size : uav->img_templ.u.buf.size;
      if (dev->pctx->clear_buffer && sz > 0u) {
         unsigned pat_sz = (bpp == 1u || bpp == 2u || bpp == 4u || bpp == 8u || bpp == 16u)
                              ? bpp : 4u;
         if ((sz % pat_sz) != 0u)
            pat_sz = 4u;
         dev->pctx->clear_buffer(dev->pctx, tex, off, sz, words, pat_sz);
         dev->has_unflushed_work = true;
      }
      return;
   }

   enum pipe_format raw_pf = aurora_raw_uint_format_for_bpp(bpp);
   struct pipe_surface surf;
   memset(&surf, 0, sizeof(surf));
   surf.texture = tex;
   surf.format = (raw_pf != PIPE_FORMAT_NONE) ? raw_pf : uav->img_templ.format;
   surf.level = uav->img_templ.u.tex.level;
   surf.first_layer = uav->img_templ.u.tex.first_layer;
   surf.last_layer = uav->img_templ.u.tex.last_layer;

   union pipe_color_union c;
   memset(&c, 0, sizeof(c));
   if (raw_pf == PIPE_FORMAT_R8_UINT) {
      c.ui[0] = words[0] & 0xffu;
   } else if (raw_pf == PIPE_FORMAT_R16_UINT) {
      c.ui[0] = words[0] & 0xffffu;
   } else if (raw_pf == PIPE_FORMAT_R32_UINT) {
      c.ui[0] = words[0];
   } else if (raw_pf == PIPE_FORMAT_R32G32_UINT) {
      c.ui[0] = words[0];
      c.ui[1] = words[1];
   } else {
      memcpy(c.ui, words, sizeof(c.ui));
   }
   clear_surface_layers_standalone_locked(dev, &surf, false, &c, 0u, 0.0, 0u);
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

   union pipe_color_union c_conv;
   aurora_float_to_pipe_color(surf->format, Color, &c_conv);

   UINT sw = u_minify(surf->texture->width0, surf->level);
   UINT sh = u_minify(surf->texture->height0, surf->level);
   unsigned first_lyr = surf->first_layer;
   unsigned last_lyr = MAX2(surf->last_layer, first_lyr);

   /* Fast path: if single-layer surf is already bound as the sole color target
    * (cbufs[0]) and any bound DSV does not shrink the framebuffer below sw x sh,
    * reuse the active framebuffer instead of splitting the batch. */
   bool reuse_fb = false;
   if (first_lyr == last_lyr && dev->num_rtvs == 1u && dev->rtvs[0]) {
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
   void *saved_gs = dev->bound_gs_cso;
   void *saved_blend = dev->bound_blend_cso;
   aurora_bind_vs_locked(dev, dev->clear_vs_cso);
   aurora_bind_fs_locked(dev, dev->clear_fs_cso);
   aurora_bind_gs_locked(dev, NULL);
   if (dev->hs && dev->pctx->bind_tcs_state)
      dev->pctx->bind_tcs_state(dev->pctx, NULL);
   if (dev->ds && dev->pctx->bind_tes_state)
      dev->pctx->bind_tes_state(dev->pctx, NULL);
   aurora_bind_blend_locked(dev, dev->clear_blend_cso);
   aurora_bind_dsa_locked(dev, dev->clear_dsa_cso);
   aurora_bind_rast_locked(dev, dev->clear_rast_cso);
   aurora_bind_velems_locked(dev, dev->empty_velems_cso);
   bool sample_mask_changed = (dev->sample_mask != 0xffffffffu);
   if (sample_mask_changed)
      dev->pctx->set_sample_mask(dev->pctx, 0xffffffffu);

   struct pipe_constant_buffer cb;
   memset(&cb, 0, sizeof(cb));
   cb.user_buffer = c_conv.f;
   cb.buffer_size = sizeof(float) * 4u;
   dev->pctx->set_constant_buffer(dev->pctx, MESA_SHADER_FRAGMENT, 0, &cb);

   struct pipe_draw_info info;
   memset(&info, 0, sizeof(info));
   info.mode = MESA_PRIM_TRIANGLES;
   info.instance_count = 1;
   struct pipe_draw_start_count_bias draw = { .start = 0, .count = 3, .index_bias = 0 };

   for (unsigned lyr = first_lyr; lyr <= last_lyr; ++lyr) {
      if (!reuse_fb) {
         struct pipe_framebuffer_state fb;
         memset(&fb, 0, sizeof(fb));
         fb.width = sw;
         fb.height = sh;
         fb.nr_cbufs = 1;
         fb.cbufs[0] = *surf;
         fb.cbufs[0].first_layer = lyr;
         fb.cbufs[0].last_layer = lyr;
         dev->pctx->set_framebuffer_state(dev->pctx, &fb);
      }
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
   }

   /* Restore caller's pipeline state. */
   aurora_bind_vs_locked(dev, saved_vs ? saved_vs : (dev->vs ? dev->vs->cso : NULL));
   aurora_bind_fs_locked(dev, saved_fs);
   aurora_bind_gs_locked(dev, saved_gs);
   if (dev->hs && dev->pctx->bind_tcs_state)
      dev->pctx->bind_tcs_state(dev->pctx, dev->hs->cso);
   if (dev->ds && dev->pctx->bind_tes_state)
      dev->pctx->bind_tes_state(dev->pctx, dev->ds->cso);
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
   if (dev->cb_res[AURORA_STAGE_PS][0] && dev->cb_res[AURORA_STAGE_PS][0]->cb_cpu) {
      dev->cb_bound_ver[AURORA_STAGE_PS][0] = 0u;
      dev->cb_dirty[AURORA_STAGE_PS] = true;
   } else {
      dev->pctx->set_constant_buffer(dev->pctx, MESA_SHADER_FRAGMENT, 0,
         dev->cbs[AURORA_STAGE_PS][0].buffer ? &dev->cbs[AURORA_STAGE_PS][0] : NULL);
   }
   if (vp_changed && dev->num_viewports > 0u)
      dev->pctx->set_viewport_states(dev->pctx, 0, dev->num_viewports, dev->viewports);
   if (dev->num_scissors > 0u) {
      dev->pctx->set_scissor_states(dev->pctx, 0, dev->num_scissors, dev->scissors);
   } else {
      dev->pctx->set_scissor_states(dev->pctx, 0, 1, &dev->scissors[0]);
      dev->scissor_dirty = true;
   }
   if (!reuse_fb)
      dev->fb_dirty = true;
}

static void
clear_dsv_rects_locked(struct aurora_device *dev, struct aurora_resource *res,
                       const struct pipe_surface *surf,
                       FLOAT depth_val, const D3D10_DDI_RECT *pRects,
                       UINT NumRects)
{
   if (res)
      aurora_flush_pending_clears_for_res_locked(dev, res);
   if (!ensure_clear_dsv_pipeline_locked(dev))
      return;

   UINT sw = u_minify(surf->texture->width0, surf->level);
   UINT sh = u_minify(surf->texture->height0, surf->level);
   unsigned first_lyr = surf->first_layer;
   unsigned last_lyr = MAX2(surf->last_layer, first_lyr);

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
   dev->pctx->set_viewport_states(dev->pctx, 0, 1, &vp);

   void *saved_velems = dev->bound_velems_cso;
   void *saved_vs = dev->bound_vs_cso;
   void *saved_fs = dev->bound_fs_cso;
   void *saved_gs = dev->bound_gs_cso;
   void *saved_blend = dev->bound_blend_cso;
   aurora_bind_vs_locked(dev, dev->clear_dsv_vs_cso);
   aurora_bind_fs_locked(dev, dev->clear_fs_cso);
   aurora_bind_gs_locked(dev, NULL);
   if (dev->hs && dev->pctx->bind_tcs_state)
      dev->pctx->bind_tcs_state(dev->pctx, NULL);
   if (dev->ds && dev->pctx->bind_tes_state)
      dev->pctx->bind_tes_state(dev->pctx, NULL);
   aurora_bind_blend_locked(dev, dev->clear_blend_cso);
   aurora_bind_dsa_locked(dev, dev->clear_dsv_dsa_cso);
   aurora_bind_rast_locked(dev, dev->clear_rast_cso);
   aurora_bind_velems_locked(dev, dev->empty_velems_cso);
   bool sample_mask_changed = (dev->sample_mask != 0xffffffffu);
   if (sample_mask_changed)
      dev->pctx->set_sample_mask(dev->pctx, 0xffffffffu);

   float zbuf[4] = { depth_val, 0.0f, 0.0f, 0.0f };
   struct pipe_constant_buffer cb;
   memset(&cb, 0, sizeof(cb));
   cb.user_buffer = zbuf;
   cb.buffer_size = sizeof(zbuf);
   dev->pctx->set_constant_buffer(dev->pctx, MESA_SHADER_VERTEX, 0, &cb);

   struct pipe_draw_info info;
   memset(&info, 0, sizeof(info));
   info.mode = MESA_PRIM_TRIANGLES;
   info.instance_count = 1;
   struct pipe_draw_start_count_bias draw = { .start = 0, .count = 3, .index_bias = 0 };

   for (unsigned lyr = first_lyr; lyr <= last_lyr; ++lyr) {
      struct pipe_framebuffer_state fb;
      memset(&fb, 0, sizeof(fb));
      fb.width = sw;
      fb.height = sh;
      fb.nr_cbufs = 0;
      fb.zsbuf = *surf;
      fb.zsbuf.first_layer = lyr;
      fb.zsbuf.last_layer = lyr;
      dev->pctx->set_framebuffer_state(dev->pctx, &fb);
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
   }

   aurora_bind_vs_locked(dev, saved_vs ? saved_vs : (dev->vs ? dev->vs->cso : NULL));
   aurora_bind_fs_locked(dev, saved_fs);
   aurora_bind_gs_locked(dev, saved_gs);
   if (dev->hs && dev->pctx->bind_tcs_state)
      dev->pctx->bind_tcs_state(dev->pctx, dev->hs->cso);
   if (dev->ds && dev->pctx->bind_tes_state)
      dev->pctx->bind_tes_state(dev->pctx, dev->ds->cso);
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
   if (dev->cb_res[AURORA_STAGE_VS][0] && dev->cb_res[AURORA_STAGE_VS][0]->cb_cpu) {
      dev->cb_bound_ver[AURORA_STAGE_VS][0] = 0u;
      dev->cb_dirty[AURORA_STAGE_VS] = true;
   } else {
      dev->pctx->set_constant_buffer(dev->pctx, MESA_SHADER_VERTEX, 0,
         dev->cbs[AURORA_STAGE_VS][0].buffer ? &dev->cbs[AURORA_STAGE_VS][0] : NULL);
   }
   if (dev->num_viewports > 0u)
      dev->pctx->set_viewport_states(dev->pctx, 0, dev->num_viewports, dev->viewports);
   if (dev->num_scissors > 0u) {
      dev->pctx->set_scissor_states(dev->pctx, 0, dev->num_scissors, dev->scissors);
   } else {
      dev->pctx->set_scissor_states(dev->pctx, 0, 1, &dev->scissors[0]);
      dev->scissor_dirty = true;
   }
   dev->fb_dirty = true;
}

void APIENTRY
aurora_ClearRenderTargetView(D3D10DDI_HDEVICE hDevice,
                             D3D10DDI_HRENDERTARGETVIEW hRTV, FLOAT Color[4])
{
   AGX_PERF_SITE_SCOPE(AGX_PERF_SITE_DRAW);
   struct aurora_device *dev = (struct aurora_device *)hDevice.pDrvPrivate;
   struct aurora_rtv *rtv = (struct aurora_rtv *)hRTV.pDrvPrivate;
   if (!dev || !dev->pctx || !rtv || !Color)
      return;

   aurora_lock(dev);
   if (rtv->dim == D3D10DDIRESOURCE_BUFFER) {
      struct pipe_resource *tex =
         aurora_res_plane_prsrc(rtv->res, rtv->is_uv_plane);
      if (tex && dev->pctx->clear_buffer) {
         uint32_t words[4];
         unsigned bpp = aurora_pack_float_raw(rtv->surf.format, Color, words);
         UINT off = rtv->buf_first_elem * bpp;
         UINT sz = rtv->buf_num_elems * bpp;
         if (sz > 0u && off < rtv->res->width) {
            sz = MIN2(sz, rtv->res->width - off);
            dev->pctx->clear_buffer(dev->pctx, tex, off, sz, words, bpp);
            dev->has_unflushed_work = true;
         }
      }
      aurora_unlock(dev);
      return;
   }
   struct pipe_surface surf;
   if (aurora_rtv_fill_surface(rtv, &surf)) {
      if (aurora_is_planar_yuv_format(rtv->res->dxgi_format)) {
         rtv->res->yuv_gpu_dirty = true;
         rtv->res->yuv_ever_gpu_written = true;
         aurora_yuv_mark_slice_gpu_use_locked(
            dev, rtv->res, surf.first_layer,
            surf.last_layer - surf.first_layer + 1u);
      }
      union pipe_color_union c;
      if (aurora_rtv_is_a8(rtv)) {
         c.f[0] = Color[3];
         c.f[1] = Color[3];
         c.f[2] = Color[3];
         c.f[3] = Color[3];
      } else {
         aurora_float_to_pipe_color(surf.format, Color, &c);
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
   AGX_PERF_SITE_SCOPE(AGX_PERF_SITE_DRAW);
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
   AGX_PERF_SITE_SCOPE(AGX_PERF_SITE_DRAW);
   struct aurora_device *dev = (struct aurora_device *)hDevice.pDrvPrivate;
   if (!dev || !dev->pctx || !hView || !Color)
      return;

   aurora_lock(dev);
   if (ViewType == D3D10DDI_HT_RENDERTARGETVIEW) {
      struct aurora_rtv *rtv = (struct aurora_rtv *)hView;
      if (rtv->dim == D3D10DDIRESOURCE_BUFFER) {
         struct pipe_resource *tex =
            aurora_res_plane_prsrc(rtv->res, rtv->is_uv_plane);
         if (tex && dev->pctx->clear_buffer) {
            uint32_t words[4];
            unsigned bpp = aurora_pack_float_raw(rtv->surf.format, Color, words);
            if (!pRects || NumRects == 0u) {
               UINT off = rtv->buf_first_elem * bpp;
               UINT sz = rtv->buf_num_elems * bpp;
               if (sz > 0u && off < rtv->res->width) {
                  sz = MIN2(sz, rtv->res->width - off);
                  dev->pctx->clear_buffer(dev->pctx, tex, off, sz, words, bpp);
                  dev->has_unflushed_work = true;
               }
            } else {
               for (UINT i = 0; i < NumRects; ++i) {
                  LONG l = CLAMP(pRects[i].left, 0, (LONG)rtv->buf_num_elems);
                  LONG r = CLAMP(pRects[i].right, 0, (LONG)rtv->buf_num_elems);
                  if (r <= l || pRects[i].bottom <= pRects[i].top)
                     continue;
                  UINT off = (rtv->buf_first_elem + (UINT)l) * bpp;
                  UINT sz = (UINT)(r - l) * bpp;
                  if (off < rtv->res->width) {
                     sz = MIN2(sz, rtv->res->width - off);
                     dev->pctx->clear_buffer(dev->pctx, tex, off, sz, words, bpp);
                     dev->has_unflushed_work = true;
                  }
               }
            }
         }
         aurora_unlock(dev);
         return;
      }
      struct pipe_surface surf;
      if (aurora_rtv_fill_surface(rtv, &surf)) {
         if (aurora_is_planar_yuv_format(rtv->res->dxgi_format)) {
            rtv->res->yuv_gpu_dirty = true;
            rtv->res->yuv_ever_gpu_written = true;
            aurora_yuv_mark_slice_gpu_use_locked(
               dev, rtv->res, surf.first_layer,
               surf.last_layer - surf.first_layer + 1u);
         }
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
            aurora_float_to_pipe_color(surf.format, clr, &c);
            clear_rtv_full_locked(dev, rtv->res, &surf, &c, true);
         } else {
            clear_rtv_rects_locked(dev, rtv->res, &surf, clr, pRects, NumRects);
         }
      }
   } else if (ViewType == D3D10DDI_HT_DEPTHSTENCILVIEW) {
      struct aurora_dsv *dsv = (struct aurora_dsv *)hView;
      struct pipe_surface surf;
      if (aurora_dsv_fill_surface(dsv, &surf)) {
         UINT sw = u_minify(surf.texture->width0, surf.level);
         UINT sh = u_minify(surf.texture->height0, surf.level);
         bool full = (!pRects || NumRects == 0u ||
                      (NumRects == 1u &&
                       pRects[0].left <= 0 && pRects[0].top <= 0 &&
                       pRects[0].right >= (LONG)sw &&
                       pRects[0].bottom >= (LONG)sh));
         if (full) {
            clear_dsv_full_locked(dev, dsv->res, &surf, PIPE_CLEAR_DEPTH,
                                  (double)Color[0], 0u, true);
         } else {
            clear_dsv_rects_locked(dev, dsv->res, &surf, Color[0], pRects, NumRects);
         }
      }
   } else if (ViewType == D3D11DDI_HT_UNORDEREDACCESSVIEW) {
      struct aurora_uav *uav = (struct aurora_uav *)hView;
      struct pipe_resource *tex =
         (uav && uav->res) ? aurora_res_plane_prsrc(uav->res, uav->is_uv_plane) : NULL;
      if (uav && uav->res && tex) {
         if (aurora_is_planar_yuv_format(uav->res->dxgi_format)) {
            uav->res->yuv_gpu_dirty = true;
            uav->res->yuv_ever_gpu_written = true;
            aurora_yuv_mark_slice_gpu_use_locked(
               dev, uav->res, uav->img_templ.u.tex.first_layer,
               uav->img_templ.u.tex.last_layer -
                  uav->img_templ.u.tex.first_layer + 1u);
         }
         if (uav->is_buffer) {
            aurora_flush_pending_clears_for_res_locked(dev, uav->res);
            uint32_t words[4] = {0};
            unsigned bpp = 4u;
            if (uav->is_raw_or_struct) {
               memcpy(&words[0], &Color[0], sizeof(uint32_t));
            } else {
               bpp = aurora_pack_float_raw(uav->img_templ.format, Color, words);
            }
            UINT base_off = uav->is_raw_or_struct ? uav->buf_offset : uav->img_templ.u.buf.offset;
            UINT total_sz = uav->is_raw_or_struct ? uav->buf_size : uav->img_templ.u.buf.size;
            UINT total_elems = bpp ? (total_sz / bpp) : 0u;
            if (!pRects || NumRects == 0u) {
               clear_uav_raw_locked(dev, uav, tex, words, bpp);
            } else if (dev->pctx->clear_buffer) {
               for (UINT i = 0; i < NumRects; ++i) {
                  LONG l = CLAMP(pRects[i].left, 0, (LONG)total_elems);
                  LONG r = CLAMP(pRects[i].right, 0, (LONG)total_elems);
                  if (r <= l || pRects[i].bottom <= pRects[i].top)
                     continue;
                  dev->pctx->clear_buffer(dev->pctx, tex, base_off + (UINT)l * bpp,
                                          (UINT)(r - l) * bpp, words, bpp);
                  dev->has_unflushed_work = true;
               }
            }
         } else {
            struct pipe_surface surf;
            memset(&surf, 0, sizeof(surf));
            surf.texture = tex;
            surf.format = uav->img_templ.format;
            surf.level = uav->img_templ.u.tex.level;
            surf.first_layer = uav->img_templ.u.tex.first_layer;
            surf.last_layer = uav->img_templ.u.tex.last_layer;
            UINT sw = u_minify(tex->width0, surf.level);
            UINT sh = u_minify(tex->height0, surf.level);
            bool full = (!pRects || NumRects == 0u ||
                         (NumRects == 1u &&
                          pRects[0].left <= 0 && pRects[0].top <= 0 &&
                          pRects[0].right >= (LONG)sw &&
                          pRects[0].bottom >= (LONG)sh));
            if (full) {
               uint32_t words[4];
               unsigned bpp = aurora_pack_float_raw(surf.format, Color, words);
               clear_uav_raw_locked(dev, uav, tex, words, bpp);
            } else {
               clear_rtv_rects_locked(dev, uav->res, &surf, Color, pRects, NumRects);
            }
         }
      }
   }
   aurora_unlock(dev);
}

void APIENTRY
aurora_ClearUAVUint(D3D10DDI_HDEVICE hDevice, D3D11DDI_HUNORDEREDACCESSVIEW hUAV,
                    const UINT Values[4])
{
   AGX_PERF_SITE_SCOPE(AGX_PERF_SITE_DRAW);
   struct aurora_device *dev = (struct aurora_device *)hDevice.pDrvPrivate;
   struct aurora_uav *uav = (struct aurora_uav *)hUAV.pDrvPrivate;
   struct pipe_resource *tex =
      uav ? aurora_res_plane_prsrc(uav->res, uav->is_uv_plane) : NULL;
   if (!dev || !dev->pctx || !uav || !uav->res || !tex || !Values)
      return;

   aurora_lock(dev);
   if (aurora_is_planar_yuv_format(uav->res->dxgi_format)) {
      uav->res->yuv_gpu_dirty = true;
      uav->res->yuv_ever_gpu_written = true;
      aurora_yuv_mark_slice_gpu_use_locked(
         dev, uav->res, uav->img_templ.u.tex.first_layer,
         uav->img_templ.u.tex.last_layer -
            uav->img_templ.u.tex.first_layer + 1u);
   }
   uint32_t words[4] = { Values[0], Values[1], Values[2], Values[3] };
   unsigned bpp = 4u;
   if (!uav->is_raw_or_struct) {
      bpp = aurora_pack_uav_uint_raw(uav->img_templ.format, Values, words);
   }
   clear_uav_raw_locked(dev, uav, tex, words, bpp);
   aurora_unlock(dev);
}

void APIENTRY
aurora_ClearUAVFloat(D3D10DDI_HDEVICE hDevice, D3D11DDI_HUNORDEREDACCESSVIEW hUAV,
                     const FLOAT Values[4])
{
   AGX_PERF_SITE_SCOPE(AGX_PERF_SITE_DRAW);
   struct aurora_device *dev = (struct aurora_device *)hDevice.pDrvPrivate;
   struct aurora_uav *uav = (struct aurora_uav *)hUAV.pDrvPrivate;
   struct pipe_resource *tex =
      uav ? aurora_res_plane_prsrc(uav->res, uav->is_uv_plane) : NULL;
   if (!dev || !dev->pctx || !uav || !uav->res || !tex || !Values)
      return;

   aurora_lock(dev);
   if (aurora_is_planar_yuv_format(uav->res->dxgi_format)) {
      uav->res->yuv_gpu_dirty = true;
      uav->res->yuv_ever_gpu_written = true;
      aurora_yuv_mark_slice_gpu_use_locked(
         dev, uav->res, uav->img_templ.u.tex.first_layer,
         uav->img_templ.u.tex.last_layer -
            uav->img_templ.u.tex.first_layer + 1u);
   }
   uint32_t words[4] = {0};
   unsigned bpp = 4u;
   if (uav->is_raw_or_struct) {
      memcpy(&words[0], &Values[0], sizeof(uint32_t));
   } else {
      bpp = aurora_pack_float_raw(uav->img_templ.format, Values, words);
   }
   clear_uav_raw_locked(dev, uav, tex, words, bpp);
   aurora_unlock(dev);
}

void APIENTRY
aurora_CopyStructureCount(D3D10DDI_HDEVICE hDevice, D3D10DDI_HRESOURCE hDst,
                          UINT DstOffset, D3D11DDI_HUNORDEREDACCESSVIEW hUAV)
{
   AGX_PERF_SITE_SCOPE(AGX_PERF_SITE_DRAW);
   struct aurora_device *dev = (struct aurora_device *)hDevice.pDrvPrivate;
   struct aurora_resource *dst = (struct aurora_resource *)hDst.pDrvPrivate;
   struct aurora_uav *uav = (struct aurora_uav *)hUAV.pDrvPrivate;
   if (!dev || !dev->pctx || !dst || !uav || !uav->counter_res)
      return;

   aurora_lock(dev);
   if (dev->pctx->memory_barrier)
      dev->pctx->memory_barrier(dev->pctx, PIPE_BARRIER_ALL);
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
   /* invalidate_resource discards the ENTIRE pipe_resource across all mips and
    * layers. Only invoke it for whole-resource Discard or single-subresource
    * resources so single-slice/mip DiscardView never corrupts sibling views. */
   bool whole_res = (ResourceType == D3D10DDI_HT_RESOURCE) ||
                    (res->mip_levels <= 1u && res->array_size <= 1u &&
                     res->depth <= 1u);
   if (whole_res) {
      dev->pctx->invalidate_resource(dev->pctx, plane_res);
      if (ResourceType == D3D10DDI_HT_RESOURCE && res->yuv_uv_prsrc)
         dev->pctx->invalidate_resource(dev->pctx, res->yuv_uv_prsrc);
   }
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
   if (srv->dim == D3D10DDIRESOURCE_BUFFER ||
       srv->dim == D3D11DDIRESOURCE_BUFFEREX ||
       srv->is_raw_or_struct || res->target == PIPE_BUFFER)
      return;
   if (!(srv->res->misc_flags & D3D10_DDI_RESOURCE_AUTO_GEN_MIP_MAP) ||
       !(srv->res->bind_flags & D3D10_DDI_BIND_RENDER_TARGET))
      return;
   if (util_format_is_pure_integer(srv->templ.format) ||
       util_format_is_depth_or_stencil(srv->templ.format) ||
       util_format_is_compressed(srv->templ.format))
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
      info.src.box.width = (int)u_minify(res->width0, lvl);
      info.src.box.height = (int)u_minify(res->height0, lvl);

      info.dst.resource = res;
      info.dst.level = lvl + 1u;
      info.dst.format = srv->templ.format;
      info.dst.box.width = (int)u_minify(res->width0, lvl + 1u);
      info.dst.box.height = (int)u_minify(res->height0, lvl + 1u);

      if (res->target == PIPE_TEXTURE_3D) {
         info.src.box.z = 0;
         info.src.box.depth = (int)u_minify(res->depth0, lvl);
         info.dst.box.z = 0;
         info.dst.box.depth = (int)u_minify(res->depth0, lvl + 1u);
      } else {
         info.src.box.z = (int)first_lyr;
         info.src.box.depth = (int)(last_lyr - first_lyr + 1u);
         info.dst.box.z = (int)first_lyr;
         info.dst.box.depth = (int)(last_lyr - first_lyr + 1u);
      }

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
aurora_CalcPrivateGSWithSOSize(D3D10DDI_HDEVICE d, const VOID *p, const VOID *sigs)
{ (void)d; (void)p; (void)sigs; return sizeof(struct aurora_shader); }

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

#define AURORA_COPY_DETECT_MAX_SSA 128u

static bool
aurora_eval_nir_alu(const nir_alu_instr *alu,
                    nir_const_value vals[AURORA_COPY_DETECT_MAX_SSA][NIR_MAX_VEC_COMPONENTS],
                    const bool valid[AURORA_COPY_DETECT_MAX_SSA],
                    unsigned float_controls_mode)
{
   const nir_op_info *info = &nir_op_infos[alu->op];
   if (alu->def.index >= AURORA_COPY_DETECT_MAX_SSA ||
       alu->def.num_components > NIR_MAX_VEC_COMPONENTS ||
       info->num_inputs > NIR_ALU_MAX_INPUTS)
      return false;

   nir_const_value src[NIR_ALU_MAX_INPUTS][NIR_MAX_VEC_COMPONENTS];
   nir_const_value *src_ptrs[NIR_ALU_MAX_INPUTS];
   memset(src, 0, sizeof(src));

   for (unsigned i = 0; i < info->num_inputs; ++i) {
      const nir_def *s = alu->src[i].src.ssa;
      if (!s || s->index >= AURORA_COPY_DETECT_MAX_SSA || !valid[s->index])
         return false;
      unsigned ncomp = nir_ssa_alu_instr_src_components(alu, i);
      if (ncomp > NIR_MAX_VEC_COMPONENTS)
         return false;
      for (unsigned j = 0; j < ncomp; ++j) {
         unsigned sw = alu->src[i].swizzle[j];
         if (sw >= s->num_components)
            return false;
         src[i][j] = vals[s->index][sw];
      }
      src_ptrs[i] = src[i];
   }

   unsigned bit_size = 0;
   if (!nir_alu_type_get_type_size(info->output_type)) {
      bit_size = alu->def.bit_size;
   } else {
      for (unsigned i = 0; i < info->num_inputs; ++i) {
         if (!nir_alu_type_get_type_size(info->input_types[i])) {
            bit_size = alu->src[i].src.ssa->bit_size;
            break;
         }
      }
   }
   if (bit_size == 0)
      bit_size = 32;

   memset(vals[alu->def.index], 0, sizeof(vals[alu->def.index]));
   nir_eval_const_opcode(alu->op, vals[alu->def.index], NULL,
                         alu->def.num_components, bit_size, src_ptrs,
                         float_controls_mode);
   return true;
}

static bool
aurora_vs_is_fullscreen_tri_copy(const nir_shader *nir)
{
   if (!nir || nir->info.stage != MESA_SHADER_VERTEX)
      return false;
   if (nir->info.outputs_written != BITFIELD64_BIT(VARYING_SLOT_POS) ||
       nir->info.inputs_read != 0 ||
       nir->info.num_ubos != 0 || nir->info.num_ssbos != 0 ||
       nir->info.num_images != 0 || nir->info.writes_memory ||
       !BITSET_IS_EMPTY(nir->info.textures_used))
      return false;
   BITSET_DECLARE(sv, SYSTEM_VALUE_MAX);
   BITSET_COPY(sv, nir->info.system_values_read);
   BITSET_CLEAR(sv, SYSTEM_VALUE_VERTEX_ID);
   BITSET_CLEAR(sv, SYSTEM_VALUE_VERTEX_ID_ZERO_BASE);
   BITSET_CLEAR(sv, SYSTEM_VALUE_FIRST_VERTEX);
   if (!BITSET_IS_EMPTY(sv))
      return false;

   nir_function_impl *impl = nir_shader_get_entrypoint((nir_shader *)nir);
   if (!impl || impl->ssa_alloc == 0 ||
       impl->ssa_alloc > AURORA_COPY_DETECT_MAX_SSA ||
       !exec_list_is_singular(&impl->body))
      return false;
   nir_cf_node *node = exec_node_data(nir_cf_node, exec_list_get_head(&impl->body), node);
   if (node->type != nir_cf_node_block)
      return false;
   nir_block *block = nir_cf_node_as_block(node);

   float ndc[3][3];
   for (uint32_t vid = 0; vid < 3u; ++vid) {
      nir_const_value vals[AURORA_COPY_DETECT_MAX_SSA][NIR_MAX_VEC_COMPONENTS];
      bool valid[AURORA_COPY_DETECT_MAX_SSA];
      memset(valid, 0, sizeof(valid));
      uint32_t pos_deref_idx = UINT32_MAX;
      bool pos_written = false;
      float clip[4] = { 0 };

      nir_foreach_instr(instr, block) {
         switch (instr->type) {
         case nir_instr_type_load_const: {
            nir_load_const_instr *lc = nir_instr_as_load_const(instr);
            if (lc->def.index >= AURORA_COPY_DETECT_MAX_SSA ||
                lc->def.num_components > NIR_MAX_VEC_COMPONENTS)
               return false;
            memcpy(vals[lc->def.index], lc->value,
                   lc->def.num_components * sizeof(nir_const_value));
            valid[lc->def.index] = true;
            break;
         }
         case nir_instr_type_alu: {
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (!aurora_eval_nir_alu(alu, vals, valid,
                                     nir->info.float_controls_execution_mode))
               return false;
            valid[alu->def.index] = true;
            break;
         }
         case nir_instr_type_deref: {
            nir_deref_instr *d = nir_instr_as_deref(instr);
            if (d->deref_type != nir_deref_type_var ||
                d->modes != nir_var_shader_out ||
                !d->var || d->var->data.location != VARYING_SLOT_POS)
               return false;
            pos_deref_idx = d->def.index;
            break;
         }
         case nir_instr_type_intrinsic: {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_vertex_id ||
                intr->intrinsic == nir_intrinsic_load_vertex_id_zero_base) {
               if (intr->def.index >= AURORA_COPY_DETECT_MAX_SSA)
                  return false;
               vals[intr->def.index][0].u32 = vid;
               valid[intr->def.index] = true;
            } else if (intr->intrinsic == nir_intrinsic_load_first_vertex) {
               if (intr->def.index >= AURORA_COPY_DETECT_MAX_SSA)
                  return false;
               vals[intr->def.index][0].u32 = 0u;
               valid[intr->def.index] = true;
            } else if (intr->intrinsic == nir_intrinsic_store_deref) {
               if (intr->src[0].ssa->index != pos_deref_idx ||
                   nir_intrinsic_write_mask(intr) != 0xfu ||
                   intr->src[1].ssa->num_components != 4 ||
                   intr->src[1].ssa->bit_size != 32 ||
                   intr->src[1].ssa->index >= AURORA_COPY_DETECT_MAX_SSA ||
                   !valid[intr->src[1].ssa->index])
                  return false;
               for (unsigned c = 0; c < 4u; ++c)
                  clip[c] = vals[intr->src[1].ssa->index][c].f32;
               pos_written = true;
            } else {
               return false;
            }
            break;
         }
         case nir_instr_type_undef:
            break;
         default:
            return false;
         }
      }
      if (!pos_written || !isfinite(clip[0]) || !isfinite(clip[1]) ||
          !isfinite(clip[2]) || !isfinite(clip[3]) || clip[3] <= 0.0f)
         return false;
      ndc[vid][0] = clip[0] / clip[3];
      ndc[vid][1] = clip[1] / clip[3];
      ndc[vid][2] = clip[2] / clip[3];
      if (ndc[vid][2] < 0.0f || ndc[vid][2] > 1.0f)
         return false;
   }

   float area2 = (ndc[1][0] - ndc[0][0]) * (ndc[2][1] - ndc[0][1]) -
                 (ndc[1][1] - ndc[0][1]) * (ndc[2][0] - ndc[0][0]);
   if (!isfinite(area2) || fabsf(area2) < 4.0f)
      return false;
   float sign = (area2 > 0.0f) ? 1.0f : -1.0f;
   static const float corners[4][2] = {
      { -1.0f, -1.0f }, { 1.0f, -1.0f }, { -1.0f, 1.0f }, { 1.0f, 1.0f },
   };
   for (unsigned ci = 0; ci < 4u; ++ci) {
      float px = corners[ci][0], py = corners[ci][1];
      for (unsigned e = 0; e < 3u; ++e) {
         unsigned n = (e + 1u) % 3u;
         float cross = (ndc[n][0] - ndc[e][0]) * (py - ndc[e][1]) -
                       (ndc[n][1] - ndc[e][1]) * (px - ndc[e][0]);
         if (cross * sign < -1e-4f)
            return false;
      }
   }
   return true;
}

static bool
aurora_ps_is_point_copy_t0(const nir_shader *nir)
{
   if (!nir || nir->info.stage != MESA_SHADER_FRAGMENT)
      return false;
   if (nir->info.outputs_written != BITFIELD64_BIT(FRAG_RESULT_DATA0) ||
       (nir->info.inputs_read & ~BITFIELD64_BIT(VARYING_SLOT_POS)) != 0 ||
       nir->info.num_ubos != 0 || nir->info.num_ssbos != 0 ||
       nir->info.num_images != 0 || nir->info.writes_memory ||
       nir->info.fs.uses_discard || nir->info.fs.uses_sample_shading ||
       !nir->info.fs.origin_upper_left || nir->info.fs.pixel_center_integer)
      return false;
   BITSET_DECLARE(sv, SYSTEM_VALUE_MAX);
   BITSET_COPY(sv, nir->info.system_values_read);
   BITSET_CLEAR(sv, SYSTEM_VALUE_FRAG_COORD);
   if (!BITSET_IS_EMPTY(sv))
      return false;

   nir_function_impl *impl = nir_shader_get_entrypoint((nir_shader *)nir);
   if (!impl || impl->ssa_alloc == 0 ||
       impl->ssa_alloc > AURORA_COPY_DETECT_MAX_SSA ||
       !exec_list_is_singular(&impl->body))
      return false;
   nir_cf_node *node = exec_node_data(nir_cf_node, exec_list_get_head(&impl->body), node);
   if (node->type != nir_cf_node_block)
      return false;
   nir_block *block = nir_cf_node_as_block(node);

   static const struct {
      int32_t x, y;
      float rgba[4];
   } tests[4] = {
      { 0, 0, { 0.125f, 0.375f, 0.625f, 0.875f } },
      { 13, 29, { 0.9375f, 0.4375f, 0.1875f, 0.0625f } },
      { 1023, 767, { 0.25f, 0.75f, 0.5f, 1.0f } },
      { 2559, 1439, { 0.8125f, 0.1875f, 0.3125f, 0.6875f } },
   };

   for (unsigned ti = 0; ti < 4u; ++ti) {
      nir_const_value vals[AURORA_COPY_DETECT_MAX_SSA][NIR_MAX_VEC_COMPONENTS];
      bool valid[AURORA_COPY_DETECT_MAX_SSA];
      memset(valid, 0, sizeof(valid));
      uint32_t out_deref_idx = UINT32_MAX;
      uint32_t pos_deref_idx = UINT32_MAX;
      bool tex_seen = false;
      bool out_written = false;
      float out_rgba[4] = { 0 };

      nir_foreach_instr(instr, block) {
         switch (instr->type) {
         case nir_instr_type_load_const: {
            nir_load_const_instr *lc = nir_instr_as_load_const(instr);
            if (lc->def.index >= AURORA_COPY_DETECT_MAX_SSA ||
                lc->def.num_components > NIR_MAX_VEC_COMPONENTS)
               return false;
            memcpy(vals[lc->def.index], lc->value,
                   lc->def.num_components * sizeof(nir_const_value));
            valid[lc->def.index] = true;
            break;
         }
         case nir_instr_type_alu: {
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (!aurora_eval_nir_alu(alu, vals, valid,
                                     nir->info.float_controls_execution_mode))
               return false;
            valid[alu->def.index] = true;
            break;
         }
         case nir_instr_type_deref: {
            nir_deref_instr *d = nir_instr_as_deref(instr);
            if (d->deref_type != nir_deref_type_var || !d->var)
               return false;
            if (d->modes == nir_var_shader_out &&
                d->var->data.location == FRAG_RESULT_DATA0) {
               out_deref_idx = d->def.index;
            } else if (d->modes == nir_var_shader_in &&
                       d->var->data.location == VARYING_SLOT_POS) {
               pos_deref_idx = d->def.index;
            } else {
               return false;
            }
            break;
         }
         case nir_instr_type_intrinsic: {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_frag_coord ||
                (intr->intrinsic == nir_intrinsic_load_deref &&
                 intr->src[0].ssa->index == pos_deref_idx)) {
               if (intr->def.index >= AURORA_COPY_DETECT_MAX_SSA)
                  return false;
               vals[intr->def.index][0].f32 = (float)tests[ti].x;
               vals[intr->def.index][1].f32 = (float)tests[ti].y;
               vals[intr->def.index][2].f32 = 0.0f;
               vals[intr->def.index][3].f32 = 1.0f;
               valid[intr->def.index] = true;
            } else if (intr->intrinsic == nir_intrinsic_store_deref) {
               if (intr->src[0].ssa->index != out_deref_idx ||
                   nir_intrinsic_write_mask(intr) != 0xfu ||
                   intr->src[1].ssa->num_components != 4 ||
                   intr->src[1].ssa->bit_size != 32 ||
                   intr->src[1].ssa->index >= AURORA_COPY_DETECT_MAX_SSA ||
                   !valid[intr->src[1].ssa->index])
                  return false;
               for (unsigned c = 0; c < 4u; ++c)
                  out_rgba[c] = vals[intr->src[1].ssa->index][c].f32;
               out_written = true;
            } else {
               return false;
            }
            break;
         }
         case nir_instr_type_tex: {
            nir_tex_instr *tex = nir_instr_as_tex(instr);
            if (tex_seen || tex->op != nir_texop_txf ||
                tex->sampler_dim != GLSL_SAMPLER_DIM_2D ||
                tex->is_array || tex->is_shadow ||
                tex->texture_index != 0u ||
                tex->coord_components != 2u ||
                tex->dest_type != nir_type_float32 ||
                tex->def.num_components != 4u ||
                tex->def.bit_size != 32u ||
                tex->def.index >= AURORA_COPY_DETECT_MAX_SSA)
               return false;
            bool has_coord = false;
            for (unsigned si = 0; si < tex->num_srcs; ++si) {
               const nir_def *s = tex->src[si].src.ssa;
               if (!s || s->index >= AURORA_COPY_DETECT_MAX_SSA || !valid[s->index])
                  return false;
               if (tex->src[si].src_type == nir_tex_src_coord) {
                  if (s->num_components < 2u ||
                      vals[s->index][0].i32 != tests[ti].x ||
                      vals[s->index][1].i32 != tests[ti].y)
                     return false;
                  has_coord = true;
               } else if (tex->src[si].src_type == nir_tex_src_lod) {
                  if (vals[s->index][0].i32 != 0)
                     return false;
               } else {
                  return false;
               }
            }
            if (!has_coord)
               return false;
            for (unsigned c = 0; c < 4u; ++c)
               vals[tex->def.index][c].f32 = tests[ti].rgba[c];
            valid[tex->def.index] = true;
            tex_seen = true;
            break;
         }
         case nir_instr_type_undef:
            break;
         default:
            return false;
         }
      }
      if (!tex_seen || !out_written)
         return false;
      for (unsigned c = 0; c < 4u; ++c) {
         if (out_rgba[c] != tests[ti].rgba[c])
            return false;
      }
   }
   return true;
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
   if (stage == MESA_SHADER_VERTEX || stage == MESA_SHADER_TESS_EVAL) {
      /* A NULL-code GS-with-SO streams this stage's outputs directly and
       * needs their register -> system value layout at draw time. */
      sh->so_num_out_sig = MIN2(num_out, 32u);
      if (sh->so_num_out_sig > 0u)
         memcpy(sh->so_out_sig, out_sig,
                sh->so_num_out_sig * sizeof(sh->so_out_sig[0]));
   }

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

   /* Run pure CPU NIR inspection/cloning completely lock-free, then take only
    * dev->shader_lock (Level 2) around Gallium shader CSO creation so
    * free-threaded Create*Shader never contends with dev->lock (Level 1). */
   if (stage == MESA_SHADER_VERTEX) {
      sh->is_fullscreen_tri_copy = aurora_vs_is_fullscreen_tri_copy(nir);
      /* Default precompile hint to HW VS -> FS (skips unused compute-VS
       * precompile variant; GS/TES/SO still compiles on demand if bound). */
      if (nir->info.next_stage == MESA_SHADER_NONE)
         nir->info.next_stage = MESA_SHADER_FRAGMENT;
   } else if (stage == MESA_SHADER_FRAGMENT) {
      sh->is_point_copy_t0 = aurora_ps_is_point_copy_t0(nir);
      sh->ps_nir = nir_shader_clone(NULL, nir);
   }

   aurora_shader_lock(dev);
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
      else if (stage == MESA_SHADER_FRAGMENT)
         sh->cso = dev->pctx->create_fs_state(dev->pctx, &cso);
      else if (stage == MESA_SHADER_GEOMETRY && dev->pctx->create_gs_state)
         sh->cso = dev->pctx->create_gs_state(dev->pctx, &cso);
      else if (stage == MESA_SHADER_TESS_CTRL && dev->pctx->create_tcs_state)
         sh->cso = dev->pctx->create_tcs_state(dev->pctx, &cso);
      else if (stage == MESA_SHADER_TESS_EVAL && dev->pctx->create_tes_state)
         sh->cso = dev->pctx->create_tes_state(dev->pctx, &cso);
      else
         ralloc_free(nir);
   }
   aurora_shader_unlock(dev);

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
   aurora_shader_lock(dev);
   sh->a8_cso = dev->pctx->create_fs_state(dev->pctx, &cso);
   aurora_shader_unlock(dev);
   if (!sh->a8_cso)
      return sh->cso;
   sh->a8_mask = a8_mask;
   return sh->a8_cso;
}

void *
aurora_get_ps_dual_src_cso_locked(struct aurora_device *dev,
                                  struct aurora_shader *sh)
{
   if (!dev || !dev->pctx || !sh)
      return NULL;
   if (sh->stage != MESA_SHADER_FRAGMENT || !sh->ps_nir)
      return sh->cso;
   if (sh->dual_src_cso)
      return sh->dual_src_cso;

   nir_shader *nir = nir_shader_clone(NULL, sh->ps_nir);
   if (!nir)
      return sh->cso;

   bool found_o1 = false;
   nir_foreach_shader_out_variable(var, nir) {
      if (var->data.location == FRAG_RESULT_DATA1 && var->data.index == 0) {
         var->data.location = FRAG_RESULT_DATA0;
         var->data.index = 1;
         found_o1 = true;
      }
   }
   if (!found_o1) {
      ralloc_free(nir);
      return sh->cso;
   }
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));

   struct pipe_shader_state cso;
   memset(&cso, 0, sizeof(cso));
   cso.type = PIPE_SHADER_IR_NIR;
   cso.ir.nir = nir;
   aurora_shader_lock(dev);
   sh->dual_src_cso = dev->pctx->create_fs_state(dev->pctx, &cso);
   aurora_shader_unlock(dev);
   return sh->dual_src_cso ? sh->dual_src_cso : sh->cso;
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

static void
aurora_attach_so_info(nir_shader *nir,
                      struct pipe_stream_output_info *so_out,
                      const D3D11DDIARG_STREAM_OUTPUT_DECLARATION_ENTRY *decls,
                      UINT num_decls, const UINT *strides, UINT num_strides)
{
   memset(so_out, 0, sizeof(*so_out));
   if (!nir || !decls || num_decls == 0u)
      return;

   /* Capture D3D11 register -> NIR output variable mapping BEFORE compacting
    * driver locations with nir_assign_io_var_locations(). */
   nir_variable *reg_vars[4][32];
   memset(reg_vars, 0, sizeof(reg_vars));
   nir_foreach_shader_out_variable(var, nir) {
      unsigned reg = var->data.driver_location;
      unsigned stream = var->data.stream & 3u;
      if (reg < 32u && !reg_vars[stream][reg])
         reg_vars[stream][reg] = var;
   }

   nir_assign_io_var_locations(nir, nir_var_shader_in);
   nir_assign_io_var_locations(nir, nir_var_shader_out);

   uint32_t cur_off[PIPE_MAX_SO_BUFFERS] = {0};
   unsigned valid_outputs = 0u;
   for (UINT i = 0; i < num_decls; ++i) {
      const D3D11DDIARG_STREAM_OUTPUT_DECLARATION_ENTRY *e = &decls[i];
      if (e->OutputSlot >= PIPE_MAX_SO_BUFFERS)
         continue;
      uint8_t mask = e->RegisterMask & 0xfu;
      if (!mask || e->RegisterIndex == 0xffffffffu)
         continue;
      valid_outputs++;
   }

   nir_xfb_info *xfb =
      rzalloc_size(nir, nir_xfb_info_size(MAX2(valid_outputs, 1u)));
   unsigned out_idx = 0u;
   for (UINT i = 0; i < num_decls; ++i) {
      const D3D11DDIARG_STREAM_OUTPUT_DECLARATION_ENTRY *e = &decls[i];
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
      unsigned stream = MIN2(e->Stream, 3u);
      nir_variable *var =
         (e->RegisterIndex < 32u)
            ? (reg_vars[stream][e->RegisterIndex]
                  ? reg_vars[stream][e->RegisterIndex]
                  : reg_vars[0][e->RegisterIndex])
            : NULL;
      int loc = var ? var->data.location : (VARYING_SLOT_VAR0 + (int)e->RegisterIndex);
      unsigned drv_loc = var
         ? var->data.driver_location
         : util_bitcount64(nir->info.outputs_written & BITFIELD64_MASK(loc));

      unsigned b = e->OutputSlot;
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
         struct pipe_stream_output *po = &so_out->output[out_idx];
         po->register_index = drv_loc;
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
   so_out->num_outputs = MIN2(out_idx, (unsigned)PIPE_MAX_SO_OUTPUTS);

   for (unsigned b = 0; b < PIPE_MAX_SO_BUFFERS; ++b) {
      uint32_t stride_b =
         (strides && b < num_strides && strides[b] > 0u)
            ? strides[b] : cur_off[b];
      xfb->buffers[b].stride = (uint16_t)stride_b;
      nir->info.xfb_stride[b] = (uint16_t)(stride_b / 4u);
      so_out->stride[b] = (uint16_t)(stride_b / 4u);
   }
   nir->xfb_info = xfb;
}

static int
aurora_so_sysval_to_varying(uint32_t sysval, unsigned reg, bool *is_int_out)
{
   *is_int_out = false;
   switch (sysval) {
   case SM5_NAME_POSITION:
      return VARYING_SLOT_POS;
   case SM5_NAME_CLIP_DISTANCE:
      return VARYING_SLOT_CLIP_DIST0;
   case SM5_NAME_RENDER_TARGET_ARRAY_INDEX:
      *is_int_out = true;
      return VARYING_SLOT_LAYER;
   case SM5_NAME_VIEWPORT_ARRAY_INDEX:
      *is_int_out = true;
      return VARYING_SLOT_VIEWPORT;
   default:
      return VARYING_SLOT_VAR0 + (int)reg;
   }
}

/* The components of an output register that its signature names */
static uint32_t
aurora_so_register_mask(const struct aurora_shader *sh, unsigned reg)
{
   uint32_t mask = 0;
   for (unsigned i = 0; i < sh->so_num_out_sig; ++i) {
      if (sh->so_out_sig[i].reg == reg)
         mask |= sh->so_out_sig[i].mask;
   }
   return mask & 0xfu;
}

void *
aurora_get_so_passthrough_gs_cso_locked(struct aurora_device *dev,
                                        struct aurora_shader *sh,
                                        enum mesa_prim prim)
{
   if (!dev || !dev->screen || !dev->pctx || !dev->pctx->create_gs_state ||
       !sh || !sh->is_so_passthrough)
      return NULL;

   if (prim == MESA_PRIM_PATCHES) {
      uint8_t tp = 0;
      if (dev->hs && dev->hs->info.tess_out_prim)
         tp = dev->hs->info.tess_out_prim;
      else if (dev->ds && dev->ds->info.tess_out_prim)
         tp = dev->ds->info.tess_out_prim;
      prim = (tp == 1) ? MESA_PRIM_POINTS
             : (tp == 2) ? MESA_PRIM_LINES
                         : MESA_PRIM_TRIANGLES;
   }

   unsigned cls = 2u;
   enum mesa_prim in_prim = MESA_PRIM_TRIANGLES;
   enum mesa_prim out_prim = MESA_PRIM_TRIANGLE_STRIP;
   unsigned nverts = 3u;
   switch (prim) {
   case MESA_PRIM_POINTS:
      cls = 0u;
      in_prim = MESA_PRIM_POINTS;
      out_prim = MESA_PRIM_POINTS;
      nverts = 1u;
      break;
   case MESA_PRIM_LINES:
   case MESA_PRIM_LINE_STRIP:
   case MESA_PRIM_LINES_ADJACENCY:
   case MESA_PRIM_LINE_STRIP_ADJACENCY:
      cls = 1u;
      in_prim = MESA_PRIM_LINES;
      out_prim = MESA_PRIM_LINE_STRIP;
      nverts = 2u;
      break;
   default:
      cls = 2u;
      in_prim = MESA_PRIM_TRIANGLES;
      out_prim = MESA_PRIM_TRIANGLE_STRIP;
      nverts = 3u;
      break;
   }

   /* Register layout to pass through: the signature of the VS/DS bytecode
    * this GS was created from, or for NULL-code SO the bound VS/DS. */
   const struct aurora_shader *sig_src = sh;
   if (sh->so_num_out_sig == 0u) {
      if (dev->ds)
         sig_src = dev->ds;
      else if (dev->vs)
         sig_src = dev->vs;
   }
   bool reg_present[AURORA_SO_PT_SLOTS] = {false};
   uint32_t reg_sysval[AURORA_SO_PT_SLOTS] = {0};
   for (unsigned i = 0; i < sig_src->so_num_out_sig; ++i) {
      uint32_t r = sig_src->so_out_sig[i].reg;
      if (r < 32u) {
         const uint32_t sv = sig_src->so_out_sig[i].sysval;
         reg_present[r] = true;
         unsigned slot = r;
         if (aurora_so_register_mask(sig_src, r) != 0x1) {
            if (sv == SM5_NAME_RENDER_TARGET_ARRAY_INDEX)
               slot = AURORA_SO_PT_LAYER;
            else if (sv == SM5_NAME_VIEWPORT_ARRAY_INDEX)
               slot = AURORA_SO_PT_VIEWPORT;
         }
         reg_present[slot] = true;
         if (sv)
            reg_sysval[slot] = sv;
      }
   }
   for (UINT i = 0; i < sh->so_num_decls; ++i) {
      uint32_t r = sh->so_decls[i].RegisterIndex;
      if (r < 32u)
         reg_present[r] = true;
   }
   uint32_t present_mask = 0u; /* of the registers; the rest has a sysval */
   for (unsigned r = 0; r < 32u; ++r) {
      if (reg_present[r])
         present_mask |= 1u << r;
   }

   if (sh->so_pt_cso[cls]) {
      if (sh->so_pt_present[cls] == present_mask &&
          memcmp(sh->so_pt_sysval[cls], reg_sysval, sizeof(reg_sysval)) == 0)
         return sh->so_pt_cso[cls];
      /* Source layout changed (NULL-code SO with a different VS/DS). */
      if (dev->bound_gs_cso == sh->so_pt_cso[cls])
         aurora_bind_gs_locked(dev, NULL);
      if (dev->pctx->delete_gs_state)
         dev->pctx->delete_gs_state(dev->pctx, sh->so_pt_cso[cls]);
      sh->so_pt_cso[cls] = NULL;
   }

   const nir_shader_compiler_options *opts =
      dev->screen->nir_options[MESA_SHADER_GEOMETRY];
   if (!opts)
      return NULL;

   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_GEOMETRY, opts,
                                                  "aurora_so_pt_gs_%u", cls);
   nir_shader *nir = b.shader;
   nir->info.internal = false;
   nir->info.gs.input_primitive = in_prim;
   nir->info.gs.output_primitive = out_prim;
   nir->info.gs.vertices_in = (uint8_t)nverts;
   nir->info.gs.vertices_out = (uint16_t)nverts;
   nir->info.gs.invocations = 1;
   nir->info.gs.active_stream_mask = 1;

   nir_variable *in_vars[AURORA_SO_PT_SLOTS] = {NULL};
   nir_variable *out_vars[AURORA_SO_PT_SLOTS] = {NULL};
   unsigned reg_comps[AURORA_SO_PT_SLOTS] = {0};
   for (unsigned r = 0; r < AURORA_SO_PT_SLOTS; ++r) {
      if (!reg_present[r])
         continue;
      bool is_int = false;
      int loc = aurora_so_sysval_to_varying(reg_sysval[r], r, &is_int);
      const struct glsl_type *elem_t = is_int ? glsl_int_type() : glsl_vec4_type();
      char in_name[24], out_name[24];
      snprintf(in_name, sizeof(in_name), "so_in_%u", r);
      snprintf(out_name, sizeof(out_name), "so_out_%u", r);

      nir_variable *iv = nir_variable_create(
         nir, nir_var_shader_in, glsl_array_type(elem_t, nverts, 0), in_name);
      iv->data.location = loc;
      iv->data.driver_location = r;

      nir_variable *ov = nir_variable_create(
         nir, nir_var_shader_out, elem_t, out_name);
      ov->data.location = loc;
      ov->data.driver_location = r;
      ov->data.stream = 0;

      in_vars[r] = iv;
      out_vars[r] = ov;
      reg_comps[r] = is_int ? 1u : 4u;
   }

   for (unsigned v = 0; v < nverts; ++v) {
      for (unsigned r = 0; r < AURORA_SO_PT_SLOTS; ++r) {
         if (!in_vars[r] || !out_vars[r])
            continue;
         nir_deref_instr *id = nir_build_deref_array_imm(
            &b, nir_build_deref_var(&b, in_vars[r]), v);
         nir_def *val = nir_load_deref(&b, id);
         nir_store_var(&b, out_vars[r], val, BITFIELD_MASK(reg_comps[r]));
      }
      nir_emit_vertex(&b, 0);
   }
   nir_end_primitive(&b, 0);
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));

   struct pipe_shader_state cso;
   memset(&cso, 0, sizeof(cso));
   cso.type = PIPE_SHADER_IR_NIR;
   cso.ir.nir = nir;
   aurora_attach_so_info(nir, &cso.stream_output,
                         sh->so_decls, sh->so_num_decls,
                         sh->so_strides, sh->so_num_strides);

   aurora_shader_lock(dev);
   sh->so_pt_cso[cls] = dev->pctx->create_gs_state(dev->pctx, &cso);
   aurora_shader_unlock(dev);
   sh->so_pt_present[cls] = present_mask;
   memcpy(sh->so_pt_sysval[cls], reg_sysval, sizeof(reg_sysval));
   return sh->so_pt_cso[cls];
}

static void
aurora_so_passthrough_copy_decls(struct aurora_shader *sh,
                                 const D3D11DDIARG_CREATEGEOMETRYSHADERWITHSTREAMOUTPUT *pArgs)
{
   if (pArgs->NumEntries > 0u && pArgs->pOutputStreamDecl) {
      sh->so_num_decls = MIN2(pArgs->NumEntries, AURORA_MAX_SO_DECLS);
      memcpy(sh->so_decls, pArgs->pOutputStreamDecl,
             sh->so_num_decls * sizeof(sh->so_decls[0]));
   }
   if (pArgs->NumStrides > 0u && pArgs->BufferStridesInBytes) {
      sh->so_num_strides = MIN2(pArgs->NumStrides, (UINT)PIPE_MAX_SO_BUFFERS);
      memcpy(sh->so_strides, pArgs->BufferStridesInBytes,
             sh->so_num_strides * sizeof(sh->so_strides[0]));
   }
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
   if (!dev || !dev->screen || !dev->pctx || !pArgs)
      return;

   sh->so_no_rasterized_stream = (pArgs->RasterizedStream == 0xffffffffu);
   sh->has_so_decls = pArgs->NumEntries > 0u && pArgs->pOutputStreamDecl;

   struct aurora_sm5_sig_elem in_sig[32], out_sig[32], patch_sig[32];
   unsigned num_in = 0, num_out = 0, num_patch = 0;
   extract_signatures(dev, MESA_SHADER_GEOMETRY, pSigs, in_sig, &num_in,
                      out_sig, &num_out, patch_sig, &num_patch);

   /* NULL shader code: stream output straight from the previous stage. The
    * runtime passes this when the app hands VS/DS bytecode to
    * CreateGeometryShaderWithStreamOutput. Register indices name that stage's
    * outputs; when the runtime gives no signature, the bound VS/DS supplies
    * it at draw. */
   if (!pArgs->pShaderCode) {
      sh->is_so_passthrough = true;
      sh->so_num_out_sig = MIN2(num_out, 32u);
      if (sh->so_num_out_sig > 0u)
         memcpy(sh->so_out_sig, out_sig,
                sh->so_num_out_sig * sizeof(sh->so_out_sig[0]));
      aurora_so_passthrough_copy_decls(sh, pArgs);
      return;
   }

   /* D3D11 allows creating a pass-through SO GS directly from VS or DS
    * bytecode (ID3D11Device::CreateGeometryShaderWithStreamOutput with VS/DS).
    * Synthesize cached topology-matched pass-through GS variants on demand! */
   enum sm5_program_type prog_type = sm5_decode_prog_type(pArgs->pShaderCode[0]);
   if (prog_type == SM5_PROG_VS || prog_type == SM5_PROG_DS) {
      sh->is_so_passthrough = true;
      sh->so_num_out_sig = MIN2(num_out, 32u);
      if (sh->so_num_out_sig > 0u)
         memcpy(sh->so_out_sig, out_sig,
                sh->so_num_out_sig * sizeof(sh->so_out_sig[0]));
      aurora_so_passthrough_copy_decls(sh, pArgs);
      return;
   }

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

   aurora_attach_so_info(nir, &cso.stream_output,
                         pArgs->pOutputStreamDecl, pArgs->NumEntries,
                         pArgs->BufferStridesInBytes, pArgs->NumStrides);

   aurora_shader_lock(dev);
   if (dev->pctx->create_gs_state)
      sh->cso = dev->pctx->create_gs_state(dev->pctx, &cso);
   else
      ralloc_free(nir);
   aurora_shader_unlock(dev);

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
          (sh->a8_cso && dev->bound_fs_cso == sh->a8_cso) ||
          (sh->dual_src_cso && dev->bound_fs_cso == sh->dual_src_cso)) {
         aurora_bind_fs_locked(dev, NULL);
         if (dev->ps == sh) {
            dev->ps = NULL;
            dev->ssbo_dirty[AURORA_STAGE_PS] = true;
         }
      }
      if (sh->dual_src_cso) {
         dev->pctx->delete_fs_state(dev->pctx, sh->dual_src_cso);
         sh->dual_src_cso = NULL;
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
   } else if (sh->stage == MESA_SHADER_GEOMETRY) {
      if (dev->gs == sh) {
         aurora_bind_gs_locked(dev, NULL);
         dev->gs = NULL;
         dev->ssbo_dirty[AURORA_STAGE_GS] = true;
      }
      for (unsigned i = 0; i < 3u; ++i) {
         if (sh->so_pt_cso[i]) {
            if (dev->bound_gs_cso == sh->so_pt_cso[i])
               aurora_bind_gs_locked(dev, NULL);
            if (dev->pctx->delete_gs_state)
               dev->pctx->delete_gs_state(dev->pctx, sh->so_pt_cso[i]);
            sh->so_pt_cso[i] = NULL;
         }
      }
      if (sh->cso) {
         if (dev->bound_gs_cso == sh->cso)
            aurora_bind_gs_locked(dev, NULL);
         if (dev->pctx->delete_gs_state)
            dev->pctx->delete_gs_state(dev->pctx, sh->cso);
         sh->cso = NULL;
      }
   } else if (sh->cso) {
      if (sh->stage == MESA_SHADER_VERTEX) {
         if (dev->vs == sh || (sh->cso && dev->bound_vs_cso == sh->cso)) {
            aurora_bind_vs_locked(dev, NULL);
            if (dev->vs == sh) {
               dev->vs = NULL;
               dev->ssbo_dirty[AURORA_STAGE_VS] = true;
            }
         }
         dev->pctx->delete_vs_state(dev->pctx, sh->cso);
      } else if (sh->stage == MESA_SHADER_TESS_CTRL) {
         if (dev->hs == sh) {
            if (dev->pctx->bind_tcs_state)
               dev->pctx->bind_tcs_state(dev->pctx, NULL);
            dev->hs = NULL;
            dev->ssbo_dirty[AURORA_STAGE_HS] = true;
         }
         if (dev->pctx->delete_tcs_state)
            dev->pctx->delete_tcs_state(dev->pctx, sh->cso);
      } else if (sh->stage == MESA_SHADER_TESS_EVAL) {
         if (dev->ds == sh) {
            if (dev->pctx->bind_tes_state)
               dev->pctx->bind_tes_state(dev->pctx, NULL);
            dev->ds = NULL;
            dev->ssbo_dirty[AURORA_STAGE_DS] = true;
         }
         if (dev->pctx->delete_tes_state)
            dev->pctx->delete_tes_state(dev->pctx, sh->cso);
      } else if (sh->stage == MESA_SHADER_COMPUTE) {
         if (dev->cs == sh || (sh->cso && dev->bound_cs_cso == sh->cso)) {
            aurora_bind_cs_locked(dev, NULL);
            if (dev->cs == sh) {
               dev->cs = NULL;
               dev->ssbo_dirty[AURORA_STAGE_CS] = true;
            }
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
      if (dev->vs != sh) {
         dev->vs = sh;
         dev->ssbo_dirty[AURORA_STAGE_VS] = true;
         aurora_mark_srv_dirty_on_shader_change_locked(dev, AURORA_STAGE_VS, sh);
         if (sh && sh->info.uses_interfaces)
            dev->iface_dirty[AURORA_STAGE_VS] = true;
      }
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
        (sh && sh->a8_cso && dev->bound_fs_cso == sh->a8_cso) ||
        (sh && sh->dual_src_cso && dev->bound_fs_cso == sh->dual_src_cso))) {
      aurora_unlock(dev);
      return;
   }
   if (dev->ps != sh) {
      dev->ps = sh;
      dev->ssbo_dirty[AURORA_STAGE_PS] = true;
      aurora_mark_srv_dirty_on_shader_change_locked(dev, AURORA_STAGE_PS, sh);
      if (sh && sh->info.uses_interfaces)
         dev->iface_dirty[AURORA_STAGE_PS] = true;
   }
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
      if (dev->cs != sh) {
         dev->cs = sh;
         dev->ssbo_dirty[AURORA_STAGE_CS] = true;
         aurora_mark_srv_dirty_on_shader_change_locked(dev, AURORA_STAGE_CS, sh);
         if (sh && sh->info.uses_interfaces)
            dev->iface_dirty[AURORA_STAGE_CS] = true;
      }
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
      dev->ssbo_dirty[AURORA_STAGE_GS] = true;
      aurora_mark_srv_dirty_on_shader_change_locked(dev, AURORA_STAGE_GS, sh);
      if (sh && sh->info.uses_interfaces)
         dev->iface_dirty[AURORA_STAGE_GS] = true;
      if (!sh)
         aurora_bind_gs_locked(dev, NULL);
      else if (!sh->is_so_passthrough)
         aurora_bind_gs_locked(dev, sh->cso);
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
      dev->ssbo_dirty[AURORA_STAGE_HS] = true;
      aurora_mark_srv_dirty_on_shader_change_locked(dev, AURORA_STAGE_HS, sh);
      if (sh && sh->info.uses_interfaces)
         dev->iface_dirty[AURORA_STAGE_HS] = true;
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
      dev->ssbo_dirty[AURORA_STAGE_DS] = true;
      aurora_mark_srv_dirty_on_shader_change_locked(dev, AURORA_STAGE_DS, sh);
      if (sh && sh->info.uses_interfaces)
         dev->iface_dirty[AURORA_STAGE_DS] = true;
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
      if (dev->screen && dev->screen->caps.query_timestamp)
         q->pq = dev->pctx->create_query(dev->pctx, PIPE_QUERY_TIMESTAMP_DISJOINT, 0);
      break;
   case D3D10DDI_QUERY_PIPELINESTATS:
   case D3D11DDI_QUERY_PIPELINESTATS:
      if (dev->screen && dev->screen->caps.query_pipeline_statistics_single) {
         q->is_pipelinestats = true;
         for (unsigned i = 0; i < AURORA_NUM_PIPELINESTATS; ++i) {
            q->pq_stats[i] = dev->pctx->create_query(
               dev->pctx, PIPE_QUERY_PIPELINE_STATISTICS_SINGLE, i);
         }
      } else {
         q->pq = dev->pctx->create_query(dev->pctx, PIPE_QUERY_PIPELINE_STATISTICS, 0);
      }
      break;
   case D3D10DDI_QUERY_STREAMOUTPUTSTATS:
   case D3D11DDI_QUERY_STREAMOUTPUTSTATS_STREAM0:
   case D3D11DDI_QUERY_STREAMOUTPUTSTATS_STREAM1:
   case D3D11DDI_QUERY_STREAMOUTPUTSTATS_STREAM2:
   case D3D11DDI_QUERY_STREAMOUTPUTSTATS_STREAM3: {
      unsigned stream =
         (ddi_type == D3D10DDI_QUERY_STREAMOUTPUTSTATS)
            ? 0u : (unsigned)(ddi_type - D3D11DDI_QUERY_STREAMOUTPUTSTATS_STREAM0);
      q->is_so_stats = true;
      q->pq = dev->pctx->create_query(dev->pctx, PIPE_QUERY_PRIMITIVES_EMITTED, stream);
      q->pq_aux = dev->pctx->create_query(dev->pctx, PIPE_QUERY_PRIMITIVES_GENERATED, stream);
      break;
   }
   case D3D10DDI_QUERY_STREAMOVERFLOWPREDICATE:
      q->pq = dev->pctx->create_query(dev->pctx, PIPE_QUERY_SO_OVERFLOW_ANY_PREDICATE, 0);
      break;
   case D3D11DDI_QUERY_STREAMOVERFLOWPREDICATE_STREAM0:
   case D3D11DDI_QUERY_STREAMOVERFLOWPREDICATE_STREAM1:
   case D3D11DDI_QUERY_STREAMOVERFLOWPREDICATE_STREAM2:
   case D3D11DDI_QUERY_STREAMOVERFLOWPREDICATE_STREAM3: {
      unsigned stream =
         (unsigned)(ddi_type - D3D11DDI_QUERY_STREAMOVERFLOWPREDICATE_STREAM0);
      q->pq = dev->pctx->create_query(dev->pctx, PIPE_QUERY_SO_OVERFLOW_PREDICATE, stream);
      break;
   }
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
aurora_poll_completed_submits_locked(struct aurora_device *dev)
{
   if (!dev || !dev->screen)
      return;
   for (UINT i = 0; i < AURORA_SUBMIT_FENCE_RING; ++i) {
      if (!dev->submit_fences[i].fence)
         continue;
      if (dev->screen->fence_finish(dev->screen, dev->pctx,
                                    dev->submit_fences[i].fence, 0)) {
         if (dev->submit_fences[i].seq > dev->completed_submit_seq)
            dev->completed_submit_seq = dev->submit_fences[i].seq;
         dev->screen->fence_reference(dev->screen,
                                      &dev->submit_fences[i].fence, NULL);
         dev->submit_fences[i].seq = 0u;
      }
   }
}

void
aurora_release_submit_fences_locked(struct aurora_device *dev,
                                    bool mark_all_completed)
{
   if (!dev)
      return;
   for (UINT i = 0; i < AURORA_SUBMIT_FENCE_RING; ++i) {
      if (dev->submit_fences[i].fence && dev->screen) {
         dev->screen->fence_reference(dev->screen,
                                      &dev->submit_fences[i].fence, NULL);
      }
      dev->submit_fences[i].fence = NULL;
      dev->submit_fences[i].seq = 0u;
   }
   if (mark_all_completed && dev->submit_seq > dev->completed_submit_seq)
      dev->completed_submit_seq = dev->submit_seq;
}

void
aurora_flush_locked(struct aurora_device *dev,
                    struct pipe_fence_handle **out_fence)
{
   if (out_fence)
      *out_fence = NULL;
   if (!dev)
      return;
   aurora_perfstats_tick();
   aurora_flush_shared_pending_clears_locked(dev);
   if (!dev->pctx || !dev->screen) {
      aurora_seal_pending_event_queries_locked(dev, NULL);
      dev->has_unflushed_work = false;
      dev->yuv_has_unflushed_use = false;
      return;
   }
   struct pipe_fence_handle *fence = NULL;
   bool need_fence = (out_fence != NULL) ||
                     (dev->pending_event_head != NULL) ||
                     dev->has_unflushed_work ||
                     dev->yuv_has_unflushed_use;
   if (!need_fence) {
      agx_context_flush_deferred(dev->pctx);
      aurora_poll_completed_submits_locked(dev);
      return;
   }
   dev->pctx->flush(dev->pctx, &fence, 0);
   dev->has_unflushed_work = false;
   dev->yuv_has_unflushed_use = false;
   uint64_t seq = ++dev->submit_seq;
   aurora_poll_completed_submits_locked(dev);
   if (fence) {
      UINT slot = dev->submit_fence_head % AURORA_SUBMIT_FENCE_RING;
      for (UINT i = 0; i < AURORA_SUBMIT_FENCE_RING; ++i) {
         UINT cand = (dev->submit_fence_head + i) % AURORA_SUBMIT_FENCE_RING;
         if (!dev->submit_fences[cand].fence) {
            slot = cand;
            break;
         }
      }
      dev->screen->fence_reference(dev->screen, &dev->submit_fences[slot].fence,
                                   fence);
      dev->submit_fences[slot].seq = seq;
      dev->submit_fence_head = (slot + 1u) % AURORA_SUBMIT_FENCE_RING;
   }
   /* If flush returned fence == NULL, conservatively leave
    * completed_submit_seq unchanged so YUV slices stamped at seq stay treated
    * as potentially in-flight until a later valid fence completes. */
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

void
aurora_oq_on_draw_locked(struct aurora_device *dev)
{
   struct aurora_query *q = dev ? dev->active_oq : NULL;
   if (!q || !q->pq || q->ddi_type != D3D10DDI_QUERY_OCCLUSION || !dev->pctx)
      return;
   /* AGX hardware visibility counter is 32-bit per render pass. When an
    * occlusion counter query spans many huge full-RT draws (e.g. 100x 8192x8192
    * = 0x190000000 pixels), checkpoint and accumulate into 64-bit oq_accum
    * before the 32-bit counter can wrap. */
   uint64_t rt_pixels = (uint64_t)dev->fb_w * (uint64_t)dev->fb_h;
   if (rt_pixels < 16777216ULL)
      return;
   q->oq_draws++;
   if (q->oq_draws >= 32u) {
      union pipe_query_result r;
      memset(&r, 0, sizeof(r));
      dev->pctx->end_query(dev->pctx, q->pq);
      if (dev->pctx->get_query_result(dev->pctx, q->pq, true, &r))
         q->oq_accum += r.u64;
      dev->pctx->begin_query(dev->pctx, q->pq);
      q->oq_draws = 0u;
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
   if (dev->active_oq == q)
      dev->active_oq = NULL;
   if (dev->predication_query == q) {
      if (dev->pctx && dev->pctx->render_condition) {
         dev->pctx->render_condition(dev->pctx, NULL, false,
                                     PIPE_RENDER_COND_NO_WAIT);
      }
      dev->predication_query = NULL;
      dev->predication_active = false;
      dev->predication_value = false;
   }
   aurora_pending_event_unlink_locked(dev, q);
   if (q->pq && dev->pctx) {
      dev->pctx->destroy_query(dev->pctx, q->pq);
      q->pq = NULL;
   }
   if (q->pq_aux && dev->pctx) {
      dev->pctx->destroy_query(dev->pctx, q->pq_aux);
      q->pq_aux = NULL;
   }
   if (q->is_pipelinestats && dev->pctx) {
      for (unsigned i = 0; i < AURORA_NUM_PIPELINESTATS; ++i) {
         if (q->pq_stats[i]) {
            dev->pctx->destroy_query(dev->pctx, q->pq_stats[i]);
            q->pq_stats[i] = NULL;
         }
      }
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
   q->oq_accum = 0u;
   q->oq_draws = 0u;
   q->so_seq_begin = q->so_seq_end = dev->so_draw_seq;
   q->ps_seq_begin = q->ps_seq_end = dev->ps_draw_seq;
   if (q->ddi_type == D3D10DDI_QUERY_OCCLUSION && q->pq)
      dev->active_oq = q;
   if (q->is_pipelinestats) {
      for (unsigned i = 0; i < AURORA_NUM_PIPELINESTATS; ++i) {
         if (q->pq_stats[i])
            dev->pctx->begin_query(dev->pctx, q->pq_stats[i]);
      }
   } else {
      if (q->pq)
         dev->pctx->begin_query(dev->pctx, q->pq);
      if (q->pq_aux)
         dev->pctx->begin_query(dev->pctx, q->pq_aux);
   }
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
   q->so_seq_end = dev->so_draw_seq;
   q->ps_seq_end = dev->ps_draw_seq;
   if (dev->active_oq == q)
      dev->active_oq = NULL;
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
   } else if (q->is_pipelinestats) {
      for (unsigned i = 0; i < AURORA_NUM_PIPELINESTATS; ++i) {
         if (q->pq_stats[i])
            dev->pctx->end_query(dev->pctx, q->pq_stats[i]);
      }
   } else {
      if (q->pq)
         dev->pctx->end_query(dev->pctx, q->pq);
      if (q->pq_aux)
         dev->pctx->end_query(dev->pctx, q->pq_aux);
   }
   aurora_unlock(dev);
}

static bool
aurora_poll_pipe_query_locked(struct aurora_device *dev, struct pipe_query *pq,
                              bool dont_flush, union pipe_query_result *out)
{
   memset(out, 0, sizeof(*out));
   if (!pq)
      return true;
   return dont_flush
      ? agx_get_query_result_no_submit(dev->pctx, pq, out)
      : dev->pctx->get_query_result(dev->pctx, pq, false, out);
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
      bool gpu_ts = dev->screen->caps.query_timestamp != 0;
      aurora_unlock(dev);
      if (pData && DataSize >= sizeof(D3D10_DDI_QUERY_DATA_TIMESTAMP_DISJOINT)) {
         D3D10_DDI_QUERY_DATA_TIMESTAMP_DISJOINT *td =
            (D3D10_DDI_QUERY_DATA_TIMESTAMP_DISJOINT *)pData;
         if (gpu_ts) {
            /* Asahi PIPE_QUERY_TIMESTAMP returns nanoseconds (1 GHz). */
            td->Frequency = 1000000000ULL;
         } else {
            LARGE_INTEGER freq;
            QueryPerformanceFrequency(&freq);
            td->Frequency = freq.QuadPart > 0 ? (UINT64)freq.QuadPart : 24000000ULL;
         }
         td->Disjoint = FALSE;
      }
      return;
   }

   if (q->is_pipelinestats) {
      UINT64 vals[AURORA_NUM_PIPELINESTATS] = {0};
      for (unsigned i = 0; i < AURORA_NUM_PIPELINESTATS; ++i) {
         union pipe_query_result r;
         if (!aurora_poll_pipe_query_locked(dev, q->pq_stats[i], dont_flush, &r)) {
            aurora_unlock(dev);
            aurora_set_error(dev, DXGI_DDI_ERR_WASSTILLDRAWING);
            return;
         }
         vals[i] = r.u64;
      }
      if (q->ps_seq_end == q->ps_seq_begin)
         vals[PIPE_STAT_QUERY_PS_INVOCATIONS] = 0u;
      aurora_unlock(dev);
      if (!pData || DataSize == 0u)
         return;
      D3D11_DDI_QUERY_DATA_PIPELINE_STATISTICS ps;
      ps.IAVertices    = vals[PIPE_STAT_QUERY_IA_VERTICES];
      ps.IAPrimitives  = vals[PIPE_STAT_QUERY_IA_PRIMITIVES];
      ps.VSInvocations = vals[PIPE_STAT_QUERY_VS_INVOCATIONS];
      ps.GSInvocations = vals[PIPE_STAT_QUERY_GS_INVOCATIONS];
      ps.GSPrimitives  = vals[PIPE_STAT_QUERY_GS_PRIMITIVES];
      ps.CInvocations  = vals[PIPE_STAT_QUERY_C_INVOCATIONS];
      ps.CPrimitives   = vals[PIPE_STAT_QUERY_C_PRIMITIVES];
      ps.PSInvocations = vals[PIPE_STAT_QUERY_PS_INVOCATIONS];
      ps.HSInvocations = vals[PIPE_STAT_QUERY_HS_INVOCATIONS];
      ps.DSInvocations = vals[PIPE_STAT_QUERY_DS_INVOCATIONS];
      ps.CSInvocations = vals[PIPE_STAT_QUERY_CS_INVOCATIONS];
      if (q->ddi_type == D3D10DDI_QUERY_PIPELINESTATS) {
         if (DataSize >= sizeof(D3D10_DDI_QUERY_DATA_PIPELINE_STATISTICS))
            memcpy(pData, &ps, sizeof(D3D10_DDI_QUERY_DATA_PIPELINE_STATISTICS));
      } else {
         if (DataSize >= sizeof(D3D11_DDI_QUERY_DATA_PIPELINE_STATISTICS))
            memcpy(pData, &ps, sizeof(D3D11_DDI_QUERY_DATA_PIPELINE_STATISTICS));
      }
      return;
   }

   if (q->is_so_stats) {
      union pipe_query_result r_emit, r_gen;
      bool ok_emit = aurora_poll_pipe_query_locked(dev, q->pq, dont_flush, &r_emit);
      bool ok_gen = ok_emit &&
         aurora_poll_pipe_query_locked(dev, q->pq_aux, dont_flush, &r_gen);
      /* PRIMITIVES_GENERATED counts every primitive; D3D's
       * PrimitivesStorageNeeded only counts while a stream-output GS is
       * bound. No such draw inside Begin/End means nothing was needed. */
      bool so_active = q->so_seq_end != q->so_seq_begin;
      aurora_unlock(dev);
      if (!ok_emit || !ok_gen) {
         aurora_set_error(dev, DXGI_DDI_ERR_WASSTILLDRAWING);
         return;
      }
      if (pData && DataSize >= sizeof(D3D10_DDI_QUERY_DATA_SO_STATISTICS)) {
         D3D10_DDI_QUERY_DATA_SO_STATISTICS *so =
            (D3D10_DDI_QUERY_DATA_SO_STATISTICS *)pData;
         so->NumPrimitivesWritten = so_active ? r_emit.u64 : 0u;
         so->PrimitivesStorageNeeded = so_active ? r_gen.u64 : 0u;
      }
      return;
   }

   if (q->pq) {
      union pipe_query_result res;
      bool ready = aurora_poll_pipe_query_locked(dev, q->pq, dont_flush, &res);
      uint64_t oq_accum = q->oq_accum;
      aurora_unlock(dev);
      if (!ready) {
         aurora_set_error(dev, DXGI_DDI_ERR_WASSTILLDRAWING);
         return;
      }
      if (!pData || DataSize == 0u)
         return;
      switch (q->ddi_type) {
      case D3D10DDI_QUERY_OCCLUSION:
         if (DataSize >= sizeof(UINT64))
            *(UINT64 *)pData = oq_accum + res.u64;
         break;
      case D3D10DDI_QUERY_TIMESTAMP:
         if (DataSize >= sizeof(UINT64))
            *(UINT64 *)pData = res.u64;
         break;
      case D3D10DDI_QUERY_OCCLUSIONPREDICATE:
      case D3D10DDI_QUERY_STREAMOVERFLOWPREDICATE:
      case D3D11DDI_QUERY_STREAMOVERFLOWPREDICATE_STREAM0:
      case D3D11DDI_QUERY_STREAMOVERFLOWPREDICATE_STREAM1:
      case D3D11DDI_QUERY_STREAMOVERFLOWPREDICATE_STREAM2:
      case D3D11DDI_QUERY_STREAMOVERFLOWPREDICATE_STREAM3:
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
   dev->predication_query = dev->predication_active ? q : NULL;
   dev->predication_value = (PredicateValue != FALSE);
   dev->pctx->render_condition(dev->pctx, q ? q->pq : NULL,
                               PredicateValue != FALSE,
                               PIPE_RENDER_COND_NO_WAIT);
   aurora_unlock(dev);
}

void APIENTRY
aurora_Flush(D3D10DDI_HDEVICE hDevice)
{
   AGX_PERF_SITE_SCOPE(AGX_PERF_SITE_FLUSH);
   struct aurora_device *dev = (struct aurora_device *)hDevice.pDrvPrivate;
   if (!dev || !dev->pctx)
      return;
   aurora_lock(dev);
   aurora_flush_locked(dev, NULL);
   aurora_unlock(dev);
   aurora_perform_amortized_processing(dev);
}

BOOL APIENTRY
aurora_Flush11_1(D3D10DDI_HDEVICE hDevice, UINT FlushFlags)
{
   AGX_PERF_SITE_SCOPE(AGX_PERF_SITE_FLUSH);
   struct aurora_device *dev = (struct aurora_device *)hDevice.pDrvPrivate;
   if (!dev || !dev->pctx)
      return FALSE;
   aurora_lock(dev);
   /* D3D11_1DDI_FLUSH_UNLESS_NO_COMMANDS (0x1): skip Gallium flush when idle,
    * still draining any buffered Wave-C deferred D3DKMT commands. Return TRUE
    * to indicate success (PFND3D11_1DDI_FLUSH returns FALSE only on failure). */
   if ((FlushFlags & 0x1u) && !dev->has_unflushed_work &&
       !dev->yuv_has_unflushed_use &&
       !aurora_has_shared_pending_clears_locked(dev) &&
       dev->pending_event_head == NULL) {
      agx_context_flush_deferred(dev->pctx);
      aurora_poll_completed_submits_locked(dev);
      aurora_unlock(dev);
      aurora_perform_amortized_processing(dev);
      return TRUE;
   }
   aurora_flush_locked(dev, NULL);
   aurora_unlock(dev);
   aurora_perform_amortized_processing(dev);
   return TRUE;
}

BOOL APIENTRY
aurora_Flush_WDDM2_0(D3D10DDI_HDEVICE hDevice, UINT ContextType, UINT FlushFlags)
{
   AGX_PERF_SITE_SCOPE(AGX_PERF_SITE_FLUSH);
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
