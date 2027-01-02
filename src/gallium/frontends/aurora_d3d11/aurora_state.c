/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * Native D3D11 Pipeline State (Blend, Depth/Stencil, Rasterizer, Sampler,
 * InputLayout, Viewports, Scissors, Resource Bindings, Draw & Dispatch)
 * directly driving Gallium Asahi on Apple Silicon M5 (G17G).
 */
#include "aurora_d3d11.h"
#include "aurora_format.h"
#include "compiler/nir/nir_builder.h"
#include "util/u_inlines.h"
#include "util/u_upload_mgr.h"

#include <float.h>
#include <math.h>
#include <string.h>

/* =========================================================================
 * Enum Conversions (D3D11 DDI -> Gallium)
 * ========================================================================= */
static unsigned
d3d_blend_factor(D3D10_DDI_BLEND f)
{
   switch (f) {
   case D3D10_DDI_BLEND_ZERO:             return PIPE_BLENDFACTOR_ZERO;
   case D3D10_DDI_BLEND_ONE:              return PIPE_BLENDFACTOR_ONE;
   case D3D10_DDI_BLEND_SRC_COLOR:        return PIPE_BLENDFACTOR_SRC_COLOR;
   case D3D10_DDI_BLEND_INV_SRC_COLOR:    return PIPE_BLENDFACTOR_INV_SRC_COLOR;
   case D3D10_DDI_BLEND_SRC_ALPHA:        return PIPE_BLENDFACTOR_SRC_ALPHA;
   case D3D10_DDI_BLEND_INV_SRC_ALPHA:    return PIPE_BLENDFACTOR_INV_SRC_ALPHA;
   case D3D10_DDI_BLEND_DEST_ALPHA:       return PIPE_BLENDFACTOR_DST_ALPHA;
   case D3D10_DDI_BLEND_INV_DEST_ALPHA:   return PIPE_BLENDFACTOR_INV_DST_ALPHA;
   case D3D10_DDI_BLEND_DEST_COLOR:       return PIPE_BLENDFACTOR_DST_COLOR;
   case D3D10_DDI_BLEND_INV_DEST_COLOR:   return PIPE_BLENDFACTOR_INV_DST_COLOR;
   case D3D10_DDI_BLEND_SRC_ALPHASAT:     return PIPE_BLENDFACTOR_SRC_ALPHA_SATURATE;
   case D3D10_DDI_BLEND_BLEND_FACTOR:     return PIPE_BLENDFACTOR_CONST_COLOR;
   case D3D10_DDI_BLEND_INVBLEND_FACTOR:  return PIPE_BLENDFACTOR_INV_CONST_COLOR;
   case D3D10_DDI_BLEND_SRC1_COLOR:       return PIPE_BLENDFACTOR_SRC1_COLOR;
   case D3D10_DDI_BLEND_INV_SRC1_COLOR:   return PIPE_BLENDFACTOR_INV_SRC1_COLOR;
   case D3D10_DDI_BLEND_SRC1_ALPHA:       return PIPE_BLENDFACTOR_SRC1_ALPHA;
   case D3D10_DDI_BLEND_INV_SRC1_ALPHA:   return PIPE_BLENDFACTOR_INV_SRC1_ALPHA;
   default:                               return PIPE_BLENDFACTOR_ONE;
   }
}

static unsigned
d3d_blend_alpha_factor(D3D10_DDI_BLEND f)
{
   if (f == D3D10_DDI_BLEND_BLEND_FACTOR)
      return PIPE_BLENDFACTOR_CONST_ALPHA;
   if (f == D3D10_DDI_BLEND_INVBLEND_FACTOR)
      return PIPE_BLENDFACTOR_INV_CONST_ALPHA;
   return d3d_blend_factor(f);
}

static unsigned
d3d_blend_op(D3D10_DDI_BLEND_OP op)
{
   switch (op) {
   case D3D10_DDI_BLEND_OP_ADD:          return PIPE_BLEND_ADD;
   case D3D10_DDI_BLEND_OP_SUBTRACT:     return PIPE_BLEND_SUBTRACT;
   case D3D10_DDI_BLEND_OP_REV_SUBTRACT: return PIPE_BLEND_REVERSE_SUBTRACT;
   case D3D10_DDI_BLEND_OP_MIN:          return PIPE_BLEND_MIN;
   case D3D10_DDI_BLEND_OP_MAX:          return PIPE_BLEND_MAX;
   default:                              return PIPE_BLEND_ADD;
   }
}

static unsigned
d3d_logic_op(D3D11_1_DDI_LOGIC_OP op)
{
   switch (op) {
   case D3D11_1_DDI_LOGIC_OP_CLEAR:         return PIPE_LOGICOP_CLEAR;
   case D3D11_1_DDI_LOGIC_OP_SET:           return PIPE_LOGICOP_SET;
   case D3D11_1_DDI_LOGIC_OP_COPY:          return PIPE_LOGICOP_COPY;
   case D3D11_1_DDI_LOGIC_OP_COPY_INVERTED: return PIPE_LOGICOP_COPY_INVERTED;
   case D3D11_1_DDI_LOGIC_OP_NOOP:          return PIPE_LOGICOP_NOOP;
   case D3D11_1_DDI_LOGIC_OP_INVERT:        return PIPE_LOGICOP_INVERT;
   case D3D11_1_DDI_LOGIC_OP_AND:           return PIPE_LOGICOP_AND;
   case D3D11_1_DDI_LOGIC_OP_NAND:          return PIPE_LOGICOP_NAND;
   case D3D11_1_DDI_LOGIC_OP_OR:            return PIPE_LOGICOP_OR;
   case D3D11_1_DDI_LOGIC_OP_NOR:           return PIPE_LOGICOP_NOR;
   case D3D11_1_DDI_LOGIC_OP_XOR:           return PIPE_LOGICOP_XOR;
   case D3D11_1_DDI_LOGIC_OP_EQUIV:         return PIPE_LOGICOP_EQUIV;
   case D3D11_1_DDI_LOGIC_OP_AND_REVERSE:   return PIPE_LOGICOP_AND_REVERSE;
   case D3D11_1_DDI_LOGIC_OP_AND_INVERTED:  return PIPE_LOGICOP_AND_INVERTED;
   case D3D11_1_DDI_LOGIC_OP_OR_REVERSE:    return PIPE_LOGICOP_OR_REVERSE;
   case D3D11_1_DDI_LOGIC_OP_OR_INVERTED:   return PIPE_LOGICOP_OR_INVERTED;
   default:                                 return PIPE_LOGICOP_COPY;
   }
}

static unsigned
d3d_cmp_func(D3D10_DDI_COMPARISON_FUNC f)
{
   switch (f) {
   case D3D10_DDI_COMPARISON_NEVER:         return PIPE_FUNC_NEVER;
   case D3D10_DDI_COMPARISON_LESS:          return PIPE_FUNC_LESS;
   case D3D10_DDI_COMPARISON_EQUAL:         return PIPE_FUNC_EQUAL;
   case D3D10_DDI_COMPARISON_LESS_EQUAL:    return PIPE_FUNC_LEQUAL;
   case D3D10_DDI_COMPARISON_GREATER:       return PIPE_FUNC_GREATER;
   case D3D10_DDI_COMPARISON_NOT_EQUAL:     return PIPE_FUNC_NOTEQUAL;
   case D3D10_DDI_COMPARISON_GREATER_EQUAL: return PIPE_FUNC_GEQUAL;
   case D3D10_DDI_COMPARISON_ALWAYS:        return PIPE_FUNC_ALWAYS;
   default:                                 return PIPE_FUNC_ALWAYS;
   }
}

static unsigned
d3d_stencil_op(D3D10_DDI_STENCIL_OP op)
{
   switch (op) {
   case D3D10_DDI_STENCIL_OP_KEEP:     return PIPE_STENCIL_OP_KEEP;
   case D3D10_DDI_STENCIL_OP_ZERO:     return PIPE_STENCIL_OP_ZERO;
   case D3D10_DDI_STENCIL_OP_REPLACE:  return PIPE_STENCIL_OP_REPLACE;
   case D3D10_DDI_STENCIL_OP_INCR_SAT: return PIPE_STENCIL_OP_INCR;
   case D3D10_DDI_STENCIL_OP_DECR_SAT: return PIPE_STENCIL_OP_DECR;
   case D3D10_DDI_STENCIL_OP_INVERT:   return PIPE_STENCIL_OP_INVERT;
   case D3D10_DDI_STENCIL_OP_INCR:     return PIPE_STENCIL_OP_INCR_WRAP;
   case D3D10_DDI_STENCIL_OP_DECR:     return PIPE_STENCIL_OP_DECR_WRAP;
   default:                            return PIPE_STENCIL_OP_KEEP;
   }
}

static unsigned
d3d_tex_wrap(D3D10_DDI_TEXTURE_ADDRESS_MODE m)
{
   switch (m) {
   case D3D10_DDI_TEXTURE_ADDRESS_WRAP:       return PIPE_TEX_WRAP_REPEAT;
   case D3D10_DDI_TEXTURE_ADDRESS_MIRROR:     return PIPE_TEX_WRAP_MIRROR_REPEAT;
   case D3D10_DDI_TEXTURE_ADDRESS_CLAMP:      return PIPE_TEX_WRAP_CLAMP_TO_EDGE;
   case D3D10_DDI_TEXTURE_ADDRESS_BORDER:     return PIPE_TEX_WRAP_CLAMP_TO_BORDER;
   case D3D10_DDI_TEXTURE_ADDRESS_MIRRORONCE: return PIPE_TEX_WRAP_MIRROR_CLAMP_TO_EDGE;
   default:                                   return PIPE_TEX_WRAP_CLAMP_TO_EDGE;
   }
}

static enum mesa_prim
d3d_topology(D3D10_DDI_PRIMITIVE_TOPOLOGY t, uint8_t *patch_verts_out)
{
   *patch_verts_out = 0;
   if (t >= D3D11_DDI_PRIMITIVE_TOPOLOGY_1_CONTROL_POINT_PATCHLIST &&
       t <= D3D11_DDI_PRIMITIVE_TOPOLOGY_32_CONTROL_POINT_PATCHLIST) {
      *patch_verts_out =
         (uint8_t)(t - D3D11_DDI_PRIMITIVE_TOPOLOGY_1_CONTROL_POINT_PATCHLIST + 1);
      return MESA_PRIM_PATCHES;
   }
   switch (t) {
   case D3D10_DDI_PRIMITIVE_TOPOLOGY_POINTLIST:         return MESA_PRIM_POINTS;
   case D3D10_DDI_PRIMITIVE_TOPOLOGY_LINELIST:          return MESA_PRIM_LINES;
   case D3D10_DDI_PRIMITIVE_TOPOLOGY_LINESTRIP:         return MESA_PRIM_LINE_STRIP;
   case D3D10_DDI_PRIMITIVE_TOPOLOGY_TRIANGLELIST:      return MESA_PRIM_TRIANGLES;
   case D3D10_DDI_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP:     return MESA_PRIM_TRIANGLE_STRIP;
   case D3D10_DDI_PRIMITIVE_TOPOLOGY_LINELIST_ADJ:      return MESA_PRIM_LINES_ADJACENCY;
   case D3D10_DDI_PRIMITIVE_TOPOLOGY_LINESTRIP_ADJ:     return MESA_PRIM_LINE_STRIP_ADJACENCY;
   case D3D10_DDI_PRIMITIVE_TOPOLOGY_TRIANGLELIST_ADJ:  return MESA_PRIM_TRIANGLES_ADJACENCY;
   case D3D10_DDI_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP_ADJ: return MESA_PRIM_TRIANGLE_STRIP_ADJACENCY;
   default:                                             return MESA_PRIM_TRIANGLES;
   }
}

/* =========================================================================
 * Blend State (10.1 & 11.1, including Dual-Source ClearType & LogicOp)
 * ========================================================================= */
SIZE_T APIENTRY
aurora_CalcPrivateBlendStateSize_10(D3D10DDI_HDEVICE d, const D3D10_1_DDI_BLEND_DESC *desc)
{ (void)d; (void)desc; return sizeof(struct aurora_blend); }

SIZE_T APIENTRY
aurora_CalcPrivateBlendStateSize_11_1(D3D10DDI_HDEVICE d, const D3D11_1_DDI_BLEND_DESC *desc)
{ (void)d; (void)desc; return sizeof(struct aurora_blend); }

void APIENTRY
aurora_CreateBlendState_11_1(D3D10DDI_HDEVICE hDevice,
                             const D3D11_1_DDI_BLEND_DESC *pDesc,
                             D3D10DDI_HBLENDSTATE hState,
                             D3D10DDI_HRTBLENDSTATE hRTState)
{
   (void)hRTState;
   struct aurora_device *dev = (struct aurora_device *)hDevice.pDrvPrivate;
   struct aurora_blend *st = (struct aurora_blend *)hState.pDrvPrivate;
   if (!dev || !dev->pctx || !pDesc || !st)
      return;
   memset(st, 0, sizeof(*st));

   struct pipe_blend_state *b = &st->state;
   b->independent_blend_enable = pDesc->IndependentBlendEnable ? 1 : 0;
   b->alpha_to_coverage = pDesc->AlphaToCoverageEnable ? 1 : 0;
   b->max_rt = AURORA_MAX_RTVS - 1u;

   if (pDesc->RenderTarget[0].LogicOpEnable) {
      b->logicop_enable = 1;
      b->logicop_func = d3d_logic_op(pDesc->RenderTarget[0].LogicOp);
   }

   unsigned count = pDesc->IndependentBlendEnable ? AURORA_MAX_RTVS : 1u;
   for (unsigned i = 0; i < count; ++i) {
      const D3D11_1_DDI_RENDER_TARGET_BLEND_DESC *rt = &pDesc->RenderTarget[i];
      b->rt[i].blend_enable = rt->BlendEnable ? 1 : 0;
      b->rt[i].rgb_func = d3d_blend_op(rt->BlendOp);
      b->rt[i].rgb_src_factor = d3d_blend_factor(rt->SrcBlend);
      b->rt[i].rgb_dst_factor = d3d_blend_factor(rt->DestBlend);
      b->rt[i].alpha_func = d3d_blend_op(rt->BlendOpAlpha);
      b->rt[i].alpha_src_factor = d3d_blend_alpha_factor(rt->SrcBlendAlpha);
      b->rt[i].alpha_dst_factor = d3d_blend_alpha_factor(rt->DestBlendAlpha);
      b->rt[i].colormask = rt->RenderTargetWriteMask & 0xfu;
      if (rt->BlendEnable) {
         D3D10_DDI_BLEND fs[4] = { rt->SrcBlend, rt->DestBlend,
                                   rt->SrcBlendAlpha, rt->DestBlendAlpha };
         for (unsigned k = 0; k < 4u; ++k) {
            if (fs[k] == D3D10_DDI_BLEND_SRC1_COLOR ||
                fs[k] == D3D10_DDI_BLEND_INV_SRC1_COLOR ||
                fs[k] == D3D10_DDI_BLEND_SRC1_ALPHA ||
                fs[k] == D3D10_DDI_BLEND_INV_SRC1_ALPHA)
               st->uses_dual_src = true;
         }
      }
   }

   /* Pure CPU state packing; agx_create_blend_state never mutates pctx. */
   st->cso = dev->pctx->create_blend_state(dev->pctx, b);
}

void APIENTRY
aurora_CreateBlendState_10(D3D10DDI_HDEVICE hDevice,
                           const D3D10_1_DDI_BLEND_DESC *pDesc,
                           D3D10DDI_HBLENDSTATE hState,
                           D3D10DDI_HRTBLENDSTATE hRTState)
{
   if (!pDesc)
      return;
   D3D11_1_DDI_BLEND_DESC d11;
   memset(&d11, 0, sizeof(d11));
   d11.AlphaToCoverageEnable = pDesc->AlphaToCoverageEnable;
   d11.IndependentBlendEnable = pDesc->IndependentBlendEnable;
   for (unsigned i = 0; i < 8; ++i) {
      d11.RenderTarget[i].BlendEnable = pDesc->RenderTarget[i].BlendEnable;
      d11.RenderTarget[i].SrcBlend = pDesc->RenderTarget[i].SrcBlend;
      d11.RenderTarget[i].DestBlend = pDesc->RenderTarget[i].DestBlend;
      d11.RenderTarget[i].BlendOp = pDesc->RenderTarget[i].BlendOp;
      d11.RenderTarget[i].SrcBlendAlpha = pDesc->RenderTarget[i].SrcBlendAlpha;
      d11.RenderTarget[i].DestBlendAlpha = pDesc->RenderTarget[i].DestBlendAlpha;
      d11.RenderTarget[i].BlendOpAlpha = pDesc->RenderTarget[i].BlendOpAlpha;
      d11.RenderTarget[i].RenderTargetWriteMask =
         pDesc->RenderTarget[i].RenderTargetWriteMask;
   }
   aurora_CreateBlendState_11_1(hDevice, &d11, hState, hRTState);
}

static unsigned
a8_blend_factor_for_r(unsigned f)
{
   switch (f) {
   case PIPE_BLENDFACTOR_DST_ALPHA:          return PIPE_BLENDFACTOR_DST_COLOR;
   case PIPE_BLENDFACTOR_INV_DST_ALPHA:      return PIPE_BLENDFACTOR_INV_DST_COLOR;
   case PIPE_BLENDFACTOR_SRC_ALPHA_SATURATE: return PIPE_BLENDFACTOR_ONE;
   default:                                  return f;
   }
}

static void *
aurora_get_blend_a8_cso_locked(struct aurora_device *dev,
                               struct aurora_blend *st, uint8_t a8_mask)
{
   if (!dev || !dev->pctx || !st)
      return NULL;
   if (!a8_mask)
      return st->cso;
   if (st->a8_cso && st->a8_mask == a8_mask)
      return st->a8_cso;

   if (st->a8_cso) {
      if (dev->bound_blend_cso == st->a8_cso) {
         dev->bound_blend_cso = NULL;
         aurora_bind_blend_locked(dev, dev->default_blend_cso);
      }
      dev->pctx->delete_blend_state(dev->pctx, st->a8_cso);
      st->a8_cso = NULL;
      st->a8_mask = 0;
   }

   struct pipe_blend_state b = st->state;
   if (!b.independent_blend_enable) {
      b.independent_blend_enable = 1;
      for (unsigned i = 1; i < AURORA_MAX_RTVS; ++i)
         b.rt[i] = b.rt[0];
   }

   for (unsigned i = 0; i < AURORA_MAX_RTVS; ++i) {
      if (!(a8_mask & (1u << i)))
         continue;
      /* DXGI_FORMAT_A8_UNORM is backed by PIPE_FORMAT_R8_UNORM: D3D11 alpha
       * write mask & alpha blend equations map onto the R channel. */
      b.rt[i].colormask = (b.rt[i].colormask & PIPE_MASK_A) ? PIPE_MASK_R : 0u;
      if (b.rt[i].blend_enable) {
         b.rt[i].rgb_func = b.rt[i].alpha_func;
         b.rt[i].rgb_src_factor = a8_blend_factor_for_r(b.rt[i].alpha_src_factor);
         b.rt[i].rgb_dst_factor = a8_blend_factor_for_r(b.rt[i].alpha_dst_factor);
      }
   }

   st->a8_cso = dev->pctx->create_blend_state(dev->pctx, &b);
   if (!st->a8_cso)
      return st->cso;
   st->a8_mask = a8_mask;
   return st->a8_cso;
}

void APIENTRY
aurora_DestroyBlendState(D3D10DDI_HDEVICE hDevice, D3D10DDI_HBLENDSTATE hState)
{
   struct aurora_device *dev = (struct aurora_device *)hDevice.pDrvPrivate;
   struct aurora_blend *st = (struct aurora_blend *)hState.pDrvPrivate;
   if (!dev || !dev->pctx || !st)
      return;
   aurora_lock(dev);
   if (dev->blend == st) {
      dev->blend = NULL;
      aurora_bind_blend_locked(dev, dev->default_blend_cso);
   }
   if (st->a8_cso) {
      if (dev->bound_blend_cso == st->a8_cso) {
         dev->bound_blend_cso = NULL;
         aurora_bind_blend_locked(dev, dev->default_blend_cso);
      }
      dev->pctx->delete_blend_state(dev->pctx, st->a8_cso);
      st->a8_cso = NULL;
      st->a8_mask = 0;
   }
   if (st->cso) {
      if (dev->bound_blend_cso == st->cso) {
         dev->bound_blend_cso = NULL;
         aurora_bind_blend_locked(dev, dev->default_blend_cso);
      }
      dev->pctx->delete_blend_state(dev->pctx, st->cso);
      st->cso = NULL;
   }
   aurora_unlock(dev);
}

void APIENTRY
aurora_SetBlendState(D3D10DDI_HDEVICE hDevice, D3D10DDI_HBLENDSTATE hState,
                     const FLOAT BlendFactor[4], UINT SampleMask)
{
   struct aurora_device *dev = (struct aurora_device *)hDevice.pDrvPrivate;
   struct aurora_blend *st = (struct aurora_blend *)hState.pDrvPrivate;
   if (!dev || !dev->pctx)
      return;

   aurora_lock(dev);
   const FLOAT default_blend_factor[4] = { 1.0f, 1.0f, 1.0f, 1.0f };
   const FLOAT *bf = BlendFactor ? BlendFactor : default_blend_factor;
   if (!dev->blend_color_valid ||
       memcmp(dev->blend_color.color, bf, sizeof(float) * 4u) != 0) {
      memcpy(dev->blend_color.color, bf, sizeof(float) * 4u);
      dev->blend_color_valid = true;
      dev->pctx->set_blend_color(dev->pctx, &dev->blend_color);
   }
   if (dev->sample_mask != SampleMask) {
      dev->sample_mask = SampleMask;
      dev->pctx->set_sample_mask(dev->pctx, SampleMask);
   }

   if (dev->blend != st || !dev->bound_blend_cso) {
      dev->blend = st;
      if (st && st->cso) {
         aurora_bind_blend_locked(dev, st->cso);
      } else {
         if (!dev->default_blend_cso) {
            struct pipe_blend_state def;
            memset(&def, 0, sizeof(def));
            def.rt[0].colormask = PIPE_MASK_RGBA;
            dev->default_blend_cso = dev->pctx->create_blend_state(dev->pctx, &def);
         }
         aurora_bind_blend_locked(dev, dev->default_blend_cso);
      }
   }
   aurora_unlock(dev);
}

/* =========================================================================
 * Depth/Stencil State
 * ========================================================================= */
SIZE_T APIENTRY
aurora_CalcPrivateDepthStencilStateSize(D3D10DDI_HDEVICE d,
                                        const D3D10_DDI_DEPTH_STENCIL_DESC *desc)
{ (void)d; (void)desc; return sizeof(struct aurora_dsa); }

void APIENTRY
aurora_CreateDepthStencilState(D3D10DDI_HDEVICE hDevice,
                               const D3D10_DDI_DEPTH_STENCIL_DESC *pDesc,
                               D3D10DDI_HDEPTHSTENCILSTATE hState,
                               D3D10DDI_HRTDEPTHSTENCILSTATE hRTState)
{
   (void)hRTState;
   struct aurora_device *dev = (struct aurora_device *)hDevice.pDrvPrivate;
   struct aurora_dsa *st = (struct aurora_dsa *)hState.pDrvPrivate;
   if (!dev || !dev->pctx || !pDesc || !st)
      return;
   memset(st, 0, sizeof(*st));

   struct pipe_depth_stencil_alpha_state *d = &st->state;
   d->depth_enabled = pDesc->DepthEnable ? 1 : 0;
   d->depth_writemask =
      (pDesc->DepthEnable && pDesc->DepthWriteMask == D3D10_DDI_DEPTH_WRITE_MASK_ALL) ? 1 : 0;
   d->depth_func = d3d_cmp_func(pDesc->DepthFunc);

   if (pDesc->StencilEnable) {
      d->stencil[0].enabled = 1;
      d->stencil[0].func = d3d_cmp_func(pDesc->FrontFace.StencilFunc);
      d->stencil[0].fail_op = d3d_stencil_op(pDesc->FrontFace.StencilFailOp);
      d->stencil[0].zfail_op = d3d_stencil_op(pDesc->FrontFace.StencilDepthFailOp);
      d->stencil[0].zpass_op = d3d_stencil_op(pDesc->FrontFace.StencilPassOp);
      d->stencil[0].valuemask = pDesc->StencilReadMask;
      d->stencil[0].writemask = pDesc->StencilWriteMask;

      d->stencil[1].enabled = 1;
      d->stencil[1].func = d3d_cmp_func(pDesc->BackFace.StencilFunc);
      d->stencil[1].fail_op = d3d_stencil_op(pDesc->BackFace.StencilFailOp);
      d->stencil[1].zfail_op = d3d_stencil_op(pDesc->BackFace.StencilDepthFailOp);
      d->stencil[1].zpass_op = d3d_stencil_op(pDesc->BackFace.StencilPassOp);
      d->stencil[1].valuemask = pDesc->StencilReadMask;
      d->stencil[1].writemask = pDesc->StencilWriteMask;
   }

   /* Pure CPU state packing; agx_create_zsa_state never mutates pctx. */
   st->cso = dev->pctx->create_depth_stencil_alpha_state(dev->pctx, d);
}

static void *
aurora_get_dsa_ro_cso_locked(struct aurora_device *dev, struct aurora_dsa *st,
                             unsigned ro_bits)
{
   if (!dev || !dev->pctx)
      return NULL;
   ro_bits &= 0x3u;
   if (ro_bits == 0u)
      return (st && st->cso) ? st->cso : dev->default_dsa_cso;

   unsigned idx = ro_bits - 1u;
   void **slot = st ? &st->ro_cso[idx] : &dev->default_dsa_ro_cso[idx];
   if (*slot)
      return *slot;

   struct pipe_depth_stencil_alpha_state d;
   if (st) {
      d = st->state;
   } else {
      memset(&d, 0, sizeof(d));
      d.depth_enabled = 1;
      d.depth_writemask = 1;
      d.depth_func = PIPE_FUNC_LESS;
   }
   if (ro_bits & D3D11_DDI_CREATE_DSV_READ_ONLY_DEPTH)
      d.depth_writemask = 0;
   if (ro_bits & D3D11_DDI_CREATE_DSV_READ_ONLY_STENCIL) {
      d.stencil[0].writemask = 0;
      d.stencil[1].writemask = 0;
   }
   *slot = dev->pctx->create_depth_stencil_alpha_state(dev->pctx, &d);
   return *slot ? *slot : ((st && st->cso) ? st->cso : dev->default_dsa_cso);
}

void APIENTRY
aurora_DestroyDepthStencilState(D3D10DDI_HDEVICE hDevice,
                                D3D10DDI_HDEPTHSTENCILSTATE hState)
{
   struct aurora_device *dev = (struct aurora_device *)hDevice.pDrvPrivate;
   struct aurora_dsa *st = (struct aurora_dsa *)hState.pDrvPrivate;
   if (!dev || !dev->pctx || !st)
      return;
   aurora_lock(dev);
   if (dev->dsa == st) {
      dev->dsa = NULL;
      aurora_bind_dsa_locked(dev, dev->dsv ? dev->default_dsa_cso : dev->no_depth_dsa_cso);
   }
   for (unsigned i = 0; i < 3u; ++i) {
      if (st->ro_cso[i]) {
         if (dev->bound_dsa_cso == st->ro_cso[i]) {
            dev->bound_dsa_cso = NULL;
            aurora_bind_dsa_locked(dev, dev->dsv ? dev->default_dsa_cso : dev->no_depth_dsa_cso);
         }
         dev->pctx->delete_depth_stencil_alpha_state(dev->pctx, st->ro_cso[i]);
         st->ro_cso[i] = NULL;
      }
   }
   if (st->cso) {
      if (dev->bound_dsa_cso == st->cso) {
         dev->bound_dsa_cso = NULL;
         aurora_bind_dsa_locked(dev, dev->dsv ? dev->default_dsa_cso : dev->no_depth_dsa_cso);
      }
      dev->pctx->delete_depth_stencil_alpha_state(dev->pctx, st->cso);
      st->cso = NULL;
   }
   aurora_unlock(dev);
}

void APIENTRY
aurora_SetDepthStencilState(D3D10DDI_HDEVICE hDevice,
                            D3D10DDI_HDEPTHSTENCILSTATE hState, UINT StencilRef)
{
   struct aurora_device *dev = (struct aurora_device *)hDevice.pDrvPrivate;
   struct aurora_dsa *st = (struct aurora_dsa *)hState.pDrvPrivate;
   if (!dev || !dev->pctx)
      return;

   aurora_lock(dev);
   if (dev->stencil_ref != StencilRef) {
      dev->stencil_ref = StencilRef;
      struct pipe_stencil_ref sr = { .ref_value = { (uint8_t)StencilRef, (uint8_t)StencilRef } };
      dev->pctx->set_stencil_ref(dev->pctx, sr);
   }

   if (dev->dsa != st || !dev->bound_dsa_cso) {
      dev->dsa = st;
      if (!dev->dsv && dev->no_depth_dsa_cso) {
         aurora_bind_dsa_locked(dev, dev->no_depth_dsa_cso);
      } else if (st && st->cso) {
         aurora_bind_dsa_locked(dev, st->cso);
      } else {
         if (!dev->default_dsa_cso) {
            struct pipe_depth_stencil_alpha_state def;
            memset(&def, 0, sizeof(def));
            def.depth_enabled = 1;
            def.depth_writemask = 1;
            def.depth_func = PIPE_FUNC_LESS;
            dev->default_dsa_cso =
               dev->pctx->create_depth_stencil_alpha_state(dev->pctx, &def);
         }
         aurora_bind_dsa_locked(dev, dev->default_dsa_cso);
      }
   }
   aurora_unlock(dev);
}

/* =========================================================================
 * Rasterizer State (10 / 11.1 / WDDM 2.0) — D3D11 DepthClipEnable / clamp
 * ========================================================================= */
SIZE_T APIENTRY
aurora_CalcPrivateRasterizerStateSize_10(D3D10DDI_HDEVICE d, const D3D10_DDI_RASTERIZER_DESC *p)
{ (void)d; (void)p; return sizeof(struct aurora_rast); }
SIZE_T APIENTRY
aurora_CalcPrivateRasterizerStateSize_11_1(D3D10DDI_HDEVICE d, const D3D11_1_DDI_RASTERIZER_DESC *p)
{ (void)d; (void)p; return sizeof(struct aurora_rast); }
SIZE_T APIENTRY
aurora_CalcPrivateRasterizerStateSize_WDDM2_0(D3D10DDI_HDEVICE d, const D3DWDDM2_0DDI_RASTERIZER_DESC *p)
{ (void)d; (void)p; return sizeof(struct aurora_rast); }

static void
create_rast_common(struct aurora_device *dev, struct aurora_rast *st,
                   D3D10_DDI_FILL_MODE fill, D3D10_DDI_CULL_MODE cull,
                   BOOL front_ccw, INT depth_bias, FLOAT depth_bias_clamp,
                   FLOAT slope_scaled_bias, BOOL depth_clip_enable,
                   BOOL scissor_enable, BOOL multisample_enable,
                   BOOL antialiased_line)
{
   memset(st, 0, sizeof(*st));
   struct pipe_rasterizer_state *r = &st->state;

   r->flatshade_first = 1;
   r->front_ccw = front_ccw ? 1 : 0;
   r->clip_halfz = 1;
   r->half_pixel_center = 1;
   r->bottom_edge_rule = 0;

   /* In D3D11, DepthClipEnable = FALSE disables Z clipping and clamps depth
    * to the viewport [MinDepth, MaxDepth] range. */
   r->depth_clamp = depth_clip_enable ? 0 : 1;
   r->depth_clip_near = depth_clip_enable ? 1 : 0;
   r->depth_clip_far = depth_clip_enable ? 1 : 0;

   unsigned poly = (fill == D3D10_DDI_FILL_WIREFRAME) ? PIPE_POLYGON_MODE_LINE
                                                      : PIPE_POLYGON_MODE_FILL;
   r->fill_front = poly;
   r->fill_back = poly;

   switch (cull) {
   case D3D10_DDI_CULL_FRONT: r->cull_face = PIPE_FACE_FRONT; break;
   case D3D10_DDI_CULL_BACK:  r->cull_face = PIPE_FACE_BACK; break;
   default:                   r->cull_face = PIPE_FACE_NONE; break;
   }

   r->scissor = scissor_enable ? 1 : 0;
   st->scissor_enable = scissor_enable != FALSE;
   /* In D3D11 triangles always multisample and honor SampleMask when the
    * bound RTV has SampleCount > 1; MultisampleEnable only affects lines. */
   (void)multisample_enable;
   r->multisample = 1;
   r->line_smooth = antialiased_line ? 1 : 0;
   r->line_width = 1.0f;
   r->point_size = 1.0f;

   st->depth_bias = depth_bias;
   if (depth_bias != 0 || slope_scaled_bias != 0.0f) {
      r->offset_tri = 1;
      r->offset_line = 1;
      r->offset_point = 1;
      /* Asahi packs cfg.depth_bias = offset_units * 2.0f; multiply by 0.5f so
       * D32_FLOAT & D24_UNORM_S8_UINT receive exact 1x ULP bias per D3D11.
       * D16_UNORM uses a lazy variant (st->d16_cso) scaled by 1/65535 and
       * D24_UNORM_S8_UINT an absolute one (st->d24_cso). */
      r->offset_units = (float)depth_bias * 0.5f;
      r->offset_scale = slope_scaled_bias;
      r->offset_clamp = depth_bias_clamp;
      r->offset_units_unscaled = 0;
   }

   /* Pure CPU state packing; agx_create_rs_state never mutates pctx. */
   st->cso = dev->pctx->create_rasterizer_state(dev->pctx, r);
}

static void *
aurora_get_rast_cso_locked(struct aurora_device *dev, struct aurora_rast *st)
{
   if (!dev || !dev->pctx || !st)
      return NULL;
   if (st->depth_bias != 0 && dev->dsv &&
       dev->dsv->dxgi_format == DXGI_FORMAT_D16_UNORM) {
      if (!st->d16_cso) {
         struct pipe_rasterizer_state r = st->state;
         r.offset_units = (float)st->depth_bias / (2.0f * 65535.0f);
         st->d16_cso = dev->pctx->create_rasterizer_state(dev->pctx, &r);
      }
      if (st->d16_cso)
         return st->d16_cso;
   }
   /* D24 is Z32F in storage, where the ISP scales a constant bias by the
    * exponent of the primitive's depth (2^(e-23)); D3D wants DepthBias times
    * the D24 resolution 1/(2^24-1) at every depth. Hand asahi the bias as an
    * absolute depth offset, which its native draw state applies exactly. */
   if (st->depth_bias != 0 && dev->dsv &&
       dev->dsv->dxgi_format == DXGI_FORMAT_D24_UNORM_S8_UINT) {
      if (!st->d24_cso) {
         struct pipe_rasterizer_state r = st->state;
         r.offset_units = (float)((double)st->depth_bias / 16777215.0);
         r.offset_units_unscaled = 1;
         st->d24_cso = dev->pctx->create_rasterizer_state(dev->pctx, &r);
      }
      if (st->d24_cso)
         return st->d24_cso;
   }
   return st->cso;
}

void APIENTRY
aurora_CreateRasterizerState_10(D3D10DDI_HDEVICE hDevice,
                                const D3D10_DDI_RASTERIZER_DESC *pDesc,
                                D3D10DDI_HRASTERIZERSTATE hState,
                                D3D10DDI_HRTRASTERIZERSTATE hRTState)
{
   (void)hRTState;
   struct aurora_device *dev = (struct aurora_device *)hDevice.pDrvPrivate;
   struct aurora_rast *st = (struct aurora_rast *)hState.pDrvPrivate;
   if (!dev || !dev->pctx || !pDesc || !st)
      return;
   create_rast_common(dev, st, pDesc->FillMode, pDesc->CullMode,
                      pDesc->FrontCounterClockwise, pDesc->DepthBias,
                      pDesc->DepthBiasClamp, pDesc->SlopeScaledDepthBias,
                      pDesc->DepthClipEnable, pDesc->ScissorEnable,
                      pDesc->MultisampleEnable, pDesc->AntialiasedLineEnable);
}

void APIENTRY
aurora_CreateRasterizerState_11_1(D3D10DDI_HDEVICE hDevice,
                                  const D3D11_1_DDI_RASTERIZER_DESC *pDesc,
                                  D3D10DDI_HRASTERIZERSTATE hState,
                                  D3D10DDI_HRTRASTERIZERSTATE hRTState)
{
   (void)hRTState;
   struct aurora_device *dev = (struct aurora_device *)hDevice.pDrvPrivate;
   struct aurora_rast *st = (struct aurora_rast *)hState.pDrvPrivate;
   if (!dev || !dev->pctx || !pDesc || !st)
      return;
   create_rast_common(dev, st, pDesc->FillMode, pDesc->CullMode,
                      pDesc->FrontCounterClockwise, pDesc->DepthBias,
                      pDesc->DepthBiasClamp, pDesc->SlopeScaledDepthBias,
                      pDesc->DepthClipEnable, pDesc->ScissorEnable,
                      pDesc->MultisampleEnable, pDesc->AntialiasedLineEnable);
}

void APIENTRY
aurora_CreateRasterizerState_WDDM2_0(D3D10DDI_HDEVICE hDevice,
                                     const D3DWDDM2_0DDI_RASTERIZER_DESC *pDesc,
                                     D3D10DDI_HRASTERIZERSTATE hState,
                                     D3D10DDI_HRTRASTERIZERSTATE hRTState)
{
   (void)hRTState;
   struct aurora_device *dev = (struct aurora_device *)hDevice.pDrvPrivate;
   struct aurora_rast *st = (struct aurora_rast *)hState.pDrvPrivate;
   if (!dev || !dev->pctx || !pDesc || !st)
      return;
   create_rast_common(dev, st, pDesc->FillMode, pDesc->CullMode,
                      pDesc->FrontCounterClockwise, pDesc->DepthBias,
                      pDesc->DepthBiasClamp, pDesc->SlopeScaledDepthBias,
                      pDesc->DepthClipEnable, pDesc->ScissorEnable,
                      pDesc->MultisampleEnable, pDesc->AntialiasedLineEnable);
}

void APIENTRY
aurora_DestroyRasterizerState(D3D10DDI_HDEVICE hDevice,
                              D3D10DDI_HRASTERIZERSTATE hState)
{
   struct aurora_device *dev = (struct aurora_device *)hDevice.pDrvPrivate;
   struct aurora_rast *st = (struct aurora_rast *)hState.pDrvPrivate;
   if (!dev || !dev->pctx || !st)
      return;
   aurora_lock(dev);
   if (dev->rast == st) {
      dev->rast = NULL;
      aurora_bind_rast_locked(dev, dev->default_rast_cso);
   }
   if (st->d16_cso) {
      if (dev->bound_rast_cso == st->d16_cso) {
         dev->bound_rast_cso = NULL;
         aurora_bind_rast_locked(dev, dev->default_rast_cso);
      }
      dev->pctx->delete_rasterizer_state(dev->pctx, st->d16_cso);
      st->d16_cso = NULL;
   }
   if (st->d24_cso) {
      if (dev->bound_rast_cso == st->d24_cso) {
         dev->bound_rast_cso = NULL;
         aurora_bind_rast_locked(dev, dev->default_rast_cso);
      }
      dev->pctx->delete_rasterizer_state(dev->pctx, st->d24_cso);
      st->d24_cso = NULL;
   }
   if (st->cso) {
      if (dev->bound_rast_cso == st->cso) {
         dev->bound_rast_cso = NULL;
         aurora_bind_rast_locked(dev, dev->default_rast_cso);
      }
      dev->pctx->delete_rasterizer_state(dev->pctx, st->cso);
      st->cso = NULL;
   }
   aurora_unlock(dev);
}

void APIENTRY
aurora_SetRasterizerState(D3D10DDI_HDEVICE hDevice,
                          D3D10DDI_HRASTERIZERSTATE hState)
{
   struct aurora_device *dev = (struct aurora_device *)hDevice.pDrvPrivate;
   struct aurora_rast *st = (struct aurora_rast *)hState.pDrvPrivate;
   if (!dev || !dev->pctx)
      return;

   aurora_lock(dev);
   if (dev->rast != st || !dev->bound_rast_cso) {
      dev->rast = st;
      if (st && st->cso) {
         aurora_bind_rast_locked(dev, st->cso);
      } else {
         if (!dev->default_rast_cso) {
            struct pipe_rasterizer_state def;
            memset(&def, 0, sizeof(def));
            def.flatshade_first = 1;
            def.clip_halfz = 1;
            def.half_pixel_center = 1;
            def.depth_clip_near = 1;
            def.depth_clip_far = 1;
            def.cull_face = PIPE_FACE_BACK;
            def.fill_front = PIPE_POLYGON_MODE_FILL;
            def.fill_back = PIPE_POLYGON_MODE_FILL;
            def.multisample = 1;
            def.line_width = 1.0f;
            def.point_size = 1.0f;
            dev->default_rast_cso = dev->pctx->create_rasterizer_state(dev->pctx, &def);
         }
         aurora_bind_rast_locked(dev, dev->default_rast_cso);
      }
   }
   aurora_unlock(dev);
}

/* =========================================================================
 * Sampler State
 * ========================================================================= */
SIZE_T APIENTRY
aurora_CalcPrivateSamplerSize(D3D10DDI_HDEVICE d, const D3D10_DDI_SAMPLER_DESC *p)
{ (void)d; (void)p; return sizeof(struct aurora_sampler); }

void APIENTRY
aurora_CreateSampler(D3D10DDI_HDEVICE hDevice,
                     const D3D10_DDI_SAMPLER_DESC *pDesc,
                     D3D10DDI_HSAMPLER hSampler,
                     D3D10DDI_HRTSAMPLER hRTSampler)
{
   (void)hRTSampler;
   struct aurora_device *dev = (struct aurora_device *)hDevice.pDrvPrivate;
   struct aurora_sampler *st = (struct aurora_sampler *)hSampler.pDrvPrivate;
   if (!dev || !dev->pctx || !pDesc || !st)
      return;
   memset(st, 0, sizeof(*st));

   struct pipe_sampler_state *s = &st->state;
   D3D10_DDI_FILTER f = pDesc->Filter;
   bool aniso = D3D10_DDI_DECODE_IS_ANISOTROPIC_FILTER(f);
   unsigned reduction = ((unsigned)f >> 7) & 0x3u;

   s->min_img_filter =
      (aniso || D3D10_DDI_DECODE_MIN_FILTER(f) == D3D10_DDI_FILTER_TYPE_LINEAR)
         ? PIPE_TEX_FILTER_LINEAR : PIPE_TEX_FILTER_NEAREST;
   s->mag_img_filter =
      (aniso || D3D10_DDI_DECODE_MAG_FILTER(f) == D3D10_DDI_FILTER_TYPE_LINEAR)
         ? PIPE_TEX_FILTER_LINEAR : PIPE_TEX_FILTER_NEAREST;
   s->min_mip_filter =
      (aniso || D3D10_DDI_DECODE_MIP_FILTER(f) == D3D10_DDI_FILTER_TYPE_LINEAR)
         ? PIPE_TEX_MIPFILTER_LINEAR : PIPE_TEX_MIPFILTER_NEAREST;

   s->max_anisotropy = aniso ? MIN2(pDesc->MaxAnisotropy, 16u) : 1u;
   s->wrap_s = d3d_tex_wrap(pDesc->AddressU);
   s->wrap_t = d3d_tex_wrap(pDesc->AddressV);
   s->wrap_r = d3d_tex_wrap(pDesc->AddressW);
   s->lod_bias = pDesc->MipLODBias;
   s->min_lod = MAX2(pDesc->MinLOD, 0.0f);
   s->max_lod = MAX2(pDesc->MaxLOD, s->min_lod);
   s->seamless_cube_map = 1;
   if (reduction == 1u /* COMPARISON */) {
      s->compare_mode = PIPE_TEX_COMPARE_R_TO_TEXTURE;
      s->compare_func = d3d_cmp_func(pDesc->ComparisonFunc);
      s->reduction_mode = PIPE_TEX_REDUCTION_WEIGHTED_AVERAGE;
   } else if (reduction == 2u /* MINIMUM */) {
      s->reduction_mode = PIPE_TEX_REDUCTION_MIN;
   } else if (reduction == 3u /* MAXIMUM */) {
      s->reduction_mode = PIPE_TEX_REDUCTION_MAX;
   } else {
      s->reduction_mode = PIPE_TEX_REDUCTION_WEIGHTED_AVERAGE;
   }
   memcpy(s->border_color.f, pDesc->BorderColor, sizeof(float) * 4u);
   /* D3D11 samplers do not declare a texture format; leave non-comparison
    * border_color_format as PIPE_FORMAT_NONE so Asahi uses format-independent
    * float custom borders on AGX3/G17P and packs against the bound texture's
    * format at draw time on AGX1/AGX2. */
   s->border_color_format =
      (reduction == 1u) ? PIPE_FORMAT_Z32_FLOAT : PIPE_FORMAT_NONE;

   /* Pure CPU descriptor packing; agx_create_sampler_state reads only
    * immutable screen/context flags and never mutates pctx. */
   st->cso = dev->pctx->create_sampler_state(dev->pctx, s);
}

void APIENTRY
aurora_DestroySampler(D3D10DDI_HDEVICE hDevice, D3D10DDI_HSAMPLER hSampler)
{
   struct aurora_device *dev = (struct aurora_device *)hDevice.pDrvPrivate;
   struct aurora_sampler *st = (struct aurora_sampler *)hSampler.pDrvPrivate;
   if (!dev || !dev->pctx || !st)
      return;
   aurora_lock(dev);
   for (unsigned stage = 0; stage < AURORA_STAGE_COUNT; ++stage) {
      bool stage_changed = false;
      for (unsigned i = 0; i < AURORA_MAX_SAMPLERS; ++i) {
         if (dev->samplers[stage][i] == st ||
             (st->cso && dev->bound_sampler_csos[stage][i] == st->cso)) {
            if (dev->samplers[stage][i] == st)
               dev->samplers[stage][i] = NULL;
            if (dev->bound_sampler_csos[stage][i] == st->cso) {
               dev->bound_sampler_csos[stage][i] = NULL;
               stage_changed = true;
            }
         }
      }
      if (stage_changed) {
         UINT max_slot = 0u;
         for (UINT i = 0; i < AURORA_MAX_SAMPLERS; ++i) {
            if (dev->bound_sampler_csos[stage][i])
               max_slot = i + 1u;
         }
         UINT bind_count = MAX2(max_slot, dev->max_sampler_slot[stage]);
         if (bind_count > 0u) {
            dev->pctx->bind_sampler_states(dev->pctx, aurora_stage_to_mesa(stage),
                                           0, bind_count,
                                           dev->bound_sampler_csos[stage]);
         }
         dev->max_sampler_slot[stage] = max_slot;
      }
   }
   if (st->cso) {
      dev->pctx->delete_sampler_state(dev->pctx, st->cso);
      st->cso = NULL;
   }
   aurora_unlock(dev);
}

/* =========================================================================
 * Input Layout (deferred CSO creation so VB strides apply via src_stride!)
 * ========================================================================= */
SIZE_T APIENTRY
aurora_CalcPrivateElementLayoutSize(D3D10DDI_HDEVICE d,
                                    const D3D10DDIARG_CREATEELEMENTLAYOUT *p)
{ (void)d; (void)p; return sizeof(struct aurora_velems); }

void APIENTRY
aurora_CreateElementLayout(D3D10DDI_HDEVICE hDevice,
                           const D3D10DDIARG_CREATEELEMENTLAYOUT *pArgs,
                           D3D10DDI_HELEMENTLAYOUT hLayout,
                           D3D10DDI_HRTELEMENTLAYOUT hRTLayout)
{
   (void)hDevice; (void)hRTLayout;
   struct aurora_velems *ve = (struct aurora_velems *)hLayout.pDrvPrivate;
   if (!pArgs || !ve)
      return;
   memset(ve, 0, sizeof(*ve));

   unsigned max_reg = 0;
   bool used[PIPE_MAX_ATTRIBS] = {false};
   for (UINT i = 0; i < pArgs->NumElements; ++i) {
      const D3D10DDIARG_INPUT_ELEMENT_DESC *e = &pArgs->pVertexElements[i];
      if (e->InputRegister >= PIPE_MAX_ATTRIBS)
         continue;
      unsigned reg = e->InputRegister;
      enum pipe_format pf =
         (e->Format == DXGI_FORMAT_B8G8R8X8_UNORM)
            ? PIPE_FORMAT_B8G8R8A8_UNORM
            : aurora_dxgi_to_pipe_format(e->Format);
      if (pf == PIPE_FORMAT_NONE)
         pf = PIPE_FORMAT_R32G32B32A32_FLOAT;
      ve->elems[reg].src_offset = (uint16_t)e->AlignedByteOffset;
      ve->elems[reg].vertex_buffer_index = (uint8_t)e->InputSlot;
      ve->elems[reg].src_format = (uint8_t)pf;
      if (e->InputSlotClass == D3D10_DDI_INPUT_PER_INSTANCE_DATA) {
         /* D3D11 PER_INSTANCE_DATA with StepRate == 0 means every instance
          * reads the same element at StartInstanceLocation (not per-vertex!). */
         ve->elems[reg].instance_divisor =
            (e->InstanceDataStepRate == 0u) ? UINT32_MAX : e->InstanceDataStepRate;
      } else {
         ve->elems[reg].instance_divisor = 0u;
      }
      used[reg] = true;
      if (reg + 1u > max_reg)
         max_reg = reg + 1u;
   }

   /* Fill any sparse gaps with a harmless zero-stride dummy element. */
   for (unsigned reg = 0; reg < max_reg; ++reg) {
      if (!used[reg]) {
         ve->elems[reg].src_offset = 0;
         ve->elems[reg].vertex_buffer_index = 0;
         ve->elems[reg].src_format = (uint8_t)PIPE_FORMAT_R32_FLOAT;
         ve->elems[reg].src_stride = 0;
         ve->elems[reg].instance_divisor = 0;
      }
   }
   ve->count = max_reg;
}

void APIENTRY
aurora_DestroyElementLayout(D3D10DDI_HDEVICE hDevice,
                            D3D10DDI_HELEMENTLAYOUT hLayout)
{
   struct aurora_device *dev = (struct aurora_device *)hDevice.pDrvPrivate;
   struct aurora_velems *ve = (struct aurora_velems *)hLayout.pDrvPrivate;
   if (!dev || !ve)
      return;
   aurora_lock(dev);
   if (dev->velems == ve) {
      dev->velems = NULL;
      dev->velems_dirty = true;
   }
   if (dev->pctx) {
      for (unsigned i = 0; i < ve->cache_count; ++i) {
         if (ve->cache[i].cso) {
            if (dev->bound_velems_cso == ve->cache[i].cso) {
               dev->bound_velems_cso = NULL;
               aurora_bind_velems_locked(dev, dev->empty_velems_cso);
            }
            dev->pctx->delete_vertex_elements_state(dev->pctx, ve->cache[i].cso);
            ve->cache[i].cso = NULL;
         }
      }
      ve->cache_count = 0;
   }
   aurora_unlock(dev);
}

void APIENTRY
aurora_IaSetInputLayout(D3D10DDI_HDEVICE hDevice, D3D10DDI_HELEMENTLAYOUT hLayout)
{
   struct aurora_device *dev = (struct aurora_device *)hDevice.pDrvPrivate;
   if (!dev)
      return;
   aurora_lock(dev);
   struct aurora_velems *ve = (struct aurora_velems *)hLayout.pDrvPrivate;
   if (dev->velems != ve) {
      dev->velems = ve;
      dev->velems_dirty = true;
   }
   aurora_unlock(dev);
}

/* =========================================================================
 * Viewports, Scissors, Topology, Vertex/Index Buffers
 * ========================================================================= */
void APIENTRY
aurora_SetViewports(D3D10DDI_HDEVICE hDevice, UINT NumViewports,
                    UINT ClearViewports, const D3D10_DDI_VIEWPORT *pViewports)
{
   struct aurora_device *dev = (struct aurora_device *)hDevice.pDrvPrivate;
   if (!dev || !dev->pctx)
      return;
   aurora_lock(dev);
   UINT prev_n = dev->num_viewports;
   UINT n = pViewports ? MIN2(NumViewports, AURORA_MAX_VIEWPORTS) : 0u;
   UINT clear_end = MIN2(n + ClearViewports, AURORA_MAX_VIEWPORTS);
   UINT total_sync = MAX2(MAX2(prev_n, n), clear_end);
   bool changed = (prev_n != n) || (ClearViewports > 0u);
   for (UINT i = 0; i < n; ++i) {
      const D3D10_DDI_VIEWPORT *v = &pViewports[i];
      struct pipe_viewport_state nv;
      memset(&nv, 0, sizeof(nv));
      float half_w = 0.5f * v->Width;
      float half_h = 0.5f * v->Height;
      nv.scale[0] = half_w;
      nv.scale[1] = -half_h;
      nv.scale[2] = v->MaxDepth - v->MinDepth;
      nv.translate[0] = v->TopLeftX + half_w;
      nv.translate[1] = v->TopLeftY + half_h;
      nv.translate[2] = v->MinDepth;
      nv.swizzle_x = PIPE_VIEWPORT_SWIZZLE_POSITIVE_X;
      nv.swizzle_y = PIPE_VIEWPORT_SWIZZLE_POSITIVE_Y;
      nv.swizzle_z = PIPE_VIEWPORT_SWIZZLE_POSITIVE_Z;
      nv.swizzle_w = PIPE_VIEWPORT_SWIZZLE_POSITIVE_W;
      if (memcmp(&dev->viewports[i], &nv, sizeof(nv)) != 0) {
         dev->viewports[i] = nv;
         changed = true;
      }
   }
   for (UINT i = n; i < total_sync; ++i) {
      struct pipe_viewport_state zv;
      memset(&zv, 0, sizeof(zv));
      zv.swizzle_x = PIPE_VIEWPORT_SWIZZLE_POSITIVE_X;
      zv.swizzle_y = PIPE_VIEWPORT_SWIZZLE_POSITIVE_Y;
      zv.swizzle_z = PIPE_VIEWPORT_SWIZZLE_POSITIVE_Z;
      zv.swizzle_w = PIPE_VIEWPORT_SWIZZLE_POSITIVE_W;
      if (memcmp(&dev->viewports[i], &zv, sizeof(zv)) != 0) {
         dev->viewports[i] = zv;
         changed = true;
      }
   }
   dev->num_viewports = n;
   if (changed) {
      UINT push_n = MAX2(total_sync, 1u);
      dev->pctx->set_viewport_states(dev->pctx, 0, push_n, dev->viewports);
      if (dev->num_rtvs == 0u && !dev->dsv)
         dev->fb_dirty = true;
   }
   aurora_unlock(dev);
}

void APIENTRY
aurora_SetScissorRects(D3D10DDI_HDEVICE hDevice, UINT NumRects,
                       UINT ClearRects, const D3D10_DDI_RECT *pRects)
{
   struct aurora_device *dev = (struct aurora_device *)hDevice.pDrvPrivate;
   if (!dev || !dev->pctx)
      return;
   aurora_lock(dev);
   UINT prev_n = dev->num_scissors;
   UINT n = pRects ? MIN2(NumRects, AURORA_MAX_SCISSORS) : 0u;
   UINT clear_end = MIN2(n + ClearRects, AURORA_MAX_SCISSORS);
   UINT total_sync = MAX2(MAX2(prev_n, n), clear_end);
   bool changed = (prev_n != n) || (ClearRects > 0u) || dev->scissor_dirty;
   for (UINT i = 0; i < n; ++i) {
      struct pipe_scissor_state sc = {
         .minx = (unsigned)MAX2(pRects[i].left, 0),
         .miny = (unsigned)MAX2(pRects[i].top, 0),
         .maxx = (unsigned)MAX2(pRects[i].right, 0),
         .maxy = (unsigned)MAX2(pRects[i].bottom, 0),
      };
      if (dev->scissors[i].minx != sc.minx ||
          dev->scissors[i].miny != sc.miny ||
          dev->scissors[i].maxx != sc.maxx ||
          dev->scissors[i].maxy != sc.maxy) {
         dev->scissors[i] = sc;
         changed = true;
      }
   }
   for (UINT i = n; i < MAX2(total_sync, 1u); ++i) {
      struct pipe_scissor_state zsc = { 0, 0, 0, 0 };
      if (dev->scissors[i].minx != 0u || dev->scissors[i].miny != 0u ||
          dev->scissors[i].maxx != 0u || dev->scissors[i].maxy != 0u) {
         dev->scissors[i] = zsc;
         changed = true;
      }
   }
   dev->num_scissors = n;
   if (changed) {
      UINT push_n = MAX2(total_sync, 1u);
      dev->pctx->set_scissor_states(dev->pctx, 0, push_n, dev->scissors);
   }
   dev->scissor_dirty = false;
   aurora_unlock(dev);
}

void APIENTRY
aurora_IaSetTopology(D3D10DDI_HDEVICE hDevice, D3D10_DDI_PRIMITIVE_TOPOLOGY Topo)
{
   struct aurora_device *dev = (struct aurora_device *)hDevice.pDrvPrivate;
   if (!dev)
      return;
   aurora_lock(dev);
   dev->topology = Topo;
   uint8_t pv = 0;
   dev->pipe_prim = d3d_topology(Topo, &pv);
   if (pv > 0 && pv != dev->patch_vertices) {
      dev->patch_vertices = pv;
      if (dev->pctx && dev->pctx->set_patch_vertices)
         dev->pctx->set_patch_vertices(dev->pctx, pv);
   }
   aurora_unlock(dev);
}

void APIENTRY
aurora_IaSetVertexBuffers(D3D10DDI_HDEVICE hDevice, UINT StartSlot,
                          UINT NumBuffers, const D3D10DDI_HRESOURCE *phBuffers,
                          const UINT *pStrides, const UINT *pOffsets)
{
   struct aurora_device *dev = (struct aurora_device *)hDevice.pDrvPrivate;
   if (!dev || !dev->pctx)
      return;
   aurora_lock(dev);
   bool vb_changed = false;
   for (UINT i = 0; i < NumBuffers; ++i) {
      UINT slot = StartSlot + i;
      if (slot >= AURORA_MAX_VBS)
         break;
      struct aurora_resource *r =
         phBuffers ? (struct aurora_resource *)phBuffers[i].pDrvPrivate : NULL;
      struct pipe_resource *new_prsrc = r ? r->prsrc : NULL;
      uint32_t new_offset = pOffsets ? pOffsets[i] : 0u;
      uint32_t new_stride = pStrides ? pStrides[i] : 0u;
      if (dev->vbs[slot].buffer.resource != new_prsrc) {
         pipe_resource_reference(&dev->vbs[slot].buffer.resource, new_prsrc);
         vb_changed = true;
      }
      if (dev->vbs[slot].is_user_buffer ||
          dev->vbs[slot].buffer_offset != new_offset) {
         dev->vbs[slot].is_user_buffer = false;
         dev->vbs[slot].buffer_offset = new_offset;
         vb_changed = true;
      }
      if (dev->vb_strides[slot] != new_stride) {
         dev->vb_strides[slot] = new_stride;
         dev->velems_dirty = true;
         vb_changed = true;
      }
   }
   if (vb_changed) {
      UINT max_slot = 0u;
      for (UINT i = 0; i < AURORA_MAX_VBS; ++i) {
         if (dev->vbs[i].buffer.resource)
            max_slot = i + 1u;
      }
      dev->max_vb_slot = max_slot;
      dev->vb_dirty = true;
   }
   aurora_unlock(dev);
}

void APIENTRY
aurora_IaSetIndexBuffer(D3D10DDI_HDEVICE hDevice, D3D10DDI_HRESOURCE hBuffer,
                        DXGI_FORMAT Format, UINT Offset)
{
   struct aurora_device *dev = (struct aurora_device *)hDevice.pDrvPrivate;
   if (!dev)
      return;
   aurora_lock(dev);
   dev->ib_res = (struct aurora_resource *)hBuffer.pDrvPrivate;
   dev->ib_format = Format;
   dev->ib_offset = Offset;
   aurora_unlock(dev);
}

void APIENTRY
aurora_SoSetTargets(D3D10DDI_HDEVICE hDevice, UINT SOTargets, UINT ClearTargets,
                    const D3D10DDI_HRESOURCE *phResource, const UINT *pOffsets)
{
   (void)ClearTargets;
   struct aurora_device *dev = (struct aurora_device *)hDevice.pDrvPrivate;
   if (!dev || !dev->pctx || !dev->pctx->set_stream_output_targets)
      return;

   aurora_lock(dev);
   unsigned offsets[PIPE_MAX_SO_BUFFERS];
   UINT n = MIN2(SOTargets, (UINT)PIPE_MAX_SO_BUFFERS);
   UINT active = 0u;
   for (UINT i = 0; i < PIPE_MAX_SO_BUFFERS; ++i) {
      offsets[i] = 0u;
      struct aurora_resource *r =
         (i < n && phResource) ? (struct aurora_resource *)phResource[i].pDrvPrivate : NULL;
      if (!r || !r->prsrc) {
         pipe_so_target_reference(&dev->so_targets[i], NULL);
         continue;
      }
      UINT off = pOffsets ? pOffsets[i] : 0u;
      if (off == (UINT)-1 && dev->so_targets[i] &&
          dev->so_targets[i]->buffer == r->prsrc) {
         offsets[i] = (unsigned)-1;
      } else {
         UINT start_off = (off == (UINT)-1) ? 0u : off;
         UINT size = (start_off < r->width) ? (r->width - start_off) : 0u;
         struct pipe_stream_output_target *tgt =
            dev->pctx->create_stream_output_target(dev->pctx, r->prsrc,
                                                   start_off, size);
         pipe_so_target_reference(&dev->so_targets[i], NULL);
         dev->so_targets[i] = tgt;
         offsets[i] = 0u;
      }
      if (dev->so_targets[i])
         active = i + 1u;
   }
   dev->num_so_targets = active;
   dev->pctx->set_stream_output_targets(dev->pctx, active,
                                        active ? dev->so_targets : NULL,
                                        active ? offsets : NULL,
                                        dev->pipe_prim);
   aurora_unlock(dev);
}

/* =========================================================================
 * Render Targets, Constant Buffers, SRVs, Samplers, UAVs
 * ========================================================================= */
void APIENTRY
aurora_SetRenderTargets(D3D10DDI_HDEVICE hDevice,
                        const D3D10DDI_HRENDERTARGETVIEW *phRTVs,
                        UINT NumRTVs, UINT ClearSlots,
                        D3D10DDI_HDEPTHSTENCILVIEW hDSV,
                        const D3D11DDI_HUNORDEREDACCESSVIEW *phUAVs,
                        const UINT *pUAVInitialCounts,
                        UINT UAVIndex, UINT NumUAVs,
                        UINT UAVFirsttoSet, UINT UAVNumberUpdated)
{
   (void)ClearSlots; (void)pUAVInitialCounts; (void)UAVFirsttoSet; (void)UAVNumberUpdated;
   struct aurora_device *dev = (struct aurora_device *)hDevice.pDrvPrivate;
   if (!dev)
      return;

   aurora_lock(dev);
   UINT n = MIN2(NumRTVs, AURORA_MAX_RTVS);
   struct aurora_dsv *new_dsv = (struct aurora_dsv *)hDSV.pDrvPrivate;
   bool fb_changed = (dev->num_rtvs != n) || (dev->dsv != new_dsv);
   for (UINT i = 0; i < AURORA_MAX_RTVS; ++i) {
      struct aurora_rtv *new_rtv =
         (i < n && phRTVs) ? (struct aurora_rtv *)phRTVs[i].pDrvPrivate : NULL;
      if (dev->rtvs[i] != new_rtv) {
         dev->rtvs[i] = new_rtv;
         fb_changed = true;
      }
      if (new_rtv && new_rtv->res &&
          aurora_is_planar_yuv_format(new_rtv->res->dxgi_format))
         dev->has_yuv_rtv = true;
   }
   dev->num_rtvs = n;
   dev->dsv = new_dsv;
   if (fb_changed)
      dev->fb_dirty = true;

   if (UAVNumberUpdated > 0u || NumUAVs > 0u) {
      UINT clear_start = MIN2(UAVFirsttoSet, AURORA_MAX_UAVS);
      UINT clear_end = MIN2(UAVFirsttoSet + UAVNumberUpdated, AURORA_MAX_UAVS);
      for (UINT slot = clear_start; slot < clear_end; ++slot)
         dev->om_uavs[slot] = NULL;

      if (phUAVs) {
         for (UINT i = 0; i < NumUAVs; ++i) {
            UINT slot = UAVIndex + i;
            if (slot < AURORA_MAX_UAVS) {
               struct aurora_uav *u = (struct aurora_uav *)phUAVs[i].pDrvPrivate;
               dev->om_uavs[slot] = u;
               if (u && u->res && aurora_is_planar_yuv_format(u->res->dxgi_format)) {
                  dev->stage_has_yuv_uav[AURORA_STAGE_VS] = true;
                  dev->stage_has_yuv_uav[AURORA_STAGE_PS] = true;
                  dev->stage_has_yuv_uav[AURORA_STAGE_GS] = true;
                  dev->stage_has_yuv_uav[AURORA_STAGE_HS] = true;
                  dev->stage_has_yuv_uav[AURORA_STAGE_DS] = true;
               }
               if (u && u->counter_res && pUAVInitialCounts &&
                   pUAVInitialCounts[i] != (UINT)-1 && dev->pctx) {
                  uint32_t cnt = pUAVInitialCounts[i];
                  pipe_buffer_write(dev->pctx, u->counter_res, 0, sizeof(cnt), &cnt);
                  dev->has_unflushed_work = true;
               }
            }
         }
      }
      bool any_om = false;
      for (UINT i = 0; i < AURORA_MAX_UAVS; ++i) {
         if (dev->om_uavs[i]) { any_om = true; break; }
      }
      dev->has_om_uavs = any_om;
      dev->om_uav_start = UAVIndex;
      dev->om_uav_count = NumUAVs;
      /* D3D11.1 allows OM UAVs to be accessed from any active graphics stage. */
      dev->uav_dirty[AURORA_STAGE_VS] = true;
      dev->uav_dirty[AURORA_STAGE_PS] = true;
      dev->uav_dirty[AURORA_STAGE_GS] = true;
      dev->uav_dirty[AURORA_STAGE_HS] = true;
      dev->uav_dirty[AURORA_STAGE_DS] = true;
   }
   aurora_unlock(dev);
}

void APIENTRY
aurora_CsSetUAVs(D3D10DDI_HDEVICE hDevice, UINT Offset, UINT NumViews,
                 const D3D11DDI_HUNORDEREDACCESSVIEW *phUAVs,
                 const UINT *pUAVInitialCounts)
{
   struct aurora_device *dev = (struct aurora_device *)hDevice.pDrvPrivate;
   if (!dev)
      return;
   aurora_lock(dev);
   for (UINT i = 0; i < NumViews; ++i) {
      UINT slot = Offset + i;
      if (slot < AURORA_MAX_UAVS) {
         struct aurora_uav *u =
            phUAVs ? (struct aurora_uav *)phUAVs[i].pDrvPrivate : NULL;
         dev->cs_uavs[slot] = u;
         if (u && u->res && aurora_is_planar_yuv_format(u->res->dxgi_format))
            dev->stage_has_yuv_uav[AURORA_STAGE_CS] = true;
         if (u && u->counter_res && pUAVInitialCounts &&
             pUAVInitialCounts[i] != (UINT)-1 && dev->pctx) {
            uint32_t cnt = pUAVInitialCounts[i];
            pipe_buffer_write(dev->pctx, u->counter_res, 0, sizeof(cnt), &cnt);
            dev->has_unflushed_work = true;
         }
      }
   }
   dev->uav_dirty[AURORA_STAGE_CS] = true;
   aurora_unlock(dev);
}

static void
set_constant_buffers_common(struct aurora_device *dev, enum aurora_stage stage,
                            UINT StartSlot, UINT NumBuffers,
                            const D3D10DDI_HRESOURCE *phBuffers,
                            const UINT *pFirstConstant, const UINT *pNumConstants)
{
   if (!dev || !dev->pctx)
      return;
   mesa_shader_stage mst = aurora_stage_to_mesa(stage);
   aurora_lock(dev);
   for (UINT i = 0; i < NumBuffers; ++i) {
      UINT slot = StartSlot + i;
      if (slot >= AURORA_MAX_CBS)
         break;
      struct aurora_resource *r =
         phBuffers ? (struct aurora_resource *)phBuffers[i].pDrvPrivate : NULL;
      struct pipe_constant_buffer *cb = &dev->cbs[stage][slot];
      if (r && (r->prsrc || r->cb_cpu)) {
         UINT offset_bytes = pFirstConstant ? (pFirstConstant[i] * 16u) : 0u;
         UINT size_bytes = pNumConstants ? (pNumConstants[i] * 16u) : r->width;
         if (offset_bytes > r->width)
            offset_bytes = r->width;
         if (size_bytes > r->width - offset_bytes)
            size_bytes = r->width - offset_bytes;
         if (r->cb_cpu) {
            if (dev->cb_res[stage][slot] == r &&
                dev->cb_off[stage][slot] == offset_bytes &&
                dev->cb_sz[stage][slot] == size_bytes) {
               if (dev->cb_bound_ver[stage][slot] != r->cb_ver)
                  dev->cb_dirty[stage] = true;
               continue;
            }
            dev->cb_res[stage][slot] = r;
            dev->cb_off[stage][slot] = offset_bytes;
            dev->cb_sz[stage][slot] = size_bytes;
            dev->cb_bound_ver[stage][slot] = 0u;
            dev->cb_dirty[stage] = true;
         } else {
            /* Safe to skip identical (prsrc, offset, size): agx_shadow calls
             * agx_dirty_all(ctx) whenever a BO is shadowed underneath r->prsrc. */
            if (dev->cb_res[stage][slot] == r &&
                cb->buffer == r->prsrc &&
                cb->buffer_offset == offset_bytes &&
                cb->buffer_size == size_bytes &&
                cb->user_buffer == NULL)
               continue;
            dev->cb_res[stage][slot] = r;
            dev->cb_off[stage][slot] = offset_bytes;
            dev->cb_sz[stage][slot] = size_bytes;
            dev->cb_bound_ver[stage][slot] = 0u;
            pipe_resource_reference(&cb->buffer, r->prsrc);
            cb->buffer_offset = offset_bytes;
            cb->buffer_size = size_bytes;
            cb->user_buffer = NULL;
            dev->pctx->set_constant_buffer(dev->pctx, mst, slot, cb);
         }
      } else {
         if (dev->cb_res[stage][slot] == NULL &&
             cb->buffer == NULL &&
             cb->user_buffer == NULL)
            continue;
         dev->cb_res[stage][slot] = NULL;
         dev->cb_off[stage][slot] = 0u;
         dev->cb_sz[stage][slot] = 0u;
         dev->cb_bound_ver[stage][slot] = 0u;
         pipe_resource_reference(&cb->buffer, NULL);
         cb->buffer_offset = 0;
         cb->buffer_size = 0;
         cb->user_buffer = NULL;
         dev->pctx->set_constant_buffer(dev->pctx, mst, slot, NULL);
      }
   }
   aurora_unlock(dev);
}

static void
set_srvs_common(struct aurora_device *dev, enum aurora_stage stage,
                UINT StartSlot, UINT NumViews,
                const D3D10DDI_HSHADERRESOURCEVIEW *phViews)
{
   if (!dev)
      return;
   aurora_lock(dev);
   bool changed = false;
   UINT hi = dev->max_srv_slot[stage];
   for (UINT i = 0; i < NumViews; ++i) {
      UINT slot = StartSlot + i;
      if (slot >= AURORA_MAX_SRVS)
         break;
      struct aurora_srv *new_srv =
         phViews ? (struct aurora_srv *)phViews[i].pDrvPrivate : NULL;
      if (dev->srvs[stage][slot] != new_srv) {
         dev->srvs[stage][slot] = new_srv;
         changed = true;
      }
      if (new_srv && new_srv->res &&
          aurora_is_planar_yuv_format(new_srv->res->dxgi_format))
         dev->stage_has_yuv_srv[stage] = true;
      if (new_srv && slot + 1u > hi)
         hi = slot + 1u;
   }
   if (changed) {
      while (hi > 0u && !dev->srvs[stage][hi - 1u])
         --hi;
      dev->max_srv_slot[stage] = hi;
      dev->srv_dirty[stage] = true;
   }
   aurora_unlock(dev);
}

static void
set_samplers_common(struct aurora_device *dev, enum aurora_stage stage,
                    UINT StartSlot, UINT NumSamplers,
                    const D3D10DDI_HSAMPLER *phSamplers)
{
   if (!dev || !dev->pctx)
      return;
   mesa_shader_stage mst = aurora_stage_to_mesa(stage);
   aurora_lock(dev);
   bool changed = false;
   for (UINT i = 0; i < NumSamplers; ++i) {
      UINT slot = StartSlot + i;
      if (slot >= AURORA_MAX_SAMPLERS)
         break;
      struct aurora_sampler *new_s =
         phSamplers ? (struct aurora_sampler *)phSamplers[i].pDrvPrivate : NULL;
      void *new_cso = new_s ? new_s->cso : NULL;
      dev->samplers[stage][slot] = new_s;
      if (dev->bound_sampler_csos[stage][slot] != new_cso) {
         dev->bound_sampler_csos[stage][slot] = new_cso;
         changed = true;
      }
   }
   if (changed) {
      UINT max_slot = 0u;
      for (UINT i = 0; i < AURORA_MAX_SAMPLERS; ++i) {
         if (dev->bound_sampler_csos[stage][i])
            max_slot = i + 1u;
      }
      UINT bind_count = MAX2(max_slot, dev->max_sampler_slot[stage]);
      if (bind_count > 0u) {
         dev->pctx->bind_sampler_states(dev->pctx, mst, 0, bind_count,
                                        dev->bound_sampler_csos[stage]);
      }
      dev->max_sampler_slot[stage] = max_slot;
   }
   aurora_unlock(dev);
}

#define AURORA_DEFINE_STAGE_BINDERS(ST, ENUM_ST)                                  \
void APIENTRY aurora_##ST##SetConstantBuffers10(                                  \
   D3D10DDI_HDEVICE d, UINT s, UINT n, const D3D10DDI_HRESOURCE *b)               \
{ set_constant_buffers_common((struct aurora_device *)d.pDrvPrivate, ENUM_ST,     \
                              s, n, b, NULL, NULL); }                             \
void APIENTRY aurora_##ST##SetConstantBuffers11_1(                                \
   D3D10DDI_HDEVICE d, UINT s, UINT n, const D3D10DDI_HRESOURCE *b,               \
   const UINT *fc, const UINT *nc)                                                \
{ set_constant_buffers_common((struct aurora_device *)d.pDrvPrivate, ENUM_ST,     \
                              s, n, b, fc, nc); }                                 \
void APIENTRY aurora_##ST##SetShaderResources(                                    \
   D3D10DDI_HDEVICE d, UINT s, UINT n, const D3D10DDI_HSHADERRESOURCEVIEW *v)     \
{ set_srvs_common((struct aurora_device *)d.pDrvPrivate, ENUM_ST, s, n, v); }     \
void APIENTRY aurora_##ST##SetSamplers(                                           \
   D3D10DDI_HDEVICE d, UINT s, UINT n, const D3D10DDI_HSAMPLER *sm)               \
{ set_samplers_common((struct aurora_device *)d.pDrvPrivate, ENUM_ST, s, n, sm); }

AURORA_DEFINE_STAGE_BINDERS(Vs, AURORA_STAGE_VS)
AURORA_DEFINE_STAGE_BINDERS(Ps, AURORA_STAGE_PS)
AURORA_DEFINE_STAGE_BINDERS(Gs, AURORA_STAGE_GS)
AURORA_DEFINE_STAGE_BINDERS(Hs, AURORA_STAGE_HS)
AURORA_DEFINE_STAGE_BINDERS(Ds, AURORA_STAGE_DS)
AURORA_DEFINE_STAGE_BINDERS(Cs, AURORA_STAGE_CS)
#undef AURORA_DEFINE_STAGE_BINDERS

/* =========================================================================
 * Pre-Draw / Pre-Dispatch State Synchronization
 * ========================================================================= */
static void
aurora_flush_pending_clears_for_stage_locked(struct aurora_device *dev,
                                             enum aurora_stage stage)
{
   if (!dev || dev->pending_clear_count == 0u)
      return;
   UINT limit = MIN2(dev->max_srv_slot[stage], AURORA_MAX_SRVS);
   for (UINT i = 0; i < limit && dev->pending_clear_count > 0u; ++i) {
      struct aurora_srv *srv = dev->srvs[stage][i];
      if (srv && srv->res)
         aurora_flush_pending_clears_for_res_locked(dev, srv->res);
   }
   if (dev->pending_clear_count > 0u) {
      struct aurora_uav **uavs =
         (stage == AURORA_STAGE_CS) ? dev->cs_uavs : dev->om_uavs;
      if (stage == AURORA_STAGE_CS || dev->has_om_uavs) {
         for (UINT i = 0; i < AURORA_MAX_UAVS && dev->pending_clear_count > 0u; ++i) {
            if (uavs[i] && uavs[i]->res)
               aurora_flush_pending_clears_for_res_locked(dev, uavs[i]->res);
         }
      }
   }
}

void
aurora_sync_framebuffer(struct aurora_device *dev)
{
   if (!dev->fb_dirty || !dev->pctx)
      return;

   struct pipe_framebuffer_state fb;
   memset(&fb, 0, sizeof(fb));
   UINT fb_w = 0, fb_h = 0;
   UINT active_cbufs = 0;

   for (UINT i = 0; i < dev->num_rtvs; ++i) {
      if (dev->rtvs[i] && aurora_rtv_fill_surface(dev->rtvs[i], &fb.cbufs[i])) {
         if (aurora_is_planar_yuv_format(dev->rtvs[i]->res->dxgi_format)) {
            dev->rtvs[i]->res->yuv_gpu_dirty = true;
            dev->rtvs[i]->res->yuv_ever_gpu_written = true;
         }
         struct pipe_resource *tex = fb.cbufs[i].texture;
         UINT w = u_minify(tex->width0, fb.cbufs[i].level);
         UINT h = u_minify(tex->height0, fb.cbufs[i].level);
         if (fb_w == 0 || w < fb_w) fb_w = w;
         if (fb_h == 0 || h < fb_h) fb_h = h;
         active_cbufs = i + 1u;
      }
   }
   fb.nr_cbufs = (uint8_t)active_cbufs;

   if (dev->dsv && aurora_dsv_fill_surface(dev->dsv, &fb.zsbuf)) {
      struct pipe_resource *tex = fb.zsbuf.texture;
      UINT w = u_minify(tex->width0, fb.zsbuf.level);
      UINT h = u_minify(tex->height0, fb.zsbuf.level);
      if (fb_w == 0 || w < fb_w) fb_w = w;
      if (fb_h == 0 || h < fb_h) fb_h = h;
   }

   if (fb_w == 0u || fb_h == 0u) {
      /* Attachment-less (UAV-only) framebuffer: derive raster bounds from
       * active viewports instead of clamping to 1x1! */
      UINT vp_w = 0u, vp_h = 0u;
      for (UINT i = 0; i < dev->num_viewports; ++i) {
         float rx = dev->viewports[i].translate[0] + fabsf(dev->viewports[i].scale[0]);
         float ry = dev->viewports[i].translate[1] + fabsf(dev->viewports[i].scale[1]);
         if (rx > 0.0f)
            vp_w = MAX2(vp_w, (UINT)ceilf(rx));
         if (ry > 0.0f)
            vp_h = MAX2(vp_h, (UINT)ceilf(ry));
      }
      fb_w = CLAMP(vp_w ? vp_w : 1u, 1u, 16384u);
      fb_h = CLAMP(vp_h ? vp_h : 1u, 1u, 16384u);
   }
   fb.width = fb_w;
   fb.height = fb_h;
   dev->fb_w = fb_w;
   dev->fb_h = fb_h;
   if (dev->pending_clear_count > 0u)
      aurora_flush_mismatched_pending_clears_for_fb_locked(dev, &fb);
   dev->pctx->set_framebuffer_state(dev->pctx, &fb);
   dev->fb_dirty = false;
   if (dev->pending_clear_count > 0u)
      aurora_apply_pending_clears_for_fb_locked(dev, &fb);
}

static void *
aurora_ensure_default_sampler_locked(struct aurora_device *dev)
{
   if (!dev->default_sampler_cso && dev->pctx) {
      struct pipe_sampler_state def;
      memset(&def, 0, sizeof(def));
      def.min_img_filter = PIPE_TEX_FILTER_LINEAR;
      def.mag_img_filter = PIPE_TEX_FILTER_LINEAR;
      def.min_mip_filter = PIPE_TEX_MIPFILTER_LINEAR;
      def.max_anisotropy = 1;
      def.wrap_s = PIPE_TEX_WRAP_CLAMP_TO_EDGE;
      def.wrap_t = PIPE_TEX_WRAP_CLAMP_TO_EDGE;
      def.wrap_r = PIPE_TEX_WRAP_CLAMP_TO_EDGE;
      def.min_lod = 0.0f;
      def.max_lod = FLT_MAX;
      def.seamless_cube_map = 1;
      def.border_color.f[0] = 1.0f;
      def.border_color.f[1] = 1.0f;
      def.border_color.f[2] = 1.0f;
      def.border_color.f[3] = 1.0f;
      dev->default_sampler_cso = dev->pctx->create_sampler_state(dev->pctx, &def);
   }
   return dev->default_sampler_cso;
}

static struct aurora_shader *
aurora_stage_shader_locked(struct aurora_device *dev, enum aurora_stage stage)
{
   switch (stage) {
   case AURORA_STAGE_VS: return dev->vs;
   case AURORA_STAGE_PS: return dev->ps;
   case AURORA_STAGE_GS: return dev->gs;
   case AURORA_STAGE_HS: return dev->hs;
   case AURORA_STAGE_DS: return dev->ds;
   case AURORA_STAGE_CS: return dev->cs;
   default:              return NULL;
   }
}

void
aurora_set_stage_ifaces(struct aurora_device *dev, enum aurora_stage stage,
                        UINT num_ifaces, const UINT *ifaces)
{
   if (!dev || stage >= AURORA_STAGE_COUNT)
      return;
   aurora_lock(dev);
   UINT n = MIN2(num_ifaces, AURORA_MAX_IFACE_SLOTS);
   if (n > 0u && ifaces)
      memcpy(dev->iface_ft[stage], ifaces, n * sizeof(uint32_t));
   else
      n = 0u;
   if (n < dev->iface_count[stage]) {
      memset(&dev->iface_ft[stage][n], 0,
             (dev->iface_count[stage] - n) * sizeof(uint32_t));
   }
   dev->iface_count[stage] = n;
   dev->iface_dirty[stage] = true;
   aurora_unlock(dev);
}

void
aurora_sync_stage_resources(struct aurora_device *dev, enum aurora_stage stage)
{
   if (dev->pending_clear_count > 0u)
      aurora_flush_pending_clears_for_stage_locked(dev, stage);
   mesa_shader_stage mst = aurora_stage_to_mesa(stage);
   /* Bind D3D11 default sampler for any NULL sampler slot referenced by the
    * active shader (D3D11 allows sampling/gathering with an unbound sampler). */
   struct aurora_shader *stage_sh = aurora_stage_shader_locked(dev, stage);
   if (stage_sh && stage_sh->info.sampler_mask) {
      uint32_t mask = stage_sh->info.sampler_mask;
      bool need_bind = false;
      UINT max_slot = dev->max_sampler_slot[stage];
      for (UINT i = 0; i < AURORA_MAX_SAMPLERS; ++i) {
         if ((mask & (1u << i)) && !dev->bound_sampler_csos[stage][i]) {
            void *def = aurora_ensure_default_sampler_locked(dev);
            if (def) {
               dev->bound_sampler_csos[stage][i] = def;
               if (i + 1u > max_slot)
                  max_slot = i + 1u;
               need_bind = true;
            }
         }
      }
      if (need_bind && max_slot > 0u) {
         dev->pctx->bind_sampler_states(dev->pctx, mst, 0, max_slot,
                                        dev->bound_sampler_csos[stage]);
         dev->max_sampler_slot[stage] = max_slot;
      }
   }
   if (dev->cb_dirty[stage]) {
      for (UINT i = 0; i < AURORA_MAX_CBS; ++i) {
         struct aurora_resource *r = dev->cb_res[stage][i];
         if (!r || !r->cb_cpu)
            continue;
         if (dev->cb_bound_ver[stage][i] == r->cb_ver)
            continue;
         const UINT bind_off = MIN2(dev->cb_off[stage][i], r->width);
         const UINT bind_sz = MIN2(dev->cb_sz[stage][i], r->width - bind_off);
         if (bind_sz == 0u) {
            struct pipe_constant_buffer *cb = &dev->cbs[stage][i];
            pipe_resource_reference(&cb->buffer, NULL);
            cb->buffer_offset = 0u;
            cb->buffer_size = 0u;
            cb->user_buffer = NULL;
            dev->pctx->set_constant_buffer(dev->pctx, mst, i, NULL);
            dev->cb_bound_ver[stage][i] = r->cb_ver;
            continue;
         }
         /* Upload only the bound [bind_off, bind_off + bind_sz) window unless
          * the current GPU upload at r->cb_ver already covers it, avoiding
          * full-buffer uploads for sub-ranged SetConstantBuffers1 rings. */
         bool covered =
            r->cb_gpu_buf != NULL &&
            r->cb_gpu_ver == r->cb_ver &&
            bind_off >= r->cb_gpu_src_off &&
            bind_sz <= r->cb_gpu_src_sz &&
            bind_off - r->cb_gpu_src_off <= r->cb_gpu_src_sz - bind_sz;
         if (!covered) {
            u_upload_data_ref(dev->pctx->const_uploader, 0, bind_sz, 64,
                              r->cb_cpu + bind_off, &r->cb_gpu_off,
                              &r->cb_gpu_buf);
            if (r->cb_gpu_buf) {
               r->cb_gpu_src_off = bind_off;
               r->cb_gpu_src_sz = bind_sz;
               r->cb_gpu_ver = r->cb_ver;
               covered = true;
            } else {
               r->cb_gpu_src_off = 0u;
               r->cb_gpu_src_sz = 0u;
               r->cb_gpu_ver = 0u;
            }
         }
         if (covered) {
            struct pipe_constant_buffer *cb = &dev->cbs[stage][i];
            pipe_resource_reference(&cb->buffer, r->cb_gpu_buf);
            cb->buffer_offset = r->cb_gpu_off + (bind_off - r->cb_gpu_src_off);
            cb->buffer_size = bind_sz;
            cb->user_buffer = NULL;
            dev->pctx->set_constant_buffer(dev->pctx, mst, i, cb);
            dev->cb_bound_ver[stage][i] = r->cb_ver;
         }
      }
      dev->cb_dirty[stage] = false;
   }
   if (stage_sh && stage_sh->info.uses_interfaces && dev->iface_dirty[stage]) {
      UINT cnt = MAX2(dev->iface_count[stage], 1u);
      UINT sz = ALIGN_POT(cnt * (UINT)sizeof(uint32_t), 16u);
      struct pipe_resource *ibuf = NULL;
      unsigned ioff = 0u;
      u_upload_data_ref(dev->pctx->const_uploader, 0, sz, 64,
                        dev->iface_ft[stage], &ioff, &ibuf);
      if (ibuf) {
         struct pipe_constant_buffer icb;
         memset(&icb, 0, sizeof(icb));
         icb.buffer = ibuf;
         icb.buffer_offset = ioff;
         icb.buffer_size = sz;
         dev->pctx->set_constant_buffer(dev->pctx, mst, AURORA_IFACE_CB_SLOT,
                                        &icb);
         pipe_resource_reference(&ibuf, NULL);
      }
      dev->iface_dirty[stage] = false;
   }
   bool need_ssbo_sync =
      dev->ssbo_dirty[stage] || dev->srv_dirty[stage] || dev->uav_dirty[stage];

   if (dev->srv_dirty[stage]) {
      struct pipe_sampler_view *views[PIPE_MAX_SHADER_SAMPLER_VIEWS];
      UINT max_tex = 0u;

      UINT limit = MIN2(dev->max_srv_slot[stage], AURORA_MAX_SRVS);
      for (UINT i = 0; i < limit; ++i) {
         if (i < PIPE_MAX_SHADER_SAMPLER_VIEWS)
            views[i] = NULL;
         struct aurora_srv *srv = dev->srvs[stage][i];
         struct pipe_resource *srv_prsrc =
            srv ? aurora_res_plane_prsrc(srv->res, srv->is_uv_plane) : NULL;
         if (!srv || !srv->res || !srv_prsrc)
            continue;
         if (!srv->is_raw_or_struct && i < PIPE_MAX_SHADER_SAMPLER_VIEWS) {
            uint8_t sdim =
               (stage_sh && i < AURORA_MAX_SRV_SLOTS) ? stage_sh->info.srv_dim[i] : 0u;
            views[i] = aurora_srv_get_view_for_dim(dev, srv, sdim);
            if (views[i] && i + 1u > max_tex)
               max_tex = i + 1u;
         }
      }
      UINT prev_bound = dev->bound_srv_count[stage];
      UINT unbind_cnt = (prev_bound > max_tex) ? (prev_bound - max_tex) : 0u;
      if (max_tex > 0u || unbind_cnt > 0u) {
         dev->pctx->set_sampler_views(dev->pctx, mst, 0, max_tex,
                                      unbind_cnt, views);
      }
      dev->bound_srv_count[stage] = max_tex;
      dev->srv_dirty[stage] = false;
   }

   if (unlikely(dev->stage_has_yuv_srv[stage])) {
      bool any_yuv = false;
      UINT limit = MIN2(dev->max_srv_slot[stage], AURORA_MAX_SRVS);
      for (UINT i = 0; i < limit; ++i) {
         struct aurora_srv *srv = dev->srvs[stage][i];
         if (!srv || !srv->res ||
             !aurora_is_planar_yuv_format(srv->res->dxgi_format))
            continue;
         any_yuv = true;
         UINT first = srv->templ.u.tex.first_layer;
         UINT last = srv->templ.u.tex.last_layer;
         UINT cnt = (last >= first) ? (last - first + 1u) : 1u;
         aurora_yuv_mark_slice_gpu_use_locked(dev, srv->res, first, cnt);
      }
      if (!any_yuv)
         dev->stage_has_yuv_srv[stage] = false;
   }

   if (dev->uav_dirty[stage]) {
      struct aurora_uav **uavs =
         (stage == AURORA_STAGE_CS) ? dev->cs_uavs : dev->om_uavs;
      struct pipe_image_view imgs[AURORA_MAX_UAVS];
      memset(imgs, 0, sizeof(imgs));
      UINT max_img = 0u;

      for (UINT i = 0; i < AURORA_MAX_UAVS; ++i) {
         struct aurora_uav *u = uavs[i];
         struct pipe_resource *uav_prsrc =
            u ? aurora_res_plane_prsrc(u->res, u->is_uv_plane) : NULL;
         if (!u || !u->res || !uav_prsrc)
            continue;
         if (aurora_is_planar_yuv_format(u->res->dxgi_format)) {
            u->res->yuv_gpu_dirty = true;
            u->res->yuv_ever_gpu_written = true;
         }
         if (!u->is_raw_or_struct) {
            imgs[i] = u->img_templ;
            imgs[i].resource = uav_prsrc;
            max_img = i + 1u;
         }
      }
      UINT prev_img = dev->bound_img_count[stage];
      UINT unbind_img = (prev_img > max_img) ? (prev_img - max_img) : 0u;
      if (max_img > 0u || unbind_img > 0u) {
         dev->pctx->set_shader_images(dev->pctx, mst, 0, max_img,
                                      unbind_img, imgs);
      }
      dev->bound_img_count[stage] = max_img;
      dev->uav_dirty[stage] = false;
   }

   if (unlikely(dev->stage_has_yuv_uav[stage])) {
      struct aurora_uav **uavs =
         (stage == AURORA_STAGE_CS) ? dev->cs_uavs : dev->om_uavs;
      bool any_yuv = false;
      for (UINT i = 0; i < AURORA_MAX_UAVS; ++i) {
         struct aurora_uav *u = uavs[i];
         if (!u || !u->res ||
             !aurora_is_planar_yuv_format(u->res->dxgi_format))
            continue;
         any_yuv = true;
         u->res->yuv_gpu_dirty = true;
         u->res->yuv_ever_gpu_written = true;
         UINT first = u->img_templ.u.tex.first_layer;
         UINT last = u->img_templ.u.tex.last_layer;
         UINT cnt = (last >= first) ? (last - first + 1u) : 1u;
         aurora_yuv_mark_slice_gpu_use_locked(dev, u->res, first, cnt);
      }
      if (!any_yuv)
         dev->stage_has_yuv_uav[stage] = false;
   }

   if (need_ssbo_sync) {
      UINT new_cnt =
         stage_sh ? MIN2((UINT)stage_sh->info.ssbo_count, AURORA_MAX_SSBOS) : 0u;
      UINT prev_cnt = dev->bound_ssbo_count[stage];
      UINT sync_cnt = MAX2(new_cnt, prev_cnt);
      if (sync_cnt > 0u) {
         struct pipe_shader_buffer ssbos[AURORA_MAX_SSBOS];
         memset(ssbos, 0, sync_cnt * sizeof(ssbos[0]));
         unsigned writable_mask = 0u;
         struct aurora_uav **uavs =
            (stage == AURORA_STAGE_CS) ? dev->cs_uavs : dev->om_uavs;

         for (UINT k = 0; k < new_cnt; ++k) {
            const struct aurora_sm5_ssbo_binding binding =
               stage_sh->info.ssbo_map[k];
            if (binding.kind == AURORA_SSBO_KIND_UAV) {
               if (binding.slot < AURORA_MAX_UAVS) {
                  struct aurora_uav *u = uavs[binding.slot];
                  struct pipe_resource *uav_prsrc =
                     u ? aurora_res_plane_prsrc(u->res, u->is_uv_plane) : NULL;
                  if (u && u->res && uav_prsrc && u->is_raw_or_struct) {
                     ssbos[k].buffer = uav_prsrc;
                     ssbos[k].buffer_offset = u->buf_offset;
                     ssbos[k].buffer_size = u->buf_size;
                     writable_mask |= (1u << k);
                  }
               }
            } else if (binding.kind == AURORA_SSBO_KIND_UAV_COUNTER) {
               if (binding.slot < AURORA_MAX_UAVS) {
                  struct aurora_uav *u = uavs[binding.slot];
                  if (u && u->counter_res) {
                     ssbos[k].buffer = u->counter_res;
                     ssbos[k].buffer_offset = 0u;
                     ssbos[k].buffer_size = 4u;
                     writable_mask |= (1u << k);
                  }
               }
            } else if (binding.kind == AURORA_SSBO_KIND_SRV) {
               if (binding.slot < AURORA_MAX_SRVS) {
                  struct aurora_srv *srv = dev->srvs[stage][binding.slot];
                  struct pipe_resource *srv_prsrc =
                     srv ? aurora_res_plane_prsrc(srv->res, srv->is_uv_plane)
                         : NULL;
                  if (srv && srv->res && srv_prsrc && srv->is_raw_or_struct) {
                     ssbos[k].buffer = srv_prsrc;
                     ssbos[k].buffer_offset = srv->buf_offset;
                     ssbos[k].buffer_size = srv->buf_size;
                  }
               }
            }
         }
         dev->pctx->set_shader_buffers(dev->pctx, mst, 0, sync_cnt, ssbos,
                                       writable_mask);
      }
      dev->bound_ssbo_count[stage] = new_cnt;
      dev->ssbo_dirty[stage] = false;
   }
}

void
aurora_sync_draw_state(struct aurora_device *dev)
{
   if (dev->pending_clear_count > 0u) {
      aurora_flush_pending_clears_for_stage_locked(dev, AURORA_STAGE_VS);
      if (dev->hs)
         aurora_flush_pending_clears_for_stage_locked(dev, AURORA_STAGE_HS);
      if (dev->ds)
         aurora_flush_pending_clears_for_stage_locked(dev, AURORA_STAGE_DS);
      if (dev->gs)
         aurora_flush_pending_clears_for_stage_locked(dev, AURORA_STAGE_GS);
      aurora_flush_pending_clears_for_stage_locked(dev, AURORA_STAGE_PS);
   }
   aurora_sync_framebuffer(dev);

   if (dev->vb_dirty) {
      dev->pctx->set_vertex_buffers(dev->pctx, dev->max_vb_slot, dev->vbs);
      dev->vb_dirty = false;
   }

   if (dev->velems_dirty) {
      if (dev->velems && dev->velems->count > 0u) {
         struct aurora_velems *ve = dev->velems;
         uint32_t cur_strides[PIPE_MAX_ATTRIBS];
         for (unsigned i = 0; i < ve->count; ++i) {
            unsigned slot = ve->elems[i].vertex_buffer_index;
            cur_strides[i] = (slot < AURORA_MAX_VBS) ? dev->vb_strides[slot] : 0u;
         }
         void *cso = NULL;
         for (unsigned i = 0; i < ve->cache_count; ++i) {
            if (ve->cache[i].cso &&
                memcmp(ve->cache[i].strides, cur_strides,
                       ve->count * sizeof(uint32_t)) == 0) {
               cso = ve->cache[i].cso;
               break;
            }
         }
         if (!cso) {
            struct pipe_vertex_element elems[PIPE_MAX_ATTRIBS];
            memcpy(elems, ve->elems, ve->count * sizeof(struct pipe_vertex_element));
            for (unsigned i = 0; i < ve->count; ++i)
               elems[i].src_stride = cur_strides[i];
            cso = dev->pctx->create_vertex_elements_state(dev->pctx, ve->count, elems);
            unsigned dst_idx;
            if (ve->cache_count < AURORA_VELEMS_CACHE_SLOTS) {
               dst_idx = ve->cache_count++;
            } else {
               dst_idx = ve->cache_next++ % AURORA_VELEMS_CACHE_SLOTS;
               if (ve->cache[dst_idx].cso) {
                  if (dev->bound_velems_cso == ve->cache[dst_idx].cso) {
                     dev->bound_velems_cso = NULL;
                     aurora_bind_velems_locked(dev, dev->empty_velems_cso);
                  }
                  dev->pctx->delete_vertex_elements_state(dev->pctx,
                                                          ve->cache[dst_idx].cso);
               }
            }
            ve->cache[dst_idx].cso = cso;
            memcpy(ve->cache[dst_idx].strides, cur_strides,
                   ve->count * sizeof(uint32_t));
         }
         aurora_bind_velems_locked(dev, cso);
      } else if (dev->empty_velems_cso) {
         aurora_bind_velems_locked(dev, dev->empty_velems_cso);
      }
      dev->velems_dirty = false;
   }

   /* Lower PS output .a -> .r and alpha blend/write-mask -> R channel whenever
    * any bound RTV is DXGI_FORMAT_A8_UNORM (backed by PIPE_FORMAT_R8_UNORM). */
   uint8_t a8_mask = 0u;
   for (UINT i = 0; i < dev->num_rtvs; ++i) {
      if (aurora_rtv_is_a8(dev->rtvs[i]))
         a8_mask |= (uint8_t)(1u << i);
   }

   if (dev->ps) {
      void *fs_cso = a8_mask
         ? aurora_get_ps_a8_cso_locked(dev, dev->ps, a8_mask)
         : ((dev->blend && dev->blend->uses_dual_src)
               ? aurora_get_ps_dual_src_cso_locked(dev, dev->ps)
               : dev->ps->cso);
      aurora_bind_fs_locked(dev, fs_cso);
   } else {
      if (!dev->dummy_fs_cso && dev->screen &&
          dev->screen->nir_options[MESA_SHADER_FRAGMENT]) {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_FRAGMENT,
            dev->screen->nir_options[MESA_SHADER_FRAGMENT],
            "aurora_dummy_fs");
         b.shader->info.fs.origin_upper_left = true;
         struct pipe_shader_state fso;
         memset(&fso, 0, sizeof(fso));
         fso.type = PIPE_SHADER_IR_NIR;
         fso.ir.nir = b.shader;
         aurora_shader_lock(dev);
         dev->dummy_fs_cso = dev->pctx->create_fs_state(dev->pctx, &fso);
         aurora_shader_unlock(dev);
      }
      aurora_bind_fs_locked(dev, dev->dummy_fs_cso);
   }

   /* Ensure default blend / dsa / rast are bound; when no DSV is bound, ALWAYS
    * bind no_depth_dsa_cso because G17G refuses depth_enabled=1 without zsbuf. */
   if (dev->blend && dev->blend->cso) {
      void *blend_cso = a8_mask
         ? aurora_get_blend_a8_cso_locked(dev, dev->blend, a8_mask)
         : dev->blend->cso;
      aurora_bind_blend_locked(dev, blend_cso);
   } else {
      if (!dev->default_blend_cso) {
         struct pipe_blend_state def;
         memset(&def, 0, sizeof(def));
         def.rt[0].colormask = PIPE_MASK_RGBA;
         dev->default_blend_cso = dev->pctx->create_blend_state(dev->pctx, &def);
      }
      aurora_bind_blend_locked(dev, dev->default_blend_cso);
   }
   if (!dev->dsv) {
      if (dev->no_depth_dsa_cso)
         aurora_bind_dsa_locked(dev, dev->no_depth_dsa_cso);
   } else {
      unsigned ro_bits = dev->dsv->flags & 0x3u;
      void *dsa_cso = ro_bits
         ? aurora_get_dsa_ro_cso_locked(dev, dev->dsa, ro_bits)
         : ((dev->dsa && dev->dsa->cso) ? dev->dsa->cso : dev->default_dsa_cso);
      if (dsa_cso)
         aurora_bind_dsa_locked(dev, dsa_cso);
   }
   bool discard_rast =
      (dev->gs && dev->gs->so_no_rasterized_stream) ||
      (!dev->ps && dev->num_rtvs == 0u && !dev->dsv && dev->num_so_targets > 0u);
   if (discard_rast) {
      if (!dev->so_discard_rast_cso) {
         struct pipe_rasterizer_state rdis;
         memset(&rdis, 0, sizeof(rdis));
         rdis.flatshade_first = 1;
         rdis.clip_halfz = 1;
         rdis.half_pixel_center = 1;
         rdis.depth_clip_near = 1;
         rdis.depth_clip_far = 1;
         rdis.cull_face = PIPE_FACE_NONE;
         rdis.fill_front = PIPE_POLYGON_MODE_FILL;
         rdis.fill_back = PIPE_POLYGON_MODE_FILL;
         rdis.multisample = 1;
         rdis.rasterizer_discard = 1;
         rdis.line_width = 1.0f;
         rdis.point_size = 1.0f;
         dev->so_discard_rast_cso =
            dev->pctx->create_rasterizer_state(dev->pctx, &rdis);
      }
      aurora_bind_rast_locked(dev, dev->so_discard_rast_cso);
   } else if (dev->rast && dev->rast->cso) {
      aurora_bind_rast_locked(dev, aurora_get_rast_cso_locked(dev, dev->rast));
   } else if (dev->default_rast_cso) {
      aurora_bind_rast_locked(dev, dev->default_rast_cso);
   }

   if (dev->gs && dev->gs->is_so_passthrough) {
      void *pt_cso = aurora_get_so_passthrough_gs_cso_locked(dev, dev->gs,
                                                             dev->pipe_prim);
      aurora_bind_gs_locked(dev, pt_cso);
   } else {
      aurora_bind_gs_locked(dev, dev->gs ? dev->gs->cso : NULL);
   }
   if (dev->gs && dev->gs->has_so_decls)
      dev->so_draw_seq++;
   if (dev->ps)
      dev->ps_draw_seq++;

   aurora_sync_stage_resources(dev, AURORA_STAGE_VS);
   if (dev->hs)
      aurora_sync_stage_resources(dev, AURORA_STAGE_HS);
   if (dev->ds)
      aurora_sync_stage_resources(dev, AURORA_STAGE_DS);
   if (dev->gs)
      aurora_sync_stage_resources(dev, AURORA_STAGE_GS);
   aurora_sync_stage_resources(dev, AURORA_STAGE_PS);

   if (unlikely(dev->has_yuv_rtv)) {
      bool any_yuv = false;
      for (UINT i = 0; i < dev->num_rtvs; ++i) {
         struct aurora_rtv *rtv = dev->rtvs[i];
         if (!rtv || !rtv->res ||
             !aurora_is_planar_yuv_format(rtv->res->dxgi_format))
            continue;
         any_yuv = true;
         rtv->res->yuv_gpu_dirty = true;
         rtv->res->yuv_ever_gpu_written = true;
         UINT first = rtv->surf.first_layer;
         UINT last = rtv->surf.last_layer;
         UINT cnt = (last >= first) ? (last - first + 1u) : 1u;
         aurora_yuv_mark_slice_gpu_use_locked(dev, rtv->res, first, cnt);
      }
      if (!any_yuv)
         dev->has_yuv_rtv = false;
   }
}

static inline void
aurora_post_draw_barrier_locked(struct aurora_device *dev)
{
   if ((dev->has_om_uavs || dev->num_so_targets > 0u) &&
       dev->pctx->memory_barrier) {
      dev->pctx->memory_barrier(dev->pctx, PIPE_BARRIER_ALL);
   }
}

/* =========================================================================
 * Fullscreen 1:1 Linear Surface Copy Fast-Path (Compute Blit)
 * ========================================================================= */
static bool
aurora_try_fullscreen_copy_blit_locked(struct aurora_device *dev,
                                       UINT vertex_count, UINT instance_count,
                                       UINT start_vertex, UINT start_instance)
{
   if (vertex_count != 3u || instance_count != 1u ||
       start_vertex != 0u || start_instance != 0u ||
       dev->pipe_prim != MESA_PRIM_TRIANGLES)
      return false;

   if (!dev->vs || !dev->vs->is_fullscreen_tri_copy ||
       !dev->ps || !dev->ps->is_point_copy_t0 ||
       dev->gs || dev->hs || dev->ds ||
       dev->num_so_targets != 0u || dev->has_om_uavs ||
       dev->active_oq || dev->predication_active)
      return false;

   if (dev->num_rtvs != 1u || !dev->rtvs[0] || dev->dsv)
      return false;
   struct aurora_rtv *rtv = dev->rtvs[0];
   if (rtv->is_uv_plane || rtv->dim != D3D10DDIRESOURCE_TEXTURE2D ||
       !rtv->res || !rtv->res->prsrc ||
       rtv->surf.level != 0 || rtv->surf.first_layer != 0 ||
       rtv->surf.last_layer != 0)
      return false;

   struct aurora_srv *srv = dev->srvs[AURORA_STAGE_PS][0];
   if (!srv || srv->is_uv_plane || srv->is_raw_or_struct ||
       srv->dim != D3D10DDIRESOURCE_TEXTURE2D ||
       !srv->res || !srv->res->prsrc || srv->res == rtv->res ||
       srv->res->min_lod > 0.0f ||
       srv->templ.u.tex.first_level != 0 || srv->templ.u.tex.last_level != 0 ||
       srv->templ.u.tex.first_layer != 0 || srv->templ.u.tex.last_layer != 0 ||
       srv->templ.swizzle_r != PIPE_SWIZZLE_X ||
       srv->templ.swizzle_g != PIPE_SWIZZLE_Y ||
       srv->templ.swizzle_b != PIPE_SWIZZLE_Z ||
       srv->templ.swizzle_a != PIPE_SWIZZLE_W)
      return false;

   /* Target shared/primary linear presentation surfaces so tiled 3D passes
    * never take a detour through u_blitter. */
   if (!(rtv->res->is_primary || rtv->res->is_shared) ||
       !(srv->res->is_primary || srv->res->is_shared))
      return false;

   struct pipe_resource *dst_res = rtv->res->prsrc;
   struct pipe_resource *src_res = srv->res->prsrc;
   if (dst_res->target != PIPE_TEXTURE_2D || src_res->target != PIPE_TEXTURE_2D ||
       dst_res->nr_samples > 1 || src_res->nr_samples > 1 ||
       dst_res->width0 == 0 || dst_res->height0 == 0 ||
       dst_res->width0 != src_res->width0 || dst_res->height0 != src_res->height0)
      return false;

   enum pipe_format dst_fmt = rtv->surf.format;
   enum pipe_format src_fmt = srv->templ.format;
   if (util_format_is_srgb(dst_fmt) || util_format_is_srgb(src_fmt) ||
       dst_fmt != util_format_linear(dst_res->format) ||
       src_fmt != util_format_linear(src_res->format))
      return false;
   const bool same_fmt = (dst_fmt == src_fmt);
   const bool rb_swap =
      (src_fmt == PIPE_FORMAT_R8G8B8A8_UNORM &&
       dst_fmt == PIPE_FORMAT_B8G8R8A8_UNORM) ||
      (src_fmt == PIPE_FORMAT_B8G8R8A8_UNORM &&
       dst_fmt == PIPE_FORMAT_R8G8B8A8_UNORM);
   if (!same_fmt && !rb_swap)
      return false;

   if (!dev->rast || dev->rast->scissor_enable ||
       dev->rast->state.cull_face != PIPE_FACE_NONE ||
       dev->rast->state.fill_front != PIPE_POLYGON_MODE_FILL ||
       dev->rast->state.fill_back != PIPE_POLYGON_MODE_FILL ||
       dev->rast->state.rasterizer_discard ||
       dev->rast->state.clip_plane_enable != 0u)
      return false;

   if (dev->sample_mask != 0xffffffffu)
      return false;
   if (dev->blend) {
      if (dev->blend->state.alpha_to_coverage ||
          dev->blend->state.logicop_enable ||
          dev->blend->state.rt[0].blend_enable ||
          dev->blend->state.rt[0].colormask != PIPE_MASK_RGBA)
         return false;
   }

   if (dev->num_viewports < 1u)
      return false;
   const float half_w = 0.5f * (float)dst_res->width0;
   const float half_h = 0.5f * (float)dst_res->height0;
   if (dev->viewports[0].scale[0] != half_w ||
       dev->viewports[0].scale[1] != -half_h ||
       dev->viewports[0].translate[0] != half_w ||
       dev->viewports[0].translate[1] != half_h)
      return false;

   aurora_flush_pending_clears_for_res_locked(dev, srv->res);
   aurora_cancel_pending_clears_for_res_locked(dev, rtv->res);

   struct pipe_blit_info blit;
   memset(&blit, 0, sizeof(blit));
   blit.dst.resource = dst_res;
   blit.dst.level = 0;
   blit.dst.format = dst_fmt;
   blit.dst.box.width = (int)dst_res->width0;
   blit.dst.box.height = (int)dst_res->height0;
   blit.dst.box.depth = 1;
   blit.src.resource = src_res;
   blit.src.level = 0;
   blit.src.format = src_fmt;
   blit.src.box.width = (int)src_res->width0;
   blit.src.box.height = (int)src_res->height0;
   blit.src.box.depth = 1;
   blit.mask = PIPE_MASK_RGBA;
   blit.filter = PIPE_TEX_FILTER_NEAREST;

   dev->pctx->blit(dev->pctx, &blit);
   dev->ps_draw_seq++;
   dev->has_unflushed_work = true;
   return true;
}

/* =========================================================================
 * Draw & Dispatch Entrypoints
 * ========================================================================= */
void APIENTRY
aurora_DrawInstanced(D3D10DDI_HDEVICE hDevice, UINT VertexCountPerInstance,
                     UINT InstanceCount, UINT StartVertexLocation,
                     UINT StartInstanceLocation)
{
   AGX_PERF_SITE_SCOPE(AGX_PERF_SITE_DRAW);
   struct aurora_device *dev = (struct aurora_device *)hDevice.pDrvPrivate;
   if (!dev || !dev->pctx || VertexCountPerInstance == 0u || InstanceCount == 0u)
      return;

   aurora_lock(dev);
   if (aurora_try_fullscreen_copy_blit_locked(dev, VertexCountPerInstance,
                                              InstanceCount, StartVertexLocation,
                                              StartInstanceLocation)) {
      aurora_unlock(dev);
      aurora_maybe_amortized_processing(dev);
      return;
   }
   aurora_sync_draw_state(dev);
   struct pipe_draw_info info;
   memset(&info, 0, sizeof(info));
   info.mode = dev->pipe_prim;
   info.index_size = 0;
   info.start_instance = StartInstanceLocation;
   info.instance_count = InstanceCount;
   struct pipe_draw_start_count_bias draw = {
      .start = StartVertexLocation,
      .count = VertexCountPerInstance,
      .index_bias = 0,
   };
   dev->pctx->draw_vbo(dev->pctx, &info, 0, NULL, &draw, 1);
   aurora_post_draw_barrier_locked(dev);
   dev->has_unflushed_work = true;
   aurora_oq_on_draw_locked(dev);
   aurora_unlock(dev);
   aurora_maybe_amortized_processing(dev);
}

void APIENTRY
aurora_Draw(D3D10DDI_HDEVICE hDevice, UINT VertexCount, UINT StartVertexLocation)
{
   AGX_PERF_SITE_SCOPE(AGX_PERF_SITE_DRAW);
   aurora_DrawInstanced(hDevice, VertexCount, 1u, StartVertexLocation, 0u);
}

static inline bool
aurora_prim_is_strip(enum mesa_prim prim)
{
   switch (prim) {
   case MESA_PRIM_LINE_STRIP:
   case MESA_PRIM_TRIANGLE_STRIP:
   case MESA_PRIM_LINE_STRIP_ADJACENCY:
   case MESA_PRIM_TRIANGLE_STRIP_ADJACENCY:
      return true;
   default:
      return false;
   }
}

void APIENTRY
aurora_DrawIndexedInstanced(D3D10DDI_HDEVICE hDevice, UINT IndexCountPerInstance,
                            UINT InstanceCount, UINT StartIndexLocation,
                            INT BaseVertexLocation, UINT StartInstanceLocation)
{
   AGX_PERF_SITE_SCOPE(AGX_PERF_SITE_DRAW);
   struct aurora_device *dev = (struct aurora_device *)hDevice.pDrvPrivate;
   if (!dev || !dev->pctx || !dev->ib_res || !dev->ib_res->prsrc ||
       IndexCountPerInstance == 0u || InstanceCount == 0u)
      return;

   unsigned idx_size = (dev->ib_format == DXGI_FORMAT_R32_UINT) ? 4u : 2u;

   aurora_lock(dev);
   aurora_sync_draw_state(dev);
   struct pipe_draw_info info;
   memset(&info, 0, sizeof(info));
   info.mode = dev->pipe_prim;
   info.index_size = (uint16_t)idx_size;
   info.index.resource = dev->ib_res->prsrc;
   info.primitive_restart = aurora_prim_is_strip(dev->pipe_prim);
   info.restart_index = (idx_size == 4u) ? 0xffffffffu : 0xffffu;
   info.start_instance = StartInstanceLocation;
   info.instance_count = InstanceCount;
   struct pipe_draw_start_count_bias draw = {
      .start = StartIndexLocation + (dev->ib_offset / idx_size),
      .count = IndexCountPerInstance,
      .index_bias = BaseVertexLocation,
   };
   dev->pctx->draw_vbo(dev->pctx, &info, 0, NULL, &draw, 1);
   aurora_post_draw_barrier_locked(dev);
   dev->has_unflushed_work = true;
   aurora_oq_on_draw_locked(dev);
   aurora_unlock(dev);
   aurora_maybe_amortized_processing(dev);
}

void APIENTRY
aurora_DrawIndexed(D3D10DDI_HDEVICE hDevice, UINT IndexCount,
                   UINT StartIndexLocation, INT BaseVertexLocation)
{
   AGX_PERF_SITE_SCOPE(AGX_PERF_SITE_DRAW);
   aurora_DrawIndexedInstanced(hDevice, IndexCount, 1u, StartIndexLocation,
                               BaseVertexLocation, 0u);
}

void APIENTRY
aurora_DrawAuto(D3D10DDI_HDEVICE hDevice)
{
   AGX_PERF_SITE_SCOPE(AGX_PERF_SITE_DRAW);
   struct aurora_device *dev = (struct aurora_device *)hDevice.pDrvPrivate;
   if (!dev || !dev->pctx || !dev->so_targets[0])
      return;

   aurora_lock(dev);
   if (dev->pctx->memory_barrier)
      dev->pctx->memory_barrier(dev->pctx, PIPE_BARRIER_ALL);
   aurora_sync_draw_state(dev);
   struct pipe_draw_info info;
   memset(&info, 0, sizeof(info));
   info.mode = dev->pipe_prim;
   info.instance_count = 1;
   struct pipe_draw_indirect_info ind;
   memset(&ind, 0, sizeof(ind));
   ind.count_from_stream_output = dev->so_targets[0];
   struct pipe_draw_start_count_bias draw = {0};
   dev->pctx->draw_vbo(dev->pctx, &info, 0, &ind, &draw, 1);
   aurora_post_draw_barrier_locked(dev);
   dev->has_unflushed_work = true;
   aurora_oq_on_draw_locked(dev);
   aurora_unlock(dev);
   aurora_maybe_amortized_processing(dev);
}

void APIENTRY
aurora_DrawInstancedIndirect(D3D10DDI_HDEVICE hDevice,
                             D3D10DDI_HRESOURCE hBufferForArgs,
                             UINT AlignedByteOffsetForArgs)
{
   AGX_PERF_SITE_SCOPE(AGX_PERF_SITE_DRAW);
   struct aurora_device *dev = (struct aurora_device *)hDevice.pDrvPrivate;
   struct aurora_resource *arg = (struct aurora_resource *)hBufferForArgs.pDrvPrivate;
   if (!dev || !dev->pctx || !arg || !arg->prsrc)
      return;

   aurora_lock(dev);
   if (dev->pctx->memory_barrier)
      dev->pctx->memory_barrier(dev->pctx, PIPE_BARRIER_ALL);
   aurora_sync_draw_state(dev);
   struct pipe_draw_info info;
   memset(&info, 0, sizeof(info));
   info.mode = dev->pipe_prim;
   info.instance_count = 1;
   struct pipe_draw_indirect_info ind;
   memset(&ind, 0, sizeof(ind));
   ind.buffer = arg->prsrc;
   ind.offset = AlignedByteOffsetForArgs;
   ind.draw_count = 1;
   struct pipe_draw_start_count_bias draw = {0};
   dev->pctx->draw_vbo(dev->pctx, &info, 0, &ind, &draw, 1);
   aurora_post_draw_barrier_locked(dev);
   dev->has_unflushed_work = true;
   aurora_oq_on_draw_locked(dev);
   aurora_unlock(dev);
   aurora_maybe_amortized_processing(dev);
}

void APIENTRY
aurora_DrawIndexedInstancedIndirect(D3D10DDI_HDEVICE hDevice,
                                    D3D10DDI_HRESOURCE hBufferForArgs,
                                    UINT AlignedByteOffsetForArgs)
{
   AGX_PERF_SITE_SCOPE(AGX_PERF_SITE_DRAW);
   struct aurora_device *dev = (struct aurora_device *)hDevice.pDrvPrivate;
   struct aurora_resource *arg = (struct aurora_resource *)hBufferForArgs.pDrvPrivate;
   if (!dev || !dev->pctx || !arg || !arg->prsrc ||
       !dev->ib_res || !dev->ib_res->prsrc)
      return;

   unsigned idx_size = (dev->ib_format == DXGI_FORMAT_R32_UINT) ? 4u : 2u;
   aurora_lock(dev);
   if (dev->pctx->memory_barrier)
      dev->pctx->memory_barrier(dev->pctx, PIPE_BARRIER_ALL);
   aurora_sync_draw_state(dev);
   struct pipe_resource *ib_prsrc = dev->ib_res->prsrc;
   struct pipe_resource *tmp_ib = NULL;
   if (dev->ib_offset > 0u && dev->ib_offset < dev->ib_res->width && dev->screen) {
      /* Gallium indirect indexed draws have no index buffer byte-offset field;
       * copy the shifted tail into a temporary GPU buffer so StartIndexLocation
       * in the indirect args buffer indexes from dev->ib_offset! */
      UINT tail_sz = dev->ib_res->width - dev->ib_offset;
      tmp_ib = pipe_buffer_create(dev->screen, PIPE_BIND_INDEX_BUFFER,
                                  PIPE_USAGE_STREAM, tail_sz);
      if (tmp_ib) {
         struct pipe_box box = {
            .x = (int)dev->ib_offset, .y = 0, .z = 0,
            .width = (int)tail_sz, .height = 1, .depth = 1,
         };
         dev->pctx->resource_copy_region(dev->pctx, tmp_ib, 0, 0, 0, 0,
                                         ib_prsrc, 0, &box);
         ib_prsrc = tmp_ib;
      }
   }
   struct pipe_draw_info info;
   memset(&info, 0, sizeof(info));
   info.mode = dev->pipe_prim;
   info.index_size = (uint16_t)idx_size;
   info.index.resource = ib_prsrc;
   info.primitive_restart = aurora_prim_is_strip(dev->pipe_prim);
   info.restart_index = (idx_size == 4u) ? 0xffffffffu : 0xffffu;
   info.instance_count = 1;
   struct pipe_draw_indirect_info ind;
   memset(&ind, 0, sizeof(ind));
   ind.buffer = arg->prsrc;
   ind.offset = AlignedByteOffsetForArgs;
   ind.draw_count = 1;
   struct pipe_draw_start_count_bias draw = {0};
   dev->pctx->draw_vbo(dev->pctx, &info, 0, &ind, &draw, 1);
   if (tmp_ib)
      pipe_resource_reference(&tmp_ib, NULL);
   aurora_post_draw_barrier_locked(dev);
   dev->has_unflushed_work = true;
   aurora_oq_on_draw_locked(dev);
   aurora_unlock(dev);
   aurora_maybe_amortized_processing(dev);
}

void APIENTRY
aurora_Dispatch(D3D10DDI_HDEVICE hDevice, UINT ThreadGroupCountX,
                UINT ThreadGroupCountY, UINT ThreadGroupCountZ)
{
   AGX_PERF_SITE_SCOPE(AGX_PERF_SITE_DRAW);
   struct aurora_device *dev = (struct aurora_device *)hDevice.pDrvPrivate;
   if (!dev || !dev->pctx || !dev->cs ||
       ThreadGroupCountX == 0u || ThreadGroupCountY == 0u || ThreadGroupCountZ == 0u)
      return;

   aurora_lock(dev);
   aurora_sync_stage_resources(dev, AURORA_STAGE_CS);
   struct pipe_grid_info grid;
   memset(&grid, 0, sizeof(grid));
   grid.block[0] = MAX2(dev->cs->info.workgroup_size[0], 1u);
   grid.block[1] = MAX2(dev->cs->info.workgroup_size[1], 1u);
   grid.block[2] = MAX2(dev->cs->info.workgroup_size[2], 1u);
   grid.grid[0] = ThreadGroupCountX;
   grid.grid[1] = ThreadGroupCountY;
   grid.grid[2] = ThreadGroupCountZ;
   dev->pctx->launch_grid(dev->pctx, &grid);
   if (dev->pctx->memory_barrier)
      dev->pctx->memory_barrier(dev->pctx, PIPE_BARRIER_ALL);
   dev->has_unflushed_work = true;
   aurora_unlock(dev);
   aurora_maybe_amortized_processing(dev);
}

void APIENTRY
aurora_DispatchIndirect(D3D10DDI_HDEVICE hDevice,
                        D3D10DDI_HRESOURCE hBufferForArgs,
                        UINT AlignedByteOffsetForArgs)
{
   AGX_PERF_SITE_SCOPE(AGX_PERF_SITE_DRAW);
   struct aurora_device *dev = (struct aurora_device *)hDevice.pDrvPrivate;
   struct aurora_resource *arg = (struct aurora_resource *)hBufferForArgs.pDrvPrivate;
   if (!dev || !dev->pctx || !dev->cs || !arg || !arg->prsrc)
      return;

   aurora_lock(dev);
   if (dev->pctx->memory_barrier)
      dev->pctx->memory_barrier(dev->pctx, PIPE_BARRIER_ALL);
   aurora_sync_stage_resources(dev, AURORA_STAGE_CS);
   struct pipe_grid_info grid;
   memset(&grid, 0, sizeof(grid));
   grid.block[0] = MAX2(dev->cs->info.workgroup_size[0], 1u);
   grid.block[1] = MAX2(dev->cs->info.workgroup_size[1], 1u);
   grid.block[2] = MAX2(dev->cs->info.workgroup_size[2], 1u);
   grid.indirect = arg->prsrc;
   grid.indirect_offset = AlignedByteOffsetForArgs;
   dev->pctx->launch_grid(dev->pctx, &grid);
   if (dev->pctx->memory_barrier)
      dev->pctx->memory_barrier(dev->pctx, PIPE_BARRIER_ALL);
   dev->has_unflushed_work = true;
   aurora_unlock(dev);
   aurora_maybe_amortized_processing(dev);
}
