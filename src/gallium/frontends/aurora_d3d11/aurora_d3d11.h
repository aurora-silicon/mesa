/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * Native Direct3D 11 / WDDM 2.0 / DXGI 1.5 User-Mode Display Driver
 * directly backed by Mesa Gallium Asahi (Apple Silicon AGX3+).
 */
#pragma once

#ifndef AURORA_D3D11_HOST_TEST_SHIM
#include <windows.h>
#include <winternl.h>
#include <d3dkmthk.h>

#define __D3D10EFFECT_H__
#include <d3d10umddi.h>
#include <dxgiddi.h>
#endif

/* Avoid Win32 macro clashes with Mesa/Gallium headers. */
#undef min
#undef max
#undef near
#undef far
#undef ERROR
#undef Yield

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "pipe/p_context.h"
#include "pipe/p_defines.h"
#include "pipe/p_screen.h"
#include "pipe/p_state.h"
#include "util/format/u_format.h"
#include "util/u_inlines.h"
#include "util/u_math.h"
#include "aurora/lib/agx_d3dkmt.h"
#include "gallium/drivers/aurora/agx_public.h"
#include "aurora/lib/agx_perfstats.h"

extern bool agx_d3dkmt_enumerate_adapters(struct agx_kmt_luid *out,
                                          uint32_t capacity, uint32_t *count);
extern bool agx_d3dkmt_enumerate_adapters_ex(
   struct agx_d3dkmt_adapter_desc *out, uint32_t capacity, uint32_t *count);
extern bool agx_d3dkmt_adapter_identity_matches(
   const struct agx_d3dkmt_adapter_desc *cand, uint32_t chip_id,
   uint32_t gpu_generation, uint32_t gpu_variant, uint32_t gpu_revision);
extern bool agx_d3dkmt_resolve_unique_adapter_luid(
   const struct agx_d3dkmt_adapter_desc *descs, uint32_t count,
   uint32_t chip_id, uint32_t gpu_generation, uint32_t gpu_variant,
   uint32_t gpu_revision, struct agx_kmt_luid *luid_out);
extern bool agx_d3dkmt_adapter_matches_luid_or_identity(
   const struct agx_d3dkmt_adapter_desc *cand, bool has_luid,
   struct agx_kmt_luid luid, bool has_identity, uint32_t chip_id,
   uint32_t gpu_generation, uint32_t gpu_variant, uint32_t gpu_revision);
extern uint32_t agx_d3dkmt_d3d11_gpuva_bits(bool has_identity,
                                            uint32_t gpu_generation);

#include "sm5_to_nir.h"

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * AppleAgxWddm KMD ABI constants (exact mirror of core/agxw_contract.h &
 * core/agxw_agreement.h; verified by _Static_assert).
 * ========================================================================= */
#define AURORA_AGXW_ADAPTER_IDENTITY_MAGIC    0x57584741u /* 'AGXW' */
#define AURORA_AGXW_ADAPTER_IDENTITY_VERSION  1u
#define AURORA_AGXW_FEAT_VIDEO_PLANE          (UINT64_C(1) << 54)
#define AURORA_AGXW_FEAT_D3D11_TEST           (UINT64_C(1) << 59)
#define AURORA_AGXW_FEAT_D3D11_PRESENT        (UINT64_C(1) << 60)
#define AURORA_AGXW_FEAT_D3D11_ALL            (UINT64_C(1) << 61)
#define AURORA_AGXW_FEAT_D3D11_UMD            (UINT64_C(1) << 62)
#define AURORA_AGXW_FEAT_GATE_POLICY          (UINT64_C(1) << 63)
#define AURORA_AGXW_RESOURCE_PRIVATE_VERSION  1u
#define AURORA_AGXW_ALLOC_PRIVATE_VERSION     1u
#define AURORA_AGXW_CONTEXT_PRIVATE_VERSION   1u

#define AURORA_AGXW_WDDM_LARGE_PAGE_BITS      16u
#define AURORA_AGXW_WDDM_LARGE_PAGE_SIZE      (1ull << 16)
#define AURORA_AGXW_WDDM_LARGE_PAGE_MASK      (AURORA_AGXW_WDDM_LARGE_PAGE_SIZE - 1ull)

#define AURORA_AGXW_ALLOC_WRITEBACK           (1u << 0)
#define AURORA_AGXW_ALLOC_VM_PRIVATE          (1u << 1)
#define AURORA_AGXW_ALLOC_SHAREABLE           (1u << 2)
#define AURORA_AGXW_ALLOC_NO_CPU_MAP          (1u << 4)
#define AURORA_AGXW_ALLOC_PRIMARY             (1u << 5)
#define AURORA_AGXW_ALLOC_PITCH_ALIGN128      (1u << 6)
#define AURORA_AGXW_ALLOC_DIRECT_SCANOUT      (1u << 9)
#define AURORA_AGXW_ALLOC_LINEAR_TIGHT        (1u << 10)
#define AURORA_AGXW_ALLOC_EXPLICIT_CPU_SYNC   (1u << 11)

#define AURORA_AGXW_STANDARD_DESC_TAG         UINT64_C(0xa7)
#define AURORA_AGXW_STANDARD_DESC_DIM_MASK    UINT32_C(0x000fffff)
#define AURORA_AGXW_STANDARD_DESC_FORMAT_MASK UINT32_C(0x0000ffff)

#define AURORA_AGXW_CONTEXT_FLAG_VA_INTERLOCK (1u << 0)
#define AURORA_AGXW_PRIORITY_MEDIUM           1u
#define AURORA_AGXW_VM_USER_START             UINT64_C(0x0000000100000000)
#define AURORA_AGXW_42BIT_USC_EXEC_BASE       UINT64_C(0x0000010000000000)

#define AURORA_AGXW_SWITCH_ON                 0x4631334Au /* 'J13F' */

struct aurora_agxw_adapter_identity {
   uint32_t magic;
   uint32_t version;
   uint32_t struct_size;
   uint32_t chip_id;
   uint32_t gpu_generation;
   uint32_t gpu_variant;
   uint32_t gpu_revision;
   uint32_t contract_version;
   uint64_t features;
   uint32_t params_blob_size;
   uint32_t submit_private_max_version;
};
_Static_assert(sizeof(struct aurora_agxw_adapter_identity) == 48, "identity size");

struct aurora_agxw_alloc_private {
   uint32_t version;
   uint32_t struct_size;
   uint64_t size;
   uint32_t flags;
   uint32_t align_log2;
   uint64_t reserved;
};
_Static_assert(sizeof(struct aurora_agxw_alloc_private) == 32, "alloc_private size");

struct aurora_agxw_resource_private {
   uint32_t version;
   uint32_t struct_size;
   uint32_t allocation_count;
   uint32_t flags;
};
_Static_assert(sizeof(struct aurora_agxw_resource_private) == 16, "resource_private size");

struct aurora_agxw_context_private {
   uint32_t version;
   uint32_t struct_size;
   uint32_t priority;
   uint32_t flags;
   uint64_t usc_exec_base;
};
_Static_assert(sizeof(struct aurora_agxw_context_private) == 24, "context_private size");

/* In-process bridge struct passed to agx_screen_create_d3dkmt(); matches
 * agx_d3dkmt_bridge.c::AuroraGpuBridge ABI v4 bit-for-bit. */
#define AURORA_GPU_BRIDGE_ABI_VERSION 4u
struct aurora_gpu_bridge_v4 {
   unsigned int struct_size;
   unsigned int abi_version;
   const void *callbacks;
   void *hRTDevice;
   const volatile long *alive;
   unsigned long alive_value;
   volatile long *in_flight;
   void *hRTAdapter;
   const void *query_adapter_info;
};

static inline uint32_t
aurora_agxw_alloc_pitch_bpp(uint32_t width, uint32_t bpp, uint32_t flags)
{
   const uint32_t pitch = width * bpp;
   return (flags & AURORA_AGXW_ALLOC_PITCH_ALIGN128)
             ? ((pitch + 127u) & ~127u)
             : pitch;
}

static inline uint32_t
aurora_agxw_alloc_pitch(uint32_t width, uint32_t flags)
{
   return aurora_agxw_alloc_pitch_bpp(width, 4u, flags);
}

static inline int
aurora_agxw_standard_desc_pack(uint32_t width, uint32_t height,
                               uint32_t d3d_fmt, uint64_t *out)
{
   if (!out || width == 0 || height == 0 ||
       width > AURORA_AGXW_STANDARD_DESC_DIM_MASK ||
       height > AURORA_AGXW_STANDARD_DESC_DIM_MASK ||
       d3d_fmt == 0 || d3d_fmt > AURORA_AGXW_STANDARD_DESC_FORMAT_MASK)
      return -1;
   *out = (AURORA_AGXW_STANDARD_DESC_TAG << 56) |
          ((uint64_t)(d3d_fmt & AURORA_AGXW_STANDARD_DESC_FORMAT_MASK) << 40) |
          ((uint64_t)(height & AURORA_AGXW_STANDARD_DESC_DIM_MASK) << 20) |
          (uint64_t)(width & AURORA_AGXW_STANDARD_DESC_DIM_MASK);
   return 0;
}

static inline int
aurora_agxw_standard_desc_unpack(uint64_t desc, uint32_t *width,
                                 uint32_t *height, uint32_t *d3d_fmt)
{
   if ((desc >> 56) != AURORA_AGXW_STANDARD_DESC_TAG)
      return -1;
   uint32_t w = (uint32_t)(desc & AURORA_AGXW_STANDARD_DESC_DIM_MASK);
   uint32_t h = (uint32_t)((desc >> 20) & AURORA_AGXW_STANDARD_DESC_DIM_MASK);
   uint32_t f = (uint32_t)((desc >> 40) & AURORA_AGXW_STANDARD_DESC_FORMAT_MASK);
   if (w == 0 || h == 0 || f == 0)
      return -1;
   if (width) *width = w;
   if (height) *height = h;
   if (d3d_fmt) *d3d_fmt = f;
   return 0;
}

/* =========================================================================
 * Driver Object Types
 * ========================================================================= */
#define AURORA_MAX_RTVS        8u
#define AURORA_MAX_SRVS        128u
#define AURORA_MAX_SAMPLERS    16u
#define AURORA_MAX_CBS         14u
#define AURORA_MAX_VBS         32u
#define AURORA_MAX_VIEWPORTS   16u
#define AURORA_MAX_SCISSORS    16u
#define AURORA_MAX_UAVS        64u
#define AURORA_STAGE_COUNT     6u /* VS, PS, GS, HS, DS, CS */
#define AURORA_YUV_MAX_TRACKED_SLICES 64u
#define AURORA_SUBMIT_FENCE_RING      16u

enum aurora_stage {
   AURORA_STAGE_VS = 0,
   AURORA_STAGE_PS = 1,
   AURORA_STAGE_GS = 2,
   AURORA_STAGE_HS = 3,
   AURORA_STAGE_DS = 4,
   AURORA_STAGE_CS = 5,
};

struct aurora_adapter {
   D3D10DDI_HRTADAPTER hRTAdapter;
   PFND3DDDI_QUERYADAPTERINFOCB query_adapter_info;
   struct aurora_agxw_adapter_identity identity;
   bool identity_valid;
   struct agx_kmt_luid luid;
   bool luid_valid;
};

struct aurora_resource {
   struct pipe_resource *prsrc;
   uint64_t gen; /* bumped on RotateResourceIdentities */

   D3D10DDIRESOURCE_TYPE dim;
   DXGI_FORMAT dxgi_format;
   enum pipe_format pipe_format;
   UINT width;
   UINT height;
   UINT depth;
   UINT mip_levels;
   UINT array_size;
   UINT sample_count;
   UINT bind_flags;
   UINT misc_flags;
   UINT usage;
   UINT map_flags;
   UINT structure_stride;

   D3D10DDI_HRTRESOURCE hRTResource;
   D3DKMT_HANDLE hKMResource;
   D3DKMT_HANDLE hKMAllocation;
   uint64_t alloc_size;
   uint32_t row_pitch;
   bool is_primary;
   bool is_direct_scanout;
   bool rotates; /* a buffer of the flip model */
   bool is_shared;
   bool owns_km_resource;

   /* Active CPU Map transfers, indexed by subresource. */
   struct pipe_transfer **transfers;
   UINT num_subresources;

   /* D24_UNORM_S8_UINT-family textures live on the GPU as
    * Z32_FLOAT_S8X24_UINT (AGX has no Z24). CPU Map exposes the D3D packed
    * 32-bit layout (depth bits 0-23, stencil bits 24-31) through a
    * per-subresource shadow, repacked on Map and written back on Unmap.
    * Indexed by subresource; NULL when no such map is active. */
   uint8_t **d24_shadow;
   uint8_t **d24_gpu_ptr;

   /* CPU-shadowed fast path for small pure constant buffers (uploaded into
    * Gallium's persistent const_uploader ring on Draw/Dispatch instead of
    * allocating/shadowing per-update 16 KiB D3DKMT GPU BOs). Also reused for
    * CPU-side D3D11VA video decoder buffers (D3D11_DDI_BIND_DECODER). */
   uint8_t *cb_cpu;
   uint64_t cb_ver;
   struct pipe_resource *cb_gpu_buf;
   unsigned cb_gpu_off;
   unsigned cb_gpu_src_off;
   unsigned cb_gpu_src_sz;
   uint64_t cb_gpu_ver;
   bool cb_mapped_write;

   /* Planar YUV surface backing (DXGI_FORMAT_NV12 / DXGI_FORMAT_P010):
    * GPU-backed Y plane in prsrc (R8/R16) and UV plane in yuv_uv_prsrc
    * (R8G8/R16G16), plus optional lazy linear CPU shadow for staging/Map. */
   struct pipe_resource *yuv_uv_prsrc;

   /* Lazy 1x linear shareable resolve surface for MSAA Blt-model windowed
    * swapchains (DXGI_SWAP_EFFECT_DISCARD with SampleDesc.Count > 1 and
    * hDstResource == NULL), backed by hKMAllocation on hRTResource. */
   struct pipe_resource *blt_resolve_prsrc;
   uint8_t *yuv_cpu;
   uint32_t yuv_row_pitch;
   uint32_t yuv_slice_pitch;
   bool yuv_mapped_write;
   bool yuv_gpu_dirty;
   /* Set once any GPU write targets this planar YUV resource (RTV/UAV bind,
    * GPU copy/clear, or VideoProcessorBlt output). Private linear
    * Texture2DArray CPU uploads gate PIPE_MAP_UNSYNCHRONIZED on
    * !yuv_ever_gpu_written so 16 KiB shadow-page syncs cannot clobber adjacent
    * GPU-written slices while normal read-only D3D11VA decode arrays take the
    * zero-staging-blit fast path. */
   bool yuv_ever_gpu_written;
   /* Per-slice GPU usage generation (stamped with dev->submit_seq + 1 whenever
    * a planar YUV slice is read or written on the GPU) so Texture2DArray CPU
    * uploads to retired slices bypass whole-array staging blits safely. */
   uint64_t yuv_slice_gpu_gen[AURORA_YUV_MAX_TRACKED_SLICES];

   /* Lazy sanitized shadow copy for BC7 textures containing reserved mode-8
    * blocks (block[0] == 0x00). prsrc keeps exact untouched bytes for raw
    * CopyResource / CopySubresourceRegion / Map readbacks, while BC7 SRVs
    * sample bc7_sample_prsrc where reserved blocks are replaced with
    * transparent-black mode-6 blocks (0x40, 0, ...) so hardware decodes
    * (0,0,0,0) per D3D11 instead of AGX's opaque (0,0,0,1). */
   struct pipe_resource *bc7_sample_prsrc;
   bool bc7_has_reserved;
   bool bc7_sample_dirty;

   /* Resource-space minimum LOD clamp set by SetResourceMinLOD (clamped to
    * [0, mip_levels - 1]). min_lod_gen increments on every change so active
    * SRVs lazily recreate their Gallium pipe_sampler_view with clamped
    * first_level / min_lod_clamp. */
   float min_lod;
   uint64_t min_lod_gen;
};

struct aurora_rtv {
   struct aurora_resource *res;
   struct pipe_surface surf;
   DXGI_FORMAT dxgi_format;
   D3D10DDIRESOURCE_TYPE dim;
   bool is_uv_plane;
   UINT buf_first_elem;
   UINT buf_num_elems;
};

struct aurora_dsv {
   struct aurora_resource *res;
   struct pipe_surface surf;
   DXGI_FORMAT dxgi_format;
   UINT flags;
};

struct aurora_srv {
   struct aurora_resource *res;
   uint64_t res_gen;
   uint64_t res_min_lod_gen;
   DXGI_FORMAT dxgi_format;
   D3D10DDIRESOURCE_TYPE dim;
   bool is_uv_plane;
   bool is_raw_or_struct;
   uint32_t buf_offset;
   uint32_t buf_size;
   struct pipe_sampler_view templ;
   struct pipe_sampler_view *view;
   struct pipe_sampler_view *alt_view;
   enum pipe_texture_target alt_target;
};

struct aurora_uav {
   struct aurora_resource *res;
   uint64_t res_gen;
   DXGI_FORMAT dxgi_format;
   D3D10DDIRESOURCE_TYPE dim;
   bool is_uv_plane;
   bool is_buffer;
   bool is_raw_or_struct;
   UINT buf_flags;
   uint32_t buf_offset;
   uint32_t buf_size;
   struct pipe_resource *counter_res;
   struct pipe_image_view img_templ;
};

/* What a pass-through stream output GS copies: the output registers, and a layer
 * or viewport index that shares its register with something else, which then has
 * a varying slot of its own (sm5_register_slot()). */
enum {
   AURORA_SO_PT_LAYER = 32,
   AURORA_SO_PT_VIEWPORT,
   AURORA_SO_PT_SLOTS,
};

#define AURORA_MAX_SO_DECLS 64u
struct aurora_shader {
   mesa_shader_stage stage;
   void *cso;
   void *a8_cso;
   void *dual_src_cso;
   nir_shader *ps_nir;
   uint8_t a8_mask;
   bool so_no_rasterized_stream;
   bool has_so_decls; /* GS created WithStreamOutput with >= 1 entry */
   bool is_fullscreen_tri_copy; /* VS emits 3-vert fullscreen triangle covering NDC [-1,1]^2 */
   bool is_point_copy_t0;       /* PS returns t0.Load(int3(SV_Position.xy, 0)) verbatim */
   /* VS/DS pass-through Stream Output GS state (cached by primitive class:
    * [0]=POINTS, [1]=LINES, [2]=TRIANGLES). */
   bool is_so_passthrough;
   void *so_pt_cso[3];
   /* Register layout (present mask + per-register sysval) each cached
    * so_pt_cso[] was built from; rebuilt when the source layout changes
    * (NULL-code SO GS follows whichever VS/DS is bound). */
   uint32_t so_pt_present[3];
   uint32_t so_pt_sysval[3][AURORA_SO_PT_SLOTS];
   /* Output signature. For a pass-through SO GS: of the VS/DS bytecode it
    * was created from (empty for NULL code). For VS/DS shaders: their own
    * outputs, used by a NULL-code SO GS. */
   struct aurora_sm5_sig_elem so_out_sig[32];
   unsigned so_num_out_sig;
   D3D11DDIARG_STREAM_OUTPUT_DECLARATION_ENTRY so_decls[AURORA_MAX_SO_DECLS];
   UINT so_num_decls;
   UINT so_strides[PIPE_MAX_SO_BUFFERS];
   UINT so_num_strides;
   struct aurora_sm5_info info;
};

struct aurora_blend {
   void *cso;
   void *a8_cso;
   uint8_t a8_mask;
   bool uses_dual_src;
   struct pipe_blend_state state;
};

struct aurora_dsa {
   void *cso;
   void *ro_cso[3]; /* [0]=RO depth, [1]=RO stencil, [2]=RO depth+stencil */
   struct pipe_depth_stencil_alpha_state state;
};

struct aurora_rast {
   void *cso;
   void *d16_cso;
   void *d24_cso;
   struct pipe_rasterizer_state state;
   INT depth_bias;
   bool scissor_enable;
};

struct aurora_sampler {
   void *cso;
   struct pipe_sampler_state state;
};

#define AURORA_VELEMS_CACHE_SLOTS 4u
struct aurora_velems_cached {
   void *cso;
   uint32_t strides[PIPE_MAX_ATTRIBS];
};

struct aurora_velems {
   unsigned count;
   struct pipe_vertex_element elems[PIPE_MAX_ATTRIBS];
   struct aurora_velems_cached cache[AURORA_VELEMS_CACHE_SLOTS];
   unsigned cache_count;
   unsigned cache_next;
};

#define AURORA_NUM_PIPELINESTATS 11u
struct aurora_query {
   D3D10DDI_QUERY ddi_type;
   UINT misc_flags;
   struct pipe_query *pq;
   struct pipe_query *pq_aux; /* PRIMITIVES_GENERATED partner for SO stats */
   struct pipe_query *pq_stats[AURORA_NUM_PIPELINESTATS];
   bool is_pipelinestats;
   bool is_so_stats;
   uint64_t so_seq_begin; /* dev->so_draw_seq at Begin / End */
   uint64_t so_seq_end;
   uint64_t ps_seq_begin; /* dev->ps_draw_seq at Begin / End */
   uint64_t ps_seq_end;
   uint64_t oq_accum;
   UINT oq_draws;
   struct pipe_fence_handle *event_fence;
   UINT64 timestamp_val;
   bool timestamp_ready;
   bool pending_flush;
   struct aurora_query *pending_prev;
   struct aurora_query *pending_next;
   bool begun;
   bool ended;
};

#define AURORA_MAX_PENDING_CLEARS 64u
struct aurora_pending_clear {
   bool active;
   bool is_dsv;
   bool is_uv_plane;
   struct aurora_resource *res;
   struct pipe_surface surf;
   union pipe_color_union color;
   unsigned clear_flags;
   double depth;
   unsigned stencil;
};

/* Per-device stable bridge storage (lives in process static pool so
 * agx_d3dkmt_bridge's alive/in_flight pointers remain valid forever). */
struct aurora_bridge_slot {
   D3DDDI_DEVICECALLBACKS callbacks_copy;
   D3D10DDI_HRTCORELAYER hRTCoreLayer;
   PFND3DWDDM2_0DDI_CREATECONTEXTVIRTUAL_CB wddm20_create_ctx_virtual_cb;
   PFND3DDDI_CREATECONTEXTVIRTUALCB raw_kt_create_ctx_virtual_cb;
   HANDLE render_hctx;
   bool allow_wddm20_render_ctx;
   volatile LONG alive;
   volatile LONG in_flight;
   struct aurora_gpu_bridge_v4 bridge;
   bool in_use;
};

struct aurora_device {
   struct aurora_adapter *adapter;
   D3D10DDI_HRTDEVICE hRTDevice;
   D3D10DDI_HRTCORELAYER hRTCoreLayer;
   UINT interface_version;
   bool has_cl_build2;
   D3DDDI_DEVICECALLBACKS kt_callbacks;
   const D3D11DDI_CORELAYER_DEVICECALLBACKS *um_callbacks;
   const D3DWDDM2_0DDI_CORELAYER_DEVICECALLBACKS *wddm20_um_callbacks;

   /* DXGI present callbacks captured in CreateDevice. */
   PFNDDXGIDDI_PRESENTCB pfnPresentCb;
   PFNDDXGIDDI_PRESENT_MULTIPLANE_OVERLAYCB pfnPresentMpoCb;

   /* Lazily created VM-only kernel context for PresentCb. */
   HANDLE hKMContext;
   D3DKMT_HANDLE present_alloc; /* of the last present */

   /* Strict total lock ordering (NEVER invert):
    *   Level 1: dev->lock        (immediate pipe_context, bound state, draws,
    *                              copies, maps, queries, flush, pending clears)
    *   Level 2: dev->shader_lock (Gallium shader CSO creation; NEVER acquires
    *                              dev->lock, allowing free-threaded Create*Shader
    *                              to run concurrently with immediate-context work)
    *   Level 3: dev->km_ctx_lock (VM-only Present kernel context dev->hKMContext;
    *                              NEVER acquires dev->lock or dev->shader_lock)
    * Pure pipe_screen operations (resource_create, D3DKMT import/alias,
    * pfnAllocateCb, SM5->NIR translation, pure state-object packing) run
    * outside dev->lock completely. */
   CRITICAL_SECTION lock;
   CRITICAL_SECTION shader_lock;
   CRITICAL_SECTION km_ctx_lock;
   bool locks_init;
   bool in_cl_execute;
   volatile LONG present_in_flight;

   /* Direct Gallium Asahi backend (zero DXVK, zero Vulkan). */
   struct aurora_bridge_slot *bridge_slot;
   struct pipe_screen *screen;
   struct pipe_context *pctx;

   /* Bound pipeline state */
   struct aurora_shader *vs;
   struct aurora_shader *ps;
   struct aurora_shader *gs;
   struct aurora_shader *hs;
   struct aurora_shader *ds;
   struct aurora_shader *cs;
   struct aurora_velems *velems;
   struct aurora_blend *blend;
   struct aurora_dsa *dsa;
   struct aurora_rast *rast;

   struct pipe_blend_color blend_color;
   bool blend_color_valid;
   UINT sample_mask;
   UINT stencil_ref;

   struct aurora_rtv *rtvs[AURORA_MAX_RTVS];
   UINT num_rtvs;
   struct aurora_dsv *dsv;
   UINT fb_w;
   UINT fb_h;
   bool fb_dirty;

   struct aurora_uav *om_uavs[AURORA_MAX_UAVS];
   UINT om_uav_start;
   UINT om_uav_count;
   bool has_om_uavs;
   struct aurora_uav *cs_uavs[AURORA_MAX_UAVS];

   struct aurora_srv *srvs[AURORA_STAGE_COUNT][AURORA_MAX_SRVS];
   UINT max_srv_slot[AURORA_STAGE_COUNT];
   UINT bound_srv_count[AURORA_STAGE_COUNT];
   UINT bound_ssbo_count[AURORA_STAGE_COUNT];
   UINT bound_img_count[AURORA_STAGE_COUNT];
   bool srv_dirty[AURORA_STAGE_COUNT];
   bool uav_dirty[AURORA_STAGE_COUNT];
   bool ssbo_dirty[AURORA_STAGE_COUNT];

   struct aurora_sampler *samplers[AURORA_STAGE_COUNT][AURORA_MAX_SAMPLERS];
   void *bound_sampler_csos[AURORA_STAGE_COUNT][AURORA_MAX_SAMPLERS];
   UINT max_sampler_slot[AURORA_STAGE_COUNT];
   bool sampler_dirty[AURORA_STAGE_COUNT];

   struct pipe_constant_buffer cbs[AURORA_STAGE_COUNT][AURORA_MAX_CBS];
   struct aurora_resource *cb_res[AURORA_STAGE_COUNT][AURORA_MAX_CBS];
   UINT cb_off[AURORA_STAGE_COUNT][AURORA_MAX_CBS];
   UINT cb_sz[AURORA_STAGE_COUNT][AURORA_MAX_CBS];
   uint64_t cb_bound_ver[AURORA_STAGE_COUNT][AURORA_MAX_CBS];
   bool cb_dirty[AURORA_STAGE_COUNT];

   /* SM5 dynamic shader linkage (SetShaderWithIfaces) function-table IDs,
    * uploaded lazily to reserved Gallium CB slot AURORA_IFACE_CB_SLOT (14). */
   uint32_t iface_ft[AURORA_STAGE_COUNT][AURORA_MAX_IFACE_SLOTS];
   UINT iface_count[AURORA_STAGE_COUNT];
   bool iface_dirty[AURORA_STAGE_COUNT];

   struct pipe_vertex_buffer vbs[AURORA_MAX_VBS];
   uint32_t vb_strides[AURORA_MAX_VBS];
   UINT max_vb_slot;
   bool vb_dirty;
   void *active_velems_cso;
   bool velems_dirty;

   struct aurora_resource *ib_res;
   DXGI_FORMAT ib_format;
   UINT ib_offset;

   D3D10_DDI_PRIMITIVE_TOPOLOGY topology;
   enum mesa_prim pipe_prim;
   uint8_t patch_vertices;

   struct pipe_viewport_state viewports[AURORA_MAX_VIEWPORTS];
   UINT num_viewports;
   struct pipe_scissor_state scissors[AURORA_MAX_SCISSORS];
   UINT num_scissors;
   bool scissor_dirty;

   /* Stream output targets */
   struct pipe_stream_output_target *so_targets[PIPE_MAX_SO_BUFFERS];
   UINT num_so_targets;
   /* Bumped on every draw issued with a stream-output GS bound; SO
    * statistics queries compare it at Begin/End (D3D counts
    * PrimitivesStorageNeeded only while stream output is active). */
   uint64_t so_draw_seq;
   /* Bumped on every draw issued with an application pixel shader bound;
    * pipeline statistics report PSInvocations = 0 when none ran (the
    * driver's internal no-PS fragment shader is not a D3D invocation). */
   uint64_t ps_draw_seq;

   /* Cached default & internal clear CSOs. */
   void *default_blend_cso;
   void *default_dsa_cso;
   void *default_dsa_ro_cso[3];
   void *no_depth_dsa_cso;
   void *default_rast_cso;
   void *so_discard_rast_cso;
   void *dummy_fs_cso;
   void *default_sampler_cso;
   void *empty_velems_cso;
   void *clear_vs_cso;
   void *clear_fs_cso;
   void *clear_dsv_vs_cso;
   void *clear_dsv_dsa_cso;
   void *clear_blend_cso;
   void *clear_dsa_cso;
   void *clear_rast_cso;

   /* Cached GPU VideoProcessorBlt CSOs (YUV<->RGB CSC, HDR tone-mapping,
    * transform copy, background clear, and scaling). */
   void *vp_vs_cso;
   void *vp_yuv_to_rgb_fs_cso;
   void *vp_yuv_to_rgb_hdr_fs_cso;
   void *vp_rgb_to_yuv_fs_cso;
   void *vp_copy_fs_cso;
   void *vp_clear_fs_cso;
   void *vp_blend_cso;
   void *vp_dsa_cso;
   void *vp_rast_cso;
   void *vp_linear_sampler_cso;

   /* Currently bound Gallium CSOs to skip redundant bind_* calls per draw. */
   void *bound_blend_cso;
   void *bound_dsa_cso;
   void *bound_rast_cso;
   void *bound_velems_cso;
   void *bound_vs_cso;
   void *bound_fs_cso;
   void *bound_gs_cso;
   void *bound_cs_cso;

   /* Active 64-bit occlusion counter query (for 32-bit HW counter wrap guard). */
   struct aurora_query *active_oq;

   /* Deferred EVENT/TIMESTAMP queries awaiting the next real Gallium flush. */
   struct aurora_query *pending_event_head;
   struct aurora_query *pending_event_tail;
   struct pipe_fence_handle *last_flush_fence;
   struct {
      uint64_t seq;
      struct pipe_fence_handle *fence;
   } submit_fences[AURORA_SUBMIT_FENCE_RING];
   UINT submit_fence_head;
   uint64_t submit_seq;
   uint64_t completed_submit_seq;
   bool yuv_has_unflushed_use;
   bool stage_has_yuv_srv[AURORA_STAGE_COUNT];
   bool stage_has_yuv_uav[AURORA_STAGE_COUNT];
   bool has_yuv_rtv;
   bool has_unflushed_work;
   bool is_dwm;
   UINT64 last_qpc_timestamp;
   bool predication_active;
   struct aurora_query *predication_query;
   bool predication_value;
   /* Immediate-context draw/dispatch counter for periodic amortized processing
    * in offscreen loops that rarely call Flush() or Present(). */
   uint32_t amortized_ops;

   /* Deferred unbound RTV/DSV clears folded into the next matching FB bind. */
   struct aurora_pending_clear pending_clears[AURORA_MAX_PENDING_CLEARS];
   UINT pending_clear_count;

   /* Cached per-format CheckFormatSupport results (fast path for D2D/DWM). */
   UINT fmt_caps_cache[192];
   volatile LONG fmt_caps_valid[192];
};

/* =========================================================================
 * Diagnostics & Driver-Key Gate (aurora_adapter.c)
 * ========================================================================= */
void aurora_log(const char *fmt, ...);
void aurora_log_err(const char *fmt, ...);
bool aurora_gate_present_real(void);
/* Driver-key DWORD tuning value (Display class key of the active adapter);
 * returns `dflt` when the value is absent or not a REG_DWORD. */
DWORD aurora_gate_reg_dword(const WCHAR *name, DWORD dflt);

/* =========================================================================
 * Steady-state performance counters & tuning (aurora_perfstats.c)
 * ========================================================================= */
/* Once per process: read AURORA_D3D11_PERFSTATS (or the AuroraD3D11PerfStats
 * driver-key DWORD) and turn the shared counters on. */
void aurora_perfstats_init(void);
/* Per screen: BO-cache stale floor and deferred (GPU-side) residency waits. */
void aurora_perfstats_tune_screen(struct pipe_screen *screen);
/* Cheap when off: appends one line every ~2 s when on. */
void aurora_perfstats_tick_slow(void);
static inline void
aurora_perfstats_tick(void)
{
   if (unlikely(agx_perfstats_on))
      aurora_perfstats_tick_slow();
}
extern uint64_t aurora_perf_presents;
void aurora_set_error_at(struct aurora_device *dev, HRESULT hr,
                         const char *func, int line);
#define aurora_set_error(dev, hr) aurora_set_error_at((dev), (hr), __func__, __LINE__)
void aurora_flush_and_wait(struct aurora_device *dev);
/* Must ONLY be called on immediate-context DDI entrypoints with NO locks held. */
void aurora_perform_amortized_processing(struct aurora_device *dev);
static inline void
aurora_maybe_amortized_processing(struct aurora_device *dev)
{
   if (dev && !dev->in_cl_execute && (++dev->amortized_ops & 0xFFu) == 0u)
      aurora_perform_amortized_processing(dev);
}
void aurora_ensure_present_context(struct aurora_device *dev);
bool aurora_device_has_registered_render_ctx(struct aurora_device *dev);
void aurora_video_preopen_avd(void);
HRESULT APIENTRY aurora_RetrieveSubObject(
   D3D10DDI_HDEVICE hDevice, UINT32 SubDeviceID, SIZE_T ParamSize,
   void *pParams, SIZE_T OutputParamSize, void *pOutputParamsBuffer);

/* The kernel driver can show a video picture as a layer of its own under the
 * desktop, read by the panel instead of drawn by the GPU. */
static inline bool
aurora_video_plane_offered(const struct aurora_device *dev)
{
   return dev && dev->adapter && dev->adapter->identity_valid &&
          (dev->adapter->identity.features & AURORA_AGXW_FEAT_VIDEO_PLANE) != 0u;
}

static inline void
aurora_lock(struct aurora_device *dev)
{
   if (dev && dev->locks_init)
      EnterCriticalSection(&dev->lock);
}

static inline void
aurora_unlock(struct aurora_device *dev)
{
   if (dev && dev->locks_init)
      LeaveCriticalSection(&dev->lock);
}

static inline void
aurora_shader_lock(struct aurora_device *dev)
{
   if (dev && dev->locks_init)
      EnterCriticalSection(&dev->shader_lock);
}

static inline void
aurora_shader_unlock(struct aurora_device *dev)
{
   if (dev && dev->locks_init)
      LeaveCriticalSection(&dev->shader_lock);
}

static inline void
aurora_bind_blend_locked(struct aurora_device *dev, void *cso)
{
   if (cso && dev->bound_blend_cso != cso) {
      dev->pctx->bind_blend_state(dev->pctx, cso);
      dev->bound_blend_cso = cso;
   }
}

static inline void
aurora_bind_dsa_locked(struct aurora_device *dev, void *cso)
{
   if (cso && dev->bound_dsa_cso != cso) {
      dev->pctx->bind_depth_stencil_alpha_state(dev->pctx, cso);
      dev->bound_dsa_cso = cso;
   }
}

static inline void
aurora_bind_rast_locked(struct aurora_device *dev, void *cso)
{
   if (cso && dev->bound_rast_cso != cso) {
      dev->pctx->bind_rasterizer_state(dev->pctx, cso);
      dev->bound_rast_cso = cso;
   }
}

static inline void
aurora_bind_velems_locked(struct aurora_device *dev, void *cso)
{
   if (cso && dev->bound_velems_cso != cso) {
      dev->pctx->bind_vertex_elements_state(dev->pctx, cso);
      dev->bound_velems_cso = cso;
   }
}

static inline void
aurora_bind_vs_locked(struct aurora_device *dev, void *cso)
{
   if (dev->bound_vs_cso != cso) {
      dev->pctx->bind_vs_state(dev->pctx, cso);
      dev->bound_vs_cso = cso;
   }
}

static inline void
aurora_bind_fs_locked(struct aurora_device *dev, void *cso)
{
   if (dev->bound_fs_cso != cso) {
      dev->pctx->bind_fs_state(dev->pctx, cso);
      dev->bound_fs_cso = cso;
   }
}

static inline void
aurora_bind_gs_locked(struct aurora_device *dev, void *cso)
{
   if (dev->bound_gs_cso != cso && dev->pctx->bind_gs_state) {
      dev->pctx->bind_gs_state(dev->pctx, cso);
      dev->bound_gs_cso = cso;
   }
}

static inline void
aurora_bind_cs_locked(struct aurora_device *dev, void *cso)
{
   if (dev->bound_cs_cso != cso) {
      dev->pctx->bind_compute_state(dev->pctx, cso);
      dev->bound_cs_cso = cso;
   }
}

static inline bool
aurora_rtv_is_a8(const struct aurora_rtv *rtv)
{
   if (!rtv)
      return false;
   if (rtv->dxgi_format == DXGI_FORMAT_A8_UNORM)
      return true;
   return rtv->dxgi_format == DXGI_FORMAT_UNKNOWN && rtv->res &&
          rtv->res->dxgi_format == DXGI_FORMAT_A8_UNORM;
}

void *aurora_get_ps_a8_cso_locked(struct aurora_device *dev,
                                  struct aurora_shader *sh, uint8_t a8_mask);
void *aurora_get_ps_dual_src_cso_locked(struct aurora_device *dev,
                                        struct aurora_shader *sh);
void *aurora_get_so_passthrough_gs_cso_locked(struct aurora_device *dev,
                                              struct aurora_shader *sh,
                                              enum mesa_prim prim);
void aurora_oq_on_draw_locked(struct aurora_device *dev);

static inline mesa_shader_stage
aurora_stage_to_mesa(enum aurora_stage st)
{
   switch (st) {
   case AURORA_STAGE_VS: return MESA_SHADER_VERTEX;
   case AURORA_STAGE_PS: return MESA_SHADER_FRAGMENT;
   case AURORA_STAGE_GS: return MESA_SHADER_GEOMETRY;
   case AURORA_STAGE_HS: return MESA_SHADER_TESS_CTRL;
   case AURORA_STAGE_DS: return MESA_SHADER_TESS_EVAL;
   case AURORA_STAGE_CS: return MESA_SHADER_COMPUTE;
   default:              return MESA_SHADER_FRAGMENT;
   }
}

static inline bool
aurora_is_planar_yuv_format(DXGI_FORMAT fmt)
{
   return fmt == DXGI_FORMAT_NV12 || fmt == DXGI_FORMAT_P010;
}

static inline struct pipe_resource *
aurora_res_plane_prsrc(const struct aurora_resource *res, bool is_uv_plane)
{
   if (!res)
      return NULL;
   return is_uv_plane ? res->yuv_uv_prsrc : res->prsrc;
}

static inline bool
aurora_view_selects_uv_plane(const struct aurora_resource *res,
                             DXGI_FORMAT view_fmt, UINT plane_slice)
{
   if (!res || !aurora_is_planar_yuv_format(res->dxgi_format))
      return false;
   if (plane_slice > 0u)
      return true;
   switch (view_fmt) {
   case DXGI_FORMAT_R8G8_UNORM:
   case DXGI_FORMAT_R8G8_UINT:
   case DXGI_FORMAT_R8G8_TYPELESS:
   case DXGI_FORMAT_R16G16_UNORM:
   case DXGI_FORMAT_R16G16_UINT:
   case DXGI_FORMAT_R16G16_TYPELESS:
      return true;
   default:
      return false;
   }
}

/* Planar YUV GPU/CPU sync helpers (aurora_resource.c). */
bool aurora_yuv_ensure_cpu_locked(struct aurora_resource *r);
void aurora_yuv_upload_planes_locked(struct aurora_device *dev,
                                     struct aurora_resource *r, UINT slice,
                                     const uint8_t *src_y, uint32_t src_y_pitch,
                                     const uint8_t *src_uv, uint32_t src_uv_pitch,
                                     uint32_t dst_x, uint32_t dst_y,
                                     uint32_t copy_w, uint32_t copy_h);
void aurora_yuv_sync_gpu_to_cpu_locked(struct aurora_device *dev,
                                       struct aurora_resource *r);
void aurora_poll_completed_submits_locked(struct aurora_device *dev);
void aurora_release_submit_fences_locked(struct aurora_device *dev,
                                         bool mark_all_completed);
static inline void
aurora_yuv_mark_slice_gpu_use_locked(struct aurora_device *dev,
                                     struct aurora_resource *r,
                                     UINT first_slice, UINT slice_count)
{
   if (!dev || !r || !aurora_is_planar_yuv_format(r->dxgi_format) ||
       slice_count == 0u || first_slice >= AURORA_YUV_MAX_TRACKED_SLICES)
      return;
   uint64_t gen = dev->submit_seq + 1u;
   UINT end = first_slice + slice_count;
   if (end < first_slice || end > AURORA_YUV_MAX_TRACKED_SLICES)
      end = AURORA_YUV_MAX_TRACKED_SLICES;
   for (UINT s = first_slice; s < end; ++s)
      r->yuv_slice_gpu_gen[s] = gen;
   dev->yuv_has_unflushed_use = true;
}
void aurora_sync_bc7_sample_locked(struct aurora_device *dev,
                                   struct aurora_resource *r);

/* View refresh helpers (handle RotateResourceIdentities seamlessly). */
bool aurora_rtv_fill_surface(struct aurora_rtv *rtv, struct pipe_surface *out);
bool aurora_dsv_fill_surface(struct aurora_dsv *dsv, struct pipe_surface *out);
struct pipe_sampler_view *aurora_srv_get_view(struct aurora_device *dev,
                                              struct aurora_srv *srv);
struct pipe_sampler_view *aurora_srv_get_view_for_dim(struct aurora_device *dev,
                                                      struct aurora_srv *srv,
                                                      uint8_t shader_srv_dim);
void aurora_sync_framebuffer(struct aurora_device *dev);
void aurora_sync_stage_resources(struct aurora_device *dev,
                                 enum aurora_stage stage);
void aurora_set_stage_ifaces(struct aurora_device *dev,
                             enum aurora_stage stage,
                             UINT num_ifaces, const UINT *ifaces);
void aurora_sync_draw_state(struct aurora_device *dev);

/* Deferred query sealing, centralized flush, and deferred clear helpers. */
void aurora_seal_pending_event_queries_locked(struct aurora_device *dev,
                                              struct pipe_fence_handle *fence);
void aurora_flush_locked(struct aurora_device *dev,
                         struct pipe_fence_handle **out_fence);
void aurora_flush_all_pending_clears_locked(struct aurora_device *dev);
void aurora_flush_shared_pending_clears_locked(struct aurora_device *dev);
bool aurora_flush_pending_clears_for_res_locked(struct aurora_device *dev,
                                                struct aurora_resource *res);
void aurora_cancel_pending_clears_for_res_locked(struct aurora_device *dev,
                                                 struct aurora_resource *res);
void aurora_cancel_pending_clear_subres_locked(struct aurora_device *dev,
                                               struct aurora_resource *res,
                                               bool is_uv_plane,
                                               UINT level, UINT layer);
void aurora_zero_init_render_target_locked(struct aurora_device *dev,
                                           struct aurora_resource *res);
void aurora_flush_mismatched_pending_clears_for_fb_locked(
   struct aurora_device *dev, const struct pipe_framebuffer_state *fb);
void aurora_apply_pending_clears_for_fb_locked(
   struct aurora_device *dev, const struct pipe_framebuffer_state *fb);

/* =========================================================================
 * DDI Entrypoints across modules
 * ========================================================================= */

/* aurora_format.c */
void APIENTRY aurora_CheckFormatSupport(D3D10DDI_HDEVICE hDevice,
                                        DXGI_FORMAT Format,
                                        UINT *pFormatCaps);
void APIENTRY aurora_CheckMultisampleQualityLevels(D3D10DDI_HDEVICE hDevice,
                                                   DXGI_FORMAT Format,
                                                   UINT SampleCount,
                                                   UINT *pNumQualityLevels);
void APIENTRY aurora_CheckMultisampleQualityLevels_1_3(D3D10DDI_HDEVICE hDevice,
                                                       DXGI_FORMAT Format,
                                                       UINT SampleCount,
                                                       UINT Flags,
                                                       UINT *pNumQualityLevels);

/* aurora_resource.c */
SIZE_T APIENTRY aurora_CalcPrivateResourceSize(D3D10DDI_HDEVICE,
                                               const D3D11DDIARG_CREATERESOURCE *);
SIZE_T APIENTRY aurora_CalcPrivateOpenedResourceSize(D3D10DDI_HDEVICE,
                                                     const D3D10DDIARG_OPENRESOURCE *);
void APIENTRY aurora_CreateResource(D3D10DDI_HDEVICE,
                                    const D3D11DDIARG_CREATERESOURCE *,
                                    D3D10DDI_HRESOURCE, D3D10DDI_HRTRESOURCE);
void APIENTRY aurora_OpenResource(D3D10DDI_HDEVICE,
                                  const D3D10DDIARG_OPENRESOURCE *,
                                  D3D10DDI_HRESOURCE, D3D10DDI_HRTRESOURCE);
void APIENTRY aurora_DestroyResource(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE);
bool aurora_ensure_blt_resolve_locked(struct aurora_device *dev,
                                      struct aurora_resource *r);
void APIENTRY aurora_ResourceMap(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE, UINT,
                                 D3D10_DDI_MAP, UINT, D3D10DDI_MAPPED_SUBRESOURCE *);
void APIENTRY aurora_ResourceUnmap(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE, UINT);
BOOL APIENTRY aurora_ResourceIsStagingBusy(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE);
void APIENTRY aurora_ResourceUpdateSubresourceUP(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE,
                                                 UINT, const D3D10_DDI_BOX *,
                                                 const VOID *, UINT, UINT);
void APIENTRY aurora_ResourceUpdateSubresourceUP_11_1(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE,
                                                      UINT, const D3D10_DDI_BOX *,
                                                      const VOID *, UINT, UINT, UINT);
void APIENTRY aurora_ResourceCopy(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE, D3D10DDI_HRESOURCE);
void APIENTRY aurora_ResourceCopyRegion(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE, UINT,
                                        UINT, UINT, UINT, D3D10DDI_HRESOURCE, UINT,
                                        const D3D10_DDI_BOX *);
void APIENTRY aurora_ResourceCopyRegion_11_1(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE, UINT,
                                             UINT, UINT, UINT, D3D10DDI_HRESOURCE, UINT,
                                             const D3D10_DDI_BOX *, UINT);
void APIENTRY aurora_ResourceResolveSubresource(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE, UINT,
                                                D3D10DDI_HRESOURCE, UINT, DXGI_FORMAT);
void APIENTRY aurora_ResourceConvert(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE, D3D10DDI_HRESOURCE);
void APIENTRY aurora_ResourceConvertRegion(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE, UINT,
                                           UINT, UINT, UINT, D3D10DDI_HRESOURCE, UINT,
                                           const D3D10_DDI_BOX *);
void APIENTRY aurora_ResourceConvertRegion_11_1(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE, UINT,
                                                UINT, UINT, UINT, D3D10DDI_HRESOURCE, UINT,
                                                const D3D10_DDI_BOX *, UINT);
void APIENTRY aurora_ResourceReadAfterWriteHazard(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE);
void APIENTRY aurora_SRVReadAfterWriteHazard(D3D10DDI_HDEVICE, D3D10DDI_HSHADERRESOURCEVIEW,
                                             D3D10DDI_HRESOURCE);
void APIENTRY aurora_SetResourceMinLOD(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE, FLOAT);
void APIENTRY aurora_GetResourceLayout(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE, UINT,
                                       D3DKMT_HANDLE *, D3DWDDM2_0DDI_TEXTURE_LAYOUT *,
                                       UINT *, D3DWDDM2_0DDI_SUBRESOURCE_LAYOUT *);
void APIENTRY aurora_GetMipPacking(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE, UINT *, UINT *);
void APIENTRY aurora_UpdateTileMappings(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE, UINT,
                                        const D3DWDDM1_3DDI_TILED_RESOURCE_COORDINATE *,
                                        const D3DWDDM1_3DDI_TILE_REGION_SIZE *,
                                        D3D10DDI_HRESOURCE, UINT, const UINT *,
                                        const UINT *, const UINT *, UINT);
void APIENTRY aurora_CopyTileMappings(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE,
                                      const D3DWDDM1_3DDI_TILED_RESOURCE_COORDINATE *,
                                      D3D10DDI_HRESOURCE,
                                      const D3DWDDM1_3DDI_TILED_RESOURCE_COORDINATE *,
                                      const D3DWDDM1_3DDI_TILE_REGION_SIZE *, UINT);
void APIENTRY aurora_CopyTiles(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE,
                               const D3DWDDM1_3DDI_TILED_RESOURCE_COORDINATE *,
                               const D3DWDDM1_3DDI_TILE_REGION_SIZE *,
                               D3D10DDI_HRESOURCE, UINT64, UINT);
void APIENTRY aurora_UpdateTiles(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE,
                                 const D3DWDDM1_3DDI_TILED_RESOURCE_COORDINATE *,
                                 const D3DWDDM1_3DDI_TILE_REGION_SIZE *,
                                 const VOID *, UINT);
void APIENTRY aurora_TiledResourceBarrier(D3D10DDI_HDEVICE, D3D11DDI_HANDLETYPE, VOID *,
                                          D3D11DDI_HANDLETYPE, VOID *);
void APIENTRY aurora_ResizeTilePool(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE, UINT64);

void aurora_mark_cb_dirty_locked(struct aurora_device *dev, struct aurora_resource *r);

/* aurora_state.c */
SIZE_T APIENTRY aurora_CalcPrivateBlendStateSize_10(D3D10DDI_HDEVICE, const D3D10_1_DDI_BLEND_DESC *);
void APIENTRY aurora_CreateBlendState_10(D3D10DDI_HDEVICE, const D3D10_1_DDI_BLEND_DESC *, D3D10DDI_HBLENDSTATE, D3D10DDI_HRTBLENDSTATE);
SIZE_T APIENTRY aurora_CalcPrivateBlendStateSize_11_1(D3D10DDI_HDEVICE, const D3D11_1_DDI_BLEND_DESC *);
void APIENTRY aurora_CreateBlendState_11_1(D3D10DDI_HDEVICE, const D3D11_1_DDI_BLEND_DESC *, D3D10DDI_HBLENDSTATE, D3D10DDI_HRTBLENDSTATE);
void APIENTRY aurora_DestroyBlendState(D3D10DDI_HDEVICE, D3D10DDI_HBLENDSTATE);
void APIENTRY aurora_SetBlendState(D3D10DDI_HDEVICE, D3D10DDI_HBLENDSTATE, const FLOAT[4], UINT);

SIZE_T APIENTRY aurora_CalcPrivateDepthStencilStateSize(D3D10DDI_HDEVICE, const D3D10_DDI_DEPTH_STENCIL_DESC *);
void APIENTRY aurora_CreateDepthStencilState(D3D10DDI_HDEVICE, const D3D10_DDI_DEPTH_STENCIL_DESC *, D3D10DDI_HDEPTHSTENCILSTATE, D3D10DDI_HRTDEPTHSTENCILSTATE);
void APIENTRY aurora_DestroyDepthStencilState(D3D10DDI_HDEVICE, D3D10DDI_HDEPTHSTENCILSTATE);
void APIENTRY aurora_SetDepthStencilState(D3D10DDI_HDEVICE, D3D10DDI_HDEPTHSTENCILSTATE, UINT);

SIZE_T APIENTRY aurora_CalcPrivateRasterizerStateSize_10(D3D10DDI_HDEVICE, const D3D10_DDI_RASTERIZER_DESC *);
void APIENTRY aurora_CreateRasterizerState_10(D3D10DDI_HDEVICE, const D3D10_DDI_RASTERIZER_DESC *, D3D10DDI_HRASTERIZERSTATE, D3D10DDI_HRTRASTERIZERSTATE);
SIZE_T APIENTRY aurora_CalcPrivateRasterizerStateSize_11_1(D3D10DDI_HDEVICE, const D3D11_1_DDI_RASTERIZER_DESC *);
void APIENTRY aurora_CreateRasterizerState_11_1(D3D10DDI_HDEVICE, const D3D11_1_DDI_RASTERIZER_DESC *, D3D10DDI_HRASTERIZERSTATE, D3D10DDI_HRTRASTERIZERSTATE);
SIZE_T APIENTRY aurora_CalcPrivateRasterizerStateSize_WDDM2_0(D3D10DDI_HDEVICE, const D3DWDDM2_0DDI_RASTERIZER_DESC *);
void APIENTRY aurora_CreateRasterizerState_WDDM2_0(D3D10DDI_HDEVICE, const D3DWDDM2_0DDI_RASTERIZER_DESC *, D3D10DDI_HRASTERIZERSTATE, D3D10DDI_HRTRASTERIZERSTATE);
void APIENTRY aurora_DestroyRasterizerState(D3D10DDI_HDEVICE, D3D10DDI_HRASTERIZERSTATE);
void APIENTRY aurora_SetRasterizerState(D3D10DDI_HDEVICE, D3D10DDI_HRASTERIZERSTATE);

SIZE_T APIENTRY aurora_CalcPrivateSamplerSize(D3D10DDI_HDEVICE, const D3D10_DDI_SAMPLER_DESC *);
void APIENTRY aurora_CreateSampler(D3D10DDI_HDEVICE, const D3D10_DDI_SAMPLER_DESC *, D3D10DDI_HSAMPLER, D3D10DDI_HRTSAMPLER);
void APIENTRY aurora_DestroySampler(D3D10DDI_HDEVICE, D3D10DDI_HSAMPLER);

SIZE_T APIENTRY aurora_CalcPrivateElementLayoutSize(D3D10DDI_HDEVICE, const D3D10DDIARG_CREATEELEMENTLAYOUT *);
void APIENTRY aurora_CreateElementLayout(D3D10DDI_HDEVICE, const D3D10DDIARG_CREATEELEMENTLAYOUT *, D3D10DDI_HELEMENTLAYOUT, D3D10DDI_HRTELEMENTLAYOUT);
void APIENTRY aurora_DestroyElementLayout(D3D10DDI_HDEVICE, D3D10DDI_HELEMENTLAYOUT);
void APIENTRY aurora_IaSetInputLayout(D3D10DDI_HDEVICE, D3D10DDI_HELEMENTLAYOUT);

void APIENTRY aurora_SetViewports(D3D10DDI_HDEVICE, UINT, UINT, const D3D10_DDI_VIEWPORT *);
void APIENTRY aurora_SetScissorRects(D3D10DDI_HDEVICE, UINT, UINT, const D3D10_DDI_RECT *);
void APIENTRY aurora_IaSetTopology(D3D10DDI_HDEVICE, D3D10_DDI_PRIMITIVE_TOPOLOGY);
void APIENTRY aurora_IaSetVertexBuffers(D3D10DDI_HDEVICE, UINT, UINT, const D3D10DDI_HRESOURCE *, const UINT *, const UINT *);
void APIENTRY aurora_IaSetIndexBuffer(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE, DXGI_FORMAT, UINT);
void APIENTRY aurora_SoSetTargets(D3D10DDI_HDEVICE, UINT, UINT, const D3D10DDI_HRESOURCE *, const UINT *);
void APIENTRY aurora_SetRenderTargets(D3D10DDI_HDEVICE, const D3D10DDI_HRENDERTARGETVIEW *, UINT, UINT,
                                      D3D10DDI_HDEPTHSTENCILVIEW, const D3D11DDI_HUNORDEREDACCESSVIEW *,
                                      const UINT *, UINT, UINT, UINT, UINT);
void APIENTRY aurora_CsSetUAVs(D3D10DDI_HDEVICE, UINT, UINT, const D3D11DDI_HUNORDEREDACCESSVIEW *, const UINT *);

#define AURORA_DECL_STAGE_BINDERS(ST) \
   void APIENTRY aurora_##ST##SetConstantBuffers10(D3D10DDI_HDEVICE, UINT, UINT, const D3D10DDI_HRESOURCE *); \
   void APIENTRY aurora_##ST##SetConstantBuffers11_1(D3D10DDI_HDEVICE, UINT, UINT, const D3D10DDI_HRESOURCE *, const UINT *, const UINT *); \
   void APIENTRY aurora_##ST##SetShaderResources(D3D10DDI_HDEVICE, UINT, UINT, const D3D10DDI_HSHADERRESOURCEVIEW *); \
   void APIENTRY aurora_##ST##SetSamplers(D3D10DDI_HDEVICE, UINT, UINT, const D3D10DDI_HSAMPLER *);
AURORA_DECL_STAGE_BINDERS(Vs)
AURORA_DECL_STAGE_BINDERS(Ps)
AURORA_DECL_STAGE_BINDERS(Gs)
AURORA_DECL_STAGE_BINDERS(Hs)
AURORA_DECL_STAGE_BINDERS(Ds)
AURORA_DECL_STAGE_BINDERS(Cs)
#undef AURORA_DECL_STAGE_BINDERS

void APIENTRY aurora_Draw(D3D10DDI_HDEVICE, UINT, UINT);
void APIENTRY aurora_DrawIndexed(D3D10DDI_HDEVICE, UINT, UINT, INT);
void APIENTRY aurora_DrawInstanced(D3D10DDI_HDEVICE, UINT, UINT, UINT, UINT);
void APIENTRY aurora_DrawIndexedInstanced(D3D10DDI_HDEVICE, UINT, UINT, UINT, INT, UINT);
void APIENTRY aurora_DrawAuto(D3D10DDI_HDEVICE);
void APIENTRY aurora_DrawInstancedIndirect(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE, UINT);
void APIENTRY aurora_DrawIndexedInstancedIndirect(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE, UINT);
void APIENTRY aurora_Dispatch(D3D10DDI_HDEVICE, UINT, UINT, UINT);
void APIENTRY aurora_DispatchIndirect(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE, UINT);

/* aurora_view_shader_query.c */
SIZE_T APIENTRY aurora_CalcPrivateRTVSize(D3D10DDI_HDEVICE, const D3D10DDIARG_CREATERENDERTARGETVIEW *);
void APIENTRY aurora_CreateRTV(D3D10DDI_HDEVICE, const D3D10DDIARG_CREATERENDERTARGETVIEW *, D3D10DDI_HRENDERTARGETVIEW, D3D10DDI_HRTRENDERTARGETVIEW);
SIZE_T APIENTRY aurora_CalcPrivateRTVSize_WDDM2_0(D3D10DDI_HDEVICE, const D3DWDDM2_0DDIARG_CREATERENDERTARGETVIEW *);
void APIENTRY aurora_CreateRTV_WDDM2_0(D3D10DDI_HDEVICE, const D3DWDDM2_0DDIARG_CREATERENDERTARGETVIEW *, D3D10DDI_HRENDERTARGETVIEW, D3D10DDI_HRTRENDERTARGETVIEW);
void APIENTRY aurora_DestroyRTV(D3D10DDI_HDEVICE, D3D10DDI_HRENDERTARGETVIEW);

SIZE_T APIENTRY aurora_CalcPrivateDSVSize(D3D10DDI_HDEVICE, const D3D11DDIARG_CREATEDEPTHSTENCILVIEW *);
void APIENTRY aurora_CreateDSV(D3D10DDI_HDEVICE, const D3D11DDIARG_CREATEDEPTHSTENCILVIEW *, D3D10DDI_HDEPTHSTENCILVIEW, D3D10DDI_HRTDEPTHSTENCILVIEW);
void APIENTRY aurora_DestroyDSV(D3D10DDI_HDEVICE, D3D10DDI_HDEPTHSTENCILVIEW);

SIZE_T APIENTRY aurora_CalcPrivateSRVSize(D3D10DDI_HDEVICE, const D3D11DDIARG_CREATESHADERRESOURCEVIEW *);
void APIENTRY aurora_CreateSRV(D3D10DDI_HDEVICE, const D3D11DDIARG_CREATESHADERRESOURCEVIEW *, D3D10DDI_HSHADERRESOURCEVIEW, D3D10DDI_HRTSHADERRESOURCEVIEW);
SIZE_T APIENTRY aurora_CalcPrivateSRVSize_WDDM2_0(D3D10DDI_HDEVICE, const D3DWDDM2_0DDIARG_CREATESHADERRESOURCEVIEW *);
void APIENTRY aurora_CreateSRV_WDDM2_0(D3D10DDI_HDEVICE, const D3DWDDM2_0DDIARG_CREATESHADERRESOURCEVIEW *, D3D10DDI_HSHADERRESOURCEVIEW, D3D10DDI_HRTSHADERRESOURCEVIEW);
void APIENTRY aurora_DestroySRV(D3D10DDI_HDEVICE, D3D10DDI_HSHADERRESOURCEVIEW);

SIZE_T APIENTRY aurora_CalcPrivateUAVSize(D3D10DDI_HDEVICE, const D3D11DDIARG_CREATEUNORDEREDACCESSVIEW *);
void APIENTRY aurora_CreateUAV(D3D10DDI_HDEVICE, const D3D11DDIARG_CREATEUNORDEREDACCESSVIEW *, D3D11DDI_HUNORDEREDACCESSVIEW, D3D11DDI_HRTUNORDEREDACCESSVIEW);
SIZE_T APIENTRY aurora_CalcPrivateUAVSize_WDDM2_0(D3D10DDI_HDEVICE, const D3DWDDM2_0DDIARG_CREATEUNORDEREDACCESSVIEW *);
void APIENTRY aurora_CreateUAV_WDDM2_0(D3D10DDI_HDEVICE, const D3DWDDM2_0DDIARG_CREATEUNORDEREDACCESSVIEW *, D3D11DDI_HUNORDEREDACCESSVIEW, D3D11DDI_HRTUNORDEREDACCESSVIEW);
void APIENTRY aurora_DestroyUAV(D3D10DDI_HDEVICE, D3D11DDI_HUNORDEREDACCESSVIEW);

void APIENTRY aurora_ClearRenderTargetView(D3D10DDI_HDEVICE, D3D10DDI_HRENDERTARGETVIEW, FLOAT[4]);
void APIENTRY aurora_ClearDepthStencilView(D3D10DDI_HDEVICE, D3D10DDI_HDEPTHSTENCILVIEW, UINT, FLOAT, UINT8);
void APIENTRY aurora_ClearView(D3D10DDI_HDEVICE, D3D11DDI_HANDLETYPE, VOID *, const FLOAT[4], const D3D10_DDI_RECT *, UINT);
void APIENTRY aurora_ClearUAVUint(D3D10DDI_HDEVICE, D3D11DDI_HUNORDEREDACCESSVIEW, const UINT[4]);
void APIENTRY aurora_ClearUAVFloat(D3D10DDI_HDEVICE, D3D11DDI_HUNORDEREDACCESSVIEW, const FLOAT[4]);
void APIENTRY aurora_CopyStructureCount(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE, UINT, D3D11DDI_HUNORDEREDACCESSVIEW);
void APIENTRY aurora_Discard(D3D10DDI_HDEVICE, D3D11DDI_HANDLETYPE, VOID *, const D3D10_DDI_RECT *, UINT);
void APIENTRY aurora_GenerateMips(D3D10DDI_HDEVICE, D3D10DDI_HSHADERRESOURCEVIEW);

SIZE_T APIENTRY aurora_CalcPrivateShaderSize(D3D10DDI_HDEVICE, const UINT *, const VOID *);
SIZE_T APIENTRY aurora_CalcPrivateTessShaderSize(D3D10DDI_HDEVICE, const UINT *, const VOID *);
SIZE_T APIENTRY aurora_CalcPrivateGSWithSOSize(D3D10DDI_HDEVICE, const VOID *, const VOID *);
void APIENTRY aurora_CreateVertexShader(D3D10DDI_HDEVICE, const UINT *, D3D10DDI_HSHADER, D3D10DDI_HRTSHADER, const VOID *);
void APIENTRY aurora_CreatePixelShader(D3D10DDI_HDEVICE, const UINT *, D3D10DDI_HSHADER, D3D10DDI_HRTSHADER, const VOID *);
void APIENTRY aurora_CreateComputeShader(D3D10DDI_HDEVICE, const UINT *, D3D10DDI_HSHADER, D3D10DDI_HRTSHADER);
void APIENTRY aurora_CreateGeometryShader(D3D10DDI_HDEVICE, const UINT *, D3D10DDI_HSHADER, D3D10DDI_HRTSHADER, const VOID *);
void APIENTRY aurora_CreateGSWithSO(D3D10DDI_HDEVICE, const D3D11DDIARG_CREATEGEOMETRYSHADERWITHSTREAMOUTPUT *, D3D10DDI_HSHADER, D3D10DDI_HRTSHADER, const VOID *);
void APIENTRY aurora_CreateHullShader(D3D10DDI_HDEVICE, const UINT *, D3D10DDI_HSHADER, D3D10DDI_HRTSHADER, const VOID *);
void APIENTRY aurora_CreateDomainShader(D3D10DDI_HDEVICE, const UINT *, D3D10DDI_HSHADER, D3D10DDI_HRTSHADER, const VOID *);
void APIENTRY aurora_DestroyShader(D3D10DDI_HDEVICE, D3D10DDI_HSHADER);
void APIENTRY aurora_VsSetShader(D3D10DDI_HDEVICE, D3D10DDI_HSHADER);
void APIENTRY aurora_PsSetShader(D3D10DDI_HDEVICE, D3D10DDI_HSHADER);
void APIENTRY aurora_CsSetShader(D3D10DDI_HDEVICE, D3D10DDI_HSHADER);
void APIENTRY aurora_GsSetShader(D3D10DDI_HDEVICE, D3D10DDI_HSHADER);
void APIENTRY aurora_HsSetShader(D3D10DDI_HDEVICE, D3D10DDI_HSHADER);
void APIENTRY aurora_DsSetShader(D3D10DDI_HDEVICE, D3D10DDI_HSHADER);
void APIENTRY aurora_PsSetShaderWithIfaces(D3D10DDI_HDEVICE, D3D10DDI_HSHADER, UINT, const UINT *, const D3D11DDIARG_POINTERDATA *);
void APIENTRY aurora_VsSetShaderWithIfaces(D3D10DDI_HDEVICE, D3D10DDI_HSHADER, UINT, const UINT *, const D3D11DDIARG_POINTERDATA *);
void APIENTRY aurora_GsSetShaderWithIfaces(D3D10DDI_HDEVICE, D3D10DDI_HSHADER, UINT, const UINT *, const D3D11DDIARG_POINTERDATA *);
void APIENTRY aurora_HsSetShaderWithIfaces(D3D10DDI_HDEVICE, D3D10DDI_HSHADER, UINT, const UINT *, const D3D11DDIARG_POINTERDATA *);
void APIENTRY aurora_DsSetShaderWithIfaces(D3D10DDI_HDEVICE, D3D10DDI_HSHADER, UINT, const UINT *, const D3D11DDIARG_POINTERDATA *);
void APIENTRY aurora_CsSetShaderWithIfaces(D3D10DDI_HDEVICE, D3D10DDI_HSHADER, UINT, const UINT *, const D3D11DDIARG_POINTERDATA *);
HRESULT APIENTRY aurora_RetrieveShaderComment(D3D10DDI_HDEVICE, D3D10DDI_HSHADER, WCHAR *, SIZE_T *);
void APIENTRY aurora_AssignDebugBinary(D3D10DDI_HDEVICE, D3D10DDI_HSHADER, UINT, const VOID *);

SIZE_T APIENTRY aurora_CalcPrivateQuerySize(D3D10DDI_HDEVICE, const D3D10DDIARG_CREATEQUERY *);
void APIENTRY aurora_CreateQuery(D3D10DDI_HDEVICE, const D3D10DDIARG_CREATEQUERY *, D3D10DDI_HQUERY, D3D10DDI_HRTQUERY);
SIZE_T APIENTRY aurora_CalcPrivateQuerySize_WDDM2_0(D3D10DDI_HDEVICE, const D3DWDDM2_0DDIARG_CREATEQUERY *);
void APIENTRY aurora_CreateQuery_WDDM2_0(D3D10DDI_HDEVICE, const D3DWDDM2_0DDIARG_CREATEQUERY *, D3D10DDI_HQUERY, D3D10DDI_HRTQUERY);
void APIENTRY aurora_DestroyQuery(D3D10DDI_HDEVICE, D3D10DDI_HQUERY);
void APIENTRY aurora_QueryBegin(D3D10DDI_HDEVICE, D3D10DDI_HQUERY);
void APIENTRY aurora_QueryEnd(D3D10DDI_HDEVICE, D3D10DDI_HQUERY);
void APIENTRY aurora_QueryGetData(D3D10DDI_HDEVICE, D3D10DDI_HQUERY, VOID *, UINT, UINT);
void APIENTRY aurora_SetPredication(D3D10DDI_HDEVICE, D3D10DDI_HQUERY, BOOL);
void APIENTRY aurora_Flush(D3D10DDI_HDEVICE);
BOOL APIENTRY aurora_Flush11_1(D3D10DDI_HDEVICE, UINT);
BOOL APIENTRY aurora_Flush_WDDM2_0(D3D10DDI_HDEVICE, UINT, UINT);
void APIENTRY aurora_CheckCounterInfo(D3D10DDI_HDEVICE, D3D10DDI_COUNTER_INFO *);
void APIENTRY aurora_CheckCounter(D3D10DDI_HDEVICE, D3D10DDI_QUERY, D3D10DDI_COUNTER_TYPE *,
                                  UINT *, LPSTR, UINT *, LPSTR, UINT *, LPSTR, UINT *);
void APIENTRY aurora_CheckDirectFlipSupport(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE,
                                            D3D10DDI_HRESOURCE, UINT, BOOL *);

/* aurora_dxgi.c */
void aurora_install_dxgi_funcs(struct aurora_device *dev,
                               const D3D10DDIARG_CREATEDEVICE *args);

/* aurora_cmdlist.c (Native D3D11 Deferred Context & Command List Build 2) */
void APIENTRY aurora_CheckDeferredContextHandleSizes(
   D3D10DDI_HDEVICE, UINT *, D3D11DDI_HANDLESIZE *);
SIZE_T APIENTRY aurora_CalcDeferredContextHandleSize(
   D3D10DDI_HDEVICE, D3D11DDI_HANDLETYPE, VOID *);
SIZE_T APIENTRY aurora_CalcPrivateDeferredContextSize(
   D3D10DDI_HDEVICE, const D3D11DDIARG_CALCPRIVATEDEFERREDCONTEXTSIZE *);
void APIENTRY aurora_CreateDeferredContext(
   D3D10DDI_HDEVICE, const D3D11DDIARG_CREATEDEFERREDCONTEXT *);
HRESULT APIENTRY aurora_RecycleCreateDeferredContext(
   D3D10DDI_HDEVICE, const D3D11DDIARG_CREATEDEFERREDCONTEXT *);
void APIENTRY aurora_IcAbandonCommandList(D3D10DDI_HDEVICE);
SIZE_T APIENTRY aurora_CalcPrivateCommandListSize(
   D3D10DDI_HDEVICE, const D3D11DDIARG_CREATECOMMANDLIST *);
void APIENTRY aurora_CreateCommandList(
   D3D10DDI_HDEVICE, const D3D11DDIARG_CREATECOMMANDLIST *,
   D3D11DDI_HCOMMANDLIST, D3D11DDI_HRTCOMMANDLIST);
HRESULT APIENTRY aurora_RecycleCreateCommandList(
   D3D10DDI_HDEVICE, const D3D11DDIARG_CREATECOMMANDLIST *,
   D3D11DDI_HCOMMANDLIST, D3D11DDI_HRTCOMMANDLIST);
void APIENTRY aurora_DestroyCommandList(D3D10DDI_HDEVICE, D3D11DDI_HCOMMANDLIST);
void APIENTRY aurora_RecycleDestroyCommandList(D3D10DDI_HDEVICE, D3D11DDI_HCOMMANDLIST);
void APIENTRY aurora_RecycleCommandList(D3D10DDI_HDEVICE, D3D11DDI_HCOMMANDLIST);
void APIENTRY aurora_CommandListExecute(D3D10DDI_HDEVICE, D3D11DDI_HCOMMANDLIST);
void aurora_clear_device_state_locked(struct aurora_device *dev);

#ifdef __cplusplus
}
#endif
