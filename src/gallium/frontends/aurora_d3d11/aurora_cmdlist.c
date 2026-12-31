/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * Native Direct3D 11 Deferred Context & Command List (D3D11DDICAPS_COMMANDLISTS_BUILD_2).
 *
 * Recording runs completely lock-free on the calling thread into a per-deferred-context
 * chunked arena with zero immediate-context pipe_context contention. Dynamic resource
 * Map(WRITE_DISCARD / WRITE_NOOVERWRITE) and UpdateSubresourceUP snapshot CPU memory
 * into immutable per-command-list arena storage so command lists can be replayed
 * safely once or repeatedly via CommandListExecute on the immediate context.
 */
#include "aurora_d3d11.h"

#include <stdlib.h>
#include <string.h>

#define AURORA_CL_DEFAULT_CHUNK_SIZE (64u * 1024u)
#define AURORA_CL_ALIGN(x)           (((size_t)(x) + 7u) & ~(size_t)7u)

enum aurora_cl_op {
   CL_OP_END = 0,

   /* Stage state bindings */
   CL_OP_SET_CBS_10,
   CL_OP_SET_CBS_11_1,
   CL_OP_SET_SRVS,
   CL_OP_SET_SAMPLERS,
   CL_OP_SET_SHADER,
   CL_OP_SET_SHADER_IFACES,

   /* Fixed-function / pipeline state */
   CL_OP_IA_SET_INPUT_LAYOUT,
   CL_OP_IA_SET_VERTEX_BUFFERS,
   CL_OP_IA_SET_INDEX_BUFFER,
   CL_OP_IA_SET_TOPOLOGY,
   CL_OP_SO_SET_TARGETS,
   CL_OP_SET_RENDER_TARGETS,
   CL_OP_CS_SET_UAVS,
   CL_OP_SET_BLEND_STATE,
   CL_OP_SET_DSA_STATE,
   CL_OP_SET_RAST_STATE,
   CL_OP_SET_VIEWPORTS,
   CL_OP_SET_SCISSOR_RECTS,
   CL_OP_SET_PREDICATION,
   CL_OP_SET_RESOURCE_MIN_LOD,

   /* Draw & Dispatch */
   CL_OP_DRAW,
   CL_OP_DRAW_INDEXED,
   CL_OP_DRAW_INSTANCED,
   CL_OP_DRAW_INDEXED_INSTANCED,
   CL_OP_DRAW_AUTO,
   CL_OP_DRAW_INSTANCED_INDIRECT,
   CL_OP_DRAW_INDEXED_INSTANCED_INDIRECT,
   CL_OP_DISPATCH,
   CL_OP_DISPATCH_INDIRECT,

   /* Clears, Discard, GenMips, Copies, Resolves, Updates */
   CL_OP_CLEAR_RTV,
   CL_OP_CLEAR_DSV,
   CL_OP_CLEAR_VIEW,
   CL_OP_CLEAR_UAV_UINT,
   CL_OP_CLEAR_UAV_FLOAT,
   CL_OP_COPY_STRUCTURE_COUNT,
   CL_OP_DISCARD,
   CL_OP_GEN_MIPS,
   CL_OP_RESOURCE_COPY,
   CL_OP_RESOURCE_CONVERT,
   CL_OP_RESOURCE_COPY_REGION,
   CL_OP_RESOURCE_CONVERT_REGION,
   CL_OP_RESOURCE_RESOLVE,
   CL_OP_UPDATE_SUBRESOURCE,
   CL_OP_MAP_UPLOAD_DISCARD,
   CL_OP_RAW_HAZARD,
   CL_OP_SRV_RAW_HAZARD,

   /* Queries */
   CL_OP_QUERY_BEGIN,
   CL_OP_QUERY_END,
};

struct aurora_cl_cmd_hdr {
   _Alignas(8) uint32_t op;
   uint32_t size; /* total aligned record size in bytes, including this header */
};

struct aurora_cl_chunk {
   struct aurora_cl_chunk *next;
   size_t used;
   size_t capacity;
   _Alignas(8) uint8_t data[];
};

struct aurora_cl_data_blk {
   struct aurora_cl_data_blk *next;
   size_t size;
   uint8_t data[];
};

struct aurora_dc_map_entry {
   struct aurora_resource *res;
   UINT subresource;
   uint8_t *data;
   uint32_t row_pitch;
   uint32_t depth_pitch;
   bool mapped;
   bool upload_emitted;
};

struct aurora_deferred_ctx {
   struct aurora_device *dev;
   D3D10DDI_HRTCORELAYER hRTCoreLayer;
   const D3D11DDI_CORELAYER_DEVICECALLBACKS *um_callbacks;
   UINT interface_version;

   /* Recorded command stream chunks (transferred to command list on Finish). */
   struct aurora_cl_chunk *cmd_head;
   struct aurora_cl_chunk *cmd_tail;

   /* Immutable payload allocations (dynamic Map staging snapshots & large
    * UpdateSubresourceUP blobs; transferred to command list on Finish). */
   struct aurora_cl_data_blk *data_head;
   struct aurora_cl_data_blk *data_tail;

   /* Active dynamic resource Map(DISCARD / NOOVERWRITE) tracking for the
    * current in-progress command list. Reset on CreateCommandList / Abandon. */
   struct aurora_dc_map_entry *maps;
   UINT map_count;
   UINT map_capacity;

   bool oom;
};

struct aurora_command_list {
   struct aurora_cl_chunk *cmd_head;
   struct aurora_cl_data_blk *data_head;
};

/* =========================================================================
 * Context-Local Deferred Context Handles (D3D11DDICAPS_COMMANDLISTS_BUILD_2)
 *
 * Per Microsoft D3D11 DDI ("Using Context-Local DDI Handles"), d3d11.dll
 * passes the immediate-context driver handle in the hRT* parameter of every
 * deferred-context pfnCreate* / pfnOpenResource call and passes the
 * context-local hDrv* handle into every deferred-context recording call.
 * Storing ic_obj inside the per-DC handle slot and unwrapping at record time
 * lets CommandListExecute replay directly against immediate-context driver
 * objects (whose lifetime is pinned by the runtime until the command list is
 * destroyed).
 *
 * In real WDK builds (and updated host tests that define D3D11DDI_HT_RESOURCE
 * as a macro alias), AURORA_DC_LOCAL_HANDLES is always enabled.
 * ========================================================================= */
#if !defined(AURORA_D3D11_HOST_TEST_SHIM) || defined(D3D11DDI_HT_RESOURCE)
#define AURORA_DC_LOCAL_HANDLES 1
#else
#define AURORA_DC_LOCAL_HANDLES 0
#endif

struct aurora_dc_handle {
   void *ic_obj;
};
_Static_assert(sizeof(struct aurora_dc_handle) == sizeof(void *),
               "aurora_dc_handle must remain pointer-sized");

#ifndef AURORA_D3D11_HOST_TEST_SHIM
_Static_assert(offsetof(D3D11DDI_CORELAYER_DEVICECALLBACKS, pfnSetErrorCb) ==
               offsetof(D3DWDDM2_0DDI_CORELAYER_DEVICECALLBACKS, pfnSetErrorCb),
               "pfnSetErrorCb offset must match across D3D11 and WDDM 2.0");
_Static_assert(offsetof(D3D11DDI_DEVICEFUNCS, pfnRecycleDestroyCommandList) ==
               offsetof(D3D11_1DDI_DEVICEFUNCS, pfnRecycleDestroyCommandList),
               "D3D11DDI_DEVICEFUNCS must be an exact prefix of D3D11_1DDI_DEVICEFUNCS");
_Static_assert(offsetof(D3D11_1DDI_DEVICEFUNCS, pfnClearView) ==
               offsetof(D3DWDDM1_3DDI_DEVICEFUNCS, pfnClearView),
               "D3D11_1DDI_DEVICEFUNCS must be an exact prefix of D3DWDDM1_3DDI_DEVICEFUNCS");
_Static_assert(offsetof(D3DWDDM1_3DDI_DEVICEFUNCS, pfnSetMarkerMode) ==
               offsetof(D3DWDDM2_0DDI_DEVICEFUNCS, pfnSetMarkerMode),
               "D3DWDDM1_3DDI_DEVICEFUNCS must be an exact prefix of D3DWDDM2_0DDI_DEVICEFUNCS");
_Static_assert(offsetof(D3DWDDM2_0DDI_DEVICEFUNCS, pfnSetHardwareProtectionState) ==
               offsetof(D3DWDDM2_1DDI_DEVICEFUNCS, pfnSetHardwareProtectionState),
               "D3DWDDM2_0DDI_DEVICEFUNCS must be an exact prefix of D3DWDDM2_1DDI_DEVICEFUNCS");
_Static_assert(D3D10DDI_HT_RESOURCE == 0 &&
               D3D11DDI_HT_UNORDEREDACCESSVIEW == 12 &&
               D3D11_1DDI_HT_DECODE == 13 &&
               D3D11_1DDI_HT_VIDEOPROCESSOROUTPUTVIEW == 18,
               "D3D11DDI_HANDLETYPE enum layout must match WDK");
#endif

#if AURORA_DC_LOCAL_HANDLES
static inline SIZE_T
dc_handle_size_for_type(D3D11DDI_HANDLETYPE type)
{
   switch (type) {
   case D3D10DDI_HT_RESOURCE:
   case D3D10DDI_HT_SHADERRESOURCEVIEW:
   case D3D10DDI_HT_RENDERTARGETVIEW:
   case D3D10DDI_HT_DEPTHSTENCILVIEW:
   case D3D10DDI_HT_SHADER:
   case D3D10DDI_HT_ELEMENTLAYOUT:
   case D3D10DDI_HT_BLENDSTATE:
   case D3D10DDI_HT_DEPTHSTENCILSTATE:
   case D3D10DDI_HT_RASTERIZERSTATE:
   case D3D10DDI_HT_SAMPLERSTATE:
   case D3D10DDI_HT_QUERY:
   case D3D11DDI_HT_UNORDEREDACCESSVIEW:
      return sizeof(struct aurora_dc_handle);
   default:
      return 0u;
   }
}

static inline void
dc_handle_bind(void *dc_priv, void *ic_obj)
{
   if (dc_priv)
      memcpy(dc_priv, &ic_obj, sizeof(ic_obj));
}

static inline void
dc_handle_unbind(void *dc_priv)
{
   if (dc_priv) {
      void *null_obj = NULL;
      memcpy(dc_priv, &null_obj, sizeof(null_obj));
   }
}

static inline void *
dc_unwrap_ptr(const void *dc_priv)
{
   if (!dc_priv)
      return NULL;
   void *ic_obj = NULL;
   memcpy(&ic_obj, dc_priv, sizeof(ic_obj));
   return ic_obj;
}

#define DC_UNWRAP_HANDLE(T, h) ((T){ .pDrvPrivate = dc_unwrap_ptr((h).pDrvPrivate) })
#else
static inline void *
dc_unwrap_ptr(const void *dc_priv)
{
   return (void *)dc_priv;
}

#define DC_UNWRAP_HANDLE(T, h) (h)
#endif

/* =========================================================================
 * Command Payload Definitions
 * All variable-length header structs are padded to an 8-byte multiple so
 * trailing 8-byte DDI handle arrays at (c + 1) are strictly 8-byte aligned
 * on ARM64.
 * ========================================================================= */
struct cl_set_cbs_10 {
   struct aurora_cl_cmd_hdr hdr;
   uint32_t stage;
   UINT start_slot;
   UINT num_buffers;
   uint32_t _pad;
   /* Followed by D3D10DDI_HRESOURCE[num_buffers] */
};
_Static_assert((sizeof(struct cl_set_cbs_10) & 7u) == 0u, "8-byte payload align");

struct cl_set_cbs_11_1 {
   struct aurora_cl_cmd_hdr hdr;
   uint32_t stage;
   UINT start_slot;
   UINT num_buffers;
   uint8_t has_first;
   uint8_t has_num;
   uint16_t _pad;
   /* Followed by D3D10DDI_HRESOURCE[num_buffers],
    * optional UINT[num_buffers] first_const,
    * optional UINT[num_buffers] num_const. */
};
_Static_assert((sizeof(struct cl_set_cbs_11_1) & 7u) == 0u, "8-byte payload align");

struct cl_set_srvs {
   struct aurora_cl_cmd_hdr hdr;
   uint32_t stage;
   UINT start_slot;
   UINT num_views;
   uint32_t _pad;
   /* Followed by D3D10DDI_HSHADERRESOURCEVIEW[num_views] */
};
_Static_assert((sizeof(struct cl_set_srvs) & 7u) == 0u, "8-byte payload align");

struct cl_set_samplers {
   struct aurora_cl_cmd_hdr hdr;
   uint32_t stage;
   UINT start_slot;
   UINT num_samplers;
   uint32_t _pad;
   /* Followed by D3D10DDI_HSAMPLER[num_samplers] */
};
_Static_assert((sizeof(struct cl_set_samplers) & 7u) == 0u, "8-byte payload align");

struct cl_set_shader {
   struct aurora_cl_cmd_hdr hdr;
   uint32_t stage;
   D3D10DDI_HSHADER hShader;
};

struct cl_set_shader_ifaces {
   struct aurora_cl_cmd_hdr hdr;
   uint32_t stage;
   D3D10DDI_HSHADER hShader;
   UINT num_ifaces;
   uint32_t _pad;
   /* Followed by UINT[num_ifaces] */
};
_Static_assert((sizeof(struct cl_set_shader_ifaces) & 7u) == 0u, "8-byte payload align");

struct cl_ia_input_layout {
   struct aurora_cl_cmd_hdr hdr;
   D3D10DDI_HELEMENTLAYOUT hLayout;
};

struct cl_ia_vbs {
   struct aurora_cl_cmd_hdr hdr;
   UINT start_slot;
   UINT num_buffers;
   uint8_t has_buffers;
   uint8_t has_strides;
   uint8_t has_offsets;
   uint8_t _pad0;
   uint32_t _pad1;
   /* Followed by optional HRESOURCE[n], UINT[n] strides, UINT[n] offsets */
};
_Static_assert((sizeof(struct cl_ia_vbs) & 7u) == 0u, "8-byte payload align");

struct cl_ia_ib {
   struct aurora_cl_cmd_hdr hdr;
   D3D10DDI_HRESOURCE hBuffer;
   DXGI_FORMAT format;
   UINT offset;
};

struct cl_ia_topology {
   struct aurora_cl_cmd_hdr hdr;
   D3D10_DDI_PRIMITIVE_TOPOLOGY topo;
};

struct cl_so_targets {
   struct aurora_cl_cmd_hdr hdr;
   UINT num_targets;
   UINT clear_targets;
   uint8_t has_resources;
   uint8_t has_offsets;
   uint16_t _pad0;
   uint32_t _pad1;
   /* Followed by optional HRESOURCE[n], UINT[n] offsets */
};
_Static_assert((sizeof(struct cl_so_targets) & 7u) == 0u, "8-byte payload align");

struct cl_set_render_targets {
   struct aurora_cl_cmd_hdr hdr;
   UINT num_rtvs;
   UINT clear_slots;
   D3D10DDI_HDEPTHSTENCILVIEW hDSV;
   UINT uav_index;
   UINT num_uavs;
   UINT uav_first_to_set;
   UINT uav_num_updated;
   uint8_t has_rtvs;
   uint8_t has_uavs;
   uint8_t has_uav_counts;
   uint8_t _pad0;
   uint32_t _pad1;
   /* Followed by optional HRTV[num_rtvs], HUAV[num_uavs], UINT[num_uavs] */
};
_Static_assert((sizeof(struct cl_set_render_targets) & 7u) == 0u, "8-byte payload align");

struct cl_cs_uavs {
   struct aurora_cl_cmd_hdr hdr;
   UINT offset;
   UINT num_views;
   uint8_t has_uavs;
   uint8_t has_counts;
   uint16_t _pad0;
   uint32_t _pad1;
   /* Followed by optional HUAV[num_views], UINT[num_views] */
};
_Static_assert((sizeof(struct cl_cs_uavs) & 7u) == 0u, "8-byte payload align");

struct cl_set_blend {
   struct aurora_cl_cmd_hdr hdr;
   D3D10DDI_HBLENDSTATE hState;
   FLOAT factor[4];
   UINT sample_mask;
   uint8_t has_factor;
};

struct cl_set_dsa {
   struct aurora_cl_cmd_hdr hdr;
   D3D10DDI_HDEPTHSTENCILSTATE hState;
   UINT stencil_ref;
};

struct cl_set_rast {
   struct aurora_cl_cmd_hdr hdr;
   D3D10DDI_HRASTERIZERSTATE hState;
};

struct cl_set_viewports {
   struct aurora_cl_cmd_hdr hdr;
   UINT num_viewports;
   UINT clear_viewports;
   uint8_t has_viewports;
   uint8_t _pad0[3];
   uint32_t _pad1;
   /* Followed by D3D10_DDI_VIEWPORT[num_viewports] */
};
_Static_assert((sizeof(struct cl_set_viewports) & 7u) == 0u, "8-byte payload align");

struct cl_set_scissors {
   struct aurora_cl_cmd_hdr hdr;
   UINT num_rects;
   UINT clear_rects;
   uint8_t has_rects;
   uint8_t _pad0[3];
   uint32_t _pad1;
   /* Followed by D3D10_DDI_RECT[num_rects] */
};
_Static_assert((sizeof(struct cl_set_scissors) & 7u) == 0u, "8-byte payload align");

struct cl_set_predication {
   struct aurora_cl_cmd_hdr hdr;
   D3D10DDI_HQUERY hPred;
   BOOL value;
};

struct cl_set_min_lod {
   struct aurora_cl_cmd_hdr hdr;
   D3D10DDI_HRESOURCE hRes;
   FLOAT min_lod;
};

struct cl_draw {
   struct aurora_cl_cmd_hdr hdr;
   UINT vertex_count;
   UINT start_vertex;
};

struct cl_draw_indexed {
   struct aurora_cl_cmd_hdr hdr;
   UINT index_count;
   UINT start_index;
   INT base_vertex;
};

struct cl_draw_instanced {
   struct aurora_cl_cmd_hdr hdr;
   UINT vertex_count;
   UINT instance_count;
   UINT start_vertex;
   UINT start_instance;
};

struct cl_draw_indexed_instanced {
   struct aurora_cl_cmd_hdr hdr;
   UINT index_count;
   UINT instance_count;
   UINT start_index;
   INT base_vertex;
   UINT start_instance;
};

struct cl_indirect {
   struct aurora_cl_cmd_hdr hdr;
   D3D10DDI_HRESOURCE hBuffer;
   UINT offset;
};

struct cl_dispatch {
   struct aurora_cl_cmd_hdr hdr;
   UINT x, y, z;
};

struct cl_clear_rtv {
   struct aurora_cl_cmd_hdr hdr;
   D3D10DDI_HRENDERTARGETVIEW hRTV;
   FLOAT color[4];
};

struct cl_clear_dsv {
   struct aurora_cl_cmd_hdr hdr;
   D3D10DDI_HDEPTHSTENCILVIEW hDSV;
   UINT flags;
   FLOAT depth;
   UINT8 stencil;
};

struct cl_clear_view {
   struct aurora_cl_cmd_hdr hdr;
   D3D11DDI_HANDLETYPE view_type;
   VOID *hView;
   FLOAT color[4];
   UINT num_rects;
   /* Followed by D3D10_DDI_RECT[num_rects] */
};

struct cl_clear_uav_uint {
   struct aurora_cl_cmd_hdr hdr;
   D3D11DDI_HUNORDEREDACCESSVIEW hUAV;
   UINT values[4];
};

struct cl_clear_uav_float {
   struct aurora_cl_cmd_hdr hdr;
   D3D11DDI_HUNORDEREDACCESSVIEW hUAV;
   FLOAT values[4];
};

struct cl_copy_structure_count {
   struct aurora_cl_cmd_hdr hdr;
   D3D10DDI_HRESOURCE hDst;
   UINT dst_offset;
   D3D11DDI_HUNORDEREDACCESSVIEW hUAV;
};

struct cl_discard {
   struct aurora_cl_cmd_hdr hdr;
   D3D11DDI_HANDLETYPE res_type;
   VOID *hObj;
   UINT num_rects;
   /* Followed by D3D10_DDI_RECT[num_rects] */
};

struct cl_gen_mips {
   struct aurora_cl_cmd_hdr hdr;
   D3D10DDI_HSHADERRESOURCEVIEW hSRV;
};

struct cl_res_copy {
   struct aurora_cl_cmd_hdr hdr;
   D3D10DDI_HRESOURCE hDst;
   D3D10DDI_HRESOURCE hSrc;
};

struct cl_res_copy_region {
   struct aurora_cl_cmd_hdr hdr;
   D3D10DDI_HRESOURCE hDst;
   UINT dst_sub;
   UINT dst_x, dst_y, dst_z;
   D3D10DDI_HRESOURCE hSrc;
   UINT src_sub;
   UINT copy_flags;
   D3D10_DDI_BOX src_box;
   uint8_t has_box;
};

struct cl_res_resolve {
   struct aurora_cl_cmd_hdr hdr;
   D3D10DDI_HRESOURCE hDst;
   UINT dst_sub;
   D3D10DDI_HRESOURCE hSrc;
   UINT src_sub;
   DXGI_FORMAT format;
};

struct cl_update_subresource {
   struct aurora_cl_cmd_hdr hdr;
   D3D10DDI_HRESOURCE hDst;
   UINT dst_sub;
   D3D10_DDI_BOX dst_box;
   uint8_t has_box;
   UINT row_pitch;
   UINT depth_pitch;
   UINT copy_flags;
   const void *data; /* points into command list's immutable data_head chain */
};

struct cl_raw_hazard {
   struct aurora_cl_cmd_hdr hdr;
   D3D10DDI_HRESOURCE hRes;
};

struct cl_srv_raw_hazard {
   struct aurora_cl_cmd_hdr hdr;
   D3D10DDI_HSHADERRESOURCEVIEW hSRV;
   D3D10DDI_HRESOURCE hRes;
};

struct cl_query {
   struct aurora_cl_cmd_hdr hdr;
   D3D10DDI_HQUERY hQuery;
};

/* =========================================================================
 * Arena & Deferred Context Helpers (100% Per-DC, Zero Shared Lock)
 * ========================================================================= */
static void
dc_set_error(struct aurora_deferred_ctx *dc, HRESULT hr)
{
   if (dc && dc->um_callbacks && dc->um_callbacks->pfnSetErrorCb)
      dc->um_callbacks->pfnSetErrorCb(dc->hRTCoreLayer, hr);
}

static void
cl_free_chunks(struct aurora_cl_chunk *head)
{
   while (head) {
      struct aurora_cl_chunk *next = head->next;
      free(head);
      head = next;
   }
}

static void
cl_free_data_blks(struct aurora_cl_data_blk *head)
{
   while (head) {
      struct aurora_cl_data_blk *next = head->next;
      free(head);
      head = next;
   }
}

static void
dc_reset_recording(struct aurora_deferred_ctx *dc, bool free_streams)
{
   if (!dc)
      return;
   if (free_streams) {
      cl_free_chunks(dc->cmd_head);
      cl_free_data_blks(dc->data_head);
   }
   dc->cmd_head = NULL;
   dc->cmd_tail = NULL;
   dc->data_head = NULL;
   dc->data_tail = NULL;
   dc->map_count = 0u;
   dc->oom = false;
}

static void *
dc_alloc_cmd(struct aurora_deferred_ctx *dc, enum aurora_cl_op op, size_t size)
{
   if (!dc || dc->oom)
      return NULL;
   if (size < sizeof(struct aurora_cl_cmd_hdr) || size > (size_t)UINT32_MAX - 8u) {
      dc->oom = true;
      dc_set_error(dc, E_OUTOFMEMORY);
      return NULL;
   }
   size_t aligned = AURORA_CL_ALIGN(size);
   struct aurora_cl_chunk *ch = dc->cmd_tail;
   if (!ch || ch->capacity - ch->used < aligned) {
      size_t cap = MAX2(aligned, (size_t)AURORA_CL_DEFAULT_CHUNK_SIZE);
      if (cap > SIZE_MAX - sizeof(struct aurora_cl_chunk)) {
         dc->oom = true;
         dc_set_error(dc, E_OUTOFMEMORY);
         return NULL;
      }
      struct aurora_cl_chunk *nch =
         (struct aurora_cl_chunk *)malloc(sizeof(struct aurora_cl_chunk) + cap);
      if (!nch) {
         dc->oom = true;
         dc_set_error(dc, E_OUTOFMEMORY);
         return NULL;
      }
      nch->next = NULL;
      nch->used = 0u;
      nch->capacity = cap;
      if (dc->cmd_tail)
         dc->cmd_tail->next = nch;
      else
         dc->cmd_head = nch;
      dc->cmd_tail = nch;
      ch = nch;
   }
   struct aurora_cl_cmd_hdr *hdr =
      (struct aurora_cl_cmd_hdr *)(ch->data + ch->used);
   ch->used += aligned;
   hdr->op = (uint32_t)op;
   hdr->size = (uint32_t)aligned;
   return hdr;
}

static uint8_t *
dc_alloc_data(struct aurora_deferred_ctx *dc, size_t size)
{
   if (!dc || dc->oom || size == 0u)
      return NULL;
   if (size > SIZE_MAX - sizeof(struct aurora_cl_data_blk)) {
      dc->oom = true;
      dc_set_error(dc, E_OUTOFMEMORY);
      return NULL;
   }
   struct aurora_cl_data_blk *blk =
      (struct aurora_cl_data_blk *)malloc(sizeof(struct aurora_cl_data_blk) + size);
   if (!blk) {
      dc->oom = true;
      dc_set_error(dc, E_OUTOFMEMORY);
      return NULL;
   }
   blk->next = NULL;
   blk->size = size;
   if (dc->data_tail)
      dc->data_tail->next = blk;
   else
      dc->data_head = blk;
   dc->data_tail = blk;
   return blk->data;
}

static bool
dc_res_is_d24s8_cpu(const struct aurora_resource *r)
{
   if (!r || r->dim == D3D10DDIRESOURCE_BUFFER ||
       r->pipe_format != PIPE_FORMAT_Z32_FLOAT_S8X24_UINT)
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

static UINT
dc_res_block_size(const struct aurora_resource *r)
{
   if (dc_res_is_d24s8_cpu(r))
      return 4u;
   UINT bs = util_format_get_blocksize(r->pipe_format);
   return bs > 0u ? bs : 1u;
}

static struct aurora_dc_map_entry *
dc_find_map(struct aurora_deferred_ctx *dc, struct aurora_resource *res,
            UINT subresource)
{
   if (!dc || !res)
      return NULL;
   for (UINT i = 0; i < dc->map_count; ++i) {
      if (dc->maps[i].res == res && dc->maps[i].subresource == subresource)
         return &dc->maps[i];
   }
   return NULL;
}

static void
dc_invalidate_res_maps(struct aurora_deferred_ctx *dc,
                       struct aurora_resource *res, bool all_subres,
                       UINT subresource)
{
   if (!dc || !res || !dc->maps)
      return;
   for (UINT i = 0; i < dc->map_count; ++i) {
      if (dc->maps[i].res == res &&
          (all_subres || dc->maps[i].subresource == subresource)) {
         memset(&dc->maps[i], 0, sizeof(dc->maps[i]));
      }
   }
}

static struct aurora_dc_map_entry *
dc_get_or_add_map(struct aurora_deferred_ctx *dc, struct aurora_resource *res,
                  UINT subresource)
{
   struct aurora_dc_map_entry *e = dc_find_map(dc, res, subresource);
   if (e)
      return e;
   for (UINT i = 0; i < dc->map_count; ++i) {
      if (dc->maps[i].res == NULL) {
         e = &dc->maps[i];
         memset(e, 0, sizeof(*e));
         e->res = res;
         e->subresource = subresource;
         return e;
      }
   }
   if (dc->map_count >= dc->map_capacity) {
      UINT new_cap = dc->map_capacity ? (dc->map_capacity * 2u) : 32u;
      struct aurora_dc_map_entry *nmaps = (struct aurora_dc_map_entry *)realloc(
         dc->maps, (size_t)new_cap * sizeof(*nmaps));
      if (!nmaps) {
         dc->oom = true;
         dc_set_error(dc, E_OUTOFMEMORY);
         return NULL;
      }
      dc->maps = nmaps;
      dc->map_capacity = new_cap;
   }
   e = &dc->maps[dc->map_count++];
   memset(e, 0, sizeof(*e));
   e->res = res;
   e->subresource = subresource;
   return e;
}

/* =========================================================================
 * Deferred Context Recording DDI Entrypoints
 * ========================================================================= */
static void
dc_record_set_cbs(struct aurora_deferred_ctx *dc, enum aurora_stage stage,
                  UINT start_slot, UINT num_buffers,
                  const D3D10DDI_HRESOURCE *phBuffers,
                  const UINT *pFirst, const UINT *pNum, bool is_11_1)
{
   if (!dc || num_buffers == 0u)
      return;
   if (!is_11_1) {
      size_t sz = sizeof(struct cl_set_cbs_10) +
                  (size_t)num_buffers * sizeof(D3D10DDI_HRESOURCE);
      struct cl_set_cbs_10 *c =
         (struct cl_set_cbs_10 *)dc_alloc_cmd(dc, CL_OP_SET_CBS_10, sz);
      if (!c)
         return;
      c->stage = (uint32_t)stage;
      c->start_slot = start_slot;
      c->num_buffers = num_buffers;
      D3D10DDI_HRESOURCE *dst = (D3D10DDI_HRESOURCE *)(c + 1);
      if (phBuffers) {
         for (UINT i = 0; i < num_buffers; ++i)
            dst[i] = DC_UNWRAP_HANDLE(D3D10DDI_HRESOURCE, phBuffers[i]);
      } else {
         memset(dst, 0, (size_t)num_buffers * sizeof(*dst));
      }
   } else {
      size_t sz = sizeof(struct cl_set_cbs_11_1) +
                  (size_t)num_buffers * sizeof(D3D10DDI_HRESOURCE) +
                  (pFirst ? (size_t)num_buffers * sizeof(UINT) : 0u) +
                  (pNum ? (size_t)num_buffers * sizeof(UINT) : 0u);
      struct cl_set_cbs_11_1 *c =
         (struct cl_set_cbs_11_1 *)dc_alloc_cmd(dc, CL_OP_SET_CBS_11_1, sz);
      if (!c)
         return;
      c->stage = (uint32_t)stage;
      c->start_slot = start_slot;
      c->num_buffers = num_buffers;
      c->has_first = pFirst ? 1u : 0u;
      c->has_num = pNum ? 1u : 0u;
      uint8_t *p = (uint8_t *)(c + 1);
      D3D10DDI_HRESOURCE *dst = (D3D10DDI_HRESOURCE *)p;
      if (phBuffers) {
         for (UINT i = 0; i < num_buffers; ++i)
            dst[i] = DC_UNWRAP_HANDLE(D3D10DDI_HRESOURCE, phBuffers[i]);
      } else {
         memset(dst, 0, (size_t)num_buffers * sizeof(*dst));
      }
      p += (size_t)num_buffers * sizeof(D3D10DDI_HRESOURCE);
      if (pFirst) {
         memcpy(p, pFirst, (size_t)num_buffers * sizeof(UINT));
         p += (size_t)num_buffers * sizeof(UINT);
      }
      if (pNum)
         memcpy(p, pNum, (size_t)num_buffers * sizeof(UINT));
   }
}

static void
dc_record_set_srvs(struct aurora_deferred_ctx *dc, enum aurora_stage stage,
                   UINT start_slot, UINT num_views,
                   const D3D10DDI_HSHADERRESOURCEVIEW *phViews)
{
   if (!dc || num_views == 0u)
      return;
   size_t sz = sizeof(struct cl_set_srvs) +
               (size_t)num_views * sizeof(D3D10DDI_HSHADERRESOURCEVIEW);
   struct cl_set_srvs *c =
      (struct cl_set_srvs *)dc_alloc_cmd(dc, CL_OP_SET_SRVS, sz);
   if (!c)
      return;
   c->stage = (uint32_t)stage;
   c->start_slot = start_slot;
   c->num_views = num_views;
   D3D10DDI_HSHADERRESOURCEVIEW *dst = (D3D10DDI_HSHADERRESOURCEVIEW *)(c + 1);
   if (phViews) {
      for (UINT i = 0; i < num_views; ++i)
         dst[i] = DC_UNWRAP_HANDLE(D3D10DDI_HSHADERRESOURCEVIEW, phViews[i]);
   } else {
      memset(dst, 0, (size_t)num_views * sizeof(*dst));
   }
}

static void
dc_record_set_samplers(struct aurora_deferred_ctx *dc, enum aurora_stage stage,
                       UINT start_slot, UINT num_samplers,
                       const D3D10DDI_HSAMPLER *phSamplers)
{
   if (!dc || num_samplers == 0u)
      return;
   size_t sz = sizeof(struct cl_set_samplers) +
               (size_t)num_samplers * sizeof(D3D10DDI_HSAMPLER);
   struct cl_set_samplers *c =
      (struct cl_set_samplers *)dc_alloc_cmd(dc, CL_OP_SET_SAMPLERS, sz);
   if (!c)
      return;
   c->stage = (uint32_t)stage;
   c->start_slot = start_slot;
   c->num_samplers = num_samplers;
   D3D10DDI_HSAMPLER *dst = (D3D10DDI_HSAMPLER *)(c + 1);
   if (phSamplers) {
      for (UINT i = 0; i < num_samplers; ++i)
         dst[i] = DC_UNWRAP_HANDLE(D3D10DDI_HSAMPLER, phSamplers[i]);
   } else {
      memset(dst, 0, (size_t)num_samplers * sizeof(*dst));
   }
}

static void
dc_record_set_shader(struct aurora_deferred_ctx *dc, enum aurora_stage stage,
                     D3D10DDI_HSHADER hShader)
{
   struct cl_set_shader *c =
      (struct cl_set_shader *)dc_alloc_cmd(dc, CL_OP_SET_SHADER, sizeof(*c));
   if (!c)
      return;
   c->stage = (uint32_t)stage;
   c->hShader = DC_UNWRAP_HANDLE(D3D10DDI_HSHADER, hShader);
}

static void
dc_record_set_shader_ifaces(struct aurora_deferred_ctx *dc,
                            enum aurora_stage stage, D3D10DDI_HSHADER hShader,
                            UINT num_ifaces, const UINT *pIds)
{
   UINT n = pIds ? num_ifaces : 0u;
   size_t sz = sizeof(struct cl_set_shader_ifaces) + (size_t)n * sizeof(UINT);
   struct cl_set_shader_ifaces *c =
      (struct cl_set_shader_ifaces *)dc_alloc_cmd(dc, CL_OP_SET_SHADER_IFACES, sz);
   if (!c)
      return;
   c->stage = (uint32_t)stage;
   c->hShader = DC_UNWRAP_HANDLE(D3D10DDI_HSHADER, hShader);
   c->num_ifaces = n;
   if (n > 0u)
      memcpy(c + 1, pIds, (size_t)n * sizeof(UINT));
}

#define DC_DEFINE_STAGE_BINDERS(ST, ENUM_ST)                                   \
static void APIENTRY dc_##ST##SetConstantBuffers10(                            \
   D3D10DDI_HDEVICE d, UINT s, UINT n, const D3D10DDI_HRESOURCE *b)            \
{ dc_record_set_cbs((struct aurora_deferred_ctx *)d.pDrvPrivate, ENUM_ST,      \
                    s, n, b, NULL, NULL, false); }                             \
static void APIENTRY dc_##ST##SetConstantBuffers11_1(                          \
   D3D10DDI_HDEVICE d, UINT s, UINT n, const D3D10DDI_HRESOURCE *b,            \
   const UINT *fc, const UINT *nc)                                             \
{ dc_record_set_cbs((struct aurora_deferred_ctx *)d.pDrvPrivate, ENUM_ST,      \
                    s, n, b, fc, nc, true); }                                  \
static void APIENTRY dc_##ST##SetShaderResources(                              \
   D3D10DDI_HDEVICE d, UINT s, UINT n, const D3D10DDI_HSHADERRESOURCEVIEW *v)  \
{ dc_record_set_srvs((struct aurora_deferred_ctx *)d.pDrvPrivate, ENUM_ST,     \
                     s, n, v); }                                               \
static void APIENTRY dc_##ST##SetSamplers(                                     \
   D3D10DDI_HDEVICE d, UINT s, UINT n, const D3D10DDI_HSAMPLER *sm)            \
{ dc_record_set_samplers((struct aurora_deferred_ctx *)d.pDrvPrivate, ENUM_ST, \
                         s, n, sm); }                                          \
static void APIENTRY dc_##ST##SetShader(                                       \
   D3D10DDI_HDEVICE d, D3D10DDI_HSHADER sh)                                    \
{ dc_record_set_shader((struct aurora_deferred_ctx *)d.pDrvPrivate, ENUM_ST,   \
                       sh); }                                                  \
static void APIENTRY dc_##ST##SetShaderWithIfaces(                             \
   D3D10DDI_HDEVICE d, D3D10DDI_HSHADER sh, UINT num, const UINT *ids,         \
   const D3D11DDIARG_POINTERDATA *pd)                                          \
{ (void)pd;                                                                    \
  dc_record_set_shader_ifaces((struct aurora_deferred_ctx *)d.pDrvPrivate,     \
                              ENUM_ST, sh, num, ids); }

DC_DEFINE_STAGE_BINDERS(Vs, AURORA_STAGE_VS)
DC_DEFINE_STAGE_BINDERS(Ps, AURORA_STAGE_PS)
DC_DEFINE_STAGE_BINDERS(Gs, AURORA_STAGE_GS)
DC_DEFINE_STAGE_BINDERS(Hs, AURORA_STAGE_HS)
DC_DEFINE_STAGE_BINDERS(Ds, AURORA_STAGE_DS)
DC_DEFINE_STAGE_BINDERS(Cs, AURORA_STAGE_CS)
#undef DC_DEFINE_STAGE_BINDERS

static void APIENTRY
dc_IaSetInputLayout(D3D10DDI_HDEVICE hDevice, D3D10DDI_HELEMENTLAYOUT hLayout)
{
   struct aurora_deferred_ctx *dc =
      (struct aurora_deferred_ctx *)hDevice.pDrvPrivate;
   struct cl_ia_input_layout *c =
      (struct cl_ia_input_layout *)dc_alloc_cmd(dc, CL_OP_IA_SET_INPUT_LAYOUT,
                                                sizeof(*c));
   if (c)
      c->hLayout = DC_UNWRAP_HANDLE(D3D10DDI_HELEMENTLAYOUT, hLayout);
}

static void APIENTRY
dc_IaSetVertexBuffers(D3D10DDI_HDEVICE hDevice, UINT StartSlot, UINT NumBuffers,
                      const D3D10DDI_HRESOURCE *phBuffers,
                      const UINT *pStrides, const UINT *pOffsets)
{
   struct aurora_deferred_ctx *dc =
      (struct aurora_deferred_ctx *)hDevice.pDrvPrivate;
   if (!dc || NumBuffers == 0u)
      return;
   size_t sz = sizeof(struct cl_ia_vbs) +
               (phBuffers ? (size_t)NumBuffers * sizeof(D3D10DDI_HRESOURCE) : 0u) +
               (pStrides ? (size_t)NumBuffers * sizeof(UINT) : 0u) +
               (pOffsets ? (size_t)NumBuffers * sizeof(UINT) : 0u);
   struct cl_ia_vbs *c =
      (struct cl_ia_vbs *)dc_alloc_cmd(dc, CL_OP_IA_SET_VERTEX_BUFFERS, sz);
   if (!c)
      return;
   c->start_slot = StartSlot;
   c->num_buffers = NumBuffers;
   c->has_buffers = phBuffers ? 1u : 0u;
   c->has_strides = pStrides ? 1u : 0u;
   c->has_offsets = pOffsets ? 1u : 0u;
   uint8_t *p = (uint8_t *)(c + 1);
   if (phBuffers) {
      D3D10DDI_HRESOURCE *dst = (D3D10DDI_HRESOURCE *)p;
      for (UINT i = 0; i < NumBuffers; ++i)
         dst[i] = DC_UNWRAP_HANDLE(D3D10DDI_HRESOURCE, phBuffers[i]);
      p += (size_t)NumBuffers * sizeof(D3D10DDI_HRESOURCE);
   }
   if (pStrides) {
      memcpy(p, pStrides, (size_t)NumBuffers * sizeof(UINT));
      p += (size_t)NumBuffers * sizeof(UINT);
   }
   if (pOffsets)
      memcpy(p, pOffsets, (size_t)NumBuffers * sizeof(UINT));
}

static void APIENTRY
dc_IaSetIndexBuffer(D3D10DDI_HDEVICE hDevice, D3D10DDI_HRESOURCE hBuffer,
                    DXGI_FORMAT Format, UINT Offset)
{
   struct aurora_deferred_ctx *dc =
      (struct aurora_deferred_ctx *)hDevice.pDrvPrivate;
   struct cl_ia_ib *c =
      (struct cl_ia_ib *)dc_alloc_cmd(dc, CL_OP_IA_SET_INDEX_BUFFER, sizeof(*c));
   if (!c)
      return;
   c->hBuffer = DC_UNWRAP_HANDLE(D3D10DDI_HRESOURCE, hBuffer);
   c->format = Format;
   c->offset = Offset;
}

static void APIENTRY
dc_IaSetTopology(D3D10DDI_HDEVICE hDevice, D3D10_DDI_PRIMITIVE_TOPOLOGY Topo)
{
   struct aurora_deferred_ctx *dc =
      (struct aurora_deferred_ctx *)hDevice.pDrvPrivate;
   struct cl_ia_topology *c =
      (struct cl_ia_topology *)dc_alloc_cmd(dc, CL_OP_IA_SET_TOPOLOGY, sizeof(*c));
   if (c)
      c->topo = Topo;
}

static void APIENTRY
dc_SoSetTargets(D3D10DDI_HDEVICE hDevice, UINT SOTargets, UINT ClearTargets,
                const D3D10DDI_HRESOURCE *phResource, const UINT *pOffsets)
{
   struct aurora_deferred_ctx *dc =
      (struct aurora_deferred_ctx *)hDevice.pDrvPrivate;
   size_t sz = sizeof(struct cl_so_targets) +
               (phResource ? (size_t)SOTargets * sizeof(D3D10DDI_HRESOURCE) : 0u) +
               (pOffsets ? (size_t)SOTargets * sizeof(UINT) : 0u);
   struct cl_so_targets *c =
      (struct cl_so_targets *)dc_alloc_cmd(dc, CL_OP_SO_SET_TARGETS, sz);
   if (!c)
      return;
   c->num_targets = SOTargets;
   c->clear_targets = ClearTargets;
   c->has_resources = phResource ? 1u : 0u;
   c->has_offsets = pOffsets ? 1u : 0u;
   uint8_t *p = (uint8_t *)(c + 1);
   if (phResource && SOTargets > 0u) {
      D3D10DDI_HRESOURCE *dst = (D3D10DDI_HRESOURCE *)p;
      for (UINT i = 0; i < SOTargets; ++i)
         dst[i] = DC_UNWRAP_HANDLE(D3D10DDI_HRESOURCE, phResource[i]);
      p += (size_t)SOTargets * sizeof(D3D10DDI_HRESOURCE);
   }
   if (pOffsets && SOTargets > 0u)
      memcpy(p, pOffsets, (size_t)SOTargets * sizeof(UINT));
}

static void APIENTRY
dc_SetRenderTargets(D3D10DDI_HDEVICE hDevice,
                    const D3D10DDI_HRENDERTARGETVIEW *phRTVs,
                    UINT NumRTVs, UINT ClearSlots,
                    D3D10DDI_HDEPTHSTENCILVIEW hDSV,
                    const D3D11DDI_HUNORDEREDACCESSVIEW *phUAVs,
                    const UINT *pUAVInitialCounts,
                    UINT UAVIndex, UINT NumUAVs,
                    UINT UAVFirsttoSet, UINT UAVNumberUpdated)
{
   struct aurora_deferred_ctx *dc =
      (struct aurora_deferred_ctx *)hDevice.pDrvPrivate;
   size_t rtv_bytes = (phRTVs && NumRTVs > 0u)
                         ? (size_t)NumRTVs * sizeof(D3D10DDI_HRENDERTARGETVIEW)
                         : 0u;
   size_t uav_bytes = (phUAVs && NumUAVs > 0u)
                         ? (size_t)NumUAVs * sizeof(D3D11DDI_HUNORDEREDACCESSVIEW)
                         : 0u;
   size_t cnt_bytes = (pUAVInitialCounts && NumUAVs > 0u)
                         ? (size_t)NumUAVs * sizeof(UINT)
                         : 0u;
   struct cl_set_render_targets *c =
      (struct cl_set_render_targets *)dc_alloc_cmd(
         dc, CL_OP_SET_RENDER_TARGETS,
         sizeof(*c) + rtv_bytes + uav_bytes + cnt_bytes);
   if (!c)
      return;
   c->num_rtvs = NumRTVs;
   c->clear_slots = ClearSlots;
   c->hDSV = DC_UNWRAP_HANDLE(D3D10DDI_HDEPTHSTENCILVIEW, hDSV);
   c->uav_index = UAVIndex;
   c->num_uavs = NumUAVs;
   c->uav_first_to_set = UAVFirsttoSet;
   c->uav_num_updated = UAVNumberUpdated;
   c->has_rtvs = rtv_bytes > 0u ? 1u : 0u;
   c->has_uavs = uav_bytes > 0u ? 1u : 0u;
   c->has_uav_counts = cnt_bytes > 0u ? 1u : 0u;
   uint8_t *p = (uint8_t *)(c + 1);
   if (rtv_bytes) {
      D3D10DDI_HRENDERTARGETVIEW *dst = (D3D10DDI_HRENDERTARGETVIEW *)p;
      for (UINT i = 0; i < NumRTVs; ++i)
         dst[i] = DC_UNWRAP_HANDLE(D3D10DDI_HRENDERTARGETVIEW, phRTVs[i]);
      p += rtv_bytes;
   }
   if (uav_bytes) {
      D3D11DDI_HUNORDEREDACCESSVIEW *dst = (D3D11DDI_HUNORDEREDACCESSVIEW *)p;
      for (UINT i = 0; i < NumUAVs; ++i)
         dst[i] = DC_UNWRAP_HANDLE(D3D11DDI_HUNORDEREDACCESSVIEW, phUAVs[i]);
      p += uav_bytes;
   }
   if (cnt_bytes)
      memcpy(p, pUAVInitialCounts, cnt_bytes);
}

static void APIENTRY
dc_CsSetUAVs(D3D10DDI_HDEVICE hDevice, UINT Offset, UINT NumViews,
             const D3D11DDI_HUNORDEREDACCESSVIEW *phUAVs,
             const UINT *pUAVInitialCounts)
{
   struct aurora_deferred_ctx *dc =
      (struct aurora_deferred_ctx *)hDevice.pDrvPrivate;
   if (!dc || NumViews == 0u)
      return;
   size_t uav_bytes = phUAVs ? (size_t)NumViews * sizeof(D3D11DDI_HUNORDEREDACCESSVIEW) : 0u;
   size_t cnt_bytes = pUAVInitialCounts ? (size_t)NumViews * sizeof(UINT) : 0u;
   struct cl_cs_uavs *c =
      (struct cl_cs_uavs *)dc_alloc_cmd(dc, CL_OP_CS_SET_UAVS,
                                        sizeof(*c) + uav_bytes + cnt_bytes);
   if (!c)
      return;
   c->offset = Offset;
   c->num_views = NumViews;
   c->has_uavs = phUAVs ? 1u : 0u;
   c->has_counts = pUAVInitialCounts ? 1u : 0u;
   uint8_t *p = (uint8_t *)(c + 1);
   if (uav_bytes) {
      D3D11DDI_HUNORDEREDACCESSVIEW *dst = (D3D11DDI_HUNORDEREDACCESSVIEW *)p;
      for (UINT i = 0; i < NumViews; ++i)
         dst[i] = DC_UNWRAP_HANDLE(D3D11DDI_HUNORDEREDACCESSVIEW, phUAVs[i]);
      p += uav_bytes;
   }
   if (cnt_bytes)
      memcpy(p, pUAVInitialCounts, cnt_bytes);
}

static void APIENTRY
dc_SetBlendState(D3D10DDI_HDEVICE hDevice, D3D10DDI_HBLENDSTATE hState,
                 const FLOAT BlendFactor[4], UINT SampleMask)
{
   struct aurora_deferred_ctx *dc =
      (struct aurora_deferred_ctx *)hDevice.pDrvPrivate;
   struct cl_set_blend *c =
      (struct cl_set_blend *)dc_alloc_cmd(dc, CL_OP_SET_BLEND_STATE, sizeof(*c));
   if (!c)
      return;
   c->hState = DC_UNWRAP_HANDLE(D3D10DDI_HBLENDSTATE, hState);
   c->sample_mask = SampleMask;
   if (BlendFactor) {
      memcpy(c->factor, BlendFactor, sizeof(c->factor));
      c->has_factor = 1u;
   } else {
      memset(c->factor, 0, sizeof(c->factor));
      c->has_factor = 0u;
   }
}

static void APIENTRY
dc_SetDepthStencilState(D3D10DDI_HDEVICE hDevice,
                        D3D10DDI_HDEPTHSTENCILSTATE hState, UINT StencilRef)
{
   struct aurora_deferred_ctx *dc =
      (struct aurora_deferred_ctx *)hDevice.pDrvPrivate;
   struct cl_set_dsa *c =
      (struct cl_set_dsa *)dc_alloc_cmd(dc, CL_OP_SET_DSA_STATE, sizeof(*c));
   if (!c)
      return;
   c->hState = DC_UNWRAP_HANDLE(D3D10DDI_HDEPTHSTENCILSTATE, hState);
   c->stencil_ref = StencilRef;
}

static void APIENTRY
dc_SetRasterizerState(D3D10DDI_HDEVICE hDevice,
                      D3D10DDI_HRASTERIZERSTATE hState)
{
   struct aurora_deferred_ctx *dc =
      (struct aurora_deferred_ctx *)hDevice.pDrvPrivate;
   struct cl_set_rast *c =
      (struct cl_set_rast *)dc_alloc_cmd(dc, CL_OP_SET_RAST_STATE, sizeof(*c));
   if (c)
      c->hState = DC_UNWRAP_HANDLE(D3D10DDI_HRASTERIZERSTATE, hState);
}

static void APIENTRY
dc_SetViewports(D3D10DDI_HDEVICE hDevice, UINT NumViewports,
                UINT ClearViewports, const D3D10_DDI_VIEWPORT *pViewports)
{
   struct aurora_deferred_ctx *dc =
      (struct aurora_deferred_ctx *)hDevice.pDrvPrivate;
   size_t vp_bytes = (pViewports && NumViewports > 0u)
                        ? (size_t)NumViewports * sizeof(D3D10_DDI_VIEWPORT)
                        : 0u;
   struct cl_set_viewports *c =
      (struct cl_set_viewports *)dc_alloc_cmd(dc, CL_OP_SET_VIEWPORTS,
                                              sizeof(*c) + vp_bytes);
   if (!c)
      return;
   c->num_viewports = NumViewports;
   c->clear_viewports = ClearViewports;
   c->has_viewports = vp_bytes > 0u ? 1u : 0u;
   if (vp_bytes)
      memcpy(c + 1, pViewports, vp_bytes);
}

static void APIENTRY
dc_SetScissorRects(D3D10DDI_HDEVICE hDevice, UINT NumRects, UINT ClearRects,
                   const D3D10_DDI_RECT *pRects)
{
   struct aurora_deferred_ctx *dc =
      (struct aurora_deferred_ctx *)hDevice.pDrvPrivate;
   size_t r_bytes = (pRects && NumRects > 0u)
                       ? (size_t)NumRects * sizeof(D3D10_DDI_RECT)
                       : 0u;
   struct cl_set_scissors *c =
      (struct cl_set_scissors *)dc_alloc_cmd(dc, CL_OP_SET_SCISSOR_RECTS,
                                             sizeof(*c) + r_bytes);
   if (!c)
      return;
   c->num_rects = NumRects;
   c->clear_rects = ClearRects;
   c->has_rects = r_bytes > 0u ? 1u : 0u;
   if (r_bytes)
      memcpy(c + 1, pRects, r_bytes);
}

static void APIENTRY
dc_SetPredication(D3D10DDI_HDEVICE hDevice, D3D10DDI_HQUERY hPred,
                  BOOL PredicateValue)
{
   struct aurora_deferred_ctx *dc =
      (struct aurora_deferred_ctx *)hDevice.pDrvPrivate;
   struct cl_set_predication *c =
      (struct cl_set_predication *)dc_alloc_cmd(dc, CL_OP_SET_PREDICATION,
                                                sizeof(*c));
   if (!c)
      return;
   c->hPred = DC_UNWRAP_HANDLE(D3D10DDI_HQUERY, hPred);
   c->value = PredicateValue;
}

static void APIENTRY
dc_SetResourceMinLOD(D3D10DDI_HDEVICE hDevice, D3D10DDI_HRESOURCE hRes,
                     FLOAT MinLOD)
{
   struct aurora_deferred_ctx *dc =
      (struct aurora_deferred_ctx *)hDevice.pDrvPrivate;
   struct cl_set_min_lod *c =
      (struct cl_set_min_lod *)dc_alloc_cmd(dc, CL_OP_SET_RESOURCE_MIN_LOD,
                                            sizeof(*c));
   if (!c)
      return;
   c->hRes = DC_UNWRAP_HANDLE(D3D10DDI_HRESOURCE, hRes);
   c->min_lod = MinLOD;
}

static void APIENTRY
dc_Draw(D3D10DDI_HDEVICE hDevice, UINT VertexCount, UINT StartVertexLocation)
{
   struct aurora_deferred_ctx *dc =
      (struct aurora_deferred_ctx *)hDevice.pDrvPrivate;
   struct cl_draw *c =
      (struct cl_draw *)dc_alloc_cmd(dc, CL_OP_DRAW, sizeof(*c));
   if (!c)
      return;
   c->vertex_count = VertexCount;
   c->start_vertex = StartVertexLocation;
}

static void APIENTRY
dc_DrawIndexed(D3D10DDI_HDEVICE hDevice, UINT IndexCount,
               UINT StartIndexLocation, INT BaseVertexLocation)
{
   struct aurora_deferred_ctx *dc =
      (struct aurora_deferred_ctx *)hDevice.pDrvPrivate;
   struct cl_draw_indexed *c =
      (struct cl_draw_indexed *)dc_alloc_cmd(dc, CL_OP_DRAW_INDEXED, sizeof(*c));
   if (!c)
      return;
   c->index_count = IndexCount;
   c->start_index = StartIndexLocation;
   c->base_vertex = BaseVertexLocation;
}

static void APIENTRY
dc_DrawInstanced(D3D10DDI_HDEVICE hDevice, UINT VertexCountPerInstance,
                 UINT InstanceCount, UINT StartVertexLocation,
                 UINT StartInstanceLocation)
{
   struct aurora_deferred_ctx *dc =
      (struct aurora_deferred_ctx *)hDevice.pDrvPrivate;
   struct cl_draw_instanced *c =
      (struct cl_draw_instanced *)dc_alloc_cmd(dc, CL_OP_DRAW_INSTANCED, sizeof(*c));
   if (!c)
      return;
   c->vertex_count = VertexCountPerInstance;
   c->instance_count = InstanceCount;
   c->start_vertex = StartVertexLocation;
   c->start_instance = StartInstanceLocation;
}

static void APIENTRY
dc_DrawIndexedInstanced(D3D10DDI_HDEVICE hDevice, UINT IndexCountPerInstance,
                        UINT InstanceCount, UINT StartIndexLocation,
                        INT BaseVertexLocation, UINT StartInstanceLocation)
{
   struct aurora_deferred_ctx *dc =
      (struct aurora_deferred_ctx *)hDevice.pDrvPrivate;
   struct cl_draw_indexed_instanced *c =
      (struct cl_draw_indexed_instanced *)dc_alloc_cmd(
         dc, CL_OP_DRAW_INDEXED_INSTANCED, sizeof(*c));
   if (!c)
      return;
   c->index_count = IndexCountPerInstance;
   c->instance_count = InstanceCount;
   c->start_index = StartIndexLocation;
   c->base_vertex = BaseVertexLocation;
   c->start_instance = StartInstanceLocation;
}

static void APIENTRY
dc_DrawAuto(D3D10DDI_HDEVICE hDevice)
{
   struct aurora_deferred_ctx *dc =
      (struct aurora_deferred_ctx *)hDevice.pDrvPrivate;
   (void)dc_alloc_cmd(dc, CL_OP_DRAW_AUTO, sizeof(struct aurora_cl_cmd_hdr));
}

static void APIENTRY
dc_DrawInstancedIndirect(D3D10DDI_HDEVICE hDevice,
                         D3D10DDI_HRESOURCE hBufferForArgs,
                         UINT AlignedByteOffsetForArgs)
{
   struct aurora_deferred_ctx *dc =
      (struct aurora_deferred_ctx *)hDevice.pDrvPrivate;
   struct cl_indirect *c =
      (struct cl_indirect *)dc_alloc_cmd(dc, CL_OP_DRAW_INSTANCED_INDIRECT,
                                         sizeof(*c));
   if (!c)
      return;
   c->hBuffer = DC_UNWRAP_HANDLE(D3D10DDI_HRESOURCE, hBufferForArgs);
   c->offset = AlignedByteOffsetForArgs;
}

static void APIENTRY
dc_DrawIndexedInstancedIndirect(D3D10DDI_HDEVICE hDevice,
                                D3D10DDI_HRESOURCE hBufferForArgs,
                                UINT AlignedByteOffsetForArgs)
{
   struct aurora_deferred_ctx *dc =
      (struct aurora_deferred_ctx *)hDevice.pDrvPrivate;
   struct cl_indirect *c =
      (struct cl_indirect *)dc_alloc_cmd(dc, CL_OP_DRAW_INDEXED_INSTANCED_INDIRECT,
                                         sizeof(*c));
   if (!c)
      return;
   c->hBuffer = DC_UNWRAP_HANDLE(D3D10DDI_HRESOURCE, hBufferForArgs);
   c->offset = AlignedByteOffsetForArgs;
}

static void APIENTRY
dc_Dispatch(D3D10DDI_HDEVICE hDevice, UINT x, UINT y, UINT z)
{
   struct aurora_deferred_ctx *dc =
      (struct aurora_deferred_ctx *)hDevice.pDrvPrivate;
   struct cl_dispatch *c =
      (struct cl_dispatch *)dc_alloc_cmd(dc, CL_OP_DISPATCH, sizeof(*c));
   if (!c)
      return;
   c->x = x;
   c->y = y;
   c->z = z;
}

static void APIENTRY
dc_DispatchIndirect(D3D10DDI_HDEVICE hDevice, D3D10DDI_HRESOURCE hBuffer,
                    UINT Offset)
{
   struct aurora_deferred_ctx *dc =
      (struct aurora_deferred_ctx *)hDevice.pDrvPrivate;
   struct cl_indirect *c =
      (struct cl_indirect *)dc_alloc_cmd(dc, CL_OP_DISPATCH_INDIRECT, sizeof(*c));
   if (!c)
      return;
   c->hBuffer = DC_UNWRAP_HANDLE(D3D10DDI_HRESOURCE, hBuffer);
   c->offset = Offset;
}

static void APIENTRY
dc_ClearRenderTargetView(D3D10DDI_HDEVICE hDevice,
                         D3D10DDI_HRENDERTARGETVIEW hRTV, FLOAT Color[4])
{
   struct aurora_deferred_ctx *dc =
      (struct aurora_deferred_ctx *)hDevice.pDrvPrivate;
   struct cl_clear_rtv *c =
      (struct cl_clear_rtv *)dc_alloc_cmd(dc, CL_OP_CLEAR_RTV, sizeof(*c));
   if (!c)
      return;
   c->hRTV = DC_UNWRAP_HANDLE(D3D10DDI_HRENDERTARGETVIEW, hRTV);
   if (Color)
      memcpy(c->color, Color, sizeof(c->color));
   else
      memset(c->color, 0, sizeof(c->color));
}

static void APIENTRY
dc_ClearDepthStencilView(D3D10DDI_HDEVICE hDevice,
                         D3D10DDI_HDEPTHSTENCILVIEW hDSV, UINT Flags,
                         FLOAT Depth, UINT8 Stencil)
{
   struct aurora_deferred_ctx *dc =
      (struct aurora_deferred_ctx *)hDevice.pDrvPrivate;
   struct cl_clear_dsv *c =
      (struct cl_clear_dsv *)dc_alloc_cmd(dc, CL_OP_CLEAR_DSV, sizeof(*c));
   if (!c)
      return;
   c->hDSV = DC_UNWRAP_HANDLE(D3D10DDI_HDEPTHSTENCILVIEW, hDSV);
   c->flags = Flags;
   c->depth = Depth;
   c->stencil = Stencil;
}

static void APIENTRY
dc_ClearView(D3D10DDI_HDEVICE hDevice, D3D11DDI_HANDLETYPE ViewType,
             VOID *hView, const FLOAT Color[4], const D3D10_DDI_RECT *pRects,
             UINT NumRects)
{
   struct aurora_deferred_ctx *dc =
      (struct aurora_deferred_ctx *)hDevice.pDrvPrivate;
   VOID *ic_view = hView;
#if AURORA_DC_LOCAL_HANDLES
   /* Only record view handle types backed by context-local handles and
    * implemented by aurora_ClearView() on replay; ignore video views so
    * zero-sized DC handles are never stored raw into a command list. */
   switch (ViewType) {
   case D3D10DDI_HT_RENDERTARGETVIEW:
   case D3D10DDI_HT_DEPTHSTENCILVIEW:
   case D3D11DDI_HT_UNORDEREDACCESSVIEW:
      ic_view = dc_unwrap_ptr(hView);
      if (!ic_view)
         return;
      break;
   default:
      return;
   }
#endif
   UINT n = pRects ? NumRects : 0u;
   size_t r_bytes = (size_t)n * sizeof(D3D10_DDI_RECT);
   struct cl_clear_view *c =
      (struct cl_clear_view *)dc_alloc_cmd(dc, CL_OP_CLEAR_VIEW,
                                           sizeof(*c) + r_bytes);
   if (!c)
      return;
   c->view_type = ViewType;
   c->hView = ic_view;
   if (Color)
      memcpy(c->color, Color, sizeof(c->color));
   else
      memset(c->color, 0, sizeof(c->color));
   c->num_rects = n;
   if (r_bytes)
      memcpy(c + 1, pRects, r_bytes);
}

static void APIENTRY
dc_ClearUAVUint(D3D10DDI_HDEVICE hDevice, D3D11DDI_HUNORDEREDACCESSVIEW hUAV,
                const UINT Values[4])
{
   struct aurora_deferred_ctx *dc =
      (struct aurora_deferred_ctx *)hDevice.pDrvPrivate;
   struct cl_clear_uav_uint *c =
      (struct cl_clear_uav_uint *)dc_alloc_cmd(dc, CL_OP_CLEAR_UAV_UINT,
                                               sizeof(*c));
   if (!c)
      return;
   c->hUAV = DC_UNWRAP_HANDLE(D3D11DDI_HUNORDEREDACCESSVIEW, hUAV);
   if (Values)
      memcpy(c->values, Values, sizeof(c->values));
   else
      memset(c->values, 0, sizeof(c->values));
}

static void APIENTRY
dc_ClearUAVFloat(D3D10DDI_HDEVICE hDevice, D3D11DDI_HUNORDEREDACCESSVIEW hUAV,
                 const FLOAT Values[4])
{
   struct aurora_deferred_ctx *dc =
      (struct aurora_deferred_ctx *)hDevice.pDrvPrivate;
   struct cl_clear_uav_float *c =
      (struct cl_clear_uav_float *)dc_alloc_cmd(dc, CL_OP_CLEAR_UAV_FLOAT,
                                                sizeof(*c));
   if (!c)
      return;
   c->hUAV = DC_UNWRAP_HANDLE(D3D11DDI_HUNORDEREDACCESSVIEW, hUAV);
   if (Values)
      memcpy(c->values, Values, sizeof(c->values));
   else
      memset(c->values, 0, sizeof(c->values));
}

static void APIENTRY
dc_CopyStructureCount(D3D10DDI_HDEVICE hDevice, D3D10DDI_HRESOURCE hDst,
                      UINT DstOffset, D3D11DDI_HUNORDEREDACCESSVIEW hUAV)
{
   struct aurora_deferred_ctx *dc =
      (struct aurora_deferred_ctx *)hDevice.pDrvPrivate;
   struct cl_copy_structure_count *c =
      (struct cl_copy_structure_count *)dc_alloc_cmd(
         dc, CL_OP_COPY_STRUCTURE_COUNT, sizeof(*c));
   if (!c)
      return;
   c->hDst = DC_UNWRAP_HANDLE(D3D10DDI_HRESOURCE, hDst);
   c->dst_offset = DstOffset;
   c->hUAV = DC_UNWRAP_HANDLE(D3D11DDI_HUNORDEREDACCESSVIEW, hUAV);
}

static void APIENTRY
dc_Discard(D3D10DDI_HDEVICE hDevice, D3D11DDI_HANDLETYPE ResourceType,
           VOID *hObj, const D3D10_DDI_RECT *pRects, UINT NumRects)
{
   struct aurora_deferred_ctx *dc =
      (struct aurora_deferred_ctx *)hDevice.pDrvPrivate;
   VOID *ic_obj = hObj;
#if AURORA_DC_LOCAL_HANDLES
   /* Only record resource/view handle types backed by context-local handles
    * and handled by aurora_Discard() on replay; ignore video views. */
   switch (ResourceType) {
   case D3D10DDI_HT_RESOURCE:
   case D3D10DDI_HT_RENDERTARGETVIEW:
   case D3D10DDI_HT_DEPTHSTENCILVIEW:
   case D3D10DDI_HT_SHADERRESOURCEVIEW:
   case D3D11DDI_HT_UNORDEREDACCESSVIEW:
      ic_obj = dc_unwrap_ptr(hObj);
      if (!ic_obj)
         return;
      break;
   default:
      return;
   }
#endif
   UINT n = pRects ? NumRects : 0u;
   size_t r_bytes = (size_t)n * sizeof(D3D10_DDI_RECT);
   struct cl_discard *c =
      (struct cl_discard *)dc_alloc_cmd(dc, CL_OP_DISCARD, sizeof(*c) + r_bytes);
   if (!c)
      return;
   c->res_type = ResourceType;
   c->hObj = ic_obj;
   c->num_rects = n;
   if (r_bytes)
      memcpy(c + 1, pRects, r_bytes);
}

static void APIENTRY
dc_GenerateMips(D3D10DDI_HDEVICE hDevice, D3D10DDI_HSHADERRESOURCEVIEW hSRV)
{
   struct aurora_deferred_ctx *dc =
      (struct aurora_deferred_ctx *)hDevice.pDrvPrivate;
   struct cl_gen_mips *c =
      (struct cl_gen_mips *)dc_alloc_cmd(dc, CL_OP_GEN_MIPS, sizeof(*c));
   if (c)
      c->hSRV = DC_UNWRAP_HANDLE(D3D10DDI_HSHADERRESOURCEVIEW, hSRV);
}

static void APIENTRY
dc_ResourceCopy(D3D10DDI_HDEVICE hDevice, D3D10DDI_HRESOURCE hDst,
                D3D10DDI_HRESOURCE hSrc)
{
   struct aurora_deferred_ctx *dc =
      (struct aurora_deferred_ctx *)hDevice.pDrvPrivate;
   struct cl_res_copy *c =
      (struct cl_res_copy *)dc_alloc_cmd(dc, CL_OP_RESOURCE_COPY, sizeof(*c));
   if (!c)
      return;
   c->hDst = DC_UNWRAP_HANDLE(D3D10DDI_HRESOURCE, hDst);
   c->hSrc = DC_UNWRAP_HANDLE(D3D10DDI_HRESOURCE, hSrc);
}

static void APIENTRY
dc_ResourceConvert(D3D10DDI_HDEVICE hDevice, D3D10DDI_HRESOURCE hDst,
                   D3D10DDI_HRESOURCE hSrc)
{
   struct aurora_deferred_ctx *dc =
      (struct aurora_deferred_ctx *)hDevice.pDrvPrivate;
   struct cl_res_copy *c =
      (struct cl_res_copy *)dc_alloc_cmd(dc, CL_OP_RESOURCE_CONVERT, sizeof(*c));
   if (!c)
      return;
   c->hDst = DC_UNWRAP_HANDLE(D3D10DDI_HRESOURCE, hDst);
   c->hSrc = DC_UNWRAP_HANDLE(D3D10DDI_HRESOURCE, hSrc);
}

static void
dc_record_copy_region(struct aurora_deferred_ctx *dc, enum aurora_cl_op op,
                      D3D10DDI_HRESOURCE hDst, UINT DstSub,
                      UINT DstX, UINT DstY, UINT DstZ,
                      D3D10DDI_HRESOURCE hSrc, UINT SrcSub,
                      const D3D10_DDI_BOX *pSrcBox, UINT CopyFlags)
{
   struct cl_res_copy_region *c =
      (struct cl_res_copy_region *)dc_alloc_cmd(dc, op, sizeof(*c));
   if (!c)
      return;
   c->hDst = DC_UNWRAP_HANDLE(D3D10DDI_HRESOURCE, hDst);
   c->dst_sub = DstSub;
   c->dst_x = DstX;
   c->dst_y = DstY;
   c->dst_z = DstZ;
   c->hSrc = DC_UNWRAP_HANDLE(D3D10DDI_HRESOURCE, hSrc);
   c->src_sub = SrcSub;
   c->copy_flags = CopyFlags;
   if (pSrcBox) {
      c->src_box = *pSrcBox;
      c->has_box = 1u;
   } else {
      memset(&c->src_box, 0, sizeof(c->src_box));
      c->has_box = 0u;
   }
}

static void APIENTRY
dc_ResourceCopyRegion(D3D10DDI_HDEVICE d, D3D10DDI_HRESOURCE dst, UINT dsub,
                      UINT dx, UINT dy, UINT dz, D3D10DDI_HRESOURCE src,
                      UINT ssub, const D3D10_DDI_BOX *box)
{
   dc_record_copy_region((struct aurora_deferred_ctx *)d.pDrvPrivate,
                         CL_OP_RESOURCE_COPY_REGION, dst, dsub, dx, dy, dz,
                         src, ssub, box, 0u);
}

static void APIENTRY
dc_ResourceCopyRegion_11_1(D3D10DDI_HDEVICE d, D3D10DDI_HRESOURCE dst,
                           UINT dsub, UINT dx, UINT dy, UINT dz,
                           D3D10DDI_HRESOURCE src, UINT ssub,
                           const D3D10_DDI_BOX *box, UINT flags)
{
   dc_record_copy_region((struct aurora_deferred_ctx *)d.pDrvPrivate,
                         CL_OP_RESOURCE_COPY_REGION, dst, dsub, dx, dy, dz,
                         src, ssub, box, flags);
}

static void APIENTRY
dc_ResourceConvertRegion(D3D10DDI_HDEVICE d, D3D10DDI_HRESOURCE dst, UINT dsub,
                         UINT dx, UINT dy, UINT dz, D3D10DDI_HRESOURCE src,
                         UINT ssub, const D3D10_DDI_BOX *box)
{
   dc_record_copy_region((struct aurora_deferred_ctx *)d.pDrvPrivate,
                         CL_OP_RESOURCE_CONVERT_REGION, dst, dsub, dx, dy, dz,
                         src, ssub, box, 0u);
}

static void APIENTRY
dc_ResourceConvertRegion_11_1(D3D10DDI_HDEVICE d, D3D10DDI_HRESOURCE dst,
                              UINT dsub, UINT dx, UINT dy, UINT dz,
                              D3D10DDI_HRESOURCE src, UINT ssub,
                              const D3D10_DDI_BOX *box, UINT flags)
{
   dc_record_copy_region((struct aurora_deferred_ctx *)d.pDrvPrivate,
                         CL_OP_RESOURCE_CONVERT_REGION, dst, dsub, dx, dy, dz,
                         src, ssub, box, flags);
}

static void APIENTRY
dc_ResourceResolveSubresource(D3D10DDI_HDEVICE hDevice,
                              D3D10DDI_HRESOURCE hDst, UINT DstSub,
                              D3D10DDI_HRESOURCE hSrc, UINT SrcSub,
                              DXGI_FORMAT Format)
{
   struct aurora_deferred_ctx *dc =
      (struct aurora_deferred_ctx *)hDevice.pDrvPrivate;
   struct cl_res_resolve *c =
      (struct cl_res_resolve *)dc_alloc_cmd(dc, CL_OP_RESOURCE_RESOLVE, sizeof(*c));
   if (!c)
      return;
   c->hDst = DC_UNWRAP_HANDLE(D3D10DDI_HRESOURCE, hDst);
   c->dst_sub = DstSub;
   c->hSrc = DC_UNWRAP_HANDLE(D3D10DDI_HRESOURCE, hSrc);
   c->src_sub = SrcSub;
   c->format = Format;
}

static void
dc_record_update_subresource(struct aurora_deferred_ctx *dc,
                             D3D10DDI_HRESOURCE hDst, UINT DstSub,
                             const D3D10_DDI_BOX *pDstBox,
                             const VOID *pSysMemUP, UINT RowPitch,
                             UINT DepthPitch, UINT CopyFlags)
{
   D3D10DDI_HRESOURCE ic_dst = DC_UNWRAP_HANDLE(D3D10DDI_HRESOURCE, hDst);
   struct aurora_resource *r = (struct aurora_resource *)ic_dst.pDrvPrivate;
   if (!dc || !r || !pSysMemUP)
      return;
   dc_invalidate_res_maps(dc, r, false, DstSub);

   uint8_t *copy_buf = NULL;
   UINT packed_row_pitch = 0u;
   UINT packed_depth_pitch = 0u;

   if (aurora_is_planar_yuv_format(r->dxgi_format)) {
      if (pDstBox && (pDstBox->left < 0 || pDstBox->top < 0 ||
                      pDstBox->front < 0 ||
                      pDstBox->left >= pDstBox->right ||
                      pDstBox->top >= pDstBox->bottom ||
                      pDstBox->front >= pDstBox->back))
         return;
      UINT bpp = (r->dxgi_format == DXGI_FORMAT_P010) ? 2u : 1u;
      UINT x = pDstBox ? (UINT)pDstBox->left : 0u;
      UINT y = pDstBox ? (UINT)pDstBox->top : 0u;
      UINT cw = pDstBox ? (UINT)(pDstBox->right - pDstBox->left) : r->width;
      UINT ch = pDstBox ? (UINT)(pDstBox->bottom - pDstBox->top) : r->height;
      if (x >= r->width || y >= r->height || cw == 0u || ch == 0u)
         return;
      UINT src_pitch = RowPitch ? RowPitch : cw * bpp;
      UINT uv_rows = (ch + 1u) / 2u;
      UINT row_bytes = ((cw + 1u) & ~1u) * bpp;
      size_t y_bytes = (size_t)row_bytes * (size_t)ch;
      size_t uv_bytes = (size_t)row_bytes * (size_t)uv_rows;
      copy_buf = dc_alloc_data(dc, y_bytes + uv_bytes);
      if (!copy_buf)
         return;
      const uint8_t *sy = (const uint8_t *)pSysMemUP;
      const uint8_t *suv = sy + (size_t)ch * (size_t)src_pitch;
      UINT y_copy_w = MIN2(cw * bpp, row_bytes);
      for (UINT row = 0; row < ch; ++row)
         memcpy(copy_buf + (size_t)row * row_bytes,
                sy + (size_t)row * src_pitch, y_copy_w);
      for (UINT row = 0; row < uv_rows; ++row)
         memcpy(copy_buf + y_bytes + (size_t)row * row_bytes,
                suv + (size_t)row * src_pitch, row_bytes);
      packed_row_pitch = row_bytes;
      packed_depth_pitch = (UINT)(y_bytes + uv_bytes);
   } else if (r->dim == D3D10DDIRESOURCE_BUFFER) {
      if (pDstBox && (pDstBox->left < 0 ||
                      pDstBox->left >= pDstBox->right ||
                      (UINT)pDstBox->left >= r->width))
         return;
      UINT off = pDstBox ? (UINT)pDstBox->left : 0u;
      UINT sz = pDstBox ? (UINT)(pDstBox->right - pDstBox->left) : r->width;
      if (sz > r->width - off)
         sz = r->width - off;
      if (sz == 0u)
         return;
      copy_buf = dc_alloc_data(dc, sz);
      if (!copy_buf)
         return;
      memcpy(copy_buf, pSysMemUP, sz);
      packed_row_pitch = sz;
      packed_depth_pitch = sz;
   } else {
      UINT mips = MAX2(r->mip_levels, 1u);
      UINT level = DstSub % mips;
      UINT mip_w = u_minify(r->width, level);
      UINT mip_h = u_minify(r->height, level);
      UINT mip_d = (r->dim == D3D10DDIRESOURCE_TEXTURE3D) ? u_minify(r->depth, level) : 1u;
      UINT bw_px, bh_px, bd_px;
      if (pDstBox) {
         if (pDstBox->left < 0 || pDstBox->top < 0 || pDstBox->front < 0 ||
             pDstBox->left >= pDstBox->right ||
             pDstBox->top >= pDstBox->bottom ||
             pDstBox->front >= pDstBox->back ||
             (UINT)pDstBox->left >= mip_w || (UINT)pDstBox->top >= mip_h ||
             (UINT)pDstBox->front >= mip_d ||
             (UINT)pDstBox->right > mip_w || (UINT)pDstBox->bottom > mip_h ||
             (UINT)pDstBox->back > mip_d)
            return;
         bw_px = (UINT)(pDstBox->right - pDstBox->left);
         bh_px = (UINT)(pDstBox->bottom - pDstBox->top);
         bd_px = (r->dim == D3D10DDIRESOURCE_TEXTURE3D)
                    ? (UINT)(pDstBox->back - pDstBox->front) : 1u;
      } else {
         bw_px = mip_w;
         bh_px = mip_h;
         bd_px = mip_d;
      }
      if (bw_px == 0u || bh_px == 0u || bd_px == 0u)
         return;
      UINT blk_w = MAX2(util_format_get_blockwidth(r->pipe_format), 1u);
      UINT blk_h = MAX2(util_format_get_blockheight(r->pipe_format), 1u);
      UINT blk_sz = dc_res_block_size(r);
      UINT row_bytes = DIV_ROUND_UP(bw_px, blk_w) * blk_sz;
      UINT num_rows = DIV_ROUND_UP(bh_px, blk_h);
      size_t slice_bytes = (size_t)row_bytes * (size_t)num_rows;
      if (slice_bytes == 0u || slice_bytes > SIZE_MAX / (size_t)bd_px) {
         dc->oom = true;
         dc_set_error(dc, E_OUTOFMEMORY);
         return;
      }
      size_t total = slice_bytes * (size_t)bd_px;
      copy_buf = dc_alloc_data(dc, total);
      if (!copy_buf)
         return;
      size_t src_row = RowPitch ? (size_t)RowPitch : (size_t)row_bytes;
      size_t src_depth = DepthPitch ? (size_t)DepthPitch : (src_row * (size_t)num_rows);
      const uint8_t *src = (const uint8_t *)pSysMemUP;
      for (UINT z = 0; z < bd_px; ++z) {
         const uint8_t *src_slice = src + (size_t)z * src_depth;
         uint8_t *dst_slice = copy_buf + (size_t)z * slice_bytes;
         if (src_row == row_bytes) {
            memcpy(dst_slice, src_slice, slice_bytes);
         } else {
            for (UINT y = 0; y < num_rows; ++y)
               memcpy(dst_slice + (size_t)y * row_bytes,
                      src_slice + (size_t)y * src_row, row_bytes);
         }
      }
      packed_row_pitch = row_bytes;
      packed_depth_pitch = (UINT)slice_bytes;
   }

   struct cl_update_subresource *c =
      (struct cl_update_subresource *)dc_alloc_cmd(
         dc, CL_OP_UPDATE_SUBRESOURCE, sizeof(*c));
   if (!c)
      return;
   c->hDst = ic_dst;
   c->dst_sub = DstSub;
   if (pDstBox) {
      c->dst_box = *pDstBox;
      c->has_box = 1u;
   } else {
      memset(&c->dst_box, 0, sizeof(c->dst_box));
      c->has_box = 0u;
   }
   c->row_pitch = packed_row_pitch;
   c->depth_pitch = packed_depth_pitch;
   c->copy_flags = CopyFlags;
   c->data = copy_buf;
}

static void APIENTRY
dc_ResourceUpdateSubresourceUP(D3D10DDI_HDEVICE d, D3D10DDI_HRESOURCE dst,
                               UINT sub, const D3D10_DDI_BOX *box,
                               const VOID *data, UINT row_pitch, UINT depth_pitch)
{
   dc_record_update_subresource((struct aurora_deferred_ctx *)d.pDrvPrivate,
                                dst, sub, box, data, row_pitch, depth_pitch, 0u);
}

static void APIENTRY
dc_ResourceUpdateSubresourceUP_11_1(D3D10DDI_HDEVICE d, D3D10DDI_HRESOURCE dst,
                                    UINT sub, const D3D10_DDI_BOX *box,
                                    const VOID *data, UINT row_pitch,
                                    UINT depth_pitch, UINT copy_flags)
{
   dc_record_update_subresource((struct aurora_deferred_ctx *)d.pDrvPrivate,
                                dst, sub, box, data, row_pitch, depth_pitch,
                                copy_flags);
}

/* Dynamic resource Map/Unmap on a Deferred Context:
 * - WRITE_DISCARD allocates a fresh staging snapshot buffer in the command
 *   list's data arena and schedules a CL_OP_MAP_UPLOAD_DISCARD on Unmap.
 * - WRITE_NOOVERWRITE reuses the most recently discarded staging snapshot
 *   buffer for (res, subresource) within the same command list (zero copy,
 *   zero immediate-context lock!). If no prior DISCARD exists in this command
 *   list, allocates a zeroed staging snapshot defensively. */
static void APIENTRY
dc_ResourceMap(D3D10DDI_HDEVICE hDevice, D3D10DDI_HRESOURCE hResource,
               UINT Subresource, D3D10_DDI_MAP DDIMap, UINT Flags,
               D3D10DDI_MAPPED_SUBRESOURCE *pMapped)
{
   (void)Flags;
   struct aurora_deferred_ctx *dc =
      (struct aurora_deferred_ctx *)hDevice.pDrvPrivate;
   D3D10DDI_HRESOURCE ic_res = DC_UNWRAP_HANDLE(D3D10DDI_HRESOURCE, hResource);
   struct aurora_resource *r = (struct aurora_resource *)ic_res.pDrvPrivate;
   if (!dc || !r || !pMapped || Subresource >= MAX2(r->num_subresources, 1u)) {
      dc_set_error(dc, E_INVALIDARG);
      return;
   }
   memset(pMapped, 0, sizeof(*pMapped));

   if (DDIMap != D3D10_DDI_MAP_WRITE_DISCARD &&
       DDIMap != D3D10_DDI_MAP_WRITE_NOOVERWRITE) {
      dc_set_error(dc, E_INVALIDARG);
      return;
   }

   struct aurora_dc_map_entry *e = dc_get_or_add_map(dc, r, Subresource);
   if (!e)
      return;

   if (DDIMap == D3D10_DDI_MAP_WRITE_NOOVERWRITE && e->data != NULL) {
      e->mapped = true;
      pMapped->pData = e->data;
      pMapped->RowPitch = e->row_pitch;
      pMapped->DepthPitch = e->depth_pitch;
      return;
   }

   /* Allocate a fresh staging snapshot buffer for this subresource. */
   size_t total = 0u;
   uint32_t row_pitch = 0u;
   uint32_t depth_pitch = 0u;

   if (aurora_is_planar_yuv_format(r->dxgi_format)) {
      UINT bpp = (r->dxgi_format == DXGI_FORMAT_P010) ? 2u : 1u;
      UINT uv_h = MAX2((r->height + 1u) / 2u, 1u);
      row_pitch = ((r->width + 1u) & ~1u) * bpp;
      depth_pitch = row_pitch * (r->height + uv_h);
      total = depth_pitch;
   } else if (r->dim == D3D10DDIRESOURCE_BUFFER) {
      total = r->width;
      row_pitch = r->width;
      depth_pitch = r->width;
   } else {
      UINT mips = MAX2(r->mip_levels, 1u);
      UINT level = Subresource % mips;
      UINT mip_w = u_minify(r->width, level);
      UINT mip_h = u_minify(r->height, level);
      UINT mip_d = (r->dim == D3D10DDIRESOURCE_TEXTURE3D)
                      ? u_minify(r->depth, level) : 1u;
      UINT blk_w = MAX2(util_format_get_blockwidth(r->pipe_format), 1u);
      UINT blk_h = MAX2(util_format_get_blockheight(r->pipe_format), 1u);
      UINT blk_sz = dc_res_block_size(r);
      row_pitch = DIV_ROUND_UP(mip_w, blk_w) * blk_sz;
      UINT num_rows = DIV_ROUND_UP(mip_h, blk_h);
      size_t slice = (size_t)row_pitch * (size_t)num_rows;
      if (slice == 0u || slice > SIZE_MAX / (size_t)MAX2(mip_d, 1u)) {
         dc->oom = true;
         dc_set_error(dc, E_OUTOFMEMORY);
         return;
      }
      depth_pitch = (uint32_t)slice;
      total = slice * (size_t)MAX2(mip_d, 1u);
   }

   uint8_t *buf = dc_alloc_data(dc, MAX2(total, (size_t)1u));
   if (!buf)
      return;
   if (DDIMap == D3D10_DDI_MAP_WRITE_NOOVERWRITE)
      memset(buf, 0, MAX2(total, (size_t)1u));

   e->data = buf;
   e->row_pitch = row_pitch;
   e->depth_pitch = depth_pitch;
   e->mapped = true;
   e->upload_emitted = false;

   pMapped->pData = buf;
   pMapped->RowPitch = row_pitch;
   pMapped->DepthPitch = depth_pitch;
}

static void APIENTRY
dc_ResourceUnmap(D3D10DDI_HDEVICE hDevice, D3D10DDI_HRESOURCE hResource,
                 UINT Subresource)
{
   struct aurora_deferred_ctx *dc =
      (struct aurora_deferred_ctx *)hDevice.pDrvPrivate;
   D3D10DDI_HRESOURCE ic_res = DC_UNWRAP_HANDLE(D3D10DDI_HRESOURCE, hResource);
   struct aurora_resource *r = (struct aurora_resource *)ic_res.pDrvPrivate;
   if (!dc || !r)
      return;
   struct aurora_dc_map_entry *e = dc_find_map(dc, r, Subresource);
   if (!e || !e->mapped)
      return;
   e->mapped = false;
   if (!e->upload_emitted && e->data) {
      struct cl_update_subresource *c =
         (struct cl_update_subresource *)dc_alloc_cmd(
            dc, CL_OP_MAP_UPLOAD_DISCARD, sizeof(*c));
      if (!c)
         return;
      c->hDst = ic_res;
      c->dst_sub = Subresource;
      memset(&c->dst_box, 0, sizeof(c->dst_box));
      c->has_box = 0u;
      c->row_pitch = e->row_pitch;
      c->depth_pitch = e->depth_pitch;
      c->copy_flags = D3D11_1DDI_COPY_DISCARD;
      c->data = e->data;
      e->upload_emitted = true;
   }
}

static void APIENTRY
dc_StagingResourceMap(D3D10DDI_HDEVICE hDevice, D3D10DDI_HRESOURCE hResource,
                      UINT Subresource, D3D10_DDI_MAP DDIMap, UINT Flags,
                      D3D10DDI_MAPPED_SUBRESOURCE *pMapped)
{
   (void)hResource; (void)Subresource; (void)DDIMap; (void)Flags;
   if (pMapped)
      memset(pMapped, 0, sizeof(*pMapped));
   dc_set_error((struct aurora_deferred_ctx *)hDevice.pDrvPrivate, E_INVALIDARG);
}

static void APIENTRY
dc_StagingResourceUnmap(D3D10DDI_HDEVICE hDevice, D3D10DDI_HRESOURCE hResource,
                        UINT Subresource)
{
   (void)hDevice; (void)hResource; (void)Subresource;
}

static void APIENTRY
dc_ResourceReadAfterWriteHazard(D3D10DDI_HDEVICE hDevice,
                                D3D10DDI_HRESOURCE hRes)
{
   struct aurora_deferred_ctx *dc =
      (struct aurora_deferred_ctx *)hDevice.pDrvPrivate;
   struct cl_raw_hazard *c =
      (struct cl_raw_hazard *)dc_alloc_cmd(dc, CL_OP_RAW_HAZARD, sizeof(*c));
   if (c)
      c->hRes = DC_UNWRAP_HANDLE(D3D10DDI_HRESOURCE, hRes);
}

static void APIENTRY
dc_SRVReadAfterWriteHazard(D3D10DDI_HDEVICE hDevice,
                           D3D10DDI_HSHADERRESOURCEVIEW hSRV,
                           D3D10DDI_HRESOURCE hRes)
{
   struct aurora_deferred_ctx *dc =
      (struct aurora_deferred_ctx *)hDevice.pDrvPrivate;
   struct cl_srv_raw_hazard *c =
      (struct cl_srv_raw_hazard *)dc_alloc_cmd(dc, CL_OP_SRV_RAW_HAZARD, sizeof(*c));
   if (!c)
      return;
   c->hSRV = DC_UNWRAP_HANDLE(D3D10DDI_HSHADERRESOURCEVIEW, hSRV);
   c->hRes = DC_UNWRAP_HANDLE(D3D10DDI_HRESOURCE, hRes);
}

static void APIENTRY
dc_QueryBegin(D3D10DDI_HDEVICE hDevice, D3D10DDI_HQUERY hQuery)
{
   struct aurora_deferred_ctx *dc =
      (struct aurora_deferred_ctx *)hDevice.pDrvPrivate;
   struct cl_query *c =
      (struct cl_query *)dc_alloc_cmd(dc, CL_OP_QUERY_BEGIN, sizeof(*c));
   if (c)
      c->hQuery = DC_UNWRAP_HANDLE(D3D10DDI_HQUERY, hQuery);
}

static void APIENTRY
dc_QueryEnd(D3D10DDI_HDEVICE hDevice, D3D10DDI_HQUERY hQuery)
{
   struct aurora_deferred_ctx *dc =
      (struct aurora_deferred_ctx *)hDevice.pDrvPrivate;
   struct cl_query *c =
      (struct cl_query *)dc_alloc_cmd(dc, CL_OP_QUERY_END, sizeof(*c));
   if (c)
      c->hQuery = DC_UNWRAP_HANDLE(D3D10DDI_HQUERY, hQuery);
}

static void APIENTRY
dc_QueryGetData(D3D10DDI_HDEVICE hDevice, D3D10DDI_HQUERY hQuery,
                VOID *pData, UINT DataSize, UINT Flags)
{
   (void)hQuery; (void)pData; (void)DataSize; (void)Flags;
   dc_set_error((struct aurora_deferred_ctx *)hDevice.pDrvPrivate,
                DXGI_DDI_ERR_WASSTILLDRAWING);
}

static void APIENTRY dc_Flush(D3D10DDI_HDEVICE d) { (void)d; }
static BOOL APIENTRY dc_Flush11_1(D3D10DDI_HDEVICE d, UINT f) { (void)d; (void)f; return TRUE; }
static BOOL APIENTRY dc_Flush_WDDM2_0(D3D10DDI_HDEVICE d, UINT t, UINT f) { (void)d; (void)t; (void)f; return TRUE; }
static BOOL APIENTRY dc_ResourceIsStagingBusy(D3D10DDI_HDEVICE d, D3D10DDI_HRESOURCE r) { (void)d; (void)r; return FALSE; }
static void APIENTRY dc_SetTextFilterSize(D3D10DDI_HDEVICE d, UINT w, UINT h) { (void)d; (void)w; (void)h; }
static void APIENTRY dc_SetMarker(D3D10DDI_HDEVICE d) { (void)d; }
static void APIENTRY dc_SetMarkerMode(D3D10DDI_HDEVICE d, D3DWDDM1_3DDI_MARKER_TYPE t, UINT f) { (void)d; (void)t; (void)f; }
static void APIENTRY dc_SetHardwareProtection(D3D10DDI_HDEVICE d, D3D10DDI_HRESOURCE r, BOOL p) { (void)d; (void)r; (void)p; }
static void APIENTRY dc_SetHardwareProtectionState(D3D10DDI_HDEVICE d, BOOL p) { (void)d; (void)p; }
static void APIENTRY dc_SyncTokenNoop(D3D10DDI_HDEVICE d, D3D10DDI_HRESOURCE r, HANDLE s) { (void)d; (void)r; (void)s; }
static void APIENTRY dc_RelocateD3D11(D3D10DDI_HDEVICE d, D3D11DDI_DEVICEFUNCS *p) { (void)d; (void)p; }
static void APIENTRY dc_RelocateD3D11_1(D3D10DDI_HDEVICE d, D3D11_1DDI_DEVICEFUNCS *p) { (void)d; (void)p; }
static void APIENTRY dc_RelocateWDDM1_3(D3D10DDI_HDEVICE d, D3DWDDM1_3DDI_DEVICEFUNCS *p) { (void)d; (void)p; }
static void APIENTRY dc_RelocateWDDM2_0(D3D10DDI_HDEVICE d, D3DWDDM2_0DDI_DEVICEFUNCS *p) { (void)d; (void)p; }
static void APIENTRY dc_RelocateWDDM2_1(D3D10DDI_HDEVICE d, D3DWDDM2_1DDI_DEVICEFUNCS *p) { (void)d; (void)p; }

/* Dedicated DC-side WDDM 1.3 tiled-resource no-op stubs (TiledResourcesSupportFlags
 * is 0); avoids installing IC aurora_* entrypoints into a DC function table. */
static void APIENTRY
dc_UpdateTileMappings(D3D10DDI_HDEVICE d, D3D10DDI_HRESOURCE r, UINT a,
                      const D3DWDDM1_3DDI_TILED_RESOURCE_COORDINATE *b,
                      const D3DWDDM1_3DDI_TILE_REGION_SIZE *c,
                      D3D10DDI_HRESOURCE e, UINT f, const UINT *g,
                      const UINT *h, const UINT *i, UINT j)
{
   (void)d; (void)r; (void)a; (void)b; (void)c; (void)e;
   (void)f; (void)g; (void)h; (void)i; (void)j;
}

static void APIENTRY
dc_CopyTileMappings(D3D10DDI_HDEVICE d, D3D10DDI_HRESOURCE a,
                    const D3DWDDM1_3DDI_TILED_RESOURCE_COORDINATE *b,
                    D3D10DDI_HRESOURCE c,
                    const D3DWDDM1_3DDI_TILED_RESOURCE_COORDINATE *e,
                    const D3DWDDM1_3DDI_TILE_REGION_SIZE *f, UINT g)
{
   (void)d; (void)a; (void)b; (void)c; (void)e; (void)f; (void)g;
}

static void APIENTRY
dc_CopyTiles(D3D10DDI_HDEVICE d, D3D10DDI_HRESOURCE a,
             const D3DWDDM1_3DDI_TILED_RESOURCE_COORDINATE *b,
             const D3DWDDM1_3DDI_TILE_REGION_SIZE *c,
             D3D10DDI_HRESOURCE e, UINT64 f, UINT g)
{
   (void)d; (void)a; (void)b; (void)c; (void)e; (void)f; (void)g;
}

static void APIENTRY
dc_UpdateTiles(D3D10DDI_HDEVICE d, D3D10DDI_HRESOURCE a,
               const D3DWDDM1_3DDI_TILED_RESOURCE_COORDINATE *b,
               const D3DWDDM1_3DDI_TILE_REGION_SIZE *c,
               const VOID *e, UINT f)
{
   (void)d; (void)a; (void)b; (void)c; (void)e; (void)f;
}

static void APIENTRY
dc_TiledResourceBarrier(D3D10DDI_HDEVICE d, D3D11DDI_HANDLETYPE a, VOID *b,
                        D3D11DDI_HANDLETYPE c, VOID *e)
{
   (void)d; (void)a; (void)b; (void)c; (void)e;
}

static void APIENTRY
dc_ResizeTilePool(D3D10DDI_HDEVICE d, D3D10DDI_HRESOURCE r, UINT64 s)
{
   (void)d; (void)r; (void)s;
}

static void APIENTRY
dc_AbandonCommandList(D3D10DDI_HDEVICE hDevice)
{
   struct aurora_deferred_ctx *dc =
      (struct aurora_deferred_ctx *)hDevice.pDrvPrivate;
   dc_reset_recording(dc, true);
}

static void APIENTRY
dc_DestroyDevice(D3D10DDI_HDEVICE hDevice)
{
   struct aurora_deferred_ctx *dc =
      (struct aurora_deferred_ctx *)hDevice.pDrvPrivate;
   if (!dc)
      return;
   dc_reset_recording(dc, true);
   free(dc->maps);
   dc->maps = NULL;
   dc->map_capacity = 0u;
   dc->dev = NULL;
}

#if AURORA_DC_LOCAL_HANDLES
/* =========================================================================
 * Deferred Context Context-Local Handle Create/Destroy Binding
 *
 * Keep exact per-arity APIENTRY signatures so 32-bit x86 __stdcall stack
 * cleanup is preserved across every DDI version.
 * ========================================================================= */
#define DC_DEF_CREATE4_BIND(name, TArg, TH, THRT)                           \
   static void APIENTRY name(D3D10DDI_HDEVICE hDC, const TArg *pArgs,       \
                             TH hObj, THRT hRT)                             \
   {                                                                        \
      (void)hDC; (void)pArgs;                                               \
      dc_handle_bind(hObj.pDrvPrivate, hRT.handle);                         \
   }

#define DC_DEF_CREATE5_BIND(name, TArg, TH, THRT)                           \
   static void APIENTRY name(D3D10DDI_HDEVICE hDC, const TArg *pArgs,       \
                             TH hObj, THRT hRT, const VOID *pSig)           \
   {                                                                        \
      (void)hDC; (void)pArgs; (void)pSig;                                   \
      dc_handle_bind(hObj.pDrvPrivate, hRT.handle);                         \
   }

#define DC_DEF_DESTROY_UNBIND(name, TH)                                     \
   static void APIENTRY name(D3D10DDI_HDEVICE hDC, TH hObj)                 \
   {                                                                        \
      (void)hDC;                                                            \
      dc_handle_unbind(hObj.pDrvPrivate);                                   \
   }

DC_DEF_CREATE4_BIND(dc_CreateResource, D3D11DDIARG_CREATERESOURCE,
                    D3D10DDI_HRESOURCE, D3D10DDI_HRTRESOURCE)
DC_DEF_CREATE4_BIND(dc_OpenResource, D3D10DDIARG_OPENRESOURCE,
                    D3D10DDI_HRESOURCE, D3D10DDI_HRTRESOURCE)

static void APIENTRY
dc_DestroyResource(D3D10DDI_HDEVICE hDC, D3D10DDI_HRESOURCE hObj)
{
   struct aurora_deferred_ctx *dc =
      (struct aurora_deferred_ctx *)hDC.pDrvPrivate;
   struct aurora_resource *ic_res =
      (struct aurora_resource *)dc_unwrap_ptr(hObj.pDrvPrivate);
   dc_invalidate_res_maps(dc, ic_res, true, 0u);
   dc_handle_unbind(hObj.pDrvPrivate);
}

DC_DEF_CREATE4_BIND(dc_CreateSRV, D3D11DDIARG_CREATESHADERRESOURCEVIEW,
                    D3D10DDI_HSHADERRESOURCEVIEW, D3D10DDI_HRTSHADERRESOURCEVIEW)
DC_DEF_CREATE4_BIND(dc_CreateSRV_WDDM2_0, D3DWDDM2_0DDIARG_CREATESHADERRESOURCEVIEW,
                    D3D10DDI_HSHADERRESOURCEVIEW, D3D10DDI_HRTSHADERRESOURCEVIEW)
DC_DEF_DESTROY_UNBIND(dc_DestroySRV, D3D10DDI_HSHADERRESOURCEVIEW)

DC_DEF_CREATE4_BIND(dc_CreateRTV, D3D10DDIARG_CREATERENDERTARGETVIEW,
                    D3D10DDI_HRENDERTARGETVIEW, D3D10DDI_HRTRENDERTARGETVIEW)
DC_DEF_CREATE4_BIND(dc_CreateRTV_WDDM2_0, D3DWDDM2_0DDIARG_CREATERENDERTARGETVIEW,
                    D3D10DDI_HRENDERTARGETVIEW, D3D10DDI_HRTRENDERTARGETVIEW)
DC_DEF_DESTROY_UNBIND(dc_DestroyRTV, D3D10DDI_HRENDERTARGETVIEW)

DC_DEF_CREATE4_BIND(dc_CreateDSV, D3D11DDIARG_CREATEDEPTHSTENCILVIEW,
                    D3D10DDI_HDEPTHSTENCILVIEW, D3D10DDI_HRTDEPTHSTENCILVIEW)
DC_DEF_DESTROY_UNBIND(dc_DestroyDSV, D3D10DDI_HDEPTHSTENCILVIEW)

DC_DEF_CREATE4_BIND(dc_CreateElementLayout, D3D10DDIARG_CREATEELEMENTLAYOUT,
                    D3D10DDI_HELEMENTLAYOUT, D3D10DDI_HRTELEMENTLAYOUT)
DC_DEF_DESTROY_UNBIND(dc_DestroyElementLayout, D3D10DDI_HELEMENTLAYOUT)

DC_DEF_CREATE4_BIND(dc_CreateBlendState_10, D3D10_1_DDI_BLEND_DESC,
                    D3D10DDI_HBLENDSTATE, D3D10DDI_HRTBLENDSTATE)
DC_DEF_CREATE4_BIND(dc_CreateBlendState_11_1, D3D11_1_DDI_BLEND_DESC,
                    D3D10DDI_HBLENDSTATE, D3D10DDI_HRTBLENDSTATE)
DC_DEF_DESTROY_UNBIND(dc_DestroyBlendState, D3D10DDI_HBLENDSTATE)

DC_DEF_CREATE4_BIND(dc_CreateDepthStencilState, D3D10_DDI_DEPTH_STENCIL_DESC,
                    D3D10DDI_HDEPTHSTENCILSTATE, D3D10DDI_HRTDEPTHSTENCILSTATE)
DC_DEF_DESTROY_UNBIND(dc_DestroyDepthStencilState, D3D10DDI_HDEPTHSTENCILSTATE)

DC_DEF_CREATE4_BIND(dc_CreateRasterizerState_10, D3D10_DDI_RASTERIZER_DESC,
                    D3D10DDI_HRASTERIZERSTATE, D3D10DDI_HRTRASTERIZERSTATE)
DC_DEF_CREATE4_BIND(dc_CreateRasterizerState_11_1, D3D11_1_DDI_RASTERIZER_DESC,
                    D3D10DDI_HRASTERIZERSTATE, D3D10DDI_HRTRASTERIZERSTATE)
DC_DEF_CREATE4_BIND(dc_CreateRasterizerState_WDDM2_0, D3DWDDM2_0DDI_RASTERIZER_DESC,
                    D3D10DDI_HRASTERIZERSTATE, D3D10DDI_HRTRASTERIZERSTATE)
DC_DEF_DESTROY_UNBIND(dc_DestroyRasterizerState, D3D10DDI_HRASTERIZERSTATE)

DC_DEF_CREATE5_BIND(dc_CreateShader, UINT, D3D10DDI_HSHADER, D3D10DDI_HRTSHADER)
DC_DEF_CREATE5_BIND(dc_CreateGSWithSO, D3D11DDIARG_CREATEGEOMETRYSHADERWITHSTREAMOUTPUT,
                    D3D10DDI_HSHADER, D3D10DDI_HRTSHADER)
DC_DEF_CREATE4_BIND(dc_CreateComputeShader, UINT, D3D10DDI_HSHADER, D3D10DDI_HRTSHADER)
DC_DEF_DESTROY_UNBIND(dc_DestroyShader, D3D10DDI_HSHADER)

DC_DEF_CREATE4_BIND(dc_CreateSampler, D3D10_DDI_SAMPLER_DESC,
                    D3D10DDI_HSAMPLER, D3D10DDI_HRTSAMPLER)
DC_DEF_DESTROY_UNBIND(dc_DestroySampler, D3D10DDI_HSAMPLER)

DC_DEF_CREATE4_BIND(dc_CreateQuery, D3D10DDIARG_CREATEQUERY,
                    D3D10DDI_HQUERY, D3D10DDI_HRTQUERY)
DC_DEF_CREATE4_BIND(dc_CreateQuery_WDDM2_0, D3DWDDM2_0DDIARG_CREATEQUERY,
                    D3D10DDI_HQUERY, D3D10DDI_HRTQUERY)
DC_DEF_DESTROY_UNBIND(dc_DestroyQuery, D3D10DDI_HQUERY)

DC_DEF_CREATE4_BIND(dc_CreateUAV, D3D11DDIARG_CREATEUNORDEREDACCESSVIEW,
                    D3D11DDI_HUNORDEREDACCESSVIEW, D3D11DDI_HRTUNORDEREDACCESSVIEW)
DC_DEF_CREATE4_BIND(dc_CreateUAV_WDDM2_0, D3DWDDM2_0DDIARG_CREATEUNORDEREDACCESSVIEW,
                    D3D11DDI_HUNORDEREDACCESSVIEW, D3D11DDI_HRTUNORDEREDACCESSVIEW)
DC_DEF_DESTROY_UNBIND(dc_DestroyUAV, D3D11DDI_HUNORDEREDACCESSVIEW)

static void APIENTRY
dc_DestroyCommandList(D3D10DDI_HDEVICE hDC, D3D11DDI_HCOMMANDLIST hCL)
{
   /* D3D11DDI_HT_COMMANDLIST advertises DriverPrivateSize == 0; never touch
    * hCL.pDrvPrivate on the DC path. */
   (void)hDC; (void)hCL;
}

static void APIENTRY
dc_AssignDebugBinary(D3D10DDI_HDEVICE hDC, D3D10DDI_HSHADER hShader,
                     UINT Size, const VOID *pData)
{
   (void)hDC; (void)hShader; (void)Size; (void)pData;
}

#undef DC_DEF_CREATE4_BIND
#undef DC_DEF_CREATE5_BIND
#undef DC_DEF_DESTROY_UNBIND
#endif /* AURORA_DC_LOCAL_HANDLES */

/* =========================================================================
 * Deferred Context Function Table Population
 * ========================================================================= */
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wcast-function-type"

static void
fill_dc_d3d11_funcs(D3D11DDI_DEVICEFUNCS *p, bool has_build2)
{
   p->pfnDefaultConstantBufferUpdateSubresourceUP = dc_ResourceUpdateSubresourceUP;
   p->pfnVsSetConstantBuffers                     = dc_VsSetConstantBuffers10;
   p->pfnPsSetShaderResources                     = dc_PsSetShaderResources;
   p->pfnPsSetShader                              = dc_PsSetShader;
   p->pfnPsSetSamplers                            = dc_PsSetSamplers;
   p->pfnVsSetShader                              = dc_VsSetShader;
   p->pfnDrawIndexed                              = dc_DrawIndexed;
   p->pfnDraw                                     = dc_Draw;
   p->pfnDynamicIABufferMapNoOverwrite            = dc_ResourceMap;
   p->pfnDynamicIABufferUnmap                     = dc_ResourceUnmap;
   p->pfnDynamicConstantBufferMapDiscard          = dc_ResourceMap;
   p->pfnDynamicIABufferMapDiscard                = dc_ResourceMap;
   p->pfnDynamicConstantBufferUnmap               = dc_ResourceUnmap;
   p->pfnPsSetConstantBuffers                     = dc_PsSetConstantBuffers10;
   p->pfnIaSetInputLayout                         = dc_IaSetInputLayout;
   p->pfnIaSetVertexBuffers                       = dc_IaSetVertexBuffers;
   p->pfnIaSetIndexBuffer                         = dc_IaSetIndexBuffer;

   p->pfnDrawIndexedInstanced                     = dc_DrawIndexedInstanced;
   p->pfnDrawInstanced                            = dc_DrawInstanced;
   p->pfnDynamicResourceMapDiscard                = dc_ResourceMap;
   p->pfnDynamicResourceUnmap                     = dc_ResourceUnmap;
   p->pfnGsSetConstantBuffers                     = dc_GsSetConstantBuffers10;
   p->pfnGsSetShader                              = dc_GsSetShader;
   p->pfnIaSetTopology                            = dc_IaSetTopology;
   p->pfnStagingResourceMap                       = dc_StagingResourceMap;
   p->pfnStagingResourceUnmap                     = dc_StagingResourceUnmap;
   p->pfnVsSetShaderResources                     = dc_VsSetShaderResources;
   p->pfnVsSetSamplers                            = dc_VsSetSamplers;
   p->pfnGsSetShaderResources                     = dc_GsSetShaderResources;
   p->pfnGsSetSamplers                            = dc_GsSetSamplers;
   p->pfnSetRenderTargets                         = dc_SetRenderTargets;
   p->pfnShaderResourceViewReadAfterWriteHazard   = dc_SRVReadAfterWriteHazard;
   p->pfnResourceReadAfterWriteHazard             = dc_ResourceReadAfterWriteHazard;
   p->pfnSetBlendState                            = dc_SetBlendState;
   p->pfnSetDepthStencilState                     = dc_SetDepthStencilState;
   p->pfnSetRasterizerState                       = dc_SetRasterizerState;
   p->pfnQueryEnd                                 = dc_QueryEnd;
   p->pfnQueryBegin                               = dc_QueryBegin;
   p->pfnResourceCopyRegion                       = dc_ResourceCopyRegion;
   p->pfnResourceUpdateSubresourceUP              = dc_ResourceUpdateSubresourceUP;
   p->pfnSoSetTargets                             = dc_SoSetTargets;
   p->pfnDrawAuto                                 = dc_DrawAuto;
   p->pfnSetViewports                             = dc_SetViewports;
   p->pfnSetScissorRects                          = dc_SetScissorRects;
   p->pfnClearRenderTargetView                    = dc_ClearRenderTargetView;
   p->pfnClearDepthStencilView                    = dc_ClearDepthStencilView;
   p->pfnSetPredication                           = dc_SetPredication;
   p->pfnQueryGetData                             = dc_QueryGetData;
   p->pfnFlush                                    = dc_Flush;
   p->pfnGenMips                                  = dc_GenerateMips;
   p->pfnResourceCopy                             = dc_ResourceCopy;
   p->pfnResourceResolveSubresource               = dc_ResourceResolveSubresource;

   p->pfnResourceMap                              = dc_ResourceMap;
   p->pfnResourceUnmap                            = dc_ResourceUnmap;
   p->pfnResourceIsStagingBusy                    = dc_ResourceIsStagingBusy;
   p->pfnRelocateDeviceFuncs                      = dc_RelocateD3D11;
#if AURORA_DC_LOCAL_HANDLES
   p->pfnCreateResource                           = dc_CreateResource;
   p->pfnOpenResource                             = dc_OpenResource;
   p->pfnDestroyResource                          = dc_DestroyResource;
   p->pfnCreateShaderResourceView                 = dc_CreateSRV;
   p->pfnDestroyShaderResourceView                = dc_DestroySRV;
   p->pfnCreateRenderTargetView                   = dc_CreateRTV;
   p->pfnDestroyRenderTargetView                  = dc_DestroyRTV;
   p->pfnCreateDepthStencilView                   = dc_CreateDSV;
   p->pfnDestroyDepthStencilView                  = dc_DestroyDSV;
   p->pfnCreateElementLayout                      = dc_CreateElementLayout;
   p->pfnDestroyElementLayout                     = dc_DestroyElementLayout;
   p->pfnCreateBlendState                         = dc_CreateBlendState_10;
   p->pfnDestroyBlendState                        = dc_DestroyBlendState;
   p->pfnCreateDepthStencilState                  = dc_CreateDepthStencilState;
   p->pfnDestroyDepthStencilState                 = dc_DestroyDepthStencilState;
   p->pfnCreateRasterizerState                    = dc_CreateRasterizerState_10;
   p->pfnDestroyRasterizerState                   = dc_DestroyRasterizerState;
   p->pfnCreateVertexShader                       = (PFND3D10DDI_CREATEVERTEXSHADER)dc_CreateShader;
   p->pfnCreateGeometryShader                     = (PFND3D10DDI_CREATEGEOMETRYSHADER)dc_CreateShader;
   p->pfnCreatePixelShader                        = (PFND3D10DDI_CREATEPIXELSHADER)dc_CreateShader;
   p->pfnCreateGeometryShaderWithStreamOutput     = (PFND3D11DDI_CREATEGEOMETRYSHADERWITHSTREAMOUTPUT)dc_CreateGSWithSO;
   p->pfnDestroyShader                            = dc_DestroyShader;
   p->pfnCreateSampler                            = dc_CreateSampler;
   p->pfnDestroySampler                           = dc_DestroySampler;
   p->pfnCreateQuery                              = dc_CreateQuery;
   p->pfnDestroyQuery                             = dc_DestroyQuery;
#endif
   p->pfnDestroyDevice                            = dc_DestroyDevice;
   p->pfnSetTextFilterSize                        = dc_SetTextFilterSize;
   p->pfnResourceConvert                          = dc_ResourceConvert;
   p->pfnResourceConvertRegion                    = dc_ResourceConvertRegion;

   p->pfnDrawIndexedInstancedIndirect             = dc_DrawIndexedInstancedIndirect;
   p->pfnDrawInstancedIndirect                    = dc_DrawInstancedIndirect;
   p->pfnHsSetShaderResources                     = dc_HsSetShaderResources;
   p->pfnHsSetShader                              = dc_HsSetShader;
   p->pfnHsSetSamplers                            = dc_HsSetSamplers;
   p->pfnHsSetConstantBuffers                     = dc_HsSetConstantBuffers10;
   p->pfnDsSetShaderResources                     = dc_DsSetShaderResources;
   p->pfnDsSetShader                              = dc_DsSetShader;
   p->pfnDsSetSamplers                            = dc_DsSetSamplers;
   p->pfnDsSetConstantBuffers                     = dc_DsSetConstantBuffers10;
#if AURORA_DC_LOCAL_HANDLES
   p->pfnCreateHullShader                         = (PFND3D11DDI_CREATEHULLSHADER)dc_CreateShader;
   p->pfnCreateDomainShader                       = (PFND3D11DDI_CREATEDOMAINSHADER)dc_CreateShader;
#endif
   p->pfnAbandonCommandList                       = dc_AbandonCommandList;
#if AURORA_DC_LOCAL_HANDLES
   p->pfnDestroyCommandList                       = dc_DestroyCommandList;
#endif
   p->pfnPsSetShaderWithIfaces                    = dc_PsSetShaderWithIfaces;
   p->pfnVsSetShaderWithIfaces                    = dc_VsSetShaderWithIfaces;
   p->pfnGsSetShaderWithIfaces                    = dc_GsSetShaderWithIfaces;
   p->pfnHsSetShaderWithIfaces                    = dc_HsSetShaderWithIfaces;
   p->pfnDsSetShaderWithIfaces                    = dc_DsSetShaderWithIfaces;
   p->pfnCsSetShaderWithIfaces                    = dc_CsSetShaderWithIfaces;
#if AURORA_DC_LOCAL_HANDLES
   p->pfnCreateComputeShader                      = dc_CreateComputeShader;
#endif
   p->pfnCsSetShader                              = dc_CsSetShader;
   p->pfnCsSetShaderResources                     = dc_CsSetShaderResources;
   p->pfnCsSetSamplers                            = dc_CsSetSamplers;
   p->pfnCsSetConstantBuffers                     = dc_CsSetConstantBuffers10;
#if AURORA_DC_LOCAL_HANDLES
   p->pfnCreateUnorderedAccessView                = dc_CreateUAV;
   p->pfnDestroyUnorderedAccessView               = dc_DestroyUAV;
#endif
   p->pfnClearUnorderedAccessViewUint             = dc_ClearUAVUint;
   p->pfnClearUnorderedAccessViewFloat            = dc_ClearUAVFloat;
   p->pfnCsSetUnorderedAccessViews                = dc_CsSetUAVs;
   p->pfnDispatch                                 = dc_Dispatch;
   p->pfnDispatchIndirect                         = dc_DispatchIndirect;
   p->pfnSetResourceMinLOD                        = dc_SetResourceMinLOD;
   p->pfnCopyStructureCount                       = dc_CopyStructureCount;

   if (has_build2)
      p->pfnRecycleCommandList                    = aurora_RecycleCommandList;
}

static void
fill_dc_d3d11_1_funcs(D3D11_1DDI_DEVICEFUNCS *p)
{
   fill_dc_d3d11_funcs((D3D11DDI_DEVICEFUNCS *)p, true);
   p->pfnDefaultConstantBufferUpdateSubresourceUP = dc_ResourceUpdateSubresourceUP_11_1;
   p->pfnVsSetConstantBuffers                     = dc_VsSetConstantBuffers11_1;
   p->pfnPsSetConstantBuffers                     = dc_PsSetConstantBuffers11_1;
   p->pfnGsSetConstantBuffers                     = dc_GsSetConstantBuffers11_1;
   p->pfnHsSetConstantBuffers                     = dc_HsSetConstantBuffers11_1;
   p->pfnDsSetConstantBuffers                     = dc_DsSetConstantBuffers11_1;
   p->pfnCsSetConstantBuffers                     = dc_CsSetConstantBuffers11_1;
   p->pfnResourceCopyRegion                       = dc_ResourceCopyRegion_11_1;
   p->pfnResourceConvertRegion                    = dc_ResourceConvertRegion_11_1;
   p->pfnResourceUpdateSubresourceUP              = dc_ResourceUpdateSubresourceUP_11_1;
   p->pfnFlush                                    = dc_Flush11_1;
#if AURORA_DC_LOCAL_HANDLES
   p->pfnCreateBlendState                         = dc_CreateBlendState_11_1;
   p->pfnCreateRasterizerState                    = dc_CreateRasterizerState_11_1;
   p->pfnCreateVertexShader                       = (PFND3D11_1DDI_CREATEVERTEXSHADER)dc_CreateShader;
   p->pfnCreateGeometryShader                     = (PFND3D11_1DDI_CREATEGEOMETRYSHADER)dc_CreateShader;
   p->pfnCreatePixelShader                        = (PFND3D11_1DDI_CREATEPIXELSHADER)dc_CreateShader;
   p->pfnCreateGeometryShaderWithStreamOutput     = (PFND3D11_1DDI_CREATEGEOMETRYSHADERWITHSTREAMOUTPUT)dc_CreateGSWithSO;
   p->pfnCreateHullShader                         = (PFND3D11_1DDI_CREATEHULLSHADER)dc_CreateShader;
   p->pfnCreateDomainShader                       = (PFND3D11_1DDI_CREATEDOMAINSHADER)dc_CreateShader;
#endif
   p->pfnDiscard                                  = dc_Discard;
#if AURORA_DC_LOCAL_HANDLES
   p->pfnAssignDebugBinary                        = dc_AssignDebugBinary;
#endif
   p->pfnDynamicConstantBufferMapNoOverwrite      = dc_ResourceMap;
   p->pfnRelocateDeviceFuncs                      = dc_RelocateD3D11_1;
   p->pfnClearView                                = dc_ClearView;
}

static void
fill_dc_wddm1_3_funcs(D3DWDDM1_3DDI_DEVICEFUNCS *p)
{
   fill_dc_d3d11_1_funcs((D3D11_1DDI_DEVICEFUNCS *)p);
   p->pfnRelocateDeviceFuncs  = dc_RelocateWDDM1_3;
   p->pfnUpdateTileMappings   = dc_UpdateTileMappings;
   p->pfnCopyTileMappings     = dc_CopyTileMappings;
   p->pfnCopyTiles            = dc_CopyTiles;
   p->pfnUpdateTiles          = dc_UpdateTiles;
   p->pfnTiledResourceBarrier = dc_TiledResourceBarrier;
   p->pfnResizeTilePool       = dc_ResizeTilePool;
   p->pfnSetMarker            = dc_SetMarker;
   p->pfnSetMarkerMode        = dc_SetMarkerMode;
}

static void
fill_dc_wddm2_0_funcs(D3DWDDM2_0DDI_DEVICEFUNCS *p)
{
   fill_dc_wddm1_3_funcs((D3DWDDM1_3DDI_DEVICEFUNCS *)p);
   p->pfnRelocateDeviceFuncs        = dc_RelocateWDDM2_0;
#if AURORA_DC_LOCAL_HANDLES
   p->pfnCreateShaderResourceView   = dc_CreateSRV_WDDM2_0;
   p->pfnCreateRenderTargetView     = dc_CreateRTV_WDDM2_0;
   p->pfnCreateRasterizerState      = dc_CreateRasterizerState_WDDM2_0;
   p->pfnCreateQuery                = dc_CreateQuery_WDDM2_0;
   p->pfnCreateUnorderedAccessView  = dc_CreateUAV_WDDM2_0;
#endif
   p->pfnFlush                      = dc_Flush_WDDM2_0;
   p->pfnSetHardwareProtection      = dc_SetHardwareProtection;
   p->pfnSetHardwareProtectionState = dc_SetHardwareProtectionState;
}

static void
fill_dc_wddm2_1_funcs(D3DWDDM2_1DDI_DEVICEFUNCS *p)
{
   fill_dc_wddm2_0_funcs((D3DWDDM2_0DDI_DEVICEFUNCS *)p);
   p->pfnRelocateDeviceFuncs = dc_RelocateWDDM2_1;
   p->pfnAcquireResource     = (PFND3DWDDM2_1DDI_SYNC_TOKEN)dc_SyncTokenNoop;
   p->pfnReleaseResource     = (PFND3DWDDM2_1DDI_SYNC_TOKEN)dc_SyncTokenNoop;
}

#pragma GCC diagnostic pop

/* =========================================================================
 * Immediate Context Command List & Deferred Context DDI Entrypoints
 * ========================================================================= */
void APIENTRY
aurora_CheckDeferredContextHandleSizes(D3D10DDI_HDEVICE hDevice,
                                       UINT *pHSizes,
                                       D3D11DDI_HANDLESIZE *pHandleSize)
{
#if AURORA_DC_LOCAL_HANDLES
   static const D3D11DDI_HANDLETYPE k_d3d11_0_types[] = {
      D3D10DDI_HT_RESOURCE,
      D3D10DDI_HT_SHADERRESOURCEVIEW,
      D3D10DDI_HT_RENDERTARGETVIEW,
      D3D10DDI_HT_DEPTHSTENCILVIEW,
      D3D10DDI_HT_SHADER,
      D3D10DDI_HT_ELEMENTLAYOUT,
      D3D10DDI_HT_BLENDSTATE,
      D3D10DDI_HT_DEPTHSTENCILSTATE,
      D3D10DDI_HT_RASTERIZERSTATE,
      D3D10DDI_HT_SAMPLERSTATE,
      D3D10DDI_HT_QUERY,
      D3D11DDI_HT_COMMANDLIST,
      D3D11DDI_HT_UNORDEREDACCESSVIEW,
   };
   static const D3D11DDI_HANDLETYPE k_d3d11_1_types[] = {
      D3D10DDI_HT_RESOURCE,
      D3D10DDI_HT_SHADERRESOURCEVIEW,
      D3D10DDI_HT_RENDERTARGETVIEW,
      D3D10DDI_HT_DEPTHSTENCILVIEW,
      D3D10DDI_HT_SHADER,
      D3D10DDI_HT_ELEMENTLAYOUT,
      D3D10DDI_HT_BLENDSTATE,
      D3D10DDI_HT_DEPTHSTENCILSTATE,
      D3D10DDI_HT_RASTERIZERSTATE,
      D3D10DDI_HT_SAMPLERSTATE,
      D3D10DDI_HT_QUERY,
      D3D11DDI_HT_COMMANDLIST,
      D3D11DDI_HT_UNORDEREDACCESSVIEW,
      D3D11_1DDI_HT_DECODE,
      D3D11_1DDI_HT_VIDEOPROCESSORENUM,
      D3D11_1DDI_HT_VIDEOPROCESSOR,
      D3D11_1DDI_HT_VIDEODECODEROUTPUTVIEW,
      D3D11_1DDI_HT_VIDEOPROCESSORINPUTVIEW,
      D3D11_1DDI_HT_VIDEOPROCESSOROUTPUTVIEW,
   };

   if (!pHSizes)
      return;

   struct aurora_device *dev = (struct aurora_device *)hDevice.pDrvPrivate;
   bool is_11_0 = (dev != NULL &&
                   dev->interface_version < D3D11_1_DDI_INTERFACE_VERSION);
   const D3D11DDI_HANDLETYPE *types =
      is_11_0 ? k_d3d11_0_types : k_d3d11_1_types;
   UINT count = is_11_0
                   ? (UINT)(sizeof(k_d3d11_0_types) / sizeof(k_d3d11_0_types[0]))
                   : (UINT)(sizeof(k_d3d11_1_types) / sizeof(k_d3d11_1_types[0]));

   /* Report every (HandleType, DriverPrivateSize) pair that
    * CalcDeferredContextHandleSize() can return so d3d11.dll registers each
    * slot size in its deferred handle pool. */
   if (pHandleSize && *pHSizes >= count) {
      for (UINT i = 0u; i < count; ++i) {
         pHandleSize[i].HandleType = types[i];
         pHandleSize[i].DriverPrivateSize = dc_handle_size_for_type(types[i]);
      }
   }
   *pHSizes = count;
#else
   (void)hDevice; (void)pHandleSize;
   if (pHSizes)
      *pHSizes = 0u;
#endif
}

SIZE_T APIENTRY
aurora_CalcDeferredContextHandleSize(D3D10DDI_HDEVICE hDevice,
                                     D3D11DDI_HANDLETYPE HandleType,
                                     VOID *pICObject)
{
   (void)hDevice; (void)pICObject;
#if AURORA_DC_LOCAL_HANDLES
   return dc_handle_size_for_type(HandleType);
#else
   (void)HandleType;
   return 0u;
#endif
}

SIZE_T APIENTRY
aurora_CalcPrivateDeferredContextSize(
   D3D10DDI_HDEVICE hDevice,
   const D3D11DDIARG_CALCPRIVATEDEFERREDCONTEXTSIZE *pArgs)
{
   (void)hDevice; (void)pArgs;
   return sizeof(struct aurora_deferred_ctx);
}

static HRESULT
create_deferred_context_common(struct aurora_device *dev,
                               const D3D11DDIARG_CREATEDEFERREDCONTEXT *pArgs,
                               bool recycle)
{
   if (!dev || !pArgs || !pArgs->hDrvContext.pDrvPrivate)
      return E_INVALIDARG;

   /* Validate negotiated interface version and non-NULL table pointer before
    * mutating dc state (especially important on RecycleCreateDeferredContext). */
   switch (dev->interface_version) {
   case D3D11_0_DDI_INTERFACE_VERSION:
      if (!pArgs->p11ContextFuncs)
         return E_INVALIDARG;
      break;
   case D3D11_1_DDI_INTERFACE_VERSION:
      if (!pArgs->p11_1ContextFuncs)
         return E_INVALIDARG;
      break;
   case D3DWDDM1_3_DDI_INTERFACE_VERSION:
      if (!pArgs->pWDDM1_3ContextFuncs)
         return E_INVALIDARG;
      break;
   case D3DWDDM2_0_DDI_INTERFACE_VERSION:
      if (!pArgs->pWDDM2_0ContextFuncs)
         return E_INVALIDARG;
      break;
   case D3DWDDM2_1_DDI_INTERFACE_VERSION:
      if (!pArgs->pWDDM2_1ContextFuncs)
         return E_INVALIDARG;
      break;
   default:
      return E_FAIL;
   }

   struct aurora_deferred_ctx *dc =
      (struct aurora_deferred_ctx *)pArgs->hDrvContext.pDrvPrivate;
   struct aurora_dc_map_entry *saved_maps = NULL;
   UINT saved_map_capacity = 0u;
   if (recycle) {
      dc_reset_recording(dc, true);
      saved_maps = dc->maps;
      saved_map_capacity = dc->map_capacity;
   }
   memset(dc, 0, sizeof(*dc));
   dc->maps = saved_maps;
   dc->map_capacity = saved_map_capacity;
   dc->dev = dev;
   dc->hRTCoreLayer = pArgs->hRTCoreLayer;
   dc->um_callbacks = pArgs->p11UMCallbacks;
   dc->interface_version = dev->interface_version;

   /* Explicitly clear the negotiated function table to zero first so every
    * IC-only slot (pfnCalcPrivate*, pfnCheck*, pfnCommandListExecute,
    * pfnCreateDeferredContext, pfnCreateCommandList, pfnRecycleCreate*,
    * pfnRecycleDestroyCommandList, pfnGetMipPacking, pfnGetResourceLayout,
    * pfnRetrieveShaderComment) is guaranteed NULL without ever writing past
    * a pre-Build-2 D3D11DDI_DEVICEFUNCS table. */
   switch (dev->interface_version) {
   case D3D11_0_DDI_INTERFACE_VERSION:
      memset(pArgs->p11ContextFuncs, 0,
             dev->has_cl_build2
                ? sizeof(*pArgs->p11ContextFuncs)
                : offsetof(D3D11DDI_DEVICEFUNCS, pfnRecycleCommandList));
      fill_dc_d3d11_funcs(pArgs->p11ContextFuncs, dev->has_cl_build2);
      break;
   case D3D11_1_DDI_INTERFACE_VERSION:
      memset(pArgs->p11_1ContextFuncs, 0, sizeof(*pArgs->p11_1ContextFuncs));
      fill_dc_d3d11_1_funcs(pArgs->p11_1ContextFuncs);
      break;
   case D3DWDDM1_3_DDI_INTERFACE_VERSION:
      memset(pArgs->pWDDM1_3ContextFuncs, 0, sizeof(*pArgs->pWDDM1_3ContextFuncs));
      fill_dc_wddm1_3_funcs(pArgs->pWDDM1_3ContextFuncs);
      break;
   case D3DWDDM2_0_DDI_INTERFACE_VERSION:
      memset(pArgs->pWDDM2_0ContextFuncs, 0, sizeof(*pArgs->pWDDM2_0ContextFuncs));
      fill_dc_wddm2_0_funcs(pArgs->pWDDM2_0ContextFuncs);
      break;
   case D3DWDDM2_1_DDI_INTERFACE_VERSION:
      memset(pArgs->pWDDM2_1ContextFuncs, 0, sizeof(*pArgs->pWDDM2_1ContextFuncs));
      fill_dc_wddm2_1_funcs(pArgs->pWDDM2_1ContextFuncs);
      break;
   default:
      return E_FAIL;
   }
   return S_OK;
}

void APIENTRY
aurora_CreateDeferredContext(D3D10DDI_HDEVICE hDevice,
                             const D3D11DDIARG_CREATEDEFERREDCONTEXT *pArgs)
{
   struct aurora_device *dev = (struct aurora_device *)hDevice.pDrvPrivate;
   HRESULT hr = create_deferred_context_common(dev, pArgs, false);
   if (FAILED(hr))
      aurora_set_error(dev, hr);
}

HRESULT APIENTRY
aurora_RecycleCreateDeferredContext(
   D3D10DDI_HDEVICE hDevice, const D3D11DDIARG_CREATEDEFERREDCONTEXT *pArgs)
{
   struct aurora_device *dev = (struct aurora_device *)hDevice.pDrvPrivate;
   return create_deferred_context_common(dev, pArgs, true);
}

void APIENTRY
aurora_IcAbandonCommandList(D3D10DDI_HDEVICE hDevice)
{
   (void)hDevice;
}

SIZE_T APIENTRY
aurora_CalcPrivateCommandListSize(D3D10DDI_HDEVICE hDevice,
                                  const D3D11DDIARG_CREATECOMMANDLIST *pArgs)
{
   (void)hDevice; (void)pArgs;
   return sizeof(struct aurora_command_list);
}

static HRESULT
create_command_list_common(const D3D11DDIARG_CREATECOMMANDLIST *pArgs,
                           D3D11DDI_HCOMMANDLIST hCL)
{
   struct aurora_command_list *cl =
      (struct aurora_command_list *)hCL.pDrvPrivate;
   if (!cl)
      return E_INVALIDARG;
   memset(cl, 0, sizeof(*cl));

   struct aurora_deferred_ctx *dc =
      pArgs ? (struct aurora_deferred_ctx *)pArgs->hDeferredContext.pDrvPrivate
            : NULL;
   if (!dc)
      return S_OK;

   if (dc->oom) {
      dc_reset_recording(dc, true);
      return E_OUTOFMEMORY;
   }

   /* Transfer recorded command stream and immutable staging payloads to cl. */
   cl->cmd_head = dc->cmd_head;
   cl->data_head = dc->data_head;
   dc_reset_recording(dc, false);
   return S_OK;
}

void APIENTRY
aurora_CreateCommandList(D3D10DDI_HDEVICE hDevice,
                         const D3D11DDIARG_CREATECOMMANDLIST *pArgs,
                         D3D11DDI_HCOMMANDLIST hCL,
                         D3D11DDI_HRTCOMMANDLIST hRTCL)
{
   (void)hRTCL;
   struct aurora_device *dev = (struct aurora_device *)hDevice.pDrvPrivate;
   HRESULT hr = create_command_list_common(pArgs, hCL);
   if (FAILED(hr))
      aurora_set_error(dev, hr);
}

HRESULT APIENTRY
aurora_RecycleCreateCommandList(D3D10DDI_HDEVICE hDevice,
                                const D3D11DDIARG_CREATECOMMANDLIST *pArgs,
                                D3D11DDI_HCOMMANDLIST hCL,
                                D3D11DDI_HRTCOMMANDLIST hRTCL)
{
   (void)hDevice; (void)hRTCL;
   struct aurora_command_list *cl =
      (struct aurora_command_list *)hCL.pDrvPrivate;
   if (cl) {
      cl_free_chunks(cl->cmd_head);
      cl_free_data_blks(cl->data_head);
      cl->cmd_head = NULL;
      cl->data_head = NULL;
   }
   return create_command_list_common(pArgs, hCL);
}

static void
destroy_command_list_common(D3D11DDI_HCOMMANDLIST hCL)
{
   struct aurora_command_list *cl =
      (struct aurora_command_list *)hCL.pDrvPrivate;
   if (!cl)
      return;
   cl_free_chunks(cl->cmd_head);
   cl_free_data_blks(cl->data_head);
   cl->cmd_head = NULL;
   cl->data_head = NULL;
}

void APIENTRY
aurora_DestroyCommandList(D3D10DDI_HDEVICE hDevice, D3D11DDI_HCOMMANDLIST hCL)
{
   (void)hDevice;
   destroy_command_list_common(hCL);
}

void APIENTRY
aurora_RecycleDestroyCommandList(D3D10DDI_HDEVICE hDevice,
                                 D3D11DDI_HCOMMANDLIST hCL)
{
   (void)hDevice;
   destroy_command_list_common(hCL);
}

void APIENTRY
aurora_RecycleCommandList(D3D10DDI_HDEVICE hDevice, D3D11DDI_HCOMMANDLIST hCL)
{
   (void)hDevice;
   destroy_command_list_common(hCL);
}

/* =========================================================================
 * Immediate Context Command List Replay
 * ========================================================================= */
static void
replay_set_cbs_10(D3D10DDI_HDEVICE hDev, const struct cl_set_cbs_10 *c)
{
   const D3D10DDI_HRESOURCE *bufs = (const D3D10DDI_HRESOURCE *)(c + 1);
   switch ((enum aurora_stage)c->stage) {
   case AURORA_STAGE_VS: aurora_VsSetConstantBuffers10(hDev, c->start_slot, c->num_buffers, bufs); break;
   case AURORA_STAGE_PS: aurora_PsSetConstantBuffers10(hDev, c->start_slot, c->num_buffers, bufs); break;
   case AURORA_STAGE_GS: aurora_GsSetConstantBuffers10(hDev, c->start_slot, c->num_buffers, bufs); break;
   case AURORA_STAGE_HS: aurora_HsSetConstantBuffers10(hDev, c->start_slot, c->num_buffers, bufs); break;
   case AURORA_STAGE_DS: aurora_DsSetConstantBuffers10(hDev, c->start_slot, c->num_buffers, bufs); break;
   case AURORA_STAGE_CS: aurora_CsSetConstantBuffers10(hDev, c->start_slot, c->num_buffers, bufs); break;
   default: break;
   }
}

static void
replay_set_cbs_11_1(D3D10DDI_HDEVICE hDev, const struct cl_set_cbs_11_1 *c)
{
   const uint8_t *p = (const uint8_t *)(c + 1);
   const D3D10DDI_HRESOURCE *bufs = (const D3D10DDI_HRESOURCE *)p;
   p += (size_t)c->num_buffers * sizeof(D3D10DDI_HRESOURCE);
   const UINT *first = NULL, *num = NULL;
   if (c->has_first) {
      first = (const UINT *)p;
      p += (size_t)c->num_buffers * sizeof(UINT);
   }
   if (c->has_num)
      num = (const UINT *)p;

   switch ((enum aurora_stage)c->stage) {
   case AURORA_STAGE_VS: aurora_VsSetConstantBuffers11_1(hDev, c->start_slot, c->num_buffers, bufs, first, num); break;
   case AURORA_STAGE_PS: aurora_PsSetConstantBuffers11_1(hDev, c->start_slot, c->num_buffers, bufs, first, num); break;
   case AURORA_STAGE_GS: aurora_GsSetConstantBuffers11_1(hDev, c->start_slot, c->num_buffers, bufs, first, num); break;
   case AURORA_STAGE_HS: aurora_HsSetConstantBuffers11_1(hDev, c->start_slot, c->num_buffers, bufs, first, num); break;
   case AURORA_STAGE_DS: aurora_DsSetConstantBuffers11_1(hDev, c->start_slot, c->num_buffers, bufs, first, num); break;
   case AURORA_STAGE_CS: aurora_CsSetConstantBuffers11_1(hDev, c->start_slot, c->num_buffers, bufs, first, num); break;
   default: break;
   }
}

static void
replay_set_srvs(D3D10DDI_HDEVICE hDev, const struct cl_set_srvs *c)
{
   const D3D10DDI_HSHADERRESOURCEVIEW *views =
      (const D3D10DDI_HSHADERRESOURCEVIEW *)(c + 1);
   switch ((enum aurora_stage)c->stage) {
   case AURORA_STAGE_VS: aurora_VsSetShaderResources(hDev, c->start_slot, c->num_views, views); break;
   case AURORA_STAGE_PS: aurora_PsSetShaderResources(hDev, c->start_slot, c->num_views, views); break;
   case AURORA_STAGE_GS: aurora_GsSetShaderResources(hDev, c->start_slot, c->num_views, views); break;
   case AURORA_STAGE_HS: aurora_HsSetShaderResources(hDev, c->start_slot, c->num_views, views); break;
   case AURORA_STAGE_DS: aurora_DsSetShaderResources(hDev, c->start_slot, c->num_views, views); break;
   case AURORA_STAGE_CS: aurora_CsSetShaderResources(hDev, c->start_slot, c->num_views, views); break;
   default: break;
   }
}

static void
replay_set_samplers(D3D10DDI_HDEVICE hDev, const struct cl_set_samplers *c)
{
   const D3D10DDI_HSAMPLER *s = (const D3D10DDI_HSAMPLER *)(c + 1);
   switch ((enum aurora_stage)c->stage) {
   case AURORA_STAGE_VS: aurora_VsSetSamplers(hDev, c->start_slot, c->num_samplers, s); break;
   case AURORA_STAGE_PS: aurora_PsSetSamplers(hDev, c->start_slot, c->num_samplers, s); break;
   case AURORA_STAGE_GS: aurora_GsSetSamplers(hDev, c->start_slot, c->num_samplers, s); break;
   case AURORA_STAGE_HS: aurora_HsSetSamplers(hDev, c->start_slot, c->num_samplers, s); break;
   case AURORA_STAGE_DS: aurora_DsSetSamplers(hDev, c->start_slot, c->num_samplers, s); break;
   case AURORA_STAGE_CS: aurora_CsSetSamplers(hDev, c->start_slot, c->num_samplers, s); break;
   default: break;
   }
}

static void
replay_set_shader(D3D10DDI_HDEVICE hDev, const struct cl_set_shader *c)
{
   switch ((enum aurora_stage)c->stage) {
   case AURORA_STAGE_VS: aurora_VsSetShader(hDev, c->hShader); break;
   case AURORA_STAGE_PS: aurora_PsSetShader(hDev, c->hShader); break;
   case AURORA_STAGE_GS: aurora_GsSetShader(hDev, c->hShader); break;
   case AURORA_STAGE_HS: aurora_HsSetShader(hDev, c->hShader); break;
   case AURORA_STAGE_DS: aurora_DsSetShader(hDev, c->hShader); break;
   case AURORA_STAGE_CS: aurora_CsSetShader(hDev, c->hShader); break;
   default: break;
   }
}

static void
replay_set_shader_ifaces(D3D10DDI_HDEVICE hDev,
                         const struct cl_set_shader_ifaces *c)
{
   const UINT *ids = c->num_ifaces > 0u ? (const UINT *)(c + 1) : NULL;
   switch ((enum aurora_stage)c->stage) {
   case AURORA_STAGE_VS: aurora_VsSetShaderWithIfaces(hDev, c->hShader, c->num_ifaces, ids, NULL); break;
   case AURORA_STAGE_PS: aurora_PsSetShaderWithIfaces(hDev, c->hShader, c->num_ifaces, ids, NULL); break;
   case AURORA_STAGE_GS: aurora_GsSetShaderWithIfaces(hDev, c->hShader, c->num_ifaces, ids, NULL); break;
   case AURORA_STAGE_HS: aurora_HsSetShaderWithIfaces(hDev, c->hShader, c->num_ifaces, ids, NULL); break;
   case AURORA_STAGE_DS: aurora_DsSetShaderWithIfaces(hDev, c->hShader, c->num_ifaces, ids, NULL); break;
   case AURORA_STAGE_CS: aurora_CsSetShaderWithIfaces(hDev, c->hShader, c->num_ifaces, ids, NULL); break;
   default: break;
   }
}

/* =========================================================================
 * Clear-State Transition (Device-Creation Defaults)
 *
 * Microsoft D3D11 DDI ("Supporting Command Lists"): during CommandListExecute,
 * the driver must transition the device state to match device-creation defaults
 * (ClearState). Called with dev->lock held before replaying a non-empty list
 * (so immediate-context state never leaks into deferred commands) and at the
 * end of CommandListExecute (including for an empty list).
 * ========================================================================= */
void
aurora_clear_device_state_locked(struct aurora_device *dev)
{
   if (!dev || !dev->pctx)
      return;

   /* 1. Shaders across all 6 stages (VS, PS, GS, HS, DS, CS). */
   dev->vs = NULL;
   aurora_bind_vs_locked(dev, NULL);

   dev->ps = NULL;
   aurora_bind_fs_locked(dev, NULL);

   dev->gs = NULL;
   aurora_bind_gs_locked(dev, NULL);

   if (dev->hs) {
      dev->hs = NULL;
      if (dev->pctx->bind_tcs_state)
         dev->pctx->bind_tcs_state(dev->pctx, NULL);
   }

   if (dev->ds) {
      dev->ds = NULL;
      if (dev->pctx->bind_tes_state)
         dev->pctx->bind_tes_state(dev->pctx, NULL);
   }

   dev->cs = NULL;
   aurora_bind_cs_locked(dev, NULL);

   /* 2. Per-stage constant buffers, class interfaces, SRVs, samplers,
    *    Gallium shader images, and Gallium SSBOs. */
   for (unsigned st = 0; st < AURORA_STAGE_COUNT; ++st) {
      mesa_shader_stage mst = aurora_stage_to_mesa((enum aurora_stage)st);

      for (unsigned i = 0; i < AURORA_MAX_CBS; ++i) {
         struct pipe_constant_buffer *cb = &dev->cbs[st][i];
         bool had_gallium = (cb->buffer != NULL || cb->user_buffer != NULL);
         if (dev->cb_res[st][i] || had_gallium ||
             dev->cb_off[st][i] || dev->cb_sz[st][i] ||
             dev->cb_bound_ver[st][i]) {
            dev->cb_res[st][i] = NULL;
            dev->cb_off[st][i] = 0u;
            dev->cb_sz[st][i] = 0u;
            dev->cb_bound_ver[st][i] = 0u;
            pipe_resource_reference(&cb->buffer, NULL);
            cb->buffer_offset = 0u;
            cb->buffer_size = 0u;
            cb->user_buffer = NULL;
            if (had_gallium)
               dev->pctx->set_constant_buffer(dev->pctx, mst, i, NULL);
         }
      }
      dev->cb_dirty[st] = false;

      if (dev->iface_count[st] > 0u || dev->iface_dirty[st]) {
         if (dev->iface_count[st] > 0u) {
            memset(dev->iface_ft[st], 0,
                   MIN2(dev->iface_count[st], AURORA_MAX_IFACE_SLOTS) *
                      sizeof(dev->iface_ft[st][0]));
         }
         dev->pctx->set_constant_buffer(dev->pctx, mst,
                                        AURORA_IFACE_CB_SLOT, NULL);
         dev->iface_count[st] = 0u;
         dev->iface_dirty[st] = false;
      }

      if (dev->max_srv_slot[st] > 0u) {
         UINT clear_n = MIN2(dev->max_srv_slot[st], AURORA_MAX_SRVS);
         memset(dev->srvs[st], 0, clear_n * sizeof(dev->srvs[st][0]));
         dev->max_srv_slot[st] = 0u;
      }
      if (dev->bound_srv_count[st] > 0u) {
         dev->pctx->set_sampler_views(dev->pctx, mst, 0, 0,
                                      dev->bound_srv_count[st], NULL);
         dev->bound_srv_count[st] = 0u;
      }
      dev->srv_dirty[st] = false;

      UINT sam_bound = dev->max_sampler_slot[st];
      for (unsigned i = 0; i < AURORA_MAX_SAMPLERS; ++i) {
         dev->samplers[st][i] = NULL;
         if (dev->bound_sampler_csos[st][i]) {
            dev->bound_sampler_csos[st][i] = NULL;
            if (i + 1u > sam_bound)
               sam_bound = i + 1u;
         }
      }
      if (sam_bound > 0u) {
         dev->pctx->bind_sampler_states(dev->pctx, mst, 0, sam_bound,
                                        dev->bound_sampler_csos[st]);
      }
      dev->max_sampler_slot[st] = 0u;
      dev->sampler_dirty[st] = false;

      if (dev->bound_img_count[st] > 0u) {
         if (dev->pctx->set_shader_images) {
            dev->pctx->set_shader_images(dev->pctx, mst, 0, 0,
                                         dev->bound_img_count[st], NULL);
         }
         dev->bound_img_count[st] = 0u;
      }
      dev->uav_dirty[st] = false;

      if (dev->bound_ssbo_count[st] > 0u) {
         if (dev->pctx->set_shader_buffers) {
            dev->pctx->set_shader_buffers(dev->pctx, mst, 0,
                                          dev->bound_ssbo_count[st], NULL, 0u);
         }
         dev->bound_ssbo_count[st] = 0u;
      }
      dev->ssbo_dirty[st] = false;
   }

   /* 3. Render targets, depth-stencil view, and OM / CS UAVs. */
   bool had_fb = (dev->num_rtvs > 0u || dev->dsv != NULL ||
                  dev->fb_w != 0u || dev->fb_h != 0u);
   memset(dev->rtvs, 0, sizeof(dev->rtvs));
   dev->num_rtvs = 0u;
   dev->dsv = NULL;
   dev->fb_w = 0u;
   dev->fb_h = 0u;
   if (had_fb) {
      struct pipe_framebuffer_state empty_fb;
      memset(&empty_fb, 0, sizeof(empty_fb));
      dev->pctx->set_framebuffer_state(dev->pctx, &empty_fb);
   }
   dev->fb_dirty = false;

   if (dev->has_om_uavs || dev->om_uav_start != 0u || dev->om_uav_count != 0u) {
      memset(dev->om_uavs, 0, sizeof(dev->om_uavs));
      dev->om_uav_start = 0u;
      dev->om_uav_count = 0u;
      dev->has_om_uavs = false;
   }
   memset(dev->cs_uavs, 0, sizeof(dev->cs_uavs));

   /* 4. Stream output targets. */
   bool had_so = (dev->num_so_targets > 0u);
   for (unsigned i = 0; i < PIPE_MAX_SO_BUFFERS; ++i) {
      if (dev->so_targets[i])
         had_so = true;
   }
   if (had_so) {
      if (dev->pctx->set_stream_output_targets) {
         dev->pctx->set_stream_output_targets(dev->pctx, 0, NULL, NULL,
                                              MESA_PRIM_TRIANGLES);
      }
      for (unsigned i = 0; i < PIPE_MAX_SO_BUFFERS; ++i)
         pipe_so_target_reference(&dev->so_targets[i], NULL);
      dev->num_so_targets = 0u;
   }

   /* 5. Vertex buffers, index buffer, input layout, and primitive topology. */
   bool had_vb = (dev->max_vb_slot > 0u || dev->vb_dirty);
   for (unsigned i = 0; i < AURORA_MAX_VBS; ++i) {
      if (dev->vbs[i].buffer.resource || dev->vbs[i].buffer_offset ||
          dev->vbs[i].is_user_buffer || dev->vb_strides[i]) {
         pipe_resource_reference(&dev->vbs[i].buffer.resource, NULL);
         dev->vbs[i].buffer_offset = 0u;
         dev->vbs[i].is_user_buffer = false;
         dev->vb_strides[i] = 0u;
         had_vb = true;
      }
   }
   if (had_vb) {
      dev->pctx->set_vertex_buffers(dev->pctx, 0, NULL);
      dev->max_vb_slot = 0u;
      dev->vb_dirty = false;
   }

   dev->ib_res = NULL;
   dev->ib_format = DXGI_FORMAT_UNKNOWN;
   dev->ib_offset = 0u;

   dev->velems = NULL;
   dev->velems_dirty = false;
   aurora_bind_velems_locked(dev, dev->empty_velems_cso);

   dev->topology = D3D10_DDI_PRIMITIVE_TOPOLOGY_UNDEFINED;
   dev->pipe_prim = MESA_PRIM_TRIANGLES;
   dev->patch_vertices = 0u;

   /* 6. Viewports and scissor rects. */
   if (dev->num_viewports > 0u) {
      UINT clear_n = MIN2(dev->num_viewports, AURORA_MAX_VIEWPORTS);
      for (UINT i = 0; i < clear_n; ++i) {
         memset(&dev->viewports[i], 0, sizeof(dev->viewports[i]));
         dev->viewports[i].swizzle_x = PIPE_VIEWPORT_SWIZZLE_POSITIVE_X;
         dev->viewports[i].swizzle_y = PIPE_VIEWPORT_SWIZZLE_POSITIVE_Y;
         dev->viewports[i].swizzle_z = PIPE_VIEWPORT_SWIZZLE_POSITIVE_Z;
         dev->viewports[i].swizzle_w = PIPE_VIEWPORT_SWIZZLE_POSITIVE_W;
      }
      dev->pctx->set_viewport_states(dev->pctx, 0, clear_n, dev->viewports);
      dev->num_viewports = 0u;
   }

   if (dev->num_scissors > 0u || dev->scissor_dirty) {
      UINT clear_n = MAX2(MIN2(dev->num_scissors, AURORA_MAX_SCISSORS), 1u);
      memset(dev->scissors, 0, clear_n * sizeof(dev->scissors[0]));
      dev->pctx->set_scissor_states(dev->pctx, 0, clear_n, dev->scissors);
      dev->num_scissors = 0u;
      dev->scissor_dirty = false;
   }

   /* 7. Blend state (and blend factor / sample mask), depth-stencil state
    *    (and stencil ref), and rasterizer state. */
   dev->blend = NULL;
   aurora_bind_blend_locked(dev, dev->default_blend_cso);
   static const float default_blend_factor[4] = { 1.0f, 1.0f, 1.0f, 1.0f };
   if (dev->blend_color_valid &&
       memcmp(dev->blend_color.color, default_blend_factor,
              sizeof(default_blend_factor)) != 0) {
      memcpy(dev->blend_color.color, default_blend_factor,
             sizeof(default_blend_factor));
      dev->pctx->set_blend_color(dev->pctx, &dev->blend_color);
   }
   if (dev->sample_mask != 0xffffffffu) {
      dev->sample_mask = 0xffffffffu;
      dev->pctx->set_sample_mask(dev->pctx, 0xffffffffu);
   }

   dev->dsa = NULL;
   aurora_bind_dsa_locked(dev, dev->no_depth_dsa_cso);
   if (dev->stencil_ref != 0u) {
      dev->stencil_ref = 0u;
      struct pipe_stencil_ref sr = { .ref_value = { 0u, 0u } };
      dev->pctx->set_stencil_ref(dev->pctx, sr);
   }

   dev->rast = NULL;
   aurora_bind_rast_locked(dev, dev->default_rast_cso);

   /* 8. Predication. */
   if (dev->predication_active || dev->predication_query) {
      dev->predication_active = false;
      dev->predication_query = NULL;
      dev->predication_value = false;
      if (dev->pctx->render_condition) {
         dev->pctx->render_condition(dev->pctx, NULL, false,
                                     PIPE_RENDER_COND_NO_WAIT);
      }
   }
}

void APIENTRY
aurora_CommandListExecute(D3D10DDI_HDEVICE hDevice, D3D11DDI_HCOMMANDLIST hCL)
{
   struct aurora_device *dev = (struct aurora_device *)hDevice.pDrvPrivate;
   struct aurora_command_list *cl =
      (struct aurora_command_list *)hCL.pDrvPrivate;
   if (!dev || !dev->pctx || !cl)
      return;

   /* Hold dev->lock once across the entire command-list replay so playback is
    * atomic and avoids per-command contention, while suppressing
    * pfnPerformAmortizedProcessingCb until after dev->lock is released.
    *
    * Per Microsoft D3D11 DDI ("Supporting Command Lists"), a command list
    * executes starting from device-creation defaults and must transition the
    * device back to clear-state before returning — including for an empty
    * command list. */
   aurora_lock(dev);
   bool prev_in_cl = dev->in_cl_execute;
   dev->in_cl_execute = true;

   aurora_clear_device_state_locked(dev);

   for (const struct aurora_cl_chunk *ch = cl->cmd_head; ch; ch = ch->next) {
      size_t off = 0u;
      while (off + sizeof(struct aurora_cl_cmd_hdr) <= ch->used) {
         const struct aurora_cl_cmd_hdr *hdr =
            (const struct aurora_cl_cmd_hdr *)(ch->data + off);
         if (hdr->size < sizeof(*hdr) || off + hdr->size > ch->used)
            break;

         switch ((enum aurora_cl_op)hdr->op) {
         case CL_OP_SET_CBS_10:
            replay_set_cbs_10(hDevice, (const struct cl_set_cbs_10 *)hdr);
            break;
         case CL_OP_SET_CBS_11_1:
            replay_set_cbs_11_1(hDevice, (const struct cl_set_cbs_11_1 *)hdr);
            break;
         case CL_OP_SET_SRVS:
            replay_set_srvs(hDevice, (const struct cl_set_srvs *)hdr);
            break;
         case CL_OP_SET_SAMPLERS:
            replay_set_samplers(hDevice, (const struct cl_set_samplers *)hdr);
            break;
         case CL_OP_SET_SHADER:
            replay_set_shader(hDevice, (const struct cl_set_shader *)hdr);
            break;
         case CL_OP_SET_SHADER_IFACES:
            replay_set_shader_ifaces(hDevice,
                                     (const struct cl_set_shader_ifaces *)hdr);
            break;
         case CL_OP_IA_SET_INPUT_LAYOUT: {
            const struct cl_ia_input_layout *c =
               (const struct cl_ia_input_layout *)hdr;
            aurora_IaSetInputLayout(hDevice, c->hLayout);
            break;
         }
         case CL_OP_IA_SET_VERTEX_BUFFERS: {
            const struct cl_ia_vbs *c = (const struct cl_ia_vbs *)hdr;
            const uint8_t *p = (const uint8_t *)(c + 1);
            const D3D10DDI_HRESOURCE *bufs = NULL;
            const UINT *strides = NULL, *offsets = NULL;
            if (c->has_buffers) {
               bufs = (const D3D10DDI_HRESOURCE *)p;
               p += (size_t)c->num_buffers * sizeof(D3D10DDI_HRESOURCE);
            }
            if (c->has_strides) {
               strides = (const UINT *)p;
               p += (size_t)c->num_buffers * sizeof(UINT);
            }
            if (c->has_offsets)
               offsets = (const UINT *)p;
            aurora_IaSetVertexBuffers(hDevice, c->start_slot, c->num_buffers,
                                      bufs, strides, offsets);
            break;
         }
         case CL_OP_IA_SET_INDEX_BUFFER: {
            const struct cl_ia_ib *c = (const struct cl_ia_ib *)hdr;
            aurora_IaSetIndexBuffer(hDevice, c->hBuffer, c->format, c->offset);
            break;
         }
         case CL_OP_IA_SET_TOPOLOGY: {
            const struct cl_ia_topology *c = (const struct cl_ia_topology *)hdr;
            aurora_IaSetTopology(hDevice, c->topo);
            break;
         }
         case CL_OP_SO_SET_TARGETS: {
            const struct cl_so_targets *c = (const struct cl_so_targets *)hdr;
            const uint8_t *p = (const uint8_t *)(c + 1);
            const D3D10DDI_HRESOURCE *res = NULL;
            const UINT *offsets = NULL;
            if (c->has_resources) {
               res = (const D3D10DDI_HRESOURCE *)p;
               p += (size_t)c->num_targets * sizeof(D3D10DDI_HRESOURCE);
            }
            if (c->has_offsets)
               offsets = (const UINT *)p;
            aurora_SoSetTargets(hDevice, c->num_targets, c->clear_targets,
                                res, offsets);
            break;
         }
         case CL_OP_SET_RENDER_TARGETS: {
            const struct cl_set_render_targets *c =
               (const struct cl_set_render_targets *)hdr;
            const uint8_t *p = (const uint8_t *)(c + 1);
            const D3D10DDI_HRENDERTARGETVIEW *rtvs = NULL;
            const D3D11DDI_HUNORDEREDACCESSVIEW *uavs = NULL;
            const UINT *cnts = NULL;
            if (c->has_rtvs) {
               rtvs = (const D3D10DDI_HRENDERTARGETVIEW *)p;
               p += (size_t)c->num_rtvs * sizeof(D3D10DDI_HRENDERTARGETVIEW);
            }
            if (c->has_uavs) {
               uavs = (const D3D11DDI_HUNORDEREDACCESSVIEW *)p;
               p += (size_t)c->num_uavs * sizeof(D3D11DDI_HUNORDEREDACCESSVIEW);
            }
            if (c->has_uav_counts)
               cnts = (const UINT *)p;
            aurora_SetRenderTargets(hDevice, rtvs, c->num_rtvs, c->clear_slots,
                                    c->hDSV, uavs, cnts, c->uav_index,
                                    c->num_uavs, c->uav_first_to_set,
                                    c->uav_num_updated);
            break;
         }
         case CL_OP_CS_SET_UAVS: {
            const struct cl_cs_uavs *c = (const struct cl_cs_uavs *)hdr;
            const uint8_t *p = (const uint8_t *)(c + 1);
            const D3D11DDI_HUNORDEREDACCESSVIEW *uavs = NULL;
            const UINT *cnts = NULL;
            if (c->has_uavs) {
               uavs = (const D3D11DDI_HUNORDEREDACCESSVIEW *)p;
               p += (size_t)c->num_views * sizeof(D3D11DDI_HUNORDEREDACCESSVIEW);
            }
            if (c->has_counts)
               cnts = (const UINT *)p;
            aurora_CsSetUAVs(hDevice, c->offset, c->num_views, uavs, cnts);
            break;
         }
         case CL_OP_SET_BLEND_STATE: {
            const struct cl_set_blend *c = (const struct cl_set_blend *)hdr;
            aurora_SetBlendState(hDevice, c->hState,
                                 c->has_factor ? c->factor : NULL,
                                 c->sample_mask);
            break;
         }
         case CL_OP_SET_DSA_STATE: {
            const struct cl_set_dsa *c = (const struct cl_set_dsa *)hdr;
            aurora_SetDepthStencilState(hDevice, c->hState, c->stencil_ref);
            break;
         }
         case CL_OP_SET_RAST_STATE: {
            const struct cl_set_rast *c = (const struct cl_set_rast *)hdr;
            aurora_SetRasterizerState(hDevice, c->hState);
            break;
         }
         case CL_OP_SET_VIEWPORTS: {
            const struct cl_set_viewports *c =
               (const struct cl_set_viewports *)hdr;
            const D3D10_DDI_VIEWPORT *vps =
               c->has_viewports ? (const D3D10_DDI_VIEWPORT *)(c + 1) : NULL;
            aurora_SetViewports(hDevice, c->num_viewports, c->clear_viewports,
                                vps);
            break;
         }
         case CL_OP_SET_SCISSOR_RECTS: {
            const struct cl_set_scissors *c =
               (const struct cl_set_scissors *)hdr;
            const D3D10_DDI_RECT *rects =
               c->has_rects ? (const D3D10_DDI_RECT *)(c + 1) : NULL;
            aurora_SetScissorRects(hDevice, c->num_rects, c->clear_rects, rects);
            break;
         }
         case CL_OP_SET_PREDICATION: {
            const struct cl_set_predication *c =
               (const struct cl_set_predication *)hdr;
            aurora_SetPredication(hDevice, c->hPred, c->value);
            break;
         }
         case CL_OP_SET_RESOURCE_MIN_LOD: {
            const struct cl_set_min_lod *c = (const struct cl_set_min_lod *)hdr;
            aurora_SetResourceMinLOD(hDevice, c->hRes, c->min_lod);
            break;
         }
         case CL_OP_DRAW: {
            const struct cl_draw *c = (const struct cl_draw *)hdr;
            aurora_Draw(hDevice, c->vertex_count, c->start_vertex);
            break;
         }
         case CL_OP_DRAW_INDEXED: {
            const struct cl_draw_indexed *c = (const struct cl_draw_indexed *)hdr;
            aurora_DrawIndexed(hDevice, c->index_count, c->start_index,
                               c->base_vertex);
            break;
         }
         case CL_OP_DRAW_INSTANCED: {
            const struct cl_draw_instanced *c =
               (const struct cl_draw_instanced *)hdr;
            aurora_DrawInstanced(hDevice, c->vertex_count, c->instance_count,
                                 c->start_vertex, c->start_instance);
            break;
         }
         case CL_OP_DRAW_INDEXED_INSTANCED: {
            const struct cl_draw_indexed_instanced *c =
               (const struct cl_draw_indexed_instanced *)hdr;
            aurora_DrawIndexedInstanced(hDevice, c->index_count,
                                        c->instance_count, c->start_index,
                                        c->base_vertex, c->start_instance);
            break;
         }
         case CL_OP_DRAW_AUTO:
            aurora_DrawAuto(hDevice);
            break;
         case CL_OP_DRAW_INSTANCED_INDIRECT: {
            const struct cl_indirect *c = (const struct cl_indirect *)hdr;
            aurora_DrawInstancedIndirect(hDevice, c->hBuffer, c->offset);
            break;
         }
         case CL_OP_DRAW_INDEXED_INSTANCED_INDIRECT: {
            const struct cl_indirect *c = (const struct cl_indirect *)hdr;
            aurora_DrawIndexedInstancedIndirect(hDevice, c->hBuffer, c->offset);
            break;
         }
         case CL_OP_DISPATCH: {
            const struct cl_dispatch *c = (const struct cl_dispatch *)hdr;
            aurora_Dispatch(hDevice, c->x, c->y, c->z);
            break;
         }
         case CL_OP_DISPATCH_INDIRECT: {
            const struct cl_indirect *c = (const struct cl_indirect *)hdr;
            aurora_DispatchIndirect(hDevice, c->hBuffer, c->offset);
            break;
         }
         case CL_OP_CLEAR_RTV: {
            const struct cl_clear_rtv *c = (const struct cl_clear_rtv *)hdr;
            FLOAT col[4];
            memcpy(col, c->color, sizeof(col));
            aurora_ClearRenderTargetView(hDevice, c->hRTV, col);
            break;
         }
         case CL_OP_CLEAR_DSV: {
            const struct cl_clear_dsv *c = (const struct cl_clear_dsv *)hdr;
            aurora_ClearDepthStencilView(hDevice, c->hDSV, c->flags,
                                         c->depth, c->stencil);
            break;
         }
         case CL_OP_CLEAR_VIEW: {
            const struct cl_clear_view *c = (const struct cl_clear_view *)hdr;
            const D3D10_DDI_RECT *rects =
               c->num_rects > 0u ? (const D3D10_DDI_RECT *)(c + 1) : NULL;
            aurora_ClearView(hDevice, c->view_type, c->hView, c->color,
                             rects, c->num_rects);
            break;
         }
         case CL_OP_CLEAR_UAV_UINT: {
            const struct cl_clear_uav_uint *c =
               (const struct cl_clear_uav_uint *)hdr;
            aurora_ClearUAVUint(hDevice, c->hUAV, c->values);
            break;
         }
         case CL_OP_CLEAR_UAV_FLOAT: {
            const struct cl_clear_uav_float *c =
               (const struct cl_clear_uav_float *)hdr;
            aurora_ClearUAVFloat(hDevice, c->hUAV, c->values);
            break;
         }
         case CL_OP_COPY_STRUCTURE_COUNT: {
            const struct cl_copy_structure_count *c =
               (const struct cl_copy_structure_count *)hdr;
            aurora_CopyStructureCount(hDevice, c->hDst, c->dst_offset, c->hUAV);
            break;
         }
         case CL_OP_DISCARD: {
            const struct cl_discard *c = (const struct cl_discard *)hdr;
            const D3D10_DDI_RECT *rects =
               c->num_rects > 0u ? (const D3D10_DDI_RECT *)(c + 1) : NULL;
            aurora_Discard(hDevice, c->res_type, c->hObj, rects, c->num_rects);
            break;
         }
         case CL_OP_GEN_MIPS: {
            const struct cl_gen_mips *c = (const struct cl_gen_mips *)hdr;
            aurora_GenerateMips(hDevice, c->hSRV);
            break;
         }
         case CL_OP_RESOURCE_COPY: {
            const struct cl_res_copy *c = (const struct cl_res_copy *)hdr;
            aurora_ResourceCopy(hDevice, c->hDst, c->hSrc);
            break;
         }
         case CL_OP_RESOURCE_CONVERT: {
            const struct cl_res_copy *c = (const struct cl_res_copy *)hdr;
            aurora_ResourceConvert(hDevice, c->hDst, c->hSrc);
            break;
         }
         case CL_OP_RESOURCE_COPY_REGION: {
            const struct cl_res_copy_region *c =
               (const struct cl_res_copy_region *)hdr;
            aurora_ResourceCopyRegion_11_1(
               hDevice, c->hDst, c->dst_sub, c->dst_x, c->dst_y, c->dst_z,
               c->hSrc, c->src_sub, c->has_box ? &c->src_box : NULL,
               c->copy_flags);
            break;
         }
         case CL_OP_RESOURCE_CONVERT_REGION: {
            const struct cl_res_copy_region *c =
               (const struct cl_res_copy_region *)hdr;
            aurora_ResourceConvertRegion_11_1(
               hDevice, c->hDst, c->dst_sub, c->dst_x, c->dst_y, c->dst_z,
               c->hSrc, c->src_sub, c->has_box ? &c->src_box : NULL,
               c->copy_flags);
            break;
         }
         case CL_OP_RESOURCE_RESOLVE: {
            const struct cl_res_resolve *c = (const struct cl_res_resolve *)hdr;
            aurora_ResourceResolveSubresource(hDevice, c->hDst, c->dst_sub,
                                              c->hSrc, c->src_sub, c->format);
            break;
         }
         case CL_OP_UPDATE_SUBRESOURCE:
         case CL_OP_MAP_UPLOAD_DISCARD: {
            const struct cl_update_subresource *c =
               (const struct cl_update_subresource *)hdr;
            aurora_ResourceUpdateSubresourceUP_11_1(
               hDevice, c->hDst, c->dst_sub, c->has_box ? &c->dst_box : NULL,
               c->data, c->row_pitch, c->depth_pitch, c->copy_flags);
            break;
         }
         case CL_OP_RAW_HAZARD: {
            const struct cl_raw_hazard *c = (const struct cl_raw_hazard *)hdr;
            aurora_ResourceReadAfterWriteHazard(hDevice, c->hRes);
            break;
         }
         case CL_OP_SRV_RAW_HAZARD: {
            const struct cl_srv_raw_hazard *c =
               (const struct cl_srv_raw_hazard *)hdr;
            aurora_SRVReadAfterWriteHazard(hDevice, c->hSRV, c->hRes);
            break;
         }
         case CL_OP_QUERY_BEGIN: {
            const struct cl_query *c = (const struct cl_query *)hdr;
            aurora_QueryBegin(hDevice, c->hQuery);
            break;
         }
         case CL_OP_QUERY_END: {
            const struct cl_query *c = (const struct cl_query *)hdr;
            aurora_QueryEnd(hDevice, c->hQuery);
            break;
         }
         default:
            break;
         }

         off += hdr->size;
      }
   }

   if (cl->cmd_head)
      aurora_clear_device_state_locked(dev);

   dev->in_cl_execute = prev_in_cl;
   aurora_unlock(dev);
   if (!prev_in_cl)
      aurora_maybe_amortized_processing(dev);
}
