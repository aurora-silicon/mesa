/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * Hardware D3D11.1 / WDDM 2.0 / WDDM 2.1 Video Decoder DDI backed by the
 * Apple Silicon Apple Video Decoder kernel driver (\\.\AppleAvd), querying
 * live codec capabilities, quirks, and hardware revision via IOCTL_AVD_GET_CAPS.
 *
 * Supports:
 *   - H.264 VLD (DXGI_FORMAT_NV12, I/P/B slices, multi-slice, 16-ref DPB,
 *     weighted prediction, custom scaling lists, CABAC & CAVLC)
 *   - HEVC Main 8-bit VLD (DXGI_FORMAT_NV12) and HEVC Main 10-bit VLD
 *     (DXGI_FORMAT_P010 native hardware output, I/P/B slices, tiles, WPP,
 *     15-ref DPB, temporal MVP, weighted prediction, custom scaling lists)
 *   - VP9 Profile 0 8-bit VLD (DXGI_FORMAT_NV12) and VP9 Profile 2 10-bit VLD
 *     (DXGI_FORMAT_P010 native hardware output, compressed header entropy
 *     updates, backward probability adaptation, multi-tile, segmentation,
 *     dynamic resolution reference scaling, temporal MV)
 *   - AV1 Main profile 4:2:0, 8-bit (DXGI_FORMAT_NV12) and 10-bit
 *     (DXGI_FORMAT_P010); AVD has no film grain synthesis, so the CPU adds the
 *     grain to the copy the application gets
 *
 * When \\.\AppleAvd is unavailable or not ready, truthfully reports zero
 * hardware video profiles so callers cleanly fall back to software decode.
 */
#include "aurora_d3d11.h"
#include "aurora_dxva_structs.h"
#include "aurora_video_av1.h"
#include "aurora_video_av1_grain.h"
#include "aurora_video_handle.h"
#include "aurora_video_vp9.h"
#include "aurora/lib/agx_d3dkmt_core.h"
#include "compiler/glsl_types.h"
#include "compiler/nir/nir_builder.h"

#include <stdlib.h>
#include <string.h>

/* =========================================================================
 * AVD Hardware Instruction Opcodes & Field Packers (Rev 1..4+ via HwVersion)
 * ========================================================================= */
#define AVD_ALIGN_BYTES         256u
#define AVD_MAX_SURFACES        128u
#define AVD_MAX_SLICES          512u
#define AVD_MAX_PP_KICKS        256u
#define AVD_MAX_EP_OFFSETS      1024u
#define AVD_BS_BUF_INIT_BYTES   (256u * 1024u)
#define AVD_BS_BUF_BYTES        (8u * 1024u * 1024u)
#define AVD_SLICE_CTRL_BYTES    (512u * 1024u)
#define AVD_DPB_POOL_BUDGET     (256ull * 1024ull * 1024ull)

#define AVD_OP_EXEC             0x2b000000u
#define AVD_OP_EXEC_START_REV1  AGX_AVD_OP_EXEC_START_REV1
#define AVD_OP_EXEC_START_REV4  AGX_AVD_OP_EXEC_START_REV4
#define AVD_OP_EXEC_END         (1u << 10)

#define AVD_OP_HDR              0x2db00000u
#define AVD_OP_HDR_CONST        0x000002e0u
#define AVD_OP_HDR_DECOMP       (1u << 12)
#define AVD_OP_HDR_INTRA        (1u << 13)
#define AVD_OP_HDR_PIPE_STATE   (1u << 19)

#define AVD_OP_CODED_DATA       0x2d800000u
#define AVD_OP_QP               0x2d900000u
#define AVD_OP_DBLK             0x2da00000u
#define AVD_OP_REF              0x2dc00000u
#define AVD_OP_WEIGHTS_HDR      0x2dd00000u
#define AVD_OP_WEIGHTS          0x2de00000u
#define AVD_OP_OFFSETS          0x2df00000u
#define AVD_OP_SL_DIM_START     0x2a000000u
#define AVD_OP_SL_LOC           0x2c000000u
#define AVD_OP_SL_REF           0x2d000000u

#define AVD_HDR_FEAT_H264       10u
#define AVD_HDR_FEAT_PIPE_EN    (3u << 4)
#define AVD_HDR_FEAT_VP9        (1u << 17)
#define AVD_HDR_FEAT_H26X       (1u << 20)
#define AVD_HDR_FEAT_COMMON     (1u << 21)

#define AVD_REF_FLAG_CONST      (1u << 24)
#define AVD_REF_FLAG_LONG       (1u << 17)

#define AVD_H264_SCL_DIMS       (0x01000000u | ((64u / 4u) << 5) | (((16u / 4u) << 5) - 1u))
#define AVD_HEVC_SCL_DIMS       0x0127ffffu
#define AVD_HEVC_DMA_CONFIG     (1u << 26)

#define AVD_HEVC_NEW_TILE_ID    (1u << 0)
#define AVD_HEVC_NEW_SLICE      (1u << 1)

/* =========================================================================
 * Profile & Decoder State Structures
 * ========================================================================= */
enum aurora_avd_profile_id {
   AURORA_PROF_UNKNOWN = 0,
   AURORA_PROF_H264,
   AURORA_PROF_HEVC_MAIN,
   AURORA_PROF_HEVC_MAIN10,
   AURORA_PROF_VP9_PROFILE0,
   AURORA_PROF_VP9_PROFILE2,
   AURORA_PROF_AV1_PROFILE0,
};

#define AURORA_MAX_VIDEO_PROFILES 8u

#define AURORA_VP_MAX_STREAMS 4u

struct aurora_video_processor_enum {
   D3D11_1DDI_VIDEO_PROCESSOR_CONTENT_DESC desc;
};

struct aurora_video_processor_stream_state {
   bool src_rect_enable;
   RECT src_rect;
   bool dst_rect_enable;
   RECT dst_rect;
   bool cs_set;
   D3D11_1DDI_VIDEO_PROCESSOR_COLOR_SPACE cs;
   bool cs1_set;
   D3DDDI_COLOR_SPACE_TYPE cs1;
   bool mirror_enable;
   bool flip_h;
   bool flip_v;
   bool rotation_enable;
   D3D11_1DDI_VIDEO_PROCESSOR_ROTATION rotation;
};

struct aurora_video_processor {
   bool target_rect_enable;
   RECT target_rect;
   bool bg_ycbcr;
   float bg_rgba[4];
   bool output_cs_set;
   D3D11_1DDI_VIDEO_PROCESSOR_COLOR_SPACE output_cs;
   bool output_cs1_set;
   D3DDDI_COLOR_SPACE_TYPE output_cs1;
   struct aurora_video_processor_stream_state streams[AURORA_VP_MAX_STREAMS];
};

struct aurora_video_processor_input_view {
   struct aurora_resource *res;
   UINT mip_slice;
   UINT first_array_slice;
   UINT array_size;
};

struct aurora_video_processor_output_view {
   struct aurora_resource *res;
   UINT mip_slice;
   UINT first_array_slice;
   UINT array_size;
};

struct aurora_video_decoder_output_view {
   struct aurora_resource *res;
   GUID profile;
   UINT mip_slice;
   UINT first_array_slice;
   UINT array_size;
};

struct aurora_avd_dma_buf {
   uint64_t handle;
   uint64_t iova;
   uint8_t *cpu;
   uint64_t size;
};

struct aurora_avd_comp_layout {
   uint32_t offsets[4];
   uint32_t size;
};

struct aurora_avd_surface_slot {
   struct aurora_avd_dma_buf dma;
   uint32_t coded_w;
   uint32_t coded_h;
   uint32_t bpl;
   uint32_t bit_depth;
   uint64_t y_off;
   uint64_t uv_off;
   uint64_t comp_off;
   uint64_t mv_off;
   uint64_t seg_off; /* AV1 segment map */
   struct aurora_avd_comp_layout comp;
   bool hevc_is_intra;
   bool h264_is_intra;
   bool h264_nonref;
   uint64_t last_used_seq;
   bool valid;
};

struct aurora_av1_state {
   struct aurora_av1_frame frame;
   /* What each surface's picture hands to later ones, by surface index. */
   struct aurora_av1_picture pictures[AVD_MAX_SURFACES];
   /* The shown picture with its film grain, then the synthesis' own memory. */
   uint8_t *grain;
   size_t grain_size;
};

struct aurora_video_decoder {
   HANDLE avd_handle;
   bool avd_handle_shared;
   AURORA_AVD_CAPS_OUT caps;
   enum aurora_avd_profile_id profile;
   DXGI_FORMAT output_format;
   UINT sample_width;
   UINT sample_height;
   UINT config_bitstream_raw;

   /* Per-DXVA-index references and motion vectors. H.264 keeps linear
    * output in scratch, other codecs keep it with the reference. */
   struct aurora_avd_surface_slot surfaces[AVD_MAX_SURFACES];
   uint64_t surface_lru_seq;

   /* Reusable DMA buffers for bitstream and codec scratch. */
   struct aurora_avd_dma_buf bs_dma;
   struct aurora_avd_dma_buf scratch_dma;
   struct aurora_avd_dma_buf tile_scratch_dma;

   /* Persistent VP9 entropy/context/temporal-MV state (allocated on demand). */
   struct aurora_vp9_state *vp9;

   /* AV1 picture state (allocated on demand). */
   struct aurora_av1_state *av1;

   /* Active frame state between BeginFrame / SubmitBuffers / EndFrame. */
   struct aurora_video_decoder_output_view *cur_view;
   bool frame_active;
   bool frame_decoded;

   uint8_t pic_buf[4096];
   UINT pic_size;
   uint8_t qm_buf[4096];
   UINT qm_size;
   uint8_t *slc_buf;
   UINT slc_cap;
   UINT slc_size;
   UINT bs_size;

   /* Scratch instruction submit buffer (allocated once per decoder). */
   AURORA_AVD_SUBMIT_IN *submit_in;
   uint32_t submit_in_max_words;
   uint64_t frames_submitted;

   /* Per-decoder DXVA status reporting state (DXVA_STATUS_REPORTING_FUNCTION). */
   bool has_decoded;
   uint32_t last_feedback_num;
   uint8_t last_pic_entry;
   uint8_t last_field_pic_flag;
   uint8_t last_status;

   /* Best-effort WDDM Node 1 (AGXW_NODE_VIDEO_DECODE) context + resident 4 KiB
    * dummy DMA BO + monitored fence for Task Manager Video Decode engine
    * utilization bracketing around IOCTL_AVD_SUBMIT. */
   HANDLE wddm_node1_ctx;
   struct agx_bo *wddm_node1_dma_bo;
   uint64_t wddm_node1_dma_va;
   D3DKMT_HANDLE wddm_node1_fence;
   const volatile uint64_t *wddm_node1_fence_va;
   uint64_t wddm_node1_fence_val;
   bool wddm_node1_attempted;
};

struct agx_bo *aurora_video_alloc_dummy_dma_bo(struct pipe_screen *pscreen,
                                               uint64_t *out_gpu_va);
void aurora_video_free_dummy_dma_bo(struct pipe_screen *pscreen,
                                    struct agx_bo *bo);

/* =========================================================================
 * WDDM Node 1 (Video Decode) Task Manager Utilization Bracket (Non-Fatal)
 * ========================================================================= */
static volatile LONG64 g_avd_wddm_tag_seq = 0;

static inline uint64_t
avd_read_fence_u64(const volatile uint64_t *p)
{
#if defined(_WIN64) || defined(__aarch64__) || defined(__x86_64__)
   return __atomic_load_n(p, __ATOMIC_ACQUIRE);
#else
   /* Monitored fence CPU pages are read-only; avoid cmpxchg8b writes on x86. */
   const volatile uint32_t *w = (const volatile uint32_t *)p;
   uint32_t hi1, lo, hi2;
   do {
      hi1 = w[1];
      lo = w[0];
      hi2 = w[1];
   } while (hi1 != hi2);
   return ((uint64_t)hi2 << 32) | (uint64_t)lo;
#endif
}

static void
avd_ensure_wddm_node1_ctx(struct aurora_device *dev,
                          struct aurora_video_decoder *dec)
{
   if (!dev || !dec || dec->wddm_node1_ctx || dec->wddm_node1_attempted)
      return;
   dec->wddm_node1_attempted = true;

   if (!dev->kt_callbacks.pfnCreateContextVirtualCb || !dev->hRTDevice.handle ||
       !dev->screen)
      return;

   struct agx_bo *dma_bo =
      aurora_video_alloc_dummy_dma_bo(dev->screen, &dec->wddm_node1_dma_va);
   if (!dma_bo || dec->wddm_node1_dma_va == 0u) {
      if (dma_bo)
         aurora_video_free_dummy_dma_bo(dev->screen, dma_bo);
      dec->wddm_node1_dma_va = 0u;
      aurora_log("AVD WDDM Node 1 dummy DMA BO allocation unavailable (non-fatal)");
      return;
   }

   struct aurora_agxw_context_private priv;
   memset(&priv, 0, sizeof(priv));
   priv.version = AURORA_AGXW_CONTEXT_PRIVATE_VERSION;
   priv.struct_size = sizeof(priv);
   priv.priority = AURORA_AGXW_PRIORITY_MEDIUM;
   priv.flags = AURORA_AGXW_CONTEXT_FLAG_VA_INTERLOCK;
   priv.usc_exec_base =
      (dev->adapter && dev->adapter->identity_valid &&
       dev->adapter->identity.gpu_generation >= 15u)
         ? AURORA_AGXW_42BIT_USC_EXEC_BASE
         : AURORA_AGXW_VM_USER_START;

   D3DDDICB_CREATECONTEXTVIRTUAL cc;
   memset(&cc, 0, sizeof(cc));
   cc.NodeOrdinal = AGXW_NODE_VIDEO_DECODE;
   cc.EngineAffinity = 1u;
   cc.pPrivateDriverData = &priv;
   cc.PrivateDriverDataSize = sizeof(priv);

   HRESULT hr = dev->kt_callbacks.pfnCreateContextVirtualCb(
      dev->hRTDevice.handle, &cc);
   if (SUCCEEDED(hr) && cc.hContext != NULL) {
      dec->wddm_node1_ctx = cc.hContext;
      dec->wddm_node1_dma_bo = dma_bo;
      if (dev->kt_callbacks.pfnCreateSynchronizationObject2Cb &&
          dev->kt_callbacks.pfnSignalSynchronizationObjectFromGpuCb) {
         D3DDDICB_CREATESYNCHRONIZATIONOBJECT2 cso;
         memset(&cso, 0, sizeof(cso));
         cso.Info.Type = D3DDDI_MONITORED_FENCE;
         cso.Info.MonitoredFence.InitialFenceValue = 0u;
         HRESULT shr = dev->kt_callbacks.pfnCreateSynchronizationObject2Cb(
            dev->hRTDevice.handle, &cso);
         if (SUCCEEDED(shr) && cso.hSyncObject != 0u &&
             cso.Info.MonitoredFence.FenceValueCPUVirtualAddress != NULL) {
            dec->wddm_node1_fence = cso.hSyncObject;
            dec->wddm_node1_fence_va =
               (const volatile uint64_t *)cso.Info.MonitoredFence.FenceValueCPUVirtualAddress;
            dec->wddm_node1_fence_val = 0u;
         } else if (SUCCEEDED(shr) && cso.hSyncObject != 0u &&
                    dev->kt_callbacks.pfnDestroySynchronizationObjectCb) {
            D3DDDICB_DESTROYSYNCHRONIZATIONOBJECT dso;
            memset(&dso, 0, sizeof(dso));
            dso.hSyncObject = cso.hSyncObject;
            (void)dev->kt_callbacks.pfnDestroySynchronizationObjectCb(
               dev->hRTDevice.handle, &dso);
         }
      }
      aurora_log("AVD WDDM Node 1 context created hCtx=%p dma_va=0x%llx fence=0x%x",
                 dec->wddm_node1_ctx, (unsigned long long)dec->wddm_node1_dma_va,
                 (unsigned)dec->wddm_node1_fence);
   } else {
      aurora_video_free_dummy_dma_bo(dev->screen, dma_bo);
      dec->wddm_node1_dma_va = 0u;
      aurora_log("AVD WDDM Node 1 context unavailable hr=0x%08lx (non-fatal)",
                 (unsigned long)hr);
   }
}

static void
avd_destroy_wddm_node1_ctx(struct aurora_device *dev,
                           struct aurora_video_decoder *dec)
{
   if (!dev || !dec)
      return;
   if (dec->wddm_node1_ctx) {
      if (dev->hRTDevice.handle && dev->kt_callbacks.pfnDestroyContextCb) {
         D3DDDICB_DESTROYCONTEXT dc;
         memset(&dc, 0, sizeof(dc));
         dc.hContext = dec->wddm_node1_ctx;
         (void)dev->kt_callbacks.pfnDestroyContextCb(dev->hRTDevice.handle, &dc);
      }
      dec->wddm_node1_ctx = NULL;
   }
   if (dec->wddm_node1_fence != 0u) {
      if (dev->hRTDevice.handle &&
          dev->kt_callbacks.pfnDestroySynchronizationObjectCb) {
         D3DDDICB_DESTROYSYNCHRONIZATIONOBJECT dso;
         memset(&dso, 0, sizeof(dso));
         dso.hSyncObject = dec->wddm_node1_fence;
         (void)dev->kt_callbacks.pfnDestroySynchronizationObjectCb(
            dev->hRTDevice.handle, &dso);
      }
      dec->wddm_node1_fence = 0u;
   }
   dec->wddm_node1_fence_va = NULL;
   dec->wddm_node1_fence_val = 0u;
   if (dec->wddm_node1_dma_bo) {
      aurora_video_free_dummy_dma_bo(dev->screen, dec->wddm_node1_dma_bo);
      dec->wddm_node1_dma_bo = NULL;
   }
   dec->wddm_node1_dma_va = 0u;
}

static bool
avd_wddm_begin_decode(struct aurora_device *dev,
                      struct aurora_video_decoder *dec,
                      uint64_t *out_tag)
{
   if (!dev || !dec)
      return false;
   if (!dec->wddm_node1_ctx && !dec->wddm_node1_attempted)
      avd_ensure_wddm_node1_ctx(dev, dec);
   if (!dec->wddm_node1_ctx || dec->wddm_node1_dma_va == 0u ||
       !dev->hRTDevice.handle || !dev->kt_callbacks.pfnSubmitCommandCb)
      return false;

   /* Keep at most one telemetry packet in flight per decoder on Node 1 so
    * VidSch's SW queue can never accumulate a multi-packet backlog while a
    * prior submission has not retired yet. */
   if (dec->wddm_node1_fence != 0u && dec->wddm_node1_fence_va != NULL) {
      if (avd_read_fence_u64(dec->wddm_node1_fence_va) < dec->wddm_node1_fence_val)
         return false;
   }

   uint64_t seq = (uint64_t)InterlockedIncrement64(&g_avd_wddm_tag_seq);
   uint64_t tag = (((uint64_t)GetCurrentProcessId() & 0xffffffffull) << 32) |
                  (seq & 0xffffffffull);
   if (tag == 0u)
      tag = 1u;

   struct agxw_video_dma_private priv;
   memset(&priv, 0, sizeof(priv));
   priv.magic = AGXW_VIDEO_DMA_MAGIC;
   priv.version = AGXW_VIDEO_DMA_VERSION;
   priv.op = AGXW_VIDEO_DMA_OP_BEGIN;
   priv.timeout_ms = 250u;
   priv.tag = tag;

   /* Pass non-zero CommandLength (16B) at a resident dummy GPU VA so Windows
    * VidSch dispatches a real DMA packet to AgxwVideoNodeSubmitVirtual on Node 1
    * instead of short-circuiting a 0-byte sync packet. */
   D3DDDICB_SUBMITCOMMAND sc;
   memset(&sc, 0, sizeof(sc));
   sc.Commands = dec->wddm_node1_dma_va;
   sc.CommandLength = 16u;
   sc.BroadcastContextCount = 1u;
   sc.BroadcastContext[0] = dec->wddm_node1_ctx;
   sc.pPrivateDriverData = &priv;
   sc.PrivateDriverDataSize = sizeof(priv);

   HRESULT hr = dev->kt_callbacks.pfnSubmitCommandCb(dev->hRTDevice.handle, &sc);
   if (FAILED(hr))
      return false;
   if (dec->wddm_node1_fence != 0u && dec->wddm_node1_fence_va != NULL &&
       dev->kt_callbacks.pfnSignalSynchronizationObjectFromGpuCb) {
      uint64_t next_val = dec->wddm_node1_fence_val + 1u;
      D3DKMT_HANDLE sync_arr[1] = { dec->wddm_node1_fence };
      UINT64 val_arr[1] = { next_val };
      D3DDDICB_SIGNALSYNCHRONIZATIONOBJECTFROMGPU sg;
      memset(&sg, 0, sizeof(sg));
      sg.hContext = dec->wddm_node1_ctx;
      sg.ObjectCount = 1u;
      sg.ObjectHandleArray = sync_arr;
      sg.MonitoredFenceValueArray = val_arr;
      if (SUCCEEDED(dev->kt_callbacks.pfnSignalSynchronizationObjectFromGpuCb(
             dev->hRTDevice.handle, &sg))) {
         dec->wddm_node1_fence_val = next_val;
      }
   }
   if (out_tag)
      *out_tag = tag;
   return true;
}

static void
avd_wddm_end_decode(struct aurora_device *dev,
                    struct aurora_video_decoder *dec,
                    uint64_t tag)
{
   if (!dev || !dec || !dev->adapter || !dev->adapter->hRTAdapter.handle ||
       !dev->kt_callbacks.pfnEscapeCb)
      return;

   struct agx_d3dkmt_video_complete_escape esc_blob;
   memset(&esc_blob, 0, sizeof(esc_blob));
   esc_blob.hdr.magic = AGXW_ESCAPE_MAGIC;
   esc_blob.hdr.version = AGXW_ESCAPE_VERSION;
   esc_blob.hdr.op = AGXW_ESC_VIDEO_COMPLETE;
   esc_blob.hdr.payload_size = sizeof(esc_blob.body);
   esc_blob.body.node_ordinal = AGXW_NODE_VIDEO_DECODE;
   esc_blob.body.flags = 0u;
   esc_blob.body.tag = tag;

   D3DDDICB_ESCAPE esc;
   memset(&esc, 0, sizeof(esc));
   esc.hDevice = dev->hRTDevice.handle;
   esc.pPrivateDriverData = &esc_blob;
   esc.PrivateDriverDataSize = sizeof(esc_blob);
   esc.hContext = NULL;

   (void)dev->kt_callbacks.pfnEscapeCb(dev->adapter->hRTAdapter.handle, &esc);
}

/* =========================================================================
 * Helper Utilities
 * ========================================================================= */
static inline uint32_t
avd_align_up(uint32_t v, uint32_t a)
{
   return (v + a - 1u) & ~(a - 1u);
}

static inline uint64_t
avd_align_up64(uint64_t v, uint64_t a)
{
   return (v + a - 1u) & ~(a - 1u);
}

static inline uint32_t
avd_div_up(uint32_t v, uint32_t d)
{
   return (v + d - 1u) / d;
}

static inline uint32_t
avd_roundup_pow2(uint32_t v)
{
   if (v <= 1u)
      return 1u;
   v--;
   v |= v >> 1;
   v |= v >> 2;
   v |= v >> 4;
   v |= v >> 8;
   v |= v >> 16;
   return v + 1u;
}

static inline uint32_t
avd_ceil_log2(uint32_t v)
{
   uint32_t n = 0;
   if (v <= 1u)
      return 0;
   v--;
   while (v > 0u) {
      v >>= 1;
      n++;
   }
   return n;
}

static void
avd_calc_tile_meta(uint32_t w, uint32_t h, uint32_t bpb, uint32_t tile_dim,
                   uint32_t meta_hdr_bytes, uint32_t *tile, uint32_t *meta)
{
   uint32_t tw = avd_div_up(w, tile_dim);
   uint32_t th = avd_div_up(h, tile_dim);
   uint32_t tb = tile_dim * tile_dim * avd_div_up(bpb, 8u);
   *tile = avd_align_up(tw * th * tb, 16u);
   uint32_t mw = avd_roundup_pow2(tw);
   uint32_t mh = avd_roundup_pow2(th);
   *meta = avd_align_up(mw * mh * meta_hdr_bytes, 16u);
}

static void
avd_fill_comp_420(struct aurora_avd_comp_layout *comp, uint32_t bit_depth,
                  uint32_t width, uint32_t height)
{
   uint32_t y = 0, y_meta = 0, uv = 0, uv_meta = 0;
   avd_calc_tile_meta(width, height, bit_depth, 32u, 32u, &y, &y_meta);
   avd_calc_tile_meta(width / 2u, height / 2u, bit_depth * 2u, 16u, 8u, &uv, &uv_meta);
   comp->offsets[0] = y;
   comp->offsets[1] = 0u;
   comp->offsets[2] = y + y_meta + uv;
   comp->offsets[3] = y + y_meta;
   comp->size = y + y_meta + uv + uv_meta;
}

static bool
avd_probe_caps(AURORA_AVD_CAPS_OUT *out)
{
   return aurora_avd_probe_caps(out);
}

static bool
avd_dma_alloc(HANDLE h, uint64_t size, struct aurora_avd_dma_buf *buf)
{
   memset(buf, 0, sizeof(*buf));
   if (h == INVALID_HANDLE_VALUE || size == 0u)
      return false;
   AURORA_AVD_ALLOC_BUF_IN in = { .Size = size, .Flags = 0, .Reserved = 0 };
   AURORA_AVD_ALLOC_BUF_OUT out;
   memset(&out, 0, sizeof(out));
   DWORD br = 0;
   if (!DeviceIoControl(h, IOCTL_AVD_ALLOC_BUF, &in, sizeof(in),
                        &out, sizeof(out), &br, NULL) || br < sizeof(out))
      return false;
   buf->handle = out.Handle;
   buf->iova = out.Iova;
   buf->cpu = (uint8_t *)(uintptr_t)out.UserVa;
   buf->size = out.Size;
   if (buf->cpu && buf->size > 0u)
      memset(buf->cpu, 0, (size_t)buf->size);
   return buf->handle != 0u && buf->iova != 0u && buf->cpu != NULL;
}

static void
avd_dma_free(HANDLE h, struct aurora_avd_dma_buf *buf)
{
   if (h != INVALID_HANDLE_VALUE && buf->handle != 0u) {
      AURORA_AVD_FREE_BUF_IN in = { .Handle = buf->handle };
      DWORD br = 0;
      (void)DeviceIoControl(h, IOCTL_AVD_FREE_BUF, &in, sizeof(in), NULL, 0, &br, NULL);
   }
   memset(buf, 0, sizeof(*buf));
}

static bool
avd_ensure_dma_size(HANDLE h, struct aurora_avd_dma_buf *buf, uint64_t need)
{
   if (buf->handle != 0u && buf->size >= need)
      return true;
   avd_dma_free(h, buf);
   return avd_dma_alloc(h, need, buf);
}

static enum aurora_avd_profile_id
guid_to_profile(const GUID *g)
{
   if (!g)
      return AURORA_PROF_UNKNOWN;
   if (memcmp(g, &AURORA_DXVA_H264_VLD_NOFGT, sizeof(GUID)) == 0)
      return AURORA_PROF_H264;
   if (memcmp(g, &AURORA_DXVA_HEVC_VLD_MAIN, sizeof(GUID)) == 0)
      return AURORA_PROF_HEVC_MAIN;
   if (memcmp(g, &AURORA_DXVA_HEVC_VLD_MAIN10, sizeof(GUID)) == 0)
      return AURORA_PROF_HEVC_MAIN10;
   if (memcmp(g, &AURORA_DXVA_VP9_VLD_PROFILE0, sizeof(GUID)) == 0)
      return AURORA_PROF_VP9_PROFILE0;
   if (memcmp(g, &AURORA_DXVA_VP9_VLD_10BIT_PROFILE2, sizeof(GUID)) == 0)
      return AURORA_PROF_VP9_PROFILE2;
   if (memcmp(g, &AURORA_DXVA_AV1_VLD_PROFILE0, sizeof(GUID)) == 0)
      return AURORA_PROF_AV1_PROFILE0;
   return AURORA_PROF_UNKNOWN;
}

static bool
profile_supported_by_caps(enum aurora_avd_profile_id p, const AURORA_AVD_CAPS_OUT *caps)
{
   switch (p) {
   case AURORA_PROF_H264:
      return (caps->Capabilities & AURORA_AVD_CAP_H264) != 0u;
   case AURORA_PROF_HEVC_MAIN:
   case AURORA_PROF_HEVC_MAIN10:
      return (caps->Capabilities & AURORA_AVD_CAP_HEVC) != 0u;
   case AURORA_PROF_VP9_PROFILE0:
   case AURORA_PROF_VP9_PROFILE2:
      return (caps->Capabilities & AURORA_AVD_CAP_VP9) != 0u;
   case AURORA_PROF_AV1_PROFILE0:
      return (caps->Capabilities & AURORA_AVD_CAP_AV1) != 0u;
   default:
      return false;
   }
}

static bool
profile_format_ok(enum aurora_avd_profile_id p, DXGI_FORMAT fmt)
{
   switch (p) {
   case AURORA_PROF_H264:
   case AURORA_PROF_HEVC_MAIN:
   case AURORA_PROF_VP9_PROFILE0:
      return fmt == DXGI_FORMAT_NV12;
   case AURORA_PROF_HEVC_MAIN10:
   case AURORA_PROF_VP9_PROFILE2:
   case AURORA_PROF_AV1_PROFILE0:
      return fmt == DXGI_FORMAT_P010 || fmt == DXGI_FORMAT_NV12;
   default:
      return false;
   }
}

/* =========================================================================
 * Instruction Stream Builder
 * ========================================================================= */
struct avd_prog {
   uint32_t *words;
   uint32_t cap;
   uint32_t n;
   bool overflow;
};

static inline void
pb_push(struct avd_prog *pb, uint32_t w)
{
   if (pb->n < pb->cap)
      pb->words[pb->n++] = w;
   else
      pb->overflow = true;
}

static inline void
pb_pusha(struct avd_prog *pb, uint64_t addr)
{
   pb_push(pb, (uint32_t)(addr & 0xffffffffu));
   pb_push(pb, (uint32_t)(addr >> 32));
}

static inline void
pb_push_comp(struct avd_prog *pb, uint64_t comp_base, const uint32_t offsets[4])
{
   for (int i = 0; i < 4; ++i)
      pb_pusha(pb, comp_base + offsets[i]);
}

/* =========================================================================
 * Surface Pool & Output Copy
 * ========================================================================= */
struct avd_surface_layout {
   struct aurora_avd_comp_layout comp;
   uint32_t bpl;
   uint64_t uv_off;
   uint64_t comp_off;
   uint64_t mv_off;
   uint64_t total;
};

static struct avd_surface_layout
avd_surface_layout(uint32_t coded_w, uint32_t coded_h, uint32_t bit_depth, uint64_t mv_size)
{
   struct avd_surface_layout l;
   uint32_t aw = avd_align_up(coded_w, 64u);
   uint32_t ah = avd_align_up(coded_h, 16u);
   uint32_t bpp = (bit_depth > 8u) ? 2u : 1u;

   /* Align linear plane pitch to 128 bytes (AIL_CACHELINE) so AVD output pitch
    * matches linear AGX Texture2DArray stride directly for single-memcpy upload,
    * while keeping aw 64-px aligned for avd_fill_comp_420(). */
   l.bpl = avd_align_up(coded_w * bpp, 128u);
   avd_fill_comp_420(&l.comp, bit_depth, aw, ah);
   l.uv_off = (uint64_t)l.bpl * ah;
   l.comp_off = avd_align_up64(l.uv_off + l.uv_off / 2u, AVD_ALIGN_BYTES);
   l.mv_off = avd_align_up64(l.comp_off + l.comp.size, AVD_ALIGN_BYTES);
   l.total = avd_align_up64(l.mv_off + mv_size + 256u, 4096u);
   return l;
}

static inline void
avd_keep_mask_set(uint64_t keep_mask[2], uint32_t idx)
{
   if (idx < AVD_MAX_SURFACES)
      keep_mask[idx >> 6] |= (UINT64_C(1) << (idx & 63u));
}

static inline bool
avd_keep_mask_test(const uint64_t keep_mask[2], uint32_t idx)
{
   if (idx >= AVD_MAX_SURFACES)
      return false;
   return (keep_mask[idx >> 6] & (UINT64_C(1) << (idx & 63u))) != 0u;
}

static uint64_t
avd_pool_bytes(const struct aurora_video_decoder *dec)
{
   uint64_t total = 0u;
   for (uint32_t i = 0; i < AVD_MAX_SURFACES; ++i)
      total += dec->surfaces[i].dma.size;
   return total;
}

static uint32_t
avd_evict_unreferenced_surfaces(struct aurora_video_decoder *dec,
                                const uint64_t keep_mask[2],
                                uint64_t target_bytes)
{
   uint32_t freed = 0u;
   uint64_t total = avd_pool_bytes(dec);
   while (total > target_bytes) {
      int best = -1;
      uint64_t best_seq = UINT64_MAX;
      for (uint32_t i = 0; i < AVD_MAX_SURFACES; ++i) {
         if (dec->surfaces[i].dma.handle == 0u)
            continue;
         if (keep_mask && avd_keep_mask_test(keep_mask, i))
            continue;
         if (best < 0 || dec->surfaces[i].last_used_seq < best_seq) {
            best = (int)i;
            best_seq = dec->surfaces[i].last_used_seq;
         }
      }
      if (best < 0)
         break;
      total -= dec->surfaces[best].dma.size;
      avd_dma_free(dec->avd_handle, &dec->surfaces[best].dma);
      dec->surfaces[best].valid = false;
      dec->surfaces[best].hevc_is_intra = false;
      dec->surfaces[best].h264_is_intra = false;
      dec->surfaces[best].last_used_seq = 0u;
      if (dec->av1)
         dec->av1->pictures[best].valid = false;
      freed++;
   }
   return freed;
}

static bool
avd_ensure_scratch_dma(struct aurora_video_decoder *dec, uint64_t need,
                       const uint64_t keep_mask[2])
{
   if (avd_ensure_dma_size(dec->avd_handle, &dec->scratch_dma, need))
      return true;
   if (avd_evict_unreferenced_surfaces(dec, keep_mask, 0u) > 0u)
      return avd_ensure_dma_size(dec->avd_handle, &dec->scratch_dma, need);
   return false;
}

static bool
avd_grow_bs_dma(struct aurora_video_decoder *dec, uint64_t need_bytes)
{
   uint64_t need_total = avd_align_up64(need_bytes + 256u, 4096u);
   if (need_total > AURORA_AVD_MAX_BUF_BYTES)
      return false;
   if (dec->bs_dma.handle != 0u && dec->bs_dma.size >= need_total)
      return true;

   uint64_t alloc_sz = dec->bs_dma.size ? dec->bs_dma.size : AVD_BS_BUF_INIT_BYTES;
   while (alloc_sz < need_total && alloc_sz < AVD_BS_BUF_BYTES)
      alloc_sz <<= 1;
   if (alloc_sz < need_total)
      alloc_sz = need_total;
   if (alloc_sz > AURORA_AVD_MAX_BUF_BYTES)
      alloc_sz = AURORA_AVD_MAX_BUF_BYTES;

   if (dec->bs_size == 0u || !dec->bs_dma.cpu) {
      avd_dma_free(dec->avd_handle, &dec->bs_dma);
      if (!avd_dma_alloc(dec->avd_handle, alloc_sz, &dec->bs_dma)) {
         dec->bs_size = 0u;
         return false;
      }
      return true;
   }

   /* Preserve already-ingested bitstream bytes across multi-call appends. */
   struct aurora_avd_dma_buf next_dma;
   if (avd_dma_alloc(dec->avd_handle, alloc_sz, &next_dma)) {
      memcpy(next_dma.cpu, dec->bs_dma.cpu, dec->bs_size);
      avd_dma_free(dec->avd_handle, &dec->bs_dma);
      dec->bs_dma = next_dma;
      return true;
   }

   /* Fallback under tight kernel quota: stash in heap, free old bs_dma, retry. */
   uint8_t *stash = (uint8_t *)malloc(dec->bs_size);
   if (!stash)
      return false;
   memcpy(stash, dec->bs_dma.cpu, dec->bs_size);
   avd_dma_free(dec->avd_handle, &dec->bs_dma);
   bool ok = avd_dma_alloc(dec->avd_handle, alloc_sz, &dec->bs_dma);
   if (ok)
      memcpy(dec->bs_dma.cpu, stash, dec->bs_size);
   else
      dec->bs_size = 0u;
   free(stash);
   return ok;
}

/* DXVA rotates through output indices even after older pictures leave the
 * reference map. Move only the backing allocation, never picture metadata.
 * VP9 and AV1 supply the whole eight-entry map plus the current references.
 * For H.264 only a completed, explicitly non-reference picture is eligible. */
static void
avd_recycle_surface_dma(struct aurora_video_decoder *dec,
                        struct aurora_avd_surface_slot *dst,
                        uint32_t w, uint32_t h, uint32_t depth,
                        const struct avd_surface_layout *layout,
                        const uint64_t keep_mask[2])
{
   if (!keep_mask || dst->dma.handle ||
       (dec->profile != AURORA_PROF_H264 &&
        dec->profile != AURORA_PROF_VP9_PROFILE0 &&
        dec->profile != AURORA_PROF_VP9_PROFILE2 &&
        dec->profile != AURORA_PROF_AV1_PROFILE0))
      return;

   uint32_t donor = AVD_MAX_SURFACES;
   for (uint32_t i = 0; i < AVD_MAX_SURFACES; ++i) {
      const struct aurora_avd_surface_slot *s = &dec->surfaces[i];
      if (!s->valid || !s->dma.handle || avd_keep_mask_test(keep_mask, i) ||
          (dec->profile == AURORA_PROF_H264 && !s->h264_nonref) ||
          s->coded_w != w || s->coded_h != h || s->bit_depth != depth ||
          s->mv_off != layout->mv_off || s->dma.size < layout->total)
         continue;
      if (donor == AVD_MAX_SURFACES || s->last_used_seq < dec->surfaces[donor].last_used_seq)
         donor = i;
   }
   if (donor == AVD_MAX_SURFACES)
      return;

   struct aurora_avd_surface_slot *src = &dec->surfaces[donor];
   dst->dma = src->dma;
   memset(src, 0, sizeof(*src));
   if (dec->av1)
      dec->av1->pictures[donor].valid = false;
   /* Preserve fresh allocation contents for padding, segment maps and MV. */
   memset(dst->dma.cpu, 0, (size_t)dst->dma.size);
}

static struct aurora_avd_surface_slot *
avd_get_or_alloc_surface_mv(struct aurora_video_decoder *dec, uint32_t idx,
                            uint32_t coded_w, uint32_t coded_h, uint32_t bit_depth,
                            uint64_t mv_size, const uint64_t keep_mask[2])
{
   if (idx >= AVD_MAX_SURFACES)
      return NULL;
   struct aurora_avd_surface_slot *slot = &dec->surfaces[idx];
   struct avd_surface_layout l = avd_surface_layout(coded_w, coded_h, bit_depth, mv_size);
   if (dec->profile == AURORA_PROF_H264) {
      /* Only compressed pixels and motion vectors survive the upload. */
      l.mv_off -= l.comp_off;
      l.comp_off = 0;
      l.total = avd_align_up64(l.mv_off + mv_size + 256u, 4096u);
   }

   if (slot->valid && slot->coded_w == coded_w && slot->coded_h == coded_h &&
       slot->bit_depth == bit_depth && slot->dma.handle != 0u &&
       slot->dma.size >= l.total && slot->mv_off == l.mv_off) {
      slot->last_used_seq = ++dec->surface_lru_seq;
      if (avd_pool_bytes(dec) > AVD_DPB_POOL_BUDGET)
         avd_evict_unreferenced_surfaces(dec, keep_mask, AVD_DPB_POOL_BUDGET);
      return slot;
   }

   avd_recycle_surface_dma(dec, slot, coded_w, coded_h, bit_depth, &l, keep_mask);
   uint64_t cur_pool = avd_pool_bytes(dec);
   uint64_t delta = (l.total > slot->dma.size) ? (l.total - slot->dma.size) : 0u;
   if (cur_pool + delta > AVD_DPB_POOL_BUDGET) {
      uint64_t target = (AVD_DPB_POOL_BUDGET > delta)
                           ? (AVD_DPB_POOL_BUDGET - delta) : 0u;
      avd_evict_unreferenced_surfaces(dec, keep_mask, target);
   }

   if (!avd_ensure_dma_size(dec->avd_handle, &slot->dma, l.total)) {
      if (avd_evict_unreferenced_surfaces(dec, keep_mask, 0u) == 0u ||
          !avd_ensure_dma_size(dec->avd_handle, &slot->dma, l.total)) {
         slot->valid = false;
         if (dec->av1 && idx < AVD_MAX_SURFACES)
            dec->av1->pictures[idx].valid = false;
         return NULL;
      }
   }
   /* Slot DMA or geometry was replaced/reconfigured; invalidate any stale
    * AV1 picture metadata referencing this slot before writing new layout. */
   if (dec->av1 && idx < AVD_MAX_SURFACES)
      dec->av1->pictures[idx].valid = false;
   slot->coded_w = coded_w;
   slot->coded_h = coded_h;
   slot->bpl = l.bpl;
   slot->bit_depth = bit_depth;
   slot->y_off = 0u;
   slot->uv_off = l.uv_off;
   slot->comp_off = l.comp_off;
   slot->mv_off = l.mv_off;
   slot->comp = l.comp;
   slot->hevc_is_intra = false;
   slot->h264_is_intra = false;
   slot->last_used_seq = ++dec->surface_lru_seq;
   slot->valid = true;
   return slot;
}

static struct aurora_avd_surface_slot *
avd_get_or_alloc_surface(struct aurora_video_decoder *dec, uint32_t idx,
                         uint32_t coded_w, uint32_t coded_h, uint32_t bit_depth,
                         bool is_hevc, const uint64_t keep_mask[2])
{
   uint64_t mv_size;
   if (is_hevc) {
      mv_size = (uint64_t)avd_div_up(avd_align_up(coded_w, 64u), 64u) *
                avd_div_up(avd_align_up(coded_h, 16u), 64u) * 256u;
   } else {
      uint32_t per_mb = (dec->caps.Quirks & AURORA_AVD_QUIRK_H264_MV_128) ? 128u : 64u;
      mv_size = (uint64_t)(avd_div_up(coded_w, 16u) + 1u) *
                (avd_div_up(coded_h, 16u) + 1u) * per_mb;
   }
   return avd_get_or_alloc_surface_mv(dec, idx, coded_w, coded_h, bit_depth,
                                      mv_size, keep_mask);
}

static void
avd_copy_surface_to_output_view(struct aurora_device *dev,
                                const struct aurora_avd_surface_slot *slot,
                                const struct aurora_video_decoder_output_view *view)
{
   if (!slot || !slot->valid || !slot->dma.cpu || !view || !view->res)
      return;
   struct aurora_resource *res = view->res;
   UINT slice = view->first_array_slice;
   if (slice >= MAX2(res->array_size, 1u))
      slice = 0u;

   uint32_t dst_h = res->height;
   uint32_t bpp = (res->dxgi_format == DXGI_FORMAT_P010) ? 2u : 1u;
   uint32_t src_bpp = (slot->bit_depth > 8u) ? 2u : 1u;
   uint32_t copy_w_px = MIN2(res->width, slot->coded_w);
   uint32_t copy_h_px = MIN2(dst_h, slot->coded_h);
   const uint8_t *src_y = slot->dma.cpu + slot->y_off;
   const uint8_t *src_uv = slot->dma.cpu + slot->uv_off;

   /* Fast GPU direct upload path: straight from AppleAvd DMA buffer into GPU
    * Y (prsrc) and UV (yuv_uv_prsrc) planes without an intermediate CPU copy. */
   if (res->prsrc && res->yuv_uv_prsrc && dev && dev->pctx && bpp == src_bpp) {
      aurora_lock(dev);
      aurora_yuv_upload_planes_locked(dev, res, slice,
                                      src_y, slot->bpl,
                                      src_uv, slot->bpl,
                                      0u, 0u, copy_w_px, copy_h_px);
      res->yuv_gpu_dirty = true;
      aurora_unlock(dev);
      return;
   }

   if (res->prsrc && res->yuv_uv_prsrc && dev && dev->pctx) {
      aurora_lock(dev);
      if (!aurora_yuv_ensure_cpu_locked(res)) {
         aurora_unlock(dev);
         return;
      }
      uint8_t *dst_base = res->yuv_cpu + (size_t)slice * res->yuv_slice_pitch;
      uint32_t dst_pitch = res->yuv_row_pitch;
      uint8_t *dst_y = dst_base;
      uint8_t *dst_uv = dst_base + (size_t)dst_h * dst_pitch;
      uint32_t uv_elems = MIN2((copy_w_px + 1u) & ~1u,
                               MIN2(slot->bpl / src_bpp, dst_pitch / bpp));
      uint32_t uv_h = (copy_h_px + 1u) / 2u;
      if (src_bpp == 2u && bpp == 1u) {
         /* 10-bit P010 -> 8-bit NV12 downsample fallback if caller chose NV12 on Main10. */
         for (uint32_t y = 0; y < copy_h_px; ++y) {
            const uint16_t *sy = (const uint16_t *)(src_y + (size_t)y * slot->bpl);
            uint8_t *dy = dst_y + (size_t)y * dst_pitch;
            for (uint32_t x = 0; x < copy_w_px; ++x)
               dy[x] = (uint8_t)(sy[x] >> 8);
         }
         for (uint32_t y = 0; y < uv_h; ++y) {
            const uint16_t *suv = (const uint16_t *)(src_uv + (size_t)y * slot->bpl);
            uint8_t *duv = dst_uv + (size_t)y * dst_pitch;
            for (uint32_t x = 0; x < uv_elems; ++x)
               duv[x] = (uint8_t)(suv[x] >> 8);
         }
         aurora_yuv_upload_planes_locked(dev, res, slice,
                                         dst_y, dst_pitch,
                                         dst_uv, dst_pitch,
                                         0u, 0u, copy_w_px, copy_h_px);
         res->yuv_gpu_dirty = true;
      } else if (src_bpp == 1u && bpp == 2u) {
         /* 8-bit NV12 -> 10-bit P010 upsample if caller chose P010 on 8-bit stream. */
         for (uint32_t y = 0; y < copy_h_px; ++y) {
            const uint8_t *sy = src_y + (size_t)y * slot->bpl;
            uint16_t *dy = (uint16_t *)(dst_y + (size_t)y * dst_pitch);
            for (uint32_t x = 0; x < copy_w_px; ++x)
               dy[x] = (uint16_t)((uint16_t)sy[x] << 8);
         }
         for (uint32_t y = 0; y < uv_h; ++y) {
            const uint8_t *suv = src_uv + (size_t)y * slot->bpl;
            uint16_t *duv = (uint16_t *)(dst_uv + (size_t)y * dst_pitch);
            for (uint32_t x = 0; x < uv_elems; ++x)
               duv[x] = (uint16_t)((uint16_t)suv[x] << 8);
         }
         aurora_yuv_upload_planes_locked(dev, res, slice,
                                         dst_y, dst_pitch,
                                         dst_uv, dst_pitch,
                                         0u, 0u, copy_w_px, copy_h_px);
         res->yuv_gpu_dirty = true;
      }
      aurora_unlock(dev);
      return;
   }

   if (!res->yuv_cpu)
      return;

   uint8_t *dst_base = res->yuv_cpu + (size_t)slice * res->yuv_slice_pitch;
   uint32_t dst_pitch = res->yuv_row_pitch;
   uint8_t *dst_y = dst_base;
   uint8_t *dst_uv = dst_base + (size_t)dst_h * dst_pitch;

   if (bpp == src_bpp) {
      uint32_t row_bytes = copy_w_px * bpp;
      if (dst_pitch == slot->bpl && dst_h == slot->coded_h) {
         memcpy(dst_y, src_y, (size_t)dst_pitch * copy_h_px);
         memcpy(dst_uv, src_uv, (size_t)dst_pitch * ((copy_h_px + 1u) / 2u));
      } else {
         for (uint32_t y = 0; y < copy_h_px; ++y)
            memcpy(dst_y + (size_t)y * dst_pitch, src_y + (size_t)y * slot->bpl, row_bytes);
         uint32_t uv_h = (copy_h_px + 1u) / 2u;
         for (uint32_t y = 0; y < uv_h; ++y)
            memcpy(dst_uv + (size_t)y * dst_pitch, src_uv + (size_t)y * slot->bpl, row_bytes);
      }
   } else if (src_bpp == 2u && bpp == 1u) {
      /* 10-bit P010 -> 8-bit NV12 downsample fallback if caller chose NV12 on Main10. */
      uint32_t uv_elems = MIN2((copy_w_px + 1u) & ~1u,
                               MIN2(slot->bpl / src_bpp, dst_pitch / bpp));
      uint32_t uv_h = (copy_h_px + 1u) / 2u;
      for (uint32_t y = 0; y < copy_h_px; ++y) {
         const uint16_t *sy = (const uint16_t *)(src_y + (size_t)y * slot->bpl);
         uint8_t *dy = dst_y + (size_t)y * dst_pitch;
         for (uint32_t x = 0; x < copy_w_px; ++x)
            dy[x] = (uint8_t)(sy[x] >> 8);
      }
      for (uint32_t y = 0; y < uv_h; ++y) {
         const uint16_t *suv = (const uint16_t *)(src_uv + (size_t)y * slot->bpl);
         uint8_t *duv = dst_uv + (size_t)y * dst_pitch;
         for (uint32_t x = 0; x < uv_elems; ++x)
            duv[x] = (uint8_t)(suv[x] >> 8);
      }
   } else if (src_bpp == 1u && bpp == 2u) {
      /* 8-bit NV12 -> 10-bit P010 upsample if caller chose P010 on 8-bit stream. */
      uint32_t uv_elems = MIN2((copy_w_px + 1u) & ~1u,
                               MIN2(slot->bpl / src_bpp, dst_pitch / bpp));
      uint32_t uv_h = (copy_h_px + 1u) / 2u;
      for (uint32_t y = 0; y < copy_h_px; ++y) {
         const uint8_t *sy = src_y + (size_t)y * slot->bpl;
         uint16_t *dy = (uint16_t *)(dst_y + (size_t)y * dst_pitch);
         for (uint32_t x = 0; x < copy_w_px; ++x)
            dy[x] = (uint16_t)((uint16_t)sy[x] << 8);
      }
      for (uint32_t y = 0; y < uv_h; ++y) {
         const uint8_t *suv = src_uv + (size_t)y * slot->bpl;
         uint16_t *duv = (uint16_t *)(dst_uv + (size_t)y * dst_pitch);
         for (uint32_t x = 0; x < uv_elems; ++x)
            duv[x] = (uint16_t)((uint16_t)suv[x] << 8);
      }
   }
}

/* =========================================================================
 * H.264 Hardware Decoder Packer (DXVA_PicParams_H264 + Slice_H264_Long)
 * ========================================================================= */
static const uint8_t h264_zz4[16] = {
    0,  1,  4,  8,  5,  2,  3,  6,
    9, 12, 13, 10,  7, 11, 14, 15,
};

static const uint8_t h264_zz8[64] = {
    0,  1,  8, 16,  9,  2,  3, 10,
   17, 24, 32, 25, 18, 11,  4,  5,
   12, 19, 26, 33, 40, 48, 41, 34,
   27, 20, 13,  6,  7, 14, 21, 28,
   35, 42, 49, 56, 57, 50, 43, 36,
   29, 22, 15, 23, 30, 37, 44, 51,
   58, 59, 52, 45, 38, 31, 39, 46,
   53, 60, 61, 54, 47, 55, 62, 63,
};

static const uint32_t h264_default_8x8_intra[16] = {
   0x060a0d10u, 0x0a0b1012u, 0x0d101217u, 0x10121719u,
   0x1217191bu, 0x17191b1du, 0x191b1d1fu, 0x1b1d1f21u,
   0x1217191bu, 0x17191b1du, 0x191b1d1fu, 0x1b1d1f21u,
   0x1d1f2124u, 0x1f212426u, 0x21242628u, 0x2426282au,
};
static const uint32_t h264_default_8x8_inter[16] = {
   0x090d0f11u, 0x0d0d1113u, 0x0f111315u, 0x11131516u,
   0x13151618u, 0x15161819u, 0x1618191bu, 0x18191b1cu,
   0x13151618u, 0x15161819u, 0x1618191bu, 0x18191b1cu,
   0x191b1c1eu, 0x1b1c1e20u, 0x1c1e2021u, 0x1e202123u,
};

static bool
h264_find_slice_data(const uint8_t *nal, uint32_t len, uint32_t header_len, uint32_t *out_off)
{
   if (header_len <= 1u) {
      if (len <= header_len)
         return false;
      *out_off = header_len;
      return true;
   }
   uint32_t pos = 2u, bytes_read = 2u;
   while (bytes_read < header_len && pos < len) {
      if (nal[pos - 2u] != 0x00u || nal[pos - 1u] != 0x00u || nal[pos] != 0x03u)
         bytes_read++;
      pos++;
   }
   if (pos >= len)
      return false;
   *out_off = pos;
   return true;
}

static bool
h264_scaling_is_flat(const AURORA_DXVA_PicParams_H264 *pic,
                     const AURORA_DXVA_Qmatrix_H264 *qm)
{
   if (!qm)
      return true;
   for (int i = 0; i < 6; ++i)
      for (int j = 0; j < 16; ++j)
         if (qm->bScalingLists4x4[i][j] != 16u)
            return false;
   if (pic->transform_8x8_mode_flag) {
      for (int i = 0; i < 2; ++i)
         for (int j = 0; j < 64; ++j)
            if (qm->bScalingLists8x8[i][j] != 16u)
               return false;
   }
   return true;
}

static void
h264_emit_scaling(struct avd_prog *pb, const AURORA_DXVA_PicParams_H264 *pic,
                  const AURORA_DXVA_Qmatrix_H264 *qm)
{
   if (!qm || h264_scaling_is_flat(pic, qm)) {
      pb_push(pb, 0u);
      return;
   }
   uint8_t r4[6][16];
   uint8_t r8[2][64];
   for (int i = 0; i < 6; ++i)
      for (int j = 0; j < 16; ++j)
         r4[i][h264_zz4[j]] = qm->bScalingLists4x4[i][j];
   for (int i = 0; i < 2; ++i)
      for (int j = 0; j < 64; ++j)
         r8[i][h264_zz8[j]] = qm->bScalingLists8x8[i][j];

   pb_push(pb, AVD_H264_SCL_DIMS);
   for (int i = 0; i < 6; ++i) {
      for (int j = 0; j < 16; j += 4) {
         pb_push(pb, ((uint32_t)r4[i][j + 0] << 24) |
                     ((uint32_t)r4[i][j + 1] << 16) |
                     ((uint32_t)r4[i][j + 2] << 8) |
                     ((uint32_t)r4[i][j + 3]));
      }
   }
   static const uint8_t sub8[16] = {
       0,  8, 16, 24,
       4, 12, 20, 28,
      32, 40, 48, 56,
      36, 44, 52, 60,
   };
   if (pic->transform_8x8_mode_flag) {
      for (int i = 0; i < 2; ++i) {
         for (int j = 0; j < 16; ++j) {
            uint8_t p = sub8[j];
            pb_push(pb, ((uint32_t)r8[i][p + 0] << 24) |
                        ((uint32_t)r8[i][p + 1] << 16) |
                        ((uint32_t)r8[i][p + 2] << 8) |
                        ((uint32_t)r8[i][p + 3]));
         }
      }
   } else {
      for (int i = 0; i < 16; ++i) pb_push(pb, h264_default_8x8_intra[i]);
      for (int i = 0; i < 16; ++i) pb_push(pb, h264_default_8x8_inter[i]);
   }
}

/* =========================================================================
 * RBSP Emulation-Prevention Bitreader (shared by H.264 short-slice & HEVC)
 * ========================================================================= */
struct hevc_br {
   const uint8_t *data;
   uint32_t len;
   uint32_t byte_pos; /* next raw byte index to load */
   uint32_t zeros;    /* consecutive 0x00 bytes seen in raw stream */
   uint8_t cur_byte;
   uint32_t bits_left;
   bool err;
};

static void
hevc_br_init(struct hevc_br *br, const uint8_t *data, uint32_t len)
{
   br->data = data;
   br->len = len;
   br->byte_pos = 0u;
   br->zeros = 0u;
   br->cur_byte = 0u;
   br->bits_left = 0u;
   br->err = false;
}

static bool
hevc_br_next_byte(struct hevc_br *br)
{
   while (br->byte_pos < br->len) {
      uint8_t b = br->data[br->byte_pos++];
      if (br->zeros >= 2u && b == 0x03u) {
         br->zeros = 0u;
         continue; /* skip emulation prevention byte */
      }
      br->zeros = (b == 0x00u) ? (br->zeros + 1u) : 0u;
      br->cur_byte = b;
      br->bits_left = 8u;
      return true;
   }
   br->err = true;
   br->cur_byte = 0u;
   br->bits_left = 0u;
   return false;
}

static uint32_t
hevc_br_u1(struct hevc_br *br)
{
   if (br->bits_left == 0u && !hevc_br_next_byte(br))
      return 0u;
   br->bits_left--;
   return (br->cur_byte >> br->bits_left) & 1u;
}

static uint32_t
hevc_br_u(struct hevc_br *br, uint32_t n)
{
   uint32_t v = 0u;
   while (n > 0u) {
      if (br->bits_left == 0u && !hevc_br_next_byte(br))
         return v;
      uint32_t take = MIN2(n, br->bits_left);
      br->bits_left -= take;
      v = (v << take) | ((br->cur_byte >> br->bits_left) & ((1u << take) - 1u));
      n -= take;
   }
   return v;
}

static void
hevc_br_skip(struct hevc_br *br, uint32_t n)
{
   while (n > 32u) {
      (void)hevc_br_u(br, 32u);
      n -= 32u;
   }
   if (n > 0u)
      (void)hevc_br_u(br, n);
}

static uint32_t
hevc_br_ue(struct hevc_br *br)
{
   uint32_t lz = 0u;
   while (!br->err && hevc_br_u1(br) == 0u) {
      lz++;
      if (lz > 31u) {
         br->err = true;
         return 0u;
      }
   }
   if (lz == 0u)
      return 0u;
   return ((1u << lz) - 1u) + hevc_br_u(br, lz);
}

static int32_t
hevc_br_se(struct hevc_br *br)
{
   uint32_t v = hevc_br_ue(br);
   return (v & 1u) ? (int32_t)((v + 1u) >> 1) : -(int32_t)(v >> 1);
}

static void
hevc_br_byte_align(struct hevc_br *br)
{
   (void)hevc_br_u1(br); /* alignment_bit_equal_to_one */
   if (br->bits_left > 0u)
      hevc_br_skip(br, br->bits_left);
}

/* Parse H.264 slice_header() (ISO/IEC 14496-10 7.3.3) from a short-format
 * DXVA_Slice_H264_Short entry (ConfigBitstreamRaw == 2, used by Chromium/Edge
 * D3D11VideoDecoder) into an equivalent DXVA_Slice_H264_Long record plus exact
 * coded-data byte/bit offsets inside the NAL unit. */
static void
h264_ref_list_insert(uint8_t list[32], uint32_t *len, uint32_t active,
                     uint32_t pos, uint8_t dpb_idx)
{
   uint32_t n = *len;
   if (n > 31u) n = 31u;
   if (pos > 31u) return;
   for (uint32_t k = n; k > pos; --k)
      list[k] = list[k - 1u];
   list[pos] = dpb_idx;
   n++;
   uint32_t out = pos + 1u;
   for (uint32_t k = pos + 1u; k < n && out < 32u; ++k) {
      if (list[k] != dpb_idx)
         list[out++] = list[k];
   }
   *len = MIN2(out, MAX2(active, pos + 1u));
}

static bool
h264_parse_short_slice(const AURORA_DXVA_PicParams_H264 *pic,
                       const uint8_t *bs_cpu, uint32_t bs_size,
                       const AURORA_DXVA_Slice_H264_Short *sh,
                       AURORA_DXVA_Slice_H264_Long *sl,
                       uint32_t *data_off_out, uint32_t *bit_off_out)
{
   memset(sl, 0, sizeof(*sl));
   memset(sl->RefPicList, 0xff, sizeof(sl->RefPicList));
   sl->BSNALunitDataLocation = sh->BSNALunitDataLocation;
   sl->SliceBytesInBuffer = sh->SliceBytesInBuffer;
   sl->wBadSliceChopping = sh->wBadSliceChopping;

   if (sh->BSNALunitDataLocation >= bs_size ||
       sh->SliceBytesInBuffer == 0u ||
       sh->BSNALunitDataLocation + sh->SliceBytesInBuffer > bs_size)
      return false;

   const uint8_t *raw = bs_cpu + sh->BSNALunitDataLocation;
   uint32_t raw_len = sh->SliceBytesInBuffer;
   uint32_t sc_len = 0u;
   if (raw_len >= 4u && raw[0] == 0u && raw[1] == 0u && raw[2] == 0u && raw[3] == 1u)
      sc_len = 4u;
   else if (raw_len >= 3u && raw[0] == 0u && raw[1] == 0u && raw[2] == 1u)
      sc_len = 3u;
   if (raw_len <= sc_len + 1u)
      return false;

   const uint8_t *nal = raw + sc_len;
   uint32_t nal_len = raw_len - sc_len;
   uint8_t nal_ref_idc = (nal[0] >> 5) & 3u;
   uint8_t nal_unit_type = nal[0] & 0x1fu;

   struct hevc_br br;
   hevc_br_init(&br, nal + 1u, nal_len - 1u);

   sl->first_mb_in_slice = (USHORT)hevc_br_ue(&br);
   uint32_t raw_st = hevc_br_ue(&br);
   sl->slice_type = (UCHAR)raw_st;
   uint8_t st = (uint8_t)(raw_st % 5u);
   if (st > 2u || br.err)
      return false;
   (void)hevc_br_ue(&br); /* pic_parameter_set_id */
   if (pic->residual_colour_transform_flag)
      (void)hevc_br_u(&br, 2u); /* colour_plane_id */

   uint32_t fn_bits = (uint32_t)pic->log2_max_frame_num_minus4 + 4u;
   uint32_t max_fn = 1u << fn_bits;
   (void)hevc_br_u(&br, fn_bits); /* frame_num */

   if (!pic->frame_mbs_only_flag) {
      if (hevc_br_u1(&br))
         (void)hevc_br_u1(&br);
   }
   if (nal_unit_type == 5u)
      (void)hevc_br_ue(&br); /* idr_pic_id */

   if (pic->pic_order_cnt_type == 0u) {
      (void)hevc_br_u(&br, (uint32_t)pic->log2_max_pic_order_cnt_lsb_minus4 + 4u);
      if (pic->pic_order_present_flag && !pic->field_pic_flag)
         (void)hevc_br_se(&br);
   } else if (pic->pic_order_cnt_type == 1u && !pic->delta_pic_order_always_zero_flag) {
      (void)hevc_br_se(&br);
      if (pic->pic_order_present_flag && !pic->field_pic_flag)
         (void)hevc_br_se(&br);
   }
   if (pic->redundant_pic_cnt_present_flag)
      sl->redundant_pic_cnt = (UCHAR)hevc_br_ue(&br);

   if (st == 1u)
      sl->direct_spatial_mv_pred_flag = (UCHAR)hevc_br_u1(&br);

   sl->num_ref_idx_l0_active_minus1 = 0u;
   sl->num_ref_idx_l1_active_minus1 = 0u;
   if (st == 0u || st == 1u) {
      sl->num_ref_idx_l0_active_minus1 = pic->num_ref_idx_l0_active_minus1;
      if (st == 1u)
         sl->num_ref_idx_l1_active_minus1 = pic->num_ref_idx_l1_active_minus1;
      if (hevc_br_u1(&br)) { /* num_ref_idx_active_override_flag */
         uint32_t v0 = hevc_br_ue(&br);
         if (v0 >= 16u)
            return false;
         sl->num_ref_idx_l0_active_minus1 = (UCHAR)v0;
         if (st == 1u) {
            uint32_t v1 = hevc_br_ue(&br);
            if (v1 >= 16u)
               return false;
            sl->num_ref_idx_l1_active_minus1 = (UCHAR)v1;
         }
      }
      if (sl->num_ref_idx_l0_active_minus1 >= 16u ||
          (st == 1u && sl->num_ref_idx_l1_active_minus1 >= 16u))
         return false;

      /* Build default reference picture lists L0 / L1 (8.2.4.2). */
      uint8_t st_refs[16], lt_refs[16];
      uint32_t n_st = 0u, n_lt = 0u;
      int32_t pic_num[16], poc_val[16];
      for (uint32_t i = 0; i < 16u; ++i) {
         bool used = ((pic->UsedForReferenceFlags >> (2u * i)) & 3u) != 0u;
         bool non_ex = ((pic->NonExistingFrameFlags >> i) & 1u) != 0u;
         if (pic->RefFrameList[i].bPicEntry == 0xffu || !used || non_ex)
            continue;
         if (pic->RefFrameList[i].AssociatedFlag) {
            lt_refs[n_lt++] = (uint8_t)i;
         } else {
            uint32_t fn = pic->FrameNumList[i];
            pic_num[i] = (fn > pic->frame_num) ? ((int32_t)fn - (int32_t)max_fn) : (int32_t)fn;
            poc_val[i] = MIN2(pic->FieldOrderCntList[i][0], pic->FieldOrderCntList[i][1]);
            st_refs[n_st++] = (uint8_t)i;
         }
      }
      /* Sort long-term ascending by LongTermPicNum (FrameNumList[i]). */
      for (uint32_t a = 0; a < n_lt; ++a)
         for (uint32_t b = a + 1u; b < n_lt; ++b)
            if (pic->FrameNumList[lt_refs[b]] < pic->FrameNumList[lt_refs[a]]) {
               uint8_t t = lt_refs[a]; lt_refs[a] = lt_refs[b]; lt_refs[b] = t;
            }

      uint8_t l0[32], l1[32];
      uint32_t l0_n = 0u, l1_n = 0u;
      memset(l0, 0xff, sizeof(l0));
      memset(l1, 0xff, sizeof(l1));

      if (st == 0u) {
         /* P-slice L0: short-term descending PicNum, then long-term ascending. */
         for (uint32_t a = 0; a < n_st; ++a)
            for (uint32_t b = a + 1u; b < n_st; ++b)
               if (pic_num[st_refs[b]] > pic_num[st_refs[a]]) {
                  uint8_t t = st_refs[a]; st_refs[a] = st_refs[b]; st_refs[b] = t;
               }
         for (uint32_t i = 0; i < n_st && l0_n < 32u; ++i) l0[l0_n++] = st_refs[i];
         for (uint32_t i = 0; i < n_lt && l0_n < 32u; ++i) l0[l0_n++] = lt_refs[i];
      } else {
         /* B-slice L0/L1: split short-term by cur_poc (8.2.4.2.3). */
         int32_t cur_poc = MIN2(pic->CurrFieldOrderCnt[0], pic->CurrFieldOrderCnt[1]);
         uint8_t lt_cur[16], ge_cur[16];
         uint32_t n_ltc = 0u, n_gec = 0u;
         for (uint32_t i = 0; i < n_st; ++i) {
            if (poc_val[st_refs[i]] < cur_poc) lt_cur[n_ltc++] = st_refs[i];
            else ge_cur[n_gec++] = st_refs[i];
         }
         /* lt_cur: descending POC; ge_cur: ascending POC. */
         for (uint32_t a = 0; a < n_ltc; ++a)
            for (uint32_t b = a + 1u; b < n_ltc; ++b)
               if (poc_val[lt_cur[b]] > poc_val[lt_cur[a]]) {
                  uint8_t t = lt_cur[a]; lt_cur[a] = lt_cur[b]; lt_cur[b] = t;
               }
         for (uint32_t a = 0; a < n_gec; ++a)
            for (uint32_t b = a + 1u; b < n_gec; ++b)
               if (poc_val[ge_cur[b]] < poc_val[ge_cur[a]]) {
                  uint8_t t = ge_cur[a]; ge_cur[a] = ge_cur[b]; ge_cur[b] = t;
               }
         for (uint32_t i = 0; i < n_ltc && l0_n < 32u; ++i) l0[l0_n++] = lt_cur[i];
         for (uint32_t i = 0; i < n_gec && l0_n < 32u; ++i) l0[l0_n++] = ge_cur[i];
         for (uint32_t i = 0; i < n_lt && l0_n < 32u; ++i)  l0[l0_n++] = lt_refs[i];

         for (uint32_t i = 0; i < n_gec && l1_n < 32u; ++i) l1[l1_n++] = ge_cur[i];
         for (uint32_t i = 0; i < n_ltc && l1_n < 32u; ++i) l1[l1_n++] = lt_cur[i];
         for (uint32_t i = 0; i < n_lt && l1_n < 32u; ++i)  l1[l1_n++] = lt_refs[i];

         if (l1_n > 1u && l0_n == l1_n && memcmp(l0, l1, l1_n) == 0) {
            uint8_t t = l1[0]; l1[0] = l1[1]; l1[1] = t;
         }
      }

      /* Parse ref_pic_list_modification() (7.3.3.1). */
      for (uint32_t list = 0; list < (st == 1u ? 2u : 1u); ++list) {
         uint8_t *lst = (list == 0u) ? l0 : l1;
         uint32_t *lst_n = (list == 0u) ? &l0_n : &l1_n;
         uint32_t active = (list == 0u)
            ? ((uint32_t)sl->num_ref_idx_l0_active_minus1 + 1u)
            : ((uint32_t)sl->num_ref_idx_l1_active_minus1 + 1u);
         if (hevc_br_u1(&br)) { /* ref_pic_list_modification_flag_lX */
            int32_t pred = (int32_t)pic->frame_num;
            uint32_t ref_idx = 0u;
            while (!br.err) {
               uint32_t idc = hevc_br_ue(&br);
               if (idc == 3u)
                  break;
               if (idc == 0u || idc == 1u) {
                  int32_t diff = (int32_t)hevc_br_ue(&br) + 1;
                  int32_t no_wrap = (idc == 0u)
                     ? ((pred - diff < 0) ? (pred - diff + (int32_t)max_fn) : (pred - diff))
                     : ((pred + diff >= (int32_t)max_fn) ? (pred + diff - (int32_t)max_fn) : (pred + diff));
                  pred = no_wrap;
                  uint8_t found = 0xffu;
                  for (uint32_t i = 0; i < n_st; ++i) {
                     if (pic->FrameNumList[st_refs[i]] == (uint16_t)no_wrap) {
                        found = st_refs[i];
                        break;
                     }
                  }
                  if (found != 0xffu)
                     h264_ref_list_insert(lst, lst_n, active, ref_idx++, found);
               } else if (idc == 2u) {
                  uint32_t lt_num = hevc_br_ue(&br);
                  uint8_t found = 0xffu;
                  for (uint32_t i = 0; i < n_lt; ++i) {
                     if (pic->FrameNumList[lt_refs[i]] == (uint16_t)lt_num) {
                        found = lt_refs[i];
                        break;
                     }
                  }
                  if (found != 0xffu)
                     h264_ref_list_insert(lst, lst_n, active, ref_idx++, found);
               } else {
                  return false;
               }
            }
         }
      }

      for (uint32_t i = 0; i < l0_n && i < 32u; ++i) {
         sl->RefPicList[0][i].Index7Bits = l0[i];
         sl->RefPicList[0][i].AssociatedFlag = 0u;
      }
      for (uint32_t i = 0; i < l1_n && i < 32u; ++i) {
         sl->RefPicList[1][i].Index7Bits = l1[i];
         sl->RefPicList[1][i].AssociatedFlag = 0u;
      }
   }

   /* pred_weight_table() (7.3.3.2). */
   if ((pic->weighted_pred_flag && st == 0u) ||
       (pic->weighted_bipred_idc == 1u && st == 1u)) {
      sl->luma_log2_weight_denom = (UCHAR)hevc_br_ue(&br);
      if (pic->chroma_format_idc != 0u)
         sl->chroma_log2_weight_denom = (UCHAR)hevc_br_ue(&br);
      SHORT def_l = (SHORT)(1 << (sl->luma_log2_weight_denom & 7u));
      SHORT def_c = (SHORT)(1 << (sl->chroma_log2_weight_denom & 7u));
      for (uint32_t list = 0; list < (st == 1u ? 2u : 1u); ++list) {
         uint32_t nref = (list == 0u)
            ? ((uint32_t)sl->num_ref_idx_l0_active_minus1 + 1u)
            : ((uint32_t)sl->num_ref_idx_l1_active_minus1 + 1u);
         for (uint32_t i = 0; i < nref; ++i) {
            if (i < 32u) {
               sl->Weights[list][i][0][0] = def_l; sl->Weights[list][i][0][1] = 0;
               sl->Weights[list][i][1][0] = def_c; sl->Weights[list][i][1][1] = 0;
               sl->Weights[list][i][2][0] = def_c; sl->Weights[list][i][2][1] = 0;
            }
            if (hevc_br_u1(&br)) {
               SHORT lw = (SHORT)hevc_br_se(&br);
               SHORT lo = (SHORT)hevc_br_se(&br);
               if (i < 32u) {
                  sl->Weights[list][i][0][0] = lw;
                  sl->Weights[list][i][0][1] = lo;
               }
            }
            if (pic->chroma_format_idc != 0u && hevc_br_u1(&br)) {
               for (uint32_t c = 1u; c <= 2u; ++c) {
                  SHORT cw = (SHORT)hevc_br_se(&br);
                  SHORT co = (SHORT)hevc_br_se(&br);
                  if (i < 32u) {
                     sl->Weights[list][i][c][0] = cw;
                     sl->Weights[list][i][c][1] = co;
                  }
               }
            }
         }
      }
   }

   /* dec_ref_pic_marking() (7.3.3.3). */
   if (nal_ref_idc != 0u) {
      if (nal_unit_type == 5u) {
         (void)hevc_br_u1(&br); /* no_output_of_prior_pics_flag */
         (void)hevc_br_u1(&br); /* long_term_reference_flag */
      } else if (hevc_br_u1(&br)) { /* adaptive_ref_pic_marking_mode_flag */
         while (!br.err) {
            uint32_t op = hevc_br_ue(&br);
            if (op == 0u)
               break;
            if (op == 1u || op == 3u)
               (void)hevc_br_ue(&br);
            if (op == 2u)
               (void)hevc_br_ue(&br);
            if (op == 3u || op == 6u)
               (void)hevc_br_ue(&br);
            if (op == 4u)
               (void)hevc_br_ue(&br);
         }
      }
   }

   if (pic->entropy_coding_mode_flag && st != 2u)
      sl->cabac_init_idc = (UCHAR)hevc_br_ue(&br);

   sl->slice_qp_delta = (CHAR)hevc_br_se(&br);

   if (pic->deblocking_filter_control_present_flag) {
      sl->disable_deblocking_filter_idc = (UCHAR)hevc_br_ue(&br);
      if (sl->disable_deblocking_filter_idc != 1u) {
         sl->slice_alpha_c0_offset_div2 = (CHAR)hevc_br_se(&br);
         sl->slice_beta_offset_div2 = (CHAR)hevc_br_se(&br);
      }
   }

   if (br.err)
      return false;

   if (pic->entropy_coding_mode_flag) {
      /* CABAC: skip remaining cabac_alignment_one_bit(s) to next byte. */
      if (br.bits_left > 0u)
         hevc_br_skip(&br, br.bits_left);
      if (br.zeros >= 2u && br.byte_pos < br.len && br.data[br.byte_pos] == 0x03u)
         br.byte_pos++;
      *data_off_out = 1u + br.byte_pos;
      *bit_off_out = 0u;
   } else {
      if (br.bits_left == 0u) {
         if (br.zeros >= 2u && br.byte_pos < br.len && br.data[br.byte_pos] == 0x03u)
            br.byte_pos++;
         *data_off_out = 1u + br.byte_pos;
         *bit_off_out = 0u;
      } else {
         *data_off_out = br.byte_pos; /* 1 + (br.byte_pos - 1) */
         *bit_off_out = 8u - br.bits_left;
      }
   }
   return *data_off_out <= nal_len;
}

static HRESULT
avd_decode_h264_frame(struct aurora_device *dev, struct aurora_video_decoder *dec)
{
   if (dec->pic_size < sizeof(AURORA_DXVA_PicParams_H264) ||
       dec->bs_size == 0u || !dec->cur_view)
      return E_INVALIDARG;

   const AURORA_DXVA_PicParams_H264 *pic = (const AURORA_DXVA_PicParams_H264 *)dec->pic_buf;
   const AURORA_DXVA_Qmatrix_H264 *qm =
      (dec->qm_size >= sizeof(AURORA_DXVA_Qmatrix_H264))
         ? (const AURORA_DXVA_Qmatrix_H264 *)dec->qm_buf : NULL;

   if (!pic->frame_mbs_only_flag || pic->field_pic_flag || pic->MbaffFrameFlag ||
       pic->chroma_format_idc != 1u || pic->bit_depth_luma_minus8 != 0u ||
       pic->num_slice_groups_minus1 != 0u)
      return E_NOTIMPL;

   const bool short_slices = (dec->config_bitstream_raw == 2u);
   const AURORA_DXVA_Slice_H264_Long *slices = NULL;
   AURORA_DXVA_Slice_H264_Long *parsed_slices = NULL;
   uint32_t *parsed_data_off = NULL;
   uint32_t *parsed_bit_off = NULL;
   uint32_t num_slices = 0u;
   HRESULT hr = S_OK;

   if (short_slices) {
      if (dec->slc_size < sizeof(AURORA_DXVA_Slice_H264_Short))
         return E_INVALIDARG;
      num_slices = dec->slc_size / (uint32_t)sizeof(AURORA_DXVA_Slice_H264_Short);
      if (num_slices == 0u || num_slices > AVD_MAX_PP_KICKS)
         return E_INVALIDARG;
      parsed_slices = (AURORA_DXVA_Slice_H264_Long *)calloc(num_slices, sizeof(*parsed_slices));
      parsed_data_off = (uint32_t *)calloc(num_slices, sizeof(uint32_t));
      parsed_bit_off = (uint32_t *)calloc(num_slices, sizeof(uint32_t));
      if (!parsed_slices || !parsed_data_off || !parsed_bit_off) {
         hr = E_OUTOFMEMORY;
         goto out;
      }
      const AURORA_DXVA_Slice_H264_Short *sh =
         (const AURORA_DXVA_Slice_H264_Short *)dec->slc_buf;
      for (uint32_t s = 0; s < num_slices; ++s) {
         if (!h264_parse_short_slice(pic, dec->bs_dma.cpu, dec->bs_size,
                                     &sh[s], &parsed_slices[s],
                                     &parsed_data_off[s], &parsed_bit_off[s])) {
            aurora_log_err("AVD H.264 short-slice parse failed s=%u/%u loc=%u bytes=%u bs=%u",
                           s, num_slices, sh[s].BSNALunitDataLocation,
                           sh[s].SliceBytesInBuffer, dec->bs_size);
            hr = E_INVALIDARG;
            goto out;
         }
      }
      slices = parsed_slices;
   } else {
      if (dec->slc_size < sizeof(AURORA_DXVA_Slice_H264_Long))
         return E_INVALIDARG;
      slices = (const AURORA_DXVA_Slice_H264_Long *)dec->slc_buf;
      num_slices = dec->slc_size / (uint32_t)sizeof(AURORA_DXVA_Slice_H264_Long);
      if (num_slices == 0u || num_slices > AVD_MAX_PP_KICKS)
         return E_INVALIDARG;
   }

   uint32_t mb_w = (uint32_t)pic->wFrameWidthInMbsMinus1 + 1u;
   uint32_t mb_h = (uint32_t)pic->wFrameHeightInMbsMinus1 + 1u;
   uint32_t w = mb_w * 16u;
   uint32_t h = mb_h * 16u;
   uint32_t total_mbs = mb_w * mb_h;

   /* Build compact valid DPB slot map (matching Linux avd-h264.c stream_refs)
    * and DPB eviction keep_mask before any DMA allocation. */
   uint32_t curr_idx = pic->CurrPic.Index7Bits;
   uint64_t keep_mask[2] = { 0u, 0u };
   avd_keep_mask_set(keep_mask, curr_idx);

   uint8_t dpb_to_slot[16];
   uint8_t valid_dpb[16];
   uint32_t num_valid = 0u;
   for (uint32_t i = 0; i < 16u; ++i) {
      dpb_to_slot[i] = 0u;
      bool used = ((pic->UsedForReferenceFlags >> (2u * i)) & 3u) != 0u;
      bool non_existing = ((pic->NonExistingFrameFlags >> i) & 1u) != 0u;
      if (pic->RefFrameList[i].bPicEntry != 0xffu && used && !non_existing) {
         dpb_to_slot[i] = (uint8_t)num_valid;
         valid_dpb[num_valid++] = (uint8_t)i;
         uint32_t rsi = pic->RefFrameList[i].Index7Bits;
         avd_keep_mask_set(keep_mask, rsi);
         if (rsi < AVD_MAX_SURFACES && dec->surfaces[rsi].valid)
            dec->surfaces[rsi].last_used_seq = ++dec->surface_lru_seq;
      }
   }

   bool all_intra = true;
   for (uint32_t s = 0; s < num_slices; ++s) {
      uint8_t st = slices[s].slice_type % 5u;
      if (st > 2u) {
         hr = E_NOTIMPL;
         goto out;
      }
      if (slices[s].first_mb_in_slice >= total_mbs) {
         hr = E_INVALIDARG;
         goto out;
      }
      if ((st == 0u || st == 1u) && slices[s].num_ref_idx_l0_active_minus1 >= 16u) {
         hr = E_INVALIDARG;
         goto out;
      }
      if (st == 1u && slices[s].num_ref_idx_l1_active_minus1 >= 16u) {
         hr = E_INVALIDARG;
         goto out;
      }
      if (st != 2u)
         all_intra = false;
   }
   if (!all_intra && num_valid == 0u) {
      hr = E_INVALIDARG;
      goto out;
   }
   bool intra_header = all_intra && ((pic->IntraPicFlag != 0u) || (num_valid == 0u));

   struct aurora_avd_surface_slot *dst =
      avd_get_or_alloc_surface(dec, curr_idx, w, h, 8u, false, keep_mask);
   if (!dst) {
      hr = E_OUTOFMEMORY;
      goto out;
   }
   dst->h264_is_intra = all_intra;
   dst->h264_nonref = false;

   /* Scratch regions for H.264 (16 KiB-aligned matching Apple Silicon PAGE_SIZE;
    * T8142 H264_MV_128 doubles per-MB metadata stride so generous sizing avoids
    * any cross-region clobber between lf_above_info and mv_above_info). */
   uint32_t sz_pipe   = avd_align_up(0x200u, 16384u);
   uint32_t sz_above  = avd_align_up(mb_w * 64u, 16384u);
   uint32_t sz_ip     = avd_align_up(8u * 8u * mb_w, 16384u);
   uint32_t sz_lf     = avd_align_up(8u * 32u * mb_w, 16384u);
   uint32_t sz_lf_inf = avd_align_up(128u * mb_w, 16384u);
   uint32_t sz_mv_inf = avd_align_up(128u * mb_w, 16384u);
   uint64_t off_pipe   = 0u;
   uint64_t off_above  = off_pipe + sz_pipe;
   uint64_t off_ip     = off_above + sz_above;
   uint64_t off_lf     = off_ip + sz_ip;
   uint64_t off_lf_inf = off_lf + sz_lf;
   uint64_t off_mv_inf = off_lf_inf + sz_lf_inf;
   /* The decoder accepts progressive pictures only. Submission and the
    * upload below finish synchronously, so every slot can use the same
    * NV12 planes after the scratch regions. Never retain this mapping. */
   uint64_t off_y = avd_align_up64(off_mv_inf + sz_mv_inf, 16384u);
   uint64_t off_uv = off_y + dst->uv_off;
   uint64_t scratch_total = avd_align_up64(off_uv + dst->uv_off / 2u, 16384u);
   if (!avd_ensure_scratch_dma(dec, scratch_total, keep_mask)) {
      hr = E_OUTOFMEMORY;
      goto out;
   }

   struct avd_prog pb = {
      .words = dec->submit_in->Words,
      .cap = dec->submit_in_max_words,
      .n = 0u,
      .overflow = false,
   };

   /* Leading AVD_OP_EXEC (revision-appropriate START flag | FIFO 0). */
   pb_push(&pb, AVD_OP_EXEC | agx_d3dkmt_avd_exec_start_flag(dec->caps.HwVersion));

   /* Picture header segment. */
   pb_push(&pb, AVD_OP_HDR | AVD_OP_HDR_DECOMP |
                (intra_header ? AVD_OP_HDR_INTRA : 0u) |
                AVD_OP_HDR_CONST | AVD_OP_HDR_PIPE_STATE);
   pb_push(&pb, (AURORA_AVD_CODEC_H264 << 24));
   pb_push(&pb, ((h - 1u) << 16) | (w - 1u));
   pb_push(&pb, 0u);
   pb_push(&pb, (((h - 1u) >> 3) << 16) | ((w - 1u) >> 3));
   pb_push(&pb, ((uint32_t)(pic->chroma_format_idc & 7u) << 24) |
                ((uint32_t)(pic->bit_depth_chroma_minus8 & 0x1fu) << 19) |
                ((uint32_t)(pic->bit_depth_luma_minus8 & 0xfu) << 15) |
                (1u << 13) | (1u << 11) |
                ((pic->transform_8x8_mode_flag ? 1u : 0u) << 7) |
                (pic->direct_8x8_inference_flag ? 1u : 0u));
   pb_push(&pb, ((pic->entropy_coding_mode_flag ? 1u : 0u) << 20) |
                ((!intra_header ? 1u : 0u) << 21) |
                ((pic->constrained_intra_pred_flag ? 1u : 0u) << 19));
   pb_push(&pb, (((uint32_t)(int32_t)pic->chroma_qp_index_offset & 0x1fu) << 5) |
                ((uint32_t)(int32_t)pic->second_chroma_qp_index_offset & 0x1fu));
   pb_push(&pb, AVD_HDR_FEAT_H26X | AVD_HDR_FEAT_COMMON | AVD_HDR_FEAT_H264 |
                AVD_HDR_FEAT_PIPE_EN);
   pb_push(&pb, 0u);
   pb_push(&pb, 0u);
   pb_pusha(&pb, dec->scratch_dma.iova + off_above);
   pb_push(&pb, 0u);
   pb_push(&pb, 0u);
   pb_pusha(&pb, dec->scratch_dma.iova + off_pipe);
   pb_pusha(&pb, dec->scratch_dma.iova + off_ip);
   pb_pusha(&pb, dec->scratch_dma.iova + off_lf);
   pb_pusha(&pb, dec->scratch_dma.iova + off_lf_inf);
   pb_push(&pb, 0u);
   pb_push_comp(&pb, dst->dma.iova + dst->comp_off, dst->comp.offsets);
   pb_pusha(&pb, dec->scratch_dma.iova + off_y);
   pb_push(&pb, dst->bpl);
   pb_pusha(&pb, dec->scratch_dma.iova + off_uv);
   pb_push(&pb, dst->bpl);
   pb_push(&pb, 0u);
   pb_push(&pb, ((h - 1u) << 16) | (w - 1u));

   if (!intra_header) {
      int32_t cur_poc = MIN2(pic->CurrFieldOrderCnt[0], pic->CurrFieldOrderCnt[1]);
      pb_push(&pb, 0u);
      pb_pusha(&pb, dec->scratch_dma.iova + off_mv_inf);
      pb_pusha(&pb, dst->dma.iova + dst->mv_off);
      pb_push(&pb, 0u);
      pb_push(&pb, 0u);
      pb_push(&pb, 0u);
      pb_push(&pb, 0u);
      for (uint32_t k = 0; k < num_valid; ++k) {
         uint32_t i = valid_dpb[k];
         uint32_t ref_surf_idx = pic->RefFrameList[i].Index7Bits;
         struct aurora_avd_surface_slot *ref =
            (ref_surf_idx < AVD_MAX_SURFACES && dec->surfaces[ref_surf_idx].valid)
               ? &dec->surfaces[ref_surf_idx] : dst;
         int32_t ref_poc = MIN2(pic->FieldOrderCntList[i][0], pic->FieldOrderCntList[i][1]);
         int32_t delta_poc = cur_poc - ref_poc;
         uint32_t is_lt = pic->RefFrameList[i].AssociatedFlag ? 1u : 0u;
         pb_push(&pb, (((num_valid - 1u) & 0xfu) << 28) |
                      AVD_REF_FLAG_CONST |
                      (is_lt ? AVD_REF_FLAG_LONG : 0u) |
                      ((uint32_t)delta_poc & 0x1ffffu));
         pb_push_comp(&pb, ref->dma.iova + ref->comp_off, ref->comp.offsets);
      }
   }

   /* Scaling matrix (emits 0 if flat or absent). */
   h264_emit_scaling(&pb, pic, qm);

   /* Slice segments. */
   const uint8_t *bs_cpu = dec->bs_dma.cpu;
   bool cabac = pic->entropy_coding_mode_flag != 0u;

   for (uint32_t s = 0; s < num_slices; ++s) {
      const AURORA_DXVA_Slice_H264_Long *sl = &slices[s];
      uint8_t st = sl->slice_type % 5u; /* 0=P, 1=B, 2=I */
      if (st > 2u) {
         hr = E_NOTIMPL;
         goto out;
      }
      if (sl->BSNALunitDataLocation >= dec->bs_size ||
          sl->SliceBytesInBuffer == 0u ||
          sl->BSNALunitDataLocation + sl->SliceBytesInBuffer > dec->bs_size) {
         hr = E_INVALIDARG;
         goto out;
      }

      const uint8_t *raw = bs_cpu + sl->BSNALunitDataLocation;
      uint32_t raw_len = sl->SliceBytesInBuffer;
      uint32_t sc_len = 0u;
      if (raw_len >= 4u && raw[0] == 0u && raw[1] == 0u && raw[2] == 0u && raw[3] == 1u)
         sc_len = 4u;
      else if (raw_len >= 3u && raw[0] == 0u && raw[1] == 0u && raw[2] == 1u)
         sc_len = 3u;

      const uint8_t *nal = raw + sc_len;
      uint32_t nal_len = raw_len - sc_len;
      uint32_t data_off = 0u;
      uint32_t bit_off = 0u;
      if (short_slices) {
         data_off = parsed_data_off[s];
         bit_off = parsed_bit_off[s];
      } else {
         uint32_t hdr_bits = (uint32_t)sl->BitOffsetToSliceData + 8u;
         uint32_t hdr_bytes = (hdr_bits + (cabac ? 7u : 0u)) / 8u;
         if (!h264_find_slice_data(nal, nal_len, hdr_bytes, &data_off)) {
            hr = E_INVALIDARG;
            goto out;
         }
         bit_off = cabac ? 0u : (hdr_bits & 7u);
      }

      uint64_t slc_iova = dec->bs_dma.iova + sl->BSNALunitDataLocation + sc_len + data_off;
      uint32_t slc_len = nal_len - data_off;

      pb_push(&pb, AVD_OP_CODED_DATA |
                   ((bit_off & 0xfu) << 15) |
                   ((uint32_t)(slc_iova >> 32) & 0x1fffu));
      pb_push(&pb, (uint32_t)(slc_iova & 0xffffffffu));
      pb_push(&pb, slc_len);

      uint32_t mb_x = sl->first_mb_in_slice % mb_w;
      uint32_t mb_y = sl->first_mb_in_slice / mb_w;
      pb_push(&pb, AVD_OP_SL_LOC | ((mb_y & 0xfffu) << 12) | (mb_x & 0xfffu));

      int32_t qp = 26 + (int32_t)pic->pic_init_qp_minus26 + (int32_t)sl->slice_qp_delta;
      pb_push(&pb, AVD_OP_QP | (((uint32_t)qp & 0xffu) << 10));

      pb_push(&pb, AVD_OP_DBLK |
                   ((sl->disable_deblocking_filter_idc == 0u ? 1u : 0u) << 17) |
                   ((sl->disable_deblocking_filter_idc != 1u ? 1u : 0u) << 16) |
                   (((uint32_t)(int32_t)sl->slice_beta_offset_div2 & 0xfu) << 12) |
                   (((uint32_t)(int32_t)sl->slice_alpha_c0_offset_div2 & 0xfu) << 8));

      if (st == 0u || st == 1u) {
         uint32_t n0 = (uint32_t)sl->num_ref_idx_l0_active_minus1 + 1u;
         if (n0 > 32u) n0 = 32u;
         for (uint32_t i = 0; i < n0; ++i) {
            uint8_t dpb_i = sl->RefPicList[0][i].Index7Bits;
            uint8_t slot_i = (dpb_i < 16u) ? dpb_to_slot[dpb_i] : 0u;
            pb_push(&pb, AVD_OP_REF | (0u << 8) | ((i & 0xfu) << 4) | (slot_i & 0xfu));
         }
         if (st == 1u) {
            uint32_t n1 = (uint32_t)sl->num_ref_idx_l1_active_minus1 + 1u;
            if (n1 > 32u) n1 = 32u;
            for (uint32_t i = 0; i < n1; ++i) {
               uint8_t dpb_i = sl->RefPicList[1][i].Index7Bits;
               uint8_t slot_i = (dpb_i < 16u) ? dpb_to_slot[dpb_i] : 0u;
               pb_push(&pb, AVD_OP_REF | (1u << 8) | ((i & 0xfu) << 4) | (slot_i & 0xfu));
            }
         }

         bool pred_req = (pic->weighted_pred_flag && st == 0u) ||
                         (pic->weighted_bipred_idc == 1u && st == 1u);
         bool def_w = (pic->weighted_bipred_idc == 2u) && !pred_req;
         pb_push(&pb, AVD_OP_WEIGHTS_HDR |
                      ((def_w ? 1u : 0u) << 7) |
                      ((pred_req ? 1u : 0u) << 6) |
                      (def_w ? ((5u << 3) | 5u)
                             : (((sl->luma_log2_weight_denom & 7u) << 3) |
                                (sl->chroma_log2_weight_denom & 7u))));
         if (pred_req) {
            int32_t l_den = 1 << (sl->luma_log2_weight_denom & 7u);
            int32_t c_den = 1 << (sl->chroma_log2_weight_denom & 7u);
            for (uint32_t y = 0; y < 2u; ++y) {
               if (y == 1u && st != 1u)
                  break;
               uint32_t to = (y == 0u) ? (uint32_t)sl->num_ref_idx_l0_active_minus1
                                       : (uint32_t)sl->num_ref_idx_l1_active_minus1;
               if (to >= 32u) to = 31u;
               for (uint32_t i = 0; i <= to; ++i) {
                  int32_t lw = sl->Weights[y][i][0][0];
                  int32_t lo = sl->Weights[y][i][0][1];
                  if (lw != l_den || lo != 0) {
                     pb_push(&pb, AVD_OP_WEIGHTS | (1u << 14) | (y << 13) |
                                  ((i & 0xfu) << 9) | ((uint32_t)lw & 0x1ffu));
                     pb_push(&pb, AVD_OP_OFFSETS | ((uint32_t)lo & 0xffffu));
                  }
                  int32_t cbw = sl->Weights[y][i][1][0], cbo = sl->Weights[y][i][1][1];
                  int32_t crw = sl->Weights[y][i][2][0], cro = sl->Weights[y][i][2][1];
                  if (cbw != c_den || cbo != 0 || crw != c_den || cro != 0) {
                     pb_push(&pb, AVD_OP_WEIGHTS | (2u << 14) | (y << 13) |
                                  ((i & 0xfu) << 9) | ((uint32_t)cbw & 0x1ffu));
                     pb_push(&pb, AVD_OP_OFFSETS | ((uint32_t)cbo & 0xffffu));
                     pb_push(&pb, AVD_OP_WEIGHTS | (3u << 14) | (y << 13) |
                                  ((i & 0xfu) << 9) | ((uint32_t)crw & 0x1ffu));
                     pb_push(&pb, AVD_OP_OFFSETS | ((uint32_t)cro & 0xffffu));
                  }
               }
            }
         }
      }

      pb_push(&pb, AVD_OP_SL_DIM_START);
      pb_push(&pb, (((mb_h - 1u) & 0xfffu) << 12) | ((mb_w - 1u) & 0xfffu));

      struct aurora_avd_surface_slot *mv_ref = NULL;
      bool b_col_has_mv = false;
      bool b_col_is_intra = false;
      if (st == 1u) {
         uint8_t dpb_i = sl->RefPicList[1][0].Index7Bits;
         if (dpb_i < 16u && pic->RefFrameList[dpb_i].bPicEntry != 0xffu) {
            uint8_t si = pic->RefFrameList[dpb_i].Index7Bits;
            if (si < AVD_MAX_SURFACES && dec->surfaces[si].valid)
               mv_ref = &dec->surfaces[si];
         }
         if (mv_ref && !mv_ref->h264_is_intra)
            b_col_has_mv = true;
         else
            b_col_is_intra = true;
      }

      uint32_t n0_m1 = (st == 0u || st == 1u) ? ((uint32_t)sl->num_ref_idx_l0_active_minus1 & 0xfu) : 0u;
      uint32_t n1_m1 = (st == 1u) ? ((uint32_t)sl->num_ref_idx_l1_active_minus1 & 0xfu) : 0u;
      uint32_t cabac_idc = (cabac && st != 2u) ? (uint32_t)sl->cabac_init_idc : 0u;

      pb_push(&pb, AVD_OP_SL_REF |
                   ((b_col_has_mv ? 1u : 0u) << 18) |
                   ((st == 2u ? 1u : 0u) << 17) |
                   ((st == 0u ? 1u : 0u) << 16) |
                   (((st == 1u && !sl->direct_spatial_mv_pred_flag) ? 1u : 0u) << 15) |
                   (n0_m1 << 11) |
                   (n1_m1 << 7) |
                   ((cabac_idc == 2u ? 1u : 0u) << 6) |
                   ((cabac_idc == 1u ? 1u : 0u) << 5) |
                   ((b_col_is_intra ? 1u : 0u) << 4));

      if (b_col_has_mv)
         pb_pusha(&pb, mv_ref->dma.iova + mv_ref->mv_off);

      pb_push(&pb, AVD_OP_EXEC | ((s == num_slices - 1u) ? AVD_OP_EXEC_END : 0u));
   }

   if (pb.overflow) {
      hr = E_OUTOFMEMORY;
      goto out;
   }

   dec->submit_in->Codec = AURORA_AVD_CODEC_H264;
   dec->submit_in->ProgWords = pb.n;
   dec->submit_in->PpKicks = num_slices;
   dec->submit_in->TimeoutMs = 2000u;
   dec->submit_in->Flags = 0u;
   dec->submit_in->Reserved = 0u;

   AURORA_AVD_SUBMIT_OUT out;
   memset(&out, 0, sizeof(out));
   DWORD br = 0;
   size_t in_bytes = offsetof(AURORA_AVD_SUBMIT_IN, Words) + (size_t)pb.n * sizeof(uint32_t);
   uint64_t wddm_tag = 0u;
   bool wddm_armed = avd_wddm_begin_decode(dev, dec, &wddm_tag);
   BOOL io_ok = DeviceIoControl(dec->avd_handle, IOCTL_AVD_SUBMIT, dec->submit_in, (DWORD)in_bytes,
                                &out, sizeof(out), &br, NULL);
   if (wddm_armed)
      avd_wddm_end_decode(dev, dec, wddm_tag);
   if (!io_ok) {
      aurora_log_err("AVD H.264 IOCTL_AVD_SUBMIT failed gle=%lu", (unsigned long)GetLastError());
      hr = E_FAIL;
      goto out;
   }
   if (out.Status != 0u || out.DartError != 0u) {
      aurora_log_err("AVD H.264 decode error st=%u vp=%u desc=%u dart=0x%x@0x%llx vpst=%08x/%08x",
                     out.Status, out.VpUsed, out.DescStatus, out.DartError,
                     (unsigned long long)out.DartFaultAddr, out.VpStatus[0], out.VpStatus[1]);
      hr = E_FAIL;
      goto out;
   }

   dec->has_decoded = true;
   dec->last_feedback_num = pic->StatusReportFeedbackNumber;
   dec->last_pic_entry = (uint8_t)(pic->CurrPic.bPicEntry & 0x7fu);
   dec->last_field_pic_flag = (uint8_t)pic->field_pic_flag;
   dec->last_status = 0u;
   dec->frames_submitted++;
   struct aurora_avd_surface_slot output = *dst;
   output.dma = dec->scratch_dma;
   output.y_off = off_y;
   output.uv_off = off_uv;
   avd_copy_surface_to_output_view(dev, &output, dec->cur_view);
   dst->h264_nonref = !pic->RefPicFlag;
   hr = S_OK;

out:
   free(parsed_slices);
   free(parsed_data_off);
   free(parsed_bit_off);
   return hr;
}

/* =========================================================================
 * HEVC Bitstream Slice Header Parser (ITU-T H.265 7.3.6.1) + Hardware Packer
 * ========================================================================= */
struct hevc_parsed_slice {
   uint32_t nal_offset;       /* offset of NAL (after start code) inside bs_dma */
   uint32_t nal_size;         /* bytes of NAL (after start code) */
   uint32_t data_byte_offset; /* CABAC payload offset relative to nal_offset */
   uint32_t slice_segment_addr;
   uint8_t slice_type;        /* 0=B, 1=P, 2=I */
   bool dependent;
   bool temporal_mvp_en;
   bool sao_luma;
   bool sao_chroma;
   bool mvd_l1_zero;
   bool cabac_init;
   bool collocated_from_l0;
   uint8_t collocated_ref_idx;
   uint8_t five_minus_merge;
   uint8_t num_l0_m1;
   uint8_t num_l1_m1;
   uint8_t ref_idx_l0[16];    /* compact AVD DPB slots */
   uint8_t ref_idx_l1[16];
   int8_t slice_qp_delta;
   int8_t slice_cb_qp_offset;
   int8_t slice_cr_qp_offset;
   bool dblk_disabled;
   int8_t beta_offset_div2;
   int8_t tc_offset_div2;
   bool lf_across_slices;
   bool has_weights;
   uint8_t luma_log2_weight_denom;
   int8_t delta_chroma_log2_weight_denom;
   int8_t delta_luma_w[2][16];
   int8_t luma_off[2][16];
   int8_t delta_chroma_w[2][16][2];
   int8_t chroma_off[2][16][2];
   uint32_t num_ep_offsets;
   uint32_t ep_first_idx;
};

static bool
hevc_parse_slice_header(const AURORA_DXVA_PicParams_HEVC *pic,
                        const uint8_t dpb_to_slot[15],
                        const uint8_t *nal, uint32_t nal_len,
                        uint32_t pic_in_ctbs_size,
                        const struct hevc_parsed_slice *prev_indep,
                        struct hevc_parsed_slice *sl,
                        uint32_t *ep_pool, uint32_t *ep_pool_used)
{
   if (nal_len < 3u)
      return false;
   struct hevc_br br;
   hevc_br_init(&br, nal, nal_len);

   uint32_t nal_hdr = hevc_br_u(&br, 16u);
   uint32_t nal_type = (nal_hdr >> 9) & 0x3fu;
   bool first_slice = hevc_br_u1(&br) != 0u;
   if (nal_type >= 16u && nal_type <= 23u)
      (void)hevc_br_u1(&br); /* no_output_of_prior_pics_flag */
   (void)hevc_br_ue(&br);    /* slice_pic_parameter_set_id */

   bool dep = false;
   uint32_t slice_addr = 0u;
   if (!first_slice) {
      if (pic->dependent_slice_segments_enabled_flag)
         dep = hevc_br_u1(&br) != 0u;
      uint32_t addr_bits = avd_ceil_log2(pic_in_ctbs_size);
      if (addr_bits > 0u)
         slice_addr = hevc_br_u(&br, addr_bits);
      if (slice_addr >= pic_in_ctbs_size)
         return false;
   }

   if (dep) {
      if (!prev_indep)
         return false;
      *sl = *prev_indep;
      sl->dependent = true;
      sl->slice_segment_addr = slice_addr;
      sl->num_ep_offsets = 0u;
      sl->ep_first_idx = *ep_pool_used;
   } else {
      memset(sl, 0, sizeof(*sl));
      sl->dependent = false;
      sl->slice_segment_addr = slice_addr;
      sl->dblk_disabled = pic->pps_deblocking_filter_disabled_flag != 0u;
      sl->beta_offset_div2 = pic->pps_beta_offset_div2;
      sl->tc_offset_div2 = pic->pps_tc_offset_div2;
      sl->lf_across_slices = pic->pps_loop_filter_across_slices_enabled_flag != 0u;
      sl->collocated_from_l0 = true;

      if (pic->num_extra_slice_header_bits > 0u)
         hevc_br_skip(&br, pic->num_extra_slice_header_bits);
      sl->slice_type = (uint8_t)hevc_br_ue(&br);
      if (sl->slice_type > 2u)
         return false;
      if (pic->output_flag_present_flag)
         (void)hevc_br_u1(&br);
      if (pic->separate_colour_plane_flag)
         hevc_br_skip(&br, 2u);

      if (nal_type != 19u && nal_type != 20u) { /* Not IDR_W_RADL / IDR_N_LP */
         hevc_br_skip(&br, (uint32_t)pic->log2_max_pic_order_cnt_lsb_minus4 + 4u);
         uint32_t st_sps_flag = hevc_br_u1(&br);
         if (!st_sps_flag) {
            /* Parse st_ref_pic_set(num_short_term_ref_pic_sets) directly per H.265 7.3.7
             * (some DXVA callers leave wNumBitsForShortTermRPSInSlice == 0). */
            uint32_t inter_pred = (pic->num_short_term_ref_pic_sets > 0u) ? hevc_br_u1(&br) : 0u;
            if (inter_pred) {
               (void)hevc_br_ue(&br); /* delta_idx_minus1 */
               (void)hevc_br_u1(&br); /* delta_rps_sign */
               (void)hevc_br_ue(&br); /* abs_delta_rps_minus1 */
               uint32_t n_delta = pic->ucNumDeltaPocsOfRefRpsIdx;
               if (n_delta > 32u)
                  return false;
               for (uint32_t j = 0; j <= n_delta; ++j) {
                  if (!hevc_br_u1(&br)) /* used_by_curr_pic_flag[j] */
                     (void)hevc_br_u1(&br); /* use_delta_flag[j] */
               }
            } else {
               uint32_t num_neg = hevc_br_ue(&br);
               uint32_t num_pos = hevc_br_ue(&br);
               if (num_neg > 16u || num_pos > 16u)
                  return false;
               for (uint32_t i = 0; i < num_neg; ++i) {
                  (void)hevc_br_ue(&br); /* delta_poc_s0_minus1[i] */
                  (void)hevc_br_u1(&br); /* used_by_curr_pic_s0_flag[i] */
               }
               for (uint32_t i = 0; i < num_pos; ++i) {
                  (void)hevc_br_ue(&br); /* delta_poc_s1_minus1[i] */
                  (void)hevc_br_u1(&br); /* used_by_curr_pic_s1_flag[i] */
               }
            }
         } else if (pic->num_short_term_ref_pic_sets > 1u) {
            hevc_br_skip(&br, avd_ceil_log2(pic->num_short_term_ref_pic_sets));
         }
         if (pic->long_term_ref_pics_present_flag) {
            uint32_t num_lt_sps = (pic->num_long_term_ref_pics_sps > 0u) ? hevc_br_ue(&br) : 0u;
            uint32_t num_lt_pics = hevc_br_ue(&br);
            uint32_t tot_lt = num_lt_sps + num_lt_pics;
            if (tot_lt > 32u)
               return false;
            for (uint32_t i = 0; i < tot_lt; ++i) {
               if (i < num_lt_sps) {
                  if (pic->num_long_term_ref_pics_sps > 1u)
                     hevc_br_skip(&br, avd_ceil_log2(pic->num_long_term_ref_pics_sps));
               } else {
                  hevc_br_skip(&br, (uint32_t)pic->log2_max_pic_order_cnt_lsb_minus4 + 4u);
                  (void)hevc_br_u1(&br); /* used_by_curr_pic_lt_flag */
               }
               if (hevc_br_u1(&br)) /* delta_poc_msb_present_flag */
                  (void)hevc_br_ue(&br);
            }
         }
         if (pic->sps_temporal_mvp_enabled_flag)
            sl->temporal_mvp_en = hevc_br_u1(&br) != 0u;
      }

      if (pic->sample_adaptive_offset_enabled_flag) {
         sl->sao_luma = hevc_br_u1(&br) != 0u;
         if (pic->chroma_format_idc != 0u)
            sl->sao_chroma = hevc_br_u1(&br) != 0u;
      }

      if (sl->slice_type == 0u || sl->slice_type == 1u) {
         sl->num_l0_m1 = pic->num_ref_idx_l0_default_active_minus1;
         sl->num_l1_m1 = pic->num_ref_idx_l1_default_active_minus1;
         if (hevc_br_u1(&br)) { /* num_ref_idx_active_override_flag */
            uint32_t v0 = hevc_br_ue(&br);
            sl->num_l0_m1 = (uint8_t)MIN2(v0, 15u);
            if (sl->slice_type == 0u) {
               uint32_t v1 = hevc_br_ue(&br);
               sl->num_l1_m1 = (uint8_t)MIN2(v1, 15u);
            }
         }

         /* Build default RefPicListTemp0 / RefPicListTemp1 (H.265 8.3.4.2). */
         uint8_t rpl_temp0[32], rpl_temp1[32];
         uint32_t n_bef = 0u, n_aft = 0u, n_lt = 0u;
         uint8_t bef[8], aft[8], lt[8];
         for (int i = 0; i < 8; ++i) {
            if (pic->RefPicSetStCurrBefore[i] < 15u)
               bef[n_bef++] = dpb_to_slot[pic->RefPicSetStCurrBefore[i]];
            if (pic->RefPicSetStCurrAfter[i] < 15u)
               aft[n_aft++] = dpb_to_slot[pic->RefPicSetStCurrAfter[i]];
            if (pic->RefPicSetLtCurr[i] < 15u)
               lt[n_lt++] = dpb_to_slot[pic->RefPicSetLtCurr[i]];
         }
         uint32_t num_poc_total_curr = n_bef + n_aft + n_lt;
         uint32_t t0 = 0u, t1 = 0u;
         if (num_poc_total_curr > 0u) {
            while (t0 < 16u) {
               for (uint32_t i = 0; i < n_bef && t0 < 16u; ++i) rpl_temp0[t0++] = bef[i];
               for (uint32_t i = 0; i < n_aft && t0 < 16u; ++i) rpl_temp0[t0++] = aft[i];
               for (uint32_t i = 0; i < n_lt && t0 < 16u; ++i)  rpl_temp0[t0++] = lt[i];
            }
            while (t1 < 16u) {
               for (uint32_t i = 0; i < n_aft && t1 < 16u; ++i) rpl_temp1[t1++] = aft[i];
               for (uint32_t i = 0; i < n_bef && t1 < 16u; ++i) rpl_temp1[t1++] = bef[i];
               for (uint32_t i = 0; i < n_lt && t1 < 16u; ++i)  rpl_temp1[t1++] = lt[i];
            }
         } else {
            memset(rpl_temp0, 0, sizeof(rpl_temp0));
            memset(rpl_temp1, 0, sizeof(rpl_temp1));
         }
         memcpy(sl->ref_idx_l0, rpl_temp0, 16u);
         memcpy(sl->ref_idx_l1, rpl_temp1, 16u);

         if (pic->lists_modification_present_flag && num_poc_total_curr > 1u) {
            uint32_t bits = avd_ceil_log2(num_poc_total_curr);
            if (hevc_br_u1(&br)) { /* ref_pic_list_modification_flag_l0 */
               for (uint32_t i = 0; i <= sl->num_l0_m1; ++i) {
                  uint32_t idx = hevc_br_u(&br, bits);
                  sl->ref_idx_l0[i] = (idx < 16u) ? rpl_temp0[idx] : 0u;
               }
            }
            if (sl->slice_type == 0u && hevc_br_u1(&br)) { /* l1 */
               for (uint32_t i = 0; i <= sl->num_l1_m1; ++i) {
                  uint32_t idx = hevc_br_u(&br, bits);
                  sl->ref_idx_l1[i] = (idx < 16u) ? rpl_temp1[idx] : 0u;
               }
            }
         }

         if (sl->slice_type == 0u)
            sl->mvd_l1_zero = hevc_br_u1(&br) != 0u;
         if (pic->cabac_init_present_flag)
            sl->cabac_init = hevc_br_u1(&br) != 0u;
         if (sl->temporal_mvp_en) {
            if (sl->slice_type == 0u)
               sl->collocated_from_l0 = hevc_br_u1(&br) != 0u;
            else
               sl->collocated_from_l0 = true;
            if ((sl->collocated_from_l0 && sl->num_l0_m1 > 0u) ||
                (!sl->collocated_from_l0 && sl->num_l1_m1 > 0u)) {
               uint32_t ci = hevc_br_ue(&br);
               sl->collocated_ref_idx = (uint8_t)MIN2(ci, 15u);
            }
         }

         if ((pic->weighted_pred_flag && sl->slice_type == 1u) ||
             (pic->weighted_bipred_flag && sl->slice_type == 0u)) {
            sl->has_weights = true;
            uint32_t l_denom = hevc_br_ue(&br);
            if (l_denom > 7u)
               return false;
            sl->luma_log2_weight_denom = (uint8_t)l_denom;
            if (pic->chroma_format_idc != 0u)
               sl->delta_chroma_log2_weight_denom = (int8_t)hevc_br_se(&br);
            int32_t c_denom = (int32_t)sl->luma_log2_weight_denom +
                              (int32_t)sl->delta_chroma_log2_weight_denom;
            if (c_denom < 0 || c_denom > 7)
               return false;
            uint32_t nlists = (sl->slice_type == 0u) ? 2u : 1u;
            for (uint32_t l = 0; l < nlists; ++l) {
               uint32_t nref = (l == 0u) ? ((uint32_t)sl->num_l0_m1 + 1u)
                                         : ((uint32_t)sl->num_l1_m1 + 1u);
               uint8_t lf[16] = {0}, cf[16] = {0};
               for (uint32_t i = 0; i < nref; ++i)
                  lf[i] = (uint8_t)hevc_br_u1(&br);
               if (pic->chroma_format_idc != 0u) {
                  for (uint32_t i = 0; i < nref; ++i)
                     cf[i] = (uint8_t)hevc_br_u1(&br);
               }
               for (uint32_t i = 0; i < nref; ++i) {
                  if (lf[i]) {
                     sl->delta_luma_w[l][i] = (int8_t)hevc_br_se(&br);
                     sl->luma_off[l][i] = (int8_t)hevc_br_se(&br);
                  }
                  if (cf[i]) {
                     for (uint32_t j = 0; j < 2u; ++j) {
                        int32_t dw = hevc_br_se(&br);
                        int32_t doff = hevc_br_se(&br);
                        int32_t pred = 128 - ((128 * ((1 << c_denom) + dw)) >> c_denom);
                        int32_t off = doff + pred;
                        if (off < -128) off = -128;
                        if (off > 127) off = 127;
                        sl->delta_chroma_w[l][i][j] = (int8_t)dw;
                        sl->chroma_off[l][i][j] = (int8_t)off;
                     }
                  }
               }
            }
         }
         uint32_t fmm = hevc_br_ue(&br);
         sl->five_minus_merge = (uint8_t)MIN2(fmm, 4u);
      }

      sl->slice_qp_delta = (int8_t)hevc_br_se(&br);
      if (pic->pps_slice_chroma_qp_offsets_present_flag) {
         sl->slice_cb_qp_offset = (int8_t)hevc_br_se(&br);
         sl->slice_cr_qp_offset = (int8_t)hevc_br_se(&br);
      }
      if (pic->deblocking_filter_override_enabled_flag && hevc_br_u1(&br)) {
         sl->dblk_disabled = hevc_br_u1(&br) != 0u;
         if (!sl->dblk_disabled) {
            sl->beta_offset_div2 = (int8_t)hevc_br_se(&br);
            sl->tc_offset_div2 = (int8_t)hevc_br_se(&br);
         }
      }
      if (pic->pps_loop_filter_across_slices_enabled_flag &&
          (sl->sao_luma || sl->sao_chroma || !sl->dblk_disabled))
         sl->lf_across_slices = hevc_br_u1(&br) != 0u;
   }

   sl->ep_first_idx = *ep_pool_used;
   if (pic->tiles_enabled_flag || pic->entropy_coding_sync_enabled_flag) {
      uint32_t n_ep = hevc_br_ue(&br);
      if (n_ep > 0u) {
         uint32_t off_len = hevc_br_ue(&br) + 1u;
         if (off_len > 32u || *ep_pool_used + n_ep > AVD_MAX_EP_OFFSETS)
            return false;
         for (uint32_t i = 0; i < n_ep; ++i)
            ep_pool[(*ep_pool_used)++] = hevc_br_u(&br, off_len) + 1u;
         sl->num_ep_offsets = n_ep;
      }
   }

   if (pic->slice_segment_header_extension_present_flag) {
      uint32_t ext_len = hevc_br_ue(&br);
      hevc_br_skip(&br, ext_len * 8u);
   }

   hevc_br_byte_align(&br);
   if (br.err)
      return false;

   /* If an emulation-prevention byte sits right at the start of CABAC data, skip it. */
   if (br.zeros >= 2u && br.byte_pos < br.len && br.data[br.byte_pos] == 0x03u)
      br.byte_pos++;
   if (br.byte_pos >= nal_len)
      return false;

   sl->data_byte_offset = br.byte_pos;
   return true;
}

static const uint8_t hevc_diag4[16] = {
    0,  4,  1,  8,  5,  2, 12,  9,
    6,  3, 13, 10,  7, 14, 11, 15,
};

static const uint8_t hevc_diag8[64] = {
    0,  8,  1, 16,  9,  2, 24, 17,
   10,  3, 32, 25, 18, 11,  4, 40,
   33, 26, 19, 12,  5, 48, 41, 34,
   27, 20, 13,  6, 56, 49, 42, 35,
   28, 21, 14,  7, 57, 50, 43, 36,
   29, 22, 15, 58, 51, 44, 37, 30,
   23, 59, 52, 45, 38, 31, 60, 53,
   46, 39, 61, 54, 47, 62, 55, 63,
};

static void
hevc_emit_scaling(struct avd_prog *pb, const AURORA_DXVA_PicParams_HEVC *pic,
                  const AURORA_DXVA_Qmatrix_HEVC *qm)
{
   if (!pic->scaling_list_enabled_flag || !qm) {
      pb_push(pb, 0u);
      return;
   }
   uint8_t s4[6][16], s8[6][64], s16[6][64], s32[2][64];
   for (int i = 0; i < 6; ++i) {
      for (int j = 0; j < 16; ++j)
         s4[i][hevc_diag4[j]] = qm->ucScalingLists0[i][j];
      for (int j = 0; j < 64; ++j) {
         s8[i][hevc_diag8[j]] = qm->ucScalingLists1[i][j];
         s16[i][hevc_diag8[j]] = qm->ucScalingLists2[i][j];
         if (i < 2)
            s32[i][hevc_diag8[j]] = qm->ucScalingLists3[i][j];
      }
   }

   pb_push(pb, AVD_HEVC_SCL_DIMS);
   for (int i = 0; i < 2; ++i) {
      pb_push(pb, ((uint32_t)qm->ucScalingListDCCoefSizeID2[i * 3 + 0] << 16) |
                  ((uint32_t)qm->ucScalingListDCCoefSizeID2[i * 3 + 1] << 8) |
                  ((uint32_t)qm->ucScalingListDCCoefSizeID2[i * 3 + 2]));
   }
   for (int i = 0; i < 2; ++i)
      pb_push(pb, (uint32_t)qm->ucScalingListDCCoefSizeID3[i] << 16);

   for (int i = 0; i < 6; ++i) {
      for (int j = 0; j < 4; ++j) {
         pb_push(pb, ((uint32_t)s4[i][0 * 4 + j] << 24) |
                     ((uint32_t)s4[i][1 * 4 + j] << 16) |
                     ((uint32_t)s4[i][2 * 4 + j] << 8) |
                     ((uint32_t)s4[i][3 * 4 + j]));
      }
   }
   for (int i = 0; i < 6; ++i)
      for (int j = 0; j < 2; ++j)
         for (int k = 0; k < 8; ++k)
            pb_push(pb, ((uint32_t)s8[i][j * 32 + 0 * 8 + k] << 24) |
                        ((uint32_t)s8[i][j * 32 + 1 * 8 + k] << 16) |
                        ((uint32_t)s8[i][j * 32 + 2 * 8 + k] << 8) |
                        ((uint32_t)s8[i][j * 32 + 3 * 8 + k]));
   for (int i = 0; i < 6; ++i)
      for (int j = 0; j < 2; ++j)
         for (int k = 0; k < 8; ++k)
            pb_push(pb, ((uint32_t)s16[i][j * 32 + 0 * 8 + k] << 24) |
                        ((uint32_t)s16[i][j * 32 + 1 * 8 + k] << 16) |
                        ((uint32_t)s16[i][j * 32 + 2 * 8 + k] << 8) |
                        ((uint32_t)s16[i][j * 32 + 3 * 8 + k]));
   for (int i = 0; i < 2; ++i)
      for (int j = 0; j < 2; ++j)
         for (int k = 0; k < 8; ++k)
            pb_push(pb, ((uint32_t)s32[i][j * 32 + 0 * 8 + k] << 24) |
                        ((uint32_t)s32[i][j * 32 + 1 * 8 + k] << 16) |
                        ((uint32_t)s32[i][j * 32 + 2 * 8 + k] << 8) |
                        ((uint32_t)s32[i][j * 32 + 3 * 8 + k]));
}

static HRESULT
avd_decode_hevc_frame(struct aurora_device *dev, struct aurora_video_decoder *dec)
{
   if (dec->pic_size < sizeof(AURORA_DXVA_PicParams_HEVC) ||
       dec->slc_size < sizeof(AURORA_DXVA_Slice_HEVC_Short) ||
       dec->bs_size == 0u || !dec->cur_view)
      return E_INVALIDARG;

   const AURORA_DXVA_PicParams_HEVC *pic = (const AURORA_DXVA_PicParams_HEVC *)dec->pic_buf;
   const AURORA_DXVA_Qmatrix_HEVC *qm =
      (dec->qm_size >= sizeof(AURORA_DXVA_Qmatrix_HEVC))
         ? (const AURORA_DXVA_Qmatrix_HEVC *)dec->qm_buf : NULL;
   const AURORA_DXVA_Slice_HEVC_Short *dxva_sl =
      (const AURORA_DXVA_Slice_HEVC_Short *)dec->slc_buf;
   uint32_t num_slices = dec->slc_size / (uint32_t)sizeof(AURORA_DXVA_Slice_HEVC_Short);
   if (num_slices == 0u || num_slices > AVD_MAX_SLICES)
      return E_INVALIDARG;

   if (pic->chroma_format_idc != 1u ||
       pic->bit_depth_luma_minus8 != pic->bit_depth_chroma_minus8 ||
       (pic->bit_depth_luma_minus8 != 0u && pic->bit_depth_luma_minus8 != 2u))
      return E_NOTIMPL;

   uint32_t bd = 8u + pic->bit_depth_luma_minus8;
   uint32_t log2_min_cb = (uint32_t)pic->log2_min_luma_coding_block_size_minus3 + 3u;
   uint32_t log2_ctb_m3 = (uint32_t)pic->log2_min_luma_coding_block_size_minus3 +
                          (uint32_t)pic->log2_diff_max_min_luma_coding_block_size;
   uint32_t ctb_log2 = log2_ctb_m3 + 3u;
   if (log2_min_cb < 3u || log2_min_cb > 6u || ctb_log2 < 4u || ctb_log2 > 6u ||
       pic->diff_cu_qp_delta_depth > log2_ctb_m3 ||
       pic->PicWidthInMinCbsY == 0u || pic->PicHeightInMinCbsY == 0u)
      return E_INVALIDARG;
   uint32_t ctb_size = 1u << ctb_log2;
   uint32_t w = (uint32_t)pic->PicWidthInMinCbsY << log2_min_cb;
   uint32_t h = (uint32_t)pic->PicHeightInMinCbsY << log2_min_cb;
   if (w == 0u || h == 0u || w > 8192u || h > 8192u)
      return E_INVALIDARG;
   uint32_t pic_ctbs_w = avd_div_up(w, ctb_size);
   uint32_t pic_ctbs_h = avd_div_up(h, ctb_size);
   uint32_t pic_ctbs_size = pic_ctbs_w * pic_ctbs_h;

   /* Compact active DPB entries (RefPicList[0..14]) and build keep_mask. */
   uint64_t keep_mask[2] = { 0u, 0u };
   avd_keep_mask_set(keep_mask, pic->CurrPic.Index7Bits);
   uint8_t dpb_to_slot[15];
   uint8_t slot_to_dpb[15];
   uint32_t num_active_dpb = 0u;
   for (uint32_t i = 0; i < 15u; ++i) {
      dpb_to_slot[i] = 0u;
      if (pic->RefPicList[i].bPicEntry != 0xffu) {
         dpb_to_slot[i] = (uint8_t)num_active_dpb;
         slot_to_dpb[num_active_dpb++] = (uint8_t)i;
         uint32_t rsi = pic->RefPicList[i].Index7Bits;
         avd_keep_mask_set(keep_mask, rsi);
         if (rsi < AVD_MAX_SURFACES && dec->surfaces[rsi].valid)
            dec->surfaces[rsi].last_used_seq = ++dec->surface_lru_seq;
      }
   }

   /* Parse every slice header. */
   struct hevc_parsed_slice *parsed =
      (struct hevc_parsed_slice *)calloc(num_slices, sizeof(*parsed));
   uint32_t *ep_pool = (uint32_t *)calloc(AVD_MAX_EP_OFFSETS, sizeof(uint32_t));
   if (!parsed || !ep_pool) {
      free(parsed);
      free(ep_pool);
      return E_OUTOFMEMORY;
   }
   uint32_t ep_used = 0u;
   const struct hevc_parsed_slice *last_indep = NULL;
   for (uint32_t s = 0; s < num_slices; ++s) {
      if (dxva_sl[s].BSNALunitDataLocation >= dec->bs_size ||
          dxva_sl[s].SliceBytesInBuffer == 0u ||
          dxva_sl[s].BSNALunitDataLocation + dxva_sl[s].SliceBytesInBuffer > dec->bs_size) {
         free(parsed);
         free(ep_pool);
         return E_INVALIDARG;
      }
      const uint8_t *raw = dec->bs_dma.cpu + dxva_sl[s].BSNALunitDataLocation;
      uint32_t raw_len = dxva_sl[s].SliceBytesInBuffer;
      uint32_t sc_len = 0u;
      if (raw_len >= 4u && raw[0] == 0u && raw[1] == 0u && raw[2] == 0u && raw[3] == 1u)
         sc_len = 4u;
      else if (raw_len >= 3u && raw[0] == 0u && raw[1] == 0u && raw[2] == 1u)
         sc_len = 3u;
      if (!hevc_parse_slice_header(pic, dpb_to_slot, raw + sc_len, raw_len - sc_len,
                                   pic_ctbs_size, last_indep, &parsed[s], ep_pool, &ep_used)) {
         aurora_log_err("HEVC_PARSE_FAIL s=%u loc=%u len=%u sc=%u raw=%02x%02x%02x%02x%02x%02x%02x%02x st_rps=%u ucn=%u wbits=%u",
                        s, dxva_sl[s].BSNALunitDataLocation, raw_len, sc_len,
                        raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
                        pic->num_short_term_ref_pic_sets, pic->ucNumDeltaPocsOfRefRpsIdx,
                        pic->wNumBitsForShortTermRPSInSlice);
         free(parsed);
         free(ep_pool);
         return E_INVALIDARG;
      }
      parsed[s].nal_offset = dxva_sl[s].BSNALunitDataLocation + sc_len;
      parsed[s].nal_size = raw_len - sc_len;
      if (!parsed[s].dependent)
         last_indep = &parsed[s];
   }

   bool all_intra = true;
   for (uint32_t s = 0; s < num_slices; ++s) {
      if (parsed[s].slice_type != 2u) {
         all_intra = false;
         break;
      }
   }
   if (!all_intra && num_active_dpb == 0u) {
      free(parsed);
      free(ep_pool);
      return E_INVALIDARG;
   }

   /* Compute tile geometry (col_width/row_height/col_bd/row_bd/tile_ids). */
   bool tiles_en = pic->tiles_enabled_flag != 0u;
   uint32_t cols = tiles_en ? ((uint32_t)pic->num_tile_columns_minus1 + 1u) : 1u;
   uint32_t rows = tiles_en ? ((uint32_t)pic->num_tile_rows_minus1 + 1u) : 1u;
   if (cols > 20u || rows > 22u) {
      free(parsed);
      free(ep_pool);
      return E_INVALIDARG;
   }
   uint32_t col_w[22] = {0}, row_h[22] = {0}, col_bd[23] = {0}, row_bd[23] = {0};
   if (tiles_en) {
      if (pic->uniform_spacing_flag) {
         for (uint32_t i = 0; i < cols; ++i)
            col_w[i] = ((i + 1u) * pic_ctbs_w) / cols - (i * pic_ctbs_w) / cols;
         for (uint32_t i = 0; i < rows; ++i)
            row_h[i] = ((i + 1u) * pic_ctbs_h) / rows - (i * pic_ctbs_h) / rows;
      } else {
         uint32_t sum = 0u;
         for (uint32_t i = 0; i + 1u < cols; ++i) {
            col_w[i] = (uint32_t)pic->column_width_minus1[i] + 1u;
            sum += col_w[i];
         }
         if (sum >= pic_ctbs_w) {
            free(parsed);
            free(ep_pool);
            return E_INVALIDARG;
         }
         col_w[cols - 1u] = pic_ctbs_w - sum;
         sum = 0u;
         for (uint32_t i = 0; i + 1u < rows; ++i) {
            row_h[i] = (uint32_t)pic->row_height_minus1[i] + 1u;
            sum += row_h[i];
         }
         if (sum >= pic_ctbs_h) {
            free(parsed);
            free(ep_pool);
            return E_INVALIDARG;
         }
         row_h[rows - 1u] = pic_ctbs_h - sum;
      }
      for (uint32_t i = 0; i < cols; ++i) {
         if (col_w[i] == 0u) {
            free(parsed);
            free(ep_pool);
            return E_INVALIDARG;
         }
      }
      for (uint32_t i = 0; i < rows; ++i) {
         if (row_h[i] == 0u) {
            free(parsed);
            free(ep_pool);
            return E_INVALIDARG;
         }
      }
   } else {
      col_w[0] = pic_ctbs_w;
      row_h[0] = pic_ctbs_h;
   }
   col_bd[0] = 0u;
   for (uint32_t i = 0; i < cols; ++i) col_bd[i + 1u] = col_bd[i] + col_w[i];
   row_bd[0] = 0u;
   for (uint32_t i = 0; i < rows; ++i) row_bd[i + 1u] = row_bd[i] + row_h[i];

   uint32_t total_segs = 0u;
   for (uint32_t s = 0; s < num_slices; ++s)
      total_segs += tiles_en ? (parsed[s].num_ep_offsets + 1u) : 1u;
   if (total_segs == 0u || total_segs > AVD_MAX_PP_KICKS) {
      free(parsed);
      free(ep_pool);
      return E_INVALIDARG;
   }

   uint32_t max_col = 0u, max_row = 0u;
   for (uint32_t i = 0; i < cols; ++i) if (col_w[i] > max_col) max_col = col_w[i];
   for (uint32_t i = 0; i < rows; ++i) if (row_h[i] > max_row) max_row = row_h[i];

   struct aurora_avd_surface_slot *dst =
      avd_get_or_alloc_surface(dec, pic->CurrPic.Index7Bits, w, h, bd, true, keep_mask);
   if (!dst) {
      free(parsed);
      free(ep_pool);
      return E_OUTOFMEMORY;
   }

   bool v5_hdr = (dec->caps.Quirks & AURORA_AVD_QUIRK_HEVC_V5_HEADER) != 0u;
   bool need_left_scratch = tiles_en || !v5_hdr;
   uint32_t tile_h = max_row * ctb_size;

   /* Allocate HEVC scratch buffers (16 KiB-aligned matching Apple Silicon PAGE_SIZE,
    * scaled by bit depth bd for 10-bit tiled streams; v4 always requires non-zero
    * left scratch pointers even when tiles are disabled). */
   uint32_t sz_pipe = avd_align_up(0x200u, 16384u);
   uint32_t sz_ip = avd_align_up(((max_col * ctb_size) / 4u) * bd, 16384u);
   uint32_t sz_mv = avd_align_up(((max_col * ctb_size) / 16u) * 20u, 16384u);
   uint32_t sz_lf = avd_align_up(avd_div_up(w, 16u) * bd * 16u + (cols - 1u) * 256u, 16384u);
   uint32_t sz_lfi = avd_align_up(avd_div_up(w + 7u, 16u) * 36u + cols * 128u, 16384u);
   uint32_t sz_az = tiles_en
      ? avd_align_up(avd_div_up(w, 64u) * 18u * bd + (cols - 1u) * 128u, 16384u)
      : avd_align_up(avd_div_up(w + 7u, 16u) * 4u * bd, 16384u);
   uint32_t sz_lfl = need_left_scratch
      ? avd_align_up(((tile_h / 16u) + 1u) * 18u * bd, 16384u) : 0u;
   uint32_t sz_lfli = need_left_scratch
      ? avd_align_up((tile_h / 4u) * 9u, 16384u) : 0u;
   uint32_t sz_swl = need_left_scratch
      ? avd_align_up((tile_h / 4u) * 27u * bd, 16384u) : 0u;

   uint64_t off_pipe = 0u;
   uint64_t off_ip   = off_pipe + sz_pipe;
   uint64_t off_mv   = off_ip + sz_ip;
   uint64_t off_lf   = off_mv + sz_mv;
   uint64_t off_lfi  = off_lf + sz_lf;
   uint64_t off_az   = off_lfi + sz_lfi;
   uint64_t off_lfl  = off_az + sz_az;
   uint64_t off_lfli = off_lfl + sz_lfl;
   uint64_t off_swl  = off_lfli + sz_lfli;
   uint64_t scratch_total = avd_align_up64(off_swl + sz_swl + 256u, 16384u);
   if (!avd_ensure_scratch_dma(dec, scratch_total, keep_mask)) {
      free(parsed);
      free(ep_pool);
      return E_OUTOFMEMORY;
   }

   uint32_t dma_cfg = v5_hdr ? AVD_HEVC_DMA_CONFIG : 0u;
   bool is_intra = all_intra;
   dst->hevc_is_intra = all_intra;

   struct avd_prog pb = {
      .words = dec->submit_in->Words,
      .cap = dec->submit_in_max_words,
      .n = 0u,
      .overflow = false,
   };

   /* Leading AVD_OP_EXEC (revision-appropriate START flag | FIFO 0). */
   pb_push(&pb, AVD_OP_EXEC | agx_d3dkmt_avd_exec_start_flag(dec->caps.HwVersion));

   /* HEVC Picture Header (adapts via caps.Quirks HEVC_V5_HEADER). */
   pb_push(&pb, AVD_OP_HDR | AVD_OP_HDR_DECOMP |
                (is_intra ? AVD_OP_HDR_INTRA : 0u) |
                AVD_OP_HDR_CONST | AVD_OP_HDR_PIPE_STATE);
   pb_push(&pb, (AURORA_AVD_CODEC_HEVC << 24));
   pb_push(&pb, ((h - 1u) << 16) | (w - 1u));
   pb_push(&pb, 0u);
   pb_push(&pb, (((h - 1u) >> 3) << 16) | ((w - 1u) >> 3));

   uint32_t min_tb_m2 = pic->log2_min_transform_block_size_minus2;
   uint32_t max_tb_m2 = min_tb_m2 + pic->log2_diff_max_min_transform_block_size;
   pb_push(&pb, ((uint32_t)(pic->chroma_format_idc & 7u) << 24) |
                ((uint32_t)(pic->bit_depth_chroma_minus8 & 0x1fu) << 19) |
                ((uint32_t)(pic->bit_depth_luma_minus8 & 0xfu) << 15) |
                ((uint32_t)(pic->log2_min_luma_coding_block_size_minus3 & 3u) << 13) |
                ((log2_ctb_m3 & 3u) << 11) |
                ((min_tb_m2 & 3u) << 9) |
                ((max_tb_m2 & 3u) << 7) |
                (((uint32_t)pic->max_transform_hierarchy_depth_inter & 0xfu) << 4) |
                (((uint32_t)pic->max_transform_hierarchy_depth_intra & 0xfu) << 1) |
                (pic->amp_enabled_flag ? 1u : 0u));

   pb_push(&pb, ((pic->pcm_enabled_flag ? 1u : 0u) << 12) |
                ((pic->pcm_sample_bit_depth_luma_minus1 & 0xfu) << 8) |
                ((pic->pcm_sample_bit_depth_chroma_minus1 & 0xfu) << 4) |
                ((pic->log2_min_pcm_luma_coding_block_size_minus3 & 3u) << 2) |
                (((pic->log2_min_pcm_luma_coding_block_size_minus3 +
                   pic->log2_diff_max_min_pcm_luma_coding_block_size) & 3u)));

   pb_push(&pb, (1u << 3) | ((pic->strong_intra_smoothing_enabled_flag ? 1u : 0u) << 9));

   pb_push(&pb, (((!pic->IdrPicFlag && pic->sps_temporal_mvp_enabled_flag) ? 1u : 0u) << 21) |
                ((pic->sign_data_hiding_enabled_flag ? 1u : 0u) << 20) |
                ((pic->constrained_intra_pred_flag ? 1u : 0u) << 19) |
                ((pic->transform_skip_enabled_flag ? 1u : 0u) << 18) |
                ((pic->cu_qp_delta_enabled_flag ? 1u : 0u) << 17) |
                (((log2_ctb_m3 - pic->diff_cu_qp_delta_depth) & 3u) << 15) |
                ((pic->transquant_bypass_enabled_flag ? 1u : 0u) << 14) |
                ((tiles_en ? 1u : 0u) << 13) |
                ((pic->entropy_coding_sync_enabled_flag ? 1u : 0u) << 12) |
                ((pic->log2_parallel_merge_level_minus2 & 7u) << 9) |
                ((log2_ctb_m3 & 0x3fu) << 3));

   pb_push(&pb, (((uint32_t)(int32_t)pic->pps_cb_qp_offset & 0x1fu) << 5) |
                ((uint32_t)(int32_t)pic->pps_cr_qp_offset & 0x1fu));
   for (int i = 0; i < 6; ++i)
      pb_push(&pb, 0u);

   pb_push(&pb, AVD_HDR_FEAT_H26X | AVD_HDR_FEAT_COMMON | AVD_HDR_FEAT_PIPE_EN);
   pb_push(&pb, dma_cfg);
   pb_push(&pb, 0u);
   pb_push(&pb, dma_cfg);
   pb_push(&pb, dma_cfg);
   pb_pusha(&pb, dec->scratch_dma.iova + off_pipe);
   pb_pusha(&pb, dec->scratch_dma.iova + off_ip);
   pb_pusha(&pb, dec->scratch_dma.iova + off_lf);
   pb_pusha(&pb, dec->scratch_dma.iova + off_lfi);
   if (need_left_scratch) {
      pb_pusha(&pb, dec->scratch_dma.iova + off_lfl);
      pb_pusha(&pb, dec->scratch_dma.iova + off_lfli);
      if (v5_hdr) pb_pusha(&pb, 0u); /* V5 reserved_scratch */
      pb_pusha(&pb, dec->scratch_dma.iova + off_az);
      pb_pusha(&pb, dec->scratch_dma.iova + off_swl);
   } else {
      pb_pusha(&pb, 0u);
      pb_pusha(&pb, 0u);
      pb_pusha(&pb, 0u); /* V5 reserved_scratch */
      pb_pusha(&pb, dec->scratch_dma.iova + off_az);
      pb_pusha(&pb, 0u);
   }
   pb_push(&pb, 0u);
   pb_push_comp(&pb, dst->dma.iova + dst->comp_off, dst->comp.offsets);
   pb_pusha(&pb, 0u); /* packed_fmt_scratch */
   pb_pusha(&pb, dst->dma.iova + dst->y_off);
   pb_push(&pb, dst->bpl);
   pb_pusha(&pb, dst->dma.iova + dst->uv_off);
   pb_push(&pb, dst->bpl);
   pb_push(&pb, 0u);
   pb_push(&pb, ((h - 1u) << 16) | (w - 1u));

   if (!is_intra) {
      pb_push(&pb, dma_cfg);
      pb_pusha(&pb, dec->scratch_dma.iova + off_mv);
      pb_pusha(&pb, dst->dma.iova + dst->mv_off);
      pb_push(&pb, 0u);
      pb_push(&pb, 0u);
      pb_push(&pb, 0u);
      pb_push(&pb, 0u);
      for (uint32_t k = 0; k < num_active_dpb; ++k) {
         uint32_t i = slot_to_dpb[k];
         uint32_t rsi = pic->RefPicList[i].Index7Bits;
         struct aurora_avd_surface_slot *ref =
            (rsi < AVD_MAX_SURFACES && dec->surfaces[rsi].valid)
               ? &dec->surfaces[rsi] : dst;
         uint32_t is_lt = pic->RefPicList[i].AssociatedFlag ? 1u : 0u;
         int32_t dpoc = pic->CurrPicOrderCntVal - pic->PicOrderCntValList[i];
         pb_push(&pb, (((num_active_dpb - 1u) & 0xfu) << 28) |
                      AVD_REF_FLAG_CONST |
                      (is_lt ? AVD_REF_FLAG_LONG : 0u) |
                      ((uint32_t)dpoc & 0x1ffffu));
         pb_push_comp(&pb, ref->dma.iova + ref->comp_off, ref->comp.offsets);
      }
   }

   hevc_emit_scaling(&pb, pic, qm);

   /* Helper lambda-style lookup of tile_id from CTB raster address. */
   uint32_t pos = 0u;
   uint32_t last_tile_block = 0u;
   int32_t last_ctx_col = 0, last_ctx_row = 0, q1_col = -1, q1_row = -1;
   uint32_t seg_idx = 0u;

   for (uint32_t s = 0; s < num_slices; ++s) {
      const struct hevc_parsed_slice *sl = &parsed[s];
      uint32_t to = tiles_en ? (sl->num_ep_offsets + 1u) : 1u;
      uint32_t seg_off = 0u;

      /* Compute tile_id of current and previous slice. */
      uint32_t cur_tx = sl->slice_segment_addr % pic_ctbs_w;
      uint32_t cur_ty = sl->slice_segment_addr / pic_ctbs_w;
      uint32_t cur_tc = 0u, cur_tr = 0u;
      for (uint32_t c = 0; c < cols; ++c) if (cur_tx >= col_bd[c]) cur_tc = c;
      for (uint32_t r = 0; r < rows; ++r) if (cur_ty >= row_bd[r]) cur_tr = r;
      int32_t tile_id = (int32_t)(cur_tr * cols + cur_tc);

      int32_t prev_tile_id = -1;
      if (s > 0u) {
         uint32_t ptx = parsed[s - 1u].slice_segment_addr % pic_ctbs_w;
         uint32_t pty = parsed[s - 1u].slice_segment_addr / pic_ctbs_w;
         uint32_t ptc = 0u, ptr = 0u;
         for (uint32_t c = 0; c < cols; ++c) if (ptx >= col_bd[c]) ptc = c;
         for (uint32_t r = 0; r < rows; ++r) if (pty >= row_bd[r]) ptr = r;
         prev_tile_id = (int32_t)(ptr * cols + ptc);
      }

      for (uint32_t i = 0; i < to; ++i) {
         bool first_seg = (i == 0u);
         bool first_slice = (s == 0u);
         uint32_t seg_size;
         if (tiles_en && to > 1u && i < sl->num_ep_offsets) {
            seg_size = ep_pool[sl->ep_first_idx + i];
         } else {
            uint32_t avail = (sl->nal_size > sl->data_byte_offset + seg_off)
                                ? (sl->nal_size - sl->data_byte_offset - seg_off) : 0u;
            seg_size = avail;
         }

         uint32_t sflag = 0u;
         if (first_slice || tile_id != prev_tile_id || !first_seg)
            sflag |= AVD_HEVC_NEW_TILE_ID;
         if (first_seg)
            sflag |= AVD_HEVC_NEW_SLICE;

         uint32_t row = pos / cols;
         uint32_t col = pos % cols;
         if ((sflag & AVD_HEVC_NEW_TILE_ID) && (row >= rows || col >= cols)) {
            free(parsed);
            free(ep_pool);
            return E_INVALIDARG;
         }
         bool hflip = false, vflip = false;
         if (sflag & AVD_HEVC_NEW_TILE_ID) {
            if (((int32_t)col >= last_ctx_col && (int32_t)row > last_ctx_row) ||
                ((int32_t)col <= q1_col && (int32_t)row > q1_row))
               vflip = true;
            if (!(sflag & AVD_HEVC_NEW_SLICE)) {
               if (row > 0u && (int32_t)row == last_ctx_row + 1) {
                  hflip = true;
                  if (!vflip) {
                     q1_row = (int32_t)row;
                     q1_col = (int32_t)col;
                  }
               }
            } else {
               last_ctx_row = (int32_t)row;
               last_ctx_col = (int32_t)col;
               q1_row = -1;
               q1_col = -1;
            }
         }

         uint32_t coded_flags = (sl->dependent ? (sflag & ~AVD_HEVC_NEW_SLICE) : sflag) << 13;
         uint64_t slc_iova = dec->bs_dma.iova + sl->nal_offset + sl->data_byte_offset + seg_off;
         pb_push(&pb, AVD_OP_CODED_DATA | coded_flags | ((uint32_t)(slc_iova >> 32) & 0x1fffu));
         pb_push(&pb, (uint32_t)(slc_iova & 0xffffffffu));
         pb_push(&pb, seg_size);

         uint32_t tb = ((cur_ty & 0xfffu) << 12) | (cur_tx & 0xfffu);
         uint32_t tile_b = ((row_bd[MIN2(row, rows - 1u)] & 0xfffu) << 12) |
                           (col_bd[MIN2(col, cols - 1u)] & 0xfffu);

         if (sflag & AVD_HEVC_NEW_SLICE) {
            if (!sl->dependent)
               last_tile_block = tb;
            pb_push(&pb, AVD_OP_SL_LOC | last_tile_block);

            int32_t qp = (int32_t)pic->init_qp_minus26 + 26 + (int32_t)sl->slice_qp_delta;
            int32_t cb = (int32_t)pic->pps_cb_qp_offset + (int32_t)sl->slice_cb_qp_offset;
            int32_t cr = (int32_t)pic->pps_cr_qp_offset + (int32_t)sl->slice_cr_qp_offset;
            pb_push(&pb, AVD_OP_QP |
                         (((uint32_t)qp & 0xffu) << 10) |
                         (((uint32_t)cb & 0x1fu) << 5) |
                         ((uint32_t)cr & 0x1fu));

            bool dblk_en = !sl->dblk_disabled;
            bool lf_tiles = !tiles_en || (pic->loop_filter_across_tiles_enabled_flag != 0u);
            bool pcm_lf = (pic->pcm_enabled_flag != 0u) && (pic->pcm_loop_filter_disabled_flag == 0u);
            pb_push(&pb, AVD_OP_DBLK |
                         ((pcm_lf ? 1u : 0u) << 19) |
                         ((lf_tiles ? 1u : 0u) << 18) |
                         ((sl->lf_across_slices ? 1u : 0u) << 17) |
                         ((dblk_en ? 1u : 0u) << 16) |
                         (((uint32_t)(int32_t)sl->beta_offset_div2 & 0xfu) << 12) |
                         (((uint32_t)(int32_t)sl->tc_offset_div2 & 0xfu) << 8) |
                         ((sl->sao_luma ? 1u : 0u) << 7) |
                         ((sl->sao_chroma ? 1u : 0u) << 6));

            if (sl->slice_type == 0u || sl->slice_type == 1u) {
               for (uint32_t r = 0; r <= sl->num_l0_m1; ++r)
                  pb_push(&pb, AVD_OP_REF | (0u << 8) | ((r & 0xfu) << 4) | (sl->ref_idx_l0[r] & 0xfu));
               if (sl->slice_type == 0u) {
                  for (uint32_t r = 0; r <= sl->num_l1_m1; ++r)
                     pb_push(&pb, AVD_OP_REF | (1u << 8) | ((r & 0xfu) << 4) | (sl->ref_idx_l1[r] & 0xfu));
               }
               if (!sl->has_weights) {
                  pb_push(&pb, AVD_OP_WEIGHTS_HDR);
               } else {
                  uint8_t cd = (uint8_t)(sl->luma_log2_weight_denom + sl->delta_chroma_log2_weight_denom);
                  pb_push(&pb, AVD_OP_WEIGHTS_HDR | (1u << 6) |
                               ((sl->luma_log2_weight_denom & 7u) << 3) | (cd & 7u));
                  int32_t l_den = 1 << (sl->luma_log2_weight_denom & 7u);
                  int32_t c_den = 1 << (cd & 7u);
                  for (uint32_t y = 0; y < 2u; ++y) {
                     if (y == 1u && sl->slice_type != 0u)
                        break;
                     uint32_t to_r = (y == 0u) ? sl->num_l0_m1 : sl->num_l1_m1;
                     for (uint32_t r = 0; r <= to_r; ++r) {
                        if (sl->delta_luma_w[y][r] != 0 || sl->luma_off[y][r] != 0) {
                           pb_push(&pb, AVD_OP_WEIGHTS | (1u << 14) | (y << 13) | ((r & 0xfu) << 9) |
                                        ((uint32_t)(sl->delta_luma_w[y][r] + l_den) & 0x1ffu));
                           pb_push(&pb, AVD_OP_OFFSETS | ((uint32_t)(int32_t)sl->luma_off[y][r] & 0xffffu));
                        }
                        if (sl->delta_chroma_w[y][r][0] != 0 || sl->chroma_off[y][r][0] != 0 ||
                            sl->delta_chroma_w[y][r][1] != 0 || sl->chroma_off[y][r][1] != 0) {
                           pb_push(&pb, AVD_OP_WEIGHTS | (2u << 14) | (y << 13) | ((r & 0xfu) << 9) |
                                        ((uint32_t)(sl->delta_chroma_w[y][r][0] + c_den) & 0x1ffu));
                           pb_push(&pb, AVD_OP_OFFSETS | ((uint32_t)(int32_t)sl->chroma_off[y][r][0] & 0xffffu));
                           pb_push(&pb, AVD_OP_WEIGHTS | (3u << 14) | (y << 13) | ((r & 0xfu) << 9) |
                                        ((uint32_t)(sl->delta_chroma_w[y][r][1] + c_den) & 0x1ffu));
                           pb_push(&pb, AVD_OP_OFFSETS | ((uint32_t)(int32_t)sl->chroma_off[y][r][1] & 0xffffu));
                        }
                     }
                  }
               }
            }
         }

         if (sflag & AVD_HEVC_NEW_TILE_ID) {
            pb_push(&pb, AVD_OP_SL_DIM_START | ((sflag & AVD_HEVC_NEW_SLICE) ? tb : tile_b));
            if (tiles_en) {
               uint32_t rflags = (hflip ? 4u : 0u) | (vflip ? 8u : 0u);
               pb_push(&pb, (rflags << 28) | ((col & 0xfu) << 24) |
                            (((row_bd[row + 1u] - 1u) & 0xfffu) << 12) |
                            ((col_bd[col + 1u] - 1u) & 0xfffu));
            } else {
               pb_push(&pb, (((pic_ctbs_h - 1u) & 0xfffu) << 12) | ((pic_ctbs_w - 1u) & 0xfffu));
            }
         }

         if (sflag & AVD_HEVC_NEW_SLICE) {
            if (sl->slice_type == 2u) {
               pb_push(&pb, AVD_OP_SL_REF | (1u << 17));
            } else {
               const uint8_t *rlist = (sl->slice_type == 1u || sl->collocated_from_l0)
                                         ? sl->ref_idx_l0 : sl->ref_idx_l1;
               uint8_t cslot = rlist[MIN2(sl->collocated_ref_idx, 15u)];
               struct aurora_avd_surface_slot *cref = NULL;
               if (cslot < num_active_dpb) {
                  uint8_t dpb_i = slot_to_dpb[cslot];
                  uint8_t rsi = pic->RefPicList[dpb_i].Index7Bits;
                  if (rsi < AVD_MAX_SURFACES && dec->surfaces[rsi].valid)
                     cref = &dec->surfaces[rsi];
               }
               bool ref_valid = !sl->dependent && sl->temporal_mvp_en &&
                                cref != NULL && !cref->hevc_is_intra;
               pb_push(&pb, AVD_OP_SL_REF |
                            ((ref_valid ? 1u : 0u) << 18) |
                            ((sl->slice_type == 1u ? 1u : 0u) << 16) |
                            (((sl->temporal_mvp_en || sl->dependent) ? 1u : 0u) << 15) |
                            (((uint32_t)sl->num_l0_m1 & 0xfu) << 11) |
                            (((uint32_t)sl->num_l1_m1 & 0xfu) << 7) |
                            (((sl->slice_type == 0u && !sl->mvd_l1_zero) ? 1u : 0u) << 6) |
                            ((sl->cabac_init ? 1u : 0u) << 5) |
                            (((sl->temporal_mvp_en && !sl->collocated_from_l0) ? 1u : 0u) << 4) |
                            (((5u - sl->five_minus_merge) & 7u) << 1));
               if (ref_valid)
                  pb_pusha(&pb, cref->dma.iova + cref->mv_off);
            }
         }

         pb_push(&pb, (1u << 24) | ((sflag & AVD_HEVC_NEW_SLICE) ? tb : tile_b));
         if (sflag & AVD_HEVC_NEW_TILE_ID)
            pos++;
         seg_off += seg_size;
         seg_idx++;
         pb_push(&pb, AVD_OP_EXEC | ((seg_idx == total_segs) ? AVD_OP_EXEC_END : 0u));
      }
   }

   free(parsed);
   free(ep_pool);

   if (pb.overflow)
      return E_OUTOFMEMORY;

   dec->submit_in->Codec = AURORA_AVD_CODEC_HEVC;
   dec->submit_in->ProgWords = pb.n;
   dec->submit_in->PpKicks = seg_idx;
   dec->submit_in->TimeoutMs = 2000u;
   dec->submit_in->Flags = 0u;
   dec->submit_in->Reserved = 0u;

   AURORA_AVD_SUBMIT_OUT out;
   memset(&out, 0, sizeof(out));
   DWORD br = 0;
   size_t in_bytes = offsetof(AURORA_AVD_SUBMIT_IN, Words) + (size_t)pb.n * sizeof(uint32_t);
   uint64_t wddm_tag = 0u;
   bool wddm_armed = avd_wddm_begin_decode(dev, dec, &wddm_tag);
   BOOL io_ok = DeviceIoControl(dec->avd_handle, IOCTL_AVD_SUBMIT, dec->submit_in, (DWORD)in_bytes,
                                &out, sizeof(out), &br, NULL);
   if (wddm_armed)
      avd_wddm_end_decode(dev, dec, wddm_tag);
   if (!io_ok) {
      aurora_log_err("AVD HEVC IOCTL_AVD_SUBMIT failed gle=%lu", (unsigned long)GetLastError());
      return E_FAIL;
   }
   if (out.Status != 0u || out.DartError != 0u) {
      aurora_log_err("AVD HEVC decode error st=%u vp=%u desc=%u dart=0x%x@0x%llx vpst=%08x/%08x",
                     out.Status, out.VpUsed, out.DescStatus, out.DartError,
                     (unsigned long long)out.DartFaultAddr, out.VpStatus[0], out.VpStatus[1]);
      return E_FAIL;
   }

   dec->has_decoded = true;
   dec->last_feedback_num = pic->StatusReportFeedbackNumber;
   dec->last_pic_entry = (uint8_t)(pic->CurrPic.bPicEntry & 0x7fu);
   dec->last_field_pic_flag = 0u;
   dec->last_status = 0u;
   dec->frames_submitted++;
   avd_copy_surface_to_output_view(dev, dst, dec->cur_view);
   return S_OK;
}

/* =========================================================================
 * VP9 Hardware Decoder Packer (DXVA_PicParams_VP9 + Slice_VPx_Short)
 * ========================================================================= */
static bool
avd_ensure_vp9_scratch(struct aurora_video_decoder *dec,
                       uint32_t coded_w, uint32_t coded_h, uint32_t bit_depth,
                       const uint64_t keep_mask[2])
{
   struct aurora_vp9_state *st = dec->vp9;
   uint32_t aw = avd_align_up(coded_w, 64u);
   uint32_t ah = avd_align_up(coded_h, 16u);

   if (st->scratch_w == aw && st->scratch_h == ah && st->scratch_bd == bit_depth &&
       dec->scratch_dma.handle != 0u && dec->scratch_dma.size >= st->scratch_total)
      return true;

   uint32_t off = 0u;
   st->pipe_state_off = off;
   off = avd_align_up(off + 0x200u, AVD_ALIGN_BYTES);

   st->probs_off = off;
   off = avd_align_up(off + (uint32_t)sizeof(struct aurora_vp9_avd_probs), AVD_ALIGN_BYTES);

   st->counts_off = off;
   off = avd_align_up(off + (uint32_t)sizeof(struct aurora_vp9_avd_counts), AVD_ALIGN_BYTES);

   uint32_t color_sz = avd_div_up(aw, 16u) * avd_div_up(ah, 64u) * 144u;
   st->color_off[0] = off;
   off = avd_align_up(off + color_sz, AVD_ALIGN_BYTES);
   st->color_off[1] = off;
   off = avd_align_up(off + color_sz, AVD_ALIGN_BYTES);

   uint32_t seg_sz = MAX2(avd_div_up(aw, 8u) * 24u,
                          avd_div_up(aw, 8u) * avd_div_up(ah, 8u));
   st->seg_off = off;
   st->seg_size = seg_sz;
   off = avd_align_up(off + seg_sz, AVD_ALIGN_BYTES);

   uint32_t ip_above_sz = avd_div_up(aw, 16u) * 4u * bit_depth + 15u * 128u;
   st->ip_above_off = off;
   off = avd_align_up(off + ip_above_sz, AVD_ALIGN_BYTES);

   uint32_t lf_above_sz = avd_div_up(aw, 8u) * 16u * bit_depth;
   st->lf_above_off = off;
   off = avd_align_up(off + lf_above_sz, AVD_ALIGN_BYTES);

   uint32_t lf_left_sz = avd_div_up(ah, 8u) * 16u * bit_depth;
   st->lf_left_off = off;
   off = avd_align_up(off + lf_left_sz, AVD_ALIGN_BYTES);

   uint32_t lf_left_info_sz = avd_div_up(ah, 64u) * 16u;
   st->lf_left_info_off = off;
   off = avd_align_up(off + lf_left_info_sz, AVD_ALIGN_BYTES);

   uint32_t az_left_sz = bit_depth * 36u * avd_div_up(ah, 8u) +
                         bit_depth * 18u * avd_div_up(ah, 16u);
   st->az_left_off = off;
   off = avd_align_up(off + az_left_sz, AVD_ALIGN_BYTES);

   uint32_t above_info_sz = avd_div_up(aw, 64u) * 288u + 15u * 128u;
   st->above_info_off = off;
   off = avd_align_up(off + above_info_sz, AVD_ALIGN_BYTES);

   uint32_t total = avd_align_up(off + 256u, 4096u);
   if (!avd_ensure_scratch_dma(dec, total, keep_mask))
      return false;
   memset(dec->scratch_dma.cpu, 0, total);
   st->scratch_w = aw;
   st->scratch_h = ah;
   st->scratch_bd = bit_depth;
   st->scratch_total = total;
   st->last_valid = false;
   return true;
}

static HRESULT
avd_decode_vp9_frame(struct aurora_device *dev, struct aurora_video_decoder *dec)
{
   if (dec->pic_size < sizeof(AURORA_DXVA_PicParams_VP9) || dec->bs_size == 0u || !dec->vp9)
      return E_INVALIDARG;

   const AURORA_DXVA_PicParams_VP9 *pic = (const AURORA_DXVA_PicParams_VP9 *)dec->pic_buf;
   struct aurora_vp9_state *st = dec->vp9;

   /* Apple AVD VP9 supports only 4:2:0 Profile 0 (8-bit) and Profile 2 (10-bit). */
   if (pic->profile != 0u && pic->profile != 2u)
      return E_INVALIDARG;
   if (pic->subsampling_x != 1u || pic->subsampling_y != 1u)
      return E_INVALIDARG;
   uint32_t bit_depth = (uint32_t)pic->BitDepthMinus8Luma + 8u;
   if (bit_depth != ((pic->profile == 2u) ? 10u : 8u))
      return E_INVALIDARG;

   uint32_t coded_w = pic->width;
   uint32_t coded_h = pic->height;
   if (coded_w < 64u || coded_h < 64u || coded_w > 8192u || coded_h > 8192u)
      return E_INVALIDARG;

   uint32_t frame_off = 0u;
   uint32_t frame_size = dec->bs_size;
   if (dec->slc_size >= sizeof(AURORA_DXVA_Slice_VPx_Short)) {
      const AURORA_DXVA_Slice_VPx_Short *slc =
         (const AURORA_DXVA_Slice_VPx_Short *)dec->slc_buf;
      if (slc->BSNALunitDataLocation < dec->bs_size) {
         frame_off = slc->BSNALunitDataLocation;
         uint32_t avail = dec->bs_size - frame_off;
         if (slc->SliceBytesInBuffer > 0u && slc->SliceBytesInBuffer <= avail)
            frame_size = slc->SliceBytesInBuffer;
         else
            frame_size = avail;
      }
   }

   uint32_t uncomp_sz = pic->uncompressed_header_size_byte_aligned;
   uint32_t comp_sz = pic->first_partition_size;
   if ((uint64_t)uncomp_sz + (uint64_t)comp_sz > (uint64_t)frame_size)
      return E_INVALIDARG;

   uint64_t keep_mask[2] = { 0u, 0u };
   avd_keep_mask_set(keep_mask, pic->CurrPic.Index7Bits);
   for (int i = 0; i < 8; ++i) {
      if (!pic->ref_frame_map[i].AssociatedFlag &&
          pic->ref_frame_map[i].bPicEntry != 0xffu) {
         uint8_t ridx = pic->ref_frame_map[i].Index7Bits;
         avd_keep_mask_set(keep_mask, ridx);
         if (ridx < AVD_MAX_SURFACES && dec->surfaces[ridx].valid)
            dec->surfaces[ridx].last_used_seq = ++dec->surface_lru_seq;
      }
   }
   for (int i = 0; i < 3; ++i) {
      if (!pic->frame_refs[i].AssociatedFlag &&
          pic->frame_refs[i].bPicEntry != 0xffu) {
         uint8_t ridx = pic->frame_refs[i].Index7Bits;
         avd_keep_mask_set(keep_mask, ridx);
         if (ridx < AVD_MAX_SURFACES && dec->surfaces[ridx].valid)
            dec->surfaces[ridx].last_used_seq = ++dec->surface_lru_seq;
      }
   }

   bool key_frame = (pic->frame_type == 0u);
   bool intra_only = (pic->intra_only != 0u);
   bool is_intra = key_frame || intra_only;

   /* Validate existing inter references (bit depth & [1/2x, 16x] ratio) before
    * mutating probability state or allocating output DMA. */
   if (!is_intra) {
      for (int i = 0; i < 3; ++i) {
         uint8_t ridx = pic->frame_refs[i].Index7Bits;
         if (pic->frame_refs[i].AssociatedFlag || ridx >= AVD_MAX_SURFACES ||
             !dec->surfaces[ridx].valid || ridx == pic->CurrPic.Index7Bits)
            continue;
         const struct aurora_avd_surface_slot *rs = &dec->surfaces[ridx];
         if (rs->bit_depth != bit_depth)
            return E_INVALIDARG;
         uint32_t rw = rs->coded_w;
         uint32_t rh = rs->coded_h;
         if (rw == 0u || rh == 0u ||
             2u * coded_w < rw || coded_w > 16u * rw ||
             2u * coded_h < rh || coded_h > 16u * rh)
            return E_INVALIDARG;
      }
   }

   if (!avd_ensure_vp9_scratch(dec, coded_w, coded_h, bit_depth, keep_mask))
      return E_OUTOFMEMORY;

   /* VP9 stores temporal MVs in scratch_dma (color_off[0..1]), so pass mv_size = 0. */
   struct aurora_avd_surface_slot *dst =
      avd_get_or_alloc_surface_mv(dec, pic->CurrPic.Index7Bits, coded_w, coded_h,
                                  bit_depth, 0u, keep_mask);
   if (!dst)
      return E_OUTOFMEMORY;

   struct aurora_vp9_avd_probs *probs_cpu =
      (struct aurora_vp9_avd_probs *)(dec->scratch_dma.cpu + st->probs_off);
   struct aurora_vp9_avd_counts *counts_cpu =
      (struct aurora_vp9_avd_counts *)(dec->scratch_dma.cpu + st->counts_off);
   memset(counts_cpu, 0, sizeof(*counts_cpu));

   const uint8_t *comp_ptr = dec->bs_dma.cpu + frame_off + uncomp_sz;
   uint8_t tx_mode = AURORA_VP9_TX_ONLY_4X4;
   uint8_t ref_mode = AURORA_VP9_REF_SINGLE;
   uint8_t active_ctx = 0u;
   if (!aurora_vp9_prepare_frame(st, pic, comp_ptr, comp_sz, probs_cpu,
                                 &tx_mode, &ref_mode, &active_ctx)) {
      aurora_log_err("AVD VP9 compressed header parse failed (%ux%u comp=%u)",
                     coded_w, coded_h, comp_sz);
      return E_FAIL;
   }

   struct aurora_avd_surface_slot *refs[3];
   for (int i = 0; i < 3; ++i) {
      uint8_t ridx = pic->frame_refs[i].Index7Bits;
      if (!pic->frame_refs[i].AssociatedFlag && ridx < AVD_MAX_SURFACES &&
          dec->surfaces[ridx].valid) {
         refs[i] = &dec->surfaces[ridx];
      } else {
         refs[i] = dst;
      }
   }

   bool use_prev_mv = (pic->use_prev_in_find_mv_refs != 0u) &&
                      !pic->error_resilient_mode && !is_intra &&
                      st->last_valid && st->last_show_frame &&
                      !st->last_key_frame && !st->last_intra_only &&
                      st->last_w == coded_w && st->last_h == coded_h;

   bool seg_en = (pic->stVP9Segments.enabled != 0u);
   bool seg_reset = seg_en &&
                    (key_frame || !st->last_valid ||
                     st->last_w != coded_w || st->last_h != coded_h ||
                     (!st->last_seg_enabled && (st->last_key_frame || st->last_intra_only)));
   if (seg_reset)
      memset(dec->scratch_dma.cpu + st->seg_off, 0, st->seg_size);

   uint32_t slot1 = (refs[1] == refs[0]) ? 1u : 2u;
   uint32_t slot2 = (refs[2] == refs[0]) ? 1u : ((refs[2] == refs[1]) ? 2u : 3u);
   uint32_t flags1 = 0u;
   flags1 |= 1u; /* LAST slot = 1 */
   if (pic->ref_frame_sign_bias[1] != 0)
      flags1 |= (1u << 3);
   flags1 |= slot1 << 4;
   if (pic->ref_frame_sign_bias[2] != 0)
      flags1 |= (1u << 7);
   flags1 |= slot2 << 8;
   if (pic->ref_frame_sign_bias[3] != 0)
      flags1 |= (1u << 11);
   flags1 |= ((uint32_t)ref_mode & 3u) << 12;
   if (pic->frame_parallel_decoding_mode)
      flags1 |= (1u << 14);
   if (pic->refresh_frame_context)
      flags1 |= (1u << 15);
   flags1 |= ((uint32_t)pic->interp_filter & 7u) << 16;
   if (pic->allow_high_precision_mv)
      flags1 |= (1u << 19);
   if (pic->error_resilient_mode)
      flags1 |= (1u << 20);
   if (use_prev_mv)
      flags1 |= (1u << 21);
   if (pic->stVP9Segments.abs_delta)
      flags1 |= (1u << 22);
   if (seg_en && pic->stVP9Segments.update_map && pic->stVP9Segments.temporal_update)
      flags1 |= (1u << 23);
   if (pic->stVP9Segments.update_map)
      flags1 |= (1u << 24);
   if (seg_en)
      flags1 |= (1u << 25);
   if (seg_reset)
      flags1 |= (1u << 26);

   struct avd_prog pb = {
      .words = dec->submit_in->Words,
      .cap = dec->submit_in_max_words,
      .n = 0u,
      .overflow = false,
   };

   uint64_t sc_iova = dec->scratch_dma.iova;
   uint32_t dim = (((coded_h - 1u) & 0xffffu) << 16) | ((coded_w - 1u) & 0xffffu);

   pb_push(&pb, AVD_OP_EXEC | agx_d3dkmt_avd_exec_start_flag(dec->caps.HwVersion));
   pb_push(&pb, AVD_OP_HDR | AVD_OP_HDR_DECOMP |
                (is_intra ? AVD_OP_HDR_INTRA : 0u) |
                AVD_OP_HDR_CONST | AVD_OP_HDR_PIPE_STATE);
   pb_push(&pb, AURORA_AVD_CODEC_VP9 << 24);
   pb_push(&pb, dim);
   pb_push(&pb, 0u);
   pb_push(&pb, dim);
   pb_push(&pb, (1u << 24) |
                (((uint32_t)pic->profile & 0x1fu) << 19) |
                (((bit_depth - 8u) & 0xfu) << 15) |
                (3u << 11) |
                ((MIN2((uint32_t)tx_mode, 3u) & 3u) << 7) |
                ((tx_mode == AURORA_VP9_TX_MODE_SELECT) ? 1u : 0u));
   pb_push(&pb, flags1);

   for (int s = 0; s < 8; ++s) {
      uint8_t mask = pic->stVP9Segments.feature_mask[s];
      uint32_t fval = 0u;
      if (mask & (1u << 0))
         fval |= (1u << 21);
      fval |= ((uint32_t)(int32_t)pic->stVP9Segments.feature_data[s][0] & 0x1ffu) << 12;
      if (mask & (1u << 1))
         fval |= (1u << 11);
      fval |= ((uint32_t)(int32_t)pic->stVP9Segments.feature_data[s][1] & 0x7fu) << 4;
      if (mask & (1u << 2))
         fval |= (1u << 3);
      fval |= ((uint32_t)(int32_t)pic->stVP9Segments.feature_data[s][2] & 0x3u) << 1;
      if (mask & (1u << 3))
         fval |= 1u;
      pb_push(&pb, fval);
   }

   pb_push(&pb, AVD_HDR_FEAT_VP9);
   pb_push(&pb, 0u);
   pb_push(&pb, 0u);

   pb_pusha(&pb, sc_iova + st->counts_off);
   pb_pusha(&pb, sc_iova + st->probs_off);
   pb_pusha(&pb, sc_iova + st->above_info_off);
   pb_pusha(&pb, sc_iova + st->seg_off);
   pb_pusha(&pb, sc_iova + st->seg_off);

   uint64_t color_cur = sc_iova + st->color_off[st->color_idx & 1u];
   uint64_t color_prev = sc_iova + st->color_off[st->last_color_idx & 1u];
   pb_pusha(&pb, color_cur);
   pb_pusha(&pb, use_prev_mv ? color_prev : color_cur);

   pb_push(&pb, (((uint32_t)pic->base_qindex & 0xffu) << 15) |
                (((uint32_t)(int32_t)pic->y_dc_delta_q & 0x1fu) << 10) |
                (((uint32_t)(int32_t)pic->uv_dc_delta_q & 0x1fu) << 5) |
                ((uint32_t)(int32_t)pic->uv_ac_delta_q & 0x1fu));

   uint32_t lf1 = ((uint32_t)pic->sharpness_level & 0xfu) << 28;
   uint32_t lf2 = ((uint32_t)pic->filter_level & 0x3fu) << 14;
   if (pic->mode_ref_delta_enabled) {
      lf1 |= (((uint32_t)(int32_t)pic->ref_deltas[0] & 0x7fu) << 21) |
             (((uint32_t)(int32_t)pic->ref_deltas[1] & 0x7fu) << 14) |
             (((uint32_t)(int32_t)pic->ref_deltas[2] & 0x7fu) << 7) |
             ((uint32_t)(int32_t)pic->ref_deltas[3] & 0x7fu);
      lf2 |= (((uint32_t)(int32_t)pic->mode_deltas[0] & 0x7fu) << 7) |
             ((uint32_t)(int32_t)pic->mode_deltas[1] & 0x7fu);
   }
   pb_push(&pb, lf1);
   pb_push(&pb, lf2);
   pb_push(&pb, 0u);
   pb_push(&pb, 0u);

   pb_pusha(&pb, sc_iova + st->pipe_state_off);
   pb_pusha(&pb, sc_iova + st->ip_above_off);
   pb_pusha(&pb, sc_iova + st->lf_above_off);
   pb_pusha(&pb, 0ULL);
   pb_pusha(&pb, sc_iova + st->lf_left_off);
   pb_pusha(&pb, sc_iova + st->lf_left_info_off);
   pb_pusha(&pb, sc_iova + st->az_left_off);
   pb_push(&pb, 0u);

   pb_push_comp(&pb, dst->dma.iova + dst->comp_off, dst->comp.offsets);
   pb_pusha(&pb, 0ULL);

   pb_pusha(&pb, dst->dma.iova + dst->y_off);
   pb_push(&pb, dst->bpl);
   pb_pusha(&pb, dst->dma.iova + dst->uv_off);
   pb_push(&pb, dst->bpl);
   pb_push(&pb, 0u);
   pb_push(&pb, dim);

   if (!is_intra) {
      pb_push(&pb, 0u);
      pb_push(&pb, 0u);
      pb_push(&pb, 0u);
      for (int i = 0; i < 3; ++i) {
         uint32_t rw = refs[i]->coded_w;
         uint32_t rh = refs[i]->coded_h;
         uint32_t xscale = (rw << 14) / coded_w;
         uint32_t yscale = (rh << 14) / coded_h;
         pb_push(&pb, AVD_REF_FLAG_CONST);
         pb_push(&pb, (((rh - 1u) & 0xffffu) << 16) | ((rw - 1u) & 0xffffu));
         pb_push(&pb, ((yscale & 0xffffu) << 16) | (xscale & 0xffffu));
         pb_push_comp(&pb, refs[i]->dma.iova + refs[i]->comp_off, refs[i]->comp.offsets);
      }
   }

   /* Emit VP9 tile segments (4-byte BE size prefix before every tile except last). */
   uint32_t log2_rows = MIN2((uint32_t)pic->log2_tile_rows, 2u);
   uint32_t log2_cols = MIN2((uint32_t)pic->log2_tile_cols, 4u);
   uint32_t num_tile_rows = 1u << log2_rows;
   uint32_t num_tile_cols = 1u << log2_cols;
   uint32_t sb_64_cols = avd_div_up(coded_w, 64u);
   uint32_t sb_64_rows = avd_div_up(coded_h, 64u);

   uint32_t tile_off = frame_off + uncomp_sz + comp_sz;
   uint32_t tile_rem = frame_size - (uncomp_sz + comp_sz);
   uint32_t tiles_emitted = 0u;

   for (uint32_t row = 0u; row < num_tile_rows; ++row) {
      uint32_t y0 = (row * sb_64_rows) >> log2_rows;
      uint32_t y1 = ((row + 1u) * sb_64_rows) >> log2_rows;
      if (y1 <= y0)
         continue;
      for (uint32_t col = 0u; col < num_tile_cols; ++col) {
         uint32_t x0 = (col * sb_64_cols) >> log2_cols;
         uint32_t x1 = ((col + 1u) * sb_64_cols) >> log2_cols;
         if (x1 <= x0)
            continue;
         bool is_last = (row == num_tile_rows - 1u) && (col == num_tile_cols - 1u);
         uint32_t tile_size;
         if (is_last) {
            tile_size = tile_rem;
         } else {
            if (tile_rem < 4u)
               return E_INVALIDARG;
            const uint8_t *p4 = dec->bs_dma.cpu + tile_off;
            tile_size = ((uint32_t)p4[0] << 24) | ((uint32_t)p4[1] << 16) |
                        ((uint32_t)p4[2] << 8) | (uint32_t)p4[3];
            tile_off += 4u;
            tile_rem -= 4u;
            if (tile_size > tile_rem)
               return E_INVALIDARG;
         }

         uint64_t taddr = dec->bs_dma.iova + tile_off;
         pb_push(&pb, AVD_OP_CODED_DATA | ((uint32_t)(taddr >> 32) & 0x1fffu));
         pb_push(&pb, (uint32_t)(taddr & 0xffffffffu));
         pb_push(&pb, tile_size);
         pb_push(&pb, AVD_OP_SL_DIM_START |
                      ((y0 & 0xfffu) << 12) |
                      (x0 & 0xfffu));
         pb_push(&pb, ((col & 0xfu) << 24) |
                      (((y1 - 1u) & 0xfffu) << 12) |
                      ((x1 - 1u) & 0xfffu));
         pb_push(&pb, AVD_OP_EXEC | (is_last ? AVD_OP_EXEC_END : 0u));

         tile_off += tile_size;
         tile_rem -= tile_size;
         tiles_emitted++;
      }
   }

   if (tiles_emitted == 0u || tiles_emitted > AVD_MAX_PP_KICKS || pb.overflow)
      return pb.overflow ? E_OUTOFMEMORY : E_INVALIDARG;

   dec->submit_in->Codec = AURORA_AVD_CODEC_VP9;
   dec->submit_in->ProgWords = pb.n;
   dec->submit_in->PpKicks = tiles_emitted;
   dec->submit_in->TimeoutMs = 2000u;
   dec->submit_in->Flags = 0u;
   dec->submit_in->Reserved = 0u;

   AURORA_AVD_SUBMIT_OUT out;
   memset(&out, 0, sizeof(out));
   DWORD br = 0;
   size_t in_bytes = offsetof(AURORA_AVD_SUBMIT_IN, Words) + (size_t)pb.n * sizeof(uint32_t);
   uint64_t wddm_tag = 0u;
   bool wddm_armed = avd_wddm_begin_decode(dev, dec, &wddm_tag);
   BOOL io_ok = DeviceIoControl(dec->avd_handle, IOCTL_AVD_SUBMIT, dec->submit_in, (DWORD)in_bytes,
                                &out, sizeof(out), &br, NULL);
   if (wddm_armed)
      avd_wddm_end_decode(dev, dec, wddm_tag);
   if (!io_ok) {
      aurora_log_err("AVD VP9 IOCTL_AVD_SUBMIT failed gle=%lu", (unsigned long)GetLastError());
      return E_FAIL;
   }
   if (out.Status != 0u || out.DartError != 0u) {
      aurora_log_err("AVD VP9 decode error st=%u vp=%u desc=%u dart=0x%x@0x%llx vpst=%08x/%08x",
                     out.Status, out.VpUsed, out.DescStatus, out.DartError,
                     (unsigned long long)out.DartFaultAddr, out.VpStatus[0], out.VpStatus[1]);
      return E_FAIL;
   }

   /* Backward probability adaptation using hardware symbol counts. */
   aurora_vp9_adapt_frame(st, pic, counts_cpu, tx_mode, ref_mode, active_ctx);

   st->last_valid = true;
   st->last_key_frame = key_frame;
   st->last_intra_only = intra_only;
   st->last_show_frame = (pic->show_frame != 0u);
   st->last_seg_enabled = seg_en;
   st->last_w = coded_w;
   st->last_h = coded_h;
   st->last_color_idx = st->color_idx;
   st->color_idx ^= 1u;

   dec->has_decoded = true;
   dec->last_feedback_num = pic->StatusReportFeedbackNumber;
   dec->last_pic_entry = (uint8_t)(pic->CurrPic.bPicEntry & 0x7fu);
   dec->last_field_pic_flag = 0u;
   dec->last_status = 0u;
   dec->frames_submitted++;
   avd_copy_surface_to_output_view(dev, dst, dec->cur_view);
   return S_OK;
}

/* =========================================================================
 * AV1 Hardware Decoder Packer (DXVA_PicParams_AV1 + Tile_AV1)
 * ========================================================================= */
static struct aurora_av1_surface_addr
avd_av1_surface_addr(const struct aurora_avd_surface_slot *slot)
{
   struct aurora_av1_surface_addr addr;
   for (unsigned i = 0u; i < 4u; ++i)
      addr.comp[i] = slot->dma.iova + slot->comp_off + slot->comp.offsets[i];
   addr.motion_field = slot->dma.iova + slot->mv_off;
   return addr;
}

/* Room for the motion field and the segment map behind the pixels. The width
 * after super-resolution keeps it the same for every denominator. */
static uint32_t
avd_av1_motion_field_bytes(uint32_t w, uint32_t h)
{
   return avd_align_up(aurora_av1_motion_field_size(w, h), AVD_ALIGN_BYTES);
}

static bool
avd_av1_surface_fits(uint32_t w, uint32_t h, uint32_t bit_depth)
{
   uint64_t extra = (uint64_t)avd_av1_motion_field_bytes(w, h) +
                    aurora_av1_segment_map_size(w, h);
   return avd_surface_layout(w, h, bit_depth, extra).total <= AURORA_AVD_MAX_BUF_BYTES;
}

/* Points shown at a copy of the decoded picture with the frame's film grain.
 * The decoded picture itself stays as it is: later frames predict from it. */
static bool
avd_av1_add_film_grain(struct aurora_av1_state *st, const struct aurora_avd_surface_slot *slot,
                       struct aurora_avd_surface_slot *shown)
{
   const struct aurora_av1_frame *frame = &st->frame;
   const size_t planes = (size_t)(slot->uv_off + slot->uv_off / 2u);
   const size_t size = planes + aurora_av1_grain_work_size(frame->upscaled_w);

   if (st->grain_size < size) {
      free(st->grain);
      st->grain = malloc(size);
      st->grain_size = st->grain ? size : 0u;
      if (!st->grain)
         return false;
   }

   *shown = *slot;
   shown->dma.cpu = st->grain;
   shown->y_off = 0u;

   const struct aurora_av1_grain_image src = {
      .y = slot->dma.cpu + slot->y_off,
      .uv = slot->dma.cpu + slot->uv_off,
      .pitch = slot->bpl,
   };
   const struct aurora_av1_grain_image dst = {
      .y = shown->dma.cpu + shown->y_off,
      .uv = shown->dma.cpu + shown->uv_off,
      .pitch = shown->bpl,
   };
   return aurora_av1_apply_grain(&frame->pic, frame->bit_depth, frame->upscaled_w,
                                 frame->coded_h, &src, &dst, st->grain + planes);
}

static HRESULT
avd_decode_av1_frame(struct aurora_device *dev, struct aurora_video_decoder *dec)
{
   struct aurora_av1_state *st = dec->av1;
   if (!st)
      return E_INVALIDARG;

   struct aurora_av1_frame *frame = &st->frame;
   const char *why = aurora_av1_check_frame(dec->pic_buf, dec->pic_size, dec->slc_buf,
                                            dec->slc_size, dec->bs_size, frame);
   if (why) {
      aurora_log_err("AVD AV1 frame refused: %s", why);
      return E_INVALIDARG;
   }
   uint32_t cur_idx = frame->pic.CurrPicTextureIndex;
   if (cur_idx >= AVD_MAX_SURFACES)
      return E_INVALIDARG;

   struct aurora_av1_program_info info;
   memset(&info, 0, sizeof(info));
   const struct aurora_avd_surface_slot *ref_slot[AURORA_AV1_REFS] = { NULL };
   for (unsigned i = 0u; i < AURORA_AV1_REFS; ++i) {
      uint8_t idx = frame->ref_surface[i];
      if (idx == cur_idx || idx >= AVD_MAX_SURFACES ||
          !dec->surfaces[idx].valid || !st->pictures[idx].valid)
         continue;
      why = aurora_av1_check_ref(frame, &st->pictures[idx]);
      if (why) {
         aurora_log_err("AVD AV1 frame %ux%u refused: %s", (unsigned)frame->pic.width,
                        (unsigned)frame->pic.height, why);
         return E_INVALIDARG;
      }
      ref_slot[i] = &dec->surfaces[idx];
      info.ref[i] = &st->pictures[idx];
      info.ref_addr[i] = avd_av1_surface_addr(ref_slot[i]);
   }

   uint64_t keep_mask[2] = { 0u, 0u };
   avd_keep_mask_set(keep_mask, cur_idx);
   for (unsigned i = 0u; i < 8u; ++i) {
      uint8_t ridx = frame->pic.RefFrameMapTextureIndex[i];
      if (ridx < AVD_MAX_SURFACES) {
         avd_keep_mask_set(keep_mask, ridx);
         if (dec->surfaces[ridx].valid)
            dec->surfaces[ridx].last_used_seq = ++dec->surface_lru_seq;
      }
   }
   for (unsigned i = 0u; i < AURORA_AV1_REFS; ++i) {
      uint8_t ridx = frame->ref_surface[i];
      if (ridx < AVD_MAX_SURFACES) {
         avd_keep_mask_set(keep_mask, ridx);
         if (dec->surfaces[ridx].valid)
            dec->surfaces[ridx].last_used_seq = ++dec->surface_lru_seq;
      }
   }

   uint32_t mf_size = avd_av1_motion_field_bytes(frame->upscaled_w, frame->coded_h);
   uint32_t seg_size = aurora_av1_segment_map_size(frame->upscaled_w, frame->coded_h);
   struct aurora_avd_surface_slot *dst =
      avd_get_or_alloc_surface_mv(dec, cur_idx, frame->upscaled_w, frame->coded_h,
                                  frame->bit_depth, (uint64_t)mf_size + seg_size,
                                  keep_mask);
   if (!dst)
      return E_OUTOFMEMORY;
   dst->seg_off = dst->mv_off + mf_size;

   struct aurora_av1_work_layout work;
   aurora_av1_work_layout(frame, &work);
   if (!avd_ensure_scratch_dma(dec, work.total, keep_mask))
      return E_OUTOFMEMORY;
   memset(dec->scratch_dma.cpu, 0, work.total);

   /* From here on the surface no longer holds its old picture. */
   struct aurora_av1_picture *cur = &st->pictures[cur_idx];
   cur->valid = false;
   aurora_av1_init_picture(frame, info.ref, cur);

   /* The decoder writes the adapted tables; the ones it started with stand in
    * for them if it does not. */
   uint8_t *cdf_in = dec->scratch_dma.cpu + work.cdf_in;
   uint8_t *cdf_out = dec->scratch_dma.cpu + work.cdf_out;
   aurora_av1_load_cdfs(frame, info.ref, &cur->cdfs);
   memcpy(cdf_in, &cur->cdfs, sizeof(cur->cdfs));
   memcpy(cdf_out, &cur->cdfs, sizeof(cur->cdfs));

   /* The segment map of a frame that does not update it is the previous one. */
   int prev = aurora_av1_prev_segment_ref(frame, info.ref);
   uint8_t *seg_cpu = dst->dma.cpu + dst->seg_off;
   if (!frame->pic.segmentation.enabled ||
       (!frame->pic.segmentation.update_map && prev < 0))
      memset(seg_cpu, 0, seg_size);
   else if (!frame->pic.segmentation.update_map)
      memcpy(seg_cpu, ref_slot[prev]->dma.cpu + ref_slot[prev]->seg_off,
             aurora_av1_segment_map_size(frame->coded_w, frame->coded_h));

   info.frame = frame;
   info.cur = cur;
   info.cur_addr = avd_av1_surface_addr(dst);
   info.bitstream = dec->bs_dma.iova;
   info.y = dst->dma.iova + dst->y_off;
   info.uv = dst->dma.iova + dst->uv_off;
   info.bytes_per_line = dst->bpl;
   info.seg = dst->dma.iova + dst->seg_off;
   info.prev_seg = prev >= 0 ? ref_slot[prev]->dma.iova + ref_slot[prev]->seg_off
                             : dec->scratch_dma.iova + work.no_prev_seg;
   info.work = dec->scratch_dma.iova;
   info.work_layout = &work;

   uint32_t words =
      aurora_av1_build_program(&info, dec->submit_in->Words, dec->submit_in_max_words);
   if (words == 0u)
      return E_OUTOFMEMORY;

   dec->submit_in->Codec = AURORA_AVD_CODEC_AV1;
   dec->submit_in->ProgWords = words;
   dec->submit_in->PpKicks = frame->tile_cols * frame->tile_rows;
   dec->submit_in->TimeoutMs = 2000u;
   dec->submit_in->Flags = 0u;
   dec->submit_in->Reserved = 0u;

   AURORA_AVD_SUBMIT_OUT out;
   memset(&out, 0, sizeof(out));
   DWORD br = 0;
   size_t in_bytes = offsetof(AURORA_AVD_SUBMIT_IN, Words) + (size_t)words * sizeof(uint32_t);
   uint64_t wddm_tag = 0u;
   bool wddm_armed = avd_wddm_begin_decode(dev, dec, &wddm_tag);
   BOOL io_ok = DeviceIoControl(dec->avd_handle, IOCTL_AVD_SUBMIT, dec->submit_in, (DWORD)in_bytes,
                                &out, sizeof(out), &br, NULL);
   if (wddm_armed)
      avd_wddm_end_decode(dev, dec, wddm_tag);
   if (!io_ok) {
      aurora_log_err("AVD AV1 IOCTL_AVD_SUBMIT failed gle=%lu", (unsigned long)GetLastError());
      return E_FAIL;
   }
   if (out.Status != 0u || out.DartError != 0u) {
      aurora_log_err("AVD AV1 decode error st=%u vp=%u desc=%u dart=0x%x@0x%llx vpst=%08x/%08x",
                     out.Status, out.VpUsed, out.DescStatus, out.DartError,
                     (unsigned long long)out.DartFaultAddr, out.VpStatus[0], out.VpStatus[1]);
      return E_FAIL;
   }

   memcpy(&cur->cdfs, cdf_out, sizeof(cur->cdfs));
   cur->valid = true;

   dec->has_decoded = true;
   dec->last_feedback_num = frame->pic.StatusReportFeedbackNumber;
   dec->last_pic_entry = (uint8_t)cur_idx;
   dec->last_field_pic_flag = 0u;
   dec->last_status = 0u;
   dec->frames_submitted++;

   const struct aurora_avd_surface_slot *shown = dst;
   struct aurora_avd_surface_slot grainy;
   if (frame->pic.film_grain.apply_grain) {
      if (avd_av1_add_film_grain(st, dst, &grainy))
         shown = &grainy;
      else
         aurora_log_err("AVD AV1 film grain left out: bad parameters or no memory");
   }
   avd_copy_surface_to_output_view(dev, shown, dec->cur_view);
   return S_OK;
}

static void
avd_record_decode_failure(struct aurora_video_decoder *dec)
{
   dec->has_decoded = true;
   dec->last_status = 4u; /* DXVA2 severe error / decode failed */
   dec->last_field_pic_flag = 0u;
   switch (dec->profile) {
   case AURORA_PROF_H264:
      if (dec->pic_size >= sizeof(AURORA_DXVA_PicParams_H264)) {
         const AURORA_DXVA_PicParams_H264 *p =
            (const AURORA_DXVA_PicParams_H264 *)dec->pic_buf;
         dec->last_feedback_num = p->StatusReportFeedbackNumber;
         dec->last_pic_entry = (uint8_t)(p->CurrPic.bPicEntry & 0x7fu);
         dec->last_field_pic_flag = (uint8_t)p->field_pic_flag;
      }
      break;
   case AURORA_PROF_HEVC_MAIN:
   case AURORA_PROF_HEVC_MAIN10:
      if (dec->pic_size >= sizeof(AURORA_DXVA_PicParams_HEVC)) {
         const AURORA_DXVA_PicParams_HEVC *p =
            (const AURORA_DXVA_PicParams_HEVC *)dec->pic_buf;
         dec->last_feedback_num = p->StatusReportFeedbackNumber;
         dec->last_pic_entry = (uint8_t)(p->CurrPic.bPicEntry & 0x7fu);
      }
      break;
   case AURORA_PROF_VP9_PROFILE0:
   case AURORA_PROF_VP9_PROFILE2:
      if (dec->pic_size >= sizeof(AURORA_DXVA_PicParams_VP9)) {
         const AURORA_DXVA_PicParams_VP9 *p =
            (const AURORA_DXVA_PicParams_VP9 *)dec->pic_buf;
         dec->last_feedback_num = p->StatusReportFeedbackNumber;
         dec->last_pic_entry = (uint8_t)(p->CurrPic.bPicEntry & 0x7fu);
      }
      break;
   case AURORA_PROF_AV1_PROFILE0:
      if (dec->pic_size >= sizeof(AURORA_DXVA_PicParams_AV1)) {
         const AURORA_DXVA_PicParams_AV1 *p =
            (const AURORA_DXVA_PicParams_AV1 *)dec->pic_buf;
         dec->last_feedback_num = p->StatusReportFeedbackNumber;
         dec->last_pic_entry = p->CurrPicTextureIndex;
      }
      break;
   default:
      break;
   }
}

static HRESULT
avd_execute_pending_frame(struct aurora_device *dev, struct aurora_video_decoder *dec)
{
   if (dec->frame_decoded || !dec->cur_view || dec->pic_size == 0u || dec->bs_size == 0u)
      return S_OK;
   dec->frame_decoded = true;

   if (!dec->bs_dma.cpu || dec->bs_dma.size < dec->bs_size) {
      avd_record_decode_failure(dec);
      return E_OUTOFMEMORY;
   }

   /* Zero-pad tail after bs_size so stale bytes from prior larger frames
    * cannot be over-read by the hardware bitstream reader. */
   if (dec->bs_dma.size > dec->bs_size) {
      uint64_t pad = MIN2(UINT64_C(256), dec->bs_dma.size - dec->bs_size);
      memset(dec->bs_dma.cpu + dec->bs_size, 0, (size_t)pad);
   }

   HRESULT hr;
   switch (dec->profile) {
   case AURORA_PROF_H264:
      hr = avd_decode_h264_frame(dev, dec);
      break;
   case AURORA_PROF_HEVC_MAIN:
   case AURORA_PROF_HEVC_MAIN10:
      hr = avd_decode_hevc_frame(dev, dec);
      break;
   case AURORA_PROF_VP9_PROFILE0:
   case AURORA_PROF_VP9_PROFILE2:
      hr = avd_decode_vp9_frame(dev, dec);
      break;
   case AURORA_PROF_AV1_PROFILE0:
      hr = avd_decode_av1_frame(dev, dec);
      break;
   default:
      hr = E_NOTIMPL;
      break;
   }
   if (FAILED(hr))
      avd_record_decode_failure(dec);
   return hr;
}

/* =========================================================================
 * D3D11.1 / WDDM 2.0 Video Decoder DDI Entrypoints
 * ========================================================================= */
static UINT
avd_collect_profiles(GUID out_guids[AURORA_MAX_VIDEO_PROFILES])
{
   AURORA_AVD_CAPS_OUT caps;
   if (!avd_probe_caps(&caps))
      return 0u;
   UINT n = 0u;
   if (caps.Capabilities & AURORA_AVD_CAP_H264)
      out_guids[n++] = AURORA_DXVA_H264_VLD_NOFGT;
   if (caps.Capabilities & AURORA_AVD_CAP_HEVC) {
      out_guids[n++] = AURORA_DXVA_HEVC_VLD_MAIN;
      out_guids[n++] = AURORA_DXVA_HEVC_VLD_MAIN10;
   }
   if (caps.Capabilities & AURORA_AVD_CAP_VP9) {
      out_guids[n++] = AURORA_DXVA_VP9_VLD_PROFILE0;
      out_guids[n++] = AURORA_DXVA_VP9_VLD_10BIT_PROFILE2;
   }
   if (caps.Capabilities & AURORA_AVD_CAP_AV1)
      out_guids[n++] = AURORA_DXVA_AV1_VLD_PROFILE0;
   return n;
}

static void APIENTRY
video_GetDecoderProfileCount(D3D10DDI_HDEVICE hDevice, UINT *count)
{
   (void)hDevice;
   if (!count)
      return;
   GUID guids[AURORA_MAX_VIDEO_PROFILES];
   *count = avd_collect_profiles(guids);
   aurora_log("GetDecoderProfileCount -> %u", *count);
}

static void APIENTRY
video_GetDecoderProfile(D3D10DDI_HDEVICE hDevice, UINT index, GUID *profile)
{
   (void)hDevice;
   if (!profile)
      return;
   GUID guids[AURORA_MAX_VIDEO_PROFILES];
   UINT n = avd_collect_profiles(guids);
   if (index < n)
      *profile = guids[index];
   else
      memset(profile, 0, sizeof(*profile));
}

static void APIENTRY
video_CheckDecoderFormat(D3D10DDI_HDEVICE hDevice, const GUID *profile,
                         DXGI_FORMAT format, BOOL *supported)
{
   (void)hDevice;
   if (!supported)
      return;
   *supported = FALSE;
   AURORA_AVD_CAPS_OUT caps;
   enum aurora_avd_profile_id p = guid_to_profile(profile);
   if (p != AURORA_PROF_UNKNOWN && avd_probe_caps(&caps) &&
       profile_supported_by_caps(p, &caps) && profile_format_ok(p, format))
      *supported = TRUE;
   aurora_log("CheckDecoderFormat: prof=%u fmt=%u -> %d", (unsigned)p, (unsigned)format, *supported);
}

static void APIENTRY
video_GetDecoderConfigCount(D3D10DDI_HDEVICE hDevice,
                            const D3D11_1DDI_VIDEO_DECODER_DESC *desc,
                            UINT *count)
{
   (void)hDevice;
   if (!count)
      return;
   *count = 0u;
   if (!desc)
      return;
   AURORA_AVD_CAPS_OUT caps;
   enum aurora_avd_profile_id p = guid_to_profile(&desc->Guid);
   if (p == AURORA_PROF_UNKNOWN || !avd_probe_caps(&caps) ||
       !profile_supported_by_caps(p, &caps) ||
       !profile_format_ok(p, desc->OutputFormat))
      return;
   UINT min_dim = (p == AURORA_PROF_AV1_PROFILE0) ? 16u : 64u;
   UINT max_dim = (p == AURORA_PROF_H264) ? 4096u : 8192u;
   if (desc->SampleWidth < min_dim || desc->SampleHeight < min_dim ||
       desc->SampleWidth > max_dim || desc->SampleHeight > max_dim)
      return;
   if (p == AURORA_PROF_AV1_PROFILE0 &&
       !avd_av1_surface_fits(desc->SampleWidth, desc->SampleHeight,
                             desc->OutputFormat == DXGI_FORMAT_P010 ? 10u : 8u))
      return;
   /* H.264 supports both ConfigBitstreamRaw=1 (long slices, e.g. FFmpeg) and
    * ConfigBitstreamRaw=2 (short slices, required by Chromium/Edge D3D11VideoDecoder). */
   *count = (p == AURORA_PROF_H264) ? 2u : 1u;
   aurora_log("GetDecoderConfigCount: prof=%u %ux%u fmt=%u -> %u",
              (unsigned)p, desc->SampleWidth, desc->SampleHeight, (unsigned)desc->OutputFormat, *count);
}

static void APIENTRY
video_GetDecoderConfig(D3D10DDI_HDEVICE hDevice,
                       const D3D11_1DDI_VIDEO_DECODER_DESC *desc, UINT index,
                       D3D11_1DDI_VIDEO_DECODER_CONFIG *config)
{
   (void)hDevice;
   if (!config)
      return;
   memset(config, 0, sizeof(*config));
   if (!desc)
      return;
   AURORA_AVD_CAPS_OUT caps;
   enum aurora_avd_profile_id p = guid_to_profile(&desc->Guid);
   if (p == AURORA_PROF_UNKNOWN || !avd_probe_caps(&caps) ||
       !profile_supported_by_caps(p, &caps) ||
       !profile_format_ok(p, desc->OutputFormat))
      return;
   UINT max_cfg = (p == AURORA_PROF_H264) ? 2u : 1u;
   if (index >= max_cfg)
      return;

   config->guidConfigBitstreamEncryption = AURORA_DXVA_NO_ENCRYPT;
   config->guidConfigMBcontrolEncryption = AURORA_DXVA_NO_ENCRYPT;
   config->guidConfigResidDiffEncryption = AURORA_DXVA_NO_ENCRYPT;
   config->ConfigBitstreamRaw = (p == AURORA_PROF_H264 && index == 1u) ? 2u : 1u;
   config->ConfigResidDiffAccelerator = 1u;
   config->ConfigHostInverseScan = 1u;
   config->ConfigSpecificIDCT = 2u;
   config->ConfigMinRenderTargetBuffCount = 16u;
}

static void APIENTRY
video_GetDecoderBufferTypeCount(D3D10DDI_HDEVICE hDevice,
                                const D3D11_1DDI_VIDEO_DECODER_DESC *desc,
                                UINT *count)
{
   (void)hDevice;
   if (!count)
      return;
   AURORA_AVD_CAPS_OUT caps;
   enum aurora_avd_profile_id p = desc ? guid_to_profile(&desc->Guid) : AURORA_PROF_UNKNOWN;
   bool supported = (p != AURORA_PROF_UNKNOWN && avd_probe_caps(&caps) &&
                     profile_supported_by_caps(p, &caps));
   *count = supported ? 4u : 0u;
   aurora_log("GetDecoderBufferTypeCount: prof=%u -> %u", (unsigned)p, *count);
}

static void APIENTRY
video_GetDecoderBufferInfo(D3D10DDI_HDEVICE hDevice,
                           const D3D11_1DDI_VIDEO_DECODER_DESC *desc,
                           UINT index,
                           D3D11_1DDI_VIDEO_DECODER_BUFFER_INFO *info)
{
   (void)hDevice; (void)desc;
   if (!info)
      return;
   memset(info, 0, sizeof(*info));
   switch (index) {
   case 0:
      info->Type = D3D11_1DDI_VIDEO_DECODER_BUFFER_PICTURE_PARAMETERS;
      info->Size = 4096u;
      info->Usage = D3D10_DDI_USAGE_DYNAMIC;
      break;
   case 1:
      info->Type = D3D11_1DDI_VIDEO_DECODER_BUFFER_INVERSE_QUANTIZATION_MATRIX;
      info->Size = 4096u;
      info->Usage = D3D10_DDI_USAGE_DYNAMIC;
      break;
   case 2:
      info->Type = D3D11_1DDI_VIDEO_DECODER_BUFFER_SLICE_CONTROL;
      info->Size = AVD_SLICE_CTRL_BYTES;
      info->Usage = D3D10_DDI_USAGE_DYNAMIC;
      break;
   case 3:
      info->Type = D3D11_1DDI_VIDEO_DECODER_BUFFER_BITSTREAM;
      info->Size = AVD_BS_BUF_BYTES;
      info->Usage = D3D10_DDI_USAGE_DYNAMIC;
      break;
   default:
      break;
   }
   aurora_log("GetDecoderBufferInfo[%u]: type=%u size=%u usage=%u",
              index, (unsigned)info->Type, info->Size, info->Usage);
}

static SIZE_T APIENTRY
video_CalcDecoderOutputViewSize(D3D10DDI_HDEVICE hDevice,
                                const D3D11_1DDIARG_CREATEVIDEODECODEROUTPUTVIEW *args)
{
   (void)hDevice; (void)args;
   return sizeof(struct aurora_video_decoder_output_view);
}

static HRESULT APIENTRY
video_CreateDecoderOutputView(D3D10DDI_HDEVICE hDevice,
                              const D3D11_1DDIARG_CREATEVIDEODECODEROUTPUTVIEW *args,
                              D3D11_1DDI_HVIDEODECODEROUTPUTVIEW hView,
                              D3D11_1DDI_HRTVIDEODECODEROUTPUTVIEW hRuntimeView)
{
   (void)hDevice; (void)hRuntimeView;
   if (!args || !hView.pDrvPrivate)
      return E_INVALIDARG;
   struct aurora_video_decoder_output_view *v =
      (struct aurora_video_decoder_output_view *)hView.pDrvPrivate;
   memset(v, 0, sizeof(*v));
   v->res = (struct aurora_resource *)args->hDrvResource.pDrvPrivate;
   v->profile = args->DecodeProfile;
   v->mip_slice = args->MipSlice;
   v->first_array_slice = args->FirstArraySlice;
   v->array_size = args->ArraySize;
   return S_OK;
}

static void APIENTRY
video_DestroyDecoderOutputView(D3D10DDI_HDEVICE hDevice,
                               D3D11_1DDI_HVIDEODECODEROUTPUTVIEW hView)
{
   (void)hDevice;
   if (hView.pDrvPrivate)
      memset(hView.pDrvPrivate, 0, sizeof(struct aurora_video_decoder_output_view));
}

static SIZE_T APIENTRY
video_CalcDecoderSize(D3D10DDI_HDEVICE hDevice,
                      const D3D11_1DDIARG_CREATEVIDEODECODER *args)
{
   (void)hDevice; (void)args;
   aurora_log("CalcDecoderSize -> %zu", sizeof(struct aurora_video_decoder));
   return sizeof(struct aurora_video_decoder);
}

static HRESULT APIENTRY
video_CreateDecoder(D3D10DDI_HDEVICE hDevice,
                    const D3D11_1DDIARG_CREATEVIDEODECODER *args,
                    D3D11_1DDI_HDECODE hDecoder,
                    D3D11_1DDI_HRTDECODE hRuntimeDecoder)
{
   (void)hDevice; (void)hRuntimeDecoder;
   aurora_log("CreateDecoder enter args=%p priv=%p", (const void *)args, hDecoder.pDrvPrivate);
   if (!args || !hDecoder.pDrvPrivate)
      return E_INVALIDARG;

   struct aurora_video_decoder *dec = (struct aurora_video_decoder *)hDecoder.pDrvPrivate;
   memset(dec, 0, sizeof(*dec));
   dec->avd_handle = INVALID_HANDLE_VALUE;

   enum aurora_avd_profile_id p = guid_to_profile(&args->Desc.Guid);
   if (p == AURORA_PROF_UNKNOWN || !profile_format_ok(p, args->Desc.OutputFormat))
      return E_INVALIDARG;

   bool shared;
   HANDLE h = aurora_avd_open(&dec->caps, &shared);
   if (h == INVALID_HANDLE_VALUE)
      return E_FAIL;
   if (!profile_supported_by_caps(p, &dec->caps)) {
      aurora_avd_close(h, shared);
      return E_FAIL;
   }

   dec->avd_handle = h;
   dec->avd_handle_shared = shared;
   dec->profile = p;
   dec->output_format = args->Desc.OutputFormat;
   dec->sample_width = args->Desc.SampleWidth;
   dec->sample_height = args->Desc.SampleHeight;
   dec->config_bitstream_raw = args->Config.ConfigBitstreamRaw;

   dec->submit_in_max_words = AURORA_AVD_MAX_PROG_WORDS;
   size_t sub_bytes = offsetof(AURORA_AVD_SUBMIT_IN, Words) +
                      (size_t)dec->submit_in_max_words * sizeof(uint32_t);
   dec->submit_in = (AURORA_AVD_SUBMIT_IN *)calloc(1, sub_bytes);
   if (!dec->submit_in) {
      aurora_avd_close(dec->avd_handle, dec->avd_handle_shared);
      dec->avd_handle = INVALID_HANDLE_VALUE;
      return E_OUTOFMEMORY;
   }

   /* bs_dma is allocated lazily on first BITSTREAM ingest (256 KiB initial,
    * growing on demand up to 8 MiB) instead of reserving 8 MiB per decoder. */

   if (p == AURORA_PROF_VP9_PROFILE0 || p == AURORA_PROF_VP9_PROFILE2) {
      dec->vp9 = (struct aurora_vp9_state *)calloc(1, sizeof(*dec->vp9));
      if (!dec->vp9) {
         free(dec->submit_in);
         dec->submit_in = NULL;
         aurora_avd_close(dec->avd_handle, dec->avd_handle_shared);
         dec->avd_handle = INVALID_HANDLE_VALUE;
         return E_OUTOFMEMORY;
      }
      aurora_vp9_init_state(dec->vp9);
   }

   if (p == AURORA_PROF_AV1_PROFILE0) {
      dec->av1 = (struct aurora_av1_state *)calloc(1, sizeof(*dec->av1));
      if (!dec->av1) {
         free(dec->submit_in);
         dec->submit_in = NULL;
         aurora_avd_close(dec->avd_handle, dec->avd_handle_shared);
         dec->avd_handle = INVALID_HANDLE_VALUE;
         return E_OUTOFMEMORY;
      }
   }

   struct aurora_device *dev = (struct aurora_device *)hDevice.pDrvPrivate;
   avd_ensure_wddm_node1_ctx(dev, dec);

   aurora_log("CreateVideoDecoder: profile=%u %ux%u fmt=%u bs_raw=%u shared=%d",
              (unsigned)p, dec->sample_width, dec->sample_height,
              (unsigned)dec->output_format, dec->config_bitstream_raw,
              (int)dec->avd_handle_shared);
   return S_OK;
}

static void APIENTRY
video_DestroyDecoder(D3D10DDI_HDEVICE hDevice, D3D11_1DDI_HDECODE hDecoder)
{
   struct aurora_device *dev = (struct aurora_device *)hDevice.pDrvPrivate;
   if (!hDecoder.pDrvPrivate)
      return;
   struct aurora_video_decoder *dec = (struct aurora_video_decoder *)hDecoder.pDrvPrivate;
   avd_destroy_wddm_node1_ctx(dev, dec);
   for (uint32_t i = 0; i < AVD_MAX_SURFACES; ++i)
      avd_dma_free(dec->avd_handle, &dec->surfaces[i].dma);
   avd_dma_free(dec->avd_handle, &dec->bs_dma);
   avd_dma_free(dec->avd_handle, &dec->scratch_dma);
   avd_dma_free(dec->avd_handle, &dec->tile_scratch_dma);
   free(dec->slc_buf);
   free(dec->submit_in);
   free(dec->vp9);
   if (dec->av1)
      free(dec->av1->grain);
   free(dec->av1);
   aurora_avd_close(dec->avd_handle, dec->avd_handle_shared);
   memset(dec, 0, sizeof(*dec));
}

static HRESULT APIENTRY
video_DecoderExtension(D3D10DDI_HDEVICE hDevice, D3D11_1DDI_HDECODE hDecoder,
                       const D3D11_1DDIARG_VIDEODECODEREXTENSION *args)
{
   (void)hDevice;
   if (!hDecoder.pDrvPrivate || !args)
      return E_INVALIDARG;
   struct aurora_video_decoder *dec = (struct aurora_video_decoder *)hDecoder.pDrvPrivate;

   if (args->Function != AURORA_DXVA_STATUS_REPORTING_FUNCTION)
      return E_NOTIMPL;

   /* DXVA_STATUS_REPORTING_FUNCTION ignores pPrivateInputData (callers such as
    * Wine test_h264_decoder deliberately pass an unmapped sentinel pointer). */
   if (!dec->has_decoded || !args->pPrivateOutputData)
      return E_FAIL;

   if (dec->profile == AURORA_PROF_H264) {
      if (args->PrivateOutputDataSize < sizeof(AURORA_DXVA_Status_H264))
         return E_FAIL;
      AURORA_DXVA_Status_H264 st;
      memset(&st, 0, sizeof(st));
      st.StatusReportFeedbackNumber = dec->last_feedback_num;
      st.CurrPic.bPicEntry = (UCHAR)(dec->last_pic_entry & 0x7fu);
      st.CurrPic.AssociatedFlag = 0u;
      st.field_pic_flag = dec->last_field_pic_flag;
      st.bDXVA_Func = (UCHAR)AURORA_DXVA_PICTURE_DECODING_FUNCTION;
      st.bBufType = 0xffu;
      st.bStatus = dec->last_status;
      st.bReserved8Bits = 0u;
      st.wNumMbsAffected = 0xffffu;
      memcpy(args->pPrivateOutputData, &st, sizeof(st));
      return S_OK;
   }

   if (dec->profile == AURORA_PROF_HEVC_MAIN ||
       dec->profile == AURORA_PROF_HEVC_MAIN10) {
      if (args->PrivateOutputDataSize < sizeof(AURORA_DXVA_Status_HEVC))
         return E_FAIL;
      AURORA_DXVA_Status_HEVC st;
      memset(&st, 0, sizeof(st));
      st.StatusReportFeedbackNumber = (USHORT)(dec->last_feedback_num & 0xffffu);
      st.CurrPic.bPicEntry = (UCHAR)(dec->last_pic_entry & 0x7fu);
      st.CurrPic.AssociatedFlag = 0u;
      st.bBufType = 0xffu;
      st.bStatus = dec->last_status;
      st.bReserved8Bits = 0u;
      st.wNumMbsAffected = 0xffffu;
      memcpy(args->pPrivateOutputData, &st, sizeof(st));
      return S_OK;
   }

   if (dec->profile == AURORA_PROF_VP9_PROFILE0 ||
       dec->profile == AURORA_PROF_VP9_PROFILE2) {
      if (args->PrivateOutputDataSize < sizeof(AURORA_DXVA_Status_VPx))
         return E_FAIL;
      AURORA_DXVA_Status_VPx st;
      memset(&st, 0, sizeof(st));
      st.StatusReportFeedbackNumber = dec->last_feedback_num;
      st.CurrPic.bPicEntry = (UCHAR)(dec->last_pic_entry & 0x7fu);
      st.CurrPic.AssociatedFlag = 0u;
      st.bBufType = 0xffu;
      st.bStatus = dec->last_status;
      st.bReserved8Bits = 0u;
      st.wNumMbsAffected = 0xffffu;
      memcpy(args->pPrivateOutputData, &st, sizeof(st));
      return S_OK;
   }

   if (dec->profile == AURORA_PROF_AV1_PROFILE0) {
      if (args->PrivateOutputDataSize < sizeof(AURORA_DXVA_Status_AV1))
         return E_FAIL;
      AURORA_DXVA_Status_AV1 st;
      memset(&st, 0, sizeof(st));
      st.StatusReportFeedbackNumber = dec->last_feedback_num;
      st.CurrPic.Index = dec->last_pic_entry;
      st.bBufType = 0xffu;
      st.bStatus = dec->last_status;
      st.wNumMbsAffected = 0xffffu;
      memcpy(args->pPrivateOutputData, &st, sizeof(st));
      return S_OK;
   }

   return E_FAIL;
}

static HRESULT APIENTRY
video_DecoderBeginFrame(D3D10DDI_HDEVICE hDevice, D3D11_1DDI_HDECODE hDecoder,
                        const D3D11_1DDIARG_VIDEODECODERBEGINFRAME *args)
{
   (void)hDevice;
   if (!hDecoder.pDrvPrivate || !args || !args->hOutputView.pDrvPrivate)
      return E_INVALIDARG;
   struct aurora_video_decoder *dec = (struct aurora_video_decoder *)hDecoder.pDrvPrivate;
   dec->cur_view = (struct aurora_video_decoder_output_view *)args->hOutputView.pDrvPrivate;
   dec->frame_active = true;
   dec->frame_decoded = false;
   dec->pic_size = 0u;
   dec->qm_size = 0u;
   dec->slc_size = 0u;
   dec->bs_size = 0u;
   return S_OK;
}

static HRESULT
video_ingest_buffer(struct aurora_device *dev, struct aurora_video_decoder *dec,
                    D3D10DDI_HRESOURCE hRes, D3D11_1DDI_VIDEO_DECODER_BUFFER_TYPE type,
                    UINT data_off, UINT data_size)
{
   if (data_size == 0u || !hRes.pDrvPrivate)
      return S_OK;
   struct aurora_resource *r = (struct aurora_resource *)hRes.pDrvPrivate;
   const uint8_t *src = NULL;
   struct pipe_transfer *xfer = NULL;

   if (r->cb_cpu) {
      if ((uint64_t)data_off + data_size > r->width)
         return E_INVALIDARG;
      src = r->cb_cpu + data_off;
   } else if (r->prsrc && dev && dev->pctx) {
      aurora_lock(dev);
      src = (const uint8_t *)pipe_buffer_map_range(dev->pctx, r->prsrc, data_off, data_size,
                                                    PIPE_MAP_READ, &xfer);
      aurora_unlock(dev);
      if (!src)
         return E_FAIL;
   } else {
      return E_INVALIDARG;
   }

   HRESULT hr = S_OK;
   switch (type) {
   case D3D11_1DDI_VIDEO_DECODER_BUFFER_PICTURE_PARAMETERS: {
      UINT n = MIN2(data_size, (UINT)sizeof(dec->pic_buf));
      memcpy(dec->pic_buf, src, n);
      dec->pic_size = n;
      break;
   }
   case D3D11_1DDI_VIDEO_DECODER_BUFFER_INVERSE_QUANTIZATION_MATRIX: {
      UINT n = MIN2(data_size, (UINT)sizeof(dec->qm_buf));
      memcpy(dec->qm_buf, src, n);
      dec->qm_size = n;
      break;
   }
   case D3D11_1DDI_VIDEO_DECODER_BUFFER_SLICE_CONTROL: {
      uint64_t new_size64 = (uint64_t)dec->slc_size + (uint64_t)data_size;
      if (new_size64 > 16u * 1024u * 1024u) {
         hr = E_OUTOFMEMORY;
         break;
      }
      UINT new_size = (UINT)new_size64;
      if (new_size > dec->slc_cap) {
         UINT new_cap = MAX2(new_size, dec->slc_cap ? dec->slc_cap * 2u : 4096u);
         uint8_t *nb = (uint8_t *)realloc(dec->slc_buf, new_cap);
         if (!nb) {
            hr = E_OUTOFMEMORY;
            break;
         }
         dec->slc_buf = nb;
         dec->slc_cap = new_cap;
      }
      memcpy(dec->slc_buf + dec->slc_size, src, data_size);
      dec->slc_size = new_size;
      break;
   }
   case D3D11_1DDI_VIDEO_DECODER_BUFFER_BITSTREAM: {
      uint64_t new_size64 = (uint64_t)dec->bs_size + (uint64_t)data_size;
      if (new_size64 > AURORA_AVD_MAX_BUF_BYTES - 256u) {
         hr = E_OUTOFMEMORY;
         break;
      }
      if (!avd_grow_bs_dma(dec, new_size64)) {
         hr = E_OUTOFMEMORY;
         break;
      }
      memcpy(dec->bs_dma.cpu + dec->bs_size, src, data_size);
      dec->bs_size = (UINT)new_size64;
      break;
   }
   default:
      break;
   }

   if (xfer && dev && dev->pctx) {
      aurora_lock(dev);
      pipe_buffer_unmap(dev->pctx, xfer);
      aurora_unlock(dev);
   }
   return hr;
}

static HRESULT APIENTRY
video_DecoderSubmitBuffers(D3D10DDI_HDEVICE hDevice,
                           D3D11_1DDI_HDECODE hDecoder, UINT bufferCount,
                           const D3D11_1DDI_VIDEO_DECODER_BUFFER_DESC *buffers)
{
   struct aurora_device *dev = (struct aurora_device *)hDevice.pDrvPrivate;
   struct aurora_video_decoder *dec = (struct aurora_video_decoder *)hDecoder.pDrvPrivate;
   if (!dec || (!buffers && bufferCount > 0u))
      return E_INVALIDARG;

   for (UINT i = 0; i < bufferCount; ++i) {
      HRESULT hr = video_ingest_buffer(dev, dec, buffers[i].hResource,
                                       buffers[i].BufferType,
                                       buffers[i].DataOffset, buffers[i].DataSize);
      if (FAILED(hr))
         return hr;
   }
   /* Defer decode execution to video_DecoderEndFrame so callers splitting
    * SLICE_CONTROL or BITSTREAM across multiple SubmitBuffers calls within
    * one BeginFrame/EndFrame accumulate all chunks cleanly. */
   return S_OK;
}

static void APIENTRY
video_DecoderEndFrame(D3D10DDI_HDEVICE hDevice, D3D11_1DDI_HDECODE hDecoder)
{
   struct aurora_device *dev = (struct aurora_device *)hDevice.pDrvPrivate;
   struct aurora_video_decoder *dec = (struct aurora_video_decoder *)hDecoder.pDrvPrivate;
   if (!dec)
      return;
   if (!dec->frame_decoded && dec->pic_size > 0u && dec->bs_size > 0u) {
      HRESULT hr = avd_execute_pending_frame(dev, dec);
      if (FAILED(hr) && dev)
         aurora_set_error(dev, hr);
   }
   dec->frame_active = false;
   dec->cur_view = NULL;
}

/* =========================================================================
 * GPU-Accelerated D3D11 Video Processor (NV12/P010 <-> RGB CSC & Scaling)
 * ========================================================================= */
static bool
vp_format_supported(DXGI_FORMAT fmt)
{
   switch (fmt) {
   case DXGI_FORMAT_NV12:
   case DXGI_FORMAT_P010:
   case DXGI_FORMAT_B8G8R8A8_UNORM:
   case DXGI_FORMAT_B8G8R8X8_UNORM:
   case DXGI_FORMAT_R8G8B8A8_UNORM:
   case DXGI_FORMAT_R10G10B10A2_UNORM:
   case DXGI_FORMAT_R16G16B16A16_FLOAT:
      return true;
   default:
      return false;
   }
}

static nir_def *
vp_nir_affine_tc(nir_builder *b, nir_def *uv, nir_def *u_vec, nir_def *v_vec)
{
   nir_def *u = nir_ffma(b, nir_channel(b, uv, 0), nir_channel(b, u_vec, 0),
                nir_ffma(b, nir_channel(b, uv, 1), nir_channel(b, u_vec, 1),
                         nir_channel(b, u_vec, 2)));
   nir_def *v = nir_ffma(b, nir_channel(b, uv, 0), nir_channel(b, v_vec, 0),
                nir_ffma(b, nir_channel(b, uv, 1), nir_channel(b, v_vec, 1),
                         nir_channel(b, v_vec, 2)));
   return nir_vec2(b, u, v);
}

static nir_def *
vp_nir_pow_pos_ch(nir_builder *b, nir_def *x, float exp_val)
{
   nir_def *zero = nir_imm_float(b, 0.0f);
   nir_def *safe = nir_fmax(b, x, nir_imm_float(b, 1e-7f));
   nir_def *p = nir_fexp2(b, nir_fmul(b, nir_flog2(b, safe), nir_imm_float(b, exp_val)));
   return nir_bcsel(b, nir_fge(b, zero, x), zero, p);
}

/* ST.2084 PQ EOTF -> SDR-relative linear light (1.0 = 203 nits, 49.261 = 10,000 nits). */
static nir_def *
vp_nir_pq_eotf_ch(nir_builder *b, nir_def *v)
{
   const float inv_m1 = 1.0f / 0.1593017578125f;
   const float inv_m2 = 1.0f / 78.84375f;
   const float c1 = 0.8359375f;
   const float c2 = 18.8515625f;
   const float c3 = 18.6875f;

   nir_def *p = vp_nir_pow_pos_ch(b, nir_fsat(b, v), inv_m2);
   nir_def *num = nir_fmax(b, nir_fsub(b, p, nir_imm_float(b, c1)),
                           nir_imm_float(b, 0.0f));
   nir_def *den = nir_fmax(b, nir_fsub(b, nir_imm_float(b, c2),
                                       nir_fmul(b, nir_imm_float(b, c3), p)),
                           nir_imm_float(b, 1e-6f));
   nir_def *l_norm = vp_nir_pow_pos_ch(b, nir_fdiv(b, num, den), inv_m1);
   return nir_fmul(b, l_norm, nir_imm_float(b, 10000.0f / 203.0f));
}

/* ARIB STD-B67 / BT.2100 HLG inverse OETF -> scene linear in [0, 1]. */
static nir_def *
vp_nir_hlg_inv_oetf_ch(nir_builder *b, nir_def *v)
{
   const float a = 0.17883277f;
   const float hb = 0.28466892f;
   const float c = 0.55991073f;
   const float log2e_over_a = 1.4426950409f / a;

   nir_def *vc = nir_fsat(b, v);
   nir_def *lo = nir_fmul(b, nir_fmul(b, vc, vc), nir_imm_float(b, 1.0f / 3.0f));
   nir_def *ex = nir_fexp2(b, nir_fmul(b, nir_fsub(b, vc, nir_imm_float(b, c)),
                                       nir_imm_float(b, log2e_over_a)));
   nir_def *hi = nir_fmul(b, nir_fadd(b, ex, nir_imm_float(b, hb)),
                          nir_imm_float(b, 1.0f / 12.0f));
   return nir_bcsel(b, nir_flt(b, nir_imm_float(b, 0.5f), vc), hi, lo);
}

/* ST.2084 PQ OETF from normalized linear light (1.0 = 10,000 nits) -> [0, 1]. */
static nir_def *
vp_nir_pq_oetf_ch(nir_builder *b, nir_def *l_norm)
{
   const float m1 = 0.1593017578125f;
   const float m2 = 78.84375f;
   const float c1 = 0.8359375f;
   const float c2 = 18.8515625f;
   const float c3 = 18.6875f;

   nir_def *y = vp_nir_pow_pos_ch(b, nir_fsat(b, l_norm), m1);
   nir_def *num = nir_ffma(b, nir_imm_float(b, c2), y, nir_imm_float(b, c1));
   nir_def *den = nir_ffma(b, nir_imm_float(b, c3), y, nir_imm_float(b, 1.0f));
   return nir_fsat(b, vp_nir_pow_pos_ch(b, nir_fdiv(b, num, den), m2));
}

static bool
ensure_vp_hdr_fs_locked(struct aurora_device *dev)
{
   if (dev->vp_yuv_to_rgb_hdr_fs_cso)
      return true;
   const nir_shader_compiler_options *fs_opts =
      dev->screen->nir_options[MESA_SHADER_FRAGMENT];
   if (!fs_opts)
      return false;

   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, fs_opts,
                                                  "aurora_vp_yuv2rgb_hdr_fs");
   b.shader->info.fs.origin_upper_left = true;
   b.shader->info.num_ubos = 1;
   nir_variable *uv_in = nir_variable_create(b.shader, nir_var_shader_in,
                                             glsl_vec2_type(), "v_uv");
   uv_in->data.location = VARYING_SLOT_VAR0;
   uv_in->data.interpolation = INTERP_MODE_SMOOTH;
   nir_variable *out = nir_variable_create(b.shader, nir_var_shader_out,
                                           glsl_vec4_type(), "out_color");
   out->data.location = FRAG_RESULT_DATA0;

   nir_def *uv = nir_load_var(&b, uv_in);
   nir_def *u[10];
   for (unsigned i = 0; i < 10u; ++i) {
      u[i] = nir_load_ubo(&b, 4, 32, nir_imm_int(&b, 0), nir_imm_int(&b, i * 16u),
                          .align_mul = 16, .align_offset = 0,
                          .range_base = 0, .range = 160);
   }

   nir_def *tc = vp_nir_affine_tc(&b, uv, u[0], u[1]);

   nir_tex_instr *ty = nir_tex_instr_create(b.shader, 1);
   ty->op = nir_texop_tex;
   ty->sampler_dim = GLSL_SAMPLER_DIM_2D;
   ty->coord_components = 2;
   ty->texture_index = 0;
   ty->sampler_index = 0;
   ty->dest_type = nir_type_float32;
   ty->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, tc);
   nir_def_init(&ty->instr, &ty->def, 4, 32);
   nir_builder_instr_insert(&b, &ty->instr);

   nir_tex_instr *tuv = nir_tex_instr_create(b.shader, 1);
   tuv->op = nir_texop_tex;
   tuv->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tuv->coord_components = 2;
   tuv->texture_index = 1;
   tuv->sampler_index = 0;
   tuv->dest_type = nir_type_float32;
   tuv->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, tc);
   nir_def_init(&tuv->instr, &tuv->def, 4, 32);
   nir_builder_instr_insert(&b, &tuv->instr);

   nir_def *yuv1 = nir_vec4(&b,
      nir_channel(&b, &ty->def, 0),
      nir_channel(&b, &tuv->def, 0),
      nir_channel(&b, &tuv->def, 1),
      nir_imm_float(&b, 1.0f));
   nir_def *rp = nir_fsat(&b, nir_fdot4(&b, yuv1, u[2]));
   nir_def *gp = nir_fsat(&b, nir_fdot4(&b, yuv1, u[3]));
   nir_def *bp = nir_fsat(&b, nir_fdot4(&b, yuv1, u[4]));

   /* Input EOTF: select PQ, HLG, or SDR G22 -> SDR-relative linear light. */
   nir_def *half = nir_imm_float(&b, 0.5f);
   nir_def *is_pq = nir_flt(&b, half, nir_channel(&b, u[8], 0));
   nir_def *is_hlg = nir_flt(&b, half, nir_channel(&b, u[8], 1));

   nir_def *pq_r = vp_nir_pq_eotf_ch(&b, rp);
   nir_def *pq_g = vp_nir_pq_eotf_ch(&b, gp);
   nir_def *pq_b = vp_nir_pq_eotf_ch(&b, bp);

   nir_def *hr = vp_nir_hlg_inv_oetf_ch(&b, rp);
   nir_def *hg = vp_nir_hlg_inv_oetf_ch(&b, gp);
   nir_def *hb = vp_nir_hlg_inv_oetf_ch(&b, bp);
   nir_def *ys = nir_ffma(&b, hr, nir_imm_float(&b, 0.2627f),
                 nir_ffma(&b, hg, nir_imm_float(&b, 0.6780f),
                          nir_fmul(&b, hb, nir_imm_float(&b, 0.0593f))));
   nir_def *ootf = nir_fmul(&b, vp_nir_pow_pos_ch(&b, ys, 0.2f),
                            nir_imm_float(&b, 1000.0f / 203.0f));
   nir_def *hlg_r = nir_fmul(&b, hr, ootf);
   nir_def *hlg_g = nir_fmul(&b, hg, ootf);
   nir_def *hlg_b = nir_fmul(&b, hb, ootf);

   nir_def *sdr_r = vp_nir_pow_pos_ch(&b, rp, 2.2f);
   nir_def *sdr_g = vp_nir_pow_pos_ch(&b, gp, 2.2f);
   nir_def *sdr_b = vp_nir_pow_pos_ch(&b, bp, 2.2f);

   nir_def *lr = nir_bcsel(&b, is_pq, pq_r, nir_bcsel(&b, is_hlg, hlg_r, sdr_r));
   nir_def *lg = nir_bcsel(&b, is_pq, pq_g, nir_bcsel(&b, is_hlg, hlg_g, sdr_g));
   nir_def *lb = nir_bcsel(&b, is_pq, pq_b, nir_bcsel(&b, is_hlg, hlg_b, sdr_b));

   /* 3x3 linear primaries conversion (e.g. BT.2020 -> BT.709 or identity). */
   nir_def *lin3 = nir_vec3(&b, lr, lg, lb);
   nir_def *g0 = nir_trim_vector(&b, u[5], 3);
   nir_def *g1 = nir_trim_vector(&b, u[6], 3);
   nir_def *g2 = nir_trim_vector(&b, u[7], 3);
   nir_def *mr = nir_fdot3(&b, lin3, g0);
   nir_def *mg = nir_fdot3(&b, lin3, g1);
   nir_def *mb = nir_fdot3(&b, lin3, g2);

   nir_def *out_is_g10 = nir_flt(&b, half, nir_channel(&b, u[9], 0));
   nir_def *out_is_pq = nir_flt(&b, half, nir_channel(&b, u[9], 1));
   nir_def *out_scale = nir_channel(&b, u[9], 2);
   nir_def *out_studio = nir_flt(&b, half, nir_channel(&b, u[9], 3));

   /* Path A: scRGB linear G10 (RGBA16F) — unclamped, scaled to 1.0 = 80 nits. */
   nir_def *g10_r = nir_fmul(&b, mr, out_scale);
   nir_def *g10_g = nir_fmul(&b, mg, out_scale);
   nir_def *g10_b = nir_fmul(&b, mb, out_scale);

   /* Clamp out-of-gamut negatives before display-referred PQ / SDR OETF. */
   nir_def *zero = nir_imm_float(&b, 0.0f);
   nir_def *cr = nir_fmax(&b, mr, zero);
   nir_def *cg = nir_fmax(&b, mg, zero);
   nir_def *cb = nir_fmax(&b, mb, zero);

   /* Path B: ST.2084 PQ output (1.0 = 10,000 nits). */
   nir_def *pq_k = nir_imm_float(&b, 203.0f / 10000.0f);
   nir_def *opq_r = vp_nir_pq_oetf_ch(&b, nir_fmul(&b, cr, pq_k));
   nir_def *opq_g = vp_nir_pq_oetf_ch(&b, nir_fmul(&b, cg, pq_k));
   nir_def *opq_b = vp_nir_pq_oetf_ch(&b, nir_fmul(&b, cb, pq_k));

   /* Path C: SDR G22 output with optional luminance-preserving Reinhard tone-map
    * (enabled when out_scale > 0.5, i.e. HDR -> SDR; skipped for SDR -> SDR). */
   nir_def *do_tm = nir_flt(&b, half, out_scale);
   nir_def *luma = nir_ffma(&b, cr, nir_imm_float(&b, 0.2126f),
                   nir_ffma(&b, cg, nir_imm_float(&b, 0.7152f),
                            nir_fmul(&b, cb, nir_imm_float(&b, 0.0722f))));
   nir_def *le = nir_fmul(&b, luma, out_scale);
   nir_def *ltm = nir_fdiv(&b, le, nir_fadd(&b, nir_imm_float(&b, 1.0f), le));
   nir_def *tm_k = nir_fdiv(&b, ltm, nir_fmax(&b, luma, nir_imm_float(&b, 1e-6f)));
   nir_def *tr = nir_bcsel(&b, do_tm, nir_fmul(&b, cr, tm_k), cr);
   nir_def *tg = nir_bcsel(&b, do_tm, nir_fmul(&b, cg, tm_k), cg);
   nir_def *tb = nir_bcsel(&b, do_tm, nir_fmul(&b, cb, tm_k), cb);
   nir_def *osdr_r = vp_nir_pow_pos_ch(&b, nir_fsat(&b, tr), 1.0f / 2.2f);
   nir_def *osdr_g = vp_nir_pow_pos_ch(&b, nir_fsat(&b, tg), 1.0f / 2.2f);
   nir_def *osdr_b = vp_nir_pow_pos_ch(&b, nir_fsat(&b, tb), 1.0f / 2.2f);

   nir_def *dr = nir_bcsel(&b, out_is_pq, opq_r, osdr_r);
   nir_def *dg = nir_bcsel(&b, out_is_pq, opq_g, osdr_g);
   nir_def *db = nir_bcsel(&b, out_is_pq, opq_b, osdr_b);

   /* Optional studio RGB range compression (16..235) for non-scRGB outputs. */
   nir_def *s_mul = nir_imm_float(&b, 219.0f / 255.0f);
   nir_def *s_add = nir_imm_float(&b, 16.0f / 255.0f);
   dr = nir_bcsel(&b, out_studio, nir_ffma(&b, dr, s_mul, s_add), dr);
   dg = nir_bcsel(&b, out_studio, nir_ffma(&b, dg, s_mul, s_add), dg);
   db = nir_bcsel(&b, out_studio, nir_ffma(&b, db, s_mul, s_add), db);

   nir_def *fr = nir_bcsel(&b, out_is_g10, g10_r, dr);
   nir_def *fg = nir_bcsel(&b, out_is_g10, g10_g, dg);
   nir_def *fb = nir_bcsel(&b, out_is_g10, g10_b, db);
   nir_store_var(&b, out, nir_vec4(&b, fr, fg, fb, nir_imm_float(&b, 1.0f)), 0xf);

   BITSET_SET(b.shader->info.textures_used, 0);
   BITSET_SET(b.shader->info.textures_used, 1);
   BITSET_SET(b.shader->info.samplers_used, 0);
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   struct pipe_shader_state st;
   memset(&st, 0, sizeof(st));
   st.type = PIPE_SHADER_IR_NIR;
   st.ir.nir = b.shader;
   dev->vp_yuv_to_rgb_hdr_fs_cso = dev->pctx->create_fs_state(dev->pctx, &st);
   return dev->vp_yuv_to_rgb_hdr_fs_cso != NULL;
}

static bool
ensure_vp_pipeline_locked(struct aurora_device *dev)
{
   if (dev->vp_vs_cso && dev->vp_yuv_to_rgb_fs_cso &&
       dev->vp_rgb_to_yuv_fs_cso && dev->vp_copy_fs_cso &&
       dev->vp_clear_fs_cso && dev->vp_blend_cso &&
       dev->vp_dsa_cso && dev->vp_rast_cso && dev->vp_linear_sampler_cso)
      return true;

   const nir_shader_compiler_options *vs_opts =
      dev->screen->nir_options[MESA_SHADER_VERTEX];
   const nir_shader_compiler_options *fs_opts =
      dev->screen->nir_options[MESA_SHADER_FRAGMENT];
   if (!vs_opts || !fs_opts)
      return false;

   if (!dev->vp_vs_cso) {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX, vs_opts,
                                                     "aurora_vp_vs");
      nir_variable *pos = nir_variable_create(b.shader, nir_var_shader_out,
                                              glsl_vec4_type(), "gl_Position");
      pos->data.location = VARYING_SLOT_POS;
      nir_variable *uv_out = nir_variable_create(b.shader, nir_var_shader_out,
                                                 glsl_vec2_type(), "v_uv");
      uv_out->data.location = VARYING_SLOT_VAR0;

      nir_def *vid = nir_load_vertex_id(&b);
      nir_def *is1 = nir_ieq_imm(&b, vid, 1);
      nir_def *is2 = nir_ieq_imm(&b, vid, 2);
      /* Fullscreen triangle with D3D11 top-left UV (viewport has scale.y < 0):
       * v0=(-1,-1)->uv(0,1), v1=(3,-1)->uv(2,1), v2=(-1,3)->uv(0,-1). */
      nir_def *x = nir_bcsel(&b, is1, nir_imm_float(&b, 3.0f), nir_imm_float(&b, -1.0f));
      nir_def *y = nir_bcsel(&b, is2, nir_imm_float(&b, 3.0f), nir_imm_float(&b, -1.0f));
      nir_def *u = nir_bcsel(&b, is1, nir_imm_float(&b, 2.0f), nir_imm_float(&b, 0.0f));
      nir_def *v = nir_bcsel(&b, is2, nir_imm_float(&b, -1.0f), nir_imm_float(&b, 1.0f));

      nir_store_var(&b, pos, nir_vec4(&b, x, y, nir_imm_float(&b, 0.0f),
                                      nir_imm_float(&b, 1.0f)), 0xf);
      nir_store_var(&b, uv_out, nir_vec2(&b, u, v), 0x3);
      nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
      struct pipe_shader_state st;
      memset(&st, 0, sizeof(st));
      st.type = PIPE_SHADER_IR_NIR;
      st.ir.nir = b.shader;
      dev->vp_vs_cso = dev->pctx->create_vs_state(dev->pctx, &st);
   }

   if (!dev->vp_yuv_to_rgb_fs_cso) {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, fs_opts,
                                                     "aurora_vp_yuv2rgb_fs");
      b.shader->info.fs.origin_upper_left = true;
      b.shader->info.num_ubos = 1;
      nir_variable *uv_in = nir_variable_create(b.shader, nir_var_shader_in,
                                                glsl_vec2_type(), "v_uv");
      uv_in->data.location = VARYING_SLOT_VAR0;
      uv_in->data.interpolation = INTERP_MODE_SMOOTH;
      nir_variable *out = nir_variable_create(b.shader, nir_var_shader_out,
                                              glsl_vec4_type(), "out_color");
      out->data.location = FRAG_RESULT_DATA0;

      nir_def *uv = nir_load_var(&b, uv_in);
      nir_def *u0 = nir_load_ubo(&b, 4, 32, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
                                 .align_mul = 16, .align_offset = 0,
                                 .range_base = 0, .range = 80);
      nir_def *u1 = nir_load_ubo(&b, 4, 32, nir_imm_int(&b, 0), nir_imm_int(&b, 16),
                                 .align_mul = 16, .align_offset = 0,
                                 .range_base = 0, .range = 80);
      nir_def *u2 = nir_load_ubo(&b, 4, 32, nir_imm_int(&b, 0), nir_imm_int(&b, 32),
                                 .align_mul = 16, .align_offset = 0,
                                 .range_base = 0, .range = 80);
      nir_def *u3 = nir_load_ubo(&b, 4, 32, nir_imm_int(&b, 0), nir_imm_int(&b, 48),
                                 .align_mul = 16, .align_offset = 0,
                                 .range_base = 0, .range = 80);
      nir_def *u4 = nir_load_ubo(&b, 4, 32, nir_imm_int(&b, 0), nir_imm_int(&b, 64),
                                 .align_mul = 16, .align_offset = 0,
                                 .range_base = 0, .range = 80);

      nir_def *tc = vp_nir_affine_tc(&b, uv, u0, u1);

      nir_tex_instr *ty = nir_tex_instr_create(b.shader, 1);
      ty->op = nir_texop_tex;
      ty->sampler_dim = GLSL_SAMPLER_DIM_2D;
      ty->coord_components = 2;
      ty->texture_index = 0;
      ty->sampler_index = 0;
      ty->dest_type = nir_type_float32;
      ty->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, tc);
      nir_def_init(&ty->instr, &ty->def, 4, 32);
      nir_builder_instr_insert(&b, &ty->instr);

      nir_tex_instr *tuv = nir_tex_instr_create(b.shader, 1);
      tuv->op = nir_texop_tex;
      tuv->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tuv->coord_components = 2;
      tuv->texture_index = 1;
      tuv->sampler_index = 0;
      tuv->dest_type = nir_type_float32;
      tuv->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, tc);
      nir_def_init(&tuv->instr, &tuv->def, 4, 32);
      nir_builder_instr_insert(&b, &tuv->instr);

      nir_def *yv = nir_channel(&b, &ty->def, 0);
      nir_def *cv = nir_channel(&b, &tuv->def, 0);
      nir_def *rv = nir_channel(&b, &tuv->def, 1);
      nir_def *yuv1 = nir_vec4(&b, yv, cv, rv, nir_imm_float(&b, 1.0f));

      nir_def *r = nir_fsat(&b, nir_fdot4(&b, yuv1, u2));
      nir_def *g = nir_fsat(&b, nir_fdot4(&b, yuv1, u3));
      nir_def *bl = nir_fsat(&b, nir_fdot4(&b, yuv1, u4));
      nir_store_var(&b, out, nir_vec4(&b, r, g, bl, nir_imm_float(&b, 1.0f)), 0xf);

      BITSET_SET(b.shader->info.textures_used, 0);
      BITSET_SET(b.shader->info.textures_used, 1);
      BITSET_SET(b.shader->info.samplers_used, 0);
      nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
      struct pipe_shader_state st;
      memset(&st, 0, sizeof(st));
      st.type = PIPE_SHADER_IR_NIR;
      st.ir.nir = b.shader;
      dev->vp_yuv_to_rgb_fs_cso = dev->pctx->create_fs_state(dev->pctx, &st);
   }

   if (!dev->vp_rgb_to_yuv_fs_cso) {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, fs_opts,
                                                     "aurora_vp_rgb2yuv_fs");
      b.shader->info.fs.origin_upper_left = true;
      b.shader->info.num_ubos = 1;
      nir_variable *uv_in = nir_variable_create(b.shader, nir_var_shader_in,
                                                glsl_vec2_type(), "v_uv");
      uv_in->data.location = VARYING_SLOT_VAR0;
      uv_in->data.interpolation = INTERP_MODE_SMOOTH;
      nir_variable *out = nir_variable_create(b.shader, nir_var_shader_out,
                                              glsl_vec4_type(), "out_color");
      out->data.location = FRAG_RESULT_DATA0;

      nir_def *uv = nir_load_var(&b, uv_in);
      nir_def *u0 = nir_load_ubo(&b, 4, 32, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
                                 .align_mul = 16, .align_offset = 0,
                                 .range_base = 0, .range = 64);
      nir_def *u1 = nir_load_ubo(&b, 4, 32, nir_imm_int(&b, 0), nir_imm_int(&b, 16),
                                 .align_mul = 16, .align_offset = 0,
                                 .range_base = 0, .range = 64);
      nir_def *u2 = nir_load_ubo(&b, 4, 32, nir_imm_int(&b, 0), nir_imm_int(&b, 32),
                                 .align_mul = 16, .align_offset = 0,
                                 .range_base = 0, .range = 64);
      nir_def *u3 = nir_load_ubo(&b, 4, 32, nir_imm_int(&b, 0), nir_imm_int(&b, 48),
                                 .align_mul = 16, .align_offset = 0,
                                 .range_base = 0, .range = 64);

      nir_def *tc = vp_nir_affine_tc(&b, uv, u0, u1);

      nir_tex_instr *trgb = nir_tex_instr_create(b.shader, 1);
      trgb->op = nir_texop_tex;
      trgb->sampler_dim = GLSL_SAMPLER_DIM_2D;
      trgb->coord_components = 2;
      trgb->texture_index = 0;
      trgb->sampler_index = 0;
      trgb->dest_type = nir_type_float32;
      trgb->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, tc);
      nir_def_init(&trgb->instr, &trgb->def, 4, 32);
      nir_builder_instr_insert(&b, &trgb->instr);

      nir_def *rgb1 = nir_vec4(&b,
         nir_channel(&b, &trgb->def, 0),
         nir_channel(&b, &trgb->def, 1),
         nir_channel(&b, &trgb->def, 2),
         nir_imm_float(&b, 1.0f));
      nir_def *c0 = nir_fsat(&b, nir_fdot4(&b, rgb1, u2));
      nir_def *c1 = nir_fsat(&b, nir_fdot4(&b, rgb1, u3));
      nir_store_var(&b, out, nir_vec4(&b, c0, c1, nir_imm_float(&b, 0.0f),
                                      nir_imm_float(&b, 1.0f)), 0xf);

      BITSET_SET(b.shader->info.textures_used, 0);
      BITSET_SET(b.shader->info.samplers_used, 0);
      nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
      struct pipe_shader_state st;
      memset(&st, 0, sizeof(st));
      st.type = PIPE_SHADER_IR_NIR;
      st.ir.nir = b.shader;
      dev->vp_rgb_to_yuv_fs_cso = dev->pctx->create_fs_state(dev->pctx, &st);
   }

   if (!dev->vp_copy_fs_cso) {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, fs_opts,
                                                     "aurora_vp_copy_fs");
      b.shader->info.fs.origin_upper_left = true;
      b.shader->info.num_ubos = 1;
      nir_variable *uv_in = nir_variable_create(b.shader, nir_var_shader_in,
                                                glsl_vec2_type(), "v_uv");
      uv_in->data.location = VARYING_SLOT_VAR0;
      uv_in->data.interpolation = INTERP_MODE_SMOOTH;
      nir_variable *out = nir_variable_create(b.shader, nir_var_shader_out,
                                              glsl_vec4_type(), "out_color");
      out->data.location = FRAG_RESULT_DATA0;

      nir_def *uv = nir_load_var(&b, uv_in);
      nir_def *u0 = nir_load_ubo(&b, 4, 32, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
                                 .align_mul = 16, .align_offset = 0,
                                 .range_base = 0, .range = 32);
      nir_def *u1 = nir_load_ubo(&b, 4, 32, nir_imm_int(&b, 0), nir_imm_int(&b, 16),
                                 .align_mul = 16, .align_offset = 0,
                                 .range_base = 0, .range = 32);
      nir_def *tc = vp_nir_affine_tc(&b, uv, u0, u1);

      nir_tex_instr *ts = nir_tex_instr_create(b.shader, 1);
      ts->op = nir_texop_tex;
      ts->sampler_dim = GLSL_SAMPLER_DIM_2D;
      ts->coord_components = 2;
      ts->texture_index = 0;
      ts->sampler_index = 0;
      ts->dest_type = nir_type_float32;
      ts->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, tc);
      nir_def_init(&ts->instr, &ts->def, 4, 32);
      nir_builder_instr_insert(&b, &ts->instr);

      nir_store_var(&b, out, &ts->def, 0xf);
      BITSET_SET(b.shader->info.textures_used, 0);
      BITSET_SET(b.shader->info.samplers_used, 0);
      nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
      struct pipe_shader_state st;
      memset(&st, 0, sizeof(st));
      st.type = PIPE_SHADER_IR_NIR;
      st.ir.nir = b.shader;
      dev->vp_copy_fs_cso = dev->pctx->create_fs_state(dev->pctx, &st);
   }

   if (!dev->vp_clear_fs_cso) {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, fs_opts,
                                                     "aurora_vp_clear_fs");
      b.shader->info.fs.origin_upper_left = true;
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
      dev->vp_clear_fs_cso = dev->pctx->create_fs_state(dev->pctx, &st);
   }

   if (!dev->vp_blend_cso) {
      struct pipe_blend_state bs;
      memset(&bs, 0, sizeof(bs));
      bs.rt[0].colormask = PIPE_MASK_RGBA;
      dev->vp_blend_cso = dev->pctx->create_blend_state(dev->pctx, &bs);
   }
   if (!dev->vp_dsa_cso) {
      struct pipe_depth_stencil_alpha_state ds;
      memset(&ds, 0, sizeof(ds));
      dev->vp_dsa_cso = dev->pctx->create_depth_stencil_alpha_state(dev->pctx, &ds);
   }
   if (!dev->vp_rast_cso) {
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
      dev->vp_rast_cso = dev->pctx->create_rasterizer_state(dev->pctx, &rs);
   }
   if (!dev->vp_linear_sampler_cso) {
      struct pipe_sampler_state ss;
      memset(&ss, 0, sizeof(ss));
      ss.wrap_s = PIPE_TEX_WRAP_CLAMP_TO_EDGE;
      ss.wrap_t = PIPE_TEX_WRAP_CLAMP_TO_EDGE;
      ss.wrap_r = PIPE_TEX_WRAP_CLAMP_TO_EDGE;
      ss.min_img_filter = PIPE_TEX_FILTER_LINEAR;
      ss.mag_img_filter = PIPE_TEX_FILTER_LINEAR;
      ss.min_mip_filter = PIPE_TEX_MIPFILTER_NONE;
      ss.max_lod = 0.0f;
      dev->vp_linear_sampler_cso = dev->pctx->create_sampler_state(dev->pctx, &ss);
   }

   return dev->vp_vs_cso && dev->vp_yuv_to_rgb_fs_cso &&
          dev->vp_rgb_to_yuv_fs_cso && dev->vp_copy_fs_cso &&
          dev->vp_clear_fs_cso && dev->vp_blend_cso &&
          dev->vp_dsa_cso && dev->vp_rast_cso && dev->vp_linear_sampler_cso;
}

enum vp_transfer {
   VP_XFER_G22 = 0,
   VP_XFER_G10 = 1,
   VP_XFER_G2084 = 2,
   VP_XFER_GHLG = 3,
};

struct vp_cs_info {
   bool is_ycbcr;
   bool full_range;
   int standard;   /* 601, 709, or 2020 */
   int primaries;  /* 709 or 2020 */
   enum vp_transfer xfer;
   bool valid;
};

/* Exact classification of WDK D3DDDI_COLOR_SPACE_TYPE (d3dukmdt.h values 0..24). */
static struct vp_cs_info
vp_classify_cs1(UINT cs)
{
   struct vp_cs_info ci;
   memset(&ci, 0, sizeof(ci));
   ci.valid = true;
   switch (cs) {
   case 0u:  /* RGB_FULL_G22_NONE_P709 */
      ci.is_ycbcr = false; ci.full_range = true;  ci.standard = 709;  ci.primaries = 709;  ci.xfer = VP_XFER_G22;   break;
   case 1u:  /* RGB_FULL_G10_NONE_P709 (linear scRGB) */
      ci.is_ycbcr = false; ci.full_range = true;  ci.standard = 709;  ci.primaries = 709;  ci.xfer = VP_XFER_G10;   break;
   case 2u:  /* RGB_STUDIO_G22_NONE_P709 */
      ci.is_ycbcr = false; ci.full_range = false; ci.standard = 709;  ci.primaries = 709;  ci.xfer = VP_XFER_G22;   break;
   case 3u:  /* RGB_STUDIO_G22_NONE_P2020 */
      ci.is_ycbcr = false; ci.full_range = false; ci.standard = 2020; ci.primaries = 2020; ci.xfer = VP_XFER_G22;   break;
   case 5u:  /* YCBCR_FULL_G22_NONE_P709_X601 (JPEG) */
      ci.is_ycbcr = true;  ci.full_range = true;  ci.standard = 601;  ci.primaries = 709;  ci.xfer = VP_XFER_G22;   break;
   case 6u:  /* YCBCR_STUDIO_G22_LEFT_P601 */
      ci.is_ycbcr = true;  ci.full_range = false; ci.standard = 601;  ci.primaries = 709;  ci.xfer = VP_XFER_G22;   break;
   case 7u:  /* YCBCR_FULL_G22_LEFT_P601 */
      ci.is_ycbcr = true;  ci.full_range = true;  ci.standard = 601;  ci.primaries = 709;  ci.xfer = VP_XFER_G22;   break;
   case 8u:  /* YCBCR_STUDIO_G22_LEFT_P709 */
      ci.is_ycbcr = true;  ci.full_range = false; ci.standard = 709;  ci.primaries = 709;  ci.xfer = VP_XFER_G22;   break;
   case 9u:  /* YCBCR_FULL_G22_LEFT_P709 */
      ci.is_ycbcr = true;  ci.full_range = true;  ci.standard = 709;  ci.primaries = 709;  ci.xfer = VP_XFER_G22;   break;
   case 10u: /* YCBCR_STUDIO_G22_LEFT_P2020 */
      ci.is_ycbcr = true;  ci.full_range = false; ci.standard = 2020; ci.primaries = 2020; ci.xfer = VP_XFER_G22;   break;
   case 11u: /* YCBCR_FULL_G22_LEFT_P2020 */
      ci.is_ycbcr = true;  ci.full_range = true;  ci.standard = 2020; ci.primaries = 2020; ci.xfer = VP_XFER_G22;   break;
   case 12u: /* RGB_FULL_G2084_NONE_P2020 */
      ci.is_ycbcr = false; ci.full_range = true;  ci.standard = 2020; ci.primaries = 2020; ci.xfer = VP_XFER_G2084; break;
   case 13u: /* YCBCR_STUDIO_G2084_LEFT_P2020 */
      ci.is_ycbcr = true;  ci.full_range = false; ci.standard = 2020; ci.primaries = 2020; ci.xfer = VP_XFER_G2084; break;
   case 14u: /* RGB_STUDIO_G2084_NONE_P2020 */
      ci.is_ycbcr = false; ci.full_range = false; ci.standard = 2020; ci.primaries = 2020; ci.xfer = VP_XFER_G2084; break;
   case 15u: /* YCBCR_STUDIO_G22_TOPLEFT_P2020 */
      ci.is_ycbcr = true;  ci.full_range = false; ci.standard = 2020; ci.primaries = 2020; ci.xfer = VP_XFER_G22;   break;
   case 16u: /* YCBCR_STUDIO_G2084_TOPLEFT_P2020 (HDR10 PQ) */
      ci.is_ycbcr = true;  ci.full_range = false; ci.standard = 2020; ci.primaries = 2020; ci.xfer = VP_XFER_G2084; break;
   case 17u: /* RGB_FULL_G22_NONE_P2020 */
      ci.is_ycbcr = false; ci.full_range = true;  ci.standard = 2020; ci.primaries = 2020; ci.xfer = VP_XFER_G22;   break;
   case 18u: /* YCBCR_STUDIO_GHLG_TOPLEFT_P2020 */
      ci.is_ycbcr = true;  ci.full_range = false; ci.standard = 2020; ci.primaries = 2020; ci.xfer = VP_XFER_GHLG;  break;
   case 19u: /* YCBCR_FULL_GHLG_TOPLEFT_P2020 */
      ci.is_ycbcr = true;  ci.full_range = true;  ci.standard = 2020; ci.primaries = 2020; ci.xfer = VP_XFER_GHLG;  break;
   case 20u: /* RGB_STUDIO_G24_NONE_P709 */
      ci.is_ycbcr = false; ci.full_range = false; ci.standard = 709;  ci.primaries = 709;  ci.xfer = VP_XFER_G22;   break;
   case 21u: /* RGB_STUDIO_G24_NONE_P2020 */
      ci.is_ycbcr = false; ci.full_range = false; ci.standard = 2020; ci.primaries = 2020; ci.xfer = VP_XFER_G22;   break;
   case 22u: /* YCBCR_STUDIO_G24_LEFT_P709 */
      ci.is_ycbcr = true;  ci.full_range = false; ci.standard = 709;  ci.primaries = 709;  ci.xfer = VP_XFER_G22;   break;
   case 23u: /* YCBCR_STUDIO_G24_LEFT_P2020 */
      ci.is_ycbcr = true;  ci.full_range = false; ci.standard = 2020; ci.primaries = 2020; ci.xfer = VP_XFER_G22;   break;
   case 24u: /* YCBCR_STUDIO_G24_TOPLEFT_P2020 */
      ci.is_ycbcr = true;  ci.full_range = false; ci.standard = 2020; ci.primaries = 2020; ci.xfer = VP_XFER_G22;   break;
   default:
      ci.valid = false;
      break;
   }
   return ci;
}

static struct vp_cs_info
vp_resolve_stream_cs(const struct aurora_video_processor_stream_state *st,
                     uint32_t src_h, bool is_ycbcr)
{
   if (st->cs1_set) {
      struct vp_cs_info ci = vp_classify_cs1((UINT)st->cs1);
      if (ci.valid)
         return ci;
   }
   struct vp_cs_info ci;
   memset(&ci, 0, sizeof(ci));
   ci.valid = true;
   ci.is_ycbcr = is_ycbcr;
   ci.primaries = 709;
   ci.xfer = VP_XFER_G22;
   if (st->cs_set) {
      ci.standard = st->cs.YCbCr_Matrix ? 709 : 601;
      ci.full_range = is_ycbcr
         ? (st->cs.Nominal_Range == D3D11_1DDI_VIDEO_PROCESSOR_NOMINAL_RANGE_0_255)
         : (st->cs.RGB_Range == 0u);
   } else {
      ci.standard = is_ycbcr ? ((src_h >= 720u) ? 709 : 601) : 709;
      ci.full_range = !is_ycbcr;
   }
   return ci;
}

static struct vp_cs_info
vp_resolve_output_cs(const struct aurora_video_processor *vp,
                     uint32_t dst_h, DXGI_FORMAT dst_fmt, bool is_ycbcr)
{
   if (vp->output_cs1_set) {
      struct vp_cs_info ci = vp_classify_cs1((UINT)vp->output_cs1);
      if (ci.valid)
         return ci;
   }
   struct vp_cs_info ci;
   memset(&ci, 0, sizeof(ci));
   ci.valid = true;
   ci.is_ycbcr = is_ycbcr;
   ci.primaries = 709;
   ci.xfer = (!is_ycbcr && dst_fmt == DXGI_FORMAT_R16G16B16A16_FLOAT)
                ? VP_XFER_G10 : VP_XFER_G22;
   if (vp->output_cs_set) {
      ci.standard = vp->output_cs.YCbCr_Matrix ? 709 : 601;
      ci.full_range = is_ycbcr
         ? (vp->output_cs.Nominal_Range == D3D11_1DDI_VIDEO_PROCESSOR_NOMINAL_RANGE_0_255)
         : (vp->output_cs.RGB_Range == 0u);
   } else {
      ci.standard = is_ycbcr ? ((dst_h >= 720u) ? 709 : 601) : 709;
      ci.full_range = !is_ycbcr;
   }
   return ci;
}

static void
vp_select_yuv_to_rgb_matrix_cs(const struct vp_cs_info *in_cs,
                               bool dst_studio_rgb, float rows[3][4])
{
   static const float k709Studio[3][4] = {
      { 1.164384f,  0.000000f,  1.792741f, -0.972945f },
      { 1.164384f, -0.213249f, -0.532909f,  0.301483f },
      { 1.164384f,  2.112402f,  0.000000f, -1.133402f },
   };
   static const float k709Full[3][4] = {
      { 1.000000f,  0.000000f,  1.574800f, -0.790488f },
      { 1.000000f, -0.187324f, -0.468124f,  0.329009f },
      { 1.000000f,  1.855600f,  0.000000f, -0.931438f },
   };
   static const float k601Studio[3][4] = {
      { 1.164384f,  0.000000f,  1.596027f, -0.874202f },
      { 1.164384f, -0.391762f, -0.812968f,  0.531668f },
      { 1.164384f,  2.017232f,  0.000000f, -1.085631f },
   };
   static const float k601Full[3][4] = {
      { 1.000000f,  0.000000f,  1.402000f, -0.703749f },
      { 1.000000f, -0.344136f, -0.714136f,  0.531211f },
      { 1.000000f,  1.772000f,  0.000000f, -0.889475f },
   };
   static const float k2020Studio[3][4] = {
      { 1.164384f,  0.000000f,  1.678674f, -0.915688f },
      { 1.164384f, -0.187326f, -0.650424f,  0.347459f },
      { 1.164384f,  2.141772f,  0.000000f, -1.148145f },
   };
   static const float k2020Full[3][4] = {
      { 1.000000f,  0.000000f,  1.474600f, -0.740191f },
      { 1.000000f, -0.164553f, -0.571353f,  0.369396f },
      { 1.000000f,  1.881400f,  0.000000f, -0.944389f },
   };

   const float (*src)[4] = k709Studio;
   if (in_cs->standard == 601)
      src = in_cs->full_range ? k601Full : k601Studio;
   else if (in_cs->standard == 2020)
      src = in_cs->full_range ? k2020Full : k2020Studio;
   else
      src = in_cs->full_range ? k709Full : k709Studio;
   memcpy(rows, src, sizeof(float) * 12u);

   if (dst_studio_rgb) {
      const float s = 219.0f / 255.0f;
      const float b = 16.0f / 255.0f;
      for (int r = 0; r < 3; ++r) {
         rows[r][0] *= s;
         rows[r][1] *= s;
         rows[r][2] *= s;
         rows[r][3] = rows[r][3] * s + b;
      }
   }
}

static void
vp_select_rgb_to_yuv_matrix_cs(const struct vp_cs_info *out_cs,
                               float y_row[4], float cb_row[4], float cr_row[4])
{
   static const float k709Studio[3][4] = {
      {  0.182586f,  0.614231f,  0.062007f, 0.062745f },
      { -0.100644f, -0.338572f,  0.439216f, 0.501961f },
      {  0.439216f, -0.398942f, -0.040274f, 0.501961f },
   };
   static const float k709Full[3][4] = {
      {  0.212600f,  0.715200f,  0.072200f, 0.000000f },
      { -0.114572f, -0.385428f,  0.500000f, 0.501961f },
      {  0.500000f, -0.454153f, -0.045847f, 0.501961f },
   };
   static const float k601Studio[3][4] = {
      {  0.256788f,  0.504129f,  0.097906f, 0.062745f },
      { -0.148223f, -0.290993f,  0.439216f, 0.501961f },
      {  0.439216f, -0.367788f, -0.071427f, 0.501961f },
   };
   static const float k601Full[3][4] = {
      {  0.299000f,  0.587000f,  0.114000f, 0.000000f },
      { -0.168736f, -0.331264f,  0.500000f, 0.501961f },
      {  0.500000f, -0.418688f, -0.081312f, 0.501961f },
   };
   static const float k2020Studio[3][4] = {
      {  0.225613f,  0.582282f,  0.050928f, 0.062745f },
      { -0.122176f, -0.315316f,  0.437492f, 0.501961f },
      {  0.437492f, -0.402312f, -0.035180f, 0.501961f },
   };
   static const float k2020Full[3][4] = {
      {  0.262700f,  0.678000f,  0.059300f, 0.000000f },
      { -0.139630f, -0.360370f,  0.500000f, 0.501961f },
      {  0.500000f, -0.459786f, -0.040214f, 0.501961f },
   };

   const float (*src)[4] = k709Studio;
   if (out_cs->standard == 601)
      src = out_cs->full_range ? k601Full : k601Studio;
   else if (out_cs->standard == 2020)
      src = out_cs->full_range ? k2020Full : k2020Studio;
   else
      src = out_cs->full_range ? k709Full : k709Studio;
   memcpy(y_row, src[0], sizeof(float) * 4u);
   memcpy(cb_row, src[1], sizeof(float) * 4u);
   memcpy(cr_row, src[2], sizeof(float) * 4u);
}

static void
vp_select_gamut_matrix(int src_prim, int dst_prim, float mat[3][4])
{
   static const float kIdentity[3][4] = {
      { 1.0f, 0.0f, 0.0f, 0.0f },
      { 0.0f, 1.0f, 0.0f, 0.0f },
      { 0.0f, 0.0f, 1.0f, 0.0f },
   };
   static const float k2020To709[3][4] = {
      {  1.660491f, -0.587641f, -0.072850f, 0.0f },
      { -0.124550f,  1.132900f, -0.008349f, 0.0f },
      { -0.018151f, -0.100579f,  1.118730f, 0.0f },
   };
   static const float k709To2020[3][4] = {
      { 0.627404f, 0.329283f, 0.043313f, 0.0f },
      { 0.069097f, 0.919540f, 0.011362f, 0.0f },
      { 0.016391f, 0.088013f, 0.895595f, 0.0f },
   };
   if (src_prim == 2020 && dst_prim == 709)
      memcpy(mat, k2020To709, sizeof(k2020To709));
   else if (src_prim == 709 && dst_prim == 2020)
      memcpy(mat, k709To2020, sizeof(k709To2020));
   else
      memcpy(mat, kIdentity, sizeof(kIdentity));
}

/* Compute 2x3 affine texture coordinate transform mapping destination quad
 * UV (x, y) in [0, 1]^2 to source texture UV (u, v) applying D3D11 crop,
 * clockwise rotation (0/90/180/270), and horizontal/vertical mirror. */
static void
vp_compute_uv_affine(const RECT *srect, uint32_t src_w, uint32_t src_h,
                     bool mirror_enable, bool flip_h, bool flip_v,
                     bool rotation_enable, D3D11_1DDI_VIDEO_PROCESSOR_ROTATION rot,
                     float u_vec[4], float v_vec[4])
{
   float a_dx = 1.0f, a_dy = 0.0f, a_off = 0.0f;
   float b_dx = 0.0f, b_dy = 1.0f, b_off = 0.0f;
   if (rotation_enable) {
      switch (rot) {
      case D3D11_1DDI_VIDEO_PROCESSOR_ROTATION_90:
         a_dx =  0.0f; a_dy =  1.0f; a_off = 0.0f;
         b_dx = -1.0f; b_dy =  0.0f; b_off = 1.0f;
         break;
      case D3D11_1DDI_VIDEO_PROCESSOR_ROTATION_180:
         a_dx = -1.0f; a_dy =  0.0f; a_off = 1.0f;
         b_dx =  0.0f; b_dy = -1.0f; b_off = 1.0f;
         break;
      case D3D11_1DDI_VIDEO_PROCESSOR_ROTATION_270:
         a_dx =  0.0f; a_dy = -1.0f; a_off = 1.0f;
         b_dx =  1.0f; b_dy =  0.0f; b_off = 0.0f;
         break;
      default:
         break;
      }
   }
   if (mirror_enable && flip_h) {
      a_dx = -a_dx; a_dy = -a_dy; a_off = 1.0f - a_off;
   }
   if (mirror_enable && flip_v) {
      b_dx = -b_dx; b_dy = -b_dy; b_off = 1.0f - b_off;
   }

   float su0 = (float)srect->left / (float)src_w;
   float sv0 = (float)srect->top / (float)src_h;
   float sdu = (float)(srect->right - srect->left) / (float)src_w;
   float sdv = (float)(srect->bottom - srect->top) / (float)src_h;

   u_vec[0] = a_dx * sdu;
   u_vec[1] = a_dy * sdu;
   u_vec[2] = su0 + a_off * sdu;
   u_vec[3] = 0.0f;

   v_vec[0] = b_dx * sdv;
   v_vec[1] = b_dy * sdv;
   v_vec[2] = sv0 + b_off * sdv;
   v_vec[3] = 0.0f;
}

static bool
vp_check_format_conversion(DXGI_FORMAT in_fmt, UINT in_cs_raw,
                           DXGI_FORMAT out_fmt, UINT out_cs_raw)
{
   if (!vp_format_supported(in_fmt) || !vp_format_supported(out_fmt))
      return false;
   struct vp_cs_info in_cs = vp_classify_cs1(in_cs_raw);
   struct vp_cs_info out_cs = vp_classify_cs1(out_cs_raw);
   if (!in_cs.valid || !out_cs.valid)
      return false;
   bool in_yuv = aurora_is_planar_yuv_format(in_fmt);
   bool out_yuv = aurora_is_planar_yuv_format(out_fmt);
   if (in_cs.is_ycbcr != in_yuv || out_cs.is_ycbcr != out_yuv)
      return false;

   if (in_yuv && !out_yuv) {
      /* YUV -> RGB supports SDR (601/709/2020), HDR10 PQ, and HLG to sRGB,
       * linear scRGB (RGBA16F), and HDR10 PQ RGB targets. */
      return out_cs.xfer != VP_XFER_GHLG;
   }
   if (in_yuv && out_yuv) {
      /* YUV -> YUV supports scaling/crop/mirror/rotation without cross-space CSC. */
      return in_cs.xfer == out_cs.xfer &&
             in_cs.standard == out_cs.standard &&
             in_cs.full_range == out_cs.full_range;
   }
   if (!in_yuv && !out_yuv) {
      /* RGB -> RGB supports scaling/crop/mirror/rotation within same space. */
      return in_cs.xfer == out_cs.xfer &&
             in_cs.primaries == out_cs.primaries &&
             in_cs.full_range == out_cs.full_range;
   }
   /* RGB -> YUV supports full-range SDR same-primaries conversion. */
   return in_cs.full_range &&
          in_cs.xfer == VP_XFER_G22 && out_cs.xfer == VP_XFER_G22 &&
          in_cs.primaries == out_cs.primaries;
}

static struct pipe_sampler_view *
vp_create_2d_slice_view_locked(struct aurora_device *dev,
                               struct pipe_resource *prsrc,
                               UINT level, UINT slice)
{
   struct pipe_sampler_view templ;
   memset(&templ, 0, sizeof(templ));
   templ.target = PIPE_TEXTURE_2D;
   templ.format = prsrc->format;
   templ.swizzle_r = PIPE_SWIZZLE_X;
   templ.swizzle_g = PIPE_SWIZZLE_Y;
   templ.swizzle_b = PIPE_SWIZZLE_Z;
   templ.swizzle_a = PIPE_SWIZZLE_W;
   templ.u.tex.first_level = level;
   templ.u.tex.last_level = level;
   templ.u.tex.first_layer = slice;
   templ.u.tex.last_layer = slice;
   return dev->pctx->create_sampler_view(dev->pctx, prsrc, &templ);
}

/* Clip caller-supplied destination rect into target_rect and proportionally
 * adjust source rect in 64-bit arithmetic so extreme LONG coordinates in
 * st->dst_rect cannot overflow signed 32-bit subtraction and negative scrolled
 * coordinates never reach pipe_context::blit(). */
static bool
vp_clip_blit_rects(const RECT *srect, const RECT *drect, const RECT *target,
                   RECT *cs_out, RECT *cd_out)
{
   int64_t cd_left = MAX2((int64_t)drect->left, (int64_t)target->left);
   int64_t cd_top = MAX2((int64_t)drect->top, (int64_t)target->top);
   int64_t cd_right = MIN2((int64_t)drect->right, (int64_t)target->right);
   int64_t cd_bottom = MIN2((int64_t)drect->bottom, (int64_t)target->bottom);
   if (cd_right <= cd_left || cd_bottom <= cd_top)
      return false;

   int64_t dw_orig = (int64_t)drect->right - (int64_t)drect->left;
   int64_t dh_orig = (int64_t)drect->bottom - (int64_t)drect->top;
   int64_t sw_orig = (int64_t)srect->right - (int64_t)srect->left;
   int64_t sh_orig = (int64_t)srect->bottom - (int64_t)srect->top;
   if (dw_orig <= 0 || dh_orig <= 0 || sw_orig <= 0 || sh_orig <= 0)
      return false;

   int64_t off_l = cd_left - (int64_t)drect->left;
   int64_t off_t = cd_top - (int64_t)drect->top;
   int64_t off_r = cd_right - (int64_t)drect->left;
   int64_t off_b = cd_bottom - (int64_t)drect->top;

   int64_t cs_left = (int64_t)srect->left + (off_l * sw_orig) / dw_orig;
   int64_t cs_top = (int64_t)srect->top + (off_t * sh_orig) / dh_orig;
   int64_t cs_right =
      (int64_t)srect->left + (off_r * sw_orig + dw_orig - 1) / dw_orig;
   int64_t cs_bottom =
      (int64_t)srect->top + (off_b * sh_orig + dh_orig - 1) / dh_orig;

   cs_left = CLAMP(cs_left, (int64_t)srect->left, (int64_t)srect->right);
   cs_top = CLAMP(cs_top, (int64_t)srect->top, (int64_t)srect->bottom);
   cs_right = CLAMP(cs_right, cs_left, (int64_t)srect->right);
   cs_bottom = CLAMP(cs_bottom, cs_top, (int64_t)srect->bottom);
   if (cs_right <= cs_left || cs_bottom <= cs_top)
      return false;

   cd_out->left = (LONG)cd_left;
   cd_out->top = (LONG)cd_top;
   cd_out->right = (LONG)cd_right;
   cd_out->bottom = (LONG)cd_bottom;
   cs_out->left = (LONG)cs_left;
   cs_out->top = (LONG)cs_top;
   cs_out->right = (LONG)cs_right;
   cs_out->bottom = (LONG)cs_bottom;
   return true;
}

static void
vp_draw_quad_pass_locked(struct aurora_device *dev,
                         struct pipe_resource *dst_prsrc, UINT dst_level,
                         UINT dst_slice, const RECT *dst_rect,
                         const RECT *scissor_rect, void *fs_cso,
                         struct pipe_sampler_view *views[2], UINT num_views,
                         const float *ubo_data, UINT ubo_bytes)
{
   UINT dw = u_minify(dst_prsrc->width0, dst_level);
   UINT dh = u_minify(dst_prsrc->height0, dst_level);

   struct pipe_scissor_state sc;
   sc.minx = (unsigned)CLAMP(scissor_rect->left, 0, (LONG)dw);
   sc.miny = (unsigned)CLAMP(scissor_rect->top, 0, (LONG)dh);
   sc.maxx = (unsigned)CLAMP(scissor_rect->right, 0, (LONG)dw);
   sc.maxy = (unsigned)CLAMP(scissor_rect->bottom, 0, (LONG)dh);
   if (sc.maxx <= sc.minx || sc.maxy <= sc.miny)
      return;

   struct pipe_framebuffer_state fb;
   memset(&fb, 0, sizeof(fb));
   fb.width = dw;
   fb.height = dh;
   fb.nr_cbufs = 1;
   fb.cbufs[0].texture = dst_prsrc;
   fb.cbufs[0].format = dst_prsrc->format;
   fb.cbufs[0].level = dst_level;
   fb.cbufs[0].first_layer = dst_slice;
   fb.cbufs[0].last_layer = dst_slice;
   dev->pctx->set_framebuffer_state(dev->pctx, &fb);

   float vx = (float)dst_rect->left;
   float vy = (float)dst_rect->top;
   float vw = (float)((int64_t)dst_rect->right - (int64_t)dst_rect->left);
   float vh = (float)((int64_t)dst_rect->bottom - (int64_t)dst_rect->top);
   struct pipe_viewport_state vp;
   memset(&vp, 0, sizeof(vp));
   vp.scale[0] = 0.5f * vw;
   vp.scale[1] = -0.5f * vh;
   vp.scale[2] = 1.0f;
   vp.translate[0] = vx + 0.5f * vw;
   vp.translate[1] = vy + 0.5f * vh;
   vp.translate[2] = 0.0f;
   vp.swizzle_x = PIPE_VIEWPORT_SWIZZLE_POSITIVE_X;
   vp.swizzle_y = PIPE_VIEWPORT_SWIZZLE_POSITIVE_Y;
   vp.swizzle_z = PIPE_VIEWPORT_SWIZZLE_POSITIVE_Z;
   vp.swizzle_w = PIPE_VIEWPORT_SWIZZLE_POSITIVE_W;
   dev->pctx->set_viewport_states(dev->pctx, 0, 1, &vp);
   dev->pctx->set_scissor_states(dev->pctx, 0, 1, &sc);

   bool suspended_predication = false;
   if (dev->predication_active && dev->pctx->render_condition) {
      dev->pctx->render_condition(dev->pctx, NULL, false,
                                  PIPE_RENDER_COND_NO_WAIT);
      suspended_predication = true;
   }

   void *saved_velems = dev->bound_velems_cso;
   void *saved_vs = dev->bound_vs_cso;
   void *saved_fs = dev->bound_fs_cso;
   void *saved_gs = dev->bound_gs_cso;
   void *saved_blend = dev->bound_blend_cso;
   void *saved_dsa = dev->bound_dsa_cso;
   void *saved_rast = dev->bound_rast_cso;

   aurora_bind_vs_locked(dev, dev->vp_vs_cso);
   aurora_bind_fs_locked(dev, fs_cso);
   aurora_bind_gs_locked(dev, NULL);
   if (dev->hs && dev->pctx->bind_tcs_state)
      dev->pctx->bind_tcs_state(dev->pctx, NULL);
   if (dev->ds && dev->pctx->bind_tes_state)
      dev->pctx->bind_tes_state(dev->pctx, NULL);
   aurora_bind_blend_locked(dev, dev->vp_blend_cso);
   aurora_bind_dsa_locked(dev, dev->vp_dsa_cso);
   aurora_bind_rast_locked(dev, dev->vp_rast_cso);
   aurora_bind_velems_locked(dev, dev->empty_velems_cso);
   bool sample_mask_changed = (dev->sample_mask != 0xffffffffu);
   if (sample_mask_changed)
      dev->pctx->set_sample_mask(dev->pctx, 0xffffffffu);

   if (num_views > 0u) {
      UINT prev_srvs = dev->bound_srv_count[AURORA_STAGE_PS];
      UINT unbind_srvs = (prev_srvs > num_views) ? (prev_srvs - num_views) : 0u;
      dev->pctx->set_sampler_views(dev->pctx, MESA_SHADER_FRAGMENT, 0,
                                   num_views, unbind_srvs, views);
      dev->pctx->bind_sampler_states(dev->pctx, MESA_SHADER_FRAGMENT, 0, 1,
                                     &dev->vp_linear_sampler_cso);
   }

   struct pipe_constant_buffer cb;
   memset(&cb, 0, sizeof(cb));
   cb.user_buffer = ubo_data;
   cb.buffer_size = ubo_bytes;
   dev->pctx->set_constant_buffer(dev->pctx, MESA_SHADER_FRAGMENT, 0, &cb);

   struct pipe_draw_info info;
   memset(&info, 0, sizeof(info));
   info.mode = MESA_PRIM_TRIANGLES;
   info.instance_count = 1;
   struct pipe_draw_start_count_bias draw = { .start = 0, .count = 3, .index_bias = 0 };
   dev->pctx->draw_vbo(dev->pctx, &info, 0, NULL, &draw, 1);
   dev->has_unflushed_work = true;

   /* Unbind temporary sampler views immediately and restore caller state. */
   if (num_views > 0u) {
      dev->pctx->set_sampler_views(dev->pctx, MESA_SHADER_FRAGMENT, 0, 0, num_views, NULL);
      dev->bound_srv_count[AURORA_STAGE_PS] = 0u;
      dev->srv_dirty[AURORA_STAGE_PS] = true;

      void *orig_samp0 = dev->bound_sampler_csos[AURORA_STAGE_PS][0];
      dev->pctx->bind_sampler_states(dev->pctx, MESA_SHADER_FRAGMENT, 0, 1, &orig_samp0);
   }

   if (dev->cb_res[AURORA_STAGE_PS][0] && dev->cb_res[AURORA_STAGE_PS][0]->cb_cpu) {
      dev->cb_bound_ver[AURORA_STAGE_PS][0] = 0u;
      dev->cb_dirty[AURORA_STAGE_PS] = true;
   } else {
      dev->pctx->set_constant_buffer(
         dev->pctx, MESA_SHADER_FRAGMENT, 0,
         dev->cbs[AURORA_STAGE_PS][0].buffer ? &dev->cbs[AURORA_STAGE_PS][0] : NULL);
   }

   aurora_bind_vs_locked(dev, saved_vs ? saved_vs : (dev->vs ? dev->vs->cso : NULL));
   aurora_bind_fs_locked(dev, saved_fs);
   aurora_bind_gs_locked(dev, saved_gs);
   if (dev->hs && dev->pctx->bind_tcs_state)
      dev->pctx->bind_tcs_state(dev->pctx, dev->hs->cso);
   if (dev->ds && dev->pctx->bind_tes_state)
      dev->pctx->bind_tes_state(dev->pctx, dev->ds->cso);
   aurora_bind_blend_locked(dev, saved_blend ? saved_blend : dev->default_blend_cso);
   aurora_bind_dsa_locked(dev, saved_dsa ? saved_dsa : dev->no_depth_dsa_cso);
   aurora_bind_rast_locked(dev, saved_rast ? saved_rast : dev->default_rast_cso);
   if (saved_velems)
      aurora_bind_velems_locked(dev, saved_velems);
   else
      dev->velems_dirty = true;
   if (sample_mask_changed)
      dev->pctx->set_sample_mask(dev->pctx, dev->sample_mask);
   if (dev->num_viewports > 0u)
      dev->pctx->set_viewport_states(dev->pctx, 0, dev->num_viewports, dev->viewports);
   if (dev->num_scissors > 0u) {
      dev->pctx->set_scissor_states(dev->pctx, 0, dev->num_scissors, dev->scissors);
   } else {
      dev->pctx->set_scissor_states(dev->pctx, 0, 1, &dev->scissors[0]);
      dev->scissor_dirty = true;
   }
   if (suspended_predication && dev->pctx->render_condition) {
      dev->pctx->render_condition(
         dev->pctx,
         dev->predication_query ? dev->predication_query->pq : NULL,
         dev->predication_value, PIPE_RENDER_COND_NO_WAIT);
   }
   dev->fb_dirty = true;
}

static SIZE_T APIENTRY
video_CalcProcessorEnumSize(D3D10DDI_HDEVICE hDevice,
                            const D3D11_1DDIARG_CREATEVIDEOPROCESSORENUM *args)
{
   (void)hDevice; (void)args;
   return sizeof(struct aurora_video_processor_enum);
}

static HRESULT APIENTRY
video_CreateProcessorEnum(D3D10DDI_HDEVICE hDevice,
                          const D3D11_1DDIARG_CREATEVIDEOPROCESSORENUM *args,
                          D3D11_1DDI_HVIDEOPROCESSORENUM hEnum,
                          D3D11_1DDI_HRTVIDEOPROCESSORENUM hRuntimeEnum)
{
   (void)hDevice; (void)hRuntimeEnum;
   if (!args || !hEnum.pDrvPrivate)
      return E_INVALIDARG;
   struct aurora_video_processor_enum *en =
      (struct aurora_video_processor_enum *)hEnum.pDrvPrivate;
   memset(en, 0, sizeof(*en));
   en->desc = args->Desc;
   return S_OK;
}

static void APIENTRY
video_DestroyProcessorEnum(D3D10DDI_HDEVICE hDevice,
                           D3D11_1DDI_HVIDEOPROCESSORENUM hEnum)
{
   (void)hDevice;
   if (hEnum.pDrvPrivate)
      memset(hEnum.pDrvPrivate, 0, sizeof(struct aurora_video_processor_enum));
}

static void APIENTRY
video_CheckProcessorFormat(D3D10DDI_HDEVICE hDevice,
                           D3D11_1DDI_HVIDEOPROCESSORENUM hEnum,
                           DXGI_FORMAT format, UINT *flags)
{
   (void)hDevice; (void)hEnum;
   if (!flags)
      return;
   if (vp_format_supported(format)) {
      *flags = D3D11_1DDI_VIDEO_PROCESSOR_FORMAT_SUPPORT_INPUT |
               D3D11_1DDI_VIDEO_PROCESSOR_FORMAT_SUPPORT_OUTPUT;
   } else {
      *flags = 0u;
   }
}

static void APIENTRY
video_GetProcessorCaps(D3D10DDI_HDEVICE hDevice,
                       D3D11_1DDI_HVIDEOPROCESSORENUM hEnum,
                       D3D11_1DDI_VIDEO_PROCESSOR_CAPS *caps)
{
   (void)hDevice; (void)hEnum;
   if (!caps)
      return;
   memset(caps, 0, sizeof(*caps));
   caps->DeviceCaps =
      D3D11_1DDI_VIDEO_PROCESSOR_DEVICE_CAPS_RGB_RANGE_CONVERSION |
      D3D11_1DDI_VIDEO_PROCESSOR_DEVICE_CAPS_YCbCr_MATRIX_CONVERSION |
      D3D11_1DDI_VIDEO_PROCESSOR_DEVICE_CAPS_NOMINAL_RANGE;
   caps->FeatureCaps = D3D11_1DDI_VIDEO_PROCESSOR_FEATURE_CAPS_ROTATION;
#if D3D11DDI_MINOR_HEADER_VERSION >= 5
   caps->FeatureCaps |= D3D11_1DDI_VIDEO_PROCESSOR_FEATURE_CAPS_MIRROR;
#endif
   caps->RateConversionCapsCount = 1u;
   caps->MaxInputStreams = AURORA_VP_MAX_STREAMS;
   caps->MaxStreamStates = AURORA_VP_MAX_STREAMS;
}

static void APIENTRY
video_GetRateConversionCaps(D3D10DDI_HDEVICE hDevice,
                            D3D11_1DDI_HVIDEOPROCESSORENUM hEnum, UINT index,
                            D3D11_1DDI_VIDEO_PROCESSOR_RATE_CONVERSION_CAPS *caps)
{
   (void)hDevice; (void)hEnum; (void)index;
   if (!caps)
      return;
   memset(caps, 0, sizeof(*caps));
   caps->ConversionCaps = D3D11_1DDI_VIDEO_PROCESSOR_CONVERSION_CAPS_DEINTERLACE_BOB;
}

static void APIENTRY
video_GetCustomRate(D3D10DDI_HDEVICE hDevice,
                    D3D11_1DDI_HVIDEOPROCESSORENUM hEnum,
                    UINT rateIndex, UINT customRateIndex,
                    D3D11_1DDI_VIDEO_PROCESSOR_CUSTOM_RATE *rate)
{
   (void)hDevice; (void)hEnum; (void)rateIndex; (void)customRateIndex;
   if (rate) memset(rate, 0, sizeof(*rate));
}

static void APIENTRY
video_GetFilterRange(D3D10DDI_HDEVICE hDevice,
                     D3D11_1DDI_HVIDEOPROCESSORENUM hEnum,
                     D3D11_1DDI_VIDEO_PROCESSOR_FILTER filter,
                     D3D11_1DDI_VIDEO_PROCESSOR_FILTER_RANGE *range)
{
   (void)hDevice; (void)hEnum; (void)filter;
   if (range) memset(range, 0, sizeof(*range));
}

static SIZE_T APIENTRY
video_CalcProcessorSize(D3D10DDI_HDEVICE hDevice,
                        const D3D11_1DDIARG_CREATEVIDEOPROCESSOR *args)
{
   (void)hDevice; (void)args;
   return sizeof(struct aurora_video_processor);
}

static HRESULT APIENTRY
video_CreateProcessor(D3D10DDI_HDEVICE hDevice,
                      const D3D11_1DDIARG_CREATEVIDEOPROCESSOR *args,
                      D3D11_1DDI_HVIDEOPROCESSOR hProcessor,
                      D3D11_1DDI_HRTVIDEOPROCESSOR hRuntimeProcessor)
{
   (void)hDevice; (void)hRuntimeProcessor;
   if (!args || !hProcessor.pDrvPrivate || args->RateConversionCapsIndex != 0u)
      return E_INVALIDARG;
   struct aurora_video_processor *vp =
      (struct aurora_video_processor *)hProcessor.pDrvPrivate;
   memset(vp, 0, sizeof(*vp));
   vp->bg_rgba[3] = 1.0f;
   return S_OK;
}

static void APIENTRY
video_DestroyProcessor(D3D10DDI_HDEVICE hDevice,
                       D3D11_1DDI_HVIDEOPROCESSOR hProcessor)
{
   (void)hDevice;
   if (hProcessor.pDrvPrivate)
      memset(hProcessor.pDrvPrivate, 0, sizeof(struct aurora_video_processor));
}

static void APIENTRY
video_VpSetOutputTargetRect(D3D10DDI_HDEVICE d, D3D11_1DDI_HVIDEOPROCESSOR p,
                            BOOL e, const RECT *r)
{
   (void)d;
   struct aurora_video_processor *vp = (struct aurora_video_processor *)p.pDrvPrivate;
   if (!vp) return;
   vp->target_rect_enable = (e && r);
   if (vp->target_rect_enable)
      vp->target_rect = *r;
}

static void APIENTRY
video_VpSetOutputBgColor(D3D10DDI_HDEVICE d, D3D11_1DDI_HVIDEOPROCESSOR p,
                         BOOL y, const D3D11_1DDI_VIDEO_COLOR *c)
{
   (void)d;
   struct aurora_video_processor *vp = (struct aurora_video_processor *)p.pDrvPrivate;
   if (!vp || !c) return;
   vp->bg_ycbcr = (y != FALSE);
   if (y) {
      vp->bg_rgba[0] = c->YCbCr.Y;
      vp->bg_rgba[1] = c->YCbCr.Cb;
      vp->bg_rgba[2] = c->YCbCr.Cr;
      vp->bg_rgba[3] = c->YCbCr.A;
   } else {
      vp->bg_rgba[0] = c->RGBA.R;
      vp->bg_rgba[1] = c->RGBA.G;
      vp->bg_rgba[2] = c->RGBA.B;
      vp->bg_rgba[3] = c->RGBA.A;
   }
}

static void APIENTRY
video_VpSetOutputCS(D3D10DDI_HDEVICE d, D3D11_1DDI_HVIDEOPROCESSOR p,
                    const D3D11_1DDI_VIDEO_PROCESSOR_COLOR_SPACE *c)
{
   (void)d;
   struct aurora_video_processor *vp = (struct aurora_video_processor *)p.pDrvPrivate;
   if (!vp || !c) return;
   vp->output_cs_set = true;
   vp->output_cs = *c;
   vp->output_cs1_set = false;
}

static void APIENTRY video_VpSetOutputAlpha(D3D10DDI_HDEVICE d, D3D11_1DDI_HVIDEOPROCESSOR p, D3D11_1DDI_VIDEO_PROCESSOR_ALPHA_FILL_MODE m, UINT s) { (void)d;(void)p;(void)m;(void)s; }
static void APIENTRY video_VpSetOutputConstriction(D3D10DDI_HDEVICE d, D3D11_1DDI_HVIDEOPROCESSOR p, BOOL e, SIZE s) { (void)d;(void)p;(void)e;(void)s; }
static void APIENTRY video_VpSetOutputStereo(D3D10DDI_HDEVICE d, D3D11_1DDI_HVIDEOPROCESSOR p, BOOL e) { (void)d;(void)p;(void)e; }
static HRESULT APIENTRY video_VpSetOutputExt(D3D10DDI_HDEVICE d, D3D11_1DDI_HVIDEOPROCESSOR p, const GUID *g, UINT sz, void *data) { (void)d;(void)p;(void)g;(void)sz;(void)data; return E_NOTIMPL; }
static HRESULT APIENTRY video_VpGetOutputExt(D3D10DDI_HDEVICE d, D3D11_1DDI_HVIDEOPROCESSOR p, const GUID *g, UINT sz, void *data) { (void)d;(void)p;(void)g;(void)sz;(void)data; return E_NOTIMPL; }
static void APIENTRY video_VpSetStreamFrameFmt(D3D10DDI_HDEVICE d, D3D11_1DDI_HVIDEOPROCESSOR p, UINT s, D3D11_1DDI_VIDEO_FRAME_FORMAT f) { (void)d;(void)p;(void)s;(void)f; }

static void APIENTRY
video_VpSetStreamCS(D3D10DDI_HDEVICE d, D3D11_1DDI_HVIDEOPROCESSOR p, UINT s,
                    const D3D11_1DDI_VIDEO_PROCESSOR_COLOR_SPACE *c)
{
   (void)d;
   struct aurora_video_processor *vp = (struct aurora_video_processor *)p.pDrvPrivate;
   if (!vp || !c || s >= AURORA_VP_MAX_STREAMS) return;
   vp->streams[s].cs_set = true;
   vp->streams[s].cs = *c;
   vp->streams[s].cs1_set = false;
}

static void APIENTRY video_VpSetStreamOutRate(D3D10DDI_HDEVICE d, D3D11_1DDI_HVIDEOPROCESSOR p, UINT s, D3D11_1DDI_VIDEO_PROCESSOR_OUTPUT_RATE r, BOOL rep, const DXGI_RATIONAL *cr) { (void)d;(void)p;(void)s;(void)r;(void)rep;(void)cr; }

static void APIENTRY
video_VpSetStreamSrcRect(D3D10DDI_HDEVICE d, D3D11_1DDI_HVIDEOPROCESSOR p,
                         UINT s, BOOL e, const RECT *r)
{
   (void)d;
   struct aurora_video_processor *vp = (struct aurora_video_processor *)p.pDrvPrivate;
   if (!vp || s >= AURORA_VP_MAX_STREAMS) return;
   vp->streams[s].src_rect_enable = (e && r);
   if (vp->streams[s].src_rect_enable)
      vp->streams[s].src_rect = *r;
}

static void APIENTRY
video_VpSetStreamDstRect(D3D10DDI_HDEVICE d, D3D11_1DDI_HVIDEOPROCESSOR p,
                         UINT s, BOOL e, const RECT *r)
{
   (void)d;
   struct aurora_video_processor *vp = (struct aurora_video_processor *)p.pDrvPrivate;
   if (!vp || s >= AURORA_VP_MAX_STREAMS) return;
   vp->streams[s].dst_rect_enable = (e && r);
   if (vp->streams[s].dst_rect_enable)
      vp->streams[s].dst_rect = *r;
}

static void APIENTRY video_VpSetStreamAlpha(D3D10DDI_HDEVICE d, D3D11_1DDI_HVIDEOPROCESSOR p, UINT s, BOOL e, FLOAT a) { (void)d;(void)p;(void)s;(void)e;(void)a; }
static void APIENTRY video_VpSetStreamPalette(D3D10DDI_HDEVICE d, D3D11_1DDI_HVIDEOPROCESSOR p, UINT s, UINT c, const UINT *e) { (void)d;(void)p;(void)s;(void)c;(void)e; }
static void APIENTRY video_VpSetStreamPAR(D3D10DDI_HDEVICE d, D3D11_1DDI_HVIDEOPROCESSOR p, UINT s, BOOL e, const DXGI_RATIONAL *sr, const DXGI_RATIONAL *dr) { (void)d;(void)p;(void)s;(void)e;(void)sr;(void)dr; }
static void APIENTRY video_VpSetStreamLumaKey(D3D10DDI_HDEVICE d, D3D11_1DDI_HVIDEOPROCESSOR p, UINT s, BOOL e, FLOAT l, FLOAT u) { (void)d;(void)p;(void)s;(void)e;(void)l;(void)u; }
static void APIENTRY video_VpSetStreamStereo(D3D10DDI_HDEVICE d, D3D11_1DDI_HVIDEOPROCESSOR p, UINT s, BOOL e, D3D11_1DDI_VIDEO_PROCESSOR_STEREO_FORMAT f, BOOL l, BOOL b, D3D11_1DDI_VIDEO_PROCESSOR_STEREO_FLIP_MODE fl, int o) { (void)d;(void)p;(void)s;(void)e;(void)f;(void)l;(void)b;(void)fl;(void)o; }
static void APIENTRY video_VpSetStreamAutoProc(D3D10DDI_HDEVICE d, D3D11_1DDI_HVIDEOPROCESSOR p, UINT s, BOOL e) { (void)d;(void)p;(void)s;(void)e; }
static void APIENTRY video_VpSetStreamFilter(D3D10DDI_HDEVICE d, D3D11_1DDI_HVIDEOPROCESSOR p, UINT s, D3D11_1DDI_VIDEO_PROCESSOR_FILTER f, BOOL e, int l) { (void)d;(void)p;(void)s;(void)f;(void)e;(void)l; }

static void APIENTRY
video_VpSetStreamRotation(D3D10DDI_HDEVICE d, D3D11_1DDI_HVIDEOPROCESSOR p,
                          UINT s, BOOL e, D3D11_1DDI_VIDEO_PROCESSOR_ROTATION r)
{
   (void)d;
   struct aurora_video_processor *vp = (struct aurora_video_processor *)p.pDrvPrivate;
   if (!vp || s >= AURORA_VP_MAX_STREAMS) return;
   vp->streams[s].rotation_enable = (e != FALSE);
   vp->streams[s].rotation = r;
}

static HRESULT APIENTRY video_VpSetStreamExt(D3D10DDI_HDEVICE d, D3D11_1DDI_HVIDEOPROCESSOR p, UINT s, const GUID *g, UINT sz, void *data) { (void)d;(void)p;(void)s;(void)g;(void)sz;(void)data; return E_NOTIMPL; }
static HRESULT APIENTRY video_VpGetStreamExt(D3D10DDI_HDEVICE d, D3D11_1DDI_HVIDEOPROCESSOR p, UINT s, const GUID *g, UINT sz, void *data) { (void)d;(void)p;(void)s;(void)g;(void)sz;(void)data; return E_NOTIMPL; }

static void
vp_clear_target_bg_locked(struct aurora_device *dev,
                          const struct aurora_video_processor *vp,
                          struct aurora_resource *dst, UINT dst_mip,
                          UINT dst_slice, bool dst_is_yuv,
                          const RECT *target_rect)
{
   if (target_rect->right <= target_rect->left ||
       target_rect->bottom <= target_rect->top)
      return;
   if (!ensure_vp_pipeline_locked(dev))
      return;

   struct pipe_sampler_view *no_views[2] = { NULL, NULL };
   if (dst_is_yuv) {
      float y_val, cb_val, cr_val;
      if (vp->bg_ycbcr) {
         y_val = vp->bg_rgba[0];
         cb_val = vp->bg_rgba[1];
         cr_val = vp->bg_rgba[2];
      } else {
         struct vp_cs_info out_cs =
            vp_resolve_output_cs(vp, dst->height, dst->dxgi_format, true);
         float yr[4], cbr[4], crr[4];
         vp_select_rgb_to_yuv_matrix_cs(&out_cs, yr, cbr, crr);
         y_val = CLAMP(vp->bg_rgba[0] * yr[0] + vp->bg_rgba[1] * yr[1] +
                       vp->bg_rgba[2] * yr[2] + yr[3], 0.0f, 1.0f);
         cb_val = CLAMP(vp->bg_rgba[0] * cbr[0] + vp->bg_rgba[1] * cbr[1] +
                        vp->bg_rgba[2] * cbr[2] + cbr[3], 0.0f, 1.0f);
         cr_val = CLAMP(vp->bg_rgba[0] * crr[0] + vp->bg_rgba[1] * crr[1] +
                        vp->bg_rgba[2] * crr[2] + crr[3], 0.0f, 1.0f);
      }
      float y_col[4] = { y_val, 0.0f, 0.0f, 1.0f };
      vp_draw_quad_pass_locked(dev, dst->prsrc, dst_mip, dst_slice,
                               target_rect, target_rect,
                               dev->vp_clear_fs_cso, no_views, 0u,
                               y_col, sizeof(y_col));

      RECT uv_trect = {
         target_rect->left / 2, target_rect->top / 2,
         MAX2((target_rect->right + 1) / 2, target_rect->left / 2 + 1),
         MAX2((target_rect->bottom + 1) / 2, target_rect->top / 2 + 1),
      };
      float uv_col[4] = { cb_val, cr_val, 0.0f, 1.0f };
      vp_draw_quad_pass_locked(dev, dst->yuv_uv_prsrc, dst_mip, dst_slice,
                               &uv_trect, &uv_trect,
                               dev->vp_clear_fs_cso, no_views, 0u,
                               uv_col, sizeof(uv_col));
      dst->yuv_gpu_dirty = true;
      dst->yuv_ever_gpu_written = true;
      aurora_yuv_mark_slice_gpu_use_locked(dev, dst, dst_slice, 1u);
   } else {
      float rgba[4];
      if (!vp->bg_ycbcr) {
         memcpy(rgba, vp->bg_rgba, sizeof(rgba));
      } else {
         struct vp_cs_info bg_cs;
         memset(&bg_cs, 0, sizeof(bg_cs));
         bg_cs.is_ycbcr = true;
         bg_cs.full_range = false;
         bg_cs.standard = 709;
         bg_cs.primaries = 709;
         bg_cs.xfer = VP_XFER_G22;
         bg_cs.valid = true;
         float m[3][4];
         vp_select_yuv_to_rgb_matrix_cs(&bg_cs, false, m);
         rgba[0] = CLAMP(vp->bg_rgba[0] * m[0][0] + vp->bg_rgba[1] * m[0][1] +
                         vp->bg_rgba[2] * m[0][2] + m[0][3], 0.0f, 1.0f);
         rgba[1] = CLAMP(vp->bg_rgba[0] * m[1][0] + vp->bg_rgba[1] * m[1][1] +
                         vp->bg_rgba[2] * m[1][2] + m[1][3], 0.0f, 1.0f);
         rgba[2] = CLAMP(vp->bg_rgba[0] * m[2][0] + vp->bg_rgba[1] * m[2][1] +
                         vp->bg_rgba[2] * m[2][2] + m[2][3], 0.0f, 1.0f);
         rgba[3] = vp->bg_rgba[3];
      }
      vp_draw_quad_pass_locked(dev, dst->prsrc, dst_mip, dst_slice,
                               target_rect, target_rect,
                               dev->vp_clear_fs_cso, no_views, 0u,
                               rgba, sizeof(rgba));
   }
}

static HRESULT APIENTRY
video_VpBlt(D3D10DDI_HDEVICE hDevice, D3D11_1DDI_HVIDEOPROCESSOR hProcessor,
            D3D11_1DDI_HVIDEOPROCESSOROUTPUTVIEW hOutputView,
            UINT OutputFrame, UINT StreamCount,
            const D3D11_1DDI_VIDEO_PROCESSOR_STREAM *pStreams)
{
   (void)OutputFrame;
   struct aurora_device *dev = (struct aurora_device *)hDevice.pDrvPrivate;
   struct aurora_video_processor *vp = (struct aurora_video_processor *)hProcessor.pDrvPrivate;
   struct aurora_video_processor_output_view *ov =
      (struct aurora_video_processor_output_view *)hOutputView.pDrvPrivate;
   if (!dev || !dev->pctx || !vp || !ov || !ov->res || !ov->res->prsrc)
      return E_INVALIDARG;

   struct aurora_resource *dst = ov->res;
   UINT dst_slice = MIN2(ov->first_array_slice, MAX2(dst->array_size, 1u) - 1u);
   UINT dst_mip = MIN2(ov->mip_slice, MAX2(dst->mip_levels, 1u) - 1u);
   bool dst_is_yuv = aurora_is_planar_yuv_format(dst->dxgi_format);
   if (dst_is_yuv && !dst->yuv_uv_prsrc)
      return E_INVALIDARG;

   RECT target_rect = { 0, 0, (LONG)dst->width, (LONG)dst->height };
   if (vp->target_rect_enable) {
      target_rect.left = CLAMP(vp->target_rect.left, 0, (LONG)dst->width);
      target_rect.top = CLAMP(vp->target_rect.top, 0, (LONG)dst->height);
      target_rect.right = CLAMP(vp->target_rect.right, target_rect.left, (LONG)dst->width);
      target_rect.bottom = CLAMP(vp->target_rect.bottom, target_rect.top, (LONG)dst->height);
   }

   aurora_lock(dev);
   aurora_flush_pending_clears_for_res_locked(dev, dst);

   UINT count = MIN2(StreamCount, AURORA_VP_MAX_STREAMS);

   /* Determine whether any enabled stream completely covers target_rect; if not
    * (e.g. letterbox/pillarbox or 0 enabled streams), clear target_rect to
    * vp->bg_rgba first per D3D11 VideoProcessorBlt semantics. */
   bool full_cover = (target_rect.right <= target_rect.left ||
                      target_rect.bottom <= target_rect.top);
   for (UINT i = 0; !full_cover && i < count; ++i) {
      if (!pStreams || !pStreams[i].Enable || !pStreams[i].hInputSurface.pDrvPrivate)
         continue;
      struct aurora_video_processor_input_view *iv =
         (struct aurora_video_processor_input_view *)pStreams[i].hInputSurface.pDrvPrivate;
      struct aurora_resource *src = iv->res;
      if (!src || !src->prsrc)
         continue;
      bool src_is_yuv = aurora_is_planar_yuv_format(src->dxgi_format);
      if (src_is_yuv && !src->yuv_uv_prsrc)
         continue;
      const struct aurora_video_processor_stream_state *st = &vp->streams[i];
      RECT sr = { 0, 0, (LONG)src->width, (LONG)src->height };
      if (st->src_rect_enable) {
         sr.left = CLAMP(st->src_rect.left, 0, (LONG)src->width);
         sr.top = CLAMP(st->src_rect.top, 0, (LONG)src->height);
         sr.right = CLAMP(st->src_rect.right, sr.left, (LONG)src->width);
         sr.bottom = CLAMP(st->src_rect.bottom, sr.top, (LONG)src->height);
      }
      if (sr.right <= sr.left || sr.bottom <= sr.top)
         continue;
      RECT dr = st->dst_rect_enable ? st->dst_rect : target_rect;
      if (dr.right <= dr.left || dr.bottom <= dr.top)
         continue;
      if (dr.left <= target_rect.left && dr.top <= target_rect.top &&
          dr.right >= target_rect.right && dr.bottom >= target_rect.bottom) {
         full_cover = true;
         break;
      }
   }
   if (!full_cover)
      vp_clear_target_bg_locked(dev, vp, dst, dst_mip, dst_slice, dst_is_yuv, &target_rect);

   for (UINT i = 0; i < count; ++i) {
      if (!pStreams || !pStreams[i].Enable || !pStreams[i].hInputSurface.pDrvPrivate)
         continue;
      struct aurora_video_processor_input_view *iv =
         (struct aurora_video_processor_input_view *)pStreams[i].hInputSurface.pDrvPrivate;
      struct aurora_resource *src = iv->res;
      if (!src || !src->prsrc)
         continue;
      bool src_is_yuv = aurora_is_planar_yuv_format(src->dxgi_format);
      if (src_is_yuv && !src->yuv_uv_prsrc)
         continue;

      aurora_flush_pending_clears_for_res_locked(dev, src);

      UINT src_slice = MIN2(iv->first_array_slice, MAX2(src->array_size, 1u) - 1u);
      UINT src_mip = MIN2(iv->mip_slice, MAX2(src->mip_levels, 1u) - 1u);
      const struct aurora_video_processor_stream_state *st = &vp->streams[i];

      RECT srect = { 0, 0, (LONG)src->width, (LONG)src->height };
      if (st->src_rect_enable) {
         srect.left = CLAMP(st->src_rect.left, 0, (LONG)src->width);
         srect.top = CLAMP(st->src_rect.top, 0, (LONG)src->height);
         srect.right = CLAMP(st->src_rect.right, srect.left, (LONG)src->width);
         srect.bottom = CLAMP(st->src_rect.bottom, srect.top, (LONG)src->height);
      }
      RECT drect = target_rect;
      if (st->dst_rect_enable) {
         drect = st->dst_rect;
      }
      if (srect.right <= srect.left || srect.bottom <= srect.top ||
          drect.right <= drect.left || drect.bottom <= drect.top)
         continue;

      bool has_mirror = st->mirror_enable && (st->flip_h || st->flip_v);
      bool has_rot = st->rotation_enable &&
                     st->rotation != D3D11_1DDI_VIDEO_PROCESSOR_ROTATION_IDENTITY;
      bool has_transform = has_mirror || has_rot;

      if (src_is_yuv)
         aurora_yuv_mark_slice_gpu_use_locked(dev, src, src_slice, 1u);
      if (dst_is_yuv) {
         dst->yuv_ever_gpu_written = true;
         aurora_yuv_mark_slice_gpu_use_locked(dev, dst, dst_slice, 1u);
      }

      if (src_is_yuv && dst_is_yuv) {
         /* YUV -> YUV (NV12/P010 scaling/crop/mirror/rotation). */
         if (!has_transform) {
            RECT cs, cd;
            if (!vp_clip_blit_rects(&srect, &drect, &target_rect, &cs, &cd))
               continue;

            struct pipe_blit_info info;
            memset(&info, 0, sizeof(info));
            info.dst.resource = dst->prsrc;
            info.dst.level = dst_mip;
            info.dst.format = dst->prsrc->format;
            info.dst.box.x = cd.left;
            info.dst.box.y = cd.top;
            info.dst.box.z = (int)dst_slice;
            info.dst.box.width = cd.right - cd.left;
            info.dst.box.height = cd.bottom - cd.top;
            info.dst.box.depth = 1;
            info.src.resource = src->prsrc;
            info.src.level = src_mip;
            info.src.format = src->prsrc->format;
            info.src.box.x = cs.left;
            info.src.box.y = cs.top;
            info.src.box.z = (int)src_slice;
            info.src.box.width = cs.right - cs.left;
            info.src.box.height = cs.bottom - cs.top;
            info.src.box.depth = 1;
            info.mask = PIPE_MASK_RGBA;
            info.filter = PIPE_TEX_FILTER_LINEAR;
            info.scissor_enable = true;
            info.scissor.minx = (unsigned)target_rect.left;
            info.scissor.miny = (unsigned)target_rect.top;
            info.scissor.maxx = (unsigned)target_rect.right;
            info.scissor.maxy = (unsigned)target_rect.bottom;
            dev->pctx->blit(dev->pctx, &info);

            memset(&info, 0, sizeof(info));
            info.dst.resource = dst->yuv_uv_prsrc;
            info.dst.level = dst_mip;
            info.dst.format = dst->yuv_uv_prsrc->format;
            info.dst.box.x = cd.left / 2;
            info.dst.box.y = cd.top / 2;
            info.dst.box.z = (int)dst_slice;
            info.dst.box.width = MAX2((cd.right - cd.left + 1) / 2, 1);
            info.dst.box.height = MAX2((cd.bottom - cd.top + 1) / 2, 1);
            info.dst.box.depth = 1;
            info.src.resource = src->yuv_uv_prsrc;
            info.src.level = src_mip;
            info.src.format = src->yuv_uv_prsrc->format;
            info.src.box.x = cs.left / 2;
            info.src.box.y = cs.top / 2;
            info.src.box.z = (int)src_slice;
            info.src.box.width = MAX2((cs.right - cs.left + 1) / 2, 1);
            info.src.box.height = MAX2((cs.bottom - cs.top + 1) / 2, 1);
            info.src.box.depth = 1;
            info.mask = PIPE_MASK_RGBA;
            info.filter = PIPE_TEX_FILTER_LINEAR;
            info.scissor_enable = true;
            info.scissor.minx = (unsigned)(target_rect.left / 2);
            info.scissor.miny = (unsigned)(target_rect.top / 2);
            info.scissor.maxx = (unsigned)MAX2((target_rect.right + 1) / 2, 1);
            info.scissor.maxy = (unsigned)MAX2((target_rect.bottom + 1) / 2, 1);
            dev->pctx->blit(dev->pctx, &info);
            dev->has_unflushed_work = true;
         } else {
            if (!ensure_vp_pipeline_locked(dev)) {
               aurora_unlock(dev);
               return E_FAIL;
            }
            float copy_ubo[8];
            vp_compute_uv_affine(&srect, src->width, src->height,
                                 st->mirror_enable, st->flip_h, st->flip_v,
                                 st->rotation_enable, st->rotation,
                                 &copy_ubo[0], &copy_ubo[4]);
            struct pipe_sampler_view *yv[2] = {
               vp_create_2d_slice_view_locked(dev, src->prsrc, src_mip, src_slice),
               NULL,
            };
            if (yv[0]) {
               vp_draw_quad_pass_locked(dev, dst->prsrc, dst_mip, dst_slice,
                                        &drect, &target_rect,
                                        dev->vp_copy_fs_cso, yv, 1u,
                                        copy_ubo, sizeof(copy_ubo));
            }
            pipe_sampler_view_reference(&yv[0], NULL);

            RECT uv_drect = {
               drect.left / 2, drect.top / 2,
               (LONG)MAX2(((int64_t)drect.right + 1) / 2, (int64_t)(drect.left / 2) + 1),
               (LONG)MAX2(((int64_t)drect.bottom + 1) / 2, (int64_t)(drect.top / 2) + 1),
            };
            RECT uv_trect = {
               target_rect.left / 2, target_rect.top / 2,
               MAX2((target_rect.right + 1) / 2, target_rect.left / 2 + 1),
               MAX2((target_rect.bottom + 1) / 2, target_rect.top / 2 + 1),
            };
            struct pipe_sampler_view *uvv[2] = {
               vp_create_2d_slice_view_locked(dev, src->yuv_uv_prsrc, src_mip, src_slice),
               NULL,
            };
            if (uvv[0]) {
               vp_draw_quad_pass_locked(dev, dst->yuv_uv_prsrc, dst_mip, dst_slice,
                                        &uv_drect, &uv_trect,
                                        dev->vp_copy_fs_cso, uvv, 1u,
                                        copy_ubo, sizeof(copy_ubo));
            }
            pipe_sampler_view_reference(&uvv[0], NULL);
         }
         dst->yuv_gpu_dirty = true;
      } else if (!src_is_yuv && !dst_is_yuv) {
         /* RGB -> RGB linear GPU blit (or shader pass when mirrored/rotated). */
         if (!has_transform) {
            RECT cs, cd;
            if (!vp_clip_blit_rects(&srect, &drect, &target_rect, &cs, &cd))
               continue;

            struct pipe_blit_info info;
            memset(&info, 0, sizeof(info));
            info.dst.resource = dst->prsrc;
            info.dst.level = dst_mip;
            info.dst.format = util_format_linear(dst->prsrc->format);
            info.dst.box.x = cd.left;
            info.dst.box.y = cd.top;
            info.dst.box.z = (int)dst_slice;
            info.dst.box.width = cd.right - cd.left;
            info.dst.box.height = cd.bottom - cd.top;
            info.dst.box.depth = 1;
            info.src.resource = src->prsrc;
            info.src.level = src_mip;
            info.src.format = util_format_linear(src->prsrc->format);
            info.src.box.x = cs.left;
            info.src.box.y = cs.top;
            info.src.box.z = (int)src_slice;
            info.src.box.width = cs.right - cs.left;
            info.src.box.height = cs.bottom - cs.top;
            info.src.box.depth = 1;
            info.mask = PIPE_MASK_RGBA;
            info.filter = PIPE_TEX_FILTER_LINEAR;
            info.scissor_enable = true;
            info.scissor.minx = (unsigned)target_rect.left;
            info.scissor.miny = (unsigned)target_rect.top;
            info.scissor.maxx = (unsigned)target_rect.right;
            info.scissor.maxy = (unsigned)target_rect.bottom;
            dev->pctx->blit(dev->pctx, &info);
            dev->has_unflushed_work = true;
         } else {
            if (!ensure_vp_pipeline_locked(dev)) {
               aurora_unlock(dev);
               return E_FAIL;
            }
            float copy_ubo[8];
            vp_compute_uv_affine(&srect, src->width, src->height,
                                 st->mirror_enable, st->flip_h, st->flip_v,
                                 st->rotation_enable, st->rotation,
                                 &copy_ubo[0], &copy_ubo[4]);
            struct pipe_sampler_view *views[2] = {
               vp_create_2d_slice_view_locked(dev, src->prsrc, src_mip, src_slice),
               NULL,
            };
            if (views[0]) {
               vp_draw_quad_pass_locked(dev, dst->prsrc, dst_mip, dst_slice,
                                        &drect, &target_rect,
                                        dev->vp_copy_fs_cso, views, 1u,
                                        copy_ubo, sizeof(copy_ubo));
            }
            pipe_sampler_view_reference(&views[0], NULL);
         }
      } else if (src_is_yuv && !dst_is_yuv) {
         /* Planar YUV -> RGB GPU CSC (+ HDR EOTF / gamut / tone-map when needed). */
         if (!ensure_vp_pipeline_locked(dev)) {
            aurora_unlock(dev);
            return E_FAIL;
         }
         struct vp_cs_info in_cs = vp_resolve_stream_cs(st, src->height, true);
         struct vp_cs_info out_cs =
            vp_resolve_output_cs(vp, dst->height, dst->dxgi_format, false);
         bool need_hdr_shader =
            (in_cs.xfer != out_cs.xfer) ||
            (in_cs.primaries != out_cs.primaries) ||
            (out_cs.xfer == VP_XFER_G10);

         struct pipe_sampler_view *views[2] = {
            vp_create_2d_slice_view_locked(dev, src->prsrc, src_mip, src_slice),
            vp_create_2d_slice_view_locked(dev, src->yuv_uv_prsrc, src_mip, src_slice),
         };
         if (views[0] && views[1]) {
            if (need_hdr_shader) {
               if (!ensure_vp_hdr_fs_locked(dev)) {
                  pipe_sampler_view_reference(&views[0], NULL);
                  pipe_sampler_view_reference(&views[1], NULL);
                  aurora_unlock(dev);
                  return E_FAIL;
               }
               float ubo[40];
               memset(ubo, 0, sizeof(ubo));
               vp_compute_uv_affine(&srect, src->width, src->height,
                                    st->mirror_enable, st->flip_h, st->flip_v,
                                    st->rotation_enable, st->rotation,
                                    &ubo[0], &ubo[4]);
               vp_select_yuv_to_rgb_matrix_cs(&in_cs, false, (float (*)[4])&ubo[8]);
               vp_select_gamut_matrix(in_cs.primaries, out_cs.primaries,
                                      (float (*)[4])&ubo[20]);
               bool in_is_hdr = (in_cs.xfer == VP_XFER_G2084 || in_cs.xfer == VP_XFER_GHLG);
               ubo[32] = (in_cs.xfer == VP_XFER_G2084) ? 1.0f : 0.0f;
               ubo[33] = (in_cs.xfer == VP_XFER_GHLG) ? 1.0f : 0.0f;
               ubo[34] = (in_cs.xfer == VP_XFER_G22) ? 1.0f : 0.0f;
               ubo[36] = (out_cs.xfer == VP_XFER_G10) ? 1.0f : 0.0f;
               ubo[37] = (out_cs.xfer == VP_XFER_G2084) ? 1.0f : 0.0f;
               if (out_cs.xfer == VP_XFER_G10)
                  ubo[38] = in_is_hdr ? (203.0f / 80.0f) : 1.0f;
               else
                  ubo[38] = in_is_hdr ? 1.5f : 0.0f;
               ubo[39] = (!out_cs.full_range && out_cs.xfer != VP_XFER_G10) ? 1.0f : 0.0f;
               vp_draw_quad_pass_locked(dev, dst->prsrc, dst_mip, dst_slice,
                                        &drect, &target_rect,
                                        dev->vp_yuv_to_rgb_hdr_fs_cso, views, 2u,
                                        ubo, sizeof(ubo));
            } else {
               float ubo[20];
               vp_compute_uv_affine(&srect, src->width, src->height,
                                    st->mirror_enable, st->flip_h, st->flip_v,
                                    st->rotation_enable, st->rotation,
                                    &ubo[0], &ubo[4]);
               vp_select_yuv_to_rgb_matrix_cs(&in_cs, !out_cs.full_range,
                                              (float (*)[4])&ubo[8]);
               vp_draw_quad_pass_locked(dev, dst->prsrc, dst_mip, dst_slice,
                                        &drect, &target_rect,
                                        dev->vp_yuv_to_rgb_fs_cso, views, 2u,
                                        ubo, sizeof(ubo));
            }
         }
         pipe_sampler_view_reference(&views[0], NULL);
         pipe_sampler_view_reference(&views[1], NULL);
      } else {
         /* RGB -> Planar YUV: Y pass then UV pass with crop/mirror/rotation. */
         if (!ensure_vp_pipeline_locked(dev)) {
            aurora_unlock(dev);
            return E_FAIL;
         }
         struct vp_cs_info out_cs =
            vp_resolve_output_cs(vp, dst->height, dst->dxgi_format, true);
         float yr[4], cbr[4], crr[4];
         vp_select_rgb_to_yuv_matrix_cs(&out_cs, yr, cbr, crr);

         float u_vec[4], v_vec[4];
         vp_compute_uv_affine(&srect, src->width, src->height,
                              st->mirror_enable, st->flip_h, st->flip_v,
                              st->rotation_enable, st->rotation,
                              u_vec, v_vec);

         struct pipe_sampler_view *views[2] = {
            vp_create_2d_slice_view_locked(dev, src->prsrc, src_mip, src_slice),
            NULL,
         };
         if (views[0]) {
            float y_ubo[16];
            memcpy(&y_ubo[0], u_vec, sizeof(u_vec));
            memcpy(&y_ubo[4], v_vec, sizeof(v_vec));
            memcpy(&y_ubo[8], yr, sizeof(yr));
            memset(&y_ubo[12], 0, sizeof(float) * 4u);
            vp_draw_quad_pass_locked(dev, dst->prsrc, dst_mip, dst_slice,
                                     &drect, &target_rect,
                                     dev->vp_rgb_to_yuv_fs_cso, views, 1u,
                                     y_ubo, sizeof(y_ubo));

            RECT uv_drect = {
               drect.left / 2, drect.top / 2,
               (LONG)MAX2(((int64_t)drect.right + 1) / 2, (int64_t)(drect.left / 2) + 1),
               (LONG)MAX2(((int64_t)drect.bottom + 1) / 2, (int64_t)(drect.top / 2) + 1),
            };
            RECT uv_trect = {
               target_rect.left / 2, target_rect.top / 2,
               MAX2((target_rect.right + 1) / 2, target_rect.left / 2 + 1),
               MAX2((target_rect.bottom + 1) / 2, target_rect.top / 2 + 1),
            };
            float uv_ubo[16];
            memcpy(&uv_ubo[0], u_vec, sizeof(u_vec));
            memcpy(&uv_ubo[4], v_vec, sizeof(v_vec));
            memcpy(&uv_ubo[8], cbr, sizeof(cbr));
            memcpy(&uv_ubo[12], crr, sizeof(crr));
            vp_draw_quad_pass_locked(dev, dst->yuv_uv_prsrc, dst_mip, dst_slice,
                                     &uv_drect, &uv_trect,
                                     dev->vp_rgb_to_yuv_fs_cso, views, 1u,
                                     uv_ubo, sizeof(uv_ubo));
            dst->yuv_gpu_dirty = true;
         }
         pipe_sampler_view_reference(&views[0], NULL);
      }
   }

   aurora_unlock(dev);
   return S_OK;
}

static SIZE_T APIENTRY
video_CalcVpInViewSize(D3D10DDI_HDEVICE d,
                       const D3D11_1DDIARG_CREATEVIDEOPROCESSORINPUTVIEW *a)
{
   (void)d; (void)a;
   return sizeof(struct aurora_video_processor_input_view);
}

static HRESULT APIENTRY
video_CreateVpInView(D3D10DDI_HDEVICE d,
                     const D3D11_1DDIARG_CREATEVIDEOPROCESSORINPUTVIEW *a,
                     D3D11_1DDI_HVIDEOPROCESSORINPUTVIEW v,
                     D3D11_1DDI_HRTVIDEOPROCESSORINPUTVIEW rv)
{
   (void)d; (void)rv;
   if (!a || !v.pDrvPrivate)
      return E_INVALIDARG;
   struct aurora_video_processor_input_view *iv =
      (struct aurora_video_processor_input_view *)v.pDrvPrivate;
   memset(iv, 0, sizeof(*iv));
   iv->res = (struct aurora_resource *)a->hDrvResource.pDrvPrivate;
   iv->mip_slice = a->MipSlice;
   iv->first_array_slice = a->FirstArraySlice;
   iv->array_size = a->ArraySize;
   if (!iv->res || !iv->res->prsrc)
      return E_INVALIDARG;
   return S_OK;
}

static void APIENTRY
video_DestroyVpInView(D3D10DDI_HDEVICE d, D3D11_1DDI_HVIDEOPROCESSORINPUTVIEW v)
{
   (void)d;
   if (v.pDrvPrivate)
      memset(v.pDrvPrivate, 0, sizeof(struct aurora_video_processor_input_view));
}

static SIZE_T APIENTRY
video_CalcVpOutViewSize(D3D10DDI_HDEVICE d,
                        const D3D11_1DDIARG_CREATEVIDEOPROCESSOROUTPUTVIEW *a)
{
   (void)d; (void)a;
   return sizeof(struct aurora_video_processor_output_view);
}

static HRESULT APIENTRY
video_CreateVpOutView(D3D10DDI_HDEVICE d,
                      const D3D11_1DDIARG_CREATEVIDEOPROCESSOROUTPUTVIEW *a,
                      D3D11_1DDI_HVIDEOPROCESSOROUTPUTVIEW v,
                      D3D11_1DDI_HRTVIDEOPROCESSOROUTPUTVIEW rv)
{
   (void)d; (void)rv;
   if (!a || !v.pDrvPrivate)
      return E_INVALIDARG;
   struct aurora_video_processor_output_view *ov =
      (struct aurora_video_processor_output_view *)v.pDrvPrivate;
   memset(ov, 0, sizeof(*ov));
   ov->res = (struct aurora_resource *)a->hDrvResource.pDrvPrivate;
   ov->mip_slice = a->MipSlice;
   ov->first_array_slice = a->FirstArraySlice;
   ov->array_size = a->ArraySize;
   if (!ov->res || !ov->res->prsrc)
      return E_INVALIDARG;
   return S_OK;
}

static void APIENTRY
video_DestroyVpOutView(D3D10DDI_HDEVICE d, D3D11_1DDI_HVIDEOPROCESSOROUTPUTVIEW v)
{
   (void)d;
   if (v.pDrvPrivate)
      memset(v.pDrvPrivate, 0, sizeof(struct aurora_video_processor_output_view));
}
static void APIENTRY video_VpInViewHazard(D3D10DDI_HDEVICE d, D3D11_1DDI_HVIDEOPROCESSORINPUTVIEW v, D3D10DDI_HRESOURCE r) { (void)d;(void)v;(void)r; }
static HRESULT APIENTRY video_GetContentProtCaps(D3D10DDI_HDEVICE d, const GUID *c, const GUID *p, D3D11_1DDI_VIDEO_CONTENT_PROTECTION_CAPS *caps) { (void)d;(void)c;(void)p; if (caps) memset(caps, 0, sizeof(*caps)); return S_OK; }
static HRESULT APIENTRY video_GetCryptoKeyExchType(D3D10DDI_HDEVICE d, const GUID *c, const GUID *p, UINT i, GUID *t) { (void)d;(void)c;(void)p;(void)i;(void)t; return E_NOTIMPL; }
static SIZE_T APIENTRY video_CalcCryptoSize(D3D10DDI_HDEVICE d, const D3D11_1DDIARG_CREATECRYPTOSESSION *a) { (void)d;(void)a; return 0; }
static HRESULT APIENTRY video_CreateCrypto(D3D10DDI_HDEVICE d, const D3D11_1DDIARG_CREATECRYPTOSESSION *a, D3D11_1DDI_HCRYPTOSESSION c, D3D11_1DDI_HRTCRYPTOSESSION rc) { (void)d;(void)a;(void)c;(void)rc; return E_NOTIMPL; }
static void APIENTRY video_DestroyCrypto(D3D10DDI_HDEVICE d, D3D11_1DDI_HCRYPTOSESSION c) { (void)d;(void)c; }
static void APIENTRY video_GetCertSize(D3D10DDI_HDEVICE d, const D3D11_1DDI_CERTIFICATE_INFO *i, UINT *s) { (void)d;(void)i; if (s) *s = 0; }
static void APIENTRY video_GetCert(D3D10DDI_HDEVICE d, const D3D11_1DDI_CERTIFICATE_INFO *i, UINT s, BYTE *b) { (void)d;(void)i;(void)s;(void)b; }
static HRESULT APIENTRY video_NegCryptoKeyExch(D3D10DDI_HDEVICE d, D3D11_1DDI_HCRYPTOSESSION c, UINT s, BYTE *b) { (void)d;(void)c;(void)s;(void)b; return E_NOTIMPL; }
static void APIENTRY video_EncBlt(D3D10DDI_HDEVICE d, D3D11_1DDI_HCRYPTOSESSION c, D3D10DDI_HRESOURCE s, D3D10DDI_HRESOURCE dst, UINT ivs, const VOID *iv) { (void)d;(void)c;(void)s;(void)dst;(void)ivs;(void)iv; }
static void APIENTRY video_DecBlt(D3D10DDI_HDEVICE d, D3D11_1DDI_HCRYPTOSESSION c, D3D10DDI_HRESOURCE s, D3D10DDI_HRESOURCE dst, const D3D11_1DDI_ENCRYPTED_BLOCK_INFO *e, UINT ks, const VOID *k, UINT ivs, const VOID *iv) { (void)d;(void)c;(void)s;(void)dst;(void)e;(void)ks;(void)k;(void)ivs;(void)iv; }
static void APIENTRY video_StartKeyRefresh(D3D10DDI_HDEVICE d, D3D11_1DDI_HCRYPTOSESSION c, UINT s, VOID *r) { (void)d;(void)c;(void)s;(void)r; }
static void APIENTRY video_FinishKeyRefresh(D3D10DDI_HDEVICE d, D3D11_1DDI_HCRYPTOSESSION c) { (void)d;(void)c; }
static void APIENTRY video_GetEncBltKey(D3D10DDI_HDEVICE d, D3D11_1DDI_HCRYPTOSESSION c, UINT s, VOID *k) { (void)d;(void)c;(void)s;(void)k; }
static SIZE_T APIENTRY video_CalcAuthSize(D3D10DDI_HDEVICE d, const D3D11_1DDIARG_CREATEAUTHENTICATEDCHANNEL *a) { (void)d;(void)a; return 0; }
static HRESULT APIENTRY video_CreateAuth(D3D10DDI_HDEVICE d, D3D11_1DDIARG_CREATEAUTHENTICATEDCHANNEL *a, D3D11_1DDI_HAUTHCHANNEL c, D3D11_1DDI_HRTAUTHCHANNEL rc) { (void)d;(void)a;(void)c;(void)rc; return E_NOTIMPL; }
static void APIENTRY video_DestroyAuth(D3D10DDI_HDEVICE d, D3D11_1DDI_HAUTHCHANNEL c) { (void)d;(void)c; }
static HRESULT APIENTRY video_NegAuthKeyExch(D3D10DDI_HDEVICE d, D3D11_1DDI_HAUTHCHANNEL c, UINT s, VOID *b) { (void)d;(void)c;(void)s;(void)b; return E_NOTIMPL; }
static HRESULT APIENTRY video_QueryAuth(D3D10DDI_HDEVICE d, D3D11_1DDI_HAUTHCHANNEL c, UINT is, const VOID *id, UINT os, VOID *od) { (void)d;(void)c;(void)is;(void)id;(void)os;(void)od; return E_NOTIMPL; }
static HRESULT APIENTRY video_ConfigAuth(D3D10DDI_HDEVICE d, D3D11_1DDI_HAUTHCHANNEL c, UINT is, const VOID *id, D3D11_1DDI_AUTHENTICATED_CONFIGURE_OUTPUT *od) { (void)d;(void)c;(void)is;(void)id;(void)od; return E_NOTIMPL; }
static HRESULT APIENTRY video_DecoderGetHandle(D3D10DDI_HDEVICE d, D3D11_1DDI_HDECODE dec, HANDLE *h) { (void)d;(void)dec; if (h) *h = NULL; return E_NOTIMPL; }
static HRESULT APIENTRY video_CryptoGetHandle(D3D10DDI_HDEVICE d, D3D11_1DDI_HCRYPTOSESSION c, HANDLE *h) { (void)d;(void)c; if (h) *h = NULL; return E_NOTIMPL; }
static void APIENTRY video_GetCaptureHandle(D3D10DDI_HDEVICE d, D3D11_1DDI_GETCAPTUREHANDLEDATA *h) { (void)d;(void)h; }

static void
fill_video_11_1(D3D11_1DDI_VIDEODEVICEFUNCS *f)
{
   memset(f, 0, sizeof(*f));
   f->pfnGetVideoDecoderProfileCount         = video_GetDecoderProfileCount;
   f->pfnGetVideoDecoderProfile              = video_GetDecoderProfile;
   f->pfnCheckVideoDecoderFormat             = video_CheckDecoderFormat;
   f->pfnGetVideoDecoderConfigCount          = video_GetDecoderConfigCount;
   f->pfnGetVideoDecoderConfig               = video_GetDecoderConfig;
   f->pfnGetVideoDecoderBufferTypeCount      = video_GetDecoderBufferTypeCount;
   f->pfnGetVideoDecoderBufferInfo           = video_GetDecoderBufferInfo;
   f->pfnCalcPrivateVideoDecoderSize         = video_CalcDecoderSize;
   f->pfnCreateVideoDecoder                  = video_CreateDecoder;
   f->pfnDestroyVideoDecoder                 = video_DestroyDecoder;
   f->pfnVideoDecoderExtension               = video_DecoderExtension;
   f->pfnVideoDecoderBeginFrame              = video_DecoderBeginFrame;
   f->pfnVideoDecoderEndFrame                = video_DecoderEndFrame;
   f->pfnVideoDecoderSubmitBuffers           = video_DecoderSubmitBuffers;
   f->pfnCalcPrivateVideoProcessorEnumSize   = video_CalcProcessorEnumSize;
   f->pfnCreateVideoProcessorEnum            = video_CreateProcessorEnum;
   f->pfnDestroyVideoProcessorEnum           = video_DestroyProcessorEnum;
   f->pfnCheckVideoProcessorFormat           = video_CheckProcessorFormat;
   f->pfnGetVideoProcessorCaps               = video_GetProcessorCaps;
   f->pfnGetVideoProcessorRateConversionCaps = video_GetRateConversionCaps;
   f->pfnGetVideoProcessorCustomRate         = video_GetCustomRate;
   f->pfnGetVideoProcessorFilterRange        = video_GetFilterRange;
   f->pfnCalcPrivateVideoProcessorSize       = video_CalcProcessorSize;
   f->pfnCreateVideoProcessor                = video_CreateProcessor;
   f->pfnDestroyVideoProcessor               = video_DestroyProcessor;
   f->pfnVideoProcessorSetOutputTargetRect   = video_VpSetOutputTargetRect;
   f->pfnVideoProcessorSetOutputBackgroundColor = video_VpSetOutputBgColor;
   f->pfnVideoProcessorSetOutputColorSpace   = video_VpSetOutputCS;
   f->pfnVideoProcessorSetOutputAlphaFillMode = video_VpSetOutputAlpha;
   f->pfnVideoProcessorSetOutputConstriction = video_VpSetOutputConstriction;
   f->pfnVideoProcessorSetOutputStereoMode   = video_VpSetOutputStereo;
   f->pfnVideoProcessorSetOutputExtension    = video_VpSetOutputExt;
   f->pfnVideoProcessorGetOutputExtension    = video_VpGetOutputExt;
   f->pfnVideoProcessorSetStreamFrameFormat  = video_VpSetStreamFrameFmt;
   f->pfnVideoProcessorSetStreamColorSpace   = video_VpSetStreamCS;
   f->pfnVideoProcessorSetStreamOutputRate   = video_VpSetStreamOutRate;
   f->pfnVideoProcessorSetStreamSourceRect   = video_VpSetStreamSrcRect;
   f->pfnVideoProcessorSetStreamDestRect     = video_VpSetStreamDstRect;
   f->pfnVideoProcessorSetStreamAlpha        = video_VpSetStreamAlpha;
   f->pfnVideoProcessorSetStreamPalette      = video_VpSetStreamPalette;
   f->pfnVideoProcessorSetStreamPixelAspectRatio = video_VpSetStreamPAR;
   f->pfnVideoProcessorSetStreamLumaKey      = video_VpSetStreamLumaKey;
   f->pfnVideoProcessorSetStreamStereoFormat = video_VpSetStreamStereo;
   f->pfnVideoProcessorSetStreamAutoProcessingMode = video_VpSetStreamAutoProc;
   f->pfnVideoProcessorSetStreamFilter       = video_VpSetStreamFilter;
   f->pfnVideoProcessorSetStreamExtension    = video_VpSetStreamExt;
   f->pfnVideoProcessorGetStreamExtension    = video_VpGetStreamExt;
   f->pfnVideoProcessorBlt                   = video_VpBlt;
   f->pfnCalcPrivateVideoDecoderOutputViewSize = video_CalcDecoderOutputViewSize;
   f->pfnCreateVideoDecoderOutputView        = video_CreateDecoderOutputView;
   f->pfnDestroyVideoDecoderOutputView       = video_DestroyDecoderOutputView;
   f->pfnCalcPrivateVideoProcessorInputViewSize = video_CalcVpInViewSize;
   f->pfnCreateVideoProcessorInputView       = video_CreateVpInView;
   f->pfnDestroyVideoProcessorInputView      = video_DestroyVpInView;
   f->pfnCalcPrivateVideoProcessorOutputViewSize = video_CalcVpOutViewSize;
   f->pfnCreateVideoProcessorOutputView      = video_CreateVpOutView;
   f->pfnDestroyVideoProcessorOutputView     = video_DestroyVpOutView;
   f->pfnVideoProcessorInputViewReadAfterWriteHazard = video_VpInViewHazard;
   f->pfnGetContentProtectionCaps            = video_GetContentProtCaps;
   f->pfnGetCryptoKeyExchangeType            = video_GetCryptoKeyExchType;
   f->pfnCalcPrivateCryptoSessionSize        = video_CalcCryptoSize;
   f->pfnCreateCryptoSession                 = video_CreateCrypto;
   f->pfnDestroyCryptoSession                = video_DestroyCrypto;
   f->pfnGetCertificateSize                  = video_GetCertSize;
   f->pfnGetCertificate                      = video_GetCert;
   f->pfnNegotiateCryptoSessionKeyExchange   = video_NegCryptoKeyExch;
   f->pfnEncryptionBlt                       = video_EncBlt;
   f->pfnDecryptionBlt                       = video_DecBlt;
   f->pfnStartSessionKeyRefresh              = video_StartKeyRefresh;
   f->pfnFinishSessionKeyRefresh             = video_FinishKeyRefresh;
   f->pfnGetEncryptionBltKey                 = video_GetEncBltKey;
   f->pfnCalcPrivateAuthenticatedChannelSize = video_CalcAuthSize;
   f->pfnCreateAuthenticatedChannel          = video_CreateAuth;
   f->pfnDestroyAuthenticatedChannel         = video_DestroyAuth;
   f->pfnNegotiateAuthenticatedChannelKeyExchange = video_NegAuthKeyExch;
   f->pfnQueryAuthenticatedChannel           = video_QueryAuth;
   f->pfnConfigureAuthenticatedChannel       = video_ConfigAuth;
   f->pfnVideoDecoderGetHandle               = video_DecoderGetHandle;
   f->pfnCryptoSessionGetHandle              = video_CryptoGetHandle;
   f->pfnVideoProcessorSetStreamRotation     = video_VpSetStreamRotation;
   f->pfnGetCaptureHandle                    = video_GetCaptureHandle;
}

#if D3D11DDI_MINOR_HEADER_VERSION >= 5
static HRESULT APIENTRY video_GetDataForNewHwKey(D3D10DDI_HDEVICE d, D3D11_1DDI_HCRYPTOSESSION c, UINT sz, const void *in, UINT64 *out) { (void)d;(void)c;(void)sz;(void)in;(void)out; return E_NOTIMPL; }
static void APIENTRY video_CheckCryptoStatus(D3D10DDI_HDEVICE d, D3D11_1DDI_HCRYPTOSESSION c, D3DWDDM2_0DDI_CRYPTO_SESSION_STATUS *st) { (void)d;(void)c; if (st) *st = D3DWDDM2_0DDI_CRYPTO_SESSION_STATUS_OK; }
static HRESULT APIENTRY video_DecoderEnableDownsampling(D3D10DDI_HDEVICE d, D3D11_1DDI_HDECODE dec, D3DDDI_COLOR_SPACE_TYPE ics, const D3D11_1DDI_VIDEO_DECODER_DESC *od, D3DDDI_COLOR_SPACE_TYPE ocs, UINT rfc) { (void)d;(void)dec;(void)ics;(void)od;(void)ocs;(void)rfc; return E_NOTIMPL; }
static HRESULT APIENTRY video_DecoderUpdateDownsampling(D3D10DDI_HDEVICE d, D3D11_1DDI_HDECODE dec, const D3D11_1DDI_VIDEO_DECODER_DESC *od, D3DDDI_COLOR_SPACE_TYPE ocs) { (void)d;(void)dec;(void)od;(void)ocs; return E_NOTIMPL; }
static void APIENTRY
video_VpSetStreamMirror(D3D10DDI_HDEVICE d, D3D11_1DDI_HVIDEOPROCESSOR p,
                        UINT s, BOOL e, BOOL fh, BOOL fv)
{
   (void)d;
   struct aurora_video_processor *vp = (struct aurora_video_processor *)p.pDrvPrivate;
   if (!vp || s >= AURORA_VP_MAX_STREAMS) return;
   vp->streams[s].mirror_enable = (e != FALSE);
   vp->streams[s].flip_h = (fh != FALSE);
   vp->streams[s].flip_v = (fv != FALSE);
}

static void APIENTRY
video_VpSetOutputCS1(D3D10DDI_HDEVICE d, D3D11_1DDI_HVIDEOPROCESSOR p,
                     D3DDDI_COLOR_SPACE_TYPE cs)
{
   (void)d;
   struct aurora_video_processor *vp = (struct aurora_video_processor *)p.pDrvPrivate;
   if (!vp) return;
   vp->output_cs1_set = true;
   vp->output_cs1 = cs;
   vp->output_cs_set = false;
}

static void APIENTRY
video_VpSetStreamCS1(D3D10DDI_HDEVICE d, D3D11_1DDI_HVIDEOPROCESSOR p,
                     UINT s, D3DDDI_COLOR_SPACE_TYPE cs)
{
   (void)d;
   struct aurora_video_processor *vp = (struct aurora_video_processor *)p.pDrvPrivate;
   if (!vp || s >= AURORA_VP_MAX_STREAMS) return;
   vp->streams[s].cs1_set = true;
   vp->streams[s].cs1 = cs;
   vp->streams[s].cs_set = false;
}
static void APIENTRY video_VpSetOutputShaderUsage(D3D10DDI_HDEVICE d, D3D11_1DDI_HVIDEOPROCESSOR p, BOOL su) { (void)d;(void)p;(void)su; }
static HRESULT APIENTRY video_VpGetBehaviorHints(D3D10DDI_HDEVICE d, D3D11_1DDI_HVIDEOPROCESSOR p, UINT w, UINT h, DXGI_FORMAT fmt, UINT sc, const D3DWDDM2_0DDI_VIDEO_PROCESSOR_STREAM_BEHAVIOR_HINT *s, UINT *hints) { (void)d;(void)p;(void)w;(void)h;(void)fmt;(void)sc;(void)s; if (hints) *hints = 0; return S_OK; }
static void APIENTRY video_GetCryptoPrivDataSize(D3D10DDI_HDEVICE d, const GUID *ct, const GUID *dp, const GUID *ke, UINT *in, UINT *out) { (void)d;(void)ct;(void)dp;(void)ke; if (in) *in = 0; if (out) *out = 0; }

static HRESULT APIENTRY
video_DecoderSubmitBuffers1(D3D10DDI_HDEVICE hDevice,
                            D3D11_1DDI_HDECODE hDecoder, UINT bufferCount,
                            const D3DWDDM2_0DDI_VIDEO_DECODER_BUFFER_DESC1 *buffers)
{
   struct aurora_device *dev = (struct aurora_device *)hDevice.pDrvPrivate;
   struct aurora_video_decoder *dec = (struct aurora_video_decoder *)hDecoder.pDrvPrivate;
   if (!dec || (!buffers && bufferCount > 0u))
      return E_INVALIDARG;

   for (UINT i = 0; i < bufferCount; ++i) {
      HRESULT hr = video_ingest_buffer(dev, dec, buffers[i].hResource,
                                       buffers[i].BufferType,
                                       buffers[i].DataOffset, buffers[i].DataSize);
      if (FAILED(hr))
         return hr;
   }
   return S_OK;
}

static void APIENTRY
video_CheckProcessorFormatConversion(
   D3D10DDI_HDEVICE hDevice, D3D11_1DDI_HVIDEOPROCESSORENUM hEnum,
   D3DWDDM2_0DDI_CHECK_VIDEO_PROCESSOR_FORMAT_CONVERSION *conv)
{
   (void)hDevice; (void)hEnum;
   if (conv) {
      conv->Supported =
         vp_check_format_conversion(conv->InputFormat, (UINT)conv->InputColorSpace,
                                    conv->OutputFormat, (UINT)conv->OutputColorSpace)
            ? TRUE : FALSE;
   }
}

static void APIENTRY
video_QueryCapabilities(D3D10DDI_HDEVICE hDevice,
                        D3DWDDM2_0DDI_VIDEO_CAPABILITY_QUERY query,
                        UINT dataSize, void *data)
{
   (void)hDevice;
   if (!data)
      return;
   switch (query) {
   case D3DWDDM2_0DDI_VIDEO_CAPABILITY_QUERY_DECODER_DOWNSAMPLING:
      if (dataSize >= sizeof(D3DWDDM2_0DDI_VIDEO_CAPABILITY_DECODER_DOWNSAMPLING)) {
         D3DWDDM2_0DDI_VIDEO_CAPABILITY_DECODER_DOWNSAMPLING *c = data;
         c->Supported = FALSE;
         c->RealTime = FALSE;
      }
      break;
   case D3DWDDM2_0DDI_VIDEO_CAPABILITY_QUERY_DECODER_CAPS:
      if (dataSize >= sizeof(D3DWDDM2_0DDI_VIDEO_CAPABILITY_DECODER_CAPS)) {
         D3DWDDM2_0DDI_VIDEO_CAPABILITY_DECODER_CAPS *c = data;
         AURORA_AVD_CAPS_OUT caps;
         enum aurora_avd_profile_id p = guid_to_profile(&c->DecodeProfile);
         bool unenc = (!c->pCryptoType ||
                       memcmp(c->pCryptoType, &AURORA_DXVA_NO_ENCRYPT, sizeof(GUID)) == 0);
         if (p != AURORA_PROF_UNKNOWN && unenc && avd_probe_caps(&caps) &&
             profile_supported_by_caps(p, &caps))
            c->Caps = 0u; /* Supported & real-time */
         else
            c->Caps = D3DWDDM2_0DDI_VIDEO_DECODER_CAP_UNSUPPORTED;
      }
      break;
   case D3DWDDM2_0DDI_VIDEO_CAPABILITY_QUERY_DECODER_DOWNSAMPLE_OUTPUT_FORMAT:
      if (dataSize >= sizeof(D3DWDDM2_0DDI_VIDEO_CAPABILITY_DECODER_DOWNSAMPLE_OUTPUT_FORMAT)) {
         D3DWDDM2_0DDI_VIDEO_CAPABILITY_DECODER_DOWNSAMPLE_OUTPUT_FORMAT *c = data;
         c->Supported = FALSE;
      }
      break;
   default:
      break;
   }
}

static void
fill_video_wddm2_0(D3DWDDM2_0DDI_VIDEODEVICEFUNCS *f)
{
   memset(f, 0, sizeof(*f));
   fill_video_11_1((D3D11_1DDI_VIDEODEVICEFUNCS *)f);
   f->pfnGetDataForNewHardwareKey = video_GetDataForNewHwKey;
   f->pfnCheckCryptoSessionStatus = video_CheckCryptoStatus;
   f->pfnVideoDecoderSubmitBuffers1 = video_DecoderSubmitBuffers1;
   f->pfnQueryVideoCapabilities = video_QueryCapabilities;
   f->pfnCheckVideoProcessorFormatConversion = video_CheckProcessorFormatConversion;
   f->pfnVideoDecoderEnableDownsampling = video_DecoderEnableDownsampling;
   f->pfnVideoDecoderUpdateDownsampling = video_DecoderUpdateDownsampling;
   f->pfnVideoProcessorSetStreamMirror = video_VpSetStreamMirror;
   f->pfnVideoProcessorSetOutputColorSpace1 = video_VpSetOutputCS1;
   f->pfnVideoProcessorSetStreamColorSpace1 = video_VpSetStreamCS1;
   f->pfnVideoProcessorSetOutputShaderUsage = video_VpSetOutputShaderUsage;
   f->pfnVideoProcessorGetBehaviorHints = video_VpGetBehaviorHints;
   f->pfnGetCryptoSessionPrivateDataSize = video_GetCryptoPrivDataSize;
}
#endif

#if D3D11DDI_MINOR_HEADER_VERSION >= 10
static void APIENTRY
video_VpSetOutputHDRMetaData(D3D10DDI_HDEVICE hDevice,
                             D3D11_1DDI_HVIDEOPROCESSOR hVideoProcessor,
                             D3DDDI_HDR_METADATA_TYPE Type, UINT Size,
                             const void *pMetaData)
{
   (void)hDevice; (void)hVideoProcessor; (void)Type; (void)Size; (void)pMetaData;
}

static void APIENTRY
video_VpSetStreamHDRMetaData(D3D10DDI_HDEVICE hDevice,
                             D3D11_1DDI_HVIDEOPROCESSOR hVideoProcessor,
                             UINT StreamIndex, D3DDDI_HDR_METADATA_TYPE Type,
                             UINT Size, const void *pMetaData)
{
   (void)hDevice; (void)hVideoProcessor; (void)StreamIndex;
   (void)Type; (void)Size; (void)pMetaData;
}
#endif

HRESULT APIENTRY
aurora_RetrieveSubObject(D3D10DDI_HDEVICE hDevice, UINT32 SubDeviceID,
                         SIZE_T ParamSize, void *pParams,
                         SIZE_T OutputParamSize, void *pOutputParamsBuffer)
{
   static volatile LONG subobj_logs = 0;
   (void)hDevice;

   LONG n = InterlockedIncrement(&subobj_logs);
   if (n <= 16) {
      aurora_log("RetrieveSubObject: id=%u param=%zu out=%zu",
                 (unsigned)SubDeviceID, ParamSize, OutputParamSize);
   }
   if (!pParams || !pOutputParamsBuffer)
      return E_INVALIDARG;

   switch (SubDeviceID) {
   case D3D11_1DDI_VIDEO_FUNCTIONS: {
      D3D11_1DDI_VIDEO_INPUT *in = (D3D11_1DDI_VIDEO_INPUT *)pParams;
      if (ParamSize < sizeof(*in) ||
          OutputParamSize < sizeof(D3D11_1DDI_VIDEO_OUTPUT) ||
          !in->p11VideoDeviceFuncs)
         return E_INVALIDARG;
      fill_video_11_1(in->p11VideoDeviceFuncs);
      memset(pOutputParamsBuffer, 0, sizeof(D3D11_1DDI_VIDEO_OUTPUT));
      return S_OK;
   }
#if D3D11DDI_MINOR_HEADER_VERSION >= 5
   case D3DWDDM2_0DDI_VIDEO_FUNCTIONS: {
      D3DWDDM2_0DDI_VIDEO_INPUT *in = (D3DWDDM2_0DDI_VIDEO_INPUT *)pParams;
      if (ParamSize < sizeof(*in) ||
          OutputParamSize < sizeof(D3DWDDM2_0DDI_VIDEO_OUTPUT) ||
          !in->pWDDM2_0VideoDeviceFuncs)
         return E_INVALIDARG;
      fill_video_wddm2_0(in->pWDDM2_0VideoDeviceFuncs);
      memset(pOutputParamsBuffer, 0, sizeof(D3DWDDM2_0DDI_VIDEO_OUTPUT));
      return S_OK;
   }
#endif
#if D3D11DDI_MINOR_HEADER_VERSION >= 10
   case D3DWDDM2_1DDI_VIDEO_FUNCTIONS: {
      D3DWDDM2_1DDI_VIDEO_INPUT *in = (D3DWDDM2_1DDI_VIDEO_INPUT *)pParams;
      if (ParamSize < sizeof(*in) ||
          OutputParamSize < sizeof(D3DWDDM2_1DDI_VIDEO_OUTPUT) ||
          !in->pWDDM2_1VideoDeviceFuncs)
         return E_INVALIDARG;
      memset(in->pWDDM2_1VideoDeviceFuncs, 0, sizeof(*in->pWDDM2_1VideoDeviceFuncs));
      fill_video_wddm2_0((D3DWDDM2_0DDI_VIDEODEVICEFUNCS *)in->pWDDM2_1VideoDeviceFuncs);
      in->pWDDM2_1VideoDeviceFuncs->pfnVideoProcessorSetOutputHDRMetaData =
         video_VpSetOutputHDRMetaData;
      in->pWDDM2_1VideoDeviceFuncs->pfnVideoProcessorSetStreamHDRMetaData =
         video_VpSetStreamHDRMetaData;
      memset(pOutputParamsBuffer, 0, sizeof(D3DWDDM2_1DDI_VIDEO_OUTPUT));
      return S_OK;
   }
#endif
   default:
      aurora_log_err("RetrieveSubObject: unhandled id=%u param=%zu out=%zu",
                     (unsigned)SubDeviceID, ParamSize, OutputParamSize);
      return E_NOINTERFACE;
   }
}
