/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * D3D12 Video Decode/Encode capability probing (backed by live \\.\AppleAvd
 * and \\.\AppleAve kernel drivers), D3D12DDI_DEVICE_FUNCS_VIDEO_0082_0, and
 * Video Decode/Encode/Process Command List DDI tables (0063/0082_0/0094).
 */

#include "aurora_d3d12.h"

#include <winioctl.h>
#include <stdlib.h>
#include <string.h>

/* Verify exact WDK video DDI table layouts & size uniqueness across 0083_0 / 0094_0 */
_Static_assert(sizeof(D3D12DDI_DEVICE_FUNCS_VIDEO_0082_0) == 26u * sizeof(void *),
               "DEVICE_FUNCS_VIDEO_0082_0 ptr count");
_Static_assert(sizeof(D3D12DDI_COMMAND_QUEUE_FUNCS_VIDEO_0020) == 5u * sizeof(void *),
               "COMMAND_QUEUE_FUNCS_VIDEO_0020 ptr count");
_Static_assert(sizeof(D3D12DDI_COMMAND_LIST_FUNCS_VIDEO_DECODE_0063) == 14u * sizeof(void *),
               "CMDLIST_VIDEO_DECODE_0063 ptr count");
_Static_assert(sizeof(D3D12DDI_COMMAND_LIST_FUNCS_VIDEO_DECODE_0094) == 15u * sizeof(void *),
               "CMDLIST_VIDEO_DECODE_0094 ptr count");
_Static_assert(sizeof(D3D12DDI_COMMAND_LIST_FUNCS_VIDEO_ENCODE_0082_0) == 17u * sizeof(void *),
               "CMDLIST_VIDEO_ENCODE_0082_0 ptr count");
_Static_assert(sizeof(D3D12DDI_COMMAND_LIST_FUNCS_VIDEO_ENCODE_0094) == 18u * sizeof(void *),
               "CMDLIST_VIDEO_ENCODE_0094 ptr count");
_Static_assert(sizeof(D3D12DDI_COMMAND_LIST_FUNCS_VIDEO_PROCESS_0063) == 14u * sizeof(void *),
               "CMDLIST_VIDEO_PROCESS_0063 ptr count");
_Static_assert(sizeof(D3D12DDI_COMMAND_LIST_FUNCS_VIDEO_PROCESS_0094) == 15u * sizeof(void *),
               "CMDLIST_VIDEO_PROCESS_0094 ptr count");

/* =========================================================================
 * \\.\AppleAvd & \\.\AppleAve Kernel IOCTL Mirrors
 * ========================================================================= */
#define AURORA_D3D12_AVD_PATH          "\\\\.\\AppleAvd"
#define AURORA_D3D12_FILE_DEVICE_AVD   0x00008360u
#define AURORA_D3D12_IOCTL_AVD_CAPS \
   CTL_CODE(AURORA_D3D12_FILE_DEVICE_AVD, 0x800, METHOD_BUFFERED, FILE_READ_ACCESS)

#define AURORA_D3D12_AVD_CAP_HEVC      (1u << 0)
#define AURORA_D3D12_AVD_CAP_H264      (1u << 1)

struct aurora_d3d12_avd_caps_out {
   uint32_t AbiVersion;
   uint32_t HwVersion;
   uint32_t Capabilities;
   uint32_t Quirks;
   uint32_t QfwActive;
   uint32_t FifoSlots;
   uint32_t MultiVp;
   uint32_t VpPool[4];
   uint32_t DartVersion;
   uint32_t DartVaWidth;
   uint32_t DartPaWidth;
   uint32_t DartPageSize;
   uint32_t Ready;
   uint32_t LastError;
   uint32_t LastDartError;
   uint32_t Reserved0;
   uint64_t LastDartFaultAddr;
   uint64_t FramesDecoded;
   uint64_t FrameErrors;
   uint64_t Resets;
};

#define AURORA_D3D12_AVE_PATH          "\\\\.\\AppleAve"
#define AURORA_D3D12_FILE_DEVICE_AVE   0x00008361u
#define AURORA_D3D12_IOCTL_AVE_CAPS \
   CTL_CODE(AURORA_D3D12_FILE_DEVICE_AVE, 0x800, METHOD_BUFFERED, FILE_READ_ACCESS)

#define AURORA_D3D12_AVE_CAP_H264      (1u << 0)
#define AURORA_D3D12_AVE_CAP_HEVC      (1u << 1)
#define AURORA_D3D12_AVE_FW_BROKEN     3u

struct aurora_d3d12_ave_caps_out {
   uint32_t AbiVersion;
   uint32_t Ready;
   uint32_t FwState;
   uint32_t Capabilities;
   uint32_t LayoutId;
   uint32_t BootStage;
   uint32_t BootDeviceId;
   uint32_t DeviceType;
   uint32_t TextSize;
   uint32_t DataSize;
   uint32_t TextCrc32;
   uint32_t DataCrc32;
   uint32_t Hello[4];
   uint32_t CoprocCtrl;
   uint32_t CoprocStatus;
   uint32_t BootArgAfter;
   uint32_t MboxStatus;
   uint32_t DartVersion;
   uint32_t DartVaWidth;
   uint32_t DartPaWidth;
   uint32_t DartPageSize;
   uint32_t IoSlots;
   uint32_t T2hSlots;
   uint32_t LastError;
   uint32_t LastDartError;
   uint64_t Vcbar;
   uint64_t IpcFwBase;
   uint64_t LastDartFaultAddr;
   uint64_t FramesEncoded;
   uint64_t EncodeErrors;
   uint64_t ColdBoots;
   uint32_t ActiveSessions;
   uint32_t Reserved0;
   char     FwLogTail[256];
};

/* =========================================================================
 * Standard DXVA / D3D12 Video Decode Profile GUIDs
 * ========================================================================= */
/* {1b81be68-a0c7-11d3-b984-00c04f2e73c5} D3D12_VIDEO_DECODE_PROFILE_H264 */
static const GUID AURORA_VIDEO_PROFILE_H264 = {
   0x1b81be68u, 0xa0c7u, 0x11d3u, { 0xb9, 0x84, 0x00, 0xc0, 0x4f, 0x2e, 0x73, 0xc5 }
};
/* {5b11d51b-2f4c-4452-bcc3-09f2a1160cc0} D3D12_VIDEO_DECODE_PROFILE_HEVC_MAIN */
static const GUID AURORA_VIDEO_PROFILE_HEVC_MAIN = {
   0x5b11d51bu, 0x2f4cu, 0x4452u, { 0xbc, 0xc3, 0x09, 0xf2, 0xa1, 0x16, 0x0c, 0xc0 }
};
/* {107af0e0-ef1a-4d19-aba8-67a163073d13} D3D12_VIDEO_DECODE_PROFILE_HEVC_MAIN10 */
static const GUID AURORA_VIDEO_PROFILE_HEVC_MAIN10 = {
   0x107af0e0u, 0xef1au, 0x4d19u, { 0xab, 0xa8, 0x67, 0xa1, 0x63, 0x07, 0x3d, 0x13 }
};
/* {1b81bed0-a0c7-11d3-b984-00c04f2e73c5} D3D12DDI_VIDEO_DECODE_BITSTREAM_ENCRYPTION_NONE */
static const GUID AURORA_VIDEO_BITSTREAM_ENCRYPTION_NONE = {
   0x1b81bed0u, 0xa0c7u, 0x11d3u, { 0xb9, 0x84, 0x00, 0xc0, 0x4f, 0x2e, 0x73, 0xc5 }
};
static const GUID AURORA_VIDEO_GUID_NULL = {
   0x00000000u, 0x0000u, 0x0000u, { 0, 0, 0, 0, 0, 0, 0, 0 }
};

static inline bool
guid_equal(const GUID *a, const GUID *b)
{
   return memcmp(a, b, sizeof(GUID)) == 0;
}

/* =========================================================================
 * Live Non-Fatal \\.\AppleAvd and \\.\AppleAve Probing
 * ========================================================================= */
static SRWLOCK g_video_dev_lock = SRWLOCK_INIT;
static HANDLE g_avd_preopen = INVALID_HANDLE_VALUE;
static HANDLE g_ave_preopen = INVALID_HANDLE_VALUE;

static HANDLE
open_video_device_readonly(const char *path)
{
   HANDLE h = CreateFileA(path, GENERIC_READ | GENERIC_WRITE,
                          FILE_SHARE_READ | FILE_SHARE_WRITE, NULL,
                          OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
   if (h == INVALID_HANDLE_VALUE) {
      h = CreateFileA(path, GENERIC_READ,
                      FILE_SHARE_READ | FILE_SHARE_WRITE, NULL,
                      OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
   }
   return h;
}

void
aurora_d3d12_video_preopen_devices(void)
{
   AcquireSRWLockExclusive(&g_video_dev_lock);
   if (g_avd_preopen == INVALID_HANDLE_VALUE) {
      HANDLE h = open_video_device_readonly(AURORA_D3D12_AVD_PATH);
      if (h != INVALID_HANDLE_VALUE) {
         struct aurora_d3d12_avd_caps_out caps;
         memset(&caps, 0, sizeof(caps));
         DWORD br = 0;
         if (DeviceIoControl(h, AURORA_D3D12_IOCTL_AVD_CAPS, NULL, 0,
                             &caps, sizeof(caps), &br, NULL) &&
             br >= sizeof(caps)) {
            g_avd_preopen = h;
         } else {
            CloseHandle(h);
         }
      }
   }
   if (g_ave_preopen == INVALID_HANDLE_VALUE) {
      HANDLE h = open_video_device_readonly(AURORA_D3D12_AVE_PATH);
      if (h != INVALID_HANDLE_VALUE) {
         struct aurora_d3d12_ave_caps_out caps;
         memset(&caps, 0, sizeof(caps));
         DWORD br = 0;
         if (DeviceIoControl(h, AURORA_D3D12_IOCTL_AVE_CAPS, NULL, 0,
                             &caps, sizeof(caps), &br, NULL) &&
             br >= sizeof(caps)) {
            g_ave_preopen = h;
         } else {
            CloseHandle(h);
         }
      }
   }
   ReleaseSRWLockExclusive(&g_video_dev_lock);
}

static bool
probe_avd_live(uint32_t *out_caps)
{
   if (out_caps)
      *out_caps = 0u;

   struct aurora_d3d12_avd_caps_out caps;
   memset(&caps, 0, sizeof(caps));
   DWORD br = 0;

   HANDLE h = open_video_device_readonly(AURORA_D3D12_AVD_PATH);
   if (h != INVALID_HANDLE_VALUE) {
      BOOL ok = DeviceIoControl(h, AURORA_D3D12_IOCTL_AVD_CAPS, NULL, 0,
                                &caps, sizeof(caps), &br, NULL);
      CloseHandle(h);
      if (ok && br >= sizeof(caps) && caps.Ready != 0u && caps.QfwActive != 0u) {
         if (out_caps)
            *out_caps = caps.Capabilities;
         return true;
      }
      return false;
   }

   /* Sandboxed LPAC fallback: issue live IOCTL on preopened handle only on ACCESS_DENIED. */
   if (GetLastError() == ERROR_ACCESS_DENIED) {
      bool ready = false;
      AcquireSRWLockShared(&g_video_dev_lock);
      if (g_avd_preopen != INVALID_HANDLE_VALUE) {
         BOOL ok = DeviceIoControl(g_avd_preopen, AURORA_D3D12_IOCTL_AVD_CAPS,
                                   NULL, 0, &caps, sizeof(caps), &br, NULL);
         if (ok && br >= sizeof(caps) && caps.Ready != 0u && caps.QfwActive != 0u) {
            if (out_caps)
               *out_caps = caps.Capabilities;
            ready = true;
         }
      }
      ReleaseSRWLockShared(&g_video_dev_lock);
      return ready;
   }
   return false;
}

static bool
probe_ave_live(uint32_t *out_caps)
{
   if (out_caps)
      *out_caps = 0u;

   struct aurora_d3d12_ave_caps_out caps;
   memset(&caps, 0, sizeof(caps));
   DWORD br = 0;

   HANDLE h = open_video_device_readonly(AURORA_D3D12_AVE_PATH);
   if (h != INVALID_HANDLE_VALUE) {
      BOOL ok = DeviceIoControl(h, AURORA_D3D12_IOCTL_AVE_CAPS, NULL, 0,
                                &caps, sizeof(caps), &br, NULL);
      CloseHandle(h);
      if (ok && br >= sizeof(caps) && caps.Ready != 0u &&
          caps.FwState != AURORA_D3D12_AVE_FW_BROKEN) {
         if (out_caps)
            *out_caps = caps.Capabilities;
         return true;
      }
      return false;
   }

   if (GetLastError() == ERROR_ACCESS_DENIED) {
      bool ready = false;
      AcquireSRWLockShared(&g_video_dev_lock);
      if (g_ave_preopen != INVALID_HANDLE_VALUE) {
         BOOL ok = DeviceIoControl(g_ave_preopen, AURORA_D3D12_IOCTL_AVE_CAPS,
                                   NULL, 0, &caps, sizeof(caps), &br, NULL);
         if (ok && br >= sizeof(caps) && caps.Ready != 0u &&
             caps.FwState != AURORA_D3D12_AVE_FW_BROKEN) {
            if (out_caps)
               *out_caps = caps.Capabilities;
            ready = true;
         }
      }
      ReleaseSRWLockShared(&g_video_dev_lock);
      return ready;
   }
   return false;
}

void
aurora_d3d12_video_probe_live_caps(bool *out_avd_ready,
                                   uint32_t *out_avd_caps,
                                   bool *out_ave_ready,
                                   uint32_t *out_ave_caps)
{
   uint32_t avd_c = 0u, ave_c = 0u;
   bool avd_r = (out_avd_ready || out_avd_caps) ? probe_avd_live(&avd_c) : false;
   bool ave_r = (out_ave_ready || out_ave_caps) ? probe_ave_live(&ave_c) : false;

   if (out_avd_ready)
      *out_avd_ready = avd_r;
   if (out_avd_caps)
      *out_avd_caps = avd_r ? avd_c : 0u;
   if (out_ave_ready)
      *out_ave_ready = ave_r;
   if (out_ave_caps)
      *out_ave_caps = ave_r ? ave_c : 0u;
}

/* =========================================================================
 * Decode / Encode Capability Validation Helpers
 * ========================================================================= */
enum aurora_video_decode_profile_kind {
   AURORA_VDEC_NONE = 0,
   AURORA_VDEC_H264,
   AURORA_VDEC_HEVC_MAIN,
   AURORA_VDEC_HEVC_MAIN10,
};

static enum aurora_video_decode_profile_kind
classify_decode_profile(const GUID *profile, bool avd_ready, uint32_t avd_caps)
{
   if (!profile || !avd_ready)
      return AURORA_VDEC_NONE;
   if ((avd_caps & AURORA_D3D12_AVD_CAP_H264) &&
       guid_equal(profile, &AURORA_VIDEO_PROFILE_H264))
      return AURORA_VDEC_H264;
   if ((avd_caps & AURORA_D3D12_AVD_CAP_HEVC) &&
       guid_equal(profile, &AURORA_VIDEO_PROFILE_HEVC_MAIN))
      return AURORA_VDEC_HEVC_MAIN;
   if ((avd_caps & AURORA_D3D12_AVD_CAP_HEVC) &&
       guid_equal(profile, &AURORA_VIDEO_PROFILE_HEVC_MAIN10))
      return AURORA_VDEC_HEVC_MAIN10;
   return AURORA_VDEC_NONE;
}

static bool
decode_config_supported(const D3D12DDI_VIDEO_DECODE_CONFIGURATION_0020 *cfg,
                        bool avd_ready, uint32_t avd_caps,
                        enum aurora_video_decode_profile_kind *out_kind)
{
   if (!cfg)
      return false;
   if (!guid_equal(&cfg->BitstreamEncryption, &AURORA_VIDEO_GUID_NULL) &&
       !guid_equal(&cfg->BitstreamEncryption,
                   &AURORA_VIDEO_BITSTREAM_ENCRYPTION_NONE))
      return false;
   if (cfg->InterlaceType != D3D12DDI_VIDEO_CODED_INTERLACE_TYPE_0020_NONE)
      return false;
   enum aurora_video_decode_profile_kind kind =
      classify_decode_profile(&cfg->DecodeProfile, avd_ready, avd_caps);
   if (kind == AURORA_VDEC_NONE)
      return false;
   if (out_kind)
      *out_kind = kind;
   return true;
}

static DXGI_FORMAT
decode_profile_output_format(enum aurora_video_decode_profile_kind kind)
{
   return (kind == AURORA_VDEC_HEVC_MAIN10) ? DXGI_FORMAT_P010 : DXGI_FORMAT_NV12;
}

static bool
decode_resolution_supported(enum aurora_video_decode_profile_kind kind,
                            uint32_t w, uint32_t h)
{
   uint32_t max_dim = (kind == AURORA_VDEC_H264) ? 4096u : 8192u;
   return w >= 64u && h >= 64u && w <= max_dim && h <= max_dim;
}

static bool
encode_codec_supported(D3D12DDI_VIDEO_ENCODER_CODEC_0080 codec,
                       bool ave_ready, uint32_t ave_caps)
{
   if (!ave_ready)
      return false;
   if (codec == D3D12DDI_VIDEO_ENCODER_CODEC_0080_H264)
      return (ave_caps & AURORA_D3D12_AVE_CAP_H264) != 0u;
   if (codec == D3D12DDI_VIDEO_ENCODER_CODEC_0080_HEVC)
      return (ave_caps & AURORA_D3D12_AVE_CAP_HEVC) != 0u;
   return false;
}

static bool
encode_profile_supported(D3D12DDI_VIDEO_ENCODER_CODEC_0080 codec,
                         const D3D12DDI_VIDEO_ENCODER_PROFILE_DESC_0080_2 *prof,
                         bool ave_ready, uint32_t ave_caps)
{
   if (!encode_codec_supported(codec, ave_ready, ave_caps) || !prof)
      return false;
   if (codec == D3D12DDI_VIDEO_ENCODER_CODEC_0080_H264) {
      if (!prof->pH264Profile ||
          prof->DataSize < sizeof(D3D12DDI_VIDEO_ENCODER_PROFILE_H264_0080))
         return false;
      D3D12DDI_VIDEO_ENCODER_PROFILE_H264_0080 p = *prof->pH264Profile;
      return p == D3D12DDI_VIDEO_ENCODER_PROFILE_H264_0080_MAIN ||
             p == D3D12DDI_VIDEO_ENCODER_PROFILE_H264_0080_HIGH;
   }
   if (codec == D3D12DDI_VIDEO_ENCODER_CODEC_0080_HEVC) {
      if (!prof->pHEVCProfile ||
          prof->DataSize < sizeof(D3D12DDI_VIDEO_ENCODER_PROFILE_HEVC_0080))
         return false;
      return *prof->pHEVCProfile == D3D12DDI_VIDEO_ENCODER_PROFILE_HEVC_0080_MAIN;
   }
   return false;
}

static bool
encode_resolution_supported(uint32_t w, uint32_t h)
{
   return w >= 128u && h >= 128u && w <= 4096u && h <= 2160u &&
          ((w & 1u) == 0u) && ((h & 1u) == 0u);
}

static bool
encode_rc_mode_supported(D3D12DDI_VIDEO_ENCODER_RATE_CONTROL_MODE_0080 mode)
{
   switch (mode) {
   case D3D12DDI_VIDEO_ENCODER_RATE_CONTROL_MODE_0080_CQP:
   case D3D12DDI_VIDEO_ENCODER_RATE_CONTROL_MODE_0080_CBR:
   case D3D12DDI_VIDEO_ENCODER_RATE_CONTROL_MODE_0080_VBR:
   case D3D12DDI_VIDEO_ENCODER_RATE_CONTROL_MODE_0080_QVBR:
      return true;
   default:
      return false;
   }
}

static D3D12DDI_VIDEO_ENCODER_LEVELS_H264_0080
suggest_h264_level(uint32_t max_w, uint32_t max_h)
{
   uint64_t pixels = (uint64_t)max_w * (uint64_t)max_h;
   if (pixels <= 921600ull) /* <= 1280x720 */
      return D3D12DDI_VIDEO_ENCODER_LEVELS_H264_0080_31;
   if (pixels <= 2073600ull) /* <= 1920x1080 */
      return D3D12DDI_VIDEO_ENCODER_LEVELS_H264_0080_41;
   return D3D12DDI_VIDEO_ENCODER_LEVELS_H264_0080_51;
}

static D3D12DDI_VIDEO_ENCODER_LEVELS_HEVC_0080
suggest_hevc_level(uint32_t max_w, uint32_t max_h)
{
   uint64_t pixels = (uint64_t)max_w * (uint64_t)max_h;
   if (pixels <= 921600ull)
      return D3D12DDI_VIDEO_ENCODER_LEVELS_HEVC_0080_31;
   if (pixels <= 2073600ull)
      return D3D12DDI_VIDEO_ENCODER_LEVELS_HEVC_0080_41;
   return D3D12DDI_VIDEO_ENCODER_LEVELS_HEVC_0080_51;
}

static uint64_t
estimate_decoder_heap_bytes(uint32_t w, uint32_t h, DXGI_FORMAT fmt, uint32_t dpb)
{
   uint64_t bpp_num = (fmt == DXGI_FORMAT_P010) ? 3ull : 3ull;
   uint64_t bpp_den = (fmt == DXGI_FORMAT_P010) ? 1ull : 2ull;
   uint64_t slots = dpb < 4u ? 4ull : (uint64_t)dpb;
   uint64_t frame = ((uint64_t)w * (uint64_t)h * bpp_num) / bpp_den;
   uint64_t total = frame * slots;
   const uint64_t min_bytes = 4ull * 1024ull * 1024ull;
   if (total < min_bytes)
      total = min_bytes;
   return (total + 65535ull) & ~65535ull;
}

/* =========================================================================
 * D3D12DDI_DEVICE_FUNCS_VIDEO_0082_0::pfnGetCaps
 * ========================================================================= */
static HRESULT APIENTRY
aurora_d3d12_video_GetCaps(
   D3D12DDI_HDEVICE hDrvDevice,
   CONST D3D12DDIARG_VIDEO_GETCAPS_0020 *pArgs)
{
   (void)hDrvDevice;
   if (!pArgs || !pArgs->pData)
      return E_INVALIDARG;

   bool avd_ready = false, ave_ready = false;
   uint32_t avd_caps = 0u, ave_caps = 0u;

   HRESULT hr = S_OK;

   switch (pArgs->Type) {
   case D3D12DDICAPS_TYPE_VIDEO_0053_FEATURE_AREA_SUPPORT: {
      if (pArgs->DataSize < sizeof(D3D12DDI_VIDEO_FEATURE_AREA_SUPPORT_DATA_0053))
         return E_INVALIDARG;
      aurora_d3d12_video_probe_live_caps(&avd_ready, &avd_caps,
                                         &ave_ready, &ave_caps);
      D3D12DDI_VIDEO_FEATURE_AREA_SUPPORT_DATA_0053 *d =
         (D3D12DDI_VIDEO_FEATURE_AREA_SUPPORT_DATA_0053 *)pArgs->pData;
      d->VideoDecodeSupport = avd_ready ? TRUE : FALSE;
      d->VideoProcessSupport = FALSE;
      d->VideoEncodeSupport = ave_ready ? TRUE : FALSE;
      aurora_d3d12_log("VideoGetCaps FEATURE_AREA_SUPPORT -> dec=%d proc=%d enc=%d (avd_caps=0x%x ave_caps=0x%x)",
                       d->VideoDecodeSupport ? 1 : 0,
                       d->VideoProcessSupport ? 1 : 0,
                       d->VideoEncodeSupport ? 1 : 0,
                       avd_caps, ave_caps);
      break;
   }

   case D3D12DDICAPS_TYPE_VIDEO_0032_DECODE_PROFILE_COUNT: {
      if (pArgs->DataSize < sizeof(D3D12DDI_VIDEO_DECODE_PROFILE_COUNT_DATA_0032))
         return E_INVALIDARG;
      aurora_d3d12_video_probe_live_caps(&avd_ready, &avd_caps, NULL, NULL);
      D3D12DDI_VIDEO_DECODE_PROFILE_COUNT_DATA_0032 *d =
         (D3D12DDI_VIDEO_DECODE_PROFILE_COUNT_DATA_0032 *)pArgs->pData;
      UINT count = 0u;
      if (avd_ready) {
         if (avd_caps & AURORA_D3D12_AVD_CAP_H264)
            count += 1u;
         if (avd_caps & AURORA_D3D12_AVD_CAP_HEVC)
            count += 2u; /* Main + Main10 */
      }
      d->ProfileCount = count;
      aurora_d3d12_log("VideoGetCaps DECODE_PROFILE_COUNT node=%u -> %u",
                       d->NodeIndex, count);
      break;
   }

   case D3D12DDICAPS_TYPE_VIDEO_0020_DECODE_PROFILES: {
      if (pArgs->DataSize < sizeof(D3D12DDI_VIDEO_DECODE_PROFILES_DATA_0020))
         return E_INVALIDARG;
      aurora_d3d12_video_probe_live_caps(&avd_ready, &avd_caps, NULL, NULL);
      D3D12DDI_VIDEO_DECODE_PROFILES_DATA_0020 *d =
         (D3D12DDI_VIDEO_DECODE_PROFILES_DATA_0020 *)pArgs->pData;
      GUID profiles[3];
      UINT count = 0u;
      if (avd_ready) {
         if (avd_caps & AURORA_D3D12_AVD_CAP_H264)
            profiles[count++] = AURORA_VIDEO_PROFILE_H264;
         if (avd_caps & AURORA_D3D12_AVD_CAP_HEVC) {
            profiles[count++] = AURORA_VIDEO_PROFILE_HEVC_MAIN;
            profiles[count++] = AURORA_VIDEO_PROFILE_HEVC_MAIN10;
         }
      }
      if (d->ProfileCount > 0u) {
         if (!d->pProfiles || d->ProfileCount > count)
            return E_INVALIDARG;
         memcpy(d->pProfiles, profiles, d->ProfileCount * sizeof(GUID));
      }
      break;
   }

   case D3D12DDICAPS_TYPE_VIDEO_0032_DECODE_FORMAT_COUNT: {
      if (pArgs->DataSize < sizeof(D3D12DDI_VIDEO_DECODE_FORMAT_COUNT_DATA_0032))
         return E_INVALIDARG;
      aurora_d3d12_video_probe_live_caps(&avd_ready, &avd_caps, NULL, NULL);
      D3D12DDI_VIDEO_DECODE_FORMAT_COUNT_DATA_0032 *d =
         (D3D12DDI_VIDEO_DECODE_FORMAT_COUNT_DATA_0032 *)pArgs->pData;
      d->FormatCount =
         decode_config_supported(&d->Configuration, avd_ready, avd_caps, NULL)
            ? 1u : 0u;
      aurora_d3d12_log("VideoGetCaps DECODE_FORMAT_COUNT prof=%08lx enc=%08lx interlace=%u -> %u",
                       (unsigned long)d->Configuration.DecodeProfile.Data1,
                       (unsigned long)d->Configuration.BitstreamEncryption.Data1,
                       (unsigned)d->Configuration.InterlaceType,
                       d->FormatCount);
      break;
   }

   case D3D12DDICAPS_TYPE_VIDEO_0020_DECODE_FORMATS: {
      if (pArgs->DataSize < sizeof(D3D12DDI_VIDEO_DECODE_FORMATS_DATA_0020))
         return E_INVALIDARG;
      aurora_d3d12_video_probe_live_caps(&avd_ready, &avd_caps, NULL, NULL);
      D3D12DDI_VIDEO_DECODE_FORMATS_DATA_0020 *d =
         (D3D12DDI_VIDEO_DECODE_FORMATS_DATA_0020 *)pArgs->pData;
      enum aurora_video_decode_profile_kind kind = AURORA_VDEC_NONE;
      bool ok = decode_config_supported(&d->Configuration, avd_ready, avd_caps, &kind);
      if (d->FormatCount > 0u) {
         if (!ok || !d->pOutputFormats || d->FormatCount > 1u)
            return E_INVALIDARG;
         d->pOutputFormats[0] = decode_profile_output_format(kind);
      }
      break;
   }

   case D3D12DDICAPS_TYPE_VIDEO_0020_DECODE_SUPPORT: {
      if (pArgs->DataSize < sizeof(D3D12DDI_VIDEO_DECODE_SUPPORT_DATA_0020))
         return E_INVALIDARG;
      aurora_d3d12_video_probe_live_caps(&avd_ready, &avd_caps, NULL, NULL);
      D3D12DDI_VIDEO_DECODE_SUPPORT_DATA_0020 *d =
         (D3D12DDI_VIDEO_DECODE_SUPPORT_DATA_0020 *)pArgs->pData;
      enum aurora_video_decode_profile_kind kind = AURORA_VDEC_NONE;
      bool ok = decode_config_supported(&d->Configuration, avd_ready, avd_caps, &kind) &&
                d->DecodeFormat == decode_profile_output_format(kind) &&
                decode_resolution_supported(kind, d->Width, d->Height);
      if (ok) {
         d->SupportFlags = D3D12DDI_VIDEO_DECODE_SUPPORT_FLAG_0020_SUPPORTED;
         d->ConfigurationFlags = D3D12DDI_VIDEO_DECODE_CONFIGURATION_FLAG_0020_NONE;
         d->DecodeTier = D3D12DDI_VIDEO_DECODE_TIER_0020_2;
      } else {
         d->SupportFlags = D3D12DDI_VIDEO_DECODE_SUPPORT_FLAG_0020_NONE;
         d->ConfigurationFlags = D3D12DDI_VIDEO_DECODE_CONFIGURATION_FLAG_0020_NONE;
         d->DecodeTier = D3D12DDI_VIDEO_DECODE_TIER_0020_NOT_SUPPORTED;
      }
      aurora_d3d12_log("VideoGetCaps DECODE_SUPPORT prof=%08lx enc=%08lx %ux%u fmt=%u -> flags=0x%x tier=%u",
                       (unsigned long)d->Configuration.DecodeProfile.Data1,
                       (unsigned long)d->Configuration.BitstreamEncryption.Data1,
                       d->Width, d->Height, (unsigned)d->DecodeFormat,
                       (unsigned)d->SupportFlags, (unsigned)d->DecodeTier);
      break;
   }

   case D3D12DDICAPS_TYPE_VIDEO_0032_DECODE_BITSTREAM_ENCRYPTION_SCHEME_COUNT: {
      if (pArgs->DataSize <
          sizeof(D3D12DDI_VIDEO_DECODE_BITSTREAM_ENCRYPTION_SCHEME_COUNT_DATA_0032))
         return E_INVALIDARG;
      D3D12DDI_VIDEO_DECODE_BITSTREAM_ENCRYPTION_SCHEME_COUNT_DATA_0032 *d =
         (D3D12DDI_VIDEO_DECODE_BITSTREAM_ENCRYPTION_SCHEME_COUNT_DATA_0032 *)pArgs->pData;
      d->BitstreamEncryptionSchemeCount = 0u;
      break;
   }

   case D3D12DDICAPS_TYPE_VIDEO_0020_DECODE_BITSTREAM_ENCRYPTION_SCHEMES: {
      if (pArgs->DataSize <
          sizeof(D3D12DDI_VIDEO_DECODE_BITSTREAM_ENCRYPTION_SCHEMES_DATA_0020))
         return E_INVALIDARG;
      break;
   }

   case D3D12DDICAPS_TYPE_VIDEO_0020_DECODE_CONVERSION_SUPPORT: {
      if (pArgs->DataSize <
          sizeof(D3D12DDI_VIDEO_DECODE_CONVERSION_SUPPORT_DATA_0032))
         return E_INVALIDARG;
      D3D12DDI_VIDEO_DECODE_CONVERSION_SUPPORT_DATA_0032 *d =
         (D3D12DDI_VIDEO_DECODE_CONVERSION_SUPPORT_DATA_0032 *)pArgs->pData;
      d->SupportFlags = D3D12DDI_VIDEO_DECODE_CONVERSION_SUPPORT_FLAG_0020_NONE;
      memset(&d->ScaleSupport, 0, sizeof(d->ScaleSupport));
      break;
   }

   case D3D12DDICAPS_TYPE_VIDEO_0032_DECODER_HEAP_SIZE: {
      if (pArgs->DataSize >= sizeof(D3D12DDI_VIDEO_DECODER_HEAP_SIZE_DATA_0072)) {
         D3D12DDI_VIDEO_DECODER_HEAP_SIZE_DATA_0072 *d =
            (D3D12DDI_VIDEO_DECODER_HEAP_SIZE_DATA_0072 *)pArgs->pData;
         d->MemoryPoolL0Size = estimate_decoder_heap_bytes(
            d->DecodeWidth, d->DecodeHeight, d->Format,
            d->MaxDecodePictureBufferCount);
         d->MemoryPoolL1Size = 0u;
      } else if (pArgs->DataSize >= sizeof(D3D12DDI_VIDEO_DECODER_HEAP_SIZE_DATA_0033)) {
         D3D12DDI_VIDEO_DECODER_HEAP_SIZE_DATA_0033 *d =
            (D3D12DDI_VIDEO_DECODER_HEAP_SIZE_DATA_0033 *)pArgs->pData;
         d->MemoryPoolL0Size = estimate_decoder_heap_bytes(
            d->VideoDecoderHeapDesc.DecodeWidth,
            d->VideoDecoderHeapDesc.DecodeHeight,
            d->VideoDecoderHeapDesc.Format,
            d->VideoDecoderHeapDesc.MaxDecodePictureBufferCount);
         d->MemoryPoolL1Size = 0u;
      } else {
         return E_INVALIDARG;
      }
      break;
   }

   case D3D12DDICAPS_TYPE_VIDEO_0040_DECODE_HISTOGRAM: {
      if (pArgs->DataSize < sizeof(D3D12DDI_VIDEO_DECODE_HISTOGRAM_DATA_0041))
         return E_INVALIDARG;
      D3D12DDI_VIDEO_DECODE_HISTOGRAM_DATA_0041 *d =
         (D3D12DDI_VIDEO_DECODE_HISTOGRAM_DATA_0041 *)pArgs->pData;
      d->Components = 0;
      d->BinCount = 0u;
      d->CounterBitDepth = 0u;
      break;
   }

   case D3D12DDICAPS_TYPE_VIDEO_0072_DECODE_PROTECTED_RESOURCES: {
      if (pArgs->DataSize <
          sizeof(D3D12DDI_VIDEO_DECODE_PROTECTED_RESOURCES_DATA_0072))
         return E_INVALIDARG;
      D3D12DDI_VIDEO_DECODE_PROTECTED_RESOURCES_DATA_0072 *d =
         (D3D12DDI_VIDEO_DECODE_PROTECTED_RESOURCES_DATA_0072 *)pArgs->pData;
      d->SupportFlags = D3D12DDI_VIDEO_PROTECTED_RESOURCE_SUPPORT_FLAG_0072_NONE;
      break;
   }

   case D3D12DDICAPS_TYPE_VIDEO_0072_PROCESS_PROTECTED_RESOURCES: {
      if (pArgs->DataSize <
          sizeof(D3D12DDI_VIDEO_PROCESS_PROTECTED_RESOURCES_DATA_0072))
         return E_INVALIDARG;
      D3D12DDI_VIDEO_PROCESS_PROTECTED_RESOURCES_DATA_0072 *d =
         (D3D12DDI_VIDEO_PROCESS_PROTECTED_RESOURCES_DATA_0072 *)pArgs->pData;
      d->SupportFlags = D3D12DDI_VIDEO_PROTECTED_RESOURCE_SUPPORT_FLAG_0072_NONE;
      break;
   }

   case D3D12DDICAPS_TYPE_VIDEO_0072_MOTION_ESTIMATOR_PROTECTED_RESOURCES: {
      if (pArgs->DataSize <
          sizeof(D3D12DDI_VIDEO_MOTION_ESTIMATOR_PROTECTED_RESOURCES_DATA_0072))
         return E_INVALIDARG;
      D3D12DDI_VIDEO_MOTION_ESTIMATOR_PROTECTED_RESOURCES_DATA_0072 *d =
         (D3D12DDI_VIDEO_MOTION_ESTIMATOR_PROTECTED_RESOURCES_DATA_0072 *)pArgs->pData;
      d->SupportFlags = D3D12DDI_VIDEO_PROTECTED_RESOURCE_SUPPORT_FLAG_0072_NONE;
      break;
   }

   case D3D12DDICAPS_TYPE_VIDEO_0020_PROCESS_SUPPORT: {
      if (pArgs->DataSize < sizeof(D3D12DDI_VIDEO_PROCESS_SUPPORT_DATA_0032))
         return E_INVALIDARG;
      D3D12DDI_VIDEO_PROCESS_SUPPORT_DATA_0032 *d =
         (D3D12DDI_VIDEO_PROCESS_SUPPORT_DATA_0032 *)pArgs->pData;
      d->SupportFlags = D3D12DDI_VIDEO_PROCESS_SUPPORT_FLAG_0022_NONE;
      memset(&d->ScaleSupport, 0, sizeof(d->ScaleSupport));
      d->FeatureSupport = 0;
      d->DeinterlaceSupport = 0;
      d->AutoProcessingSupport = 0;
      d->FilterSupport = 0;
      memset(d->FilterRangeSupport, 0, sizeof(d->FilterRangeSupport));
      break;
   }

   case D3D12DDICAPS_TYPE_VIDEO_0020_PROCESS_MAX_INPUT_STREAMS: {
      if (pArgs->DataSize < sizeof(D3D12DDI_VIDEO_PROCESS_MAX_INPUT_STREAMS_DATA_0020))
         return E_INVALIDARG;
      D3D12DDI_VIDEO_PROCESS_MAX_INPUT_STREAMS_DATA_0020 *d =
         (D3D12DDI_VIDEO_PROCESS_MAX_INPUT_STREAMS_DATA_0020 *)pArgs->pData;
      d->MaxInputStreams = 0u;
      break;
   }

   case D3D12DDICAPS_TYPE_VIDEO_0020_PROCESS_REFERENCE_INFO: {
      if (pArgs->DataSize < sizeof(D3D12DDI_VIDEO_PROCESS_REFERENCE_INFO_DATA_0020))
         return E_INVALIDARG;
      D3D12DDI_VIDEO_PROCESS_REFERENCE_INFO_DATA_0020 *d =
         (D3D12DDI_VIDEO_PROCESS_REFERENCE_INFO_DATA_0020 *)pArgs->pData;
      d->PastFrames = 0u;
      d->FutureFrames = 0u;
      break;
   }

   case D3D12DDICAPS_TYPE_VIDEO_0032_PROCESSOR_SIZE: {
      if (pArgs->DataSize >= sizeof(D3D12DDI_VIDEO_PROCESSOR_SIZE_DATA_0072)) {
         D3D12DDI_VIDEO_PROCESSOR_SIZE_DATA_0072 *d =
            (D3D12DDI_VIDEO_PROCESSOR_SIZE_DATA_0072 *)pArgs->pData;
         d->MemoryPoolL0Size = 0u;
         d->MemoryPoolL1Size = 0u;
      } else if (pArgs->DataSize >= sizeof(D3D12DDI_VIDEO_PROCESSOR_SIZE_DATA_0043)) {
         D3D12DDI_VIDEO_PROCESSOR_SIZE_DATA_0043 *d =
            (D3D12DDI_VIDEO_PROCESSOR_SIZE_DATA_0043 *)pArgs->pData;
         d->MemoryPoolL0Size = 0u;
         d->MemoryPoolL1Size = 0u;
      } else {
         return E_INVALIDARG;
      }
      break;
   }

   case D3D12DDICAPS_TYPE_VIDEO_0053_MOTION_ESTIMATOR: {
      if (pArgs->DataSize < sizeof(D3D12DDI_VIDEO_MOTION_ESTIMATOR_DATA_0060))
         return E_INVALIDARG;
      D3D12DDI_VIDEO_MOTION_ESTIMATOR_DATA_0060 *d =
         (D3D12DDI_VIDEO_MOTION_ESTIMATOR_DATA_0060 *)pArgs->pData;
      d->BlockSizeFlags = 0;
      d->PrecisionFlags = 0;
      memset(&d->SizeRange, 0, sizeof(d->SizeRange));
      break;
   }

   case D3D12DDICAPS_TYPE_VIDEO_0053_MOTION_ESTIMATOR_SIZE: {
      if (pArgs->DataSize < sizeof(D3D12DDI_VIDEO_MOTION_ESTIMATOR_SIZE_DATA_0060))
         return E_INVALIDARG;
      D3D12DDI_VIDEO_MOTION_ESTIMATOR_SIZE_DATA_0060 *d =
         (D3D12DDI_VIDEO_MOTION_ESTIMATOR_SIZE_DATA_0060 *)pArgs->pData;
      d->MotionEstimatorMemoryPoolL0Size = 0u;
      d->MotionEstimatorMemoryPoolL1Size = 0u;
      d->MotionVectorHeapMemoryPoolL0Size = 0u;
      d->MotionVectorHeapMemoryPoolL1Size = 0u;
      break;
   }

   case D3D12DDICAPS_TYPE_VIDEO_0063_EXTENSION_COMMAND_COUNT: {
      if (pArgs->DataSize < sizeof(D3D12DDI_VIDEO_EXTENSION_COMMAND_COUNT_DATA_0063))
         return E_INVALIDARG;
      D3D12DDI_VIDEO_EXTENSION_COMMAND_COUNT_DATA_0063 *d =
         (D3D12DDI_VIDEO_EXTENSION_COMMAND_COUNT_DATA_0063 *)pArgs->pData;
      d->CommandCount = 0u;
      break;
   }

   case D3D12DDICAPS_TYPE_VIDEO_0032_CONTENT_PROTECTION_SYSTEM_COUNT: {
      if (pArgs->DataSize <
          sizeof(D3D12DDI_VIDEO_CONTENT_PROTECTION_SYSTEM_COUNT_DATA_0030))
         return E_INVALIDARG;
      D3D12DDI_VIDEO_CONTENT_PROTECTION_SYSTEM_COUNT_DATA_0030 *d =
         (D3D12DDI_VIDEO_CONTENT_PROTECTION_SYSTEM_COUNT_DATA_0030 *)pArgs->pData;
      d->ContentProtectionSystemCount = 0u;
      break;
   }

   case D3D12DDICAPS_TYPE_VIDEO_0032_CONTENT_PROTECTION_SYSTEM_SUPPORT: {
      if (pArgs->DataSize <
          sizeof(D3D12DDI_VIDEO_CONTENT_PROTECTION_SYSTEM_SUPPORT_DATA_0030))
         return E_INVALIDARG;
      break;
   }

   case D3D12DDICAPS_TYPE_VIDEO_0032_CRYPTO_SESSION_SUPPORT: {
      if (pArgs->DataSize <
          sizeof(D3D12DDI_VIDEO_CRYPTO_SESSION_SUPPORT_DATA_0030))
         return E_INVALIDARG;
      D3D12DDI_VIDEO_CRYPTO_SESSION_SUPPORT_DATA_0030 *d =
         (D3D12DDI_VIDEO_CRYPTO_SESSION_SUPPORT_DATA_0030 *)pArgs->pData;
      d->KeyBaseDataSize = 0u;
      d->Support = D3D12DDI_CRYPTO_SESSION_SUPPORT_FLAG_0030_NONE;
      break;
   }

   case D3D12DDICAPS_TYPE_VIDEO_0032_CRYPTO_SESSION_TRANSFORM_SUPPORT: {
      if (pArgs->DataSize <
          sizeof(D3D12DDI_VIDEO_CRYPTO_SESSION_TRANSFORM_SUPPORT_DATA_0030))
         return E_INVALIDARG;
      D3D12DDI_VIDEO_CRYPTO_SESSION_TRANSFORM_SUPPORT_DATA_0030 *d =
         (D3D12DDI_VIDEO_CRYPTO_SESSION_TRANSFORM_SUPPORT_DATA_0030 *)pArgs->pData;
      d->ProtectedOutputRequired = FALSE;
      d->InputAlignment = 0u;
      d->InputPreambleSize = 0u;
      d->OutputAlignment = 0u;
      d->OutputPreambleSize = 0u;
      d->Support = D3D12DDI_CRYPTO_SESSION_TRANSFORM_SUPPORT_FLAG_0030_NONE;
      break;
   }

   /* ---------------------------------------------------------------------
    * Video Encode Caps (backed by live \\.\AppleAve)
    * --------------------------------------------------------------------- */
   case D3D12DDICAPS_TYPE_VIDEO_0080_ENCODER_CODEC: {
      if (pArgs->DataSize < sizeof(D3D12DDICAPS_VIDEO_ENCODER_CODEC_DATA_0080))
         return E_INVALIDARG;
      aurora_d3d12_video_probe_live_caps(NULL, NULL, &ave_ready, &ave_caps);
      D3D12DDICAPS_VIDEO_ENCODER_CODEC_DATA_0080 *d =
         (D3D12DDICAPS_VIDEO_ENCODER_CODEC_DATA_0080 *)pArgs->pData;
      d->IsSupported =
         encode_codec_supported(d->Codec, ave_ready, ave_caps) ? TRUE : FALSE;
      break;
   }

   case D3D12DDICAPS_TYPE_VIDEO_0080_ENCODER_PROFILE_LEVEL: {
      if (pArgs->DataSize <
          sizeof(D3D12DDICAPS_VIDEO_ENCODER_PROFILE_LEVEL_DATA_0080_2))
         return E_INVALIDARG;
      aurora_d3d12_video_probe_live_caps(NULL, NULL, &ave_ready, &ave_caps);
      D3D12DDICAPS_VIDEO_ENCODER_PROFILE_LEVEL_DATA_0080_2 *d =
         (D3D12DDICAPS_VIDEO_ENCODER_PROFILE_LEVEL_DATA_0080_2 *)pArgs->pData;
      bool ok = encode_profile_supported(d->Codec, &d->Profile, ave_ready, ave_caps);
      d->IsSupported = ok ? TRUE : FALSE;
      if (ok) {
         if (d->Codec == D3D12DDI_VIDEO_ENCODER_CODEC_0080_H264) {
            if (d->MinSupportedLevel.pH264LevelSetting &&
                d->MinSupportedLevel.DataSize >=
                   sizeof(D3D12DDI_VIDEO_ENCODER_LEVELS_H264_0080)) {
               *d->MinSupportedLevel.pH264LevelSetting =
                  D3D12DDI_VIDEO_ENCODER_LEVELS_H264_0080_1;
            }
            if (d->MaxSupportedLevel.pH264LevelSetting &&
                d->MaxSupportedLevel.DataSize >=
                   sizeof(D3D12DDI_VIDEO_ENCODER_LEVELS_H264_0080)) {
               *d->MaxSupportedLevel.pH264LevelSetting =
                  D3D12DDI_VIDEO_ENCODER_LEVELS_H264_0080_51;
            }
         } else if (d->Codec == D3D12DDI_VIDEO_ENCODER_CODEC_0080_HEVC) {
            if (d->MinSupportedLevel.pHEVCLevelSetting &&
                d->MinSupportedLevel.DataSize >=
                   sizeof(D3D12DDI_VIDEO_ENCODER_LEVEL_TIER_CONSTRAINTS_HEVC_0080)) {
               d->MinSupportedLevel.pHEVCLevelSetting->Level =
                  D3D12DDI_VIDEO_ENCODER_LEVELS_HEVC_0080_1;
               d->MinSupportedLevel.pHEVCLevelSetting->Tier =
                  D3D12DDI_VIDEO_ENCODER_TIER_HEVC_0080_MAIN;
            }
            if (d->MaxSupportedLevel.pHEVCLevelSetting &&
                d->MaxSupportedLevel.DataSize >=
                   sizeof(D3D12DDI_VIDEO_ENCODER_LEVEL_TIER_CONSTRAINTS_HEVC_0080)) {
               d->MaxSupportedLevel.pHEVCLevelSetting->Level =
                  D3D12DDI_VIDEO_ENCODER_LEVELS_HEVC_0080_51;
               d->MaxSupportedLevel.pHEVCLevelSetting->Tier =
                  D3D12DDI_VIDEO_ENCODER_TIER_HEVC_0080_HIGH;
            }
         }
      }
      break;
   }

   case D3D12DDICAPS_TYPE_VIDEO_0080_ENCODER_OUTPUT_RESOLUTION_RATIOS_COUNT: {
      if (pArgs->DataSize <
          sizeof(D3D12DDICAPS_VIDEO_ENCODER_OUTPUT_RESOLUTION_RATIOS_COUNT_DATA_0080_2))
         return E_INVALIDARG;
      D3D12DDICAPS_VIDEO_ENCODER_OUTPUT_RESOLUTION_RATIOS_COUNT_DATA_0080_2 *d =
         (D3D12DDICAPS_VIDEO_ENCODER_OUTPUT_RESOLUTION_RATIOS_COUNT_DATA_0080_2 *)pArgs->pData;
      d->ResolutionRatiosCount = 0u;
      break;
   }

   case D3D12DDICAPS_TYPE_VIDEO_0080_ENCODER_OUTPUT_RESOLUTION: {
      if (pArgs->DataSize <
          sizeof(D3D12DDICAPS_VIDEO_ENCODER_OUTPUT_RESOLUTION_DATA_0080_2))
         return E_INVALIDARG;
      aurora_d3d12_video_probe_live_caps(NULL, NULL, &ave_ready, &ave_caps);
      D3D12DDICAPS_VIDEO_ENCODER_OUTPUT_RESOLUTION_DATA_0080_2 *d =
         (D3D12DDICAPS_VIDEO_ENCODER_OUTPUT_RESOLUTION_DATA_0080_2 *)pArgs->pData;
      bool ok = encode_codec_supported(d->Codec, ave_ready, ave_caps);
      d->IsSupported = ok ? TRUE : FALSE;
      if (ok) {
         d->MinResolutionSupported.Width = 128u;
         d->MinResolutionSupported.Height = 128u;
         d->MaxResolutionSupported.Width = 4096u;
         d->MaxResolutionSupported.Height = 2160u;
         d->ResolutionWidthMultipleRequirement = 2u;
         d->ResolutionHeightMultipleRequirement = 2u;
      } else {
         memset(&d->MinResolutionSupported, 0, sizeof(d->MinResolutionSupported));
         memset(&d->MaxResolutionSupported, 0, sizeof(d->MaxResolutionSupported));
         d->ResolutionWidthMultipleRequirement = 0u;
         d->ResolutionHeightMultipleRequirement = 0u;
      }
      break;
   }

   case D3D12DDICAPS_TYPE_VIDEO_0080_ENCODER_INPUT_FORMAT: {
      if (pArgs->DataSize <
          sizeof(D3D12DDICAPS_VIDEO_ENCODER_INPUT_FORMAT_DATA_0080_2))
         return E_INVALIDARG;
      aurora_d3d12_video_probe_live_caps(NULL, NULL, &ave_ready, &ave_caps);
      D3D12DDICAPS_VIDEO_ENCODER_INPUT_FORMAT_DATA_0080_2 *d =
         (D3D12DDICAPS_VIDEO_ENCODER_INPUT_FORMAT_DATA_0080_2 *)pArgs->pData;
      d->IsSupported =
         (encode_profile_supported(d->Codec, &d->Profile, ave_ready, ave_caps) &&
          d->Format == DXGI_FORMAT_NV12) ? TRUE : FALSE;
      break;
   }

   case D3D12DDICAPS_TYPE_VIDEO_0080_ENCODER_RATE_CONTROL_MODE: {
      if (pArgs->DataSize <
          sizeof(D3D12DDICAPS_VIDEO_ENCODER_RATE_CONTROL_MODE_DATA_0080))
         return E_INVALIDARG;
      aurora_d3d12_video_probe_live_caps(NULL, NULL, &ave_ready, &ave_caps);
      D3D12DDICAPS_VIDEO_ENCODER_RATE_CONTROL_MODE_DATA_0080 *d =
         (D3D12DDICAPS_VIDEO_ENCODER_RATE_CONTROL_MODE_DATA_0080 *)pArgs->pData;
      d->IsSupported =
         (encode_codec_supported(d->Codec, ave_ready, ave_caps) &&
          encode_rc_mode_supported(d->RateControlMode)) ? TRUE : FALSE;
      break;
   }

   case D3D12DDICAPS_TYPE_VIDEO_0080_ENCODER_INTRA_REFRESH_MODE: {
      if (pArgs->DataSize <
          sizeof(D3D12DDICAPS_VIDEO_ENCODER_INTRA_REFRESH_MODE_DATA_0080_2))
         return E_INVALIDARG;
      aurora_d3d12_video_probe_live_caps(NULL, NULL, &ave_ready, &ave_caps);
      D3D12DDICAPS_VIDEO_ENCODER_INTRA_REFRESH_MODE_DATA_0080_2 *d =
         (D3D12DDICAPS_VIDEO_ENCODER_INTRA_REFRESH_MODE_DATA_0080_2 *)pArgs->pData;
      d->IsSupported =
         (encode_profile_supported(d->Codec, &d->Profile, ave_ready, ave_caps) &&
          d->IntraRefreshMode == D3D12DDI_VIDEO_ENCODER_INTRA_REFRESH_MODE_NONE_0080)
            ? TRUE : FALSE;
      break;
   }

   case D3D12DDICAPS_TYPE_VIDEO_0080_ENCODER_FRAME_SUBREGION_LAYOUT_MODE: {
      if (pArgs->DataSize <
          sizeof(D3D12DDICAPS_VIDEO_ENCODER_FRAME_SUBREGION_LAYOUT_MODE_DATA_0080_2))
         return E_INVALIDARG;
      aurora_d3d12_video_probe_live_caps(NULL, NULL, &ave_ready, &ave_caps);
      D3D12DDICAPS_VIDEO_ENCODER_FRAME_SUBREGION_LAYOUT_MODE_DATA_0080_2 *d =
         (D3D12DDICAPS_VIDEO_ENCODER_FRAME_SUBREGION_LAYOUT_MODE_DATA_0080_2 *)pArgs->pData;
      d->IsSupported =
         (encode_profile_supported(d->Codec, &d->Profile, ave_ready, ave_caps) &&
          d->SubregionMode ==
             D3D12DDI_VIDEO_ENCODER_FRAME_SUBREGION_LAYOUT_MODE_0080_FULL_FRAME)
            ? TRUE : FALSE;
      break;
   }

   case D3D12DDICAPS_TYPE_VIDEO_0080_ENCODER_CODEC_PICTURE_CONTROL_SUPPORT: {
      if (pArgs->DataSize <
          sizeof(D3D12DDICAPS_VIDEO_ENCODER_CODEC_PICTURE_CONTROL_SUPPORT_DATA_0080_2))
         return E_INVALIDARG;
      aurora_d3d12_video_probe_live_caps(NULL, NULL, &ave_ready, &ave_caps);
      D3D12DDICAPS_VIDEO_ENCODER_CODEC_PICTURE_CONTROL_SUPPORT_DATA_0080_2 *d =
         (D3D12DDICAPS_VIDEO_ENCODER_CODEC_PICTURE_CONTROL_SUPPORT_DATA_0080_2 *)pArgs->pData;
      bool ok = encode_profile_supported(d->Codec, &d->Profile, ave_ready, ave_caps);
      d->IsSupported = ok ? TRUE : FALSE;
      if (ok) {
         if (d->Codec == D3D12DDI_VIDEO_ENCODER_CODEC_0080_H264 &&
             d->PictureSupport.pH264Support &&
             d->PictureSupport.DataSize >=
                sizeof(D3D12DDI_VIDEO_ENCODER_CODEC_PICTURE_CONTROL_SUPPORT_H264_0080_2)) {
            d->PictureSupport.pH264Support->MaxL0ReferencesForP = 1u;
            d->PictureSupport.pH264Support->MaxL0ReferencesForB = 0u;
            d->PictureSupport.pH264Support->MaxL1ReferencesForB = 0u;
            d->PictureSupport.pH264Support->MaxLongTermReferences = 0u;
            d->PictureSupport.pH264Support->MaxDPBCapacity = 3u;
         } else if (d->Codec == D3D12DDI_VIDEO_ENCODER_CODEC_0080_HEVC &&
                    d->PictureSupport.pHEVCSupport &&
                    d->PictureSupport.DataSize >=
                       sizeof(D3D12DDI_VIDEO_ENCODER_CODEC_PICTURE_CONTROL_SUPPORT_HEVC_0080_2)) {
            d->PictureSupport.pHEVCSupport->MaxL0ReferencesForP = 1u;
            d->PictureSupport.pHEVCSupport->MaxL0ReferencesForB = 0u;
            d->PictureSupport.pHEVCSupport->MaxL1ReferencesForB = 0u;
            d->PictureSupport.pHEVCSupport->MaxLongTermReferences = 0u;
            d->PictureSupport.pHEVCSupport->MaxDPBCapacity = 3u;
         }
      }
      break;
   }

   case D3D12DDICAPS_TYPE_VIDEO_0080_ENCODER_CODEC_CONFIGURATION_SUPPORT: {
      if (pArgs->DataSize <
          sizeof(D3D12DDICAPS_VIDEO_ENCODER_CODEC_CONFIGURATION_SUPPORT_DATA_0083_0))
         return E_INVALIDARG;
      aurora_d3d12_video_probe_live_caps(NULL, NULL, &ave_ready, &ave_caps);
      D3D12DDICAPS_VIDEO_ENCODER_CODEC_CONFIGURATION_SUPPORT_DATA_0083_0 *d =
         (D3D12DDICAPS_VIDEO_ENCODER_CODEC_CONFIGURATION_SUPPORT_DATA_0083_0 *)pArgs->pData;
      bool ok = encode_profile_supported(d->Codec, &d->Profile, ave_ready, ave_caps);
      d->IsSupported = ok ? TRUE : FALSE;
      if (ok) {
         if (d->Codec == D3D12DDI_VIDEO_ENCODER_CODEC_0080_H264 &&
             d->CodecSupportLimits.pH264Support &&
             d->CodecSupportLimits.DataSize >=
                sizeof(D3D12DDI_VIDEO_ENCODER_CODEC_CONFIGURATION_SUPPORT_H264_0082_0)) {
            d->CodecSupportLimits.pH264Support->SupportFlags =
               D3D12DDI_VIDEO_ENCODER_CODEC_CONFIGURATION_SUPPORT_H264_FLAG_0080_CABAC_ENCODING_SUPPORT;
            d->CodecSupportLimits.pH264Support->DisableDeblockingFilterSupportedModes =
               D3D12DDI_VIDEO_ENCODER_CODEC_CONFIGURATION_H264_SLICES_DEBLOCKING_MODE_0082_0_FLAG_0_ALL_LUMA_CHROMA_SLICE_BLOCK_EDGES_ALWAYS_FILTERED;
         } else if (d->Codec == D3D12DDI_VIDEO_ENCODER_CODEC_0080_HEVC &&
                    d->CodecSupportLimits.pHEVCSupport &&
                    d->CodecSupportLimits.DataSize >=
                       sizeof(D3D12DDI_VIDEO_ENCODER_CODEC_CONFIGURATION_SUPPORT_HEVC_0083_0)) {
            d->CodecSupportLimits.pHEVCSupport->SupportFlags =
               D3D12DDI_VIDEO_ENCODER_CODEC_CONFIGURATION_SUPPORT_HEVC_FLAG_0083_0_SAO_FILTER_SUPPORT;
            d->CodecSupportLimits.pHEVCSupport->MinLumaCodingUnitSize =
               D3D12DDI_VIDEO_ENCODER_CODEC_CONFIGURATION_HEVC_0080_CUSIZE_8x8;
            d->CodecSupportLimits.pHEVCSupport->MaxLumaCodingUnitSize =
               D3D12DDI_VIDEO_ENCODER_CODEC_CONFIGURATION_HEVC_0080_CUSIZE_64x64;
            d->CodecSupportLimits.pHEVCSupport->MinLumaTransformUnitSize =
               D3D12DDI_VIDEO_ENCODER_CODEC_CONFIGURATION_HEVC_TUSIZE_0082_0_4x4;
            d->CodecSupportLimits.pHEVCSupport->MaxLumaTransformUnitSize =
               D3D12DDI_VIDEO_ENCODER_CODEC_CONFIGURATION_HEVC_TUSIZE_0082_0_32x32;
            d->CodecSupportLimits.pHEVCSupport->max_transform_hierarchy_depth_inter = 2u;
            d->CodecSupportLimits.pHEVCSupport->max_transform_hierarchy_depth_intra = 2u;
         }
      }
      break;
   }

   case D3D12DDICAPS_TYPE_VIDEO_0080_ENCODER_HEAP_SIZE: {
      if (pArgs->DataSize <
          sizeof(D3D12DDICAPS_VIDEO_ENCODER_HEAP_SIZE_DATA_0080_2))
         return E_INVALIDARG;
      aurora_d3d12_video_probe_live_caps(NULL, NULL, &ave_ready, &ave_caps);
      D3D12DDICAPS_VIDEO_ENCODER_HEAP_SIZE_DATA_0080_2 *d =
         (D3D12DDICAPS_VIDEO_ENCODER_HEAP_SIZE_DATA_0080_2 *)pArgs->pData;
      bool ok = encode_profile_supported(d->HeapDesc.EncodeCodec,
                                         &d->HeapDesc.EncodeProfile,
                                         ave_ready, ave_caps);
      uint64_t max_frame = 0u;
      if (ok && d->HeapDesc.ResolutionsListCount > 0u && d->HeapDesc.pResolutionList) {
         for (UINT i = 0; i < d->HeapDesc.ResolutionsListCount; i++) {
            uint32_t w = d->HeapDesc.pResolutionList[i].Width;
            uint32_t h = d->HeapDesc.pResolutionList[i].Height;
            if (!encode_resolution_supported(w, h)) {
               ok = false;
               break;
            }
            uint64_t f = ((uint64_t)w * (uint64_t)h * 3ull) / 2ull;
            if (f > max_frame)
               max_frame = f;
         }
      }
      d->IsSupported = ok ? TRUE : FALSE;
      if (ok) {
         uint64_t l0 = max_frame * 4ull;
         const uint64_t min_l0 = 16ull * 1024ull * 1024ull;
         if (l0 < min_l0)
            l0 = min_l0;
         d->MemoryPoolL0Size = (l0 + 65535ull) & ~65535ull;
         d->MemoryPoolL1Size = 0u;
      } else {
         d->MemoryPoolL0Size = 0u;
         d->MemoryPoolL1Size = 0u;
      }
      break;
   }

   case D3D12DDICAPS_TYPE_VIDEO_0080_ENCODER_RESOURCE_REQUIREMENTS: {
      if (pArgs->DataSize <
          sizeof(D3D12DDICAPS_VIDEO_ENCODER_RESOURCE_REQUIREMENTS_DATA_0080_2))
         return E_INVALIDARG;
      aurora_d3d12_video_probe_live_caps(NULL, NULL, &ave_ready, &ave_caps);
      D3D12DDICAPS_VIDEO_ENCODER_RESOURCE_REQUIREMENTS_DATA_0080_2 *d =
         (D3D12DDICAPS_VIDEO_ENCODER_RESOURCE_REQUIREMENTS_DATA_0080_2 *)pArgs->pData;
      bool ok = encode_profile_supported(d->Codec, &d->Profile, ave_ready, ave_caps) &&
                d->InputFormat == DXGI_FORMAT_NV12 &&
                encode_resolution_supported(d->PictureTargetResolution.Width,
                                            d->PictureTargetResolution.Height);
      d->IsSupported = ok ? TRUE : FALSE;
      if (ok) {
         d->CompressedBitstreamBufferAccessAlignment = 64u;
         d->EncoderMetadataBufferAccessAlignment = 4096u;
         d->MaxEncoderOutputMetadataBufferSize = 4096u;
      } else {
         d->CompressedBitstreamBufferAccessAlignment = 0u;
         d->EncoderMetadataBufferAccessAlignment = 0u;
         d->MaxEncoderOutputMetadataBufferSize = 0u;
      }
      break;
   }

   case D3D12DDICAPS_TYPE_VIDEO_0080_ENCODER_SUPPORT: {
      if (pArgs->DataSize < sizeof(D3D12DDICAPS_VIDEO_ENCODER_SUPPORT_DATA_0083_0))
         return E_INVALIDARG;
      aurora_d3d12_video_probe_live_caps(NULL, NULL, &ave_ready, &ave_caps);
      D3D12DDICAPS_VIDEO_ENCODER_SUPPORT_DATA_0083_0 *d =
         (D3D12DDICAPS_VIDEO_ENCODER_SUPPORT_DATA_0083_0 *)pArgs->pData;
      uint32_t vflags = D3D12DDI_VIDEO_ENCODER_VALIDATION_FLAG_0082_0_NONE;

      if (!encode_codec_supported(d->Codec, ave_ready, ave_caps))
         vflags |= D3D12DDI_VIDEO_ENCODER_VALIDATION_FLAG_0082_0_CODEC_NOT_SUPPORTED;
      if (d->InputFormat != DXGI_FORMAT_NV12)
         vflags |= D3D12DDI_VIDEO_ENCODER_VALIDATION_FLAG_0082_0_INPUT_FORMAT_NOT_SUPPORTED;
      if (!encode_rc_mode_supported(d->RateControl.Mode))
         vflags |= D3D12DDI_VIDEO_ENCODER_VALIDATION_FLAG_0082_0_RATE_CONTROL_MODE_NOT_SUPPORTED;
      if (d->IntraRefresh != D3D12DDI_VIDEO_ENCODER_INTRA_REFRESH_MODE_NONE_0080)
         vflags |= D3D12DDI_VIDEO_ENCODER_VALIDATION_FLAG_0082_0_INTRA_REFRESH_MODE_NOT_SUPPORTED;
      if (d->SubregionFrameEncoding !=
          D3D12DDI_VIDEO_ENCODER_FRAME_SUBREGION_LAYOUT_MODE_0080_FULL_FRAME)
         vflags |= D3D12DDI_VIDEO_ENCODER_VALIDATION_FLAG_0082_0_SUBREGION_LAYOUT_MODE_NOT_SUPPORTED;

      uint32_t max_w = 1920u, max_h = 1080u;
      if (d->ResolutionsListCount == 0u || !d->pResolutionList) {
         vflags |= D3D12DDI_VIDEO_ENCODER_VALIDATION_FLAG_0082_0_RESOLUTION_NOT_SUPPORTED_IN_LIST;
      } else {
         max_w = 0u;
         max_h = 0u;
         for (UINT i = 0; i < d->ResolutionsListCount; i++) {
            uint32_t w = d->pResolutionList[i].Width;
            uint32_t h = d->pResolutionList[i].Height;
            if (!encode_resolution_supported(w, h))
               vflags |= D3D12DDI_VIDEO_ENCODER_VALIDATION_FLAG_0082_0_RESOLUTION_NOT_SUPPORTED_IN_LIST;
            if (w > max_w) max_w = w;
            if (h > max_h) max_h = h;
            if (d->pResolutionDependentSupport) {
               d->pResolutionDependentSupport[i].MaxSubregionsNumber = 1u;
               d->pResolutionDependentSupport[i].MaxIntraRefreshFrameDuration = 0u;
               d->pResolutionDependentSupport[i].SubregionBlockPixelsSize = 16u;
               d->pResolutionDependentSupport[i].QPMapRegionPixelsSize = 16u;
            }
         }
      }

      d->ValidationFlags = (D3D12DDI_VIDEO_ENCODER_VALIDATION_FLAGS_0082_0)vflags;
      d->MaxReferenceFramesInDPB = 3u;
      if (vflags == D3D12DDI_VIDEO_ENCODER_VALIDATION_FLAG_0082_0_NONE) {
         d->SupportFlags =
            (D3D12DDI_VIDEO_ENCODER_SUPPORT_FLAGS_0083_0)(
               D3D12DDI_VIDEO_ENCODER_SUPPORT_FLAG_0083_0_GENERAL_SUPPORT_OK |
               D3D12DDI_VIDEO_ENCODER_SUPPORT_FLAG_0083_0_RATE_CONTROL_RECONFIGURATION_AVAILABLE);
      } else {
         d->SupportFlags = D3D12DDI_VIDEO_ENCODER_SUPPORT_FLAG_0083_0_NONE;
      }

      if (d->Codec == D3D12DDI_VIDEO_ENCODER_CODEC_0080_H264) {
         if (d->SuggestedProfile.pH264Profile &&
             d->SuggestedProfile.DataSize >=
                sizeof(D3D12DDI_VIDEO_ENCODER_PROFILE_H264_0080)) {
            *d->SuggestedProfile.pH264Profile =
               D3D12DDI_VIDEO_ENCODER_PROFILE_H264_0080_MAIN;
         }
         if (d->SuggestedLevel.pH264LevelSetting &&
             d->SuggestedLevel.DataSize >=
                sizeof(D3D12DDI_VIDEO_ENCODER_LEVELS_H264_0080)) {
            *d->SuggestedLevel.pH264LevelSetting = suggest_h264_level(max_w, max_h);
         }
      } else if (d->Codec == D3D12DDI_VIDEO_ENCODER_CODEC_0080_HEVC) {
         if (d->SuggestedProfile.pHEVCProfile &&
             d->SuggestedProfile.DataSize >=
                sizeof(D3D12DDI_VIDEO_ENCODER_PROFILE_HEVC_0080)) {
            *d->SuggestedProfile.pHEVCProfile =
               D3D12DDI_VIDEO_ENCODER_PROFILE_HEVC_0080_MAIN;
         }
         if (d->SuggestedLevel.pHEVCLevelSetting &&
             d->SuggestedLevel.DataSize >=
                sizeof(D3D12DDI_VIDEO_ENCODER_LEVEL_TIER_CONSTRAINTS_HEVC_0080)) {
            d->SuggestedLevel.pHEVCLevelSetting->Level =
               suggest_hevc_level(max_w, max_h);
            d->SuggestedLevel.pHEVCLevelSetting->Tier =
               D3D12DDI_VIDEO_ENCODER_TIER_HEVC_0080_MAIN;
         }
      }
      break;
   }

   default:
      hr = E_INVALIDARG;
      break;
   }

   aurora_d3d12_log("VideoGetCaps type=%u size=%u -> hr=0x%08x",
                    (unsigned)pArgs->Type, pArgs->DataSize, (unsigned)hr);
   return hr;
}

/* =========================================================================
 * D3D12 Video Objects (Decoder, DecoderHeap, Encoder, EncoderHeap)
 * ========================================================================= */
struct aurora_d3d12_video_decoder {
   struct aurora_d3d12_device *dev;
   D3D12DDI_VIDEO_DECODE_CONFIGURATION_0020 config;
   enum aurora_video_decode_profile_kind kind;
};

struct aurora_d3d12_video_decoder_heap {
   struct aurora_d3d12_device *dev;
   D3D12DDI_VIDEO_DECODE_CONFIGURATION_0020 config;
   uint32_t width;
   uint32_t height;
   DXGI_FORMAT format;
   uint32_t max_dpb;
};

struct aurora_d3d12_video_encoder {
   struct aurora_d3d12_device *dev;
   D3D12DDI_VIDEO_ENCODER_CODEC_0080 codec;
   DXGI_FORMAT input_format;
};

struct aurora_d3d12_video_encoder_heap {
   struct aurora_d3d12_device *dev;
   D3D12DDI_VIDEO_ENCODER_CODEC_0080 codec;
   uint32_t max_width;
   uint32_t max_height;
};

static SIZE_T APIENTRY
aurora_d3d12_CalcPrivateVideoDecoderSize_0072(
   D3D12DDI_HDEVICE hDrvDevice,
   CONST D3D12DDIARG_CREATE_VIDEO_DECODER_0072 *pArgs)
{
   (void)hDrvDevice; (void)pArgs;
   return sizeof(struct aurora_d3d12_video_decoder);
}

static HRESULT APIENTRY
aurora_d3d12_CreateVideoDecoder_0072(
   D3D12DDI_HDEVICE hDrvDevice,
   CONST D3D12DDIARG_CREATE_VIDEO_DECODER_0072 *pArgs,
   D3D12DDI_HVIDEODECODER_0020 hDrvVideoDecoder)
{
   struct aurora_d3d12_video_decoder *dec =
      (struct aurora_d3d12_video_decoder *)hDrvVideoDecoder.pDrvPrivate;
   if (!dec || !pArgs)
      return E_INVALIDARG;

   bool avd_ready = false;
   uint32_t avd_caps = 0u;
   aurora_d3d12_video_probe_live_caps(&avd_ready, &avd_caps, NULL, NULL);

   enum aurora_video_decode_profile_kind kind = AURORA_VDEC_NONE;
   if (!decode_config_supported(&pArgs->Configuration, avd_ready, avd_caps, &kind))
      return E_INVALIDARG;

   memset(dec, 0, sizeof(*dec));
   dec->dev = (struct aurora_d3d12_device *)hDrvDevice.pDrvPrivate;
   dec->config = pArgs->Configuration;
   dec->kind = kind;
   return S_OK;
}

static VOID APIENTRY
aurora_d3d12_DestroyVideoDecoder(
   D3D12DDI_HDEVICE hDrvDevice,
   D3D12DDI_HVIDEODECODER_0020 hDrvVideoDecoder)
{
   (void)hDrvDevice;
   struct aurora_d3d12_video_decoder *dec =
      (struct aurora_d3d12_video_decoder *)hDrvVideoDecoder.pDrvPrivate;
   if (dec)
      memset(dec, 0, sizeof(*dec));
}

static SIZE_T APIENTRY
aurora_d3d12_CalcPrivateVideoDecoderHeapSize_0072(
   D3D12DDI_HDEVICE hDrvDevice,
   CONST D3D12DDIARG_CREATE_VIDEO_DECODER_HEAP_0072 *pArgs)
{
   (void)hDrvDevice; (void)pArgs;
   return sizeof(struct aurora_d3d12_video_decoder_heap);
}

static HRESULT APIENTRY
aurora_d3d12_CreateVideoDecoderHeap_0072(
   D3D12DDI_HDEVICE hDrvDevice,
   CONST D3D12DDIARG_CREATE_VIDEO_DECODER_HEAP_0072 *pArgs,
   D3D12DDI_HVIDEODECODERHEAP_0032 hDrvVideoDecoderHeap)
{
   struct aurora_d3d12_video_decoder_heap *heap =
      (struct aurora_d3d12_video_decoder_heap *)hDrvVideoDecoderHeap.pDrvPrivate;
   if (!heap || !pArgs)
      return E_INVALIDARG;

   bool avd_ready = false;
   uint32_t avd_caps = 0u;
   aurora_d3d12_video_probe_live_caps(&avd_ready, &avd_caps, NULL, NULL);

   enum aurora_video_decode_profile_kind kind = AURORA_VDEC_NONE;
   if (!decode_config_supported(&pArgs->Configuration, avd_ready, avd_caps, &kind) ||
       pArgs->Format != decode_profile_output_format(kind) ||
       !decode_resolution_supported(kind, pArgs->DecodeWidth, pArgs->DecodeHeight))
      return E_INVALIDARG;

   memset(heap, 0, sizeof(*heap));
   heap->dev = (struct aurora_d3d12_device *)hDrvDevice.pDrvPrivate;
   heap->config = pArgs->Configuration;
   heap->width = pArgs->DecodeWidth;
   heap->height = pArgs->DecodeHeight;
   heap->format = pArgs->Format;
   heap->max_dpb = pArgs->MaxDecodePictureBufferCount;
   return S_OK;
}

static VOID APIENTRY
aurora_d3d12_DestroyVideoDecoderHeap(
   D3D12DDI_HDEVICE hDrvDevice,
   D3D12DDI_HVIDEODECODERHEAP_0032 hDrvVideoDecoderHeap)
{
   (void)hDrvDevice;
   struct aurora_d3d12_video_decoder_heap *heap =
      (struct aurora_d3d12_video_decoder_heap *)hDrvVideoDecoderHeap.pDrvPrivate;
   if (heap)
      memset(heap, 0, sizeof(*heap));
}

static SIZE_T APIENTRY
aurora_d3d12_CalcPrivateVideoProcessorSize_0072(
   D3D12DDI_HDEVICE hDrvDevice,
   CONST D3D12DDIARG_CREATE_VIDEO_PROCESSOR_0072 *pArgs)
{
   (void)hDrvDevice; (void)pArgs;
   return 64u;
}

static HRESULT APIENTRY
aurora_d3d12_CreateVideoProcessor_0072(
   D3D12DDI_HDEVICE hDrvDevice,
   CONST D3D12DDIARG_CREATE_VIDEO_PROCESSOR_0072 *pArgs,
   D3D12DDI_HVIDEOPROCESSOR_0020 hDrvVideoProcessor)
{
   (void)hDrvDevice; (void)pArgs; (void)hDrvVideoProcessor;
   return E_NOTIMPL;
}

static VOID APIENTRY
aurora_d3d12_DestroyVideoProcessor(
   D3D12DDI_HDEVICE hDrvDevice,
   D3D12DDI_HVIDEOPROCESSOR_0020 hDrvVideoProcessor)
{
   (void)hDrvDevice; (void)hDrvVideoProcessor;
}

static SIZE_T APIENTRY
aurora_d3d12_CalcPrivateVideoMotionEstimatorSize_0060(
   D3D12DDI_HDEVICE hDrvDevice,
   CONST D3D12DDIARG_CREATE_VIDEO_MOTION_ESTIMATOR_0060 *pArgs)
{
   (void)hDrvDevice; (void)pArgs;
   return 64u;
}

static HRESULT APIENTRY
aurora_d3d12_CreateVideoMotionEstimator_0060(
   D3D12DDI_HDEVICE hDrvDevice,
   CONST D3D12DDIARG_CREATE_VIDEO_MOTION_ESTIMATOR_0060 *pArgs,
   D3D12DDI_HVIDEOMOTIONESTIMATOR_0053 hDrvMotionEstimator)
{
   (void)hDrvDevice; (void)pArgs; (void)hDrvMotionEstimator;
   return E_NOTIMPL;
}

static VOID APIENTRY
aurora_d3d12_DestroyVideoMotionEstimator(
   D3D12DDI_HDEVICE hDrvDevice,
   D3D12DDI_HVIDEOMOTIONESTIMATOR_0053 hDrvMotionEstimator)
{
   (void)hDrvDevice; (void)hDrvMotionEstimator;
}

static SIZE_T APIENTRY
aurora_d3d12_CalcPrivateVideoMotionVectorHeapSize_0060(
   D3D12DDI_HDEVICE hDrvDevice,
   CONST D3D12DDIARG_CREATE_VIDEO_MOTION_VECTOR_HEAP_0060 *pArgs)
{
   (void)hDrvDevice; (void)pArgs;
   return 64u;
}

static HRESULT APIENTRY
aurora_d3d12_CreateVideoMotionVectorHeap_0060(
   D3D12DDI_HDEVICE hDrvDevice,
   CONST D3D12DDIARG_CREATE_VIDEO_MOTION_VECTOR_HEAP_0060 *pArgs,
   D3D12DDI_HVIDEOMOTIONVECTORHEAP_0053 hDrvMotionVectorHeap)
{
   (void)hDrvDevice; (void)pArgs; (void)hDrvMotionVectorHeap;
   return E_NOTIMPL;
}

static VOID APIENTRY
aurora_d3d12_DestroyVideoMotionVectorHeap(
   D3D12DDI_HDEVICE hDrvDevice,
   D3D12DDI_HVIDEOMOTIONVECTORHEAP_0053 hDrvMotionVectorHeap)
{
   (void)hDrvDevice; (void)hDrvMotionVectorHeap;
}

static SIZE_T APIENTRY
aurora_d3d12_CalcPrivateVideoExtensionCommandSize_0063(
   D3D12DDI_HDEVICE hDrvDevice,
   CONST D3D12DDIARG_CREATE_VIDEO_EXTENSION_COMMAND_0063 *pArgs)
{
   (void)hDrvDevice; (void)pArgs;
   return 64u;
}

static HRESULT APIENTRY
aurora_d3d12_CreateVideoExtensionCommand_0063(
   D3D12DDI_HDEVICE hDrvDevice,
   CONST D3D12DDIARG_CREATE_VIDEO_EXTENSION_COMMAND_0063 *pArgs,
   D3D12DDI_HVIDEOEXTENSIONCOMMAND_0063 hDrvVideoExtensionCommand)
{
   (void)hDrvDevice; (void)pArgs; (void)hDrvVideoExtensionCommand;
   return E_NOTIMPL;
}

static VOID APIENTRY
aurora_d3d12_DestroyVideoExtensionCommand_0063(
   D3D12DDI_HDEVICE hDrvDevice,
   D3D12DDI_HVIDEOEXTENSIONCOMMAND_0063 hDrvVideoExtensionCommand)
{
   (void)hDrvDevice; (void)hDrvVideoExtensionCommand;
}

static HRESULT APIENTRY
aurora_d3d12_ExecuteDeviceVideoExtensionCommand_0076(
   D3D12DDI_HDEVICE hDrvDevice,
   D3D12DDI_HVIDEOEXTENSIONCOMMAND_0063 hDrvVideoExtensionCommand,
   CONST void *pExecutionParameters,
   SIZE_T ExecutionParametersSizeInBytes,
   void *pOutputData,
   SIZE_T OutputDataSizeInBytes)
{
   (void)hDrvDevice; (void)hDrvVideoExtensionCommand;
   (void)pExecutionParameters; (void)ExecutionParametersSizeInBytes;
   (void)pOutputData; (void)OutputDataSizeInBytes;
   return E_NOTIMPL;
}

static SIZE_T APIENTRY
aurora_d3d12_CalcPrivateVideoEncoderSize_0082_0(
   D3D12DDI_HDEVICE hDrvDevice,
   const D3D12DDIARG_CREATE_VIDEO_ENCODER_0082_0 *pCreationArgs)
{
   (void)hDrvDevice; (void)pCreationArgs;
   return sizeof(struct aurora_d3d12_video_encoder);
}

static HRESULT APIENTRY
aurora_d3d12_CreateVideoEncoder_0082_0(
   D3D12DDI_HDEVICE hDrvDevice,
   const D3D12DDIARG_CREATE_VIDEO_ENCODER_0082_0 *pCreationArgs,
   D3D12DDI_HVIDEOENCODER_0080 hDrvVideoEncoder)
{
   struct aurora_d3d12_video_encoder *enc =
      (struct aurora_d3d12_video_encoder *)hDrvVideoEncoder.pDrvPrivate;
   if (!enc || !pCreationArgs)
      return E_INVALIDARG;

   bool ave_ready = false;
   uint32_t ave_caps = 0u;
   aurora_d3d12_video_probe_live_caps(NULL, NULL, &ave_ready, &ave_caps);

   if (!encode_profile_supported(pCreationArgs->EncodeCodec,
                                 &pCreationArgs->EncodeProfile,
                                 ave_ready, ave_caps) ||
       pCreationArgs->InputFormat != DXGI_FORMAT_NV12)
      return E_INVALIDARG;

   memset(enc, 0, sizeof(*enc));
   enc->dev = (struct aurora_d3d12_device *)hDrvDevice.pDrvPrivate;
   enc->codec = pCreationArgs->EncodeCodec;
   enc->input_format = pCreationArgs->InputFormat;
   return S_OK;
}

static VOID APIENTRY
aurora_d3d12_DestroyVideoEncoder_0080(
   D3D12DDI_HDEVICE hDrvDevice,
   D3D12DDI_HVIDEOENCODER_0080 hDrvVideoEncoder)
{
   (void)hDrvDevice;
   struct aurora_d3d12_video_encoder *enc =
      (struct aurora_d3d12_video_encoder *)hDrvVideoEncoder.pDrvPrivate;
   if (enc)
      memset(enc, 0, sizeof(*enc));
}

static SIZE_T APIENTRY
aurora_d3d12_CalcPrivateVideoEncoderHeapSize_0080_2(
   D3D12DDI_HDEVICE hDrvDevice,
   const D3D12DDIARG_CREATE_VIDEO_ENCODER_HEAP_0080_2 *pCreationArgs)
{
   (void)hDrvDevice; (void)pCreationArgs;
   return sizeof(struct aurora_d3d12_video_encoder_heap);
}

static HRESULT APIENTRY
aurora_d3d12_CreateVideoEncoderHeap_0080_2(
   D3D12DDI_HDEVICE hDrvDevice,
   const D3D12DDIARG_CREATE_VIDEO_ENCODER_HEAP_0080_2 *pCreationArgs,
   D3D12DDI_HVIDEOENCODERHEAP_0080 hDrvVideoEncoderHeap)
{
   struct aurora_d3d12_video_encoder_heap *heap =
      (struct aurora_d3d12_video_encoder_heap *)hDrvVideoEncoderHeap.pDrvPrivate;
   if (!heap || !pCreationArgs)
      return E_INVALIDARG;

   bool ave_ready = false;
   uint32_t ave_caps = 0u;
   aurora_d3d12_video_probe_live_caps(NULL, NULL, &ave_ready, &ave_caps);

   if (!encode_profile_supported(pCreationArgs->EncodeCodec,
                                 &pCreationArgs->EncodeProfile,
                                 ave_ready, ave_caps) ||
       pCreationArgs->ResolutionsListCount == 0u ||
       !pCreationArgs->pResolutionList)
      return E_INVALIDARG;

   uint32_t max_w = 0u, max_h = 0u;
   for (UINT i = 0; i < pCreationArgs->ResolutionsListCount; i++) {
      uint32_t w = pCreationArgs->pResolutionList[i].Width;
      uint32_t h = pCreationArgs->pResolutionList[i].Height;
      if (!encode_resolution_supported(w, h))
         return E_INVALIDARG;
      if (w > max_w) max_w = w;
      if (h > max_h) max_h = h;
   }

   memset(heap, 0, sizeof(*heap));
   heap->dev = (struct aurora_d3d12_device *)hDrvDevice.pDrvPrivate;
   heap->codec = pCreationArgs->EncodeCodec;
   heap->max_width = max_w;
   heap->max_height = max_h;
   return S_OK;
}

static VOID APIENTRY
aurora_d3d12_DestroyVideoEncoderHeap_0080(
   D3D12DDI_HDEVICE hDrvDevice,
   D3D12DDI_HVIDEOENCODERHEAP_0080 hDrvVideoEncoderHeap)
{
   (void)hDrvDevice;
   struct aurora_d3d12_video_encoder_heap *heap =
      (struct aurora_d3d12_video_encoder_heap *)hDrvVideoEncoderHeap.pDrvPrivate;
   if (heap)
      memset(heap, 0, sizeof(*heap));
}

void
aurora_d3d12_fill_device_video_table_0082_0(D3D12DDI_DEVICE_FUNCS_VIDEO_0082_0 *f)
{
   f->pfnGetCaps = aurora_d3d12_video_GetCaps;
   f->pfnCalcPrivateVideoDecoderSize =
      aurora_d3d12_CalcPrivateVideoDecoderSize_0072;
   f->pfnCreateVideoDecoder = aurora_d3d12_CreateVideoDecoder_0072;
   f->pfnDestroyVideoDecoder = aurora_d3d12_DestroyVideoDecoder;
   f->pfnCalcPrivateVideoDecoderHeapSize =
      aurora_d3d12_CalcPrivateVideoDecoderHeapSize_0072;
   f->pfnCreateVideoDecoderHeap = aurora_d3d12_CreateVideoDecoderHeap_0072;
   f->pfnDestroyVideoDecoderHeap = aurora_d3d12_DestroyVideoDecoderHeap;
   f->pfnCalcPrivateVideoProcessorSize =
      aurora_d3d12_CalcPrivateVideoProcessorSize_0072;
   f->pfnCreateVideoProcessor = aurora_d3d12_CreateVideoProcessor_0072;
   f->pfnDestroyVideoProcessor = aurora_d3d12_DestroyVideoProcessor;
   f->pfnCalcPrivateVideoMotionEstimatorSize =
      aurora_d3d12_CalcPrivateVideoMotionEstimatorSize_0060;
   f->pfnCreateVideoMotionEstimator = aurora_d3d12_CreateVideoMotionEstimator_0060;
   f->pfnDestroyVideoMotionEstimator = aurora_d3d12_DestroyVideoMotionEstimator;
   f->pfnCalcPrivateVideoMotionVectorHeapSize =
      aurora_d3d12_CalcPrivateVideoMotionVectorHeapSize_0060;
   f->pfnCreateVideoMotionVectorHeap = aurora_d3d12_CreateVideoMotionVectorHeap_0060;
   f->pfnDestroyVideoMotionVectorHeap = aurora_d3d12_DestroyVideoMotionVectorHeap;
   f->pfnCalcPrivateVideoExtensionCommandSize =
      aurora_d3d12_CalcPrivateVideoExtensionCommandSize_0063;
   f->pfnCreateVideoExtensionCommand = aurora_d3d12_CreateVideoExtensionCommand_0063;
   f->pfnDestroyVideoExtensionCommand = aurora_d3d12_DestroyVideoExtensionCommand_0063;
   f->pfnExecuteDeviceVideoExtensionCommand =
      aurora_d3d12_ExecuteDeviceVideoExtensionCommand_0076;
   f->pfnCalcPrivateVideoEncoderSize =
      aurora_d3d12_CalcPrivateVideoEncoderSize_0082_0;
   f->pfnCreateVideoEncoder = aurora_d3d12_CreateVideoEncoder_0082_0;
   f->pfnDestroyVideoEncoder = aurora_d3d12_DestroyVideoEncoder_0080;
   f->pfnCalcPrivateVideoEncoderHeapSize =
      aurora_d3d12_CalcPrivateVideoEncoderHeapSize_0080_2;
   f->pfnCreateVideoEncoderHeap = aurora_d3d12_CreateVideoEncoderHeap_0080_2;
   f->pfnDestroyVideoEncoderHeap = aurora_d3d12_DestroyVideoEncoderHeap_0080;
}

/* =========================================================================
 * Video Decode / Encode / Process Command List Callbacks
 * ========================================================================= */
static VOID APIENTRY
aurora_d3d12_video_DecodeFrame_0041_1(
   D3D12DDI_HCOMMANDLIST hDrvCommandList,
   D3D12DDI_HVIDEODECODER_0020 hDrvDecoder,
   const D3D12DDI_VIDEO_DECODE_OUTPUT_STREAM_ARGUMENTS_0041_1 *pOutputStreamParameters,
   const D3D12DDI_VIDEO_DECODE_INPUT_STREAM_ARGUMENTS_0032 *pInputStreamParameters)
{
   (void)hDrvCommandList; (void)hDrvDecoder;
   (void)pOutputStreamParameters; (void)pInputStreamParameters;
   aurora_d3d12_log("VideoDecodeFrame cmd=%p dec=%p",
                    hDrvCommandList.pDrvPrivate, hDrvDecoder.pDrvPrivate);
}

static VOID APIENTRY
aurora_d3d12_video_ProcessFrame_0043(
   D3D12DDI_HCOMMANDLIST hDrvCommandList,
   D3D12DDI_HVIDEOPROCESSOR_0020 hDrvVideoProcessor,
   const D3D12DDIARG_VIDEO_PROCESS_OUTPUT_STREAM_ARGUMENTS_0032 *pOutputParameters,
   const D3D12DDIARG_VIDEO_PROCESS_INPUT_STREAM_ARGUMENTS_0043 *pInputStreamParameters,
   UINT NumInputStreams)
{
   (void)hDrvCommandList; (void)hDrvVideoProcessor;
   (void)pOutputParameters; (void)pInputStreamParameters; (void)NumInputStreams;
}

static VOID APIENTRY
aurora_d3d12_video_EstimateMotion_0053(
   D3D12DDI_HCOMMANDLIST hDrvCommandList,
   D3D12DDI_HVIDEOMOTIONESTIMATOR_0053 hDrvMotionEstimator,
   CONST D3D12DDI_VIDEO_MOTION_ESTIMATOR_OUTPUT_0053 *pOutputArguments,
   CONST D3D12DDI_VIDEO_MOTION_ESTIMATOR_INPUT_0053 *pInputArguments)
{
   (void)hDrvCommandList; (void)hDrvMotionEstimator;
   (void)pOutputArguments; (void)pInputArguments;
}

static VOID APIENTRY
aurora_d3d12_video_ResolveMotionVectorHeap_0060(
   D3D12DDI_HCOMMANDLIST hDrvCommandList,
   CONST D3D12DDI_RESOLVE_VIDEO_MOTION_VECTOR_HEAP_OUTPUT_0060 *pOutputArguments,
   CONST D3D12DDI_RESOLVE_VIDEO_MOTION_VECTOR_HEAP_INPUT_0053 *pInputArguments)
{
   (void)hDrvCommandList; (void)pOutputArguments; (void)pInputArguments;
}

static HRESULT APIENTRY
aurora_d3d12_video_InitializeExtensionCommand_0063(
   D3D12DDI_HCOMMANDLIST hDrvCommandList,
   D3D12DDI_HVIDEOEXTENSIONCOMMAND_0063 hDrvVideoExtensionCommand,
   CONST void *pInitializationParameters,
   SIZE_T InitializationParametersSizeInBytes)
{
   (void)hDrvCommandList; (void)hDrvVideoExtensionCommand;
   (void)pInitializationParameters; (void)InitializationParametersSizeInBytes;
   return E_NOTIMPL;
}

static HRESULT APIENTRY
aurora_d3d12_video_ExecuteExtensionCommand_0063(
   D3D12DDI_HCOMMANDLIST hDrvCommandList,
   D3D12DDI_HVIDEOEXTENSIONCOMMAND_0063 hDrvVideoExtensionCommand,
   CONST void *pExecutionParameters,
   SIZE_T ExecutionParametersSizeInBytes)
{
   (void)hDrvCommandList; (void)hDrvVideoExtensionCommand;
   (void)pExecutionParameters; (void)ExecutionParametersSizeInBytes;
   return E_NOTIMPL;
}

static VOID APIENTRY
aurora_d3d12_video_ResolveEncoderOutputMetadata_0082_0(
   D3D12DDI_HCOMMANDLIST hDrvCommandList,
   const D3D12DDI_VIDEO_ENCODER_RESOLVE_METADATA_INPUT_ARGUMENTS_0080_2 *pInputArguments,
   const D3D12DDI_VIDEO_ENCODER_RESOLVE_METADATA_OUTPUT_ARGUMENTS_0082_0 *pOutputArguments)
{
   (void)hDrvCommandList; (void)pInputArguments; (void)pOutputArguments;
}

static VOID APIENTRY
aurora_d3d12_video_EncodeFrame_0082_0(
   D3D12DDI_HCOMMANDLIST hDrvCommandList,
   D3D12DDI_HVIDEOENCODER_0080 hDrvEncoder,
   D3D12DDI_HVIDEOENCODERHEAP_0080 hDrvVideoEncoderHeap,
   const D3D12DDI_VIDEO_ENCODER_ENCODEFRAME_INPUT_STREAM_ARGUMENTS_0082_0 *pInputStreamArguments,
   const D3D12DDI_VIDEO_ENCODER_ENCODEFRAME_OUTPUT_STREAM_ARGUMENTS_0080_2 *pOutputStreamArguments)
{
   (void)hDrvCommandList; (void)hDrvEncoder; (void)hDrvVideoEncoderHeap;
   (void)pInputStreamArguments; (void)pOutputStreamArguments;
   aurora_d3d12_log("VideoEncodeFrame cmd=%p enc=%p",
                    hDrvCommandList.pDrvPrivate, hDrvEncoder.pDrvPrivate);
}

void
aurora_d3d12_fill_cmdlist_video_decode_0063(
   D3D12DDI_COMMAND_LIST_FUNCS_VIDEO_DECODE_0063 *f)
{
   aurora_d3d12_fill_video_decode_cmdlist_common_0063(f);
   f->pfnDecodeFrame = aurora_d3d12_video_DecodeFrame_0041_1;
   f->pfnInitializeVideoExtensionCommand =
      aurora_d3d12_video_InitializeExtensionCommand_0063;
   f->pfnExecuteVideoExtensionCommand =
      aurora_d3d12_video_ExecuteExtensionCommand_0063;
}

void
aurora_d3d12_fill_cmdlist_video_decode_0094(
   D3D12DDI_COMMAND_LIST_FUNCS_VIDEO_DECODE_0094 *f)
{
   aurora_d3d12_fill_video_decode_cmdlist_common_0094(f);
   f->pfnDecodeFrame = aurora_d3d12_video_DecodeFrame_0041_1;
   f->pfnInitializeVideoExtensionCommand =
      aurora_d3d12_video_InitializeExtensionCommand_0063;
   f->pfnExecuteVideoExtensionCommand =
      aurora_d3d12_video_ExecuteExtensionCommand_0063;
}

void
aurora_d3d12_fill_cmdlist_video_encode_0082_0(
   D3D12DDI_COMMAND_LIST_FUNCS_VIDEO_ENCODE_0082_0 *f)
{
   aurora_d3d12_fill_video_encode_cmdlist_common_0082_0(f);
   f->pfnEstimateMotion = aurora_d3d12_video_EstimateMotion_0053;
   f->pfnResolveVideoMotionVectorHeap =
      aurora_d3d12_video_ResolveMotionVectorHeap_0060;
   f->pfnInitializeVideoExtensionCommand =
      aurora_d3d12_video_InitializeExtensionCommand_0063;
   f->pfnExecuteVideoExtensionCommand =
      aurora_d3d12_video_ExecuteExtensionCommand_0063;
   f->pfnResolveEncoderOutputMetadata =
      aurora_d3d12_video_ResolveEncoderOutputMetadata_0082_0;
   f->pfnEncodeFrame = aurora_d3d12_video_EncodeFrame_0082_0;
}

void
aurora_d3d12_fill_cmdlist_video_encode_0094(
   D3D12DDI_COMMAND_LIST_FUNCS_VIDEO_ENCODE_0094 *f)
{
   aurora_d3d12_fill_video_encode_cmdlist_common_0094(f);
   f->pfnEstimateMotion = aurora_d3d12_video_EstimateMotion_0053;
   f->pfnResolveVideoMotionVectorHeap =
      aurora_d3d12_video_ResolveMotionVectorHeap_0060;
   f->pfnInitializeVideoExtensionCommand =
      aurora_d3d12_video_InitializeExtensionCommand_0063;
   f->pfnExecuteVideoExtensionCommand =
      aurora_d3d12_video_ExecuteExtensionCommand_0063;
   f->pfnResolveEncoderOutputMetadata =
      aurora_d3d12_video_ResolveEncoderOutputMetadata_0082_0;
   f->pfnEncodeFrame = aurora_d3d12_video_EncodeFrame_0082_0;
}

void
aurora_d3d12_fill_cmdlist_video_process_0063(
   D3D12DDI_COMMAND_LIST_FUNCS_VIDEO_PROCESS_0063 *f)
{
   aurora_d3d12_fill_video_process_cmdlist_common_0063(f);
   f->pfnProcessFrame = aurora_d3d12_video_ProcessFrame_0043;
   f->pfnInitializeVideoExtensionCommand =
      aurora_d3d12_video_InitializeExtensionCommand_0063;
   f->pfnExecuteVideoExtensionCommand =
      aurora_d3d12_video_ExecuteExtensionCommand_0063;
}

void
aurora_d3d12_fill_cmdlist_video_process_0094(
   D3D12DDI_COMMAND_LIST_FUNCS_VIDEO_PROCESS_0094 *f)
{
   aurora_d3d12_fill_video_process_cmdlist_common_0094(f);
   f->pfnProcessFrame = aurora_d3d12_video_ProcessFrame_0043;
   f->pfnInitializeVideoExtensionCommand =
      aurora_d3d12_video_InitializeExtensionCommand_0063;
   f->pfnExecuteVideoExtensionCommand =
      aurora_d3d12_video_ExecuteExtensionCommand_0063;
}
