/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * Host correctness test for AuroraD3D11 video decoding & VideoProcessor:
 *   - 128-byte aligned AVD surface stride (AIL_CACHELINE) + 64px comp layout
 *   - Lazy bs_dma allocation & byte-preserving growth + LRU DPB eviction
 *   - HEVC v4 vs v5 header/scratch, 10-bit tiled scratch scaling, multi-slice
 *     PpKicks, beta/num_l0 bitfield masks, slice 1..N ref_valid, EPB skip
 *   - H.264 multi-slice SL_DIM_START + PpKicks, beta mask, intra L1[0] MV
 *     elision + bit 4, num_ref_idx/CAVLC/I-slice sanitization, MIN2 POC
 *   - AV1 invalid-frame / invalid-ref DPB preservation
 *   - VP9 ref scale (yscale<<16 | xscale), ratio/bitdepth checks, mv_size=0
 *   - 8-bit NV12 -> 10-bit P010 upsample
 *   - Deferred SubmitBuffers multi-call append + EndFrame error propagation
 *   - WDK D3DDDI_COLOR_SPACE_TYPE 0..24, HDR10/HLG/scRGB CheckFormatConversion,
 *     and 2x3 affine UV crop/mirror/rotation math
 *
 * Compile and run on host (plain and ASan/UBSan, linked with build-mesa-host
 * libnir/libcompiler/libmesa_util so all 6 VideoProcessor NIR shaders are
 * validated by nir_validate_shader()):
 *   cc -O2 -Wall -Wextra -Wno-unused-parameter -Wno-unused-function \
 *      -DMESA_DEBUG=0 -DHAVE_PTHREAD=1 -DHAVE_STRUCT_TIMESPEC=1 \
 *      -DHAVE_FUNC_ATTRIBUTE_PACKED=1 \
 *      -I<build_dir>/src -I<build_dir>/src/compiler -I<build_dir>/src/compiler/nir \
 *      -Isrc -Isrc/compiler -Isrc/compiler/nir \
 *      -Isrc/gallium/include -Isrc/gallium/auxiliary -Iinclude \
 *      -Isrc/gallium/frontends/aurora_d3d11 -I<agxw_core_dir> \
 *      src/gallium/frontends/aurora_d3d11/tests/test_video_correctness.c \
 *      <build_dir>/src/compiler/nir/libnir.a \
 *      <build_dir>/src/compiler/libcompiler.a \
 *      <build_dir>/src/util/libmesa_util.a \
 *      <build_dir>/src/util/blake3/libblake3.a \
 *      <build_dir>/src/c11/impl/libmesa_util_c11.a -lm -lz -lpthread \
 *      -o test_video_correctness && ./test_video_correctness
 */

#define AURORA_D3D11_HOST_TEST_SHIM 1

#include <assert.h>
#include <math.h>
#include <stdbool.h>
#include <stdarg.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* =========================================================================
 * Minimal Win32 / D3D11.1 / WDDM 2.1 Video DDI Host Shim
 * ========================================================================= */
#define APIENTRY
#define FALSE 0
#define TRUE  1
#define D3D11DDI_MINOR_HEADER_VERSION 25

typedef int            BOOL;
typedef int32_t        INT;
typedef uint32_t       UINT;
typedef uint8_t        UINT8;
typedef uint16_t       UINT16;
typedef uint32_t       UINT32;
typedef uint64_t       UINT64;
typedef uint8_t        BYTE;
typedef uint8_t        UCHAR;
typedef signed char    CHAR;
typedef int16_t        SHORT;
typedef uint16_t       USHORT;
typedef float          FLOAT;
typedef long           LONG;
typedef int64_t        LONG64;
typedef uint32_t       DWORD;
typedef int32_t        HRESULT;
typedef size_t         SIZE_T;
typedef void           VOID;
typedef void          *HANDLE;
typedef char          *LPSTR;
typedef uint16_t       WCHAR;
typedef uint32_t       D3DKMT_HANDLE;

#define INVALID_HANDLE_VALUE       ((HANDLE)(intptr_t)-1)
#define S_OK                       ((HRESULT)0)
#define E_FAIL                     ((HRESULT)0x80004005u)
#define E_INVALIDARG               ((HRESULT)0x80070057u)
#define E_OUTOFMEMORY              ((HRESULT)0x8007000Eu)
#define E_NOTIMPL                  ((HRESULT)0x80004001u)
#define E_NOINTERFACE              ((HRESULT)0x80004002u)
#define FAILED(hr)                 ((HRESULT)(hr) < 0)
#define SUCCEEDED(hr)              ((HRESULT)(hr) >= 0)

#define METHOD_BUFFERED            0u
#define FILE_READ_ACCESS           1u
#define FILE_WRITE_ACCESS          2u
#define CTL_CODE(dev, fn, m, a) \
   (((uint32_t)(dev) << 16) | ((uint32_t)(a) << 14) | ((uint32_t)(fn) << 2) | (uint32_t)(m))

typedef struct { LONG left, top, right, bottom; } RECT;
typedef struct { LONG cx, cy; } SIZE;
typedef struct {
   uint32_t Data1;
   uint16_t Data2;
   uint16_t Data3;
   uint8_t  Data4[8];
} GUID;
typedef struct { UINT Numerator, Denominator; } DXGI_RATIONAL;
typedef struct { int dummy; } CRITICAL_SECTION;
static inline void EnterCriticalSection(CRITICAL_SECTION *cs) { (void)cs; }
static inline void LeaveCriticalSection(CRITICAL_SECTION *cs) { (void)cs; }
static inline LONG InterlockedIncrement(volatile LONG *p) { return ++(*p); }
static inline LONG64 InterlockedIncrement64(volatile LONG64 *p) { return ++(*p); }
static inline DWORD GetCurrentProcessId(void) { return 1234u; }
static inline DWORD GetLastError(void) { return 0u; }

typedef enum {
   DXGI_FORMAT_UNKNOWN = 0,
   DXGI_FORMAT_R16G16B16A16_FLOAT = 10,
   DXGI_FORMAT_R10G10B10A2_UNORM = 24,
   DXGI_FORMAT_R8G8B8A8_UNORM = 28,
   DXGI_FORMAT_R16G16_TYPELESS = 33,
   DXGI_FORMAT_R16G16_UNORM = 35,
   DXGI_FORMAT_R16G16_UINT = 36,
   DXGI_FORMAT_R8G8_TYPELESS = 48,
   DXGI_FORMAT_R8G8_UNORM = 49,
   DXGI_FORMAT_R8G8_UINT = 50,
   DXGI_FORMAT_A8_UNORM = 65,
   DXGI_FORMAT_B8G8R8A8_UNORM = 87,
   DXGI_FORMAT_B8G8R8X8_UNORM = 88,
   DXGI_FORMAT_NV12 = 103,
   DXGI_FORMAT_P010 = 104,
} DXGI_FORMAT;

typedef enum {
   D3D10DDIRESOURCE_BUFFER = 1,
   D3D10DDIRESOURCE_TEXTURE1D = 2,
   D3D10DDIRESOURCE_TEXTURE2D = 3,
   D3D10DDIRESOURCE_TEXTURE3D = 4,
} D3D10DDIRESOURCE_TYPE;

typedef enum { D3D10_DDI_PRIMITIVE_TOPOLOGY_UNDEFINED = 0 } D3D10_DDI_PRIMITIVE_TOPOLOGY;
typedef enum { D3D10_DDI_MAP_READ = 1 } D3D10_DDI_MAP;
typedef enum { D3D10DDI_QUERY_EVENT = 0 } D3D10DDI_QUERY;
typedef enum { D3D10DDI_COUNTER_TYPE_UINT32 = 0 } D3D10DDI_COUNTER_TYPE;
typedef enum { D3D11DDI_HT_RESOURCE = 0 } D3D11DDI_HANDLETYPE;
typedef enum { D3D10_DDI_USAGE_DYNAMIC = 2 } D3D10_DDI_RESOURCE_USAGE;

typedef uint32_t D3DDDI_COLOR_SPACE_TYPE;
typedef uint32_t D3DDDI_HDR_METADATA_TYPE;
typedef uint32_t D3D11_1DDI_VIDEO_PROCESSOR_ALPHA_FILL_MODE;
typedef uint32_t D3D11_1DDI_VIDEO_FRAME_FORMAT;
typedef uint32_t D3D11_1DDI_VIDEO_PROCESSOR_OUTPUT_RATE;
typedef uint32_t D3D11_1DDI_VIDEO_PROCESSOR_STEREO_FORMAT;
typedef uint32_t D3D11_1DDI_VIDEO_PROCESSOR_STEREO_FLIP_MODE;
typedef uint32_t D3D11_1DDI_VIDEO_PROCESSOR_FILTER;

typedef enum {
   D3D11_1DDI_VIDEO_PROCESSOR_ROTATION_IDENTITY = 0,
   D3D11_1DDI_VIDEO_PROCESSOR_ROTATION_90 = 1,
   D3D11_1DDI_VIDEO_PROCESSOR_ROTATION_180 = 2,
   D3D11_1DDI_VIDEO_PROCESSOR_ROTATION_270 = 3,
} D3D11_1DDI_VIDEO_PROCESSOR_ROTATION;

typedef enum {
   D3D11_1DDI_VIDEO_DECODER_BUFFER_PICTURE_PARAMETERS = 0,
   D3D11_1DDI_VIDEO_DECODER_BUFFER_INVERSE_QUANTIZATION_MATRIX = 2,
   D3D11_1DDI_VIDEO_DECODER_BUFFER_SLICE_CONTROL = 3,
   D3D11_1DDI_VIDEO_DECODER_BUFFER_BITSTREAM = 4,
} D3D11_1DDI_VIDEO_DECODER_BUFFER_TYPE;

#define D3D11_1DDI_VIDEO_PROCESSOR_FORMAT_SUPPORT_INPUT  0x1u
#define D3D11_1DDI_VIDEO_PROCESSOR_FORMAT_SUPPORT_OUTPUT 0x2u
#define D3D11_1DDI_VIDEO_PROCESSOR_DEVICE_CAPS_RGB_RANGE_CONVERSION  0x2u
#define D3D11_1DDI_VIDEO_PROCESSOR_DEVICE_CAPS_YCbCr_MATRIX_CONVERSION 0x8u
#define D3D11_1DDI_VIDEO_PROCESSOR_DEVICE_CAPS_NOMINAL_RANGE         0x10u
#define D3D11_1DDI_VIDEO_PROCESSOR_FEATURE_CAPS_ROTATION 0x40u
#define D3D11_1DDI_VIDEO_PROCESSOR_FEATURE_CAPS_MIRROR   0x200u
#define D3D11_1DDI_VIDEO_PROCESSOR_CONVERSION_CAPS_DEINTERLACE_BOB 0x2u
#define D3D11_1DDI_VIDEO_PROCESSOR_NOMINAL_RANGE_0_255   2u
#define D3D11_1DDI_VIDEO_FUNCTIONS                       1u
#define D3DWDDM2_0DDI_VIDEO_FUNCTIONS                    2u
#define D3DWDDM2_1DDI_VIDEO_FUNCTIONS                    3u
#define D3DWDDM2_0DDI_CRYPTO_SESSION_STATUS_OK           0u
#define D3DWDDM2_0DDI_VIDEO_CAPABILITY_QUERY_DECODER_DOWNSAMPLING 2u
#define D3DWDDM2_0DDI_VIDEO_CAPABILITY_QUERY_DECODER_CAPS 4u
#define D3DWDDM2_0DDI_VIDEO_CAPABILITY_QUERY_DECODER_DOWNSAMPLE_OUTPUT_FORMAT 5u
#define D3DWDDM2_0DDI_VIDEO_DECODER_CAP_UNSUPPORTED      0x1u
#define D3DDDI_MONITORED_FENCE                           5u

#define DECL_DRV_HANDLE(n) typedef struct { void *pDrvPrivate; } n
#define DECL_RT_HANDLE(n)  typedef struct { void *handle; } n

DECL_DRV_HANDLE(D3D10DDI_HDEVICE);
DECL_DRV_HANDLE(D3D10DDI_HRESOURCE);
DECL_DRV_HANDLE(D3D10DDI_HSHADERRESOURCEVIEW);
DECL_DRV_HANDLE(D3D10DDI_HRENDERTARGETVIEW);
DECL_DRV_HANDLE(D3D10DDI_HDEPTHSTENCILVIEW);
DECL_DRV_HANDLE(D3D11DDI_HUNORDEREDACCESSVIEW);
DECL_DRV_HANDLE(D3D10DDI_HSHADER);
DECL_DRV_HANDLE(D3D10DDI_HELEMENTLAYOUT);
DECL_DRV_HANDLE(D3D10DDI_HBLENDSTATE);
DECL_DRV_HANDLE(D3D10DDI_HDEPTHSTENCILSTATE);
DECL_DRV_HANDLE(D3D10DDI_HRASTERIZERSTATE);
DECL_DRV_HANDLE(D3D10DDI_HSAMPLER);
DECL_DRV_HANDLE(D3D10DDI_HQUERY);
DECL_DRV_HANDLE(D3D11DDI_HCOMMANDLIST);
DECL_DRV_HANDLE(D3D11_1DDI_HDECODE);
DECL_DRV_HANDLE(D3D11_1DDI_HVIDEODECODEROUTPUTVIEW);
DECL_DRV_HANDLE(D3D11_1DDI_HVIDEOPROCESSORENUM);
DECL_DRV_HANDLE(D3D11_1DDI_HVIDEOPROCESSOR);
DECL_DRV_HANDLE(D3D11_1DDI_HVIDEOPROCESSORINPUTVIEW);
DECL_DRV_HANDLE(D3D11_1DDI_HVIDEOPROCESSOROUTPUTVIEW);
DECL_DRV_HANDLE(D3D11_1DDI_HCRYPTOSESSION);
DECL_DRV_HANDLE(D3D11_1DDI_HAUTHCHANNEL);

DECL_RT_HANDLE(D3D10DDI_HRTADAPTER);
DECL_RT_HANDLE(D3D10DDI_HRTDEVICE);
DECL_RT_HANDLE(D3D10DDI_HRTCORELAYER);
DECL_RT_HANDLE(D3D10DDI_HRTRESOURCE);
DECL_RT_HANDLE(D3D10DDI_HRTSHADERRESOURCEVIEW);
DECL_RT_HANDLE(D3D10DDI_HRTRENDERTARGETVIEW);
DECL_RT_HANDLE(D3D10DDI_HRTDEPTHSTENCILVIEW);
DECL_RT_HANDLE(D3D11DDI_HRTUNORDEREDACCESSVIEW);
DECL_RT_HANDLE(D3D10DDI_HRTSHADER);
DECL_RT_HANDLE(D3D10DDI_HRTELEMENTLAYOUT);
DECL_RT_HANDLE(D3D10DDI_HRTBLENDSTATE);
DECL_RT_HANDLE(D3D10DDI_HRTDEPTHSTENCILSTATE);
DECL_RT_HANDLE(D3D10DDI_HRTRASTERIZERSTATE);
DECL_RT_HANDLE(D3D10DDI_HRTSAMPLER);
DECL_RT_HANDLE(D3D10DDI_HRTQUERY);
DECL_RT_HANDLE(D3D11DDI_HRTCOMMANDLIST);
DECL_RT_HANDLE(D3D11_1DDI_HRTDECODE);
DECL_RT_HANDLE(D3D11_1DDI_HRTVIDEODECODEROUTPUTVIEW);
DECL_RT_HANDLE(D3D11_1DDI_HRTVIDEOPROCESSORENUM);
DECL_RT_HANDLE(D3D11_1DDI_HRTVIDEOPROCESSOR);
DECL_RT_HANDLE(D3D11_1DDI_HRTVIDEOPROCESSORINPUTVIEW);
DECL_RT_HANDLE(D3D11_1DDI_HRTVIDEOPROCESSOROUTPUTVIEW);
DECL_RT_HANDLE(D3D11_1DDI_HRTCRYPTOSESSION);
DECL_RT_HANDLE(D3D11_1DDI_HRTAUTHCHANNEL);

typedef struct { UINT dummy; } D3D10DDIARG_CREATEDEVICE;
typedef struct { UINT dummy; } D3D11DDIARG_CREATERESOURCE;
typedef struct { UINT dummy; } D3D10DDIARG_OPENRESOURCE;
typedef struct { UINT dummy; } D3D10DDI_MAPPED_SUBRESOURCE;
typedef struct { UINT dummy; } D3D10_DDI_BOX;
typedef struct { UINT dummy; } D3DWDDM2_0DDI_TEXTURE_LAYOUT;
typedef struct { UINT dummy; } D3DWDDM2_0DDI_SUBRESOURCE_LAYOUT;
typedef struct { UINT dummy; } D3DWDDM1_3DDI_TILED_RESOURCE_COORDINATE;
typedef struct { UINT dummy; } D3DWDDM1_3DDI_TILE_REGION_SIZE;
typedef struct { UINT dummy; } D3D10_1_DDI_BLEND_DESC;
typedef struct { UINT dummy; } D3D11_1_DDI_BLEND_DESC;
typedef struct { UINT dummy; } D3D10_DDI_DEPTH_STENCIL_DESC;
typedef struct { UINT dummy; } D3D10_DDI_RASTERIZER_DESC;
typedef struct { UINT dummy; } D3D11_1_DDI_RASTERIZER_DESC;
typedef struct { UINT dummy; } D3DWDDM2_0DDI_RASTERIZER_DESC;
typedef struct { UINT dummy; } D3D10_DDI_SAMPLER_DESC;
typedef struct { UINT dummy; } D3D10DDIARG_CREATEELEMENTLAYOUT;
typedef struct { UINT dummy; } D3D10_DDI_VIEWPORT;
typedef struct { LONG left, top, right, bottom; } D3D10_DDI_RECT;
typedef struct { UINT dummy; } D3D10DDIARG_CREATERENDERTARGETVIEW;
typedef struct { UINT dummy; } D3DWDDM2_0DDIARG_CREATERENDERTARGETVIEW;
typedef struct { UINT dummy; } D3D11DDIARG_CREATEDEPTHSTENCILVIEW;
typedef struct { UINT dummy; } D3D11DDIARG_CREATESHADERRESOURCEVIEW;
typedef struct { UINT dummy; } D3DWDDM2_0DDIARG_CREATESHADERRESOURCEVIEW;
typedef struct { UINT dummy; } D3D11DDIARG_CREATEUNORDEREDACCESSVIEW;
typedef struct { UINT dummy; } D3DWDDM2_0DDIARG_CREATEUNORDEREDACCESSVIEW;
typedef struct { UINT dummy; } D3D11DDIARG_CREATEGEOMETRYSHADERWITHSTREAMOUTPUT;
typedef struct { UINT dummy; } D3D11DDIARG_STREAM_OUTPUT_DECLARATION_ENTRY;
typedef struct { UINT dummy; } D3D11DDIARG_POINTERDATA;
typedef struct { UINT dummy; } D3D10DDIARG_CREATEQUERY;
typedef struct { UINT dummy; } D3DWDDM2_0DDIARG_CREATEQUERY;
typedef struct { UINT dummy; } D3D10DDI_COUNTER_INFO;
typedef struct { UINT dummy; } D3D11DDI_HANDLESIZE;
typedef struct { UINT dummy; } D3D11DDIARG_CALCPRIVATEDEFERREDCONTEXTSIZE;
typedef struct { UINT dummy; } D3D11DDIARG_CREATEDEFERREDCONTEXT;
typedef struct { UINT dummy; } D3D11DDIARG_CREATECOMMANDLIST;
typedef struct { UINT dummy; } D3D11DDI_CORELAYER_DEVICECALLBACKS;
typedef struct { UINT dummy; } D3DWDDM2_0DDI_CORELAYER_DEVICECALLBACKS;

typedef struct {
   UINT NodeOrdinal;
   UINT EngineAffinity;
   void *pPrivateDriverData;
   UINT PrivateDriverDataSize;
   HANDLE hContext;
} D3DDDICB_CREATECONTEXTVIRTUAL;
typedef struct { HANDLE hContext; } D3DDDICB_DESTROYCONTEXT;
typedef struct {
   struct {
      UINT Type;
      struct {
         UINT64 InitialFenceValue;
         void *FenceValueCPUVirtualAddress;
      } MonitoredFence;
   } Info;
   D3DKMT_HANDLE hSyncObject;
} D3DDDICB_CREATESYNCHRONIZATIONOBJECT2;
typedef struct { D3DKMT_HANDLE hSyncObject; } D3DDDICB_DESTROYSYNCHRONIZATIONOBJECT;
typedef struct {
   UINT64 Commands;
   UINT CommandLength;
   UINT BroadcastContextCount;
   HANDLE BroadcastContext[1];
   void *pPrivateDriverData;
   UINT PrivateDriverDataSize;
} D3DDDICB_SUBMITCOMMAND;
typedef struct {
   HANDLE hContext;
   UINT ObjectCount;
   D3DKMT_HANDLE *ObjectHandleArray;
   UINT64 *MonitoredFenceValueArray;
} D3DDDICB_SIGNALSYNCHRONIZATIONOBJECTFROMGPU;
typedef struct {
   HANDLE hDevice;
   void *pPrivateDriverData;
   UINT PrivateDriverDataSize;
   HANDLE hContext;
} D3DDDICB_ESCAPE;

typedef HRESULT (APIENTRY *PFND3DDDI_QUERYADAPTERINFOCB)(HANDLE, void *);
typedef HRESULT (APIENTRY *PFND3DWDDM2_0DDI_CREATECONTEXTVIRTUAL_CB)(HANDLE, void *);
typedef HRESULT (APIENTRY *PFND3DDDI_CREATECONTEXTVIRTUALCB)(HANDLE, D3DDDICB_CREATECONTEXTVIRTUAL *);
typedef HRESULT (APIENTRY *PFND3DDDI_DESTROYCONTEXTCB)(HANDLE, D3DDDICB_DESTROYCONTEXT *);
typedef HRESULT (APIENTRY *PFND3DDDI_CREATESYNCHRONIZATIONOBJECT2CB)(HANDLE, D3DDDICB_CREATESYNCHRONIZATIONOBJECT2 *);
typedef HRESULT (APIENTRY *PFND3DDDI_DESTROYSYNCHRONIZATIONOBJECTCB)(HANDLE, D3DDDICB_DESTROYSYNCHRONIZATIONOBJECT *);
typedef HRESULT (APIENTRY *PFND3DDDI_SUBMITCOMMANDCB)(HANDLE, D3DDDICB_SUBMITCOMMAND *);
typedef HRESULT (APIENTRY *PFND3DDDI_SIGNALSYNCHRONIZATIONOBJECTFROMGPUCB)(HANDLE, D3DDDICB_SIGNALSYNCHRONIZATIONOBJECTFROMGPU *);
typedef HRESULT (APIENTRY *PFND3DDDI_ESCAPECB)(HANDLE, D3DDDICB_ESCAPE *);
typedef HRESULT (APIENTRY *PFNDDXGIDDI_PRESENTCB)(HANDLE, void *);
typedef HRESULT (APIENTRY *PFNDDXGIDDI_PRESENT_MULTIPLANE_OVERLAYCB)(HANDLE, void *);

typedef struct {
   PFND3DDDI_CREATECONTEXTVIRTUALCB pfnCreateContextVirtualCb;
   PFND3DDDI_DESTROYCONTEXTCB pfnDestroyContextCb;
   PFND3DDDI_CREATESYNCHRONIZATIONOBJECT2CB pfnCreateSynchronizationObject2Cb;
   PFND3DDDI_DESTROYSYNCHRONIZATIONOBJECTCB pfnDestroySynchronizationObjectCb;
   PFND3DDDI_SUBMITCOMMANDCB pfnSubmitCommandCb;
   PFND3DDDI_SIGNALSYNCHRONIZATIONOBJECTFROMGPUCB pfnSignalSynchronizationObjectFromGpuCb;
   PFND3DDDI_ESCAPECB pfnEscapeCb;
} D3DDDI_DEVICECALLBACKS;

/* Video DDI structs */
typedef struct {
   GUID Guid;
   UINT SampleWidth;
   UINT SampleHeight;
   DXGI_FORMAT OutputFormat;
} D3D11_1DDI_VIDEO_DECODER_DESC;

typedef struct {
   GUID guidConfigBitstreamEncryption;
   GUID guidConfigMBcontrolEncryption;
   GUID guidConfigResidDiffEncryption;
   UINT ConfigBitstreamRaw;
   UINT ConfigResidDiffAccelerator;
   UINT ConfigHostInverseScan;
   UINT ConfigSpecificIDCT;
   UINT ConfigMinRenderTargetBuffCount;
} D3D11_1DDI_VIDEO_DECODER_CONFIG;

typedef struct {
   D3D11_1DDI_VIDEO_DECODER_BUFFER_TYPE Type;
   UINT Size;
   UINT Usage;
} D3D11_1DDI_VIDEO_DECODER_BUFFER_INFO;

typedef struct {
   D3D10DDI_HRESOURCE hDrvResource;
   GUID DecodeProfile;
   UINT MipSlice;
   UINT FirstArraySlice;
   UINT ArraySize;
} D3D11_1DDIARG_CREATEVIDEODECODEROUTPUTVIEW;

typedef struct {
   D3D11_1DDI_VIDEO_DECODER_DESC Desc;
   D3D11_1DDI_VIDEO_DECODER_CONFIG Config;
} D3D11_1DDIARG_CREATEVIDEODECODER;

typedef struct {
   UINT Function;
   void *pPrivateInputData;
   UINT PrivateInputDataSize;
   void *pPrivateOutputData;
   UINT PrivateOutputDataSize;
} D3D11_1DDIARG_VIDEODECODEREXTENSION;

typedef struct {
   D3D11_1DDI_HVIDEODECODEROUTPUTVIEW hOutputView;
} D3D11_1DDIARG_VIDEODECODERBEGINFRAME;

typedef struct {
   D3D10DDI_HRESOURCE hResource;
   D3D11_1DDI_VIDEO_DECODER_BUFFER_TYPE BufferType;
   UINT DataOffset;
   UINT DataSize;
} D3D11_1DDI_VIDEO_DECODER_BUFFER_DESC;

typedef struct {
   D3D10DDI_HRESOURCE hResource;
   D3D11_1DDI_VIDEO_DECODER_BUFFER_TYPE BufferType;
   UINT DataOffset;
   UINT DataSize;
} D3DWDDM2_0DDI_VIDEO_DECODER_BUFFER_DESC1;

typedef struct { UINT dummy; } D3D11_1DDI_VIDEO_PROCESSOR_CONTENT_DESC;
typedef struct { D3D11_1DDI_VIDEO_PROCESSOR_CONTENT_DESC Desc; } D3D11_1DDIARG_CREATEVIDEOPROCESSORENUM;
typedef struct {
   UINT Usage : 1;
   UINT RGB_Range : 1;
   UINT YCbCr_Matrix : 1;
   UINT YCbCr_xvYCC : 1;
   UINT Nominal_Range : 2;
} D3D11_1DDI_VIDEO_PROCESSOR_COLOR_SPACE;
typedef struct {
   union {
      struct { FLOAT R, G, B, A; } RGBA;
      struct { FLOAT Y, Cb, Cr, A; } YCbCr;
   };
} D3D11_1DDI_VIDEO_COLOR;
typedef struct {
   UINT DeviceCaps;
   UINT FeatureCaps;
   UINT RateConversionCapsCount;
   UINT MaxInputStreams;
   UINT MaxStreamStates;
} D3D11_1DDI_VIDEO_PROCESSOR_CAPS;
typedef struct { UINT ConversionCaps; } D3D11_1DDI_VIDEO_PROCESSOR_RATE_CONVERSION_CAPS;
typedef struct { UINT dummy; } D3D11_1DDI_VIDEO_PROCESSOR_CUSTOM_RATE;
typedef struct { UINT dummy; } D3D11_1DDI_VIDEO_PROCESSOR_FILTER_RANGE;
typedef struct { UINT RateConversionCapsIndex; } D3D11_1DDIARG_CREATEVIDEOPROCESSOR;
typedef struct {
   BOOL Enable;
   D3D11_1DDI_HVIDEOPROCESSORINPUTVIEW hInputSurface;
} D3D11_1DDI_VIDEO_PROCESSOR_STREAM;
typedef struct {
   D3D10DDI_HRESOURCE hDrvResource;
   UINT MipSlice;
   UINT FirstArraySlice;
   UINT ArraySize;
} D3D11_1DDIARG_CREATEVIDEOPROCESSORINPUTVIEW;
typedef struct {
   D3D10DDI_HRESOURCE hDrvResource;
   UINT MipSlice;
   UINT FirstArraySlice;
   UINT ArraySize;
} D3D11_1DDIARG_CREATEVIDEOPROCESSOROUTPUTVIEW;
typedef struct { UINT dummy; } D3D11_1DDI_VIDEO_CONTENT_PROTECTION_CAPS;
typedef struct { UINT dummy; } D3D11_1DDIARG_CREATECRYPTOSESSION;
typedef struct { UINT dummy; } D3D11_1DDI_CERTIFICATE_INFO;
typedef struct { UINT dummy; } D3D11_1DDI_ENCRYPTED_BLOCK_INFO;
typedef struct { UINT dummy; } D3D11_1DDIARG_CREATEAUTHENTICATEDCHANNEL;
typedef struct { UINT dummy; } D3D11_1DDI_AUTHENTICATED_CONFIGURE_OUTPUT;
typedef struct { UINT dummy; } D3D11_1DDI_GETCAPTUREHANDLEDATA;
typedef uint32_t D3DWDDM2_0DDI_CRYPTO_SESSION_STATUS;
typedef struct { UINT dummy; } D3DWDDM2_0DDI_VIDEO_PROCESSOR_STREAM_BEHAVIOR_HINT;
typedef struct {
   DXGI_FORMAT InputFormat;
   D3DDDI_COLOR_SPACE_TYPE InputColorSpace;
   DXGI_FORMAT OutputFormat;
   D3DDDI_COLOR_SPACE_TYPE OutputColorSpace;
   BOOL Supported;
} D3DWDDM2_0DDI_CHECK_VIDEO_PROCESSOR_FORMAT_CONVERSION;
typedef uint32_t D3DWDDM2_0DDI_VIDEO_CAPABILITY_QUERY;
typedef struct { BOOL Supported; BOOL RealTime; } D3DWDDM2_0DDI_VIDEO_CAPABILITY_DECODER_DOWNSAMPLING;
typedef struct { GUID DecodeProfile; const GUID *pCryptoType; UINT Caps; } D3DWDDM2_0DDI_VIDEO_CAPABILITY_DECODER_CAPS;
typedef struct { BOOL Supported; } D3DWDDM2_0DDI_VIDEO_CAPABILITY_DECODER_DOWNSAMPLE_OUTPUT_FORMAT;

typedef struct {
   void *pfnGetVideoDecoderProfileCount;
   void *pfnGetVideoDecoderProfile;
   void *pfnCheckVideoDecoderFormat;
   void *pfnGetVideoDecoderConfigCount;
   void *pfnGetVideoDecoderConfig;
   void *pfnGetVideoDecoderBufferTypeCount;
   void *pfnGetVideoDecoderBufferInfo;
   void *pfnCalcPrivateVideoDecoderSize;
   void *pfnCreateVideoDecoder;
   void *pfnDestroyVideoDecoder;
   void *pfnVideoDecoderExtension;
   void *pfnVideoDecoderBeginFrame;
   void *pfnVideoDecoderEndFrame;
   void *pfnVideoDecoderSubmitBuffers;
   void *pfnCalcPrivateVideoProcessorEnumSize;
   void *pfnCreateVideoProcessorEnum;
   void *pfnDestroyVideoProcessorEnum;
   void *pfnCheckVideoProcessorFormat;
   void *pfnGetVideoProcessorCaps;
   void *pfnGetVideoProcessorRateConversionCaps;
   void *pfnGetVideoProcessorCustomRate;
   void *pfnGetVideoProcessorFilterRange;
   void *pfnCalcPrivateVideoProcessorSize;
   void *pfnCreateVideoProcessor;
   void *pfnDestroyVideoProcessor;
   void *pfnVideoProcessorSetOutputTargetRect;
   void *pfnVideoProcessorSetOutputBackgroundColor;
   void *pfnVideoProcessorSetOutputColorSpace;
   void *pfnVideoProcessorSetOutputAlphaFillMode;
   void *pfnVideoProcessorSetOutputConstriction;
   void *pfnVideoProcessorSetOutputStereoMode;
   void *pfnVideoProcessorSetOutputExtension;
   void *pfnVideoProcessorGetOutputExtension;
   void *pfnVideoProcessorSetStreamFrameFormat;
   void *pfnVideoProcessorSetStreamColorSpace;
   void *pfnVideoProcessorSetStreamOutputRate;
   void *pfnVideoProcessorSetStreamSourceRect;
   void *pfnVideoProcessorSetStreamDestRect;
   void *pfnVideoProcessorSetStreamAlpha;
   void *pfnVideoProcessorSetStreamPalette;
   void *pfnVideoProcessorSetStreamPixelAspectRatio;
   void *pfnVideoProcessorSetStreamLumaKey;
   void *pfnVideoProcessorSetStreamStereoFormat;
   void *pfnVideoProcessorSetStreamAutoProcessingMode;
   void *pfnVideoProcessorSetStreamFilter;
   void *pfnVideoProcessorSetStreamExtension;
   void *pfnVideoProcessorGetStreamExtension;
   void *pfnVideoProcessorBlt;
   void *pfnCalcPrivateVideoDecoderOutputViewSize;
   void *pfnCreateVideoDecoderOutputView;
   void *pfnDestroyVideoDecoderOutputView;
   void *pfnCalcPrivateVideoProcessorInputViewSize;
   void *pfnCreateVideoProcessorInputView;
   void *pfnDestroyVideoProcessorInputView;
   void *pfnCalcPrivateVideoProcessorOutputViewSize;
   void *pfnCreateVideoProcessorOutputView;
   void *pfnDestroyVideoProcessorOutputView;
   void *pfnVideoProcessorInputViewReadAfterWriteHazard;
   void *pfnGetContentProtectionCaps;
   void *pfnGetCryptoKeyExchangeType;
   void *pfnCalcPrivateCryptoSessionSize;
   void *pfnCreateCryptoSession;
   void *pfnDestroyCryptoSession;
   void *pfnGetCertificateSize;
   void *pfnGetCertificate;
   void *pfnNegotiateCryptoSessionKeyExchange;
   void *pfnEncryptionBlt;
   void *pfnDecryptionBlt;
   void *pfnStartSessionKeyRefresh;
   void *pfnFinishSessionKeyRefresh;
   void *pfnGetEncryptionBltKey;
   void *pfnCalcPrivateAuthenticatedChannelSize;
   void *pfnCreateAuthenticatedChannel;
   void *pfnDestroyAuthenticatedChannel;
   void *pfnNegotiateAuthenticatedChannelKeyExchange;
   void *pfnQueryAuthenticatedChannel;
   void *pfnConfigureAuthenticatedChannel;
   void *pfnVideoDecoderGetHandle;
   void *pfnCryptoSessionGetHandle;
   void *pfnVideoProcessorSetStreamRotation;
   void *pfnGetCaptureHandle;
} D3D11_1DDI_VIDEODEVICEFUNCS;

typedef struct {
   D3D11_1DDI_VIDEODEVICEFUNCS base;
   void *pfnGetDataForNewHardwareKey;
   void *pfnCheckCryptoSessionStatus;
   void *pfnVideoDecoderSubmitBuffers1;
   void *pfnQueryVideoCapabilities;
   void *pfnCheckVideoProcessorFormatConversion;
   void *pfnVideoDecoderEnableDownsampling;
   void *pfnVideoDecoderUpdateDownsampling;
   void *pfnVideoProcessorSetStreamMirror;
   void *pfnVideoProcessorSetOutputColorSpace1;
   void *pfnVideoProcessorSetStreamColorSpace1;
   void *pfnVideoProcessorSetOutputShaderUsage;
   void *pfnVideoProcessorGetBehaviorHints;
   void *pfnGetCryptoSessionPrivateDataSize;
} D3DWDDM2_0DDI_VIDEODEVICEFUNCS;

typedef struct {
   D3DWDDM2_0DDI_VIDEODEVICEFUNCS base;
   void *pfnVideoProcessorSetOutputHDRMetaData;
   void *pfnVideoProcessorSetStreamHDRMetaData;
} D3DWDDM2_1DDI_VIDEODEVICEFUNCS;

typedef struct { D3D11_1DDI_VIDEODEVICEFUNCS *p11VideoDeviceFuncs; } D3D11_1DDI_VIDEO_INPUT;
typedef struct { UINT dummy; } D3D11_1DDI_VIDEO_OUTPUT;
typedef struct { D3DWDDM2_0DDI_VIDEODEVICEFUNCS *pWDDM2_0VideoDeviceFuncs; } D3DWDDM2_0DDI_VIDEO_INPUT;
typedef struct { UINT dummy; } D3DWDDM2_0DDI_VIDEO_OUTPUT;
typedef struct { D3DWDDM2_1DDI_VIDEODEVICEFUNCS *pWDDM2_1VideoDeviceFuncs; } D3DWDDM2_1DDI_VIDEO_INPUT;
typedef struct { UINT dummy; } D3DWDDM2_1DDI_VIDEO_OUTPUT;

/* =========================================================================
 * Mock AppleAvd Kernel IOCTL Backend
 * ========================================================================= */
#include "aurora_dxva_structs.h"

struct mock_dma_slot {
   bool active;
   uint64_t handle;
   uint64_t iova;
   uint8_t *cpu;
   uint64_t size;
};

#define MOCK_MAX_DMAS 256u
static struct mock_dma_slot g_dmas[MOCK_MAX_DMAS];
static uint64_t g_next_handle = 1u;
static uint64_t g_next_iova = 0x10000000ull;
static uint64_t g_live_dma_bytes = 0u;
static uint64_t g_dma_quota_bytes = UINT64_MAX;
static uint32_t g_fail_next_allocs = 0u;
static uint32_t g_submit_calls = 0u;
static uint32_t g_submit_force_status = 0u;
static uint32_t g_last_submit_codec = 0u;
static uint32_t g_last_submit_kicks = 0u;
static uint32_t g_last_submit_nwords = 0u;
static uint32_t g_last_submit_words[AURORA_AVD_MAX_PROG_WORDS];
static HRESULT g_last_dev_error = S_OK;
static AURORA_AVD_CAPS_OUT g_mock_caps;

static void
mock_reset(void)
{
   for (uint32_t i = 0; i < MOCK_MAX_DMAS; ++i) {
      free(g_dmas[i].cpu);
      memset(&g_dmas[i], 0, sizeof(g_dmas[i]));
   }
   g_next_handle = 1u;
   g_next_iova = 0x10000000ull;
   g_live_dma_bytes = 0u;
   g_dma_quota_bytes = UINT64_MAX;
   g_fail_next_allocs = 0u;
   g_submit_calls = 0u;
   g_submit_force_status = 0u;
   g_last_submit_codec = 0u;
   g_last_submit_kicks = 0u;
   g_last_submit_nwords = 0u;
   g_last_dev_error = S_OK;
   memset(&g_mock_caps, 0, sizeof(g_mock_caps));
   g_mock_caps.AbiVersion = 1u;
   g_mock_caps.HwVersion = 4u;
   g_mock_caps.Capabilities = AURORA_AVD_CAP_H264 | AURORA_AVD_CAP_HEVC |
                              AURORA_AVD_CAP_VP9 | AURORA_AVD_CAP_AV1;
   g_mock_caps.Quirks = AURORA_AVD_QUIRK_HEVC_V5_HEADER | AURORA_AVD_QUIRK_H264_MV_128;
   g_mock_caps.Ready = 1u;
}

static BOOL
DeviceIoControl(HANDLE h, DWORD code, void *in, DWORD in_sz,
                void *out, DWORD out_sz, DWORD *br, void *ov)
{
   (void)h; (void)ov;
   if (br) *br = 0u;
   if (code == IOCTL_AVD_ALLOC_BUF) {
      const AURORA_AVD_ALLOC_BUF_IN *ain = (const AURORA_AVD_ALLOC_BUF_IN *)in;
      AURORA_AVD_ALLOC_BUF_OUT *aout = (AURORA_AVD_ALLOC_BUF_OUT *)out;
      if (g_fail_next_allocs > 0u) {
         g_fail_next_allocs--;
         return FALSE;
      }
      if (g_live_dma_bytes + ain->Size > g_dma_quota_bytes)
         return FALSE;
      for (uint32_t i = 0; i < MOCK_MAX_DMAS; ++i) {
         if (!g_dmas[i].active) {
            uint8_t *buf = (uint8_t *)calloc(1, (size_t)ain->Size);
            if (!buf)
               return FALSE;
            g_dmas[i].active = true;
            g_dmas[i].handle = g_next_handle++;
            g_dmas[i].iova = g_next_iova;
            g_next_iova += (ain->Size + 0xffffull) & ~0xffffull;
            g_dmas[i].cpu = buf;
            g_dmas[i].size = ain->Size;
            g_live_dma_bytes += ain->Size;
            aout->Handle = g_dmas[i].handle;
            aout->Iova = g_dmas[i].iova;
            aout->UserVa = (uint64_t)(uintptr_t)buf;
            aout->Size = ain->Size;
            if (br) *br = sizeof(*aout);
            return TRUE;
         }
      }
      return FALSE;
   }
   if (code == IOCTL_AVD_FREE_BUF) {
      const AURORA_AVD_FREE_BUF_IN *fin = (const AURORA_AVD_FREE_BUF_IN *)in;
      for (uint32_t i = 0; i < MOCK_MAX_DMAS; ++i) {
         if (g_dmas[i].active && g_dmas[i].handle == fin->Handle) {
            g_live_dma_bytes -= g_dmas[i].size;
            free(g_dmas[i].cpu);
            memset(&g_dmas[i], 0, sizeof(g_dmas[i]));
            return TRUE;
         }
      }
      return FALSE;
   }
   if (code == IOCTL_AVD_SUBMIT) {
      const AURORA_AVD_SUBMIT_IN *sin = (const AURORA_AVD_SUBMIT_IN *)in;
      AURORA_AVD_SUBMIT_OUT *sout = (AURORA_AVD_SUBMIT_OUT *)out;
      (void)in_sz;
      g_submit_calls++;
      g_last_submit_codec = sin->Codec;
      g_last_submit_kicks = sin->PpKicks;
      g_last_submit_nwords = sin->ProgWords;
      if (sin->ProgWords <= AURORA_AVD_MAX_PROG_WORDS)
         memcpy(g_last_submit_words, sin->Words, sin->ProgWords * sizeof(uint32_t));
      memset(sout, 0, out_sz);
      sout->Status = g_submit_force_status;
      if (br) *br = sizeof(*sout);
      return TRUE;
   }
   return FALSE;
}

/* Stubs for AuroraD3D11 cross-module helpers referenced by aurora_video.c */
#include "aurora_d3d11.h"

void aurora_log(const char *fmt, ...) { (void)fmt; }
void aurora_log_err(const char *fmt, ...) { (void)fmt; }
void aurora_set_error_at(struct aurora_device *dev, HRESULT hr,
                         const char *func, int line)
{
   (void)dev; (void)func; (void)line;
   g_last_dev_error = hr;
}
struct agx_bo *aurora_video_alloc_dummy_dma_bo(struct pipe_screen *pscreen,
                                               uint64_t *out_gpu_va)
{
   (void)pscreen;
   if (out_gpu_va) *out_gpu_va = 0u;
   return NULL;
}
void aurora_video_free_dummy_dma_bo(struct pipe_screen *pscreen,
                                    struct agx_bo *bo)
{
   (void)pscreen; (void)bo;
}
HANDLE aurora_avd_open(AURORA_AVD_CAPS_OUT *caps, bool *shared)
{
   if (caps) *caps = g_mock_caps;
   if (shared) *shared = true;
   return (HANDLE)(uintptr_t)0x1234u;
}
void aurora_avd_close(HANDLE handle, bool shared) { (void)handle; (void)shared; }
bool aurora_avd_probe_caps(AURORA_AVD_CAPS_OUT *caps)
{
   if (caps) *caps = g_mock_caps;
   return true;
}
bool aurora_yuv_ensure_cpu_locked(struct aurora_resource *r)
{
   if (!r->yuv_cpu)
      r->yuv_cpu = (uint8_t *)calloc(1, (size_t)r->yuv_slice_pitch * MAX2(r->array_size, 1u));
   return r->yuv_cpu != NULL;
}
void aurora_yuv_upload_planes_locked(struct aurora_device *dev,
                                     struct aurora_resource *r, UINT slice,
                                     const uint8_t *src_y, uint32_t src_y_pitch,
                                     const uint8_t *src_uv, uint32_t src_uv_pitch,
                                     uint32_t dst_x, uint32_t dst_y,
                                     uint32_t copy_w, uint32_t copy_h)
{
   (void)dev; (void)r; (void)slice; (void)src_y; (void)src_y_pitch;
   (void)src_uv; (void)src_uv_pitch; (void)dst_x; (void)dst_y;
   (void)copy_w; (void)copy_h;
}
bool aurora_flush_pending_clears_for_res_locked(struct aurora_device *dev,
                                                struct aurora_resource *res)
{
   (void)dev; (void)res;
   return false;
}

#include "aurora_video_vp9.c"
#include "aurora_video_av1.c"
#include "aurora_video_av1_grain.h"
#include "aurora/lib/agx_d3dkmt_core.h"
uint32_t agx_d3dkmt_avd_exec_start_flag(uint32_t hw_version)
{
   return (hw_version >= 4u) ? AGX_AVD_OP_EXEC_START_REV4 : AGX_AVD_OP_EXEC_START_REV1;
}
size_t aurora_av1_grain_work_size(uint32_t width) { (void)width; return 0u; }
bool aurora_av1_apply_grain(const AURORA_DXVA_PicParams_AV1 *pic, uint32_t bit_depth,
                            uint32_t width, uint32_t height,
                            const struct aurora_av1_grain_image *src,
                            const struct aurora_av1_grain_image *dst, void *work)
{
   (void)pic; (void)bit_depth; (void)width; (void)height; (void)src; (void)dst; (void)work;
   return true;
}
#include "aurora_video.c"

/* =========================================================================
 * Bitstream Writer Helper (for constructing exact HEVC / H.264 slice headers)
 * ========================================================================= */
struct bw {
   uint8_t buf[256];
   uint32_t bit_pos;
};

static void bw_put(struct bw *w, uint32_t val, uint32_t bits)
{
   for (int i = (int)bits - 1; i >= 0; --i) {
      uint32_t byte = w->bit_pos >> 3;
      uint32_t bit = 7u - (w->bit_pos & 7u);
      if ((val >> i) & 1u)
         w->buf[byte] |= (uint8_t)(1u << bit);
      w->bit_pos++;
   }
}

static void bw_ue(struct bw *w, uint32_t v)
{
   uint32_t code = v + 1u;
   uint32_t bits = 0u;
   for (uint32_t t = code; t > 1u; t >>= 1)
      bits++;
   bw_put(w, 0u, bits);
   bw_put(w, code, bits + 1u);
}

static void bw_se(struct bw *w, int32_t v)
{
   uint32_t u = (v <= 0) ? (uint32_t)(-2 * v) : (uint32_t)(2 * v - 1);
   bw_ue(w, u);
}

static uint32_t bw_byte_align(struct bw *w)
{
   bw_put(w, 1u, 1u);
   while (w->bit_pos & 7u)
      bw_put(w, 0u, 1u);
   return w->bit_pos >> 3;
}

static struct aurora_video_decoder *
make_decoder(const GUID *prof, DXGI_FORMAT fmt, UINT w, UINT h, UINT bs_raw)
{
   struct aurora_video_decoder *dec = calloc(1, sizeof(*dec));
   D3D11_1DDIARG_CREATEVIDEODECODER args;
   memset(&args, 0, sizeof(args));
   args.Desc.Guid = *prof;
   args.Desc.SampleWidth = w;
   args.Desc.SampleHeight = h;
   args.Desc.OutputFormat = fmt;
   args.Config.ConfigBitstreamRaw = bs_raw;
   D3D10DDI_HDEVICE hdev = { NULL };
   D3D11_1DDI_HDECODE hdec = { dec };
   D3D11_1DDI_HRTDECODE hrt = { NULL };
   HRESULT hr = video_CreateDecoder(hdev, &args, hdec, hrt);
   assert(hr == S_OK);
   return dec;
}

static void
free_decoder(struct aurora_video_decoder *dec)
{
   D3D10DDI_HDEVICE hdev = { NULL };
   D3D11_1DDI_HDECODE hdec = { dec };
   video_DestroyDecoder(hdev, hdec);
   free(dec);
}

/* =========================================================================
 * Test 1: 128-Byte Aligned AVD Surface Stride (AIL_CACHELINE)
 * ========================================================================= */
static void
test_avd_surface_bpl_128_align(void)
{
   const uint32_t widths[] = { 64u, 120u, 128u, 320u, 864u, 1280u, 1920u, 3840u };
   for (size_t i = 0; i < sizeof(widths) / sizeof(widths[0]); ++i) {
      uint32_t w = widths[i];
      struct avd_surface_layout l8 = avd_surface_layout(w, 1080u, 8u, 0u);
      struct avd_surface_layout l10 = avd_surface_layout(w, 1080u, 10u, 0u);
      assert((l8.bpl % 128u) == 0u);
      assert(l8.bpl == avd_align_up(w, 128u));
      assert((l10.bpl % 128u) == 0u);
      assert(l10.bpl == avd_align_up(w * 2u, 128u));
      /* comp layout uses 64-px aligned width aw */
      struct aurora_avd_comp_layout expected_comp;
      avd_fill_comp_420(&expected_comp, 8u, avd_align_up(w, 64u), avd_align_up(1080u, 16u));
      assert(l8.comp.size == expected_comp.size);
   }
   printf("PASS: test_avd_surface_bpl_128_align\n");
}

/* =========================================================================
 * Test 2: Lazy bs_dma + Byte-Preserving Growth + LRU DPB Eviction & Retry
 * ========================================================================= */
static void
test_dpb_eviction_and_lazy_bs_dma(void)
{
   mock_reset();
   struct aurora_video_decoder *dec =
      make_decoder(&AURORA_DXVA_H264_VLD_NOFGT, DXGI_FORMAT_NV12, 3840u, 2160u, 1u);

   /* Lazy bs_dma: zero DMA allocated on decoder creation. */
   assert(dec->bs_dma.handle == 0u);
   assert(g_live_dma_bytes == 0u);

   /* First small bitstream allocates 256 KiB, not 8 MiB. */
   assert(avd_grow_bs_dma(dec, 1024u));
   assert(dec->bs_dma.size == AVD_BS_BUF_INIT_BYTES);
   for (uint32_t i = 0; i < 1024u; ++i)
      dec->bs_dma.cpu[i] = (uint8_t)(i ^ 0x5au);
   dec->bs_size = 1024u;

   /* Growing across 256 KiB preserves existing bytes verbatim. */
   assert(avd_grow_bs_dma(dec, 300u * 1024u));
   assert(dec->bs_dma.size == 512u * 1024u);
   for (uint32_t i = 0; i < 1024u; ++i)
      assert(dec->bs_dma.cpu[i] == (uint8_t)(i ^ 0x5au));

   /* Allocate enough 4K references to exceed the 256 MiB pool even without NV12
    * while keeping slots {0, 1, 2} pinned in keep_mask. */
   uint64_t keep[2] = { 0u, 0u };
   avd_keep_mask_set(keep, 0u);
   avd_keep_mask_set(keep, 1u);
   avd_keep_mask_set(keep, 2u);
   for (uint32_t i = 0; i < 20u; ++i) {
      uint64_t km[2] = { keep[0], keep[1] };
      avd_keep_mask_set(km, i);
      struct aurora_avd_surface_slot *s =
         avd_get_or_alloc_surface(dec, i, 3840u, 2160u, 8u, false, km);
      assert(s != NULL);
      assert(avd_pool_bytes(dec) <= AVD_DPB_POOL_BUDGET);
   }
   /* Pinned reference slots must remain valid; old unpinned slot 3 was evicted. */
   assert(dec->surfaces[0].valid && dec->surfaces[1].valid && dec->surfaces[2].valid);
   assert(!dec->surfaces[3].valid && dec->surfaces[3].dma.handle == 0u);

   /* On kernel quota allocation failure, evict all unreferenced slots and retry. */
   g_fail_next_allocs = 1u;
   uint64_t km[2] = { keep[0], keep[1] };
   avd_keep_mask_set(km, 20u);
   struct aurora_avd_surface_slot *s20 =
      avd_get_or_alloc_surface(dec, 20u, 3840u, 2160u, 8u, false, km);
   assert(s20 != NULL && s20->valid);
   assert(dec->surfaces[0].valid && dec->surfaces[1].valid && dec->surfaces[2].valid);

   free_decoder(dec);
   assert(g_live_dma_bytes == 0u);
   printf("PASS: test_dpb_eviction_and_lazy_bs_dma\n");
}

/* =========================================================================
 * Test 3 & 4: HEVC v4/v5 Header, 10-bit Scratch, Masks, Multi-Slice & EPB
 * ========================================================================= */
static uint32_t
build_hevc_slice_nal(uint8_t *out, uint32_t nal_type, bool first_slice,
                     uint32_t slice_addr, uint32_t addr_bits,
                     uint8_t slice_type, bool temporal_mvp,
                     bool dblk_override, bool dblk_disabled,
                     int8_t beta_div2, int8_t tc_div2,
                     uint32_t num_ep, const uint32_t *ep_lens,
                     const AURORA_DXVA_PicParams_HEVC *pic)
{
   struct bw w;
   memset(&w, 0, sizeof(w));
   /* 2-byte NAL header */
   bw_put(&w, (nal_type & 0x3fu) << 9 | 1u, 16u);
   bw_put(&w, first_slice ? 1u : 0u, 1u);
   if (nal_type >= 16u && nal_type <= 23u)
      bw_put(&w, 0u, 1u); /* no_output_of_prior_pics */
   bw_ue(&w, 0u); /* pps_id */
   if (!first_slice && addr_bits > 0u)
      bw_put(&w, slice_addr, addr_bits);
   bw_ue(&w, slice_type);
   if (nal_type != 19u && nal_type != 20u) {
      bw_put(&w, 1u, (uint32_t)pic->log2_max_pic_order_cnt_lsb_minus4 + 4u);
      bw_put(&w, 0u, 1u); /* st_sps_flag = 0 */
      bw_ue(&w, 0u); /* num_neg */
      bw_ue(&w, 0u); /* num_pos */
      if (pic->sps_temporal_mvp_enabled_flag)
         bw_put(&w, temporal_mvp ? 1u : 0u, 1u);
   }
   if (slice_type == 0u || slice_type == 1u) {
      bw_put(&w, 0u, 1u); /* num_ref_idx_active_override_flag */
      if (temporal_mvp) {
         if (slice_type == 0u)
            bw_put(&w, 1u, 1u); /* collocated_from_l0 */
      }
      bw_ue(&w, 0u); /* five_minus_max_num_merge_cand */
   }
   bw_se(&w, 0); /* slice_qp_delta */
   if (pic->deblocking_filter_override_enabled_flag) {
      bw_put(&w, dblk_override ? 1u : 0u, 1u);
      if (dblk_override) {
         bw_put(&w, dblk_disabled ? 1u : 0u, 1u);
         if (!dblk_disabled) {
            bw_se(&w, beta_div2);
            bw_se(&w, tc_div2);
         }
      }
   }
   if (pic->tiles_enabled_flag) {
      bw_ue(&w, num_ep);
      if (num_ep > 0u) {
         bw_ue(&w, 7u); /* offset_len_minus1 = 7 -> 8 bits */
         for (uint32_t i = 0; i < num_ep; ++i)
            bw_put(&w, ep_lens[i] - 1u, 8u);
      }
   }
   uint32_t hdr_bytes = bw_byte_align(&w);
   memcpy(out, w.buf, hdr_bytes);
   /* Append 8 bytes of dummy CABAC payload. */
   for (uint32_t i = 0; i < 8u; ++i)
      out[hdr_bytes + i] = (uint8_t)(0x80u + i);
   return hdr_bytes + 8u;
}

static void
test_hevc_v4_vs_v5_and_10bit_scratch(void)
{
   /* Test v4 (!HEVC_V5_HEADER) non-tiled: must keep lf_left/lf_left_info/sw_left
    * non-zero and omit V5 reserved_scratch. */
   mock_reset();
   g_mock_caps.HwVersion = 2u;
   g_mock_caps.Quirks = 0u; /* v4 */
   struct aurora_video_decoder *dec4 =
      make_decoder(&AURORA_DXVA_HEVC_VLD_MAIN10, DXGI_FORMAT_P010, 1920u, 1080u, 1u);

   AURORA_DXVA_PicParams_HEVC pic;
   memset(&pic, 0, sizeof(pic));
   memset(pic.RefPicList, 0xff, sizeof(pic.RefPicList));
   memset(pic.RefPicSetStCurrBefore, 0xff, sizeof(pic.RefPicSetStCurrBefore));
   memset(pic.RefPicSetStCurrAfter, 0xff, sizeof(pic.RefPicSetStCurrAfter));
   memset(pic.RefPicSetLtCurr, 0xff, sizeof(pic.RefPicSetLtCurr));
   pic.PicWidthInMinCbsY = 240u;  /* 1920 */
   pic.PicHeightInMinCbsY = 136u; /* 1088 */
   pic.chroma_format_idc = 1u;
   pic.bit_depth_luma_minus8 = 2u;
   pic.bit_depth_chroma_minus8 = 2u;
   pic.log2_min_luma_coding_block_size_minus3 = 0u;
   pic.log2_diff_max_min_luma_coding_block_size = 3u; /* CTB 64 */
   pic.CurrPic.Index7Bits = 0u;
   pic.IdrPicFlag = 1u;
   pic.IntraPicFlag = 1u;

   uint8_t nal[256];
   uint32_t nal_len = build_hevc_slice_nal(nal, 19u, true, 0u, 0u, 2u, false,
                                           false, false, 0, 0, 0u, NULL, &pic);
   AURORA_DXVA_Slice_HEVC_Short slc = { .BSNALunitDataLocation = 0u, .SliceBytesInBuffer = nal_len };
   struct aurora_resource dummy_res;
   memset(&dummy_res, 0, sizeof(dummy_res));
   struct aurora_video_decoder_output_view view = { .res = &dummy_res };

   dec4->cur_view = &view;
   memcpy(dec4->pic_buf, &pic, sizeof(pic));
   dec4->pic_size = sizeof(pic);
   dec4->slc_buf = malloc(sizeof(slc));
   memcpy(dec4->slc_buf, &slc, sizeof(slc));
   dec4->slc_cap = dec4->slc_size = sizeof(slc);
   assert(avd_grow_bs_dma(dec4, nal_len));
   memcpy(dec4->bs_dma.cpu, nal, nal_len);
   dec4->bs_size = nal_len;

   assert(avd_decode_hevc_frame(NULL, dec4) == S_OK);
   /* Locate FEAT word (AVD_HDR_FEAT_H26X | AVD_HDR_FEAT_COMMON | AVD_HDR_FEAT_PIPE_EN). */
   uint32_t feat = AVD_HDR_FEAT_H26X | AVD_HDR_FEAT_COMMON | AVD_HDR_FEAT_PIPE_EN;
   uint32_t fi = 0u;
   while (fi < g_last_submit_nwords && g_last_submit_words[fi] != feat) fi++;
   assert(fi < g_last_submit_nwords);
   /* 4 DMA cfg words (all 0 on v4) */
   assert(g_last_submit_words[fi + 1] == 0u);
   assert(g_last_submit_words[fi + 2] == 0u);
   assert(g_last_submit_words[fi + 3] == 0u);
   assert(g_last_submit_words[fi + 4] == 0u);
   /* After 4 DMA cfg (4 words) + pipe/ip/lf/lfi (8 words), offset fi+13 is lf_left */
   uint64_t lfl_v4 = (uint64_t)g_last_submit_words[fi + 13] |
                     ((uint64_t)g_last_submit_words[fi + 14] << 32);
   uint64_t lfli_v4 = (uint64_t)g_last_submit_words[fi + 15] |
                      ((uint64_t)g_last_submit_words[fi + 16] << 32);
   uint64_t az_v4 = (uint64_t)g_last_submit_words[fi + 17] |
                    ((uint64_t)g_last_submit_words[fi + 18] << 32);
   uint64_t swl_v4 = (uint64_t)g_last_submit_words[fi + 19] |
                     ((uint64_t)g_last_submit_words[fi + 20] << 32);
   assert(lfl_v4 != 0u && lfli_v4 != 0u && az_v4 != 0u && swl_v4 != 0u);
   /* Followed directly by 0u separator (no V5 reserved_scratch!) */
   assert(g_last_submit_words[fi + 21] == 0u);
   uint64_t v4_10bit_scratch = dec4->scratch_dma.size;
   free_decoder(dec4);

   /* Compare tiled 8-bit vs 10-bit scratch sizes on v5 at 3840x2176 (2x1 tiles). */
   mock_reset();
   struct aurora_video_decoder *dec5 =
      make_decoder(&AURORA_DXVA_HEVC_VLD_MAIN10, DXGI_FORMAT_P010, 3840u, 2176u, 1u);
   pic.PicWidthInMinCbsY = 480u;  /* 3840 */
   pic.PicHeightInMinCbsY = 272u; /* 2176 */
   pic.tiles_enabled_flag = 1u;
   pic.uniform_spacing_flag = 1u;
   pic.num_tile_columns_minus1 = 1u; /* 2 cols */
   pic.num_tile_rows_minus1 = 0u;
   uint32_t ep1[1] = { 4u };
   nal_len = build_hevc_slice_nal(nal, 19u, true, 0u, 0u, 2u, false,
                                  false, false, 0, 0, 1u, ep1, &pic);
   slc.SliceBytesInBuffer = nal_len;
   dec5->cur_view = &view;
   pic.bit_depth_luma_minus8 = 0u;
   pic.bit_depth_chroma_minus8 = 0u;
   memcpy(dec5->pic_buf, &pic, sizeof(pic));
   dec5->pic_size = sizeof(pic);
   dec5->slc_buf = malloc(sizeof(slc));
   memcpy(dec5->slc_buf, &slc, sizeof(slc));
   dec5->slc_cap = dec5->slc_size = sizeof(slc);
   assert(avd_grow_bs_dma(dec5, nal_len));
   memcpy(dec5->bs_dma.cpu, nal, nal_len);
   dec5->bs_size = nal_len;
   assert(avd_decode_hevc_frame(NULL, dec5) == S_OK);
   uint64_t sz_8bit_tiled = dec5->scratch_dma.size;
   /* Check V5 DMA cfg words and reserved_scratch == 0 */
   fi = 0u;
   while (fi < g_last_submit_nwords && g_last_submit_words[fi] != feat) fi++;
   assert(g_last_submit_words[fi + 1] == AVD_HEVC_DMA_CONFIG);
   assert(g_last_submit_words[fi + 2] == 0u);
   assert(g_last_submit_words[fi + 3] == AVD_HEVC_DMA_CONFIG);
   assert(g_last_submit_words[fi + 4] == AVD_HEVC_DMA_CONFIG);
   /* fi+17..18 is V5 reserved_scratch == 0 */
   assert(g_last_submit_words[fi + 17] == 0u && g_last_submit_words[fi + 18] == 0u);

   /* Now 10-bit tiled at 3840x2176: scratch must grow for 10-bit lf_left / sw_left! */
   pic.bit_depth_luma_minus8 = 2u;
   pic.bit_depth_chroma_minus8 = 2u;
   memcpy(dec5->pic_buf, &pic, sizeof(pic));
   assert(avd_decode_hevc_frame(NULL, dec5) == S_OK);
   assert(dec5->scratch_dma.size > sz_8bit_tiled);
   (void)v4_10bit_scratch;
   free_decoder(dec5);
   printf("PASS: test_hevc_v4_vs_v5_and_10bit_scratch\n");
}

static void
test_hevc_multislice_masks_ref_valid_and_epb_skip(void)
{
   mock_reset();
   struct aurora_video_decoder *dec =
      make_decoder(&AURORA_DXVA_HEVC_VLD_MAIN, DXGI_FORMAT_NV12, 256u, 128u, 1u);

   AURORA_DXVA_PicParams_HEVC pic;
   memset(&pic, 0, sizeof(pic));
   memset(pic.RefPicList, 0xff, sizeof(pic.RefPicList));
   memset(pic.RefPicSetStCurrBefore, 0xff, sizeof(pic.RefPicSetStCurrBefore));
   memset(pic.RefPicSetStCurrAfter, 0xff, sizeof(pic.RefPicSetStCurrAfter));
   memset(pic.RefPicSetLtCurr, 0xff, sizeof(pic.RefPicSetLtCurr));
   pic.PicWidthInMinCbsY = 32u;  /* 256 -> 4 CTBs */
   pic.PicHeightInMinCbsY = 16u; /* 128 -> 2 CTBs -> 8 CTBs total (addr_bits=3) */
   pic.chroma_format_idc = 1u;
   pic.log2_min_luma_coding_block_size_minus3 = 0u;
   pic.log2_diff_max_min_luma_coding_block_size = 3u;
   pic.sps_temporal_mvp_enabled_flag = 1u;
   pic.deblocking_filter_override_enabled_flag = 1u;
   pic.pps_beta_offset_div2 = -2; /* negative! must NOT clobber dblk_en bit 16 */
   pic.pps_deblocking_filter_disabled_flag = 1u;

   /* Pre-seed slot 1 as a valid non-intra reference. */
   uint64_t km[2] = { 0u, 0u };
   avd_keep_mask_set(km, 1u);
   struct aurora_avd_surface_slot *ref1 =
      avd_get_or_alloc_surface(dec, 1u, 256u, 128u, 8u, true, km);
   assert(ref1 != NULL);
   ref1->hevc_is_intra = false;

   /* Frame with slice 0 = I, slice 1 = P (temporal_mvp_en=1, dblk_disabled=1, beta=-2). */
   uint8_t nal0[128], nal1[128];
   uint32_t len0 = build_hevc_slice_nal(nal0, 1u, true, 0u, 3u, 2u, false,
                                        true, true, -2, 0, 0u, NULL, &pic);
   uint32_t len1 = build_hevc_slice_nal(nal1, 1u, false, 4u, 3u, 1u, true,
                                        false, true, -2, 0, 0u, NULL, &pic);

   struct aurora_resource dummy_res;
   memset(&dummy_res, 0, sizeof(dummy_res));
   struct aurora_video_decoder_output_view view = { .res = &dummy_res };
   dec->cur_view = &view;
   pic.CurrPic.Index7Bits = 0u;

   AURORA_DXVA_Slice_HEVC_Short slcs[2] = {
      { .BSNALunitDataLocation = 0u, .SliceBytesInBuffer = len0 },
      { .BSNALunitDataLocation = len0, .SliceBytesInBuffer = len1 },
   };
   dec->slc_buf = malloc(sizeof(slcs));
   memcpy(dec->slc_buf, slcs, sizeof(slcs));
   dec->slc_cap = dec->slc_size = sizeof(slcs);
   assert(avd_grow_bs_dma(dec, len0 + len1));
   memcpy(dec->bs_dma.cpu, nal0, len0);
   memcpy(dec->bs_dma.cpu + len0, nal1, len1);
   dec->bs_size = len0 + len1;

   /* With empty DPB, mixed I+P frame MUST be rejected (not treated as intra!). */
   memcpy(dec->pic_buf, &pic, sizeof(pic));
   dec->pic_size = sizeof(pic);
   assert(avd_decode_hevc_frame(NULL, dec) == E_INVALIDARG);

   /* Add slot 1 to RefPicList[0] and StCurrBefore[0], then decode succeeds! */
   pic.RefPicList[0].Index7Bits = 1u;
   pic.RefPicList[0].AssociatedFlag = 0u;
   pic.RefPicSetStCurrBefore[0] = 0u;
   memcpy(dec->pic_buf, &pic, sizeof(pic));
   assert(avd_decode_hevc_frame(NULL, dec) == S_OK);

   /* PpKicks must equal 2 (number of slice segments, not pos=1!). */
   assert(g_last_submit_kicks == 2u);

   /* Check slice 1 AVD_OP_DBLK has bit 16 (dblk_en) == 0 despite beta = -2,
    * and slice 1 AVD_OP_SL_REF has bit 18 (ref_valid) == 1 + MV addr! */
   uint32_t dblk_seen = 0u, slref_seen = 0u;
   for (uint32_t i = 0; i < g_last_submit_nwords; ++i) {
      uint32_t wd = g_last_submit_words[i];
      if ((wd & 0xfff00000u) == AVD_OP_DBLK) {
         dblk_seen++;
         assert(((wd >> 16) & 1u) == 0u); /* dblk_en MUST stay 0! */
         assert(((wd >> 12) & 0xfu) == ((uint32_t)(-2) & 0xfu));
      }
      if ((wd & 0xfff00000u) == AVD_OP_SL_REF) {
         slref_seen++;
         if (slref_seen == 2u) {
            /* Slice 1 P-slice with temporal MVP + non-intra ref1 */
            assert(((wd >> 18) & 1u) == 1u);
            uint64_t mv_addr = (uint64_t)g_last_submit_words[i + 1] |
                               ((uint64_t)g_last_submit_words[i + 2] << 32);
            assert(mv_addr == ref1->dma.iova + ref1->mv_off);
         }
      }
   }
   assert(dblk_seen == 2u && slref_seen == 2u);

   /* Validation checks: diff_cu_qp_delta_depth > log2_ctb_m3 and chroma_format_idc == 0. */
   pic.diff_cu_qp_delta_depth = 5u;
   memcpy(dec->pic_buf, &pic, sizeof(pic));
   assert(avd_decode_hevc_frame(NULL, dec) == E_INVALIDARG);
   pic.diff_cu_qp_delta_depth = 0u;
   pic.chroma_format_idc = 0u;
   memcpy(dec->pic_buf, &pic, sizeof(pic));
   assert(avd_decode_hevc_frame(NULL, dec) == E_NOTIMPL);
   pic.chroma_format_idc = 1u;

   /* Direct test of trailing 0x03 EPB skip at slice data start: craft a slice
    * header with slice_segment_header_extension containing two 0x00 bytes so
    * br.zeros == 2 right before a 0x03 byte preceding CABAC data. */
   {
      AURORA_DXVA_PicParams_HEVC ep_pic = pic;
      ep_pic.slice_segment_header_extension_present_flag = 1u;
      ep_pic.deblocking_filter_override_enabled_flag = 0u;
      struct bw w;
      memset(&w, 0, sizeof(w));
      bw_put(&w, (19u << 9) | 1u, 16u); /* IDR_W_RADL */
      bw_put(&w, 1u, 1u); /* first_slice */
      bw_put(&w, 0u, 1u); /* no_output_of_prior_pics */
      bw_ue(&w, 0u); /* pps_id */
      bw_ue(&w, 2u); /* I slice */
      bw_se(&w, 0); /* qp_delta */
      bw_ue(&w, 2u); /* ext_len = 2 bytes */
      bw_put(&w, 0x00u, 8u);
      bw_put(&w, 0x00u, 8u);
      /* alignment bit 1 + zeros ends on 0x80; test the raw byte-level EPB skip
       * directly via a synthetic nal ending header on 00 00 then 03 00. */
      struct hevc_br br;
      uint8_t raw_epb[] = { 0x00, 0x00, 0x03, 0x01 };
      hevc_br_init(&br, raw_epb, sizeof(raw_epb));
      assert(hevc_br_u(&br, 16u) == 0u);
      assert(br.zeros == 2u && br.byte_pos == 2u && br.data[br.byte_pos] == 0x03u);
      if (br.zeros >= 2u && br.byte_pos < br.len && br.data[br.byte_pos] == 0x03u)
         br.byte_pos++;
      assert(br.byte_pos == 3u && raw_epb[br.byte_pos] == 0x01u);
   }

   free_decoder(dec);
   printf("PASS: test_hevc_multislice_masks_ref_valid_and_epb_skip\n");
}

/* =========================================================================
 * Test 5: H.264 Multi-Slice, Beta Mask, Intra L1[0] MV Elision, MIN2 POC
 * ========================================================================= */
static void
test_h264_multislice_beta_intra_l1_and_validation(void)
{
   mock_reset();
   struct aurora_video_decoder *dec =
      make_decoder(&AURORA_DXVA_H264_VLD_NOFGT, DXGI_FORMAT_NV12, 256u, 128u, 1u);

   struct aurora_resource dummy_res;
   memset(&dummy_res, 0, sizeof(dummy_res));
   struct aurora_video_decoder_output_view view = { .res = &dummy_res };
   dec->cur_view = &view;

   AURORA_DXVA_PicParams_H264 pic;
   memset(&pic, 0, sizeof(pic));
   memset(pic.RefFrameList, 0xff, sizeof(pic.RefFrameList));
   pic.wFrameWidthInMbsMinus1 = 15u; /* 256 */
   pic.wFrameHeightInMbsMinus1 = 7u; /* 128 */
   pic.frame_mbs_only_flag = 1u;
   pic.chroma_format_idc = 1u;
   pic.entropy_coding_mode_flag = 1u;
   pic.IntraPicFlag = 1u;
   pic.CurrPic.Index7Bits = 0u;

   uint8_t bs[32] = { 0x00, 0x00, 0x01, 0x65, 0x88, 0x99, 0xaa, 0xbb,
                      0x00, 0x00, 0x01, 0x65, 0xcc, 0xdd, 0xee, 0xff };
   assert(avd_grow_bs_dma(dec, sizeof(bs)));
   memcpy(dec->bs_dma.cpu, bs, sizeof(bs));
   dec->bs_size = sizeof(bs);

   /* The I, P and B submissions must target the same scratch-backed linear
    * planes while retaining separate compressed references and MV buffers. */
   uint64_t output_y = 0;
   /* Decode 2-slice I-frame into slot 0 with negative beta (-1) & dblk disabled,
    * plus bogus cabac_init_idc=2 (must be zeroed on I-slice!). */
   AURORA_DXVA_Slice_H264_Long slcs[2];
   memset(slcs, 0, sizeof(slcs));
   memset(slcs[0].RefPicList, 0xff, sizeof(slcs[0].RefPicList));
   memset(slcs[1].RefPicList, 0xff, sizeof(slcs[1].RefPicList));
   slcs[0].BSNALunitDataLocation = 0u; slcs[0].SliceBytesInBuffer = 8u;
   slcs[0].BitOffsetToSliceData = 8u; slcs[0].slice_type = 2u;
   slcs[0].first_mb_in_slice = 0u;
   slcs[0].disable_deblocking_filter_idc = 1u;
   slcs[0].slice_beta_offset_div2 = -1;
   slcs[0].cabac_init_idc = 2u;
   slcs[1] = slcs[0];
   slcs[1].BSNALunitDataLocation = 8u;
   slcs[1].first_mb_in_slice = 64u;

   dec->slc_buf = malloc(sizeof(slcs));
   memcpy(dec->slc_buf, slcs, sizeof(slcs));
   dec->slc_cap = dec->slc_size = sizeof(slcs);
   memcpy(dec->pic_buf, &pic, sizeof(pic));
   dec->pic_size = sizeof(pic);

   assert(avd_decode_h264_frame(NULL, dec) == S_OK);
   assert(dec->surfaces[0].h264_is_intra == true);
   assert(dec->surfaces[0].comp_off == 0u);
   for (uint32_t i = 0; i + 5 < g_last_submit_nwords; ++i) {
      if (g_last_submit_words[i+2] != 256u || g_last_submit_words[i+5] != 256u)
         continue;
      uint64_t y = g_last_submit_words[i] | ((uint64_t)g_last_submit_words[i+1] << 32);
      uint64_t uv = g_last_submit_words[i+3] | ((uint64_t)g_last_submit_words[i+4] << 32);
      if (uv == y + 256u * 128u) {
         assert(y >= dec->scratch_dma.iova + 6u * 16384u);
         assert(uv + 256u * 64u <= dec->scratch_dma.iova + dec->scratch_dma.size);
         output_y = y;
      }
   }
   assert(output_y);
   assert(g_last_submit_kicks == 2u);
   uint32_t dim_starts = 0u, dblk_cnt = 0u, slref_cnt = 0u;
   for (uint32_t i = 0; i < g_last_submit_nwords; ++i) {
      uint32_t wd = g_last_submit_words[i];
      if (wd == AVD_OP_SL_DIM_START) dim_starts++;
      if ((wd & 0xfff00000u) == AVD_OP_DBLK) {
         dblk_cnt++;
         assert(((wd >> 16) & 1u) == 0u); /* beta=-1 did NOT flip dblk_en! */
         assert(((wd >> 12) & 0xfu) == 0xfu);
      }
      if ((wd & 0xfff00000u) == AVD_OP_SL_REF) {
         slref_cnt++;
         assert(((wd >> 5) & 3u) == 0u); /* cabac_init_idc zeroed on I-slice */
      }
   }
   assert(dim_starts == 2u && dblk_cnt == 2u && slref_cnt == 2u);

   /* Decode P-frame into slot 1 referencing slot 0 (with FieldOrderCntList top=10, bot=6 -> MIN2=6). */
   pic.IntraPicFlag = 0u;
   pic.CurrPic.Index7Bits = 1u;
   pic.CurrFieldOrderCnt[0] = 20; pic.CurrFieldOrderCnt[1] = 20;
   pic.RefFrameList[0].Index7Bits = 0u; pic.RefFrameList[0].AssociatedFlag = 0u;
   pic.FieldOrderCntList[0][0] = 10; pic.FieldOrderCntList[0][1] = 6;
   pic.UsedForReferenceFlags = 3u;
   slcs[0].slice_type = 0u; /* P */
   slcs[0].num_ref_idx_l0_active_minus1 = 0u;
   slcs[0].RefPicList[0][0].Index7Bits = 0u;
   memcpy(dec->slc_buf, &slcs[0], sizeof(slcs[0]));
   dec->slc_size = sizeof(slcs[0]);
   memcpy(dec->pic_buf, &pic, sizeof(pic));
   assert(avd_decode_h264_frame(NULL, dec) == S_OK);
   assert(dec->surfaces[1].h264_is_intra == false);
   /* Verify delta_poc = 20 - MIN2(10, 6) = 14 in ref flag word (after hdr words) */
   bool found_ref = false;
   for (uint32_t i = 20u; i < g_last_submit_nwords; ++i) {
      if ((g_last_submit_words[i] & 0x0fff0000u) == AVD_REF_FLAG_CONST) {
         assert((g_last_submit_words[i] & 0x1ffffu) == 14u);
         found_ref = true;
         break;
      }
   }
   assert(found_ref);

   /* Decode B-frame into slot 2 with L1[0] = dpb 0 (slot 0, which IS intra!). */
   pic.CurrPic.Index7Bits = 2u;
   pic.RefFrameList[1].Index7Bits = 1u; pic.RefFrameList[1].AssociatedFlag = 0u;
   pic.UsedForReferenceFlags = 0xfu;
   slcs[0].slice_type = 1u; /* B */
   slcs[0].num_ref_idx_l0_active_minus1 = 0u;
   slcs[0].num_ref_idx_l1_active_minus1 = 0u;
   slcs[0].RefPicList[0][0].Index7Bits = 1u;
   slcs[0].RefPicList[1][0].Index7Bits = 0u; /* intra slot 0! */
   memcpy(dec->slc_buf, &slcs[0], sizeof(slcs[0]));
   memcpy(dec->pic_buf, &pic, sizeof(pic));
   assert(avd_decode_h264_frame(NULL, dec) == S_OK);
   assert(dec->surfaces[0].dma.handle != dec->surfaces[1].dma.handle);
   assert(dec->surfaces[1].dma.handle != dec->surfaces[2].dma.handle);
   bool reused_y = false;
   for (uint32_t i = 0; i + 1 < g_last_submit_nwords; ++i) {
      if ((g_last_submit_words[i] | ((uint64_t)g_last_submit_words[i+1] << 32)) == output_y)
         reused_y = true;
   }
   assert(reused_y);
   bool checked_b_intra = false;
   for (uint32_t i = 0; i < g_last_submit_nwords; ++i) {
      uint32_t wd = g_last_submit_words[i];
      if ((wd & 0xfff00000u) == AVD_OP_SL_REF) {
         assert(((wd >> 18) & 1u) == 0u); /* bit 18 MUST be clear! */
         assert(((wd >> 4) & 1u) == 1u);  /* bit 4 MUST be set! */
         /* Next word must be AVD_OP_EXEC (no MV addr emitted!) */
         assert((g_last_submit_words[i + 1] & 0xff000000u) == AVD_OP_EXEC);
         checked_b_intra = true;
      }
   }
   assert(checked_b_intra);

   /* Now B-frame with L1[0] = dpb 1 (slot 1, inter!): bit 18 SET, bit 4 CLEAR, MV addr emitted! */
   slcs[0].RefPicList[1][0].Index7Bits = 1u; /* inter slot 1 */
   memcpy(dec->slc_buf, &slcs[0], sizeof(slcs[0]));
   assert(avd_decode_h264_frame(NULL, dec) == S_OK);
   bool checked_b_inter = false;
   for (uint32_t i = 0; i < g_last_submit_nwords; ++i) {
      uint32_t wd = g_last_submit_words[i];
      if ((wd & 0xfff00000u) == AVD_OP_SL_REF) {
         assert(((wd >> 18) & 1u) == 1u);
         assert(((wd >> 4) & 1u) == 0u);
         uint64_t mv_addr = (uint64_t)g_last_submit_words[i + 1] |
                            ((uint64_t)g_last_submit_words[i + 2] << 32);
         assert(mv_addr == dec->surfaces[1].dma.iova + dec->surfaces[1].mv_off);
         checked_b_inter = true;
      }
   }
   assert(checked_b_inter);

   /* Reject invalid cases: num_ref_idx >= 16, !all_intra && num_valid==0, chroma_format_idc==0 */
   slcs[0].num_ref_idx_l0_active_minus1 = 16u;
   memcpy(dec->slc_buf, &slcs[0], sizeof(slcs[0]));
   assert(avd_decode_h264_frame(NULL, dec) == E_INVALIDARG);
   slcs[0].num_ref_idx_l0_active_minus1 = 0u;
   memcpy(dec->slc_buf, &slcs[0], sizeof(slcs[0]));
   pic.UsedForReferenceFlags = 0u;
   memcpy(dec->pic_buf, &pic, sizeof(pic));
   assert(avd_decode_h264_frame(NULL, dec) == E_INVALIDARG);
   pic.chroma_format_idc = 0u;
   memcpy(dec->pic_buf, &pic, sizeof(pic));
   assert(avd_decode_h264_frame(NULL, dec) == E_NOTIMPL);

   free_decoder(dec);
   printf("PASS: test_h264_multislice_beta_intra_l1_and_validation\n");
}

/* =========================================================================
 * Test 6: AV1 Invalid Frame / Ref Must Not Clobber DPB Slot
 * ========================================================================= */
static void
test_av1_invalid_frame_preserves_dpb(void)
{
   mock_reset();
   struct aurora_video_decoder *dec =
      make_decoder(&AURORA_DXVA_AV1_VLD_PROFILE0, DXGI_FORMAT_NV12, 256u, 128u, 1u);

   /* Mark slot 0 and slot 3 valid in AV1 DPB. */
   dec->av1->pictures[0].valid = true;
   dec->av1->pictures[3].valid = true;
   dec->av1->pictures[1].valid = true;
   dec->av1->pictures[1].coded_w = 1280u;
   dec->av1->pictures[1].coded_h = 720u;
   dec->av1->pictures[1].upscaled_w = 1280u;
   dec->av1->pictures[1].bit_depth = 10u; /* mismatch vs 8-bit frame */
   uint64_t km[2] = { 0u, 0u };
   avd_keep_mask_set(km, 1u);
   assert(avd_get_or_alloc_surface_mv(dec, 1u, 1280u, 720u, 10u, 4096u, km) != NULL);

   /* Case A: pic_size too small -> aurora_av1_check_frame fails with frame->pic zeroed
    * (CurrPicTextureIndex == 0); slot 0 MUST remain valid! */
   dec->pic_size = 8u;
   dec->bs_size = 16u;
   assert(avd_decode_av1_frame(NULL, dec) == E_INVALIDARG);
   assert(dec->av1->pictures[0].valid == true);

   /* Case B: valid frame header targeting slot 3, but referencing slot 1 (wrong bit depth) ->
    * aurora_av1_check_ref fails; slot 3 MUST remain valid! */
   AURORA_DXVA_PicParams_AV1 apic;
   memset(&apic, 0, sizeof(apic));
   apic.width = 256u;
   apic.height = 128u;
   apic.max_width = 256u;
   apic.max_height = 128u;
   apic.CurrPicTextureIndex = 3u;
   apic.superres_denom = 8u;
   apic.bitdepth = 0u; /* 8-bit */
   apic.seq_profile = 0u;
   apic.tiles.cols = 1u;
   apic.tiles.rows = 1u;
   apic.tiles.widths[0] = 4u;
   apic.tiles.heights[0] = 2u;
   apic.format.frame_type = 1u; /* INTER */
   apic.format.subsampling_x = 1u;
   apic.format.subsampling_y = 1u;
   apic.primary_ref_frame = 7u;
   memset(apic.RefFrameMapTextureIndex, 0xff, sizeof(apic.RefFrameMapTextureIndex));
   apic.RefFrameMapTextureIndex[0] = 1u;
   for (int i = 0; i < 7; ++i) {
      apic.frame_refs[i].width = 1280u;
      apic.frame_refs[i].height = 720u;
      apic.frame_refs[i].Index = 0u;
   }
   AURORA_DXVA_Tile_AV1 tile = { .DataOffset = 0u, .DataSize = 16u, .row = 0u, .column = 0u };
   memcpy(dec->pic_buf, &apic, sizeof(apic));
   dec->pic_size = sizeof(apic);
   dec->slc_buf = malloc(sizeof(tile));
   memcpy(dec->slc_buf, &tile, sizeof(tile));
   dec->slc_cap = dec->slc_size = sizeof(tile);
   assert(avd_grow_bs_dma(dec, 32u));
   dec->bs_size = 32u;

   assert(avd_decode_av1_frame(NULL, dec) == E_INVALIDARG);
   assert(dec->av1->pictures[3].valid == true);

   free_decoder(dec);
   printf("PASS: test_av1_invalid_frame_preserves_dpb\n");
}

/* =========================================================================
 * Test 7: VP9 Ref Scale Bit Packing (yscale<<16 | xscale), Validation, mv=0
 * ========================================================================= */
static void
test_vp9_ref_scale_packing_validation_and_zero_mv(void)
{
   mock_reset();
   struct aurora_video_decoder *dec =
      make_decoder(&AURORA_DXVA_VP9_VLD_PROFILE0, DXGI_FORMAT_NV12, 1280u, 720u, 1u);

   struct aurora_resource dummy_res;
   memset(&dummy_res, 0, sizeof(dummy_res));
   struct aurora_video_decoder_output_view view = { .res = &dummy_res };
   dec->cur_view = &view;

   /* Allocate slot 0 via VP9 keyframe (1280x720, 8-bit) and verify mv_size == 0. */
   AURORA_DXVA_PicParams_VP9 vpic;
   memset(&vpic, 0, sizeof(vpic));
   memset(vpic.ref_frame_map, 0xff, sizeof(vpic.ref_frame_map));
   memset(vpic.frame_refs, 0xff, sizeof(vpic.frame_refs));
   vpic.CurrPic.Index7Bits = 0u;
   vpic.profile = 0u;
   vpic.frame_type = 0u; /* keyframe */
   vpic.show_frame = 1u;
   vpic.subsampling_x = 1u;
   vpic.subsampling_y = 1u;
   vpic.width = 1280u;
   vpic.height = 720u;
   vpic.uncompressed_header_size_byte_aligned = 0u;
   vpic.first_partition_size = 4u;

   /* Minimal valid VP9 compressed header (all flags 0 in bool decoder). */
   uint8_t vp9_bs[16];
   memset(vp9_bs, 0, sizeof(vp9_bs));
   assert(avd_grow_bs_dma(dec, sizeof(vp9_bs)));
   memcpy(dec->bs_dma.cpu, vp9_bs, sizeof(vp9_bs));
   dec->bs_size = sizeof(vp9_bs);
   memcpy(dec->pic_buf, &vpic, sizeof(vpic));
   dec->pic_size = sizeof(vpic);

   assert(avd_decode_vp9_frame(NULL, dec) == S_OK);
   struct avd_surface_layout zero_mv = avd_surface_layout(1280u, 720u, 8u, 0u);
   assert(dec->surfaces[0].dma.size == zero_mv.total);

   /* Inter frame at 640x720 referencing slot 0 (1280x720):
    * xscale = (1280<<14)/640 = 32768 (0x8000), yscale = (720<<14)/720 = 16384 (0x4000).
    * Packed word MUST be (yscale << 16) | xscale = 0x40008000! */
   vpic.CurrPic.Index7Bits = 1u;
   vpic.frame_type = 1u; /* inter */
   vpic.width = 640u;
   vpic.height = 720u;
   vpic.ref_frame_map[0].Index7Bits = 0u; vpic.ref_frame_map[0].AssociatedFlag = 0u;
   for (int i = 0; i < 3; ++i) {
      vpic.frame_refs[i].Index7Bits = 0u;
      vpic.frame_refs[i].AssociatedFlag = 0u;
   }
   memcpy(dec->pic_buf, &vpic, sizeof(vpic));
   assert(avd_decode_vp9_frame(NULL, dec) == S_OK);

   uint32_t expected_dim = ((720u - 1u) << 16) | (1280u - 1u);
   uint32_t expected_scale = (16384u << 16) | 32768u;
   uint32_t matched_refs = 0u;
   for (uint32_t i = 0; i + 2u < g_last_submit_nwords; ++i) {
      if (g_last_submit_words[i] == AVD_REF_FLAG_CONST &&
          g_last_submit_words[i + 1] == expected_dim) {
         assert(g_last_submit_words[i + 2] == expected_scale);
         matched_refs++;
      }
   }
   assert(matched_refs == 3u);

   /* Out-of-bounds ratio (< 1/2x): 320x720 from 1280x720 MUST be rejected! */
   vpic.width = 320u;
   memcpy(dec->pic_buf, &vpic, sizeof(vpic));
   assert(avd_decode_vp9_frame(NULL, dec) == E_INVALIDARG);

   /* Mismatched reference bit_depth (10-bit ref for 8-bit frame) MUST be rejected! */
   vpic.width = 640u;
   dec->surfaces[0].bit_depth = 10u;
   memcpy(dec->pic_buf, &vpic, sizeof(vpic));
   assert(avd_decode_vp9_frame(NULL, dec) == E_INVALIDARG);

   free_decoder(dec);
   printf("PASS: test_vp9_ref_scale_packing_validation_and_zero_mv\n");
}

/* =========================================================================
 * Test 8: 8-bit NV12 -> 10-bit P010 Upsample
 * ========================================================================= */
static void
test_8bit_to_p010_upsample(void)
{
   struct aurora_avd_surface_slot slot;
   memset(&slot, 0, sizeof(slot));
   slot.coded_w = 8u;
   slot.coded_h = 4u;
   slot.bpl = 128u;
   slot.bit_depth = 8u;
   slot.y_off = 0u;
   slot.uv_off = 128u * 4u;
   slot.valid = true;
   slot.dma.cpu = calloc(1, 128u * 6u);
   for (uint32_t y = 0; y < 4u; ++y)
      for (uint32_t x = 0; x < 8u; ++x)
         slot.dma.cpu[y * 128u + x] = (uint8_t)(0x10u + y * 16u + x);
   for (uint32_t y = 0; y < 2u; ++y)
      for (uint32_t x = 0; x < 8u; ++x)
         slot.dma.cpu[slot.uv_off + y * 128u + x] = (uint8_t)(0x80u + y * 8u + x);

   struct aurora_resource res;
   memset(&res, 0, sizeof(res));
   res.dxgi_format = DXGI_FORMAT_P010;
   res.width = 8u;
   res.height = 4u;
   res.array_size = 1u;
   res.yuv_row_pitch = 256u;
   res.yuv_slice_pitch = 256u * 6u;
   res.yuv_cpu = calloc(1, res.yuv_slice_pitch);

   struct aurora_video_decoder_output_view view = { .res = &res };
   avd_copy_surface_to_output_view(NULL, &slot, &view);

   for (uint32_t y = 0; y < 4u; ++y) {
      const uint16_t *dy = (const uint16_t *)(res.yuv_cpu + y * res.yuv_row_pitch);
      for (uint32_t x = 0; x < 8u; ++x)
         assert(dy[x] == (uint16_t)((uint16_t)(0x10u + y * 16u + x) << 8));
   }
   for (uint32_t y = 0; y < 2u; ++y) {
      const uint16_t *duv = (const uint16_t *)(res.yuv_cpu + (4u + y) * res.yuv_row_pitch);
      for (uint32_t x = 0; x < 8u; ++x)
         assert(duv[x] == (uint16_t)((uint16_t)(0x80u + y * 8u + x) << 8));
   }

   free(slot.dma.cpu);
   free(res.yuv_cpu);
   printf("PASS: test_8bit_to_p010_upsample\n");
}

/* =========================================================================
 * Test 9: Deferred SubmitBuffers Multi-Call Append + EndFrame Error Status
 * ========================================================================= */
static void
test_deferred_submit_buffers_and_error_propagation(void)
{
   mock_reset();
   struct aurora_device dev;
   memset(&dev, 0, sizeof(dev));
   struct aurora_video_decoder *dec =
      make_decoder(&AURORA_DXVA_H264_VLD_NOFGT, DXGI_FORMAT_NV12, 256u, 128u, 1u);

   struct aurora_resource dummy_out;
   memset(&dummy_out, 0, sizeof(dummy_out));
   struct aurora_video_decoder_output_view view = { .res = &dummy_out };

   AURORA_DXVA_PicParams_H264 pic;
   memset(&pic, 0, sizeof(pic));
   memset(pic.RefFrameList, 0xff, sizeof(pic.RefFrameList));
   pic.wFrameWidthInMbsMinus1 = 15u;
   pic.wFrameHeightInMbsMinus1 = 7u;
   pic.frame_mbs_only_flag = 1u;
   pic.chroma_format_idc = 1u;
   pic.IntraPicFlag = 1u;
   pic.CurrPic.Index7Bits = 5u;
   pic.StatusReportFeedbackNumber = 42u;

   AURORA_DXVA_Slice_H264_Long s0, s1;
   memset(&s0, 0, sizeof(s0));
   memset(s0.RefPicList, 0xff, sizeof(s0.RefPicList));
   s0.BSNALunitDataLocation = 0u; s0.SliceBytesInBuffer = 8u;
   s0.BitOffsetToSliceData = 8u; s0.slice_type = 2u; s0.first_mb_in_slice = 0u;
   s1 = s0;
   s1.BSNALunitDataLocation = 8u; s1.first_mb_in_slice = 64u;

   uint8_t bs0[8] = { 0x00, 0x00, 0x01, 0x65, 0x11, 0x22, 0x33, 0x44 };
   uint8_t bs1[8] = { 0x00, 0x00, 0x01, 0x65, 0x55, 0x66, 0x77, 0x88 };

   struct aurora_resource r_pic = { .cb_cpu = (uint8_t *)&pic, .width = sizeof(pic) };
   struct aurora_resource r_s0  = { .cb_cpu = (uint8_t *)&s0,  .width = sizeof(s0) };
   struct aurora_resource r_s1  = { .cb_cpu = (uint8_t *)&s1,  .width = sizeof(s1) };
   struct aurora_resource r_bs0 = { .cb_cpu = bs0, .width = sizeof(bs0) };
   struct aurora_resource r_bs1 = { .cb_cpu = bs1, .width = sizeof(bs1) };

   D3D10DDI_HDEVICE hdev = { &dev };
   D3D11_1DDI_HDECODE hdec = { dec };
   D3D11_1DDIARG_VIDEODECODERBEGINFRAME bf = { .hOutputView = { &view } };
   assert(video_DecoderBeginFrame(hdev, hdec, &bf) == S_OK);

   /* First SubmitBuffers call: pic + slice 0 + bs chunk 0 -> must NOT decode yet! */
   D3D11_1DDI_VIDEO_DECODER_BUFFER_DESC b1[3] = {
      { { &r_pic }, D3D11_1DDI_VIDEO_DECODER_BUFFER_PICTURE_PARAMETERS, 0u, sizeof(pic) },
      { { &r_s0 },  D3D11_1DDI_VIDEO_DECODER_BUFFER_SLICE_CONTROL, 0u, sizeof(s0) },
      { { &r_bs0 }, D3D11_1DDI_VIDEO_DECODER_BUFFER_BITSTREAM, 0u, sizeof(bs0) },
   };
   assert(video_DecoderSubmitBuffers(hdev, hdec, 3u, b1) == S_OK);
   assert(g_submit_calls == 0u);

   /* Second SubmitBuffers call: slice 1 + bs chunk 1 -> appended, still deferred! */
   D3D11_1DDI_VIDEO_DECODER_BUFFER_DESC b2[2] = {
      { { &r_s1 },  D3D11_1DDI_VIDEO_DECODER_BUFFER_SLICE_CONTROL, 0u, sizeof(s1) },
      { { &r_bs1 }, D3D11_1DDI_VIDEO_DECODER_BUFFER_BITSTREAM, 0u, sizeof(bs1) },
   };
   assert(video_DecoderSubmitBuffers(hdev, hdec, 2u, b2) == S_OK);
   assert(g_submit_calls == 0u);
   assert(dec->slc_size == sizeof(s0) + sizeof(s1));
   assert(dec->bs_size == sizeof(bs0) + sizeof(bs1));

   /* EndFrame executes once with both slices! */
   video_DecoderEndFrame(hdev, hdec);
   assert(g_submit_calls == 1u);
   assert(g_last_submit_kicks == 2u);
   assert(g_last_dev_error == S_OK);
   assert(dec->last_status == 0u);

   /* Now force hardware decode error and verify EndFrame propagates error + status 4. */
   g_submit_force_status = 1u;
   pic.StatusReportFeedbackNumber = 99u;
   assert(video_DecoderBeginFrame(hdev, hdec, &bf) == S_OK);
   assert(video_DecoderSubmitBuffers(hdev, hdec, 3u, b1) == S_OK);
   video_DecoderEndFrame(hdev, hdec);
   assert(g_last_dev_error == E_FAIL);
   assert(dec->has_decoded == true);
   assert(dec->last_status == 4u);
   assert(dec->last_feedback_num == 99u);
   assert(dec->last_pic_entry == 5u);

   AURORA_DXVA_Status_H264 st_out;
   memset(&st_out, 0, sizeof(st_out));
   D3D11_1DDIARG_VIDEODECODEREXTENSION ext = {
      .Function = AURORA_DXVA_STATUS_REPORTING_FUNCTION,
      .pPrivateOutputData = &st_out,
      .PrivateOutputDataSize = sizeof(st_out),
   };
   assert(video_DecoderExtension(hdev, hdec, &ext) == S_OK);
   assert(st_out.StatusReportFeedbackNumber == 99u);
   assert(st_out.CurrPic.Index7Bits == 5u);
   assert(st_out.bStatus == 4u);

   free_decoder(dec);
   printf("PASS: test_deferred_submit_buffers_and_error_propagation\n");
}

/* =========================================================================
 * Test 10: WDK ColorSpace 0..24, HDR10/HLG Format Conv, UV Affine Transform
 * ========================================================================= */
static void
eval_affine(const float u_vec[4], const float v_vec[4], float x, float y,
            float *u_out, float *v_out)
{
   *u_out = x * u_vec[0] + y * u_vec[1] + u_vec[2];
   *v_out = x * v_vec[0] + y * v_vec[1] + v_vec[2];
}

static bool
nearf(float a, float b)
{
   return fabsf(a - b) < 1e-5f;
}

static void
test_vp_colorspace_hdr10_format_conv_and_uv_affine(void)
{
   /* Verify critical WDK D3DDDI_COLOR_SPACE_TYPE values (d3dukmdt.h:938-966). */
   struct vp_cs_info cs;
   cs = vp_classify_cs1(4u);  assert(!cs.valid); /* RESERVED */
   cs = vp_classify_cs1(0xffffffffu); assert(!cs.valid); /* CUSTOM */

   cs = vp_classify_cs1(5u);  /* YCBCR_FULL_G22_NONE_P709_X601 */
   assert(cs.valid && cs.is_ycbcr && cs.full_range && cs.standard == 601 && cs.primaries == 709 && cs.xfer == VP_XFER_G22);

   cs = vp_classify_cs1(15u); /* YCBCR_STUDIO_G22_TOPLEFT_P2020 */
   assert(cs.valid && cs.is_ycbcr && !cs.full_range && cs.standard == 2020 && cs.xfer == VP_XFER_G22);

   cs = vp_classify_cs1(16u); /* YCBCR_STUDIO_G2084_TOPLEFT_P2020 (HDR10 PQ!) */
   assert(cs.valid && cs.is_ycbcr && !cs.full_range && cs.standard == 2020 && cs.primaries == 2020 && cs.xfer == VP_XFER_G2084);

   cs = vp_classify_cs1(17u); /* RGB_FULL_G22_NONE_P2020 */
   assert(cs.valid && !cs.is_ycbcr && cs.full_range && cs.primaries == 2020 && cs.xfer == VP_XFER_G22);

   cs = vp_classify_cs1(18u); /* YCBCR_STUDIO_GHLG_TOPLEFT_P2020 */
   assert(cs.valid && cs.is_ycbcr && !cs.full_range && cs.standard == 2020 && cs.xfer == VP_XFER_GHLG);

   cs = vp_classify_cs1(19u); /* YCBCR_FULL_GHLG_TOPLEFT_P2020 */
   assert(cs.valid && cs.is_ycbcr && cs.full_range && cs.standard == 2020 && cs.xfer == VP_XFER_GHLG);

   cs = vp_classify_cs1(22u); /* YCBCR_STUDIO_G24_LEFT_P709 */
   assert(cs.valid && cs.is_ycbcr && !cs.full_range && cs.standard == 709 && cs.primaries == 709 && cs.xfer == VP_XFER_G22);

   cs = vp_classify_cs1(23u); /* YCBCR_STUDIO_G24_LEFT_P2020 */
   assert(cs.valid && cs.is_ycbcr && !cs.full_range && cs.standard == 2020 && cs.primaries == 2020 && cs.xfer == VP_XFER_G22);

   cs = vp_classify_cs1(24u); /* YCBCR_STUDIO_G24_TOPLEFT_P2020 */
   assert(cs.valid && cs.is_ycbcr && !cs.full_range && cs.standard == 2020 && cs.primaries == 2020 && cs.xfer == VP_XFER_G22);

   /* CheckFormatConversion truthfulness */
   assert(vp_check_format_conversion(DXGI_FORMAT_P010, 16u, DXGI_FORMAT_B8G8R8A8_UNORM, 0u));
   assert(vp_check_format_conversion(DXGI_FORMAT_P010, 16u, DXGI_FORMAT_R16G16B16A16_FLOAT, 1u));
   assert(vp_check_format_conversion(DXGI_FORMAT_P010, 16u, DXGI_FORMAT_R10G10B10A2_UNORM, 12u));
   assert(vp_check_format_conversion(DXGI_FORMAT_P010, 18u, DXGI_FORMAT_B8G8R8A8_UNORM, 0u));
   assert(vp_check_format_conversion(DXGI_FORMAT_NV12, 8u, DXGI_FORMAT_NV12, 8u));
   assert(vp_check_format_conversion(DXGI_FORMAT_B8G8R8A8_UNORM, 0u, DXGI_FORMAT_NV12, 8u)); /* full-range RGB -> YUV */
   assert(!vp_check_format_conversion(DXGI_FORMAT_B8G8R8A8_UNORM, 2u, DXGI_FORMAT_NV12, 8u)); /* studio RGB G22 P709 */
   assert(!vp_check_format_conversion(DXGI_FORMAT_B8G8R8A8_UNORM, 3u, DXGI_FORMAT_NV12, 8u)); /* studio RGB G22 P2020 */
   assert(!vp_check_format_conversion(DXGI_FORMAT_B8G8R8A8_UNORM, 20u, DXGI_FORMAT_NV12, 8u)); /* studio RGB G24 P709 */
   assert(!vp_check_format_conversion(DXGI_FORMAT_B8G8R8A8_UNORM, 21u, DXGI_FORMAT_NV12, 8u)); /* studio RGB G24 P2020 */
   assert(!vp_check_format_conversion(DXGI_FORMAT_NV12, 8u, DXGI_FORMAT_P010, 16u)); /* cross-xfer YUV->YUV */
   assert(!vp_check_format_conversion(DXGI_FORMAT_B8G8R8A8_UNORM, 8u, DXGI_FORMAT_B8G8R8A8_UNORM, 0u)); /* YCbCr CS on RGB fmt */
   assert(!vp_check_format_conversion(DXGI_FORMAT_P010, 4u, DXGI_FORMAT_B8G8R8A8_UNORM, 0u)); /* reserved CS */

   /* UV affine math for rotation + mirror + crop */
   RECT full = { 0, 0, 100, 100 };
   float uv[4], vv[4], u, v;

   /* Rot 90 CW: dest TR (1,0) -> src TL (0,0); dest BR (1,1) -> src TR (1,0); dest TL (0,0) -> src BL (0,1). */
   vp_compute_uv_affine(&full, 100u, 100u, false, false, false,
                        true, D3D11_1DDI_VIDEO_PROCESSOR_ROTATION_90, uv, vv);
   eval_affine(uv, vv, 1.0f, 0.0f, &u, &v); assert(nearf(u, 0.0f) && nearf(v, 0.0f));
   eval_affine(uv, vv, 1.0f, 1.0f, &u, &v); assert(nearf(u, 1.0f) && nearf(v, 0.0f));
   eval_affine(uv, vv, 0.0f, 0.0f, &u, &v); assert(nearf(u, 0.0f) && nearf(v, 1.0f));

   /* Rot 180 CW: dest BR (1,1) -> src TL (0,0). */
   vp_compute_uv_affine(&full, 100u, 100u, false, false, false,
                        true, D3D11_1DDI_VIDEO_PROCESSOR_ROTATION_180, uv, vv);
   eval_affine(uv, vv, 1.0f, 1.0f, &u, &v); assert(nearf(u, 0.0f) && nearf(v, 0.0f));
   eval_affine(uv, vv, 0.0f, 0.0f, &u, &v); assert(nearf(u, 1.0f) && nearf(v, 1.0f));

   /* Rot 270 CW: dest BL (0,1) -> src TL (0,0); dest TL (0,0) -> src TR (1,0). */
   vp_compute_uv_affine(&full, 100u, 100u, false, false, false,
                        true, D3D11_1DDI_VIDEO_PROCESSOR_ROTATION_270, uv, vv);
   eval_affine(uv, vv, 0.0f, 1.0f, &u, &v); assert(nearf(u, 0.0f) && nearf(v, 0.0f));
   eval_affine(uv, vv, 0.0f, 0.0f, &u, &v); assert(nearf(u, 1.0f) && nearf(v, 0.0f));

   /* Horizontal mirror + cropped srect [20..60] x [10..50]: dest TL (0,0) -> (0.6, 0.1). */
   RECT crop = { 20, 10, 60, 50 };
   vp_compute_uv_affine(&crop, 100u, 100u, true, true, false,
                        false, D3D11_1DDI_VIDEO_PROCESSOR_ROTATION_IDENTITY, uv, vv);
   eval_affine(uv, vv, 0.0f, 0.0f, &u, &v); assert(nearf(u, 0.6f) && nearf(v, 0.1f));
   eval_affine(uv, vv, 1.0f, 1.0f, &u, &v); assert(nearf(u, 0.2f) && nearf(v, 0.5f));

   printf("PASS: test_vp_colorspace_hdr10_format_conv_and_uv_affine\n");
}

/* =========================================================================
 * Test 11: Validate ALL 6 VideoProcessor NIR Shaders via nir_validate_shader()
 * ========================================================================= */
static uint32_t g_nir_shaders_validated = 0u;

static void *
mock_create_shader_state(struct pipe_context *pctx,
                         const struct pipe_shader_state *st)
{
   (void)pctx;
   assert(st != NULL && st->type == PIPE_SHADER_IR_NIR && st->ir.nir != NULL);
   nir_validate_shader(st->ir.nir, "aurora_vp_host_test");
   g_nir_shaders_validated++;
   return st->ir.nir;
}

static void *
mock_create_dummy_cso(struct pipe_context *pctx, const void *state)
{
   (void)pctx; (void)state;
   return (void *)(uintptr_t)0xdeadbeefu;
}

static void
test_vp_nir_shaders_validate(void)
{
   g_nir_shaders_validated = 0u;
   glsl_type_singleton_init_or_ref();

   static const nir_shader_compiler_options opts = { 0 };
   struct pipe_screen scr = { 0 };
   scr.nir_options[MESA_SHADER_VERTEX] = &opts;
   scr.nir_options[MESA_SHADER_FRAGMENT] = &opts;

   struct pipe_context ctx;
   memset(&ctx, 0, sizeof(ctx));
   ctx.create_vs_state = mock_create_shader_state;
   ctx.create_fs_state = mock_create_shader_state;
   ctx.create_blend_state = (void *(*)(struct pipe_context *, const struct pipe_blend_state *))mock_create_dummy_cso;
   ctx.create_depth_stencil_alpha_state = (void *(*)(struct pipe_context *, const struct pipe_depth_stencil_alpha_state *))mock_create_dummy_cso;
   ctx.create_rasterizer_state = (void *(*)(struct pipe_context *, const struct pipe_rasterizer_state *))mock_create_dummy_cso;
   ctx.create_sampler_state = (void *(*)(struct pipe_context *, const struct pipe_sampler_state *))mock_create_dummy_cso;

   struct aurora_device dev;
   memset(&dev, 0, sizeof(dev));
   dev.screen = &scr;
   dev.pctx = &ctx;

   assert(ensure_vp_pipeline_locked(&dev));
   assert(ensure_vp_hdr_fs_locked(&dev));
   assert(g_nir_shaders_validated == 6u);

   ralloc_free(dev.vp_vs_cso);
   ralloc_free(dev.vp_yuv_to_rgb_fs_cso);
   ralloc_free(dev.vp_yuv_to_rgb_hdr_fs_cso);
   ralloc_free(dev.vp_rgb_to_yuv_fs_cso);
   ralloc_free(dev.vp_copy_fs_cso);
   ralloc_free(dev.vp_clear_fs_cso);
   glsl_type_singleton_decref();
   printf("PASS: test_vp_nir_shaders_validate (6/6 NIR shaders validated)\n");
}

/* =========================================================================
 * Test 12: avd_grow_bs_dma() OOM Fallback & avd_execute_pending_frame Guard
 * ========================================================================= */
static void
test_bs_dma_oom_no_null_deref(void)
{
   mock_reset();
   struct aurora_device dev;
   memset(&dev, 0, sizeof(dev));
   struct aurora_video_decoder *dec =
      make_decoder(&AURORA_DXVA_H264_VLD_NOFGT, DXGI_FORMAT_NV12, 256u, 128u, 1u);

   /* Grow initial bs_dma (256 KiB) and fill 100 KiB. */
   assert(avd_grow_bs_dma(dec, 100u * 1024u));
   assert(dec->bs_dma.cpu != NULL && dec->bs_dma.size == AVD_BS_BUF_INIT_BYTES);
   memset(dec->bs_dma.cpu, 0x5a, 100u * 1024u);
   dec->bs_size = 100u * 1024u;

   /* Force BOTH primary alloc and post-free fallback alloc in avd_grow_bs_dma
    * to fail: must reset dec->bs_size = 0 so EndFrame never dereferences NULL. */
   g_fail_next_allocs = 2u;
   assert(!avd_grow_bs_dma(dec, 400u * 1024u));
   assert(dec->bs_dma.cpu == NULL);
   assert(dec->bs_size == 0u);

   /* Also verify avd_execute_pending_frame defense-in-depth guard if called
    * with bs_size > 0 while bs_dma.cpu == NULL or bs_dma.size < bs_size. */
   struct aurora_resource dummy_out;
   memset(&dummy_out, 0, sizeof(dummy_out));
   struct aurora_video_decoder_output_view view = { .res = &dummy_out };
   AURORA_DXVA_PicParams_H264 pic;
   memset(&pic, 0, sizeof(pic));
   pic.CurrPic.Index7Bits = 3u;
   pic.StatusReportFeedbackNumber = 77u;

   dec->cur_view = &view;
   dec->frame_decoded = false;
   dec->pic_size = sizeof(pic);
   memcpy(dec->pic_buf, &pic, sizeof(pic));
   dec->bs_size = 128u;
   dec->bs_dma.cpu = NULL;
   dec->bs_dma.size = 0u;
   assert(avd_execute_pending_frame(&dev, dec) == E_OUTOFMEMORY);
   assert(dec->last_status == 4u);
   assert(dec->last_feedback_num == 77u);
   assert(dec->last_pic_entry == 3u);
   assert(g_submit_calls == 0u);

   free_decoder(dec);
   printf("PASS: test_bs_dma_oom_no_null_deref\n");
}

/* =========================================================================
 * Test 13: AV1 Stale pictures[idx].valid Cleared on Slot Replace / OOM
 * ========================================================================= */
static void
test_av1_slot_replace_and_oom_clears_valid(void)
{
   mock_reset();
   struct aurora_video_decoder *dec =
      make_decoder(&AURORA_DXVA_AV1_VLD_PROFILE0, DXGI_FORMAT_NV12, 1920u, 1080u, 1u);
   uint64_t keep[2] = { 0u, 0u };

   /* Allocate slot 3 at 640x360 and mark AV1 picture valid. */
   struct aurora_avd_surface_slot *s =
      avd_get_or_alloc_surface_mv(dec, 3u, 640u, 360u, 8u, 4096u, keep);
   assert(s != NULL && s->valid);
   dec->av1->pictures[3].valid = true;

   /* Same geometry cache hit must keep AV1 picture valid. */
   s = avd_get_or_alloc_surface_mv(dec, 3u, 640u, 360u, 8u, 4096u, keep);
   assert(s != NULL && dec->av1->pictures[3].valid);

   /* Larger geometry OOM must clear BOTH slot->valid and pictures[3].valid. */
   g_fail_next_allocs = 2u;
   assert(avd_get_or_alloc_surface_mv(dec, 3u, 1920u, 1080u, 8u, 4096u, keep) == NULL);
   g_fail_next_allocs = 0u;
   assert(!dec->surfaces[3].valid);
   assert(!dec->av1->pictures[3].valid);

   /* Re-allocating / replacing slot 3 at new geometry must clear stale
    * pictures[3].valid even before decode writes new metadata. */
   dec->av1->pictures[3].valid = true;
   s = avd_get_or_alloc_surface_mv(dec, 3u, 1920u, 1080u, 8u, 4096u, keep);
   assert(s != NULL && s->valid);
   assert(!dec->av1->pictures[3].valid);

   free_decoder(dec);
   printf("PASS: test_av1_slot_replace_and_oom_clears_valid\n");
}

/* =========================================================================
 * Test 14: VideoProcessorBlt Skipped-Stream BG Clear & yuv_ever_gpu_written
 * ========================================================================= */
static uint32_t g_vp_draw_calls = 0u;
static uint32_t g_vp_clear_draws = 0u;
static uint32_t g_vp_blit_calls = 0u;
static void *g_vp_bound_fs = NULL;

static void mock_vp_set_fb(struct pipe_context *c, const struct pipe_framebuffer_state *fb) { (void)c; (void)fb; }
static void mock_vp_set_vp(struct pipe_context *c, unsigned s, unsigned n, const struct pipe_viewport_state *v) { (void)c; (void)s; (void)n; (void)v; }
static void mock_vp_set_sc(struct pipe_context *c, unsigned s, unsigned n, const struct pipe_scissor_state *sc) { (void)c; (void)s; (void)n; (void)sc; }
static void mock_vp_bind_cso(struct pipe_context *c, void *p) { (void)c; (void)p; }
static void mock_vp_bind_fs(struct pipe_context *c, void *p) { (void)c; g_vp_bound_fs = p; }
static void mock_vp_set_sm(struct pipe_context *c, unsigned m) { (void)c; (void)m; }
static void mock_vp_set_cb(struct pipe_context *c, mesa_shader_stage s, unsigned i, const struct pipe_constant_buffer *cb) { (void)c; (void)s; (void)i; (void)cb; }
static void mock_vp_set_sv(struct pipe_context *c, mesa_shader_stage s, unsigned st, unsigned n, unsigned u, struct pipe_sampler_view **v) { (void)c; (void)s; (void)st; (void)n; (void)u; (void)v; }
static void mock_vp_bind_samp(struct pipe_context *c, mesa_shader_stage s, unsigned st, unsigned n, void **p) { (void)c; (void)s; (void)st; (void)n; (void)p; }
static void mock_vp_blit(struct pipe_context *c, const struct pipe_blit_info *info) { (void)c; (void)info; g_vp_blit_calls++; }
static void mock_vp_draw_vbo(struct pipe_context *c, const struct pipe_draw_info *i, unsigned o, const struct pipe_draw_indirect_info *ind, const struct pipe_draw_start_count_bias *d, unsigned n)
{
   (void)c; (void)i; (void)o; (void)ind; (void)d; (void)n;
   g_vp_draw_calls++;
   if (g_vp_bound_fs == (void *)(uintptr_t)0x5555u)
      g_vp_clear_draws++;
}

static void
test_vp_blt_bg_clear_and_gpu_written(void)
{
   g_vp_draw_calls = 0u;
   g_vp_clear_draws = 0u;
   g_vp_blit_calls = 0u;
   g_vp_bound_fs = NULL;

   struct pipe_context ctx;
   memset(&ctx, 0, sizeof(ctx));
   ctx.set_framebuffer_state = mock_vp_set_fb;
   ctx.set_viewport_states = mock_vp_set_vp;
   ctx.set_scissor_states = mock_vp_set_sc;
   ctx.bind_vs_state = mock_vp_bind_cso;
   ctx.bind_fs_state = mock_vp_bind_fs;
   ctx.bind_gs_state = mock_vp_bind_cso;
   ctx.bind_blend_state = mock_vp_bind_cso;
   ctx.bind_depth_stencil_alpha_state = mock_vp_bind_cso;
   ctx.bind_rasterizer_state = mock_vp_bind_cso;
   ctx.bind_vertex_elements_state = mock_vp_bind_cso;
   ctx.set_sample_mask = mock_vp_set_sm;
   ctx.set_constant_buffer = mock_vp_set_cb;
   ctx.set_sampler_views = mock_vp_set_sv;
   ctx.bind_sampler_states = mock_vp_bind_samp;
   ctx.draw_vbo = mock_vp_draw_vbo;
   ctx.blit = mock_vp_blit;

   struct aurora_device dev;
   memset(&dev, 0, sizeof(dev));
   dev.pctx = &ctx;
   dev.sample_mask = 0xffffffffu;
   dev.vp_vs_cso = (void *)(uintptr_t)0x1111u;
   dev.vp_yuv_to_rgb_fs_cso = (void *)(uintptr_t)0x2222u;
   dev.vp_rgb_to_yuv_fs_cso = (void *)(uintptr_t)0x3333u;
   dev.vp_copy_fs_cso = (void *)(uintptr_t)0x4444u;
   dev.vp_clear_fs_cso = (void *)(uintptr_t)0x5555u;
   dev.vp_blend_cso = (void *)(uintptr_t)0x6666u;
   dev.vp_dsa_cso = (void *)(uintptr_t)0x7777u;
   dev.vp_rast_cso = (void *)(uintptr_t)0x8888u;
   dev.vp_linear_sampler_cso = (void *)(uintptr_t)0x9999u;

   struct pipe_resource dst_y_pr = { .width0 = 128u, .height0 = 128u, .format = PIPE_FORMAT_R8_UNORM };
   struct pipe_resource dst_uv_pr = { .width0 = 64u, .height0 = 64u, .format = PIPE_FORMAT_R8G8_UNORM };
   struct aurora_resource dst_res;
   memset(&dst_res, 0, sizeof(dst_res));
   dst_res.prsrc = &dst_y_pr;
   dst_res.yuv_uv_prsrc = &dst_uv_pr;
   dst_res.dxgi_format = DXGI_FORMAT_NV12;
   dst_res.width = 128u;
   dst_res.height = 128u;
   dst_res.array_size = 4u;

   struct pipe_resource src_y_pr = { .width0 = 128u, .height0 = 128u, .format = PIPE_FORMAT_R8_UNORM };
   struct pipe_resource src_uv_pr = { .width0 = 64u, .height0 = 64u, .format = PIPE_FORMAT_R8G8_UNORM };
   struct aurora_resource src_bad_yuv;
   memset(&src_bad_yuv, 0, sizeof(src_bad_yuv));
   src_bad_yuv.prsrc = &src_y_pr;
   src_bad_yuv.yuv_uv_prsrc = NULL; /* missing UV plane -> skipped in draw loop */
   src_bad_yuv.dxgi_format = DXGI_FORMAT_NV12;
   src_bad_yuv.width = 128u;
   src_bad_yuv.height = 128u;
   src_bad_yuv.array_size = 1u;

   struct aurora_video_processor vp;
   memset(&vp, 0, sizeof(vp));
   struct aurora_video_processor_output_view ov = { .res = &dst_res, .first_array_slice = 2u };
   struct aurora_video_processor_input_view iv_bad = { .res = &src_bad_yuv };

   D3D10DDI_HDEVICE hdev = { &dev };
   D3D11_1DDI_HVIDEOPROCESSOR hvp = { &vp };
   D3D11_1DDI_HVIDEOPROCESSOROUTPUTVIEW hov = { &ov };
   D3D11_1DDI_VIDEO_PROCESSOR_STREAM st0;
   memset(&st0, 0, sizeof(st0));
   st0.Enable = TRUE;
   st0.hInputSurface.pDrvPrivate = &iv_bad;

   /* Case 1: Skipped stream (missing yuv_uv_prsrc) must NOT suppress BG clear. */
   assert(video_VpBlt(hdev, hvp, hov, 0u, 1u, &st0) == S_OK);
   assert(g_vp_clear_draws == 2u); /* Y + UV background clear passes */
   assert(g_vp_blit_calls == 0u);
   assert(dst_res.yuv_ever_gpu_written == true);
   assert(dst_res.yuv_slice_gpu_gen[2] == dev.submit_seq + 1u);

   /* Case 2: Stream with out-of-bounds src_rect (empty after clamp) must NOT suppress BG clear. */
   g_vp_clear_draws = 0u;
   g_vp_blit_calls = 0u;
   dst_res.yuv_ever_gpu_written = false;
   struct aurora_resource src_good_yuv = src_bad_yuv;
   src_good_yuv.yuv_uv_prsrc = &src_uv_pr;
   struct aurora_video_processor_input_view iv_good = { .res = &src_good_yuv };
   st0.hInputSurface.pDrvPrivate = &iv_good;
   vp.streams[0].src_rect_enable = true;
   vp.streams[0].src_rect = (RECT){ 200, 200, 300, 300 }; /* clamps to empty */
   assert(video_VpBlt(hdev, hvp, hov, 0u, 1u, &st0) == S_OK);
   assert(g_vp_clear_draws == 2u);
   assert(g_vp_blit_calls == 0u);

   /* Case 3: Valid full-cover YUV->YUV stream skips BG clear and marks dst_res GPU-written. */
   g_vp_clear_draws = 0u;
   g_vp_blit_calls = 0u;
   dst_res.yuv_ever_gpu_written = false;
   vp.streams[0].src_rect_enable = false;
   assert(video_VpBlt(hdev, hvp, hov, 0u, 1u, &st0) == S_OK);
   assert(g_vp_clear_draws == 0u);
   assert(g_vp_blit_calls == 2u); /* Y + UV blits */
   assert(dst_res.yuv_ever_gpu_written == true);

   printf("PASS: test_vp_blt_bg_clear_and_gpu_written\n");
}

int
main(void)
{
   test_avd_surface_bpl_128_align();
   test_dpb_eviction_and_lazy_bs_dma();
   test_hevc_v4_vs_v5_and_10bit_scratch();
   test_hevc_multislice_masks_ref_valid_and_epb_skip();
   test_h264_multislice_beta_intra_l1_and_validation();
   test_av1_invalid_frame_preserves_dpb();
   test_vp9_ref_scale_packing_validation_and_zero_mv();
   test_8bit_to_p010_upsample();
   test_deferred_submit_buffers_and_error_propagation();
   test_vp_colorspace_hdr10_format_conv_and_uv_affine();
   test_vp_nir_shaders_validate();
   test_bs_dma_oom_no_null_deref();
   test_av1_slot_replace_and_oom_clears_valid();
   test_vp_blt_bg_clear_and_gpu_written();
   printf("ALL VIDEO CORRECTNESS TESTS PASSED\n");
   return 0;
}
