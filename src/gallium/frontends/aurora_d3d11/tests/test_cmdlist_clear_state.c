/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * Host test for aurora_CommandListExecute() clear-state semantics and
 * deferred context lifecycle (Build-2 command lists).
 *
 * Compile and run on host (plain and with ASan/UBSan; <build_dir>/src supplies
 * the meson-generated util/format/u_format_gen.h header):
 *   cc -O2 -Wall -Wextra -Wno-unused-parameter -I<build_dir>/src -Isrc \
 *      -Isrc/gallium/include -Isrc/gallium/auxiliary -Iinclude \
 *      -Isrc/gallium/frontends/aurora_d3d11 \
 *      src/gallium/frontends/aurora_d3d11/tests/test_cmdlist_clear_state.c \
 *      -o test_cmdlist_clear_state && ./test_cmdlist_clear_state
 */

#define AURORA_D3D11_HOST_TEST_SHIM 1

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* =========================================================================
 * Minimal Win32 / D3D11 DDI Host Shim (exact types consumed by
 * aurora_d3d11.h and aurora_cmdlist.c)
 * ========================================================================= */
#define APIENTRY
#define FALSE 0
#define TRUE  1

typedef int            BOOL;
typedef int32_t        INT;
typedef uint32_t       UINT;
typedef uint8_t        UINT8;
typedef uint32_t       UINT32;
typedef uint64_t       UINT64;
typedef float          FLOAT;
typedef long           LONG;
typedef uint32_t       DWORD;
typedef int32_t        HRESULT;
typedef size_t         SIZE_T;
typedef void           VOID;
typedef void          *HANDLE;
typedef char          *LPSTR;
typedef uint16_t       WCHAR;
typedef uint32_t       D3DKMT_HANDLE;

#define S_OK                       ((HRESULT)0)
#define E_FAIL                     ((HRESULT)0x80004005u)
#define E_INVALIDARG               ((HRESULT)0x80070057u)
#define E_OUTOFMEMORY              ((HRESULT)0x8007000Eu)
#define DXGI_DDI_ERR_WASSTILLDRAWING ((HRESULT)0x887A000Au)
#define FAILED(hr)                 ((HRESULT)(hr) < 0)

typedef struct { int dummy; } CRITICAL_SECTION;
static inline void EnterCriticalSection(CRITICAL_SECTION *cs) { (void)cs; }
static inline void LeaveCriticalSection(CRITICAL_SECTION *cs) { (void)cs; }

typedef enum {
   DXGI_FORMAT_UNKNOWN = 0,
   DXGI_FORMAT_R32G32B32A32_FLOAT = 2,
   DXGI_FORMAT_R8G8B8A8_UNORM = 28,
   DXGI_FORMAT_R16G16_TYPELESS = 33,
   DXGI_FORMAT_R16G16_UNORM = 35,
   DXGI_FORMAT_R16G16_UINT = 36,
   DXGI_FORMAT_R32_UINT = 42,
   DXGI_FORMAT_R24G8_TYPELESS = 44,
   DXGI_FORMAT_D24_UNORM_S8_UINT = 45,
   DXGI_FORMAT_R24_UNORM_X8_TYPELESS = 46,
   DXGI_FORMAT_X24_TYPELESS_G8_UINT = 47,
   DXGI_FORMAT_R8G8_TYPELESS = 48,
   DXGI_FORMAT_R8G8_UNORM = 49,
   DXGI_FORMAT_R8G8_UINT = 50,
   DXGI_FORMAT_R16_UINT = 57,
   DXGI_FORMAT_A8_UNORM = 65,
   DXGI_FORMAT_NV12 = 103,
   DXGI_FORMAT_P010 = 104,
} DXGI_FORMAT;

typedef enum {
   D3D10DDIRESOURCE_BUFFER = 1,
   D3D10DDIRESOURCE_TEXTURE1D = 2,
   D3D10DDIRESOURCE_TEXTURE2D = 3,
   D3D10DDIRESOURCE_TEXTURE3D = 4,
} D3D10DDIRESOURCE_TYPE;

typedef enum {
   D3D10_DDI_PRIMITIVE_TOPOLOGY_UNDEFINED = 0,
   D3D10_DDI_PRIMITIVE_TOPOLOGY_POINTLIST = 1,
   D3D10_DDI_PRIMITIVE_TOPOLOGY_LINELIST = 2,
   D3D10_DDI_PRIMITIVE_TOPOLOGY_LINESTRIP = 3,
   D3D10_DDI_PRIMITIVE_TOPOLOGY_TRIANGLELIST = 4,
   D3D10_DDI_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP = 5,
   D3D11_DDI_PRIMITIVE_TOPOLOGY_1_CONTROL_POINT_PATCHLIST = 33,
   D3D11_DDI_PRIMITIVE_TOPOLOGY_3_CONTROL_POINT_PATCHLIST = 35,
   D3D11_DDI_PRIMITIVE_TOPOLOGY_32_CONTROL_POINT_PATCHLIST = 64,
} D3D10_DDI_PRIMITIVE_TOPOLOGY;

typedef enum {
   D3D10_DDI_MAP_READ = 1,
   D3D10_DDI_MAP_WRITE = 2,
   D3D10_DDI_MAP_READWRITE = 3,
   D3D10_DDI_MAP_WRITE_DISCARD = 4,
   D3D10_DDI_MAP_WRITE_NOOVERWRITE = 5,
} D3D10_DDI_MAP;

#define D3D11_1DDI_COPY_DISCARD 0x2u

typedef enum { D3D10DDI_QUERY_EVENT = 0, D3D10DDI_QUERY_OCCLUSIONPREDICATE = 2 } D3D10DDI_QUERY;
typedef enum { D3D10DDI_COUNTER_TYPE_UINT32 = 0 } D3D10DDI_COUNTER_TYPE;
typedef enum { D3D11DDI_HT_RESOURCE = 0 } D3D11DDI_HANDLETYPE;
typedef enum { D3DWDDM1_3DDI_MARKER_NONE = 0 } D3DWDDM1_3DDI_MARKER_TYPE;

#define D3D11_0_DDI_INTERFACE_VERSION    0x000B0000u
#define D3D11_1_DDI_INTERFACE_VERSION    0x000B0001u
#define D3DWDDM1_3_DDI_INTERFACE_VERSION 0x000B0002u
#define D3DWDDM2_0_DDI_INTERFACE_VERSION 0x000B0003u
#define D3DWDDM2_1_DDI_INTERFACE_VERSION 0x000B0004u

#define DECL_DRV_HANDLE(name) typedef struct { void *pDrvPrivate; } name
#define DECL_RT_HANDLE(name)  typedef struct { void *handle; } name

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

typedef struct { FLOAT TopLeftX, TopLeftY, Width, Height, MinDepth, MaxDepth; } D3D10_DDI_VIEWPORT;
typedef struct { LONG left, top, right, bottom; } D3D10_DDI_RECT;
typedef struct { UINT left, top, front, right, bottom, back; } D3D10_DDI_BOX;
typedef struct { void *pData; UINT RowPitch; UINT DepthPitch; } D3D10DDI_MAPPED_SUBRESOURCE;
typedef struct { UINT OutputSlot, RegisterIndex, RegisterMask, Stream; } D3D11DDIARG_STREAM_OUTPUT_DECLARATION_ENTRY;
typedef struct { UINT dummy; } D3D11DDIARG_POINTERDATA;
typedef struct { UINT dummy; } D3D11DDI_HANDLESIZE;
typedef struct { UINT dummy; } D3D11DDIARG_CALCPRIVATEDEFERREDCONTEXTSIZE;
typedef struct { D3D10DDI_HDEVICE hDeferredContext; } D3D11DDIARG_CREATECOMMANDLIST;

/* Opaque/unused DDI arg structs referenced only by pointer in aurora_d3d11.h */
typedef struct { int unused; } D3D10DDIARG_CREATEDEVICE;
typedef struct { int unused; } D3D10DDIARG_CREATEELEMENTLAYOUT;
typedef struct { int unused; } D3D10DDIARG_CREATEQUERY;
typedef struct { int unused; } D3D10DDIARG_CREATERENDERTARGETVIEW;
typedef struct { int unused; } D3D10DDIARG_OPENRESOURCE;
typedef struct { int unused; } D3D10DDI_COUNTER_INFO;
typedef struct { int unused; } D3D10_1_DDI_BLEND_DESC;
typedef struct { int unused; } D3D10_DDI_DEPTH_STENCIL_DESC;
typedef struct { int unused; } D3D10_DDI_RASTERIZER_DESC;
typedef struct { int unused; } D3D10_DDI_SAMPLER_DESC;
typedef struct { int unused; } D3D11DDIARG_CREATEDEPTHSTENCILVIEW;
typedef struct { int unused; } D3D11DDIARG_CREATEGEOMETRYSHADERWITHSTREAMOUTPUT;
typedef struct { int unused; } D3D11DDIARG_CREATERESOURCE;
typedef struct { int unused; } D3D11DDIARG_CREATESHADERRESOURCEVIEW;
typedef struct { int unused; } D3D11DDIARG_CREATEUNORDEREDACCESSVIEW;
typedef struct { int unused; } D3D11_1_DDI_BLEND_DESC;
typedef struct { int unused; } D3D11_1_DDI_RASTERIZER_DESC;
typedef struct { int unused; } D3DWDDM1_3DDI_TILED_RESOURCE_COORDINATE;
typedef struct { int unused; } D3DWDDM1_3DDI_TILE_REGION_SIZE;
typedef struct { int unused; } D3DWDDM2_0DDIARG_CREATEQUERY;
typedef struct { int unused; } D3DWDDM2_0DDIARG_CREATERENDERTARGETVIEW;
typedef struct { int unused; } D3DWDDM2_0DDIARG_CREATESHADERRESOURCEVIEW;
typedef struct { int unused; } D3DWDDM2_0DDIARG_CREATEUNORDEREDACCESSVIEW;
typedef struct { int unused; } D3DWDDM2_0DDI_CORELAYER_DEVICECALLBACKS;
typedef struct { int unused; } D3DWDDM2_0DDI_RASTERIZER_DESC;
typedef struct { int unused; } D3DWDDM2_0DDI_SUBRESOURCE_LAYOUT;
typedef struct { int unused; } D3DWDDM2_0DDI_TEXTURE_LAYOUT;
typedef struct { int unused; } D3DDDI_DEVICECALLBACKS;

typedef void (APIENTRY *PFND3DDDI_QUERYADAPTERINFOCB)(void);
typedef void (APIENTRY *PFND3DDDI_CREATECONTEXTVIRTUALCB)(void);
typedef void (APIENTRY *PFND3DWDDM2_0DDI_CREATECONTEXTVIRTUAL_CB)(void);
typedef void (APIENTRY *PFNDDXGIDDI_PRESENTCB)(void);
typedef void (APIENTRY *PFNDDXGIDDI_PRESENT_MULTIPLANE_OVERLAYCB)(void);
typedef void (APIENTRY *PFND3DWDDM2_1DDI_SYNC_TOKEN)(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE, HANDLE);

typedef struct {
   void (APIENTRY *pfnSetErrorCb)(D3D10DDI_HRTCORELAYER, HRESULT);
} D3D11DDI_CORELAYER_DEVICECALLBACKS;

/* Forward declarations for DDI device function tables used by aurora_cmdlist.c */
typedef struct D3D11DDI_DEVICEFUNCS D3D11DDI_DEVICEFUNCS;
typedef struct D3D11_1DDI_DEVICEFUNCS D3D11_1DDI_DEVICEFUNCS;
typedef struct D3DWDDM1_3DDI_DEVICEFUNCS D3DWDDM1_3DDI_DEVICEFUNCS;
typedef struct D3DWDDM2_0DDI_DEVICEFUNCS D3DWDDM2_0DDI_DEVICEFUNCS;
typedef struct D3DWDDM2_1DDI_DEVICEFUNCS D3DWDDM2_1DDI_DEVICEFUNCS;

#define D3D11_COMMON_FUNCS_FIELDS \
   void (APIENTRY *pfnDefaultConstantBufferUpdateSubresourceUP)(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE, UINT, const D3D10_DDI_BOX *, const VOID *, UINT, UINT); \
   void (APIENTRY *pfnVsSetConstantBuffers)(D3D10DDI_HDEVICE, UINT, UINT, const D3D10DDI_HRESOURCE *); \
   void (APIENTRY *pfnPsSetShaderResources)(D3D10DDI_HDEVICE, UINT, UINT, const D3D10DDI_HSHADERRESOURCEVIEW *); \
   void (APIENTRY *pfnPsSetShader)(D3D10DDI_HDEVICE, D3D10DDI_HSHADER); \
   void (APIENTRY *pfnPsSetSamplers)(D3D10DDI_HDEVICE, UINT, UINT, const D3D10DDI_HSAMPLER *); \
   void (APIENTRY *pfnVsSetShader)(D3D10DDI_HDEVICE, D3D10DDI_HSHADER); \
   void (APIENTRY *pfnDrawIndexed)(D3D10DDI_HDEVICE, UINT, UINT, INT); \
   void (APIENTRY *pfnDraw)(D3D10DDI_HDEVICE, UINT, UINT); \
   void (APIENTRY *pfnDynamicIABufferMapNoOverwrite)(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE, UINT, D3D10_DDI_MAP, UINT, D3D10DDI_MAPPED_SUBRESOURCE *); \
   void (APIENTRY *pfnDynamicIABufferUnmap)(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE, UINT); \
   void (APIENTRY *pfnDynamicConstantBufferMapDiscard)(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE, UINT, D3D10_DDI_MAP, UINT, D3D10DDI_MAPPED_SUBRESOURCE *); \
   void (APIENTRY *pfnDynamicIABufferMapDiscard)(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE, UINT, D3D10_DDI_MAP, UINT, D3D10DDI_MAPPED_SUBRESOURCE *); \
   void (APIENTRY *pfnDynamicConstantBufferUnmap)(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE, UINT); \
   void (APIENTRY *pfnPsSetConstantBuffers)(D3D10DDI_HDEVICE, UINT, UINT, const D3D10DDI_HRESOURCE *); \
   void (APIENTRY *pfnIaSetInputLayout)(D3D10DDI_HDEVICE, D3D10DDI_HELEMENTLAYOUT); \
   void (APIENTRY *pfnIaSetVertexBuffers)(D3D10DDI_HDEVICE, UINT, UINT, const D3D10DDI_HRESOURCE *, const UINT *, const UINT *); \
   void (APIENTRY *pfnIaSetIndexBuffer)(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE, DXGI_FORMAT, UINT); \
   void (APIENTRY *pfnDrawIndexedInstanced)(D3D10DDI_HDEVICE, UINT, UINT, UINT, INT, UINT); \
   void (APIENTRY *pfnDrawInstanced)(D3D10DDI_HDEVICE, UINT, UINT, UINT, UINT); \
   void (APIENTRY *pfnDynamicResourceMapDiscard)(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE, UINT, D3D10_DDI_MAP, UINT, D3D10DDI_MAPPED_SUBRESOURCE *); \
   void (APIENTRY *pfnDynamicResourceUnmap)(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE, UINT); \
   void (APIENTRY *pfnGsSetConstantBuffers)(D3D10DDI_HDEVICE, UINT, UINT, const D3D10DDI_HRESOURCE *); \
   void (APIENTRY *pfnGsSetShader)(D3D10DDI_HDEVICE, D3D10DDI_HSHADER); \
   void (APIENTRY *pfnIaSetTopology)(D3D10DDI_HDEVICE, D3D10_DDI_PRIMITIVE_TOPOLOGY); \
   void (APIENTRY *pfnStagingResourceMap)(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE, UINT, D3D10_DDI_MAP, UINT, D3D10DDI_MAPPED_SUBRESOURCE *); \
   void (APIENTRY *pfnStagingResourceUnmap)(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE, UINT); \
   void (APIENTRY *pfnVsSetShaderResources)(D3D10DDI_HDEVICE, UINT, UINT, const D3D10DDI_HSHADERRESOURCEVIEW *); \
   void (APIENTRY *pfnVsSetSamplers)(D3D10DDI_HDEVICE, UINT, UINT, const D3D10DDI_HSAMPLER *); \
   void (APIENTRY *pfnGsSetShaderResources)(D3D10DDI_HDEVICE, UINT, UINT, const D3D10DDI_HSHADERRESOURCEVIEW *); \
   void (APIENTRY *pfnGsSetSamplers)(D3D10DDI_HDEVICE, UINT, UINT, const D3D10DDI_HSAMPLER *); \
   void (APIENTRY *pfnSetRenderTargets)(D3D10DDI_HDEVICE, const D3D10DDI_HRENDERTARGETVIEW *, UINT, UINT, D3D10DDI_HDEPTHSTENCILVIEW, const D3D11DDI_HUNORDEREDACCESSVIEW *, const UINT *, UINT, UINT, UINT, UINT); \
   void (APIENTRY *pfnShaderResourceViewReadAfterWriteHazard)(D3D10DDI_HDEVICE, D3D10DDI_HSHADERRESOURCEVIEW, D3D10DDI_HRESOURCE); \
   void (APIENTRY *pfnResourceReadAfterWriteHazard)(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE); \
   void (APIENTRY *pfnSetBlendState)(D3D10DDI_HDEVICE, D3D10DDI_HBLENDSTATE, const FLOAT[4], UINT); \
   void (APIENTRY *pfnSetDepthStencilState)(D3D10DDI_HDEVICE, D3D10DDI_HDEPTHSTENCILSTATE, UINT); \
   void (APIENTRY *pfnSetRasterizerState)(D3D10DDI_HDEVICE, D3D10DDI_HRASTERIZERSTATE); \
   void (APIENTRY *pfnQueryEnd)(D3D10DDI_HDEVICE, D3D10DDI_HQUERY); \
   void (APIENTRY *pfnQueryBegin)(D3D10DDI_HDEVICE, D3D10DDI_HQUERY); \
   void (APIENTRY *pfnResourceCopyRegion)(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE, UINT, UINT, UINT, UINT, D3D10DDI_HRESOURCE, UINT, const D3D10_DDI_BOX *); \
   void (APIENTRY *pfnResourceUpdateSubresourceUP)(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE, UINT, const D3D10_DDI_BOX *, const VOID *, UINT, UINT); \
   void (APIENTRY *pfnSoSetTargets)(D3D10DDI_HDEVICE, UINT, UINT, const D3D10DDI_HRESOURCE *, const UINT *); \
   void (APIENTRY *pfnDrawAuto)(D3D10DDI_HDEVICE); \
   void (APIENTRY *pfnSetViewports)(D3D10DDI_HDEVICE, UINT, UINT, const D3D10_DDI_VIEWPORT *); \
   void (APIENTRY *pfnSetScissorRects)(D3D10DDI_HDEVICE, UINT, UINT, const D3D10_DDI_RECT *); \
   void (APIENTRY *pfnClearRenderTargetView)(D3D10DDI_HDEVICE, D3D10DDI_HRENDERTARGETVIEW, FLOAT[4]); \
   void (APIENTRY *pfnClearDepthStencilView)(D3D10DDI_HDEVICE, D3D10DDI_HDEPTHSTENCILVIEW, UINT, FLOAT, UINT8); \
   void (APIENTRY *pfnSetPredication)(D3D10DDI_HDEVICE, D3D10DDI_HQUERY, BOOL); \
   void (APIENTRY *pfnQueryGetData)(D3D10DDI_HDEVICE, D3D10DDI_HQUERY, VOID *, UINT, UINT); \
   void (APIENTRY *pfnFlush)(D3D10DDI_HDEVICE); \
   void (APIENTRY *pfnGenMips)(D3D10DDI_HDEVICE, D3D10DDI_HSHADERRESOURCEVIEW); \
   void (APIENTRY *pfnResourceCopy)(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE, D3D10DDI_HRESOURCE); \
   void (APIENTRY *pfnResourceResolveSubresource)(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE, UINT, D3D10DDI_HRESOURCE, UINT, DXGI_FORMAT); \
   void (APIENTRY *pfnResourceMap)(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE, UINT, D3D10_DDI_MAP, UINT, D3D10DDI_MAPPED_SUBRESOURCE *); \
   void (APIENTRY *pfnResourceUnmap)(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE, UINT); \
   BOOL (APIENTRY *pfnResourceIsStagingBusy)(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE); \
   void (APIENTRY *pfnRelocateDeviceFuncs)(D3D10DDI_HDEVICE, D3D11DDI_DEVICEFUNCS *); \
   void (APIENTRY *pfnDestroyDevice)(D3D10DDI_HDEVICE); \
   void (APIENTRY *pfnSetTextFilterSize)(D3D10DDI_HDEVICE, UINT, UINT); \
   void (APIENTRY *pfnResourceConvert)(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE, D3D10DDI_HRESOURCE); \
   void (APIENTRY *pfnResourceConvertRegion)(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE, UINT, UINT, UINT, UINT, D3D10DDI_HRESOURCE, UINT, const D3D10_DDI_BOX *); \
   void (APIENTRY *pfnDrawIndexedInstancedIndirect)(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE, UINT); \
   void (APIENTRY *pfnDrawInstancedIndirect)(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE, UINT); \
   void (APIENTRY *pfnHsSetShaderResources)(D3D10DDI_HDEVICE, UINT, UINT, const D3D10DDI_HSHADERRESOURCEVIEW *); \
   void (APIENTRY *pfnHsSetShader)(D3D10DDI_HDEVICE, D3D10DDI_HSHADER); \
   void (APIENTRY *pfnHsSetSamplers)(D3D10DDI_HDEVICE, UINT, UINT, const D3D10DDI_HSAMPLER *); \
   void (APIENTRY *pfnHsSetConstantBuffers)(D3D10DDI_HDEVICE, UINT, UINT, const D3D10DDI_HRESOURCE *); \
   void (APIENTRY *pfnDsSetShaderResources)(D3D10DDI_HDEVICE, UINT, UINT, const D3D10DDI_HSHADERRESOURCEVIEW *); \
   void (APIENTRY *pfnDsSetShader)(D3D10DDI_HDEVICE, D3D10DDI_HSHADER); \
   void (APIENTRY *pfnDsSetSamplers)(D3D10DDI_HDEVICE, UINT, UINT, const D3D10DDI_HSAMPLER *); \
   void (APIENTRY *pfnDsSetConstantBuffers)(D3D10DDI_HDEVICE, UINT, UINT, const D3D10DDI_HRESOURCE *); \
   void (APIENTRY *pfnAbandonCommandList)(D3D10DDI_HDEVICE); \
   void (APIENTRY *pfnPsSetShaderWithIfaces)(D3D10DDI_HDEVICE, D3D10DDI_HSHADER, UINT, const UINT *, const D3D11DDIARG_POINTERDATA *); \
   void (APIENTRY *pfnVsSetShaderWithIfaces)(D3D10DDI_HDEVICE, D3D10DDI_HSHADER, UINT, const UINT *, const D3D11DDIARG_POINTERDATA *); \
   void (APIENTRY *pfnGsSetShaderWithIfaces)(D3D10DDI_HDEVICE, D3D10DDI_HSHADER, UINT, const UINT *, const D3D11DDIARG_POINTERDATA *); \
   void (APIENTRY *pfnHsSetShaderWithIfaces)(D3D10DDI_HDEVICE, D3D10DDI_HSHADER, UINT, const UINT *, const D3D11DDIARG_POINTERDATA *); \
   void (APIENTRY *pfnDsSetShaderWithIfaces)(D3D10DDI_HDEVICE, D3D10DDI_HSHADER, UINT, const UINT *, const D3D11DDIARG_POINTERDATA *); \
   void (APIENTRY *pfnCsSetShaderWithIfaces)(D3D10DDI_HDEVICE, D3D10DDI_HSHADER, UINT, const UINT *, const D3D11DDIARG_POINTERDATA *); \
   void (APIENTRY *pfnCsSetShader)(D3D10DDI_HDEVICE, D3D10DDI_HSHADER); \
   void (APIENTRY *pfnCsSetShaderResources)(D3D10DDI_HDEVICE, UINT, UINT, const D3D10DDI_HSHADERRESOURCEVIEW *); \
   void (APIENTRY *pfnCsSetSamplers)(D3D10DDI_HDEVICE, UINT, UINT, const D3D10DDI_HSAMPLER *); \
   void (APIENTRY *pfnCsSetConstantBuffers)(D3D10DDI_HDEVICE, UINT, UINT, const D3D10DDI_HRESOURCE *); \
   void (APIENTRY *pfnClearUnorderedAccessViewUint)(D3D10DDI_HDEVICE, D3D11DDI_HUNORDEREDACCESSVIEW, const UINT[4]); \
   void (APIENTRY *pfnClearUnorderedAccessViewFloat)(D3D10DDI_HDEVICE, D3D11DDI_HUNORDEREDACCESSVIEW, const FLOAT[4]); \
   void (APIENTRY *pfnCsSetUnorderedAccessViews)(D3D10DDI_HDEVICE, UINT, UINT, const D3D11DDI_HUNORDEREDACCESSVIEW *, const UINT *); \
   void (APIENTRY *pfnDispatch)(D3D10DDI_HDEVICE, UINT, UINT, UINT); \
   void (APIENTRY *pfnDispatchIndirect)(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE, UINT); \
   void (APIENTRY *pfnSetResourceMinLOD)(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE, FLOAT); \
   void (APIENTRY *pfnCopyStructureCount)(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE, UINT, D3D11DDI_HUNORDEREDACCESSVIEW); \
   void (APIENTRY *pfnRecycleCommandList)(D3D10DDI_HDEVICE, D3D11DDI_HCOMMANDLIST);

struct D3D11DDI_DEVICEFUNCS {
   D3D11_COMMON_FUNCS_FIELDS
};

#define D3D11_1_FUNCS_FIELDS(RELOC_T, FLUSH_DECL) \
   void (APIENTRY *pfnDefaultConstantBufferUpdateSubresourceUP)(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE, UINT, const D3D10_DDI_BOX *, const VOID *, UINT, UINT, UINT); \
   void (APIENTRY *pfnVsSetConstantBuffers)(D3D10DDI_HDEVICE, UINT, UINT, const D3D10DDI_HRESOURCE *, const UINT *, const UINT *); \
   void (APIENTRY *pfnPsSetShaderResources)(D3D10DDI_HDEVICE, UINT, UINT, const D3D10DDI_HSHADERRESOURCEVIEW *); \
   void (APIENTRY *pfnPsSetShader)(D3D10DDI_HDEVICE, D3D10DDI_HSHADER); \
   void (APIENTRY *pfnPsSetSamplers)(D3D10DDI_HDEVICE, UINT, UINT, const D3D10DDI_HSAMPLER *); \
   void (APIENTRY *pfnVsSetShader)(D3D10DDI_HDEVICE, D3D10DDI_HSHADER); \
   void (APIENTRY *pfnDrawIndexed)(D3D10DDI_HDEVICE, UINT, UINT, INT); \
   void (APIENTRY *pfnDraw)(D3D10DDI_HDEVICE, UINT, UINT); \
   void (APIENTRY *pfnDynamicIABufferMapNoOverwrite)(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE, UINT, D3D10_DDI_MAP, UINT, D3D10DDI_MAPPED_SUBRESOURCE *); \
   void (APIENTRY *pfnDynamicIABufferUnmap)(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE, UINT); \
   void (APIENTRY *pfnDynamicConstantBufferMapDiscard)(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE, UINT, D3D10_DDI_MAP, UINT, D3D10DDI_MAPPED_SUBRESOURCE *); \
   void (APIENTRY *pfnDynamicIABufferMapDiscard)(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE, UINT, D3D10_DDI_MAP, UINT, D3D10DDI_MAPPED_SUBRESOURCE *); \
   void (APIENTRY *pfnDynamicConstantBufferUnmap)(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE, UINT); \
   void (APIENTRY *pfnPsSetConstantBuffers)(D3D10DDI_HDEVICE, UINT, UINT, const D3D10DDI_HRESOURCE *, const UINT *, const UINT *); \
   void (APIENTRY *pfnIaSetInputLayout)(D3D10DDI_HDEVICE, D3D10DDI_HELEMENTLAYOUT); \
   void (APIENTRY *pfnIaSetVertexBuffers)(D3D10DDI_HDEVICE, UINT, UINT, const D3D10DDI_HRESOURCE *, const UINT *, const UINT *); \
   void (APIENTRY *pfnIaSetIndexBuffer)(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE, DXGI_FORMAT, UINT); \
   void (APIENTRY *pfnDrawIndexedInstanced)(D3D10DDI_HDEVICE, UINT, UINT, UINT, INT, UINT); \
   void (APIENTRY *pfnDrawInstanced)(D3D10DDI_HDEVICE, UINT, UINT, UINT, UINT); \
   void (APIENTRY *pfnDynamicResourceMapDiscard)(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE, UINT, D3D10_DDI_MAP, UINT, D3D10DDI_MAPPED_SUBRESOURCE *); \
   void (APIENTRY *pfnDynamicResourceUnmap)(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE, UINT); \
   void (APIENTRY *pfnGsSetConstantBuffers)(D3D10DDI_HDEVICE, UINT, UINT, const D3D10DDI_HRESOURCE *, const UINT *, const UINT *); \
   void (APIENTRY *pfnGsSetShader)(D3D10DDI_HDEVICE, D3D10DDI_HSHADER); \
   void (APIENTRY *pfnIaSetTopology)(D3D10DDI_HDEVICE, D3D10_DDI_PRIMITIVE_TOPOLOGY); \
   void (APIENTRY *pfnStagingResourceMap)(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE, UINT, D3D10_DDI_MAP, UINT, D3D10DDI_MAPPED_SUBRESOURCE *); \
   void (APIENTRY *pfnStagingResourceUnmap)(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE, UINT); \
   void (APIENTRY *pfnVsSetShaderResources)(D3D10DDI_HDEVICE, UINT, UINT, const D3D10DDI_HSHADERRESOURCEVIEW *); \
   void (APIENTRY *pfnVsSetSamplers)(D3D10DDI_HDEVICE, UINT, UINT, const D3D10DDI_HSAMPLER *); \
   void (APIENTRY *pfnGsSetShaderResources)(D3D10DDI_HDEVICE, UINT, UINT, const D3D10DDI_HSHADERRESOURCEVIEW *); \
   void (APIENTRY *pfnGsSetSamplers)(D3D10DDI_HDEVICE, UINT, UINT, const D3D10DDI_HSAMPLER *); \
   void (APIENTRY *pfnSetRenderTargets)(D3D10DDI_HDEVICE, const D3D10DDI_HRENDERTARGETVIEW *, UINT, UINT, D3D10DDI_HDEPTHSTENCILVIEW, const D3D11DDI_HUNORDEREDACCESSVIEW *, const UINT *, UINT, UINT, UINT, UINT); \
   void (APIENTRY *pfnShaderResourceViewReadAfterWriteHazard)(D3D10DDI_HDEVICE, D3D10DDI_HSHADERRESOURCEVIEW, D3D10DDI_HRESOURCE); \
   void (APIENTRY *pfnResourceReadAfterWriteHazard)(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE); \
   void (APIENTRY *pfnSetBlendState)(D3D10DDI_HDEVICE, D3D10DDI_HBLENDSTATE, const FLOAT[4], UINT); \
   void (APIENTRY *pfnSetDepthStencilState)(D3D10DDI_HDEVICE, D3D10DDI_HDEPTHSTENCILSTATE, UINT); \
   void (APIENTRY *pfnSetRasterizerState)(D3D10DDI_HDEVICE, D3D10DDI_HRASTERIZERSTATE); \
   void (APIENTRY *pfnQueryEnd)(D3D10DDI_HDEVICE, D3D10DDI_HQUERY); \
   void (APIENTRY *pfnQueryBegin)(D3D10DDI_HDEVICE, D3D10DDI_HQUERY); \
   void (APIENTRY *pfnResourceCopyRegion)(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE, UINT, UINT, UINT, UINT, D3D10DDI_HRESOURCE, UINT, const D3D10_DDI_BOX *, UINT); \
   void (APIENTRY *pfnResourceUpdateSubresourceUP)(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE, UINT, const D3D10_DDI_BOX *, const VOID *, UINT, UINT, UINT); \
   void (APIENTRY *pfnSoSetTargets)(D3D10DDI_HDEVICE, UINT, UINT, const D3D10DDI_HRESOURCE *, const UINT *); \
   void (APIENTRY *pfnDrawAuto)(D3D10DDI_HDEVICE); \
   void (APIENTRY *pfnSetViewports)(D3D10DDI_HDEVICE, UINT, UINT, const D3D10_DDI_VIEWPORT *); \
   void (APIENTRY *pfnSetScissorRects)(D3D10DDI_HDEVICE, UINT, UINT, const D3D10_DDI_RECT *); \
   void (APIENTRY *pfnClearRenderTargetView)(D3D10DDI_HDEVICE, D3D10DDI_HRENDERTARGETVIEW, FLOAT[4]); \
   void (APIENTRY *pfnClearDepthStencilView)(D3D10DDI_HDEVICE, D3D10DDI_HDEPTHSTENCILVIEW, UINT, FLOAT, UINT8); \
   void (APIENTRY *pfnSetPredication)(D3D10DDI_HDEVICE, D3D10DDI_HQUERY, BOOL); \
   void (APIENTRY *pfnQueryGetData)(D3D10DDI_HDEVICE, D3D10DDI_HQUERY, VOID *, UINT, UINT); \
   FLUSH_DECL; \
   void (APIENTRY *pfnGenMips)(D3D10DDI_HDEVICE, D3D10DDI_HSHADERRESOURCEVIEW); \
   void (APIENTRY *pfnResourceCopy)(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE, D3D10DDI_HRESOURCE); \
   void (APIENTRY *pfnResourceResolveSubresource)(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE, UINT, D3D10DDI_HRESOURCE, UINT, DXGI_FORMAT); \
   void (APIENTRY *pfnResourceMap)(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE, UINT, D3D10_DDI_MAP, UINT, D3D10DDI_MAPPED_SUBRESOURCE *); \
   void (APIENTRY *pfnResourceUnmap)(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE, UINT); \
   BOOL (APIENTRY *pfnResourceIsStagingBusy)(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE); \
   void (APIENTRY *pfnRelocateDeviceFuncs)(D3D10DDI_HDEVICE, RELOC_T *); \
   void (APIENTRY *pfnDestroyDevice)(D3D10DDI_HDEVICE); \
   void (APIENTRY *pfnSetTextFilterSize)(D3D10DDI_HDEVICE, UINT, UINT); \
   void (APIENTRY *pfnResourceConvert)(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE, D3D10DDI_HRESOURCE); \
   void (APIENTRY *pfnResourceConvertRegion)(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE, UINT, UINT, UINT, UINT, D3D10DDI_HRESOURCE, UINT, const D3D10_DDI_BOX *, UINT); \
   void (APIENTRY *pfnDrawIndexedInstancedIndirect)(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE, UINT); \
   void (APIENTRY *pfnDrawInstancedIndirect)(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE, UINT); \
   void (APIENTRY *pfnHsSetShaderResources)(D3D10DDI_HDEVICE, UINT, UINT, const D3D10DDI_HSHADERRESOURCEVIEW *); \
   void (APIENTRY *pfnHsSetShader)(D3D10DDI_HDEVICE, D3D10DDI_HSHADER); \
   void (APIENTRY *pfnHsSetSamplers)(D3D10DDI_HDEVICE, UINT, UINT, const D3D10DDI_HSAMPLER *); \
   void (APIENTRY *pfnHsSetConstantBuffers)(D3D10DDI_HDEVICE, UINT, UINT, const D3D10DDI_HRESOURCE *, const UINT *, const UINT *); \
   void (APIENTRY *pfnDsSetShaderResources)(D3D10DDI_HDEVICE, UINT, UINT, const D3D10DDI_HSHADERRESOURCEVIEW *); \
   void (APIENTRY *pfnDsSetShader)(D3D10DDI_HDEVICE, D3D10DDI_HSHADER); \
   void (APIENTRY *pfnDsSetSamplers)(D3D10DDI_HDEVICE, UINT, UINT, const D3D10DDI_HSAMPLER *); \
   void (APIENTRY *pfnDsSetConstantBuffers)(D3D10DDI_HDEVICE, UINT, UINT, const D3D10DDI_HRESOURCE *, const UINT *, const UINT *); \
   void (APIENTRY *pfnAbandonCommandList)(D3D10DDI_HDEVICE); \
   void (APIENTRY *pfnPsSetShaderWithIfaces)(D3D10DDI_HDEVICE, D3D10DDI_HSHADER, UINT, const UINT *, const D3D11DDIARG_POINTERDATA *); \
   void (APIENTRY *pfnVsSetShaderWithIfaces)(D3D10DDI_HDEVICE, D3D10DDI_HSHADER, UINT, const UINT *, const D3D11DDIARG_POINTERDATA *); \
   void (APIENTRY *pfnGsSetShaderWithIfaces)(D3D10DDI_HDEVICE, D3D10DDI_HSHADER, UINT, const UINT *, const D3D11DDIARG_POINTERDATA *); \
   void (APIENTRY *pfnHsSetShaderWithIfaces)(D3D10DDI_HDEVICE, D3D10DDI_HSHADER, UINT, const UINT *, const D3D11DDIARG_POINTERDATA *); \
   void (APIENTRY *pfnDsSetShaderWithIfaces)(D3D10DDI_HDEVICE, D3D10DDI_HSHADER, UINT, const UINT *, const D3D11DDIARG_POINTERDATA *); \
   void (APIENTRY *pfnCsSetShaderWithIfaces)(D3D10DDI_HDEVICE, D3D10DDI_HSHADER, UINT, const UINT *, const D3D11DDIARG_POINTERDATA *); \
   void (APIENTRY *pfnCsSetShader)(D3D10DDI_HDEVICE, D3D10DDI_HSHADER); \
   void (APIENTRY *pfnCsSetShaderResources)(D3D10DDI_HDEVICE, UINT, UINT, const D3D10DDI_HSHADERRESOURCEVIEW *); \
   void (APIENTRY *pfnCsSetSamplers)(D3D10DDI_HDEVICE, UINT, UINT, const D3D10DDI_HSAMPLER *); \
   void (APIENTRY *pfnCsSetConstantBuffers)(D3D10DDI_HDEVICE, UINT, UINT, const D3D10DDI_HRESOURCE *, const UINT *, const UINT *); \
   void (APIENTRY *pfnClearUnorderedAccessViewUint)(D3D10DDI_HDEVICE, D3D11DDI_HUNORDEREDACCESSVIEW, const UINT[4]); \
   void (APIENTRY *pfnClearUnorderedAccessViewFloat)(D3D10DDI_HDEVICE, D3D11DDI_HUNORDEREDACCESSVIEW, const FLOAT[4]); \
   void (APIENTRY *pfnCsSetUnorderedAccessViews)(D3D10DDI_HDEVICE, UINT, UINT, const D3D11DDI_HUNORDEREDACCESSVIEW *, const UINT *); \
   void (APIENTRY *pfnDispatch)(D3D10DDI_HDEVICE, UINT, UINT, UINT); \
   void (APIENTRY *pfnDispatchIndirect)(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE, UINT); \
   void (APIENTRY *pfnSetResourceMinLOD)(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE, FLOAT); \
   void (APIENTRY *pfnCopyStructureCount)(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE, UINT, D3D11DDI_HUNORDEREDACCESSVIEW); \
   void (APIENTRY *pfnRecycleCommandList)(D3D10DDI_HDEVICE, D3D11DDI_HCOMMANDLIST); \
   void (APIENTRY *pfnDiscard)(D3D10DDI_HDEVICE, D3D11DDI_HANDLETYPE, VOID *, const D3D10_DDI_RECT *, UINT); \
   void (APIENTRY *pfnDynamicConstantBufferMapNoOverwrite)(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE, UINT, D3D10_DDI_MAP, UINT, D3D10DDI_MAPPED_SUBRESOURCE *); \
   void (APIENTRY *pfnClearView)(D3D10DDI_HDEVICE, D3D11DDI_HANDLETYPE, VOID *, const FLOAT[4], const D3D10_DDI_RECT *, UINT);

struct D3D11_1DDI_DEVICEFUNCS {
   D3D11_1_FUNCS_FIELDS(D3D11_1DDI_DEVICEFUNCS, BOOL (APIENTRY *pfnFlush)(D3D10DDI_HDEVICE, UINT))
};

struct D3DWDDM1_3DDI_DEVICEFUNCS {
   D3D11_1_FUNCS_FIELDS(D3DWDDM1_3DDI_DEVICEFUNCS, BOOL (APIENTRY *pfnFlush)(D3D10DDI_HDEVICE, UINT))
   void (APIENTRY *pfnUpdateTileMappings)(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE, UINT, const D3DWDDM1_3DDI_TILED_RESOURCE_COORDINATE *, const D3DWDDM1_3DDI_TILE_REGION_SIZE *, D3D10DDI_HRESOURCE, UINT, const UINT *, const UINT *, const UINT *, UINT);
   void (APIENTRY *pfnCopyTileMappings)(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE, const D3DWDDM1_3DDI_TILED_RESOURCE_COORDINATE *, D3D10DDI_HRESOURCE, const D3DWDDM1_3DDI_TILED_RESOURCE_COORDINATE *, const D3DWDDM1_3DDI_TILE_REGION_SIZE *, UINT);
   void (APIENTRY *pfnCopyTiles)(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE, const D3DWDDM1_3DDI_TILED_RESOURCE_COORDINATE *, const D3DWDDM1_3DDI_TILE_REGION_SIZE *, D3D10DDI_HRESOURCE, UINT64, UINT);
   void (APIENTRY *pfnUpdateTiles)(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE, const D3DWDDM1_3DDI_TILED_RESOURCE_COORDINATE *, const D3DWDDM1_3DDI_TILE_REGION_SIZE *, const VOID *, UINT);
   void (APIENTRY *pfnTiledResourceBarrier)(D3D10DDI_HDEVICE, D3D11DDI_HANDLETYPE, VOID *, D3D11DDI_HANDLETYPE, VOID *);
   void (APIENTRY *pfnResizeTilePool)(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE, UINT64);
   void (APIENTRY *pfnSetMarker)(D3D10DDI_HDEVICE);
   void (APIENTRY *pfnSetMarkerMode)(D3D10DDI_HDEVICE, D3DWDDM1_3DDI_MARKER_TYPE, UINT);
};

struct D3DWDDM2_0DDI_DEVICEFUNCS {
   D3D11_1_FUNCS_FIELDS(D3DWDDM2_0DDI_DEVICEFUNCS, BOOL (APIENTRY *pfnFlush)(D3D10DDI_HDEVICE, UINT, UINT))
   void (APIENTRY *pfnUpdateTileMappings)(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE, UINT, const D3DWDDM1_3DDI_TILED_RESOURCE_COORDINATE *, const D3DWDDM1_3DDI_TILE_REGION_SIZE *, D3D10DDI_HRESOURCE, UINT, const UINT *, const UINT *, const UINT *, UINT);
   void (APIENTRY *pfnCopyTileMappings)(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE, const D3DWDDM1_3DDI_TILED_RESOURCE_COORDINATE *, D3D10DDI_HRESOURCE, const D3DWDDM1_3DDI_TILED_RESOURCE_COORDINATE *, const D3DWDDM1_3DDI_TILE_REGION_SIZE *, UINT);
   void (APIENTRY *pfnCopyTiles)(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE, const D3DWDDM1_3DDI_TILED_RESOURCE_COORDINATE *, const D3DWDDM1_3DDI_TILE_REGION_SIZE *, D3D10DDI_HRESOURCE, UINT64, UINT);
   void (APIENTRY *pfnUpdateTiles)(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE, const D3DWDDM1_3DDI_TILED_RESOURCE_COORDINATE *, const D3DWDDM1_3DDI_TILE_REGION_SIZE *, const VOID *, UINT);
   void (APIENTRY *pfnTiledResourceBarrier)(D3D10DDI_HDEVICE, D3D11DDI_HANDLETYPE, VOID *, D3D11DDI_HANDLETYPE, VOID *);
   void (APIENTRY *pfnResizeTilePool)(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE, UINT64);
   void (APIENTRY *pfnSetMarker)(D3D10DDI_HDEVICE);
   void (APIENTRY *pfnSetMarkerMode)(D3D10DDI_HDEVICE, D3DWDDM1_3DDI_MARKER_TYPE, UINT);
   void (APIENTRY *pfnSetHardwareProtection)(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE, BOOL);
   void (APIENTRY *pfnSetHardwareProtectionState)(D3D10DDI_HDEVICE, BOOL);
};

struct D3DWDDM2_1DDI_DEVICEFUNCS {
   D3D11_1_FUNCS_FIELDS(D3DWDDM2_1DDI_DEVICEFUNCS, BOOL (APIENTRY *pfnFlush)(D3D10DDI_HDEVICE, UINT, UINT))
   void (APIENTRY *pfnUpdateTileMappings)(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE, UINT, const D3DWDDM1_3DDI_TILED_RESOURCE_COORDINATE *, const D3DWDDM1_3DDI_TILE_REGION_SIZE *, D3D10DDI_HRESOURCE, UINT, const UINT *, const UINT *, const UINT *, UINT);
   void (APIENTRY *pfnCopyTileMappings)(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE, const D3DWDDM1_3DDI_TILED_RESOURCE_COORDINATE *, D3D10DDI_HRESOURCE, const D3DWDDM1_3DDI_TILED_RESOURCE_COORDINATE *, const D3DWDDM1_3DDI_TILE_REGION_SIZE *, UINT);
   void (APIENTRY *pfnCopyTiles)(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE, const D3DWDDM1_3DDI_TILED_RESOURCE_COORDINATE *, const D3DWDDM1_3DDI_TILE_REGION_SIZE *, D3D10DDI_HRESOURCE, UINT64, UINT);
   void (APIENTRY *pfnUpdateTiles)(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE, const D3DWDDM1_3DDI_TILED_RESOURCE_COORDINATE *, const D3DWDDM1_3DDI_TILE_REGION_SIZE *, const VOID *, UINT);
   void (APIENTRY *pfnTiledResourceBarrier)(D3D10DDI_HDEVICE, D3D11DDI_HANDLETYPE, VOID *, D3D11DDI_HANDLETYPE, VOID *);
   void (APIENTRY *pfnResizeTilePool)(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE, UINT64);
   void (APIENTRY *pfnSetMarker)(D3D10DDI_HDEVICE);
   void (APIENTRY *pfnSetMarkerMode)(D3D10DDI_HDEVICE, D3DWDDM1_3DDI_MARKER_TYPE, UINT);
   void (APIENTRY *pfnSetHardwareProtection)(D3D10DDI_HDEVICE, D3D10DDI_HRESOURCE, BOOL);
   void (APIENTRY *pfnSetHardwareProtectionState)(D3D10DDI_HDEVICE, BOOL);
   PFND3DWDDM2_1DDI_SYNC_TOKEN pfnAcquireResource;
   PFND3DWDDM2_1DDI_SYNC_TOKEN pfnReleaseResource;
};

typedef struct {
   D3D10DDI_HDEVICE hDrvContext;
   D3D10DDI_HRTCORELAYER hRTCoreLayer;
   const D3D11DDI_CORELAYER_DEVICECALLBACKS *p11UMCallbacks;
   D3D11DDI_DEVICEFUNCS *p11ContextFuncs;
   D3D11_1DDI_DEVICEFUNCS *p11_1ContextFuncs;
   D3DWDDM1_3DDI_DEVICEFUNCS *pWDDM1_3ContextFuncs;
   D3DWDDM2_0DDI_DEVICEFUNCS *pWDDM2_0ContextFuncs;
   D3DWDDM2_1DDI_DEVICEFUNCS *pWDDM2_1ContextFuncs;
} D3D11DDIARG_CREATEDEFERREDCONTEXT;

/* Include the real driver header and command list implementation. */
#include "aurora_d3d11.h"

/* Provide minimal util_format_description stub for dc_ResourceMap/Update. */
static struct util_format_description g_stub_fmt_desc = {
   .block = { .width = 1, .height = 1, .depth = 1, .bits = 32 },
};
const struct util_format_description *
util_format_description(enum pipe_format format)
{
   (void)format;
   return &g_stub_fmt_desc;
}

/* =========================================================================
 * Mock Gallium pipe_context + pipe_screen capturing every state bind,
 * refcount, and draw snapshot.
 * ========================================================================= */
struct draw_snapshot {
   void *vs_cso;
   void *fs_cso;
   void *gs_cso;
   void *tcs_cso;
   void *tes_cso;
   void *cs_cso;
   void *blend_cso;
   void *dsa_cso;
   void *rast_cso;
   void *velems_cso;
   struct pipe_blend_color blend_color;
   unsigned sample_mask;
   struct pipe_stencil_ref stencil_ref;
   struct pipe_query *pred_query;
   bool pred_cond;
   unsigned num_so_targets;
   unsigned num_vbs;
   unsigned num_cbufs;
   bool has_zsbuf;
   enum mesa_prim mode;
   struct aurora_shader *dev_vs;
   struct aurora_shader *dev_ps;
   struct aurora_shader *dev_gs;
   struct aurora_shader *dev_hs;
   struct aurora_shader *dev_ds;
   struct aurora_shader *dev_cs;
};

struct mock_pipe_context {
   struct pipe_context base;

   void *vs_cso;
   void *fs_cso;
   void *gs_cso;
   void *tcs_cso;
   void *tes_cso;
   void *cs_cso;
   void *blend_cso;
   void *dsa_cso;
   void *rast_cso;
   void *velems_cso;

   struct pipe_blend_color blend_color;
   unsigned sample_mask;
   struct pipe_stencil_ref stencil_ref;
   unsigned char patch_vertices;

   struct pipe_constant_buffer cbs[MESA_SHADER_STAGES][16];
   unsigned cb_bind_calls[MESA_SHADER_STAGES][16];
   struct pipe_sampler_view *srvs[MESA_SHADER_STAGES][PIPE_MAX_SHADER_SAMPLER_VIEWS];
   void *samplers[MESA_SHADER_STAGES][AURORA_MAX_SAMPLERS];
   struct pipe_image_view imgs[MESA_SHADER_STAGES][AURORA_MAX_UAVS];
   struct pipe_shader_buffer ssbos[MESA_SHADER_STAGES][AURORA_MAX_SSBOS];

   struct pipe_framebuffer_state fb;
   struct pipe_viewport_state viewports[AURORA_MAX_VIEWPORTS];
   struct pipe_scissor_state scissors[AURORA_MAX_SCISSORS];

   struct pipe_stream_output_target *so_targets[PIPE_MAX_SO_BUFFERS];
   unsigned num_so_targets;
   unsigned so_targets_destroyed;

   struct pipe_vertex_buffer vbs[AURORA_MAX_VBS];
   unsigned num_vbs;

   struct pipe_query *pred_query;
   bool pred_cond;

   struct draw_snapshot draws[16];
   unsigned draw_count;

   unsigned res_destroyed;
};

struct mock_pipe_screen {
   struct pipe_screen base;
   struct mock_pipe_context *mc;
};

static struct mock_pipe_context *
mock_ctx(struct pipe_context *pctx)
{
   return (struct mock_pipe_context *)pctx;
}

static void
mock_resource_destroy(struct pipe_screen *screen, struct pipe_resource *res)
{
   struct mock_pipe_screen *ms = (struct mock_pipe_screen *)screen;
   if (ms && ms->mc)
      ms->mc->res_destroyed++;
   free(res);
}

static struct pipe_stream_output_target *
mock_create_so_target(struct pipe_context *pctx, struct pipe_resource *res,
                      unsigned buffer_offset, unsigned buffer_size)
{
   struct pipe_stream_output_target *t = calloc(1, sizeof(*t));
   pipe_reference_init(&t->reference, 1);
   t->context = pctx;
   pipe_resource_reference(&t->buffer, res);
   t->buffer_offset = buffer_offset;
   t->buffer_size = buffer_size;
   return t;
}

static void
mock_so_target_destroy(struct pipe_context *pctx,
                       struct pipe_stream_output_target *t)
{
   struct mock_pipe_context *mc = mock_ctx(pctx);
   pipe_resource_reference(&t->buffer, NULL);
   mc->so_targets_destroyed++;
   free(t);
}

static void mock_bind_vs(struct pipe_context *p, void *s) { mock_ctx(p)->vs_cso = s; }
static void mock_bind_fs(struct pipe_context *p, void *s) { mock_ctx(p)->fs_cso = s; }
static void mock_bind_gs(struct pipe_context *p, void *s) { mock_ctx(p)->gs_cso = s; }
static void mock_bind_tcs(struct pipe_context *p, void *s) { mock_ctx(p)->tcs_cso = s; }
static void mock_bind_tes(struct pipe_context *p, void *s) { mock_ctx(p)->tes_cso = s; }
static void mock_bind_cs(struct pipe_context *p, void *s) { mock_ctx(p)->cs_cso = s; }
static void mock_bind_blend(struct pipe_context *p, void *s) { mock_ctx(p)->blend_cso = s; }
static void mock_bind_dsa(struct pipe_context *p, void *s) { mock_ctx(p)->dsa_cso = s; }
static void mock_bind_rast(struct pipe_context *p, void *s) { mock_ctx(p)->rast_cso = s; }
static void mock_bind_velems(struct pipe_context *p, void *s) { mock_ctx(p)->velems_cso = s; }

static void
mock_set_blend_color(struct pipe_context *p, const struct pipe_blend_color *c)
{
   if (c)
      mock_ctx(p)->blend_color = *c;
}

static void
mock_set_sample_mask(struct pipe_context *p, unsigned mask)
{
   mock_ctx(p)->sample_mask = mask;
}

static void
mock_set_stencil_ref(struct pipe_context *p, const struct pipe_stencil_ref sr)
{
   mock_ctx(p)->stencil_ref = sr;
}

static void
mock_set_patch_vertices(struct pipe_context *p, uint8_t pv)
{
   mock_ctx(p)->patch_vertices = pv;
}

static void
mock_set_constant_buffer(struct pipe_context *p, mesa_shader_stage st,
                         uint index, const struct pipe_constant_buffer *cb)
{
   struct mock_pipe_context *mc = mock_ctx(p);
   if (st >= MESA_SHADER_STAGES || index >= 16u)
      return;
   mc->cb_bind_calls[st][index]++;
   if (cb) {
      pipe_resource_reference(&mc->cbs[st][index].buffer, cb->buffer);
      mc->cbs[st][index].buffer_offset = cb->buffer_offset;
      mc->cbs[st][index].buffer_size = cb->buffer_size;
      mc->cbs[st][index].user_buffer = cb->user_buffer;
   } else {
      pipe_resource_reference(&mc->cbs[st][index].buffer, NULL);
      memset(&mc->cbs[st][index], 0, sizeof(mc->cbs[st][index]));
   }
}

static void
mock_set_sampler_views(struct pipe_context *p, mesa_shader_stage st,
                       unsigned start, unsigned num, unsigned unbind_trailing,
                       struct pipe_sampler_view **views)
{
   struct mock_pipe_context *mc = mock_ctx(p);
   if (st >= MESA_SHADER_STAGES)
      return;
   if (!views)
      num = 0;
   for (unsigned i = 0; i < num && start + i < PIPE_MAX_SHADER_SAMPLER_VIEWS; ++i)
      mc->srvs[st][start + i] = views[i];
   for (unsigned i = 0; i < unbind_trailing && start + num + i < PIPE_MAX_SHADER_SAMPLER_VIEWS; ++i)
      mc->srvs[st][start + num + i] = NULL;
}

static void
mock_bind_sampler_states(struct pipe_context *p, mesa_shader_stage st,
                         unsigned start, unsigned num, void **samplers)
{
   struct mock_pipe_context *mc = mock_ctx(p);
   if (st >= MESA_SHADER_STAGES)
      return;
   for (unsigned i = 0; i < num && start + i < AURORA_MAX_SAMPLERS; ++i)
      mc->samplers[st][start + i] = samplers ? samplers[i] : NULL;
}

static void
mock_set_shader_images(struct pipe_context *p, mesa_shader_stage st,
                       unsigned start, unsigned count, unsigned unbind_trailing,
                       const struct pipe_image_view *imgs)
{
   struct mock_pipe_context *mc = mock_ctx(p);
   if (st >= MESA_SHADER_STAGES)
      return;
   if (!imgs) {
      for (unsigned i = 0; i < count + unbind_trailing && start + i < AURORA_MAX_UAVS; ++i)
         memset(&mc->imgs[st][start + i], 0, sizeof(mc->imgs[st][0]));
      return;
   }
   for (unsigned i = 0; i < count && start + i < AURORA_MAX_UAVS; ++i)
      mc->imgs[st][start + i] = imgs[i];
   for (unsigned i = 0; i < unbind_trailing && start + count + i < AURORA_MAX_UAVS; ++i)
      memset(&mc->imgs[st][start + count + i], 0, sizeof(mc->imgs[st][0]));
}

static void
mock_set_shader_buffers(struct pipe_context *p, mesa_shader_stage st,
                        unsigned start, unsigned count,
                        const struct pipe_shader_buffer *bufs,
                        unsigned writable_mask)
{
   (void)writable_mask;
   struct mock_pipe_context *mc = mock_ctx(p);
   if (st >= MESA_SHADER_STAGES)
      return;
   for (unsigned i = 0; i < count && start + i < AURORA_MAX_SSBOS; ++i) {
      if (bufs)
         mc->ssbos[st][start + i] = bufs[i];
      else
         memset(&mc->ssbos[st][start + i], 0, sizeof(mc->ssbos[st][0]));
   }
}

static void
mock_set_framebuffer_state(struct pipe_context *p,
                           const struct pipe_framebuffer_state *fb)
{
   struct mock_pipe_context *mc = mock_ctx(p);
   mc->fb = *fb;
}

static void
mock_set_viewport_states(struct pipe_context *p, unsigned start,
                         unsigned num, const struct pipe_viewport_state *vps)
{
   struct mock_pipe_context *mc = mock_ctx(p);
   for (unsigned i = 0; i < num && start + i < AURORA_MAX_VIEWPORTS; ++i)
      mc->viewports[start + i] = vps[i];
}

static void
mock_set_scissor_states(struct pipe_context *p, unsigned start,
                        unsigned num, const struct pipe_scissor_state *sc)
{
   struct mock_pipe_context *mc = mock_ctx(p);
   for (unsigned i = 0; i < num && start + i < AURORA_MAX_SCISSORS; ++i)
      mc->scissors[start + i] = sc[i];
}

static void
mock_set_so_targets(struct pipe_context *p, unsigned num_targets,
                    struct pipe_stream_output_target **targets,
                    const unsigned *offsets, enum mesa_prim prim)
{
   (void)offsets; (void)prim;
   struct mock_pipe_context *mc = mock_ctx(p);
   if (num_targets > PIPE_MAX_SO_BUFFERS)
      num_targets = PIPE_MAX_SO_BUFFERS;
   for (unsigned i = 0; i < num_targets; ++i)
      pipe_so_target_reference(&mc->so_targets[i], targets ? targets[i] : NULL);
   for (unsigned i = num_targets; i < mc->num_so_targets; ++i)
      pipe_so_target_reference(&mc->so_targets[i], NULL);
   mc->num_so_targets = num_targets;
}

static void
mock_set_vertex_buffers(struct pipe_context *p, unsigned count,
                        const struct pipe_vertex_buffer *vbs)
{
   struct mock_pipe_context *mc = mock_ctx(p);
   if (count > AURORA_MAX_VBS)
      count = AURORA_MAX_VBS;
   for (unsigned i = 0; i < count; ++i) {
      pipe_resource_reference(&mc->vbs[i].buffer.resource,
                              vbs ? vbs[i].buffer.resource : NULL);
      mc->vbs[i].buffer_offset = vbs ? vbs[i].buffer_offset : 0u;
      mc->vbs[i].is_user_buffer = vbs ? vbs[i].is_user_buffer : false;
   }
   for (unsigned i = count; i < AURORA_MAX_VBS; ++i) {
      pipe_resource_reference(&mc->vbs[i].buffer.resource, NULL);
      mc->vbs[i].buffer_offset = 0u;
      mc->vbs[i].is_user_buffer = false;
   }
   mc->num_vbs = count;
}

static void
mock_render_condition(struct pipe_context *p, struct pipe_query *q,
                      bool condition, enum pipe_render_cond_flag mode)
{
   (void)mode;
   struct mock_pipe_context *mc = mock_ctx(p);
   mc->pred_query = q;
   mc->pred_cond = condition;
}

static struct aurora_device *g_active_dev_for_draw = NULL;

static void
mock_draw_vbo(struct pipe_context *p, const struct pipe_draw_info *info,
              unsigned drawid_offset,
              const struct pipe_draw_indirect_info *indirect,
              const struct pipe_draw_start_count_bias *draws,
              unsigned num_draws)
{
   (void)drawid_offset; (void)indirect; (void)draws; (void)num_draws;
   struct mock_pipe_context *mc = mock_ctx(p);
   if (mc->draw_count >= 16u)
      return;
   struct draw_snapshot *s = &mc->draws[mc->draw_count++];
   memset(s, 0, sizeof(*s));
   s->vs_cso = mc->vs_cso;
   s->fs_cso = mc->fs_cso;
   s->gs_cso = mc->gs_cso;
   s->tcs_cso = mc->tcs_cso;
   s->tes_cso = mc->tes_cso;
   s->cs_cso = mc->cs_cso;
   s->blend_cso = mc->blend_cso;
   s->dsa_cso = mc->dsa_cso;
   s->rast_cso = mc->rast_cso;
   s->velems_cso = mc->velems_cso;
   s->blend_color = mc->blend_color;
   s->sample_mask = mc->sample_mask;
   s->stencil_ref = mc->stencil_ref;
   s->pred_query = mc->pred_query;
   s->pred_cond = mc->pred_cond;
   s->num_so_targets = mc->num_so_targets;
   s->num_vbs = mc->num_vbs;
   s->num_cbufs = mc->fb.nr_cbufs;
   s->has_zsbuf = mc->fb.zsbuf.texture != NULL;
   s->mode = info->mode;
   if (g_active_dev_for_draw) {
      s->dev_vs = g_active_dev_for_draw->vs;
      s->dev_ps = g_active_dev_for_draw->ps;
      s->dev_gs = g_active_dev_for_draw->gs;
      s->dev_hs = g_active_dev_for_draw->hs;
      s->dev_ds = g_active_dev_for_draw->ds;
      s->dev_cs = g_active_dev_for_draw->cs;
   }
}

/* =========================================================================
 * Immediate-context DDI implementations mirroring aurora_state.c &
 * aurora_view_shader_query.c (exercised by aurora_CommandListExecute replay)
 * ========================================================================= */
void aurora_set_error_at(struct aurora_device *dev, HRESULT hr,
                         const char *func, int line)
{ (void)dev; (void)hr; (void)func; (void)line; }

void aurora_perform_amortized_processing(struct aurora_device *dev)
{ (void)dev; }

static void
ic_set_cbs(D3D10DDI_HDEVICE hDev, enum aurora_stage stage, UINT start,
           UINT num, const D3D10DDI_HRESOURCE *bufs,
           const UINT *first, const UINT *counts)
{
   struct aurora_device *dev = (struct aurora_device *)hDev.pDrvPrivate;
   mesa_shader_stage mst = aurora_stage_to_mesa(stage);
   for (UINT i = 0; i < num; ++i) {
      UINT slot = start + i;
      if (slot >= AURORA_MAX_CBS)
         break;
      struct aurora_resource *r =
         bufs ? (struct aurora_resource *)bufs[i].pDrvPrivate : NULL;
      struct pipe_constant_buffer *cb = &dev->cbs[stage][slot];
      if (r && (r->prsrc || r->cb_cpu)) {
         UINT off = first ? first[i] * 16u : 0u;
         UINT sz = counts ? counts[i] * 16u : r->width;
         if (r->cb_cpu) {
            dev->cb_res[stage][slot] = r;
            dev->cb_off[stage][slot] = off;
            dev->cb_sz[stage][slot] = sz;
            dev->cb_bound_ver[stage][slot] = 0u;
            dev->cb_dirty[stage] = true;
         } else {
            if (dev->cb_res[stage][slot] == r &&
                cb->buffer == r->prsrc &&
                cb->buffer_offset == off &&
                cb->buffer_size == sz)
               continue;
            dev->cb_res[stage][slot] = r;
            dev->cb_off[stage][slot] = off;
            dev->cb_sz[stage][slot] = sz;
            dev->cb_bound_ver[stage][slot] = 0u;
            pipe_resource_reference(&cb->buffer, r->prsrc);
            cb->buffer_offset = off;
            cb->buffer_size = sz;
            cb->user_buffer = NULL;
            dev->pctx->set_constant_buffer(dev->pctx, mst, slot, cb);
         }
      } else {
         dev->cb_res[stage][slot] = NULL;
         dev->cb_off[stage][slot] = 0u;
         dev->cb_sz[stage][slot] = 0u;
         dev->cb_bound_ver[stage][slot] = 0u;
         pipe_resource_reference(&cb->buffer, NULL);
         cb->buffer_offset = 0u;
         cb->buffer_size = 0u;
         cb->user_buffer = NULL;
         dev->pctx->set_constant_buffer(dev->pctx, mst, slot, NULL);
      }
   }
}

static void
ic_set_srvs(D3D10DDI_HDEVICE hDev, enum aurora_stage stage, UINT start,
            UINT num, const D3D10DDI_HSHADERRESOURCEVIEW *views)
{
   struct aurora_device *dev = (struct aurora_device *)hDev.pDrvPrivate;
   UINT hi = dev->max_srv_slot[stage];
   for (UINT i = 0; i < num; ++i) {
      UINT slot = start + i;
      if (slot >= AURORA_MAX_SRVS)
         break;
      struct aurora_srv *v =
         views ? (struct aurora_srv *)views[i].pDrvPrivate : NULL;
      dev->srvs[stage][slot] = v;
      if (v && slot + 1u > hi)
         hi = slot + 1u;
   }
   while (hi > 0u && !dev->srvs[stage][hi - 1u])
      --hi;
   dev->max_srv_slot[stage] = hi;
   dev->srv_dirty[stage] = true;
}

static void
ic_set_samplers(D3D10DDI_HDEVICE hDev, enum aurora_stage stage, UINT start,
                UINT num, const D3D10DDI_HSAMPLER *sams)
{
   struct aurora_device *dev = (struct aurora_device *)hDev.pDrvPrivate;
   mesa_shader_stage mst = aurora_stage_to_mesa(stage);
   for (UINT i = 0; i < num; ++i) {
      UINT slot = start + i;
      if (slot >= AURORA_MAX_SAMPLERS)
         break;
      struct aurora_sampler *s =
         sams ? (struct aurora_sampler *)sams[i].pDrvPrivate : NULL;
      dev->samplers[stage][slot] = s;
      dev->bound_sampler_csos[stage][slot] = s ? s->cso : NULL;
   }
   UINT max_slot = 0u;
   for (UINT i = 0; i < AURORA_MAX_SAMPLERS; ++i)
      if (dev->bound_sampler_csos[stage][i])
         max_slot = i + 1u;
   UINT bind_count = MAX2(max_slot, dev->max_sampler_slot[stage]);
   if (bind_count > 0u)
      dev->pctx->bind_sampler_states(dev->pctx, mst, 0, bind_count,
                                     dev->bound_sampler_csos[stage]);
   dev->max_sampler_slot[stage] = max_slot;
}

#define TEST_STAGE_BINDERS(ST, ENUM_ST) \
void APIENTRY aurora_##ST##SetConstantBuffers10(D3D10DDI_HDEVICE d, UINT s, UINT n, const D3D10DDI_HRESOURCE *b) \
{ ic_set_cbs(d, ENUM_ST, s, n, b, NULL, NULL); } \
void APIENTRY aurora_##ST##SetConstantBuffers11_1(D3D10DDI_HDEVICE d, UINT s, UINT n, const D3D10DDI_HRESOURCE *b, const UINT *fc, const UINT *nc) \
{ ic_set_cbs(d, ENUM_ST, s, n, b, fc, nc); } \
void APIENTRY aurora_##ST##SetShaderResources(D3D10DDI_HDEVICE d, UINT s, UINT n, const D3D10DDI_HSHADERRESOURCEVIEW *v) \
{ ic_set_srvs(d, ENUM_ST, s, n, v); } \
void APIENTRY aurora_##ST##SetSamplers(D3D10DDI_HDEVICE d, UINT s, UINT n, const D3D10DDI_HSAMPLER *sm) \
{ ic_set_samplers(d, ENUM_ST, s, n, sm); }

TEST_STAGE_BINDERS(Vs, AURORA_STAGE_VS)
TEST_STAGE_BINDERS(Ps, AURORA_STAGE_PS)
TEST_STAGE_BINDERS(Gs, AURORA_STAGE_GS)
TEST_STAGE_BINDERS(Hs, AURORA_STAGE_HS)
TEST_STAGE_BINDERS(Ds, AURORA_STAGE_DS)
TEST_STAGE_BINDERS(Cs, AURORA_STAGE_CS)
#undef TEST_STAGE_BINDERS

void aurora_set_stage_ifaces(struct aurora_device *dev, enum aurora_stage st,
                             UINT num_ifaces, const UINT *ifaces)
{
   UINT n = MIN2(num_ifaces, AURORA_MAX_IFACE_SLOTS);
   if (n > 0u && ifaces)
      memcpy(dev->iface_ft[st], ifaces, n * sizeof(uint32_t));
   else
      n = 0u;
   dev->iface_count[st] = n;
   dev->iface_dirty[st] = true;
}

void APIENTRY aurora_VsSetShader(D3D10DDI_HDEVICE d, D3D10DDI_HSHADER s)
{
   struct aurora_device *dev = (struct aurora_device *)d.pDrvPrivate;
   struct aurora_shader *sh = (struct aurora_shader *)s.pDrvPrivate;
   dev->vs = sh;
   dev->ssbo_dirty[AURORA_STAGE_VS] = true;
   aurora_bind_vs_locked(dev, sh ? sh->cso : NULL);
}
void APIENTRY aurora_PsSetShader(D3D10DDI_HDEVICE d, D3D10DDI_HSHADER s)
{
   struct aurora_device *dev = (struct aurora_device *)d.pDrvPrivate;
   struct aurora_shader *sh = (struct aurora_shader *)s.pDrvPrivate;
   dev->ps = sh;
   dev->ssbo_dirty[AURORA_STAGE_PS] = true;
   aurora_bind_fs_locked(dev, sh ? sh->cso : NULL);
}
void APIENTRY aurora_GsSetShader(D3D10DDI_HDEVICE d, D3D10DDI_HSHADER s)
{
   struct aurora_device *dev = (struct aurora_device *)d.pDrvPrivate;
   struct aurora_shader *sh = (struct aurora_shader *)s.pDrvPrivate;
   dev->gs = sh;
   dev->ssbo_dirty[AURORA_STAGE_GS] = true;
   aurora_bind_gs_locked(dev, sh ? sh->cso : NULL);
}
void APIENTRY aurora_HsSetShader(D3D10DDI_HDEVICE d, D3D10DDI_HSHADER s)
{
   struct aurora_device *dev = (struct aurora_device *)d.pDrvPrivate;
   struct aurora_shader *sh = (struct aurora_shader *)s.pDrvPrivate;
   dev->hs = sh;
   dev->ssbo_dirty[AURORA_STAGE_HS] = true;
   dev->pctx->bind_tcs_state(dev->pctx, sh ? sh->cso : NULL);
}
void APIENTRY aurora_DsSetShader(D3D10DDI_HDEVICE d, D3D10DDI_HSHADER s)
{
   struct aurora_device *dev = (struct aurora_device *)d.pDrvPrivate;
   struct aurora_shader *sh = (struct aurora_shader *)s.pDrvPrivate;
   dev->ds = sh;
   dev->ssbo_dirty[AURORA_STAGE_DS] = true;
   dev->pctx->bind_tes_state(dev->pctx, sh ? sh->cso : NULL);
}
void APIENTRY aurora_CsSetShader(D3D10DDI_HDEVICE d, D3D10DDI_HSHADER s)
{
   struct aurora_device *dev = (struct aurora_device *)d.pDrvPrivate;
   struct aurora_shader *sh = (struct aurora_shader *)s.pDrvPrivate;
   dev->cs = sh;
   dev->ssbo_dirty[AURORA_STAGE_CS] = true;
   aurora_bind_cs_locked(dev, sh ? sh->cso : NULL);
}

#define TEST_IFACE_SETTER(ST, ENUM_ST, FN) \
void APIENTRY aurora_##ST##SetShaderWithIfaces(D3D10DDI_HDEVICE d, D3D10DDI_HSHADER s, UINT n, const UINT *ids, const D3D11DDIARG_POINTERDATA *pd) \
{ (void)pd; aurora_set_stage_ifaces((struct aurora_device *)d.pDrvPrivate, ENUM_ST, n, ids); FN(d, s); }
TEST_IFACE_SETTER(Vs, AURORA_STAGE_VS, aurora_VsSetShader)
TEST_IFACE_SETTER(Ps, AURORA_STAGE_PS, aurora_PsSetShader)
TEST_IFACE_SETTER(Gs, AURORA_STAGE_GS, aurora_GsSetShader)
TEST_IFACE_SETTER(Hs, AURORA_STAGE_HS, aurora_HsSetShader)
TEST_IFACE_SETTER(Ds, AURORA_STAGE_DS, aurora_DsSetShader)
TEST_IFACE_SETTER(Cs, AURORA_STAGE_CS, aurora_CsSetShader)
#undef TEST_IFACE_SETTER

void APIENTRY aurora_IaSetInputLayout(D3D10DDI_HDEVICE d, D3D10DDI_HELEMENTLAYOUT l)
{
   struct aurora_device *dev = (struct aurora_device *)d.pDrvPrivate;
   struct aurora_velems *ve = (struct aurora_velems *)l.pDrvPrivate;
   dev->velems = ve;
   dev->velems_dirty = true;
   if (ve && ve->cache[0].cso)
      aurora_bind_velems_locked(dev, ve->cache[0].cso);
   else
      aurora_bind_velems_locked(dev, dev->empty_velems_cso);
}

void APIENTRY aurora_IaSetVertexBuffers(D3D10DDI_HDEVICE d, UINT start, UINT num,
                                        const D3D10DDI_HRESOURCE *bufs,
                                        const UINT *strides, const UINT *offsets)
{
   struct aurora_device *dev = (struct aurora_device *)d.pDrvPrivate;
   for (UINT i = 0; i < num; ++i) {
      UINT slot = start + i;
      if (slot >= AURORA_MAX_VBS) break;
      struct aurora_resource *r = bufs ? (struct aurora_resource *)bufs[i].pDrvPrivate : NULL;
      pipe_resource_reference(&dev->vbs[slot].buffer.resource, r ? r->prsrc : NULL);
      dev->vbs[slot].buffer_offset = offsets ? offsets[i] : 0u;
      dev->vbs[slot].is_user_buffer = false;
      dev->vb_strides[slot] = strides ? strides[i] : 0u;
   }
   UINT max_slot = 0u;
   for (UINT i = 0; i < AURORA_MAX_VBS; ++i)
      if (dev->vbs[i].buffer.resource) max_slot = i + 1u;
   dev->max_vb_slot = max_slot;
   dev->vb_dirty = true;
}

void APIENTRY aurora_IaSetIndexBuffer(D3D10DDI_HDEVICE d, D3D10DDI_HRESOURCE b,
                                      DXGI_FORMAT fmt, UINT off)
{
   struct aurora_device *dev = (struct aurora_device *)d.pDrvPrivate;
   dev->ib_res = (struct aurora_resource *)b.pDrvPrivate;
   dev->ib_format = fmt;
   dev->ib_offset = off;
}

void APIENTRY aurora_IaSetTopology(D3D10DDI_HDEVICE d, D3D10_DDI_PRIMITIVE_TOPOLOGY topo)
{
   struct aurora_device *dev = (struct aurora_device *)d.pDrvPrivate;
   dev->topology = topo;
   if (topo >= D3D11_DDI_PRIMITIVE_TOPOLOGY_1_CONTROL_POINT_PATCHLIST &&
       topo <= D3D11_DDI_PRIMITIVE_TOPOLOGY_32_CONTROL_POINT_PATCHLIST) {
      dev->pipe_prim = MESA_PRIM_PATCHES;
      uint8_t pv = (uint8_t)(topo - D3D11_DDI_PRIMITIVE_TOPOLOGY_1_CONTROL_POINT_PATCHLIST + 1);
      dev->patch_vertices = pv;
      dev->pctx->set_patch_vertices(dev->pctx, pv);
   } else if (topo == D3D10_DDI_PRIMITIVE_TOPOLOGY_LINELIST) {
      dev->pipe_prim = MESA_PRIM_LINES;
   } else {
      dev->pipe_prim = MESA_PRIM_TRIANGLES;
   }
}

void APIENTRY aurora_SoSetTargets(D3D10DDI_HDEVICE d, UINT n, UINT clear,
                                  const D3D10DDI_HRESOURCE *res, const UINT *offs)
{
   (void)clear;
   struct aurora_device *dev = (struct aurora_device *)d.pDrvPrivate;
   unsigned offsets[PIPE_MAX_SO_BUFFERS] = {0};
   UINT active = 0u;
   for (UINT i = 0; i < PIPE_MAX_SO_BUFFERS; ++i) {
      struct aurora_resource *r = (i < n && res) ? (struct aurora_resource *)res[i].pDrvPrivate : NULL;
      if (!r || !r->prsrc) {
         pipe_so_target_reference(&dev->so_targets[i], NULL);
         continue;
      }
      UINT off = offs ? offs[i] : 0u;
      struct pipe_stream_output_target *t =
         dev->pctx->create_stream_output_target(dev->pctx, r->prsrc, off, r->width - off);
      pipe_so_target_reference(&dev->so_targets[i], NULL);
      dev->so_targets[i] = t;
      active = i + 1u;
   }
   dev->num_so_targets = active;
   dev->pctx->set_stream_output_targets(dev->pctx, active,
                                        active ? dev->so_targets : NULL,
                                        active ? offsets : NULL, dev->pipe_prim);
}

void APIENTRY aurora_SetRenderTargets(D3D10DDI_HDEVICE d, const D3D10DDI_HRENDERTARGETVIEW *rtvs,
                                      UINT num_rtvs, UINT clear, D3D10DDI_HDEPTHSTENCILVIEW dsv,
                                      const D3D11DDI_HUNORDEREDACCESSVIEW *uavs,
                                      const UINT *cnts, UINT uav_idx, UINT num_uavs,
                                      UINT uav_first, UINT uav_updated)
{
   (void)clear; (void)cnts;
   struct aurora_device *dev = (struct aurora_device *)d.pDrvPrivate;
   UINT n = MIN2(num_rtvs, AURORA_MAX_RTVS);
   for (UINT i = 0; i < AURORA_MAX_RTVS; ++i)
      dev->rtvs[i] = (i < n && rtvs) ? (struct aurora_rtv *)rtvs[i].pDrvPrivate : NULL;
   dev->num_rtvs = n;
   dev->dsv = (struct aurora_dsv *)dsv.pDrvPrivate;
   dev->fb_dirty = true;
   if (uav_updated > 0u || num_uavs > 0u) {
      for (UINT s = uav_first; s < MIN2(uav_first + uav_updated, AURORA_MAX_UAVS); ++s)
         dev->om_uavs[s] = NULL;
      for (UINT i = 0; i < num_uavs && uav_idx + i < AURORA_MAX_UAVS; ++i)
         dev->om_uavs[uav_idx + i] = uavs ? (struct aurora_uav *)uavs[i].pDrvPrivate : NULL;
      dev->has_om_uavs = false;
      for (UINT i = 0; i < AURORA_MAX_UAVS; ++i)
         if (dev->om_uavs[i]) { dev->has_om_uavs = true; break; }
      dev->om_uav_start = uav_idx;
      dev->om_uav_count = num_uavs;
      for (unsigned st = 0; st < AURORA_STAGE_CS; ++st)
         dev->uav_dirty[st] = true;
   }
}

void APIENTRY aurora_CsSetUAVs(D3D10DDI_HDEVICE d, UINT off, UINT num,
                               const D3D11DDI_HUNORDEREDACCESSVIEW *uavs, const UINT *cnts)
{
   (void)cnts;
   struct aurora_device *dev = (struct aurora_device *)d.pDrvPrivate;
   for (UINT i = 0; i < num && off + i < AURORA_MAX_UAVS; ++i)
      dev->cs_uavs[off + i] = uavs ? (struct aurora_uav *)uavs[i].pDrvPrivate : NULL;
   dev->uav_dirty[AURORA_STAGE_CS] = true;
}

void APIENTRY aurora_SetBlendState(D3D10DDI_HDEVICE d, D3D10DDI_HBLENDSTATE s,
                                   const FLOAT factor[4], UINT mask)
{
   struct aurora_device *dev = (struct aurora_device *)d.pDrvPrivate;
   struct aurora_blend *st = (struct aurora_blend *)s.pDrvPrivate;
   const FLOAT def[4] = { 1.0f, 1.0f, 1.0f, 1.0f };
   const FLOAT *bf = factor ? factor : def;
   if (!dev->blend_color_valid ||
       memcmp(dev->blend_color.color, bf, sizeof(def)) != 0) {
      memcpy(dev->blend_color.color, bf, sizeof(def));
      dev->blend_color_valid = true;
      dev->pctx->set_blend_color(dev->pctx, &dev->blend_color);
   }
   if (dev->sample_mask != mask) {
      dev->sample_mask = mask;
      dev->pctx->set_sample_mask(dev->pctx, mask);
   }
   dev->blend = st;
   aurora_bind_blend_locked(dev, (st && st->cso) ? st->cso : dev->default_blend_cso);
}

void APIENTRY aurora_SetDepthStencilState(D3D10DDI_HDEVICE d, D3D10DDI_HDEPTHSTENCILSTATE s, UINT ref)
{
   struct aurora_device *dev = (struct aurora_device *)d.pDrvPrivate;
   struct aurora_dsa *st = (struct aurora_dsa *)s.pDrvPrivate;
   if (dev->stencil_ref != ref) {
      dev->stencil_ref = ref;
      struct pipe_stencil_ref sr = { .ref_value = { (uint8_t)ref, (uint8_t)ref } };
      dev->pctx->set_stencil_ref(dev->pctx, sr);
   }
   dev->dsa = st;
   if (!dev->dsv && dev->no_depth_dsa_cso)
      aurora_bind_dsa_locked(dev, dev->no_depth_dsa_cso);
   else
      aurora_bind_dsa_locked(dev, (st && st->cso) ? st->cso : dev->default_dsa_cso);
}

void APIENTRY aurora_SetRasterizerState(D3D10DDI_HDEVICE d, D3D10DDI_HRASTERIZERSTATE s)
{
   struct aurora_device *dev = (struct aurora_device *)d.pDrvPrivate;
   struct aurora_rast *st = (struct aurora_rast *)s.pDrvPrivate;
   dev->rast = st;
   aurora_bind_rast_locked(dev, (st && st->cso) ? st->cso : dev->default_rast_cso);
}

void APIENTRY aurora_SetViewports(D3D10DDI_HDEVICE d, UINT num, UINT clear,
                                  const D3D10_DDI_VIEWPORT *vps)
{
   (void)clear;
   struct aurora_device *dev = (struct aurora_device *)d.pDrvPrivate;
   UINT n = vps ? MIN2(num, AURORA_MAX_VIEWPORTS) : 0u;
   for (UINT i = 0; i < n; ++i) {
      memset(&dev->viewports[i], 0, sizeof(dev->viewports[i]));
      dev->viewports[i].scale[0] = 0.5f * vps[i].Width;
      dev->viewports[i].scale[1] = -0.5f * vps[i].Height;
      dev->viewports[i].scale[2] = vps[i].MaxDepth - vps[i].MinDepth;
      dev->viewports[i].translate[0] = vps[i].TopLeftX + 0.5f * vps[i].Width;
      dev->viewports[i].translate[1] = vps[i].TopLeftY + 0.5f * vps[i].Height;
      dev->viewports[i].translate[2] = vps[i].MinDepth;
   }
   dev->num_viewports = n;
   dev->pctx->set_viewport_states(dev->pctx, 0, MAX2(n, 1u), dev->viewports);
}

void APIENTRY aurora_SetScissorRects(D3D10DDI_HDEVICE d, UINT num, UINT clear,
                                     const D3D10_DDI_RECT *rects)
{
   (void)clear;
   struct aurora_device *dev = (struct aurora_device *)d.pDrvPrivate;
   UINT n = rects ? MIN2(num, AURORA_MAX_SCISSORS) : 0u;
   for (UINT i = 0; i < n; ++i) {
      dev->scissors[i].minx = (unsigned)rects[i].left;
      dev->scissors[i].miny = (unsigned)rects[i].top;
      dev->scissors[i].maxx = (unsigned)rects[i].right;
      dev->scissors[i].maxy = (unsigned)rects[i].bottom;
   }
   dev->num_scissors = n;
   dev->scissor_dirty = false;
   dev->pctx->set_scissor_states(dev->pctx, 0, MAX2(n, 1u), dev->scissors);
}

void APIENTRY aurora_SetPredication(D3D10DDI_HDEVICE d, D3D10DDI_HQUERY qh, BOOL val)
{
   struct aurora_device *dev = (struct aurora_device *)d.pDrvPrivate;
   struct aurora_query *q = (struct aurora_query *)qh.pDrvPrivate;
   dev->predication_active = (q && q->pq);
   dev->pctx->render_condition(dev->pctx, q ? q->pq : NULL, val != FALSE,
                               PIPE_RENDER_COND_NO_WAIT);
}

static void
sync_stage_for_test(struct aurora_device *dev, enum aurora_stage st)
{
   mesa_shader_stage mst = aurora_stage_to_mesa(st);
   if (dev->cb_dirty[st]) {
      for (UINT i = 0; i < AURORA_MAX_CBS; ++i) {
         struct aurora_resource *r = dev->cb_res[st][i];
         if (!r || !r->cb_cpu) continue;
         struct pipe_constant_buffer *cb = &dev->cbs[st][i];
         pipe_resource_reference(&cb->buffer, r->cb_gpu_buf);
         cb->buffer_offset = dev->cb_off[st][i];
         cb->buffer_size = dev->cb_sz[st][i];
         dev->pctx->set_constant_buffer(dev->pctx, mst, i, cb);
         dev->cb_bound_ver[st][i] = r->cb_ver;
      }
      dev->cb_dirty[st] = false;
   }
   if (dev->iface_dirty[st] && dev->iface_count[st] > 0u) {
      struct pipe_constant_buffer icb;
      memset(&icb, 0, sizeof(icb));
      icb.user_buffer = dev->iface_ft[st];
      icb.buffer_size = dev->iface_count[st] * sizeof(uint32_t);
      dev->pctx->set_constant_buffer(dev->pctx, mst, AURORA_IFACE_CB_SLOT, &icb);
      dev->iface_dirty[st] = false;
   }
   if (dev->srv_dirty[st]) {
      struct pipe_sampler_view *views[PIPE_MAX_SHADER_SAMPLER_VIEWS];
      UINT max_tex = 0u;
      for (UINT i = 0; i < dev->max_srv_slot[st] && i < PIPE_MAX_SHADER_SAMPLER_VIEWS; ++i) {
         views[i] = (dev->srvs[st][i] && !dev->srvs[st][i]->is_raw_or_struct)
                       ? dev->srvs[st][i]->view : NULL;
         if (views[i]) max_tex = i + 1u;
      }
      UINT unbind = (dev->bound_srv_count[st] > max_tex) ? (dev->bound_srv_count[st] - max_tex) : 0u;
      if (max_tex > 0u || unbind > 0u)
         dev->pctx->set_sampler_views(dev->pctx, mst, 0, max_tex, unbind, views);
      dev->bound_srv_count[st] = max_tex;
      dev->srv_dirty[st] = false;
   }
   if (dev->uav_dirty[st]) {
      struct aurora_uav **uavs = (st == AURORA_STAGE_CS) ? dev->cs_uavs : dev->om_uavs;
      struct pipe_image_view imgs[AURORA_MAX_UAVS];
      memset(imgs, 0, sizeof(imgs));
      UINT max_img = 0u;
      for (UINT i = 0; i < AURORA_MAX_UAVS; ++i) {
         if (uavs[i] && uavs[i]->res && !uavs[i]->is_raw_or_struct) {
            imgs[i].resource = uavs[i]->res->prsrc;
            max_img = i + 1u;
         }
      }
      UINT unbind = (dev->bound_img_count[st] > max_img) ? (dev->bound_img_count[st] - max_img) : 0u;
      if (max_img > 0u || unbind > 0u)
         dev->pctx->set_shader_images(dev->pctx, mst, 0, max_img, unbind, imgs);
      dev->bound_img_count[st] = max_img;
      dev->uav_dirty[st] = false;
   }
   if (dev->ssbo_dirty[st]) {
      struct aurora_shader *sh = NULL;
      if (st == AURORA_STAGE_VS) sh = dev->vs;
      else if (st == AURORA_STAGE_PS) sh = dev->ps;
      else if (st == AURORA_STAGE_GS) sh = dev->gs;
      else if (st == AURORA_STAGE_HS) sh = dev->hs;
      else if (st == AURORA_STAGE_DS) sh = dev->ds;
      else if (st == AURORA_STAGE_CS) sh = dev->cs;
      UINT cnt = sh ? MIN2((UINT)sh->info.ssbo_count, AURORA_MAX_SSBOS) : 0u;
      UINT sync = MAX2(cnt, dev->bound_ssbo_count[st]);
      if (sync > 0u) {
         struct pipe_shader_buffer ssbos[AURORA_MAX_SSBOS];
         memset(ssbos, 0, sync * sizeof(ssbos[0]));
         for (UINT k = 0; k < cnt; ++k) {
            struct aurora_uav **uavs = (st == AURORA_STAGE_CS) ? dev->cs_uavs : dev->om_uavs;
            UINT slot = sh->info.ssbo_map[k].slot;
            if (sh->info.ssbo_map[k].kind == AURORA_SSBO_KIND_UAV && uavs[slot] && uavs[slot]->res)
               ssbos[k].buffer = uavs[slot]->res->prsrc;
         }
         dev->pctx->set_shader_buffers(dev->pctx, mst, 0, sync, ssbos, 0u);
      }
      dev->bound_ssbo_count[st] = cnt;
      dev->ssbo_dirty[st] = false;
   }
}

void APIENTRY aurora_Draw(D3D10DDI_HDEVICE d, UINT vcnt, UINT vstart)
{
   struct aurora_device *dev = (struct aurora_device *)d.pDrvPrivate;
   if (dev->fb_dirty) {
      struct pipe_framebuffer_state fb;
      memset(&fb, 0, sizeof(fb));
      for (UINT i = 0; i < dev->num_rtvs; ++i) {
         if (dev->rtvs[i] && dev->rtvs[i]->res) {
            fb.cbufs[i].texture = dev->rtvs[i]->res->prsrc;
            fb.nr_cbufs = (uint8_t)(i + 1u);
         }
      }
      if (dev->dsv && dev->dsv->res)
         fb.zsbuf.texture = dev->dsv->res->prsrc;
      fb.width = 64;
      fb.height = 64;
      dev->fb_w = 64;
      dev->fb_h = 64;
      dev->pctx->set_framebuffer_state(dev->pctx, &fb);
      dev->fb_dirty = false;
   }
   if (dev->vb_dirty) {
      dev->pctx->set_vertex_buffers(dev->pctx, dev->max_vb_slot, dev->vbs);
      dev->vb_dirty = false;
   }
   if (dev->blend && dev->blend->cso)
      aurora_bind_blend_locked(dev, dev->blend->cso);
   else
      aurora_bind_blend_locked(dev, dev->default_blend_cso);
   if (!dev->dsv)
      aurora_bind_dsa_locked(dev, dev->no_depth_dsa_cso);
   else
      aurora_bind_dsa_locked(dev, (dev->dsa && dev->dsa->cso) ? dev->dsa->cso : dev->default_dsa_cso);
   aurora_bind_rast_locked(dev, (dev->rast && dev->rast->cso) ? dev->rast->cso : dev->default_rast_cso);
   aurora_bind_gs_locked(dev, dev->gs ? dev->gs->cso : NULL);

   sync_stage_for_test(dev, AURORA_STAGE_VS);
   if (dev->hs) sync_stage_for_test(dev, AURORA_STAGE_HS);
   if (dev->ds) sync_stage_for_test(dev, AURORA_STAGE_DS);
   if (dev->gs) sync_stage_for_test(dev, AURORA_STAGE_GS);
   sync_stage_for_test(dev, AURORA_STAGE_PS);

   g_active_dev_for_draw = dev;
   struct pipe_draw_info info;
   memset(&info, 0, sizeof(info));
   info.mode = dev->pipe_prim;
   struct pipe_draw_start_count_bias dr = { .start = vstart, .count = vcnt };
   dev->pctx->draw_vbo(dev->pctx, &info, 0, NULL, &dr, 1);
   g_active_dev_for_draw = NULL;
}

void APIENTRY aurora_Dispatch(D3D10DDI_HDEVICE d, UINT x, UINT y, UINT z)
{
   (void)x; (void)y; (void)z;
   struct aurora_device *dev = (struct aurora_device *)d.pDrvPrivate;
   sync_stage_for_test(dev, AURORA_STAGE_CS);
}

/* Unused DDI stubs required to link aurora_cmdlist.c */
void APIENTRY aurora_DrawIndexed(D3D10DDI_HDEVICE d, UINT a, UINT b, INT c) { (void)d;(void)a;(void)b;(void)c; }
void APIENTRY aurora_DrawInstanced(D3D10DDI_HDEVICE d, UINT a, UINT b, UINT c, UINT e) { (void)d;(void)a;(void)b;(void)c;(void)e; }
void APIENTRY aurora_DrawIndexedInstanced(D3D10DDI_HDEVICE d, UINT a, UINT b, UINT c, INT e, UINT f) { (void)d;(void)a;(void)b;(void)c;(void)e;(void)f; }
void APIENTRY aurora_DrawAuto(D3D10DDI_HDEVICE d) { (void)d; }
void APIENTRY aurora_DrawInstancedIndirect(D3D10DDI_HDEVICE d, D3D10DDI_HRESOURCE r, UINT o) { (void)d;(void)r;(void)o; }
void APIENTRY aurora_DrawIndexedInstancedIndirect(D3D10DDI_HDEVICE d, D3D10DDI_HRESOURCE r, UINT o) { (void)d;(void)r;(void)o; }
void APIENTRY aurora_DispatchIndirect(D3D10DDI_HDEVICE d, D3D10DDI_HRESOURCE r, UINT o) { (void)d;(void)r;(void)o; }
void APIENTRY aurora_SetResourceMinLOD(D3D10DDI_HDEVICE d, D3D10DDI_HRESOURCE r, FLOAT v) { (void)d;(void)r;(void)v; }
void APIENTRY aurora_ClearRenderTargetView(D3D10DDI_HDEVICE d, D3D10DDI_HRENDERTARGETVIEW v, FLOAT c[4]) { (void)d;(void)v;(void)c; }
void APIENTRY aurora_ClearDepthStencilView(D3D10DDI_HDEVICE d, D3D10DDI_HDEPTHSTENCILVIEW v, UINT f, FLOAT dp, UINT8 st) { (void)d;(void)v;(void)f;(void)dp;(void)st; }
void APIENTRY aurora_ClearView(D3D10DDI_HDEVICE d, D3D11DDI_HANDLETYPE t, VOID *v, const FLOAT c[4], const D3D10_DDI_RECT *r, UINT n) { (void)d;(void)t;(void)v;(void)c;(void)r;(void)n; }
void APIENTRY aurora_ClearUAVUint(D3D10DDI_HDEVICE d, D3D11DDI_HUNORDEREDACCESSVIEW u, const UINT v[4]) { (void)d;(void)u;(void)v; }
void APIENTRY aurora_ClearUAVFloat(D3D10DDI_HDEVICE d, D3D11DDI_HUNORDEREDACCESSVIEW u, const FLOAT v[4]) { (void)d;(void)u;(void)v; }
void APIENTRY aurora_CopyStructureCount(D3D10DDI_HDEVICE d, D3D10DDI_HRESOURCE r, UINT o, D3D11DDI_HUNORDEREDACCESSVIEW u) { (void)d;(void)r;(void)o;(void)u; }
void APIENTRY aurora_Discard(D3D10DDI_HDEVICE d, D3D11DDI_HANDLETYPE t, VOID *v, const D3D10_DDI_RECT *r, UINT n) { (void)d;(void)t;(void)v;(void)r;(void)n; }
void APIENTRY aurora_GenerateMips(D3D10DDI_HDEVICE d, D3D10DDI_HSHADERRESOURCEVIEW v) { (void)d;(void)v; }
void APIENTRY aurora_ResourceCopy(D3D10DDI_HDEVICE d, D3D10DDI_HRESOURCE a, D3D10DDI_HRESOURCE b) { (void)d;(void)a;(void)b; }
void APIENTRY aurora_ResourceConvert(D3D10DDI_HDEVICE d, D3D10DDI_HRESOURCE a, D3D10DDI_HRESOURCE b) { (void)d;(void)a;(void)b; }
void APIENTRY aurora_ResourceCopyRegion_11_1(D3D10DDI_HDEVICE d, D3D10DDI_HRESOURCE a, UINT b, UINT c, UINT e, UINT f, D3D10DDI_HRESOURCE g, UINT h, const D3D10_DDI_BOX *i, UINT j) { (void)d;(void)a;(void)b;(void)c;(void)e;(void)f;(void)g;(void)h;(void)i;(void)j; }
void APIENTRY aurora_ResourceConvertRegion_11_1(D3D10DDI_HDEVICE d, D3D10DDI_HRESOURCE a, UINT b, UINT c, UINT e, UINT f, D3D10DDI_HRESOURCE g, UINT h, const D3D10_DDI_BOX *i, UINT j) { (void)d;(void)a;(void)b;(void)c;(void)e;(void)f;(void)g;(void)h;(void)i;(void)j; }
void APIENTRY aurora_ResourceResolveSubresource(D3D10DDI_HDEVICE d, D3D10DDI_HRESOURCE a, UINT b, D3D10DDI_HRESOURCE c, UINT e, DXGI_FORMAT f) { (void)d;(void)a;(void)b;(void)c;(void)e;(void)f; }
void APIENTRY aurora_ResourceUpdateSubresourceUP_11_1(D3D10DDI_HDEVICE d, D3D10DDI_HRESOURCE a, UINT b, const D3D10_DDI_BOX *c, const VOID *e, UINT f, UINT g, UINT h) { (void)d;(void)a;(void)b;(void)c;(void)e;(void)f;(void)g;(void)h; }
void APIENTRY aurora_ResourceReadAfterWriteHazard(D3D10DDI_HDEVICE d, D3D10DDI_HRESOURCE r) { (void)d;(void)r; }
void APIENTRY aurora_SRVReadAfterWriteHazard(D3D10DDI_HDEVICE d, D3D10DDI_HSHADERRESOURCEVIEW s, D3D10DDI_HRESOURCE r) { (void)d;(void)s;(void)r; }
void APIENTRY aurora_QueryBegin(D3D10DDI_HDEVICE d, D3D10DDI_HQUERY q) { (void)d;(void)q; }
void APIENTRY aurora_QueryEnd(D3D10DDI_HDEVICE d, D3D10DDI_HQUERY q) { (void)d;(void)q; }
void APIENTRY aurora_UpdateTileMappings(D3D10DDI_HDEVICE d, D3D10DDI_HRESOURCE a, UINT b, const D3DWDDM1_3DDI_TILED_RESOURCE_COORDINATE *c, const D3DWDDM1_3DDI_TILE_REGION_SIZE *e, D3D10DDI_HRESOURCE f, UINT g, const UINT *h, const UINT *i, const UINT *j, UINT k) { (void)d;(void)a;(void)b;(void)c;(void)e;(void)f;(void)g;(void)h;(void)i;(void)j;(void)k; }
void APIENTRY aurora_CopyTileMappings(D3D10DDI_HDEVICE d, D3D10DDI_HRESOURCE a, const D3DWDDM1_3DDI_TILED_RESOURCE_COORDINATE *b, D3D10DDI_HRESOURCE c, const D3DWDDM1_3DDI_TILED_RESOURCE_COORDINATE *e, const D3DWDDM1_3DDI_TILE_REGION_SIZE *f, UINT g) { (void)d;(void)a;(void)b;(void)c;(void)e;(void)f;(void)g; }
void APIENTRY aurora_CopyTiles(D3D10DDI_HDEVICE d, D3D10DDI_HRESOURCE a, const D3DWDDM1_3DDI_TILED_RESOURCE_COORDINATE *b, const D3DWDDM1_3DDI_TILE_REGION_SIZE *c, D3D10DDI_HRESOURCE e, UINT64 f, UINT g) { (void)d;(void)a;(void)b;(void)c;(void)e;(void)f;(void)g; }
void APIENTRY aurora_UpdateTiles(D3D10DDI_HDEVICE d, D3D10DDI_HRESOURCE a, const D3DWDDM1_3DDI_TILED_RESOURCE_COORDINATE *b, const D3DWDDM1_3DDI_TILE_REGION_SIZE *c, const VOID *e, UINT f) { (void)d;(void)a;(void)b;(void)c;(void)e;(void)f; }
void APIENTRY aurora_TiledResourceBarrier(D3D10DDI_HDEVICE d, D3D11DDI_HANDLETYPE a, VOID *b, D3D11DDI_HANDLETYPE c, VOID *e) { (void)d;(void)a;(void)b;(void)c;(void)e; }
void APIENTRY aurora_ResizeTilePool(D3D10DDI_HDEVICE d, D3D10DDI_HRESOURCE a, UINT64 b) { (void)d;(void)a;(void)b; }

/* Include the REAL production command-list implementation directly! */
#include "../aurora_cmdlist.c"

/* =========================================================================
 * Test Harness & Fixtures
 * ========================================================================= */
#define CHECK(cond)                                                          \
   do {                                                                      \
      if (!(cond)) {                                                         \
         fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__,  \
                 #cond);                                                     \
         exit(1);                                                            \
      }                                                                      \
   } while (0)

struct test_fixture {
   struct mock_pipe_screen screen;
   struct mock_pipe_context mctx;
   struct aurora_device dev;

   /* Sentinel CSO pointers */
   int cso_def_blend, cso_def_dsa, cso_no_depth_dsa, cso_def_rast, cso_empty_velems;
   int cso_vs, cso_ps, cso_gs, cso_hs, cso_ds, cso_cs;
   int cso_blend_custom, cso_dsa_custom, cso_rast_custom, cso_velems_custom;
   int cso_sampler;
   struct pipe_sampler_view srv_view_storage;
   int query_pq_storage;

   /* Driver objects */
   struct aurora_shader vs, ps, gs, hs, ds, cs;
   struct aurora_blend blend;
   struct aurora_dsa dsa;
   struct aurora_rast rast;
   struct aurora_velems velems;
   struct aurora_sampler sampler;
   struct aurora_query pred_query;

   struct aurora_resource cb_res, cb_cpu_res, srv_res, rtv_res, dsv_res;
   struct aurora_resource om_uav_res, cs_uav_res, so_res, vb_res, ib_res;
   struct aurora_resource dyn_buf_res;
   uint8_t cb_cpu_storage[64];

   struct aurora_srv srv;
   struct aurora_rtv rtv;
   struct aurora_dsv dsv;
   struct aurora_uav om_uav, cs_uav;
};

static struct pipe_resource *
make_pipe_res(struct pipe_screen *screen, unsigned width)
{
   struct pipe_resource *pr = calloc(1, sizeof(*pr));
   pipe_reference_init(&pr->reference, 1);
   pr->screen = screen;
   pr->target = PIPE_BUFFER;
   pr->width0 = width;
   pr->height0 = 1;
   pr->depth0 = 1;
   pr->array_size = 1;
   return pr;
}

static struct test_fixture *
fixture_create(void)
{
   struct test_fixture *f = calloc(1, sizeof(*f));
   CHECK(f != NULL);
   f->screen.base.resource_destroy = mock_resource_destroy;
   f->screen.mc = &f->mctx;

   struct pipe_context *p = &f->mctx.base;
   p->screen = &f->screen.base;
   p->bind_vs_state = mock_bind_vs;
   p->bind_fs_state = mock_bind_fs;
   p->bind_gs_state = mock_bind_gs;
   p->bind_tcs_state = mock_bind_tcs;
   p->bind_tes_state = mock_bind_tes;
   p->bind_compute_state = mock_bind_cs;
   p->bind_blend_state = mock_bind_blend;
   p->bind_depth_stencil_alpha_state = mock_bind_dsa;
   p->bind_rasterizer_state = mock_bind_rast;
   p->bind_vertex_elements_state = mock_bind_velems;
   p->set_blend_color = mock_set_blend_color;
   p->set_sample_mask = mock_set_sample_mask;
   p->set_stencil_ref = mock_set_stencil_ref;
   p->set_patch_vertices = mock_set_patch_vertices;
   p->set_constant_buffer = mock_set_constant_buffer;
   p->set_sampler_views = mock_set_sampler_views;
   p->bind_sampler_states = mock_bind_sampler_states;
   p->set_shader_images = mock_set_shader_images;
   p->set_shader_buffers = mock_set_shader_buffers;
   p->set_framebuffer_state = mock_set_framebuffer_state;
   p->set_viewport_states = mock_set_viewport_states;
   p->set_scissor_states = mock_set_scissor_states;
   p->create_stream_output_target = mock_create_so_target;
   p->stream_output_target_destroy = mock_so_target_destroy;
   p->set_stream_output_targets = mock_set_so_targets;
   p->set_vertex_buffers = mock_set_vertex_buffers;
   p->render_condition = mock_render_condition;
   p->draw_vbo = mock_draw_vbo;

   /* Match aurora_CreateDevice() initialization defaults */
   f->dev.interface_version = D3D11_1_DDI_INTERFACE_VERSION;
   f->dev.has_cl_build2 = true;
   f->dev.screen = &f->screen.base;
   f->dev.pctx = p;
   f->dev.sample_mask = 0xffffffffu;
   f->dev.pipe_prim = MESA_PRIM_TRIANGLES;
   f->dev.default_blend_cso = &f->cso_def_blend;
   f->dev.default_dsa_cso = &f->cso_def_dsa;
   f->dev.no_depth_dsa_cso = &f->cso_no_depth_dsa;
   f->dev.default_rast_cso = &f->cso_def_rast;
   f->dev.empty_velems_cso = &f->cso_empty_velems;

   aurora_bind_blend_locked(&f->dev, f->dev.default_blend_cso);
   aurora_bind_dsa_locked(&f->dev, f->dev.no_depth_dsa_cso);
   aurora_bind_rast_locked(&f->dev, f->dev.default_rast_cso);
   aurora_bind_velems_locked(&f->dev, f->dev.empty_velems_cso);
   p->set_sample_mask(p, f->dev.sample_mask);

   /* Populate test objects */
   f->vs.stage = MESA_SHADER_VERTEX;    f->vs.cso = &f->cso_vs;
   f->ps.stage = MESA_SHADER_FRAGMENT;  f->ps.cso = &f->cso_ps;
   f->gs.stage = MESA_SHADER_GEOMETRY;  f->gs.cso = &f->cso_gs;
   f->hs.stage = MESA_SHADER_TESS_CTRL; f->hs.cso = &f->cso_hs;
   f->ds.stage = MESA_SHADER_TESS_EVAL; f->ds.cso = &f->cso_ds;
   f->cs.stage = MESA_SHADER_COMPUTE;   f->cs.cso = &f->cso_cs;
   f->cs.info.ssbo_count = 1;
   f->cs.info.ssbo_map[0].kind = AURORA_SSBO_KIND_UAV;
   f->cs.info.ssbo_map[0].slot = 0;

   f->blend.cso = &f->cso_blend_custom;
   f->dsa.cso = &f->cso_dsa_custom;
   f->rast.cso = &f->cso_rast_custom;
   f->velems.count = 1;
   f->velems.cache[0].cso = &f->cso_velems_custom;
   f->velems.cache_count = 1;
   f->sampler.cso = &f->cso_sampler;
   f->pred_query.pq = (struct pipe_query *)&f->query_pq_storage;

   f->cb_res.dim = D3D10DDIRESOURCE_BUFFER;     f->cb_res.width = 256;     f->cb_res.prsrc = make_pipe_res(&f->screen.base, 256);
   f->cb_cpu_res.dim = D3D10DDIRESOURCE_BUFFER; f->cb_cpu_res.width = 64;  f->cb_cpu_res.cb_cpu = f->cb_cpu_storage; f->cb_cpu_res.cb_ver = 1; f->cb_cpu_res.cb_gpu_buf = make_pipe_res(&f->screen.base, 64);
   f->srv_res.dim = D3D10DDIRESOURCE_TEXTURE2D; f->srv_res.width = 64;     f->srv_res.prsrc = make_pipe_res(&f->screen.base, 64);
   f->rtv_res.dim = D3D10DDIRESOURCE_TEXTURE2D; f->rtv_res.width = 64;     f->rtv_res.prsrc = make_pipe_res(&f->screen.base, 64);
   f->dsv_res.dim = D3D10DDIRESOURCE_TEXTURE2D; f->dsv_res.width = 64;     f->dsv_res.prsrc = make_pipe_res(&f->screen.base, 64);
   f->om_uav_res.dim = D3D10DDIRESOURCE_TEXTURE2D; f->om_uav_res.width = 64; f->om_uav_res.prsrc = make_pipe_res(&f->screen.base, 64);
   f->cs_uav_res.dim = D3D10DDIRESOURCE_BUFFER; f->cs_uav_res.width = 128; f->cs_uav_res.prsrc = make_pipe_res(&f->screen.base, 128);
   f->so_res.dim = D3D10DDIRESOURCE_BUFFER;     f->so_res.width = 512;     f->so_res.prsrc = make_pipe_res(&f->screen.base, 512);
   f->vb_res.dim = D3D10DDIRESOURCE_BUFFER;     f->vb_res.width = 256;     f->vb_res.prsrc = make_pipe_res(&f->screen.base, 256);
   f->ib_res.dim = D3D10DDIRESOURCE_BUFFER;     f->ib_res.width = 128;     f->ib_res.prsrc = make_pipe_res(&f->screen.base, 128);
   f->dyn_buf_res.dim = D3D10DDIRESOURCE_BUFFER; f->dyn_buf_res.width = 128;

   f->srv.res = &f->srv_res;
   f->srv.view = &f->srv_view_storage;
   f->rtv.res = &f->rtv_res;
   f->dsv.res = &f->dsv_res;
   f->om_uav.res = &f->om_uav_res;
   f->om_uav.is_raw_or_struct = false;
   f->cs_uav.res = &f->cs_uav_res;
   f->cs_uav.is_raw_or_struct = true;
   return f;
}

static void
fixture_destroy(struct test_fixture *f)
{
   for (unsigned st = 0; st < AURORA_STAGE_COUNT; ++st)
      for (unsigned i = 0; i < AURORA_MAX_CBS; ++i)
         pipe_resource_reference(&f->dev.cbs[st][i].buffer, NULL);
   for (unsigned st = 0; st < MESA_SHADER_STAGES; ++st)
      for (unsigned i = 0; i < 16; ++i)
         pipe_resource_reference(&f->mctx.cbs[st][i].buffer, NULL);
   for (unsigned i = 0; i < AURORA_MAX_VBS; ++i) {
      pipe_resource_reference(&f->dev.vbs[i].buffer.resource, NULL);
      pipe_resource_reference(&f->mctx.vbs[i].buffer.resource, NULL);
   }
   for (unsigned i = 0; i < PIPE_MAX_SO_BUFFERS; ++i) {
      pipe_so_target_reference(&f->dev.so_targets[i], NULL);
      pipe_so_target_reference(&f->mctx.so_targets[i], NULL);
   }

   pipe_resource_reference(&f->cb_res.prsrc, NULL);
   pipe_resource_reference(&f->cb_cpu_res.cb_gpu_buf, NULL);
   pipe_resource_reference(&f->srv_res.prsrc, NULL);
   pipe_resource_reference(&f->rtv_res.prsrc, NULL);
   pipe_resource_reference(&f->dsv_res.prsrc, NULL);
   pipe_resource_reference(&f->om_uav_res.prsrc, NULL);
   pipe_resource_reference(&f->cs_uav_res.prsrc, NULL);
   pipe_resource_reference(&f->so_res.prsrc, NULL);
   pipe_resource_reference(&f->vb_res.prsrc, NULL);
   pipe_resource_reference(&f->ib_res.prsrc, NULL);
   CHECK(f->mctx.res_destroyed == 10u);
   free(f);
}

static void
assert_device_is_clear_state(struct test_fixture *f)
{
   struct aurora_device *d = &f->dev;
   struct mock_pipe_context *m = &f->mctx;

   /* Shaders across all 6 stages */
   CHECK(d->vs == NULL);
   CHECK(d->ps == NULL);
   CHECK(d->gs == NULL);
   CHECK(d->hs == NULL);
   CHECK(d->ds == NULL);
   CHECK(d->cs == NULL);
   CHECK(d->bound_vs_cso == NULL);
   CHECK(d->bound_fs_cso == NULL);
   CHECK(d->bound_gs_cso == NULL);
   CHECK(d->bound_cs_cso == NULL);
   CHECK(m->vs_cso == NULL);
   CHECK(m->fs_cso == NULL);
   CHECK(m->gs_cso == NULL);
   CHECK(m->tcs_cso == NULL);
   CHECK(m->tes_cso == NULL);
   CHECK(m->cs_cso == NULL);

   /* Per-stage CBs, SRVs, samplers, interfaces, images, SSBOs */
   for (unsigned st = 0; st < AURORA_STAGE_COUNT; ++st) {
      mesa_shader_stage mst = aurora_stage_to_mesa((enum aurora_stage)st);
      CHECK(d->iface_count[st] == 0u);
      CHECK(!d->iface_dirty[st]);
      CHECK(d->iface_ft[st][0] == 0u);
      CHECK(m->cbs[mst][AURORA_IFACE_CB_SLOT].buffer == NULL);
      CHECK(m->cbs[mst][AURORA_IFACE_CB_SLOT].user_buffer == NULL);

      CHECK(!d->cb_dirty[st]);
      for (unsigned i = 0; i < AURORA_MAX_CBS; ++i) {
         CHECK(d->cb_res[st][i] == NULL);
         CHECK(d->cb_off[st][i] == 0u);
         CHECK(d->cb_sz[st][i] == 0u);
         CHECK(d->cb_bound_ver[st][i] == 0u);
         CHECK(d->cbs[st][i].buffer == NULL);
         CHECK(d->cbs[st][i].user_buffer == NULL);
         CHECK(m->cbs[mst][i].buffer == NULL);
      }

      CHECK(d->max_srv_slot[st] == 0u);
      CHECK(d->bound_srv_count[st] == 0u);
      CHECK(!d->srv_dirty[st]);
      for (unsigned i = 0; i < AURORA_MAX_SRVS; ++i)
         CHECK(d->srvs[st][i] == NULL);
      for (unsigned i = 0; i < PIPE_MAX_SHADER_SAMPLER_VIEWS; ++i)
         CHECK(m->srvs[mst][i] == NULL);

      CHECK(d->max_sampler_slot[st] == 0u);
      CHECK(!d->sampler_dirty[st]);
      for (unsigned i = 0; i < AURORA_MAX_SAMPLERS; ++i) {
         CHECK(d->samplers[st][i] == NULL);
         CHECK(d->bound_sampler_csos[st][i] == NULL);
         CHECK(m->samplers[mst][i] == NULL);
      }

      CHECK(d->bound_img_count[st] == 0u);
      CHECK(!d->uav_dirty[st]);
      for (unsigned i = 0; i < AURORA_MAX_UAVS; ++i)
         CHECK(m->imgs[mst][i].resource == NULL);

      CHECK(d->bound_ssbo_count[st] == 0u);
      CHECK(!d->ssbo_dirty[st]);
      for (unsigned i = 0; i < AURORA_MAX_SSBOS; ++i)
         CHECK(m->ssbos[mst][i].buffer == NULL);
   }

   /* Render targets, DSV, OM & CS UAVs */
   CHECK(d->num_rtvs == 0u);
   for (unsigned i = 0; i < AURORA_MAX_RTVS; ++i)
      CHECK(d->rtvs[i] == NULL);
   CHECK(d->dsv == NULL);
   CHECK(d->fb_w == 0u && d->fb_h == 0u);
   CHECK(!d->fb_dirty);
   CHECK(m->fb.nr_cbufs == 0u && m->fb.zsbuf.texture == NULL);

   CHECK(!d->has_om_uavs);
   CHECK(d->om_uav_start == 0u && d->om_uav_count == 0u);
   for (unsigned i = 0; i < AURORA_MAX_UAVS; ++i) {
      CHECK(d->om_uavs[i] == NULL);
      CHECK(d->cs_uavs[i] == NULL);
   }

   /* Stream output targets */
   CHECK(d->num_so_targets == 0u);
   CHECK(m->num_so_targets == 0u);
   for (unsigned i = 0; i < PIPE_MAX_SO_BUFFERS; ++i) {
      CHECK(d->so_targets[i] == NULL);
      CHECK(m->so_targets[i] == NULL);
   }

   /* Vertex & index buffers, input layout, topology */
   CHECK(d->max_vb_slot == 0u);
   CHECK(!d->vb_dirty);
   CHECK(m->num_vbs == 0u);
   for (unsigned i = 0; i < AURORA_MAX_VBS; ++i) {
      CHECK(d->vbs[i].buffer.resource == NULL);
      CHECK(d->vb_strides[i] == 0u);
      CHECK(m->vbs[i].buffer.resource == NULL);
   }
   CHECK(d->ib_res == NULL);
   CHECK(d->ib_format == DXGI_FORMAT_UNKNOWN);
   CHECK(d->ib_offset == 0u);

   CHECK(d->velems == NULL);
   CHECK(!d->velems_dirty);
   CHECK(d->bound_velems_cso == d->empty_velems_cso);
   CHECK(m->velems_cso == d->empty_velems_cso);

   CHECK(d->topology == D3D10_DDI_PRIMITIVE_TOPOLOGY_UNDEFINED);
   CHECK(d->pipe_prim == MESA_PRIM_TRIANGLES);
   CHECK(d->patch_vertices == 0u);

   /* Viewports & scissor rects */
   CHECK(d->num_viewports == 0u);
   CHECK(d->viewports[0].scale[0] == 0.0f && d->viewports[0].scale[1] == 0.0f);
   CHECK(m->viewports[0].scale[0] == 0.0f && m->viewports[0].scale[1] == 0.0f);
   CHECK(d->num_scissors == 0u);
   CHECK(!d->scissor_dirty);
   CHECK(d->scissors[0].maxx == 0u && d->scissors[0].maxy == 0u);
   CHECK(m->scissors[0].maxx == 0u && m->scissors[0].maxy == 0u);

   /* Blend, DSA, Rasterizer, Predication */
   CHECK(d->blend == NULL);
   CHECK(d->bound_blend_cso == d->default_blend_cso);
   CHECK(m->blend_cso == d->default_blend_cso);
   if (d->blend_color_valid) {
      CHECK(d->blend_color.color[0] == 1.0f && d->blend_color.color[1] == 1.0f &&
            d->blend_color.color[2] == 1.0f && d->blend_color.color[3] == 1.0f);
      CHECK(m->blend_color.color[0] == 1.0f && m->blend_color.color[1] == 1.0f &&
            m->blend_color.color[2] == 1.0f && m->blend_color.color[3] == 1.0f);
   }
   CHECK(d->sample_mask == 0xffffffffu);
   CHECK(m->sample_mask == 0xffffffffu);

   CHECK(d->dsa == NULL);
   CHECK(d->bound_dsa_cso == d->no_depth_dsa_cso);
   CHECK(m->dsa_cso == d->no_depth_dsa_cso);
   CHECK(d->stencil_ref == 0u);
   CHECK(m->stencil_ref.ref_value[0] == 0u && m->stencil_ref.ref_value[1] == 0u);

   CHECK(d->rast == NULL);
   CHECK(d->bound_rast_cso == d->default_rast_cso);
   CHECK(m->rast_cso == d->default_rast_cso);

   CHECK(!d->predication_active);
   CHECK(m->pred_query == NULL);

   /* Reference counts back to 1 (no leaked references held by device/pctx) */
   CHECK(f->cb_res.prsrc->reference.count == 1);
   CHECK(f->cb_cpu_res.cb_gpu_buf->reference.count == 1);
   CHECK(f->vb_res.prsrc->reference.count == 1);
   CHECK(f->so_res.prsrc->reference.count == 1);
}

static void
bind_everything_via_ddi(struct test_fixture *f, D3D10DDI_HDEVICE hCtx,
                        const D3D11_1DDI_DEVICEFUNCS *fn)
{
   D3D10DDI_HSHADER hVS = { &f->vs }, hPS = { &f->ps }, hGS = { &f->gs };
   D3D10DDI_HSHADER hHS = { &f->hs }, hDS = { &f->ds }, hCS = { &f->cs };
   UINT iface_ids[2] = { 7u, 11u };

   fn->pfnVsSetShaderWithIfaces(hCtx, hVS, 2u, iface_ids, NULL);
   fn->pfnPsSetShader(hCtx, hPS);
   fn->pfnGsSetShader(hCtx, hGS);
   fn->pfnHsSetShader(hCtx, hHS);
   fn->pfnDsSetShader(hCtx, hDS);
   fn->pfnCsSetShader(hCtx, hCS);

   D3D10DDI_HRESOURCE cbs[2] = { { &f->cb_res }, { &f->cb_cpu_res } };
   fn->pfnVsSetConstantBuffers(hCtx, 0u, 2u, cbs, NULL, NULL);
   fn->pfnPsSetConstantBuffers(hCtx, 0u, 1u, cbs, NULL, NULL);
   fn->pfnGsSetConstantBuffers(hCtx, 0u, 1u, cbs, NULL, NULL);
   fn->pfnCsSetConstantBuffers(hCtx, 0u, 1u, cbs, NULL, NULL);

   D3D10DDI_HSHADERRESOURCEVIEW hSRV = { &f->srv };
   fn->pfnVsSetShaderResources(hCtx, 0u, 1u, &hSRV);
   fn->pfnPsSetShaderResources(hCtx, 0u, 1u, &hSRV);
   fn->pfnGsSetShaderResources(hCtx, 0u, 1u, &hSRV);
   fn->pfnCsSetShaderResources(hCtx, 0u, 1u, &hSRV);

   D3D10DDI_HSAMPLER hSam = { &f->sampler };
   fn->pfnVsSetSamplers(hCtx, 0u, 1u, &hSam);
   fn->pfnPsSetSamplers(hCtx, 0u, 1u, &hSam);
   fn->pfnGsSetSamplers(hCtx, 0u, 1u, &hSam);
   fn->pfnCsSetSamplers(hCtx, 0u, 1u, &hSam);

   D3D10DDI_HRENDERTARGETVIEW hRTV = { &f->rtv };
   D3D10DDI_HDEPTHSTENCILVIEW hDSV = { &f->dsv };
   D3D11DDI_HUNORDEREDACCESSVIEW hOmUAV = { &f->om_uav };
   D3D11DDI_HUNORDEREDACCESSVIEW hCsUAV = { &f->cs_uav };
   fn->pfnSetRenderTargets(hCtx, &hRTV, 1u, 0u, hDSV, &hOmUAV, NULL, 1u, 1u, 1u, 1u);
   fn->pfnCsSetUnorderedAccessViews(hCtx, 0u, 1u, &hCsUAV, NULL);

   D3D10DDI_HRESOURCE hSO = { &f->so_res };
   UINT so_off = 0u;
   fn->pfnSoSetTargets(hCtx, 1u, 0u, &hSO, &so_off);

   D3D10DDI_HRESOURCE hVB = { &f->vb_res };
   UINT vb_stride = 32u, vb_off = 16u;
   fn->pfnIaSetVertexBuffers(hCtx, 0u, 1u, &hVB, &vb_stride, &vb_off);
   D3D10DDI_HRESOURCE hIB = { &f->ib_res };
   fn->pfnIaSetIndexBuffer(hCtx, hIB, DXGI_FORMAT_R32_UINT, 8u);
   D3D10DDI_HELEMENTLAYOUT hLayout = { &f->velems };
   fn->pfnIaSetInputLayout(hCtx, hLayout);
   fn->pfnIaSetTopology(hCtx, D3D11_DDI_PRIMITIVE_TOPOLOGY_3_CONTROL_POINT_PATCHLIST);

   D3D10_DDI_VIEWPORT vp = { 0.0f, 0.0f, 1280.0f, 720.0f, 0.0f, 1.0f };
   fn->pfnSetViewports(hCtx, 1u, 0u, &vp);
   D3D10_DDI_RECT sc = { 10, 20, 640, 480 };
   fn->pfnSetScissorRects(hCtx, 1u, 0u, &sc);

   D3D10DDI_HBLENDSTATE hBlend = { &f->blend };
   FLOAT bf[4] = { 0.25f, 0.5f, 0.75f, 0.9f };
   fn->pfnSetBlendState(hCtx, hBlend, bf, 0x55u);
   D3D10DDI_HDEPTHSTENCILSTATE hDSA = { &f->dsa };
   fn->pfnSetDepthStencilState(hCtx, hDSA, 0x7au);
   D3D10DDI_HRASTERIZERSTATE hRast = { &f->rast };
   fn->pfnSetRasterizerState(hCtx, hRast);
   D3D10DDI_HQUERY hPred = { &f->pred_query };
   fn->pfnSetPredication(hCtx, hPred, TRUE);
}

/* Test 1: Command list binds GS + full pipeline state and draws; after
 * CommandListExecute, state must be cleared and a plain draw must run without GS. */
static void
test_cmdlist_gs_then_plain_draw(void)
{
   struct test_fixture *f = fixture_create();
   D3D10DDI_HDEVICE hDev = { &f->dev };

   struct aurora_deferred_ctx dc_mem;
   D3D11_1DDI_DEVICEFUNCS dc_fn;
   memset(&dc_fn, 0, sizeof(dc_fn));
   D3D11DDIARG_CREATEDEFERREDCONTEXT dc_args;
   memset(&dc_args, 0, sizeof(dc_args));
   dc_args.hDrvContext.pDrvPrivate = &dc_mem;
   dc_args.p11_1ContextFuncs = &dc_fn;
   aurora_CreateDeferredContext(hDev, &dc_args);

   D3D10DDI_HDEVICE hDC = { &dc_mem };
   bind_everything_via_ddi(f, hDC, &dc_fn);
   dc_fn.pfnDraw(hDC, 3u, 0u);
   dc_fn.pfnDispatch(hDC, 1u, 1u, 1u);

   struct aurora_command_list cl_mem;
   D3D11DDI_HCOMMANDLIST hCL = { &cl_mem };
   D3D11DDI_HRTCOMMANDLIST hRTCL = { NULL };
   D3D11DDIARG_CREATECOMMANDLIST cl_args = { .hDeferredContext = hDC };
   aurora_CreateCommandList(hDev, &cl_args, hCL, hRTCL);

   aurora_CommandListExecute(hDev, hCL);

   /* Verify the command list's own draw saw GS + full state */
   CHECK(f->mctx.draw_count == 1u);
   CHECK(f->mctx.draws[0].dev_gs == &f->gs);
   CHECK(f->mctx.draws[0].gs_cso == &f->cso_gs);
   CHECK(f->mctx.draws[0].tcs_cso == &f->cso_hs);
   CHECK(f->mctx.draws[0].tes_cso == &f->cso_ds);
   CHECK(f->mctx.draws[0].blend_cso == &f->cso_blend_custom);
   CHECK(f->mctx.draws[0].dsa_cso == &f->cso_dsa_custom);
   CHECK(f->mctx.draws[0].rast_cso == &f->cso_rast_custom);
   CHECK(f->mctx.draws[0].pred_query == f->pred_query.pq);
   CHECK(f->mctx.draws[0].num_so_targets == 1u);

   /* Verify complete clear-state immediately after CommandListExecute */
   assert_device_is_clear_state(f);
   CHECK(f->mctx.so_targets_destroyed == 1u);

   /* Now issue a plain draw on immediate context without calling GsSetShader(NULL) etc. */
   D3D10DDI_HSHADER hVS = { &f->vs }, hPS = { &f->ps };
   D3D10DDI_HRENDERTARGETVIEW hRTV = { &f->rtv };
   D3D10DDI_HDEPTHSTENCILVIEW hNullDSV = { NULL };
   D3D10_DDI_VIEWPORT vp = { 0.0f, 0.0f, 640.0f, 480.0f, 0.0f, 1.0f };
   aurora_VsSetShader(hDev, hVS);
   aurora_PsSetShader(hDev, hPS);
   aurora_SetRenderTargets(hDev, &hRTV, 1u, 0u, hNullDSV, NULL, NULL, 0u, 0u, 0u, 0u);
   aurora_SetViewports(hDev, 1u, 0u, &vp);
   aurora_IaSetTopology(hDev, D3D10_DDI_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
   aurora_Draw(hDev, 3u, 0u);

   CHECK(f->mctx.draw_count == 2u);
   CHECK(f->mctx.draws[1].dev_vs == &f->vs);
   CHECK(f->mctx.draws[1].dev_ps == &f->ps);
   CHECK(f->mctx.draws[1].dev_gs == NULL);
   CHECK(f->mctx.draws[1].gs_cso == NULL);
   CHECK(f->mctx.draws[1].tcs_cso == NULL);
   CHECK(f->mctx.draws[1].tes_cso == NULL);
   CHECK(f->mctx.draws[1].blend_cso == f->dev.default_blend_cso);
   CHECK(f->mctx.draws[1].dsa_cso == f->dev.no_depth_dsa_cso);
   CHECK(f->mctx.draws[1].rast_cso == f->dev.default_rast_cso);
   CHECK(f->mctx.draws[1].pred_query == NULL);
   CHECK(f->mctx.draws[1].num_so_targets == 0u);
   CHECK(f->mctx.draws[1].sample_mask == 0xffffffffu);
   CHECK(f->mctx.draws[1].stencil_ref.ref_value[0] == 0u);
   CHECK(f->mctx.draws[1].mode == MESA_PRIM_TRIANGLES);

   aurora_DestroyCommandList(hDev, hCL);
   dc_fn.pfnDestroyDevice(hDC);
   fixture_destroy(f);
}

/* Test 2: Empty command list MUST still transition immediate context to clear-state. */
static void
test_empty_cmdlist_clears_prior_state(void)
{
   struct test_fixture *f = fixture_create();
   D3D10DDI_HDEVICE hDev = { &f->dev };

   /* Bind full state directly on immediate context via an immediate-context table */
   D3D11_1DDI_DEVICEFUNCS ic_fn;
   memset(&ic_fn, 0, sizeof(ic_fn));
   ic_fn.pfnVsSetShaderWithIfaces = aurora_VsSetShaderWithIfaces;
   ic_fn.pfnPsSetShader = aurora_PsSetShader;
   ic_fn.pfnGsSetShader = aurora_GsSetShader;
   ic_fn.pfnHsSetShader = aurora_HsSetShader;
   ic_fn.pfnDsSetShader = aurora_DsSetShader;
   ic_fn.pfnCsSetShader = aurora_CsSetShader;
   ic_fn.pfnVsSetConstantBuffers = aurora_VsSetConstantBuffers11_1;
   ic_fn.pfnPsSetConstantBuffers = aurora_PsSetConstantBuffers11_1;
   ic_fn.pfnGsSetConstantBuffers = aurora_GsSetConstantBuffers11_1;
   ic_fn.pfnCsSetConstantBuffers = aurora_CsSetConstantBuffers11_1;
   ic_fn.pfnVsSetShaderResources = aurora_VsSetShaderResources;
   ic_fn.pfnPsSetShaderResources = aurora_PsSetShaderResources;
   ic_fn.pfnGsSetShaderResources = aurora_GsSetShaderResources;
   ic_fn.pfnCsSetShaderResources = aurora_CsSetShaderResources;
   ic_fn.pfnVsSetSamplers = aurora_VsSetSamplers;
   ic_fn.pfnPsSetSamplers = aurora_PsSetSamplers;
   ic_fn.pfnGsSetSamplers = aurora_GsSetSamplers;
   ic_fn.pfnCsSetSamplers = aurora_CsSetSamplers;
   ic_fn.pfnSetRenderTargets = aurora_SetRenderTargets;
   ic_fn.pfnCsSetUnorderedAccessViews = aurora_CsSetUAVs;
   ic_fn.pfnSoSetTargets = aurora_SoSetTargets;
   ic_fn.pfnIaSetVertexBuffers = aurora_IaSetVertexBuffers;
   ic_fn.pfnIaSetIndexBuffer = aurora_IaSetIndexBuffer;
   ic_fn.pfnIaSetInputLayout = aurora_IaSetInputLayout;
   ic_fn.pfnIaSetTopology = aurora_IaSetTopology;
   ic_fn.pfnSetViewports = aurora_SetViewports;
   ic_fn.pfnSetScissorRects = aurora_SetScissorRects;
   ic_fn.pfnSetBlendState = aurora_SetBlendState;
   ic_fn.pfnSetDepthStencilState = aurora_SetDepthStencilState;
   ic_fn.pfnSetRasterizerState = aurora_SetRasterizerState;
   ic_fn.pfnSetPredication = aurora_SetPredication;

   bind_everything_via_ddi(f, hDev, &ic_fn);
   aurora_Draw(hDev, 3u, 0u);
   aurora_Dispatch(hDev, 1u, 1u, 1u);
   CHECK(f->dev.gs == &f->gs);
   CHECK(f->dev.predication_active);

   /* Create an EMPTY command list (no commands recorded at all). */
   struct aurora_deferred_ctx dc_mem;
   D3D11_1DDI_DEVICEFUNCS dc_fn;
   memset(&dc_fn, 0, sizeof(dc_fn));
   D3D11DDIARG_CREATEDEFERREDCONTEXT dc_args;
   memset(&dc_args, 0, sizeof(dc_args));
   dc_args.hDrvContext.pDrvPrivate = &dc_mem;
   dc_args.p11_1ContextFuncs = &dc_fn;
   aurora_CreateDeferredContext(hDev, &dc_args);

   struct aurora_command_list empty_cl;
   D3D11DDI_HCOMMANDLIST hEmptyCL = { &empty_cl };
   D3D11DDI_HRTCOMMANDLIST hRTCL = { NULL };
   D3D11DDIARG_CREATECOMMANDLIST cl_args = { .hDeferredContext = { &dc_mem } };
   aurora_CreateCommandList(hDev, &cl_args, hEmptyCL, hRTCL);
   CHECK(empty_cl.cmd_head == NULL);

   /* Execute empty list: MUST clear all prior immediate-context state! */
   aurora_CommandListExecute(hDev, hEmptyCL);
   assert_device_is_clear_state(f);
   CHECK(f->mctx.so_targets_destroyed == 1u);

   /* Plain draw after empty list must run without prior GS/predication/SO. */
   D3D10DDI_HSHADER hVS = { &f->vs }, hPS = { &f->ps };
   aurora_VsSetShader(hDev, hVS);
   aurora_PsSetShader(hDev, hPS);
   aurora_Draw(hDev, 3u, 0u);
   CHECK(f->mctx.draw_count == 2u);
   CHECK(f->mctx.draws[1].dev_gs == NULL);
   CHECK(f->mctx.draws[1].gs_cso == NULL);
   CHECK(f->mctx.draws[1].pred_query == NULL);

   aurora_DestroyCommandList(hDev, hEmptyCL);
   dc_fn.pfnDestroyDevice((D3D10DDI_HDEVICE){ &dc_mem });
   fixture_destroy(f);
}

/* Test 3: Immediate-context state bound before CommandListExecute must NOT leak
 * INTO a command list's draws. */
static void
test_pre_replay_clear_prevents_ic_leak_into_cmdlist(void)
{
   struct test_fixture *f = fixture_create();
   D3D10DDI_HDEVICE hDev = { &f->dev };

   /* Bind GS, custom blend, and predication on immediate context. */
   aurora_GsSetShader(hDev, (D3D10DDI_HSHADER){ &f->gs });
   FLOAT bf[4] = { 0.1f, 0.2f, 0.3f, 0.4f };
   aurora_SetBlendState(hDev, (D3D10DDI_HBLENDSTATE){ &f->blend }, bf, 0x3u);
   aurora_SetPredication(hDev, (D3D10DDI_HQUERY){ &f->pred_query }, TRUE);

   /* Record a plain VS+PS draw on a deferred context (no GS/blend/predication calls). */
   struct aurora_deferred_ctx dc_mem;
   D3D11_1DDI_DEVICEFUNCS dc_fn;
   memset(&dc_fn, 0, sizeof(dc_fn));
   D3D11DDIARG_CREATEDEFERREDCONTEXT dc_args;
   memset(&dc_args, 0, sizeof(dc_args));
   dc_args.hDrvContext.pDrvPrivate = &dc_mem;
   dc_args.p11_1ContextFuncs = &dc_fn;
   aurora_CreateDeferredContext(hDev, &dc_args);

   D3D10DDI_HDEVICE hDC = { &dc_mem };
   dc_fn.pfnVsSetShader(hDC, (D3D10DDI_HSHADER){ &f->vs });
   dc_fn.pfnPsSetShader(hDC, (D3D10DDI_HSHADER){ &f->ps });
   dc_fn.pfnDraw(hDC, 3u, 0u);

   struct aurora_command_list cl_mem;
   D3D11DDI_HCOMMANDLIST hCL = { &cl_mem };
   D3D11DDIARG_CREATECOMMANDLIST cl_args = { .hDeferredContext = hDC };
   aurora_CreateCommandList(hDev, &cl_args, hCL, (D3D11DDI_HRTCOMMANDLIST){ NULL });

   aurora_CommandListExecute(hDev, hCL);

   /* The draw inside the command list must NOT have inherited IC's GS/blend/pred. */
   CHECK(f->mctx.draw_count == 1u);
   CHECK(f->mctx.draws[0].dev_vs == &f->vs);
   CHECK(f->mctx.draws[0].dev_ps == &f->ps);
   CHECK(f->mctx.draws[0].dev_gs == NULL);
   CHECK(f->mctx.draws[0].gs_cso == NULL);
   CHECK(f->mctx.draws[0].blend_cso == f->dev.default_blend_cso);
   CHECK(f->mctx.draws[0].sample_mask == 0xffffffffu);
   CHECK(f->mctx.draws[0].pred_query == NULL);

   /* And after CommandListExecute, state must be cleared. */
   assert_device_is_clear_state(f);

   aurora_DestroyCommandList(hDev, hCL);
   dc_fn.pfnDestroyDevice(hDC);
   fixture_destroy(f);
}

/* Test 4: Non-pipeline device state (pending clears, active OQ, counters,
 * cached default CSOs) must NOT be clobbered by clear-state. */
static void
test_non_pipeline_state_preserved(void)
{
   struct test_fixture *f = fixture_create();
   D3D10DDI_HDEVICE hDev = { &f->dev };

   f->dev.pending_clear_count = 2u;
   f->dev.active_oq = &f->pred_query;
   f->dev.so_draw_seq = 42u;
   f->dev.ps_draw_seq = 99u;
   f->dev.has_unflushed_work = true;

   struct aurora_command_list empty_cl;
   memset(&empty_cl, 0, sizeof(empty_cl));
   aurora_CommandListExecute(hDev, (D3D11DDI_HCOMMANDLIST){ &empty_cl });

   CHECK(f->dev.pending_clear_count == 2u);
   CHECK(f->dev.active_oq == &f->pred_query);
   CHECK(f->dev.so_draw_seq == 42u);
   CHECK(f->dev.ps_draw_seq == 99u);
   CHECK(f->dev.has_unflushed_work == true);
   CHECK(f->dev.default_blend_cso == &f->cso_def_blend);
   CHECK(f->dev.no_depth_dsa_cso == &f->cso_no_depth_dsa);
   CHECK(f->dev.default_rast_cso == &f->cso_def_rast);
   CHECK(f->dev.empty_velems_cso == &f->cso_empty_velems);

   fixture_destroy(f);
}

/* Test 5: Recycling a deferred context after dynamic resource Map(DISCARD)
 * must not leak dc->maps (verified under ASan/LSan). */
static void
test_recycle_deferred_context_maps_no_leak(void)
{
   struct test_fixture *f = fixture_create();
   D3D10DDI_HDEVICE hDev = { &f->dev };

   struct aurora_deferred_ctx dc_mem;
   D3D11_1DDI_DEVICEFUNCS dc_fn;
   memset(&dc_fn, 0, sizeof(dc_fn));
   D3D11DDIARG_CREATEDEFERREDCONTEXT dc_args;
   memset(&dc_args, 0, sizeof(dc_args));
   dc_args.hDrvContext.pDrvPrivate = &dc_mem;
   dc_args.p11_1ContextFuncs = &dc_fn;
   aurora_CreateDeferredContext(hDev, &dc_args);

   D3D10DDI_HDEVICE hDC = { &dc_mem };
   D3D10DDI_HRESOURCE hDyn = { &f->dyn_buf_res };
   D3D10DDI_MAPPED_SUBRESOURCE mapped;
   memset(&mapped, 0, sizeof(mapped));
   dc_fn.pfnDynamicResourceMapDiscard(hDC, hDyn, 0u, D3D10_DDI_MAP_WRITE_DISCARD, 0u, &mapped);
   CHECK(mapped.pData != NULL);
   memset(mapped.pData, 0xAB, 128u);
   dc_fn.pfnDynamicResourceUnmap(hDC, hDyn, 0u);
   CHECK(dc_mem.maps != NULL);
   struct aurora_dc_map_entry *saved_maps_ptr = dc_mem.maps;
   UINT saved_maps_cap = dc_mem.map_capacity;

   struct aurora_command_list cl1;
   D3D11DDI_HCOMMANDLIST hCL1 = { &cl1 };
   D3D11DDIARG_CREATECOMMANDLIST cl_args = { .hDeferredContext = hDC };
   aurora_CreateCommandList(hDev, &cl_args, hCL1, (D3D11DDI_HRTCOMMANDLIST){ NULL });

   /* Recycle deferred context and command list (Build-2 lifecycle); verify
    * dc->maps is preserved and reused rather than overwritten and leaked. */
   aurora_RecycleCommandList(hDev, hCL1);
   CHECK(aurora_RecycleCreateDeferredContext(hDev, &dc_args) == S_OK);
   CHECK(dc_mem.maps == saved_maps_ptr);
   CHECK(dc_mem.map_capacity == saved_maps_cap);
   CHECK(dc_mem.map_count == 0u);
   memset(&mapped, 0, sizeof(mapped));
   dc_fn.pfnDynamicResourceMapDiscard(hDC, hDyn, 0u, D3D10_DDI_MAP_WRITE_DISCARD, 0u, &mapped);
   CHECK(mapped.pData != NULL);
   dc_fn.pfnDynamicResourceUnmap(hDC, hDyn, 0u);

   CHECK(aurora_RecycleCreateCommandList(hDev, &cl_args, hCL1, (D3D11DDI_HRTCOMMANDLIST){ NULL }) == S_OK);

   aurora_RecycleDestroyCommandList(hDev, hCL1);
   dc_fn.pfnDestroyDevice(hDC);
   fixture_destroy(f);
}

/* Test 6: Repeated CommandListExecute + re-binding identical resources afterwards
 * cleanly re-emits bindings to Gallium (no stale cache hit skipping set_*). */
static void
test_repeated_execute_and_rebind_same_resources(void)
{
   struct test_fixture *f = fixture_create();
   D3D10DDI_HDEVICE hDev = { &f->dev };

   struct aurora_deferred_ctx dc_mem;
   D3D11_1DDI_DEVICEFUNCS dc_fn;
   memset(&dc_fn, 0, sizeof(dc_fn));
   D3D11DDIARG_CREATEDEFERREDCONTEXT dc_args;
   memset(&dc_args, 0, sizeof(dc_args));
   dc_args.hDrvContext.pDrvPrivate = &dc_mem;
   dc_args.p11_1ContextFuncs = &dc_fn;
   aurora_CreateDeferredContext(hDev, &dc_args);

   D3D10DDI_HDEVICE hDC = { &dc_mem };
   bind_everything_via_ddi(f, hDC, &dc_fn);
   dc_fn.pfnDraw(hDC, 3u, 0u);

   struct aurora_command_list cl_mem;
   D3D11DDI_HCOMMANDLIST hCL = { &cl_mem };
   D3D11DDIARG_CREATECOMMANDLIST cl_args = { .hDeferredContext = hDC };
   aurora_CreateCommandList(hDev, &cl_args, hCL, (D3D11DDI_HRTCOMMANDLIST){ NULL });

   /* Execute same immutable command list twice */
   aurora_CommandListExecute(hDev, hCL);
   assert_device_is_clear_state(f);
   aurora_CommandListExecute(hDev, hCL);
   assert_device_is_clear_state(f);
   CHECK(f->mctx.draw_count == 2u);
   CHECK(f->mctx.draws[0].dev_gs == &f->gs);
   CHECK(f->mctx.draws[1].dev_gs == &f->gs);

   /* Re-bind the exact same CB/sampler/blend/DSA/rast/VB on IC after clear-state */
   unsigned prev_vs_cb0_binds = f->mctx.cb_bind_calls[MESA_SHADER_VERTEX][0];
   D3D10DDI_HRESOURCE hCB = { &f->cb_res };
   aurora_VsSetConstantBuffers10(hDev, 0u, 1u, &hCB);
   CHECK(f->mctx.cb_bind_calls[MESA_SHADER_VERTEX][0] == prev_vs_cb0_binds + 1u);
   CHECK(f->mctx.cbs[MESA_SHADER_VERTEX][0].buffer == f->cb_res.prsrc);

   aurora_VsSetShader(hDev, (D3D10DDI_HSHADER){ &f->vs });
   aurora_PsSetShader(hDev, (D3D10DDI_HSHADER){ &f->ps });
   aurora_Draw(hDev, 3u, 0u);
   CHECK(f->mctx.draw_count == 3u);
   CHECK(f->mctx.draws[2].dev_gs == NULL);
   CHECK(f->mctx.draws[2].gs_cso == NULL);

   aurora_DestroyCommandList(hDev, hCL);
   dc_fn.pfnDestroyDevice(hDC);
   fixture_destroy(f);
}

int
main(void)
{
   test_cmdlist_gs_then_plain_draw();
   test_empty_cmdlist_clears_prior_state();
   test_pre_replay_clear_prevents_ic_leak_into_cmdlist();
   test_non_pipeline_state_preserved();
   test_recycle_deferred_context_maps_no_leak();
   test_repeated_execute_and_rebind_same_resources();
   printf("test_cmdlist_clear_state: all 6 tests PASSED\n");
   return 0;
}
