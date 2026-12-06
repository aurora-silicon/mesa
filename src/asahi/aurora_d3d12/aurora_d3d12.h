/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * Native Windows WDDM 2.1 Direct3D 12 User-Mode Driver (AuroraD3D12.dll)
 * backed in-process by Honeykrisp (libhk) + MIT dxil-spirv on Apple Silicon
 * AGX3+ GPUs (G15C / G17G / G18G) sharing the D3D12 runtime's WDDM VM.
 */
#pragma once

#define WIN32_NO_STATUS
#include <windows.h>
#undef WIN32_NO_STATUS
#include <ntstatus.h>

#define _D3D12_CONSTANTS
#define _D3D12DDI_CONSTANTS
#include <d3d12umddi.h>
#include <dxgiddi.h>

#include <stdbool.h>
#include <stdint.h>
#include <stddef.h>

#include "hk_device.h"
#include "hk_device_memory.h"
#include "hk_instance.h"
#include "hk_physical_device.h"
#include "hk_queue.h"
#include "hk_entrypoints.h"
#include "agx_device_d3dkmt.h"
#include "agx_d3dkmt_bridge.h"

#define AURORA_GPU_BRIDGE_API
#include "aurora_gpu_bridge.h"

/* =========================================================================
 * Wire-compatible structs matching AppleAgxWddm KMD contract (agxw_contract.h)
 * ========================================================================= */
#define AURORA_AGXW_IDENTITY_MAGIC  0x57584741u /* 'AGXW' */
#define AURORA_AGXW_ALLOC_VERSION   1u
#define AURORA_AGXW_RES_VERSION     1u

#define AURORA_AGXW_ALLOC_WRITEBACK      (1u << 0)
#define AURORA_AGXW_ALLOC_VM_PRIVATE     (1u << 1)
#define AURORA_AGXW_ALLOC_SHAREABLE      (1u << 2)
#define AURORA_AGXW_ALLOC_NO_CPU_MAP     (1u << 4)
#define AURORA_AGXW_ALLOC_PRIMARY        (1u << 5)
#define AURORA_AGXW_ALLOC_PITCH_ALIGN128 (1u << 6)
#define AURORA_AGXW_ALLOC_DIRECT_SCANOUT (1u << 9)
#define AURORA_AGXW_ALLOC_LINEAR_TIGHT   (1u << 10)

#define AURORA_AGXW_STD_DESC_TAG        UINT64_C(0xa7)
#define AURORA_AGXW_STD_DESC_BUF_TAG    UINT64_C(0xa8)
#define AURORA_AGXW_STD_DESC_DIM_MASK   UINT32_C(0x000fffff)

struct aurora_d3d12_agxw_identity {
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

struct aurora_agxw_context_private {
   uint32_t version;
   uint32_t struct_size;
   uint32_t priority;
   uint32_t flags;
   uint64_t usc_exec_base;
};

#define AURORA_AGXW_CONTEXT_PRIVATE_VERSION    1u
#define AURORA_AGXW_PRIORITY_MEDIUM            1u
#define AURORA_AGXW_CONTEXT_FLAG_VA_INTERLOCK  0x00000001u
#define AURORA_AGXW_VM_USER_START              UINT64_C(0x0000000100000000)
#define AURORA_AGXW_42BIT_USC_EXEC_BASE        UINT64_C(0x0000004c00000000)

struct aurora_d3d12_alloc_private {
   uint32_t version;
   uint32_t struct_size;
   uint64_t size;
   uint32_t flags;
   uint32_t align_log2;
   uint64_t reserved;
};

struct aurora_d3d12_resource_private {
   uint32_t version;
   uint32_t struct_size;
   uint32_t allocation_count;
   uint32_t reserved;
};

/* =========================================================================
 * Limits & Descriptor Encoding
 * ========================================================================= */
#define AURORA_D3D12_DESCRIPTOR_SIZE      128u
#define AURORA_D3D12_MAX_ROOT_PARAMS      64u
#define AURORA_D3D12_MAX_ROOT_DWORDS      64u
#define AURORA_D3D12_MAX_RTVS             8u
#define AURORA_D3D12_MAX_VBS              16u
#define AURORA_D3D12_MAX_VIEWPORTS        16u
#define AURORA_D3D12_MAX_SCISSORS         16u
#define AURORA_D3D12_MAX_CMD_ALLOC_POOLS  8u
#define AURORA_D3D12_GPU_DESC_BASE        UINT64_C(0xD312000000000000)

/* =========================================================================
 * Forward declarations
 * ========================================================================= */
struct aurora_d3d12_adapter;
struct aurora_d3d12_device;
struct aurora_d3d12_heap;
struct aurora_d3d12_resource;
struct aurora_d3d12_queue;
struct aurora_d3d12_cmdalloc;
struct aurora_d3d12_cmdlist;
struct aurora_d3d12_fence;
struct aurora_d3d12_desc_heap;
struct aurora_d3d12_rootsig;
struct aurora_d3d12_shader;
struct aurora_d3d12_pso;

/* =========================================================================
 * Adapter & Device
 * ========================================================================= */
struct aurora_d3d12_adapter {
   D3D12DDI_HRTADAPTER rt_adapter;
   D3DDDI_ADAPTERCALLBACKS callbacks;
   struct aurora_d3d12_agxw_identity identity;
   bool has_identity;
   uint64_t negotiated_ddi_version;
   D3D12DDI_HRTTABLE cmdlist_rt_table[4];
};

struct aurora_d3d12_device {
   struct aurora_d3d12_adapter *adapter;
   D3D12DDI_HRTDEVICE rt_device;
   D3DDDI_DEVICECALLBACKS kt_callbacks;
   D3DDDI_DEVICECALLBACKS bridge_kt_callbacks;
   D3D12DDI_CORELAYER_DEVICECALLBACKS_0022 rt_callbacks;

   volatile long bridge_alive;
   volatile long bridge_in_flight;
   AuroraGpuBridge bridge;

   /* In-process Honeykrisp Vulkan objects sharing this device's WDDM VM. */
   VkInstance vk_instance;
   VkPhysicalDevice vk_pdev;
   VkDevice vk_device;
   VkQueue vk_queue;
   const struct vk_instance_dispatch_table *vki;
   const struct vk_device_dispatch_table *vkt;
   uint32_t vk_queue_family;
   uint32_t mem_type_local_import;
   uint32_t mem_type_device;
   uint32_t mem_type_upload;
   uint32_t mem_type_readback;
   bool hk_ready;
   bool hk_using_rt_bridge;

   /* Default paging queue created lazily for D3D12Core trampolines */
   D3DKMT_HANDLE default_paging_queue;
   D3DKMT_HANDLE default_paging_sync;
   VOID *default_paging_fence_cpu_va;

   /* Resource lookup table (GPU VA -> resource, plus lock). */
   SRWLOCK res_lock;
   struct aurora_d3d12_resource *res_list;

   /* Serialization lock for Honeykrisp queue submissions & descriptor ops. */
   SRWLOCK queue_lock;

   /* Shared empty descriptor set layout, default sampler + pipeline cache. */
   VkDescriptorSetLayout empty_dsl;
   VkSampler default_sampler;
   VkPipelineCache pipeline_cache;
   VkDescriptorPool fallback_desc_pool;
};

/* =========================================================================
 * Heaps & Resources
 * ========================================================================= */
struct aurora_d3d12_heap {
   struct aurora_d3d12_device *dev;
   D3D12DDIARG_CREATEHEAP_0001 desc;
   D3DKMT_HANDLE km_alloc;
   D3DKMT_HANDLE km_resource;
   HANDLE rt_alloc_resource;
   uint64_t gpu_va;
   uint64_t size;
   uint32_t kmd_flags;
   bool owns_km_alloc;
   bool is_primary;
   void *cpu_ptr;
   LONG map_count;

   /* Zero-copy Honeykrisp backing for this WDDM allocation. */
   VkDeviceMemory vk_mem;
   VkBuffer vk_buffer; /* Whole-heap linear buffer for copies & buffer views */
   struct agx_bo *agx_bo;
};

struct aurora_d3d12_resource {
   struct aurora_d3d12_device *dev;
   struct aurora_d3d12_heap *heap; /* Committed owns its heap; placed borrows */
   struct aurora_d3d12_resource *next;
   D3D12DDI_HRTRESOURCE rt_resource;
   D3D12DDIARG_CREATERESOURCE_0003 desc;
   uint64_t heap_offset;
   uint64_t size;
   uint64_t gpu_va;
   uint32_t row_pitch;
   uint32_t slice_pitch;
   D3DKMT_HANDLE km_alloc;
   bool is_primary;
   bool is_buffer;
   bool is_placed;
   bool is_reserved;

   /* Honeykrisp objects bound to this resource's memory. */
   VkBuffer vk_buffer;
   VkImage vk_image;
   VkFormat vk_format;
   VkImageLayout current_layout;
};

/* =========================================================================
 * Descriptors (64 bytes per slot, host-side + GPU VA / VkImageView cache)
 * ========================================================================= */
enum aurora_d3d12_desc_kind {
   AURORA_DESC_EMPTY = 0,
   AURORA_DESC_CBV = 1,
   AURORA_DESC_SRV = 2,
   AURORA_DESC_UAV = 3,
   AURORA_DESC_SAMPLER = 4,
   AURORA_DESC_RTV = 5,
   AURORA_DESC_DSV = 6,
};

struct aurora_d3d12_descriptor {
   uint32_t kind;
   uint32_t format; /* DXGI_FORMAT */
   uint64_t gpu_va; /* CBV/Buffer VA */
   uint64_t byte_offset;
   uint64_t byte_size;
   uint32_t stride; /* Structured buffer stride */
   uint32_t dimension;
   struct aurora_d3d12_resource *res;
   VkImageView vk_image_view;
   VkBufferView vk_buffer_view;
   VkSampler vk_sampler;
   uint32_t mip_slice;
   uint32_t first_array_slice;
   uint32_t array_size;
   uint32_t is_raw;
   uint8_t pad[40];
};
_Static_assert(sizeof(struct aurora_d3d12_descriptor) == AURORA_D3D12_DESCRIPTOR_SIZE,
               "descriptor slot must match AURORA_D3D12_DESCRIPTOR_SIZE");

struct aurora_d3d12_desc_heap {
   struct aurora_d3d12_device *dev;
   D3D12DDI_DESCRIPTOR_HEAP_TYPE type;
   D3D12DDI_DESCRIPTOR_HEAP_FLAGS flags;
   uint32_t num_descriptors;
   struct aurora_d3d12_descriptor *slots;
   uint64_t gpu_base;
};

/* =========================================================================
 * Root Signature, Shaders, State Objects & PSOs
 * ========================================================================= */
struct aurora_d3d12_element_layout {
   uint32_t count;
   D3D12DDIARG_INPUT_ELEMENT_DESC *elements;
};

struct aurora_d3d12_blend_state {
   D3D12DDI_BLEND_DESC_0010 desc;
};

struct aurora_d3d12_depth_stencil_state {
   D3D12DDI_DEPTH_STENCIL_DESC_0025 desc;
};

struct aurora_d3d12_rasterizer_state {
   D3D12DDI_RASTERIZER_DESC_0010 desc;
};

struct aurora_d3d12_root_param {
   D3D12DDI_ROOT_PARAMETER_TYPE type;
   D3D12DDI_SHADER_VISIBILITY visibility;
   uint32_t shader_register;
   uint32_t register_space;
   uint32_t num_32bit_values;
   uint32_t push_offset_dwords;
   uint32_t num_ranges;
   D3D12DDI_DESCRIPTOR_RANGE_0013 *ranges;
};

struct aurora_d3d12_rootsig {
   struct aurora_d3d12_device *dev;
   uint32_t num_params;
   struct aurora_d3d12_root_param *params;
   uint32_t num_static_samplers;
   D3D12DDI_STATIC_SAMPLER *static_samplers;
   VkSampler *static_vk_samplers;
   D3D12DDI_ROOT_SIGNATURE_FLAGS flags;
   uint32_t push_constant_bytes;
};

#define AURORA_D3D12_MAX_PSO_BINDINGS 128u

struct aurora_d3d12_pso_binding {
   uint32_t vk_binding;
   VkDescriptorType vk_type;
   uint32_t count;
   uint32_t root_param_idx;     /* UINT32_MAX if static sampler */
   uint32_t table_offset;       /* UINT32_MAX if root descriptor */
   int32_t static_sampler_idx;  /* >= 0 if static sampler */
   uint32_t reg_space;
   uint32_t reg_index;
   uint32_t range_type;         /* D3D12DDI_DESCRIPTOR_RANGE_TYPE */
   VkShaderStageFlags stages;
};

enum aurora_d3d12_shader_stage {
   AURORA_STAGE_VS = 0,
   AURORA_STAGE_PS = 1,
   AURORA_STAGE_GS = 2,
   AURORA_STAGE_HS = 3,
   AURORA_STAGE_DS = 4,
   AURORA_STAGE_CS = 5,
};

struct aurora_d3d12_shader {
   struct aurora_d3d12_device *dev;
   enum aurora_d3d12_shader_stage stage;
   void *bytecode;
   size_t bytecode_size;
   bool is_dxil;
   uint32_t num_input_elems;
   uint32_t num_output_elems;
};

struct aurora_d3d12_pso {
   struct aurora_d3d12_device *dev;
   bool is_compute;
   struct aurora_d3d12_rootsig *rootsig;
   struct aurora_d3d12_shader *cs;
   struct aurora_d3d12_shader *vs;
   struct aurora_d3d12_shader *ps;
   struct aurora_d3d12_element_layout *input_layout;
   struct aurora_d3d12_blend_state *blend;
   struct aurora_d3d12_depth_stencil_state *ds;
   struct aurora_d3d12_rasterizer_state *rast;
   D3D12DDI_PRIMITIVE_TOPOLOGY_TYPE topology_type;
   uint32_t num_rtvs;
   DXGI_FORMAT rtv_formats[AURORA_D3D12_MAX_RTVS];
   DXGI_FORMAT dsv_format;
   uint32_t sample_count;
   uint32_t sample_mask;
   uint32_t push_constant_bytes;
   uint32_t num_bindings;
   struct aurora_d3d12_pso_binding bindings[AURORA_D3D12_MAX_PSO_BINDINGS];
   VkShaderModule vk_cs;
   VkShaderModule vk_vs;
   VkShaderModule vk_ps;
   VkDescriptorSetLayout vk_dsl;
   VkPipelineLayout vk_layout;
   VkPipeline vk_pipeline;
};

/* =========================================================================
 * Command Allocator, Command List, Command Queue, Fence, Query Heap
 * ========================================================================= */
struct aurora_d3d12_queue {
   struct aurora_d3d12_device *dev;
   D3D12DDI_HRTCOMMANDQUEUE rt_queue;
   D3D12DDI_COMMAND_QUEUE_FLAGS flags;
   HANDLE wddm_ctx_handle;     /* From p12UMCallbacks->pfnCreateContextVirtualCb */
   D3DKMT_HANDLE wddm_km_ctx;  /* KMT handle if exposed */
   bool has_wddm_ctx;
};

struct aurora_d3d12_fence {
   struct aurora_d3d12_device *dev;
   D3D12DDI_FENCE desc;
};

struct aurora_d3d12_cmdalloc {
   struct aurora_d3d12_device *dev;
   D3D12DDI_COMMAND_LIST_TYPE type;
   VkCommandPool vk_pool;
   VkDescriptorPool vk_desc_pool;
};

struct aurora_d3d12_root_binding {
   uint32_t kind; /* 0=none, 1=constants, 2=gpu_va, 3=table */
   uint64_t gpu_va;
   uint32_t constants[16];
   uint32_t num_constants;
};

struct aurora_d3d12_cmdlist {
   struct aurora_d3d12_device *dev;
   D3D12DDI_HRTCOMMANDLIST rt_cmdlist;
   D3D12DDI_COMMAND_LIST_TYPE type;
   struct aurora_d3d12_cmdalloc *alloc;
   VkCommandBuffer vk_cmd;
   bool recording;
   bool in_render_pass;
   bool has_commands;

   /* Active bound state */
   struct aurora_d3d12_pso *pso;
   struct aurora_d3d12_rootsig *gfx_rs;
   struct aurora_d3d12_rootsig *cs_rs;
   struct aurora_d3d12_desc_heap *cbv_heap;
   struct aurora_d3d12_desc_heap *sampler_heap;
   struct aurora_d3d12_root_binding gfx_roots[AURORA_D3D12_MAX_ROOT_PARAMS];
   struct aurora_d3d12_root_binding cs_roots[AURORA_D3D12_MAX_ROOT_PARAMS];

   /* Render target & dynamic state */
   struct aurora_d3d12_descriptor rtvs[AURORA_D3D12_MAX_RTVS];
   uint32_t num_rtvs;
   struct aurora_d3d12_descriptor dsv;
   bool has_dsv;
   D3D12DDI_PRIMITIVE_TOPOLOGY topology;
   D3D12DDI_VIEWPORT viewports[AURORA_D3D12_MAX_VIEWPORTS];
   uint32_t num_viewports;
   D3D12DDI_RECT scissors[AURORA_D3D12_MAX_SCISSORS];
   uint32_t num_scissors;
   float blend_factor[4];
   uint32_t stencil_ref;
   D3D12DDI_VERTEX_BUFFER_VIEW vbs[AURORA_D3D12_MAX_VBS];
   uint32_t vb_mask;
   D3D12DDI_INDEX_BUFFER_VIEW ib;
   bool has_ib;

   /* Track pending clear colors if ClearRTV is called outside render pass */
   bool gfx_state_dirty;
};

struct aurora_d3d12_query_heap {
   struct aurora_d3d12_device *dev;
   D3D12DDI_QUERY_HEAP_TYPE type;
   uint32_t count;
   VkQueryPool vk_pool;
};

struct aurora_d3d12_cmd_sig {
   struct aurora_d3d12_device *dev;
   uint32_t byte_stride;
   uint32_t num_args;
   D3D12DDI_INDIRECT_ARGUMENT_DESC *args;
};

/* =========================================================================
 * Logging & Cross-Module Helpers
 * ========================================================================= */
void aurora_d3d12_log(const char *fmt, ...);

/* Format table (aurora_d3d12_format.c) */
VkFormat aurora_d3d12_dxgi_to_vk_format(DXGI_FORMAT fmt);
uint32_t aurora_d3d12_format_bpp(DXGI_FORMAT fmt);
bool aurora_d3d12_format_is_depth_stencil(DXGI_FORMAT fmt);
bool aurora_d3d12_format_is_compressed(DXGI_FORMAT fmt);
void APIENTRY aurora_d3d12_CheckFormatSupport(D3D12DDI_HDEVICE hDevice,
                                              DXGI_FORMAT Format,
                                              UINT *pFormatSupport);
void APIENTRY aurora_d3d12_CheckMultisampleQualityLevels(
   D3D12DDI_HDEVICE hDevice, DXGI_FORMAT Format, UINT SampleCount,
   D3D12DDI_MULTISAMPLE_QUALITY_LEVEL_FLAGS Flags, UINT *pNumQualityLevels);
void APIENTRY aurora_d3d12_GetMipPacking(D3D12DDI_HDEVICE hDevice,
                                         D3D12DDI_HRESOURCE hTiledResource,
                                         UINT *pNumPackedMips,
                                         UINT *pNumTilesForPackedMips);

/* Memory / Heaps / Resources (aurora_d3d12_memory.c) */
struct aurora_d3d12_resource *aurora_d3d12_find_resource_by_va(
   struct aurora_d3d12_device *dev, uint64_t gpu_va, uint64_t *out_offset);
void aurora_d3d12_fill_memory_funcs(D3D12DDI_DEVICE_FUNCS_CORE_0025 *f);

/* Descriptor heap / view helpers (aurora_d3d12_descriptors.c) */
struct aurora_d3d12_descriptor *aurora_d3d12_resolve_gpu_desc(
   struct aurora_d3d12_desc_heap *heap, uint64_t gpu_handle);
VkSampler aurora_d3d12_create_vk_sampler(struct aurora_d3d12_device *dev,
                                         const D3D12DDI_SAMPLER_DESC *desc);
void aurora_d3d12_fill_descriptor_funcs(D3D12DDI_DEVICE_FUNCS_CORE_0025 *f);

/* Shaders, Root Signatures, State Objects & PSOs (aurora_d3d12_shader.c) */
void aurora_d3d12_fill_shader_pso_funcs(D3D12DDI_DEVICE_FUNCS_CORE_0025 *f);

/* Command Allocators & Command Lists (aurora_d3d12_cmdlist.c) */
void aurora_d3d12_fill_cmdalloc_funcs(D3D12DDI_DEVICE_FUNCS_CORE_0025 *f);
void aurora_d3d12_fill_cmdlist_table(D3D12DDI_COMMAND_LIST_FUNCS_3D_0025 *f);

/* Queues, Fences, Queries, Command Signatures & DXGI (aurora_d3d12_queue.c) */
void aurora_d3d12_fill_queue_device_funcs(D3D12DDI_DEVICE_FUNCS_CORE_0025 *f);
void aurora_d3d12_fill_queue_table(D3D12DDI_COMMAND_QUEUE_FUNCS_CORE_0001 *f);
HRESULT aurora_d3d12_fill_dxgi_table(void *pTable, SIZE_T tableSize);
