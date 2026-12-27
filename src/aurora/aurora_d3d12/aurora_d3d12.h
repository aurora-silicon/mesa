/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * Native Windows WDDM 2.x Direct3D 12 User-Mode Driver (AuroraD3D12.dll)
 * backed in-process by Honeykrisp (libhk, Vulkan 1.4) + MIT dxil-spirv on
 * Apple Silicon AGX2/AGX3+ GPUs sharing the D3D12 runtime's WDDM VM.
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
#include "agx_d3dkmt_core.h"
#include "agx_d3dkmt_bridge.h"

#define AURORA_GPU_BRIDGE_API
#include "aurora_gpu_bridge.h"
#include "aurora_d3d12_ww_track.h"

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
#define AURORA_AGXW_ALLOC_DIRECT_SCANOUT   (1u << 9)
#define AURORA_AGXW_ALLOC_LINEAR_TIGHT     (1u << 10)
#define AURORA_AGXW_ALLOC_EXPLICIT_CPU_SYNC (1u << 11)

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
#define AURORA_AGXW_42BIT_USC_EXEC_BASE        UINT64_C(0x0000010000000000)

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
#define AURORA_D3D12_MAX_VBS              32u
#define AURORA_D3D12_MAX_VIEWPORTS        16u
#define AURORA_D3D12_MAX_SCISSORS         16u
#define AURORA_D3D12_MAX_SO_TARGETS       4u
#define AURORA_D3D12_MAX_PSO_BINDINGS     256u
#define AURORA_D3D12_MAX_QUEUES_PER_FAM   8u
#define AURORA_D3D12_MAX_DSV_VARIANTS     32u
#define AURORA_D3D12_MAX_BINDLESS_COUNT   131072u
#define AURORA_D3D12_MAX_BINDLESS_SETS    15u
#define AURORA_D3D12_BINDLESS_THRESHOLD   256u
#define AURORA_D3D12_GPU_DESC_BASE        UINT64_C(0xD312000000000000)
#define AURORA_ROOT_PARAM_DIRECT_HEAP     (UINT32_MAX - 1u)

enum aurora_d3d12_bindless_slot {
   AURORA_BINDLESS_UBO           = 0,
   AURORA_BINDLESS_SSBO          = 1,
   AURORA_BINDLESS_SAMPLED_IMAGE = 2,
   AURORA_BINDLESS_STORAGE_IMAGE = 3,
   AURORA_BINDLESS_SAMPLER       = 4,
   AURORA_BINDLESS_UTB           = 5,
   AURORA_BINDLESS_STB           = 6,
   AURORA_BINDLESS_ACCEL         = 7,
   AURORA_BINDLESS_SLOT_COUNT    = 8,
};

static inline int
aurora_d3d12_bindless_slot_for_type(VkDescriptorType t)
{
   switch (t) {
   case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
      return AURORA_BINDLESS_UBO;
   case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
      return AURORA_BINDLESS_SSBO;
   case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
      return AURORA_BINDLESS_SAMPLED_IMAGE;
   case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
      return AURORA_BINDLESS_STORAGE_IMAGE;
   case VK_DESCRIPTOR_TYPE_SAMPLER:
      return AURORA_BINDLESS_SAMPLER;
   case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
      return AURORA_BINDLESS_UTB;
   case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
      return AURORA_BINDLESS_STB;
   case VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR:
      return AURORA_BINDLESS_ACCEL;
   default:
      return -1;
   }
}

/* Queue family classes */
enum aurora_d3d12_qclass {
   AURORA_QCLASS_DIRECT       = 0,
   AURORA_QCLASS_COMPUTE      = 1,
   AURORA_QCLASS_COPY         = 2,
   AURORA_QCLASS_VIDEO_DECODE = 3,
   AURORA_QCLASS_VIDEO_ENCODE = 4,
   AURORA_QCLASS_COUNT        = 5,
};

static inline enum aurora_d3d12_qclass
aurora_d3d12_queue_flags_to_qclass(D3D12DDI_COMMAND_QUEUE_FLAGS flags)
{
   if (flags & D3D12DDI_COMMAND_QUEUE_FLAG_0022_VIDEO_DECODE)
      return AURORA_QCLASS_VIDEO_DECODE;
   if (flags & D3D12DDI_COMMAND_QUEUE_FLAG_0053_VIDEO_ENCODE)
      return AURORA_QCLASS_VIDEO_ENCODE;
   /* Priority order: DIRECT queues set 3D|COMPUTE|COPY, COMPUTE sets COMPUTE|COPY. */
   if (flags & D3D12DDI_COMMAND_QUEUE_FLAG_3D)
      return AURORA_QCLASS_DIRECT;
   if (flags & D3D12DDI_COMMAND_QUEUE_FLAG_COMPUTE)
      return AURORA_QCLASS_COMPUTE;
   if (flags & D3D12DDI_COMMAND_QUEUE_FLAG_COPY)
      return AURORA_QCLASS_COPY;
   return AURORA_QCLASS_DIRECT;
}

/* =========================================================================
 * Forward declarations
 * ========================================================================= */
struct aurora_d3d12_adapter;
struct aurora_d3d12_device;
struct aurora_d3d12_heap;
struct aurora_d3d12_resource;
struct aurora_d3d12_res_ref;
struct aurora_d3d12_queue;
struct aurora_d3d12_sched_group;
struct aurora_d3d12_cmdalloc;
struct aurora_d3d12_cmdrecorder;
struct aurora_d3d12_cmdlist;
struct aurora_d3d12_fence;
struct aurora_d3d12_desc_heap;
struct aurora_d3d12_view_ref;
struct aurora_d3d12_rootsig;
struct aurora_d3d12_shader;
struct aurora_d3d12_pso;
struct aurora_d3d12_pipeline_library;
struct aurora_d3d12_state_object;
struct aurora_d3d12_accel_struct;
struct aurora_d3d12_cached_stage;
struct disk_cache;
struct hash_table;

/* =========================================================================
 * Honeykrisp Vulkan Feature & Extension Capabilities
 * ========================================================================= */
struct aurora_d3d12_vk_caps {
   uint32_t api_version;

   /* Core / Vulkan 1.1 / 1.2 / 1.3 / 1.4 features */
   bool shader_float16;
   bool shader_int16;
   bool shader_int8;
   bool shader_int64;
   bool storage_16bit;
   bool storage_io_16bit;
   bool multiview;
   bool draw_indirect_count;
   bool scalar_block_layout;
   bool buffer_device_address;
   bool descriptor_indexing;
   bool timeline_semaphore;
   bool host_query_reset;
   bool separate_depth_stencil_layouts;
   bool imageless_framebuffer;
   bool subgroup_extended_types;
   bool shared_int64_atomics;
   bool buffer_int64_atomics;
   bool image_int64_atomics;
   bool sparse_binding;
   bool sparse_residency_buffer;
   bool sparse_residency_image_2d;
   bool sparse_residency_image_3d;
   bool sparse_residency_aliased;
   bool shader_resource_residency;
   bool has_sparse_queue;
   bool dynamic_rendering;
   bool synchronization2;
   bool demote_to_helper;
   bool inline_uniform_block;
   bool maintenance4;
   bool depth_bounds;
   bool logic_op;
   bool dual_src_blend;
   bool independent_blend;
   bool geometry_shader;
   bool tessellation_shader;
   bool sampler_anisotropy;
   bool image_cube_array;
   bool multi_draw_indirect;
   bool draw_indirect_first_instance;
   bool occlusion_query_precise;
   bool pipeline_statistics_query;
   bool fragment_stores_and_atomics;
   bool vertex_stores_and_atomics;
   bool storage_image_read_without_format;
   bool storage_image_write_without_format;

   /* Device extensions */
   bool ext_robustness2;
   bool null_descriptor;
   bool ext_custom_border_color;
   bool ext_vertex_attribute_divisor;
   bool ext_eds1;
   bool ext_eds2;
   bool ext_eds2_patch_control_points;
   bool ext_eds3;
   bool ext_transform_feedback;
   bool ext_conditional_rendering;
   bool ext_sample_locations;
   bool variable_sample_locations;
   bool ext_buffer_marker;
   bool ext_barycentric;
   bool ext_descriptor_buffer;
   bool ext_unified_image_layouts;
   bool ext_image_format_list;
   bool ext_dynamic_rendering_local_read;
   bool ext_depth_stencil_resolve;
   bool ext_nested_cmd_buffer;
   bool ext_mesh_shader;
   bool ext_task_shader;
   bool mesh_shader_queries;
   bool ext_accel_struct;
   bool ext_ray_query;
   bool ext_ray_tracing_pipeline;
   bool ext_deferred_host_ops;
   bool ext_rt_maintenance1;
   bool ext_int_dot_product;
   bool ext_float_controls2;
   bool ext_compute_derivatives;
   bool ext_quad_control;
   bool ext_maximal_reconvergence;
   bool ext_list_restart;
   bool ext_depth_clip_enable;
   bool ext_depth_bias_control;
   bool ext_color_write_enable;
   bool ext_image_2d_view_of_3d;
   bool ext_sliced_view_of_3d; /* UAV Texture3D FirstWSlice/WSize */
   bool ext_4444_formats;
   bool ext_shader_stencil_export;
   bool ext_image_view_min_lod;
   bool ext_conservative_rasterization;
   bool eds3_conservative_rasterization_mode;
   bool ext_fragment_shader_interlock;
   bool ext_shader_image_atomic_int64;
   bool ext_device_generated_commands;

   /* Hardware properties */
   uint32_t rt_shader_group_handle_size;
   uint32_t rt_shader_group_base_alignment;
   uint32_t rt_shader_group_handle_alignment;
   uint32_t as_min_scratch_alignment;
   uint32_t max_sampler_anisotropy;
   uint32_t max_bound_descriptor_sets;
   uint32_t subgroup_size;
   uint32_t dgc_max_sequences;
   uint32_t dgc_max_tokens;
   uint32_t dgc_max_token_offset;
   uint32_t dgc_max_stride;
   VkShaderStageFlags dgc_supported_stages;
   VkIndirectCommandsInputModeFlagsEXT dgc_input_modes;
   float    timestamp_period;
};

/* =========================================================================
 * Built-in Compute Clear Pipelines (for exact ClearUAVUint / ClearUAVFloat)
 * ========================================================================= */
struct aurora_d3d12_uav_clear_state {
   bool initialized;
   bool failed;
   SRWLOCK lock;
   VkDescriptorSetLayout dsl_buf;
   VkDescriptorSetLayout dsl_img;
   VkPipelineLayout layout_buf;
   VkPipelineLayout layout_img;
   VkPipeline pipe_buf;
   VkPipeline pipe_1d_arr;
   VkPipeline pipe_2d_arr;
   VkPipeline pipe_3d;
   /* ResolveQueryData(BINARY_OCCLUSION): counts -> 0/1, on layout_buf. */
   VkPipeline pipe_query_binary;
   /* ExecuteIndirect(Dispatch) count buffer: zero commands >= count. */
   VkPipeline pipe_indirect_clamp;
   /* D24 depth (stored as D32_SFLOAT) <-> UNORM24 words for copies. */
   VkPipeline pipe_d24_convert;
   /* Dual-SSBO utility: predicated buffer copy + 32-bit IB 0xFFFF cut remap. */
   VkDescriptorSetLayout dsl_buf2;
   VkPipelineLayout layout_buf2;
   VkPipeline pipe_buf_copy_or_cut16;
};

/* =========================================================================
 * Adapter & Device
 * ========================================================================= */
struct aurora_d3d12_adapter {
   D3D12DDI_HRTADAPTER rt_adapter;
   D3DDDI_ADAPTERCALLBACKS callbacks;
   struct aurora_d3d12_agxw_identity identity;
   bool has_identity;
   struct agx_kmt_luid luid;
   bool has_luid;
   uint64_t negotiated_ddi_version;
   uint32_t enabled_render_pass_version; /* 0=none, 1=0043, 2=0053 */
   uint32_t enabled_video_version;       /* 0=none, else D3D12DDI_FEATURE_VERSION_VIDEO_* */
   bool runtime_supports_render_pass;
   bool runtime_supports_video;
   D3D12DDI_HRTTABLE cmdlist_rt_table[4];
   D3D12DDI_HRTTABLE renderpass_rt_table;
   D3D12DDI_HRTTABLE video_decode_cmdlist_rt_table;
   D3D12DDI_HRTTABLE video_encode_cmdlist_rt_table;
   D3D12DDI_HRTTABLE video_process_cmdlist_rt_table;
};

struct aurora_d3d12_va_entry {
   uint64_t start;
   uint64_t end;
   uint64_t max_end;
   struct aurora_d3d12_resource *res;
};

struct aurora_d3d12_device {
   struct aurora_d3d12_adapter *adapter;
   D3D12DDI_HRTDEVICE rt_device;
   D3DDDI_DEVICECALLBACKS kt_callbacks;
   D3DDDI_DEVICECALLBACKS bridge_kt_callbacks;
   D3D12DDI_CORELAYER_DEVICECALLBACKS_0062 rt_callbacks;
   uint64_t ddi_version;

   volatile long bridge_alive;
   volatile long bridge_in_flight;
   AuroraGpuBridge bridge;

   /* In-process Honeykrisp Vulkan objects sharing this device's WDDM VM. */
   VkInstance vk_instance;
   VkPhysicalDevice vk_pdev;
   VkDevice vk_device;
   VkQueue vk_queue; /* Default direct queue[0] */
   const struct vk_instance_dispatch_table *vki;
   const struct vk_device_dispatch_table *vkt;
   struct vk_device_dispatch_table vkt_storage;
   PFN_vkCreateGraphicsPipelines real_create_graphics_pipelines;
   struct aurora_d3d12_vk_caps vk_caps;

   /* Multi-queue families & queues (Direct / Async Compute / Transfer) */
   uint32_t vk_queue_family; /* Primary graphics queue family (alias of qfam[0]) */
   uint32_t qfam[AURORA_QCLASS_COUNT];
   uint32_t qcount[AURORA_QCLASS_COUNT];
   uint32_t qnext[AURORA_QCLASS_COUNT];
   VkQueue  vk_queues[AURORA_QCLASS_COUNT][AURORA_D3D12_MAX_QUEUES_PER_FAM];
   SRWLOCK  vk_queue_locks[AURORA_QCLASS_COUNT][AURORA_D3D12_MAX_QUEUES_PER_FAM];
   SRWLOCK *vk_queue_lock_ptrs[AURORA_QCLASS_COUNT][AURORA_D3D12_MAX_QUEUES_PER_FAM];
   uint32_t vk_queue_retire_idx[AURORA_QCLASS_COUNT][AURORA_D3D12_MAX_QUEUES_PER_FAM];
   /* Per unique real VkQueue timeline semaphore and active-preparer set for
    * non-blocking bindless view retirement. Each preparing ExecuteCommandLists
    * batch claims a monotonic prep_id before descriptor materialization and
    * retires it atomically alongside submitted_seq under prep_lock after
    * QueueSubmit2 (or on unwind), preventing out-of-order queue overtaking
    * from prematurely releasing displaced views. */
#define AURORA_RETIRE_INLINE_PREPS 32u
   struct aurora_d3d12_retire_timeline {
      VkSemaphore sem;
      SRWLOCK     prep_lock;
      uint64_t    submitted_seq;
      uint64_t    next_prep_id;
      uint64_t    inline_preps[AURORA_RETIRE_INLINE_PREPS];
      uint64_t   *active_preps;
      uint32_t    active_prep_count;
      uint32_t    active_prep_cap;
      uint32_t    oom_active_preps;
   } retire_timelines[AURORA_QCLASS_COUNT * AURORA_D3D12_MAX_QUEUES_PER_FAM];
   uint32_t retire_timeline_count;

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

   /* Resource & heap lookup tables (GPU VA -> resource/heap, plus lock). */
   SRWLOCK res_lock;
   SRWLOCK desc_lock;
   SRWLOCK cmdalloc_list_lock;
   struct aurora_d3d12_cmdalloc *cmdalloc_list;
   volatile LONG64 cmdalloc_gen_seq;
   struct aurora_d3d12_resource *res_list;
   struct aurora_d3d12_va_entry *res_va_entries;
   uint32_t res_va_count;
   uint32_t res_va_cap;
   bool res_va_overflow;
   struct aurora_d3d12_heap *heap_list;
   struct aurora_d3d12_desc_heap *desc_heap_list;
   struct aurora_d3d12_desc_heap_span *desc_heap_spans;
   uint32_t desc_heap_span_count;
   uint32_t desc_heap_span_cap;
   struct aurora_d3d12_padded_srwlock {
      SRWLOCK lock;
      uint8_t pad[64 - sizeof(SRWLOCK)];
   } desc_slot_locks[128];

   /* Acceleration structure lookup table (GPU VA -> VkAccelerationStructureKHR). */
   SRWLOCK as_lock;
   struct aurora_d3d12_accel_struct *as_list;

   /* Serialization lock for shared device-level fallback descriptor pool. */
   SRWLOCK queue_lock;

   /* Shared helper objects */
   VkDescriptorSetLayout empty_dsl;
   VkDescriptorSet empty_dset;
   VkDescriptorSetLayout bindless_dsl[AURORA_BINDLESS_SLOT_COUNT];
   VkSampler default_sampler;
   SRWLOCK pipeline_cache_lock;
   VkPipelineCache pipeline_cache;
   VkDescriptorPool fallback_desc_pool;

   /* Thread-safe in-memory + disk-cache-backed DXIL->SPIR-V & VkShaderModule
    * cache, plus D3D12DDI_FEATURE_0021_SHADERCACHING runtime callbacks and
    * ImplicitShaderCacheControl state. */
   SRWLOCK shader_cache_lock;
   struct hash_table *shader_cache_ht;
   struct aurora_d3d12_cached_stage *shader_cache_lru_head;
   struct aurora_d3d12_cached_stage *shader_cache_lru_tail;
   uint32_t shader_cache_entries;
   size_t shader_cache_bytes;
   struct disk_cache *dxil_disk_cache;
   uint64_t dxil_caps_hash;
   uint8_t pipeline_cache_uuid[VK_UUID_SIZE];
   volatile LONG implicit_cache_disabled;
   volatile LONG cache_epoch;
   D3D12DDI_SHADERCACHE_CALLBACKS_0021 shader_cache_cbs;
   bool shader_cache_ext_enabled;

   /* Zeroed dummy vertex/storage buffer for null VBVs & null descriptors */
   VkDeviceMemory zero_buf_mem;
   VkBuffer zero_buf;
   VkBufferView zero_buf_view_r32u;

   /* Built-in SPIR-V compute clear pipelines */
   struct aurora_d3d12_uav_clear_state uav_clear;

   /* Active MEM_WRITE_WATCH upload heaps (exact 4 KiB dirty-page sync). */
   SRWLOCK ww_lock;
   struct aurora_d3d12_heap *ww_heaps;
   void **ww_addrs;
   uint64_t ww_submits; /* Atomic. ExecuteCommandLists calls so far */

   /* Set once D3D12Core invokes pfnSignalFence / pfnWaitForFence on this
    * device, proving single-adapter fence DDIs are live so ExecuteCommandLists
    * can defer WDDM<->HK queue sync across consecutive submits. */
   volatile LONG ddi_fence_ops_observed;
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
   uint32_t linear_row_pitch;
   bool owns_km_alloc;
   bool is_primary;
   bool track_external_map;
   bool readback_only;
   bool use_write_watch;
   bool ww_demoted;
   bool in_ww_list;
   bool wc_via_vk;
   bool cpu_via_vk;
   SRWLOCK map_lock;
   void *cpu_ptr;
   void *wc_ptr;
   void *ww_ptr;
   /* Keeps ww_ptr coherent with GPU writes once ww_demoted (map_lock). */
   struct aurora_ww_track ww_track;
   LONG map_count;

   /* Zero-copy Honeykrisp backing for this WDDM allocation. */
   VkDeviceMemory vk_mem;
   VkBuffer vk_buffer; /* Whole-heap linear buffer for copies & buffer views */
   struct agx_bo *agx_bo;
   struct aurora_d3d12_heap *next;
   struct aurora_d3d12_heap *ww_next;
   struct aurora_d3d12_heap *ww_prev;
};

struct aurora_d3d12_res_ref {
   volatile LONG refcount;
   volatile LONG alive;
   struct aurora_d3d12_resource *res;
};

struct aurora_d3d12_tile_binding {
   VkDeviceMemory vk_mem;
   uint64_t mem_offset;
};

struct aurora_d3d12_resource {
   struct aurora_d3d12_device *dev;
   struct aurora_d3d12_heap *heap; /* Committed owns its heap; placed borrows */
   struct aurora_d3d12_resource *next;
   struct aurora_d3d12_res_ref *ref;
   D3D12DDI_HRTRESOURCE rt_resource;
   D3D12DDIARG_CREATERESOURCE_0003 desc;
   uint32_t num_castable_formats;
   DXGI_FORMAT *castable_formats;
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
   bool owns_reserved_heap;
   bool is_sparse_vk;
   bool is_rt_as;
   /* Linear image in a CPU-visible custom heap; CheckSubresourceInfo reports
    * Honeykrisp's real layout for it. */
   bool cpu_linear;

   /* Sparse tile tracking for real VA-only reserved resources (CopyTileMappings). */
   SRWLOCK tile_lock;
   struct aurora_d3d12_tile_binding *tile_bindings;
   uint32_t tile_count;
   uint32_t sparse_tile_w;
   uint32_t sparse_tile_h;
   uint32_t sparse_tile_d;
   uint32_t sparse_first_packed_mip;
   uint32_t sparse_packed_tiles;
   uint64_t sparse_mip_tail_offset;
   uint64_t sparse_mip_tail_stride;
   bool sparse_mip_tail_single;

   /* Honeykrisp objects bound to this resource's memory. */
   VkBuffer vk_buffer;
   uint64_t vk_buffer_size;
   VkImage vk_image;
   VkFormat vk_format;
   VkImageLayout current_layout;
};

/* =========================================================================
 * Refcounted Descriptor View Owner & 128-Byte Descriptor Slot
 * ========================================================================= */
struct aurora_d3d12_view_ref {
   volatile LONG refcount;
   struct aurora_d3d12_device *dev;
   VkImageView vk_image_view;
   VkBufferView vk_buffer_view;
   VkSampler vk_sampler;
   /* 1D/2D SRV or UAV alternate view twin:
    * - one-slice plain view -> lazy 1D_ARRAY / 2D_ARRAY twin for ARRAY shaders
    * - multi-slice array view -> lazy 1-layer 1D / 2D twin for PLAIN shaders */
   VkImageView vk_image_view_alt; /* set once, by compare-exchange */
   VkImageViewType alt_type;      /* 0: no alternate view */
   uint32_t alt_target_dim;       /* AURORA_BINDING_IMAGE_ARRAY or PLAIN */
   struct aurora_d3d12_res_ref *alt_res_ref;
   DXGI_FORMAT alt_format;
   uint32_t alt_base_mip, alt_mip_count, alt_base_layer, alt_plane;
   UINT alt_mapping;
   float alt_min_lod;
   bool alt_is_srv;
};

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
   uint64_t gpu_va; /* CBV/Buffer/AS VA */
   uint64_t byte_offset;
   uint64_t byte_size;
   uint32_t stride; /* Structured buffer stride */
   uint32_t dimension;
   struct aurora_d3d12_res_ref *res_ref;
   struct aurora_d3d12_view_ref *view_ref;
   VkImageView vk_image_view;
   VkBufferView vk_buffer_view;
   VkSampler vk_sampler;
   uint32_t mip_slice;
   uint32_t first_array_slice;
   uint32_t array_size;
   uint32_t plane_slice;
   uint32_t is_raw;
   uint32_t comp_mapping;
   struct aurora_d3d12_res_ref *counter_res_ref;
   uint64_t counter_offset;
   uint32_t dsv_flags; /* D3D12DDI_CREATE_DSV_FLAG_READ_ONLY_* (DSV only) */
   uint8_t pad[4];
};
_Static_assert(sizeof(struct aurora_d3d12_descriptor) == AURORA_D3D12_DESCRIPTOR_SIZE,
               "descriptor slot must match AURORA_D3D12_DESCRIPTOR_SIZE");

#define AURORA_DESC_CHUNK_SHIFT 6u
#define AURORA_DESC_CHUNK_SIZE  (1u << AURORA_DESC_CHUNK_SHIFT)
#define AURORA_DESC_SHARD_SHIFT 11u
#define AURORA_DESC_SHARD_BYTES (1u << AURORA_DESC_SHARD_SHIFT)
#define AURORA_DESC_LOCK_SHARDS 128u

static inline uint32_t
aurora_d3d12_desc_slot_shard(const void *slot)
{
   return (uint32_t)(((uintptr_t)slot >> AURORA_DESC_SHARD_SHIFT) &
                     (AURORA_DESC_LOCK_SHARDS - 1u));
}

struct aurora_d3d12_desc_heap_span {
   uintptr_t start;
   uintptr_t end;
   struct aurora_d3d12_desc_heap *heap;
};

struct aurora_d3d12_bindless_entry;

struct aurora_d3d12_desc_heap {
   struct aurora_d3d12_device *dev;
   D3D12DDI_DESCRIPTOR_HEAP_TYPE type;
   D3D12DDI_DESCRIPTOR_HEAP_FLAGS flags;
   uint32_t num_descriptors;
   struct aurora_d3d12_descriptor *slots;
   uint64_t gpu_base;
   SRWLOCK gen_lock;
   uint32_t max_written_plus1;
   uint64_t write_gen;
   uint64_t *chunk_gens;
   uint32_t num_chunks;
   /* Persistent canonical bindless VkDescriptorSets & backing pools owned by
    * this descriptor heap so ResetCommandAllocator never destroys/re-zeroes or
    * re-uploads large bindless tables every frame. */
   SRWLOCK bindless_lock;
   SRWLOCK bindless_mat_lock;
   SRWLOCK retire_lock;
   VkDescriptorPool *bindless_pools;
   uint32_t bindless_pool_count;
   uint32_t bindless_pool_cap;
   struct aurora_d3d12_bindless_entry *bindless_entries;
   uint32_t bindless_entry_count;
   uint32_t bindless_entry_cap;
   struct aurora_d3d12_retired_view {
      struct aurora_d3d12_view_ref *vr;
      uint64_t seq[AURORA_QCLASS_COUNT * AURORA_D3D12_MAX_QUEUES_PER_FAM];
      uint64_t wait_prep_id[AURORA_QCLASS_COUNT * AURORA_D3D12_MAX_QUEUES_PER_FAM];
   } *retired_views;
   uint32_t retired_view_count;
   uint32_t retired_view_cap;
   bool tracked_in_list;
   struct aurora_d3d12_desc_heap *next;
};

/* =========================================================================
 * Root Signature, Shaders, State Objects, Pipeline Library & PSOs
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
   uint8_t layout_hash[32];
};

struct aurora_d3d12_pso_binding {
   uint32_t vk_set;
   uint32_t vk_binding;
   VkDescriptorType vk_type;
   uint32_t count;
   bool is_unbounded;
   bool is_uav_counter;
   uint32_t root_param_idx;     /* UINT32_MAX if static sampler */
   uint32_t table_offset;       /* UINT32_MAX if root descriptor */
   int32_t static_sampler_idx;  /* >= 0 if static sampler */
   uint32_t reg_space;
   uint32_t reg_index;
   uint32_t range_type;         /* D3D12DDI_DESCRIPTOR_RANGE_TYPE */
   VkShaderStageFlags stages;
   uint32_t image_dim;          /* AURORA_BINDING_IMAGE_* */
};

/* What a SRV/UAV image binding's shader declaration is (dxil-spirv kind). */
#define AURORA_BINDING_IMAGE_ANY   0u /* unknown or not 1D/2D */
#define AURORA_BINDING_IMAGE_PLAIN 1u /* Texture1D/2D/2DMS */
#define AURORA_BINDING_IMAGE_ARRAY 2u /* Texture1DArray/2DArray/2DMSArray */

enum aurora_d3d12_shader_stage {
   AURORA_STAGE_VS = 0,
   AURORA_STAGE_PS = 1,
   AURORA_STAGE_GS = 2,
   AURORA_STAGE_HS = 3,
   AURORA_STAGE_DS = 4,
   AURORA_STAGE_CS = 5,
   AURORA_STAGE_AS = 6,
   AURORA_STAGE_MS = 7,
};

struct aurora_d3d12_sig_elem {
   char semantic[32];
   uint32_t semantic_index;
   uint32_t register_index;
   uint32_t stream;
};

struct aurora_d3d12_shader {
   struct aurora_d3d12_device *dev;
   enum aurora_d3d12_shader_stage stage;
   void *bytecode;
   size_t bytecode_size;
   bool is_dxil;
   uint32_t num_input_elems;
   uint32_t num_output_elems;
   struct aurora_d3d12_sig_elem *out_sig;
   uint32_t num_out_sig;
   /* Stream Output metadata for GS+SO */
   bool has_stream_output;
   uint32_t so_num_entries;
   D3D12DDIARG_STREAM_OUTPUT_DECLARATION_ENTRY *so_entries;
   uint32_t so_num_strides;
   uint32_t so_strides[AURORA_D3D12_MAX_SO_TARGETS];
   uint32_t so_rasterized_stream;
   /* D3D10_SB_TOKENIZED_PROGRAM_TYPE of the code (0 PS, 1 VS, 2 GS, 3 HS,
    * 4 DS, 5 CS, ...), or UINT32_MAX when there is no code / unknown. */
   uint32_t program_type;
};

struct aurora_d3d12_pso_dsv_variant {
   VkFormat dsv_vk_fmt;
   uint32_t view_mask;
   int8_t single_vi;
   VkPipeline pipeline;
};

struct aurora_d3d12_pso {
   struct aurora_d3d12_device *dev;
   bool is_compute;
   bool is_mesh;
   struct aurora_d3d12_rootsig *rootsig;
   struct aurora_d3d12_shader *cs;
   struct aurora_d3d12_shader *vs;
   struct aurora_d3d12_shader *ps;
   struct aurora_d3d12_shader *gs;
   struct aurora_d3d12_shader *hs;
   struct aurora_d3d12_shader *ds_sh;
   struct aurora_d3d12_shader *as;
   struct aurora_d3d12_shader *ms;
   /* Stream output without a geometry program (VS/DS + SO): the GS-with-SO
    * object only carries the declaration; it is applied to so_stage. */
   const struct aurora_d3d12_shader *so_source;
   VkShaderStageFlags so_stage;
   struct aurora_d3d12_element_layout *input_layout;
   struct aurora_d3d12_blend_state *blend;
   struct aurora_d3d12_depth_stencil_state *ds;
   struct aurora_d3d12_rasterizer_state *rast;
   D3D12DDI_INDEX_BUFFER_STRIP_CUT_VALUE ib_strip_cut;
   D3D12DDI_PRIMITIVE_TOPOLOGY_TYPE topology_type;
   uint32_t num_rtvs;
   DXGI_FORMAT rtv_formats[AURORA_D3D12_MAX_RTVS];
   DXGI_FORMAT dsv_format;
   uint32_t sample_count;
   uint32_t sample_mask;
   bool ps_exports_coverage;
   uint32_t view_instance_count;
   uint32_t view_mask;
   bool view_instance_masking;
   bool vi_multi_pass;
   uint32_t view_rt_layers[4];
   uint32_t vi_index_to_id;
   uint32_t vi_id_to_viewport;
   VkPipeline vi_pass_pipelines[4];
   uint32_t push_constant_bytes;
   uint32_t patch_control_points;
   uint32_t num_bindings;
   uint32_t set0_binding_count;
   uint64_t set0_root_param_mask;
   bool set0_uses_cbv_heap;
   bool set0_uses_sampler_heap;
   uint32_t num_bindless_sets;
   uint32_t bindless_binding_idx[AURORA_D3D12_MAX_BINDLESS_SETS];
   struct aurora_d3d12_pso_binding bindings[AURORA_D3D12_MAX_PSO_BINDINGS];
   VkShaderModule vk_cs;
   VkShaderModule vk_vs;
   VkShaderModule vk_ps;
   VkShaderModule vk_gs;
   VkShaderModule vk_hs;
   VkShaderModule vk_ds;
   VkShaderModule vk_as;
   VkShaderModule vk_ms;
   /* Cached stage owners (indexed by enum aurora_d3d12_shader_stage 0..7).
    * When non-NULL, the corresponding vk_* handle is borrowed from the cache
    * entry and released by refcount in DestroyPipelineState. */
   struct aurora_d3d12_cached_stage *cached_stages[8];
   VkDescriptorSetLayout vk_dsl;
   VkPipelineLayout vk_layout;
   VkPipeline vk_pipeline;
   /* Lazy DSV-format variants when dsv_format == DXGI_FORMAT_UNKNOWN */
   bool needs_dynamic_dsv_variant;
   SRWLOCK variant_lock;
   uint32_t num_dsv_variants;
   struct aurora_d3d12_pso_dsv_variant dsv_variants[AURORA_D3D12_MAX_DSV_VARIANTS];
   struct aurora_d3d12_pso_dsv_variant *extra_dsv_variants;
   uint32_t extra_dsv_count;
   uint32_t extra_dsv_cap;
};

struct aurora_d3d12_pipeline_library {
   struct aurora_d3d12_device *dev;
   VkPipelineCache vk_cache;
   SRWLOCK lock;
   uint32_t pso_count;
   bool dirty;
   struct hash_table *stage_ht;
   struct aurora_d3d12_cached_stage **stages;
   uint32_t stage_count;
   uint32_t stage_cap;
};

/* =========================================================================
 * Command Queue, Scheduling Group, Fence, Query Heap, Command Signature
 * ========================================================================= */
struct aurora_d3d12_sched_group {
   struct aurora_d3d12_device *dev;
   D3D12DDI_HRTSCHEDULINGGROUP_0050 rt_group;
};

enum aurora_d3d12_async_kind {
   AURORA_ASYNC_CMDLIST = 0,
   AURORA_ASYNC_SPARSE_BIND = 1,
};

struct aurora_d3d12_async_sparse_payload {
   struct aurora_d3d12_res_ref *res_ref;
   uint32_t buf_info_count;
   VkSparseBufferMemoryBindInfo *buf_infos;
   VkSparseMemoryBind **buf_bind_arrays;
   uint32_t opaque_info_count;
   VkSparseImageOpaqueMemoryBindInfo *opaque_infos;
   VkSparseMemoryBind **opaque_bind_arrays;
   uint32_t img_info_count;
   VkSparseImageMemoryBindInfo *img_infos;
   VkSparseImageMemoryBind **img_bind_arrays;
};

struct aurora_d3d12_async_submit {
   struct aurora_d3d12_async_submit *next;
   enum aurora_d3d12_async_kind kind;
   VkQueue submit_vkq;
   SRWLOCK *submit_lock;
   uint32_t retire_idx;
   uint64_t retire_prep_id;
   uint64_t in_val;
   uint64_t out_val;
   uint32_t count;
   VkCommandBufferSubmitInfo cbs[64];
   struct aurora_d3d12_async_sparse_payload sparse;
};

struct aurora_d3d12_queue {
   struct aurora_d3d12_device *dev;
   D3D12DDI_HRTCOMMANDQUEUE rt_queue;
   D3D12DDI_COMMAND_QUEUE_FLAGS flags;
   enum aurora_d3d12_qclass qclass;
   uint32_t vk_queue_family;
   uint32_t vk_queue_slot;
   uint32_t retire_idx;
   VkQueue vk_queue;
   SRWLOCK *vk_queue_lock;
   HANDLE wddm_ctx_handle;
   D3DKMT_HANDLE wddm_km_ctx;
   uint32_t wddm_node_ordinal;
   bool has_wddm_ctx;
   /* Per-queue serialization for ExecuteCommandLists + bidirectional
    * WDDM context <-> HK queue monitored fences. */
   SRWLOCK exec_lock;
   D3DKMT_HANDLE inbound_sync;
   const volatile uint64_t *inbound_cpu_va;
   uint64_t inbound_val;
   D3DKMT_HANDLE outbound_sync;
   uint64_t outbound_val;
   volatile LONG has_pending_wddm_wait;
   /* Deferred HK -> WDDM context sync (protected by exec_lock). */
   VkQueue pending_sync_vkq;
   SRWLOCK *pending_sync_lock;
   uint32_t pending_sync_fam;
   volatile LONG pending_sync_dirty;
   /* Highest retire-timeline values submitted on this queue, used to order
    * sparse tile updates strictly after earlier draws/dispatches on q. */
   uint64_t submitted_retire_seq[AURORA_QCLASS_COUNT * AURORA_D3D12_MAX_QUEUES_PER_FAM];
   volatile LONG submitted_without_retire_sem;
   /* Lazy async overflow worker for deep wait-before-signal chains so
    * ExecuteCommandLists never blocks the CPU thread on staging_ring. */
   SRWLOCK async_lock;
   CONDITION_VARIABLE async_cv;
   HANDLE async_thread;
   HANDLE async_fence_event;
   HANDLE async_shutdown_event;
   struct aurora_d3d12_async_submit *async_head;
   struct aurora_d3d12_async_submit *async_tail;
   volatile LONG async_pending;
   volatile LONG async_shutdown;
};

struct aurora_d3d12_fence {
   struct aurora_d3d12_device *dev;
   D3D12DDI_FENCE desc;
};

struct aurora_d3d12_query_heap {
   struct aurora_d3d12_device *dev;
   D3D12DDI_QUERY_HEAP_TYPE type;
   uint32_t count;
   VkQueryPool vk_pool;
   VkQueryPool vk_mesh_prims_pool; /* Companion MESH_PRIMITIVES_GENERATED_EXT */
   VkQueryType vk_type;
   /* 64-bit counters one query resolves to (D3D12 layout). */
   uint32_t resolve_words64;
};

struct aurora_d3d12_dgc_cache_entry {
   VkPipelineLayout vk_layout;
   VkShaderStageFlags stages;
   VkShaderStageFlags pc_stages;
   uint32_t stride;
   VkIndirectCommandsLayoutEXT layout;
};

struct aurora_d3d12_cmd_sig {
   struct aurora_d3d12_device *dev;
   struct aurora_d3d12_rootsig *rootsig;
   uint32_t byte_stride;
   uint32_t num_args;
   bool has_state_args;
   D3D12DDI_INDIRECT_ARGUMENT_DESC *args;
   SRWLOCK dgc_lock;
   struct aurora_d3d12_dgc_cache_entry *dgc_cache;
   uint32_t dgc_cache_count;
   uint32_t dgc_cache_cap;
};

/* =========================================================================
 * Command Allocator / Command Pool (0040) / Command Recorder (0040)
 * ========================================================================= */
struct aurora_d3d12_alloc_cmdbuf {
   VkCommandBuffer cb;
   uint32_t qclass;
   uint32_t retire_idx;
   uint64_t retire_seq;
   bool detached;
};

struct aurora_d3d12_cmdalloc {
   struct aurora_d3d12_device *dev;
   struct aurora_d3d12_cmdalloc *dev_next;
   D3D12DDI_COMMAND_LIST_TYPE type;
   SRWLOCK lock;
   uint64_t reset_gen;

   /* Per-queue-class Vulkan command pools (lazily created for 0040 pools) */
   VkCommandPool vk_pools[AURORA_QCLASS_COUNT];

   /* All command buffers allocated from this pool until Reset */
   struct aurora_d3d12_alloc_cmdbuf *cmdbufs;
   uint32_t cmdbuf_count;
   uint32_t cmdbuf_cap;

   /* Growable descriptor pool chains (Set 0 non-bindless sets, partitioned
    * into ordinary compact pools and large-set pools so reset pools are reused
    * sequentially without thrashing Destroy/CreateDescriptorPool every frame). */
   VkDescriptorPool *desc_pools;
   uint32_t desc_pool_count;
   uint32_t desc_pool_cap;
   uint32_t desc_pool_cursor;
   VkDescriptorPool *large_desc_pools;
   uint32_t large_desc_pool_count;
   uint32_t large_desc_pool_cap;
   uint32_t large_desc_pool_cursor;

   /* Retained descriptor view refs alive until pool reset/destroy */
   struct aurora_d3d12_view_ref **retained_views;
   uint32_t retained_view_count;
   uint32_t retained_view_cap;

   /* Retained resource liveness refs alive until pool reset/destroy */
   struct aurora_d3d12_res_ref **retained_res_refs;
   uint32_t retained_res_ref_count;
   uint32_t retained_res_ref_cap;

   /* Temporary scratch VkImageViews (e.g. raw-uint UAV clear views) freed on reset */
   VkImageView *temp_views;
   uint32_t temp_view_count;
   uint32_t temp_view_cap;

   /* Temporary staging buffers (e.g. D/S cross-aspect copies) freed on reset */
   VkBuffer *temp_bufs;
   VkDeviceMemory *temp_mems;
   uint32_t temp_buf_count;
   uint32_t temp_buf_cap;

   /* Temporary images (e.g. the staging target of an offset resolve) freed
    * on reset, after temp_views and before nothing else depends on them */
   VkImage *temp_images;
   VkDeviceMemory *temp_image_mems;
   uint32_t temp_image_count;
   uint32_t temp_image_cap;

   /* Scratch buffer for 64-bit latched SetPredication values (8B per slot) */
   VkBuffer pred_scratch_buf;
   VkDeviceMemory pred_scratch_mem;
   uint32_t pred_scratch_slot;
};

struct aurora_d3d12_cmdrecorder {
   struct aurora_d3d12_device *dev;
   D3D12DDI_COMMAND_QUEUE_FLAGS queue_flags;
   D3D12DDI_COMMAND_RECORDER_FLAGS recorder_flags;
   struct aurora_d3d12_cmdalloc *target_pool;
};

/* =========================================================================
 * Deferred Descriptor Set Update & Bundle Op Recording
 * ========================================================================= */
struct aurora_d3d12_root_binding {
   uint32_t kind; /* 0=none, 1=constants, 2=gpu_va, 3=table */
   uint64_t gpu_va;
   uint32_t constants[AURORA_D3D12_MAX_ROOT_DWORDS];
   uint32_t num_constants;
};

struct aurora_d3d12_bindless_entry {
   struct aurora_d3d12_desc_heap *heap;
   uint64_t table_gpu_va;
   uint32_t table_offset;
   VkDescriptorType vk_type;
   uint32_t image_dim;
   bool is_uav_counter;
   bool is_direct_heap;
   uint32_t var_count;
   VkDescriptorSet dset;
   bool materialized;
   uint64_t materialized_gen;
   uint32_t materialized_cnt;
};

struct aurora_d3d12_used_bindless {
   struct aurora_d3d12_desc_heap *heap;
   uint32_t entry_idx;
};

struct aurora_d3d12_bound_dset_state {
   VkPipelineLayout layout;
   struct aurora_d3d12_pso *set0_pso;
   struct aurora_d3d12_desc_heap *set0_cbv_heap;
   struct aurora_d3d12_desc_heap *set0_sampler_heap;
   uint64_t set0_root_vas[AURORA_D3D12_MAX_ROOT_PARAMS];
   VkDescriptorSet sets[1u + AURORA_D3D12_MAX_BINDLESS_SETS];
   uint32_t num_sets;
};

struct aurora_d3d12_deferred_dset {
   VkDescriptorSet dset;
   struct aurora_d3d12_pso *pso;
   struct aurora_d3d12_rootsig *rs;
   struct aurora_d3d12_desc_heap *cbv_heap;
   struct aurora_d3d12_desc_heap *sampler_heap;
   uint32_t num_roots;
   struct aurora_d3d12_root_binding *roots;
};

enum aurora_d3d12_bundle_op_kind {
   AURORA_BOP_SET_PSO = 1,
   AURORA_BOP_SET_DESC_HEAPS,
   AURORA_BOP_SET_GFX_RS,
   AURORA_BOP_SET_CS_RS,
   AURORA_BOP_SET_GFX_ROOT_TABLE,
   AURORA_BOP_SET_CS_ROOT_TABLE,
   AURORA_BOP_SET_GFX_ROOT_CONST,
   AURORA_BOP_SET_CS_ROOT_CONST,
   AURORA_BOP_SET_GFX_ROOT_CONSTS,
   AURORA_BOP_SET_CS_ROOT_CONSTS,
   AURORA_BOP_SET_GFX_ROOT_BV,
   AURORA_BOP_SET_CS_ROOT_BV,
   AURORA_BOP_IA_SET_TOPO,
   AURORA_BOP_IA_SET_IB,
   AURORA_BOP_IA_SET_VBS,
   AURORA_BOP_OM_SET_BLEND,
   AURORA_BOP_OM_SET_STENCIL_REF,
   AURORA_BOP_DRAW,
   AURORA_BOP_DRAW_INDEXED,
   AURORA_BOP_DISPATCH,
   AURORA_BOP_DISPATCH_MESH,
   AURORA_BOP_EXECUTE_INDIRECT,
   AURORA_BOP_SET_VIEW_INSTANCE_MASK,
   AURORA_BOP_CLEAR_ROOT_ARGS,
   AURORA_BOP_SET_PSO1,
};

struct aurora_d3d12_bundle_op {
   enum aurora_d3d12_bundle_op_kind kind;
   union {
      struct { struct aurora_d3d12_pso *pso; } pso;
      struct { struct aurora_d3d12_state_object *so; } pso1;
      struct {
         struct aurora_d3d12_desc_heap *cbv_heap;
         struct aurora_d3d12_desc_heap *sampler_heap;
      } heaps;
      struct { struct aurora_d3d12_rootsig *rs; } rs;
      struct { uint32_t idx; uint64_t gpu_va; } root_va;
      struct {
         uint32_t idx;
         uint32_t offset;
         uint32_t count;
         uint32_t vals[AURORA_D3D12_MAX_ROOT_DWORDS];
      } root_consts;
      struct { D3D12DDI_PRIMITIVE_TOPOLOGY topo; } topo;
      struct { bool has_ib; D3D12DDI_INDEX_BUFFER_VIEW ib; } ib;
      struct {
         uint32_t start_slot;
         uint32_t num_views;
         bool has_views;
         D3D12DDI_VERTEX_BUFFER_VIEW views[AURORA_D3D12_MAX_VBS];
      } vbs;
      struct { float f[4]; } blend;
      struct { uint32_t ref; } stencil;
      struct { uint32_t vc, ic, sv, si; } draw;
      struct { uint32_t idx_c, ic, si_loc; int32_t bv; uint32_t si; } draw_idx;
      struct { uint32_t x, y, z; } dispatch;
      struct {
         D3D12DDI_HCOMMANDSIGNATURE sig;
         uint32_t max_count;
         D3D12DDIARG_BUFFER_PLACEMENT arg_buf;
         D3D12DDIARG_BUFFER_PLACEMENT count_buf;
      } indirect;
      struct { uint32_t mask; } view_mask;
   };
};

#define AURORA_D3D12_MAX_COPY_ALIASES 8u
#define AURORA_D3D12_MAX_PENDING_CLEARS 16u

struct aurora_d3d12_pending_clear {
   bool is_dsv;
   struct aurora_d3d12_descriptor desc;
   VkClearColorValue color;
   bool clear_depth;
   bool clear_stencil;
   float depth;
   uint8_t stencil;
};

struct aurora_d3d12_copy_alias {
   struct aurora_d3d12_resource *dst;
   struct aurora_d3d12_resource *src;
   uint64_t dst_off;
   uint64_t src_off;
   uint64_t size;
};

struct aurora_d3d12_rp_resolve {
   D3D12DDI_HRESOURCE src_res;
   D3D12DDI_HRESOURCE dst_res;
   DXGI_FORMAT format;
   D3D12DDI_RESOLVE_MODE mode;
   UINT src_subresource;
   UINT dst_subresource;
   UINT dst_x;
   UINT dst_y;
   D3D12DDI_RECT src_rect;
};

struct aurora_d3d12_cmdlist {
   struct aurora_d3d12_device *dev;
   D3D12DDI_HRTCOMMANDLIST rt_cmdlist;
   D3D12DDI_COMMAND_LIST_TYPE type;
   enum aurora_d3d12_qclass qclass;
   struct aurora_d3d12_cmdalloc *alloc;
   uint64_t alloc_reset_gen;
   VkCommandBuffer vk_cmd;
   uint32_t last_retire_idx;
   uint64_t last_retire_seq;
   bool multi_queue_submitted;
   bool recording;
   bool in_render_pass;
   bool in_explicit_render_pass;
   bool has_commands;
   bool conditional_active;
   bool xfb_active;

   /* Active bound state */
   struct aurora_d3d12_pso *pso;
   struct aurora_d3d12_state_object *state_obj;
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
   float depth_bounds_min;
   float depth_bounds_max;
   uint32_t view_instance_mask;
   uint32_t active_view_mask;
   D3D12DDI_VERTEX_BUFFER_VIEW vbs[AURORA_D3D12_MAX_VBS];
   uint32_t vb_mask;       /* Bit i set if slot i has a valid (non-null) VB */
   uint32_t vb_null_mask;  /* Bit i set if slot i was explicitly bound as NULL VB */
   D3D12DDI_INDEX_BUFFER_VIEW ib;
   bool has_ib;

   /* Stream output targets */
   D3D12DDI_STREAM_OUTPUT_BUFFER_VIEW so_targets[AURORA_D3D12_MAX_SO_TARGETS];
   uint32_t so_mask;

   /* Custom sample locations */
   bool has_sample_locations;
   VkSampleLocationsInfoEXT sample_locations;
   VkSampleLocationEXT sample_loc_coords[16];

   /* Deferred descriptor set updates (applied right before QueueSubmit2) */
   struct aurora_d3d12_deferred_dset *deferred_dsets;
   uint32_t deferred_dset_count;
   uint32_t deferred_dset_cap;

   /* Persistent heap bindless entries bound by this command list */
   struct aurora_d3d12_used_bindless *used_bindless;
   uint32_t used_bindless_count;
   uint32_t used_bindless_cap;

   /* Last bound descriptor sets per bind point (0=gfx, 1=compute, 2=rt) */
   struct aurora_d3d12_bound_dset_state bound_dsets[3];

   /* Bundle recorded ops (only when type == D3D12DDI_COMMAND_LIST_TYPE_BUNDLE) */
   struct aurora_d3d12_bundle_op *bundle_ops;
   uint32_t bundle_op_count;
   uint32_t bundle_op_cap;

   /* Pending RenderPass ending-access resolves executed on EndRenderPass */
   struct aurora_d3d12_rp_resolve *rp_resolves;
   uint32_t rp_resolve_count;
   uint32_t rp_resolve_cap;

   /* Recent CPU-readable -> GPU buffer copies recorded in this command list
    * (lets state-changing ExecuteIndirect read a DEFAULT arg/count buffer
    * populated via CopyResource/CopyBufferRegion from an UPLOAD buffer). */
   struct aurora_d3d12_copy_alias copy_aliases[AURORA_D3D12_MAX_COPY_ALIASES];
   uint32_t copy_alias_count;

   /* Deferred full-surface unpredicated RTV/DSV clears folded into
    * LOAD_OP_CLEAR when the next render pass binds the same attachment view. */
   struct aurora_d3d12_pending_clear pending_clears[AURORA_D3D12_MAX_PENDING_CLEARS];
   uint32_t num_pending_clears;

   /* Lazy UAV barrier state: narrows compute->compute UAV barriers to
    * COMPUTE_SHADER -> COMPUTE_SHADER so Borealis keeps dispatches in one
    * CDM stream while preserving full cross-CL and intra-CL ordering for
    * graphics UAV writers (both pending_gfx_uav_for_* start true on Direct
    * CL reset so prior CL graphics UAV writes are always ordered first). */
   VkPipelineStageFlags2 uav_bar_src_for_compute;
   VkPipelineStageFlags2 uav_bar_src_for_gfx;
   bool pending_gfx_uav_for_compute;
   bool pending_gfx_uav_for_gfx;
   bool pending_compute_uav_write;
   bool is_present_cmd;

#define AURORA_GFX_DIRTY_PIPE         (1u << 0)
#define AURORA_GFX_DIRTY_VP           (1u << 1)
#define AURORA_GFX_DIRTY_SCISSOR      (1u << 2)
#define AURORA_GFX_DIRTY_BLEND        (1u << 3)
#define AURORA_GFX_DIRTY_STENCIL_REF  (1u << 4)
#define AURORA_GFX_DIRTY_DEPTH_BIAS   (1u << 5)
#define AURORA_GFX_DIRTY_DS_MASKS     (1u << 6)
#define AURORA_GFX_DIRTY_SAMPLE_LOC   (1u << 7)
#define AURORA_GFX_DIRTY_TOPO         (1u << 8)
#define AURORA_GFX_DIRTY_VB           (1u << 9)
#define AURORA_GFX_DIRTY_IB           (1u << 10)
#define AURORA_GFX_DIRTY_PRIM_RESTART (1u << 11)
#define AURORA_GFX_DIRTY_CONS_RAST    (1u << 12)
#define AURORA_GFX_DIRTY_DEPTH_BOUNDS (1u << 13)
#define AURORA_GFX_DIRTY_ALL          0x3FFFu

   uint32_t gfx_dirty;
   uint32_t vb_dirty_mask;
   uint32_t last_vb_layout_slots;
   VkPipeline last_gfx_pipe;
   VkIndexType last_ib_type;
   bool last_topo_is_strip;
   bool gfx_state_dirty;
};

/* =========================================================================
 * Inline Memory Barrier Helper (ARM64 DSB SY for WC -> GPU / CPU visibility)
 * ========================================================================= */
static inline void
aurora_d3d12_cpu_dsb(void)
{
#if defined(_MSC_VER) && !defined(__clang__)
   MemoryBarrier();
#elif defined(__aarch64__) || defined(_M_ARM64) || defined(__arm64ec__) || defined(_M_ARM64EC)
   __asm__ volatile("dsb sy" ::: "memory");
#else
   MemoryBarrier();
#endif
}

/* =========================================================================
 * Logging & Cross-Module Helpers
 * ========================================================================= */
void aurora_d3d12_log(const char *fmt, ...);

/* Format table & clear value packing (aurora_d3d12_format.c) */
VkFormat aurora_d3d12_dxgi_to_vk_format(DXGI_FORMAT fmt);
uint32_t aurora_d3d12_format_bpp(DXGI_FORMAT fmt);
uint32_t aurora_d3d12_format_block_bytes(DXGI_FORMAT fmt);
uint32_t aurora_d3d12_format_block_dim(DXGI_FORMAT fmt);
bool aurora_d3d12_format_is_depth_stencil(DXGI_FORMAT fmt);
bool aurora_d3d12_format_has_stencil(DXGI_FORMAT fmt);
bool aurora_d3d12_format_is_stencil_srv(DXGI_FORMAT fmt);
bool aurora_d3d12_format_is_compressed(DXGI_FORMAT fmt);
bool aurora_d3d12_format_is_uint(DXGI_FORMAT fmt);
bool aurora_d3d12_format_is_sint(DXGI_FORMAT fmt);
bool aurora_d3d12_format_is_srgb(DXGI_FORMAT fmt);
uint32_t aurora_d3d12_format_plane_count(DXGI_FORMAT fmt);
VkImageAspectFlags aurora_d3d12_format_aspect_for_plane(DXGI_FORMAT fmt,
                                                        uint32_t plane);
VkFormat aurora_d3d12_format_raw_uint_vk(DXGI_FORMAT fmt, uint32_t *out_bpp);
void aurora_d3d12_convert_rtv_clear_color(DXGI_FORMAT fmt,
                                          const float rgba[4],
                                          VkClearColorValue *out);
bool aurora_d3d12_pack_uav_clear_bits(DXGI_FORMAT fmt, bool is_float,
                                      const void *values,
                                      uint32_t out_words[4],
                                      uint32_t *out_bpp,
                                      VkFormat *out_raw_vk);
void APIENTRY aurora_d3d12_CheckFormatSupport(D3D12DDI_HDEVICE hDevice,
                                              DXGI_FORMAT Format,
                                              UINT *pFormatSupport);
void APIENTRY aurora_d3d12_CheckMultisampleQualityLevels(
   D3D12DDI_HDEVICE hDevice, DXGI_FORMAT Format, UINT SampleCount,
   D3D12DDI_MULTISAMPLE_QUALITY_LEVEL_FLAGS Flags, UINT *pNumQualityLevels);
void aurora_d3d12_tile_shape(D3D12DDI_RESOURCE_TYPE res_type,
                             DXGI_FORMAT fmt,
                             uint32_t sample_count,
                             uint32_t *out_w,
                             uint32_t *out_h,
                             uint32_t *out_d);
void APIENTRY aurora_d3d12_GetMipPacking(D3D12DDI_HDEVICE hDevice,
                                         D3D12DDI_HRESOURCE hTiledResource,
                                         UINT *pNumPackedMips,
                                         UINT *pNumTilesForPackedMips);

/* Memory / Heaps / Resources (aurora_d3d12_memory.c) */
struct aurora_d3d12_resource *aurora_d3d12_find_resource_by_va(
   struct aurora_d3d12_device *dev, uint64_t gpu_va, uint64_t *out_offset);
bool aurora_d3d12_resource_is_cpu_readable(
   const struct aurora_d3d12_resource *res);
struct aurora_d3d12_res_ref *aurora_d3d12_res_ref_create(
   struct aurora_d3d12_resource *res);
void aurora_d3d12_res_ref_add(struct aurora_d3d12_res_ref *rr);
void aurora_d3d12_res_ref_release(struct aurora_d3d12_res_ref *rr);
static inline struct aurora_d3d12_resource *
aurora_d3d12_res_ref_live(const struct aurora_d3d12_res_ref *rr)
{
   return (rr && rr->alive) ? rr->res : NULL;
}
struct aurora_d3d12_resource *aurora_d3d12_find_resource_by_va_locked(
   struct aurora_d3d12_device *dev, uint64_t gpu_va, uint64_t *out_offset);
struct aurora_d3d12_res_ref *aurora_d3d12_find_resource_ref_by_va(
   struct aurora_d3d12_device *dev, uint64_t gpu_va, uint64_t *out_offset);
bool aurora_d3d12_resource_is_live(struct aurora_d3d12_device *dev,
                                   const struct aurora_d3d12_resource *res);
const uint8_t *aurora_d3d12_resource_map_cpu(struct aurora_d3d12_device *dev,
                                             struct aurora_d3d12_resource *res);
void aurora_d3d12_resource_unmap_cpu(struct aurora_d3d12_device *dev,
                                     struct aurora_d3d12_resource *res);
void aurora_d3d12_fill_memory_funcs_0025(D3D12DDI_DEVICE_FUNCS_CORE_0025 *f);
void aurora_d3d12_fill_memory_funcs_0040(D3D12DDI_DEVICE_FUNCS_CORE_0040 *f);
void aurora_d3d12_fill_memory_funcs_0054(D3D12DDI_DEVICE_FUNCS_CORE_0054 *f);
void aurora_d3d12_fill_memory_funcs_0075(D3D12DDI_DEVICE_FUNCS_CORE_0075 *f);
void aurora_d3d12_fill_memory_funcs_0088(D3D12DDI_DEVICE_FUNCS_CORE_0088 *f);

/* Descriptor heap / view helpers (aurora_d3d12_descriptors.c) */
void aurora_d3d12_view_ref_add(struct aurora_d3d12_view_ref *vr);
void aurora_d3d12_view_ref_release(struct aurora_d3d12_view_ref *vr);
VkImageView aurora_d3d12_view_ref_image_view(struct aurora_d3d12_view_ref *vr,
                                             VkImageView plain,
                                             uint32_t binding_image_dim);
struct aurora_d3d12_descriptor *aurora_d3d12_resolve_gpu_desc(
   struct aurora_d3d12_desc_heap *heap, uint64_t gpu_handle);
VkSampler aurora_d3d12_create_vk_sampler(struct aurora_d3d12_device *dev,
                                         const D3D12DDI_SAMPLER_DESC *desc);
void aurora_d3d12_fill_descriptor_funcs_0025(D3D12DDI_DEVICE_FUNCS_CORE_0025 *f);
void aurora_d3d12_fill_descriptor_funcs_0040(D3D12DDI_DEVICE_FUNCS_CORE_0040 *f);
void aurora_d3d12_fill_descriptor_funcs_0054(D3D12DDI_DEVICE_FUNCS_CORE_0054 *f);
void aurora_d3d12_fill_descriptor_funcs_0075(D3D12DDI_DEVICE_FUNCS_CORE_0075 *f);
void aurora_d3d12_fill_descriptor_funcs_0088(D3D12DDI_DEVICE_FUNCS_CORE_0088 *f);

/* Adapter / TLS queue-sync submit wait & ctx capture helpers (aurora_d3d12_adapter.c) */
void aurora_d3d12_set_pending_submit_wait(struct aurora_d3d12_device *dev,
                                          D3DKMT_HANDLE sync_obj,
                                          uint64_t value,
                                          const volatile uint64_t *cpu_va);
bool aurora_d3d12_clear_pending_submit_wait(void);
void aurora_d3d12_begin_submit_ctx_capture(struct aurora_d3d12_device *dev);
uint32_t aurora_d3d12_end_submit_ctx_capture(HANDLE *out_ctxs, uint32_t max_ctxs);

/* Shaders, Root Signatures, State Objects & PSOs (aurora_d3d12_shader.c) */
void aurora_d3d12_shader_cache_init(struct aurora_d3d12_device *dev);
void aurora_d3d12_shader_cache_destroy(struct aurora_d3d12_device *dev);
void aurora_d3d12_shader_cache_clear(struct aurora_d3d12_device *dev);
VkPipeline aurora_d3d12_pso_get_pipeline(struct aurora_d3d12_pso *pso,
                                         VkFormat active_dsv_fmt,
                                         uint32_t active_view_mask,
                                         int single_vi);
void aurora_d3d12_fill_shader_pso_funcs_0025(D3D12DDI_DEVICE_FUNCS_CORE_0025 *f);
void aurora_d3d12_fill_shader_pso_funcs_0040(D3D12DDI_DEVICE_FUNCS_CORE_0040 *f);
void aurora_d3d12_fill_shader_pso_funcs_0054(D3D12DDI_DEVICE_FUNCS_CORE_0054 *f);
void aurora_d3d12_fill_shader_pso_funcs_0075(D3D12DDI_DEVICE_FUNCS_CORE_0075 *f);
void aurora_d3d12_fill_shader_pso_funcs_0088(D3D12DDI_DEVICE_FUNCS_CORE_0088 *f);

/* Command Allocators / Pools / Recorders & Command Lists (aurora_d3d12_cmdlist.c) */
void aurora_d3d12_flush_deferred_descriptors(struct aurora_d3d12_cmdlist *cmd);
void aurora_d3d12_cmdlist_end_render_pass(struct aurora_d3d12_cmdlist *cmd);
void aurora_d3d12_cmdlist_bind_rt_resources(struct aurora_d3d12_cmdlist *cmd,
                                            struct aurora_d3d12_pso *rt_pso,
                                            struct aurora_d3d12_rootsig *rs);
void aurora_d3d12_destroy_uav_clear_state(struct aurora_d3d12_device *dev);
void aurora_d3d12_fill_cmdalloc_funcs_0025(D3D12DDI_DEVICE_FUNCS_CORE_0025 *f);
void aurora_d3d12_fill_cmdpool_funcs_0040(D3D12DDI_DEVICE_FUNCS_CORE_0040 *f);
void aurora_d3d12_fill_cmdpool_funcs_0054(D3D12DDI_DEVICE_FUNCS_CORE_0054 *f);
void aurora_d3d12_fill_cmdpool_funcs_0075(D3D12DDI_DEVICE_FUNCS_CORE_0075 *f);
void aurora_d3d12_fill_cmdpool_funcs_0088(D3D12DDI_DEVICE_FUNCS_CORE_0088 *f);
void aurora_d3d12_fill_cmdlist_table_0025(D3D12DDI_COMMAND_LIST_FUNCS_3D_0025 *f);
void aurora_d3d12_fill_cmdlist_table_0040(D3D12DDI_COMMAND_LIST_FUNCS_3D_0040 *f);
void aurora_d3d12_fill_cmdlist_table_0054(D3D12DDI_COMMAND_LIST_FUNCS_3D_0054 *f);
void aurora_d3d12_fill_cmdlist_table_0074(D3D12DDI_COMMAND_LIST_FUNCS_3D_0074 *f);
void aurora_d3d12_fill_cmdlist_table_0094(D3D12DDI_COMMAND_LIST_FUNCS_3D_0094 *f);
void aurora_d3d12_fill_render_pass_table_0043(D3D12DDI_RENDER_PASS_FUNCS_0043 *f);
void aurora_d3d12_fill_render_pass_table_0053(D3D12DDI_RENDER_PASS_FUNCS_0053 *f);
void aurora_d3d12_fill_video_decode_cmdlist_common_0063(
   D3D12DDI_COMMAND_LIST_FUNCS_VIDEO_DECODE_0063 *f);
void aurora_d3d12_fill_video_decode_cmdlist_common_0094(
   D3D12DDI_COMMAND_LIST_FUNCS_VIDEO_DECODE_0094 *f);
void aurora_d3d12_fill_video_encode_cmdlist_common_0082_0(
   D3D12DDI_COMMAND_LIST_FUNCS_VIDEO_ENCODE_0082_0 *f);
void aurora_d3d12_fill_video_encode_cmdlist_common_0094(
   D3D12DDI_COMMAND_LIST_FUNCS_VIDEO_ENCODE_0094 *f);
void aurora_d3d12_fill_video_process_cmdlist_common_0063(
   D3D12DDI_COMMAND_LIST_FUNCS_VIDEO_PROCESS_0063 *f);
void aurora_d3d12_fill_video_process_cmdlist_common_0094(
   D3D12DDI_COMMAND_LIST_FUNCS_VIDEO_PROCESS_0094 *f);

/* Queues, Fences, Queries, Command Signatures & DXGI (aurora_d3d12_queue.c) */
void aurora_d3d12_fill_queue_device_funcs_0025(D3D12DDI_DEVICE_FUNCS_CORE_0025 *f);
void aurora_d3d12_fill_queue_device_funcs_0040(D3D12DDI_DEVICE_FUNCS_CORE_0040 *f);
void aurora_d3d12_fill_queue_device_funcs_0054(D3D12DDI_DEVICE_FUNCS_CORE_0054 *f);
void aurora_d3d12_fill_queue_device_funcs_0075(D3D12DDI_DEVICE_FUNCS_CORE_0075 *f);
void aurora_d3d12_fill_queue_device_funcs_0088(D3D12DDI_DEVICE_FUNCS_CORE_0088 *f);
void aurora_d3d12_fill_queue_table(D3D12DDI_COMMAND_QUEUE_FUNCS_CORE_0001 *f);
void aurora_d3d12_fill_video_queue_table(D3D12DDI_COMMAND_QUEUE_FUNCS_VIDEO_0020 *f);
void aurora_d3d12_queue_sync_pending(struct aurora_d3d12_queue *q);
HRESULT aurora_d3d12_fill_dxgi_table(void *pTable, SIZE_T tableSize,
                                     uint64_t ddi_version);

/* Video Decode/Encode Caps & DDI Tables (aurora_d3d12_video.c) */
void aurora_d3d12_video_preopen_devices(void);
void aurora_d3d12_video_probe_live_caps(bool *out_avd_ready,
                                        uint32_t *out_avd_caps,
                                        bool *out_ave_ready,
                                        uint32_t *out_ave_caps);
void aurora_d3d12_fill_device_video_table_0082_0(
   D3D12DDI_DEVICE_FUNCS_VIDEO_0082_0 *f);
void aurora_d3d12_fill_cmdlist_video_decode_0063(
   D3D12DDI_COMMAND_LIST_FUNCS_VIDEO_DECODE_0063 *f);
void aurora_d3d12_fill_cmdlist_video_decode_0094(
   D3D12DDI_COMMAND_LIST_FUNCS_VIDEO_DECODE_0094 *f);
void aurora_d3d12_fill_cmdlist_video_encode_0082_0(
   D3D12DDI_COMMAND_LIST_FUNCS_VIDEO_ENCODE_0082_0 *f);
void aurora_d3d12_fill_cmdlist_video_encode_0094(
   D3D12DDI_COMMAND_LIST_FUNCS_VIDEO_ENCODE_0094 *f);
void aurora_d3d12_fill_cmdlist_video_process_0063(
   D3D12DDI_COMMAND_LIST_FUNCS_VIDEO_PROCESS_0063 *f);
void aurora_d3d12_fill_cmdlist_video_process_0094(
   D3D12DDI_COMMAND_LIST_FUNCS_VIDEO_PROCESS_0094 *f);

/* DXR Raytracing & State Objects (aurora_d3d12_rt.c) */
VkAccelerationStructureKHR aurora_d3d12_find_accel_struct_by_va(
   struct aurora_d3d12_device *dev, uint64_t gpu_va);
void aurora_d3d12_destroy_all_accel_structs(struct aurora_d3d12_device *dev);
void aurora_d3d12_release_accel_structs_for_resource(
   struct aurora_d3d12_device *dev, struct aurora_d3d12_resource *res);
void aurora_d3d12_fill_rt_device_funcs_0054(D3D12DDI_DEVICE_FUNCS_CORE_0054 *f);
void aurora_d3d12_fill_rt_device_funcs_0075(D3D12DDI_DEVICE_FUNCS_CORE_0075 *f);
void aurora_d3d12_fill_rt_device_funcs_0088(D3D12DDI_DEVICE_FUNCS_CORE_0088 *f);
void aurora_d3d12_fill_rt_cmdlist_funcs_0054(D3D12DDI_COMMAND_LIST_FUNCS_3D_0054 *f);
void aurora_d3d12_fill_rt_cmdlist_funcs_0074(D3D12DDI_COMMAND_LIST_FUNCS_3D_0074 *f);
void aurora_d3d12_fill_rt_cmdlist_funcs_0094(D3D12DDI_COMMAND_LIST_FUNCS_3D_0094 *f);
void aurora_d3d12_rt_set_pso1(struct aurora_d3d12_cmdlist *cmd,
                              struct aurora_d3d12_state_object *so);

/* Raytracing pipelines and collections (aurora_d3d12_rt_pipeline.c) */
void aurora_d3d12_flush_ww_heaps(struct aurora_d3d12_device *dev);
void aurora_d3d12_heap_promote_cpu_write(struct aurora_d3d12_heap *heap);
void aurora_d3d12_heap_disable_write_watch(struct aurora_d3d12_heap *heap);
/* Every command, view or address through which the GPU may write a resource
 * must be announced here before it is submitted. `offset` is relative to the
 * resource; the size is clamped, so AURORA_WHOLE_RESOURCE means "to the end".
 *
 * Shader writes are announced by views, root descriptors and barriers that name
 * the resource. The driver misses a buffer that has none of these: its address
 * is only in a shader record (local root signature) or in arguments the GPU
 * wrote, and it was promoted from COMMON or is covered by a barrier without a
 * resource. */
#define AURORA_WHOLE_RESOURCE UINT64_MAX
void aurora_d3d12_resource_note_gpu_write(struct aurora_d3d12_resource *res,
                                          uint64_t offset, uint64_t size);
void aurora_d3d12_note_gpu_write_va(struct aurora_d3d12_device *dev,
                                    uint64_t gpu_va, uint64_t size);
void aurora_d3d12_rt_pipeline_fill_device_0054(D3D12DDI_DEVICE_FUNCS_CORE_0054 *f);
void aurora_d3d12_rt_pipeline_fill_device_0075(D3D12DDI_DEVICE_FUNCS_CORE_0075 *f);
void aurora_d3d12_rt_pipeline_fill_device_0088(D3D12DDI_DEVICE_FUNCS_CORE_0088 *f);
void aurora_d3d12_rt_pipeline_fill_cmdlist_0054(D3D12DDI_COMMAND_LIST_FUNCS_3D_0054 *f);
void aurora_d3d12_rt_pipeline_fill_cmdlist_0074(D3D12DDI_COMMAND_LIST_FUNCS_3D_0074 *f);
void aurora_d3d12_rt_pipeline_fill_cmdlist_0094(D3D12DDI_COMMAND_LIST_FUNCS_3D_0094 *f);

/* Hook in aurora_d3d12_shader.c: resolves one dxil-spirv binding (`d3d`,
 * `vk` are the dxil-spirv structs of that remapper) through the ordinary
 * PSO root-signature remappers, adding the Vulkan binding to `pso`. */
enum aurora_d3d12_rt_remap_kind {
   AURORA_RT_REMAP_CBV = 0,
   AURORA_RT_REMAP_SRV = 1,
   AURORA_RT_REMAP_UAV = 2,
   AURORA_RT_REMAP_SAMPLER = 3,
};
bool aurora_d3d12_shader_remap_binding(struct aurora_d3d12_pso *pso,
                                       const struct aurora_d3d12_rootsig *rs,
                                       VkShaderStageFlags stage, unsigned kind,
                                       const void *d3d, void *vk);
void aurora_d3d12_rt_dispatch_rays(struct aurora_d3d12_cmdlist *cmd,
                                   const D3D12DDIARG_DISPATCH_RAYS_0054 *pArgs);
/* ExecuteIndirect with a DISPATCH_RAYS signature; args_va is the first
 * command's D3D12_DISPATCH_RAYS_DESC. */
void aurora_d3d12_rt_execute_indirect(struct aurora_d3d12_cmdlist *cmd,
                                      uint64_t args_va, uint32_t max_count,
                                      uint32_t stride, bool has_count_buffer);
