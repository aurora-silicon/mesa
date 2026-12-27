/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * Opt-in diagnostic tracer for post-trace compute streams and TLAS bounds.
 *
 * Activated only when HK_DIAG_POST9=<path|"-" for stderr> is set; otherwise
 * hk_device::diag_post9 is NULL and all hooks are predicted-not-taken checks.
 *
 * Environment variables:
 *   HK_DIAG_POST9=<path|"-">            Output log path (unset = disabled).
 *   HK_DIAG_POST9_FRAMES=<csv>          Target RT frame numbers F to split
 *                                       (default "120,180,360,660"). For each
 *                                       target F, frame F-1 is recorded
 *                                       UNSPLIT (authentic barrier/flush state
 *                                       and unsplit end-stamp duration) and
 *                                       frame F is recorded SPLIT (per-dispatch
 *                                       sequential CDM submissions with
 *                                       firmware end-stamps).
 *   HK_DIAG_POST9_MIN_DISPATCHES=<N>    Minimum dispatch count in a non-RT,
 *                                       non-split compute stream to dump its
 *                                       ordered dispatch list (default 20).
 *   HK_DIAG_POST9_TLAS=<0|1>            Enable safe GPU-copy TLAS root AABB
 *                                       readback (VA+0x50..0x67, VA+0xb0;
 *                                       default 1).
 *   HK_DIAG_POST9_DUMP=<dir>            Optional directory to dump final NIR
 *                                       and shader binaries (cs-<hash>.nir/bin).
 */
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "util/macros.h"
#include "util/u_dynarray.h"
#include "vulkan/vulkan_core.h"

struct hk_device;
struct hk_queue;
struct hk_cmd_buffer;
struct hk_cs;
struct hk_shader;
struct hk_ray_tracing_pipeline;
struct nir_shader;
struct drm_asahi_cmd_compute;
struct vk_queue_submit;
struct agx_grid;

struct hk_diag_post9;
struct hk_diag_post9_submit;

enum hk_diag_post9_evt_kind {
   HK_DIAG_EVT_CS = 0,
   HK_DIAG_EVT_META = 1,
   HK_DIAG_EVT_RT_SINGLE = 2,
   HK_DIAG_EVT_RT_SELECT = 3,
   HK_DIAG_EVT_PRECOMP = 4,
};

/* hk_CmdPipelineBarrier2 branch & condition bits recorded since prev dispatch */
enum hk_diag_bar_bits {
   HK_DIAG_BAR_DEFER_ATT           = 1u << 0,
   HK_DIAG_BAR_XFER_CHAIN_WEAK     = 1u << 1,
   HK_DIAG_BAR_XFER_CHAIN_FLUSH    = 1u << 2,
   HK_DIAG_BAR_WEAK_NO_FLUSH       = 1u << 3,
   HK_DIAG_BAR_WEAK_PURE_SSBO      = 1u << 4,
   HK_DIAG_BAR_WEAK_DEFER_OPT_IMG  = 1u << 5,
   HK_DIAG_BAR_WEAK_BUF_WITH_IMG   = 1u << 6,
   HK_DIAG_BAR_XFER_DEFER_VIS      = 1u << 7,
   HK_DIAG_BAR_COHERENT_XFER_DEFER = 1u << 8,
   HK_DIAG_BAR_ORD_MEM_SCOPE       = 1u << 9,
   HK_DIAG_BAR_DEFER_GFX_VIS       = 1u << 10,
   HK_DIAG_BAR_NON_CDM_SRC_ONLY    = 1u << 11,
   HK_DIAG_BAR_IMMED_FLUSH         = 1u << 12,
   HK_DIAG_BAR_IMMED_FLUSH_MEM     = 1u << 13,
   HK_DIAG_BAR_IMMED_FLUSH_IMG     = 1u << 14,
   HK_DIAG_BAR_IMMED_FLUSH_NONEED  = 1u << 15,
   HK_DIAG_BAR_READS_ONLY          = 1u << 16,
   HK_DIAG_BAR_EXEC_ONLY           = 1u << 17,
   HK_DIAG_BAR_PURE_SSBO_OK        = 1u << 18,
   HK_DIAG_BAR_ALIAS_SCOPE         = 1u << 19,
   HK_DIAG_BAR_OPT_IMG_ALIAS       = 1u << 20,
   HK_DIAG_BAR_UNFLUSHED_AVAIL     = 1u << 21,
   HK_DIAG_BAR_INDIRECT_READ       = 1u << 22,
   HK_DIAG_BAR_MEM_READ            = 1u << 23,
   HK_DIAG_BAR_IMG_LAYOUT_CHANGE   = 1u << 24,
   HK_DIAG_BAR_IMG_UNDEF           = 1u << 25,
   HK_DIAG_BAR_VIS_CLEAN_FAIL      = 1u << 26,
   HK_DIAG_BAR_LAYOUT_CLEAN_FAIL   = 1u << 27,
   HK_DIAG_BAR_SSBO_EX_FAIL        = 1u << 28,
   HK_DIAG_BAR_HAD_CS              = 1u << 29,
};

/* hk_agx3_prepare_cdm_launch_bloom & caller flush reason bits */
enum hk_diag_flush_reason_bits {
   HK_DIAG_FL_ROBUST              = 1u << 0,
   HK_DIAG_FL_INDIRECT_VDM        = 1u << 1,
   HK_DIAG_FL_DGC_PREP            = 1u << 2,
   HK_DIAG_FL_PRE_GFX_OVERLAP     = 1u << 3,
   HK_DIAG_FL_ATT                 = 1u << 4,
   HK_DIAG_FL_XFER                = 1u << 5,
   HK_DIAG_FL_MEM_READ            = 1u << 6,
   HK_DIAG_FL_IMG_WRITE           = 1u << 7,
   HK_DIAG_FL_IMG_BLOOM_HIT       = 1u << 8,
   HK_DIAG_FL_IMG_META_BLOCK      = 1u << 9,
   HK_DIAG_FL_IMG_NEEDS_FLUSH     = 1u << 10,
   HK_DIAG_FL_SSBO_BAR_END        = 1u << 11,
   HK_DIAG_FL_SSBO_IMG            = 1u << 12,
   HK_DIAG_FL_CALL_INDIRECT       = 1u << 13,
   HK_DIAG_FL_CALL_XFER           = 1u << 14,
   HK_DIAG_FL_CALL_IMG_WRITE      = 1u << 15,
   HK_DIAG_FL_CALL_SHADER_SSBO    = 1u << 16,
   HK_DIAG_FL_CALL_INTERNAL_GFX   = 1u << 17,
   HK_DIAG_FL_CALL_IND_GROUPS     = 1u << 18,
   HK_DIAG_FL_MEM_SCOPE           = 1u << 19,
   HK_DIAG_FL_PEND_IMG_ARMED      = 1u << 20,
   HK_DIAG_FL_PEND_SSBO_ARMED     = 1u << 21,
   HK_DIAG_FL_PEND_XFER_ARMED     = 1u << 22,
   HK_DIAG_FL_PEND_MEM_READ_ARMED = 1u << 23,
   HK_DIAG_FL_DESC_BUF_ACTIVE     = 1u << 24,
   HK_DIAG_FL_LIVE_LIN_ALIAS      = 1u << 25,
   HK_DIAG_FL_ACCESS_BLOOM_ALL    = 1u << 26,
   HK_DIAG_FL_WRITE_BLOOM_ALL     = 1u << 27,
   HK_DIAG_FL_PEND_BLOOM_ALL      = 1u << 28,
   HK_DIAG_FL_DIRTY_BLOOM_ALL     = 1u << 29,
   HK_DIAG_FL_PRECOMP_CALL        = 1u << 30,
};

struct hk_diag_post9_accum {
   uint16_t bar_count;
   uint16_t bar_mem;
   uint16_t bar_buf;
   uint16_t bar_img;
   uint64_t bar_src_stage;
   uint64_t bar_dst_stage;
   uint64_t bar_src_access;
   uint64_t bar_dst_access;
   uint32_t bar_branch_mask;

   uint16_t flushes_emitted;
   uint16_t flushes_mem;
   uint32_t flush_reason_mask;

   uint64_t dirty_bloom;
   uint64_t pending_bloom;
   uint64_t bar_img_bloom;
   uint64_t access_bloom;
   uint64_t write_bloom;

   bool elide_prev;
   bool strong_tail;
};

struct hk_diag_post9_event {
   uint8_t kind;          /* enum hk_diag_post9_evt_kind */
   uint8_t indirect_mode; /* 0=direct, 1=ind_groups, 2=ind_helper, 3=ind_local, 4=batched */
   uint16_t extra_id;     /* precomp idx or RT kernel count */
   uint32_t shader_hash;
   char name[48];

   uint32_t gx, gy, gz;
   uint16_t lx, ly, lz;
   uint64_t total_threads;

   uint32_t instrs;
   uint16_t gprs;
   uint16_t occ_threads;
   uint16_t spills;
   uint32_t scratch;
   uint8_t flags; /* bit0=rq, 1=w_img, 2=r_img, 3=w_texel, 4=r_texel, 5=atomics, 6=loops */

   struct hk_diag_post9_accum pre;
};

struct hk_diag_post9_tlas_sample {
   uint64_t point;      /* populated at submit time */
   uint64_t tlas_seq;
   uint32_t rt_frame;
   uint32_t slot;       /* slot index in tlas_bo */
   uint32_t mode;       /* BUILD=0, UPDATE=1 */
   uint32_t build_flags;
   uint32_t instances;  /* UINT32_MAX if indirect */
   uint8_t indirect;
   uint64_t dst_va;
   uint64_t dst_size;
};

struct hk_diag_post9_cmd {
   bool active;           /* true if recording events for this CB */
   bool sample_unsplit;   /* true on F-1 RT CB */
   bool sample_split;     /* true on F RT CB */
   bool sample_other_cs;  /* true on non-RT CBs during sampled RT frames */
   bool split_active;     /* true while splitting RT1+RT8 dispatches */
   bool in_atomic;        /* suppresses nested splits/logging inside helpers */
   bool mark_next_nomerge;
   bool rt_frame_claimed;
   uint32_t rt_frame;
   uint32_t trace_count;
   struct hk_cs *pending_dep_prev;
   struct hk_diag_post9_accum accum;
   struct util_dynarray tlas_samples; /* struct hk_diag_post9_tlas_sample */
};

void hk_diag_post9_init(struct hk_device *dev);
void hk_diag_post9_finish(struct hk_device *dev);

void hk_diag_post9_note_shader_nir(struct hk_device *dev,
                                   struct hk_shader *shader,
                                   struct nir_shader *nir, unsigned stage);

void hk_diag_post9_cmd_begin(struct hk_cmd_buffer *cmd);
void hk_diag_post9_cmd_reset(struct hk_cmd_buffer *cmd);
void hk_diag_post9_cmd_destroy(struct hk_cmd_buffer *cmd);

void hk_diag_post9_begin_trace_rays(struct hk_cmd_buffer *cmd);
void hk_diag_post9_end_trace_rays(struct hk_cmd_buffer *cmd);
void hk_diag_post9_note_rt_single_kick(struct hk_cmd_buffer *cmd,
                                       struct hk_cs *cs,
                                       const struct hk_ray_tracing_pipeline *pipeline,
                                       bool need_barrier);

void hk_diag_post9_maybe_split_before_dispatch(struct hk_cmd_buffer *cmd);

void hk_diag_post9_note_barrier(struct hk_cmd_buffer *cmd,
                                const VkDependencyInfo *dep,
                                uint32_t branch_mask,
                                uint64_t dirty_bloom,
                                uint64_t bar_img_bloom);

void hk_diag_post9_note_flush(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                              bool memory_scope);

void hk_diag_post9_note_prepare(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                                uint32_t reason_mask,
                                uint64_t dirty_bloom, uint64_t pending_bloom,
                                uint64_t access_bloom, uint64_t write_bloom);

void hk_diag_post9_note_caller_flush_bits(struct hk_cmd_buffer *cmd,
                                          uint32_t bits);

void hk_diag_post9_note_elide_prev(struct hk_cmd_buffer *cmd, bool elided);

void hk_diag_post9_note_dispatch(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                                 const struct hk_shader *shader,
                                 const uint32_t groups[3],
                                 const uint32_t local[3],
                                 uint64_t total_threads,
                                 uint8_t indirect_mode, bool is_meta,
                                 bool is_rt_single);

void hk_diag_post9_note_precomp(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                                unsigned idx, const uint32_t threads[3],
                                const uint32_t local[3], bool indirect,
                                bool strong_tail);

void hk_diag_post9_probe_tlas(
   struct hk_cmd_buffer *cmd, uint32_t infoCount,
   const VkAccelerationStructureBuildGeometryInfoKHR *pInfos,
   const VkAccelerationStructureBuildRangeInfoKHR *const *ppBuildRangeInfos,
   const VkDeviceAddress *pIndirectDeviceAddresses);

struct hk_diag_post9_submit *
hk_diag_post9_begin_submit(struct hk_device *dev, struct hk_queue *queue,
                           const struct vk_queue_submit *submit);

void hk_diag_post9_compute(struct hk_diag_post9_submit *s,
                           struct hk_device *dev, const struct hk_cs *cs,
                           struct drm_asahi_cmd_compute *c,
                           unsigned cmdbuf_index, unsigned command_index,
                           size_t header_offset);

void hk_diag_post9_note_barriers(struct hk_diag_post9_submit *s,
                                 const void *payload, size_t begin, size_t end);

void hk_diag_post9_end_submit(struct hk_diag_post9_submit *s,
                              struct hk_device *dev, struct hk_queue *queue,
                              const struct vk_queue_submit *submit,
                              VkResult result, bool untouched);
