/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include "aurora/lib/agx_chip.h"
#include "brl_private.h"
#include "vk_query_pool.h"

struct agx_bo;

struct brl_query_pool {
   struct vk_query_pool vk;

   uint64_t query_start;
   uint64_t query_stride;

   struct agx_bo *bo;
   void *bo_map;

   /* For timestamp queries, the kernel-assigned timestamp buffer handle. On
    * the native AGX3 path, occlusion pools bind their availability slots the
    * same way, so the render that ends a query can mark it available through
    * its own retirement timestamp (0 if binding failed). Unused for all other
    * query types.
    */
   uint32_t handle;

   /* log2 of the availability slot size in 32-bit words: 1 for native AGX3
    * occlusion pools (64-bit timestamp slots), 0 otherwise. */
   uint8_t avail_shift;

   unsigned oq_queries;
   bool oq_any_allocated;

   /* Occlusion queries: the queue and timeline point of the latest
    * submission that ended each query, point 0 if none since the last host
    * reset. */
   struct brl_oq_submit {
      struct brl_queue *queue;
      uint64_t point;
   } *oq_submit;
};

struct brl_cmd_buffer;
struct brl_cs;
struct brl_device;
struct brl_queue;
struct util_dynarray;

/* Whether vkCmdResetQueryPool batches consecutive resets into one trailing
 * CDM cache flush (emit_zero_queries_g17p() + brl_flush_query_resets()). */
static inline bool
brl_query_reset_batch_supported(enum agx_chip chip)
{
   return agx_chip_native_or_m5(chip);
}

/* Whether multiview set_available query zeroing publishes availability through
 * 32-bit brl_g17p_meta_fill_addr(). Restricted to HAL200/G15 native AGX3 with
 * 32-bit availability slots (avail_shift == 0): 64-bit stamped availability
 * slots (avail_shift == 1) and M5 publish inline through
 * libagx_reset_query_struct() so the upper 32 bits remain zero (value 1, never
 * 0x0000000100000001 which brl_GetQueryPoolResults() treats as a kernel
 * retirement timestamp). */
static inline bool
brl_query_reset_publish_meta_fill(enum agx_chip chip, uint8_t avail_shift)
{
   return avail_shift == 0 && agx_chip_native_agx3(chip);
}

struct brl_oq_end {
   struct brl_query_pool *pool;
   uint32_t query;
};

struct brl_ts_query_reset {
   struct brl_query_pool *pool;
   uint32_t first_query;
   uint32_t query_count;
};

enum brl_host_qreset_conflict {
   BRL_HOST_QRESET_OK = 0,
   BRL_HOST_QRESET_CONFLICT_UNAVAILABLE,
   BRL_HOST_QRESET_CONFLICT_STAMP,
   BRL_HOST_QRESET_CONFLICT_GPU_ACCESS,
   BRL_HOST_QRESET_CONFLICT_BUDGET,
};

/* Record the queue timeline point that the submission of cmd signals. */
void brl_query_note_submit(struct brl_cmd_buffer *cmd, struct brl_queue *queue,
                          uint64_t point);
/* Forget it again when the kernel refused that submission. */
void brl_query_forget_submit(struct brl_cmd_buffer *cmd, struct brl_queue *queue,
                            uint64_t point);

void brl_finish_dispatched_imm_writes(struct brl_cmd_buffer *cmd,
                                     struct brl_cs *cs, struct brl_cs *dst,
                                     struct util_dynarray *writes);

void brl_query_stamps_init(struct brl_device *dev);
void brl_query_stamps_finish(struct brl_device *dev);
void brl_query_stamps_unbind(struct brl_device *dev, uint32_t handle);
void brl_query_stamps_clear_queue(struct brl_device *dev, struct brl_queue *queue);
bool brl_query_stamps_conflict(struct brl_device *dev, struct brl_queue *queue,
                              uint64_t current_point, const struct brl_cs *cs);
bool brl_query_stamps_host_reset_conflict(
   struct brl_device *dev, const struct brl_ts_query_reset *resets,
   unsigned count, enum brl_host_qreset_conflict *reason_out);
void brl_query_stamps_note_cs(struct brl_device *dev, struct brl_queue *queue,
                             uint64_t point, const struct brl_cs *cs);
void brl_query_stamps_note_req(struct brl_device *dev, struct brl_queue *queue,
                              uint64_t point, uint32_t handle,
                              uint32_t offset_B);
void brl_query_stamps_note_untracked_access(struct brl_device *dev,
                                           struct brl_queue *queue,
                                           uint64_t point);
bool brl_cmd_is_pure_ts_qreset(const struct brl_cmd_buffer *cmd);
void brl_host_reset_timestamp_queries(const struct brl_ts_query_reset *resets,
                                     unsigned count);

VK_DEFINE_NONDISP_HANDLE_CASTS(brl_query_pool, vk.base, VkQueryPool,
                               VK_OBJECT_TYPE_QUERY_POOL)
