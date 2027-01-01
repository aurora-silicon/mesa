/*
 * Copyright 2010 Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */
#pragma once

#ifdef __cplusplus
extern "C" {
#endif

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

struct pipe_screen;
struct pipe_screen_config;
struct pipe_resource;
struct renderonly;

struct pipe_screen *agx_screen_create(int fd, struct renderonly *ro,
                                      const struct pipe_screen_config *config);

#ifdef _WIN32
struct agx_kmt_luid;

struct pipe_screen *agx_screen_create_d3dkmt(const struct agx_kmt_luid *luid,
                                             const void *rt_bridge);

struct pipe_resource *agx_resource_from_d3dkmt_allocation(
   struct pipe_screen *pscreen, const struct pipe_resource *templ,
   uint32_t allocation, size_t size, uint32_t linear_stride_B, bool linear,
   bool is_primary);

struct pipe_resource *agx_resource_from_d3dkmt_allocation_known(
   struct pipe_screen *pscreen, const struct pipe_resource *templ,
   uint32_t allocation, size_t size, uint32_t linear_stride_B, bool linear,
   bool is_primary, uint32_t kmd_flags);

struct pipe_resource *agx_resource_create_plane_alias(
   struct pipe_screen *pscreen, struct pipe_resource *parent,
   const struct pipe_resource *templ, uint32_t linear_stride_B,
   uint64_t offset_B);

uint32_t agx_resource_get_d3dkmt_allocation(struct pipe_resource *prsrc);

struct pipe_context;
struct pipe_query;
union pipe_query_result;
bool agx_context_get_last_submit_fence(struct pipe_context *pctx,
                                       uint32_t *out_sync_handle,
                                       uint64_t *out_fence_value);
/* For a present on a queue of its own: agx_d3dkmt_present_fence(). */
bool agx_context_present_fence(struct pipe_context *pctx,
                               uint32_t *out_sync_handle,
                               uint64_t *out_fence_value);
void agx_context_present_signalled(struct pipe_context *pctx, uint64_t value);
bool agx_context_ensure_queue(struct pipe_context *pctx);
void agx_context_flush_deferred(struct pipe_context *pctx);
bool agx_resource_has_active_writer(struct pipe_context *pctx,
                                    struct pipe_resource *prsrc);
bool agx_resource_has_pending_writer(struct pipe_context *pctx,
                                     struct pipe_resource *prsrc);
bool agx_get_query_result_no_submit(struct pipe_context *pctx,
                                    struct pipe_query *pquery,
                                    union pipe_query_result *vresult);
void agx_context_sync_all(struct pipe_context *pctx);
void agx_context_sync_resource(struct pipe_context *pctx,
                               struct pipe_resource *prsrc);

/* Steady-state tuning for a D3DKMT screen, applied by a frontend before it
 * creates contexts. `bo_cache_floor`: bytes of idle BOs never aged out of the
 * BO cache (0 keeps the default aging). `async_residency`: defer MakeResident
 * and VA MAP completion to GPU-side waits at the next submit (see
 * agx_d3dkmt_set_async_residency). */
void agx_screen_tune_d3dkmt(struct pipe_screen *pscreen,
                            uint64_t bo_cache_floor, bool async_residency);
#endif

#ifdef __cplusplus
}
#endif
