/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <stdbool.h>
#include <stdint.h>
#include "aurora/compiler/agx_mesh_abi.h"
#include "aurora/compiler/agx_nir_agx3c_mesh.h"
#include "aurora/lib/agx_vdm_mesh_core.h"
#include "util/simple_mtx.h"
#include "util/u_dynarray.h"

struct agx_batch;
struct agx_bo;
struct agx_compiled_shader;
struct agx_context;
struct agx_device;
struct agx_linked_shader;
struct agx_screen;
struct agx_unlinked_uvs_layout;
struct pipe_context;
struct pipe_grid_info;

/* G17P native mesh launch bounds (matching Borealis). */
#define AGX_MESH_LAUNCH_WGS   ((1u << 19) - 1)
#define AGX_MESH_LAUNCH_MAX_Y 65535u
#define AGX_MESH_LAUNCHES_MAX 10u
#define AGX_TASK_CHILD_ROW    32768u

/* Pipeline statistics flags in agx_draw_uniforms::mesh_stat_flags. */
#define AGX_MESH_STAT_TS_INVOCATIONS BITFIELD_BIT(0)
#define AGX_MESH_STAT_MS_INVOCATIONS BITFIELD_BIT(1)

struct agx_mesh_screen {
   simple_mtx_t lock;

   /* Static BO holding {launch, 0} pairs for launch = 0..AGX_MESH_LAUNCHES_MAX-1,
    * bound via AGX_SYSVAL_TABLE_PARAMS during G17P mesh draws. */
   struct agx_bo *launch_indices;

   /* Internal 3-thread object programs for mesh-only and G17P SW-task draws. */
   struct agx_compiled_shader *predicated_object;
   struct agx_linked_shader *predicated_object_linked;
   struct agx_compiled_shader *sw_task_object;
   struct agx_linked_shader *sw_task_object_linked;

   /* Interned G17P per-primitive layouts (1-based IDs; 0 = none). */
   struct util_dynarray prim_layouts; /* struct agx_m5_mesh_varyings */
};

struct agx_mesh_shader_info {
   uint64_t per_primitive_outputs;
   uint32_t max_vertices;
   uint32_t max_primitives;
   uint32_t payload_size_B;
   uint32_t g17p_storage_B;
   uint32_t spill_B;
   uint32_t prim_layout_id;
   uint16_t primitive_stride_B;
   uint16_t local_size[3];
   uint8_t prim;
   bool reads_num_workgroups;
   bool reads_draw_id;
   bool has_task;
   bool m5_hw_task;
   bool m5_task_replay;
};

struct asahi_ts_shader_key {
   bool custom_borders;
   bool m5_task_replay;
   bool m5_no_grid_record;
   uint8_t pad;
};
static_assert(sizeof(struct asahi_ts_shader_key) == 4, "no holes");

struct asahi_ms_shader_key {
   bool custom_borders;
   bool has_task;
   bool clip_m1_1;
   bool viewport_remap;
   bool link_uvs;
   uint8_t pad[3];
   uint64_t flat_varyings;
   uint64_t linear_varyings;
};
static_assert(sizeof(struct asahi_ms_shader_key) == 24, "no holes");

bool agx_has_mesh_shader(const struct agx_device *dev);

void agx_mesh_screen_init(struct agx_screen *screen);
void agx_mesh_screen_finish(struct agx_screen *screen);

uint32_t agx_mesh_intern_prim_layout(struct agx_screen *screen,
                                     const struct agx_m5_mesh_varyings *v);
bool agx_mesh_lookup_prim_layout(struct agx_screen *screen, uint32_t id,
                                 struct agx_m5_mesh_varyings *out);

bool agx_mesh_fs_reads_primitive_input(const nir_shader *nir);
bool agx_mesh_lower_fragment(struct agx_screen *screen, nir_shader *nir,
                             uint32_t g17p_prim_layout_id, bool mesh_fs);

bool agx_mesh_lower_task(struct agx_device *dev, nir_shader *nir,
                         const struct asahi_ts_shader_key *key,
                         struct agx_mesh_shader_info *info);
bool agx_mesh_lower_mesh(struct agx_screen *screen, nir_shader *nir,
                         const struct asahi_ms_shader_key *key,
                         struct agx_unlinked_uvs_layout *uvs,
                         struct agx_mesh_shader_info *info);

nir_shader *agx_mesh_build_m5_task_replay_nir(unsigned payload_size_B);

void agx_draw_mesh_tasks(struct pipe_context *pctx,
                         const struct pipe_grid_info *info);

/* Hooks implemented in agx_state.c and shared with agx_mesh.c. */
struct agx_compiled_shader *
agx_mesh_compile_internal_object(struct agx_device *dev, nir_shader *nir);
struct agx_linked_shader *
agx_mesh_link_program(struct agx_device *dev, struct agx_compiled_shader *cs);
void agx_mesh_delete_compiled(struct agx_device *dev,
                              struct agx_compiled_shader *cs,
                              struct agx_linked_shader *linked);
bool agx_mesh_emit_draw_state_and_launch(
   struct agx_batch *batch, struct agx_compiled_shader *ms,
   struct agx_linked_shader *linked_ms, struct agx_compiled_shader *object,
   struct agx_linked_shader *linked_object, bool is_hw_task_object,
   uint64_t object_param_va, const uint32_t *m5_task_grid,
   uint64_t *dispatch_threads_va_out);
bool agx_mesh_emit_g17p_continuation(
   struct agx_batch *batch, struct agx_compiled_shader *ms,
   struct agx_linked_shader *linked_ms, struct agx_compiled_shader *object,
   struct agx_linked_shader *linked_object, uint32_t launch,
   uint64_t object_param_va);
bool agx_mesh_prepare_common_state(struct agx_context *ctx,
                                   struct agx_batch *batch,
                                   uint32_t draw_id,
                                   uint64_t grid_addr,
                                   bool has_task,
                                   bool whole,
                                   uint64_t task_record);
uint64_t agx_mesh_get_batch_heap(struct agx_batch *batch);
bool agx_mesh_ensure_cdm(struct agx_batch *batch, size_t space);
