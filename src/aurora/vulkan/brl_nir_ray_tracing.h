/*
 * Copyright © 2021 Google
 * Copyright © 2023 Valve Corporation
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * NIR builders for Borealis's software BVH traversal, ported from
 * lavapipe (src/gallium/frontends/lavapipe/nir/lvp_nir.h).
 */

#ifndef BRL_NIR_RAY_TRACING_H
#define BRL_NIR_RAY_TRACING_H

#include "nir.h"
#include "nir_builder.h"

nir_def *brl_mul_vec3_mat(nir_builder *b, nir_def *vec, nir_def *matrix[],
                         bool translation);

void brl_load_wto_matrix(nir_builder *b, nir_def *instance_addr,
                        nir_def **node_data, nir_def **out);

nir_def *brl_load_vertex_position(nir_builder *b, nir_def *primitive_addr,
                                 uint32_t index);

struct brl_ray_traversal_args;

struct brl_ray_flags {
   nir_def *force_opaque;
   nir_def *force_not_opaque;
   nir_def *terminate_on_first_hit;
   nir_def *no_cull_front;
   nir_def *no_cull_back;
   nir_def *no_cull_opaque;
   nir_def *no_cull_no_opaque;
   nir_def *no_skip_triangles;
   nir_def *no_skip_aabbs;
};

struct brl_leaf_intersection {
   nir_def *node_addr;
   nir_def *primitive_id;
   nir_def *geometry_id_and_flags;
   nir_def *opaque;
};

typedef void (*brl_aabb_intersection_cb)(nir_builder *b,
                                        struct brl_leaf_intersection *intersection,
                                        const struct brl_ray_traversal_args *args,
                                        const struct brl_ray_flags *ray_flags);

struct brl_triangle_intersection {
   struct brl_leaf_intersection base;

   nir_def *t;
   nir_def *frontface;
   nir_def *barycentrics;
};

typedef void (*brl_triangle_intersection_cb)(nir_builder *b,
                                            struct brl_triangle_intersection *intersection,
                                            const struct brl_ray_traversal_args *args,
                                            const struct brl_ray_flags *ray_flags);

struct brl_ray_traversal_vars {
   /* For each accepted hit, tmax will be set to the t value. This allows for automatic intersection
    * culling.
    */
   nir_deref_instr *tmax;

   /* Those variables change when entering and exiting BLASes. */
   nir_deref_instr *origin;
   nir_deref_instr *dir;
   nir_deref_instr *inv_dir;

   /* The base address of the current TLAS/BLAS. */
   nir_deref_instr *bvh_base;

   nir_deref_instr *current_node;

   nir_deref_instr *stack_base;
   nir_deref_instr *stack_ptr;
   nir_deref_instr *stack;

   /* Information about the current instance used for culling. */
   nir_deref_instr *instance_addr;
   nir_deref_instr *sbt_offset_and_flags;
};

struct brl_ray_traversal_args {
   nir_def *root_bvh_base;
   nir_def *flags;
   nir_def *cull_mask;
   nir_def *origin;
   nir_def *tmin;
   nir_def *dir;

   struct brl_ray_traversal_vars vars;

   brl_aabb_intersection_cb aabb_cb;
   brl_triangle_intersection_cb triangle_cb;

   void *data;
};

/* Builds the ray traversal loop and returns whether traversal is incomplete, similar to
 * rayQueryProceedEXT. Traversal will only be considered incomplete, if one of the specified
 * callbacks breaks out of the traversal loop.
 */
nir_def *brl_build_ray_traversal(nir_builder *b,
                                const struct brl_ray_traversal_args *args);

bool brl_nir_lower_ray_queries(struct nir_shader *shader);

/* Device-provided M5 hardware intersector geometry for compute ray queries.
 * When non-NULL on a compute shader, brl_nir_lower_m5_ray_queries() lowers
 * traversal to the hardware intersector with automatic software fallback for
 * candidate overflow or invalid ray edge cases. */
struct brl_m5_rt_hw_config {
   uint64_t scs_layout;
   uint32_t cliques;
   uint32_t stacks_end;
   uint32_t driver_end;
   uint32_t user_start;
   uint32_t levels;
   uint32_t user_B;
   uint32_t driver_B;
};

/* VK_KHR_ray_query on the native M5 acceleration-structure format
 * (brl_nir_lower_m5_ray_queries.c). */
bool brl_nir_lower_m5_ray_queries(struct nir_shader *shader,
                                 const struct brl_m5_rt_hw_config *hw);

#endif /* BRL_NIR_RAY_TRACING_H */
