/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#ifndef BRL_ACCELERATION_STRUCTURE_H
#define BRL_ACCELERATION_STRUCTURE_H

#include "brl_agx3_as_format.h"
#include "brl_bvh.h"

#include "vk_acceleration_structure.h"

struct brl_device;
struct brl_cmd_buffer;
struct agx_scs_layout_gen2;
struct vk_buffer;
bool brl_gen1_publish_buffer_as_addresses(struct brl_device *dev,
                                         const struct vk_buffer *buffer);
uint64_t brl_gen1_upload_as_table(struct brl_cmd_buffer *cmd);
uint64_t brl_gen1_as_metadata_addr(struct brl_cmd_buffer *cmd,
                                  struct vk_acceleration_structure *as);
struct brl_agx3_plan_args;

void brl_gen1_rq_finish(struct brl_device *dev);
void brl_host_as_device_finish(struct brl_device *dev);
VkResult brl_device_init_accel_struct_state(struct brl_device *device);
void brl_device_finish_accel_struct_state(struct brl_device *device);
void brl_m5_as_buffer_bound(struct brl_device *dev, struct vk_buffer *buffer);

/* Plans, encodes and finalizes one triangle AS from common build IR, with
 * internal phase barriers and a GPU-written indirect node count. */
VkResult brl_cmd_build_agx3_from_ir(VkCommandBuffer command_buffer,
                                 const struct brl_agx3_plan_args *args,
                                 VkDeviceAddress node_status,
                                 VkDeviceAddress envelope_status,
                                 uint32_t slot_bias);

/* The SPIR-V that the node encoding and refit pipelines of each native AS
 * format are created from; brl_agx3_as_format_for_chip() selects the format.
 * GEN1 also has a triangle-pair encoder, M5 a batched one. */
const uint32_t *brl_agx3_node_encoder_spirv(enum agx_chip chip, size_t *size_B);
const uint32_t *brl_agx3_refit_spirv(enum agx_chip chip, size_t *size_B);
const uint32_t *brl_gen1_agx3_plan_spirv(bool fused, bool pairs, size_t *size_B);
const uint32_t *brl_gen1_agx3_node_encoder_spirv(bool pairs, size_t *size_B);
/* A GEN1 leaf or refit encoder program and its pipeline name. */
struct brl_gen1_program {
   const char *name;
   const uint32_t *code;
   size_t size_B;
};
/* The GEN1 encoders that place triangle leaf records: quantized blocks first
 * (G16, G17), or records first (G15, brl_agx3_gen1_records_first(); BRL_AGX3_LEAF_RECORD_SLOT_*). */
struct brl_gen1_leaf_programs {
   struct brl_gen1_program node, node_pairs, refit_encode,
      refit_encode_triangles, refit_encode_triangles_batched,
      refit_encode_direct, refit_encode_direct_batched;
};
const struct brl_gen1_leaf_programs *brl_gen1_leaf_programs(bool records_first);
const uint32_t *brl_gen1_agx3_refit_spirv(size_t *size_B);
const uint32_t *brl_gen1_agx3_refit_top_spirv(size_t *size_B);
const uint32_t *brl_gen1_agx3_refit_encode_direct_spirv(size_t *size_B);
const uint32_t *brl_m5_agx3_node_encoder_spirv(size_t *size_B);
const uint32_t *brl_m5_agx3_refit_spirv(size_t *size_B);

uint64_t brl_gen1_ray_query_scs_layout(const struct brl_device *dev);
uint64_t brl_gen1_query_state(struct brl_cmd_buffer *cmd,
                            const struct agx_scs_layout_gen2 *scs);

/* Writes one 64-bit property of a software-format (M1-M4) acceleration
 * structure to dst on the GPU (VkQueryType selects which). */
void brl_soft_as_write_property(VkCommandBuffer commandBuffer,
                               struct vk_acceleration_structure *as,
                               VkQueryType type, uint64_t dst);

#endif /* BRL_ACCELERATION_STRUCTURE_H */
