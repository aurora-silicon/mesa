/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#ifndef HK_MICROMAP_H
#define HK_MICROMAP_H

#include "hk_buffer.h"
#include "vk_acceleration_structure.h"
#include "vk_object.h"

struct hk_cmd_buffer;
struct hk_device;
struct hk_physical_device;

struct hk_micromap {
   struct vk_object_base base;
   struct hk_buffer *buffer;
   uint64_t offset;
   uint64_t size;
   VkMicromapTypeEXT type;
};

VK_DEFINE_NONDISP_HANDLE_CASTS(hk_micromap, base, VkMicromapEXT,
                               VK_OBJECT_TYPE_MICROMAP_EXT)

static inline uint64_t
hk_micromap_get_va(const struct hk_micromap *mm)
{
   return vk_buffer_address(&mm->buffer->vk, mm->offset);
}

bool hk_omm_serial_uuid_matches(const struct hk_physical_device *pdev,
                                const uint8_t *version_data);
uint64_t hk_omm_upload_serial_uuid(struct hk_cmd_buffer *cmd);

void hk_khr_omm_get_build_sizes(
   const VkAccelerationStructureBuildGeometryInfoKHR *info,
   VkAccelerationStructureBuildSizesInfoKHR *size_info);

void hk_khr_omm_cmd_build(
   struct hk_cmd_buffer *cmd,
   const VkAccelerationStructureBuildGeometryInfoKHR *info);

void hk_omm_cmd_copy(struct hk_cmd_buffer *cmd, uint64_t dst_va,
                     uint64_t dst_size, uint64_t src_va, uint64_t src_size);
void hk_omm_cmd_serialize(struct hk_cmd_buffer *cmd, uint64_t dst_va,
                          uint64_t src_va, uint64_t src_size);
void hk_omm_cmd_deserialize(struct hk_cmd_buffer *cmd, uint64_t dst_va,
                            uint64_t dst_size, uint64_t src_va);

bool hk_blas_has_omm(const VkAccelerationStructureBuildGeometryInfoKHR *info);

uint64_t hk_blas_omm_table_size(
   const VkAccelerationStructureBuildGeometryInfoKHR *info,
   const uint32_t *max_prim_counts,
   const VkAccelerationStructureBuildRangeInfoKHR *ranges);

void hk_cmd_build_blas_omm_table(
   struct hk_cmd_buffer *cmd, struct vk_acceleration_structure *dst,
   uint64_t dst_metadata, uint64_t omm_table_offset,
   const VkAccelerationStructureBuildGeometryInfoKHR *info,
   const VkAccelerationStructureBuildRangeInfoKHR *ranges,
   VkDeviceAddress indirect_addr, uint32_t indirect_stride);

void hk_cmd_scan_tlas_omm(struct hk_cmd_buffer *cmd,
                          struct vk_acceleration_structure *dst,
                          uint64_t metadata_addr);

#endif
