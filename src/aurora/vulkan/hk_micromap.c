/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "hk_micromap.h"

#include "hk_acceleration_structure.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_device_memory.h"
#include "hk_entrypoints.h"
#include "hk_physical_device.h"
#include "hk_sync.h"

#include "aurora/libagx/gen1_as.h"
#include "aurora/libagx/libagx.h"
#include "aurora/libagx/omm.h"
#include "libagx_shaders.h"
#include "vk_alloc.h"
#include "vk_util.h"

static enum agx_barrier
hk_omm_chain_barrier(struct hk_cmd_buffer *cmd)
{
   const struct hk_device *dev = hk_cmd_buffer_device(cmd);

   return agx_chip_cdm_pure_ssbo_weak(dev->dev.chip) &&
                !hk_cmd_alias_scope(cmd) && !HK_PERF(dev, FULLCDMBARRIER)
             ? AGX_BARRIER_NONE
             : AGX_BARRIER_ALL;
}

static uint32_t
hk_omm_copy_threads(uint64_t words)
{
   return (uint32_t)MIN2(MAX2(words, 1u), LIBAGX_OMM_COPY_MAX_THREADS);
}

bool
hk_omm_serial_uuid_matches(const struct hk_physical_device *pdev,
                           const uint8_t *version_data)
{
   const uint8_t format_uuid[VK_UUID_SIZE] = LIBAGX_OMM_SERIAL_FORMAT_UUID_BYTES;
   return memcmp(version_data, pdev->vk.properties.driverUUID, VK_UUID_SIZE) == 0 &&
          memcmp(version_data + VK_UUID_SIZE, format_uuid, VK_UUID_SIZE) == 0;
}

uint64_t
hk_omm_upload_serial_uuid(struct hk_cmd_buffer *cmd)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_physical_device *pdev = hk_device_physical(dev);
   const uint8_t format_uuid[VK_UUID_SIZE] = LIBAGX_OMM_SERIAL_FORMAT_UUID_BYTES;
   uint8_t uuid[2 * VK_UUID_SIZE];
   memcpy(uuid, pdev->vk.properties.driverUUID, VK_UUID_SIZE);
   memcpy(uuid + VK_UUID_SIZE, format_uuid, VK_UUID_SIZE);
   return hk_pool_upload(cmd, uuid, sizeof(uuid), 16);
}

static void
hk_omm_compute_build_sizes(uint32_t usage_count,
                           const VkMicromapUsageKHR *usages_khr,
                           const VkMicromapUsageKHR *const *pusages_khr,
                           const VkMicromapUsageEXT *usages_ext,
                           const VkMicromapUsageEXT *const *pusages_ext,
                           uint64_t *omm_size_out, uint64_t *scratch_size_out,
                           uint32_t *tri_count_out,
                           uint64_t *max_data_bytes_out)
{
   uint64_t tri_count = 0;
   uint64_t data_bytes = 0;

   for (uint32_t i = 0; i < usage_count; ++i) {
      uint32_t count = 0;
      uint32_t subdiv = 0;
      uint32_t format = LIBAGX_OMM_FORMAT_2_STATE;
      if (usages_khr) {
         count = usages_khr[i].count;
         subdiv = usages_khr[i].subdivisionLevel;
         format = usages_khr[i].format;
      } else if (pusages_khr && pusages_khr[i]) {
         count = pusages_khr[i]->count;
         subdiv = pusages_khr[i]->subdivisionLevel;
         format = pusages_khr[i]->format;
      } else if (usages_ext) {
         count = usages_ext[i].count;
         subdiv = usages_ext[i].subdivisionLevel;
         format = usages_ext[i].format;
      } else if (pusages_ext && pusages_ext[i]) {
         count = pusages_ext[i]->count;
         subdiv = pusages_ext[i]->subdivisionLevel;
         format = pusages_ext[i]->format;
      }
      tri_count += count;
      data_bytes +=
         (uint64_t)count * libagx_omm_tri_stored_bytes(subdiv, format);
   }

   uint32_t clamped_tris =
      tri_count > LIBAGX_OMM_MAX_TRIANGLES ? LIBAGX_OMM_MAX_TRIANGLES
                                           : (uint32_t)tri_count;
   uint64_t data_off = libagx_omm_data_offset(clamped_tris);
   uint64_t total_bytes = libagx_omm_align_up(data_off + data_bytes, 16u);
   uint64_t omm_size = libagx_omm_align_up(total_bytes, LIBAGX_OMM_ALIGNMENT);

   uint64_t num_blocks = DIV_ROUND_UP(clamped_tris, LIBAGX_OMM_BUILD_BLOCK_SIZE);
   uint64_t scratch = MAX2(libagx_omm_align_up(num_blocks * sizeof(uint64_t), 256u),
                           256u);

   if (omm_size_out)
      *omm_size_out = omm_size;
   if (scratch_size_out)
      *scratch_size_out = scratch;
   if (tri_count_out)
      *tri_count_out = clamped_tris;
   if (max_data_bytes_out)
      *max_data_bytes_out = data_bytes;
}

static void
hk_omm_cmd_build_one(struct hk_cmd_buffer *cmd, uint64_t dst_va,
                     uint64_t dst_size, uint64_t scratch_va, uint64_t data_va,
                     uint64_t tri_array_va, uint64_t tri_stride,
                     uint32_t tri_count, uint64_t max_data_bytes,
                     uint32_t build_flags)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (dst_size < LIBAGX_OMM_HEADER_BYTES) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      return;
   }

   hk_cover_address_write_ex(dev, dst_va, dst_size, false, false,
                             HK_COVER_PHYS_AS);
   if (scratch_va)
      hk_cover_address_write_tail(dev, scratch_va, HK_COVER_PHYS_AS);
   hk_device_memory_note_qcopy_gpu_bound_addr(dev, scratch_va);
   hk_device_memory_note_qcopy_gpu_bound_addr(dev, data_va);
   hk_device_memory_note_qcopy_gpu_bound_addr(dev, tri_array_va);
   if (dev->g17p_storage_decomp.enabled)
      cmd->g17p_storage.writes_buffer_mem = true;

   const uint32_t num_blocks =
      DIV_ROUND_UP(tri_count, LIBAGX_OMM_BUILD_BLOCK_SIZE);
   const enum agx_barrier chain = hk_omm_chain_barrier(cmd);

   const bool was_xfer = cmd->state.xfer_global_store_recording;
   const bool was_as_build = cmd->state.as_build_recording;
   cmd->state.xfer_global_store_recording = true;
   cmd->state.as_build_recording = agx_chip_gen1_rt(dev->dev.chip);

   if (tri_count > 0) {
      /* Pass 1: per-block exclusive scan of stored per-triangle byte sizes. */
      libagx_omm_build_scan_blocks(
         cmd, agx_1d(num_blocks * LIBAGX_OMM_BUILD_BLOCK_SIZE), chain,
         dst_va, tri_array_va, tri_stride, tri_count, scratch_va);
   }

   /* Pass 2: single-workgroup exclusive scan of block sums + write header. */
   libagx_omm_build_scan_sums(
      cmd, agx_1d(LIBAGX_OMM_BUILD_BLOCK_SIZE),
      tri_count > 0 ? chain : AGX_BARRIER_NONE,
      dst_va, scratch_va, num_blocks, tri_count, build_flags);

   if (tri_count > 0) {
      /* Pass 3: add scanned block offsets to each triangle descriptor. */
      libagx_omm_build_finalize_tris(
         cmd, agx_1d(tri_count), chain, dst_va, scratch_va, tri_count);

      /* Pass 4: parallel 4-byte payload copy using binary search on dst_tris. */
      uint32_t copy_threads = hk_omm_copy_threads(DIV_ROUND_UP(max_data_bytes, 4u));
      libagx_omm_build_copy_data(
         cmd, agx_1d(copy_threads), AGX_BARRIER_NONE,
         dst_va, data_va, tri_array_va, tri_stride, copy_threads);
   }

   cmd->state.as_build_recording = was_as_build;
   cmd->state.xfer_global_store_recording = was_xfer;
}

void
hk_khr_omm_get_build_sizes(
   const VkAccelerationStructureBuildGeometryInfoKHR *info,
   VkAccelerationStructureBuildSizesInfoKHR *size_info)
{
   uint64_t omm_size = LIBAGX_OMM_ALIGNMENT;
   uint64_t scratch_size = 256u;

   if (info->geometryCount > 0) {
      const VkAccelerationStructureGeometryKHR *geom =
         info->pGeometries ? &info->pGeometries[0] : info->ppGeometries[0];
      const VkAccelerationStructureGeometryMicromapDataKHR *mm_data =
         vk_find_struct_const(
            geom->pNext, ACCELERATION_STRUCTURE_GEOMETRY_MICROMAP_DATA_KHR);
      if (mm_data) {
         hk_omm_compute_build_sizes(mm_data->usageCountsCount,
                                    mm_data->pUsageCounts,
                                    mm_data->ppUsageCounts, NULL, NULL,
                                    &omm_size, &scratch_size, NULL, NULL);
      }
   }

   size_info->accelerationStructureSize = omm_size;
   size_info->buildScratchSize = scratch_size;
   size_info->updateScratchSize = 0;
}

void
hk_khr_omm_cmd_build(struct hk_cmd_buffer *cmd,
                     const VkAccelerationStructureBuildGeometryInfoKHR *info)
{
   VK_FROM_HANDLE(vk_acceleration_structure, dst,
                  info->dstAccelerationStructure);
   uint32_t tri_count = 0;
   uint64_t max_data_bytes = 0;
   uint64_t data_va = 0;
   uint64_t tri_array_va = 0;
   uint64_t tri_stride = sizeof(struct libagx_omm_triangle);

   if (info->geometryCount > 0) {
      const VkAccelerationStructureGeometryKHR *geom =
         info->pGeometries ? &info->pGeometries[0] : info->ppGeometries[0];
      const VkAccelerationStructureGeometryMicromapDataKHR *mm_data =
         vk_find_struct_const(
            geom->pNext, ACCELERATION_STRUCTURE_GEOMETRY_MICROMAP_DATA_KHR);
      if (mm_data) {
         hk_omm_compute_build_sizes(mm_data->usageCountsCount,
                                    mm_data->pUsageCounts,
                                    mm_data->ppUsageCounts, NULL, NULL, NULL,
                                    NULL, &tri_count, &max_data_bytes);
         data_va = mm_data->data;
         tri_array_va = mm_data->triangleArray;
         tri_stride = mm_data->triangleArrayStride;
      }
   }

   hk_omm_cmd_build_one(cmd, vk_acceleration_structure_get_va(dst), dst->size,
                        info->scratchData.deviceAddress, data_va, tri_array_va,
                        tri_stride, tri_count, max_data_bytes, info->flags);
}

void
hk_omm_cmd_copy(struct hk_cmd_buffer *cmd, uint64_t dst_va, uint64_t dst_size,
                uint64_t src_va, uint64_t src_size)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   hk_cover_address_write_ex(dev, dst_va, dst_size, false, false,
                             HK_COVER_PHYS_AS);
   if (dev->g17p_storage_decomp.enabled)
      cmd->g17p_storage.writes_buffer_mem = true;

   const uint32_t threads = hk_omm_copy_threads(DIV_ROUND_UP(src_size, 4u));
   const bool was_xfer = cmd->state.xfer_global_store_recording;
   const bool was_as_build = cmd->state.as_build_recording;
   cmd->state.xfer_global_store_recording = true;
   cmd->state.as_build_recording = agx_chip_gen1_rt(dev->dev.chip);
   libagx_omm_copy(cmd, agx_1d(threads), AGX_BARRIER_NONE, dst_va, src_va,
                   dst_size, src_size, threads);
   cmd->state.as_build_recording = was_as_build;
   cmd->state.xfer_global_store_recording = was_xfer;
}

void
hk_omm_cmd_serialize(struct hk_cmd_buffer *cmd, uint64_t dst_va,
                     uint64_t src_va, uint64_t src_size)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (dst_va)
      hk_cover_address_write_tail(dev, dst_va, HK_COVER_PHYS_AS);
   else
      hk_cover_note_physical_write(dev, HK_COVER_PHYS_AS);
   hk_device_memory_note_qcopy_gpu_bound_addr(dev, dst_va);
   if (dev->g17p_storage_decomp.enabled)
      cmd->g17p_storage.writes_buffer_mem = true;

   uint64_t uuid = hk_omm_upload_serial_uuid(cmd);
   if (!uuid)
      return;
   const uint32_t threads = hk_omm_copy_threads(DIV_ROUND_UP(src_size, 4u));
   const bool was_xfer = cmd->state.xfer_global_store_recording;
   cmd->state.xfer_global_store_recording = true;
   libagx_omm_serialize(cmd, agx_1d(threads), AGX_BARRIER_NONE, dst_va, src_va,
                        uuid, src_size, threads);
   cmd->state.xfer_global_store_recording = was_xfer;
}

void
hk_omm_cmd_deserialize(struct hk_cmd_buffer *cmd, uint64_t dst_va,
                       uint64_t dst_size, uint64_t src_va)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   hk_cover_address_write_ex(dev, dst_va, dst_size, false, false,
                             HK_COVER_PHYS_AS);
   hk_device_memory_note_qcopy_gpu_bound_addr(dev, src_va);
   if (dev->g17p_storage_decomp.enabled)
      cmd->g17p_storage.writes_buffer_mem = true;

   uint64_t uuid = hk_omm_upload_serial_uuid(cmd);
   if (!uuid)
      return;
   const uint32_t threads = hk_omm_copy_threads(DIV_ROUND_UP(dst_size, 4u));
   const bool was_xfer = cmd->state.xfer_global_store_recording;
   const bool was_as_build = cmd->state.as_build_recording;
   cmd->state.xfer_global_store_recording = true;
   cmd->state.as_build_recording = agx_chip_gen1_rt(dev->dev.chip);
   libagx_omm_deserialize(cmd, agx_1d(threads), AGX_BARRIER_NONE, dst_va,
                          src_va, uuid, dst_size, threads);
   cmd->state.as_build_recording = was_as_build;
   cmd->state.xfer_global_store_recording = was_xfer;
}

/* ---------------------------------------------------------------- */
/* BLAS OMM sidecar table & TLAS OMM flag propagation               */

static void
hk_geom_extract_omm(const VkAccelerationStructureGeometryKHR *geom,
                    bool *has_omm_out, uint64_t *omm_va_out,
                    VkIndexType *index_type_out, uint64_t *index_buf_out,
                    uint64_t *index_stride_out, uint32_t *base_tri_out)
{
   *has_omm_out = false;
   *omm_va_out = 0;
   *index_type_out = VK_INDEX_TYPE_NONE_KHR;
   *index_buf_out = 0;
   *index_stride_out = 0;
   *base_tri_out = 0;

   if (geom->geometryType != VK_GEOMETRY_TYPE_TRIANGLES_KHR)
      return;

   const VkAccelerationStructureTrianglesOpacityMicromapEXT *ext =
      vk_find_struct_const(
         geom->geometry.triangles.pNext,
         ACCELERATION_STRUCTURE_TRIANGLES_OPACITY_MICROMAP_EXT);
   if (ext) {
      *has_omm_out = true;
      if (ext->micromap != VK_NULL_HANDLE) {
         VK_FROM_HANDLE(hk_micromap, mm, ext->micromap);
         *omm_va_out = hk_micromap_get_va(mm);
      }
      *index_type_out = ext->indexType;
      *index_buf_out = ext->indexBuffer.deviceAddress;
      *index_stride_out = ext->indexStride;
      *base_tri_out = ext->baseTriangle;
      return;
   }

   const VkAccelerationStructureTrianglesOpacityMicromapKHR *khr =
      vk_find_struct_const(
         geom->geometry.triangles.pNext,
         ACCELERATION_STRUCTURE_TRIANGLES_OPACITY_MICROMAP_KHR);
   if (khr) {
      *has_omm_out = true;
      if (khr->micromap != VK_NULL_HANDLE) {
         VK_FROM_HANDLE(vk_acceleration_structure, as, khr->micromap);
         *omm_va_out = vk_acceleration_structure_get_va(as);
      }
      *index_type_out = khr->indexType;
      *index_buf_out = khr->indexBuffer;
      *index_stride_out = khr->indexStride;
      *base_tri_out = khr->baseTriangle;
   }
}

bool
hk_blas_has_omm(const VkAccelerationStructureBuildGeometryInfoKHR *info)
{
   if (info->type != VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR)
      return false;

   for (uint32_t g = 0; g < info->geometryCount; ++g) {
      const VkAccelerationStructureGeometryKHR *geom =
         info->pGeometries ? &info->pGeometries[g] : info->ppGeometries[g];
      if (geom->geometryType != VK_GEOMETRY_TYPE_TRIANGLES_KHR)
         continue;
      if (vk_find_struct_const(
             geom->geometry.triangles.pNext,
             ACCELERATION_STRUCTURE_TRIANGLES_OPACITY_MICROMAP_EXT) ||
          vk_find_struct_const(
             geom->geometry.triangles.pNext,
             ACCELERATION_STRUCTURE_TRIANGLES_OPACITY_MICROMAP_KHR))
         return true;
   }
   return false;
}

uint64_t
hk_blas_omm_table_size(const VkAccelerationStructureBuildGeometryInfoKHR *info,
                       const uint32_t *max_prim_counts,
                       const VkAccelerationStructureBuildRangeInfoKHR *ranges)
{
   if (!hk_blas_has_omm(info))
      return 0;

   uint64_t offset = LIBAGX_BLAS_OMM_HEADER_BYTES +
                     (uint64_t)info->geometryCount *
                        sizeof(struct libagx_blas_omm_geom_desc);
   offset = libagx_omm_align_up(offset, 16u);

   for (uint32_t g = 0; g < info->geometryCount; ++g) {
      const VkAccelerationStructureGeometryKHR *geom =
         info->pGeometries ? &info->pGeometries[g] : info->ppGeometries[g];
      bool has_omm = false;
      uint64_t omm_va = 0, index_buf = 0, index_stride = 0;
      VkIndexType index_type = VK_INDEX_TYPE_NONE_KHR;
      uint32_t base_tri = 0;
      hk_geom_extract_omm(geom, &has_omm, &omm_va, &index_type, &index_buf,
                          &index_stride, &base_tri);
      if (!has_omm || index_type == VK_INDEX_TYPE_NONE_KHR)
         continue;
      uint32_t prims = max_prim_counts ? max_prim_counts[g]
                                       : (ranges ? ranges[g].primitiveCount : 0);
      offset += libagx_omm_align_up((uint64_t)prims * sizeof(int32_t), 16u);
   }

   return offset;
}

static uint32_t
hk_omm_vk_index_type(VkIndexType t)
{
   switch (t) {
   case VK_INDEX_TYPE_UINT8:
      return LIBAGX_OMM_INDEX_U8;
   case VK_INDEX_TYPE_UINT16:
      return LIBAGX_OMM_INDEX_U16;
   case VK_INDEX_TYPE_UINT32:
      return LIBAGX_OMM_INDEX_U32;
   default:
      return LIBAGX_OMM_INDEX_NONE;
   }
}

void
hk_cmd_build_blas_omm_table(
   struct hk_cmd_buffer *cmd, struct vk_acceleration_structure *dst,
   uint64_t dst_metadata, uint64_t omm_table_offset,
   const VkAccelerationStructureBuildGeometryInfoKHR *info,
   const VkAccelerationStructureBuildRangeInfoKHR *ranges,
   VkDeviceAddress indirect_addr, uint32_t indirect_stride)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (!hk_blas_has_omm(info) || !info->geometryCount)
      return;

   p_atomic_set(&dev->omm_active, 1);

   if (indirect_addr)
      hk_device_memory_note_qcopy_gpu_bound_addr(dev, indirect_addr);

   struct libagx_blas_omm_build_geom stack_geoms[32];
   struct libagx_blas_omm_build_geom *geoms =
      info->geometryCount <= ARRAY_SIZE(stack_geoms)
         ? stack_geoms
         : calloc(info->geometryCount, sizeof(*geoms));
   if (!geoms) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return;
   }

   uint64_t cursor = libagx_omm_align_up(
      LIBAGX_BLAS_OMM_HEADER_BYTES +
         (uint64_t)info->geometryCount *
            sizeof(struct libagx_blas_omm_geom_desc),
      16u);
   uint64_t total_indexed_prims = 0;

   for (uint32_t g = 0; g < info->geometryCount; ++g) {
      const VkAccelerationStructureGeometryKHR *geom =
         info->pGeometries ? &info->pGeometries[g] : info->ppGeometries[g];
      bool has_omm = false;
      uint64_t omm_va = 0, index_buf = 0, index_stride = 0;
      VkIndexType index_type = VK_INDEX_TYPE_NONE_KHR;
      uint32_t base_tri = 0;
      hk_geom_extract_omm(geom, &has_omm, &omm_va, &index_type, &index_buf,
                          &index_stride, &base_tri);
      uint32_t prim_count = ranges ? ranges[g].primitiveCount : 0;
      uint32_t flags = 0;
      if (geom->flags & VK_GEOMETRY_OPAQUE_BIT_KHR)
         flags |= LIBAGX_BLAS_OMM_FLAG_GEOM_OPAQUE;
      uint64_t indices_off = 0;
      if (has_omm) {
         flags |= LIBAGX_BLAS_OMM_FLAG_HAS_OMM;
         if (index_type == VK_INDEX_TYPE_NONE_KHR) {
            flags |= LIBAGX_BLAS_OMM_FLAG_DIRECT_INDEX;
         } else {
            if (index_buf)
               hk_device_memory_note_qcopy_gpu_bound_addr(dev, index_buf);
            indices_off = cursor;
            cursor += libagx_omm_align_up((uint64_t)prim_count * sizeof(int32_t),
                                          16u);
            total_indexed_prims += prim_count;
         }
      }
      geoms[g] = (struct libagx_blas_omm_build_geom){
         .omm_va = omm_va,
         .index_buffer = index_buf,
         .index_stride = index_stride,
         .indices_offset = indices_off,
         .indexed_prim_end = total_indexed_prims,
         .base_triangle = base_tri,
         .prim_count = prim_count,
         .index_type = hk_omm_vk_index_type(index_type),
         .flags = flags,
      };
   }

   uint64_t geoms_gpu = hk_pool_upload(
      cmd, geoms, (size_t)info->geometryCount * sizeof(*geoms), 16);
   if (geoms != stack_geoms)
      free(geoms);
   if (!geoms_gpu)
      return;

   uint64_t total_table_bytes = cursor;
   uint32_t threads = hk_omm_copy_threads(
      MAX2(total_indexed_prims, (uint64_t)info->geometryCount));

   const bool was_xfer = cmd->state.xfer_global_store_recording;
   cmd->state.xfer_global_store_recording = true;
   libagx_omm_build_blas_table(
      cmd, agx_1d(threads), AGX_BARRIER_NONE,
      vk_acceleration_structure_get_va(dst), dst->size, dst_metadata,
      omm_table_offset, total_table_bytes, info->geometryCount, geoms_gpu,
      indirect_addr, indirect_stride,
      (uint32_t)MIN2(total_indexed_prims, UINT32_MAX), threads);
   cmd->state.xfer_global_store_recording = was_xfer;
}

void
hk_cmd_scan_tlas_omm(struct hk_cmd_buffer *cmd,
                     struct vk_acceleration_structure *dst,
                     uint64_t metadata_addr)
{
   if (!metadata_addr || dst->size < LIBAGX_GEN1_AS_EMPTY_BYTES)
      return;
   uint32_t max_records = (uint32_t)MAX2(dst->size / 128u, 1u);
   uint32_t threads = hk_omm_copy_threads(max_records);
   const bool was_xfer = cmd->state.xfer_global_store_recording;
   cmd->state.xfer_global_store_recording = true;
   libagx_omm_scan_tlas(cmd, agx_1d(threads), AGX_BARRIER_NONE,
                        vk_acceleration_structure_get_va(dst), metadata_addr,
                        max_records, threads);
   cmd->state.xfer_global_store_recording = was_xfer;
}

/* ---------------------------------------------------------------- */
/* VK_EXT_opacity_micromap entrypoints                              */

VKAPI_ATTR VkResult VKAPI_CALL
hk_CreateMicromapEXT(VkDevice _device, const VkMicromapCreateInfoEXT *pCreateInfo,
                     const VkAllocationCallbacks *pAllocator,
                     VkMicromapEXT *pMicromap)
{
   VK_FROM_HANDLE(hk_device, dev, _device);
   VK_FROM_HANDLE(hk_buffer, buffer, pCreateInfo->buffer);
   p_atomic_set(&dev->omm_active, 1);

   struct hk_micromap *mm = vk_object_zalloc(
      &dev->vk, pAllocator, sizeof(*mm), VK_OBJECT_TYPE_MICROMAP_EXT);
   if (!mm)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   mm->buffer = buffer;
   mm->offset = pCreateInfo->offset;
   mm->size = pCreateInfo->size;
   mm->type = pCreateInfo->type;

   if (pCreateInfo->deviceAddress &&
       hk_micromap_get_va(mm) != pCreateInfo->deviceAddress) {
      vk_object_free(&dev->vk, pAllocator, mm);
      return vk_error(dev, VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS);
   }

   *pMicromap = hk_micromap_to_handle(mm);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
hk_DestroyMicromapEXT(VkDevice _device, VkMicromapEXT micromap,
                      const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(hk_device, dev, _device);
   VK_FROM_HANDLE(hk_micromap, mm, micromap);

   if (!mm)
      return;

   vk_object_free(&dev->vk, pAllocator, mm);
}

VKAPI_ATTR void VKAPI_CALL
hk_GetMicromapBuildSizesEXT(VkDevice _device,
                            VkAccelerationStructureBuildTypeKHR buildType,
                            const VkMicromapBuildInfoEXT *pBuildInfo,
                            VkMicromapBuildSizesInfoEXT *pSizeInfo)
{
   VK_FROM_HANDLE(hk_device, dev, _device);
   p_atomic_set(&dev->omm_active, 1);
   uint64_t omm_size = LIBAGX_OMM_ALIGNMENT;
   uint64_t scratch_size = 256u;

   hk_omm_compute_build_sizes(pBuildInfo->usageCountsCount, NULL, NULL,
                              pBuildInfo->pUsageCounts,
                              pBuildInfo->ppUsageCounts, &omm_size,
                              &scratch_size, NULL, NULL);

   pSizeInfo->micromapSize = omm_size;
   pSizeInfo->buildScratchSize = scratch_size;
   pSizeInfo->discardable = VK_FALSE;
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdBuildMicromapsEXT(VkCommandBuffer commandBuffer, uint32_t infoCount,
                        const VkMicromapBuildInfoEXT *pInfos)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   hk_copy_pending_drain(cmd);
   hk_as_build_pending_drain(cmd);
   hk_flush_deferred_clears(cmd);
   hk_sync_end_cs_if_gfx_waits(cmd);

   const bool was_sync_as_build = cmd->sync.as_build;
   cmd->sync.as_build = true;
   if (cmd->current_cs.cs) {
      if (cmd->current_cs.cs->pending_indirect.size)
         hk_flush_pending_indirect(cmd, cmd->current_cs.cs);
      cmd->current_cs.cs->app_dispatch_end = NULL;
      cmd->current_cs.cs->overlap_precomp_end = NULL;
   }

   for (uint32_t i = 0; i < infoCount; ++i) {
      const VkMicromapBuildInfoEXT *info = &pInfos[i];
      VK_FROM_HANDLE(hk_micromap, dst, info->dstMicromap);
      uint32_t tri_count = 0;
      uint64_t max_data_bytes = 0;
      hk_omm_compute_build_sizes(info->usageCountsCount, NULL, NULL,
                                 info->pUsageCounts, info->ppUsageCounts, NULL,
                                 NULL, &tri_count, &max_data_bytes);
      hk_omm_cmd_build_one(cmd, hk_micromap_get_va(dst), dst->size,
                           info->scratchData.deviceAddress,
                           info->data.deviceAddress,
                           info->triangleArray.deviceAddress,
                           info->triangleArrayStride, tri_count, max_data_bytes,
                           info->flags);
      if (vk_command_buffer_has_error(&cmd->vk))
         break;
   }

   cmd->sync.as_build = was_sync_as_build;
   if (cmd->current_cs.cs) {
      cmd->current_cs.cs->app_dispatch_end = NULL;
      cmd->current_cs.cs->overlap_precomp_end = NULL;
   }
   hk_sync_note_as_build_end(cmd);
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdCopyMicromapEXT(VkCommandBuffer commandBuffer,
                      const VkCopyMicromapInfoEXT *pInfo)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(hk_micromap, src, pInfo->src);
   VK_FROM_HANDLE(hk_micromap, dst, pInfo->dst);

   hk_copy_pending_drain(cmd);
   hk_as_build_pending_drain(cmd);
   if (pInfo->mode != VK_COPY_MICROMAP_MODE_CLONE_EXT &&
       pInfo->mode != VK_COPY_MICROMAP_MODE_COMPACT_EXT) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }
   hk_omm_cmd_copy(cmd, hk_micromap_get_va(dst), dst->size,
                   hk_micromap_get_va(src), src->size);
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdCopyMicromapToMemoryEXT(VkCommandBuffer commandBuffer,
                              const VkCopyMicromapToMemoryInfoEXT *pInfo)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(hk_micromap, src, pInfo->src);

   hk_copy_pending_drain(cmd);
   hk_as_build_pending_drain(cmd);
   if (pInfo->mode != VK_COPY_MICROMAP_MODE_SERIALIZE_EXT) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }
   hk_omm_cmd_serialize(cmd, pInfo->dst.deviceAddress, hk_micromap_get_va(src),
                        src->size);
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdCopyMemoryToMicromapEXT(VkCommandBuffer commandBuffer,
                              const VkCopyMemoryToMicromapInfoEXT *pInfo)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(hk_micromap, dst, pInfo->dst);

   hk_copy_pending_drain(cmd);
   hk_as_build_pending_drain(cmd);
   if (pInfo->mode != VK_COPY_MICROMAP_MODE_DESERIALIZE_EXT) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }
   hk_omm_cmd_deserialize(cmd, hk_micromap_get_va(dst), dst->size,
                          pInfo->src.deviceAddress);
}

VKAPI_ATTR void VKAPI_CALL
hk_GetDeviceMicromapCompatibilityEXT(
   VkDevice _device, const VkMicromapVersionInfoEXT *pVersionInfo,
   VkAccelerationStructureCompatibilityKHR *pCompatibility)
{
   VK_FROM_HANDLE(hk_device, dev, _device);
   struct hk_physical_device *pdev = hk_device_physical(dev);

   bool compat = dev->g17p_native_as &&
                 hk_omm_serial_uuid_matches(pdev, pVersionInfo->pVersionData);
   *pCompatibility = compat
                        ? VK_ACCELERATION_STRUCTURE_COMPATIBILITY_COMPATIBLE_KHR
                        : VK_ACCELERATION_STRUCTURE_COMPATIBILITY_INCOMPATIBLE_KHR;
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_BuildMicromapsEXT(VkDevice _device, VkDeferredOperationKHR deferredOperation,
                     uint32_t infoCount, const VkMicromapBuildInfoEXT *pInfos)
{
   VK_FROM_HANDLE(hk_device, dev, _device);
   return vk_error(dev, VK_ERROR_FEATURE_NOT_PRESENT);
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_CopyMicromapEXT(VkDevice _device, VkDeferredOperationKHR deferredOperation,
                   const VkCopyMicromapInfoEXT *pInfo)
{
   VK_FROM_HANDLE(hk_device, dev, _device);
   return vk_error(dev, VK_ERROR_FEATURE_NOT_PRESENT);
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_CopyMicromapToMemoryEXT(VkDevice _device,
                           VkDeferredOperationKHR deferredOperation,
                           const VkCopyMicromapToMemoryInfoEXT *pInfo)
{
   VK_FROM_HANDLE(hk_device, dev, _device);
   return vk_error(dev, VK_ERROR_FEATURE_NOT_PRESENT);
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_CopyMemoryToMicromapEXT(VkDevice _device,
                           VkDeferredOperationKHR deferredOperation,
                           const VkCopyMemoryToMicromapInfoEXT *pInfo)
{
   VK_FROM_HANDLE(hk_device, dev, _device);
   return vk_error(dev, VK_ERROR_FEATURE_NOT_PRESENT);
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_WriteMicromapsPropertiesEXT(VkDevice _device, uint32_t micromapCount,
                               const VkMicromapEXT *pMicromaps,
                               VkQueryType queryType, size_t dataSize,
                               void *pData, size_t stride)
{
   VK_FROM_HANDLE(hk_device, dev, _device);
   return vk_error(dev, VK_ERROR_FEATURE_NOT_PRESENT);
}
