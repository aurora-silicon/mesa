/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include "hk_cmd_buffer.h"
#include "hk_cmd_pool.h"
#include "hk_entrypoints.h"
#include "hk_physical_device.h"
#include "vk_acceleration_structure.h"

#undef NDEBUG
#include <assert.h>
#include <string.h>

static struct hk_device device;
static struct hk_physical_device physical;
static struct hk_cmd_pool pool;
static struct hk_cmd_buffer cmd;

struct recorded_batch {
   uint32_t info_count;
   VkAccelerationStructureKHR dsts[HK_AS_BUILD_BATCH_MAX];
   VkAccelerationStructureKHR srcs[HK_AS_BUILD_BATCH_MAX];
   VkAccelerationStructureTypeKHR types[HK_AS_BUILD_BATCH_MAX];
   VkBuildAccelerationStructureModeKHR modes[HK_AS_BUILD_BATCH_MAX];
   uint64_t scratches[HK_AS_BUILD_BATCH_MAX];
   uint32_t prim_counts[HK_AS_BUILD_BATCH_MAX];
   uint64_t vertex_addrs[HK_AS_BUILD_BATCH_MAX];
};

static struct recorded_batch batches[16];
static unsigned batch_count;

__typeof__(vk_get_as_build_sizes) __wrap_vk_get_as_build_sizes;
__typeof__(vk_cmd_build_acceleration_structures) __wrap_vk_cmd_build_acceleration_structures;

void
__wrap_vk_get_as_build_sizes(
   VkDevice _device, VkAccelerationStructureBuildTypeKHR buildType,
   const VkAccelerationStructureBuildGeometryInfoKHR *pBuildInfo,
   const uint32_t *pMaxPrimitiveCounts,
   VkAccelerationStructureBuildSizesInfoKHR *pSizeInfo,
   const struct vk_acceleration_structure_build_args *args)
{
   uint64_t prims = 0;
   for (uint32_t g = 0; g < pBuildInfo->geometryCount; ++g)
      prims += pMaxPrimitiveCounts[g];
   pSizeInfo->accelerationStructureSize = 4096 + prims * 64;
   pSizeInfo->buildScratchSize = 4096;
   pSizeInfo->updateScratchSize = 2048;
}

void
__wrap_vk_cmd_build_acceleration_structures(
   VkCommandBuffer commandBuffer, struct vk_device *dev,
   struct vk_meta_device *meta, uint32_t infoCount,
   const VkAccelerationStructureBuildGeometryInfoKHR *pInfos,
   const VkAccelerationStructureBuildRangeInfoKHR *const *ppBuildRangeInfos,
   const struct vk_acceleration_structure_build_args *args)
{
   assert(batch_count < ARRAY_SIZE(batches));
   assert(infoCount > 0 && infoCount <= HK_AS_BUILD_BATCH_MAX);
   struct recorded_batch *b = &batches[batch_count++];
   b->info_count = infoCount;
   for (uint32_t i = 0; i < infoCount; ++i) {
      b->dsts[i] = pInfos[i].dstAccelerationStructure;
      b->srcs[i] = pInfos[i].srcAccelerationStructure;
      b->types[i] = pInfos[i].type;
      b->modes[i] = pInfos[i].mode;
      b->scratches[i] = pInfos[i].scratchData.deviceAddress;
      assert(pInfos[i].geometryCount == 1);
      assert(pInfos[i].pGeometries != NULL && pInfos[i].ppGeometries == NULL);
      b->prim_counts[i] = ppBuildRangeInfos[i][0].primitiveCount;
      if (pInfos[i].pGeometries[0].geometryType == VK_GEOMETRY_TYPE_TRIANGLES_KHR)
         b->vertex_addrs[i] = pInfos[i].pGeometries[0].geometry.triangles.vertexData.deviceAddress;
      else
         b->vertex_addrs[i] = pInfos[i].pGeometries[0].geometry.instances.data.deviceAddress;
   }
}

static void
setup_fixture(void)
{
   memset(&device, 0, sizeof(device));
   memset(&physical, 0, sizeof(physical));
   memset(&pool, 0, sizeof(pool));
   memset(&cmd, 0, sizeof(cmd));
   memset(batches, 0, sizeof(batches));
   batch_count = 0;

   physical.dev.chip = AGX_CHIP_G17S;
   device.vk.physical = &physical.vk;
   device.dev.chip = AGX_CHIP_G17S;
   device.m5_native_as = true;

   /* The entry points check the handle types in builds with assertions. */
   device.vk.base.type = VK_OBJECT_TYPE_DEVICE;
   pool.vk.base.type = VK_OBJECT_TYPE_COMMAND_POOL;
   pool.vk.base.device = &device.vk;
   cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   cmd.vk.base.device = &device.vk;
   cmd.vk.pool = &pool.vk;
}

static VkAccelerationStructureKHR
fake_as(uintptr_t id)
{
   return (VkAccelerationStructureKHR)id;
}

static void
record_blas(VkAccelerationStructureKHR dst, VkAccelerationStructureKHR src,
            VkBuildAccelerationStructureModeKHR mode, uint64_t scratch,
            uint32_t prims, uint64_t vertex_va, bool use_pp)
{
   VkAccelerationStructureGeometryKHR geom = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
      .geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
      .geometry.triangles = {
         .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR,
         .vertexFormat = VK_FORMAT_R32G32B32_SFLOAT,
         .vertexData.deviceAddress = vertex_va,
         .vertexStride = 12,
         .maxVertex = prims * 3,
         .indexType = VK_INDEX_TYPE_NONE_KHR,
      },
   };
   const VkAccelerationStructureGeometryKHR *geom_ptr = &geom;
   VkAccelerationStructureBuildGeometryInfoKHR info = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
      .type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
      .flags = VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR,
      .mode = mode,
      .srcAccelerationStructure = src,
      .dstAccelerationStructure = dst,
      .geometryCount = 1,
      .pGeometries = use_pp ? NULL : &geom,
      .ppGeometries = use_pp ? &geom_ptr : NULL,
      .scratchData.deviceAddress = scratch,
   };
   VkAccelerationStructureBuildRangeInfoKHR range = {
      .primitiveCount = prims,
   };
   const VkAccelerationStructureBuildRangeInfoKHR *range_ptr = &range;

   hk_CmdBuildAccelerationStructuresKHR(hk_cmd_buffer_to_handle(&cmd), 1, &info, &range_ptr);

   /* Clobber caller stack structs to prove deep copies are self-contained. */
   memset(&geom, 0xdd, sizeof(geom));
   memset(&info, 0xdd, sizeof(info));
   memset(&range, 0xdd, sizeof(range));
}

static void
record_tlas(VkAccelerationStructureKHR dst, uint64_t scratch, uint32_t instances)
{
   VkAccelerationStructureGeometryKHR geom = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
      .geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR,
      .geometry.instances = {
         .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR,
         .data.deviceAddress = UINT64_C(0x90000000),
      },
   };
   VkAccelerationStructureBuildGeometryInfoKHR info = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
      .type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
      .mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
      .dstAccelerationStructure = dst,
      .geometryCount = 1,
      .pGeometries = &geom,
      .scratchData.deviceAddress = scratch,
   };
   VkAccelerationStructureBuildRangeInfoKHR range = {
      .primitiveCount = instances,
   };
   const VkAccelerationStructureBuildRangeInfoKHR *range_ptr = &range;

   hk_CmdBuildAccelerationStructuresKHR(hk_cmd_buffer_to_handle(&cmd), 1, &info, &range_ptr);
}

/* One call of n BLAS updates, with disjoint scratch ranges. */
static void
record_blas_infos(uint32_t n, const VkAccelerationStructureKHR *dsts,
                  uint64_t scratch)
{
   VkAccelerationStructureGeometryKHR geoms[4];
   VkAccelerationStructureBuildGeometryInfoKHR infos[4];
   VkAccelerationStructureBuildRangeInfoKHR ranges[4];
   const VkAccelerationStructureBuildRangeInfoKHR *range_ptrs[4];
   assert(n <= ARRAY_SIZE(infos));
   for (uint32_t i = 0; i < n; ++i) {
      geoms[i] = (VkAccelerationStructureGeometryKHR){
         .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
         .geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
         .geometry.triangles = {
            .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR,
            .vertexFormat = VK_FORMAT_R32G32B32_SFLOAT,
            .vertexData.deviceAddress = 0x50000000 + i * 0x1000,
            .vertexStride = 12,
            .maxVertex = 3 * 16,
            .indexType = VK_INDEX_TYPE_NONE_KHR,
         },
      };
      infos[i] = (VkAccelerationStructureBuildGeometryInfoKHR){
         .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
         .type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
         .flags = VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR,
         .mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR,
         .srcAccelerationStructure = dsts[i],
         .dstAccelerationStructure = dsts[i],
         .geometryCount = 1,
         .pGeometries = &geoms[i],
         .scratchData.deviceAddress = scratch + i * 0x1000,
      };
      ranges[i] = (VkAccelerationStructureBuildRangeInfoKHR){
         .primitiveCount = 16,
      };
      range_ptrs[i] = &ranges[i];
   }

   hk_CmdBuildAccelerationStructuresKHR(hk_cmd_buffer_to_handle(&cmd), n,
                                        infos, range_ptrs);
}

int
main(void)
{
   setup_fixture();

   /* 1. Four independent infoCount=1 BLAS calls (mixed UPDATE/BUILD and
    * pGeometries/ppGeometries) with disjoint scratch coalesce into 1 batch. */
   record_blas(fake_as(1), fake_as(1), VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR,
               0x10000, 100, 0x20001000, false);
   record_blas(fake_as(2), fake_as(2), VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR,
               0x11000, 200, 0x20002000, true);
   record_blas(fake_as(3), VK_NULL_HANDLE, VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
               0x12000, 300, 0x20003000, false);
   record_blas(fake_as(4), fake_as(4), VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR,
               0x14000, 400, 0x20004000, true);
   assert(batch_count == 0);
   assert(cmd.state.as_build_batch.count == 4);

   /* 2. Overlapping scratch (0x14000 + 2048 overlaps 0x14400) auto-flushes. */
   record_blas(fake_as(5), fake_as(5), VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR,
               0x14400, 500, 0x20005000, false);
   assert(batch_count == 1);
   assert(batches[0].info_count == 4);
   for (uint32_t i = 0; i < 4; ++i) {
      assert(batches[0].dsts[i] == fake_as(i + 1));
      assert(batches[0].prim_counts[i] == (i + 1) * 100);
      assert(batches[0].vertex_addrs[i] == 0x20001000 + i * 0x1000);
   }
   assert(cmd.state.as_build_batch.count == 1);

   /* 3. RAW hazard (new src == queued dst fake_as(5)) auto-flushes. */
   record_blas(fake_as(6), fake_as(5), VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR,
               0x20000, 600, 0x20006000, false);
   assert(batch_count == 2);
   assert(batches[1].info_count == 1 && batches[1].dsts[0] == fake_as(5));
   assert(cmd.state.as_build_batch.count == 1);

   /* 4. Type transition (BLAS -> TLAS) auto-flushes the BLAS batch. */
   record_tlas(fake_as(100), 0x30000, 32);
   assert(batch_count == 3);
   assert(batches[2].info_count == 1 && batches[2].dsts[0] == fake_as(6));
   assert(cmd.state.as_build_batch.count == 1);

   /* 5. hk_flush_pending_as_builds() records the pending TLAS batch. */
   hk_flush_pending_as_builds(&cmd);
   assert(batch_count == 4);
   assert(batches[3].info_count == 1 &&
          batches[3].dsts[0] == fake_as(100) &&
          batches[3].types[0] == VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR);
   assert(cmd.state.as_build_batch.count == 0);

   /* 6. Capacity overflow (HK_AS_BUILD_BATCH_MAX + 1) auto-flushes at the
    * cap, past the stack arrays of a flush (HK_AS_BUILD_BATCH_STACK). */
   for (uint32_t i = 0; i < HK_AS_BUILD_BATCH_MAX + 1; ++i) {
      record_blas(fake_as(200 + i), fake_as(200 + i),
                  VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR,
                  0x100000 + (uint64_t)i * 0x1000, 32, 0x30000000 + i * 64, false);
   }
   assert(batch_count == 5);
   assert(batches[4].info_count == HK_AS_BUILD_BATCH_MAX);
   assert(cmd.state.as_build_batch.count == 1);
   hk_flush_pending_as_builds(&cmd);
   assert(batch_count == 6);
   assert(batches[5].info_count == 1 && batches[5].dsts[0] == fake_as(200 + HK_AS_BUILD_BATCH_MAX));

   /* 7. A call of several infos queues each of them, and a destination that
    * the same call already writes starts a new batch (WAW). */
   record_blas_infos(3, (const VkAccelerationStructureKHR[]){
                        fake_as(7), fake_as(8), fake_as(7)},
                     0x40000);
   assert(batch_count == 7);
   assert(batches[6].info_count == 2 && batches[6].dsts[0] == fake_as(7) &&
          batches[6].dsts[1] == fake_as(8));
   assert(cmd.state.as_build_batch.count == 1);
   hk_flush_pending_as_builds(&cmd);
   assert(batch_count == 8);
   assert(batches[7].info_count == 1 && batches[7].dsts[0] == fake_as(7));
   assert(cmd.state.as_build_batch.count == 0);

   /* 8. Command-buffer free releases batch heap memory cleanly. */
   assert(cmd.state.as_build_batch.free != NULL);
   cmd.state.as_build_batch.free(&cmd);
   assert(cmd.state.as_build_batch.entries == NULL);
   assert(cmd.state.as_build_batch.geometries == NULL);
   assert(cmd.state.as_build_batch.ranges == NULL);
   return 0;
}
