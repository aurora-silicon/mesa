/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * D3D12 raytracing DDIs on Honeykrisp.
 *
 * Acceleration structures are implemented on VK_KHR_acceleration_structure.
 * A D3D12 acceleration structure is a byte range inside a buffer resource
 * addressed by GPU VA; Honeykrisp shares the WDDM VM, so a D3D12 VA is the
 * Vulkan device address of the same bytes.  We keep one
 * VkAccelerationStructureKHR per base VA (created on first build, copy or
 * descriptor use) so descriptor writes and copies have an object to name.
 * Instance descriptors, scratch, vertex, index, transform and AABB data are
 * all passed to Vulkan by address unchanged: the D3D12 and Vulkan instance
 * layouts and the serialized-blob header layouts are identical.
 *
 * Raytracing pipeline state objects, collections, shader identifiers and
 * DispatchRays live in aurora_d3d12_rt_pipeline.c; this file fills their
 * DDI table entries.
 */

#include "aurora_d3d12.h"

#include <stdlib.h>
#include <string.h>

struct aurora_d3d12_accel_struct {
   struct aurora_d3d12_accel_struct *next;
   uint64_t gpu_va;
   uint64_t size;
   VkAccelerationStructureTypeKHR type;
   VkAccelerationStructureKHR vk_as;
   struct aurora_d3d12_resource *res;
};

/* Ring of query slots for post-build info.  Each emit resets the slots it
 * uses inside the command buffer before writing them, so reuse is safe as
 * long as fewer than AURORA_RT_QUERY_RING queries of one type are in flight
 * between a write and its copy (they are copied immediately). */
#define AURORA_RT_QUERY_RING 1024u

enum rt_query_kind {
   RT_Q_COMPACTED = 0,
   RT_Q_SERIALIZATION,
   RT_Q_SIZE,
   RT_Q_BLAS_POINTERS,
   RT_Q_COUNT,
};

struct rt_query_ring {
   VkQueryPool pool;
   volatile LONG next;
};

static SRWLOCK g_rt_query_lock = SRWLOCK_INIT;
static struct {
   struct aurora_d3d12_device *dev;
   struct rt_query_ring ring[RT_Q_COUNT];
} g_rt_queries[8];

static VkQueryType
rt_query_vk_type(enum rt_query_kind k)
{
   switch (k) {
   case RT_Q_COMPACTED:
      return VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR;
   case RT_Q_SERIALIZATION:
      return VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SERIALIZATION_SIZE_KHR;
   case RT_Q_SIZE:
      return VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SIZE_KHR;
   case RT_Q_BLAS_POINTERS:
   default:
      return VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SERIALIZATION_BOTTOM_LEVEL_POINTERS_KHR;
   }
}

/* Returns the pool and reserves `count` consecutive slots (never wrapping
 * inside one reservation). */
static VkQueryPool
rt_query_reserve(struct aurora_d3d12_device *dev, enum rt_query_kind kind,
                 uint32_t count, uint32_t *first)
{
   if (count == 0 || count > AURORA_RT_QUERY_RING)
      return VK_NULL_HANDLE;
   if ((kind == RT_Q_SIZE || kind == RT_Q_BLAS_POINTERS) &&
       !dev->vk_caps.ext_rt_maintenance1)
      return VK_NULL_HANDLE;

   struct rt_query_ring *ring = NULL;
   AcquireSRWLockExclusive(&g_rt_query_lock);
   for (unsigned i = 0; i < ARRAY_SIZE(g_rt_queries); i++) {
      if (g_rt_queries[i].dev == dev || !g_rt_queries[i].dev) {
         g_rt_queries[i].dev = dev;
         ring = &g_rt_queries[i].ring[kind];
         break;
      }
   }
   if (ring && !ring->pool) {
      VkQueryPoolCreateInfo qci = {
         .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
         .queryType = rt_query_vk_type(kind),
         .queryCount = AURORA_RT_QUERY_RING,
      };
      if (dev->vkt->CreateQueryPool(dev->vk_device, &qci, NULL, &ring->pool) !=
          VK_SUCCESS)
         ring->pool = VK_NULL_HANDLE;
   }
   VkQueryPool pool = ring ? ring->pool : VK_NULL_HANDLE;
   uint32_t base = 0;
   if (pool) {
      base = (uint32_t)ring->next;
      if (base + count > AURORA_RT_QUERY_RING)
         base = 0;
      ring->next = (LONG)(base + count);
   }
   ReleaseSRWLockExclusive(&g_rt_query_lock);
   *first = base;
   return pool;
}

static void
rt_query_destroy_for_device(struct aurora_d3d12_device *dev)
{
   AcquireSRWLockExclusive(&g_rt_query_lock);
   for (unsigned i = 0; i < ARRAY_SIZE(g_rt_queries); i++) {
      if (g_rt_queries[i].dev != dev)
         continue;
      for (unsigned k = 0; k < RT_Q_COUNT; k++) {
         if (g_rt_queries[i].ring[k].pool)
            dev->vkt->DestroyQueryPool(dev->vk_device,
                                       g_rt_queries[i].ring[k].pool, NULL);
      }
      memset(&g_rt_queries[i], 0, sizeof(g_rt_queries[i]));
   }
   ReleaseSRWLockExclusive(&g_rt_query_lock);
}

/* =========================================================================
 * Acceleration structure registry (base GPU VA -> VkAccelerationStructureKHR)
 * ========================================================================= */
static void
destroy_as_node(struct aurora_d3d12_device *dev,
                struct aurora_d3d12_accel_struct *as)
{
   if (as->vk_as)
      dev->vkt->DestroyAccelerationStructureKHR(dev->vk_device, as->vk_as, NULL);
   free(as);
}

/* Finds or creates the acceleration structure object based at `va`.
 * `min_size` 0 means "whatever is left of the resource".  An existing object
 * is reused when it is large enough and its type is compatible; otherwise it
 * is replaced.  Replacing is safe against in-flight work: a Honeykrisp
 * acceleration structure object owns no memory, and GPU references are by
 * address. */
static VkAccelerationStructureKHR
get_or_create_as(struct aurora_d3d12_device *dev, uint64_t va,
                 VkAccelerationStructureTypeKHR type, uint64_t min_size)
{
   if (!dev || !dev->hk_ready || !dev->vk_caps.ext_accel_struct || va == 0)
      return VK_NULL_HANDLE;

   uint64_t off = 0;
   struct aurora_d3d12_resource *res =
      aurora_d3d12_find_resource_by_va(dev, va, &off);
   if (!res || !res->vk_buffer || off >= res->vk_buffer_size) {
      aurora_d3d12_log("RT: no buffer backs AS va=0x%llx",
                       (unsigned long long)va);
      return VK_NULL_HANDLE;
   }
   uint64_t avail = res->vk_buffer_size - off;
   uint64_t size = min_size ? min_size : avail;
   if (size > avail)
      size = avail;

   VkAccelerationStructureKHR out = VK_NULL_HANDLE;
   AcquireSRWLockExclusive(&dev->as_lock);
   struct aurora_d3d12_accel_struct **link = &dev->as_list;
   while (*link) {
      struct aurora_d3d12_accel_struct *as = *link;
      if (as->gpu_va == va) {
         bool type_ok = type == VK_ACCELERATION_STRUCTURE_TYPE_GENERIC_KHR ||
                        as->type == VK_ACCELERATION_STRUCTURE_TYPE_GENERIC_KHR ||
                        as->type == type;
         /* min_size == 0 is a lookup of an existing AS (post-build info, copy
          * source, update source, SRV). Never replace a live AS on a min_size==0
          * lookup: on native Gen1 RT, destroying it immediately wipes its AS
          * table entry to empty_va and discards its live GPU metadata slot! */
         bool size_ok = (min_size == 0) || (as->size >= size);
         if (as->res == res && type_ok && size_ok) {
            out = as->vk_as;
            break;
         }
         *link = as->next;
         destroy_as_node(dev, as);
         continue;
      }
      link = &as->next;
   }

   if (!out) {
      struct aurora_d3d12_accel_struct *as =
         (struct aurora_d3d12_accel_struct *)calloc(1, sizeof(*as));
      if (as) {
         VkAccelerationStructureCreateInfoKHR ci = {
            .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR,
            .buffer = res->vk_buffer,
            .offset = off,
            .size = size,
            .type = type,
         };
         VkResult vr = dev->vkt->CreateAccelerationStructureKHR(
            dev->vk_device, &ci, NULL, &as->vk_as);
         if (vr == VK_SUCCESS) {
            as->gpu_va = va;
            as->size = size;
            as->type = type;
            as->res = res;
            as->next = dev->as_list;
            dev->as_list = as;
            out = as->vk_as;
         } else {
            aurora_d3d12_log("RT: CreateAccelerationStructure vr=%d va=0x%llx size=%llu",
                             (int)vr, (unsigned long long)va,
                             (unsigned long long)size);
            free(as);
         }
      }
   }
   ReleaseSRWLockExclusive(&dev->as_lock);
   return out;
}

VkAccelerationStructureKHR
aurora_d3d12_find_accel_struct_by_va(struct aurora_d3d12_device *dev,
                                     uint64_t gpu_va)
{
   if (!dev || gpu_va == 0)
      return VK_NULL_HANDLE;

   VkAccelerationStructureKHR found = VK_NULL_HANDLE;
   AcquireSRWLockShared(&dev->as_lock);
   for (struct aurora_d3d12_accel_struct *as = dev->as_list; as; as = as->next) {
      if (as->gpu_va == gpu_va) {
         found = as->vk_as;
         break;
      }
   }
   ReleaseSRWLockShared(&dev->as_lock);
   if (found)
      return found;

   /* An SRV can name a TLAS whose build was recorded in a command list we
    * have not seen yet; the object only needs the right address. */
   return get_or_create_as(dev, gpu_va,
                           VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR, 0);
}

void
aurora_d3d12_release_accel_structs_for_resource(
   struct aurora_d3d12_device *dev, struct aurora_d3d12_resource *res)
{
   if (!dev || !res || !dev->vkt)
      return;
   AcquireSRWLockExclusive(&dev->as_lock);
   struct aurora_d3d12_accel_struct **link = &dev->as_list;
   while (*link) {
      struct aurora_d3d12_accel_struct *as = *link;
      if (as->res == res) {
         *link = as->next;
         destroy_as_node(dev, as);
         continue;
      }
      link = &as->next;
   }
   ReleaseSRWLockExclusive(&dev->as_lock);
}

void
aurora_d3d12_destroy_all_accel_structs(struct aurora_d3d12_device *dev)
{
   if (!dev || !dev->vkt)
      return;
   AcquireSRWLockExclusive(&dev->as_lock);
   while (dev->as_list) {
      struct aurora_d3d12_accel_struct *as = dev->as_list;
      dev->as_list = as->next;
      destroy_as_node(dev, as);
   }
   ReleaseSRWLockExclusive(&dev->as_lock);
   rt_query_destroy_for_device(dev);
}

/* =========================================================================
 * D3D12 build inputs -> Vulkan geometry
 * ========================================================================= */
struct rt_build_desc {
   VkAccelerationStructureBuildGeometryInfoKHR info;
   VkAccelerationStructureGeometryKHR *geoms;
   VkAccelerationStructureBuildRangeInfoKHR *ranges;
   uint32_t *max_prims;
   VkAccelerationStructureGeometryKHR one_geom;
   VkAccelerationStructureBuildRangeInfoKHR one_range;
   uint32_t one_max;
};

static void
rt_build_desc_free(struct rt_build_desc *b)
{
   if (b->geoms != &b->one_geom)
      free(b->geoms);
   if (b->ranges != &b->one_range)
      free(b->ranges);
   if (b->max_prims != &b->one_max)
      free(b->max_prims);
}

static VkIndexType
rt_index_type(DXGI_FORMAT f)
{
   switch (f) {
   case DXGI_FORMAT_R16_UINT: return VK_INDEX_TYPE_UINT16;
   case DXGI_FORMAT_R32_UINT: return VK_INDEX_TYPE_UINT32;
   default: return VK_INDEX_TYPE_NONE_KHR;
   }
}

static bool
rt_build_desc_init(struct aurora_d3d12_device *dev,
                   const D3D12DDI_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0054 *in,
                   struct rt_build_desc *b)
{
   memset(b, 0, sizeof(*b));
   b->info.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
   /* Build flag bits 0..4 have identical meaning in D3D12 and Vulkan. */
   b->info.flags = (VkBuildAccelerationStructureFlagsKHR)(in->Flags & 0x1fu);
   b->info.mode = (in->Flags & D3D12DDI_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE)
      ? VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR
      : VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;

   if (in->Type == D3D12DDI_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL) {
      b->info.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
      b->geoms = &b->one_geom;
      b->ranges = &b->one_range;
      b->max_prims = &b->one_max;
      b->one_geom = (VkAccelerationStructureGeometryKHR){
         .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
         .geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR,
         .geometry.instances = {
            .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR,
            .arrayOfPointers =
               in->DescsLayout == D3D12DDI_ELEMENTS_LAYOUT_ARRAY_OF_POINTERS,
            .data.deviceAddress = in->InstanceDescs,
         },
      };
      b->one_range.primitiveCount = in->NumDescs;
      b->one_max = in->NumDescs;
      b->info.geometryCount = 1;
      b->info.pGeometries = b->geoms;
      return true;
   }

   b->info.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
   uint32_t n = in->NumDescs;
   if (n == 0) {
      b->info.geometryCount = 0;
      return true;
   }
   b->geoms = (VkAccelerationStructureGeometryKHR *)calloc(n, sizeof(*b->geoms));
   b->ranges = (VkAccelerationStructureBuildRangeInfoKHR *)calloc(n, sizeof(*b->ranges));
   b->max_prims = (uint32_t *)calloc(n, sizeof(*b->max_prims));
   if (!b->geoms || !b->ranges || !b->max_prims) {
      rt_build_desc_free(b);
      return false;
   }

   for (uint32_t i = 0; i < n; i++) {
      const D3D12DDI_RAYTRACING_GEOMETRY_DESC_0054 *g =
         in->DescsLayout == D3D12DDI_ELEMENTS_LAYOUT_ARRAY_OF_POINTERS
            ? in->ppGeometryDescs[i] : &in->pGeometryDescs[i];
      VkAccelerationStructureGeometryKHR *vg = &b->geoms[i];
      vg->sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
      /* OPAQUE (1) and NO_DUPLICATE_ANYHIT_INVOCATION (2) match Vulkan. */
      vg->flags = (VkGeometryFlagsKHR)(g->Flags & 0x3u);

      if (g->Type == D3D12DDI_RAYTRACING_GEOMETRY_TYPE_TRIANGLES) {
         const D3D12DDI_RAYTRACING_GEOMETRY_TRIANGLES_DESC_0054 *t = &g->Triangles;
         VkIndexType it = t->IndexBuffer ? rt_index_type(t->IndexFormat)
                                         : VK_INDEX_TYPE_NONE_KHR;
         vg->geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
         vg->geometry.triangles = (VkAccelerationStructureGeometryTrianglesDataKHR){
            .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR,
            .vertexFormat = aurora_d3d12_dxgi_to_vk_format(t->VertexFormat),
            .vertexData.deviceAddress = t->VertexBuffer.StartAddress,
            .vertexStride = t->VertexBuffer.StrideInBytes,
            .maxVertex = t->VertexCount ? t->VertexCount - 1u : 0u,
            .indexType = it,
            .indexData.deviceAddress = it == VK_INDEX_TYPE_NONE_KHR ? 0 : t->IndexBuffer,
            /* The runtime forwards the application's 3x4 transform address;
             * its in-memory layout is the one Vulkan expects. */
            .transformData.deviceAddress = t->ColumnMajorTransform3x4,
         };
         uint32_t prims = (it == VK_INDEX_TYPE_NONE_KHR ? t->VertexCount
                                                        : t->IndexCount) / 3u;
         b->ranges[i].primitiveCount = prims;
         b->max_prims[i] = prims;
      } else {
         const D3D12DDI_RAYTRACING_GEOMETRY_AABBS_DESC_0054 *a = &g->AABBs;
         vg->geometryType = VK_GEOMETRY_TYPE_AABBS_KHR;
         vg->geometry.aabbs = (VkAccelerationStructureGeometryAabbsDataKHR){
            .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_AABBS_DATA_KHR,
            .data.deviceAddress = a->AABBs.StartAddress,
            .stride = a->AABBs.StrideInBytes,
         };
         b->ranges[i].primitiveCount = (uint32_t)a->AABBCount;
         b->max_prims[i] = (uint32_t)a->AABBCount;
      }
   }
   b->info.geometryCount = n;
   b->info.pGeometries = b->geoms;
   (void)dev;
   return true;
}

static void APIENTRY
aurora_d3d12_GetRaytracingAccelerationStructurePrebuildInfo(
   D3D12DDI_HDEVICE hDevice,
   CONST D3D12DDI_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0054 *pDesc,
   D3D12DDI_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO_0054 *pInfo)
{
   struct aurora_d3d12_device *dev =
      (struct aurora_d3d12_device *)hDevice.pDrvPrivate;
   if (!pInfo)
      return;
   memset(pInfo, 0, sizeof(*pInfo));
   if (!dev || !pDesc || !dev->hk_ready || !dev->vk_caps.ext_accel_struct)
      return;

   struct rt_build_desc b;
   if (!rt_build_desc_init(dev, pDesc, &b))
      return;
   b.info.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
   VkAccelerationStructureBuildSizesInfoKHR sz = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR,
   };
   dev->vkt->GetAccelerationStructureBuildSizesKHR(
      dev->vk_device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
      &b.info, b.max_prims, &sz);
   rt_build_desc_free(&b);

   /* D3D12 requires 256-byte aligned results; scratch is consumed by address. */
   pInfo->ResultDataMaxSizeInBytes = (sz.accelerationStructureSize + 255u) & ~255ull;
   pInfo->ScratchDataSizeInBytes = sz.buildScratchSize;
   pInfo->UpdateScratchDataSizeInBytes = sz.updateScratchSize;
}

/* =========================================================================
 * Command list: build, post-build info, copy
 * ========================================================================= */
static void
rt_full_barrier(struct aurora_d3d12_cmdlist *cmd)
{
   VkMemoryBarrier mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
      .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
      .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
   };
   cmd->dev->vkt->CmdPipelineBarrier(cmd->vk_cmd,
                                     VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                     VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                     0, 1, &mb, 0, NULL, 0, NULL);
}

static bool
rt_cmd_ready(struct aurora_d3d12_cmdlist *cmd)
{
   if (!cmd || !cmd->vk_cmd || !cmd->dev || !cmd->dev->hk_ready ||
       !cmd->dev->vk_caps.ext_accel_struct)
      return false;
   if (cmd->in_render_pass)
      aurora_d3d12_cmdlist_end_render_pass(cmd);
   return true;
}

static void
rt_emit_postbuild(struct aurora_d3d12_cmdlist *cmd,
                  const D3D12DDI_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC_0054 *d,
                  uint32_t n, const D3D12DDI_GPU_VIRTUAL_ADDRESS *src_vas)
{
   struct aurora_d3d12_device *dev = cmd->dev;
   if (!d || n == 0 || !src_vas)
      return;

   uint64_t dst_off = 0;
   struct aurora_d3d12_resource *dst =
      aurora_d3d12_find_resource_by_va(dev, d->DestBuffer, &dst_off);
   if (!dst || !dst->vk_buffer) {
      aurora_d3d12_log("RT: postbuild dest va=0x%llx has no buffer",
                       (unsigned long long)d->DestBuffer);
      return;
   }

   VkAccelerationStructureKHR stack_as[16];
   VkAccelerationStructureKHR *as = n <= 16 ? stack_as
      : (VkAccelerationStructureKHR *)calloc(n, sizeof(*as));
   if (!as)
      return;
   bool all_valid = true;
   for (uint32_t i = 0; i < n; i++) {
      as[i] = get_or_create_as(dev, src_vas[i],
                               VK_ACCELERATION_STRUCTURE_TYPE_GENERIC_KHR, 0);
      if (!as[i])
         all_valid = false;
   }
   if (!all_valid) {
      if (as != stack_as)
         free(as);
      return;
   }

   /* Each (query kind, byte offset within an element) pair the D3D12 output
    * struct needs; stride is the D3D12 element size. */
   enum rt_query_kind kinds[2];
   uint32_t offsets[2];
   unsigned nk = 0;
   uint64_t stride = sizeof(UINT64);
   switch (d->InfoType) {
   case D3D12DDI_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_COMPACTED_SIZE:
      kinds[nk] = RT_Q_COMPACTED; offsets[nk++] = 0;
      break;
   case D3D12DDI_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_TOOLS_VISUALIZATION:
   case D3D12DDI_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_CURRENT_SIZE:
      kinds[nk] = dev->vk_caps.ext_rt_maintenance1 ? RT_Q_SIZE : RT_Q_COMPACTED;
      offsets[nk++] = 0;
      break;
   case D3D12DDI_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_SERIALIZATION:
      stride = 2 * sizeof(UINT64);
      kinds[nk] = RT_Q_SERIALIZATION; offsets[nk++] = 0;
      if (dev->vk_caps.ext_rt_maintenance1) {
         kinds[nk] = RT_Q_BLAS_POINTERS; offsets[nk++] = sizeof(UINT64);
      } else {
         /* Without the pointer-count query, report zero pointers. */
         for (uint32_t i = 0; i < n; i++)
            dev->vkt->CmdFillBuffer(cmd->vk_cmd, dst->vk_buffer,
                                    dst_off + i * stride + sizeof(UINT64),
                                    sizeof(UINT64), 0);
      }
      break;
   default:
      aurora_d3d12_log("RT: postbuild info type %u not handled",
                       (unsigned)d->InfoType);
      break;
   }
   aurora_d3d12_resource_note_gpu_write(dst, dst_off, n * stride);

   for (unsigned k = 0; k < nk; k++) {
      uint32_t first = 0;
      VkQueryPool pool = rt_query_reserve(dev, kinds[k], n, &first);
      if (!pool)
         continue;
      dev->vkt->CmdResetQueryPool(cmd->vk_cmd, pool, first, n);
      dev->vkt->CmdWriteAccelerationStructuresPropertiesKHR(
         cmd->vk_cmd, n, as, rt_query_vk_type(kinds[k]), pool, first);
      dev->vkt->CmdCopyQueryPoolResults(
         cmd->vk_cmd, pool, first, n, dst->vk_buffer,
         dst_off + offsets[k], stride,
         VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
   }
   if (as != stack_as)
      free(as);
}

static VOID APIENTRY
aurora_d3d12_BuildRaytracingAccelerationStructure(
   D3D12DDI_HCOMMANDLIST hCmd,
   CONST D3D12DDIARG_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_0054 *pArgs)
{
   struct aurora_d3d12_cmdlist *cmd =
      (struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate;
   if (!pArgs || !rt_cmd_ready(cmd))
      return;
   struct aurora_d3d12_device *dev = cmd->dev;

   struct rt_build_desc b;
   if (!rt_build_desc_init(dev, &pArgs->Inputs, &b))
      return;

   VkAccelerationStructureBuildSizesInfoKHR sz = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR,
   };
   VkBuildAccelerationStructureModeKHR mode = b.info.mode;
   b.info.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
   dev->vkt->GetAccelerationStructureBuildSizesKHR(
      dev->vk_device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
      &b.info, b.max_prims, &sz);
   b.info.mode = mode;

   VkAccelerationStructureKHR dst =
      get_or_create_as(dev, pArgs->DestAccelerationStructureData, b.info.type,
                       sz.accelerationStructureSize);
   VkAccelerationStructureKHR src = VK_NULL_HANDLE;
   if (mode == VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR) {
      uint64_t src_va = pArgs->SourceAccelerationStructureData
         ? pArgs->SourceAccelerationStructureData
         : pArgs->DestAccelerationStructureData;
      src = src_va == pArgs->DestAccelerationStructureData
         ? dst : get_or_create_as(dev, src_va, b.info.type, 0);
   }
   if (!dst || (mode == VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR && !src)) {
      aurora_d3d12_log("RT: build skipped dst=0x%llx (no AS object)",
                       (unsigned long long)pArgs->DestAccelerationStructureData);
      rt_build_desc_free(&b);
      return;
   }

   b.info.dstAccelerationStructure = dst;
   b.info.srcAccelerationStructure = src;
   b.info.scratchData.deviceAddress = pArgs->ScratchAccelerationStructureData;
   aurora_d3d12_note_gpu_write_va(dev, pArgs->DestAccelerationStructureData,
                                  sz.accelerationStructureSize);
   aurora_d3d12_note_gpu_write_va(
      dev, pArgs->ScratchAccelerationStructureData,
      mode == VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR
         ? sz.updateScratchSize : sz.buildScratchSize);

   /* Inputs (vertex/instance data written by earlier copies or shaders) must
    * be visible to the build. */
   rt_full_barrier(cmd);
   const VkAccelerationStructureBuildRangeInfoKHR *pr = b.ranges;
   dev->vkt->CmdBuildAccelerationStructuresKHR(cmd->vk_cmd, 1, &b.info, &pr);
   cmd->has_commands = true;
   rt_build_desc_free(&b);

   if (pArgs->NumPostbuildInfoDescs && pArgs->pPostbuildInfoDescs) {
      rt_full_barrier(cmd);
      for (UINT i = 0; i < pArgs->NumPostbuildInfoDescs; i++)
         rt_emit_postbuild(cmd, &pArgs->pPostbuildInfoDescs[i], 1,
                           &pArgs->DestAccelerationStructureData);
   }
}

static VOID APIENTRY
aurora_d3d12_EmitRaytracingAccelerationStructurePostbuildInfo(
   D3D12DDI_HCOMMANDLIST hCmd,
   CONST D3D12DDIARG_EMIT_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_0054 *pArgs)
{
   struct aurora_d3d12_cmdlist *cmd =
      (struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate;
   if (!pArgs || !rt_cmd_ready(cmd))
      return;
   rt_full_barrier(cmd);
   rt_emit_postbuild(cmd, &pArgs->Desc, pArgs->NumSourceAccelerationStructures,
                     pArgs->pSourceAccelerationStructureData);
   cmd->has_commands = true;
}

static VOID APIENTRY
aurora_d3d12_CopyRaytracingAccelerationStructure(
   D3D12DDI_HCOMMANDLIST hCmd,
   CONST D3D12DDIARG_COPY_RAYTRACING_ACCELERATION_STRUCTURE_0054 *pArgs)
{
   struct aurora_d3d12_cmdlist *cmd =
      (struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate;
   if (!pArgs || !rt_cmd_ready(cmd))
      return;
   struct aurora_d3d12_device *dev = cmd->dev;
   uint64_t dst_va = pArgs->DestAccelerationStructureData;
   uint64_t src_va = pArgs->SourceAccelerationStructureData;

   /* The GPU decides how much it writes. */
   aurora_d3d12_note_gpu_write_va(dev, dst_va, AURORA_WHOLE_RESOURCE);

   rt_full_barrier(cmd);
   switch (pArgs->Mode) {
   case D3D12DDI_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_SERIALIZE: {
      VkAccelerationStructureKHR src =
         get_or_create_as(dev, src_va, VK_ACCELERATION_STRUCTURE_TYPE_GENERIC_KHR, 0);
      if (!src)
         break;
      /* D3D12 and Vulkan serialized blobs share one header layout:
       * 32-byte driver identifier, serialized size, deserialized size,
       * bottom-level pointer count, then the pointers. */
      VkCopyAccelerationStructureToMemoryInfoKHR ci = {
         .sType = VK_STRUCTURE_TYPE_COPY_ACCELERATION_STRUCTURE_TO_MEMORY_INFO_KHR,
         .src = src,
         .dst.deviceAddress = dst_va,
         .mode = VK_COPY_ACCELERATION_STRUCTURE_MODE_SERIALIZE_KHR,
      };
      dev->vkt->CmdCopyAccelerationStructureToMemoryKHR(cmd->vk_cmd, &ci);
      break;
   }
   case D3D12DDI_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_DESERIALIZE: {
      VkAccelerationStructureKHR dst =
         get_or_create_as(dev, dst_va, VK_ACCELERATION_STRUCTURE_TYPE_GENERIC_KHR, 0);
      if (!dst)
         break;
      VkCopyMemoryToAccelerationStructureInfoKHR ci = {
         .sType = VK_STRUCTURE_TYPE_COPY_MEMORY_TO_ACCELERATION_STRUCTURE_INFO_KHR,
         .src.deviceAddress = src_va,
         .dst = dst,
         .mode = VK_COPY_ACCELERATION_STRUCTURE_MODE_DESERIALIZE_KHR,
      };
      dev->vkt->CmdCopyMemoryToAccelerationStructureKHR(cmd->vk_cmd, &ci);
      break;
   }
   case D3D12DDI_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_CLONE:
   case D3D12DDI_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_COMPACT:
   case D3D12DDI_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_VISUALIZATION_DECODE_FOR_TOOLS:
   default: {
      VkAccelerationStructureTypeKHR type = VK_ACCELERATION_STRUCTURE_TYPE_GENERIC_KHR;
      uint64_t src_size = 0;
      AcquireSRWLockShared(&dev->as_lock);
      for (struct aurora_d3d12_accel_struct *a = dev->as_list; a; a = a->next) {
         if (a->gpu_va == src_va) {
            type = a->type;
            src_size = a->size;
            break;
         }
      }
      ReleaseSRWLockShared(&dev->as_lock);
      VkAccelerationStructureKHR src = get_or_create_as(dev, src_va, type, 0);
      bool compact =
         pArgs->Mode == D3D12DDI_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_COMPACT;
      /* A clone needs the source's size; a compacted copy fits in whatever
       * the application sized from the compacted-size query. */
      VkAccelerationStructureKHR dst =
         get_or_create_as(dev, dst_va, type, compact ? 0 : src_size);
      if (!src || !dst)
         break;
      VkCopyAccelerationStructureInfoKHR ci = {
         .sType = VK_STRUCTURE_TYPE_COPY_ACCELERATION_STRUCTURE_INFO_KHR,
         .src = src,
         .dst = dst,
         .mode = compact ? VK_COPY_ACCELERATION_STRUCTURE_MODE_COMPACT_KHR
                         : VK_COPY_ACCELERATION_STRUCTURE_MODE_CLONE_KHR,
      };
      dev->vkt->CmdCopyAccelerationStructureKHR(cmd->vk_cmd, &ci);
      break;
   }
   }
   rt_full_barrier(cmd);
   cmd->has_commands = true;
}

/* =========================================================================
 * Serialized acceleration structure compatibility
 * ========================================================================= */
static D3D12DDI_DRIVER_MATCHING_IDENTIFIER_STATUS APIENTRY
aurora_d3d12_CheckDriverMatchingIdentifier(
   D3D12DDI_HDEVICE hDevice, D3D12DDI_SERIALIZED_DATA_TYPE type,
   CONST D3D12DDI_SERIALIZED_DATA_DRIVER_MATCHING_IDENTIFIER_0054 *pId)
{
   struct aurora_d3d12_device *dev =
      (struct aurora_d3d12_device *)hDevice.pDrvPrivate;
   if (type != D3D12DDI_SERIALIZED_DATA_RAYTRACING_ACCELERATION_STRUCTURE)
      return D3D12DDI_DRIVER_MATCHING_IDENTIFIER_UNSUPPORTED_TYPE;
   if (!dev || !pId || !dev->hk_ready || !dev->vk_caps.ext_accel_struct)
      return D3D12DDI_DRIVER_MATCHING_IDENTIFIER_UNRECOGNIZED;

   /* The 32-byte identifier is Vulkan's driverUUID + compatibility block. */
   _Static_assert(sizeof(*pId) == 2 * VK_UUID_SIZE, "identifier layout");
   VkAccelerationStructureVersionInfoKHR vi = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_VERSION_INFO_KHR,
      .pVersionData = (const uint8_t *)pId,
   };
   VkAccelerationStructureCompatibilityKHR compat =
      VK_ACCELERATION_STRUCTURE_COMPATIBILITY_INCOMPATIBLE_KHR;
   dev->vkt->GetDeviceAccelerationStructureCompatibilityKHR(dev->vk_device, &vi,
                                                            &compat);
   if (compat == VK_ACCELERATION_STRUCTURE_COMPATIBILITY_COMPATIBLE_KHR)
      return D3D12DDI_DRIVER_MATCHING_IDENTIFIER_COMPATIBLE_WITH_DEVICE;

   /* Same driver (driverUUID matches) but a different build: version
    * mismatch.  Anything else was not produced by this driver. */
   VkPhysicalDeviceIDProperties idp = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES,
   };
   VkPhysicalDeviceProperties2 p2 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
      .pNext = &idp,
   };
   struct hk_physical_device *hk_pdev =
      hk_physical_device_from_handle(dev->vk_pdev);
   hk_pdev->vk.dispatch_table.GetPhysicalDeviceProperties2(dev->vk_pdev, &p2);
   return memcmp(&pId->DriverOpaqueGUID, idp.driverUUID, VK_UUID_SIZE) == 0
      ? D3D12DDI_DRIVER_MATCHING_IDENTIFIER_INCOMPATIBLE_VERSION
      : D3D12DDI_DRIVER_MATCHING_IDENTIFIER_UNRECOGNIZED;
}

/* =========================================================================
 * Table fill
 * ========================================================================= */
#define FILL_RT_DEVICE_AS(f) do { \
   (f)->pfnGetRaytracingAccelerationStructurePrebuildInfo = \
      aurora_d3d12_GetRaytracingAccelerationStructurePrebuildInfo; \
   (f)->pfnCheckDriverMatchingIdentifier = \
      aurora_d3d12_CheckDriverMatchingIdentifier; \
} while (0)

#define FILL_RT_CMDLIST_AS(f) do { \
   (f)->pfnBuildRaytracingAccelerationStructure = \
      aurora_d3d12_BuildRaytracingAccelerationStructure; \
   (f)->pfnEmitRaytracingAccelerationStructurePostbuildInfo = \
      aurora_d3d12_EmitRaytracingAccelerationStructurePostbuildInfo; \
   (f)->pfnCopyRaytracingAccelerationStructure = \
      aurora_d3d12_CopyRaytracingAccelerationStructure; \
} while (0)

void
aurora_d3d12_fill_rt_device_funcs_0054(D3D12DDI_DEVICE_FUNCS_CORE_0054 *f)
{
   FILL_RT_DEVICE_AS(f);
   aurora_d3d12_rt_pipeline_fill_device_0054(f);
}

void
aurora_d3d12_fill_rt_device_funcs_0075(D3D12DDI_DEVICE_FUNCS_CORE_0075 *f)
{
   FILL_RT_DEVICE_AS(f);
   aurora_d3d12_rt_pipeline_fill_device_0075(f);
}

void
aurora_d3d12_fill_rt_device_funcs_0088(D3D12DDI_DEVICE_FUNCS_CORE_0088 *f)
{
   FILL_RT_DEVICE_AS(f);
   aurora_d3d12_rt_pipeline_fill_device_0088(f);
}

void
aurora_d3d12_fill_rt_cmdlist_funcs_0054(D3D12DDI_COMMAND_LIST_FUNCS_3D_0054 *f)
{
   FILL_RT_CMDLIST_AS(f);
   aurora_d3d12_rt_pipeline_fill_cmdlist_0054(f);
}

void
aurora_d3d12_fill_rt_cmdlist_funcs_0074(D3D12DDI_COMMAND_LIST_FUNCS_3D_0074 *f)
{
   FILL_RT_CMDLIST_AS(f);
   aurora_d3d12_rt_pipeline_fill_cmdlist_0074(f);
}

void
aurora_d3d12_fill_rt_cmdlist_funcs_0094(D3D12DDI_COMMAND_LIST_FUNCS_3D_0094 *f)
{
   FILL_RT_CMDLIST_AS(f);
   aurora_d3d12_rt_pipeline_fill_cmdlist_0094(f);
}
