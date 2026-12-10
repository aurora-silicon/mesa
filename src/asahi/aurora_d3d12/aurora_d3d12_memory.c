/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * D3D12 Heaps, Resources, Residency, Mapping, and Zero-Copy Honeykrisp
 * WDDM Allocation Import.
 */

#include "aurora_d3d12.h"

#include <stdlib.h>
#include <string.h>

static uint64_t
align_up_u64(uint64_t v, uint64_t a)
{
   return (v + a - 1) & ~(a - 1);
}

static void
calc_resource_layout(const D3D12DDIARG_CREATERESOURCE_0003 *desc,
                     uint64_t *out_size,
                     uint32_t *out_align,
                     uint32_t *out_row_pitch,
                     uint32_t *out_slice_pitch)
{
   uint32_t align = 65536u;
   uint64_t size = 0;
   uint32_t row_pitch = 0;
   uint32_t slice_pitch = 0;

   if (desc->ResourceType == D3D12DDI_RT_BUFFER) {
      size = align_up_u64(desc->Width ? desc->Width : 64u, 65536u);
      row_pitch = (uint32_t)(desc->Width < UINT32_MAX ? desc->Width : UINT32_MAX);
      slice_pitch = row_pitch;
   } else {
      uint32_t bpp = aurora_d3d12_format_bpp(desc->Format);
      bool compressed = aurora_d3d12_format_is_compressed(desc->Format);
      uint32_t w = (uint32_t)(desc->Width ? desc->Width : 1);
      uint32_t h = desc->Height ? desc->Height : 1;
      uint32_t d = desc->DepthOrArraySize ? desc->DepthOrArraySize : 1;
      uint32_t mips = desc->MipLevels ? desc->MipLevels : 1;
      uint32_t samples = desc->SampleDesc.Count ? desc->SampleDesc.Count : 1;

      if (desc->pRowMajorLayout && desc->pRowMajorLayout->RowPitch > 0) {
         row_pitch = desc->pRowMajorLayout->RowPitch;
         slice_pitch = desc->pRowMajorLayout->SlicePitch ?
            desc->pRowMajorLayout->SlicePitch : row_pitch * h;
         size = (uint64_t)slice_pitch * d;
      } else {
         uint64_t total_per_slice = 0;
         for (uint32_t m = 0; m < mips; m++) {
            uint32_t mw = w >> m; if (mw < 1) mw = 1;
            uint32_t mh = h >> m; if (mh < 1) mh = 1;
            uint32_t md = (desc->ResourceType == D3D12DDI_RT_TEXTURE3D) ?
               (d >> m) : 1;
            if (md < 1) md = 1;

            uint32_t rp, rows;
            if (compressed) {
               uint32_t bw = (mw + 3u) / 4u;
               uint32_t bh = (mh + 3u) / 4u;
               rp = (uint32_t)align_up_u64((uint64_t)bw * bpp, 256u);
               rows = bh;
            } else {
               rp = (uint32_t)align_up_u64((uint64_t)mw * bpp, 256u);
               rows = mh;
            }
            uint64_t sp = align_up_u64((uint64_t)rp * rows, 512u);
            if (m == 0) {
               row_pitch = rp;
               slice_pitch = (uint32_t)(sp < UINT32_MAX ? sp : UINT32_MAX);
            }
            total_per_slice += sp * md;
         }
         uint32_t array_slices =
            (desc->ResourceType == D3D12DDI_RT_TEXTURE3D) ? 1u : d;
         /* Add 25% headroom + 64 KiB alignment so Honeykrisp AIL tiled layout
          * always fits inside the WDDM allocation. */
         uint64_t raw = total_per_slice * array_slices * samples;
         size = align_up_u64(raw + (raw / 4u) + 65536u, 65536u);
      }
      if (size < 65536u)
         size = 65536u;
   }

   if (out_size) *out_size = size;
   if (out_align) *out_align = align;
   if (out_row_pitch) *out_row_pitch = row_pitch;
   if (out_slice_pitch) *out_slice_pitch = slice_pitch;
}

/* =========================================================================
 * Resource VA Registry (for resolving CBV/VB/IB/Root GPU VAs -> VkBuffer)
 * ========================================================================= */
static void
res_list_add(struct aurora_d3d12_device *dev, struct aurora_d3d12_resource *res)
{
   AcquireSRWLockExclusive(&dev->res_lock);
   res->next = dev->res_list;
   dev->res_list = res;
   ReleaseSRWLockExclusive(&dev->res_lock);
}

static void
res_list_remove(struct aurora_d3d12_device *dev,
                struct aurora_d3d12_resource *res)
{
   AcquireSRWLockExclusive(&dev->res_lock);
   struct aurora_d3d12_resource **pp = &dev->res_list;
   while (*pp) {
      if (*pp == res) {
         *pp = res->next;
         res->next = NULL;
         break;
      }
      pp = &(*pp)->next;
   }
   ReleaseSRWLockExclusive(&dev->res_lock);
}

struct aurora_d3d12_resource *
aurora_d3d12_find_resource_by_va(struct aurora_d3d12_device *dev,
                                 uint64_t gpu_va,
                                 uint64_t *out_offset)
{
   if (!dev || gpu_va == 0)
      return NULL;

   struct aurora_d3d12_resource *found = NULL;
   AcquireSRWLockShared(&dev->res_lock);
   for (struct aurora_d3d12_resource *r = dev->res_list; r; r = r->next) {
      if (r->gpu_va != 0 && gpu_va >= r->gpu_va &&
          gpu_va < r->gpu_va + r->size) {
         found = r;
         if (out_offset)
            *out_offset = gpu_va - r->gpu_va;
         break;
      }
   }
   ReleaseSRWLockShared(&dev->res_lock);
   return found;
}

/* =========================================================================
 * Helper: create WDDM allocation for a Heap and zero-copy import into HK
 * ========================================================================= */
static HRESULT
aurora_d3d12_alloc_heap_backing(struct aurora_d3d12_device *dev,
                                struct aurora_d3d12_heap *heap,
                                const D3D12DDIARG_CREATEHEAP_0001 *hdesc,
                                const D3D12DDIARG_CREATERESOURCE_0003 *rdesc,
                                D3D12DDI_HRTRESOURCE hRTResource)
{
   uint64_t byte_size = hdesc ? hdesc->ByteSize : 0;
   /* Committed resources pass sentinel/0 ByteSize on the implicit heap. */
   if ((byte_size == 0 || byte_size >= (UINT64_C(1) << 40)) && rdesc)
      calc_resource_layout(rdesc, &byte_size, NULL, NULL, NULL);
   if (byte_size == 0 || byte_size >= (UINT64_C(1) << 40))
      byte_size = 65536u;
   byte_size = align_up_u64(byte_size, 65536u);
   heap->size = byte_size;

   bool want_primary = hdesc && (hdesc->Flags & D3D12DDI_HEAP_FLAG_PRIMARY);
   bool want_shared =
      want_primary ||
      (rdesc && (rdesc->Flags & D3D12DDI_RESOURCE_FLAG_0003_CROSS_ADAPTER)) ||
      (hdesc && (hdesc->Flags & D3D12DDI_HEAP_FLAG_COHERENT_SYSTEMWIDE));
   bool cpu_mappable =
      hdesc && (hdesc->CPUPageProperty == D3D12DDI_CPU_PAGE_PROPERTY_WRITE_COMBINE ||
                hdesc->CPUPageProperty == D3D12DDI_CPU_PAGE_PROPERTY_WRITE_BACK);
   uint32_t kmd_flags = (cpu_mappable && !want_shared)
      ? AURORA_AGXW_ALLOC_VM_PRIVATE
      : AURORA_AGXW_ALLOC_SHAREABLE;
   if (hdesc && hdesc->CPUPageProperty == D3D12DDI_CPU_PAGE_PROPERTY_WRITE_BACK)
      kmd_flags |= AURORA_AGXW_ALLOC_WRITEBACK;
   if (want_primary) {
      heap->is_primary = true;
      bool bgra_primary = rdesc && rdesc->ResourceType == D3D12DDI_RT_TEXTURE2D &&
         (rdesc->Format == DXGI_FORMAT_B8G8R8A8_UNORM ||
          rdesc->Format == DXGI_FORMAT_B8G8R8A8_UNORM_SRGB ||
          rdesc->Format == DXGI_FORMAT_B8G8R8X8_UNORM ||
          rdesc->Format == DXGI_FORMAT_B8G8R8X8_UNORM_SRGB);
      if (bgra_primary) {
         /* AppleAgxWddm standard primary contract requires exact 64 KiB-rounded
          * linear pitch*height size and no WRITEBACK bit. */
         kmd_flags &= ~AURORA_AGXW_ALLOC_WRITEBACK;
         kmd_flags |= AURORA_AGXW_ALLOC_PRIMARY;
         uint64_t row_bytes = rdesc->Width * 4u;
         if ((row_bytes & 127u) != 0u) {
            kmd_flags |= AURORA_AGXW_ALLOC_PITCH_ALIGN128;
            row_bytes = align_up_u64(row_bytes, 128u);
         }
         byte_size = align_up_u64(row_bytes * rdesc->Height, 65536u);
         heap->size = byte_size;
      }
   }
   heap->kmd_flags = kmd_flags;

   /* Pack standard_desc for shareable/primary 2D textures (DWM/DXGI scanout). */
   uint64_t standard_desc = 0;
   if ((kmd_flags & (AURORA_AGXW_ALLOC_PRIMARY | AURORA_AGXW_ALLOC_SHAREABLE)) &&
       rdesc && rdesc->ResourceType == D3D12DDI_RT_TEXTURE2D &&
       rdesc->Width > 0 && rdesc->Width <= AURORA_AGXW_STD_DESC_DIM_MASK &&
       rdesc->Height > 0 && rdesc->Height <= AURORA_AGXW_STD_DESC_DIM_MASK &&
       rdesc->Format > 0 && rdesc->Format <= 0xffffu) {
      /* Standard D3D9 format token for BGRA8/RGBA8 scanout/DWM sharing. */
      uint32_t d3d9_fmt = 21u; /* D3DFMT_A8R8G8B8 */
      if (rdesc->Format == DXGI_FORMAT_R8G8B8A8_UNORM ||
          rdesc->Format == DXGI_FORMAT_R8G8B8A8_UNORM_SRGB)
         d3d9_fmt = 32u; /* D3DFMT_A8B8G8R8 */
      else if (rdesc->Format == DXGI_FORMAT_R16G16B16A16_FLOAT)
         d3d9_fmt = 113u; /* D3DFMT_A16B16G16R16F */
      else if (rdesc->Format == DXGI_FORMAT_R10G10B10A2_UNORM)
         d3d9_fmt = 31u; /* D3DFMT_A2B10G10R10 */
      standard_desc = (AURORA_AGXW_STD_DESC_TAG << 56) |
                      ((uint64_t)(d3d9_fmt & 0xffffu) << 40) |
                      ((uint64_t)(rdesc->Height & AURORA_AGXW_STD_DESC_DIM_MASK) << 20) |
                      (uint64_t)(rdesc->Width & AURORA_AGXW_STD_DESC_DIM_MASK);
   }

   /* Allocate via D3D12Core's pfnAllocateCb (or fallback KT pfnAllocateCb). */
   struct aurora_d3d12_alloc_private ap;
   memset(&ap, 0, sizeof(ap));
   ap.version = AURORA_AGXW_ALLOC_VERSION;
   ap.struct_size = sizeof(ap);
   ap.size = byte_size;
   ap.flags = kmd_flags;
   ap.align_log2 = 16u; /* 64 KiB */
   ap.reserved = standard_desc;

   struct aurora_d3d12_resource_private rp;
   memset(&rp, 0, sizeof(rp));
   rp.version = AURORA_AGXW_RES_VERSION;
   rp.struct_size = sizeof(rp);
   rp.allocation_count = 1u;

   if (dev->rt_callbacks.pfnAllocateCb) {
      D3D12DDI_ALLOCATION_INFO_0022 ai;
      memset(&ai, 0, sizeof(ai));
      ai.pPrivateDriverData = &ap;
      ai.PrivateDriverDataSize = sizeof(ap);
      if (kmd_flags & AURORA_AGXW_ALLOC_PRIMARY)
         ai.Flags = D3D12DDI_ALLOCATION_INFO_FLAGS_0022_PRIMARY;

      D3D12DDICB_ALLOCATE_0022 a12;
      memset(&a12, 0, sizeof(a12));
      if (hRTResource.handle) {
         a12.hResource = hRTResource.handle;
         a12.pPrivateDriverData = &rp;
         a12.PrivateDriverDataSize = sizeof(rp);
      }
      a12.NumAllocations = 1;
      a12.pAllocationInfo = &ai;

      HRESULT hr = dev->rt_callbacks.pfnAllocateCb(dev->rt_device, &a12);
      if (FAILED(hr)) {
         aurora_d3d12_log("p12UM AllocateCb failed hr=0x%08x size=%llu flags=0x%x hRTRes=%p",
                          (unsigned)hr, (unsigned long long)byte_size, kmd_flags,
                          hRTResource.handle);
         return hr;
      }
      heap->km_alloc = ai.hAllocation;
      heap->km_resource = a12.hKMResource;
      heap->rt_alloc_resource = a12.hResource;
      heap->owns_km_alloc = true;
   } else if (dev->kt_callbacks.pfnAllocateCb) {
      D3DDDI_ALLOCATIONINFO2 ai2;
      memset(&ai2, 0, sizeof(ai2));
      ai2.pPrivateDriverData = &ap;
      ai2.PrivateDriverDataSize = sizeof(ap);
      if (kmd_flags & AURORA_AGXW_ALLOC_PRIMARY)
         ai2.Flags.Primary = 1;

      D3DDDICB_ALLOCATE a;
      memset(&a, 0, sizeof(a));
      if (hRTResource.handle) {
         a.hResource = hRTResource.handle;
         a.pPrivateDriverData = &rp;
         a.PrivateDriverDataSize = sizeof(rp);
      }
      a.NumAllocations = 1;
      a.pAllocationInfo2 = &ai2;

      HRESULT hr = dev->kt_callbacks.pfnAllocateCb(dev->rt_device.handle, &a);
      if (FAILED(hr)) {
         aurora_d3d12_log("pKT AllocateCb failed hr=0x%08x size=%llu",
                          (unsigned)hr, (unsigned long long)byte_size);
         return hr;
      }
      heap->km_alloc = ai2.hAllocation;
      heap->km_resource = a.hKMResource;
      heap->rt_alloc_resource = a.hResource;
      heap->owns_km_alloc = true;
   } else {
      return E_FAIL;
   }

   /* Zero-copy import this exact WDDM allocation into Honeykrisp so BOTH
    * D3D12 (CPU Lock2 / DXGI Present) and Honeykrisp (GPU shaders / copies)
    * operate on the same physical pages and identical GPU VA! */
   if (dev->hk_ready && heap->km_alloc != 0) {
      VkMemoryAllocateFlagsInfo flags_info = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
         .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
      };
      VkImportMemoryWin32HandleInfoKHR imp = {
         .sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_WIN32_HANDLE_INFO_KHR,
         .pNext = &flags_info,
         .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_KMT_BIT,
         .handle = (HANDLE)(uintptr_t)(AGX_D3DKMT_LOCAL_ALLOCATION_TAG |
                                       (uint64_t)heap->km_alloc),
      };
      VkMemoryAllocateInfo mai = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
         .pNext = &imp,
         .allocationSize = byte_size,
         .memoryTypeIndex = dev->mem_type_local_import,
      };

      VkResult vr = dev->vkt->AllocateMemory(dev->vk_device, &mai, NULL,
                                             &heap->vk_mem);
      if (vr == VK_SUCCESS) {
         struct hk_device_memory *hk_mem =
            hk_device_memory_from_handle(heap->vk_mem);
         heap->agx_bo = hk_mem->bo;
         heap->gpu_va = hk_mem->bo->va->addr;

         /* Create a whole-heap VkBuffer for linear transfers & buffer views. */
         VkBufferCreateInfo bci = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .size = byte_size,
            .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                     VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                     VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT |
                     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                     VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT |
                     VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT |
                     VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
                     VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
                     VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
                     VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
         };
         if (dev->vkt->CreateBuffer(dev->vk_device, &bci, NULL,
                                    &heap->vk_buffer) == VK_SUCCESS) {
            dev->vkt->BindBufferMemory(dev->vk_device, heap->vk_buffer,
                                       heap->vk_mem, 0);
         }
      } else {
         aurora_d3d12_log("hk_AllocateMemory local import FAILED vr=%d alloc=0x%x size=%llu",
                          (int)vr, (unsigned)heap->km_alloc,
                          (unsigned long long)byte_size);
         /* Fallback: allocate standalone HK VkDeviceMemory if bridge wasn't active */
         if (!dev->hk_using_rt_bridge) {
            VkMemoryAllocateInfo mai2 = {
               .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
               .pNext = &flags_info,
               .allocationSize = byte_size,
               .memoryTypeIndex = dev->mem_type_upload,
            };
            if (dev->vkt->AllocateMemory(dev->vk_device, &mai2, NULL,
                                         &heap->vk_mem) == VK_SUCCESS) {
               struct hk_device_memory *hk_mem =
                  hk_device_memory_from_handle(heap->vk_mem);
               heap->agx_bo = hk_mem->bo;
               heap->gpu_va = hk_mem->bo->va->addr;
               VkBufferCreateInfo bci = {
                  .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                  .size = byte_size,
                  .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                           VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                           VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT |
                           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                           VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
                           VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
                           VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
                           VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                  .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
               };
               if (dev->vkt->CreateBuffer(dev->vk_device, &bci, NULL,
                                          &heap->vk_buffer) == VK_SUCCESS) {
                  dev->vkt->BindBufferMemory(dev->vk_device, heap->vk_buffer,
                                             heap->vk_mem, 0);
               }
            }
         } else {
            return E_OUTOFMEMORY;
         }
      }
   }

   return S_OK;
}

static HRESULT
aurora_d3d12_bind_resource_vk(struct aurora_d3d12_device *dev,
                              struct aurora_d3d12_resource *res,
                              struct aurora_d3d12_heap *heap)
{
   if (!dev->hk_ready || !heap || !heap->vk_mem)
      return S_OK;

   const D3D12DDIARG_CREATERESOURCE_0003 *d = &res->desc;
   if (d->ResourceType == D3D12DDI_RT_BUFFER) {
      res->is_buffer = true;
      VkBufferCreateInfo bci = {
         .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
         .size = d->Width ? d->Width : 64u,
         .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                  VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                  VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT |
                  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                  VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT |
                  VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT |
                  VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
                  VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
                  VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
                  VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
         .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
      };
      VkResult vr = dev->vkt->CreateBuffer(dev->vk_device, &bci, NULL,
                                           &res->vk_buffer);
      if (vr != VK_SUCCESS)
         return E_OUTOFMEMORY;
      vr = dev->vkt->BindBufferMemory(dev->vk_device, res->vk_buffer,
                                      heap->vk_mem, res->heap_offset);
      if (vr != VK_SUCCESS) {
         aurora_d3d12_log("BindBufferMemory failed vr=%d off=%llu",
                          (int)vr, (unsigned long long)res->heap_offset);
         return E_OUTOFMEMORY;
      }
      res->gpu_va = heap->gpu_va + res->heap_offset;
   } else {
      res->is_buffer = false;
      res->vk_format = aurora_d3d12_dxgi_to_vk_format(d->Format);
      if (res->vk_format == VK_FORMAT_UNDEFINED)
         res->vk_format = VK_FORMAT_R8G8B8A8_UNORM;

      VkImageType itype = VK_IMAGE_TYPE_2D;
      uint32_t depth = 1;
      uint32_t layers = d->DepthOrArraySize ? d->DepthOrArraySize : 1;
      if (d->ResourceType == D3D12DDI_RT_TEXTURE1D) {
         itype = VK_IMAGE_TYPE_1D;
      } else if (d->ResourceType == D3D12DDI_RT_TEXTURE3D) {
         itype = VK_IMAGE_TYPE_3D;
         depth = layers;
         layers = 1;
      }

      VkImageUsageFlags usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                                VK_IMAGE_USAGE_SAMPLED_BIT;
      bool is_ds = aurora_d3d12_format_is_depth_stencil(d->Format) ||
                   (d->Flags & D3D12DDI_RESOURCE_FLAG_0003_DEPTH_STENCIL);
      if (is_ds) {
         usage |= VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
      } else {
         if ((d->Flags & D3D12DDI_RESOURCE_FLAG_0003_RENDER_TARGET) ||
             heap->is_primary)
            usage |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
         if (d->Flags & D3D12DDI_RESOURCE_FLAG_0022_UNORDERED_ACCESS)
            usage |= VK_IMAGE_USAGE_STORAGE_BIT;
      }

      /* Primaries & row-major textures MUST use VK_IMAGE_TILING_LINEAR so
       * WDDM scanout (DWM / AppleAgxWddm) reads exact linear pitch pixels! */
      bool use_linear = heap->is_primary ||
                        (d->Layout == D3D12DDI_TL_ROW_MAJOR);

      VkImageCreateFlags iflags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
      if (itype == VK_IMAGE_TYPE_2D && layers >= 6)
         iflags |= VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
      if (use_linear)
         iflags = 0;

      VkImageCreateInfo ici = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
         .flags = iflags,
         .imageType = itype,
         .format = res->vk_format,
         .extent = {
            .width = (uint32_t)(d->Width ? d->Width : 1),
            .height = d->Height ? d->Height : 1,
            .depth = depth,
         },
         .mipLevels = d->MipLevels ? d->MipLevels : 1,
         .arrayLayers = layers,
         .samples = (VkSampleCountFlagBits)(d->SampleDesc.Count ?
                                            d->SampleDesc.Count : 1),
         .tiling = use_linear ? VK_IMAGE_TILING_LINEAR : VK_IMAGE_TILING_OPTIMAL,
         .usage = usage,
         .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
         .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
      };

      VkResult vr = dev->vkt->CreateImage(dev->vk_device, &ici, NULL,
                                          &res->vk_image);
      if (vr != VK_SUCCESS && use_linear) {
         /* Fallback to optimal if format doesn't support linear */
         ici.tiling = VK_IMAGE_TILING_OPTIMAL;
         vr = dev->vkt->CreateImage(dev->vk_device, &ici, NULL, &res->vk_image);
      }
      if (vr != VK_SUCCESS) {
         aurora_d3d12_log("CreateImage failed vr=%d fmt=%u %ux%u",
                          (int)vr, (unsigned)d->Format,
                          (unsigned)ici.extent.width,
                          (unsigned)ici.extent.height);
         return E_OUTOFMEMORY;
      }

      VkMemoryRequirements mr;
      dev->vkt->GetImageMemoryRequirements(dev->vk_device, res->vk_image, &mr);
      if (res->heap_offset + mr.size <= heap->size) {
         vr = dev->vkt->BindImageMemory(dev->vk_device, res->vk_image,
                                        heap->vk_mem, res->heap_offset);
         if (vr != VK_SUCCESS) {
            aurora_d3d12_log("BindImageMemory failed vr=%d req=%llu heap=%llu",
                             (int)vr, (unsigned long long)mr.size,
                             (unsigned long long)heap->size);
         }
      } else {
         aurora_d3d12_log("WARNING: image req %llu > heap %llu (off=%llu)",
                          (unsigned long long)mr.size,
                          (unsigned long long)heap->size,
                          (unsigned long long)res->heap_offset);
      }
      res->current_layout = VK_IMAGE_LAYOUT_UNDEFINED;
      res->gpu_va = heap->gpu_va + res->heap_offset;
   }
   return S_OK;
}

/* =========================================================================
 * D3D12 DDI Memory / Heap / Resource Entrypoints
 * ========================================================================= */
static VOID APIENTRY
aurora_d3d12_CheckResourceAllocationInfo(
   D3D12DDI_HDEVICE hDevice,
   CONST D3D12DDIARG_CREATERESOURCE_0003 *pDesc,
   D3D12DDI_RESOURCE_OPTIMIZATION_FLAGS flags,
   UINT32 AlignmentRestriction,
   UINT VisibleNodeMask,
   D3D12DDI_RESOURCE_ALLOCATION_INFO_0022 *pInfo)
{
   (void)hDevice;
   (void)flags;
   (void)VisibleNodeMask;
   if (!pDesc || !pInfo)
      return;

   memset(pInfo, 0, sizeof(*pInfo));
   uint64_t size = 0;
   uint32_t align = 65536u;
   calc_resource_layout(pDesc, &size, &align, NULL, NULL);
   if (AlignmentRestriction > align)
      align = AlignmentRestriction;
   size = align_up_u64(size, align);

   pInfo->ResourceDataSize = size;
   pInfo->ResourceDataAlignment = align;
   pInfo->Layout = (pDesc->ResourceType == D3D12DDI_RT_BUFFER ||
                    pDesc->Layout == D3D12DDI_TL_ROW_MAJOR)
                      ? D3D12DDI_TL_ROW_MAJOR
                      : D3D12DDI_TL_UNDEFINED;
}

static VOID APIENTRY
aurora_d3d12_CheckSubresourceInfo(
   D3D12DDI_HDEVICE hDevice,
   D3D12DDI_HRESOURCE hResource,
   UINT Subresource,
   D3D12DDI_SUBRESOURCE_INFO *pInfo)
{
   (void)hDevice;
   struct aurora_d3d12_resource *res =
      (struct aurora_d3d12_resource *)hResource.pDrvPrivate;
   if (!pInfo)
      return;
   memset(pInfo, 0, sizeof(*pInfo));
   if (!res)
      return;
   pInfo->Offset = (uint64_t)Subresource * res->slice_pitch;
   pInfo->RowStride = res->row_pitch;
   pInfo->DepthStride = res->slice_pitch;
}

static VOID APIENTRY
aurora_d3d12_CheckExistingResourceAllocationInfo(
   D3D12DDI_HDEVICE hDevice,
   D3D12DDI_HRESOURCE hResource,
   D3D12DDI_RESOURCE_ALLOCATION_INFO_0022 *pInfo)
{
   struct aurora_d3d12_resource *res =
      (struct aurora_d3d12_resource *)hResource.pDrvPrivate;
   if (!res || !pInfo)
      return;
   aurora_d3d12_CheckResourceAllocationInfo(hDevice, &res->desc, 0, 65536u, 1,
                                            pInfo);
}

static D3D12DDI_GPU_VIRTUAL_ADDRESS APIENTRY
aurora_d3d12_CheckResourceVirtualAddress(D3D12DDI_HDEVICE hDevice,
                                         D3D12DDI_HRESOURCE hResource)
{
   (void)hDevice;
   struct aurora_d3d12_resource *res =
      (struct aurora_d3d12_resource *)hResource.pDrvPrivate;
   return res ? res->gpu_va : 0;
}

static D3DKMT_HANDLE APIENTRY
aurora_d3d12_CheckResourceAllocationHandle(D3D12DDI_HDEVICE hDevice,
                                           D3D10DDI_HRESOURCE hResource)
{
   (void)hDevice;
   struct aurora_d3d12_resource *res =
      (struct aurora_d3d12_resource *)hResource.pDrvPrivate;
   return res ? res->km_alloc : 0;
}

static D3D12DDI_HEAP_AND_RESOURCE_SIZES APIENTRY
aurora_d3d12_CalcPrivateHeapAndResourceSizes(
   D3D12DDI_HDEVICE hDevice,
   CONST D3D12DDIARG_CREATEHEAP_0001 *pCreateHeap,
   CONST D3D12DDIARG_CREATERESOURCE_0003 *pCreateResource)
{
   (void)hDevice;
   D3D12DDI_HEAP_AND_RESOURCE_SIZES s;
   s.Heap = pCreateHeap ? sizeof(struct aurora_d3d12_heap) : 0;
   s.Resource = pCreateResource ? sizeof(struct aurora_d3d12_resource) : 0;
   return s;
}

static HRESULT APIENTRY
aurora_d3d12_CreateHeapAndResource(
   D3D12DDI_HDEVICE hDevice,
   CONST D3D12DDIARG_CREATEHEAP_0001 *pCreateHeap,
   D3D12DDI_HHEAP hHeap,
   D3D12DDI_HRTRESOURCE hRTResource,
   CONST D3D12DDIARG_CREATERESOURCE_0003 *pCreateResource,
   CONST D3D12DDI_CLEAR_VALUES *pOptimizedClearValue,
   D3D12DDI_HRESOURCE hResource)
{
   (void)pOptimizedClearValue;
   struct aurora_d3d12_device *dev =
      (struct aurora_d3d12_device *)hDevice.pDrvPrivate;
   if (!dev)
      return E_INVALIDARG;

   struct aurora_d3d12_heap *heap =
      (struct aurora_d3d12_heap *)hHeap.pDrvPrivate;
   struct aurora_d3d12_resource *res =
      (struct aurora_d3d12_resource *)hResource.pDrvPrivate;

   /* Case 1: Heap creation (standalone or committed resource). */
   if (pCreateHeap && heap) {
      memset(heap, 0, sizeof(*heap));
      heap->dev = dev;
      heap->desc = *pCreateHeap;
      HRESULT hr = aurora_d3d12_alloc_heap_backing(dev, heap, pCreateHeap,
                                                   pCreateResource,
                                                   hRTResource);
      if (FAILED(hr))
         return hr;
   }

   /* Case 2: Resource creation (committed, placed, or reserved). */
   if (pCreateResource && res) {
      memset(res, 0, sizeof(*res));
      res->dev = dev;
      res->rt_resource = hRTResource;
      res->desc = *pCreateResource;
      calc_resource_layout(pCreateResource, &res->size, NULL,
                           &res->row_pitch, &res->slice_pitch);

      if (heap) {
         res->heap = heap;
         res->km_alloc = heap->km_alloc;
         res->is_primary = heap->is_primary;
         if (!pCreateHeap) {
            /* Placed resource inside an existing heap! */
            res->is_placed = true;
            res->heap_offset = pCreateResource->ReuseBufferGPUVA.BaseAddress.UMD.Offset;
         }
         HRESULT hr = aurora_d3d12_bind_resource_vk(dev, res, heap);
         if (FAILED(hr))
            return hr;
      } else {
         /* Reserved (virtual-only) resource. */
         res->is_reserved = true;
      }

      res_list_add(dev, res);
   }

   return S_OK;
}

static D3D12DDI_HEAP_AND_RESOURCE_SIZES APIENTRY
aurora_d3d12_CalcPrivateOpenedHeapAndResourceSizes(
   D3D12DDI_HDEVICE hDevice,
   CONST D3D12DDIARG_OPENHEAP_0003 *pOpenHeap)
{
   (void)hDevice;
   (void)pOpenHeap;
   D3D12DDI_HEAP_AND_RESOURCE_SIZES s;
   s.Heap = sizeof(struct aurora_d3d12_heap);
   s.Resource = sizeof(struct aurora_d3d12_resource);
   return s;
}

static HRESULT APIENTRY
aurora_d3d12_OpenHeapAndResource(
   D3D12DDI_HDEVICE hDevice,
   CONST D3D12DDIARG_OPENHEAP_0003 *pOpenHeap,
   D3D12DDI_HHEAP hHeap,
   D3D12DDI_HRTRESOURCE hRTResource,
   D3D12DDI_HRESOURCE hResource)
{
   struct aurora_d3d12_device *dev =
      (struct aurora_d3d12_device *)hDevice.pDrvPrivate;
   struct aurora_d3d12_heap *heap =
      (struct aurora_d3d12_heap *)hHeap.pDrvPrivate;
   struct aurora_d3d12_resource *res =
      (struct aurora_d3d12_resource *)hResource.pDrvPrivate;

   if (!dev || !pOpenHeap)
      return E_INVALIDARG;

   D3DKMT_HANDLE km_alloc = 0;
   uint64_t size = 65536u;
   if (pOpenHeap->NumAllocations > 0 && pOpenHeap->pOpenAllocationInfo) {
      km_alloc = pOpenHeap->pOpenAllocationInfo[0].hAllocation;
      if (pOpenHeap->pOpenAllocationInfo[0].PrivateDriverDataSize >=
          sizeof(struct aurora_d3d12_alloc_private)) {
         const struct aurora_d3d12_alloc_private *ap =
            (const struct aurora_d3d12_alloc_private *)
               pOpenHeap->pOpenAllocationInfo[0].pPrivateDriverData;
         if (ap && ap->size >= 4096u)
            size = align_up_u64(ap->size, 65536u);
      }
   }

   if (heap) {
      memset(heap, 0, sizeof(*heap));
      heap->dev = dev;
      heap->km_alloc = km_alloc;
      heap->km_resource = pOpenHeap->hKMResource.handle;
      heap->size = size;
      heap->owns_km_alloc = false;

      if (dev->hk_ready && km_alloc != 0) {
         VkMemoryAllocateFlagsInfo flags_info = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
            .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
         };
         VkImportMemoryWin32HandleInfoKHR imp = {
            .sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_WIN32_HANDLE_INFO_KHR,
            .pNext = &flags_info,
            .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_KMT_BIT,
            .handle = (HANDLE)(uintptr_t)(AGX_D3DKMT_LOCAL_ALLOCATION_TAG |
                                          (uint64_t)km_alloc),
         };
         VkMemoryAllocateInfo mai = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            .pNext = &imp,
            .allocationSize = size,
            .memoryTypeIndex = dev->mem_type_local_import,
         };
         if (dev->vkt->AllocateMemory(dev->vk_device, &mai, NULL,
                                      &heap->vk_mem) == VK_SUCCESS) {
            struct hk_device_memory *hk_mem =
               hk_device_memory_from_handle(heap->vk_mem);
            heap->agx_bo = hk_mem->bo;
            heap->gpu_va = hk_mem->bo->va->addr;
         }
      }
   }

   if (res) {
      memset(res, 0, sizeof(*res));
      res->dev = dev;
      res->heap = heap;
      res->rt_resource = hRTResource;
      res->km_alloc = km_alloc;
      res->size = size;
      res->gpu_va = heap ? heap->gpu_va : 0;
      res_list_add(dev, res);
   }

   return S_OK;
}

static VOID APIENTRY
aurora_d3d12_DestroyHeapAndResource(D3D12DDI_HDEVICE hDevice,
                                    D3D12DDI_HHEAP hHeap,
                                    D3D12DDI_HRESOURCE hResource)
{
   struct aurora_d3d12_device *dev =
      (struct aurora_d3d12_device *)hDevice.pDrvPrivate;
   struct aurora_d3d12_heap *heap =
      (struct aurora_d3d12_heap *)hHeap.pDrvPrivate;
   struct aurora_d3d12_resource *res =
      (struct aurora_d3d12_resource *)hResource.pDrvPrivate;

   if (!dev)
      return;

   if (res) {
      res_list_remove(dev, res);
      if (dev->hk_ready && dev->vkt) {
         if (res->vk_image)
            dev->vkt->DestroyImage(dev->vk_device, res->vk_image, NULL);
         if (res->vk_buffer)
            dev->vkt->DestroyBuffer(dev->vk_device, res->vk_buffer, NULL);
      }
      res->vk_image = VK_NULL_HANDLE;
      res->vk_buffer = VK_NULL_HANDLE;
   }

   if (heap) {
      if (heap->cpu_ptr && heap->km_alloc && dev->kt_callbacks.pfnUnlock2Cb) {
         D3DDDICB_UNLOCK2 u2;
         memset(&u2, 0, sizeof(u2));
         u2.hAllocation = heap->km_alloc;
         dev->kt_callbacks.pfnUnlock2Cb(dev->rt_device.handle, &u2);
         heap->cpu_ptr = NULL;
      }
      if (dev->hk_ready && dev->vkt) {
         if (heap->vk_buffer)
            dev->vkt->DestroyBuffer(dev->vk_device, heap->vk_buffer, NULL);
         if (heap->vk_mem)
            dev->vkt->FreeMemory(dev->vk_device, heap->vk_mem, NULL);
      }
      heap->vk_buffer = VK_NULL_HANDLE;
      heap->vk_mem = VK_NULL_HANDLE;

      if (heap->owns_km_alloc && heap->km_alloc) {
         if (dev->rt_callbacks.pfnDeallocateCb) {
            D3D12DDICB_DEALLOCATE_0022 d12;
            memset(&d12, 0, sizeof(d12));
            d12.hResource = heap->rt_alloc_resource;
            if (!d12.hResource) {
               d12.NumAllocations = 1;
               d12.HandleList = &heap->km_alloc;
            }
            dev->rt_callbacks.pfnDeallocateCb(dev->rt_device, &d12);
         } else if (dev->kt_callbacks.pfnDeallocate2Cb) {
            D3DDDICB_DEALLOCATE2 d2;
            memset(&d2, 0, sizeof(d2));
            d2.hResource = heap->rt_alloc_resource;
            if (!d2.hResource) {
               d2.NumAllocations = 1;
               d2.HandleList = &heap->km_alloc;
            }
            dev->kt_callbacks.pfnDeallocate2Cb(dev->rt_device.handle, &d2);
         }
         heap->km_alloc = 0;
      }
   }
}

static HRESULT APIENTRY
aurora_d3d12_MapHeap(D3D12DDI_HDEVICE hDevice,
                     D3D12DDI_HHEAP hHeap,
                     VOID **ppData)
{
   struct aurora_d3d12_device *dev =
      (struct aurora_d3d12_device *)hDevice.pDrvPrivate;
   struct aurora_d3d12_heap *heap =
      (struct aurora_d3d12_heap *)hHeap.pDrvPrivate;
   if (!dev || !heap || !ppData)
      return E_INVALIDARG;

   if (heap->cpu_ptr) {
      InterlockedIncrement(&heap->map_count);
      *ppData = heap->cpu_ptr;
      return S_OK;
   }

   /* If HK is running standalone (diagnostic fallback), map via VkDeviceMemory */
   if (!dev->hk_using_rt_bridge && heap->vk_mem && dev->vkt) {
      void *ptr = NULL;
      VkResult vr = dev->vkt->MapMemory(dev->vk_device, heap->vk_mem, 0,
                                        heap->size, 0, &ptr);
      if (vr == VK_SUCCESS && ptr) {
         heap->cpu_ptr = ptr;
         InterlockedIncrement(&heap->map_count);
         *ppData = ptr;
         return S_OK;
      }
   }

   if (!dev->kt_callbacks.pfnLock2Cb || !heap->km_alloc)
      return E_FAIL;

   D3DDDICB_LOCK2 l2;
   memset(&l2, 0, sizeof(l2));
   l2.hAllocation = heap->km_alloc;
   HRESULT hr = dev->kt_callbacks.pfnLock2Cb(dev->rt_device.handle, &l2);
   if (FAILED(hr) || !l2.pData) {
      aurora_d3d12_log("MapHeap Lock2Cb failed hr=0x%08x alloc=0x%x",
                       (unsigned)hr, (unsigned)heap->km_alloc);
      return FAILED(hr) ? hr : E_FAIL;
   }

   heap->cpu_ptr = l2.pData;
   InterlockedIncrement(&heap->map_count);
   *ppData = l2.pData;
   return S_OK;
}

static VOID APIENTRY
aurora_d3d12_UnmapHeap(D3D12DDI_HDEVICE hDevice, D3D12DDI_HHEAP hHeap)
{
   struct aurora_d3d12_device *dev =
      (struct aurora_d3d12_device *)hDevice.pDrvPrivate;
   struct aurora_d3d12_heap *heap =
      (struct aurora_d3d12_heap *)hHeap.pDrvPrivate;
   if (!dev || !heap || !heap->cpu_ptr)
      return;

   if (InterlockedDecrement(&heap->map_count) > 0)
      return;

   if (!dev->hk_using_rt_bridge && heap->vk_mem && dev->vkt) {
      dev->vkt->UnmapMemory(dev->vk_device, heap->vk_mem);
      heap->cpu_ptr = NULL;
      return;
   }

   if (dev->kt_callbacks.pfnUnlock2Cb && heap->km_alloc) {
      D3DDDICB_UNLOCK2 u2;
      memset(&u2, 0, sizeof(u2));
      u2.hAllocation = heap->km_alloc;
      dev->kt_callbacks.pfnUnlock2Cb(dev->rt_device.handle, &u2);
   }
   heap->cpu_ptr = NULL;
}

static HRESULT APIENTRY
aurora_d3d12_MakeResident(D3D12DDI_HDEVICE hDevice,
                          D3D12DDIARG_MAKERESIDENT_0001 *pArgs)
{
   struct aurora_d3d12_device *dev =
      (struct aurora_d3d12_device *)hDevice.pDrvPrivate;
   if (!dev || !pArgs)
      return E_INVALIDARG;

   D3DKMT_HANDLE allocs[64];
   UINT n = 0;
   for (UINT i = 0; i < pArgs->NumObjects && n < 64; i++) {
      if (pArgs->pObjects[i].Type == D3D12DDI_HT_HEAP &&
          pArgs->pObjects[i].Handle) {
         struct aurora_d3d12_heap *h =
            (struct aurora_d3d12_heap *)pArgs->pObjects[i].Handle;
         if (h->km_alloc)
            allocs[n++] = h->km_alloc;
      }
   }

   pArgs->WaitMask = 0;
   if (pArgs->pPagingFenceValue && pArgs->NumAdapters > 0)
      pArgs->pPagingFenceValue[0] = 0;

   if (n == 0)
      return S_OK;

   if (dev->rt_callbacks.pfnMakeResidentCb && pArgs->pRTPagingQueue &&
       pArgs->NumAdapters > 0) {
      D3DDDI_MAKERESIDENT mr;
      memset(&mr, 0, sizeof(mr));
      mr.NumAllocations = n;
      mr.AllocationList = allocs;
      mr.Flags = pArgs->Flags;
      HRESULT hr = dev->rt_callbacks.pfnMakeResidentCb(
         dev->rt_device, pArgs->pRTPagingQueue[0], &mr);
      if (hr == E_PENDING) {
         if (pArgs->pPagingFenceValue)
            pArgs->pPagingFenceValue[0] = mr.PagingFenceValue;
         pArgs->WaitMask = 1;
      }
      return hr;
   }
   return S_OK;
}

static HRESULT APIENTRY
aurora_d3d12_Evict(D3D12DDI_HDEVICE hDevice, CONST D3D12DDIARG_EVICT *pArgs)
{
   struct aurora_d3d12_device *dev =
      (struct aurora_d3d12_device *)hDevice.pDrvPrivate;
   if (!dev || !pArgs)
      return E_INVALIDARG;

   D3DKMT_HANDLE allocs[64];
   UINT n = 0;
   for (UINT i = 0; i < pArgs->NumObjects && n < 64; i++) {
      if (pArgs->pObjects[i].Type == D3D12DDI_HT_HEAP &&
          pArgs->pObjects[i].Handle) {
         struct aurora_d3d12_heap *h =
            (struct aurora_d3d12_heap *)pArgs->pObjects[i].Handle;
         if (h->km_alloc)
            allocs[n++] = h->km_alloc;
      }
   }
   if (n == 0 || !dev->rt_callbacks.pfnEvictCb)
      return S_OK;

   D3DDDICB_EVICT ev;
   memset(&ev, 0, sizeof(ev));
   ev.NumAllocations = n;
   ev.AllocationList = allocs;
   ev.Flags = pArgs->Flags;
   return dev->rt_callbacks.pfnEvictCb(dev->rt_device, &ev);
}

static HRESULT APIENTRY
aurora_d3d12_OfferResources(D3D12DDI_HDEVICE hDevice,
                            CONST D3D12DDIARG_OFFERRESOURCES *pArgs)
{
   (void)hDevice;
   (void)pArgs;
   return S_OK;
}

static HRESULT APIENTRY
aurora_d3d12_ReclaimResources(D3D12DDI_HDEVICE hDevice,
                              D3D12DDIARG_RECLAIMRESOURCES_0001 *pArgs)
{
   (void)hDevice;
   if (pArgs && pArgs->pDiscarded) {
      for (UINT i = 0; i < pArgs->NumObjects; i++)
         pArgs->pDiscarded[i] = FALSE;
   }
   if (pArgs) {
      pArgs->WaitMask = 0;
      if (pArgs->pPagingFenceValue && pArgs->NumAdapters > 0)
         pArgs->pPagingFenceValue[0] = 0;
   }
   return S_OK;
}

static VOID APIENTRY
aurora_d3d12_GetDebugAllocationInfo(
   D3D12DDI_HDEVICE hDevice,
   D3D12DDI_HANDLE_AND_TYPE Object,
   UINT *pNumVirtualAddressInfos,
   D3D12DDI_DEBUG_VIRTUAL_ADDRESS_ALLOCATION_INFO_0012 *pVirtualAddressInfos,
   UINT *pNumKMTInfos,
   D3D12DDI_DEBUG_KMT_ALLOCATION_INFO_0014 *pKMTInfos)
{
   (void)hDevice;
   (void)Object;
   (void)pVirtualAddressInfos;
   (void)pKMTInfos;
   if (pNumVirtualAddressInfos) *pNumVirtualAddressInfos = 0;
   if (pNumKMTInfos) *pNumKMTInfos = 0;
}

void
aurora_d3d12_fill_memory_funcs(D3D12DDI_DEVICE_FUNCS_CORE_0025 *f)
{
   f->pfnMapHeap = aurora_d3d12_MapHeap;
   f->pfnUnmapHeap = aurora_d3d12_UnmapHeap;
   f->pfnCalcPrivateHeapAndResourceSizes =
      aurora_d3d12_CalcPrivateHeapAndResourceSizes;
   f->pfnCreateHeapAndResource = aurora_d3d12_CreateHeapAndResource;
   f->pfnDestroyHeapAndResource = aurora_d3d12_DestroyHeapAndResource;
   f->pfnMakeResident = aurora_d3d12_MakeResident;
   f->pfnEvict = aurora_d3d12_Evict;
   f->pfnCalcPrivateOpenedHeapAndResourceSizes =
      aurora_d3d12_CalcPrivateOpenedHeapAndResourceSizes;
   f->pfnOpenHeapAndResource = aurora_d3d12_OpenHeapAndResource;
   f->pfnCheckResourceVirtualAddress = aurora_d3d12_CheckResourceVirtualAddress;
   f->pfnCheckResourceAllocationInfo = aurora_d3d12_CheckResourceAllocationInfo;
   f->pfnCheckSubresourceInfo = aurora_d3d12_CheckSubresourceInfo;
   f->pfnCheckExistingResourceAllocationInfo =
      aurora_d3d12_CheckExistingResourceAllocationInfo;
   f->pfnOfferResources = aurora_d3d12_OfferResources;
   f->pfnReclaimResources = aurora_d3d12_ReclaimResources;
   f->pfnCheckResourceAllocationHandle =
      aurora_d3d12_CheckResourceAllocationHandle;
   f->pfnGetDebugAllocationInfo = aurora_d3d12_GetDebugAllocationInfo;
}
