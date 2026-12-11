/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * D3D12 Heaps, Resources (0003/0030/0075/0088), Residency, Mapping,
 * Exact Honeykrisp Memory Requirements, and Zero-Copy WDDM Allocation Import.
 */

#include "aurora_d3d12.h"

#include <stdlib.h>
#include <string.h>

static uint64_t
align_up_u64(uint64_t v, uint64_t a)
{
   if (a <= 1u)
      return v;
   return (v + a - 1u) & ~(a - 1u);
}

static VkBufferUsageFlags
default_vk_buffer_usage(const struct aurora_d3d12_device *dev)
{
   VkBufferUsageFlags u =
      VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
      VK_BUFFER_USAGE_TRANSFER_DST_BIT |
      VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT |
      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
      VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT |
      VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT |
      VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
      VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
      VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
      VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
   if (dev && dev->vk_caps.ext_transform_feedback) {
      u |= VK_BUFFER_USAGE_TRANSFORM_FEEDBACK_BUFFER_BIT_EXT |
           VK_BUFFER_USAGE_TRANSFORM_FEEDBACK_COUNTER_BUFFER_BIT_EXT;
   }
   if (dev && dev->vk_caps.ext_conditional_rendering)
      u |= VK_BUFFER_USAGE_CONDITIONAL_RENDERING_BIT_EXT;
   if (dev && dev->vk_caps.ext_accel_struct) {
      u |= VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR |
           VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
   }
   if (dev && dev->vk_caps.ext_ray_tracing_pipeline)
      u |= VK_BUFFER_USAGE_SHADER_BINDING_TABLE_BIT_KHR;
   return u;
}

static VkFormat
pick_image_vk_format(const D3D12DDIARG_CREATERESOURCE_0003 *d)
{
   bool is_ds = aurora_d3d12_format_is_depth_stencil(d->Format) ||
                (d->Flags & D3D12DDI_RESOURCE_FLAG_0003_DEPTH_STENCIL);
   if (is_ds) {
      if (d->Format == DXGI_FORMAT_R32_TYPELESS)
         return VK_FORMAT_D32_SFLOAT;
      if (d->Format == DXGI_FORMAT_R16_TYPELESS)
         return VK_FORMAT_D16_UNORM;
      if (d->Format == DXGI_FORMAT_R32G8X24_TYPELESS ||
          d->Format == DXGI_FORMAT_D32_FLOAT_S8X24_UINT ||
          d->Format == DXGI_FORMAT_R24G8_TYPELESS ||
          d->Format == DXGI_FORMAT_D24_UNORM_S8_UINT)
         return VK_FORMAT_D32_SFLOAT_S8_UINT;
   }
   VkFormat f = aurora_d3d12_dxgi_to_vk_format(d->Format);
   return (f != VK_FORMAT_UNDEFINED) ? f : VK_FORMAT_R8G8B8A8_UNORM;
}

static void
build_vk_image_ci(struct aurora_d3d12_device *dev,
                  const D3D12DDIARG_CREATERESOURCE_0003 *d,
                  bool is_primary,
                  uint32_t num_castable,
                  const DXGI_FORMAT *castable,
                  VkImageCreateInfo *out_ci,
                  VkImageFormatListCreateInfo *out_fmt_list,
                  VkFormat *fmt_scratch,
                  uint32_t fmt_scratch_cap)
{
   VkFormat vk_fmt = pick_image_vk_format(d);
   VkImageType itype = VK_IMAGE_TYPE_2D;
   uint32_t depth = 1;
   uint32_t layers = d->DepthOrArraySize ? d->DepthOrArraySize : 1u;
   if (d->ResourceType == D3D12DDI_RT_TEXTURE1D) {
      itype = VK_IMAGE_TYPE_1D;
   } else if (d->ResourceType == D3D12DDI_RT_TEXTURE3D) {
      itype = VK_IMAGE_TYPE_3D;
      depth = layers;
      layers = 1u;
   }

   bool is_ds = aurora_d3d12_format_is_depth_stencil(d->Format) ||
                (d->Flags & D3D12DDI_RESOURCE_FLAG_0003_DEPTH_STENCIL);
   VkImageUsageFlags usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                             VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                             VK_IMAGE_USAGE_SAMPLED_BIT;
   if (is_ds) {
      usage |= VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
   } else {
      if ((d->Flags & D3D12DDI_RESOURCE_FLAG_0003_RENDER_TARGET) || is_primary)
         usage |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
      if (d->Flags & D3D12DDI_RESOURCE_FLAG_0022_UNORDERED_ACCESS)
         usage |= VK_IMAGE_USAGE_STORAGE_BIT;
   }

   bool use_linear = is_primary || (d->Layout == D3D12DDI_TL_ROW_MAJOR);
   uint32_t samples = d->SampleDesc.Count ? d->SampleDesc.Count : 1u;

   VkImageCreateFlags iflags = 0;
   if (!use_linear) {
      iflags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT |
               VK_IMAGE_CREATE_EXTENDED_USAGE_BIT |
               VK_IMAGE_CREATE_ALIAS_BIT;
      if (itype == VK_IMAGE_TYPE_2D && layers >= 6u && samples == 1u)
         iflags |= VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
      if (itype == VK_IMAGE_TYPE_3D) {
         iflags |= VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT;
         if (dev && dev->vk_caps.ext_image_2d_view_of_3d)
            iflags |= VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT;
      }
   }

   memset(out_ci, 0, sizeof(*out_ci));
   out_ci->sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
   out_ci->flags = iflags;
   out_ci->imageType = itype;
   out_ci->format = vk_fmt;
   out_ci->extent.width = (uint32_t)(d->Width ? d->Width : 1u);
   out_ci->extent.height = d->Height ? d->Height : 1u;
   out_ci->extent.depth = depth;
   out_ci->mipLevels = d->MipLevels ? d->MipLevels : 1u;
   out_ci->arrayLayers = layers;
   out_ci->samples = (VkSampleCountFlagBits)samples;
   out_ci->tiling = use_linear ? VK_IMAGE_TILING_LINEAR : VK_IMAGE_TILING_OPTIMAL;
   out_ci->usage = usage;
   out_ci->sharingMode = VK_SHARING_MODE_EXCLUSIVE;
   out_ci->initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

   if (out_fmt_list && fmt_scratch && fmt_scratch_cap > 0 &&
       num_castable > 0 && castable &&
       dev && dev->vk_caps.ext_image_format_list && !use_linear) {
      uint32_t n = 0;
      fmt_scratch[n++] = vk_fmt;
      for (uint32_t i = 0; i < num_castable && n < fmt_scratch_cap; i++) {
         VkFormat cf = aurora_d3d12_dxgi_to_vk_format(castable[i]);
         if (cf == VK_FORMAT_UNDEFINED)
            continue;
         bool dup = false;
         for (uint32_t j = 0; j < n; j++) {
            if (fmt_scratch[j] == cf) { dup = true; break; }
         }
         if (!dup)
            fmt_scratch[n++] = cf;
      }
      if (n > 0) {
         memset(out_fmt_list, 0, sizeof(*out_fmt_list));
         out_fmt_list->sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO;
         out_fmt_list->viewFormatCount = n;
         out_fmt_list->pViewFormats = fmt_scratch;
         out_ci->pNext = out_fmt_list;
      }
   }
}

static bool
query_hk_image_mem_req(struct aurora_d3d12_device *dev,
                       const D3D12DDIARG_CREATERESOURCE_0003 *d,
                       bool is_primary,
                       uint32_t num_castable,
                       const DXGI_FORMAT *castable,
                       VkMemoryRequirements *out_mr)
{
   if (!dev || !dev->hk_ready || !dev->vkt || !d ||
       d->ResourceType == D3D12DDI_RT_BUFFER)
      return false;

   VkImageCreateInfo ici;
   VkImageFormatListCreateInfo flist;
   VkFormat fmts[32];
   build_vk_image_ci(dev, d, is_primary, num_castable, castable,
                     &ici, &flist, fmts, 32);

   VkImage tmp = VK_NULL_HANDLE;
   VkResult vr = dev->vkt->CreateImage(dev->vk_device, &ici, NULL, &tmp);
   if (vr != VK_SUCCESS && ici.tiling == VK_IMAGE_TILING_LINEAR) {
      ici.tiling = VK_IMAGE_TILING_OPTIMAL;
      vr = dev->vkt->CreateImage(dev->vk_device, &ici, NULL, &tmp);
   }
   if (vr != VK_SUCCESS || !tmp)
      return false;

   memset(out_mr, 0, sizeof(*out_mr));
   dev->vkt->GetImageMemoryRequirements(dev->vk_device, tmp, out_mr);
   dev->vkt->DestroyImage(dev->vk_device, tmp, NULL);
   return out_mr->size > 0;
}

static void
calc_resource_layout(struct aurora_d3d12_device *dev,
                     const D3D12DDIARG_CREATERESOURCE_0003 *desc,
                     bool is_primary,
                     uint32_t num_castable,
                     const DXGI_FORMAT *castable,
                     uint64_t *out_size,
                     uint32_t *out_align,
                     uint32_t *out_row_pitch,
                     uint32_t *out_slice_pitch)
{
   uint32_t samples = desc->SampleDesc.Count ? desc->SampleDesc.Count : 1u;
   uint32_t align = (samples > 1u) ? (4u * 1024u * 1024u) : 65536u;
   uint64_t size = 0;
   uint32_t row_pitch = 0;
   uint32_t slice_pitch = 0;

   if (desc->ResourceType == D3D12DDI_RT_BUFFER) {
      align = 65536u;
      size = align_up_u64(desc->Width ? desc->Width : 64u, 65536u);
      row_pitch = (uint32_t)(desc->Width < UINT32_MAX ? desc->Width : UINT32_MAX);
      slice_pitch = row_pitch;
   } else {
      uint32_t block_bytes = aurora_d3d12_format_block_bytes(desc->Format);
      bool compressed = aurora_d3d12_format_is_compressed(desc->Format);
      uint32_t w = (uint32_t)(desc->Width ? desc->Width : 1u);
      uint32_t h = desc->Height ? desc->Height : 1u;
      uint32_t d = desc->DepthOrArraySize ? desc->DepthOrArraySize : 1u;
      uint32_t mips = desc->MipLevels ? desc->MipLevels : 1u;

      if (desc->pRowMajorLayout && desc->pRowMajorLayout->RowPitch > 0) {
         row_pitch = desc->pRowMajorLayout->RowPitch;
         uint32_t rows = compressed ? ((h + 3u) / 4u) : h;
         slice_pitch = desc->pRowMajorLayout->SlicePitch ?
            desc->pRowMajorLayout->SlicePitch : row_pitch * rows;
         size = (uint64_t)slice_pitch * d;
      } else {
         uint64_t total_per_slice = 0;
         for (uint32_t m = 0; m < mips; m++) {
            uint32_t mw = w >> m; if (mw < 1u) mw = 1u;
            uint32_t mh = h >> m; if (mh < 1u) mh = 1u;
            uint32_t md = (desc->ResourceType == D3D12DDI_RT_TEXTURE3D) ?
               (d >> m) : 1u;
            if (md < 1u) md = 1u;

            uint32_t rp, rows;
            if (compressed) {
               uint32_t bw = (mw + 3u) / 4u;
               uint32_t bh = (mh + 3u) / 4u;
               rp = (uint32_t)align_up_u64((uint64_t)bw * block_bytes, 256u);
               rows = bh;
            } else {
               rp = (uint32_t)align_up_u64((uint64_t)mw * block_bytes, 256u);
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
         /* D24S8 maps to 2-plane D32S8 in Honeykrisp; account for stencil plane */
         uint64_t raw = total_per_slice * array_slices * samples;
         if (aurora_d3d12_format_has_stencil(desc->Format))
            raw += (raw / 2u) + 65536u;
         size = align_up_u64(raw + (raw / 4u) + 65536u, align);
      }

      /* Query Honeykrisp's exact hardware VkMemoryRequirements so BindImageMemory
       * NEVER fails due to underestimation (e.g. D24S8->D32S8, AIL tiling, mips). */
      VkMemoryRequirements mr;
      if (query_hk_image_mem_req(dev, desc, is_primary, num_castable, castable, &mr)) {
         uint64_t hk_sz = align_up_u64(mr.size, align);
         if (hk_sz > size || !is_primary)
            size = hk_sz;
         if (mr.alignment > align && mr.alignment <= (4u * 1024u * 1024u) &&
             (mr.alignment & (mr.alignment - 1u)) == 0)
            align = (uint32_t)mr.alignment;
      }

      if (size < align)
         size = align;
      size = align_up_u64(size, align);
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

static void
heap_list_add(struct aurora_d3d12_device *dev, struct aurora_d3d12_heap *heap)
{
   AcquireSRWLockExclusive(&dev->res_lock);
   heap->next = dev->heap_list;
   dev->heap_list = heap;
   ReleaseSRWLockExclusive(&dev->res_lock);
}

static void
heap_list_remove(struct aurora_d3d12_device *dev,
                 struct aurora_d3d12_heap *heap)
{
   AcquireSRWLockExclusive(&dev->res_lock);
   struct aurora_d3d12_heap **pp = &dev->heap_list;
   while (*pp) {
      if (*pp == heap) {
         *pp = heap->next;
         heap->next = NULL;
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
   /* Prefer an exact/tighter match (important for aliased placed buffers in
    * the same heap sharing overlapping or consecutive VA ranges). */
   uint64_t best_span = UINT64_MAX;
   for (struct aurora_d3d12_resource *r = dev->res_list; r; r = r->next) {
      if (r->gpu_va != 0 && gpu_va >= r->gpu_va) {
         uint64_t span = r->is_buffer
            ? (r->desc.Width ? r->desc.Width : r->size)
            : r->size;
         if (span < r->vk_buffer_size)
            span = r->vk_buffer_size;
         if (gpu_va < r->gpu_va + span && span < best_span) {
            found = r;
            best_span = span;
            if (out_offset)
               *out_offset = gpu_va - r->gpu_va;
         }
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
                                uint32_t num_castable,
                                const DXGI_FORMAT *castable,
                                D3D12DDI_HRTRESOURCE hRTResource)
{
   bool want_primary = hdesc && (hdesc->Flags & D3D12DDI_HEAP_FLAG_PRIMARY);
   uint64_t byte_size = hdesc ? hdesc->ByteSize : 0;
   /* Committed resources pass sentinel/0 ByteSize on the implicit heap. */
   if ((byte_size == 0 || byte_size >= (UINT64_C(1) << 40)) && rdesc) {
      calc_resource_layout(dev, rdesc, want_primary, num_castable, castable,
                           &byte_size, NULL, NULL, NULL);
   }
   if (byte_size == 0 || byte_size >= (UINT64_C(1) << 40))
      byte_size = 65536u;
   byte_size = align_up_u64(byte_size, 65536u);
   heap->size = byte_size;

   bool want_shared =
      want_primary ||
      (rdesc && (rdesc->Flags & D3D12DDI_RESOURCE_FLAG_0003_CROSS_ADAPTER)) ||
      (hdesc && (hdesc->Flags & D3D12DDI_HEAP_FLAG_COHERENT_SYSTEMWIDE));
   bool cpu_mappable =
      hdesc && (hdesc->CPUPageProperty == D3D12DDI_CPU_PAGE_PROPERTY_WRITE_COMBINE ||
                hdesc->CPUPageProperty == D3D12DDI_CPU_PAGE_PROPERTY_WRITE_BACK);
   /* Keep CPU-mappable heaps uncached write-combined (NO AURORA_AGXW_ALLOC_WRITEBACK)
    * so ARM64 CPU reads/writes to READBACK & persistently mapped UPLOAD heaps
    * NEVER see stale un-snooped CPU cache lines (CacheCoherent = FALSE). */
   uint32_t kmd_flags = (cpu_mappable && !want_shared)
      ? AURORA_AGXW_ALLOC_VM_PRIVATE
      : AURORA_AGXW_ALLOC_SHAREABLE;
   if (want_primary) {
      heap->is_primary = true;
      bool bgra_primary = rdesc && rdesc->ResourceType == D3D12DDI_RT_TEXTURE2D &&
         (rdesc->Format == DXGI_FORMAT_B8G8R8A8_UNORM ||
          rdesc->Format == DXGI_FORMAT_B8G8R8A8_UNORM_SRGB ||
          rdesc->Format == DXGI_FORMAT_B8G8R8X8_UNORM ||
          rdesc->Format == DXGI_FORMAT_B8G8R8X8_UNORM_SRGB);
      if (bgra_primary) {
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
      uint32_t d3d9_fmt = 21u; /* D3DFMT_A8R8G8B8 */
      if (rdesc->Format == DXGI_FORMAT_R8G8B8A8_UNORM ||
          rdesc->Format == DXGI_FORMAT_R8G8B8A8_UNORM_SRGB)
         d3d9_fmt = 32u;
      else if (rdesc->Format == DXGI_FORMAT_R16G16B16A16_FLOAT)
         d3d9_fmt = 113u;
      else if (rdesc->Format == DXGI_FORMAT_R10G10B10A2_UNORM)
         d3d9_fmt = 31u;
      standard_desc = (AURORA_AGXW_STD_DESC_TAG << 56) |
                      ((uint64_t)(d3d9_fmt & 0xffffu) << 40) |
                      ((uint64_t)(rdesc->Height & AURORA_AGXW_STD_DESC_DIM_MASK) << 20) |
                      (uint64_t)(rdesc->Width & AURORA_AGXW_STD_DESC_DIM_MASK);
   }

   struct aurora_d3d12_alloc_private ap;
   memset(&ap, 0, sizeof(ap));
   ap.version = AURORA_AGXW_ALLOC_VERSION;
   ap.struct_size = sizeof(ap);
   ap.size = byte_size;
   ap.flags = kmd_flags;
   ap.align_log2 = 16u;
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
      if (FAILED(hr) && a12.hResource && !want_primary &&
          hdesc && (hdesc->Flags & D3D12DDI_HEAP_FLAG_COHERENT_SYSTEMWIDE)) {
         /* KMD CreateAllocation currently rejects CrossAdapter resource flags;
          * retry as a standalone shareable allocation so cross-adapter heap
          * validation tests don't trigger device removal. */
         a12.hResource = NULL;
         a12.pPrivateDriverData = NULL;
         a12.PrivateDriverDataSize = 0;
         memset(&ai, 0, sizeof(ai));
         ai.pPrivateDriverData = &ap;
         ai.PrivateDriverDataSize = sizeof(ap);
         hr = dev->rt_callbacks.pfnAllocateCb(dev->rt_device, &a12);
      }
      if (FAILED(hr)) {
         aurora_d3d12_log("p12UM AllocateCb failed hr=0x%08x size=%llu flags=0x%x",
                          (unsigned)hr, (unsigned long long)byte_size, kmd_flags);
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
      if (FAILED(hr))
         return hr;
      heap->km_alloc = ai2.hAllocation;
      heap->km_resource = a.hKMResource;
      heap->rt_alloc_resource = a.hResource;
      heap->owns_km_alloc = true;
   } else {
      return E_FAIL;
   }

   /* Zero-copy import this exact WDDM allocation into Honeykrisp */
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

         VkBufferCreateInfo bci = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .size = byte_size,
            .usage = default_vk_buffer_usage(dev),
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
               /* D3D12 heaps and committed resources start zeroed. A Vulkan
                * allocation can reuse a freed BO with its old contents
                * (test_shader_instructions_dxil read a previous test's
                * output through a 16-bit store), so clear it here. */
               void *zp = NULL;
               if (dev->vkt->MapMemory(dev->vk_device, heap->vk_mem, 0,
                                       VK_WHOLE_SIZE, 0, &zp) == VK_SUCCESS &&
                   zp) {
                  memset(zp, 0, (size_t)byte_size);
                  dev->vkt->UnmapMemory(dev->vk_device, heap->vk_mem);
               }
               VkBufferCreateInfo bci = {
                  .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                  .size = byte_size,
                  .usage = default_vk_buffer_usage(dev),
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
      uint64_t avail = (heap->size > res->heap_offset)
                          ? (heap->size - res->heap_offset) : 0;
      uint64_t req = d->Width ? d->Width : 64u;
      if (avail < req)
         return E_INVALIDARG;
      /* Pad small buffers (e.g. 4B CBV in test_cs_constant_buffer) up to 256B
       * when heap space permits so vec4 UBO loads never read OOB. */
      uint64_t vk_sz = align_up_u64(req, 256u);
      if (vk_sz > avail)
         vk_sz = avail;

      VkBufferCreateInfo bci = {
         .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
         .size = vk_sz,
         .usage = default_vk_buffer_usage(dev),
         .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
      };
      VkResult vr = dev->vkt->CreateBuffer(dev->vk_device, &bci, NULL,
                                           &res->vk_buffer);
      if (vr != VK_SUCCESS)
         return E_OUTOFMEMORY;
      vr = dev->vkt->BindBufferMemory(dev->vk_device, res->vk_buffer,
                                      heap->vk_mem, res->heap_offset);
      if (vr != VK_SUCCESS) {
         dev->vkt->DestroyBuffer(dev->vk_device, res->vk_buffer, NULL);
         res->vk_buffer = VK_NULL_HANDLE;
         return E_OUTOFMEMORY;
      }
      res->vk_buffer_size = vk_sz;
      res->gpu_va = heap->gpu_va + res->heap_offset;
   } else {
      res->is_buffer = false;
      res->vk_format = pick_image_vk_format(d);

      VkImageCreateInfo ici;
      VkImageFormatListCreateInfo flist;
      VkFormat fmts[32];
      build_vk_image_ci(dev, d, heap->is_primary,
                        res->num_castable_formats, res->castable_formats,
                        &ici, &flist, fmts, 32);

      /* A texture in a CPU-visible custom heap is read and written by the
       * runtime's Read/WriteToSubresource through the mapped heap at the
       * layout CheckSubresourceInfo reports, which only a linear image has
       * (test_read_subresource_rt, test_read_write_subresource_2d).
       * Honeykrisp makes linear images only as 2D, one mip, one layer,
       * single-sampled colour; anything else, or a linear image that does
       * not fit the placement, stays optimal as before. */
      const bool cpu_heap =
         heap->desc.CPUPageProperty == D3D12DDI_CPU_PAGE_PROPERTY_WRITE_COMBINE ||
         heap->desc.CPUPageProperty == D3D12DDI_CPU_PAGE_PROPERTY_WRITE_BACK;
      if (cpu_heap && !heap->is_primary &&
          ici.tiling == VK_IMAGE_TILING_OPTIMAL &&
          ici.imageType == VK_IMAGE_TYPE_2D && ici.mipLevels == 1 &&
          ici.arrayLayers == 1 && ici.samples == VK_SAMPLE_COUNT_1_BIT &&
          !(ici.usage & VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT)) {
         VkImageCreateInfo lci = ici;
         lci.tiling = VK_IMAGE_TILING_LINEAR;
         lci.flags &= ~(VkImageCreateFlags)(VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT |
                                            VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT);
         /* CreateImage does not validate: ask whether Honeykrisp supports
          * this format, usage and flags with linear tiling at this size. */
         struct hk_physical_device *hk_pdev =
            hk_physical_device_from_handle(dev->vk_pdev);
         VkPhysicalDeviceImageFormatInfo2 fi = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2,
            .format = lci.format,
            .type = lci.imageType,
            .tiling = VK_IMAGE_TILING_LINEAR,
            .usage = lci.usage,
            .flags = lci.flags,
         };
         VkImageFormatProperties2 fp = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2,
         };
         const bool linear_ok =
            hk_pdev &&
            hk_pdev->vk.dispatch_table.GetPhysicalDeviceImageFormatProperties2(
               dev->vk_pdev, &fi, &fp) == VK_SUCCESS &&
            fp.imageFormatProperties.maxExtent.width >= lci.extent.width &&
            fp.imageFormatProperties.maxExtent.height >= lci.extent.height;
         VkImage li = VK_NULL_HANDLE;
         if (linear_ok &&
             dev->vkt->CreateImage(dev->vk_device, &lci, NULL, &li) == VK_SUCCESS &&
             li) {
            VkMemoryRequirements lmr;
            dev->vkt->GetImageMemoryRequirements(dev->vk_device, li, &lmr);
            if (lmr.alignment && (res->heap_offset % lmr.alignment) == 0 &&
                res->heap_offset + lmr.size <= heap->size) {
               res->vk_image = li;
               res->cpu_linear = true;
            } else {
               dev->vkt->DestroyImage(dev->vk_device, li, NULL);
            }
         }
      }

      VkResult vr = VK_SUCCESS;
      if (!res->vk_image)
         vr = dev->vkt->CreateImage(dev->vk_device, &ici, NULL, &res->vk_image);
      if (vr != VK_SUCCESS && ici.tiling == VK_IMAGE_TILING_LINEAR) {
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
      if (res->heap_offset + mr.size > heap->size) {
         aurora_d3d12_log("CreateImage req %llu + off %llu > heap %llu (placed=%d)",
                          (unsigned long long)mr.size,
                          (unsigned long long)res->heap_offset,
                          (unsigned long long)heap->size,
                          res->is_placed ? 1 : 0);
         dev->vkt->DestroyImage(dev->vk_device, res->vk_image, NULL);
         res->vk_image = VK_NULL_HANDLE;
         return E_INVALIDARG;
      }
      vr = dev->vkt->BindImageMemory(dev->vk_device, res->vk_image,
                                     heap->vk_mem, res->heap_offset);
      if (vr != VK_SUCCESS) {
         aurora_d3d12_log("BindImageMemory failed vr=%d req=%llu heap=%llu",
                          (int)vr, (unsigned long long)mr.size,
                          (unsigned long long)heap->size);
         dev->vkt->DestroyImage(dev->vk_device, res->vk_image, NULL);
         res->vk_image = VK_NULL_HANDLE;
         return E_OUTOFMEMORY;
      }
      res->current_layout = VK_IMAGE_LAYOUT_UNDEFINED;
      res->gpu_va = heap->gpu_va + res->heap_offset;
   }
   return S_OK;
}

/* =========================================================================
 * D3D12 DDI Memory / Heap / Resource Entrypoints (0003 / 0030 / 0075 / 0088)
 * ========================================================================= */
static void
check_res_alloc_common(struct aurora_d3d12_device *dev,
                       const D3D12DDIARG_CREATERESOURCE_0003 *pDesc,
                       uint32_t num_castable,
                       const DXGI_FORMAT *castable,
                       UINT32 AlignmentRestriction,
                       D3D12DDI_RESOURCE_ALLOCATION_INFO_0022 *pInfo)
{
   (void)AlignmentRestriction;
   if (!pDesc || !pInfo)
      return;

   memset(pInfo, 0, sizeof(*pInfo));
   uint64_t size = 0;
   uint32_t align = 65536u;
   calc_resource_layout(dev, pDesc, false, num_castable, castable,
                        &size, &align, NULL, NULL);

   /* NOTE: AlignmentRestriction is an UPPER-bound hint (often UINT32_MAX or 0
    * when unrestricted, or 4096 when probing small-resource alignment). NEVER
    * clamp align UP to AlignmentRestriction! */

   /* An MSAA texture's 4 MiB alignment is our placement policy, not a
    * hardware need. When the app asks for 64 KiB (desc.Alignment ==
    * D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT, which native drivers grant,
    * see test_placed_msaa_alignment_workaround) and Honeykrisp's real image
    * alignment fits, report the requested alignment instead of one the
    * runtime must refuse. */
   if (pDesc->ResourceType != D3D12DDI_RT_BUFFER &&
       pDesc->SampleDesc.Count > 1 &&
       AlignmentRestriction >= 65536u && AlignmentRestriction < align &&
       (AlignmentRestriction & (AlignmentRestriction - 1u)) == 0) {
      VkMemoryRequirements mr;
      if (query_hk_image_mem_req(dev, pDesc, false, num_castable, castable,
                                 &mr) &&
          mr.alignment <= AlignmentRestriction)
         align = AlignmentRestriction;
   }

   /* D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT: the runtime asks with a 4 KiB
    * restriction for a texture whose most-detailed mip fits in 64 KiB.
    * Honeykrisp images need only HK_IMAGE_PLANE_ALIGN_B (128 B), so grant
    * 4 KiB with the image's exact size instead of our padded 64 KiB-aligned
    * estimate (test_suballocate_small_textures_size). Render targets, depth
    * and MSAA keep 64 KiB as on native. */
   if (pDesc->ResourceType != D3D12DDI_RT_BUFFER &&
       AlignmentRestriction == 4096u &&
       pDesc->SampleDesc.Count <= 1 &&
       !(pDesc->Flags & (D3D12DDI_RESOURCE_FLAG_0003_RENDER_TARGET |
                         D3D12DDI_RESOURCE_FLAG_0003_DEPTH_STENCIL)) &&
       pDesc->Layout != D3D12DDI_TL_ROW_MAJOR) {
      const bool bc = aurora_d3d12_format_is_compressed(pDesc->Format);
      const uint64_t bw = bc ? (pDesc->Width + 3u) / 4u : pDesc->Width;
      const uint64_t bh = bc ? (pDesc->Height + 3u) / 4u
                             : (pDesc->Height ? pDesc->Height : 1u);
      const uint64_t bd =
         pDesc->ResourceType == D3D12DDI_RT_TEXTURE3D && pDesc->DepthOrArraySize
            ? pDesc->DepthOrArraySize : 1u;
      const uint64_t top_mip_B =
         bw * bh * bd * aurora_d3d12_format_block_bytes(pDesc->Format);
      VkMemoryRequirements mr;
      if (top_mip_B != 0 && top_mip_B <= 65536u &&
          query_hk_image_mem_req(dev, pDesc, false, num_castable, castable,
                                 &mr) &&
          mr.alignment <= 4096u && mr.size != 0) {
         align = 4096u;
         size = mr.size;
      }
   }
   size = align_up_u64(size, align);

   pInfo->ResourceDataSize = size;
   pInfo->ResourceDataAlignment = align;
   /* D3D12Core aligns additional-data sections using (align - 1) masks;
    * leaving these 0 causes AlignUp overflow to UINT64_MAX -> 0xFFFFFFFFFFFF0000. */
   pInfo->AdditionalDataHeaderAlignment = 1u;
   pInfo->AdditionalDataAlignment = 1u;
   aurora_d3d12_log("CheckResourceAllocationInfo type=%u fmt=%u %llux%ux%u "
                    "mips=%u samples=%u flags=0x%x layout=%u restrict=%u "
                    "-> size=%llu align=%u",
                    (unsigned)pDesc->ResourceType, (unsigned)pDesc->Format,
                    (unsigned long long)pDesc->Width, (unsigned)pDesc->Height,
                    (unsigned)pDesc->DepthOrArraySize,
                    (unsigned)pDesc->MipLevels,
                    (unsigned)pDesc->SampleDesc.Count,
                    (unsigned)pDesc->Flags, (unsigned)pDesc->Layout,
                    (unsigned)AlignmentRestriction,
                    (unsigned long long)size, (unsigned)align);
   pInfo->Layout = (pDesc->ResourceType == D3D12DDI_RT_BUFFER ||
                    pDesc->Layout == D3D12DDI_TL_ROW_MAJOR)
                      ? D3D12DDI_TL_ROW_MAJOR
                      : D3D12DDI_TL_UNDEFINED;
}

static VOID APIENTRY
aurora_d3d12_CheckResourceAllocationInfo_0022(
   D3D12DDI_HDEVICE hDevice,
   CONST D3D12DDIARG_CREATERESOURCE_0003 *pDesc,
   D3D12DDI_RESOURCE_OPTIMIZATION_FLAGS flags,
   UINT32 AlignmentRestriction,
   UINT VisibleNodeMask,
   D3D12DDI_RESOURCE_ALLOCATION_INFO_0022 *pInfo)
{
   (void)flags; (void)VisibleNodeMask;
   check_res_alloc_common((struct aurora_d3d12_device *)hDevice.pDrvPrivate,
                          pDesc, 0, NULL, AlignmentRestriction, pInfo);
}

static VOID APIENTRY
aurora_d3d12_CheckResourceAllocationInfo_0075(
   D3D12DDI_HDEVICE hDevice,
   CONST D3D12DDIARG_CREATERESOURCE_0075 *pDesc,
   D3D12DDI_RESOURCE_OPTIMIZATION_FLAGS flags,
   UINT32 AlignmentRestriction,
   UINT VisibleNodeMask,
   D3D12DDI_RESOURCE_ALLOCATION_INFO_0022 *pInfo)
{
   (void)flags; (void)VisibleNodeMask;
   if (!pDesc) return;
   D3D12DDIARG_CREATERESOURCE_0003 base;
   memcpy(&base, pDesc, sizeof(base));
   check_res_alloc_common((struct aurora_d3d12_device *)hDevice.pDrvPrivate,
                          &base, 0, NULL, AlignmentRestriction, pInfo);
}

static VOID APIENTRY
aurora_d3d12_CheckResourceAllocationInfo_0088(
   D3D12DDI_HDEVICE hDevice,
   CONST D3D12DDIARG_CREATERESOURCE_0088 *pDesc,
   D3D12DDI_RESOURCE_OPTIMIZATION_FLAGS flags,
   UINT32 AlignmentRestriction,
   UINT VisibleNodeMask,
   D3D12DDI_RESOURCE_ALLOCATION_INFO_0022 *pInfo)
{
   (void)flags; (void)VisibleNodeMask;
   if (!pDesc) return;
   D3D12DDIARG_CREATERESOURCE_0003 base;
   memcpy(&base, pDesc, sizeof(base));
   check_res_alloc_common((struct aurora_d3d12_device *)hDevice.pDrvPrivate,
                          &base, pDesc->NumCastableFormats, pDesc->pCastableFormats,
                          AlignmentRestriction, pInfo);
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

   if (res->is_buffer) {
      pInfo->Offset = 0;
      pInfo->RowStride = res->desc.Width;
      pInfo->DepthStride = res->desc.Width;
      return;
   }

   /* Linear image of a CPU-visible custom heap (one subresource): report
    * where Honeykrisp actually put the texels. */
   if (res->cpu_linear && res->vk_image && res->dev && res->dev->hk_ready &&
       res->dev->vkt) {
      VkImageSubresource sr = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0 };
      VkSubresourceLayout lay;
      memset(&lay, 0, sizeof(lay));
      res->dev->vkt->GetImageSubresourceLayout(res->dev->vk_device,
                                               res->vk_image, &sr, &lay);
      if (lay.rowPitch) {
         pInfo->Offset = lay.offset;
         pInfo->RowStride = lay.rowPitch;
         pInfo->DepthStride = lay.depthPitch ? lay.depthPitch : lay.size;
         return;
      }
   }

   uint32_t mips = res->desc.MipLevels ? res->desc.MipLevels : 1u;
   uint32_t arr = (res->desc.ResourceType == D3D12DDI_RT_TEXTURE3D)
                     ? 1u : (res->desc.DepthOrArraySize ? res->desc.DepthOrArraySize : 1u);
   uint32_t mip = Subresource % mips;
   uint32_t slice = (Subresource / mips) % arr;
   uint32_t block_bytes = aurora_d3d12_format_block_bytes(res->desc.Format);
   bool compressed = aurora_d3d12_format_is_compressed(res->desc.Format);
   uint32_t w0 = (uint32_t)(res->desc.Width ? res->desc.Width : 1u);
   uint32_t h0 = res->desc.Height ? res->desc.Height : 1u;
   uint32_t d0 = (res->desc.ResourceType == D3D12DDI_RT_TEXTURE3D)
                    ? (res->desc.DepthOrArraySize ? res->desc.DepthOrArraySize : 1u)
                    : 1u;

   uint64_t offset = 0;
   uint64_t slice_total = 0;
   uint64_t target_rp = 256u, target_sp = 512u;
   for (uint32_t m = 0; m < mips; m++) {
      uint32_t mw = w0 >> m; if (mw < 1u) mw = 1u;
      uint32_t mh = h0 >> m; if (mh < 1u) mh = 1u;
      uint32_t md = (res->desc.ResourceType == D3D12DDI_RT_TEXTURE3D) ? (d0 >> m) : 1u;
      if (md < 1u) md = 1u;
      uint32_t bw = compressed ? ((mw + 3u) / 4u) : mw;
      uint32_t bh = compressed ? ((mh + 3u) / 4u) : mh;
      uint64_t rp = align_up_u64((uint64_t)bw * block_bytes, 256u);
      uint64_t sp = align_up_u64(rp * bh, 512u);
      if (m == mip) {
         offset = slice_total;
         target_rp = rp;
         target_sp = sp;
      }
      slice_total += sp * md;
   }
   pInfo->Offset = (uint64_t)slice * slice_total + offset;
   pInfo->RowStride = target_rp;
   pInfo->DepthStride = target_sp;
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
   check_res_alloc_common((struct aurora_d3d12_device *)hDevice.pDrvPrivate,
                          &res->desc, res->num_castable_formats,
                          res->castable_formats, 0, pInfo);
   if (res->cpu_linear) {
      pInfo->Layout = D3D12DDI_TL_ROW_MAJOR;
   }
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
aurora_d3d12_CalcPrivateHeapAndResourceSizes_0003(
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

static D3D12DDI_HEAP_AND_RESOURCE_SIZES APIENTRY
aurora_d3d12_CalcPrivateHeapAndResourceSizes_0030(
   D3D12DDI_HDEVICE hDevice,
   CONST D3D12DDIARG_CREATEHEAP_0001 *pCreateHeap,
   CONST D3D12DDIARG_CREATERESOURCE_0003 *pCreateResource,
   D3D12DDI_HPROTECTEDRESOURCESESSION_0030 hProtected)
{
   (void)hProtected;
   return aurora_d3d12_CalcPrivateHeapAndResourceSizes_0003(
      hDevice, pCreateHeap, pCreateResource);
}

static D3D12DDI_HEAP_AND_RESOURCE_SIZES APIENTRY
aurora_d3d12_CalcPrivateHeapAndResourceSizes_0075(
   D3D12DDI_HDEVICE hDevice,
   CONST D3D12DDIARG_CREATEHEAP_0001 *pCreateHeap,
   CONST D3D12DDIARG_CREATERESOURCE_0075 *pCreateResource,
   D3D12DDI_HPROTECTEDRESOURCESESSION_0030 hProtected)
{
   (void)hDevice; (void)hProtected;
   D3D12DDI_HEAP_AND_RESOURCE_SIZES s;
   s.Heap = pCreateHeap ? sizeof(struct aurora_d3d12_heap) : 0;
   s.Resource = pCreateResource ? sizeof(struct aurora_d3d12_resource) : 0;
   return s;
}

static D3D12DDI_HEAP_AND_RESOURCE_SIZES APIENTRY
aurora_d3d12_CalcPrivateHeapAndResourceSizes_0088(
   D3D12DDI_HDEVICE hDevice,
   CONST D3D12DDIARG_CREATEHEAP_0001 *pCreateHeap,
   CONST D3D12DDIARG_CREATERESOURCE_0088 *pCreateResource,
   D3D12DDI_HPROTECTEDRESOURCESESSION_0030 hProtected)
{
   (void)hDevice; (void)hProtected;
   D3D12DDI_HEAP_AND_RESOURCE_SIZES s;
   s.Heap = pCreateHeap ? sizeof(struct aurora_d3d12_heap) : 0;
   s.Resource = pCreateResource ? sizeof(struct aurora_d3d12_resource) : 0;
   return s;
}

static HRESULT
create_heap_and_resource_common(
   struct aurora_d3d12_device *dev,
   CONST D3D12DDIARG_CREATEHEAP_0001 *pCreateHeap,
   D3D12DDI_HHEAP hHeap,
   D3D12DDI_HRTRESOURCE hRTResource,
   CONST D3D12DDIARG_CREATERESOURCE_0003 *pCreateResource,
   uint32_t num_castable,
   const DXGI_FORMAT *castable,
   bool is_rt_as,
   D3D12DDI_HRESOURCE hResource)
{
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
      HRESULT hr = aurora_d3d12_alloc_heap_backing(
         dev, heap, pCreateHeap, pCreateResource, num_castable, castable,
         hRTResource);
      if (FAILED(hr))
         return hr;
      heap_list_add(dev, heap);
   }

   /* Case 2: Resource creation (committed, placed, or reserved). */
   if (pCreateResource && res) {
      memset(res, 0, sizeof(*res));
      res->dev = dev;
      res->rt_resource = hRTResource;
      res->desc = *pCreateResource;
      res->is_rt_as = is_rt_as;
      if (num_castable > 0 && castable) {
         res->castable_formats = (DXGI_FORMAT *)malloc(
            num_castable * sizeof(DXGI_FORMAT));
         if (res->castable_formats) {
            memcpy(res->castable_formats, castable,
                   num_castable * sizeof(DXGI_FORMAT));
            res->num_castable_formats = num_castable;
         }
      }
      /* Placed buffers on Windows D3D12Core pass hHeap.pDrvPrivate == NULL
       * and hand the heap's implicit buffer resource (or GPU VA) in
       * ReuseBufferGPUVA.BaseAddress.UMD.{hResource, Offset}. Validate against
       * live device lists before dereferencing. */
      struct aurora_d3d12_heap *res_heap = heap;
      uint64_t res_offset = 0;
      if (!pCreateHeap) {
         void *umd_priv =
            pCreateResource->ReuseBufferGPUVA.BaseAddress.UMD.hResource.pDrvPrivate;
         uint64_t umd_off =
            pCreateResource->ReuseBufferGPUVA.BaseAddress.UMD.Offset;
         res_offset = umd_off;
         if (!res_heap && umd_priv) {
            AcquireSRWLockShared(&dev->res_lock);
            for (struct aurora_d3d12_resource *r = dev->res_list; r; r = r->next) {
               if (r == (struct aurora_d3d12_resource *)umd_priv && r->heap) {
                  res_heap = r->heap;
                  res_offset = r->heap_offset + umd_off;
                  break;
               }
            }
            if (!res_heap) {
               for (struct aurora_d3d12_heap *h = dev->heap_list; h; h = h->next) {
                  if (h == (struct aurora_d3d12_heap *)umd_priv) {
                     res_heap = h;
                     res_offset = umd_off;
                     break;
                  }
               }
            }
            if (!res_heap) {
               uint64_t cand_va = (uint64_t)(uintptr_t)umd_priv;
               for (struct aurora_d3d12_heap *h = dev->heap_list; h; h = h->next) {
                  if (h->gpu_va != 0 && cand_va >= h->gpu_va &&
                      cand_va < h->gpu_va + h->size) {
                     res_heap = h;
                     res_offset = (cand_va - h->gpu_va) + umd_off;
                     break;
                  }
               }
            }
            ReleaseSRWLockShared(&dev->res_lock);
         }
         if (!res_heap && pCreateResource->ResourceType == D3D12DDI_RT_BUFFER) {
            aurora_d3d12_log("CreatePlaced/Reserved buffer without heap: "
                             "hHeap=%p umd_priv=%p umd_off=%llu width=%llu",
                             (void *)heap, umd_priv,
                             (unsigned long long)umd_off,
                             (unsigned long long)pCreateResource->Width);
         }
      }

      calc_resource_layout(dev, pCreateResource,
                           res_heap ? res_heap->is_primary : false,
                           res->num_castable_formats, res->castable_formats,
                           &res->size, NULL, &res->row_pitch, &res->slice_pitch);

      if (res_heap) {
         res->heap = res_heap;
         res->km_alloc = res_heap->km_alloc;
         res->is_primary = res_heap->is_primary;
         if (!pCreateHeap) {
            res->is_placed = true;
            res->heap_offset = res_offset;
         }
         HRESULT hr = aurora_d3d12_bind_resource_vk(dev, res, res_heap);
         if (FAILED(hr)) {
            free(res->castable_formats);
            res->castable_formats = NULL;
            return hr;
         }
      } else {
         res->is_reserved = true;
      }

      res_list_add(dev, res);
   }

   return S_OK;
}

static HRESULT APIENTRY
aurora_d3d12_CreateHeapAndResource_0003(
   D3D12DDI_HDEVICE hDevice,
   CONST D3D12DDIARG_CREATEHEAP_0001 *pCreateHeap,
   D3D12DDI_HHEAP hHeap,
   D3D12DDI_HRTRESOURCE hRTResource,
   CONST D3D12DDIARG_CREATERESOURCE_0003 *pCreateResource,
   CONST D3D12DDI_CLEAR_VALUES *pOptimizedClearValue,
   D3D12DDI_HRESOURCE hResource)
{
   (void)pOptimizedClearValue;
   return create_heap_and_resource_common(
      (struct aurora_d3d12_device *)hDevice.pDrvPrivate,
      pCreateHeap, hHeap, hRTResource, pCreateResource, 0, NULL, false, hResource);
}

static HRESULT APIENTRY
aurora_d3d12_CreateHeapAndResource_0030(
   D3D12DDI_HDEVICE hDevice,
   CONST D3D12DDIARG_CREATEHEAP_0001 *pCreateHeap,
   D3D12DDI_HHEAP hHeap,
   D3D12DDI_HRTRESOURCE hRTResource,
   CONST D3D12DDIARG_CREATERESOURCE_0003 *pCreateResource,
   CONST D3D12DDI_CLEAR_VALUES *pOptimizedClearValue,
   D3D12DDI_HPROTECTEDRESOURCESESSION_0030 hProtected,
   D3D12DDI_HRESOURCE hResource)
{
   (void)pOptimizedClearValue; (void)hProtected;
   return create_heap_and_resource_common(
      (struct aurora_d3d12_device *)hDevice.pDrvPrivate,
      pCreateHeap, hHeap, hRTResource, pCreateResource, 0, NULL, false, hResource);
}

static HRESULT APIENTRY
aurora_d3d12_CreateHeapAndResource_0075(
   D3D12DDI_HDEVICE hDevice,
   CONST D3D12DDIARG_CREATEHEAP_0001 *pCreateHeap,
   D3D12DDI_HHEAP hHeap,
   D3D12DDI_HRTRESOURCE hRTResource,
   CONST D3D12DDIARG_CREATERESOURCE_0075 *pCreateResource,
   CONST D3D12DDI_CLEAR_VALUES *pOptimizedClearValue,
   D3D12DDI_HPROTECTEDRESOURCESESSION_0030 hProtected,
   D3D12DDI_HRESOURCE hResource)
{
   (void)pOptimizedClearValue; (void)hProtected;
   D3D12DDIARG_CREATERESOURCE_0003 base;
   const D3D12DDIARG_CREATERESOURCE_0003 *pbase = NULL;
   if (pCreateResource) {
      memcpy(&base, pCreateResource, sizeof(base));
      pbase = &base;
   }
   return create_heap_and_resource_common(
      (struct aurora_d3d12_device *)hDevice.pDrvPrivate,
      pCreateHeap, hHeap, hRTResource, pbase, 0, NULL, false, hResource);
}

static HRESULT APIENTRY
aurora_d3d12_CreateHeapAndResource_0088(
   D3D12DDI_HDEVICE hDevice,
   CONST D3D12DDIARG_CREATEHEAP_0001 *pCreateHeap,
   D3D12DDI_HHEAP hHeap,
   D3D12DDI_HRTRESOURCE hRTResource,
   CONST D3D12DDIARG_CREATERESOURCE_0088 *pCreateResource,
   CONST D3D12DDI_CLEAR_VALUES *pOptimizedClearValue,
   D3D12DDI_HPROTECTEDRESOURCESESSION_0030 hProtected,
   D3D12DDI_HRESOURCE hResource)
{
   (void)pOptimizedClearValue; (void)hProtected;
   D3D12DDIARG_CREATERESOURCE_0003 base;
   const D3D12DDIARG_CREATERESOURCE_0003 *pbase = NULL;
   uint32_t ncast = 0;
   const DXGI_FORMAT *cast = NULL;
   bool is_rt_as = false;
   if (pCreateResource) {
      memcpy(&base, pCreateResource, sizeof(base));
      pbase = &base;
      ncast = pCreateResource->NumCastableFormats;
      cast = pCreateResource->pCastableFormats;
      is_rt_as = (pCreateResource->Flags &
                  D3D12DDI_RESOURCE_FLAG_0088_RAYTRACING_ACCELERATION_STRUCTURE) != 0;
      if (is_rt_as &&
          (!(pCreateResource->Flags & D3D12DDI_RESOURCE_FLAG_0022_UNORDERED_ACCESS) ||
           pCreateResource->ResourceType != D3D12DDI_RT_BUFFER))
         return E_INVALIDARG;
   }
   return create_heap_and_resource_common(
      (struct aurora_d3d12_device *)hDevice.pDrvPrivate,
      pCreateHeap, hHeap, hRTResource, pbase, ncast, cast, is_rt_as, hResource);
}

static D3D12DDI_HEAP_AND_RESOURCE_SIZES APIENTRY
aurora_d3d12_CalcPrivateOpenedHeapAndResourceSizes_0003(
   D3D12DDI_HDEVICE hDevice,
   CONST D3D12DDIARG_OPENHEAP_0003 *pOpenHeap)
{
   (void)hDevice; (void)pOpenHeap;
   D3D12DDI_HEAP_AND_RESOURCE_SIZES s;
   s.Heap = sizeof(struct aurora_d3d12_heap);
   s.Resource = sizeof(struct aurora_d3d12_resource);
   return s;
}

static D3D12DDI_HEAP_AND_RESOURCE_SIZES APIENTRY
aurora_d3d12_CalcPrivateOpenedHeapAndResourceSizes_0043(
   D3D12DDI_HDEVICE hDevice,
   CONST D3D12DDIARG_OPENHEAP_0003 *pOpenHeap,
   D3D12DDI_HPROTECTEDRESOURCESESSION_0030 hProtected)
{
   (void)hProtected;
   return aurora_d3d12_CalcPrivateOpenedHeapAndResourceSizes_0003(hDevice, pOpenHeap);
}

static HRESULT APIENTRY
aurora_d3d12_OpenHeapAndResource_0003(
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
   uint64_t std_desc = 0;
   if (pOpenHeap->NumAllocations > 0 && pOpenHeap->pOpenAllocationInfo) {
      km_alloc = pOpenHeap->pOpenAllocationInfo[0].hAllocation;
      if (pOpenHeap->pOpenAllocationInfo[0].PrivateDriverDataSize >=
          sizeof(struct aurora_d3d12_alloc_private)) {
         const struct aurora_d3d12_alloc_private *ap =
            (const struct aurora_d3d12_alloc_private *)
               pOpenHeap->pOpenAllocationInfo[0].pPrivateDriverData;
         if (ap && ap->size >= 4096u) {
            size = align_up_u64(ap->size, 65536u);
            std_desc = ap->reserved;
         }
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

            VkBufferCreateInfo bci = {
               .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
               .size = size,
               .usage = default_vk_buffer_usage(dev),
               .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
            };
            if (dev->vkt->CreateBuffer(dev->vk_device, &bci, NULL,
                                       &heap->vk_buffer) == VK_SUCCESS) {
               dev->vkt->BindBufferMemory(dev->vk_device, heap->vk_buffer,
                                          heap->vk_mem, 0);
            }
         }
      }
      heap_list_add(dev, heap);
   }

   if (res) {
      memset(res, 0, sizeof(*res));
      res->dev = dev;
      res->heap = heap;
      res->rt_resource = hRTResource;
      res->km_alloc = km_alloc;
      res->size = size;
      res->gpu_va = heap ? heap->gpu_va : 0;

      /* Reconstruct VkImage or VkBuffer binding for opened shared resource */
      if (heap && heap->vk_mem && dev->hk_ready) {
         if ((std_desc >> 56) == AURORA_AGXW_STD_DESC_TAG) {
            uint32_t w = (uint32_t)(std_desc & AURORA_AGXW_STD_DESC_DIM_MASK);
            uint32_t h = (uint32_t)((std_desc >> 20) & AURORA_AGXW_STD_DESC_DIM_MASK);
            uint32_t d3d9_fmt = (uint32_t)((std_desc >> 40) & 0xffffu);
            res->desc.ResourceType = D3D12DDI_RT_TEXTURE2D;
            res->desc.Width = w ? w : 1u;
            res->desc.Height = h ? h : 1u;
            res->desc.DepthOrArraySize = 1;
            res->desc.MipLevels = 1;
            res->desc.SampleDesc.Count = 1;
            res->desc.Flags = D3D12DDI_RESOURCE_FLAG_0003_RENDER_TARGET;
            res->desc.Format = (d3d9_fmt == 32u) ? DXGI_FORMAT_R8G8B8A8_UNORM
                             : (d3d9_fmt == 113u) ? DXGI_FORMAT_R16G16B16A16_FLOAT
                             : (d3d9_fmt == 31u) ? DXGI_FORMAT_R10G10B10A2_UNORM
                             : DXGI_FORMAT_B8G8R8A8_UNORM;
            aurora_d3d12_bind_resource_vk(dev, res, heap);
         } else {
            res->desc.ResourceType = D3D12DDI_RT_BUFFER;
            res->desc.Width = size;
            res->desc.Height = 1;
            res->desc.DepthOrArraySize = 1;
            res->desc.MipLevels = 1;
            res->desc.SampleDesc.Count = 1;
            aurora_d3d12_bind_resource_vk(dev, res, heap);
         }
      }
      res_list_add(dev, res);
   }

   return S_OK;
}

static HRESULT APIENTRY
aurora_d3d12_OpenHeapAndResource_0043(
   D3D12DDI_HDEVICE hDevice,
   CONST D3D12DDIARG_OPENHEAP_0003 *pOpenHeap,
   D3D12DDI_HHEAP hHeap,
   D3D12DDI_HRTRESOURCE hRTResource,
   D3D12DDI_HPROTECTEDRESOURCESESSION_0030 hProtected,
   D3D12DDI_HRESOURCE hResource)
{
   (void)hProtected;
   return aurora_d3d12_OpenHeapAndResource_0003(
      hDevice, pOpenHeap, hHeap, hRTResource, hResource);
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
      aurora_d3d12_release_accel_structs_for_resource(dev, res);
      if (dev->hk_ready && dev->vkt) {
         if (res->vk_image)
            dev->vkt->DestroyImage(dev->vk_device, res->vk_image, NULL);
         if (res->vk_buffer)
            dev->vkt->DestroyBuffer(dev->vk_device, res->vk_buffer, NULL);
      }
      res->vk_image = VK_NULL_HANDLE;
      res->vk_buffer = VK_NULL_HANDLE;
      free(res->castable_formats);
      res->castable_formats = NULL;
   }

   if (heap) {
      heap_list_remove(dev, heap);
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
   if (!dev || !heap)
      return E_INVALIDARG;

   aurora_d3d12_cpu_dsb();

   if (heap->cpu_ptr) {
      InterlockedIncrement(&heap->map_count);
      if (ppData)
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
         if (ppData)
            *ppData = ptr;
         return S_OK;
      }
   }

   if (dev->kt_callbacks.pfnLock2Cb && heap->km_alloc) {
      D3DDDICB_LOCK2 l2;
      memset(&l2, 0, sizeof(l2));
      l2.hAllocation = heap->km_alloc;
      HRESULT hr = dev->kt_callbacks.pfnLock2Cb(dev->rt_device.handle, &l2);
      if (SUCCEEDED(hr) && l2.pData) {
         heap->cpu_ptr = l2.pData;
         InterlockedIncrement(&heap->map_count);
         if (ppData)
            *ppData = l2.pData;
         return S_OK;
      }
      aurora_d3d12_log("MapHeap Lock2Cb failed hr=0x%08x alloc=0x%x",
                       (unsigned)hr, (unsigned)heap->km_alloc);
   }

   /* Fallback to VkMapMemory if Lock2Cb wasn't available or rejected */
   if (heap->vk_mem && dev->vkt) {
      void *ptr = NULL;
      if (dev->vkt->MapMemory(dev->vk_device, heap->vk_mem, 0, heap->size, 0, &ptr) == VK_SUCCESS &&
          ptr) {
         heap->cpu_ptr = ptr;
         InterlockedIncrement(&heap->map_count);
         if (ppData)
            *ppData = ptr;
         return S_OK;
      }
   }

   return E_FAIL;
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

   aurora_d3d12_cpu_dsb();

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

bool
aurora_d3d12_resource_is_cpu_readable(const struct aurora_d3d12_resource *res)
{
   if (!res || !res->is_buffer || !res->heap)
      return false;
   return res->heap->desc.CPUPageProperty == D3D12DDI_CPU_PAGE_PROPERTY_WRITE_COMBINE ||
          res->heap->desc.CPUPageProperty == D3D12DDI_CPU_PAGE_PROPERTY_WRITE_BACK;
}

bool
aurora_d3d12_resource_is_live(struct aurora_d3d12_device *dev,
                              const struct aurora_d3d12_resource *target)
{
   if (!dev || !target)
      return false;
   bool found = false;
   AcquireSRWLockShared(&dev->res_lock);
   for (struct aurora_d3d12_resource *r = dev->res_list; r; r = r->next) {
      if (r == target) {
         found = true;
         break;
      }
   }
   ReleaseSRWLockShared(&dev->res_lock);
   return found;
}

const uint8_t *
aurora_d3d12_resource_map_cpu(struct aurora_d3d12_device *dev,
                              struct aurora_d3d12_resource *res)
{
   if (!dev || !aurora_d3d12_resource_is_cpu_readable(res))
      return NULL;
   D3D12DDI_HDEVICE hDev = { dev };
   D3D12DDI_HHEAP hHeap = { res->heap };
   void *base = NULL;
   if (FAILED(aurora_d3d12_MapHeap(hDev, hHeap, &base)) || !base)
      return NULL;
   if (res->heap_offset > res->heap->size ||
       res->vk_buffer_size > res->heap->size - res->heap_offset) {
      aurora_d3d12_UnmapHeap(hDev, hHeap);
      return NULL;
   }
   return (const uint8_t *)base + res->heap_offset;
}

void
aurora_d3d12_resource_unmap_cpu(struct aurora_d3d12_device *dev,
                                struct aurora_d3d12_resource *res)
{
   if (!dev || !res || !res->heap)
      return;
   D3D12DDI_HDEVICE hDev = { dev };
   D3D12DDI_HHEAP hHeap = { res->heap };
   aurora_d3d12_UnmapHeap(hDev, hHeap);
}

static HRESULT APIENTRY
aurora_d3d12_MakeResident(D3D12DDI_HDEVICE hDevice,
                          D3D12DDIARG_MAKERESIDENT_0001 *pArgs)
{
   struct aurora_d3d12_device *dev =
      (struct aurora_d3d12_device *)hDevice.pDrvPrivate;
   if (!dev || !pArgs)
      return E_INVALIDARG;

   pArgs->WaitMask = 0;
   if (pArgs->pPagingFenceValue && pArgs->NumAdapters > 0)
      pArgs->pPagingFenceValue[0] = 0;

   if (pArgs->NumObjects == 0 || !pArgs->pObjects)
      return S_OK;

   D3DKMT_HANDLE stack_allocs[64];
   D3DKMT_HANDLE *allocs = stack_allocs;
   if (pArgs->NumObjects > 64u) {
      allocs = (D3DKMT_HANDLE *)malloc(pArgs->NumObjects * sizeof(D3DKMT_HANDLE));
      if (!allocs)
         return E_OUTOFMEMORY;
   }

   UINT n = 0;
   for (UINT i = 0; i < pArgs->NumObjects; i++) {
      if (pArgs->pObjects[i].Type == D3D12DDI_HT_HEAP &&
          pArgs->pObjects[i].Handle) {
         struct aurora_d3d12_heap *h =
            (struct aurora_d3d12_heap *)pArgs->pObjects[i].Handle;
         if (h->km_alloc)
            allocs[n++] = h->km_alloc;
      }
   }

   HRESULT hr = S_OK;
   if (n > 0 && dev->rt_callbacks.pfnMakeResidentCb && pArgs->pRTPagingQueue &&
       pArgs->NumAdapters > 0) {
      D3DDDI_MAKERESIDENT mr;
      memset(&mr, 0, sizeof(mr));
      mr.NumAllocations = n;
      mr.AllocationList = allocs;
      mr.Flags = pArgs->Flags;
      hr = dev->rt_callbacks.pfnMakeResidentCb(
         dev->rt_device, pArgs->pRTPagingQueue[0], &mr);
      if (hr == E_PENDING) {
         if (pArgs->pPagingFenceValue)
            pArgs->pPagingFenceValue[0] = mr.PagingFenceValue;
         pArgs->WaitMask = 1;
      }
   }

   if (allocs != stack_allocs)
      free(allocs);
   return hr;
}

static HRESULT APIENTRY
aurora_d3d12_Evict(D3D12DDI_HDEVICE hDevice, CONST D3D12DDIARG_EVICT *pArgs)
{
   struct aurora_d3d12_device *dev =
      (struct aurora_d3d12_device *)hDevice.pDrvPrivate;
   if (!dev || !pArgs)
      return E_INVALIDARG;

   if (pArgs->NumObjects == 0 || !pArgs->pObjects || !dev->rt_callbacks.pfnEvictCb)
      return S_OK;

   D3DKMT_HANDLE stack_allocs[64];
   D3DKMT_HANDLE *allocs = stack_allocs;
   if (pArgs->NumObjects > 64u) {
      allocs = (D3DKMT_HANDLE *)malloc(pArgs->NumObjects * sizeof(D3DKMT_HANDLE));
      if (!allocs)
         return E_OUTOFMEMORY;
   }

   UINT n = 0;
   for (UINT i = 0; i < pArgs->NumObjects; i++) {
      if (pArgs->pObjects[i].Type == D3D12DDI_HT_HEAP &&
          pArgs->pObjects[i].Handle) {
         struct aurora_d3d12_heap *h =
            (struct aurora_d3d12_heap *)pArgs->pObjects[i].Handle;
         if (h->km_alloc)
            allocs[n++] = h->km_alloc;
      }
   }

   HRESULT hr = S_OK;
   if (n > 0) {
      D3DDDICB_EVICT ev;
      memset(&ev, 0, sizeof(ev));
      ev.NumAllocations = n;
      ev.AllocationList = allocs;
      ev.Flags = pArgs->Flags;
      hr = dev->rt_callbacks.pfnEvictCb(dev->rt_device, &ev);
   }

   if (allocs != stack_allocs)
      free(allocs);
   return hr;
}

static HRESULT APIENTRY
aurora_d3d12_OfferResources(D3D12DDI_HDEVICE hDevice,
                            CONST D3D12DDIARG_OFFERRESOURCES *pArgs)
{
   (void)hDevice; (void)pArgs;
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
   (void)hDevice; (void)Object; (void)pVirtualAddressInfos; (void)pKMTInfos;
   if (pNumVirtualAddressInfos) *pNumVirtualAddressInfos = 0;
   if (pNumKMTInfos) *pNumKMTInfos = 0;
}

#define FILL_MEM_COMMON(f)                                                     \
   do {                                                                        \
      (f)->pfnMapHeap = aurora_d3d12_MapHeap;                                  \
      (f)->pfnUnmapHeap = aurora_d3d12_UnmapHeap;                              \
      (f)->pfnDestroyHeapAndResource = aurora_d3d12_DestroyHeapAndResource;    \
      (f)->pfnMakeResident = aurora_d3d12_MakeResident;                        \
      (f)->pfnEvict = aurora_d3d12_Evict;                                      \
      (f)->pfnCheckResourceVirtualAddress =                                    \
         aurora_d3d12_CheckResourceVirtualAddress;                             \
      (f)->pfnCheckSubresourceInfo = aurora_d3d12_CheckSubresourceInfo;        \
      (f)->pfnCheckExistingResourceAllocationInfo =                            \
         aurora_d3d12_CheckExistingResourceAllocationInfo;                     \
      (f)->pfnOfferResources = aurora_d3d12_OfferResources;                    \
      (f)->pfnReclaimResources = aurora_d3d12_ReclaimResources;                \
      (f)->pfnCheckResourceAllocationHandle =                                  \
         aurora_d3d12_CheckResourceAllocationHandle;                           \
      (f)->pfnGetDebugAllocationInfo = aurora_d3d12_GetDebugAllocationInfo;    \
   } while (0)

void
aurora_d3d12_fill_memory_funcs_0025(D3D12DDI_DEVICE_FUNCS_CORE_0025 *f)
{
   FILL_MEM_COMMON(f);
   f->pfnCalcPrivateHeapAndResourceSizes =
      aurora_d3d12_CalcPrivateHeapAndResourceSizes_0003;
   f->pfnCreateHeapAndResource = aurora_d3d12_CreateHeapAndResource_0003;
   f->pfnCalcPrivateOpenedHeapAndResourceSizes =
      aurora_d3d12_CalcPrivateOpenedHeapAndResourceSizes_0003;
   f->pfnOpenHeapAndResource = aurora_d3d12_OpenHeapAndResource_0003;
   f->pfnCheckResourceAllocationInfo =
      aurora_d3d12_CheckResourceAllocationInfo_0022;
}

void
aurora_d3d12_fill_memory_funcs_0040(D3D12DDI_DEVICE_FUNCS_CORE_0040 *f)
{
   FILL_MEM_COMMON(f);
   f->pfnCalcPrivateHeapAndResourceSizes =
      aurora_d3d12_CalcPrivateHeapAndResourceSizes_0030;
   f->pfnCreateHeapAndResource = aurora_d3d12_CreateHeapAndResource_0030;
   f->pfnCalcPrivateOpenedHeapAndResourceSizes =
      aurora_d3d12_CalcPrivateOpenedHeapAndResourceSizes_0003;
   f->pfnOpenHeapAndResource = aurora_d3d12_OpenHeapAndResource_0003;
   f->pfnCheckResourceAllocationInfo =
      aurora_d3d12_CheckResourceAllocationInfo_0022;
}

void
aurora_d3d12_fill_memory_funcs_0054(D3D12DDI_DEVICE_FUNCS_CORE_0054 *f)
{
   FILL_MEM_COMMON(f);
   f->pfnCalcPrivateHeapAndResourceSizes =
      aurora_d3d12_CalcPrivateHeapAndResourceSizes_0030;
   f->pfnCreateHeapAndResource = aurora_d3d12_CreateHeapAndResource_0030;
   f->pfnCalcPrivateOpenedHeapAndResourceSizes =
      aurora_d3d12_CalcPrivateOpenedHeapAndResourceSizes_0043;
   f->pfnOpenHeapAndResource = aurora_d3d12_OpenHeapAndResource_0043;
   f->pfnCheckResourceAllocationInfo =
      aurora_d3d12_CheckResourceAllocationInfo_0022;
}

void
aurora_d3d12_fill_memory_funcs_0075(D3D12DDI_DEVICE_FUNCS_CORE_0075 *f)
{
   FILL_MEM_COMMON(f);
   f->pfnCalcPrivateHeapAndResourceSizes =
      aurora_d3d12_CalcPrivateHeapAndResourceSizes_0075;
   f->pfnCreateHeapAndResource = aurora_d3d12_CreateHeapAndResource_0075;
   f->pfnCalcPrivateOpenedHeapAndResourceSizes =
      aurora_d3d12_CalcPrivateOpenedHeapAndResourceSizes_0043;
   f->pfnOpenHeapAndResource = aurora_d3d12_OpenHeapAndResource_0043;
   f->pfnCheckResourceAllocationInfo =
      aurora_d3d12_CheckResourceAllocationInfo_0075;
}

void
aurora_d3d12_fill_memory_funcs_0088(D3D12DDI_DEVICE_FUNCS_CORE_0088 *f)
{
   FILL_MEM_COMMON(f);
   f->pfnCalcPrivateHeapAndResourceSizes =
      aurora_d3d12_CalcPrivateHeapAndResourceSizes_0088;
   f->pfnCreateHeapAndResource = aurora_d3d12_CreateHeapAndResource_0088;
   f->pfnCalcPrivateOpenedHeapAndResourceSizes =
      aurora_d3d12_CalcPrivateOpenedHeapAndResourceSizes_0043;
   f->pfnOpenHeapAndResource = aurora_d3d12_OpenHeapAndResource_0043;
   f->pfnCheckResourceAllocationInfo =
      aurora_d3d12_CheckResourceAllocationInfo_0088;
}
