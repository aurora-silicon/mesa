/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * D3D12 Descriptor Heaps and Views (CBV, SRV, UAV, Sampler, RTV, DSV).
 */

#include "aurora_d3d12.h"

#include <stdlib.h>
#include <string.h>

static volatile LONG64 g_gpu_heap_counter = 1;

static VkSamplerAddressMode
conv_address_mode(D3D12DDI_TEXTURE_ADDRESS_MODE m)
{
   switch (m) {
   case D3D12DDI_TEXTURE_ADDRESS_MODE_WRAP: return VK_SAMPLER_ADDRESS_MODE_REPEAT;
   case D3D12DDI_TEXTURE_ADDRESS_MODE_MIRROR: return VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT;
   case D3D12DDI_TEXTURE_ADDRESS_MODE_CLAMP: return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
   case D3D12DDI_TEXTURE_ADDRESS_MODE_BORDER: return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
   case D3D12DDI_TEXTURE_ADDRESS_MODE_MIRRORONCE: return VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE;
   default: return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
   }
}

static VkCompareOp
conv_compare_op(D3D12DDI_COMPARISON_FUNC f)
{
   switch (f) {
   case D3D12DDI_COMPARISON_FUNC_NEVER: return VK_COMPARE_OP_NEVER;
   case D3D12DDI_COMPARISON_FUNC_LESS: return VK_COMPARE_OP_LESS;
   case D3D12DDI_COMPARISON_FUNC_EQUAL: return VK_COMPARE_OP_EQUAL;
   case D3D12DDI_COMPARISON_FUNC_LESS_EQUAL: return VK_COMPARE_OP_LESS_OR_EQUAL;
   case D3D12DDI_COMPARISON_FUNC_GREATER: return VK_COMPARE_OP_GREATER;
   case D3D12DDI_COMPARISON_FUNC_NOT_EQUAL: return VK_COMPARE_OP_NOT_EQUAL;
   case D3D12DDI_COMPARISON_FUNC_GREATER_EQUAL: return VK_COMPARE_OP_GREATER_OR_EQUAL;
   case D3D12DDI_COMPARISON_FUNC_ALWAYS: return VK_COMPARE_OP_ALWAYS;
   default: return VK_COMPARE_OP_ALWAYS;
   }
}

VkSampler
aurora_d3d12_create_vk_sampler(struct aurora_d3d12_device *dev,
                               const D3D12DDI_SAMPLER_DESC *d)
{
   if (!dev || !dev->hk_ready || !d)
      return VK_NULL_HANDLE;

   VkSamplerCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
      .minFilter = (D3D12DDI_DECODE_MIN_FILTER(d->Filter) ==
                    D3D12DDI_FILTER_TYPE_LINEAR)
                      ? VK_FILTER_LINEAR : VK_FILTER_NEAREST,
      .magFilter = (D3D12DDI_DECODE_MAG_FILTER(d->Filter) ==
                    D3D12DDI_FILTER_TYPE_LINEAR)
                      ? VK_FILTER_LINEAR : VK_FILTER_NEAREST,
      .mipmapMode = (D3D12DDI_DECODE_MIP_FILTER(d->Filter) ==
                     D3D12DDI_FILTER_TYPE_LINEAR)
                       ? VK_SAMPLER_MIPMAP_MODE_LINEAR
                       : VK_SAMPLER_MIPMAP_MODE_NEAREST,
      .addressModeU = conv_address_mode(d->AddressU),
      .addressModeV = conv_address_mode(d->AddressV),
      .addressModeW = conv_address_mode(d->AddressW),
      .mipLodBias = d->MipLODBias,
      .anisotropyEnable = D3D12DDI_DECODE_IS_ANISOTROPIC_FILTER(d->Filter) ?
         VK_TRUE : VK_FALSE,
      .maxAnisotropy = d->MaxAnisotropy > 0 ? (float)d->MaxAnisotropy : 1.0f,
      .compareEnable = D3D12DDI_DECODE_IS_COMPARISON_FILTER(d->Filter) ?
         VK_TRUE : VK_FALSE,
      .compareOp = conv_compare_op(d->ComparisonFunc),
      .minLod = d->MinLOD,
      .maxLod = d->MaxLOD,
      .borderColor = (d->BorderColor[0] > 0.5f)
                        ? VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE
                        : (d->BorderColor[3] > 0.5f
                              ? VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK
                              : VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK),
   };

   VkSampler sampler = VK_NULL_HANDLE;
   dev->vkt->CreateSampler(dev->vk_device, &ci, NULL, &sampler);
   return sampler;
}

static void
destroy_descriptor_views(struct aurora_d3d12_device *dev,
                         struct aurora_d3d12_descriptor *slot)
{
   if (!dev || !dev->hk_ready || !dev->vkt || !slot)
      return;
   /* Note: copied descriptors may alias views; keep cleanup in DestroyHeap
    * safe by only destroying when slot owns the view (skip on overwrite for
    * simplicity during M1-M3; views are tiny host structs). */
   (void)slot;
}

static VkComponentSwizzle
conv_swizzle(UINT mapping, UINT shift)
{
   UINT c = (mapping >> shift) & 0x7u;
   switch (c) {
   case 0: return VK_COMPONENT_SWIZZLE_R;
   case 1: return VK_COMPONENT_SWIZZLE_G;
   case 2: return VK_COMPONENT_SWIZZLE_B;
   case 3: return VK_COMPONENT_SWIZZLE_A;
   case 4: return VK_COMPONENT_SWIZZLE_ZERO;
   case 5: return VK_COMPONENT_SWIZZLE_ONE;
   default: return VK_COMPONENT_SWIZZLE_IDENTITY;
   }
}

static VkImageView
create_image_view(struct aurora_d3d12_device *dev,
                  struct aurora_d3d12_resource *res,
                  DXGI_FORMAT fmt,
                  VkImageViewType vtype,
                  uint32_t base_mip, uint32_t mip_count,
                  uint32_t base_layer, uint32_t layer_count,
                  UINT comp_mapping,
                  bool is_depth)
{
   if (!dev || !dev->hk_ready || !res || !res->vk_image)
      return VK_NULL_HANDLE;

   VkFormat vk_fmt = aurora_d3d12_dxgi_to_vk_format(fmt);
   if (vk_fmt == VK_FORMAT_UNDEFINED)
      vk_fmt = res->vk_format;

   VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
   if (is_depth || aurora_d3d12_format_is_depth_stencil(fmt) ||
       aurora_d3d12_format_is_depth_stencil(res->desc.Format))
      aspect = VK_IMAGE_ASPECT_DEPTH_BIT;

   VkImageViewCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = res->vk_image,
      .viewType = vtype,
      .format = vk_fmt,
      .components = {
         .r = conv_swizzle(comp_mapping, 0),
         .g = conv_swizzle(comp_mapping, 3),
         .b = conv_swizzle(comp_mapping, 6),
         .a = conv_swizzle(comp_mapping, 9),
      },
      .subresourceRange = {
         .aspectMask = aspect,
         .baseMipLevel = base_mip,
         .levelCount = (mip_count == UINT32_MAX || mip_count == 0) ?
            VK_REMAINING_MIP_LEVELS : mip_count,
         .baseArrayLayer = base_layer,
         .layerCount = (layer_count == UINT32_MAX || layer_count == 0) ?
            VK_REMAINING_ARRAY_LAYERS : layer_count,
      },
   };

   VkImageView view = VK_NULL_HANDLE;
   dev->vkt->CreateImageView(dev->vk_device, &ci, NULL, &view);
   return view;
}

struct aurora_d3d12_descriptor *
aurora_d3d12_resolve_gpu_desc(struct aurora_d3d12_desc_heap *heap,
                              uint64_t gpu_handle)
{
   if (!heap || !heap->slots || gpu_handle < heap->gpu_base)
      return NULL;
   uint64_t diff = gpu_handle - heap->gpu_base;
   uint64_t idx = diff / AURORA_D3D12_DESCRIPTOR_SIZE;
   if (idx >= heap->num_descriptors)
      return NULL;
   return &heap->slots[idx];
}

/* =========================================================================
 * D3D12 DDI Descriptor Heap & View Entrypoints
 * ========================================================================= */
static SIZE_T APIENTRY
aurora_d3d12_CalcPrivateDescriptorHeapSize(
   D3D12DDI_HDEVICE hDevice,
   CONST D3D12DDIARG_CREATE_DESCRIPTOR_HEAP_0001 *pDesc)
{
   (void)hDevice;
   (void)pDesc;
   return sizeof(struct aurora_d3d12_desc_heap);
}

static HRESULT APIENTRY
aurora_d3d12_CreateDescriptorHeap(
   D3D12DDI_HDEVICE hDevice,
   CONST D3D12DDIARG_CREATE_DESCRIPTOR_HEAP_0001 *pDesc,
   D3D12DDI_HDESCRIPTORHEAP hHeap)
{
   struct aurora_d3d12_device *dev =
      (struct aurora_d3d12_device *)hDevice.pDrvPrivate;
   struct aurora_d3d12_desc_heap *heap =
      (struct aurora_d3d12_desc_heap *)hHeap.pDrvPrivate;
   if (!dev || !pDesc || !heap)
      return E_INVALIDARG;

   memset(heap, 0, sizeof(*heap));
   heap->dev = dev;
   heap->type = pDesc->Type;
   heap->flags = pDesc->Flags;
   heap->num_descriptors = pDesc->NumDescriptors ? pDesc->NumDescriptors : 1u;

   heap->slots = (struct aurora_d3d12_descriptor *)calloc(
      heap->num_descriptors, sizeof(struct aurora_d3d12_descriptor));
   if (!heap->slots)
      return E_OUTOFMEMORY;

   LONG64 id = InterlockedIncrement64(&g_gpu_heap_counter);
   heap->gpu_base = AURORA_D3D12_GPU_DESC_BASE | ((uint64_t)id << 32);
   return S_OK;
}

static VOID APIENTRY
aurora_d3d12_DestroyDescriptorHeap(D3D12DDI_HDEVICE hDevice,
                                   D3D12DDI_HDESCRIPTORHEAP hHeap)
{
   struct aurora_d3d12_device *dev =
      (struct aurora_d3d12_device *)hDevice.pDrvPrivate;
   struct aurora_d3d12_desc_heap *heap =
      (struct aurora_d3d12_desc_heap *)hHeap.pDrvPrivate;
   if (!heap)
      return;
   if (heap->slots) {
      for (uint32_t i = 0; i < heap->num_descriptors; i++)
         destroy_descriptor_views(dev, &heap->slots[i]);
      free(heap->slots);
      heap->slots = NULL;
   }
}

static UINT APIENTRY
aurora_d3d12_GetDescriptorSizeInBytes(D3D12DDI_HDEVICE hDevice,
                                      D3D12DDI_DESCRIPTOR_HEAP_TYPE type)
{
   (void)hDevice;
   aurora_d3d12_log("GetDescriptorSizeInBytes type=%u -> %u",
                    (unsigned)type, AURORA_D3D12_DESCRIPTOR_SIZE);
   return AURORA_D3D12_DESCRIPTOR_SIZE;
}

static D3D12DDI_CPU_DESCRIPTOR_HANDLE APIENTRY
aurora_d3d12_GetCPUDescriptorHandleForHeapStart(
   D3D12DDI_HDEVICE hDevice, D3D12DDI_HDESCRIPTORHEAP hHeap)
{
   (void)hDevice;
   struct aurora_d3d12_desc_heap *heap =
      (struct aurora_d3d12_desc_heap *)hHeap.pDrvPrivate;
   D3D12DDI_CPU_DESCRIPTOR_HANDLE h = { (SIZE_T)(uintptr_t)(heap ? heap->slots : NULL) };
   return h;
}

static D3D12DDI_GPU_DESCRIPTOR_HANDLE APIENTRY
aurora_d3d12_GetGPUDescriptorHandleForHeapStart(
   D3D12DDI_HDEVICE hDevice, D3D12DDI_HDESCRIPTORHEAP hHeap)
{
   (void)hDevice;
   struct aurora_d3d12_desc_heap *heap =
      (struct aurora_d3d12_desc_heap *)hHeap.pDrvPrivate;
   D3D12DDI_GPU_DESCRIPTOR_HANDLE h = { heap ? heap->gpu_base : 0 };
   return h;
}

/* Note: ensure struct aurora_d3d12_descriptor stride matches GetDescriptorSizeInBytes! */
static inline struct aurora_d3d12_descriptor *
cpu_handle_to_slot(D3D12DDI_CPU_DESCRIPTOR_HANDLE h)
{
   return (struct aurora_d3d12_descriptor *)(uintptr_t)h.ptr;
}

static VOID APIENTRY
aurora_d3d12_CreateConstantBufferView(
   D3D12DDI_HDEVICE hDevice,
   CONST D3D12DDI_CONSTANT_BUFFER_VIEW_DESC *pDesc,
   D3D12DDI_CPU_DESCRIPTOR_HANDLE DestDescriptor)
{
   struct aurora_d3d12_device *dev =
      (struct aurora_d3d12_device *)hDevice.pDrvPrivate;
   struct aurora_d3d12_descriptor *slot = cpu_handle_to_slot(DestDescriptor);
   if (!slot)
      return;
   memset(slot, 0, sizeof(*slot));
   slot->kind = AURORA_DESC_CBV;
   if (pDesc) {
      slot->gpu_va = pDesc->BufferLocation;
      slot->byte_size = pDesc->SizeInBytes;
      slot->res = aurora_d3d12_find_resource_by_va(dev, pDesc->BufferLocation,
                                                   &slot->byte_offset);
   }
}

static VOID APIENTRY
aurora_d3d12_CreateShaderResourceView(
   D3D12DDI_HDEVICE hDevice,
   CONST D3D12DDIARG_CREATE_SHADER_RESOURCE_VIEW_0002 *pDesc,
   D3D12DDI_CPU_DESCRIPTOR_HANDLE DestDescriptor)
{
   struct aurora_d3d12_device *dev =
      (struct aurora_d3d12_device *)hDevice.pDrvPrivate;
   struct aurora_d3d12_descriptor *slot = cpu_handle_to_slot(DestDescriptor);
   if (!slot || !pDesc)
      return;

   memset(slot, 0, sizeof(*slot));
   struct aurora_d3d12_resource *res =
      (struct aurora_d3d12_resource *)pDesc->hDrvResource.pDrvPrivate;
   slot->kind = AURORA_DESC_SRV;
   slot->format = (uint32_t)pDesc->Format;
   slot->res = res;
   slot->dimension = (uint32_t)pDesc->ResourceDimension;

   if (!res)
      return;

   if (pDesc->ResourceDimension == D3D12DDI_RD_BUFFER) {
      uint32_t elem_size = pDesc->Buffer.StructureByteStride;
      if (elem_size == 0)
         elem_size = (pDesc->Buffer.Flags & D3D12DDI_BUFFER_SRV_FLAG_RAW)
                        ? 4u
                        : aurora_d3d12_format_bpp(pDesc->Format);
      if (elem_size == 0)
         elem_size = 4u;
      slot->stride = elem_size;
      slot->byte_offset = pDesc->Buffer.FirstElement * elem_size;
      slot->byte_size = (uint64_t)pDesc->Buffer.NumElements * elem_size;
      slot->gpu_va = res->gpu_va + slot->byte_offset;
      slot->is_raw = (pDesc->Buffer.Flags & D3D12DDI_BUFFER_SRV_FLAG_RAW) != 0;

      if (!slot->is_raw && pDesc->Buffer.StructureByteStride == 0 &&
          pDesc->Format != DXGI_FORMAT_UNKNOWN && res->vk_buffer) {
         VkFormat vkf = aurora_d3d12_dxgi_to_vk_format(pDesc->Format);
         if (vkf != VK_FORMAT_UNDEFINED) {
            VkBufferViewCreateInfo bvci = {
               .sType = VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO,
               .buffer = res->vk_buffer,
               .format = vkf,
               .offset = slot->byte_offset,
               .range = slot->byte_size ? slot->byte_size : VK_WHOLE_SIZE,
            };
            dev->vkt->CreateBufferView(dev->vk_device, &bvci, NULL,
                                       &slot->vk_buffer_view);
         }
      }
   } else if (pDesc->ResourceDimension == D3D12DDI_RD_TEXTURE2D) {
      VkImageViewType vt = (pDesc->Tex2D.ArraySize > 1 ||
                            res->desc.DepthOrArraySize > 1)
                              ? VK_IMAGE_VIEW_TYPE_2D_ARRAY
                              : VK_IMAGE_VIEW_TYPE_2D;
      slot->vk_image_view = create_image_view(
         dev, res, pDesc->Format, vt,
         pDesc->Tex2D.MostDetailedMip, pDesc->Tex2D.MipLevels,
         pDesc->Tex2D.FirstArraySlice, pDesc->Tex2D.ArraySize,
         pDesc->Shader4ComponentMapping, false);
   } else if (pDesc->ResourceDimension == D3D12DDI_RD_TEXTURE1D) {
      VkImageViewType vt = (pDesc->Tex1D.ArraySize > 1)
                              ? VK_IMAGE_VIEW_TYPE_1D_ARRAY
                              : VK_IMAGE_VIEW_TYPE_1D;
      slot->vk_image_view = create_image_view(
         dev, res, pDesc->Format, vt,
         pDesc->Tex1D.MostDetailedMip, pDesc->Tex1D.MipLevels,
         pDesc->Tex1D.FirstArraySlice, pDesc->Tex1D.ArraySize,
         pDesc->Shader4ComponentMapping, false);
   } else if (pDesc->ResourceDimension == D3D12DDI_RD_TEXTURE3D) {
      slot->vk_image_view = create_image_view(
         dev, res, pDesc->Format, VK_IMAGE_VIEW_TYPE_3D,
         pDesc->Tex3D.MostDetailedMip, pDesc->Tex3D.MipLevels,
         0, 1, pDesc->Shader4ComponentMapping, false);
   } else if (pDesc->ResourceDimension == D3D12DDI_RD_TEXTURECUBE) {
      VkImageViewType vt = (pDesc->TexCube.NumCubes > 1)
                              ? VK_IMAGE_VIEW_TYPE_CUBE_ARRAY
                              : VK_IMAGE_VIEW_TYPE_CUBE;
      slot->vk_image_view = create_image_view(
         dev, res, pDesc->Format, vt,
         pDesc->TexCube.MostDetailedMip, pDesc->TexCube.MipLevels,
         pDesc->TexCube.First2DArrayFace,
         pDesc->TexCube.NumCubes ? pDesc->TexCube.NumCubes * 6u : 6u,
         pDesc->Shader4ComponentMapping, false);
   }
}

static VOID APIENTRY
aurora_d3d12_CreateUnorderedAccessView(
   D3D12DDI_HDEVICE hDevice,
   CONST D3D12DDIARG_CREATE_UNORDERED_ACCESS_VIEW_0002 *pDesc,
   D3D12DDI_CPU_DESCRIPTOR_HANDLE DestDescriptor)
{
   struct aurora_d3d12_device *dev =
      (struct aurora_d3d12_device *)hDevice.pDrvPrivate;
   struct aurora_d3d12_descriptor *slot = cpu_handle_to_slot(DestDescriptor);
   if (!slot || !pDesc)
      return;

   memset(slot, 0, sizeof(*slot));
   struct aurora_d3d12_resource *res =
      (struct aurora_d3d12_resource *)pDesc->hDrvResource.pDrvPrivate;
   slot->kind = AURORA_DESC_UAV;
   slot->format = (uint32_t)pDesc->Format;
   slot->res = res;
   slot->dimension = (uint32_t)pDesc->ResourceDimension;

   if (!res)
      return;

   if (pDesc->ResourceDimension == D3D12DDI_RD_BUFFER) {
      uint32_t elem_size = pDesc->Buffer.StructureByteStride;
      if (elem_size == 0)
         elem_size = (pDesc->Buffer.Flags & D3D12DDI_BUFFER_UAV_FLAG_RAW)
                        ? 4u
                        : aurora_d3d12_format_bpp(pDesc->Format);
      if (elem_size == 0)
         elem_size = 4u;
      slot->stride = elem_size;
      slot->byte_offset = pDesc->Buffer.FirstElement * elem_size;
      slot->byte_size = (uint64_t)pDesc->Buffer.NumElements * elem_size;
      slot->gpu_va = res->gpu_va + slot->byte_offset;
      slot->is_raw = (pDesc->Buffer.Flags & D3D12DDI_BUFFER_UAV_FLAG_RAW) != 0;

      if (!slot->is_raw && pDesc->Buffer.StructureByteStride == 0 &&
          pDesc->Format != DXGI_FORMAT_UNKNOWN && res->vk_buffer) {
         VkFormat vkf = aurora_d3d12_dxgi_to_vk_format(pDesc->Format);
         if (vkf != VK_FORMAT_UNDEFINED) {
            VkBufferViewCreateInfo bvci = {
               .sType = VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO,
               .buffer = res->vk_buffer,
               .format = vkf,
               .offset = slot->byte_offset,
               .range = slot->byte_size ? slot->byte_size : VK_WHOLE_SIZE,
            };
            dev->vkt->CreateBufferView(dev->vk_device, &bvci, NULL,
                                       &slot->vk_buffer_view);
         }
      }
   } else if (pDesc->ResourceDimension == D3D12DDI_RD_TEXTURE2D) {
      VkImageViewType vt = (pDesc->Tex2D.ArraySize > 1)
                              ? VK_IMAGE_VIEW_TYPE_2D_ARRAY
                              : VK_IMAGE_VIEW_TYPE_2D;
      slot->mip_slice = pDesc->Tex2D.MipSlice;
      slot->first_array_slice = pDesc->Tex2D.FirstArraySlice;
      slot->array_size = pDesc->Tex2D.ArraySize ? pDesc->Tex2D.ArraySize : 1;
      slot->vk_image_view = create_image_view(
         dev, res, pDesc->Format, vt,
         pDesc->Tex2D.MipSlice, 1,
         pDesc->Tex2D.FirstArraySlice, slot->array_size,
         D3D12DDI_DEFAULT_SHADER_4_COMPONENT_MAPPING, false);
   } else if (pDesc->ResourceDimension == D3D12DDI_RD_TEXTURE1D) {
      slot->vk_image_view = create_image_view(
         dev, res, pDesc->Format, VK_IMAGE_VIEW_TYPE_1D,
         pDesc->Tex1D.MipSlice, 1,
         pDesc->Tex1D.FirstArraySlice,
         pDesc->Tex1D.ArraySize ? pDesc->Tex1D.ArraySize : 1,
         D3D12DDI_DEFAULT_SHADER_4_COMPONENT_MAPPING, false);
   } else if (pDesc->ResourceDimension == D3D12DDI_RD_TEXTURE3D) {
      slot->vk_image_view = create_image_view(
         dev, res, pDesc->Format, VK_IMAGE_VIEW_TYPE_3D,
         pDesc->Tex3D.MipSlice, 1, 0, 1,
         D3D12DDI_DEFAULT_SHADER_4_COMPONENT_MAPPING, false);
   }
}

static VOID APIENTRY
aurora_d3d12_CreateSampler(D3D12DDI_HDEVICE hDevice,
                           CONST D3D12DDIARG_CREATE_SAMPLER *pDesc,
                           D3D12DDI_CPU_DESCRIPTOR_HANDLE DestDescriptor)
{
   struct aurora_d3d12_device *dev =
      (struct aurora_d3d12_device *)hDevice.pDrvPrivate;
   struct aurora_d3d12_descriptor *slot = cpu_handle_to_slot(DestDescriptor);
   if (!slot || !pDesc || !pDesc->pSamplerDesc)
      return;
   memset(slot, 0, sizeof(*slot));
   slot->kind = AURORA_DESC_SAMPLER;
   slot->vk_sampler = aurora_d3d12_create_vk_sampler(dev, pDesc->pSamplerDesc);
}

static VOID APIENTRY
aurora_d3d12_CreateRenderTargetView(
   D3D12DDI_HDEVICE hDevice,
   CONST D3D12DDIARG_CREATE_RENDER_TARGET_VIEW_0002 *pDesc,
   D3D12DDI_CPU_DESCRIPTOR_HANDLE DestDescriptor)
{
   struct aurora_d3d12_device *dev =
      (struct aurora_d3d12_device *)hDevice.pDrvPrivate;
   struct aurora_d3d12_descriptor *slot = cpu_handle_to_slot(DestDescriptor);
   if (!slot || !pDesc)
      return;
   memset(slot, 0, sizeof(*slot));
   struct aurora_d3d12_resource *res =
      (struct aurora_d3d12_resource *)pDesc->hDrvResource.pDrvPrivate;
   slot->kind = AURORA_DESC_RTV;
   slot->format = (uint32_t)(pDesc->Format != DXGI_FORMAT_UNKNOWN
                                ? pDesc->Format
                                : (res ? res->desc.Format : DXGI_FORMAT_UNKNOWN));
   slot->res = res;
   slot->dimension = (uint32_t)pDesc->ResourceDimension;

   if (!res)
      return;

   uint32_t mip = 0, first_slice = 0, arr_size = 1;
   if (pDesc->ResourceDimension == D3D12DDI_RD_TEXTURE2D) {
      mip = pDesc->Tex2D.MipSlice;
      first_slice = pDesc->Tex2D.FirstArraySlice;
      arr_size = pDesc->Tex2D.ArraySize ? pDesc->Tex2D.ArraySize : 1;
   } else if (pDesc->ResourceDimension == D3D12DDI_RD_TEXTURE1D) {
      mip = pDesc->Tex1D.MipSlice;
      first_slice = pDesc->Tex1D.FirstArraySlice;
      arr_size = pDesc->Tex1D.ArraySize ? pDesc->Tex1D.ArraySize : 1;
   }
   slot->mip_slice = mip;
   slot->first_array_slice = first_slice;
   slot->array_size = arr_size;
   slot->vk_image_view = create_image_view(
      dev, res, (DXGI_FORMAT)slot->format,
      arr_size > 1 ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D,
      mip, 1, first_slice, arr_size,
      D3D12DDI_DEFAULT_SHADER_4_COMPONENT_MAPPING, false);
}

static VOID APIENTRY
aurora_d3d12_CreateDepthStencilView(
   D3D12DDI_HDEVICE hDevice,
   CONST D3D12DDIARG_CREATE_DEPTH_STENCIL_VIEW *pDesc,
   D3D12DDI_CPU_DESCRIPTOR_HANDLE DestDescriptor)
{
   struct aurora_d3d12_device *dev =
      (struct aurora_d3d12_device *)hDevice.pDrvPrivate;
   struct aurora_d3d12_descriptor *slot = cpu_handle_to_slot(DestDescriptor);
   if (!slot || !pDesc)
      return;
   memset(slot, 0, sizeof(*slot));
   struct aurora_d3d12_resource *res =
      (struct aurora_d3d12_resource *)pDesc->hDrvResource.pDrvPrivate;
   slot->kind = AURORA_DESC_DSV;
   slot->format = (uint32_t)(pDesc->Format != DXGI_FORMAT_UNKNOWN
                                ? pDesc->Format
                                : (res ? res->desc.Format : DXGI_FORMAT_UNKNOWN));
   slot->res = res;
   slot->dimension = (uint32_t)pDesc->ResourceDimension;

   if (!res)
      return;

   uint32_t mip = 0, first_slice = 0, arr_size = 1;
   if (pDesc->ResourceDimension == D3D12DDI_RD_TEXTURE2D) {
      mip = pDesc->Tex2D.MipSlice;
      first_slice = pDesc->Tex2D.FirstArraySlice;
      arr_size = pDesc->Tex2D.ArraySize ? pDesc->Tex2D.ArraySize : 1;
   }
   slot->mip_slice = mip;
   slot->first_array_slice = first_slice;
   slot->array_size = arr_size;
   slot->vk_image_view = create_image_view(
      dev, res, (DXGI_FORMAT)slot->format,
      arr_size > 1 ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D,
      mip, 1, first_slice, arr_size,
      D3D12DDI_DEFAULT_SHADER_4_COMPONENT_MAPPING, true);
}

static VOID APIENTRY
aurora_d3d12_CopyDescriptorsSimple(
   D3D12DDI_HDEVICE hDevice,
   UINT NumDescriptors,
   D3D12DDI_CPU_DESCRIPTOR_HANDLE DestStart,
   D3D12DDI_CPU_DESCRIPTOR_HANDLE SrcStart,
   D3D12DDI_DESCRIPTOR_HEAP_TYPE Type)
{
   (void)hDevice;
   (void)Type;
   if (!NumDescriptors || !DestStart.ptr || !SrcStart.ptr)
      return;
   UINT stride = aurora_d3d12_GetDescriptorSizeInBytes(hDevice, Type);
   memcpy((void *)(uintptr_t)DestStart.ptr, (const void *)(uintptr_t)SrcStart.ptr,
          (size_t)NumDescriptors * stride);
}

static VOID APIENTRY
aurora_d3d12_CopyDescriptors(
   D3D12DDI_HDEVICE hDevice,
   UINT NumDestRanges,
   CONST D3D12DDI_CPU_DESCRIPTOR_HANDLE *pDestStarts,
   CONST UINT *pDestSizes,
   UINT NumSrcRanges,
   CONST D3D12DDI_CPU_DESCRIPTOR_HANDLE *pSrcStarts,
   CONST UINT *pSrcSizes,
   D3D12DDI_DESCRIPTOR_HEAP_TYPE Type)
{
   UINT stride = aurora_d3d12_GetDescriptorSizeInBytes(hDevice, Type);
   UINT di = 0, doff = 0, si = 0, soff = 0;

   while (di < NumDestRanges && si < NumSrcRanges) {
      UINT dlen = pDestSizes ? pDestSizes[di] : 1u;
      UINT slen = pSrcSizes ? pSrcSizes[si] : 1u;
      UINT drem = dlen - doff;
      UINT srem = slen - soff;
      UINT n = drem < srem ? drem : srem;
      if (n > 0) {
         uint8_t *dst = (uint8_t *)(uintptr_t)pDestStarts[di].ptr +
                        (size_t)doff * stride;
         const uint8_t *src = (const uint8_t *)(uintptr_t)pSrcStarts[si].ptr +
                              (size_t)soff * stride;
         memcpy(dst, src, (size_t)n * stride);
         doff += n;
         soff += n;
      }
      if (doff >= dlen) { di++; doff = 0; }
      if (soff >= slen) { si++; soff = 0; }
   }
}

void
aurora_d3d12_fill_descriptor_funcs(D3D12DDI_DEVICE_FUNCS_CORE_0025 *f)
{
   f->pfnCalcPrivateDescriptorHeapSize =
      aurora_d3d12_CalcPrivateDescriptorHeapSize;
   f->pfnCreateDescriptorHeap = aurora_d3d12_CreateDescriptorHeap;
   f->pfnDestroyDescriptorHeap = aurora_d3d12_DestroyDescriptorHeap;
   f->pfnGetDescriptorSizeInBytes = aurora_d3d12_GetDescriptorSizeInBytes;
   f->pfnGetCPUDescriptorHandleForHeapStart =
      aurora_d3d12_GetCPUDescriptorHandleForHeapStart;
   f->pfnGetGPUDescriptorHandleForHeapStart =
      aurora_d3d12_GetGPUDescriptorHandleForHeapStart;
   f->pfnCreateShaderResourceView = aurora_d3d12_CreateShaderResourceView;
   f->pfnCreateConstantBufferView = aurora_d3d12_CreateConstantBufferView;
   f->pfnCreateSampler = aurora_d3d12_CreateSampler;
   f->pfnCreateUnorderedAccessView = aurora_d3d12_CreateUnorderedAccessView;
   f->pfnCreateRenderTargetView = aurora_d3d12_CreateRenderTargetView;
   f->pfnCreateDepthStencilView = aurora_d3d12_CreateDepthStencilView;
   f->pfnCopyDescriptors = aurora_d3d12_CopyDescriptors;
   f->pfnCopyDescriptorsSimple = aurora_d3d12_CopyDescriptorsSimple;
}
