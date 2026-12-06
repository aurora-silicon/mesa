/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * D3D12 Command Allocators and Graphics/Compute/Copy Command Lists translating
 * directly to Honeykrisp Vulkan 1.3 command buffers (dynamic rendering,
 * synchronization2, copies, clears, compute dispatches, draws, and present).
 */

#include "aurora_d3d12.h"

#include <stdlib.h>
#include <string.h>

/* =========================================================================
 * Internal helpers: layout transitions, dynamic rendering, descriptor bind
 * ========================================================================= */
static VkImageLayout
d3d12_state_to_vk_layout(D3D12DDI_RESOURCE_STATES st, bool is_depth)
{
   if (st & D3D12DDI_RESOURCE_STATE_RENDER_TARGET)
      return VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
   if (st & D3D12DDI_RESOURCE_STATE_DEPTH_WRITE)
      return VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
   if (st & D3D12DDI_RESOURCE_STATE_DEPTH_READ)
      return VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
   if (st & D3D12DDI_RESOURCE_STATE_UNORDERED_ACCESS)
      return VK_IMAGE_LAYOUT_GENERAL;
   if (st & D3D12DDI_RESOURCE_STATE_COPY_DEST)
      return VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
   if (st & D3D12DDI_RESOURCE_STATE_COPY_SOURCE)
      return VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
   if (st & (D3D12DDI_RESOURCE_STATE_PIXEL_SHADER_RESOURCE |
             D3D12DDI_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE))
      return is_depth ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL
                      : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
   return VK_IMAGE_LAYOUT_GENERAL;
}

static void
transition_image(struct aurora_d3d12_cmdlist *cmd,
                 struct aurora_d3d12_resource *res,
                 VkImageLayout new_layout)
{
   if (!cmd || !cmd->vk_cmd || !res || !res->vk_image)
      return;
   if (res->current_layout == new_layout &&
       new_layout != VK_IMAGE_LAYOUT_GENERAL)
      return;

   bool is_ds = aurora_d3d12_format_is_depth_stencil(res->desc.Format) ||
                (res->desc.Flags & D3D12DDI_RESOURCE_FLAG_0003_DEPTH_STENCIL);
   VkImageAspectFlags aspect = is_ds ? VK_IMAGE_ASPECT_DEPTH_BIT
                                     : VK_IMAGE_ASPECT_COLOR_BIT;
   if (res->vk_format == VK_FORMAT_D24_UNORM_S8_UINT ||
       res->vk_format == VK_FORMAT_D32_SFLOAT_S8_UINT)
      aspect |= VK_IMAGE_ASPECT_STENCIL_BIT;

   VkImageMemoryBarrier2 imb = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
      .srcAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
      .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
      .oldLayout = res->current_layout,
      .newLayout = new_layout,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = res->vk_image,
      .subresourceRange = {
         .aspectMask = aspect,
         .baseMipLevel = 0,
         .levelCount = VK_REMAINING_MIP_LEVELS,
         .baseArrayLayer = 0,
         .layerCount = VK_REMAINING_ARRAY_LAYERS,
      },
   };
   VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &imb,
   };
   cmd->dev->vkt->CmdPipelineBarrier2(cmd->vk_cmd, &dep);
   res->current_layout = new_layout;
}

static void
end_render_pass_if_active(struct aurora_d3d12_cmdlist *cmd)
{
   if (cmd && cmd->in_render_pass && cmd->vk_cmd) {
      cmd->dev->vkt->CmdEndRendering(cmd->vk_cmd);
      cmd->in_render_pass = false;
   }
}

static void
begin_render_pass_if_needed(struct aurora_d3d12_cmdlist *cmd)
{
   if (!cmd || !cmd->vk_cmd || cmd->in_render_pass)
      return;
   if (cmd->num_rtvs == 0 && !cmd->has_dsv)
      return;

   uint32_t w = 1, h = 1;
   VkRenderingAttachmentInfo colors[AURORA_D3D12_MAX_RTVS];
   memset(colors, 0, sizeof(colors));

   for (uint32_t i = 0; i < cmd->num_rtvs; i++) {
      struct aurora_d3d12_descriptor *d = &cmd->rtvs[i];
      if (d->res && d->res->vk_image) {
         transition_image(cmd, d->res, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
         w = (uint32_t)(d->res->desc.Width ? d->res->desc.Width : 1);
         h = d->res->desc.Height ? d->res->desc.Height : 1;
      }
      colors[i].sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
      colors[i].imageView = d->vk_image_view;
      colors[i].imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
      colors[i].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
      colors[i].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
   }

   VkRenderingAttachmentInfo depth_att;
   memset(&depth_att, 0, sizeof(depth_att));
   if (cmd->has_dsv && cmd->dsv.res && cmd->dsv.vk_image_view) {
      transition_image(cmd, cmd->dsv.res,
                       VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
      if (cmd->num_rtvs == 0) {
         w = (uint32_t)(cmd->dsv.res->desc.Width ? cmd->dsv.res->desc.Width : 1);
         h = cmd->dsv.res->desc.Height ? cmd->dsv.res->desc.Height : 1;
      }
      depth_att.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
      depth_att.imageView = cmd->dsv.vk_image_view;
      depth_att.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
      depth_att.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
      depth_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
   }

   VkRenderingInfo ri = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = { { 0, 0 }, { w, h } },
      .layerCount = 1,
      .colorAttachmentCount = cmd->num_rtvs,
      .pColorAttachments = cmd->num_rtvs ? colors : NULL,
      .pDepthAttachment = (cmd->has_dsv && cmd->dsv.vk_image_view) ?
         &depth_att : NULL,
   };

   cmd->dev->vkt->CmdBeginRendering(cmd->vk_cmd, &ri);
   cmd->in_render_pass = true;
}

static VkPrimitiveTopology
conv_topology(D3D12DDI_PRIMITIVE_TOPOLOGY t)
{
   switch (t) {
   case D3D12DDI_PRIMITIVE_TOPOLOGY_POINTLIST: return VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
   case D3D12DDI_PRIMITIVE_TOPOLOGY_LINELIST: return VK_PRIMITIVE_TOPOLOGY_LINE_LIST;
   case D3D12DDI_PRIMITIVE_TOPOLOGY_LINESTRIP: return VK_PRIMITIVE_TOPOLOGY_LINE_STRIP;
   case D3D12DDI_PRIMITIVE_TOPOLOGY_TRIANGLELIST: return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
   case D3D12DDI_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP: return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
   case D3D12DDI_PRIMITIVE_TOPOLOGY_TRIANGLEFAN: return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN;
   default: return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
   }
}

static void
flush_bindings_and_push_constants(struct aurora_d3d12_cmdlist *cmd,
                                  bool is_compute)
{
   struct aurora_d3d12_device *dev = cmd->dev;
   struct aurora_d3d12_pso *pso = cmd->pso;
   struct aurora_d3d12_rootsig *rs = is_compute ? cmd->cs_rs : cmd->gfx_rs;
   if (!rs && pso) rs = pso->rootsig;
   if (!pso || !pso->vk_pipeline || !pso->vk_layout)
      return;

   struct aurora_d3d12_root_binding *roots =
      is_compute ? cmd->cs_roots : cmd->gfx_roots;

   /* 1. Push root constants if any */
   if (rs && pso->push_constant_bytes > 0) {
      uint32_t pc_buf[AURORA_D3D12_MAX_ROOT_DWORDS];
      memset(pc_buf, 0, sizeof(pc_buf));
      for (uint32_t p = 0; p < rs->num_params && p < AURORA_D3D12_MAX_ROOT_PARAMS; p++) {
         if (rs->params[p].type == D3D12DDI_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS) {
            uint32_t off = rs->params[p].push_offset_dwords;
            uint32_t cnt = rs->params[p].num_32bit_values;
            if (off + cnt <= AURORA_D3D12_MAX_ROOT_DWORDS && cnt <= 16)
               memcpy(&pc_buf[off], roots[p].constants, cnt * 4u);
         }
      }
      dev->vkt->CmdPushConstants(
         cmd->vk_cmd, pso->vk_layout,
         is_compute ? VK_SHADER_STAGE_COMPUTE_BIT : VK_SHADER_STAGE_ALL_GRAPHICS,
         0, pso->push_constant_bytes, pc_buf);
   }

   /* 2. Build & bind descriptor set for all PSO bindings */
   if (pso->num_bindings == 0 || !pso->vk_dsl)
      return;

   VkDescriptorPool pool = (cmd->alloc && cmd->alloc->vk_desc_pool)
                              ? cmd->alloc->vk_desc_pool
                              : dev->fallback_desc_pool;
   if (!pool)
      return;

   VkDescriptorSetAllocateInfo dsai = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = pool,
      .descriptorSetCount = 1,
      .pSetLayouts = &pso->vk_dsl,
   };
   VkDescriptorSet dset = VK_NULL_HANDLE;
   if (dev->vkt->AllocateDescriptorSets(dev->vk_device, &dsai, &dset) !=
       VK_SUCCESS) {
      aurora_d3d12_log("AllocateDescriptorSets failed for PSO=%p", pso);
      return;
   }

   VkWriteDescriptorSet writes[AURORA_D3D12_MAX_PSO_BINDINGS];
   VkDescriptorBufferInfo b_infos[AURORA_D3D12_MAX_PSO_BINDINGS];
   VkDescriptorImageInfo i_infos[AURORA_D3D12_MAX_PSO_BINDINGS];
   VkBufferView bv_infos[AURORA_D3D12_MAX_PSO_BINDINGS];
   uint32_t wcount = 0;

   for (uint32_t i = 0; i < pso->num_bindings; i++) {
      const struct aurora_d3d12_pso_binding *b = &pso->bindings[i];
      VkWriteDescriptorSet *w = &writes[wcount];
      memset(w, 0, sizeof(*w));
      w->sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
      w->dstSet = dset;
      w->dstBinding = b->vk_binding;
      w->descriptorCount = 1;
      w->descriptorType = b->vk_type;

      /* Static sampler */
      if (b->static_sampler_idx >= 0 && rs &&
          (uint32_t)b->static_sampler_idx < rs->num_static_samplers) {
         i_infos[wcount].sampler = rs->static_vk_samplers[b->static_sampler_idx];
         if (!i_infos[wcount].sampler)
            i_infos[wcount].sampler = dev->default_sampler;
         w->pImageInfo = &i_infos[wcount];
         wcount++;
         continue;
      }

      if (b->root_param_idx >= AURORA_D3D12_MAX_ROOT_PARAMS)
         continue;

      const struct aurora_d3d12_root_binding *rb = &roots[b->root_param_idx];

      if (b->table_offset == UINT32_MAX) {
         /* Root CBV / SRV / UAV via raw GPU virtual address */
         uint64_t off = 0;
         struct aurora_d3d12_resource *res =
            aurora_d3d12_find_resource_by_va(dev, rb->gpu_va, &off);
         if (res && res->vk_buffer) {
            b_infos[wcount].buffer = res->vk_buffer;
            b_infos[wcount].offset = off;
            b_infos[wcount].range = VK_WHOLE_SIZE;
            w->pBufferInfo = &b_infos[wcount];
            wcount++;
         }
         continue;
      }

      /* Descriptor Table lookup */
      struct aurora_d3d12_desc_heap *heap =
         (b->vk_type == VK_DESCRIPTOR_TYPE_SAMPLER) ? cmd->sampler_heap
                                                    : cmd->cbv_heap;
      struct aurora_d3d12_descriptor *slot = NULL;
      if (heap) {
         slot = aurora_d3d12_resolve_gpu_desc(
            heap, rb->gpu_va + (uint64_t)b->table_offset *
                                  AURORA_D3D12_DESCRIPTOR_SIZE);
      }

      if (b->vk_type == VK_DESCRIPTOR_TYPE_SAMPLER) {
         i_infos[wcount].sampler =
            (slot && slot->vk_sampler) ? slot->vk_sampler : dev->default_sampler;
         w->pImageInfo = &i_infos[wcount];
         wcount++;
      } else if (b->vk_type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER ||
                 b->vk_type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER) {
         if (slot && slot->res && slot->res->vk_buffer) {
            b_infos[wcount].buffer = slot->res->vk_buffer;
            b_infos[wcount].offset = slot->byte_offset;
            b_infos[wcount].range = slot->byte_size ? slot->byte_size : VK_WHOLE_SIZE;
            w->pBufferInfo = &b_infos[wcount];
            wcount++;
         }
      } else if (b->vk_type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE ||
                 b->vk_type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE) {
         if (slot && slot->vk_image_view) {
            i_infos[wcount].imageView = slot->vk_image_view;
            i_infos[wcount].imageLayout =
               (b->vk_type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE)
                  ? VK_IMAGE_LAYOUT_GENERAL
                  : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            w->pImageInfo = &i_infos[wcount];
            wcount++;
         }
      } else if (b->vk_type == VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER ||
                 b->vk_type == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER) {
         if (slot && slot->vk_buffer_view) {
            bv_infos[wcount] = slot->vk_buffer_view;
            w->pTexelBufferView = &bv_infos[wcount];
            wcount++;
         }
      }
   }

   if (wcount > 0)
      dev->vkt->UpdateDescriptorSets(dev->vk_device, wcount, writes, 0, NULL);

   dev->vkt->CmdBindDescriptorSets(
      cmd->vk_cmd,
      is_compute ? VK_PIPELINE_BIND_POINT_COMPUTE
                 : VK_PIPELINE_BIND_POINT_GRAPHICS,
      pso->vk_layout, 0, 1, &dset, 0, NULL);
}

static void
flush_graphics_state(struct aurora_d3d12_cmdlist *cmd)
{
   struct aurora_d3d12_device *dev = cmd->dev;
   if (!cmd->vk_cmd || !cmd->pso || !cmd->pso->vk_pipeline)
      return;

   begin_render_pass_if_needed(cmd);

   dev->vkt->CmdBindPipeline(cmd->vk_cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                             cmd->pso->vk_pipeline);

   if (cmd->num_viewports > 0) {
      VkViewport vps[AURORA_D3D12_MAX_VIEWPORTS];
      for (uint32_t i = 0; i < cmd->num_viewports; i++) {
         /* Flip Y to match D3D12 top-left origin in Vulkan 1.1+! */
         vps[i].x = cmd->viewports[i].TopLeftX;
         vps[i].y = cmd->viewports[i].TopLeftY + cmd->viewports[i].Height;
         vps[i].width = cmd->viewports[i].Width;
         vps[i].height = -cmd->viewports[i].Height;
         vps[i].minDepth = cmd->viewports[i].MinDepth;
         vps[i].maxDepth = cmd->viewports[i].MaxDepth;
      }
      dev->vkt->CmdSetViewport(cmd->vk_cmd, 0, cmd->num_viewports, vps);
   }

   if (cmd->num_scissors > 0) {
      VkRect2D scs[AURORA_D3D12_MAX_SCISSORS];
      for (uint32_t i = 0; i < cmd->num_scissors; i++) {
         scs[i].offset.x = cmd->scissors[i].left;
         scs[i].offset.y = cmd->scissors[i].top;
         scs[i].extent.width =
            (uint32_t)(cmd->scissors[i].right - cmd->scissors[i].left);
         scs[i].extent.height =
            (uint32_t)(cmd->scissors[i].bottom - cmd->scissors[i].top);
      }
      dev->vkt->CmdSetScissor(cmd->vk_cmd, 0, cmd->num_scissors, scs);
   }

   dev->vkt->CmdSetPrimitiveTopology(cmd->vk_cmd, conv_topology(cmd->topology));
   dev->vkt->CmdSetBlendConstants(cmd->vk_cmd, cmd->blend_factor);
   dev->vkt->CmdSetStencilReference(cmd->vk_cmd, VK_STENCIL_FACE_FRONT_AND_BACK,
                                    cmd->stencil_ref);

   /* Bind vertex buffers with dynamic stride */
   for (uint32_t s = 0; s < AURORA_D3D12_MAX_VBS; s++) {
      if (!(cmd->vb_mask & (1u << s)))
         continue;
      uint64_t off = 0;
      struct aurora_d3d12_resource *res =
         aurora_d3d12_find_resource_by_va(dev, cmd->vbs[s].BufferLocation, &off);
      if (res && res->vk_buffer) {
         VkDeviceSize vk_off = off;
         VkDeviceSize vk_sz = cmd->vbs[s].SizeInBytes;
         VkDeviceSize vk_stride = cmd->vbs[s].StrideInBytes;
         dev->vkt->CmdBindVertexBuffers2(cmd->vk_cmd, s, 1, &res->vk_buffer,
                                         &vk_off, &vk_sz, &vk_stride);
      }
   }

   if (cmd->has_ib) {
      uint64_t off = 0;
      struct aurora_d3d12_resource *res =
         aurora_d3d12_find_resource_by_va(dev, cmd->ib.BufferLocation, &off);
      if (res && res->vk_buffer) {
         VkIndexType it = (cmd->ib.Format == DXGI_FORMAT_R16_UINT)
                             ? VK_INDEX_TYPE_UINT16
                             : VK_INDEX_TYPE_UINT32;
         dev->vkt->CmdBindIndexBuffer(cmd->vk_cmd, res->vk_buffer, off, it);
      }
   }

   flush_bindings_and_push_constants(cmd, false);
}

/* =========================================================================
 * Command Allocator DDI
 * ========================================================================= */
static SIZE_T APIENTRY
aurora_d3d12_CalcPrivateCommandAllocatorSize(
   D3D12DDI_HDEVICE hDevice, CONST D3D12DDIARG_CREATECOMMANDALLOCATOR *pArgs)
{
   (void)hDevice; (void)pArgs;
   return sizeof(struct aurora_d3d12_cmdalloc);
}

static HRESULT APIENTRY
aurora_d3d12_CreateCommandAllocator(
   D3D12DDI_HDEVICE hDevice, CONST D3D12DDIARG_CREATECOMMANDALLOCATOR *pArgs)
{
   struct aurora_d3d12_device *dev =
      (struct aurora_d3d12_device *)hDevice.pDrvPrivate;
   if (!dev || !pArgs)
      return E_INVALIDARG;
   struct aurora_d3d12_cmdalloc *alloc =
      (struct aurora_d3d12_cmdalloc *)pArgs->hDrvCommandAllocator.pDrvPrivate;
   if (!alloc)
      return E_INVALIDARG;

   memset(alloc, 0, sizeof(*alloc));
   alloc->dev = dev;
   alloc->type = pArgs->Type;

   if (dev->hk_ready) {
      VkCommandPoolCreateInfo cpci = {
         .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
         .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
         .queueFamilyIndex = dev->vk_queue_family,
      };
      if (dev->vkt->CreateCommandPool(dev->vk_device, &cpci, NULL,
                                      &alloc->vk_pool) != VK_SUCCESS)
         return E_OUTOFMEMORY;

      VkDescriptorPoolSize psizes[] = {
         { VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1024 },
         { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2048 },
         { VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1024 },
         { VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1024 },
         { VK_DESCRIPTOR_TYPE_SAMPLER, 512 },
         { VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 512 },
         { VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, 512 },
      };
      VkDescriptorPoolCreateInfo dpci = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
         .maxSets = 1024,
         .poolSizeCount = (uint32_t)(sizeof(psizes) / sizeof(psizes[0])),
         .pPoolSizes = psizes,
      };
      dev->vkt->CreateDescriptorPool(dev->vk_device, &dpci, NULL,
                                     &alloc->vk_desc_pool);
   }
   return S_OK;
}

static VOID APIENTRY
aurora_d3d12_DestroyCommandAllocator(D3D12DDI_HDEVICE hDevice,
                                     D3D12DDI_HCOMMANDALLOCATOR hAlloc)
{
   struct aurora_d3d12_device *dev =
      (struct aurora_d3d12_device *)hDevice.pDrvPrivate;
   struct aurora_d3d12_cmdalloc *alloc =
      (struct aurora_d3d12_cmdalloc *)hAlloc.pDrvPrivate;
   if (!dev || !alloc || !dev->hk_ready || !dev->vkt)
      return;
   if (alloc->vk_desc_pool)
      dev->vkt->DestroyDescriptorPool(dev->vk_device, alloc->vk_desc_pool, NULL);
   if (alloc->vk_pool)
      dev->vkt->DestroyCommandPool(dev->vk_device, alloc->vk_pool, NULL);
   alloc->vk_desc_pool = VK_NULL_HANDLE;
   alloc->vk_pool = VK_NULL_HANDLE;
}

static VOID APIENTRY
aurora_d3d12_ResetCommandAllocator(D3D12DDI_HCOMMANDALLOCATOR hAlloc)
{
   struct aurora_d3d12_cmdalloc *alloc =
      (struct aurora_d3d12_cmdalloc *)hAlloc.pDrvPrivate;
   if (!alloc || !alloc->dev || !alloc->dev->hk_ready || !alloc->dev->vkt)
      return;
   if (alloc->vk_pool)
      alloc->dev->vkt->ResetCommandPool(alloc->dev->vk_device, alloc->vk_pool, 0);
   if (alloc->vk_desc_pool)
      alloc->dev->vkt->ResetDescriptorPool(alloc->dev->vk_device,
                                           alloc->vk_desc_pool, 0);
}

/* =========================================================================
 * Command List Lifecycle
 * ========================================================================= */
static void
begin_cmdlist_recording(struct aurora_d3d12_cmdlist *cmd,
                        struct aurora_d3d12_cmdalloc *alloc)
{
   struct aurora_d3d12_device *dev = cmd->dev;
   if (!dev || !dev->hk_ready || !alloc || !alloc->vk_pool)
      return;

   if (cmd->vk_cmd && cmd->alloc != alloc) {
      if (cmd->alloc && cmd->alloc->vk_pool)
         dev->vkt->FreeCommandBuffers(dev->vk_device, cmd->alloc->vk_pool, 1,
                                      &cmd->vk_cmd);
      cmd->vk_cmd = VK_NULL_HANDLE;
   }
   cmd->alloc = alloc;

   if (!cmd->vk_cmd) {
      VkCommandBufferAllocateInfo cbai = {
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
         .commandPool = alloc->vk_pool,
         .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
         .commandBufferCount = 1,
      };
      if (dev->vkt->AllocateCommandBuffers(dev->vk_device, &cbai,
                                           &cmd->vk_cmd) != VK_SUCCESS)
         return;
   }

   VkCommandBufferBeginInfo bi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
   };
   if (dev->vkt->BeginCommandBuffer(cmd->vk_cmd, &bi) == VK_SUCCESS) {
      cmd->recording = true;
      cmd->in_render_pass = false;
      cmd->has_commands = false;
      cmd->num_rtvs = 0;
      cmd->has_dsv = false;
      cmd->vb_mask = 0;
      cmd->has_ib = false;
      cmd->pso = NULL;
      cmd->gfx_rs = NULL;
      cmd->cs_rs = NULL;
      cmd->topology = D3D12DDI_PRIMITIVE_TOPOLOGY_TRIANGLELIST;
      memset(cmd->gfx_roots, 0, sizeof(cmd->gfx_roots));
      memset(cmd->cs_roots, 0, sizeof(cmd->cs_roots));
   }
}

static SIZE_T APIENTRY
aurora_d3d12_CalcPrivateCommandListSize(
   D3D12DDI_HDEVICE hDevice, CONST D3D12DDIARG_CREATE_COMMAND_LIST_0001 *pArgs)
{
   (void)hDevice; (void)pArgs;
   return sizeof(struct aurora_d3d12_cmdlist);
}

static HRESULT APIENTRY
aurora_d3d12_CreateCommandList(
   D3D12DDI_HDEVICE hDevice, CONST D3D12DDIARG_CREATE_COMMAND_LIST_0001 *pArgs)
{
   struct aurora_d3d12_device *dev =
      (struct aurora_d3d12_device *)hDevice.pDrvPrivate;
   if (!dev || !pArgs)
      return E_INVALIDARG;
   struct aurora_d3d12_cmdlist *cmd =
      (struct aurora_d3d12_cmdlist *)pArgs->hDrvCommandList.pDrvPrivate;
   struct aurora_d3d12_cmdalloc *alloc =
      (struct aurora_d3d12_cmdalloc *)pArgs->hDrvCommandAllocator.pDrvPrivate;
   if (!cmd)
      return E_INVALIDARG;

   memset(cmd, 0, sizeof(*cmd));
   cmd->dev = dev;
   cmd->rt_cmdlist = pArgs->hRTCommandList;
   cmd->type = pArgs->Type;

   /* Bind the runtime DDI dispatch table so D3D12Core routes command list calls
    * directly into our COMMAND_LIST_3D table instead of NULL! */
   if (dev->rt_callbacks.pfnSetCommandListDDITableCb && dev->adapter) {
      UINT idx = (pArgs->Type == D3D12DDI_COMMAND_LIST_TYPE_BUNDLE) ? 1u : 0u;
      D3D12DDI_HRTTABLE tbl = dev->adapter->cmdlist_rt_table[idx];
      if (!tbl.handle)
         tbl = dev->adapter->cmdlist_rt_table[0];
      dev->rt_callbacks.pfnSetCommandListDDITableCb(pArgs->hRTCommandList, tbl);
   }

   if (alloc)
      begin_cmdlist_recording(cmd, alloc);
   return S_OK;
}

static VOID APIENTRY
aurora_d3d12_DestroyCommandList(D3D12DDI_HDEVICE hDevice,
                                D3D12DDI_HCOMMANDLIST hCmd)
{
   struct aurora_d3d12_device *dev =
      (struct aurora_d3d12_device *)hDevice.pDrvPrivate;
   struct aurora_d3d12_cmdlist *cmd =
      (struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate;
   if (!dev || !cmd)
      return;
   if (cmd->vk_cmd && cmd->alloc && cmd->alloc->vk_pool &&
       dev->hk_ready && dev->vkt) {
      dev->vkt->FreeCommandBuffers(dev->vk_device, cmd->alloc->vk_pool, 1,
                                   &cmd->vk_cmd);
   }
   cmd->vk_cmd = VK_NULL_HANDLE;
}

static VOID APIENTRY
aurora_d3d12_CloseCommandList(D3D12DDI_HCOMMANDLIST hCmd)
{
   struct aurora_d3d12_cmdlist *cmd =
      (struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate;
   if (!cmd || !cmd->recording || !cmd->vk_cmd)
      return;
   end_render_pass_if_active(cmd);
   cmd->dev->vkt->EndCommandBuffer(cmd->vk_cmd);
   cmd->recording = false;
}

static VOID APIENTRY
aurora_d3d12_ResetCommandList(D3D12DDI_HCOMMANDLIST hCmd,
                              CONST D3D12DDIARG_RESETCOMMANDLIST *pArgs)
{
   struct aurora_d3d12_cmdlist *cmd =
      (struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate;
   if (!cmd || !pArgs)
      return;
   struct aurora_d3d12_cmdalloc *alloc =
      (struct aurora_d3d12_cmdalloc *)pArgs->hDrvCommandAllocator.pDrvPrivate;
   begin_cmdlist_recording(cmd, alloc);
}

/* =========================================================================
 * Copy, Clear, Barrier, Draw, Dispatch, Present Command List Methods
 * ========================================================================= */
static VOID APIENTRY
aurora_d3d12_CopyBufferRegion(D3D12DDI_HCOMMANDLIST hCmd,
                              D3D12DDIARG_BUFFER_PLACEMENT Dst,
                              D3D12DDIARG_BUFFER_PLACEMENT Src,
                              UINT64 SrcBytes)
{
   struct aurora_d3d12_cmdlist *cmd =
      (struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate;
   if (!cmd || !cmd->vk_cmd || SrcBytes == 0)
      return;
   struct aurora_d3d12_resource *dst_res =
      (struct aurora_d3d12_resource *)Dst.BaseAddress.UMD.hResource.pDrvPrivate;
   struct aurora_d3d12_resource *src_res =
      (struct aurora_d3d12_resource *)Src.BaseAddress.UMD.hResource.pDrvPrivate;
   if (!dst_res || !src_res || !dst_res->vk_buffer || !src_res->vk_buffer)
      return;

   end_render_pass_if_active(cmd);
   VkBufferCopy region = {
      .srcOffset = Src.BaseAddress.UMD.Offset,
      .dstOffset = Dst.BaseAddress.UMD.Offset,
      .size = SrcBytes,
   };
   cmd->dev->vkt->CmdCopyBuffer(cmd->vk_cmd, src_res->vk_buffer,
                                dst_res->vk_buffer, 1, &region);
   cmd->has_commands = true;
}

static VOID APIENTRY
aurora_d3d12_CopyTextureRegion(
   D3D12DDI_HCOMMANDLIST hCmd,
   CONST D3D12DDIARG_BUFFER_PLACEMENT *pDst,
   D3D12DDIARG_PLACED_RESOURCE DstLayout,
   UINT DstX, UINT DstY, UINT DstZ,
   CONST D3D12DDIARG_BUFFER_PLACEMENT *pSrc,
   D3D12DDIARG_PLACED_RESOURCE SrcLayout,
   CONST D3D12DDI_BOX *pSrcBox)
{
   struct aurora_d3d12_cmdlist *cmd =
      (struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate;
   if (!cmd || !cmd->vk_cmd || !pDst || !pSrc)
      return;
   struct aurora_d3d12_resource *dst =
      (struct aurora_d3d12_resource *)pDst->BaseAddress.UMD.hResource.pDrvPrivate;
   struct aurora_d3d12_resource *src =
      (struct aurora_d3d12_resource *)pSrc->BaseAddress.UMD.hResource.pDrvPrivate;
   if (!dst || !src)
      return;

   end_render_pass_if_active(cmd);

   /* Buffer -> Texture */
   if (src->is_buffer && !dst->is_buffer && src->vk_buffer && dst->vk_image) {
      transition_image(cmd, dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
      uint32_t w = (uint32_t)(dst->desc.Width ? dst->desc.Width : 1);
      uint32_t h = dst->desc.Height ? dst->desc.Height : 1;
      uint32_t d = 1;
      uint32_t row_len = w;
      uint32_t img_h = h;
      uint32_t dst_sub = (DstLayout.Layout == D3D12DDI_RL_SELECT_SUBRESOURCE &&
                          DstLayout.pLayout)
                            ? *(const UINT *)DstLayout.pLayout : 0u;
      if (SrcLayout.Layout == D3D12DDI_RL_PLACED_PHYSICAL_SUBRESOURCE_PITCHED &&
          SrcLayout.pLayout) {
         const D3D12DDIARG_PHYSICAL_SUBRESOURCE_PITCHED_LAYOUT *pl =
            (const D3D12DDIARG_PHYSICAL_SUBRESOURCE_PITCHED_LAYOUT *)SrcLayout.pLayout;
         uint32_t bpp = aurora_d3d12_format_bpp(pl->Format);
         w = pl->PhysicalWidth;
         h = pl->PhysicalHeight;
         d = pl->PhysicalDepth ? pl->PhysicalDepth : 1;
         row_len = bpp ? (pl->Pitch / bpp) : w;
         img_h = h;
      }
      if (pSrcBox) {
         w = (uint32_t)(pSrcBox->Right - pSrcBox->Left);
         h = (uint32_t)(pSrcBox->Bottom - pSrcBox->Top);
         d = (uint32_t)(pSrcBox->Back - pSrcBox->Front);
      }
      uint32_t mips = dst->desc.MipLevels ? dst->desc.MipLevels : 1u;
      VkBufferImageCopy bic = {
         .bufferOffset = pSrc->BaseAddress.UMD.Offset,
         .bufferRowLength = row_len,
         .bufferImageHeight = img_h,
         .imageSubresource = {
            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
            .mipLevel = dst_sub % mips,
            .baseArrayLayer = dst_sub / mips,
            .layerCount = 1,
         },
         .imageOffset = { (int32_t)DstX, (int32_t)DstY, (int32_t)DstZ },
         .imageExtent = { w ? w : 1u, h ? h : 1u, d ? d : 1u },
      };
      cmd->dev->vkt->CmdCopyBufferToImage(
         cmd->vk_cmd, src->vk_buffer, dst->vk_image,
         VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bic);
      cmd->has_commands = true;
      return;
   }

   /* Texture -> Buffer */
   if (!src->is_buffer && dst->is_buffer && src->vk_image && dst->vk_buffer) {
      transition_image(cmd, src, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
      uint32_t w = (uint32_t)(src->desc.Width ? src->desc.Width : 1);
      uint32_t h = src->desc.Height ? src->desc.Height : 1;
      uint32_t d = 1;
      uint32_t row_len = w;
      uint32_t img_h = h;
      uint32_t src_sub = (SrcLayout.Layout == D3D12DDI_RL_SELECT_SUBRESOURCE &&
                          SrcLayout.pLayout)
                            ? *(const UINT *)SrcLayout.pLayout : 0u;
      if (DstLayout.Layout == D3D12DDI_RL_PLACED_PHYSICAL_SUBRESOURCE_PITCHED &&
          DstLayout.pLayout) {
         const D3D12DDIARG_PHYSICAL_SUBRESOURCE_PITCHED_LAYOUT *pl =
            (const D3D12DDIARG_PHYSICAL_SUBRESOURCE_PITCHED_LAYOUT *)DstLayout.pLayout;
         uint32_t bpp = aurora_d3d12_format_bpp(pl->Format);
         w = pl->PhysicalWidth;
         h = pl->PhysicalHeight;
         d = pl->PhysicalDepth ? pl->PhysicalDepth : 1;
         row_len = bpp ? (pl->Pitch / bpp) : w;
         img_h = h;
      }
      int32_t sx = 0, sy = 0, sz = 0;
      if (pSrcBox) {
         sx = (int32_t)pSrcBox->Left;
         sy = (int32_t)pSrcBox->Top;
         sz = (int32_t)pSrcBox->Front;
         w = (uint32_t)(pSrcBox->Right - pSrcBox->Left);
         h = (uint32_t)(pSrcBox->Bottom - pSrcBox->Top);
         d = (uint32_t)(pSrcBox->Back - pSrcBox->Front);
      }
      uint32_t mips = src->desc.MipLevels ? src->desc.MipLevels : 1u;
      VkBufferImageCopy bic = {
         .bufferOffset = pDst->BaseAddress.UMD.Offset,
         .bufferRowLength = row_len,
         .bufferImageHeight = img_h,
         .imageSubresource = {
            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
            .mipLevel = src_sub % mips,
            .baseArrayLayer = src_sub / mips,
            .layerCount = 1,
         },
         .imageOffset = { sx, sy, sz },
         .imageExtent = { w ? w : 1u, h ? h : 1u, d ? d : 1u },
      };
      cmd->dev->vkt->CmdCopyImageToBuffer(
         cmd->vk_cmd, src->vk_image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
         dst->vk_buffer, 1, &bic);
      cmd->has_commands = true;
      return;
   }

   /* Texture -> Texture */
   if (!src->is_buffer && !dst->is_buffer && src->vk_image && dst->vk_image) {
      transition_image(cmd, src, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
      transition_image(cmd, dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
      uint32_t w = (uint32_t)(src->desc.Width ? src->desc.Width : 1);
      uint32_t h = src->desc.Height ? src->desc.Height : 1;
      uint32_t d = 1;
      int32_t sx = 0, sy = 0, sz = 0;
      if (pSrcBox) {
         sx = (int32_t)pSrcBox->Left;
         sy = (int32_t)pSrcBox->Top;
         sz = (int32_t)pSrcBox->Front;
         w = (uint32_t)(pSrcBox->Right - pSrcBox->Left);
         h = (uint32_t)(pSrcBox->Bottom - pSrcBox->Top);
         d = (uint32_t)(pSrcBox->Back - pSrcBox->Front);
      }
      VkImageCopy ic = {
         .srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
         .srcOffset = { sx, sy, sz },
         .dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
         .dstOffset = { (int32_t)DstX, (int32_t)DstY, (int32_t)DstZ },
         .extent = { w ? w : 1u, h ? h : 1u, d ? d : 1u },
      };
      cmd->dev->vkt->CmdCopyImage(
         cmd->vk_cmd, src->vk_image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
         dst->vk_image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &ic);
      cmd->has_commands = true;
   }
}

static VOID APIENTRY
aurora_d3d12_ResourceCopy(D3D12DDI_HCOMMANDLIST hCmd,
                          D3D12DDI_HRESOURCE hDst,
                          D3D12DDI_HRESOURCE hSrc)
{
   struct aurora_d3d12_cmdlist *cmd =
      (struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate;
   struct aurora_d3d12_resource *dst =
      (struct aurora_d3d12_resource *)hDst.pDrvPrivate;
   struct aurora_d3d12_resource *src =
      (struct aurora_d3d12_resource *)hSrc.pDrvPrivate;
   if (!cmd || !cmd->vk_cmd || !dst || !src)
      return;

   end_render_pass_if_active(cmd);
   if (dst->is_buffer && src->is_buffer && dst->vk_buffer && src->vk_buffer) {
      VkBufferCopy bc = {
         .srcOffset = 0, .dstOffset = 0,
         .size = src->desc.Width < dst->desc.Width ? src->desc.Width : dst->desc.Width,
      };
      if (bc.size > 0) {
         cmd->dev->vkt->CmdCopyBuffer(cmd->vk_cmd, src->vk_buffer,
                                      dst->vk_buffer, 1, &bc);
         cmd->has_commands = true;
      }
   } else if (!dst->is_buffer && !src->is_buffer && dst->vk_image && src->vk_image) {
      transition_image(cmd, src, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
      transition_image(cmd, dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
      VkImageCopy ic = {
         .srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
         .dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
         .extent = {
            (uint32_t)(src->desc.Width ? src->desc.Width : 1),
            src->desc.Height ? src->desc.Height : 1,
            1,
         },
      };
      cmd->dev->vkt->CmdCopyImage(
         cmd->vk_cmd, src->vk_image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
         dst->vk_image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &ic);
      cmd->has_commands = true;
   }
}

static VOID APIENTRY
aurora_d3d12_ClearRenderTargetView(D3D12DDI_HCOMMANDLIST hCmd,
                                   D3D12DDI_CPU_DESCRIPTOR_HANDLE ViewCPU,
                                   CONST FLOAT ColorRGBA[4],
                                   UINT NumRects,
                                   CONST D3D12DDI_RECT *pRects)
{
   (void)NumRects; (void)pRects;
   struct aurora_d3d12_cmdlist *cmd =
      (struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate;
   struct aurora_d3d12_descriptor *d =
      (struct aurora_d3d12_descriptor *)(uintptr_t)ViewCPU.ptr;
   if (!cmd || !cmd->vk_cmd || !d || !d->res || !d->res->vk_image)
      return;

   end_render_pass_if_active(cmd);
   VkImageLayout prev = d->res->current_layout;
   transition_image(cmd, d->res, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);

   VkClearColorValue cv;
   memcpy(cv.float32, ColorRGBA, 16);
   VkImageSubresourceRange range = {
      .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
      .baseMipLevel = d->mip_slice,
      .levelCount = 1,
      .baseArrayLayer = d->first_array_slice,
      .layerCount = d->array_size ? d->array_size : 1,
   };
   cmd->dev->vkt->CmdClearColorImage(cmd->vk_cmd, d->res->vk_image,
                                     VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                     &cv, 1, &range);
   if (prev != VK_IMAGE_LAYOUT_UNDEFINED &&
       prev != VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL)
      transition_image(cmd, d->res, prev);
   cmd->has_commands = true;
}

static VOID APIENTRY
aurora_d3d12_ClearDepthStencilView(D3D12DDI_HCOMMANDLIST hCmd,
                                   D3D12DDI_CPU_DESCRIPTOR_HANDLE ViewCPU,
                                   UINT ClearFlags, FLOAT Depth, UINT8 Stencil,
                                   UINT NumRects, CONST D3D12DDI_RECT *pRects)
{
   (void)NumRects; (void)pRects;
   struct aurora_d3d12_cmdlist *cmd =
      (struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate;
   struct aurora_d3d12_descriptor *d =
      (struct aurora_d3d12_descriptor *)(uintptr_t)ViewCPU.ptr;
   if (!cmd || !cmd->vk_cmd || !d || !d->res || !d->res->vk_image)
      return;

   end_render_pass_if_active(cmd);
   VkImageLayout prev = d->res->current_layout;
   transition_image(cmd, d->res, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);

   VkClearDepthStencilValue cv = { .depth = Depth, .stencil = Stencil };
   VkImageAspectFlags aspect = 0;
   if (ClearFlags & 0x1u) aspect |= VK_IMAGE_ASPECT_DEPTH_BIT;
   if (ClearFlags & 0x2u) aspect |= VK_IMAGE_ASPECT_STENCIL_BIT;
   if (!aspect) aspect = VK_IMAGE_ASPECT_DEPTH_BIT;

   VkImageSubresourceRange range = {
      .aspectMask = aspect,
      .baseMipLevel = d->mip_slice,
      .levelCount = 1,
      .baseArrayLayer = d->first_array_slice,
      .layerCount = d->array_size ? d->array_size : 1,
   };
   cmd->dev->vkt->CmdClearDepthStencilImage(
      cmd->vk_cmd, d->res->vk_image,
      VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cv, 1, &range);
   if (prev != VK_IMAGE_LAYOUT_UNDEFINED &&
       prev != VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL)
      transition_image(cmd, d->res, prev);
   cmd->has_commands = true;
}

static VOID APIENTRY
aurora_d3d12_ClearUAVUint(D3D12DDI_HCOMMANDLIST hCmd,
                          D3D12DDI_GPU_DESCRIPTOR_HANDLE gpuH,
                          D3D12DDI_CPU_DESCRIPTOR_HANDLE cpuH,
                          D3D12DDI_HRESOURCE hRes,
                          CONST UINT Values[4],
                          UINT NumRects, CONST D3D12DDI_RECT *pRects)
{
   (void)gpuH; (void)cpuH; (void)NumRects; (void)pRects;
   struct aurora_d3d12_cmdlist *cmd =
      (struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate;
   struct aurora_d3d12_resource *res =
      (struct aurora_d3d12_resource *)hRes.pDrvPrivate;
   if (!cmd || !cmd->vk_cmd || !res)
      return;
   end_render_pass_if_active(cmd);
   if (res->is_buffer && res->vk_buffer) {
      cmd->dev->vkt->CmdFillBuffer(cmd->vk_cmd, res->vk_buffer, 0,
                                   VK_WHOLE_SIZE, Values[0]);
      cmd->has_commands = true;
   } else if (res->vk_image) {
      transition_image(cmd, res, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
      VkClearColorValue cv;
      memcpy(cv.uint32, Values, 16);
      VkImageSubresourceRange r = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
      cmd->dev->vkt->CmdClearColorImage(
         cmd->vk_cmd, res->vk_image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
         &cv, 1, &r);
      transition_image(cmd, res, VK_IMAGE_LAYOUT_GENERAL);
      cmd->has_commands = true;
   }
}

static VOID APIENTRY
aurora_d3d12_ClearUAVFloat(D3D12DDI_HCOMMANDLIST hCmd,
                           D3D12DDI_GPU_DESCRIPTOR_HANDLE gpuH,
                           D3D12DDI_CPU_DESCRIPTOR_HANDLE cpuH,
                           D3D12DDI_HRESOURCE hRes,
                           CONST FLOAT Values[4],
                           UINT NumRects, CONST D3D12DDI_RECT *pRects)
{
   UINT u[4];
   memcpy(u, Values, 16);
   aurora_d3d12_ClearUAVUint(hCmd, gpuH, cpuH, hRes, u, NumRects, pRects);
}

static VOID APIENTRY
aurora_d3d12_ResourceBarrier(
   D3D12DDI_HCOMMANDLIST hCmd, UINT Count,
   CONST D3D12DDIARG_RESOURCE_BARRIER_0022 *pBarriers)
{
   struct aurora_d3d12_cmdlist *cmd =
      (struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate;
   if (!cmd || !cmd->vk_cmd || !pBarriers || Count == 0)
      return;

   end_render_pass_if_active(cmd);

   bool need_mem_barrier = false;
   for (UINT i = 0; i < Count; i++) {
      const D3D12DDIARG_RESOURCE_BARRIER_0022 *b = &pBarriers[i];
      if (b->Type == D3D12DDI_RESOURCE_BARRIER_TYPE_TRANSITION) {
         struct aurora_d3d12_resource *res =
            (struct aurora_d3d12_resource *)b->Transition.hResource.pDrvPrivate;
         if (res && res->vk_image) {
            bool is_ds = aurora_d3d12_format_is_depth_stencil(res->desc.Format);
            VkImageLayout nl = d3d12_state_to_vk_layout(b->Transition.StateAfter,
                                                        is_ds);
            transition_image(cmd, res, nl);
         } else {
            need_mem_barrier = true;
         }
      } else {
         need_mem_barrier = true;
      }
   }

   if (need_mem_barrier) {
      VkMemoryBarrier2 mb = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
         .srcAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
         .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
      };
      VkDependencyInfo dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &mb,
      };
      cmd->dev->vkt->CmdPipelineBarrier2(cmd->vk_cmd, &dep);
   }
   cmd->has_commands = true;
}

static VOID APIENTRY
aurora_d3d12_Dispatch(D3D12DDI_HCOMMANDLIST hCmd, UINT X, UINT Y, UINT Z)
{
   struct aurora_d3d12_cmdlist *cmd =
      (struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate;
   if (!cmd || !cmd->vk_cmd || !cmd->pso || !cmd->pso->is_compute ||
       !cmd->pso->vk_pipeline)
      return;

   end_render_pass_if_active(cmd);
   cmd->dev->vkt->CmdBindPipeline(cmd->vk_cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                  cmd->pso->vk_pipeline);
   flush_bindings_and_push_constants(cmd, true);
   cmd->dev->vkt->CmdDispatch(cmd->vk_cmd, X, Y, Z);
   cmd->has_commands = true;
}

static VOID APIENTRY
aurora_d3d12_DrawInstanced(D3D12DDI_HCOMMANDLIST hCmd,
                           UINT VertexCountPerInstance,
                           UINT InstanceCount,
                           UINT StartVertexLocation,
                           UINT StartInstanceLocation)
{
   struct aurora_d3d12_cmdlist *cmd =
      (struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate;
   if (!cmd || !cmd->vk_cmd || !cmd->pso || cmd->pso->is_compute)
      return;
   flush_graphics_state(cmd);
   cmd->dev->vkt->CmdDraw(cmd->vk_cmd, VertexCountPerInstance, InstanceCount,
                          StartVertexLocation, StartInstanceLocation);
   cmd->has_commands = true;
}

static VOID APIENTRY
aurora_d3d12_DrawIndexedInstanced(D3D12DDI_HCOMMANDLIST hCmd,
                                  UINT IndexCountPerInstance,
                                  UINT InstanceCount,
                                  UINT StartIndexLocation,
                                  INT BaseVertexLocation,
                                  UINT StartInstanceLocation)
{
   struct aurora_d3d12_cmdlist *cmd =
      (struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate;
   if (!cmd || !cmd->vk_cmd || !cmd->pso || cmd->pso->is_compute)
      return;
   flush_graphics_state(cmd);
   cmd->dev->vkt->CmdDrawIndexed(cmd->vk_cmd, IndexCountPerInstance,
                                 InstanceCount, StartIndexLocation,
                                 BaseVertexLocation, StartInstanceLocation);
   cmd->has_commands = true;
}

static VOID APIENTRY
aurora_d3d12_Present(D3D12DDI_HCOMMANDLIST hCmd,
                     D3D12DDI_HCOMMANDQUEUE hQueue,
                     CONST D3D12DDIARG_PRESENT_0001 *pArgs,
                     D3D12DDI_PRESENT_0003 *pOut)
{
   struct aurora_d3d12_cmdlist *cmd =
      (struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate;
   struct aurora_d3d12_queue *q =
      (struct aurora_d3d12_queue *)hQueue.pDrvPrivate;
   if (!pArgs || !pOut)
      return;

   memset(pOut, 0, sizeof(*pOut));
   if (q)
      pOut->hContext = q->wddm_ctx_handle;

   if (pArgs->SurfacesToPresent > 0 && pArgs->phSurfacesToPresent) {
      struct aurora_d3d12_resource *src =
         (struct aurora_d3d12_resource *)
            pArgs->phSurfacesToPresent[0].hSurface.pDrvPrivate;
      if (src) {
         pOut->hSrcAllocation = src->km_alloc;
         if (cmd && cmd->vk_cmd && src->vk_image) {
            end_render_pass_if_active(cmd);
            transition_image(cmd, src, VK_IMAGE_LAYOUT_GENERAL);
            cmd->has_commands = true;
            pOut->AddedGpuWork = TRUE;
         }
      }
   }
   if (pArgs->hDstResource.pDrvPrivate) {
      struct aurora_d3d12_resource *dst =
         (struct aurora_d3d12_resource *)pArgs->hDstResource.pDrvPrivate;
      pOut->hDstAllocation = dst->km_alloc;
   }
   aurora_d3d12_log("Present_0003 srcAlloc=0x%x dstAlloc=0x%x hCtx=%p added=%d",
                    (unsigned)pOut->hSrcAllocation,
                    (unsigned)pOut->hDstAllocation,
                    pOut->hContext, pOut->AddedGpuWork ? 1 : 0);
}

/* =========================================================================
 * State Setters & Remaining Command List Entrypoints
 * ========================================================================= */
static VOID APIENTRY
aurora_d3d12_SetPipelineState(D3D12DDI_HCOMMANDLIST hCmd,
                              D3D12DDI_HPIPELINESTATE hPSO)
{
   struct aurora_d3d12_cmdlist *cmd =
      (struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate;
   if (cmd)
      cmd->pso = (struct aurora_d3d12_pso *)hPSO.pDrvPrivate;
}

static VOID APIENTRY
aurora_d3d12_SetDescriptorHeaps(D3D12DDI_HCOMMANDLIST hCmd, UINT Num,
                                D3D12DDI_HDESCRIPTORHEAP *pHeaps)
{
   struct aurora_d3d12_cmdlist *cmd =
      (struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate;
   if (!cmd) return;
   cmd->cbv_heap = NULL;
   cmd->sampler_heap = NULL;
   for (UINT i = 0; i < Num; i++) {
      struct aurora_d3d12_desc_heap *h =
         (struct aurora_d3d12_desc_heap *)pHeaps[i].pDrvPrivate;
      if (!h) continue;
      if (h->type == D3D12DDI_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
         cmd->cbv_heap = h;
      else if (h->type == D3D12DDI_DESCRIPTOR_HEAP_TYPE_SAMPLER)
         cmd->sampler_heap = h;
   }
}

static VOID APIENTRY
aurora_d3d12_SetComputeRootSignature(D3D12DDI_HCOMMANDLIST hCmd,
                                     D3D12DDI_HROOTSIGNATURE hRS)
{
   struct aurora_d3d12_cmdlist *cmd =
      (struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate;
   if (cmd) cmd->cs_rs = (struct aurora_d3d12_rootsig *)hRS.pDrvPrivate;
}

static VOID APIENTRY
aurora_d3d12_SetGraphicsRootSignature(D3D12DDI_HCOMMANDLIST hCmd,
                                      D3D12DDI_HROOTSIGNATURE hRS)
{
   struct aurora_d3d12_cmdlist *cmd =
      (struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate;
   if (cmd) cmd->gfx_rs = (struct aurora_d3d12_rootsig *)hRS.pDrvPrivate;
}

static VOID APIENTRY
aurora_d3d12_SetComputeRootDescriptorTable(D3D12DDI_HCOMMANDLIST hCmd,
                                           UINT idx,
                                           D3D12DDI_GPU_DESCRIPTOR_HANDLE h)
{
   struct aurora_d3d12_cmdlist *cmd =
      (struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate;
   if (cmd && idx < AURORA_D3D12_MAX_ROOT_PARAMS) {
      cmd->cs_roots[idx].kind = 3;
      cmd->cs_roots[idx].gpu_va = h.ptr;
   }
}

static VOID APIENTRY
aurora_d3d12_SetGraphicsRootDescriptorTable(D3D12DDI_HCOMMANDLIST hCmd,
                                            UINT idx,
                                            D3D12DDI_GPU_DESCRIPTOR_HANDLE h)
{
   struct aurora_d3d12_cmdlist *cmd =
      (struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate;
   if (cmd && idx < AURORA_D3D12_MAX_ROOT_PARAMS) {
      cmd->gfx_roots[idx].kind = 3;
      cmd->gfx_roots[idx].gpu_va = h.ptr;
   }
}

static VOID APIENTRY
aurora_d3d12_SetComputeRoot32BitConstant(D3D12DDI_HCOMMANDLIST hCmd,
                                         UINT idx, UINT val, UINT off)
{
   struct aurora_d3d12_cmdlist *cmd =
      (struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate;
   if (cmd && idx < AURORA_D3D12_MAX_ROOT_PARAMS && off < 16) {
      cmd->cs_roots[idx].kind = 1;
      cmd->cs_roots[idx].constants[off] = val;
   }
}

static VOID APIENTRY
aurora_d3d12_SetGraphicsRoot32BitConstant(D3D12DDI_HCOMMANDLIST hCmd,
                                          UINT idx, UINT val, UINT off)
{
   struct aurora_d3d12_cmdlist *cmd =
      (struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate;
   if (cmd && idx < AURORA_D3D12_MAX_ROOT_PARAMS && off < 16) {
      cmd->gfx_roots[idx].kind = 1;
      cmd->gfx_roots[idx].constants[off] = val;
   }
}

static VOID APIENTRY
aurora_d3d12_SetComputeRoot32BitConstants(D3D12DDI_HCOMMANDLIST hCmd,
                                          UINT idx, UINT n,
                                          CONST void *src, UINT off)
{
   struct aurora_d3d12_cmdlist *cmd =
      (struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate;
   if (!cmd || idx >= AURORA_D3D12_MAX_ROOT_PARAMS || !src) return;
   cmd->cs_roots[idx].kind = 1;
   for (UINT i = 0; i < n && off + i < 16; i++)
      cmd->cs_roots[idx].constants[off + i] = ((const UINT *)src)[i];
}

static VOID APIENTRY
aurora_d3d12_SetGraphicsRoot32BitConstants(D3D12DDI_HCOMMANDLIST hCmd,
                                           UINT idx, UINT n,
                                           CONST void *src, UINT off)
{
   struct aurora_d3d12_cmdlist *cmd =
      (struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate;
   if (!cmd || idx >= AURORA_D3D12_MAX_ROOT_PARAMS || !src) return;
   cmd->gfx_roots[idx].kind = 1;
   for (UINT i = 0; i < n && off + i < 16; i++)
      cmd->gfx_roots[idx].constants[off + i] = ((const UINT *)src)[i];
}

static VOID APIENTRY
aurora_d3d12_SetComputeRootBufferView(D3D12DDI_HCOMMANDLIST hCmd,
                                      UINT idx,
                                      D3D12DDI_GPU_VIRTUAL_ADDRESS va)
{
   struct aurora_d3d12_cmdlist *cmd =
      (struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate;
   if (cmd && idx < AURORA_D3D12_MAX_ROOT_PARAMS) {
      cmd->cs_roots[idx].kind = 2;
      cmd->cs_roots[idx].gpu_va = va;
   }
}

static VOID APIENTRY
aurora_d3d12_SetGraphicsRootBufferView(D3D12DDI_HCOMMANDLIST hCmd,
                                       UINT idx,
                                       D3D12DDI_GPU_VIRTUAL_ADDRESS va)
{
   struct aurora_d3d12_cmdlist *cmd =
      (struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate;
   if (cmd && idx < AURORA_D3D12_MAX_ROOT_PARAMS) {
      cmd->gfx_roots[idx].kind = 2;
      cmd->gfx_roots[idx].gpu_va = va;
   }
}

static VOID APIENTRY
aurora_d3d12_IASetTopology(D3D12DDI_HCOMMANDLIST hCmd,
                           D3D12DDI_PRIMITIVE_TOPOLOGY topo)
{
   struct aurora_d3d12_cmdlist *cmd =
      (struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate;
   if (cmd) cmd->topology = topo;
}

static VOID APIENTRY
aurora_d3d12_RSSetViewports(D3D12DDI_HCOMMANDLIST hCmd, UINT Count,
                            CONST D3D12DDI_VIEWPORT *pVPs)
{
   struct aurora_d3d12_cmdlist *cmd =
      (struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate;
   if (!cmd || !pVPs) return;
   UINT n = Count < AURORA_D3D12_MAX_VIEWPORTS ? Count : AURORA_D3D12_MAX_VIEWPORTS;
   memcpy(cmd->viewports, pVPs, n * sizeof(*pVPs));
   cmd->num_viewports = n;
}

static VOID APIENTRY
aurora_d3d12_RSSetScissorRects(D3D12DDI_HCOMMANDLIST hCmd, UINT Count,
                               CONST D3D12DDI_RECT *pRects)
{
   struct aurora_d3d12_cmdlist *cmd =
      (struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate;
   if (!cmd || !pRects) return;
   UINT n = Count < AURORA_D3D12_MAX_SCISSORS ? Count : AURORA_D3D12_MAX_SCISSORS;
   memcpy(cmd->scissors, pRects, n * sizeof(*pRects));
   cmd->num_scissors = n;
}

static VOID APIENTRY
aurora_d3d12_OMSetBlendFactor(D3D12DDI_HCOMMANDLIST hCmd, CONST FLOAT f[4])
{
   struct aurora_d3d12_cmdlist *cmd =
      (struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate;
   if (cmd && f) memcpy(cmd->blend_factor, f, 16);
}

static VOID APIENTRY
aurora_d3d12_OMSetStencilRef(D3D12DDI_HCOMMANDLIST hCmd, UINT ref)
{
   struct aurora_d3d12_cmdlist *cmd =
      (struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate;
   if (cmd) cmd->stencil_ref = ref;
}

static VOID APIENTRY
aurora_d3d12_IASetIndexBuffer(D3D12DDI_HCOMMANDLIST hCmd,
                              CONST D3D12DDI_INDEX_BUFFER_VIEW *pDesc)
{
   struct aurora_d3d12_cmdlist *cmd =
      (struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate;
   if (!cmd) return;
   if (pDesc && pDesc->BufferLocation) {
      cmd->ib = *pDesc;
      cmd->has_ib = true;
   } else {
      cmd->has_ib = false;
   }
}

static VOID APIENTRY
aurora_d3d12_IASetVertexBuffers(D3D12DDI_HCOMMANDLIST hCmd,
                                UINT StartSlot, UINT NumViews,
                                CONST D3D12DDI_VERTEX_BUFFER_VIEW *pViews)
{
   struct aurora_d3d12_cmdlist *cmd =
      (struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate;
   if (!cmd) return;
   for (UINT i = 0; i < NumViews && StartSlot + i < AURORA_D3D12_MAX_VBS; i++) {
      if (pViews && pViews[i].BufferLocation) {
         cmd->vbs[StartSlot + i] = pViews[i];
         cmd->vb_mask |= (1u << (StartSlot + i));
      } else {
         cmd->vb_mask &= ~(1u << (StartSlot + i));
      }
   }
}

static VOID APIENTRY
aurora_d3d12_OMSetRenderTargets(
   D3D12DDI_HCOMMANDLIST hCmd,
   UINT NumRTVs,
   CONST D3D12DDI_CPU_DESCRIPTOR_HANDLE *pRTVs,
   BOOL RTsSingleHandleToRange,
   CONST D3D12DDI_CPU_DESCRIPTOR_HANDLE *pDSV)
{
   struct aurora_d3d12_cmdlist *cmd =
      (struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate;
   if (!cmd) return;

   end_render_pass_if_active(cmd);

   UINT n = NumRTVs < AURORA_D3D12_MAX_RTVS ? NumRTVs : AURORA_D3D12_MAX_RTVS;
   cmd->num_rtvs = n;
   for (UINT i = 0; i < n; i++) {
      const struct aurora_d3d12_descriptor *src = NULL;
      if (pRTVs) {
         if (RTsSingleHandleToRange) {
            src = (const struct aurora_d3d12_descriptor *)(
               (const uint8_t *)(uintptr_t)pRTVs[0].ptr +
               (size_t)i * AURORA_D3D12_DESCRIPTOR_SIZE);
         } else {
            src = (const struct aurora_d3d12_descriptor *)(uintptr_t)pRTVs[i].ptr;
         }
      }
      if (src) cmd->rtvs[i] = *src;
      else memset(&cmd->rtvs[i], 0, sizeof(cmd->rtvs[i]));
   }

   if (pDSV && pDSV->ptr) {
      cmd->dsv = *(const struct aurora_d3d12_descriptor *)(uintptr_t)pDSV->ptr;
      cmd->has_dsv = true;
   } else {
      cmd->has_dsv = false;
   }
}

static VOID APIENTRY
aurora_d3d12_DiscardResource(D3D12DDI_HCOMMANDLIST hCmd, D3D12DDI_HRESOURCE hRes,
                             CONST D3D12DDIARG_DISCARD_RESOURCE_0003 *pArgs)
{ (void)hCmd; (void)hRes; (void)pArgs; }

static VOID APIENTRY
aurora_d3d12_CopyTiles(D3D12DDI_HCOMMANDLIST hCmd, D3D12DDI_HRESOURCE hRes,
                       const D3D12DDI_TILED_RESOURCE_COORDINATE *pCoord,
                       const D3D12DDI_TILE_REGION_SIZE *pSize,
                       D3D12DDI_HRESOURCE hBuf, UINT64 Off,
                       D3D12DDI_TILE_COPY_FLAGS Flags)
{ (void)hCmd; (void)hRes; (void)pCoord; (void)pSize; (void)hBuf; (void)Off; (void)Flags; }

static VOID APIENTRY
aurora_d3d12_ResourceResolveSubresource(D3D12DDI_HCOMMANDLIST hCmd,
                                        D3D12DDI_HRESOURCE hDst, UINT DstSub,
                                        D3D12DDI_HRESOURCE hSrc, UINT SrcSub,
                                        DXGI_FORMAT Fmt)
{
   (void)DstSub; (void)SrcSub; (void)Fmt;
   aurora_d3d12_ResourceCopy(hCmd, hDst, hSrc);
}

static VOID APIENTRY
aurora_d3d12_ExecuteBundle(D3D12DDI_HCOMMANDLIST hCmd, D3D12DDI_HCOMMANDLIST hB)
{ (void)hCmd; (void)hB; }

static VOID APIENTRY
aurora_d3d12_ExecuteIndirect(D3D12DDI_HCOMMANDLIST hCmd,
                             D3D12DDI_HCOMMANDSIGNATURE hSig,
                             UINT MaxCount,
                             D3D12DDIARG_BUFFER_PLACEMENT ArgBuf,
                             D3D12DDIARG_BUFFER_PLACEMENT CountBuf)
{ (void)hCmd; (void)hSig; (void)MaxCount; (void)ArgBuf; (void)CountBuf; }

static VOID APIENTRY
aurora_d3d12_Blt(D3D12DDI_HCOMMANDLIST hCmd, CONST D3D12DDIARG_BLT *pArgs)
{ (void)hCmd; (void)pArgs; }

static VOID APIENTRY
aurora_d3d12_BeginQuery(D3D12DDI_HCOMMANDLIST hCmd, D3D12DDI_HQUERYHEAP hQH,
                        D3D12DDI_QUERY_TYPE Type, UINT Index)
{ (void)hCmd; (void)hQH; (void)Type; (void)Index; }

static VOID APIENTRY
aurora_d3d12_EndQuery(D3D12DDI_HCOMMANDLIST hCmd, D3D12DDI_HQUERYHEAP hQH,
                      D3D12DDI_QUERY_TYPE Type, UINT Index)
{ (void)hCmd; (void)hQH; (void)Type; (void)Index; }

static VOID APIENTRY
aurora_d3d12_ResolveQueryData(D3D12DDI_HCOMMANDLIST hCmd, D3D12DDI_HQUERYHEAP hQH,
                              D3D12DDI_QUERY_TYPE Type, UINT Start, UINT Count,
                              D3D12DDI_HRESOURCE hDst, UINT64 DstOff)
{ (void)hCmd; (void)hQH; (void)Type; (void)Start; (void)Count; (void)hDst; (void)DstOff; }

static VOID APIENTRY
aurora_d3d12_SetPredication(D3D12DDI_HCOMMANDLIST hCmd, D3D12DDI_HRESOURCE hBuf,
                            UINT64 Off, D3D12DDI_PREDICATION_OP Op)
{ (void)hCmd; (void)hBuf; (void)Off; (void)Op; }

static VOID APIENTRY
aurora_d3d12_SOSetTargets(D3D12DDI_HCOMMANDLIST hCmd, UINT Start, UINT Num,
                          CONST D3D12DDI_STREAM_OUTPUT_BUFFER_VIEW *pViews)
{ (void)hCmd; (void)Start; (void)Num; (void)pViews; }

static VOID APIENTRY
aurora_d3d12_SetMarker(D3D12DDI_HCOMMANDLIST hCmd, UINT64 Val)
{ (void)hCmd; (void)Val; }

static VOID APIENTRY
aurora_d3d12_ClearRootArguments(D3D12DDI_HCOMMANDLIST hCmd)
{
   struct aurora_d3d12_cmdlist *cmd =
      (struct aurora_d3d12_cmdlist *)hCmd.pDrvPrivate;
   if (cmd) {
      memset(cmd->gfx_roots, 0, sizeof(cmd->gfx_roots));
      memset(cmd->cs_roots, 0, sizeof(cmd->cs_roots));
   }
}

static VOID APIENTRY
aurora_d3d12_OMSetDepthBounds(D3D12DDI_HCOMMANDLIST hCmd, FLOAT Min, FLOAT Max)
{ (void)hCmd; (void)Min; (void)Max; }

void
aurora_d3d12_fill_cmdalloc_funcs(D3D12DDI_DEVICE_FUNCS_CORE_0025 *f)
{
   f->pfnCalcPrivateCommandAllocatorSize =
      aurora_d3d12_CalcPrivateCommandAllocatorSize;
   f->pfnCreateCommandAllocator = aurora_d3d12_CreateCommandAllocator;
   f->pfnDestroyCommandAllocator = aurora_d3d12_DestroyCommandAllocator;
   f->pfnResetCommandAllocator = aurora_d3d12_ResetCommandAllocator;

   f->pfnCalcPrivateCommandListSize = aurora_d3d12_CalcPrivateCommandListSize;
   f->pfnCreateCommandList = aurora_d3d12_CreateCommandList;
   f->pfnDestroyCommandList = aurora_d3d12_DestroyCommandList;
}

void
aurora_d3d12_fill_cmdlist_table(D3D12DDI_COMMAND_LIST_FUNCS_3D_0025 *f)
{
   f->pfnCloseCommandList = aurora_d3d12_CloseCommandList;
   f->pfnResetCommandList = aurora_d3d12_ResetCommandList;
   f->pfnDrawInstanced = aurora_d3d12_DrawInstanced;
   f->pfnDrawIndexedInstanced = aurora_d3d12_DrawIndexedInstanced;
   f->pfnDispatch = aurora_d3d12_Dispatch;
   f->pfnClearUnorderedAccessViewUint = aurora_d3d12_ClearUAVUint;
   f->pfnClearUnorderedAccessViewFloat = aurora_d3d12_ClearUAVFloat;
   f->pfnClearRenderTargetView = aurora_d3d12_ClearRenderTargetView;
   f->pfnClearDepthStencilView = aurora_d3d12_ClearDepthStencilView;
   f->pfnDiscardResource = aurora_d3d12_DiscardResource;
   f->pfnCopyTextureRegion = aurora_d3d12_CopyTextureRegion;
   f->pfnResourceCopy = aurora_d3d12_ResourceCopy;
   f->pfnCopyTiles = aurora_d3d12_CopyTiles;
   f->pfnCopyBufferRegion = aurora_d3d12_CopyBufferRegion;
   f->pfnResourceResolveSubresource = aurora_d3d12_ResourceResolveSubresource;
   f->pfnExecuteBundle = aurora_d3d12_ExecuteBundle;
   f->pfnExecuteIndirect = aurora_d3d12_ExecuteIndirect;
   f->pfnResourceBarrier = aurora_d3d12_ResourceBarrier;
   f->pfnBlt = aurora_d3d12_Blt;
   f->pfnPresent = aurora_d3d12_Present;
   f->pfnBeginQuery = aurora_d3d12_BeginQuery;
   f->pfnEndQuery = aurora_d3d12_EndQuery;
   f->pfnResolveQueryData = aurora_d3d12_ResolveQueryData;
   f->pfnSetPredication = aurora_d3d12_SetPredication;

   f->pfnIaSetTopology = aurora_d3d12_IASetTopology;
   f->pfnRsSetViewports = aurora_d3d12_RSSetViewports;
   f->pfnRsSetScissorRects = aurora_d3d12_RSSetScissorRects;
   f->pfnOmSetBlendFactor = aurora_d3d12_OMSetBlendFactor;
   f->pfnOmSetStencilRef = aurora_d3d12_OMSetStencilRef;
   f->pfnSetPipelineState = aurora_d3d12_SetPipelineState;

   f->pfnSetDescriptorHeaps = aurora_d3d12_SetDescriptorHeaps;
   f->pfnSetComputeRootSignature = aurora_d3d12_SetComputeRootSignature;
   f->pfnSetGraphicsRootSignature = aurora_d3d12_SetGraphicsRootSignature;
   f->pfnSetComputeRootDescriptorTable =
      aurora_d3d12_SetComputeRootDescriptorTable;
   f->pfnSetGraphicsRootDescriptorTable =
      aurora_d3d12_SetGraphicsRootDescriptorTable;
   f->pfnSetComputeRoot32BitConstant = aurora_d3d12_SetComputeRoot32BitConstant;
   f->pfnSetGraphicsRoot32BitConstant =
      aurora_d3d12_SetGraphicsRoot32BitConstant;
   f->pfnSetComputeRoot32BitConstants =
      aurora_d3d12_SetComputeRoot32BitConstants;
   f->pfnSetGraphicsRoot32BitConstants =
      aurora_d3d12_SetGraphicsRoot32BitConstants;
   f->pfnSetComputeRootConstantBufferView =
      aurora_d3d12_SetComputeRootBufferView;
   f->pfnSetGraphicsRootConstantBufferView =
      aurora_d3d12_SetGraphicsRootBufferView;
   f->pfnSetComputeRootShaderResourceView =
      aurora_d3d12_SetComputeRootBufferView;
   f->pfnSetGraphicsRootShaderResourceView =
      aurora_d3d12_SetGraphicsRootBufferView;
   f->pfnSetComputeRootUnorderedAccessView =
      aurora_d3d12_SetComputeRootBufferView;
   f->pfnSetGraphicsRootUnorderedAccessView =
      aurora_d3d12_SetGraphicsRootBufferView;

   f->pfnIASetIndexBuffer = aurora_d3d12_IASetIndexBuffer;
   f->pfnIASetVertexBuffers = aurora_d3d12_IASetVertexBuffers;
   f->pfnSOSetTargets = aurora_d3d12_SOSetTargets;
   f->pfnOMSetRenderTargets = aurora_d3d12_OMSetRenderTargets;
   f->pfnSetMarker = aurora_d3d12_SetMarker;
   f->pfnClearRootArguments = aurora_d3d12_ClearRootArguments;
   f->pfnAtomicCopyBufferRegion = aurora_d3d12_CopyBufferRegion;
   f->pfnOMSetDepthBounds = aurora_d3d12_OMSetDepthBounds;
}
