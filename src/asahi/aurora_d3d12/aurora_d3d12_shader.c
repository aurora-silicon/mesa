/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * D3D12 Root Signatures, Shaders (DXIL + SM 5.x DXBC via MIT dxil-spirv),
 * Pipeline State Objects (Compute & Graphics with VK_KHR_dynamic_rendering),
 * State Sub-objects (InputLayout, Blend, DepthStencil, Rasterizer), and
 * Pipeline Library stubs.
 */

#include "aurora_d3d12.h"
#include <dxil_spirv_c.h>

#include <stdlib.h>
#include <string.h>

/* =========================================================================
 * Helper: wrap raw SM 5.0/5.1 SHEX/SHDR token stream + IOSignatures into a
 * minimal DXBC container that dxil_spv_parse_dxil_blob() / dxbc-spirv parses.
 * ========================================================================= */
static void
append_u32(uint8_t **buf, size_t *len, size_t *cap, uint32_t v)
{
   if (*len + 4 > *cap) {
      size_t ncap = (*cap ? *cap * 2 : 1024);
      while (ncap < *len + 4) ncap *= 2;
      uint8_t *nb = (uint8_t *)realloc(*buf, ncap);
      if (!nb) return;
      *buf = nb;
      *cap = ncap;
   }
   memcpy(*buf + *len, &v, 4);
   *len += 4;
}

static void
append_bytes(uint8_t **buf, size_t *len, size_t *cap,
             const void *src, size_t n)
{
   if (n == 0) return;
   if (*len + n > *cap) {
      size_t ncap = (*cap ? *cap * 2 : 1024);
      while (ncap < *len + n) ncap *= 2;
      uint8_t *nb = (uint8_t *)realloc(*buf, ncap);
      if (!nb) return;
      *buf = nb;
      *cap = ncap;
   }
   memcpy(*buf + *len, src, n);
   *len += n;
}

static uint32_t
d3d12_sysval_to_dxbc_name(D3D10_SB_NAME n)
{
   return (uint32_t)n;
}

static uint8_t *
build_sig_chunk(const D3D12DDIARG_SIGNATURE_ENTRY_0012 *entries,
                UINT count, size_t *out_size)
{
   /* DXBC ISGN / OSGN format:
    *   uint32_t count, uint32_t unknown(8)
    *   count * 24 bytes:
    *     uint32_t name_offset (relative to start of chunk payload)
    *     uint32_t semantic_index
    *     uint32_t system_value_type
    *     uint32_t component_type (1=UINT, 2=SINT, 3=FLOAT)
    *     uint32_t register_idx
    *     uint8_t  mask, rw_mask, pad[2]
    *   followed by null-terminated semantic name strings.
    */
   uint8_t *strbuf = NULL;
   size_t strlen_b = 0, strcap = 0;
   uint32_t table_base = 8u + count * 24u;

   uint8_t *chunk = NULL;
   size_t clen = 0, ccap = 0;
   append_u32(&chunk, &clen, &ccap, count);
   append_u32(&chunk, &clen, &ccap, 8u);

   for (UINT i = 0; i < count; i++) {
      char sname[32];
      uint32_t sysval = d3d12_sysval_to_dxbc_name(entries[i].SystemValue);
      if (sysval == 1u) {
         strcpy(sname, "SV_Position");
      } else if (sysval == 64u) {
         strcpy(sname, "SV_Target");
      } else if (sysval == 6u) {
         strcpy(sname, "SV_VertexID");
      } else if (sysval == 8u) {
         strcpy(sname, "SV_InstanceID");
      } else {
         snprintf(sname, sizeof(sname), "TEXCOORD");
      }
      uint32_t name_off = table_base + (uint32_t)strlen_b;
      append_bytes(&strbuf, &strlen_b, &strcap, sname, strlen(sname) + 1);

      append_u32(&chunk, &clen, &ccap, name_off);
      append_u32(&chunk, &clen, &ccap, entries[i].Register);
      append_u32(&chunk, &clen, &ccap, sysval);
      append_u32(&chunk, &clen, &ccap, 3u); /* FLOAT32 default */
      append_u32(&chunk, &clen, &ccap, entries[i].Register);
      uint32_t masks = ((uint32_t)entries[i].Mask & 0xFu) |
                       (((uint32_t)entries[i].Mask & 0xFu) << 8);
      append_u32(&chunk, &clen, &ccap, masks);
   }

   append_bytes(&chunk, &clen, &ccap, strbuf, strlen_b);
   while (clen & 3u) {
      uint8_t z = 0;
      append_bytes(&chunk, &clen, &ccap, &z, 1);
   }
   free(strbuf);
   *out_size = clen;
   return chunk;
}

static uint8_t *
wrap_shex_as_dxbc(const UINT *shader_code, size_t code_bytes,
                  const D3D12DDIARG_STAGE_IO_SIGNATURES *io,
                  size_t *out_size)
{
   size_t isgn_sz = 0, osgn_sz = 0;
   uint8_t *isgn = NULL, *osgn = NULL;
   if (io && io->pInputSignature)
      isgn = build_sig_chunk(io->pInputSignature, io->NumInputSignatureEntries,
                             &isgn_sz);
   if (io && io->pOutputSignature)
      osgn = build_sig_chunk(io->pOutputSignature, io->NumOutputSignatureEntries,
                             &osgn_sz);

   uint32_t num_chunks = 1u + (isgn ? 1u : 0u) + (osgn ? 1u : 0u);
   uint32_t header_sz = 32u + num_chunks * 4u;
   uint32_t off = header_sz;
   uint32_t chunk_offs[3];
   uint32_t ci = 0;

   if (isgn) { chunk_offs[ci++] = off; off += 8u + (uint32_t)isgn_sz; }
   if (osgn) { chunk_offs[ci++] = off; off += 8u + (uint32_t)osgn_sz; }
   chunk_offs[ci++] = off;
   off += 8u + (uint32_t)code_bytes;

   uint8_t *dxbc = (uint8_t *)calloc(1, off);
   if (!dxbc) {
      free(isgn);
      free(osgn);
      return NULL;
   }

   /* DXBC container header */
   memcpy(dxbc + 0, "DXBC", 4);
   /* bytes 4..19: MD5 hash (not checked by dxil-spirv) */
   uint32_t one = 1u;
   memcpy(dxbc + 20, &one, 4);
   memcpy(dxbc + 24, &off, 4);
   memcpy(dxbc + 28, &num_chunks, 4);
   for (uint32_t i = 0; i < num_chunks; i++)
      memcpy(dxbc + 32 + i * 4, &chunk_offs[i], 4);

   uint32_t pos = header_sz;
   if (isgn) {
      memcpy(dxbc + pos, "ISGN", 4);
      uint32_t sz32 = (uint32_t)isgn_sz;
      memcpy(dxbc + pos + 4, &sz32, 4);
      memcpy(dxbc + pos + 8, isgn, isgn_sz);
      pos += 8u + sz32;
   }
   if (osgn) {
      memcpy(dxbc + pos, "OSGN", 4);
      uint32_t sz32 = (uint32_t)osgn_sz;
      memcpy(dxbc + pos + 4, &sz32, 4);
      memcpy(dxbc + pos + 8, osgn, osgn_sz);
      pos += 8u + sz32;
   }
   memcpy(dxbc + pos, "SHEX", 4);
   uint32_t sz32 = (uint32_t)code_bytes;
   memcpy(dxbc + pos + 4, &sz32, 4);
   memcpy(dxbc + pos + 8, shader_code, code_bytes);

   free(isgn);
   free(osgn);
   *out_size = off;
   return dxbc;
}

/* =========================================================================
 * dxil-spirv Remapper Context (collects exact PSO bindings while compiling)
 * ========================================================================= */
struct remap_ctx {
   struct aurora_d3d12_pso *pso;
   const struct aurora_d3d12_rootsig *rs;
   VkShaderStageFlags stage_flag;
};

static bool
find_root_binding(const struct aurora_d3d12_rootsig *rs,
                  D3D12DDI_DESCRIPTOR_RANGE_TYPE range_type,
                  uint32_t space, uint32_t reg,
                  uint32_t *out_param_idx,
                  uint32_t *out_table_offset,
                  bool *out_is_push_const,
                  uint32_t *out_push_offset,
                  int32_t *out_static_sampler_idx)
{
   *out_param_idx = UINT32_MAX;
   *out_table_offset = UINT32_MAX;
   *out_is_push_const = false;
   *out_push_offset = 0;
   *out_static_sampler_idx = -1;

   if (!rs)
      return false;

   /* Static samplers first for SAMPLER lookups */
   if (range_type == D3D12DDI_DESCRIPTOR_RANGE_TYPE_SAMPLER) {
      for (uint32_t i = 0; i < rs->num_static_samplers; i++) {
         if (rs->static_samplers[i].RegisterSpace == space &&
             rs->static_samplers[i].ShaderRegister == reg) {
            *out_static_sampler_idx = (int32_t)i;
            return true;
         }
      }
   }

   for (uint32_t p = 0; p < rs->num_params; p++) {
      const struct aurora_d3d12_root_param *rp = &rs->params[p];
      if (rp->type == D3D12DDI_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS &&
          range_type == D3D12DDI_DESCRIPTOR_RANGE_TYPE_CBV &&
          rp->register_space == space && rp->shader_register == reg) {
         *out_param_idx = p;
         *out_is_push_const = true;
         *out_push_offset = rp->push_offset_dwords;
         return true;
      }
      if ((rp->type == D3D12DDI_ROOT_PARAMETER_TYPE_CBV &&
           range_type == D3D12DDI_DESCRIPTOR_RANGE_TYPE_CBV) ||
          (rp->type == D3D12DDI_ROOT_PARAMETER_TYPE_SRV &&
           range_type == D3D12DDI_DESCRIPTOR_RANGE_TYPE_SRV) ||
          (rp->type == D3D12DDI_ROOT_PARAMETER_TYPE_UAV &&
           range_type == D3D12DDI_DESCRIPTOR_RANGE_TYPE_UAV)) {
         if (rp->register_space == space && rp->shader_register == reg) {
            *out_param_idx = p;
            *out_table_offset = UINT32_MAX;
            return true;
         }
      }
      if (rp->type == D3D12DDI_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE) {
         uint32_t running_off = 0;
         for (uint32_t r = 0; r < rp->num_ranges; r++) {
            const D3D12DDI_DESCRIPTOR_RANGE_0013 *rng = &rp->ranges[r];
            uint32_t off = (rng->OffsetInDescriptorsFromTableStart == UINT32_MAX)
                              ? running_off
                              : rng->OffsetInDescriptorsFromTableStart;
            if (rng->RangeType == range_type &&
                rng->RegisterSpace == space &&
                reg >= rng->BaseShaderRegister &&
                (rng->NumDescriptors == UINT32_MAX ||
                 reg < rng->BaseShaderRegister + rng->NumDescriptors)) {
               *out_param_idx = p;
               *out_table_offset = off + (reg - rng->BaseShaderRegister);
               return true;
            }
            if (rng->NumDescriptors != UINT32_MAX)
               running_off = off + rng->NumDescriptors;
            else
               running_off = off + 1u;
         }
      }
   }
   return false;
}

static uint32_t
add_or_find_pso_binding(struct remap_ctx *ctx,
                        VkDescriptorType vk_type,
                        D3D12DDI_DESCRIPTOR_RANGE_TYPE range_type,
                        uint32_t space, uint32_t reg, uint32_t range_size,
                        uint32_t param_idx, uint32_t table_offset,
                        int32_t static_sampler_idx)
{
   struct aurora_d3d12_pso *pso = ctx->pso;
   for (uint32_t i = 0; i < pso->num_bindings; i++) {
      struct aurora_d3d12_pso_binding *b = &pso->bindings[i];
      if (b->range_type == (uint32_t)range_type &&
          b->reg_space == space && b->reg_index == reg &&
          b->vk_type == vk_type) {
         b->stages |= ctx->stage_flag;
         return b->vk_binding;
      }
   }
   if (pso->num_bindings >= AURORA_D3D12_MAX_PSO_BINDINGS)
      return 0;

   uint32_t idx = pso->num_bindings++;
   struct aurora_d3d12_pso_binding *b = &pso->bindings[idx];
   b->vk_binding = idx;
   b->vk_type = vk_type;
   b->count = (range_size == 0 || range_size > 64) ? 1u : range_size;
   b->root_param_idx = param_idx;
   b->table_offset = table_offset;
   b->static_sampler_idx = static_sampler_idx;
   b->reg_space = space;
   b->reg_index = reg;
   b->range_type = (uint32_t)range_type;
   b->stages = ctx->stage_flag;
   return b->vk_binding;
}

static dxil_spv_bool
remap_cbv_cb(void *userdata,
             const dxil_spv_d3d_binding *d3d,
             dxil_spv_cbv_vulkan_binding *vk)
{
   struct remap_ctx *ctx = (struct remap_ctx *)userdata;
   memset(vk, 0, sizeof(*vk));

   uint32_t p = UINT32_MAX, toff = UINT32_MAX, push_off = 0;
   bool is_push = false;
   int32_t ss = -1;
   find_root_binding(ctx->rs, D3D12DDI_DESCRIPTOR_RANGE_TYPE_CBV,
                     d3d->register_space, d3d->register_index,
                     &p, &toff, &is_push, &push_off, &ss);

   if (is_push) {
      vk->push_constant = DXIL_SPV_TRUE;
      vk->vulkan.push_constant.offset_in_words = push_off;
      return DXIL_SPV_TRUE;
   }

   uint32_t bind = add_or_find_pso_binding(
      ctx, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
      D3D12DDI_DESCRIPTOR_RANGE_TYPE_CBV,
      d3d->register_space, d3d->register_index, d3d->range_size,
      p, toff, -1);

   vk->push_constant = DXIL_SPV_FALSE;
   vk->vulkan.uniform_binding.set = 0;
   vk->vulkan.uniform_binding.binding = bind;
   vk->vulkan.uniform_binding.descriptor_type = DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_UBO;
   return DXIL_SPV_TRUE;
}

static dxil_spv_bool
remap_srv_cb(void *userdata,
             const dxil_spv_d3d_binding *d3d,
             dxil_spv_srv_vulkan_binding *vk)
{
   struct remap_ctx *ctx = (struct remap_ctx *)userdata;
   memset(vk, 0, sizeof(*vk));

   uint32_t p = UINT32_MAX, toff = UINT32_MAX, push_off = 0;
   bool is_push = false;
   int32_t ss = -1;
   find_root_binding(ctx->rs, D3D12DDI_DESCRIPTOR_RANGE_TYPE_SRV,
                     d3d->register_space, d3d->register_index,
                     &p, &toff, &is_push, &push_off, &ss);

   VkDescriptorType vkt = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
   dxil_spv_vulkan_descriptor_type ddt = DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_IDENTITY;
   if (d3d->kind == DXIL_SPV_RESOURCE_KIND_RAW_BUFFER ||
       d3d->kind == DXIL_SPV_RESOURCE_KIND_STRUCTURED_BUFFER) {
      vkt = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      ddt = DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_SSBO;
   } else if (d3d->kind == DXIL_SPV_RESOURCE_KIND_TYPED_BUFFER) {
      vkt = VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER;
      ddt = DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_TEXEL_BUFFER;
   }

   uint32_t bind = add_or_find_pso_binding(
      ctx, vkt, D3D12DDI_DESCRIPTOR_RANGE_TYPE_SRV,
      d3d->register_space, d3d->register_index, d3d->range_size,
      p, toff, -1);

   vk->buffer_binding.set = 0;
   vk->buffer_binding.binding = bind;
   vk->buffer_binding.descriptor_type = ddt;
   return DXIL_SPV_TRUE;
}

static dxil_spv_bool
remap_uav_cb(void *userdata,
             const dxil_spv_uav_d3d_binding *uav,
             dxil_spv_uav_vulkan_binding *vk)
{
   struct remap_ctx *ctx = (struct remap_ctx *)userdata;
   memset(vk, 0, sizeof(*vk));
   const dxil_spv_d3d_binding *d3d = &uav->d3d_binding;

   uint32_t p = UINT32_MAX, toff = UINT32_MAX, push_off = 0;
   bool is_push = false;
   int32_t ss = -1;
   find_root_binding(ctx->rs, D3D12DDI_DESCRIPTOR_RANGE_TYPE_UAV,
                     d3d->register_space, d3d->register_index,
                     &p, &toff, &is_push, &push_off, &ss);

   VkDescriptorType vkt = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
   dxil_spv_vulkan_descriptor_type ddt = DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_IDENTITY;
   if (d3d->kind == DXIL_SPV_RESOURCE_KIND_RAW_BUFFER ||
       d3d->kind == DXIL_SPV_RESOURCE_KIND_STRUCTURED_BUFFER) {
      vkt = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      ddt = DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_SSBO;
   } else if (d3d->kind == DXIL_SPV_RESOURCE_KIND_TYPED_BUFFER) {
      vkt = VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER;
      ddt = DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_TEXEL_BUFFER;
   }

   uint32_t bind = add_or_find_pso_binding(
      ctx, vkt, D3D12DDI_DESCRIPTOR_RANGE_TYPE_UAV,
      d3d->register_space, d3d->register_index, d3d->range_size,
      p, toff, -1);

   vk->buffer_binding.set = 0;
   vk->buffer_binding.binding = bind;
   vk->buffer_binding.descriptor_type = ddt;
   return DXIL_SPV_TRUE;
}

static dxil_spv_bool
remap_sampler_cb(void *userdata,
                 const dxil_spv_d3d_binding *d3d,
                 dxil_spv_vulkan_binding *vk)
{
   struct remap_ctx *ctx = (struct remap_ctx *)userdata;
   memset(vk, 0, sizeof(*vk));

   uint32_t p = UINT32_MAX, toff = UINT32_MAX, push_off = 0;
   bool is_push = false;
   int32_t ss = -1;
   find_root_binding(ctx->rs, D3D12DDI_DESCRIPTOR_RANGE_TYPE_SAMPLER,
                     d3d->register_space, d3d->register_index,
                     &p, &toff, &is_push, &push_off, &ss);

   uint32_t bind = add_or_find_pso_binding(
      ctx, VK_DESCRIPTOR_TYPE_SAMPLER,
      D3D12DDI_DESCRIPTOR_RANGE_TYPE_SAMPLER,
      d3d->register_space, d3d->register_index, d3d->range_size,
      p, toff, ss);

   vk->set = 0;
   vk->binding = bind;
   vk->descriptor_type = DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_IDENTITY;
   return DXIL_SPV_TRUE;
}

static void
dxil_spv_log_bridge(void *userdata, dxil_spv_log_level level, const char *msg)
{
   (void)userdata;
   if (level >= DXIL_SPV_LOG_LEVEL_WARN && msg)
      aurora_d3d12_log("dxil-spirv[%d]: %s", (int)level, msg);
}

static VkShaderModule
compile_shader_for_pso(struct aurora_d3d12_device *dev,
                       struct aurora_d3d12_pso *pso,
                       struct aurora_d3d12_shader *sh,
                       VkShaderStageFlags stage_flag)
{
   if (!dev || !dev->hk_ready || !sh || !sh->bytecode || sh->bytecode_size == 0)
      return VK_NULL_HANDLE;

   dxil_spv_begin_thread_allocator_context();
   dxil_spv_set_thread_log_callback(dxil_spv_log_bridge, NULL);

   dxil_spv_parsed_blob blob = NULL;
   dxil_spv_result r;
   if (sh->is_dxil) {
      r = dxil_spv_parse_dxil(sh->bytecode, sh->bytecode_size, &blob);
   } else {
      r = dxil_spv_parse_dxil_blob(sh->bytecode, sh->bytecode_size, &blob);
   }

   if (r != DXIL_SPV_SUCCESS || !blob) {
      aurora_d3d12_log("dxil_spv_parse failed r=%d is_dxil=%d size=%zu",
                       (int)r, sh->is_dxil ? 1 : 0, sh->bytecode_size);
      dxil_spv_end_thread_allocator_context();
      return VK_NULL_HANDLE;
   }

   dxil_spv_converter conv = NULL;
   r = dxil_spv_create_converter(blob, &conv);
   if (r != DXIL_SPV_SUCCESS || !conv) {
      aurora_d3d12_log("dxil_spv_create_converter failed r=%d", (int)r);
      dxil_spv_parsed_blob_free(blob);
      dxil_spv_end_thread_allocator_context();
      return VK_NULL_HANDLE;
   }

   struct remap_ctx rctx = {
      .pso = pso,
      .rs = pso->rootsig,
      .stage_flag = stage_flag,
   };
   dxil_spv_converter_set_cbv_remapper(conv, remap_cbv_cb, &rctx);
   dxil_spv_converter_set_srv_remapper(conv, remap_srv_cb, &rctx);
   dxil_spv_converter_set_uav_remapper(conv, remap_uav_cb, &rctx);
   dxil_spv_converter_set_sampler_remapper(conv, remap_sampler_cb, &rctx);

   if (pso->rootsig && pso->rootsig->push_constant_bytes > 0) {
      dxil_spv_converter_set_root_constant_word_count(
         conv, pso->rootsig->push_constant_bytes / 4u);
   }

   dxil_spv_option_scalar_block_layout opt_scalar = {
      .base = { DXIL_SPV_OPTION_SCALAR_BLOCK_LAYOUT },
      .supported = DXIL_SPV_TRUE,
      .supports_per_component_robustness = DXIL_SPV_FALSE,
   };
   dxil_spv_converter_add_option(conv, &opt_scalar.base);

   dxil_spv_option_shader_demote_to_helper opt_demote = {
      .base = { DXIL_SPV_OPTION_SHADER_DEMOTE_TO_HELPER },
      .supported = DXIL_SPV_TRUE,
   };
   dxil_spv_converter_add_option(conv, &opt_demote.base);

   dxil_spv_option_typed_uav_read_without_format opt_uav_rw = {
      .base = { DXIL_SPV_OPTION_TYPED_UAV_READ_WITHOUT_FORMAT },
      .supported = DXIL_SPV_TRUE,
   };
   dxil_spv_converter_add_option(conv, &opt_uav_rw.base);

   dxil_spv_option_ssbo_alignment opt_ssbo_align = {
      .base = { DXIL_SPV_OPTION_SSBO_ALIGNMENT },
      .alignment = 1,
   };
   dxil_spv_converter_add_option(conv, &opt_ssbo_align.base);

   r = dxil_spv_converter_run(conv);
   if (r != DXIL_SPV_SUCCESS) {
      aurora_d3d12_log("dxil_spv_converter_run failed r=%d stage=%d",
                       (int)r, (int)sh->stage);
      dxil_spv_converter_free(conv);
      dxil_spv_parsed_blob_free(blob);
      dxil_spv_end_thread_allocator_context();
      return VK_NULL_HANDLE;
   }

   dxil_spv_compiled_spirv spv = { 0 };
   r = dxil_spv_converter_get_compiled_spirv(conv, &spv);
   VkShaderModule mod = VK_NULL_HANDLE;
   if (r == DXIL_SPV_SUCCESS && spv.data && spv.size >= 20) {
      VkShaderModuleCreateInfo smci = {
         .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
         .codeSize = spv.size,
         .pCode = (const uint32_t *)spv.data,
      };
      VkResult vr = dev->vkt->CreateShaderModule(dev->vk_device, &smci, NULL,
                                                 &mod);
      if (vr != VK_SUCCESS)
         aurora_d3d12_log("CreateShaderModule failed vr=%d spv_size=%zu",
                          (int)vr, spv.size);
      else
         aurora_d3d12_log("Compiled shader stage=%d is_dxil=%d -> %zuB SPIR-V (bindings=%u)",
                          (int)sh->stage, sh->is_dxil ? 1 : 0, spv.size,
                          pso->num_bindings);
   }

   dxil_spv_converter_free(conv);
   dxil_spv_parsed_blob_free(blob);
   dxil_spv_end_thread_allocator_context();
   return mod;
}

/* =========================================================================
 * Blend / DepthStencil / Rasterizer / ElementLayout DDI State Objects
 * ========================================================================= */
static SIZE_T APIENTRY
aurora_d3d12_CalcPrivateElementLayoutSize(
   D3D12DDI_HDEVICE hDevice,
   CONST D3D12DDIARG_CREATEELEMENTLAYOUT_0010 *pArgs)
{
   (void)hDevice; (void)pArgs;
   return sizeof(struct aurora_d3d12_element_layout);
}

static VOID APIENTRY
aurora_d3d12_CreateElementLayout(
   D3D12DDI_HDEVICE hDevice,
   CONST D3D12DDIARG_CREATEELEMENTLAYOUT_0010 *pArgs,
   D3D12DDI_HELEMENTLAYOUT hLayout)
{
   (void)hDevice;
   struct aurora_d3d12_element_layout *el =
      (struct aurora_d3d12_element_layout *)hLayout.pDrvPrivate;
   if (!el || !pArgs) return;
   memset(el, 0, sizeof(*el));
   el->count = pArgs->NumElements;
   if (pArgs->NumElements > 0 && pArgs->pVertexElements) {
      el->elements = (D3D12DDIARG_INPUT_ELEMENT_DESC *)malloc(
         pArgs->NumElements * sizeof(*el->elements));
      if (el->elements)
         memcpy(el->elements, pArgs->pVertexElements,
                pArgs->NumElements * sizeof(*el->elements));
   }
}

static VOID APIENTRY
aurora_d3d12_DestroyElementLayout(D3D12DDI_HDEVICE hDevice,
                                  D3D12DDI_HELEMENTLAYOUT hLayout)
{
   (void)hDevice;
   struct aurora_d3d12_element_layout *el =
      (struct aurora_d3d12_element_layout *)hLayout.pDrvPrivate;
   if (el) { free(el->elements); el->elements = NULL; }
}

static SIZE_T APIENTRY
aurora_d3d12_CalcPrivateBlendStateSize(D3D12DDI_HDEVICE hDevice,
                                       CONST D3D12DDI_BLEND_DESC_0010 *pDesc)
{
   (void)hDevice; (void)pDesc;
   return sizeof(struct aurora_d3d12_blend_state);
}

static VOID APIENTRY
aurora_d3d12_CreateBlendState(D3D12DDI_HDEVICE hDevice,
                              CONST D3D12DDI_BLEND_DESC_0010 *pDesc,
                              D3D12DDI_HBLENDSTATE hState)
{
   (void)hDevice;
   struct aurora_d3d12_blend_state *bs =
      (struct aurora_d3d12_blend_state *)hState.pDrvPrivate;
   if (bs && pDesc) bs->desc = *pDesc;
}

static VOID APIENTRY
aurora_d3d12_DestroyBlendState(D3D12DDI_HDEVICE hDevice,
                               D3D12DDI_HBLENDSTATE hState)
{
   (void)hDevice; (void)hState;
}

static SIZE_T APIENTRY
aurora_d3d12_CalcPrivateDepthStencilStateSize(
   D3D12DDI_HDEVICE hDevice, CONST D3D12DDI_DEPTH_STENCIL_DESC_0025 *pDesc)
{
   (void)hDevice; (void)pDesc;
   return sizeof(struct aurora_d3d12_depth_stencil_state);
}

static VOID APIENTRY
aurora_d3d12_CreateDepthStencilState(
   D3D12DDI_HDEVICE hDevice,
   CONST D3D12DDI_DEPTH_STENCIL_DESC_0025 *pDesc,
   D3D12DDI_HDEPTHSTENCILSTATE hState)
{
   (void)hDevice;
   struct aurora_d3d12_depth_stencil_state *ds =
      (struct aurora_d3d12_depth_stencil_state *)hState.pDrvPrivate;
   if (ds && pDesc) ds->desc = *pDesc;
}

static VOID APIENTRY
aurora_d3d12_DestroyDepthStencilState(D3D12DDI_HDEVICE hDevice,
                                      D3D12DDI_HDEPTHSTENCILSTATE hState)
{
   (void)hDevice; (void)hState;
}

static SIZE_T APIENTRY
aurora_d3d12_CalcPrivateRasterizerStateSize(
   D3D12DDI_HDEVICE hDevice, CONST D3D12DDI_RASTERIZER_DESC_0010 *pDesc)
{
   (void)hDevice; (void)pDesc;
   return sizeof(struct aurora_d3d12_rasterizer_state);
}

static VOID APIENTRY
aurora_d3d12_CreateRasterizerState(D3D12DDI_HDEVICE hDevice,
                                   CONST D3D12DDI_RASTERIZER_DESC_0010 *pDesc,
                                   D3D12DDI_HRASTERIZERSTATE hState)
{
   (void)hDevice;
   struct aurora_d3d12_rasterizer_state *rs =
      (struct aurora_d3d12_rasterizer_state *)hState.pDrvPrivate;
   if (rs && pDesc) rs->desc = *pDesc;
}

static VOID APIENTRY
aurora_d3d12_DestroyRasterizerState(D3D12DDI_HDEVICE hDevice,
                                    D3D12DDI_HRASTERIZERSTATE hState)
{
   (void)hDevice; (void)hState;
}

/* =========================================================================
 * Root Signature (DDI 0013 / Version 1.1)
 * ========================================================================= */
static SIZE_T APIENTRY
aurora_d3d12_CalcPrivateRootSignatureSize(
   D3D12DDI_HDEVICE hDevice,
   CONST D3D12DDIARG_CREATE_ROOT_SIGNATURE_0013 *pArgs)
{
   (void)hDevice; (void)pArgs;
   return sizeof(struct aurora_d3d12_rootsig);
}

static HRESULT APIENTRY
aurora_d3d12_CreateRootSignature(
   D3D12DDI_HDEVICE hDevice,
   CONST D3D12DDIARG_CREATE_ROOT_SIGNATURE_0013 *pArgs,
   D3D12DDI_HROOTSIGNATURE hRootSig)
{
   struct aurora_d3d12_device *dev =
      (struct aurora_d3d12_device *)hDevice.pDrvPrivate;
   struct aurora_d3d12_rootsig *rs =
      (struct aurora_d3d12_rootsig *)hRootSig.pDrvPrivate;
   if (!dev || !rs || !pArgs || !pArgs->pRootSignature_1_1)
      return E_INVALIDARG;

   memset(rs, 0, sizeof(*rs));
   rs->dev = dev;

   const D3D12DDI_ROOT_SIGNATURE_0013 *desc = pArgs->pRootSignature_1_1;
   rs->flags = desc->Flags;
   rs->num_params = desc->NumParameters;

   uint32_t push_dwords = 0;
   if (desc->NumParameters > 0 && desc->pRootParameters) {
      rs->params = (struct aurora_d3d12_root_param *)calloc(
         desc->NumParameters, sizeof(*rs->params));
      if (!rs->params)
         return E_OUTOFMEMORY;

      for (uint32_t i = 0; i < desc->NumParameters; i++) {
         const D3D12DDI_ROOT_PARAMETER_0013 *sp = &desc->pRootParameters[i];
         struct aurora_d3d12_root_param *dp = &rs->params[i];
         dp->type = sp->ParameterType;
         dp->visibility = sp->ShaderVisibility;

         if (sp->ParameterType == D3D12DDI_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS) {
            dp->shader_register = sp->Constants.ShaderRegister;
            dp->register_space = sp->Constants.RegisterSpace;
            dp->num_32bit_values = sp->Constants.Num32BitValues;
            dp->push_offset_dwords = push_dwords;
            push_dwords += dp->num_32bit_values;
         } else if (sp->ParameterType == D3D12DDI_ROOT_PARAMETER_TYPE_CBV ||
                    sp->ParameterType == D3D12DDI_ROOT_PARAMETER_TYPE_SRV ||
                    sp->ParameterType == D3D12DDI_ROOT_PARAMETER_TYPE_UAV) {
            dp->shader_register = sp->Descriptor.ShaderRegister;
            dp->register_space = sp->Descriptor.RegisterSpace;
         } else if (sp->ParameterType ==
                    D3D12DDI_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE) {
            dp->num_ranges = sp->DescriptorTable.NumDescriptorRanges;
            if (dp->num_ranges > 0 && sp->DescriptorTable.pDescriptorRanges) {
               dp->ranges = (D3D12DDI_DESCRIPTOR_RANGE_0013 *)malloc(
                  dp->num_ranges * sizeof(*dp->ranges));
               if (dp->ranges)
                  memcpy(dp->ranges, sp->DescriptorTable.pDescriptorRanges,
                         dp->num_ranges * sizeof(*dp->ranges));
            }
         }
      }
   }
   rs->push_constant_bytes = push_dwords * 4u;

   rs->num_static_samplers = desc->NumStaticSamplers;
   if (desc->NumStaticSamplers > 0 && desc->pStaticSamplers) {
      rs->static_samplers = (D3D12DDI_STATIC_SAMPLER *)malloc(
         desc->NumStaticSamplers * sizeof(*rs->static_samplers));
      rs->static_vk_samplers = (VkSampler *)calloc(
         desc->NumStaticSamplers, sizeof(VkSampler));
      if (rs->static_samplers && rs->static_vk_samplers) {
         memcpy(rs->static_samplers, desc->pStaticSamplers,
                desc->NumStaticSamplers * sizeof(*rs->static_samplers));
         for (uint32_t i = 0; i < desc->NumStaticSamplers; i++) {
            const D3D12DDI_STATIC_SAMPLER *ss = &desc->pStaticSamplers[i];
            D3D12DDI_SAMPLER_DESC sd;
            memset(&sd, 0, sizeof(sd));
            sd.Filter = ss->Filter;
            sd.AddressU = ss->AddressU;
            sd.AddressV = ss->AddressV;
            sd.AddressW = ss->AddressW;
            sd.MipLODBias = ss->MipLODBias;
            sd.MaxAnisotropy = ss->MaxAnisotropy;
            sd.ComparisonFunc = ss->ComparisonFunc;
            sd.MinLOD = ss->MinLOD;
            sd.MaxLOD = ss->MaxLOD;
            if (ss->BorderColor == D3D12DDI_STATIC_BORDER_COLOR_OPAQUE_WHITE) {
               sd.BorderColor[0] = sd.BorderColor[1] =
                  sd.BorderColor[2] = sd.BorderColor[3] = 1.0f;
            } else if (ss->BorderColor == D3D12DDI_STATIC_BORDER_COLOR_OPAQUE_BLACK) {
               sd.BorderColor[3] = 1.0f;
            }
            rs->static_vk_samplers[i] = aurora_d3d12_create_vk_sampler(dev, &sd);
         }
      }
   }

   return S_OK;
}

static VOID APIENTRY
aurora_d3d12_DestroyRootSignature(D3D12DDI_HDEVICE hDevice,
                                  D3D12DDI_HROOTSIGNATURE hRootSig)
{
   struct aurora_d3d12_device *dev =
      (struct aurora_d3d12_device *)hDevice.pDrvPrivate;
   struct aurora_d3d12_rootsig *rs =
      (struct aurora_d3d12_rootsig *)hRootSig.pDrvPrivate;
   if (!rs) return;
   for (uint32_t i = 0; i < rs->num_params; i++)
      free(rs->params[i].ranges);
   free(rs->params);
   if (rs->static_vk_samplers && dev && dev->hk_ready && dev->vkt) {
      for (uint32_t i = 0; i < rs->num_static_samplers; i++) {
         if (rs->static_vk_samplers[i])
            dev->vkt->DestroySampler(dev->vk_device,
                                     rs->static_vk_samplers[i], NULL);
      }
   }
   free(rs->static_vk_samplers);
   free(rs->static_samplers);
   memset(rs, 0, sizeof(*rs));
}

/* =========================================================================
 * Shaders (SM 5.0/5.1 SHEX/SHDR + SM 6.0+ DXIL)
 * ========================================================================= */
static SIZE_T APIENTRY
aurora_d3d12_CalcPrivateShaderSize(
   D3D12DDI_HDEVICE hDevice,
   CONST D3D12DDIARG_CREATE_SHADER_0010 *pArgs)
{
   (void)hDevice; (void)pArgs;
   return sizeof(struct aurora_d3d12_shader);
}

static SIZE_T APIENTRY
aurora_d3d12_CalcPrivateGSSOSize(
   D3D12DDI_HDEVICE hDevice,
   CONST D3D12DDIARG_CREATE_GEOMETRY_SHADER_WITH_STREAM_OUTPUT_0010 *pArgs)
{
   (void)hDevice; (void)pArgs;
   return sizeof(struct aurora_d3d12_shader);
}

static void
create_shader_common(struct aurora_d3d12_device *dev,
                     enum aurora_d3d12_shader_stage stage,
                     CONST D3D12DDIARG_CREATE_SHADER_0010 *pArgs,
                     struct aurora_d3d12_shader *sh)
{
   if (!sh || !pArgs) return;
   memset(sh, 0, sizeof(*sh));
   sh->dev = dev;
   sh->stage = stage;

   const UINT *code = pArgs->pShaderCode;
   if (!code) return;

   /* Detect bytecode layout passed by D3D12Core.dll:
    *   Case A: Full 'DXBC' container (code[0] == 0x43425844, total size code[6])
    *   Case B: Raw DXIL program header (code[2] == 0x4C495844 'DXIL',
    *           bitcode at (uint8_t *)&code[2] + code[4], length code[5])
    *   Case C: Raw SM 5.0/5.1 SHEX/SHDR token stream (length in dwords = code[1])
    */
   if (code[0] == 0x43425844u) {
      size_t sz = (size_t)code[6];
      sh->is_dxil = false;
      sh->bytecode = malloc(sz);
      if (sh->bytecode) {
         memcpy(sh->bytecode, code, sz);
         sh->bytecode_size = sz;
      }
      aurora_d3d12_log("CreateShader stage=%d DXBC container sz=%zu",
                       (int)stage, sz);
   } else if (code[2] == 0x4C495844u) {
      uint32_t bc_off = code[4];
      uint32_t bc_sz = code[5];
      const uint8_t *bc_ptr = (const uint8_t *)&code[2] + bc_off;
      sh->is_dxil = true;
      sh->bytecode = malloc(bc_sz);
      if (sh->bytecode) {
         memcpy(sh->bytecode, bc_ptr, bc_sz);
         sh->bytecode_size = bc_sz;
      }
      aurora_d3d12_log("CreateShader stage=%d raw DXIL hdr_ver=0x%x bc_sz=%u",
                       (int)stage, code[0], bc_sz);
   } else {
      size_t code_bytes = (size_t)code[1] * 4u;
      sh->is_dxil = false;
      sh->bytecode = wrap_shex_as_dxbc(code, code_bytes,
                                       pArgs->IOSignatures.Standard,
                                       &sh->bytecode_size);
      aurora_d3d12_log("CreateShader stage=%d raw SHEX ver=0x%x dwords=%u -> dxbc=%zu",
                       (int)stage, code[0], code[1], sh->bytecode_size);
   }
}

static VOID APIENTRY
aurora_d3d12_CreateVertexShader(D3D12DDI_HDEVICE hDevice,
                                CONST D3D12DDIARG_CREATE_SHADER_0010 *pArgs,
                                D3D12DDI_HSHADER hShader)
{
   create_shader_common((struct aurora_d3d12_device *)hDevice.pDrvPrivate,
                        AURORA_STAGE_VS, pArgs,
                        (struct aurora_d3d12_shader *)hShader.pDrvPrivate);
}

static VOID APIENTRY
aurora_d3d12_CreatePixelShader(D3D12DDI_HDEVICE hDevice,
                               CONST D3D12DDIARG_CREATE_SHADER_0010 *pArgs,
                               D3D12DDI_HSHADER hShader)
{
   create_shader_common((struct aurora_d3d12_device *)hDevice.pDrvPrivate,
                        AURORA_STAGE_PS, pArgs,
                        (struct aurora_d3d12_shader *)hShader.pDrvPrivate);
}

static VOID APIENTRY
aurora_d3d12_CreateGeometryShader(D3D12DDI_HDEVICE hDevice,
                                  CONST D3D12DDIARG_CREATE_SHADER_0010 *pArgs,
                                  D3D12DDI_HSHADER hShader)
{
   create_shader_common((struct aurora_d3d12_device *)hDevice.pDrvPrivate,
                        AURORA_STAGE_GS, pArgs,
                        (struct aurora_d3d12_shader *)hShader.pDrvPrivate);
}

static VOID APIENTRY
aurora_d3d12_CreateComputeShader(D3D12DDI_HDEVICE hDevice,
                                 CONST D3D12DDIARG_CREATE_SHADER_0010 *pArgs,
                                 D3D12DDI_HSHADER hShader)
{
   create_shader_common((struct aurora_d3d12_device *)hDevice.pDrvPrivate,
                        AURORA_STAGE_CS, pArgs,
                        (struct aurora_d3d12_shader *)hShader.pDrvPrivate);
}

static VOID APIENTRY
aurora_d3d12_CreateHullShader(D3D12DDI_HDEVICE hDevice,
                              CONST D3D12DDIARG_CREATE_SHADER_0010 *pArgs,
                              D3D12DDI_HSHADER hShader)
{
   create_shader_common((struct aurora_d3d12_device *)hDevice.pDrvPrivate,
                        AURORA_STAGE_HS, pArgs,
                        (struct aurora_d3d12_shader *)hShader.pDrvPrivate);
}

static VOID APIENTRY
aurora_d3d12_CreateDomainShader(D3D12DDI_HDEVICE hDevice,
                                CONST D3D12DDIARG_CREATE_SHADER_0010 *pArgs,
                                D3D12DDI_HSHADER hShader)
{
   create_shader_common((struct aurora_d3d12_device *)hDevice.pDrvPrivate,
                        AURORA_STAGE_DS, pArgs,
                        (struct aurora_d3d12_shader *)hShader.pDrvPrivate);
}

static VOID APIENTRY
aurora_d3d12_CreateGSSO(
   D3D12DDI_HDEVICE hDevice,
   CONST D3D12DDIARG_CREATE_GEOMETRY_SHADER_WITH_STREAM_OUTPUT_0010 *pArgs,
   D3D12DDI_HSHADER hShader)
{
   (void)hDevice; (void)pArgs;
   struct aurora_d3d12_shader *sh =
      (struct aurora_d3d12_shader *)hShader.pDrvPrivate;
   if (sh) memset(sh, 0, sizeof(*sh));
}

static VOID APIENTRY
aurora_d3d12_DestroyShader(D3D12DDI_HDEVICE hDevice, D3D12DDI_HSHADER hShader)
{
   (void)hDevice;
   struct aurora_d3d12_shader *sh =
      (struct aurora_d3d12_shader *)hShader.pDrvPrivate;
   if (!sh) return;
   free(sh->bytecode);
   sh->bytecode = NULL;
}

/* =========================================================================
 * Pipeline State Objects (Compute & Graphics)
 * ========================================================================= */
static VkBlendFactor
conv_blend_factor(D3D12DDI_BLEND b)
{
   switch (b) {
   case D3D12DDI_BLEND_ZERO: return VK_BLEND_FACTOR_ZERO;
   case D3D12DDI_BLEND_ONE: return VK_BLEND_FACTOR_ONE;
   case D3D12DDI_BLEND_SRC_COLOR: return VK_BLEND_FACTOR_SRC_COLOR;
   case D3D12DDI_BLEND_INV_SRC_COLOR: return VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR;
   case D3D12DDI_BLEND_SRC_ALPHA: return VK_BLEND_FACTOR_SRC_ALPHA;
   case D3D12DDI_BLEND_INV_SRC_ALPHA: return VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
   case D3D12DDI_BLEND_DEST_ALPHA: return VK_BLEND_FACTOR_DST_ALPHA;
   case D3D12DDI_BLEND_INV_DEST_ALPHA: return VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA;
   case D3D12DDI_BLEND_DEST_COLOR: return VK_BLEND_FACTOR_DST_COLOR;
   case D3D12DDI_BLEND_INV_DEST_COLOR: return VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR;
   case D3D12DDI_BLEND_SRC_ALPHASAT: return VK_BLEND_FACTOR_SRC_ALPHA_SATURATE;
   case D3D12DDI_BLEND_BLEND_FACTOR: return VK_BLEND_FACTOR_CONSTANT_COLOR;
   case D3D12DDI_BLEND_INVBLEND_FACTOR: return VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR;
   case D3D12DDI_BLEND_SRC1_COLOR: return VK_BLEND_FACTOR_SRC1_COLOR;
   case D3D12DDI_BLEND_INV_SRC1_COLOR: return VK_BLEND_FACTOR_ONE_MINUS_SRC1_COLOR;
   case D3D12DDI_BLEND_SRC1_ALPHA: return VK_BLEND_FACTOR_SRC1_ALPHA;
   case D3D12DDI_BLEND_INV_SRC1_ALPHA: return VK_BLEND_FACTOR_ONE_MINUS_SRC1_ALPHA;
   default: return VK_BLEND_FACTOR_ONE;
   }
}

static VkBlendOp
conv_blend_op(D3D12DDI_BLEND_OP op)
{
   switch (op) {
   case D3D12DDI_BLEND_OP_ADD: return VK_BLEND_OP_ADD;
   case D3D12DDI_BLEND_OP_SUBTRACT: return VK_BLEND_OP_SUBTRACT;
   case D3D12DDI_BLEND_OP_REV_SUBTRACT: return VK_BLEND_OP_REVERSE_SUBTRACT;
   case D3D12DDI_BLEND_OP_MIN: return VK_BLEND_OP_MIN;
   case D3D12DDI_BLEND_OP_MAX: return VK_BLEND_OP_MAX;
   default: return VK_BLEND_OP_ADD;
   }
}

static VkCompareOp
conv_cmp_op(D3D12DDI_COMPARISON_FUNC f)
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
   default: return VK_COMPARE_OP_LESS;
   }
}

static VkStencilOp
conv_stencil_op(D3D12DDI_STENCIL_OP op)
{
   switch (op) {
   case D3D12DDI_STENCIL_OP_KEEP: return VK_STENCIL_OP_KEEP;
   case D3D12DDI_STENCIL_OP_ZERO: return VK_STENCIL_OP_ZERO;
   case D3D12DDI_STENCIL_OP_REPLACE: return VK_STENCIL_OP_REPLACE;
   case D3D12DDI_STENCIL_OP_INCR_SAT: return VK_STENCIL_OP_INCREMENT_AND_CLAMP;
   case D3D12DDI_STENCIL_OP_DECR_SAT: return VK_STENCIL_OP_DECREMENT_AND_CLAMP;
   case D3D12DDI_STENCIL_OP_INVERT: return VK_STENCIL_OP_INVERT;
   case D3D12DDI_STENCIL_OP_INCR: return VK_STENCIL_OP_INCREMENT_AND_WRAP;
   case D3D12DDI_STENCIL_OP_DECR: return VK_STENCIL_OP_DECREMENT_AND_WRAP;
   default: return VK_STENCIL_OP_KEEP;
   }
}

static bool
build_pso_layout(struct aurora_d3d12_device *dev, struct aurora_d3d12_pso *pso)
{
   VkDescriptorSetLayoutBinding vkb[AURORA_D3D12_MAX_PSO_BINDINGS];
   for (uint32_t i = 0; i < pso->num_bindings; i++) {
      vkb[i].binding = pso->bindings[i].vk_binding;
      vkb[i].descriptorType = pso->bindings[i].vk_type;
      vkb[i].descriptorCount = pso->bindings[i].count;
      vkb[i].stageFlags = pso->bindings[i].stages;
      vkb[i].pImmutableSamplers = NULL;
   }

   VkDescriptorSetLayoutCreateInfo dsl_ci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = pso->num_bindings,
      .pBindings = pso->num_bindings ? vkb : NULL,
   };
   if (dev->vkt->CreateDescriptorSetLayout(dev->vk_device, &dsl_ci, NULL,
                                           &pso->vk_dsl) != VK_SUCCESS)
      return false;

   VkPushConstantRange pcr = {
      .stageFlags = pso->is_compute ? VK_SHADER_STAGE_COMPUTE_BIT
                                    : VK_SHADER_STAGE_ALL_GRAPHICS,
      .offset = 0,
      .size = pso->push_constant_bytes,
   };
   VkPipelineLayoutCreateInfo pl_ci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1,
      .pSetLayouts = &pso->vk_dsl,
      .pushConstantRangeCount = pso->push_constant_bytes ? 1u : 0u,
      .pPushConstantRanges = pso->push_constant_bytes ? &pcr : NULL,
   };
   return dev->vkt->CreatePipelineLayout(dev->vk_device, &pl_ci, NULL,
                                         &pso->vk_layout) == VK_SUCCESS;
}

static SIZE_T APIENTRY
aurora_d3d12_CalcPrivatePipelineStateSize(
   D3D12DDI_HDEVICE hDevice,
   CONST D3D12DDIARG_CREATE_PIPELINE_STATE_0010 *pArgs)
{
   (void)hDevice; (void)pArgs;
   return sizeof(struct aurora_d3d12_pso);
}

static HRESULT APIENTRY
aurora_d3d12_CreatePipelineState(
   D3D12DDI_HDEVICE hDevice,
   CONST D3D12DDIARG_CREATE_PIPELINE_STATE_0010 *pArgs,
   D3D12DDI_HPIPELINESTATE hPSO,
   D3D12DDI_HRTPIPELINESTATE hRTPSO)
{
   (void)hRTPSO;
   struct aurora_d3d12_device *dev =
      (struct aurora_d3d12_device *)hDevice.pDrvPrivate;
   struct aurora_d3d12_pso *pso =
      (struct aurora_d3d12_pso *)hPSO.pDrvPrivate;
   if (!dev || !pso || !pArgs)
      return E_INVALIDARG;

   memset(pso, 0, sizeof(*pso));
   pso->dev = dev;
   pso->rootsig = (struct aurora_d3d12_rootsig *)pArgs->hRootSignature.pDrvPrivate;
   pso->cs = (struct aurora_d3d12_shader *)pArgs->hComputeShader.pDrvPrivate;
   pso->vs = (struct aurora_d3d12_shader *)pArgs->hVertexShader.pDrvPrivate;
   pso->ps = (struct aurora_d3d12_shader *)pArgs->hPixelShader.pDrvPrivate;
   pso->input_layout =
      (struct aurora_d3d12_element_layout *)pArgs->hElementLayout.pDrvPrivate;
   pso->blend =
      (struct aurora_d3d12_blend_state *)pArgs->hBlendState.pDrvPrivate;
   pso->ds =
      (struct aurora_d3d12_depth_stencil_state *)pArgs->hDepthStencilState.pDrvPrivate;
   pso->rast =
      (struct aurora_d3d12_rasterizer_state *)pArgs->hRasterizerState.pDrvPrivate;
   pso->topology_type = pArgs->PrimitiveTopologyType;
   pso->num_rtvs = pArgs->NumRenderTargets <= AURORA_D3D12_MAX_RTVS
                      ? pArgs->NumRenderTargets : AURORA_D3D12_MAX_RTVS;
   for (uint32_t i = 0; i < pso->num_rtvs; i++)
      pso->rtv_formats[i] = pArgs->RTVFormats[i];
   pso->dsv_format = pArgs->DSVFormat;
   pso->sample_count = pArgs->SampleDesc.Count ? pArgs->SampleDesc.Count : 1u;
   pso->sample_mask = pArgs->SampleMask;
   pso->push_constant_bytes = pso->rootsig ? pso->rootsig->push_constant_bytes : 0;

   if (!dev->hk_ready)
      return S_OK;

   if (pso->cs) {
      pso->is_compute = true;
      pso->vk_cs = compile_shader_for_pso(dev, pso, pso->cs,
                                          VK_SHADER_STAGE_COMPUTE_BIT);
      if (!pso->vk_cs)
         return E_FAIL;
      if (!build_pso_layout(dev, pso))
         return E_OUTOFMEMORY;

      VkComputePipelineCreateInfo cpci = {
         .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
         .stage = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT,
            .module = pso->vk_cs,
            .pName = "main",
         },
         .layout = pso->vk_layout,
      };
      VkResult vr = dev->vkt->CreateComputePipelines(
         dev->vk_device, dev->pipeline_cache, 1, &cpci, NULL, &pso->vk_pipeline);
      if (vr != VK_SUCCESS) {
         aurora_d3d12_log("CreateComputePipelines failed vr=%d", (int)vr);
         return E_FAIL;
      }
      aurora_d3d12_log("Created Compute PSO=%p bindings=%u push=%uB",
                       pso, pso->num_bindings, pso->push_constant_bytes);
      return S_OK;
   }

   /* Graphics PSO */
   pso->is_compute = false;
   VkPipelineShaderStageCreateInfo stages[2];
   uint32_t stage_count = 0;

   if (pso->vs) {
      pso->vk_vs = compile_shader_for_pso(dev, pso, pso->vs,
                                          VK_SHADER_STAGE_VERTEX_BIT);
      if (!pso->vk_vs)
         return E_FAIL;
      stages[stage_count++] = (VkPipelineShaderStageCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_VERTEX_BIT,
         .module = pso->vk_vs,
         .pName = "main",
      };
   }
   if (pso->ps) {
      pso->vk_ps = compile_shader_for_pso(dev, pso, pso->ps,
                                          VK_SHADER_STAGE_FRAGMENT_BIT);
      if (!pso->vk_ps)
         return E_FAIL;
      stages[stage_count++] = (VkPipelineShaderStageCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
         .module = pso->vk_ps,
         .pName = "main",
      };
   }

   if (stage_count == 0)
      return E_INVALIDARG;

   if (!build_pso_layout(dev, pso))
      return E_OUTOFMEMORY;

   /* Vertex input */
   VkVertexInputBindingDescription vbinds[AURORA_D3D12_MAX_VBS];
   VkVertexInputAttributeDescription vattrs[32];
   uint32_t vbind_count = 0, vattr_count = 0;
   bool slot_seen[AURORA_D3D12_MAX_VBS] = { false };

   if (pso->input_layout) {
      uint32_t n = pso->input_layout->count < 32 ? pso->input_layout->count : 32;
      for (uint32_t i = 0; i < n; i++) {
         const D3D12DDIARG_INPUT_ELEMENT_DESC *e =
            &pso->input_layout->elements[i];
         if (e->InputSlot >= AURORA_D3D12_MAX_VBS)
            continue;
         if (!slot_seen[e->InputSlot]) {
            slot_seen[e->InputSlot] = true;
            vbinds[vbind_count++] = (VkVertexInputBindingDescription){
               .binding = e->InputSlot,
               .stride = 0, /* set dynamically via CmdBindVertexBuffers2 */
               .inputRate = (e->InputSlotClass ==
                             D3D12DDI_INPUT_CLASSIFICIATION_PER_INSTANCE_DATA)
                               ? VK_VERTEX_INPUT_RATE_INSTANCE
                               : VK_VERTEX_INPUT_RATE_VERTEX,
            };
         }
         vattrs[vattr_count++] = (VkVertexInputAttributeDescription){
            .location = e->InputRegister,
            .binding = e->InputSlot,
            .format = aurora_d3d12_dxgi_to_vk_format(e->Format),
            .offset = e->AlignedByteOffset,
         };
      }
   }

   VkPipelineVertexInputStateCreateInfo vi = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
      .vertexBindingDescriptionCount = vbind_count,
      .pVertexBindingDescriptions = vbind_count ? vbinds : NULL,
      .vertexAttributeDescriptionCount = vattr_count,
      .pVertexAttributeDescriptions = vattr_count ? vattrs : NULL,
   };

   VkPrimitiveTopology topo = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
   if (pso->topology_type == D3D12DDI_PRIMITIVE_TOPOLOGY_TYPE_POINT)
      topo = VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
   else if (pso->topology_type == D3D12DDI_PRIMITIVE_TOPOLOGY_TYPE_LINE)
      topo = VK_PRIMITIVE_TOPOLOGY_LINE_LIST;

   VkPipelineInputAssemblyStateCreateInfo ia = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
      .topology = topo,
      .primitiveRestartEnable = VK_FALSE,
   };

   VkPipelineViewportStateCreateInfo vp = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
      .viewportCount = 1,
      .scissorCount = 1,
   };

   VkCullModeFlags cull = VK_CULL_MODE_BACK_BIT;
   VkPolygonMode poly = VK_POLYGON_MODE_FILL;
   VkFrontFace front = VK_FRONT_FACE_CLOCKWISE;
   VkBool32 depth_clamp = VK_FALSE;
   if (pso->rast) {
      if (pso->rast->desc.CullMode == D3D12DDI_CULL_MODE_NONE)
         cull = VK_CULL_MODE_NONE;
      else if (pso->rast->desc.CullMode == D3D12DDI_CULL_MODE_FRONT)
         cull = VK_CULL_MODE_FRONT_BIT;
      if (pso->rast->desc.FillMode == D3D12DDI_FILL_MODE_WIREFRAME)
         poly = VK_POLYGON_MODE_LINE;
      if (pso->rast->desc.FrontCounterClockwise)
         front = VK_FRONT_FACE_COUNTER_CLOCKWISE;
      depth_clamp = !pso->rast->desc.DepthClipEnable ? VK_TRUE : VK_FALSE;
   }
   VkPipelineRasterizationStateCreateInfo rs_ci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
      .depthClampEnable = depth_clamp,
      .polygonMode = poly,
      .cullMode = cull,
      .frontFace = front,
      .lineWidth = 1.0f,
   };

   VkPipelineMultisampleStateCreateInfo ms = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
      .rasterizationSamples = (VkSampleCountFlagBits)pso->sample_count,
      .alphaToCoverageEnable = (pso->blend && pso->blend->desc.AlphaToCoverageEnable)
                                  ? VK_TRUE : VK_FALSE,
   };

   VkPipelineDepthStencilStateCreateInfo ds_ci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
   };
   if (pso->ds) {
      const D3D12DDI_DEPTH_STENCIL_DESC_0025 *d = &pso->ds->desc;
      ds_ci.depthTestEnable = d->DepthEnable ? VK_TRUE : VK_FALSE;
      ds_ci.depthWriteEnable =
         (d->DepthWriteMask == D3D12DDI_DEPTH_WRITE_MASK_ALL) ? VK_TRUE : VK_FALSE;
      ds_ci.depthCompareOp = conv_cmp_op(d->DepthFunc);
      ds_ci.depthBoundsTestEnable = d->DepthBoundsTestEnable ? VK_TRUE : VK_FALSE;
      ds_ci.stencilTestEnable = d->StencilEnable ? VK_TRUE : VK_FALSE;
      ds_ci.front.failOp = conv_stencil_op(d->FrontFace.StencilFailOp);
      ds_ci.front.depthFailOp = conv_stencil_op(d->FrontFace.StencilDepthFailOp);
      ds_ci.front.passOp = conv_stencil_op(d->FrontFace.StencilPassOp);
      ds_ci.front.compareOp = conv_cmp_op(d->FrontFace.StencilFunc);
      ds_ci.front.compareMask = d->StencilReadMask;
      ds_ci.front.writeMask = d->StencilWriteMask;
      ds_ci.back.failOp = conv_stencil_op(d->BackFace.StencilFailOp);
      ds_ci.back.depthFailOp = conv_stencil_op(d->BackFace.StencilDepthFailOp);
      ds_ci.back.passOp = conv_stencil_op(d->BackFace.StencilPassOp);
      ds_ci.back.compareOp = conv_cmp_op(d->BackFace.StencilFunc);
      ds_ci.back.compareMask = d->StencilReadMask;
      ds_ci.back.writeMask = d->StencilWriteMask;
   }

   VkPipelineColorBlendAttachmentState cb_att[AURORA_D3D12_MAX_RTVS];
   memset(cb_att, 0, sizeof(cb_att));
   for (uint32_t i = 0; i < pso->num_rtvs; i++) {
      const D3D12DDI_RENDER_TARGET_BLEND_DESC *rt = NULL;
      if (pso->blend) {
         uint32_t idx = pso->blend->desc.IndependentBlendEnable ? i : 0;
         rt = &pso->blend->desc.RenderTarget[idx];
      }
      if (rt) {
         cb_att[i].blendEnable = rt->BlendEnable ? VK_TRUE : VK_FALSE;
         cb_att[i].srcColorBlendFactor = conv_blend_factor(rt->SrcBlend);
         cb_att[i].dstColorBlendFactor = conv_blend_factor(rt->DestBlend);
         cb_att[i].colorBlendOp = conv_blend_op(rt->BlendOp);
         cb_att[i].srcAlphaBlendFactor = conv_blend_factor(rt->SrcBlendAlpha);
         cb_att[i].dstAlphaBlendFactor = conv_blend_factor(rt->DestBlendAlpha);
         cb_att[i].alphaBlendOp = conv_blend_op(rt->BlendOpAlpha);
         cb_att[i].colorWriteMask = rt->RenderTargetWriteMask & 0xFu;
      } else {
         cb_att[i].colorWriteMask = 0xFu;
      }
   }
   VkPipelineColorBlendStateCreateInfo cb = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
      .attachmentCount = pso->num_rtvs,
      .pAttachments = pso->num_rtvs ? cb_att : NULL,
   };

   static const VkDynamicState dyn_states[] = {
      VK_DYNAMIC_STATE_VIEWPORT,
      VK_DYNAMIC_STATE_SCISSOR,
      VK_DYNAMIC_STATE_BLEND_CONSTANTS,
      VK_DYNAMIC_STATE_STENCIL_REFERENCE,
      VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY,
      VK_DYNAMIC_STATE_VERTEX_INPUT_BINDING_STRIDE,
   };
   VkPipelineDynamicStateCreateInfo dyn = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
      .dynamicStateCount = (uint32_t)(sizeof(dyn_states) / sizeof(dyn_states[0])),
      .pDynamicStates = dyn_states,
   };

   VkFormat color_fmts[AURORA_D3D12_MAX_RTVS];
   for (uint32_t i = 0; i < pso->num_rtvs; i++)
      color_fmts[i] = aurora_d3d12_dxgi_to_vk_format(pso->rtv_formats[i]);
   VkFormat ds_fmt = aurora_d3d12_dxgi_to_vk_format(pso->dsv_format);

   VkPipelineRenderingCreateInfo rend_ci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
      .colorAttachmentCount = pso->num_rtvs,
      .pColorAttachmentFormats = pso->num_rtvs ? color_fmts : NULL,
      .depthAttachmentFormat = ds_fmt,
      .stencilAttachmentFormat = (ds_fmt == VK_FORMAT_D24_UNORM_S8_UINT ||
                                  ds_fmt == VK_FORMAT_D32_SFLOAT_S8_UINT)
                                    ? ds_fmt : VK_FORMAT_UNDEFINED,
   };

   VkGraphicsPipelineCreateInfo gpci = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = &rend_ci,
      .stageCount = stage_count,
      .pStages = stages,
      .pVertexInputState = &vi,
      .pInputAssemblyState = &ia,
      .pViewportState = &vp,
      .pRasterizationState = &rs_ci,
      .pMultisampleState = &ms,
      .pDepthStencilState = &ds_ci,
      .pColorBlendState = &cb,
      .pDynamicState = &dyn,
      .layout = pso->vk_layout,
   };

   VkResult vr = dev->vkt->CreateGraphicsPipelines(
      dev->vk_device, dev->pipeline_cache, 1, &gpci, NULL, &pso->vk_pipeline);
   if (vr != VK_SUCCESS) {
      aurora_d3d12_log("CreateGraphicsPipelines failed vr=%d rtvs=%u",
                       (int)vr, pso->num_rtvs);
      return E_FAIL;
   }
   aurora_d3d12_log("Created Graphics PSO=%p rtvs=%u bindings=%u push=%uB",
                    pso, pso->num_rtvs, pso->num_bindings,
                    pso->push_constant_bytes);
   return S_OK;
}

static VOID APIENTRY
aurora_d3d12_DestroyPipelineState(D3D12DDI_HDEVICE hDevice,
                                  D3D12DDI_HPIPELINESTATE hPSO)
{
   struct aurora_d3d12_device *dev =
      (struct aurora_d3d12_device *)hDevice.pDrvPrivate;
   struct aurora_d3d12_pso *pso =
      (struct aurora_d3d12_pso *)hPSO.pDrvPrivate;
   if (!pso || !dev || !dev->hk_ready || !dev->vkt)
      return;
   if (pso->vk_pipeline)
      dev->vkt->DestroyPipeline(dev->vk_device, pso->vk_pipeline, NULL);
   if (pso->vk_layout)
      dev->vkt->DestroyPipelineLayout(dev->vk_device, pso->vk_layout, NULL);
   if (pso->vk_dsl)
      dev->vkt->DestroyDescriptorSetLayout(dev->vk_device, pso->vk_dsl, NULL);
   if (pso->vk_cs)
      dev->vkt->DestroyShaderModule(dev->vk_device, pso->vk_cs, NULL);
   if (pso->vk_vs)
      dev->vkt->DestroyShaderModule(dev->vk_device, pso->vk_vs, NULL);
   if (pso->vk_ps)
      dev->vkt->DestroyShaderModule(dev->vk_device, pso->vk_ps, NULL);
   memset(pso, 0, sizeof(*pso));
}

/* =========================================================================
 * Pipeline Library (minimal valid implementation)
 * ========================================================================= */
static SIZE_T APIENTRY
aurora_d3d12_CalcPrivatePipelineLibrarySize(
   D3D12DDI_HDEVICE hDevice,
   CONST D3D12DDIARG_CREATE_PIPELINE_LIBRARY_0010 *pArgs)
{
   (void)hDevice; (void)pArgs;
   return 16;
}

static HRESULT APIENTRY
aurora_d3d12_CreatePipelineLibrary(
   D3D12DDI_HDEVICE hDevice,
   CONST D3D12DDIARG_CREATE_PIPELINE_LIBRARY_0010 *pArgs,
   D3D12DDI_HPIPELINELIBRARY hLib)
{
   (void)hDevice; (void)pArgs; (void)hLib;
   return S_OK;
}

static VOID APIENTRY
aurora_d3d12_DestroyPipelineLibrary(D3D12DDI_HDEVICE hDevice,
                                    D3D12DDI_HPIPELINELIBRARY hLib)
{
   (void)hDevice; (void)hLib;
}

static HRESULT APIENTRY
aurora_d3d12_AddPipelineStateToLibrary(D3D12DDI_HDEVICE hDevice,
                                       D3D12DDI_HPIPELINELIBRARY hLib,
                                       D3D12DDI_HPIPELINESTATE hPSO,
                                       UINT PipelineIndex)
{
   (void)hDevice; (void)hLib; (void)hPSO; (void)PipelineIndex;
   return S_OK;
}

static SIZE_T APIENTRY
aurora_d3d12_CalcSerializedLibrarySize(D3D12DDI_HDEVICE hDevice,
                                       D3D12DDI_HPIPELINELIBRARY hLib)
{
   (void)hDevice; (void)hLib;
   return 16;
}

static HRESULT APIENTRY
aurora_d3d12_SerializeLibrary(D3D12DDI_HDEVICE hDevice,
                              D3D12DDI_HPIPELINELIBRARY hLib,
                              VOID *pBlob)
{
   (void)hDevice; (void)hLib;
   if (pBlob) memset(pBlob, 0, 16);
   return S_OK;
}

void
aurora_d3d12_fill_shader_pso_funcs(D3D12DDI_DEVICE_FUNCS_CORE_0025 *f)
{
   f->pfnCalcPrivateElementLayoutSize = aurora_d3d12_CalcPrivateElementLayoutSize;
   f->pfnCreateElementLayout = aurora_d3d12_CreateElementLayout;
   f->pfnDestroyElementLayout = aurora_d3d12_DestroyElementLayout;

   f->pfnCalcPrivateBlendStateSize = aurora_d3d12_CalcPrivateBlendStateSize;
   f->pfnCreateBlendState = aurora_d3d12_CreateBlendState;
   f->pfnDestroyBlendState = aurora_d3d12_DestroyBlendState;

   f->pfnCalcPrivateDepthStencilStateSize =
      aurora_d3d12_CalcPrivateDepthStencilStateSize;
   f->pfnCreateDepthStencilState = aurora_d3d12_CreateDepthStencilState;
   f->pfnDestroyDepthStencilState = aurora_d3d12_DestroyDepthStencilState;

   f->pfnCalcPrivateRasterizerStateSize =
      aurora_d3d12_CalcPrivateRasterizerStateSize;
   f->pfnCreateRasterizerState = aurora_d3d12_CreateRasterizerState;
   f->pfnDestroyRasterizerState = aurora_d3d12_DestroyRasterizerState;

   f->pfnCalcPrivateShaderSize = aurora_d3d12_CalcPrivateShaderSize;
   f->pfnCreateVertexShader = aurora_d3d12_CreateVertexShader;
   f->pfnCreatePixelShader = aurora_d3d12_CreatePixelShader;
   f->pfnCreateGeometryShader = aurora_d3d12_CreateGeometryShader;
   f->pfnCreateComputeShader = aurora_d3d12_CreateComputeShader;
   f->pfnCalcPrivateGeometryShaderWithStreamOutput =
      aurora_d3d12_CalcPrivateGSSOSize;
   f->pfnCreateGeometryShaderWithStreamOutput = aurora_d3d12_CreateGSSO;
   f->pfnCalcPrivateTessellationShaderSize = aurora_d3d12_CalcPrivateShaderSize;
   f->pfnCreateHullShader = aurora_d3d12_CreateHullShader;
   f->pfnCreateDomainShader = aurora_d3d12_CreateDomainShader;
   f->pfnDestroyShader = aurora_d3d12_DestroyShader;

   f->pfnCalcPrivateRootSignatureSize = aurora_d3d12_CalcPrivateRootSignatureSize;
   f->pfnCreateRootSignature = aurora_d3d12_CreateRootSignature;
   f->pfnDestroyRootSignature = aurora_d3d12_DestroyRootSignature;

   f->pfnCalcPrivatePipelineStateSize = aurora_d3d12_CalcPrivatePipelineStateSize;
   f->pfnCreatePipelineState = aurora_d3d12_CreatePipelineState;
   f->pfnDestroyPipelineState = aurora_d3d12_DestroyPipelineState;

   f->pfnCalcPrivatePipelineLibrarySize =
      aurora_d3d12_CalcPrivatePipelineLibrarySize;
   f->pfnCreatePipelineLibrary = aurora_d3d12_CreatePipelineLibrary;
   f->pfnDestroyPipelineLibrary = aurora_d3d12_DestroyPipelineLibrary;
   f->pfnAddPipelineStateToLibrary = aurora_d3d12_AddPipelineStateToLibrary;
   f->pfnCalcSerializedLibrarySize = aurora_d3d12_CalcSerializedLibrarySize;
   f->pfnSerializeLibrary = aurora_d3d12_SerializeLibrary;
}
