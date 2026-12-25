/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * D3D12 Root Signatures, Shaders (DXIL + SM 5.x DXBC via MIT dxil-spirv 2.72),
 * Pipeline State Objects (Compute, Graphics VS/HS/DS/GS/PS, Mesh AS/MS/PS),
 * State Sub-objects, Stream Output, Lazy DSV-Format Variants, and Pipeline Library.
 */

#include "aurora_d3d12.h"
#define DXIL_SPV_ENABLE_EXPERIMENTAL_MULTIVIEW
#include <dxil_spirv_c.h>

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* =========================================================================
 * Helper: wrap raw SM 5.0/5.1 SHEX/SHDR token stream + IOSignatures into a
 * valid DXBC container (ISGN / OSGN or OSG1 / PCSG / SHEX) for dxil-spirv.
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

static const char *
sysval_semantic_name(uint32_t sysval)
{
   switch (sysval) {
   case 1u:  return "SV_Position";
   case 2u:  return "SV_ClipDistance";
   case 3u:  return "SV_CullDistance";
   case 4u:  return "SV_RenderTargetArrayIndex";
   case 5u:  return "SV_ViewportArrayIndex";
   case 6u:  return "SV_VertexID";
   case 7u:  return "SV_PrimitiveID";
   case 8u:  return "SV_InstanceID";
   case 9u:  return "SV_IsFrontFace";
   case 10u: return "SV_SampleIndex";
   case 11u: return "SV_TessFactor";
   case 12u: return "SV_TessFactor";
   case 13u: return "SV_TessFactor";
   case 14u: return "SV_TessFactor";
   case 15u: return "SV_InsideTessFactor";
   case 16u: return "SV_InsideTessFactor";
   case 17u: return "SV_TessFactor";
   case 18u: return "SV_TessFactor";
   case 19u: return "SV_TessFactor";
   case 20u: return "SV_InsideTessFactor";
   case 21u: return "SV_TessFactor";
   case 22u: return "SV_TessFactor";
   case 23u: return "SV_Barycentrics";
   case 24u: return "SV_ShadingRate";
   case 25u: return "SV_CullPrimitive";
   case 64u: return "SV_Target";
   case 65u: return "SV_Depth";
   case 66u: return "SV_Coverage";
   case 67u: return "SV_DepthGreaterEqual";
   case 68u: return "SV_DepthLessEqual";
   case 69u: return "SV_StencilRef";
   case 70u: return "SV_InnerCoverage";
   default:  return "TEXCOORD";
   }
}

static uint32_t
resolve_sig_component_type(const D3D12DDIARG_SIGNATURE_ENTRY_0012 *e)
{
   if (e->RegisterComponentType == D3D10_SB_REGISTER_COMPONENT_UINT32)
      return 1u;
   if (e->RegisterComponentType == D3D10_SB_REGISTER_COMPONENT_SINT32)
      return 2u;
   if (e->RegisterComponentType == D3D10_SB_REGISTER_COMPONENT_FLOAT32)
      return 3u;

   /* Fallback for unknown component type based on system value semantics */
   switch ((uint32_t)e->SystemValue) {
   case 4u:  /* SV_RenderTargetArrayIndex */
   case 5u:  /* SV_ViewportArrayIndex */
   case 6u:  /* SV_VertexID */
   case 7u:  /* SV_PrimitiveID */
   case 8u:  /* SV_InstanceID */
   case 9u:  /* SV_IsFrontFace */
   case 10u: /* SV_SampleIndex */
   case 24u: /* SV_ShadingRate */
   case 25u: /* SV_CullPrimitive */
   case 66u: /* SV_Coverage */
   case 69u: /* SV_StencilRef */
   case 70u: /* SV_InnerCoverage */
      return 1u; /* UINT32 */
   default:
      return 3u; /* FLOAT32 */
   }
}

static uint8_t *
build_sig_chunk(const D3D12DDIARG_SIGNATURE_ENTRY_0012 *entries,
                UINT count, bool use_stream_v1, size_t *out_size)
{
   /* DXBC ISGN / OSGN / PCSG (24B/entry) or OSG1 (28B/entry with Stream):
    *   uint32_t count, uint32_t unknown(8)
    *   entries...
    *   null-terminated semantic strings. */
   uint8_t *strbuf = NULL;
   size_t strlen_b = 0, strcap = 0;
   uint32_t entry_size = use_stream_v1 ? 28u : 24u;
   uint32_t table_base = 8u + count * entry_size;

   uint8_t *chunk = NULL;
   size_t clen = 0, ccap = 0;
   append_u32(&chunk, &clen, &ccap, count);
   append_u32(&chunk, &clen, &ccap, 8u);

   for (UINT i = 0; i < count; i++) {
      uint32_t sysval = (uint32_t)entries[i].SystemValue;
      const char *sname = sysval_semantic_name(sysval);
      uint32_t name_off = table_base + (uint32_t)strlen_b;
      append_bytes(&strbuf, &strlen_b, &strcap, sname, strlen(sname) + 1);

      uint32_t sem_idx = entries[i].Register;
      /* TessFactor array indices for quad/tri/line edge factors */
      if (sysval >= 11u && sysval <= 14u) sem_idx = sysval - 11u;
      else if (sysval >= 15u && sysval <= 16u) sem_idx = sysval - 15u;
      else if (sysval >= 17u && sysval <= 19u) sem_idx = sysval - 17u;
      else if (sysval == 20u) sem_idx = 0u;
      else if (sysval >= 21u && sysval <= 22u) sem_idx = sysval - 21u;
      else if (sysval == 1u || sysval == 6u || sysval == 7u || sysval == 8u ||
               sysval == 9u || sysval == 10u || sysval == 4u || sysval == 5u ||
               sysval == 65u || sysval == 66u || sysval == 67u ||
               sysval == 68u || sysval == 69u || sysval == 70u)
         sem_idx = 0u;

      if (use_stream_v1)
         append_u32(&chunk, &clen, &ccap, (uint32_t)entries[i].Stream);
      append_u32(&chunk, &clen, &ccap, name_off);
      append_u32(&chunk, &clen, &ccap, sem_idx);
      append_u32(&chunk, &clen, &ccap, sysval);
      append_u32(&chunk, &clen, &ccap, resolve_sig_component_type(&entries[i]));
      append_u32(&chunk, &clen, &ccap, entries[i].Register);
      uint32_t mask = (uint32_t)entries[i].Mask & 0xFu;
      uint32_t masks = mask | (mask << 8);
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
                  const D3D12DDIARG_SIGNATURE_ENTRY_0012 *in_sig, UINT in_cnt,
                  const D3D12DDIARG_SIGNATURE_ENTRY_0012 *out_sig, UINT out_cnt,
                  const D3D12DDIARG_SIGNATURE_ENTRY_0012 *pc_sig, UINT pc_cnt,
                  size_t *out_size)
{
   size_t isgn_sz = 0, osgn_sz = 0, pcsg_sz = 0;
   uint8_t *isgn = NULL, *osgn = NULL, *pcsg = NULL;
   bool osg_v1 = false;

   if (in_sig && in_cnt > 0)
      isgn = build_sig_chunk(in_sig, in_cnt, false, &isgn_sz);
   if (out_sig && out_cnt > 0) {
      for (UINT i = 0; i < out_cnt; i++) {
         if (out_sig[i].Stream != 0) {
            osg_v1 = true;
            break;
         }
      }
      osgn = build_sig_chunk(out_sig, out_cnt, osg_v1, &osgn_sz);
   }
   if (pc_sig && pc_cnt > 0)
      pcsg = build_sig_chunk(pc_sig, pc_cnt, false, &pcsg_sz);

   uint32_t num_chunks = 1u + (isgn ? 1u : 0u) + (osgn ? 1u : 0u) + (pcsg ? 1u : 0u);
   uint32_t header_sz = 32u + num_chunks * 4u;
   uint32_t off = header_sz;
   uint32_t chunk_offs[4];
   uint32_t ci = 0;

   if (isgn) { chunk_offs[ci++] = off; off += 8u + (uint32_t)isgn_sz; }
   if (osgn) { chunk_offs[ci++] = off; off += 8u + (uint32_t)osgn_sz; }
   if (pcsg) { chunk_offs[ci++] = off; off += 8u + (uint32_t)pcsg_sz; }
   chunk_offs[ci++] = off;
   off += 8u + (uint32_t)code_bytes;

   uint8_t *dxbc = (uint8_t *)calloc(1, off);
   if (!dxbc) {
      free(isgn);
      free(osgn);
      free(pcsg);
      return NULL;
   }

   memcpy(dxbc + 0, "DXBC", 4);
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
      memcpy(dxbc + pos, osg_v1 ? "OSG1" : "OSGN", 4);
      uint32_t sz32 = (uint32_t)osgn_sz;
      memcpy(dxbc + pos + 4, &sz32, 4);
      memcpy(dxbc + pos + 8, osgn, osgn_sz);
      pos += 8u + sz32;
   }
   if (pcsg) {
      memcpy(dxbc + pos, "PCSG", 4);
      uint32_t sz32 = (uint32_t)pcsg_sz;
      memcpy(dxbc + pos + 4, &sz32, 4);
      memcpy(dxbc + pos + 8, pcsg, pcsg_sz);
      pos += 8u + sz32;
   }
   memcpy(dxbc + pos, "SHEX", 4);
   uint32_t sz32 = (uint32_t)code_bytes;
   memcpy(dxbc + pos + 4, &sz32, 4);
   memcpy(dxbc + pos + 8, shader_code, code_bytes);

   free(isgn);
   free(osgn);
   free(pcsg);
   *out_size = off;
   return dxbc;
}

/* =========================================================================
 * dxil-spirv Remapper Context (respects ShaderVisibility + real array ranges)
 * ========================================================================= */
struct remap_ctx {
   struct aurora_d3d12_pso *pso;
   const struct aurora_d3d12_rootsig *rs;
   VkShaderStageFlags stage_flag;
   const struct aurora_d3d12_shader *sh;
};

static bool
visibility_matches(D3D12DDI_SHADER_VISIBILITY vis, VkShaderStageFlags stage_flag)
{
   switch (vis) {
   case D3D12DDI_SHADER_VISIBILITY_ALL:
      return true;
   case D3D12DDI_SHADER_VISIBILITY_VERTEX:
      return (stage_flag & VK_SHADER_STAGE_VERTEX_BIT) != 0;
   case D3D12DDI_SHADER_VISIBILITY_HULL:
      return (stage_flag & VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT) != 0;
   case D3D12DDI_SHADER_VISIBILITY_DOMAIN:
      return (stage_flag & VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT) != 0;
   case D3D12DDI_SHADER_VISIBILITY_GEOMETRY:
      return (stage_flag & VK_SHADER_STAGE_GEOMETRY_BIT) != 0;
   case D3D12DDI_SHADER_VISIBILITY_PIXEL:
      return (stage_flag & VK_SHADER_STAGE_FRAGMENT_BIT) != 0;
   case D3D12DDI_SHADER_VISIBILITY_AMPLIFICATION:
      return (stage_flag & VK_SHADER_STAGE_TASK_BIT_EXT) != 0;
   case D3D12DDI_SHADER_VISIBILITY_MESH:
      return (stage_flag & VK_SHADER_STAGE_MESH_BIT_EXT) != 0;
   default:
      return true;
   }
}

static bool
find_root_binding(const struct aurora_d3d12_rootsig *rs,
                  VkShaderStageFlags stage_flag,
                  D3D12DDI_DESCRIPTOR_RANGE_TYPE range_type,
                  uint32_t space, uint32_t reg,
                  uint32_t *out_param_idx,
                  uint32_t *out_table_offset,
                  bool *out_is_push_const,
                  uint32_t *out_push_offset,
                  int32_t *out_static_sampler_idx,
                  uint32_t *out_max_count)
{
   *out_param_idx = UINT32_MAX;
   *out_table_offset = UINT32_MAX;
   *out_is_push_const = false;
   *out_push_offset = 0;
   *out_static_sampler_idx = -1;
   if (out_max_count)
      *out_max_count = 1u;

   if (!rs)
      return false;

   /* Static samplers first for SAMPLER lookups */
   if (range_type == D3D12DDI_DESCRIPTOR_RANGE_TYPE_SAMPLER) {
      for (uint32_t i = 0; i < rs->num_static_samplers; i++) {
         if (!visibility_matches(rs->static_samplers[i].ShaderVisibility, stage_flag))
            continue;
         if (rs->static_samplers[i].RegisterSpace == space &&
             rs->static_samplers[i].ShaderRegister == reg) {
            *out_static_sampler_idx = (int32_t)i;
            if (out_max_count)
               *out_max_count = 1u;
            return true;
         }
      }
   }

   for (uint32_t p = 0; p < rs->num_params; p++) {
      const struct aurora_d3d12_root_param *rp = &rs->params[p];
      if (!visibility_matches(rp->visibility, stage_flag))
         continue;

      if (rp->type == D3D12DDI_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS &&
          range_type == D3D12DDI_DESCRIPTOR_RANGE_TYPE_CBV &&
          rp->register_space == space && rp->shader_register == reg) {
         *out_param_idx = p;
         *out_is_push_const = true;
         *out_push_offset = rp->push_offset_dwords;
         if (out_max_count)
            *out_max_count = 1u;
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
            if (out_max_count)
               *out_max_count = 1u;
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
                 (uint64_t)reg < (uint64_t)rng->BaseShaderRegister + rng->NumDescriptors)) {
               *out_param_idx = p;
               *out_table_offset = off + (reg - rng->BaseShaderRegister);
               if (out_max_count) {
                  *out_max_count = (rng->NumDescriptors == UINT32_MAX)
                     ? UINT32_MAX
                     : (rng->NumDescriptors - (reg - rng->BaseShaderRegister));
               }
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
                        int32_t static_sampler_idx,
                        bool is_uav_counter,
                        uint32_t root_max_count)
{
   struct aurora_d3d12_pso *pso = ctx->pso;
   struct aurora_d3d12_device *dev = pso->dev;

   /* Direct root descriptors (CBV/SRV/UAV: table_offset == UINT32_MAX), static
    * samplers, and unmatched registers are always single descriptors, never
    * bindless arrays. Finite descriptor-table ranges are bounded by the root
    * signature's NumDescriptors. This also prevents dxil-spirv's
    * require_arrayed_root_constants() probe (range_size == UINT32_MAX) from
    * promoting single CBVs into 131072-entry Set-0 arrays. */
   const bool is_direct_heap = (param_idx == AURORA_ROOT_PARAM_DIRECT_HEAP);
   if (static_sampler_idx >= 0 || param_idx == UINT32_MAX ||
       (!is_direct_heap && table_offset == UINT32_MAX)) {
      root_max_count = 1u;
   }

   bool unbounded = (range_size == 0 || range_size == UINT32_MAX ||
                     range_size > AURORA_D3D12_MAX_BINDLESS_COUNT);
   uint32_t count = unbounded ? AURORA_D3D12_MAX_BINDLESS_COUNT : range_size;
   if (root_max_count != UINT32_MAX) {
      unbounded = false;
      if (count > root_max_count || range_size == 0 || range_size == UINT32_MAX)
         count = root_max_count;
      if (count > AURORA_D3D12_MAX_BINDLESS_COUNT)
         count = AURORA_D3D12_MAX_BINDLESS_COUNT;
   }
   if (count == 0)
      count = 1u;

   /* Coalesce ONLY if two stages refer to the exact same root param / offset /
    * static sampler / descriptor type / counter role (prevents VS/PS visibility
    * collisions when both stages declare t0/b0 from separate root params!).
    * Direct-heap bindings (SM 6.6 ResourceDescriptorHeap[]) with the same
    * Vulkan descriptor type and counter role share one bindless set across SRV
    * and UAV views. Never promote an ordinary Set-0 binding into an unbounded
    * Set-0 array if it can occupy a cached bindless set instead. */
   const bool wants_bindless =
      unbounded || count > AURORA_D3D12_BINDLESS_THRESHOLD;
   for (uint32_t i = 0; i < pso->num_bindings; i++) {
      struct aurora_d3d12_pso_binding *b = &pso->bindings[i];
      if (b->root_param_idx == param_idx &&
          b->table_offset == table_offset &&
          b->static_sampler_idx == static_sampler_idx &&
          b->vk_type == vk_type &&
          b->is_uav_counter == is_uav_counter &&
          (is_direct_heap || b->range_type == (uint32_t)range_type) &&
          b->reg_space == space &&
          b->reg_index == reg &&
          !(wants_bindless && b->vk_set == 0u && !b->is_unbounded)) {
         b->stages |= ctx->stage_flag;
         if (unbounded) {
            b->is_unbounded = true;
            b->count = AURORA_D3D12_MAX_BINDLESS_COUNT;
         } else if (count > b->count) {
            b->count = count;
         }
         return i;
      }
   }

   if (pso->num_bindings >= AURORA_D3D12_MAX_PSO_BINDINGS)
      return 0;

   /* Place unbounded and large (>256) descriptor-table / direct-heap arrays in
    * their own dedicated descriptor set (set >= 1, binding 0) backed by a
    * canonical per-type VkDescriptorSetLayout with VARIABLE_DESCRIPTOR_COUNT.
    * This lets all draws and PSOs share one cached bindless VkDescriptorSet per
    * (allocator, heap, table, type) instead of cloning multi-MiB arrays into
    * Set 0 on every draw call. */
   uint32_t max_sets = (dev && dev->vk_caps.max_bound_descriptor_sets > 1u)
                          ? (dev->vk_caps.max_bound_descriptor_sets - 1u)
                          : 7u;
   if (max_sets > AURORA_D3D12_MAX_BINDLESS_SETS)
      max_sets = AURORA_D3D12_MAX_BINDLESS_SETS;
   int bslot = aurora_d3d12_bindless_slot_for_type(vk_type);
   bool can_bindless_set =
      dev && dev->vk_caps.descriptor_indexing &&
      bslot >= 0 && dev->bindless_dsl[bslot] != VK_NULL_HANDLE &&
      static_sampler_idx < 0 &&
      (param_idx == AURORA_ROOT_PARAM_DIRECT_HEAP ||
       (param_idx != UINT32_MAX && table_offset != UINT32_MAX)) &&
      (unbounded || count > AURORA_D3D12_BINDLESS_THRESHOLD) &&
      pso->num_bindless_sets < max_sets;

   uint32_t idx = pso->num_bindings++;
   struct aurora_d3d12_pso_binding *b = &pso->bindings[idx];
   if (can_bindless_set) {
      b->vk_set = 1u + pso->num_bindless_sets;
      b->vk_binding = 0u;
      b->is_unbounded = true;
      pso->bindless_binding_idx[pso->num_bindless_sets++] = idx;
   } else {
      b->vk_set = 0u;
      b->vk_binding = pso->set0_binding_count++;
      b->is_unbounded = unbounded;
      if (param_idx < AURORA_D3D12_MAX_ROOT_PARAMS)
         pso->set0_root_param_mask |= (UINT64_C(1) << param_idx);
      if (static_sampler_idx < 0 &&
          (param_idx == AURORA_ROOT_PARAM_DIRECT_HEAP ||
           table_offset != UINT32_MAX)) {
         if (vk_type == VK_DESCRIPTOR_TYPE_SAMPLER)
            pso->set0_uses_sampler_heap = true;
         else
            pso->set0_uses_cbv_heap = true;
      }
   }
   b->vk_type = vk_type;
   b->count = count;
   b->is_uav_counter = is_uav_counter;
   b->root_param_idx = param_idx;
   b->table_offset = table_offset;
   b->static_sampler_idx = static_sampler_idx;
   b->reg_space = space;
   b->reg_index = reg;
   b->range_type = (uint32_t)range_type;
   b->stages = ctx->stage_flag;
   return idx;
}

/* Record whether an image binding is declared plain or arrayed, so a
 * one-slice view (which the DDI does not tag either way) is bound with the
 * matching Vulkan view type. Stages that disagree leave it unknown. */
static void
note_binding_image_dim(struct remap_ctx *ctx, uint32_t idx,
                       const dxil_spv_d3d_binding *d3d)
{
   struct aurora_d3d12_pso *pso = ctx->pso;
   if (idx >= pso->num_bindings)
      return;
   struct aurora_d3d12_pso_binding *b = &pso->bindings[idx];
   if (b->reg_space != d3d->register_space ||
       b->reg_index != d3d->register_index ||
       (b->vk_type != VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE &&
        b->vk_type != VK_DESCRIPTOR_TYPE_STORAGE_IMAGE))
      return;

   uint32_t dim;
   switch (d3d->kind) {
   case DXIL_SPV_RESOURCE_KIND_TEXTURE_1D:
   case DXIL_SPV_RESOURCE_KIND_TEXTURE_2D:
   case DXIL_SPV_RESOURCE_KIND_TEXTURE_2DMS:
   case DXIL_SPV_RESOURCE_KIND_TEXTURE_CUBE:
      dim = AURORA_BINDING_IMAGE_PLAIN;
      break;
   case DXIL_SPV_RESOURCE_KIND_TEXTURE_1D_ARRAY:
   case DXIL_SPV_RESOURCE_KIND_TEXTURE_2D_ARRAY:
   case DXIL_SPV_RESOURCE_KIND_TEXTURE_2D_MS_ARRAY:
   case DXIL_SPV_RESOURCE_KIND_TEXTURE_CUBE_ARRAY:
      dim = AURORA_BINDING_IMAGE_ARRAY;
      break;
   default:
      dim = AURORA_BINDING_IMAGE_ANY;
      break;
   }

   /* The first stage to declare the binding sets it (stages == this one). */
   if (b->stages == ctx->stage_flag && b->image_dim == AURORA_BINDING_IMAGE_ANY)
      b->image_dim = dim;
   else if (b->image_dim != dim)
      b->image_dim = AURORA_BINDING_IMAGE_ANY;
}

static dxil_spv_bool
remap_cbv_cb(void *userdata,
             const dxil_spv_d3d_binding *d3d,
             dxil_spv_cbv_vulkan_binding *vk)
{
   struct remap_ctx *ctx = (struct remap_ctx *)userdata;
   memset(vk, 0, sizeof(*vk));

   /* SM 6.6 ResourceDescriptorHeap[] direct heap indexing */
   if (d3d->register_space == UINT32_MAX && d3d->register_index == UINT32_MAX) {
      uint32_t idx = add_or_find_pso_binding(
         ctx, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
         D3D12DDI_DESCRIPTOR_RANGE_TYPE_CBV,
         UINT32_MAX, UINT32_MAX, UINT32_MAX,
         AURORA_ROOT_PARAM_DIRECT_HEAP, 0, -1, false, UINT32_MAX);
      vk->push_constant = DXIL_SPV_FALSE;
      vk->vulkan.uniform_binding.set = ctx->pso->bindings[idx].vk_set;
      vk->vulkan.uniform_binding.binding = ctx->pso->bindings[idx].vk_binding;
      vk->vulkan.uniform_binding.bindless.use_heap = DXIL_SPV_TRUE;
      vk->vulkan.uniform_binding.bindless.heap_root_offset = 0;
      vk->vulkan.uniform_binding.descriptor_type = DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_UBO;
      return DXIL_SPV_TRUE;
   }

   uint32_t p = UINT32_MAX, toff = UINT32_MAX, push_off = 0, max_cnt = 1u;
   bool is_push = false;
   int32_t ss = -1;
   find_root_binding(ctx->rs, ctx->stage_flag,
                     D3D12DDI_DESCRIPTOR_RANGE_TYPE_CBV,
                     d3d->register_space, d3d->register_index,
                     &p, &toff, &is_push, &push_off, &ss, &max_cnt);

   if (is_push) {
      vk->push_constant = DXIL_SPV_TRUE;
      vk->vulkan.push_constant.offset_in_words = push_off;
      return DXIL_SPV_TRUE;
   }

   /* Per dxil-spirv contract (emit_cbvs & require_arrayed_root_constants):
    * reject range_size == UINT32_MAX for single-descriptor bindings (Root CBV
    * or 1-slot table) without mutating pso->bindings so require_arrayed_root_constants
    * does not poison Set 0 with 131072-entry UBO arrays and emit_cbvs retries
    * with range_size == 1 (scalar UBO). */
   if (d3d->range_size == UINT32_MAX && max_cnt == 1u)
      return DXIL_SPV_FALSE;

   uint32_t idx = add_or_find_pso_binding(
      ctx, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
      D3D12DDI_DESCRIPTOR_RANGE_TYPE_CBV,
      d3d->register_space, d3d->register_index, d3d->range_size,
      p, toff, -1, false, max_cnt);

   vk->push_constant = DXIL_SPV_FALSE;
   vk->vulkan.uniform_binding.set = ctx->pso->bindings[idx].vk_set;
   vk->vulkan.uniform_binding.binding = ctx->pso->bindings[idx].vk_binding;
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

   VkDescriptorType vkt = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
   dxil_spv_vulkan_descriptor_type ddt = DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_IDENTITY;
   if (d3d->kind == DXIL_SPV_RESOURCE_KIND_RAW_BUFFER ||
       d3d->kind == DXIL_SPV_RESOURCE_KIND_STRUCTURED_BUFFER) {
      vkt = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      ddt = DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_SSBO;
   } else if (d3d->kind == DXIL_SPV_RESOURCE_KIND_TYPED_BUFFER) {
      vkt = VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER;
      ddt = DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_TEXEL_BUFFER;
   } else if (d3d->kind == DXIL_SPV_RESOURCE_KIND_RT_ACCELERATION_STRUCTURE) {
      vkt = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
      ddt = DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_IDENTITY;
   }

   /* SM 6.6 ResourceDescriptorHeap[] direct heap indexing */
   if (d3d->register_space == UINT32_MAX && d3d->register_index == UINT32_MAX) {
      uint32_t idx = add_or_find_pso_binding(
         ctx, vkt, D3D12DDI_DESCRIPTOR_RANGE_TYPE_SRV,
         UINT32_MAX, UINT32_MAX, UINT32_MAX,
         AURORA_ROOT_PARAM_DIRECT_HEAP, 0, -1, false, UINT32_MAX);
      vk->buffer_binding.set = ctx->pso->bindings[idx].vk_set;
      vk->buffer_binding.binding = ctx->pso->bindings[idx].vk_binding;
      vk->buffer_binding.bindless.use_heap = DXIL_SPV_TRUE;
      vk->buffer_binding.bindless.heap_root_offset = 0;
      vk->buffer_binding.descriptor_type = ddt;
      return DXIL_SPV_TRUE;
   }

   uint32_t p = UINT32_MAX, toff = UINT32_MAX, push_off = 0, max_cnt = 1u;
   bool is_push = false;
   int32_t ss = -1;
   find_root_binding(ctx->rs, ctx->stage_flag,
                     D3D12DDI_DESCRIPTOR_RANGE_TYPE_SRV,
                     d3d->register_space, d3d->register_index,
                     &p, &toff, &is_push, &push_off, &ss, &max_cnt);

   if (d3d->range_size == UINT32_MAX && max_cnt == 1u)
      return DXIL_SPV_FALSE;

   uint32_t idx = add_or_find_pso_binding(
      ctx, vkt, D3D12DDI_DESCRIPTOR_RANGE_TYPE_SRV,
      d3d->register_space, d3d->register_index, d3d->range_size,
      p, toff, -1, false, max_cnt);
   note_binding_image_dim(ctx, idx, d3d);

   vk->buffer_binding.set = ctx->pso->bindings[idx].vk_set;
   vk->buffer_binding.binding = ctx->pso->bindings[idx].vk_binding;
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

   /* SM 6.6 ResourceDescriptorHeap[] direct heap indexing */
   if (d3d->register_space == UINT32_MAX && d3d->register_index == UINT32_MAX) {
      uint32_t idx = add_or_find_pso_binding(
         ctx, vkt, D3D12DDI_DESCRIPTOR_RANGE_TYPE_UAV,
         UINT32_MAX, UINT32_MAX, UINT32_MAX,
         AURORA_ROOT_PARAM_DIRECT_HEAP, 0, -1, false, UINT32_MAX);
      vk->buffer_binding.set = ctx->pso->bindings[idx].vk_set;
      vk->buffer_binding.binding = ctx->pso->bindings[idx].vk_binding;
      vk->buffer_binding.bindless.use_heap = DXIL_SPV_TRUE;
      vk->buffer_binding.bindless.heap_root_offset = 0;
      vk->buffer_binding.descriptor_type = ddt;
      if (uav->has_counter) {
         uint32_t cidx = add_or_find_pso_binding(
            ctx, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            D3D12DDI_DESCRIPTOR_RANGE_TYPE_UAV,
            UINT32_MAX, UINT32_MAX, UINT32_MAX,
            AURORA_ROOT_PARAM_DIRECT_HEAP, 0, -1, true, UINT32_MAX);
         vk->counter_binding.set = ctx->pso->bindings[cidx].vk_set;
         vk->counter_binding.binding = ctx->pso->bindings[cidx].vk_binding;
         vk->counter_binding.bindless.use_heap = DXIL_SPV_TRUE;
         vk->counter_binding.bindless.heap_root_offset = 0;
         vk->counter_binding.descriptor_type = DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_SSBO;
      }
      return DXIL_SPV_TRUE;
   }

   uint32_t p = UINT32_MAX, toff = UINT32_MAX, push_off = 0, max_cnt = 1u;
   bool is_push = false;
   int32_t ss = -1;
   find_root_binding(ctx->rs, ctx->stage_flag,
                     D3D12DDI_DESCRIPTOR_RANGE_TYPE_UAV,
                     d3d->register_space, d3d->register_index,
                     &p, &toff, &is_push, &push_off, &ss, &max_cnt);

   if (d3d->range_size == UINT32_MAX && max_cnt == 1u)
      return DXIL_SPV_FALSE;

   uint32_t idx = add_or_find_pso_binding(
      ctx, vkt, D3D12DDI_DESCRIPTOR_RANGE_TYPE_UAV,
      d3d->register_space, d3d->register_index, d3d->range_size,
      p, toff, -1, false, max_cnt);
   note_binding_image_dim(ctx, idx, d3d);

   vk->buffer_binding.set = ctx->pso->bindings[idx].vk_set;
   vk->buffer_binding.binding = ctx->pso->bindings[idx].vk_binding;
   vk->buffer_binding.descriptor_type = ddt;

   if (uav->has_counter) {
      uint32_t cidx = add_or_find_pso_binding(
         ctx, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
         D3D12DDI_DESCRIPTOR_RANGE_TYPE_UAV,
         d3d->register_space, d3d->register_index, d3d->range_size,
         p, toff, -1, true, max_cnt);
      vk->counter_binding.set = ctx->pso->bindings[cidx].vk_set;
      vk->counter_binding.binding = ctx->pso->bindings[cidx].vk_binding;
      vk->counter_binding.descriptor_type = DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_SSBO;
   }
   return DXIL_SPV_TRUE;
}

static dxil_spv_bool
remap_sampler_cb(void *userdata,
                 const dxil_spv_d3d_binding *d3d,
                 dxil_spv_vulkan_binding *vk)
{
   struct remap_ctx *ctx = (struct remap_ctx *)userdata;
   memset(vk, 0, sizeof(*vk));

   /* SM 6.6 SamplerDescriptorHeap[] direct heap indexing */
   if (d3d->register_space == UINT32_MAX && d3d->register_index == UINT32_MAX) {
      uint32_t idx = add_or_find_pso_binding(
         ctx, VK_DESCRIPTOR_TYPE_SAMPLER,
         D3D12DDI_DESCRIPTOR_RANGE_TYPE_SAMPLER,
         UINT32_MAX, UINT32_MAX, UINT32_MAX,
         AURORA_ROOT_PARAM_DIRECT_HEAP, 0, -1, false, UINT32_MAX);
      vk->set = ctx->pso->bindings[idx].vk_set;
      vk->binding = ctx->pso->bindings[idx].vk_binding;
      vk->bindless.use_heap = DXIL_SPV_TRUE;
      vk->bindless.heap_root_offset = 0;
      vk->descriptor_type = DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_IDENTITY;
      return DXIL_SPV_TRUE;
   }

   uint32_t p = UINT32_MAX, toff = UINT32_MAX, push_off = 0, max_cnt = 1u;
   bool is_push = false;
   int32_t ss = -1;
   find_root_binding(ctx->rs, ctx->stage_flag,
                     D3D12DDI_DESCRIPTOR_RANGE_TYPE_SAMPLER,
                     d3d->register_space, d3d->register_index,
                     &p, &toff, &is_push, &push_off, &ss, &max_cnt);

   if (d3d->range_size == UINT32_MAX && max_cnt == 1u)
      return DXIL_SPV_FALSE;

   uint32_t idx = add_or_find_pso_binding(
      ctx, VK_DESCRIPTOR_TYPE_SAMPLER,
      D3D12DDI_DESCRIPTOR_RANGE_TYPE_SAMPLER,
      d3d->register_space, d3d->register_index, d3d->range_size,
      p, toff, ss, false, max_cnt);

   vk->set = ctx->pso->bindings[idx].vk_set;
   vk->binding = ctx->pso->bindings[idx].vk_binding;
   vk->descriptor_type = DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_IDENTITY;
   return DXIL_SPV_TRUE;
}

static bool
ascii_ieq(const char *a, const char *b)
{
   if (!a || !b)
      return false;
   while (*a && *b) {
      if (tolower((unsigned char)*a) != tolower((unsigned char)*b))
         return false;
      a++;
      b++;
   }
   return *a == '\0' && *b == '\0';
}

/* Extract (semantic, semantic_index, register_index, stream) from the OSGN,
 * OSG1 or OSG5 chunk of a DXBC container so remap_so_cb can match D3D12 DDI
 * RegisterIndex against dxil-spirv's (semantic, semantic_index). */
static void
parse_dxbc_out_sig(const uint8_t *dxbc, size_t size,
                   struct aurora_d3d12_sig_elem **out_elems,
                   uint32_t *out_count)
{
   *out_elems = NULL;
   *out_count = 0;
   if (!dxbc || size < 32u || memcmp(dxbc, "DXBC", 4) != 0)
      return;

   uint32_t total = 0, chunks = 0;
   memcpy(&total, dxbc + 24, 4);
   memcpy(&chunks, dxbc + 28, 4);
   if (total > size)
      total = (uint32_t)size;
   if (total < 32u || chunks > (total - 32u) / 4u)
      return;

   for (uint32_t c = 0; c < chunks; c++) {
      uint32_t off = 0;
      memcpy(&off, dxbc + 32u + c * 4u, 4);
      if (off > total || total - off < 16u)
         continue;
      uint32_t fourcc = 0, csz = 0;
      memcpy(&fourcc, dxbc + off, 4);
      memcpy(&csz, dxbc + off + 4, 4);
      uint32_t esz = 0;
      bool has_stream = false;
      if (fourcc == 0x4E47534Fu /* OSGN */) {
         esz = 24u;
      } else if (fourcc == 0x3147534Fu /* OSG1 */) {
         esz = 28u;
         has_stream = true;
      } else if (fourcc == 0x3547534Fu /* OSG5 */) {
         esz = 32u;
         has_stream = true;
      } else {
         continue;
      }
      if (csz < 8u || csz > total - (off + 8u))
         continue;
      const uint8_t *cd = dxbc + off + 8u;
      uint32_t cnt = 0;
      memcpy(&cnt, cd, 4);
      if (cnt == 0 || cnt > (csz - 8u) / esz)
         continue;
      struct aurora_d3d12_sig_elem *arr =
         (struct aurora_d3d12_sig_elem *)calloc(cnt, sizeof(*arr));
      if (!arr)
         return;
      for (uint32_t i = 0; i < cnt; i++) {
         const uint8_t *ep = cd + 8u + i * esz;
         uint32_t stream = 0;
         if (has_stream) {
            memcpy(&stream, ep, 4);
            ep += 4;
         }
         uint32_t name_off = 0, sem_idx = 0, reg_idx = 0;
         memcpy(&name_off, ep + 0, 4);
         memcpy(&sem_idx, ep + 4, 4);
         memcpy(&reg_idx, ep + 16, 4);
         arr[i].stream = stream;
         arr[i].semantic_index = sem_idx;
         arr[i].register_index = reg_idx;
         if (name_off < csz) {
            size_t max_len = csz - name_off;
            size_t n = 0;
            while (n < max_len && n + 1 < sizeof(arr[i].semantic) &&
                   cd[name_off + n] != '\0') {
               arr[i].semantic[n] = (char)cd[name_off + n];
               n++;
            }
            arr[i].semantic[n] = '\0';
         }
      }
      *out_elems = arr;
      *out_count = cnt;
      return;
   }
}

/* Locate the body after "!<id> = !{" in disassembled DXIL LLVM IR text. */
static const char *
dxil_ir_find_md(const char *ir, uint32_t id)
{
   char needle[32];
   int nlen = snprintf(needle, sizeof(needle), "!%u = !{", (unsigned)id);
   if (nlen <= 0)
      return NULL;
   const char *p = ir;
   while ((p = strstr(p, needle)) != NULL) {
      if (p == ir || p[-1] == '\n' || p[-1] == '\r')
         return p + nlen;
      p += nlen;
   }
   return NULL;
}

/* Extract the N-th comma-separated operand from a single-line metadata node. */
static bool
dxil_ir_md_operand(const char *body, uint32_t idx,
                   const char **out_start, size_t *out_len)
{
   const char *p = body;
   uint32_t cur = 0;
   while (*p && *p != '\n' && *p != '\r' && *p != '}') {
      while (*p == ' ' || *p == '\t') p++;
      const char *start = p;
      bool in_str = false;
      int brace_depth = 0;
      while (*p && *p != '\n' && *p != '\r') {
         if (*p == '"' && (p == start || p[-1] != '\\'))
            in_str = !in_str;
         else if (!in_str) {
            if (*p == '{') brace_depth++;
            else if (*p == '}') {
               if (brace_depth == 0) break;
               brace_depth--;
            } else if (*p == ',' && brace_depth == 0) {
               break;
            }
         }
         p++;
      }
      if (cur == idx) {
         *out_start = start;
         *out_len = (size_t)(p - start);
         return true;
      }
      if (*p == ',') {
         p++;
         cur++;
      } else {
         break;
      }
   }
   return false;
}

static bool
dxil_ir_parse_md_ref(const char *s, size_t len, uint32_t *out_id)
{
   const char *end = s + len;
   while (s < end && (*s == ' ' || *s == '\t')) s++;
   if (s >= end || *s != '!')
      return false;
   s++;
   if (s >= end || !isdigit((unsigned char)*s))
      return false;
   char *ep = NULL;
   unsigned long v = strtoul(s, &ep, 10);
   if (ep == s)
      return false;
   *out_id = (uint32_t)v;
   return true;
}

static bool
dxil_ir_parse_int_op(const char *s, size_t len, uint32_t *out_val)
{
   const char *end = s + len;
   const char *p = s;
   while (p < end && *p != ' ') p++;
   while (p < end && *p == ' ') p++;
   if (p >= end || (*p != '-' && !isdigit((unsigned char)*p)))
      return false;
   char *ep = NULL;
   long v = strtol(p, &ep, 10);
   if (ep == p || v < 0)
      return false;
   *out_val = (uint32_t)v;
   return true;
}

/* Extract DXIL output signature (semantic, semantic_index, start_row) from
 * !dx.entryPoints in disassembled LLVM IR for Stream Output mapping. */
static void
parse_dxil_out_sig(dxil_spv_parsed_blob blob,
                   struct aurora_d3d12_sig_elem **out_elems,
                   uint32_t *out_count)
{
   *out_elems = NULL;
   *out_count = 0;
   const char *ir = NULL;
   if (dxil_spv_parsed_blob_get_disassembled_ir(blob, &ir) != DXIL_SPV_SUCCESS ||
       !ir)
      return;

   const char *ep_decl = strstr(ir, "!dx.entryPoints = !{");
   if (!ep_decl)
      return;
   ep_decl += strlen("!dx.entryPoints = !{");

   const char *op = NULL;
   size_t olen = 0;
   uint32_t ep_id = 0;
   if (!dxil_ir_md_operand(ep_decl, 0, &op, &olen) ||
       !dxil_ir_parse_md_ref(op, olen, &ep_id))
      return;

   const char *ep_body = dxil_ir_find_md(ir, ep_id);
   uint32_t sigs_id = 0;
   if (!ep_body || !dxil_ir_md_operand(ep_body, 2, &op, &olen) ||
       !dxil_ir_parse_md_ref(op, olen, &sigs_id))
      return;

   const char *sigs_body = dxil_ir_find_md(ir, sigs_id);
   uint32_t out_id = 0;
   if (!sigs_body || !dxil_ir_md_operand(sigs_body, 1, &op, &olen) ||
       !dxil_ir_parse_md_ref(op, olen, &out_id))
      return;

   const char *out_body = dxil_ir_find_md(ir, out_id);
   if (!out_body)
      return;

   struct aurora_d3d12_sig_elem *arr = NULL;
   uint32_t cnt = 0, cap = 0;
   for (uint32_t i = 0; i < 64u; i++) {
      if (!dxil_ir_md_operand(out_body, i, &op, &olen))
         break;
      uint32_t elem_id = 0;
      if (!dxil_ir_parse_md_ref(op, olen, &elem_id))
         continue;
      const char *eb = dxil_ir_find_md(ir, elem_id);
      if (!eb)
         continue;
      const char *name_op = NULL, *idx_op = NULL, *rows_op = NULL, *srow_op = NULL;
      size_t name_len = 0, idx_len = 0, rows_len = 0, srow_len = 0;
      if (!dxil_ir_md_operand(eb, 1, &name_op, &name_len) ||
          !dxil_ir_md_operand(eb, 4, &idx_op, &idx_len) ||
          !dxil_ir_md_operand(eb, 6, &rows_op, &rows_len) ||
          !dxil_ir_md_operand(eb, 8, &srow_op, &srow_len))
         continue;

      /* Parse !"NAME" */
      const char *q1 = memchr(name_op, '"', name_len);
      if (!q1)
         continue;
      const char *q2 = memchr(q1 + 1, '"', (size_t)(name_op + name_len - (q1 + 1)));
      if (!q2)
         continue;
      size_t slen = (size_t)(q2 - (q1 + 1));

      uint32_t rows = 1u, start_row = 0u;
      dxil_ir_parse_int_op(rows_op, rows_len, &rows);
      if (!dxil_ir_parse_int_op(srow_op, srow_len, &start_row))
         continue;
      if (rows == 0) rows = 1u;

      uint32_t idx_md = 0;
      const char *idx_body = NULL;
      if (dxil_ir_parse_md_ref(idx_op, idx_len, &idx_md))
         idx_body = dxil_ir_find_md(ir, idx_md);

      for (uint32_t r = 0; r < rows; r++) {
         uint32_t sem_idx = r;
         if (idx_body) {
            const char *iop = NULL;
            size_t ilen = 0;
            if (dxil_ir_md_operand(idx_body, r, &iop, &ilen))
               dxil_ir_parse_int_op(iop, ilen, &sem_idx);
            else if (dxil_ir_md_operand(idx_body, 0, &iop, &ilen) &&
                     dxil_ir_parse_int_op(iop, ilen, &sem_idx))
               sem_idx += r;
         }
         if (cnt == cap) {
            uint32_t ncap = cap ? cap * 2u : 16u;
            struct aurora_d3d12_sig_elem *na =
               (struct aurora_d3d12_sig_elem *)realloc(arr, ncap * sizeof(*arr));
            if (!na)
               break;
            arr = na;
            cap = ncap;
         }
         struct aurora_d3d12_sig_elem *se = &arr[cnt++];
         memset(se, 0, sizeof(*se));
         size_t copy_n = slen < sizeof(se->semantic) - 1 ? slen : sizeof(se->semantic) - 1;
         memcpy(se->semantic, q1 + 1, copy_n);
         se->semantic[copy_n] = '\0';
         se->semantic_index = sem_idx;
         se->register_index = start_row + r;
      }
   }
   *out_elems = arr;
   *out_count = cnt;
}

/* Scan SPIR-V decorations/variables (before first OpFunction) to detect
 * whether a fragment shader exports BuiltIn SampleMask (SV_Coverage). */
static bool
spirv_exports_sample_mask(const uint32_t *words, size_t word_count)
{
   if (!words || word_count < 5u || words[0] != 0x07230203u)
      return false;

   uint32_t sm_ids[16];
   uint32_t sm_count = 0;
   size_t pos = 5u;
   while (pos < word_count) {
      uint32_t hdr = words[pos];
      uint32_t wc = hdr >> 16;
      uint32_t op = hdr & 0xFFFFu;
      if (wc == 0 || pos + wc > word_count)
         break;
      if (op == 54u /* SpvOpFunction */)
         break;
      if (op == 71u /* SpvOpDecorate */ && wc >= 4u &&
          words[pos + 2] == 11u /* SpvDecorationBuiltIn */ &&
          words[pos + 3] == 20u /* SpvBuiltInSampleMask */) {
         if (sm_count < 16u)
            sm_ids[sm_count++] = words[pos + 1];
      } else if (op == 59u /* SpvOpVariable */ && wc >= 4u &&
                 words[pos + 3] == 3u /* SpvStorageClassOutput */) {
         uint32_t var_id = words[pos + 2];
         for (uint32_t i = 0; i < sm_count; i++) {
            if (sm_ids[i] == var_id)
               return true;
         }
      }
      pos += wc;
   }
   return false;
}

/* MS -> PS inter-stage IO map (preserves PerPrimitiveEXT and location/component). */
struct mesh_io_entry {
   char semantic[64];
   uint32_t semantic_index;
   uint32_t location;
   uint32_t component;
   uint32_t flags;
};

struct mesh_io_map {
   struct mesh_io_entry entries[64];
   uint32_t count;
   bool missing_input;
};

static dxil_spv_bool
mesh_stage_output_capture_cb(void *userdata,
                             const dxil_spv_d3d_shader_stage_io *d3d_out,
                             dxil_spv_vulkan_shader_stage_io *vk_out)
{
   struct mesh_io_map *map = (struct mesh_io_map *)userdata;
   if (!map || !d3d_out || !vk_out)
      return DXIL_SPV_TRUE;
   for (uint32_t i = 0; i < map->count; i++) {
      if (ascii_ieq(map->entries[i].semantic, d3d_out->semantic) &&
          map->entries[i].semantic_index == d3d_out->semantic_index)
         return DXIL_SPV_FALSE;
   }
   if (map->count < 64u) {
      struct mesh_io_entry *e = &map->entries[map->count++];
      memset(e, 0, sizeof(*e));
      if (d3d_out->semantic)
         snprintf(e->semantic, sizeof(e->semantic), "%s", d3d_out->semantic);
      e->semantic_index = d3d_out->semantic_index;
      e->location = vk_out->location;
      e->component = vk_out->component;
      e->flags = vk_out->flags;
   }
   return DXIL_SPV_TRUE;
}

static dxil_spv_bool
mesh_stage_input_remap_cb(void *userdata,
                          const dxil_spv_d3d_shader_stage_io *d3d_in,
                          dxil_spv_vulkan_shader_stage_io *vk_in)
{
   struct mesh_io_map *map = (struct mesh_io_map *)userdata;
   if (!map || !d3d_in || !vk_in)
      return DXIL_SPV_FALSE;
   for (uint32_t i = 0; i < map->count; i++) {
      if (ascii_ieq(map->entries[i].semantic, d3d_in->semantic) &&
          map->entries[i].semantic_index == d3d_in->semantic_index) {
         vk_in->location = map->entries[i].location;
         vk_in->component = map->entries[i].component;
         vk_in->flags = map->entries[i].flags;
         return DXIL_SPV_TRUE;
      }
   }
   map->missing_input = true;
   aurora_d3d12_log("MS->PS IO mismatch: PS reads '%s%u' not exported by MS",
                    d3d_in->semantic ? d3d_in->semantic : "",
                    d3d_in->semantic_index);
   return DXIL_SPV_FALSE;
}

struct so_remap_ctx {
   const struct aurora_d3d12_shader *so_sh;
   const struct aurora_d3d12_sig_elem *out_sig;
   uint32_t num_out_sig;
};

static dxil_spv_bool
remap_so_cb(void *userdata,
            const dxil_spv_d3d_stream_output *d3d_out,
            dxil_spv_vulkan_stream_output *vk_out)
{
   const struct so_remap_ctx *ctx = (const struct so_remap_ctx *)userdata;
   memset(vk_out, 0, sizeof(*vk_out));
   if (!ctx || !ctx->so_sh || !ctx->so_sh->has_stream_output || !ctx->so_sh->so_entries) {
      vk_out->enable = DXIL_SPV_FALSE;
      return DXIL_SPV_TRUE;
   }
   const struct aurora_d3d12_shader *sh = ctx->so_sh;

   /* Resolve (semantic, semantic_index) -> D3D12 RegisterIndex via the
    * compiled shader's OSGN/DXIL output signature so distinct semantics with
    * semantic_index 0 (e.g. SV_POSITION0 + COLOR0) map to distinct registers. */
   bool found_reg = false;
   uint32_t target_reg = d3d_out->semantic_index;
   if (d3d_out->semantic && ctx->out_sig && ctx->num_out_sig > 0) {
      for (uint32_t s = 0; s < ctx->num_out_sig; s++) {
         if (ascii_ieq(ctx->out_sig[s].semantic, d3d_out->semantic) &&
             ctx->out_sig[s].semantic_index == d3d_out->semantic_index) {
            target_reg = ctx->out_sig[s].register_index;
            found_reg = true;
            break;
         }
      }
   }
   (void)found_reg;

   uint32_t offsets[AURORA_D3D12_MAX_SO_TARGETS] = { 0 };
   uint32_t slot_totals[AURORA_D3D12_MAX_SO_TARGETS] = { 0 };
   for (uint32_t i = 0; i < sh->so_num_entries; i++) {
      const D3D12DDIARG_STREAM_OUTPUT_DECLARATION_ENTRY *e = &sh->so_entries[i];
      uint32_t slot = e->OutputSlot < AURORA_D3D12_MAX_SO_TARGETS ? e->OutputSlot : 0;
      uint32_t comps = 0;
      for (uint32_t b = 0; b < 4; b++)
         if (e->RegisterMask & (1u << b)) comps++;
      slot_totals[slot] += comps * 4u;
   }

   for (uint32_t i = 0; i < sh->so_num_entries; i++) {
      const D3D12DDIARG_STREAM_OUTPUT_DECLARATION_ENTRY *e = &sh->so_entries[i];
      uint32_t slot = e->OutputSlot < AURORA_D3D12_MAX_SO_TARGETS ? e->OutputSlot : 0;
      uint32_t comps = 0;
      for (uint32_t b = 0; b < 4; b++)
         if (e->RegisterMask & (1u << b)) comps++;
      if (e->RegisterIndex == target_reg && e->RegisterMask != 0) {
         vk_out->offset = offsets[slot];
         vk_out->stride = (slot < sh->so_num_strides && sh->so_strides[slot])
                             ? sh->so_strides[slot]
                             : slot_totals[slot];
         vk_out->buffer_index = slot;
         vk_out->enable = DXIL_SPV_TRUE;
         return DXIL_SPV_TRUE;
      }
      offsets[slot] += comps * 4u;
   }
   /* Output is not captured by stream-out: keep compiling cleanly. */
   vk_out->enable = DXIL_SPV_FALSE;
   return DXIL_SPV_TRUE;
}

static void
dxil_spv_log_bridge(void *userdata, dxil_spv_log_level level, const char *msg)
{
   (void)userdata;
   if (level >= DXIL_SPV_LOG_LEVEL_WARN && msg)
      aurora_d3d12_log("dxil-spirv[%d]: %s", (int)level, msg);
}

/* An alpha-equation blend factor applied to the R channel of an A8 target
 * stored as R8 with alpha swizzled into R: "alpha" of the source and
 * destination is now their R. */
static VkBlendFactor
a8_alpha_factor_in_r(VkBlendFactor f)
{
   switch (f) {
   case VK_BLEND_FACTOR_SRC_ALPHA:
   case VK_BLEND_FACTOR_SRC_COLOR:
      return VK_BLEND_FACTOR_SRC_COLOR;
   case VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA:
   case VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR:
      return VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR;
   case VK_BLEND_FACTOR_DST_ALPHA:
   case VK_BLEND_FACTOR_DST_COLOR:
      return VK_BLEND_FACTOR_DST_COLOR;
   case VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA:
   case VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR:
      return VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR;
   case VK_BLEND_FACTOR_CONSTANT_COLOR:
      return VK_BLEND_FACTOR_CONSTANT_ALPHA;
   case VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR:
      return VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA;
   case VK_BLEND_FACTOR_SRC_ALPHA_SATURATE:
      return VK_BLEND_FACTOR_ONE;
   default:
      return f;
   }
}

static bool
blend_uses_dual_src(const struct aurora_d3d12_blend_state *bs)
{
   if (!bs)
      return false;
   for (uint32_t i = 0; i < AURORA_D3D12_MAX_RTVS; i++) {
      const D3D12DDI_RENDER_TARGET_BLEND_DESC *rt = &bs->desc.RenderTarget[i];
      if (!rt->BlendEnable)
         continue;
      D3D12DDI_BLEND factors[4] = {
         rt->SrcBlend, rt->DestBlend, rt->SrcBlendAlpha, rt->DestBlendAlpha,
      };
      for (int k = 0; k < 4; k++) {
         if (factors[k] == D3D12DDI_BLEND_SRC1_COLOR ||
             factors[k] == D3D12DDI_BLEND_INV_SRC1_COLOR ||
             factors[k] == D3D12DDI_BLEND_SRC1_ALPHA ||
             factors[k] == D3D12DDI_BLEND_INV_SRC1_ALPHA)
            return true;
      }
      if (!bs->desc.IndependentBlendEnable)
         break;
   }
   return false;
}

static VkShaderModule
compile_shader_for_pso(struct aurora_d3d12_device *dev,
                       struct aurora_d3d12_pso *pso,
                       struct aurora_d3d12_shader *sh,
                       VkShaderStageFlags stage_flag,
                       uint32_t *io_patch_loc_offset,
                       struct mesh_io_map *mesh_io,
                       HRESULT *out_hr)
{
   if (out_hr)
      *out_hr = E_FAIL;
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
      .sh = sh,
   };
   dxil_spv_converter_set_cbv_remapper(conv, remap_cbv_cb, &rctx);
   dxil_spv_converter_set_srv_remapper(conv, remap_srv_cb, &rctx);
   dxil_spv_converter_set_uav_remapper(conv, remap_uav_cb, &rctx);
   dxil_spv_converter_set_sampler_remapper(conv, remap_sampler_cb, &rctx);

   struct aurora_d3d12_sig_elem *dxil_out_sig = NULL;
   uint32_t dxil_out_sig_cnt = 0;
   struct so_remap_ctx so_ctx = { 0 };
   const struct aurora_d3d12_shader *so_sh =
      (pso->so_source && stage_flag == pso->so_stage) ? pso->so_source : sh;
   if (so_sh->has_stream_output && so_sh->so_num_entries > 0 &&
       dev->vk_caps.ext_transform_feedback) {
      so_ctx.so_sh = so_sh;
      if (sh->out_sig && sh->num_out_sig > 0) {
         so_ctx.out_sig = sh->out_sig;
         so_ctx.num_out_sig = sh->num_out_sig;
      } else if (sh->is_dxil) {
         parse_dxil_out_sig(blob, &dxil_out_sig, &dxil_out_sig_cnt);
         so_ctx.out_sig = dxil_out_sig;
         so_ctx.num_out_sig = dxil_out_sig_cnt;
      }
      dxil_spv_converter_set_stream_output_remapper(conv, remap_so_cb, &so_ctx);
   }

   if (mesh_io) {
      if (stage_flag == VK_SHADER_STAGE_MESH_BIT_EXT)
         dxil_spv_converter_set_stage_output_remapper(
            conv, mesh_stage_output_capture_cb, mesh_io);
      else if (stage_flag == VK_SHADER_STAGE_FRAGMENT_BIT && pso->is_mesh)
         dxil_spv_converter_set_stage_input_remapper(
            conv, mesh_stage_input_remap_cb, mesh_io);
   }

   if (stage_flag == VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT &&
       io_patch_loc_offset && *io_patch_loc_offset > 0) {
      dxil_spv_converter_set_patch_location_offset(conv, *io_patch_loc_offset);
   }

   if (pso->rootsig && pso->rootsig->push_constant_bytes > 0) {
      dxil_spv_converter_set_root_constant_word_count(
         conv, pso->rootsig->push_constant_bytes / 4u);
   }

   const struct aurora_d3d12_vk_caps *caps = &dev->vk_caps;

   dxil_spv_option_scalar_block_layout opt_scalar = {
      .base = { DXIL_SPV_OPTION_SCALAR_BLOCK_LAYOUT },
      .supported = caps->scalar_block_layout ? DXIL_SPV_TRUE : DXIL_SPV_FALSE,
      .supports_per_component_robustness = DXIL_SPV_FALSE,
   };
   dxil_spv_converter_add_option(conv, &opt_scalar.base);

   dxil_spv_option_shader_demote_to_helper opt_demote = {
      .base = { DXIL_SPV_OPTION_SHADER_DEMOTE_TO_HELPER },
      .supported = caps->demote_to_helper ? DXIL_SPV_TRUE : DXIL_SPV_FALSE,
   };
   dxil_spv_converter_add_option(conv, &opt_demote.base);

   dxil_spv_option_typed_uav_read_without_format opt_uav_rw = {
      .base = { DXIL_SPV_OPTION_TYPED_UAV_READ_WITHOUT_FORMAT },
      .supported = caps->storage_image_read_without_format ? DXIL_SPV_TRUE : DXIL_SPV_FALSE,
   };
   dxil_spv_converter_add_option(conv, &opt_uav_rw.base);

   dxil_spv_option_ssbo_alignment opt_ssbo_align = {
      .base = { DXIL_SPV_OPTION_SSBO_ALIGNMENT },
      .alignment = 1,
   };
   dxil_spv_converter_add_option(conv, &opt_ssbo_align.base);

   if (caps->shader_float16 && caps->shader_int16) {
      dxil_spv_option_min_precision_native_16bit opt_16 = {
         .base = { DXIL_SPV_OPTION_MIN_PRECISION_NATIVE_16BIT },
         .enabled = DXIL_SPV_TRUE,
      };
      dxil_spv_converter_add_option(conv, &opt_16.base);
   }

   if (caps->storage_io_16bit) {
      dxil_spv_option_storage_input_output_16bit opt_io16 = {
         .base = { DXIL_SPV_OPTION_STORAGE_INPUT_OUTPUT_16BIT },
         .supported = DXIL_SPV_TRUE,
      };
      dxil_spv_converter_add_option(conv, &opt_io16.base);
   }

   if (caps->ext_barycentric) {
      dxil_spv_option_barycentric_khr opt_bary = {
         .base = { DXIL_SPV_OPTION_BARYCENTRIC_KHR },
         .supported = DXIL_SPV_TRUE,
      };
      dxil_spv_converter_add_option(conv, &opt_bary.base);
   }

   if (caps->ext_float_controls2) {
      dxil_spv_options_float_controls_2 opt_fc2 = {
         .base = { DXIL_SPV_OPTION_FLOAT_CONTROLS_2 },
         .supported = DXIL_SPV_TRUE,
      };
      dxil_spv_converter_add_option(conv, &opt_fc2.base);
   }

   if (caps->ext_quad_control || caps->ext_maximal_reconvergence) {
      dxil_spv_option_quad_control_reconvergence opt_quad = {
         .base = { DXIL_SPV_OPTION_QUAD_CONTROL_RECONVERGENCE },
         .supports_quad_control = caps->ext_quad_control ? DXIL_SPV_TRUE : DXIL_SPV_FALSE,
         .supports_maximal_reconvergence =
            caps->ext_maximal_reconvergence ? DXIL_SPV_TRUE : DXIL_SPV_FALSE,
         .force_maximal_reconvergence = DXIL_SPV_FALSE,
      };
      dxil_spv_converter_add_option(conv, &opt_quad.base);
   }

   if (caps->ext_compute_derivatives) {
      dxil_spv_option_compute_shader_derivatives opt_csd = {
         .base = { DXIL_SPV_OPTION_COMPUTE_SHADER_DERIVATIVES },
         .supports_nv = DXIL_SPV_FALSE,
         .supports_khr = DXIL_SPV_TRUE,
      };
      dxil_spv_converter_add_option(conv, &opt_csd.base);

      dxil_spv_option_compute_shader_derivatives_quad opt_csdq = {
         .base = { DXIL_SPV_OPTION_COMPUTE_SHADER_DERIVATIVES_QUAD },
         .supports_quad = DXIL_SPV_TRUE,
      };
      dxil_spv_converter_add_option(conv, &opt_csdq.base);
   }

   if (caps->ext_int_dot_product) {
      dxil_spv_option_shader_i8_dot opt_dot = {
         .base = { DXIL_SPV_OPTION_SHADER_I8_DOT },
         .supported = DXIL_SPV_TRUE,
      };
      dxil_spv_converter_add_option(conv, &opt_dot.base);
   }

   dxil_spv_option_denorm_preserve_support opt_denorm = {
      .base = { DXIL_SPV_OPTION_DENORM_PRESERVE_SUPPORT },
      .supports_float16_denorm_preserve = caps->shader_float16 ? DXIL_SPV_TRUE : DXIL_SPV_FALSE,
      .supports_float64_denorm_preserve = DXIL_SPV_FALSE,
   };
   dxil_spv_converter_add_option(conv, &opt_denorm.base);

   if (caps->subgroup_size > 0) {
      dxil_spv_option_subgroup_properties opt_sg = {
         .base = { DXIL_SPV_OPTION_SUBGROUP_PROPERTIES },
         .minimum_size = caps->subgroup_size,
         .maximum_size = caps->subgroup_size,
      };
      dxil_spv_converter_add_option(conv, &opt_sg.base);
   }

   /* A8_UNORM render targets are VK_FORMAT_R8_UNORM: emit SV_Target.a in R
    * (and R in A, since the swizzle must be a permutation). */
   unsigned rt_swizzles[AURORA_D3D12_MAX_RTVS];
   bool any_a8_rt = false;
   if (stage_flag == VK_SHADER_STAGE_FRAGMENT_BIT) {
      for (uint32_t i = 0; i < AURORA_D3D12_MAX_RTVS; i++) {
         const bool a8 = i < pso->num_rtvs &&
                         pso->rtv_formats[i] == DXGI_FORMAT_A8_UNORM;
         rt_swizzles[i] = a8 ? (3u | (1u << 2) | (2u << 4) | (0u << 6))
                             : (0u | (1u << 2) | (2u << 4) | (3u << 6));
         any_a8_rt |= a8;
      }
   }
   dxil_spv_option_output_swizzle opt_swz = {
      .base = { DXIL_SPV_OPTION_OUTPUT_SWIZZLE },
      .swizzles = rt_swizzles,
      .swizzle_count = AURORA_D3D12_MAX_RTVS,
   };
   if (any_a8_rt)
      dxil_spv_converter_add_option(conv, &opt_swz.base);

   /* GetRenderTargetSampleCount() is the PSO's sample count
    * (test_shader_get_render_target_sample_count). */
   dxil_spv_option_rasterizer_sample_count opt_rsc = {
      .base = { DXIL_SPV_OPTION_RASTERIZER_SAMPLE_COUNT },
      .sample_count = pso->sample_count ? pso->sample_count : 1u,
      .spec_constant = DXIL_SPV_FALSE,
   };
   if (stage_flag == VK_SHADER_STAGE_FRAGMENT_BIT)
      dxil_spv_converter_add_option(conv, &opt_rsc.base);

   if (stage_flag == VK_SHADER_STAGE_FRAGMENT_BIT &&
       caps->dual_src_blend && blend_uses_dual_src(pso->blend)) {
      dxil_spv_option_dual_source_blending opt_dsb = {
         .base = { DXIL_SPV_OPTION_DUAL_SOURCE_BLENDING },
         .enabled = DXIL_SPV_TRUE,
      };
      dxil_spv_converter_add_option(conv, &opt_dsb.base);
   }

   if (pso->view_instance_count > 0 &&
       stage_flag != VK_SHADER_STAGE_COMPUTE_BIT) {
      bool is_last_prerast = false;
      if (pso->is_mesh)
         is_last_prerast = (stage_flag == VK_SHADER_STAGE_MESH_BIT_EXT);
      else if (pso->gs && !pso->so_source)
         is_last_prerast = (stage_flag == VK_SHADER_STAGE_GEOMETRY_BIT);
      else if (pso->ds_sh)
         is_last_prerast = (stage_flag == VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT);
      else
         is_last_prerast = (stage_flag == VK_SHADER_STAGE_VERTEX_BIT);

      dxil_spv_option_view_instancing opt_vi = {
         .base = { DXIL_SPV_OPTION_VIEW_INSTANCING },
         .enabled = DXIL_SPV_TRUE,
         .last_pre_rasterization_stage =
            is_last_prerast ? DXIL_SPV_TRUE : DXIL_SPV_FALSE,
         .view_index_to_view_instance_spec_id = 0u,
         .view_instance_to_viewport_spec_id = 1u,
      };
      dxil_spv_converter_add_option(conv, &opt_vi.base);
      dxil_spv_converter_set_meta_descriptor(
         conv, DXIL_SPV_META_DESCRIPTOR_DYNAMIC_VIEW_INSTANCING_OFFSETS,
         DXIL_SPV_META_DESCRIPTOR_KIND_UBO_CONTAINING_CONSTANT, 0, 0);
   }

   r = dxil_spv_converter_run(conv);
   free(dxil_out_sig);
   dxil_out_sig = NULL;
   if (r != DXIL_SPV_SUCCESS) {
      aurora_d3d12_log("dxil_spv_converter_run failed r=%d stage=%d",
                       (int)r, (int)sh->stage);
      if (out_hr && mesh_io && mesh_io->missing_input)
         *out_hr = E_INVALIDARG;
      dxil_spv_converter_free(conv);
      dxil_spv_parsed_blob_free(blob);
      dxil_spv_end_thread_allocator_context();
      return VK_NULL_HANDLE;
   }

   if (pso->view_instance_count > 0 &&
       stage_flag != VK_SHADER_STAGE_COMPUTE_BIT) {
      dxil_spv_bool mv_ok = DXIL_SPV_FALSE;
      if (dxil_spv_converter_is_multiview_compatible(conv, &mv_ok) !=
             DXIL_SPV_SUCCESS ||
          mv_ok == DXIL_SPV_FALSE) {
         aurora_d3d12_log("ViewInstancing stage=%d not multiview-compatible",
                          (int)sh->stage);
         if (out_hr)
            *out_hr = E_NOTIMPL;
         dxil_spv_converter_free(conv);
         dxil_spv_parsed_blob_free(blob);
         dxil_spv_end_thread_allocator_context();
         return VK_NULL_HANDLE;
      }
   }

   if (stage_flag == VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT) {
      unsigned pv = 0, poff = 0;
      if (dxil_spv_converter_get_patch_vertex_count(conv, &pv) == DXIL_SPV_SUCCESS && pv > 0)
         pso->patch_control_points = pv;
      if (io_patch_loc_offset &&
          dxil_spv_converter_get_patch_location_offset(conv, &poff) == DXIL_SPV_SUCCESS)
         *io_patch_loc_offset = poff;
   }

   dxil_spv_compiled_spirv spv = { 0 };
   r = dxil_spv_converter_get_compiled_spirv(conv, &spv);
   VkShaderModule mod = VK_NULL_HANDLE;
   if (r == DXIL_SPV_SUCCESS && spv.data && spv.size >= 20) {
      if (stage_flag == VK_SHADER_STAGE_FRAGMENT_BIT) {
         pso->ps_exports_coverage =
            spirv_exports_sample_mask((const uint32_t *)spv.data,
                                      spv.size / sizeof(uint32_t));
      }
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
      else {
         if (out_hr)
            *out_hr = S_OK;
         aurora_d3d12_log("Compiled shader stage=%d is_dxil=%d -> %zuB SPIR-V (bindings=%u)",
                          (int)sh->stage, sh->is_dxil ? 1 : 0, spv.size,
                          pso->num_bindings);
      }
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
 * Shaders (SM 5.0/5.1 SHEX/SHDR + SM 6.0..6.6 DXIL; 0010 & 0026 + AS/MS + GSSO)
 * ========================================================================= */
/* Program type of runtime shader code: the version token's high word for a
 * raw SM4/5 token stream or DXIL program header, else the SHEX/SHDR/DXIL
 * chunk of a DXBC container. UINT32_MAX when it cannot be found. */
static uint32_t
shader_code_program_type(const UINT *code)
{
   if (code[0] != 0x43425844u)
      return code[0] >> 16;

   const uint8_t *base = (const uint8_t *)code;
   uint32_t total = code[6];
   uint32_t chunks = code[7];
   if (total < 32u || chunks > (total - 32u) / 4u)
      return UINT32_MAX;
   for (uint32_t i = 0; i < chunks; i++) {
      uint32_t off = code[8 + i];
      if (off > total || total - off < 12u)
         continue;
      uint32_t fourcc;
      memcpy(&fourcc, base + off, 4);
      if (fourcc == 0x58454853u /* SHEX */ || fourcc == 0x52444853u /* SHDR */ ||
          fourcc == 0x4C495844u /* DXIL */) {
         uint32_t version;
         memcpy(&version, base + off + 8, 4);
         return version >> 16;
      }
   }
   return UINT32_MAX;
}

static void
create_shader_raw(struct aurora_d3d12_device *dev,
                  enum aurora_d3d12_shader_stage stage,
                  const UINT *code,
                  const D3D12DDIARG_STAGE_IO_SIGNATURES *std_io,
                  const D3D12DDIARG_TESSELLATION_IO_SIGNATURES *tess_io,
                  struct aurora_d3d12_shader *sh)
{
   if (!sh) return;
   memset(sh, 0, sizeof(*sh));
   sh->dev = dev;
   sh->stage = stage;
   sh->program_type = UINT32_MAX;
   if (!code) return;
   sh->program_type = shader_code_program_type(code);

   /* Case A: Full 'DXBC' container (code[0] == 0x43425844, total size code[6])
    * Case B: Raw DXIL program header (code[2] == 0x4C495844 'DXIL',
    *         bitcode at (uint8_t *)&code[2] + code[4], length code[5])
    * Case C: Raw SM 5.0/5.1 SHEX/SHDR token stream (length in dwords = code[1]) */
   if (code[0] == 0x43425844u) {
      size_t sz = (size_t)code[6];
      sh->is_dxil = false;
      sh->bytecode = malloc(sz);
      if (sh->bytecode) {
         memcpy(sh->bytecode, code, sz);
         sh->bytecode_size = sz;
      }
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
   } else {
      size_t code_bytes = (size_t)code[1] * 4u;
      sh->is_dxil = false;
      const D3D12DDIARG_SIGNATURE_ENTRY_0012 *in_sig = NULL, *out_sig = NULL, *pc_sig = NULL;
      UINT in_cnt = 0, out_cnt = 0, pc_cnt = 0;
      if ((stage == AURORA_STAGE_HS || stage == AURORA_STAGE_DS) && tess_io) {
         in_sig = tess_io->pInputSignature;
         in_cnt = tess_io->NumInputSignatureEntries;
         out_sig = tess_io->pOutputSignature;
         out_cnt = tess_io->NumOutputSignatureEntries;
         pc_sig = tess_io->pPatchConstantSignature;
         pc_cnt = tess_io->NumPatchConstantSignatureEntries;
      } else if (std_io) {
         in_sig = std_io->pInputSignature;
         in_cnt = std_io->NumInputSignatureEntries;
         out_sig = std_io->pOutputSignature;
         out_cnt = std_io->NumOutputSignatureEntries;
      }
      sh->num_input_elems = in_cnt;
      sh->num_output_elems = out_cnt;
      sh->bytecode = wrap_shex_as_dxbc(code, code_bytes,
                                       in_sig, in_cnt,
                                       out_sig, out_cnt,
                                       pc_sig, pc_cnt,
                                       &sh->bytecode_size);
   }

   if (!sh->is_dxil && sh->bytecode && sh->bytecode_size >= 32u) {
      parse_dxbc_out_sig((const uint8_t *)sh->bytecode, sh->bytecode_size,
                         &sh->out_sig, &sh->num_out_sig);
   }
}

static SIZE_T APIENTRY
aurora_d3d12_CalcPrivateShaderSize_0010(
   D3D12DDI_HDEVICE hDevice,
   CONST D3D12DDIARG_CREATE_SHADER_0010 *pArgs)
{
   (void)hDevice; (void)pArgs;
   return sizeof(struct aurora_d3d12_shader);
}

static SIZE_T APIENTRY
aurora_d3d12_CalcPrivateShaderSize_0026(
   D3D12DDI_HDEVICE hDevice,
   CONST D3D12DDIARG_CREATE_SHADER_0026 *pArgs)
{
   (void)hDevice; (void)pArgs;
   return sizeof(struct aurora_d3d12_shader);
}

static SIZE_T APIENTRY
aurora_d3d12_CalcPrivateGSSOSize_0010(
   D3D12DDI_HDEVICE hDevice,
   CONST D3D12DDIARG_CREATE_GEOMETRY_SHADER_WITH_STREAM_OUTPUT_0010 *pArgs)
{
   (void)hDevice; (void)pArgs;
   return sizeof(struct aurora_d3d12_shader);
}

static SIZE_T APIENTRY
aurora_d3d12_CalcPrivateGSSOSize_0026(
   D3D12DDI_HDEVICE hDevice,
   CONST D3D12DDIARG_CREATE_GEOMETRY_SHADER_WITH_STREAM_OUTPUT_0026 *pArgs)
{
   (void)hDevice; (void)pArgs;
   return sizeof(struct aurora_d3d12_shader);
}

static void
attach_so_metadata(struct aurora_d3d12_shader *sh,
                   const D3D12DDIARG_STREAM_OUTPUT_DECLARATION_ENTRY *entries,
                   UINT num_entries,
                   const UINT *strides,
                   UINT num_strides,
                   UINT rasterized_stream)
{
   if (!sh) return;
   sh->has_stream_output = true;
   sh->so_rasterized_stream = rasterized_stream;
   if (entries && num_entries > 0) {
      sh->so_entries = (D3D12DDIARG_STREAM_OUTPUT_DECLARATION_ENTRY *)malloc(
         num_entries * sizeof(*sh->so_entries));
      if (sh->so_entries) {
         memcpy(sh->so_entries, entries, num_entries * sizeof(*sh->so_entries));
         sh->so_num_entries = num_entries;
      }
   }
   if (strides && num_strides > 0) {
      uint32_t ns = num_strides < AURORA_D3D12_MAX_SO_TARGETS
                       ? num_strides : AURORA_D3D12_MAX_SO_TARGETS;
      sh->so_num_strides = ns;
      for (uint32_t i = 0; i < ns; i++)
         sh->so_strides[i] = strides[i];
   }
}

#define DEF_CREATE_SHADER_0010(name, stage_enum, is_tess) \
static VOID APIENTRY \
aurora_d3d12_##name##_0010(D3D12DDI_HDEVICE hDevice, \
                           CONST D3D12DDIARG_CREATE_SHADER_0010 *pArgs, \
                           D3D12DDI_HSHADER hShader) \
{ \
   if (!pArgs) return; \
   create_shader_raw((struct aurora_d3d12_device *)hDevice.pDrvPrivate, \
                     stage_enum, pArgs->pShaderCode, \
                     (is_tess) ? NULL : pArgs->IOSignatures.Standard, \
                     (is_tess) ? pArgs->IOSignatures.Tessellation : NULL, \
                     (struct aurora_d3d12_shader *)hShader.pDrvPrivate); \
}

#define DEF_CREATE_SHADER_0026(name, stage_enum, is_tess) \
static VOID APIENTRY \
aurora_d3d12_##name##_0026(D3D12DDI_HDEVICE hDevice, \
                           CONST D3D12DDIARG_CREATE_SHADER_0026 *pArgs, \
                           D3D12DDI_HSHADER hShader) \
{ \
   if (!pArgs) return; \
   create_shader_raw((struct aurora_d3d12_device *)hDevice.pDrvPrivate, \
                     stage_enum, pArgs->pShaderCode, \
                     (is_tess) ? NULL : pArgs->IOSignatures.Standard, \
                     (is_tess) ? pArgs->IOSignatures.Tessellation : NULL, \
                     (struct aurora_d3d12_shader *)hShader.pDrvPrivate); \
}

DEF_CREATE_SHADER_0010(CreateVertexShader, AURORA_STAGE_VS, false)
DEF_CREATE_SHADER_0010(CreatePixelShader, AURORA_STAGE_PS, false)
DEF_CREATE_SHADER_0010(CreateGeometryShader, AURORA_STAGE_GS, false)
DEF_CREATE_SHADER_0010(CreateComputeShader, AURORA_STAGE_CS, false)
DEF_CREATE_SHADER_0010(CreateHullShader, AURORA_STAGE_HS, true)
DEF_CREATE_SHADER_0010(CreateDomainShader, AURORA_STAGE_DS, true)

DEF_CREATE_SHADER_0026(CreateVertexShader, AURORA_STAGE_VS, false)
DEF_CREATE_SHADER_0026(CreatePixelShader, AURORA_STAGE_PS, false)
DEF_CREATE_SHADER_0026(CreateGeometryShader, AURORA_STAGE_GS, false)
DEF_CREATE_SHADER_0026(CreateComputeShader, AURORA_STAGE_CS, false)
DEF_CREATE_SHADER_0026(CreateHullShader, AURORA_STAGE_HS, true)
DEF_CREATE_SHADER_0026(CreateDomainShader, AURORA_STAGE_DS, true)
DEF_CREATE_SHADER_0026(CreateAmplificationShader, AURORA_STAGE_AS, false)
DEF_CREATE_SHADER_0026(CreateMeshShader, AURORA_STAGE_MS, false)

static VOID APIENTRY
aurora_d3d12_CreateGSSO_0010(
   D3D12DDI_HDEVICE hDevice,
   CONST D3D12DDIARG_CREATE_GEOMETRY_SHADER_WITH_STREAM_OUTPUT_0010 *pArgs,
   D3D12DDI_HSHADER hShader)
{
   struct aurora_d3d12_shader *sh =
      (struct aurora_d3d12_shader *)hShader.pDrvPrivate;
   if (!sh || !pArgs) return;
   create_shader_raw((struct aurora_d3d12_device *)hDevice.pDrvPrivate,
                     AURORA_STAGE_GS, pArgs->CreateShader.pShaderCode,
                     pArgs->CreateShader.IOSignatures.Standard, NULL, sh);
   attach_so_metadata(sh, pArgs->pOutputStreamDecl, pArgs->NumEntries,
                      pArgs->BufferStridesInBytes, pArgs->NumStrides,
                      pArgs->RasterizedStream);
}

static VOID APIENTRY
aurora_d3d12_CreateGSSO_0026(
   D3D12DDI_HDEVICE hDevice,
   CONST D3D12DDIARG_CREATE_GEOMETRY_SHADER_WITH_STREAM_OUTPUT_0026 *pArgs,
   D3D12DDI_HSHADER hShader)
{
   struct aurora_d3d12_shader *sh =
      (struct aurora_d3d12_shader *)hShader.pDrvPrivate;
   if (!sh || !pArgs) return;
   create_shader_raw((struct aurora_d3d12_device *)hDevice.pDrvPrivate,
                     AURORA_STAGE_GS, pArgs->CreateShader.pShaderCode,
                     pArgs->CreateShader.IOSignatures.Standard, NULL, sh);
   attach_so_metadata(sh, pArgs->pOutputStreamDecl, pArgs->NumEntries,
                      pArgs->BufferStridesInBytes, pArgs->NumStrides,
                      pArgs->RasterizedStream);
}

static VOID APIENTRY
aurora_d3d12_DestroyShader(D3D12DDI_HDEVICE hDevice, D3D12DDI_HSHADER hShader)
{
   (void)hDevice;
   struct aurora_d3d12_shader *sh =
      (struct aurora_d3d12_shader *)hShader.pDrvPrivate;
   if (!sh) return;
   free(sh->bytecode);
   free(sh->out_sig);
   free(sh->so_entries);
   memset(sh, 0, sizeof(*sh));
}

static HRESULT APIENTRY
aurora_d3d12_RetrieveShaderComment(
   D3D12DDI_HDEVICE hDevice,
   D3D12DDI_HPIPELINESTATE hPSO,
   WCHAR *pBuffer,
   SIZE_T *pCharCount)
{
   (void)hDevice;
   (void)hPSO;
   if (pBuffer && pCharCount && *pCharCount > 0)
      pBuffer[0] = 0;
   if (pCharCount)
      *pCharCount = 1;
   return S_OK;
}

/* =========================================================================
 * Pipeline State Objects (Compute, Graphics VS/HS/DS/GS/PS, Mesh AS/MS/PS)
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

static VkLogicOp
conv_logic_op(D3D12DDI_LOGIC_OP op)
{
   switch (op) {
   case D3D12DDI_LOGIC_OP_CLEAR: return VK_LOGIC_OP_CLEAR;
   case D3D12DDI_LOGIC_OP_SET: return VK_LOGIC_OP_SET;
   case D3D12DDI_LOGIC_OP_COPY: return VK_LOGIC_OP_COPY;
   case D3D12DDI_LOGIC_OP_COPY_INVERTED: return VK_LOGIC_OP_COPY_INVERTED;
   case D3D12DDI_LOGIC_OP_NOOP: return VK_LOGIC_OP_NO_OP;
   case D3D12DDI_LOGIC_OP_INVERT: return VK_LOGIC_OP_INVERT;
   case D3D12DDI_LOGIC_OP_AND: return VK_LOGIC_OP_AND;
   case D3D12DDI_LOGIC_OP_NAND: return VK_LOGIC_OP_NAND;
   case D3D12DDI_LOGIC_OP_OR: return VK_LOGIC_OP_OR;
   case D3D12DDI_LOGIC_OP_NOR: return VK_LOGIC_OP_NOR;
   case D3D12DDI_LOGIC_OP_XOR: return VK_LOGIC_OP_XOR;
   case D3D12DDI_LOGIC_OP_EQUIV: return VK_LOGIC_OP_EQUIVALENT;
   case D3D12DDI_LOGIC_OP_AND_REVERSE: return VK_LOGIC_OP_AND_REVERSE;
   case D3D12DDI_LOGIC_OP_AND_INVERTED: return VK_LOGIC_OP_AND_INVERTED;
   case D3D12DDI_LOGIC_OP_OR_REVERSE: return VK_LOGIC_OP_OR_REVERSE;
   case D3D12DDI_LOGIC_OP_OR_INVERTED: return VK_LOGIC_OP_OR_INVERTED;
   default: return VK_LOGIC_OP_COPY;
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
   VkDescriptorBindingFlags bflags[AURORA_D3D12_MAX_PSO_BINDINGS];
   bool use_uab = dev->vk_caps.descriptor_indexing;

   uint32_t set0_cnt = 0;
   for (uint32_t i = 0; i < pso->num_bindings; i++) {
      if (pso->bindings[i].vk_set != 0)
         continue;
      vkb[set0_cnt].binding = pso->bindings[i].vk_binding;
      vkb[set0_cnt].descriptorType = pso->bindings[i].vk_type;
      vkb[set0_cnt].descriptorCount = pso->bindings[i].count;
      vkb[set0_cnt].stageFlags = pso->bindings[i].stages;
      vkb[set0_cnt].pImmutableSamplers = NULL;

      bflags[set0_cnt] = 0;
      if (use_uab) {
         bflags[set0_cnt] = VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT |
                            VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT;
      }
      set0_cnt++;
   }
   /* Variable descriptor count only on the highest binding of Set 0 if an
    * unbounded overflow binding landed in Set 0. */
   if (use_uab && set0_cnt > 0) {
      for (uint32_t i = 0; i < pso->num_bindings; i++) {
         if (pso->bindings[i].vk_set == 0 &&
             pso->bindings[i].vk_binding == set0_cnt - 1u &&
             pso->bindings[i].is_unbounded) {
            bflags[set0_cnt - 1u] |= VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT;
            break;
         }
      }
   }

   VkDescriptorSetLayout set_layouts[1u + AURORA_D3D12_MAX_BINDLESS_SETS];
   if (set0_cnt > 0) {
      VkDescriptorSetLayoutBindingFlagsCreateInfo bf_ci = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
         .bindingCount = set0_cnt,
         .pBindingFlags = bflags,
      };
      VkDescriptorSetLayoutCreateInfo dsl_ci = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
         .pNext = use_uab ? &bf_ci : NULL,
         .flags = use_uab ? VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT : 0,
         .bindingCount = set0_cnt,
         .pBindings = vkb,
      };
      if (dev->vkt->CreateDescriptorSetLayout(dev->vk_device, &dsl_ci, NULL,
                                              &pso->vk_dsl) != VK_SUCCESS)
         return false;
      set_layouts[0] = pso->vk_dsl;
   } else {
      pso->vk_dsl = VK_NULL_HANDLE;
      set_layouts[0] = dev->empty_dsl;
   }

   uint32_t set_count = 1u;
   for (uint32_t k = 0; k < pso->num_bindless_sets; k++) {
      const struct aurora_d3d12_pso_binding *b =
         &pso->bindings[pso->bindless_binding_idx[k]];
      int bslot = aurora_d3d12_bindless_slot_for_type(b->vk_type);
      if (bslot < 0 || !dev->bindless_dsl[bslot])
         return false;
      set_layouts[set_count++] = dev->bindless_dsl[bslot];
   }

   VkShaderStageFlags pc_stages = pso->is_compute
                                     ? VK_SHADER_STAGE_COMPUTE_BIT
                                     : VK_SHADER_STAGE_ALL_GRAPHICS;
   if (!pso->is_compute && pso->is_mesh)
      pc_stages |= VK_SHADER_STAGE_TASK_BIT_EXT | VK_SHADER_STAGE_MESH_BIT_EXT;

   VkPushConstantRange pcr = {
      .stageFlags = pc_stages,
      .offset = 0,
      .size = pso->push_constant_bytes,
   };
   VkPipelineLayoutCreateInfo pl_ci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = set_count,
      .pSetLayouts = set_layouts,
      .pushConstantRangeCount = pso->push_constant_bytes ? 1u : 0u,
      .pPushConstantRanges = pso->push_constant_bytes ? &pcr : NULL,
   };
   return dev->vkt->CreatePipelineLayout(dev->vk_device, &pl_ci, NULL,
                                         &pso->vk_layout) == VK_SUCCESS;
}

static VkPipeline
compile_graphics_vk_pipeline(struct aurora_d3d12_device *dev,
                             struct aurora_d3d12_pso *pso,
                             VkFormat ds_fmt,
                             uint32_t view_mask,
                             int single_vi)
{
   VkPipelineShaderStageCreateInfo stages[6];
   uint32_t stage_count = 0;

   uint32_t spec_idx_to_id = pso->vi_index_to_id;
   if (single_vi >= 0 && (uint32_t)single_vi < pso->view_instance_count) {
      spec_idx_to_id =
         ((uint32_t)single_vi & 3u) << (pso->view_rt_layers[single_vi] * 2u);
   }
   uint32_t vi_spec_data[2] = { spec_idx_to_id, pso->vi_id_to_viewport };
   VkSpecializationMapEntry vi_spec_entries[2] = {
      { .constantID = 0, .offset = 0, .size = sizeof(uint32_t) },
      { .constantID = 1, .offset = sizeof(uint32_t), .size = sizeof(uint32_t) },
   };
   VkSpecializationInfo vi_spec_info = {
      .mapEntryCount = 2,
      .pMapEntries = vi_spec_entries,
      .dataSize = sizeof(vi_spec_data),
      .pData = vi_spec_data,
   };
   const VkSpecializationInfo *stage_spec =
      (pso->view_instance_count > 0) ? &vi_spec_info : NULL;

   if (pso->is_mesh) {
      if (pso->vk_as) {
         stages[stage_count++] = (VkPipelineShaderStageCreateInfo){
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_TASK_BIT_EXT,
            .module = pso->vk_as,
            .pName = "main",
         };
      }
      if (pso->vk_ms) {
         stages[stage_count++] = (VkPipelineShaderStageCreateInfo){
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_MESH_BIT_EXT,
            .module = pso->vk_ms,
            .pName = "main",
         };
      }
   } else {
      if (pso->vk_vs) {
         stages[stage_count++] = (VkPipelineShaderStageCreateInfo){
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_VERTEX_BIT,
            .module = pso->vk_vs,
            .pName = "main",
         };
      }
      if (pso->vk_hs) {
         stages[stage_count++] = (VkPipelineShaderStageCreateInfo){
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT,
            .module = pso->vk_hs,
            .pName = "main",
         };
      }
      if (pso->vk_ds) {
         stages[stage_count++] = (VkPipelineShaderStageCreateInfo){
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT,
            .module = pso->vk_ds,
            .pName = "main",
         };
      }
      if (pso->vk_gs) {
         stages[stage_count++] = (VkPipelineShaderStageCreateInfo){
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_GEOMETRY_BIT,
            .module = pso->vk_gs,
            .pName = "main",
         };
      }
   }
   if (pso->vk_ps) {
      stages[stage_count++] = (VkPipelineShaderStageCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
         .module = pso->vk_ps,
         .pName = "main",
      };
   }
   if (stage_count == 0)
      return VK_NULL_HANDLE;
   if (stage_spec) {
      for (uint32_t i = 0; i < stage_count; i++)
         stages[i].pSpecializationInfo = stage_spec;
   }

   /* Vertex input (32 slots + InstanceDataStepRate via VK_KHR_vertex_attribute_divisor) */
   VkVertexInputBindingDescription vbinds[AURORA_D3D12_MAX_VBS];
   VkVertexInputBindingDivisorDescriptionKHR vdivs[AURORA_D3D12_MAX_VBS];
   VkVertexInputAttributeDescription vattrs[64];
   uint32_t vbind_count = 0, vdiv_count = 0, vattr_count = 0;
   bool slot_seen[AURORA_D3D12_MAX_VBS] = { false };
   uint32_t slot_running_off[AURORA_D3D12_MAX_VBS] = { 0 };

   if (!pso->is_mesh && pso->input_layout) {
      uint32_t n = pso->input_layout->count < 64 ? pso->input_layout->count : 64;
      for (uint32_t i = 0; i < n; i++) {
         const D3D12DDIARG_INPUT_ELEMENT_DESC *e =
            &pso->input_layout->elements[i];
         if (e->InputSlot >= AURORA_D3D12_MAX_VBS)
            continue;
         bool per_inst = (e->InputSlotClass ==
                          D3D12DDI_INPUT_CLASSIFICIATION_PER_INSTANCE_DATA);
         if (!slot_seen[e->InputSlot]) {
            slot_seen[e->InputSlot] = true;
            vbinds[vbind_count++] = (VkVertexInputBindingDescription){
               .binding = e->InputSlot,
               .stride = 0, /* set dynamically via CmdBindVertexBuffers2 */
               .inputRate = per_inst ? VK_VERTEX_INPUT_RATE_INSTANCE
                                     : VK_VERTEX_INPUT_RATE_VERTEX,
            };
            if (per_inst && dev->vk_caps.ext_vertex_attribute_divisor) {
               vdivs[vdiv_count++] = (VkVertexInputBindingDivisorDescriptionKHR){
                  .binding = e->InputSlot,
                  .divisor = e->InstanceDataStepRate,
               };
            }
         }
         uint32_t off = e->AlignedByteOffset;
         if (off == 0xFFFFFFFFu)
            off = slot_running_off[e->InputSlot];
         uint32_t bpp = aurora_d3d12_format_bpp(e->Format);
         slot_running_off[e->InputSlot] = off + (bpp ? bpp : 4u);

         vattrs[vattr_count++] = (VkVertexInputAttributeDescription){
            .location = e->InputRegister,
            .binding = e->InputSlot,
            .format = aurora_d3d12_dxgi_to_vk_format(e->Format),
            .offset = off,
         };
      }
   }

   VkPipelineVertexInputDivisorStateCreateInfoKHR vdiv_ci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_DIVISOR_STATE_CREATE_INFO_KHR,
      .vertexBindingDivisorCount = vdiv_count,
      .pVertexBindingDivisors = vdiv_count ? vdivs : NULL,
   };

   VkPipelineVertexInputStateCreateInfo vi = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
      .pNext = vdiv_count ? &vdiv_ci : NULL,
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
   else if (pso->topology_type == D3D12DDI_PRIMITIVE_TOPOLOGY_TYPE_PATCH ||
            (pso->vk_hs && pso->vk_ds))
      topo = VK_PRIMITIVE_TOPOLOGY_PATCH_LIST;

   VkPipelineInputAssemblyStateCreateInfo ia = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
      .topology = topo,
      .primitiveRestartEnable = VK_FALSE, /* controlled via PRIMITIVE_RESTART_ENABLE */
   };

   VkPipelineTessellationStateCreateInfo tess = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_TESSELLATION_STATE_CREATE_INFO,
      .patchControlPoints = pso->patch_control_points ? pso->patch_control_points : 3u,
   };

   /* Viewport & scissor counts are dynamic via VIEWPORT_WITH_COUNT / SCISSOR_WITH_COUNT */
   VkPipelineViewportStateCreateInfo vp = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
      .viewportCount = 0,
      .scissorCount = 0,
   };

   VkCullModeFlags cull = VK_CULL_MODE_BACK_BIT;
   VkPolygonMode poly = VK_POLYGON_MODE_FILL;
   VkFrontFace front = VK_FRONT_FACE_CLOCKWISE;
   VkBool32 depth_clamp = VK_FALSE;
   VkBool32 depth_bias_en = VK_FALSE;
   float depth_bias_const = 0.0f;
   float depth_bias_clamp = 0.0f;
   float depth_bias_slope = 0.0f;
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
      if (pso->rast->desc.DepthBias != 0 ||
          pso->rast->desc.SlopeScaledDepthBias != 0.0f) {
         depth_bias_en = VK_TRUE;
         depth_bias_const = (float)pso->rast->desc.DepthBias;
         depth_bias_clamp = pso->rast->desc.DepthBiasClamp;
         depth_bias_slope = pso->rast->desc.SlopeScaledDepthBias;
      }
   }
   VkPipelineRasterizationStateCreateInfo rs_ci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
      .depthClampEnable = depth_clamp,
      .rasterizerDiscardEnable =
         (pso->gs && pso->gs->has_stream_output &&
          pso->gs->so_rasterized_stream == 0xFFFFFFFFu)
            ? VK_TRUE : VK_FALSE,
      .polygonMode = poly,
      .cullMode = cull,
      .frontFace = front,
      .depthBiasEnable = depth_bias_en,
      .depthBiasConstantFactor = depth_bias_const,
      .depthBiasClamp = depth_bias_clamp,
      .depthBiasSlopeFactor = depth_bias_slope,
      .lineWidth = 1.0f,
   };

   VkSampleMask sample_mask = pso->sample_mask;
   VkPipelineMultisampleStateCreateInfo ms = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
      .rasterizationSamples = (VkSampleCountFlagBits)pso->sample_count,
      .pSampleMask = &sample_mask,
      /* D3D12 spec: SV_Coverage export in PS disables AlphaToCoverage, and
       * AlphaToCoverage is a no-op on single-sample (SampleCount == 1) targets. */
      .alphaToCoverageEnable = (pso->blend && pso->blend->desc.AlphaToCoverageEnable &&
                                !pso->ps_exports_coverage && pso->sample_count > 1u)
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
      /* Honeykrisp depthBounds == false: never enable unless actually supported */
      ds_ci.depthBoundsTestEnable =
         (d->DepthBoundsTestEnable && dev->vk_caps.depth_bounds)
            ? VK_TRUE : VK_FALSE;
      ds_ci.stencilTestEnable = d->StencilEnable ? VK_TRUE : VK_FALSE;
      if (d->FrontEnable || !d->BackEnable) {
         ds_ci.front.failOp = conv_stencil_op(d->FrontFace.StencilFailOp);
         ds_ci.front.depthFailOp = conv_stencil_op(d->FrontFace.StencilDepthFailOp);
         ds_ci.front.passOp = conv_stencil_op(d->FrontFace.StencilPassOp);
         ds_ci.front.compareOp = conv_cmp_op(d->FrontFace.StencilFunc);
         ds_ci.front.compareMask = d->StencilReadMask;
         ds_ci.front.writeMask = d->StencilWriteMask;
      } else {
         ds_ci.front.failOp = VK_STENCIL_OP_KEEP;
         ds_ci.front.depthFailOp = VK_STENCIL_OP_KEEP;
         ds_ci.front.passOp = VK_STENCIL_OP_KEEP;
         ds_ci.front.compareOp = VK_COMPARE_OP_ALWAYS;
      }
      if (d->BackEnable || !d->FrontEnable) {
         ds_ci.back.failOp = conv_stencil_op(d->BackFace.StencilFailOp);
         ds_ci.back.depthFailOp = conv_stencil_op(d->BackFace.StencilDepthFailOp);
         ds_ci.back.passOp = conv_stencil_op(d->BackFace.StencilPassOp);
         ds_ci.back.compareOp = conv_cmp_op(d->BackFace.StencilFunc);
         ds_ci.back.compareMask = d->StencilReadMask;
         ds_ci.back.writeMask = d->StencilWriteMask;
      } else {
         ds_ci.back.failOp = VK_STENCIL_OP_KEEP;
         ds_ci.back.depthFailOp = VK_STENCIL_OP_KEEP;
         ds_ci.back.passOp = VK_STENCIL_OP_KEEP;
         ds_ci.back.compareOp = VK_COMPARE_OP_ALWAYS;
      }
   }

   bool logic_op_en = (pso->blend && pso->blend->desc.RenderTarget[0].LogicOpEnable &&
                       dev->vk_caps.logic_op);
   VkPipelineColorBlendAttachmentState cb_att[AURORA_D3D12_MAX_RTVS];
   memset(cb_att, 0, sizeof(cb_att));
   for (uint32_t i = 0; i < pso->num_rtvs; i++) {
      const D3D12DDI_RENDER_TARGET_BLEND_DESC *rt = NULL;
      if (pso->blend) {
         uint32_t idx = pso->blend->desc.IndependentBlendEnable ? i : 0;
         rt = &pso->blend->desc.RenderTarget[idx];
      }
      if (rt) {
         cb_att[i].blendEnable = (!logic_op_en && rt->BlendEnable) ? VK_TRUE : VK_FALSE;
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
      if (pso->rtv_formats[i] == DXGI_FORMAT_A8_UNORM) {
         /* Stored in R8 with the pixel shader's alpha swizzled into R
          * (compile_shader_for_pso): D3D12's alpha write bit and alpha blend
          * equation govern that channel. */
         cb_att[i].colorWriteMask =
            (cb_att[i].colorWriteMask & VK_COLOR_COMPONENT_A_BIT)
               ? VK_COLOR_COMPONENT_R_BIT : 0;
         if (rt) {
            cb_att[i].srcColorBlendFactor =
               a8_alpha_factor_in_r(cb_att[i].srcAlphaBlendFactor);
            cb_att[i].dstColorBlendFactor =
               a8_alpha_factor_in_r(cb_att[i].dstAlphaBlendFactor);
            cb_att[i].colorBlendOp = cb_att[i].alphaBlendOp;
         }
      }
   }
   VkPipelineColorBlendStateCreateInfo cb = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
      .logicOpEnable = logic_op_en ? VK_TRUE : VK_FALSE,
      .logicOp = logic_op_en ? conv_logic_op(pso->blend->desc.RenderTarget[0].LogicOp)
                             : VK_LOGIC_OP_COPY,
      .attachmentCount = pso->num_rtvs,
      .pAttachments = pso->num_rtvs ? cb_att : NULL,
   };

   VkDynamicState dyn_states[20];
   uint32_t dyn_count = 0;
   dyn_states[dyn_count++] = VK_DYNAMIC_STATE_VIEWPORT_WITH_COUNT;
   dyn_states[dyn_count++] = VK_DYNAMIC_STATE_SCISSOR_WITH_COUNT;
   dyn_states[dyn_count++] = VK_DYNAMIC_STATE_BLEND_CONSTANTS;
   dyn_states[dyn_count++] = VK_DYNAMIC_STATE_STENCIL_REFERENCE;
   dyn_states[dyn_count++] = VK_DYNAMIC_STATE_DEPTH_BIAS;
   /* A read-only DSV (D3D12DDI_CREATE_DSV_FLAG_READ_ONLY_*) masks the PSO's
    * depth and stencil writes at draw time: flush_graphics_state. */
   dyn_states[dyn_count++] = VK_DYNAMIC_STATE_DEPTH_WRITE_ENABLE;
   dyn_states[dyn_count++] = VK_DYNAMIC_STATE_STENCIL_WRITE_MASK;
   if (!pso->is_mesh) {
      dyn_states[dyn_count++] = VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY;
      dyn_states[dyn_count++] = VK_DYNAMIC_STATE_VERTEX_INPUT_BINDING_STRIDE;
      dyn_states[dyn_count++] = VK_DYNAMIC_STATE_PRIMITIVE_RESTART_ENABLE;
      if (pso->vk_hs && pso->vk_ds && dev->vk_caps.ext_eds2_patch_control_points)
         dyn_states[dyn_count++] = VK_DYNAMIC_STATE_PATCH_CONTROL_POINTS_EXT;
   }
   if (dev->vk_caps.ext_sample_locations && dev->vk_caps.ext_eds3) {
      dyn_states[dyn_count++] = VK_DYNAMIC_STATE_SAMPLE_LOCATIONS_EXT;
      dyn_states[dyn_count++] = VK_DYNAMIC_STATE_SAMPLE_LOCATIONS_ENABLE_EXT;
   }

   VkPipelineDynamicStateCreateInfo dyn = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
      .dynamicStateCount = dyn_count,
      .pDynamicStates = dyn_states,
   };

   VkFormat color_fmts[AURORA_D3D12_MAX_RTVS];
   for (uint32_t i = 0; i < pso->num_rtvs; i++)
      color_fmts[i] = aurora_d3d12_dxgi_to_vk_format(pso->rtv_formats[i]);

   VkPipelineRenderingCreateInfo rend_ci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
      .viewMask = view_mask,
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
      .pVertexInputState = pso->is_mesh ? NULL : &vi,
      .pInputAssemblyState = pso->is_mesh ? NULL : &ia,
      .pTessellationState = (!pso->is_mesh && pso->vk_hs && pso->vk_ds) ? &tess : NULL,
      .pViewportState = &vp,
      .pRasterizationState = &rs_ci,
      .pMultisampleState = &ms,
      .pDepthStencilState = &ds_ci,
      .pColorBlendState = &cb,
      .pDynamicState = &dyn,
      .layout = pso->vk_layout,
   };

   VkPipeline pipe = VK_NULL_HANDLE;
   VkResult vr = dev->vkt->CreateGraphicsPipelines(
      dev->vk_device, dev->pipeline_cache, 1, &gpci, NULL, &pipe);
   if (vr != VK_SUCCESS) {
      aurora_d3d12_log("CreateGraphicsPipelines failed vr=%d rtvs=%u ds_fmt=%d mesh=%d",
                       (int)vr, pso->num_rtvs, (int)ds_fmt, pso->is_mesh ? 1 : 0);
      return VK_NULL_HANDLE;
   }
   return pipe;
}

VkPipeline
aurora_d3d12_pso_get_pipeline(struct aurora_d3d12_pso *pso,
                              VkFormat active_dsv_fmt,
                              uint32_t active_view_mask,
                              int single_vi)
{
   if (!pso)
      return VK_NULL_HANDLE;
   if (pso->is_compute)
      return pso->vk_pipeline;

   VkFormat base_ds_fmt = aurora_d3d12_dxgi_to_vk_format(pso->dsv_format);
   VkFormat want_ds_fmt =
      (pso->needs_dynamic_dsv_variant && active_dsv_fmt != VK_FORMAT_UNDEFINED)
         ? active_dsv_fmt : base_ds_fmt;
   uint32_t want_view_mask =
      pso->view_mask ? (active_view_mask ? active_view_mask : pso->view_mask) : 0u;
   int8_t want_vi = -1;
   if (pso->vi_multi_pass && single_vi >= 0 &&
       (uint32_t)single_vi < pso->view_instance_count) {
      want_vi = (int8_t)single_vi;
      want_view_mask = 1u << pso->view_rt_layers[single_vi];
      if (want_ds_fmt == base_ds_fmt && pso->vi_pass_pipelines[single_vi])
         return pso->vi_pass_pipelines[single_vi];
   } else if (want_ds_fmt == base_ds_fmt && want_view_mask == pso->view_mask) {
      return pso->vk_pipeline;
   }

   AcquireSRWLockExclusive(&pso->variant_lock);
   for (uint32_t i = 0; i < pso->num_dsv_variants; i++) {
      if (pso->dsv_variants[i].dsv_vk_fmt == want_ds_fmt &&
          pso->dsv_variants[i].view_mask == want_view_mask &&
          pso->dsv_variants[i].single_vi == want_vi) {
         VkPipeline found = pso->dsv_variants[i].pipeline;
         ReleaseSRWLockExclusive(&pso->variant_lock);
         return found;
      }
   }

   VkPipeline variant = compile_graphics_vk_pipeline(
      pso->dev, pso, want_ds_fmt, want_view_mask, (int)want_vi);
   if (variant && pso->num_dsv_variants < AURORA_D3D12_MAX_DSV_VARIANTS) {
      uint32_t idx = pso->num_dsv_variants++;
      pso->dsv_variants[idx].dsv_vk_fmt = want_ds_fmt;
      pso->dsv_variants[idx].view_mask = want_view_mask;
      pso->dsv_variants[idx].single_vi = want_vi;
      pso->dsv_variants[idx].pipeline = variant;
   }
   ReleaseSRWLockExclusive(&pso->variant_lock);
   return variant ? variant : pso->vk_pipeline;
}

static HRESULT
create_pso_common_impl(struct aurora_d3d12_device *dev,
                       struct aurora_d3d12_pso *pso,
                       const D3D12DDIARG_CREATE_PIPELINE_STATE_0075 *a)
{
   if (!dev || !pso || !a)
      return E_INVALIDARG;

   memset(pso, 0, sizeof(*pso));
   InitializeSRWLock(&pso->variant_lock);
   pso->dev = dev;
   pso->rootsig = (struct aurora_d3d12_rootsig *)a->hRootSignature.pDrvPrivate;
   pso->cs = (struct aurora_d3d12_shader *)a->hComputeShader.pDrvPrivate;
   pso->vs = (struct aurora_d3d12_shader *)a->hVertexShader.pDrvPrivate;
   pso->ps = (struct aurora_d3d12_shader *)a->hPixelShader.pDrvPrivate;
   pso->gs = (struct aurora_d3d12_shader *)a->hGeometryShader.pDrvPrivate;
   pso->hs = (struct aurora_d3d12_shader *)a->hHullShader.pDrvPrivate;
   pso->ds_sh = (struct aurora_d3d12_shader *)a->hDomainShader.pDrvPrivate;
   pso->as = (struct aurora_d3d12_shader *)a->hAmplificationShader.pDrvPrivate;
   pso->ms = (struct aurora_d3d12_shader *)a->hMeshShader.pDrvPrivate;
   pso->input_layout =
      (struct aurora_d3d12_element_layout *)a->hElementLayout.pDrvPrivate;
   pso->blend =
      (struct aurora_d3d12_blend_state *)a->hBlendState.pDrvPrivate;
   pso->ds =
      (struct aurora_d3d12_depth_stencil_state *)a->hDepthStencilState.pDrvPrivate;
   pso->rast =
      (struct aurora_d3d12_rasterizer_state *)a->hRasterizerState.pDrvPrivate;
   pso->ib_strip_cut = a->IBStripCutValue;
   pso->topology_type = a->PrimitiveTopologyType;
   pso->num_rtvs = a->NumRenderTargets <= AURORA_D3D12_MAX_RTVS
                      ? a->NumRenderTargets : AURORA_D3D12_MAX_RTVS;
   for (uint32_t i = 0; i < pso->num_rtvs; i++)
      pso->rtv_formats[i] = a->RTVFormats[i];
   pso->dsv_format = a->DSVFormat;
   pso->sample_count = a->SampleDesc.Count ? a->SampleDesc.Count : 1u;
   pso->sample_mask = a->SampleMask;
   pso->push_constant_bytes = pso->rootsig ? pso->rootsig->push_constant_bytes : 0;

   if (a->ViewInstancingDesc.ViewInstanceCount > 0 &&
       a->ViewInstancingDesc.pViewInstanceLocations) {
      uint32_t vc = a->ViewInstancingDesc.ViewInstanceCount;
      bool has_masking =
         (a->ViewInstancingDesc.Flags &
          D3D12DDI_VIEW_INSTANCING_FLAG_ENABLE_VIEW_INSTANCE_MASKING) != 0;
      bool non_trivial = vc > 1u || has_masking ||
         a->ViewInstancingDesc.pViewInstanceLocations[0].RenderTargetArrayIndex != 0 ||
         a->ViewInstancingDesc.pViewInstanceLocations[0].ViewportArrayIndex != 0;
      if (non_trivial) {
         if (!dev->vk_caps.multiview || vc > 4u)
            return E_NOTIMPL;
         uint32_t vk_vmask = 0;
         uint32_t idx_to_id = 0;
         uint32_t id_to_vp = 0;
         bool has_dup_layer = false;
         for (uint32_t i = 0; i < vc; i++) {
            const D3D12DDI_VIEW_INSTANCE_LOCATION *loc =
               &a->ViewInstancingDesc.pViewInstanceLocations[i];
            if (loc->RenderTargetArrayIndex >= 16u)
               return E_NOTIMPL;
            /* When multiple view instances target the same RT layer (e.g.
             * different viewports on layer 0), render one single-view pass per
             * view instance instead of failing with E_NOTIMPL. */
            if (vk_vmask & (1u << loc->RenderTargetArrayIndex))
               has_dup_layer = true;
            else
               idx_to_id |= (i << (loc->RenderTargetArrayIndex * 2u));
            vk_vmask |= (1u << loc->RenderTargetArrayIndex);
            pso->view_rt_layers[i] = loc->RenderTargetArrayIndex;
            id_to_vp |= ((loc->ViewportArrayIndex & 0xFFu) << (8u * i));
         }
         pso->view_instance_count = vc;
         pso->view_mask = vk_vmask;
         pso->view_instance_masking = has_masking;
         pso->vi_multi_pass = has_dup_layer;
         pso->vi_index_to_id = idx_to_id;
         pso->vi_id_to_viewport = id_to_vp;
      }
   }

   if (!dev->hk_ready)
      return S_OK;

   if (pso->cs) {
      pso->is_compute = true;
      HRESULT shr = E_FAIL;
      pso->vk_cs = compile_shader_for_pso(dev, pso, pso->cs,
                                          VK_SHADER_STAGE_COMPUTE_BIT, NULL,
                                          NULL, &shr);
      if (!pso->vk_cs)
         return shr;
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
      return S_OK;
   }

   /* Reject invalid Mesh/Amplification combinations per D3D12 spec. */
   if (pso->as && !pso->ms)
      return E_INVALIDARG;
   if ((pso->ms || pso->as) && (pso->vs || pso->hs || pso->ds_sh || pso->gs))
      return E_INVALIDARG;

   pso->is_compute = false;
   pso->is_mesh = (pso->ms != NULL);

   struct mesh_io_map mesh_io;
   memset(&mesh_io, 0, sizeof(mesh_io));
   HRESULT shr = E_FAIL;

   if (pso->is_mesh) {
      if (!dev->vk_caps.ext_mesh_shader)
         return E_NOTIMPL;
      if (pso->as) {
         if (!dev->vk_caps.ext_task_shader)
            return E_NOTIMPL;
         pso->vk_as = compile_shader_for_pso(dev, pso, pso->as,
                                             VK_SHADER_STAGE_TASK_BIT_EXT, NULL,
                                             NULL, &shr);
         if (!pso->vk_as) return shr;
      }
      pso->vk_ms = compile_shader_for_pso(dev, pso, pso->ms,
                                          VK_SHADER_STAGE_MESH_BIT_EXT, NULL,
                                          &mesh_io, &shr);
      if (!pso->vk_ms) return shr;
   } else {
      /* VS (or DS) + stream output: the runtime hands a GS-with-SO object
       * that has no geometry program, or one holding the pre-raster program
       * itself. Stream out from the last pre-raster stage instead of
       * compiling a geometry shader. */
      if (pso->gs && pso->gs->has_stream_output &&
          (!pso->gs->bytecode || pso->gs->program_type != 2u /* GS */)) {
         pso->so_source = pso->gs;
         pso->so_stage = pso->ds_sh ? VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT
                                    : VK_SHADER_STAGE_VERTEX_BIT;
      }
      if (pso->vs) {
         pso->vk_vs = compile_shader_for_pso(dev, pso, pso->vs,
                                             VK_SHADER_STAGE_VERTEX_BIT, NULL,
                                             NULL, &shr);
         if (!pso->vk_vs) return shr;
      }
      uint32_t patch_loc_offset = 0;
      if (pso->hs) {
         pso->vk_hs = compile_shader_for_pso(
            dev, pso, pso->hs, VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT,
            &patch_loc_offset, NULL, &shr);
         if (!pso->vk_hs) return shr;
      }
      if (pso->ds_sh) {
         pso->vk_ds = compile_shader_for_pso(
            dev, pso, pso->ds_sh, VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT,
            &patch_loc_offset, NULL, &shr);
         if (!pso->vk_ds) return shr;
      }
      if (pso->gs && !pso->so_source) {
         pso->vk_gs = compile_shader_for_pso(dev, pso, pso->gs,
                                             VK_SHADER_STAGE_GEOMETRY_BIT, NULL,
                                             NULL, &shr);
         if (!pso->vk_gs) return shr;
      }
   }

   if (pso->ps) {
      pso->vk_ps = compile_shader_for_pso(dev, pso, pso->ps,
                                          VK_SHADER_STAGE_FRAGMENT_BIT, NULL,
                                          pso->is_mesh ? &mesh_io : NULL, &shr);
      if (!pso->vk_ps)
         return (pso->is_mesh && mesh_io.missing_input) ? E_INVALIDARG : shr;
   }

   if (!build_pso_layout(dev, pso))
      return E_OUTOFMEMORY;

   VkFormat ds_fmt = aurora_d3d12_dxgi_to_vk_format(pso->dsv_format);
   if (pso->dsv_format == DXGI_FORMAT_UNKNOWN && pso->ds &&
       (pso->ds->desc.DepthEnable || pso->ds->desc.StencilEnable)) {
      pso->needs_dynamic_dsv_variant = true;
   }

   if (pso->vi_multi_pass) {
      for (uint32_t vi = 0; vi < pso->view_instance_count; vi++) {
         pso->vi_pass_pipelines[vi] = compile_graphics_vk_pipeline(
            dev, pso, ds_fmt, 1u << pso->view_rt_layers[vi], (int)vi);
         if (!pso->vi_pass_pipelines[vi])
            return E_FAIL;
      }
      pso->vk_pipeline = pso->vi_pass_pipelines[0];
   } else {
      pso->vk_pipeline =
         compile_graphics_vk_pipeline(dev, pso, ds_fmt, pso->view_mask, -1);
      if (!pso->vk_pipeline)
         return E_FAIL;
   }

   return S_OK;
}

/* A refused PSO shows up in the test only as a failed hr, often followed by
 * a release of the NULL object; log which stage set was refused so a
 * runtime-side refusal (no line here) can be told from ours. */
static HRESULT
create_pso_common(struct aurora_d3d12_device *dev,
                  struct aurora_d3d12_pso *pso,
                  const D3D12DDIARG_CREATE_PIPELINE_STATE_0075 *a)
{
   HRESULT hr = create_pso_common_impl(dev, pso, a);
   if (FAILED(hr) && a) {
      aurora_d3d12_log("CreatePipelineState FAILED hr=0x%08x topo_type=%u "
                       "cs=%d vs=%d hs=%d ds=%d gs=%d ps=%d rtvs=%u",
                       (unsigned)hr, (unsigned)a->PrimitiveTopologyType,
                       a->hComputeShader.pDrvPrivate != NULL,
                       a->hVertexShader.pDrvPrivate != NULL,
                       a->hHullShader.pDrvPrivate != NULL,
                       a->hDomainShader.pDrvPrivate != NULL,
                       a->hGeometryShader.pDrvPrivate != NULL,
                       a->hPixelShader.pDrvPrivate != NULL,
                       (unsigned)a->NumRenderTargets);
   }
   return hr;
}

static SIZE_T APIENTRY
aurora_d3d12_CalcPrivatePipelineStateSize_0010(
   D3D12DDI_HDEVICE hDevice,
   CONST D3D12DDIARG_CREATE_PIPELINE_STATE_0010 *pArgs)
{
   (void)hDevice; (void)pArgs;
   return sizeof(struct aurora_d3d12_pso);
}

static HRESULT APIENTRY
aurora_d3d12_CreatePipelineState_0021(
   D3D12DDI_HDEVICE hDevice,
   CONST D3D12DDIARG_CREATE_PIPELINE_STATE_0010 *pArgs,
   D3D12DDI_HPIPELINESTATE hPSO,
   D3D12DDI_HRTPIPELINESTATE hRTPSO)
{
   (void)hRTPSO;
   if (!pArgs) return E_INVALIDARG;
   D3D12DDIARG_CREATE_PIPELINE_STATE_0075 a;
   memset(&a, 0, sizeof(a));
   a.hComputeShader = pArgs->hComputeShader;
   a.hVertexShader = pArgs->hVertexShader;
   a.hPixelShader = pArgs->hPixelShader;
   a.hDomainShader = pArgs->hDomainShader;
   a.hHullShader = pArgs->hHullShader;
   a.hGeometryShader = pArgs->hGeometryShader;
   a.hRootSignature = pArgs->hRootSignature;
   a.hBlendState = pArgs->hBlendState;
   a.SampleMask = pArgs->SampleMask;
   a.hRasterizerState = pArgs->hRasterizerState;
   a.hDepthStencilState = pArgs->hDepthStencilState;
   a.hElementLayout = pArgs->hElementLayout;
   a.IBStripCutValue = pArgs->IBStripCutValue;
   a.PrimitiveTopologyType = pArgs->PrimitiveTopologyType;
   a.NumRenderTargets = pArgs->NumRenderTargets;
   memcpy(a.RTVFormats, pArgs->RTVFormats, sizeof(a.RTVFormats));
   a.DSVFormat = pArgs->DSVFormat;
   a.SampleDesc = pArgs->SampleDesc;
   a.NodeMask = pArgs->NodeMask;
   a.LibraryReference = pArgs->LibraryReference;
   return create_pso_common((struct aurora_d3d12_device *)hDevice.pDrvPrivate,
                            (struct aurora_d3d12_pso *)hPSO.pDrvPrivate, &a);
}

static SIZE_T APIENTRY
aurora_d3d12_CalcPrivatePipelineStateSize_0033(
   D3D12DDI_HDEVICE hDevice,
   CONST D3D12DDIARG_CREATE_PIPELINE_STATE_0033 *pArgs)
{
   (void)hDevice; (void)pArgs;
   return sizeof(struct aurora_d3d12_pso);
}

static HRESULT APIENTRY
aurora_d3d12_CreatePipelineState_0033(
   D3D12DDI_HDEVICE hDevice,
   CONST D3D12DDIARG_CREATE_PIPELINE_STATE_0033 *pArgs,
   D3D12DDI_HPIPELINESTATE hPSO,
   D3D12DDI_HRTPIPELINESTATE hRTPSO)
{
   (void)hRTPSO;
   if (!pArgs) return E_INVALIDARG;
   D3D12DDIARG_CREATE_PIPELINE_STATE_0075 a;
   memset(&a, 0, sizeof(a));
   a.hComputeShader = pArgs->hComputeShader;
   a.hVertexShader = pArgs->hVertexShader;
   a.hPixelShader = pArgs->hPixelShader;
   a.hDomainShader = pArgs->hDomainShader;
   a.hHullShader = pArgs->hHullShader;
   a.hGeometryShader = pArgs->hGeometryShader;
   a.hRootSignature = pArgs->hRootSignature;
   a.hBlendState = pArgs->hBlendState;
   a.SampleMask = pArgs->SampleMask;
   a.hRasterizerState = pArgs->hRasterizerState;
   a.hDepthStencilState = pArgs->hDepthStencilState;
   a.hElementLayout = pArgs->hElementLayout;
   a.IBStripCutValue = pArgs->IBStripCutValue;
   a.PrimitiveTopologyType = pArgs->PrimitiveTopologyType;
   a.NumRenderTargets = pArgs->NumRenderTargets;
   memcpy(a.RTVFormats, pArgs->RTVFormats, sizeof(a.RTVFormats));
   a.DSVFormat = pArgs->DSVFormat;
   a.SampleDesc = pArgs->SampleDesc;
   a.NodeMask = pArgs->NodeMask;
   a.LibraryReference = pArgs->LibraryReference;
   a.ViewInstancingDesc = pArgs->ViewInstancingDesc;
   return create_pso_common((struct aurora_d3d12_device *)hDevice.pDrvPrivate,
                            (struct aurora_d3d12_pso *)hPSO.pDrvPrivate, &a);
}

static SIZE_T APIENTRY
aurora_d3d12_CalcPrivatePipelineStateSize_0075(
   D3D12DDI_HDEVICE hDevice,
   CONST D3D12DDIARG_CREATE_PIPELINE_STATE_0075 *pArgs)
{
   (void)hDevice; (void)pArgs;
   return sizeof(struct aurora_d3d12_pso);
}

static HRESULT APIENTRY
aurora_d3d12_CreatePipelineState_0075(
   D3D12DDI_HDEVICE hDevice,
   CONST D3D12DDIARG_CREATE_PIPELINE_STATE_0075 *pArgs,
   D3D12DDI_HPIPELINESTATE hPSO,
   D3D12DDI_HRTPIPELINESTATE hRTPSO)
{
   (void)hRTPSO;
   return create_pso_common((struct aurora_d3d12_device *)hDevice.pDrvPrivate,
                            (struct aurora_d3d12_pso *)hPSO.pDrvPrivate, pArgs);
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

   for (uint32_t i = 0; i < pso->num_dsv_variants; i++) {
      if (pso->dsv_variants[i].pipeline)
         dev->vkt->DestroyPipeline(dev->vk_device, pso->dsv_variants[i].pipeline, NULL);
   }
   if (pso->vi_multi_pass) {
      for (uint32_t i = 0; i < 4u; i++) {
         if (pso->vi_pass_pipelines[i])
            dev->vkt->DestroyPipeline(dev->vk_device, pso->vi_pass_pipelines[i], NULL);
      }
   } else if (pso->vk_pipeline) {
      dev->vkt->DestroyPipeline(dev->vk_device, pso->vk_pipeline, NULL);
   }
   if (pso->vk_layout)
      dev->vkt->DestroyPipelineLayout(dev->vk_device, pso->vk_layout, NULL);
   if (pso->vk_dsl)
      dev->vkt->DestroyDescriptorSetLayout(dev->vk_device, pso->vk_dsl, NULL);
   if (pso->vk_cs) dev->vkt->DestroyShaderModule(dev->vk_device, pso->vk_cs, NULL);
   if (pso->vk_vs) dev->vkt->DestroyShaderModule(dev->vk_device, pso->vk_vs, NULL);
   if (pso->vk_ps) dev->vkt->DestroyShaderModule(dev->vk_device, pso->vk_ps, NULL);
   if (pso->vk_gs) dev->vkt->DestroyShaderModule(dev->vk_device, pso->vk_gs, NULL);
   if (pso->vk_hs) dev->vkt->DestroyShaderModule(dev->vk_device, pso->vk_hs, NULL);
   if (pso->vk_ds) dev->vkt->DestroyShaderModule(dev->vk_device, pso->vk_ds, NULL);
   if (pso->vk_as) dev->vkt->DestroyShaderModule(dev->vk_device, pso->vk_as, NULL);
   if (pso->vk_ms) dev->vkt->DestroyShaderModule(dev->vk_device, pso->vk_ms, NULL);
   memset(pso, 0, sizeof(*pso));
}

/* =========================================================================
 * Pipeline Library (backed by VkPipelineCache + magic header)
 * ========================================================================= */
#define AURORA_PIPE_LIB_MAGIC   0x4C4C5041u /* 'APLL' */
#define AURORA_PIPE_LIB_VERSION 1u

struct aurora_pipe_lib_hdr {
   uint32_t magic;
   uint32_t version;
   uint64_t cache_size;
};

static SIZE_T APIENTRY
aurora_d3d12_CalcPrivatePipelineLibrarySize(
   D3D12DDI_HDEVICE hDevice,
   CONST D3D12DDIARG_CREATE_PIPELINE_LIBRARY_0010 *pArgs)
{
   (void)hDevice; (void)pArgs;
   return sizeof(struct aurora_d3d12_pipeline_library);
}

static HRESULT APIENTRY
aurora_d3d12_CreatePipelineLibrary(
   D3D12DDI_HDEVICE hDevice,
   CONST D3D12DDIARG_CREATE_PIPELINE_LIBRARY_0010 *pArgs,
   D3D12DDI_HPIPELINELIBRARY hLib)
{
   struct aurora_d3d12_device *dev =
      (struct aurora_d3d12_device *)hDevice.pDrvPrivate;
   struct aurora_d3d12_pipeline_library *lib =
      (struct aurora_d3d12_pipeline_library *)hLib.pDrvPrivate;
   if (!dev || !lib || !pArgs)
      return E_INVALIDARG;

   memset(lib, 0, sizeof(*lib));
   InitializeSRWLock(&lib->lock);
   lib->dev = dev;

   const void *init_data = NULL;
   size_t init_size = 0;

   if (pArgs->pInitialData && pArgs->InitialDataSize > 0) {
      if (pArgs->InitialDataSize < sizeof(struct aurora_pipe_lib_hdr))
         return D3D12_ERROR_DRIVER_VERSION_MISMATCH;
      const struct aurora_pipe_lib_hdr *hdr =
         (const struct aurora_pipe_lib_hdr *)pArgs->pInitialData;
      if (hdr->magic != AURORA_PIPE_LIB_MAGIC ||
          hdr->version != AURORA_PIPE_LIB_VERSION ||
          sizeof(*hdr) + hdr->cache_size > pArgs->InitialDataSize) {
         return D3D12_ERROR_DRIVER_VERSION_MISMATCH;
      }
      init_data = (const uint8_t *)pArgs->pInitialData + sizeof(*hdr);
      init_size = (size_t)hdr->cache_size;
   }

   if (dev->hk_ready && dev->vkt) {
      VkPipelineCacheCreateInfo ci = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
         .initialDataSize = init_size,
         .pInitialData = init_size ? init_data : NULL,
      };
      dev->vkt->CreatePipelineCache(dev->vk_device, &ci, NULL, &lib->vk_cache);
      if (lib->vk_cache && dev->pipeline_cache && init_size > 0) {
         dev->vkt->MergePipelineCaches(dev->vk_device, dev->pipeline_cache,
                                       1, &lib->vk_cache);
      }
   }
   return S_OK;
}

static VOID APIENTRY
aurora_d3d12_DestroyPipelineLibrary(D3D12DDI_HDEVICE hDevice,
                                    D3D12DDI_HPIPELINELIBRARY hLib)
{
   struct aurora_d3d12_device *dev =
      (struct aurora_d3d12_device *)hDevice.pDrvPrivate;
   struct aurora_d3d12_pipeline_library *lib =
      (struct aurora_d3d12_pipeline_library *)hLib.pDrvPrivate;
   if (!lib) return;
   if (lib->vk_cache && dev && dev->hk_ready && dev->vkt)
      dev->vkt->DestroyPipelineCache(dev->vk_device, lib->vk_cache, NULL);
   memset(lib, 0, sizeof(*lib));
}

static HRESULT APIENTRY
aurora_d3d12_AddPipelineStateToLibrary(D3D12DDI_HDEVICE hDevice,
                                       D3D12DDI_HPIPELINELIBRARY hLib,
                                       D3D12DDI_HPIPELINESTATE hPSO,
                                       UINT PipelineIndex)
{
   (void)hPSO;
   (void)PipelineIndex;
   struct aurora_d3d12_device *dev =
      (struct aurora_d3d12_device *)hDevice.pDrvPrivate;
   struct aurora_d3d12_pipeline_library *lib =
      (struct aurora_d3d12_pipeline_library *)hLib.pDrvPrivate;
   if (!dev || !lib)
      return E_INVALIDARG;

   AcquireSRWLockExclusive(&lib->lock);
   if (lib->vk_cache && dev->pipeline_cache && dev->hk_ready && dev->vkt) {
      dev->vkt->MergePipelineCaches(dev->vk_device, lib->vk_cache,
                                    1, &dev->pipeline_cache);
   }
   lib->pso_count++;
   ReleaseSRWLockExclusive(&lib->lock);
   return S_OK;
}

static SIZE_T APIENTRY
aurora_d3d12_CalcSerializedLibrarySize(D3D12DDI_HDEVICE hDevice,
                                       D3D12DDI_HPIPELINELIBRARY hLib)
{
   struct aurora_d3d12_device *dev =
      (struct aurora_d3d12_device *)hDevice.pDrvPrivate;
   struct aurora_d3d12_pipeline_library *lib =
      (struct aurora_d3d12_pipeline_library *)hLib.pDrvPrivate;
   size_t cache_sz = 0;
   if (lib && lib->vk_cache && dev && dev->hk_ready && dev->vkt) {
      AcquireSRWLockShared(&lib->lock);
      dev->vkt->GetPipelineCacheData(dev->vk_device, lib->vk_cache, &cache_sz, NULL);
      ReleaseSRWLockShared(&lib->lock);
   }
   return sizeof(struct aurora_pipe_lib_hdr) + cache_sz;
}

static HRESULT APIENTRY
aurora_d3d12_SerializeLibrary(D3D12DDI_HDEVICE hDevice,
                              D3D12DDI_HPIPELINELIBRARY hLib,
                              VOID *pBlob)
{
   struct aurora_d3d12_device *dev =
      (struct aurora_d3d12_device *)hDevice.pDrvPrivate;
   struct aurora_d3d12_pipeline_library *lib =
      (struct aurora_d3d12_pipeline_library *)hLib.pDrvPrivate;
   if (!pBlob || !lib)
      return E_INVALIDARG;

   struct aurora_pipe_lib_hdr *hdr = (struct aurora_pipe_lib_hdr *)pBlob;
   hdr->magic = AURORA_PIPE_LIB_MAGIC;
   hdr->version = AURORA_PIPE_LIB_VERSION;
   hdr->cache_size = 0;

   if (lib->vk_cache && dev && dev->hk_ready && dev->vkt) {
      size_t cache_sz = 0;
      AcquireSRWLockShared(&lib->lock);
      dev->vkt->GetPipelineCacheData(dev->vk_device, lib->vk_cache, &cache_sz, NULL);
      if (cache_sz > 0) {
         if (dev->vkt->GetPipelineCacheData(dev->vk_device, lib->vk_cache,
                                            &cache_sz, hdr + 1) == VK_SUCCESS)
            hdr->cache_size = cache_sz;
      }
      ReleaseSRWLockShared(&lib->lock);
   }
   return S_OK;
}

/* =========================================================================
 * DDI Function Table Fillers (0025, 0040, 0054, 0075, 0088)
 * ========================================================================= */
#define FILL_STATE_AND_RS_COMMON(f) do { \
   (f)->pfnCalcPrivateElementLayoutSize = aurora_d3d12_CalcPrivateElementLayoutSize; \
   (f)->pfnCreateElementLayout = aurora_d3d12_CreateElementLayout; \
   (f)->pfnDestroyElementLayout = aurora_d3d12_DestroyElementLayout; \
   (f)->pfnCalcPrivateBlendStateSize = aurora_d3d12_CalcPrivateBlendStateSize; \
   (f)->pfnCreateBlendState = aurora_d3d12_CreateBlendState; \
   (f)->pfnDestroyBlendState = aurora_d3d12_DestroyBlendState; \
   (f)->pfnCalcPrivateDepthStencilStateSize = aurora_d3d12_CalcPrivateDepthStencilStateSize; \
   (f)->pfnCreateDepthStencilState = aurora_d3d12_CreateDepthStencilState; \
   (f)->pfnDestroyDepthStencilState = aurora_d3d12_DestroyDepthStencilState; \
   (f)->pfnCalcPrivateRasterizerStateSize = aurora_d3d12_CalcPrivateRasterizerStateSize; \
   (f)->pfnCreateRasterizerState = aurora_d3d12_CreateRasterizerState; \
   (f)->pfnDestroyRasterizerState = aurora_d3d12_DestroyRasterizerState; \
   (f)->pfnDestroyShader = aurora_d3d12_DestroyShader; \
   (f)->pfnDestroyPipelineState = aurora_d3d12_DestroyPipelineState; \
   (f)->pfnCalcPrivateRootSignatureSize = aurora_d3d12_CalcPrivateRootSignatureSize; \
   (f)->pfnCreateRootSignature = aurora_d3d12_CreateRootSignature; \
   (f)->pfnDestroyRootSignature = aurora_d3d12_DestroyRootSignature; \
   (f)->pfnRetrieveShaderComment = aurora_d3d12_RetrieveShaderComment; \
   (f)->pfnCalcPrivatePipelineLibrarySize = aurora_d3d12_CalcPrivatePipelineLibrarySize; \
   (f)->pfnCreatePipelineLibrary = aurora_d3d12_CreatePipelineLibrary; \
   (f)->pfnDestroyPipelineLibrary = aurora_d3d12_DestroyPipelineLibrary; \
   (f)->pfnAddPipelineStateToLibrary = aurora_d3d12_AddPipelineStateToLibrary; \
   (f)->pfnCalcSerializedLibrarySize = aurora_d3d12_CalcSerializedLibrarySize; \
   (f)->pfnSerializeLibrary = aurora_d3d12_SerializeLibrary; \
} while (0)

#define FILL_SHADERS_0026(f) do { \
   (f)->pfnCalcPrivateShaderSize = aurora_d3d12_CalcPrivateShaderSize_0026; \
   (f)->pfnCreateVertexShader = aurora_d3d12_CreateVertexShader_0026; \
   (f)->pfnCreatePixelShader = aurora_d3d12_CreatePixelShader_0026; \
   (f)->pfnCreateGeometryShader = aurora_d3d12_CreateGeometryShader_0026; \
   (f)->pfnCreateComputeShader = aurora_d3d12_CreateComputeShader_0026; \
   (f)->pfnCalcPrivateGeometryShaderWithStreamOutput = aurora_d3d12_CalcPrivateGSSOSize_0026; \
   (f)->pfnCreateGeometryShaderWithStreamOutput = aurora_d3d12_CreateGSSO_0026; \
   (f)->pfnCalcPrivateTessellationShaderSize = aurora_d3d12_CalcPrivateShaderSize_0026; \
   (f)->pfnCreateHullShader = aurora_d3d12_CreateHullShader_0026; \
   (f)->pfnCreateDomainShader = aurora_d3d12_CreateDomainShader_0026; \
} while (0)

void
aurora_d3d12_fill_shader_pso_funcs_0025(D3D12DDI_DEVICE_FUNCS_CORE_0025 *f)
{
   FILL_STATE_AND_RS_COMMON(f);
   f->pfnCalcPrivateShaderSize = aurora_d3d12_CalcPrivateShaderSize_0010;
   f->pfnCreateVertexShader = aurora_d3d12_CreateVertexShader_0010;
   f->pfnCreatePixelShader = aurora_d3d12_CreatePixelShader_0010;
   f->pfnCreateGeometryShader = aurora_d3d12_CreateGeometryShader_0010;
   f->pfnCreateComputeShader = aurora_d3d12_CreateComputeShader_0010;
   f->pfnCalcPrivateGeometryShaderWithStreamOutput =
      aurora_d3d12_CalcPrivateGSSOSize_0010;
   f->pfnCreateGeometryShaderWithStreamOutput = aurora_d3d12_CreateGSSO_0010;
   f->pfnCalcPrivateTessellationShaderSize = aurora_d3d12_CalcPrivateShaderSize_0010;
   f->pfnCreateHullShader = aurora_d3d12_CreateHullShader_0010;
   f->pfnCreateDomainShader = aurora_d3d12_CreateDomainShader_0010;
   f->pfnCalcPrivatePipelineStateSize =
      aurora_d3d12_CalcPrivatePipelineStateSize_0010;
   f->pfnCreatePipelineState = aurora_d3d12_CreatePipelineState_0021;
}

void
aurora_d3d12_fill_shader_pso_funcs_0040(D3D12DDI_DEVICE_FUNCS_CORE_0040 *f)
{
   FILL_STATE_AND_RS_COMMON(f);
   FILL_SHADERS_0026(f);
   f->pfnCalcPrivatePipelineStateSize =
      aurora_d3d12_CalcPrivatePipelineStateSize_0033;
   f->pfnCreatePipelineState = aurora_d3d12_CreatePipelineState_0033;
}

void
aurora_d3d12_fill_shader_pso_funcs_0054(D3D12DDI_DEVICE_FUNCS_CORE_0054 *f)
{
   FILL_STATE_AND_RS_COMMON(f);
   FILL_SHADERS_0026(f);
   f->pfnCalcPrivatePipelineStateSize =
      aurora_d3d12_CalcPrivatePipelineStateSize_0033;
   f->pfnCreatePipelineState = aurora_d3d12_CreatePipelineState_0033;
}

void
aurora_d3d12_fill_shader_pso_funcs_0075(D3D12DDI_DEVICE_FUNCS_CORE_0075 *f)
{
   FILL_STATE_AND_RS_COMMON(f);
   FILL_SHADERS_0026(f);
   f->pfnCalcPrivatePipelineStateSize =
      aurora_d3d12_CalcPrivatePipelineStateSize_0075;
   f->pfnCreatePipelineState = aurora_d3d12_CreatePipelineState_0075;
   f->pfnCreateAmplificationShader = aurora_d3d12_CreateAmplificationShader_0026;
   f->pfnCreateMeshShader = aurora_d3d12_CreateMeshShader_0026;
   f->pfnCalcPrivateMeshShaderSize = aurora_d3d12_CalcPrivateShaderSize_0026;
}

void
aurora_d3d12_fill_shader_pso_funcs_0088(D3D12DDI_DEVICE_FUNCS_CORE_0088 *f)
{
   FILL_STATE_AND_RS_COMMON(f);
   FILL_SHADERS_0026(f);
   f->pfnCalcPrivatePipelineStateSize =
      aurora_d3d12_CalcPrivatePipelineStateSize_0075;
   f->pfnCreatePipelineState = aurora_d3d12_CreatePipelineState_0075;
   f->pfnCreateAmplificationShader = aurora_d3d12_CreateAmplificationShader_0026;
   f->pfnCreateMeshShader = aurora_d3d12_CreateMeshShader_0026;
   f->pfnCalcPrivateMeshShaderSize = aurora_d3d12_CalcPrivateShaderSize_0026;
}

/* =========================================================================
 * Raytracing hook (used by aurora_d3d12_rt_pipeline.c)
 *
 * Resolves one dxil-spirv binding through the same root-signature remappers
 * ordinary PSOs use, adding the Vulkan binding to `pso`.  `kind` selects the
 * remapper (AURORA_RT_REMAP_*); `d3d` and `vk` point at the dxil-spirv
 * structs that remapper takes.
 * ========================================================================= */
bool
aurora_d3d12_shader_remap_binding(struct aurora_d3d12_pso *pso,
                                  const struct aurora_d3d12_rootsig *rs,
                                  VkShaderStageFlags stage, unsigned kind,
                                  const void *d3d, void *vk)
{
   struct remap_ctx ctx = {
      .pso = pso,
      .rs = rs,
      .stage_flag = stage,
      .sh = NULL,
   };
   switch (kind) {
   case AURORA_RT_REMAP_CBV:
      return remap_cbv_cb(&ctx, (const dxil_spv_d3d_binding *)d3d,
                          (dxil_spv_cbv_vulkan_binding *)vk) != DXIL_SPV_FALSE;
   case AURORA_RT_REMAP_SRV:
      return remap_srv_cb(&ctx, (const dxil_spv_d3d_binding *)d3d,
                          (dxil_spv_srv_vulkan_binding *)vk) != DXIL_SPV_FALSE;
   case AURORA_RT_REMAP_UAV:
      return remap_uav_cb(&ctx, (const dxil_spv_uav_d3d_binding *)d3d,
                          (dxil_spv_uav_vulkan_binding *)vk) != DXIL_SPV_FALSE;
   case AURORA_RT_REMAP_SAMPLER:
      return remap_sampler_cb(&ctx, (const dxil_spv_d3d_binding *)d3d,
                              (dxil_spv_vulkan_binding *)vk) != DXIL_SPV_FALSE;
   default:
      return false;
   }
}
