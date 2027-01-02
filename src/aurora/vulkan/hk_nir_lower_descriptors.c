/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */
#include "pipe/p_defines.h"
#include "util/u_debug.h"
#include "util/set.h"
#include "util/u_dynarray.h"
#include "vulkan/vulkan_core.h"
#include "agx_abi.h"
#include "agx_nir.h"
#include "agx_nir_texture.h"
#include "hk_buffer.h"
#include "hk_cmd_buffer.h"
#include "hk_descriptor_set.h"
#include "hk_descriptor_set_layout.h"
#include "hk_sampler.h"
#include "hk_sampler_index.h"
#include "hk_native_descriptor.h"
#include "hk_shader.h"
#include "hk_nir_sampler_bias.h"
#include "layout/layout.h"

#include "nir.h"
#include "nir_builder.h"
#include "nir_deref.h"
#include "nir_builder_opcodes.h"
#include "nir_intrinsics.h"
#include "nir_intrinsics_indices.h"
#include "shader_enums.h"
#include "vk_pipeline.h"

struct lower_descriptors_ctx {
   const struct hk_descriptor_set_layout *set_layouts[HK_MAX_SETS];

   bool clamp_desc_array_bounds;
   bool sparse_buffer_residency;
   /* Unbound pages are unmapped and soft faults read them as zero, so only
    * stores and atomics consult the residency map. */
   bool sparse_soft_unmapped;
   /* With sparse_soft_unmapped: the stores whose binding the shader also
    * reads. */
   struct set *sparse_guarded_stores;
   nir_address_format ubo_addr_format;
   nir_address_format ssbo_addr_format;
   uint64_t sparse_ro_offset;
   unsigned descriptor_generation;
   bool border_swizzle_from_image;
   bool scaled_sampling;
   /* Whether the hardware sampler word applies the API LOD bias. */
   bool sampler_has_lod_bias;
   bool d3d_nearest_mip;
   /* Coherent image loads and stores access memory directly instead of the
    * texture cache and PBE (see image_access_needs_memory_path()). */
   bool coherent_images_in_memory;
   /* Layered stores and atomics check the M5 store window record
    * (lower_m5_store_window()). */
   bool m5_store_window;
   /* AGX3D hardware LOD queries do not support array or cube textures;
    * lower fragment array/cube nir_texop_lod from derivatives and sampler
    * descriptor fields. */
   bool lower_array_cube_lod_query;
   /* Lower Gen5/Gen10 custom-border depth-compare gathers by probing raw depth
    * with clamp-to-0/clamp-to-1 and evaluating the sampler compare op against
    * the custom border directly in the shader. */
   bool gen5_shadow_gather_border;
   bool gen10_alt_border;
   bool defer_g17p_lod_bias;
   /* Hardware soft faults turn unmapped loads into zero, so uniform buffer
    * descriptors (standard, push, dynamic, mutable, and EXT_descriptor_buffer,
    * without UPDATE_UNUSED_WHILE_PENDING) can carry
    * ACCESS_BUFFER_DESCRIPTOR_AGX for speculative preamble hoisting guarded by
    * guard_speculative_load(). */
   bool soft_fault;
   /* True when agx_nir_lower_*texture_early() already folded Gen4 sampler LOD
    * bias into texture operands via nir_texop_lod_bias (which does not stamp
    * AGX_TEXTURE_FLAG_LOD_BIAS_APPLIED). */
   bool has_eager_gen4_lod_bias;
   mesa_shader_stage stage;
};

static bool
storage_address_has_map(const struct lower_descriptors_ctx *ctx)
{
   return ctx->ssbo_addr_format == nir_address_format_64bit_global_32bit_offset_map ||
          ctx->ssbo_addr_format == nir_address_format_64bit_bounded_global_map;
}

static bool
storage_address_is_64bit(const struct lower_descriptors_ctx *ctx)
{
   return ctx->ssbo_addr_format == nir_address_format_64bit_global_64bit_offset ||
          ctx->ssbo_addr_format == nir_address_format_64bit_bounded_global_64bit_offset;
}

static nir_def *
storage_address(nir_builder *b, nir_def *desc,
                const struct lower_descriptors_ctx *ctx)
{
   nir_def *parts[] = {nir_channel(b, desc, 0), nir_channel(b, desc, 1),
      nir_channel(b, desc, 2), nir_imm_int(b, 0),
      ctx->sparse_buffer_residency ? nir_channel(b, desc, 3) : nir_imm_int(b, 0)};
   return nir_vec(b, parts, 5);
}

static nir_def *
storage_address_64bit(nir_builder *b, nir_def *desc, nir_def *size64,
                      const struct lower_descriptors_ctx *ctx)
{
   nir_def *base = nir_pack_64_2x32(b, nir_trim_vector(b, desc, 2));
   nir_def *map_word =
      ctx->sparse_buffer_residency
         ? nir_u2u64(b, nir_channel(b, desc, 3))
         : nir_imm_int64(b, 0);
   return nir_vec4(b, base, size64, nir_imm_int64(b, 0), map_word);
}

static const struct hk_descriptor_set_binding_layout *
get_binding_layout(uint32_t set, uint32_t binding,
                   const struct lower_descriptors_ctx *ctx)
{
   assert(set < HK_MAX_SETS);
   assert(ctx->set_layouts[set] != NULL);

   const struct hk_descriptor_set_layout *set_layout = ctx->set_layouts[set];

   assert(binding < set_layout->binding_count);
   return &set_layout->binding[binding];
}

static const struct hk_descriptor_set_binding_layout *
layout_get_binding(uint32_t set, uint32_t binding, uint32_t set_layout_count,
                   struct vk_descriptor_set_layout *const *set_layouts)
{
   if (set >= MIN2(set_layout_count, HK_MAX_SETS) || set_layouts[set] == NULL)
      return NULL;

   const struct hk_descriptor_set_layout *set_layout =
      vk_to_hk_descriptor_set_layout(set_layouts[set]);
   if (binding >= set_layout->binding_count)
      return NULL;

   const struct hk_descriptor_set_binding_layout *bl =
      &set_layout->binding[binding];
   if (bl->array_size == 0)
      return NULL;

   return bl;
}

static bool
binding_matches_resource_index(
   const struct hk_descriptor_set_binding_layout *bl,
   nir_descriptor_type desc_type)
{
   if (bl == NULL)
      return false;

   switch (desc_type) {
   case nir_descriptor_type_uniform_buffer:
      switch (bl->type) {
      case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
         return true;
      case VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK:
         return bl->stride == 1;
      case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
      case VK_DESCRIPTOR_TYPE_MUTABLE_EXT:
         return bl->stride > 0;
      default:
         return false;
      }

   case nir_descriptor_type_storage_buffer:
      switch (bl->type) {
      case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
         return true;
      case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
      case VK_DESCRIPTOR_TYPE_MUTABLE_EXT:
         return bl->stride > 0 && bl->stride <= UINT8_MAX;
      default:
         return false;
      }

   case nir_descriptor_type_acceleration_structure:
      switch (bl->type) {
      case VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR:
      case VK_DESCRIPTOR_TYPE_MUTABLE_EXT:
         return bl->stride > 0;
      default:
         return false;
      }

   default:
      return false;
   }
}

static bool
binding_matches_deref(const struct hk_descriptor_set_binding_layout *bl)
{
   if (bl == NULL || bl->stride == 0)
      return false;

   switch (bl->type) {
   case VK_DESCRIPTOR_TYPE_SAMPLER:
   case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
   case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
   case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
   case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
   case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
   case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
   case VK_DESCRIPTOR_TYPE_MUTABLE_EXT:
      return true;
   default:
      return false;
   }
}

/* Every descriptor the shader reaches must exist in the pipeline layout with a
 * compatible binding. Vulkan makes the opposite invalid usage, but descriptor
 * lowering would dereference a missing set layout or abort on an empty or
 * mismatched binding and kill the process. */
bool
hk_nir_layout_has_descriptors(const nir_shader *nir, uint32_t set_layout_count,
                              struct vk_descriptor_set_layout *const *set_layouts)
{
   if (set_layout_count > HK_MAX_SETS ||
       (set_layout_count > 0 && set_layouts == NULL))
      return false;

   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic) {
               const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic == nir_intrinsic_vulkan_resource_index) {
                  const struct hk_descriptor_set_binding_layout *bl =
                     layout_get_binding(nir_intrinsic_desc_set(intr),
                                        nir_intrinsic_binding(intr),
                                        set_layout_count, set_layouts);
                  if (!binding_matches_resource_index(
                         bl, nir_intrinsic_desc_type(intr)))
                     return false;
               }
            } else if (instr->type == nir_instr_type_deref) {
               const nir_deref_instr *deref = nir_instr_as_deref(instr);
               if (deref->deref_type != nir_deref_type_var ||
                   !(deref->var->data.mode & (nir_var_uniform | nir_var_image)))
                  continue;
               const struct glsl_type *type = glsl_without_array(deref->type);
               if (glsl_type_is_image(type) || glsl_type_is_sampler(type) ||
                   glsl_type_is_texture(type)) {
                  const struct hk_descriptor_set_binding_layout *bl =
                     layout_get_binding(deref->var->data.descriptor_set,
                                        deref->var->data.binding,
                                        set_layout_count, set_layouts);
                  if (!binding_matches_deref(bl))
                     return false;
               }
            }
         }
      }
   }
   return true;
}

static bool
def_is_const_expr_rec(nir_scalar s, unsigned depth)
{
   if (depth == 0 || !s.def)
      return false;

   s = nir_scalar_resolved(s.def, s.comp);
   if (nir_scalar_is_const(s))
      return true;

   if (!nir_scalar_is_alu(s))
      return false;

   const nir_op op = nir_scalar_alu_op(s);
   switch (op) {
   case nir_op_mov:
   case nir_op_iadd:
   case nir_op_isub:
   case nir_op_imul:
   case nir_op_amul:
   case nir_op_imad:
   case nir_op_ishl:
   case nir_op_ushr:
   case nir_op_ishr:
   case nir_op_iand:
   case nir_op_ior:
   case nir_op_ixor:
   case nir_op_umin:
   case nir_op_umax:
   case nir_op_u2u16:
   case nir_op_u2u32:
   case nir_op_u2u64:
   case nir_op_i2i32:
   case nir_op_i2i64:
   case nir_op_bcsel: {
      const unsigned num_srcs = nir_op_infos[op].num_inputs;
      for (unsigned i = 0; i < num_srcs; i++) {
         if (!def_is_const_expr_rec(nir_scalar_chase_alu_src(s, i), depth - 1))
            return false;
      }
      return true;
   }
   default:
      return false;
   }
}

static bool
def_is_const_expr(nir_def *def)
{
   return def_is_const_expr_rec(nir_get_scalar(def, 0), 8);
}

static nir_def *
clamp_desc_array_index(nir_builder *b, nir_def *index, uint32_t array_size)
{
   const uint32_t max_idx = array_size > 0 ? array_size - 1 : 0;
   if (max_idx == 0)
      return nir_imm_int(b, 0);
   if (nir_def_is_const(index)) {
      return nir_imm_int(b, MIN2(nir_src_as_uint(nir_src_for_ssa(index)),
                                 max_idx));
   }
   return nir_umin(b, index, nir_imm_int(b, max_idx));
}

static nir_def *
load_speculatable(nir_builder *b, unsigned num_components, unsigned bit_size,
                  nir_def *addr, unsigned align)
{
   return nir_load_global_constant(b, num_components, bit_size, addr,
                                   .align_mul = align,
                                   .access = ACCESS_CAN_SPECULATE);
}

static nir_def *
load_root_ex(nir_builder *b, unsigned num_components, unsigned bit_size,
             nir_def *offset, unsigned align, bool can_speculate)
{
   nir_def *addr = nir_iadd(b, nir_load_root_agx(b), nir_u2u64(b, offset));

   if (can_speculate)
      return load_speculatable(b, num_components, bit_size, addr, align);

   return nir_load_global_constant(b, num_components, bit_size, addr,
                                   .align_mul = align);
}

static nir_def *
load_root(nir_builder *b, unsigned num_components, unsigned bit_size,
          nir_def *offset, unsigned align)
{
   return load_root_ex(b, num_components, bit_size, offset, align, true);
}

static bool
lower_load_constant(nir_builder *b, nir_intrinsic_instr *load,
                    const struct lower_descriptors_ctx *ctx)
{
   assert(load->intrinsic == nir_intrinsic_load_constant);

   unsigned root_offset;
   switch (ctx->stage) {
   case MESA_SHADER_COMPUTE:
      root_offset = hk_root_descriptor_offset(cs.constant_data_addr);
      break;
   /* A mesh pipeline has no vertex shader: its mesh shader is the hardware
    * vertex program (hk_bound_hw_vs()) and takes the vertex blob's slot. */
   case MESA_SHADER_VERTEX:
   case MESA_SHADER_MESH:
      root_offset = hk_root_descriptor_offset(draw.vs_constant_data_addr);
      break;
   case MESA_SHADER_FRAGMENT:
      root_offset = hk_root_descriptor_offset(draw.fs_constant_data_addr);
      break;
   default:
      return false;
   }

   uint32_t base = nir_intrinsic_base(load);

   b->cursor = nir_before_instr(&load->instr);

   const bool can_speculate =
      ctx->soft_fault || def_is_const_expr(load->src[0].ssa);
   nir_def *constant_data =
      load_root(b, 1, 64, nir_imm_int(b, root_offset), 8);
   nir_def *offset = nir_iadd_imm(b, load->src[0].ssa, base);
   nir_def *addr = nir_iadd(b, constant_data, nir_u2u64(b, offset));
   nir_def *data = nir_load_global_constant(
      b, load->def.num_components, load->def.bit_size, addr,
      .align_mul = nir_intrinsic_align_mul(load),
      .align_offset = nir_intrinsic_align_offset(load),
      .access = can_speculate ? ACCESS_CAN_SPECULATE : 0);

   nir_def_rewrite_uses(&load->def, data);

   return true;
}

static nir_def *
load_dynamic_buffer_start(nir_builder *b, uint32_t set,
                          const struct lower_descriptors_ctx *ctx)
{
   int dynamic_buffer_start_imm = 0;
   for (uint32_t s = 0; s < set; s++) {
      if (ctx->set_layouts[s] == NULL) {
         dynamic_buffer_start_imm = -1;
         break;
      }

      dynamic_buffer_start_imm += ctx->set_layouts[s]->vk.dynamic_descriptor_count;
   }

   if (dynamic_buffer_start_imm >= 0) {
      return nir_imm_int(b, dynamic_buffer_start_imm);
   } else {
      uint32_t root_offset =
         hk_root_descriptor_offset(set_dynamic_buffer_start) + set;

      return nir_u2u32(b, load_root(b, 1, 8, nir_imm_int(b, root_offset), 1));
   }
}

static bool
is_uniform_desc_index(nir_scalar s, unsigned depth)
{
   s = nir_scalar_chase_movs(s);
   if (nir_scalar_is_const(s))
      return true;
   if (depth == 0)
      return false;

   if (nir_scalar_is_intrinsic(s)) {
      nir_intrinsic_instr *intr = nir_def_as_intrinsic(s.def);
      if (intr->intrinsic == nir_intrinsic_load_push_constant)
         return is_uniform_desc_index(nir_get_scalar(intr->src[0].ssa, 0),
                                      depth - 1);
      if (intr->intrinsic == nir_intrinsic_load_preamble ||
          intr->intrinsic == nir_intrinsic_load_root_agx ||
          intr->intrinsic == nir_intrinsic_load_descriptor_set_agx ||
          intr->intrinsic == nir_intrinsic_load_draw_id ||
          intr->intrinsic == nir_intrinsic_load_base_vertex ||
          intr->intrinsic == nir_intrinsic_load_first_vertex ||
          intr->intrinsic == nir_intrinsic_load_base_instance ||
          intr->intrinsic == nir_intrinsic_load_view_index ||
          intr->intrinsic == nir_intrinsic_load_num_workgroups ||
          intr->intrinsic == nir_intrinsic_load_base_workgroup_id)
         return true;
      if (intr->intrinsic == nir_intrinsic_load_global_constant) {
         return (nir_intrinsic_access(intr) & ACCESS_CAN_SPECULATE) &&
                is_uniform_desc_index(nir_get_scalar(intr->src[0].ssa, 0),
                                      depth - 1);
      }
      if (intr->intrinsic == nir_intrinsic_load_global_constant_offset) {
         nir_intrinsic_instr *base = nir_src_as_intrinsic(intr->src[0]);
         if ((base && base->intrinsic == nir_intrinsic_load_root_agx) ||
             ((nir_intrinsic_access(intr) & ACCESS_CAN_SPECULATE) &&
              is_uniform_desc_index(nir_get_scalar(intr->src[0].ssa, 0),
                                    depth - 1)))
            return is_uniform_desc_index(nir_get_scalar(intr->src[1].ssa, 0),
                                         depth - 1);
      }
      return false;
   }

   if (!nir_scalar_is_alu(s))
      return false;

   const nir_op op = nir_scalar_alu_op(s);
   switch (op) {
   case nir_op_mov:
   case nir_op_iadd:
   case nir_op_isub:
   case nir_op_imul:
   case nir_op_amul:
   case nir_op_imad:
   case nir_op_ishl:
   case nir_op_ushr:
   case nir_op_ishr:
   case nir_op_iand:
   case nir_op_ior:
   case nir_op_ixor:
   case nir_op_inot:
   case nir_op_umin:
   case nir_op_umax:
   case nir_op_imin:
   case nir_op_imax:
   case nir_op_u2u8:
   case nir_op_u2u16:
   case nir_op_u2u32:
   case nir_op_u2u64:
   case nir_op_i2i8:
   case nir_op_i2i16:
   case nir_op_i2i32:
   case nir_op_i2i64:
   case nir_op_pack_64_2x32_split:
   case nir_op_unpack_64_2x32_split_x:
   case nir_op_unpack_64_2x32_split_y:
   case nir_op_bcsel:
   case nir_op_ieq:
   case nir_op_ine:
   case nir_op_ult:
   case nir_op_uge:
   case nir_op_ilt:
   case nir_op_ige:
   case nir_op_ubitfield_extract:
   case nir_op_ibitfield_extract:
      break;
   default:
      return false;
   }

   const unsigned num_srcs = nir_op_infos[op].num_inputs;
   for (unsigned i = 0; i < num_srcs; i++) {
      if (!is_uniform_desc_index(nir_scalar_chase_alu_src(s, i), depth - 1))
         return false;
   }
   return true;
}

static nir_def *
load_descriptor(nir_builder *b, unsigned num_components, unsigned bit_size,
                uint32_t set, uint32_t binding, nir_def *index,
                unsigned offset_B, bool buffer_binding,
                const struct lower_descriptors_ctx *ctx)
{
   const struct hk_descriptor_set_binding_layout *binding_layout =
      get_binding_layout(set, binding, ctx);
   /* A mutable descriptor read as a storage buffer holds the same record as a
    * storage buffer descriptor; past it are the bytes of whatever it held
    * before. */
   const bool map_address = storage_address_has_map(ctx) &&
      (binding_layout->type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER ||
       binding_layout->type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC ||
       (binding_layout->type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT &&
        num_components == 5));
   const bool ssbo_64bit = storage_address_is_64bit(ctx) &&
      (binding_layout->type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER ||
       binding_layout->type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC ||
       (binding_layout->type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT &&
        num_components == 4 && bit_size == 64));
   const unsigned load_components =
      (map_address || ssbo_64bit) ? 4 : num_components;
   const unsigned load_bit_size = ssbo_64bit ? 32 : bit_size;

   const bool can_speculate =
      ctx->soft_fault || ctx->clamp_desc_array_bounds ||
      def_is_const_expr(index);

   if (ctx->clamp_desc_array_bounds)
      index = clamp_desc_array_index(b, index, binding_layout->array_size);

   switch (binding_layout->type) {
   case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
   case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC: {
      /* Statically indexed non-partially-bound dynamic descriptors are valid
       * (or null with size == 0) on every path, matching static buffers below.
       * On soft-fault Gen9/Gen10 GPUs, uniformly indexed dynamic descriptors
       * (without UPDATE_UNUSED_WHILE_PENDING) are also safe to speculate
       * through onto AGX_ZERO_PAGE_ADDRESS.
       */
      const bool static_dyn_valid =
         binding_layout->array_size > 0 && nir_def_is_const(index) &&
         !(binding_layout->flags &
           (VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT |
            VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT |
            VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT));
      const bool soft_fault_dyn_valid =
         ctx->soft_fault && binding_layout->array_size > 0 &&
         !(binding_layout->flags &
           VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT) &&
         is_uniform_desc_index(nir_get_scalar(index, 0), 8);
      const bool always_valid =
         (ctx->descriptor_generation == AGX_DESCRIPTOR_GENERATION_9 ||
          ctx->descriptor_generation == AGX_DESCRIPTOR_GENERATION_10) &&
         (static_dyn_valid || soft_fault_dyn_valid);

      /* Get the index in the root descriptor table dynamic_buffers array. */
      nir_def *dynamic_buffer_start = load_dynamic_buffer_start(b, set, ctx);

      index = nir_iadd(b, index,
                       nir_iadd_imm(b, dynamic_buffer_start,
                                    binding_layout->dynamic_buffer_index));

      nir_def *root_desc_offset = nir_iadd_imm(
         b, nir_amul_imm(b, index, sizeof(struct hk_buffer_address)),
         hk_root_descriptor_offset(dynamic_buffers));

      if (binding_layout->type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC &&
          ctx->ssbo_addr_format == nir_address_format_64bit_global) {
         assert(num_components == 1 && bit_size == 64);
         nir_def *desc =
            load_root_ex(b, 1, 64, root_desc_offset, 16, can_speculate);
         if (buffer_binding || always_valid) {
            nir_intrinsic_instr *desc_intr = nir_def_as_intrinsic(desc);
            nir_intrinsic_set_access(
               desc_intr, nir_intrinsic_access(desc_intr) |
                             (always_valid ? ACCESS_BUFFER_DESCRIPTOR_AGX : 0) |
                             (buffer_binding ? ACCESS_BUFFER_BINDING_AGX : 0));
         }
         return desc;
      }

      assert((ssbo_64bit ? num_components == 4 && bit_size == 64
                         : num_components == (map_address ? 5 : 4) &&
                              bit_size == 32));
      nir_def *desc =
         load_root_ex(b, 4, 32, root_desc_offset, 16, can_speculate);
      if (buffer_binding || always_valid) {
         nir_intrinsic_instr *desc_intr = nir_def_as_intrinsic(desc);
         nir_intrinsic_set_access(
            desc_intr, nir_intrinsic_access(desc_intr) |
                          (always_valid ? ACCESS_BUFFER_DESCRIPTOR_AGX : 0) |
                          (buffer_binding ? ACCESS_BUFFER_BINDING_AGX : 0));
      }

      if (ssbo_64bit) {
         nir_def *root_size_offset = nir_iadd_imm(
            b, nir_amul_imm(b, index, sizeof(uint64_t)),
            hk_root_descriptor_offset(dynamic_buffer_sizes));
         nir_def *size64 =
            load_root_ex(b, 1, 64, root_size_offset, 8, can_speculate);
         if (buffer_binding || always_valid) {
            nir_intrinsic_instr *size_intr = nir_def_as_intrinsic(size64);
            nir_intrinsic_set_access(
               size_intr, nir_intrinsic_access(size_intr) |
                             (always_valid ? ACCESS_BUFFER_DESCRIPTOR_AGX : 0) |
                             (buffer_binding ? ACCESS_BUFFER_BINDING_AGX : 0));
         }
         return storage_address_64bit(b, desc, size64, ctx);
      }

      if (map_address)
         return storage_address(b, desc, ctx);

      if (binding_layout->type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC &&
          ctx->sparse_buffer_residency &&
          (ctx->descriptor_generation == 9 || ctx->descriptor_generation == 10))
         return desc;

      /* We know a priori that the .w component (offset) is zero. */
      return nir_vector_insert_imm(b, desc, nir_imm_int(b, 0), 3);
   }

   case VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK: {
      nir_def *base_addr = nir_iadd_imm(b, nir_load_descriptor_set_agx(b, set),
                                        binding_layout->offset);

      assert(binding_layout->stride == 1);
      const uint32_t binding_size = binding_layout->array_size;

      /* Convert it to nir_address_format_64bit_bounded_global */
      assert(num_components == (map_address ? 5 : 4) && bit_size == 32);
      return nir_vec4(b, nir_unpack_64_2x32_split_x(b, base_addr),
                      nir_unpack_64_2x32_split_y(b, base_addr),
                      nir_imm_int(b, binding_size), nir_imm_int(b, 0));
   }

   default: {
      assert(binding_layout->stride > 0);
      nir_def *desc_ubo_offset =
         nir_iadd_imm(b, nir_amul_imm(b, index, binding_layout->stride),
                      binding_layout->offset + offset_B);

      unsigned desc_align_mul = (1 << (ffs(binding_layout->stride) - 1));
      desc_align_mul = MIN2(desc_align_mul, 16);
      unsigned desc_align_offset = binding_layout->offset + offset_B;
      desc_align_offset %= desc_align_mul;

      /* Unless it may be partly bound, a statically used descriptor in a
       * bound set is valid on every path (VUID-vkCmdDraw-None-08114), so
       * G17P can hoist constant reads through it past the branches that guard
       * them, see agx_nir_opt_preamble. A descriptor buffer only has to hold
       * valid descriptors where they are dynamically used
       * (VUID-vkCmdDraw-None-08116), and a descriptor updated while the
       * command runs (UPDATE_UNUSED_WHILE_PENDING) may be read half old and
       * half new, so neither is always valid on hard-fault GPUs.
       *
       * On descriptor-generation 9/10 GPUs with agx_has_soft_fault()
       * (not strictly G17P-only), speculating a constant-offset load
       * through any uniformly indexed buffer descriptor (standard, push,
       * mutable, or EXT_descriptor_buffer, without UPDATE_UNUSED_WHILE_PENDING)
       * cannot fault: guard_speculative_load() redirects bound <= offset
       * (including null descriptors) to AGX_ZERO_PAGE_ADDRESS, and soft-fault
       * hardware turns any unmapped VA from an uninitialized untaken slot (or
       * OOB tail words of a widened robust load) into zero without side
       * effects.
       */
      const bool desc_buf_only =
         (ctx->set_layouts[set]->vk.flags &
          VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT) &&
         !(ctx->set_layouts[set]->vk.flags &
           VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR);
      const bool is_std_buf_desc =
         binding_layout->type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER ||
         binding_layout->type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      const bool is_buf_desc =
         is_std_buf_desc ||
         (binding_layout->type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT &&
          buffer_binding);
      const bool static_set_valid =
         !desc_buf_only && binding_layout->array_size > 0 &&
         nir_def_is_const(index) && is_std_buf_desc &&
         !(binding_layout->flags &
           (VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT |
            VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT |
            VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT));
      const bool soft_fault_valid =
         ctx->soft_fault && binding_layout->array_size > 0 && is_buf_desc &&
         !(binding_layout->flags &
           VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT) &&
         is_uniform_desc_index(nir_get_scalar(index, 0), 8);
      const bool always_valid =
         (ctx->descriptor_generation == AGX_DESCRIPTOR_GENERATION_9 ||
          ctx->descriptor_generation == AGX_DESCRIPTOR_GENERATION_10) &&
         (static_set_valid || soft_fault_valid);

      const enum gl_access_qualifier desc_access =
         (can_speculate ? ACCESS_CAN_SPECULATE : 0) |
         (always_valid ? ACCESS_BUFFER_DESCRIPTOR_AGX : 0) |
         (buffer_binding ? ACCESS_BUFFER_BINDING_AGX : 0);

      nir_def *desc;
      nir_def *set_addr = nir_load_descriptor_set_agx(b, set);
      desc = nir_load_global_constant_offset(
         b, load_components, load_bit_size, set_addr, desc_ubo_offset,
         .align_mul = desc_align_mul, .align_offset = desc_align_offset,
         .access = desc_access);

      if (ssbo_64bit) {
         assert(num_components == 4 && bit_size == 64);
         nir_def *size64;
         if (binding_layout->stride >= sizeof(struct hk_storage_buffer_address)) {
            unsigned size_align_mul = MIN2(desc_align_mul, 8);
            unsigned size_align_offset =
               (desc_align_offset +
                offsetof(struct hk_storage_buffer_address, size64)) %
               size_align_mul;
            size64 = nir_load_global_constant_offset(
               b, 1, 64, set_addr,
               nir_iadd_imm(b, desc_ubo_offset,
                            offsetof(struct hk_storage_buffer_address, size64)),
               .align_mul = size_align_mul,
               .align_offset = size_align_offset,
               .access = desc_access);
         } else {
            size64 = nir_u2u64(b, nir_channel(b, desc, 2));
         }
         return storage_address_64bit(b, desc, size64, ctx);
      }

      if (binding_layout->type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT &&
          map_address)
         return storage_address(b, desc, ctx);

      if ((binding_layout->type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER ||
           (binding_layout->type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT &&
            buffer_binding && num_components == 1 && bit_size == 64)) &&
          ctx->ssbo_addr_format == nir_address_format_64bit_global) {
         assert(num_components == 1 && bit_size == 64);
         return desc;
      }

      if (binding_layout->type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER ||
          binding_layout->type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER) {
         assert(num_components == (map_address ? 5 : 4) && bit_size == 32);
         if (map_address)
            return storage_address(b, desc, ctx);

         if (!(binding_layout->type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER &&
               ctx->sparse_buffer_residency &&
               (ctx->descriptor_generation == 9 ||
                ctx->descriptor_generation == 10))) {
            /* We know a priori that the .w component (offset) is zero. */
            desc = nir_vector_insert_imm(b, desc, nir_imm_int(b, 0), 3);
         }
      }
      return desc;
   }
   }
}

static bool
is_idx_intrin(nir_intrinsic_instr *intrin)
{
   while (intrin->intrinsic == nir_intrinsic_vulkan_resource_reindex) {
      intrin = nir_src_as_intrinsic(intrin->src[0]);
      if (intrin == NULL)
         return false;
   }

   return intrin->intrinsic == nir_intrinsic_vulkan_resource_index;
}

static nir_def *
load_descriptor_for_idx_intrin(nir_builder *b, nir_intrinsic_instr *intrin,
                               const struct lower_descriptors_ctx *ctx)
{
   nir_def *index = nir_imm_int(b, 0);

   /* load_descriptor tells a constant index from a dynamic one. */
   b->constant_fold_alu = true;
   while (intrin->intrinsic == nir_intrinsic_vulkan_resource_reindex) {
      index = nir_iadd(b, index, intrin->src[1].ssa);
      intrin = nir_src_as_intrinsic(intrin->src[0]);
   }

   assert(intrin->intrinsic == nir_intrinsic_vulkan_resource_index);
   uint32_t set = nir_intrinsic_desc_set(intrin);
   uint32_t binding = nir_intrinsic_binding(intrin);
   index = nir_iadd(b, index, intrin->src[0].ssa);
   b->constant_fold_alu = false;

   const nir_descriptor_type desc_type = nir_intrinsic_desc_type(intrin);

   /* A buffer descriptor is a vec4 (address, size, ...); an acceleration
    * structure is a bare 64-bit BVH address, and rq_initialize consumes it
    * as one.  Loading it as a vec4 would both read past the descriptor and
    * hand the ray-query lowering the wrong-shaped value. */
   if (desc_type == nir_descriptor_type_acceleration_structure)
      return load_descriptor(b, 1, 64, set, binding, index, 0, false, ctx);

   if (desc_type == nir_descriptor_type_storage_buffer &&
       ctx->ssbo_addr_format == nir_address_format_64bit_global)
      return load_descriptor(b, 1, 64, set, binding, index, 0, true, ctx);

   if (desc_type == nir_descriptor_type_storage_buffer &&
       storage_address_is_64bit(ctx))
      return load_descriptor(b, 4, 64, set, binding, index, 0, true, ctx);

   const unsigned components =
      desc_type == nir_descriptor_type_storage_buffer &&
      storage_address_has_map(ctx) ? 5 : 4;
   nir_def *desc =
      load_descriptor(b, components, 32, set, binding, index, 0, true, ctx);
   const bool ssbo_uses_sparse_word =
      desc_type == nir_descriptor_type_storage_buffer &&
      !storage_address_has_map(ctx) &&
      ctx->sparse_buffer_residency &&
      (ctx->descriptor_generation == 9 || ctx->descriptor_generation == 10);
   if ((desc_type == nir_descriptor_type_uniform_buffer ||
        (desc_type == nir_descriptor_type_storage_buffer &&
         !ssbo_uses_sparse_word)) &&
       !nir_scalar_is_const(nir_scalar_resolved(desc, 3))) {
      /* Every buffer descriptor (including mutable slots written as
       * VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER or VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
       * leaves the .w offset word zero unless M5 sparse residency consumes it. */
      desc = nir_vector_insert_imm(b, desc, nir_imm_int(b, 0), 3);
   }
   return desc;
}

static bool
try_lower_load_vulkan_descriptor(nir_builder *b, nir_intrinsic_instr *intrin,
                                 const struct lower_descriptors_ctx *ctx)
{
   ASSERTED const nir_descriptor_type desc_type =
      nir_intrinsic_desc_type(intrin);
   b->cursor = nir_before_instr(&intrin->instr);

   nir_intrinsic_instr *idx_intrin = nir_src_as_intrinsic(intrin->src[0]);
   if (idx_intrin == NULL || !is_idx_intrin(idx_intrin)) {
      assert(desc_type == nir_descriptor_type_storage_buffer);
      return false;
   }

   nir_def *desc = load_descriptor_for_idx_intrin(b, idx_intrin, ctx);

   nir_def_rewrite_uses(&intrin->def, desc);

   return true;
}

static bool
_lower_sysval_to_root_table(nir_builder *b, nir_intrinsic_instr *intrin,
                            uint32_t root_table_offset)
{
   b->cursor = nir_instr_remove(&intrin->instr);
   assert((root_table_offset & 3) == 0 && "aligned");

   nir_def *val = load_root(b, intrin->def.num_components, intrin->def.bit_size,
                            nir_imm_int(b, root_table_offset), 4);

   nir_def_rewrite_uses(&intrin->def, val);

   return true;
}

#define lower_sysval_to_root_table(b, intrin, member)                          \
   _lower_sysval_to_root_table(b, intrin, hk_root_descriptor_offset(member))

static bool
lower_load_push_constant(nir_builder *b, nir_intrinsic_instr *load,
                         const struct lower_descriptors_ctx *ctx)
{
   const uint32_t push_region_offset = hk_root_descriptor_offset(push);
   const uint32_t base = nir_intrinsic_base(load);

   b->cursor = nir_before_instr(&load->instr);

   const bool can_speculate =
      ctx->soft_fault || def_is_const_expr(load->src[0].ssa);
   nir_def *offset =
      nir_iadd_imm(b, load->src[0].ssa, push_region_offset + base);

   nir_def *val = load_root_ex(b, load->def.num_components, load->def.bit_size,
                               offset, load->def.bit_size / 8, can_speculate);

   nir_def_rewrite_uses(&load->def, val);

   return true;
}

static void
get_resource_deref_binding(nir_builder *b, nir_deref_instr *deref,
                           uint32_t *set, uint32_t *binding, nir_def **index)
{
   if (deref->deref_type == nir_deref_type_array) {
      *index = deref->arr.index.ssa;
      deref = nir_deref_instr_parent(deref);
   } else {
      *index = nir_imm_int(b, 0);
   }

   assert(deref->deref_type == nir_deref_type_var);
   nir_variable *var = deref->var;

   *set = var->data.descriptor_set;
   *binding = var->data.binding;
}

static nir_def *
load_resource_deref_desc(nir_builder *b, unsigned num_components,
                         unsigned bit_size, nir_deref_instr *deref,
                         unsigned offset_B,
                         const struct lower_descriptors_ctx *ctx)
{
   uint32_t set, binding;
   nir_def *index;
   get_resource_deref_binding(b, deref, &set, &binding, &index);
   return load_descriptor(b, num_components, bit_size, set, binding, index,
                          offset_B, false, ctx);
}

static nir_def *
load_image_handle(nir_builder *b, const struct lower_descriptors_ctx *ctx,
                  nir_src src, unsigned offset_B)

{
   uint32_t set, binding;
   nir_def *index;
   get_resource_deref_binding(b, nir_src_as_deref(src), &set, &binding, &index);

   const struct hk_descriptor_set_binding_layout *binding_layout =
      get_binding_layout(set, binding, ctx);

   if (ctx->clamp_desc_array_bounds)
      index = clamp_desc_array_index(b, index, binding_layout->array_size);

   assert(binding_layout->stride > 0);
   nir_def *desc_offs_B =
      nir_iadd_imm(b, nir_amul_imm(b, index, binding_layout->stride),
                   binding_layout->offset + offset_B);

   return nir_bindless_image_agx(b, desc_offs_B, .desc_set = set);
}

/*
 * On GPUs with several clusters and the AGX2 cache operations (G13 and G14
 * Pro/Max/Ultra), and on multi-die AGX3 GPUs (G17D / M5 Ultra), PBE stores
 * and texture-path loads are not coherent between clusters/dies: even with
 * device-scope release/acquire barriers, an image texel written on one
 * cluster/die can still read stale on another. Device memory accesses that are
 * encoded coherent do reach the other clusters/dies. So coherent and volatile
 * image loads and stores (ACCESS_COHERENT also marks the accesses that
 * MakeAvailable/MakeVisible cover, see nir_lower_memory_model) access the
 * texel in memory directly, through the address computation that image atomics
 * use. Storage images stay uncompressed when this path is active. Plain
 * 16-bit-channel, 32-bit-channel, and non-atomic 64-bit integer formats take
 * this path directly; on Gen9/Gen10, formatless coherent accesses
 * (PIPE_FORMAT_NONE, as emitted for DX12 globallycoherent UAVs) inspect the
 * PBE descriptor at runtime and take the direct memory path for those plain
 * 16/32-bit formats while falling back to the native path for other formats.
 * 64-bit ACCESS_ATOMIC loads and stores stay on the bindless PBE path so
 * lower_bindless_image_atomic64_load_store() and agx_nir_lower_global_atomic64()
 * serialize them through the striped spinlock table alongside 64-bit atomics.
 */
static bool
image_access_needs_memory_path(nir_intrinsic_instr *intr,
                               const struct lower_descriptors_ctx *ctx,
                               enum pipe_format *format_out)
{
   if (!ctx->coherent_images_in_memory)
      return false;

   const bool is_load = intr->intrinsic == nir_intrinsic_image_deref_load;
   const bool is_store = intr->intrinsic == nir_intrinsic_image_deref_store;
   if (!is_load && !is_store)
      return false;

   nir_variable *var = nir_intrinsic_get_var(intr, 0);
   const enum gl_access_qualifier access =
      nir_intrinsic_access(intr) | (var ? var->data.access : 0);
   if (!(access & (ACCESS_COHERENT | ACCESS_VOLATILE)))
      return false;

   const unsigned bit_size =
      is_load ? intr->def.bit_size : nir_src_bit_size(intr->src[3]);
   if ((access & ACCESS_ATOMIC) && bit_size == 64)
      return false;

   switch (nir_intrinsic_image_dim(intr)) {
   case GLSL_SAMPLER_DIM_1D:
   case GLSL_SAMPLER_DIM_2D:
   case GLSL_SAMPLER_DIM_3D:
   case GLSL_SAMPLER_DIM_CUBE:
      break;
   default:
      return false;
   }

   enum pipe_format format = nir_intrinsic_format(intr);
   if (format == PIPE_FORMAT_NONE && var)
      format = var->data.image.format;
   if (format == PIPE_FORMAT_NONE && bit_size == 64)
      format = PIPE_FORMAT_R64_UINT;

   switch (format) {
   case PIPE_FORMAT_R16_FLOAT:
   case PIPE_FORMAT_R16_SINT:
   case PIPE_FORMAT_R16_UINT:
   case PIPE_FORMAT_R16G16_FLOAT:
   case PIPE_FORMAT_R16G16_SINT:
   case PIPE_FORMAT_R16G16_UINT:
   case PIPE_FORMAT_R16G16B16A16_FLOAT:
   case PIPE_FORMAT_R16G16B16A16_SINT:
   case PIPE_FORMAT_R16G16B16A16_UINT:
      if (bit_size != 16 && bit_size != 32)
         return false;
      *format_out = format;
      return true;
   case PIPE_FORMAT_R32_FLOAT:
   case PIPE_FORMAT_R32_SINT:
   case PIPE_FORMAT_R32_UINT:
   case PIPE_FORMAT_R32G32_FLOAT:
   case PIPE_FORMAT_R32G32_SINT:
   case PIPE_FORMAT_R32G32_UINT:
   case PIPE_FORMAT_R32G32B32A32_FLOAT:
   case PIPE_FORMAT_R32G32B32A32_SINT:
   case PIPE_FORMAT_R32G32B32A32_UINT:
      if (bit_size != 16 && bit_size != 32)
         return false;
      *format_out = format;
      return true;
   case PIPE_FORMAT_R64_SINT:
   case PIPE_FORMAT_R64_UINT:
      if (bit_size != 64)
         return false;
      *format_out = format;
      return true;
   case PIPE_FORMAT_NONE:
      if ((ctx->descriptor_generation == AGX_DESCRIPTOR_GENERATION_9 ||
           ctx->descriptor_generation == AGX_DESCRIPTOR_GENERATION_10) &&
          (bit_size == 16 || bit_size == 32)) {
         *format_out = PIPE_FORMAT_NONE;
         return true;
      }
      return false;
   default:
      return false;
   }
}

static nir_def *
agx3_pbe_layout_valid(nir_builder *b, nir_def *w0, nir_def *w1, nir_def *w3,
                      unsigned descriptor_generation, nir_def **channels_out)
{
   nir_def *layout = nir_iand_imm(b, nir_ushr_imm(b, w0, 4), 0x3u);
   nir_def *channels = nir_iand_imm(b, nir_ushr_imm(b, w0, 6), 0x7fu);
   /* Mipmapped uncompressed Gen9/Gen10 PBE descriptors set Extended (w3[31])
    * for their mip-chain words while keeping atomic_sw intact. Check the
    * Compressed bit (word0[61] = w1[29] on Gen10, word0[59] = w1[27] on Gen9)
    * and reject Extended only on linear layouts (Gen9 linear 2D arrays, which
    * omit atomic_sw). */
   const uint32_t comp_bit =
      descriptor_generation == AGX_DESCRIPTOR_GENERATION_10 ? (1u << 29)
                                                            : (1u << 27);
   nir_def *not_compressed = nir_ieq_imm(b, nir_iand_imm(b, w1, comp_bit), 0);
   nir_def *not_interchange = nir_ine_imm(b, layout, AGX_LAYOUT_INTERCHANGE);
   nir_def *not_linear_ext = nir_inot(
      b, nir_iand(b, nir_ieq_imm(b, layout, AGX_LAYOUT_LINEAR),
                  nir_ine_imm(b, nir_iand_imm(b, w3, 1u << 31), 0)));
   if (channels_out)
      *channels_out = channels;
   return nir_iand(b, nir_iand(b, not_compressed, not_interchange),
                   not_linear_ext);
}

static nir_def *
agx3_pbe_words_blocksize_valid(nir_builder *b, nir_def *w0, nir_def *w1,
                               nir_def *w3, unsigned descriptor_generation,
                               unsigned blocksize_B)
{
   nir_def *channels = NULL;
   nir_def *layout_ok = agx3_pbe_layout_valid(b, w0, w1, w3,
                                              descriptor_generation, &channels);

   nir_def *fmt_ok;
   if (blocksize_B == 1) {
      fmt_ok = nir_ieq_imm(b, channels, AGX_CHANNELS_R8);
   } else if (blocksize_B == 2) {
      fmt_ok = nir_iand(b, nir_uge_imm(b, channels, AGX_CHANNELS_R16),
                        nir_ule_imm(b, channels, AGX_CHANNELS_R5G5B5A1));
   } else if (blocksize_B == 4) {
      fmt_ok = nir_iand(b, nir_uge_imm(b, channels, AGX_CHANNELS_R32),
                        nir_ule_imm(b, channels, AGX_CHANNELS_R8G8B8A8));
   } else if (blocksize_B == 8) {
      fmt_ok = nir_ior(b, nir_ieq_imm(b, channels, AGX_CHANNELS_R32G32),
                       nir_ieq_imm(b, channels, AGX_CHANNELS_R16G16B16A16));
   } else if (blocksize_B == 16) {
      fmt_ok = nir_ieq_imm(b, channels, AGX_CHANNELS_R32G32B32A32);
   } else {
      fmt_ok = nir_imm_false(b);
   }

   return nir_iand(b, layout_ok, fmt_ok);
}

static nir_def *
agx3_pbe_blocksize_valid(nir_builder *b, nir_def *pbe,
                         unsigned descriptor_generation, unsigned blocksize_B)
{
   if (descriptor_generation != AGX_DESCRIPTOR_GENERATION_9 &&
       descriptor_generation != AGX_DESCRIPTOR_GENERATION_10)
      return nir_imm_true(b);

   nir_def *desc = nir_load_from_texture_handle_agx(b, pbe);
   nir_def *words = nir_load_global_constant(b, 4, 32, desc, .align_mul = 4);
   return agx3_pbe_words_blocksize_valid(
      b, nir_channel(b, words, 0), nir_channel(b, words, 1),
      nir_channel(b, words, 3), descriptor_generation, blocksize_B);
}

static nir_def *
convert_and_pad_memory_texel(nir_builder *b, nir_def *texel,
                             unsigned channels, unsigned dest_bit_size,
                             unsigned num_components, nir_alu_type base_type)
{
   if (texel->bit_size != dest_bit_size) {
      if (base_type == nir_type_float)
         texel = dest_bit_size == 32 ? nir_f2f32(b, texel) : nir_f2f16(b, texel);
      else if (base_type == nir_type_int)
         texel = dest_bit_size == 32 ? nir_i2i32(b, texel) : nir_i2i16(b, texel);
      else
         texel = dest_bit_size == 32 ? nir_u2u32(b, texel) : nir_u2u16(b, texel);
   }

   /* Missing channels read as 0, 0, 1. */
   nir_def *zero = nir_imm_intN_t(b, 0, dest_bit_size);
   nir_def *one = base_type == nir_type_float
                     ? nir_imm_floatN_t(b, 1.0, dest_bit_size)
                     : nir_imm_intN_t(b, 1, dest_bit_size);
   nir_def *chans[4];
   for (unsigned c = 0; c < 4; ++c) {
      if (c < channels)
         chans[c] = nir_channel(b, texel, c);
      else if (c == 3)
         chans[c] = one;
      else
         chans[c] = zero;
   }
   return nir_vec(b, chans, num_components);
}

static nir_def *
convert_memory_store_val(nir_builder *b, nir_def *val, unsigned channels,
                         unsigned mem_bit_size, nir_alu_type base_type)
{
   val = nir_trim_vector(b, val, channels);
   if (val->bit_size != mem_bit_size) {
      if (base_type == nir_type_float)
         val = mem_bit_size == 16 ? nir_f2f16(b, val) : nir_f2f32(b, val);
      else if (base_type == nir_type_int)
         val = mem_bit_size == 16 ? nir_i2i16(b, val) : nir_i2i32(b, val);
      else
         val = mem_bit_size == 16 ? nir_u2u16(b, val) : nir_u2u32(b, val);
   }
   return val;
}

static nir_def *
agx3_pbe_formatless_supported(nir_builder *b, nir_def *w0, nir_def *w1,
                              nir_def *w3, unsigned descriptor_generation,
                              nir_alu_type base_type, nir_def **channels_out)
{
   nir_def *channels = NULL;
   nir_def *layout_ok = agx3_pbe_layout_valid(b, w0, w1, w3,
                                              descriptor_generation, &channels);
   nir_def *type = nir_iand_imm(b, nir_ushr_imm(b, w0, 13), 0x7u);
   nir_def *not_srgb = nir_ieq_imm(b, nir_iand_imm(b, w3, 1u << 29), 0);

   unsigned expected_type;
   if (base_type == nir_type_float)
      expected_type = AGX_TEXTURE_TYPE_FLOAT;
   else if (base_type == nir_type_int)
      expected_type = AGX_TEXTURE_TYPE_SINT;
   else
      expected_type = AGX_TEXTURE_TYPE_UINT;

   nir_def *ch_ok = nir_ior(
      b,
      nir_ior(b,
              nir_ior(b, nir_ieq_imm(b, channels, AGX_CHANNELS_R16),
                      nir_ieq_imm(b, channels, AGX_CHANNELS_R16G16)),
              nir_ieq_imm(b, channels, AGX_CHANNELS_R16G16B16A16)),
      nir_ior(b,
              nir_ior(b, nir_ieq_imm(b, channels, AGX_CHANNELS_R32),
                      nir_ieq_imm(b, channels, AGX_CHANNELS_R32G32)),
              nir_ieq_imm(b, channels, AGX_CHANNELS_R32G32B32A32)));

   *channels_out = channels;
   return nir_iand(b, nir_iand(b, layout_ok, not_srgb),
                   nir_iand(b, nir_ieq_imm(b, type, expected_type), ch_ok));
}

static nir_def *
emit_store_window_index(nir_builder *b, nir_def *x, nir_def *y, nir_def *z,
                        nir_def *width, nir_def *tiles,
                        nir_def *layer_stride_el);

static void
lower_store_window_emit(nir_builder *b, nir_intrinsic_instr *intr,
                        nir_def *pbe, nir_def *pbe_addr,
                        nir_deref_instr *deref,
                        const struct lower_descriptors_ctx *ctx,
                        bool post_desc, bool atomic_rmw, bool atomic_load64,
                        bool atomic_store64, bool is_1d, uint8_t active_mask);

static nir_def *
memory_image_blocksize_from_channels(nir_builder *b, nir_def *pbe_ch)
{
   nir_def *is_2 = nir_ieq_imm(b, pbe_ch, AGX_CHANNELS_R16);
   nir_def *is_4 = nir_ior(b, nir_ieq_imm(b, pbe_ch, AGX_CHANNELS_R16G16),
                           nir_ieq_imm(b, pbe_ch, AGX_CHANNELS_R32));
   nir_def *is_8 =
      nir_ior(b, nir_ieq_imm(b, pbe_ch, AGX_CHANNELS_R16G16B16A16),
              nir_ieq_imm(b, pbe_ch, AGX_CHANNELS_R32G32));
   return nir_bcsel(b, is_2, nir_imm_int(b, 2),
                    nir_bcsel(b, is_4, nir_imm_int(b, 4),
                              nir_bcsel(b, is_8, nir_imm_int(b, 8),
                                        nir_imm_int(b, 16))));
}

struct memory_image_window_info {
   bool active;
   nir_def *is_window;
   nir_def *x, *y, *z;
   nir_def *width, *tiles, *layer_stride_el;
};

static bool
memory_image_may_use_store_window(nir_builder *b, nir_deref_instr *deref,
                                  enum glsl_sampler_dim dim, bool array,
                                  const struct lower_descriptors_ctx *ctx)
{
   if (ctx->descriptor_generation != AGX_DESCRIPTOR_GENERATION_10 ||
       (dim != GLSL_SAMPLER_DIM_CUBE &&
        !(array && (dim == GLSL_SAMPLER_DIM_1D || dim == GLSL_SAMPLER_DIM_2D))))
      return false;

   uint32_t set, binding;
   nir_def *unused_index;
   get_resource_deref_binding(b, deref, &set, &binding, &unused_index);
   return get_binding_layout(set, binding, ctx)->stride >=
          HK_M5_STORE_WINDOW_OFFSET + HK_M5_STORE_WINDOW_SIZE;
}

static nir_def *
memory_image_in_bounds(nir_builder *b, nir_deref_instr *deref,
                       nir_def *texture, nir_def *coord,
                       enum glsl_sampler_dim dim, bool array,
                       unsigned coord_comps,
                       const struct lower_descriptors_ctx *ctx,
                       struct memory_image_window_info *win)
{
   memset(win, 0, sizeof(*win));
   /* Cube and cube-array storage views are packed as 2D arrays of faces
    * (cubes_to_2d in hk_image_view.c). Querying the texture descriptor as a 2D
    * array directly returns (width, height, total_faces) without dividing the
    * layer count by 6 or dropping the 3rd component on non-array cubes. */
   const enum glsl_sampler_dim size_dim =
      dim == GLSL_SAMPLER_DIM_CUBE ? GLSL_SAMPLER_DIM_2D : dim;
   const bool size_array = dim == GLSL_SAMPLER_DIM_CUBE ? true : array;
   nir_def *size = nir_bindless_image_size(b, coord_comps, 32, texture,
                                           nir_imm_int(b, 0),
                                           .image_dim = size_dim,
                                           .image_array = size_array);
   nir_def *tex_in_bounds = nir_ball(b, nir_ult(b, coord, size));
   if (!memory_image_may_use_store_window(b, deref, dim, array, ctx))
      return tex_in_bounds;

   const bool is_1d = dim == GLSL_SAMPLER_DIM_1D;
   nir_def *window =
      load_resource_deref_desc(b, 4, 32, deref, HK_M5_STORE_WINDOW_OFFSET, ctx);
   nir_def *layer_stride_el = nir_channel(b, window, 0);
   nir_def *tiles = nir_channel(b, window, 1);
   nir_def *win_size = nir_channel(b, window, 2);
   nir_def *layers = nir_channel(b, window, 3);
   nir_def *width = nir_iand_imm(b, win_size, 0xffff);
   nir_def *height = nir_ushr_imm(b, win_size, 16);
   nir_def *x = nir_channel(b, coord, 0);
   nir_def *y = is_1d ? nir_imm_int(b, 0) : nir_channel(b, coord, 1);
   nir_def *z = nir_channel(b, coord, is_1d ? 1 : 2);
   nir_def *win_in_bounds =
      nir_iand(b, nir_iand(b, nir_ult(b, x, width), nir_ult(b, y, height)),
               nir_ult(b, z, layers));

   win->active = true;
   win->is_window = nir_ine_imm(b, layer_stride_el, 0);
   win->x = x;
   win->y = y;
   win->z = z;
   win->width = width;
   win->tiles = tiles;
   win->layer_stride_el = layer_stride_el;
   return nir_bcsel(b, win->is_window, win_in_bounds, tex_in_bounds);
}

static nir_def *
memory_image_texel_address(nir_builder *b, nir_intrinsic_instr *intr,
                           nir_def *pbe, nir_def *pbe_words, nir_def *sample,
                           enum glsl_sampler_dim dim, bool array,
                           enum pipe_format format, nir_def *pbe_ch,
                           enum gl_access_qualifier access,
                           const struct memory_image_window_info *win)
{
   if (!win->active) {
      return nir_bindless_image_texel_address(
         b, 64, pbe, intr->src[1].ssa, sample, .image_dim = dim,
         .image_array = array, .format = format, .access = access);
   }

   nir_push_if(b, win->is_window);
   nir_def *index = emit_store_window_index(
      b, win->x, win->y, win->z, win->width, win->tiles, win->layer_stride_el);
   /* The linear window PBE keeps its address >> 4 in the low 40 bits of its
    * second 64-bit word (agx_pbe_agx3_2d_pack()). */
   nir_def *pbe_word1 = nir_pack_64_2x32_split(
      b, nir_channel(b, pbe_words, 2), nir_channel(b, pbe_words, 3));
   nir_def *base = nir_ishl_imm(
      b, nir_iand_imm(b, pbe_word1, UINT64_C(0xffffffffff)), 4);
   nir_def *bsz = format == PIPE_FORMAT_NONE
                     ? memory_image_blocksize_from_channels(b, pbe_ch)
                     : nir_imm_int(b, util_format_get_blocksize(format));
   nir_def *win_addr =
      nir_iadd(b, base, nir_imul(b, nir_u2u64(b, index), nir_u2u64(b, bsz)));
   nir_push_else(b, NULL);
   nir_def *tex_addr = nir_bindless_image_texel_address(
      b, 64, pbe, intr->src[1].ssa, sample, .image_dim = dim,
      .image_array = array, .format = format, .access = access);
   nir_pop_if(b, NULL);
   return nir_if_phi(b, win_addr, tex_addr);
}

static void
load_2d_image_as_array(nir_builder *b, nir_intrinsic_instr *intr);

static void
lower_image_load_from_memory(nir_builder *b, nir_intrinsic_instr *intr,
                             enum pipe_format format,
                             const struct lower_descriptors_ctx *ctx)
{
   const struct hk_storage_image_descriptor_layout native =
      hk_storage_image_descriptor_layout(ctx->descriptor_generation);
   const enum glsl_sampler_dim dim = nir_intrinsic_image_dim(intr);
   const bool array = nir_intrinsic_image_array(intr);
   const unsigned coord_comps = nir_image_intrinsic_coord_components(intr);
   nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
   nir_variable *var = nir_intrinsic_get_var(intr, 0);
   const enum gl_access_qualifier access =
      nir_intrinsic_access(intr) | (var ? var->data.access : 0);
   const nir_alu_type base_type =
      nir_alu_type_get_base_type(nir_intrinsic_dest_type(intr));
   const unsigned dest_bit_size = intr->def.bit_size;
   const unsigned num_components = intr->def.num_components;

   nir_def *pbe = load_image_handle(b, ctx, intr->src[0], native.pbe);
   nir_def *texture = load_image_handle(b, ctx, intr->src[0], native.texture);
   nir_def *coord = nir_trim_vector(b, intr->src[1].ssa, coord_comps);
   nir_def *sample =
      dim == GLSL_SAMPLER_DIM_MS ? intr->src[2].ssa : nir_imm_int(b, 0);

   if (format == PIPE_FORMAT_NONE) {
      nir_def *desc = nir_load_from_texture_handle_agx(b, pbe);
      nir_def *words = nir_load_global_constant(b, 4, 32, desc, .align_mul = 4);
      nir_def *pbe_ch = NULL;
      nir_def *use_mem = agx3_pbe_formatless_supported(
         b, nir_channel(b, words, 0), nir_channel(b, words, 1),
         nir_channel(b, words, 3), ctx->descriptor_generation, base_type,
         &pbe_ch);

      nir_push_if(b, use_mem);
      struct memory_image_window_info win;
      nir_def *in_bounds = memory_image_in_bounds(
         b, deref, texture, coord, dim, array, coord_comps, ctx, &win);
      /* Robust out-of-bounds loads return (0, 0, 0, 1) for formats without an
       * alpha channel and (0, 0, 0, 0) for RGBA formats. */
      nir_def *zero_s = nir_imm_intN_t(b, 0, dest_bit_size);
      nir_def *one_s = base_type == nir_type_float
                          ? nir_imm_floatN_t(b, 1.0, dest_bit_size)
                          : nir_imm_intN_t(b, 1, dest_bit_size);
      nir_def *has_alpha = nir_ior(
         b, nir_ieq_imm(b, pbe_ch, AGX_CHANNELS_R16G16B16A16),
         nir_ieq_imm(b, pbe_ch, AGX_CHANNELS_R32G32B32A32));
      nir_def *oob_chans[4] = {
         zero_s, zero_s, zero_s, nir_bcsel(b, has_alpha, zero_s, one_s),
      };
      nir_def *oob = nir_vec(b, oob_chans, num_components);

      nir_push_if(b, in_bounds);
      nir_def *address = memory_image_texel_address(
         b, intr, pbe, words, sample, dim, array, PIPE_FORMAT_NONE, pbe_ch,
         access, &win);
      b->shader->info.use_lowered_image_to_global = true;

      const enum gl_access_qualifier gaccess =
         access & (ACCESS_COHERENT | ACCESS_VOLATILE);
      nir_def *mem_val;
      nir_push_if(b, nir_ieq_imm(b, pbe_ch, AGX_CHANNELS_R16));
      nir_def *v_r16 = convert_and_pad_memory_texel(
         b, nir_load_global(b, 1, 16, address, .align_mul = 2, .access = gaccess),
         1, dest_bit_size, num_components, base_type);
      nir_push_else(b, NULL);
      nir_push_if(b, nir_ieq_imm(b, pbe_ch, AGX_CHANNELS_R16G16));
      nir_def *v_rg16 = convert_and_pad_memory_texel(
         b, nir_load_global(b, 2, 16, address, .align_mul = 4, .access = gaccess),
         2, dest_bit_size, num_components, base_type);
      nir_push_else(b, NULL);
      nir_push_if(b, nir_ieq_imm(b, pbe_ch, AGX_CHANNELS_R16G16B16A16));
      nir_def *v_rgba16 = convert_and_pad_memory_texel(
         b, nir_load_global(b, 4, 16, address, .align_mul = 8, .access = gaccess),
         4, dest_bit_size, num_components, base_type);
      nir_push_else(b, NULL);
      nir_push_if(b, nir_ieq_imm(b, pbe_ch, AGX_CHANNELS_R32));
      nir_def *v_r32 = convert_and_pad_memory_texel(
         b, nir_load_global(b, 1, 32, address, .align_mul = 4, .access = gaccess),
         1, dest_bit_size, num_components, base_type);
      nir_push_else(b, NULL);
      nir_push_if(b, nir_ieq_imm(b, pbe_ch, AGX_CHANNELS_R32G32));
      nir_def *v_rg32 = convert_and_pad_memory_texel(
         b, nir_load_global(b, 2, 32, address, .align_mul = 8, .access = gaccess),
         2, dest_bit_size, num_components, base_type);
      nir_push_else(b, NULL);
      nir_def *v_rgba32 = convert_and_pad_memory_texel(
         b, nir_load_global(b, 4, 32, address, .align_mul = 16, .access = gaccess),
         4, dest_bit_size, num_components, base_type);
      nir_pop_if(b, NULL);
      mem_val = nir_if_phi(b, v_rg32, v_rgba32);
      nir_pop_if(b, NULL);
      mem_val = nir_if_phi(b, v_r32, mem_val);
      nir_pop_if(b, NULL);
      mem_val = nir_if_phi(b, v_rgba16, mem_val);
      nir_pop_if(b, NULL);
      mem_val = nir_if_phi(b, v_rg16, mem_val);
      nir_pop_if(b, NULL);
      mem_val = nir_if_phi(b, v_r16, mem_val);

      nir_pop_if(b, NULL);
      nir_def *mem_res = nir_if_phi(b, mem_val, oob);

      nir_push_else(b, NULL);
      nir_intrinsic_instr *fallback =
         nir_instr_as_intrinsic(nir_instr_clone(b->shader, &intr->instr));
      nir_builder_instr_insert(b, &fallback->instr);
      if (ctx->descriptor_generation == AGX_DESCRIPTOR_GENERATION_9)
         load_2d_image_as_array(b, fallback);
      nir_rewrite_image_intrinsic(fallback, texture,
                                  nir_image_intrinsic_type_bindless);
      nir_pop_if(b, NULL);

      nir_def_replace(&intr->def, nir_if_phi(b, mem_res, &fallback->def));
      return;
   }

   const unsigned channels = util_format_get_nr_components(format);
   const unsigned mem_bit_size =
      util_format_get_component_bits(format, UTIL_FORMAT_COLORSPACE_RGB, 0);

   /* Out-of-bounds texels read as zero for present channels (and missing
    * channels pad to 0, 0, 1 below), as robust image loads do. */
   struct memory_image_window_info win;
   nir_def *in_bounds = memory_image_in_bounds(
      b, deref, texture, coord, dim, array, coord_comps, ctx, &win);
   if (dim == GLSL_SAMPLER_DIM_MS) {
      nir_def *samples = nir_bindless_image_samples(b, 32, texture,
                                                    .image_dim = dim,
                                                    .image_array = array);
      in_bounds = nir_iand(b, in_bounds, nir_ult(b, intr->src[2].ssa, samples));
   }
   nir_def *pbe_words = NULL;
   if (ctx->descriptor_generation == AGX_DESCRIPTOR_GENERATION_9 ||
       ctx->descriptor_generation == AGX_DESCRIPTOR_GENERATION_10) {
      nir_def *desc = nir_load_from_texture_handle_agx(b, pbe);
      pbe_words = nir_load_global_constant(b, 4, 32, desc, .align_mul = 4);
      in_bounds = nir_iand(
         b, in_bounds,
         agx3_pbe_words_blocksize_valid(
            b, nir_channel(b, pbe_words, 0), nir_channel(b, pbe_words, 1),
            nir_channel(b, pbe_words, 3), ctx->descriptor_generation,
            util_format_get_blocksize(format)));
   }
   if (dest_bit_size == 64) {
      assert(channels == 1);
      nir_def *zero = nir_imm_zero(b, num_components, 64);

      nir_push_if(b, in_bounds);
      nir_def *address = memory_image_texel_address(
         b, intr, pbe, pbe_words, sample, dim, array, format, NULL, access,
         &win);
      nir_def *val = nir_load_global(b, 1, 64, address, .align_mul = 8,
                                     .access = access & (ACCESS_COHERENT |
                                                         ACCESS_VOLATILE));
      b->shader->info.use_lowered_image_to_global = true;
      nir_def *loaded;
      if (num_components == 1) {
         loaded = val;
      } else {
         nir_def *chans[4] = {
            val,
            nir_imm_int64(b, 0),
            nir_imm_int64(b, 0),
            nir_imm_int64(b, 1),
         };
         loaded = nir_vec(b, chans, num_components);
      }
      nir_pop_if(b, NULL);

      nir_def_replace(&intr->def, nir_if_phi(b, loaded, zero));
      return;
   }

   nir_def *zero = nir_imm_zero(b, channels, mem_bit_size);

   nir_push_if(b, in_bounds);
   nir_def *address = memory_image_texel_address(
      b, intr, pbe, pbe_words, sample, dim, array, format, NULL, access, &win);
   nir_def *texel = nir_load_global(b, channels, mem_bit_size, address,
                                    .align_mul = util_format_get_blocksize(format),
                                    .access = access & (ACCESS_COHERENT |
                                                        ACCESS_VOLATILE));
   b->shader->info.use_lowered_image_to_global = true;
   nir_pop_if(b, NULL);
   texel = nir_if_phi(b, texel, zero);

   nir_def_replace(&intr->def,
                   convert_and_pad_memory_texel(b, texel, channels,
                                                dest_bit_size, num_components,
                                                base_type));
}

static void
lower_image_store_to_memory(nir_builder *b, nir_intrinsic_instr *intr,
                            enum pipe_format format,
                            const struct lower_descriptors_ctx *ctx)
{
   const struct hk_storage_image_descriptor_layout native =
      hk_storage_image_descriptor_layout(ctx->descriptor_generation);
   const enum glsl_sampler_dim dim = nir_intrinsic_image_dim(intr);
   const bool array = nir_intrinsic_image_array(intr);
   const unsigned coord_comps = nir_image_intrinsic_coord_components(intr);
   nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
   nir_variable *var = nir_intrinsic_get_var(intr, 0);
   const enum gl_access_qualifier access =
      nir_intrinsic_access(intr) | (var ? var->data.access : 0);
   const nir_alu_type base_type =
      nir_alu_type_get_base_type(nir_intrinsic_src_type(intr));

   nir_def *pbe = load_image_handle(b, ctx, intr->src[0], native.pbe);
   nir_def *texture = load_image_handle(b, ctx, intr->src[0], native.texture);
   nir_def *coord = nir_trim_vector(b, intr->src[1].ssa, coord_comps);
   nir_def *sample =
      dim == GLSL_SAMPLER_DIM_MS ? intr->src[2].ssa : nir_imm_int(b, 0);

   if (format == PIPE_FORMAT_NONE) {
      nir_def *desc = nir_load_from_texture_handle_agx(b, pbe);
      nir_def *words = nir_load_global_constant(b, 4, 32, desc, .align_mul = 4);
      nir_def *pbe_ch = NULL;
      nir_def *use_mem = agx3_pbe_formatless_supported(
         b, nir_channel(b, words, 0), nir_channel(b, words, 1),
         nir_channel(b, words, 3), ctx->descriptor_generation, base_type,
         &pbe_ch);

      nir_push_if(b, use_mem);
      struct memory_image_window_info win;
      nir_def *in_bounds = memory_image_in_bounds(
         b, deref, texture, coord, dim, array, coord_comps, ctx, &win);
      nir_push_if(b, in_bounds);
      nir_def *address = memory_image_texel_address(
         b, intr, pbe, words, sample, dim, array, PIPE_FORMAT_NONE, pbe_ch,
         access, &win);
      b->shader->info.use_lowered_image_to_global = true;

      const enum gl_access_qualifier gaccess =
         access & (ACCESS_COHERENT | ACCESS_VOLATILE | ACCESS_INCLUDE_HELPERS);
      nir_def *src_val = intr->src[3].ssa;

      nir_push_if(b, nir_ieq_imm(b, pbe_ch, AGX_CHANNELS_R16));
      nir_store_global(b, convert_memory_store_val(b, src_val, 1, 16, base_type),
                       address, .align_mul = 2, .write_mask = 0x1,
                       .access = gaccess);
      nir_push_else(b, NULL);
      nir_push_if(b, nir_ieq_imm(b, pbe_ch, AGX_CHANNELS_R16G16));
      nir_store_global(b, convert_memory_store_val(b, src_val, 2, 16, base_type),
                       address, .align_mul = 4, .write_mask = 0x3,
                       .access = gaccess);
      nir_push_else(b, NULL);
      nir_push_if(b, nir_ieq_imm(b, pbe_ch, AGX_CHANNELS_R16G16B16A16));
      nir_store_global(b, convert_memory_store_val(b, src_val, 4, 16, base_type),
                       address, .align_mul = 8, .write_mask = 0xf,
                       .access = gaccess);
      nir_push_else(b, NULL);
      nir_push_if(b, nir_ieq_imm(b, pbe_ch, AGX_CHANNELS_R32));
      nir_store_global(b, convert_memory_store_val(b, src_val, 1, 32, base_type),
                       address, .align_mul = 4, .write_mask = 0x1,
                       .access = gaccess);
      nir_push_else(b, NULL);
      nir_push_if(b, nir_ieq_imm(b, pbe_ch, AGX_CHANNELS_R32G32));
      nir_store_global(b, convert_memory_store_val(b, src_val, 2, 32, base_type),
                       address, .align_mul = 8, .write_mask = 0x3,
                       .access = gaccess);
      nir_push_else(b, NULL);
      nir_store_global(b, convert_memory_store_val(b, src_val, 4, 32, base_type),
                       address, .align_mul = 16, .write_mask = 0xf,
                       .access = gaccess);
      nir_pop_if(b, NULL);
      nir_pop_if(b, NULL);
      nir_pop_if(b, NULL);
      nir_pop_if(b, NULL);
      nir_pop_if(b, NULL);
      nir_pop_if(b, NULL);

      /* Later texture-path reads or cross-die atomics/loads must see the
       * coherent store. */
      if (!(access & ACCESS_NON_READABLE))
         nir_fence_mem_to_tex_agx(b);

      nir_push_else(b, NULL);
      nir_intrinsic_instr *fallback =
         nir_instr_as_intrinsic(nir_instr_clone(b->shader, &intr->instr));
      nir_builder_instr_insert(b, &fallback->instr);
      if (ctx->m5_store_window && win.active) {
         lower_store_window_emit(b, fallback, pbe, NULL, deref, ctx, false,
                                 false, false, false,
                                 dim == GLSL_SAMPLER_DIM_1D,
                                 HK_STORE_WINDOW_MASK);
      } else {
         nir_rewrite_image_intrinsic(fallback, pbe,
                                     nir_image_intrinsic_type_bindless);
      }
      nir_pop_if(b, NULL);

      nir_instr_remove(&intr->instr);
      return;
   }

   const unsigned channels = util_format_get_nr_components(format);
   const unsigned mem_bit_size =
      util_format_get_component_bits(format, UTIL_FORMAT_COLORSPACE_RGB, 0);

   /* Out-of-bounds stores are dropped, as robust image stores are. */
   struct memory_image_window_info win;
   nir_def *in_bounds = memory_image_in_bounds(
      b, deref, texture, coord, dim, array, coord_comps, ctx, &win);
   if (dim == GLSL_SAMPLER_DIM_MS) {
      nir_def *samples = nir_bindless_image_samples(b, 32, texture,
                                                    .image_dim = dim,
                                                    .image_array = array);
      in_bounds = nir_iand(b, in_bounds, nir_ult(b, intr->src[2].ssa, samples));
   }
   nir_def *pbe_words = NULL;
   if (ctx->descriptor_generation == AGX_DESCRIPTOR_GENERATION_9 ||
       ctx->descriptor_generation == AGX_DESCRIPTOR_GENERATION_10) {
      nir_def *desc = nir_load_from_texture_handle_agx(b, pbe);
      pbe_words = nir_load_global_constant(b, 4, 32, desc, .align_mul = 4);
      in_bounds = nir_iand(
         b, in_bounds,
         agx3_pbe_words_blocksize_valid(
            b, nir_channel(b, pbe_words, 0), nir_channel(b, pbe_words, 1),
            nir_channel(b, pbe_words, 3), ctx->descriptor_generation,
            util_format_get_blocksize(format)));
   }
   nir_push_if(b, in_bounds);
   nir_def *address = memory_image_texel_address(
      b, intr, pbe, pbe_words, sample, dim, array, format, NULL, access, &win);
   nir_def *val = convert_memory_store_val(b, intr->src[3].ssa, channels,
                                           mem_bit_size, base_type);
   nir_store_global(b, val, address,
                    .align_mul = util_format_get_blocksize(format),
                    .write_mask = BITFIELD_MASK(channels),
                    .access = access & (ACCESS_COHERENT | ACCESS_VOLATILE |
                                        ACCESS_INCLUDE_HELPERS));
   b->shader->info.use_lowered_image_to_global = true;
   nir_pop_if(b, NULL);

   /* Later texture-path reads of the image in this invocation must see the
    * store, as after an image atomic. */
   if (!(access & ACCESS_NON_READABLE))
      nir_fence_mem_to_tex_agx(b);

   nir_instr_remove(&intr->instr);
}

/* Interleave two 8-bit in-tile coordinates (x, y in [0..255]) into a 16-bit
 * Morton offset in 3 parallel SWAR stages. Every AGX tile fits inside a 16 KiB
 * page (tile_w, tile_h <= 128), so both offsets fit in 7 bits. */
static nir_def *
morton_within_tile_8(nir_builder *b, nir_def *offs_x, nir_def *offs_y)
{
   nir_def *xy = nir_ior(b, offs_x, nir_ishl_imm(b, offs_y, 16));
   xy = nir_iand_imm(b, nir_ior(b, xy, nir_ishl_imm(b, xy, 4)), 0x0f0f0f0f);
   xy = nir_iand_imm(b, nir_ior(b, xy, nir_ishl_imm(b, xy, 2)), 0x33333333);
   xy = nir_iand_imm(b, nir_ior(b, xy, nir_ishl_imm(b, xy, 1)), 0x55555555);
   return nir_iand_imm(b, nir_ior(b, xy, nir_ushr_imm(b, xy, 15)), 0xffff);
}

/*
 * M5 parts without native layer operands (G17G, G17D; !agx_chip_m5_layer_operand)
 * store to a layer of an array as a 3D store,
 * which addresses at most HK_M5_STORE_MAX_SLICES slices. When a storage
 * view's level needs more, its PBE is a linear window over that level of
 * every layer of the view, and the descriptor's store window record says so
 * (hk_native_descriptor.h). Layered stores check the record's layer count
 * and atomics its layer stride: at zero (every other descriptor, and the null
 * descriptor) they take the native path; otherwise they store through the
 * window at the texel's element index, or update the texel in memory. The
 * index is the tiled address arithmetic of image atomics
 * (libagx_twiddle_coordinates_gen9) plus the layer times the layer stride.
 * Texels outside the view are dropped, as the native store drops them.
 *
 * A one-layer view of a compressed image has a 2D PBE instead, which its
 * record marks (HK_M5_STORE_2D): layered stores store to it at (x, y), with
 * the same bounds check, so layers other than 0 are dropped. Its record's
 * word 0 is zero, so atomics keep the native op.
 *
 * Block stores (image_store_block_agx) are not windowed: on M5 nothing emits
 * them for an application storage view (meta copies take the tiled or
 * graphics paths), and a window PBE would take them as linear.
 */
static void
emit_store_window_2d_store(nir_builder *b, nir_intrinsic_instr *intr,
                           nir_def *pbe, nir_def *x, nir_def *y, nir_def *z,
                           bool post_desc)
{
   /* A HK_M5_STORE_2D view always has layers == 1 and a native Gen10 2D PBE
    * which hardware-bounds-checks 32-bit (x, y) coordinates. Only the layer
    * coordinate needs a software z == 0 guard. */
   nir_push_if(b, nir_ieq_imm(b, z, 0));
   {
      nir_def *window_coord =
         nir_vec4(b, x, y, nir_imm_int(b, 0), nir_imm_int(b, 0));
      nir_intrinsic_instr *store =
         nir_instr_as_intrinsic(nir_instr_clone(b->shader, &intr->instr));
      nir_builder_instr_insert(b, &store->instr);
      if (!post_desc)
         nir_rewrite_image_intrinsic(store, pbe,
                                     nir_image_intrinsic_type_bindless);
      nir_src_rewrite(&store->src[1], window_coord);
      nir_intrinsic_set_image_dim(store, GLSL_SAMPLER_DIM_2D);
      nir_intrinsic_set_image_array(store, false);
   }
   nir_pop_if(b, NULL);
}

static nir_def *
emit_store_window_morton_index(nir_builder *b, nir_def *x, nir_def *y,
                               nir_def *z, nir_def *width, nir_def *tiles,
                               nir_def *layer_stride_el)
{
   nir_def *tile_w =
      nir_ishl(b, nir_imm_int(b, 1), nir_iand_imm(b, tiles, 0xf));
   nir_def *tile_h =
      nir_ishl(b, nir_imm_int(b, 1), nir_ubitfield_extract_imm(b, tiles, 4, 4));
   nir_def *mask_w = nir_iadd_imm(b, tile_w, -1);
   nir_def *mask_h = nir_iadd_imm(b, tile_h, -1);
   nir_def *aligned_width =
      nir_iand(b, nir_iadd(b, width, mask_w), nir_inot(b, mask_w));
   nir_def *within =
      morton_within_tile_8(b, nir_iand(b, x, mask_w), nir_iand(b, y, mask_h));
   nir_def *index = nir_iadd(
      b, nir_imul(b, nir_iand(b, y, nir_inot(b, mask_h)), aligned_width),
      nir_iadd(b, nir_imul(b, nir_iand(b, x, nir_inot(b, mask_w)), tile_h),
               within));
   return nir_iadd(b, index, nir_imul(b, z, layer_stride_el));
}

static nir_def *
emit_store_window_index(nir_builder *b, nir_def *x, nir_def *y, nir_def *z,
                        nir_def *width, nir_def *tiles,
                        nir_def *layer_stride_el)
{
   nir_def *morton = emit_store_window_morton_index(b, x, y, z, width, tiles,
                                                    layer_stride_el);
   nir_def *row_stride_el = nir_iand_imm(b, tiles, HK_M5_STORE_LINEAR - 1);
   nir_def *linear = nir_iadd(
      b, nir_iadd(b, nir_imul(b, y, row_stride_el), x),
      nir_imul(b, z, layer_stride_el));
   return nir_bcsel(b, nir_test_mask(b, tiles, HK_M5_STORE_LINEAR), linear,
                    morton);
}

static void
lower_store_window_emit(nir_builder *b, nir_intrinsic_instr *intr,
                           nir_def *pbe, nir_def *pbe_addr,
                           nir_deref_instr *deref,
                           const struct lower_descriptors_ctx *ctx,
                           bool post_desc, bool atomic_rmw, bool atomic_load64,
                           bool atomic_store64, bool is_1d, uint8_t active_mask)
{
   const bool atomic = atomic_rmw || atomic_load64 || atomic_store64;
   const bool has_result = atomic_rmw || atomic_load64;
   const struct hk_storage_image_descriptor_layout native =
      hk_storage_image_descriptor_layout(AGX_DESCRIPTOR_GENERATION_10);

   nir_def *coord = intr->src[1].ssa;
   nir_def *x = nir_channel(b, coord, 0);
   nir_def *y = is_1d ? nir_imm_int(b, 0) : nir_channel(b, coord, 1);
   nir_def *z = nir_channel(b, coord, is_1d ? 1 : 2);

   if (!atomic && !(active_mask & HK_STORE_WINDOW_TILED)) {
      /* 2D-only mode: no tiled linear store windows exist on the device, only
       * one-layer compressed 2D PBE views (HK_M5_STORE_2D). A single scalar
       * load of word 3 (layers) selects the 2D redirect with zero Morton
       * arithmetic. */
      assert(post_desc && pbe_addr);
      nir_def *layers = nir_load_global_constant(
         b, 1, 32,
         nir_iadd_imm(b, pbe_addr,
                      HK_M5_STORE_WINDOW_OFFSET + 12 - native.pbe),
         .align_mul = 4);
      nir_push_if(b, nir_ine_imm(b, layers, 0));
      {
         emit_store_window_2d_store(b, intr, pbe, x, y, z, true);
      }
      nir_push_else(b, NULL);
      {
         nir_intrinsic_instr *native_op =
            nir_instr_as_intrinsic(nir_instr_clone(b->shader, &intr->instr));
         nir_builder_instr_insert(b, &native_op->instr);
      }
      nir_pop_if(b, NULL);
      nir_instr_remove(&intr->instr);
      return;
   }

   nir_def *window =
      post_desc
         ? nir_load_global_constant(
              b, 4, 32,
              nir_iadd_imm(b, pbe_addr,
                           HK_M5_STORE_WINDOW_OFFSET - native.pbe),
              .align_mul = 4)
         : load_resource_deref_desc(b, 4, 32, deref, HK_M5_STORE_WINDOW_OFFSET,
                                    ctx);

   nir_def *layer_stride_el = nir_channel(b, window, 0);
   nir_def *layers = nir_channel(b, window, 3);
   nir_def *window_result = NULL;
   nir_push_if(b, nir_ine_imm(b, atomic ? layer_stride_el : layers, 0));
   {
      nir_def *tiles = nir_channel(b, window, 1);
      nir_def *size = nir_channel(b, window, 2);
      nir_def *width = nir_iand_imm(b, size, 0xffff);
      nir_def *height = nir_ushr_imm(b, size, 16);

      if (!atomic) {
         /* Branch on HK_M5_STORE_2D before Morton twiddling so one-layer
          * compressed 2D_ARRAY views never pay for tiled-window address math
          * even when tiled windows also exist on the device. */
         nir_push_if(b, nir_test_mask(b, tiles, HK_M5_STORE_2D));
         {
            emit_store_window_2d_store(b, intr, pbe, x, y, z, post_desc);
         }
         nir_push_else(b, NULL);
         {
            nir_def *in_bounds = nir_iand(
               b, nir_iand(b, nir_ult(b, x, width), nir_ult(b, y, height)),
               nir_ult(b, z, layers));
            nir_push_if(b, in_bounds);
            {
               nir_def *index = emit_store_window_index(
                  b, x, y, z, width, tiles, layer_stride_el);
               nir_def *window_coord = nir_vec4(
                  b, nir_iand_imm(b, index, HK_M5_STORE_WINDOW_WIDTH - 1),
                  nir_ushr_imm(b, index,
                               util_logbase2(HK_M5_STORE_WINDOW_WIDTH)),
                  nir_imm_int(b, 0), nir_imm_int(b, 0));
               nir_intrinsic_instr *store = nir_instr_as_intrinsic(
                  nir_instr_clone(b->shader, &intr->instr));
               nir_builder_instr_insert(b, &store->instr);
               if (!post_desc)
                  nir_rewrite_image_intrinsic(
                     store, pbe, nir_image_intrinsic_type_bindless);
               nir_src_rewrite(&store->src[1], window_coord);
               nir_intrinsic_set_image_dim(store, GLSL_SAMPLER_DIM_2D);
               nir_intrinsic_set_image_array(store, false);
            }
            nir_pop_if(b, NULL);
         }
         nir_pop_if(b, NULL);
      } else {
         nir_def *in_bounds = nir_iand(
            b, nir_iand(b, nir_ult(b, x, width), nir_ult(b, y, height)),
            nir_ult(b, z, layers));
         /* Window atomics bypass bindless image atomic lowering. Check the
          * linear PBE against the byte stride used for the global address.
          */
         const unsigned blocksize_B =
            atomic_rmw ? intr->def.bit_size / 8 : 8;
         nir_def *desc =
            post_desc
               ? nir_load_global_constant(b, 4, 32, pbe_addr, .align_mul = 4)
               : load_resource_deref_desc(b, 4, 32, deref, native.pbe, ctx);
         nir_def *valid = agx3_pbe_words_blocksize_valid(
            b, nir_channel(b, desc, 0), nir_channel(b, desc, 1),
            nir_channel(b, desc, 3), AGX_DESCRIPTOR_GENERATION_10, blocksize_B);
         in_bounds = nir_iand(b, in_bounds, valid);
         nir_def *zero =
            has_result ? nir_imm_zero(b, intr->def.num_components,
                                      intr->def.bit_size)
                       : NULL;

         nir_push_if(b, in_bounds);
         nir_def *index = emit_store_window_index(
            b, x, y, z, width, tiles, layer_stride_el);
         /* The linear PBE keeps its address >> 4 in the low 40 bits of its
          * second 64-bit word (agx_pbe_agx3_2d_pack()). */
         nir_def *pbe_word1 = nir_pack_64_2x32_split(
            b, nir_channel(b, desc, 2), nir_channel(b, desc, 3));
         nir_def *base = nir_ishl_imm(
            b, nir_iand_imm(b, pbe_word1, UINT64_C(0xffffffffff)), 4);
         nir_def *address = nir_iadd(
            b, base, nir_imul_imm(b, nir_u2u64(b, index), blocksize_B));
         const enum gl_access_qualifier access = nir_intrinsic_access(intr);
         nir_def *in_window = NULL;
         if (atomic_load64) {
            nir_def *val = nir_load_global(b, 1, 64, address, .align_mul = 8,
                                           .access = access);
            if (intr->def.num_components == 1) {
               in_window = val;
            } else {
               nir_def *chans[4] = {
                  val,
                  nir_imm_int64(b, 0),
                  nir_imm_int64(b, 0),
                  nir_imm_int64(b, 1),
               };
               in_window = nir_vec(b, chans, intr->def.num_components);
            }
            b->shader->info.use_lowered_image_to_global = true;
         } else if (atomic_store64) {
            nir_store_global(b, nir_channel(b, intr->src[3].ssa, 0), address,
                             .align_mul = 8, .access = access);
            b->shader->info.use_lowered_image_to_global = true;
            if (!(access & ACCESS_NON_READABLE))
               nir_fence_mem_to_tex_agx(b);
         } else {
            const unsigned bit_size = intr->def.bit_size;
            const nir_atomic_op op = nir_intrinsic_atomic_op(intr);
            if (intr->intrinsic == nir_intrinsic_image_deref_atomic_swap ||
                intr->intrinsic == nir_intrinsic_bindless_image_atomic_swap) {
               in_window = nir_global_atomic_swap(
                  b, bit_size, address, intr->src[3].ssa, intr->src[4].ssa,
                  .atomic_op = op, .access = access);
            } else {
               in_window = nir_global_atomic(b, bit_size, address,
                                             intr->src[3].ssa, .atomic_op = op,
                                             .access = access);
            }
            b->shader->info.use_lowered_image_to_global = true;
            /* Later texture-path reads of the image in this invocation must see
             * the update, as after a native image atomic (fence_image()). */
            if (!(access & ACCESS_NON_READABLE))
               nir_fence_mem_to_tex_agx(b);
         }
         nir_pop_if(b, NULL);
         if (has_result)
            window_result = nir_if_phi(b, in_window, zero);
      }
   }
   nir_push_else(b, NULL);
   nir_intrinsic_instr *native_op =
      nir_instr_as_intrinsic(nir_instr_clone(b->shader, &intr->instr));
   nir_builder_instr_insert(b, &native_op->instr);
   if (!post_desc)
      nir_rewrite_image_intrinsic(native_op, pbe,
                                  nir_image_intrinsic_type_bindless);
   nir_pop_if(b, NULL);

   if (has_result) {
      nir_def_replace(&intr->def,
                      nir_if_phi(b, window_result, &native_op->def));
   } else {
      nir_instr_remove(&intr->instr);
   }
}

static bool
lower_m5_store_window(nir_builder *b, nir_intrinsic_instr *intr,
                      const struct lower_descriptors_ctx *ctx)
{
   if (!ctx->m5_store_window)
      return false;

   const bool atomic_rmw = intr->intrinsic == nir_intrinsic_image_deref_atomic ||
                           intr->intrinsic == nir_intrinsic_image_deref_atomic_swap;
   const bool atomic_load64 =
      intr->intrinsic == nir_intrinsic_image_deref_load &&
      (nir_intrinsic_access(intr) & ACCESS_ATOMIC) &&
      intr->def.bit_size == 64;
   const bool atomic_store64 =
      intr->intrinsic == nir_intrinsic_image_deref_store &&
      (nir_intrinsic_access(intr) & ACCESS_ATOMIC) &&
      nir_src_bit_size(intr->src[3]) == 64;
   const bool atomic = atomic_rmw || atomic_load64 || atomic_store64;
   if (intr->intrinsic != nir_intrinsic_image_deref_store && !atomic)
      return false;

   const enum glsl_sampler_dim dim = nir_intrinsic_image_dim(intr);
   const bool is_1d = dim == GLSL_SAMPLER_DIM_1D;
   if (dim != GLSL_SAMPLER_DIM_CUBE &&
       !(nir_intrinsic_image_array(intr) &&
         (is_1d || dim == GLSL_SAMPLER_DIM_2D)))
      return false;

   uint32_t set, binding;
   nir_def *unused_index;
   nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
   get_resource_deref_binding(b, deref, &set, &binding, &unused_index);
   if (get_binding_layout(set, binding, ctx)->stride <
       HK_M5_STORE_WINDOW_OFFSET + HK_M5_STORE_WINDOW_SIZE)
      return false;

   const struct hk_storage_image_descriptor_layout native =
      hk_storage_image_descriptor_layout(ctx->descriptor_generation);
   nir_def *pbe = load_image_handle(b, ctx, intr->src[0], native.pbe);
   lower_store_window_emit(b, intr, pbe, NULL, deref, ctx, false,
                              atomic_rmw, atomic_load64, atomic_store64, is_1d,
                              HK_STORE_WINDOW_MASK);
   return true;
}

/* Gen9 reads the coordinates of a load according to the dimension in the
 * descriptor: a 2D load of a 2D array, or the reverse, fetches texel (0, 0).
 * D3D binds either view type to either declaration, so hk_image_view.c
 * describes every 2D storage view as a 2D array and a 2D load reads layer 0. */
static void
load_2d_image_as_array(nir_builder *b, nir_intrinsic_instr *intr)
{
   const enum glsl_sampler_dim dim = nir_intrinsic_image_dim(intr);
   if ((dim != GLSL_SAMPLER_DIM_1D && dim != GLSL_SAMPLER_DIM_2D) ||
       nir_intrinsic_image_array(intr))
      return;

   const unsigned layer = nir_image_intrinsic_coord_components(intr);
   nir_def *coord = intr->src[1].ssa;
   nir_src_rewrite(&intr->src[1],
                   nir_vector_insert_imm(
                      b, coord, nir_imm_zero(b, 1, coord->bit_size), layer));
   nir_intrinsic_set_image_array(intr, true);
}

static bool
lower_image_intrin(nir_builder *b, nir_intrinsic_instr *intr,
                   const struct lower_descriptors_ctx *ctx)
{
   b->cursor = nir_before_instr(&intr->instr);

   enum pipe_format memory_format;
   if (image_access_needs_memory_path(intr, ctx, &memory_format)) {
      if (intr->intrinsic == nir_intrinsic_image_deref_load)
         lower_image_load_from_memory(b, intr, memory_format, ctx);
      else
         lower_image_store_to_memory(b, intr, memory_format, ctx);
      return true;
   }

   if (lower_m5_store_window(b, intr, ctx))
      return true;

   /* Reads and queries use the texture descriptor; writes and atomics PBE. */
   const struct hk_storage_image_descriptor_layout native =
      hk_storage_image_descriptor_layout(ctx->descriptor_generation);
   assert(native.stride);
   /* 64-bit atomic image loads lower to global memory via the PBE descriptor,
    * matching image atomics and atomic stores. */
   const bool atomic_load64 =
      intr->intrinsic == nir_intrinsic_image_deref_load &&
      (nir_intrinsic_access(intr) & ACCESS_ATOMIC) &&
      intr->def.bit_size == 64;
   unsigned offs;
   if (atomic_load64 ||
       (intr->intrinsic != nir_intrinsic_image_deref_load &&
        intr->intrinsic != nir_intrinsic_image_deref_sparse_load &&
        intr->intrinsic != nir_intrinsic_image_deref_size &&
        intr->intrinsic != nir_intrinsic_image_deref_samples)) {

      offs = native.pbe;
   } else {
      offs = native.texture;

      if (ctx->descriptor_generation == AGX_DESCRIPTOR_GENERATION_9 &&
          (intr->intrinsic == nir_intrinsic_image_deref_load ||
           intr->intrinsic == nir_intrinsic_image_deref_sparse_load))
         load_2d_image_as_array(b, intr);
   }

   nir_rewrite_image_intrinsic(intr,
                               load_image_handle(b, ctx, intr->src[0], offs),
                               nir_image_intrinsic_type_bindless);

   return true;
}

static VkQueryPipelineStatisticFlagBits
translate_pipeline_stat_bit(enum pipe_statistics_query_index pipe)
{
   switch (pipe) {
   case PIPE_STAT_QUERY_IA_VERTICES:
      return VK_QUERY_PIPELINE_STATISTIC_INPUT_ASSEMBLY_VERTICES_BIT;
   case PIPE_STAT_QUERY_IA_PRIMITIVES:
      return VK_QUERY_PIPELINE_STATISTIC_INPUT_ASSEMBLY_PRIMITIVES_BIT;
   case PIPE_STAT_QUERY_VS_INVOCATIONS:
      return VK_QUERY_PIPELINE_STATISTIC_VERTEX_SHADER_INVOCATIONS_BIT;
   case PIPE_STAT_QUERY_GS_INVOCATIONS:
      return VK_QUERY_PIPELINE_STATISTIC_GEOMETRY_SHADER_INVOCATIONS_BIT;
   case PIPE_STAT_QUERY_GS_PRIMITIVES:
      return VK_QUERY_PIPELINE_STATISTIC_GEOMETRY_SHADER_PRIMITIVES_BIT;
   case PIPE_STAT_QUERY_C_INVOCATIONS:
      return VK_QUERY_PIPELINE_STATISTIC_CLIPPING_INVOCATIONS_BIT;
   case PIPE_STAT_QUERY_C_PRIMITIVES:
      return VK_QUERY_PIPELINE_STATISTIC_CLIPPING_PRIMITIVES_BIT;
   case PIPE_STAT_QUERY_PS_INVOCATIONS:
      return VK_QUERY_PIPELINE_STATISTIC_FRAGMENT_SHADER_INVOCATIONS_BIT;
   case PIPE_STAT_QUERY_HS_INVOCATIONS:
      return VK_QUERY_PIPELINE_STATISTIC_TESSELLATION_CONTROL_SHADER_PATCHES_BIT;
   case PIPE_STAT_QUERY_DS_INVOCATIONS:
      return VK_QUERY_PIPELINE_STATISTIC_TESSELLATION_EVALUATION_SHADER_INVOCATIONS_BIT;
   case PIPE_STAT_QUERY_CS_INVOCATIONS:
      return VK_QUERY_PIPELINE_STATISTIC_COMPUTE_SHADER_INVOCATIONS_BIT;
   case PIPE_STAT_QUERY_TS_INVOCATIONS:
      return VK_QUERY_PIPELINE_STATISTIC_TASK_SHADER_INVOCATIONS_BIT_EXT;
   case PIPE_STAT_QUERY_MS_INVOCATIONS:
      return VK_QUERY_PIPELINE_STATISTIC_MESH_SHADER_INVOCATIONS_BIT_EXT;
   default:
      UNREACHABLE("invalid statistic");
   }
}

struct lower_uvs_args {
   mesa_shader_stage sw_stage;
   unsigned nr_vbos;
   unsigned uniform_base;
   bool keep_draw_key_sysvals;
};

static bool
lower_uvs_index(nir_builder *b, nir_intrinsic_instr *intrin, void *data)
{
   const struct lower_uvs_args *args = data;

   switch (intrin->intrinsic) {
   case nir_intrinsic_load_uvs_index_agx: {
      gl_varying_slot slot = nir_intrinsic_io_semantics(intrin).location;
      unsigned offset = hk_root_descriptor_offset(draw.uvs_index[slot]);
      b->cursor = nir_instr_remove(&intrin->instr);

      nir_def *val = load_root(b, 1, 8, nir_imm_int(b, offset), 1);
      nir_def_rewrite_uses(&intrin->def, nir_u2u16(b, val));
      return true;
   }

   case nir_intrinsic_load_shader_part_tests_zs_agx:
      if (args->keep_draw_key_sysvals)
         return false;

      return lower_sysval_to_root_table(b, intrin, draw.no_epilog_discard);

   case nir_intrinsic_load_clip_z_coeff:
      return lower_sysval_to_root_table(b, intrin, clip_z_coeff);

   case nir_intrinsic_load_api_sample_mask_agx:
      if (args->keep_draw_key_sysvals)
         return false;

      return lower_sysval_to_root_table(b, intrin, draw.api_sample_mask);

   case nir_intrinsic_load_alpha_to_coverage_agx:
      return lower_sysval_to_root_table(b, intrin, draw.alpha_to_coverage);

   case nir_intrinsic_load_sample_positions_agx:
      return lower_sysval_to_root_table(b, intrin, draw.ppp_multisamplectl);

   case nir_intrinsic_load_sample_positions_hi_agx:
      return lower_sysval_to_root_table(b, intrin, ppp_multisamplectl_hi);

   case nir_intrinsic_load_depth_never_agx:
      return lower_sysval_to_root_table(b, intrin, draw.force_never_in_shader);

   case nir_intrinsic_load_geometry_param_buffer_poly:
      return lower_sysval_to_root_table(b, intrin, draw.geometry_params);

   case nir_intrinsic_load_vs_outputs_poly:
      return lower_sysval_to_root_table(b, intrin, draw.vertex_outputs);

   case nir_intrinsic_load_tess_param_buffer_poly:
      return lower_sysval_to_root_table(b, intrin, draw.tess_params);

   case nir_intrinsic_load_vertex_param_buffer_poly:
      if (args->sw_stage == MESA_SHADER_VERTEX) {
         b->cursor = nir_instr_remove(&intrin->instr);

         unsigned base = args->uniform_base +
                         AGX_ABI_VUNI_VERTEX_PARAMS(args->nr_vbos);
         nir_def *val = nir_load_preamble(b, 1, 64, .base = base);
         nir_def_rewrite_uses(&intrin->def, val);

         return true;
      } else {
         return lower_sysval_to_root_table(b, intrin, draw.vertex_params);
      }

   case nir_intrinsic_load_rasterization_stream:
      return lower_sysval_to_root_table(b, intrin, draw.rasterization_stream);

   case nir_intrinsic_load_vbo_stride_agx:
      return lower_sysval_to_root_table(
         b, intrin, draw.attrib_strides[nir_src_as_uint(intrin->src[0])]);

   case nir_intrinsic_load_is_first_fan_agx: {
      unsigned offset = hk_root_descriptor_offset(draw.provoking);
      b->cursor = nir_instr_remove(&intrin->instr);
      nir_def *val = load_root(b, 1, 16, nir_imm_int(b, offset), 2);
      nir_def_rewrite_uses(&intrin->def, nir_ieq_imm(b, val, 1));
      return true;
   }

   case nir_intrinsic_load_provoking_last: {
      unsigned offset = hk_root_descriptor_offset(draw.provoking);
      b->cursor = nir_instr_remove(&intrin->instr);
      nir_def *val = load_root(b, 1, 16, nir_imm_int(b, offset), 2);
      nir_def_rewrite_uses(&intrin->def, nir_b2b32(b, nir_ieq_imm(b, val, 2)));
      return true;
   }

   case nir_intrinsic_load_base_vertex:
   case nir_intrinsic_load_first_vertex:
   case nir_intrinsic_load_base_instance:
   case nir_intrinsic_load_draw_id: {
      b->cursor = nir_instr_remove(&intrin->instr);

      /* Mesh programs have no vertex uniform ABI; the draw root carries
       * the draw index of each vkCmdDrawMeshTasks* draw. */
      if ((args->sw_stage == MESA_SHADER_MESH ||
           args->sw_stage == MESA_SHADER_TASK) &&
          intrin->intrinsic == nir_intrinsic_load_draw_id) {
         unsigned offset = hk_root_descriptor_offset(mesh_draw_id);
         nir_def *val = load_root(b, 1, 32, nir_imm_int(b, offset), 4);
         nir_def_rewrite_uses(&intrin->def, nir_u2uN(b, val, intrin->def.bit_size));
         return true;
      }

      unsigned base = args->uniform_base +
                      AGX_ABI_VUNI_FIRST_VERTEX(args->nr_vbos);
      unsigned size = 32;

      if (intrin->intrinsic == nir_intrinsic_load_base_instance) {
         base = args->uniform_base +
                AGX_ABI_VUNI_BASE_INSTANCE(args->nr_vbos);
      } else if (intrin->intrinsic == nir_intrinsic_load_draw_id) {
         base = args->uniform_base + AGX_ABI_VUNI_DRAW_ID(args->nr_vbos);
         size = 16;
      }

      nir_def *val = nir_load_preamble(b, 1, size, .base = base);
      nir_def_rewrite_uses(&intrin->def,
                           nir_u2uN(b, val, intrin->def.bit_size));
      return true;
   }

   case nir_intrinsic_load_stat_query_address_poly: {
      b->cursor = nir_instr_remove(&intrin->instr);

      unsigned off1 = hk_root_descriptor_offset(draw.pipeline_stats);
      unsigned off2 = hk_root_descriptor_offset(draw.pipeline_stats_flags);
      static_assert(hk_root_descriptor_offset(draw.pipeline_stats) ==
                       304 + 8 * HK_MAX_SETS,
                    "pipeline-statistics compiler oracle ABI");
      static_assert(hk_root_descriptor_offset(draw.pipeline_stats_flags) ==
                       312 + 8 * HK_MAX_SETS,
                    "pipeline-statistics compiler oracle ABI");

      nir_def *base = load_root(b, 1, 64, nir_imm_int(b, off1), 8);
      /* Keep the VkFlags field at its native 32-bit width. Besides preserving
       * every public statistic bit, G17P has an exact live-source U32 popcount
       * form for the compact report index. A U16 load instead leaves this
       * value live across both the popcount and presence test and requires an
       * unwitnessed cached-half popcount. */
      nir_def *flags = load_root(b, 1, 32, nir_imm_int(b, off2), 4);

      unsigned query = nir_intrinsic_base(intrin);
      VkQueryPipelineStatisticFlagBits bit = translate_pipeline_stat_bit(query);

      /* Prefix sum to find the compacted offset */
      nir_def *idx = nir_bit_count(b, nir_iand_imm(b, flags, bit - 1));
      nir_def *addr = nir_iadd(
         b, base, nir_amul_imm(b, nir_u2u64(b, idx), sizeof(uint64_t)));

      /* The above returns garbage if the query isn't actually enabled, handle
       * that case.
       *
       * TODO: Optimize case where we *know* the query is present?
       */
      nir_def *present = nir_ine_imm(b, nir_iand_imm(b, flags, bit), 0);

      /* Sometimes we insert a GS internally, it should not contribute to GS
       * statistics. This is not strictly needed for Vulkan but vkd3d-proton
       * tests it and we should avoid the surprising behaviour.
       */
      if (query == PIPE_STAT_QUERY_GS_INVOCATIONS ||
          query == PIPE_STAT_QUERY_GS_PRIMITIVES) {

         unsigned api_gs_offset = hk_root_descriptor_offset(draw.api_gs);
         nir_def *api_gs =
            load_root(b, 1, 16, nir_imm_int(b, api_gs_offset), 4);

         present = nir_iand(b, present, nir_ine_imm(b, api_gs, 0));
      }

      addr = nir_bcsel(b, present, addr,
                       nir_imm_int64(b, AGX_SCRATCH_PAGE_ADDRESS));

      nir_def_rewrite_uses(&intrin->def, addr);
      return true;
   }

   case nir_intrinsic_load_line_stipple_buf_agx:
      b->cursor = nir_instr_remove(&intrin->instr);
      nir_def_rewrite_uses(
         &intrin->def,
         load_root(b, 1, 64,
                   nir_imm_int(b, hk_root_descriptor_offset(draw.line_stipple_buf)),
                   8));
      return true;

   case nir_intrinsic_load_line_stipple_params_agx:
      b->cursor = nir_instr_remove(&intrin->instr);
      nir_def_rewrite_uses(
         &intrin->def,
         load_root(b, 1, 32,
                   nir_imm_int(b, hk_root_descriptor_offset(draw.line_stipple_params)),
                   4));
      return true;

   case nir_intrinsic_load_line_stipple_recip_agx:
      b->cursor = nir_instr_remove(&intrin->instr);
      nir_def_rewrite_uses(
         &intrin->def,
         load_root(b, 1, 32,
                   nir_imm_int(b, hk_root_descriptor_offset(draw.line_stipple_recip)),
                   4));
      return true;

   case nir_intrinsic_load_discard_rects_agx:
      b->cursor = nir_instr_remove(&intrin->instr);
      nir_def_rewrite_uses(
         &intrin->def,
         load_root(b, 1, 64,
                   nir_imm_int(b, hk_root_descriptor_offset(draw.discard_rects)),
                   8));
      return true;

   default:
      return false;
   }
}

bool
hk_lower_uvs_index(nir_shader *s, mesa_shader_stage sw_stage, unsigned nr_vbos,
                   unsigned uniform_base)
{
   struct lower_uvs_args args = {
      .sw_stage = sw_stage,
      .nr_vbos = nr_vbos,
      .uniform_base = uniform_base,
   };
   return nir_shader_intrinsics_pass(s, lower_uvs_index,
                                     nir_metadata_control_flow, &args);
}

/* For a local-read fragment program compiled for one draw key: the caller
 * folds load_shader_part_tests_zs_agx with hk_nir_fold_tests_zs() and
 * load_api_sample_mask_agx with hk_nir_fold_api_sample_mask(). */
bool
hk_lower_uvs_index_local_read(nir_shader *s)
{
   struct lower_uvs_args args = {
      .sw_stage = MESA_SHADER_FRAGMENT,
      .keep_draw_key_sysvals = true,
   };
   return nir_shader_intrinsics_pass(s, lower_uvs_index,
                                     nir_metadata_control_flow, &args);
}

static bool
try_lower_intrin(nir_builder *b, nir_intrinsic_instr *intrin,
                 const struct lower_descriptors_ctx *ctx)
{
   switch (intrin->intrinsic) {
   case nir_intrinsic_load_constant:
      return lower_load_constant(b, intrin, ctx);

   case nir_intrinsic_load_vulkan_descriptor:
      return try_lower_load_vulkan_descriptor(b, intrin, ctx);

   case nir_intrinsic_load_workgroup_size:
      UNREACHABLE("Should have been lowered by nir_lower_cs_intrinsics()");

   case nir_intrinsic_load_base_workgroup_id:
      return lower_sysval_to_root_table(b, intrin, cs.base_group);

   case nir_intrinsic_load_push_constant:
      return lower_load_push_constant(b, intrin, ctx);

   case nir_intrinsic_load_view_index:
      return lower_sysval_to_root_table(b, intrin, draw.view_index);

   case nir_intrinsic_load_printf_buffer_address:
      return lower_sysval_to_root_table(b, intrin, printf_buffer_address);

   case nir_intrinsic_image_deref_load:
   case nir_intrinsic_image_deref_sparse_load:
   case nir_intrinsic_image_deref_store:
   case nir_intrinsic_image_deref_atomic:
   case nir_intrinsic_image_deref_atomic_swap:
   case nir_intrinsic_image_deref_size:
   case nir_intrinsic_image_deref_samples:
   case nir_intrinsic_image_deref_store_block_agx:
      return lower_image_intrin(b, intrin, ctx);

   case nir_intrinsic_load_image_descriptor_word_agx: {
      b->cursor = nir_instr_remove(&intrin->instr);
      const struct hk_storage_image_descriptor_layout native =
         hk_storage_image_descriptor_layout(ctx->descriptor_generation);
      nir_def *word = load_resource_deref_desc(
         b, 1, 32, nir_src_as_deref(intrin->src[0]), native.texture, ctx);
      nir_def_rewrite_uses(&intrin->def, word);
      return true;
   }

   case nir_intrinsic_load_texture_descriptor_word_agx: {
      /* First word of the (plane 0) texture descriptor of a sampled image. */
      b->cursor = nir_instr_remove(&intrin->instr);
      const struct hk_sampled_image_descriptor_layout native =
         hk_sampled_image_descriptor_layout(ctx->descriptor_generation);
      nir_def *word = load_resource_deref_desc(
         b, 1, 32, nir_src_as_deref(intrin->src[0]), native.texture, ctx);
      nir_def_rewrite_uses(&intrin->def, word);
      return true;
   }

   case nir_intrinsic_load_num_workgroups: {
      b->cursor = nir_instr_remove(&intrin->instr);

      /* Mesh and task shaders run under the graphics root, whose cs arm
       * overlays the draw arm: read the draw's own grid instead. With a task
       * stage this is the API task grid, which only the task stage reads. */
      if (b->shader->info.stage == MESA_SHADER_MESH ||
          b->shader->info.stage == MESA_SHADER_TASK) {
         unsigned offset = hk_root_descriptor_offset(mesh_grid_addr);
         nir_def *ptr = load_root(b, 1, 64, nir_imm_int(b, offset), 8);
         nir_def_rewrite_uses(&intrin->def, load_speculatable(b, 3, 32, ptr, 4));
         return true;
      }

      unsigned offset = hk_root_descriptor_offset(cs.group_count_addr);
      nir_def *ptr = load_root(b, 1, 64, nir_imm_int(b, offset), 4);
      nir_def *val = load_speculatable(b, 3, 32, ptr, 4);

      nir_def_rewrite_uses(&intrin->def, val);
      return true;
   }

   default:
      return false;
   }
}

static bool
lower_tex(nir_builder *b, nir_tex_instr *tex,
          const struct lower_descriptors_ctx *ctx);

static nir_def *
compute_lod_lambda(nir_builder *b, nir_tex_instr *tex, nir_def *size,
                   bool fragment)
{
   const int coord_idx = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   /* nir_texop_lod coordinates never carry an array layer component. */
   const unsigned comps = tex->coord_components;
   nir_def *c = nir_f2f32(b, nir_trim_vector(b, tex->src[coord_idx].src.ssa,
                                             comps));
   nir_def *dx = fragment ? nir_ddx(b, c) : agx_nir_quad_ddx(b, c);
   nir_def *dy = fragment ? nir_ddy(b, c) : agx_nir_quad_ddy(b, c);

   if (tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE) {
      nir_def *abs_p = nir_fabs(b, c);
      nir_def *abs_x = nir_channel(b, abs_p, 0);
      nir_def *abs_y = nir_channel(b, abs_p, 1);
      nir_def *abs_z = nir_channel(b, abs_p, 2);
      nir_def *cond_z = nir_fge(b, abs_z, nir_fmax(b, abs_x, abs_y));
      nir_def *cond_y = nir_fge(b, abs_y, nir_fmax(b, abs_x, abs_z));
      const unsigned yzx[3] = {1, 2, 0};
      const unsigned xzy[3] = {0, 2, 1};
      nir_def *q = nir_bcsel(b, cond_z, c,
                             nir_bcsel(b, cond_y, nir_swizzle(b, c, xzy, 3),
                                       nir_swizzle(b, c, yzx, 3)));
      nir_def *dqdx = nir_bcsel(b, cond_z, dx,
                                nir_bcsel(b, cond_y, nir_swizzle(b, dx, xzy, 3),
                                          nir_swizzle(b, dx, yzx, 3)));
      nir_def *dqdy = nir_bcsel(b, cond_z, dy,
                                nir_bcsel(b, cond_y, nir_swizzle(b, dy, xzy, 3),
                                          nir_swizzle(b, dy, yzx, 3)));
      nir_def *recip = nir_frcp(b, nir_channel(b, q, 2));
      nir_def *qxy = nir_trim_vector(b, q, 2);
      nir_def *fdx = nir_fmul(
         b, recip,
         nir_fsub(b, nir_trim_vector(b, dqdx, 2),
                  nir_fmul(b, qxy, nir_fmul(b, nir_channel(b, dqdx, 2), recip))));
      nir_def *fdy = nir_fmul(
         b, recip,
         nir_fsub(b, nir_trim_vector(b, dqdy, 2),
                  nir_fmul(b, qxy, nir_fmul(b, nir_channel(b, dqdy, 2), recip))));
      nir_def *m = nir_fmax(b, nir_fdot(b, fdx, fdx), nir_fdot(b, fdy, fdy));
      nir_def *l = nir_channel(b, size, 0);
      return nir_fadd_imm(
         b, nir_fmul_imm(b, nir_flog2(b, nir_fmul(b, nir_fmul(b, l, l), m)), 0.5),
         -1.0);
   }

   nir_def *s = nir_trim_vector(b, size, comps);
   nir_def *sx = nir_fmul(b, dx, s);
   nir_def *sy = nir_fmul(b, dy, s);
   nir_def *rho2 = nir_fmax(b, nir_fdot(b, sx, sx), nir_fdot(b, sy, sy));
   return nir_fmul_imm(b, nir_flog2(b, rho2), 0.5);
}

/* The address of an entry of the sampler heap. */
static nir_def *
sampler_heap_entry(nir_builder *b, nir_def *index, unsigned element_size_B)
{
   nir_def *heap = load_root(
      b, 1, 64, nir_imm_int(b, hk_root_descriptor_offset(sampler_heap_address)),
      8);

   return nir_iadd(b, heap,
                   nir_imul_imm(b, nir_u2u64(b, index), element_size_B));
}

static bool
lower_compute_lod_query(nir_builder *b, nir_tex_instr *tex,
                        const struct lower_descriptors_ctx *ctx)
{
   /* Task and mesh shaders with a derivative group take the compute
    * derivatives (meshAndTaskShaderDerivatives). AGX3D fragment shaders
    * also use this path for array/cube LOD queries, which hardware SMP
    * does not encode. */
   const bool compute_like =
      mesa_shader_stage_uses_workgroup(b->shader->info.stage) &&
      b->shader->info.derivative_group != DERIVATIVE_GROUP_NONE;
   const bool frag_array_cube =
      b->shader->info.stage == MESA_SHADER_FRAGMENT &&
      ctx->lower_array_cube_lod_query &&
      (tex->is_array || tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE);
   if (tex->op != nir_texop_lod ||
       (!hk_descriptor_generation_is_agx2(ctx->descriptor_generation) &&
        ctx->descriptor_generation != 9 && ctx->descriptor_generation != 10) ||
       (!compute_like && !frag_array_cube))
      return false;

   const int sampler_idx = nir_tex_instr_src_index(tex, nir_tex_src_sampler_deref);
   const int coord_idx = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   if (sampler_idx < 0 || coord_idx < 0)
      return false;

   b->cursor = nir_before_instr(&tex->instr);

   const unsigned size_comps =
      (tex->sampler_dim == GLSL_SAMPLER_DIM_1D ? 1
       : tex->sampler_dim == GLSL_SAMPLER_DIM_3D ? 3 : 2) +
      (tex->is_array ? 1 : 0);
   nir_def *size = nir_build_texture_query(b, tex, nir_texop_txs, size_comps,
                                           nir_type_int32, false, true);
   nir_def *levels = nir_build_texture_query(b, tex, nir_texop_query_levels, 1,
                                             nir_type_int32, false, false);
   lower_tex(b, nir_instr_as_tex(nir_def_instr(size)), ctx);
   lower_tex(b, nir_instr_as_tex(nir_def_instr(levels)), ctx);
   b->cursor = nir_before_instr(&tex->instr);

   nir_deref_instr *sampler = nir_src_as_deref(tex->src[sampler_idx].src);
   const int plane_idx = nir_tex_instr_src_index(tex, nir_tex_src_plane);
   const uint32_t plane =
      plane_idx >= 0 ? nir_src_as_uint(tex->src[plane_idx].src) : 0;
   const struct hk_sampled_image_descriptor_layout native =
      hk_sampled_image_descriptor_layout(ctx->descriptor_generation);
   const uint64_t plane_offset_B = plane * native.stride;

   nir_def *word, *api_bias;
   if (hk_descriptor_generation_is_agx2(ctx->descriptor_generation)) {
      api_bias = nir_f2f32(
         b, load_resource_deref_desc(b, 1, 16, sampler,
                                     plane_offset_B + native.lod_bias, ctx));
      word = load_resource_deref_desc(b, 1, 32, sampler,
                                      plane_offset_B + native.sampler, ctx);
   } else {
      /* Both Gen9 and Gen10 descriptors store the unbiased sampler indices and
       * float API bias in sw.g17p (overlapping sw.sampler), while the hardware
       * sampler state word lives in the 32-byte-per-entry native sampler heap. */
      static_assert(AGX_SAMPLER_GEN5_LENGTH <= HK_NATIVE_SAMPLER_MAX_ELEMENT_SIZE,
                    "Gen5 sampler fits in native heap slot");
      nir_def *index = load_resource_deref_desc(
         b, 1, 16, sampler, plane_offset_B + native.sampler_index, ctx);
      api_bias = load_resource_deref_desc(
         b, 1, 32, sampler,
         plane_offset_B + native.sampler +
            offsetof(struct hk_sampled_image_descriptor_sw, g17p.lod_bias),
         ctx);
      nir_def *addr =
         sampler_heap_entry(b, index, HK_NATIVE_SAMPLER_MAX_ELEMENT_SIZE);
      word = load_speculatable(b, 1, 32, addr, 8);
   }
   nir_def *min_lod =
      nir_fmul_imm(b, nir_u2f32(b, nir_iand_imm(b, word, 0x3ff)), 1.0 / 64.0);
   nir_def *max_lod = nir_fmul_imm(
      b, nir_u2f32(b, nir_iand_imm(b, nir_ushr_imm(b, word, 10), 0x3ff)),
      1.0 / 64.0);
   nir_def *mip_filter = nir_iand_imm(b, nir_ushr_imm(b, word, 27), 3);

   nir_def *lambda = nir_fadd(
      b, compute_lod_lambda(b, tex, nir_i2f32(b, size), frag_array_cube),
      api_bias);
   nir_def *clamped = nir_fclamp(b, lambda, min_lod, max_lod);
   nir_def *nearest =
      nir_fadd_imm(b, nir_fceil(b, nir_fadd_imm(b, clamped, 0.5)), -1.0);
   nir_def *level = nir_bcsel(
      b, nir_ieq_imm(b, mip_filter, AGX_MIP_FILTER_NEAREST), nearest,
      nir_bcsel(b, nir_ieq_imm(b, mip_filter, AGX_MIP_FILTER_LINEAR), clamped,
                nir_imm_float(b, 0.0)));
   nir_def *last = nir_i2f32(b, nir_iadd_imm(b, levels, -1));
   level = nir_fclamp(b, level, nir_imm_float(b, 0.0), last);

   /* The nearest-mip rounding bias picks the level but is not API bias. */
   if (ctx->d3d_nearest_mip) {
      lambda = nir_bcsel(b, nir_ieq_imm(b, mip_filter, AGX_MIP_FILTER_NEAREST),
                         nir_fadd_imm(b, lambda, -HK_D3D_NEAREST_MIP_BIAS),
                         lambda);
   }

   nir_def *result = nir_bcsel(b, nir_ieq_imm(b, levels, 0),
                               nir_imm_zero(b, 2, 32),
                               nir_vec2(b, level, lambda));
   if (tex->def.bit_size != 32)
      result = nir_f2fN(b, result, tex->def.bit_size);
   nir_def_replace(&tex->def, result);
   return true;
}

/*
 * A Gen4 sampler word has no LOD-bias field, so NIR's sampler-bias lowering
 * hands a LOD query the API bias as an instruction operand. G15's native
 * query does not apply that operand correctly: a null texture reports a
 * nonzero LOD. Query without it, add the bias to the query's unclamped LOD
 * and select the accessed level from the sampler's LOD range and mip filter,
 * as lower_compute_lod_query does. A view without levels (a null descriptor)
 * reports zero.
 */
static void
lower_gen4_biased_lod_query(nir_builder *b, nir_tex_instr *tex,
                            const struct lower_descriptors_ctx *ctx)
{
   if (tex->op != nir_texop_lod || ctx->descriptor_generation != 9 ||
       ctx->sampler_has_lod_bias ||
       nir_tex_instr_src_index(tex, nir_tex_src_bias) < 0 ||
       nir_tex_instr_src_index(tex, nir_tex_src_sampler_deref) < 0)
      return;

   b->cursor = nir_before_instr(&tex->instr);
   nir_def *bias = nir_f2f32(b, nir_steal_tex_src(tex, nir_tex_src_bias));

   nir_def *levels = nir_build_texture_query(b, tex, nir_texop_query_levels, 1,
                                             nir_type_int32, false, false);
   lower_tex(b, nir_instr_as_tex(nir_def_instr(levels)), ctx);
   b->cursor = nir_before_instr(&tex->instr);

   const int sampler_idx =
      nir_tex_instr_src_index(tex, nir_tex_src_sampler_deref);
   nir_deref_instr *sampler = nir_src_as_deref(tex->src[sampler_idx].src);
   const int plane_idx = nir_tex_instr_src_index(tex, nir_tex_src_plane);
   const uint32_t plane =
      plane_idx >= 0 ? nir_src_as_uint(tex->src[plane_idx].src) : 0;
   const struct hk_sampled_image_descriptor_layout native =
      hk_sampled_image_descriptor_layout(ctx->descriptor_generation);

   nir_def *index = load_resource_deref_desc(
      b, 1, 16, sampler, plane * native.stride + native.sampler_index, ctx);
   nir_def *addr =
      sampler_heap_entry(b, index, HK_NATIVE_SAMPLER_MAX_ELEMENT_SIZE);
   nir_def *word = load_speculatable(b, 1, 32, addr, 8);
   nir_def *min_lod =
      nir_fmul_imm(b, nir_u2f32(b, nir_iand_imm(b, word, 0x3ff)), 1.0 / 64.0);
   nir_def *max_lod = nir_fmul_imm(
      b, nir_u2f32(b, nir_iand_imm(b, nir_ushr_imm(b, word, 10), 0x3ff)),
      1.0 / 64.0);
   nir_def *mip_filter = nir_iand_imm(b, nir_ushr_imm(b, word, 27), 3);

   b->cursor = nir_after_instr(&tex->instr);
   nir_def *lambda =
      nir_fadd(b, nir_f2f32(b, nir_channel(b, &tex->def, 1)), bias);
   nir_def *clamped = nir_fclamp(b, lambda, min_lod, max_lod);
   nir_def *nearest =
      nir_fadd_imm(b, nir_fceil(b, nir_fadd_imm(b, clamped, 0.5)), -1.0);
   nir_def *level = nir_bcsel(
      b, nir_ieq_imm(b, mip_filter, AGX_MIP_FILTER_NEAREST), nearest,
      nir_bcsel(b, nir_ieq_imm(b, mip_filter, AGX_MIP_FILTER_LINEAR), clamped,
                nir_imm_float(b, 0.0)));
   nir_def *last = nir_i2f32(b, nir_iadd_imm(b, levels, -1));
   level = nir_fclamp(b, level, nir_imm_float(b, 0.0), last);

   nir_def *result = nir_bcsel(b, nir_ieq_imm(b, levels, 0),
                               nir_imm_zero(b, 2, 32),
                               nir_vec2(b, level, lambda));
   if (tex->def.bit_size != 32)
      result = nir_f2fN(b, result, tex->def.bit_size);
   nir_def_rewrite_uses_after(&tex->def, result);
}

static bool
lower_tex_impl(nir_builder *b, nir_tex_instr *tex,
               const struct lower_descriptors_ctx *ctx,
               bool allow_shadow_gather_border, bool allow_npot_offset);

static nir_tex_instr *
clone_shadow_gather_tex(nir_builder *b, nir_tex_instr *tex, bool compare)
{
   nir_tex_instr *clone =
      nir_instr_as_tex(nir_instr_clone(b->shader, &tex->instr));
   nir_builder_instr_insert(b, &clone->instr);
   if (!compare) {
      nir_tex_instr_remove_src(
         clone, nir_tex_instr_src_index(clone, nir_tex_src_comparator));
      clone->is_shadow = false;
      clone->is_new_style_shadow = false;
      clone->component = 0;
      clone->def.bit_size = 32;
      clone->dest_type = nir_type_float32;
   }
   return clone;
}

/* Gen5 samplers (M5 and G18G) carry no hardware custom border colour: the API
 * sampler borders with opaque white (1.0) and the clamp-to-0 twin borders with
 * transparent black (0.0). Because Gen5 leaves depth comparison to the texture
 * instruction, two raw non-comparing gathers return bit-identical depths for
 * interior texels (including interior NaNs) and 0.0 vs 1.0 for border texels.
 * For border texels, compare Dref directly against the custom border using the
 * sampler's compare_func from its sampler heap entry, clamping both for
 * fixed-point depth formats (Texture Gen10 Type != FLOAT) per Vulkan 16.3.6. */
static nir_def *
lower_gen5_custom_border_shadow_gather(nir_builder *b, nir_tex_instr *tex,
                                       const struct lower_descriptors_ctx *ctx)
{
   const int comparator =
      nir_tex_instr_src_index(tex, nir_tex_src_comparator);
   const int tex_idx = nir_tex_instr_src_index(tex, nir_tex_src_texture_deref);
   const int samp_idx = nir_tex_instr_src_index(tex, nir_tex_src_sampler_deref);
   if (comparator < 0 || tex_idx < 0 || samp_idx < 0 ||
       tex->def.num_components != 4)
      return NULL;

   nir_deref_instr *texture = nir_src_as_deref(tex->src[tex_idx].src);
   nir_deref_instr *sampler = nir_src_as_deref(tex->src[samp_idx].src);
   if (hk_sampler_deref_known_no_custom_border(sampler, ctx->set_layouts, NULL,
                                               HK_MAX_SETS))
      return NULL;
   const int plane_idx = nir_tex_instr_src_index(tex, nir_tex_src_plane);
   const uint32_t plane =
      plane_idx >= 0 ? nir_src_as_uint(tex->src[plane_idx].src) : 0;
   const struct hk_sampled_image_descriptor_layout native =
      hk_sampled_image_descriptor_layout(ctx->descriptor_generation);
   assert(native.stride);
   const uint64_t plane_offset_B = plane * native.stride;

   b->cursor = nir_after_instr(&tex->instr);
   nir_def *clamp_0 = load_resource_deref_desc(
      b, 1, 16, sampler, plane_offset_B + native.clamp_0_sampler_index, ctx);
   nir_def *has_custom = nir_ige_imm(b, clamp_0, 0);

   nir_tex_instr *ordinary_tex = clone_shadow_gather_tex(b, tex, true);
   lower_tex_impl(b, ordinary_tex, ctx, false, false);
   b->cursor = nir_after_instr(&ordinary_tex->instr);

   nir_push_if(b, has_custom);
   nir_def *replaced;
   {
      nir_tex_instr *raw_one = clone_shadow_gather_tex(b, tex, false);
      lower_tex_impl(b, raw_one, ctx, false, false);
      b->cursor = nir_after_instr(&raw_one->instr);

      nir_tex_instr *raw_zero = clone_shadow_gather_tex(b, tex, false);
      raw_zero->backend_flags |= AGX_TEXTURE_FLAG_CLAMP_TO_0;
      lower_tex_impl(b, raw_zero, ctx, false, false);
      b->cursor = nir_after_instr(&raw_zero->instr);

      nir_def *border = load_resource_deref_desc(
         b, 1, 32, sampler, plane_offset_B + native.border, ctx);
      nir_def *tex_word0 = load_resource_deref_desc(
         b, 1, 32, texture, plane_offset_B + native.texture, ctx);
      nir_def *tex_type = nir_iand_imm(b, nir_ushr_imm(b, tex_word0, 13), 7);
      nir_def *is_fixed = nir_ine_imm(b, tex_type, AGX_TEXTURE_TYPE_FLOAT);

      /* A Gen10 descriptor holds the unbiased sampler indices and the API LOD
       * bias where AGX2 embeds the sampler word (sw.g17p), so the compare func,
       * bits 39..41, comes from the heap entry of the published index. That
       * index is only known to be valid here, so do not speculate the load. */
      nir_def *index = load_resource_deref_desc(
         b, 1, 16, sampler, plane_offset_B + native.sampler_index, ctx);
      nir_def *entry =
         sampler_heap_entry(b, index, HK_NATIVE_SAMPLER_MAX_ELEMENT_SIZE);
      nir_def *samp_word1 = nir_load_global_constant(
         b, 1, 32, nir_iadd_imm(b, entry, 4), .align_mul = 8,
         .align_offset = 4);
      nir_def *func = nir_iand_imm(b, nir_ushr_imm(b, samp_word1, 7), 7);

      nir_def *ref = nir_f2f32(b, tex->src[comparator].src.ssa);
      ref = nir_bcsel(b, is_fixed, nir_fsat(b, ref), ref);
      border = nir_bcsel(b, is_fixed, nir_fsat(b, border), border);

      nir_def *compared = nir_ieq_imm(b, func, AGX_COMPARE_FUNC_ALWAYS);
      compared = nir_ior(
         b, compared,
         nir_iand(b, nir_ieq_imm(b, func, AGX_COMPARE_FUNC_LEQUAL),
                  nir_fge(b, border, ref)));
      compared = nir_ior(
         b, compared,
         nir_iand(b, nir_ieq_imm(b, func, AGX_COMPARE_FUNC_GEQUAL),
                  nir_fge(b, ref, border)));
      compared = nir_ior(
         b, compared,
         nir_iand(b, nir_ieq_imm(b, func, AGX_COMPARE_FUNC_LESS),
                  nir_flt(b, ref, border)));
      compared = nir_ior(
         b, compared,
         nir_iand(b, nir_ieq_imm(b, func, AGX_COMPARE_FUNC_GREATER),
                  nir_flt(b, border, ref)));
      compared = nir_ior(
         b, compared,
         nir_iand(b, nir_ieq_imm(b, func, AGX_COMPARE_FUNC_EQUAL),
                  nir_feq(b, ref, border)));
      compared = nir_ior(
         b, compared,
         nir_iand(b, nir_ieq_imm(b, func, AGX_COMPARE_FUNC_NOT_EQUAL),
                  nir_fneu(b, ref, border)));

      nir_def *border_val = nir_b2fN(b, compared, tex->def.bit_size);
      nir_def *is_interior = nir_ieq(b, &raw_zero->def, &raw_one->def);
      replaced = nir_bcsel(b, is_interior, &ordinary_tex->def,
                           nir_replicate(b, border_val, 4));
   }
   nir_pop_if(b, NULL);

   nir_def *result = nir_if_phi(b, replaced, &ordinary_tex->def);
   nir_def_replace(&tex->def, result);
   return result;
}

static nir_def *
lower_tex_get_def(nir_builder *b, nir_tex_instr *tex,
                  const struct lower_descriptors_ctx *ctx,
                  bool allow_shadow_gather_border)
{
   if (allow_shadow_gather_border && ctx->gen5_shadow_gather_border &&
       ctx->descriptor_generation == 10 && tex->is_shadow &&
       tex->op == nir_texop_tg4) {
      nir_def *res = lower_gen5_custom_border_shadow_gather(b, tex, ctx);
      if (res)
         return res;
   }
   lower_tex_impl(b, tex, ctx, false, false);
   return &tex->def;
}

/* Wrap modes affected by the Apple GPU hardware bug where 4-bit signed texel
 * offsets are ignored on an axis whose image level-0 extent is not a power of
 * two and whose sampled mip extent is in [2, 7]. */
#define HK_NPOT_OFFSET_WRAP_MASK                                               \
   (BITFIELD_BIT(AGX_WRAP_REPEAT) | BITFIELD_BIT(AGX_WRAP_MIRRORED_REPEAT) |   \
    BITFIELD_BIT(AGX_WRAP_MIRRORED_CLAMP_TO_EDGE))

static bool
immutable_sampler_word_no_repeat_mirror(const struct hk_sampler *s,
                                        uint8_t active_mask)
{
   if (s == NULL)
      return false;

   const uint32_t *w =
      s->minmax_flags ? s->minmax_orig_word.opaque
                      : (s->planes[0].hw ? s->planes[0].hw->key.opaque : NULL);
   if (w == NULL)
      return false;

   const uint32_t pixel_coords = (w[1] >> 6) & 1u;
   if (pixel_coords)
      return true;

   const uint32_t wraps[3] = {
      (w[0] >> 29) & 7u,
      w[1] & 7u,
      (w[1] >> 3) & 7u,
   };
   for (unsigned a = 0; a < 3; ++a) {
      if ((active_mask & BITFIELD_BIT(a)) &&
          ((HK_NPOT_OFFSET_WRAP_MASK >> wraps[a]) & 1u))
         return false;
   }
   return true;
}

static bool
sampler_deref_known_no_repeat_mirror(const nir_deref_instr *deref,
                                     uint8_t active_mask,
                                     const struct lower_descriptors_ctx *ctx)
{
   if (!deref)
      return false;

   bool known_index = true;
   uint64_t index = 0;
   if (deref->deref_type == nir_deref_type_array) {
      if (nir_src_is_const(deref->arr.index))
         index = nir_src_as_uint(deref->arr.index);
      else
         known_index = false;
      deref = nir_deref_instr_parent(deref);
   }
   while (deref && deref->deref_type == nir_deref_type_array) {
      known_index = false;
      deref = nir_deref_instr_parent(deref);
   }
   if (!deref || deref->deref_type != nir_deref_type_var)
      return false;

   const nir_variable *var = deref->var;
   const uint32_t set = var->data.descriptor_set;
   if (set >= HK_MAX_SETS || ctx->set_layouts[set] == NULL)
      return false;

   const struct hk_descriptor_set_layout *set_layout = ctx->set_layouts[set];
   if (var->data.binding >= set_layout->binding_count)
      return false;

   const struct hk_descriptor_set_binding_layout *bl =
      &set_layout->binding[var->data.binding];
   if (bl->immutable_samplers == NULL || bl->array_size == 0)
      return false;

   if (known_index) {
      if (index >= bl->array_size)
         return false;
      return immutable_sampler_word_no_repeat_mirror(
         bl->immutable_samplers[index], active_mask);
   }

   for (uint32_t i = 0; i < bl->array_size; ++i) {
      if (!immutable_sampler_word_no_repeat_mirror(bl->immutable_samplers[i],
                                                   active_mask))
         return false;
   }
   return true;
}

static bool
tex_has_npot_offset_candidate(const nir_tex_instr *tex,
                              const struct lower_descriptors_ctx *ctx,
                              uint8_t *active_mask_out,
                              unsigned *naxes_out)
{
   if (!hk_descriptor_generation_is_agx2(ctx->descriptor_generation) &&
       ctx->descriptor_generation != 9 && ctx->descriptor_generation != 10)
      return false;

   switch (tex->op) {
   case nir_texop_tex:
   case nir_texop_txb:
   case nir_texop_txl:
   case nir_texop_txd:
   case nir_texop_tg4:
      break;
   default:
      return false;
   }

   unsigned naxes;
   switch (tex->sampler_dim) {
   case GLSL_SAMPLER_DIM_1D:
      naxes = 1;
      break;
   case GLSL_SAMPLER_DIM_2D:
      naxes = 2;
      break;
   case GLSL_SAMPLER_DIM_3D:
      naxes = 3;
      break;
   default:
      return false;
   }

   const int off_idx = nir_tex_instr_src_index(tex, nir_tex_src_offset);
   const int tex_idx = nir_tex_instr_src_index(tex, nir_tex_src_texture_deref);
   const int samp_idx = nir_tex_instr_src_index(tex, nir_tex_src_sampler_deref);
   const int coord_idx = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   if (off_idx < 0 || tex_idx < 0 || samp_idx < 0 || coord_idx < 0 ||
       nir_tex_instr_src_index(tex, nir_tex_src_projector) >= 0)
      return false;

   if (tex->op == nir_texop_txd &&
       (nir_tex_instr_src_index(tex, nir_tex_src_ddx) < 0 ||
        nir_tex_instr_src_index(tex, nir_tex_src_ddy) < 0))
      return false;

   nir_def *off = tex->src[off_idx].src.ssa;
   if (off->num_components < naxes)
      return false;

   uint8_t active_mask = 0;
   for (unsigned a = 0; a < naxes; ++a) {
      if (!nir_scalar_is_zero(nir_scalar_resolved(off, a)))
         active_mask |= BITFIELD_BIT(a);
   }
   if (!active_mask)
      return false;

   nir_deref_instr *sampler = nir_src_as_deref(tex->src[samp_idx].src);
   if (sampler_deref_known_no_repeat_mirror(sampler, active_mask, ctx))
      return false;

   if (active_mask_out)
      *active_mask_out = active_mask;
   if (naxes_out)
      *naxes_out = naxes;
   return true;
}

static bool
shader_scan_npot_offset_state(const nir_shader *nir,
                              struct lower_descriptors_ctx *ctx)
{
   bool has_candidate = false;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_tex)
               continue;
            const nir_tex_instr *tex = nir_instr_as_tex(instr);
            if (tex->op == nir_texop_lod_bias &&
                !(tex->backend_flags & HK_TEXTURE_FLAG_COMBINED_BIAS))
               ctx->has_eager_gen4_lod_bias = true;
            if (!has_candidate &&
                tex_has_npot_offset_candidate(tex, ctx, NULL, NULL))
               has_candidate = true;
         }
      }
   }
   return has_candidate;
}

static void
npot_offset_load_tex_dims(nir_builder *b, nir_deref_instr *texture,
                          uint64_t plane_offset_B,
                          const struct hk_sampled_image_descriptor_layout *native,
                          unsigned naxes,
                          const struct lower_descriptors_ctx *ctx,
                          nir_def *img_size[3], nir_def **first_level_out,
                          nir_def **last_level_out, nir_def **tw0_out)
{
   const uint64_t tex_off = plane_offset_B + native->texture;
   nir_def *tw01 = load_resource_deref_desc(b, 2, 32, texture, tex_off, ctx);
   nir_def *tw0 = nir_channel(b, tw01, 0);
   nir_def *tw1 = nir_channel(b, tw01, 1);
   *tw0_out = tw0;

   if (ctx->descriptor_generation == 10) {
      nir_def *w_lo = nir_ushr_imm(b, tw0, 28);
      nir_def *w_hi = nir_ishl_imm(b, nir_iand_imm(b, tw1, 0x7ffu), 4);
      img_size[0] = nir_iadd_imm(b, nir_ior(b, w_lo, w_hi), 1);
      img_size[1] =
         nir_iadd_imm(b, nir_iand_imm(b, nir_ushr_imm(b, tw1, 11), 0x7fffu), 1);
      nir_def *tw5 =
         load_resource_deref_desc(b, 1, 32, texture, tex_off + 20, ctx);
      *first_level_out = nir_iand_imm(b, nir_ushr_imm(b, tw5, 12), 0xfu);
      *last_level_out = nir_iand_imm(b, nir_ushr_imm(b, tw5, 16), 0xfu);
   } else {
      nir_def *w_lo = nir_ushr_imm(b, tw0, 28);
      nir_def *w_hi = nir_ishl_imm(b, nir_iand_imm(b, tw1, 0x3ffu), 4);
      img_size[0] = nir_iadd_imm(b, nir_ior(b, w_lo, w_hi), 1);
      img_size[1] =
         nir_iadd_imm(b, nir_iand_imm(b, nir_ushr_imm(b, tw1, 10), 0x3fffu), 1);
      if (ctx->descriptor_generation == 9) {
         nir_def *tw5 =
            load_resource_deref_desc(b, 1, 32, texture, tex_off + 20, ctx);
         *first_level_out = nir_iand_imm(b, nir_ushr_imm(b, tw5, 12), 0xfu);
         *last_level_out = nir_iand_imm(b, nir_ushr_imm(b, tw5, 16), 0xfu);
      } else {
         *first_level_out = nir_iand_imm(b, nir_ushr_imm(b, tw1, 24), 0xfu);
         *last_level_out = nir_ushr_imm(b, tw1, 28);
      }
   }

   if (naxes == 3) {
      nir_def *tw3 =
         load_resource_deref_desc(b, 1, 32, texture, tex_off + 12, ctx);
      img_size[2] =
         nir_iadd_imm(b, nir_iand_imm(b, nir_ushr_imm(b, tw3, 14), 0xffffu), 1);
   } else {
      img_size[2] = nir_imm_int(b, 1);
   }
}

static void
npot_offset_load_sampler_words(nir_builder *b, nir_deref_instr *sampler,
                               uint64_t plane_offset_B,
                               const struct hk_sampled_image_descriptor_layout *native,
                               const struct lower_descriptors_ctx *ctx,
                               nir_def **sw0_out, nir_def **sw1_out)
{
   nir_def *words;
   if (hk_descriptor_generation_is_agx2(ctx->descriptor_generation)) {
      words = load_resource_deref_desc(
         b, 2, 32, sampler, plane_offset_B + native->sampler, ctx);
   } else {
      static_assert(AGX_SAMPLER_GEN5_LENGTH <= HK_NATIVE_SAMPLER_MAX_ELEMENT_SIZE,
                    "Gen5 sampler fits in native heap slot");
      nir_def *index = load_resource_deref_desc(
         b, 1, 16, sampler, plane_offset_B + native->sampler_index, ctx);
      nir_def *addr =
         sampler_heap_entry(b, index, HK_NATIVE_SAMPLER_MAX_ELEMENT_SIZE);
      words = nir_load_global_constant(b, 2, 32, addr, .align_mul = 8);
   }
   *sw0_out = nir_channel(b, words, 0);
   *sw1_out = nir_channel(b, words, 1);
}

static nir_def *
npot_offset_shift_coord_rcp(nir_builder *b, nir_def *orig_coord,
                            nir_def *offset, nir_def *const rcp_size[3],
                            unsigned naxes, uint8_t active_mask)
{
   nir_def *coord32 = nir_f2f32(b, orig_coord);
   nir_def *comps[NIR_MAX_VEC_COMPONENTS];
   for (unsigned c = 0; c < coord32->num_components; ++c) {
      nir_def *val = nir_channel(b, coord32, c);
      if (c < naxes && (active_mask & BITFIELD_BIT(c))) {
         val = nir_ffma(b, nir_i2f32(b, nir_channel(b, offset, c)),
                        rcp_size[c], val);
      }
      comps[c] = val;
   }
   return nir_vec(b, comps, coord32->num_components);
}

static nir_tex_instr *
npot_offset_emit_txl(nir_builder *b, nir_tex_instr *orig, nir_def *coord,
                     nir_def *lod, bool strip_offset,
                     const struct lower_descriptors_ctx *ctx)
{
   nir_tex_instr *clone =
      nir_instr_as_tex(nir_instr_clone(b->shader, &orig->instr));
   nir_builder_instr_insert(b, &clone->instr);

   clone->op = nir_texop_txl;
   if (strip_offset) {
      const int idx = nir_tex_instr_src_index(clone, nir_tex_src_offset);
      if (idx >= 0)
         nir_tex_instr_remove_src(clone, idx);
   }
   static const nir_tex_src_type drop_srcs[] = {
      nir_tex_src_bias,
      nir_tex_src_lod,
      nir_tex_src_ddx,
      nir_tex_src_ddy,
      nir_tex_src_min_lod,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(drop_srcs); ++i) {
      const int idx = nir_tex_instr_src_index(clone, drop_srcs[i]);
      if (idx >= 0)
         nir_tex_instr_remove_src(clone, idx);
   }

   if (coord) {
      const int c_idx = nir_tex_instr_src_index(clone, nir_tex_src_coord);
      assert(c_idx >= 0);
      nir_src_rewrite(&clone->src[c_idx].src, coord);
   }
   nir_tex_instr_add_src(clone, nir_tex_src_lod, lod);

   clone->backend_flags |=
      AGX_TEXTURE_FLAG_LOD_BIAS_APPLIED | HK_TEXTURE_FLAG_NPOT_OFFSET;
   if (ctx->sampler_has_lod_bias)
      clone->backend_flags |= HK_TEXTURE_FLAG_COMBINED_BIAS;

   lower_tex_impl(b, clone, ctx, false, false);
   b->cursor = nir_after_instr(&clone->instr);
   return clone;
}

static nir_tex_instr *
npot_offset_emit_txd(nir_builder *b, nir_tex_instr *orig, nir_def *scaled_dx,
                     nir_def *scaled_dy,
                     const struct lower_descriptors_ctx *ctx)
{
   nir_tex_instr *clone =
      nir_instr_as_tex(nir_instr_clone(b->shader, &orig->instr));
   nir_builder_instr_insert(b, &clone->instr);

   clone->op = nir_texop_txd;
   const int bias_idx = nir_tex_instr_src_index(clone, nir_tex_src_bias);
   if (bias_idx >= 0)
      nir_tex_instr_remove_src(clone, bias_idx);

   nir_tex_instr_add_src(clone, nir_tex_src_ddx, scaled_dx);
   nir_tex_instr_add_src(clone, nir_tex_src_ddy, scaled_dy);

   clone->backend_flags |=
      AGX_TEXTURE_FLAG_LOD_BIAS_APPLIED | HK_TEXTURE_FLAG_NPOT_OFFSET;
   if (ctx->sampler_has_lod_bias)
      clone->backend_flags |= HK_TEXTURE_FLAG_COMBINED_BIAS;

   lower_tex_impl(b, clone, ctx, false, false);
   b->cursor = nir_after_instr(&clone->instr);
   return clone;
}

static nir_def *
npot_offset_wrap_coord(nir_builder *b, nir_def *i, nir_def *N, nir_def *wrap,
                       nir_def **oob_out)
{
   /* REPEAT: Euclidean modulo N. */
   nir_def *rem = nir_irem(b, i, N);
   nir_def *rep = nir_bcsel(b, nir_ilt_imm(b, rem, 0), nir_iadd(b, rem, N), rem);

   /* MIRRORED_REPEAT: Euclidean modulo 2N, folded at N. */
   nir_def *two_n = nir_ishl_imm(b, N, 1);
   nir_def *mrem = nir_irem(b, i, two_n);
   mrem = nir_bcsel(b, nir_ilt_imm(b, mrem, 0), nir_iadd(b, mrem, two_n), mrem);
   nir_def *mrep = nir_bcsel(
      b, nir_ige(b, mrem, N), nir_isub(b, nir_iadd_imm(b, two_n, -1), mrem),
      mrem);

   /* MIRRORED_CLAMP_TO_EDGE: mirror(n) = n >= 0 ? n : -(1 + n), clamped. */
   nir_def *last = nir_iadd_imm(b, N, -1);
   nir_def *mir = nir_bcsel(b, nir_ilt_imm(b, i, 0), nir_inot(b, i), i);
   nir_def *mclamp = nir_imin(b, mir, last);

   /* CLAMP_TO_EDGE / CLAMP_TO_BORDER (keep fetched coordinate in bounds). */
   nir_def *clamp = nir_iclamp(b, i, nir_imm_int(b, 0), last);

   *oob_out = nir_iand(b, nir_ieq_imm(b, wrap, AGX_WRAP_CLAMP_TO_BORDER),
                       nir_uge(b, i, N));

   return nir_bcsel(
      b, nir_ieq_imm(b, wrap, AGX_WRAP_REPEAT), rep,
      nir_bcsel(
         b, nir_ieq_imm(b, wrap, AGX_WRAP_MIRRORED_REPEAT), mrep,
         nir_bcsel(b, nir_ieq_imm(b, wrap, AGX_WRAP_MIRRORED_CLAMP_TO_EDGE),
                   mclamp, clamp)));
}

static nir_def *
npot_offset_shadow_compare(nir_builder *b, nir_def *dref, nir_def *d,
                           nir_def *cmp_func)
{
   nir_def *pass = nir_bcsel(
      b, nir_ieq_imm(b, cmp_func, AGX_COMPARE_FUNC_LEQUAL),
      nir_fge(b, d, dref),
      nir_bcsel(
         b, nir_ieq_imm(b, cmp_func, AGX_COMPARE_FUNC_GEQUAL),
         nir_fge(b, dref, d),
         nir_bcsel(
            b, nir_ieq_imm(b, cmp_func, AGX_COMPARE_FUNC_LESS),
            nir_flt(b, dref, d),
            nir_bcsel(
               b, nir_ieq_imm(b, cmp_func, AGX_COMPARE_FUNC_GREATER),
               nir_flt(b, d, dref),
               nir_bcsel(
                  b, nir_ieq_imm(b, cmp_func, AGX_COMPARE_FUNC_EQUAL),
                  nir_feq(b, dref, d),
                  nir_bcsel(
                     b, nir_ieq_imm(b, cmp_func, AGX_COMPARE_FUNC_NOT_EQUAL),
                     nir_fneu(b, dref, d),
                     nir_ieq_imm(b, cmp_func, AGX_COMPARE_FUNC_ALWAYS)))))));
   return nir_b2f32(b, pass);
}

static void
npot_offset_txf_tap(nir_builder *b, const nir_tex_instr *orig,
                    nir_def *const coords[3], nir_def *layer, nir_def *L_u32,
                    nir_def *any_oob, nir_def *border_color, nir_def *dref,
                    nir_def *cmp_func, unsigned naxes,
                    const struct lower_descriptors_ctx *ctx,
                    nir_def **val_out, nir_def **residency_out)
{
   const int tex_idx = nir_tex_instr_src_index(orig, nir_tex_src_texture_deref);
   const int plane_idx = nir_tex_instr_src_index(orig, nir_tex_src_plane);
   assert(tex_idx >= 0);

   const unsigned num_srcs = 3 + (plane_idx >= 0 ? 1 : 0);
   nir_tex_instr *txf = nir_tex_instr_create(b->shader, num_srcs);
   txf->op = nir_texop_txf;
   txf->sampler_dim = orig->sampler_dim;
   txf->is_array = orig->is_array;
   txf->is_shadow = false;
   txf->is_sparse = orig->is_sparse;
   txf->texture_non_uniform = orig->texture_non_uniform;
   txf->dest_type =
      orig->is_shadow
         ? nir_type_float32
         : (nir_alu_type_get_base_type(orig->dest_type) | 32);
   txf->coord_components = naxes + (orig->is_array ? 1 : 0);
   txf->backend_flags =
      AGX_TEXTURE_FLAG_NO_CLAMP | HK_TEXTURE_FLAG_NPOT_OFFSET_TXF;

   nir_def *cvec[4];
   for (unsigned a = 0; a < naxes; ++a)
      cvec[a] = coords[a];
   if (orig->is_array)
      cvec[naxes] = layer;

   unsigned s = 0;
   txf->src[s++] =
      nir_tex_src_for_ssa(nir_tex_src_texture_deref, orig->src[tex_idx].src.ssa);
   if (plane_idx >= 0) {
      txf->src[s++] =
         nir_tex_src_for_ssa(nir_tex_src_plane, orig->src[plane_idx].src.ssa);
   }
   txf->src[s++] =
      nir_tex_src_for_ssa(nir_tex_src_coord,
                          nir_vec(b, cvec, txf->coord_components));
   txf->src[s++] = nir_tex_src_for_ssa(nir_tex_src_lod, L_u32);

   nir_def_init(&txf->instr, &txf->def, 4 + (orig->is_sparse ? 1 : 0), 32);
   nir_builder_instr_insert(b, &txf->instr);
   lower_tex_impl(b, txf, ctx, false, false);
   b->cursor = nir_after_instr(&txf->instr);

   nir_def *raw_color = nir_trim_vector(b, &txf->def, 4);
   nir_def *color = nir_bcsel(b, any_oob, border_color, raw_color);
   if (orig->is_shadow) {
      *val_out =
         npot_offset_shadow_compare(b, dref, nir_channel(b, color, 0), cmp_func);
   } else {
      const unsigned color_comps =
         orig->is_sparse ? orig->def.num_components - 1
                         : orig->def.num_components;
      *val_out = nir_trim_vector(b, color, color_comps);
   }
   if (orig->is_sparse) {
      nir_def *raw_res = nir_channel(b, &txf->def, 4);
      *residency_out = nir_bcsel(b, any_oob, nir_imm_int(b, 0), raw_res);
   } else {
      *residency_out = NULL;
   }
}

/* Sample a single exact integer mip level via txf when hardware [minLod,
 * maxLod] clamping would alter an explicit-LOD txl tap (for example,
 * fractional sampler minLod/maxLod with linear mip filtering). */
static nir_def *
npot_offset_txf_level(nir_builder *b, const nir_tex_instr *orig,
                      nir_def *orig_coord, nir_def *offset,
                      nir_def *const size_L[3], nir_def *L_u32,
                      nir_def *clamped_lod, nir_def *const wraps[3],
                      nir_def *sw0, nir_def *sw1, nir_def *tw0,
                      nir_def *red_mode, nir_def *has_gen10_clamp_1_alt,
                      unsigned naxes, uint8_t active_mask,
                      bool force_clamp_to_0_border,
                      const struct lower_descriptors_ctx *ctx)
{
   const bool is_float_dest =
      orig->is_shadow ||
      nir_alu_type_get_base_type(orig->dest_type) == nir_type_float;
   const unsigned total_comps = orig->def.num_components;
   const unsigned color_comps = orig->is_sparse ? total_comps - 1 : total_comps;

   nir_def *layer = NULL;
   if (orig->is_array) {
      const int tex_idx =
         nir_tex_instr_src_index(orig, nir_tex_src_texture_deref);
      const int plane_idx = nir_tex_instr_src_index(orig, nir_tex_src_plane);
      const unsigned txs_srcs = 2 + (plane_idx >= 0 ? 1 : 0);
      nir_tex_instr *txs = nir_tex_instr_create(b->shader, txs_srcs);
      txs->op = nir_texop_txs;
      txs->sampler_dim = orig->sampler_dim;
      txs->is_array = true;
      txs->texture_non_uniform = orig->texture_non_uniform;
      txs->dest_type = nir_type_int32;
      unsigned s = 0;
      txs->src[s++] = nir_tex_src_for_ssa(nir_tex_src_texture_deref,
                                          orig->src[tex_idx].src.ssa);
      if (plane_idx >= 0) {
         txs->src[s++] = nir_tex_src_for_ssa(nir_tex_src_plane,
                                             orig->src[plane_idx].src.ssa);
      }
      txs->src[s++] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_int(b, 0));
      nir_def_init(&txs->instr, &txs->def, naxes + 1, 32);
      nir_builder_instr_insert(b, &txs->instr);
      lower_tex_impl(b, txs, ctx, false, false);
      b->cursor = nir_after_instr(&txs->instr);

      nir_def *layers = nir_channel(b, &txs->def, naxes);
      nir_def *layer_f = nir_f2f32(b, nir_channel(b, orig_coord, naxes));
      nir_def *layer_i = nir_f2i32(b, nir_ffloor(b, nir_fadd_imm(b, layer_f, 0.5f)));
      layer = nir_iclamp(b, layer_i, nir_imm_int(b, 0),
                         nir_iadd_imm(b, layers, -1));
   }

   nir_def *border_code;
   if (force_clamp_to_0_border) {
      border_code = nir_imm_int(b, AGX_BORDER_COLOUR_TRANSPARENT_BLACK);
   } else {
      border_code = nir_iand_imm(
         b, nir_ushr_imm(b, sw1, ctx->sampler_has_lod_bias ? 29 : 23), 3u);
      if (ctx->gen10_alt_border &&
          (orig->backend_flags & HK_TEXTURE_FLAG_CLAMP_TO_1_ALT) &&
          has_gen10_clamp_1_alt) {
         border_code = nir_bcsel(
            b, has_gen10_clamp_1_alt,
            nir_imm_int(b, AGX_BORDER_COLOUR_OPAQUE_WHITE), border_code);
      }
   }
   nir_def *is_white =
      nir_ieq_imm(b, border_code, AGX_BORDER_COLOUR_OPAQUE_WHITE);
   nir_def *is_trans =
      nir_ieq_imm(b, border_code, AGX_BORDER_COLOUR_TRANSPARENT_BLACK);
   nir_def *zero = is_float_dest ? nir_imm_float(b, 0.0f) : nir_imm_int(b, 0);
   nir_def *one = is_float_dest ? nir_imm_float(b, 1.0f) : nir_imm_int(b, 1);
   nir_def *border_rgb = nir_bcsel(b, is_white, one, zero);
   nir_def *border_a = nir_bcsel(b, is_trans, zero, one);
   /* Apply the texture descriptor's channel swizzle (tw0[16:27], identical
    * bit layout across AGX2, Gen9, and Gen10) to OOB border texels. */
   nir_def *swz_comps[4];
   for (unsigned c = 0; c < 4; ++c) {
      nir_def *ch = nir_iand_imm(b, nir_ushr_imm(b, tw0, 16 + 3 * c), 7u);
      swz_comps[c] = nir_bcsel(
         b, nir_ieq_imm(b, ch, AGX_CHANNEL_0), zero,
         nir_bcsel(b, nir_ieq_imm(b, ch, AGX_CHANNEL_1), one,
                   nir_bcsel(b, nir_ieq_imm(b, ch, AGX_CHANNEL_A), border_a,
                             border_rgb)));
   }
   nir_def *border_color = nir_vec(b, swz_comps, 4);

   nir_def *dref = NULL;
   nir_def *cmp_func = NULL;
   if (orig->is_shadow) {
      const int cmp_idx = nir_tex_instr_src_index(orig, nir_tex_src_comparator);
      assert(cmp_idx >= 0);
      dref = nir_f2f32(b, orig->src[cmp_idx].src.ssa);
      nir_def *tex_type = nir_iand_imm(b, nir_ushr_imm(b, tw0, 13), 7u);
      nir_def *is_fixed = nir_ine_imm(b, tex_type, AGX_TEXTURE_TYPE_FLOAT);
      dref = nir_bcsel(b, is_fixed, nir_fsat(b, dref), dref);
      cmp_func = nir_iand_imm(b, nir_ushr_imm(b, sw1, 7), 7u);
   }

   nir_def *eff_red_mode = (!orig->is_shadow && is_float_dest) ? red_mode : NULL;

   nir_def *i_near[3], *oob_near[3];
   nir_def *i0_lin[3], *i1_lin[3], *oob0_lin[3], *oob1_lin[3], *alpha[3];
   for (unsigned a = 0; a < naxes; ++a) {
      nir_def *s = nir_f2f32(b, nir_channel(b, orig_coord, a));
      nir_def *Nf = nir_u2f32(b, size_L[a]);
      nir_def *u_rep = nir_fmul(b, nir_ffract(b, s), Nf);
      nir_def *s_mir =
         nir_fsub(b, s, nir_fmul_imm(b, nir_ffloor(b, nir_fmul_imm(b, s, 0.5f)), 2.0f));
      nir_def *u_mir = nir_fmul(b, s_mir, Nf);
      nir_def *u_clamp =
         nir_fclamp(b, nir_fmul(b, s, Nf), nir_imm_float(b, -16384.0f),
                    nir_imm_float(b, 32768.0f));
      nir_def *u_base = nir_bcsel(
         b, nir_ieq_imm(b, wraps[a], AGX_WRAP_REPEAT), u_rep,
         nir_bcsel(b, nir_ieq_imm(b, wraps[a], AGX_WRAP_MIRRORED_REPEAT),
                   u_mir, u_clamp));

      nir_def *off_i = (active_mask & BITFIELD_BIT(a))
                          ? nir_i2i32(b, nir_channel(b, offset, a))
                          : nir_imm_int(b, 0);
      nir_def *in = nir_iadd(b, nir_f2i32(b, nir_ffloor(b, u_base)), off_i);
      i_near[a] = npot_offset_wrap_coord(b, in, size_L[a], wraps[a], &oob_near[a]);

      if (is_float_dest) {
         nir_def *u_lin = nir_fadd_imm(b, u_base, -0.5f);
         nir_def *fl = nir_ffloor(b, u_lin);
         alpha[a] = nir_fsub(b, u_lin, fl);
         nir_def *i0 = nir_iadd(b, nir_f2i32(b, fl), off_i);
         nir_def *i1 = nir_iadd_imm(b, i0, 1);
         i0_lin[a] =
            npot_offset_wrap_coord(b, i0, size_L[a], wraps[a], &oob0_lin[a]);
         i1_lin[a] =
            npot_offset_wrap_coord(b, i1, size_L[a], wraps[a], &oob1_lin[a]);
      }
   }

   nir_def *color_res;
   nir_def *residency_res = NULL;
   if (!is_float_dest) {
      nir_def *any_oob = nir_imm_false(b);
      for (unsigned a = 0; a < naxes; ++a)
         any_oob = nir_ior(b, any_oob, oob_near[a]);
      npot_offset_txf_tap(b, orig, i_near, layer, L_u32, any_oob, border_color,
                          dref, cmp_func, naxes, ctx, &color_res,
                          &residency_res);
   } else {
      nir_def *mag_lin = nir_ieq_imm(
         b, nir_iand_imm(b, nir_ushr_imm(b, sw0, 23), 3u), AGX_FILTER_LINEAR);
      nir_def *min_lin = nir_ieq_imm(
         b, nir_iand_imm(b, nir_ushr_imm(b, sw0, 25), 3u), AGX_FILTER_LINEAR);
      nir_def *is_linear =
         nir_bcsel(b, nir_fle_imm(b, clamped_lod, 0.0f), mag_lin, min_lin);

      /* Keep a single txf inside a dont_unroll loop (1 iteration for
       * NEAREST, 2^naxes for LINEAR) so cold fractional-clamp code does not
       * inflate instruction count or register pressure on the hot path. */
      nir_def *c0[3], *o0[3];
      for (unsigned a = 0; a < naxes; ++a) {
         c0[a] = nir_bcsel(b, is_linear, i0_lin[a], i_near[a]);
         o0[a] = nir_bcsel(b, is_linear, oob0_lin[a], oob_near[a]);
      }
      nir_def *ntaps =
         nir_bcsel(b, is_linear, nir_imm_int(b, 1u << naxes),
                   nir_imm_int(b, 1));
      nir_variable *idx_var = nir_local_variable_create(
         b->impl, glsl_uint_type(), "npot_txf_idx");
      nir_variable *acc_var = nir_local_variable_create(
         b->impl, glsl_vec_type(color_comps), "npot_txf_acc");
      nir_variable *res_var =
         orig->is_sparse
            ? nir_local_variable_create(b->impl, glsl_uint_type(),
                                        "npot_txf_res")
            : NULL;
      nir_store_var(b, idx_var, nir_imm_int(b, 0), 1);
      nir_store_var(b, acc_var, nir_imm_zero(b, color_comps, 32),
                    BITFIELD_MASK(color_comps));
      if (res_var)
         nir_store_var(b, res_var, nir_imm_int(b, 0), 1);

      nir_loop *loop = nir_push_loop(b);
      loop->control = nir_loop_control_dont_unroll;
      {
         nir_def *t = nir_load_var(b, idx_var);
         nir_def *tc[3];
         nir_def *oob = nir_imm_false(b);
         nir_def *weight = nir_imm_float(b, 1.0f);
         for (unsigned a = 0; a < naxes; ++a) {
            nir_def *hi =
               nir_ine_imm(b, nir_iand_imm(b, t, BITFIELD_BIT(a)), 0);
            tc[a] = nir_bcsel(b, hi, i1_lin[a], c0[a]);
            oob = nir_ior(b, oob, nir_bcsel(b, hi, oob1_lin[a], o0[a]));
            nir_def *aw = nir_bcsel(
               b, is_linear,
               nir_bcsel(b, hi, alpha[a],
                         nir_fsub_imm(b, 1.0f, alpha[a])),
               nir_imm_float(b, 1.0f));
            weight = nir_fmul(b, weight, aw);
         }

         nir_def *tap_val = NULL, *tap_res = NULL;
         npot_offset_txf_tap(b, orig, tc, layer, L_u32, oob, border_color,
                             dref, cmp_func, naxes, ctx, &tap_val, &tap_res);

         nir_def *prev = nir_load_var(b, acc_var);
         nir_def *first = nir_ieq_imm(b, t, 0);
         nir_def *wsum = nir_ffma(b, tap_val, weight, prev);
         nir_def *next_acc = wsum;
         if (eff_red_mode) {
            nir_def *acc_min =
               nir_bcsel(b, first, tap_val, nir_fmin(b, prev, tap_val));
            nir_def *acc_max =
               nir_bcsel(b, first, tap_val, nir_fmax(b, prev, tap_val));
            next_acc = nir_bcsel(
               b, nir_ieq_imm(b, eff_red_mode, AGX_SAMPLER_REDUCTION_MODE_MINIMUM),
               acc_min,
               nir_bcsel(
                  b,
                  nir_ieq_imm(b, eff_red_mode, AGX_SAMPLER_REDUCTION_MODE_MAXIMUM),
                  acc_max, wsum));
         }
         nir_store_var(b, acc_var, next_acc, BITFIELD_MASK(color_comps));
         if (res_var) {
            nir_def *prev_res = nir_load_var(b, res_var);
            nir_store_var(b, res_var, nir_ior(b, prev_res, tap_res), 1);
         }

         nir_def *next_t = nir_iadd_imm(b, t, 1);
         nir_store_var(b, idx_var, next_t, 1);
         nir_push_if(b, nir_uge(b, next_t, ntaps));
         nir_jump(b, nir_jump_break);
         nir_pop_if(b, NULL);
      }
      nir_pop_loop(b, loop);

      color_res = nir_load_var(b, acc_var);
      if (res_var)
         residency_res = nir_load_var(b, res_var);
   }

   if (orig->def.bit_size != 32) {
      if (is_float_dest)
         color_res = nir_f2fN(b, color_res, orig->def.bit_size);
      else if (nir_alu_type_get_base_type(orig->dest_type) == nir_type_int)
         color_res = nir_i2iN(b, color_res, orig->def.bit_size);
      else
         color_res = nir_u2uN(b, color_res, orig->def.bit_size);
   }
   if (!orig->is_sparse)
      return color_res;

   if (orig->def.bit_size != 32)
      residency_res = nir_u2uN(b, residency_res, orig->def.bit_size);
   nir_def *comps[NIR_MAX_VEC_COMPONENTS];
   for (unsigned i = 0; i < color_comps; ++i)
      comps[i] = nir_channel(b, color_res, i);
   comps[color_comps] = residency_res;
   return nir_vec(b, comps, total_comps);
}

static nir_def *
npot_offset_sample_level_ploop_tap(nir_builder *b, nir_tex_instr *orig,
                                   nir_def *orig_coord, nir_def *shifted_coord,
                                   nir_def *offset, nir_def *const size_L[3],
                                   nir_def *L_u32, nir_def *txl_lod,
                                   nir_def *clamped_lod, nir_def *hw_clamps_L,
                                   nir_def *const wraps[3], nir_def *sw0,
                                   nir_def *sw1, nir_def *tw0,
                                   nir_def *red_mode,
                                   nir_def *has_gen10_clamp_1_alt,
                                   unsigned naxes, uint8_t active_mask,
                                   const struct lower_descriptors_ctx *ctx)
{
   nir_if *clamp_if = nir_push_if(b, hw_clamps_L);
   clamp_if->control = nir_selection_control_dont_flatten;
   nir_def *txf_res = npot_offset_txf_level(
      b, orig, orig_coord, offset, size_L, L_u32, clamped_lod, wraps, sw0, sw1,
      tw0, red_mode, has_gen10_clamp_1_alt, naxes, active_mask, false, ctx);

   nir_push_else(b, clamp_if);
   nir_tex_instr *t =
      npot_offset_emit_txl(b, orig, shifted_coord, txl_lod, true, ctx);
   t->backend_flags =
      (t->backend_flags & ~HK_TEXTURE_FLAG_NPOT_OFFSET) |
      HK_TEXTURE_FLAG_NPOT_OFFSET_TXF;
   nir_def *txl_res = &t->def;

   nir_pop_if(b, clamp_if);
   return nir_if_phi(b, txf_res, txl_res);
}

static nir_def *
npot_offset_blend_levels(nir_builder *b, const nir_tex_instr *tex, nir_def *r0,
                         nir_def *r1, nir_def *frac_dl, nir_def *is_red_min,
                         nir_def *is_red_max,
                         const struct lower_descriptors_ctx *ctx)
{
   const unsigned total_comps = tex->def.num_components;
   const unsigned color_comps = tex->is_sparse ? total_comps - 1 : total_comps;

   nir_def *c0 = nir_f2f32(b, nir_trim_vector(b, r0, color_comps));
   nir_def *c1 = nir_f2f32(b, nir_trim_vector(b, r1, color_comps));
   nir_def *blended =
      nir_fadd(b, c0, nir_fmul(b, nir_fsub(b, c1, c0), frac_dl));

   if (!tex->is_shadow && is_red_min) {
      blended = nir_bcsel(
         b, is_red_min, nir_fmin(b, c0, c1),
         nir_bcsel(b, is_red_max, nir_fmax(b, c0, c1), blended));
   }

   if (tex->def.bit_size != 32)
      blended = nir_f2fN(b, blended, tex->def.bit_size);

   if (!tex->is_sparse)
      return blended;

   /* AGX_RESIDENT is 0 (bit 0 clear); OR across both taps so any non-resident
    * tap marks the blended result non-resident. */
   nir_def *residency =
      nir_ior(b, nir_channel(b, r0, color_comps),
              nir_channel(b, r1, color_comps));
   nir_def *comps[NIR_MAX_VEC_COMPONENTS];
   for (unsigned i = 0; i < color_comps; ++i)
      comps[i] = nir_channel(b, blended, i);
   comps[color_comps] = residency;
   return nir_vec(b, comps, total_comps);
}

static bool
npot_offset_deref_is_uniform(nir_builder *b, nir_deref_instr *deref)
{
   uint32_t set, binding;
   nir_def *index;
   get_resource_deref_binding(b, deref, &set, &binding, &index);
   return is_uniform_desc_index(nir_get_scalar(index, 0), 8);
}

struct npot_desc_group {
   nir_deref_instr *texture;
   nir_deref_instr *sampler;
   uint32_t plane;
   unsigned naxes;
   uint8_t union_mask_mip;
   uint8_t union_mask_tg4;
   nir_tex_instr *first_tex;
   nir_cf_node *first_anchor_if;

   struct hk_sampled_image_descriptor_layout native;
   uint64_t plane_offset_B;
   nir_def *img_size[3];
   nir_def *first_level;
   nir_def *last_level;
   nir_def *tw0;
   nir_def *sw0;
   nir_def *sw1;
   nir_def *red_mode;
   nir_def *is_red_min;
   nir_def *is_red_max;
   nir_def *has_gen10_clamp_1_alt;
   nir_def *wraps[3];
   nir_def *view_size0[3];
   nir_def *rcp_view_size0[3];
   nir_def *axis_npot_wrap[3];
   nir_def *needs_fix_mip;
   nir_def *needs_fix_tg4;
};

struct npot_lod_vals {
   nir_def *scaled_dx;
   nir_def *scaled_dy;
   nir_def *clamped;
   nir_def *L0;
   nir_def *L1;
   nir_def *frac_dl;
   nir_def *need_L1;
   nir_def *size_L0[3];
   nir_def *size_L1[3];
   nir_def *rcp_L0[3];
   nir_def *rcp_L1[3];
   nir_def *any_bug;
   nir_def *single_lod;
   nir_def *hw_clamps_L0;
   nir_def *hw_clamps_L1;
   nir_def *hw_clamps_any;
};

struct npot_lookup_group {
   unsigned desc_idx;
   nir_texop op;
   enum glsl_sampler_dim sampler_dim;
   bool is_array;
   bool bias_already_applied;
   bool any_float_dest;
   bool any_non_uniform;
   bool any_clamp_0;
   bool any_normal;
   uint8_t union_mask;
   unsigned tap_count;
   nir_def *orig_coord;
   nir_def *lod_or_bias;
   nir_def *ddx;
   nir_def *ddy;
   nir_def *min_lod;
   nir_tex_instr *first_tex;
   nir_cf_node *first_anchor_if;

   bool header_emitted;
   struct npot_lod_vals vals;
};

struct npot_candidate {
   nir_tex_instr *tex;
   nir_cf_node *anchor_if;
   bool is_clamp_0;
   uint8_t active_mask;
   unsigned naxes;
   unsigned desc_idx;
   unsigned lookup_idx;
};

static nir_def *
tex_src_ssa_or_null(const nir_tex_instr *tex, nir_tex_src_type type)
{
   const int idx = nir_tex_instr_src_index(tex, type);
   return idx >= 0 ? tex->src[idx].src.ssa : NULL;
}

static bool
npot_deref_same(const nir_deref_instr *a, const nir_deref_instr *b)
{
   return a == b || (a->deref_type == nir_deref_type_var &&
                     b->deref_type == nir_deref_type_var && a->var == b->var);
}

static bool
npot_def_in_if(const nir_def *def, nir_if *nif)
{
   if (!def)
      return false;
   const nir_block *blk = nir_def_instr(def)->block;
   return blk == nir_if_first_then_block(nif) ||
          blk == nir_if_first_else_block(nif);
}

static void
npot_emit_desc_group(nir_builder *b, struct npot_desc_group *d,
                     const struct lower_descriptors_ctx *ctx)
{
   b->cursor = d->first_anchor_if ? nir_before_cf_node(d->first_anchor_if)
                                  : nir_before_instr(&d->first_tex->instr);
   if (d->first_anchor_if) {
      nir_if *nif = nir_cf_node_as_if(d->first_anchor_if);
      if (npot_def_in_if(&d->texture->def, nif)) {
         assert(d->texture->deref_type == nir_deref_type_var);
         d->texture = nir_build_deref_var(b, d->texture->var);
      }
      if (npot_def_in_if(&d->sampler->def, nif)) {
         assert(d->sampler->deref_type == nir_deref_type_var);
         d->sampler = nir_build_deref_var(b, d->sampler->var);
      }
   }
   d->native = hk_sampled_image_descriptor_layout(ctx->descriptor_generation);
   assert(d->native.stride);
   d->plane_offset_B = d->plane * d->native.stride;

   npot_offset_load_tex_dims(b, d->texture, d->plane_offset_B, &d->native,
                             d->naxes, ctx, d->img_size, &d->first_level,
                             &d->last_level, &d->tw0);
   npot_offset_load_sampler_words(b, d->sampler, d->plane_offset_B, &d->native,
                                  ctx, &d->sw0, &d->sw1);

   if (ctx->descriptor_generation == 10) {
      d->red_mode = nir_iand_imm(b, nir_ushr_imm(b, d->sw1, 7), 3u);
   } else {
      /* Descriptor generations 7-9 emulate VK_EXT_sampler_filter_minmax via
       * sw.scaled_conversion bits 12..13. Read as the upper half of the aligned
       * 32-bit word at min_lod_uint16 to avoid the narrow 16-bit load hazard
       * on G17P (matching hk_nir_lower_sampler_minmax.c). */
      static_assert(
         offsetof(struct hk_sampled_image_descriptor_sw, scaled_conversion) ==
            offsetof(struct hk_sampled_image_descriptor_sw, min_lod_uint16) + 2,
         "min_lod_uint16 and scaled_conversion must be adjacent");
      static_assert((HK_SAMPLER_REDUCTION_MODE_MIN >>
                     HK_SAMPLER_REDUCTION_MODE_SHIFT) ==
                       AGX_SAMPLER_REDUCTION_MODE_MINIMUM &&
                    (HK_SAMPLER_REDUCTION_MODE_MAX >>
                     HK_SAMPLER_REDUCTION_MODE_SHIFT) ==
                       AGX_SAMPLER_REDUCTION_MODE_MAXIMUM,
                    "emulated reduction mode values match AGX enum");
      nir_def *sc_pair = load_resource_deref_desc(
         b, 1, 32, d->sampler, d->plane_offset_B + d->native.min_lod_uint, ctx);
      d->red_mode = nir_iand_imm(
         b, nir_ushr_imm(b, sc_pair, 16 + HK_SAMPLER_REDUCTION_MODE_SHIFT), 3u);
   }
   d->is_red_min =
      nir_ieq_imm(b, d->red_mode, AGX_SAMPLER_REDUCTION_MODE_MINIMUM);
   d->is_red_max =
      nir_ieq_imm(b, d->red_mode, AGX_SAMPLER_REDUCTION_MODE_MAXIMUM);

   if (ctx->gen10_alt_border) {
      nir_def *alt_flags = load_resource_deref_desc(
         b, 1, 16, d->sampler,
         d->plane_offset_B + d->native.clamp_0_sampler_index, ctx);
      d->has_gen10_clamp_1_alt = nir_ieq_imm(
         b, nir_iand_imm(b, alt_flags, 0x8000u | HK_BORDER_CLAMP_1_ALT_BIT),
         HK_BORDER_CLAMP_1_ALT_BIT);
   }

   d->wraps[0] = nir_ushr_imm(b, d->sw0, 29);
   d->wraps[1] = nir_iand_imm(b, d->sw1, 7u);
   d->wraps[2] = nir_iand_imm(b, nir_ushr_imm(b, d->sw1, 3), 7u);
   nir_def *not_pixel_coords =
      nir_ieq_imm(b, nir_iand_imm(b, d->sw1, BITFIELD_BIT(6)), 0);

   const uint8_t all_axes = d->union_mask_mip | d->union_mask_tg4;
   d->needs_fix_mip = nir_imm_false(b);
   d->needs_fix_tg4 = nir_imm_false(b);
   for (unsigned a = 0; a < d->naxes; ++a) {
      d->view_size0[a] = nir_umax(b, nir_ushr(b, d->img_size[a], d->first_level),
                                  nir_imm_int(b, 1));
      if (d->union_mask_tg4 & BITFIELD_BIT(a))
         d->rcp_view_size0[a] = nir_frcp(b, nir_u2f32(b, d->view_size0[a]));
      if (!(all_axes & BITFIELD_BIT(a))) {
         d->axis_npot_wrap[a] = nir_imm_false(b);
         continue;
      }

      nir_def *is_npot = nir_ine_imm(
         b, nir_iand(b, d->img_size[a], nir_iadd_imm(b, d->img_size[a], -1)), 0);
      nir_def *wrap_hit = nir_ine_imm(
         b,
         nir_iand_imm(
            b, nir_ushr(b, nir_imm_int(b, HK_NPOT_OFFSET_WRAP_MASK), d->wraps[a]),
            1u),
         0);
      d->axis_npot_wrap[a] =
         nir_iand(b, not_pixel_coords, nir_iand(b, is_npot, wrap_hit));

      if (d->union_mask_tg4 & BITFIELD_BIT(a)) {
         nir_def *range_tg4 =
            nir_ult_imm(b, nir_iadd_imm(b, d->view_size0[a], -2), 6u);
         d->needs_fix_tg4 =
            nir_ior(b, d->needs_fix_tg4,
                    nir_iand(b, d->axis_npot_wrap[a], range_tg4));
      }
      if (d->union_mask_mip & BITFIELD_BIT(a)) {
         nir_def *view_size_last = nir_umax(
            b, nir_ushr(b, d->img_size[a], d->last_level), nir_imm_int(b, 1));
         nir_def *range_mip =
            nir_iand(b, nir_uge_imm(b, d->view_size0[a], 2u),
                     nir_ule_imm(b, view_size_last, 7u));
         d->needs_fix_mip =
            nir_ior(b, d->needs_fix_mip,
                    nir_iand(b, d->axis_npot_wrap[a], range_mip));
      }
   }
}

static void
npot_compute_lod_vals(nir_builder *b, const struct npot_desc_group *d,
                      const struct npot_lookup_group *g, nir_def *hoisted_dx,
                      nir_def *hoisted_dy,
                      const struct lower_descriptors_ctx *ctx,
                      struct npot_lod_vals *v)
{
   memset(v, 0, sizeof(*v));
   const unsigned naxes = d->naxes;
   const bool frag_deriv = b->shader->info.stage == MESA_SHADER_FRAGMENT;
   const bool compute_deriv =
      mesa_shader_stage_uses_workgroup(b->shader->info.stage) &&
      b->shader->info.derivative_group != DERIVATIVE_GROUP_NONE;

   nir_def *vs0[3] = {d->view_size0[0], d->view_size0[1], d->view_size0[2]};
   nir_def *view_size0_f = nir_u2f32(b, nir_vec(b, vs0, naxes));
   nir_def *log2_max_aniso =
      nir_u2f32(b, nir_iand_imm(b, nir_ushr_imm(b, d->sw0, 20), 7u));
   nir_def *lambda;

   nir_def *deriv_dx = NULL, *deriv_dy = NULL, *total_bias = NULL;
   if (g->op == nir_texop_txl) {
      lambda = g->lod_or_bias ? nir_f2f32(b, g->lod_or_bias)
                              : nir_imm_float(b, 0.0f);
   } else if (g->op == nir_texop_txd) {
      nir_def *dx = nir_f2f32(b, nir_trim_vector(b, g->ddx, naxes));
      nir_def *dy = nir_f2f32(b, nir_trim_vector(b, g->ddy, naxes));
      nir_def *sx = nir_fmul(b, dx, view_size0_f);
      nir_def *sy = nir_fmul(b, dy, view_size0_f);
      nir_def *len2_x = nir_fdot(b, sx, sx);
      nir_def *len2_y = nir_fdot(b, sy, sy);
      nir_def *lambda_max =
         nir_fmul_imm(b, nir_flog2(b, nir_fmax(b, len2_x, len2_y)), 0.5f);
      nir_def *lambda_min =
         nir_fmul_imm(b, nir_flog2(b, nir_fmin(b, len2_x, len2_y)), 0.5f);
      lambda = nir_fmax(b, lambda_min, nir_fsub(b, lambda_max, log2_max_aniso));
   } else {
      if (frag_deriv || compute_deriv) {
         deriv_dx = hoisted_dx;
         deriv_dy = hoisted_dy;
         if (!deriv_dx) {
            nir_def *c_spatial =
               nir_f2f32(b, nir_trim_vector(b, g->orig_coord, naxes));
            deriv_dx = frag_deriv ? nir_ddx(b, c_spatial)
                                  : agx_nir_quad_ddx(b, c_spatial);
            deriv_dy = frag_deriv ? nir_ddy(b, c_spatial)
                                  : agx_nir_quad_ddy(b, c_spatial);
         }
         nir_def *sx = nir_fmul(b, deriv_dx, view_size0_f);
         nir_def *sy = nir_fmul(b, deriv_dy, view_size0_f);
         nir_def *len2_x = nir_fdot(b, sx, sx);
         nir_def *len2_y = nir_fdot(b, sy, sy);
         nir_def *lambda_max =
            nir_fmul_imm(b, nir_flog2(b, nir_fmax(b, len2_x, len2_y)), 0.5f);
         nir_def *lambda_min =
            nir_fmul_imm(b, nir_flog2(b, nir_fmin(b, len2_x, len2_y)), 0.5f);
         lambda =
            nir_fmax(b, lambda_min, nir_fsub(b, lambda_max, log2_max_aniso));
      } else {
         lambda = nir_imm_float(b, 0.0f);
      }

      if (g->op == nir_texop_txb && g->lod_or_bias) {
         nir_def *sbias = nir_f2f32(b, g->lod_or_bias);
         lambda = nir_fadd(b, lambda, sbias);
         total_bias = sbias;
      }
   }

   if (!g->bias_already_applied) {
      nir_def *api_bias;
      if (ctx->sampler_has_lod_bias &&
          (ctx->descriptor_generation == 9 ||
           ctx->descriptor_generation == 10)) {
         api_bias = load_resource_deref_desc(
            b, 1, 32, d->sampler,
            d->plane_offset_B + d->native.sampler +
               offsetof(struct hk_sampled_image_descriptor_sw, g17p.lod_bias),
            ctx);
      } else {
         api_bias = nir_f2f32(
            b, load_resource_deref_desc(
                  b, 1, 16, d->sampler, d->plane_offset_B + d->native.lod_bias,
                  ctx));
      }
      lambda = nir_fadd(b, lambda, api_bias);
      total_bias = total_bias ? nir_fadd(b, total_bias, api_bias) : api_bias;
   }

   if (deriv_dx) {
      if (total_bias) {
         nir_def *scale = nir_fexp2(
            b, nir_fclamp(b, total_bias, nir_imm_float(b, -16.0f),
                          nir_imm_float(b, 16.0f)));
         v->scaled_dx = nir_fmul(b, deriv_dx, scale);
         v->scaled_dy = nir_fmul(b, deriv_dy, scale);
      } else {
         v->scaled_dx = deriv_dx;
         v->scaled_dy = deriv_dy;
      }
   }

   nir_def *min_lod_raw = nir_iand_imm(b, d->sw0, 0x3ffu);
   nir_def *max_lod_raw = nir_iand_imm(b, nir_ushr_imm(b, d->sw0, 10), 0x3ffu);
   nir_def *min_lod = nir_fmul_imm(b, nir_u2f32(b, min_lod_raw), 1.0 / 64.0);
   nir_def *max_lod = nir_fmul_imm(b, nir_u2f32(b, max_lod_raw), 1.0 / 64.0);
   nir_def *mip_filter = nir_iand_imm(b, nir_ushr_imm(b, d->sw0, 27), 3u);

   nir_def *clamped = nir_fclamp(b, lambda, min_lod, max_lod);
   if (g->min_lod)
      clamped = nir_fmax(b, clamped, nir_f2f32(b, g->min_lod));
   nir_def *view_min_lod = nir_f2f32(
      b, load_resource_deref_desc(
            b, 1, 16, d->texture, d->plane_offset_B + d->native.min_lod, ctx));
   clamped = nir_fmax(b, clamped, view_min_lod);
   v->clamped = clamped;

   nir_def *max_level_i = nir_bcsel(
      b, nir_uge(b, d->last_level, d->first_level),
      nir_isub(b, d->last_level, d->first_level), nir_imm_int(b, 0));
   nir_def *max_level_f = nir_u2f32(b, max_level_i);

   nir_def *is_mip_none = nir_ieq_imm(b, mip_filter, AGX_MIP_FILTER_NONE);
   nir_def *is_mip_linear = nir_ieq_imm(b, mip_filter, AGX_MIP_FILTER_LINEAR);

   nir_def *dl = nir_fclamp(b, clamped, nir_imm_float(b, 0.0f), max_level_f);
   nir_def *fl = nir_ffloor(b, dl);
   nir_def *L0_lin = nir_f2u32(b, fl);
   v->frac_dl = nir_fsub(b, dl, fl);

   nir_def *nearest =
      nir_fadd_imm(b, nir_fceil(b, nir_fadd_imm(b, clamped, 0.5f)), -1.0f);
   nir_def *L0_near = nir_f2u32(
      b, nir_fclamp(b, nearest, nir_imm_float(b, 0.0f), max_level_f));

   v->L0 = nir_bcsel(b, is_mip_none, nir_imm_int(b, 0),
                     nir_bcsel(b, is_mip_linear, L0_lin, L0_near));
   v->L1 = nir_umin(b, nir_iadd_imm(b, v->L0, 1), max_level_i);
   v->need_L1 =
      g->any_float_dest
         ? nir_iand(b, is_mip_linear,
                    nir_iand(b, nir_ult(b, v->L0, max_level_i),
                             nir_fgt_imm(b, v->frac_dl, 0.0f)))
         : nir_imm_false(b);

   nir_def *any_bug_L0 = nir_imm_false(b);
   nir_def *any_bug_L1 = nir_imm_false(b);
   for (unsigned a = 0; a < naxes; ++a) {
      v->size_L0[a] =
         nir_umax(b, nir_ushr(b, d->view_size0[a], v->L0), nir_imm_int(b, 1));
      v->size_L1[a] =
         nir_umax(b, nir_ushr(b, d->view_size0[a], v->L1), nir_imm_int(b, 1));
      if (g->union_mask & BITFIELD_BIT(a)) {
         v->rcp_L0[a] = nir_frcp(b, nir_u2f32(b, v->size_L0[a]));
         if (g->any_float_dest)
            v->rcp_L1[a] = nir_frcp(b, nir_u2f32(b, v->size_L1[a]));
         nir_def *b0 = nir_iand(
            b, d->axis_npot_wrap[a],
            nir_ult_imm(b, nir_iadd_imm(b, v->size_L0[a], -2), 6u));
         nir_def *b1 = nir_iand(
            b, d->axis_npot_wrap[a],
            nir_ult_imm(b, nir_iadd_imm(b, v->size_L1[a], -2), 6u));
         any_bug_L0 = nir_ior(b, any_bug_L0, b0);
         any_bug_L1 = nir_ior(b, any_bug_L1, b1);
      }
   }
   v->any_bug = nir_ior(b, any_bug_L0, nir_iand(b, v->need_L1, any_bug_L1));

   /* Pass clamped directly for magnification or level 0 so mag/min filter
    * switchover is preserved; pass exact integer L0 above level 0 so 5:6 LOD
    * quantization at half-integers cannot disagree with size_L0. */
   v->single_lod = nir_bcsel(
      b, nir_ior(b, nir_fle_imm(b, clamped, 0.0f), nir_ieq_imm(b, v->L0, 0)),
      clamped, nir_u2f32(b, v->L0));

   nir_def *L0_fixed = nir_ishl_imm(b, v->L0, 6);
   nir_def *L1_fixed = nir_ishl_imm(b, v->L1, 6);
   nir_def *not_mip_none = nir_inot(b, is_mip_none);
   v->hw_clamps_L0 = nir_iand(
      b, not_mip_none,
      nir_ior(b, nir_ult(b, L0_fixed, min_lod_raw),
              nir_ult(b, max_lod_raw, L0_fixed)));
   v->hw_clamps_L1 = nir_iand(
      b, not_mip_none,
      nir_ior(b, nir_ult(b, L1_fixed, min_lod_raw),
              nir_ult(b, max_lod_raw, L1_fixed)));
   v->hw_clamps_any =
      nir_ior(b, v->hw_clamps_L0, nir_iand(b, v->need_L1, v->hw_clamps_L1));
}

static nir_def *
npot_fallback_like(nir_builder *b, const nir_def *val, bool safe_zero)
{
   if (!val)
      return NULL;
   return safe_zero ? nir_imm_zero(b, val->num_components, val->bit_size)
                    : nir_undef(b, val->num_components, val->bit_size);
}

static nir_def *
npot_if_phi_opt(nir_builder *b, nir_def *then_val, nir_def *else_val)
{
   return then_val ? nir_if_phi(b, then_val, else_val) : NULL;
}

static void
npot_emit_shared_lookup_header(nir_builder *b, const struct npot_desc_group *d,
                               struct npot_lookup_group *g,
                               const struct lower_descriptors_ctx *ctx)
{
   b->cursor = g->first_anchor_if ? nir_before_cf_node(g->first_anchor_if)
                                  : nir_before_instr(&g->first_tex->instr);
   const bool implicit_deriv =
      g->op == nir_texop_tex || g->op == nir_texop_txb;
   const bool frag_deriv = b->shader->info.stage == MESA_SHADER_FRAGMENT;
   const bool compute_deriv =
      mesa_shader_stage_uses_workgroup(b->shader->info.stage) &&
      b->shader->info.derivative_group != DERIVATIVE_GROUP_NONE;
   const bool branchless_only = g->any_clamp_0 && !g->any_normal;
   const bool hoist_deriv =
      implicit_deriv && (frag_deriv || compute_deriv) &&
      (branchless_only || g->any_non_uniform ||
       !npot_offset_deref_is_uniform(b, d->texture) ||
       !npot_offset_deref_is_uniform(b, d->sampler));

   nir_def *hoisted_dx = NULL, *hoisted_dy = NULL;
   if (hoist_deriv) {
      nir_def *c_spatial =
         nir_f2f32(b, nir_trim_vector(b, g->orig_coord, d->naxes));
      hoisted_dx =
         frag_deriv ? nir_ddx(b, c_spatial) : agx_nir_quad_ddx(b, c_spatial);
      hoisted_dy =
         frag_deriv ? nir_ddy(b, c_spatial) : agx_nir_quad_ddy(b, c_spatial);
   }

   if (branchless_only) {
      npot_compute_lod_vals(b, d, g, hoisted_dx, hoisted_dy, ctx, &g->vals);
      g->header_emitted = true;
      return;
   }

   nir_if *hdr_if = nir_push_if(b, d->needs_fix_mip);
   hdr_if->control = nir_selection_control_dont_flatten;
   struct npot_lod_vals tv;
   npot_compute_lod_vals(b, d, g, hoisted_dx, hoisted_dy, ctx, &tv);

   nir_push_else(b, hdr_if);
   const bool z = g->any_clamp_0;
   struct npot_lod_vals ev = {
      .scaled_dx = npot_fallback_like(b, tv.scaled_dx, z),
      .scaled_dy = npot_fallback_like(b, tv.scaled_dy, z),
      .clamped = npot_fallback_like(b, tv.clamped, z),
      .L0 = npot_fallback_like(b, tv.L0, z),
      .L1 = npot_fallback_like(b, tv.L1, z),
      .frac_dl = npot_fallback_like(b, tv.frac_dl, z),
      .need_L1 = z ? nir_imm_false(b) : nir_undef(b, 1, 1),
      .any_bug = nir_imm_false(b),
      .single_lod = npot_fallback_like(b, tv.single_lod, z),
      .hw_clamps_L0 = z ? nir_imm_false(b) : nir_undef(b, 1, 1),
      .hw_clamps_L1 = z ? nir_imm_false(b) : nir_undef(b, 1, 1),
      .hw_clamps_any = z ? nir_imm_false(b) : nir_undef(b, 1, 1),
   };
   for (unsigned a = 0; a < d->naxes; ++a) {
      ev.size_L0[a] = npot_fallback_like(b, tv.size_L0[a], z);
      ev.size_L1[a] = npot_fallback_like(b, tv.size_L1[a], z);
      ev.rcp_L0[a] = npot_fallback_like(b, tv.rcp_L0[a], z);
      ev.rcp_L1[a] = npot_fallback_like(b, tv.rcp_L1[a], z);
   }
   nir_pop_if(b, hdr_if);

   struct npot_lod_vals *v = &g->vals;
   v->scaled_dx = npot_if_phi_opt(b, tv.scaled_dx, ev.scaled_dx);
   v->scaled_dy = npot_if_phi_opt(b, tv.scaled_dy, ev.scaled_dy);
   v->clamped = npot_if_phi_opt(b, tv.clamped, ev.clamped);
   v->L0 = npot_if_phi_opt(b, tv.L0, ev.L0);
   v->L1 = npot_if_phi_opt(b, tv.L1, ev.L1);
   v->frac_dl = npot_if_phi_opt(b, tv.frac_dl, ev.frac_dl);
   v->need_L1 = npot_if_phi_opt(b, tv.need_L1, ev.need_L1);
   for (unsigned a = 0; a < d->naxes; ++a) {
      v->size_L0[a] = npot_if_phi_opt(b, tv.size_L0[a], ev.size_L0[a]);
      v->size_L1[a] = npot_if_phi_opt(b, tv.size_L1[a], ev.size_L1[a]);
      v->rcp_L0[a] = npot_if_phi_opt(b, tv.rcp_L0[a], ev.rcp_L0[a]);
      v->rcp_L1[a] = npot_if_phi_opt(b, tv.rcp_L1[a], ev.rcp_L1[a]);
   }
   v->any_bug = nir_if_phi(b, tv.any_bug, ev.any_bug);
   v->single_lod = npot_if_phi_opt(b, tv.single_lod, ev.single_lod);
   v->hw_clamps_L0 = npot_if_phi_opt(b, tv.hw_clamps_L0, ev.hw_clamps_L0);
   v->hw_clamps_L1 = npot_if_phi_opt(b, tv.hw_clamps_L1, ev.hw_clamps_L1);
   v->hw_clamps_any = npot_if_phi_opt(b, tv.hw_clamps_any, ev.hw_clamps_any);
   g->header_emitted = true;
}

static nir_def *
npot_emit_frac_lod_ploop(nir_builder *b, nir_tex_instr *tex,
                         const struct npot_desc_group *d,
                         const struct npot_lod_vals *v, nir_def *orig_coord,
                         nir_def *offset, uint8_t active_mask,
                         const struct lower_descriptors_ctx *ctx)
{
   const bool is_float_dest =
      nir_alu_type_get_base_type(tex->dest_type) == nir_type_float;
   if (!is_float_dest) {
      return npot_offset_txf_level(
         b, tex, orig_coord, offset, v->size_L0, v->L0, v->clamped, d->wraps,
         d->sw0, d->sw1, d->tw0, d->red_mode, d->has_gen10_clamp_1_alt,
         d->naxes, active_mask, false, ctx);
   }

   const unsigned total_comps = tex->def.num_components;
   const unsigned color_comps = tex->is_sparse ? total_comps - 1 : total_comps;
   nir_def *pass_count =
      nir_bcsel(b, v->need_L1, nir_imm_int(b, 2), nir_imm_int(b, 1));
   nir_def *lod0_txl =
      nir_bcsel(b, v->need_L1, nir_u2f32(b, v->L0), v->single_lod);

   nir_variable *pass_var =
      nir_local_variable_create(b->impl, glsl_uint_type(), "npot_pass");
   nir_variable *r0_col_var = nir_local_variable_create(
      b->impl, glsl_vec_type(color_comps), "npot_r0_col");
   nir_variable *r1_col_var = nir_local_variable_create(
      b->impl, glsl_vec_type(color_comps), "npot_r1_col");
   nir_variable *r0_res_var =
      tex->is_sparse
         ? nir_local_variable_create(b->impl, glsl_uint_type(), "npot_r0_res")
         : NULL;
   nir_variable *r1_res_var =
      tex->is_sparse
         ? nir_local_variable_create(b->impl, glsl_uint_type(), "npot_r1_res")
         : NULL;
   nir_store_var(b, pass_var, nir_imm_int(b, 0), 1);
   nir_store_var(b, r0_col_var, nir_imm_zero(b, color_comps, 32),
                 BITFIELD_MASK(color_comps));
   nir_store_var(b, r1_col_var, nir_imm_zero(b, color_comps, 32),
                 BITFIELD_MASK(color_comps));
   if (tex->is_sparse) {
      nir_store_var(b, r0_res_var, nir_imm_int(b, 0), 1);
      nir_store_var(b, r1_res_var, nir_imm_int(b, 0), 1);
   }

   nir_loop *ploop = nir_push_loop(b);
   ploop->control = nir_loop_control_dont_unroll;
   {
      nir_def *p = nir_load_var(b, pass_var);
      nir_def *is_p1 = nir_ine_imm(b, p, 0);
      nir_def *cur_L = nir_bcsel(b, is_p1, v->L1, v->L0);
      nir_def *cur_txl_lod = nir_bcsel(b, is_p1, nir_u2f32(b, v->L1), lod0_txl);
      nir_def *cur_hw_clamps =
         nir_bcsel(b, is_p1, v->hw_clamps_L1, v->hw_clamps_L0);
      nir_def *cur_size[3], *cur_rcp[3];
      for (unsigned a = 0; a < d->naxes; ++a) {
         cur_size[a] = nir_bcsel(b, is_p1, v->size_L1[a], v->size_L0[a]);
         if (active_mask & BITFIELD_BIT(a))
            cur_rcp[a] = nir_bcsel(b, is_p1, v->rcp_L1[a], v->rcp_L0[a]);
      }
      nir_def *cur_coord = npot_offset_shift_coord_rcp(
         b, orig_coord, offset, cur_rcp, d->naxes, active_mask);

      nir_def *cur_val = npot_offset_sample_level_ploop_tap(
         b, tex, orig_coord, cur_coord, offset, cur_size, cur_L, cur_txl_lod,
         v->clamped, cur_hw_clamps, d->wraps, d->sw0, d->sw1, d->tw0,
         d->red_mode, d->has_gen10_clamp_1_alt, d->naxes, active_mask, ctx);
      nir_def *cur_col =
         nir_f2f32(b, nir_trim_vector(b, cur_val, color_comps));
      nir_def *prev_r0 = nir_load_var(b, r0_col_var);
      nir_def *prev_r1 = nir_load_var(b, r1_col_var);
      nir_store_var(b, r0_col_var, nir_bcsel(b, is_p1, prev_r0, cur_col),
                    BITFIELD_MASK(color_comps));
      nir_store_var(b, r1_col_var, nir_bcsel(b, is_p1, cur_col, prev_r1),
                    BITFIELD_MASK(color_comps));
      if (tex->is_sparse) {
         nir_def *cur_res = nir_u2u32(b, nir_channel(b, cur_val, color_comps));
         nir_def *prev_res0 = nir_load_var(b, r0_res_var);
         nir_def *prev_res1 = nir_load_var(b, r1_res_var);
         nir_store_var(b, r0_res_var, nir_bcsel(b, is_p1, prev_res0, cur_res),
                       1);
         nir_store_var(b, r1_res_var, nir_bcsel(b, is_p1, cur_res, prev_res1),
                       1);
      }

      nir_def *next_p = nir_iadd_imm(b, p, 1);
      nir_store_var(b, pass_var, next_p, 1);
      nir_push_if(b, nir_uge(b, next_p, pass_count));
      nir_jump(b, nir_jump_break);
      nir_pop_if(b, NULL);
   }
   nir_pop_loop(b, ploop);

   nir_def *c0 = nir_load_var(b, r0_col_var);
   nir_def *c1 = nir_load_var(b, r1_col_var);
   nir_def *blended =
      nir_fadd(b, c0, nir_fmul(b, nir_fsub(b, c1, c0), v->frac_dl));
   if (!tex->is_shadow && d->is_red_min) {
      blended = nir_bcsel(
         b, d->is_red_min, nir_fmin(b, c0, c1),
         nir_bcsel(b, d->is_red_max, nir_fmax(b, c0, c1), blended));
   }
   nir_def *col = nir_bcsel(b, v->need_L1, blended, c0);
   if (tex->def.bit_size != 32)
      col = nir_f2fN(b, col, tex->def.bit_size);
   if (!tex->is_sparse)
      return col;

   nir_def *res0 = nir_load_var(b, r0_res_var);
   nir_def *res1 = nir_load_var(b, r1_res_var);
   nir_def *res = nir_bcsel(b, v->need_L1, nir_ior(b, res0, res1), res0);
   if (tex->def.bit_size != 32)
      res = nir_u2uN(b, res, tex->def.bit_size);
   nir_def *comps[NIR_MAX_VEC_COMPONENTS];
   for (unsigned i = 0; i < color_comps; ++i)
      comps[i] = nir_channel(b, col, i);
   comps[color_comps] = res;
   return nir_vec(b, comps, total_comps);
}

static nir_def *
npot_emit_fast_txl_body(nir_builder *b, nir_tex_instr *tex,
                        const struct npot_desc_group *d,
                        const struct npot_lod_vals *v, nir_def *orig_coord,
                        nir_def *offset, uint8_t active_mask,
                        const struct lower_descriptors_ctx *ctx)
{
   const bool is_float_dest =
      nir_alu_type_get_base_type(tex->dest_type) == nir_type_float;
   nir_def *coord0 = npot_offset_shift_coord_rcp(b, orig_coord, offset,
                                                 v->rcp_L0, d->naxes,
                                                 active_mask);
   nir_def *lod0 =
      is_float_dest ? nir_bcsel(b, v->need_L1, nir_u2f32(b, v->L0),
                                v->single_lod)
                    : v->single_lod;
   nir_tex_instr *t0 = npot_offset_emit_txl(b, tex, coord0, lod0, true, ctx);
   if (!is_float_dest)
      return &t0->def;

   nir_if *l1_if = nir_push_if(b, v->need_L1);
   l1_if->control = nir_selection_control_dont_flatten;
   nir_def *coord1 = npot_offset_shift_coord_rcp(b, orig_coord, offset,
                                                 v->rcp_L1, d->naxes,
                                                 active_mask);
   nir_tex_instr *t1 =
      npot_offset_emit_txl(b, tex, coord1, nir_u2f32(b, v->L1), true, ctx);
   nir_def *blended =
      npot_offset_blend_levels(b, tex, &t0->def, &t1->def, v->frac_dl,
                               d->is_red_min, d->is_red_max, ctx);
   nir_pop_if(b, l1_if);
   return nir_if_phi(b, blended, &t0->def);
}

static nir_def *
npot_emit_fixed_mip_tap(nir_builder *b, nir_tex_instr *tex,
                        const struct npot_desc_group *d,
                        const struct npot_lod_vals *v, nir_def *orig_coord,
                        nir_def *offset, uint8_t active_mask,
                        const struct lower_descriptors_ctx *ctx)
{
   /* Separate the cold fractional-minLod/maxLod txf fallback cleanly from the
    * loop-free txl path so hk_nir_prune_npot_offset() can drop txf in one step
    * when no fractional-LOD linear repeat sampler exists on the device. */
   nir_if *clamp_if = nir_push_if(b, v->hw_clamps_any);
   clamp_if->control = nir_selection_control_dont_flatten;
   nir_def *frac_res = npot_emit_frac_lod_ploop(b, tex, d, v, orig_coord,
                                                offset, active_mask, ctx);

   nir_push_else(b, clamp_if);
   nir_def *fast_res = npot_emit_fast_txl_body(b, tex, d, v, orig_coord, offset,
                                               active_mask, ctx);

   nir_pop_if(b, clamp_if);
   return nir_if_phi(b, frac_res, fast_res);
}

static void
npot_lower_candidate(nir_builder *b, const struct npot_candidate *cand,
                     const struct npot_desc_group *d,
                     struct npot_lookup_group *g,
                     const struct lower_descriptors_ctx *ctx)
{
   nir_tex_instr *tex = cand->tex;
   const uint8_t active_mask = cand->active_mask;
   const int coord_idx = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   const int off_idx = nir_tex_instr_src_index(tex, nir_tex_src_offset);
   nir_def *orig_coord = tex->src[coord_idx].src.ssa;
   nir_def *offset = tex->src[off_idx].src.ssa;

   b->cursor = nir_after_instr(&tex->instr);

   /* Fast path for tg4: level 0 only, so needs_fix_tg4 is exact. */
   if (tex->op == nir_texop_tg4) {
      if (cand->is_clamp_0) {
         nir_tex_instr *orig =
            nir_instr_as_tex(nir_instr_clone(b->shader, &tex->instr));
         orig->backend_flags |= HK_TEXTURE_FLAG_NPOT_OFFSET_ORIG;
         nir_builder_instr_insert(b, &orig->instr);
         nir_def *orig_res = lower_tex_get_def(b, orig, ctx, true);
         b->cursor = nir_after_instr(nir_def_instr(orig_res));

         nir_def *shifted = npot_offset_shift_coord_rcp(
            b, orig_coord, offset, d->rcp_view_size0, d->naxes, active_mask);
         nir_tex_instr *fixed =
            nir_instr_as_tex(nir_instr_clone(b->shader, &tex->instr));
         fixed->backend_flags |= HK_TEXTURE_FLAG_NPOT_OFFSET;
         nir_builder_instr_insert(b, &fixed->instr);
         nir_tex_instr_remove_src(
            fixed, nir_tex_instr_src_index(fixed, nir_tex_src_offset));
         nir_src_rewrite(
            &fixed->src[nir_tex_instr_src_index(fixed, nir_tex_src_coord)].src,
            shifted);
         nir_def *fixed_res = lower_tex_get_def(b, fixed, ctx, true);
         b->cursor = nir_after_instr(nir_def_instr(fixed_res));

         nir_def_replace(&tex->def,
                         nir_bcsel(b, d->needs_fix_tg4, fixed_res, orig_res));
         return;
      }

      nir_if *fix_if = nir_push_if(b, d->needs_fix_tg4);
      fix_if->control = nir_selection_control_dont_flatten;
      nir_def *shifted = npot_offset_shift_coord_rcp(
         b, orig_coord, offset, d->rcp_view_size0, d->naxes, active_mask);
      nir_tex_instr *fixed =
         nir_instr_as_tex(nir_instr_clone(b->shader, &tex->instr));
      fixed->backend_flags |= HK_TEXTURE_FLAG_NPOT_OFFSET;
      nir_builder_instr_insert(b, &fixed->instr);
      nir_tex_instr_remove_src(
         fixed, nir_tex_instr_src_index(fixed, nir_tex_src_offset));
      nir_src_rewrite(
         &fixed->src[nir_tex_instr_src_index(fixed, nir_tex_src_coord)].src,
         shifted);
      nir_def *fixed_res = lower_tex_get_def(b, fixed, ctx, true);

      nir_push_else(b, fix_if);
      nir_tex_instr *orig =
         nir_instr_as_tex(nir_instr_clone(b->shader, &tex->instr));
      orig->backend_flags |= HK_TEXTURE_FLAG_NPOT_OFFSET_ORIG;
      nir_builder_instr_insert(b, &orig->instr);
      nir_def *orig_res = lower_tex_get_def(b, orig, ctx, true);

      nir_pop_if(b, fix_if);
      nir_def_replace(&tex->def, nir_if_phi(b, fixed_res, orig_res));
      return;
   }

   if (cand->is_clamp_0) {
      /* Keep AGX_TEXTURE_FLAG_CLAMP_TO_0 tex ops directly in the enclosing
       * custom-border then-block so hk_find_border_emulation() still prunes
       * custom borders; only the sampler-free txf fallback sits in clamp_if. */
      const struct npot_lod_vals *v = &g->vals;
      const bool is_float_dest =
         nir_alu_type_get_base_type(tex->dest_type) == nir_type_float;

      nir_tex_instr *orig =
         nir_instr_as_tex(nir_instr_clone(b->shader, &tex->instr));
      orig->backend_flags |= HK_TEXTURE_FLAG_NPOT_OFFSET_ORIG;
      nir_builder_instr_insert(b, &orig->instr);
      lower_tex_impl(b, orig, ctx, false, false);
      b->cursor = nir_after_instr(&orig->instr);

      nir_def *coord0 = npot_offset_shift_coord_rcp(
         b, orig_coord, offset, v->rcp_L0, d->naxes, active_mask);
      nir_def *lod0 =
         is_float_dest ? nir_bcsel(b, v->need_L1, nir_u2f32(b, v->L0),
                                   v->single_lod)
                       : v->single_lod;
      nir_tex_instr *t0 = npot_offset_emit_txl(b, tex, coord0, lod0, true, ctx);
      nir_tex_instr *t1 = NULL;
      nir_def *txl_res = &t0->def;
      if (is_float_dest) {
         nir_def *coord1 = npot_offset_shift_coord_rcp(
            b, orig_coord, offset, v->rcp_L1, d->naxes, active_mask);
         t1 = npot_offset_emit_txl(b, tex, coord1, nir_u2f32(b, v->L1), true,
                                   ctx);
         nir_def *blended =
            npot_offset_blend_levels(b, tex, &t0->def, &t1->def, v->frac_dl,
                                     d->is_red_min, d->is_red_max, ctx);
         txl_res = nir_bcsel(b, v->need_L1, blended, &t0->def);
      }

      nir_if *clamp_if = nir_push_if(b, v->hw_clamps_any);
      clamp_if->control = nir_selection_control_dont_flatten;
      nir_def *txf_r0 = npot_offset_txf_level(
         b, tex, orig_coord, offset, v->size_L0, v->L0, v->clamped, d->wraps,
         d->sw0, d->sw1, d->tw0, d->red_mode, d->has_gen10_clamp_1_alt,
         d->naxes, active_mask, true, ctx);
      nir_def *frac_res = nir_bcsel(b, v->hw_clamps_L0, txf_r0, &t0->def);
      if (is_float_dest) {
         nir_def *txf_r1 = npot_offset_txf_level(
            b, tex, orig_coord, offset, v->size_L1, v->L1, v->clamped, d->wraps,
            d->sw0, d->sw1, d->tw0, d->red_mode, d->has_gen10_clamp_1_alt,
            d->naxes, active_mask, true, ctx);
         nir_def *r1_pick = nir_bcsel(b, v->hw_clamps_L1, txf_r1, &t1->def);
         nir_def *blended =
            npot_offset_blend_levels(b, tex, frac_res, r1_pick, v->frac_dl,
                                     d->is_red_min, d->is_red_max, ctx);
         frac_res = nir_bcsel(b, v->need_L1, blended, frac_res);
      }
      nir_pop_if(b, clamp_if);
      nir_def *fixed_res = nir_if_phi(b, frac_res, txl_res);

      nir_def *use_fixed = nir_iand(b, d->needs_fix_mip, v->any_bug);
      nir_def_replace(&tex->def,
                      nir_bcsel(b, use_fixed, fixed_res, &orig->def));
      return;
   }

   /* Single-tap lookup group: compute LOD inline inside the tap's fix_if to
    * avoid a second sequential branch and extra phis when N == 1. */
   if (!g->header_emitted) {
      const bool implicit_deriv =
         tex->op == nir_texop_tex || tex->op == nir_texop_txb;
      const bool frag_deriv = b->shader->info.stage == MESA_SHADER_FRAGMENT;
      const bool compute_deriv =
         mesa_shader_stage_uses_workgroup(b->shader->info.stage) &&
         b->shader->info.derivative_group != DERIVATIVE_GROUP_NONE;
      const bool hoist_deriv =
         implicit_deriv && (frag_deriv || compute_deriv) &&
         (tex->texture_non_uniform || tex->sampler_non_uniform ||
          !npot_offset_deref_is_uniform(b, d->texture) ||
          !npot_offset_deref_is_uniform(b, d->sampler));

      nir_def *hoisted_dx = NULL, *hoisted_dy = NULL;
      if (hoist_deriv) {
         nir_def *c_spatial =
            nir_f2f32(b, nir_trim_vector(b, orig_coord, d->naxes));
         hoisted_dx =
            frag_deriv ? nir_ddx(b, c_spatial) : agx_nir_quad_ddx(b, c_spatial);
         hoisted_dy =
            frag_deriv ? nir_ddy(b, c_spatial) : agx_nir_quad_ddy(b, c_spatial);
      }

      nir_if *fix_if = nir_push_if(b, d->needs_fix_mip);
      fix_if->control = nir_selection_control_dont_flatten;

      struct npot_lod_vals v;
      npot_compute_lod_vals(b, d, g, hoisted_dx, hoisted_dy, ctx, &v);

      nir_if *bug_if = nir_push_if(b, v.any_bug);
      nir_def *fixed_res = npot_emit_fixed_mip_tap(b, tex, d, &v, orig_coord,
                                                   offset, active_mask, ctx);

      nir_push_else(b, bug_if);
      nir_def *unbugged_res;
      if (tex->op == nir_texop_txl || tex->op == nir_texop_txd) {
         nir_tex_instr *clone =
            nir_instr_as_tex(nir_instr_clone(b->shader, &tex->instr));
         clone->backend_flags |= HK_TEXTURE_FLAG_NPOT_OFFSET;
         nir_builder_instr_insert(b, &clone->instr);
         lower_tex_impl(b, clone, ctx, false, false);
         unbugged_res = &clone->def;
      } else if (v.scaled_dx != NULL) {
         nir_tex_instr *clone =
            npot_offset_emit_txd(b, tex, v.scaled_dx, v.scaled_dy, ctx);
         unbugged_res = &clone->def;
      } else {
         nir_tex_instr *clone =
            npot_offset_emit_txl(b, tex, NULL, v.clamped, false, ctx);
         unbugged_res = &clone->def;
      }

      nir_pop_if(b, bug_if);
      nir_def *cold_res = nir_if_phi(b, fixed_res, unbugged_res);

      nir_push_else(b, fix_if);
      nir_tex_instr *orig =
         nir_instr_as_tex(nir_instr_clone(b->shader, &tex->instr));
      orig->backend_flags |= HK_TEXTURE_FLAG_NPOT_OFFSET_ORIG;
      nir_builder_instr_insert(b, &orig->instr);
      lower_tex_impl(b, orig, ctx, false, false);
      nir_def *orig_res = &orig->def;

      nir_pop_if(b, fix_if);
      nir_def_replace(&tex->def, nir_if_phi(b, cold_res, orig_res));
      return;
   }

   /* Multi-tap shared lookup group: reuse header's LOD/rcp/any_bug values. */
   const struct npot_lod_vals *v = &g->vals;
   if (tex->op == nir_texop_txl || tex->op == nir_texop_txd) {
      /* Non-implicit-derivative ops only need one branch per tap (any_bug is
       * already false whenever needs_fix_mip is false). */
      nir_if *bug_if = nir_push_if(b, v->any_bug);
      bug_if->control = nir_selection_control_dont_flatten;
      nir_def *fixed_res = npot_emit_fixed_mip_tap(b, tex, d, v, orig_coord,
                                                   offset, active_mask, ctx);

      nir_push_else(b, bug_if);
      nir_tex_instr *orig =
         nir_instr_as_tex(nir_instr_clone(b->shader, &tex->instr));
      orig->backend_flags |= HK_TEXTURE_FLAG_NPOT_OFFSET_ORIG;
      nir_builder_instr_insert(b, &orig->instr);
      lower_tex_impl(b, orig, ctx, false, false);
      nir_def *orig_res = &orig->def;

      nir_pop_if(b, bug_if);
      nir_def_replace(&tex->def, nir_if_phi(b, fixed_res, orig_res));
      return;
   }

   nir_if *fix_if = nir_push_if(b, d->needs_fix_mip);
   fix_if->control = nir_selection_control_dont_flatten;

   nir_if *bug_if = nir_push_if(b, v->any_bug);
   nir_def *fixed_res = npot_emit_fixed_mip_tap(b, tex, d, v, orig_coord,
                                                offset, active_mask, ctx);

   nir_push_else(b, bug_if);
   nir_def *unbugged_res;
   if (v->scaled_dx != NULL) {
      nir_tex_instr *clone =
         npot_offset_emit_txd(b, tex, v->scaled_dx, v->scaled_dy, ctx);
      unbugged_res = &clone->def;
   } else {
      nir_tex_instr *clone =
         npot_offset_emit_txl(b, tex, NULL, v->clamped, false, ctx);
      unbugged_res = &clone->def;
   }

   nir_pop_if(b, bug_if);
   nir_def *cold_res = nir_if_phi(b, fixed_res, unbugged_res);

   nir_push_else(b, fix_if);
   nir_tex_instr *orig =
      nir_instr_as_tex(nir_instr_clone(b->shader, &tex->instr));
   orig->backend_flags |= HK_TEXTURE_FLAG_NPOT_OFFSET_ORIG;
   nir_builder_instr_insert(b, &orig->instr);
   lower_tex_impl(b, orig, ctx, false, false);
   nir_def *orig_res = &orig->def;

   nir_pop_if(b, fix_if);
   nir_def_replace(&tex->def, nir_if_phi(b, cold_res, orig_res));
}

static bool
npot_lower_block_segment(nir_builder *b, struct util_dynarray *cands,
                         const struct lower_descriptors_ctx *ctx)
{
   const unsigned ncands =
      util_dynarray_num_elements(cands, struct npot_candidate);
   if (!ncands)
      return false;

   struct util_dynarray descs = UTIL_DYNARRAY_INIT;
   struct util_dynarray lookups = UTIL_DYNARRAY_INIT;

   util_dynarray_foreach(cands, struct npot_candidate, c) {
      nir_tex_instr *tex = c->tex;
      const int tex_idx = nir_tex_instr_src_index(tex, nir_tex_src_texture_deref);
      const int samp_idx = nir_tex_instr_src_index(tex, nir_tex_src_sampler_deref);
      const int plane_idx = nir_tex_instr_src_index(tex, nir_tex_src_plane);
      nir_deref_instr *texture = nir_src_as_deref(tex->src[tex_idx].src);
      nir_deref_instr *sampler = nir_src_as_deref(tex->src[samp_idx].src);
      const uint32_t plane =
         plane_idx >= 0 ? nir_src_as_uint(tex->src[plane_idx].src) : 0;
      const bool is_clamp_0 =
         (tex->backend_flags & AGX_TEXTURE_FLAG_CLAMP_TO_0) != 0;

      unsigned desc_idx = UINT32_MAX;
      unsigned di = 0;
      util_dynarray_foreach(&descs, struct npot_desc_group, dg) {
         if (npot_deref_same(dg->texture, texture) &&
             npot_deref_same(dg->sampler, sampler) &&
             dg->plane == plane && dg->naxes == c->naxes) {
            desc_idx = di;
            break;
         }
         di++;
      }
      if (desc_idx == UINT32_MAX) {
         desc_idx = util_dynarray_num_elements(&descs, struct npot_desc_group);
         struct npot_desc_group dg = {
            .texture = texture,
            .sampler = sampler,
            .plane = plane,
            .naxes = c->naxes,
            .first_tex = tex,
            .first_anchor_if = c->anchor_if,
         };
         util_dynarray_append(&descs, dg);
      }
      struct npot_desc_group *dg =
         util_dynarray_element(&descs, struct npot_desc_group, desc_idx);
      if (tex->op == nir_texop_tg4)
         dg->union_mask_tg4 |= c->active_mask;
      else
         dg->union_mask_mip |= c->active_mask;
      c->desc_idx = desc_idx;

      if (tex->op == nir_texop_tg4) {
         c->lookup_idx = UINT32_MAX;
         continue;
      }

      const bool bias_already_applied =
         (tex->backend_flags &
          (HK_TEXTURE_FLAG_COMBINED_BIAS | AGX_TEXTURE_FLAG_LOD_BIAS_APPLIED)) ||
         (!ctx->sampler_has_lod_bias && ctx->has_eager_gen4_lod_bias);
      nir_def *orig_coord = tex_src_ssa_or_null(tex, nir_tex_src_coord);
      nir_def *lod_or_bias =
         tex->op == nir_texop_txl ? tex_src_ssa_or_null(tex, nir_tex_src_lod)
         : tex->op == nir_texop_txb ? tex_src_ssa_or_null(tex, nir_tex_src_bias)
                                    : NULL;
      nir_def *ddx = tex_src_ssa_or_null(tex, nir_tex_src_ddx);
      nir_def *ddy = tex_src_ssa_or_null(tex, nir_tex_src_ddy);
      nir_def *min_lod = tex_src_ssa_or_null(tex, nir_tex_src_min_lod);

      unsigned lookup_idx = UINT32_MAX;
      unsigned li = 0;
      util_dynarray_foreach(&lookups, struct npot_lookup_group, lg) {
         if (lg->desc_idx == desc_idx && lg->op == tex->op &&
             lg->sampler_dim == tex->sampler_dim &&
             lg->is_array == tex->is_array &&
             lg->bias_already_applied == bias_already_applied &&
             lg->orig_coord == orig_coord && lg->lod_or_bias == lod_or_bias &&
             lg->ddx == ddx && lg->ddy == ddy && lg->min_lod == min_lod) {
            lookup_idx = li;
            break;
         }
         li++;
      }
      if (lookup_idx == UINT32_MAX) {
         lookup_idx =
            util_dynarray_num_elements(&lookups, struct npot_lookup_group);
         struct npot_lookup_group lg = {
            .desc_idx = desc_idx,
            .op = tex->op,
            .sampler_dim = tex->sampler_dim,
            .is_array = tex->is_array,
            .bias_already_applied = bias_already_applied,
            .orig_coord = orig_coord,
            .lod_or_bias = lod_or_bias,
            .ddx = ddx,
            .ddy = ddy,
            .min_lod = min_lod,
            .first_tex = tex,
            .first_anchor_if = c->anchor_if,
         };
         util_dynarray_append(&lookups, lg);
      }
      struct npot_lookup_group *lg =
         util_dynarray_element(&lookups, struct npot_lookup_group, lookup_idx);
      lg->union_mask |= c->active_mask;
      lg->tap_count++;
      if (nir_alu_type_get_base_type(tex->dest_type) == nir_type_float)
         lg->any_float_dest = true;
      if (tex->texture_non_uniform || tex->sampler_non_uniform)
         lg->any_non_uniform = true;
      if (is_clamp_0)
         lg->any_clamp_0 = true;
      else
         lg->any_normal = true;
      c->lookup_idx = lookup_idx;
   }

   util_dynarray_foreach(&descs, struct npot_desc_group, dg)
      npot_emit_desc_group(b, dg, ctx);

   util_dynarray_foreach(&lookups, struct npot_lookup_group, lg) {
      const struct npot_desc_group *dg =
         util_dynarray_element(&descs, struct npot_desc_group, lg->desc_idx);
      if (lg->any_clamp_0 || lg->tap_count > 1)
         npot_emit_shared_lookup_header(b, dg, lg, ctx);
   }

   util_dynarray_foreach(cands, struct npot_candidate, c) {
      const struct npot_desc_group *dg =
         util_dynarray_element(&descs, struct npot_desc_group, c->desc_idx);
      struct npot_lookup_group *lg =
         c->lookup_idx != UINT32_MAX
            ? util_dynarray_element(&lookups, struct npot_lookup_group,
                                    c->lookup_idx)
            : NULL;
      npot_lower_candidate(b, c, dg, lg, ctx);
   }

   util_dynarray_fini(&lookups);
   util_dynarray_fini(&descs);
   return true;
}

static bool
npot_block_has_barrier_or_call(const nir_block *block)
{
   nir_foreach_instr(instr, block) {
      if (instr->type == nir_instr_type_call ||
          (instr->type == nir_instr_type_intrinsic &&
           nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_barrier))
         return true;
   }
   return false;
}

/* Check whether a simple single-block if (such as agx_nir_lower_custom_border's
 * per-tap if (has_custom_border)) can share descriptor and LOD headers hoisted
 * before it in the enclosing CF list. */
static bool
npot_if_can_join_parent(nir_if *nif,
                        const struct lower_descriptors_ctx *ctx)
{
   if (!exec_list_is_singular(&nif->then_list) ||
       !exec_list_is_singular(&nif->else_list))
      return false;

   const nir_block *blocks[2] = {
      nir_if_first_then_block(nif),
      nir_if_first_else_block(nif),
   };
   bool any_cand = false;
   for (unsigned bi = 0; bi < 2; ++bi) {
      if (npot_block_has_barrier_or_call(blocks[bi]))
         return false;
      nir_foreach_instr(instr, blocks[bi]) {
         if (instr->type != nir_instr_type_tex)
            continue;
         const nir_tex_instr *tex = nir_instr_as_tex(instr);
         uint8_t active_mask = 0;
         unsigned naxes = 0;
         if (!tex_has_npot_offset_candidate(tex, ctx, &active_mask, &naxes))
            continue;
         any_cand = true;
         const int tex_idx =
            nir_tex_instr_src_index(tex, nir_tex_src_texture_deref);
         const int samp_idx =
            nir_tex_instr_src_index(tex, nir_tex_src_sampler_deref);
         const nir_deref_instr *td = nir_src_as_deref(tex->src[tex_idx].src);
         const nir_deref_instr *sd = nir_src_as_deref(tex->src[samp_idx].src);
         if ((npot_def_in_if(&td->def, nif) &&
              td->deref_type != nir_deref_type_var) ||
             (npot_def_in_if(&sd->def, nif) &&
              sd->deref_type != nir_deref_type_var))
            return false;
         if (npot_def_in_if(tex_src_ssa_or_null(tex, nir_tex_src_coord), nif) ||
             npot_def_in_if(tex_src_ssa_or_null(tex, nir_tex_src_lod), nif) ||
             npot_def_in_if(tex_src_ssa_or_null(tex, nir_tex_src_bias), nif) ||
             npot_def_in_if(tex_src_ssa_or_null(tex, nir_tex_src_ddx), nif) ||
             npot_def_in_if(tex_src_ssa_or_null(tex, nir_tex_src_ddy), nif) ||
             npot_def_in_if(tex_src_ssa_or_null(tex, nir_tex_src_min_lod), nif))
            return false;
      }
   }
   return any_cand;
}

static bool
lower_npot_cf_list(nir_builder *b, struct exec_list *cf_list,
                   const struct lower_descriptors_ctx *ctx)
{
   struct util_dynarray nodes = UTIL_DYNARRAY_INIT;
   foreach_list_typed(nir_cf_node, node, node, cf_list)
      util_dynarray_append(&nodes, node);

   bool progress = false;
   struct util_dynarray cur = UTIL_DYNARRAY_INIT;

   util_dynarray_foreach(&nodes, nir_cf_node *, np) {
      nir_cf_node *node = *np;
      if (node->type == nir_cf_node_block) {
         nir_block *block = nir_cf_node_as_block(node);
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_call ||
                (instr->type == nir_instr_type_intrinsic &&
                 nir_instr_as_intrinsic(instr)->intrinsic ==
                    nir_intrinsic_barrier)) {
               if (cur.size) {
                  progress |= npot_lower_block_segment(b, &cur, ctx);
                  util_dynarray_clear(&cur);
               }
               continue;
            }
            if (instr->type != nir_instr_type_tex)
               continue;
            nir_tex_instr *tex = nir_instr_as_tex(instr);
            uint8_t active_mask = 0;
            unsigned naxes = 0;
            if (!tex_has_npot_offset_candidate(tex, ctx, &active_mask, &naxes))
               continue;
            struct npot_candidate c = {
               .tex = tex,
               .anchor_if = NULL,
               .is_clamp_0 =
                  (tex->backend_flags & AGX_TEXTURE_FLAG_CLAMP_TO_0) != 0,
               .active_mask = active_mask,
               .naxes = naxes,
            };
            util_dynarray_append(&cur, c);
         }
      } else if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         if (npot_if_can_join_parent(nif, ctx)) {
            nir_block *blocks[2] = {
               nir_if_first_then_block(nif),
               nir_if_first_else_block(nif),
            };
            for (unsigned bi = 0; bi < 2; ++bi) {
               nir_foreach_instr(instr, blocks[bi]) {
                  if (instr->type != nir_instr_type_tex)
                     continue;
                  nir_tex_instr *tex = nir_instr_as_tex(instr);
                  uint8_t active_mask = 0;
                  unsigned naxes = 0;
                  if (!tex_has_npot_offset_candidate(tex, ctx, &active_mask,
                                                     &naxes))
                     continue;
                  struct npot_candidate c = {
                     .tex = tex,
                     .anchor_if = &nif->cf_node,
                     .is_clamp_0 =
                        (tex->backend_flags & AGX_TEXTURE_FLAG_CLAMP_TO_0) != 0,
                     .active_mask = active_mask,
                     .naxes = naxes,
                  };
                  util_dynarray_append(&cur, c);
               }
            }
         } else {
            if (cur.size) {
               progress |= npot_lower_block_segment(b, &cur, ctx);
               util_dynarray_clear(&cur);
            }
            progress |= lower_npot_cf_list(b, &nif->then_list, ctx);
            progress |= lower_npot_cf_list(b, &nif->else_list, ctx);
         }
      } else if (node->type == nir_cf_node_loop) {
         if (cur.size) {
            progress |= npot_lower_block_segment(b, &cur, ctx);
            util_dynarray_clear(&cur);
         }
         nir_loop *loop = nir_cf_node_as_loop(node);
         progress |= lower_npot_cf_list(b, &loop->body, ctx);
         if (nir_loop_has_continue_construct(loop))
            progress |= lower_npot_cf_list(b, &loop->continue_list, ctx);
      }
   }

   if (cur.size)
      progress |= npot_lower_block_segment(b, &cur, ctx);

   util_dynarray_fini(&cur);
   util_dynarray_fini(&nodes);
   return progress;
}

static bool
lower_npot_texel_offset_shader(nir_shader *nir,
                               const struct lower_descriptors_ctx *ctx)
{
   bool progress = false;
   nir_foreach_function_impl(impl, nir) {
      nir_builder b = nir_builder_create(impl);
      const bool impl_progress = lower_npot_cf_list(&b, &impl->body, ctx);
      progress |= nir_progress(impl_progress, impl, nir_metadata_none);
   }
   return progress;
}

static bool
lower_tex_impl(nir_builder *b, nir_tex_instr *tex,
               const struct lower_descriptors_ctx *ctx,
               bool allow_shadow_gather_border, bool allow_npot_offset)
{
   (void)allow_npot_offset;

   if (allow_shadow_gather_border && ctx->gen5_shadow_gather_border &&
       ctx->descriptor_generation == 10 && tex->is_shadow &&
       tex->op == nir_texop_tg4 &&
       lower_gen5_custom_border_shadow_gather(b, tex, ctx) != NULL)
      return true;

   if (lower_compute_lod_query(b, tex, ctx))
      return true;

   lower_gen4_biased_lod_query(b, tex, ctx);

   b->cursor = nir_before_instr(&tex->instr);

   /* nir_lower_input_attachments passes the input attachment array index as
    * a texture offset, but the attachment array deref already encodes it
    * (it is part of the texture handle), so drop the offset. It also sets
    * texture_index to the attachment index; our bindful (table index) fetch
    * path and the AGX texture passes read texture_index, so reset it too.
    */
   if (tex->input_attachment_index) {
      nir_steal_tex_src(tex, nir_tex_src_texture_offset);
      tex->texture_index = 0;
   }

   nir_def *texture = nir_steal_tex_src(tex, nir_tex_src_texture_deref);
   nir_def *sampler = nir_steal_tex_src(tex, nir_tex_src_sampler_deref);
   if (!texture) {
      assert(!sampler);
      return false;
   }

   nir_def *plane_ssa = nir_steal_tex_src(tex, nir_tex_src_plane);
   const uint32_t plane =
      plane_ssa ? nir_src_as_uint(nir_src_for_ssa(plane_ssa)) : 0;
   const struct hk_sampled_image_descriptor_layout native =
      hk_sampled_image_descriptor_layout(ctx->descriptor_generation);
   assert(native.stride);
   const uint64_t plane_offset_B = plane * native.stride;

   /* LOD bias is passed in the descriptor set, rather than embedded into
    * the sampler descriptor. There's no spot in the hardware descriptor,
    * plus this saves on precious sampler heap spots.
    */
   if (tex->op == nir_texop_lod_bias) {
      /* G17P carries API LOD bias in its native sampler word. Avoid a
       * redundant software load, including for dynamically indexed sets.
       * A Gen4 sampler has no such field, so the shader loads the bias. */
      if ((ctx->descriptor_generation == 9 ||
           ctx->descriptor_generation == 10) &&
          ctx->sampler_has_lod_bias &&
          !(tex->backend_flags & HK_TEXTURE_FLAG_COMBINED_BIAS)) {
         nir_def_replace(&tex->def, nir_imm_float16(b, 0.0));
         return true;
      }
      const bool combined =
         tex->backend_flags & HK_TEXTURE_FLAG_COMBINED_BIAS;
      unsigned offs = combined
         ? native.sampler + offsetof(struct hk_sampled_image_descriptor_sw,
                                     g17p.lod_bias)
         : native.lod_bias;

      nir_def *bias = load_resource_deref_desc(
         b, 1, combined ? 32 : 16,
         nir_src_as_deref(nir_src_for_ssa(sampler)),
         plane_offset_B + offs, ctx);

      nir_def_replace(&tex->def, bias);
      return true;
   }

   if (tex->op == nir_texop_image_min_lod_agx) {
      assert(tex->dest_type == nir_type_float16 ||
             tex->dest_type == nir_type_uint16);

      unsigned offs = tex->dest_type == nir_type_float16
                         ? native.min_lod
                         : native.min_lod_uint;

      nir_def *min = load_resource_deref_desc(
         b, 1, 16, nir_src_as_deref(nir_src_for_ssa(texture)),
         plane_offset_B + offs, ctx);

      nir_def_replace(&tex->def, min);
      return true;
   }

   if (tex->op == nir_texop_has_custom_border_color_agx) {
      unsigned offs = native.clamp_0_sampler_index;

      nir_def *res = load_resource_deref_desc(
         b, 1, 16, nir_src_as_deref(nir_src_for_ssa(sampler)),
         plane_offset_B + offs, ctx);

      if (tex->backend_flags & HK_TEXTURE_FLAG_CLAMP_TO_1_ALT) {
         nir_def_replace(
            &tex->def,
            nir_ine_imm(b, nir_iand_imm(b, res, HK_BORDER_CLAMP_1_ALT_BIT), 0));
      } else {
         nir_def_replace(&tex->def, nir_ige_imm(b, res, 0));
      }
      return true;
   }

   if (tex->op == nir_texop_custom_border_color_agx) {
      unsigned offs = native.border;

      nir_def *border = load_resource_deref_desc(
         b, 4, 32, nir_src_as_deref(nir_src_for_ssa(sampler)),
         plane_offset_B + offs, ctx);

      nir_alu_type T = nir_alu_type_get_base_type(tex->dest_type);
      nir_def *kind = NULL;
      if (ctx->descriptor_generation == 9 && ctx->scaled_sampling &&
          T == nir_type_float) {
         /* An integer border (INT_OPAQUE_*, INT_CUSTOM) sampled as float
          * names the texel value, so it is converted rather than
          * reinterpreted; on a scaled view that is before the scale
          * division below. */
         nir_def *clamp_0 = load_resource_deref_desc(
            b, 1, 16, nir_src_as_deref(nir_src_for_ssa(sampler)),
            plane_offset_B + native.clamp_0_sampler_index, ctx);
         nir_def *is_int = nir_ine_imm(
            b, nir_iand_imm(b, clamp_0, HK_BORDER_IS_INT_BIT), 0);
         nir_def *as_int = nir_u2f32(b, border);

         /* Only a scaled view has a nonzero scaled_conversion kind. Look up the
          * image independently: separate samplers have no format. */
         kind = load_resource_deref_desc(
            b, 1, 16, nir_src_as_deref(nir_src_for_ssa(texture)),
            plane_offset_B + native.texture + 32 +
               offsetof(struct hk_sampled_image_descriptor_sw, scaled_conversion), ctx);
         as_int = nir_bcsel(b, nir_ieq_imm(b, nir_iand_imm(b, kind, 3), 1),
                            nir_i2f32(b, border), as_int);
         border = nir_bcsel(b, is_int, as_int, border);
      }
      if (kind && !(tex->backend_flags & AGX_TEXTURE_FLAG_BORDER_UNFILTERED)) {
         /* Scaled samples rescale the zero/one border probes as well as
          * interior texels. Divide only their interpolation coefficient. */
         nir_def *normalized = nir_ieq_imm(b, nir_iand_imm(b, kind, 3), 3);
         nir_def *reciprocal = nir_bcsel(b,
            nir_ine_imm(b, nir_iand_imm(b, kind, 4), 0),
            nir_imm_float(b, 1.0 / 65535.0), nir_imm_float(b, 1.0 / 255.0));
         reciprocal = nir_bcsel(b, nir_ine_imm(b, nir_iand_imm(b, kind, 128), 0),
                                  nir_imm_float(b, 1.0 / 1023.0), reciprocal);
         nir_def *channels[4];
         for (unsigned c = 0; c < 4; ++c) {
            nir_def *scaled = nir_iand(b, normalized,
               nir_ine_imm(b, nir_iand_imm(b, kind, BITFIELD_BIT(3 + c)), 0));
            channels[c] = nir_fmul(b, nir_channel(b, border, c),
               nir_bcsel(b, scaled,
                  nir_bcsel(b, nir_ine_imm(b, nir_iand_imm(b, kind, BITFIELD_BIT(8 + c)), 0),
                                nir_imm_float(b, 1.0 / 3.0), reciprocal),
                  nir_imm_float(b, 1)));
         }
         border = nir_vec(b, channels, 4);
      }
      /* See hk_border_swizzle_word(). A combined image sampler applied the
       * mapping when it was written. */
      if ((ctx->descriptor_generation == 9 || ctx->border_swizzle_from_image) &&
          texture != sampler) {
         nir_def *word = load_resource_deref_desc(
            b, 1, 32, nir_src_as_deref(nir_src_for_ssa(texture)),
            plane_offset_B + native.texture + 32 +
               offsetof(struct hk_sampled_image_descriptor_sw, border), ctx);
         nir_def *known = nir_ine_imm(b, nir_iand_imm(b, word, BITFIELD_BIT(31)), 0);
         nir_def *one = T == nir_type_float ? nir_imm_float(b, 1.0f)
                                            : nir_imm_int(b, 1);
         nir_def *channels[4];
         for (unsigned c = 0; c < 4; ++c) {
            nir_def *code = nir_iand_imm(b, nir_ushr_imm(b, word, 3 * c), 7);
            nir_def *value = nir_bcsel(b, nir_ieq_imm(b, code, 5), one,
                                       nir_imm_int(b, 0));
            for (unsigned i = 0; i < 4; ++i) {
               value = nir_bcsel(b, nir_ieq_imm(b, code, i),
                                 nir_channel(b, border, i), value);
            }
            channels[c] = nir_bcsel(b, known, value, nir_channel(b, border, c));
         }
         border = nir_vec(b, channels, 4);
      }

      border = nir_convert_to_bit_size(b, border, T, tex->def.bit_size);

      nir_def_replace(&tex->def, border);
      return true;
   }

   {
      unsigned offset_B = plane_offset_B + native.texture;

      nir_def *handle =
         load_image_handle(b, ctx, nir_src_for_ssa(texture), offset_B);

      nir_tex_instr_add_src(tex, nir_tex_src_texture_handle, handle);
   }

   if (sampler != NULL) {
      unsigned offs = native.sampler_index;
      bool clamp_to_0 = tex->backend_flags & AGX_TEXTURE_FLAG_CLAMP_TO_0;
      const bool marked = tex->backend_flags & HK_TEXTURE_FLAG_CLAMP_TO_1_ALT;
      const bool clamp_to_1_alt = marked && !ctx->gen10_alt_border;

      if (clamp_to_0) {
         offs = native.clamp_0_sampler_index;
      } else if (clamp_to_1_alt) {
         offs = ctx->sampler_has_lod_bias ? native.lod_bias : native.min_lod;
      }

      if ((ctx->descriptor_generation == 9 ||
           ctx->descriptor_generation == 10) &&
          (tex->backend_flags & HK_TEXTURE_FLAG_COMBINED_BIAS)) {
         if (clamp_to_1_alt) {
            offs = native.min_lod;
         } else {
            offs = native.sampler +
                   (clamp_to_0
                       ? offsetof(struct hk_sampled_image_descriptor_sw,
                                  g17p.unbiased_clamp_0_sampler_index)
                       : offsetof(struct hk_sampled_image_descriptor_sw,
                                  g17p.unbiased_sampler_index));
         }
      }

      nir_def *index = load_resource_deref_desc(
         b, 1, 16, nir_src_as_deref(nir_src_for_ssa(sampler)),
         plane_offset_B + offs, ctx);
      if (clamp_to_0) {
         const uint32_t mask =
            (ctx->descriptor_generation == 9 || ctx->gen10_alt_border)
               ? HK_BORDER_INDEX_MASK
               : HK_BORDER_IS_INT_BIT - 1;
         index = nir_iand_imm(b, index, mask);
      }

      if (!clamp_to_0) {
         uint32_t set, binding;
         nir_def *idx;
         get_resource_deref_binding(b,
                                    nir_src_as_deref(nir_src_for_ssa(sampler)),
                                    &set, &binding, &idx);

         const struct hk_descriptor_set_binding_layout *binding_layout =
            get_binding_layout(set, binding, ctx);

         if (ctx->clamp_desc_array_bounds)
            idx = clamp_desc_array_index(b, idx, binding_layout->array_size);

         assert(binding_layout->stride > 0);
         nir_def *desc_offs_B = nir_iadd_imm(
            b, nir_amul_imm(b, idx, binding_layout->stride),
            binding_layout->offset + plane_offset_B + native.sampler);

         if (ctx->gen10_alt_border && marked &&
             binding_layout->type != VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER) {
            /* Combined descriptors already choose a sampler for their view.
             * The flag is in the biased field even on explicit-LOD samples. */
            nir_deref_instr *deref = nir_src_as_deref(nir_src_for_ssa(sampler));
            nir_def *flags = load_resource_deref_desc(
               b, 1, 16, deref, plane_offset_B + native.clamp_0_sampler_index, ctx);
            const unsigned alt_off =
               (tex->backend_flags & HK_TEXTURE_FLAG_COMBINED_BIAS)
                  ? native.min_lod : native.lod_bias;
            nir_def *white = load_resource_deref_desc(
               b, 1, 16, deref, plane_offset_B + alt_off, ctx);
            index = nir_hk_border_sampler_agx(b, index, flags, white);
         }

         index =
            nir_bindless_sampler_agx(b, desc_offs_B, index, .desc_set = set);
      }

      nir_tex_instr_add_src(tex, nir_tex_src_sampler_handle, index);
   }

   /* The HK descriptor selection is complete; do not leak private flags
    * into shared native texture-shape validation. When AGX3 hardware-bias
    * lowering is deferred to hk_lower_nir_post_tex(), keep both flags until
    * post-desc bias lowering completes and clears them. */
   if (!ctx->defer_g17p_lod_bias) {
      tex->backend_flags &=
         ~(HK_TEXTURE_FLAG_COMBINED_BIAS | HK_TEXTURE_FLAG_CLAMP_TO_1_ALT);
   }
   return true;
}

static bool
lower_tex(nir_builder *b, nir_tex_instr *tex,
          const struct lower_descriptors_ctx *ctx)
{
   return lower_tex_impl(b, tex, ctx, true, true);
}

static bool
try_lower_descriptors_instr(nir_builder *b, nir_instr *instr, void *_data)
{
   const struct lower_descriptors_ctx *ctx = _data;

   switch (instr->type) {
   case nir_instr_type_tex:
      return lower_tex(b, nir_instr_as_tex(instr), ctx);
   case nir_instr_type_intrinsic:
      return try_lower_intrin(b, nir_instr_as_intrinsic(instr), ctx);
   default:
      return false;
   }
}

static bool
lower_ssbo_resource_index(nir_builder *b, nir_intrinsic_instr *intrin,
                          const struct lower_descriptors_ctx *ctx)
{
   const nir_descriptor_type desc_type = nir_intrinsic_desc_type(intrin);
   if (desc_type != nir_descriptor_type_storage_buffer)
      return false;

   b->cursor = nir_instr_remove(&intrin->instr);

   uint32_t set = nir_intrinsic_desc_set(intrin);
   uint32_t binding = nir_intrinsic_binding(intrin);
   nir_def *index = intrin->src[0].ssa;

   const struct hk_descriptor_set_binding_layout *binding_layout =
      get_binding_layout(set, binding, ctx);

   nir_def *binding_addr;
   uint32_t binding_stride;
   nir_def *dyn_size_base = nir_imm_int64(b, 0);
   switch (binding_layout->type) {
   case VK_DESCRIPTOR_TYPE_MUTABLE_EXT:
   case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER: {
      nir_def *set_addr = nir_load_descriptor_set_agx(b, set);
      binding_addr = nir_iadd_imm(b, set_addr, binding_layout->offset);
      binding_stride = binding_layout->stride;
      break;
   }

   case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC: {
      const uint32_t root_desc_addr_offset =
         hk_root_descriptor_offset(root_desc_addr);

      nir_def *root_desc_addr =
         load_root(b, 1, 64, nir_imm_int(b, root_desc_addr_offset), 8);

      nir_def *dynamic_buffer_start =
         nir_iadd_imm(b, load_dynamic_buffer_start(b, set, ctx),
                      binding_layout->dynamic_buffer_index);

      nir_def *dynamic_binding_offset =
         nir_iadd_imm(b,
                      nir_amul_imm(b, dynamic_buffer_start,
                                   sizeof(struct hk_buffer_address)),
                      hk_root_descriptor_offset(dynamic_buffers));

      binding_addr =
         nir_iadd(b, root_desc_addr, nir_u2u64(b, dynamic_binding_offset));
      binding_stride = sizeof(struct hk_buffer_address);

      nir_def *dynamic_size_offset =
         nir_iadd_imm(b, nir_amul_imm(b, dynamic_buffer_start, sizeof(uint64_t)),
                      hk_root_descriptor_offset(dynamic_buffer_sizes));
      dyn_size_base =
         nir_iadd(b, root_desc_addr, nir_u2u64(b, dynamic_size_offset));
      break;
   }

   default:
      UNREACHABLE("Not an SSBO descriptor");
   }

   /* Tuck the stride in the top 8 bits of the binding address */
   assert(binding_stride <= UINT8_MAX);
   binding_addr = nir_ior_imm(b, binding_addr, (uint64_t)binding_stride << 56);

   const uint32_t binding_size =
      MIN2((uint64_t)binding_layout->array_size * binding_stride, UINT32_MAX);
   nir_def *offset_in_binding = nir_amul_imm(b, index, binding_stride);

   nir_def *addr;
   if (storage_address_is_64bit(ctx)) {
      addr = nir_vec4(b, binding_addr, nir_imm_int64(b, binding_size),
                      nir_u2u64(b, offset_in_binding), dyn_size_base);
   } else {
      addr = nir_vec4(b, nir_unpack_64_2x32_split_x(b, binding_addr),
                      nir_unpack_64_2x32_split_y(b, binding_addr),
                      nir_imm_int(b, binding_size), offset_in_binding);

      if (storage_address_has_map(ctx)) {
         nir_def *parts[] = {nir_channel(b, addr, 0), nir_channel(b, addr, 1),
            nir_channel(b, addr, 2), nir_channel(b, addr, 3), nir_imm_int(b, 0)};
         addr = nir_vec(b, parts, 5);
      }
   }
   nir_def_rewrite_uses(&intrin->def, addr);

   return true;
}

static bool
lower_ssbo_resource_reindex(nir_builder *b, nir_intrinsic_instr *intrin,
                            const struct lower_descriptors_ctx *ctx)
{
   const nir_descriptor_type desc_type = nir_intrinsic_desc_type(intrin);
   if (desc_type != nir_descriptor_type_storage_buffer)
      return false;

   b->cursor = nir_instr_remove(&intrin->instr);

   nir_def *addr = intrin->src[0].ssa;
   nir_def *index = intrin->src[1].ssa;

   nir_def *offset;
   if (storage_address_is_64bit(ctx)) {
      nir_def *stride = nir_u2u64(b, nir_ushr_imm(b, nir_channel(b, addr, 0), 56));
      offset = nir_imul(b, nir_u2u64(b, index), stride);
   } else {
      nir_def *addr_high32 = nir_channel(b, addr, 1);
      nir_def *stride = nir_ushr_imm(b, addr_high32, 24);
      offset = nir_imul(b, index, stride);
   }

   addr = nir_build_addr_iadd(b, addr, ctx->ssbo_addr_format, nir_var_mem_ssbo,
                              offset);
   nir_def_rewrite_uses(&intrin->def, addr);

   return true;
}

static bool
lower_load_ssbo_descriptor(nir_builder *b, nir_intrinsic_instr *intrin,
                           const struct lower_descriptors_ctx *ctx)
{
   const nir_descriptor_type desc_type = nir_intrinsic_desc_type(intrin);
   if (desc_type != nir_descriptor_type_storage_buffer)
      return false;

   b->cursor = nir_instr_remove(&intrin->instr);

   nir_def *addr = intrin->src[0].ssa;

   nir_def *desc;
   switch (ctx->ssbo_addr_format) {
   case nir_address_format_64bit_global: {
      nir_def *base = nir_pack_64_2x32(b, nir_trim_vector(b, addr, 2));
      nir_def *offset = nir_channel(b, addr, 3);
      const bool can_speculate =
         ctx->soft_fault || def_is_const_expr(offset);
      /* Mask off the binding stride */
      base = nir_iand_imm(b, base, BITFIELD64_MASK(56));
      desc = nir_load_global_constant_offset(
         b, 1, 64, base, offset, .align_mul = 16, .align_offset = 0,
         .access = (can_speculate ? ACCESS_CAN_SPECULATE : 0) |
                   ACCESS_BUFFER_BINDING_AGX);
      nir_def_rewrite_uses(&intrin->def, desc);
      return true;
   }

   case nir_address_format_64bit_global_64bit_offset: {
      nir_def *base = nir_channel(b, addr, 0);
      nir_def *offset = nir_channel(b, addr, 2);
      const bool can_speculate =
         ctx->soft_fault || def_is_const_expr(offset);
      const enum gl_access_qualifier acc =
         (can_speculate ? ACCESS_CAN_SPECULATE : 0) | ACCESS_BUFFER_BINDING_AGX;
      nir_def *dyn_size_base = nir_channel(b, addr, 3);
      nir_def *stride = nir_u2u32(b, nir_ushr_imm(b, base, 56));
      /* Mask off the binding stride */
      base = nir_iand_imm(b, base, BITFIELD64_MASK(56));
      desc = nir_load_global_constant_offset(
         b, 4, 32, base, nir_u2u32(b, offset), .align_mul = 16, .align_offset = 0,
         .access = acc);

      nir_def *is_dyn = nir_ine_imm(b, dyn_size_base, 0);
      nir_def *size64_base = nir_bcsel(b, is_dyn, dyn_size_base, base);
      nir_def *size64_offset = nir_bcsel(
         b, is_dyn, nir_ushr_imm(b, offset, 1),
         nir_iadd_imm(b, offset,
                      offsetof(struct hk_storage_buffer_address, size64)));
      nir_def *size64 = nir_load_global_constant_offset(
         b, 1, 64, size64_base, nir_u2u32(b, size64_offset),
         .align_mul = 8, .align_offset = 0,
         .access = acc);
      nir_def *has_size64 = nir_ior(
         b, is_dyn,
         nir_ige_imm(b, stride, sizeof(struct hk_storage_buffer_address)));
      size64 = nir_bcsel(b, has_size64, size64,
                         nir_u2u64(b, nir_channel(b, desc, 2)));
      desc = storage_address_64bit(b, desc, size64, ctx);
      nir_def_rewrite_uses(&intrin->def, desc);
      return true;
   }

   case nir_address_format_64bit_bounded_global_64bit_offset: {
      nir_def *base = nir_channel(b, addr, 0);
      nir_def *size = nir_channel(b, addr, 1);
      nir_def *offset = nir_channel(b, addr, 2);
      nir_def *dyn_size_base = nir_channel(b, addr, 3);
      nir_def *stride = nir_u2u32(b, nir_ushr_imm(b, base, 56));
      /* Mask off the binding stride */
      base = nir_iand_imm(b, base, BITFIELD64_MASK(56));
      nir_def *bounded_off = nir_u2u32(b, nir_umin(b, offset, size));
      nir_def *bounded_size = nir_u2u32(b, size);
      desc = nir_load_global_constant_bounded(
         b, 4, 32, base, bounded_off, bounded_size, .align_mul = 16,
         .align_offset = 0,
         .access = ACCESS_CAN_SPECULATE | ACCESS_BUFFER_BINDING_AGX);

      nir_def *is_dyn = nir_ine_imm(b, dyn_size_base, 0);
      nir_def *size64_base = nir_bcsel(b, is_dyn, dyn_size_base, base);
      nir_def *size64_offset = nir_bcsel(
         b, is_dyn, nir_ushr_imm(b, offset, 1),
         nir_iadd_imm(b, offset,
                      offsetof(struct hk_storage_buffer_address, size64)));
      nir_def *size64_bound = nir_bcsel(b, is_dyn, nir_ushr_imm(b, size, 1), size);
      nir_def *bounded_s64_off =
         nir_u2u32(b, nir_umin(b, size64_offset, size64_bound));
      nir_def *bounded_s64_size = nir_u2u32(b, size64_bound);
      nir_def *size64 = nir_load_global_constant_bounded(
         b, 1, 64, size64_base, bounded_s64_off, bounded_s64_size,
         .align_mul = 8, .align_offset = 0,
         .access = ACCESS_CAN_SPECULATE | ACCESS_BUFFER_BINDING_AGX);
      nir_def *has_size64 = nir_ior(
         b, is_dyn,
         nir_ige_imm(b, stride, sizeof(struct hk_storage_buffer_address)));
      size64 = nir_bcsel(b, has_size64, size64,
                         nir_u2u64(b, nir_channel(b, desc, 2)));
      desc = storage_address_64bit(b, desc, size64, ctx);
      nir_def_rewrite_uses(&intrin->def, desc);
      return true;
   }

   case nir_address_format_64bit_global_32bit_offset:
   case nir_address_format_64bit_global_32bit_offset_map: {
      nir_def *base = nir_pack_64_2x32(b, nir_trim_vector(b, addr, 2));
      nir_def *offset = nir_channel(b, addr, 3);
      const bool can_speculate =
         ctx->soft_fault || def_is_const_expr(offset);
      /* Mask off the binding stride */
      base = nir_iand_imm(b, base, BITFIELD64_MASK(56));
      desc = nir_load_global_constant_offset(
         b, 4, 32, base, offset, .align_mul = 16, .align_offset = 0,
         .access = (can_speculate ? ACCESS_CAN_SPECULATE : 0) |
                   ACCESS_BUFFER_BINDING_AGX);
      break;
   }

   case nir_address_format_64bit_bounded_global:
   case nir_address_format_64bit_bounded_global_map: {
      nir_def *base = nir_pack_64_2x32(b, nir_trim_vector(b, addr, 2));
      nir_def *size = nir_channel(b, addr, 2);
      nir_def *offset = nir_channel(b, addr, 3);
      /* Mask off the binding stride */
      base = nir_iand_imm(b, base, BITFIELD64_MASK(56));
      desc = nir_load_global_constant_bounded(
         b, 4, 32, base, offset, size, .align_mul = 16, .align_offset = 0,
         .access = ACCESS_CAN_SPECULATE | ACCESS_BUFFER_BINDING_AGX);
      break;
   }

   default:
      UNREACHABLE("Unknown address mode");
   }

   if (storage_address_has_map(ctx)) {
      desc = storage_address(b, desc, ctx);
   } else if (!(ctx->sparse_buffer_residency &&
                (ctx->descriptor_generation == 9 ||
                 ctx->descriptor_generation == 10))) {
      /* We know a priori that the .w component (offset) is zero. */
      desc = nir_vector_insert_imm(b, desc, nir_imm_int(b, 0), 3);
   }
   nir_def_rewrite_uses(&intrin->def, desc);

   return true;
}

static bool
lower_ssbo_descriptor(nir_builder *b, nir_intrinsic_instr *intr, void *_data)
{
   const struct lower_descriptors_ctx *ctx = _data;

   switch (intr->intrinsic) {
   case nir_intrinsic_vulkan_resource_index:
      return lower_ssbo_resource_index(b, intr, ctx);
   case nir_intrinsic_vulkan_resource_reindex:
      return lower_ssbo_resource_reindex(b, intr, ctx);
   case nir_intrinsic_load_vulkan_descriptor:
      return lower_load_ssbo_descriptor(b, intr, ctx);
   default:
      return false;
   }
}

static bool
is_buffer_deref_access(nir_intrinsic_op op)
{
   switch (op) {
   case nir_intrinsic_load_deref:
   case nir_intrinsic_load_deref_block_intel:
   case nir_intrinsic_store_deref:
   case nir_intrinsic_store_deref_block_intel:
   case nir_intrinsic_deref_atomic:
   case nir_intrinsic_deref_atomic_swap:
   case nir_intrinsic_deref_buffer_array_length:
   case nir_intrinsic_deref_buffer_offset:
      return true;
   default:
      return false;
   }
}

static bool
is_buffer_deref_atomic(nir_intrinsic_op op)
{
   return op == nir_intrinsic_deref_atomic ||
          op == nir_intrinsic_deref_atomic_swap;
}

/* The (set, binding) of a storage-buffer deref before descriptor lowering,
 * or -1 if it cannot be identified. */
static int64_t
ssbo_deref_binding(nir_deref_instr *deref)
{
   while (deref && (deref->deref_type != nir_deref_type_cast ||
                    nir_src_is_deref(deref->parent))) {
      deref = nir_deref_instr_parent(deref);
   }
   if (!deref)
      return -1;

   nir_intrinsic_instr *desc = nir_src_as_intrinsic(deref->parent);
   if (!desc || desc->intrinsic != nir_intrinsic_load_vulkan_descriptor)
      return -1;

   nir_intrinsic_instr *index = nir_src_as_intrinsic(desc->src[0]);
   while (index && index->intrinsic == nir_intrinsic_vulkan_resource_reindex)
      index = nir_src_as_intrinsic(index->src[0]);
   if (!index || index->intrinsic != nir_intrinsic_vulkan_resource_index)
      return -1;

   return ((int64_t)nir_intrinsic_desc_set(index) << 32) |
          nir_intrinsic_binding(index);
}

static bool
binding_in(const struct util_dynarray *bindings, int64_t binding)
{
   util_dynarray_foreach(bindings, int64_t, b) {
      if (*b == binding)
         return true;
   }
   return false;
}

/* A store dropped by an unmapped page stays visible in the cache to later
 * reads of the same address, so a store needs a residency guard when the
 * shader can read its binding back. Collect those stores before descriptor
 * lowering hides the binding, or with stores == NULL only report whether
 * there is one. */
static bool
collect_sparse_guarded_stores(nir_shader *nir, struct set *stores)
{
   struct util_dynarray read = UTIL_DYNARRAY_INIT;
   bool read_unknown = false;
   bool found = false;

   for (unsigned pass = 0; pass < 2; ++pass) {
      nir_foreach_function_impl(impl, nir) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               /* A uniform texel buffer fetch can alias any storage buffer in
                * the shader, so guard SSBO stores when the shader also reads a
                * texel buffer (matching shader_has_sparse_buffer_reads()). */
               if (pass == 0 && instr->type == nir_instr_type_tex) {
                  if (nir_instr_as_tex(instr)->sampler_dim ==
                      GLSL_SAMPLER_DIM_BUF)
                     read_unknown = true;
                  continue;
               }
               if (instr->type != nir_instr_type_intrinsic)
                  continue;

               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (pass == 0) {
                  switch (intr->intrinsic) {
                  case nir_intrinsic_image_deref_load:
                  case nir_intrinsic_image_deref_sparse_load:
                  case nir_intrinsic_image_deref_atomic:
                  case nir_intrinsic_image_deref_atomic_swap: {
                     const nir_deref_instr *d = nir_src_as_deref(intr->src[0]);
                     if (d) {
                        const struct glsl_type *t = glsl_without_array(d->type);
                        if (glsl_type_is_image(t) &&
                            glsl_get_sampler_dim(t) == GLSL_SAMPLER_DIM_BUF)
                           read_unknown = true;
                     }
                     continue;
                  }
                  case nir_intrinsic_bindless_image_load:
                  case nir_intrinsic_bindless_image_sparse_load:
                  case nir_intrinsic_bindless_image_atomic:
                  case nir_intrinsic_bindless_image_atomic_swap:
                     if (nir_intrinsic_image_dim(intr) == GLSL_SAMPLER_DIM_BUF)
                        read_unknown = true;
                     continue;
                  default:
                     break;
                  }
               }
               const bool load =
                  intr->intrinsic == nir_intrinsic_load_deref ||
                  intr->intrinsic == nir_intrinsic_load_deref_block_intel ||
                  intr->intrinsic == nir_intrinsic_deref_atomic ||
                  intr->intrinsic == nir_intrinsic_deref_atomic_swap;
               const bool store =
                  intr->intrinsic == nir_intrinsic_store_deref ||
                  intr->intrinsic == nir_intrinsic_store_deref_block_intel;
               if (!load && !store)
                  continue;

               nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
               if (!deref)
                  continue;

               /* A BDA load or atomic can alias any storage buffer in the
                * shader, so every SSBO store must be guarded when the shader
                * also reads through nir_var_mem_global. */
               if (pass == 0 && load && (deref->modes & nir_var_mem_global)) {
                  read_unknown = true;
                  continue;
               }

               if (!(deref->modes & nir_var_mem_ssbo))
                  continue;

               const int64_t binding = ssbo_deref_binding(deref);
               if (pass == 0 && load) {
                  if (binding < 0)
                     read_unknown = true;
                  else if (!binding_in(&read, binding))
                     util_dynarray_append(&read, binding);
               } else if (pass == 1 && store &&
                          (read_unknown || binding < 0 ||
                           binding_in(&read, binding))) {
                  found = true;
                  if (!stores)
                     goto out;
                  _mesa_set_add(stores, intr);
               }
            }
         }
      }
   }

out:
   util_dynarray_fini(&read);
   return found;
}

bool
hk_nir_has_sparse_guarded_ssbo_stores(nir_shader *nir)
{
   return collect_sparse_guarded_stores(nir, NULL);
}

/* Rebuild the derefs from root to deref on top of lowered.
 *
 * Use the parent chain, not nir_deref_path: the path leaves out casts that
 * keep the type, and such a cast can still set the pointer stride. An untyped
 * pointer is cast to a byte pointer that way (ptr_stride 0 to 1), so a
 * ptr_as_array rebuilt from the path would index with stride 0 and drop its
 * offset.
 */
static nir_deref_instr *
rebuild_buffer_deref(nir_builder *b, nir_deref_instr *lowered,
                     nir_deref_instr *root, nir_deref_instr *deref)
{
   if (deref == root)
      return lowered;

   nir_deref_instr *parent =
      rebuild_buffer_deref(b, lowered, root, nir_deref_instr_parent(deref));
   return nir_build_deref_follower(b, parent, deref);
}

static bool
lower_sparse_buffer_deref(nir_builder *b, nir_intrinsic_instr *intr,
                          void *_data)
{
   const struct lower_descriptors_ctx *ctx = _data;
   if (!is_buffer_deref_access(intr->intrinsic))
      return false;

   const bool is_load = intr->intrinsic == nir_intrinsic_load_deref ||
                        intr->intrinsic == nir_intrinsic_load_deref_block_intel;
   const bool is_store =
      intr->intrinsic == nir_intrinsic_store_deref ||
      intr->intrinsic == nir_intrinsic_store_deref_block_intel;
   if (ctx->sparse_soft_unmapped &&
       (is_load ||
        (is_store && ctx->sparse_guarded_stores &&
         !_mesa_set_search(ctx->sparse_guarded_stores, intr))))
      return false;

   nir_deref_instr *leaf = nir_src_as_deref(intr->src[0]);
   if (!leaf || !(leaf->modes & nir_var_mem_ssbo))
      return false;

   nir_deref_path path;
   nir_deref_path_init(&path, leaf, NULL);
   nir_deref_instr *root = path.path[0];
   const unsigned expected_comps =
      storage_address_is_64bit(ctx) ? 4 : (storage_address_has_map(ctx) ? 5 : 4);
   const unsigned expected_bits = storage_address_is_64bit(ctx) ? 64 : 32;
   if (root->deref_type != nir_deref_type_cast ||
       root->parent.ssa->num_components != expected_comps ||
       root->parent.ssa->bit_size != expected_bits) {
      nir_deref_path_finish(&path);
      return false;
   }

   b->cursor = nir_before_instr(&intr->instr);

   nir_def *addr = root->parent.ssa;
   nir_def *base =
      storage_address_is_64bit(ctx)
         ? nir_channel(b, addr, 0)
         : nir_pack_64_2x32(b, nir_trim_vector(b, addr, 2));
   nir_def *resident = NULL;

   if (is_load || is_buffer_deref_atomic(intr->intrinsic) ||
       (is_store && ctx->sparse_soft_unmapped)) {
      static_assert(AIL_PAGESIZE == (1u << 14), "update shader lookup");

      nir_def *map_page =
         storage_address_is_64bit(ctx)
            ? nir_u2u32(b, nir_channel(b, addr, 3))
            : nir_channel(b, addr, storage_address_has_map(ctx) ? 4 : 3);
      nir_def *has_map = nir_ine_imm(b, map_page, 0);

      /* Ordinary buffers have no residency map. Keep their accesses on the
       * direct path via a dont_flatten guard and do not mark the map header or
       * bitmap loads ACCESS_CAN_SPECULATE: conditional simplification folds
       * `has_map` to true inside the branch, so ACCESS_CAN_SPECULATE would let
       * preamble/LICM hoist a raw `map_page << 14` load (VA 0x0 for ordinary
       * buffers) out of the branch. Without ACCESS_CAN_SPECULATE, uniform
       * top-level checks still hoist inside a reconstructed `if (has_map)`. */
      nir_if *map_if = nir_push_if(b, has_map);
      map_if->control = nir_selection_control_dont_flatten;
      nir_def *map_base =
         nir_ishl_imm(b, nir_u2u64(b, map_page), 14);
      nir_def *resource_base = nir_load_global_constant(
         b, 1, 64,
         nir_iadd_imm(b, map_base,
                      offsetof(struct hk_sparse_buffer_map_header,
                               resource_base)),
         .align_mul = alignof(uint64_t),
         .access = ACCESS_CAN_REORDER);
      nir_def *page_count = nir_load_global_constant(
         b, 1, 32,
         nir_iadd_imm(b, map_base,
                      offsetof(struct hk_sparse_buffer_map_header,
                               page_count)),
         .align_mul = alignof(uint32_t),
         .access = ACCESS_CAN_REORDER);
      nir_def *cur_addr =
         storage_address_is_64bit(ctx)
            ? nir_vector_insert_imm(b, addr, nir_imm_int64(b, 0), 3)
            : (storage_address_has_map(ctx)
                  ? addr
                  : nir_vector_insert_imm(b, addr, nir_imm_int(b, 0), 3));
      for (unsigned k = 1; path.path[k]; ++k) {
         cur_addr = nir_explicit_io_address_from_deref(
            b, path.path[k], cur_addr, ctx->ssbo_addr_format);
      }
      nir_def *byte_offset =
         nir_channel(b, cur_addr, storage_address_is_64bit(ctx) ? 2 : 3);
      nir_def *rw_base = nir_iand_imm(b, base, ~ctx->sparse_ro_offset);
      nir_def *access_addr =
         nir_iadd(b, rw_base,
                  storage_address_is_64bit(ctx) ? byte_offset
                                                : nir_u2u64(b, byte_offset));
      nir_def *resource_offset = nir_isub(b, access_addr, resource_base);
      nir_def *page = nir_ushr_imm(b, resource_offset, 14);
      nir_def *page_in_range = nir_ult(b, page, nir_u2u64(b, page_count));
      /* When page_in_range holds, page < page_count <= UINT32_MAX fits in
       * 32 bits, so ((page32 >> 5) + header_words) << 2 fits in 30 bits
       * (<= 0x2000000c) with no 64-bit shift or carry, and avoids hoisting a
       * separate 64-bit map_base + header add (with carry) per sparse buffer
       * into @preamble. */
      static_assert((sizeof(struct hk_sparse_buffer_map_header) % 4) == 0 &&
                       sizeof(struct hk_sparse_buffer_map_header) <= 64,
                    "bitmap header offset fits in 32-bit word offset");
      nir_def *page32 = nir_u2u32(b, page);
      nir_def *word_idx = nir_iadd_imm(
         b, nir_ushr_imm(b, page32, 5),
         sizeof(struct hk_sparse_buffer_map_header) / 4);
      nir_def *map_addr =
         nir_iadd(b, map_base, nir_u2u64(b, nir_ishl_imm(b, word_idx, 2)));
      nir_def *safe_map_addr = nir_bcsel(
         b, page_in_range, map_addr, nir_imm_int64(b, AGX_ZERO_PAGE_ADDRESS));
      nir_def *resident_word = nir_load_global_constant(
         b, 1, 32, safe_map_addr, .align_mul = sizeof(uint32_t),
         .access = ACCESS_CAN_REORDER);
      /* A variable MASK, not `(word >> (page & 31)) & 1`: that shape folds
       * into a one-bit ubitfield_extract whose offset never gets AGX's shift
       * mask back, so a buffer past the first bitmap word (512 KB) reads its
       * residency from the raw page number.  See the same note in
       * agx_nir_lower_texture.c's lower_sparse_buffer_texture(). */
      nir_def *resident_bit = nir_iand(
         b, resident_word,
         nir_ishl(b, nir_imm_int(b, 1), nir_iand_imm(b, page32, 31)));
      resident = nir_iand(b, page_in_range, nir_ine_imm(b, resident_bit, 0));

      if (is_load) {
         nir_def *zero_base = nir_ior_imm(b, base, ctx->sparse_ro_offset);
         base = nir_bcsel(b, resident, base, zero_base);
      }

      nir_def *mapped_base = base;
      nir_def *mapped_resident = resident;
      nir_push_else(b, map_if);
      nir_def *direct_base =
         storage_address_is_64bit(ctx)
            ? nir_channel(b, addr, 0)
            : nir_pack_64_2x32(b, nir_trim_vector(b, addr, 2));
      nir_def *direct_resident = nir_imm_true(b);
      nir_pop_if(b, map_if);
      base = nir_if_phi(b, mapped_base, direct_base);
      resident = nir_if_phi(b, mapped_resident, direct_resident);
   }

   nir_def *lowered_addr;
   if (storage_address_is_64bit(ctx)) {
      lowered_addr = nir_vec4(b, base, nir_channel(b, addr, 1),
                              nir_channel(b, addr, 2), nir_imm_int64(b, 0));
   } else {
      lowered_addr =
         nir_vec4(b, nir_unpack_64_2x32_split_x(b, base),
                  nir_unpack_64_2x32_split_y(b, base), nir_channel(b, addr, 2),
                  nir_imm_int(b, 0));
      if (storage_address_has_map(ctx)) {
         nir_def *parts[] = {nir_channel(b, lowered_addr, 0),
            nir_channel(b, lowered_addr, 1), nir_channel(b, lowered_addr, 2),
            nir_channel(b, addr, 3), nir_imm_int(b, 0)};
         lowered_addr = nir_vec(b, parts, 5);
      }
   }
   nir_deref_instr *lowered = nir_build_deref_cast_with_alignment(
      b, lowered_addr, root->modes, root->type, root->cast.ptr_stride,
      root->cast.align_mul, root->cast.align_offset);

   lowered = rebuild_buffer_deref(b, lowered, root, leaf);

   nir_src_rewrite(&intr->src[0], &lowered->def);
   nir_deref_path_finish(&path);

   if (is_store && resident) {
      if (ctx->sparse_guarded_stores)
         _mesa_set_remove_key(ctx->sparse_guarded_stores, intr);
      nir_if *nif = nir_push_if(b, resident);
      nir_instr_remove(&intr->instr);
      nir_builder_instr_insert(b, &intr->instr);
      nir_pop_if(b, nif);
   }

   if (is_buffer_deref_atomic(intr->intrinsic)) {
      assert(resident != NULL);
      const bool return_value = !nir_def_is_unused(&intr->def);
      nir_def old_result;

      if (return_value) {
         old_result = intr->def;
         list_replace(&intr->def.uses, &old_result.uses);
         nir_def_init(&intr->instr, &intr->def, old_result.num_components,
                      old_result.bit_size);
      }

      nir_if *nif = nir_push_if(b, resident);
      nir_instr_remove(&intr->instr);
      nir_builder_instr_insert(b, &intr->instr);

      if (return_value) {
         nir_push_else(b, nif);
         nir_def *zero =
            nir_imm_zero(b, old_result.num_components, old_result.bit_size);
         nir_pop_if(b, nif);
         nir_def *result = nir_if_phi(b, &intr->def, zero);
         result->divergent = old_result.divergent;
         nir_def_rewrite_uses(&old_result, result);
      } else {
         nir_pop_if(b, nif);
      }
   }

   return true;
}

bool
hk_desc_index_clamped(const struct vk_pipeline_robustness_state *rs)
{
   return rs->storage_buffers !=
             VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT ||
          rs->uniform_buffers !=
             VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT ||
          rs->images != VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_DISABLED_EXT;
}

bool
hk_nir_lower_descriptors_ex(nir_shader *nir,
                            const struct vk_pipeline_robustness_state *rs,
                            uint32_t set_layout_count,
                            struct vk_descriptor_set_layout *const *set_layouts,
                            bool sparse_buffer_residency,
                            bool sparse_soft_unmapped,
                            bool defer_sparse_ssbo,
                            bool ssbo_addr_has_map,
                            uint64_t sparse_ro_offset, bool scaled_sampling,
                            bool sampler_has_lod_bias, bool d3d_nearest_mip,
                            bool coherent_images_in_memory,
                            bool m5_store_window,
                            bool lower_array_cube_lod_query,
                            bool gen5_shadow_gather_border,
                            bool soft_fault, bool gen10_alt_border,
                            bool defer_g17p_lod_bias)
{
   struct lower_descriptors_ctx ctx = {
      .stage = nir->info.stage,
      .coherent_images_in_memory = coherent_images_in_memory,
      .m5_store_window = m5_store_window,
      .lower_array_cube_lod_query = lower_array_cube_lod_query,
      .gen5_shadow_gather_border = gen5_shadow_gather_border,
      .gen10_alt_border = gen10_alt_border,
      .defer_g17p_lod_bias = defer_g17p_lod_bias,
      .soft_fault = soft_fault,
      .scaled_sampling = scaled_sampling,
      .sampler_has_lod_bias = sampler_has_lod_bias,
      .d3d_nearest_mip = d3d_nearest_mip,
      .sparse_buffer_residency = sparse_buffer_residency,
      .sparse_soft_unmapped = sparse_soft_unmapped,
      .sparse_ro_offset = sparse_ro_offset,
      .clamp_desc_array_bounds = hk_desc_index_clamped(rs),

      .ssbo_addr_format = hk_buffer_addr_format(
         rs->storage_buffers, rs->null_storage_buffer_descriptor, false,
         rs->shader_64bit_indexing || nir->info.shader_64bit_indexing),
      .ubo_addr_format = hk_ubo_addr_format(rs->uniform_buffers),
   };

   assert(set_layout_count <= HK_MAX_SETS);
   for (uint32_t s = 0; set_layouts && s < MIN2(set_layout_count, HK_MAX_SETS); s++) {
      if (set_layouts[s] != NULL) {
         ctx.set_layouts[s] = vk_to_hk_descriptor_set_layout(set_layouts[s]);
         const unsigned generation =
            ctx.set_layouts[s]->descriptor_generation;
         assert(!ctx.descriptor_generation ||
                ctx.descriptor_generation == generation);
         ctx.descriptor_generation = generation;
         ctx.border_swizzle_from_image |=
            ctx.set_layouts[s]->border_swizzle_from_image;
      }
   }

   ctx.ssbo_addr_format = hk_buffer_addr_format(
      rs->storage_buffers, rs->null_storage_buffer_descriptor,
      ssbo_addr_has_map ||
      ctx.descriptor_generation == AGX_DESCRIPTOR_GENERATION_10,
      rs->shader_64bit_indexing || nir->info.shader_64bit_indexing);

   /* First lower everything but complex SSBOs, then lower complex SSBOs.
    *
    * TODO: See if we can unify this, not sure if the fast path matters on
    * Apple. This is inherited from NVK.
    */
   const bool has_npot_offset = shader_scan_npot_offset_state(nir, &ctx);
   const nir_metadata preserved =
      ctx.coherent_images_in_memory || ctx.m5_store_window ||
      ctx.gen5_shadow_gather_border || has_npot_offset
         ? nir_metadata_none : nir_metadata_control_flow;
   const bool lower_sparse =
      ctx.sparse_buffer_residency && !defer_sparse_ssbo &&
      (ctx.descriptor_generation == 9 || ctx.descriptor_generation == 10);
   bool pass_sparse_opt = false;
   if (lower_sparse && ctx.sparse_soft_unmapped) {
      /* Loads that only feed a partial store back, and dead loads, must not
       * make their binding look read. */
      pass_sparse_opt |= nir_opt_copy_prop_vars(nir);
      pass_sparse_opt |= nir_opt_dead_write_vars(nir);
      pass_sparse_opt |= nir_opt_copy_prop(nir);
      pass_sparse_opt |= nir_opt_dce(nir);
      ctx.sparse_guarded_stores = _mesa_pointer_set_create(NULL);
      collect_sparse_guarded_stores(nir, ctx.sparse_guarded_stores);
   }

   bool pass_npot_offset = false;
   if (has_npot_offset)
      pass_npot_offset = lower_npot_texel_offset_shader(nir, &ctx);

   bool pass_lower_descriptors = nir_shader_instructions_pass(
      nir, try_lower_descriptors_instr, preserved, &ctx);
   if (pass_npot_offset)
      nir_lower_vars_to_ssa(nir);

   bool pass_lower_ssbo = nir_shader_intrinsics_pass(
      nir, lower_ssbo_descriptor, nir_metadata_control_flow, &ctx);

   bool pass_sparse_buffers = false;
   if (lower_sparse) {
      pass_sparse_buffers = nir_shader_intrinsics_pass(
         nir, lower_sparse_buffer_deref, nir_metadata_none, &ctx);
   }
   if (ctx.sparse_guarded_stores)
      _mesa_set_destroy(ctx.sparse_guarded_stores, NULL);

   return pass_sparse_opt || pass_npot_offset || pass_lower_descriptors ||
          pass_lower_ssbo || pass_sparse_buffers;
}

bool
hk_nir_lower_descriptors(nir_shader *nir,
                         const struct vk_pipeline_robustness_state *rs,
                         uint32_t set_layout_count,
                         struct vk_descriptor_set_layout *const *set_layouts,
                         bool sparse_buffer_residency,
                         bool sparse_soft_unmapped,
                         uint64_t sparse_ro_offset, bool scaled_sampling,
                         bool sampler_has_lod_bias, bool d3d_nearest_mip,
                         bool coherent_images_in_memory,
                         bool m5_store_window,
                         bool lower_array_cube_lod_query,
                         bool gen5_shadow_gather_border)
{
   return hk_nir_lower_descriptors_ex(
      nir, rs, set_layout_count, set_layouts, sparse_buffer_residency,
      sparse_soft_unmapped, false, false, sparse_ro_offset, scaled_sampling,
      sampler_has_lod_bias, d3d_nearest_mip, coherent_images_in_memory,
      m5_store_window, lower_array_cube_lod_query,
      gen5_shadow_gather_border, false, false, false);
}

/* Insert the storage-buffer guards that hk_nir_lower_descriptors_ex() left
 * out with defer_sparse_ssbo. Each store is guarded on the page of its first
 * byte, like there; hk_lower_nir_ex() keeps deferred stores from merging
 * across a page boundary. */
bool
hk_nir_lower_sparse_ssbo_derefs(nir_shader *nir,
                                nir_address_format ssbo_addr_format,
                                bool sparse_soft_unmapped,
                                uint64_t sparse_ro_offset)
{
   struct lower_descriptors_ctx ctx = {
      .descriptor_generation = AGX_DESCRIPTOR_GENERATION_10,
      .ssbo_addr_format = ssbo_addr_format,
      .sparse_buffer_residency = true,
      .sparse_soft_unmapped = sparse_soft_unmapped,
      .sparse_ro_offset = sparse_ro_offset,
   };

   if (sparse_soft_unmapped) {
      ctx.sparse_guarded_stores = _mesa_pointer_set_create(NULL);
      collect_sparse_guarded_stores(nir, ctx.sparse_guarded_stores);
   }

   bool progress = nir_shader_intrinsics_pass(
      nir, lower_sparse_buffer_deref, nir_metadata_none, &ctx);

   if (ctx.sparse_guarded_stores)
      _mesa_set_destroy(ctx.sparse_guarded_stores, NULL);

   return progress;
}

/* Post-descriptor M5 store-window lowering (G17G/G17D; G17S/G17C use native
 * layer operands and never call this). Runs in hk_lower_nir_post_tex() right before
 * agx_nir_lower_texture_with_buffer_metadata() so layered storage-image
 * shaders can compile with zero store-window overhead when active_mask == 0,
 * a 2-instruction 2D store redirect when only HK_STORE_WINDOW_2D views
 * exist (leaving atomics completely untouched), and full tiled-window lowering
 * only if a >HK_M5_STORE_MAX_SLICES tiled view is created. */
bool
hk_nir_lower_store_window_post_desc(nir_shader *nir, uint8_t active_mask)
{
   active_mask &= HK_STORE_WINDOW_MASK;
   if (!active_mask)
      return false;

   bool progress = false;
   nir_foreach_function_impl(impl, nir) {
      struct util_dynarray targets = UTIL_DYNARRAY_INIT;
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            const bool atomic_rmw =
               intr->intrinsic == nir_intrinsic_bindless_image_atomic ||
               intr->intrinsic == nir_intrinsic_bindless_image_atomic_swap;
            const bool atomic_load64 =
               intr->intrinsic == nir_intrinsic_bindless_image_load &&
               (nir_intrinsic_access(intr) & ACCESS_ATOMIC) &&
               intr->def.bit_size == 64;
            const bool atomic_store64 =
               intr->intrinsic == nir_intrinsic_bindless_image_store &&
               (nir_intrinsic_access(intr) & ACCESS_ATOMIC) &&
               nir_src_bit_size(intr->src[3]) == 64;
            const bool atomic = atomic_rmw || atomic_load64 || atomic_store64;
            if (intr->intrinsic != nir_intrinsic_bindless_image_store &&
                !atomic)
               continue;

            const enum glsl_sampler_dim dim = nir_intrinsic_image_dim(intr);
            const bool is_1d = dim == GLSL_SAMPLER_DIM_1D;
            if (dim != GLSL_SAMPLER_DIM_CUBE &&
                !(nir_intrinsic_image_array(intr) &&
                  (is_1d || dim == GLSL_SAMPLER_DIM_2D)))
               continue;

            if ((atomic || dim == GLSL_SAMPLER_DIM_CUBE) &&
                !(active_mask & HK_STORE_WINDOW_TILED))
               continue;

            util_dynarray_append(&targets, intr);
         }
      }

      if (util_dynarray_num_elements(&targets, nir_intrinsic_instr *) == 0) {
         util_dynarray_fini(&targets);
         continue;
      }

      nir_builder b = nir_builder_create(impl);
      util_dynarray_foreach(&targets, nir_intrinsic_instr *, intrp) {
         nir_intrinsic_instr *intr = *intrp;
         const bool atomic_rmw =
            intr->intrinsic == nir_intrinsic_bindless_image_atomic ||
            intr->intrinsic == nir_intrinsic_bindless_image_atomic_swap;
         const bool atomic_load64 =
            intr->intrinsic == nir_intrinsic_bindless_image_load &&
            (nir_intrinsic_access(intr) & ACCESS_ATOMIC) &&
            intr->def.bit_size == 64;
         const bool atomic_store64 =
            intr->intrinsic == nir_intrinsic_bindless_image_store &&
            (nir_intrinsic_access(intr) & ACCESS_ATOMIC) &&
            nir_src_bit_size(intr->src[3]) == 64;
         const bool is_1d =
            nir_intrinsic_image_dim(intr) == GLSL_SAMPLER_DIM_1D;

         b.cursor = nir_before_instr(&intr->instr);
         nir_def *pbe = intr->src[0].ssa;
         nir_def *pbe_addr = nir_load_from_texture_handle_agx(&b, pbe);
         lower_store_window_emit(&b, intr, pbe, pbe_addr, NULL, NULL, true,
                                    atomic_rmw, atomic_load64, atomic_store64,
                                    is_1d, active_mask);
      }

      util_dynarray_fini(&targets);
      progress |= nir_progress(true, impl, nir_metadata_none);
   }

   return progress;
}

uint8_t
hk_nir_npot_offset_candidate_mask(const nir_shader *nir)
{
   uint8_t mask = 0;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_tex)
               continue;
            const nir_tex_instr *tex = nir_instr_as_tex(instr);
            if (tex->backend_flags & HK_TEXTURE_FLAG_NPOT_OFFSET)
               mask |= HK_NPOT_OFFSET_BASIC;
            if (tex->backend_flags & HK_TEXTURE_FLAG_NPOT_OFFSET_TXF)
               mask |= HK_NPOT_OFFSET_BASIC | HK_NPOT_OFFSET_FRAC_LOD;
            if (mask == HK_NPOT_OFFSET_MASK)
               return mask;
         }
      }
   }
   return mask;
}

static uint32_t
npot_cf_list_flags(const struct exec_list *list)
{
   uint32_t flags = 0;
   foreach_list_typed(nir_cf_node, node, node, list) {
      switch (node->type) {
      case nir_cf_node_block: {
         nir_block *block = nir_cf_node_as_block(node);
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_tex)
               flags |= nir_instr_as_tex(instr)->backend_flags &
                        (HK_TEXTURE_FLAG_NPOT_OFFSET |
                         HK_TEXTURE_FLAG_NPOT_OFFSET_TXF |
                         HK_TEXTURE_FLAG_NPOT_OFFSET_ORIG);
         }
         break;
      }
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         flags |= npot_cf_list_flags(&nif->then_list);
         flags |= npot_cf_list_flags(&nif->else_list);
         break;
      }
      case nir_cf_node_loop: {
         nir_loop *loop = nir_cf_node_as_loop(node);
         flags |= npot_cf_list_flags(&loop->body);
         if (nir_loop_has_continue_construct(loop))
            flags |= npot_cf_list_flags(&loop->continue_list);
         break;
      }
      default:
         break;
      }
   }
   return flags;
}

static bool
npot_def_uses_flag(const nir_def *def, uint32_t flag, unsigned depth)
{
   if (!def || depth == 0)
      return false;
   const nir_instr *instr = nir_def_instr(def);
   if (instr->type == nir_instr_type_tex)
      return (nir_instr_as_tex(instr)->backend_flags & flag) != 0;
   if (instr->type == nir_instr_type_alu) {
      const nir_alu_instr *alu = nir_instr_as_alu(instr);
      for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; ++i) {
         if (npot_def_uses_flag(alu->src[i].src.ssa, flag, depth - 1))
            return true;
      }
   } else if (instr->type == nir_instr_type_phi) {
      const nir_phi_instr *phi = nir_instr_as_phi(instr);
      nir_foreach_phi_src(src, phi) {
         if (npot_def_uses_flag(src->src.ssa, flag, depth - 1))
            return true;
      }
   }
   return false;
}

static void
npot_collect_prune_ifs(struct exec_list *list, uint32_t drop_flags,
                       uint32_t keep_flags, uint32_t require_else_flags,
                       struct util_dynarray *out)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         const uint32_t then_f = npot_cf_list_flags(&nif->then_list);
         const uint32_t else_f = npot_cf_list_flags(&nif->else_list);
         if ((then_f & drop_flags) && !(then_f & keep_flags) &&
             !(else_f & drop_flags) &&
             (!require_else_flags || (else_f & require_else_flags))) {
            util_dynarray_append(out, nif);
         } else {
            npot_collect_prune_ifs(&nif->then_list, drop_flags, keep_flags,
                                   require_else_flags, out);
            npot_collect_prune_ifs(&nif->else_list, drop_flags, keep_flags,
                                   require_else_flags, out);
         }
      } else if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         npot_collect_prune_ifs(&loop->body, drop_flags, keep_flags,
                                require_else_flags, out);
         if (nir_loop_has_continue_construct(loop))
            npot_collect_prune_ifs(&loop->continue_list, drop_flags, keep_flags,
                                   require_else_flags, out);
      }
   }
}

bool
hk_nir_prune_npot_offset(nir_shader *nir, uint8_t keep_mask)
{
   keep_mask &= HK_NPOT_OFFSET_MASK;
   bool progress = false;

   if (!(keep_mask & HK_NPOT_OFFSET_FRAC_LOD)) {
      nir_foreach_function_impl(impl, nir) {
         struct util_dynarray ifs = UTIL_DYNARRAY_INIT;
         npot_collect_prune_ifs(&impl->body, HK_TEXTURE_FLAG_NPOT_OFFSET_TXF,
                                HK_TEXTURE_FLAG_NPOT_OFFSET |
                                   HK_TEXTURE_FLAG_NPOT_OFFSET_ORIG,
                                0u, &ifs);
         if (ifs.size) {
            util_dynarray_foreach(&ifs, nir_if *, np) {
               nir_builder b = nir_builder_at(nir_before_cf_node(&(*np)->cf_node));
               nir_src_rewrite(&(*np)->condition, nir_imm_false(&b));
            }
            progress |= nir_progress(true, impl, nir_metadata_control_flow);
         }
         util_dynarray_fini(&ifs);
      }
   }

   if (!(keep_mask & HK_NPOT_OFFSET_BASIC)) {
      nir_foreach_function_impl(impl, nir) {
         struct util_dynarray ifs = UTIL_DYNARRAY_INIT;
         npot_collect_prune_ifs(&impl->body,
                                HK_TEXTURE_FLAG_NPOT_OFFSET |
                                   HK_TEXTURE_FLAG_NPOT_OFFSET_TXF,
                                HK_TEXTURE_FLAG_NPOT_OFFSET_ORIG,
                                HK_TEXTURE_FLAG_NPOT_OFFSET_ORIG, &ifs);
         bool impl_progress = false;
         if (ifs.size) {
            util_dynarray_foreach(&ifs, nir_if *, np) {
               nir_builder b = nir_builder_at(nir_before_cf_node(&(*np)->cf_node));
               nir_src_rewrite(&(*np)->condition, nir_imm_false(&b));
            }
            impl_progress = true;
         }
         util_dynarray_fini(&ifs);

         /* Also fold branchless AGX_TEXTURE_FLAG_CLAMP_TO_0 selects back to
          * their untouched orig sample when BASIC lowering is disabled. */
         nir_foreach_block(block, impl) {
            nir_foreach_instr_safe(instr, block) {
               if (instr->type != nir_instr_type_alu)
                  continue;
               nir_alu_instr *alu = nir_instr_as_alu(instr);
               if (alu->op != nir_op_bcsel)
                  continue;
               nir_def *orig_def = alu->src[2].src.ssa;
               nir_instr *orig_instr = nir_def_instr(orig_def);
               if (orig_instr->type != nir_instr_type_tex)
                  continue;
               nir_tex_instr *orig_tex = nir_instr_as_tex(orig_instr);
               if (!(orig_tex->backend_flags & AGX_TEXTURE_FLAG_CLAMP_TO_0) ||
                   (orig_tex->backend_flags & HK_TEXTURE_FLAG_NPOT_OFFSET))
                  continue;
               if (!npot_def_uses_flag(alu->src[1].src.ssa,
                                       HK_TEXTURE_FLAG_NPOT_OFFSET, 8))
                  continue;
               nir_def_replace(&alu->def, orig_def);
               impl_progress = true;
            }
         }

         if (impl_progress)
            progress |= nir_progress(true, impl, nir_metadata_control_flow);
      }
   }

   if (progress) {
      bool cf_prog;
      do {
         cf_prog = false;
         cf_prog |= nir_opt_dead_cf(nir);
         cf_prog |= nir_opt_dce(nir);
      } while (cf_prog);
   }

   /* Clear transient marker bits so downstream passes see plain tex ops. */
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_tex) {
               nir_instr_as_tex(instr)->backend_flags &=
                  ~(HK_TEXTURE_FLAG_NPOT_OFFSET |
                    HK_TEXTURE_FLAG_NPOT_OFFSET_TXF |
                    HK_TEXTURE_FLAG_NPOT_OFFSET_ORIG);
            }
         }
      }
   }

   return progress;
}
