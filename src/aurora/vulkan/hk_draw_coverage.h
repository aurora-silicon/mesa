/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include "hk_buffer.h"
#include "hk_cmd_buffer.h"
#include "hk_frame_anatomy.h"
#include <math.h>

/* This reference is valid for the lifetime of a submitted draw, just like
 * its GPU address. Do not sample application bytes during recording. */
static inline const char *
hk_cover_input_miss(struct hk_cover_input input)
{
   struct hk_device_memory *mem = input.mem;
   const char *miss = hk_cover_range_miss(mem, input.offset, input.size);
   if (miss)
      return miss;
   if (p_atomic_read(&mem->has_image_binding))
      return "image_alias";
   if (p_atomic_read(&mem->cover_bda)) {
      const struct hk_device *dev = (const struct hk_device *)mem->vk.base.device;
      if (!dev || p_atomic_read(&dev->cover_physical_writes))
         return unlikely(mem->cover_notes) ? "gpu_written(bda)" : "bda";
   }
   return NULL;
}

/* For a dynamic descriptor, require the original address and the entire
 * offset-adjusted range to lie in the same live binding. A neighbouring
 * buffer in the same slab must never extend the descriptor's bounds. */
static inline const char *
hk_cover_bind(struct hk_device *dev, struct hk_cover_input *input,
              struct hk_addr_range range, uint32_t usage, uint64_t original)
{
   if (!range.range || range.range > INT32_MAX || original > range.addr ||
       range.addr > UINT64_MAX - range.range)
      return "bounds";

   const char *miss = "memory";
   simple_mtx_lock(&dev->image_va_binds_lock);
   struct rb_node *node = rb_tree_search(&dev->cover_inputs, &original,
                                         hk_cover_input_compare);
   bool rejected = !node;
   if (node) {
      struct hk_device_memory *mem =
         rb_node_data(struct hk_device_memory, node, cover_node);
      const uint64_t base = hk_device_memory_addr(mem);
      const uint64_t offset = range.addr - base;
      rejected = mem->cover_reject != NULL;
      if (!rejected) {
         miss = "bounds";
         list_for_each_entry(struct hk_buffer, buf, &mem->buffer_va_binds,
                             va_bind_link) {
            if (original - base < buf->va_bind_lo ||
                offset >= buf->va_bind_hi ||
                range.range > buf->va_bind_hi - offset)
               continue;
            if (!(buf->vk.usage & usage)) {
               miss = "usage";
               continue;
            }
            *input = (struct hk_cover_input){mem, offset, range.range};
            miss = hk_cover_input_miss(*input);
            break;
         }
      }
   }
   simple_mtx_unlock(&dev->image_va_binds_lock);
   if (unlikely(rejected && dev->frame_anatomy))
      hk_frame_anatomy_cover_miss(dev, original, usage);
   return miss;
}

/* A push layout need not survive recording. Keep the offset the shader
 * was compiled to read (+1, reserving zero for an unknown binding). */
static inline uint16_t
hk_cover_push_ubo(const struct hk_descriptor_set_layout *layout, unsigned binding)
{
   if (!(layout->vk.flags & VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR) ||
       binding >= layout->binding_count)
      return 0;
   const struct hk_descriptor_set_binding_layout *b = &layout->binding[binding];
   if (b->type != VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER || b->array_size != 1 ||
       b->flags || b->stride != sizeof(struct hk_buffer_address) ||
       b->offset >= UINT16_MAX)
      return 0;
   return b->offset + 1;
}

static inline const char *
hk_cover_bind_matrix(struct hk_device *dev, struct hk_cover_input *input,
                     const struct hk_descriptor_state *desc,
                     struct hk_vs_position p)
{
   if (p.set >= HK_MAX_SETS)
      return "ubo_type";
   const uint32_t bit = BITFIELD_BIT(p.set);
   if ((desc->buffer_active | desc->uab_sets_mask) & bit)
      return "ubo_mutable";

   struct hk_buffer_address addr;
   uint64_t original;
   if (desc->push_active & bit) {
      const struct hk_push_descriptor_set *push = desc->push[p.set];
      if (!push || !p.push_ubo || push->size > sizeof(push->data))
         return "ubo_type";
      const uint32_t off = p.push_ubo - 1;
      if (off > push->size || sizeof(addr) > push->size - off)
         return "bounds";
      memcpy(&addr, push->data + off, sizeof(addr));
      original = addr.base_addr;
   } else {
      const struct hk_descriptor_set *set = desc->sets[p.set];
      if (!set || set->update_after_bind || !set->layout ||
          set->layout->has_update_after_bind ||
          p.binding >= set->layout->binding_count)
         return "ubo_type";
      const struct hk_descriptor_set_binding_layout *b =
         &set->layout->binding[p.binding];
      if (b->array_size != 1 || b->flags)
         return "ubo_type";
      if (b->type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC) {
         /* hk_bind_descriptor_sets already added the dynamic offset, on
          * both the full bind and the offset-only fast path. */
         const unsigned j = b->dynamic_buffer_index;
         const unsigned slot = desc->root.set_dynamic_buffer_start[p.set] + j;
         if (!(desc->dynbuf_valid_mask & bit) ||
             j >= set->layout->vk.dynamic_descriptor_count ||
             slot >= HK_MAX_DYNAMIC_BUFFERS || slot >= desc->dynamic_buffer_end)
            return "bounds";
         addr = desc->root.dynamic_buffers[slot];
         original = set->dynamic_buffers[j].base_addr;
         if (addr.base_addr < original || addr.base_addr - original > UINT32_MAX ||
             addr.size != set->dynamic_buffers[j].size)
            return "bounds";
      } else {
         if (b->type != VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER || !set->mapped_ptr ||
             b->stride != sizeof(addr) || b->offset > set->size ||
             sizeof(addr) > set->size - b->offset)
            return "ubo_type";
         memcpy(&addr, (const uint8_t *)set->mapped_ptr + b->offset, sizeof(addr));
         original = addr.base_addr;
      }
   }
   if (addr.sparse_map_page || p.offset > addr.size || addr.size - p.offset < 64 ||
       (addr.base_addr & 3))
      return "bounds";
   const char *miss =
      hk_cover_bind(dev, input, (struct hk_addr_range){addr.base_addr, addr.size},
                    VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, original);
   if (!miss) {
      input->offset += p.offset;
      input->size = 64;
   }
   return miss;
}

static inline const char *
hk_cover_record(struct hk_cmd_buffer *cmd, struct hk_cover_draw *out,
                struct hk_vs_position p, struct agx_draw draw,
                enum hk_vs_cover_shape shape, enum hk_vs_cover_winding required)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const struct hk_graphics_state *gfx = &cmd->state.gfx;
   const struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   const struct vk_vertex_input_state *vi = dyn->vi;
   if (agx_is_indirect(draw.b) || draw.start_instance || draw.b.count[1] != 1 ||
       draw.restart || p.components < 2 || p.components > 4 ||
       draw.b.count[0] != (shape == HK_VS_COVER_TRI3 ? 3 :
                           shape == HK_VS_COVER_QUAD6_LIST ? 6 : 4) ||
       !vi || p.attrib >= 32 || !(vi->attributes_valid & BITFIELD_BIT(p.attrib)))
      return "vertex";

   struct vk_vertex_attribute_state a = vi->attributes[p.attrib];
   if (a.binding >= AGX_MAX_VBUFS || !(vi->bindings_valid & BITFIELD_BIT(a.binding)) ||
       vi->bindings[a.binding].input_rate != VK_VERTEX_INPUT_RATE_VERTEX)
      return "vertex";
   const unsigned n = a.format == VK_FORMAT_R32G32_SFLOAT ? 2 :
                      a.format == VK_FORMAT_R32G32B32_SFLOAT ? 3 :
                      a.format == VK_FORMAT_R32G32B32A32_SFLOAT ? 4 : 0;
   uint32_t stride = dyn->vi_binding_strides[a.binding];
   struct hk_addr_range vb = gfx->vb[a.binding];
   if (!n || n < p.components || ((vb.addr | a.offset | stride) & 3) ||
       a.offset > stride || stride - a.offset < 4 * n || a.offset >= vb.range)
      return "vertex";

   struct hk_cover_draw d = {
      .shape = shape, .required = required, .stride = stride, .offset = a.offset,
      .width = 4 * n, .components = p.components, .row_major = p.row_major,
      .count = draw.b.count[0], .first = draw.start, .z_clamp = p.z_clamp,
   };
   const char *miss = hk_cover_bind(dev, &d.vertex, vb,
                                    VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, vb.addr);
   if (miss)
      return miss;
   if (draw.indexed) {
      if (dyn->ia.primitive_restart_enable ||
          (draw.index_size != AGX_INDEX_SIZE_U16 &&
           draw.index_size != AGX_INDEX_SIZE_U32))
         return "vertex";
      d.index_size = agx_index_size_to_B(draw.index_size);
      d.bias = (int32_t)draw.index_bias;
      if ((draw.index_buffer & (d.index_size - 1)) ||
          ((uint64_t)d.first + d.count) * d.index_size > draw.index_buffer_range_B)
         return "bounds";
      miss = hk_cover_bind(dev, &d.index,
                           (struct hk_addr_range){draw.index_buffer,
                                                  draw.index_buffer_range_B},
                           VK_BUFFER_USAGE_INDEX_BUFFER_BIT, draw.index_buffer);
      if (miss)
         return miss;
   }
   if (p.matrix) {
      miss = hk_cover_bind_matrix(dev, &d.matrix, &gfx->descriptors, p);
      if (miss)
         return miss;
   }
   *out = d;
   return NULL;
}

static inline const uint8_t *
hk_cover_map(struct hk_cover_input input)
{
   if (!input.mem || !p_atomic_read(&input.mem->cover_mapped))
      return NULL;
   /* The application may move its mapping. Use only the independent
    * whole-BO mapping retained until FreeMemory. */
   const uint8_t *map = hk_device_memory_copy_map(input.mem);
   return map ? map + input.offset : NULL;
}

/* Require every product and every possible partial sum to be exactly
 * representable in binary32. This makes contraction and reassociation
 * immaterial. A double holds an exact product of two finite floats. */
static inline bool
hk_cover_transform(float dst[4], const float v[4], const float m[16],
                   unsigned components, bool row_major)
{
   for (unsigned r = 0; r < 4; ++r) {
      double sum = 0, magnitude = 0;
      for (unsigned c = 0; c < 4; ++c) {
         if (c == 2 && components == 2)
            continue;
         const float coeff = m[row_major ? 4 * r + c : 4 * c + r];
         if (!isfinite(coeff) || !isfinite(v[c]) ||
             fpclassify(coeff) == FP_SUBNORMAL || fpclassify(v[c]) == FP_SUBNORMAL)
            return false;
         double term = (double)coeff * v[c] * 65536.0;
         magnitude += fabs(term);
         if (magnitude > 0x1p24 || term != trunc(term))
            return false;
         sum += term;
      }
      dst[r] = sum / 65536.0;
   }
   return true;
}

static inline const char *
hk_cover_evaluate(const struct hk_cover_draw *d)
{
   const char *miss = hk_cover_input_miss(d->vertex);
   if (!miss && d->index.mem)
      miss = hk_cover_input_miss(d->index);
   if (!miss && d->matrix.mem)
      miss = hk_cover_input_miss(d->matrix);
   if (miss)
      return miss;
   const uint8_t *vb = hk_cover_map(d->vertex);
   const uint8_t *ib = hk_cover_map(d->index);
   const uint8_t *ub = hk_cover_map(d->matrix);
   if (!vb || (d->index_size && !ib) || (d->matrix.mem && !ub))
      return "unmapped";

   float m[16] = {0};
   if (ub) {
      /* An xy transform need not access the third column. Do not read
       * bytes the shader does not use, even from coherent memory. */
      for (unsigned i = 0; i < 16; ++i) {
         if (d->components != 2 || (d->row_major ? i % 4 : i / 4) != 2)
            memcpy(&m[i], ub + 4 * i, 4);
      }
   }

   float pos[6][4];
   for (unsigned i = 0; i < d->count; ++i) {
      int64_t index = (int64_t)d->first + i;
      if (ib) {
         uint32_t raw = 0;
         memcpy(&raw, ib + index * d->index_size, d->index_size);
         index = (int64_t)raw + d->bias;
      }
      if (index < 0 || index > INT32_MAX)
         return "bounds";
      uint64_t off = d->offset + (uint64_t)index * d->stride;
      if (off > d->vertex.size || d->width > d->vertex.size - off)
         return "bounds";

      float v[4] = {0, 0, 0, 1};
      memcpy(v, vb + off, 4 * d->components);
      if (ub) {
         if (!hk_cover_transform(pos[i], v, m, d->components, d->row_major))
            return "transform";
      } else {
         memcpy(pos[i], v, sizeof(v));
      }
      if (d->z_clamp) {
         float z = pos[i][2];
         if (!isfinite(z) || fpclassify(z) == FP_SUBNORMAL)
            return "transform";
         z = fmaxf(z, 0.0f);
         if (d->z_clamp == HK_VS_Z_ZERO_W)
            z = fminf(z, pos[i][3]);
         else if (d->z_clamp == HK_VS_Z_SAT)
            z = fminf(z, 1.0f);
         else if (d->z_clamp != HK_VS_Z_ZERO)
            return "transform";
         pos[i][2] = z;
      }
   }

   enum hk_vs_cover_winding winding;
   if (!hk_vs_buffer_coverage(pos, d->shape, &winding))
      return "coverage";
   return d->required && d->required != winding ? "winding" : NULL;
}

static inline const struct hk_bg_eot *
hk_cover_background(const struct hk_cs *cs, bool inputs_ready, const char **miss)
{
   const struct hk_cover_draw *d = &cs->cover_draw;
   if (unlikely(d->bg.usc)) {
      *miss = !inputs_ready ? "dependency"
              : cs->m5_continued_pass ? "continued"
                                      : hk_cover_evaluate(d);
      if (!*miss)
         return &d->bg;
   }
   return &cs->cr.bg.main;
}
