/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include "hk_cmd_buffer.h"
#include <math.h>

/* This reference is valid for the lifetime of a submitted draw, just like
 * its GPU address. Do not sample application bytes during recording. */
static inline bool
hk_cover_bind(struct hk_device *dev, struct hk_cover_input *input,
              struct hk_addr_range range, uint32_t usage)
{
   *input = (struct hk_cover_input){0};
   if (!range.range || range.range > INT32_MAX)
      return false;

   simple_mtx_lock(&dev->image_va_binds_lock);
   struct rb_node *node = rb_tree_search(&dev->cover_inputs, &range.addr,
                                         hk_cover_input_compare);
   if (node) {
      struct hk_device_memory *mem =
         rb_node_data(struct hk_device_memory, node, cover_node);
      uint64_t offset = range.addr - hk_device_memory_addr(mem);
      if ((mem->cover_usage & usage) && range.range <= mem->cover_size - offset)
         *input = (struct hk_cover_input){mem, offset, range.range};
   }
   simple_mtx_unlock(&dev->image_va_binds_lock);
   return input->mem != NULL;
}

static inline bool
hk_cover_bind_matrix(struct hk_device *dev, struct hk_cover_input *input,
                     const struct hk_descriptor_state *desc,
                     struct hk_vs_position p)
{
   if (p.set >= HK_MAX_SETS ||
       ((desc->buffer_active | desc->push_active | desc->uab_sets_mask) &
        BITFIELD_BIT(p.set)))
      return false;
   const struct hk_descriptor_set *set = desc->sets[p.set];
   if (!set || !set->mapped_ptr || set->update_after_bind || !set->layout ||
       set->layout->has_update_after_bind || p.binding >= set->layout->binding_count)
      return false;
   const struct hk_descriptor_set_binding_layout *b =
      &set->layout->binding[p.binding];
   struct hk_buffer_address addr;
   if (b->type != VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER || b->array_size != 1 ||
       b->flags || b->stride != sizeof(addr) || b->offset > set->size ||
       sizeof(addr) > set->size - b->offset)
      return false;
   memcpy(&addr, (const uint8_t *)set->mapped_ptr + b->offset, sizeof(addr));
   if (addr.sparse_map_page || p.offset > addr.size || addr.size - p.offset < 64 ||
       addr.base_addr > UINT64_MAX - p.offset || (addr.base_addr & 3))
      return false;
   return hk_cover_bind(dev, input,
                        (struct hk_addr_range){addr.base_addr + p.offset, 64},
                        VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
}

static inline bool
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
      return false;

   struct vk_vertex_attribute_state a = vi->attributes[p.attrib];
   if (a.binding >= AGX_MAX_VBUFS || !(vi->bindings_valid & BITFIELD_BIT(a.binding)) ||
       vi->bindings[a.binding].input_rate != VK_VERTEX_INPUT_RATE_VERTEX)
      return false;
   const unsigned n = a.format == VK_FORMAT_R32G32_SFLOAT ? 2 :
                      a.format == VK_FORMAT_R32G32B32_SFLOAT ? 3 :
                      a.format == VK_FORMAT_R32G32B32A32_SFLOAT ? 4 : 0;
   uint32_t stride = dyn->vi_binding_strides[a.binding];
   struct hk_addr_range vb = gfx->vb[a.binding];
   if (!n || n < p.components || ((vb.addr | a.offset | stride) & 3) ||
       a.offset > stride || stride - a.offset < 4 * n || a.offset >= vb.range)
      return false;

   struct hk_cover_draw d = {
      .shape = shape, .required = required, .stride = stride, .offset = a.offset,
      .width = 4 * n, .components = p.components, .row_major = p.row_major,
      .count = draw.b.count[0], .first = draw.start,
   };
   if (!hk_cover_bind(dev, &d.vertex, vb, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT))
      return false;
   if (draw.indexed) {
      if (dyn->ia.primitive_restart_enable ||
          (draw.index_size != AGX_INDEX_SIZE_U16 &&
           draw.index_size != AGX_INDEX_SIZE_U32))
         return false;
      d.index_size = agx_index_size_to_B(draw.index_size);
      d.bias = (int32_t)draw.index_bias;
      if ((draw.index_buffer & (d.index_size - 1)) ||
          ((uint64_t)d.first + d.count) * d.index_size > draw.index_buffer_range_B ||
          !hk_cover_bind(dev, &d.index,
                         (struct hk_addr_range){draw.index_buffer,
                                                draw.index_buffer_range_B},
                         VK_BUFFER_USAGE_INDEX_BUFFER_BIT))
         return false;
   }
   if (p.matrix && !hk_cover_bind_matrix(dev, &d.matrix, &gfx->descriptors, p))
      return false;
   *out = d;
   return true;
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

static inline bool
hk_cover_evaluate(const struct hk_cover_draw *d)
{
   const uint8_t *vb = hk_cover_map(d->vertex);
   const uint8_t *ib = hk_cover_map(d->index);
   const uint8_t *ub = hk_cover_map(d->matrix);
   if (!vb || (d->index_size && !ib) || (d->matrix.mem && !ub))
      return false;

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
         return false;
      uint64_t off = d->offset + (uint64_t)index * d->stride;
      if (off > d->vertex.size || d->width > d->vertex.size - off)
         return false;

      float v[4] = {0, 0, 0, 1};
      memcpy(v, vb + off, 4 * d->components);
      if (ub) {
         if (!hk_cover_transform(pos[i], v, m, d->components, d->row_major))
            return false;
      } else {
         memcpy(pos[i], v, sizeof(v));
      }
   }

   enum hk_vs_cover_winding winding;
   return hk_vs_buffer_coverage(pos, d->shape, &winding) &&
          (!d->required || d->required == winding);
}

static inline const struct hk_bg_eot *
hk_cover_background(const struct hk_cs *cs, bool inputs_ready)
{
   const struct hk_cover_draw *d = &cs->cover_draw;
   if (unlikely(d->bg.usc) && inputs_ready && !cs->m5_continued_pass &&
       hk_cover_evaluate(d))
      return &d->bg;
   return &cs->cr.bg.main;
}
