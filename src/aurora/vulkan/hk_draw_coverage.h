/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include "hk_buffer.h"
#include "hk_cmd_buffer.h"
#include "hk_frame_anatomy.h"
#include <float.h>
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

/* A pending snapshot is visible only to the queue preparing it, and
 * only for operations following that copy in the original submission. */
struct hk_cover_order {
   const struct hk_cover_shadow *pending;
   uint32_t cmd_index, copy_count;
};

static inline bool
hk_cover_visible(const struct hk_cover_shadow *s, struct hk_cover_order order)
{
   if (p_atomic_read(&s->ready))
      return true;
   for (const struct hk_cover_shadow *p = order.pending; p; p = p->submit_next) {
      if (p == s)
         return p->cmd_index < order.cmd_index ||
                (p->cmd_index == order.cmd_index && p->copy_index < order.copy_count);
   }
   return false;
}

static inline const uint8_t *
hk_cover_map_shadow(struct hk_cover_input input, uint32_t *available,
                    struct hk_cover_order order, const char **miss)
{
   const uint8_t *map = NULL;
   simple_mtx_lock(&input.mem->shader_reach.lock);
   if (miss)
      *miss = input.mem->cover_shadows ? "private src_snap_miss=1"
                                       : "private src_has_snap=0";
   for (struct hk_cover_shadow *s = input.mem->cover_shadows; s; s = s->next) {
      uint64_t off = input.offset - s->offset;
      if (off < s->size && !s->invalid && hk_cover_visible(s, order)) {
         *available = MIN2(input.size, s->size - off);
         map = s->data + off;
         break;
      }
   }
   simple_mtx_unlock(&input.mem->shader_reach.lock);
   return map;
}

static inline const uint8_t *
hk_cover_map(struct hk_cover_input input, uint32_t *available,
             struct hk_cover_order order)
{
   *available = input.size;
   if (!input.mem)
      return NULL;
   if (input.mem->cover_private)
      return hk_cover_map_shadow(input, available, order, NULL);
   if (!p_atomic_read(&input.mem->cover_mapped))
      return NULL;
   /* The application may move its mapping. Use only the independent
    * whole-BO mapping retained until FreeMemory. */
   const uint8_t *map = hk_device_memory_copy_map(input.mem);
   return map ? map + input.offset : NULL;
}

struct hk_cover_copy {
   struct hk_cover_input src, dst; /* NULL src.mem for inline updates. */
   struct hk_cover_shadow *shadow;
};

/* Only a first, disjoint write may reserve a snapshot. All other writes
 * use the usual sticky allocation intervals, including writes via aliases.
 * These intervals are checked both here and at every use of the snapshot. */
static inline const char *
hk_cover_reserve_copy(struct hk_cmd_buffer *cmd, const struct hk_buffer *src,
                      const struct hk_buffer *dst, const VkBufferCopy2 *r,
                      const void *inline_data)
{
   struct hk_device_memory *mem = dst->va_bind_mem;
   if (!mem || !mem->cover_private)
      return "dst_not_private";
   if (!r->size || r->size > HK_COVER_COPY_MAX)
      return "size";
   if (r->dstOffset > dst->vk.size || r->size > dst->vk.size - r->dstOffset ||
       !dst->va_bind_tracked)
      return "dst_range";
   if (!(dst->vk.usage & (VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
                          VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
                          VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT |
                          VK_BUFFER_USAGE_TRANSFER_SRC_BIT)))
      return "dst_usage";
   if (cmd->vk.level != VK_COMMAND_BUFFER_LEVEL_PRIMARY ||
       (cmd->usage_flags & VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT))
      return "reusable";
   struct hk_cover_input from = {0};
   if (!inline_data) {
      if (!src || !src->va_bind_mem || !src->va_bind_mem->cover_size ||
          !src->va_bind_tracked)
         return "untracked";
      if (src->va_bind_mem->cover_reject)
         return src->va_bind_mem->cover_reject;
      if (r->srcOffset > src->vk.size || r->size > src->vk.size - r->srcOffset)
         return "src_range";
      from = (struct hk_cover_input){
         src->va_bind_mem, src->va_bind_lo + r->srcOffset, r->size,
      };
      const char *miss = hk_cover_input_miss(from);
      if (miss)
         return miss;
   }
   struct hk_cover_input to = {mem, dst->va_bind_lo + r->dstOffset, r->size};
   if (hk_cover_input_miss(to))
      return "dst_written";

   simple_mtx_lock(&mem->shader_reach.lock);
   unsigned n = 0, bytes = to.size;
   for (struct hk_cover_shadow *s = mem->cover_shadows; s; s = s->next) {
      bytes += s->size;
      if (++n >= 64 || bytes > HK_COVER_SHADOW_BUDGET ||
          (to.offset < s->offset + s->size && s->offset < to.offset + to.size)) {
         simple_mtx_unlock(&mem->shader_reach.lock);
         return n >= 64 || bytes > HK_COVER_SHADOW_BUDGET ? "budget" : "overlap";
      }
   }
   struct hk_cover_shadow *shadow = calloc(1, sizeof(*shadow) + to.size);
   struct hk_cover_copy *copy = shadow ?
      util_dynarray_grow(&cmd->cover_copies, struct hk_cover_copy, 1) : NULL;
   if (!copy) {
      free(shadow);
      simple_mtx_unlock(&mem->shader_reach.lock);
      return "oom";
   }
   /* pData expires on return from CmdUpdateBuffer. Keep the bytes private
    * until this command reaches its ordinal in a successful submission. */
   if (inline_data)
      memcpy(shadow->data, inline_data, to.size);
   shadow->refs = 1;
   shadow->offset = to.offset;
   shadow->size = to.size;
   shadow->next = mem->cover_shadows;
   mem->cover_shadows = shadow;
   *copy = (struct hk_cover_copy){from, to, shadow};
   simple_mtx_unlock(&mem->shader_reach.lock);
   return NULL;
}

static inline void
hk_cover_note_copy(struct hk_cmd_buffer *cmd, const struct hk_buffer *src,
                   const struct hk_buffer *dst, const VkBufferCopy2 *r)
{
   const char *why = hk_cover_reserve_copy(cmd, src, dst, r, NULL);
   if (!why)
      return;
   if (dst->va_bind_mem && dst->va_bind_mem->cover_notes &&
       dst->va_bind_tracked && r->dstOffset < dst->vk.size) {
      hk_cover_note_range_ex(dst->va_bind_mem, dst->va_bind_lo + r->dstOffset,
                             r->size, HK_COVER_WRITE_COPY,
                             (struct hk_cover_copy_note){r->size, (uintptr_t)cmd, why});
   } else {
      hk_cover_buffer_write_range(dst, r->dstOffset, r->size, HK_COVER_WRITE_COPY);
   }
}

static inline void
hk_cover_note_update(struct hk_cmd_buffer *cmd, const struct hk_buffer *dst,
                     uint64_t offset, uint64_t size, const void *data)
{
   const VkBufferCopy2 r = {.dstOffset = offset, .size = size};
   if (hk_cover_reserve_copy(cmd, NULL, dst, &r, data))
      hk_cover_buffer_write_range(dst, offset, size, HK_COVER_WRITE_UPDATE);
}

/* The source need only live until submission completes. Never look it up
 * through an old command buffer after the kernel can signal completion. */
static inline void
hk_cover_prepare_copies(struct hk_cmd_buffer *cmd, unsigned cmd_index, bool inputs_ready,
                        struct hk_cover_shadow **pending)
{
   unsigned ordinal = 0;
   util_dynarray_foreach(&cmd->cover_copies, struct hk_cover_copy, copy) {
      struct hk_cover_shadow *s = copy->shadow;
      unsigned index = ordinal++;
      const char *why = p_atomic_cmpxchg(&s->claimed, false, true) ? "replay"
                        : !inputs_ready ? "dependency"
                        : copy->src.mem ? hk_cover_input_miss(copy->src) : NULL;
      if (!why && hk_cover_input_miss(copy->dst))
         why = "dst_written";
      if (!why && copy->src.mem) {
         const uint8_t *map;
         if (copy->src.mem->cover_private) {
            /* A draw can use a prefix of a binding. A copy must prove every
             * byte, from one immutable upload ordered before this copy. */
            struct hk_cover_order order = {*pending, cmd_index, index};
            uint32_t available = 0;
            const char *miss;
            map = hk_cover_map_shadow(copy->src, &available, order, &miss);
            if (!map || available != s->size)
               why = miss;
         } else {
            map = hk_device_memory_copy_map(copy->src.mem);
            if (map)
               map += copy->src.offset;
            else
               why = "map";
         }
         if (!why)
            memcpy(s->data, map, s->size);
      }
      if (why) {
         /* Replays, late host waits, mapping failures and dirty sources
          * permanently disqualify the destination, even on a later retry. */
         hk_cover_note_range_ex(copy->dst.mem, s->offset, s->size, HK_COVER_WRITE_COPY,
                                (struct hk_cover_copy_note){
                                   s->size, (uintptr_t)cmd, why,
                                });
         continue;
      }
      s->cmd_index = cmd_index;
      s->copy_index = index;
      p_atomic_inc(&s->refs);
      s->submit_next = *pending;
      *pending = s;
   }
}

static inline void
hk_cover_finish_copies(struct hk_cover_shadow *pending, bool success)
{
   /* Publish globally only on success. Never dereference a submitted CB
    * or allocation after the kernel can signal completion. */
   while (pending) {
      struct hk_cover_shadow *s = pending;
      pending = s->submit_next;
      if (success)
         p_atomic_set(&s->ready, true);
      hk_cover_shadow_unref(s);
   }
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
   uint32_t bytes = 0;
   if (p.terms.ubo & ~BITFIELD_MASK(ARRAY_SIZE(p.terms.word)))
      return "bounds";
   u_foreach_bit(i, p.terms.ubo) {
      if (p.terms.word[i] > 60 || (p.terms.word[i] & 3))
         return "bounds";
      bytes = MAX2(bytes, p.terms.word[i] + 4);
   }
   if (addr.sparse_map_page || p.offset > addr.size || addr.size - p.offset < bytes ||
       (addr.base_addr & 3))
      return "bounds";
   const char *miss =
      hk_cover_bind(dev, input, (struct hk_addr_range){addr.base_addr, addr.size},
                    VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, original);
   if (!miss) {
      input->offset += p.offset;
      input->size = bytes;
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
      .width = 4 * n, .components = p.components, .transform = p.matrix,
      .terms = p.terms,
      .copy_count = util_dynarray_num_elements(&cmd->cover_copies, struct hk_cover_copy),
      .count = draw.b.count[0], .first = draw.start, .z_clamp = p.z_clamp,
      .negate = p.negate,
   };
   const char *miss = hk_cover_bind(dev, &d.vertex, vb,
                                    VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, vb.addr);
   if (miss)
      goto done;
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
         goto done;
   }
   if (p.terms.ubo) {
      miss = hk_cover_bind_matrix(dev, &d.matrix, &gfx->descriptors, p);
   }
done:
   /* Retain the failed input range only for copy diagnostics. */
   if (miss && !(dev->cover_notes && !strcmp(miss, "gpu_written(copy)")))
      return miss;
   *out = d;
   return miss;
}

/* Require every product and every possible partial sum to be exactly
 * representable in binary32. This makes contraction and reassociation
 * immaterial. A double holds an exact product of two finite floats. */
static inline bool
hk_cover_transform(float dst[4], const float v[4], const float m[20],
                   const struct hk_position_terms *terms)
{
   for (unsigned r = 0; r < 4; ++r) {
      double sum = 0, magnitude = 0;
      for (unsigned c = 0; c < 4; ++c) {
         const float coeff = m[4 * r + c];
         float x = v[c];
         if (c == 3 && (terms->bias & BITFIELD_BIT(r)))
            x = 1;
         if (c == 2 && (terms->zero_z & BITFIELD_BIT(r)))
            x = 0;
         if (!isfinite(coeff) || !isfinite(x) ||
             fpclassify(coeff) == FP_SUBNORMAL || fpclassify(x) == FP_SUBNORMAL)
            return false;
         double term = (double)coeff * x * 65536.0;
         magnitude += fabs(term);
         if (magnitude > 0x1p24 || term != trunc(term))
            return false;
         sum += term;
      }
      if (terms->scale & BITFIELD_BIT(r)) {
         float scale = m[16 + r];
         if (!isfinite(scale) || fpclassify(scale) == FP_SUBNORMAL)
            return false;
         sum *= scale;
         if (fabs(sum) > 0x1p24 || sum != trunc(sum))
            return false;
      }
      dst[r] = sum / 65536.0;
   }
   return true;
}

static inline const char *
hk_cover_evaluate_ordered(const struct hk_cover_draw *d, struct hk_cover_order order)
{
   order.copy_count = d->copy_count;
   const char *miss = hk_cover_input_miss(d->vertex);
   if (!miss && d->index.mem)
      miss = hk_cover_input_miss(d->index);
   if (!miss && d->matrix.mem)
      miss = hk_cover_input_miss(d->matrix);
   if (miss)
      return miss;
   uint32_t vb_size, ib_size, ub_size;
   const uint8_t *vb = hk_cover_map(d->vertex, &vb_size, order);
   const uint8_t *ib = hk_cover_map(d->index, &ib_size, order);
   const uint8_t *ub = hk_cover_map(d->matrix, &ub_size, order);
   if (!vb || (d->index_size && !ib) || (d->matrix.mem && !ub))
      return (!vb && d->vertex.mem->cover_private) ||
             (!ib && d->index.mem && d->index.mem->cover_private) ||
             (!ub && d->matrix.mem && d->matrix.mem->cover_private)
                ? "no_static_copy" : "unmapped";
   if ((ib && ((uint64_t)d->first + d->count) * d->index_size > ib_size) ||
       (ub && ub_size < d->matrix.size))
      return "bounds";

   float m[20];
   if (d->transform) {
      /* Only touch UBO words actually referenced by the shader. */
      const unsigned words = (d->terms.scale | d->terms.multiply | d->terms.add)
                                ? ARRAY_SIZE(m) : 16;
      for (unsigned i = 0; i < words; ++i) {
         const uint32_t word = d->terms.word[i];
         if (d->terms.ubo & BITFIELD_BIT(i)) {
            if (!ub || ub_size < 4 || word > ub_size - 4)
               return "bounds";
            memcpy(&m[i], ub + word, 4);
         } else {
            m[i] = uif(word);
         }
      }
      /* Preserve the grouping of x * (a OP b). Only combine exact
       * binary32 values, before applying the sign of the whole product. */
      u_foreach_bit(r, d->terms.multiply | d->terms.add) {
         if (r >= 4 || d->terms.column[r] >= 4)
            return "bounds";
         unsigned i = 4 * r + d->terms.column[r];
         double a = m[i], b = m[16 + r];
         if (!isfinite(a) || !isfinite(b) ||
             fpclassify(m[i]) == FP_SUBNORMAL || fpclassify(m[16 + r]) == FP_SUBNORMAL)
            return "transform";
         double value;
         if (d->terms.add & BITFIELD_BIT(r)) {
            /* Avoid losing a tiny addend even in the double sum. */
            if (fabs(a) + fabs(b) > 256 || a * 65536 != trunc(a * 65536) ||
                b * 65536 != trunc(b * 65536))
               return "transform";
            value = a + b;
         } else {
            value = a * b;
         }
         if (fabs(value) > FLT_MAX || (double)(float)value != value)
            return "transform";
         m[i] = value;
      }
      u_foreach_bit(i, d->negate)
         m[i] = -m[i];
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
      if (off > vb_size || d->width > vb_size - off)
         return "bounds";

      float v[4] = {0, 0, 0, 1};
      memcpy(v, vb + off, 4 * d->components);
      if (d->transform) {
         if (!hk_cover_transform(pos[i], v, m, &d->terms))
            return "transform";
      } else {
         memcpy(pos[i], v, sizeof(v));
         u_foreach_bit(bit, d->negate)
            pos[i][bit / 4] = -pos[i][bit / 4];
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

static inline const char *
hk_cover_evaluate(const struct hk_cover_draw *d)
{
   return hk_cover_evaluate_ordered(d, (struct hk_cover_order){0});
}

static inline const struct hk_bg_eot *
hk_cover_background_ordered(const struct hk_cs *cs, bool inputs_ready,
                            struct hk_cover_order order, const char **miss)
{
   const struct hk_cover_draw *d = &cs->cover_draw;
   if (unlikely(d->bg.usc)) {
      *miss = !inputs_ready ? "dependency"
              : cs->m5_continued_pass ? "continued"
                                      : hk_cover_evaluate_ordered(d, order);
      if (!*miss)
         return &d->bg;
   }
   return &cs->cr.bg.main;
}

static inline const struct hk_bg_eot *
hk_cover_background(const struct hk_cs *cs, bool inputs_ready, const char **miss)
{
   return hk_cover_background_ordered(cs, inputs_ready, (struct hk_cover_order){0}, miss);
}
