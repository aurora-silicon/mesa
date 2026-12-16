#include "hk_isim.h"

/* (d) The viewport depth-range table of Apple's depth-writing fragments:
 * u32 viewport count, then {f32 min, f32 max} per viewport from byte 4.
 * Metal clamps a written depth to its viewport's range whatever the depth
 * clip mode, so this is the viewport range, not hk's fs_depth_clamp. */
static uint64_t
isim_depth_ranges(struct hk_cmd_buffer *cmd)
{
   const struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   const unsigned count = dyn->vp.viewport_count;
   uint32_t words[1 + 2 * MESA_VK_MAX_VIEWPORTS];
   if (!count || count > MESA_VK_MAX_VIEWPORTS)
      return 0;
   words[0] = count;
   for (unsigned i = 0; i < count; ++i) {
      const VkViewport *v = &dyn->vp.viewports[i];
      const float range[2] = {MIN2(v->minDepth, v->maxDepth), MAX2(v->minDepth, v->maxDepth)};
      memcpy(&words[1 + 2 * i], range, sizeof(range));
   }
   return hk_pool_upload(cmd, words, (1 + 2 * count) * sizeof(words[0]), 4);
}

/* Copy only addresses and compiler literals on the CPU. Promoted buffer
 * contents and vertex fetches observe preceding GPU writes at execution. */
static bool
isim_graphics_ranges(struct hk_cmd_buffer *cmd, struct hk_shader *shader,
                     struct agx3_ioto_uniform_range *ranges, size_t *range_count,
                     uint8_t *sources)
{
   const struct isim_recipe *r = isim_recipe_for(shader->info.isim_recipe);
   const bool fs = shader->info.stage == MESA_SHADER_FRAGMENT;
   const struct isim_stage *p = &r->stages[fs];
   const struct hk_addr_range *vb = cmd->state.gfx.vb;
   uint64_t table[2] = {0}, pointers[16] = {0};
   size_t count = 0;
   *range_count = 0;

   if ((p->textures || p->samplers || p->constant_count) &&
       !isim_resource_tables(cmd, p, table))
      return false;
   if (p->ptr_count) {
      for (unsigned j = 0; j < p->ptr_count; ++j) {
         unsigned b = p->pointers[j];
         if (b == 255)
            continue; /* unused aligned word in the compiler's pointer table */
         if (b == 45 && !fs && cmd->state.gfx.draw_params)
            pointers[j] = cmd->state.gfx.draw_params + sizeof(uint32_t);
         else if (b == 49 || b == 53)
            pointers[j] = table[b == 53];
         else if (b == ISIM_PTR_TEXTURE_HEAP || b == ISIM_PTR_SAMPLER_HEAP) {
            const struct hk_descriptor_set *set = cmd->state.gfx.descriptors.sets[1];
            /* A bindless stage's own sampler states are its recipe's
             * sampler words, in GPU_LD_MD order (no bound samplers). */
            pointers[j] = b == ISIM_PTR_TEXTURE_HEAP
                             ? hk_isim_heap_va(set, HK_ISIM_HEAP_TEXTURES)
                             : isim_heap_samplers(cmd, set, p->constants,
                                                  p->constant_count);
            if (!pointers[j])
               mesa_loge("isim: bindless %s stage without Metal heaps on set 1",
                         fs ? "fragment" : "vertex");
         }
         else if (b == ISIM_LOAD_DEPTH_RANGE && fs)
            pointers[j] = isim_depth_ranges(cmd);
         else if (b < r->buffers && vb[b].range && !(vb[b].addr & 3))
            pointers[j] = vb[b].addr;
         if (!pointers[j])
            return false;
      }
      ranges[count++] = (struct agx3_ioto_uniform_range){
         .start_halfs = p->ptr_base, .size_halfs = p->ptr_count * 4,
         .address = hk_pool_upload(cmd, pointers, p->ptr_count * 8, 8),
      };
   }
   if (!fs && r->packed) {
      const uint32_t clamp = MIN2(vb[0].range / 48, UINT32_MAX);
      if (!clamp || (vb[0].addr & 15))
         return false;
      ranges[count++] = (struct agx3_ioto_uniform_range){
         .start_halfs = 4, .size_halfs = 2,
         .address = hk_pool_upload(cmd, &clamp, sizeof(clamp), 4),
      };
   }
   for (unsigned j = 0; j < p->load_count; ++j) {
      const struct isim_load *op = &p->loads[j];
      unsigned b = op->binding;
      uint64_t addr = 0;
      if (b == 255) {
         addr = hk_pool_upload(cmd, op->literal, op->count * 2, 4);
      } else if (b == ISIM_LOAD_TEXTURE_INDEX) {
         uint32_t words[64];
         const unsigned n = op->count / 2;
         if (n > ARRAY_SIZE(words))
            return false;
         for (unsigned k = 0; k < n; ++k) {
            words[k] = 0;
            if (op->literal[k] != ISIM_NULL_TEXTURE &&
                !isim_texture_index(cmd, p->first + op->literal[k], &words[k]))
               return false;
         }
         addr = hk_pool_upload(cmd, words, n * sizeof(words[0]), 4);
      } else if (b == ISIM_LOAD_BLEND_CONSTANT && fs && op->count == 8 && !op->offset) {
         /* Apple's ConstantTypeFragmentBlendColor: the four floats of
          * setBlendColor. metal2vulkan states the constant blend factors, so
          * a change marks the fragment launch; these uploaded ranges are not
          * replayable (hk_agx3_try_blend_const_only_fs_program() refuses),
          * so the full launch path collects this copy again. */
         const float *blend = cmd->vk.dynamic_graphics_state.cb.blend_constants;
         addr = hk_pool_upload(cmd, blend, 4 * sizeof(float), 4);
      } else if (b == ISIM_LOAD_VERTEX_COUNT && !fs && op->count == 2) {
         /* The vertex ID bound: elements every PerVertex buffer the stage
          * fetches from holds, counting one that starts inside the range. */
         struct isim_vertex v;
         uint32_t elements = UINT32_MAX;
         if (!isim_decode_vertex(r, &v) || !v.count)
            return false;
         for (unsigned k = 0; k < v.count; ++k) {
            const struct hk_addr_range *buf = &vb[v.bindings[k]];
            if (!buf->addr || !buf->range)
               return false;
            if (v.strides[k])
               elements = MIN2(elements, DIV_ROUND_UP(MIN2(buf->range, UINT32_MAX),
                                                      v.strides[k]));
         }
         addr = hk_pool_upload(cmd, &elements, sizeof(elements), 4);
      } else if (b == 45 && !fs && op->count == 2 && !op->offset &&
                 cmd->state.gfx.draw_params) {
         /* baseInstance follows firstVertex or vertexOffset. Keep the
          * subrange address intact when the indirect params are GPU-written. */
         addr = cmd->state.gfx.draw_params + sizeof(uint32_t);
      } else if (b < r->buffers && vb[b].addr && !(vb[b].addr & 3) &&
                 op->offset <= vb[b].range && op->count * 2 <= vb[b].range - op->offset) {
         addr = vb[b].addr + op->offset;
      } else {
         return false;
      }
      ranges[count++] = (struct agx3_ioto_uniform_range){
         .start_halfs = op->start, .size_halfs = op->count, .address = addr,
      };
   }
   for (unsigned j = 0; j < count; ++j) {
      if (!ranges[j].address)
         return false;
      sources[j] = HK_G17P_RANGE_SOURCE_UPLOADED;
   }
   *range_count = count;
   return true;
}
