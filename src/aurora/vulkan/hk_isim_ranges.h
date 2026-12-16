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
   const unsigned nt = util_bitcount(p->textures);
   uint64_t table[2] = {0}, pointers[ISIM_MAX_POINTERS] = {0};
   static_assert(ISIM_MAX_BUFFERS <= AGX_MAX_VBUFS && ISIM_MAX_BUFFERS <= 45,
                 "dense buffers are vertex bindings below the special codes");
   size_t count = 0;
   *range_count = 0;

   /* Dense tables only for the stages that address them (pointers 49 and
    * 53). A heap-mode stage reads its bound resources' indices instead. */
   bool dense = false;
   for (unsigned j = 0; j < p->ptr_count; ++j)
      dense |= p->pointers[j] == 49 || p->pointers[j] == 53;
   if (dense && (p->textures || p->samplers || p->constant_count) &&
       !isim_resource_tables(cmd, r, p, table))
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
         else if (b == ISIM_LOAD_DEPTH_RANGE && fs)
            pointers[j] = isim_depth_ranges(cmd);
         else if (b == ISIM_POINTER_TEXTURE_HEAP || b == ISIM_POINTER_SAMPLER_HEAP)
            pointers[j] = isim_heap_address(hk_cmd_buffer_device(cmd),
                                            b == ISIM_POINTER_SAMPLER_HEAP,
                                            p->constants, p->constant_count);
         else if (b == ISIM_POINTER_CALL_RECORD) {
            static const uint8_t record[64];
            pointers[j] = hk_pool_upload(cmd, record, sizeof(record), 16);
         } else if (b < r->buffers && vb[b].range && !(vb[b].addr & 3))
            pointers[j] = vb[b].addr;
         else if (b >= ISIM_POINTER_PUSHED_BUFFER &&
                  b - ISIM_POINTER_PUSHED_BUFFER < r->pushed_buffers)
            pointers[j] = isim_pushed_buffer(cmd, r, b - ISIM_POINTER_PUSHED_BUFFER);
         if (!pointers[j])
            return false;
      }
      ranges[count++] = (struct agx3_ioto_uniform_range){
         .start_halfs = p->ptr_base, .size_halfs = p->ptr_count * 4,
         .address = hk_pool_upload(cmd, pointers, p->ptr_count * 8, 8),
      };
   }
   if (fs && r->functions.count) {
      /* Record FUNCTIONS: the pointer table of a fragment with linked
       * functions. The directory word takes the function table's buffer. */
      const struct isim_functions *f = &r->functions;
      for (unsigned j = 0; j < f->ptr_count; ++j) {
         const unsigned b = f->bindings[j];
         if (b == 255)
            continue;
         if (b >= r->buffers || !vb[b].range || (vb[b].addr & 3))
            return false;
         pointers[j] = vb[b].addr;
      }
      const uint64_t address = hk_pool_upload(cmd, pointers, f->ptr_count * 8, 8);
      if (!address)
         return false;
      ranges[count++] = (struct agx3_ioto_uniform_range){
         .start_halfs = f->ptr_base, .size_halfs = f->ptr_count * 4, .address = address,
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
         addr = hk_pool_upload(cmd, isim_load_bytes(op), op->count * 2, 4);
      } else if (b == ISIM_LOAD_TEXTURE_INDEX) {
         uint32_t words[64];
         const unsigned n = op->count / 2;
         if (n > ARRAY_SIZE(words))
            return false;
         for (unsigned k = 0; k < n; ++k) {
            words[k] = 0;
            if (op->literal[k] != ISIM_NULL_TEXTURE &&
                !isim_resource_index(cmd, r, p->first + op->literal[k], &words[k]))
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
      } else if (b == ISIM_LOAD_MESH_GRID &&
                 shader->info.stage == MESA_SHADER_MESH && op->count == 4) {
         /* The grid this draw publishes (hk_draw_mesh_native), whole: an
          * indirect draw's arguments or the uploaded counts, of a grid the
          * importer accepts only where one launch publishes it
          * (isim_mesh_grid_ok()). */
         const uint64_t grid = cmd->state.gfx.mesh.grid;
         if (!grid)
            return false;
         addr = hk_pool_upload(cmd, &grid, sizeof(grid), 8);
      } else if (b == ISIM_LOAD_HEAP_INDEX) {
         /* Heap mode: the resource index of each bound texture or sampler,
          * which is where the runtime placed it in the heaps. */
         uint32_t words[64];
         const unsigned n = op->count / 2;
         if (n > ARRAY_SIZE(words))
            return false;
         for (unsigned k = 0; k < n; ++k) {
            const unsigned c = op->literal[k];
            const bool sampler = c != 255 && c >= ISIM_HEAP_SAMPLER;
            words[k] = 0;
            /* A bound sampler's index is a placed one or nil, never a
             * constant sampler's handle. */
            if (c != 255 &&
                (!isim_resource_index(cmd, r, p->first + (sampler ? nt + c - ISIM_HEAP_SAMPLER : c),
                                      &words[k]) ||
                 words[k] >= (sampler ? ISIM_HEAP_SAMPLERS : ISIM_HEAP_TEXTURES) ||
                 (sampler && words[k] && words[k] < ISIM_HEAP_FIRST_SAMPLER)))
               return false;
         }
         addr = hk_pool_upload(cmd, words, n * sizeof(words[0]), 4);
      } else if (b == ISIM_LOAD_CONSTANT_DATA) {
         const uint64_t data = hk_pool_upload(cmd, isim_load_bytes(op), op->offset, 16);
         if (!data)
            return false;
         addr = hk_pool_upload(cmd, &data, sizeof(data), 8);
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
