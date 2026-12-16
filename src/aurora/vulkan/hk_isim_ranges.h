#include "hk_isim.h"

/* How an HK_G17P_RANGE_SOURCE_ISIM range derives from the draw state
 * (hk_g17p_launch::set). */
enum hk_isim_range_kind {
   /* The stage's compiler pointer table: vertex buffer, draw parameter,
    * texture/sampler table and (fragment) viewport depth-range table
    * addresses. */
   HK_ISIM_RANGE_POINTERS = 0,
   /* The packed vertex clamp word, vb[0].range / 48. */
   HK_ISIM_RANGE_CLAMP = 1,
   /* baseInstance, which follows firstVertex or vertexOffset. */
   HK_ISIM_RANGE_BASE_INSTANCE = 2,
   /* A texture-index load (ISIM_LOAD_TEXTURE_INDEX, the load index in
    * hk_g17p_launch::descriptor_B): the pushed resource index of each texture
    * it names. */
   HK_ISIM_RANGE_TEXTURE_INDEX = 3,
   /* A vertex-count load (ISIM_LOAD_VERTEX_COUNT, the load index in
    * hk_g17p_launch::descriptor_B): the elements every PerVertex buffer of
    * record VERTEX holds. */
   HK_ISIM_RANGE_VERTEX_COUNT = 4,
   /* An attribute-stride load (ISIM_LOAD_ATTRIBUTE_STRIDE, the load index in
    * hk_g17p_launch::descriptor_B): the bound stride of each dense vertex
    * binding it names. */
   HK_ISIM_RANGE_ATTRIBUTE_STRIDE = 5,
};

/* The stride a draw binds for dense vertex binding b: its Vulkan binding
 * stride, dynamic state the runtime binds for a layout of
 * MTLBufferLayoutStrideDynamic (vkCmdBindVertexBuffers2), at most 16 bits.
 * hk_flush_vertex_attribs_root() mirrors the strides of an iSim vertex
 * stage's buffers into the root, so a change relaunches its program. */
static inline uint32_t
isim_bind_stride(const struct hk_cmd_buffer *cmd, unsigned b)
{
   return cmd->vk.dynamic_graphics_state.vi_binding_strides[b];
}

/* Upload size bytes for the recording, or reuse the upload made under the
 * same tag while its bytes are unchanged. Every upload keeps its bytes until
 * the command buffer is reset, so either address reads the same. */
static uint64_t
isim_upload_cached(struct hk_cmd_buffer *cmd, const void *tag,
                   const void *data, uint32_t size, uint32_t align)
{
   struct hk_isim_upload_entry *e = cmd->isim.upload;
   if (size > sizeof(e->data))
      return hk_pool_upload(cmd, data, size, align);

   const uint32_t h = (uint32_t)((uintptr_t)tag >> 3) * 0x9e3779b1u;
   e += (h >> 24) & (HK_ISIM_UPLOAD_CACHE - 2);
   for (unsigned w = 0; w < 2; ++w) {
      if (e[w].tag == tag && e[w].size == size && !memcmp(e[w].data, data, size))
         return e[w].addr;
   }

   const uint64_t addr = hk_pool_upload(cmd, data, size, align);
   if (!addr)
      return 0;
   if (e[1].tag != tag) {
      if (e[0].tag != tag)
         e[1] = e[0];
   } else {
      ++e;
   }
   e->tag = tag;
   e->size = size;
   e->addr = addr;
   memcpy(e->data, data, size);
   cmd->isim.used = true;
   return addr;
}

/* (d) The viewport depth-range table of Apple's depth-writing fragments:
 * u32 viewport count, then {f32 min, f32 max} per viewport from byte 4.
 * Metal clamps a written depth to its viewport's range whatever the depth
 * clip mode, so this is the viewport range, not hk's fs_depth_clamp. The
 * upload is reused while the table's bytes are unchanged; a viewport change
 * marks the root dirty (hk_flush_dynamic_state_slow()), which relaunches the
 * fragment program and so rebuilds its pointer table. */
static const uint8_t isim_depth_ranges_tag;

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
   return isim_upload_cached(cmd, &isim_depth_ranges_tag, words,
                             (1 + 2 * count) * sizeof(words[0]), 4);
}

/* The texture and sampler tables of stage p (of recipe r), reused while set
 * 1 and the push-constant words naming its records are as they were: set 1
 * bumps its update sequence after every write, and the runtime keeps live
 * indices immutable until the draw retires. Each slot's key is the push words
 * isim_stage_tables() reads, at the recipe's offset for the slot
 * (isim_push_offset()): the resource index, and for a sampler the Metal
 * sampler word after it (0 unless written), which sets its compare function,
 * border colour and pixel coordinates. The stage's compare and 1D bits are
 * p's own. Draw state outside that key (which push dwords are written, how
 * set 1 is bound) is checked as isim_stage_tables() checks it; a stage with
 * more resources than an entry keys is built for every draw. */
static bool
isim_resource_tables(struct hk_cmd_buffer *cmd, const struct isim_recipe *r,
                     const struct isim_stage *p, uint64_t tables[2])
{
   const struct hk_descriptor_state *desc = &cmd->state.gfx.descriptors;
   const unsigned nt = util_bitcount(p->textures);
   const unsigned n = nt + util_bitcount(p->samplers);
   const struct hk_descriptor_set *set = n ? desc->sets[1] : NULL;
   struct hk_isim_table_entry *e =
      &cmd->isim.table[((uintptr_t)p >> 4) & (HK_ISIM_TABLE_CACHE - 1)];
   uint64_t ids[ARRAY_SIZE(e->ids)];

   bool hit = n <= ARRAY_SIZE(ids) && (!n || set) &&
              !(n && ((desc->buffer_active | desc->push_active) & BITFIELD_BIT(1)));
   for (unsigned i = 0; hit && i < n; ++i) {
      const bool image = i < nt;
      const unsigned at = isim_push_offset(r, p->first + i);
      uint32_t words[2] = {0, 0};
      hit = at <= HK_MAX_PUSH_SIZE - (image ? 4 : 8) &&
            (desc->push_written_dwords & BITFIELD64_BIT(at / 4));
      if (!hit)
         break;
      memcpy(&words[0], desc->root.push + at, sizeof(words[0]));
      if (!image && (desc->push_written_dwords & BITFIELD64_BIT(at / 4 + 1)))
         memcpy(&words[1], desc->root.push + at + 4, sizeof(words[1]));
      ids[i] = words[0] | (uint64_t)words[1] << 32;
   }
   const uint32_t seq = set ? p_atomic_read(&set->update_seq) : 0;
   const uint64_t set_addr = set ? set->addr : 0;
   if (hit && e->stage == p && e->set == set && e->set_addr == set_addr &&
       e->seq == seq && !memcmp(e->ids, ids, n * sizeof(ids[0]))) {
      tables[0] = e->tables[0];
      tables[1] = e->tables[1];
      return true;
   }

   if (!isim_stage_tables(cmd, desc, r, p->first, p->textures, p->samplers,
                          p->constants, p->constant_count, p->compare,
                          p->one_d, p->one_d_array, tables))
      return false;
   if (hit) {
      e->stage = p;
      e->set = set;
      e->set_addr = set_addr;
      e->seq = seq;
      memcpy(e->ids, ids, n * sizeof(ids[0]));
      e->tables[0] = tables[0];
      e->tables[1] = tables[1];
      cmd->isim.used = true;
   }
   return true;
}

/* The address of an HK_G17P_RANGE_SOURCE_ISIM range of shader, from the
 * current draw state; 0 where collecting the range would refuse the draw. */
static uint64_t
isim_range_address(struct hk_cmd_buffer *cmd, const struct hk_shader *shader,
                   unsigned kind, unsigned arg)
{
   const struct isim_recipe *r = isim_recipe_for(shader->info.isim_recipe);
   const bool fs = shader->info.stage == MESA_SHADER_FRAGMENT;
   const struct isim_stage *p = &r->stages[fs];
   const struct hk_graphics_state *gfx = &cmd->state.gfx;
   const struct hk_addr_range *vb = gfx->vb;

   switch (kind) {
   case HK_ISIM_RANGE_POINTERS: {
      /* Dense tables only for the stages that address them (pointers 49 and
       * 53). A heap-mode stage reads its bound resources' indices instead. */
      uint64_t table[2] = {0}, pointers[ISIM_MAX_POINTERS] = {0};
      bool dense = false;
      if (p->ptr_count > ARRAY_SIZE(pointers))
         return 0;
      for (unsigned j = 0; j < p->ptr_count; ++j)
         dense |= p->pointers[j] == 49 || p->pointers[j] == 53;
      if (dense && (p->textures || p->samplers || p->constant_count) &&
          !isim_resource_tables(cmd, r, p, table))
         return 0;
      for (unsigned j = 0; j < p->ptr_count; ++j) {
         unsigned b = p->pointers[j];
         if (b == 255)
            continue; /* unused aligned word in the compiler's pointer table */
         if (b == 45 && !fs && gfx->draw_params)
            pointers[j] = gfx->draw_params + sizeof(uint32_t);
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
         } else if (b < r->buffers && b < ARRAY_SIZE(gfx->vb) && vb[b].range &&
                    !(vb[b].addr & 3))
            pointers[j] = vb[b].addr;
         else if (b >= ISIM_POINTER_PUSHED_BUFFER &&
                  b - ISIM_POINTER_PUSHED_BUFFER < r->pushed_buffers)
            pointers[j] = isim_pushed_buffer(cmd, r, b - ISIM_POINTER_PUSHED_BUFFER);
         if (!pointers[j])
            return 0;
      }
      return isim_upload_cached(cmd, p->pointers, pointers, p->ptr_count * 8, 8);
   }
   case HK_ISIM_RANGE_CLAMP: {
      const uint32_t clamp = MIN2(vb[0].range / 48, UINT32_MAX);
      if (!clamp || (vb[0].addr & 15))
         return 0;
      return isim_upload_cached(cmd, &r->packed, &clamp, sizeof(clamp), 4);
   }
   case HK_ISIM_RANGE_BASE_INSTANCE:
      /* Keep the subrange address intact when the indirect params are
       * GPU-written. */
      return gfx->draw_params ? gfx->draw_params + sizeof(uint32_t) : 0;
   case HK_ISIM_RANGE_TEXTURE_INDEX: {
      /* One word per literal byte: the pushed resource index of that dense
       * texture, or 0 for ISIM_NULL_TEXTURE. The upload is reused while the
       * words, and so the indices they name, are unchanged. */
      const struct isim_load *op = arg < p->load_count ? &p->loads[arg] : NULL;
      const unsigned n = op ? op->count / 2 : 0;
      uint32_t words[64];
      if (!op || op->binding != ISIM_LOAD_TEXTURE_INDEX || n > ARRAY_SIZE(words))
         return 0;
      for (unsigned k = 0; k < n; ++k) {
         words[k] = 0;
         if (op->literal[k] != ISIM_NULL_TEXTURE &&
             !isim_resource_index(cmd, r, p->first + op->literal[k], &words[k]))
            return 0;
      }
      return isim_upload_cached(cmd, op->literal, words, n * sizeof(words[0]), 4);
   }
   case HK_ISIM_RANGE_VERTEX_COUNT: {
      /* The vertex ID bound: elements every PerVertex buffer the stage
       * fetches from holds, counting one that starts inside the range. The
       * buffers are below r->buffers, whose VAs and sizes
       * hk_flush_vertex_attribs_root() mirrors into the root, so a move or
       * resize relaunches the vertex program and rebuilds the count. */
      const struct isim_load *op = arg < p->load_count ? &p->loads[arg] : NULL;
      struct isim_vertex v;
      uint32_t elements = UINT32_MAX;
      if (fs || !op || op->binding != ISIM_LOAD_VERTEX_COUNT || op->count != 2 ||
          !isim_decode_vertex(r, &v) || !v.count)
         return 0;
      for (unsigned k = 0; k < v.count; ++k) {
         const struct hk_addr_range *buf = &vb[v.bindings[k]];
         const uint32_t stride = v.strides[k] == ISIM_VERTEX_BIND_STRIDE
                                    ? isim_bind_stride(cmd, v.bindings[k])
                                    : v.strides[k];
         if (!buf->addr || !buf->range)
            return 0;
         if (stride)
            elements = MIN2(elements, DIV_ROUND_UP(MIN2(buf->range, UINT32_MAX),
                                                   stride));
      }
      return isim_upload_cached(cmd, op, &elements, sizeof(elements), 4);
   }
   case HK_ISIM_RANGE_ATTRIBUTE_STRIDE: {
      /* Apple's AttributeStride words: the bound stride of each dense vertex
       * binding the literal names, 0 for byte 255. The upload is reused
       * while the strides are unchanged. */
      const struct isim_load *op = arg < p->load_count ? &p->loads[arg] : NULL;
      const unsigned n = op ? op->count / 2 : 0;
      uint32_t words[64];
      if (fs || shader->info.stage != MESA_SHADER_VERTEX || !op ||
          op->binding != ISIM_LOAD_ATTRIBUTE_STRIDE || !n || n > ARRAY_SIZE(words))
         return 0;
      for (unsigned k = 0; k < n; ++k) {
         const unsigned b = op->literal[k];
         if (b != 255 && (b >= r->buffers || b >= ARRAY_SIZE(gfx->vb)))
            return 0;
         words[k] = b == 255 ? 0 : isim_bind_stride(cmd, b);
      }
      return isim_upload_cached(cmd, op->literal, words, n * sizeof(words[0]), 4);
   }
   default:
      return 0;
   }
}

/* The address of iSim range i of a recorded launch (HK_G17P_RANGE_SOURCE_VB
 * or _ISIM) for the current draw state, with the checks collecting it makes;
 * 0 to collect it again, which refuses the draw as before. */
static uint64_t
hk_isim_launch_address(struct hk_cmd_buffer *cmd,
                       const struct hk_g17p_launch *launch, unsigned i)
{
   if (launch->source[i] != HK_G17P_RANGE_SOURCE_VB)
      return isim_range_address(cmd, launch->s, launch->set[i],
                                   launch->descriptor_B[i]);

   const struct hk_graphics_state *gfx = &cmd->state.gfx;
   const struct hk_addr_range vb = gfx->vb[launch->set[i]];
   const uint64_t end = launch->offset[i] + 2u * launch->size_halfs[i];
   if (!vb.addr || (vb.addr & 3) || vb.range < MAX2(end, launch->descriptor_B[i]))
      return 0;

   const struct hk_shader *s = launch->s;
   if (s->info.isim_plane_format && s->info.stage == MESA_SHADER_FRAGMENT) {
      const struct agx_tilebuffer_layout *tib = &gfx->render.tilebuffer;
      const unsigned expected =
         s->info.isim_plane_format == PIPE_FORMAT_B8G8R8A8_UNORM ? 4 : 0;
      if (agx_tilebuffer_spills(tib) || agx_tilebuffer_offset_B(tib, 0) != expected)
         return 0;
   }
   return vb.addr + launch->offset[i];
}

/* Note how range count of shader derives from the draw state, for
 * hk_g17p_launch_record(). */
static inline void
isim_range_aux(struct hk_cmd_buffer *cmd, const struct hk_shader *shader,
               size_t count, uint8_t set, uint64_t offset, uint16_t arg)
{
   cmd->isim.aux_shader = shader;
   cmd->isim.aux[count] = (struct hk_isim_range_aux){
      .offset = offset, .arg = arg, .set = set,
   };
   cmd->isim.used = true;
}

/* Copy only addresses and compiler literals on the CPU. Promoted buffer
 * contents and vertex fetches observe preceding GPU writes at execution.
 * Literals live for the recording (CONSTANT); the pointer table (depth-range
 * table included), the packed clamp, the baseInstance address, texture
 * indices, the vertex count and attribute strides are rebuilt from the draw
 * state (ISIM) and the
 * buffer loads follow their vertex buffers (VB) when a recorded launch
 * replays (hk_isim_launch_address()). The blend constant, a pointer table
 * naming the texture or sampler heap, the call record or a pushed buffer, a
 * fragment's linked-function table, and heap-index, mesh-grid and
 * constant-data loads are collected again at every launch (UPLOADED): an
 * UPLOADED range keeps hk_g17p_launch_record() from recording the stage, so
 * such a stage collects all its ranges at every launch, as without replay. */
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
   static_assert(ISIM_MAX_BUFFERS <= AGX_MAX_VBUFS && ISIM_MAX_BUFFERS <= 45,
                 "dense buffers are vertex bindings below the special codes");
   /* A table naming a heap, the call record (a fresh one per draw) or a pushed
    * buffer is built at every launch. */
   bool uploaded = false;
   for (unsigned j = 0; j < p->ptr_count; ++j)
      uploaded |= p->pointers[j] == ISIM_POINTER_TEXTURE_HEAP ||
                  p->pointers[j] == ISIM_POINTER_SAMPLER_HEAP ||
                  p->pointers[j] == ISIM_POINTER_CALL_RECORD ||
                  (p->pointers[j] >= ISIM_POINTER_PUSHED_BUFFER &&
                   p->pointers[j] - ISIM_POINTER_PUSHED_BUFFER < ISIM_MAX_PUSHED_BUFFERS);
   size_t count = 0;
   *range_count = 0;

   if (p->ptr_count) {
      isim_range_aux(cmd, shader, count, HK_ISIM_RANGE_POINTERS, 0, 0);
      sources[count] = uploaded ? HK_G17P_RANGE_SOURCE_UPLOADED : HK_G17P_RANGE_SOURCE_ISIM;
      ranges[count++] = (struct agx3_ioto_uniform_range){
         .start_halfs = p->ptr_base, .size_halfs = p->ptr_count * 4,
         .address = isim_range_address(cmd, shader, HK_ISIM_RANGE_POINTERS, 0),
      };
   }
   if (fs && r->functions.count) {
      /* Record FUNCTIONS: the pointer table of a fragment with linked
       * functions. The directory word takes the function table's buffer. */
      const struct isim_functions *f = &r->functions;
      uint64_t pointers[ISIM_MAX_POINTERS] = {0};
      if (f->ptr_count > ARRAY_SIZE(pointers))
         return false;
      for (unsigned j = 0; j < f->ptr_count; ++j) {
         const unsigned b = f->bindings[j];
         if (b == 255)
            continue;
         if (b >= r->buffers || b >= ARRAY_SIZE(cmd->state.gfx.vb) ||
             !vb[b].range || (vb[b].addr & 3))
            return false;
         pointers[j] = vb[b].addr;
      }
      const uint64_t address = hk_pool_upload(cmd, pointers, f->ptr_count * 8, 8);
      if (!address)
         return false;
      sources[count] = HK_G17P_RANGE_SOURCE_UPLOADED;
      ranges[count++] = (struct agx3_ioto_uniform_range){
         .start_halfs = f->ptr_base, .size_halfs = f->ptr_count * 4, .address = address,
      };
   }
   if (!fs && r->packed) {
      isim_range_aux(cmd, shader, count, HK_ISIM_RANGE_CLAMP, 0, 0);
      sources[count] = HK_G17P_RANGE_SOURCE_ISIM;
      ranges[count++] = (struct agx3_ioto_uniform_range){
         .start_halfs = 4, .size_halfs = 2,
         .address = isim_range_address(cmd, shader, HK_ISIM_RANGE_CLAMP, 0),
      };
   }
   for (unsigned j = 0; j < p->load_count; ++j) {
      const struct isim_load *op = &p->loads[j];
      unsigned b = op->binding;
      uint64_t addr = 0;
      if (b == 255) {
         /* Literals past the op's own bytes (interned, isim_load_bytes) are
          * uploaded for every draw. */
         const uint8_t *bytes = isim_load_bytes(op);
         sources[count] = bytes == op->literal && op->count * 2 <= sizeof(op->literal)
                             ? HK_G17P_RANGE_SOURCE_CONSTANT
                             : HK_G17P_RANGE_SOURCE_UPLOADED;
         addr = isim_upload_cached(cmd, bytes, bytes, op->count * 2, 4);
      } else if (b == ISIM_LOAD_TEXTURE_INDEX) {
         /* The words follow the pushed texture indices: never a constant. */
         isim_range_aux(cmd, shader, count, HK_ISIM_RANGE_TEXTURE_INDEX, 0, j);
         sources[count] = HK_G17P_RANGE_SOURCE_ISIM;
         addr = isim_range_address(cmd, shader, HK_ISIM_RANGE_TEXTURE_INDEX, j);
      } else if (b == ISIM_LOAD_BLEND_CONSTANT && fs && op->count == 8 && !op->offset) {
         /* Apple's ConstantTypeFragmentBlendColor: the four floats of
          * setBlendColor. metal2vulkan states the constant blend factors, so
          * a change marks the fragment launch. This copy is not replayed: an
          * UPLOADED range keeps hk_g17p_launch_record() from recording the
          * stage, so every launch of it collects all its ranges again, this
          * copy included (hk_agx3_try_blend_const_only_fs_program() finds no
          * record and refuses). */
         const float *blend = cmd->vk.dynamic_graphics_state.cb.blend_constants;
         sources[count] = HK_G17P_RANGE_SOURCE_UPLOADED;
         addr = hk_pool_upload(cmd, blend, 4 * sizeof(float), 4);
      } else if (b == ISIM_LOAD_VERTEX_COUNT && !fs && op->count == 2) {
         /* The count follows the vertex buffers of record VERTEX. */
         isim_range_aux(cmd, shader, count, HK_ISIM_RANGE_VERTEX_COUNT, 0, j);
         sources[count] = HK_G17P_RANGE_SOURCE_ISIM;
         addr = isim_range_address(cmd, shader, HK_ISIM_RANGE_VERTEX_COUNT, j);
      } else if (b == ISIM_LOAD_ATTRIBUTE_STRIDE &&
                 shader->info.stage == MESA_SHADER_VERTEX) {
         /* The words follow the bound strides, from the draw state. */
         isim_range_aux(cmd, shader, count, HK_ISIM_RANGE_ATTRIBUTE_STRIDE, 0, j);
         sources[count] = HK_G17P_RANGE_SOURCE_ISIM;
         addr = isim_range_address(cmd, shader, HK_ISIM_RANGE_ATTRIBUTE_STRIDE, j);
      } else if (b == ISIM_LOAD_MESH_GRID &&
                 shader->info.stage == MESA_SHADER_MESH && op->count == 4) {
         /* The grid this draw publishes (hk_draw_mesh_native), whole: an
          * indirect draw's arguments or the uploaded counts, of a grid the
          * importer accepts only where one launch publishes it
          * (isim_mesh_grid_ok()). */
         const uint64_t grid = cmd->state.gfx.mesh.grid;
         if (!grid)
            return false;
         sources[count] = HK_G17P_RANGE_SOURCE_UPLOADED;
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
         sources[count] = HK_G17P_RANGE_SOURCE_UPLOADED;
         addr = hk_pool_upload(cmd, words, n * sizeof(words[0]), 4);
      } else if (b == ISIM_LOAD_CONSTANT_DATA) {
         const uint64_t data = hk_pool_upload(cmd, isim_load_bytes(op), op->offset, 16);
         if (!data)
            return false;
         sources[count] = HK_G17P_RANGE_SOURCE_UPLOADED;
         addr = hk_pool_upload(cmd, &data, sizeof(data), 8);
      } else if (b == 45 && !fs && op->count == 2 && !op->offset &&
                 cmd->state.gfx.draw_params) {
         isim_range_aux(cmd, shader, count, HK_ISIM_RANGE_BASE_INSTANCE, 0, 0);
         sources[count] = HK_G17P_RANGE_SOURCE_ISIM;
         addr = isim_range_address(cmd, shader, HK_ISIM_RANGE_BASE_INSTANCE, 0);
      } else if (b < r->buffers && b < ARRAY_SIZE(cmd->state.gfx.vb) &&
                 vb[b].addr && !(vb[b].addr & 3) &&
                 op->offset <= vb[b].range && op->count * 2 <= vb[b].range - op->offset) {
         isim_range_aux(cmd, shader, count, b, op->offset, 0);
         sources[count] = HK_G17P_RANGE_SOURCE_VB;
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
   }
   *range_count = count;
   return true;
}
