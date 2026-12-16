/*
 * isim_cmd_stream(): Borealis' private native-lane entry for iSim. The
 * stream format is in hk_isim_stream.h (shared with the runtime).
 *
 * Each op applies its state as the Vulkan command the runtime recorded
 * before would have, calling the driver directly instead of going through
 * the dispatch table: vertex buffers through hk_cmd_bind_vertex_buffer()
 * (an identical rebind changes nothing), the index buffer and push
 * constants through their entry points (pushes compare before they dirty
 * anything), and draws through hk_CmdDraw()/hk_CmdDrawIndexed() with every
 * admission check of a draw. isim_stream_draw() is the one place a draw is
 * emitted, for a later specialized AGX encoder.
 *
 * Implemented: VB, PUSH, INDEX, DRAW, DRAW_INDEXED. The pipeline and
 * dynamic-state ops fail the call with VK_ERROR_FEATURE_NOT_PRESENT for now;
 * malformed streams fail it with VK_ERROR_UNKNOWN. Every failure logs the op,
 * its word in the stream and the reason ("isim: stream ..."), once per call.
 *
 * Included at the end of hk_cmd_draw.c.
 */
#include "hk_isim_stream.h"

PUBLIC VkResult
isim_cmd_stream(VkCommandBuffer commandBuffer, const uint32_t *words,
                uint32_t count);

static inline uint64_t
isim_word64(const uint32_t *p)
{
   return p[0] | ((uint64_t)p[1] << 32);
}

/* NULL if the bound graphics shaders are iSim native programs, a vertex
 * program and at most a fragment program as isim_create_graphics_pipeline()
 * builds them, else why not. A pipeline without a fragment program (a
 * depth-only pass) draws with hk's empty dev->null_fs, which
 * hk_cmd_bind_graphics_shader() binds for a null fragment stage. */
static const char *
isim_stream_shaders_not_native(const struct hk_device *dev,
                               const struct hk_graphics_state *gfx)
{
   const struct hk_api_shader *vs = gfx->shaders[MESA_SHADER_VERTEX];
   const struct hk_api_shader *fs = gfx->shaders[MESA_SHADER_FRAGMENT];
   if (!vs || !vs->variants[HK_VS_VARIANT_HW].info.isim_monolithic)
      return "the bound vertex shader is not an iSim native program";
   if (fs && fs != dev->null_fs && !fs->variants[0].info.isim_monolithic)
      return "the bound fragment shader is not an iSim native program";
   if (gfx->shaders[MESA_SHADER_TESS_CTRL] ||
       gfx->shaders[MESA_SHADER_TESS_EVAL] ||
       gfx->shaders[MESA_SHADER_GEOMETRY] || gfx->shaders[MESA_SHADER_TASK] ||
       gfx->shaders[MESA_SHADER_MESH])
      return "a tessellation, geometry, task or mesh shader is bound";
   return NULL;
}

static const char *
isim_stream_op_name(unsigned op)
{
   switch (op) {
   case ISIM_OP_PIPELINE: return "PIPELINE";
   case ISIM_OP_VB: return "VB";
   case ISIM_OP_PUSH: return "PUSH";
   case ISIM_OP_INDEX: return "INDEX";
   case ISIM_OP_VIEWPORT: return "VIEWPORT";
   case ISIM_OP_SCISSOR: return "SCISSOR";
   case ISIM_OP_CULL: return "CULL";
   case ISIM_OP_TOPOLOGY: return "TOPOLOGY";
   case ISIM_OP_DEPTH: return "DEPTH";
   case ISIM_OP_DEPTH_BIAS: return "DEPTH_BIAS";
   case ISIM_OP_STENCIL: return "STENCIL";
   case ISIM_OP_BLEND_CONSTANTS: return "BLEND_CONSTANTS";
   case ISIM_OP_DRAW: return "DRAW";
   case ISIM_OP_DRAW_INDEXED: return "DRAW_INDEXED";
   default: return "unknown";
   }
}

/* Emit one draw of the stream; the bound shaders are iSim native ones. */
static inline void
isim_stream_draw(struct hk_cmd_buffer *cmd, bool indexed, const uint32_t *p)
{
   VkCommandBuffer handle = hk_cmd_buffer_to_handle(cmd);
   if (indexed)
      hk_CmdDrawIndexed(handle, p[0], p[1], p[2], (int32_t)p[3], p[4]);
   else
      hk_CmdDraw(handle, p[0], p[1], p[2], p[3]);
}

/* Apply op with its payload p of n words, all inside the stream. A failure
 * says why in *why. */
static VkResult
isim_stream_op(struct hk_cmd_buffer *cmd, unsigned op, const uint32_t *p,
               uint32_t n, bool *native, const char **why)
{
   switch (op) {
   case ISIM_OP_VB: {
      *why = "malformed vertex buffer binding";
      if (n < 2)
         return VK_ERROR_UNKNOWN;
      const uint32_t first = p[0], count = p[1];
      const uint32_t max = ARRAY_SIZE(cmd->state.gfx.vb);
      if (first > max || count > max - first || n != 2 + 4 * count)
         return VK_ERROR_UNKNOWN;
      /* hk_CmdBindVertexBuffers2() without sizes or strides, as
       * vkCmdBindVertexBuffers() calls it. */
      for (uint32_t i = 0; i < count; ++i) {
         VK_FROM_HANDLE(hk_buffer, buffer,
                        (VkBuffer)(uintptr_t)isim_word64(p + 2 + 4 * i));
         hk_cmd_note_alias_fd_buffer(cmd, buffer);
         hk_cmd_bind_vertex_buffer(
            cmd, first + i,
            hk_buffer_addr_range(buffer, isim_word64(p + 4 + 4 * i),
                                 VK_WHOLE_SIZE, true));
      }
      return VK_SUCCESS;
   }
   case ISIM_OP_PUSH: {
      *why = "malformed push constants";
      if (n < 2)
         return VK_ERROR_UNKNOWN;
      const uint32_t offset = p[0], size = p[1];
      const uint32_t max = sizeof(cmd->state.gfx.descriptors.root.push);
      if ((offset | size) & 3 || offset > max || size > max - offset ||
          n != 2 + size / 4)
         return VK_ERROR_UNKNOWN;
      /* The runtime pushes for every stage of its layout. */
      if (size)
         hk_CmdPushConstants(hk_cmd_buffer_to_handle(cmd), VK_NULL_HANDLE,
                             VK_SHADER_STAGE_ALL, offset, size, p + 2);
      return VK_SUCCESS;
   }
   case ISIM_OP_INDEX: {
      *why = "malformed index buffer binding";
      if (n != 5)
         return VK_ERROR_UNKNOWN;
      const VkIndexType type = p[4];
      if (type != VK_INDEX_TYPE_UINT16 && type != VK_INDEX_TYPE_UINT32 &&
          type != VK_INDEX_TYPE_UINT8_KHR)
         return VK_ERROR_UNKNOWN;
      /* vkCmdBindIndexBuffer() binds the whole size from the offset. */
      hk_CmdBindIndexBuffer2KHR(hk_cmd_buffer_to_handle(cmd),
                                (VkBuffer)(uintptr_t)isim_word64(p),
                                isim_word64(p + 2), VK_WHOLE_SIZE, type);
      return VK_SUCCESS;
   }
   case ISIM_OP_DRAW:
   case ISIM_OP_DRAW_INDEXED:
      *why = "malformed draw";
      if (n != (op == ISIM_OP_DRAW ? 4 : 5))
         return VK_ERROR_UNKNOWN;
      /* No op of the stream binds shaders, so one check per call covers
       * every draw in it. */
      if (!*native) {
         *why = isim_stream_shaders_not_native(hk_cmd_buffer_device(cmd),
                                               &cmd->state.gfx);
         if (*why)
            return VK_ERROR_FEATURE_NOT_PRESENT;
         *native = true;
      }
      isim_stream_draw(cmd, op == ISIM_OP_DRAW_INDEXED, p);
      /* A refused draw leaves the command buffer in error; the draw path
       * logged its own reason. */
      *why = "the draw was refused";
      return vk_command_buffer_get_record_result(&cmd->vk);
   case ISIM_OP_PIPELINE:
   case ISIM_OP_VIEWPORT:
   case ISIM_OP_SCISSOR:
   case ISIM_OP_CULL:
   case ISIM_OP_TOPOLOGY:
   case ISIM_OP_DEPTH:
   case ISIM_OP_DEPTH_BIAS:
   case ISIM_OP_STENCIL:
   case ISIM_OP_BLEND_CONSTANTS:
      *why = "pipeline and dynamic-state ops are not implemented";
      return VK_ERROR_FEATURE_NOT_PRESENT;
   default:
      *why = "unknown op";
      return VK_ERROR_UNKNOWN;
   }
}

PUBLIC VkResult
isim_cmd_stream(VkCommandBuffer commandBuffer, const uint32_t *words,
                uint32_t count)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   if (!cmd)
      return VK_ERROR_UNKNOWN;
   if (vk_command_buffer_has_error(&cmd->vk))
      return vk_command_buffer_get_record_result(&cmd->vk);

   /* Secondary command buffers queue their commands for replay
    * (vk_cmd_enqueue_unless_primary); nothing here is queued. */
   VkResult result = VK_SUCCESS;
   const char *why = NULL;
   unsigned op = 0;
   uint32_t at = 0;
   if (cmd->vk.level != VK_COMMAND_BUFFER_LEVEL_PRIMARY) {
      result = VK_ERROR_UNKNOWN;
      why = "not a primary command buffer";
   } else if (count && !words) {
      result = VK_ERROR_UNKNOWN;
      why = "no words";
   }

   bool native = false;
   while (result == VK_SUCCESS && at < count) {
      const uint32_t header = words[at];
      const uint32_t n = header & 0xffff;
      op = header >> 16;
      if (n > count - at - 1) {
         result = VK_ERROR_UNKNOWN;
         why = "payload past the end of the stream";
         break;
      }
      result = isim_stream_op(cmd, op, words + at + 1, n, &native, &why);
      if (result == VK_SUCCESS)
         at += 1 + n;
   }

   if (result != VK_SUCCESS) {
      mesa_loge("isim: stream op %s (%u) at word %u of %u refused: %s",
                isim_stream_op_name(op), op, at, count, why ? why : "?");
      vk_command_buffer_set_error(&cmd->vk, result);
      return vk_command_buffer_get_record_result(&cmd->vk);
   }
   return VK_SUCCESS;
}
