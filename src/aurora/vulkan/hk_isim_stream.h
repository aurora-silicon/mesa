/*
 * Borealis' private native-lane entry for iSim (shared interface with
 * metal2vulkan-runtime src/render/lane.rs; change both together).
 *
 * The runtime records the draws of a render encoder whose pipelines are all
 * native (Apple-compiled, imported with isim_import_*) as one word stream and
 * hands it over with a single call, instead of one Vulkan call per state
 * change and per draw. The command buffer must be inside vkCmdBeginRendering
 * with the runtime's descriptor set 1 bound for the graphics layout; the
 * stream changes nothing else the runtime tracks besides the state it names.
 *
 * Stream: little-endian u32 words. Each op is a header word
 * (op << 16 | payload words) followed by its payload. 64-bit values are two
 * words, low first. Unknown ops, short payloads, a pipeline that is not an
 * iSim native pipeline, or a draw iSim's strict admission refuses make the
 * whole call fail (no fallback); the command buffer is then in error.
 *
 * Borealis implements VB, PUSH (as vkCmdPushConstants with
 * VK_SHADER_STAGE_ALL), INDEX, DRAW and DRAW_INDEXED, for primary command
 * buffers only. PIPELINE and the dynamic-state ops fail the call with
 * VK_ERROR_FEATURE_NOT_PRESENT, as does a draw whose bound shaders are not
 * iSim native or that admission refuses; a malformed stream or a secondary
 * command buffer fails it with VK_ERROR_UNKNOWN.
 */
#pragma once

#include <stdint.h>
#include <vulkan/vulkan_core.h>

enum isim_stream_op {
   /* u64 VkPipeline: a graphics pipeline from isim_create_graphics_pipeline */
   ISIM_OP_PIPELINE = 1,
   /* u32 first binding, u32 n, n x {u64 VkBuffer, u64 offset}: vertex
    * buffers exactly as vkCmdBindVertexBuffers(first, n, buffers, offsets)
    * binds them (whole size from the offset); VK_NULL_HANDLE unbinds */
   ISIM_OP_VB = 2,
   /* u32 offset bytes, u32 size bytes (multiple of 4), size/4 words: push
    * constants of the runtime's graphics layout (texture and sampler ids) */
   ISIM_OP_PUSH = 3,
   /* u64 VkBuffer, u64 offset, u32 VkIndexType: exactly as
    * vkCmdBindIndexBuffer */
   ISIM_OP_INDEX = 4,
   /* f32 x, y, width, height, min depth, max depth (one viewport) */
   ISIM_OP_VIEWPORT = 5,
   /* i32 x, y, u32 width, height (one scissor) */
   ISIM_OP_SCISSOR = 6,
   /* u32 VkCullModeFlags, VkFrontFace */
   ISIM_OP_CULL = 7,
   /* u32 VkPrimitiveTopology, u32 primitive restart enable */
   ISIM_OP_TOPOLOGY = 8,
   /* u32 depth test enable, depth write enable, VkCompareOp */
   ISIM_OP_DEPTH = 9,
   /* u32 enable, f32 constant factor, f32 clamp, f32 slope factor */
   ISIM_OP_DEPTH_BIAS = 10,
   /* u32 enable, then front and back: u32 fail op, pass op, depth fail op,
    * VkCompareOp, compare mask, write mask, reference (15 words) */
   ISIM_OP_STENCIL = 11,
   /* f32 r, g, b, a */
   ISIM_OP_BLEND_CONSTANTS = 12,
   /* u32 vertex count, instance count, first vertex, first instance */
   ISIM_OP_DRAW = 13,
   /* u32 index count, instance count, first index, i32 vertex offset,
    * u32 first instance */
   ISIM_OP_DRAW_INDEXED = 14,
};

#define ISIM_OP_HEADER(op, words) (((uint32_t)(op) << 16) | (uint32_t)(words))

/* VK_SUCCESS, or an error after which the command buffer is in error. */
typedef VkResult (*isim_cmd_stream_fn)(VkCommandBuffer cmd, const uint32_t *words,
                                       uint32_t count);
