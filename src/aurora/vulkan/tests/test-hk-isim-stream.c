/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* Host test of hk_isim_draw.h, the native lane's stream entry
 * isim_cmd_stream().
 *
 * A native pipeline without a fragment program (a depth-only pass, as the
 * suite's scenes_shadow_map records for its shadow map) binds hk's empty
 * dev->null_fs for the fragment stage; the stream draws with it as the
 * runtime's own vkCmdDraw path does. Every refusal names its op, its word in
 * the stream and the reason in one "isim: stream ..." error line, leaves the
 * command buffer in error, and a later call returns that error without
 * applying anything.
 *
 * The header is compiled against stand-ins for the driver state it reads
 * and the entry points it calls; each mirrors only what hk_isim_draw.h
 * uses. */

#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <vulkan/vulkan_core.h>

#include "util/macros.h"

#define CHECK(x) do { if (!(x)) { \
   fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); abort(); \
} } while (0)

/* ---- stand-ins for the driver state hk_isim_draw.h reads ---- */

#define HK_MAX_PUSH_SIZE 256
#define AGX_MAX_VBUFS 32

typedef enum {
   MESA_SHADER_VERTEX = 0,
   MESA_SHADER_TESS_CTRL,
   MESA_SHADER_TESS_EVAL,
   MESA_SHADER_GEOMETRY,
   MESA_SHADER_FRAGMENT,
   MESA_SHADER_COMPUTE,
   MESA_SHADER_TASK,
   MESA_SHADER_MESH,
   MESA_SHADER_STAGES,
} gl_shader_stage;

enum { HK_VS_VARIANT_SW, HK_VS_VARIANT_HW, HK_VS_VARIANTS };

struct hk_shader_info {
   bool isim_monolithic;
};

struct hk_shader {
   struct hk_shader_info info;
};

struct hk_api_shader {
   struct hk_shader variants[HK_VS_VARIANTS];
};

struct hk_addr_range {
   uint64_t addr;
   uint64_t range;
};

struct hk_root_descriptor_table {
   uint8_t push[HK_MAX_PUSH_SIZE];
};

struct hk_descriptor_state {
   struct hk_root_descriptor_table root;
};

struct hk_graphics_state {
   struct hk_addr_range vb[AGX_MAX_VBUFS];
   struct hk_api_shader *shaders[MESA_SHADER_STAGES];
   struct hk_descriptor_state descriptors;
};

struct vk_command_buffer {
   VkCommandBufferLevel level;
   VkResult record_result;
};

struct hk_device {
   struct hk_api_shader *null_fs;
};

struct hk_cmd_buffer {
   struct vk_command_buffer vk;
   struct hk_device *dev;
   struct {
      struct hk_graphics_state gfx;
   } state;
};

struct hk_buffer {
   uint64_t addr;
   uint64_t size;
   int alias_fd;
};

#define VK_FROM_HANDLE(type, name, handle) \
   struct type *name = type##_from_handle(handle)

static struct hk_cmd_buffer *
hk_cmd_buffer_from_handle(VkCommandBuffer handle)
{
   return (struct hk_cmd_buffer *)handle;
}

static VkCommandBuffer
hk_cmd_buffer_to_handle(struct hk_cmd_buffer *cmd)
{
   return (VkCommandBuffer)cmd;
}

static struct hk_buffer *
hk_buffer_from_handle(VkBuffer handle)
{
   return (struct hk_buffer *)(uintptr_t)handle;
}

static struct hk_device *
hk_cmd_buffer_device(struct hk_cmd_buffer *cmd)
{
   return cmd->dev;
}

static bool
vk_command_buffer_has_error(const struct vk_command_buffer *cmd)
{
   return cmd->record_result != VK_SUCCESS;
}

static VkResult
vk_command_buffer_get_record_result(const struct vk_command_buffer *cmd)
{
   return cmd->record_result;
}

static void
vk_command_buffer_set_error(struct vk_command_buffer *cmd, VkResult result)
{
   if (cmd->record_result == VK_SUCCESS)
      cmd->record_result = result;
}

/* What the stream did, in order. */
static char trace[4096];
static unsigned n_draws, n_logs, n_alias_notes;
static char last_log[256];
static VkResult refuse_draws; /* the draw path's admission result */

static void
note(const char *fmt, ...)
{
   size_t len = strlen(trace);
   va_list ap;
   va_start(ap, fmt);
   vsnprintf(trace + len, sizeof(trace) - len, fmt, ap);
   va_end(ap);
}

static void
mesa_loge(const char *fmt, ...)
{
   va_list ap;
   va_start(ap, fmt);
   vsnprintf(last_log, sizeof(last_log), fmt, ap);
   va_end(ap);
   ++n_logs;
}

#define hk_cmd_note_alias_fd_buffer(cmd, buf)                                  \
   do {                                                                        \
      if ((buf) && (buf)->alias_fd)                                            \
         ++n_alias_notes;                                                      \
   } while (0)

static struct hk_addr_range
hk_buffer_addr_range(const struct hk_buffer *buffer, uint64_t offset,
                     uint64_t range, bool read_only)
{
   CHECK(read_only);
   if (!buffer)
      return (struct hk_addr_range){0, 0};
   CHECK(range == VK_WHOLE_SIZE);
   return (struct hk_addr_range){buffer->addr + offset, buffer->size - offset};
}

static void
hk_cmd_bind_vertex_buffer(struct hk_cmd_buffer *cmd, uint32_t vb_idx,
                          struct hk_addr_range addr_range)
{
   CHECK(vb_idx < AGX_MAX_VBUFS);
   cmd->state.gfx.vb[vb_idx] = addr_range;
   note("vb%u ", vb_idx);
}

static void
hk_CmdPushConstants(VkCommandBuffer commandBuffer, VkPipelineLayout layout,
                    VkShaderStageFlags stages, uint32_t offset, uint32_t size,
                    const void *values)
{
   struct hk_cmd_buffer *cmd = hk_cmd_buffer_from_handle(commandBuffer);
   CHECK(layout == VK_NULL_HANDLE && stages == VK_SHADER_STAGE_ALL);
   memcpy(cmd->state.gfx.descriptors.root.push + offset, values, size);
   note("push%u+%u ", offset, size);
}

static void
hk_CmdBindIndexBuffer2KHR(VkCommandBuffer commandBuffer, VkBuffer buffer,
                          VkDeviceSize offset, VkDeviceSize size,
                          VkIndexType type)
{
   CHECK(size == VK_WHOLE_SIZE);
   note("index%u ", (unsigned)type);
}

static void
draw_path(struct hk_cmd_buffer *cmd)
{
   /* hk_flush_shaders() binds null_fs for a fragment stage never bound. */
   if (!cmd->state.gfx.shaders[MESA_SHADER_FRAGMENT])
      cmd->state.gfx.shaders[MESA_SHADER_FRAGMENT] = cmd->dev->null_fs;
   if (refuse_draws != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, refuse_draws);
      return;
   }
   ++n_draws;
}

static void
hk_CmdDraw(VkCommandBuffer commandBuffer, uint32_t vertexCount,
           uint32_t instanceCount, uint32_t firstVertex,
           uint32_t firstInstance)
{
   note("draw%u ", vertexCount);
   draw_path(hk_cmd_buffer_from_handle(commandBuffer));
}

static void
hk_CmdDrawIndexed(VkCommandBuffer commandBuffer, uint32_t indexCount,
                  uint32_t instanceCount, uint32_t firstIndex,
                  int32_t vertexOffset, uint32_t firstInstance)
{
   note("drawi%u ", indexCount);
   draw_path(hk_cmd_buffer_from_handle(commandBuffer));
}

#include "hk_isim_draw.h"

/* ---- test fixtures ---- */

static struct hk_api_shader native_vs, native_fs, plain_fs, null_fs, gs;
static struct hk_device dev = {.null_fs = &null_fs};
static struct hk_buffer vbuf = {.addr = 0x10000, .size = 0x1000};
static struct hk_buffer ibuf = {.addr = 0x20000, .size = 0x100};

static struct hk_cmd_buffer
fresh_cmd(struct hk_api_shader *fs)
{
   native_vs.variants[HK_VS_VARIANT_HW].info.isim_monolithic = true;
   native_fs.variants[0].info.isim_monolithic = true;
   struct hk_cmd_buffer cmd = {
      .vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .dev = &dev,
   };
   cmd.state.gfx.shaders[MESA_SHADER_VERTEX] = &native_vs;
   cmd.state.gfx.shaders[MESA_SHADER_FRAGMENT] = fs;
   trace[0] = 0;
   last_log[0] = 0;
   n_draws = n_logs = 0;
   refuse_draws = VK_SUCCESS;
   return cmd;
}

#define HDR(op, n) (((uint32_t)(op) << 16) | (n))
#define LO(x) ((uint32_t)(uintptr_t)(x))
#define HI(x) ((uint32_t)((uint64_t)(uintptr_t)(x) >> 32))

/* scenes_shadow_map's shadow pass as the lane records it: one vertex
 * buffer, the light's matrix as pushes, an index buffer and an indexed
 * draw, then a plain draw. */
static uint32_t shadow_pass[32];
static uint32_t shadow_pass_words;

static void
build_shadow_pass(void)
{
   uint32_t *w = shadow_pass;
   *w++ = HDR(ISIM_OP_VB, 6);
   *w++ = 0; *w++ = 1;
   *w++ = LO(&vbuf); *w++ = HI(&vbuf); *w++ = 0x40; *w++ = 0;
   *w++ = HDR(ISIM_OP_PUSH, 6);
   *w++ = 0; *w++ = 16;
   *w++ = 1; *w++ = 2; *w++ = 3; *w++ = 4;
   *w++ = HDR(ISIM_OP_INDEX, 5);
   *w++ = LO(&ibuf); *w++ = HI(&ibuf); *w++ = 0; *w++ = 0;
   *w++ = VK_INDEX_TYPE_UINT16;
   *w++ = HDR(ISIM_OP_DRAW_INDEXED, 5);
   *w++ = 36; *w++ = 1; *w++ = 0; *w++ = 0; *w++ = 0;
   *w++ = HDR(ISIM_OP_DRAW, 4);
   *w++ = 6; *w++ = 1; *w++ = 0; *w++ = 0;
   shadow_pass_words = w - shadow_pass;
}

static VkResult
run(struct hk_cmd_buffer *cmd, const uint32_t *words, uint32_t count)
{
   return isim_cmd_stream(hk_cmd_buffer_to_handle(cmd), words, count);
}

/* ---- tests ---- */

static void
test_depth_only_pass_draws_with_null_fs(void)
{
   /* The pipeline has no fragment program: vkCmdBindPipeline bound
    * dev->null_fs, which is not an iSim program. */
   struct hk_cmd_buffer cmd = fresh_cmd(&null_fs);
   CHECK(run(&cmd, shadow_pass, shadow_pass_words) == VK_SUCCESS);
   CHECK(cmd.vk.record_result == VK_SUCCESS);
   CHECK(n_draws == 2 && n_logs == 0);
   CHECK(!strcmp(trace, "vb0 push0+16 index0 drawi36 draw6 "));
   CHECK(cmd.state.gfx.vb[0].addr == vbuf.addr + 0x40);
   CHECK(cmd.state.gfx.descriptors.root.push[4] == 2);

   /* A fragment stage never bound at all draws the same way. */
   cmd = fresh_cmd(NULL);
   CHECK(run(&cmd, shadow_pass, shadow_pass_words) == VK_SUCCESS);
   CHECK(n_draws == 2 && n_logs == 0);
   CHECK(cmd.state.gfx.shaders[MESA_SHADER_FRAGMENT] == &null_fs);

   /* And a native fragment program, as before. */
   cmd = fresh_cmd(&native_fs);
   CHECK(run(&cmd, shadow_pass, shadow_pass_words) == VK_SUCCESS);
   CHECK(n_draws == 2 && n_logs == 0);
}

static void
test_non_native_shaders_are_refused_by_name(void)
{
   /* The draw follows VB (7 words), PUSH (7) and INDEX (6). */
   const uint32_t draw_at = 7 + 7 + 6;

   struct hk_cmd_buffer cmd = fresh_cmd(&plain_fs);
   CHECK(run(&cmd, shadow_pass, shadow_pass_words) ==
         VK_ERROR_FEATURE_NOT_PRESENT);
   CHECK(n_draws == 0 && n_logs == 1);
   char want[256];
   snprintf(want, sizeof(want),
            "isim: stream op DRAW_INDEXED (14) at word %u of %u refused: "
            "the bound fragment shader is not an iSim native program",
            draw_at, shadow_pass_words);
   CHECK(!strcmp(last_log, want));
   /* The state before the draw was applied; nothing after it. */
   CHECK(!strcmp(trace, "vb0 push0+16 index0 "));

   cmd = fresh_cmd(&native_fs);
   native_vs.variants[HK_VS_VARIANT_HW].info.isim_monolithic = false;
   CHECK(run(&cmd, shadow_pass, shadow_pass_words) ==
         VK_ERROR_FEATURE_NOT_PRESENT);
   CHECK(strstr(last_log, "the bound vertex shader is not an iSim native "
                          "program"));

   cmd = fresh_cmd(&null_fs);
   cmd.state.gfx.shaders[MESA_SHADER_VERTEX] = NULL;
   CHECK(run(&cmd, shadow_pass, shadow_pass_words) ==
         VK_ERROR_FEATURE_NOT_PRESENT);
   CHECK(strstr(last_log, "the bound vertex shader is not an iSim native "
                          "program"));

   cmd = fresh_cmd(&null_fs);
   cmd.state.gfx.shaders[MESA_SHADER_GEOMETRY] = &gs;
   CHECK(run(&cmd, shadow_pass, shadow_pass_words) ==
         VK_ERROR_FEATURE_NOT_PRESENT);
   CHECK(strstr(last_log, "a tessellation, geometry, task or mesh shader is "
                          "bound"));
   CHECK(n_draws == 0);
}

static void
test_unimplemented_ops_are_refused_by_name(void)
{
   const uint32_t words[] = {
      HDR(ISIM_OP_DRAW, 4), 3, 1, 0, 0,
      HDR(ISIM_OP_VIEWPORT, 6), 0, 0, 0, 0, 0, 0,
      HDR(ISIM_OP_DRAW, 4), 3, 1, 0, 0,
   };
   struct hk_cmd_buffer cmd = fresh_cmd(&native_fs);
   CHECK(run(&cmd, words, ARRAY_SIZE(words)) == VK_ERROR_FEATURE_NOT_PRESENT);
   CHECK(n_draws == 1 && n_logs == 1);
   CHECK(!strcmp(last_log, "isim: stream op VIEWPORT (5) at word 5 of 17 "
                           "refused: pipeline and dynamic-state ops are not "
                           "implemented"));

   const uint32_t pipeline[] = {HDR(ISIM_OP_PIPELINE, 2), 0x1234, 0};
   cmd = fresh_cmd(&native_fs);
   CHECK(run(&cmd, pipeline, ARRAY_SIZE(pipeline)) ==
         VK_ERROR_FEATURE_NOT_PRESENT);
   CHECK(!strcmp(last_log, "isim: stream op PIPELINE (1) at word 0 of 3 "
                           "refused: pipeline and dynamic-state ops are not "
                           "implemented"));

   const uint32_t unknown[] = {HDR(99, 0)};
   cmd = fresh_cmd(&native_fs);
   CHECK(run(&cmd, unknown, 1) == VK_ERROR_UNKNOWN);
   CHECK(!strcmp(last_log, "isim: stream op unknown (99) at word 0 of 1 "
                           "refused: unknown op"));
}

static void
test_malformed_streams_are_refused_by_name(void)
{
   static const struct {
      uint32_t words[8];
      uint32_t count;
      const char *log;
   } cases[] = {
      {{HDR(ISIM_OP_DRAW, 4), 3, 1}, 3,
       "isim: stream op DRAW (13) at word 0 of 3 refused: payload past the "
       "end of the stream"},
      {{HDR(ISIM_OP_DRAW, 3), 3, 1, 0}, 4,
       "isim: stream op DRAW (13) at word 0 of 4 refused: malformed draw"},
      {{HDR(ISIM_OP_VB, 2), 31, 2}, 3,
       "isim: stream op VB (2) at word 0 of 3 refused: malformed vertex "
       "buffer binding"},
      {{HDR(ISIM_OP_PUSH, 3), 2, 4, 0}, 4,
       "isim: stream op PUSH (3) at word 0 of 4 refused: malformed push "
       "constants"},
      {{HDR(ISIM_OP_PUSH, 3), 252, 8, 0, 0}, 4,
       "isim: stream op PUSH (3) at word 0 of 4 refused: malformed push "
       "constants"},
      {{HDR(ISIM_OP_INDEX, 5), 0, 0, 0, 0, 7}, 6,
       "isim: stream op INDEX (4) at word 0 of 6 refused: malformed index "
       "buffer binding"},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      struct hk_cmd_buffer cmd = fresh_cmd(&native_fs);
      CHECK(run(&cmd, cases[i].words, cases[i].count) == VK_ERROR_UNKNOWN);
      if (strcmp(last_log, cases[i].log)) {
         fprintf(stderr, "case %u: got \"%s\"\n", i, last_log);
         CHECK(!"log");
      }
      CHECK(n_draws == 0 && n_logs == 1);
   }

   struct hk_cmd_buffer cmd = fresh_cmd(&native_fs);
   CHECK(run(&cmd, NULL, 4) == VK_ERROR_UNKNOWN);
   CHECK(strstr(last_log, "refused: no words"));

   cmd = fresh_cmd(&native_fs);
   cmd.vk.level = VK_COMMAND_BUFFER_LEVEL_SECONDARY;
   CHECK(run(&cmd, shadow_pass, shadow_pass_words) == VK_ERROR_UNKNOWN);
   CHECK(strstr(last_log, "refused: not a primary command buffer"));
   CHECK(trace[0] == 0);

   /* An empty stream is a no-op. */
   cmd = fresh_cmd(&native_fs);
   CHECK(run(&cmd, NULL, 0) == VK_SUCCESS && n_logs == 0);
}

static void
test_a_refused_draw_says_so(void)
{
   struct hk_cmd_buffer cmd = fresh_cmd(&null_fs);
   refuse_draws = VK_ERROR_FEATURE_NOT_PRESENT;
   CHECK(run(&cmd, shadow_pass, shadow_pass_words) ==
         VK_ERROR_FEATURE_NOT_PRESENT);
   CHECK(n_logs == 1);
   CHECK(strstr(last_log, "isim: stream op DRAW_INDEXED (14) at word 20 of"));
   CHECK(strstr(last_log, "refused: the draw was refused"));
   /* Nothing after the refused draw. */
   CHECK(!strcmp(trace, "vb0 push0+16 index0 drawi36 "));
}

static void
test_the_error_persists(void)
{
   struct hk_cmd_buffer cmd = fresh_cmd(&plain_fs);
   CHECK(run(&cmd, shadow_pass, shadow_pass_words) ==
         VK_ERROR_FEATURE_NOT_PRESENT);
   CHECK(n_logs == 1);

   /* The next call returns the recorded error, applies nothing and logs
    * nothing new: the first refusal is the one to read. */
   trace[0] = 0;
   cmd.state.gfx.shaders[MESA_SHADER_FRAGMENT] = &native_fs;
   CHECK(run(&cmd, shadow_pass, shadow_pass_words) ==
         VK_ERROR_FEATURE_NOT_PRESENT);
   CHECK(n_logs == 1 && n_draws == 0 && trace[0] == 0);
}

int
main(void)
{
   build_shadow_pass();
   test_depth_only_pass_draws_with_null_fs();
   test_non_native_shaders_are_refused_by_name();
   test_unimplemented_ops_are_refused_by_name();
   test_malformed_streams_are_refused_by_name();
   test_a_refused_draw_says_so();
   test_the_error_persists();
   printf("hk_isim_stream: all tests passed\n");
   return 0;
}
