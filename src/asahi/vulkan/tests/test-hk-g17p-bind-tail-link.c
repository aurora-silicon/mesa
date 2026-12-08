/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Regression test for G17P bind-tail closure across VDM stream links:
 * hk_agx3_close_dangling_bind_tail() must emit the 4-byte draw_state_offset
 * and 8-byte VDM_STREAM_LINK in place (without rolling the CS chunk) and
 * invalidate cached bind-tail, restart-index, and VDM vertex state across the
 * link.
 */

#undef NDEBUG
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../hk_cmd_draw.c"

#define CHECK(x)                                                               \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x);          \
         abort();                                                              \
      }                                                                        \
   } while (0)

int
main(void)
{
   struct hk_physical_device pdev = {0};
   struct hk_device dev = {0};
   struct hk_cmd_pool pool = {0};
   struct hk_cmd_buffer cmd = {0};
   struct hk_cs cs = {0};
   uint8_t stream[256] = {0};

   pdev.dev.chip = AGX_CHIP_G17P;
   dev.vk.physical = &pdev.vk;
   dev.vk.alloc = *vk_default_allocator();
   dev.dev.chip = AGX_CHIP_G17P;

   pool.vk.base.type = VK_OBJECT_TYPE_COMMAND_POOL;
   pool.vk.base.device = &dev.vk;
   pool.vk.alloc = *vk_default_allocator();

   cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   cmd.vk.base.device = &dev.vk;
   cmd.vk.pool = &pool.vk;

   /* Set up a G17P VDM CS with exactly 16 bytes remaining so any stray
    * rollover inside hk_agx3_close_dangling_bind_tail() would fail. */
   cs.cmd = &cmd;
   cs.type = HK_CS_VDM;
   cs.start = stream;
   cs.current = stream + sizeof(stream) - 16;
   cs.end = stream + sizeof(stream);
   cs.chunk.cpu = stream;
   cs.chunk.gpu = UINT64_C(0x30000000);

   struct hk_vdm_allocation vdm_alloc = {
      .addr = cs.chunk.gpu,
      .size = sizeof(stream),
      .alias = AGX_G17P_VDM_ALIAS_BASE,
   };
   list_inithead(&cmd.vdm_allocations);
   list_inithead(&cmd.uploader.main.bos);
   cmd.g17p_vdm_last_allocation = &vdm_alloc;

   /* Pretend a bind tail was just emitted and is live on the stream. */
   const uint64_t tail_va = cs.chunk.gpu + 64;
   cmd.state.gfx.g17p_bind_tail_memo.valid = true;
   cmd.state.gfx.g17p_bind_tail_memo.state_compact = tail_va;
   cs.g17p_draw_state.offset = 0x100;
   cs.g17p_draw_state.viewport_count = 1;
   cs.g17p_bind_tail.valid = true;
   cs.g17p_bind_tail.state_compact = tail_va;
   cs.g17p_bind_tail.viewport_count = 1;
   cs.restart_index_set = true;
   cs.agx3_vdm_vs_emitted_valid = true;
   cs.stream_linked = false;

   uint8_t *before = cs.current;
   hk_agx3_close_dangling_bind_tail(&cmd, &cs, true);

   CHECK(!vk_command_buffer_has_error(&cmd.vk));
   CHECK(cs.chunk.cpu == stream);
   CHECK(cs.current == before + 4 + AGX_VDM_STREAM_LINK_CORE_LENGTH);
   CHECK(cs.stream_linked);
   CHECK(!cs.g17p_bind_tail.valid);
   CHECK(!cs.restart_index_set);
   CHECK(!cs.agx3_vdm_vs_emitted_valid);
   CHECK(cmd.state.gfx.dirty & HK_DIRTY_VARYINGS);

   return 0;
}
