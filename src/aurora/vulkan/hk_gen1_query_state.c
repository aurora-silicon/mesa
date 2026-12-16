/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include "hk_cmd_buffer.h"
#include "hk_acceleration_structure.h"
#include "aurora/lib/agx_rt_compute_gen1.h"
#include "aurora/lib/agx_scs_layout.h"
#include "util/u_debug.h"
#include <string.h>

#define HK_GEN1_RQ_USER_IMAGE_SIZE       0x60000u
#define HK_GEN1_RQ_STATE_ALIGN           0x4000u
#define HK_GEN1_RQ_UNIFORM_BYTES         512u
#define HK_GEN1_RQ_UNIFORM_TEMPLATE_BYTES 320u
#define HK_GEN1_RQ_CONTEXT_OFFSET        352u
#define HK_GEN1_RQ_MAX_CONTEXT_WORDS                                           \
   ((HK_GEN1_RQ_UNIFORM_BYTES - HK_GEN1_RQ_CONTEXT_OFFSET) / sizeof(uint32_t))
#define HK_GEN1_RQ_TABLE_OFFSET          UINT64_C(0x50000)
#define HK_GEN1_RQ_LEGACY_STATE_BASE     UINT64_C(0x20d0000000)
#define HK_GEN1_RQ_LEGACY_STATE_END      UINT64_C(0x20d0060000)

/* The generated runtime writes traversal state with stscs, into the kernel's
 * per-kick SCS allocation. The user image supplies only global-load data;
 * mutable AS tables and launch contexts have their own allocations. Keep a
 * command-buffer reference just as we do for the runtime code and IFT.
 * External diagnostic runtimes retain private, fully initialized storage.
 */
uint64_t
hk_gen1_query_state(struct hk_cmd_buffer *cmd,
                    const struct agx_scs_layout_gen2 *scs)
{
   if (!cmd)
      return 0;

   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (!dev)
      return 0;

   const bool compact = scs && dev->gen1_rq_instances &&
      scs->packed == UINT64_C(0x0058000060010070);
   struct agx_bo *cached =
      compact ? dev->gen1_rq_compact_state : dev->gen1_rq_state;
   if (cached) {
      if (!cached->va || !cached->va->addr)
         return 0;
      hk_cmd_buffer_retain_bo(cmd, cached);
      return cached->va->addr;
   }

   if (!scs || !dev->gen1_rq_user_image)
      return 0;

   if ((uint64_t)scs->end[12] > UINT32_MAX - (HK_GEN1_RQ_STATE_ALIGN - 1u))
      return 0;

   const uint32_t size =
      MAX2(HK_GEN1_RQ_USER_IMAGE_SIZE,
           (uint32_t)ALIGN_POT((uint64_t)scs->end[12], HK_GEN1_RQ_STATE_ALIGN));
   struct agx_ptr state = hk_pool_alloc(cmd, size, HK_GEN1_RQ_STATE_ALIGN);
   if (!state.cpu || !state.gpu)
      return 0;

   memcpy(state.cpu, dev->gen1_rq_user_image, HK_GEN1_RQ_USER_IMAGE_SIZE);
   if (size > HK_GEN1_RQ_USER_IMAGE_SIZE)
      memset((uint8_t *)state.cpu + HK_GEN1_RQ_USER_IMAGE_SIZE, 0,
             size - HK_GEN1_RQ_USER_IMAGE_SIZE);
   if (dev->gen1_rq_instances)
      agx_scs_layout_gen1_parameters(scs, (uint8_t *)state.cpu + 0x4000);
   return state.gpu;
}

/* Upload the 512-byte uniform block a Gen1 native ray query reads, for both
 * compute and graphics launches: the generated runtime's uniforms rebased
 * onto this kick's state image, the AS-table and candidate constants, and the
 * caller's launch context (context_words words, at byte 352). Graphics
 * launches also publish the packed SCS layout through a profile pointer.
 */
bool
hk_gen1_upload_rq_uniforms_ex(struct hk_cmd_buffer *cmd, uint32_t *context,
                              unsigned context_words, bool profile,
                              bool candidates,
                              struct agx3_ioto_uniform_range *range)
{
   if (!cmd || !context || !range)
      return false;

   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (!dev)
      return false;

   unsigned min_context_words = 14u;
   if (dev->gen1_rq_instances)
      min_context_words = MAX2(min_context_words, 21u);
   if (profile)
      min_context_words = MAX2(min_context_words, 28u);
   if (context_words < min_context_words ||
       context_words > HK_GEN1_RQ_MAX_CONTEXT_WORDS)
      return false;

   const bool use_candidates = candidates && dev->gen1_rq_candidates;
   const uint64_t packed = hk_gen1_ray_query_scs_layout_for(dev, use_candidates);
   struct agx_scs_layout_gen2 scs;
   if (!agx_scs_layout_gen1_init(packed, &scs)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return false;
   }
   const uint64_t state = hk_gen1_query_state(cmd, &scs);
   if (!state)
      return false;
   if (!dev->gen1_rq_instances && state > UINT64_MAX - HK_GEN1_RQ_TABLE_OFFSET)
      return false;
   for (unsigned i = 0; i < 74; i += 2) {
      uint64_t value;
      memcpy(&value, dev->gen1_rq_uniforms + 4 * i, sizeof(value));
      if (value >= HK_GEN1_RQ_LEGACY_STATE_BASE &&
          value < HK_GEN1_RQ_LEGACY_STATE_END) {
         const uint64_t offset = value - HK_GEN1_RQ_LEGACY_STATE_BASE;
         if (state > UINT64_MAX - offset)
            return false;
      }
   }

   struct agx_ptr u = hk_pool_alloc(cmd, HK_GEN1_RQ_UNIFORM_BYTES, 16);
   if (!u.cpu || !u.gpu || u.gpu > UINT64_MAX - HK_GEN1_RQ_CONTEXT_OFFSET)
      return false;

   uint64_t table = dev->gen1_rq_instances ? hk_gen1_upload_as_table(cmd)
                                           : state + HK_GEN1_RQ_TABLE_OFFSET;
   if (!table)
      return false;

   struct agx_ptr p = {0};
   if (profile) {
      p = hk_pool_alloc(cmd, sizeof(packed), 8);
      if (!p.cpu || !p.gpu)
         return false;
   }

   memset(u.cpu, 0, HK_GEN1_RQ_UNIFORM_BYTES);
   memcpy(u.cpu, dev->gen1_rq_uniforms, HK_GEN1_RQ_UNIFORM_TEMPLATE_BYTES);
   for (unsigned i = 0; i < 74; i += 2) {
      uint64_t value;
      memcpy(&value, (uint8_t *)u.cpu + 4 * i, sizeof(value));
      if (value >= HK_GEN1_RQ_LEGACY_STATE_BASE &&
          value < HK_GEN1_RQ_LEGACY_STATE_END) {
         value = state + (value - HK_GEN1_RQ_LEGACY_STATE_BASE);
         memcpy((uint8_t *)u.cpu + 4 * i, &value, sizeof(value));
      }
   }
   uint64_t ctx = u.gpu + HK_GEN1_RQ_CONTEXT_OFFSET;
   if (dev->gen1_rq_instances) {
      const uint32_t constants[] = {
         0x3f7ffffe, 0x3f800001, 0x6000,    0x8000,     0xfe00001,
         0x1000,     0x100,      0x10002,   0x1ffff,    0x20000,
         0x400000,   0x1f000000, 0x34a00000, 0x40000000, 0xfffeff00,
      };
      memcpy((uint8_t *)u.cpu + 118 * 2, constants, sizeof(constants));
      uint32_t *uw = u.cpu;
      uw[106 / 2] = 88;
      uw[48 / 2] = scs.end[6];
      uw[50 / 2] = scs.end[11];
      uw[52 / 2] = packed;
      uw[54 / 2] = packed >> 32;
      memcpy((uint8_t *)u.cpu + 32 * 2, &table, sizeof(table));
      context[2] = packed;
      context[3] = packed >> 32;
      context[20] = scs.end[5];
   }
   if (use_candidates) {
      const uint32_t constants[] = {
         0x3fffffff, 0x3f7ffffe, 0x3f800001, 0x6000,     0x8000,
         0x10000,    0x60400,    0x3ffd0fe0, 0x914348a1, 0x100,
         0x10002,    0x1ffff,    0x20000,    0xfffff,    0x400000,
         0x1f000001, 0x34a00000, 0xfe000000, 0xfe1ffffe, 0xfffe0000,
         0xfffeff00,
      };
      memcpy((uint8_t *)u.cpu + 110 * 2, constants, sizeof(constants));
      ((uint32_t *)u.cpu)[104 / 2] = 304;
   }
   if (profile) {
      memcpy(p.cpu, &packed, sizeof(packed));
      context[9] = 0;
      memcpy(context + 10, &p.gpu, sizeof(p.gpu));
      context[14] = context[15] = 0;
      context[26] = context[27] = 0;
   }
   memcpy(context + 12, &table, sizeof(table));
   memcpy((uint8_t *)u.cpu + HK_GEN1_RQ_CONTEXT_OFFSET, context,
          (size_t)context_words * sizeof(*context));
   memcpy((uint8_t *)u.cpu + 320, &ctx, sizeof(ctx));
   memcpy((uint8_t *)u.cpu + 328, &table, sizeof(table));
   *range = (struct agx3_ioto_uniform_range){
      .start_halfs = 0,
      .size_halfs = 168,
      .address = u.gpu,
   };
   hk_cmd_buffer_retain_bo(cmd, dev->gen1_rq_code);
   hk_cmd_buffer_retain_bo(cmd, dev->gen1_rq_ift);
   return true;
}

/*
 * The runtime words of an Apple-compiled GEN1 (G15S/G16G/G17P) ray-tracing
 * compute kernel: bytes 0..167 of its pointer table, where Apple's driver
 * puts the ray-query runtime (tests/metal/native/rt_layout.md). The
 * generated runtime's uniform template is Apple's captured table of a 64x1x1
 * kernel. Its words are the native ray query launch context (the context[]
 * of hk_cmd_dispatch.c and hk_gen1_upload_rq_uniforms_ex) at fixed table
 * positions:
 *
 *   24  {ctx[8], ctx[9] = x}         32  {y, z}
 *   40  {volume | xy << 16, divisor} 48  state + 0x40000 (request)
 *   56  {1, 1}                       64  AS table
 *   88  {0, 0x6f}                    96  {end[6], end[11]}
 *   104 packed SCS layout            112 end[5]
 *   144 state + 0x4000 (SCS parameters), zero elsewhere.
 *
 * Patch them for this launch as the native path patches its context. The
 * kick uses the compact SCS layout (88 driver bytes per thread), as native
 * queries without a candidate queue do: the generated callbacks keep the hit
 * words where Apple's intersector code reads them (t at +24, primitive and
 * type at +256, geometry at +260, barycentrics at +512) but put the
 * candidate queue of the candidate layout 128 bytes before where Apple's
 * intersection_query code reads it, so only kernels that fit the compact
 * layout are imported (hk_isim_compute.h). Every patched word is first
 * checked against the captured value it replaces: any other template is
 * refused.
 */
bool
hk_gen1_rq_apple_words(struct hk_cmd_buffer *cmd, const uint16_t local[3],
                       uint64_t words[HK_GEN1_RQ_APPLE_WORDS])
{
   struct hk_device *dev = cmd ? hk_cmd_buffer_device(cmd) : NULL;
   if (!dev || !local || !words || !dev->gen1_native_rq ||
       !dev->gen1_rq_instances || !dev->gen1_rq_compact_state)
      return false;

   uint32_t ctx[28] = {0, 0, 0x60000070, 0x280000, 0, 0, 0, 0, 0, 64, 1, 1,
                       0, 0, 1, 1, 0, 0x6f, 0, 0, 0x2f8000, 0, 0, 0, 0, 0,
                       0x00400040, 0x7fff0005};
#define HK_RQ_PAIR(a, b) ((uint64_t)ctx[a] | (uint64_t)ctx[b] << 32)
   uint64_t t[HK_GEN1_RQ_APPLE_WORDS];
   memcpy(t, dev->gen1_rq_uniforms, sizeof(t));
   if (t[3] != HK_RQ_PAIR(8, 9) || t[4] != HK_RQ_PAIR(10, 11) ||
       t[5] != HK_RQ_PAIR(26, 27) || t[7] != HK_RQ_PAIR(14, 15) ||
       t[11] != HK_RQ_PAIR(16, 17) ||
       t[12] != (UINT64_C(0x316000) | UINT64_C(0x316000) << 32) ||
       t[13] != UINT64_C(0x0028000060000070) || t[14] != ctx[20])
      return false;

   if (!agx_rt_compute_gen1_context_local(ctx, local[0], local[1], local[2]))
      return false;
   const uint64_t packed = hk_gen1_ray_query_scs_layout_for(dev, false);
   struct agx_scs_layout_gen2 scs;
   if (!agx_scs_layout_gen1_init(packed, &scs))
      return false;
   const uint64_t state = hk_gen1_query_state(cmd, &scs);
   const uint64_t table = hk_gen1_upload_as_table(cmd);
   if (!state || !table)
      return false;
   for (unsigned i = 0; i < HK_GEN1_RQ_APPLE_WORDS; ++i) {
      if (t[i] >= HK_GEN1_RQ_LEGACY_STATE_BASE &&
          t[i] < HK_GEN1_RQ_LEGACY_STATE_END)
         t[i] = state + (t[i] - HK_GEN1_RQ_LEGACY_STATE_BASE);
   }
   if (t[6] != state + 0x40000 || t[18] != state + 0x4000)
      return false;
   t[3] = HK_RQ_PAIR(8, 9);
   t[4] = HK_RQ_PAIR(10, 11);
   t[5] = HK_RQ_PAIR(26, 27);
   t[8] = table;
   t[12] = (uint64_t)scs.end[6] | (uint64_t)scs.end[11] << 32;
   t[13] = packed;
   t[14] = scs.end[5];
#undef HK_RQ_PAIR
   static const uint8_t zero[] = {0, 1, 2, 9, 10, 15, 16, 17, 19, 20};
   for (unsigned i = 0; i < ARRAY_SIZE(zero); ++i) {
      if (t[zero[i]])
         return false;
   }
   memcpy(words, t, sizeof(t));
   hk_cmd_buffer_retain_bo(cmd, dev->gen1_rq_code);
   hk_cmd_buffer_retain_bo(cmd, dev->gen1_rq_ift);
   return true;
}

bool
hk_gen1_upload_rq_uniforms(struct hk_cmd_buffer *cmd, uint32_t *context,
                           unsigned context_words, bool profile,
                           struct agx3_ioto_uniform_range *range)
{
   struct hk_device *dev = cmd ? hk_cmd_buffer_device(cmd) : NULL;
   return hk_gen1_upload_rq_uniforms_ex(cmd, context, context_words, profile,
                                        dev && dev->gen1_rq_candidates, range);
}

bool
hk_gen1_upload_fragment_query_state(struct hk_cmd_buffer *cmd, bool vertex_stage,
                                    struct agx3_ioto_uniform_range *range)
{
   if (!cmd || !range)
      return false;

   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (!dev)
      return false;

   if (!dev->gen1_native_rq || !dev->gen1_native_fragment_rq ||
       (vertex_stage && !dev->gen1_native_graphics_rq) ||
       cmd->state.gfx.render.tilebuffer.nr_samples > 1) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return false;
   }
   if (!cmd->current_cs.gfx)
      return false;

   uint32_t context[30] = {[17] = 0x6f};
   if (!hk_gen1_upload_rq_uniforms(cmd, context, ARRAY_SIZE(context), true,
                                   range))
      return false;
   if (vertex_stage)
      cmd->current_cs.gfx->gen1_native_vertex_rq = true;
   else
      cmd->current_cs.gfx->gen1_native_fragment_rq = true;
   return true;
}
