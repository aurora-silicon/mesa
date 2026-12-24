/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <gtest/gtest.h>
#include <string.h>
#include <array>
#include <vector>
#include "agx_test.h"
extern "C" {
#include "agx3_compose/agx3_decode.h"
#include "agx3_transcode.h"
#include "agx_compile.h"
#include "agx_debug.h"
#include "aurora/isa/disasm.h"
#include "util/u_dynarray.h"
}

/* A program for G18G. A pass that holds there has to fire for this key, and
 * its result has to survive encode(): the packer's agx3c code is rewritten as
 * agx3d, which refuses every form without a known G18G encoding. */
struct G18GProgram {
   void *mem = ralloc_context(NULL);
   agx_shader_key key = {};
   agx_shader_info out = {};
   agx_builder *b = agx_test_builder(mem);
   agx_context *ctx = b->shader;

   explicit G18GProgram(mesa_shader_stage stage, const uint8_t *module = NULL)
   {
      agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
      key.secondary = stage == MESA_SHADER_FRAGMENT;
      ctx->key = &key;
      ctx->out = &out;
      ctx->stage = stage;
      ctx->nir = nir_shader_create(mem, stage, &agx_nir_options);
      if (stage == MESA_SHADER_COMPUTE) {
         ctx->nir->info.workgroup_size[0] = 32;
         ctx->nir->info.workgroup_size[1] = 1;
         ctx->nir->info.workgroup_size[2] = 1;
      }
      if (module)
         memcpy(ctx->nir->info.source_blake3, module, 32);
   }

   ~G18GProgram() { ralloc_free(mem); }

   void allocate()
   {
      agx_validate(ctx, "g18g program");
      agx_ra(ctx);
      ASSERT_FALSE(ctx->ra_failed);
      agx_validate(ctx, "g18g allocation");
      agx_lower_pseudo(ctx);
   }

   void encode()
   {
      agx_opt_register_cache(ctx);
      struct util_dynarray bin = UTIL_DYNARRAY_INIT;
      const bool packed = agx3_pack_binary(ctx, &bin);
      EXPECT_TRUE(packed) << agx3_last_pack_refusal();
      const char *why = NULL;
      unsigned at = 0;
      if (packed) {
         EXPECT_TRUE(agx3_transcode_agx3d_tile_reads(
            &bin, 0, NULL, 0, ctx->stage == MESA_SHADER_FRAGMENT, false, &why,
            &at))
            << (why ? why : "?") << " at byte " << at;
      }
      util_dynarray_fini(&bin);
   }
};

/* The main program that a whole G18G compile emits, decoded with the agx3d
 * table. Takes ownership of the shader. The caller frees *optimized, the NIR
 * that instructions are selected from. */
struct G18GBinary {
   bool ok;
   agx_shader_info info = {};
   std::vector<std::vector<uint8_t>> instrs;

   explicit G18GBinary(nir_shader *nir, nir_shader **optimized = NULL)
   {
      agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
      /* As the drivers compile for this GPU. */
      key.no_preamble = true;
      key.has_scratch = true;
      if (nir->info.stage == MESA_SHADER_COMPUTE)
         nir->info.workgroup_size[0] = nir->info.workgroup_size[1] = 8;
      agx_preprocess_nir_g18g(nir);

      agx_shader_part part = {};
      ok = agx_compile_shader_nir_capture_ex(nir, &key, &part, NULL, optimized);
      EXPECT_TRUE(ok) << agx_last_compile_refusal();
      ralloc_free(nir);
      if (!ok)
         return;

      info = part.info;
      const uint8_t *code = (const uint8_t *)part.binary + info.main_offset;
      const unsigned size = info.main_size;
      for (unsigned at = 0; at < size;) {
         const int len = agx3d_instr_length(code + at, size - at, NULL);
         if (len <= 0) {
            ADD_FAILURE() << "no agx3d instruction at byte " << at;
            break;
         }
         instrs.emplace_back(code + at, code + at + len);
         at += len;
      }
      free(part.binary);
   }

   /* The field vectors of every instruction with this mnemonic. */
   std::vector<std::array<uint64_t, AGX3_MAX_FIELDS>>
   find(enum agx3_mnemonic mnemonic) const
   {
      std::vector<std::array<uint64_t, AGX3_MAX_FIELDS>> out;
      for (const auto &I : instrs) {
         std::array<uint64_t, AGX3_MAX_FIELDS> f = {};
         if (agx3_decode(&agx3d_table, I.data(), I.size(), mnemonic,
                         f.data()) >= 0)
            out.push_back(f);
      }
      return out;
   }
};
