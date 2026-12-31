/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <stdlib.h>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>
#include "agx_test.h"
extern "C" {
#include "compiler/nir/nir_builder.h"
#include "agx_compile.h"
#include "agx_nir.h"
}

#include <gtest/gtest.h>

/* The occupancy ladders keep a trial only if it needs fewer registers than the
 * program they have. Register allocation settles that, so a trial that fails
 * it must not reach the binary packer, which is the most expensive step of a
 * trial. */

/* Every value in live is loaded up front and read both inside and after the
 * loop, so no schedule can take the program below that many registers. The
 * loop also reads nr_consts distinct constants, for promotion to uniforms. */
static nir_shader *
build_shader(mesa_shader_stage stage, unsigned nr_live, unsigned nr_consts = 0)
{
   nir_builder b = nir_builder_init_simple_shader(stage, &agx_nir_options,
                                                  "trial_pack_gate");
   nir_def *base = agx_test_load_preamble(&b, 1, 64, 0);
   nir_def *count = agx_test_load_preamble(&b, 1, 32, 4);
   nir_def *index = nir_imm_int(&b, 0);
   if (stage == MESA_SHADER_COMPUTE) {
      b.shader->info.workgroup_size[0] = 64;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      index = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   }

   std::vector<nir_def *> live;
   for (unsigned i = 0; i < nr_live; ++i) {
      nir_def *off = nir_imul_imm(&b, nir_iadd_imm(&b, index, i * 17), 4);
      nir_def *load =
         nir_load_global(&b, 1, 32, nir_iadd(&b, base, nir_u2u64(&b, off)));
      nir_intrinsic_set_align(nir_def_as_intrinsic(load), 4, 0);
      live.push_back(load);
   }

   nir_variable *acc_var =
      nir_local_variable_create(b.impl, glsl_float_type(), "acc");
   nir_variable *iter_var =
      nir_local_variable_create(b.impl, glsl_uint_type(), "i");
   nir_store_var(&b, acc_var, nir_imm_float(&b, 0.0f), 1);
   nir_store_var(&b, iter_var, nir_imm_int(&b, 0), 1);

   nir_push_loop(&b);
   {
      nir_def *i = nir_load_var(&b, iter_var);
      nir_break_if(&b, nir_uge(&b, i, count));
      nir_def *acc = nir_load_var(&b, acc_var);
      nir_def *off = nir_imul_imm(&b, nir_iadd(&b, index, i), 16);
      nir_def *vec =
         nir_load_global(&b, 4, 32, nir_iadd(&b, base, nir_u2u64(&b, off)));
      nir_intrinsic_set_align(nir_def_as_intrinsic(vec), 16, 0);
      nir_intrinsic_set_access(nir_def_as_intrinsic(vec), ACCESS_NON_WRITEABLE);
      for (unsigned k = 0; k < live.size(); ++k)
         acc = nir_ffma(&b, acc, nir_channel(&b, vec, k % 4), live[k]);
      for (unsigned k = 0; k < nr_consts; ++k) {
         acc = nir_ffma(&b, acc, nir_imm_float(&b, 1.1f + 0.37f * k),
                        live[k % live.size()]);
      }
      nir_store_var(&b, acc_var, acc, 1);
      nir_store_var(&b, iter_var, nir_iadd_imm(&b, i, 1), 1);
   }
   nir_pop_loop(&b, NULL);

   nir_def *res = nir_load_var(&b, acc_var);
   for (unsigned k = 0; k < live.size(); ++k)
      res = nir_ffma(&b, res, live[(k + 1) % live.size()], live[k]);

   if (stage == MESA_SHADER_FRAGMENT) {
      nir_def *v = nir_f2f16(&b, res);
      agx_test_store_local_pixel_agx(
         &b, nir_vec4(&b, v, v, v, v), nir_imm_intN_t(&b, 0xff, 16),
         nir_undef(&b, 2, 16), 0, 0xf, PIPE_FORMAT_R16_FLOAT);
      b.shader->info.outputs_written |= BITFIELD64_BIT(FRAG_RESULT_DATA0);
   } else {
      nir_def *dst =
         nir_iadd(&b, base, nir_u2u64(&b, nir_imul_imm(&b, index, 4)));
      nir_intrinsic_set_align(nir_store_global(&b, res, dst), 4, 0);
   }

   agx_preprocess_nir(b.shader);
   return b.shader;
}

/* Compile and count the programs packed on the way, through the line that
 * AGX_MESA_DEBUG=binaries prints for each. */
static unsigned
count_packed(nir_shader *nir, agx_shader_key key,
             agx_shader_info *info = NULL)
{
   setenv("AGX_MESA_DEBUG", "binaries,internal", 1);
   testing::internal::CaptureStderr();
   agx_shader_part part = {};
   const bool ok = agx_compile_shader_nir(nir, &key, &part);
   fflush(stderr);
   const std::string log = testing::internal::GetCapturedStderr();
   if (info)
      *info = part.info;
   free(part.binary);
   ralloc_free(nir);

   unsigned packed = 0;
   for (size_t at = 0; (at = log.find("AGX3 binary:", at)) != std::string::npos;
        ++at)
      packed++;
   return ok ? packed : 0;
}

static unsigned
count_packed(mesa_shader_stage stage, unsigned nr_live,
             enum agx_isa_encoding encoding, enum agx_chip chip)
{
   agx_shader_key key = {};
   key.dev.encoding = encoding;
   key.dev.chip = chip;
   key.no_preamble = true;
   key.reserved_preamble = 16;
   if (stage == MESA_SHADER_FRAGMENT) {
      key.fs.nr_samples = 1;
      BITSET_SET(key.g17p_tile_partitions, 0);
   }

   return count_packed(build_shader(stage, nr_live), key);
}

/* The debug flags are read once per process, so count in a fresh one and hand
 * the result back as its exit code. Zero means that the shader did not compile
 * or that the debug line changed. */
#define EXPECT_PACKED_AT_MOST(stage, live, encoding, chip, most)               \
   EXPECT_EXIT(                                                                \
      _exit(count_packed(stage, live, encoding, chip)),                        \
      [](int status) {                                                         \
         return WIFEXITED(status) && WEXITSTATUS(status) >= 1 &&               \
                WEXITSTATUS(status) <= (most);                                 \
      },                                                                       \
      "")

TEST(TrialPackGateDeathTest, DiscardedTrialsAreNotPacked)
{
   GTEST_FLAG_SET(death_test_style, "threadsafe");

   /* No trial can reach a higher tier. Without the gate on every ladder, about
    * ten of them get packed. One or two are expected with it, and the bound
    * leaves room for a few trials that are kept for other reasons. */
   EXPECT_PACKED_AT_MOST(MESA_SHADER_FRAGMENT, 66, AGX_ISA_ENCODING_AGX3B,
                         AGX_CHIP_G17P, 4);
   EXPECT_PACKED_AT_MOST(MESA_SHADER_FRAGMENT, 66, AGX_ISA_ENCODING_AGX3C,
                         AGX_CHIP_G17S, 4);
}

/* Exit code: 0 if both preamble caps pack the same number of programs. */
static int
compare_preamble_caps(void)
{
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   key.dev.chip = AGX_CHIP_G17S;
   key.reserved_preamble = 16;
   key.promote_constants = true;
   key.has_scratch = true;

   agx_shader_info info = {};
   const unsigned both =
      count_packed(build_shader(MESA_SHADER_COMPUTE, 140, 230), key, &info);

   /* An explicit cap of 480 halves leaves nothing to compare against. */
   key.max_preamble_uniforms = 480;
   const unsigned one =
      count_packed(build_shader(MESA_SHADER_COMPUTE, 140, 230), key);

   /* The shader must spill, and its constants must fill the uniform file */
   if (!one || info.ra_spill_ops == 0 || info.push_count <= 448)
      return 1;

   return both == one ? 0 : 2;
}

TEST(TrialPackGateDeathTest, UnreachedPreambleCapIsNotCompiledTwice)
{
   GTEST_FLAG_SET(death_test_style, "threadsafe");

   /* AGX3C compares a spilling program with a full uniform file against one
    * whose preamble is capped at 480 halves. Here promoted constants fill the
    * file and the preamble is far below the cap, so both are the same. */
   EXPECT_EXIT(_exit(compare_preamble_caps()), testing::ExitedWithCode(0), "");
}

/* Only the last twelve loads are independent of the loop. They feed
 * the post-loop dot product, which can be reduced to one live-through scalar
 * unless the multiply-adds are exact. */
static nir_shader *
build_loop_hoist(unsigned live, bool exact)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "loop-hoist");
   b.shader->info.io_lowered = true;
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *end = nir_load_preamble(&b, 1, 32, .base = 4);
   nir_def *zero = nir_imm_int(&b, 0);
   std::vector<nir_def *> values(live + 12);
   for (unsigned i = 0; i < values.size(); ++i) {
      values[i] = nir_load_agx(&b, 1, 32, base, nir_imm_int(&b, i * 4),
                               .access = ACCESS_VOLATILE, .base = 2,
                               .format = PIPE_FORMAT_R32_UINT);
   }

   nir_loop *loop = nir_push_loop(&b);
   nir_phi_instr *acc = nir_phi_instr_create(b.shader);
   nir_def_init(&acc->instr, &acc->def, 1, 32);
   nir_phi_instr_add_src(acc, nir_loop_predecessor_block(loop), zero);
   nir_def *sum = &acc->def;
   for (unsigned i = 0; i < live; ++i)
      sum = nir_ffma(&b, sum, values[i], values[(i + 1) % live]);
   nir_break_if(&b, nir_uge(&b, sum, end));
   nir_phi_instr_add_src(acc, nir_loop_last_block(loop), sum);
   nir_instr_insert(nir_before_block(nir_loop_first_block(loop)), &acc->instr);
   nir_pop_loop(&b, loop);

   for (unsigned i = live; i < values.size(); i += 2) {
      sum = nir_ffma(&b, values[i], values[i + 1], sum);
      if (exact)
         nir_def_as_alu(sum)->fp_math_ctrl = nir_fp_exact;
   }
   nir_store_agx(&b, sum, base, zero, .base = 2, .format = PIPE_FORMAT_R32_UINT);
   nir_validate_shader(b.shader, "loop-hoist");
   return b.shader;
}

static int
check_loop_hoist(unsigned live, bool spills)
{
   agx_shader_key key = {};
   agx_device_key_set_target(&key.dev, AGX_CHIP_G17P);
   key.reserved_preamble = 8;
   key.no_preamble = true;
   key.has_scratch = true;
   key.max_scratch_B = 16384;

   agx_shader_info orig = {}, hoisted = {};
   unsigned plain = count_packed(build_loop_hoist(live, true), key, &orig);
   unsigned packs = count_packed(build_loop_hoist(live, false), key, &hoisted);
   if (!plain || !packs)
      return 1;

   if (spills) {
      if (!hoisted.ra_spill_ops || hoisted.ra_spill_ops >= orig.ra_spill_ops ||
          hoisted.scratch_size >= orig.scratch_size)
         return 2;
   } else if (hoisted.ra_spill_ops || hoisted.scratch_size ||
              hoisted.stats.threads <= orig.stats.threads) {
      return 3;
   }

   /* A spilling hoist gets one extra allocation to compare the original.
    * A clean one skips that comparison entirely. */
   return packs <= plain + (spills ? 1 : 0) ? 0 : 4;
}

TEST(TrialPackGateDeathTest, LoopHoistSharesSpillRetries)
{
   GTEST_FLAG_SET(death_test_style, "threadsafe");
   EXPECT_EXIT(_exit(check_loop_hoist(105, true)),
               testing::ExitedWithCode(0), "");
}

TEST(TrialPackGateDeathTest, CleanLoopHoistLiftsOccupancy)
{
   GTEST_FLAG_SET(death_test_style, "threadsafe");
   EXPECT_EXIT(_exit(check_loop_hoist(39, false)),
               testing::ExitedWithCode(0), "");
}

/* Keep 15 dependent samples live across a dynamic loop. Moving their
 * reduction before the loop saves registers, but issuing all the samples
 * early makes that form spill more (28 stores vs 25). Without load hoisting
 * the reduction fits and a remat retry lifts it from 640 to 704 threads. */
TEST(TrialPackGate, LoopHoistSurvivesLoadPressure)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "loop-textures");
   b.shader->info.io_lowered = true;
   nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *x = nir_load_preamble(&b, 4, 32, .base = 4);
   nir_def *y = nir_load_agx(&b, 4, 32, base, nir_imm_int(&b, 4), .base = 2,
                             .format = PIPE_FORMAT_R32_UINT);

   auto sample = [&](nir_def *xy) {
      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 2);
      tex->op = nir_texop_txl;
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex->dest_type = nir_type_float32;
      tex->coord_components = 2;
      tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_backend1, xy);
      tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod,
                                        nir_imm_floatN_t(&b, 0.0f, 16));
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(&b, &tex->instr);
      return &tex->def;
   };

   const unsigned yxwz[] = {1, 0, 3, 2};
   nir_def *samples[15];
   for (unsigned i = 0; i < ARRAY_SIZE(samples); ++i) {
      samples[i] = sample(nir_fmul_imm(&b, nir_channels(&b, y, 3), i + 1));
      nir_def *v = nir_swizzle(&b, samples[i], yxwz, 4);
      y = nir_ffract(&b, nir_fadd(&b, nir_fmul_imm(&b, y, 0.707f), v));
   }

   nir_def *limit = nir_f2i32(&b, nir_fmul_imm(&b, nir_channel(&b, y, 0), 18));
   limit = nir_iadd_imm(&b, limit, 2);
   nir_variable *idx = nir_local_variable_create(b.impl, glsl_int_type(), "i");
   nir_variable *accum =
      nir_local_variable_create(b.impl, glsl_vec4_type(), "acc");
   nir_store_var(&b, idx, zero, 1);
   nir_store_var(&b, accum, x, 0xf);
   nir_loop *loop = nir_push_loop(&b);
   loop->control = nir_loop_control_dont_unroll;
   nir_def *i = nir_load_var(&b, idx);
   nir_def *acc = nir_load_var(&b, accum);
   nir_break_if(&b, nir_ige(&b, i, limit));
   const unsigned zx[] = {2, 0};
   nir_def *uv = nir_fadd(&b, nir_swizzle(&b, acc, zx, 2),
                          nir_fmul_imm(&b, nir_channels(&b, y, 6), 0.21f));
   nir_def *next = nir_ffract(&b, nir_fadd(&b, acc, sample(uv)));
   nir_store_var(&b, accum, next, 0xf);
   nir_store_var(&b, idx, nir_iadd_imm(&b, i, 1), 1);
   nir_pop_loop(&b, loop);

   nir_def *sum = nir_imm_vec4(&b, 0, 0, 0, 0);
   nir_def *delta = nir_fmul_imm(&b, nir_channels(&b, x, 12), 0.1f);
   for (nir_def *v : samples) {
      nir_def *coords = nir_fadd(&b, nir_channels(&b, v, 3), delta);
      sum = nir_ffma(&b, v, sample(coords), sum);
   }
   nir_store_agx(&b, nir_fadd(&b, sum, acc), base, zero, .base = 2,
                 .format = PIPE_FORMAT_R32_UINT);
   nir_lower_vars_to_ssa(b.shader);
   nir_validate_shader(b.shader, "loop-textures");

   agx_shader_key key = {};
   agx_device_key_set_target(&key.dev, AGX_CHIP_G16S);
   key.reserved_preamble = 12;
   key.fs.nr_samples = 1;
   key.no_preamble = true;
   key.has_scratch = true;
   key.max_scratch_B = 16384;

   agx_shader_part part = {};
   bool ok = agx_compile_shader_nir(b.shader, &key, &part);
   ralloc_free(b.shader);
   free(part.binary);
   ASSERT_TRUE(ok);
   EXPECT_EQ(part.info.stats.texture_operations, 31u);
   EXPECT_EQ(part.info.ra_spill_ops, 0u);
   EXPECT_EQ(part.info.scratch_size, 0u);
   EXPECT_GE(part.info.stats.threads, 704u);
   EXPECT_LE(part.info.stats.instrs, 383u);
}
