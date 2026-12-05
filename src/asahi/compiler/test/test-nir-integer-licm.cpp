/* SPDX-License-Identifier: MIT */

#include <gtest/gtest.h>
#include "compiler/nir/nir_builder.h"
extern "C" {
#include "agx_compiler.h"
#include "agx_nir.h"
}

TEST(NirIntegerLICM, GuardsMemoryAndBranchLocalWork)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options, "licm");
   nir_def *x = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *take = nir_ine_imm(&b, x, 0);
   nir_loop *loop = nir_push_loop(&b);
   nir_push_if(&b, take);
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_def *limit = nir_load_preamble(&b, 1, 32, .base = 4);
   nir_def *offset = nir_umin(&b, x, limit);
   nir_def *load = nir_load_global(&b, 1, 32, ptr, .access = ACCESS_VOLATILE,
                                   .align_mul = 4);
   nir_block *body = nir_def_instr(load)->block;
   nir_push_if(&b, nir_ine_imm(&b, load, 0));
   nir_def *product = nir_imul(&b, offset, limit);
   nir_intrinsic_instr *store = nir_store_global(&b, product, ptr, .align_mul = 4);
   nir_block *branch = store->instr.block;
   nir_pop_if(&b, NULL);
   nir_pop_loop(&b, loop);

   EXPECT_TRUE(agx_nir_opt_licm_agx2_integer(b.shader, 256));
   nir_block *pre = nir_loop_predecessor_block(loop);
   EXPECT_EQ(nir_def_instr(limit)->block, pre);
   EXPECT_EQ(nir_def_instr(offset)->block, pre);
   EXPECT_EQ(nir_def_instr(load)->block, body);
   EXPECT_EQ(nir_def_instr(product)->block, branch);
   EXPECT_EQ(store->instr.block, branch);
   nir_validate_shader(b.shader, "AGX integer LICM");
   ralloc_free(b.shader);
}

TEST(NirIntegerLICM, RespectsRegisterBudget)
{
   for (unsigned budget : {8u, 128u}) {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options, "licm");
      nir_def *x = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *take = nir_ine_imm(&b, x, 0);
      nir_loop *loop = nir_push_loop(&b);
      nir_push_if(&b, take);
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      /* Sequential stores reuse registers until their operands are hoisted
       * and become live together in the preheader. */
      nir_def *values[12];
      for (unsigned i = 0; i < ARRAY_SIZE(values); ++i) {
         values[i] = nir_iadd_imm(&b, x, i + 1);
         nir_store_global(&b, values[i], ptr, .access = ACCESS_VOLATILE,
                          .align_mul = 4);
      }
      nir_block *body = nir_def_instr(values[0])->block;
      nir_pop_loop(&b, loop);

      bool fits = budget == 128;
      EXPECT_EQ(agx_nir_opt_licm_agx2_integer(b.shader, budget), fits);
      for (nir_def *value : values)
         EXPECT_EQ(nir_def_instr(value)->block,
                   fits ? nir_loop_predecessor_block(loop) : body);
      nir_validate_shader(b.shader, "AGX integer LICM pressure");
      ralloc_free(b.shader);
   }
}

TEST(NirIntegerLICM, HoistsWorkgroupIntrinsicsAndBitAddressOps)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options, "licm-ops");
   nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *cond = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 8), 0);
   nir_loop *loop = nir_push_loop(&b);
   nir_push_if(&b, cond);
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_def *lid = nir_load_local_invocation_index(&b);
   nir_def *sg = nir_load_subgroup_invocation(&b);
   nir_def *wg = nir_channel(&b, nir_load_workgroup_id(&b), 0);
   nir_def *bits = nir_ubitfield_extract_imm(&b, lid, 2, 4);
   nir_def *shifted = nir_ior(&b, nir_ishl_imm(&b, bits, 4),
                              nir_iand_imm(&b, sg, 15));
   nir_def *addr =
      nir_imadshl_agx(&b, wg, nir_imm_int(&b, 64), shifted, nir_imm_int(&b, 2));
   nir_store_global(&b, addr, ptr, .access = ACCESS_VOLATILE, .align_mul = 4);
   nir_pop_loop(&b, loop);

   EXPECT_TRUE(agx_nir_opt_licm_agx2_integer(b.shader, 256));
   nir_block *pre = nir_loop_predecessor_block(loop);
   EXPECT_EQ(nir_def_instr(lid)->block, pre);
   EXPECT_EQ(nir_def_instr(sg)->block, pre);
   EXPECT_EQ(nir_def_instr(wg)->block, pre);
   EXPECT_EQ(nir_def_instr(bits)->block, pre);
   EXPECT_EQ(nir_def_instr(shifted)->block, pre);
   EXPECT_EQ(nir_def_instr(addr)->block, pre);
   nir_validate_shader(b.shader, "AGX integer LICM bit/address ops");
   ralloc_free(b.shader);
}

static unsigned
count_loops(nir_shader *shader)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, shader) {
      nir_foreach_block(block, impl) {
         nir_cf_node *parent = block->cf_node.parent;
         if (parent->type == nir_cf_node_loop &&
             nir_loop_first_block(nir_cf_node_as_loop(parent)) == block)
            n++;
      }
   }
   return n;
}

static bool
is_memory_load(const nir_instr *instr, unsigned *words_out)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;
   const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   switch (intr->intrinsic) {
   case nir_intrinsic_load_global:
   case nir_intrinsic_load_global_constant:
   case nir_intrinsic_load_agx:
   case nir_intrinsic_load_constant_agx:
      *words_out = intr->num_components;
      return true;
   default:
      return false;
   }
}

static bool
block_in_loop(const nir_block *block)
{
   for (const nir_cf_node *node = block->cf_node.parent; node;
        node = node->parent) {
      if (node->type == nir_cf_node_loop)
         return true;
   }
   return false;
}

static void
count_load_words(nir_shader *shader, unsigned *in_loops, unsigned *outside_loops)
{
   *in_loops = 0;
   *outside_loops = 0;
   nir_foreach_function_impl(impl, shader) {
      nir_foreach_block(block, impl) {
         const bool in_loop = block_in_loop(block);
         nir_foreach_instr(instr, block) {
            unsigned words = 0;
            if (!is_memory_load(instr, &words))
               continue;
            if (in_loop)
               *in_loops += words;
            else
               *outside_loops += words;
         }
      }
   }
}

static nir_shader *
build_runtime_counted_loop(bool ray_queries, nir_loop_control control)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "agx2-runtime-unroll");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.ray_queries = ray_queries;

   nir_def *src = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *dst = nir_load_preamble(&b, 1, 64, .base = 4);
   nir_def *n =
      nir_umin_imm(&b, nir_load_preamble(&b, 1, 32, .base = 8), 1024);
   nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_variable *sum =
      nir_local_variable_create(b.impl, glsl_uint_type(), "sum");
   nir_variable *idx =
      nir_local_variable_create(b.impl, glsl_uint_type(), "idx");
   nir_store_var(&b, sum, nir_imm_int(&b, 0), 1);
   nir_store_var(&b, idx, nir_imm_int(&b, 0), 1);

   nir_loop *loop = nir_push_loop(&b);
   loop->control = control;
   nir_def *i = nir_load_var(&b, idx);
   nir_push_if(&b, nir_uge(&b, i, n));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_def *off = nir_ishl_imm(&b, nir_iadd(&b, tid, i), 2);
   nir_def *val = nir_load_global(&b, 1, 32, nir_iadd(&b, src, nir_u2u64(&b, off)),
                                  .access = ACCESS_NON_WRITEABLE,
                                  .align_mul = 4);
   nir_store_var(&b, sum, nir_iadd(&b, nir_load_var(&b, sum), val), 1);
   nir_store_var(&b, idx, nir_iadd_imm(&b, i, 1), 1);
   nir_pop_loop(&b, loop);

   nir_def *out_addr =
      nir_iadd(&b, dst, nir_u2u64(&b, nir_ishl_imm(&b, tid, 2)));
   nir_store_global(&b, nir_load_var(&b, sum), out_addr, .align_mul = 4);
   nir_lower_vars_to_ssa(b.shader);
   return b.shader;
}

TEST(AGX2PureNirOpts, Unrolls64IterAndRuntimeCountedLoops)
{
   for (bool soft_fault : {false, true}) {
      SCOPED_TRACE(soft_fault);

      /* 64-iteration constant loop: should fully unroll on AGX2. */
      {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "agx2-unroll64");
         b.shader->info.workgroup_size[0] = 32;
         b.shader->info.workgroup_size[1] = 1;
         b.shader->info.workgroup_size[2] = 1;

         nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
         nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
         nir_variable *acc =
            nir_local_variable_create(b.impl, glsl_float_type(), "acc");
         nir_variable *idx =
            nir_local_variable_create(b.impl, glsl_uint_type(), "idx");
         nir_store_var(&b, acc, nir_u2f32(&b, tid), 1);
         nir_store_var(&b, idx, nir_imm_int(&b, 0), 1);

         nir_loop *loop = nir_push_loop(&b);
         nir_def *i = nir_load_var(&b, idx);
         nir_push_if(&b, nir_uge_imm(&b, i, 64));
         nir_jump(&b, nir_jump_break);
         nir_pop_if(&b, NULL);

         nir_def *v = nir_load_var(&b, acc);
         v = nir_ffma(&b, v, nir_imm_float(&b, 1.0001f), nir_imm_float(&b, 0.5f));
         nir_store_var(&b, acc, v, 1);
         nir_store_var(&b, idx, nir_iadd_imm(&b, i, 1), 1);
         nir_pop_loop(&b, loop);

         nir_def *out_addr =
            nir_iadd(&b, ptr, nir_u2u64(&b, nir_ishl_imm(&b, tid, 2)));
         nir_store_global(&b, nir_load_var(&b, acc), out_addr, .align_mul = 4);
         nir_lower_vars_to_ssa(b.shader);

         agx_shader_key key = {};
         key.dev.chip = soft_fault ? AGX_CHIP_G13G : AGX_CHIP_G14G;
         key.dev.encoding = AGX_ISA_ENCODING_AGX2;
         key.dev.soft_fault = soft_fault;
         key.no_preamble = true;

         agx_preprocess_nir_for_encoding(b.shader, AGX_ISA_ENCODING_AGX2);

         agx_shader_part part = {};
         nir_shader *post_opt = NULL;
         ASSERT_TRUE(agx_compile_shader_nir_capture_ex(b.shader, &key, &part,
                                                       NULL, &post_opt));
         ASSERT_NE(post_opt, nullptr);
         EXPECT_GT(part.info.main_size, 0u);
         EXPECT_EQ(count_loops(post_opt), 0u);
         ralloc_free(post_opt);
         free(part.binary);
         ralloc_free(b.shader);
      }

      /* Runtime-bounded counted loop: should unroll into main + tail loops,
       * while staying a single loop when AGX2 compute opts or runtime
       * unrolling are disabled. */
      {
         nir_shader *s =
            build_runtime_counted_loop(false, nir_loop_control_none);
         ASSERT_EQ(count_loops(s), 1u);

         agx_shader_key key = {};
         key.dev.chip = soft_fault ? AGX_CHIP_G13G : AGX_CHIP_G14G;
         key.dev.encoding = AGX_ISA_ENCODING_AGX2;
         key.dev.soft_fault = soft_fault;
         key.no_preamble = true;

         agx_preprocess_nir_for_encoding(s, AGX_ISA_ENCODING_AGX2);

         agx_shader_part part = {};
         nir_shader *post_opt = NULL;
         ASSERT_TRUE(
            agx_compile_shader_nir_capture_ex(s, &key, &part, NULL, &post_opt));
         ASSERT_NE(post_opt, nullptr);
         EXPECT_GT(part.info.main_size, 0u);
         const unsigned loops = count_loops(post_opt);
         unsigned in_loops = 0, outside_loops = 0;
         count_load_words(post_opt, &in_loops, &outside_loops);
         EXPECT_GE(loops, 1u);
         EXPECT_LE(loops, 2u);
         /* Runtime unrolling splits the counted loop into an unrolled main
          * loop (multiple words loaded per iteration) plus either a tail loop
          * or a straight-line remainder tail outside the loop. */
         EXPECT_GE(in_loops, 4u);
         EXPECT_TRUE(loops == 2u || outside_loops >= 1u)
            << "loops=" << loops << " in_loops=" << in_loops
            << " outside_loops=" << outside_loops;

         ralloc_free(post_opt);
         free(part.binary);
         ralloc_free(s);
      }

      /* Controls: stay a single un-unrolled loop when runtime unrolling is
       * disabled (either via loop control or via the ray_queries AGX2 gate). */
      struct {
         bool ray_queries;
         nir_loop_control control;
      } controls[] = {
         {false, nir_loop_control_dont_unroll},
         {true, nir_loop_control_none},
      };
      for (const auto &ctrl : controls) {
         nir_shader *s =
            build_runtime_counted_loop(ctrl.ray_queries, ctrl.control);
         ASSERT_EQ(count_loops(s), 1u);

         agx_shader_key key = {};
         key.dev.chip = soft_fault ? AGX_CHIP_G13G : AGX_CHIP_G14G;
         key.dev.encoding = AGX_ISA_ENCODING_AGX2;
         key.dev.soft_fault = soft_fault;
         key.no_preamble = true;

         agx_preprocess_nir_for_encoding(s, AGX_ISA_ENCODING_AGX2);

         agx_shader_part part = {};
         nir_shader *post_opt = NULL;
         ASSERT_TRUE(
            agx_compile_shader_nir_capture_ex(s, &key, &part, NULL, &post_opt));
         ASSERT_NE(post_opt, nullptr);
         EXPECT_GT(part.info.main_size, 0u);
         unsigned in_loops = 0, outside_loops = 0;
         count_load_words(post_opt, &in_loops, &outside_loops);
         EXPECT_EQ(count_loops(post_opt), 1u);
         EXPECT_EQ(in_loops, 1u);
         EXPECT_EQ(outside_loops, 0u);

         ralloc_free(post_opt);
         free(part.binary);
         ralloc_free(s);
      }
   }
}
