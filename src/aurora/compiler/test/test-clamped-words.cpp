/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <array>
#include <vector>

#include <gtest/gtest.h>

#include "compiler/nir/nir_builder.h"
#include "nir_constant_expressions.h"

extern "C" {
#include "agx_compile.h"
#include "agx_nir.h"
}

namespace {

constexpr uint64_t BASE = 0x7ffff0000ull;
constexpr uint32_t CLAMP = 0x7fffffc0;

enum shape { SHAPE_INNER, SHAPE_OUTER, SHAPE_CONST_LIMIT, SHAPE_UNALIGNED };

struct word {
   uint32_t c, k;
};

struct inputs {
   uint32_t x, shift, size;
};

/* The descriptor and shift come from constant memory, and so are uniform. */
constexpr uint64_t DESC = 0x100, SHIFT = 0x200;

nir_builder
build(const std::vector<word> &words, enum shape shape, bool constant = false,
      bool uniform_shift = true, bool store_between = false)
{
   const gl_access_qualifier access =
      store_between
         ? (gl_access_qualifier)0
         : (gl_access_qualifier)(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);

   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "clamped words");

   nir_def *desc = nir_load_global_constant(&b, 4, 32, nir_imm_int64(&b, DESC),
                                            .align_mul = 16);
   nir_def *base = nir_pack_64_2x32(&b, nir_channels(&b, desc, 0x3));
   nir_def *size = nir_channel(&b, desc, 2);
   nir_def *shift = uniform_shift
                       ? nir_load_global_constant(
                            &b, 1, 32, nir_imm_int64(&b, SHIFT), .align_mul = 4)
                       : nir_load_subgroup_id(&b);
   shift = nir_iand_imm(&b, shift, 12);
   nir_def *x = nir_load_local_invocation_index(&b);
   nir_def *limit =
      shape == SHAPE_CONST_LIMIT
         ? nir_imm_int(&b, CLAMP)
         : nir_iadd(&b, nir_imm_int(&b, CLAMP), nir_ineg(&b, shift));

   for (unsigned i = 0; i < words.size(); ++i) {
      nir_def *o = nir_umin(&b, nir_iadd_imm(&b, x, words[i].c), limit);

      if (shape == SHAPE_INNER || shape == SHAPE_CONST_LIMIT)
         o = nir_iand_imm(&b, o, ~3u);
      if (shape == SHAPE_INNER || shape == SHAPE_UNALIGNED)
         o = nir_iadd_imm(&b, o, words[i].k);
      if (shape != SHAPE_CONST_LIMIT)
         o = nir_iadd(&b, o, shift);
      if (shape == SHAPE_OUTER)
         o = nir_iand_imm(&b, o, ~3u);
      if (shape == SHAPE_OUTER || shape == SHAPE_CONST_LIMIT)
         o = nir_iadd_imm(&b, o, words[i].k);

      nir_def *v =
         constant
            ? nir_load_global_constant_bounded(&b, 1, 32, base, o, size,
                                               .access = access, .align_mul = 4)
            : nir_load_global_bounded(&b, 1, 32, base, o, size,
                                      .access = access, .align_mul = 4);
      nir_store_shared(&b, v, nir_imm_int(&b, i * 4), .align_mul = 4);

      if (store_between) {
         nir_store_global(&b, v, nir_iadd_imm(&b, base, i * 4), .align_mul = 4);
      }
   }

   nir_opt_constant_folding(b.shader);
   nir_opt_copy_prop(b.shader);
   nir_opt_cse(b.shader);
   nir_opt_dce(b.shader);
   return b;
}

uint32_t
memory_at(uint64_t address)
{
   return (uint32_t)(address * 0x9e3779b1u) ^ 0x5bd1e995;
}

struct interpreter {
   nir_function_impl *impl;
   struct inputs in;
   std::vector<std::array<nir_const_value, NIR_MAX_VEC_COMPONENTS>> values;
   std::vector<uint32_t> out;
   nir_block *previous = NULL;
   unsigned loads = 0;

   interpreter(nir_shader *s, struct inputs in)
       : impl(nir_shader_get_entrypoint(s)), in(in), values(impl->ssa_alloc),
         out(64)
   {
      run(&impl->body);
   }

   uint64_t u(const nir_src &src)
   {
      const nir_const_value v = values[src.ssa->index][0];
      return src.ssa->bit_size == 64   ? v.u64
             : src.ssa->bit_size == 32 ? v.u32
                                       : v.b;
   }

   void run(struct exec_list *list)
   {
      foreach_list_typed(nir_cf_node, node, node, list) {
         if (node->type == nir_cf_node_if) {
            nir_if *nif = nir_cf_node_as_if(node);
            run(u(nif->condition) ? &nif->then_list : &nif->else_list);
         } else {
            ASSERT_EQ(node->type, nir_cf_node_block);
            run_block(nir_cf_node_as_block(node));
         }
      }
   }

   void run_block(nir_block *block)
   {
      nir_foreach_instr(instr, block) {
         switch (instr->type) {
         case nir_instr_type_load_const: {
            nir_load_const_instr *lc = nir_instr_as_load_const(instr);
            for (unsigned c = 0; c < lc->def.num_components; ++c)
               values[lc->def.index][c] = lc->value[c];
            break;
         }
         case nir_instr_type_phi: {
            nir_phi_instr *phi = nir_instr_as_phi(instr);
            nir_foreach_phi_src(src, phi) {
               if (src->pred == previous)
                  values[phi->def.index] = values[src->src.ssa->index];
            }
            break;
         }
         case nir_instr_type_alu:
            run_alu(nir_instr_as_alu(instr));
            break;
         case nir_instr_type_intrinsic:
            run_intrinsic(nir_instr_as_intrinsic(instr));
            break;
         default:
            FAIL() << "unexpected instruction";
         }
      }

      previous = block;
   }

   void run_alu(nir_alu_instr *alu)
   {
      const nir_op_info *info = &nir_op_infos[alu->op];
      nir_const_value src[NIR_ALU_MAX_INPUTS][NIR_MAX_VEC_COMPONENTS];
      nir_const_value *srcs[NIR_ALU_MAX_INPUTS];
      unsigned bit_size =
         nir_alu_type_get_type_size(info->output_type) ? 0 : alu->def.bit_size;

      for (unsigned i = 0; i < info->num_inputs; ++i) {
         nir_def *def = alu->src[i].src.ssa;
         for (unsigned c = 0; c < nir_ssa_alu_instr_src_components(alu, i); ++c)
            src[i][c] = values[def->index][alu->src[i].swizzle[c]];
         srcs[i] = src[i];
         if (!bit_size && !nir_alu_type_get_type_size(info->input_types[i]))
            bit_size = def->bit_size;
      }

      uint16_t poison = 0;
      nir_eval_const_opcode(alu->op, values[alu->def.index].data(), &poison,
                            alu->def.num_components, bit_size ? bit_size : 32,
                            srcs, 0);
   }

   void run_intrinsic(nir_intrinsic_instr *intr)
   {
      if (intr->intrinsic == nir_intrinsic_store_shared) {
         out[u(intr->src[1]) / 4] = u(intr->src[0]);
         return;
      }

      auto &def = values[intr->def.index];

      switch (intr->intrinsic) {
      case nir_intrinsic_load_local_invocation_index:
         def[0].u32 = in.x;
         break;
      case nir_intrinsic_load_subgroup_id:
         def[0].u32 = in.shift;
         break;
      case nir_intrinsic_load_global_bounded:
      case nir_intrinsic_load_global_constant_bounded: {
         const uint64_t offset = u(intr->src[1]), bound = u(intr->src[2]);
         def[0].u32 =
            offset + 4 <= bound ? memory_at(u(intr->src[0]) + offset) : 0;
         ++loads;
         break;
      }
      case nir_intrinsic_load_global:
      case nir_intrinsic_load_global_constant: {
         const uint64_t address = u(intr->src[0]);

         if (address == DESC) {
            def[0].u32 = (uint32_t)BASE;
            def[1].u32 = (uint32_t)(BASE >> 32);
            def[2].u32 = in.size;
            def[3].u32 = 0;
            break;
         } else if (address == SHIFT) {
            def[0].u32 = in.shift;
            break;
         }

         /* An unchecked load must stay inside the buffer. */
         EXPECT_GE(address, BASE);
         EXPECT_LE(address + 4 * intr->num_components, BASE + in.size)
            << "x " << in.x << " shift " << in.shift << " size " << in.size;
         for (unsigned c = 0; c < intr->num_components; ++c)
            def[c].u32 = memory_at(address + 4 * c);
         ++loads;
         break;
      }
      default:
         FAIL() << nir_intrinsic_infos[intr->intrinsic].name;
      }
   }
};

unsigned
count_ifs(nir_shader *s)
{
   unsigned n = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(s))
      n += nir_block_get_following_if(block) != NULL;
   return n;
}

/* Every offset near a wrap, the clamp and the end of the buffer reads what the
 * separate loads did. Returns the loads the in-bounds case takes.
 */
unsigned
check(const std::vector<word> &words, enum shape shape, bool constant = false,
      bool uniform_shift = true)
{
   nir_builder a = build(words, shape, constant, uniform_shift);
   nir_builder b = build(words, shape, constant, uniform_shift);

   EXPECT_TRUE(agx_nir_opt_clamped_words(b.shader));
   nir_validate_shader(b.shader, "clamped words");
   EXPECT_EQ(count_ifs(b.shader), 1u);

   const uint32_t sizes[] = {0,     4,         100,        1002,      CLAMP - 4,
                             CLAMP, CLAMP + 4, 0x7ffffff0, 0xffffffff};
   const uint32_t shifts[] = {0, 4, 12};

   for (uint32_t size : sizes) {
      for (uint32_t shift : shifts) {
         const uint32_t centers[] = {0, 256, size, CLAMP, 0x80000040};

         for (uint32_t center : centers) {
            for (int delta = -80; delta <= 80; ++delta) {
               /* Words that are not aligned down start out aligned. */
               uint32_t x = center + (uint32_t)delta;
               if (shape == SHAPE_UNALIGNED)
                  x &= ~3u;

               const struct inputs in = {x, shift, size};
               interpreter before(a.shader, in), after(b.shader, in);
               EXPECT_EQ(before.out, after.out)
                  << "x " << x << " shift " << shift << " size " << size;
               if (::testing::Test::HasFailure())
                  return 0;
            }
         }
      }
   }

   const unsigned loads = interpreter(b.shader, {256, 4, 4096}).loads;
   ralloc_free(a.shader);
   ralloc_free(b.shader);
   return loads;
}

class ClampedWords : public ::testing::Test {
 protected:
   ClampedWords()
   {
      glsl_type_singleton_init_or_ref();
   }
   ~ClampedWords()
   {
      glsl_type_singleton_decref();
   }
};

const std::vector<word> pairs = {
   {0x18, 0}, {0x18, 4}, {0x10, 0}, {0x10, 4},
   {0x20, 0}, {0x20, 4}, {0x28, 4}, {0x28, 0},
};

const std::vector<word> negative = {
   {(uint32_t)-8, 0}, {(uint32_t)-4, 0}, {0, 0}, {4, 0}, {8, 0},
};

} /* namespace */

TEST_F(ClampedWords, SharedShift)
{
   EXPECT_EQ(check(pairs, SHAPE_INNER), 2u);
   EXPECT_EQ(check(pairs, SHAPE_INNER, true), 2u);
   EXPECT_EQ(check(pairs, SHAPE_INNER, false, false), 2u);
   EXPECT_EQ(check(negative, SHAPE_INNER), 2u);
}

TEST_F(ClampedWords, AlignedAfterShift)
{
   EXPECT_EQ(check(pairs, SHAPE_OUTER), 2u);
   EXPECT_EQ(check(negative, SHAPE_OUTER), 2u);
}

TEST_F(ClampedWords, ConstantLimit)
{
   EXPECT_EQ(check(pairs, SHAPE_CONST_LIMIT), 2u);
   EXPECT_EQ(check(negative, SHAPE_CONST_LIMIT), 2u);
}

TEST_F(ClampedWords, AlignedIndex)
{
   EXPECT_EQ(check(pairs, SHAPE_UNALIGNED), 2u);
}

/* A hole costs less than another load. */
TEST_F(ClampedWords, Holes)
{
   EXPECT_EQ(check({{0, 0}, {8, 0}, {12, 0}, {16, 0}, {28, 0}}, SHAPE_INNER),
             2u);
}

static void
expect_unchanged(const std::vector<word> &words, bool store_between = false)
{
   nir_builder b = build(words, SHAPE_INNER, false, true, store_between);
   EXPECT_FALSE(agx_nir_opt_clamped_words(b.shader));
   EXPECT_EQ(count_ifs(b.shader), 0u);
   ralloc_free(b.shader);
}

TEST_F(ClampedWords, Unprofitable)
{
   /* Too few words, and words no vector load covers together. */
   expect_unchanged({{0, 0}, {4, 0}, {8, 0}});
   expect_unchanged({{0, 0}, {32, 0}, {64, 0}, {96, 0}});

   /* Words whose alignment below four bytes differs are not adjacent. */
   expect_unchanged({{0, 0}, {5, 0}, {10, 0}, {15, 0}});
}

TEST_F(ClampedWords, StoreBetween)
{
   expect_unchanged({{0, 0}, {4, 0}, {8, 0}, {12, 0}}, true);
}

/* The second group is indexed by a word of the first. */
TEST_F(ClampedWords, DependentGroups)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "dependent clamped words");
   nir_def *base = nir_imm_int64(&b, BASE);
   nir_def *size = nir_imm_int(&b, 4096);
   nir_def *x = nir_load_local_invocation_index(&b);
   nir_def *sum = nir_imm_int(&b, 0);

   for (unsigned g = 0; g < 2; ++g) {
      nir_def *next = NULL;
      for (unsigned i = 0; i < 4; ++i) {
         nir_def *o = nir_iand_imm(
            &b, nir_umin_imm(&b, nir_iadd_imm(&b, x, i * 4), CLAMP), ~3u);
         next = nir_load_global_bounded(&b, 1, 32, base, o, size,
                                        .access = ACCESS_CAN_REORDER,
                                        .align_mul = 4);
         sum = nir_iadd(&b, sum, next);
      }
      x = next;
   }
   nir_store_shared(&b, sum, nir_imm_int(&b, 0), .align_mul = 4);
   nir_opt_constant_folding(b.shader);
   nir_opt_cse(b.shader);

   EXPECT_TRUE(agx_nir_opt_clamped_words(b.shader));
   nir_validate_shader(b.shader, "dependent clamped words");
   EXPECT_EQ(count_ifs(b.shader), 2u);
   ralloc_free(b.shader);
}
