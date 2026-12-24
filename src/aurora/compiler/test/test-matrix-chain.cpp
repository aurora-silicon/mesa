/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <cmath>
#include <cstring>
#include <functional>
#include <vector>
#include <gtest/gtest.h>
#include "agx_test.h"
#include "compiler/nir/nir_builder.h"
extern "C" {
#include "agx_nir.h"
#include "agx_compiler.h"
}

/*
 * Matrices are arrays of columns. Every element is a scalar load, so a test
 * can replace the loads by numbers after the pass ran and fold the shader to
 * the value of each output.
 */
typedef std::vector<nir_def *> vec;
typedef std::vector<vec> mat;

enum { UBO_U = 0, UBO_U2 = 64, UBO_CAMERA = 128, SSBO_M = 0, SSBO_BONES = 64 };

class MatrixChain : public ::testing::Test {
 protected:
   nir_builder b;
   nir_def *instance = nullptr;

   void begin(mesa_shader_stage stage = MESA_SHADER_VERTEX)
   {
      b = nir_builder_init_simple_shader(stage, &agx_nir_options, "chain");
      instance = stage == MESA_SHADER_VERTEX
                    ? nir_load_instance_id(&b)
                    : nir_load_local_invocation_index(&b);
   }

   void TearDown() override
   {
      if (b.shader)
         ralloc_free(b.shader);
      b.shader = nullptr;
   }

   nir_def *uniform(unsigned slot)
   {
      return nir_load_ubo(&b, 1, 32, nir_imm_int(&b, 0),
                          nir_imm_int(&b, slot * 4), .align_mul = 4,
                          .range = 1024);
   }

   /* An element of an array of structures indexed by the instance */
   nir_def *per_instance(unsigned slot)
   {
      nir_def *offset = nir_iadd_imm(&b, nir_imul_imm(&b, instance, 1024),
                                     slot * 4);
      return nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 0), offset,
                           .align_mul = 4);
   }

   nir_def *collect(vec v)
   {
      return nir_vec(&b, v.data(), v.size());
   }

   mat matrix(std::function<nir_def *(unsigned)> load, unsigned rows,
              unsigned columns)
   {
      mat m(columns);
      for (unsigned c = 0; c < columns; ++c) {
         for (unsigned r = 0; r < rows; ++r)
            m[c].push_back(load(c * 4 + r));
      }
      return m;
   }

   mat uniform_matrix(unsigned base, unsigned rows = 4, unsigned columns = 4)
   {
      return matrix([&](unsigned i) { return uniform(base + i); }, rows,
                    columns);
   }

   mat instance_matrix(unsigned base = SSBO_M, unsigned rows = 4,
                       unsigned columns = 4)
   {
      return matrix([&](unsigned i) { return per_instance(base + i); }, rows,
                    columns);
   }

   void add_camera(mat &m)
   {
      for (unsigned r = 0; r < 3; ++r)
         m[3][r] = nir_fadd(&b, m[3][r], uniform(UBO_CAMERA + r));
   }

   vec position(unsigned comps = 4)
   {
      nir_def *in = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0), .base = 0);
      vec v;
      for (unsigned c = 0; c < comps; ++c)
         v.push_back(nir_channel(&b, in, c));
      return v;
   }

   /* What spirv_to_nir makes of OpMatrixTimesVector */
   vec mul(const mat &m, const vec &v)
   {
      unsigned rows = m[0].size();
      nir_def *x = collect(v);
      nir_def *acc = NULL;
      for (int c = m.size() - 1; c >= 0; --c) {
         nir_def *col = collect(m[c]);
         nir_def *s = nir_channel(&b, x, c);
         acc = acc ? nir_ffma_weak(&b, col, s, acc) : nir_fmul(&b, col, s);
      }

      vec out;
      for (unsigned r = 0; r < rows; ++r)
         out.push_back(nir_channel(&b, acc, r));
      return out;
   }

   mat mul(const mat &l, const mat &r)
   {
      mat out;
      for (const vec &column : r)
         out.push_back(mul(l, column));
      return out;
   }

   /* The scalar chains of DXIL */
   vec mul_scalar(const mat &m, const vec &v)
   {
      vec out;
      for (unsigned r = 0; r < m[0].size(); ++r) {
         nir_def *acc = nir_fmul(&b, m[0][r], v[0]);
         for (unsigned c = 1; c < m.size(); ++c)
            acc = nir_ffma(&b, v[c], m[c][r], acc);
         out.push_back(acc);
      }
      return out;
   }

   mat mul_scalar(const mat &l, const mat &r)
   {
      mat out;
      for (const vec &column : r)
         out.push_back(mul_scalar(l, column));
      return out;
   }

   vec mul_dot(const mat &m, const vec &v)
   {
      vec out;
      for (unsigned r = 0; r < m[0].size(); ++r) {
         vec row;
         for (const vec &column : m)
            row.push_back(column[r]);
         out.push_back(nir_fdot(&b, collect(row), collect(v)));
      }
      return out;
   }

   void store(const vec &v, unsigned base = 0)
   {
      for (unsigned i = 0; i < v.size(); ++i)
         nir_store_uvs_agx(&b, v[i], nir_imm_intN_t(&b, base + i, 16));
   }

   bool run()
   {
      nir_validate_shader(b.shader, "before");
      bool progress = agx_nir_opt_matrix_chain(b.shader);
      nir_validate_shader(b.shader, "after agx_nir_opt_matrix_chain");
      return progress;
   }

   /* Scalar multiply-adds that depend on the invocation */
   unsigned varying_ops()
   {
      nir_opt_dce(b.shader);
      nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);
      nir_index_ssa_defs(impl);
      std::vector<bool> varying(impl->ssa_alloc);
      unsigned n = 0;

      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            nir_def *def = nir_instr_def(instr);
            if (!def)
               continue;

            struct state {
               std::vector<bool> *varying;
               bool any;
            } s = {&varying, false};
            nir_foreach_src(
               instr,
               [](nir_src *src, void *data) {
                  struct state *s = (struct state *)data;
                  s->any |= (*s->varying)[src->ssa->index];
                  return true;
               },
               &s);

            if (instr->type == nir_instr_type_intrinsic) {
               nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
               s.any |= op == nir_intrinsic_load_instance_id ||
                        op == nir_intrinsic_load_local_invocation_index ||
                        op == nir_intrinsic_load_input;
            }

            varying[def->index] = s.any;
            if (!s.any || instr->type != nir_instr_type_alu)
               continue;

            nir_op op = nir_instr_as_alu(instr)->op;
            if (op == nir_op_fdot2 || op == nir_op_fdot3 || op == nir_op_fdot4)
               n += nir_op_infos[op].input_sizes[0];
            else if (op == nir_op_fadd || op == nir_op_fmul ||
                     op == nir_op_ffma || op == nir_op_ffma_weak)
               n += def->num_components;
         }
      }
      return n;
   }

   typedef std::function<float(nir_intrinsic_op, unsigned)> values;

   /* Outputs of the shader, with the loads of a slot replaced by numbers. Slots
    * are elements of a buffer, or components counted over all inputs. */
   std::vector<float> evaluate(values value)
   {
      nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);
      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;

            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            unsigned slot = 0;
            if (intr->intrinsic == nir_intrinsic_load_ubo) {
               slot = nir_src_as_uint(intr->src[1]) / 4;
            } else if (intr->intrinsic == nir_intrinsic_load_ssbo) {
               nir_scalar s = nir_scalar_resolved(intr->src[1].ssa, 0);
               if (nir_scalar_is_alu(s) &&
                   nir_scalar_alu_op(s) == nir_op_iadd)
                  slot = nir_scalar_as_uint(nir_scalar_chase_alu_src(s, 1)) / 4;
            } else if (intr->intrinsic == nir_intrinsic_load_input) {
               slot = nir_intrinsic_base(intr);
            } else {
               continue;
            }

            nir_const_value c[4] = {};
            for (unsigned i = 0; i < intr->def.num_components; ++i)
               c[i].f32 = value(intr->intrinsic, slot + i);

            b.cursor = nir_before_instr(instr);
            nir_def_rewrite_uses(
               &intr->def, nir_build_imm(&b, intr->def.num_components, 32, c));
         }
      }

      while (nir_opt_constant_folding(b.shader))
         nir_opt_copy_prop(b.shader);

      std::vector<float> out;
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_store_uvs_agx)
               continue;

            nir_scalar s = nir_scalar_resolved(intr->src[0].ssa, 0);
            unsigned i = nir_src_as_uint(intr->src[1]);
            if (out.size() <= i)
               out.resize(i + 1, NAN);
            EXPECT_TRUE(nir_scalar_is_const(s));
            if (nir_scalar_is_const(s))
               out[i] = nir_scalar_as_float(s);
         }
      }
      return out;
   }

   /* Small numbers without structure */
   static float noise(nir_intrinsic_op op, unsigned slot)
   {
      return sinf(slot * 1.7f + op * 0.37f + 1.0f) * 2.0f;
   }

   /* The same shader with and without the pass gives the same numbers */
   void expect_close(std::function<void()> build, unsigned ops,
                     float tolerance = 2e-5f, values value = noise)
   {
      begin();
      build();
      std::vector<float> reference = evaluate(value);
      ralloc_free(b.shader);

      begin();
      build();
      EXPECT_TRUE(run());
      EXPECT_EQ(varying_ops(), ops);
      std::vector<float> result = evaluate(value);

      ASSERT_EQ(result.size(), reference.size());
      for (unsigned i = 0; i < result.size(); ++i)
         EXPECT_NEAR(result[i], reference[i], tolerance) << "output " << i;
   }

   void expect_untouched(std::function<void()> build,
                         mesa_shader_stage stage = MESA_SHADER_VERTEX)
   {
      begin(stage);
      build();
      EXPECT_FALSE(run());
   }
};

/* 3 camera additions, 64 for the product and 16 for the vector before */
TEST_F(MatrixChain, TransformsVectorTwice)
{
   expect_close(
      [&] {
         mat u = uniform_matrix(UBO_U), m = instance_matrix();
         add_camera(m);
         store(mul(mul(u, m), position()));
      },
      3 + 16 + 16);
}

TEST_F(MatrixChain, ScalarChains)
{
   expect_close(
      [&] {
         mat u = uniform_matrix(UBO_U), m = instance_matrix();
         add_camera(m);
         store(mul_scalar(mul_scalar(u, m), position()));
      },
      3 + 16 + 16);
}

TEST_F(MatrixChain, DotProducts)
{
   expect_close(
      [&] {
         mat u = uniform_matrix(UBO_U), m = instance_matrix();
         add_camera(m);
         mat t;
         for (const vec &column : m)
            t.push_back(mul_dot(u, column));
         store(mul_dot(t, position()));
      },
      3 + 16 + 16);
}

/* Projections that ignore depth only compute three rows */
TEST_F(MatrixChain, ThreeRows)
{
   expect_close(
      [&] {
         mat u = uniform_matrix(UBO_U, 3), m = instance_matrix();
         add_camera(m);
         store(mul_scalar(mul_scalar(u, m), position()));
      },
      3 + 16 + 12);
}

/* The vector is a product as well, which gives a second way to factor a row */
TEST_F(MatrixChain, TransformedVector)
{
   expect_close(
      [&] {
         mat u = uniform_matrix(UBO_U), m = instance_matrix();
         add_camera(m);
         vec v = mul_scalar(uniform_matrix(UBO_U2, 4, 3), position(3));
         store(mul_scalar(mul_scalar(u, m), v));
      },
      3 + 12 + 16 + 16);
}

/* The last matrix is uniform, so it ends up in the preamble */
TEST_F(MatrixChain, MergesUniformMatrices)
{
   expect_close(
      [&] {
         mat u = uniform_matrix(UBO_U), m = instance_matrix();
         add_camera(m);
         store(mul(uniform_matrix(UBO_U2), mul(mul(u, m), position())));
      },
      3 + 16 + 16, 1e-4f);
}

/* Without a camera offset, the translation stays composed: 12 for the linear
 * part, 16 to project it, 16 for the translation and 4 to add it. */
TEST_F(MatrixChain, KeepsTranslationComposed)
{
   expect_close(
      [&] {
         mat u = uniform_matrix(UBO_U), m = instance_matrix();
         store(mul(mul(u, m), position()));
      },
      12 + 16 + 16 + 4);
}

TEST_F(MatrixChain, KeepsTranslationComposedInScalarChains)
{
   expect_close(
      [&] {
         mat u = uniform_matrix(UBO_U), m = instance_matrix();
         store(mul_scalar(mul_scalar(u, m), position()));
      },
      12 + 16 + 16 + 4);
}

/* Two million units from the origin, neighboring vertices have to keep their
 * distance. Transforming to world space first would round it to 1/8. */
TEST_F(MatrixChain, PreciseFarFromOrigin)
{
   auto far_away = [](nir_intrinsic_op op, unsigned slot) -> float {
      const bool diagonal = slot % 5 == 0;
      switch (op) {
      case nir_intrinsic_load_ubo:
         return slot == 12 ? -2000000.0f : diagonal;
      case nir_intrinsic_load_ssbo:
         return slot == 12 ? 2000000.0f : diagonal;
      default:
         return slot == 3 ? 1.0f : 0.3f + slot;
      }
   };

   for (bool scalar : {false, true}) {
      expect_close(
         [&] {
            mat u = uniform_matrix(UBO_U), m = instance_matrix();
            vec v;
            /* Not one vector, so only the shape of the math tells w */
            for (unsigned c = 0; c < 4; ++c)
               v.push_back(nir_load_input(&b, 1, 32, nir_imm_int(&b, 0),
                                          .base = (int)c));
            store(scalar ? mul_scalar(mul_scalar(u, m), v)
                         : mul(mul(u, m), v));
         },
         12 + 16 + 16 + 4, 1e-6f, far_away);
      TearDown();
   }
}

/* A blended translation is a sum, but not one relative to the camera */
TEST_F(MatrixChain, KeepsBlendedTranslationComposed)
{
   expect_close(
      [&] {
         mat u = uniform_matrix(UBO_U), m = instance_matrix();
         nir_def *weight = per_instance(SSBO_BONES + 16);
         for (unsigned r = 0; r < 3; ++r) {
            m[3][r] = nir_fadd(&b, m[3][r],
                               nir_fmul(&b, weight, per_instance(SSBO_BONES + r)));
         }
         store(mul_scalar(mul_scalar(u, m), position()));
      },
      6 + 12 + 16 + 16 + 4);
}

/* A vector element of one has been folded in scalar chains */
TEST_F(MatrixChain, PointWithoutW)
{
   auto build = [&](bool camera) {
      mat u = uniform_matrix(UBO_U), m = instance_matrix();
      if (camera)
         add_camera(m);
      mat t = mul_scalar(u, m);
      vec v = position(3), out;
      for (unsigned r = 0; r < 4; ++r) {
         nir_def *acc = nir_fmul(&b, t[0][r], v[0]);
         acc = nir_ffma(&b, t[1][r], v[1], acc);
         acc = nir_ffma(&b, t[2][r], v[2], acc);
         out.push_back(nir_fadd(&b, acc, t[3][r]));
      }
      store(out);
   };

   expect_close([&] { build(true); }, 3 + 12 + 16);
   TearDown();
   expect_close([&] { build(false); }, 12 + 16 + 16);
}

/* Directions have no translation to protect */
TEST_F(MatrixChain, Directions)
{
   expect_close(
      [&] {
         mat u = uniform_matrix(UBO_U, 3, 3);
         store(mul(mul(u, instance_matrix(SSBO_M, 3, 3)), position(3)));
      },
      9 + 9);
}

/* Position does not depend on what else the shader does with the product. */
TEST_F(MatrixChain, SamePositionInEveryShader)
{
   std::vector<std::vector<float>> positions;
   for (bool color : {false, true}) {
      begin();
      vec early;
      if (color)
         early = mul(instance_matrix(SSBO_BONES), position());

      mat m = instance_matrix(), u = uniform_matrix(UBO_U);
      add_camera(m);
      mat t = mul(u, m);
      vec v = position();
      if (color) {
         store(mul(m, v), 8);
         store(t[0], 12);
      }
      vec p = mul(t, v);
      store(p, 0);
      if (color) {
         store(early, 16);
         store({nir_fadd(&b, p[2], uniform(UBO_U2))}, 20);
      }

      EXPECT_TRUE(run());
      std::vector<float> out = evaluate(noise);
      out.resize(4);
      positions.push_back(out);
      TearDown();
   }

   EXPECT_EQ(memcmp(positions[0].data(), positions[1].data(), 16), 0);
}

/* Chains of all shapes compute what they did before, with less work */
TEST_F(MatrixChain, RandomChains)
{
   for (unsigned seed = 0; seed < 512; ++seed) {
      auto build = [&] {
         unsigned bits = seed;
         auto pick = [&](unsigned n) {
            unsigned x = bits % n;
            bits /= n;
            return x;
         };

         const unsigned form = pick(4);
         const bool camera = pick(2), affine = pick(2), folded = pick(2);
         const bool prefix = pick(2), local = pick(2);
         const unsigned rows = 3 + pick(2);

         auto transform = [&](const mat &m, const vec &v) {
            return form == 0   ? mul(m, v)
                   : form == 1 ? mul_scalar(m, v)
                   : form == 2 ? mul_dot(m, v)
                   : m.size() == 4 && v.size() == 4 ? mul(m, v)
                                                    : mul_scalar(m, v);
         };

         mat u = uniform_matrix(UBO_U, prefix ? 4 : rows);
         mat m = instance_matrix();
         if (camera)
            add_camera(m);
         for (unsigned c = 0; c < 4 && affine; ++c)
            m[c][3] = nir_imm_float(&b, c == 3);

         vec v = position();
         if (folded)
            v[3] = nir_imm_float(&b, 1.0f);
         if (local)
            v = transform(uniform_matrix(UBO_U2 + 16), v);

         mat t;
         for (const vec &column : m)
            t.push_back(transform(u, column));
         vec p = transform(t, v);
         if (prefix)
            p = transform(uniform_matrix(UBO_U2, rows), p);
         store(p);

         /* Compilers fold zeros and ones before we get to see them */
         bool folding = seed >= 256;
         while (folding) {
            folding = nir_opt_constant_folding(b.shader);
            folding |= nir_opt_algebraic(b.shader);
            folding |= nir_opt_copy_prop(b.shader);
            folding |= nir_opt_dce(b.shader);
         }
      };

      begin();
      build();
      unsigned ops = varying_ops();
      std::vector<float> reference = evaluate(noise);
      TearDown();

      begin();
      build();
      bool progress = run();
      /* Everything here has an instanced product to take apart */
      EXPECT_TRUE(progress) << "seed " << seed;
      EXPECT_LE(varying_ops() + (progress ? 4 : 0), ops) << "seed " << seed;
      std::vector<float> result = evaluate(noise);
      TearDown();

      ASSERT_EQ(result.size(), reference.size());
      for (unsigned i = 0; i < result.size(); ++i) {
         EXPECT_NEAR(result[i], reference[i], 1e-3f)
            << "seed " << seed << " output " << i;
      }
   }
}

/* The preamble computes the product */
TEST_F(MatrixChain, IgnoresUniformProduct)
{
   expect_untouched([&] {
      mat t = mul(uniform_matrix(UBO_U), uniform_matrix(UBO_U2));
      store(mul(t, position()));
   });
}

/* Several vectors go through U * (M * v) one matrix at a time already. Rows of
 * U * M would be shared by the vectors, which does not make them cheap. */
TEST_F(MatrixChain, KeepsTransformOrder)
{
   for (auto stage : {MESA_SHADER_VERTEX, MESA_SHADER_COMPUTE}) {
      for (unsigned vectors = 1; vectors <= 3; ++vectors) {
         expect_untouched(
            [&] {
               mat m = instance_matrix(SSBO_M, 3), u = uniform_matrix(UBO_U);
               mat linear(m.begin(), m.begin() + 3);
               mat view(u.begin(), u.begin() + 3);
               for (vec &column : view)
                  column.resize(3);

               vec world = mul_scalar(linear, position(3));
               for (unsigned r = 0; r < 3; ++r)
                  world[r] = nir_fadd(&b, world[r], m[3][r]);

               auto transform = [&](const mat &by) {
                  mat rotation(by.begin(), by.begin() + 3);
                  vec p = mul_scalar(rotation, world);
                  for (unsigned r = 0; r < p.size(); ++r)
                     p[r] = nir_fadd(&b, p[r], uniform(UBO_U2 + r));
                  return p;
               };
               store(transform(u), 0);
               store(transform(view), 4);

               for (unsigned i = 1; i < vectors; ++i) {
                  nir_def *in = nir_load_input(&b, 3, 32, nir_imm_int(&b, 0),
                                               .base = (int)i * 4);
                  vec v;
                  for (unsigned c = 0; c < 3; ++c)
                     v.push_back(nir_channel(&b, in, c));
                  store(mul_scalar(view, mul_scalar(linear, v)), 4 + i * 4);
               }
            },
            stage);
         TearDown();
      }
   }
}

/* 48 for the product and 12 per vector, against 28 per vector without */
TEST_F(MatrixChain, CountsVectorsOutsideOfPosition)
{
   for (unsigned vectors : {1, 2, 3, 5}) {
      auto build = [&] {
         mat t = mul(uniform_matrix(UBO_U), instance_matrix(SSBO_M, 4, 3));
         for (unsigned i = 0; i < vectors; ++i) {
            vec v;
            for (unsigned c = 0; c < 3; ++c)
               v.push_back(per_instance(SSBO_BONES + i * 4 + c));
            store(mul(t, v), i * 4);
         }
      };

      begin(MESA_SHADER_COMPUTE);
      build();
      unsigned ops = varying_ops();
      EXPECT_EQ(ops, 48 + 12 * vectors);
      EXPECT_EQ(run(), vectors < 3) << vectors << " vectors";
      EXPECT_EQ(varying_ops(), MIN2(ops, 28 * vectors));
      TearDown();
   }
}

/* Patches have enough points to make up for the product */
TEST_F(MatrixChain, IgnoresTessControl)
{
   expect_untouched(
      [&] {
         store(mul(mul(uniform_matrix(UBO_U), instance_matrix()), position()));
      },
      MESA_SHADER_TESS_CTRL);
}

/* M = sum of weighted bones: the inner sums belong to a single row each */
TEST_F(MatrixChain, IgnoresSkinning)
{
   expect_untouched([&] {
      vec weights = position();
      mat m(4);
      for (unsigned c = 0; c < 4; ++c) {
         for (unsigned r = 0; r < 3; ++r) {
            nir_def *acc = NULL;
            for (unsigned i = 0; i < 4; ++i) {
               nir_def *e = per_instance(SSBO_BONES + i * 16 + c * 4 + r);
               acc = acc ? nir_ffma(&b, weights[i], e, acc)
                         : nir_fmul(&b, weights[i], e);
            }
            m[c].push_back(acc);
         }
      }

      nir_def *in = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0), .base = 1);
      vec v;
      for (unsigned c = 0; c < 4; ++c)
         v.push_back(nir_channel(&b, in, c));
      store(mul_scalar(m, v));
   });
}

/* precise, or marked invariant already */
TEST_F(MatrixChain, IgnoresExact)
{
   expect_untouched([&] {
      b.fp_math_ctrl = nir_fp_exact;
      mat u = uniform_matrix(UBO_U), m = instance_matrix();
      add_camera(m);
      store(mul(mul(u, m), position()));
   });
}

TEST_F(MatrixChain, IgnoresPreservedInfNan)
{
   expect_untouched([&] {
      b.fp_math_ctrl = nir_fp_preserve_inf | nir_fp_preserve_nan;
      mat u = uniform_matrix(UBO_U), m = instance_matrix();
      add_camera(m);
      store(mul(mul(u, m), position()));
   });
}

/* Without a position to keep the same, users of the product matter */
TEST_F(MatrixChain, IgnoresProductInUseOutsideOfPosition)
{
   auto build = [&](bool keep) {
      mat u = uniform_matrix(UBO_U), m = instance_matrix();
      add_camera(m);
      mat t = mul(u, m);
      vec v;
      for (unsigned c = 0; c < 4; ++c)
         v.push_back(per_instance(SSBO_BONES + c));
      nir_store_global(&b, collect(mul(t, v)), nir_imm_int64(&b, 0x1000));
      for (unsigned c = 0; c < 4 && keep; ++c)
         nir_store_global(&b, collect(t[c]), nir_imm_int64(&b, 0x2000 + c * 16));
   };

   expect_untouched([&] { build(true); }, MESA_SHADER_COMPUTE);
   TearDown();

   begin(MESA_SHADER_COMPUTE);
   build(false);
   EXPECT_TRUE(run());
   EXPECT_EQ(varying_ops(), 3u + 16 + 16);
}

/* agx_nir_opt_uniform_matmul() does this within the uniforms available */
TEST_F(MatrixChain, LeavesUniformMatricesOutsideOfPosition)
{
   expect_untouched(
      [&] {
         vec v;
         for (unsigned c = 0; c < 4; ++c)
            v.push_back(per_instance(SSBO_M + c));
         mat u = uniform_matrix(UBO_U), u2 = uniform_matrix(UBO_U2);
         nir_store_global(&b, collect(mul(u2, mul(u, v))),
                          nir_imm_int64(&b, 0x1000));
      },
      MESA_SHADER_COMPUTE);
}

/* Transforming twice in every iteration is worse than one product up front */
TEST_F(MatrixChain, IgnoresProductOutsideOfLoop)
{
   expect_untouched(
      [&] {
         mat u = uniform_matrix(UBO_U), m = instance_matrix();
         add_camera(m);
         mat t = mul(u, m);

         nir_loop *loop = nir_push_loop(&b);
         {
            vec v;
            for (unsigned c = 0; c < 4; ++c)
               v.push_back(per_instance(SSBO_BONES + c));
            vec p = mul(t, v);
            nir_store_global(&b, collect(p), nir_imm_int64(&b, 0x1000));
            nir_break_if(&b, nir_flt_imm(&b, p[0], 1.0));
         }
         nir_pop_loop(&b, loop);
      },
      MESA_SHADER_COMPUTE);
}

/* A small position must not depend on the other outputs of the shader. */
TEST_F(MatrixChain, SmallPositionIgnoresOtherOutputs)
{
   std::vector<std::vector<float>> positions;
   for (bool color : {false, true}) {
      begin();
      vec v = position(2);
      vec p = mul(uniform_matrix(UBO_U, 2, 2), mul(uniform_matrix(UBO_U2, 2, 2), v));
      store(p, 0);
      if (color)
         store(mul(uniform_matrix(UBO_CAMERA), position()), 8);
      run();
      std::vector<float> out = evaluate(noise);
      out.resize(2);
      positions.push_back(out);
      TearDown();
   }
   EXPECT_EQ(memcmp(positions[0].data(), positions[1].data(), 8), 0);
}
