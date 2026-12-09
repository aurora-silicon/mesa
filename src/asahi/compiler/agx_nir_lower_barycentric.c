/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_builtin_builder.h"
#include "agx_compile.h"

/*
 * VK_KHR_fragment_shader_barycentric.
 *
 * Vulkan numbers the vertices of each primitive in "Barycentric
 * Interpolation". The rasterizer numbers them the same way (h0, h1, h2) for
 * points, lines, triangle lists and triangle strips in either provoking
 * vertex mode, odd strip triangles included, and for triangle fans with the
 * last vertex provoking. A triangle fan with the first vertex provoking is
 * (0, i + 1, i + 2) to the rasterizer and (i + 1, i + 2, 0) to Vulkan, so
 * Vulkan vertex k is hardware vertex (k + 1) % 3 there. Measured on G16G.
 *
 * Barycentric weights are perspective inputs of a reserved varying slot, so
 * centroid, sample and offset interpolation reach them through the same paths
 * as any other input. Its coefficient binding takes the hardware barycentric
 * source, which gives the weights of h0 and h1 (agx_link_varyings_vs_fs());
 * the weight of h2 is the rest. Screen-space weights are derived from them,
 * see linear_weights().
 *
 * A pervertexEXT input is one coefficient register holding the value at h0,
 * h1 and h2 in A, B and C, with 0 for the vertices a line or point lacks.
 * Vulkan reads the last vertex there is in their place.
 */

static nir_def *
coefficients(nir_builder *b, gl_varying_slot slot, unsigned component,
             enum glsl_interp_mode mode)
{
   return nir_load_coefficients_agx(b, nir_imm_int(b, 0),
                                    .component = component, .interp_mode = mode,
                                    .io_semantics = {
                                       .location = slot,
                                       .num_slots = 1,
                                    });
}

/*
 * Screen-space (noperspective) weights from the perspective ones p.
 *
 * The hardware's linear weights are interpolated from the barycentric words
 * the clipper fills with clip-space weights, so they are wrong across a
 * primitive it clipped (G16G). The perspective weights are exact, and so are
 * the planes behind them: weight k over W is l_k / w_k, linear in screen
 * space, where l_k is the screen-space weight and w_k the clip W of vertex k.
 * The l_k sum to one, so the w_k weight the gradients of those planes to zero:
 * (w_0, w_1, w_2) is perpendicular to both the x and the y gradients, and
 * l_k = w_k p_k / sum(w_j p_j). For a line the y gradients add nothing and two
 * vertices remain; a point has a single weight.
 */
static nir_def *
linear_weights(nir_builder *b, nir_def *p)
{
   nir_def *q0 = coefficients(b, AGX_BARYCENTRIC_SLOT, 0, INTERP_MODE_SMOOTH);
   nir_def *q1 = coefficients(b, AGX_BARYCENTRIC_SLOT, 1, INTERP_MODE_SMOOTH);
   nir_def *rhw =
      coefficients(b, VARYING_SLOT_POS, 3, INTERP_MODE_NOPERSPECTIVE);

   nir_def *grad[2];
   for (unsigned axis = 0; axis < 2; ++axis) {
      nir_def *g0 = nir_channel(b, q0, axis);
      nir_def *g1 = nir_channel(b, q1, axis);
      nir_def *g2 = nir_fsub(b, nir_fsub(b, nir_channel(b, rhw, axis), g0), g1);
      grad[axis] = nir_vec3(b, g0, g1, g2);
   }

   nir_def *tri = nir_cross3(b, grad[0], grad[1]);

   nir_def *ax = nir_channel(b, grad[0], 0), *ay = nir_channel(b, grad[1], 0);
   nir_def *bx = nir_channel(b, grad[0], 1), *by = nir_channel(b, grad[1], 1);
   nir_def *line = nir_vec3(
      b, nir_fneg(b, nir_ffma(b, ax, bx, nir_fmul(b, ay, by))),
      nir_ffma(b, ax, ax, nir_fmul(b, ay, ay)), nir_imm_float(b, 0.0));

   nir_def *vertices = nir_load_primitive_vertices_agx(b);
   nir_def *w = nir_bcsel(b, nir_ieq_imm(b, vertices, 3), tri,
                          nir_bcsel(b, nir_ieq_imm(b, vertices, 2), line,
                                    nir_imm_vec3(b, 1.0, 1.0, 1.0)));

   nir_def *l = nir_fmul(b, w, p);
   nir_def *sum = nir_fadd(b, nir_fadd(b, nir_channel(b, l, 0),
                                       nir_channel(b, l, 1)),
                           nir_channel(b, l, 2));
   return nir_fdiv(b, l, sum);
}

/* Whether Vulkan vertex k is hardware vertex (k + 1) % 3 */
static nir_def *
first_fan_triangle(nir_builder *b)
{
   return nir_iand(b, nir_load_is_first_fan_agx(b),
                   nir_ieq_imm(b, nir_load_primitive_vertices_agx(b), 3));
}

static nir_def *
load_weights(nir_builder *b, nir_intrinsic_instr *intr)
{
   const enum glsl_interp_mode mode = INTERP_MODE_SMOOTH;
   nir_def *bary;
   switch (intr->intrinsic) {
   case nir_intrinsic_load_barycentric_coord_pixel:
      bary = nir_load_barycentric_pixel(b, 32, .interp_mode = mode);
      break;
   case nir_intrinsic_load_barycentric_coord_centroid:
      bary = nir_load_barycentric_centroid(b, 32, .interp_mode = mode);
      break;
   case nir_intrinsic_load_barycentric_coord_sample:
      bary = nir_load_barycentric_sample(b, 32, .interp_mode = mode);
      break;
   case nir_intrinsic_load_barycentric_coord_at_sample:
      bary = nir_load_barycentric_at_sample(b, 32, intr->src[0].ssa,
                                            .interp_mode = mode);
      break;
   case nir_intrinsic_load_barycentric_coord_at_offset:
      bary = nir_load_barycentric_at_offset(b, 32, intr->src[0].ssa,
                                            .interp_mode = mode);
      break;
   default:
      UNREACHABLE("not a barycentric coordinate load");
   }

   nir_def *w = nir_load_interpolated_input(
      b, 2, 32, bary, nir_imm_int(b, 0), .component = 0,
      .dest_type = nir_type_float32,
      .io_semantics = {
         .location = AGX_BARYCENTRIC_SLOT,
         .num_slots = 1,
      });

   /* Weights of hardware vertices 0, 1 and 2 */
   nir_def *h0 = nir_channel(b, w, 0);
   nir_def *h1 = nir_channel(b, w, 1);
   nir_def *h = nir_vec3(b, h0, h1, nir_fsub(b, nir_fsub_imm(b, 1.0, h0), h1));

   if (nir_intrinsic_interp_mode(intr) == INTERP_MODE_NOPERSPECTIVE)
      h = linear_weights(b, h);

   nir_def *rotated = nir_vec3(b, nir_channel(b, h, 1), nir_channel(b, h, 2),
                               nir_channel(b, h, 0));
   return nir_bcsel(b, first_fan_triangle(b), rotated, h);
}

/* The hardware vertex holding Vulkan vertex `vertex`, as a coefficient
 * channel: A, B or C.
 */
static nir_def *
vertex_channel(nir_builder *b, nir_def *vertex)
{
   nir_def *last = nir_iadd_imm(b, nir_load_primitive_vertices_agx(b), -1);
   nir_def *fan = nir_umod_imm(b, nir_iadd_imm(b, vertex, 1), 3);

   return nir_bcsel(b, first_fan_triangle(b), fan, nir_umin(b, vertex, last));
}

static nir_def *
load_per_vertex(nir_builder *b, nir_intrinsic_instr *intr)
{
   nir_def *offset = nir_get_io_offset_src(intr)->ssa;
   nir_io_semantics sem = nir_intrinsic_io_semantics(intr);

   /* Vertex indices other than 0, 1 and 2 are undefined. */
   nir_def *channel = vertex_channel(b, nir_umin_imm(b, intr->src[0].ssa, 2));

   nir_def *values[NIR_MAX_VEC_COMPONENTS];
   for (unsigned c = 0; c < intr->def.num_components; ++c) {
      nir_def *cf = nir_load_coefficients_agx(
         b, offset, .component = nir_intrinsic_component(intr) + c,
         .interp_mode = INTERP_MODE_EXPLICIT, .io_semantics = sem);

      nir_def *v = nir_bcsel(
         b, nir_ieq_imm(b, channel, 0), nir_channel(b, cf, 0),
         nir_bcsel(b, nir_ieq_imm(b, channel, 1), nir_channel(b, cf, 1),
                   nir_channel(b, cf, 2)));

      /* Coefficient registers are 32-bit. A logical 16-bit input was widened
       * type-correctly by the producer, see interpolate_channel(). */
      if (v->bit_size != intr->def.bit_size) {
         assert(intr->def.bit_size == 16);
         v = nir_convert_to_bit_size(
            b, v, nir_alu_type_get_base_type(nir_intrinsic_dest_type(intr)),
            intr->def.bit_size);
      }

      values[c] = v;
   }

   return nir_vec(b, values, intr->def.num_components);
}

static bool
lower(nir_builder *b, nir_intrinsic_instr *intr, UNUSED void *data)
{
   b->cursor = nir_before_instr(&intr->instr);
   nir_def *repl;

   switch (intr->intrinsic) {
   case nir_intrinsic_load_barycentric_coord_pixel:
   case nir_intrinsic_load_barycentric_coord_centroid:
   case nir_intrinsic_load_barycentric_coord_sample:
   case nir_intrinsic_load_barycentric_coord_at_sample:
   case nir_intrinsic_load_barycentric_coord_at_offset:
      repl = load_weights(b, intr);
      break;
   case nir_intrinsic_load_input_vertex:
      repl = load_per_vertex(b, intr);
      break;
   default:
      return false;
   }

   nir_def_replace(&intr->def, repl);
   return true;
}

bool
agx_nir_lower_barycentric(nir_shader *s)
{
   assert(s->info.stage == MESA_SHADER_FRAGMENT);

   return nir_shader_intrinsics_pass(s, lower, nir_metadata_control_flow,
                                     NULL);
}
