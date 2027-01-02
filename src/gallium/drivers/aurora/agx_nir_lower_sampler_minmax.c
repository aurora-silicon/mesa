/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "agx_state.h"

#include "aurora/compiler/agx_nir.h"
#include "aurora/compiler/agx_nir_texture.h"
#include "compiler/nir/nir_builder.h"
#include "util/u_dynarray.h"

/*
 * Software lowering for GL_ARB_texture_filter_minmax and
 * GL_EXT_texture_filter_minmax on Gen4 and Gen4_HAL200 samplers, which lack
 * hardware min/max sampler reduction (Gen5 handles it natively in SAMPLER_GEN5).
 *
 * Runs before agx_nir_lower_bindings() and agx_nir_lower_texture() on a
 * minmax_samplers shader variant so ordinary shaders pay zero cost and all
 * texture dimensions, arrays, descriptor crawls, and compute derivatives flow
 * through the standard lowering pipeline.
 */

static mesa_shader_stage
stage_for_descriptors(const nir_shader *shader)
{
   mesa_shader_stage stage = shader->info.stage;

   if (stage == MESA_SHADER_VERTEX && shader->info.vs.tes_poly)
      stage = MESA_SHADER_TESS_EVAL;

   assert((unsigned)stage < MESA_SHADER_STAGES);
   return stage;
}

static nir_def *
clamp_index_u32(nir_builder *b, nir_def *index, unsigned max_slot)
{
   if (index->bit_size < 32)
      index = nir_u2u32(b, index);
   index = nir_umin(b, index, nir_imm_intN_t(b, max_slot, index->bit_size));
   if (index->bit_size > 32)
      index = nir_u2u32(b, index);
   return index;
}

static nir_def *
add_base_index_u32(nir_builder *b, nir_def *offset, unsigned base)
{
   if (offset->bit_size < 32)
      offset = nir_u2u32(b, offset);
   if (!base)
      return offset->bit_size > 32 ? clamp_index_u32(b, offset, UINT32_MAX)
                                   : offset;

   offset = nir_umin(b, offset,
                     nir_imm_intN_t(b, UINT32_MAX - base, offset->bit_size));
   if (offset->bit_size > 32)
      offset = nir_u2u32(b, offset);
   return nir_iadd_imm(b, offset, base);
}

static nir_def *
load_stage_array(nir_builder *b, nir_def *index, unsigned components,
                 unsigned bit_size, uintptr_t binding, unsigned stride,
                 unsigned align, unsigned count)
{
   const unsigned table = AGX_SYSVAL_STAGE(stage_for_descriptors(b->shader));
   nir_scalar scalar = nir_scalar_resolved(index, 0);

   assert(count > 0);
   if (nir_scalar_is_const(scalar)) {
      const unsigned slot = MIN2(nir_scalar_as_uint(scalar), count - 1);
      return nir_load_sysval_agx(b, components, bit_size, .desc_set = table,
                                 .binding = binding + (slot * stride));
   }

   index = clamp_index_u32(b, index, count - 1);

   struct agx_draw_uniforms *u = NULL;
   nir_def *table_base = nir_load_sysval_agx(
      b, 1, 64, .desc_set = AGX_SYSVAL_TABLE_ROOT,
      .binding = (uintptr_t)&u->tables[table]);
   nir_def *offset = nir_iadd_imm(b, nir_imul_imm(b, index, stride), binding);
   nir_def *address = nir_iadd(b, table_base, nir_u2u64(b, offset));
   return nir_load_global_constant(b, components, bit_size, address,
                                   .align_mul = align);
}

static bool
tex_is_minmax_candidate(const nir_tex_instr *tex)
{
   switch (tex->op) {
   case nir_texop_tex:
   case nir_texop_txb:
   case nir_texop_txl:
   case nir_texop_txd:
      break;
   default:
      return false;
   }

   if (tex->is_shadow)
      return false;

   /* Real bindless sampler handles cannot be indexed in the per-stage table. */
   if (nir_tex_instr_src_index(tex, nir_tex_src_sampler_handle) >= 0)
      return false;

   switch (tex->sampler_dim) {
   case GLSL_SAMPLER_DIM_1D:
   case GLSL_SAMPLER_DIM_2D:
   case GLSL_SAMPLER_DIM_3D:
   case GLSL_SAMPLER_DIM_CUBE:
   case GLSL_SAMPLER_DIM_RECT:
   case GLSL_SAMPLER_DIM_EXTERNAL:
      return true;
   default:
      return false;
   }
}

static unsigned
spatial_coord_components(const nir_tex_instr *tex)
{
   switch (tex->sampler_dim) {
   case GLSL_SAMPLER_DIM_1D:
      return 1;
   case GLSL_SAMPLER_DIM_2D:
   case GLSL_SAMPLER_DIM_RECT:
   case GLSL_SAMPLER_DIM_EXTERNAL:
      return 2;
   case GLSL_SAMPLER_DIM_3D:
   case GLSL_SAMPLER_DIM_CUBE:
      return 3;
   default:
      UNREACHABLE("unexpected sampler dim");
   }
}

static unsigned
copy_tex_binding_srcs(const nir_tex_instr *orig, nir_tex_instr *dst,
                      unsigned src_idx)
{
   dst->texture_index = orig->texture_index;
   dst->texture_non_uniform = orig->texture_non_uniform;

   const int h_idx = nir_tex_instr_src_index(orig, nir_tex_src_texture_handle);
   if (h_idx >= 0) {
      dst->src[src_idx++] = nir_tex_src_for_ssa(nir_tex_src_texture_handle,
                                                orig->src[h_idx].src.ssa);
      return src_idx;
   }

   const int o_idx = nir_tex_instr_src_index(orig, nir_tex_src_texture_offset);
   if (o_idx >= 0) {
      dst->src[src_idx++] = nir_tex_src_for_ssa(nir_tex_src_texture_offset,
                                                orig->src[o_idx].src.ssa);
   }
   return src_idx;
}

static unsigned
count_tex_binding_srcs(const nir_tex_instr *orig)
{
   if (nir_tex_instr_src_index(orig, nir_tex_src_texture_handle) >= 0 ||
       nir_tex_instr_src_index(orig, nir_tex_src_texture_offset) >= 0)
      return 1;
   return 0;
}

static nir_def *
build_query_levels(nir_builder *b, const nir_tex_instr *orig)
{
   const unsigned extra = count_tex_binding_srcs(orig);
   nir_tex_instr *ql = nir_tex_instr_create(b->shader, extra);
   ql->op = nir_texop_query_levels;
   ql->sampler_dim = orig->sampler_dim;
   ql->is_array = orig->is_array;
   ql->dest_type = nir_type_int32;
   copy_tex_binding_srcs(orig, ql, 0);
   nir_def_init(&ql->instr, &ql->def, 1, 32);
   nir_builder_instr_insert(b, &ql->instr);
   return &ql->def;
}

static nir_def *
build_txs(nir_builder *b, const nir_tex_instr *orig, nir_def *level_i)
{
   const unsigned extra = count_tex_binding_srcs(orig);
   nir_tex_instr *txs = nir_tex_instr_create(b->shader, 1 + extra);
   txs->op = nir_texop_txs;
   txs->sampler_dim = orig->sampler_dim;
   txs->is_array = orig->is_array;
   txs->dest_type = nir_type_int32;
   unsigned s = copy_tex_binding_srcs(orig, txs, 0);
   txs->src[s++] = nir_tex_src_for_ssa(nir_tex_src_lod, level_i);
   nir_def_init(&txs->instr, &txs->def, nir_tex_instr_dest_size(txs), 32);
   nir_builder_instr_insert(b, &txs->instr);
   return &txs->def;
}

static nir_def *
reduce_pair(nir_builder *b, nir_def *a, nir_def *c, nir_def *is_max,
            nir_alu_type dest_type, bool is_sparse)
{
   const nir_alu_type base = nir_alu_type_get_base_type(dest_type);
   nir_def *da = is_sparse ? nir_trim_vector(b, a, a->num_components - 1) : a;
   nir_def *dc = is_sparse ? nir_trim_vector(b, c, c->num_components - 1) : c;
   nir_def *lo, *hi;
   switch (base) {
   case nir_type_float:
      lo = nir_fmin(b, da, dc);
      hi = nir_fmax(b, da, dc);
      break;
   case nir_type_int:
      lo = nir_imin(b, da, dc);
      hi = nir_imax(b, da, dc);
      break;
   case nir_type_uint:
      lo = nir_umin(b, da, dc);
      hi = nir_umax(b, da, dc);
      break;
   default:
      UNREACHABLE("unexpected tex dest type");
   }

   nir_def *res = nir_bcsel(b, is_max, hi, lo);
   if (is_sparse) {
      const unsigned ridx = a->num_components - 1;
      nir_def *r = nir_ior(b, nir_channel(b, a, ridx), nir_channel(b, c, ridx));
      nir_def *comps[NIR_MAX_VEC_COMPONENTS];
      for (unsigned i = 0; i < ridx; ++i)
         comps[i] = nir_channel(b, res, i);
      comps[ridx] = r;
      res = nir_vec(b, comps, a->num_components);
   }
   return res;
}

struct minmax_tap_ctx {
   const nir_tex_instr *orig;
   bool border_active;
   bool wide_native_handle;
   nir_def *point_sampler_handle;
   nir_def *point_clamp_0_handle;
   nir_def *has_custom_border;
   nir_def *custom_border;
   nir_def *is_max;
   nir_def *pixel_coords;
   nir_def *seamful_cube;
   nir_def *array_layer;
};

static nir_def *
emit_raw_txl(nir_builder *b, const struct minmax_tap_ctx *ctx,
             nir_def *coord, nir_def *level_f, nir_def *sampler_handle,
             nir_def *offset)
{
   const nir_tex_instr *orig = ctx->orig;
   const unsigned extra = count_tex_binding_srcs(orig);
   const unsigned num_srcs = 3 + extra + (offset ? 1 : 0);
   nir_tex_instr *tap = nir_tex_instr_create(b->shader, num_srcs);
   tap->op = nir_texop_txl;
   tap->sampler_dim = orig->sampler_dim;
   tap->is_array = orig->is_array;
   tap->is_sparse = orig->is_sparse;
   tap->coord_components = orig->coord_components;
   tap->dest_type = orig->dest_type;
   tap->sampler_non_uniform = orig->sampler_non_uniform;
   tap->backend_flags = AGX_TEXTURE_FLAG_MINMAX_TAP;

   unsigned s = copy_tex_binding_srcs(orig, tap, 0);
   tap->src[s++] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
   tap->src[s++] = nir_tex_src_for_ssa(nir_tex_src_lod, level_f);
   tap->src[s++] =
      nir_tex_src_for_ssa(nir_tex_src_sampler_handle, sampler_handle);
   if (offset)
      tap->src[s++] = nir_tex_src_for_ssa(nir_tex_src_offset, offset);

   nir_def_init(&tap->instr, &tap->def, orig->def.num_components,
                orig->def.bit_size);
   nir_builder_instr_insert(b, &tap->instr);
   return &tap->def;
}

static nir_def *
emit_point_tap(nir_builder *b, const struct minmax_tap_ctx *ctx,
               nir_def *spatial_coord, nir_def *level_f, nir_def *offset)
{
   nir_def *coord = spatial_coord;
   if (ctx->array_layer) {
      const unsigned n = spatial_coord->num_components;
      nir_def *comps[4];
      for (unsigned i = 0; i < n; ++i)
         comps[i] = nir_channel(b, spatial_coord, i);
      comps[n] = ctx->array_layer;
      coord = nir_vec(b, comps, n + 1);
   }

   nir_def *t1 =
      emit_raw_txl(b, ctx, coord, level_f, ctx->point_sampler_handle, offset);
   if (!ctx->border_active)
      return t1;

   nir_if *bif = nir_push_if(b, ctx->has_custom_border);
   nir_def *t0 =
      emit_raw_txl(b, ctx, coord, level_f, ctx->point_clamp_0_handle, offset);

   const unsigned data_comps =
      ctx->orig->is_sparse ? t1->num_components - 1 : t1->num_components;
   nir_def *border = nir_trim_vector(b, ctx->custom_border, data_comps);
   if (t1->bit_size != 32) {
      if (nir_alu_type_get_base_type(ctx->orig->dest_type) == nir_type_float)
         border = nir_f2fN(b, border, t1->bit_size);
      else
         border = nir_u2uN(b, border, t1->bit_size);
   }

   nir_def *d0 = ctx->orig->is_sparse ? nir_trim_vector(b, t0, data_comps) : t0;
   nir_def *d1 = ctx->orig->is_sparse ? nir_trim_vector(b, t1, data_comps) : t1;
   nir_def *replaced = nir_bcsel(b, nir_ieq(b, d0, d1), d0, border);
   if (ctx->orig->is_sparse) {
      nir_def *comps[NIR_MAX_VEC_COMPONENTS];
      for (unsigned i = 0; i < data_comps; ++i)
         comps[i] = nir_channel(b, replaced, i);
      comps[data_comps] = nir_channel(b, t1, data_comps);
      replaced = nir_vec(b, comps, t1->num_components);
   }
   nir_pop_if(b, bif);
   return nir_if_phi(b, replaced, t1);
}

static void
linear_axis_centers(nir_builder *b, nir_def *coord, nir_def *size_f,
                    nir_def *pixel_coords, nir_def **c0_out, nir_def **c1_out)
{
   nir_def *scale = nir_bcsel(b, pixel_coords, nir_imm_float(b, 1.0f), size_f);
   nir_def *inv_scale =
      nir_bcsel(b, pixel_coords, nir_imm_float(b, 1.0f), nir_frcp(b, size_f));

   nir_def *u = nir_fmul(b, coord, scale);
   nir_def *u_shifted = nir_fadd_imm(b, u, -0.5f);
   nir_def *i0 = nir_ffloor(b, u_shifted);
   nir_def *alpha = nir_fsub(b, u_shifted, i0);

   nir_def *c0_raw = nir_fmul(b, nir_fadd_imm(b, i0, 0.5f), inv_scale);
   nir_def *c1_raw = nir_fmul(b, nir_fadd_imm(b, i0, 1.5f), inv_scale);

   /* Exclude zero-weight texels from min/max reduction. */
   *c0_out = nir_bcsel(b, nir_feq_imm(b, alpha, 1.0f), c1_raw, c0_raw);
   *c1_out = nir_bcsel(b, nir_feq_imm(b, alpha, 0.0f), c0_raw, c1_raw);
}

static nir_def *
unproject_cube_dir(nir_builder *b, nir_def *s, nir_def *t,
                   nir_def *major_x, nir_def *major_y, nir_def *ma_neg)
{
   nir_def *u_ndc = nir_fadd_imm(b, nir_fmul_imm(b, s, 2.0f), -1.0f);
   nir_def *v_ndc = nir_fadd_imm(b, nir_fmul_imm(b, t, 2.0f), -1.0f);
   nir_def *neg_u = nir_fneg(b, u_ndc);
   nir_def *neg_v = nir_fneg(b, v_ndc);
   nir_def *ma_sign =
      nir_bcsel(b, ma_neg, nir_imm_float(b, -1.0f), nir_imm_float(b, 1.0f));

   nir_def *dir_x = nir_vec3(b, ma_sign, neg_v,
                             nir_bcsel(b, ma_neg, u_ndc, neg_u));
   nir_def *dir_y = nir_vec3(b, u_ndc, ma_sign,
                             nir_bcsel(b, ma_neg, neg_v, v_ndc));
   nir_def *dir_z = nir_vec3(b, nir_bcsel(b, ma_neg, neg_u, u_ndc), neg_v,
                             ma_sign);

   return nir_bcsel(b, major_x, dir_x, nir_bcsel(b, major_y, dir_y, dir_z));
}

static nir_def *
minify_extent(nir_builder *b, nir_def *size0_i, nir_def *level_i,
              unsigned comps)
{
   nir_def *res[3];
   for (unsigned i = 0; i < comps; ++i) {
      nir_def *s = nir_channel(b, size0_i, i);
      nir_def *m = nir_umax_imm(b, nir_ushr(b, s, level_i), 1);
      res[i] = nir_bcsel(b, nir_ieq_imm(b, s, 0), nir_imm_int(b, 0), m);
   }
   return nir_vec(b, res, comps);
}

static nir_def *
sample_level_minmax_linear(nir_builder *b, const struct minmax_tap_ctx *ctx,
                           nir_def *spatial_coord, nir_def *offset_src,
                           nir_def *level_i, nir_def *size0_i)
{
   nir_def *level_f = nir_i2f32(b, level_i);

   nir_def *size_f = NULL;
   if (ctx->orig->sampler_dim != GLSL_SAMPLER_DIM_RECT) {
      nir_def *size_i;
      if (size0_i) {
         const unsigned size_comps =
            ctx->orig->sampler_dim == GLSL_SAMPLER_DIM_CUBE
               ? 1
               : spatial_coord->num_components;
         size_i = minify_extent(b, size0_i, level_i, size_comps);
      } else {
         size_i = build_txs(b, ctx->orig, level_i);
      }
      size_f = nir_i2f32(b, size_i);
   }

   nir_def *taps[8];
   unsigned num_taps;

   if (ctx->orig->sampler_dim == GLSL_SAMPLER_DIM_CUBE) {
      nir_def *rx = nir_channel(b, spatial_coord, 0);
      nir_def *ry = nir_channel(b, spatial_coord, 1);
      nir_def *rz = nir_channel(b, spatial_coord, 2);
      nir_def *ax = nir_fabs(b, rx);
      nir_def *ay = nir_fabs(b, ry);
      nir_def *az = nir_fabs(b, rz);

      nir_def *major_x = nir_iand(b, nir_fge(b, ax, ay), nir_fge(b, ax, az));
      nir_def *major_y = nir_iand(b, nir_inot(b, major_x), nir_fge(b, ay, az));

      nir_def *ma_val =
         nir_bcsel(b, major_x, rx, nir_bcsel(b, major_y, ry, rz));
      nir_def *ma_neg = nir_flt_imm(b, ma_val, 0.0f);
      nir_def *ma_abs = nir_fabs(b, ma_val);

      nir_def *sc_x = nir_bcsel(b, ma_neg, rz, nir_fneg(b, rz));
      nir_def *sc_z = nir_bcsel(b, ma_neg, nir_fneg(b, rx), rx);
      nir_def *sc =
         nir_bcsel(b, major_x, sc_x, nir_bcsel(b, major_y, rx, sc_z));

      nir_def *tc_y = nir_bcsel(b, ma_neg, nir_fneg(b, rz), rz);
      nir_def *tc = nir_bcsel(b, major_y, tc_y, nir_fneg(b, ry));

      nir_def *inv_ma = nir_frcp(b, ma_abs);
      nir_def *s =
         nir_fadd_imm(b, nir_fmul_imm(b, nir_fmul(b, sc, inv_ma), 0.5f), 0.5f);
      nir_def *t =
         nir_fadd_imm(b, nir_fmul_imm(b, nir_fmul(b, tc, inv_ma), 0.5f), 0.5f);

      nir_def *face_size = nir_channel(b, size_f, 0);
      nir_def *inv_face = nir_frcp(b, face_size);
      nir_def *sc_c[2], *tc_c[2];
      linear_axis_centers(b, s, face_size, nir_imm_false(b), &sc_c[0],
                          &sc_c[1]);
      linear_axis_centers(b, t, face_size, nir_imm_false(b), &tc_c[0],
                          &tc_c[1]);

      nir_def *lo = nir_fmul_imm(b, inv_face, 0.5f);
      nir_def *hi = nir_fsub(b, nir_imm_float(b, 1.0f), lo);
      for (unsigned i = 0; i < 2; ++i) {
         sc_c[i] = nir_bcsel(b, ctx->seamful_cube,
                             nir_fclamp(b, sc_c[i], lo, hi), sc_c[i]);
         tc_c[i] = nir_bcsel(b, ctx->seamful_cube,
                             nir_fclamp(b, tc_c[i], lo, hi), tc_c[i]);
      }

      num_taps = 4;
      for (unsigned i = 0; i < num_taps; ++i) {
         taps[i] = unproject_cube_dir(b, sc_c[i & 1], tc_c[i >> 1], major_x,
                                      major_y, ma_neg);
      }
   } else {
      const unsigned comps = spatial_coord->num_components;
      nir_def *c[2][3];
      for (unsigned i = 0; i < comps; ++i) {
         nir_def *coord = nir_channel(b, spatial_coord, i);
         nir_def *axis_size =
            size_f ? nir_channel(b, size_f, i) : nir_imm_float(b, 1.0f);
         linear_axis_centers(b, coord, axis_size, ctx->pixel_coords, &c[0][i],
                             &c[1][i]);
      }

      num_taps = 1u << comps;
      for (unsigned i = 0; i < num_taps; ++i) {
         nir_def *tap[3];
         for (unsigned j = 0; j < comps; ++j)
            tap[j] = c[(i >> j) & 1][j];
         taps[i] = nir_vec(b, tap, comps);
      }
   }

   unsigned depth = 0;
   for (unsigned i = 0; i < num_taps; ++i) {
      taps[depth++] = emit_point_tap(b, ctx, taps[i], level_f, offset_src);
      for (unsigned n = i + 1; !(n & 1); n >>= 1) {
         --depth;
         taps[depth - 1] =
            reduce_pair(b, taps[depth - 1], taps[depth], ctx->is_max,
                        ctx->orig->dest_type, ctx->orig->is_sparse);
      }
   }
   assert(depth == 1);
   return taps[0];
}

static nir_def *
compute_lambda_from_grad(nir_builder *b, const nir_tex_instr *tex,
                         nir_def *spatial_coord, nir_def *dx, nir_def *dy,
                         nir_def *size0_f)
{
   if (tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE) {
      nir_def *abs_p = nir_fabs(b, spatial_coord);
      nir_def *abs_x = nir_channel(b, abs_p, 0);
      nir_def *abs_y = nir_channel(b, abs_p, 1);
      nir_def *abs_z = nir_channel(b, abs_p, 2);
      nir_def *cond_z = nir_fge(b, abs_z, nir_fmax(b, abs_x, abs_y));
      nir_def *cond_y = nir_fge(b, abs_y, nir_fmax(b, abs_x, abs_z));
      const unsigned yzx[3] = {1, 2, 0};
      const unsigned xzy[3] = {0, 2, 1};
      nir_def *q = nir_bcsel(b, cond_z, spatial_coord,
                             nir_bcsel(b, cond_y,
                                       nir_swizzle(b, spatial_coord, xzy, 3),
                                       nir_swizzle(b, spatial_coord, yzx, 3)));
      nir_def *dqdx = nir_bcsel(b, cond_z, dx,
                                nir_bcsel(b, cond_y, nir_swizzle(b, dx, xzy, 3),
                                          nir_swizzle(b, dx, yzx, 3)));
      nir_def *dqdy = nir_bcsel(b, cond_z, dy,
                                nir_bcsel(b, cond_y, nir_swizzle(b, dy, xzy, 3),
                                          nir_swizzle(b, dy, yzx, 3)));
      nir_def *recip = nir_frcp(b, nir_channel(b, q, 2));
      nir_def *qxy = nir_trim_vector(b, q, 2);
      nir_def *fdx = nir_fmul(
         b, recip,
         nir_fsub(b, nir_trim_vector(b, dqdx, 2),
                  nir_fmul(b, qxy, nir_fmul(b, nir_channel(b, dqdx, 2), recip))));
      nir_def *fdy = nir_fmul(
         b, recip,
         nir_fsub(b, nir_trim_vector(b, dqdy, 2),
                  nir_fmul(b, qxy, nir_fmul(b, nir_channel(b, dqdy, 2), recip))));
      nir_def *m = nir_fmax(b, nir_fdot(b, fdx, fdx), nir_fdot(b, fdy, fdy));
      nir_def *l = nir_channel(b, size0_f, 0);
      return nir_fadd_imm(
         b, nir_fmul_imm(b, nir_flog2(b, nir_fmul(b, nir_fmul(b, l, l), m)), 0.5f),
         -1.0f);
   }

   const unsigned comps = spatial_coord->num_components;
   nir_def *s = nir_trim_vector(b, size0_f, comps);
   nir_def *sx = nir_fmul(b, dx, s);
   nir_def *sy = nir_fmul(b, dy, s);
   nir_def *rho2 = nir_fmax(b, nir_fdot(b, sx, sx), nir_fdot(b, sy, sy));
   return nir_fmul_imm(b, nir_flog2(b, rho2), 0.5f);
}

static nir_def *
emit_minmax_sample(nir_builder *b, const nir_tex_instr *tex,
                   bool border_active, bool wide_native_handle,
                   bool defer_implicit_deriv, nir_def *samp_index,
                   nir_def *info, nir_def *red_mode, nir_def *coord_src,
                   nir_def *offset_src, nir_def *lod_src, nir_def *bias_src,
                   nir_def *ddx_src, nir_def *ddy_src, nir_def *min_lod_src)
{
   nir_def *flags = nir_channel(b, info, 0);
   nir_def *min_lod = nir_channel(b, info, 1);
   nir_def *max_lod = nir_channel(b, info, 2);
   nir_def *handles = nir_channel(b, info, 3);

   nir_def *mag_nearest =
      nir_ine_imm(b, nir_iand_imm(b, flags, AGX_MINMAX_FLAG_MAG_NEAREST), 0);
   nir_def *min_nearest =
      nir_ine_imm(b, nir_iand_imm(b, flags, AGX_MINMAX_FLAG_MIN_NEAREST), 0);
   nir_def *mip_linear =
      nir_ine_imm(b, nir_iand_imm(b, flags, AGX_MINMAX_FLAG_MIP_LINEAR), 0);
   nir_def *mip_none =
      nir_ine_imm(b, nir_iand_imm(b, flags, AGX_MINMAX_FLAG_MIP_NONE), 0);
   nir_def *pixel_coords =
      tex->sampler_dim == GLSL_SAMPLER_DIM_RECT
         ? nir_imm_true(b)
         : nir_ine_imm(b, nir_iand_imm(b, flags, AGX_MINMAX_FLAG_PIXEL_COORDS),
                       0);
   nir_def *seamful_cube =
      nir_ine_imm(b, nir_iand_imm(b, flags, AGX_MINMAX_FLAG_SEAMFUL_CUBE), 0);
   nir_def *has_custom_border =
      nir_ine_imm(b, nir_iand_imm(b, flags, AGX_MINMAX_FLAG_HAS_CUSTOM_BORDER),
                  0);

   nir_def *pt_handle = nir_u2u16(b, nir_iand_imm(b, handles, 0xffff));
   nir_def *clamp_handle = nir_u2u16(b, nir_ushr_imm(b, handles, 16));
   if (wide_native_handle) {
      pt_handle = nir_u2u64(b, pt_handle);
      clamp_handle = nir_u2u64(b, clamp_handle);
   }

   nir_def *custom_border = NULL;
   if (border_active) {
      struct agx_stage_uniforms *s = NULL;
      custom_border = load_stage_array(
         b, samp_index, 4, 32, (uintptr_t)&s->custom_border,
         sizeof(s->custom_border[0]), 4, PIPE_MAX_SAMPLERS);
   }

   nir_def *coord_f32 =
      coord_src->bit_size == 32 ? coord_src : nir_f2f32(b, coord_src);
   const unsigned spatial_comps = spatial_coord_components(tex);
   nir_def *spatial_coord = nir_trim_vector(b, coord_f32, spatial_comps);
   nir_def *array_layer =
      tex->is_array ? nir_channel(b, coord_f32, spatial_comps) : NULL;

   if (defer_implicit_deriv) {
      ddx_src = nir_ddx(b, spatial_coord);
      ddy_src = nir_ddy(b, spatial_coord);
   }

   nir_def *size0_i = NULL;
   nir_def *lambda;
   if (tex->sampler_dim == GLSL_SAMPLER_DIM_RECT) {
      lambda = nir_imm_float(b, 0.0f);
   } else if (tex->op == nir_texop_txl) {
      lambda = nir_f2f32(b, lod_src);
   } else if (tex->op == nir_texop_txd) {
      size0_i = build_txs(b, tex, nir_imm_int(b, 0));
      lambda = compute_lambda_from_grad(b, tex, spatial_coord,
                                        nir_f2f32(b, ddx_src),
                                        nir_f2f32(b, ddy_src),
                                        nir_i2f32(b, size0_i));
      if (!(tex->backend_flags & AGX_TEXTURE_FLAG_LOD_BIAS_APPLIED)) {
         struct agx_stage_uniforms *s = NULL;
         nir_def *bias16 = load_stage_array(
            b, samp_index, 1, 16, (uintptr_t)&s->lod_bias,
            sizeof(s->lod_bias[0]), 2, PIPE_MAX_SAMPLERS);
         lambda = nir_fadd(b, lambda, nir_f2f32(b, bias16));
      }
   } else {
      if (ddx_src && ddy_src) {
         size0_i = build_txs(b, tex, nir_imm_int(b, 0));
         lambda = compute_lambda_from_grad(b, tex, spatial_coord, ddx_src,
                                           ddy_src, nir_i2f32(b, size0_i));
      } else {
         lambda = nir_imm_float(b, 0.0f);
      }
      if (bias_src)
         lambda = nir_fadd(b, lambda, nir_f2f32(b, bias_src));
   }
   lambda = nir_bcsel(b, pixel_coords, nir_imm_float(b, 0.0f), lambda);

   nir_def *clamped = nir_fclamp(b, lambda, min_lod, max_lod);
   if (min_lod_src)
      clamped = nir_fmax(b, clamped, nir_f2f32(b, min_lod_src));

   nir_def *is_mag = nir_fle_imm(b, clamped, 0.0f);
   nir_def *use_nearest = nir_bcsel(b, is_mag, mag_nearest, min_nearest);

   nir_def *max_level_i;
   if (tex->sampler_dim == GLSL_SAMPLER_DIM_RECT) {
      max_level_i = nir_imm_int(b, 0);
   } else {
      nir_def *levels = build_query_levels(b, tex);
      max_level_i =
         nir_imax(b, nir_iadd_imm(b, levels, -1), nir_imm_int(b, 0));
   }
   nir_def *max_level_f = nir_i2f32(b, max_level_i);
   nir_def *no_mip = nir_ior(b, pixel_coords, mip_none);
   nir_def *dl = nir_bcsel(
      b, no_mip, nir_imm_float(b, 0.0f),
      nir_fclamp(b, clamped, nir_imm_float(b, 0.0f), max_level_f));
   nir_def *is_mip_linear = nir_iand(b, nir_inot(b, no_mip), mip_linear);

   struct minmax_tap_ctx ctx = {
      .orig = tex,
      .border_active = border_active,
      .wide_native_handle = wide_native_handle,
      .point_sampler_handle = pt_handle,
      .point_clamp_0_handle = clamp_handle,
      .has_custom_border = has_custom_border,
      .custom_border = custom_border,
      .is_max = nir_ieq_imm(b, red_mode, 2),
      .pixel_coords = pixel_coords,
      .seamful_cube = seamful_cube,
      .array_layer = array_layer,
   };

   nir_def *floor_f = nir_ffloor(b, dl);
   nir_def *nearest_f =
      nir_fadd_imm(b, nir_fceil(b, nir_fadd_imm(b, dl, 0.5f)), -1.0f);
   nir_def *level_i = nir_iclamp(
      b, nir_f2i32(b, nir_bcsel(b, is_mip_linear, floor_f, nearest_f)),
      nir_imm_int(b, 0), max_level_i);
   nir_def *need_next_level =
      tex->sampler_dim == GLSL_SAMPLER_DIM_RECT
         ? NULL
         : nir_iand(b, is_mip_linear, nir_fneu(b, dl, floor_f));

   nir_if *near_if = nir_push_if(b, use_nearest);
   nir_def *level_f = nir_i2f32(b, level_i);
   nir_def *near_res =
      emit_point_tap(b, &ctx, spatial_coord, level_f, offset_src);
   if (need_next_level) {
      nir_if *mip_if = nir_push_if(b, need_next_level);
      nir_def *next = emit_point_tap(b, &ctx, spatial_coord,
                                     nir_fadd_imm(b, level_f, 1.0f),
                                     offset_src);
      nir_def *both = reduce_pair(b, near_res, next, ctx.is_max, tex->dest_type,
                                  tex->is_sparse);
      nir_pop_if(b, mip_if);
      near_res = nir_if_phi(b, both, near_res);
   }

   nir_push_else(b, near_if);
   nir_def *lin_res = sample_level_minmax_linear(
      b, &ctx, spatial_coord, offset_src, level_i, size0_i);
   if (need_next_level) {
      nir_if *mip_if = nir_push_if(b, need_next_level);
      nir_def *next = sample_level_minmax_linear(
         b, &ctx, spatial_coord, offset_src, nir_iadd_imm(b, level_i, 1), NULL);
      nir_def *both = reduce_pair(b, lin_res, next, ctx.is_max, tex->dest_type,
                                  tex->is_sparse);
      nir_pop_if(b, mip_if);
      lin_res = nir_if_phi(b, both, lin_res);
   }
   nir_pop_if(b, near_if);

   return nir_if_phi(b, near_res, lin_res);
}

bool
agx_nir_lower_sampler_minmax(nir_shader *nir, bool border_active,
                             bool wide_native_handle)
{
   bool progress = false;
   const bool can_implicit_deriv =
      nir->info.stage == MESA_SHADER_FRAGMENT ||
      (nir->info.stage == MESA_SHADER_COMPUTE &&
       nir->info.derivative_group != DERIVATIVE_GROUP_NONE);

   nir_foreach_function_impl(impl, nir) {
      struct util_dynarray candidates = UTIL_DYNARRAY_INIT;
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_tex &&
                tex_is_minmax_candidate(nir_instr_as_tex(instr))) {
               nir_tex_instr *tex = nir_instr_as_tex(instr);
               util_dynarray_append(&candidates, tex);
            }
         }
      }

      if (!candidates.size) {
         util_dynarray_fini(&candidates);
         continue;
      }

      nir_builder b = nir_builder_create(impl);
      bool impl_progress = false;

      util_dynarray_foreach(&candidates, nir_tex_instr *, it) {
         nir_tex_instr *tex = *it;
         const int coord_idx = nir_tex_instr_src_index(tex, nir_tex_src_coord);
         if (coord_idx < 0)
            continue;

         nir_def *coord_src = tex->src[coord_idx].src.ssa;
         const int off_idx = nir_tex_instr_src_index(tex, nir_tex_src_offset);
         const int lod_idx = nir_tex_instr_src_index(tex, nir_tex_src_lod);
         const int bias_idx = nir_tex_instr_src_index(tex, nir_tex_src_bias);
         const int ddx_idx = nir_tex_instr_src_index(tex, nir_tex_src_ddx);
         const int ddy_idx = nir_tex_instr_src_index(tex, nir_tex_src_ddy);
         const int min_lod_idx =
            nir_tex_instr_src_index(tex, nir_tex_src_min_lod);
         const int samp_off_idx =
            nir_tex_instr_src_index(tex, nir_tex_src_sampler_offset);

         nir_def *offset_src = off_idx >= 0 ? tex->src[off_idx].src.ssa : NULL;
         nir_def *lod_src = lod_idx >= 0 ? tex->src[lod_idx].src.ssa : NULL;
         nir_def *bias_src = bias_idx >= 0 ? tex->src[bias_idx].src.ssa : NULL;
         nir_def *ddx_src = ddx_idx >= 0 ? tex->src[ddx_idx].src.ssa : NULL;
         nir_def *ddy_src = ddy_idx >= 0 ? tex->src[ddy_idx].src.ssa : NULL;
         nir_def *min_lod_src =
            min_lod_idx >= 0 ? tex->src[min_lod_idx].src.ssa : NULL;

         b.cursor = nir_before_instr(&tex->instr);

         nir_def *samp_index =
            samp_off_idx >= 0
               ? add_base_index_u32(&b, tex->src[samp_off_idx].src.ssa,
                                    tex->sampler_index)
               : nir_imm_int(&b, tex->sampler_index);

         struct agx_stage_uniforms *s = NULL;
         nir_def *info = load_stage_array(
            &b, samp_index, 4, 32, (uintptr_t)&s->minmax_sampler,
            sizeof(s->minmax_sampler[0]), 4, PIPE_MAX_SAMPLERS);
         nir_def *red_mode =
            nir_iand_imm(&b, nir_channel(&b, info, 0), AGX_MINMAX_FLAG_MODE_MASK);
         nir_def *is_minmax = nir_ine_imm(&b, red_mode, 0);

         const bool implicit_deriv =
            (tex->op == nir_texop_tex || tex->op == nir_texop_txb) &&
            tex->sampler_dim != GLSL_SAMPLER_DIM_RECT && can_implicit_deriv;
         const bool sampler_uniform =
            samp_off_idx < 0 && !tex->sampler_non_uniform;
         const bool defer_implicit_deriv = implicit_deriv && sampler_uniform;

         if (implicit_deriv && !defer_implicit_deriv) {
            nir_def *coord_f32 =
               coord_src->bit_size == 32 ? coord_src : nir_f2f32(&b, coord_src);
            nir_def *spatial =
               nir_trim_vector(&b, coord_f32, spatial_coord_components(tex));
            ddx_src = nir_ddx(&b, spatial);
            ddy_src = nir_ddy(&b, spatial);
         }

         nir_if *nif = nir_push_if(&b, is_minmax);
         nir_def *minmax_res = emit_minmax_sample(
            &b, tex, border_active, wide_native_handle, defer_implicit_deriv,
            samp_index, info, red_mode, coord_src, offset_src, lod_src,
            bias_src, ddx_src, ddy_src, min_lod_src);
         nir_push_else(&b, nif);
         nir_instr_remove(&tex->instr);
         nir_builder_instr_insert(&b, &tex->instr);
         nir_pop_if(&b, nif);

         nir_def *orig_def = &tex->def;
         nir_def *phi = nir_if_phi(&b, minmax_res, orig_def);
         nir_foreach_use_including_if_safe(use_src, orig_def) {
            if (!nir_src_is_if(use_src) &&
                nir_src_use_instr(use_src) == nir_def_instr(phi))
               continue;
            nir_src_rewrite(use_src, phi);
         }

         impl_progress = true;
      }

      util_dynarray_fini(&candidates);
      progress |= nir_progress(impl_progress, impl, nir_metadata_none);
   }

   return progress;
}

static bool
clear_minmax_tap_flag(UNUSED nir_builder *b, nir_tex_instr *tex,
                      UNUSED void *data)
{
   if (!(tex->backend_flags & AGX_TEXTURE_FLAG_MINMAX_TAP))
      return false;

   tex->backend_flags &= ~AGX_TEXTURE_FLAG_MINMAX_TAP;
   return true;
}

void
agx_nir_clear_minmax_tap_flags(nir_shader *nir)
{
   nir_shader_tex_pass(nir, clear_minmax_tap_flag, nir_metadata_all, NULL);
}
