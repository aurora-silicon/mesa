/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <vector>
#include <gtest/gtest.h>

#include "compiler/nir/nir_builder.h"
#include "agx_test.h"
extern "C" {
#include "agx_compiler.h"
#include "agx_nir.h"
}

namespace {

static uint32_t
f2u(float f)
{
   uint32_t u;
   std::memcpy(&u, &f, sizeof(u));
   return u;
}

static float
u2f(uint32_t u)
{
   float f;
   std::memcpy(&f, &u, sizeof(f));
   return f;
}

static void
set_fp_ctrl(nir_def *d, unsigned ctrl)
{
   nir_instr *instr = nir_def_instr(d);
   assert(instr->type == nir_instr_type_alu);
   nir_instr_as_alu(instr)->fp_math_ctrl = ctrl;
}

static nir_def *
emit_load_input_smooth(nir_builder *b, unsigned num_components,
                       unsigned location, int base)
{
   nir_def *bary = nir_load_barycentric_pixel(b, 32, INTERP_MODE_SMOOTH);
   nir_def *res = nir_load_interpolated_input(
      b, num_components, 32, bary, nir_imm_int(b, 0),
      .base = base, .dest_type = nir_type_float32,
      .io_semantics = { .location = location, .num_slots = 1 });
   b->shader->info.inputs_read |= BITFIELD64_BIT(location);
   return res;
}

static nir_def *
emit_load_flat_coeff(nir_builder *b, unsigned location)
{
   nir_def *res = nir_load_coefficients_agx(
      b, nir_imm_int(b, 0),
      .io_semantics = { .location = location, .num_slots = 1 },
      .interp_mode = INTERP_MODE_FLAT);
   b->shader->info.inputs_read |= BITFIELD64_BIT(location);
   return res;
}

static nir_def *
emit_tex_2d_array_backend1(nir_builder *b, nir_texop op, nir_def *coord3,
                           nir_def *lod, nir_def *comparator, bool is_shadow,
                           unsigned tex_idx)
{
   unsigned num_srcs = 1;
   if (op == nir_texop_txl)
      num_srcs++;
   if (is_shadow)
      num_srcs++;

   nir_tex_instr *tex = nir_tex_instr_create(b->shader, num_srcs);
   tex->op = op;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->is_array = true;
   tex->is_shadow = is_shadow;
   tex->is_new_style_shadow = is_shadow;
   tex->dest_type = nir_type_float32;
   tex->coord_components = 3;
   tex->texture_index = tex_idx;
   tex->sampler_index = tex_idx;

   unsigned s = 0;
   tex->src[s++] = nir_tex_src_for_ssa(nir_tex_src_backend1, coord3);
   if (op == nir_texop_txl)
      tex->src[s++] = nir_tex_src_for_ssa(nir_tex_src_lod, lod);
   if (is_shadow)
      tex->src[s++] = nir_tex_src_for_ssa(nir_tex_src_comparator, comparator);

   nir_def_init(&tex->instr, &tex->def, is_shadow ? 1 : 4, 32);
   nir_builder_instr_insert(b, &tex->instr);
   return &tex->def;
}

static nir_def *
emit_tex_2d_simple(nir_builder *b, nir_texop op, nir_def *coord2, nir_def *lod,
                   unsigned tex_idx)
{
   unsigned num_srcs = op == nir_texop_txl ? 2 : 1;
   nir_tex_instr *tex = nir_tex_instr_create(b->shader, num_srcs);
   tex->op = op;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->dest_type = nir_type_float32;
   tex->coord_components = 2;
   tex->texture_index = tex_idx;
   tex->sampler_index = tex_idx;

   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, coord2);
   if (op == nir_texop_txl)
      tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, lod);

   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(b, &tex->instr);
   return &tex->def;
}

static unsigned
count_top_level_ifs(nir_shader *s)
{
   unsigned n = 0;
   nir_function_impl *impl = nir_shader_get_entrypoint(s);
   foreach_list_typed(nir_cf_node, node, node, &impl->body) {
      if (node->type == nir_cf_node_if)
         n++;
   }
   return n;
}

static unsigned
count_top_level_tex(nir_shader *s)
{
   unsigned n = 0;
   nir_function_impl *impl = nir_shader_get_entrypoint(s);
   foreach_list_typed(nir_cf_node, node, node, &impl->body) {
      if (node->type != nir_cf_node_block)
         continue;
      nir_foreach_instr(instr, nir_cf_node_as_block(node)) {
         if (instr->type == nir_instr_type_tex)
            n++;
      }
   }
   return n;
}

static unsigned
count_tex_in_ifs(nir_shader *s, nir_texop op)
{
   unsigned n = 0;
   nir_function_impl *impl = nir_shader_get_entrypoint(s);
   foreach_list_typed(nir_cf_node, node, node, &impl->body) {
      if (node->type != nir_cf_node_if)
         continue;
      nir_foreach_block_in_cf_node(block, node) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_tex &&
                nir_instr_as_tex(instr)->op == op)
               n++;
         }
      }
   }
   return n;
}

static bool
run_pass(nir_shader *s)
{
   nir_divergence_analysis(s);
   bool progress = agx_nir_opt_guard_zero_mul(s);
   nir_validate_shader(s, "after agx_nir_opt_guard_zero_mul");
   return progress;
}

/* Simple scalar/vector NIR interpreter for bit-exact equivalence checks. */
struct EvalInputs {
   float v0[4] = {};
   float v1[4] = {};
   float pre[32] = {};
   uint16_t px = 4, py = 7;
   float tap[4][4] = {};
   float depth[5] = { 0.5f, 0.51f, 0.49f, 0.52f, 0.48f };
   float shadow_val[4] = { 0.25f, 0.5f, 0.75f, 1.0f };
   float ubo[4] = { 0.01f, 0.02f, 0.03f, 0.04f };
   float scale_xy[4] = { 16.0f, 9.0f, 10.0f, 0.5f };
};

struct EvalResult {
   uint32_t out_bits[4] = {};
   unsigned shadow_txl_execs = 0;
   unsigned depth_tx_execs = 0;
   unsigned depth_txd_execs = 0;
};

struct Evaluator {
   EvalInputs in;
   std::map<const nir_def *, std::vector<uint32_t>> vals;
   const nir_block *prev_block = nullptr;
   EvalResult res;

   uint32_t get(const nir_src &src, unsigned comp = 0) const
   {
      return vals.at(src.ssa)[comp];
   }

   float get_f(const nir_alu_src &src, unsigned comp = 0) const
   {
      return u2f(vals.at(src.src.ssa)[src.swizzle[comp]]);
   }

   uint32_t get_u(const nir_alu_src &src, unsigned comp = 0) const
   {
      return vals.at(src.src.ssa)[src.swizzle[comp]];
   }

   void eval_list(struct exec_list *list)
   {
      foreach_list_typed(nir_cf_node, node, node, list) {
         if (node->type == nir_cf_node_block) {
            eval_block(nir_cf_node_as_block(node));
         } else if (node->type == nir_cf_node_if) {
            nir_if *nif = nir_cf_node_as_if(node);
            bool cond = get(nif->condition) != 0;
            eval_list(cond ? &nif->then_list : &nif->else_list);
         } else {
            ADD_FAILURE() << "unexpected CF node";
         }
      }
   }

   void eval_block(nir_block *block)
   {
      std::vector<std::pair<const nir_def *, std::vector<uint32_t>>> phi_vals;
      nir_foreach_phi(phi, block) {
         nir_phi_src *ps = nir_phi_get_src_from_block(
            phi, const_cast<nir_block *>(prev_block));
         ASSERT_NE(ps, nullptr);
         std::vector<uint32_t> v(phi->def.num_components);
         for (unsigned c = 0; c < phi->def.num_components; ++c)
            v[c] = get(ps->src, c);
         phi_vals.push_back({ &phi->def, std::move(v) });
      }
      for (auto &kv : phi_vals)
         vals[kv.first] = std::move(kv.second);

      nir_foreach_instr(instr, block) {
         switch (instr->type) {
         case nir_instr_type_phi:
            break;
         case nir_instr_type_load_const: {
            nir_load_const_instr *lc = nir_instr_as_load_const(instr);
            std::vector<uint32_t> v(lc->def.num_components);
            for (unsigned c = 0; c < lc->def.num_components; ++c) {
               if (lc->def.bit_size == 1)
                  v[c] = lc->value[c].b ? 1u : 0u;
               else if (lc->def.bit_size == 16)
                  v[c] = lc->value[c].u16;
               else
                  v[c] = lc->value[c].u32;
            }
            vals[&lc->def] = std::move(v);
            break;
         }
         case nir_instr_type_intrinsic: {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            switch (intr->intrinsic) {
            case nir_intrinsic_load_barycentric_pixel:
               vals[&intr->def] = { 0, 0 };
               break;
            case nir_intrinsic_load_pixel_coord:
               vals[&intr->def] = { in.px, in.py };
               break;
            case nir_intrinsic_load_preamble: {
               unsigned idx = nir_intrinsic_base(intr) / 2;
               ASSERT_LT(idx, 32u);
               vals[&intr->def] = { f2u(in.pre[idx]) };
               break;
            }
            case nir_intrinsic_load_interpolated_input: {
               unsigned base = nir_intrinsic_base(intr);
               const float *arr = base == 0 ? in.v0 : in.v1;
               std::vector<uint32_t> v(intr->def.num_components);
               for (unsigned c = 0; c < intr->def.num_components; ++c)
                  v[c] = f2u(arr[c]);
               vals[&intr->def] = std::move(v);
               break;
            }
            case nir_intrinsic_load_constant_agx: {
               unsigned base = nir_intrinsic_base(intr);
               const float *arr = base == 2 ? in.ubo : in.scale_xy;
               std::vector<uint32_t> v(intr->def.num_components);
               for (unsigned c = 0; c < intr->def.num_components; ++c)
                  v[c] = f2u(arr[c]);
               vals[&intr->def] = std::move(v);
               break;
            }
            case nir_intrinsic_export_agx: {
               unsigned base = nir_intrinsic_base(intr);
               unsigned ch = (base - 8) / 2;
               ASSERT_LT(ch, 4u);
               res.out_bits[ch] = get(intr->src[0], 0);
               break;
            }
            case nir_intrinsic_store_output: {
               for (unsigned c = 0; c < intr->src[0].ssa->num_components; ++c)
                  res.out_bits[c] = get(intr->src[0], c);
               break;
            }
            default:
               ADD_FAILURE() << "unexpected intrinsic "
                             << nir_intrinsic_infos[intr->intrinsic].name;
               break;
            }
            break;
         }
         case nir_instr_type_tex: {
            nir_tex_instr *tex = nir_instr_as_tex(instr);
            if (tex->is_shadow) {
               unsigned idx = tex->texture_index % 4;
               res.shadow_txl_execs++;
               vals[&tex->def] = { f2u(in.shadow_val[idx]) };
            } else if (tex->texture_index >= 10) {
               unsigned idx = tex->texture_index - 10;
               ASSERT_LT(idx, 4u);
               vals[&tex->def] = { f2u(in.tap[idx][0]), f2u(in.tap[idx][1]),
                                   f2u(in.tap[idx][2]), f2u(in.tap[idx][3]) };
            } else {
               unsigned idx = tex->texture_index % 5;
               res.depth_tx_execs++;
               if (tex->op == nir_texop_txd)
                  res.depth_txd_execs++;
               vals[&tex->def] = { f2u(in.depth[idx]), 0, 0, 0 };
            }
            break;
         }
         case nir_instr_type_alu: {
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            unsigned nc = alu->def.num_components;
            std::vector<uint32_t> out(nc, 0);
            for (unsigned c = 0; c < nc; ++c) {
               switch (alu->op) {
               case nir_op_mov:
                  out[c] = get_u(alu->src[0], c);
                  break;
               case nir_op_vec2:
               case nir_op_vec3:
               case nir_op_vec4:
                  out[c] = get_u(alu->src[c], 0);
                  break;
               case nir_op_u2f32:
                  out[c] = f2u(float(get_u(alu->src[0], c)));
                  break;
               case nir_op_fadd:
                  out[c] = f2u(get_f(alu->src[0], c) + get_f(alu->src[1], c));
                  break;
               case nir_op_fmul:
                  out[c] = f2u(get_f(alu->src[0], c) * get_f(alu->src[1], c));
                  break;
               case nir_op_ffma:
                  out[c] = f2u(std::fmaf(get_f(alu->src[0], c),
                                         get_f(alu->src[1], c),
                                         get_f(alu->src[2], c)));
                  break;
               case nir_op_fneg:
                  out[c] = f2u(-get_f(alu->src[0], c));
                  break;
               case nir_op_fabs:
                  out[c] = f2u(std::fabs(get_f(alu->src[0], c)));
                  break;
               case nir_op_ffloor:
                  out[c] = f2u(std::floor(get_f(alu->src[0], c)));
                  break;
               case nir_op_frcp:
                  out[c] = f2u(1.0f / get_f(alu->src[0], c));
                  break;
               case nir_op_fsat: {
                  float x = get_f(alu->src[0], c);
                  if (std::isnan(x) || x <= 0.0f)
                     out[c] = f2u(+0.0f);
                  else if (x >= 1.0f)
                     out[c] = f2u(1.0f);
                  else
                     out[c] = f2u(x);
                  break;
               }
               case nir_op_fmax:
               case nir_op_fmax_agx:
                  out[c] = f2u(std::fmax(get_f(alu->src[0], c),
                                         get_f(alu->src[1], c)));
                  break;
               case nir_op_fmin:
               case nir_op_fmin_agx:
                  out[c] = f2u(std::fmin(get_f(alu->src[0], c),
                                         get_f(alu->src[1], c)));
                  break;
               case nir_op_feq:
                  out[c] = (get_f(alu->src[0], c) == get_f(alu->src[1], c)) ? 1u : 0u;
                  break;
               case nir_op_fneu:
                  out[c] = (get_f(alu->src[0], c) != get_f(alu->src[1], c)) ? 1u : 0u;
                  break;
               case nir_op_flt:
                  out[c] = (get_f(alu->src[0], c) < get_f(alu->src[1], c)) ? 1u : 0u;
                  break;
               case nir_op_fge:
                  out[c] = (get_f(alu->src[0], c) >= get_f(alu->src[1], c)) ? 1u : 0u;
                  break;
               case nir_op_ine:
                  out[c] = (get_u(alu->src[0], c) != get_u(alu->src[1], c)) ? 1u : 0u;
                  break;
               case nir_op_iand:
                  out[c] = get_u(alu->src[0], c) & get_u(alu->src[1], c);
                  break;
               case nir_op_ior:
                  out[c] = get_u(alu->src[0], c) | get_u(alu->src[1], c);
                  break;
               case nir_op_ixor:
                  out[c] = get_u(alu->src[0], c) ^ get_u(alu->src[1], c);
                  break;
               case nir_op_inot:
                  out[c] = get_u(alu->src[0], c) ? 0u : 1u;
                  break;
               case nir_op_bcsel:
                  out[c] = get_u(alu->src[0], c) ? get_u(alu->src[1], c)
                                                 : get_u(alu->src[2], c);
                  break;
               default:
                  ADD_FAILURE() << "unexpected alu op "
                                << nir_op_infos[alu->op].name;
                  break;
               }
            }
            vals[&alu->def] = std::move(out);
            break;
         }
         default:
            ADD_FAILURE() << "unexpected instr type";
            break;
         }
      }
      prev_block = block;
   }
};

static EvalResult
eval_shader(nir_shader *s, const EvalInputs &in)
{
   Evaluator ev;
   ev.in = in;
   ev.eval_list(&nir_shader_get_entrypoint(s)->body);
   return ev.res;
}

static bool
bits_equal_or_both_nan(uint32_t a, uint32_t b)
{
   if (a == b)
      return true;
   return std::isnan(u2f(a)) && std::isnan(u2f(b));
}

static bool
compile_for_encoding(nir_shader *src, enum agx_isa_encoding enc,
                     bool set_tile_part = false)
{
   nir_shader *clone = nir_shader_clone(NULL, src);
   agx_shader_key key = {};
   key.dev.encoding = enc;
   key.no_preamble = true;
   key.reserved_preamble = 64;
   key.fs.nr_samples = 1;
   if (set_tile_part)
      BITSET_SET(key.g17p_tile_partitions, 0);
   agx_shader_part part = {};
   bool ok = agx_compile_shader_nir_preoptimized(clone, &key, &part, false, false);
   free(part.binary);
   ralloc_free(clone);
   return ok;
}

/* ============================================================================
 * Pattern A2: Deferred shadowed spotlight (4 shadow txl + perspective proj +
 * bcsel(shadow < floor, floor, shadow) -> 4 strict preserve:sz,inf,nan fmuls).
 * ============================================================================
 */
static nir_shader *
build_shadow_spotlight_shader(bool include_floor_clamp)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "shadow_spotlight");
   b.shader->info.io_lowered = true;

   const unsigned strict_sz =
      nir_fp_exact | nir_fp_preserve_sz_inf_nan;

   nir_def *v0 = emit_load_input_smooth(&b, 4, VARYING_SLOT_VAR0, 0);
   nir_def *v1 = emit_load_input_smooth(&b, 4, VARYING_SLOT_VAR1, 1);

   nir_def *wx = nir_channel(&b, v0, 0);
   nir_def *wy = nir_channel(&b, v0, 1);
   nir_def *wz = nir_channel(&b, v0, 2);

   nir_def *floor_u = agx_test_load_preamble(&b, 1, 32, 0);
   nir_def *m0 = agx_test_load_preamble(&b, 1, 32, 2);
   nir_def *m1 = agx_test_load_preamble(&b, 1, 32, 4);
   nir_def *m2 = agx_test_load_preamble(&b, 1, 32, 6);
   nir_def *m3 = agx_test_load_preamble(&b, 1, 32, 8);
   nir_def *dx = agx_test_load_preamble(&b, 1, 32, 10);
   nir_def *dy = agx_test_load_preamble(&b, 1, 32, 12);

   /* Zero-likely cone/radius-attenuated lighting channels. */
   nir_def *atten = nir_fsat(&b, nir_channel(&b, v0, 3));
   nir_def *lit_r = nir_fmul(&b, atten, nir_channel(&b, v1, 0));
   nir_def *lit_g = nir_fmul(&b, atten, nir_channel(&b, v1, 1));
   nir_def *lit_b = nir_fmul(&b, atten, nir_channel(&b, v1, 2));
   nir_def *lit_s = nir_fmul(&b, atten, nir_channel(&b, v1, 3));
   set_fp_ctrl(lit_r, strict_sz);
   set_fp_ctrl(lit_g, strict_sz);
   set_fp_ctrl(lit_b, strict_sz);
   set_fp_ctrl(lit_s, strict_sz);

   /* Perspective shadow-map projection + 4 PCF comparison txl samples. */
   nir_def *w = nir_ffma(&b, wz, m3, m2);
   nir_def *rcp_w = nir_frcp(&b, w);
   nir_def *su = nir_fmul(&b, nir_ffma(&b, wx, m0, m1), rcp_w);
   nir_def *sv = nir_fmul(&b, nir_ffma(&b, wy, m0, m2), rcp_w);
   nir_def *cmp = nir_ffma(&b, wz, m1, m0);

   nir_def *u0 = nir_ffma(&b, dx, nir_imm_float(&b, -0.5f), su);
   nir_def *u1 = nir_ffma(&b, dx, nir_imm_float(&b, 0.5f), su);
   nir_def *v_p = nir_ffma(&b, dy, nir_imm_float(&b, 0.5f), sv);
   nir_def *v_n = nir_ffma(&b, dy, nir_imm_float(&b, -0.5f), sv);
   nir_def *z0 = nir_imm_int(&b, 0);
   nir_def *lod0 = nir_imm_float16(&b, 0.0f);

   nir_def *t0 = emit_tex_2d_array_backend1(
      &b, nir_texop_txl, nir_vec3(&b, u0, v_p, z0), lod0, cmp, true, 0);
   nir_def *t1 = emit_tex_2d_array_backend1(
      &b, nir_texop_txl, nir_vec3(&b, u1, v_p, z0), lod0, cmp, true, 1);
   nir_def *t2 = emit_tex_2d_array_backend1(
      &b, nir_texop_txl, nir_vec3(&b, u1, v_n, z0), lod0, cmp, true, 2);
   nir_def *t3 = emit_tex_2d_array_backend1(
      &b, nir_texop_txl, nir_vec3(&b, u0, v_n, z0), lod0, cmp, true, 3);

   nir_def *sum = nir_fadd(&b, nir_fadd(&b, t0, t1), nir_fadd(&b, t2, t3));
   nir_def *fade0 = nir_fsat(&b, nir_ffma(&b, wz, m0, m1));
   nir_def *fade1 = nir_fsat(&b, nir_ffma(&b, wz, m2, m3));
   nir_def *shadow = nir_ffma(&b, nir_fmul(&b, fade0, sum),
                              nir_imm_float(&b, 0.25f), fade1);
   set_fp_ctrl(shadow, nir_fp_exact | nir_fp_preserve_signed_zero);

   nir_def *spec_shadow = shadow;
   if (include_floor_clamp) {
      nir_def *lt = nir_flt(&b, shadow, floor_u);
      spec_shadow = nir_bcsel(&b, lt, floor_u, shadow);
   }

   nir_def *out_r = nir_fmul(&b, shadow, lit_r);
   nir_def *out_g = nir_fmul(&b, shadow, lit_g);
   nir_def *out_b = nir_fmul(&b, shadow, lit_b);
   nir_def *out_s = nir_fmul(&b, spec_shadow, lit_s);
   set_fp_ctrl(out_r, strict_sz);
   set_fp_ctrl(out_g, strict_sz);
   set_fp_ctrl(out_b, strict_sz);
   set_fp_ctrl(out_s, strict_sz);

   nir_export_agx(&b, out_r, .base = 8);
   nir_export_agx(&b, out_g, .base = 10);
   nir_export_agx(&b, out_b, .base = 12);
   nir_export_agx(&b, out_s, .base = 14);
   b.shader->info.outputs_written |= BITFIELD64_BIT(FRAG_RESULT_DATA0);
   return b.shader;
}

TEST(GuardZeroMul, ShadowSpotlightStrictExactAndSignedZero)
{
   nir_shader *orig = build_shadow_spotlight_shader(true);
   nir_shader *opt = nir_shader_clone(NULL, orig);

   /* Pass 1 guards the outer spotlight lighting outputs; pass 2 additionally
    * guards the inner shadow distance fade `fade0 * sum`; pass 3 reaches
    * fixpoint with no further changes. */
   ASSERT_TRUE(run_pass(opt));
   EXPECT_EQ(count_top_level_ifs(opt), 1u);
   EXPECT_EQ(count_top_level_tex(opt), 0u);
   EXPECT_EQ(count_tex_in_ifs(opt, nir_texop_txl), 4u);

   EXPECT_TRUE(run_pass(opt));
   EXPECT_EQ(count_top_level_ifs(opt), 1u);
   EXPECT_EQ(count_top_level_tex(opt), 0u);
   EXPECT_EQ(count_tex_in_ifs(opt, nir_texop_txl), 4u);
   EXPECT_FALSE(run_pass(opt));

   /* Bit-exact evaluation across zero, -0.0, nonzero, Inf, and NaN cases. */
   const float inf = std::numeric_limits<float>::infinity();
   const float qnan = std::numeric_limits<float>::quiet_NaN();

   float attens[] = { -1.0f, 0.0f, 0.5f, 1.0f, qnan };
   float v1_signs[] = { +0.0f, -0.0f, +0.4f, -0.4f };
   float floors[] = { 0.0f, 0.2f, -0.5f, inf, -inf, qnan };

   for (float att : attens) {
      for (float vs : v1_signs) {
         for (float fl : floors) {
            EvalInputs in;
            in.v0[0] = 1.0f; in.v0[1] = 2.0f; in.v0[2] = 0.5f; in.v0[3] = att;
            in.v1[0] = vs; in.v1[1] = -vs; in.v1[2] = vs * 0.5f; in.v1[3] = vs;
            in.pre[0] = fl;
            in.pre[1] = 0.5f; in.pre[2] = 0.25f; in.pre[3] = 1.0f;
            in.pre[4] = 0.5f; in.pre[5] = 0.01f; in.pre[6] = 0.01f;

            EvalResult r_orig = eval_shader(orig, in);
            EvalResult r_opt = eval_shader(opt, in);

            for (unsigned c = 0; c < 4; ++c) {
               EXPECT_TRUE(bits_equal_or_both_nan(r_orig.out_bits[c],
                                                  r_opt.out_bits[c]))
                  << "att=" << att << " vs=" << vs << " fl=" << fl
                  << " ch=" << c << std::hex
                  << " orig=0x" << r_orig.out_bits[c]
                  << " opt=0x" << r_opt.out_bits[c];
            }

            bool all_factors_zero =
               (std::isnan(att) || att <= 0.0f) || (vs == 0.0f);
            bool floor_is_pos_inf = std::isinf(fl) && fl > 0.0f;
            if (all_factors_zero && !floor_is_pos_inf)
               EXPECT_EQ(r_opt.shadow_txl_execs, 0u);
            else
               EXPECT_EQ(r_opt.shadow_txl_execs, 4u);
         }
      }
   }

   /* Verify backend lowering & packing on both AGX3B (G17P) and AGX3C (M5). */
   EXPECT_TRUE(compile_for_encoding(opt, AGX_ISA_ENCODING_AGX3B));
   EXPECT_TRUE(compile_for_encoding(opt, AGX_ISA_ENCODING_AGX3C));

   ralloc_free(orig);
   ralloc_free(opt);
}

/* ============================================================================
 * Pattern A1: Soft particles depth fade with affine load_pixel_coord -> txd
 * conversion (flat-varying UBO scale factor).
 * ============================================================================
 */
TEST(GuardZeroMul, SoftParticlesAffineDepthTexToTxd)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "soft_particles_depth");
   b.shader->info.io_lowered = true;

   const unsigned strict = nir_fp_exact | nir_fp_preserve_inf | nir_fp_preserve_nan;

   nir_def *v0 = emit_load_input_smooth(&b, 4, VARYING_SLOT_VAR0, 0);
   nir_def *v1 = emit_load_input_smooth(&b, 4, VARYING_SLOT_VAR1, 1);
   nir_def *flat = emit_load_flat_coeff(&b, VARYING_SLOT_VAR2);

   /* Sprite texture (varying UV -> stays outside guard). */
   nir_def *sprite_uv = nir_vec3(&b, nir_channel(&b, v1, 0),
                                 nir_channel(&b, v1, 1), nir_imm_int(&b, 0));
   nir_def *sprite = emit_tex_2d_array_backend1(
      &b, nir_texop_tex, sprite_uv, NULL, NULL, false, 10);
   nir_def *sprite_alpha = nir_fmul(&b, nir_channel(&b, sprite, 3),
                                    nir_channel(&b, v0, 3));
   set_fp_ctrl(sprite_alpha, strict);

   /* Quad-constant UBO scale indexed by flat varying. */
   nir_def *addr = agx_test_load_preamble(&b, 1, 64, 0);
   nir_def *idx = nir_iand_imm(&b, nir_imul_imm(&b, nir_channel(&b, flat, 2), 24),
                               0xfff);
   nir_def *scale_xy = nir_load_constant_agx(
      &b, 2, 32, addr, idx,
      .access = (enum gl_access_qualifier)(ACCESS_NON_WRITEABLE |
                                           ACCESS_CAN_REORDER |
                                           ACCESS_CAN_SPECULATE),
      .base = 1048578, .format = PIPE_FORMAT_R32_UINT);

   /* Affine screen-space depth UV built from load_pixel_coord. */
   nir_def *px = nir_load_pixel_coord(&b);
   nir_def *fx = nir_fadd_imm(&b, nir_u2f32(&b, nir_channel(&b, px, 0)), 0.5f);
   nir_def *fy = nir_fadd_imm(&b, nir_u2f32(&b, nir_channel(&b, px, 1)), 0.5f);
   nir_def *inv_w = agx_test_load_preamble(&b, 1, 32, 4);
   nir_def *inv_h = agx_test_load_preamble(&b, 1, 32, 6);
   nir_def *off_x = agx_test_load_preamble(&b, 1, 32, 8);
   nir_def *off_y = agx_test_load_preamble(&b, 1, 32, 10);
   nir_def *u = nir_fmul(&b, nir_ffma(&b, fx, inv_w, off_x),
                         nir_channel(&b, scale_xy, 0));
   nir_def *v = nir_fmul(&b, nir_ffma(&b, fy, inv_h, off_y),
                         nir_channel(&b, scale_xy, 1));
   nir_def *depth = emit_tex_2d_array_backend1(
      &b, nir_texop_tex, nir_vec3(&b, u, v, nir_imm_int(&b, 0)),
      NULL, NULL, false, 0);

   nir_def *c0 = agx_test_load_preamble(&b, 1, 32, 12);
   nir_def *c1 = agx_test_load_preamble(&b, 1, 32, 14);
   nir_def *c2 = agx_test_load_preamble(&b, 1, 32, 16);
   nir_def *z_ref = nir_ffma(&b, nir_fadd(&b, nir_channel(&b, v1, 2), c0),
                             c1, nir_channel(&b, v1, 3));
   nir_def *diff = nir_fadd(&b, nir_channel(&b, depth, 1), nir_fneg(&b, z_ref));
   nir_def *fade = nir_fsat(&b, nir_fmul(&b, diff, c2));
   nir_def *final_a = nir_fmul(&b, fade, sprite_alpha);
   set_fp_ctrl(final_a, strict);

   nir_export_agx(&b, nir_channel(&b, sprite, 0), .base = 8);
   nir_export_agx(&b, nir_channel(&b, sprite, 1), .base = 10);
   nir_export_agx(&b, nir_channel(&b, sprite, 2), .base = 12);
   nir_export_agx(&b, final_a, .base = 14);
   b.shader->info.outputs_written |= BITFIELD64_BIT(FRAG_RESULT_DATA0);

   ASSERT_TRUE(run_pass(b.shader));
   EXPECT_EQ(count_top_level_ifs(b.shader), 1u);
   /* Sprite tex stays top-level; scene depth tex converts to txd inside if. */
   EXPECT_EQ(count_top_level_tex(b.shader), 1u);
   EXPECT_EQ(count_tex_in_ifs(b.shader, nir_texop_txd), 1u);
   EXPECT_EQ(count_tex_in_ifs(b.shader, nir_texop_tex), 0u);
   EXPECT_FALSE(run_pass(b.shader));

   EXPECT_TRUE(compile_for_encoding(b.shader, AGX_ISA_ENCODING_AGX3B));
   EXPECT_TRUE(compile_for_encoding(b.shader, AGX_ISA_ENCODING_AGX3C));

   ralloc_free(b.shader);
}

/* ============================================================================
 * Pattern A1: Monolithic inline-blend RGB guard with load_local_pixel_agx
 * sinking into last_block (both ffma and interleaved fmul+fadd blend forms).
 * ============================================================================
 */
static void
run_inline_blend_test(bool use_ffma)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options,
      use_ffma ? "inline_blend_ffma" : "inline_blend_fmul");
   b.shader->info.io_lowered = true;

   const unsigned strict = nir_fp_exact | nir_fp_preserve_inf | nir_fp_preserve_nan;

   nir_def *v0 = emit_load_input_smooth(&b, 4, VARYING_SLOT_VAR0, 0);
   nir_def *lod = nir_imm_float16(&b, 0.0f);
   nir_def *p1 = agx_test_load_preamble(&b, 1, 32, 2);
   nir_def *p2 = agx_test_load_preamble(&b, 1, 32, 4);

   /* Expensive 4-tap RGB LUT + reciprocal normalization chain. */
   nir_def *lut1 = emit_tex_2d_array_backend1(
      &b, nir_texop_txl,
      nir_vec3(&b, nir_channel(&b, v0, 0), p1, nir_imm_int(&b, 0)),
      lod, NULL, false, 0);
   nir_def *lut2 = emit_tex_2d_array_backend1(
      &b, nir_texop_txl,
      nir_vec3(&b, nir_channel(&b, v0, 1), p2, nir_imm_int(&b, 0)),
      lod, NULL, false, 1);
   nir_def *lut3 = emit_tex_2d_array_backend1(
      &b, nir_texop_txl,
      nir_vec3(&b, nir_channel(&b, v0, 2), p1, nir_imm_int(&b, 0)),
      lod, NULL, false, 2);
   nir_def *lut4 = emit_tex_2d_array_backend1(
      &b, nir_texop_txl,
      nir_vec3(&b, nir_channel(&b, v0, 2), p2, nir_imm_int(&b, 0)),
      lod, NULL, false, 3);

   nir_def *m = nir_fmax_agx(&b, nir_imm_float(&b, 1.0f), nir_channel(&b, lut1, 0));
   nir_def *rcp = nir_frcp(&b, m);
   nir_def *r = nir_ffma(&b, nir_fadd(&b, nir_channel(&b, lut2, 0), nir_channel(&b, lut3, 0)),
                         rcp, nir_channel(&b, lut1, 0));
   nir_def *g = nir_ffma(&b, nir_fadd(&b, nir_channel(&b, lut2, 1), nir_channel(&b, lut4, 1)),
                         rcp, nir_channel(&b, lut1, 1));
   nir_def *bl = nir_ffma(&b, nir_fadd(&b, nir_channel(&b, lut3, 2), nir_channel(&b, lut4, 2)),
                          rcp, nir_channel(&b, lut1, 2));

   /* Inline blend epilog (SRC_ALPHA, ONE_MINUS_SRC_ALPHA on UNORM). */
   nir_def *mask = nir_imm_intN_t(&b, 0xff, 16);
   nir_def *dst = nir_load_local_pixel_agx(
      &b, 4, 32, mask, .base = 0, .format = PIPE_FORMAT_R8_UNORM);
   nir_def *sat_r = nir_fsat(&b, r);
   nir_def *sat_g = nir_fsat(&b, g);
   nir_def *sat_b = nir_fsat(&b, bl);
   nir_def *sat_a = nir_fsat(&b, nir_channel(&b, v0, 3));
   nir_def *inv_a = nir_fadd(&b, nir_imm_float(&b, 1.0f), nir_fneg(&b, sat_a));

   nir_def *ch[4];
   nir_def *sats[3] = { sat_r, sat_g, sat_b };
   for (unsigned c = 0; c < 3; ++c) {
      nir_def *pdst = nir_fmul(&b, nir_channel(&b, dst, c), inv_a);
      if (use_ffma) {
         ch[c] = nir_ffma(&b, sats[c], sat_a, pdst);
         set_fp_ctrl(ch[c], strict);
      } else {
         nir_def *psrc = nir_fmul(&b, sats[c], sat_a);
         set_fp_ctrl(psrc, strict);
         ch[c] = nir_fadd(&b, psrc, pdst);
      }
   }
   ch[3] = nir_ffma(&b, sat_a, sat_a, nir_fmul(&b, nir_channel(&b, dst, 3), inv_a));

   agx_test_store_local_pixel_agx(&b, nir_vec(&b, ch, 4), mask,
                                  nir_undef(&b, 2, 16), 0, 0xf,
                                  PIPE_FORMAT_R8_UNORM);
   b.shader->info.outputs_written |= BITFIELD64_BIT(FRAG_RESULT_DATA0);

   ASSERT_TRUE(run_pass(b.shader));
   EXPECT_EQ(count_top_level_ifs(b.shader), 1u);
   EXPECT_EQ(count_top_level_tex(b.shader), 0u);
   EXPECT_EQ(count_tex_in_ifs(b.shader, nir_texop_txl), 4u);
   EXPECT_FALSE(run_pass(b.shader));

   /* Verify load_local_pixel_agx and store_local_pixel_agx are BOTH in
    * last_block (g17p_blend_protocol requirement). */
   nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);
   nir_block *last_block = nir_impl_last_block(impl);
   unsigned loads_in_last = 0, loads_elsewhere = 0;
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic ==
                nir_intrinsic_load_local_pixel_agx) {
            if (block == last_block)
               loads_in_last++;
            else
               loads_elsewhere++;
         }
      }
   }
   EXPECT_EQ(loads_in_last, 1u);
   EXPECT_EQ(loads_elsewhere, 0u);

   /* Verify full AGX3B and AGX3C monolithic compile & pack succeed. */
   EXPECT_TRUE(compile_for_encoding(b.shader, AGX_ISA_ENCODING_AGX3B, true));
   EXPECT_TRUE(compile_for_encoding(b.shader, AGX_ISA_ENCODING_AGX3C, true));

   ralloc_free(b.shader);
}

TEST(GuardZeroMul, MonolithicInlineBlendFfmaAndFmulPreservesTileProtocol)
{
   run_inline_blend_test(true);
   run_inline_blend_test(false);
}

/* ============================================================================
 * Pattern B: Bilateral depth-aware particle upsample (fs-0af1f0ba.nir shape).
 * ============================================================================
 */
static nir_shader *
build_bilateral_upsample_shader(bool preserve_sz)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options,
      preserve_sz ? "bilateral_upsample_sz" : "bilateral_upsample");
   b.shader->info.io_lowered = true;

   const unsigned strict =
      nir_fp_exact |
      (preserve_sz ? nir_fp_preserve_sz_inf_nan
                   : (nir_fp_preserve_inf | nir_fp_preserve_nan));

   nir_def *off_x = agx_test_load_preamble(&b, 1, 32, 0);
   nir_def *off_y = agx_test_load_preamble(&b, 1, 32, 2);
   nir_def *inv_w = agx_test_load_preamble(&b, 1, 32, 4);
   nir_def *inv_h = agx_test_load_preamble(&b, 1, 32, 6);
   nir_def *z_a = agx_test_load_preamble(&b, 1, 32, 8);
   nir_def *z_b = agx_test_load_preamble(&b, 1, 32, 10);

   nir_def *px = nir_load_pixel_coord(&b);
   nir_def *u = nir_ffma(&b, nir_fadd_imm(&b, nir_u2f32(&b, nir_channel(&b, px, 0)), 0.5f),
                         inv_w, off_x);
   nir_def *v = nir_ffma(&b, nir_fadd_imm(&b, nir_u2f32(&b, nir_channel(&b, px, 1)), 0.5f),
                         inv_h, off_y);
   nir_def *z0 = nir_imm_int(&b, 0);

   /* 4K scene depth (affine pixel coord). */
   nir_def *d_full = emit_tex_2d_array_backend1(
      &b, nir_texop_tex, nir_vec3(&b, u, v, z0), NULL, NULL, false, 0);

   /* Quad-constant half-res offsets & scale factors from readonly UBO. */
   nir_def *addr = agx_test_load_preamble(&b, 1, 64, 12);
   nir_def *offs = nir_load_constant_agx(
      &b, 4, 32, addr, nir_imm_int(&b, 0),
      .access = (enum gl_access_qualifier)(ACCESS_NON_WRITEABLE |
                                           ACCESS_CAN_REORDER |
                                           ACCESS_CAN_SPECULATE),
      .base = 2, .format = PIPE_FORMAT_R32_UINT);
   nir_def *scales = nir_load_constant_agx(
      &b, 4, 32, addr, nir_imm_int(&b, 0),
      .access = (enum gl_access_qualifier)(ACCESS_NON_WRITEABLE |
                                           ACCESS_CAN_REORDER |
                                           ACCESS_CAN_SPECULATE),
      .base = 1048578, .format = PIPE_FORMAT_R32_UINT);

   nir_def *uvs[4] = {
      nir_vec3(&b, nir_fadd(&b, u, nir_fneg(&b, nir_channel(&b, offs, 0))),
               nir_fadd(&b, v, nir_fneg(&b, nir_channel(&b, offs, 1))), z0),
      nir_vec3(&b, nir_fadd(&b, u, nir_fneg(&b, nir_channel(&b, offs, 2))),
               nir_fadd(&b, v, nir_fneg(&b, nir_channel(&b, offs, 1))), z0),
      nir_vec3(&b, nir_fadd(&b, u, nir_channel(&b, offs, 2)),
               nir_fadd(&b, v, nir_channel(&b, offs, 1)), z0),
      nir_vec3(&b, nir_fadd(&b, u, nir_channel(&b, offs, 0)),
               nir_fadd(&b, v, nir_channel(&b, offs, 1)), z0),
   };

   nir_def *d_half[4], *taps[4];
   for (unsigned k = 0; k < 4; ++k) {
      d_half[k] = emit_tex_2d_array_backend1(
         &b, nir_texop_tex, uvs[k], NULL, NULL, false, 1 + k);
      taps[k] = emit_tex_2d_array_backend1(
         &b, nir_texop_tex, uvs[k], NULL, NULL, false, 10 + k);
   }

   /* Scaled pixel coords (%55, %56) -> fract + sign mask -> bilinear base. */
   nir_def *su = nir_fmul(&b, u, nir_channel(&b, scales, 0));
   nir_def *sv = nir_fmul(&b, v, nir_channel(&b, scales, 1));
   nir_def *au = nir_fabs(&b, su);
   nir_def *av = nir_fabs(&b, sv);
   nir_def *fu = nir_fadd(&b, au, nir_fneg(&b, nir_ffloor(&b, au)));
   nir_def *fv = nir_fadd(&b, av, nir_fneg(&b, nir_ffloor(&b, av)));
   nir_def *su_sign = nir_bcsel(&b, nir_fge(&b, su, nir_imm_float(&b, 0.0f)),
                                nir_imm_int(&b, 0), nir_imm_int(&b, 0x80000000));
   nir_def *sv_sign = nir_bcsel(&b, nir_fge(&b, sv, nir_imm_float(&b, 0.0f)),
                                nir_imm_int(&b, 0), nir_imm_int(&b, 0x80000000));
   nir_def *ru = nir_ixor(&b, fu, su_sign);
   nir_def *rv = nir_ixor(&b, fv, sv_sign);

   nir_def *om_u = nir_fadd(&b, nir_imm_float(&b, 1.0f), nir_fneg(&b, ru));
   nir_def *om_v = nir_fadd(&b, nir_imm_float(&b, 1.0f), nir_fneg(&b, rv));
   nir_def *bw[4] = {
      nir_fadd(&b, rv, ru),
      nir_fadd(&b, rv, om_u),
      nir_fadd(&b, om_v, ru),
      nir_fadd(&b, om_v, om_u),
   };

   /* Bilateral depth weights. */
   nir_def *lin_z = nir_fmin_agx(
      &b, nir_frcp(&b, nir_fmax_agx(&b, nir_ffma(&b, nir_channel(&b, d_full, 0), z_a, z_b),
                                    nir_imm_float(&b, 1e-6f))),
      nir_imm_float(&b, 65500.0f));
   nir_def *neg_z = nir_fneg(&b, lin_z);
   nir_def *neg_tol = nir_fneg(&b, nir_fmul(&b, lin_z, nir_channel(&b, scales, 3)));

   nir_def *dw[4], *prod_w[4];
   for (unsigned k = 0; k < 4; ++k) {
      nir_def *dz = nir_fabs(&b, nir_fadd(&b, nir_channel(&b, d_half[k], 0), neg_z));
      nir_def *err = nir_fmul(&b, nir_ffma(&b, neg_tol, nir_imm_float(&b, 0.01f), dz),
                              nir_channel(&b, scales, 2));
      dw[k] = nir_fadd(&b, nir_imm_float(&b, 1.0f), nir_fneg(&b, nir_fsat(&b, err)));
      prod_w[k] = nir_fmul(&b, dw[k], bw[k]);
   }

   nir_def *dw_sum012 = nir_fadd(&b, dw[2], nir_fadd(&b, dw[1], dw[0]));
   nir_def *use_depth = nir_flt(&b, nir_fneg(&b, dw[3]), dw_sum012);
   nir_def *w[4];
   for (unsigned k = 0; k < 4; ++k)
      w[k] = nir_bcsel(&b, use_depth, prod_w[k], bw[k]);

   /* 4-channel weighted sum normalized by frcp(fmax_agx(sum_w, 1e-4)). */
   nir_def *acc[4];
   for (unsigned c = 0; c < 4; ++c) {
      nir_def *s = nir_fmul(&b, nir_channel(&b, taps[1], c), w[1]);
      set_fp_ctrl(s, strict);
      s = nir_ffma(&b, w[0], nir_channel(&b, taps[0], c), s);
      set_fp_ctrl(s, strict);
      s = nir_ffma(&b, w[2], nir_channel(&b, taps[2], c), s);
      set_fp_ctrl(s, strict);
      s = nir_ffma(&b, w[3], nir_channel(&b, taps[3], c), s);
      set_fp_ctrl(s, strict);
      acc[c] = s;
   }

   nir_def *w_sum = nir_fadd(&b, w[3], nir_fadd(&b, w[2], nir_fadd(&b, w[1], w[0])));
   nir_def *norm = nir_frcp(&b, nir_fmax_agx(&b, w_sum, nir_imm_float(&b, 1e-4f)));

   nir_def *out[4];
   for (unsigned c = 0; c < 4; ++c) {
      out[c] = nir_fmul(&b, norm, acc[c]);
      set_fp_ctrl(out[c], strict);
   }
   for (unsigned c = 0; c < 4; ++c)
      nir_export_agx(&b, out[c], .base = int(8 + 2 * c));
   b.shader->info.outputs_written |= BITFIELD64_BIT(FRAG_RESULT_DATA0);
   return b.shader;
}

static void
run_bilateral_upsample_test(bool preserve_sz)
{
   nir_shader *orig = build_bilateral_upsample_shader(preserve_sz);
   nir_shader *opt = nir_shader_clone(NULL, orig);

   ASSERT_TRUE(run_pass(opt));
   EXPECT_EQ(count_top_level_ifs(opt), 1u);
   /* All 4 half-res particle color taps stay outside; all 5 depth fetches
    * convert to txd and move inside the guard if. */
   EXPECT_EQ(count_top_level_tex(opt), 4u);
   EXPECT_EQ(count_tex_in_ifs(opt, nir_texop_txd), 5u);
   EXPECT_EQ(count_tex_in_ifs(opt, nir_texop_tex), 0u);
   EXPECT_FALSE(run_pass(opt));

   const float inf = std::numeric_limits<float>::infinity();
   const float qnan = std::numeric_limits<float>::quiet_NaN();

   auto base_inputs = []() {
      EvalInputs in;
      in.pre[0] = 0.0f; in.pre[1] = 0.0f;
      in.pre[2] = 1.0f / 3840.0f; in.pre[3] = 1.0f / 2160.0f;
      in.pre[4] = 1.0f; in.pre[5] = 0.1f;
      return in;
   };

   /* Case 1: All 16 tap values == +0.0 -> 0 depth textures executed! */
   {
      EvalInputs in = base_inputs();
      EvalResult r_orig = eval_shader(orig, in);
      EvalResult r_opt = eval_shader(opt, in);
      EXPECT_EQ(r_opt.depth_tx_execs, 0u);
      for (unsigned c = 0; c < 4; ++c)
         EXPECT_EQ(r_opt.out_bits[c], 0u);
      for (unsigned c = 0; c < 4; ++c)
         EXPECT_EQ(r_orig.out_bits[c], r_opt.out_bits[c]);
   }

   /* Case 2: Nonzero particle tap -> slow path runs all 5 depth txd, exact. */
   {
      EvalInputs in = base_inputs();
      in.tap[2][1] = 0.75f;
      in.tap[2][3] = 0.5f;
      EvalResult r_orig = eval_shader(orig, in);
      EvalResult r_opt = eval_shader(opt, in);
      EXPECT_EQ(r_opt.depth_txd_execs, 5u);
      for (unsigned c = 0; c < 4; ++c)
         EXPECT_EQ(r_orig.out_bits[c], r_opt.out_bits[c]);
   }

   /* Case 3: Single -0.0 / NaN / +Inf tap takes slow path and matches orig. */
   for (float special : { -0.0f, qnan, inf }) {
      EvalInputs in = base_inputs();
      in.tap[3][0] = special;
      EvalResult r_orig = eval_shader(orig, in);
      EvalResult r_opt = eval_shader(opt, in);
      EXPECT_EQ(r_opt.depth_txd_execs, 5u);
      for (unsigned c = 0; c < 4; ++c)
         EXPECT_TRUE(bits_equal_or_both_nan(r_orig.out_bits[c], r_opt.out_bits[c]));
   }

   /* Case 4: All taps +0.0, but scale_xy[0] == +Inf -> side-check forces slow
    * path so fract(+Inf) = NaN propagates into NaN * 0.0 = NaN bit-exactly! */
   {
      EvalInputs in = base_inputs();
      in.scale_xy[0] = inf;
      EvalResult r_orig = eval_shader(orig, in);
      EvalResult r_opt = eval_shader(opt, in);
      EXPECT_EQ(r_opt.depth_txd_execs, 5u);
      for (unsigned c = 0; c < 4; ++c)
         EXPECT_TRUE(bits_equal_or_both_nan(r_orig.out_bits[c], r_opt.out_bits[c]));
   }

   /* Case 5: Negative scaled coord triggers SIDE_CHECK_FINITE_NONNEG slow path
    * so negative bilinear weights match signed-zero bits identically. */
   {
      EvalInputs in = base_inputs();
      in.scale_xy[0] = -16.0f;
      in.scale_xy[1] = -9.0f;
      EvalResult r_orig = eval_shader(orig, in);
      EvalResult r_opt = eval_shader(opt, in);
      EXPECT_EQ(r_opt.depth_txd_execs, 5u);
      for (unsigned c = 0; c < 4; ++c)
         EXPECT_EQ(r_orig.out_bits[c], r_opt.out_bits[c]);
   }

   EXPECT_TRUE(compile_for_encoding(opt, AGX_ISA_ENCODING_AGX3B));
   EXPECT_TRUE(compile_for_encoding(opt, AGX_ISA_ENCODING_AGX3C));

   ralloc_free(orig);
   ralloc_free(opt);
}

TEST(GuardZeroMul, BilateralUpsampleBitwiseOrGuardAndExactEval)
{
   run_bilateral_upsample_test(false);
   run_bilateral_upsample_test(true);
}

/* ============================================================================
 * Negative / IEEE-754 soundness tests
 * ============================================================================
 */
TEST(GuardZeroMul, RejectsUnboundedSliceUnderStrictFp)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "reject_unbounded");
   b.shader->info.io_lowered = true;

   nir_def *v0 = emit_load_input_smooth(&b, 4, VARYING_SLOT_VAR0, 0);
   nir_def *uv = nir_vec2(&b, nir_channel(&b, v0, 0), nir_channel(&b, v0, 1));
   nir_def *lod = nir_imm_float(&b, 0.0f);
   nir_def *t0 = emit_tex_2d_simple(&b, nir_texop_txl, uv, lod, 0);
   nir_def *t1 = emit_tex_2d_simple(&b, nir_texop_txl, uv, lod, 1);
   nir_def *t2 = emit_tex_2d_simple(&b, nir_texop_txl, uv, lod, 2);
   nir_def *t3 = emit_tex_2d_simple(&b, nir_texop_txl, uv, lod, 3);

   /* Unclamped sum of non-shadow txl can be NaN or Inf! */
   nir_def *unclamped = nir_fadd(
      &b, nir_fadd(&b, nir_channel(&b, t0, 0), nir_channel(&b, t1, 0)),
      nir_fadd(&b, nir_channel(&b, t2, 0), nir_channel(&b, t3, 0)));
   nir_def *factor = nir_fsat(&b, nir_channel(&b, v0, 3));
   nir_def *prod = nir_fmul(&b, unclamped, factor);
   set_fp_ctrl(prod, nir_fp_exact | nir_fp_preserve_inf | nir_fp_preserve_nan);

   nir_export_agx(&b, prod, .base = 8);
   EXPECT_FALSE(run_pass(b.shader));
   ralloc_free(b.shader);
}

TEST(GuardZeroMul, RejectsNegativeSliceUnderPreserveSignedZero)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "reject_neg_sz");
   b.shader->info.io_lowered = true;

   nir_def *v0 = emit_load_input_smooth(&b, 4, VARYING_SLOT_VAR0, 0);
   nir_def *uv = nir_vec2(&b, nir_channel(&b, v0, 0), nir_channel(&b, v0, 1));
   nir_def *lod = nir_imm_float(&b, 0.0f);
   nir_def *t0 = emit_tex_2d_simple(&b, nir_texop_txl, uv, lod, 0);
   nir_def *t1 = emit_tex_2d_simple(&b, nir_texop_txl, uv, lod, 1);
   nir_def *t2 = emit_tex_2d_simple(&b, nir_texop_txl, uv, lod, 2);
   nir_def *t3 = emit_tex_2d_simple(&b, nir_texop_txl, uv, lod, 3);

   /* Negated fsat lies in [-1.0, -0.0]: (-1.0) * (+0.0) == -0.0 != +0.0! */
   nir_def *sum = nir_fadd(
      &b, nir_fadd(&b, nir_channel(&b, t0, 0), nir_channel(&b, t1, 0)),
      nir_fadd(&b, nir_channel(&b, t2, 0), nir_channel(&b, t3, 0)));
   nir_def *neg_sat = nir_fneg(&b, nir_fsat(&b, sum));
   nir_def *factor = nir_fsat(&b, nir_channel(&b, v0, 3));
   nir_def *prod = nir_fmul(&b, neg_sat, factor);
   set_fp_ctrl(prod, nir_fp_exact | nir_fp_preserve_sz_inf_nan);

   nir_export_agx(&b, prod, .base = 8);
   EXPECT_FALSE(run_pass(b.shader));
   ralloc_free(b.shader);
}

TEST(GuardZeroMul, RejectsNonAffineImplicitTex)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "reject_non_affine_tex");
   b.shader->info.io_lowered = true;

   nir_def *v0 = emit_load_input_smooth(&b, 4, VARYING_SLOT_VAR0, 0);
   nir_def *uv = nir_vec2(&b, nir_channel(&b, v0, 0), nir_channel(&b, v0, 1));
   /* Implicit-LOD tex with smooth varying UV cannot sink into divergent if. */
   nir_def *t0 = emit_tex_2d_simple(&b, nir_texop_tex, uv, NULL, 0);
   nir_def *t1 = emit_tex_2d_simple(&b, nir_texop_tex, uv, NULL, 1);
   nir_def *t2 = emit_tex_2d_simple(&b, nir_texop_tex, uv, NULL, 2);
   nir_def *t3 = emit_tex_2d_simple(&b, nir_texop_tex, uv, NULL, 3);

   nir_def *val = nir_fsat(
      &b, nir_fadd(&b, nir_fadd(&b, nir_channel(&b, t0, 0), nir_channel(&b, t1, 0)),
                   nir_fadd(&b, nir_channel(&b, t2, 0), nir_channel(&b, t3, 0))));
   nir_def *factor = nir_fsat(&b, nir_channel(&b, v0, 3));
   nir_def *prod = nir_fmul(&b, val, factor);

   nir_export_agx(&b, prod, .base = 8);
   EXPECT_FALSE(run_pass(b.shader));
   ralloc_free(b.shader);
}

TEST(GuardZeroMul, RejectsArbitraryDivergentFactor)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "reject_arbitrary_factor");
   b.shader->info.io_lowered = true;

   nir_def *v0 = emit_load_input_smooth(&b, 4, VARYING_SLOT_VAR0, 0);
   nir_def *uv = nir_vec2(&b, nir_channel(&b, v0, 0), nir_channel(&b, v0, 1));
   nir_def *lod = nir_imm_float(&b, 0.0f);
   nir_def *t0 = emit_tex_2d_simple(&b, nir_texop_txl, uv, lod, 0);
   nir_def *t1 = emit_tex_2d_simple(&b, nir_texop_txl, uv, lod, 1);
   nir_def *t2 = emit_tex_2d_simple(&b, nir_texop_txl, uv, lod, 2);
   nir_def *t3 = emit_tex_2d_simple(&b, nir_texop_txl, uv, lod, 3);

   nir_def *val = nir_fsat(
      &b, nir_fadd(&b, nir_fadd(&b, nir_channel(&b, t0, 0), nir_channel(&b, t1, 0)),
                   nir_fadd(&b, nir_channel(&b, t2, 0), nir_channel(&b, t3, 0))));
   /* Unclamped smooth varying is not zero-likely. */
   nir_def *prod = nir_fmul(&b, val, nir_channel(&b, v0, 2));

   nir_export_agx(&b, prod, .base = 8);
   EXPECT_FALSE(run_pass(b.shader));
   ralloc_free(b.shader);
}

TEST(GuardZeroMul, RejectsLowCostDivergentTexSlice)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "reject_low_cost_divergent_tex");
   b.shader->info.io_lowered = true;

   nir_def *v0 = emit_load_input_smooth(&b, 4, VARYING_SLOT_VAR0, 0);
   nir_def *uv = nir_vec2(&b, nir_channel(&b, v0, 0), nir_channel(&b, v0, 1));
   nir_def *lod = nir_imm_float(&b, 0.0f);
   /* 2 explicit txl ops behind a divergent factor must stay unguarded so we
    * do not serialize texture latency on normal material shaders. */
   nir_def *t0 = emit_tex_2d_simple(&b, nir_texop_txl, uv, lod, 0);
   nir_def *t1 = emit_tex_2d_simple(&b, nir_texop_txl, uv, lod, 1);

   nir_def *val = nir_fsat(&b, nir_fadd(&b, nir_channel(&b, t0, 0),
                                        nir_channel(&b, t1, 0)));
   nir_def *factor = nir_fsat(&b, nir_channel(&b, v0, 3));
   nir_def *prod = nir_fmul(&b, val, factor);

   nir_export_agx(&b, prod, .base = 8);
   EXPECT_FALSE(run_pass(b.shader));
   ralloc_free(b.shader);
}

TEST(GuardZeroMul, RejectsTrivialAluOnlySlice)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "reject_trivial_alu");
   b.shader->info.io_lowered = true;

   nir_def *v0 = emit_load_input_smooth(&b, 4, VARYING_SLOT_VAR0, 0);
   nir_def *val = nir_fsat(&b, nir_fadd(&b, nir_channel(&b, v0, 0),
                                        nir_channel(&b, v0, 1)));
   nir_def *factor = nir_fsat(&b, nir_channel(&b, v0, 3));
   nir_def *prod = nir_fmul(&b, val, factor);

   nir_export_agx(&b, prod, .base = 8);
   EXPECT_FALSE(run_pass(b.shader));
   ralloc_free(b.shader);
}

TEST(GuardZeroMul, RejectsTileStoreBeforeConsumer)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "reject_split_tile_store");
   b.shader->info.io_lowered = true;

   nir_def *v0 = emit_load_input_smooth(&b, 4, VARYING_SLOT_VAR0, 0);
   nir_def *uv = nir_vec2(&b, nir_channel(&b, v0, 0), nir_channel(&b, v0, 1));
   nir_def *lod = nir_imm_float(&b, 0.0f);
   nir_def *t0 = emit_tex_2d_simple(&b, nir_texop_txl, uv, lod, 0);
   nir_def *t1 = emit_tex_2d_simple(&b, nir_texop_txl, uv, lod, 1);
   nir_def *t2 = emit_tex_2d_simple(&b, nir_texop_txl, uv, lod, 2);
   nir_def *t3 = emit_tex_2d_simple(&b, nir_texop_txl, uv, lod, 3);

   nir_def *mask = nir_imm_intN_t(&b, 0xff, 16);
   agx_test_store_local_pixel_agx(&b, v0, mask, nir_undef(&b, 2, 16), 0, 0xf,
                                  PIPE_FORMAT_R8G8B8A8_UNORM);

   nir_def *val = nir_fsat(
      &b, nir_fadd(&b, nir_fadd(&b, nir_channel(&b, t0, 0), nir_channel(&b, t1, 0)),
                   nir_fadd(&b, nir_channel(&b, t2, 0), nir_channel(&b, t3, 0))));
   nir_def *factor = nir_fsat(&b, nir_channel(&b, v0, 3));
   nir_def *prod = nir_fmul(&b, val, factor);

   agx_test_store_local_pixel_agx(&b, nir_vec4(&b, prod, prod, prod, factor),
                                  mask, nir_undef(&b, 2, 16), 8, 0xf,
                                  PIPE_FORMAT_R8G8B8A8_UNORM);
   EXPECT_FALSE(run_pass(b.shader));
   ralloc_free(b.shader);
}

} // namespace
