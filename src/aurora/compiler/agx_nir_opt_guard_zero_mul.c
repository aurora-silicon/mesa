/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <float.h>
#include <math.h>
#include "agx_nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_control_flow.h"
#include "util/u_dynarray.h"

/*
 * Guard expensive zero-multiplied subgraphs and zero-weighted linear
 * combinations, including under strict floating-point controls
 * (exact / preserve:sz,inf,nan).
 *
 * Pattern A — Zero-multiplied expensive slice:
 *   Groups single-block scalar consumers of the form
 *     r_j = fmul(S_j, f_j)   or   r_j = ffma(S_j, f_j, base_j)
 *   either sharing a single zeroable factor `f` (e.g. monolithic inline blend
 *   `ffma(fsat(rgb), fsat(alpha), dst_term)` or depth fade `fsat(fade) * alpha`)
 *   or sharing an expensive exclusive slice root `S` (e.g. 4-tap PCF shadow
 *   comparison `txl`s feeding `fmul(shadow, lit_r/g/b)` and
 *   `fmul(bcsel(shadow < floor, floor, shadow), spec)`).
 *
 *   Under strict FP controls, each skipped slice value S_j is proven finite
 *   (and non-negative when preserve_signed_zero is set), with at most a small
 *   number of cheap runtime side-checks (e.g. `floor == +Inf` for max clamps)
 *   folded into the branch condition. When all factors are 0.0 and side-checks
 *   pass, `S_j * 0.0` is bit-exact with `0.0` (or `f_j` for signed zero).
 *
 * Pattern B — Zero-weighted linear combination (e.g. bilateral upsample):
 *   Groups single-block scalar channels of the form
 *     r_c = [scale *] sum_{k=0}^{K-1} (w_k * tap_{k,c})
 *   where the shared weights `w_k` (and optional normalization `scale`) come
 *   from an expensive multi-texture backward slice independent of `tap_{k,c}`
 *   and are proven finite (non-negative if preserve_signed_zero). When the
 *   bitwise OR of all tap words is zero (all taps are +0.0) and any runtime
 *   finiteness side-checks hold, the entire weight slice and sum are skipped
 *   and each channel yields +0.0 bit-exactly (preserving -0.0, NaN, and Inf
 *   by taking the slow path whenever any tap bit is set).
 *
 * Affine pixel-coordinate texture lowering on sink:
 *   When a fragment-stage implicit-LOD 2D `tex` inside an otherwise sinkable
 *   slice samples coordinates that are purely affine in `load_pixel_coord`
 *   (with quad-constant scale and offset), it is converted to `nir_texop_txd`
 *   with exact analytical gradients before moving into the guard `if`, keeping
 *   derivatives exact inside divergent control flow.
 */

#define AGX_GZM_MAX_CHANNELS    16
#define AGX_GZM_MAX_FACTORS     4
#define AGX_GZM_MAX_SIDE_CHECKS 4
#define AGX_GZM_MAX_TERMS       8
#define AGX_GZM_MAX_TAPS        32
#define AGX_GZM_MAX_SLICE       256
#define AGX_GZM_MAX_GROUPS      64
#define AGX_GZM_MAX_CHAIN_OPS   16
#define AGX_GZM_MAX_DERIVED     8
#define AGX_GZM_MAX_GRAD_FAC    4

/* Per-instruction pass_flags within a single block (uint8_t) */
#define FLAG_TRIED      (1u << 0)
#define FLAG_PINNED     (1u << 1)
#define FLAG_CONSUMER   (1u << 2)
#define FLAG_CAND       (1u << 3)
#define FLAG_IN_SLICE   (1u << 4)
#define FLAG_SUM_OP     (1u << 5)
#define FLAG_GUARD_COND (1u << 6)
#define FLAG_SINK_AFTER (1u << 7)
#define FLAG_WORK_MASK                                                         \
   (FLAG_PINNED | FLAG_CONSUMER | FLAG_CAND | FLAG_IN_SLICE | FLAG_SUM_OP |    \
    FLAG_GUARD_COND | FLAG_SINK_AFTER)
static_assert((FLAG_TRIED | FLAG_WORK_MASK) <= UINT8_MAX,
              "pass_flags must fit in nir_instr::pass_flags (uint8_t)");

enum side_check_kind {
   SIDE_CHECK_NOT_POS_INF = 0, /* slow path if val == +Inf */
   SIDE_CHECK_FINITE,          /* slow path if !(fabs(val) < +Inf) */
   SIDE_CHECK_FINITE_NONNEG,   /* slow path if !(val >= 0.0 && val < +Inf) */
};

struct side_check {
   nir_scalar val;
   enum side_check_kind kind;
};

struct side_check_list {
   struct side_check items[AGX_GZM_MAX_SIDE_CHECKS];
   unsigned count;
   bool overflow;
};

struct float_bounds {
   bool finite;
   bool nonneg;
   double lo;
   double hi;
};

struct slice_cost {
   unsigned total_instrs;
   unsigned tex;
   unsigned affine_tex;
   unsigned loads;
   unsigned sfu;
   unsigned alu;
   bool has_shadow_tex;
};

/* Product of up to AGX_GZM_MAX_GRAD_FAC quad-constant scalars, with sign. */
struct grad_term {
   bool is_zero;
   bool neg;
   nir_scalar factors[AGX_GZM_MAX_GRAD_FAC];
   unsigned num_factors;
};

struct affine_grad {
   struct grad_term dx;
   struct grad_term dy;
};

static inline bool
alu_is_fast_math(const nir_alu_instr *alu)
{
   return !(alu->fp_math_ctrl & (nir_fp_exact | nir_fp_preserve_sz_inf_nan));
}

static inline bool
alu_preserves_signed_zero(const nir_alu_instr *alu)
{
   return (alu->fp_math_ctrl & nir_fp_preserve_signed_zero) != 0;
}

static inline bool
is_scalar_float_def(const nir_def *def)
{
   return def->num_components == 1 &&
          (def->bit_size == 16 || def->bit_size == 32);
}

static inline double
max_finite_for_bits(unsigned bit_size)
{
   return bit_size == 16 ? 65504.0 : (double)FLT_MAX;
}

static inline bool
scalar_is_float_const(nir_scalar s, double val)
{
   s = nir_scalar_chase_movs(s);
   if (!nir_scalar_is_const(s))
      return false;
   if (s.def->bit_size != 16 && s.def->bit_size != 32)
      return false;
   return nir_scalar_as_float(s) == val;
}

static inline bool
def_has_single_instr_use(const nir_def *def, const nir_instr *user)
{
   if (!list_is_singular(&def->uses))
      return false;
   nir_src *use = list_first_entry(&def->uses, nir_src, use_link);
   return !nir_src_is_if(use) && nir_src_use_instr(use) == user;
}

static inline bool
def_dominates_point_in_block(const nir_def *def, const nir_block *block,
                             unsigned limit_idx)
{
   const nir_instr *di = nir_def_instr(def);
   if (di->block == block)
      return di->index < limit_idx;
   return nir_block_dominates(di->block, (nir_block *)block);
}

static bool
side_check_add(struct side_check_list *list, nir_scalar val,
               enum side_check_kind kind)
{
   if (!list)
      return false;

   val = nir_scalar_chase_movs(val);
   if (nir_scalar_is_const(val)) {
      double v = nir_scalar_as_float(val);
      if (kind == SIDE_CHECK_NOT_POS_INF)
         return !(isinf(v) && v > 0.0);
      if (kind == SIDE_CHECK_FINITE_NONNEG)
         return isfinite(v) && v >= 0.0;
      return isfinite(v);
   }

   for (unsigned i = 0; i < list->count; ++i) {
      if (nir_scalar_equal(list->items[i].val, val)) {
         if (kind > list->items[i].kind)
            list->items[i].kind = kind;
         return true;
      }
   }

   if (list->count >= AGX_GZM_MAX_SIDE_CHECKS) {
      list->overflow = true;
      return false;
   }

   list->items[list->count++] = (struct side_check){
      .val = val,
      .kind = kind,
   };
   return true;
}

static bool
is_readonly_reorderable_load(const nir_intrinsic_instr *intr)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_load_constant_agx:
   case nir_intrinsic_load_global_constant:
   case nir_intrinsic_load_ubo: {
      enum gl_access_qualifier access = nir_intrinsic_has_access(intr)
                                           ? nir_intrinsic_access(intr)
                                           : 0;
      return !(access & (ACCESS_VOLATILE | ACCESS_COHERENT | ACCESS_ATOMIC));
   }
   case nir_intrinsic_load_agx: {
      enum gl_access_qualifier access = nir_intrinsic_access(intr);
      return (access & ACCESS_CAN_REORDER) && (access & ACCESS_NON_WRITEABLE) &&
             !(access & (ACCESS_VOLATILE | ACCESS_COHERENT | ACCESS_ATOMIC));
   }
   default:
      return false;
   }
}

/* Check whether `s` is constant across a 2x2 pixel quad (uniform across the
 * subgroup, or built purely from constants, preamble loads, flat varying
 * coefficients, pure ALU, and readonly loads of quad-constant addresses). */
static bool
is_quad_const(nir_scalar s, unsigned depth)
{
   if (depth == 0)
      return false;

   s = nir_scalar_chase_movs(s);
   if (nir_scalar_is_const(s))
      return true;
   if (!s.def->divergent)
      return true;

   nir_instr *instr = nir_def_instr(s.def);
   if (instr->type == nir_instr_type_intrinsic) {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      switch (intr->intrinsic) {
      case nir_intrinsic_load_preamble:
      case nir_intrinsic_load_push_constant:
         return true;
      case nir_intrinsic_load_coefficients_agx:
         return nir_intrinsic_interp_mode(intr) == INTERP_MODE_FLAT;
      default:
         if (!is_readonly_reorderable_load(intr))
            return false;
         for (unsigned i = 0; i < nir_intrinsic_infos[intr->intrinsic].num_srcs;
              ++i) {
            nir_def *sd = intr->src[i].ssa;
            for (unsigned c = 0; c < sd->num_components; ++c) {
               if (!is_quad_const(nir_get_scalar(sd, c), depth - 1))
                  return false;
            }
         }
         return true;
      }
   }

   if (instr->type == nir_instr_type_alu) {
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      unsigned num_srcs = nir_op_infos[alu->op].num_inputs;
      for (unsigned i = 0; i < num_srcs; ++i) {
         if (nir_op_infos[alu->op].input_sizes[i] == 0) {
            nir_scalar src =
               nir_scalar_resolved(alu->src[i].src.ssa, alu->src[i].swizzle[s.comp]);
            if (!is_quad_const(src, depth - 1))
               return false;
         } else {
            for (unsigned c = 0; c < nir_op_infos[alu->op].input_sizes[i]; ++c) {
               nir_scalar src =
                  nir_scalar_resolved(alu->src[i].src.ssa, alu->src[i].swizzle[c]);
               if (!is_quad_const(src, depth - 1))
                  return false;
            }
         }
      }
      return true;
   }

   return false;
}

static inline struct grad_term
grad_term_zero(void)
{
   return (struct grad_term){ .is_zero = true };
}

static inline struct grad_term
grad_term_one(void)
{
   return (struct grad_term){ .is_zero = false, .neg = false, .num_factors = 0 };
}

static bool
grad_term_mul_scalar(struct grad_term *t, nir_scalar k)
{
   if (t->is_zero)
      return true;
   k = nir_scalar_chase_movs(k);
   if (nir_scalar_is_const(k)) {
      double v = nir_scalar_as_float(k);
      if (v == 0.0) {
         *t = grad_term_zero();
         return true;
      }
      if (v == 1.0)
         return true;
      if (v == -1.0) {
         t->neg = !t->neg;
         return true;
      }
   }
   if (t->num_factors >= AGX_GZM_MAX_GRAD_FAC)
      return false;
   t->factors[t->num_factors++] = k;
   return true;
}

/* Analyze `s` as an exact affine function of fragment pixel coordinates:
 *   s(px, py) = dx * px + dy * py + C(quad_const). */
static bool
analyze_affine_coord(nir_scalar s, struct affine_grad *out, unsigned depth)
{
   if (depth == 0)
      return false;

   s = nir_scalar_chase_movs(s);
   if (s.def->bit_size != 32)
      return false;

   if (is_quad_const(s, 10)) {
      out->dx = grad_term_zero();
      out->dy = grad_term_zero();
      return true;
   }

   nir_instr *instr = nir_def_instr(s.def);
   if (instr->type == nir_instr_type_intrinsic) {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      if (intr->intrinsic == nir_intrinsic_load_frag_coord) {
         if (s.comp == 0) {
            out->dx = grad_term_one();
            out->dy = grad_term_zero();
            return true;
         }
         if (s.comp == 1) {
            out->dx = grad_term_zero();
            out->dy = grad_term_one();
            return true;
         }
      }
      return false;
   }

   if (instr->type != nir_instr_type_alu)
      return false;

   nir_alu_instr *alu = nir_instr_as_alu(instr);
   switch (alu->op) {
   case nir_op_u2f32:
   case nir_op_i2f32: {
      nir_scalar src = nir_scalar_chase_alu_src(s, 0);
      nir_instr *si = nir_def_instr(src.def);
      if (si->type == nir_instr_type_intrinsic &&
          nir_instr_as_intrinsic(si)->intrinsic ==
             nir_intrinsic_load_pixel_coord) {
         if (src.comp == 0) {
            out->dx = grad_term_one();
            out->dy = grad_term_zero();
            return true;
         }
         if (src.comp == 1) {
            out->dx = grad_term_zero();
            out->dy = grad_term_one();
            return true;
         }
      }
      return false;
   }

   case nir_op_fneg: {
      if (!analyze_affine_coord(nir_scalar_chase_alu_src(s, 0), out, depth - 1))
         return false;
      if (!out->dx.is_zero)
         out->dx.neg = !out->dx.neg;
      if (!out->dy.is_zero)
         out->dy.neg = !out->dy.neg;
      return true;
   }

   case nir_op_fadd: {
      nir_scalar s0 = nir_scalar_chase_alu_src(s, 0);
      nir_scalar s1 = nir_scalar_chase_alu_src(s, 1);
      if (is_quad_const(s0, 10))
         return analyze_affine_coord(s1, out, depth - 1);
      if (is_quad_const(s1, 10))
         return analyze_affine_coord(s0, out, depth - 1);
      struct affine_grad g0, g1;
      if (!analyze_affine_coord(s0, &g0, depth - 1) ||
          !analyze_affine_coord(s1, &g1, depth - 1))
         return false;
      if ((g0.dx.is_zero || g1.dx.is_zero) &&
          (g0.dy.is_zero || g1.dy.is_zero)) {
         out->dx = g0.dx.is_zero ? g1.dx : g0.dx;
         out->dy = g0.dy.is_zero ? g1.dy : g0.dy;
         return true;
      }
      return false;
   }

   case nir_op_fmul: {
      nir_scalar s0 = nir_scalar_chase_alu_src(s, 0);
      nir_scalar s1 = nir_scalar_chase_alu_src(s, 1);
      if (is_quad_const(s0, 10)) {
         if (!analyze_affine_coord(s1, out, depth - 1))
            return false;
         return grad_term_mul_scalar(&out->dx, s0) &&
                grad_term_mul_scalar(&out->dy, s0);
      }
      if (is_quad_const(s1, 10)) {
         if (!analyze_affine_coord(s0, out, depth - 1))
            return false;
         return grad_term_mul_scalar(&out->dx, s1) &&
                grad_term_mul_scalar(&out->dy, s1);
      }
      return false;
   }

   case nir_op_ffma: {
      nir_scalar s0 = nir_scalar_chase_alu_src(s, 0);
      nir_scalar s1 = nir_scalar_chase_alu_src(s, 1);
      nir_scalar s2 = nir_scalar_chase_alu_src(s, 2);
      struct affine_grad prod;
      if (is_quad_const(s0, 10)) {
         if (!analyze_affine_coord(s1, &prod, depth - 1) ||
             !grad_term_mul_scalar(&prod.dx, s0) ||
             !grad_term_mul_scalar(&prod.dy, s0))
            return false;
      } else if (is_quad_const(s1, 10)) {
         if (!analyze_affine_coord(s0, &prod, depth - 1) ||
             !grad_term_mul_scalar(&prod.dx, s1) ||
             !grad_term_mul_scalar(&prod.dy, s1))
            return false;
      } else {
         return false;
      }

      if (is_quad_const(s2, 10)) {
         *out = prod;
         return true;
      }

      struct affine_grad add;
      if (!analyze_affine_coord(s2, &add, depth - 1))
         return false;
      if ((prod.dx.is_zero || add.dx.is_zero) &&
          (prod.dy.is_zero || add.dy.is_zero)) {
         out->dx = prod.dx.is_zero ? add.dx : prod.dx;
         out->dy = prod.dy.is_zero ? add.dy : prod.dy;
         return true;
      }
      return false;
   }

   default:
      return false;
   }
}

/* Check whether an implicit-LOD 2D fragment texture op can be converted to an
 * exact explicit-gradient `txd` when sunk into divergent control flow. */
static bool
tex_is_affine_pixel_coord_convertible(const nir_tex_instr *tex,
                                      mesa_shader_stage stage,
                                      struct affine_grad *gu_out,
                                      struct affine_grad *gv_out)
{
   if (stage != MESA_SHADER_FRAGMENT || tex->op != nir_texop_tex ||
       tex->sampler_dim != GLSL_SAMPLER_DIM_2D || tex->is_sparse ||
       tex->is_shadow)
      return false;

   unsigned expected_grad =
      (tex->is_array && !tex->array_is_lowered_cube)
         ? tex->coord_components - 1
         : tex->coord_components;
   if (expected_grad != 2)
      return false;

   int coord_idx = -1;
   for (unsigned i = 0; i < tex->num_srcs; ++i) {
      switch (tex->src[i].src_type) {
      case nir_tex_src_backend1:
      case nir_tex_src_coord:
         coord_idx = (int)i;
         break;
      case nir_tex_src_backend2:
         if (!nir_src_is_const(tex->src[i].src))
            return false;
         break;
      case nir_tex_src_texture_offset:
      case nir_tex_src_sampler_offset:
      case nir_tex_src_texture_handle:
      case nir_tex_src_sampler_handle:
         break;
      default:
         return false;
      }
   }

   if (coord_idx < 0)
      return false;

   nir_def *coord = tex->src[coord_idx].src.ssa;
   if (coord->bit_size != 32 || coord->num_components < 2)
      return false;

   struct affine_grad gu, gv;
   if (!analyze_affine_coord(nir_scalar_resolved(coord, 0), &gu, 12) ||
       !analyze_affine_coord(nir_scalar_resolved(coord, 1), &gv, 12))
      return false;

   if (gu_out)
      *gu_out = gu;
   if (gv_out)
      *gv_out = gv;
   return true;
}

static nir_def *
emit_grad_term(nir_builder *b, const struct grad_term *t)
{
   if (t->is_zero)
      return nir_imm_float(b, 0.0f);

   nir_def *val = NULL;
   if (t->num_factors == 0) {
      val = nir_imm_float(b, 1.0f);
   } else {
      val = nir_channel(b, t->factors[0].def, t->factors[0].comp);
      for (unsigned i = 1; i < t->num_factors; ++i) {
         nir_def *f = nir_channel(b, t->factors[i].def, t->factors[i].comp);
         val = nir_fmul(b, val, f);
      }
   }

   if (t->neg)
      val = nir_fneg(b, val);
   return val;
}

static void
convert_affine_tex_to_txd(nir_builder *b, nir_tex_instr *tex,
                          mesa_shader_stage stage)
{
   struct affine_grad gu, gv;
   bool ok = tex_is_affine_pixel_coord_convertible(tex, stage, &gu, &gv);
   assert(ok);
   if (!ok)
      return;

   b->cursor = nir_before_instr(&tex->instr);
   nir_def *du_dx = emit_grad_term(b, &gu.dx);
   nir_def *dv_dx = emit_grad_term(b, &gv.dx);
   nir_def *du_dy = emit_grad_term(b, &gu.dy);
   nir_def *dv_dy = emit_grad_term(b, &gv.dy);

   nir_def *ddx = nir_vec2(b, du_dx, dv_dx);
   nir_def *ddy = nir_vec2(b, du_dy, dv_dy);
   nir_tex_instr_add_src(tex, nir_tex_src_ddx, ddx);
   nir_tex_instr_add_src(tex, nir_tex_src_ddy, ddy);
   tex->op = nir_texop_txd;
}

/* Match a sign-bit-only 32-bit mask (0, 0x80000000, or bcsel of them). */
static bool
is_sign_bit_only_mask(nir_scalar s, unsigned bit_size)
{
   s = nir_scalar_chase_movs(s);
   uint64_t sign_bit = 1ull << (bit_size - 1);
   if (nir_scalar_is_const(s)) {
      uint64_t u = nir_scalar_as_uint(s);
      return u == 0 || u == sign_bit;
   }
   if (!nir_scalar_is_alu(s))
      return false;
   nir_op op = nir_scalar_alu_op(s);
   if (op == nir_op_bcsel) {
      return is_sign_bit_only_mask(nir_scalar_chase_alu_src(s, 1), bit_size) &&
             is_sign_bit_only_mask(nir_scalar_chase_alu_src(s, 2), bit_size);
   }
   if (op == nir_op_iand) {
      nir_scalar s0 = nir_scalar_chase_alu_src(s, 0);
      nir_scalar s1 = nir_scalar_chase_alu_src(s, 1);
      if (nir_scalar_is_const(s0) && (nir_scalar_as_uint(s0) & ~sign_bit) == 0)
         return true;
      if (nir_scalar_is_const(s1) && (nir_scalar_as_uint(s1) & ~sign_bit) == 0)
         return true;
   }
   return false;
}

/* Match `x - floor(x)` (either operand order of fadd with fneg(ffloor(x))),
 * returning `x` in `x_out`. */
static bool
match_fract_diff(nir_scalar s0, nir_scalar s1, nir_scalar *x_out)
{
   for (unsigned i = 0; i < 2; ++i) {
      nir_scalar a = i == 0 ? s0 : s1;
      nir_scalar b = i == 0 ? s1 : s0;
      a = nir_scalar_chase_movs(a);
      b = nir_scalar_chase_movs(b);
      if (!nir_scalar_is_alu(b) || nir_scalar_alu_op(b) != nir_op_fneg)
         continue;
      nir_scalar fl = nir_scalar_chase_alu_src(b, 0);
      if (!nir_scalar_is_alu(fl) || nir_scalar_alu_op(fl) != nir_op_ffloor)
         continue;
      nir_scalar fl_arg = nir_scalar_chase_alu_src(fl, 0);
      if (nir_scalar_equal(fl_arg, a)) {
         *x_out = a;
         return true;
      }
   }
   return false;
}

/* Match `fmax_agx(x, c)` / `fmax(x, c)` where `c` is a finite positive
 * constant, returning `c`. On AGX, fmax/fmax_agx implement IEEE maxNum so
 * fmax_agx(NaN, c) == c and fmax_agx(+Inf, c) == +Inf. */
static bool
match_fmax_pos_const(nir_scalar s, double *eps_out)
{
   s = nir_scalar_chase_movs(s);
   if (!nir_scalar_is_alu(s))
      return false;
   nir_op op = nir_scalar_alu_op(s);
   if (op != nir_op_fmax && op != nir_op_fmax_agx)
      return false;

   for (unsigned i = 0; i < 2; ++i) {
      nir_scalar c = nir_scalar_chase_alu_src(s, i);
      if (nir_scalar_is_const(c)) {
         double v = nir_scalar_as_float(c);
         if (isfinite(v) && v >= 1e-10) {
            *eps_out = v;
            return true;
         }
      }
   }
   return false;
}

/* Conservatively prove finite (and optionally non-negative) bounds for `s`.
 * When `side_checks` is non-NULL, may record cheap runtime side-checks on
 * values dominating `(block, limit_idx)` that are NOT allowed to depend on
 * textures inside `block`. */
static struct float_bounds
prove_scalar_bounds(nir_scalar s, const nir_block *block, unsigned limit_idx,
                    struct side_check_list *side_checks, unsigned depth)
{
   struct float_bounds unknown = { .finite = false };
   if (depth == 0)
      return unknown;

   s = nir_scalar_chase_movs(s);
   if (s.def->bit_size != 16 && s.def->bit_size != 32)
      return unknown;

   const double max_fin = max_finite_for_bits(s.def->bit_size);
   const double safe_fin = max_fin * 0.5;

   if (nir_scalar_is_const(s)) {
      double v = nir_scalar_as_float(s);
      if (!isfinite(v))
         return unknown;
      return (struct float_bounds){
         .finite = true,
         .nonneg = v >= 0.0 && !signbit(v),
         .lo = v,
         .hi = v,
      };
   }

   nir_instr *instr = nir_def_instr(s.def);
   if (instr->type == nir_instr_type_tex) {
      nir_tex_instr *tex = nir_instr_as_tex(instr);
      /* Shadow comparison samples always yield a value in [0.0, 1.0]. */
      if (tex->is_shadow && !tex->is_sparse &&
          (tex->op == nir_texop_txl || tex->op == nir_texop_tex ||
           tex->op == nir_texop_txd || tex->op == nir_texop_txb ||
           tex->op == nir_texop_tg4)) {
         return (struct float_bounds){
            .finite = true,
            .nonneg = true,
            .lo = 0.0,
            .hi = 1.0,
         };
      }
      return unknown;
   }

   if (instr->type != nir_instr_type_alu)
      return unknown;

   nir_alu_instr *alu = nir_instr_as_alu(instr);
   switch (alu->op) {
   case nir_op_fsat:
      /* On AGX, 32-bit fsat lowers to fadd.sat(x, -0.0) which clamps -0.0,
       * <0, NaN to +0.0 and >1 to 1.0. For 16-bit fsat stay conservative on
       * signed zero. */
      return (struct float_bounds){
         .finite = true,
         .nonneg = s.def->bit_size == 32,
         .lo = 0.0,
         .hi = 1.0,
      };

   case nir_op_f2f16:
   case nir_op_f2f32: {
      struct float_bounds a =
         prove_scalar_bounds(nir_scalar_chase_alu_src(s, 0), block, limit_idx,
                             side_checks, depth - 1);
      if (!a.finite)
         return unknown;
      if (fabs(a.lo) > safe_fin || fabs(a.hi) > safe_fin)
         return unknown;
      return (struct float_bounds){
         .finite = true,
         .nonneg = a.nonneg,
         .lo = a.lo,
         .hi = a.hi,
      };
   }

   case nir_op_fneg: {
      struct float_bounds a =
         prove_scalar_bounds(nir_scalar_chase_alu_src(s, 0), block, limit_idx,
                             side_checks, depth - 1);
      if (!a.finite)
         return unknown;
      return (struct float_bounds){
         .finite = true,
         .nonneg = a.hi < 0.0,
         .lo = -a.hi,
         .hi = -a.lo,
      };
   }

   case nir_op_fabs: {
      struct float_bounds a =
         prove_scalar_bounds(nir_scalar_chase_alu_src(s, 0), block, limit_idx,
                             side_checks, depth - 1);
      if (!a.finite)
         return unknown;
      double lo = a.lo >= 0.0 ? a.lo : (a.hi <= 0.0 ? -a.hi : 0.0);
      double hi = fmax(fabs(a.lo), fabs(a.hi));
      return (struct float_bounds){
         .finite = true,
         .nonneg = true,
         .lo = lo,
         .hi = hi,
      };
   }

   case nir_op_fadd: {
      nir_scalar s0 = nir_scalar_chase_alu_src(s, 0);
      nir_scalar s1 = nir_scalar_chase_alu_src(s, 1);

      /* Special case: x - floor(x) is in [0.0, 1.0] whenever x is finite. */
      nir_scalar fx;
      if (match_fract_diff(s0, s1, &fx)) {
         struct float_bounds fb =
            prove_scalar_bounds(fx, block, limit_idx, NULL, depth - 1);
         if (fb.finite) {
            return (struct float_bounds){
               .finite = true,
               .nonneg = true,
               .lo = 0.0,
               .hi = 1.0,
            };
         }
         /* Strip fabs() if present so the side-check checks the base value. */
         nir_scalar base = fx;
         if (nir_scalar_is_alu(base) && nir_scalar_alu_op(base) == nir_op_fabs)
            base = nir_scalar_chase_alu_src(base, 0);
         if (side_checks &&
             def_dominates_point_in_block(base.def, block, limit_idx) &&
             side_check_add(side_checks, base, SIDE_CHECK_FINITE)) {
            return (struct float_bounds){
               .finite = true,
               .nonneg = true,
               .lo = 0.0,
               .hi = 1.0,
            };
         }
      }

      struct float_bounds a =
         prove_scalar_bounds(s0, block, limit_idx, side_checks, depth - 1);
      if (!a.finite)
         return unknown;
      struct float_bounds b =
         prove_scalar_bounds(s1, block, limit_idx, side_checks, depth - 1);
      if (!b.finite)
         return unknown;

      double lo = a.lo + b.lo;
      double hi = a.hi + b.hi;
      if (!isfinite(lo) || !isfinite(hi) || fabs(lo) > safe_fin ||
          fabs(hi) > safe_fin)
         return unknown;
      return (struct float_bounds){
         .finite = true,
         .nonneg = lo >= 0.0 && (a.nonneg || b.nonneg || lo > 0.0),
         .lo = lo,
         .hi = hi,
      };
   }

   case nir_op_fmul: {
      struct float_bounds a =
         prove_scalar_bounds(nir_scalar_chase_alu_src(s, 0), block, limit_idx,
                             side_checks, depth - 1);
      if (!a.finite)
         return unknown;
      struct float_bounds b =
         prove_scalar_bounds(nir_scalar_chase_alu_src(s, 1), block, limit_idx,
                             side_checks, depth - 1);
      if (!b.finite)
         return unknown;

      double p0 = a.lo * b.lo;
      double p1 = a.lo * b.hi;
      double p2 = a.hi * b.lo;
      double p3 = a.hi * b.hi;
      double lo = fmin(fmin(p0, p1), fmin(p2, p3));
      double hi = fmax(fmax(p0, p1), fmax(p2, p3));
      if (!isfinite(lo) || !isfinite(hi) || fabs(lo) > safe_fin ||
          fabs(hi) > safe_fin)
         return unknown;
      return (struct float_bounds){
         .finite = true,
         .nonneg = (a.nonneg && b.nonneg) || lo > 0.0,
         .lo = lo,
         .hi = hi,
      };
   }

   case nir_op_ffma: {
      struct float_bounds a =
         prove_scalar_bounds(nir_scalar_chase_alu_src(s, 0), block, limit_idx,
                             side_checks, depth - 1);
      if (!a.finite)
         return unknown;
      struct float_bounds b =
         prove_scalar_bounds(nir_scalar_chase_alu_src(s, 1), block, limit_idx,
                             side_checks, depth - 1);
      if (!b.finite)
         return unknown;
      struct float_bounds c =
         prove_scalar_bounds(nir_scalar_chase_alu_src(s, 2), block, limit_idx,
                             side_checks, depth - 1);
      if (!c.finite)
         return unknown;

      double p0 = a.lo * b.lo;
      double p1 = a.lo * b.hi;
      double p2 = a.hi * b.lo;
      double p3 = a.hi * b.hi;
      double lo = fmin(fmin(p0, p1), fmin(p2, p3)) + c.lo;
      double hi = fmax(fmax(p0, p1), fmax(p2, p3)) + c.hi;
      if (!isfinite(lo) || !isfinite(hi) || fabs(lo) > safe_fin ||
          fabs(hi) > safe_fin)
         return unknown;
      return (struct float_bounds){
         .finite = true,
         .nonneg = lo >= 0.0 && (c.nonneg || (a.nonneg && b.nonneg) || lo > 0.0),
         .lo = lo,
         .hi = hi,
      };
   }

   case nir_op_fmin:
   case nir_op_fmin_agx:
   case nir_op_fmax:
   case nir_op_fmax_agx: {
      nir_scalar s0 = nir_scalar_chase_alu_src(s, 0);
      nir_scalar s1 = nir_scalar_chase_alu_src(s, 1);
      struct side_check_list saved = side_checks ? *side_checks
                                                 : (struct side_check_list){0};
      struct float_bounds a =
         prove_scalar_bounds(s0, block, limit_idx, side_checks, depth - 1);
      struct float_bounds b =
         prove_scalar_bounds(s1, block, limit_idx, side_checks, depth - 1);
      bool is_max = alu->op == nir_op_fmax || alu->op == nir_op_fmax_agx;
      if (a.finite && b.finite) {
         double lo = is_max ? fmax(a.lo, b.lo) : fmin(a.lo, b.lo);
         double hi = is_max ? fmax(a.hi, b.hi) : fmin(a.hi, b.hi);
         return (struct float_bounds){
            .finite = true,
            .nonneg = (a.nonneg && b.nonneg) || lo > 0.0,
            .lo = lo,
            .hi = hi,
         };
      }

      /* On AGX, fmax/fmax_agx implement IEEE maxNum: maxNum(finite, NaN) ==
       * finite and maxNum(finite, -Inf) == finite, so checking the other
       * operand != +Inf proves finiteness in [fin.lo, max_fin]. */
      if (is_max && side_checks && (a.finite != b.finite)) {
         struct float_bounds fin = a.finite ? a : b;
         nir_scalar other = a.finite ? s1 : s0;
         if (def_dominates_point_in_block(other.def, block, limit_idx) &&
             side_check_add(side_checks, other, SIDE_CHECK_NOT_POS_INF)) {
            return (struct float_bounds){
               .finite = true,
               .nonneg = fin.lo > 0.0,
               .lo = fin.lo,
               .hi = max_fin,
            };
         }
      }

      if (side_checks)
         *side_checks = saved;
      return unknown;
   }

   case nir_op_frcp: {
      nir_scalar arg = nir_scalar_chase_alu_src(s, 0);
      double eps = 0.0;
      if (match_fmax_pos_const(arg, &eps)) {
         double hi = 1.0 / eps;
         if (isfinite(hi) && hi <= safe_fin) {
            return (struct float_bounds){
               .finite = true,
               .nonneg = true,
               .lo = 0.0,
               .hi = hi,
            };
         }
      }
      struct float_bounds a =
         prove_scalar_bounds(arg, block, limit_idx, side_checks, depth - 1);
      if (a.finite && a.lo >= 1e-10) {
         double lo = 1.0 / a.hi;
         double hi = 1.0 / a.lo;
         if (isfinite(lo) && isfinite(hi) && hi <= safe_fin) {
            return (struct float_bounds){
               .finite = true,
               .nonneg = true,
               .lo = lo,
               .hi = hi,
            };
         }
      }
      return unknown;
   }

   case nir_op_ixor: {
      nir_scalar s0 = nir_scalar_chase_alu_src(s, 0);
      nir_scalar s1 = nir_scalar_chase_alu_src(s, 1);
      const uint64_t sign_bit = s.def->bit_size == 16 ? 0x8000ull : 0x80000000ull;
      for (unsigned i = 0; i < 2; ++i) {
         nir_scalar val = i == 0 ? s0 : s1;
         nir_scalar mask = i == 0 ? s1 : s0;
         if (!is_sign_bit_only_mask(mask, s.def->bit_size))
            continue;
         struct float_bounds a =
            prove_scalar_bounds(val, block, limit_idx, side_checks, depth - 1);
         if (!a.finite)
            continue;

         /* Match sign restoration `ixor(val, bcsel(fge(x, 0.0), 0, sign_bit))`
          * or `ixor(val, bcsel(flt(x, 0.0), sign_bit, 0))`: when `val` is
          * non-negative and `x >= 0.0 && x < +Inf` (note IEEE-754 `fge(-0.0,
          * 0.0)` is true and `flt(-0.0, 0.0)` is false), the mask is 0 so the
          * result equals `val` and stays non-negative. */
         nir_scalar m = nir_scalar_chase_movs(mask);
         if (a.nonneg && side_checks && nir_scalar_is_alu(m) &&
             nir_scalar_alu_op(m) == nir_op_bcsel) {
            nir_scalar mc = nir_scalar_chase_alu_src(m, 0);
            nir_scalar mt = nir_scalar_chase_alu_src(m, 1);
            nir_scalar mf = nir_scalar_chase_alu_src(m, 2);
            if (nir_scalar_is_alu(mc) && nir_scalar_is_const(mt) &&
                nir_scalar_is_const(mf)) {
               nir_op mcop = nir_scalar_alu_op(mc);
               uint64_t tv = nir_scalar_as_uint(mt);
               uint64_t fv = nir_scalar_as_uint(mf);
               nir_scalar x = {0};
               bool matched_nonneg = false;
               if (mcop == nir_op_fge && tv == 0 && fv == sign_bit &&
                   scalar_is_float_const(nir_scalar_chase_alu_src(mc, 1), 0.0)) {
                  x = nir_scalar_chase_alu_src(mc, 0);
                  matched_nonneg = true;
               } else if (mcop == nir_op_flt && tv == sign_bit && fv == 0 &&
                          scalar_is_float_const(nir_scalar_chase_alu_src(mc, 1),
                                                0.0)) {
                  x = nir_scalar_chase_alu_src(mc, 0);
                  matched_nonneg = true;
               }
               if (matched_nonneg &&
                   def_dominates_point_in_block(x.def, block, limit_idx) &&
                   side_check_add(side_checks, x, SIDE_CHECK_FINITE_NONNEG)) {
                  return a;
               }
            }
         }

         double mag = fmax(fabs(a.lo), fabs(a.hi));
         return (struct float_bounds){
            .finite = true,
            .nonneg = false,
            .lo = -mag,
            .hi = mag,
         };
      }
      return unknown;
   }

   case nir_op_bcsel: {
      nir_scalar cond = nir_scalar_chase_alu_src(s, 0);
      nir_scalar t_val = nir_scalar_chase_alu_src(s, 1);
      nir_scalar f_val = nir_scalar_chase_alu_src(s, 2);

      struct side_check_list saved = side_checks ? *side_checks
                                                 : (struct side_check_list){0};
      struct float_bounds bt =
         prove_scalar_bounds(t_val, block, limit_idx, side_checks, depth - 1);
      struct float_bounds bf =
         prove_scalar_bounds(f_val, block, limit_idx, side_checks, depth - 1);
      if (bt.finite && bf.finite) {
         double lo = fmin(bt.lo, bf.lo);
         double hi = fmax(bt.hi, bf.hi);
         return (struct float_bounds){
            .finite = true,
            .nonneg = (bt.nonneg && bf.nonneg) || lo > 0.0,
            .lo = lo,
            .hi = hi,
         };
      }

      /* Restore side_checks before trying max-clamp pattern. */
      if (side_checks)
         *side_checks = saved;

      /* Match max(a, x) = bcsel(flt(a, x), x, a) or bcsel(fge(x, a), x, a)
       * where `a` is provably finite: `x` is only selected when `x > a` (or
       * `x >= a`), so `x` cannot be NaN or < a.lo; checking `x != +Inf` proves
       * the result lies in [a.lo, max_fin]. For strict `flt`, `x > a >= 0`
       * cannot be -0.0; for `fge`, require `a.lo > 0.0` to rule out -0.0. */
      if (side_checks && nir_scalar_is_alu(cond)) {
         nir_op cop = nir_scalar_alu_op(cond);
         if (cop == nir_op_flt || cop == nir_op_fge) {
            nir_scalar c0 = nir_scalar_chase_alu_src(cond, 0);
            nir_scalar c1 = nir_scalar_chase_alu_src(cond, 1);
            bool matches_max =
               (cop == nir_op_flt && nir_scalar_equal(c0, f_val) &&
                nir_scalar_equal(c1, t_val)) ||
               (cop == nir_op_fge && nir_scalar_equal(c0, t_val) &&
                nir_scalar_equal(c1, f_val));
            if (matches_max) {
               struct float_bounds ba = prove_scalar_bounds(
                  f_val, block, limit_idx, side_checks, depth - 1);
               if (ba.finite &&
                   def_dominates_point_in_block(t_val.def, block, limit_idx) &&
                   side_check_add(side_checks, t_val, SIDE_CHECK_NOT_POS_INF)) {
                  return (struct float_bounds){
                     .finite = true,
                     .nonneg = cop == nir_op_flt ? ba.nonneg : (ba.lo > 0.0),
                     .lo = ba.lo,
                     .hi = max_fin,
                  };
               }
            }
         }
      }

      if (side_checks)
         *side_checks = saved;
      return unknown;
   }

   default:
      return unknown;
   }
}

/* Heuristic: returns true when `s` is clamped to exact 0.0 over a region of
 * inputs (fsat, fmax(..., 0), bcsel(..., 0), product with clamped-at-zero). */
static bool
scalar_is_clamped_at_zero(nir_scalar s, unsigned depth)
{
   if (depth == 0)
      return false;

   s = nir_scalar_chase_movs(s);
   if (nir_scalar_is_const(s))
      return false;
   if (s.def->bit_size != 16 && s.def->bit_size != 32)
      return false;

   if (!nir_scalar_is_alu(s))
      return false;

   nir_op op = nir_scalar_alu_op(s);
   switch (op) {
   case nir_op_fsat:
      return true;
   case nir_op_fmax:
   case nir_op_fmax_agx: {
      nir_scalar s0 = nir_scalar_chase_alu_src(s, 0);
      nir_scalar s1 = nir_scalar_chase_alu_src(s, 1);
      if (scalar_is_float_const(s0, 0.0) || scalar_is_float_const(s1, 0.0))
         return true;
      return scalar_is_clamped_at_zero(s0, depth - 1) &&
             scalar_is_clamped_at_zero(s1, depth - 1);
   }
   case nir_op_fmin:
   case nir_op_fmin_agx: {
      nir_scalar s0 = nir_scalar_chase_alu_src(s, 0);
      nir_scalar s1 = nir_scalar_chase_alu_src(s, 1);
      if (scalar_is_clamped_at_zero(s0, depth - 1) &&
          ((nir_scalar_is_const(s1) && nir_scalar_as_float(s1) > 0.0) ||
           scalar_is_clamped_at_zero(s1, depth - 1)))
         return true;
      if (scalar_is_clamped_at_zero(s1, depth - 1) &&
          ((nir_scalar_is_const(s0) && nir_scalar_as_float(s0) > 0.0) ||
           scalar_is_clamped_at_zero(s0, depth - 1)))
         return true;
      return false;
   }
   case nir_op_bcsel: {
      nir_scalar s1 = nir_scalar_chase_alu_src(s, 1);
      nir_scalar s2 = nir_scalar_chase_alu_src(s, 2);
      return scalar_is_float_const(s1, 0.0) ||
             scalar_is_float_const(s2, 0.0) ||
             scalar_is_clamped_at_zero(s1, depth - 1) ||
             scalar_is_clamped_at_zero(s2, depth - 1);
   }
   case nir_op_fmul: {
      nir_scalar s0 = nir_scalar_chase_alu_src(s, 0);
      nir_scalar s1 = nir_scalar_chase_alu_src(s, 1);
      return scalar_is_clamped_at_zero(s0, depth - 1) ||
             scalar_is_clamped_at_zero(s1, depth - 1);
   }
   case nir_op_f2f16:
   case nir_op_f2f32:
      return scalar_is_clamped_at_zero(nir_scalar_chase_alu_src(s, 0), depth - 1);
   default:
      return false;
   }
}

/* Heuristic: returns true when `s` is a texture alpha channel (`.w` of a 4-comp
 * sample) or a 1D clamped-input LUT sample (e.g. radial light attenuation LUT
 * indexed by `fsat(dist_sq)`), or a product thereof. */
static bool
scalar_is_zero_likely_sample(nir_scalar s, unsigned depth)
{
   if (depth == 0)
      return false;

   s = nir_scalar_chase_movs(s);
   if (nir_scalar_is_const(s))
      return false;

   nir_instr *instr = nir_def_instr(s.def);
   if (instr->type == nir_instr_type_tex) {
      nir_tex_instr *tex = nir_instr_as_tex(instr);
      /* Sprite/particle/decal alpha channel `.w` */
      if (s.def->num_components == 4 && s.comp == 3)
         return true;
      /* 1D attenuation LUT sampled with a saturated coordinate */
      if (tex->op == nir_texop_txl) {
         int cidx = nir_tex_instr_src_index(tex, nir_tex_src_backend1);
         if (cidx < 0)
            cidx = nir_tex_instr_src_index(tex, nir_tex_src_coord);
         if (cidx >= 0) {
            nir_scalar u = nir_scalar_resolved(tex->src[cidx].src.ssa, 0);
            if (scalar_is_clamped_at_zero(u, 4))
               return true;
         }
      }
      return false;
   }

   if (instr->type == nir_instr_type_alu) {
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      if (alu->op == nir_op_fmul) {
         return scalar_is_zero_likely_sample(nir_scalar_chase_alu_src(s, 0),
                                             depth - 1) ||
                scalar_is_zero_likely_sample(nir_scalar_chase_alu_src(s, 1),
                                             depth - 1);
      }
      if (alu->op == nir_op_f2f16 || alu->op == nir_op_f2f32) {
         return scalar_is_zero_likely_sample(nir_scalar_chase_alu_src(s, 0),
                                             depth - 1);
      }
   }

   return false;
}

static bool
factor_is_zero_likely(nir_scalar f, bool allow_sample_mask)
{
   f = nir_scalar_chase_movs(f);
   if (nir_scalar_is_const(f))
      return false;
   if (scalar_is_clamped_at_zero(f, 8))
      return true;
   if (allow_sample_mask && scalar_is_zero_likely_sample(f, 4))
      return true;
   return false;
}

static bool
is_explicit_deriv_free_tex(const nir_tex_instr *tex)
{
   if (nir_tex_instr_has_implicit_derivative(tex))
      return false;

   switch (tex->op) {
   case nir_texop_txl:
   case nir_texop_txd:
   case nir_texop_txf:
   case nir_texop_txf_ms:
   case nir_texop_tg4:
      return true;
   default:
      return false;
   }
}

static bool
instr_can_move_into_guard(const nir_instr *instr, mesa_shader_stage stage,
                          bool *is_affine_tex_out)
{
   if (is_affine_tex_out)
      *is_affine_tex_out = false;

   switch (instr->type) {
   case nir_instr_type_alu:
   case nir_instr_type_load_const:
      return true;
   case nir_instr_type_tex: {
      const nir_tex_instr *tex = nir_instr_as_tex(instr);
      if (is_explicit_deriv_free_tex(tex))
         return true;
      if (tex_is_affine_pixel_coord_convertible(tex, stage, NULL, NULL)) {
         if (is_affine_tex_out)
            *is_affine_tex_out = true;
         return true;
      }
      return false;
   }
   case nir_instr_type_intrinsic: {
      const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      switch (intr->intrinsic) {
      case nir_intrinsic_load_preamble:
      case nir_intrinsic_load_pixel_coord:
      case nir_intrinsic_load_frag_coord:
      case nir_intrinsic_bindless_image_agx:
      case nir_intrinsic_bindless_sampler_agx:
         return true;
      default:
         return is_readonly_reorderable_load(intr);
      }
   }
   default:
      return false;
   }
}

static void
account_instr_cost(const nir_instr *instr, bool is_affine_tex,
                   struct slice_cost *cost)
{
   cost->total_instrs++;

   switch (instr->type) {
   case nir_instr_type_tex: {
      const nir_tex_instr *tex = nir_instr_as_tex(instr);
      cost->tex++;
      if (is_affine_tex)
         cost->affine_tex++;
      if (tex->is_shadow)
         cost->has_shadow_tex = true;
      break;
   }
   case nir_instr_type_intrinsic: {
      const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      if (is_readonly_reorderable_load(intr))
         cost->loads++;
      break;
   }
   case nir_instr_type_alu: {
      const nir_alu_instr *alu = nir_instr_as_alu(instr);
      switch (alu->op) {
      case nir_op_mov:
      case nir_op_vec2:
      case nir_op_vec3:
      case nir_op_vec4:
      case nir_op_vec5:
      case nir_op_vec8:
      case nir_op_vec16:
      case nir_op_fneg:
      case nir_op_fabs:
         break;
      case nir_op_fsqrt:
      case nir_op_frsq:
      case nir_op_frcp:
      case nir_op_flog2:
      case nir_op_fexp2:
      case nir_op_fsin:
      case nir_op_fcos:
      case nir_op_fpow:
         cost->sfu++;
         cost->alu++;
         break;
      default:
         cost->alu++;
         break;
      }
      break;
   }
   default:
      break;
   }
}

struct seed_ctx {
   nir_block *block;
   unsigned limit_idx;
};

static bool
mark_src_candidate(nir_src *src, void *state)
{
   struct seed_ctx *ctx = state;
   nir_instr *di = nir_def_instr(src->ssa);
   if (di->block == ctx->block && di->index < ctx->limit_idx &&
       !(di->pass_flags & (FLAG_PINNED | FLAG_CONSUMER | FLAG_SUM_OP)))
      di->pass_flags |= FLAG_CAND;
   return true;
}

/* Check whether an enclosing nir_if already checks a condition referencing all
 * of `guard_defs` (or proves a single factor != 0.0), so fixpoint iterations
 * never nest redundant guards. */
static bool
cond_tree_mentions_def(nir_def *cond, const nir_def *target, unsigned depth)
{
   if (depth == 0)
      return false;
   if (cond == target)
      return true;
   nir_instr *ci = nir_def_instr(cond);
   if (ci->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *alu = nir_instr_as_alu(ci);
   unsigned n = nir_op_infos[alu->op].num_inputs;
   for (unsigned i = 0; i < n; ++i) {
      if (cond_tree_mentions_def(alu->src[i].src.ssa, target, depth - 1))
         return true;
   }
   return false;
}

static bool
enclosing_if_guards_defs(nir_block *block, const nir_scalar *defs,
                         unsigned num_defs)
{
   if (num_defs == 0)
      return false;

   nir_cf_node *child = &block->cf_node;
   for (nir_cf_node *parent = child->parent; parent;
        child = parent, parent = parent->parent) {
      if (parent->type != nir_cf_node_if)
         continue;

      nir_if *nif = nir_cf_node_as_if(parent);
      bool in_then = false;
      foreach_list_typed(nir_cf_node, n, node, &nif->then_list) {
         if (n == child) {
            in_then = true;
            break;
         }
      }
      if (!in_then)
         continue;

      bool all_mentioned = true;
      for (unsigned i = 0; i < num_defs; ++i) {
         nir_scalar s = nir_scalar_chase_movs(defs[i]);
         if (!cond_tree_mentions_def(nif->condition.ssa, s.def, 12)) {
            all_mentioned = false;
            break;
         }
      }
      if (all_mentioned)
         return true;
   }

   return false;
}

static bool
root_has_external_use_at_or_before(const nir_def *def, const nir_block *block,
                                   unsigned limit_idx, uint32_t internal_flags)
{
   nir_foreach_use_including_if(use, def) {
      if (nir_src_is_if(use))
         continue;
      nir_instr *ui = nir_src_use_instr(use);
      if (ui->block == block && ui->index <= limit_idx &&
          !(ui->pass_flags & internal_flags))
         return true;
   }
   return false;
}

static nir_def *
emit_side_checks_or(nir_builder *b, nir_def *cond,
                    const struct side_check_list *side_checks)
{
   for (unsigned i = 0; i < side_checks->count; ++i) {
      const struct side_check *sc = &side_checks->items[i];
      nir_def *v = nir_channel(b, sc->val.def, sc->val.comp);
      unsigned bs = v->bit_size;
      nir_def *inf = nir_imm_floatN_t(b, (double)INFINITY, bs);
      nir_def *bad;
      if (sc->kind == SIDE_CHECK_NOT_POS_INF) {
         bad = nir_feq(b, v, inf);
      } else if (sc->kind == SIDE_CHECK_FINITE_NONNEG) {
         nir_def *zero = nir_imm_floatN_t(b, 0.0, bs);
         bad = nir_inot(b, nir_iand(b, nir_fge(b, v, zero), nir_flt(b, v, inf)));
      } else {
         bad = nir_inot(b, nir_flt(b, nir_fabs(b, v), inf));
      }
      cond = cond ? nir_ior(b, cond, bad) : bad;
   }
   return cond;
}

/* ============================================================================
 * Pattern A: Zero-multiplied expensive subgraph guard
 * ============================================================================
 */

struct mul_consumer {
   nir_alu_instr *root;
   nir_scalar slice_val;
   nir_scalar factor;
   nir_alu_src *slice_alu_src;
   bool is_ffma;
};

static bool
match_mul_consumer_side(nir_alu_instr *alu, unsigned side,
                        struct mul_consumer *out)
{
   if (!is_scalar_float_def(&alu->def))
      return false;
   if (alu->op != nir_op_fmul && alu->op != nir_op_ffma)
      return false;

   nir_scalar slice_val =
      nir_get_scalar(alu->src[side].src.ssa, alu->src[side].swizzle[0]);
   nir_scalar factor = nir_scalar_resolved(alu->src[1 - side].src.ssa,
                                           alu->src[1 - side].swizzle[0]);
   if (nir_scalar_is_const(nir_scalar_chase_movs(slice_val)) ||
       nir_scalar_is_const(factor))
      return false;
   if (nir_scalar_equal(nir_scalar_chase_movs(slice_val), factor))
      return false;

   out->root = alu;
   out->slice_val = slice_val;
   out->factor = factor;
   out->slice_alu_src = &alu->src[side];
   out->is_ffma = alu->op == nir_op_ffma;
   return true;
}

static bool
slice_cost_profitable_pattern_a(const struct slice_cost *c, bool all_uniform,
                                unsigned num_factors)
{
   if (c->total_instrs == 0 || c->total_instrs > AGX_GZM_MAX_SLICE)
      return false;

   /* Keep Pattern A surgical so non-uniform per-pixel branches do not add
    * control-flow and texture-serialization overhead across hundreds of normal
    * 1-2 texture material shaders. Require either:
    * - >= 4 texture ops (e.g. 4-tap PCF deferred spotlights or multi-tap
    *   forward shadow filters),
    * - a uniform-guarded multi-texture slice (>= 2 texture ops), or
    * - an affine screen-space depth/buffer fetch (`tex -> txd`) combined with
    *   substantial dependent work (e.g. soft-particle depth fade). */
   if (c->tex >= 4)
      return true;
   if (all_uniform && c->tex >= 2)
      return true;
   if (c->affine_tex >= 1 && (c->tex >= 2 || c->sfu >= 1 || c->alu >= 8))
      return true;
   return false;
}

/* Verify that none of the recorded side-checks depend on any instruction
 * selected into the guarded slice (which would violate SSA dominance). */
static bool
side_checks_independent_of_slice(const nir_block *block,
                                 const struct side_check_list *side_checks)
{
   for (unsigned i = 0; i < side_checks->count; ++i) {
      nir_instr *si = nir_def_instr(side_checks->items[i].val.def);
      if (si->block == block && (si->pass_flags & FLAG_IN_SLICE))
         return false;
   }
   return true;
}

static bool
is_tile_or_zs_op(const nir_instr *instr)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;
   switch (nir_instr_as_intrinsic(instr)->intrinsic) {
   case nir_intrinsic_load_local_pixel_agx:
   case nir_intrinsic_store_local_pixel_agx:
   case nir_intrinsic_store_zs_agx:
   case nir_intrinsic_zs_transaction_agx:
      return true;
   default:
      return false;
   }
}

static bool
is_tile_or_zs_barrier_op(const nir_instr *instr)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;
   switch (nir_instr_as_intrinsic(instr)->intrinsic) {
   case nir_intrinsic_store_local_pixel_agx:
   case nir_intrinsic_store_zs_agx:
   case nir_intrinsic_zs_transaction_agx:
   case nir_intrinsic_begin_invocation_interlock:
   case nir_intrinsic_end_invocation_interlock:
   case nir_intrinsic_barrier:
      return true;
   default:
      return false;
   }
}

struct sink_after_src_ctx {
   const nir_block *block;
   bool uses_sunk;
};

static bool
check_src_uses_sunk(nir_src *src, void *state)
{
   struct sink_after_src_ctx *ctx = state;
   nir_instr *di = nir_def_instr(src->ssa);
   if (di->block == ctx->block && (di->pass_flags & FLAG_SINK_AFTER)) {
      ctx->uses_sunk = true;
      return false;
   }
   return true;
}

/* On AGX3B/C inline-blend shaders (g17p_blend_protocol), all tile reads and
 * writes (load_local_pixel_agx / store_local_pixel_agx) must reside together
 * in the final block after control flow reconverges. If `load_local_pixel_agx`
 * sits before `insert_before` and another tile op sits at or after
 * `insert_before`, collect the tile load and its transitive pure-ALU users
 * before `insert_before` to sink into the merge block right after the guard
 * `if`. Returns false if sinking is unsafe (e.g. a tile store precedes
 * `insert_before` or the guard condition/slice depends on the tile load). */
static bool
collect_tile_loads_to_sink_after_if(nir_block *block, nir_instr *insert_before,
                                    uint32_t inside_flags,
                                    struct util_dynarray *sink_list)
{
   bool has_later_tile_op = false;
   for (nir_instr *ci = insert_before; ci; ci = nir_instr_next(ci)) {
      if (is_tile_or_zs_op(ci)) {
         has_later_tile_op = true;
         break;
      }
   }
   if (!has_later_tile_op)
      return true;

   bool any_sunk = false;
   for (nir_instr *ci = nir_block_first_instr(block); ci && ci != insert_before;
        ci = nir_instr_next(ci)) {
      if (is_tile_or_zs_barrier_op(ci))
         return false;
      if (ci->type == nir_instr_type_intrinsic &&
          nir_instr_as_intrinsic(ci)->intrinsic ==
             nir_intrinsic_load_local_pixel_agx) {
         if (ci->pass_flags & (inside_flags | FLAG_GUARD_COND))
            return false;
         ci->pass_flags |= FLAG_SINK_AFTER;
         any_sunk = true;
      }
   }

   if (!any_sunk)
      return true;

   /* Forward-propagate FLAG_SINK_AFTER to any pure ALU user before
    * `insert_before`, and verify nothing inside the `if` or its guard
    * condition reads a sunk tile load. */
   for (nir_instr *ci = nir_block_first_instr(block); ci && ci != insert_before;
        ci = nir_instr_next(ci)) {
      if (ci->pass_flags & FLAG_SINK_AFTER)
         continue;
      struct sink_after_src_ctx sctx = { .block = block, .uses_sunk = false };
      nir_foreach_src(ci, check_src_uses_sunk, &sctx);
      if (!sctx.uses_sunk)
         continue;
      if (ci->pass_flags & (inside_flags | FLAG_GUARD_COND))
         return false;
      if (ci->type != nir_instr_type_alu &&
          ci->type != nir_instr_type_load_const)
         return false;
      ci->pass_flags |= FLAG_SINK_AFTER;
   }

   /* Also reject if any instruction in `inside_flags` or `FLAG_GUARD_COND`
    * (including `insert_before` itself when moved) reads a sunk instruction. */
   for (nir_instr *ci = nir_block_first_instr(block); ci;
        ci = nir_instr_next(ci)) {
      if (ci->pass_flags & (inside_flags | FLAG_GUARD_COND)) {
         struct sink_after_src_ctx sctx = { .block = block, .uses_sunk = false };
         nir_foreach_src(ci, check_src_uses_sunk, &sctx);
         if (sctx.uses_sunk)
            return false;
      }
      if (ci == insert_before)
         break;
   }

   for (nir_instr *ci = nir_block_first_instr(block); ci && ci != insert_before;
        ci = nir_instr_next(ci)) {
      if (ci->pass_flags & FLAG_SINK_AFTER)
         util_dynarray_append(sink_list, ci);
   }

   return true;
}

static void
move_instrs_after_if_phis(nir_if *nif, struct util_dynarray *sink_list)
{
   if (util_dynarray_num_elements(sink_list, nir_instr *) == 0)
      return;
   nir_block *merge_block =
      nir_cf_node_as_block(nir_cf_node_next(&nif->cf_node));
   nir_cursor cursor = nir_after_phis(merge_block);
   util_dynarray_foreach(sink_list, nir_instr *, ip) {
      nir_instr_move(cursor, *ip);
      cursor = nir_after_instr(*ip);
   }
}

/* Execute a verified Pattern A group transform.
 * - If `move_consumers == true` (all consumers are `fmul` with no intervening
 *   uses before `last_consumer`), moves both the exclusive slice and the `fmul`
 *   consumers inside `if (need)` placed before `last_consumer`, merging each
 *   consumer result with `phi(root, fallback)`.
 * - Otherwise (`move_consumers == false`, e.g. `ffma` inline blend or
 *   interleaved `fmul`+`fadd` blend), keeps all consumers in the merge block
 *   and moves only the exclusive slice into `if (need)` placed before
 *   `first_consumer`, feeding each consumer `phi(slice_val, 0.0)`. */
static bool
try_apply_pattern_a_group(nir_builder *b, nir_block *block,
                          mesa_shader_stage stage,
                          struct mul_consumer *consumers,
                          unsigned num_consumers,
                          nir_scalar *factors, unsigned num_factors,
                          bool allow_sample_mask, unsigned *slice_attempts)
{
   if (num_consumers == 0 || num_factors == 0)
      return false;

   if (slice_attempts && *slice_attempts >= AGX_GZM_MAX_GROUPS)
      return false;

   if (enclosing_if_guards_defs(block, factors, num_factors))
      return false;

   bool all_uniform = true;
   bool all_zero_likely = true;
   for (unsigned i = 0; i < num_factors; ++i) {
      if (factors[i].def->divergent)
         all_uniform = false;
      if (!factor_is_zero_likely(factors[i], allow_sample_mask))
         all_zero_likely = false;
   }
   if (!all_zero_likely)
      return false;

   /* Sort consumers by ascending block index so first/last are exact. */
   for (unsigned i = 1; i < num_consumers; ++i) {
      struct mul_consumer key = consumers[i];
      unsigned j = i;
      while (j > 0 && consumers[j - 1].root->instr.index > key.root->instr.index) {
         consumers[j] = consumers[j - 1];
         j--;
      }
      consumers[j] = key;
   }

   bool move_consumers = true;
   for (unsigned i = 0; i < num_consumers; ++i) {
      if (consumers[i].is_ffma)
         move_consumers = false;
   }

   nir_instr *first_consumer = &consumers[0].root->instr;
   nir_instr *last_consumer = &consumers[num_consumers - 1].root->instr;

   /* If moving consumers into `then`, no consumer may be used before
    * `last_consumer`. If one is (e.g. interleaved fmul+fadd blend channels),
    * fall back cleanly to `move_consumers = false` (slice-only phi mode). */
   if (move_consumers) {
      for (unsigned i = 0; i < num_consumers; ++i) {
         if (root_has_external_use_at_or_before(&consumers[i].root->def, block,
                                                last_consumer->index, 0)) {
            move_consumers = false;
            break;
         }
      }
   }

   nir_instr *insert_before = move_consumers ? last_consumer : first_consumer;
   unsigned limit_idx = insert_before->index;

   /* Every factor must dominate `insert_before`. */
   for (unsigned i = 0; i < num_factors; ++i) {
      if (!def_dominates_point_in_block(factors[i].def, block, limit_idx))
         return false;
   }

   /* Prove finiteness / non-negativity of every strict consumer's slice_val. */
   struct side_check_list side_checks = {0};
   bool any_preserve_sz = false;
   for (unsigned i = 0; i < num_consumers; ++i) {
      nir_alu_instr *root = consumers[i].root;
      if (alu_is_fast_math(root))
         continue;
      bool need_nonneg = alu_preserves_signed_zero(root);
      if (need_nonneg)
         any_preserve_sz = true;

      struct float_bounds fb = prove_scalar_bounds(
         consumers[i].slice_val, block, limit_idx, &side_checks, 14);
      if (!fb.finite || side_checks.overflow)
         return false;
      if (need_nonneg && !fb.nonneg)
         return false;
   }

   /* Clear working flags in `block`. */
   if (slice_attempts)
      (*slice_attempts)++;
   nir_foreach_instr(ci, block)
      ci->pass_flags &= ~FLAG_WORK_MASK;

   /* Mark consumers and pin factors + side-check values + ffma addends. */
   for (unsigned i = 0; i < num_consumers; ++i) {
      consumers[i].root->instr.pass_flags |= FLAG_CONSUMER;
      if (consumers[i].is_ffma) {
         nir_instr *bi = nir_def_instr(consumers[i].root->src[2].src.ssa);
         if (bi->block == block)
            bi->pass_flags |= FLAG_PINNED;
      }
   }
   for (unsigned i = 0; i < num_factors; ++i) {
      nir_instr *fi = nir_def_instr(factors[i].def);
      if (fi->block == block)
         fi->pass_flags |= FLAG_PINNED | FLAG_GUARD_COND;
   }
   for (unsigned i = 0; i < side_checks.count; ++i) {
      nir_instr *si = nir_def_instr(side_checks.items[i].val.def);
      if (si->block == block)
         si->pass_flags |= FLAG_PINNED | FLAG_GUARD_COND;
   }

   /* Seed backward slice from every consumer's slice_val (if in `block` and
    * before `insert_before`). */
   for (unsigned i = 0; i < num_consumers; ++i) {
      nir_instr *si = nir_def_instr(consumers[i].slice_val.def);
      if (si->block == block && si->index < limit_idx &&
          !(si->pass_flags & (FLAG_PINNED | FLAG_CONSUMER)))
         si->pass_flags |= FLAG_CAND;
   }

   struct slice_cost cost = {0};
   struct seed_ctx sctx = { .block = block, .limit_idx = limit_idx };

   for (nir_instr *ci = nir_instr_prev(insert_before); ci;
        ci = nir_instr_prev(ci)) {
      if (!(ci->pass_flags & FLAG_CAND))
         continue;
      if (ci->pass_flags & (FLAG_PINNED | FLAG_CONSUMER))
         continue;

      bool is_affine_tex = false;
      if (!instr_can_move_into_guard(ci, stage, &is_affine_tex))
         continue;

      nir_def *def = nir_instr_def(ci);
      if (!def || list_is_empty(&def->uses))
         continue;

      /* Every use of `def` must be either already in the slice OR one of the
       * consumer slice_val inputs! */
      bool exclusive = true;
      nir_foreach_use_including_if(use, def) {
         if (nir_src_is_if(use)) {
            exclusive = false;
            break;
         }
         nir_instr *ui = nir_src_use_instr(use);
         if (ui->block == block && (ui->pass_flags & FLAG_IN_SLICE))
            continue;

         bool is_consumer_slice_src = false;
         for (unsigned j = 0; j < num_consumers; ++j) {
            if (&consumers[j].slice_alu_src->src == use) {
               is_consumer_slice_src = true;
               break;
            }
         }
         if (is_consumer_slice_src)
            continue;

         exclusive = false;
         break;
      }

      if (!exclusive)
         continue;

      ci->pass_flags |= FLAG_IN_SLICE;
      account_instr_cost(ci, is_affine_tex, &cost);
      if (cost.total_instrs > AGX_GZM_MAX_SLICE)
         return false;

      nir_foreach_src(ci, mark_src_candidate, &sctx);
   }

   if (!slice_cost_profitable_pattern_a(&cost, all_uniform, num_factors))
      return false;

   if (!side_checks_independent_of_slice(block, &side_checks))
      return false;

   /* When using `slice_phi` mode (`!move_consumers`), verify at least one
    * consumer's slice_val actually moved into the slice. */
   if (!move_consumers) {
      bool any_sunk = false;
      for (unsigned i = 0; i < num_consumers; ++i) {
         nir_instr *si = nir_def_instr(consumers[i].slice_val.def);
         if (si->block == block && (si->pass_flags & FLAG_IN_SLICE)) {
            any_sunk = true;
            break;
         }
      }
      if (!any_sunk)
         return false;
   }

   struct util_dynarray sink_after_list = UTIL_DYNARRAY_INIT;
   uint32_t inside_flags =
      FLAG_IN_SLICE | (move_consumers ? FLAG_CONSUMER : 0);
   if (!collect_tile_loads_to_sink_after_if(block, insert_before, inside_flags,
                                            &sink_after_list)) {
      util_dynarray_fini(&sink_after_list);
      return false;
   }

   /* Collect instructions to move in original program order before mutating
    * the CFG. */
   struct util_dynarray move_list = UTIL_DYNARRAY_INIT;
   nir_foreach_instr(ci, block) {
      if (ci->pass_flags & inside_flags)
         util_dynarray_append(&move_list, ci);
      if (ci == insert_before)
         break;
   }

   /* Build guard condition right before `insert_before`. */
   b->cursor = nir_before_instr(insert_before);
   nir_def *need = NULL;
   for (unsigned i = 0; i < num_factors; ++i) {
      nir_def *fv = nir_channel(b, factors[i].def, factors[i].comp);
      nir_def *nz = nir_fneu(b, fv, nir_imm_floatN_t(b, 0.0, fv->bit_size));
      need = need ? nir_ior(b, need, nz) : nz;
   }
   need = emit_side_checks_or(b, need, &side_checks);

   nir_if *nif = nir_push_if(b, need);
   nir_block *then_block = nir_if_first_then_block(nif);

   util_dynarray_foreach(&move_list, nir_instr *, ip)
      nir_instr_move(nir_after_block(then_block), *ip);

   /* Convert any moved affine-pixel-coord `tex` ops into exact `txd`. */
   util_dynarray_foreach(&move_list, nir_instr *, ip) {
      if ((*ip)->type == nir_instr_type_tex &&
          nir_instr_as_tex(*ip)->op == nir_texop_tex)
         convert_affine_tex_to_txd(b, nir_instr_as_tex(*ip), stage);
   }

   if (move_consumers) {
      nir_pop_if(b, nif);

      for (unsigned i = 0; i < num_consumers; ++i) {
         nir_def *root_def = &consumers[i].root->def;
         b->cursor = nir_before_cf_node(&nif->cf_node);
         nir_def *fallback;
         if (any_preserve_sz && alu_preserves_signed_zero(consumers[i].root)) {
            /* For finite non-negative S and factor == +-0.0,
             * S * (+-0.0) == +-0.0 == factor bit-exactly. */
            fallback = nir_channel(b, consumers[i].factor.def,
                                   consumers[i].factor.comp);
         } else {
            fallback = nir_imm_floatN_t(b, 0.0, root_def->bit_size);
         }
         b->cursor = nir_after_cf_node(&nif->cf_node);

         nir_def *merged = nir_if_phi(b, root_def, fallback);
         nir_instr *phi_instr = nir_def_instr(merged);
         nir_foreach_use_including_if_safe(use, root_def) {
            if (!nir_src_is_if(use) && nir_src_use_instr(use) == phi_instr)
               continue;
            nir_src_rewrite(use, merged);
         }
      }
   } else {
      /* Deduplicate unique slice_val defs that moved into `then_block`. */
      nir_scalar unique_s[AGX_GZM_MAX_CHANNELS];
      int chan_s_idx[AGX_GZM_MAX_CHANNELS];
      unsigned num_unique = 0;

      for (unsigned i = 0; i < num_consumers; ++i) {
         chan_s_idx[i] = -1;
         nir_instr *si = nir_def_instr(consumers[i].slice_val.def);
         if (si->block != then_block)
            continue;
         int found = -1;
         for (unsigned u = 0; u < num_unique; ++u) {
            if (nir_scalar_equal(unique_s[u], consumers[i].slice_val)) {
               found = (int)u;
               break;
            }
         }
         if (found < 0) {
            found = (int)num_unique;
            unique_s[num_unique++] = consumers[i].slice_val;
         }
         chan_s_idx[i] = found;
      }

      nir_def *then_vals[AGX_GZM_MAX_CHANNELS];
      b->cursor = nir_after_block(then_block);
      for (unsigned u = 0; u < num_unique; ++u)
         then_vals[u] = nir_channel(b, unique_s[u].def, unique_s[u].comp);

      nir_pop_if(b, nif);

      nir_def *phi_vals[AGX_GZM_MAX_CHANNELS];
      for (unsigned u = 0; u < num_unique; ++u) {
         b->cursor = nir_before_cf_node(&nif->cf_node);
         nir_def *zero = nir_imm_floatN_t(b, 0.0, then_vals[u]->bit_size);
         b->cursor = nir_after_cf_node(&nif->cf_node);
         phi_vals[u] = nir_if_phi(b, then_vals[u], zero);
      }

      for (unsigned i = 0; i < num_consumers; ++i) {
         if (chan_s_idx[i] < 0)
            continue;
         nir_src_rewrite(&consumers[i].slice_alu_src->src,
                         phi_vals[chan_s_idx[i]]);
         consumers[i].slice_alu_src->swizzle[0] = 0;
      }
   }

   move_instrs_after_if_phis(nif, &sink_after_list);

   util_dynarray_fini(&sink_after_list);
   util_dynarray_fini(&move_list);
   return true;
}

/* Mode A1: Group consumers in `block` that share the same factor `f`. */
static bool
try_pattern_a_by_factor(nir_builder *b, nir_block *block,
                        mesa_shader_stage stage, nir_alu_instr *seed_alu,
                        unsigned seed_side, unsigned *slice_attempts)
{
   struct mul_consumer consumers[AGX_GZM_MAX_CHANNELS];
   struct mul_consumer seed;
   if (!match_mul_consumer_side(seed_alu, seed_side, &seed))
      return false;

   nir_scalar factor = seed.factor;
   const bool want_ffma = seed.is_ffma;
   if (!factor_is_zero_likely(factor, true))
      return false;

   unsigned num_consumers = 0;
   nir_foreach_instr(ci, block) {
      if (num_consumers >= AGX_GZM_MAX_CHANNELS)
         break;
      if (ci->type != nir_instr_type_alu)
         continue;
      nir_alu_instr *nalu = nir_instr_as_alu(ci);
      for (unsigned side = 0; side < 2; ++side) {
         struct mul_consumer cand;
         if (!match_mul_consumer_side(nalu, side, &cand))
            continue;
         if (!nir_scalar_equal(cand.factor, factor))
            continue;
         /* Do not mix fmul and ffma across a shared-factor group when ffma
          * keeps consumers in place and fmul moves them. */
         if (cand.is_ffma != want_ffma)
            continue;
         consumers[num_consumers++] = cand;
         break;
      }
   }

   nir_scalar factors[1] = { factor };
   return try_apply_pattern_a_group(b, block, stage, consumers, num_consumers,
                                    factors, 1, true, slice_attempts);
}

/* Mode A2: Starting from a slice root `S` defined in `block`, walk forward
 * through its uses (and at most a small local clamp/select like
 * `bcsel(S < floor, floor, S)`) to collect ALL `fmul`/`ffma` exit consumers
 * with up to AGX_GZM_MAX_FACTORS distinct zeroable factors. */
static bool
try_pattern_a_by_slice_root(nir_builder *b, nir_block *block,
                            mesa_shader_stage stage, nir_def *root_def,
                            unsigned *slice_attempts)
{
   if (!is_scalar_float_def(root_def))
      return false;
   nir_instr *root_instr = nir_def_instr(root_def);
   if (root_instr->block != block || list_is_empty(&root_def->uses))
      return false;

   /* Collect the small forward closure of `root_def` up to `fmul`/`ffma`
    * consumers. */
   nir_def *frontier[AGX_GZM_MAX_DERIVED];
   unsigned num_frontier = 0;
   frontier[num_frontier++] = root_def;

   struct mul_consumer consumers[AGX_GZM_MAX_CHANNELS];
   unsigned num_consumers = 0;

   for (unsigned f = 0; f < num_frontier; ++f) {
      nir_def *cur = frontier[f];
      nir_foreach_use_including_if(use, cur) {
         if (nir_src_is_if(use))
            return false;
         nir_instr *ui = nir_src_use_instr(use);
         if (ui->block != block || ui->type != nir_instr_type_alu)
            return false;

         nir_alu_instr *ualu = nir_instr_as_alu(ui);
         if (ualu->op == nir_op_fmul || ualu->op == nir_op_ffma) {
            /* Check if `cur` is operand 0 or 1 (not ffma addend 2). */
            int matched_side = -1;
            for (unsigned side = 0; side < 2; ++side) {
               if (&ualu->src[side].src == use) {
                  matched_side = (int)side;
                  break;
               }
            }
            if (matched_side < 0)
               return false;
            struct mul_consumer mc;
            if (!match_mul_consumer_side(ualu, (unsigned)matched_side, &mc))
               return false;
            /* Check for duplicates (same alu already added). */
            bool dup = false;
            for (unsigned k = 0; k < num_consumers; ++k) {
               if (consumers[k].root == ualu) {
                  dup = true;
                  break;
               }
            }
            if (!dup) {
               if (num_consumers >= AGX_GZM_MAX_CHANNELS)
                  return false;
               consumers[num_consumers++] = mc;
            }
         } else if (ualu->op == nir_op_flt || ualu->op == nir_op_fge ||
                    ualu->op == nir_op_bcsel || ualu->op == nir_op_fsat ||
                    ualu->op == nir_op_fmin || ualu->op == nir_op_fmax ||
                    ualu->op == nir_op_fmin_agx ||
                    ualu->op == nir_op_fmax_agx) {
            /* Allow stepping through local clamp/select intermediates whose
             * uses also stay inside `block`. */
            bool seen = false;
            for (unsigned k = 0; k < num_frontier; ++k) {
               if (frontier[k] == &ualu->def) {
                  seen = true;
                  break;
               }
            }
            if (!seen) {
               if (num_frontier >= AGX_GZM_MAX_DERIVED)
                  return false;
               frontier[num_frontier++] = &ualu->def;
            }
         } else {
            return false;
         }
      }
   }

   if (num_consumers < 2)
      return false;

   /* Collect unique factors across all consumers. */
   nir_scalar factors[AGX_GZM_MAX_FACTORS];
   unsigned num_factors = 0;
   for (unsigned i = 0; i < num_consumers; ++i) {
      nir_scalar fac = nir_scalar_chase_movs(consumers[i].factor);
      /* Ensure no factor is itself in the forward frontier. */
      for (unsigned f = 0; f < num_frontier; ++f) {
         if (fac.def == frontier[f])
            return false;
      }
      bool seen = false;
      for (unsigned k = 0; k < num_factors; ++k) {
         if (nir_scalar_equal(factors[k], fac)) {
            seen = true;
            break;
         }
      }
      if (!seen) {
         if (num_factors >= AGX_GZM_MAX_FACTORS)
            return false;
         factors[num_factors++] = fac;
      }
   }

   /* Single-factor case is handled by Mode A1. */
   if (num_factors < 2)
      return false;

   return try_apply_pattern_a_group(b, block, stage, consumers, num_consumers,
                                    factors, num_factors, true, slice_attempts);
}

/* ============================================================================
 * Pattern B: Zero-weighted linear combination guard (e.g. bilateral upsample)
 * ============================================================================
 */

struct weighted_term_pair {
   nir_scalar a;
   nir_scalar b;
};

struct weighted_channel {
   nir_alu_instr *root;
   bool has_scale;
   nir_scalar scale;
   struct weighted_term_pair pairs[AGX_GZM_MAX_TERMS];
   unsigned num_terms;
   nir_instr *sum_instrs[AGX_GZM_MAX_CHAIN_OPS];
   unsigned num_sum_instrs;
};

static bool
wch_add_instr(struct weighted_channel *ch, nir_instr *instr)
{
   if (ch->num_sum_instrs >= AGX_GZM_MAX_CHAIN_OPS)
      return false;
   ch->sum_instrs[ch->num_sum_instrs++] = instr;
   return true;
}

static bool
wch_add_pair(struct weighted_channel *ch, nir_scalar a, nir_scalar b)
{
   if (ch->num_terms >= AGX_GZM_MAX_TERMS)
      return false;
   if (nir_scalar_is_const(a) || nir_scalar_is_const(b))
      return false;
   ch->pairs[ch->num_terms++] = (struct weighted_term_pair){ .a = a, .b = b };
   return true;
}

/* Unwind a single-block linear combination of products:
 *   ffma(a_k, b_k, acc) / fadd(fmul(a_k, b_k), acc) ... fmul(a_0, b_0). */
static bool
unwind_weighted_sum(nir_def *def, const nir_instr *user, const nir_block *block,
                    struct weighted_channel *ch)
{
   while (true) {
      if (!is_scalar_float_def(def))
         return false;
      nir_instr *instr = nir_def_instr(def);
      if (instr->block != block || instr->type != nir_instr_type_alu)
         return false;
      if (user && !def_has_single_instr_use(def, user))
         return false;

      nir_alu_instr *alu = nir_instr_as_alu(instr);
      if (!wch_add_instr(ch, instr))
         return false;

      if (alu->op == nir_op_fmul) {
         nir_scalar a =
            nir_scalar_resolved(alu->src[0].src.ssa, alu->src[0].swizzle[0]);
         nir_scalar b =
            nir_scalar_resolved(alu->src[1].src.ssa, alu->src[1].swizzle[0]);
         return wch_add_pair(ch, a, b) && ch->num_terms >= 2;
      }

      if (alu->op == nir_op_ffma) {
         nir_scalar a =
            nir_scalar_resolved(alu->src[0].src.ssa, alu->src[0].swizzle[0]);
         nir_scalar b =
            nir_scalar_resolved(alu->src[1].src.ssa, alu->src[1].swizzle[0]);
         if (!wch_add_pair(ch, a, b))
            return false;
         if (alu->src[2].swizzle[0] != 0)
            return false;
         user = instr;
         def = alu->src[2].src.ssa;
         continue;
      }

      if (alu->op == nir_op_fadd) {
         bool stepped = false;
         for (unsigned i = 0; i < 2; ++i) {
            if (alu->src[i].swizzle[0] != 0 || alu->src[1 - i].swizzle[0] != 0)
               continue;
            nir_def *mdef = alu->src[i].src.ssa;
            nir_instr *mi = nir_def_instr(mdef);
            if (mi->block == block && mi->type == nir_instr_type_alu &&
                nir_instr_as_alu(mi)->op == nir_op_fmul &&
                def_has_single_instr_use(mdef, instr)) {
               nir_alu_instr *malu = nir_instr_as_alu(mi);
               nir_scalar a = nir_scalar_resolved(malu->src[0].src.ssa,
                                                  malu->src[0].swizzle[0]);
               nir_scalar b = nir_scalar_resolved(malu->src[1].src.ssa,
                                                  malu->src[1].swizzle[0]);
               if (!wch_add_instr(ch, mi) || !wch_add_pair(ch, a, b))
                  return false;
               user = instr;
               def = alu->src[1 - i].src.ssa;
               stepped = true;
               break;
            }
         }
         if (stepped)
            continue;
         return false;
      }

      return false;
   }
}

static bool
match_weighted_channel(nir_alu_instr *root, const nir_block *block,
                       struct weighted_channel *ch)
{
   if (!is_scalar_float_def(&root->def))
      return false;

   /* Form 1: fmul(scale, sum) */
   if (root->op == nir_op_fmul) {
      for (unsigned i = 0; i < 2; ++i) {
         if (root->src[i].swizzle[0] != 0)
            continue;
         nir_scalar scale = nir_scalar_resolved(root->src[1 - i].src.ssa,
                                                root->src[1 - i].swizzle[0]);
         if (nir_scalar_is_const(scale))
            continue;
         memset(ch, 0, sizeof(*ch));
         ch->root = root;
         ch->has_scale = true;
         ch->scale = scale;
         if (wch_add_instr(ch, &root->instr) &&
             unwind_weighted_sum(root->src[i].src.ssa, &root->instr, block, ch))
            return true;
      }
      return false;
   }

   /* Form 2: direct sum without outer normalization multiply. Skip partial
    * sub-sums consumed directly by a same-block fmul/ffma/fadd so the outer
    * scaled sum (Form 1) or complete sum matches cleanly. */
   if (root->op == nir_op_ffma || root->op == nir_op_fadd) {
      if (list_is_singular(&root->def.uses)) {
         nir_src *u = list_first_entry(&root->def.uses, nir_src, use_link);
         if (!nir_src_is_if(u)) {
            nir_instr *ui = nir_src_use_instr(u);
            if (ui->block == block && ui->type == nir_instr_type_alu) {
               nir_op uop = nir_instr_as_alu(ui)->op;
               if (uop == nir_op_fmul || uop == nir_op_ffma ||
                   uop == nir_op_fadd)
                  return false;
            }
         }
      }
      memset(ch, 0, sizeof(*ch));
      ch->root = root;
      ch->has_scale = false;
      return unwind_weighted_sum(&root->def, NULL, block, ch);
   }

   return false;
}

static bool
try_guard_weighted_sum_in_block(nir_builder *b, nir_block *block,
                                mesa_shader_stage stage)
{
   nir_foreach_instr(ci, block)
      ci->pass_flags = 0;

   unsigned groups_tried = 0;

   nir_foreach_instr(instr, block) {
      if (groups_tried >= AGX_GZM_MAX_GROUPS)
         break;
      if (instr->type != nir_instr_type_alu || (instr->pass_flags & FLAG_TRIED))
         continue;

      struct weighted_channel channels[AGX_GZM_MAX_CHANNELS];
      if (!match_weighted_channel(nir_instr_as_alu(instr), block, &channels[0]))
         continue;

      groups_tried++;
      instr->pass_flags |= FLAG_TRIED;
      unsigned num_channels = 1;
      unsigned K = channels[0].num_terms;

      /* Gather sibling channels with the same number of terms, same optional
       * scale, and sharing at least one operand per term (the weight `w_k`). */
      nir_scalar weights[AGX_GZM_MAX_TERMS];
      bool weight_known[AGX_GZM_MAX_TERMS] = {0};

      for (nir_instr *next = nir_instr_next(instr);
           next && num_channels < AGX_GZM_MAX_CHANNELS;
           next = nir_instr_next(next)) {
         if (next->type != nir_instr_type_alu || (next->pass_flags & FLAG_TRIED))
            continue;

         struct weighted_channel cand;
         if (!match_weighted_channel(nir_instr_as_alu(next), block, &cand))
            continue;
         if (cand.num_terms != K || cand.has_scale != channels[0].has_scale ||
             cand.root->def.bit_size != channels[0].root->def.bit_size)
            continue;
         if (cand.has_scale && !nir_scalar_equal(cand.scale, channels[0].scale))
            continue;

         /* Check each term shares a common weight with channel 0. */
         nir_scalar cand_w[AGX_GZM_MAX_TERMS];
         bool match_ok = true;
         for (unsigned k = 0; k < K; ++k) {
            nir_scalar a0 = channels[0].pairs[k].a;
            nir_scalar b0 = channels[0].pairs[k].b;
            nir_scalar ac = cand.pairs[k].a;
            nir_scalar bc = cand.pairs[k].b;

            if (weight_known[k]) {
               if (nir_scalar_equal(ac, weights[k]) ||
                   nir_scalar_equal(bc, weights[k]))
                  cand_w[k] = weights[k];
               else {
                  match_ok = false;
                  break;
               }
            } else {
               bool a0_shared =
                  nir_scalar_equal(a0, ac) || nir_scalar_equal(a0, bc);
               bool b0_shared =
                  nir_scalar_equal(b0, ac) || nir_scalar_equal(b0, bc);
               if (a0_shared && !b0_shared)
                  cand_w[k] = a0;
               else if (b0_shared && !a0_shared)
                  cand_w[k] = b0;
               else {
                  match_ok = false;
                  break;
               }
            }
         }
         if (!match_ok)
            continue;

         /* Check prior channel roots aren't consumed at or before `next`. */
         bool dom_ok = true;
         for (unsigned j = 0; j < num_channels; ++j) {
            if (root_has_external_use_at_or_before(&channels[j].root->def, block,
                                                   next->index, 0)) {
               dom_ok = false;
               break;
            }
         }
         if (!dom_ok)
            break;

         for (unsigned k = 0; k < K; ++k) {
            weights[k] = cand_w[k];
            weight_known[k] = true;
         }
         channels[num_channels++] = cand;
         next->pass_flags |= FLAG_TRIED;
      }

      if (num_channels < 2)
         continue;

      /* Extract all unique tap scalars across all channels and terms. */
      nir_scalar taps[AGX_GZM_MAX_TAPS];
      unsigned num_taps = 0;
      bool taps_ok = true;
      for (unsigned j = 0; j < num_channels && taps_ok; ++j) {
         for (unsigned k = 0; k < K; ++k) {
            nir_scalar tap = nir_scalar_equal(channels[j].pairs[k].a, weights[k])
                                ? channels[j].pairs[k].b
                                : channels[j].pairs[k].a;
            tap = nir_scalar_chase_movs(tap);
            bool seen = false;
            for (unsigned t = 0; t < num_taps; ++t) {
               if (nir_scalar_equal(taps[t], tap)) {
                  seen = true;
                  break;
               }
            }
            if (!seen) {
               if (num_taps >= AGX_GZM_MAX_TAPS) {
                  taps_ok = false;
                  break;
               }
               taps[num_taps++] = tap;
            }
         }
      }
      if (!taps_ok || num_taps == 0)
         continue;

      if (enclosing_if_guards_defs(block, taps, num_taps))
         continue;

      nir_instr *last_root = &channels[num_channels - 1].root->instr;
      unsigned limit_idx = last_root->index;

      /* Verify all taps dominate `last_root`. */
      bool tap_dom_ok = true;
      for (unsigned t = 0; t < num_taps; ++t) {
         if (!def_dominates_point_in_block(taps[t].def, block, limit_idx)) {
            tap_dom_ok = false;
            break;
         }
      }
      if (!tap_dom_ok)
         continue;

      /* Check FP controls across all sum ops. */
      bool all_fast = true;
      bool any_preserve_sz = false;
      for (unsigned j = 0; j < num_channels; ++j) {
         for (unsigned s = 0; s < channels[j].num_sum_instrs; ++s) {
            nir_alu_instr *salu = nir_instr_as_alu(channels[j].sum_instrs[s]);
            if (!alu_is_fast_math(salu))
               all_fast = false;
            if (alu_preserves_signed_zero(salu))
               any_preserve_sz = true;
         }
      }

      /* Prove finiteness (and non-negativity if preserve:sz) of all weights
       * and optional scale. */
      struct side_check_list side_checks = {0};
      bool bounds_ok = true;
      if (!all_fast) {
         for (unsigned k = 0; k < K; ++k) {
            struct float_bounds wb = prove_scalar_bounds(
               weights[k], block, limit_idx, &side_checks, 16);
            if (!wb.finite || side_checks.overflow ||
                (any_preserve_sz && !wb.nonneg)) {
               bounds_ok = false;
               break;
            }
         }
         if (bounds_ok && channels[0].has_scale) {
            struct float_bounds sb = prove_scalar_bounds(
               channels[0].scale, block, limit_idx, &side_checks, 16);
            if (!sb.finite || side_checks.overflow ||
                (any_preserve_sz && !sb.nonneg))
               bounds_ok = false;
         }
      }
      if (!bounds_ok)
         continue;

      /* Clear working flags and mark sum_instrs + pin taps & side checks. */
      nir_foreach_instr(ci, block)
         ci->pass_flags &= ~FLAG_WORK_MASK;

      bool overlap = false;
      for (unsigned j = 0; j < num_channels && !overlap; ++j) {
         for (unsigned s = 0; s < channels[j].num_sum_instrs; ++s) {
            nir_instr *si = channels[j].sum_instrs[s];
            if (si->pass_flags & FLAG_SUM_OP) {
               overlap = true;
               break;
            }
            si->pass_flags |= FLAG_SUM_OP;
         }
      }
      if (overlap)
         continue;

      for (unsigned t = 0; t < num_taps; ++t) {
         nir_instr *ti = nir_def_instr(taps[t].def);
         if (ti->block == block)
            ti->pass_flags |= FLAG_PINNED | FLAG_GUARD_COND;
      }
      for (unsigned i = 0; i < side_checks.count; ++i) {
         nir_instr *si = nir_def_instr(side_checks.items[i].val.def);
         if (si->block == block)
            si->pass_flags |= FLAG_PINNED | FLAG_GUARD_COND;
      }

      /* Seed backward slice from all weights and optional scale. */
      for (unsigned k = 0; k < K; ++k) {
         nir_instr *wi = nir_def_instr(weights[k].def);
         if (wi->block == block && wi->index < limit_idx &&
             !(wi->pass_flags & (FLAG_PINNED | FLAG_SUM_OP)))
            wi->pass_flags |= FLAG_CAND;
      }
      if (channels[0].has_scale) {
         nir_instr *si = nir_def_instr(channels[0].scale.def);
         if (si->block == block && si->index < limit_idx &&
             !(si->pass_flags & (FLAG_PINNED | FLAG_SUM_OP)))
            si->pass_flags |= FLAG_CAND;
      }

      struct slice_cost cost = {0};
      struct seed_ctx sctx = { .block = block, .limit_idx = limit_idx };

      for (nir_instr *ci = nir_instr_prev(last_root); ci;
           ci = nir_instr_prev(ci)) {
         if (!(ci->pass_flags & FLAG_CAND))
            continue;
         if (ci->pass_flags & (FLAG_PINNED | FLAG_SUM_OP))
            continue;

         bool is_affine_tex = false;
         if (!instr_can_move_into_guard(ci, stage, &is_affine_tex))
            continue;

         nir_def *def = nir_instr_def(ci);
         if (!def || list_is_empty(&def->uses))
            continue;

         bool exclusive = true;
         nir_foreach_use_including_if(use, def) {
            if (nir_src_is_if(use)) {
               exclusive = false;
               break;
            }
            nir_instr *ui = nir_src_use_instr(use);
            if (ui->block == block &&
                (ui->pass_flags & (FLAG_IN_SLICE | FLAG_SUM_OP)))
               continue;
            exclusive = false;
            break;
         }

         if (!exclusive)
            continue;

         ci->pass_flags |= FLAG_IN_SLICE;
         account_instr_cost(ci, is_affine_tex, &cost);
         if (cost.total_instrs > AGX_GZM_MAX_SLICE)
            break;

         nir_foreach_src(ci, mark_src_candidate, &sctx);
      }

      /* Require multi-texture savings for Pattern B so we only guard heavy
       * weight-computation passes such as bilateral depth-aware upsamples. */
      if (cost.total_instrs > AGX_GZM_MAX_SLICE || cost.tex < 2)
         continue;

      if (!side_checks_independent_of_slice(block, &side_checks))
         continue;

      struct util_dynarray sink_after_list = UTIL_DYNARRAY_INIT;
      if (!collect_tile_loads_to_sink_after_if(block, last_root,
                                               FLAG_IN_SLICE | FLAG_SUM_OP,
                                               &sink_after_list)) {
         util_dynarray_fini(&sink_after_list);
         continue;
      }

      /* Collect instructions to move in original program order. */
      struct util_dynarray move_list = UTIL_DYNARRAY_INIT;
      nir_foreach_instr(ci, block) {
         if (ci->pass_flags & (FLAG_IN_SLICE | FLAG_SUM_OP))
            util_dynarray_append(&move_list, ci);
         if (ci == last_root)
            break;
      }

      /* Build bitwise OR over all tap words: 0 iff every tap is exact +0.0.
       * Any -0.0, subnormal, finite nonzero, Inf, or NaN sets at least one bit
       * and executes the slow path unchanged. */
      b->cursor = nir_before_instr(last_root);
      unsigned bs = channels[0].root->def.bit_size;
      nir_def *or_bits = NULL;
      for (unsigned t = 0; t < num_taps; ++t) {
         nir_def *tv = nir_channel(b, taps[t].def, taps[t].comp);
         if (tv->bit_size != bs)
            tv = nir_u2uN(b, tv, bs);
         or_bits = or_bits ? nir_ior(b, or_bits, tv) : tv;
      }
      nir_def *need = nir_ine_imm(b, or_bits, 0);
      need = emit_side_checks_or(b, need, &side_checks);

      nir_if *nif = nir_push_if(b, need);
      nir_block *then_block = nir_if_first_then_block(nif);

      util_dynarray_foreach(&move_list, nir_instr *, ip)
         nir_instr_move(nir_after_block(then_block), *ip);

      util_dynarray_foreach(&move_list, nir_instr *, ip) {
         if ((*ip)->type == nir_instr_type_tex &&
             nir_instr_as_tex(*ip)->op == nir_texop_tex)
            convert_affine_tex_to_txd(b, nir_instr_as_tex(*ip), stage);
      }

      nir_pop_if(b, nif);

      b->cursor = nir_before_cf_node(&nif->cf_node);
      nir_def *zero = nir_imm_floatN_t(b, 0.0, bs);
      b->cursor = nir_after_cf_node(&nif->cf_node);
      for (unsigned j = 0; j < num_channels; ++j) {
         nir_def *root_def = &channels[j].root->def;
         nir_def *merged = nir_if_phi(b, root_def, zero);
         nir_instr *phi_instr = nir_def_instr(merged);
         nir_foreach_use_including_if_safe(use, root_def) {
            if (!nir_src_is_if(use) && nir_src_use_instr(use) == phi_instr)
               continue;
            nir_src_rewrite(use, merged);
         }
      }

      move_instrs_after_if_phis(nif, &sink_after_list);

      util_dynarray_fini(&sink_after_list);
      util_dynarray_fini(&move_list);
      return true;
   }

   return false;
}

static bool
block_has_candidate(nir_block *block, mesa_shader_stage stage)
{
   unsigned explicit_tex = 0;
   unsigned affine_cand_tex = 0;
   bool has_consumer = false;

   nir_foreach_instr(instr, block) {
      if (instr->type == nir_instr_type_tex) {
         nir_tex_instr *tex = nir_instr_as_tex(instr);
         if (is_explicit_deriv_free_tex(tex))
            explicit_tex++;
         else if (stage == MESA_SHADER_FRAGMENT && tex->op == nir_texop_tex &&
                  tex->sampler_dim == GLSL_SAMPLER_DIM_2D && !tex->is_sparse &&
                  !tex->is_shadow)
            affine_cand_tex++;
      } else if (instr->type == nir_instr_type_alu) {
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if ((alu->op == nir_op_fmul || alu->op == nir_op_ffma ||
              alu->op == nir_op_fadd) &&
             is_scalar_float_def(&alu->def))
            has_consumer = true;
      }
   }

   if (!has_consumer)
      return false;
   return (explicit_tex + affine_cand_tex) >= 2 || affine_cand_tex >= 1;
}

static bool
try_guard_zero_mul_in_block(nir_builder *b, nir_block *block,
                            mesa_shader_stage stage)
{
   if (!block_has_candidate(block, stage))
      return false;

   /* Try Pattern B first (multi-texture zero-weighted sums such as bilateral
    * upsamples), since its outer normalization fmul would otherwise be tested
    * individually by Pattern A. */
   if (try_guard_weighted_sum_in_block(b, block, stage))
      return true;

   /* Pattern A: scan block bottom-up so outermost zero-multiplied consumers
    * (e.g. deferred lighting outputs or inline blends) are guarded before
    * inner intermediate products (e.g. shadow distance fade). */
   unsigned slice_attempts = 0;
   nir_foreach_instr_reverse(instr, block) {
      if (slice_attempts >= AGX_GZM_MAX_GROUPS)
         break;
      if (instr->type != nir_instr_type_alu)
         continue;
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      if ((alu->op != nir_op_fmul && alu->op != nir_op_ffma) ||
          !is_scalar_float_def(&alu->def))
         continue;

      /* Try Mode A2 (shared expensive slice root feeding multiple distinct
       * zeroable factors, e.g. shadow factor * lit.{r,g,b,spec}) before A1 so
       * multi-factor shadow outputs group together cleanly. */
      for (unsigned side = 0; side < 2; ++side) {
         nir_scalar sv =
            nir_get_scalar(alu->src[side].src.ssa, alu->src[side].swizzle[0]);
         if (sv.comp == 0 && !nir_scalar_is_const(nir_scalar_chase_movs(sv)) &&
             nir_def_instr(sv.def)->block == block) {
            if (try_pattern_a_by_slice_root(b, block, stage, sv.def,
                                            &slice_attempts))
               return true;
         }
      }

      /* Try Mode A1 (shared factor) for both operand orientations. */
      for (unsigned side = 0; side < 2; ++side) {
         if (try_pattern_a_by_factor(b, block, stage, alu, side,
                                     &slice_attempts))
            return true;
      }
   }

   return false;
}

bool
agx_nir_opt_guard_zero_mul(nir_shader *shader)
{
   bool progress = false;
   const mesa_shader_stage stage = shader->info.stage;

   nir_foreach_function_impl(impl, shader) {
      if (impl->function->is_preamble) {
         nir_no_progress(impl);
         continue;
      }

      bool has_any = false;
      nir_foreach_block(block, impl) {
         if (block_has_candidate(block, stage)) {
            has_any = true;
            break;
         }
      }
      if (!has_any) {
         nir_no_progress(impl);
         continue;
      }

      nir_metadata_require(impl, nir_metadata_divergence);
      nir_index_instrs(impl);

      nir_builder b = nir_builder_create(impl);
      bool impl_progress = false;

      nir_foreach_block(block, impl) {
         if (try_guard_zero_mul_in_block(&b, block, stage)) {
            impl_progress = true;
            break;
         }
      }

      if (impl_progress) {
         nir_progress(true, impl, nir_metadata_none);
         progress = true;
      } else {
         nir_no_progress(impl);
      }
   }

   return progress;
}
