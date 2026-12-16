/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include "hk_agx3c_rt.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "aurora/compiler/agx_compile.h"
#include "aurora/compiler/agx3_graphics_program.h"
#include "aurora/lib/agx_bo.h"
#include "aurora/lib/agx_device.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/spirv/spirv.h"
#include "drm-uapi/asahi_drm.h"
#include "util/log.h"
#include "util/macros.h"
#include "util/u_debug.h"
#include "util/u_math.h"

#include "hk_device.h"
#include "hk_nir_agx3c_rt_packet.h"

static_assert(HK_M5_RT_POOL_B % 0x4000 == 0, "the pool is a multiple of 16 KiB");
static_assert((HK_M5_RT_FIRST_BLOCK + HK_M5_RT_BLOCKS) * HK_M5_RT_BLOCK_B <=
                 HK_M5_RT_POOL_B,
              "the table blocks fit the pool");
static_assert(HK_M5_RT_BLOCKS > 0 && HK_M5_RT_BLOCKS < (1u << 18),
              "the block count fits its 18-bit field");
static_assert(HK_M5_RT_TRI_SLOT >= HK_M5_RT_TRI_SLOT_BASE &&
                 HK_M5_RT_TRI_SLOT < HK_M5_RT_TRI_SLOT_BASE + HK_M5_RT_TRI_SLOT_COUNT &&
                 HK_M5_RT_AABB_SLOT >= HK_M5_RT_AABB_SLOT_BASE &&
                 HK_M5_RT_AABB_SLOT < HK_M5_RT_AABB_SLOT_BASE + HK_M5_RT_AABB_SLOT_COUNT &&
                 HK_M5_RT_SERIAL_SLOT_BASE + HK_M5_RT_SERIAL_SLOT_COUNT <= HK_M5_RT_SLOTS,
              "triangle, AABB, and serial slots fit the table");

#define HK_M5_RT_SCS_STATE_B 0x8000u
#define HK_M5_RT_SCS_PAGE_B  4096u

/* BLAS / TLAS record layout constants (bvh/agx3_m5_legacy_leaf.comp). */
#define M5_TRI_MARKER_OPAQUE        0x8u
#define M5_TRI_GEOMETRY_MASK        0xffffffu
#define M5_PRIM_INDEX_MASK          0x3fffffffu
#define M5_PRIM_ROTATION_SHIFT      30u
#define M5_AABB_GEOMETRY_MASK       0x3fffffffu
#define M5_AABB_OPAQUE              (1u << 31)
#define M5_INST_FLAGS_B             8u
#define M5_INST_FACING_CULL_DISABLE (1u << 0)
#define M5_INST_FLIP_FACING         (1u << 1)
#define M5_INST_FORCE_OPAQUE        (1u << 2)
#define M5_INST_FORCE_NO_OPAQUE     (1u << 3)
#define M5_BOX_EPSILON              (1.0f / (1 << 20))

bool
hk_m5_rt_supported(const struct agx_device *dev)
{
   return dev && agx_chip_g17_m5(dev->chip) &&
          agx_chip_isa_encoding(dev->chip) == AGX_ISA_ENCODING_AGX3C &&
          (dev->params.features & DRM_ASAHI_FEATURE_COMPUTE_RESOURCES) &&
          agx_compute_ray_query(dev);
}

static nir_def *
rt_scs_load(nir_builder *b, unsigned n, nir_def *addr)
{
   return nir_load_scs_indexed_agx(b, n, 32, addr, nir_imm_int(b, 0),
                                   .base = 0, .component = 4);
}

static void
rt_scs_store(nir_builder *b, nir_def *val, nir_def *addr)
{
   nir_store_scs_indexed_agx(b, val, addr, nir_imm_int(b, 0),
                             .base = 0, .component = 4);
}

static nir_def *
rt_s3_base(nir_builder *b, nir_def *tid)
{
   return nir_iadd_imm(b, nir_ishl_imm(b, tid, 6), 0x8000u);
}

static nir_def *
rt_s6_base(nir_builder *b, nir_def *tid, const struct hk_m5_rt *rt)
{
   return nir_iadd_imm(b, nir_ishl_imm(b, tid, 3), rt->driver_end);
}

static nir_def *
rt_s10_warp_base(nir_builder *b, nir_def *tid, const struct hk_m5_rt *rt)
{
   return nir_iadd_imm(
      b, nir_ishl_imm(b, nir_iand_imm(b, tid, ~31u),
                      hk_m5_rt_s10_stride_shift(rt)),
      rt->stacks_end);
}

static nir_def *
rt_s10_hdr_addr(nir_builder *b, nir_def *warp_base, nir_def *lane)
{
   return nir_iadd(b, warp_base, nir_ishl_imm(b, lane, 4));
}

static nir_def *
rt_s10_comm_addr(nir_builder *b, nir_def *warp_base, nir_def *lane)
{
   return nir_iadd_imm(b, nir_iadd(b, warp_base, nir_ishl_imm(b, lane, 5)),
                       HK_M5_RT_S10_COMMITTED_B);
}

static nir_def *
rt_s10_cand_addr(nir_builder *b, nir_def *warp_base, nir_def *lane, nir_def *slot)
{
   nir_def *off = nir_iadd(b, nir_ishl_imm(b, slot, 10), nir_ishl_imm(b, lane, 5));
   return nir_iadd_imm(b, nir_iadd(b, warp_base, off), HK_M5_RT_S10_CANDS_B);
}

static nir_def *
rt_effective_opaque(nir_builder *b, nir_def *ray_flags, nir_def *iflags,
                    nir_def *geom_opaque)
{
   nir_def *opaque = geom_opaque;
   opaque = nir_bcsel(b, nir_test_mask(b, iflags, M5_INST_FORCE_NO_OPAQUE),
                      nir_imm_false(b), opaque);
   opaque = nir_bcsel(b, nir_test_mask(b, iflags, M5_INST_FORCE_OPAQUE),
                      nir_imm_true(b), opaque);
   opaque = nir_bcsel(b, nir_test_mask(b, ray_flags, SpvRayFlagsNoOpaqueKHRMask),
                      nir_imm_false(b), opaque);
   opaque = nir_bcsel(b, nir_test_mask(b, ray_flags, SpvRayFlagsOpaqueKHRMask),
                      nir_imm_true(b), opaque);
   return opaque;
}

static nir_def *
rt_intersect_edge(nir_builder *b, nir_def *v0_x, nir_def *v0_y,
                  nir_def *v1_x, nir_def *v1_y)
{
   nir_def *x = nir_fsub(b, v1_x, v0_x);
   nir_def *y = nir_fsub(b, v1_y, v0_y);
   return nir_ior(b, nir_flt_imm(b, x, 0.0f),
                  nir_iand(b, nir_feq_imm(b, x, 0.0f), nir_flt_imm(b, y, 0.0f)));
}

static nir_def *
rt_intersect_vertex(nir_builder *b, nir_def *v0_x, nir_def *v1_x, nir_def *v2_x)
{
   nir_def *e0 = nir_fsub(b, v1_x, v0_x);
   nir_def *e1 = nir_fsub(b, v2_x, v0_x);
   return nir_iand(b, nir_fle_imm(b, e0, 0.0f), nir_fgt_imm(b, e1, 0.0f));
}

/* Watertight triangle edge test matching hk_nir_lower_m5_ray_queries.c, taking
 * pre-sheared vertices (sx, sy, sz_z) relative to the ray origin. Returns true
 * iff the ray hits the triangle plane with det != 0; t and barycentrics are
 * computed only when the triangle passes the edge and face-cull tests. */
static nir_def *
rt_test_sheared_tri_tie(nir_builder *b, nir_def *sa, nir_def *sb, nir_def *sc,
                        nir_def *neg, nir_def *u, nir_def *vv, nir_def *w)
{
   uint32_t fp_math_ctrl = b->fp_math_ctrl;
   b->fp_math_ctrl |= nir_fp_exact;

   nir_def *edge_a = nir_feq_imm(b, u, 0.0f);
   nir_def *edge_b = nir_feq_imm(b, vv, 0.0f);
   nir_def *edge_c = nir_feq_imm(b, w, 0.0f);
   nir_def *true_def = nir_imm_true(b);
   nir_def *tie = true_def;
   nir_if *tie_if = nir_push_if(
      b, nir_ior(b, edge_a, nir_ior(b, edge_b, edge_c)));
   tie_if->control = nir_selection_control_dont_flatten;
   {
      nir_def *ax = nir_channel(b, sa, 0), *ay = nir_channel(b, sa, 1);
      nir_def *bx = nir_channel(b, sb, 0), *by = nir_channel(b, sb, 1);
      nir_def *cx = nir_channel(b, sc, 0), *cy = nir_channel(b, sc, 1);
      nir_def *tax = nir_bcsel(b, neg, ay, ax), *tay = nir_bcsel(b, neg, ax, ay);
      nir_def *tbx = nir_bcsel(b, neg, by, bx), *tby = nir_bcsel(b, neg, bx, by);
      nir_def *tcx = nir_bcsel(b, neg, cy, cx), *tcy = nir_bcsel(b, neg, cx, cy);
      nir_def *own_edge = nir_ior(
         b,
         nir_ior(b, nir_iand(b, edge_a, rt_intersect_edge(b, tbx, tby, tcx, tcy)),
                 nir_iand(b, edge_b, rt_intersect_edge(b, tcx, tcy, tax, tay))),
         nir_iand(b, edge_c, rt_intersect_edge(b, tax, tay, tbx, tby)));
      nir_def *vert_a = nir_iand(b, edge_b, edge_c);
      nir_def *vert_b = nir_iand(b, edge_a, edge_c);
      nir_def *vert_c = nir_iand(b, edge_a, edge_b);
      nir_def *own_vertex = nir_ior(
         b,
         nir_ior(b, nir_iand(b, vert_a, rt_intersect_vertex(b, tax, tbx, tcx)),
                 nir_iand(b, vert_b, rt_intersect_vertex(b, tbx, tcx, tax))),
         nir_iand(b, vert_c, rt_intersect_vertex(b, tcx, tax, tbx)));
      nir_def *is_vertex = nir_ior(b, nir_ior(b, vert_a, vert_b), vert_c);
      tie = nir_iand(b, own_edge, nir_ior(b, nir_inot(b, is_vertex), own_vertex));
   }
   nir_pop_if(b, NULL);
   b->fp_math_ctrl = fp_math_ctrl;
   return nir_if_phi(b, tie, true_def);
}

static nir_def *
rt_rotate_bary(nir_builder *b, nir_def *rot, nir_def *b1, nir_def *b2)
{
   nir_def *b0 = nir_fsub(b, nir_fsub_imm(b, 1.0f, b1), b2);
   nir_def *rot1 = nir_ieq_imm(b, rot, 1);
   nir_def *rot2 = nir_ieq_imm(b, rot, 2);
   nir_def *u = nir_bcsel(b, rot2, b2, nir_bcsel(b, rot1, b0, b1));
   nir_def *v = nir_bcsel(b, rot2, b0, nir_bcsel(b, rot1, b1, b2));
   return nir_vec2(b, u, v);
}

static nir_def *
rt_shear_vertex(nir_builder *b, nir_def *v, nir_def *org, nir_def *z_is_x,
                nir_def *z_is_y, nir_def *sx, nir_def *sy)
{
   uint32_t fp_math_ctrl = b->fp_math_ctrl;
   b->fp_math_ctrl |= nir_fp_exact;
   nir_def *p = nir_fsub(b, v, org);
   nir_def *p0 = nir_channel(b, p, 0);
   nir_def *p1 = nir_channel(b, p, 1);
   nir_def *p2 = nir_channel(b, p, 2);
   nir_def *pz = nir_bcsel(b, z_is_x, p0, nir_bcsel(b, z_is_y, p1, p2));
   nir_def *px = nir_bcsel(b, z_is_x, p1, nir_bcsel(b, z_is_y, p2, p0));
   nir_def *py = nir_bcsel(b, z_is_x, p2, nir_bcsel(b, z_is_y, p0, p1));
   nir_def *res = nir_vec3(b, nir_ffma(b, nir_fneg(b, sx), pz, px),
                           nir_ffma(b, nir_fneg(b, sy), pz, py),
                           pz);
   b->fp_math_ctrl = fp_math_ctrl;
   return res;
}

/* Decode offset_in_ray == 0 from s1_base + 0x00..0x3f (for callbacks whose
 * control word may dispatch multiple lanes per ray, such as the nop fallback). */
static nir_def *
rt_load_is_leader(nir_builder *b, nir_def *s1_base, nir_def *slane)
{
   nir_def *lm_addr =
      nir_iadd(b, s1_base, nir_iand_imm(b, nir_ishl_imm(b, slane, 1), ~3u));
   nir_def *lm_word = rt_scs_load(b, 1, lm_addr);
   nir_def *lm_shift = nir_ishl_imm(b, nir_iand_imm(b, slane, 1), 4);
   nir_def *off = nir_iand_imm(b, nir_ushr_imm(b, nir_ushr(b, lm_word, lm_shift), 8), 0xffu);
   return nir_ieq_imm(b, off, 0);
}

/* Stage-B exit contract:
 * 1. Barrier so all s1 input reads across the clique complete before
 *    return_token[0..31] overwrites s1_base + 0x00..0x7f.
 * 2. Leader lanes (offset_in_ray == 0) write their 32-bit return_token to
 *    s1_base + 4 * slane:
 *      [11:0]  ray_id (sr58 & 0x0fff)
 *      [12]    instance_level_lsb (sr58 & 0x1000)
 *      [14:13] action: 0=cont+reload tmax, 1=cont, 2=early terminate, 3=suspend
 *      [24]    any_hit in this batch
 * 3. SCS publish barrier (17 09 00 06 00 00) immediately before stop. */
static void
rt_emit_return_token(nir_builder *b, nir_def *s1_base, nir_def *slane,
                     nir_def *raw_sr58, nir_def *is_leader,
                     nir_def *run_early_term, nir_def *run_suspend,
                     nir_def *run_has_op)
{
   nir_rt_scs_barrier_agx(b);

   nir_push_if(b, is_leader);
   {
      nir_def *act = nir_bcsel(
         b, run_early_term, nir_imm_int(b, 2),
         nir_bcsel(b, run_suspend, nir_imm_int(b, 3),
                   nir_bcsel(b, run_has_op, nir_imm_int(b, 0),
                             nir_imm_int(b, 1))));
      nir_def *tok = nir_ior(b, nir_iand_imm(b, raw_sr58, 0x1fffu),
                             nir_ishl_imm(b, act, 13));
      rt_scs_store(b, tok, nir_iadd(b, s1_base, nir_ishl_imm(b, slane, 2)));
   }
   nir_pop_if(b, NULL);

   nir_rt_scs_barrier_agx(b);
}

/* Stage-B triangle intersection callback (IFT slot 50).
 * With HK_M5_RT_TRI_CTRL max_parallel_leaves_log2 = 0, each active lane in a
 * wave belongs to a distinct ray (at most one leaf / two triangles per ray per
 * wave), so no cross-lane reduction or lane-map decode is needed. */
nir_shader *
hk_m5_rt_build_tri_program(const struct hk_m5_rt *rt)
{
   if (!rt)
      return NULL;
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options,
                                                  "m5_rt_tri_cb");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *raw_sr58 = nir_u2u32(&b, nir_load_scs_ray_index_agx(&b));
   nir_def *tid = nir_iand_imm(&b, raw_sr58, 0x0fffu);
   nir_def *slane = nir_u2u32(&b, nir_load_scs_thread_index_agx(&b));

   nir_def *s1_base =
      nir_ishl_imm(&b, nir_u2u32(&b, nir_load_scs_batch_index_agx(&b)), 9);
   nir_def *s10_warp = rt_s10_warp_base(&b, tid, rt);
   nir_def *s10_lane = nir_iand_imm(&b, tid, 31u);
   nir_def *s10_hdr = rt_s10_hdr_addr(&b, s10_warp, s10_lane);

   nir_def *leaf_lo =
      rt_scs_load(&b, 1, nir_iadd(&b, nir_iadd_imm(&b, s1_base, 0x40),
                                  nir_ishl_imm(&b, slane, 2)));
   nir_def *s1_c4 = rt_scs_load(&b, 1, nir_iadd_imm(&b, s1_base, 0xc4));
   nir_def *leaf_hi = nir_iand_imm(&b, s1_c4, 0xffffu);
   nir_def *force_suspend = nir_ine_imm(&b, nir_ushr_imm(&b, s1_c4, 16), 0);
   nir_def *leaf_va = nir_pack_64_2x32_split(&b, leaf_lo, leaf_hi);

   nir_def *hdr = rt_scs_load(&b, 4, s10_hdr);
   nir_def *old_committed_t = nir_channel(&b, hdr, 0);
   nir_def *old_status = nir_channel(&b, hdr, 1);
   nir_def *ray_flags = nir_channel(&b, hdr, 2);
   nir_def *tmin = nir_channel(&b, hdr, 3);
   nir_def *old_cv = nir_test_mask(&b, old_status, HK_M5_RT_S10_COMMITTED);
   nir_def *old_cnt = nir_iand_imm(&b, old_status, HK_M5_RT_S10_CAND_MASK);
   nir_def *term_first =
      nir_test_mask(&b, ray_flags, SpvRayFlagsTerminateOnFirstHitKHRMask);
   nir_def *skip_ray = nir_ior(
      &b, nir_test_mask(&b, ray_flags, SpvRayFlagsSkipTrianglesKHRMask),
      nir_iand(&b, old_cv, term_first));

   nir_variable *has_op_v = nir_local_variable_create(b.impl, glsl_bool_type(), "has_op");
   nir_variable *op_t_v = nir_local_variable_create(b.impl, glsl_float_type(), "op_t");
   nir_variable *op_u_v = nir_local_variable_create(b.impl, glsl_float_type(), "op_u");
   nir_variable *op_v_v = nir_local_variable_create(b.impl, glsl_float_type(), "op_v");
   nir_variable *op_prim_v = nir_local_variable_create(b.impl, glsl_uint_type(), "op_prim");
   nir_variable *op_ff_v = nir_local_variable_create(b.impl, glsl_uint_type(), "op_ff");
   nir_variable *na_cnt_v = nir_local_variable_create(b.impl, glsl_uint_type(), "na_cnt");

   nir_store_var(&b, has_op_v, nir_imm_false(&b), 1);
   nir_store_var(&b, op_t_v, old_committed_t, 1);
   nir_store_var(&b, op_u_v, nir_undef(&b, 1, 32), 1);
   nir_store_var(&b, op_v_v, nir_undef(&b, 1, 32), 1);
   nir_store_var(&b, op_prim_v, nir_undef(&b, 1, 32), 1);
   nir_store_var(&b, op_ff_v, nir_undef(&b, 1, 32), 1);
   nir_store_var(&b, na_cnt_v, nir_imm_int(&b, 0), 1);

   const enum gl_access_qualifier ro_access =
      ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER;

   const uint32_t max_cands = hk_m5_rt_s10_max_cands(rt);
   const uint32_t suspend_thresh = hk_m5_rt_s10_suspend_thresh(rt);
   const bool allow_vis_fast =
      debug_get_bool_option("HK_M5_RT_VIS_FAST_CB", true);

   nir_push_if(&b, nir_iand(&b, nir_inot(&b, skip_ray), nir_ine_imm(&b, leaf_va, 0)));
   {
      /* Issue all four 16-byte loads of the 64-byte leaf cache line up front
       * (without ACCESS_CAN_REORDER so AIR does not sink them past the opacity
       * branch) alongside the s6 instance pointer and flags so latency overlaps
       * the shear-basis setup. */
      nir_def *d[16];
      for (unsigned q = 0; q < 4; ++q) {
         nir_def *v = nir_load_global(&b, 4, 32, nir_iadd_imm(&b, leaf_va, 16 * q),
                                      .align_mul = 16, .access = ACCESS_NON_WRITEABLE);
         for (unsigned c = 0; c < 4; ++c)
            d[4 * q + c] = nir_channel(&b, v, c);
      }

      nir_def *inst_w = rt_scs_load(&b, 2, rt_s6_base(&b, tid, rt));
      nir_def *inst_va = nir_pack_64_2x32(&b, inst_w);
      nir_def *has_inst = nir_ine_imm(&b, inst_va, 0);
      nir_def *iflags_addr = nir_bcsel(
         &b, has_inst, nir_iadd_imm(&b, inst_va, M5_INST_FLAGS_B),
         nir_iadd_imm(&b, leaf_va, 8));
      nir_def *raw_iflags = nir_load_global(&b, 1, 32, iflags_addr,
                                            .align_mul = 4, .access = ro_access);

      /* Hoist s3 ray + shear-basis setup ahead of opacity_cull so its ALU & rcp
       * execute in the latency shadow of the global leaf + iflags loads. */
      nir_def *s3_ray = rt_s3_base(&b, tid);
      nir_def *r0 = rt_scs_load(&b, 4, nir_iadd_imm(&b, s3_ray, 0x20));
      nir_def *r1 = rt_scs_load(&b, 4, nir_iadd_imm(&b, s3_ray, 0x30));
      nir_def *org = nir_vec3(&b, nir_channel(&b, r0, 1),
                              nir_channel(&b, r0, 3), nir_channel(&b, r1, 1));
      nir_def *dir = nir_vec3(&b, nir_channel(&b, r0, 2),
                              nir_channel(&b, r1, 0), nir_channel(&b, r1, 2));

      uint32_t fp_save = b.fp_math_ctrl;
      b.fp_math_ctrl |= nir_fp_exact;
      nir_def *abs_dir = nir_fabs(&b, dir);
      nir_def *ax_ = nir_channel(&b, abs_dir, 0);
      nir_def *ay_ = nir_channel(&b, abs_dir, 1);
      nir_def *az_ = nir_channel(&b, abs_dir, 2);
      nir_def *z_is_x = nir_iand(&b, nir_fge(&b, ax_, ay_), nir_fge(&b, ax_, az_));
      nir_def *z_is_y = nir_iand(&b, nir_inot(&b, z_is_x), nir_fge(&b, ay_, az_));
      nir_def *dx = nir_channel(&b, dir, 0);
      nir_def *dy = nir_channel(&b, dir, 1);
      nir_def *dz = nir_channel(&b, dir, 2);
      nir_def *dir_z = nir_bcsel(&b, z_is_x, dx, nir_bcsel(&b, z_is_y, dy, dz));
      nir_def *dir_x = nir_bcsel(&b, z_is_x, dy, nir_bcsel(&b, z_is_y, dz, dx));
      nir_def *dir_y = nir_bcsel(&b, z_is_x, dz, nir_bcsel(&b, z_is_y, dx, dy));
      nir_def *neg = nir_flt_imm(&b, dir_z, 0.0f);
      nir_def *sz = nir_frcp(&b, dir_z);
      nir_def *sx = nir_fmul(&b, dir_x, sz);
      nir_def *sy = nir_fmul(&b, dir_y, sz);
      b.fp_math_ctrl = fp_save;

      nir_def *iflags = nir_bcsel(&b, has_inst, raw_iflags, nir_imm_int(&b, 0));
      nir_def *opaque =
         rt_effective_opaque(&b, ray_flags, iflags,
                             nir_test_mask(&b, d[0], M5_TRI_MARKER_OPAQUE));
      nir_def *cull_op =
         nir_test_mask(&b, ray_flags, SpvRayFlagsCullOpaqueKHRMask);
      nir_def *cull_no =
         nir_test_mask(&b, ray_flags, SpvRayFlagsCullNoOpaqueKHRMask);
      nir_def *opacity_cull = nir_bcsel(&b, opaque, cull_op, cull_no);

      nir_push_if(&b, nir_inot(&b, opacity_cull));
      {
         nir_def *v0 = nir_vec3(&b, d[1], d[5], d[9]);
         nir_def *v1 = nir_vec3(&b, d[2], d[6], d[10]);
         nir_def *v2 = nir_vec3(&b, d[3], d[7], d[11]);
         nir_def *v3 = nir_vec3(&b, d[4], d[8], d[12]);
         nir_def *sv0 = rt_shear_vertex(&b, v0, org, z_is_x, z_is_y, sx, sy);
         nir_def *sv1 = rt_shear_vertex(&b, v1, org, z_is_x, z_is_y, sx, sy);
         nir_def *sv2 = rt_shear_vertex(&b, v2, org, z_is_x, z_is_y, sx, sy);
         nir_def *sv3 = rt_shear_vertex(&b, v3, org, z_is_x, z_is_y, sx, sy);

         nir_def *cull_back =
            nir_test_mask(&b, ray_flags, SpvRayFlagsCullBackFacingTrianglesKHRMask);
         nir_def *cull_front =
            nir_test_mask(&b, ray_flags, SpvRayFlagsCullFrontFacingTrianglesKHRMask);
         nir_def *no_fcull = nir_test_mask(&b, iflags, M5_INST_FACING_CULL_DISABLE);
         nir_def *flip = nir_ixor(&b, nir_test_mask(&b, iflags, M5_INST_FLIP_FACING), neg);
         nir_def *allow_pos = nir_ior(&b, no_fcull,
                                      nir_inot(&b, nir_bcsel(&b, flip, cull_back, cull_front)));
         nir_def *allow_neg = nir_ior(&b, no_fcull,
                                      nir_inot(&b, nir_bcsel(&b, flip, cull_front, cull_back)));
         nir_def *word_a = d[14], *word_b = d[15];
         nir_def *has_b = nir_ine(&b, word_a, word_b);
         nir_def *u_tri_a = NULL;

         for (unsigned tri_i = 0; tri_i < 2; ++tri_i) {
            if (tri_i == 1) {
               nir_def *skip_b = nir_iand(&b, term_first, nir_load_var(&b, has_op_v));
               nir_if *optional_b =
                  nir_push_if(&b, nir_iand(&b, has_b, nir_inot(&b, skip_b)));
               optional_b->control = nir_selection_control_dont_flatten;
            }

            nir_def *sa = tri_i == 0 ? sv0 : sv2;
            nir_def *sb = sv1;
            nir_def *sc = tri_i == 0 ? sv2 : sv3;
            nir_def *word = tri_i == 0 ? word_a : word_b;

            uint32_t fp_e = b.fp_math_ctrl;
            b.fp_math_ctrl |= nir_fp_exact;
            nir_def *ax = nir_channel(&b, sa, 0), *ay = nir_channel(&b, sa, 1);
            nir_def *bx = nir_channel(&b, sb, 0), *by = nir_channel(&b, sb, 1);
            nir_def *cx = nir_channel(&b, sc, 0), *cy = nir_channel(&b, sc, 1);
            nir_def *u = nir_fsub(&b, nir_fmul(&b, cx, by), nir_fmul(&b, cy, bx));
            nir_def *vv = nir_fsub(&b, nir_fmul(&b, ax, cy), nir_fmul(&b, ay, cx));
            nir_def *w = tri_i == 0
                            ? nir_fsub(&b, nir_fmul(&b, bx, ay), nir_fmul(&b, by, ax))
                            : nir_fneg(&b, u_tri_a);
            if (tri_i == 0)
               u_tri_a = u;
            b.fp_math_ctrl = fp_e;

            nir_def *all_ge = nir_iand(
               &b, nir_iand(&b, nir_fge_imm(&b, u, 0.0f), nir_fge_imm(&b, vv, 0.0f)),
               nir_fge_imm(&b, w, 0.0f));
            nir_def *all_le = nir_iand(
               &b, nir_iand(&b, nir_fle_imm(&b, u, 0.0f), nir_fle_imm(&b, vv, 0.0f)),
               nir_fle_imm(&b, w, 0.0f));
            nir_def *pos_hit = nir_iand(&b, nir_iand(&b, all_ge, nir_inot(&b, all_le)), allow_pos);
            nir_def *neg_hit = nir_iand(&b, nir_iand(&b, all_le, nir_inot(&b, all_ge)), allow_neg);
            nir_def *geom_hit = nir_ior(&b, pos_hit, neg_hit);

            nir_if *hit_if = nir_push_if(&b, geom_hit);
            hit_if->control = nir_selection_control_dont_flatten;
            {
               nir_def *tie_ok = rt_test_sheared_tri_tie(&b, sa, sb, sc, neg, u, vv, w);

               uint32_t fp_t = b.fp_math_ctrl;
               b.fp_math_ctrl |= nir_fp_exact;
               nir_def *det = nir_fadd(&b, u, nir_fadd(&b, vv, w));
               nir_def *az = nir_fmul(&b, sz, nir_channel(&b, sa, 2));
               nir_def *bz = nir_fmul(&b, sz, nir_channel(&b, sb, 2));
               nir_def *cz = nir_fmul(&b, sz, nir_channel(&b, sc, 2));
               nir_def *t_num = nir_fadd(
                  &b,
                  nir_fadd(&b, nir_fmul(&b, u, az), nir_fmul(&b, vv, bz)),
                  nir_fmul(&b, w, cz));
               nir_def *inv_det = nir_frcp(&b, det);
               nir_def *t = nir_fmul(&b, t_num, inv_det);
               b.fp_math_ctrl = fp_t;

               nir_def *cur_cv = nir_ior(&b, old_cv, nir_load_var(&b, has_op_v));
               nir_def *cur_t = nir_load_var(&b, op_t_v);
               nir_def *upper_ok = nir_bcsel(&b, cur_cv, nir_flt(&b, t, cur_t),
                                             nir_fge(&b, cur_t, t));
               nir_def *in_iv = nir_iand(
                  &b, nir_iand(&b, tie_ok, nir_fneu_imm(&b, det, 0.0f)),
                  nir_iand(&b, nir_fge(&b, t, tmin), upper_ok));

               nir_if *iv_if = nir_push_if(&b, in_iv);
               iv_if->control = nir_selection_control_dont_flatten;
               {
                  if (allow_vis_fast) {
                     nir_def *vis_fast = nir_iand(
                        &b,
                        nir_test_mask(&b, old_status,
                                      HK_M5_RT_S10_VISIBILITY_ONLY),
                        term_first);
                     nir_if *vis_if = nir_push_if(&b, nir_iand(&b, opaque, vis_fast));
                     vis_if->control = nir_selection_control_dont_flatten;
                     {
                        nir_store_var(&b, has_op_v, nir_imm_true(&b), 1);
                     }
                     nir_push_else(&b, NULL);
                  }
                  {
                     uint32_t fp_b = b.fp_math_ctrl;
                     b.fp_math_ctrl |= nir_fp_exact;
                     nir_def *b1 = nir_fmul(&b, vv, inv_det);
                     nir_def *b2 = nir_fmul(&b, w, inv_det);
                     b.fp_math_ctrl = fp_b;

                     nir_def *bary = rt_rotate_bary(
                        &b, nir_ushr_imm(&b, word, M5_PRIM_ROTATION_SHIFT), b1, b2);
                     nir_def *prim = nir_iand_imm(&b, word, M5_PRIM_INDEX_MASK);
                     nir_def *geom = nir_iand_imm(&b, d[13], M5_TRI_GEOMETRY_MASK);
                     nir_def *leaf_lo_h = nir_iand_imm(
                        &b, nir_unpack_64_2x32_split_x(&b, leaf_va),
                        HK_M5_RT_S10_LEAF_LO_MASK);
                     nir_def *leaf_hi_h = nir_unpack_64_2x32_split_y(&b, leaf_va);
                     nir_def *inst_hi_tagged =
                        nir_ior(&b,
                                nir_iand_imm(&b, nir_channel(&b, inst_w, 1),
                                             HK_M5_RT_S10_INST_HI_MASK),
                                nir_ishl_imm(&b, leaf_hi_h, HK_M5_RT_S10_LEAF_HI_SHIFT));
                     nir_def *ff = nir_ixor(&b, all_ge, flip);
                     nir_def *ff_u = nir_ior(
                        &b, nir_b2i32(&b, ff),
                        tri_i ? nir_ior_imm(&b, leaf_lo_h, HK_M5_RT_S10_LEAF_TRI_B)
                              : leaf_lo_h);

                     nir_push_if(&b, opaque);
                     {
                        nir_store_var(&b, has_op_v, nir_imm_true(&b), 1);
                        nir_store_var(&b, op_t_v, t, 1);
                        nir_store_var(&b, op_u_v, nir_channel(&b, bary, 0), 1);
                        nir_store_var(&b, op_v_v, nir_channel(&b, bary, 1), 1);
                        nir_store_var(&b, op_prim_v, prim, 1);
                        nir_store_var(&b, op_ff_v, ff_u, 1);
                     }
                     nir_push_else(&b, NULL);
                     {
                        nir_def *idx = nir_load_var(&b, na_cnt_v);
                        nir_def *slot = nir_iadd(&b, old_cnt, idx);
                        nir_store_var(&b, na_cnt_v, nir_iadd_imm(&b, idx, 1), 1);
                        nir_push_if(&b, nir_ult_imm(&b, slot, max_cands));
                        {
                           nir_def *c_at =
                              rt_s10_cand_addr(&b, s10_warp, s10_lane, slot);
                           rt_scs_store(&b,
                                        nir_vec4(&b, t, nir_channel(&b, bary, 0),
                                                 nir_channel(&b, bary, 1), prim),
                                        c_at);
                           rt_scs_store(&b,
                                        nir_vec4(&b, geom, ff_u,
                                                 nir_channel(&b, inst_w, 0),
                                                 inst_hi_tagged),
                                        nir_iadd_imm(&b, c_at, 16));
                        }
                        nir_pop_if(&b, NULL);
                     }
                     nir_pop_if(&b, NULL);
                  }
                  if (allow_vis_fast)
                     nir_pop_if(&b, NULL);
               }
               nir_pop_if(&b, NULL);
            }
            nir_pop_if(&b, NULL);

            if (tri_i == 1)
               nir_pop_if(&b, NULL);
         }

         nir_def *store_comm = nir_load_var(&b, has_op_v);
         if (allow_vis_fast) {
            nir_def *vis_fast = nir_iand(
               &b, nir_test_mask(&b, old_status, HK_M5_RT_S10_VISIBILITY_ONLY),
               term_first);
            store_comm = nir_iand(&b, store_comm, nir_inot(&b, vis_fast));
         }
         nir_push_if(&b, store_comm);
         {
            nir_def *geom = nir_iand_imm(&b, d[13], M5_TRI_GEOMETRY_MASK);
            nir_def *leaf_hi_h = nir_unpack_64_2x32_split_y(&b, leaf_va);
            nir_def *inst_hi_tagged =
               nir_ior(&b,
                       nir_iand_imm(&b, nir_channel(&b, inst_w, 1),
                                    HK_M5_RT_S10_INST_HI_MASK),
                       nir_ishl_imm(&b, leaf_hi_h, HK_M5_RT_S10_LEAF_HI_SHIFT));
            nir_def *comm_at = rt_s10_comm_addr(&b, s10_warp, s10_lane);
            rt_scs_store(&b,
                         nir_vec4(&b, nir_load_var(&b, op_t_v),
                                  nir_load_var(&b, op_u_v),
                                  nir_load_var(&b, op_v_v),
                                  nir_load_var(&b, op_prim_v)),
                         comm_at);
            rt_scs_store(&b,
                         nir_vec4(&b, geom, nir_load_var(&b, op_ff_v),
                                  nir_channel(&b, inst_w, 0), inst_hi_tagged),
                         nir_iadd_imm(&b, comm_at, 16));
         }
         nir_pop_if(&b, NULL);
      }
      nir_pop_if(&b, NULL);
   }
   nir_pop_if(&b, NULL);

   nir_def *has_op = nir_load_var(&b, has_op_v);
   nir_def *op_t = nir_load_var(&b, op_t_v);
   nir_def *na_cnt = nir_load_var(&b, na_cnt_v);
   nir_def *new_cv = nir_ior(&b, old_cv, has_op);
   nir_def *run_early = nir_iand(&b, new_cv, term_first);
   nir_def *total = nir_iadd(&b, old_cnt, na_cnt);
   nir_def *susp = nir_iand(
      &b, nir_inot(&b, run_early),
      nir_ior(&b, force_suspend,
              nir_ugt_imm(&b, total, suspend_thresh)));

   nir_push_if(&b, has_op);
   {
      nir_def *st = nir_ior_imm(
         &b, old_status, HK_M5_RT_S10_COMMITTED | HK_M5_RT_S10_NEW_COMMITTED);
      st = nir_bcsel(&b, susp, nir_ior_imm(&b, st, HK_M5_RT_S10_SUSPENDED), st);
      if (allow_vis_fast) {
         nir_def *vis_fast = nir_iand(
            &b, nir_test_mask(&b, old_status, HK_M5_RT_S10_VISIBILITY_ONLY),
            term_first);
         nir_if *vf_if = nir_push_if(&b, vis_fast);
         vf_if->control = nir_selection_control_dont_flatten;
         {
            rt_scs_store(&b, st,
                         nir_iadd_imm(&b, s10_hdr, HK_M5_RT_S10_STATUS_B));
         }
         nir_push_else(&b, NULL);
         {
            rt_scs_store(&b, nir_vec2(&b, op_t, st), s10_hdr);
            rt_scs_store(&b, hk_m5_rt_admit_tmax(&b, op_t),
                         nir_iadd_imm(&b, rt_s3_base(&b, tid), 0x18));
         }
         nir_pop_if(&b, NULL);
      } else {
         rt_scs_store(&b, nir_vec2(&b, op_t, st), s10_hdr);
         rt_scs_store(&b, hk_m5_rt_admit_tmax(&b, op_t),
                      nir_iadd_imm(&b, rt_s3_base(&b, tid), 0x18));
      }
   }
   nir_push_else(&b, NULL);
   {
      nir_push_if(&b, nir_ior(&b, nir_ine_imm(&b, na_cnt, 0), susp));
      {
         nir_def *new_cnt = nir_umin(&b, total, nir_imm_int(&b, max_cands));
         nir_def *st = nir_ior(
            &b, nir_iand_imm(&b, old_status, ~HK_M5_RT_S10_CAND_MASK), new_cnt);
         st = nir_bcsel(&b, nir_ugt_imm(&b, total, max_cands),
                        nir_ior_imm(&b, st, HK_M5_RT_S10_OVERFLOW), st);
         st = nir_bcsel(&b, susp, nir_ior_imm(&b, st, HK_M5_RT_S10_SUSPENDED), st);
         rt_scs_store(&b, st, nir_iadd_imm(&b, s10_hdr, HK_M5_RT_S10_STATUS_B));
      }
      nir_pop_if(&b, NULL);
   }
   nir_pop_if(&b, NULL);

   rt_emit_return_token(&b, s1_base, slane, raw_sr58, nir_imm_true(&b),
                        run_early, susp, has_op);
   return b.shader;
}

/* Stage-B AABB intersection callback (IFT slot 560).
 * With HK_M5_RT_AABB_CTRL max_parallel_leaves_log2 = 0, each active lane in a
 * wave belongs to a distinct ray (at most one AABB leaf per ray per wave). */
nir_shader *
hk_m5_rt_build_aabb_program(const struct hk_m5_rt *rt)
{
   if (!rt)
      return NULL;
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options,
                                                  "m5_rt_aabb_cb");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *raw_sr58 = nir_u2u32(&b, nir_load_scs_ray_index_agx(&b));
   nir_def *tid = nir_iand_imm(&b, raw_sr58, 0x0fffu);
   nir_def *slane = nir_u2u32(&b, nir_load_scs_thread_index_agx(&b));

   nir_def *s1_base =
      nir_ishl_imm(&b, nir_u2u32(&b, nir_load_scs_batch_index_agx(&b)), 9);
   nir_def *s3_base = rt_s3_base(&b, tid);
   nir_def *s10_warp = rt_s10_warp_base(&b, tid, rt);
   nir_def *s10_lane = nir_iand_imm(&b, tid, 31u);
   nir_def *s10_hdr = rt_s10_hdr_addr(&b, s10_warp, s10_lane);

   nir_def *leaf_lo =
      rt_scs_load(&b, 1, nir_iadd(&b, nir_iadd_imm(&b, s1_base, 0x40),
                                  nir_ishl_imm(&b, slane, 2)));
   nir_def *s1_c4 = rt_scs_load(&b, 1, nir_iadd_imm(&b, s1_base, 0xc4));
   nir_def *leaf_hi = nir_iand_imm(&b, s1_c4, 0xffffu);
   nir_def *force_suspend = nir_ine_imm(&b, nir_ushr_imm(&b, s1_c4, 16), 0);
   nir_def *leaf_va = nir_pack_64_2x32_split(&b, leaf_lo, leaf_hi);

   nir_def *hdr = rt_scs_load(&b, 4, s10_hdr);
   nir_def *old_committed_t = nir_channel(&b, hdr, 0);
   nir_def *old_status = nir_channel(&b, hdr, 1);
   nir_def *ray_flags = nir_channel(&b, hdr, 2);
   nir_def *tmin = nir_channel(&b, hdr, 3);
   nir_def *old_cv = nir_test_mask(&b, old_status, HK_M5_RT_S10_COMMITTED);
   nir_def *old_cnt = nir_iand_imm(&b, old_status, HK_M5_RT_S10_CAND_MASK);
   nir_def *term_first =
      nir_test_mask(&b, ray_flags, SpvRayFlagsTerminateOnFirstHitKHRMask);
   nir_def *run_early = nir_iand(&b, old_cv, term_first);
   nir_def *skip_ray = nir_ior(
      &b, nir_test_mask(&b, ray_flags, SpvRayFlagsSkipAABBsKHRMask), run_early);

   const uint32_t max_cands = hk_m5_rt_s10_max_cands(rt);
   const uint32_t suspend_thresh = hk_m5_rt_s10_suspend_thresh(rt);

   nir_variable *hit_v = nir_local_variable_create(b.impl, glsl_bool_type(), "hit");
   nir_store_var(&b, hit_v, nir_imm_false(&b), 1);

   const enum gl_access_qualifier ro_access =
      ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER;

   nir_push_if(&b, nir_iand(&b, nir_inot(&b, skip_ray), nir_ine_imm(&b, leaf_va, 0)));
   {
      nir_def *d[12];
      for (unsigned q = 0; q < 3; ++q) {
         nir_def *v = nir_load_global(&b, 4, 32, nir_iadd_imm(&b, leaf_va, 16 * q),
                                      .align_mul = 16, .access = ro_access);
         for (unsigned c = 0; c < 4; ++c)
            d[4 * q + c] = nir_channel(&b, v, c);
      }
      nir_def *lo = nir_vec3(&b, d[1], d[2], d[3]);
      nir_def *hi = nir_vec3(&b, d[4], d[5], d[6]);
      nir_def *geom_word = d[7];

      nir_def *inst_w = rt_scs_load(&b, 2, rt_s6_base(&b, tid, rt));
      nir_def *inst_va = nir_pack_64_2x32(&b, inst_w);
      nir_def *zero_iflags = nir_imm_int(&b, 0);
      nir_def *iflags = zero_iflags;
      nir_push_if(&b, nir_ine_imm(&b, inst_va, 0));
      {
         iflags = nir_load_global(&b, 1, 32,
                                  nir_iadd_imm(&b, inst_va, M5_INST_FLAGS_B),
                                  .align_mul = 4, .access = ro_access);
      }
      nir_pop_if(&b, NULL);
      iflags = nir_if_phi(&b, iflags, zero_iflags);

      nir_def *opaque =
         rt_effective_opaque(&b, ray_flags, iflags,
                             nir_test_mask(&b, geom_word, M5_AABB_OPAQUE));
      nir_def *cull_op = nir_test_mask(&b, ray_flags, SpvRayFlagsCullOpaqueKHRMask);
      nir_def *cull_no = nir_test_mask(&b, ray_flags, SpvRayFlagsCullNoOpaqueKHRMask);
      nir_def *opacity_cull = nir_bcsel(&b, opaque, cull_op, cull_no);

      nir_push_if(&b, nir_inot(&b, opacity_cull));
      {
         nir_def *r0 = rt_scs_load(&b, 4, nir_iadd_imm(&b, s3_base, 0x20));
         nir_def *r1 = rt_scs_load(&b, 4, nir_iadd_imm(&b, s3_base, 0x30));
         nir_def *org = nir_vec3(&b, nir_channel(&b, r0, 1),
                                 nir_channel(&b, r0, 3), nir_channel(&b, r1, 1));
         nir_def *dir = nir_vec3(&b, nir_channel(&b, r0, 2),
                                 nir_channel(&b, r1, 0), nir_channel(&b, r1, 2));

         nir_def *inv = nir_frcp(&b, dir);
         nir_def *t0 = nir_fmul(&b, nir_fsub(&b, lo, org), inv);
         nir_def *t1 = nir_fmul(&b, nir_fsub(&b, hi, org), inv);
         nir_def *tn3 = nir_fmin(&b, t0, t1);
         nir_def *tf3 = nir_fmax(&b, t0, t1);
         nir_def *still = nir_feq_imm(&b, dir, 0.0f);
         nir_def *in_slab = nir_iand(&b, nir_fge(&b, org, lo), nir_fge(&b, hi, org));
         nir_def *big = nir_imm_vec3(&b, FLT_MAX, FLT_MAX, FLT_MAX);
         nir_def *nbig = nir_fneg(&b, big);
         tn3 = nir_bcsel(&b, still, nir_bcsel(&b, in_slab, nbig, big), tn3);
         tf3 = nir_bcsel(&b, still, nir_bcsel(&b, in_slab, big, nbig), tf3);
         nir_def *tn = nir_fmax(&b, nir_fmax(&b, nir_channel(&b, tn3, 0),
                                             nir_channel(&b, tn3, 1)),
                                nir_channel(&b, tn3, 2));
         nir_def *tf = nir_fmin(&b, nir_fmin(&b, nir_channel(&b, tf3, 0),
                                             nir_channel(&b, tf3, 1)),
                                nir_channel(&b, tf3, 2));
         tn = nir_fsub(&b, tn, nir_fmul_imm(&b, nir_fabs(&b, tn), M5_BOX_EPSILON));
         tf = nir_fadd(&b, tf, nir_fmul_imm(&b, nir_fabs(&b, tf), M5_BOX_EPSILON));
         nir_def *box_hit = nir_iand(
            &b, nir_fge(&b, tf, tn),
            nir_iand(&b, nir_fge(&b, tf, tmin), nir_fge(&b, old_committed_t, tn)));

         nir_push_if(&b, box_hit);
         {
            nir_store_var(&b, hit_v, nir_imm_true(&b), 1);
            nir_push_if(&b, nir_ult_imm(&b, old_cnt, max_cands));
            {
               nir_def *c_at =
                  rt_s10_cand_addr(&b, s10_warp, s10_lane, old_cnt);
               nir_def *prim = nir_iand_imm(&b, d[8], M5_PRIM_INDEX_MASK);
               nir_def *geom = nir_iand_imm(&b, geom_word, M5_AABB_GEOMETRY_MASK);
               nir_def *cf = nir_bcsel(
                  &b, opaque,
                  nir_imm_int(&b, HK_M5_RT_CAND_IS_AABB | HK_M5_RT_CAND_OPAQUE),
                  nir_imm_int(&b, HK_M5_RT_CAND_IS_AABB));
               rt_scs_store(&b,
                            nir_vec4(&b, tn, nir_imm_float(&b, 0.0f),
                                     nir_imm_float(&b, 0.0f), prim),
                            c_at);
               rt_scs_store(&b,
                            nir_vec4(&b, geom, cf, nir_channel(&b, inst_w, 0),
                                     nir_channel(&b, inst_w, 1)),
                            nir_iadd_imm(&b, c_at, 16));
            }
            nir_pop_if(&b, NULL);
         }
         nir_pop_if(&b, NULL);
      }
      nir_pop_if(&b, NULL);
   }
   nir_pop_if(&b, NULL);

   nir_def *hit = nir_load_var(&b, hit_v);
   nir_def *total = nir_iadd(&b, old_cnt, nir_b2i32(&b, hit));
   nir_def *susp = nir_iand(
      &b, nir_inot(&b, run_early),
      nir_ior(&b, force_suspend,
              nir_ugt_imm(&b, total, suspend_thresh)));

   nir_push_if(&b, nir_ior(&b, hit, susp));
   {
      nir_def *new_cnt = nir_umin(&b, total, nir_imm_int(&b, max_cands));
      nir_def *st = nir_ior(
         &b, nir_iand_imm(&b, old_status, ~HK_M5_RT_S10_CAND_MASK), new_cnt);
      st = nir_bcsel(&b, nir_ugt_imm(&b, total, max_cands),
                     nir_ior_imm(&b, st, HK_M5_RT_S10_OVERFLOW), st);
      st = nir_bcsel(&b, susp, nir_ior_imm(&b, st, HK_M5_RT_S10_SUSPENDED), st);
      rt_scs_store(&b, st, nir_iadd_imm(&b, s10_hdr, HK_M5_RT_S10_STATUS_B));
   }
   nir_pop_if(&b, NULL);

   rt_emit_return_token(&b, s1_base, slane, raw_sr58, nir_imm_true(&b),
                        run_early, susp, nir_imm_false(&b));
   return b.shader;
}

nir_shader *
hk_m5_rt_build_nop_program(const struct hk_m5_rt *rt)
{
   if (!rt)
      return NULL;
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options,
                                                  "m5_rt_nop_cb");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *batch = nir_u2u32(&b, nir_load_scs_batch_index_agx(&b));
   nir_def *raw_sr58 = nir_u2u32(&b, nir_load_scs_ray_index_agx(&b));
   nir_def *tid = nir_iand_imm(&b, raw_sr58, 0x0fffu);
   nir_def *slane = nir_u2u32(&b, nir_load_scs_thread_index_agx(&b));
   nir_def *s1_base = nir_ishl_imm(&b, batch, 9);
   nir_def *s10_warp = rt_s10_warp_base(&b, tid, rt);
   nir_def *s10_lane = nir_iand_imm(&b, tid, 31u);
   nir_def *s10_hdr = rt_s10_hdr_addr(&b, s10_warp, s10_lane);

   nir_def *is_leader = rt_load_is_leader(&b, s1_base, slane);
   nir_def *meta_c4 = rt_scs_load(&b, 1, nir_iadd_imm(&b, s1_base, 0xc4));
   nir_def *force_suspend = nir_ine_imm(&b, nir_ushr_imm(&b, meta_c4, 16), 0);

   nir_push_if(&b, nir_iand(&b, is_leader, force_suspend));
   {
      nir_def *st = rt_scs_load(&b, 1, nir_iadd_imm(&b, s10_hdr, HK_M5_RT_S10_STATUS_B));
      rt_scs_store(&b, nir_ior_imm(&b, st, HK_M5_RT_S10_SUSPENDED),
                   nir_iadd_imm(&b, s10_hdr, HK_M5_RT_S10_STATUS_B));
   }
   nir_pop_if(&b, NULL);

   rt_emit_return_token(&b, s1_base, slane, raw_sr58, is_leader,
                        nir_imm_false(&b), force_suspend, nir_imm_false(&b));
   return b.shader;
}

/*
 * Intersection programs for Apple-compiled G17S kernels.
 *
 * An Apple-compiled ray query (RIA3 intersector<> over a primitive
 * acceleration structure, without instancing or intersection functions)
 * keeps its traversal state in the 64-byte ray packet, not in section 10
 * (tests/metal/native/rt_layout.md, "g17s"):
 *
 *   +0..+23   origin and direction, interleaved per axis
 *   +24       ray maximum; the committed distance once a hit commits
 *   +28       control word, +32 setup word (the same encodings as
 *             hk_nir_agx3c_rt_packet.h)
 *   +36       flags: bit 8 barycentrics wanted, bits 17..18 opacity cull
 *             (1 opaque, 2 non-opaque), bit 30 no opacity cull
 *   +40       ray minimum
 *   +44       primitive | type << 30 (0 none, 1 triangle)
 *   +48       geometry | suspended << 30 | front facing << 31; its top byte
 *             (+51) is the byte the kernel waits on after intersect_ray and
 *             polls: bit 30 set asks it to continue_ray
 *   +52       barycentrics u, v
 *
 * The leaf program follows RIA3's agx.triangle_test and agx_commit
 * (agx.commit_parallel.triangle): shear axes from the control and setup
 * words, edge functions e0 = x2 y1 - y2 x1 (and rotations), FMA-exact signs
 * when an edge is zero, tmin < t < tmax, facing 1 for det < 0 and 2
 * otherwise, culled by control bits 8..9 and swapped by control bit 6, front
 * facing when 2, opacity from control bits 0..1 and the leaf's opaque marker.
 * The return token is Borealis' (rt_emit_return_token()): RIA3 packs the same
 * ray id, level and action bits.
 */
#define HK_M5_RT_APPLE_TMAX_B   24u
#define HK_M5_RT_APPLE_FLAGS_B  36u
#define HK_M5_RT_APPLE_RESULT_B 48u
#define HK_M5_RT_APPLE_BARY_B   52u

#define HK_M5_RT_APPLE_FLAG_BARY            (1u << 8)
#define HK_M5_RT_APPLE_FLAG_OPACITY_CULL_SH 17u
#define HK_M5_RT_APPLE_FLAG_NO_OPACITY_CULL (1u << 30)
#define HK_M5_RT_APPLE_TRIANGLE             (1u << 30)
#define HK_M5_RT_APPLE_SUSPENDED            (1u << 30)
#define HK_M5_RT_APPLE_FRONT                (1u << 31)
#define HK_M5_RT_APPLE_CTRL_WINDING         (1u << 6)

static nir_def *
rt_apple_axis(nir_builder *b, nir_def *v, nir_def *k)
{
   return nir_bcsel(b, nir_ieq_imm(b, k, 0), nir_channel(b, v, 0),
                    nir_bcsel(b, nir_ieq_imm(b, k, 1), nir_channel(b, v, 1),
                              nir_channel(b, v, 2)));
}

/* Sheared vertex (x, y, z) as agx.triangle_test computes it:
 * x = fma(-d[kx] / d[kz], p[kz], p[kx]), z = p[kz] / d[kz], p = v - o. */
static nir_def *
rt_apple_shear(nir_builder *b, nir_def *v, nir_def *org, nir_def *kx,
               nir_def *ky, nir_def *kz, nir_def *sx, nir_def *sy,
               nir_def *sz)
{
   nir_def *p = nir_fsub(b, v, org);
   nir_def *pz = rt_apple_axis(b, p, kz);
   return nir_vec3(b, nir_ffma(b, sx, pz, rt_apple_axis(b, p, kx)),
                   nir_ffma(b, sy, pz, rt_apple_axis(b, p, ky)),
                   nir_fmul(b, pz, sz));
}

/* Exact comparison of a1 b1 with a2 b2 from the rounded products and their
 * FMA error terms: bit 0 less, bit 1 greater. */
static nir_def *
rt_apple_cmp_products(nir_builder *b, nir_def *a1, nir_def *b1, nir_def *a2,
                      nir_def *b2)
{
   nir_def *p = nir_fmul(b, a1, b1), *q = nir_fmul(b, a2, b2);
   nir_def *pe = nir_ffma(b, a1, b1, nir_fneg(b, p));
   nir_def *qe = nir_ffma(b, a2, b2, nir_fneg(b, q));
   nir_def *eq = nir_feq(b, p, q);
   nir_def *lt = nir_ior(b, nir_flt(b, p, q), nir_iand(b, eq, nir_flt(b, pe, qe)));
   nir_def *gt = nir_ior(b, nir_flt(b, q, p), nir_iand(b, eq, nir_flt(b, qe, pe)));
   return nir_ior(b, nir_b2i32(b, lt), nir_ishl_imm(b, nir_b2i32(b, gt), 1));
}

struct rt_apple_tri {
   nir_def *hit;   /* inside, det != 0, tmin < t < tmax, not facing-culled */
   nir_def *t;
   nir_def *front; /* facing 2 after the winding swap */
   nir_def *b1, *b2;
};

static struct rt_apple_tri
rt_apple_test_tri(nir_builder *b, nir_def *s0, nir_def *s1, nir_def *s2,
                  nir_def *tmin, nir_def *tmax, nir_def *ctrl)
{
   nir_def *x0 = nir_channel(b, s0, 0), *y0 = nir_channel(b, s0, 1);
   nir_def *x1 = nir_channel(b, s1, 0), *y1 = nir_channel(b, s1, 1);
   nir_def *x2 = nir_channel(b, s2, 0), *y2 = nir_channel(b, s2, 1);
   nir_def *e0 = nir_fsub(b, nir_fmul(b, x2, y1), nir_fmul(b, y2, x1));
   nir_def *e1 = nir_fsub(b, nir_fmul(b, x0, y2), nir_fmul(b, y0, x2));
   nir_def *e2 = nir_fsub(b, nir_fmul(b, x1, y0), nir_fmul(b, y1, x0));

   nir_def *emin = nir_fmin(b, e0, nir_fmin(b, e1, e2));
   nir_def *emax = nir_fmax(b, e0, nir_fmax(b, e1, e2));
   /* uge 0 / ule 0: NaN does not reject. */
   nir_def *inside = nir_ior(b, nir_inot(b, nir_flt_imm(b, emin, 0.0f)),
                             nir_inot(b, nir_fgt_imm(b, emax, 0.0f)));
   nir_def *on_edge = nir_feq_imm(
      b, nir_fmin(b, nir_fabs(b, e0), nir_fmin(b, nir_fabs(b, e1), nir_fabs(b, e2))),
      0.0f);
   nir_def *c0 = rt_apple_cmp_products(b, x2, y1, y2, x1);
   nir_def *c1 = rt_apple_cmp_products(b, x0, y2, y0, x2);
   nir_def *c2 = rt_apple_cmp_products(b, x1, y0, y1, x0);
   nir_def *any = nir_ior(b, c0, nir_ior(b, c1, c2));
   nir_def *mixed = nir_ieq_imm(b, any, 3);
   inside = nir_bcsel(b, on_edge, nir_inot(b, mixed), inside);

   nir_def *det = nir_fadd(b, nir_fadd(b, e1, e0), e2);
   nir_def *num = nir_fadd(b,
                           nir_fadd(b, nir_fmul(b, e1, nir_channel(b, s1, 2)),
                                    nir_fmul(b, e0, nir_channel(b, s0, 2))),
                           nir_fmul(b, e2, nir_channel(b, s2, 2)));
   nir_def *t = nir_fdiv(b, num, det);
   nir_def *in_range = nir_iand(b, nir_flt(b, tmin, t), nir_flt(b, t, tmax));
   nir_def *geom = nir_iand(b, nir_iand(b, inside, nir_fneu_imm(b, det, 0.0f)),
                            in_range);

   nir_def *facing = nir_bcsel(b, nir_flt_imm(b, det, 0.0f), nir_imm_int(b, 1),
                               nir_imm_int(b, 2));
   facing = nir_iand(b, facing,
                     nir_inot(b, nir_iand_imm(b, nir_ushr_imm(b, ctrl, 8), 3)));
   nir_def *swap = nir_test_mask(b, ctrl, HK_M5_RT_APPLE_CTRL_WINDING);
   nir_def *front = nir_bcsel(b, swap, nir_ieq_imm(b, facing, 1),
                              nir_ieq_imm(b, facing, 2));

   return (struct rt_apple_tri){
      .hit = nir_iand(b, geom, nir_ine_imm(b, facing, 0)),
      .t = t,
      .front = front,
      .b1 = nir_fdiv(b, e1, det),
      .b2 = nir_fdiv(b, e2, det),
   };
}

/* Opacity of a triangle hit (agx.triangle_test): the leaf's opaque marker
 * unless control bits 0..1 force opaque (1) or non-opaque (2), then the ray's
 * opacity cull from flags bits 17..18 unless flags bit 30 is set. Returns
 * whether the hit survives as an opaque hit. */
static nir_def *
rt_apple_opaque_kept(nir_builder *b, nir_def *ctrl, nir_def *flags,
                     nir_def *marker)
{
   nir_def *mode = nir_iand_imm(b, ctrl, 3);
   nir_def *opaque = nir_bcsel(b, marker, nir_ine_imm(b, mode, 2),
                               nir_ieq_imm(b, mode, 1));
   nir_def *cull = nir_iand_imm(
      b, nir_ushr_imm(b, flags, HK_M5_RT_APPLE_FLAG_OPACITY_CULL_SH), 3);
   nir_def *culled = nir_iand(
      b, nir_inot(b, nir_test_mask(b, flags, HK_M5_RT_APPLE_FLAG_NO_OPACITY_CULL)),
      nir_bcsel(b, opaque, nir_ieq_imm(b, cull, 1), nir_ieq_imm(b, cull, 2)));
   /* A non-opaque hit would go to an intersection function: these kernels
    * have none (import admits no function table), and Apple's kernel then
    * forces opacity (agx.intersect.ray: opacity 1 when both tables are
    * null), so only opaque hits commit. */
   return nir_iand(b, opaque, nir_inot(b, culled));
}

/* At level one the M5 intersector has pushed a static instance. The
 * transformed ray occupies packet +36..59, with its control and kz at +60.
 * RIA3 moves segments 6, 7 and 8 to parallel arrays of 8-byte records.
 * Use the resident ray ID throughout, not the callback dispatch lane. */
static nir_def *
rt_apple_payload(nir_builder *b, const struct hk_m5_rt *rt, nir_def *tid)
{
   nir_def *warp = nir_imul_imm(b, nir_iand_imm(b, tid, ~31u),
                                HK_M5_RT_APPLE_DRIVER_B);
   return nir_iadd_imm(b, warp, rt->stacks_end);
}

static nir_def *
rt_apple_flags_addr(nir_builder *b, const struct hk_m5_rt *rt, nir_def *tid)
{
   return nir_iadd(b, rt_apple_payload(b, rt, tid),
                   nir_ishl_imm(b, nir_iand_imm(b, tid, 31), 3));
}

static nir_def *
rt_apple_result_addr(nir_builder *b, const struct hk_m5_rt *rt, nir_def *tid,
                     nir_def *instance)
{
   return nir_bcsel(b, instance,
                    nir_iadd_imm(b, rt_apple_flags_addr(b, rt, tid), 260),
                    nir_iadd_imm(b, rt_s3_base(b, tid), HK_M5_RT_APPLE_RESULT_B));
}

/* agx.commit_parallel.triangle copies the current instance (section 6)
 * to payload segment 20 on a winning hit. Six-byte pitch: a dword store
 * of the high half would corrupt the following ray or the level records. */
static void
rt_apple_commit_instance(nir_builder *b, const struct hk_m5_rt *rt, nir_def *tid)
{
   uint32_t levels = rt->stacks_end + rt->layout.cliques * 32 * HK_M5_RT_APPLE_DRIVER_B;
   nir_def *current = rt_scs_load(b, 2, nir_iadd_imm(b, nir_ishl_imm(b, tid, 3), levels));
   nir_def *addr = nir_iadd(b, rt_apple_payload(b, rt, tid),
                            nir_imul_imm(b, nir_iand_imm(b, tid, 31), 6));
   for (unsigned i = 0; i < 3; ++i) {
      nir_def *word = nir_channel(b, current, i / 2);
      nir_store_scs_base_agx(b, nir_u2u16(b, nir_ushr_imm(b, word, 16 * (i % 2))),
                             addr, .base = HK_M5_RT_APPLE_INSTANCE_B + 2 * i,
                             .format = PIPE_FORMAT_R16_UINT, .component = 4);
   }
}

nir_shader *
hk_m5_rt_build_apple_tri_program(const struct hk_m5_rt *rt)
{
   if (!rt)
      return NULL;
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options,
                                                  "m5_rt_apple_tri_cb");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.fp_math_ctrl |= nir_fp_exact;

   nir_def *raw_sr58 = nir_u2u32(&b, nir_load_scs_ray_index_agx(&b));
   nir_def *tid = nir_iand_imm(&b, raw_sr58, 0x0fffu);
   nir_def *slane = nir_u2u32(&b, nir_load_scs_thread_index_agx(&b));
   nir_def *s1_base =
      nir_ishl_imm(&b, nir_u2u32(&b, nir_load_scs_batch_index_agx(&b)), 9);

   nir_def *leaf_lo =
      rt_scs_load(&b, 1, nir_iadd(&b, nir_iadd_imm(&b, s1_base, 0x40),
                                  nir_ishl_imm(&b, slane, 2)));
   nir_def *s1_c4 = rt_scs_load(&b, 1, nir_iadd_imm(&b, s1_base, 0xc4));
   nir_def *leaf_va = nir_pack_64_2x32_split(&b, leaf_lo,
                                             nir_iand_imm(&b, s1_c4, 0xffffu));
   nir_def *force_suspend = nir_ine_imm(&b, nir_ushr_imm(&b, s1_c4, 16), 0);

   nir_def *pkt = rt_s3_base(&b, tid);
   nir_def *instance = nir_test_mask(&b, raw_sr58, 0x1000);
   nir_def *ray = nir_bcsel(&b, instance, nir_iadd_imm(&b, pkt, 36), pkt);
   nir_def *p0 = rt_scs_load(&b, 4, ray);
   nir_def *p1 = rt_scs_load(&b, 2, nir_iadd_imm(&b, ray, 16));
   nir_def *core = rt_scs_load(&b, 3, nir_iadd_imm(&b, pkt, HK_M5_RT_APPLE_TMAX_B));
   nir_def *alt = rt_scs_load(&b, 1, nir_iadd_imm(&b, pkt, 60));
   nir_def *params = rt_scs_load(&b, 2, nir_bcsel(
      &b, instance, rt_apple_flags_addr(&b, rt, tid),
      nir_iadd_imm(&b, pkt, HK_M5_RT_APPLE_FLAGS_B)));
   nir_def *result = rt_apple_result_addr(&b, rt, tid, instance);
   nir_def *result_w = rt_scs_load(&b, 1, result);
   nir_def *org = nir_vec3(&b, nir_channel(&b, p0, 0), nir_channel(&b, p0, 2),
                           nir_channel(&b, p1, 0));
   nir_def *dir = nir_vec3(&b, nir_channel(&b, p0, 1), nir_channel(&b, p0, 3),
                           nir_channel(&b, p1, 1));
   nir_def *tmax = nir_channel(&b, core, 0);
   nir_def *ctrl = nir_bcsel(&b, instance, alt, nir_channel(&b, core, 1));
   nir_def *setup = nir_bcsel(&b, instance, alt, nir_channel(&b, core, 2));
   nir_def *flags = nir_channel(&b, params, 0);
   nir_def *tmin = nir_channel(&b, params, 1);
   nir_def *first_hit = nir_test_mask(&b, ctrl, HK_M5_RT_CTRL_FIRST_HIT);

   nir_variable *hit_v = nir_local_variable_create(b.impl, glsl_bool_type(), "hit");
   nir_variable *t_v = nir_local_variable_create(b.impl, glsl_float_type(), "t");
   nir_variable *u_v = nir_local_variable_create(b.impl, glsl_float_type(), "u");
   nir_variable *v_v = nir_local_variable_create(b.impl, glsl_float_type(), "v");
   nir_variable *prim_v = nir_local_variable_create(b.impl, glsl_uint_type(), "prim");
   nir_variable *front_v = nir_local_variable_create(b.impl, glsl_bool_type(), "front");
   nir_variable *geom_v = nir_local_variable_create(b.impl, glsl_uint_type(), "geom");
   nir_store_var(&b, hit_v, nir_imm_false(&b), 1);
   nir_store_var(&b, t_v, tmax, 1);
   nir_store_var(&b, u_v, nir_imm_float(&b, 0.0f), 1);
   nir_store_var(&b, v_v, nir_imm_float(&b, 0.0f), 1);
   nir_store_var(&b, prim_v, nir_imm_int(&b, 0), 1);
   nir_store_var(&b, front_v, nir_imm_false(&b), 1);
   nir_store_var(&b, geom_v, nir_imm_int(&b, 0), 1);

   nir_push_if(&b, nir_ine_imm(&b, leaf_va, 0));
   {
      nir_def *d[16];
      for (unsigned q = 0; q < 4; ++q) {
         nir_def *v = nir_load_global(&b, 4, 32, nir_iadd_imm(&b, leaf_va, 16 * q),
                                      .align_mul = 16, .access = ACCESS_NON_WRITEABLE);
         for (unsigned c = 0; c < 4; ++c)
            d[4 * q + c] = nir_channel(&b, v, c);
      }

      nir_def *kx = nir_iand_imm(&b, nir_ushr_imm(&b, ctrl, HK_M5_RT_CTRL_KX_SHIFT), 3);
      nir_def *ky = nir_iand_imm(&b, nir_ushr_imm(&b, ctrl, HK_M5_RT_CTRL_KY_SHIFT), 3);
      nir_def *kz = nir_iand_imm(&b, nir_ushr_imm(&b, setup, HK_M5_RT_SETUP_KZ_SHIFT), 3);
      nir_def *dkz = rt_apple_axis(&b, dir, kz);
      nir_def *sx = nir_fdiv(&b, nir_fneg(&b, rt_apple_axis(&b, dir, kx)), dkz);
      nir_def *sy = nir_fdiv(&b, nir_fneg(&b, rt_apple_axis(&b, dir, ky)), dkz);
      nir_def *sz = nir_frcp(&b, dkz);

      nir_def *v0 = nir_vec3(&b, d[1], d[5], d[9]);
      nir_def *v1 = nir_vec3(&b, d[2], d[6], d[10]);
      nir_def *v2 = nir_vec3(&b, d[3], d[7], d[11]);
      nir_def *v3 = nir_vec3(&b, d[4], d[8], d[12]);
      nir_def *sv0 = rt_apple_shear(&b, v0, org, kx, ky, kz, sx, sy, sz);
      nir_def *sv1 = rt_apple_shear(&b, v1, org, kx, ky, kz, sx, sy, sz);
      nir_def *sv2 = rt_apple_shear(&b, v2, org, kx, ky, kz, sx, sy, sz);
      nir_def *sv3 = rt_apple_shear(&b, v3, org, kx, ky, kz, sx, sy, sz);

      nir_def *kept = rt_apple_opaque_kept(
         &b, ctrl, flags, nir_test_mask(&b, d[0], M5_TRI_MARKER_OPAQUE));
      nir_def *geom = nir_iand_imm(&b, d[13], M5_TRI_GEOMETRY_MASK);
      nir_def *word_a = d[14], *word_b = d[15];

      for (unsigned tri_i = 0; tri_i < 2; ++tri_i) {
         if (tri_i == 1) {
            nir_def *skip_b = nir_iand(&b, first_hit, nir_load_var(&b, hit_v));
            nir_push_if(&b, nir_iand(&b, nir_ine(&b, word_a, word_b),
                                     nir_inot(&b, skip_b)));
         }
         nir_def *word = tri_i == 0 ? word_a : word_b;
         struct rt_apple_tri r = rt_apple_test_tri(
            &b, tri_i == 0 ? sv0 : sv2, sv1, tri_i == 0 ? sv2 : sv3, tmin,
            nir_load_var(&b, t_v), ctrl);
         nir_push_if(&b, nir_iand(&b, r.hit, kept));
         {
            nir_def *bary = rt_rotate_bary(
               &b, nir_ushr_imm(&b, word, M5_PRIM_ROTATION_SHIFT), r.b1, r.b2);
            nir_store_var(&b, hit_v, nir_imm_true(&b), 1);
            nir_store_var(&b, t_v, r.t, 1);
            nir_store_var(&b, u_v, nir_channel(&b, bary, 0), 1);
            nir_store_var(&b, v_v, nir_channel(&b, bary, 1), 1);
            nir_store_var(&b, prim_v, nir_iand_imm(&b, word, M5_PRIM_INDEX_MASK), 1);
            nir_store_var(&b, front_v, r.front, 1);
            nir_store_var(&b, geom_v, geom, 1);
         }
         nir_pop_if(&b, NULL);
         if (tri_i == 1)
            nir_pop_if(&b, NULL);
      }
   }
   nir_pop_if(&b, NULL);

   /* agx_commit: action 0 (continue, reload the maximum) or 2 (first hit)
    * after a commit, 1 without one; a hardware suspend request turns 0 and
    * 1 into 3 and sets the result word's bit 30, which an early
    * termination clears. */
   nir_def *hit = nir_load_var(&b, hit_v);
   nir_def *early = nir_iand(&b, hit, first_hit);
   nir_def *susp = nir_iand(&b, nir_inot(&b, early), force_suspend);
   nir_def *susp_bit = nir_bcsel(&b, susp, nir_imm_int(&b, HK_M5_RT_APPLE_SUSPENDED),
                                 nir_imm_int(&b, 0));
   nir_push_if(&b, hit);
   {
      rt_scs_store(&b, nir_load_var(&b, t_v),
                   nir_iadd_imm(&b, pkt, HK_M5_RT_APPLE_TMAX_B));
      rt_scs_store(&b, nir_ior_imm(&b, nir_load_var(&b, prim_v),
                                   HK_M5_RT_APPLE_TRIANGLE),
                   nir_iadd_imm(&b, result, -4));
      nir_def *w1 = nir_ior(&b, nir_load_var(&b, geom_v), susp_bit);
      w1 = nir_bcsel(&b, nir_load_var(&b, front_v),
                     nir_ior_imm(&b, w1, HK_M5_RT_APPLE_FRONT), w1);
      rt_scs_store(&b, w1, result);
      nir_push_if(&b, nir_test_mask(&b, flags, HK_M5_RT_APPLE_FLAG_BARY));
      {
         nir_def *bary = nir_bcsel(&b, instance, nir_iadd_imm(&b, result, 252),
                                   nir_iadd_imm(&b, pkt, HK_M5_RT_APPLE_BARY_B));
         rt_scs_store(&b, nir_vec2(&b, nir_load_var(&b, u_v), nir_load_var(&b, v_v)), bary);
      }
      nir_pop_if(&b, NULL);
      nir_push_if(&b, instance);
      rt_apple_commit_instance(&b, rt, tid);
      nir_pop_if(&b, NULL);
   }
   nir_push_else(&b, NULL);
   {
      rt_scs_store(&b,
                   nir_ior(&b, nir_iand_imm(&b, result_w, ~HK_M5_RT_APPLE_SUSPENDED),
                           susp_bit),
                   result);
   }
   nir_pop_if(&b, NULL);

   rt_emit_return_token(&b, s1_base, slane, raw_sr58, nir_imm_true(&b), early,
                        susp, hit);
   return b.shader;
}

/* The other table slots for Apple-compiled kernels: no hit; a hardware
 * suspend request sets the result word's bit 30 (agx_commit). */
nir_shader *
hk_m5_rt_build_apple_nop_program(const struct hk_m5_rt *rt)
{
   if (!rt)
      return NULL;
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options,
                                                  "m5_rt_apple_nop_cb");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *batch = nir_u2u32(&b, nir_load_scs_batch_index_agx(&b));
   nir_def *raw_sr58 = nir_u2u32(&b, nir_load_scs_ray_index_agx(&b));
   nir_def *tid = nir_iand_imm(&b, raw_sr58, 0x0fffu);
   nir_def *slane = nir_u2u32(&b, nir_load_scs_thread_index_agx(&b));
   nir_def *s1_base = nir_ishl_imm(&b, batch, 9);

   nir_def *is_leader = rt_load_is_leader(&b, s1_base, slane);
   nir_def *meta_c4 = rt_scs_load(&b, 1, nir_iadd_imm(&b, s1_base, 0xc4));
   nir_def *force_suspend = nir_ine_imm(&b, nir_ushr_imm(&b, meta_c4, 16), 0);

   nir_push_if(&b, is_leader);
   {
      nir_def *at = rt_apple_result_addr(&b, rt, tid, nir_test_mask(&b, raw_sr58, 0x1000));
      nir_def *w = rt_scs_load(&b, 1, at);
      rt_scs_store(&b,
                   nir_bcsel(&b, force_suspend,
                             nir_ior_imm(&b, w, HK_M5_RT_APPLE_SUSPENDED),
                             nir_iand_imm(&b, w, ~HK_M5_RT_APPLE_SUSPENDED)),
                   at);
   }
   nir_pop_if(&b, NULL);

   rt_emit_return_token(&b, s1_base, slane, raw_sr58, is_leader,
                        nir_imm_false(&b), force_suspend, nir_imm_false(&b));
   return b.shader;
}

#define HK_M5_RT_VA_LIMIT (UINT64_C(1) << 48)

static bool
hk_m5_rt_va_span_ok(uint64_t addr, uint64_t len, uint64_t align)
{
   return addr != 0 && len != 0 &&
          (align <= 1u || (addr & (align - 1u)) == 0) &&
          len <= HK_M5_RT_VA_LIMIT &&
          addr <= HK_M5_RT_VA_LIMIT - len;
}

static bool
hk_m5_rt_bo_va_ok(const struct agx_bo *bo, uint64_t required, uint64_t align)
{
   return bo && bo->va && bo->size >= required &&
          bo->va->size_B >= required &&
          hk_m5_rt_va_span_ok(bo->va->addr, required, align);
}

static bool
hk_m5_rt_code_reserve(const struct hk_m5_rt *rt, uint32_t size,
                      uint32_t *at_out, uint8_t **map_out, uint64_t *va_out)
{
   if (!rt || !rt->code || !rt->code->va || size == 0)
      return false;

   const uint64_t code_limit =
      MIN3((uint64_t)HK_M5_RT_CODE_B, (uint64_t)rt->code->size,
           rt->code->va->size_B);
   if (rt->code_used > code_limit ||
       rt->code_used > UINT32_MAX - (HK_M5_RT_CODE_ALIGN - 1u))
      return false;

   const uint32_t at = ALIGN_POT(rt->code_used, HK_M5_RT_CODE_ALIGN);
   if (at > code_limit || size > code_limit - at)
      return false;
   if (!hk_m5_rt_va_span_ok(rt->code->va->addr, (uint64_t)at + size,
                            HK_M5_RT_CODE_ALIGN))
      return false;

   uint8_t *map = agx_bo_map(rt->code);
   if (!map)
      return false;

   *at_out = at;
   *map_out = map;
   *va_out = rt->code->va->addr + at;
   return true;
}

bool
hk_m5_rt_upload_program(struct hk_device *dev, nir_shader *nir,
                        struct hk_m5_rt_program *out)
{
   if (!dev || !nir || !out)
      return false;

   struct hk_m5_rt *rt = &dev->m5_rt;
   if (!rt->code || !rt->code->va || !agx_bo_map(rt->code))
      return false;

   struct agx_shader_key key = {
      .dev = agx_gather_device_key(&dev->dev),
      .no_preamble = true,
   };
   struct agx_shader_part part = {0};
   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   NIR_PASS(_, nir, nir_opt_dce);
   agx_preprocess_nir(nir);
   if (!agx_compile_shader_nir(nir, &key, &part)) {
      mesa_loge("M5 RT intersection program compile failed (%s)",
                nir->info.name ? nir->info.name : "?");
      return false;
   }

   if (part.info.rodata.size_16) {
      mesa_loge("M5 RT intersection program has unexpected rodata (%s: %u halfs)",
                nir->info.name ? nir->info.name : "?",
                part.info.rodata.size_16);
      free(part.binary);
      return false;
   }

   const uint32_t size = part.info.main_size;
   const uint32_t main_off = part.info.main_offset;
   uint32_t at = 0;
   uint8_t *code_map = NULL;
   uint64_t code_va = 0;
   bool ok = part.binary && size && part.info.nr_gprs &&
             part.info.nr_gprs <= 256u &&
             main_off <= part.info.binary_size &&
             size <= part.info.binary_size - main_off &&
             hk_m5_rt_code_reserve(rt, size, &at, &code_map, &code_va);
   if (ok) {
      memcpy(code_map + at, (const uint8_t *)part.binary + main_off, size);
      rt->code_used = at + size;
      *out = (struct hk_m5_rt_program){
         .va = code_va,
         .size = size,
         .nr_gprs = part.info.nr_gprs,
         .staging_known = part.info.agx3_staging_known,
         .staging_halfs = part.info.agx3_staging_halfs,
      };
   }
   free(part.binary);
   return ok;
}

uint64_t
hk_m5_rt_upload_entry(struct hk_device *dev, const struct hk_m5_rt_program *body)
{
   if (!dev || !body || !body->size || !body->nr_gprs ||
       body->nr_gprs > 256u ||
       !hk_m5_rt_va_span_ok(body->va, body->size, 1u))
      return 0;

   struct hk_m5_rt *rt = &dev->m5_rt;
   uint32_t at = 0;
   uint8_t *code_map = NULL;
   uint64_t program_va = 0;
   if (!hk_m5_rt_code_reserve(rt, 1u, &at, &code_map, &program_va))
      return 0;

   const struct agx3_g17p_graphics_program_desc desc = {
      .program_va = program_va,
      .shader_va = body->va,
      .shader_binary_size = body->size,
      .nr_gprs = body->nr_gprs,
      .compiler_d_valid = body->staging_known,
      .compiler_d = body->staging_halfs * 2,
      .usc_clusters = dev->dev.params.num_clusters_total,
   };
   struct agx3_g17p_graphics_program program;
   if (!agx3_g17g_compute_program_generate(dev->dev.chip, &desc, &program) ||
       !program.length ||
       !hk_m5_rt_code_reserve(rt, program.length, &at, &code_map, &program_va))
      return 0;
   memcpy(code_map + at, program.bytes, program.length);
   rt->code_used = at + program.length;
   return program_va;
}

static bool
hk_m5_rt_init_table(struct hk_device *dev)
{
   struct hk_m5_rt *rt = &dev->m5_rt;
   struct hk_m5_rt_program tri_body, aabb_body, nop_body;

   nir_shader *tri_nir = hk_m5_rt_build_tri_program(rt);
   bool ok = hk_m5_rt_upload_program(dev, tri_nir, &tri_body);
   ralloc_free(tri_nir);
   if (!ok)
      return false;

   nir_shader *aabb_nir = hk_m5_rt_build_aabb_program(rt);
   ok = hk_m5_rt_upload_program(dev, aabb_nir, &aabb_body);
   ralloc_free(aabb_nir);
   if (!ok)
      return false;

   nir_shader *nop_nir = hk_m5_rt_build_nop_program(rt);
   ok = hk_m5_rt_upload_program(dev, nop_nir, &nop_body);
   ralloc_free(nop_nir);
   if (!ok)
      return false;

   const uint64_t tri_entry = hk_m5_rt_upload_entry(dev, &tri_body);
   const uint64_t aabb_entry = hk_m5_rt_upload_entry(dev, &aabb_body);
   const uint64_t nop_entry = hk_m5_rt_upload_entry(dev, &nop_body);
   if (!tri_entry || !aabb_entry || !nop_entry)
      return false;

   uint64_t *table = (uint64_t *)((uint8_t *)agx_bo_map(rt->pool) +
                                  HK_M5_RT_FIRST_BLOCK * HK_M5_RT_BLOCK_B);
   const unsigned slots = rt->table_blocks * (HK_M5_RT_BLOCK_B / HK_M5_RT_ENTRY_B);
   for (unsigned s = 0; s < slots; ++s) {
      if (s >= HK_M5_RT_TRI_SLOT_BASE &&
          s < HK_M5_RT_TRI_SLOT_BASE + HK_M5_RT_TRI_SLOT_COUNT) {
         table[2 * s] = tri_entry;
         table[2 * s + 1] = HK_M5_RT_TRI_CTRL;
      } else if (s >= HK_M5_RT_AABB_SLOT_BASE &&
                 s < HK_M5_RT_AABB_SLOT_BASE + HK_M5_RT_AABB_SLOT_COUNT) {
         table[2 * s] = aabb_entry;
         table[2 * s + 1] = HK_M5_RT_AABB_CTRL;
      } else if (s >= HK_M5_RT_NONLEAF_SLOT_BASE &&
                 s < HK_M5_RT_NONLEAF_SLOT_BASE + HK_M5_RT_NONLEAF_SLOT_COUNT) {
         table[2 * s] = nop_entry;
         table[2 * s + 1] = HK_M5_RT_NONLEAF_CTRL;
      } else if (s >= HK_M5_RT_SERIAL_SLOT_BASE &&
                 s < HK_M5_RT_SERIAL_SLOT_BASE + HK_M5_RT_SERIAL_SLOT_COUNT) {
         table[2 * s] = nop_entry;
         table[2 * s + 1] = HK_M5_RT_SERIAL_CTRL;
      } else {
         table[2 * s] = nop_entry;
         table[2 * s + 1] = HK_M5_RT_NOP_CTRL;
      }
   }

   rt->default_program = nop_entry;
   rt->default_control = HK_M5_RT_DEFAULT_CTRL;
   return true;
}

/* The table of Apple-compiled kernels: the same slots and controls, with
 * hk_m5_rt_build_apple_tri_program() for triangle leaves and
 * hk_m5_rt_build_apple_nop_program() everywhere else. Without it the device
 * runs no Apple-compiled ray query (hk_isim_compute.h refuses them). */
static bool
hk_m5_rt_init_apple_table(struct hk_device *dev)
{
   struct hk_m5_rt *rt = &dev->m5_rt;
   struct hk_m5_rt_program tri_body, nop_body;

   nir_shader *nir = hk_m5_rt_build_apple_tri_program(rt);
   bool ok = hk_m5_rt_upload_program(dev, nir, &tri_body);
   ralloc_free(nir);
   if (!ok)
      return false;
   nir = hk_m5_rt_build_apple_nop_program(rt);
   ok = hk_m5_rt_upload_program(dev, nir, &nop_body);
   ralloc_free(nir);
   if (!ok)
      return false;

   const uint64_t tri_entry = hk_m5_rt_upload_entry(dev, &tri_body);
   const uint64_t nop_entry = hk_m5_rt_upload_entry(dev, &nop_body);
   if (!tri_entry || !nop_entry)
      return false;

   rt->apple_pool = agx_bo_create(&dev->dev, rt->pool_B, rt->pool_B,
                                  AGX_BO_WRITEBACK, "M5 Apple intersection table");
   if (!hk_m5_rt_bo_va_ok(rt->apple_pool, rt->pool_B, HK_M5_RT_POOL_B) ||
       !agx_bo_map(rt->apple_pool)) {
      agx_bo_unreference(&dev->dev, rt->apple_pool);
      rt->apple_pool = NULL;
      return false;
   }
   memset(agx_bo_map(rt->apple_pool), 0, rt->pool_B);
   const uint64_t *table = (const uint64_t *)((uint8_t *)agx_bo_map(rt->pool) +
                                              HK_M5_RT_FIRST_BLOCK * HK_M5_RT_BLOCK_B);
   uint64_t *apple = (uint64_t *)((uint8_t *)agx_bo_map(rt->apple_pool) +
                                  HK_M5_RT_FIRST_BLOCK * HK_M5_RT_BLOCK_B);
   const unsigned slots = rt->table_blocks * (HK_M5_RT_BLOCK_B / HK_M5_RT_ENTRY_B);
   for (unsigned s = 0; s < slots; ++s) {
      const bool tri = s >= HK_M5_RT_TRI_SLOT_BASE &&
                       s < HK_M5_RT_TRI_SLOT_BASE + HK_M5_RT_TRI_SLOT_COUNT;
      apple[2 * s] = tri ? tri_entry : nop_entry;
      apple[2 * s + 1] = table[2 * s + 1];
   }
   rt->apple_default_program = nop_entry;
   return true;
}

VkResult
hk_m5_rt_init(struct hk_device *dev)
{
   if (!dev)
      return VK_ERROR_INITIALIZATION_FAILED;

   struct hk_m5_rt *rt = &dev->m5_rt;
   memset(rt, 0, sizeof(*rt));
   if (!hk_m5_rt_supported(&dev->dev))
      return VK_SUCCESS;

   /* Ray tracing pipelines on M5 require the native intersector; silently
    * leaving rt->enabled false would fall back to legacy BVH traversal
    * against M5-format structures. */
   const VkResult fail_result = dev->vk.enabled_features.rayTracingPipeline
                                   ? VK_ERROR_OUT_OF_DEVICE_MEMORY
                                   : VK_SUCCESS;

   /* Allow A/B tuning of per-USC SCS cliques (HK_M5_RT_CLIQUES, 1..128; e.g.
    * 16/24/28/32 on 40-core M5 Max to stay inside SLC) and Stage-B non-opaque
    * suspend threshold (HK_M5_RT_SUSPEND_THRESH, 0..12, sizing s10 to 128/256/
    * 512 B per ray so thresh + MAX_WAVE_HITS <= max_cands). */
   const int64_t cliques_opt =
      debug_get_num_option("HK_M5_RT_CLIQUES", HK_M5_RT_SHIPPED_CLIQUES);
   const uint32_t cliques = (uint32_t)CLAMP(cliques_opt, 1, 128);
   const int64_t thresh_opt =
      debug_get_num_option("HK_M5_RT_SUSPEND_THRESH", HK_M5_RT_S10_SUSPEND_THRESH);
   hk_m5_rt_s10_config_for_thresh((uint32_t)CLAMP(thresh_opt, 0, 12),
                                  &rt->s10_stride_shift, &rt->s10_max_cands,
                                  &rt->s10_suspend_thresh);

   rt->layout = (struct hk_m5_rt_layout){
      .cliques = cliques,
      .depth = 232,
      .levels = 1,
      .user_B = 0,
      .driver_B = 1u << rt->s10_stride_shift,
   };
   rt->scs_layout = hk_m5_rt_pack_layout(&rt->layout);
   uint32_t total_B;
   if (!hk_m5_rt_layout_ends(rt->scs_layout, &rt->stacks_end, &rt->driver_end,
                             &total_B)) {
      hk_m5_rt_finish(dev);
      return fail_result;
   }
   /* The auxiliary allocation is a per-USC page count on top of the
    * layout's pages; the kernel allots at least 8. Take the fixed state
    * (sections 1 and 2) and the level records (section 6). */
   const uint32_t level_B =
      rt->layout.cliques * 256 * (rt->layout.levels + (rt->layout.levels > 1));
   rt->user_start = rt->driver_end + level_B;
   rt->auxiliary_pages =
      DIV_ROUND_UP(HK_M5_RT_SCS_STATE_B + level_B, HK_M5_RT_SCS_PAGE_B);

   rt->pool_B = HK_M5_RT_POOL_B;
   rt->pool = agx_bo_create(&dev->dev, rt->pool_B, rt->pool_B,
                            AGX_BO_WRITEBACK, "M5 intersection table");
   enum agx_bo_flags code_flags = AGX_BO_EXEC | AGX_BO_LOW_VA;
   rt->code = agx_bo_create(&dev->dev, HK_M5_RT_CODE_B, HK_M5_RT_CODE_ALIGN,
                            code_flags, "M5 intersection programs");
   rt->as_table_uniform =
      agx_bo_create(&dev->dev, 4096, 4096, AGX_BO_WRITEBACK,
                    "M5 RT AS table uniform");
   if (!hk_m5_rt_bo_va_ok(rt->pool, rt->pool_B, HK_M5_RT_POOL_B) ||
       !hk_m5_rt_bo_va_ok(rt->code, HK_M5_RT_CODE_B, HK_M5_RT_CODE_ALIGN) ||
       !hk_m5_rt_bo_va_ok(rt->as_table_uniform, 4096u, 4096u) ||
       !agx_bo_map(rt->pool) || !agx_bo_map(rt->code) ||
       !agx_bo_map(rt->as_table_uniform)) {
      hk_m5_rt_finish(dev);
      return fail_result;
   }
   memset(agx_bo_map(rt->pool), 0, rt->pool_B);
   memset(agx_bo_map(rt->code), 0, HK_M5_RT_CODE_B);
   memset(agx_bo_map(rt->as_table_uniform), 0, 4096);
   uint64_t *u = (uint64_t *)agx_bo_map(rt->as_table_uniform);
   u[0] = rt->as_table_uniform->va->addr + 64u;
   u[1] = rt->as_table_uniform->va->addr + 128u + 48u;
   if (dev->m5_as_table_va)
      u[2] = dev->m5_as_table_va->addr;
   rt->table_blocks = HK_M5_RT_BLOCKS;
   if (!hk_m5_rt_init_table(dev)) {
      hk_m5_rt_finish(dev);
      return fail_result;
   }
   if (!hk_m5_rt_init_apple_table(dev))
      mesa_logw("M5 RT: no intersection table for Apple-compiled kernels");
   rt->enabled = true;
   return VK_SUCCESS;
}

void
hk_m5_rt_finish(struct hk_device *dev)
{
   if (!dev)
      return;

   struct hk_m5_rt *rt = &dev->m5_rt;
   agx_bo_unreference(&dev->dev, rt->pool);
   agx_bo_unreference(&dev->dev, rt->apple_pool);
   agx_bo_unreference(&dev->dev, rt->code);
   agx_bo_unreference(&dev->dev, rt->as_table_uniform);
   memset(rt, 0, sizeof(*rt));
}

void
hk_m5_rt_fill_compute(const struct hk_device *dev,
                      struct drm_asahi_cmd_compute_with_prior *cmd, bool apple)
{
   if (!dev || !cmd)
      return;

   const struct hk_m5_rt *rt = &dev->m5_rt;
   const struct agx_bo *pool = apple ? rt->apple_pool : rt->pool;
   assert(!apple || rt->apple_pool);
   if (!rt->enabled || !pool || !pool->va)
      return;

   cmd->scs_layout = apple ? hk_m5_rt_apple_layout(rt) : rt->scs_layout;
   cmd->cdm_auxiliary_allocation = rt->auxiliary_pages;
   cmd->intersection_pool = pool->va->addr;
   cmd->intersection_pool_bytes = rt->pool_B;
   cmd->intersection_first = HK_M5_RT_FIRST_BLOCK;
   cmd->intersection_count = rt->table_blocks;
   cmd->intersection_default_program =
      apple ? rt->apple_default_program : rt->default_program;
   cmd->intersection_default_control = rt->default_control;
}
