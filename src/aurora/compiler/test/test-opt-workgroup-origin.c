/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * agx_nir_opt_workgroup_origin: fold global_invocation_id - local_invocation_id
 * (and additive / constant-shifted combinations) into workgroup-uniform
 * workgroup_id * workgroup_size while preserving exact modular arithmetic and
 * Borealis workgroup reshaping safety.
 */
#include "agx_compile.h"
#include "agx_nir.h"
#include "compiler/glsl_types.h"
#include "compiler/nir/nir_builder.h"
#include <stdio.h>
#include <stdlib.h>

static unsigned failures;

#define CHECK(cond)                                                          \
   do {                                                                      \
      if (!(cond)) {                                                         \
         fprintf(stderr, "%s:%d: CHECK(%s) failed\n", __FILE__, __LINE__,   \
                 #cond);                                                     \
         failures++;                                                         \
      }                                                                      \
   } while (0)

static unsigned
count_intrinsic(nir_shader *s, nir_intrinsic_op op)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic == op)
               n++;
         }
      }
   }
   return n;
}

static unsigned
count_alu_op(nir_shader *s, nir_op op)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_alu &&
                nir_instr_as_alu(instr)->op == op)
               n++;
         }
      }
   }
   return n;
}

static nir_intrinsic_instr *
find_store_global_by_addr(nir_shader *s, uint64_t addr)
{
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_store_global &&
                nir_src_is_const(intr->src[1]) &&
                nir_src_as_uint(intr->src[1]) == addr)
               return intr;
         }
      }
   }
   return NULL;
}

static nir_def *
load_sysval_vec3_bits(nir_builder *b, nir_intrinsic_op op, unsigned bit_size)
{
   nir_intrinsic_instr *intr = nir_intrinsic_instr_create(b->shader, op);
   nir_def_init(&intr->instr, &intr->def, 3, bit_size);
   nir_builder_instr_insert(b, &intr->instr);
   return &intr->def;
}

static void
test_direct_vector_and_pot_nonpot_unit(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options,
                                                  "direct_vec3");
   b.shader->info.workgroup_size[0] = 16;
   b.shader->info.workgroup_size[1] = 12;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *lid = nir_load_local_invocation_id(&b);
   nir_def *diff = nir_isub(&b, gid, lid);
   nir_store_global(&b, diff, nir_imm_int64(&b, 0x1000), .write_mask = 7,
                    .align_mul = 4);
   nir_validate_shader(b.shader, "before");

   CHECK(agx_nir_opt_workgroup_origin(b.shader));
   nir_opt_copy_prop(b.shader);
   nir_opt_dce(b.shader);
   nir_divergence_analysis(b.shader);
   nir_validate_shader(b.shader, "after");

   CHECK(count_intrinsic(b.shader, nir_intrinsic_load_workgroup_id) == 1);
   CHECK(count_intrinsic(b.shader, nir_intrinsic_load_global_invocation_id) == 0);
   CHECK(count_intrinsic(b.shader, nir_intrinsic_load_local_invocation_id) == 0);
   CHECK(count_alu_op(b.shader, nir_op_ishl) == 1);
   CHECK(count_alu_op(b.shader, nir_op_imul) == 1);
   CHECK(count_alu_op(b.shader, nir_op_isub) == 0);

   nir_intrinsic_instr *st = find_store_global_by_addr(b.shader, 0x1000);
   CHECK(st != NULL);
   if (st)
      CHECK(!nir_src_is_divergent(&st->src[0]));

   CHECK(!agx_nir_opt_workgroup_origin(b.shader));
   ralloc_free(b.shader);
}

static void
test_borealis_base_workgroup_multi_use_chain(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options,
                                                  "base_wg_multi_use");
   b.shader->info.workgroup_size[0] = 16;
   b.shader->info.workgroup_size[1] = 8;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *lid = nir_load_local_invocation_id(&b);
   nir_def *base_wg = nir_load_base_workgroup_id(&b, 32);
   nir_def *wg_sz = nir_imm_ivec3(&b, 16, 8, 1);
   /* Borealis has_base_workgroup_id shape, multi-use across tile & thread. */
   nir_def *full_gid = nir_iadd(&b, gid, nir_imul(&b, base_wg, wg_sz));

   /* Consumer 1: tile origin = (gid + base_wg * wg_sz) - lid -> uniform! */
   nir_def *tile_x =
      nir_isub(&b, nir_channel(&b, full_gid, 0), nir_channel(&b, lid, 0));
   nir_def *tile_y =
      nir_isub(&b, nir_channel(&b, full_gid, 1), nir_channel(&b, lid, 1));
   nir_def *addr_chain =
      nir_iadd_imm(&b, nir_iadd(&b, tile_x, nir_imul_imm(&b, tile_y, 1920)),
                   64);
   nir_store_global(&b, addr_chain, nir_imm_int64(&b, 0x2000), .write_mask = 1,
                    .align_mul = 4);

   /* Consumer 2: direct per-thread index keeps full_gid multi-use. */
   nir_store_global(&b, nir_channel(&b, full_gid, 0),
                    nir_imm_int64(&b, 0x3000), .write_mask = 1, .align_mul = 4);
   nir_validate_shader(b.shader, "before");

   CHECK(agx_nir_opt_workgroup_origin(b.shader));
   nir_opt_copy_prop(b.shader);
   nir_opt_cse(b.shader);
   nir_opt_dce(b.shader);
   nir_divergence_analysis(b.shader);
   nir_validate_shader(b.shader, "after");

   CHECK(count_intrinsic(b.shader, nir_intrinsic_load_workgroup_id) == 1);
   CHECK(count_intrinsic(b.shader, nir_intrinsic_load_local_invocation_id) == 0);

   nir_intrinsic_instr *st_tile = find_store_global_by_addr(b.shader, 0x2000);
   nir_intrinsic_instr *st_thread = find_store_global_by_addr(b.shader, 0x3000);
   CHECK(st_tile != NULL && st_thread != NULL);
   if (st_tile && st_thread) {
      CHECK(!nir_src_is_divergent(&st_tile->src[0]));
      CHECK(nir_src_is_divergent(&st_thread->src[0]));
   }
   ralloc_free(b.shader);
}

static void
test_additive_variants_and_shifted(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options,
                                                  "additive_variants");
   b.shader->info.workgroup_size[0] = 16;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *gid_x = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *lid_x = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *base = nir_channel(&b, nir_load_num_workgroups(&b), 0);

   /* 1. gid + (base - lid) -> origin + base */
   nir_def *v1 = nir_iadd(&b, gid_x, nir_isub(&b, base, lid_x));
   nir_store_global(&b, v1, nir_imm_int64(&b, 0x1000), .write_mask = 1,
                    .align_mul = 4);

   /* 2. lid - gid -> -origin */
   nir_def *v2 = nir_isub(&b, lid_x, gid_x);
   nir_store_global(&b, v2, nir_imm_int64(&b, 0x2000), .write_mask = 1,
                    .align_mul = 4);

   /* 3. (gid << 2) - (lid << 2) -> wg_id << 6 */
   nir_def *v3 =
      nir_isub(&b, nir_ishl_imm(&b, gid_x, 2), nir_ishl_imm(&b, lid_x, 2));
   nir_store_global(&b, v3, nir_imm_int64(&b, 0x3000), .write_mask = 1,
                    .align_mul = 4);

   /* 4. (gid + base) - (lid + 3) -> (origin + base) - 3 */
   nir_def *v4 = nir_isub(&b, nir_iadd(&b, gid_x, base),
                          nir_iadd_imm(&b, lid_x, 3));
   nir_store_global(&b, v4, nir_imm_int64(&b, 0x4000), .write_mask = 1,
                    .align_mul = 4);
   nir_validate_shader(b.shader, "before");

   CHECK(agx_nir_opt_workgroup_origin(b.shader));
   nir_opt_copy_prop(b.shader);
   nir_opt_dce(b.shader);
   nir_divergence_analysis(b.shader);
   nir_validate_shader(b.shader, "after");

   CHECK(count_intrinsic(b.shader, nir_intrinsic_load_global_invocation_id) == 0);
   CHECK(count_intrinsic(b.shader, nir_intrinsic_load_local_invocation_id) == 0);
   CHECK(count_alu_op(b.shader, nir_op_ineg) == 1);

   uint64_t addrs[] = { 0x1000, 0x2000, 0x3000, 0x4000 };
   for (unsigned i = 0; i < ARRAY_SIZE(addrs); ++i) {
      nir_intrinsic_instr *st = find_store_global_by_addr(b.shader, addrs[i]);
      CHECK(st != NULL);
      if (st)
         CHECK(!nir_src_is_divergent(&st->src[0]));
   }
   ralloc_free(b.shader);
}

static void
test_partial_vector_and_1d_local_index(void)
{
   /* Partial vector: channel 0 is gid.x - lid.x, channel 1 is gid.y - lid.x. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options,
                                                     "partial_vec");
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 8;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *gid = nir_load_global_invocation_id(&b, 32);
      nir_def *lid = nir_load_local_invocation_id(&b);
      nir_def *lhs = nir_vec2(&b, nir_channel(&b, gid, 0),
                              nir_channel(&b, gid, 1));
      nir_def *rhs = nir_vec2(&b, nir_channel(&b, lid, 0),
                              nir_channel(&b, lid, 0));
      nir_def *diff = nir_isub(&b, lhs, rhs);

      nir_store_global(&b, nir_channel(&b, diff, 0), nir_imm_int64(&b, 0x1000),
                       .write_mask = 1, .align_mul = 4);
      nir_store_global(&b, nir_channel(&b, diff, 1), nir_imm_int64(&b, 0x2000),
                       .write_mask = 1, .align_mul = 4);
      nir_validate_shader(b.shader, "before");

      CHECK(agx_nir_opt_workgroup_origin(b.shader));
      nir_opt_copy_prop(b.shader);
      nir_opt_dce(b.shader);
      nir_divergence_analysis(b.shader);
      nir_validate_shader(b.shader, "after");

      nir_intrinsic_instr *st0 = find_store_global_by_addr(b.shader, 0x1000);
      nir_intrinsic_instr *st1 = find_store_global_by_addr(b.shader, 0x2000);
      CHECK(st0 != NULL && st1 != NULL);
      if (st0 && st1) {
         CHECK(!nir_src_is_divergent(&st0->src[0]));
         CHECK(nir_src_is_divergent(&st1->src[0]));
      }
      ralloc_free(b.shader);
   }

   /* Static 1D workgroup (64, 1, 1) using load_local_invocation_index. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options,
                                                     "local_idx_1d");
      b.shader->info.workgroup_size[0] = 64;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *gid_x =
         nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *lidx = nir_load_local_invocation_index(&b);
      nir_store_global(&b, nir_isub(&b, gid_x, lidx),
                       nir_imm_int64(&b, 0x1000), .write_mask = 1,
                       .align_mul = 4);
      nir_validate_shader(b.shader, "before");

      CHECK(agx_nir_opt_workgroup_origin(b.shader));
      nir_opt_dce(b.shader);
      nir_divergence_analysis(b.shader);
      nir_validate_shader(b.shader, "after");

      CHECK(count_intrinsic(b.shader, nir_intrinsic_load_workgroup_id) == 1);
      CHECK(count_intrinsic(b.shader, nir_intrinsic_load_local_invocation_index) == 0);
      nir_intrinsic_instr *st = find_store_global_by_addr(b.shader, 0x1000);
      CHECK(st != NULL);
      if (st)
         CHECK(!nir_src_is_divergent(&st->src[0]));
      ralloc_free(b.shader);
   }
}

static void
test_narrow_8bit_wrap_and_u16_lid_widening(void)
{
   /* 8-bit: wg_size = 256 -> (wg_id * 256) mod 256 == 0, NOT ishl(u8, 8). */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options,
                                                     "u8_wrap_zero");
      b.shader->info.workgroup_size[0] = 256;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *g8 =
         nir_u2u8(&b, nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0));
      nir_def *l8 =
         nir_u2u8(&b, nir_channel(&b, nir_load_local_invocation_id(&b), 0));
      nir_store_global(&b, nir_isub(&b, g8, l8), nir_imm_int64(&b, 0x1000),
                       .write_mask = 1, .align_mul = 1);
      nir_validate_shader(b.shader, "before");

      CHECK(agx_nir_opt_workgroup_origin(b.shader));
      nir_opt_dce(b.shader);
      nir_validate_shader(b.shader, "after");

      CHECK(count_alu_op(b.shader, nir_op_ishl) == 0);
      nir_intrinsic_instr *st = find_store_global_by_addr(b.shader, 0x1000);
      CHECK(st != NULL);
      if (st) {
         CHECK(nir_src_is_const(st->src[0]));
         if (nir_src_is_const(st->src[0]))
            CHECK(nir_src_as_uint(st->src[0]) == 0);
      }
      ralloc_free(b.shader);
   }

   /* 32-bit gid - u2u32(16-bit lid) with static wg_size = 16 -> uniform. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options,
                                                     "u16_lid_widen");
      b.shader->info.workgroup_size[0] = 16;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *gid_x =
         nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *lid16 =
         load_sysval_vec3_bits(&b, nir_intrinsic_load_local_invocation_id, 16);
      nir_def *lid32 = nir_u2u32(&b, nir_channel(&b, lid16, 0));
      nir_store_global(&b, nir_isub(&b, gid_x, lid32),
                       nir_imm_int64(&b, 0x1000), .write_mask = 1,
                       .align_mul = 4);
      nir_validate_shader(b.shader, "before");

      CHECK(agx_nir_opt_workgroup_origin(b.shader));
      nir_opt_dce(b.shader);
      nir_divergence_analysis(b.shader);
      nir_validate_shader(b.shader, "after");

      CHECK(count_intrinsic(b.shader, nir_intrinsic_load_workgroup_id) == 1);
      nir_intrinsic_instr *st = find_store_global_by_addr(b.shader, 0x1000);
      CHECK(st != NULL);
      if (st)
         CHECK(!nir_src_is_divergent(&st->src[0]));
      ralloc_free(b.shader);
   }
}

static void
test_variable_workgroup_size(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options, "var_wg");
   b.shader->info.workgroup_size_variable = true;

   nir_def *gid_x = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *lid_x = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_store_global(&b, nir_isub(&b, gid_x, lid_x), nir_imm_int64(&b, 0x1000),
                    .write_mask = 1, .align_mul = 4);
   nir_validate_shader(b.shader, "before");

   CHECK(agx_nir_opt_workgroup_origin(b.shader));
   nir_opt_dce(b.shader);
   nir_divergence_analysis(b.shader);
   nir_validate_shader(b.shader, "after");

   CHECK(count_intrinsic(b.shader, nir_intrinsic_load_workgroup_id) == 1);
   CHECK(count_intrinsic(b.shader, nir_intrinsic_load_workgroup_size) == 1);
   CHECK(count_alu_op(b.shader, nir_op_imul) == 1);
   nir_intrinsic_instr *st = find_store_global_by_addr(b.shader, 0x1000);
   CHECK(st != NULL);
   if (st)
      CHECK(!nir_src_is_divergent(&st->src[0]));
   ralloc_free(b.shader);
}

static void
test_workgroup_split_interaction(void)
{
   /* API workgroup (16, 32, 1) splits along y -> hw (16, 16, 1).
    * agx_nir_lower_workgroup_split replaces lid.y with grid-derived ALU while
    * preserving lid.x, so x folds safely and y does not fold to hw wg_id.y. */
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options,
                                                  "wg_split_mix");
   b.shader->info.workgroup_size[0] = 16;
   b.shader->info.workgroup_size[1] = 32;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *lid = nir_load_local_invocation_id(&b);
   nir_store_global(&b,
                    nir_isub(&b, nir_channel(&b, gid, 0),
                             nir_channel(&b, lid, 0)),
                    nir_imm_int64(&b, 0x1000), .write_mask = 1, .align_mul = 4);
   nir_store_global(&b,
                    nir_isub(&b, nir_channel(&b, gid, 1),
                             nir_channel(&b, lid, 1)),
                    nir_imm_int64(&b, 0x2000), .write_mask = 1, .align_mul = 4);

   uint16_t hw[3] = { 0 };
   CHECK(agx_workgroup_split_size(b.shader, hw));
   CHECK(hw[0] == 16 && hw[1] == 16 && hw[2] == 1);
   CHECK(agx_nir_lower_workgroup_split(b.shader, hw));
   nir_opt_copy_prop(b.shader);
   nir_opt_dce(b.shader);

   CHECK(agx_nir_opt_workgroup_origin(b.shader));
   nir_opt_copy_prop(b.shader);
   nir_opt_dce(b.shader);
   nir_divergence_analysis(b.shader);
   nir_validate_shader(b.shader, "after");

   nir_intrinsic_instr *st_x = find_store_global_by_addr(b.shader, 0x1000);
   nir_intrinsic_instr *st_y = find_store_global_by_addr(b.shader, 0x2000);
   CHECK(st_x != NULL && st_y != NULL);
   if (st_x && st_y) {
      CHECK(!nir_src_is_divergent(&st_x->src[0]));
      CHECK(nir_src_is_divergent(&st_y->src[0]));
   }
   ralloc_free(b.shader);
}

static void
test_negative_controls(void)
{
   /* 1. Mismatched axes: gid.x - lid.y must not fold. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options,
                                                     "mismatch_axis");
      b.shader->info.workgroup_size[0] = 16;
      b.shader->info.workgroup_size[1] = 16;
      b.shader->info.workgroup_size[2] = 1;
      nir_def *gid_x =
         nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *lid_y = nir_channel(&b, nir_load_local_invocation_id(&b), 1);
      nir_store_global(&b, nir_isub(&b, gid_x, lid_y),
                       nir_imm_int64(&b, 0x1000), .write_mask = 1,
                       .align_mul = 4);
      CHECK(!agx_nir_opt_workgroup_origin(b.shader));
      CHECK(count_intrinsic(b.shader, nir_intrinsic_load_workgroup_id) == 0);
      ralloc_free(b.shader);
   }

   /* 2. Same sign: gid.x + lid.x must not fold. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options,
                                                     "same_sign");
      b.shader->info.workgroup_size[0] = 16;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      nir_def *gid_x =
         nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *lid_x = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_store_global(&b, nir_iadd(&b, gid_x, lid_x),
                       nir_imm_int64(&b, 0x1000), .write_mask = 1,
                       .align_mul = 4);
      CHECK(!agx_nir_opt_workgroup_origin(b.shader));
      ralloc_free(b.shader);
   }

   /* 3. Widened 16-bit gid: u2u32(gid16.x) - lid32.x must not fold. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options,
                                                     "widened_gid16");
      b.shader->info.workgroup_size[0] = 16;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      nir_def *gid16 =
         load_sysval_vec3_bits(&b, nir_intrinsic_load_global_invocation_id, 16);
      nir_def *lid32 = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_store_global(&b,
                       nir_isub(&b, nir_u2u32(&b, nir_channel(&b, gid16, 0)),
                                lid32),
                       nir_imm_int64(&b, 0x1000), .write_mask = 1,
                       .align_mul = 4);
      CHECK(!agx_nir_opt_workgroup_origin(b.shader));
      ralloc_free(b.shader);
   }

   /* 4. Widened 64-bit: u2u64(gid32.x) - u2u64(lid32.x) must not fold. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options,
                                                     "widened_64");
      b.shader->info.workgroup_size[0] = 16;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      nir_def *gid64 =
         nir_u2u64(&b, nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0));
      nir_def *lid64 =
         nir_u2u64(&b, nir_channel(&b, nir_load_local_invocation_id(&b), 0));
      nir_store_global(&b, nir_isub(&b, gid64, lid64),
                       nir_imm_int64(&b, 0x1000), .write_mask = 1,
                       .align_mul = 8);
      CHECK(!agx_nir_opt_workgroup_origin(b.shader));
      ralloc_free(b.shader);
   }

   /* 5. MESA_SHADER_KERNEL must not fold. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_KERNEL,
                                                     &agx_nir_options,
                                                     "kernel_stage");
      b.shader->info.workgroup_size[0] = 16;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      nir_def *gid_x =
         nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *lid_x = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_store_global(&b, nir_isub(&b, gid_x, lid_x),
                       nir_imm_int64(&b, 0x1000), .write_mask = 1,
                       .align_mul = 4);
      CHECK(!agx_nir_opt_workgroup_origin(b.shader));
      ralloc_free(b.shader);
   }

   /* 6. Uninitialized static workgroup size {0, 0, 0} must not fold. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options,
                                                     "zero_wg");
      nir_def *gid_x =
         nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *lid_x = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_store_global(&b, nir_isub(&b, gid_x, lid_x),
                       nir_imm_int64(&b, 0x1000), .write_mask = 1,
                       .align_mul = 4);
      CHECK(!agx_nir_opt_workgroup_origin(b.shader));
      ralloc_free(b.shader);
   }

   /* 7. Multi-D workgroup (8, 8, 1) with local_invocation_index must not fold. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options,
                                                     "multid_lidx");
      b.shader->info.workgroup_size[0] = 8;
      b.shader->info.workgroup_size[1] = 8;
      b.shader->info.workgroup_size[2] = 1;
      nir_def *gid_x =
         nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *lidx = nir_load_local_invocation_index(&b);
      nir_store_global(&b, nir_isub(&b, gid_x, lidx),
                       nir_imm_int64(&b, 0x1000), .write_mask = 1,
                       .align_mul = 4);
      CHECK(!agx_nir_opt_workgroup_origin(b.shader));
      ralloc_free(b.shader);
   }
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();
   test_direct_vector_and_pot_nonpot_unit();
   test_borealis_base_workgroup_multi_use_chain();
   test_additive_variants_and_shifted();
   test_partial_vector_and_1d_local_index();
   test_narrow_8bit_wrap_and_u16_lid_widening();
   test_variable_workgroup_size();
   test_workgroup_split_interaction();
   test_negative_controls();
   glsl_type_singleton_decref();
   return failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
