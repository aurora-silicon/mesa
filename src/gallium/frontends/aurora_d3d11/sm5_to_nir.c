/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * Direct3D 10/11 SM4.0 / SM4.1 / SM5.0 DDI Tokenized Bytecode -> Mesa NIR.
 *
 * Consumes the raw DWORD token stream handed by the Windows D3D11 runtime to
 * pfnCreateVertexShader / pfnCreatePixelShader / pfnCreateComputeShader and
 * builds structured, validated NIR directly for Gallium Asahi (M5 / G17G).
 */

#include "sm5_to_nir.h"
#include "aurora/compiler/agx_nir.h"
#include "sm5_tokens.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "compiler/glsl_types.h"
#include "compiler/nir/nir_builder.h"
#include "util/bitscan.h"
#include "util/macros.h"

#define SM5_MAX_IO_REGS     32u
#define SM5_MAX_TEMPS       4096u
#define SM5_MAX_IDX_TEMPS   32u
#define SM5_MAX_TGSM        32u
#define SM5_MAX_CF_DEPTH    64u
#define SM5_MAX_SW_CASES    256u
#define SM5_MAX_LABELS      256u
#define SM5_MAX_FUNC_TABLES 64u
#define SM5_MAX_FUNC_ENTS   64u
#define SM5_MAX_INTERFACES  64u
#define SM5_MAX_IFACE_TBLS  32u
#define SM5_MAX_CALL_DEPTH  16u

struct sm5_operand;

struct sm5_index {
   enum sm5_index_rep rep;
   uint32_t imm;
   bool has_rel;
   struct sm5_operand *rel;
};

struct sm5_operand {
   enum sm5_operand_type type;
   enum sm5_num_components num_comps;
   enum sm5_sel_mode sel_mode;
   uint8_t write_mask;   /* for SM5_SEL_MASK */
   uint8_t swizzle[4];   /* for SM5_SEL_SWIZZLE / SM5_SEL_SELECT1 */
   enum sm5_operand_mod mod;
   uint32_t imm32[4];
   uint64_t imm64[2];
   uint32_t index_dim;
   struct sm5_index idx[3];
};

struct sm5_res_decl {
   bool declared;
   enum sm5_resource_dim dim;
   enum sm5_return_type ret_type[4];
   uint32_t stride; /* bytes for structured buffers */
   uint32_t samples;
   bool is_raw;
   bool is_structured;
   bool is_rov;
};

struct sm5_io_decl {
   bool declared;
   uint8_t mask;
   enum sm5_sysval_name sysval;
   enum sm5_sysval_name comp_sysval[4];
   enum sm5_interp_mode interp;
   uint8_t stream;
   nir_variable *var;
   nir_variable *shadow; /* function_temp shadow for outputs */
   uint8_t num_comps;
};

struct sm5_patch_decl {
   bool declared;
   uint8_t mask;
   enum sm5_sysval_name comp_sysval[4];
   nir_variable *var;
   nir_variable *shadow;
};

enum sm5_hs_phase {
   SM5_HS_PHASE_NONE = 0,
   SM5_HS_PHASE_DECLS,
   SM5_HS_PHASE_CP,
   SM5_HS_PHASE_FORK,
   SM5_HS_PHASE_JOIN,
};

#define SM5_MAX_HS_PHASES 64u

struct sm5_tgsm_decl {
   bool declared;
   uint32_t size_bytes;
   uint32_t stride;
   uint32_t offset_bytes; /* offset into shader shared memory */
};

enum sm5_cf_kind {
   SM5_CF_IF = 1,
   SM5_CF_LOOP = 2,
   SM5_CF_SWITCH = 3,
};

struct sm5_cf_frame {
   enum sm5_cf_kind kind;
   nir_if *nif;
   nir_loop *loop;
   /* Switch state: lowered to a single-iteration loop + matched-flag if chain. */
   nir_def *sw_val;
   nir_variable *sw_matched;
   nir_variable *sw_continue;
   bool sw_used_continue;
   bool sw_in_case;
   nir_if *sw_cur_if;
   uint32_t sw_cases[SM5_MAX_SW_CASES];
   unsigned sw_num_cases;
   bool nested_sub_ret;
};

struct sm5_clip_entry {
   uint8_t reg;
   uint8_t comp;
};

struct sm5_label_decl {
   bool defined;
   size_t body_pos; /* dword offset of first instruction AFTER label */
};

struct sm5_func_table_decl {
   bool defined;
   uint32_t count;
   uint32_t bodies[SM5_MAX_FUNC_ENTS];
};

struct sm5_iface_decl {
   bool defined;
   uint32_t array_len;
   uint32_t slot_base;
   uint32_t num_tables;
   uint32_t tables[SM5_MAX_IFACE_TBLS];
};

struct sm5_ctx {
   const uint32_t *code;
   size_t num_dwords;
   size_t pos;
   size_t main_end_pos;

   mesa_shader_stage stage;
   nir_builder b;
   nir_shader *nir;
   struct aurora_sm5_info info;

   /* Declarations */
   unsigned num_temps;
   nir_variable **temps; /* [num_temps] of uvec4 */

   nir_variable *idx_temps[SM5_MAX_IDX_TEMPS];
   uint32_t idx_temp_count[SM5_MAX_IDX_TEMPS];

   nir_variable *icb_var;
   const uint32_t *icb_data;
   uint32_t icb_vec4_count;

   struct sm5_io_decl inputs[SM5_MAX_IO_REGS];
   struct sm5_io_decl outputs[SM5_MAX_IO_REGS];
   struct sm5_patch_decl patch_io[SM5_MAX_IO_REGS];
   nir_variable *fs_primitive_id;
   nir_variable *fs_layer;
   nir_variable *fs_viewport;
   nir_variable *tess_outer_var;
   nir_variable *tess_inner_var;
   nir_variable *odepth_var;
   nir_variable *odepth_shadow;
   nir_variable *omask_var;
   nir_variable *omask_shadow;
   nir_variable *ostencil_var;
   nir_variable *ostencil_shadow;

   /* Packed clip/cull distances (CLIP_DIST0 + CLIP_DIST1; never CULL_DIST*). */
   struct sm5_clip_entry out_clip_map[8];
   unsigned num_out_clip;
   unsigned num_out_cull;
   nir_variable *clip_dist_out_var[2];
   struct sm5_clip_entry in_clip_map[8];
   unsigned num_in_clip;
   unsigned num_in_cull;
   nir_variable *clip_dist_in_var[2];
   bool clip_maps_built;

   /* Hull / Domain / Geometry shader metadata & phase state */
   enum sm5_hs_phase hs_phase;
   uint32_t hs_in_cp_count;
   uint32_t hs_out_cp_count;
   bool hs_had_cp_phase;
   bool hs_emitted_cp_barrier;
   nir_if *hs_patch_if;
   nir_loop *hs_outer_loop;
   nir_loop *hs_phase_loop;
   nir_variable *hs_inst_id_var;
   unsigned hs_phase_idx;
   unsigned hs_prescan_phases;
   uint32_t hs_phase_inst_counts[SM5_MAX_HS_PHASES];

   uint32_t gs_vertices_in;
   uint32_t gs_cur_stream;

   struct sm5_res_decl srvs[AURORA_MAX_SRV_SLOTS];
   struct sm5_res_decl uavs[AURORA_MAX_UAV_SLOTS];
   struct sm5_tgsm_decl tgsm[SM5_MAX_TGSM];
   uint32_t total_shared_bytes;
   bool has_rov;

   /* Optional outer loop for early RET / RETC */
   bool has_early_ret;
   nir_loop *ret_loop;

   /* Subroutine / interface inlining state */
   struct sm5_label_decl labels[SM5_MAX_LABELS];
   struct sm5_func_table_decl func_tables[SM5_MAX_FUNC_TABLES];
   struct sm5_iface_decl interfaces[SM5_MAX_INTERFACES];
   unsigned call_depth;
   nir_loop *sub_loop[SM5_MAX_CALL_DEPTH];
   unsigned sub_cf_base[SM5_MAX_CALL_DEPTH];
   nir_variable *sub_ret_var[SM5_MAX_CALL_DEPTH];

   /* Control-flow stack */
   struct sm5_cf_frame cf[SM5_MAX_CF_DEPTH];
   unsigned cf_depth;
   unsigned dead_cf_depth;

   /* Scratch pool for nested relative operands during a single instruction */
   struct sm5_operand rel_pool[16];
   unsigned rel_pool_used;

   bool failed;
   char err[256];
};

static void
sm5_fail(struct sm5_ctx *c, const char *msg)
{
   if (!c->failed) {
      c->failed = true;
      snprintf(c->err, sizeof(c->err), "%s", msg);
      fprintf(stderr, "aurora_sm5_to_nir: %s (word %zu/%zu)\n",
              msg, c->pos, c->num_dwords);
   }
}

static bool
sm5_read_u32(struct sm5_ctx *c, uint32_t *out)
{
   if (c->pos >= c->num_dwords) {
      sm5_fail(c, "unexpected end of token stream");
      return false;
   }
   *out = c->code[c->pos++];
   return true;
}

static bool
sm5_parse_operand(struct sm5_ctx *c, struct sm5_operand *op)
{
   memset(op, 0, sizeof(*op));
   uint32_t tok0 = 0;
   if (!sm5_read_u32(c, &tok0))
      return false;

   op->num_comps = (enum sm5_num_components)(tok0 & 0x3u);
   op->sel_mode = (enum sm5_sel_mode)((tok0 >> 2) & 0x3u);
   op->type = (enum sm5_operand_type)((tok0 >> 12) & 0xffu);
   op->index_dim = (tok0 >> 20) & 0x3u;

   if (op->num_comps == SM5_COMP_4) {
      if (op->sel_mode == SM5_SEL_MASK) {
         op->write_mask = (uint8_t)((tok0 >> 4) & 0xfu);
         op->swizzle[0] = 0;
         op->swizzle[1] = 1;
         op->swizzle[2] = 2;
         op->swizzle[3] = 3;
      } else if (op->sel_mode == SM5_SEL_SWIZZLE) {
         op->write_mask = 0xfu;
         op->swizzle[0] = (uint8_t)((tok0 >> 4) & 0x3u);
         op->swizzle[1] = (uint8_t)((tok0 >> 6) & 0x3u);
         op->swizzle[2] = (uint8_t)((tok0 >> 8) & 0x3u);
         op->swizzle[3] = (uint8_t)((tok0 >> 10) & 0x3u);
      } else if (op->sel_mode == SM5_SEL_SELECT1) {
         uint8_t s = (uint8_t)((tok0 >> 4) & 0x3u);
         op->write_mask = (uint8_t)(1u << s);
         op->swizzle[0] = s;
         op->swizzle[1] = s;
         op->swizzle[2] = s;
         op->swizzle[3] = s;
      }
   } else if (op->num_comps == SM5_COMP_1) {
      op->write_mask = 0x1u;
      op->swizzle[0] = op->swizzle[1] = op->swizzle[2] = op->swizzle[3] = 0;
   }

   /* Extended operand tokens */
   bool ext = (tok0 >> 31) != 0;
   while (ext) {
      uint32_t etok = 0;
      if (!sm5_read_u32(c, &etok))
         return false;
      uint32_t etype = etok & 0x3fu;
      if (etype == 1u) { /* D3D10_SB_EXTENDED_OPERAND_MODIFIER */
         op->mod = (enum sm5_operand_mod)((etok >> 6) & 0xffu);
      }
      ext = (etok >> 31) != 0;
   }

   if (op->type == SM5_OPERAND_IMMEDIATE32) {
      unsigned n = (op->num_comps == SM5_COMP_4) ? 4u : 1u;
      for (unsigned i = 0; i < n; ++i) {
         if (!sm5_read_u32(c, &op->imm32[i]))
            return false;
      }
      if (n == 1) {
         op->imm32[1] = op->imm32[2] = op->imm32[3] = op->imm32[0];
      }
      return true;
   }

   if (op->type == SM5_OPERAND_IMMEDIATE64) {
      unsigned n = (op->num_comps == SM5_COMP_4) ? 4u : 2u;
      for (unsigned i = 0; i < n; ++i) {
         if (!sm5_read_u32(c, &op->imm32[i]))
            return false;
      }
      if (n == 2u) {
         op->imm32[2] = op->imm32[0];
         op->imm32[3] = op->imm32[1];
      }
      op->imm64[0] = (uint64_t)op->imm32[0] | ((uint64_t)op->imm32[1] << 32);
      op->imm64[1] = (uint64_t)op->imm32[2] | ((uint64_t)op->imm32[3] << 32);
      return true;
   }

   for (unsigned d = 0; d < op->index_dim; ++d) {
      enum sm5_index_rep rep =
         (enum sm5_index_rep)((tok0 >> (22u + 3u * d)) & 0x7u);
      op->idx[d].rep = rep;
      if (rep == SM5_INDEX_IMM32 || rep == SM5_INDEX_IMM32_PLUS_REL) {
         if (!sm5_read_u32(c, &op->idx[d].imm))
            return false;
      } else if (rep == SM5_INDEX_IMM64 || rep == SM5_INDEX_IMM64_PLUS_REL) {
         uint32_t lo = 0, hi = 0;
         if (!sm5_read_u32(c, &lo) || !sm5_read_u32(c, &hi))
            return false;
         op->idx[d].imm = lo;
      }
      if (rep == SM5_INDEX_REL || rep == SM5_INDEX_IMM32_PLUS_REL ||
          rep == SM5_INDEX_IMM64_PLUS_REL) {
         if (c->rel_pool_used >= ARRAY_SIZE(c->rel_pool)) {
            sm5_fail(c, "too many nested relative index operands");
            return false;
         }
         struct sm5_operand *rel = &c->rel_pool[c->rel_pool_used++];
         if (!sm5_parse_operand(c, rel))
            return false;
         op->idx[d].has_rel = true;
         op->idx[d].rel = rel;
      }
   }
   return true;
}

/* Forward declarations for recursive relative index & padding helpers. */
static nir_def *sm5_load_src(struct sm5_ctx *c, const struct sm5_operand *op,
                             bool is_int);
static nir_def *sm5_pad_to_4(nir_builder *b, nir_def *v);

static nir_def *
sm5_eval_index(struct sm5_ctx *c, const struct sm5_index *idx)
{
   nir_builder *b = &c->b;
   if (!idx->has_rel)
      return nir_imm_int(b, (int32_t)idx->imm);

   nir_def *rel4 = sm5_load_src(c, idx->rel, true);
   nir_def *rel = nir_channel(b, rel4, 0);
   if (idx->imm != 0)
      return nir_iadd_imm(b, rel, (int32_t)idx->imm);
   return rel;
}

static enum glsl_interp_mode
sm5_to_glsl_interp(enum sm5_interp_mode m)
{
   switch (m) {
   case SM5_INTERP_CONSTANT:
      return INTERP_MODE_FLAT;
   case SM5_INTERP_LINEAR_NOPERSPECTIVE:
   case SM5_INTERP_LINEAR_NOPERSPECTIVE_CENTROID:
   case SM5_INTERP_LINEAR_NOPERSPECTIVE_SAMPLE:
      return INTERP_MODE_NOPERSPECTIVE;
   case SM5_INTERP_LINEAR:
   case SM5_INTERP_LINEAR_CENTROID:
   case SM5_INTERP_LINEAR_SAMPLE:
   default:
      return INTERP_MODE_SMOOTH;
   }
}

static void
sm5_ensure_temp_count(struct sm5_ctx *c, unsigned needed)
{
   if (needed <= c->num_temps)
      return;
   if (needed > SM5_MAX_TEMPS) {
      sm5_fail(c, "temp register count exceeds SM5_MAX_TEMPS");
      return;
   }
   nir_variable **n =
      realloc(c->temps, needed * sizeof(nir_variable *));
   if (!n) {
      sm5_fail(c, "out of memory allocating temps");
      return;
   }
   c->temps = n;
   nir_builder init_b = nir_builder_at(nir_before_impl(c->b.impl));
   for (unsigned i = c->num_temps; i < needed; ++i) {
      char name[16];
      snprintf(name, sizeof(name), "r%u", i);
      c->temps[i] =
         nir_local_variable_create(c->b.impl, glsl_uvec4_type(), name);
      nir_store_var(&init_b, c->temps[i],
                    nir_imm_ivec4(&init_b, 0, 0, 0, 0), 0xf);
   }
   c->num_temps = needed;
}

static bool
sm5_tess_factor_slot(enum sm5_sysval_name sv, bool *is_inner, unsigned *lane)
{
   switch (sv) {
   case SM5_NAME_FINAL_QUAD_U_EQ_0_EDGE_TESSFACTOR:
   case SM5_NAME_FINAL_TRI_U_EQ_0_EDGE_TESSFACTOR:
   case SM5_NAME_FINAL_LINE_DENSITY_TESSFACTOR:
      *is_inner = false; *lane = 0; return true;
   case SM5_NAME_FINAL_QUAD_V_EQ_0_EDGE_TESSFACTOR:
   case SM5_NAME_FINAL_TRI_V_EQ_0_EDGE_TESSFACTOR:
   case SM5_NAME_FINAL_LINE_DETAIL_TESSFACTOR:
      *is_inner = false; *lane = 1; return true;
   case SM5_NAME_FINAL_QUAD_U_EQ_1_EDGE_TESSFACTOR:
   case SM5_NAME_FINAL_TRI_W_EQ_0_EDGE_TESSFACTOR:
      *is_inner = false; *lane = 2; return true;
   case SM5_NAME_FINAL_QUAD_V_EQ_1_EDGE_TESSFACTOR:
      *is_inner = false; *lane = 3; return true;
   case SM5_NAME_FINAL_QUAD_U_INSIDE_TESSFACTOR:
   case SM5_NAME_FINAL_TRI_INSIDE_TESSFACTOR:
      *is_inner = true; *lane = 0; return true;
   case SM5_NAME_FINAL_QUAD_V_INSIDE_TESSFACTOR:
      *is_inner = true; *lane = 1; return true;
   default:
      return false;
   }
}

static int
sm5_varying_loc_for_sysval(enum sm5_sysval_name sv, uint32_t reg,
                           unsigned *comps_io, bool *is_int_io)
{
   *is_int_io = false;
   switch (sv) {
   case SM5_NAME_POSITION:
      *comps_io = 4;
      return VARYING_SLOT_POS;
   case SM5_NAME_CLIP_DISTANCE:
   case SM5_NAME_CULL_DISTANCE:
      return VARYING_SLOT_CLIP_DIST0;
   case SM5_NAME_PRIMITIVE_ID:
      *comps_io = 1;
      *is_int_io = true;
      return VARYING_SLOT_PRIMITIVE_ID;
   case SM5_NAME_RENDER_TARGET_ARRAY_INDEX:
      *comps_io = 1;
      *is_int_io = true;
      return VARYING_SLOT_LAYER;
   case SM5_NAME_VIEWPORT_ARRAY_INDEX:
      *comps_io = 1;
      *is_int_io = true;
      return VARYING_SLOT_VIEWPORT;
   default:
      return VARYING_SLOT_VAR0 + (int)reg;
   }
}

static bool
sm5_io_has_clip_cull(const struct sm5_io_decl *d)
{
   if (d->sysval == SM5_NAME_CLIP_DISTANCE ||
       d->sysval == SM5_NAME_CULL_DISTANCE)
      return true;
   for (unsigned k = 0; k < 4; ++k) {
      if (d->comp_sysval[k] == SM5_NAME_CLIP_DISTANCE ||
          d->comp_sysval[k] == SM5_NAME_CULL_DISTANCE)
         return true;
   }
   return false;
}

/* Pack all CLIP_DISTANCE components contiguously first (0..N_clip-1),
 * followed by all CULL_DISTANCE components (N_clip..N_clip+N_cull-1)
 * into VARYING_SLOT_CLIP_DIST0 (0..3) and VARYING_SLOT_CLIP_DIST1 (4..7).
 * Asahi asserts against VARYING_SLOT_CULL_DIST0/1. */
static void
sm5_ensure_clip_maps(struct sm5_ctx *c)
{
   if (c->clip_maps_built)
      return;
   c->clip_maps_built = true;

   /* Outputs (VS / DS / GS) */
   if (c->stage == MESA_SHADER_VERTEX ||
       c->stage == MESA_SHADER_TESS_EVAL ||
       c->stage == MESA_SHADER_GEOMETRY) {
      unsigned total = 0;
      for (unsigned pass = 0; pass < 2; ++pass) {
         enum sm5_sysval_name want =
            (pass == 0) ? SM5_NAME_CLIP_DISTANCE : SM5_NAME_CULL_DISTANCE;
         for (unsigned r = 0; r < SM5_MAX_IO_REGS; ++r) {
            struct sm5_io_decl *d = &c->outputs[r];
            uint8_t m = d->mask ? d->mask : 0xfu;
            for (unsigned k = 0; k < 4; ++k) {
               if (!(m & (1u << k)))
                  continue;
               enum sm5_sysval_name sv =
                  d->comp_sysval[k] ? d->comp_sysval[k] : d->sysval;
               if (sv == want && total < 8u) {
                  c->out_clip_map[total].reg = (uint8_t)r;
                  c->out_clip_map[total].comp = (uint8_t)k;
                  total++;
                  if (pass == 0)
                     c->num_out_clip++;
                  else
                     c->num_out_cull++;
               }
            }
         }
      }
      if (total > 0) {
         unsigned n0 = MIN2(total, 4u);
         c->clip_dist_out_var[0] = nir_variable_create(
            c->nir, nir_var_shader_out, glsl_vector_type(GLSL_TYPE_FLOAT, n0),
            "clip_dist0");
         c->clip_dist_out_var[0]->data.location = VARYING_SLOT_CLIP_DIST0;
         c->clip_dist_out_var[0]->data.driver_location = c->out_clip_map[0].reg;
         if (total > 4u) {
            unsigned n1 = total - 4u;
            c->clip_dist_out_var[1] = nir_variable_create(
               c->nir, nir_var_shader_out, glsl_vector_type(GLSL_TYPE_FLOAT, n1),
               "clip_dist1");
            c->clip_dist_out_var[1]->data.location = VARYING_SLOT_CLIP_DIST1;
            c->clip_dist_out_var[1]->data.driver_location =
               c->out_clip_map[4].reg;
         }
         c->nir->info.clip_distance_array_size = (uint8_t)c->num_out_clip;
         c->nir->info.cull_distance_array_size = (uint8_t)c->num_out_cull;
      }
   }

   /* Fragment shader inputs reading CLIP_DISTANCE / CULL_DISTANCE */
   if (c->stage == MESA_SHADER_FRAGMENT) {
      unsigned total = 0;
      for (unsigned pass = 0; pass < 2; ++pass) {
         enum sm5_sysval_name want =
            (pass == 0) ? SM5_NAME_CLIP_DISTANCE : SM5_NAME_CULL_DISTANCE;
         for (unsigned r = 0; r < SM5_MAX_IO_REGS; ++r) {
            struct sm5_io_decl *d = &c->inputs[r];
            uint8_t m = d->mask ? d->mask : 0xfu;
            for (unsigned k = 0; k < 4; ++k) {
               if (!(m & (1u << k)))
                  continue;
               if (d->comp_sysval[k] == want && total < 8u) {
                  c->in_clip_map[total].reg = (uint8_t)r;
                  c->in_clip_map[total].comp = (uint8_t)k;
                  total++;
                  if (pass == 0)
                     c->num_in_clip++;
                  else
                     c->num_in_cull++;
               }
            }
         }
      }
      if (total > 0) {
         unsigned n0 = MIN2(total, 4u);
         c->clip_dist_in_var[0] = nir_variable_create(
            c->nir, nir_var_shader_in, glsl_vector_type(GLSL_TYPE_FLOAT, n0),
            "in_clip_dist0");
         c->clip_dist_in_var[0]->data.location = VARYING_SLOT_CLIP_DIST0;
         c->clip_dist_in_var[0]->data.interpolation = INTERP_MODE_SMOOTH;
         if (total > 4u) {
            unsigned n1 = total - 4u;
            c->clip_dist_in_var[1] = nir_variable_create(
               c->nir, nir_var_shader_in, glsl_vector_type(GLSL_TYPE_FLOAT, n1),
               "in_clip_dist1");
            c->clip_dist_in_var[1]->data.location = VARYING_SLOT_CLIP_DIST1;
            c->clip_dist_in_var[1]->data.interpolation = INTERP_MODE_SMOOTH;
         }
         c->nir->info.clip_distance_array_size = (uint8_t)c->num_in_clip;
         c->nir->info.cull_distance_array_size = (uint8_t)c->num_in_cull;
      }
   }
}

static nir_variable *
sm5_get_tess_level_var(struct sm5_ctx *c, bool is_inner, bool is_output)
{
   nir_variable **slot = is_inner ? &c->tess_inner_var : &c->tess_outer_var;
   if (*slot)
      return *slot;
   nir_variable *v = nir_variable_create(
      c->nir, is_output ? nir_var_shader_out : nir_var_shader_in,
      is_inner ? glsl_vec_type(2) : glsl_vec4_type(),
      is_inner ? "tess_level_inner" : "tess_level_outer");
   v->data.location =
      is_inner ? VARYING_SLOT_TESS_LEVEL_INNER : VARYING_SLOT_TESS_LEVEL_OUTER;
   v->data.patch = true;
   *slot = v;
   return v;
}

static nir_variable *
sm5_get_patch_var(struct sm5_ctx *c, uint32_t reg, bool is_output)
{
   if (reg >= SM5_MAX_IO_REGS) {
      sm5_fail(c, "patch constant register index out of range");
      return NULL;
   }
   struct sm5_patch_decl *p = &c->patch_io[reg];
   if (!p->var) {
      char name[24];
      snprintf(name, sizeof(name), "patch_%u", reg);
      nir_variable *v = nir_variable_create(
         c->nir, is_output ? nir_var_shader_out : nir_var_shader_in,
         glsl_vec4_type(), name);
      v->data.location = VARYING_SLOT_PATCH0 + (int)reg;
      v->data.driver_location = reg;
      v->data.patch = true;
      p->var = v;
   }
   return p->var;
}

static nir_variable *
sm5_get_patch_shadow(struct sm5_ctx *c, uint32_t reg)
{
   if (reg >= SM5_MAX_IO_REGS) {
      sm5_fail(c, "patch constant register index out of range");
      return NULL;
   }
   struct sm5_patch_decl *p = &c->patch_io[reg];
   if (!p->shadow) {
      char sname[24];
      snprintf(sname, sizeof(sname), "patch_tmp_%u", reg);
      p->shadow =
         nir_local_variable_create(c->b.impl, glsl_uvec4_type(), sname);
   }
   return p->shadow;
}

/* Whether the hardware makes this input rather than an earlier stage. */
static bool
sm5_sysval_is_generated(enum sm5_sysval_name sv)
{
   return sv == SM5_NAME_VERTEX_ID || sv == SM5_NAME_INSTANCE_ID ||
          sv == SM5_NAME_PRIMITIVE_ID || sv == SM5_NAME_IS_FRONT_FACE ||
          sv == SM5_NAME_SAMPLE_INDEX;
}

/* A single DXBC register can contain ordinary varyings, scalar NIR inputs,
 * generated values and components from the packed clip/cull arrays. Only the
 * first group uses the original register's component numbers in NIR. */
static uint8_t
sm5_input_var_mask(const struct sm5_ctx *c, const struct sm5_io_decl *d)
{
   uint8_t mask = d->mask;
   for (unsigned k = 0; k < 4; ++k) {
      enum sm5_sysval_name sv = d->comp_sysval[k];
      if (sm5_sysval_is_generated(sv) ||
          (c->stage == MESA_SHADER_FRAGMENT &&
           (sv == SM5_NAME_RENDER_TARGET_ARRAY_INDEX ||
            sv == SM5_NAME_VIEWPORT_ARRAY_INDEX ||
            sv == SM5_NAME_CLIP_DISTANCE || sv == SM5_NAME_CULL_DISTANCE)))
         mask &= ~(1u << k);
   }
   return mask;
}

/* Where a register goes between two stages before the rasterizer. A layer or
 * viewport index that is alone in the register can use its own slot, as can the
 * primitive ID of a geometry shader. Beside anything else, the register is an
 * ordinary varying: what a stage writes into it, the next one reads by the
 * register's number. Between the control and the evaluation shader it always
 * is, as nobody else looks at it there. */
static int
sm5_register_slot(const struct sm5_ctx *c, const struct sm5_io_decl *d,
                  uint32_t reg, bool output, enum sm5_sysval_name sysval,
                  unsigned *comps, bool *is_int)
{
   const bool in_patch = c->stage == (output ? MESA_SHADER_TESS_CTRL
                                             : MESA_SHADER_TESS_EVAL);
   unsigned slot_comps = *comps;
   const int slot =
      sm5_varying_loc_for_sysval(sysval, reg, &slot_comps, is_int);

   /* The three above are the integers among the slots. */
   if (*is_int && (d->mask != 0x1 || in_patch)) {
      *is_int = false;
      return VARYING_SLOT_VAR0 + (int)reg;
   }

   *comps = slot_comps;
   return slot;
}

static nir_variable *
sm5_get_input_var(struct sm5_ctx *c, uint32_t reg)
{
   if (reg >= SM5_MAX_IO_REGS) {
      sm5_fail(c, "input register index out of range");
      return NULL;
   }
   struct sm5_io_decl *d = &c->inputs[reg];
   if (d->var)
      return d->var;

   uint8_t mask = sm5_input_var_mask(c, d);
   unsigned comps = util_last_bit(mask ? mask : 0xfu);
   d->num_comps = (uint8_t)comps;

   enum sm5_sysval_name sysval = d->sysval;
   if (mask != d->mask) {
      sysval = SM5_NAME_UNDEFINED;
      u_foreach_bit(k, mask) {
         if (d->comp_sysval[k])
            sysval = d->comp_sysval[k];
      }
   }

   char name[24];
   snprintf(name, sizeof(name), "in_%u", reg);

   int loc = 0;
   const struct glsl_type *type = glsl_vector_type(GLSL_TYPE_FLOAT, comps);
   if (c->stage == MESA_SHADER_VERTEX) {
      loc = VERT_ATTRIB_GENERIC0 + (int)reg;
      type = glsl_uvec4_type();
      d->num_comps = 4;
   } else if (c->stage == MESA_SHADER_FRAGMENT) {
      if (sysval == SM5_NAME_POSITION) {
         loc = VARYING_SLOT_POS;
         type = glsl_vec4_type();
         d->num_comps = 4;
      } else {
         loc = VARYING_SLOT_VAR0 + (int)reg;
      }
   } else if (c->stage == MESA_SHADER_TESS_CTRL ||
              c->stage == MESA_SHADER_TESS_EVAL ||
              c->stage == MESA_SHADER_GEOMETRY) {
      bool is_int = false;
      unsigned c_ov = 4;
      loc = sm5_register_slot(c, d, reg, false, sysval, &c_ov, &is_int);
      const struct glsl_type *elem_t =
         is_int ? glsl_int_type() : glsl_vec4_type();
      unsigned arr_len = (c->stage == MESA_SHADER_GEOMETRY)
                            ? MAX2(c->gs_vertices_in, 1u)
                            : MAX2(c->hs_in_cp_count, 32u);
      type = glsl_array_type(elem_t, arr_len, 0);
      d->num_comps = is_int ? 1 : 4;
   }

   nir_variable *var =
      nir_variable_create(c->nir, nir_var_shader_in, type, name);
   var->data.location = loc;
   var->data.driver_location = reg;
   if (c->stage == MESA_SHADER_FRAGMENT) {
      var->data.interpolation = sm5_to_glsl_interp(d->interp);
      if (d->interp == SM5_INTERP_LINEAR_CENTROID ||
          d->interp == SM5_INTERP_LINEAR_NOPERSPECTIVE_CENTROID)
         var->data.centroid = true;
      if (d->interp == SM5_INTERP_LINEAR_SAMPLE ||
          d->interp == SM5_INTERP_LINEAR_NOPERSPECTIVE_SAMPLE) {
         var->data.sample = true;
         c->nir->info.fs.uses_sample_shading = true;
      }
   }
   d->var = var;
   return var;
}

static nir_variable *
sm5_get_output_var_tcs_cp(struct sm5_ctx *c, uint32_t reg)
{
   if (reg >= SM5_MAX_IO_REGS) {
      sm5_fail(c, "output control point register out of range");
      return NULL;
   }
   struct sm5_io_decl *d = &c->outputs[reg];
   if (!d->shadow) {
      char sname[24];
      snprintf(sname, sizeof(sname), "cp_out_tmp_%u", reg);
      d->shadow =
         nir_local_variable_create(c->b.impl, glsl_uvec4_type(), sname);
   }
   if (!d->var) {
      char vname[24];
      snprintf(vname, sizeof(vname), "cp_out_%u", reg);
      bool is_int = false;
      unsigned c_ov = 4;
      int loc = sm5_register_slot(c, d, reg, true, d->sysval, &c_ov, &is_int);
      unsigned cp_out = MAX2(c->hs_out_cp_count, 1u);
      const struct glsl_type *type =
         glsl_array_type(glsl_vec4_type(), cp_out, 0);
      nir_variable *var =
         nir_variable_create(c->nir, nir_var_shader_out, type, vname);
      var->data.location = loc;
      var->data.driver_location = reg;
      d->num_comps = 4;
      d->var = var;
   }
   return d->var;
}

static nir_variable *
sm5_get_output_shadow(struct sm5_ctx *c, uint32_t reg)
{
   if (reg >= SM5_MAX_IO_REGS) {
      sm5_fail(c, "output register index out of range");
      return NULL;
   }
   if (c->stage == MESA_SHADER_TESS_CTRL) {
      if (!sm5_get_output_var_tcs_cp(c, reg))
         return NULL;
      return c->outputs[reg].shadow;
   }
   struct sm5_io_decl *d = &c->outputs[reg];
   if (!d->shadow) {
      char sname[24];
      snprintf(sname, sizeof(sname), "out_tmp_%u", reg);
      d->shadow =
         nir_local_variable_create(c->b.impl, glsl_uvec4_type(), sname);
   }
   /* Clip/cull registers in VS/DS/GS are packed into CLIP_DIST0/1 on flush. */
   if ((c->stage == MESA_SHADER_VERTEX ||
        c->stage == MESA_SHADER_TESS_EVAL ||
        c->stage == MESA_SHADER_GEOMETRY) &&
       sm5_io_has_clip_cull(d)) {
      sm5_ensure_clip_maps(c);
      return d->shadow;
   }
   if (!d->var) {
      uint8_t mask = d->mask ? d->mask : 0xfu;
      unsigned comps = util_last_bit(mask);
      if (comps == 0)
         comps = 4;
      char vname[24];
      snprintf(vname, sizeof(vname), "out_%u", reg);

      int loc = 0;
      bool is_int = false;
      if (c->stage == MESA_SHADER_VERTEX ||
          c->stage == MESA_SHADER_TESS_EVAL ||
          c->stage == MESA_SHADER_GEOMETRY) {
         loc = sm5_register_slot(c, d, reg, true, d->sysval, &comps, &is_int);
      } else if (c->stage == MESA_SHADER_FRAGMENT) {
         loc = FRAG_RESULT_DATA0 + (int)reg;
         comps = 4;
      }
      d->num_comps = (uint8_t)comps;
      const struct glsl_type *type =
         is_int ? glsl_vector_type(GLSL_TYPE_INT, comps)
                : glsl_vector_type(GLSL_TYPE_FLOAT, comps);
      nir_variable *var =
         nir_variable_create(c->nir, nir_var_shader_out, type, vname);
      var->data.location = loc;
      var->data.driver_location = reg;
      if (c->stage == MESA_SHADER_GEOMETRY)
         var->data.stream = d->stream;
      d->var = var;
   }
   return d->shadow;
}

static nir_def *
sm5_load_ds_patch_reg(struct sm5_ctx *c, uint32_t reg)
{
   nir_builder *b = &c->b;
   if (reg >= SM5_MAX_IO_REGS) {
      sm5_fail(c, "patch constant input register out of range");
      return nir_imm_ivec4(b, 0, 0, 0, 0);
   }
   struct sm5_patch_decl *p = &c->patch_io[reg];
   bool any_tf = false;
   bool is_in = false;
   unsigned lane = 0;
   for (unsigned k = 0; k < 4; ++k) {
      if (sm5_tess_factor_slot(p->comp_sysval[k], &is_in, &lane))
         any_tf = true;
   }
   if (!any_tf) {
      nir_variable *v = sm5_get_patch_var(c, reg, false);
      return v ? nir_load_var(b, v) : nir_imm_ivec4(b, 0, 0, 0, 0);
   }

   nir_def *patch_vec = NULL;
   nir_def *outer_vec = NULL;
   nir_def *inner_vec = NULL;
   nir_def *ch[4];
   for (unsigned k = 0; k < 4; ++k) {
      if (sm5_tess_factor_slot(p->comp_sysval[k], &is_in, &lane)) {
         if (is_in) {
            if (!inner_vec)
               inner_vec = nir_load_var(b, sm5_get_tess_level_var(c, true, false));
            ch[k] = nir_channel(b, inner_vec, lane);
         } else {
            if (!outer_vec)
               outer_vec = nir_load_var(b, sm5_get_tess_level_var(c, false, false));
            ch[k] = nir_channel(b, outer_vec, lane);
         }
      } else if (p->mask & (1u << k)) {
         if (!patch_vec) {
            nir_variable *v = sm5_get_patch_var(c, reg, false);
            patch_vec = v ? nir_load_var(b, v) : nir_imm_ivec4(b, 0, 0, 0, 0);
         }
         ch[k] = nir_channel(b, patch_vec, k);
      } else {
         ch[k] = nir_imm_int(b, 0);
      }
   }
   return nir_vec(b, ch, 4);
}

/* A layer or viewport index or a primitive ID that shares its register goes to
 * its own slot too, for the rasterizer and the pixel shader. */
static void
sm5_store_shared_sysvals(struct sm5_ctx *c, const struct sm5_io_decl *d,
                         nir_def *value)
{
   for (unsigned k = 0; k < 4; ++k) {
      unsigned comps = 0;
      bool is_int = false;
      const int slot =
         sm5_varying_loc_for_sysval(d->comp_sysval[k], 0, &comps, &is_int);
      if (!is_int || d->var->data.location == slot)
         continue;

      nir_variable *var =
         nir_find_variable_with_location(c->nir, nir_var_shader_out, slot);
      if (!var) {
         var = nir_variable_create(
            c->nir, nir_var_shader_out, glsl_int_type(),
            gl_varying_slot_name_for_stage(slot, c->stage));
         var->data.location = slot;
         /* Not a register, see aurora_attach_so_info() */
         var->data.driver_location = SM5_MAX_IO_REGS;
         var->data.stream = d->stream;
      }
      nir_store_var(&c->b, var, nir_channel(&c->b, value, k), 0x1);
   }
}

static void
sm5_flush_normal_outputs(struct sm5_ctx *c)
{
   nir_builder *b = &c->b;
   for (unsigned r = 0; r < SM5_MAX_IO_REGS; ++r) {
      if (c->outputs[r].shadow && c->outputs[r].var) {
         nir_def *v = nir_load_var(b, c->outputs[r].shadow);
         nir_store_var(b, c->outputs[r].var,
                       nir_trim_vector(b, v, c->outputs[r].num_comps),
                       BITFIELD_MASK(c->outputs[r].num_comps));
         sm5_store_shared_sysvals(c, &c->outputs[r], v);
      }
   }
   unsigned total_cc = c->num_out_clip + c->num_out_cull;
   if (total_cc > 0) {
      nir_def *packed[8];
      for (unsigned i = 0; i < total_cc; ++i) {
         uint8_t r = c->out_clip_map[i].reg;
         uint8_t k = c->out_clip_map[i].comp;
         if (c->outputs[r].shadow) {
            nir_def *sv = nir_load_var(b, c->outputs[r].shadow);
            packed[i] = nir_channel(b, sv, k);
         } else {
            packed[i] = nir_imm_float(b, 0.0f);
         }
      }
      if (c->clip_dist_out_var[0]) {
         unsigned n0 = MIN2(total_cc, 4u);
         nir_store_var(b, c->clip_dist_out_var[0], nir_vec(b, packed, n0),
                       BITFIELD_MASK(n0));
      }
      if (total_cc > 4u && c->clip_dist_out_var[1]) {
         unsigned n1 = total_cc - 4u;
         nir_store_var(b, c->clip_dist_out_var[1], nir_vec(b, &packed[4], n1),
                       BITFIELD_MASK(n1));
      }
   }
   if (c->odepth_shadow && c->odepth_var)
      nir_store_var(b, c->odepth_var, nir_load_var(b, c->odepth_shadow), 1);
   if (c->omask_shadow && c->omask_var)
      nir_store_var(b, c->omask_var, nir_load_var(b, c->omask_shadow), 1);
   if (c->ostencil_shadow && c->ostencil_var)
      nir_store_var(b, c->ostencil_var, nir_load_var(b, c->ostencil_shadow), 1);
}

static void
sm5_hs_flush_cp_outputs(struct sm5_ctx *c)
{
   nir_builder *b = &c->b;
   nir_def *inv_id = nir_load_invocation_id(b);
   for (unsigned r = 0; r < SM5_MAX_IO_REGS; ++r) {
      if (c->outputs[r].shadow && c->outputs[r].var) {
         nir_def *v = nir_load_var(b, c->outputs[r].shadow);
         nir_deref_instr *deref = nir_build_deref_array(
            b, nir_build_deref_var(b, c->outputs[r].var), inv_id);
         nir_store_deref(b, deref, v, 0xf);
      }
   }
}

static void
sm5_hs_emit_cp_barrier(struct sm5_ctx *c)
{
   if (c->hs_emitted_cp_barrier)
      return;
   nir_builder *b = &c->b;
   if (!c->hs_had_cp_phase) {
      /* Pass-through hull shader: copy input control points directly to output. */
      nir_def *inv_id = nir_load_invocation_id(b);
      for (unsigned r = 0; r < SM5_MAX_IO_REGS; ++r) {
         if (c->outputs[r].mask || c->outputs[r].declared) {
            nir_variable *in_v = sm5_get_input_var(c, r);
            nir_variable *out_v = sm5_get_output_var_tcs_cp(c, r);
            if (in_v && out_v) {
               nir_deref_instr *in_d = nir_build_deref_array(
                  b, nir_build_deref_var(b, in_v), inv_id);
               nir_deref_instr *out_d = nir_build_deref_array(
                  b, nir_build_deref_var(b, out_v), inv_id);
               nir_def *val = sm5_pad_to_4(b, nir_load_deref(b, in_d));
               nir_store_deref(b, out_d, val, 0xf);
            }
         }
      }
   }
   nir_barrier(b,
               .execution_scope = SCOPE_WORKGROUP,
               .memory_scope = SCOPE_WORKGROUP,
               .memory_semantics = NIR_MEMORY_ACQ_REL |
                                   NIR_MEMORY_MAKE_AVAILABLE |
                                   NIR_MEMORY_MAKE_VISIBLE,
               .memory_modes = nir_var_shader_out);
   c->hs_emitted_cp_barrier = true;
}

static void
sm5_hs_close_current_phase(struct sm5_ctx *c)
{
   nir_builder *b = &c->b;
   if (c->hs_phase == SM5_HS_PHASE_CP) {
      if (c->hs_phase_loop) {
         if (!nir_block_ends_in_jump(nir_cursor_current_block(b->cursor))) {
            sm5_hs_flush_cp_outputs(c);
            nir_jump(b, nir_jump_break);
         }
         nir_pop_loop(b, c->hs_phase_loop);
         c->hs_phase_loop = NULL;
      }
      sm5_hs_emit_cp_barrier(c);
   } else if (c->hs_phase == SM5_HS_PHASE_FORK ||
              c->hs_phase == SM5_HS_PHASE_JOIN) {
      if (c->hs_phase_loop) {
         if (!nir_block_ends_in_jump(nir_cursor_current_block(b->cursor)))
            nir_jump(b, nir_jump_break);
         nir_pop_loop(b, c->hs_phase_loop);
         c->hs_phase_loop = NULL;
      }
      if (c->hs_outer_loop) {
         nir_def *cur = nir_load_var(b, c->hs_inst_id_var);
         nir_store_var(b, c->hs_inst_id_var, nir_iadd_imm(b, cur, 1), 0x1);
         nir_pop_loop(b, c->hs_outer_loop);
         c->hs_outer_loop = NULL;
         c->hs_inst_id_var = NULL;
      }
   }
   c->hs_phase = SM5_HS_PHASE_NONE;
}

static void
sm5_hs_flush_patch_outputs(struct sm5_ctx *c)
{
   nir_builder *b = &c->b;
   nir_def *outer_ch[4] = {
      nir_imm_float(b, 0.0f), nir_imm_float(b, 0.0f),
      nir_imm_float(b, 0.0f), nir_imm_float(b, 0.0f),
   };
   nir_def *inner_ch[2] = {
      nir_imm_float(b, 0.0f), nir_imm_float(b, 0.0f),
   };
   uint8_t outer_mask = 0;
   uint8_t inner_mask = 0;

   for (unsigned r = 0; r < SM5_MAX_IO_REGS; ++r) {
      struct sm5_patch_decl *p = &c->patch_io[r];
      if (!p->shadow)
         continue;
      nir_def *v = nir_load_var(b, p->shadow);
      uint8_t user_mask = 0;
      for (unsigned k = 0; k < 4; ++k) {
         bool is_in = false;
         unsigned lane = 0;
         if (sm5_tess_factor_slot(p->comp_sysval[k], &is_in, &lane)) {
            if (is_in) {
               inner_ch[lane] = nir_channel(b, v, k);
               inner_mask |= (uint8_t)(1u << lane);
            } else {
               outer_ch[lane] = nir_channel(b, v, k);
               outer_mask |= (uint8_t)(1u << lane);
            }
         } else if (p->mask & (1u << k)) {
            user_mask |= (uint8_t)(1u << k);
         }
      }
      if (user_mask) {
         nir_variable *pv = sm5_get_patch_var(c, r, true);
         if (pv)
            nir_store_var(b, pv, v, user_mask);
      }
   }

   if (outer_mask) {
      nir_variable *ov = sm5_get_tess_level_var(c, false, true);
      nir_store_var(b, ov, nir_vec(b, outer_ch, 4), outer_mask);
   }
   if (inner_mask) {
      nir_variable *iv = sm5_get_tess_level_var(c, true, true);
      nir_store_var(b, iv, nir_vec(b, inner_ch, 2), inner_mask);
   }
}

static nir_def *
sm5_pad_to_4(nir_builder *b, nir_def *v)
{
   if (v->num_components == 4)
      return v;
   nir_def *zero = nir_imm_int(b, 0);
   nir_def *ch[4];
   for (unsigned i = 0; i < 4; ++i)
      ch[i] = (i < v->num_components) ? nir_channel(b, v, i) : zero;
   return nir_vec(b, ch, 4);
}

static nir_def *
sm5_apply_swizzle_and_mod(nir_builder *b, nir_def *raw,
                          const struct sm5_operand *op, bool is_int)
{
   nir_def *v4 = sm5_pad_to_4(b, raw);
   unsigned sw[4] = { op->swizzle[0], op->swizzle[1], op->swizzle[2], op->swizzle[3] };
   nir_def *swz = nir_swizzle(b, v4, sw, 4);

   switch (op->mod) {
   case SM5_MOD_NONE:
      return swz;
   case SM5_MOD_NEG:
      return is_int ? nir_ineg(b, swz) : nir_fneg(b, swz);
   case SM5_MOD_ABS:
      return is_int ? nir_iabs(b, swz) : nir_fabs(b, swz);
   case SM5_MOD_ABSNEG:
      return is_int ? nir_ineg(b, nir_iabs(b, swz))
                    : nir_fneg(b, nir_fabs(b, swz));
   default:
      return swz;
   }
}

static nir_def *
sm5_load_flat_input(struct sm5_ctx *c, nir_variable **slot, int location,
                    const char *name, unsigned reg)
{
   if (!*slot) {
      *slot = nir_variable_create(c->nir, nir_var_shader_in, glsl_int_type(), name);
      (*slot)->data.location = location;
      (*slot)->data.driver_location = reg;
      (*slot)->data.interpolation = INTERP_MODE_FLAT;
   }
   return nir_load_var(&c->b, *slot);
}

static nir_def *
sm5_load_generated(struct sm5_ctx *c, enum sm5_sysval_name sv)
{
   nir_builder *b = &c->b;

   switch (sv) {
   case SM5_NAME_VERTEX_ID:
      /* D3D SV_VertexID excludes StartVertexLocation (non-indexed) and
       * BaseVertexLocation (indexed). NIR's load_vertex_id includes them;
       * load_first_vertex is exactly that bias for both draw kinds. */
      return nir_isub(b, nir_load_vertex_id(b), nir_load_first_vertex(b));
   case SM5_NAME_INSTANCE_ID:
      return nir_load_instance_id(b);
   case SM5_NAME_PRIMITIVE_ID:
      /* Fragment primitive IDs are flat inputs. The linker takes them from
       * the last geometry stage or asks the rasterizer to generate them.
       * load_primitive_id is for the earlier stages (e.g. patch IDs).
       */
      if (c->stage == MESA_SHADER_FRAGMENT)
         return sm5_load_flat_input(c, &c->fs_primitive_id,
                                    VARYING_SLOT_PRIMITIVE_ID, "primitive_id", 0);
      return nir_load_primitive_id(b);
   case SM5_NAME_IS_FRONT_FACE:
      return nir_bcsel(b, nir_load_front_face(b, 1), nir_imm_int(b, -1),
                       nir_imm_int(b, 0));
   case SM5_NAME_SAMPLE_INDEX:
      c->nir->info.fs.uses_sample_shading = true;
      return nir_load_sample_id(b);
   default:
      UNREACHABLE("not a generated system value");
   }
}

static nir_def *
sm5_load_input_register(struct sm5_ctx *c, unsigned reg)
{
   nir_builder *b = &c->b;
   const struct sm5_io_decl *d = &c->inputs[reg];
   const uint8_t mask = sm5_input_var_mask(c, d);

   if (c->stage == MESA_SHADER_FRAGMENT && d->sysval == SM5_NAME_POSITION) {
      nir_def *fc = nir_load_frag_coord(b);
      nir_def *off;
      if (d->interp == SM5_INTERP_LINEAR_SAMPLE ||
          d->interp == SM5_INTERP_LINEAR_NOPERSPECTIVE_SAMPLE) {
         c->nir->info.fs.uses_sample_shading = true;
         off = nir_load_sample_pos(b);
      } else {
         off = nir_imm_vec2(b, 0.5f, 0.5f);
      }
      nir_def *xy = nir_fadd(b, nir_trim_vector(b, fc, 2), off);
      return nir_vec4(b, nir_channel(b, xy, 0), nir_channel(b, xy, 1),
                      nir_channel(b, fc, 2), nir_channel(b, fc, 3));
   }

   nir_def *varying = NULL;
   if (mask || !d->mask) {
      nir_variable *var = sm5_get_input_var(c, reg);
      if (!var)
         return nir_imm_ivec4(b, 0, 0, 0, 0);
      varying = nir_load_var(b, var);
      if (mask == d->mask)
         return varying;
   }

   nir_def *zero = nir_imm_int(b, 0);
   nir_def *ch[4] = { zero, zero, zero, zero };
   u_foreach_bit(k, mask)
      ch[k] = nir_channel(b, varying, k);

   u_foreach_bit(k, d->mask & ~mask) {
      enum sm5_sysval_name sv = d->comp_sysval[k];
      if (sv == SM5_NAME_RENDER_TARGET_ARRAY_INDEX)
         ch[k] = sm5_load_flat_input(c, &c->fs_layer, VARYING_SLOT_LAYER,
                                     "layer", reg);
      else if (sv == SM5_NAME_VIEWPORT_ARRAY_INDEX)
         ch[k] = sm5_load_flat_input(c, &c->fs_viewport, VARYING_SLOT_VIEWPORT,
                                     "viewport", reg);
      else if (sm5_sysval_is_generated(sv))
         ch[k] = sm5_load_generated(c, sv);
   }

   if (c->stage == MESA_SHADER_FRAGMENT && sm5_io_has_clip_cull(d)) {
      sm5_ensure_clip_maps(c);
      nir_def *dist[2] = { NULL, NULL };
      for (unsigned i = 0; i < c->num_in_clip + c->num_in_cull; ++i) {
         if (c->in_clip_map[i].reg != reg)
            continue;
         unsigned slot = i / 4;
         if (!dist[slot])
            dist[slot] = nir_load_var(b, c->clip_dist_in_var[slot]);
         ch[c->in_clip_map[i].comp] = nir_channel(b, dist[slot], i % 4);
      }
   }
   return nir_vec(b, ch, 4);
}

static nir_def *
sm5_load_src(struct sm5_ctx *c, const struct sm5_operand *op, bool is_int)
{
   nir_builder *b = &c->b;
   nir_def *raw = NULL;

   switch (op->type) {
   case SM5_OPERAND_TEMP: {
      uint32_t reg = op->idx[0].imm;
      sm5_ensure_temp_count(c, reg + 1);
      if (c->failed)
         return nir_imm_ivec4(b, 0, 0, 0, 0);
      raw = nir_load_var(b, c->temps[reg]);
      break;
   }
   case SM5_OPERAND_INDEXABLE_TEMP: {
      uint32_t slot = op->idx[0].imm;
      if (slot >= SM5_MAX_IDX_TEMPS || !c->idx_temps[slot] ||
          c->idx_temp_count[slot] == 0u) {
         sm5_fail(c, "undeclared indexable temp");
         return nir_imm_ivec4(b, 0, 0, 0, 0);
      }
      uint32_t cnt = c->idx_temp_count[slot];
      nir_def *elem = sm5_eval_index(c, &op->idx[1]);
      nir_def *oob = nir_uge_imm(b, elem, cnt);
      nir_def *clamped = nir_umin(b, elem, nir_imm_int(b, (int32_t)(cnt - 1u)));
      nir_deref_instr *deref = nir_build_deref_array(
         b, nir_build_deref_var(b, c->idx_temps[slot]), clamped);
      raw = nir_bcsel(b, oob, nir_imm_ivec4(b, 0, 0, 0, 0),
                      nir_load_deref(b, deref));
      break;
   }
   case SM5_OPERAND_IMMEDIATE32: {
      raw = nir_imm_ivec4(b, (int32_t)op->imm32[0], (int32_t)op->imm32[1],
                          (int32_t)op->imm32[2], (int32_t)op->imm32[3]);
      /* Immediates do not swizzle, only modifiers apply if present. */
      struct sm5_operand id = *op;
      id.swizzle[0] = 0;
      id.swizzle[1] = 1;
      id.swizzle[2] = 2;
      id.swizzle[3] = 3;
      return sm5_apply_swizzle_and_mod(b, raw, &id, is_int);
   }
   case SM5_OPERAND_CONSTANT_BUFFER: {
      uint32_t cb_slot = op->idx[0].imm;
      if (cb_slot < AURORA_MAX_CB_SLOTS)
         c->info.cb_mask |= (1u << cb_slot);
      if (cb_slot + 1 > c->nir->info.num_ubos)
         c->nir->info.num_ubos = cb_slot + 1;
      nir_def *slot = nir_imm_int(b, (int32_t)cb_slot);
      nir_def *vec_idx = sm5_eval_index(c, &op->idx[1]);
      nir_def *byte_off = nir_ishl_imm(b, vec_idx, 4);
      raw = nir_load_ubo(b, 4, 32, slot, byte_off,
                         .align_mul = 16, .align_offset = 0,
                         .range_base = 0, .range = ~0u);
      /* D3D11 guarantees out-of-bounds CBV reads return 0 rather than
       * element 0; checking vec_idx against ubo_size >> 4 also prevents
       * large indices from wrapping byte_off back into range. */
      nir_def *ubo_vecs = nir_ushr_imm(b, nir_get_ubo_size(b, 32, slot), 4);
      raw = nir_bcsel(b, nir_ult(b, vec_idx, ubo_vecs), raw,
                      nir_imm_ivec4(b, 0, 0, 0, 0));
      break;
   }
   case SM5_OPERAND_IMMEDIATE_CONSTANT_BUFFER: {
      if (!c->icb_var || c->icb_vec4_count == 0u) {
         sm5_fail(c, "read from undeclared immediate constant buffer");
         return nir_imm_ivec4(b, 0, 0, 0, 0);
      }
      if (!op->idx[0].has_rel) {
         if (op->idx[0].imm < c->icb_vec4_count) {
            const uint32_t *d = &c->icb_data[op->idx[0].imm * 4u];
            raw = nir_imm_ivec4(b, (int32_t)d[0], (int32_t)d[1],
                                (int32_t)d[2], (int32_t)d[3]);
         } else {
            raw = nir_imm_ivec4(b, 0, 0, 0, 0);
         }
      } else {
         nir_def *elem = sm5_eval_index(c, &op->idx[0]);
         nir_def *oob = nir_uge_imm(b, elem, c->icb_vec4_count);
         nir_def *clamped =
            nir_umin(b, elem, nir_imm_int(b, (int32_t)(c->icb_vec4_count - 1u)));
         nir_deref_instr *deref = nir_build_deref_array(
            b, nir_build_deref_var(b, c->icb_var), clamped);
         raw = nir_bcsel(b, oob, nir_imm_ivec4(b, 0, 0, 0, 0),
                         nir_load_deref(b, deref));
      }
      break;
   }
   case SM5_OPERAND_INPUT: {
      if (op->index_dim == 2 && (c->stage == MESA_SHADER_GEOMETRY ||
                                 c->stage == MESA_SHADER_TESS_CTRL ||
                                 c->stage == MESA_SHADER_TESS_EVAL)) {
         nir_def *vtx = sm5_eval_index(c, &op->idx[0]);
         if (!op->idx[1].has_rel) {
            nir_variable *var = sm5_get_input_var(c, op->idx[1].imm);
            if (!var)
               return nir_imm_ivec4(b, 0, 0, 0, 0);
            nir_deref_instr *deref = nir_build_deref_array(
               b, nir_build_deref_var(b, var), vtx);
            raw = nir_load_deref(b, deref);
         } else {
            nir_def *ridx = sm5_eval_index(c, &op->idx[1]);
            raw = nir_imm_ivec4(b, 0, 0, 0, 0);
            for (unsigned r = 0; r < SM5_MAX_IO_REGS; ++r) {
               if (!c->inputs[r].declared && !c->inputs[r].mask)
                  continue;
               nir_variable *var = sm5_get_input_var(c, r);
               if (!var)
                  continue;
               nir_deref_instr *deref = nir_build_deref_array(
                  b, nir_build_deref_var(b, var), vtx);
               nir_def *val = sm5_pad_to_4(b, nir_load_deref(b, deref));
               raw = nir_bcsel(b, nir_ieq_imm(b, ridx, (int32_t)r), val, raw);
            }
         }
         break;
      }
      /* 1D dynamic input indexing (e.g. VS v[r0.x]) */
      if (op->idx[0].has_rel) {
         nir_def *ridx = sm5_eval_index(c, &op->idx[0]);
         raw = nir_imm_ivec4(b, 0, 0, 0, 0);
         for (unsigned r = 0; r < SM5_MAX_IO_REGS; ++r) {
            if (!c->inputs[r].declared && !c->inputs[r].mask)
               continue;
            nir_def *val = sm5_pad_to_4(b, sm5_load_input_register(c, r));
            raw = nir_bcsel(b, nir_ieq_imm(b, ridx, (int32_t)r), val, raw);
         }
         break;
      }
      uint32_t reg = op->idx[0].imm;
      if (reg >= SM5_MAX_IO_REGS) {
         sm5_fail(c, "input register out of range");
         return nir_imm_ivec4(b, 0, 0, 0, 0);
      }
      raw = sm5_load_input_register(c, reg);
      break;
   }
   case SM5_OPERAND_INPUT_CONTROL_POINT: {
      nir_def *cp = sm5_eval_index(c, &op->idx[0]);
      if (!op->idx[1].has_rel) {
         nir_variable *var = sm5_get_input_var(c, op->idx[1].imm);
         if (!var)
            return nir_imm_ivec4(b, 0, 0, 0, 0);
         nir_deref_instr *deref = nir_build_deref_array(
            b, nir_build_deref_var(b, var), cp);
         raw = nir_load_deref(b, deref);
      } else {
         nir_def *ridx = sm5_eval_index(c, &op->idx[1]);
         raw = nir_imm_ivec4(b, 0, 0, 0, 0);
         for (unsigned r = 0; r < SM5_MAX_IO_REGS; ++r) {
            if (!c->inputs[r].declared && !c->inputs[r].mask)
               continue;
            nir_variable *var = sm5_get_input_var(c, r);
            if (!var)
               continue;
            nir_deref_instr *deref = nir_build_deref_array(
               b, nir_build_deref_var(b, var), cp);
            nir_def *val = sm5_pad_to_4(b, nir_load_deref(b, deref));
            raw = nir_bcsel(b, nir_ieq_imm(b, ridx, (int32_t)r), val, raw);
         }
      }
      break;
   }
   case SM5_OPERAND_OUTPUT_CONTROL_POINT: {
      nir_def *cp = sm5_eval_index(c, &op->idx[0]);
      if (!op->idx[1].has_rel) {
         nir_variable *var = sm5_get_output_var_tcs_cp(c, op->idx[1].imm);
         if (!var)
            return nir_imm_ivec4(b, 0, 0, 0, 0);
         nir_deref_instr *deref = nir_build_deref_array(
            b, nir_build_deref_var(b, var), cp);
         raw = nir_load_deref(b, deref);
      } else {
         nir_def *ridx = sm5_eval_index(c, &op->idx[1]);
         raw = nir_imm_ivec4(b, 0, 0, 0, 0);
         for (unsigned r = 0; r < SM5_MAX_IO_REGS; ++r) {
            if (!c->outputs[r].declared && !c->outputs[r].mask)
               continue;
            nir_variable *var = sm5_get_output_var_tcs_cp(c, r);
            if (!var)
               continue;
            nir_deref_instr *deref = nir_build_deref_array(
               b, nir_build_deref_var(b, var), cp);
            nir_def *val = sm5_pad_to_4(b, nir_load_deref(b, deref));
            raw = nir_bcsel(b, nir_ieq_imm(b, ridx, (int32_t)r), val, raw);
         }
      }
      break;
   }
   case SM5_OPERAND_INPUT_PATCH_CONSTANT: {
      if (c->stage == MESA_SHADER_TESS_CTRL) {
         if (!op->idx[0].has_rel) {
            nir_variable *sh = sm5_get_patch_shadow(c, op->idx[0].imm);
            raw = sh ? nir_load_var(b, sh) : nir_imm_ivec4(b, 0, 0, 0, 0);
         } else {
            nir_def *ridx = sm5_eval_index(c, &op->idx[0]);
            raw = nir_imm_ivec4(b, 0, 0, 0, 0);
            for (unsigned r = 0; r < SM5_MAX_IO_REGS; ++r) {
               if (!c->patch_io[r].shadow)
                  continue;
               nir_def *val = nir_load_var(b, c->patch_io[r].shadow);
               raw = nir_bcsel(b, nir_ieq_imm(b, ridx, (int32_t)r), val, raw);
            }
         }
      } else {
         if (!op->idx[0].has_rel) {
            raw = sm5_load_ds_patch_reg(c, op->idx[0].imm);
         } else {
            nir_def *ridx = sm5_eval_index(c, &op->idx[0]);
            raw = nir_imm_ivec4(b, 0, 0, 0, 0);
            for (unsigned r = 0; r < SM5_MAX_IO_REGS; ++r) {
               if (!c->patch_io[r].declared && !c->patch_io[r].mask)
                  continue;
               nir_def *val = sm5_load_ds_patch_reg(c, r);
               raw = nir_bcsel(b, nir_ieq_imm(b, ridx, (int32_t)r), val, raw);
            }
         }
      }
      break;
   }
   case SM5_OPERAND_INPUT_DOMAIN_POINT:
      raw = nir_load_tess_coord(b);
      break;
   case SM5_OPERAND_OUTPUT_CONTROL_POINT_ID:
   case SM5_OPERAND_INPUT_GS_INSTANCE_ID:
      raw = nir_load_invocation_id(b);
      break;
   case SM5_OPERAND_INPUT_FORK_INSTANCE_ID:
   case SM5_OPERAND_INPUT_JOIN_INSTANCE_ID:
      raw = c->hs_inst_id_var ? nir_load_var(b, c->hs_inst_id_var)
                              : nir_imm_int(b, 0);
      break;
   case SM5_OPERAND_INPUT_PRIMITIVEID:
      raw = sm5_load_generated(c, SM5_NAME_PRIMITIVE_ID);
      break;
   case SM5_OPERAND_INPUT_COVERAGE_MASK:
      raw = nir_load_sample_mask_in(b);
      break;
   case SM5_OPERAND_INPUT_THREAD_ID:
      raw = nir_load_global_invocation_id(b, 32);
      break;
   case SM5_OPERAND_INPUT_THREAD_GROUP_ID:
      raw = nir_load_workgroup_id(b);
      break;
   case SM5_OPERAND_INPUT_THREAD_ID_IN_GROUP:
      raw = nir_load_local_invocation_id(b);
      break;
   case SM5_OPERAND_INPUT_THREAD_ID_IN_GROUP_FLATTENED:
      raw = nir_load_local_invocation_index(b);
      break;
   default:
      sm5_fail(c, "unsupported source operand type");
      return nir_imm_ivec4(b, 0, 0, 0, 0);
   }

   return sm5_apply_swizzle_and_mod(b, raw, op, is_int);
}

static void
sm5_store_dst(struct sm5_ctx *c, const struct sm5_operand *op, nir_def *val,
              bool saturate)
{
   nir_builder *b = &c->b;

   if (op->type == SM5_OPERAND_NULL)
      return;

   nir_def *v4 = sm5_pad_to_4(b, val);
   if (saturate)
      v4 = nir_fsat(b, v4);

   uint8_t mask = op->write_mask ? op->write_mask : 0xfu;

   switch (op->type) {
   case SM5_OPERAND_TEMP: {
      uint32_t reg = op->idx[0].imm;
      sm5_ensure_temp_count(c, reg + 1);
      if (c->failed)
         return;
      nir_store_var(b, c->temps[reg], v4, mask);
      break;
   }
   case SM5_OPERAND_INDEXABLE_TEMP: {
      uint32_t slot = op->idx[0].imm;
      if (slot >= SM5_MAX_IDX_TEMPS || !c->idx_temps[slot] ||
          c->idx_temp_count[slot] == 0u) {
         sm5_fail(c, "store to undeclared indexable temp");
         return;
      }
      uint32_t cnt = c->idx_temp_count[slot];
      nir_def *elem = sm5_eval_index(c, &op->idx[1]);
      nir_push_if(b, nir_ult_imm(b, elem, cnt));
      nir_deref_instr *deref = nir_build_deref_array(
         b, nir_build_deref_var(b, c->idx_temps[slot]), elem);
      nir_store_deref(b, deref, v4, mask);
      nir_pop_if(b, NULL);
      break;
   }
   case SM5_OPERAND_OUTPUT: {
      bool is_hs_patch = (c->stage == MESA_SHADER_TESS_CTRL &&
                          (c->hs_phase == SM5_HS_PHASE_FORK ||
                           c->hs_phase == SM5_HS_PHASE_JOIN));
      if (is_hs_patch) {
         if (!op->idx[0].has_rel) {
            nir_variable *sh = sm5_get_patch_shadow(c, op->idx[0].imm);
            if (!sh)
               return;
            nir_store_var(b, sh, v4, mask);
         } else {
            nir_def *ridx = sm5_eval_index(c, &op->idx[0]);
            for (unsigned r = 0; r < SM5_MAX_IO_REGS; ++r) {
               if (!c->patch_io[r].declared && !c->patch_io[r].mask)
                  continue;
               nir_variable *sh = sm5_get_patch_shadow(c, r);
               if (!sh)
                  continue;
               nir_push_if(b, nir_ieq_imm(b, ridx, (int32_t)r));
               nir_store_var(b, sh, v4, mask);
               nir_pop_if(b, NULL);
            }
         }
         break;
      }
      if (!op->idx[0].has_rel) {
         uint32_t reg = op->idx[0].imm;
         nir_variable *shadow = sm5_get_output_shadow(c, reg);
         if (!shadow)
            return;
         nir_store_var(b, shadow, v4, mask);
      } else {
         nir_def *ridx = sm5_eval_index(c, &op->idx[0]);
         for (unsigned r = 0; r < SM5_MAX_IO_REGS; ++r) {
            if (!c->outputs[r].declared && !c->outputs[r].mask)
               continue;
            nir_variable *shadow = sm5_get_output_shadow(c, r);
            if (!shadow)
               continue;
            nir_push_if(b, nir_ieq_imm(b, ridx, (int32_t)r));
            nir_store_var(b, shadow, v4, mask);
            nir_pop_if(b, NULL);
         }
      }
      break;
   }
   case SM5_OPERAND_OUTPUT_DEPTH:
   case SM5_OPERAND_OUTPUT_DEPTH_GREATER_EQUAL:
   case SM5_OPERAND_OUTPUT_DEPTH_LESS_EQUAL: {
      if (!c->odepth_shadow) {
         c->odepth_shadow =
            nir_local_variable_create(c->b.impl, glsl_float_type(), "oDepth_tmp");
         c->odepth_var =
            nir_variable_create(c->nir, nir_var_shader_out, glsl_float_type(), "oDepth");
         c->odepth_var->data.location = FRAG_RESULT_DEPTH;
         if (op->type == SM5_OPERAND_OUTPUT_DEPTH_GREATER_EQUAL)
            c->nir->info.fs.depth_layout = FRAG_DEPTH_LAYOUT_GREATER;
         else if (op->type == SM5_OPERAND_OUTPUT_DEPTH_LESS_EQUAL)
            c->nir->info.fs.depth_layout = FRAG_DEPTH_LAYOUT_LESS;
         else
            c->nir->info.fs.depth_layout = FRAG_DEPTH_LAYOUT_ANY;
      }
      nir_store_var(b, c->odepth_shadow, nir_channel(b, v4, 0), 0x1);
      break;
   }
   case SM5_OPERAND_OUTPUT_COVERAGE_MASK: {
      if (!c->omask_shadow) {
         c->omask_shadow =
            nir_local_variable_create(c->b.impl, glsl_uint_type(), "oMask_tmp");
         c->omask_var =
            nir_variable_create(c->nir, nir_var_shader_out, glsl_uint_type(), "oMask");
         c->omask_var->data.location = FRAG_RESULT_SAMPLE_MASK;
      }
      nir_store_var(b, c->omask_shadow, nir_channel(b, v4, 0), 0x1);
      break;
   }
   case SM5_OPERAND_OUTPUT_STENCIL_REF: {
      if (!c->ostencil_shadow) {
         c->ostencil_shadow =
            nir_local_variable_create(c->b.impl, glsl_uint_type(), "oStencil_tmp");
         c->ostencil_var =
            nir_variable_create(c->nir, nir_var_shader_out, glsl_uint_type(), "oStencil");
         c->ostencil_var->data.location = FRAG_RESULT_STENCIL;
      }
      nir_store_var(b, c->ostencil_shadow, nir_channel(b, v4, 0), 0x1);
      break;
   }
   default:
      sm5_fail(c, "unsupported destination operand type");
      break;
   }
}

static enum glsl_sampler_dim
sm5_dim_to_glsl(enum sm5_resource_dim dim, bool *is_array)
{
   *is_array = false;
   switch (dim) {
   case SM5_DIM_BUFFER:
      return GLSL_SAMPLER_DIM_BUF;
   case SM5_DIM_TEXTURE1D:
      return GLSL_SAMPLER_DIM_1D;
   case SM5_DIM_TEXTURE1DARRAY:
      *is_array = true;
      return GLSL_SAMPLER_DIM_1D;
   case SM5_DIM_TEXTURE2D:
      return GLSL_SAMPLER_DIM_2D;
   case SM5_DIM_TEXTURE2DARRAY:
      *is_array = true;
      return GLSL_SAMPLER_DIM_2D;
   case SM5_DIM_TEXTURE2DMS:
      return GLSL_SAMPLER_DIM_MS;
   case SM5_DIM_TEXTURE2DMSARRAY:
      *is_array = true;
      return GLSL_SAMPLER_DIM_MS;
   case SM5_DIM_TEXTURE3D:
      return GLSL_SAMPLER_DIM_3D;
   case SM5_DIM_TEXTURECUBE:
      return GLSL_SAMPLER_DIM_CUBE;
   case SM5_DIM_TEXTURECUBEARRAY:
      *is_array = true;
      return GLSL_SAMPLER_DIM_CUBE;
   default:
      return GLSL_SAMPLER_DIM_2D;
   }
}

static unsigned
sm5_coord_components(enum glsl_sampler_dim dim, bool is_array)
{
   unsigned base = 2;
   switch (dim) {
   case GLSL_SAMPLER_DIM_1D:
   case GLSL_SAMPLER_DIM_BUF:
      base = 1;
      break;
   case GLSL_SAMPLER_DIM_2D:
   case GLSL_SAMPLER_DIM_MS:
      base = 2;
      break;
   case GLSL_SAMPLER_DIM_3D:
   case GLSL_SAMPLER_DIM_CUBE:
      base = 3;
      break;
   default:
      base = 2;
      break;
   }
   return base + (is_array ? 1u : 0u);
}

static nir_alu_type
sm5_ret_to_nir_type(enum sm5_return_type rt)
{
   switch (rt) {
   case SM5_RET_SINT:
      return nir_type_int32;
   case SM5_RET_UINT:
      return nir_type_uint32;
   default:
      return nir_type_float32;
   }
}

static nir_def *
sm5_apply_res_swizzle(nir_builder *b, nir_def *val,
                      const struct sm5_operand *res_op)
{
   nir_def *v4 = sm5_pad_to_4(b, val);
   if (res_op->num_comps == SM5_COMP_4 &&
       (res_op->sel_mode == SM5_SEL_SWIZZLE ||
        res_op->sel_mode == SM5_SEL_SELECT1)) {
      unsigned sw[4] = { res_op->swizzle[0], res_op->swizzle[1],
                         res_op->swizzle[2], res_op->swizzle[3] };
      return nir_swizzle(b, v4, sw, 4);
   }
   return v4;
}

static void
sm5_emit_tex(struct sm5_ctx *c, enum sm5_opcode opcode,
             bool has_offset, const int offset[3],
             const struct sm5_operand *dst,
             const struct sm5_operand *coord_op,
             const struct sm5_operand *res_op,
             const struct sm5_operand *samp_op,
             const struct sm5_operand *extra0,
             const struct sm5_operand *extra1)
{
   nir_builder *b = &c->b;
   uint32_t t_slot = res_op->idx[0].imm;
   if (t_slot >= AURORA_MAX_SRV_SLOTS) {
      sm5_fail(c, "texture slot out of range");
      return;
   }
   struct sm5_res_decl *r = &c->srvs[t_slot];
   bool is_array = false;
   enum glsl_sampler_dim dim = sm5_dim_to_glsl(r->declared ? r->dim : SM5_DIM_TEXTURE2D, &is_array);
   unsigned coord_comps = sm5_coord_components(dim, is_array);

   nir_texop texop = nir_texop_tex;
   bool is_shadow = false;
   bool is_ld = false;
   bool is_gather = false;

   switch (opcode) {
   case SM5_OP_SAMPLE:
      texop = nir_texop_tex;
      break;
   case SM5_OP_SAMPLE_L:
      texop = nir_texop_txl;
      break;
   case SM5_OP_SAMPLE_B:
      texop = nir_texop_txb;
      break;
   case SM5_OP_SAMPLE_D:
      texop = nir_texop_txd;
      break;
   case SM5_OP_SAMPLE_C:
      texop = nir_texop_tex;
      is_shadow = true;
      break;
   case SM5_OP_SAMPLE_C_LZ:
      texop = nir_texop_txl;
      is_shadow = true;
      break;
   case SM5_OP_LD:
      texop = nir_texop_txf;
      is_ld = true;
      break;
   case SM5_OP_LD_MS:
      texop = nir_texop_txf_ms;
      is_ld = true;
      break;
   case SM5_OP_GATHER4:
   case SM5_OP_GATHER4_PO:
      texop = nir_texop_tg4;
      is_gather = true;
      break;
   case SM5_OP_GATHER4_C:
   case SM5_OP_GATHER4_PO_C:
      texop = nir_texop_tg4;
      is_gather = true;
      is_shadow = true;
      break;
   case SM5_OP_LOD:
      texop = nir_texop_lod;
      break;
   default:
      sm5_fail(c, "unexpected texture opcode");
      return;
   }

   /* Count tex sources */
   nir_tex_src srcs[8];
   unsigned nsrc = 0;

   nir_def *coord4 = sm5_load_src(c, coord_op, is_ld);
   nir_def *coord = nir_trim_vector(b, coord4, coord_comps);
   srcs[nsrc++] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);

   if (opcode == SM5_OP_LD && dim != GLSL_SAMPLER_DIM_BUF) {
      /* D3D11 ld places mip level in coord.w (or coord.y for 1D, coord.z for 2D?
       * Spec: ld srcAddress always puts mip level in .w for 1D/2D/3D/arrays;
       * buffer has no mip level). */
      nir_def *lod = nir_channel(b, coord4, 3);
      srcs[nsrc++] = nir_tex_src_for_ssa(nir_tex_src_lod, lod);
   } else if (opcode == SM5_OP_LD_MS) {
      nir_def *ms_idx = nir_channel(b, sm5_load_src(c, extra0, true), 0);
      srcs[nsrc++] = nir_tex_src_for_ssa(nir_tex_src_ms_index, ms_idx);
   } else if (opcode == SM5_OP_SAMPLE_L) {
      nir_def *lod = nir_channel(b, sm5_load_src(c, extra0, false), 0);
      srcs[nsrc++] = nir_tex_src_for_ssa(nir_tex_src_lod, lod);
   } else if (opcode == SM5_OP_SAMPLE_B) {
      nir_def *bias = nir_channel(b, sm5_load_src(c, extra0, false), 0);
      srcs[nsrc++] = nir_tex_src_for_ssa(nir_tex_src_bias, bias);
   } else if (opcode == SM5_OP_SAMPLE_D) {
      unsigned grad_comps = coord_comps - (is_array ? 1u : 0u);
      nir_def *ddx = nir_trim_vector(b, sm5_load_src(c, extra0, false), grad_comps);
      nir_def *ddy = nir_trim_vector(b, sm5_load_src(c, extra1, false), grad_comps);
      srcs[nsrc++] = nir_tex_src_for_ssa(nir_tex_src_ddx, ddx);
      srcs[nsrc++] = nir_tex_src_for_ssa(nir_tex_src_ddy, ddy);
   } else if (opcode == SM5_OP_SAMPLE_C || opcode == SM5_OP_SAMPLE_C_LZ) {
      nir_def *ref = nir_channel(b, sm5_load_src(c, extra0, false), 0);
      srcs[nsrc++] = nir_tex_src_for_ssa(nir_tex_src_comparator, ref);
      if (opcode == SM5_OP_SAMPLE_C_LZ)
         srcs[nsrc++] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float(b, 0.0f));
   } else if (opcode == SM5_OP_GATHER4_C) {
      nir_def *ref = nir_channel(b, sm5_load_src(c, extra0, false), 0);
      srcs[nsrc++] = nir_tex_src_for_ssa(nir_tex_src_comparator, ref);
   } else if (opcode == SM5_OP_GATHER4_PO) {
      nir_def *po = nir_trim_vector(b, sm5_load_src(c, extra0, true), 2);
      srcs[nsrc++] = nir_tex_src_for_ssa(nir_tex_src_offset, po);
   } else if (opcode == SM5_OP_GATHER4_PO_C) {
      nir_def *po = nir_trim_vector(b, sm5_load_src(c, extra0, true), 2);
      nir_def *ref = nir_channel(b, sm5_load_src(c, extra1, false), 0);
      srcs[nsrc++] = nir_tex_src_for_ssa(nir_tex_src_offset, po);
      srcs[nsrc++] = nir_tex_src_for_ssa(nir_tex_src_comparator, ref);
   }

   if (has_offset && opcode != SM5_OP_GATHER4_PO && opcode != SM5_OP_GATHER4_PO_C) {
      unsigned off_comps = coord_comps - (is_array ? 1u : 0u);
      nir_const_value cv[3];
      for (unsigned i = 0; i < off_comps && i < 3; ++i)
         cv[i] = nir_const_value_for_int(offset[i], 32);
      nir_def *off_def = nir_build_imm(b, off_comps, 32, cv);
      srcs[nsrc++] = nir_tex_src_for_ssa(nir_tex_src_offset, off_def);
   }

   nir_tex_instr *tex = nir_tex_instr_create(c->nir, nsrc);
   tex->op = texop;
   tex->sampler_dim = dim;
   tex->is_array = is_array;
   tex->is_shadow = is_shadow;
   tex->coord_components = coord_comps;
   tex->texture_index = t_slot;
   tex->sampler_index = samp_op ? samp_op->idx[0].imm : 0u;
   tex->dest_type = is_shadow ? nir_type_float32
                              : sm5_ret_to_nir_type(r->declared ? r->ret_type[0] : SM5_RET_FLOAT);
   if (is_gather) {
      /* Component to gather is encoded in the sampler operand's select1/swizzle[0]. */
      tex->component = samp_op ? samp_op->swizzle[0] : 0u;
   }
   for (unsigned i = 0; i < nsrc; ++i)
      tex->src[i] = srcs[i];

   unsigned dest_comps = (is_shadow && !is_gather) ? 1u
                       : (opcode == SM5_OP_LOD) ? 2u
                       : 4u;
   nir_def_init(&tex->instr, &tex->def, dest_comps, 32);
   nir_builder_instr_insert(b, &tex->instr);

   BITSET_SET(c->nir->info.textures_used, t_slot);
   if (samp_op) {
      uint32_t s_slot = samp_op->idx[0].imm;
      BITSET_SET(c->nir->info.samplers_used, s_slot);
      if (s_slot < 32u)
         c->info.sampler_mask |= (1u << s_slot);
   }

   nir_def *res = sm5_apply_res_swizzle(b, &tex->def, res_op);
   sm5_store_dst(c, dst, res, false);
}

static void
sm5_emit_resinfo(struct sm5_ctx *c, uint32_t tok0,
                 const struct sm5_operand *dst,
                 const struct sm5_operand *lod_op,
                 const struct sm5_operand *res_op)
{
   nir_builder *b = &c->b;
   nir_def *zero = nir_imm_int(b, 0);
   bool is_uav = (res_op->type == SM5_OPERAND_UNORDERED_ACCESS_VIEW);
   bool is_array = false;
   enum glsl_sampler_dim dim = GLSL_SAMPLER_DIM_2D;
   unsigned size_comps = 2;
   nir_def *sz_def = NULL;
   nir_def *lvl_def = nir_imm_int(b, 1);

   if (is_uav) {
      uint32_t u = res_op->idx[0].imm;
      if (u >= AURORA_MAX_UAV_SLOTS) {
         sm5_fail(c, "resinfo UAV slot out of range");
         return;
      }
      struct sm5_res_decl *d = &c->uavs[u];
      dim = sm5_dim_to_glsl(d->declared ? d->dim : SM5_DIM_TEXTURE2D, &is_array);
      size_comps = (dim == GLSL_SAMPLER_DIM_CUBE) ? (is_array ? 3u : 2u)
                                                  : sm5_coord_components(dim, is_array);
      if (u + 1u > c->nir->info.num_images)
         c->nir->info.num_images = u + 1u;
      BITSET_SET(c->nir->info.images_used, u);
      sz_def = nir_image_size(b, size_comps, 32, nir_imm_int(b, (int32_t)u),
                              nir_imm_int(b, 0),
                              .image_dim = dim, .image_array = is_array);
      /* UAVs have only mip 0; any non-zero mip returns (0,0,0,1). */
      nir_def *lod = nir_channel(b, sm5_load_src(c, lod_op, true), 0);
      nir_def *oob = nir_ine_imm(b, lod, 0);
      nir_def *zero_v = nir_replicate(b, zero, size_comps);
      sz_def = nir_bcsel(b, oob, zero_v, sz_def);
   } else {
      uint32_t t_slot = res_op->idx[0].imm;
      if (t_slot >= AURORA_MAX_SRV_SLOTS) {
         sm5_fail(c, "resinfo texture slot out of range");
         return;
      }
      struct sm5_res_decl *r = &c->srvs[t_slot];
      dim = sm5_dim_to_glsl(r->declared ? r->dim : SM5_DIM_TEXTURE2D, &is_array);
      size_comps = (dim == GLSL_SAMPLER_DIM_CUBE) ? (is_array ? 3u : 2u)
                                                  : sm5_coord_components(dim, is_array);

      bool has_lod = (dim != GLSL_SAMPLER_DIM_BUF && dim != GLSL_SAMPLER_DIM_MS);
      nir_def *lod = has_lod ? nir_channel(b, sm5_load_src(c, lod_op, true), 0) : NULL;

      nir_tex_instr *txs = nir_tex_instr_create(c->nir, has_lod ? 1 : 0);
      txs->op = nir_texop_txs;
      txs->sampler_dim = dim;
      txs->is_array = is_array;
      txs->texture_index = t_slot;
      txs->dest_type = nir_type_int32;
      if (has_lod)
         txs->src[0] = nir_tex_src_for_ssa(nir_tex_src_lod, lod);
      nir_def_init(&txs->instr, &txs->def, size_comps, 32);
      nir_builder_instr_insert(b, &txs->instr);
      sz_def = &txs->def;

      if (has_lod) {
         nir_tex_instr *lvl = nir_tex_instr_create(c->nir, 0);
         lvl->op = nir_texop_query_levels;
         lvl->sampler_dim = dim;
         lvl->is_array = is_array;
         lvl->texture_index = t_slot;
         lvl->dest_type = nir_type_int32;
         nir_def_init(&lvl->instr, &lvl->def, 1, 32);
         nir_builder_instr_insert(b, &lvl->instr);
         lvl_def = &lvl->def;
         /* D3D11: out-of-range mip returns 0 for dimensions, actual mip count in .w. */
         nir_def *oob = nir_uge(b, lod, lvl_def);
         sz_def = nir_bcsel(b, oob, nir_replicate(b, zero, size_comps), sz_def);
      }

      BITSET_SET(c->nir->info.textures_used, t_slot);
   }

   nir_def *ch[4] = {
      nir_channel(b, sz_def, 0),
      size_comps > 1 ? nir_channel(b, sz_def, 1) : zero,
      size_comps > 2 ? nir_channel(b, sz_def, 2) : zero,
      lvl_def,
   };
   nir_def *out = nir_vec(b, ch, 4);

   enum sm5_resinfo_ret_type rt = sm5_decode_resinfo_ret(tok0);
   if (rt == SM5_RESINFO_FLOAT) {
      out = nir_u2f32(b, out);
   } else if (rt == SM5_RESINFO_RCPFLOAT) {
      nir_def *zero_f = nir_imm_float(b, 0.0f);
      nir_def *rcp_ch[4];
      for (unsigned k = 0; k < 3; ++k) {
         if (k < size_comps) {
            nir_def *fk = nir_u2f32(b, ch[k]);
            rcp_ch[k] = nir_bcsel(b, nir_ieq_imm(b, ch[k], 0), zero_f,
                                  nir_frcp(b, fk));
         } else {
            rcp_ch[k] = zero_f;
         }
      }
      rcp_ch[3] = nir_u2f32(b, ch[3]);
      out = nir_vec(b, rcp_ch, 4);
   }

   sm5_store_dst(c, dst, sm5_apply_res_swizzle(b, out, res_op), false);
}

static bool
sm5_alloc_ssbo_slot(struct sm5_ctx *c, enum aurora_sm5_ssbo_kind kind,
                    uint32_t d3d_slot, uint32_t *ssbo_out)
{
   for (uint32_t i = 0; i < c->info.ssbo_count; ++i) {
      if (c->info.ssbo_map[i].kind == (uint8_t)kind &&
          c->info.ssbo_map[i].slot == (uint8_t)d3d_slot) {
         *ssbo_out = i;
         return true;
      }
   }
   if (c->info.ssbo_count >= AURORA_MAX_SSBOS) {
      sm5_fail(c, "shader uses more than 32 SSBO bindings");
      return false;
   }
   uint32_t idx = c->info.ssbo_count++;
   c->info.ssbo_map[idx].kind = (uint8_t)kind;
   c->info.ssbo_map[idx].slot = (uint8_t)d3d_slot;
   if (idx + 1u > c->nir->info.num_ssbos)
      c->nir->info.num_ssbos = idx + 1u;
   *ssbo_out = idx;
   return true;
}

static bool
sm5_ssbo_index(struct sm5_ctx *c, const struct sm5_operand *op, uint32_t *ssbo_out,
               uint32_t *stride_out)
{
   if (op->type == SM5_OPERAND_UNORDERED_ACCESS_VIEW) {
      uint32_t u = op->idx[0].imm;
      if (u >= AURORA_MAX_UAV_SLOTS) {
         sm5_fail(c, "UAV slot out of range");
         return false;
      }
      if (!c->uavs[u].is_raw && !c->uavs[u].is_structured)
         return false;
      if (!sm5_alloc_ssbo_slot(c, AURORA_SSBO_KIND_UAV, u, ssbo_out))
         return false;
      if (stride_out)
         *stride_out = c->uavs[u].stride;
      return true;
   }
   if (op->type == SM5_OPERAND_RESOURCE) {
      uint32_t t = op->idx[0].imm;
      if (t >= AURORA_MAX_SRV_SLOTS)
         return false;
      if (!c->srvs[t].is_raw && !c->srvs[t].is_structured)
         return false;
      if (!sm5_alloc_ssbo_slot(c, AURORA_SSBO_KIND_SRV, t, ssbo_out))
         return false;
      if (stride_out)
         *stride_out = c->srvs[t].stride;
      return true;
   }
   return false;
}

static void
sm5_emit_raw_struct_load(struct sm5_ctx *c, bool is_structured,
                         const struct sm5_operand *dst,
                         const struct sm5_operand *addr_op,
                         const struct sm5_operand *off_op,
                         const struct sm5_operand *src_op)
{
   nir_builder *b = &c->b;
   nir_def *byte_off = NULL;
   uint8_t dmask = dst->write_mask ? dst->write_mask : 0xfu;
   uint32_t comps = 0;
   if (src_op->num_comps == SM5_COMP_4 &&
       (src_op->sel_mode == SM5_SEL_SWIZZLE ||
        src_op->sel_mode == SM5_SEL_SELECT1)) {
      for (unsigned k = 0; k < 4; ++k) {
         if (dmask & (1u << k))
            comps = MAX2(comps, (uint32_t)src_op->swizzle[k] + 1u);
      }
   } else {
      comps = util_last_bit(dmask);
   }
   if (comps == 0)
      comps = 1;
   if (comps > 4)
      comps = 4;

   if (src_op->type == SM5_OPERAND_THREAD_GROUP_SHARED_MEMORY) {
      uint32_t g = src_op->idx[0].imm;
      if (g >= SM5_MAX_TGSM || !c->tgsm[g].declared) {
         sm5_fail(c, "undeclared TGSM in load");
         return;
      }
      if (is_structured) {
         nir_def *idx = nir_channel(b, sm5_load_src(c, addr_op, true), 0);
         nir_def *off = nir_channel(b, sm5_load_src(c, off_op, true), 0);
         byte_off = nir_iadd(b, nir_imul_imm(b, idx, (int32_t)c->tgsm[g].stride), off);
      } else {
         byte_off = nir_channel(b, sm5_load_src(c, addr_op, true), 0);
      }
      byte_off = nir_iadd_imm(b, byte_off, (int32_t)c->tgsm[g].offset_bytes);
      nir_def *val = nir_load_shared(b, comps, 32, byte_off, .align_mul = 4);
      sm5_store_dst(c, dst, sm5_apply_res_swizzle(b, val, src_op), false);
      return;
   }

   uint32_t ssbo = 0, stride = 0;
   if (!sm5_ssbo_index(c, src_op, &ssbo, &stride)) {
      sm5_fail(c, "unsupported source operand in ld_raw/ld_structured");
      return;
   }
   nir_def *ssbo_idx = nir_imm_int(b, (int32_t)ssbo);
   nir_def *ssbo_sz = nir_get_ssbo_size(b, 32, ssbo_idx);
   nir_def *in_struct = nir_imm_true(b);
   if (is_structured) {
      nir_def *idx = nir_channel(b, sm5_load_src(c, addr_op, true), 0);
      nir_def *off = nir_channel(b, sm5_load_src(c, off_op, true), 0);
      if (stride == 0u) {
         byte_off = nir_imm_int(b, -1);
         in_struct = nir_imm_false(b);
      } else {
         nir_def *stride_def = nir_imm_int(b, (int32_t)stride);
         nir_def *prod_ok =
            nir_ieq_imm(b, nir_umul_high(b, idx, stride_def), 0);
         nir_def *prod = nir_imul(b, idx, stride_def);
         byte_off = nir_bcsel(b, prod_ok, nir_uadd_sat(b, prod, off),
                              nir_imm_int(b, -1));
         nir_def *end_off =
            nir_uadd_sat(b, off, nir_imm_int(b, (int32_t)(comps * 4u - 1u)));
         in_struct = nir_iand(b, prod_ok, nir_ult(b, end_off, stride_def));
      }
   } else {
      byte_off = nir_channel(b, sm5_load_src(c, addr_op, true), 0);
   }
   nir_def *val = nir_load_ssbo(b, comps, 32, ssbo_idx, byte_off,
                                .align_mul = 4);
   nir_def *max_byte =
      nir_uadd_sat(b, byte_off, nir_imm_int(b, (int32_t)(comps * 4u - 1u)));
   nir_def *in_bounds = nir_iand(b, in_struct, nir_ult(b, max_byte, ssbo_sz));
   val = nir_bcsel(b, in_bounds, val, nir_imm_zero(b, comps, 32));
   sm5_store_dst(c, dst, sm5_apply_res_swizzle(b, val, src_op), false);
}

static void
sm5_emit_raw_struct_store(struct sm5_ctx *c, bool is_structured,
                          const struct sm5_operand *dst_op,
                          const struct sm5_operand *addr_op,
                          const struct sm5_operand *off_op,
                          const struct sm5_operand *val_op)
{
   nir_builder *b = &c->b;
   nir_def *val4 = sm5_load_src(c, val_op, true);
   uint8_t mask = dst_op->write_mask ? dst_op->write_mask : 0xfu;
   unsigned comps = util_last_bit(mask);
   if (comps == 0)
      return;
   nir_def *val = nir_trim_vector(b, val4, comps);

   if (dst_op->type == SM5_OPERAND_THREAD_GROUP_SHARED_MEMORY) {
      uint32_t g = dst_op->idx[0].imm;
      if (g >= SM5_MAX_TGSM || !c->tgsm[g].declared) {
         sm5_fail(c, "undeclared TGSM in store");
         return;
      }
      nir_def *byte_off = NULL;
      if (is_structured) {
         nir_def *idx = nir_channel(b, sm5_load_src(c, addr_op, true), 0);
         nir_def *off = nir_channel(b, sm5_load_src(c, off_op, true), 0);
         byte_off = nir_iadd(b, nir_imul_imm(b, idx, (int32_t)c->tgsm[g].stride), off);
      } else {
         byte_off = nir_channel(b, sm5_load_src(c, addr_op, true), 0);
      }
      byte_off = nir_iadd_imm(b, byte_off, (int32_t)c->tgsm[g].offset_bytes);
      nir_store_shared(b, val, byte_off, .write_mask = mask, .align_mul = 4);
      return;
   }

   uint32_t ssbo = 0, stride = 0;
   if (!sm5_ssbo_index(c, dst_op, &ssbo, &stride)) {
      sm5_fail(c, "unsupported destination in store_raw/store_structured");
      return;
   }
   nir_def *byte_off = NULL;
   if (is_structured) {
      nir_def *idx = nir_channel(b, sm5_load_src(c, addr_op, true), 0);
      nir_def *off = nir_channel(b, sm5_load_src(c, off_op, true), 0);
      if (stride == 0u) {
         byte_off = nir_imm_int(b, -1);
      } else {
         nir_def *stride_def = nir_imm_int(b, (int32_t)stride);
         nir_def *prod_ok =
            nir_ieq_imm(b, nir_umul_high(b, idx, stride_def), 0);
         nir_def *end_off =
            nir_uadd_sat(b, off, nir_imm_int(b, (int32_t)(comps * 4u - 1u)));
         nir_def *ok = nir_iand(b, prod_ok, nir_ult(b, end_off, stride_def));
         byte_off = nir_bcsel(b, ok,
                              nir_uadd_sat(b, nir_imul(b, idx, stride_def), off),
                              nir_imm_int(b, -1));
      }
   } else {
      byte_off = nir_channel(b, sm5_load_src(c, addr_op, true), 0);
   }
   nir_store_ssbo(b, val, nir_imm_int(b, (int32_t)ssbo), byte_off,
                  .write_mask = mask, .align_mul = 4);
   c->nir->info.writes_memory = true;
}

static void
sm5_emit_typed_uav(struct sm5_ctx *c, bool is_store,
                   const struct sm5_operand *op0,
                   const struct sm5_operand *op1,
                   const struct sm5_operand *op2)
{
   nir_builder *b = &c->b;
   const struct sm5_operand *uav_op = is_store ? op0 : op2;
   const struct sm5_operand *coord_op = op1;
   uint32_t u = uav_op->idx[0].imm;
   if (u >= AURORA_MAX_UAV_SLOTS) {
      sm5_fail(c, "typed UAV slot out of range");
      return;
   }
   struct sm5_res_decl *d = &c->uavs[u];
   bool is_array = false;
   enum glsl_sampler_dim dim =
      sm5_dim_to_glsl(d->declared ? d->dim : SM5_DIM_TEXTURE2D, &is_array);
   if (u + 1 > c->nir->info.num_images)
      c->nir->info.num_images = u + 1;
   BITSET_SET(c->nir->info.images_used, u);

   nir_def *coord = sm5_load_src(c, coord_op, true);
   nir_def *idx = nir_imm_int(b, (int32_t)u);
   nir_def *sample = nir_imm_int(b, 0);

   if (!is_store) {
      nir_def *val = nir_image_load(
         b, 4, 32, idx, coord, sample, nir_imm_int(b, 0),
         .image_dim = dim, .image_array = is_array,
         .dest_type = sm5_ret_to_nir_type(d->declared ? d->ret_type[0] : SM5_RET_FLOAT));
      sm5_store_dst(c, op0, sm5_apply_res_swizzle(b, val, uav_op), false);
   } else {
      nir_def *val = sm5_load_src(c, op2, false);
      nir_image_store(
         b, idx, coord, sample, val, nir_imm_int(b, 0),
         .image_dim = dim, .image_array = is_array,
         .src_type = sm5_ret_to_nir_type(d->declared ? d->ret_type[0] : SM5_RET_FLOAT));
      c->nir->info.writes_memory = true;
   }
}

static void
sm5_emit_atomic(struct sm5_ctx *c, enum sm5_opcode opcode, bool has_ret)
{
   nir_builder *b = &c->b;
   struct sm5_operand dst_ret = {0}, target = {0}, addr = {0}, src0 = {0}, src1 = {0};
   bool is_cmp = (opcode == SM5_OP_ATOMIC_CMP_STORE ||
                  opcode == SM5_OP_IMM_ATOMIC_CMP_EXCH);

   if (has_ret && !sm5_parse_operand(c, &dst_ret))
      return;
   if (!sm5_parse_operand(c, &target) || !sm5_parse_operand(c, &addr) ||
       !sm5_parse_operand(c, &src0))
      return;
   if (is_cmp && !sm5_parse_operand(c, &src1))
      return;

   nir_atomic_op aop = nir_atomic_op_iadd;
   switch (opcode) {
   case SM5_OP_ATOMIC_IADD:
   case SM5_OP_IMM_ATOMIC_IADD: aop = nir_atomic_op_iadd; break;
   case SM5_OP_ATOMIC_AND:
   case SM5_OP_IMM_ATOMIC_AND:  aop = nir_atomic_op_iand; break;
   case SM5_OP_ATOMIC_OR:
   case SM5_OP_IMM_ATOMIC_OR:   aop = nir_atomic_op_ior;  break;
   case SM5_OP_ATOMIC_XOR:
   case SM5_OP_IMM_ATOMIC_XOR:  aop = nir_atomic_op_ixor; break;
   case SM5_OP_ATOMIC_IMAX:
   case SM5_OP_IMM_ATOMIC_IMAX: aop = nir_atomic_op_imax; break;
   case SM5_OP_ATOMIC_IMIN:
   case SM5_OP_IMM_ATOMIC_IMIN: aop = nir_atomic_op_imin; break;
   case SM5_OP_ATOMIC_UMAX:
   case SM5_OP_IMM_ATOMIC_UMAX: aop = nir_atomic_op_umax; break;
   case SM5_OP_ATOMIC_UMIN:
   case SM5_OP_IMM_ATOMIC_UMIN: aop = nir_atomic_op_umin; break;
   case SM5_OP_IMM_ATOMIC_EXCH: aop = nir_atomic_op_xchg; break;
   case SM5_OP_ATOMIC_CMP_STORE:
   case SM5_OP_IMM_ATOMIC_CMP_EXCH: aop = nir_atomic_op_cmpxchg; break;
   default:
      sm5_fail(c, "unsupported atomic opcode");
      return;
   }

   nir_def *a4 = sm5_load_src(c, &addr, true);
   nir_def *v0 = nir_channel(b, sm5_load_src(c, &src0, true), 0);
   nir_def *v1 = is_cmp ? nir_channel(b, sm5_load_src(c, &src1, true), 0) : NULL;
   nir_def *res = NULL;

   if (target.type == SM5_OPERAND_THREAD_GROUP_SHARED_MEMORY) {
      uint32_t g = target.idx[0].imm;
      if (g >= SM5_MAX_TGSM || !c->tgsm[g].declared) {
         sm5_fail(c, "undeclared TGSM in atomic");
         return;
      }
      nir_def *off = c->tgsm[g].stride
                        ? nir_iadd(b,
                                   nir_imul_imm(b, nir_channel(b, a4, 0),
                                                (int32_t)c->tgsm[g].stride),
                                   nir_channel(b, a4, 1))
                        : nir_channel(b, a4, 0);
      off = nir_iadd_imm(b, off, (int32_t)c->tgsm[g].offset_bytes);
      res = is_cmp ? nir_shared_atomic_swap(b, 32, off, v0, v1, .atomic_op = aop)
                   : nir_shared_atomic(b, 32, off, v0, .atomic_op = aop);
   } else if (target.type == SM5_OPERAND_UNORDERED_ACCESS_VIEW) {
      uint32_t u = target.idx[0].imm;
      if (u >= AURORA_MAX_UAV_SLOTS) {
         sm5_fail(c, "UAV atomic slot out of range");
         return;
      }
      if (c->uavs[u].is_raw || c->uavs[u].is_structured) {
         uint32_t ssbo = 0;
         if (!sm5_alloc_ssbo_slot(c, AURORA_SSBO_KIND_UAV, u, &ssbo))
            return;
         nir_def *off = NULL;
         if (c->uavs[u].is_structured) {
            uint32_t stride = c->uavs[u].stride;
            if (stride == 0u) {
               off = nir_imm_int(b, -1);
            } else {
               nir_def *idx = nir_channel(b, a4, 0);
               nir_def *boff = nir_channel(b, a4, 1);
               nir_def *stride_def = nir_imm_int(b, (int32_t)stride);
               nir_def *prod_ok =
                  nir_ieq_imm(b, nir_umul_high(b, idx, stride_def), 0);
               nir_def *end_off = nir_uadd_sat(b, boff, nir_imm_int(b, 3));
               nir_def *ok =
                  nir_iand(b, prod_ok, nir_ult(b, end_off, stride_def));
               off = nir_bcsel(b, ok,
                               nir_uadd_sat(b, nir_imul(b, idx, stride_def), boff),
                               nir_imm_int(b, -1));
            }
         } else {
            off = nir_channel(b, a4, 0);
         }
         res = is_cmp
                  ? nir_ssbo_atomic_swap(b, 32, nir_imm_int(b, (int32_t)ssbo),
                                         off, v0, v1, .atomic_op = aop)
                  : nir_ssbo_atomic(b, 32, nir_imm_int(b, (int32_t)ssbo),
                                    off, v0, .atomic_op = aop);
      } else {
         bool is_array = false;
         enum glsl_sampler_dim dim = sm5_dim_to_glsl(c->uavs[u].dim, &is_array);
         if (u + 1 > c->nir->info.num_images)
            c->nir->info.num_images = u + 1;
         BITSET_SET(c->nir->info.images_used, u);
         res = is_cmp
                  ? nir_image_atomic_swap(b, 32, nir_imm_int(b, (int32_t)u), a4,
                                          nir_imm_int(b, 0), v0, v1,
                                          .image_dim = dim, .image_array = is_array,
                                          .atomic_op = aop)
                  : nir_image_atomic(b, 32, nir_imm_int(b, (int32_t)u), a4,
                                     nir_imm_int(b, 0), v0,
                                     .image_dim = dim, .image_array = is_array,
                                     .atomic_op = aop);
      }
      c->nir->info.writes_memory = true;
   } else {
      sm5_fail(c, "unsupported target in atomic");
      return;
   }

   if (has_ret && res)
      sm5_store_dst(c, &dst_ret, nir_replicate(b, res, 4), false);
}

static enum mesa_prim
sm5_gs_in_prim_to_mesa(enum sm5_primitive p, uint32_t *verts_out)
{
   switch (p) {
   case SM5_PRIM_POINT:        *verts_out = 1; return MESA_PRIM_POINTS;
   case SM5_PRIM_LINE:         *verts_out = 2; return MESA_PRIM_LINES;
   case SM5_PRIM_TRIANGLE:     *verts_out = 3; return MESA_PRIM_TRIANGLES;
   case SM5_PRIM_LINE_ADJ:     *verts_out = 4; return MESA_PRIM_LINES_ADJACENCY;
   case SM5_PRIM_TRIANGLE_ADJ: *verts_out = 6; return MESA_PRIM_TRIANGLES_ADJACENCY;
   default:
      if (p >= SM5_PRIM_1_CP_PATCH && p <= SM5_PRIM_32_CP_PATCH) {
         *verts_out = (uint32_t)(p - SM5_PRIM_1_CP_PATCH + 1);
         return MESA_PRIM_PATCHES;
      }
      *verts_out = 1;
      return MESA_PRIM_POINTS;
   }
}

static enum mesa_prim
sm5_gs_out_topo_to_mesa(enum sm5_primitive_topology t)
{
   switch (t) {
   case SM5_PRIM_TOPO_POINTLIST:    return MESA_PRIM_POINTS;
   case SM5_PRIM_TOPO_LINELIST:
   case SM5_PRIM_TOPO_LINESTRIP:    return MESA_PRIM_LINE_STRIP;
   case SM5_PRIM_TOPO_TRIANGLELIST:
   case SM5_PRIM_TOPO_TRIANGLESTRIP:
   default:                         return MESA_PRIM_TRIANGLE_STRIP;
   }
}

/* D3D11 standard multisample pattern (1/16 pixel units, centered at 0). */
static nir_def *
sm5_msaa_sample_count(struct sm5_ctx *c, const struct sm5_operand *res_op)
{
   nir_builder *b = &c->b;
   if (res_op->type == SM5_OPERAND_RASTERIZER) {
      /* nir_load_samples_log2_agx gives log2(RT sample count) without forcing
       * per-sample shading! */
      nir_def *log2_s = nir_u2u32(b, nir_load_samples_log2_agx(b));
      return nir_ishl(b, nir_imm_int(b, 1), log2_s);
   }
   uint32_t t_slot = res_op->idx[0].imm;
   if (t_slot >= AURORA_MAX_SRV_SLOTS)
      return nir_imm_int(b, 1);
   struct sm5_res_decl *r = &c->srvs[t_slot];
   bool is_array = false;
   enum glsl_sampler_dim dim =
      sm5_dim_to_glsl(r->declared ? r->dim : SM5_DIM_TEXTURE2D, &is_array);
   if (dim != GLSL_SAMPLER_DIM_MS)
      return nir_imm_int(b, 1);

   nir_tex_instr *tex = nir_tex_instr_create(c->nir, 0);
   tex->op = nir_texop_texture_samples;
   tex->sampler_dim = dim;
   tex->is_array = is_array;
   tex->texture_index = t_slot;
   tex->dest_type = nir_type_int32;
   nir_def_init(&tex->instr, &tex->def, 1, 32);
   nir_builder_instr_insert(b, &tex->instr);
   BITSET_SET(c->nir->info.textures_used, t_slot);
   return &tex->def;
}

static void
sm5_emit_sample_info(struct sm5_ctx *c, uint32_t tok0,
                     const struct sm5_operand *dst,
                     const struct sm5_operand *src_op)
{
   nir_builder *b = &c->b;
   nir_def *cnt = sm5_msaa_sample_count(c, src_op);
   if (!sm5_decode_sampleinfo_uint(tok0))
      cnt = nir_u2f32(b, cnt);
   nir_def *zero = nir_imm_int(b, 0);
   nir_def *v4 = nir_vec4(b, cnt, zero, zero, zero);
   sm5_store_dst(c, dst, sm5_apply_res_swizzle(b, v4, src_op), false);
}

static void
sm5_emit_sample_pos(struct sm5_ctx *c,
                    const struct sm5_operand *dst,
                    const struct sm5_operand *src_op,
                    const struct sm5_operand *idx_op)
{
   static const int8_t pat2[2][2] = { { 4, 4 }, { -4, -4 } };
   static const int8_t pat4[4][2] = {
      { -2, -6 }, { 6, -2 }, { -6, 2 }, { 2, 6 },
   };
   static const int8_t pat8[8][2] = {
      { 1, -3 }, { -1, 3 }, { 5, 1 }, { -3, -5 },
      { -5, 5 }, { -7, -1 }, { 3, 7 }, { 7, -7 },
   };
   static const int8_t pat16[16][2] = {
      { 1, 1 }, { -1, -3 }, { -3, 2 }, { 4, -1 },
      { -5, -2 }, { 2, 5 }, { 5, 3 }, { 3, -5 },
      { -2, 6 }, { 0, -7 }, { -4, -6 }, { -6, 4 },
      { -8, 0 }, { 7, -4 }, { 6, 7 }, { -7, -8 },
   };

   nir_builder *b = &c->b;
   nir_def *cnt = sm5_msaa_sample_count(c, src_op);
   nir_def *idx = nir_channel(b, sm5_load_src(c, idx_op, true), 0);
   nir_def *zero_f = nir_imm_float(b, 0.0f);

   nir_def *p2x = zero_f, *p2y = zero_f;
   for (unsigned i = 0; i < 2; ++i) {
      nir_def *eq = nir_ieq_imm(b, idx, (int32_t)i);
      p2x = nir_bcsel(b, eq, nir_imm_float(b, pat2[i][0] / 16.0f), p2x);
      p2y = nir_bcsel(b, eq, nir_imm_float(b, pat2[i][1] / 16.0f), p2y);
   }
   nir_def *p4x = zero_f, *p4y = zero_f;
   for (unsigned i = 0; i < 4; ++i) {
      nir_def *eq = nir_ieq_imm(b, idx, (int32_t)i);
      p4x = nir_bcsel(b, eq, nir_imm_float(b, pat4[i][0] / 16.0f), p4x);
      p4y = nir_bcsel(b, eq, nir_imm_float(b, pat4[i][1] / 16.0f), p4y);
   }
   nir_def *p8x = zero_f, *p8y = zero_f;
   for (unsigned i = 0; i < 8; ++i) {
      nir_def *eq = nir_ieq_imm(b, idx, (int32_t)i);
      p8x = nir_bcsel(b, eq, nir_imm_float(b, pat8[i][0] / 16.0f), p8x);
      p8y = nir_bcsel(b, eq, nir_imm_float(b, pat8[i][1] / 16.0f), p8y);
   }
   nir_def *p16x = zero_f, *p16y = zero_f;
   for (unsigned i = 0; i < 16; ++i) {
      nir_def *eq = nir_ieq_imm(b, idx, (int32_t)i);
      p16x = nir_bcsel(b, eq, nir_imm_float(b, pat16[i][0] / 16.0f), p16x);
      p16y = nir_bcsel(b, eq, nir_imm_float(b, pat16[i][1] / 16.0f), p16y);
   }

   nir_def *px = zero_f, *py = zero_f;
   nir_def *is2 = nir_ieq_imm(b, cnt, 2);
   nir_def *is4 = nir_ieq_imm(b, cnt, 4);
   nir_def *is8 = nir_ieq_imm(b, cnt, 8);
   nir_def *is16 = nir_ieq_imm(b, cnt, 16);
   px = nir_bcsel(b, is2, p2x, px);   py = nir_bcsel(b, is2, p2y, py);
   px = nir_bcsel(b, is4, p4x, px);   py = nir_bcsel(b, is4, p4y, py);
   px = nir_bcsel(b, is8, p8x, px);   py = nir_bcsel(b, is8, p8y, py);
   px = nir_bcsel(b, is16, p16x, px); py = nir_bcsel(b, is16, p16y, py);

   nir_def *v4 = nir_vec4(b, px, py, zero_f, zero_f);
   sm5_store_dst(c, dst, sm5_apply_res_swizzle(b, v4, src_op), false);
}

static void
sm5_emit_eval_interp(struct sm5_ctx *c, enum sm5_opcode op,
                     const struct sm5_operand *dst,
                     const struct sm5_operand *in_op,
                     const struct sm5_operand *extra_op)
{
   nir_builder *b = &c->b;
   uint32_t reg = in_op->idx[0].imm;
   if (in_op->type != SM5_OPERAND_INPUT || reg >= SM5_MAX_IO_REGS) {
      sm5_store_dst(c, dst, sm5_load_src(c, in_op, false), false);
      return;
   }
   nir_variable *var = sm5_get_input_var(c, reg);
   if (!var) {
      sm5_store_dst(c, dst, nir_imm_ivec4(b, 0, 0, 0, 0), false);
      return;
   }
   unsigned comps = c->inputs[reg].num_comps ? c->inputs[reg].num_comps : 4u;
   nir_deref_instr *deref = nir_build_deref_var(b, var);
   nir_def *raw = NULL;
   if (op == SM5_OP_EVAL_CENTROID) {
      raw = nir_interp_deref_at_centroid(b, comps, 32, &deref->def);
   } else if (op == SM5_OP_EVAL_SAMPLE_INDEX) {
      nir_def *sidx = nir_channel(b, sm5_load_src(c, extra_op, true), 0);
      raw = nir_interp_deref_at_sample(b, comps, 32, &deref->def, sidx);
   } else {
      /* eval_snapped: 4-bit signed fixed-point offset in 1/16 pixel units. */
      nir_def *o2 = nir_trim_vector(b, sm5_load_src(c, extra_op, true), 2);
      nir_def *sext = nir_ishr_imm(b, nir_ishl_imm(b, o2, 28), 28);
      nir_def *foff = nir_fmul_imm(b, nir_i2f32(b, sext), 1.0f / 16.0f);
      raw = nir_interp_deref_at_offset(b, comps, 32, &deref->def, foff);
   }
   sm5_store_dst(c, dst, sm5_apply_swizzle_and_mod(b, raw, in_op, false), false);
}

static void
sm5_emit_msad(struct sm5_ctx *c,
              const struct sm5_operand *dst,
              const struct sm5_operand *ref_op,
              const struct sm5_operand *src_op,
              const struct sm5_operand *acc_op)
{
   nir_builder *b = &c->b;
   nir_def *ref = sm5_load_src(c, ref_op, true);
   nir_def *src = sm5_load_src(c, src_op, true);
   nir_def *acc = sm5_load_src(c, acc_op, true);
   nir_def *zero = nir_imm_int(b, 0);
   for (unsigned k = 0; k < 4; ++k) {
      nir_def *rb = nir_iand_imm(b, nir_ushr_imm(b, ref, (int)(k * 8u)), 0xff);
      nir_def *sb = nir_iand_imm(b, nir_ushr_imm(b, src, (int)(k * 8u)), 0xff);
      nir_def *diff = nir_iabs(b, nir_isub(b, sb, rb));
      nir_def *term = nir_bcsel(b, nir_ieq_imm(b, rb, 0), zero, diff);
      acc = nir_iadd(b, acc, term);
   }
   sm5_store_dst(c, dst, acc, false);
}

/* =========================================================================
 * Self-contained IEEE-754 Software FP64 ALU (pure u32/u64 integer NIR)
 * ========================================================================= */

static nir_def *
sm5_clz64(nir_builder *b, nir_def *x)
{
   nir_def *lo = nir_unpack_64_2x32_split_x(b, x);
   nir_def *hi = nir_unpack_64_2x32_split_y(b, x);
   nir_def *hi_clz = nir_isub(b, nir_imm_int(b, 31), nir_ufind_msb(b, hi));
   nir_def *lo_clz = nir_isub(b, nir_imm_int(b, 63), nir_ufind_msb(b, lo));
   return nir_bcsel(b, nir_ine_imm(b, hi, 0), hi_clz,
                    nir_bcsel(b, nir_ine_imm(b, lo, 0), lo_clz,
                              nir_imm_int(b, 64)));
}

static void
sm5_umul64_128(nir_builder *b, nir_def *av, nir_def *bv,
               nir_def **hi_out, nir_def **lo_out)
{
   nir_def *a0 = nir_unpack_64_2x32_split_x(b, av);
   nir_def *a1 = nir_unpack_64_2x32_split_y(b, av);
   nir_def *b0 = nir_unpack_64_2x32_split_x(b, bv);
   nir_def *b1 = nir_unpack_64_2x32_split_y(b, bv);
   nir_def *p00 = nir_umul_2x32_64(b, a0, b0);
   nir_def *p01 = nir_umul_2x32_64(b, a0, b1);
   nir_def *p10 = nir_umul_2x32_64(b, a1, b0);
   nir_def *p11 = nir_umul_2x32_64(b, a1, b1);
   nir_def *mask32 = nir_imm_int64(b, 0xffffffffULL);
   nir_def *mid = nir_iadd(b, nir_ushr_imm(b, p00, 32),
                           nir_iadd(b, nir_iand(b, p01, mask32),
                                       nir_iand(b, p10, mask32)));
   *hi_out = nir_iadd(b, p11,
                      nir_iadd(b, nir_ushr_imm(b, p01, 32),
                               nir_iadd(b, nir_ushr_imm(b, p10, 32),
                                           nir_ushr_imm(b, mid, 32))));
   *lo_out = nir_ior(b, nir_iand(b, p00, mask32), nir_ishl_imm(b, mid, 32));
}

static nir_def *
sm5_fp64_isnan(nir_builder *b, nir_def *u)
{
   nir_def *mag = nir_iand(b, u, nir_imm_int64(b, 0x7fffffffffffffffULL));
   return nir_ult(b, nir_imm_int64(b, 0x7ff0000000000000ULL), mag);
}

static nir_def *
sm5_fp64_to_ordered(nir_builder *b, nir_def *u)
{
   nir_def *sign = nir_ine_imm(b, nir_ushr_imm(b, u, 63), 0);
   nir_def *mag = nir_iand(b, u, nir_imm_int64(b, 0x7fffffffffffffffULL));
   return nir_bcsel(b, sign, nir_ineg(b, mag), mag);
}

static nir_def *
sm5_fp64_apply_mod(nir_builder *b, nir_def *u, enum sm5_operand_mod mod)
{
   nir_def *sign_bit = nir_imm_int64(b, 0x8000000000000000ULL);
   nir_def *abs_mask = nir_imm_int64(b, 0x7fffffffffffffffULL);
   switch (mod) {
   case SM5_MOD_NEG:    return nir_ixor(b, u, sign_bit);
   case SM5_MOD_ABS:    return nir_iand(b, u, abs_mask);
   case SM5_MOD_ABSNEG: return nir_ior(b, u, sign_bit);
   default:             return u;
   }
}

static void
sm5_load_src_f64(struct sm5_ctx *c, const struct sm5_operand *op,
                 nir_def *out[2])
{
   nir_builder *b = &c->b;
   if (op->type == SM5_OPERAND_IMMEDIATE64) {
      out[0] = sm5_fp64_apply_mod(b, nir_imm_int64(b, (int64_t)op->imm64[0]), op->mod);
      out[1] = sm5_fp64_apply_mod(b, nir_imm_int64(b, (int64_t)op->imm64[1]), op->mod);
      return;
   }
   struct sm5_operand raw_op = *op;
   raw_op.mod = SM5_MOD_NONE;
   nir_def *v4 = sm5_load_src(c, &raw_op, true);
   nir_def *d0 = nir_pack_64_2x32_split(b, nir_channel(b, v4, 0),
                                        nir_channel(b, v4, 1));
   nir_def *d1 = nir_pack_64_2x32_split(b, nir_channel(b, v4, 2),
                                        nir_channel(b, v4, 3));
   out[0] = sm5_fp64_apply_mod(b, d0, op->mod);
   out[1] = sm5_fp64_apply_mod(b, d1, op->mod);
}

static void
sm5_store_dst_f64(struct sm5_ctx *c, const struct sm5_operand *dst,
                  nir_def *d0, nir_def *d1)
{
   nir_builder *b = &c->b;
   nir_def *v4 = nir_vec4(b,
                          nir_unpack_64_2x32_split_x(b, d0),
                          nir_unpack_64_2x32_split_y(b, d0),
                          nir_unpack_64_2x32_split_x(b, d1),
                          nir_unpack_64_2x32_split_y(b, d1));
   sm5_store_dst(c, dst, v4, false);
}

static void
sm5_store_dst_f64_to_u32(struct sm5_ctx *c, const struct sm5_operand *dst,
                         nir_def *r0, nir_def *r1)
{
   nir_builder *b = &c->b;
   uint8_t mask = dst->write_mask ? dst->write_mask : 0x3u;
   nir_def *ch[4] = { r0, r0, r0, r0 };
   unsigned slot = 0;
   for (unsigned k = 0; k < 4; ++k) {
      if (mask & (1u << k)) {
         ch[k] = (slot == 0) ? r0 : r1;
         slot++;
      }
   }
   sm5_store_dst(c, dst, nir_vec(b, ch, 4), false);
}

static nir_def *
sm5_fp64_round_pack(nir_builder *b, nir_def *sign_bit, nir_def *exp_i32,
                    nir_def *sig53, nir_def *round_up)
{
   nir_def *s = nir_iadd(b, sig53, nir_b2i64(b, round_up));
   nir_def *carry = nir_uge(b, s, nir_imm_int64(b, 1ULL << 53));
   s = nir_bcsel(b, carry, nir_ushr_imm(b, s, 1), s);
   nir_def *e = nir_iadd(b, exp_i32, nir_b2i32(b, carry));

   nir_def *inf = nir_ior(b, sign_bit, nir_imm_int64(b, 0x7ff0000000000000ULL));
   nir_def *zero = sign_bit;
   nir_def *ovf = nir_ige_imm(b, e, 0x7ff);
   nir_def *udf = nir_ile_imm(b, e, 0);
   nir_def *frac = nir_iand(b, s, nir_imm_int64(b, (1ULL << 52) - 1ULL));
   nir_def *packed = nir_ior(b, sign_bit,
                             nir_ior(b, nir_ishl_imm(b, nir_u2u64(b, e), 52), frac));
   return nir_bcsel(b, ovf, inf, nir_bcsel(b, udf, zero, packed));
}

static nir_def *
sm5_fp64_add(nir_builder *b, nir_def *av, nir_def *bv)
{
   nir_def *qnan = nir_imm_int64(b, 0x7ff8000000000000ULL);
   nir_def *abs_mask = nir_imm_int64(b, 0x7fffffffffffffffULL);
   nir_def *inf_bits = nir_imm_int64(b, 0x7ff0000000000000ULL);
   nir_def *sign_mask = nir_imm_int64(b, 0x8000000000000000ULL);

   nir_def *am = nir_iand(b, av, abs_mask);
   nir_def *bm = nir_iand(b, bv, abs_mask);
   nir_def *swap = nir_ult(b, am, bm);
   nir_def *hi = nir_bcsel(b, swap, bv, av);
   nir_def *lo = nir_bcsel(b, swap, av, bv);
   nir_def *hi_m = nir_bcsel(b, swap, bm, am);
   nir_def *lo_m = nir_bcsel(b, swap, am, bm);

   nir_def *hi_sign = nir_iand(b, hi, sign_mask);
   nir_def *lo_sign = nir_iand(b, lo, sign_mask);
   nir_def *diff_sign = nir_ine(b, hi_sign, lo_sign);

   nir_def *ea = nir_u2u32(b, nir_ushr_imm(b, hi_m, 52));
   nir_def *eb = nir_u2u32(b, nir_ushr_imm(b, lo_m, 52));
   nir_def *frac_mask = nir_imm_int64(b, (1ULL << 52) - 1ULL);
   nir_def *imp = nir_imm_int64(b, 1ULL << 52);
   nir_def *ma = nir_bcsel(b, nir_ieq_imm(b, ea, 0), nir_imm_int64(b, 0),
                           nir_ior(b, nir_iand(b, hi_m, frac_mask), imp));
   nir_def *mb = nir_bcsel(b, nir_ieq_imm(b, eb, 0), nir_imm_int64(b, 0),
                           nir_ior(b, nir_iand(b, lo_m, frac_mask), imp));

   /* Shift both significands left by 3 (G, R, S bits -> 56-bit) */
   nir_def *sa = nir_ishl_imm(b, ma, 3);
   nir_def *sb0 = nir_ishl_imm(b, mb, 3);
   nir_def *de = nir_isub(b, ea, eb);
   nir_def *big_shift = nir_uge_imm(b, de, 56);
   nir_def *sh = nir_umin(b, de, nir_imm_int(b, 55));
   nir_def *sb_shifted = nir_ushr(b, sb0, sh);
   nir_def *lost_mask = nir_isub(b, nir_ishl(b, nir_imm_int64(b, 1), sh),
                                 nir_imm_int64(b, 1));
   nir_def *sticky = nir_bcsel(b, big_shift,
                               nir_ine_imm(b, mb, 0),
                               nir_ine_imm(b, nir_iand(b, sb0, lost_mask), 0));
   nir_def *sb = nir_ior(b, nir_bcsel(b, big_shift, nir_imm_int64(b, 0), sb_shifted),
                         nir_b2i64(b, sticky));

   nir_def *sum = nir_bcsel(b, diff_sign, nir_isub(b, sa, sb), nir_iadd(b, sa, sb));
   nir_def *sum_zero = nir_ieq_imm(b, sum, 0);

   /* Normalize so bit 55 is the leading 1 (clz64 == 8). */
   nir_def *lz = sm5_clz64(b, sum);
   nir_def *need_rshift = nir_ilt_imm(b, lz, 8);
   nir_def *rsh = nir_isub(b, nir_imm_int(b, 8), lz);
   nir_def *lsh = nir_isub(b, lz, nir_imm_int(b, 8));

   nir_def *norm_r_sticky = nir_ine_imm(b, nir_iand_imm(b, sum, 1), 0);
   nir_def *norm_r = nir_ior(b, nir_ushr(b, sum, rsh), nir_b2i64(b, norm_r_sticky));
   nir_def *norm_l = nir_ishl(b, sum, lsh);
   nir_def *norm = nir_bcsel(b, need_rshift, norm_r, norm_l);
   nir_def *exp_out = nir_bcsel(b, need_rshift,
                                nir_iadd(b, ea, rsh),
                                nir_isub(b, ea, lsh));

   nir_def *sig53 = nir_ushr_imm(b, norm, 3);
   nir_def *grs = nir_u2u32(b, nir_iand_imm(b, norm, 7));
   nir_def *lsb = nir_ine_imm(b, nir_iand_imm(b, sig53, 1), 0);
   nir_def *round_up = nir_ior(b, nir_ugt_imm(b, grs, 4),
                               nir_iand(b, nir_ieq_imm(b, grs, 4), lsb));
   nir_def *fin = sm5_fp64_round_pack(b, hi_sign, exp_out, sig53, round_up);

   /* Special cases: NaN, Inf, exact zero cancellation */
   nir_def *any_nan = nir_ior(b, sm5_fp64_isnan(b, av), sm5_fp64_isnan(b, bv));
   nir_def *hi_inf = nir_ieq(b, hi_m, inf_bits);
   nir_def *lo_inf = nir_ieq(b, lo_m, inf_bits);
   nir_def *inf_cancel = nir_iand(b, nir_iand(b, hi_inf, lo_inf), diff_sign);
   nir_def *zero_res = nir_bcsel(b, diff_sign, nir_imm_int64(b, 0), hi_sign);
   nir_def *res = nir_bcsel(b, sum_zero, zero_res, fin);
   res = nir_bcsel(b, hi_inf, nir_bcsel(b, inf_cancel, qnan, hi), res);
   return nir_bcsel(b, any_nan, qnan, res);
}

static nir_def *
sm5_fp64_mul(nir_builder *b, nir_def *av, nir_def *bv)
{
   nir_def *qnan = nir_imm_int64(b, 0x7ff8000000000000ULL);
   nir_def *abs_mask = nir_imm_int64(b, 0x7fffffffffffffffULL);
   nir_def *inf_bits = nir_imm_int64(b, 0x7ff0000000000000ULL);
   nir_def *sign_mask = nir_imm_int64(b, 0x8000000000000000ULL);

   nir_def *sign_out = nir_iand(b, nir_ixor(b, av, bv), sign_mask);
   nir_def *am = nir_iand(b, av, abs_mask);
   nir_def *bm = nir_iand(b, bv, abs_mask);
   nir_def *ea = nir_u2u32(b, nir_ushr_imm(b, am, 52));
   nir_def *eb = nir_u2u32(b, nir_ushr_imm(b, bm, 52));

   nir_def *frac_mask = nir_imm_int64(b, (1ULL << 52) - 1ULL);
   nir_def *imp = nir_imm_int64(b, 1ULL << 52);
   nir_def *ma = nir_ior(b, nir_iand(b, am, frac_mask), imp);
   nir_def *mb = nir_ior(b, nir_iand(b, bm, frac_mask), imp);

   nir_def *p_hi = NULL, *p_lo = NULL;
   sm5_umul64_128(b, nir_ishl_imm(b, ma, 11), nir_ishl_imm(b, mb, 11),
                  &p_hi, &p_lo);

   nir_def *bit63 = nir_uge(b, p_hi, sign_mask);
   nir_def *exp_sum = nir_iadd(b, nir_iadd_imm(b, nir_iadd(b, ea, eb), -1023),
                               nir_b2i32(b, bit63));
   nir_def *sig53 = nir_bcsel(b, bit63, nir_ushr_imm(b, p_hi, 11),
                              nir_ushr_imm(b, p_hi, 10));
   nir_def *guard = nir_bcsel(b, bit63,
                              nir_ine_imm(b, nir_iand_imm(b, p_hi, 1u << 10), 0),
                              nir_ine_imm(b, nir_iand_imm(b, p_hi, 1u << 9), 0));
   nir_def *rem = nir_bcsel(b, bit63,
                            nir_ior(b, nir_iand_imm(b, p_hi, 0x3ff), p_lo),
                            nir_ior(b, nir_iand_imm(b, p_hi, 0x1ff), p_lo));
   nir_def *sticky = nir_ine_imm(b, rem, 0);
   nir_def *lsb = nir_ine_imm(b, nir_iand_imm(b, sig53, 1), 0);
   nir_def *round_up = nir_iand(b, guard, nir_ior(b, sticky, lsb));
   nir_def *fin = sm5_fp64_round_pack(b, sign_out, exp_sum, sig53, round_up);

   nir_def *a_zero = nir_ieq_imm(b, ea, 0);
   nir_def *b_zero = nir_ieq_imm(b, eb, 0);
   nir_def *a_inf = nir_ieq(b, am, inf_bits);
   nir_def *b_inf = nir_ieq(b, bm, inf_bits);
   nir_def *any_nan = nir_ior(b, sm5_fp64_isnan(b, av), sm5_fp64_isnan(b, bv));
   nir_def *inf_zero = nir_ior(b, nir_iand(b, a_inf, b_zero),
                               nir_iand(b, b_inf, a_zero));
   nir_def *res = nir_bcsel(b, nir_ior(b, a_zero, b_zero), sign_out, fin);
   res = nir_bcsel(b, nir_ior(b, a_inf, b_inf), nir_ior(b, sign_out, inf_bits), res);
   return nir_bcsel(b, nir_ior(b, any_nan, inf_zero), qnan, res);
}

static nir_def *
sm5_fp64_ftod(nir_builder *b, nir_def *f32)
{
   nir_def *sign = nir_ishl_imm(b, nir_u2u64(b, nir_ushr_imm(b, f32, 31)), 63);
   nir_def *exp = nir_iand_imm(b, nir_ushr_imm(b, f32, 23), 0xff);
   nir_def *frac = nir_iand_imm(b, f32, 0x7fffff);

   nir_def *is_zero = nir_iand(b, nir_ieq_imm(b, exp, 0), nir_ieq_imm(b, frac, 0));
   nir_def *is_sub = nir_iand(b, nir_ieq_imm(b, exp, 0), nir_ine_imm(b, frac, 0));
   nir_def *is_inf_nan = nir_ieq_imm(b, exp, 0xff);

   /* Normal */
   nir_def *e64 = nir_iadd_imm(b, exp, 1023 - 127);
   nir_def *norm = nir_ior(b, sign,
                           nir_ior(b, nir_ishl_imm(b, nir_u2u64(b, e64), 52),
                                      nir_ishl_imm(b, nir_u2u64(b, frac), 29)));
   /* Subnormal */
   nir_def *msb = nir_ufind_msb(b, frac);
   nir_def *sub_e = nir_iadd_imm(b, msb, 1023 - 126 - 23);
   nir_def *sub_f = nir_iand(b, nir_ishl(b, nir_u2u64(b, frac),
                                         nir_isub(b, nir_imm_int(b, 52), msb)),
                             nir_imm_int64(b, (1ULL << 52) - 1ULL));
   nir_def *sub = nir_ior(b, sign,
                          nir_ior(b, nir_ishl_imm(b, nir_u2u64(b, sub_e), 52), sub_f));
   /* Inf / NaN */
   nir_def *inf_nan = nir_ior(b, sign,
                              nir_ior(b, nir_imm_int64(b, 0x7ff0000000000000ULL),
                                         nir_bcsel(b, nir_ine_imm(b, frac, 0),
                                                   nir_ior(b, nir_imm_int64(b, 1ULL << 51),
                                                              nir_ishl_imm(b, nir_u2u64(b, frac), 29)),
                                                   nir_imm_int64(b, 0))));
   return nir_bcsel(b, is_inf_nan, inf_nan,
                    nir_bcsel(b, is_zero, sign,
                              nir_bcsel(b, is_sub, sub, norm)));
}

static nir_def *
sm5_fp64_dtof(nir_builder *b, nir_def *u)
{
   nir_def *sign = nir_ishl_imm(b, nir_u2u32(b, nir_ushr_imm(b, u, 63)), 31);
   nir_def *exp = nir_iand_imm(b, nir_u2u32(b, nir_ushr_imm(b, u, 52)), 0x7ff);
   nir_def *frac = nir_iand(b, u, nir_imm_int64(b, (1ULL << 52) - 1ULL));

   nir_def *is_nan = sm5_fp64_isnan(b, u);
   nir_def *is_inf = nir_iand(b, nir_ieq_imm(b, exp, 0x7ff), nir_ieq_imm(b, frac, 0));
   nir_def *e32 = nir_iadd_imm(b, exp, -(1023 - 127));

   nir_def *f23 = nir_u2u32(b, nir_ushr_imm(b, frac, 29));
   nir_def *guard = nir_ine_imm(b, nir_iand(b, frac, nir_imm_int64(b, 1ULL << 28)), 0);
   nir_def *sticky = nir_ine_imm(b, nir_iand(b, frac, nir_imm_int64(b, (1ULL << 28) - 1ULL)), 0);
   nir_def *lsb = nir_ine_imm(b, nir_iand_imm(b, f23, 1), 0);
   nir_def *rup = nir_iand(b, guard, nir_ior(b, sticky, lsb));
   nir_def *f_r = nir_iadd(b, f23, nir_b2i32(b, rup));
   nir_def *ov_f = nir_uge_imm(b, f_r, 1u << 23);
   nir_def *e_r = nir_iadd(b, e32, nir_b2i32(b, ov_f));
   f_r = nir_iand_imm(b, f_r, 0x7fffff);

   nir_def *norm = nir_ior(b, sign, nir_ior(b, nir_ishl_imm(b, e_r, 23), f_r));
   nir_def *ovf = nir_ige_imm(b, e_r, 0xff);
   nir_def *udf = nir_ile_imm(b, e_r, 0);
   nir_def *res = nir_bcsel(b, ovf, nir_ior(b, sign, nir_imm_int(b, 0x7f800000)),
                            nir_bcsel(b, udf, sign, norm));
   res = nir_bcsel(b, is_inf, nir_ior(b, sign, nir_imm_int(b, 0x7f800000)), res);
   return nir_bcsel(b, is_nan, nir_imm_int(b, 0x7fc00000), res);
}

static nir_def *
sm5_fp64_utod(nir_builder *b, nir_def *u32)
{
   nir_def *is_zero = nir_ieq_imm(b, u32, 0);
   nir_def *msb = nir_ufind_msb(b, u32);
   nir_def *e = nir_iadd_imm(b, msb, 1023);
   nir_def *frac = nir_iand(b, nir_ishl(b, nir_u2u64(b, u32),
                                        nir_isub(b, nir_imm_int(b, 52), msb)),
                            nir_imm_int64(b, (1ULL << 52) - 1ULL));
   nir_def *res = nir_ior(b, nir_ishl_imm(b, nir_u2u64(b, e), 52), frac);
   return nir_bcsel(b, is_zero, nir_imm_int64(b, 0), res);
}

static nir_def *
sm5_fp64_itod(nir_builder *b, nir_def *i32)
{
   nir_def *neg = nir_ilt_imm(b, i32, 0);
   nir_def *abs_u = nir_bcsel(b, neg, nir_ineg(b, i32), i32);
   nir_def *mag = sm5_fp64_utod(b, abs_u);
   nir_def *sign = nir_bcsel(b, neg, nir_imm_int64(b, 0x8000000000000000ULL),
                             nir_imm_int64(b, 0));
   return nir_ior(b, sign, mag);
}

static nir_def *
sm5_fp64_dtou(nir_builder *b, nir_def *u)
{
   nir_def *is_nan = sm5_fp64_isnan(b, u);
   nir_def *neg = nir_ine_imm(b, nir_ushr_imm(b, u, 63), 0);
   nir_def *exp = nir_iand_imm(b, nir_u2u32(b, nir_ushr_imm(b, u, 52)), 0x7ff);
   nir_def *unb = nir_iadd_imm(b, exp, -1023);
   nir_def *sig = nir_ior(b, nir_iand(b, u, nir_imm_int64(b, (1ULL << 52) - 1ULL)),
                          nir_imm_int64(b, 1ULL << 52));
   nir_def *sh = nir_isub(b, nir_imm_int(b, 52), nir_umin(b, unb, nir_imm_int(b, 52)));
   nir_def *val = nir_u2u32(b, nir_ushr(b, sig, sh));
   nir_def *res = nir_bcsel(b, nir_ige_imm(b, unb, 32), nir_imm_int(b, -1),
                            nir_bcsel(b, nir_ilt_imm(b, unb, 0),
                                      nir_imm_int(b, 0), val));
   return nir_bcsel(b, nir_ior(b, is_nan, neg), nir_imm_int(b, 0), res);
}

static nir_def *
sm5_fp64_dtoi(nir_builder *b, nir_def *u)
{
   nir_def *is_nan = sm5_fp64_isnan(b, u);
   nir_def *neg = nir_ine_imm(b, nir_ushr_imm(b, u, 63), 0);
   nir_def *exp = nir_iand_imm(b, nir_u2u32(b, nir_ushr_imm(b, u, 52)), 0x7ff);
   nir_def *unb = nir_iadd_imm(b, exp, -1023);
   nir_def *sig = nir_ior(b, nir_iand(b, u, nir_imm_int64(b, (1ULL << 52) - 1ULL)),
                          nir_imm_int64(b, 1ULL << 52));
   nir_def *sh = nir_isub(b, nir_imm_int(b, 52), nir_umin(b, unb, nir_imm_int(b, 52)));
   nir_def *mag = nir_u2u32(b, nir_ushr(b, sig, sh));
   nir_def *sval = nir_bcsel(b, neg, nir_ineg(b, mag), mag);
   nir_def *clamped = nir_bcsel(b, neg, nir_imm_int(b, (int32_t)0x80000000u),
                                nir_imm_int(b, 0x7fffffff));
   nir_def *res = nir_bcsel(b, nir_ige_imm(b, unb, 31), clamped,
                            nir_bcsel(b, nir_ilt_imm(b, unb, 0),
                                      nir_imm_int(b, 0), sval));
   return nir_bcsel(b, is_nan, nir_imm_int(b, 0), res);
}

static nir_def *
sm5_fp64_rcp(nir_builder *b, nir_def *bv)
{
   nir_def *qnan = nir_imm_int64(b, 0x7ff8000000000000ULL);
   nir_def *abs_mask = nir_imm_int64(b, 0x7fffffffffffffffULL);
   nir_def *inf_bits = nir_imm_int64(b, 0x7ff0000000000000ULL);
   nir_def *sign_mask = nir_imm_int64(b, 0x8000000000000000ULL);
   nir_def *two = nir_imm_int64(b, 0x4000000000000000ULL);

   nir_def *sign = nir_iand(b, bv, sign_mask);
   nir_def *bm = nir_iand(b, bv, abs_mask);
   nir_def *eb = nir_u2u32(b, nir_ushr_imm(b, bm, 52));
   nir_def *is_zero = nir_ieq_imm(b, eb, 0);
   nir_def *is_inf = nir_ieq(b, bm, inf_bits);
   nir_def *is_nan = sm5_fp64_isnan(b, bv);

   /* Scale bv into [1.0, 2.0) to avoid f32 overflow/underflow in initial guess,
    * run 2 Newton-Raphson iterations (24 -> 48 -> 53 bits), then restore exponent. */
   nir_def *frac = nir_iand(b, bm, nir_imm_int64(b, (1ULL << 52) - 1ULL));
   nir_def *norm_b = nir_ior(b, nir_imm_int64(b, 0x3ff0000000000000ULL), frac);
   nir_def *x0 = sm5_fp64_ftod(b, nir_frcp(b, sm5_fp64_dtof(b, norm_b)));
   /* x_{k+1} = x_k * (2.0 - norm_b * x_k) */
   nir_def *bx0 = sm5_fp64_mul(b, norm_b, x0);
   nir_def *x1 = sm5_fp64_mul(b, x0, sm5_fp64_add(b, two, nir_ixor(b, bx0, sign_mask)));
   nir_def *bx1 = sm5_fp64_mul(b, norm_b, x1);
   nir_def *x2 = sm5_fp64_mul(b, x1, sm5_fp64_add(b, two, nir_ixor(b, bx1, sign_mask)));

   /* Restore exponent: new_exp = exp(x2) - (eb - 1023) */
   nir_def *ex2 = nir_u2u32(b, nir_ushr_imm(b, x2, 52));
   nir_def *new_e = nir_isub(b, nir_iadd_imm(b, ex2, 1023), eb);
   nir_def *x2_f = nir_iand(b, x2, nir_imm_int64(b, (1ULL << 52) - 1ULL));
   nir_def *packed = nir_ior(b, sign,
                             nir_ior(b, nir_ishl_imm(b, nir_u2u64(b, new_e), 52), x2_f));
   nir_def *fin = nir_bcsel(b, nir_ige_imm(b, new_e, 0x7ff),
                            nir_ior(b, sign, inf_bits),
                            nir_bcsel(b, nir_ile_imm(b, new_e, 0), sign, packed));

   nir_def *res = nir_bcsel(b, is_zero, nir_ior(b, sign, inf_bits),
                            nir_bcsel(b, is_inf, sign, fin));
   return nir_bcsel(b, is_nan, qnan, res);
}

static nir_def *
sm5_fp64_div(nir_builder *b, nir_def *av, nir_def *bv)
{
   nir_def *qnan = nir_imm_int64(b, 0x7ff8000000000000ULL);
   nir_def *abs_mask = nir_imm_int64(b, 0x7fffffffffffffffULL);
   nir_def *inf_bits = nir_imm_int64(b, 0x7ff0000000000000ULL);
   nir_def *sign_mask = nir_imm_int64(b, 0x8000000000000000ULL);

   nir_def *sign = nir_iand(b, nir_ixor(b, av, bv), sign_mask);
   nir_def *am = nir_iand(b, av, abs_mask);
   nir_def *bm = nir_iand(b, bv, abs_mask);
   nir_def *a_zero = nir_ieq_imm(b, nir_ushr_imm(b, am, 52), 0);
   nir_def *b_zero = nir_ieq_imm(b, nir_ushr_imm(b, bm, 52), 0);
   nir_def *a_inf = nir_ieq(b, am, inf_bits);
   nir_def *b_inf = nir_ieq(b, bm, inf_bits);
   nir_def *any_nan = nir_ior(b, sm5_fp64_isnan(b, av), sm5_fp64_isnan(b, bv));
   nir_def *indet = nir_ior(b, nir_iand(b, a_zero, b_zero),
                            nir_iand(b, a_inf, b_inf));

   nir_def *q = sm5_fp64_mul(b, av, sm5_fp64_rcp(b, bv));
   /* One residual refinement step: q = q + (a - q * b) * rcp(b) */
   nir_def *qb = sm5_fp64_mul(b, q, bv);
   nir_def *rem = sm5_fp64_add(b, av, nir_ixor(b, qb, sign_mask));
   q = sm5_fp64_add(b, q, sm5_fp64_mul(b, rem, sm5_fp64_rcp(b, bv)));

   nir_def *res = nir_bcsel(b, b_zero, nir_ior(b, sign, inf_bits),
                            nir_bcsel(b, b_inf, sign, q));
   res = nir_bcsel(b, a_inf, nir_ior(b, sign, inf_bits), res);
   res = nir_bcsel(b, a_zero, sign, res);
   return nir_bcsel(b, nir_ior(b, any_nan, indet), qnan, res);
}

static nir_def *
sm5_fp64_cmp(nir_builder *b, enum sm5_opcode op, nir_def *av, nir_def *bv)
{
   nir_def *nan = nir_ior(b, sm5_fp64_isnan(b, av), sm5_fp64_isnan(b, bv));
   nir_def *oa = sm5_fp64_to_ordered(b, av);
   nir_def *ob = sm5_fp64_to_ordered(b, bv);
   nir_def *c;
   if (op == SM5_OP_DEQ)
      c = nir_iand(b, nir_inot(b, nan), nir_ieq(b, oa, ob));
   else if (op == SM5_OP_DNE)
      c = nir_ior(b, nan, nir_ine(b, oa, ob));
   else if (op == SM5_OP_DLT)
      c = nir_iand(b, nir_inot(b, nan), nir_ilt(b, oa, ob));
   else /* SM5_OP_DGE */
      c = nir_iand(b, nir_inot(b, nan), nir_ige(b, oa, ob));
   return nir_bcsel(b, c, nir_imm_int(b, -1), nir_imm_int(b, 0));
}

static nir_def *
sm5_fp64_min_max(nir_builder *b, bool is_max, nir_def *av, nir_def *bv)
{
   nir_def *nan_a = sm5_fp64_isnan(b, av);
   nir_def *nan_b = sm5_fp64_isnan(b, bv);
   nir_def *oa = sm5_fp64_to_ordered(b, av);
   nir_def *ob = sm5_fp64_to_ordered(b, bv);
   nir_def *pick_a = is_max ? nir_ige(b, oa, ob) : nir_ige(b, ob, oa);
   nir_def *res = nir_bcsel(b, pick_a, av, bv);
   res = nir_bcsel(b, nan_a, bv, res);
   res = nir_bcsel(b, nan_b, av, res);
   return res;
}

static size_t
sm5_decode_full_inst_len(const uint32_t *code, size_t num_dwords, size_t pos,
                         enum sm5_opcode op)
{
   uint32_t tok0 = code[pos];
   if (op == SM5_OP_CUSTOMDATA)
      return (pos + 1 < num_dwords) ? (size_t)code[pos + 1] : 0;
   if ((op == SM5_OP_DCL_FUNCTION_BODY || op == SM5_OP_DCL_FUNCTION_TABLE ||
        op == SM5_OP_DCL_INTERFACE || op == SM5_OP_INTERFACE_CALL) &&
       sm5_decode_extended(tok0)) {
      return (pos + 1 < num_dwords) ? (size_t)code[pos + 1] : 0;
   }
   return (size_t)sm5_decode_inst_len(tok0);
}

/* Pre-scan declarations, labels, function tables, interfaces, and ROVs. */
static bool
sm5_prescan(struct sm5_ctx *c)
{
   size_t pos = 2;
   int cur_hs_phase = -1;
   c->main_end_pos = c->num_dwords;
   while (pos < c->num_dwords) {
      uint32_t tok0 = c->code[pos];
      enum sm5_opcode op = sm5_decode_opcode(tok0);
      size_t inst_len = sm5_decode_full_inst_len(c->code, c->num_dwords, pos, op);

      if (op == SM5_OP_CUSTOMDATA) {
         if (inst_len < 2 || pos + inst_len > c->num_dwords) {
            sm5_fail(c, "invalid customdata length");
            return false;
         }
         enum sm5_customdata_class cls =
            (enum sm5_customdata_class)((tok0 >> 11) & 0x1fffffu);
         if (cls == SM5_CUSTOMDATA_DCL_IMMEDIATE_CONSTANT_BUFFER) {
            size_t payload = inst_len - 2;
            c->icb_data = &c->code[pos + 2];
            c->icb_vec4_count = (uint32_t)(payload / 4u);
         }
         pos += inst_len;
         continue;
      }

      if (inst_len == 0 || pos + inst_len > c->num_dwords) {
         sm5_fail(c, "invalid instruction length in prescan");
         return false;
      }

      if (op == SM5_OP_LABEL) {
         if (pos < c->main_end_pos)
            c->main_end_pos = pos;
         /* label l# : tok0, operand(l#), label_index */
         if (pos + 2 < pos + inst_len) {
            uint32_t lbl = c->code[pos + 2];
            if (lbl < SM5_MAX_LABELS) {
               c->labels[lbl].defined = true;
               c->labels[lbl].body_pos = pos + inst_len;
            }
         }
      } else if (op == SM5_OP_DCL_FUNCTION_TABLE) {
         size_t off = sm5_decode_extended(tok0) ? 2u : 1u;
         if (pos + off + 2 <= pos + inst_len) {
            uint32_t ft_id = c->code[pos + off];
            uint32_t tbl_len = c->code[pos + off + 1];
            if (ft_id < SM5_MAX_FUNC_TABLES) {
               c->func_tables[ft_id].defined = true;
               c->func_tables[ft_id].count = MIN2(tbl_len, SM5_MAX_FUNC_ENTS);
               for (uint32_t k = 0; k < c->func_tables[ft_id].count &&
                                    pos + off + 2 + k < pos + inst_len; ++k) {
                  c->func_tables[ft_id].bodies[k] = c->code[pos + off + 2 + k];
               }
            }
         }
      } else if (op == SM5_OP_DCL_INTERFACE) {
         size_t off = sm5_decode_extended(tok0) ? 2u : 1u;
         if (pos + off + 3 <= pos + inst_len) {
            uint32_t if_id = c->code[pos + off];
            uint32_t tok3 = c->code[pos + off + 2];
            uint32_t ntbl = tok3 & 0xffffu;
            uint32_t arr_len = (tok3 >> 16) & 0xffffu;
            if (if_id < SM5_MAX_INTERFACES) {
               c->interfaces[if_id].defined = true;
               c->interfaces[if_id].array_len = MAX2(arr_len, 1u);
               c->interfaces[if_id].num_tables = MIN2(ntbl, SM5_MAX_IFACE_TBLS);
               for (uint32_t k = 0; k < c->interfaces[if_id].num_tables &&
                                    pos + off + 3 + k < pos + inst_len; ++k) {
                  c->interfaces[if_id].tables[k] = c->code[pos + off + 3 + k];
               }
            }
         }
      } else if (op == SM5_OP_DCL_UNORDERED_ACCESS_VIEW_TYPED ||
                 op == SM5_OP_DCL_UNORDERED_ACCESS_VIEW_RAW ||
                 op == SM5_OP_DCL_UNORDERED_ACCESS_VIEW_STRUCTURED) {
         if (tok0 & SM5_UAV_FLAG_ROV)
            c->has_rov = true;
      }

      if (op == SM5_OP_RETC || (op == SM5_OP_RET && pos + inst_len < c->main_end_pos))
         c->has_early_ret = true;

      if (op == SM5_OP_DCL_INPUT_CONTROL_POINT_COUNT) {
         c->hs_in_cp_count = sm5_decode_cp_count(tok0);
      } else if (op == SM5_OP_DCL_OUTPUT_CONTROL_POINT_COUNT) {
         c->hs_out_cp_count = MAX2(sm5_decode_cp_count(tok0), 1u);
      } else if (op == SM5_OP_DCL_GS_INPUT_PRIMITIVE) {
         uint32_t vin = 1;
         sm5_gs_in_prim_to_mesa(sm5_decode_gs_input_prim(tok0), &vin);
         c->gs_vertices_in = vin;
      } else if (op == SM5_OP_HS_FORK_PHASE || op == SM5_OP_HS_JOIN_PHASE) {
         if (c->hs_prescan_phases < SM5_MAX_HS_PHASES) {
            cur_hs_phase = (int)c->hs_prescan_phases;
            c->hs_phase_inst_counts[cur_hs_phase] = 1u;
            c->hs_prescan_phases++;
         } else {
            cur_hs_phase = -1;
         }
      } else if (op == SM5_OP_HS_CONTROL_POINT_PHASE || op == SM5_OP_HS_DECLS) {
         cur_hs_phase = -1;
      } else if ((op == SM5_OP_DCL_HS_FORK_PHASE_INSTANCE_COUNT ||
                  op == SM5_OP_DCL_HS_JOIN_PHASE_INSTANCE_COUNT) &&
                 cur_hs_phase >= 0 && pos + 1 < c->num_dwords) {
         c->hs_phase_inst_counts[cur_hs_phase] = MAX2(c->code[pos + 1], 1u);
      }

      pos += inst_len;
   }
   /* Compute flattened pIfaces[] slot bases across declared interfaces. */
   uint32_t next_iface_slot = 0;
   for (uint32_t i = 0; i < SM5_MAX_INTERFACES; ++i) {
      if (c->interfaces[i].defined) {
         c->interfaces[i].slot_base = next_iface_slot;
         next_iface_slot += MAX2(c->interfaces[i].array_len, 1u);
      }
   }
   return true;
}

static bool sm5_translate_inst(struct sm5_ctx *c);

static void
sm5_emit_continue_jump(struct sm5_ctx *c)
{
   nir_builder *b = &c->b;
   for (int i = (int)c->cf_depth - 1; i >= 0; --i) {
      if (c->cf[i].kind == SM5_CF_LOOP) {
         nir_jump(b, nir_jump_continue);
         return;
      }
      if (c->cf[i].kind == SM5_CF_SWITCH) {
         c->cf[i].sw_used_continue = true;
         nir_store_var(b, c->cf[i].sw_continue, nir_imm_true(b), 1);
         nir_jump(b, nir_jump_break);
         return;
      }
   }
   nir_jump(b, nir_jump_continue);
}

static void
sm5_prescan_switch_cases(struct sm5_ctx *c, size_t start_pos,
                         struct sm5_cf_frame *f)
{
   size_t pos = start_pos;
   unsigned depth = 1;
   f->sw_num_cases = 0;
   while (pos < c->num_dwords && depth > 0) {
      uint32_t tok0 = c->code[pos];
      enum sm5_opcode op = sm5_decode_opcode(tok0);
      size_t ilen = sm5_decode_full_inst_len(c->code, c->num_dwords, pos, op);
      if (ilen == 0 || pos + ilen > c->num_dwords)
         break;
      if (op == SM5_OP_SWITCH) {
         depth++;
      } else if (op == SM5_OP_ENDSWITCH) {
         depth--;
      } else if (depth == 1 && op == SM5_OP_CASE &&
                 f->sw_num_cases < SM5_MAX_SW_CASES && ilen >= 3) {
         /* case imm32: tok0, imm32_op_tok, imm32_val */
         f->sw_cases[f->sw_num_cases++] = c->code[pos + 2];
      }
      pos += ilen;
   }
}

static void
sm5_emit_sub_ret(struct sm5_ctx *c)
{
   nir_builder *b = &c->b;
   unsigned depth = c->call_depth - 1u;
   unsigned base = c->sub_cf_base[depth];
   bool inside_loop = false;
   for (unsigned i = base; i < c->cf_depth; ++i) {
      if (c->cf[i].kind == SM5_CF_LOOP || c->cf[i].kind == SM5_CF_SWITCH) {
         c->cf[i].nested_sub_ret = true;
         inside_loop = true;
      }
   }
   if (inside_loop)
      nir_store_var(b, c->sub_ret_var[depth], nir_imm_true(b), 1);
   nir_jump(b, nir_jump_break);
}

static bool
sm5_inline_label(struct sm5_ctx *c, uint32_t lbl_idx)
{
   if (lbl_idx >= SM5_MAX_LABELS || !c->labels[lbl_idx].defined)
      return true;
   if (c->call_depth >= SM5_MAX_CALL_DEPTH) {
      sm5_fail(c, "subroutine call nesting exceeded");
      return false;
   }
   size_t saved_pos = c->pos;
   unsigned saved_cf = c->cf_depth;
   unsigned saved_dead_cf = c->dead_cf_depth;
   c->dead_cf_depth = 0;
   nir_builder *b = &c->b;
   nir_variable *sub_ret =
      nir_local_variable_create(b->impl, glsl_bool_type(), "sub_ret");
   nir_store_var(b, sub_ret, nir_imm_false(b), 1);
   nir_loop *sloop = nir_push_loop(b);
   c->sub_loop[c->call_depth] = sloop;
   c->sub_cf_base[c->call_depth] = saved_cf;
   c->sub_ret_var[c->call_depth] = sub_ret;
   c->call_depth++;

   c->pos = c->labels[lbl_idx].body_pos;
   while (c->pos < c->num_dwords && !c->failed) {
      enum sm5_opcode next_op = sm5_decode_opcode(c->code[c->pos]);
      if (next_op == SM5_OP_LABEL)
         break;
      if (!sm5_translate_inst(c)) {
         c->call_depth--;
         c->dead_cf_depth = saved_dead_cf;
         c->pos = saved_pos;
         return false;
      }
      if (next_op == SM5_OP_RET && c->cf_depth == saved_cf &&
          c->dead_cf_depth == 0)
         break;
   }
   if (!nir_block_ends_in_jump(nir_cursor_current_block(b->cursor)))
      nir_jump(b, nir_jump_break);
   nir_pop_loop(b, sloop);
   c->call_depth--;
   c->dead_cf_depth = saved_dead_cf;
   c->pos = saved_pos;
   return !c->failed;
}

static bool
sm5_strip_toplevel_loop_continues(nir_loop *loop)
{
   bool progress = false;
   foreach_list_typed_safe(nir_cf_node, node, node, &loop->body) {
      if (node->type != nir_cf_node_block)
         continue;
      nir_block *blk = nir_cf_node_as_block(node);
      if (nir_block_ends_in_jump(blk) &&
          nir_instr_as_jump(nir_block_last_instr(blk))->type == nir_jump_continue) {
         nir_instr_remove(nir_block_last_instr(blk));
         nir_cf_list dead;
         nir_cf_extract(&dead, nir_after_block(blk),
                        nir_after_cf_list(&loop->body));
         nir_cf_delete(&dead);
         progress = true;
         break;
      }
   }
   return progress;
}

static bool
sm5_cf_list_has_continue(struct exec_list *cf_list)
{
   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      if (node->type == nir_cf_node_block) {
         nir_block *blk = nir_cf_node_as_block(node);
         if (nir_block_ends_in_jump(blk) &&
             nir_instr_as_jump(nir_block_last_instr(blk))->type == nir_jump_continue)
            return true;
      } else if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         if (sm5_cf_list_has_continue(&nif->then_list) ||
             sm5_cf_list_has_continue(&nif->else_list))
            return true;
      }
      /* Do not descend into inner loops (their continues belong to them). */
   }
   return false;
}

static bool
sm5_lower_loop_continues_cf(struct exec_list *cf_list)
{
   bool progress = false;
   foreach_list_typed_safe(nir_cf_node, node, node, cf_list) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         progress |= sm5_lower_loop_continues_cf(&nif->then_list);
         progress |= sm5_lower_loop_continues_cf(&nif->else_list);
      } else if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         progress |= sm5_lower_loop_continues_cf(&loop->body);
         progress |= sm5_strip_toplevel_loop_continues(loop);
         if (sm5_cf_list_has_continue(&loop->body)) {
            nir_simplify_loop(loop, nir_jump_continue);
            progress = true;
         }
      }
   }
   return progress;
}

static void
sm5_close_switch_case(struct sm5_ctx *c, struct sm5_cf_frame *f)
{
   if (f->sw_in_case) {
      nir_pop_if(&c->b, f->sw_cur_if);
      f->sw_in_case = false;
      f->sw_cur_if = NULL;
   }
}

static bool
sm5_translate_inst(struct sm5_ctx *c)
{
   nir_builder *b = &c->b;
   c->rel_pool_used = 0;

   size_t inst_start = c->pos;
   uint32_t tok0 = 0;
   if (!sm5_read_u32(c, &tok0))
      return false;

   enum sm5_opcode op = sm5_decode_opcode(tok0);
   if (op == SM5_OP_CUSTOMDATA) {
      uint32_t len = 0;
      if (!sm5_read_u32(c, &len) || len < 2 || inst_start + len > c->num_dwords) {
         sm5_fail(c, "invalid customdata block");
         return false;
      }
      c->pos = inst_start + len;
      return true;
   }

   uint32_t inst_len =
      (uint32_t)sm5_decode_full_inst_len(c->code, c->num_dwords, inst_start, op);
   if (inst_len == 0 || inst_start + inst_len > c->num_dwords) {
      sm5_fail(c, "invalid instruction length");
      return false;
   }
   size_t inst_end = inst_start + inst_len;

   /* Do not emit instructions after an unconditional jump in the same NIR
    * block (invalid NIR and hides top-level loop continues). Track nested
    * unreachable CF until the enclosing block closes or advances. */
   if (c->dead_cf_depth > 0) {
      if (op == SM5_OP_IF || op == SM5_OP_LOOP || op == SM5_OP_SWITCH)
         c->dead_cf_depth++;
      else if (op == SM5_OP_ENDIF || op == SM5_OP_ENDLOOP ||
               op == SM5_OP_ENDSWITCH)
         c->dead_cf_depth--;
      c->pos = inst_end;
      return true;
   }
   if (nir_block_ends_in_jump(nir_cursor_current_block(b->cursor))) {
      bool exits_dead = (op == SM5_OP_ELSE || op == SM5_OP_ENDIF ||
                         op == SM5_OP_ENDLOOP || op == SM5_OP_CASE ||
                         op == SM5_OP_DEFAULT || op == SM5_OP_ENDSWITCH ||
                         op == SM5_OP_HS_DECLS ||
                         op == SM5_OP_HS_CONTROL_POINT_PHASE ||
                         op == SM5_OP_HS_FORK_PHASE ||
                         op == SM5_OP_HS_JOIN_PHASE);
      if (!exits_dead) {
         if (op == SM5_OP_IF || op == SM5_OP_LOOP || op == SM5_OP_SWITCH)
            c->dead_cf_depth = 1;
         c->pos = inst_end;
         return true;
      }
   }

   /* Extended opcode tokens (sample offsets, resource dim/return overrides).
    * Note: DCL_FUNCTION_BODY/TABLE, DCL_INTERFACE, and INTERFACE_CALL use
    * bit 31 for extended instruction length rather than extended opcode tokens. */
   bool has_tex_offset = false;
   int tex_offset[3] = {0, 0, 0};
   bool ext_is_len = (op == SM5_OP_DCL_FUNCTION_BODY ||
                      op == SM5_OP_DCL_FUNCTION_TABLE ||
                      op == SM5_OP_DCL_INTERFACE ||
                      op == SM5_OP_INTERFACE_CALL);
   bool ext = sm5_decode_extended(tok0);
   if (ext_is_len && ext) {
      uint32_t dummy_len = 0;
      if (!sm5_read_u32(c, &dummy_len))
         return false;
      ext = false;
   }
   while (ext) {
      uint32_t etok = 0;
      if (!sm5_read_u32(c, &etok))
         return false;
      enum sm5_ext_opcode_type etype = (enum sm5_ext_opcode_type)(etok & 0x3fu);
      if (etype == SM5_EXT_OP_SAMPLE_CONTROLS) {
         has_tex_offset = true;
         tex_offset[0] = sm5_sign_extend_4(etok >> 9);
         tex_offset[1] = sm5_sign_extend_4(etok >> 13);
         tex_offset[2] = sm5_sign_extend_4(etok >> 17);
      }
      ext = (etok >> 31) != 0;
   }

   bool sat = sm5_decode_saturate(tok0);
   struct sm5_operand d0, d1, s0, s1, s2, s3, s4;

   switch (op) {
   /* --- Declarations --- */
   case SM5_OP_DCL_GLOBAL_FLAGS:
      if (c->stage == MESA_SHADER_FRAGMENT &&
          (tok0 & SM5_GLOBAL_FLAG_FORCE_EARLY_DEPTH_STENCIL))
         c->nir->info.fs.early_fragment_tests = true;
      break;
   case SM5_OP_DCL_INDEX_RANGE:
   case SM5_OP_DCL_HS_MAX_TESSFACTOR:
   case SM5_OP_DCL_HS_FORK_PHASE_INSTANCE_COUNT:
   case SM5_OP_DCL_HS_JOIN_PHASE_INSTANCE_COUNT:
   case SM5_OP_DCL_FUNCTION_BODY:
   case SM5_OP_DCL_FUNCTION_TABLE:
   case SM5_OP_DCL_INTERFACE:
   case SM5_OP_LABEL:
   case SM5_OP_NOP:
   case SM5_OP_ABORT:
   case SM5_OP_DEBUG_BREAK:
      break;

   /* --- Hull / Domain / Geometry Shader Phase & Metadata Declarations --- */
   case SM5_OP_HS_DECLS:
      c->hs_phase = SM5_HS_PHASE_DECLS;
      break;

   case SM5_OP_HS_CONTROL_POINT_PHASE:
      if (c->cf_depth != 0) {
         sm5_fail(c, "unclosed control flow before hs_control_point_phase");
         return false;
      }
      sm5_hs_close_current_phase(c);
      c->hs_had_cp_phase = true;
      c->hs_phase = SM5_HS_PHASE_CP;
      c->hs_phase_loop = nir_push_loop(b);
      break;

   case SM5_OP_HS_FORK_PHASE:
   case SM5_OP_HS_JOIN_PHASE: {
      if (c->cf_depth != 0) {
         sm5_fail(c, "unclosed control flow before hs fork/join phase");
         return false;
      }
      sm5_hs_close_current_phase(c);
      sm5_hs_emit_cp_barrier(c);
      if (!c->hs_patch_if) {
         c->hs_patch_if =
            nir_push_if(b, nir_ieq_imm(b, nir_load_invocation_id(b), 0));
      }
      uint32_t inst_count = (c->hs_phase_idx < SM5_MAX_HS_PHASES)
                               ? c->hs_phase_inst_counts[c->hs_phase_idx]
                               : 1u;
      c->hs_phase_idx++;
      if (inst_count > 1u) {
         char lname[32];
         snprintf(lname, sizeof(lname), "hs_inst_id_%u", c->hs_phase_idx);
         c->hs_inst_id_var =
            nir_local_variable_create(b->impl, glsl_uint_type(), lname);
         nir_store_var(b, c->hs_inst_id_var, nir_imm_int(b, 0), 0x1);
         c->hs_outer_loop = nir_push_loop(b);
         nir_def *cur = nir_load_var(b, c->hs_inst_id_var);
         nir_push_if(b, nir_uge_imm(b, cur, inst_count));
         nir_jump(b, nir_jump_break);
         nir_pop_if(b, NULL);
      } else {
         c->hs_inst_id_var = NULL;
      }
      c->hs_phase_loop = nir_push_loop(b);
      c->hs_phase = (op == SM5_OP_HS_FORK_PHASE) ? SM5_HS_PHASE_FORK
                                                 : SM5_HS_PHASE_JOIN;
      break;
   }

   case SM5_OP_DCL_INPUT_CONTROL_POINT_COUNT:
      c->hs_in_cp_count = sm5_decode_cp_count(tok0);
      break;

   case SM5_OP_DCL_OUTPUT_CONTROL_POINT_COUNT:
      c->hs_out_cp_count = MAX2(sm5_decode_cp_count(tok0), 1u);
      c->nir->info.tess.tcs_vertices_out = c->hs_out_cp_count;
      break;

   case SM5_OP_DCL_TESS_DOMAIN: {
      switch (sm5_decode_tess_domain(tok0)) {
      case SM5_TESS_DOMAIN_ISOLINE:
         c->nir->info.tess._primitive_mode = TESS_PRIMITIVE_ISOLINES;
         break;
      case SM5_TESS_DOMAIN_TRI:
         c->nir->info.tess._primitive_mode = TESS_PRIMITIVE_TRIANGLES;
         break;
      case SM5_TESS_DOMAIN_QUAD:
         c->nir->info.tess._primitive_mode = TESS_PRIMITIVE_QUADS;
         break;
      default:
         break;
      }
      break;
   }

   case SM5_OP_DCL_TESS_PARTITIONING: {
      switch (sm5_decode_tess_partitioning(tok0)) {
      case SM5_TESS_PART_INTEGER:
      case SM5_TESS_PART_POW2:
         c->nir->info.tess.spacing = TESS_SPACING_EQUAL;
         break;
      case SM5_TESS_PART_FRACTIONAL_ODD:
         c->nir->info.tess.spacing = TESS_SPACING_FRACTIONAL_ODD;
         break;
      case SM5_TESS_PART_FRACTIONAL_EVEN:
         c->nir->info.tess.spacing = TESS_SPACING_FRACTIONAL_EVEN;
         break;
      default:
         break;
      }
      break;
   }

   case SM5_OP_DCL_TESS_OUTPUT_PRIMITIVE: {
      switch (sm5_decode_tess_output_prim(tok0)) {
      case SM5_TESS_OUT_POINT:
         c->nir->info.tess.point_mode = true;
         c->info.tess_out_prim = 1;
         break;
      case SM5_TESS_OUT_LINE:
         c->nir->info.tess.point_mode = false;
         c->info.tess_out_prim = 2;
         break;
      case SM5_TESS_OUT_TRIANGLE_CW:
         /* D3D11 tessellator domain orientation is opposite OpenGL/NIR ccw. */
         c->nir->info.tess.point_mode = false;
         c->nir->info.tess.ccw = true;
         c->info.tess_out_prim = 3;
         break;
      case SM5_TESS_OUT_TRIANGLE_CCW:
         c->nir->info.tess.point_mode = false;
         c->nir->info.tess.ccw = false;
         c->info.tess_out_prim = 3;
         break;
      default:
         break;
      }
      break;
   }

   case SM5_OP_DCL_GS_INPUT_PRIMITIVE: {
      uint32_t vin = 1;
      c->nir->info.gs.input_primitive =
         sm5_gs_in_prim_to_mesa(sm5_decode_gs_input_prim(tok0), &vin);
      c->nir->info.gs.vertices_in = (uint8_t)vin;
      c->gs_vertices_in = vin;
      break;
   }

   case SM5_OP_DCL_GS_OUTPUT_PRIMITIVE_TOPOLOGY: {
      c->nir->info.gs.output_primitive =
         sm5_gs_out_topo_to_mesa(sm5_decode_gs_output_topo(tok0));
      break;
   }

   case SM5_OP_DCL_MAX_OUTPUT_VERTEX_COUNT: {
      uint32_t max_v = 0;
      if (!sm5_read_u32(c, &max_v))
         return false;
      c->nir->info.gs.vertices_out = (uint16_t)max_v;
      break;
   }

   case SM5_OP_DCL_GS_INSTANCE_COUNT: {
      uint32_t invs = 1;
      if (!sm5_read_u32(c, &invs))
         return false;
      c->nir->info.gs.invocations = (uint8_t)MAX2(invs, 1u);
      break;
   }

   case SM5_OP_DCL_STREAM: {
      if (!sm5_parse_operand(c, &s0))
         return false;
      c->gs_cur_stream = s0.idx[0].imm & 3u;
      c->nir->info.gs.active_stream_mask |= (uint8_t)(1u << c->gs_cur_stream);
      break;
   }

   case SM5_OP_DCL_TEMPS: {
      uint32_t count = 0;
      if (!sm5_read_u32(c, &count))
         return false;
      sm5_ensure_temp_count(c, count);
      break;
   }

   case SM5_OP_DCL_INDEXABLE_TEMP: {
      uint32_t idx = 0, count = 0, comps = 0;
      if (!sm5_read_u32(c, &idx) || !sm5_read_u32(c, &count) ||
          !sm5_read_u32(c, &comps))
         return false;
      if (idx >= SM5_MAX_IDX_TEMPS || count == 0) {
         sm5_fail(c, "invalid indexable temp declaration");
         return false;
      }
      char name[20];
      snprintf(name, sizeof(name), "x%u", idx);
      c->idx_temps[idx] = nir_local_variable_create(
         c->b.impl, glsl_array_type(glsl_uvec4_type(), count, 0), name);
      c->idx_temp_count[idx] = count;
      {
         /* Zero-initialize indexable temps at declaration time (top-level entry
          * block) so reads of uninitialized elements match D3D11 semantics and
          * never feed garbage into loop bounds or control flow. */
         nir_def *z4 = nir_imm_ivec4(b, 0, 0, 0, 0);
         if (count <= 64u) {
            for (uint32_t i = 0; i < count; ++i) {
               nir_deref_instr *d = nir_build_deref_array_imm(
                  b, nir_build_deref_var(b, c->idx_temps[idx]), i);
               nir_store_deref(b, d, z4, 0xf);
            }
         } else {
            nir_variable *iv =
               nir_local_variable_create(b->impl, glsl_uint_type(), "xinit");
            nir_store_var(b, iv, nir_imm_int(b, 0), 1);
            nir_loop *zloop = nir_push_loop(b);
            nir_def *cur = nir_load_var(b, iv);
            nir_push_if(b, nir_uge_imm(b, cur, count));
            nir_jump(b, nir_jump_break);
            nir_pop_if(b, NULL);
            nir_deref_instr *d = nir_build_deref_array(
               b, nir_build_deref_var(b, c->idx_temps[idx]), cur);
            nir_store_deref(b, d, z4, 0xf);
            nir_store_var(b, iv, nir_iadd_imm(b, cur, 1), 1);
            nir_pop_loop(b, zloop);
         }
      }
      break;
   }

   case SM5_OP_DCL_CONSTANT_BUFFER: {
      if (!sm5_parse_operand(c, &s0))
         return false;
      uint32_t slot = s0.idx[0].imm;
      if (slot < AURORA_MAX_CB_SLOTS)
         c->info.cb_mask |= (1u << slot);
      if (slot + 1 > c->nir->info.num_ubos)
         c->nir->info.num_ubos = slot + 1;
      break;
   }

   case SM5_OP_DCL_SAMPLER: {
      if (!sm5_parse_operand(c, &s0))
         return false;
      uint32_t slot = s0.idx[0].imm;
      if (slot < 32u)
         c->info.sampler_mask |= (1u << slot);
      break;
   }

   case SM5_OP_DCL_RESOURCE: {
      if (!sm5_parse_operand(c, &s0))
         return false;
      uint32_t rtt = 0;
      if (!sm5_read_u32(c, &rtt))
         return false;
      uint32_t slot = s0.idx[0].imm;
      if (slot < AURORA_MAX_SRV_SLOTS) {
         c->srvs[slot].declared = true;
         c->srvs[slot].dim = sm5_decode_dcl_res_dim(tok0);
         c->info.srv_dim[slot] = (uint8_t)c->srvs[slot].dim;
         c->srvs[slot].samples = (tok0 >> 16) & 0x7fu;
         for (unsigned k = 0; k < 4; ++k)
            c->srvs[slot].ret_type[k] = (enum sm5_return_type)((rtt >> (4u * k)) & 0xfu);
      }
      break;
   }

   case SM5_OP_DCL_RESOURCE_RAW: {
      if (!sm5_parse_operand(c, &s0))
         return false;
      uint32_t slot = s0.idx[0].imm;
      if (slot < AURORA_MAX_SRV_SLOTS) {
         c->srvs[slot].declared = true;
         c->srvs[slot].dim = SM5_DIM_RAW_BUFFER;
         c->srvs[slot].is_raw = true;
         if (slot < 32u)
            c->info.srv_raw_or_struct_mask |= (1u << slot);
      }
      break;
   }

   case SM5_OP_DCL_RESOURCE_STRUCTURED: {
      uint32_t stride = 0;
      if (!sm5_parse_operand(c, &s0) || !sm5_read_u32(c, &stride))
         return false;
      uint32_t slot = s0.idx[0].imm;
      if (slot < AURORA_MAX_SRV_SLOTS) {
         c->srvs[slot].declared = true;
         c->srvs[slot].dim = SM5_DIM_STRUCTURED_BUFFER;
         c->srvs[slot].is_structured = true;
         c->srvs[slot].stride = stride;
         if (slot < 32u)
            c->info.srv_raw_or_struct_mask |= (1u << slot);
         c->info.srv_stride[slot] = stride;
      }
      break;
   }

   case SM5_OP_DCL_UNORDERED_ACCESS_VIEW_TYPED: {
      uint32_t rtt = 0;
      if (!sm5_parse_operand(c, &s0) || !sm5_read_u32(c, &rtt))
         return false;
      uint32_t slot = s0.idx[0].imm;
      if (slot < AURORA_MAX_UAV_SLOTS) {
         c->uavs[slot].declared = true;
         c->uavs[slot].dim = sm5_decode_dcl_res_dim(tok0);
         if (tok0 & SM5_UAV_FLAG_ROV) {
            c->uavs[slot].is_rov = true;
            c->info.uses_rov = true;
         }
         for (unsigned k = 0; k < 4; ++k)
            c->uavs[slot].ret_type[k] = (enum sm5_return_type)((rtt >> (4u * k)) & 0xfu);
         c->info.uav_typed_mask |= (UINT64_C(1) << slot);
      }
      break;
   }

   case SM5_OP_DCL_UNORDERED_ACCESS_VIEW_RAW: {
      if (!sm5_parse_operand(c, &s0))
         return false;
      uint32_t slot = s0.idx[0].imm;
      if (slot < AURORA_MAX_UAV_SLOTS) {
         c->uavs[slot].declared = true;
         c->uavs[slot].dim = SM5_DIM_RAW_BUFFER;
         c->uavs[slot].is_raw = true;
         if (tok0 & SM5_UAV_FLAG_ROV) {
            c->uavs[slot].is_rov = true;
            c->info.uses_rov = true;
         }
         c->info.uav_raw_or_struct_mask |= (UINT64_C(1) << slot);
      }
      break;
   }

   case SM5_OP_DCL_UNORDERED_ACCESS_VIEW_STRUCTURED: {
      uint32_t stride = 0;
      if (!sm5_parse_operand(c, &s0) || !sm5_read_u32(c, &stride))
         return false;
      uint32_t slot = s0.idx[0].imm;
      if (slot < AURORA_MAX_UAV_SLOTS) {
         c->uavs[slot].declared = true;
         c->uavs[slot].dim = SM5_DIM_STRUCTURED_BUFFER;
         c->uavs[slot].is_structured = true;
         c->uavs[slot].stride = stride;
         if (tok0 & SM5_UAV_FLAG_ROV) {
            c->uavs[slot].is_rov = true;
            c->info.uses_rov = true;
         }
         c->info.uav_raw_or_struct_mask |= (UINT64_C(1) << slot);
         c->info.uav_stride[slot] = stride;
      }
      break;
   }

   case SM5_OP_DCL_THREAD_GROUP: {
      uint32_t x = 1, y = 1, z = 1;
      if (!sm5_read_u32(c, &x) || !sm5_read_u32(c, &y) || !sm5_read_u32(c, &z))
         return false;
      c->nir->info.workgroup_size[0] = (uint16_t)x;
      c->nir->info.workgroup_size[1] = (uint16_t)y;
      c->nir->info.workgroup_size[2] = (uint16_t)z;
      c->info.workgroup_size[0] = x;
      c->info.workgroup_size[1] = y;
      c->info.workgroup_size[2] = z;
      break;
   }

   case SM5_OP_DCL_THREAD_GROUP_SHARED_MEMORY_RAW: {
      uint32_t bytes = 0;
      if (!sm5_parse_operand(c, &s0) || !sm5_read_u32(c, &bytes))
         return false;
      uint32_t g = s0.idx[0].imm;
      if (g < SM5_MAX_TGSM) {
         c->tgsm[g].declared = true;
         c->tgsm[g].size_bytes = bytes;
         c->tgsm[g].stride = 0;
         c->tgsm[g].offset_bytes = c->total_shared_bytes;
         c->total_shared_bytes = ALIGN_POT(c->total_shared_bytes + bytes, 16u);
         c->nir->info.shared_size = c->total_shared_bytes;
      }
      break;
   }

   case SM5_OP_DCL_THREAD_GROUP_SHARED_MEMORY_STRUCTURED: {
      uint32_t stride = 0, count = 0;
      if (!sm5_parse_operand(c, &s0) || !sm5_read_u32(c, &stride) ||
          !sm5_read_u32(c, &count))
         return false;
      uint32_t g = s0.idx[0].imm;
      if (g < SM5_MAX_TGSM) {
         uint32_t bytes = stride * count;
         c->tgsm[g].declared = true;
         c->tgsm[g].size_bytes = bytes;
         c->tgsm[g].stride = stride;
         c->tgsm[g].offset_bytes = c->total_shared_bytes;
         c->total_shared_bytes = ALIGN_POT(c->total_shared_bytes + bytes, 16u);
         c->nir->info.shared_size = c->total_shared_bytes;
      }
      break;
   }

   case SM5_OP_DCL_INPUT:
   case SM5_OP_DCL_INPUT_SGV:
   case SM5_OP_DCL_INPUT_SIV:
   case SM5_OP_DCL_INPUT_PS:
   case SM5_OP_DCL_INPUT_PS_SGV:
   case SM5_OP_DCL_INPUT_PS_SIV: {
      if (!sm5_parse_operand(c, &s0))
         return false;
      uint32_t sv_tok = 0;
      if (op == SM5_OP_DCL_INPUT_SGV || op == SM5_OP_DCL_INPUT_SIV ||
          op == SM5_OP_DCL_INPUT_PS_SGV || op == SM5_OP_DCL_INPUT_PS_SIV) {
         if (!sm5_read_u32(c, &sv_tok))
            return false;
      }
      if (s0.type == SM5_OPERAND_INPUT) {
         uint32_t reg = (s0.index_dim == 2) ? s0.idx[1].imm : s0.idx[0].imm;
         if (s0.index_dim == 2 && s0.idx[0].imm > 0) {
            if (c->stage == MESA_SHADER_TESS_CTRL ||
                c->stage == MESA_SHADER_TESS_EVAL) {
               if (c->hs_in_cp_count == 0)
                  c->hs_in_cp_count = s0.idx[0].imm;
            } else if (c->gs_vertices_in == 0) {
               c->gs_vertices_in = s0.idx[0].imm;
            }
         }
         if (reg < SM5_MAX_IO_REGS) {
            uint8_t m = s0.write_mask ? s0.write_mask : 0xfu;
            c->inputs[reg].declared = true;
            c->inputs[reg].mask |= m;
            if (sv_tok) {
               enum sm5_sysval_name sv = (enum sm5_sysval_name)(sv_tok & 0xffffu);
               c->inputs[reg].sysval = sv;
               if (c->stage == MESA_SHADER_FRAGMENT &&
                   sv == SM5_NAME_SAMPLE_INDEX)
                  c->nir->info.fs.uses_sample_shading = true;
               for (unsigned k = 0; k < 4; ++k) {
                  if (m & (1u << k))
                     c->inputs[reg].comp_sysval[k] = sv;
               }
            }
            /* A generated component has no interpolation of its own. Its
             * declaration can follow an interpolated varying in the same vN. */
            if (op == SM5_OP_DCL_INPUT_PS || op == SM5_OP_DCL_INPUT_PS_SIV) {
               enum sm5_interp_mode im = sm5_decode_interp_mode(tok0);
               c->inputs[reg].interp = im;
               if (im == SM5_INTERP_LINEAR_SAMPLE ||
                   im == SM5_INTERP_LINEAR_NOPERSPECTIVE_SAMPLE)
                  c->nir->info.fs.uses_sample_shading = true;
            }
         }
      } else if (s0.type == SM5_OPERAND_INPUT_CONTROL_POINT) {
         uint32_t reg = (s0.index_dim == 2) ? s0.idx[1].imm : s0.idx[0].imm;
         if (s0.index_dim == 2 && s0.idx[0].imm > 0 && c->hs_in_cp_count == 0)
            c->hs_in_cp_count = s0.idx[0].imm;
         if (reg < SM5_MAX_IO_REGS) {
            c->inputs[reg].declared = true;
            c->inputs[reg].mask |= s0.write_mask;
            if (sv_tok)
               c->inputs[reg].sysval = (enum sm5_sysval_name)(sv_tok & 0xffffu);
         }
      } else if (s0.type == SM5_OPERAND_OUTPUT_CONTROL_POINT) {
         uint32_t reg = (s0.index_dim == 2) ? s0.idx[1].imm : s0.idx[0].imm;
         if (reg < SM5_MAX_IO_REGS) {
            c->outputs[reg].declared = true;
            c->outputs[reg].mask |= s0.write_mask;
            if (sv_tok)
               c->outputs[reg].sysval = (enum sm5_sysval_name)(sv_tok & 0xffffu);
         }
      } else if (s0.type == SM5_OPERAND_INPUT_PATCH_CONSTANT) {
         uint32_t reg = s0.idx[0].imm;
         if (reg < SM5_MAX_IO_REGS) {
            uint8_t m = s0.write_mask ? s0.write_mask : 0xfu;
            c->patch_io[reg].declared = true;
            c->patch_io[reg].mask |= m;
            if (sv_tok) {
               enum sm5_sysval_name sv = (enum sm5_sysval_name)(sv_tok & 0xffffu);
               for (unsigned k = 0; k < 4; ++k) {
                  if (m & (1u << k))
                     c->patch_io[reg].comp_sysval[k] = sv;
               }
            }
         }
      }
      break;
   }

   case SM5_OP_DCL_OUTPUT:
   case SM5_OP_DCL_OUTPUT_SGV:
   case SM5_OP_DCL_OUTPUT_SIV: {
      if (!sm5_parse_operand(c, &s0))
         return false;
      uint32_t sv_tok = 0;
      if (op == SM5_OP_DCL_OUTPUT_SGV || op == SM5_OP_DCL_OUTPUT_SIV) {
         if (!sm5_read_u32(c, &sv_tok))
            return false;
      }
      if (s0.type == SM5_OPERAND_OUTPUT && s0.idx[0].imm < SM5_MAX_IO_REGS) {
         uint32_t reg = s0.idx[0].imm;
         bool is_hs_patch = (c->stage == MESA_SHADER_TESS_CTRL &&
                             (c->hs_phase == SM5_HS_PHASE_FORK ||
                              c->hs_phase == SM5_HS_PHASE_JOIN));
         if (is_hs_patch) {
            uint8_t m = s0.write_mask ? s0.write_mask : 0xfu;
            c->patch_io[reg].declared = true;
            c->patch_io[reg].mask |= m;
            if (sv_tok) {
               enum sm5_sysval_name sv = (enum sm5_sysval_name)(sv_tok & 0xffffu);
               for (unsigned k = 0; k < 4; ++k) {
                  if (m & (1u << k))
                     c->patch_io[reg].comp_sysval[k] = sv;
               }
            }
         } else {
            uint8_t m = s0.write_mask ? s0.write_mask : 0xfu;
            c->outputs[reg].declared = true;
            c->outputs[reg].mask |= m;
            if (c->stage == MESA_SHADER_GEOMETRY)
               c->outputs[reg].stream = (uint8_t)c->gs_cur_stream;
            if (sv_tok) {
               enum sm5_sysval_name sv = (enum sm5_sysval_name)(sv_tok & 0xffffu);
               c->outputs[reg].sysval = sv;
               for (unsigned k = 0; k < 4; ++k) {
                  if (m & (1u << k))
                     c->outputs[reg].comp_sysval[k] = sv;
               }
            }
         }
      }
      break;
   }

   /* --- Floating-Point ALU --- */
   case SM5_OP_MOV: {
      if (!sm5_parse_operand(c, &d0) || !sm5_parse_operand(c, &s0))
         return false;
      sm5_store_dst(c, &d0, sm5_load_src(c, &s0, false), sat);
      break;
   }
   case SM5_OP_MOVC: {
      if (!sm5_parse_operand(c, &d0) || !sm5_parse_operand(c, &s0) ||
          !sm5_parse_operand(c, &s1) || !sm5_parse_operand(c, &s2))
         return false;
      nir_def *cond = nir_ine_imm(b, sm5_load_src(c, &s0, true), 0);
      nir_def *a = sm5_load_src(c, &s1, false);
      nir_def *bv = sm5_load_src(c, &s2, false);
      sm5_store_dst(c, &d0, nir_bcsel(b, cond, a, bv), sat);
      break;
   }
   case SM5_OP_SWAPC: {
      if (!sm5_parse_operand(c, &d0) || !sm5_parse_operand(c, &d1) ||
          !sm5_parse_operand(c, &s0) || !sm5_parse_operand(c, &s1) ||
          !sm5_parse_operand(c, &s2))
         return false;
      nir_def *cond = nir_ine_imm(b, sm5_load_src(c, &s0, true), 0);
      nir_def *a = sm5_load_src(c, &s1, false);
      nir_def *bv = sm5_load_src(c, &s2, false);
      sm5_store_dst(c, &d0, nir_bcsel(b, cond, bv, a), sat);
      sm5_store_dst(c, &d1, nir_bcsel(b, cond, a, bv), sat);
      break;
   }
   case SM5_OP_ADD: {
      if (!sm5_parse_operand(c, &d0) || !sm5_parse_operand(c, &s0) ||
          !sm5_parse_operand(c, &s1))
         return false;
      sm5_store_dst(c, &d0,
                    nir_fadd(b, sm5_load_src(c, &s0, false),
                             sm5_load_src(c, &s1, false)),
                    sat);
      break;
   }
   case SM5_OP_MUL: {
      if (!sm5_parse_operand(c, &d0) || !sm5_parse_operand(c, &s0) ||
          !sm5_parse_operand(c, &s1))
         return false;
      sm5_store_dst(c, &d0,
                    nir_fmul(b, sm5_load_src(c, &s0, false),
                             sm5_load_src(c, &s1, false)),
                    sat);
      break;
   }
   case SM5_OP_MAD: {
      if (!sm5_parse_operand(c, &d0) || !sm5_parse_operand(c, &s0) ||
          !sm5_parse_operand(c, &s1) || !sm5_parse_operand(c, &s2))
         return false;
      sm5_store_dst(c, &d0,
                    nir_ffma(b, sm5_load_src(c, &s0, false),
                             sm5_load_src(c, &s1, false),
                             sm5_load_src(c, &s2, false)),
                    sat);
      break;
   }
   case SM5_OP_DIV: {
      if (!sm5_parse_operand(c, &d0) || !sm5_parse_operand(c, &s0) ||
          !sm5_parse_operand(c, &s1))
         return false;
      sm5_store_dst(c, &d0,
                    nir_fdiv(b, sm5_load_src(c, &s0, false),
                             sm5_load_src(c, &s1, false)),
                    sat);
      break;
   }
   case SM5_OP_RCP: {
      if (!sm5_parse_operand(c, &d0) || !sm5_parse_operand(c, &s0))
         return false;
      sm5_store_dst(c, &d0, nir_frcp(b, sm5_load_src(c, &s0, false)), sat);
      break;
   }
   case SM5_OP_DP2:
   case SM5_OP_DP3:
   case SM5_OP_DP4: {
      if (!sm5_parse_operand(c, &d0) || !sm5_parse_operand(c, &s0) ||
          !sm5_parse_operand(c, &s1))
         return false;
      unsigned n = (op == SM5_OP_DP2) ? 2u : (op == SM5_OP_DP3) ? 3u : 4u;
      nir_def *a = nir_trim_vector(b, sm5_load_src(c, &s0, false), n);
      nir_def *bv = nir_trim_vector(b, sm5_load_src(c, &s1, false), n);
      nir_def *dot = nir_fdot(b, a, bv);
      sm5_store_dst(c, &d0, nir_replicate(b, dot, 4), sat);
      break;
   }
   case SM5_OP_MIN: {
      if (!sm5_parse_operand(c, &d0) || !sm5_parse_operand(c, &s0) ||
          !sm5_parse_operand(c, &s1))
         return false;
      sm5_store_dst(c, &d0,
                    nir_fmin(b, sm5_load_src(c, &s0, false),
                             sm5_load_src(c, &s1, false)),
                    sat);
      break;
   }
   case SM5_OP_MAX: {
      if (!sm5_parse_operand(c, &d0) || !sm5_parse_operand(c, &s0) ||
          !sm5_parse_operand(c, &s1))
         return false;
      sm5_store_dst(c, &d0,
                    nir_fmax(b, sm5_load_src(c, &s0, false),
                             sm5_load_src(c, &s1, false)),
                    sat);
      break;
   }
   case SM5_OP_SQRT: {
      if (!sm5_parse_operand(c, &d0) || !sm5_parse_operand(c, &s0))
         return false;
      sm5_store_dst(c, &d0, nir_fsqrt(b, sm5_load_src(c, &s0, false)), sat);
      break;
   }
   case SM5_OP_RSQ: {
      if (!sm5_parse_operand(c, &d0) || !sm5_parse_operand(c, &s0))
         return false;
      sm5_store_dst(c, &d0, nir_frsq(b, sm5_load_src(c, &s0, false)), sat);
      break;
   }
   case SM5_OP_EXP: {
      if (!sm5_parse_operand(c, &d0) || !sm5_parse_operand(c, &s0))
         return false;
      sm5_store_dst(c, &d0, nir_fexp2(b, sm5_load_src(c, &s0, false)), sat);
      break;
   }
   case SM5_OP_LOG: {
      if (!sm5_parse_operand(c, &d0) || !sm5_parse_operand(c, &s0))
         return false;
      sm5_store_dst(c, &d0, nir_flog2(b, sm5_load_src(c, &s0, false)), sat);
      break;
   }
   case SM5_OP_FRC: {
      if (!sm5_parse_operand(c, &d0) || !sm5_parse_operand(c, &s0))
         return false;
      sm5_store_dst(c, &d0, nir_ffract(b, sm5_load_src(c, &s0, false)), sat);
      break;
   }
   case SM5_OP_ROUND_NE: {
      if (!sm5_parse_operand(c, &d0) || !sm5_parse_operand(c, &s0))
         return false;
      sm5_store_dst(c, &d0, nir_fround_even(b, sm5_load_src(c, &s0, false)), sat);
      break;
   }
   case SM5_OP_ROUND_NI: {
      if (!sm5_parse_operand(c, &d0) || !sm5_parse_operand(c, &s0))
         return false;
      sm5_store_dst(c, &d0, nir_ffloor(b, sm5_load_src(c, &s0, false)), sat);
      break;
   }
   case SM5_OP_ROUND_PI: {
      if (!sm5_parse_operand(c, &d0) || !sm5_parse_operand(c, &s0))
         return false;
      sm5_store_dst(c, &d0, nir_fceil(b, sm5_load_src(c, &s0, false)), sat);
      break;
   }
   case SM5_OP_ROUND_Z: {
      if (!sm5_parse_operand(c, &d0) || !sm5_parse_operand(c, &s0))
         return false;
      sm5_store_dst(c, &d0, nir_ftrunc(b, sm5_load_src(c, &s0, false)), sat);
      break;
   }
   case SM5_OP_SINCOS: {
      if (!sm5_parse_operand(c, &d0) || !sm5_parse_operand(c, &d1) ||
          !sm5_parse_operand(c, &s0))
         return false;
      nir_def *a = sm5_load_src(c, &s0, false);
      if (d0.type != SM5_OPERAND_NULL)
         sm5_store_dst(c, &d0, nir_fsin(b, a), sat);
      if (d1.type != SM5_OPERAND_NULL)
         sm5_store_dst(c, &d1, nir_fcos(b, a), sat);
      break;
   }
   case SM5_OP_DERIV_RTX:
   case SM5_OP_DERIV_RTX_COARSE: {
      if (!sm5_parse_operand(c, &d0) || !sm5_parse_operand(c, &s0))
         return false;
      sm5_store_dst(c, &d0, nir_ddx_coarse(b, sm5_load_src(c, &s0, false)), sat);
      break;
   }
   case SM5_OP_DERIV_RTX_FINE: {
      if (!sm5_parse_operand(c, &d0) || !sm5_parse_operand(c, &s0))
         return false;
      sm5_store_dst(c, &d0, nir_ddx_fine(b, sm5_load_src(c, &s0, false)), sat);
      break;
   }
   case SM5_OP_DERIV_RTY:
   case SM5_OP_DERIV_RTY_COARSE: {
      if (!sm5_parse_operand(c, &d0) || !sm5_parse_operand(c, &s0))
         return false;
      sm5_store_dst(c, &d0, nir_ddy_coarse(b, sm5_load_src(c, &s0, false)), sat);
      break;
   }
   case SM5_OP_DERIV_RTY_FINE: {
      if (!sm5_parse_operand(c, &d0) || !sm5_parse_operand(c, &s0))
         return false;
      sm5_store_dst(c, &d0, nir_ddy_fine(b, sm5_load_src(c, &s0, false)), sat);
      break;
   }

   /* --- Comparisons (produce 0xFFFFFFFF / 0x00000000) --- */
   case SM5_OP_EQ:
   case SM5_OP_NE:
   case SM5_OP_LT:
   case SM5_OP_GE: {
      if (!sm5_parse_operand(c, &d0) || !sm5_parse_operand(c, &s0) ||
          !sm5_parse_operand(c, &s1))
         return false;
      nir_def *a = sm5_load_src(c, &s0, false);
      nir_def *bv = sm5_load_src(c, &s1, false);
      nir_def *cmp = (op == SM5_OP_EQ)   ? nir_feq(b, a, bv)
                     : (op == SM5_OP_NE) ? nir_fneu(b, a, bv)
                     : (op == SM5_OP_LT) ? nir_flt(b, a, bv)
                                         : nir_fge(b, a, bv);
      sm5_store_dst(c, &d0,
                    nir_bcsel(b, cmp, nir_imm_int(b, -1), nir_imm_int(b, 0)),
                    false);
      break;
   }
   case SM5_OP_IEQ:
   case SM5_OP_INE:
   case SM5_OP_ILT:
   case SM5_OP_IGE:
   case SM5_OP_ULT:
   case SM5_OP_UGE: {
      if (!sm5_parse_operand(c, &d0) || !sm5_parse_operand(c, &s0) ||
          !sm5_parse_operand(c, &s1))
         return false;
      nir_def *a = sm5_load_src(c, &s0, true);
      nir_def *bv = sm5_load_src(c, &s1, true);
      nir_def *cmp = (op == SM5_OP_IEQ)   ? nir_ieq(b, a, bv)
                     : (op == SM5_OP_INE) ? nir_ine(b, a, bv)
                     : (op == SM5_OP_ILT) ? nir_ilt(b, a, bv)
                     : (op == SM5_OP_IGE) ? nir_ige(b, a, bv)
                     : (op == SM5_OP_ULT) ? nir_ult(b, a, bv)
                                          : nir_uge(b, a, bv);
      sm5_store_dst(c, &d0,
                    nir_bcsel(b, cmp, nir_imm_int(b, -1), nir_imm_int(b, 0)),
                    false);
      break;
   }

   /* --- Conversions --- */
   case SM5_OP_FTOI: {
      if (!sm5_parse_operand(c, &d0) || !sm5_parse_operand(c, &s0))
         return false;
      nir_def *f = sm5_load_src(c, &s0, false);
      nir_def *is_nan = nir_fneu(b, f, f);
      nir_def *lo = nir_fle_imm(b, f, -2147483648.0f);
      nir_def *hi = nir_fge_imm(b, f, 2147483648.0f);
      nir_def *conv = nir_f2i32(b, f);
      nir_def *res = nir_bcsel(b, is_nan, nir_imm_int(b, 0),
                               nir_bcsel(b, lo, nir_imm_int(b, (int32_t)0x80000000u),
                                         nir_bcsel(b, hi, nir_imm_int(b, 0x7fffffff), conv)));
      sm5_store_dst(c, &d0, res, false);
      break;
   }
   case SM5_OP_FTOU: {
      if (!sm5_parse_operand(c, &d0) || !sm5_parse_operand(c, &s0))
         return false;
      nir_def *f = sm5_load_src(c, &s0, false);
      nir_def *is_nan = nir_fneu(b, f, f);
      nir_def *le0 = nir_fle_imm(b, f, 0.0f);
      nir_def *hi = nir_fge_imm(b, f, 4294967296.0f);
      nir_def *conv = nir_f2u32(b, f);
      nir_def *res = nir_bcsel(b, nir_ior(b, is_nan, le0), nir_imm_int(b, 0),
                               nir_bcsel(b, hi, nir_imm_int(b, -1), conv));
      sm5_store_dst(c, &d0, res, false);
      break;
   }
   case SM5_OP_ITOF: {
      if (!sm5_parse_operand(c, &d0) || !sm5_parse_operand(c, &s0))
         return false;
      sm5_store_dst(c, &d0, nir_i2f32(b, sm5_load_src(c, &s0, true)), sat);
      break;
   }
   case SM5_OP_UTOF: {
      if (!sm5_parse_operand(c, &d0) || !sm5_parse_operand(c, &s0))
         return false;
      sm5_store_dst(c, &d0, nir_u2f32(b, sm5_load_src(c, &s0, true)), sat);
      break;
   }
   case SM5_OP_F32TOF16: {
      if (!sm5_parse_operand(c, &d0) || !sm5_parse_operand(c, &s0))
         return false;
      nir_def *h = nir_f2f16(b, sm5_load_src(c, &s0, false));
      sm5_store_dst(c, &d0, nir_u2u32(b, h), false);
      break;
   }
   case SM5_OP_F16TOF32: {
      if (!sm5_parse_operand(c, &d0) || !sm5_parse_operand(c, &s0))
         return false;
      nir_def *h = nir_u2u16(b, sm5_load_src(c, &s0, true));
      sm5_store_dst(c, &d0, nir_f2f32(b, h), sat);
      break;
   }

   /* --- Integer & Bitwise ALU --- */
   case SM5_OP_IADD: {
      if (!sm5_parse_operand(c, &d0) || !sm5_parse_operand(c, &s0) ||
          !sm5_parse_operand(c, &s1))
         return false;
      sm5_store_dst(c, &d0,
                    nir_iadd(b, sm5_load_src(c, &s0, true),
                             sm5_load_src(c, &s1, true)),
                    false);
      break;
   }
   case SM5_OP_INEG: {
      if (!sm5_parse_operand(c, &d0) || !sm5_parse_operand(c, &s0))
         return false;
      sm5_store_dst(c, &d0, nir_ineg(b, sm5_load_src(c, &s0, true)), false);
      break;
   }
   case SM5_OP_IMAD:
   case SM5_OP_UMAD: {
      if (!sm5_parse_operand(c, &d0) || !sm5_parse_operand(c, &s0) ||
          !sm5_parse_operand(c, &s1) || !sm5_parse_operand(c, &s2))
         return false;
      nir_def *m = nir_imul(b, sm5_load_src(c, &s0, true),
                            sm5_load_src(c, &s1, true));
      sm5_store_dst(c, &d0, nir_iadd(b, m, sm5_load_src(c, &s2, true)), false);
      break;
   }
   case SM5_OP_IMUL:
   case SM5_OP_UMUL: {
      if (!sm5_parse_operand(c, &d0) || !sm5_parse_operand(c, &d1) ||
          !sm5_parse_operand(c, &s0) || !sm5_parse_operand(c, &s1))
         return false;
      nir_def *a = sm5_load_src(c, &s0, true);
      nir_def *bv = sm5_load_src(c, &s1, true);
      if (d0.type != SM5_OPERAND_NULL) {
         sm5_store_dst(c, &d0,
                       (op == SM5_OP_IMUL) ? nir_imul_high(b, a, bv)
                                           : nir_umul_high(b, a, bv),
                       false);
      }
      if (d1.type != SM5_OPERAND_NULL)
         sm5_store_dst(c, &d1, nir_imul(b, a, bv), false);
      break;
   }
   case SM5_OP_UDIV: {
      if (!sm5_parse_operand(c, &d0) || !sm5_parse_operand(c, &d1) ||
          !sm5_parse_operand(c, &s0) || !sm5_parse_operand(c, &s1))
         return false;
      nir_def *a = sm5_load_src(c, &s0, true);
      nir_def *bv = sm5_load_src(c, &s1, true);
      nir_def *bz = nir_ieq_imm(b, bv, 0);
      nir_def *safe_b = nir_bcsel(b, bz, nir_imm_int(b, 1), bv);
      if (d0.type != SM5_OPERAND_NULL)
         sm5_store_dst(c, &d0, nir_bcsel(b, bz, nir_imm_int(b, -1),
                                         nir_udiv(b, a, safe_b)),
                       false);
      if (d1.type != SM5_OPERAND_NULL)
         sm5_store_dst(c, &d1, nir_bcsel(b, bz, nir_imm_int(b, -1),
                                         nir_umod(b, a, safe_b)),
                       false);
      break;
   }
   case SM5_OP_UADDC: {
      if (!sm5_parse_operand(c, &d0) || !sm5_parse_operand(c, &d1) ||
          !sm5_parse_operand(c, &s0) || !sm5_parse_operand(c, &s1))
         return false;
      nir_def *a = sm5_load_src(c, &s0, true);
      nir_def *bv = sm5_load_src(c, &s1, true);
      nir_def *sum = nir_iadd(b, a, bv);
      if (d0.type != SM5_OPERAND_NULL)
         sm5_store_dst(c, &d0, sum, false);
      if (d1.type != SM5_OPERAND_NULL)
         sm5_store_dst(c, &d1, nir_b2iN(b, nir_ult(b, sum, a), a->bit_size),
                       false);
      break;
   }
   case SM5_OP_USUBB: {
      if (!sm5_parse_operand(c, &d0) || !sm5_parse_operand(c, &d1) ||
          !sm5_parse_operand(c, &s0) || !sm5_parse_operand(c, &s1))
         return false;
      nir_def *a = sm5_load_src(c, &s0, true);
      nir_def *bv = sm5_load_src(c, &s1, true);
      if (d0.type != SM5_OPERAND_NULL)
         sm5_store_dst(c, &d0, nir_isub(b, a, bv), false);
      if (d1.type != SM5_OPERAND_NULL)
         sm5_store_dst(c, &d1, nir_b2iN(b, nir_ult(b, a, bv), a->bit_size),
                       false);
      break;
   }
   case SM5_OP_IMIN:
   case SM5_OP_IMAX:
   case SM5_OP_UMIN:
   case SM5_OP_UMAX: {
      if (!sm5_parse_operand(c, &d0) || !sm5_parse_operand(c, &s0) ||
          !sm5_parse_operand(c, &s1))
         return false;
      nir_def *a = sm5_load_src(c, &s0, true);
      nir_def *bv = sm5_load_src(c, &s1, true);
      nir_def *r = (op == SM5_OP_IMIN)   ? nir_imin(b, a, bv)
                   : (op == SM5_OP_IMAX) ? nir_imax(b, a, bv)
                   : (op == SM5_OP_UMIN) ? nir_umin(b, a, bv)
                                         : nir_umax(b, a, bv);
      sm5_store_dst(c, &d0, r, false);
      break;
   }
   case SM5_OP_AND:
   case SM5_OP_OR:
   case SM5_OP_XOR: {
      if (!sm5_parse_operand(c, &d0) || !sm5_parse_operand(c, &s0) ||
          !sm5_parse_operand(c, &s1))
         return false;
      nir_def *a = sm5_load_src(c, &s0, true);
      nir_def *bv = sm5_load_src(c, &s1, true);
      nir_def *r = (op == SM5_OP_AND)  ? nir_iand(b, a, bv)
                   : (op == SM5_OP_OR) ? nir_ior(b, a, bv)
                                       : nir_ixor(b, a, bv);
      sm5_store_dst(c, &d0, r, false);
      break;
   }
   case SM5_OP_NOT: {
      if (!sm5_parse_operand(c, &d0) || !sm5_parse_operand(c, &s0))
         return false;
      sm5_store_dst(c, &d0, nir_inot(b, sm5_load_src(c, &s0, true)), false);
      break;
   }
   case SM5_OP_ISHL:
   case SM5_OP_ISHR:
   case SM5_OP_USHR: {
      if (!sm5_parse_operand(c, &d0) || !sm5_parse_operand(c, &s0) ||
          !sm5_parse_operand(c, &s1))
         return false;
      nir_def *a = sm5_load_src(c, &s0, true);
      nir_def *sh = nir_iand_imm(b, sm5_load_src(c, &s1, true), 0x1f);
      nir_def *r = (op == SM5_OP_ISHL)   ? nir_ishl(b, a, sh)
                   : (op == SM5_OP_ISHR) ? nir_ishr(b, a, sh)
                                         : nir_ushr(b, a, sh);
      sm5_store_dst(c, &d0, r, false);
      break;
   }
   case SM5_OP_COUNTBITS: {
      if (!sm5_parse_operand(c, &d0) || !sm5_parse_operand(c, &s0))
         return false;
      sm5_store_dst(c, &d0, nir_bit_count(b, sm5_load_src(c, &s0, true)), false);
      break;
   }
   case SM5_OP_BFREV: {
      if (!sm5_parse_operand(c, &d0) || !sm5_parse_operand(c, &s0))
         return false;
      sm5_store_dst(c, &d0, nir_bitfield_reverse(b, sm5_load_src(c, &s0, true)),
                    false);
      break;
   }
   case SM5_OP_FIRSTBIT_LO: {
      if (!sm5_parse_operand(c, &d0) || !sm5_parse_operand(c, &s0))
         return false;
      sm5_store_dst(c, &d0, nir_find_lsb(b, sm5_load_src(c, &s0, true)), false);
      break;
   }
   case SM5_OP_FIRSTBIT_HI: {
      if (!sm5_parse_operand(c, &d0) || !sm5_parse_operand(c, &s0))
         return false;
      /* D3D11 firstbit_hi counts from MSB (31 - find_msb), returning ~0u for 0. */
      nir_def *v = sm5_load_src(c, &s0, true);
      nir_def *msb = nir_ufind_msb(b, v);
      nir_def *res = nir_bcsel(b, nir_ieq_imm(b, v, 0), nir_imm_int(b, -1),
                               nir_isub(b, nir_imm_int(b, 31), msb));
      sm5_store_dst(c, &d0, res, false);
      break;
   }
   case SM5_OP_FIRSTBIT_SHI: {
      if (!sm5_parse_operand(c, &d0) || !sm5_parse_operand(c, &s0))
         return false;
      nir_def *v = sm5_load_src(c, &s0, true);
      nir_def *msb = nir_ifind_msb(b, v);
      nir_def *res = nir_bcsel(b, nir_ieq_imm(b, msb, -1), nir_imm_int(b, -1),
                               nir_isub(b, nir_imm_int(b, 31), msb));
      sm5_store_dst(c, &d0, res, false);
      break;
   }
   case SM5_OP_UBFE:
   case SM5_OP_IBFE: {
      if (!sm5_parse_operand(c, &d0) || !sm5_parse_operand(c, &s0) ||
          !sm5_parse_operand(c, &s1) || !sm5_parse_operand(c, &s2))
         return false;
      nir_def *width = nir_iand_imm(b, sm5_load_src(c, &s0, true), 0x1f);
      nir_def *off = nir_iand_imm(b, sm5_load_src(c, &s1, true), 0x1f);
      nir_def *val = sm5_load_src(c, &s2, true);
      nir_def *sum = nir_iadd(b, width, off);
      nir_def *shl = nir_isub(b, nir_imm_int(b, 32), sum);
      nir_def *shr = nir_isub(b, nir_imm_int(b, 32), width);
      nir_def *shifted = nir_ishl(b, val, shl);
      nir_def *in_range = (op == SM5_OP_UBFE) ? nir_ushr(b, shifted, shr)
                                              : nir_ishr(b, shifted, shr);
      nir_def *overflow = (op == SM5_OP_UBFE) ? nir_ushr(b, val, off)
                                              : nir_ishr(b, val, off);
      nir_def *r = nir_bcsel(b, nir_ieq_imm(b, width, 0), nir_imm_int(b, 0),
                             nir_bcsel(b, nir_ult_imm(b, sum, 32),
                                       in_range, overflow));
      sm5_store_dst(c, &d0, r, false);
      break;
   }
   case SM5_OP_BFI: {
      if (!sm5_parse_operand(c, &d0) || !sm5_parse_operand(c, &s0) ||
          !sm5_parse_operand(c, &s1) || !sm5_parse_operand(c, &s2) ||
          !sm5_parse_operand(c, &s3))
         return false;
      nir_def *width = nir_iand_imm(b, sm5_load_src(c, &s0, true), 0x1f);
      nir_def *off = nir_iand_imm(b, sm5_load_src(c, &s1, true), 0x1f);
      nir_def *ins = sm5_load_src(c, &s2, true);
      nir_def *base = sm5_load_src(c, &s3, true);
      nir_def *mask = nir_ishl(b, nir_iadd_imm(b, nir_ishl(b, nir_imm_int(b, 1), width), -1), off);
      nir_def *res = nir_ior(b, nir_iand(b, nir_ishl(b, ins, off), mask),
                             nir_iand(b, base, nir_inot(b, mask)));
      sm5_store_dst(c, &d0, res, false);
      break;
   }

   /* --- Texture / Sampling / Resource Info --- */
   case SM5_OP_SAMPLE:
   case SM5_OP_GATHER4:
   case SM5_OP_LOD: {
      if (!sm5_parse_operand(c, &d0) || !sm5_parse_operand(c, &s0) ||
          !sm5_parse_operand(c, &s1) || !sm5_parse_operand(c, &s2))
         return false;
      sm5_emit_tex(c, op, has_tex_offset, tex_offset, &d0, &s0, &s1, &s2, NULL, NULL);
      break;
   }
   case SM5_OP_SAMPLE_L:
   case SM5_OP_SAMPLE_B:
   case SM5_OP_SAMPLE_C:
   case SM5_OP_SAMPLE_C_LZ:
   case SM5_OP_GATHER4_C: {
      if (!sm5_parse_operand(c, &d0) || !sm5_parse_operand(c, &s0) ||
          !sm5_parse_operand(c, &s1) || !sm5_parse_operand(c, &s2) ||
          !sm5_parse_operand(c, &s3))
         return false;
      sm5_emit_tex(c, op, has_tex_offset, tex_offset, &d0, &s0, &s1, &s2, &s3, NULL);
      break;
   }
   case SM5_OP_SAMPLE_D: {
      if (!sm5_parse_operand(c, &d0) || !sm5_parse_operand(c, &s0) ||
          !sm5_parse_operand(c, &s1) || !sm5_parse_operand(c, &s2) ||
          !sm5_parse_operand(c, &s3) || !sm5_parse_operand(c, &s4))
         return false;
      sm5_emit_tex(c, op, has_tex_offset, tex_offset, &d0, &s0, &s1, &s2, &s3, &s4);
      break;
   }
   case SM5_OP_GATHER4_PO: {
      /* gather4_po dst, srcCoord, srcOffset, srcResource, srcSampler */
      if (!sm5_parse_operand(c, &d0) || !sm5_parse_operand(c, &s0) ||
          !sm5_parse_operand(c, &s1) || !sm5_parse_operand(c, &s2) ||
          !sm5_parse_operand(c, &s3))
         return false;
      sm5_emit_tex(c, op, false, tex_offset, &d0, &s0, &s2, &s3, &s1, NULL);
      break;
   }
   case SM5_OP_GATHER4_PO_C: {
      /* gather4_po_c dst, srcCoord, srcOffset, srcResource, srcSampler, srcRef */
      if (!sm5_parse_operand(c, &d0) || !sm5_parse_operand(c, &s0) ||
          !sm5_parse_operand(c, &s1) || !sm5_parse_operand(c, &s2) ||
          !sm5_parse_operand(c, &s3) || !sm5_parse_operand(c, &s4))
         return false;
      sm5_emit_tex(c, op, false, tex_offset, &d0, &s0, &s2, &s3, &s1, &s4);
      break;
   }
   case SM5_OP_LD: {
      if (!sm5_parse_operand(c, &d0) || !sm5_parse_operand(c, &s0) ||
          !sm5_parse_operand(c, &s1))
         return false;
      sm5_emit_tex(c, op, has_tex_offset, tex_offset, &d0, &s0, &s1, NULL, NULL, NULL);
      break;
   }
   case SM5_OP_LD_MS: {
      if (!sm5_parse_operand(c, &d0) || !sm5_parse_operand(c, &s0) ||
          !sm5_parse_operand(c, &s1) || !sm5_parse_operand(c, &s2))
         return false;
      sm5_emit_tex(c, op, has_tex_offset, tex_offset, &d0, &s0, &s1, NULL, &s2, NULL);
      break;
   }
   case SM5_OP_RESINFO: {
      if (!sm5_parse_operand(c, &d0) || !sm5_parse_operand(c, &s0) ||
          !sm5_parse_operand(c, &s1))
         return false;
      sm5_emit_resinfo(c, tok0, &d0, &s0, &s1);
      break;
   }
   case SM5_OP_BUFINFO: {
      if (!sm5_parse_operand(c, &d0) || !sm5_parse_operand(c, &s0))
         return false;
      uint32_t ssbo = 0, stride = 0;
      if (sm5_ssbo_index(c, &s0, &ssbo, &stride)) {
         nir_def *sz = nir_get_ssbo_size(b, 32, nir_imm_int(b, (int32_t)ssbo));
         if (stride > 0)
            sz = nir_udiv_imm(b, sz, stride);
         sm5_store_dst(c, &d0, nir_replicate(b, sz, 4), false);
      } else if (s0.type == SM5_OPERAND_UNORDERED_ACCESS_VIEW) {
         uint32_t u = s0.idx[0].imm;
         if (u < AURORA_MAX_UAV_SLOTS) {
            if (u + 1u > c->nir->info.num_images)
               c->nir->info.num_images = u + 1u;
            BITSET_SET(c->nir->info.images_used, u);
            nir_def *sz = nir_image_size(b, 1, 32, nir_imm_int(b, (int32_t)u),
                                         nir_imm_int(b, 0),
                                         .image_dim = GLSL_SAMPLER_DIM_BUF,
                                         .image_array = false);
            sm5_store_dst(c, &d0, nir_replicate(b, sz, 4), false);
         } else {
            sm5_store_dst(c, &d0, nir_imm_ivec4(b, 0, 0, 0, 0), false);
         }
      } else if (s0.type == SM5_OPERAND_RESOURCE) {
         struct sm5_operand lod0 = {
            .type = SM5_OPERAND_IMMEDIATE32, .num_comps = SM5_COMP_1,
         };
         sm5_emit_resinfo(c, 2u << 11, &d0, &lod0, &s0);
      } else {
         sm5_store_dst(c, &d0, nir_imm_ivec4(b, 0, 0, 0, 0), false);
      }
      break;
   }
   case SM5_OP_SAMPLE_INFO: {
      if (!sm5_parse_operand(c, &d0) || !sm5_parse_operand(c, &s0))
         return false;
      sm5_emit_sample_info(c, tok0, &d0, &s0);
      break;
   }
   case SM5_OP_SAMPLE_POS: {
      if (!sm5_parse_operand(c, &d0) || !sm5_parse_operand(c, &s0) ||
          !sm5_parse_operand(c, &s1))
         return false;
      sm5_emit_sample_pos(c, &d0, &s0, &s1);
      break;
   }
   case SM5_OP_EVAL_CENTROID: {
      if (!sm5_parse_operand(c, &d0) || !sm5_parse_operand(c, &s0))
         return false;
      sm5_emit_eval_interp(c, op, &d0, &s0, NULL);
      break;
   }
   case SM5_OP_EVAL_SAMPLE_INDEX:
   case SM5_OP_EVAL_SNAPPED: {
      if (!sm5_parse_operand(c, &d0) || !sm5_parse_operand(c, &s0) ||
          !sm5_parse_operand(c, &s1))
         return false;
      sm5_emit_eval_interp(c, op, &d0, &s0, &s1);
      break;
   }
   case SM5_OP_MSAD: {
      if (!sm5_parse_operand(c, &d0) || !sm5_parse_operand(c, &s0) ||
          !sm5_parse_operand(c, &s1) || !sm5_parse_operand(c, &s2))
         return false;
      sm5_emit_msad(c, &d0, &s0, &s1, &s2);
      break;
   }

   /* --- WDDM 1.3 Tiled Resource Feedback & Clamp Ops --- */
   case SM5_OP_GATHER4_FEEDBACK: {
      if (!sm5_parse_operand(c, &d0) || !sm5_parse_operand(c, &d1) ||
          !sm5_parse_operand(c, &s0) || !sm5_parse_operand(c, &s1) ||
          !sm5_parse_operand(c, &s2))
         return false;
      sm5_emit_tex(c, SM5_OP_GATHER4, has_tex_offset, tex_offset, &d0, &s0, &s1, &s2, NULL, NULL);
      sm5_store_dst(c, &d1, nir_imm_ivec4(b, -1, -1, -1, -1), false);
      break;
   }
   case SM5_OP_GATHER4_C_FEEDBACK: {
      if (!sm5_parse_operand(c, &d0) || !sm5_parse_operand(c, &d1) ||
          !sm5_parse_operand(c, &s0) || !sm5_parse_operand(c, &s1) ||
          !sm5_parse_operand(c, &s2) || !sm5_parse_operand(c, &s3))
         return false;
      sm5_emit_tex(c, SM5_OP_GATHER4_C, has_tex_offset, tex_offset, &d0, &s0, &s1, &s2, &s3, NULL);
      sm5_store_dst(c, &d1, nir_imm_ivec4(b, -1, -1, -1, -1), false);
      break;
   }
   case SM5_OP_GATHER4_PO_FEEDBACK: {
      if (!sm5_parse_operand(c, &d0) || !sm5_parse_operand(c, &d1) ||
          !sm5_parse_operand(c, &s0) || !sm5_parse_operand(c, &s1) ||
          !sm5_parse_operand(c, &s2) || !sm5_parse_operand(c, &s3))
         return false;
      sm5_emit_tex(c, SM5_OP_GATHER4_PO, false, tex_offset, &d0, &s0, &s2, &s3, &s1, NULL);
      sm5_store_dst(c, &d1, nir_imm_ivec4(b, -1, -1, -1, -1), false);
      break;
   }
   case SM5_OP_GATHER4_PO_C_FEEDBACK: {
      if (!sm5_parse_operand(c, &d0) || !sm5_parse_operand(c, &d1) ||
          !sm5_parse_operand(c, &s0) || !sm5_parse_operand(c, &s1) ||
          !sm5_parse_operand(c, &s2) || !sm5_parse_operand(c, &s3) ||
          !sm5_parse_operand(c, &s4))
         return false;
      sm5_emit_tex(c, SM5_OP_GATHER4_PO_C, false, tex_offset, &d0, &s0, &s2, &s3, &s1, &s4);
      sm5_store_dst(c, &d1, nir_imm_ivec4(b, -1, -1, -1, -1), false);
      break;
   }
   case SM5_OP_LD_FEEDBACK: {
      if (!sm5_parse_operand(c, &d0) || !sm5_parse_operand(c, &d1) ||
          !sm5_parse_operand(c, &s0) || !sm5_parse_operand(c, &s1))
         return false;
      sm5_emit_tex(c, SM5_OP_LD, has_tex_offset, tex_offset, &d0, &s0, &s1, NULL, NULL, NULL);
      sm5_store_dst(c, &d1, nir_imm_ivec4(b, -1, -1, -1, -1), false);
      break;
   }
   case SM5_OP_LD_MS_FEEDBACK: {
      if (!sm5_parse_operand(c, &d0) || !sm5_parse_operand(c, &d1) ||
          !sm5_parse_operand(c, &s0) || !sm5_parse_operand(c, &s1) ||
          !sm5_parse_operand(c, &s2))
         return false;
      sm5_emit_tex(c, SM5_OP_LD_MS, has_tex_offset, tex_offset, &d0, &s0, &s1, NULL, &s2, NULL);
      sm5_store_dst(c, &d1, nir_imm_ivec4(b, -1, -1, -1, -1), false);
      break;
   }
   case SM5_OP_LD_UAV_TYPED_FEEDBACK: {
      if (!sm5_parse_operand(c, &d0) || !sm5_parse_operand(c, &d1) ||
          !sm5_parse_operand(c, &s0) || !sm5_parse_operand(c, &s1))
         return false;
      sm5_emit_typed_uav(c, false, &d0, &s0, &s1);
      sm5_store_dst(c, &d1, nir_imm_ivec4(b, -1, -1, -1, -1), false);
      break;
   }
   case SM5_OP_LD_RAW_FEEDBACK: {
      if (!sm5_parse_operand(c, &d0) || !sm5_parse_operand(c, &d1) ||
          !sm5_parse_operand(c, &s0) || !sm5_parse_operand(c, &s1))
         return false;
      sm5_emit_raw_struct_load(c, false, &d0, &s0, NULL, &s1);
      sm5_store_dst(c, &d1, nir_imm_ivec4(b, -1, -1, -1, -1), false);
      break;
   }
   case SM5_OP_LD_STRUCTURED_FEEDBACK: {
      if (!sm5_parse_operand(c, &d0) || !sm5_parse_operand(c, &d1) ||
          !sm5_parse_operand(c, &s0) || !sm5_parse_operand(c, &s1) ||
          !sm5_parse_operand(c, &s2))
         return false;
      sm5_emit_raw_struct_load(c, true, &d0, &s0, &s1, &s2);
      sm5_store_dst(c, &d1, nir_imm_ivec4(b, -1, -1, -1, -1), false);
      break;
   }
   case SM5_OP_SAMPLE_L_FEEDBACK:
   case SM5_OP_SAMPLE_C_LZ_FEEDBACK: {
      if (!sm5_parse_operand(c, &d0) || !sm5_parse_operand(c, &d1) ||
          !sm5_parse_operand(c, &s0) || !sm5_parse_operand(c, &s1) ||
          !sm5_parse_operand(c, &s2) || !sm5_parse_operand(c, &s3))
         return false;
      enum sm5_opcode base_op = (op == SM5_OP_SAMPLE_L_FEEDBACK)
                                   ? SM5_OP_SAMPLE_L : SM5_OP_SAMPLE_C_LZ;
      sm5_emit_tex(c, base_op, has_tex_offset, tex_offset, &d0, &s0, &s1, &s2, &s3, NULL);
      sm5_store_dst(c, &d1, nir_imm_ivec4(b, -1, -1, -1, -1), false);
      break;
   }
   case SM5_OP_SAMPLE_CLAMP_FEEDBACK: {
      if (!sm5_parse_operand(c, &d0) || !sm5_parse_operand(c, &d1) ||
          !sm5_parse_operand(c, &s0) || !sm5_parse_operand(c, &s1) ||
          !sm5_parse_operand(c, &s2) || !sm5_parse_operand(c, &s3))
         return false;
      sm5_emit_tex(c, SM5_OP_SAMPLE, has_tex_offset, tex_offset, &d0, &s0, &s1, &s2, NULL, NULL);
      sm5_store_dst(c, &d1, nir_imm_ivec4(b, -1, -1, -1, -1), false);
      break;
   }
   case SM5_OP_SAMPLE_B_CLAMP_FEEDBACK:
   case SM5_OP_SAMPLE_C_CLAMP_FEEDBACK: {
      if (!sm5_parse_operand(c, &d0) || !sm5_parse_operand(c, &d1) ||
          !sm5_parse_operand(c, &s0) || !sm5_parse_operand(c, &s1) ||
          !sm5_parse_operand(c, &s2) || !sm5_parse_operand(c, &s3) ||
          !sm5_parse_operand(c, &s4))
         return false;
      enum sm5_opcode base_op = (op == SM5_OP_SAMPLE_B_CLAMP_FEEDBACK)
                                   ? SM5_OP_SAMPLE_B : SM5_OP_SAMPLE_C;
      sm5_emit_tex(c, base_op, has_tex_offset, tex_offset, &d0, &s0, &s1, &s2, &s3, NULL);
      sm5_store_dst(c, &d1, nir_imm_ivec4(b, -1, -1, -1, -1), false);
      break;
   }
   case SM5_OP_SAMPLE_D_CLAMP_FEEDBACK: {
      struct sm5_operand s5;
      if (!sm5_parse_operand(c, &d0) || !sm5_parse_operand(c, &d1) ||
          !sm5_parse_operand(c, &s0) || !sm5_parse_operand(c, &s1) ||
          !sm5_parse_operand(c, &s2) || !sm5_parse_operand(c, &s3) ||
          !sm5_parse_operand(c, &s4) || !sm5_parse_operand(c, &s5))
         return false;
      sm5_emit_tex(c, SM5_OP_SAMPLE_D, has_tex_offset, tex_offset, &d0, &s0, &s1, &s2, &s3, &s4);
      sm5_store_dst(c, &d1, nir_imm_ivec4(b, -1, -1, -1, -1), false);
      break;
   }
   case SM5_OP_CHECK_ACCESS_FULLY_MAPPED: {
      if (!sm5_parse_operand(c, &d0) || !sm5_parse_operand(c, &s0))
         return false;
      nir_def *st = sm5_load_src(c, &s0, true);
      nir_def *mapped = nir_ine_imm(b, st, 0);
      sm5_store_dst(c, &d0, nir_bcsel(b, mapped, nir_imm_int(b, -1),
                                      nir_imm_int(b, 0)),
                    false);
      break;
   }

   /* --- Double-Precision (FP64) ALU --- */
   case SM5_OP_DMOV: {
      if (!sm5_parse_operand(c, &d0) || !sm5_parse_operand(c, &s0))
         return false;
      nir_def *a[2];
      sm5_load_src_f64(c, &s0, a);
      sm5_store_dst_f64(c, &d0, a[0], a[1]);
      break;
   }
   case SM5_OP_DMOVC: {
      if (!sm5_parse_operand(c, &d0) || !sm5_parse_operand(c, &s0) ||
          !sm5_parse_operand(c, &s1) || !sm5_parse_operand(c, &s2))
         return false;
      nir_def *cond4 = sm5_load_src(c, &s0, true);
      nir_def *a[2], *bv[2];
      sm5_load_src_f64(c, &s1, a);
      sm5_load_src_f64(c, &s2, bv);
      nir_def *c0 = nir_ine_imm(b, nir_channel(b, cond4, 0), 0);
      nir_def *c1 = nir_ine_imm(b, nir_channel(b, cond4,
                                               (d0.write_mask == 0xcu) ? 0 : 1), 0);
      sm5_store_dst_f64(c, &d0,
                        nir_bcsel(b, c0, a[0], bv[0]),
                        nir_bcsel(b, c1, a[1], bv[1]));
      break;
   }
   case SM5_OP_DADD:
   case SM5_OP_DMUL:
   case SM5_OP_DDIV:
   case SM5_OP_DMIN:
   case SM5_OP_DMAX: {
      if (!sm5_parse_operand(c, &d0) || !sm5_parse_operand(c, &s0) ||
          !sm5_parse_operand(c, &s1))
         return false;
      nir_def *a[2], *bv[2], *r[2];
      sm5_load_src_f64(c, &s0, a);
      sm5_load_src_f64(c, &s1, bv);
      uint8_t m = d0.write_mask ? d0.write_mask : 0xfu;
      for (unsigned k = 0; k < 2; ++k) {
         bool need = (k == 0) ? ((m & 0x3u) != 0) : ((m & 0xcu) != 0);
         if (!need) {
            r[k] = nir_imm_int64(b, 0);
         } else if (op == SM5_OP_DADD) {
            r[k] = sm5_fp64_add(b, a[k], bv[k]);
         } else if (op == SM5_OP_DMUL) {
            r[k] = sm5_fp64_mul(b, a[k], bv[k]);
         } else if (op == SM5_OP_DDIV) {
            r[k] = sm5_fp64_div(b, a[k], bv[k]);
         } else {
            r[k] = sm5_fp64_min_max(b, op == SM5_OP_DMAX, a[k], bv[k]);
         }
      }
      sm5_store_dst_f64(c, &d0, r[0], r[1]);
      break;
   }
   case SM5_OP_DFMA: {
      if (!sm5_parse_operand(c, &d0) || !sm5_parse_operand(c, &s0) ||
          !sm5_parse_operand(c, &s1) || !sm5_parse_operand(c, &s2))
         return false;
      nir_def *a[2], *bv[2], *cv[2], *r[2];
      sm5_load_src_f64(c, &s0, a);
      sm5_load_src_f64(c, &s1, bv);
      sm5_load_src_f64(c, &s2, cv);
      uint8_t m = d0.write_mask ? d0.write_mask : 0xfu;
      for (unsigned k = 0; k < 2; ++k) {
         bool need = (k == 0) ? ((m & 0x3u) != 0) : ((m & 0xcu) != 0);
         r[k] = need ? sm5_fp64_add(b, sm5_fp64_mul(b, a[k], bv[k]), cv[k])
                     : nir_imm_int64(b, 0);
      }
      sm5_store_dst_f64(c, &d0, r[0], r[1]);
      break;
   }
   case SM5_OP_DRCP: {
      if (!sm5_parse_operand(c, &d0) || !sm5_parse_operand(c, &s0))
         return false;
      nir_def *a[2], *r[2];
      sm5_load_src_f64(c, &s0, a);
      uint8_t m = d0.write_mask ? d0.write_mask : 0xfu;
      r[0] = (m & 0x3u) ? sm5_fp64_rcp(b, a[0]) : nir_imm_int64(b, 0);
      r[1] = (m & 0xcu) ? sm5_fp64_rcp(b, a[1]) : nir_imm_int64(b, 0);
      sm5_store_dst_f64(c, &d0, r[0], r[1]);
      break;
   }
   case SM5_OP_DEQ:
   case SM5_OP_DNE:
   case SM5_OP_DLT:
   case SM5_OP_DGE: {
      if (!sm5_parse_operand(c, &d0) || !sm5_parse_operand(c, &s0) ||
          !sm5_parse_operand(c, &s1))
         return false;
      nir_def *a[2], *bv[2];
      sm5_load_src_f64(c, &s0, a);
      sm5_load_src_f64(c, &s1, bv);
      nir_def *r0 = sm5_fp64_cmp(b, op, a[0], bv[0]);
      nir_def *r1 = (util_bitcount(d0.write_mask) > 1)
                       ? sm5_fp64_cmp(b, op, a[1], bv[1])
                       : r0;
      sm5_store_dst_f64_to_u32(c, &d0, r0, r1);
      break;
   }
   case SM5_OP_DTOF:
   case SM5_OP_DTOI:
   case SM5_OP_DTOU: {
      if (!sm5_parse_operand(c, &d0) || !sm5_parse_operand(c, &s0))
         return false;
      nir_def *a[2];
      sm5_load_src_f64(c, &s0, a);
      bool need1 = util_bitcount(d0.write_mask) > 1;
      nir_def *r0 = (op == SM5_OP_DTOF) ? sm5_fp64_dtof(b, a[0])
                  : (op == SM5_OP_DTOI) ? sm5_fp64_dtoi(b, a[0])
                                        : sm5_fp64_dtou(b, a[0]);
      nir_def *r1 = !need1 ? r0
                  : (op == SM5_OP_DTOF) ? sm5_fp64_dtof(b, a[1])
                  : (op == SM5_OP_DTOI) ? sm5_fp64_dtoi(b, a[1])
                                        : sm5_fp64_dtou(b, a[1]);
      sm5_store_dst_f64_to_u32(c, &d0, r0, r1);
      break;
   }
   case SM5_OP_FTOD:
   case SM5_OP_ITOD:
   case SM5_OP_UTOD: {
      if (!sm5_parse_operand(c, &d0) || !sm5_parse_operand(c, &s0))
         return false;
      nir_def *v4 = sm5_load_src(c, &s0, op != SM5_OP_FTOD);
      uint8_t m = d0.write_mask ? d0.write_mask : 0xfu;
      nir_def *s_lo = nir_channel(b, v4, 0);
      nir_def *s_hi = nir_channel(b, v4, (m == 0xcu) ? 0 : 1);
      nir_def *r0 = (m & 0x3u)
                       ? ((op == SM5_OP_FTOD) ? sm5_fp64_ftod(b, s_lo)
                        : (op == SM5_OP_ITOD) ? sm5_fp64_itod(b, s_lo)
                                              : sm5_fp64_utod(b, s_lo))
                       : nir_imm_int64(b, 0);
      nir_def *r1 = (m & 0xcu)
                       ? ((op == SM5_OP_FTOD) ? sm5_fp64_ftod(b, s_hi)
                        : (op == SM5_OP_ITOD) ? sm5_fp64_itod(b, s_hi)
                                              : sm5_fp64_utod(b, s_hi))
                       : nir_imm_int64(b, 0);
      sm5_store_dst_f64(c, &d0, r0, r1);
      break;
   }

   /* --- Raw / Structured / Typed UAV / TGSM / Atomics / Sync --- */
   case SM5_OP_LD_RAW: {
      if (!sm5_parse_operand(c, &d0) || !sm5_parse_operand(c, &s0) ||
          !sm5_parse_operand(c, &s1))
         return false;
      sm5_emit_raw_struct_load(c, false, &d0, &s0, NULL, &s1);
      break;
   }
   case SM5_OP_LD_STRUCTURED: {
      if (!sm5_parse_operand(c, &d0) || !sm5_parse_operand(c, &s0) ||
          !sm5_parse_operand(c, &s1) || !sm5_parse_operand(c, &s2))
         return false;
      sm5_emit_raw_struct_load(c, true, &d0, &s0, &s1, &s2);
      break;
   }
   case SM5_OP_STORE_RAW: {
      if (!sm5_parse_operand(c, &d0) || !sm5_parse_operand(c, &s0) ||
          !sm5_parse_operand(c, &s1))
         return false;
      sm5_emit_raw_struct_store(c, false, &d0, &s0, NULL, &s1);
      break;
   }
   case SM5_OP_STORE_STRUCTURED: {
      if (!sm5_parse_operand(c, &d0) || !sm5_parse_operand(c, &s0) ||
          !sm5_parse_operand(c, &s1) || !sm5_parse_operand(c, &s2))
         return false;
      sm5_emit_raw_struct_store(c, true, &d0, &s0, &s1, &s2);
      break;
   }
   case SM5_OP_LD_UAV_TYPED: {
      if (!sm5_parse_operand(c, &d0) || !sm5_parse_operand(c, &s0) ||
          !sm5_parse_operand(c, &s1))
         return false;
      sm5_emit_typed_uav(c, false, &d0, &s0, &s1);
      break;
   }
   case SM5_OP_STORE_UAV_TYPED: {
      if (!sm5_parse_operand(c, &d0) || !sm5_parse_operand(c, &s0) ||
          !sm5_parse_operand(c, &s1))
         return false;
      sm5_emit_typed_uav(c, true, &d0, &s0, &s1);
      break;
   }
   case SM5_OP_ATOMIC_AND:
   case SM5_OP_ATOMIC_OR:
   case SM5_OP_ATOMIC_XOR:
   case SM5_OP_ATOMIC_CMP_STORE:
   case SM5_OP_ATOMIC_IADD:
   case SM5_OP_ATOMIC_IMAX:
   case SM5_OP_ATOMIC_IMIN:
   case SM5_OP_ATOMIC_UMAX:
   case SM5_OP_ATOMIC_UMIN:
      sm5_emit_atomic(c, op, false);
      break;
   case SM5_OP_IMM_ATOMIC_ALLOC:
   case SM5_OP_IMM_ATOMIC_CONSUME: {
      struct sm5_operand dst_ret = {0}, target = {0};
      if (!sm5_parse_operand(c, &dst_ret) || !sm5_parse_operand(c, &target))
         return false;
      if (target.type != SM5_OPERAND_UNORDERED_ACCESS_VIEW) {
         sm5_fail(c, "imm_atomic_alloc/consume target must be UAV");
         return false;
      }
      uint32_t u = target.idx[0].imm;
      if (u >= AURORA_MAX_UAV_SLOTS) {
         sm5_fail(c, "UAV counter slot out of range");
         return false;
      }
      uint32_t ssbo = 0;
      if (!sm5_alloc_ssbo_slot(c, AURORA_SSBO_KIND_UAV_COUNTER, u, &ssbo))
         return false;
      c->info.uav_counter_mask |= (UINT64_C(1) << u);
      c->nir->info.writes_memory = true;
      int32_t delta = (op == SM5_OP_IMM_ATOMIC_ALLOC) ? 1 : -1;
      nir_def *old = nir_ssbo_atomic(b, 32, nir_imm_int(b, (int32_t)ssbo),
                                     nir_imm_int(b, 0), nir_imm_int(b, delta),
                                     .atomic_op = nir_atomic_op_iadd);
      nir_def *res = (op == SM5_OP_IMM_ATOMIC_CONSUME)
                        ? nir_iadd_imm(b, old, -1)
                        : old;
      sm5_store_dst(c, &dst_ret, nir_vec4(b, res, res, res, res), false);
      break;
   }
   case SM5_OP_IMM_ATOMIC_IADD:
   case SM5_OP_IMM_ATOMIC_AND:
   case SM5_OP_IMM_ATOMIC_OR:
   case SM5_OP_IMM_ATOMIC_XOR:
   case SM5_OP_IMM_ATOMIC_EXCH:
   case SM5_OP_IMM_ATOMIC_CMP_EXCH:
   case SM5_OP_IMM_ATOMIC_IMAX:
   case SM5_OP_IMM_ATOMIC_IMIN:
   case SM5_OP_IMM_ATOMIC_UMAX:
   case SM5_OP_IMM_ATOMIC_UMIN:
      sm5_emit_atomic(c, op, true);
      break;
   case SM5_OP_SYNC: {
      mesa_scope exec_scope =
         (tok0 & SM5_SYNC_THREADS_IN_GROUP) ? SCOPE_WORKGROUP : SCOPE_NONE;
      mesa_scope mem_scope =
         (tok0 & SM5_SYNC_UAV_GLOBAL) ? SCOPE_DEVICE
         : ((tok0 & (SM5_SYNC_TGSM | SM5_SYNC_UAV_GROUP)) ? SCOPE_WORKGROUP
                                                          : SCOPE_NONE);
      nir_variable_mode modes = 0;
      if (tok0 & SM5_SYNC_TGSM)
         modes |= nir_var_mem_shared;
      if (tok0 & (SM5_SYNC_UAV_GROUP | SM5_SYNC_UAV_GLOBAL))
         modes |= nir_var_mem_ssbo | nir_var_image;
      nir_barrier(b, .execution_scope = exec_scope, .memory_scope = mem_scope,
                  .memory_semantics = mem_scope != SCOPE_NONE
                                         ? (NIR_MEMORY_ACQ_REL | NIR_MEMORY_MAKE_AVAILABLE |
                                            NIR_MEMORY_MAKE_VISIBLE)
                                         : 0,
                  .memory_modes = modes);
      break;
   }

   /* --- Control Flow --- */
   case SM5_OP_DISCARD: {
      if (!sm5_parse_operand(c, &s0))
         return false;
      nir_def *v = nir_channel(b, sm5_load_src(c, &s0, true), 0);
      nir_def *cond = sm5_decode_test_nz(tok0) ? nir_ine_imm(b, v, 0)
                                               : nir_ieq_imm(b, v, 0);
      nir_demote_if(b, cond);
      c->nir->info.fs.uses_discard = true;
      break;
   }
   case SM5_OP_IF: {
      if (!sm5_parse_operand(c, &s0))
         return false;
      if (c->cf_depth >= SM5_MAX_CF_DEPTH) {
         sm5_fail(c, "control flow nesting exceeded");
         return false;
      }
      nir_def *v = nir_channel(b, sm5_load_src(c, &s0, true), 0);
      nir_def *cond = sm5_decode_test_nz(tok0) ? nir_ine_imm(b, v, 0)
                                               : nir_ieq_imm(b, v, 0);
      nir_if *nif = nir_push_if(b, cond);
      c->cf[c->cf_depth++] = (struct sm5_cf_frame){.kind = SM5_CF_IF, .nif = nif};
      break;
   }
   case SM5_OP_ELSE: {
      if (c->cf_depth == 0 || c->cf[c->cf_depth - 1].kind != SM5_CF_IF) {
         sm5_fail(c, "unmatched else");
         return false;
      }
      nir_push_else(b, c->cf[c->cf_depth - 1].nif);
      break;
   }
   case SM5_OP_ENDIF: {
      if (c->cf_depth == 0 || c->cf[c->cf_depth - 1].kind != SM5_CF_IF) {
         sm5_fail(c, "unmatched endif");
         return false;
      }
      nir_pop_if(b, c->cf[--c->cf_depth].nif);
      break;
   }
   case SM5_OP_LOOP: {
      if (c->cf_depth >= SM5_MAX_CF_DEPTH) {
         sm5_fail(c, "control flow nesting exceeded");
         return false;
      }
      nir_loop *loop = nir_push_loop(b);
      c->cf[c->cf_depth++] = (struct sm5_cf_frame){.kind = SM5_CF_LOOP, .loop = loop};
      break;
   }
   case SM5_OP_ENDLOOP: {
      if (c->cf_depth == 0 || c->cf[c->cf_depth - 1].kind != SM5_CF_LOOP) {
         sm5_fail(c, "unmatched endloop");
         return false;
      }
      struct sm5_cf_frame f = c->cf[--c->cf_depth];
      nir_pop_loop(b, f.loop);
      if (f.nested_sub_ret && c->call_depth > 0) {
         nir_push_if(b, nir_load_var(b, c->sub_ret_var[c->call_depth - 1u]));
         nir_jump(b, nir_jump_break);
         nir_pop_if(b, NULL);
      }
      break;
   }
   case SM5_OP_BREAK: {
      nir_jump(b, nir_jump_break);
      break;
   }
   case SM5_OP_BREAKC: {
      if (!sm5_parse_operand(c, &s0))
         return false;
      nir_def *v = nir_channel(b, sm5_load_src(c, &s0, true), 0);
      nir_def *cond = sm5_decode_test_nz(tok0) ? nir_ine_imm(b, v, 0)
                                               : nir_ieq_imm(b, v, 0);
      nir_push_if(b, cond);
      nir_jump(b, nir_jump_break);
      nir_pop_if(b, NULL);
      break;
   }
   case SM5_OP_CONTINUE: {
      sm5_emit_continue_jump(c);
      break;
   }
   case SM5_OP_CONTINUEC: {
      if (!sm5_parse_operand(c, &s0))
         return false;
      nir_def *v = nir_channel(b, sm5_load_src(c, &s0, true), 0);
      nir_def *cond = sm5_decode_test_nz(tok0) ? nir_ine_imm(b, v, 0)
                                               : nir_ieq_imm(b, v, 0);
      nir_push_if(b, cond);
      sm5_emit_continue_jump(c);
      nir_pop_if(b, NULL);
      break;
   }
   case SM5_OP_CALL: {
      if (!sm5_parse_operand(c, &s0))
         return false;
      if (!sm5_inline_label(c, s0.idx[0].imm))
         return false;
      break;
   }
   case SM5_OP_CALLC: {
      if (!sm5_parse_operand(c, &s0) || !sm5_parse_operand(c, &s1))
         return false;
      nir_def *v = nir_channel(b, sm5_load_src(c, &s0, true), 0);
      nir_def *cond = sm5_decode_test_nz(tok0) ? nir_ine_imm(b, v, 0)
                                               : nir_ieq_imm(b, v, 0);
      nir_push_if(b, cond);
      bool ok = sm5_inline_label(c, s1.idx[0].imm);
      nir_pop_if(b, NULL);
      if (!ok)
         return false;
      break;
   }
   case SM5_OP_INTERFACE_CALL: {
      uint32_t fn_idx = 0;
      if (!sm5_read_u32(c, &fn_idx) || !sm5_parse_operand(c, &s0))
         return false;
      uint32_t iface_id = s0.idx[0].imm;
      if (iface_id < SM5_MAX_INTERFACES && c->interfaces[iface_id].defined &&
          c->interfaces[iface_id].num_tables > 0) {
         struct sm5_iface_decl *ifc = &c->interfaces[iface_id];
         if (ifc->num_tables == 1u) {
            uint32_t ft_id = ifc->tables[0];
            if (ft_id < SM5_MAX_FUNC_TABLES && c->func_tables[ft_id].defined &&
                fn_idx < c->func_tables[ft_id].count) {
               if (!sm5_inline_label(c, c->func_tables[ft_id].bodies[fn_idx]))
                  return false;
            }
         } else {
            /* Dynamic linkage dispatch: read runtime function-table ID (ft#)
             * for this interface slot from reserved Gallium CB slot 14. */
            c->info.uses_interfaces = true;
            if (c->nir->info.num_ubos <= AURORA_IFACE_CB_SLOT)
               c->nir->info.num_ubos = AURORA_IFACE_CB_SLOT + 1u;
            nir_def *slot = nir_imm_int(b, (int32_t)ifc->slot_base);
            if (s0.index_dim >= 2)
               slot = nir_iadd(b, slot, sm5_eval_index(c, &s0.idx[1]));
            nir_def *byte_off = nir_ishl_imm(b, slot, 2);
            nir_def *ft_sel = nir_load_ubo(
               b, 1, 32, nir_imm_int(b, (int32_t)AURORA_IFACE_CB_SLOT), byte_off,
               .align_mul = 4, .align_offset = 0, .range_base = 0,
               .range = AURORA_MAX_IFACE_SLOTS * 4u);
            unsigned open_ifs = 0;
            for (uint32_t k = 0; k < ifc->num_tables; ++k) {
               uint32_t ft_id = ifc->tables[k];
               if (k + 1u < ifc->num_tables) {
                  nir_push_if(b, nir_ieq_imm(b, ft_sel, (int32_t)ft_id));
                  if (ft_id < SM5_MAX_FUNC_TABLES &&
                      c->func_tables[ft_id].defined &&
                      fn_idx < c->func_tables[ft_id].count) {
                     if (!sm5_inline_label(c, c->func_tables[ft_id].bodies[fn_idx]))
                        return false;
                  }
                  nir_push_else(b, NULL);
                  open_ifs++;
               } else {
                  if (ft_id < SM5_MAX_FUNC_TABLES &&
                      c->func_tables[ft_id].defined &&
                      fn_idx < c->func_tables[ft_id].count) {
                     if (!sm5_inline_label(c, c->func_tables[ft_id].bodies[fn_idx]))
                        return false;
                  }
               }
            }
            while (open_ifs--)
               nir_pop_if(b, NULL);
         }
      }
      break;
   }
   case SM5_OP_SWITCH: {
      if (!sm5_parse_operand(c, &s0))
         return false;
      if (c->cf_depth >= SM5_MAX_CF_DEPTH) {
         sm5_fail(c, "control flow nesting exceeded");
         return false;
      }
      nir_def *sv = nir_channel(b, sm5_load_src(c, &s0, true), 0);
      nir_variable *matched =
         nir_local_variable_create(b->impl, glsl_bool_type(), "sw_matched");
      nir_store_var(b, matched, nir_imm_false(b), 1);
      nir_variable *sw_cont =
         nir_local_variable_create(b->impl, glsl_bool_type(), "sw_cont");
      nir_store_var(b, sw_cont, nir_imm_false(b), 1);
      nir_loop *loop = nir_push_loop(b);
      struct sm5_cf_frame *f = &c->cf[c->cf_depth++];
      memset(f, 0, sizeof(*f));
      f->kind = SM5_CF_SWITCH;
      f->loop = loop;
      f->sw_val = sv;
      f->sw_matched = matched;
      f->sw_continue = sw_cont;
      sm5_prescan_switch_cases(c, inst_end, f);
      break;
   }
   case SM5_OP_CASE: {
      if (!sm5_parse_operand(c, &s0))
         return false;
      if (c->cf_depth == 0 || c->cf[c->cf_depth - 1].kind != SM5_CF_SWITCH) {
         sm5_fail(c, "case outside switch");
         return false;
      }
      struct sm5_cf_frame *f = &c->cf[c->cf_depth - 1];
      sm5_close_switch_case(c, f);
      nir_def *cv = nir_channel(b, sm5_load_src(c, &s0, true), 0);
      nir_def *cond = nir_ior(b, nir_load_var(b, f->sw_matched),
                              nir_ieq(b, f->sw_val, cv));
      f->sw_cur_if = nir_push_if(b, cond);
      nir_store_var(b, f->sw_matched, nir_imm_true(b), 1);
      f->sw_in_case = true;
      break;
   }
   case SM5_OP_DEFAULT: {
      if (c->cf_depth == 0 || c->cf[c->cf_depth - 1].kind != SM5_CF_SWITCH) {
         sm5_fail(c, "default outside switch");
         return false;
      }
      struct sm5_cf_frame *f = &c->cf[c->cf_depth - 1];
      sm5_close_switch_case(c, f);
      nir_def *no_case = nir_imm_true(b);
      for (unsigned i = 0; i < f->sw_num_cases; ++i)
         no_case = nir_iand(b, no_case, nir_ine_imm(b, f->sw_val, (int32_t)f->sw_cases[i]));
      nir_def *cond = nir_ior(b, nir_load_var(b, f->sw_matched), no_case);
      f->sw_cur_if = nir_push_if(b, cond);
      nir_store_var(b, f->sw_matched, nir_imm_true(b), 1);
      f->sw_in_case = true;
      break;
   }
   case SM5_OP_ENDSWITCH: {
      if (c->cf_depth == 0 || c->cf[c->cf_depth - 1].kind != SM5_CF_SWITCH) {
         sm5_fail(c, "unmatched endswitch");
         return false;
      }
      struct sm5_cf_frame f = c->cf[--c->cf_depth];
      sm5_close_switch_case(c, &f);
      if (!nir_block_ends_in_jump(nir_cursor_current_block(b->cursor)))
         nir_jump(b, nir_jump_break);
      nir_pop_loop(b, f.loop);
      if (f.nested_sub_ret && c->call_depth > 0) {
         nir_push_if(b, nir_load_var(b, c->sub_ret_var[c->call_depth - 1u]));
         nir_jump(b, nir_jump_break);
         nir_pop_if(b, NULL);
      }
      if (f.sw_used_continue) {
         nir_push_if(b, nir_load_var(b, f.sw_continue));
         sm5_emit_continue_jump(c);
         nir_pop_if(b, NULL);
      }
      break;
   }
   /* --- Geometry Shader Emit / Cut --- */
   case SM5_OP_EMIT:
   case SM5_OP_EMIT_STREAM: {
      unsigned stream = 0;
      if (op == SM5_OP_EMIT_STREAM) {
         if (!sm5_parse_operand(c, &s0))
            return false;
         stream = s0.idx[0].imm & 3u;
      }
      sm5_flush_normal_outputs(c);
      nir_emit_vertex(b, stream);
      c->nir->info.gs.active_stream_mask |= (uint8_t)(1u << stream);
      break;
   }
   case SM5_OP_CUT:
   case SM5_OP_CUT_STREAM: {
      unsigned stream = 0;
      if (op == SM5_OP_CUT_STREAM) {
         if (!sm5_parse_operand(c, &s0))
            return false;
         stream = s0.idx[0].imm & 3u;
      }
      nir_end_primitive(b, stream);
      c->nir->info.gs.active_stream_mask |= (uint8_t)(1u << stream);
      break;
   }
   case SM5_OP_EMITTHENCUT:
   case SM5_OP_EMITTHENCUT_STREAM: {
      unsigned stream = 0;
      if (op == SM5_OP_EMITTHENCUT_STREAM) {
         if (!sm5_parse_operand(c, &s0))
            return false;
         stream = s0.idx[0].imm & 3u;
      }
      sm5_flush_normal_outputs(c);
      nir_emit_vertex(b, stream);
      nir_end_primitive(b, stream);
      c->nir->info.gs.active_stream_mask |= (uint8_t)(1u << stream);
      break;
   }

   case SM5_OP_RET: {
      if (c->call_depth > 0) {
         sm5_emit_sub_ret(c);
      } else if (c->stage == MESA_SHADER_TESS_CTRL && c->hs_phase_loop) {
         if (c->hs_phase == SM5_HS_PHASE_CP)
            sm5_hs_flush_cp_outputs(c);
         nir_jump(b, nir_jump_break);
      } else if (inst_end < c->main_end_pos) {
         /* Early return: leave accumulated outputs in their function_temp
          * shadow variables so nir_lower_returns() converges all return paths
          * into the single exit block before sm5_flush_normal_outputs() emits
          * shader output stores (required by AGX3B / G15S binary packing,
          * which rejects st_vary outside the terminal output block). */
         nir_jump(b, nir_jump_return);
      }
      break;
   }
   case SM5_OP_RETC: {
      if (!sm5_parse_operand(c, &s0))
         return false;
      nir_def *v = nir_channel(b, sm5_load_src(c, &s0, true), 0);
      nir_def *cond = sm5_decode_test_nz(tok0) ? nir_ine_imm(b, v, 0)
                                               : nir_ieq_imm(b, v, 0);
      nir_push_if(b, cond);
      if (c->call_depth > 0) {
         sm5_emit_sub_ret(c);
      } else if (c->stage == MESA_SHADER_TESS_CTRL && c->hs_phase_loop) {
         if (c->hs_phase == SM5_HS_PHASE_CP)
            sm5_hs_flush_cp_outputs(c);
         nir_jump(b, nir_jump_break);
      } else {
         nir_jump(b, nir_jump_return);
      }
      nir_pop_if(b, NULL);
      break;
   }

   default: {
      char msg[128];
      snprintf(msg, sizeof(msg), "unsupported SM5 opcode %u", (unsigned)op);
      sm5_fail(c, msg);
      return false;
   }
   }

   /* Always advance to exact instruction boundary so any trailing tokens stay aligned. */
   c->pos = inst_end;
   return !c->failed;
}

nir_shader *
aurora_sm5_to_nir_ex(const uint32_t *code, size_t max_dwords,
                     const struct aurora_sm5_sig_elem *in_sig,
                     unsigned num_in_sig,
                     const struct aurora_sm5_sig_elem *out_sig,
                     unsigned num_out_sig,
                     const struct aurora_sm5_sig_elem *patch_sig,
                     unsigned num_patch_sig,
                     const nir_shader_compiler_options *options,
                     struct aurora_sm5_info *info_out)
{
   if (!code || max_dwords < 2 || !options)
      return NULL;

   uint32_t ver_tok = code[0];
   uint32_t len_tok = code[1];
   if (len_tok < 2 || len_tok > max_dwords)
      return NULL;

   mesa_shader_stage stage;
   switch (sm5_decode_prog_type(ver_tok)) {
   case SM5_PROG_VS: stage = MESA_SHADER_VERTEX;    break;
   case SM5_PROG_PS: stage = MESA_SHADER_FRAGMENT;  break;
   case SM5_PROG_GS: stage = MESA_SHADER_GEOMETRY;  break;
   case SM5_PROG_HS: stage = MESA_SHADER_TESS_CTRL; break;
   case SM5_PROG_DS: stage = MESA_SHADER_TESS_EVAL; break;
   case SM5_PROG_CS: stage = MESA_SHADER_COMPUTE;   break;
   default:
      fprintf(stderr, "aurora_sm5_to_nir: unsupported shader type %u\n",
              (unsigned)sm5_decode_prog_type(ver_tok));
      return NULL;
   }

   struct sm5_ctx *c = calloc(1, sizeof(*c));
   if (!c)
      return NULL;

   c->code = code;
   c->num_dwords = len_tok;
   c->pos = 2;
   c->stage = stage;
   c->info.stage = stage;
   c->b = nir_builder_init_simple_shader(stage, options, "aurora_sm5_%s",
                                         mesa_shader_stage_name(stage));
   c->nir = c->b.shader;
   c->nir->info.internal = false;
   if (stage == MESA_SHADER_FRAGMENT) {
      c->nir->info.fs.origin_upper_left = true;
      c->nir->info.fs.pixel_center_integer = false;
   } else if (stage == MESA_SHADER_TESS_CTRL) {
      c->hs_out_cp_count = 1;
      c->nir->info.tess.tcs_vertices_out = 1;
   } else if (stage == MESA_SHADER_GEOMETRY) {
      c->gs_vertices_in = 1;
      c->nir->info.gs.invocations = 1;
      c->nir->info.gs.active_stream_mask = 1;
   }

   /* Seed input/output/patch signatures so sysvals & masks are known even before DCLs. */
   for (unsigned i = 0; i < num_in_sig; ++i) {
      uint32_t reg = in_sig[i].reg;
      if (reg < SM5_MAX_IO_REGS) {
         /* Every set bit is used as a channel index during register assembly. */
         if (in_sig[i].mask & ~0xfu) {
            sm5_fail(c, "input signature component out of range");
            goto fail;
         }
         uint8_t m = in_sig[i].mask ? in_sig[i].mask : 0xfu;
         c->inputs[reg].mask |= m;
         if (in_sig[i].sysval) {
            enum sm5_sysval_name sv = (enum sm5_sysval_name)in_sig[i].sysval;
            c->inputs[reg].sysval = sv;
            if (stage == MESA_SHADER_FRAGMENT && sv == SM5_NAME_SAMPLE_INDEX)
               c->nir->info.fs.uses_sample_shading = true;
            for (unsigned k = 0; k < 4; ++k) {
               if (m & (1u << k))
                  c->inputs[reg].comp_sysval[k] = sv;
            }
         }
      }
   }
   for (unsigned i = 0; i < num_out_sig; ++i) {
      uint32_t reg = out_sig[i].reg;
      if (reg < SM5_MAX_IO_REGS) {
         uint8_t m = out_sig[i].mask ? out_sig[i].mask : 0xfu;
         c->outputs[reg].mask |= m;
         if (out_sig[i].sysval) {
            enum sm5_sysval_name sv = (enum sm5_sysval_name)out_sig[i].sysval;
            c->outputs[reg].sysval = sv;
            for (unsigned k = 0; k < 4; ++k) {
               if (m & (1u << k))
                  c->outputs[reg].comp_sysval[k] = sv;
            }
         }
      }
   }
   for (unsigned i = 0; i < num_patch_sig; ++i) {
      uint32_t reg = patch_sig[i].reg;
      if (reg < SM5_MAX_IO_REGS) {
         uint8_t m = patch_sig[i].mask ? patch_sig[i].mask : 0xfu;
         c->patch_io[reg].mask |= m;
         if (patch_sig[i].sysval) {
            enum sm5_sysval_name sv = (enum sm5_sysval_name)patch_sig[i].sysval;
            for (unsigned k = 0; k < 4; ++k) {
               if (m & (1u << k))
                  c->patch_io[reg].comp_sysval[k] = sv;
            }
         }
      }
   }

   if (!sm5_prescan(c))
      goto fail;

   /* Materialize immediate constant buffer (if any) in entry block. */
   if (c->icb_vec4_count > 0 && c->icb_data) {
      c->icb_var = nir_local_variable_create(
         c->b.impl, glsl_array_type(glsl_uvec4_type(), c->icb_vec4_count, 0),
         "icb");
      for (uint32_t i = 0; i < c->icb_vec4_count; ++i) {
         const uint32_t *d = &c->icb_data[i * 4u];
         nir_deref_instr *deref = nir_build_deref_array_imm(
            &c->b, nir_build_deref_var(&c->b, c->icb_var), i);
         nir_store_deref(&c->b, deref,
                         nir_imm_ivec4(&c->b, (int32_t)d[0], (int32_t)d[1],
                                       (int32_t)d[2], (int32_t)d[3]),
                         0xf);
      }
   }

   /* Rasterizer Ordered Views: open top-level invocation interlock in FS. */
   if (stage == MESA_SHADER_FRAGMENT && c->has_rov) {
      c->info.uses_rov = true;
      nir_begin_invocation_interlock(&c->b);
   }

   while (c->pos < c->main_end_pos && !c->failed) {
      if (!sm5_translate_inst(c))
         goto fail;
   }

   if (c->cf_depth != 0) {
      sm5_fail(c, "unclosed control flow block at end of shader");
      goto fail;
   }

   sm5_ensure_clip_maps(c);

   if (stage == MESA_SHADER_TESS_CTRL) {
      sm5_hs_close_current_phase(c);
      sm5_hs_emit_cp_barrier(c);
      if (c->hs_patch_if) {
         sm5_hs_flush_patch_outputs(c);
         nir_pop_if(&c->b, c->hs_patch_if);
         c->hs_patch_if = NULL;
      }
   }

   /* Clean up NIR into SSA ready for Gallium Asahi (agx_shader_initialize runs
    * nir_lower_io itself with nir_lower_io_use_interpolated_input_intrinsics).
    * Lower early returns FIRST, then emit normal shader output stores once in
    * the single terminal exit block so nir_lower_vars_to_ssa merges all return
    * paths via phis and AGX3B (G15S) sees all st_vary instructions in
    * output_block (fixes Direct2D large-glyph outline VS shaders used for the
    * Windows 11 lock screen clock and sign-in avatar). */
   nir_shader *nir = c->nir;
   NIR_PASS(_, nir, nir_lower_returns);
   if (stage != MESA_SHADER_TESS_CTRL && stage != MESA_SHADER_GEOMETRY) {
      nir_function_impl *impl = nir_shader_get_entrypoint(nir);
      c->b = nir_builder_at(nir_after_impl(impl));
      if (!nir_block_ends_in_jump(nir_cursor_current_block(c->b.cursor)))
         sm5_flush_normal_outputs(c);
   }
   if (stage == MESA_SHADER_FRAGMENT && c->has_rov) {
      nir_function_impl *impl = nir_shader_get_entrypoint(nir);
      nir_builder end_b = nir_builder_at(nir_after_impl(impl));
      nir_end_invocation_interlock(&end_b);
   }
   {
      /* AGX's agx_emit_jump() only handles nir_jump_break / nir_jump_halt, not
       * nir_jump_continue. Eliminate all explicit continue jumps while all
       * mutable state is still in function_temp vars (no loop header phis). */
      nir_function_impl *impl = nir_shader_get_entrypoint(nir);
      if (sm5_lower_loop_continues_cf(&impl->body)) {
         nir_progress(true, impl, nir_metadata_none);
         NIR_PASS(_, nir, nir_lower_reg_intrinsics_to_ssa);
      }
   }
   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   /* Direct3D has no word for it, but applications draw a mesh again with
    * another shader and test for the same depth: a pass for depth alone and
    * then colour, or one more light. That needs the same bits from the same
    * instructions, whatever else the shaders compute. */
   nir_foreach_shader_out_variable(var, nir) {
      if (stage != MESA_SHADER_FRAGMENT &&
          var->data.location == VARYING_SLOT_POS)
         var->data.invariant = true;
   }
   NIR_PASS(_, nir, agx_nir_contract_invariant);
   NIR_PASS(_, nir, nir_opt_copy_prop);
   NIR_PASS(_, nir, nir_opt_dce);
   NIR_PASS(_, nir, nir_opt_constant_folding);
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
   if (c->num_out_clip || c->num_out_cull) {
      nir->info.clip_distance_array_size = (uint8_t)c->num_out_clip;
      nir->info.cull_distance_array_size = (uint8_t)c->num_out_cull;
   } else if (c->num_in_clip || c->num_in_cull) {
      nir->info.clip_distance_array_size = (uint8_t)c->num_in_clip;
      nir->info.cull_distance_array_size = (uint8_t)c->num_in_cull;
   }

   if (info_out)
      *info_out = c->info;

   free(c->temps);
   free(c);
   return nir;

fail:
   if (info_out) {
      *info_out = c->info;
      snprintf(info_out->err, sizeof(info_out->err), "%s (word %zu/%zu)",
               c->err[0] ? c->err : "unknown error", c->pos, c->num_dwords);
   }
   ralloc_free(c->nir);
   free(c->temps);
   free(c);
   return NULL;
}
