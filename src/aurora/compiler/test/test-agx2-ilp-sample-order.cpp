/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <gtest/gtest.h>
#include <vector>
#include "agx_test.h"

extern "C" {
#include "agx_compile.h"
#include "agx_nir.h"
#include "aurora/isa/disasm.h"
#include "compiler/nir/nir_builder.h"
}

namespace {

static unsigned
max_sample_to_wait_dist_disasm(uint8_t *bin, unsigned offset,
                               unsigned size)
{
   char *text = nullptr;
   size_t len = 0;
   FILE *fp = open_memstream(&text, &len);
   if (!fp)
      return 0;
   agx2_disassemble(bin + offset, size, fp);
   fclose(fp);

   unsigned line_idx = 0;
   int last_sample_line = -1;
   unsigned total_dist = 0;
   for (char *p = text; p && *p;) {
      char *nl = strchr(p, '\n');
      if (nl)
         *nl = '\0';
      if (strstr(p, "smpf") || strstr(p, "smpi") || strstr(p, "texture_sample") ||
          strstr(p, "texture_load")) {
         if (last_sample_line < 0)
            last_sample_line = (int)line_idx;
      } else if (strstr(p, "wait ") && last_sample_line >= 0) {
         total_dist += line_idx - (unsigned)last_sample_line;
         last_sample_line = -1;
      }
      line_idx++;
      p = nl ? nl + 1 : nullptr;
   }
   free(text);
   return total_dist;
}

static agx_shader_info
compile_g14g(nir_shader *nir, bool preprocess = true,
             unsigned *wait_dist_out = nullptr)
{
   if (preprocess)
      agx_preprocess_nir(nir);

   agx_shader_key key = {};
   agx_device_key_set_target(&key.dev, AGX_CHIP_G14G);
   key.no_preamble = true;
   key.reserved_preamble = 16;
   key.has_scratch = true;

   agx_shader_part part = {};
   const bool ok = agx_compile_shader_nir(nir, &key, &part);
   EXPECT_TRUE(ok);
   EXPECT_NE(part.binary, nullptr);

   if (wait_dist_out && part.binary) {
      *wait_dist_out = max_sample_to_wait_dist_disasm(
         static_cast<uint8_t *>(part.binary), part.info.main_offset,
         part.info.main_size);
   }

   agx_shader_info info = part.info;
   free(part.binary);
   return info;
}

static void
print_g14g_metrics(const char *name, const agx_shader_info &info)
{
   const unsigned occ =
      info.nr_gprs ? agx_occupancy_for_register_count(info.nr_gprs).max_threads
                   : 0;
   fprintf(stderr,
           "[G14G] %-28s instrs=%4u gprs=%3u occ=%4u sp=%u fl=%u "
           "waits=%2u nl_ovl=%3u nl_dist=%4u lp_ovl=%2u nl_mem_ovl=%3u "
           "lp_mem_ovl=%2u lp_mem_dist=%3u tex=%2u ld=%2u\n",
           name, info.stats.instrs, info.nr_gprs, occ, info.stats.spills,
           info.stats.fills, info.waits, info.nonloop_sample_overlaps,
           info.nonloop_sample_issue_dist, info.loop_sample_overlaps,
           info.nonloop_mem_overlaps, info.loop_mem_overlaps,
           info.loop_mem_issue_dist, info.stats.texture_operations,
           info.device_loads);
}

static nir_def *
emit_tex2d_auto(nir_builder *b, nir_def *uv, unsigned tex_idx,
                unsigned sampler_idx = 0)
{
   nir_tex_instr *tex = nir_tex_instr_create(b->shader, 1);
   tex->op = nir_texop_tex;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->dest_type = nir_type_float32;
   tex->coord_components = 2;
   tex->texture_index = tex_idx;
   tex->sampler_index = sampler_idx;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_backend1, uv);
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(b, &tex->instr);
   return &tex->def;
}

static nir_def *
emit_tex2d_lod(nir_builder *b, nir_def *uv, nir_def *lod, unsigned tex_idx,
               unsigned sampler_idx = 0, unsigned comps = 4)
{
   nir_tex_instr *tex = nir_tex_instr_create(b->shader, 2);
   tex->op = nir_texop_txl;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->dest_type = nir_type_float32;
   tex->coord_components = 2;
   tex->texture_index = tex_idx;
   tex->sampler_index = sampler_idx;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_backend1, uv);
   tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, lod);
   nir_def_init(&tex->instr, &tex->def, comps, 32);
   nir_builder_instr_insert(b, &tex->instr);
   return &tex->def;
}

static nir_def *
emit_shadow_2d_array_compare(nir_builder *b, nir_def *uv, nir_def *layer_u32,
                             nir_def *ref_z, unsigned tex_idx,
                             unsigned sampler_idx = 1)
{
   nir_def *coord =
      nir_vec3(b, nir_channel(b, uv, 0), nir_channel(b, uv, 1), layer_u32);
   nir_tex_instr *tex = nir_tex_instr_create(b->shader, 2);
   tex->op = nir_texop_tex;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->is_array = true;
   tex->is_shadow = true;
   tex->is_new_style_shadow = true;
   tex->dest_type = nir_type_float32;
   tex->coord_components = 3;
   tex->texture_index = tex_idx;
   tex->sampler_index = sampler_idx;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_backend1, coord);
   tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_comparator, ref_z);
   nir_def_init(&tex->instr, &tex->def, 1, 32);
   nir_builder_instr_insert(b, &tex->instr);
   return &tex->def;
}

static nir_def *
vec3_dot(nir_builder *b, nir_def *a, nir_def *c)
{
   nir_def *p = nir_fmul(b, a, c);
   return nir_fadd(b, nir_fadd(b, nir_channel(b, p, 0), nir_channel(b, p, 1)),
                   nir_channel(b, p, 2));
}

static nir_def *
vec3_normalize(nir_builder *b, nir_def *v)
{
   nir_def *len2 = nir_fmax(b, vec3_dot(b, v, v), nir_imm_float(b, 1e-6f));
   return nir_fmul(b, v, nir_frsq(b, len2));
}

/* GGX microfacet lighting contribution for one light. */
static nir_def *
ggx_light(nir_builder *b, nir_def *N, nir_def *V, nir_def *L, nir_def *albedo,
          nir_def *F0, nir_def *roughness, nir_def *metallic, nir_def *radiance)
{
   nir_def *H = vec3_normalize(b, nir_fadd(b, V, L));
   nir_def *NdotL = nir_fsat(b, vec3_dot(b, N, L));
   nir_def *NdotV = nir_fmax(b, vec3_dot(b, N, V), nir_imm_float(b, 1e-4f));
   nir_def *NdotH = nir_fsat(b, vec3_dot(b, N, H));
   nir_def *HdotV = nir_fsat(b, vec3_dot(b, H, V));

   nir_def *a = nir_fmul(b, roughness, roughness);
   nir_def *a2 = nir_fmul(b, a, a);
   nir_def *denom_d =
      nir_ffma(b, nir_fmul(b, NdotH, NdotH), nir_fadd_imm(b, a2, -1.0f),
               nir_imm_float(b, 1.0f));
   nir_def *D =
      nir_fmul(b, a2,
               nir_frcp(b, nir_fmax(b, nir_fmul(b, denom_d, denom_d),
                                    nir_imm_float(b, 1e-5f))));

   nir_def *k = nir_fmul_imm(b, nir_fadd_imm(b, roughness, 1.0f), 0.125f);
   nir_def *k_inv = nir_fsub(b, nir_imm_float(b, 1.0f), k);
   nir_def *gv = nir_fmul(b, NdotV, nir_frcp(b, nir_ffma(b, NdotV, k_inv, k)));
   nir_def *gl = nir_fmul(b, NdotL, nir_frcp(b, nir_ffma(b, NdotL, k_inv, k)));
   nir_def *G = nir_fmul(b, gv, gl);

   nir_def *om = nir_fsub(b, nir_imm_float(b, 1.0f), HdotV);
   nir_def *om2 = nir_fmul(b, om, om);
   nir_def *om5 = nir_fmul(b, nir_fmul(b, om2, om2), om);
   nir_def *F =
      nir_ffma(b, nir_fsub(b, nir_imm_vec3(b, 1.0f, 1.0f, 1.0f), F0), om5, F0);

   nir_def *spec_num = nir_fmul(b, nir_fmul(b, D, G), F);
   nir_def *spec_den =
      nir_fmax(b, nir_fmul_imm(b, nir_fmul(b, NdotV, NdotL), 4.0f),
               nir_imm_float(b, 1e-4f));
   nir_def *spec = nir_fmul(b, spec_num, nir_frcp(b, spec_den));

   nir_def *kD =
      nir_fmul(b, nir_fsub(b, nir_imm_vec3(b, 1.0f, 1.0f, 1.0f), F),
               nir_fsub(b, nir_imm_float(b, 1.0f), metallic));
   nir_def *diff = nir_fmul_imm(b, nir_fmul(b, kD, albedo), 0.318309886f);
   return nir_fmul(b, nir_fmul(b, nir_fadd(b, diff, spec), radiance), NdotL);
}

/* 1. Heavy PBR + 18-tap cascade-blended 2D_ARRAY textureSampleCompare FS
 *    (~1,200-1,700 inst, high register pressure ~200-248 halves). */
static nir_shader *
build_heavy_pbr_18tap_fs(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "heavy_pbr_18tap_fs");
   b.shader->info.io_lowered = true;

   nir_def *ubo_ptr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *light_ptr = nir_load_preamble(&b, 1, 64, .base = 4);
   nir_def *mat_ptr = nir_load_preamble(&b, 1, 64, .base = 8);
   nir_def *fc = nir_load_frag_coord(&b);
   nir_def *uv = nir_fmul_imm(&b, nir_channels(&b, fc, 0x3), 1.0f / 1024.0f);
   nir_def *pix_idx =
      nir_iadd(&b, nir_f2u32(&b, nir_channel(&b, fc, 0)),
               nir_imul_imm(&b, nir_f2u32(&b, nir_channel(&b, fc, 1)), 17));
   nir_def *dyn_off =
      nir_u2u64(&b, nir_ishl_imm(&b, nir_iand_imm(&b, pix_idx, 15), 4));

   /* Load dynamic per-pixel / cluster lighting and basis data that remains live
    * across the 18-tap shadow PCF and multi-light GGX loop so register pressure
    * sits in the 233-248 half band typical of heavy WebGPU PBR shaders. */
   std::vector<nir_def *> live_vecs;
   for (unsigned i = 0; i < 24; ++i) {
      nir_def *addr =
         nir_iadd(&b, nir_iadd_imm(&b, ubo_ptr, (uint64_t)i * 16), dyn_off);
      live_vecs.push_back(nir_load_global(&b, 4, 32, addr, .align_mul = 16));
   }

   nir_def *world_pos = nir_channels(&b, live_vecs[0], 0x7);
   nir_def *cam_pos = nir_channels(&b, live_vecs[1], 0x7);
   nir_def *base_N = vec3_normalize(&b, nir_channels(&b, live_vecs[2], 0x7));
   nir_def *base_T = vec3_normalize(&b, nir_channels(&b, live_vecs[3], 0x7));
   nir_def *base_B = vec3_normalize(&b, nir_channels(&b, live_vecs[4], 0x7));
   nir_def *sun_dir = vec3_normalize(&b, nir_channels(&b, live_vecs[5], 0x7));
   nir_def *sun_col = nir_channels(&b, live_vecs[6], 0x7);
   nir_def *sh_uv0 = nir_channels(&b, live_vecs[7], 0x3);
   nir_def *sh_z0 = nir_channel(&b, live_vecs[7], 2);
   nir_def *sh_uv1 = nir_channels(&b, live_vecs[8], 0x3);
   nir_def *sh_z1 = nir_channel(&b, live_vecs[8], 2);
   nir_def *cascade_blend = nir_fsat(&b, nir_channel(&b, live_vecs[8], 3));
   nir_def *layer0 = nir_iand_imm(&b, pix_idx, 3);
   nir_def *layer1 = nir_iadd_imm(&b, layer0, 1);

   /* 4 PBR material texture reads */
   nir_def *tex_albedo = emit_tex2d_auto(&b, uv, 0, 0);
   nir_def *tex_norm = emit_tex2d_auto(&b, uv, 1, 0);
   nir_def *tex_mr = emit_tex2d_auto(&b, uv, 2, 0);
   nir_def *tex_emiss = emit_tex2d_auto(&b, uv, 3, 0);

   nir_def *mat_tint = nir_load_global(&b, 4, 32, mat_ptr, .align_mul = 16);
   nir_def *albedo = nir_fmul(&b, nir_channels(&b, tex_albedo, 0x7),
                              nir_channels(&b, mat_tint, 0x7));
   nir_def *ts_n = nir_fadd_imm(&b, nir_fmul_imm(&b, nir_channels(&b, tex_norm, 0x7), 2.0f), -1.0f);
   nir_def *N = vec3_normalize(
      &b,
      nir_fadd(&b,
               nir_fadd(&b, nir_fmul(&b, base_T, nir_channel(&b, ts_n, 0)),
                        nir_fmul(&b, base_B, nir_channel(&b, ts_n, 1))),
               nir_fmul(&b, base_N, nir_channel(&b, ts_n, 2))));
   nir_def *V = vec3_normalize(&b, nir_fsub(&b, cam_pos, world_pos));
   nir_def *roughness =
      nir_fmax(&b, nir_channel(&b, tex_mr, 1), nir_imm_float(&b, 0.045f));
   nir_def *metallic = nir_fsat(&b, nir_channel(&b, tex_mr, 2));
   nir_def *ao = nir_channel(&b, tex_mr, 0);
   nir_def *F0 =
      nir_flrp(&b, nir_imm_vec3(&b, 0.04f, 0.04f, 0.04f), albedo, metallic);

   /* Pre-compute per-light basis/attenuation vectors BEFORE the 18-tap shadow
    * PCF (using N/V/albedo) and also fold their dot products into the shadow
    * reference bias so they stay live across the 18-tap shadow block, placing
    * peak register demand in the 233..256 half top tier without spilling. */
   std::vector<nir_def *> pre_sh;
   nir_def *bias_acc = nir_imm_float(&b, 0.0f);
   for (unsigned i = 9; i < live_vecs.size(); ++i) {
      nir_def *v3 = nir_channels(&b, live_vecs[i], 0x7);
      nir_def *w = nir_channel(&b, live_vecs[i], 3);
      nir_def *term = nir_ffma(&b, v3, N, nir_fmul(&b, albedo, w));
      pre_sh.push_back(term);
      bias_acc = nir_ffma(&b, nir_channel(&b, term, 0),
                          nir_imm_float(&b, 1e-4f), bias_acc);
   }
   sh_z0 = nir_fadd(&b, sh_z0, bias_acc);
   sh_z1 = nir_fadd(&b, sh_z1, bias_acc);

   /* 18-tap cascade-blended 2D_ARRAY textureSampleCompare shadow PCF:
    * 3x3 taps in cascade c0 + 3x3 taps in cascade c1. */
   static const float pcf_w[9] = {
      0.0625f, 0.125f, 0.0625f,
      0.125f,  0.25f,  0.125f,
      0.0625f, 0.125f, 0.0625f,
   };
   nir_def *texel = nir_imm_float(&b, 1.0f / 2048.0f);
   nir_def *s0 = nir_imm_float(&b, 0.0f);
   nir_def *s1 = nir_imm_float(&b, 0.0f);
   for (int dy = -1; dy <= 1; ++dy) {
      for (int dx = -1; dx <= 1; ++dx) {
         const unsigned idx = (dy + 1) * 3 + (dx + 1);
         nir_def *off = nir_vec2(&b, nir_fmul_imm(&b, texel, (float)dx),
                                 nir_fmul_imm(&b, texel, (float)dy));
         nir_def *t0 = emit_shadow_2d_array_compare(
            &b, nir_fadd(&b, sh_uv0, off), layer0, sh_z0, 4, 1);
         s0 = nir_ffma(&b, t0, nir_imm_float(&b, pcf_w[idx]), s0);
      }
   }
   for (int dy = -1; dy <= 1; ++dy) {
      for (int dx = -1; dx <= 1; ++dx) {
         const unsigned idx = (dy + 1) * 3 + (dx + 1);
         nir_def *off = nir_vec2(&b, nir_fmul_imm(&b, texel, (float)dx * 1.5f),
                                 nir_fmul_imm(&b, texel, (float)dy * 1.5f));
         nir_def *t1 = emit_shadow_2d_array_compare(
            &b, nir_fadd(&b, sh_uv1, off), layer1, sh_z1, 4, 1);
         s1 = nir_ffma(&b, t1, nir_imm_float(&b, pcf_w[idx]), s1);
      }
   }
   nir_def *shadow = nir_flrp(&b, s0, s1, cascade_blend);

   /* Directional sun + 13 local point lights + hemisphere IBL */
   nir_def *color =
      nir_fmul(&b, ggx_light(&b, N, V, sun_dir, albedo, F0, roughness, metallic, sun_col),
               shadow);

   for (unsigned li = 0; li < 13; ++li) {
      nir_def *lpos_r = nir_load_global(
         &b, 4, 32, nir_iadd_imm(&b, light_ptr, (uint64_t)(li * 32)),
         .align_mul = 16);
      nir_def *lcol_i = nir_load_global(
         &b, 4, 32, nir_iadd_imm(&b, light_ptr, (uint64_t)(li * 32 + 16)),
         .align_mul = 16);
      nir_def *to_l = nir_fsub(&b, nir_channels(&b, lpos_r, 0x7), world_pos);
      nir_def *dist2 = nir_fmax(&b, vec3_dot(&b, to_l, to_l), nir_imm_float(&b, 1e-4f));
      nir_def *L = nir_fmul(&b, to_l, nir_frsq(&b, dist2));
      nir_def *att = nir_frcp(&b, nir_ffma(&b, dist2, nir_channel(&b, lpos_r, 3),
                                           nir_imm_float(&b, 1.0f)));
      nir_def *rad =
         nir_fmul(&b, nir_channels(&b, lcol_i, 0x7),
                  nir_fmul(&b, att, nir_channel(&b, lcol_i, 3)));
      color = nir_fadd(
         &b, color,
         ggx_light(&b, N, V, L, albedo, F0, roughness, metallic, rad));
   }

   /* Consume the pre-computed SH/IBL vectors after PBR lighting so they stay
    * genuinely live across the shadow PCF and lighting passes. */
   nir_def *env_acc = nir_channels(&b, tex_emiss, 0x7);
   for (unsigned i = 0; i < pre_sh.size(); ++i) {
      env_acc = nir_ffma(&b, pre_sh[i], shadow, env_acc);
   }
   color = nir_ffma(&b, env_acc, ao, color);

   /* ACES filmic tonemap */
   nir_def *c_num = nir_fmul(
      &b, color,
      nir_ffma(&b, color, nir_imm_float(&b, 2.51f), nir_imm_float(&b, 0.03f)));
   nir_def *c_den =
      nir_ffma(&b, color, nir_imm_float(&b, 2.43f), nir_imm_float(&b, 0.59f));
   c_den = nir_ffma(&b, color, c_den, nir_imm_float(&b, 0.14f));
   nir_def *mapped = nir_fsat(&b, nir_fmul(&b, c_num, nir_frcp(&b, c_den)));
   nir_def *out = nir_vec4(&b, nir_channel(&b, mapped, 0),
                           nir_channel(&b, mapped, 1),
                           nir_channel(&b, mapped, 2),
                           nir_channel(&b, tex_albedo, 3));
   nir_store_local_pixel_agx(&b, nir_f2f16(&b, out),
                             nir_imm_intN_t(&b, 0xff, 16), nir_undef(&b, 2, 16),
                             .base = 0, .write_mask = 0xf,
                             .format = PIPE_FORMAT_R16_FLOAT);
   return b.shader;
}

/* 2. 9-tap single-cascade 2D_ARRAY textureSampleCompare PBR FS. */
static nir_shader *
build_9tap_shadow_pbr_fs(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "pbr_9tap_shadow_fs");
   b.shader->info.io_lowered = true;

   nir_def *ubo_ptr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *fc = nir_load_frag_coord(&b);
   nir_def *uv = nir_fmul_imm(&b, nir_channels(&b, fc, 0x3), 1.0f / 1024.0f);
   nir_def *layer = nir_iand_imm(&b, nir_f2u32(&b, nir_channel(&b, fc, 0)), 3);

   nir_def *v0 = nir_load_global(&b, 4, 32, ubo_ptr, .align_mul = 16);
   nir_def *v1 =
      nir_load_global(&b, 4, 32, nir_iadd_imm(&b, ubo_ptr, 16), .align_mul = 16);
   nir_def *v2 =
      nir_load_global(&b, 4, 32, nir_iadd_imm(&b, ubo_ptr, 32), .align_mul = 16);
   nir_def *v3 =
      nir_load_global(&b, 4, 32, nir_iadd_imm(&b, ubo_ptr, 48), .align_mul = 16);

   nir_def *N = vec3_normalize(&b, nir_channels(&b, v0, 0x7));
   nir_def *V = vec3_normalize(&b, nir_channels(&b, v1, 0x7));
   nir_def *L = vec3_normalize(&b, nir_channels(&b, v2, 0x7));
   nir_def *sh_uv = nir_channels(&b, v3, 0x3);
   nir_def *sh_z = nir_channel(&b, v3, 2);

   nir_def *tex_albedo = emit_tex2d_auto(&b, uv, 0, 0);
   nir_def *tex_norm = emit_tex2d_auto(&b, uv, 1, 0);
   nir_def *tex_mr = emit_tex2d_auto(&b, uv, 2, 0);
   nir_def *tex_ao = emit_tex2d_auto(&b, uv, 3, 0);

   nir_def *albedo = nir_channels(&b, tex_albedo, 0x7);
   N = vec3_normalize(&b, nir_fadd(&b, N, nir_channels(&b, tex_norm, 0x7)));
   nir_def *roughness =
      nir_fmax(&b, nir_channel(&b, tex_mr, 1), nir_imm_float(&b, 0.05f));
   nir_def *metallic = nir_fsat(&b, nir_channel(&b, tex_mr, 2));
   nir_def *F0 =
      nir_flrp(&b, nir_imm_vec3(&b, 0.04f, 0.04f, 0.04f), albedo, metallic);

   static const float pcf_w[9] = {
      0.0625f, 0.125f, 0.0625f,
      0.125f,  0.25f,  0.125f,
      0.0625f, 0.125f, 0.0625f,
   };
   nir_def *texel = nir_imm_float(&b, 1.0f / 2048.0f);
   nir_def *shadow = nir_imm_float(&b, 0.0f);
   for (int dy = -1; dy <= 1; ++dy) {
      for (int dx = -1; dx <= 1; ++dx) {
         const unsigned idx = (dy + 1) * 3 + (dx + 1);
         nir_def *off = nir_vec2(&b, nir_fmul_imm(&b, texel, (float)dx),
                                 nir_fmul_imm(&b, texel, (float)dy));
         nir_def *tap = emit_shadow_2d_array_compare(
            &b, nir_fadd(&b, sh_uv, off), layer, sh_z, 4, 1);
         shadow = nir_ffma(&b, tap, nir_imm_float(&b, pcf_w[idx]), shadow);
      }
   }

   nir_def *lit =
      nir_fmul(&b,
               ggx_light(&b, N, V, L, albedo, F0, roughness, metallic,
                         nir_imm_vec3(&b, 2.5f, 2.3f, 2.0f)),
               shadow);
   nir_def *amb =
      nir_fmul(&b, nir_fmul(&b, albedo, nir_channels(&b, tex_ao, 0x7)),
               nir_imm_float(&b, 0.25f));
   nir_def *col = nir_fsat(&b, nir_fadd(&b, lit, amb));
   nir_def *out = nir_vec4(&b, nir_channel(&b, col, 0), nir_channel(&b, col, 1),
                           nir_channel(&b, col, 2),
                           nir_channel(&b, tex_albedo, 3));
   nir_store_local_pixel_agx(&b, nir_f2f16(&b, out),
                             nir_imm_intN_t(&b, 0xff, 16), nir_undef(&b, 2, 16),
                             .base = 0, .write_mask = 0xf,
                             .format = PIPE_FORMAT_R16_FLOAT);
   return b.shader;
}

/* 3. 16-tap textureLod + VBO/UBO device-load bone-skinning VS. */
static nir_shader *
build_bone_skinning_16tap_vs(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "bone_skinning_16tap_vs");
   b.shader->info.io_lowered = true;
   b.shader->info.outputs_written = VARYING_BIT_POS | VARYING_BIT_VAR(0) |
                                    VARYING_BIT_VAR(1) | VARYING_BIT_VAR(2);

   nir_def *vbo_ptr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *inst_ptr = nir_load_preamble(&b, 1, 64, .base = 4);
   nir_def *cam_ptr = nir_load_preamble(&b, 1, 64, .base = 8);
   nir_def *inv_w = nir_load_preamble(&b, 1, 32, .base = 12);
   nir_def *inv_h = nir_load_preamble(&b, 1, 32, .base = 14);

   nir_def *vid = nir_load_vertex_id(&b);
   nir_def *iid = nir_load_instance_id(&b);

   /* Per-vertex attributes from VBO (64 bytes/vertex) */
   nir_def *vbase = nir_iadd(&b, vbo_ptr, nir_u2u64(&b, nir_imul_imm(&b, vid, 64)));
   nir_def *pos_u = nir_load_global(&b, 4, 32, vbase, .align_mul = 16);
   nir_def *nrm_v =
      nir_load_global(&b, 4, 32, nir_iadd_imm(&b, vbase, 16), .align_mul = 16);
   nir_def *joints =
      nir_load_global(&b, 4, 32, nir_iadd_imm(&b, vbase, 32), .align_mul = 16);
   nir_def *weights =
      nir_load_global(&b, 4, 32, nir_iadd_imm(&b, vbase, 48), .align_mul = 16);

   /* Per-instance matrix + animation row from instance SSBO (80 bytes/instance) */
   nir_def *ibase =
      nir_iadd(&b, inst_ptr, nir_u2u64(&b, nir_imul_imm(&b, iid, 80)));
   nir_def *inst_m0 = nir_load_global(&b, 4, 32, ibase, .align_mul = 16);
   nir_def *inst_m1 =
      nir_load_global(&b, 4, 32, nir_iadd_imm(&b, ibase, 16), .align_mul = 16);
   nir_def *inst_m2 =
      nir_load_global(&b, 4, 32, nir_iadd_imm(&b, ibase, 32), .align_mul = 16);
   nir_def *inst_m3 =
      nir_load_global(&b, 4, 32, nir_iadd_imm(&b, ibase, 48), .align_mul = 16);
   nir_def *anim_meta =
      nir_load_global(&b, 4, 32, nir_iadd_imm(&b, ibase, 64), .align_mul = 16);

   /* Camera view-projection matrix from UBO */
   nir_def *vp0 = nir_load_global(&b, 4, 32, cam_ptr, .align_mul = 16);
   nir_def *vp1 =
      nir_load_global(&b, 4, 32, nir_iadd_imm(&b, cam_ptr, 16), .align_mul = 16);
   nir_def *vp2 =
      nir_load_global(&b, 4, 32, nir_iadd_imm(&b, cam_ptr, 32), .align_mul = 16);
   nir_def *vp3 =
      nir_load_global(&b, 4, 32, nir_iadd_imm(&b, cam_ptr, 48), .align_mul = 16);

   /* 4 bones x 4 matrix rows = 16 textureLod vec4 fetches from bone palette */
   nir_def *anim_row = nir_channel(&b, anim_meta, 0);
   nir_def *anim_v =
      nir_fmul(&b, nir_fadd_imm(&b, anim_row, 0.5f), inv_h);
   nir_def *lod0 = nir_imm_float(&b, 0.0f);

   nir_def *skin_m[4];
   for (unsigned r = 0; r < 4; ++r)
      skin_m[r] = nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 0.0f);

   for (unsigned bi = 0; bi < 4; ++bi) {
      nir_def *j = nir_channel(&b, joints, bi);
      nir_def *w = nir_channel(&b, weights, bi);
      nir_def *j4 = nir_ishl_imm(&b, j, 2);
      for (unsigned r = 0; r < 4; ++r) {
         nir_def *col_f = nir_u2f32(&b, nir_iadd_imm(&b, j4, r));
         nir_def *u = nir_fmul(&b, nir_fadd_imm(&b, col_f, 0.5f), inv_w);
         nir_def *row = emit_tex2d_lod(&b, nir_vec2(&b, u, anim_v), lod0, 0, 0);
         skin_m[r] = nir_ffma(&b, row, w, skin_m[r]);
      }
   }

   nir_def *p4 = nir_vec4(&b, nir_channel(&b, pos_u, 0),
                          nir_channel(&b, pos_u, 1), nir_channel(&b, pos_u, 2),
                          nir_imm_float(&b, 1.0f));
   nir_def *sk_pos = nir_fadd(
      &b,
      nir_fadd(&b, nir_fmul(&b, skin_m[0], nir_channel(&b, p4, 0)),
               nir_fmul(&b, skin_m[1], nir_channel(&b, p4, 1))),
      nir_fadd(&b, nir_fmul(&b, skin_m[2], nir_channel(&b, p4, 2)),
               skin_m[3]));
   nir_def *sk_nrm = vec3_normalize(
      &b,
      nir_fadd(
         &b,
         nir_fadd(&b,
                  nir_fmul(&b, nir_channels(&b, skin_m[0], 0x7),
                           nir_channel(&b, nrm_v, 0)),
                  nir_fmul(&b, nir_channels(&b, skin_m[1], 0x7),
                           nir_channel(&b, nrm_v, 1))),
         nir_fmul(&b, nir_channels(&b, skin_m[2], 0x7),
                  nir_channel(&b, nrm_v, 2))));

   nir_def *wpos = nir_fadd(
      &b,
      nir_fadd(&b, nir_fmul(&b, inst_m0, nir_channel(&b, sk_pos, 0)),
               nir_fmul(&b, inst_m1, nir_channel(&b, sk_pos, 1))),
      nir_fadd(&b, nir_fmul(&b, inst_m2, nir_channel(&b, sk_pos, 2)), inst_m3));
   nir_def *clip = nir_fadd(
      &b,
      nir_fadd(&b, nir_fmul(&b, vp0, nir_channel(&b, wpos, 0)),
               nir_fmul(&b, vp1, nir_channel(&b, wpos, 1))),
      nir_fadd(&b, nir_fmul(&b, vp2, nir_channel(&b, wpos, 2)),
               nir_fmul(&b, vp3, nir_channel(&b, wpos, 3))));

   for (unsigned c = 0; c < 4; ++c)
      nir_store_uvs_agx(&b, nir_channel(&b, clip, c),
                        nir_imm_intN_t(&b, c, 16));
   for (unsigned c = 0; c < 3; ++c)
      nir_store_uvs_agx(&b, nir_channel(&b, sk_nrm, c),
                        nir_imm_intN_t(&b, 4 + c, 16));
   nir_store_uvs_agx(&b, nir_channel(&b, pos_u, 3), nir_imm_intN_t(&b, 7, 16));
   nir_store_uvs_agx(&b, nir_channel(&b, nrm_v, 3), nir_imm_intN_t(&b, 8, 16));
   for (unsigned c = 0; c < 3; ++c)
      nir_store_uvs_agx(&b, nir_channel(&b, wpos, c),
                        nir_imm_intN_t(&b, 9 + c, 16));
   return b.shader;
}

/* 4. 8-iteration 1-tap/iter depth-sampling loop FS (AO). */
static nir_shader *
build_ao_8iter_depth_loop_fs(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "ao_8iter_depth_loop_fs");
   b.shader->info.io_lowered = true;

   nir_def *params = nir_load_preamble(&b, 4, 32, .base = 0);
   nir_def *steps_in = nir_load_preamble(&b, 1, 32, .base = 8);
   nir_def *kernel_ptr = nir_load_preamble(&b, 1, 64, .base = 10);
   nir_def *fc = nir_load_frag_coord(&b);
   nir_def *inv_res = nir_channels(&b, params, 0x3);
   nir_def *radius = nir_channel(&b, params, 2);
   nir_def *bias = nir_channel(&b, params, 3);
   nir_def *uv = nir_fmul(&b, nir_channels(&b, fc, 0x3), inv_res);

   nir_def *center_depth =
      nir_channel(&b, emit_tex2d_lod(&b, uv, nir_imm_float(&b, 0.0f), 0, 0, 4), 0);
   nir_def *center_z = nir_frcp(
      &b, nir_ffma(&b, center_depth, nir_imm_float(&b, 99.9f),
                   nir_imm_float(&b, 0.1f)));

   /* Runtime-clamped 8-iteration loop so it stays a genuine 1-tap/iter loop. */
   nir_def *max_steps = nir_umin(&b, steps_in, nir_imm_int(&b, 8));
   nir_def *init_angle =
      nir_fmul_imm(&b, nir_fadd(&b, nir_channel(&b, fc, 0), nir_channel(&b, fc, 1)),
                   0.78539816f);

   nir_variable *v_i =
      nir_local_variable_create(b.impl, glsl_uint_type(), "i");
   nir_variable *v_occ =
      nir_local_variable_create(b.impl, glsl_float_type(), "occ");
   nir_variable *v_ang =
      nir_local_variable_create(b.impl, glsl_float_type(), "ang");
   nir_store_var(&b, v_i, nir_imm_int(&b, 0), 1);
   nir_store_var(&b, v_occ, nir_imm_float(&b, 0.0f), 1);
   nir_store_var(&b, v_ang, init_angle, 1);

   nir_push_loop(&b);
   {
      nir_def *i = nir_load_var(&b, v_i);
      nir_push_if(&b, nir_uge(&b, i, max_steps));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_def *ang = nir_load_var(&b, v_ang);
      nir_def *fi = nir_u2f32(&b, i);
      nir_def *r = nir_fmul(&b, radius, nir_fmul_imm(&b, nir_fadd_imm(&b, fi, 0.5f), 0.125f));
      nir_def *dir = nir_vec2(&b, nir_fcos(&b, ang), nir_fsin(&b, ang));
      nir_def *tap_uv = nir_ffma(&b, dir, r, uv);
      /* 1 depth texture sample + 1 UBO kernel weight load per iteration */
      nir_def *d =
         nir_channel(&b, emit_tex2d_lod(&b, tap_uv, nir_imm_float(&b, 0.0f), 0, 0, 4), 0);
      nir_def *koff = nir_u2u64(&b, nir_ishl_imm(&b, i, 4));
      nir_def *kvec = nir_load_global(&b, 4, 32, nir_iadd(&b, kernel_ptr, koff),
                                      .align_mul = 16);

      /* Independent next-iteration math + depth range check & accumulation */
      nir_def *next_ang = nir_fadd_imm(&b, ang, 2.39996323f);
      nir_def *next_i = nir_iadd_imm(&b, i, 1);
      nir_def *tap_z = nir_frcp(
         &b, nir_ffma(&b, d, nir_imm_float(&b, 99.9f), nir_imm_float(&b, 0.1f)));
      nir_def *dz = nir_fsub(&b, center_z, tap_z);
      nir_def *range =
         nir_fsat(&b, nir_fmul(&b, radius,
                               nir_frcp(&b, nir_fmax(&b, nir_fabs(&b, dz),
                                                     nir_imm_float(&b, 1e-4f)))));
      nir_def *kw = nir_channel(&b, kvec, 0);
      nir_def *kb = nir_fadd(&b, bias, nir_channel(&b, kvec, 1));
      nir_def *contrib =
         nir_fmul(&b, nir_fmul(&b, nir_fsat(&b, nir_fsub(&b, dz, kb)), range), kw);
      nir_def *occ = nir_fadd(&b, nir_load_var(&b, v_occ), contrib);

      nir_store_var(&b, v_occ, occ, 1);
      nir_store_var(&b, v_ang, next_ang, 1);
      nir_store_var(&b, v_i, next_i, 1);
   }
   nir_pop_loop(&b, NULL);

   nir_def *ao =
      nir_fsat(&b, nir_fsub(&b, nir_imm_float(&b, 1.0f),
                            nir_fmul_imm(&b, nir_load_var(&b, v_occ), 0.125f)));
   nir_def *out = nir_vec4(&b, ao, ao, ao, nir_imm_float(&b, 1.0f));
   nir_store_local_pixel_agx(&b, nir_f2f16(&b, out),
                             nir_imm_intN_t(&b, 0xff, 16), nir_undef(&b, 2, 16),
                             .base = 0, .write_mask = 0xf,
                             .format = PIPE_FORMAT_R16_FLOAT);
   return b.shader;
}

/* 5. Giant single-block ~3,500-inst PBR + shadow PCF + IBL/reflection FS
 *    with 48 texture operations at mid-tier register pressure (~112-160 halves,
 *    < 1024 threads, 0 spills), matching live M2 Ride Around SF uber-FS shape. */
static nir_shader *
build_giant_pbr_48tap_fs(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "giant_pbr_48tap_fs");
   b.shader->info.io_lowered = true;
   b.shader->info.internal = false;

   nir_def *ubo_ptr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *light_ptr = nir_load_preamble(&b, 1, 64, .base = 4);
   nir_def *mat_ptr = nir_load_preamble(&b, 1, 64, .base = 8);
   nir_def *fc = nir_load_frag_coord(&b);
   nir_def *uv = nir_fmul_imm(&b, nir_channels(&b, fc, 0x3), 1.0f / 1024.0f);
   nir_def *uv_det = nir_fmul_imm(&b, uv, 4.0f);
   nir_def *pix_idx =
      nir_iadd(&b, nir_f2u32(&b, nir_channel(&b, fc, 0)),
               nir_imul_imm(&b, nir_f2u32(&b, nir_channel(&b, fc, 1)), 19));

   /* Per-frame / per-object basis vectors (moderate live set -> mid-tier GPRs). */
   nir_def *v_wpos = nir_load_global(&b, 4, 32, ubo_ptr, .align_mul = 16);
   nir_def *v_cpos =
      nir_load_global(&b, 4, 32, nir_iadd_imm(&b, ubo_ptr, 16), .align_mul = 16);
   nir_def *v_nrm =
      nir_load_global(&b, 4, 32, nir_iadd_imm(&b, ubo_ptr, 32), .align_mul = 16);
   nir_def *v_tan =
      nir_load_global(&b, 4, 32, nir_iadd_imm(&b, ubo_ptr, 48), .align_mul = 16);
   nir_def *v_bitan =
      nir_load_global(&b, 4, 32, nir_iadd_imm(&b, ubo_ptr, 64), .align_mul = 16);
   nir_def *v_sun =
      nir_load_global(&b, 4, 32, nir_iadd_imm(&b, ubo_ptr, 80), .align_mul = 16);
   nir_def *v_suncol =
      nir_load_global(&b, 4, 32, nir_iadd_imm(&b, ubo_ptr, 96), .align_mul = 16);
   nir_def *v_sh0 =
      nir_load_global(&b, 4, 32, nir_iadd_imm(&b, ubo_ptr, 112), .align_mul = 16);
   nir_def *v_sh1 =
      nir_load_global(&b, 4, 32, nir_iadd_imm(&b, ubo_ptr, 128), .align_mul = 16);
   nir_def *v_mat = nir_load_global(&b, 4, 32, mat_ptr, .align_mul = 16);

   nir_def *world_pos = nir_channels(&b, v_wpos, 0x7);
   nir_def *cam_pos = nir_channels(&b, v_cpos, 0x7);
   nir_def *base_N = vec3_normalize(&b, nir_channels(&b, v_nrm, 0x7));
   nir_def *base_T = vec3_normalize(&b, nir_channels(&b, v_tan, 0x7));
   nir_def *base_B = vec3_normalize(&b, nir_channels(&b, v_bitan, 0x7));
   nir_def *sun_dir = vec3_normalize(&b, nir_channels(&b, v_sun, 0x7));
   nir_def *sun_col = nir_channels(&b, v_suncol, 0x7);
   nir_def *sh_uv0 = nir_channels(&b, v_sh0, 0x3);
   nir_def *sh_z0 = nir_channel(&b, v_sh0, 2);
   nir_def *sh_uv1 = nir_channels(&b, v_sh1, 0x3);
   nir_def *sh_z1 = nir_channel(&b, v_sh1, 2);
   nir_def *cascade_blend = nir_fsat(&b, nir_channel(&b, v_sh1, 3));
   nir_def *layer0 = nir_iand_imm(&b, pix_idx, 3);
   nir_def *layer1 = nir_iadd_imm(&b, layer0, 1);

   /* Phase 1: 8 layered PBR material AUTO_LOD texture samples. */
   nir_def *t_alb0 = emit_tex2d_auto(&b, uv, 0, 0);
   nir_def *t_nrm0 = emit_tex2d_auto(&b, uv, 1, 0);
   nir_def *t_mr0 = emit_tex2d_auto(&b, uv, 2, 0);
   nir_def *t_emis = emit_tex2d_auto(&b, uv, 3, 0);
   nir_def *t_alb1 = emit_tex2d_auto(&b, uv_det, 4, 0);
   nir_def *t_nrm1 = emit_tex2d_auto(&b, uv_det, 5, 0);
   nir_def *t_coat = emit_tex2d_auto(&b, uv_det, 6, 0);
   nir_def *t_mask = emit_tex2d_auto(&b, uv, 7, 0);

   nir_def *blend_w = nir_fsat(&b, nir_channel(&b, t_mask, 0));
   nir_def *albedo = nir_fmul(
      &b,
      nir_flrp(&b, nir_channels(&b, t_alb0, 0x7), nir_channels(&b, t_alb1, 0x7),
               blend_w),
      nir_channels(&b, v_mat, 0x7));
   nir_def *ts_n0 =
      nir_fadd_imm(&b, nir_fmul_imm(&b, nir_channels(&b, t_nrm0, 0x7), 2.0f), -1.0f);
   nir_def *ts_n1 =
      nir_fadd_imm(&b, nir_fmul_imm(&b, nir_channels(&b, t_nrm1, 0x7), 2.0f), -1.0f);
   nir_def *ts_n = vec3_normalize(&b, nir_flrp(&b, ts_n0, ts_n1, blend_w));
   nir_def *N = vec3_normalize(
      &b,
      nir_fadd(&b,
               nir_fadd(&b, nir_fmul(&b, base_T, nir_channel(&b, ts_n, 0)),
                        nir_fmul(&b, base_B, nir_channel(&b, ts_n, 1))),
               nir_fmul(&b, base_N, nir_channel(&b, ts_n, 2))));
   nir_def *coat_ts =
      nir_fadd_imm(&b, nir_fmul_imm(&b, nir_channels(&b, t_coat, 0x7), 2.0f), -1.0f);
   nir_def *coat_N = vec3_normalize(
      &b,
      nir_fadd(&b,
               nir_fadd(&b, nir_fmul(&b, base_T, nir_channel(&b, coat_ts, 0)),
                        nir_fmul(&b, base_B, nir_channel(&b, coat_ts, 1))),
               nir_fmul(&b, base_N, nir_channel(&b, coat_ts, 2))));
   nir_def *V = vec3_normalize(&b, nir_fsub(&b, cam_pos, world_pos));
   nir_def *roughness =
      nir_fmax(&b, nir_channel(&b, t_mr0, 1), nir_imm_float(&b, 0.045f));
   nir_def *metallic = nir_fsat(&b, nir_channel(&b, t_mr0, 2));
   nir_def *ao = nir_fmul(&b, nir_channel(&b, t_mr0, 0), nir_channel(&b, t_mask, 1));
   nir_def *coat_rough =
      nir_fmax(&b, nir_channel(&b, t_coat, 3), nir_imm_float(&b, 0.04f));
   nir_def *F0 =
      nir_flrp(&b, nir_imm_vec3(&b, 0.04f, 0.04f, 0.04f), albedo, metallic);

   /* Phase 2: 18-tap cascade-blended 2D_ARRAY shadow PCF (AUTO_LOD compare). */
   static const float pcf_w[9] = {
      0.0625f, 0.125f, 0.0625f,
      0.125f,  0.25f,  0.125f,
      0.0625f, 0.125f, 0.0625f,
   };
   nir_def *texel = nir_imm_float(&b, 1.0f / 2048.0f);
   nir_def *s0 = nir_imm_float(&b, 0.0f);
   nir_def *s1 = nir_imm_float(&b, 0.0f);
   for (int dy = -1; dy <= 1; ++dy) {
      for (int dx = -1; dx <= 1; ++dx) {
         const unsigned idx = (dy + 1) * 3 + (dx + 1);
         nir_def *off = nir_vec2(&b, nir_fmul_imm(&b, texel, (float)dx),
                                 nir_fmul_imm(&b, texel, (float)dy));
         nir_def *t0 = emit_shadow_2d_array_compare(
            &b, nir_fadd(&b, sh_uv0, off), layer0, sh_z0, 8, 1);
         s0 = nir_ffma(&b, t0, nir_imm_float(&b, pcf_w[idx]), s0);
      }
   }
   for (int dy = -1; dy <= 1; ++dy) {
      for (int dx = -1; dx <= 1; ++dx) {
         const unsigned idx = (dy + 1) * 3 + (dx + 1);
         nir_def *off = nir_vec2(&b, nir_fmul_imm(&b, texel, (float)dx * 1.5f),
                                 nir_fmul_imm(&b, texel, (float)dy * 1.5f));
         nir_def *t1 = emit_shadow_2d_array_compare(
            &b, nir_fadd(&b, sh_uv1, off), layer1, sh_z1, 8, 1);
         s1 = nir_ffma(&b, t1, nir_imm_float(&b, pcf_w[idx]), s1);
      }
   }
   nir_def *shadow = nir_flrp(&b, s0, s1, cascade_blend);

   /* Phase 3: 12-tap IBL / environment / reflection / BRDF LUT (txl). */
   nir_def *ndotv = nir_fmax(&b, vec3_dot(&b, N, V), nir_imm_float(&b, 1e-4f));
   nir_def *R = nir_fsub(&b, nir_fmul(&b, N, nir_fmul_imm(&b, ndotv, 2.0f)), V);
   nir_def *env_uv = nir_vec2(
      &b, nir_ffma(&b, nir_channel(&b, R, 0), nir_imm_float(&b, 0.25f), nir_imm_float(&b, 0.5f)),
      nir_ffma(&b, nir_channel(&b, R, 1), nir_imm_float(&b, 0.25f), nir_imm_float(&b, 0.5f)));
   nir_def *lod_base = nir_fmul_imm(&b, roughness, 6.0f);
   nir_def *ibl_acc = nir_imm_vec3(&b, 0.0f, 0.0f, 0.0f);
   for (unsigned i = 0; i < 12; ++i) {
      const float ox = (float)((int)(i % 4) - 1) * 0.004f;
      const float oy = (float)((int)(i / 4) - 1) * 0.004f;
      nir_def *puv = nir_fadd(&b, env_uv, nir_imm_vec2(&b, ox, oy));
      nir_def *plod = nir_f2f16(&b, nir_fadd_imm(&b, lod_base, (float)(i & 3) * 0.5f));
      nir_def *tap = emit_tex2d_lod(&b, puv, plod, 9 + (i % 3), 0, 4);
      nir_def *w = nir_fmul_imm(&b, nir_channel(&b, tap, 3), 1.0f / 12.0f);
      ibl_acc = nir_ffma(&b, nir_channels(&b, tap, 0x7), w, ibl_acc);
   }

   /* Phase 4: 10-tap screen-space / contact-shadow / decal probes (AUTO_LOD). */
   nir_def *decal_acc = nir_imm_vec3(&b, 0.0f, 0.0f, 0.0f);
   for (unsigned i = 0; i < 10; ++i) {
      const float ox = (float)((int)(i % 5) - 2) * (1.0f / 512.0f);
      const float oy = (float)((int)(i / 5) - 0) * (1.0f / 512.0f);
      nir_def *duv = nir_fadd(&b, uv, nir_imm_vec2(&b, ox, oy));
      nir_def *tap = emit_tex2d_auto(&b, duv, 12 + (i % 2), 0);
      decal_acc = nir_ffma(&b, nir_channels(&b, tap, 0x7),
                           nir_imm_float(&b, 0.1f), decal_acc);
   }

   /* Phase 5: Dual-lobe (base + clearcoat) GGX across sun + 25 local lights
    * (~3,500 instructions total). */
   nir_def *coat_F0 = nir_imm_vec3(&b, 0.04f, 0.04f, 0.04f);
   nir_def *coat_met = nir_imm_float(&b, 0.0f);
   nir_def *color = nir_fmul(
      &b,
      nir_fadd(
         &b,
         ggx_light(&b, N, V, sun_dir, albedo, F0, roughness, metallic, sun_col),
         nir_fmul_imm(
            &b,
            ggx_light(&b, coat_N, V, sun_dir, albedo, coat_F0, coat_rough,
                      coat_met, sun_col),
            0.35f)),
      shadow);

   for (unsigned li = 0; li < 25; ++li) {
      nir_def *lpos_r = nir_load_global(
         &b, 4, 32, nir_iadd_imm(&b, light_ptr, (uint64_t)(li * 32)),
         .align_mul = 16);
      nir_def *lcol_i = nir_load_global(
         &b, 4, 32, nir_iadd_imm(&b, light_ptr, (uint64_t)(li * 32 + 16)),
         .align_mul = 16);
      nir_def *to_l = nir_fsub(&b, nir_channels(&b, lpos_r, 0x7), world_pos);
      nir_def *dist2 =
         nir_fmax(&b, vec3_dot(&b, to_l, to_l), nir_imm_float(&b, 1e-4f));
      nir_def *L = nir_fmul(&b, to_l, nir_frsq(&b, dist2));
      nir_def *att = nir_frcp(
         &b, nir_ffma(&b, dist2, nir_channel(&b, lpos_r, 3),
                      nir_imm_float(&b, 1.0f)));
      nir_def *rad =
         nir_fmul(&b, nir_channels(&b, lcol_i, 0x7),
                  nir_fmul(&b, att, nir_channel(&b, lcol_i, 3)));
      nir_def *base_l =
         ggx_light(&b, N, V, L, albedo, F0, roughness, metallic, rad);
      nir_def *coat_l =
         ggx_light(&b, coat_N, V, L, albedo, coat_F0, coat_rough, coat_met, rad);
      color = nir_fadd(&b, color, nir_ffma(&b, coat_l, nir_imm_float(&b, 0.25f), base_l));
   }

   color = nir_ffma(&b, nir_fadd(&b, ibl_acc, decal_acc), ao, color);
   color = nir_fadd(&b, color, nir_channels(&b, t_emis, 0x7));

   /* ACES tonemap */
   nir_def *c_num = nir_fmul(
      &b, color,
      nir_ffma(&b, color, nir_imm_float(&b, 2.51f), nir_imm_float(&b, 0.03f)));
   nir_def *c_den =
      nir_ffma(&b, color, nir_imm_float(&b, 2.43f), nir_imm_float(&b, 0.59f));
   c_den = nir_ffma(&b, color, c_den, nir_imm_float(&b, 0.14f));
   nir_def *mapped = nir_fsat(&b, nir_fmul(&b, c_num, nir_frcp(&b, c_den)));
   nir_def *out = nir_vec4(&b, nir_channel(&b, mapped, 0),
                           nir_channel(&b, mapped, 1),
                           nir_channel(&b, mapped, 2),
                           nir_channel(&b, t_alb0, 3));
   nir_store_local_pixel_agx(&b, nir_f2f16(&b, out),
                             nir_imm_intN_t(&b, 0xff, 16), nir_undef(&b, 2, 16),
                             .base = 0, .write_mask = 0xf,
                             .format = PIPE_FORMAT_R16_FLOAT);
   return b.shader;
}

/* 6. Heavy ~700-inst VS with 39 texture operations (~96 half-regs), matching
 *    live M2 Ride Around SF texture-heavy vertex shaders (bone/morph skinning
 *    + terrain/wind displacement + instance LUT fetches). */
static nir_shader *
build_heavy_39tap_vs(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "heavy_39tap_vs");
   b.shader->info.io_lowered = true;
   b.shader->info.internal = false;
   b.shader->info.outputs_written = VARYING_BIT_POS | VARYING_BIT_VAR(0) |
                                    VARYING_BIT_VAR(1) | VARYING_BIT_VAR(2) |
                                    VARYING_BIT_VAR(3);

   nir_def *vbo_ptr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *inst_ptr = nir_load_preamble(&b, 1, 64, .base = 4);
   nir_def *cam_ptr = nir_load_preamble(&b, 1, 64, .base = 8);
   nir_def *inv_w = nir_load_preamble(&b, 1, 32, .base = 12);
   nir_def *inv_h = nir_load_preamble(&b, 1, 32, .base = 14);

   nir_def *vid = nir_load_vertex_id(&b);
   nir_def *iid = nir_load_instance_id(&b);

   nir_def *vbase = nir_iadd(&b, vbo_ptr, nir_u2u64(&b, nir_imul_imm(&b, vid, 64)));
   nir_def *pos_u = nir_load_global(&b, 4, 32, vbase, .align_mul = 16);
   nir_def *nrm_v =
      nir_load_global(&b, 4, 32, nir_iadd_imm(&b, vbase, 16), .align_mul = 16);
   nir_def *joints =
      nir_load_global(&b, 4, 32, nir_iadd_imm(&b, vbase, 32), .align_mul = 16);
   nir_def *weights =
      nir_load_global(&b, 4, 32, nir_iadd_imm(&b, vbase, 48), .align_mul = 16);

   nir_def *ibase =
      nir_iadd(&b, inst_ptr, nir_u2u64(&b, nir_imul_imm(&b, iid, 64)));
   nir_def *anim_meta = nir_load_global(&b, 4, 32, ibase, .align_mul = 16);
   nir_def *wind_meta =
      nir_load_global(&b, 4, 32, nir_iadd_imm(&b, ibase, 16), .align_mul = 16);

   nir_def *vp0 = nir_load_global(&b, 4, 32, cam_ptr, .align_mul = 16);
   nir_def *vp1 =
      nir_load_global(&b, 4, 32, nir_iadd_imm(&b, cam_ptr, 16), .align_mul = 16);
   nir_def *vp2 =
      nir_load_global(&b, 4, 32, nir_iadd_imm(&b, cam_ptr, 32), .align_mul = 16);
   nir_def *vp3 =
      nir_load_global(&b, 4, 32, nir_iadd_imm(&b, cam_ptr, 48), .align_mul = 16);

   nir_def *lod0 = nir_imm_float(&b, 0.0f);
   nir_def *anim_v =
      nir_fmul(&b, nir_fadd_imm(&b, nir_channel(&b, anim_meta, 0), 0.5f), inv_h);
   nir_def *anim_v2 =
      nir_fmul(&b, nir_fadd_imm(&b, nir_channel(&b, anim_meta, 1), 0.5f), inv_h);

   /* 16 bone palette rows (4 bones x 4 rows) */
   nir_def *skin_m[4];
   for (unsigned r = 0; r < 4; ++r)
      skin_m[r] = nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 0.0f);
   for (unsigned bi = 0; bi < 4; ++bi) {
      nir_def *j = nir_channel(&b, joints, bi);
      nir_def *w = nir_channel(&b, weights, bi);
      nir_def *j4 = nir_ishl_imm(&b, j, 2);
      for (unsigned r = 0; r < 4; ++r) {
         nir_def *col_f = nir_u2f32(&b, nir_iadd_imm(&b, j4, r));
         nir_def *u = nir_fmul(&b, nir_fadd_imm(&b, col_f, 0.5f), inv_w);
         nir_def *row = emit_tex2d_lod(&b, nir_vec2(&b, u, anim_v), lod0, 0, 0);
         skin_m[r] = nir_ffma(&b, row, w, skin_m[r]);
      }
   }

   /* 12 secondary morph / blendshape textureLod fetches */
   nir_def *morph_pos = nir_imm_vec3(&b, 0.0f, 0.0f, 0.0f);
   nir_def *morph_nrm = nir_imm_vec3(&b, 0.0f, 0.0f, 0.0f);
   nir_def *vid_u = nir_fmul(&b, nir_fadd_imm(&b, nir_u2f32(&b, vid), 0.5f), inv_w);
   for (unsigned m = 0; m < 6; ++m) {
      nir_def *mv = nir_fadd_imm(&b, anim_v2, (float)m * 0.0625f);
      nir_def *mw = nir_channel(&b, wind_meta, m & 3);
      nir_def *dp = emit_tex2d_lod(&b, nir_vec2(&b, vid_u, mv), lod0, 1, 0);
      nir_def *dn = emit_tex2d_lod(&b, nir_vec2(&b, vid_u, mv), lod0, 2, 0);
      morph_pos = nir_ffma(&b, nir_channels(&b, dp, 0x7), mw, morph_pos);
      morph_nrm = nir_ffma(&b, nir_channels(&b, dn, 0x7), mw, morph_nrm);
   }

   nir_def *base_pos = nir_fadd(&b, nir_channels(&b, pos_u, 0x7), morph_pos);
   nir_def *base_nrm =
      vec3_normalize(&b, nir_fadd(&b, nir_channels(&b, nrm_v, 0x7), morph_nrm));

   nir_def *sk_pos = nir_fadd(
      &b,
      nir_fadd(&b, nir_fmul(&b, skin_m[0], nir_channel(&b, base_pos, 0)),
               nir_fmul(&b, skin_m[1], nir_channel(&b, base_pos, 1))),
      nir_fadd(&b, nir_fmul(&b, skin_m[2], nir_channel(&b, base_pos, 2)),
               skin_m[3]));
   nir_def *sk_nrm = vec3_normalize(
      &b,
      nir_fadd(
         &b,
         nir_fadd(&b,
                  nir_fmul(&b, nir_channels(&b, skin_m[0], 0x7),
                           nir_channel(&b, base_nrm, 0)),
                  nir_fmul(&b, nir_channels(&b, skin_m[1], 0x7),
                           nir_channel(&b, base_nrm, 1))),
         nir_fmul(&b, nir_channels(&b, skin_m[2], 0x7),
                  nir_channel(&b, base_nrm, 2))));

   /* 11 terrain height + wind field + foliage LUT textureLod fetches (16+12+11=39) */
   nir_def *wuv = nir_fmul_imm(&b, nir_channels(&b, sk_pos, 0x3), 0.002f);
   nir_def *disp = nir_imm_vec3(&b, 0.0f, 0.0f, 0.0f);
   nir_def *tint = nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 0.0f);
   for (unsigned k = 0; k < 11; ++k) {
      nir_def *off =
         nir_imm_vec2(&b, (float)((int)(k % 4) - 1) * 0.005f,
                      (float)((int)(k / 4) - 1) * 0.005f);
      nir_def *tap =
         emit_tex2d_lod(&b, nir_fadd(&b, wuv, off), lod0, 3 + (k % 2), 0);
      disp = nir_ffma(&b, nir_channels(&b, tap, 0x7),
                      nir_imm_float(&b, 0.05f), disp);
      tint = nir_ffma(&b, tap, nir_imm_float(&b, 1.0f / 11.0f), tint);
   }

   nir_def *wpos3 = nir_fadd(&b, nir_channels(&b, sk_pos, 0x7), disp);
   /* Per-vertex wind flutter + atmospheric/SH hemisphere pre-lighting (~230
    * ALU instructions, bringing the shader to ~700 insts / 39 tex matching
    * live M2 Ride Around SF heavy vertex shaders). */
   nir_def *phase =
      nir_fadd(&b,
               nir_fadd(&b, nir_fmul_imm(&b, nir_channel(&b, wpos3, 0), 0.17f),
                        nir_fmul_imm(&b, nir_channel(&b, wpos3, 2), 0.13f)),
               nir_channel(&b, wind_meta, 0));
   nir_def *sway = nir_imm_vec3(&b, 0.0f, 0.0f, 0.0f);
   nir_def *sh_col = nir_channels(&b, tint, 0x7);
   for (unsigned h = 0; h < 6; ++h) {
      nir_def *ang = nir_fadd_imm(&b, nir_fmul_imm(&b, phase, 1.0f + 0.37f * (float)h),
                                  (float)h * 0.71f);
      nir_def *s = nir_fsin(&b, ang);
      nir_def *c = nir_fcos(&b, ang);
      nir_def *amp = nir_imm_float(&b, 0.015f / (float)(h + 1));
      nir_def *hdir = vec3_normalize(
         &b, nir_vec3(&b, c, nir_fadd_imm(&b, s, 0.5f), nir_fmul(&b, s, c)));
      nir_def *ndoth = nir_fmax(&b, vec3_dot(&b, sk_nrm, hdir),
                                nir_imm_float(&b, 0.0f));
      sway = nir_fadd(&b, sway,
                      nir_vec3(&b, nir_fmul(&b, s, amp),
                               nir_fmul(&b, nir_fmul(&b, s, c), amp),
                               nir_fmul(&b, c, amp)));
      sh_col = nir_ffma(&b, hdir, nir_fmul_imm(&b, ndoth, 0.12f), sh_col);
   }
   wpos3 = nir_fadd(&b, wpos3, sway);
   tint = nir_vec4(&b, nir_channel(&b, sh_col, 0), nir_channel(&b, sh_col, 1),
                   nir_channel(&b, sh_col, 2), nir_channel(&b, tint, 3));
   nir_def *clip = nir_fadd(
      &b,
      nir_fadd(&b, nir_fmul(&b, vp0, nir_channel(&b, wpos3, 0)),
               nir_fmul(&b, vp1, nir_channel(&b, wpos3, 1))),
      nir_fadd(&b, nir_fmul(&b, vp2, nir_channel(&b, wpos3, 2)), vp3));

   for (unsigned c = 0; c < 4; ++c)
      nir_store_uvs_agx(&b, nir_channel(&b, clip, c),
                        nir_imm_intN_t(&b, c, 16));
   for (unsigned c = 0; c < 3; ++c)
      nir_store_uvs_agx(&b, nir_channel(&b, sk_nrm, c),
                        nir_imm_intN_t(&b, 4 + c, 16));
   nir_store_uvs_agx(&b, nir_channel(&b, pos_u, 3), nir_imm_intN_t(&b, 7, 16));
   nir_store_uvs_agx(&b, nir_channel(&b, nrm_v, 3), nir_imm_intN_t(&b, 8, 16));
   for (unsigned c = 0; c < 3; ++c)
      nir_store_uvs_agx(&b, nir_channel(&b, wpos3, c),
                        nir_imm_intN_t(&b, 9 + c, 16));
   for (unsigned c = 0; c < 4; ++c)
      nir_store_uvs_agx(&b, nir_channel(&b, tint, c),
                        nir_imm_intN_t(&b, 12 + c, 16));
   return b.shader;
}

TEST(Agx2IlpSampleOrder, StressHarnessG14G)
{
   {
      nir_shader *s = build_heavy_pbr_18tap_fs();
      agx_shader_info info = compile_g14g(s);
      print_g14g_metrics("1_heavy_pbr_18tap_fs", info);
      EXPECT_EQ(info.stats.spills, 0u);
      EXPECT_EQ(info.stats.fills, 0u);
      EXPECT_LE(info.nr_gprs, 232u);
      EXPECT_GE(agx_occupancy_for_register_count(info.nr_gprs).max_threads,
                448u);
      EXPECT_LE(info.waits, 20u);
      EXPECT_GE(info.nonloop_sample_overlaps, 100u);
      EXPECT_GE(info.nonloop_sample_issue_dist, 600u);
      EXPECT_GE(info.nonloop_mem_overlaps, 450u);
      ralloc_free(s);
   }
   {
      nir_shader *s = build_9tap_shadow_pbr_fs();
      agx_shader_info info = compile_g14g(s);
      print_g14g_metrics("2_9tap_shadow_pbr_fs", info);
      EXPECT_EQ(info.stats.spills, 0u);
      EXPECT_EQ(info.stats.fills, 0u);
      EXPECT_LE(info.nr_gprs, 104u);
      EXPECT_EQ(agx_occupancy_for_register_count(info.nr_gprs).max_threads,
                1024u);
      EXPECT_LE(info.waits, 7u);
      ralloc_free(s);
   }
   {
      nir_shader *s = build_bone_skinning_16tap_vs();
      agx_shader_info info = compile_g14g(s);
      print_g14g_metrics("3_bone_skinning_16tap_vs", info);
      EXPECT_EQ(info.stats.spills, 0u);
      EXPECT_EQ(info.stats.fills, 0u);
      EXPECT_LE(info.nr_gprs, 128u);
      EXPECT_GE(agx_occupancy_for_register_count(info.nr_gprs).max_threads,
                832u);
      EXPECT_LE(info.waits, 9u);
      ralloc_free(s);
   }
   {
      nir_shader *s = build_ao_8iter_depth_loop_fs();
      unsigned wdist = 0;
      agx_shader_info info = compile_g14g(s, true, &wdist);
      print_g14g_metrics("4_ao_8iter_depth_loop_fs", info);
      fprintf(stderr, "       -> ao_disasm_sample_to_wait_dist=%u\n", wdist);
      EXPECT_EQ(info.stats.spills, 0u);
      EXPECT_EQ(info.stats.fills, 0u);
      EXPECT_EQ(agx_occupancy_for_register_count(info.nr_gprs).max_threads,
                1024u);
      EXPECT_LE(info.waits, 3u);
      /* With AGX2 graphics loop rotation (nir_opt_loop_rotate) enabled, loop
       * guard/continue sinking leaves 3 independent ALU instructions in the
       * entry block (dist=4) and 2 in the rotated loop body (dist=3), making
       * wdist=7 the exact theoretical maximum while agx_hoist_loads hoists the
       * in-loop kernel load across the entire body (loop_mem_issue_dist >= 50,
       * vs ~10 under AGX_MESA_DEBUG=nosched). */
      EXPECT_GE(wdist, 7u);
      EXPECT_GE(info.loop_mem_overlaps, 1u);
      EXPECT_GE(info.loop_mem_issue_dist, 50u);
      ralloc_free(s);
   }
   {
      nir_shader *s = build_giant_pbr_48tap_fs();
      agx_shader_info info = compile_g14g(s);
      print_g14g_metrics("5_giant_pbr_48tap_fs", info);
      EXPECT_EQ(info.stats.spills, 0u);
      EXPECT_EQ(info.stats.fills, 0u);
      EXPECT_LE(info.nr_gprs, 144u);
      EXPECT_GE(agx_occupancy_for_register_count(info.nr_gprs).max_threads,
                704u);
      EXPECT_LE(info.waits, 72u);
      EXPECT_GE(info.nonloop_sample_overlaps, 180u);
      EXPECT_GE(info.nonloop_sample_issue_dist, 1000u);
      EXPECT_GE(info.nonloop_mem_overlaps, 400u);
      ralloc_free(s);
   }
   {
      nir_shader *s = build_heavy_39tap_vs();
      agx_shader_info info = compile_g14g(s);
      print_g14g_metrics("6_heavy_39tap_vs", info);
      EXPECT_EQ(info.stats.spills, 0u);
      EXPECT_EQ(info.stats.fills, 0u);
      EXPECT_LE(info.nr_gprs, 112u);
      EXPECT_GE(agx_occupancy_for_register_count(info.nr_gprs).max_threads,
                896u);
      EXPECT_LE(info.waits, 24u);
      EXPECT_GE(info.nonloop_sample_overlaps, 100u);
      EXPECT_GE(info.nonloop_sample_issue_dist, 1000u);
      EXPECT_GE(info.nonloop_mem_overlaps, 200u);
      ralloc_free(s);
   }
}

/* Verify agx_order_sample_consumers reorders reversed sample consumers into
 * FIFO issue order on AGX2 without inflating register demand. */
TEST(Agx2IlpSampleOrder, OrderSampleConsumersFifoOnAgx2)
{
   void *mem = ralloc_context(NULL);
   agx_shader_key key = {};
   agx_device_key_set_target(&key.dev, AGX_CHIP_G14G);

   agx_builder *b = agx_test_builder(mem);
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_FRAGMENT;
   b->shader->out = rzalloc(mem, agx_shader_info);
   b->shader->nir = rzalloc(mem, nir_shader);
   b->shader->nir->info.stage = MESA_SHADER_FRAGMENT;

   agx_index cx = agx_preload(b, agx_register(0, AGX_SIZE_32));
   agx_index cy = agx_preload(b, agx_register(2, AGX_SIZE_32));
   agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
   agx_instr *cc = agx_collect_to(b, coords, 2);
   cc->src[0] = cx;
   cc->src[1] = cy;

   agx_index s[3];
   for (unsigned i = 0; i < 3; ++i) {
      agx_index tv = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
      agx_texture_load_to(b, tv, coords, agx_immediate(0), agx_immediate(0),
                          agx_immediate(i), agx_zero(), agx_null(), AGX_DIM_2D,
                          AGX_LOD_MODE_LOD_MIN, 0x1, false, false);
      agx_instr *sp = agx_split(b, 4, tv);
      sp->dest[0] = agx_temp(b->shader, AGX_SIZE_32);
      s[i] = sp->dest[0];
   }

   /* Consume samples in reverse (LIFO) order: s2, then s1, then s0. */
   agx_index c = agx_mov_imm(b, 32, 0x3f800000u);
   agx_index u2 = agx_fadd(b, s[2], c);
   agx_index u1 = agx_fadd(b, s[1], c);
   agx_index u0 = agx_fadd(b, s[0], c);
   agx_index total = agx_fadd(b, agx_fadd(b, u0, u1), u2);
   agx_unit_test(b, total);

   EXPECT_TRUE(agx_order_sample_consumers(b->shader));
   agx_validate(b->shader, "agx2 order_sample_consumers");

   int pos_u0 = -1, pos_u1 = -1, pos_u2 = -1, idx = 0;
   agx_foreach_instr_in_block(agx_start_block(b->shader), I) {
      if (I->op == AGX_OPCODE_FADD && I->nr_dests > 0) {
         if (I->dest[0].value == u0.value)
            pos_u0 = idx;
         else if (I->dest[0].value == u1.value)
            pos_u1 = idx;
         else if (I->dest[0].value == u2.value)
            pos_u2 = idx;
      }
      idx++;
   }
   EXPECT_GE(pos_u0, 0);
   EXPECT_LT(pos_u0, pos_u1);
   EXPECT_LT(pos_u1, pos_u2);
   ralloc_free(mem);
}

/* Verify >16-tap straight-line shadow PCF shaders no longer fall off the
 * AGX2 samples <= 16 cutoff and batch cleanly with zero spills. */
TEST(Agx2IlpSampleOrder, Over16TapShadowPcfWindowedBatchingNoSpill)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "agx2_20tap_shadow_pcf");
   b.shader->info.io_lowered = true;
   b.shader->info.internal = false;

   nir_def *fc = nir_load_frag_coord(&b);
   nir_def *uv = nir_fmul_imm(&b, nir_channels(&b, fc, 0x3), 1.0f / 1024.0f);
   nir_def *layer = nir_iand_imm(&b, nir_f2u32(&b, nir_channel(&b, fc, 0)), 3);
   nir_def *ref_z = nir_channel(&b, fc, 2);

   nir_def *sum = nir_imm_float(&b, 0.0f);
   for (unsigned i = 0; i < 20; ++i) {
      const float dx = (float)((int)(i % 5) - 2) * (1.0f / 2048.0f);
      const float dy = (float)((int)(i / 5) - 2) * (1.0f / 2048.0f);
      nir_def *off = nir_imm_vec2(&b, dx, dy);
      nir_def *tap = emit_shadow_2d_array_compare(
         &b, nir_fadd(&b, uv, off), layer, ref_z, 0, 1);
      sum = nir_ffma(&b, tap, nir_imm_float(&b, 0.05f), sum);
   }

   nir_def *out = nir_vec4(&b, sum, sum, sum, nir_imm_float(&b, 1.0f));
   nir_store_local_pixel_agx(&b, nir_f2f16(&b, out),
                             nir_imm_intN_t(&b, 0xff, 16), nir_undef(&b, 2, 16),
                             .base = 0, .write_mask = 0xf,
                             .format = PIPE_FORMAT_R16_FLOAT);

   agx_shader_info info = compile_g14g(b.shader);
   print_g14g_metrics("unit_20tap_shadow_pcf_fs", info);
   EXPECT_EQ(info.stats.spills, 0u);
   EXPECT_EQ(info.stats.fills, 0u);
   EXPECT_EQ(info.scratch_size, 0u);
   EXPECT_GT(info.nonloop_sample_overlaps, 0u);
   EXPECT_GT(info.nonloop_sample_issue_dist, 0u);
   EXPECT_LT(info.waits, 20u);
   ralloc_free(b.shader);
}

/* Verify top-tier (233..256 halves) AGX2 fragment shaders still batch sub-peak
 * sample blocks cleanly with zero spills. */
TEST(Agx2IlpSampleOrder, TopTier233To256SubpeakBatchingZeroSpill)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "agx2_top_tier_subpeak_batch");
   b.shader->info.io_lowered = true;
   b.shader->info.internal = false;

   nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *cond = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 4), 0);
   nir_def *fc = nir_load_frag_coord(&b);
   nir_def *uv = nir_fmul_imm(&b, nir_channels(&b, fc, 0x3), 1.0f / 1024.0f);
   nir_def *layer = nir_iand_imm(&b, nir_f2u32(&b, nir_channel(&b, fc, 0)), 3);
   nir_def *ref_z = nir_channel(&b, fc, 2);

   /* Branch 1: peak pressure in top tier (233..256 halves) without spilling. */
   nir_def *hi_res = nullptr;
   nir_def *lo_res = nullptr;
   nir_push_if(&b, cond);
   {
      std::vector<nir_def *> vals;
      for (unsigned i = 0; i < 29; ++i) {
         nir_def *v = nir_load_global(&b, 4, 32,
                                      nir_iadd_imm(&b, ptr, (uint64_t)i * 16),
                                      .align_mul = 16);
         vals.push_back(v);
      }
      nir_def *acc = nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 0.0f);
      for (unsigned i = 0; i < vals.size(); ++i)
         acc = nir_ffma(&b, vals[i], vals[vals.size() - 1 - i], acc);
      hi_res = nir_channel(&b, acc, 0);
   }
   nir_push_else(&b, NULL);
   {
      /* Branch 2: sub-peak 6-tap shadow PCF block that must still batch. */
      nir_def *s = nir_imm_float(&b, 0.0f);
      for (unsigned i = 0; i < 6; ++i) {
         nir_def *off = nir_imm_vec2(&b, (float)i * 0.001f, (float)i * -0.001f);
         nir_def *tap = emit_shadow_2d_array_compare(
            &b, nir_fadd(&b, uv, off), layer, ref_z, 0, 1);
         s = nir_ffma(&b, tap, nir_imm_float(&b, 1.0f / 6.0f), s);
      }
      lo_res = s;
   }
   nir_pop_if(&b, NULL);

   nir_def *res = nir_if_phi(&b, hi_res, lo_res);
   nir_def *out = nir_vec4(&b, res, res, res, nir_imm_float(&b, 1.0f));
   nir_store_local_pixel_agx(&b, nir_f2f16(&b, out),
                             nir_imm_intN_t(&b, 0xff, 16), nir_undef(&b, 2, 16),
                             .base = 0, .write_mask = 0xf,
                             .format = PIPE_FORMAT_R16_FLOAT);

   agx_shader_info info = compile_g14g(b.shader);
   print_g14g_metrics("unit_toptier_subpeak_fs", info);
   EXPECT_EQ(info.stats.spills, 0u);
   EXPECT_EQ(info.stats.fills, 0u);
   EXPECT_LE(info.nr_gprs, 256u);
   EXPECT_GT(info.nonloop_sample_overlaps, 0u);
   ralloc_free(b.shader);
}

/* Verify 1-tap/iter fragment loops schedule their sample ahead of independent
 * ALU on AGX2 (samples >= 1 floor) while preserving full 1024T occupancy. */
TEST(Agx2IlpSampleOrder, SingleTapFragmentLoopIlpOnAgx2)
{
   void *mem = ralloc_context(NULL);
   agx_shader_key key = {};
   agx_device_key_set_target(&key.dev, AGX_CHIP_G14G);

   agx_builder *b = agx_test_builder(mem);
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_FRAGMENT;
   b->shader->out = rzalloc(mem, agx_shader_info);
   b->shader->nir = rzalloc(mem, nir_shader);
   b->shader->nir->info.stage = MESA_SHADER_FRAGMENT;

   agx_block *entry = agx_start_block(b->shader);
   agx_block *body = agx_test_block(b->shader);
   agx_block *latch = agx_test_block(b->shader);
   agx_block *exit = agx_test_block(b->shader);
   body->loop_header = true;
   agx_block_add_successor(entry, body);
   agx_block_add_successor(body, latch);
   agx_block_add_successor(body, exit);
   agx_block_add_successor(latch, body);

   b->cursor = agx_after_block(entry);
   agx_index cx = agx_preload(b, agx_register(0, AGX_SIZE_32));
   agx_index cy = agx_preload(b, agx_register(2, AGX_SIZE_32));
   agx_index a = agx_preload(b, agx_register(4, AGX_SIZE_32));
   agx_index c = agx_preload(b, agx_register(6, AGX_SIZE_32));
   agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
   agx_instr *cc = agx_collect_to(b, coords, 2);
   cc->src[0] = cx;
   cc->src[1] = cy;

   b->cursor = agx_after_block(body);
   /* Independent ALU chain before the single sample in source order. */
   agx_index x0 = agx_fadd(b, a, c);
   agx_index x1 = agx_fmul(b, x0, a);
   agx_index x2 = agx_fadd(b, x1, c);
   agx_index x3 = agx_fmul(b, x2, x0);
   agx_index tv = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
   agx_texture_load_to(b, tv, coords, agx_immediate(0), agx_immediate(0),
                       agx_immediate(0), agx_zero(), agx_null(), AGX_DIM_2D,
                       AGX_LOD_MODE_LOD_MIN, 0x1, false, false);
   agx_instr *sp = agx_split(b, 4, tv);
   sp->dest[0] = agx_temp(b->shader, AGX_SIZE_32);
   agx_index out = agx_fadd(b, x3, sp->dest[0]);
   agx_unit_test(b, out);

   agx_ilp_schedule(b->shader);

   int tex_pos = -1, x3_pos = -1, idx = 0;
   agx_foreach_instr_in_block(body, I) {
      if (I->op == AGX_OPCODE_TEXTURE_LOAD)
         tex_pos = idx;
      if (I->nr_dests > 0 && I->dest[0].value == x3.value)
         x3_pos = idx;
      idx++;
   }
   EXPECT_GE(tex_pos, 0);
   EXPECT_LT(tex_pos, x3_pos);

   agx_ra(b->shader);
   EXPECT_FALSE(b->shader->ra_failed);
   EXPECT_LE(b->shader->max_reg + 1u, 104u);
   ralloc_free(mem);
}

/* Verify AGX2 VS agx_hoist_loads hoists >4-op address chains and preserves
 * FIFO texture issue order (never reversing tex0, tex1, tex2 into LIFO). */
TEST(Agx2IlpSampleOrder, HoistLoadsPreservesFifoTexOrderAndLongVsChainOnAgx2)
{
   void *mem = ralloc_context(NULL);
   agx_shader_key key = {};
   agx_device_key_set_target(&key.dev, AGX_CHIP_G14G);

   /* 1. Multi-tap VS texture hoisting preserves FIFO order (0, 1, 2). */
   {
      agx_builder *b = agx_test_builder(mem);
      b->shader->key = &key;
      b->shader->stage = MESA_SHADER_VERTEX;

      agx_index cx = agx_preload(b, agx_register(0, AGX_SIZE_32));
      agx_index cy = agx_preload(b, agx_register(2, AGX_SIZE_32));
      agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
      agx_instr *cc = agx_collect_to(b, coords, 2);
      cc->src[0] = cx;
      cc->src[1] = cy;

      agx_index acc = agx_mov_imm(b, 32, 0);
      agx_index t[3];
      for (unsigned i = 0; i < 3; ++i) {
         t[i] = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
         agx_texture_load_to(b, t[i], coords, agx_immediate(0),
                             agx_immediate(0), agx_immediate(i), agx_zero(),
                             agx_null(), AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN, 0x1,
                             false, false);
         agx_instr *sp = agx_split(b, 4, t[i]);
         sp->dest[0] = agx_temp(b->shader, AGX_SIZE_32);
         acc = agx_fadd(b, acc, sp->dest[0]);
      }
      agx_unit_test(b, acc);

      EXPECT_TRUE(agx_hoist_loads(b->shader));
      agx_validate(b->shader, "agx2 vs fifo tex hoist");

      std::vector<unsigned> order;
      agx_foreach_instr_in_block(agx_start_block(b->shader), I) {
         if (I->op == AGX_OPCODE_TEXTURE_LOAD)
            order.push_back(I->dest[0].value);
      }
      ASSERT_EQ(order.size(), 3u);
      EXPECT_EQ(order[0], t[0].value);
      EXPECT_EQ(order[1], t[1].value);
      EXPECT_EQ(order[2], t[2].value);
   }

   /* 2. Long (>4-op) VS address chain hoists across unrelated ALU on AGX2. */
   {
      agx_builder *b = agx_test_builder(mem);
      b->shader->key = &key;
      b->shader->stage = MESA_SHADER_VERTEX;

      agx_index x = agx_preload(b, agx_register(0, AGX_SIZE_32));
      agx_index y = agx_preload(b, agx_register(2, AGX_SIZE_32));
      agx_index work = agx_fadd(b, x, y);
      work = agx_fmul(b, work, x);

      /* 6-instruction address chain (> old AGX2 chain_limit of 4). */
      agx_index idx = agx_iadd(b, x, agx_immediate(1), 0);
      idx = agx_iadd(b, idx, agx_immediate(2), 0);
      idx = agx_iadd(b, idx, agx_immediate(4), 0);
      idx = agx_iadd(b, idx, agx_immediate(8), 0);
      idx = agx_iadd(b, idx, agx_immediate(16), 0);
      idx = agx_iadd(b, idx, agx_immediate(32), 0);
      agx_index ld = agx_temp(b->shader, AGX_SIZE_32);
      agx_device_load_to(b, ld, agx_uniform(0, AGX_SIZE_64), idx,
                         AGX_FORMAT_I32, 0x1, 0, false);
      agx_unit_test(b, agx_fadd(b, work, ld));

      EXPECT_TRUE(agx_hoist_loads(b->shader));
      agx_validate(b->shader, "agx2 vs long chain hoist");

      int ld_pos = -1, work_pos = -1, pos = 0;
      agx_foreach_instr_in_block(agx_start_block(b->shader), I) {
         if (I->op == AGX_OPCODE_DEVICE_LOAD)
            ld_pos = pos;
         if (I->nr_dests > 0 && I->dest[0].value == work.value)
            work_pos = pos;
         pos++;
      }
      EXPECT_GE(ld_pos, 0);
      EXPECT_LT(ld_pos, work_pos);
   }

   ralloc_free(mem);
}

/* Verify AGX2 non-fragment loop sample sinking/hoisting compiles cleanly and
 * overlaps loop samples without spills. */
TEST(Agx2IlpSampleOrder, SinkAndHoistLoopSamplesOnAgx2)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "agx2_vs_loop_sample_hoist");
   b.shader->info.io_lowered = true;
   b.shader->info.internal = false;
   b.shader->info.outputs_written = VARYING_BIT_POS;

   nir_def *n_iters = nir_load_preamble(&b, 1, 32, .base = 0);
   nir_def *vid = nir_load_vertex_id(&b);
   nir_def *lod0 = nir_imm_float(&b, 0.0f);

   nir_variable *v_i = nir_local_variable_create(b.impl, glsl_uint_type(), "i");
   nir_variable *v_acc =
      nir_local_variable_create(b.impl, glsl_vec4_type(), "acc");
   nir_store_var(&b, v_i, nir_imm_int(&b, 0), 1);
   nir_store_var(&b, v_acc, nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 0.0f), 0xf);

   nir_push_loop(&b);
   {
      nir_def *i = nir_load_var(&b, v_i);
      nir_push_if(&b, nir_uge(&b, i, n_iters));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_def *u0 = nir_fmul_imm(&b, nir_u2f32(&b, nir_iadd(&b, vid, i)), 0.01f);
      nir_def *v0 = nir_fmul_imm(&b, nir_u2f32(&b, i), 0.02f);
      nir_def *t0 = emit_tex2d_lod(&b, nir_vec2(&b, u0, v0), lod0, 0, 0);
      nir_def *a1 = nir_fadd(&b, nir_load_var(&b, v_acc), t0);

      nir_def *zero4 = nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 0.0f);
      nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, i, 1), 0));
      nir_def *tc = emit_tex2d_lod(&b, nir_vec2(&b, v0, u0), lod0, 1, 0);
      nir_push_else(&b, NULL);
      nir_pop_if(&b, NULL);
      nir_def *pc = nir_if_phi(&b, tc, zero4);
      nir_def *a2 = nir_fadd(&b, a1, pc);

      nir_def *t2 =
         emit_tex2d_lod(&b, nir_vec2(&b, nir_fadd_imm(&b, u0, 0.5f), v0), lod0,
                        2, 0);
      nir_def *a3 = nir_fadd(&b, a2, t2);
      nir_store_var(&b, v_acc, a3, 0xf);
      nir_store_var(&b, v_i, nir_iadd_imm(&b, i, 1), 1);
   }
   nir_pop_loop(&b, NULL);

   nir_def *res = nir_load_var(&b, v_acc);
   for (unsigned c = 0; c < 4; ++c)
      nir_store_uvs_agx(&b, nir_channel(&b, res, c),
                        nir_imm_intN_t(&b, c, 16));

   agx_shader_info info = compile_g14g(b.shader);
   EXPECT_EQ(info.stats.spills, 0u);
   EXPECT_EQ(info.stats.fills, 0u);
   EXPECT_EQ(agx_occupancy_for_register_count(info.nr_gprs).max_threads, 1024u);
   ralloc_free(b.shader);
}

/* Verify guarded fragment textures sink intervening blend ALU on AGX2
 * (user shader with internal = false) while keeping full 1024T occupancy. */
TEST(Agx2IlpSampleOrder, SinkFragSampleUsesGuardedTexturesOnAgx2)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "agx2_guarded_frag_textures");
   b.shader->info.io_lowered = true;
   b.shader->info.internal = false;

   nir_def *flags = nir_load_preamble(&b, 1, 32, .base = 0);
   nir_def *uv = nir_channels(&b, nir_load_frag_coord(&b), 0x3);
   nir_def *w = nir_imm_float16(&b, 0.5);
   nir_def *one = nir_imm_float16(&b, 1.0);
   nir_def *acc = nir_imm_float16(&b, 0.25);

   for (unsigned i = 0; i < 4; ++i) {
      nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, flags, 1u << i), 0));
      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 2);
      tex->op = nir_texop_txl;
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex->dest_type = nir_type_float16;
      tex->coord_components = 2;
      tex->texture_index = i;
      tex->sampler_index = 0;
      tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_backend1, uv);
      tex->src[1] =
         nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float16(&b, 0.0));
      nir_def_init(&tex->instr, &tex->def, 4, 16);
      nir_builder_instr_insert(&b, &tex->instr);
      nir_def *ch = nir_channel(&b, &tex->def, 0);
      nir_push_else(&b, NULL);
      nir_pop_if(&b, NULL);
      nir_def *p = nir_if_phi(&b, ch, one);
      acc = nir_ffma(&b, p, w, acc);
   }

   nir_def *out = nir_vec4(&b, acc, acc, acc, acc);
   nir_store_local_pixel_agx(&b, out, nir_imm_intN_t(&b, 0xff, 16),
                             nir_undef(&b, 2, 16), .base = 0, .write_mask = 0xf,
                             .format = PIPE_FORMAT_R16_FLOAT);

   agx_shader_info info = compile_g14g(b.shader);
   EXPECT_EQ(info.stats.spills, 0u);
   EXPECT_EQ(info.stats.fills, 0u);
   EXPECT_EQ(agx_occupancy_for_register_count(info.nr_gprs).max_threads, 1024u);
   ralloc_free(b.shader);
}

/* Verify agx_measure_sample_overlaps populates AGX2 overlap telemetry on G14G. */
TEST(Agx2IlpSampleOrder, OverlapTelemetryPopulatedOnAgx2)
{
   nir_shader *s = build_9tap_shadow_pbr_fs();
   agx_shader_info info = compile_g14g(s);
   EXPECT_EQ(info.stats.spills, 0u);
   EXPECT_EQ(info.stats.fills, 0u);
   EXPECT_EQ(agx_occupancy_for_register_count(info.nr_gprs).max_threads, 1024u);
   EXPECT_GT(info.nonloop_sample_overlaps, 0u);
   EXPECT_GT(info.nonloop_sample_issue_dist, 0u);
   EXPECT_GT(info.nonloop_mem_overlaps, 0u);
   ralloc_free(s);
}

/* Verify AGX2 scheduling and sub-peak batching never hoist AUTO_LOD texture
 * samples across a fragment discard (SAMPLE_MASK) and never hoist device loads
 * across a MEMORY_BARRIER. */
TEST(Agx2IlpSampleOrder, SubpeakBatcherDoesNotHoistAutoLodAcrossDiscardOrBarrier)
{
   void *mem = ralloc_context(NULL);
   agx_shader_key key = {};
   agx_device_key_set_target(&key.dev, AGX_CHIP_G14G);

   agx_builder *b = agx_test_builder(mem);
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_FRAGMENT;
   b->shader->out = rzalloc(mem, agx_shader_info);
   b->shader->nir = rzalloc(mem, nir_shader);
   b->shader->nir->info.stage = MESA_SHADER_FRAGMENT;

   agx_index cx = agx_preload(b, agx_register(0, AGX_SIZE_32));
   agx_index cy = agx_preload(b, agx_register(2, AGX_SIZE_32));
   agx_index mask = agx_preload(b, agx_register(4, AGX_SIZE_16));
   agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
   agx_instr *cc = agx_collect_to(b, coords, 2);
   cc->src[0] = cx;
   cc->src[1] = cy;

   /* Emit a discard before >16 AUTO_LOD texture samples (exercising both ILP
    * scheduling and the AGX2 sub-peak batcher), followed by a MEMORY_BARRIER
    * before independent device loads. */
   agx_index work = agx_fadd(b, cx, cy);
   agx_sample_mask(b, agx_immediate(0xff), mask);

   agx_index acc = work;
   for (unsigned i = 0; i < 18; ++i) {
      agx_index tv = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
      agx_texture_sample_to(b, tv, coords, agx_immediate(0), agx_immediate(0),
                            agx_immediate(i & 3u), agx_immediate(0), agx_null(),
                            AGX_DIM_2D, AGX_LOD_MODE_AUTO_LOD, 0xf, false,
                            false, false, AGX_GATHER_NONE, false);
      agx_instr *sp = agx_split(b, 4, tv);
      sp->dest[0] = agx_temp(b->shader, AGX_SIZE_32);
      acc = agx_fadd(b, acc, sp->dest[0]);
   }

   agx_memory_barrier(b);

   for (unsigned i = 0; i < 4; ++i) {
      agx_index ld = agx_temp(b->shader, AGX_SIZE_32);
      agx_device_load_to(b, ld, agx_uniform(0, AGX_SIZE_64),
                         agx_immediate(i * 4u), AGX_FORMAT_I32, 0x1, 0, false);
      acc = agx_fadd(b, acc, ld);
   }
   agx_unit_test(b, acc);

   agx_ilp_schedule(b->shader);
   agx_validate(b->shader, "agx2 subpeak auto_lod barrier safety");

   int mask_pos = -1, barrier_pos = -1, first_tex_pos = -1, first_ld_pos = -1;
   int idx = 0;
   agx_foreach_instr_in_block(agx_start_block(b->shader), I) {
      if (I->op == AGX_OPCODE_SAMPLE_MASK)
         mask_pos = idx;
      else if (I->op == AGX_OPCODE_MEMORY_BARRIER)
         barrier_pos = idx;
      else if (I->op == AGX_OPCODE_TEXTURE_SAMPLE && first_tex_pos < 0)
         first_tex_pos = idx;
      else if (I->op == AGX_OPCODE_DEVICE_LOAD && first_ld_pos < 0)
         first_ld_pos = idx;
      idx++;
   }
   EXPECT_GE(mask_pos, 0);
   EXPECT_GT(first_tex_pos, mask_pos);
   EXPECT_GT(barrier_pos, mask_pos);
   EXPECT_GT(first_ld_pos, barrier_pos);
   ralloc_free(mem);
}

/* Verify a single-block AGX2 fragment shader with an isolated high-pressure
 * live phase (~220 halves) followed by sub-peak AUTO_LOD texture samples and
 * device loads preserves the peak without spilling while batching the later
 * async phases. */
TEST(Agx2IlpSampleOrder, SubpeakBatcherPreservesHighPressurePeakAndBatchesLaterPhase)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options,
      "agx2_single_block_peak_then_subpeak_async");
   b.shader->info.io_lowered = true;
   b.shader->info.internal = false;

   nir_def *ptr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *fc = nir_load_frag_coord(&b);
   nir_def *uv = nir_fmul_imm(&b, nir_channels(&b, fc, 0x3), 1.0f / 1024.0f);

   /* Phase 1: isolated high-pressure live range (~220 halves peak), collapsed
    * to a single scalar before Phase 2. */
   std::vector<nir_def *> vals;
   for (unsigned i = 0; i < 27; ++i) {
      nir_def *v = nir_load_global(&b, 4, 32,
                                   nir_iadd_imm(&b, ptr, (uint64_t)i * 16),
                                   .align_mul = 16);
      vals.push_back(v);
   }
   nir_def *acc4 = nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 0.0f);
   for (unsigned i = 0; i < vals.size(); ++i)
      acc4 = nir_ffma(&b, vals[i], vals[vals.size() - 1 - i], acc4);
   nir_def *sum = nir_fadd(&b,
                           nir_fadd(&b, nir_channel(&b, acc4, 0),
                                    nir_channel(&b, acc4, 1)),
                           nir_fadd(&b, nir_channel(&b, acc4, 2),
                                    nir_channel(&b, acc4, 3)));

   /* Phase 2: sub-peak 12-tap AUTO_LOD texture burst. */
   for (unsigned i = 0; i < 12; ++i) {
      nir_def *off =
         nir_imm_vec2(&b, (float)(i % 4) * 0.002f, (float)(i / 4) * -0.002f);
      nir_def *t = emit_tex2d_auto(&b, nir_fadd(&b, uv, off), i & 3u, 0);
      sum = nir_ffma(&b, nir_channel(&b, t, 0), nir_imm_float(&b, 0.08f), sum);
      sum = nir_ffma(&b, nir_channel(&b, t, 1), nir_imm_float(&b, 0.04f), sum);
   }

   /* Phase 3: sub-peak independent global device loads. */
   for (unsigned i = 0; i < 8; ++i) {
      nir_def *v = nir_load_global(
         &b, 4, 32, nir_iadd_imm(&b, ptr, (uint64_t)(64 + i) * 16),
         .align_mul = 16);
      sum = nir_ffma(&b, nir_channel(&b, v, 0), nir_channel(&b, v, 1), sum);
      sum = nir_ffma(&b, nir_channel(&b, v, 2), nir_channel(&b, v, 3), sum);
   }

   nir_def *out = nir_vec4(&b, sum, sum, sum, nir_imm_float(&b, 1.0f));
   nir_store_local_pixel_agx(&b, nir_f2f16(&b, out),
                             nir_imm_intN_t(&b, 0xff, 16), nir_undef(&b, 2, 16),
                             .base = 0, .write_mask = 0xf,
                             .format = PIPE_FORMAT_R16_FLOAT);

   agx_shader_info info = compile_g14g(b.shader);
   print_g14g_metrics("unit_single_block_peak_subpeak_fs", info);
   EXPECT_EQ(info.stats.spills, 0u);
   EXPECT_EQ(info.stats.fills, 0u);
   EXPECT_LE(info.nr_gprs, 232u);
   EXPECT_LE(info.waits, 14u);
   EXPECT_GE(info.nonloop_sample_overlaps, 12u);
   EXPECT_GT(info.nonloop_mem_overlaps, 0u);
   ralloc_free(b.shader);
}

/* Verify AGX2 remat_only spilling does not hoist sparse async SPLITs right
 * after masked async producers on sub-k spans (which would expose unmasked
 * lanes to WAW reuse before wait completion), while still hoisting dense
 * padded non-sparse splits to recover register alignment padding. */
TEST(Agx2IlpSampleOrder, RematOnlySpillGuardsSparseAsyncSplitHoistingOnAgx2)
{
   void *mem = ralloc_context(NULL);
   agx_shader_key key = {};
   agx_device_key_set_target(&key.dev, AGX_CHIP_G14G);

   agx_builder *b = agx_test_builder(mem);
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_FRAGMENT;
   b->shader->out = rzalloc(mem, agx_shader_info);
   b->shader->nir = rzalloc(mem, nir_shader);
   b->shader->nir->info.stage = MESA_SHADER_FRAGMENT;

   agx_index cx = agx_preload(b, agx_register(0, AGX_SIZE_32));
   agx_index cy = agx_preload(b, agx_register(2, AGX_SIZE_32));
   agx_index ptr = agx_preload(b, agx_register(4, AGX_SIZE_64));
   agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
   agx_instr *cc = agx_collect_to(b, coords, 2);
   cc->src[0] = cx;
   cc->src[1] = cy;

   /* Sparse async split (2 of 4 lanes live) after a masked texture_sample,
    * separated by independent ALU well below k = 104. */
   agx_index tv = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
   agx_texture_sample_to(b, tv, coords, agx_immediate(0), agx_immediate(0),
                         agx_immediate(0), agx_immediate(0), agx_null(),
                         AGX_DIM_2D, AGX_LOD_MODE_AUTO_LOD, 0x3, false, false,
                         false, AGX_GATHER_NONE, false);

   agx_index acc = agx_fadd(b, cx, cy);
   for (unsigned i = 0; i < 6; ++i)
      acc = agx_fadd(b, acc, cx);

   agx_instr *sparse_sp = agx_split(b, 4, tv);
   sparse_sp->dest[0] = agx_temp(b->shader, AGX_SIZE_32);
   sparse_sp->dest[1] = agx_temp(b->shader, AGX_SIZE_32);
   acc = agx_fadd(b, acc, sparse_sp->dest[0]);
   acc = agx_fadd(b, acc, sparse_sp->dest[1]);

   /* Dense padded vec3 device_load split (all 3 lanes live, 8 -> 6 halves). */
   agx_index dl = agx_vec_temp(b->shader, AGX_SIZE_32, 3);
   agx_device_load_to(b, dl, ptr, agx_immediate(0), AGX_FORMAT_I32, 0x7, 0,
                      false);
   for (unsigned i = 0; i < 4; ++i)
      acc = agx_fadd(b, acc, cy);

   agx_instr *dense_sp = agx_split(b, 3, dl);
   for (unsigned i = 0; i < 3; ++i)
      dense_sp->dest[i] = agx_temp(b->shader, AGX_SIZE_32);
   acc = agx_fadd(b, acc, dense_sp->dest[0]);
   acc = agx_fadd(b, acc, dense_sp->dest[1]);
   acc = agx_fadd(b, acc, dense_sp->dest[2]);

   agx_unit_test(b, acc);

   agx_compute_liveness(b->shader);
   agx_spill(b->shader, 104, true);

   int tex_pos = -1, sparse_pos = -1, ld_pos = -1, dense_pos = -1;
   int idx = 0;
   agx_foreach_instr_in_block(agx_start_block(b->shader), I) {
      if (I->op == AGX_OPCODE_TEXTURE_SAMPLE)
         tex_pos = idx;
      else if (I == sparse_sp)
         sparse_pos = idx;
      else if (I->op == AGX_OPCODE_DEVICE_LOAD)
         ld_pos = idx;
      else if (I == dense_sp)
         dense_pos = idx;
      idx++;
   }

   EXPECT_GE(tex_pos, 0);
   EXPECT_GT(sparse_pos, tex_pos + 1);
   EXPECT_GE(ld_pos, 0);
   EXPECT_EQ(dense_pos, ld_pos + 1);
   ralloc_free(mem);
}

/* Verify AGX2 ILP scheduling anchors sparse async SPLITs immediately before
 * their first consumer (past independent intervening ALU) when within the
 * static occupancy tier ceiling. */
TEST(Agx2IlpSampleOrder, IlpScheduleAnchorsSparseAsyncSplitsNearConsumerOnAgx2)
{
   void *mem = ralloc_context(NULL);
   agx_shader_key key = {};
   agx_device_key_set_target(&key.dev, AGX_CHIP_G14G);

   agx_builder *b = agx_test_builder(mem);
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_FRAGMENT;
   b->shader->out = rzalloc(mem, agx_shader_info);
   b->shader->nir = rzalloc(mem, nir_shader);
   b->shader->nir->info.stage = MESA_SHADER_FRAGMENT;

   agx_index cx = agx_preload(b, agx_register(0, AGX_SIZE_32));
   agx_index cy = agx_preload(b, agx_register(2, AGX_SIZE_32));
   agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
   agx_instr *cc = agx_collect_to(b, coords, 2);
   cc->src[0] = cx;
   cc->src[1] = cy;

   /* Sparse split placed right after a masked texture_sample, followed by an
    * independent ALU chain before the split result is actually consumed. */
   agx_index tv = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
   agx_texture_sample_to(b, tv, coords, agx_immediate(0), agx_immediate(0),
                         agx_immediate(0), agx_immediate(0), agx_null(),
                         AGX_DIM_2D, AGX_LOD_MODE_AUTO_LOD, 0x1, false, false,
                         false, AGX_GATHER_NONE, false);

   agx_instr *sparse_sp = agx_split(b, 4, tv);
   sparse_sp->dest[0] = agx_temp(b->shader, AGX_SIZE_32);

   agx_index work = agx_fadd(b, cx, cy);
   for (unsigned i = 0; i < 6; ++i)
      work = agx_fadd(b, work, cx);

   agx_instr *consumer = agx_fadd_to(b, agx_temp(b->shader, AGX_SIZE_32), work,
                                     sparse_sp->dest[0]);
   agx_unit_test(b, consumer->dest[0]);

   agx_ilp_schedule(b->shader);
   agx_validate(b->shader, "agx2 ilp sparse split anchor");

   int tex_pos = -1, sparse_pos = -1, consumer_pos = -1;
   int idx = 0;
   agx_foreach_instr_in_block(agx_start_block(b->shader), I) {
      if (I->op == AGX_OPCODE_TEXTURE_SAMPLE)
         tex_pos = idx;
      else if (I == sparse_sp)
         sparse_pos = idx;
      else if (I == consumer)
         consumer_pos = idx;
      idx++;
   }

   EXPECT_GE(tex_pos, 0);
   EXPECT_GT(sparse_pos, tex_pos + 1);
   EXPECT_EQ(sparse_pos, consumer_pos - 1);
   ralloc_free(mem);
}

} /* namespace */
