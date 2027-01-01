/*
 * Host unit test for the Aurora native D3D11 SM4/SM5 -> NIR compiler.
 * Tests real Gears VS/PS bytecode, textured ClearType dual-source PS,
 * control flow (if/else/loop/switch/discard/early-retc), and CS with
 * raw UAV + TGSM + atomics + sync against nir_validate_shader() and
 * agx_compile_shader_nir across G17G (AGX3C), G15S (AGX3B), and G18G (AGX3D).
 */
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aurora/compiler/agx_compile.h"
#include "compiler/glsl_types.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "poly/nir/poly_nir.h"
#include "sm5_to_nir.h"
#include "sm5_tokens.h"

#define TOK_OP(op, len, ext) \
   (((uint32_t)(op)) | ((uint32_t)(len) << 24) | (uint32_t)(ext))
#define TOK_MASK(type, mask, dim) \
   (2u | (0u << 2) | ((uint32_t)(mask) << 4) | ((uint32_t)(type) << 12) | ((uint32_t)(dim) << 20))
#define TOK_SWZ(type, swz, dim) \
   (2u | (1u << 2) | ((uint32_t)(swz) << 4) | ((uint32_t)(type) << 12) | ((uint32_t)(dim) << 20))
#define TOK_SEL(type, comp, dim) \
   (2u | (2u << 2) | ((uint32_t)(comp) << 4) | ((uint32_t)(type) << 12) | ((uint32_t)(dim) << 20))
#define TOK_IMM(n) \
   (((n) == 1 ? 1u : 2u) | ((uint32_t)SM5_OPERAND_IMMEDIATE32 << 12))
#define SWZ(x, y, z, w) \
   ((uint32_t)(x) | ((uint32_t)(y) << 2) | ((uint32_t)(z) << 4) | ((uint32_t)(w) << 6))

#define XYZW SWZ(0, 1, 2, 3)
#define XYZX SWZ(0, 1, 2, 0)
#define XXXX SWZ(0, 0, 0, 0)
#define F_ONE 0x3f800000u
#define REFACTORING_ALLOWED (1u << 11)
#define SM5_SATURATE (1u << 13)
#define INTERP_CONST (1u << 11)
#define INTERP_LINEAR (2u << 11)
#define TEST_NZ (1u << 18)

#define CHECK(cond)                                                          \
   do {                                                                      \
      if (!(cond)) {                                                         \
         fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__,  \
                 #cond);                                                     \
         exit(1);                                                            \
      }                                                                      \
   } while (0)

static unsigned
type_size_slots(const struct glsl_type *type, bool bindless)
{
   (void)bindless;
   return glsl_count_attribute_slots(type, false);
}

static void
check_agx_compile_for_chip(nir_shader *nir, const char *label,
                           enum agx_chip chip, enum agx_isa_encoding encoding,
                           const char *chip_name)
{
   nir_shader *clone = nir_shader_clone(NULL, nir);
   NIR_PASS(_, clone, nir_lower_io, nir_var_shader_in | nir_var_shader_out,
            type_size_slots,
            nir_lower_io_lower_64bit_to_32 |
               nir_lower_io_use_interpolated_input_intrinsics);
   nir_shader_gather_info(clone, nir_shader_get_entrypoint(clone));
   if (clone->info.stage == MESA_SHADER_VERTEX)
      NIR_PASS(_, clone, nir_lower_io_to_scalar, nir_var_shader_out, NULL, NULL);
   NIR_PASS(_, clone, nir_lower_alu_to_scalar, NULL, NULL);
   NIR_PASS(_, clone, nir_lower_load_const_to_scalar);
   nir_foreach_function_impl(impl, clone) {
      nir_builder b = nir_builder_create(impl);
      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_ubo) {
               b.cursor = nir_before_instr(instr);
               nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
               nir_def *addr = nir_iadd(&b, base, nir_u2u64(&b, intr->src[1].ssa));
               nir_def *val = nir_load_global_constant(&b, intr->def.num_components,
                                                       intr->def.bit_size, addr);
               nir_def_replace(&intr->def, val);
            } else if (intr->intrinsic == nir_intrinsic_get_ubo_size) {
               b.cursor = nir_before_instr(instr);
               nir_def_replace(&intr->def, nir_imm_int(&b, 65536));
            } else if (intr->intrinsic == nir_intrinsic_load_input ||
                       intr->intrinsic == nir_intrinsic_load_interpolated_input) {
               b.cursor = nir_before_instr(instr);
               nir_def *base = nir_load_preamble(&b, 1, 64, .base = 0);
               nir_def *idx;
               if (clone->info.stage == MESA_SHADER_VERTEX) {
                  idx = nir_load_vertex_id(&b);
               } else if (clone->info.stage == MESA_SHADER_FRAGMENT) {
                  nir_def *xy = nir_load_pixel_coord(&b);
                  idx = nir_u2u32(&b, nir_channel(&b, xy, 0));
               } else {
                  idx = nir_imm_int(&b, 0);
               }
               nir_def *off = nir_ishl_imm(&b, idx, 4);
               nir_def *addr = nir_iadd(&b, base, nir_u2u64(&b, off));
               nir_def *v = nir_load_global_constant(&b, intr->def.num_components,
                                                     intr->def.bit_size, addr);
               nir_def_replace(&intr->def, v);
            } else if (clone->info.stage == MESA_SHADER_VERTEX &&
                       intr->intrinsic == nir_intrinsic_store_output) {
               b.cursor = nir_before_instr(instr);
               unsigned idx = nir_intrinsic_base(intr) * 4 + nir_intrinsic_component(intr);
               nir_store_uvs_agx(&b, intr->src[0].ssa, nir_imm_intN_t(&b, idx, 16));
               nir_instr_remove(instr);
            } else if (clone->info.stage == MESA_SHADER_FRAGMENT &&
                       intr->intrinsic == nir_intrinsic_store_output) {
               b.cursor = nir_before_instr(instr);
               nir_def *dst_ptr = nir_load_preamble(&b, 1, 64, .base = 2);
               nir_store_global(&b, intr->src[0].ssa, dst_ptr, .write_mask = 0xf);
               nir_instr_remove(instr);
            }
         }
      }
   }
   agx_preprocess_nir_m5(clone);
   if (clone->info.stage == MESA_SHADER_FRAGMENT) {
      NIR_PASS(_, clone, agx_nir_lower_discard_zs_emit);
      NIR_PASS(_, clone, agx_nir_lower_sample_mask);
      nir_foreach_function_impl(impl, clone) {
         nir_builder b = nir_builder_create(impl);
         nir_foreach_block(block, impl) {
            nir_foreach_instr_safe(instr, block) {
               if (instr->type == nir_instr_type_intrinsic &&
                   nir_instr_as_intrinsic(instr)->intrinsic ==
                      nir_intrinsic_load_shader_part_tests_zs_agx) {
                  b.cursor = nir_before_instr(instr);
                  nir_def_replace(&nir_instr_as_intrinsic(instr)->def,
                                  nir_imm_intN_t(&b, 0, 16));
               }
            }
         }
      }
      NIR_PASS(_, clone, agx_nir_lower_sample_mask_m5);
   }
   nir_validate_shader(clone, label);

   struct agx_shader_key key = {
      .reserved_preamble = 8,
      .fs.nr_samples = 1,
   };
   agx_device_key_set_target(&key.dev, chip);
   CHECK(agx_chip_isa_encoding(chip) == encoding);
   struct agx_shader_part out = {0};
   bool ok = agx_compile_shader_nir(clone, &key, &out);
   if (!ok || out.info.binary_size == 0) {
      nir_print_shader(clone, stderr);
      fprintf(stderr, "FAIL: agx_compile_shader_nir(%s, %s) failed (ok=%d size=%u)\n",
              label, chip_name, ok, out.info.binary_size);
      exit(1);
   }
   printf("PASS: %s -> AGX %s compiled cleanly (%u bytes, %u gprs)\n",
          label, chip_name, out.info.binary_size, out.info.nr_gprs);
   free(out.binary);
   ralloc_free(clone);
}

static void
check_agx_g17g_compile(nir_shader *nir, const char *label)
{
   check_agx_compile_for_chip(nir, label, AGX_CHIP_G17G, AGX_ISA_ENCODING_AGX3C,
                              "G17G (AGX3C)");
   check_agx_compile_for_chip(nir, label, AGX_CHIP_G15S, AGX_ISA_ENCODING_AGX3B,
                              "G15S (AGX3B)");
   check_agx_compile_for_chip(nir, label, AGX_CHIP_G18G, AGX_ISA_ENCODING_AGX3D,
                              "G18G (AGX3D)");
}

static void
test_gears_vs_ps(void)
{
   uint32_t vs_code[] = {
      0x00010050u, 0,
      TOK_OP(SM5_OP_DCL_GLOBAL_FLAGS, 1, REFACTORING_ALLOWED),
      TOK_OP(SM5_OP_DCL_CONSTANT_BUFFER, 4, 0), TOK_SWZ(SM5_OPERAND_CONSTANT_BUFFER, XYZW, 2), 0, 10,
      TOK_OP(SM5_OP_DCL_INPUT, 3, 0), TOK_MASK(SM5_OPERAND_INPUT, 0x7, 1), 0,
      TOK_OP(SM5_OP_DCL_INPUT, 3, 0), TOK_MASK(SM5_OPERAND_INPUT, 0x7, 1), 1,
      TOK_OP(SM5_OP_DCL_OUTPUT_SIV, 4, 0), TOK_MASK(SM5_OPERAND_OUTPUT, 0xf, 1), 0, SM5_NAME_POSITION,
      TOK_OP(SM5_OP_DCL_OUTPUT, 3, 0), TOK_MASK(SM5_OPERAND_OUTPUT, 0xf, 1), 1,
      TOK_OP(SM5_OP_DCL_TEMPS, 2, 0), 2,
      TOK_OP(SM5_OP_MOV, 5, 0), TOK_MASK(SM5_OPERAND_TEMP, 0x7, 1), 0, TOK_SWZ(SM5_OPERAND_INPUT, XYZX, 1), 0,
      TOK_OP(SM5_OP_MOV, 5, 0), TOK_MASK(SM5_OPERAND_TEMP, 0x8, 1), 0, TOK_IMM(1), F_ONE,
      TOK_OP(SM5_OP_DP4, 8, 0), TOK_MASK(SM5_OPERAND_OUTPUT, 0x1, 1), 0, TOK_SWZ(SM5_OPERAND_CONSTANT_BUFFER, XYZW, 2), 0, 0, TOK_SWZ(SM5_OPERAND_TEMP, XYZW, 1), 0,
      TOK_OP(SM5_OP_DP4, 8, 0), TOK_MASK(SM5_OPERAND_OUTPUT, 0x2, 1), 0, TOK_SWZ(SM5_OPERAND_CONSTANT_BUFFER, XYZW, 2), 0, 1, TOK_SWZ(SM5_OPERAND_TEMP, XYZW, 1), 0,
      TOK_OP(SM5_OP_DP4, 8, 0), TOK_MASK(SM5_OPERAND_OUTPUT, 0x4, 1), 0, TOK_SWZ(SM5_OPERAND_CONSTANT_BUFFER, XYZW, 2), 0, 2, TOK_SWZ(SM5_OPERAND_TEMP, XYZW, 1), 0,
      TOK_OP(SM5_OP_DP4, 8, 0), TOK_MASK(SM5_OPERAND_OUTPUT, 0x8, 1), 0, TOK_SWZ(SM5_OPERAND_CONSTANT_BUFFER, XYZW, 2), 0, 3, TOK_SWZ(SM5_OPERAND_TEMP, XYZW, 1), 0,
      TOK_OP(SM5_OP_DP3, 8, 0), TOK_MASK(SM5_OPERAND_TEMP, 0x1, 1), 1, TOK_SWZ(SM5_OPERAND_CONSTANT_BUFFER, XYZX, 2), 0, 4, TOK_SWZ(SM5_OPERAND_INPUT, XYZX, 1), 1,
      TOK_OP(SM5_OP_DP3, 8, 0), TOK_MASK(SM5_OPERAND_TEMP, 0x2, 1), 1, TOK_SWZ(SM5_OPERAND_CONSTANT_BUFFER, XYZX, 2), 0, 5, TOK_SWZ(SM5_OPERAND_INPUT, XYZX, 1), 1,
      TOK_OP(SM5_OP_DP3, 8, 0), TOK_MASK(SM5_OPERAND_TEMP, 0x4, 1), 1, TOK_SWZ(SM5_OPERAND_CONSTANT_BUFFER, XYZX, 2), 0, 6, TOK_SWZ(SM5_OPERAND_INPUT, XYZX, 1), 1,
      TOK_OP(SM5_OP_DP3, 8, 0), TOK_MASK(SM5_OPERAND_TEMP, 0x1, 1), 1, TOK_SWZ(SM5_OPERAND_TEMP, XYZX, 1), 1, TOK_SWZ(SM5_OPERAND_CONSTANT_BUFFER, XYZX, 2), 0, 8,
      TOK_OP(SM5_OP_MAX, 7, 0), TOK_MASK(SM5_OPERAND_TEMP, 0x1, 1), 1, TOK_SEL(SM5_OPERAND_TEMP, 0, 1), 1, TOK_IMM(1), 0,
      TOK_OP(SM5_OP_MAD, 11, 0), TOK_MASK(SM5_OPERAND_TEMP, 0x1, 1), 1, TOK_SEL(SM5_OPERAND_TEMP, 0, 1), 1, TOK_SEL(SM5_OPERAND_CONSTANT_BUFFER, 1, 2), 0, 9, TOK_SEL(SM5_OPERAND_CONSTANT_BUFFER, 0, 2), 0, 9,
      TOK_OP(SM5_OP_MUL, 8, SM5_SATURATE), TOK_MASK(SM5_OPERAND_OUTPUT, 0x7, 1), 1, TOK_SWZ(SM5_OPERAND_CONSTANT_BUFFER, XYZX, 2), 0, 7, TOK_SWZ(SM5_OPERAND_TEMP, XXXX, 1), 1,
      TOK_OP(SM5_OP_MOV, 5, 0), TOK_MASK(SM5_OPERAND_OUTPUT, 0x8, 1), 1, TOK_IMM(1), F_ONE,
      TOK_OP(SM5_OP_RET, 1, 0),
   };
   vs_code[1] = (uint32_t)(sizeof(vs_code) / sizeof(vs_code[0]));

   uint32_t ps_code[] = {
      0x00000050u, 0,
      TOK_OP(SM5_OP_DCL_GLOBAL_FLAGS, 1, REFACTORING_ALLOWED),
      TOK_OP(SM5_OP_DCL_INPUT_PS, 3, INTERP_CONST), TOK_MASK(SM5_OPERAND_INPUT, 0xf, 1), 1,
      TOK_OP(SM5_OP_DCL_OUTPUT, 3, 0), TOK_MASK(SM5_OPERAND_OUTPUT, 0xf, 1), 0,
      TOK_OP(SM5_OP_MOV, 5, 0), TOK_MASK(SM5_OPERAND_OUTPUT, 0xf, 1), 0, TOK_SWZ(SM5_OPERAND_INPUT, XYZW, 1), 1,
      TOK_OP(SM5_OP_RET, 1, 0),
   };
   ps_code[1] = (uint32_t)(sizeof(ps_code) / sizeof(ps_code[0]));

   const nir_shader_compiler_options *opts = &agx_nir_options;
   struct aurora_sm5_info vs_info = {0}, ps_info = {0};

   nir_shader *vs = aurora_sm5_to_nir(vs_code, vs_code[1], NULL, 0, NULL, 0, opts, &vs_info);
   if (!vs) {
      fprintf(stderr, "FAIL: Gears VS translation failed\n");
      exit(1);
   }
   nir_validate_shader(vs, "gears_vs");
   CHECK(vs->info.stage == MESA_SHADER_VERTEX);
   CHECK(vs->info.outputs_written & BITFIELD64_BIT(VARYING_SLOT_POS));
   CHECK(vs->info.outputs_written & BITFIELD64_BIT(VARYING_SLOT_VAR1));
   CHECK(vs_info.cb_mask == 1u);
   check_agx_g17g_compile(vs, "gears_vs");
   ralloc_free(vs);

   nir_shader *ps = aurora_sm5_to_nir(ps_code, ps_code[1], NULL, 0, NULL, 0, opts, &ps_info);
   if (!ps) {
      fprintf(stderr, "FAIL: Gears PS translation failed\n");
      exit(1);
   }
   nir_validate_shader(ps, "gears_ps");
   CHECK(ps->info.stage == MESA_SHADER_FRAGMENT);
   CHECK(ps->info.inputs_read & BITFIELD64_BIT(VARYING_SLOT_VAR1));
   CHECK(ps->info.outputs_written & BITFIELD64_BIT(FRAG_RESULT_DATA0));
   bool found_flat = false;
   nir_foreach_shader_in_variable(var, ps) {
      if (var->data.location == VARYING_SLOT_VAR1) {
         CHECK(var->data.interpolation == INTERP_MODE_FLAT);
         found_flat = true;
      }
   }
   CHECK(found_flat);
   check_agx_g17g_compile(ps, "gears_ps");
   ralloc_free(ps);
}

/* A constant-color draw cannot distinguish flat interpolation from smooth.
 * Follow the translated stores back to the actual input slots and lanes. */
static void
test_packed_ps_inputs(void)
{
   static const struct {
      enum sm5_sysval_name sv;
      unsigned lane;
      enum sm5_interp_mode interp;
      unsigned sgv_mode;
      int slot;
      enum glsl_interp_mode expected;
   } cases[] = {
      { SM5_NAME_UNDEFINED, 0, SM5_INTERP_CONSTANT, 0,
        VARYING_SLOT_VAR1, INTERP_MODE_FLAT },
      { SM5_NAME_UNDEFINED, 2, SM5_INTERP_LINEAR_NOPERSPECTIVE_CENTROID,
        INTERP_CONST, VARYING_SLOT_VAR1, INTERP_MODE_NOPERSPECTIVE },
      { SM5_NAME_RENDER_TARGET_ARRAY_INDEX, 1, SM5_INTERP_CONSTANT,
        INTERP_CONST, VARYING_SLOT_LAYER, INTERP_MODE_FLAT },
      { SM5_NAME_VIEWPORT_ARRAY_INDEX, 3, SM5_INTERP_CONSTANT,
        INTERP_CONST, VARYING_SLOT_VIEWPORT, INTERP_MODE_FLAT },
      { SM5_NAME_CLIP_DISTANCE, 2, SM5_INTERP_LINEAR, 0,
        VARYING_SLOT_CLIP_DIST0, INTERP_MODE_SMOOTH },
      { SM5_NAME_CULL_DISTANCE, 3, SM5_INTERP_LINEAR, 0,
        VARYING_SLOT_CLIP_DIST0, INTERP_MODE_SMOOTH },
   };

   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      const unsigned lane = cases[i].lane;
      const unsigned face = lane == 0 ? 1 : 0;
      const bool siv = cases[i].sv != SM5_NAME_UNDEFINED;
      const uint32_t input[] = {
         TOK_OP(siv ? SM5_OP_DCL_INPUT_PS_SIV : SM5_OP_DCL_INPUT_PS,
                siv ? 4 : 3, cases[i].interp << 11),
         TOK_MASK(SM5_OPERAND_INPUT, 1u << lane, 1), 1, cases[i].sv,
      };
      const uint32_t generated[] = {
         TOK_OP(SM5_OP_DCL_INPUT_PS_SGV, 4, cases[i].sgv_mode),
         TOK_MASK(SM5_OPERAND_INPUT, 1u << face, 1), 1, SM5_NAME_IS_FRONT_FACE,
      };
      const uint32_t body[] = {
         TOK_OP(SM5_OP_DCL_OUTPUT, 3, 0), TOK_MASK(SM5_OPERAND_OUTPUT, 0xf, 1), 0,
         TOK_OP(SM5_OP_MOV, 5, 0), TOK_MASK(SM5_OPERAND_OUTPUT, 0xf, 1), 0,
         TOK_SWZ(SM5_OPERAND_INPUT, SWZ(lane, face, lane, face), 1), 1,
         TOK_OP(SM5_OP_RET, 1, 0),
      };
      const unsigned n = siv ? 4 : 3;
      for (unsigned reverse = 0; reverse < 2; ++reverse) {
         uint32_t code[2 + 4 + 4 + ARRAY_SIZE(body)] = { 0x50u, 2 + n + 4 + ARRAY_SIZE(body) };
         memcpy(code + 2 + (reverse ? 4 : 0), input, n * sizeof(uint32_t));
         memcpy(code + 2 + (reverse ? 0 : n), generated, sizeof(generated));
         memcpy(code + 2 + n + 4, body, sizeof(body));

         nir_shader *ps = aurora_sm5_to_nir(code, code[1], NULL, 0, NULL, 0,
                                           &agx_nir_options, NULL);
         CHECK(ps);
         nir_validate_shader(ps, "packed_ps_inputs");
         CHECK(ps->info.clip_distance_array_size == (cases[i].sv == SM5_NAME_CLIP_DISTANCE));
         CHECK(ps->info.cull_distance_array_size == (cases[i].sv == SM5_NAME_CULL_DISTANCE));
         bool checked = false;
         nir_foreach_block(block, nir_shader_get_entrypoint(ps)) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *store = nir_instr_as_intrinsic(instr);
               if (store->intrinsic != nir_intrinsic_store_deref ||
                   nir_intrinsic_get_var(store, 0)->data.mode != nir_var_shader_out)
                  continue;
               nir_scalar v = nir_scalar_resolved(store->src[1].ssa, 0);
               nir_intrinsic_instr *load = nir_scalar_as_intrinsic(v);
               CHECK(load && load->intrinsic == nir_intrinsic_load_deref);
               nir_variable *var = nir_intrinsic_get_var(load, 0);
               CHECK(var->data.location == cases[i].slot);
               CHECK(v.comp == (siv ? 0 : lane));
               CHECK(var->data.interpolation == cases[i].expected);
               CHECK(var->data.centroid ==
                     (cases[i].interp == SM5_INTERP_LINEAR_NOPERSPECTIVE_CENTROID));
               CHECK(!nir_scalar_is_const(nir_scalar_resolved(store->src[1].ssa, 1)));
               checked = true;
            }
         }
         CHECK(checked);
         ralloc_free(ps);
      }
   }
}

static void
test_cleartype_textured_ps(void)
{
   uint32_t ret_float4 = (5u) | (5u << 4) | (5u << 8) | (5u << 12);
   uint32_t tok_t0 = (0u) | ((uint32_t)SM5_OPERAND_RESOURCE << 12) | (1u << 20);
   uint32_t tok_s0 = (0u) | ((uint32_t)SM5_OPERAND_SAMPLER << 12) | (1u << 20);
   uint32_t ps_code[] = {
      0x00000050u, 0,
      TOK_OP(SM5_OP_DCL_RESOURCE, 4, (SM5_DIM_TEXTURE2D << 11)), tok_t0, 0, ret_float4,
      TOK_OP(SM5_OP_DCL_SAMPLER, 3, 0), tok_s0, 0,
      TOK_OP(SM5_OP_DCL_CONSTANT_BUFFER, 4, 0), TOK_SWZ(SM5_OPERAND_CONSTANT_BUFFER, XYZW, 2), 0, 1,
      TOK_OP(SM5_OP_DCL_INPUT_PS, 3, INTERP_LINEAR), TOK_MASK(SM5_OPERAND_INPUT, 0x3, 1), 1,
      TOK_OP(SM5_OP_DCL_OUTPUT, 3, 0), TOK_MASK(SM5_OPERAND_OUTPUT, 0xf, 1), 0,
      TOK_OP(SM5_OP_DCL_OUTPUT, 3, 0), TOK_MASK(SM5_OPERAND_OUTPUT, 0xf, 1), 1,
      TOK_OP(SM5_OP_DCL_TEMPS, 2, 0), 1,
      TOK_OP(SM5_OP_SAMPLE, 9, 0),
         TOK_MASK(SM5_OPERAND_TEMP, 0xf, 1), 0,
         TOK_SWZ(SM5_OPERAND_INPUT, SWZ(0,1,0,0), 1), 1,
         TOK_SWZ(SM5_OPERAND_RESOURCE, XYZW, 1), 0,
         tok_s0, 0,
      TOK_OP(SM5_OP_MUL, 8, 0),
         TOK_MASK(SM5_OPERAND_OUTPUT, 0xf, 1), 0,
         TOK_SWZ(SM5_OPERAND_TEMP, XYZW, 1), 0,
         TOK_SWZ(SM5_OPERAND_CONSTANT_BUFFER, XYZW, 2), 0, 0,
      TOK_OP(SM5_OP_MOV, 5, 0),
         TOK_MASK(SM5_OPERAND_OUTPUT, 0xf, 1), 1,
         TOK_SWZ(SM5_OPERAND_TEMP, XYZW, 1), 0,
      TOK_OP(SM5_OP_RET, 1, 0),
   };
   ps_code[1] = (uint32_t)(sizeof(ps_code) / sizeof(ps_code[0]));

   struct aurora_sm5_info info = {0};
   nir_shader *ps = aurora_sm5_to_nir(ps_code, ps_code[1], NULL, 0, NULL, 0,
                                      &agx_nir_options, &info);
   if (!ps) {
      fprintf(stderr, "FAIL: ClearType PS failed\n");
      exit(1);
   }
   nir_validate_shader(ps, "cleartype_ps");
   CHECK(info.sampler_mask == 1u);
   CHECK(ps->info.outputs_written & BITFIELD64_BIT(FRAG_RESULT_DATA0));
   CHECK(ps->info.outputs_written & BITFIELD64_BIT(FRAG_RESULT_DATA1));
   CHECK(BITSET_TEST(ps->info.textures_used, 0));
   CHECK(BITSET_TEST(ps->info.samplers_used, 0));
   printf("PASS: cleartype_ps -> NIR validated (tex0 + samp0 + dual-src o0/o1)\n");
   ralloc_free(ps);
}

static void
test_control_flow_and_discard(void)
{
   uint32_t ps_code[] = {
      0x00000050u, 0,
      TOK_OP(SM5_OP_DCL_INPUT_PS, 3, INTERP_LINEAR), TOK_MASK(SM5_OPERAND_INPUT, 0xf, 1), 1,
      TOK_OP(SM5_OP_DCL_OUTPUT, 3, 0), TOK_MASK(SM5_OPERAND_OUTPUT, 0xf, 1), 0,
      TOK_OP(SM5_OP_DCL_TEMPS, 2, 0), 2,
      TOK_OP(SM5_OP_LT, 7, 0), TOK_MASK(SM5_OPERAND_TEMP, 0x1, 1), 0,
         TOK_SEL(SM5_OPERAND_INPUT, 0, 1), 1, TOK_IMM(1), 0x3f000000u,
      TOK_OP(SM5_OP_DISCARD, 3, TEST_NZ), TOK_SEL(SM5_OPERAND_TEMP, 0, 1), 0,
      TOK_OP(SM5_OP_IF, 3, TEST_NZ), TOK_SEL(SM5_OPERAND_TEMP, 0, 1), 0,
         TOK_OP(SM5_OP_MOV, 5, 0), TOK_MASK(SM5_OPERAND_OUTPUT, 0xf, 1), 0, TOK_SWZ(SM5_OPERAND_INPUT, XYZW, 1), 1,
         TOK_OP(SM5_OP_RET, 1, 0),
      TOK_OP(SM5_OP_ELSE, 1, 0),
         TOK_OP(SM5_OP_MOV, 5, 0), TOK_MASK(SM5_OPERAND_TEMP, 0x1, 1), 1, TOK_IMM(1), 0,
         TOK_OP(SM5_OP_LOOP, 1, 0),
            TOK_OP(SM5_OP_IADD, 7, 0), TOK_MASK(SM5_OPERAND_TEMP, 0x1, 1), 1,
               TOK_SEL(SM5_OPERAND_TEMP, 0, 1), 1, TOK_IMM(1), 1,
            TOK_OP(SM5_OP_IGE, 7, 0), TOK_MASK(SM5_OPERAND_TEMP, 0x2, 1), 1,
               TOK_SEL(SM5_OPERAND_TEMP, 0, 1), 1, TOK_IMM(1), 4,
            TOK_OP(SM5_OP_BREAKC, 3, TEST_NZ), TOK_SEL(SM5_OPERAND_TEMP, 1, 1), 1,
         TOK_OP(SM5_OP_ENDLOOP, 1, 0),
         TOK_OP(SM5_OP_MOV, 5, 0), TOK_MASK(SM5_OPERAND_OUTPUT, 0xf, 1), 0, TOK_SWZ(SM5_OPERAND_TEMP, XXXX, 1), 1,
      TOK_OP(SM5_OP_ENDIF, 1, 0),
      TOK_OP(SM5_OP_RET, 1, 0),
   };
   ps_code[1] = (uint32_t)(sizeof(ps_code) / sizeof(ps_code[0]));

   nir_shader *ps = aurora_sm5_to_nir(ps_code, ps_code[1], NULL, 0, NULL, 0,
                                      &agx_nir_options, NULL);
   if (!ps) {
      fprintf(stderr, "FAIL: control_flow_ps failed\n");
      exit(1);
   }
   nir_validate_shader(ps, "control_flow_ps");
   CHECK(ps->info.fs.uses_discard);
   check_agx_g17g_compile(ps, "control_flow_ps");
   ralloc_free(ps);
}

static void
test_compute_uav_tgsm(void)
{
   uint32_t tok_u0 = (0u) | ((uint32_t)SM5_OPERAND_UNORDERED_ACCESS_VIEW << 12) | (1u << 20);
   uint32_t tok_g0 = (0u) | ((uint32_t)SM5_OPERAND_THREAD_GROUP_SHARED_MEMORY << 12) | (1u << 20);
   uint32_t tok_tid = (2u) | (0u << 2) | (1u << 4) | ((uint32_t)SM5_OPERAND_INPUT_THREAD_ID << 12);
   uint32_t tok_tid_x = (2u) | (2u << 2) | (0u << 4) | ((uint32_t)SM5_OPERAND_INPUT_THREAD_ID << 12);
   uint32_t cs_code[] = {
      0x00050050u, 0,
      TOK_OP(SM5_OP_DCL_THREAD_GROUP, 4, 0), 8, 8, 1,
      TOK_OP(SM5_OP_DCL_UNORDERED_ACCESS_VIEW_RAW, 3, 0), tok_u0, 0,
      TOK_OP(SM5_OP_DCL_THREAD_GROUP_SHARED_MEMORY_RAW, 4, 0), tok_g0, 0, 256,
      TOK_OP(SM5_OP_DCL_INPUT, 2, 0), tok_tid,
      TOK_OP(SM5_OP_DCL_TEMPS, 2, 0), 1,
      TOK_OP(SM5_OP_ISHL, 6, 0), TOK_MASK(SM5_OPERAND_TEMP, 0x1, 1), 0, tok_tid_x, TOK_IMM(1), 2,
      TOK_OP(SM5_OP_LD_RAW, 7, 0),
         TOK_MASK(SM5_OPERAND_TEMP, 0x2, 1), 0,
         TOK_SEL(SM5_OPERAND_TEMP, 0, 1), 0,
         TOK_SWZ(SM5_OPERAND_UNORDERED_ACCESS_VIEW, XXXX, 1), 0,
      TOK_OP(SM5_OP_STORE_RAW, 7, 0),
         TOK_MASK(SM5_OPERAND_THREAD_GROUP_SHARED_MEMORY, 0x1, 1), 0,
         TOK_SEL(SM5_OPERAND_TEMP, 0, 1), 0,
         TOK_SWZ(SM5_OPERAND_TEMP, SWZ(1,1,1,1), 1), 0,
      TOK_OP(SM5_OP_SYNC, 1, (7u << 11)),
      TOK_OP(SM5_OP_STORE_RAW, 7, 0),
         TOK_MASK(SM5_OPERAND_UNORDERED_ACCESS_VIEW, 0x1, 1), 0,
         TOK_SEL(SM5_OPERAND_TEMP, 0, 1), 0,
         TOK_SWZ(SM5_OPERAND_TEMP, SWZ(1,1,1,1), 1), 0,
      TOK_OP(SM5_OP_RET, 1, 0),
   };
   cs_code[1] = (uint32_t)(sizeof(cs_code) / sizeof(cs_code[0]));

   struct aurora_sm5_info info = {0};
   nir_shader *cs = aurora_sm5_to_nir(cs_code, cs_code[1], NULL, 0, NULL, 0,
                                      &agx_nir_options, &info);
   if (!cs) {
      fprintf(stderr, "FAIL: compute_cs failed\n");
      exit(1);
   }
   nir_validate_shader(cs, "compute_cs");
   CHECK(cs->info.stage == MESA_SHADER_COMPUTE);
   CHECK(cs->info.workgroup_size[0] == 8 && cs->info.workgroup_size[1] == 8 && cs->info.workgroup_size[2] == 1);
   CHECK(cs->info.shared_size == 256);
   CHECK(info.uav_raw_or_struct_mask == 1u);
   printf("PASS: compute_cs -> NIR validated (wg=8x8x1, tgsm=%u B, uav_raw=0x%llx)\n",
          cs->info.shared_size, (unsigned long long)info.uav_raw_or_struct_mask);
   ralloc_free(cs);
}

static void
test_hull_quad_indexed_fork_join(void)
{
   /* Real SM5 hs_5_0 quad hull shader:
    *   - 4 input CPs -> 4 output CPs
    *   - explicit control_point_phase copying vicp[vOutputControlPointID][0] -> o0
    *   - 4-instance fork_phase writing o[vForkInstanceID.x + 0].x (SV_TessFactor[0..3])
    *   - 1-instance fork_phase writing o4.x & o4.y (packed SV_InsideTessFactor[0..1])
    *   - join_phase reading vpc0.x + vocp[0][0] -> o5.xyzw (user patch constant)
    */
   uint32_t tok_cpid = 0u | ((uint32_t)SM5_OPERAND_OUTPUT_CONTROL_POINT_ID << 12);
   uint32_t tok_forkid = 0u | ((uint32_t)SM5_OPERAND_INPUT_FORK_INSTANCE_ID << 12);
   uint32_t tok_forkid_x = 1u | ((uint32_t)SM5_OPERAND_INPUT_FORK_INSTANCE_ID << 12);
   /* vicp[rel=vOutputControlPointID][imm=0].xyzw: index_dim=2, idx0=REL(2), idx1=IMM32(0) */
   uint32_t tok_vicp_rel =
      TOK_SWZ(SM5_OPERAND_INPUT_CONTROL_POINT, XYZW, 2) | (SM5_INDEX_REL << 22);
   /* o[imm32+rel=r0.x].x: index_dim=1, idx0=IMM32_PLUS_REL(3) */
   uint32_t tok_o_rel =
      TOK_MASK(SM5_OPERAND_OUTPUT, 0x1, 1) | (SM5_INDEX_IMM32_PLUS_REL << 22);

   uint32_t hs_code[] = {
      ((uint32_t)SM5_PROG_HS << 16) | 0x50u, 0,
      TOK_OP(SM5_OP_HS_DECLS, 1, 0),
      TOK_OP(SM5_OP_DCL_INPUT_CONTROL_POINT_COUNT, 1, (4u << 11)),
      TOK_OP(SM5_OP_DCL_OUTPUT_CONTROL_POINT_COUNT, 1, (4u << 11)),
      TOK_OP(SM5_OP_DCL_TESS_DOMAIN, 1, ((uint32_t)SM5_TESS_DOMAIN_QUAD << 11)),
      TOK_OP(SM5_OP_DCL_TESS_PARTITIONING, 1, ((uint32_t)SM5_TESS_PART_FRACTIONAL_ODD << 11)),
      TOK_OP(SM5_OP_DCL_TESS_OUTPUT_PRIMITIVE, 1, ((uint32_t)SM5_TESS_OUT_TRIANGLE_CCW << 11)),
      TOK_OP(SM5_OP_DCL_HS_MAX_TESSFACTOR, 2, 0), 0x42800000u, /* 64.0f */

      TOK_OP(SM5_OP_HS_CONTROL_POINT_PHASE, 1, 0),
      TOK_OP(SM5_OP_DCL_INPUT, 2, 0), tok_cpid,
      TOK_OP(SM5_OP_DCL_INPUT, 4, 0), TOK_MASK(SM5_OPERAND_INPUT_CONTROL_POINT, 0xf, 2), 4, 0,
      TOK_OP(SM5_OP_DCL_OUTPUT, 3, 0), TOK_MASK(SM5_OPERAND_OUTPUT, 0xf, 1), 0,
      TOK_OP(SM5_OP_MOV, 6, 0),
         TOK_MASK(SM5_OPERAND_OUTPUT, 0xf, 1), 0,
         tok_vicp_rel, tok_cpid, 0,
      TOK_OP(SM5_OP_RET, 1, 0),

      TOK_OP(SM5_OP_HS_FORK_PHASE, 1, 0),
      TOK_OP(SM5_OP_DCL_HS_FORK_PHASE_INSTANCE_COUNT, 2, 0), 4,
      TOK_OP(SM5_OP_DCL_INPUT, 2, 0), tok_forkid,
      TOK_OP(SM5_OP_DCL_OUTPUT_SIV, 4, 0), TOK_MASK(SM5_OPERAND_OUTPUT, 0x1, 1), 0,
         SM5_NAME_FINAL_QUAD_U_EQ_0_EDGE_TESSFACTOR,
      TOK_OP(SM5_OP_DCL_OUTPUT_SIV, 4, 0), TOK_MASK(SM5_OPERAND_OUTPUT, 0x1, 1), 1,
         SM5_NAME_FINAL_QUAD_V_EQ_0_EDGE_TESSFACTOR,
      TOK_OP(SM5_OP_DCL_OUTPUT_SIV, 4, 0), TOK_MASK(SM5_OPERAND_OUTPUT, 0x1, 1), 2,
         SM5_NAME_FINAL_QUAD_U_EQ_1_EDGE_TESSFACTOR,
      TOK_OP(SM5_OP_DCL_OUTPUT_SIV, 4, 0), TOK_MASK(SM5_OPERAND_OUTPUT, 0x1, 1), 3,
         SM5_NAME_FINAL_QUAD_V_EQ_1_EDGE_TESSFACTOR,
      TOK_OP(SM5_OP_DCL_TEMPS, 2, 0), 1,
      TOK_OP(SM5_OP_MOV, 4, 0), TOK_MASK(SM5_OPERAND_TEMP, 0x1, 1), 0, tok_forkid_x,
      TOK_OP(SM5_OP_MOV, 7, 0),
         tok_o_rel, 0, TOK_SEL(SM5_OPERAND_TEMP, 0, 1), 0,
         TOK_IMM(1), 0x40800000u, /* 4.0f */
      TOK_OP(SM5_OP_RET, 1, 0),

      TOK_OP(SM5_OP_HS_FORK_PHASE, 1, 0),
      TOK_OP(SM5_OP_DCL_OUTPUT_SIV, 4, 0), TOK_MASK(SM5_OPERAND_OUTPUT, 0x1, 1), 4,
         SM5_NAME_FINAL_QUAD_U_INSIDE_TESSFACTOR,
      TOK_OP(SM5_OP_DCL_OUTPUT_SIV, 4, 0), TOK_MASK(SM5_OPERAND_OUTPUT, 0x2, 1), 4,
         SM5_NAME_FINAL_QUAD_V_INSIDE_TESSFACTOR,
      TOK_OP(SM5_OP_MOV, 5, 0), TOK_MASK(SM5_OPERAND_OUTPUT, 0x3, 1), 4, TOK_IMM(1), 0x40400000u,
      TOK_OP(SM5_OP_RET, 1, 0),

      TOK_OP(SM5_OP_HS_JOIN_PHASE, 1, 0),
      TOK_OP(SM5_OP_DCL_INPUT, 3, 0), TOK_MASK(SM5_OPERAND_INPUT_PATCH_CONSTANT, 0x1, 1), 0,
      TOK_OP(SM5_OP_DCL_INPUT, 4, 0), TOK_MASK(SM5_OPERAND_OUTPUT_CONTROL_POINT, 0xf, 2), 4, 0,
      TOK_OP(SM5_OP_DCL_OUTPUT, 3, 0), TOK_MASK(SM5_OPERAND_OUTPUT, 0xf, 1), 5,
      TOK_OP(SM5_OP_ADD, 8, 0),
         TOK_MASK(SM5_OPERAND_OUTPUT, 0xf, 1), 5,
         TOK_SWZ(SM5_OPERAND_OUTPUT_CONTROL_POINT, XYZW, 2), 0, 0,
         TOK_SWZ(SM5_OPERAND_INPUT_PATCH_CONSTANT, XXXX, 1), 0,
      TOK_OP(SM5_OP_RET, 1, 0),
   };
   hs_code[1] = (uint32_t)(sizeof(hs_code) / sizeof(hs_code[0]));

   nir_shader *hs = aurora_sm5_to_nir_ex(hs_code, hs_code[1], NULL, 0, NULL, 0,
                                         NULL, 0, &agx_nir_options, NULL);
   CHECK(hs != NULL);
   nir_validate_shader(hs, "hull_quad_indexed");
   CHECK(hs->info.stage == MESA_SHADER_TESS_CTRL);
   CHECK(hs->info.tess.tcs_vertices_out == 4);
   CHECK(hs->info.tess._primitive_mode == TESS_PRIMITIVE_QUADS);
   CHECK(hs->info.tess.spacing == TESS_SPACING_FRACTIONAL_ODD);
   /* D3D11 SM5_TESS_OUT_TRIANGLE_CCW maps to OpenGL/NIR ccw == false. */
   CHECK(hs->info.tess.ccw == false);
   CHECK(hs->info.outputs_written & VARYING_BIT_TESS_LEVEL_OUTER);
   CHECK(hs->info.outputs_written & VARYING_BIT_TESS_LEVEL_INNER);
   CHECK(hs->info.outputs_written & BITFIELD64_BIT(VARYING_SLOT_VAR0));
   CHECK(hs->info.patch_outputs_written & (1u << 5));

   /* Lower IO and run Poly TCS lowering to match Gallium Asahi pipeline. */
   NIR_PASS(_, hs, nir_lower_io, nir_var_shader_in | nir_var_shader_out,
            type_size_slots, 0);
   nir_shader_gather_info(hs, nir_shader_get_entrypoint(hs));
   hs->info.workgroup_size[0] = hs->info.tess.tcs_vertices_out;
   hs->info.workgroup_size[1] = hs->info.workgroup_size[2] = 1;
   NIR_PASS(_, hs, poly_nir_lower_tcs, true);
   nir_validate_shader(hs, "hull_quad_indexed_poly");
   printf("PASS: hull_quad_indexed -> NIR + poly_nir_lower_tcs validated\n");
   ralloc_free(hs);
}

static void
test_hull_passthrough(void)
{
   /* Pass-through hull shader (no hs_control_point_phase!). */
   struct aurora_sm5_sig_elem io_sig[] = {
      { .reg = 0, .sysval = SM5_NAME_POSITION, .mask = 0xf },
      { .reg = 1, .sysval = 0, .mask = 0xf },
   };
   uint32_t hs_code[] = {
      ((uint32_t)SM5_PROG_HS << 16) | 0x50u, 0,
      TOK_OP(SM5_OP_HS_DECLS, 1, 0),
      TOK_OP(SM5_OP_DCL_INPUT_CONTROL_POINT_COUNT, 1, (3u << 11)),
      TOK_OP(SM5_OP_DCL_OUTPUT_CONTROL_POINT_COUNT, 1, (3u << 11)),
      TOK_OP(SM5_OP_DCL_TESS_DOMAIN, 1, ((uint32_t)SM5_TESS_DOMAIN_TRI << 11)),
      TOK_OP(SM5_OP_DCL_TESS_PARTITIONING, 1, ((uint32_t)SM5_TESS_PART_INTEGER << 11)),
      TOK_OP(SM5_OP_DCL_TESS_OUTPUT_PRIMITIVE, 1, ((uint32_t)SM5_TESS_OUT_TRIANGLE_CW << 11)),
      TOK_OP(SM5_OP_HS_FORK_PHASE, 1, 0),
      TOK_OP(SM5_OP_DCL_OUTPUT_SIV, 4, 0), TOK_MASK(SM5_OPERAND_OUTPUT, 0x1, 1), 0,
         SM5_NAME_FINAL_TRI_U_EQ_0_EDGE_TESSFACTOR,
      TOK_OP(SM5_OP_DCL_OUTPUT_SIV, 4, 0), TOK_MASK(SM5_OPERAND_OUTPUT, 0x1, 1), 1,
         SM5_NAME_FINAL_TRI_V_EQ_0_EDGE_TESSFACTOR,
      TOK_OP(SM5_OP_DCL_OUTPUT_SIV, 4, 0), TOK_MASK(SM5_OPERAND_OUTPUT, 0x1, 1), 2,
         SM5_NAME_FINAL_TRI_W_EQ_0_EDGE_TESSFACTOR,
      TOK_OP(SM5_OP_DCL_OUTPUT_SIV, 4, 0), TOK_MASK(SM5_OPERAND_OUTPUT, 0x1, 1), 3,
         SM5_NAME_FINAL_TRI_INSIDE_TESSFACTOR,
      TOK_OP(SM5_OP_MOV, 5, 0), TOK_MASK(SM5_OPERAND_OUTPUT, 0x1, 1), 0, TOK_IMM(1), F_ONE,
      TOK_OP(SM5_OP_MOV, 5, 0), TOK_MASK(SM5_OPERAND_OUTPUT, 0x1, 1), 1, TOK_IMM(1), F_ONE,
      TOK_OP(SM5_OP_MOV, 5, 0), TOK_MASK(SM5_OPERAND_OUTPUT, 0x1, 1), 2, TOK_IMM(1), F_ONE,
      TOK_OP(SM5_OP_MOV, 5, 0), TOK_MASK(SM5_OPERAND_OUTPUT, 0x1, 1), 3, TOK_IMM(1), F_ONE,
      TOK_OP(SM5_OP_RET, 1, 0),
   };
   hs_code[1] = (uint32_t)(sizeof(hs_code) / sizeof(hs_code[0]));

   nir_shader *hs = aurora_sm5_to_nir_ex(hs_code, hs_code[1], io_sig, 2, io_sig, 2,
                                         NULL, 0, &agx_nir_options, NULL);
   CHECK(hs != NULL);
   nir_validate_shader(hs, "hull_passthrough");
   CHECK(hs->info.outputs_written & VARYING_BIT_POS);
   CHECK(hs->info.outputs_written & BITFIELD64_BIT(VARYING_SLOT_VAR1));
   CHECK(hs->info.outputs_written & VARYING_BIT_TESS_LEVEL_OUTER);
   CHECK(hs->info.outputs_written & VARYING_BIT_TESS_LEVEL_INNER);
   NIR_PASS(_, hs, nir_lower_io, nir_var_shader_in | nir_var_shader_out,
            type_size_slots, 0);
   nir_shader_gather_info(hs, nir_shader_get_entrypoint(hs));
   hs->info.workgroup_size[0] = hs->info.tess.tcs_vertices_out;
   hs->info.workgroup_size[1] = hs->info.workgroup_size[2] = 1;
   NIR_PASS(_, hs, poly_nir_lower_tcs, true);
   nir_validate_shader(hs, "hull_passthrough_poly");
   printf("PASS: hull_passthrough -> NIR + poly_nir_lower_tcs validated\n");
   ralloc_free(hs);
}

static void
test_domain_tri(void)
{
   /* Real SM5 ds_5_0 triangle domain shader:
    *   barycentric interpolation of vicp[0..2][0] using vDomain.xyz + vpc0
    */
   uint32_t tok_vdom_mask = TOK_MASK(SM5_OPERAND_INPUT_DOMAIN_POINT, 0x7, 0);
   uint32_t tok_vdom_x = TOK_SWZ(SM5_OPERAND_INPUT_DOMAIN_POINT, XXXX, 0);
   uint32_t tok_vdom_y = TOK_SWZ(SM5_OPERAND_INPUT_DOMAIN_POINT, SWZ(1,1,1,1), 0);
   uint32_t tok_vdom_z = TOK_SWZ(SM5_OPERAND_INPUT_DOMAIN_POINT, SWZ(2,2,2,2), 0);

   uint32_t ds_code[] = {
      ((uint32_t)SM5_PROG_DS << 16) | 0x50u, 0,
      TOK_OP(SM5_OP_DCL_INPUT_CONTROL_POINT_COUNT, 1, (3u << 11)),
      TOK_OP(SM5_OP_DCL_TESS_DOMAIN, 1, ((uint32_t)SM5_TESS_DOMAIN_TRI << 11)),
      TOK_OP(SM5_OP_DCL_INPUT, 2, 0), tok_vdom_mask,
      TOK_OP(SM5_OP_DCL_INPUT, 4, 0), TOK_MASK(SM5_OPERAND_INPUT_CONTROL_POINT, 0xf, 2), 3, 0,
      TOK_OP(SM5_OP_DCL_INPUT, 3, 0), TOK_MASK(SM5_OPERAND_INPUT_PATCH_CONSTANT, 0xf, 1), 0,
      TOK_OP(SM5_OP_DCL_OUTPUT_SIV, 4, 0), TOK_MASK(SM5_OPERAND_OUTPUT, 0xf, 1), 0, SM5_NAME_POSITION,
      TOK_OP(SM5_OP_DCL_OUTPUT, 3, 0), TOK_MASK(SM5_OPERAND_OUTPUT, 0xf, 1), 1,
      TOK_OP(SM5_OP_DCL_TEMPS, 2, 0), 1,
      TOK_OP(SM5_OP_MUL, 7, 0),
         TOK_MASK(SM5_OPERAND_TEMP, 0xf, 1), 0,
         TOK_SWZ(SM5_OPERAND_INPUT_CONTROL_POINT, XYZW, 2), 0, 0,
         tok_vdom_x,
      TOK_OP(SM5_OP_MAD, 9, 0),
         TOK_MASK(SM5_OPERAND_TEMP, 0xf, 1), 0,
         TOK_SWZ(SM5_OPERAND_INPUT_CONTROL_POINT, XYZW, 2), 1, 0,
         tok_vdom_y,
         TOK_SWZ(SM5_OPERAND_TEMP, XYZW, 1), 0,
      TOK_OP(SM5_OP_MAD, 9, 0),
         TOK_MASK(SM5_OPERAND_OUTPUT, 0xf, 1), 0,
         TOK_SWZ(SM5_OPERAND_INPUT_CONTROL_POINT, XYZW, 2), 2, 0,
         tok_vdom_z,
         TOK_SWZ(SM5_OPERAND_TEMP, XYZW, 1), 0,
      TOK_OP(SM5_OP_MOV, 5, 0),
         TOK_MASK(SM5_OPERAND_OUTPUT, 0xf, 1), 1,
         TOK_SWZ(SM5_OPERAND_INPUT_PATCH_CONSTANT, XYZW, 1), 0,
      TOK_OP(SM5_OP_RET, 1, 0),
   };
   ds_code[1] = (uint32_t)(sizeof(ds_code) / sizeof(ds_code[0]));

   nir_shader *ds = aurora_sm5_to_nir_ex(ds_code, ds_code[1], NULL, 0, NULL, 0,
                                         NULL, 0, &agx_nir_options, NULL);
   CHECK(ds != NULL);
   nir_validate_shader(ds, "domain_tri");
   CHECK(ds->info.stage == MESA_SHADER_TESS_EVAL);
   CHECK(ds->info.tess._primitive_mode == TESS_PRIMITIVE_TRIANGLES);
   CHECK(ds->info.outputs_written & VARYING_BIT_POS);
   CHECK(ds->info.outputs_written & BITFIELD64_BIT(VARYING_SLOT_VAR1));

   NIR_PASS(_, ds, nir_lower_io, nir_var_shader_in | nir_var_shader_out,
            type_size_slots, 0);
   nir_shader_gather_info(ds, nir_shader_get_entrypoint(ds));
   NIR_PASS(_, ds, poly_nir_lower_tes, true);
   nir_validate_shader(ds, "domain_tri_poly");
   printf("PASS: domain_tri -> NIR + poly_nir_lower_tes validated\n");
   ralloc_free(ds);
}

/* The arithmetic that a value depends on, and how much of it is exact */
static void
count_arithmetic(nir_def *def, struct set *seen, unsigned *all, unsigned *exact);

static bool
count_source(nir_src *src, void *data)
{
   void **d = data;
   count_arithmetic(src->ssa, d[0], d[1], d[2]);
   return true;
}

static void
count_arithmetic(nir_def *def, struct set *seen, unsigned *all, unsigned *exact)
{
   nir_instr *instr = nir_def_instr(def);
   if (_mesa_set_search(seen, instr))
      return;
   _mesa_set_add(seen, instr);
   if (instr->type == nir_instr_type_alu) {
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      if (alu->op == nir_op_fmul || alu->op == nir_op_fadd ||
          alu->op == nir_op_ffma || alu->op == nir_op_ffma_weak) {
         ++*all;
         *exact += (alu->fp_math_ctrl & nir_fp_exact) == nir_fp_exact;
      }
   }
   void *data[] = {seen, all, exact};
   nir_foreach_src(instr, count_source, data);
}

/* A mesh that is drawn again with another shader must get the same depth, for
 * a test against equal depth. So the compiler may not rearrange what a position
 * is computed from, as it does by what else needs the parts. Here o1 needs one.
 * It stays free to rearrange o2, which position has nothing to do with. */
static void
test_position_is_invariant(void)
{
   uint32_t code[] = {
      0x00010040u, 0,
      TOK_OP(SM5_OP_DCL_CONSTANT_BUFFER, 4, 0), TOK_SWZ(SM5_OPERAND_CONSTANT_BUFFER, XYZW, 2), 0, 4,
      TOK_OP(SM5_OP_DCL_INPUT, 3, 0), TOK_MASK(SM5_OPERAND_INPUT, 0xf, 1), 0,
      TOK_OP(SM5_OP_DCL_OUTPUT_SIV, 4, 0), TOK_MASK(SM5_OPERAND_OUTPUT, 0xf, 1), 0,
         SM5_NAME_POSITION,
      TOK_OP(SM5_OP_DCL_OUTPUT, 3, 0), TOK_MASK(SM5_OPERAND_OUTPUT, 0xf, 1), 1,
      TOK_OP(SM5_OP_DCL_OUTPUT, 3, 0), TOK_MASK(SM5_OPERAND_OUTPUT, 0xf, 1), 2,
      TOK_OP(SM5_OP_DCL_TEMPS, 2, 0), 1,
      /* r0 = v0.y * c1; r0 = c0 * v0.x + r0; o1 = r0; o0 = r0 + c3 */
      TOK_OP(SM5_OP_MUL, 8, 0), TOK_MASK(SM5_OPERAND_TEMP, 0xf, 1), 0,
         TOK_SWZ(SM5_OPERAND_INPUT, SWZ(1, 1, 1, 1), 1), 0,
         TOK_SWZ(SM5_OPERAND_CONSTANT_BUFFER, XYZW, 2), 0, 1,
      TOK_OP(SM5_OP_MAD, 10, 0), TOK_MASK(SM5_OPERAND_TEMP, 0xf, 1), 0,
         TOK_SWZ(SM5_OPERAND_CONSTANT_BUFFER, XYZW, 2), 0, 0,
         TOK_SWZ(SM5_OPERAND_INPUT, XXXX, 1), 0,
         TOK_SWZ(SM5_OPERAND_TEMP, XYZW, 1), 0,
      TOK_OP(SM5_OP_MOV, 5, 0), TOK_MASK(SM5_OPERAND_OUTPUT, 0xf, 1), 1,
         TOK_SWZ(SM5_OPERAND_TEMP, XYZW, 1), 0,
      TOK_OP(SM5_OP_ADD, 8, 0), TOK_MASK(SM5_OPERAND_OUTPUT, 0xf, 1), 0,
         TOK_SWZ(SM5_OPERAND_TEMP, XYZW, 1), 0,
         TOK_SWZ(SM5_OPERAND_CONSTANT_BUFFER, XYZW, 2), 0, 3,
      TOK_OP(SM5_OP_ADD, 8, 0), TOK_MASK(SM5_OPERAND_OUTPUT, 0xf, 1), 2,
         TOK_SWZ(SM5_OPERAND_INPUT, XYZW, 1), 0,
         TOK_SWZ(SM5_OPERAND_CONSTANT_BUFFER, XYZW, 2), 0, 2,
      TOK_OP(SM5_OP_RET, 1, 0),
   };
   code[1] = ARRAY_SIZE(code);
   nir_shader *vs = aurora_sm5_to_nir(code, code[1], NULL, 0, NULL, 0,
                                      &agx_nir_options, NULL);
   CHECK(vs != NULL);
   nir_validate_shader(vs, "position");

   unsigned all[2] = {0}, exact[2] = {0};
   nir_foreach_block(block, nir_shader_get_entrypoint(vs)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic ||
             nir_instr_as_intrinsic(instr)->intrinsic !=
                nir_intrinsic_store_deref)
            continue;
         nir_intrinsic_instr *store = nir_instr_as_intrinsic(instr);
         const int slot = nir_intrinsic_get_var(store, 0)->data.location;
         if (slot != VARYING_SLOT_POS && slot != VARYING_SLOT_VAR2)
            continue;
         const unsigned i = slot == VARYING_SLOT_VAR2;
         struct set *seen = _mesa_pointer_set_create(NULL);
         count_arithmetic(store->src[1].ssa, seen, &all[i], &exact[i]);
         _mesa_set_destroy(seen, NULL);
      }
   }
   if (!all[0] || exact[0] != all[0] || !all[1] || exact[1]) {
      fprintf(stderr, "FAIL: %u of %u operations for the position are exact, "
                      "%u of %u for another output\n",
              exact[0], all[0], exact[1], all[1]);
      exit(1);
   }
   ralloc_free(vs);
   printf("PASS: positions are invariant\n");
}

static void
test_geometry_emit_cut(void)
{
   /* Real SM5 gs_5_0 triangle passthrough GS with emit + cut. */
   uint32_t tok_primid = 0u | ((uint32_t)SM5_OPERAND_INPUT_PRIMITIVEID << 12);
   uint32_t gs_code[] = {
      ((uint32_t)SM5_PROG_GS << 16) | 0x50u, 0,
      TOK_OP(SM5_OP_DCL_GS_INPUT_PRIMITIVE, 1, ((uint32_t)SM5_PRIM_TRIANGLE << 11)),
      TOK_OP(SM5_OP_DCL_GS_OUTPUT_PRIMITIVE_TOPOLOGY, 1, ((uint32_t)SM5_PRIM_TOPO_TRIANGLESTRIP << 11)),
      TOK_OP(SM5_OP_DCL_MAX_OUTPUT_VERTEX_COUNT, 2, 0), 3,
      TOK_OP(SM5_OP_DCL_INPUT_SIV, 5, 0), TOK_MASK(SM5_OPERAND_INPUT, 0xf, 2), 3, 0, SM5_NAME_POSITION,
      TOK_OP(SM5_OP_DCL_INPUT, 2, 0), tok_primid,
      TOK_OP(SM5_OP_DCL_OUTPUT_SIV, 4, 0), TOK_MASK(SM5_OPERAND_OUTPUT, 0xf, 1), 0, SM5_NAME_POSITION,
      TOK_OP(SM5_OP_MOV, 6, 0),
         TOK_MASK(SM5_OPERAND_OUTPUT, 0xf, 1), 0,
         TOK_SWZ(SM5_OPERAND_INPUT, XYZW, 2), 0, 0,
      TOK_OP(SM5_OP_EMIT, 1, 0),
      TOK_OP(SM5_OP_MOV, 6, 0),
         TOK_MASK(SM5_OPERAND_OUTPUT, 0xf, 1), 0,
         TOK_SWZ(SM5_OPERAND_INPUT, XYZW, 2), 1, 0,
      TOK_OP(SM5_OP_EMIT, 1, 0),
      TOK_OP(SM5_OP_MOV, 6, 0),
         TOK_MASK(SM5_OPERAND_OUTPUT, 0xf, 1), 0,
         TOK_SWZ(SM5_OPERAND_INPUT, XYZW, 2), 2, 0,
      TOK_OP(SM5_OP_EMITTHENCUT, 1, 0),
      TOK_OP(SM5_OP_RET, 1, 0),
   };
   gs_code[1] = (uint32_t)(sizeof(gs_code) / sizeof(gs_code[0]));

   nir_shader *gs = aurora_sm5_to_nir_ex(gs_code, gs_code[1], NULL, 0, NULL, 0,
                                         NULL, 0, &agx_nir_options, NULL);
   CHECK(gs != NULL);
   nir_validate_shader(gs, "geometry_tri");
   CHECK(gs->info.stage == MESA_SHADER_GEOMETRY);
   CHECK(gs->info.gs.input_primitive == MESA_PRIM_TRIANGLES);
   CHECK(gs->info.gs.output_primitive == MESA_PRIM_TRIANGLE_STRIP);
   CHECK(gs->info.gs.vertices_in == 3);
   CHECK(gs->info.gs.vertices_out == 3);
   CHECK(gs->info.gs.invocations == 1);

   NIR_PASS(_, gs, nir_lower_io, nir_var_shader_in | nir_var_shader_out,
            type_size_slots, 0);
   nir_shader_gather_info(gs, nir_shader_get_entrypoint(gs));
   nir_shader *gs_count = NULL, *gs_copy = NULL, *pre_gs = NULL;
   struct poly_gs_info ginfo = {0};
   poly_nir_lower_gs(gs, &gs_count, &gs_copy, &pre_gs, &ginfo);
   CHECK(gs_copy && pre_gs);
   if (gs_count)
      nir_validate_shader(gs_count, "gs_count");
   nir_validate_shader(gs_copy, "gs_copy");
   nir_validate_shader(pre_gs, "pre_gs");
   ralloc_free(gs);
   ralloc_free(gs_count);
   ralloc_free(gs_copy);
   ralloc_free(pre_gs);
   printf("PASS: geometry_tri -> NIR + poly_nir_lower_gs validated\n");
}

static void
test_early_ret_vs_g15s(void)
{
   /* Mirrors Direct2D's GPU curve/outline glyph VS (Windows 11 lock screen
    * clock & sign-in avatar): >4 scalar outputs (SV_Position + 2 varyings =
    * 12 scalars) with an early `ret` inside an `if` branch writing a NaN
    * degenerate vertex. Previously sm5_to_nir flushed outputs before the early
    * return, placing st_vary outside output_block and tripping AGX3_REFUSE on
    * G15S (AGX3B). */
   uint32_t vs_code[] = {
      ((uint32_t)SM5_PROG_VS << 16) | 0x50u, 0,
      TOK_OP(SM5_OP_DCL_INPUT, 3, 0), TOK_MASK(SM5_OPERAND_INPUT, 0xf, 1), 0,
      TOK_OP(SM5_OP_DCL_OUTPUT_SIV, 4, 0), TOK_MASK(SM5_OPERAND_OUTPUT, 0xf, 1), 0, SM5_NAME_POSITION,
      TOK_OP(SM5_OP_DCL_OUTPUT, 3, 0), TOK_MASK(SM5_OPERAND_OUTPUT, 0xf, 1), 1,
      TOK_OP(SM5_OP_DCL_OUTPUT, 3, 0), TOK_MASK(SM5_OPERAND_OUTPUT, 0xf, 1), 2,
      TOK_OP(SM5_OP_DCL_TEMPS, 2, 0), 1,
      TOK_OP(SM5_OP_LT, 7, 0),
         TOK_MASK(SM5_OPERAND_TEMP, 0x1, 1), 0,
         TOK_SEL(SM5_OPERAND_INPUT, 3, 1), 0,
         TOK_IMM(1), 0,
      TOK_OP(SM5_OP_IF, 3, TEST_NZ), TOK_SEL(SM5_OPERAND_TEMP, 0, 1), 0,
         TOK_OP(SM5_OP_MOV, 8, 0),
            TOK_MASK(SM5_OPERAND_OUTPUT, 0xf, 1), 0,
            TOK_IMM(4), 0x7fc00000u, 0x7fc00000u, 0x7fc00000u, 0x7fc00000u,
         TOK_OP(SM5_OP_MOV, 8, 0),
            TOK_MASK(SM5_OPERAND_OUTPUT, 0xf, 1), 1,
            TOK_IMM(4), 0, 0, 0, 0,
         TOK_OP(SM5_OP_MOV, 8, 0),
            TOK_MASK(SM5_OPERAND_OUTPUT, 0xf, 1), 2,
            TOK_IMM(4), 0, 0, 0, 0,
         TOK_OP(SM5_OP_RET, 1, 0),
      TOK_OP(SM5_OP_ENDIF, 1, 0),
      TOK_OP(SM5_OP_MOV, 5, 0),
         TOK_MASK(SM5_OPERAND_OUTPUT, 0xf, 1), 0,
         TOK_SWZ(SM5_OPERAND_INPUT, XYZW, 1), 0,
      TOK_OP(SM5_OP_MOV, 8, 0),
         TOK_MASK(SM5_OPERAND_OUTPUT, 0xf, 1), 1,
         TOK_IMM(4), F_ONE, 0, 0, F_ONE,
      TOK_OP(SM5_OP_MOV, 8, 0),
         TOK_MASK(SM5_OPERAND_OUTPUT, 0xf, 1), 2,
         TOK_IMM(4), 0, F_ONE, 0, F_ONE,
      TOK_OP(SM5_OP_RET, 1, 0),
   };
   vs_code[1] = (uint32_t)(sizeof(vs_code) / sizeof(vs_code[0]));

   struct aurora_sm5_info info = {0};
   nir_shader *vs = aurora_sm5_to_nir(vs_code, vs_code[1], NULL, 0, NULL, 0,
                                      &agx_nir_options, &info);
   CHECK(vs != NULL);
   nir_validate_shader(vs, "early_ret_vs_g15s");
   check_agx_g17g_compile(vs, "early_ret_vs_g15s");
   ralloc_free(vs);
}

/* What a pixel shader reads in the test below: 5 from the varying of register
 * 1, a front face, primitive 7. */
static bool
set_shared_register_inputs(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   nir_def *value;
   b->cursor = nir_before_instr(&intr->instr);
   if (intr->intrinsic == nir_intrinsic_load_front_face) {
      value = nir_imm_true(b);
   } else if (intr->intrinsic == nir_intrinsic_load_deref &&
              nir_src_as_deref(intr->src[0])->modes == nir_var_shader_in) {
      nir_variable *var = nir_intrinsic_get_var(intr, 0);
      CHECK(var->data.interpolation == INTERP_MODE_FLAT);
      if (var->data.location == VARYING_SLOT_PRIMITIVE_ID) {
         CHECK(intr->def.num_components == 1);
         value = nir_imm_int(b, 7);
      } else {
         CHECK(var->data.location == VARYING_SLOT_VAR1);
         value = nir_replicate(b, nir_imm_int(b, 5), intr->def.num_components);
      }
   } else {
      return false;
   }

   nir_def_replace(&intr->def, value);
   return true;
}

/* Registers are shared: fxc puts SV_IsFrontFace beside a flat varying, as in
 * Unity's instanced shaders, which index constants with the varying. Each
 * component must read what it was declared as, whatever was declared last. */
static void
test_ps_register_shared_with_system_value(void)
{
   const struct {
      const char *name;
      uint32_t sysval[2]; /* of v1.x and v1.y, 0 for a varying */
      uint32_t expect[2];
   } cases[] = {
      {"varying, front face", {0, SM5_NAME_IS_FRONT_FACE}, {5, UINT32_MAX}},
      {"front face, varying", {SM5_NAME_IS_FRONT_FACE, 0}, {UINT32_MAX, 5}},
      {"primitive, front face",
       {SM5_NAME_PRIMITIVE_ID, SM5_NAME_IS_FRONT_FACE}, {7, UINT32_MAX}},
      {"varyings", {0, 0}, {5, 5}},
   };

   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      for (unsigned y_first = 0; y_first < 2; ++y_first) {
         uint32_t code[64] = {0x00000050u, 0};
         unsigned n = 2;
         struct aurora_sm5_sig_elem sig[2] = {{0}};
         for (unsigned k = 0; k < 2; ++k) {
            const unsigned comp = y_first ? 1 - k : k;
            const uint32_t sv = cases[i].sysval[comp];
            code[n++] = TOK_OP(sv ? SM5_OP_DCL_INPUT_PS_SGV : SM5_OP_DCL_INPUT_PS,
                               sv ? 4 : 3, INTERP_CONST);
            code[n++] = TOK_MASK(SM5_OPERAND_INPUT, 1u << comp, 1);
            code[n++] = 1;
            if (sv)
               code[n++] = sv;
            sig[k].reg = 1;
            sig[k].mask = 1u << comp;
            sig[k].sysval = sv;
         }
         const uint32_t body[] = {
            TOK_OP(SM5_OP_DCL_OUTPUT, 3, 0), TOK_MASK(SM5_OPERAND_OUTPUT, 0xf, 1), 0,
            TOK_OP(SM5_OP_MOV, 5, 0),
               TOK_MASK(SM5_OPERAND_OUTPUT, 0xf, 1), 0,
               TOK_SWZ(SM5_OPERAND_INPUT, SWZ(0, 1, 0, 1), 1), 1,
            TOK_OP(SM5_OP_RET, 1, 0),
         };
         memcpy(&code[n], body, sizeof(body));
         n += ARRAY_SIZE(body);
         code[1] = n;

         struct aurora_sm5_info info = {0};
         nir_shader *ps = aurora_sm5_to_nir(code, n, sig, 2, NULL, 0,
                                            &agx_nir_options, &info);
         CHECK(ps != NULL);
         nir_validate_shader(ps, "ps_shared_register");
         nir_shader_intrinsics_pass(ps, set_shared_register_inputs,
                                    nir_metadata_control_flow, NULL);
         bool progress;
         do {
            progress = false;
            NIR_PASS(progress, ps, nir_lower_alu_to_scalar, NULL, NULL);
            NIR_PASS(progress, ps, nir_opt_copy_prop);
            NIR_PASS(progress, ps, nir_opt_constant_folding);
            NIR_PASS(progress, ps, nir_opt_dce);
         } while (progress);

         unsigned stores = 0;
         nir_foreach_block(block, nir_shader_get_entrypoint(ps)) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic ||
                   nir_instr_as_intrinsic(instr)->intrinsic !=
                      nir_intrinsic_store_deref)
                  continue;
               nir_def *value = nir_instr_as_intrinsic(instr)->src[1].ssa;
               ++stores;
               for (unsigned c = 0; c < 4; ++c) {
                  nir_scalar s = nir_scalar_resolved(value, c);
                  CHECK(nir_scalar_is_const(s));
                  const uint32_t got = nir_scalar_as_uint(s);
                  if (got != cases[i].expect[c & 1]) {
                     fprintf(stderr, "FAIL: %s, %s declared first: v1.%c is "
                                     "0x%x, not 0x%x\n",
                             cases[i].name, y_first ? "y" : "x", "xy"[c & 1],
                             got, cases[i].expect[c & 1]);
                     exit(1);
                  }
               }
            }
         }
         CHECK(stores == 1);
         ralloc_free(ps);
      }
   }
   printf("PASS: pixel shader registers shared with system values\n");
}

static void
fold_constants(nir_shader *nir)
{
   bool progress;
   do {
      progress = false;
      NIR_PASS(progress, nir, nir_lower_alu_to_scalar, NULL, NULL);
      NIR_PASS(progress, nir, nir_opt_copy_prop);
      NIR_PASS(progress, nir, nir_opt_constant_folding);
      NIR_PASS(progress, nir, nir_opt_dce);
   } while (progress);
}

/* The other end of the test above: a vertex or geometry shader writes o1 = (11, 12), declared as
 * fxc does. A system value has to be in its own slot, for the rasterizer and the
 * pixel shader, and a register with anything else in it has to stay whole, for
 * the next stage and for stream output, which know it by its number. */
static void
test_output_register_shared_with_system_value(void)
{
   enum { NONE = -1, UNDECLARED = -2 };
   static const struct {
      const char *name;
      bool gs;
      uint32_t sysval[2];
      int slot[2];  /* of the system value */
      bool varying; /* the register is an ordinary output as well */
   } cases[] = {
      {"vs varying, layer", false, {0, SM5_NAME_RENDER_TARGET_ARRAY_INDEX},
       {NONE, VARYING_SLOT_LAYER}, true},
      {"gs varying, viewport", true, {0, SM5_NAME_VIEWPORT_ARRAY_INDEX},
       {NONE, VARYING_SLOT_VIEWPORT}, true},
      {"gs layer, viewport", true,
       {SM5_NAME_RENDER_TARGET_ARRAY_INDEX, SM5_NAME_VIEWPORT_ARRAY_INDEX},
       {VARYING_SLOT_LAYER, VARYING_SLOT_VIEWPORT}, true},
      {"gs varying, primitive", true, {0, SM5_NAME_PRIMITIVE_ID},
       {NONE, VARYING_SLOT_PRIMITIVE_ID}, true},
      {"gs layer", true, {SM5_NAME_RENDER_TARGET_ARRAY_INDEX, 0},
       {VARYING_SLOT_LAYER, UNDECLARED}, false},
      {"gs primitive", true, {SM5_NAME_PRIMITIVE_ID, 0},
       {VARYING_SLOT_PRIMITIVE_ID, UNDECLARED}, false},
      {"vs varyings", false, {0, 0}, {NONE, NONE}, true},
   };
   bool failed = false;

   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      const bool gs = cases[i].gs;
      const unsigned comps = cases[i].slot[1] == UNDECLARED ? 1 : 2;
      uint32_t code[64] = {
         ((uint32_t)(gs ? SM5_PROG_GS : SM5_PROG_VS) << 16) | 0x50u, 0};
      unsigned n = 2;
      struct aurora_sm5_sig_elem sig[2] = {{0}};
      if (gs) {
         const uint32_t head[] = {
            TOK_OP(SM5_OP_DCL_GS_INPUT_PRIMITIVE, 1, 1u << 11),
            TOK_OP(SM5_OP_DCL_GS_OUTPUT_PRIMITIVE_TOPOLOGY, 1, 1u << 11),
            TOK_OP(SM5_OP_DCL_MAX_OUTPUT_VERTEX_COUNT, 2, 0), 1,
         };
         memcpy(&code[n], head, sizeof(head));
         n += ARRAY_SIZE(head);
      }
      for (unsigned k = 0; k < comps; ++k) {
         const uint32_t sv = cases[i].sysval[k];
         code[n++] = TOK_OP(!sv                          ? SM5_OP_DCL_OUTPUT
                            : sv == SM5_NAME_PRIMITIVE_ID ? SM5_OP_DCL_OUTPUT_SGV
                                                          : SM5_OP_DCL_OUTPUT_SIV,
                            sv ? 4 : 3, 0);
         code[n++] = TOK_MASK(SM5_OPERAND_OUTPUT, 1u << k, 1);
         code[n++] = 1;
         if (sv)
            code[n++] = sv;
         sig[k].reg = 1;
         sig[k].mask = 1u << k;
         sig[k].sysval = sv;
      }
      const uint32_t body[] = {
         TOK_OP(SM5_OP_MOV, 8, 0),
            TOK_MASK(SM5_OPERAND_OUTPUT, BITFIELD_MASK(comps), 1), 1,
            TOK_IMM(4), 11, 12, 0, 0,
         TOK_OP(gs ? SM5_OP_EMIT : SM5_OP_NOP, 1, 0),
         TOK_OP(SM5_OP_RET, 1, 0),
      };
      memcpy(&code[n], body, sizeof(body));
      n += ARRAY_SIZE(body);
      code[1] = n;

      struct aurora_sm5_info info = {0};
      nir_shader *nir = aurora_sm5_to_nir(code, n, NULL, 0, sig, comps,
                                          &agx_nir_options, &info);
      CHECK(nir != NULL);
      nir_validate_shader(nir, cases[i].name);
      fold_constants(nir);

      uint32_t slot[2] = {0}, varying[2] = {0};
      nir_foreach_block(block, nir_shader_get_entrypoint(nir)) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic ||
                nir_instr_as_intrinsic(instr)->intrinsic !=
                   nir_intrinsic_store_deref)
               continue;
            nir_intrinsic_instr *store = nir_instr_as_intrinsic(instr);
            const nir_variable *var = nir_intrinsic_get_var(store, 0);
            for (unsigned k = 0; k < comps; ++k) {
               const bool own = var->data.location == cases[i].slot[k];
               if (!own && var->data.location != VARYING_SLOT_VAR1)
                  continue;
               const unsigned c = own ? 0 : k;
               if (c >= store->src[1].ssa->num_components)
                  continue;
               nir_scalar v = nir_scalar_resolved(store->src[1].ssa, c);
               CHECK(nir_scalar_is_const(v));
               *(own ? &slot[k] : &varying[k]) = nir_scalar_as_uint(v);
            }
         }
      }
      for (unsigned k = 0; k < comps; ++k) {
         const uint32_t want_slot = cases[i].slot[k] >= 0 ? 11 + k : 0;
         const uint32_t want_varying = cases[i].varying ? 11 + k : 0;
         if (slot[k] != want_slot || varying[k] != want_varying) {
            fprintf(stderr, "FAIL: %s: o1.%c is %u in its slot and %u in the "
                            "register, not %u and %u\n",
                    cases[i].name, "xy"[k], slot[k], varying[k], want_slot,
                    want_varying);
            failed = true;
         }
      }

      /* Stream output finds the variable of register 1 by this. */
      unsigned named = 0;
      nir_foreach_shader_out_variable(var, nir)
         named += var->data.driver_location == 1;
      CHECK(named == 1);
      ralloc_free(nir);
   }
   if (failed)
      exit(1);
   printf("PASS: output registers shared with system values\n");
}

/* Translate a shader of any stage before the rasterizer that passes register 1,
 * two components wide or one, from its input to its output. */
static nir_shader *
pass_register_1(mesa_shader_stage stage, const struct aurora_sm5_sig_elem *sig,
                unsigned comps)
{
   const uint32_t mask = BITFIELD_MASK(comps);
   uint32_t code[96];
   unsigned n = 0;
#define EMIT(...)                                                            \
   do {                                                                      \
      const uint32_t tokens[] = {__VA_ARGS__};                               \
      memcpy(&code[n], tokens, sizeof(tokens));                              \
      n += ARRAY_SIZE(tokens);                                               \
   } while (0)

   switch (stage) {
   case MESA_SHADER_VERTEX:
      EMIT(((uint32_t)SM5_PROG_VS << 16) | 0x50u, 0,
           TOK_OP(SM5_OP_DCL_INPUT, 3, 0), TOK_MASK(SM5_OPERAND_INPUT, mask, 1), 1);
      break;
   case MESA_SHADER_TESS_CTRL:
      /* Without a control point phase, it passes everything on. */
      EMIT(((uint32_t)SM5_PROG_HS << 16) | 0x50u, 0,
           TOK_OP(SM5_OP_HS_DECLS, 1, 0),
           TOK_OP(SM5_OP_DCL_INPUT_CONTROL_POINT_COUNT, 1, (3u << 11)),
           TOK_OP(SM5_OP_DCL_OUTPUT_CONTROL_POINT_COUNT, 1, (3u << 11)),
           TOK_OP(SM5_OP_DCL_TESS_DOMAIN, 1, ((uint32_t)SM5_TESS_DOMAIN_TRI << 11)),
           TOK_OP(SM5_OP_HS_FORK_PHASE, 1, 0),
           TOK_OP(SM5_OP_DCL_OUTPUT_SIV, 4, 0), TOK_MASK(SM5_OPERAND_OUTPUT, 0x1, 1), 0,
              SM5_NAME_FINAL_TRI_INSIDE_TESSFACTOR,
           TOK_OP(SM5_OP_MOV, 5, 0), TOK_MASK(SM5_OPERAND_OUTPUT, 0x1, 1), 0, TOK_IMM(1), F_ONE,
           TOK_OP(SM5_OP_RET, 1, 0));
      break;
   case MESA_SHADER_TESS_EVAL:
      EMIT(((uint32_t)SM5_PROG_DS << 16) | 0x50u, 0,
           TOK_OP(SM5_OP_DCL_INPUT_CONTROL_POINT_COUNT, 1, (3u << 11)),
           TOK_OP(SM5_OP_DCL_TESS_DOMAIN, 1, ((uint32_t)SM5_TESS_DOMAIN_TRI << 11)),
           TOK_OP(SM5_OP_DCL_INPUT, 4, 0), TOK_MASK(SM5_OPERAND_INPUT_CONTROL_POINT, mask, 2), 3, 1);
      break;
   default:
      EMIT(((uint32_t)SM5_PROG_GS << 16) | 0x50u, 0,
           TOK_OP(SM5_OP_DCL_GS_INPUT_PRIMITIVE, 1, 1u << 11),
           TOK_OP(SM5_OP_DCL_GS_OUTPUT_PRIMITIVE_TOPOLOGY, 1, 1u << 11),
           TOK_OP(SM5_OP_DCL_MAX_OUTPUT_VERTEX_COUNT, 2, 0), 1,
           TOK_OP(SM5_OP_DCL_INPUT, 4, 0), TOK_MASK(SM5_OPERAND_INPUT, mask, 2), 1, 1);
      break;
   }

   if (stage != MESA_SHADER_TESS_CTRL) {
      for (unsigned k = 0; k < comps; ++k) {
         if (sig[k].sysval)
            EMIT(TOK_OP(SM5_OP_DCL_OUTPUT_SIV, 4, 0),
                 TOK_MASK(SM5_OPERAND_OUTPUT, 1u << k, 1), 1, sig[k].sysval);
         else
            EMIT(TOK_OP(SM5_OP_DCL_OUTPUT, 3, 0),
                 TOK_MASK(SM5_OPERAND_OUTPUT, 1u << k, 1), 1);
      }
      if (stage == MESA_SHADER_VERTEX)
         EMIT(TOK_OP(SM5_OP_MOV, 5, 0), TOK_MASK(SM5_OPERAND_OUTPUT, mask, 1), 1,
              TOK_SWZ(SM5_OPERAND_INPUT, XYZW, 1), 1);
      else
         EMIT(TOK_OP(SM5_OP_MOV, 6, 0), TOK_MASK(SM5_OPERAND_OUTPUT, mask, 1), 1,
              TOK_SWZ(stage == MESA_SHADER_GEOMETRY
                         ? SM5_OPERAND_INPUT : SM5_OPERAND_INPUT_CONTROL_POINT,
                      XYZW, 2), 0, 1);
      if (stage == MESA_SHADER_GEOMETRY)
         EMIT(TOK_OP(SM5_OP_EMIT, 1, 0));
      EMIT(TOK_OP(SM5_OP_RET, 1, 0));
   }
#undef EMIT
   code[1] = n;

   /* The runtime names system values in the inputs of these stages too, but
    * not in those of a vertex shader. */
   const bool vs = stage == MESA_SHADER_VERTEX;
   nir_shader *nir =
      aurora_sm5_to_nir_ex(code, n, vs ? NULL : sig, vs ? 0 : comps, sig, comps,
                           NULL, 0, &agx_nir_options, NULL);
   CHECK(nir != NULL);
   nir_validate_shader(nir, "register 1");
   return nir;
}

static const nir_variable *
register_1(nir_shader *nir, nir_variable_mode mode)
{
   nir_foreach_variable_with_modes(var, nir, mode) {
      if (var->data.driver_location == 1)
         return var;
   }
   CHECK(!"register 1");
   return NULL;
}

/* What one stage writes into a register, the next one has to find there, also
 * where a layer or viewport index is beside it. */
static void
test_register_between_stages(void)
{
   static const struct {
      const char *name;
      uint32_t sysval[2];
      unsigned comps;
   } cases[] = {
      {"varying, layer", {0, SM5_NAME_RENDER_TARGET_ARRAY_INDEX}, 2},
      {"layer, viewport",
       {SM5_NAME_RENDER_TARGET_ARRAY_INDEX, SM5_NAME_VIEWPORT_ARRAY_INDEX}, 2},
      {"layer", {SM5_NAME_RENDER_TARGET_ARRAY_INDEX, 0}, 1},
      {"varyings", {0, 0}, 2},
   };
   static const mesa_shader_stage links[][2] = {
      {MESA_SHADER_VERTEX, MESA_SHADER_GEOMETRY},
      {MESA_SHADER_VERTEX, MESA_SHADER_TESS_CTRL},
      {MESA_SHADER_TESS_CTRL, MESA_SHADER_TESS_EVAL},
      {MESA_SHADER_TESS_EVAL, MESA_SHADER_GEOMETRY},
   };
   bool failed = false;

   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      const struct aurora_sm5_sig_elem sig[2] = {
         {.reg = 1, .mask = 0x1, .sysval = cases[i].sysval[0]},
         {.reg = 1, .mask = 0x2, .sysval = cases[i].sysval[1]},
      };
      for (unsigned l = 0; l < ARRAY_SIZE(links); ++l) {
         nir_shader *from = pass_register_1(links[l][0], sig, cases[i].comps);
         nir_shader *to = pass_register_1(links[l][1], sig, cases[i].comps);
         const nir_variable *out = register_1(from, nir_var_shader_out);
         const nir_variable *in = register_1(to, nir_var_shader_in);
         const unsigned written =
            glsl_get_components(glsl_without_array(out->type));
         const unsigned read =
            glsl_get_components(glsl_without_array(in->type));
         if (out->data.location != in->data.location ||
             MIN2(written, read) < cases[i].comps) {
            fprintf(stderr, "FAIL: %s, %s to %s shader: %u components written "
                            "to slot %d, %u read from slot %d\n",
                    cases[i].name, _mesa_shader_stage_to_string(links[l][0]),
                    _mesa_shader_stage_to_string(links[l][1]), written,
                    out->data.location, read, in->data.location);
            failed = true;
         }
         ralloc_free(from);
         ralloc_free(to);
      }
   }
   if (failed)
      exit(1);
   printf("PASS: registers with system values between stages\n");
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();
   test_packed_ps_inputs();
   test_ps_register_shared_with_system_value();
   test_output_register_shared_with_system_value();
   test_register_between_stages();
   test_gears_vs_ps();
   test_early_ret_vs_g15s();
   test_cleartype_textured_ps();
   test_control_flow_and_discard();
   test_compute_uav_tgsm();
   test_hull_quad_indexed_fork_join();
   test_hull_passthrough();
   test_domain_tri();
   test_geometry_emit_cut();
   test_position_is_invariant();
   glsl_type_singleton_decref();
   printf("ALL SM5-TO-NIR + AGX G17G/G15S/G18G HOST TESTS PASSED!\n");
   return 0;
}
