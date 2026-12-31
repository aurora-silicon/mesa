/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * Direct3D 10/11 SM4.0 / SM4.1 / SM5.0 DDI tokenized shader -> Mesa NIR.
 */
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef AURORA_D3D11_HOST_TEST_SHIM
#include "compiler/shader_enums.h"
typedef struct nir_shader nir_shader;
typedef struct nir_shader_compiler_options nir_shader_compiler_options;
#else
#include "compiler/nir/nir.h"
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Dynamic per-shader Gallium SSBO mapping (total 32 = PIPE_MAX_SHADER_BUFFERS):
 * Any combination of up to 32 raw/structured UAVs (u0..u63), hidden UAV
 * counters (u0..u63), and raw/structured SRVs (t0..t127) used by a shader is
 * packed compactly into Gallium SSBO slots 0 .. info.ssbo_count-1.
 * Typed UAVs u0..u63 bind directly to Gallium shader image slots 0..63.
 */
#define AURORA_MAX_SSBOS             32u
#define AURORA_MAX_SRV_SLOTS         128u
#define AURORA_MAX_UAV_SLOTS         64u
#define AURORA_MAX_CB_SLOTS          14u
#define AURORA_IFACE_CB_SLOT         14u
#define AURORA_MAX_IFACE_SLOTS       256u

enum aurora_sm5_ssbo_kind {
   AURORA_SSBO_KIND_UAV = 0,
   AURORA_SSBO_KIND_UAV_COUNTER = 1,
   AURORA_SSBO_KIND_SRV = 2,
};

struct aurora_sm5_ssbo_binding {
   uint8_t kind; /* enum aurora_sm5_ssbo_kind */
   uint8_t slot; /* D3D u0..u63 or t0..t127 */
};

struct aurora_sm5_sig_elem {
   uint32_t reg;
   uint32_t sysval; /* D3D10_SB_NAME / enum sm5_sysval_name */
   uint8_t mask;
};

struct aurora_sm5_info {
   mesa_shader_stage stage;
   uint32_t srv_raw_or_struct_mask; /* bit t = 1 if t# (0..31) is raw/structured SRV */
   uint32_t srv_stride[AURORA_MAX_SRV_SLOTS];
   uint8_t srv_dim[AURORA_MAX_SRV_SLOTS]; /* enum sm5_resource_dim (0 = undeclared) */
   uint64_t uav_raw_or_struct_mask; /* bit u = 1 if u# is raw/structured UAV */
   uint64_t uav_typed_mask;         /* bit u = 1 if u# is typed UAV */
   uint64_t uav_counter_mask;       /* bit u = 1 if u# uses alloc/consume counter */
   uint32_t uav_stride[AURORA_MAX_UAV_SLOTS];
   uint8_t ssbo_count;
   struct aurora_sm5_ssbo_binding ssbo_map[AURORA_MAX_SSBOS];
   uint32_t cb_mask;
   uint32_t sampler_mask;
   uint32_t workgroup_size[3];
   uint8_t tess_out_prim; /* 0=none, 1=points, 2=lines, 3=triangles */
   bool uses_rov;
   bool uses_interfaces;
   char err[256];
};

/*
 * Translate a D3D10/11 DDI shader token stream (starting at VerTok, LenTok, ...)
 * directly into a validated Mesa NIR shader ready for Gallium Asahi.
 *
 * `options` must be `pscreen->nir_options[stage]` (or `&agx_nir_options` in host
 * compiler tests). `info_out` is optional and receives resource binding metadata.
 * Returns NULL on malformed bytecode or unsupported shader stage/instruction.
 */
nir_shader *aurora_sm5_to_nir_ex(const uint32_t *code, size_t max_dwords,
                                 const struct aurora_sm5_sig_elem *in_sig,
                                 unsigned num_in_sig,
                                 const struct aurora_sm5_sig_elem *out_sig,
                                 unsigned num_out_sig,
                                 const struct aurora_sm5_sig_elem *patch_sig,
                                 unsigned num_patch_sig,
                                 const nir_shader_compiler_options *options,
                                 struct aurora_sm5_info *info_out);

static inline nir_shader *
aurora_sm5_to_nir(const uint32_t *code, size_t max_dwords,
                  const struct aurora_sm5_sig_elem *in_sig,
                  unsigned num_in_sig,
                  const struct aurora_sm5_sig_elem *out_sig,
                  unsigned num_out_sig,
                  const nir_shader_compiler_options *options,
                  struct aurora_sm5_info *info_out)
{
   return aurora_sm5_to_nir_ex(code, max_dwords, in_sig, num_in_sig,
                               out_sig, num_out_sig, NULL, 0,
                               options, info_out);
}

#ifdef __cplusplus
}
#endif
