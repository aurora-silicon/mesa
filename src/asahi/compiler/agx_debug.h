/*
 * Copyright 2021 Alyssa Rosenzweig
 * Copyright 2020 Collabora Ltd.
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <stdbool.h>

#include "util/macros.h"

#ifdef __cplusplus
extern "C" {
#endif

/* clang-format off */
enum agx_compiler_dbg {
   /* bit 0 unused */
   AGX_DBG_SHADERS     = BITFIELD_BIT(1),
   AGX_DBG_SHADERDB    = BITFIELD_BIT(2),
   AGX_DBG_VERBOSE     = BITFIELD_BIT(3),
   AGX_DBG_INTERNAL    = BITFIELD_BIT(4),
   AGX_DBG_NOVALIDATE  = BITFIELD_BIT(5),
   AGX_DBG_NOOPT       = BITFIELD_BIT(6),
   AGX_DBG_WAIT        = BITFIELD_BIT(7),
   AGX_DBG_NOPREAMBLE  = BITFIELD_BIT(8),
   AGX_DBG_DEMAND      = BITFIELD_BIT(9),
   AGX_DBG_NOSCHED     = BITFIELD_BIT(10),
   AGX_DBG_SPILL       = BITFIELD_BIT(11),
   AGX_DBG_NOPROMOTE   = BITFIELD_BIT(12),
   AGX_DBG_LATECOV     = BITFIELD_BIT(13),
   AGX_DBG_REFUSE      = BITFIELD_BIT(14),
   AGX_DBG_BINARIES    = BITFIELD_BIT(15),
   /* Probes of the 16x16 GEMM operand transpose bits. gemm16ta and gemm16tb
    * set transpose_a or transpose_b on every 16x16 GEMM without changing how
    * its operands are loaded; cmatbt keeps 16x16 16-bit B operands of
    * cooperative matrices in the transposed register layout and sets
    * transpose_b on the GEMMs that take them. */
   AGX_DBG_GEMM16_TA   = BITFIELD_BIT(16),
   AGX_DBG_GEMM16_TB   = BITFIELD_BIT(17),
   AGX_DBG_CMAT_BT     = BITFIELD_BIT(18),
   /* Probe: relabel K alike in the 16x16 16-bit A and B operands of
    * cooperative matrices where nothing but the products can tell K order,
    * so each lane's four K are consecutive in memory. */
   AGX_DBG_CMAT_K      = BITFIELD_BIT(19),
};
/* clang-format on */

uint64_t agx_get_compiler_debug(void);

/* Why the last agx_compile_shader_nir() on this thread returned false
 * ("" when it succeeded), for the driver's "cannot encode" error. */
const char *agx_last_compile_refusal(void);

/* Fragment-structure code generation choices that remain selectable. */
enum agx_fs_structure_flag {
   /* Compile the colour epilog into the fragment shader at link time, as
    * Apple's compiler blends inline. Honeykrisp keeps the main shader's NIR
    * and backend key; at fast-link it appends the draw's epilog, turns every
    * export / load_exported pair into SSA values and compiles one fragment
    * program. It falls back to the split main + epilog whenever the
    * monolithic compile would change any uniform, rodata, varying or
    * preamble layout the draw path takes from the API shader, or fails to
    * compile. */
   AGX_FS_STRUCTURE_INLINE_BLEND = BITFIELD_BIT(4),
};

uint32_t agx_get_fs_structure_flags(void);

#ifdef __cplusplus
} /* extern C */
#endif
