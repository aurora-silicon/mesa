/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Verify that every Gen1 acceleration-structure precompiled kernel (including
 * rebase and instance-record restore used by compaction/clone/serialization)
 * is compiled for both G17P and G16G with valid launch metadata and zero
 * scratch spills. Opacity micromaps are qualified only on G17P among
 * the native AGX3 targets.
 */
#include "asahi/compiler/agx_compile.h"
#include "asahi/libagx/micromap.h"
#include "libagx.h"
#include "libagx_shaders.h"
#include "util/macros.h"

#undef NDEBUG
#include <assert.h>
#include <stdio.h>

static void
check_kernel(const uint32_t *bin, const char *name, uint32_t wg_x)
{
   const struct agx_precompiled_kernel_info *info = (const void *)bin;
   assert(info && name);
   assert(info->main_size && info->nr_gprs);
   assert(info->main_offset <= info->binary_size);
   assert(info->main_size <= info->binary_size - info->main_offset);
   assert(info->agx3_staging_known);
   assert(info->nr_preamble_gprs == 0 && info->preamble_size == 0);
   assert(info->workgroup_size[0] == wg_x);
   assert(info->workgroup_size[1] == 1 && info->workgroup_size[2] == 1);
   assert(info->printf_uniform == 0);
   assert(info->scratch_size == 0);
}

static void
check_micromap_layout(void)
{
   /* Level 0 needs a whole byte even for a single bit. At level 15 each
    * triangle has 2^30 micro-triangles with either one or two bits each.
    */
   assert(LIBAGX_MICROMAP_MAX_LEVEL == 15);
   assert(libagx_micromap_data_bytes(1, 0) == 1);
   assert(libagx_micromap_data_bytes(2, 0) == 1);
   assert(libagx_micromap_data_bytes(1, 15) == (UINT64_C(1) << 27));
   assert(libagx_micromap_data_bytes(2, 15) == (UINT64_C(1) << 28));

   /* The last 16-byte copy can be partial. Count only live indices and
    * widen both products before summing them.
    */
   assert(libagx_omm_table_bytes(0, 0) == 16);
   assert(libagx_omm_table_bytes(2, 3) == 60);
   assert(libagx_omm_table_bytes(1u << 28, 1u << 30) ==
          (UINT64_C(1) << 33) + 16);

   /* Compaction places the table immediately after the aligned image.
    * Cloning preserves the source offset including any intervening gap.
    */
   const uint64_t base = UINT64_C(1) << 32;
   assert(libagx_omm_table_offset(base + 200, base + 512, 1) == base + 208);
   assert(libagx_omm_table_offset(base + 208, base + 512, 1) == base + 208);
   assert(libagx_omm_table_offset(base + 200, base + 512, 0) == base + 512);
}

int
main(void)
{
   static const struct kernel {
      enum libagx_program prog;
      const char *name;
      uint32_t wg_x;
   } kernels[] = {
      {LIBAGX_GEN1_AS_PROPERTY, "libagx_gen1_as_property", 1},
      {LIBAGX_GEN1_AS_COPY, "libagx_gen1_as_copy", 32},
      {LIBAGX_GEN1_AS_REBASE, "libagx_gen1_as_rebase", 32},
      {LIBAGX_GEN1_AS_RESTORE_RECORDS, "libagx_gen1_as_restore_records", 32},
      {LIBAGX_GEN1_AS_SERIALIZE, "libagx_gen1_as_serialize", 32},
      {LIBAGX_GEN1_AS_DESERIALIZE, "libagx_gen1_as_deserialize", 32},
      {LIBAGX_GEN1_AS_DESERIALIZE_REFERENCES, "libagx_gen1_as_deserialize_references", 32},
      {LIBAGX_GEN1_AS_EMPTY, "libagx_gen1_as_empty", 1},
   };
   static const struct kernel omm[] = {
      {LIBAGX_MICROMAP_CLEAR, "libagx_micromap_clear", 32},
      {LIBAGX_MICROMAP_ASSIGN, "libagx_micromap_assign", 32},
      {LIBAGX_MICROMAP_COPY_DATA, "libagx_micromap_copy_data", 32},
      {LIBAGX_MICROMAP_COPY, "libagx_micromap_copy", 32},
      {LIBAGX_MICROMAP_PROPERTY, "libagx_micromap_property", 1},
      {LIBAGX_OMM_TABLE_INIT, "libagx_omm_table_init", 1},
      {LIBAGX_OMM_DIRECTORY_WRITE, "libagx_omm_directory_write", 1},
      {LIBAGX_OMM_TABLE_RESOLVE, "libagx_omm_table_resolve", 32},
      {LIBAGX_OMM_TABLE_COPY, "libagx_omm_table_copy", 32},
      {LIBAGX_OMM_SIZE_ADJUST, "libagx_omm_size_adjust", 1},
      {LIBAGX_OMM_TLAS_SCAN, "libagx_omm_tlas_scan", 32},
   };

   for (unsigned i = 0; i < ARRAY_SIZE(kernels); ++i) {
      check_kernel(libagx_g17p[kernels[i].prog], kernels[i].name, kernels[i].wg_x);
      check_kernel(libagx_g16g[kernels[i].prog], kernels[i].name, kernels[i].wg_x);
   }

   for (unsigned i = 0; i < ARRAY_SIZE(omm); ++i) {
      check_kernel(libagx_g17p[omm[i].prog], omm[i].name, omm[i].wg_x);
      assert(!libagx_g16g[omm[i].prog] && !libagx_g17g[omm[i].prog]);
   }
   check_micromap_layout();

   printf("hk_gen1_as_precomp: ok (%zu kernels x G17P/G16G, %zu G17P OMM)\n",
          ARRAY_SIZE(kernels), ARRAY_SIZE(omm));
   return 0;
}
