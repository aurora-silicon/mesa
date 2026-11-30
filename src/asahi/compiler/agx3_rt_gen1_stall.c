/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include "agx3_rt_gen1_stall.h"

static enum agx_stall_mode stall_mode;

void
agx3_rt_gen1_set_stall_mode(enum agx_stall_mode mode)
{
   stall_mode = mode;
}

enum agx_stall_mode
agx3_rt_gen1_get_stall_mode(void)
{
   return stall_mode;
}

/* First wait field (slot 1) of each AGX3B form, as witnessed in Apple's G15G
 * stall pads (the pad's nop carries the same mask) or named by the core
 * encoders (agx3_iadd_core.h, agx3_isel_core.h, agx3_mem_core.c,
 * agx3_scs_core.c, agx3_alu_table.h). The cnd* forms have five slots. */
static int
wait_base(enum agx3_mnemonic name, unsigned ep, unsigned *nslots)
{
   *nslots = 6;
   switch (name) {
   case AGX3_MN_iadd:
   case AGX3_MN_isub:
      return ep == 0 ? 45 : -1;
   case AGX3_MN_imadd:
      return ep == 0 ? 60 : -1;
   case AGX3_MN_lddev:
   case AGX3_MN_stdev:
   case AGX3_MN_ldscs:
   case AGX3_MN_stscs:
   case AGX3_MN_srl:
   case AGX3_MN_sll:
   case AGX3_MN_sllu:
      return ep == 0 ? 60 : -1;
   case AGX3_MN_bit_and:
   case AGX3_MN_bit_or:
   case AGX3_MN_bit_xor:
      return ep == 1 ? 44 : -1;
   case AGX3_MN_bit_andc:
      return ep == 0 ? 44 : -1;
   case AGX3_MN_clr:
      return ep == 0 ? 16 : -1;
   case AGX3_MN_copy:
      return ep <= 1 ? 30 : -1;
   case AGX3_MN_ldimm:
      return ep == 1 ? 17 : -1;
   case AGX3_MN_icmp:
      return ep <= 1 ? 34 : -1;
   case AGX3_MN_f32add:
      return ep == 1 ? 52 : -1;
   case AGX3_MN_f32mul:
      return ep == 1 ? 80 : -1;
   case AGX3_MN_f32fma:
      return ep == 3 ? 97 : -1;
   case AGX3_MN_fsel:
      return 102;
   case AGX3_MN_isel:
      return 98;
   case AGX3_MN_cndst:
   case AGX3_MN_cndlt:
      *nslots = 5;
      return ep == 0 ? 4 : -1;
   default:
      return -1;
   }
}

uint16_t
agx3_rt_gen1_fields_wait(enum agx3_mnemonic name, unsigned ep,
                         const struct agx3_field_kv *fields, unsigned nfields)
{
   unsigned nslots;
   const int base = wait_base(name, ep, &nslots);
   if (base < 0)
      return 0;
   uint16_t mask = 0;
   for (unsigned i = 0; i < nfields; ++i) {
      const int f = fields[i].field;
      if (f >= base && f < base + (int)nslots && fields[i].value == 1)
         mask |= 1u << (f - base);
   }
   return mask;
}

unsigned
agx3_rt_gen1_stall_pad(uint16_t mask, uint8_t out[8])
{
   if (stall_mode == AGX_STALLS_OFF || (stall_mode == AGX_STALLS_RULE && !mask))
      return 0;
   const uint8_t pad[8] = {0x06, (uint8_t)((mask & 0x3f) << 2), 0x06, 0,
                           0x06, 0, 0x06, 0};
   for (unsigned i = 0; i < 8; ++i)
      out[i] = pad[i];
   return 8;
}
