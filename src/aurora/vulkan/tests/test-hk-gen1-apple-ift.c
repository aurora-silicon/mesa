/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include "hk_gen1_apple_ift.h"
#include "aurora/compiler/agx3_compose/agx3_decode.h"
#include "aurora/isa/disasm.h"

#undef NDEBUG
#include <assert.h>

static uint8_t code[AGX3_RT_GEN1_RUNTIME_IMAGE_BYTES];
static uint64_t rows[AGX3_RT_GEN1_RUNTIME_MAP_ROWS][3];
static uint8_t tables[2 * AGX3_RT_GEN1_IFT_BYTES];

/* Walk the actual program selected by the Apple IFT. The instance and
 * primitive variants must agree on the queue but use different ray packets. */
static void
check_triangle(unsigned block, unsigned slot, bool primitive, bool compact)
{
   uint64_t va;
   const uint64_t *map = rows[slot * 3 + 2];
   memcpy(&va, tables + AGX3_RT_GEN1_IFT_BYTES + block * 128 + 2 * 16, sizeof(va));
   assert(va == map[2] + AGX3_RT_GEN1_ENTRY_MAX_SIZE);
   const uint8_t *base = code + map[0];
   const unsigned body = 2 * AGX3_RT_GEN1_ENTRY_MAX_SIZE;
   const unsigned source = compact ? AGX3B_RT_GEN1_COMPACT_TRIANGLE_SLOT :
                                     AGX3_RT_GEN1_TRIANGLE_SLOT;
   uint8_t entry[AGX3_RT_GEN1_ENTRY_MAX_SIZE];
   size_t size;
   assert(agx3_rt_gen1_runtime_entry_at(source, map[2] + body, entry, &size));
   assert(!memcmp(base + AGX3_RT_GEN1_ENTRY_MAX_SIZE, entry, size));

   unsigned loads = 0, stores = 0, queue = 0, instance = 0, origin = 0, token = 0;
   for (size_t pc = body + 64; ; ) {
      assert(pc < map[1]);
      const int n = agx3b_instr_length(base + pc, map[1] - pc, NULL);
      assert(n > 0);
      uint64_t f[AGX3_MAX_FIELDS];
      int form = agx3_decode(&agx3b_table, base + pc, n, AGX3_MN_NONE, f);
      assert(form >= 0);
      enum agx3_mnemonic op = agx3b_table.forms[form].mnemonic;
      if (op == AGX3_MN_end)
         break;
      if (op == AGX3_MN_ldscs || op == AGX3_MN_stscs) {
         if (f[31] == 62 && f[70] == 3) {
            assert(f[15] == (primitive ? 3 : 16387));
            loads += op == AGX3_MN_ldscs;
            stores += op == AGX3_MN_stscs;
         }
         queue += f[71] == 1920 || f[71] == 2048 || f[71] == 2056;
         instance += f[71] >= 2560 && f[71] < 9472;
      } else if (op == AGX3_MN_iadd && f[2] == 48 && f[16] == 40 && f[38] == 3) {
         assert(f[32] == (primitive ? 19 : 35));
         assert(f[54] == (primitive ? 0 : 4));
         origin++;
      } else if (op == AGX3_MN_bit_or && f[2] == 2 && f[24] == 1 && f[37] == 3) {
         assert(f[31] == (primitive ? 4 : 32));
         token++;
      }
      pc += n;
   }
   assert(origin == 1 && token == 1);
   assert(loads == (compact ? 1 : 2) && stores == 2);
   assert(instance == (primitive ? 0 : 8));
   assert(queue == (compact ? 0 : 6));
}

int
main(void)
{
   uint8_t native[AGX3_RT_GEN1_IFT_BYTES];
   assert(agx3_rt_gen1_runtime_code_map(rows));
   agx3_rt_gen1_runtime_ift(tables);
   memcpy(native, tables, sizeof(native));
   assert(hk_gen1_apple_ift(code, rows, tables));
   assert(!memcmp(native, tables, sizeof(native)));
   check_triangle(1, 5, true, true);
   check_triangle(2, 21, false, true);
   check_triangle(6, 85, true, false);
   check_triangle(7, 101, false, false);
   return 0;
}
