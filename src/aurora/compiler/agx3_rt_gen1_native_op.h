#pragma once
#include "agx3_binder.h"
struct agx3_rt_gen1_native_op {enum agx3_mnemonic name;unsigned ep,offset,size,target,nfields;struct agx3_field_kv fields[48];};

/* The hardware layouts share a driver-region base and the hit words. The
 * compiler chooses byte displacements *within* a warp. Full Vulkan callbacks
 * use control/queue at 1792/1920 and the instance fields from 8320. Compact
 * removes exactly those 6528 bytes. Apple's GEN1 compute layout has one
 * extra dword per lane before both groups (1920/2048, or mask at 1920
 * without the queue). Only re-encode the indexed SCS displacement, never
 * the fixed header, hit fields, registers or other immediates. */
static inline bool
agx3_gen1_compose_callback(const struct agx3_rt_gen1_native_op *op,
                           bool compact, bool apple, uint8_t *bytes, uint8_t *len)
{
   struct agx3_field_kv offset = {0};
   if (op->name == AGX3_MN_ldscs || op->name == AGX3_MN_stscs) {
      for (unsigned k = 0; k < op->nfields; ++k) {
         const struct agx3_field_kv f = op->fields[k];
         if (f.field != 71)
            continue;

         const bool queue = f.value == 1792 || f.value == 1920 || f.value == 1928;
         const bool instance = f.value >= 8320 && f.value <= 9156;
         if (compact && queue)
            return false; /* The compact generator must omit this block. */
         if (instance || queue) {
            offset = f;
            if (compact)
               offset.value -= 6528;
            if (apple)
               offset.value += 128;
         }
      }
   }

   return agx3_bind_compose(AGX_ISA_ENCODING_AGX3B, op->name, op->ep, op->fields,
                            op->nfields, &offset, offset.field != 0, bytes, len);
}
