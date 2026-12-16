/* SPDX-License-Identifier: MIT
 *
 * Link-time placement of Apple's colour tile accesses (ISR2 record TARGETS).
 *
 * Apple's fragment programs reach colour attachment i with LLDCOL and LSTCOL
 * at i's byte offset in Apple's own sample layout: attachments in index
 * order, each at the next offset aligned to its lane width, masked ones
 * included, nil ones taking no space. Borealis lays a render pass out with
 * agx_tilebuffer (descending alignment, cleared targets first on G16G/G17P,
 * spills), and that layout depends on the pass's load operations. The worker
 * therefore leaves Apple's offsets in the code and records them in TARGETS,
 * and the fast linker moves every access to the layout of the pass it links
 * the fragment for (isim_link_tiles in hk_isim_render.h).
 *
 * Why not lay the pass out as Apple does instead: the pass's layout is fixed
 * at vkCmdBeginRendering, before any pipeline is bound, and its clear, load,
 * store, resolve and spill programs, G17P's byte-grounded MRT EOT and every
 * other draw of the pass are built for agx_tilebuffer's layout. Rewriting a
 * few instruction fields per linked variant touches none of them.
 *
 * Only the instruction tables are used here, so a host build can test it.
 */
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "aurora/compiler/agx3_compose/agx3_decode.h"
#include "aurora/isa/disasm.h"
#include "util/bitscan.h"
#include "hk_isim.h"

/* LLDCOL/LSTCOL fields shared by agx3b and agx3c: byte offset in the
 * sample, log2 bytes per lane, lane mask. */
#define ISIM_TILE_OFFSET 57
#define ISIM_TILE_WIDTH 10
#define ISIM_TILE_LANES 26

/* Apple's slot of each attachment (size 0: none) and the pass's offset for
 * it (-1: the pass cannot hold it, so no access may reach it). */
struct isim_tile_map {
   uint8_t count;
   uint8_t from[ISIM_MAX_RTS], size[ISIM_MAX_RTS];
   int16_t to[ISIM_MAX_RTS];
};

/* Rewrite every LLDCOL/LSTCOL of code[0, size), a fragment main with its
 * helpers, in place. Returns the number of tile accesses; -1 when an
 * instruction does not decode or an access reaches no attachment's slot;
 * -2 - rt when an access reaches attachment rt but the pass cannot hold it
 * or the access runs past its slot. */
static inline int
isim_relocate_tiles(bool agx3c, uint8_t *code, size_t size,
                    const struct isim_tile_map *map)
{
   const agx3_table *table = agx3c ? &agx3c_table : &agx3b_table;
   int accesses = 0;
   for (size_t pc = 0; pc < size;) {
      const char *display = NULL;
      const signed n = agx3c ? agx3c_instr_length(code + pc, size - pc, &display)
                             : agx3b_instr_length(code + pc, size - pc, &display);
      if (n <= 0 || !display)
         return -1;
      const bool load = !strncmp(display, "lldcol", 6);
      if (load || !strncmp(display, "lstcol", 6)) {
         const enum agx3_mnemonic mn = load ? AGX3_MN_lldcol : AGX3_MN_lstcol;
         uint64_t fields[AGX3_MAX_FIELDS], check[AGX3_MAX_FIELDS];
         const int32_t form = agx3_decode(table, code + pc, n, mn, fields);
         if (form < 0 || table->forms[form].size != n)
            return -1;
         unsigned rt = 0;
         while (rt < map->count &&
                !(map->size[rt] && map->from[rt] == fields[ISIM_TILE_OFFSET]))
            rt++;
         const uint64_t lanes = fields[ISIM_TILE_LANES], width = fields[ISIM_TILE_WIDTH];
         if (rt == map->count)
            return -1;
         if (map->to[rt] < 0 || width > 2 || !lanes || lanes > 15 ||
             (util_last_bit(lanes) << width) > map->size[rt])
            return -2 - (int)rt;
         if (map->to[rt] != map->from[rt]) {
            uint8_t out[64];
            fields[ISIM_TILE_OFFSET] = map->to[rt];
            if (n > (signed)sizeof(out) || !agx3_compose(table, form, fields, out) ||
                agx3_decode(table, out, n, mn, check) != form ||
                memcmp(fields, check, sizeof(fields)))
               return -1;
            memcpy(code + pc, out, n);
         }
         accesses++;
      }
      pc += n;
   }
   return accesses;
}
