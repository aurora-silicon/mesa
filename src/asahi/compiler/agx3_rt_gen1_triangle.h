#pragma once
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#define AGX3_RT_GEN1_TRIANGLE_SLOT 101u
bool agx3_rt_gen1_triangle_body_generate(uint8_t *out, size_t capacity, size_t *length);
/* EXPERIMENT (RT-HVTRACE): debug counter VA for HK_RT_TRI_MARK, 0 = off. */
void agx3_rt_gen1_triangle_set_mark(uint64_t va);
/* EXPERIMENT (RT-HVTRACE, HK_RT_TRI_MARK=2): register snapshot on top of the
 * counters. Byte offsets in the mark BO: dumps of h0..h99 (200 bytes, 32-bit
 * words h0:h1, h2:h3, ...) and 32-byte stscs records (+0 value, up to 16 bytes,
 * +16 index register, +20 base register). */
#define AGX3_RT_GEN1_TRI_SNAP_ENTRY 0x100u
#define AGX3_RT_GEN1_TRI_SNAP_OP12 0x200u
#define AGX3_RT_GEN1_TRI_SNAP_OP167 0x300u
#define AGX3_RT_GEN1_TRI_SNAP_EXIT 0x400u
#define AGX3_RT_GEN1_TRI_SNAP_STORE0 0x800u
#define AGX3_RT_GEN1_TRI_SNAP_STORES 27u
void agx3_rt_gen1_triangle_set_snapshot(bool on);
/* Native op index, SCS byte immediate and value register of stscs record k. */
bool agx3_rt_gen1_triangle_snapshot_store(unsigned k, unsigned *op, unsigned *imm, unsigned *data);
/* EXPERIMENT (RT-HVTRACE, HK_RT_TRI_MARK=3 SCS sweep / 4 SR sweep): mode 3
 * or 4 with a mark VA, else off. Byte offsets in the mark BO. */
#define AGX3_RT_GEN1_TRI_SWEEP_SCS_A 0x1000u
#define AGX3_RT_GEN1_TRI_SWEEP_SCS_A_BYTES 0x600u
#define AGX3_RT_GEN1_TRI_SWEEP_SCS_B 0x1800u
#define AGX3_RT_GEN1_TRI_SWEEP_SCS_B_BYTES 0x200u
#define AGX3_RT_GEN1_TRI_SWEEP_SR 0x2000u
#define AGX3_RT_GEN1_TRI_SWEEP_SRS 128u
/* HK_RT_TRI_MARK=5: candidate pointer registers (h4..h15) and 256 bytes of
 * memory from pointer - 0x80, as seen by the program. */
#define AGX3_RT_GEN1_TRI_PTR_REGS 0x2800u
#define AGX3_RT_GEN1_TRI_PTR_MEM 0x2900u
void agx3_rt_gen1_triangle_set_sweep(unsigned mode);
/* EXPERIMENT (RT-HVTRACE): bytes added to every use of the candidate
 * pointer (HK_RT_G15_LEAFPTR), 0 = off. */
void agx3_rt_gen1_triangle_set_leafptr(unsigned bytes);
void agx3_rt_gen1_triangle_constants(const uint8_t **data, size_t *length);
