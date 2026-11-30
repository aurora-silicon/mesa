/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * EXPERIMENT (lane RT-HVTRACE): G15G scheduling-stall padding for the
 * hand-assembled GEN1 ray-tracing programs. See agx_chip_stall_mode().
 */
#pragma once

#include <stddef.h>
#include <stdint.h>
#include "asahi/lib/agx_chip.h"
#include "agx3_rt_gen1_native_op.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Mode the generators pad with; the driver sets it before generating. */
void agx3_rt_gen1_set_stall_mode(enum agx_stall_mode mode);
enum agx_stall_mode agx3_rt_gen1_get_stall_mode(void);

/* Scoreboard wait mask (bit i = slot i + 1) of an AGX3B instruction given as
 * a field vector. Forms whose wait fields are not known report 0. */
uint16_t agx3_rt_gen1_fields_wait(enum agx3_mnemonic name, unsigned ep,
                                  const struct agx3_field_kv *fields,
                                  unsigned nfields);

/* Writes the pad that goes in front of an instruction waiting on `mask`
 * (nop(mask) + 3 nops) into out[8] under the current mode; returns its size,
 * 0 or 8. */
unsigned agx3_rt_gen1_stall_pad(uint16_t mask, uint8_t out[8]);

#ifdef __cplusplus
}
#endif
