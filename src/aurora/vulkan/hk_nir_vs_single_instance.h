/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <stdbool.h>

#include "nir.h"

/* Whether a hardware vertex shader is worth compiling a second form for draws
 * of one instance: it reads memory at an address that depends on the instance
 * ID and on nothing that differs between vertices of an instance, and
 * gl_Position comes out bit for bit identical when instance ID is known to be
 * zero.
 *
 * keeps_position_order: the compiler evaluates gl_Position in source order
 * (agx_nir_preserve_position_order()), so only FMA contraction across the
 * preamble boundary can distinguish the two programs. */
bool hk_nir_vs_wants_single_instance(nir_shader *vs, bool keeps_position_order);

/* Replace zero-based load_instance_id with 0 and fold the resulting uniform
 * expressions. Returns progress. */
bool hk_nir_vs_fold_single_instance(nir_shader *vs);
