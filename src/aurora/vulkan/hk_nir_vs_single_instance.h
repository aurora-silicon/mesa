/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <stdbool.h>

#include "nir.h"

/* Whether a hardware vertex shader is worth compiling again for draws of one
 * instance: it reads memory at an address that depends on the instance and on
 * nothing that differs between the vertices of an instance, and gl_Position
 * comes out bit for bit the same with that address known.
 *
 * keeps_position_order: the compiler evaluates position in source order
 * (agx_nir_preserve_position_order()), so only contraction can tell the two
 * programs apart. */
bool hk_nir_vs_wants_single_instance(nir_shader *vs, bool keeps_position_order);

/* Replace the zero-based instance ID with the only one a single-instance draw
 * has. Returns progress. */
bool hk_nir_vs_fold_single_instance(nir_shader *vs);
