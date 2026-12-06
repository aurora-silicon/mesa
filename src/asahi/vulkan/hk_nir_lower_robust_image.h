/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <stdbool.h>

struct nir_shader;
struct nir_intrinsic_instr;

bool hk_nir_lower_robust_image_access(struct nir_shader *nir,
                                      bool lower_loads_and_stores);

/* An OpAtomicLoad or OpAtomicStore of a 64-bit image texel. It reaches the
 * texel's memory under the 64-bit atomic lock, so it is bounds-checked and
 * addressed through the PBE like an image atomic (hk_lower_image_64bit()). */
bool hk_image_access_is_atomic64(const struct nir_intrinsic_instr *intr);
