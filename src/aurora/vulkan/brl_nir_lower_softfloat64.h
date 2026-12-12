/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <stdbool.h>

struct brl_device;
struct nir_shader;

bool brl_nir_uses_float64(const struct nir_shader *nir);
bool brl_nir_lower_fp64_subgroups(struct nir_shader *nir);
struct nir_shader *brl_create_softfloat64_shader(void);
bool brl_nir_lower_softfloat64_with_lib(struct nir_shader *nir,
                                       const struct nir_shader *softfp64);
bool brl_nir_lower_softfloat64(struct brl_device *dev, struct nir_shader *nir);
