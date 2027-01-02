/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <stdbool.h>
#include <stddef.h>

struct pipe_screen;

#ifdef __cplusplus
extern "C" {
#endif

/* Compile and link a GLSL ES vertex/fragment pair with `vec4_count` active
 * vec4 varyings against `screen`'s advertised varying and stage output caps.
 * When `es3` is true, compiles `#version 300 es`; when false, compiles
 * `#version 100` and asserts `gl_MaxVaryingVectors == expected_cap`.
 */
bool agx_test_glsl_link_vec4_varyings(struct pipe_screen *screen,
                                      unsigned vec4_count, bool es3,
                                      unsigned expected_cap, char *info_log,
                                      size_t info_log_size);

#ifdef __cplusplus
}
#endif
