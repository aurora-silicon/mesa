/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <stdbool.h>

struct nir_shader;

/* Give varyings that the fragment shader never needs together one varying.
 *
 * A fragment shader that picks one of several inputs by a value from a uniform
 * buffer or a push constant needs only the picked one in any one draw:
 *
 *    fog_distance = ubo.mode == 0 ? in_length : in_height;
 *
 * This makes the vertex shader pick and write only that one. The value is the
 * same for the whole draw, so every vertex of a primitive picks the same
 * input, and interpolating it gives the same bits as before.
 *
 * vs and fs must be linked to each other alone, with lowered, vectorized or
 * scalar I/O. Returns true if the shaders changed. The varyings that lost
 * their reader stay behind: run nir_opt_varyings_bulk() afterwards to remove
 * them and close the gaps.
 *
 * The vertex shader may then read buffers that the application synchronized
 * for the fragment shader only. If so, vs->info.vs.reads_fs_buffers is set,
 * and the vertex work of a draw has to wait for whatever its fragment work
 * waits for.
 *
 * soft_fault: reads of unmapped memory return zero instead of faulting.
 */
bool hk_nir_share_exclusive_varyings(struct nir_shader *vs,
                                     struct nir_shader *fs, bool soft_fault);
