/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * Binary sidecar format for captured pre-backend NIR replay (.nir.bin + .key.bin).
 */

#pragma once

#include <stdint.h>
#include "aurora/compiler/agx_compile.h"

#define AGX_NIR_REPLAY_KEY_MAGIC   0x4b524741u /* "AGRK" */
#define AGX_NIR_REPLAY_KEY_VERSION 1u

struct agx_nir_replay_key_file {
   uint32_t magic;
   uint32_t version;
   uint32_t key_size;
   uint32_t stage;

   /* Baseline stats captured at dump time (from hk_frame_anatomy). */
   uint32_t base_hash;
   uint32_t base_instrs;
   uint32_t base_gprs;
   uint32_t base_threads;
   uint32_t base_spills;
   uint32_t base_scratch;
   uint32_t reserved[2];

   struct agx_shader_key key;
};
