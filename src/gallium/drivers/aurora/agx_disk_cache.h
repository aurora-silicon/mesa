/*
 * Copyright 2023 Rose Hudson
 * Copyright 2018 Alyssa Rosenzweig
 * SPDX-License-Identifier: MIT
 *
 */

#pragma once

#include "util/disk_cache.h"
#include "agx_state.h"

void agx_disk_cache_store(struct disk_cache *cache,
                          const struct agx_uncompiled_shader *uncompiled,
                          const union asahi_shader_key *key,
                          const struct agx_compiled_shader *binary);

struct agx_compiled_shader *
agx_disk_cache_retrieve(struct agx_screen *screen,
                        const struct agx_uncompiled_shader *uncompiled,
                        const union asahi_shader_key *key);

/* Name a variant in the keys of what is made from it. */
void agx_disk_cache_name(struct disk_cache *cache,
                         const struct agx_uncompiled_shader *uncompiled,
                         const union asahi_shader_key *key,
                         struct agx_compiled_shader *binary);

/* The program that a fragment main and its colour epilog make together
 * (agx_compile_inline_blend_part()). The part is empty if they cannot. */
void agx_disk_cache_store_inline_blend(struct disk_cache *cache,
                                       const struct agx_compiled_shader *main,
                                       const struct agx_fs_epilog_key *epilog,
                                       const struct agx_shader_part *part);

/* True if the cache knows; the part's binary is then the caller's to free. */
bool agx_disk_cache_retrieve_inline_blend(
   struct disk_cache *cache, const struct agx_compiled_shader *main,
   const struct agx_fs_epilog_key *epilog, struct agx_shader_part *part);

void agx_disk_cache_init(struct agx_screen *screen);
