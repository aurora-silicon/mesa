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

/* Copy every logical field of an epilog key into a zeroed destination so
 * interior and tail padding bytes (and reserved blend bitfield padding) are
 * always deterministic across compilers and disk-cache hashes. */
static inline void
agx_fs_epilog_key_copy_clean(struct agx_fs_epilog_key *dst,
                             const struct agx_fs_epilog_key *src)
{
   memset(dst, 0, sizeof(*dst));
   dst->link = src->link;
   dst->blend = src->blend;
   for (unsigned i = 0; i < ARRAY_SIZE(dst->blend.rt); ++i)
      dst->blend.rt[i].pad = 0;
   dst->smooth_line_alpha = src->smooth_line_alpha;
   dst->a2c_in_main = src->a2c_in_main;
   memcpy(dst->remap, src->remap, sizeof(dst->remap));
   memcpy(dst->rt_formats, src->rt_formats, sizeof(dst->rt_formats));
   memcpy(dst->blend_formats, src->blend_formats, sizeof(dst->blend_formats));
   memcpy(dst->scaled_formats, src->scaled_formats, sizeof(dst->scaled_formats));
   dst->nr_samples = src->nr_samples;
   dst->max_sample_size_B = src->max_sample_size_B;
   dst->resident_mask = src->resident_mask;
   dst->first_mask = src->first_mask;
   dst->native_imageblock = src->native_imageblock;
   dst->max_bytes_per_tile = src->max_bytes_per_tile;
   dst->max_samples_per_tile = src->max_samples_per_tile;
   dst->force_small_tile = src->force_small_tile;
   dst->preserve_zero_mask = src->preserve_zero_mask;
   dst->sample_loop_mrt = src->sample_loop_mrt;
   dst->lower_srgb = src->lower_srgb;
   dst->lower_r11g11b10 = src->lower_r11g11b10;
   dst->ms_whole_sample = src->ms_whole_sample;
   dst->rt0_resident = src->rt0_resident;
   dst->main_pixel_held = src->main_pixel_held;
   dst->m5_coverage = src->m5_coverage;
   dst->g17p_tile_formats = src->g17p_tile_formats;
   dst->native_epilog = src->native_epilog;
   dst->native_spills = src->native_spills;
   dst->native_spill_generation = src->native_spill_generation;
   dst->emrt_heap_base = src->emrt_heap_base;
   dst->defer_api_sample_mask = src->defer_api_sample_mask;
   dst->api_sample_mask = src->api_sample_mask;
   dst->defer_monolithic_msaa = src->defer_monolithic_msaa;
   dst->blend_constant_base = src->blend_constant_base;
   dst->clear_fill_rt = src->clear_fill_rt;
   dst->blend_dst_first = src->blend_dst_first;
   dst->preserve_rt = src->preserve_rt;
   dst->colour_unit_range = src->colour_unit_range;
   dst->g18_native_mixed = src->g18_native_mixed;
   dst->d3d12_finite_float_clamp = src->d3d12_finite_float_clamp;
   dst->d3d_clamp_float_rt = src->d3d_clamp_float_rt;
   dst->viewport_cuts = src->viewport_cuts;
   dst->attachmentless_sidefx = src->attachmentless_sidefx;
   dst->viewport_cut_root_B = src->viewport_cut_root_B;
}

/* The program that a fragment main and its colour epilog make together
 * (agx_compile_inline_blend_part()). The part is empty if they cannot. */
void agx_disk_cache_store_inline_blend(struct disk_cache *cache,
                                       const struct agx_compiled_shader *main,
                                       const struct agx_fs_epilog_key *epilog,
                                       const struct agx_shader_part *part);

/* True if the cache knows; the part's binary is then the caller's to free. */
bool agx_disk_cache_retrieve_inline_blend(
   struct disk_cache *cache, enum agx_chip chip,
   const struct agx_compiled_shader *main,
   const struct agx_fs_epilog_key *epilog, struct agx_shader_part *part);

void agx_disk_cache_init(struct agx_screen *screen);
