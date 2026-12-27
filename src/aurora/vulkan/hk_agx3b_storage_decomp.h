/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#ifndef HK_AGX3B_STORAGE_DECOMP_H
#define HK_AGX3B_STORAGE_DECOMP_H

#include <stdbool.h>
#include <stdint.h>

#include "aurora/layout/layout.h"
#include "aurora/lib/agx_chip.h"
#include "hk_storage_batch.h"
#include "util/simple_mtx.h"
#include "util/u_dynarray.h"
#include "vk_queue.h"
#include "vulkan/vulkan_core.h"

struct hk_cmd_buffer;
struct hk_cs;
struct hk_device;
struct hk_device_memory;
struct hk_image;
struct hk_queue;
struct hk_rendering_state;
struct vk_command_buffer;

struct hk_g17p_storage_dirty_entry {
   struct hk_image *image;
   struct hk_queue *producer_queue;
   uint64_t producer_point;
   uint64_t producer_submit_id;
   uint64_t va_lo;
   uint64_t va_hi;
   uint16_t base_mip;
   uint16_t mip_count;
   uint16_t base_layer;
   uint16_t layer_count;
   bool reset_only;
   bool covered_by_intra_cb;
   bool skip_restore;
   /* The range is in a layout that no storage descriptor can name, so no
    * storage shader needs it decompressed until a barrier moves it to another
    * layout (hk_g17p_storage_cmd_note_barrier()). Only trusted while nothing
    * else shares the memory. */
   bool layout_hidden;
};

/* Fixed-point scale for area-weighted render sweep accounting (1.0 full-mip
 * pass load or store == HK_G17P_STORAGE_SWEEP_SCALE units). Weighting sweeps
 * by render->area / mip_extent keeps dynamic-resolution subrect passes from
 * overstating compression savings against full-mip decompresses. */
#define HK_G17P_STORAGE_SWEEP_SCALE 256u

/* What a command buffer does with a demoted image, for the policy that demotes
 * and promotes (update_demotion()). */
struct hk_g17p_storage_use {
   struct hk_image *image;
   /* Area-weighted tile loads and stores of render passes that wrote it
    * uncompressed (scaled by HK_G17P_STORAGE_SWEEP_SCALE). */
   uint64_t sweeps;
   /* Decompresses the command buffer would have needed with it compressed. */
   uint32_t exposures;
   /* Rendered since the last of those, and a storage shader could see that. */
   bool rendered;
   bool exposed;
   /* Another barrier would not have needed another decompress. */
   bool clean;
};

struct hk_g17p_storage_intra_cb_entry {
   struct hk_g17p_storage_dirty_entry entry;
   /* Stream in cmd->control_streams strictly after which this entry must be
    * decompressed if entry.image->g17p_storage_view_created != 0 at submit.
    * NULL means before the first stream of this CB. */
   struct hk_cs *after_cs;
};

/* Detached compression metadata (ail_layout::metadata_detached) of the tiles
 * that one image, or several consistent aliases, have in application memory.
 *
 * Because the metadata lives in a private BO outside VkDeviceMemory, no
 * non-consistent alias (image, buffer, sparse, or host) can overwrite it, and
 * consistent aliases share one object (including uncomp_mips, demotion, and
 * adaptive counters). Outlives any individual image while a command buffer
 * holds a reference to it. */
struct hk_storage_meta {
   uint32_t refcount;
   struct hk_device *dev;
   struct agx_bo *bo;
   uint64_t addr;
   /* A live bound image with this metadata, or NULL. Guarded by
    * hk_g17p_storage_dev_state::lock. */
   struct hk_image *image;
   /* Constant after the first bind. */
   VkImageType image_type;
   struct ail_layout layout; /* may have more levels than the image */
   uint64_t base_addr;
   uint16_t mip_levels;
   uint16_t array_layers;
   /* Shared across consistent aliases (mirrors hk_image::g17p_storage_*): */
   uint32_t uncomp_mips;
   uint64_t uncomp_layers_m0;
   uint64_t render_sweeps;
   uint32_t decompress_count;
   uint32_t demoted;
   uint32_t demote_count;
   /* Atomic sticky 0->1 when any unsafe alias (buffer, sparse, host-visible,
    * or external memory) overlaps this storage. Once 1, demoted stays 1. */
   uint32_t has_unsafe_alias;
   /* Atomic sticky 0->1 when a non-consistent private DEVICE_LOCAL image
    * overlaps this storage. Unlike has_unsafe_alias, this does NOT force
    * demotion; it gates wildcard MemoryBarrier2(MEMORY_WRITE) unhiding. */
   uint32_t has_non_consistent_image_alias;
   /* Atomic sticky 0->1 only when an application STORAGE_BIT VkImageView is
    * created directly on an image sharing this metadata (distinct from
    * g17p_storage_view_created, which can also be awakened by an overlapping
    * non-consistent alias's storage view). */
   uint32_t has_own_storage_view;
   /* Atomic count of live command buffers holding a recorded compressed write
    * to this metadata (Dekker-paired with has_unsafe_alias). Bit 31
    * (HK_STORAGE_META_PERMANENTLY_CLEAN_BIT) is latched via CAS(0 -> bit31)
    * under dev_st->lock once has_unsafe_alias is set, all compressed
    * mips/layers are tile_uncompressed, and zero dev dirty/dormant entries
    * remain; thereafter no CB can ever compress this metadata again. */
   uint32_t compressed_cmd_count;
#define HK_STORAGE_META_PERMANENTLY_CLEAN_BIT (1u << 31)
   /* Atomic sticky 0->1 once any CB commits a compressed write to this meta. */
   uint32_t ever_compressed;
   uint32_t skip_miss_decomp_mips;
   uint32_t skip_miss_reset_mips;
   uint32_t skip_recovered_decomp_mips;
   uint32_t skip_recovered_reset_mips;
};

/* Part of a detached metadata buffer. `range.image` is unused. */
struct hk_storage_meta_range {
   struct hk_storage_meta *meta;
   struct hk_g17p_storage_dirty_entry range;
   /* In hk_g17p_storage_cmd_state::stale_meta: this command buffer did not
    * compress the image, so no reset is owed if the metadata is uncompressed
    * when it is submitted. */
   bool provisional;
   /* In hk_g17p_storage_cmd_state::stale_meta: `meta` had no own STORAGE_BIT
    * VkImageView when recorded, so skip in-CB resets/pass-merge breaks and
    * defer to submit-time dormancy (plus update-after-bind intra-CB check). */
   bool submit_only;
   bool covered_by_intra_cb;
};

struct hk_g17p_storage_va_range {
   uint64_t va_lo;
   uint64_t va_hi;
   const struct hk_image *keep_image;
};

struct hk_g17p_storage_stats {
   uint64_t admitted;
   uint64_t storage_views;
   uint64_t demoted;
   uint64_t promoted;
   uint64_t zero_overhead_renders;
   uint64_t decompresses;
   uint64_t resets;
   uint64_t skipped_srv;
   uint64_t submit_prepends;
   uint64_t alias_evicts;
   uint64_t submits;
};

struct hk_g17p_storage_inflight {
   uint64_t id;
   struct hk_image *image;
   struct hk_device_memory *mem;
   struct hk_queue *queue;
   uint64_t point;
   bool forgotten;
};

struct hk_g17p_storage_queue_clock {
   struct hk_queue *queue;
   uint64_t queue_id;
   uint64_t point;
   uint64_t submit_id;
};

struct hk_g17p_storage_sync_signal {
   const struct vk_sync *sync;
   struct hk_queue *owner_queue;
   uint64_t owner_submit_id;
   uint64_t signal_value; /* 0 for binary semaphore, >0 for timeline */
   bool is_timeline;
   struct util_dynarray clocks; /* struct hk_g17p_storage_queue_clock */
};

struct hk_g17p_storage_dev_state {
   simple_mtx_t lock;
   struct util_dynarray dirty;        /* struct hk_g17p_storage_dirty_entry */
   struct util_dynarray dormant;      /* struct hk_g17p_storage_dirty_entry */
   struct util_dynarray inflight;     /* struct hk_g17p_storage_inflight */
   struct util_dynarray sync_signals; /* struct hk_g17p_storage_sync_signal */
   uint64_t next_inflight_id;
   uint64_t next_submit_id;
   uint64_t next_queue_id;
   uint64_t next_storage_id;       /* last hk_image::storage_id */
   uint32_t dirty_count;           /* atomic count of dirty entries */
   uint32_t dormant_count;         /* atomic count of dormant entries */
   uint32_t inflight_count;        /* atomic count of inflight prep entries */
   uint32_t created_queue_count;   /* atomic count of created non-kick queues */
   uint32_t storage_view_gen;      /* atomic generation incremented on first STORAGE view */
   uint32_t demote_threshold;      /* decompresses before adaptive demotion (0 = off) */
   uint32_t sparse_alias;          /* atomic 0/1: any hk_device_memory::storage_sparse_alias */
   struct hk_g17p_storage_stats stats;
   bool stats_enabled;
   bool enabled;
   bool initialized;
};

struct hk_g17p_storage_cmd_state {
   struct util_dynarray dirty;                    /* hk_g17p_storage_dirty_entry */
   struct util_dynarray dormant_dirty;            /* hk_g17p_storage_dirty_entry */
   struct util_dynarray dormant_intra_cb;         /* hk_g17p_storage_intra_cb_entry */
   struct util_dynarray uncomp_writes;            /* hk_g17p_storage_dirty_entry */
   struct util_dynarray decompresses;             /* hk_g17p_storage_dirty_entry */
   struct util_dynarray clean;                    /* hk_g17p_storage_dirty_entry */
   struct util_dynarray clean_before_storage;     /* hk_g17p_storage_dirty_entry */
   struct util_dynarray clean_after;              /* hk_g17p_storage_dirty_entry */
   /* Ranges that barriers moved to a layout that storage shaders can reach.
    * They start out in `exposing`, which a decompress at the barrier removes
    * them from, and the next storage shader moves the rest to `exposed`. */
   struct util_dynarray exposing;                 /* hk_g17p_storage_dirty_entry */
   struct util_dynarray exposed;                  /* hk_g17p_storage_dirty_entry */
   struct util_dynarray uses;                     /* hk_g17p_storage_use */
   struct util_dynarray evict_vas_before_storage; /* hk_g17p_storage_va_range */
   struct util_dynarray evict_vas_after;          /* hk_g17p_storage_va_range */
   /* Detached metadata of images whose contents an alias ended: still to be
    * reset before the next storage shader, and reset by this command buffer
    * and not compressed since. Their images may be gone, so both name the
    * metadata, on which meta_refs holds one reference each. */
   struct util_dynarray stale_meta;               /* hk_storage_meta_range */
   struct util_dynarray clean_meta;               /* hk_storage_meta_range */
   struct util_dynarray meta_refs;                /* hk_storage_meta * */
   /* Detached metadata objects to which this command buffer committed a
    * compressed write; each entry holds +1 on meta->compressed_cmd_count and
    * +1 on meta->refcount until command buffer reset/finish. */
   struct util_dynarray compressed_metas;         /* hk_storage_meta * */
   struct util_dynarray barrier_ops;              /* uint8_t (enum hk_g17p_storage_barrier_op) */
   struct hk_cs *dormant_open_cs;
   uint32_t checked_view_gen;
   bool dormant_untracked;
   bool uses_storage_shader;
   bool writes_buffer_mem;
   bool barrier_buf_alias_flush;
   bool any_use_exposed; /* any uses[].exposed */
   bool one_time_submit;
   bool compressed_metas_released;
   bool expose_aliased_hidden_before_storage;
   bool expose_aliased_hidden_after;
};

struct hk_g17p_storage_prep_slot {
   VkCommandBuffer vk_cb;
   uint64_t done_point;
};

struct hk_g17p_storage_queue_state {
   VkCommandPool pool;
   struct util_dynarray slots;    /* struct hk_g17p_storage_prep_slot */
   struct util_dynarray observed; /* struct hk_g17p_storage_queue_clock */
   uint64_t queue_id;
   bool is_kick;
   bool counted;
};

enum hk_g17p_storage_barrier_op {
   HK_G17P_STORAGE_BAR_NONE = 0,
   HK_G17P_STORAGE_BAR_RESET,
   HK_G17P_STORAGE_BAR_DECOMPRESS,
};

#define HK_G17P_STORAGE_SUBMIT_INLINE_CBS 32u

struct hk_g17p_storage_submit_ctx {
   struct vk_queue_submit *effective;
   struct vk_queue_submit effective_storage;
   struct vk_command_buffer *inline_cbs[HK_G17P_STORAGE_SUBMIT_INLINE_CBS];
   struct vk_command_buffer **heap_cbs;
   struct hk_cmd_buffer *slices;
   struct hk_cs *slice_cs;
   uint32_t slice_count;
   struct util_dynarray used_slots;     /* uint32_t indices into queue->slots */
   struct util_dynarray inflight_slots; /* struct hk_g17p_storage_inflight */
   struct util_dynarray prepped_dirty;  /* struct hk_g17p_storage_dirty_entry */
   struct util_dynarray saved_observed; /* struct hk_g17p_storage_queue_clock */
   uint64_t stamp_submit_id;
   bool has_saved_observed;
   bool active;
};

void hk_g17p_storage_decomp_device_init(struct hk_device *dev,
                                        enum agx_chip chip);
void hk_g17p_storage_decomp_device_finish(struct hk_device *dev);
void hk_g17p_storage_stats_log(const struct hk_device *dev, const char *reason);

void hk_g17p_storage_note_storage_view(struct hk_device *dev,
                                       struct hk_image *image);
/* Takes over the caller's reference on `bo`. Returns NULL when out of memory. */
struct hk_storage_meta *hk_storage_meta_create(struct hk_device *dev,
                                               struct agx_bo *bo,
                                               uint64_t addr);
void hk_storage_meta_unref(struct hk_storage_meta *meta);
/* Bind-time hook for hk_BindImageMemory2(): handles detached metadata
 * allocation, consistent alias sharing, bind-time uncompressed flip / demotion
 * on non-consistent overlap, and interval-tree registration. */
VkResult hk_storage_bind_image(struct hk_device *dev,
                               struct hk_device_memory *mem,
                               struct hk_image *image);
void hk_g17p_storage_note_image_bind(struct hk_device *dev,
                                     struct hk_device_memory *mem,
                                     struct hk_image *image,
                                     uint64_t lo, uint64_t hi);
void hk_storage_note_sparse_bind(struct hk_device *dev,
                                 struct hk_device_memory *mem);
void hk_storage_dev_note_image_write(struct hk_device *dev,
                                     const struct hk_image *image);
void hk_g17p_storage_note_decompress(struct hk_device *dev,
                                     struct hk_image *image,
                                     uint32_t base_mip, uint32_t mip_count,
                                     uint32_t base_layer, uint32_t layer_count);
bool hk_storage_image_is_demoted(const struct hk_image *image);
bool hk_storage_meta_is_permanently_clean(const struct hk_image *image);
/* Returns true if `cmd` may emit a compressed meta write (copy/blit/upload) to
 * `image`. For detached metadata, registers `cmd` in compressed_cmd_count
 * (SEQ_CST) before checking has_unsafe_alias / demoted. */
bool hk_storage_cmd_allow_compressed_write(struct hk_cmd_buffer *cmd,
                                           struct hk_image *image);
bool hk_g17p_storage_can_write_uncompressed(const struct hk_cmd_buffer *cmd,
                                            const struct hk_image *image,
                                            uint32_t base_mip,
                                            uint32_t mip_count,
                                            uint32_t base_layer,
                                            uint32_t layer_count);
void hk_g17p_storage_commit_uncompressed_write(struct hk_cmd_buffer *cmd,
                                               struct hk_image *image,
                                               uint32_t base_mip,
                                               uint32_t mip_count,
                                               uint32_t base_layer,
                                               uint32_t layer_count);
bool hk_g17p_storage_should_write_uncompressed(struct hk_cmd_buffer *cmd,
                                               struct hk_image *image,
                                               uint32_t base_mip,
                                               uint32_t mip_count,
                                               uint32_t base_layer,
                                               uint32_t layer_count);
bool hk_g17p_storage_cmd_has_pending_dirty(struct hk_cmd_buffer *cmd);
/* Whether a storage shader must take hk_g17p_storage_flush_dirty_compute(). */
bool hk_g17p_storage_cmd_needs_flush(const struct hk_g17p_storage_cmd_state *st);

void hk_g17p_storage_dev_forget_image(struct hk_device *dev,
                                      struct hk_image *image);
void hk_g17p_storage_dev_forget_memory(struct hk_device *dev,
                                       struct hk_device_memory *mem);

void hk_g17p_storage_cmd_init(struct hk_g17p_storage_cmd_state *st);
void hk_g17p_storage_cmd_reset(struct hk_g17p_storage_cmd_state *st);
void hk_g17p_storage_cmd_fini(struct hk_g17p_storage_cmd_state *st);

static inline void
hk_g17p_storage_cmd_forget_cs(struct hk_g17p_storage_cmd_state *st,
                              const struct hk_cs *cs)
{
   if (!st || !cs)
      return;

   if (st->dormant_open_cs == cs)
      st->dormant_open_cs = NULL;

   if (st->dormant_intra_cb.size == 0)
      return;

   struct hk_g17p_storage_intra_cb_entry *items =
      (struct hk_g17p_storage_intra_cb_entry *)st->dormant_intra_cb.data;
   const size_t count = util_dynarray_num_elements(
      &st->dormant_intra_cb, struct hk_g17p_storage_intra_cb_entry);
   size_t out = 0;
   for (size_t i = 0; i < count; ++i) {
      if (items[i].after_cs != cs)
         items[out++] = items[i];
   }
   st->dormant_intra_cb.size =
      out * sizeof(struct hk_g17p_storage_intra_cb_entry);
}

void hk_g17p_storage_queue_mark_internal(struct hk_device *dev,
                                         struct hk_queue *queue);

/* Storage descriptors name an image in GENERAL, RENDERING_LOCAL_READ or
 * SHARED_PRESENT (VUID-VkWriteDescriptorSet-descriptorType-04152). */
static inline bool
hk_g17p_storage_layout_hides_storage(VkImageLayout layout)
{
   switch (layout) {
   case VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL:
   case VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL:
   case VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL:
   case VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL:
   case VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL:
   case VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL:
      return true;
   default:
      return false;
   }
}

void hk_g17p_storage_cmd_mark_dirty(struct hk_cmd_buffer *cmd,
                                    struct hk_image *image,
                                    uint32_t base_mip, uint32_t mip_count,
                                    uint32_t base_layer, uint32_t layer_count);
void hk_g17p_storage_cmd_mark_dirty_ex(struct hk_cmd_buffer *cmd,
                                       struct hk_image *image,
                                       uint32_t base_mip, uint32_t mip_count,
                                       uint32_t base_layer,
                                       uint32_t layer_count,
                                       bool layout_hidden);
void hk_g17p_storage_mark_render_dirty(struct hk_cmd_buffer *cmd,
                                       const struct hk_rendering_state *render,
                                       bool mid_pass_split);
void hk_g17p_storage_cmd_mark_clean(struct hk_cmd_buffer *cmd,
                                    struct hk_image *image,
                                    uint32_t base_mip, uint32_t mip_count,
                                    uint32_t base_layer, uint32_t layer_count);
bool hk_g17p_storage_cmd_is_clean(const struct hk_g17p_storage_cmd_state *st,
                                  const struct hk_image *image,
                                  uint32_t base_mip, uint32_t mip_count,
                                  uint32_t base_layer, uint32_t layer_count);
void hk_g17p_storage_cmd_evict_alias_va(struct hk_cmd_buffer *cmd,
                                        uint64_t va_lo, uint64_t va_hi,
                                        const struct hk_image *keep_image);
void hk_storage_cmd_note_image_write(struct hk_cmd_buffer *cmd,
                                     const struct hk_image *image);
void hk_g17p_storage_cmd_note_barrier(struct hk_cmd_buffer *cmd,
                                      const VkDependencyInfo *info);
void hk_g17p_storage_cmd_note_initial_transition(struct hk_cmd_buffer *cmd,
                                                 struct hk_image *image,
                                                 uint32_t base_mip,
                                                 uint32_t base_layer,
                                                 uint32_t layer_count,
                                                 VkImageLayout new_layout);

enum hk_g17p_storage_barrier_op hk_g17p_storage_classify_barrier_ex(
   const struct hk_g17p_storage_cmd_state *st, const struct hk_image *image,
   const VkImageMemoryBarrier2 *bar, uint32_t queue_family_index,
   bool has_deferred_clear, bool *acquire_out, bool *skipped_guard_out,
   bool *skipped_reset_only_out);
void hk_g17p_storage_cmd_note_skipped_range(
   struct hk_cmd_buffer *cmd, struct hk_image *image,
   const VkImageSubresourceRange *range, bool reset_only);
/* Convenience/test wrappers over _classify_barrier_ex() / _note_skipped_range(). */
enum hk_g17p_storage_barrier_op hk_g17p_storage_classify_barrier(
   const struct hk_g17p_storage_cmd_state *st, const struct hk_image *image,
   const VkImageMemoryBarrier2 *bar, uint32_t queue_family_index,
   bool *acquire_out);
void hk_g17p_storage_cmd_note_skipped_undef(
   struct hk_cmd_buffer *cmd, struct hk_image *image,
   const VkImageSubresourceRange *range);
void hk_g17p_storage_cmd_note_skipped_barrier(
   struct hk_cmd_buffer *cmd, struct hk_image *image,
   const VkImageMemoryBarrier2 *bar, uint32_t queue_family_index);

bool hk_g17p_storage_image_may_alias_buffer(const struct hk_image *image);
bool hk_g17p_storage_dep_needs_buf_alias_flush(const struct hk_cmd_buffer *cmd,
                                               const VkDependencyInfo *info);

/* Emits into the general compute stream. The launches of a batch may overlap:
 * end it before other work that depends on them. */
bool hk_g17p_storage_emit_image_range(struct hk_cmd_buffer *cmd,
                                      struct hk_storage_batch *batch,
                                      struct hk_image *image,
                                      const VkImageSubresourceRange *range,
                                      bool reset_only);

void hk_g17p_storage_flush_buf_alias_dirty(struct hk_cmd_buffer *cmd,
                                           struct hk_storage_batch *batch,
                                           const VkDependencyInfo *info);

/* Flushes behind the launches of a batch in the general compute stream. */
void hk_g17p_storage_batch_end(struct hk_cmd_buffer *cmd,
                               struct hk_storage_batch *batch);

void hk_g17p_storage_flush_dirty_compute(struct hk_cmd_buffer *cmd);
void hk_g17p_storage_flush_dirty_gfx(struct hk_cmd_buffer *cmd);

void hk_g17p_storage_queue_init(struct hk_device *dev, struct hk_queue *queue,
                                bool kick);
void hk_g17p_storage_queue_finish(struct hk_device *dev,
                                  struct hk_queue *queue);

bool hk_g17p_storage_submit_has_external_signal(
   const struct vk_queue_submit *submit);
VkResult hk_g17p_storage_submit_prepare(struct hk_device *dev,
                                        struct hk_queue *queue,
                                        struct vk_queue_submit *submit,
                                        struct hk_g17p_storage_submit_ctx *ctx,
                                        struct vk_queue_submit **effective_out);
void hk_g17p_storage_submit_retire(struct hk_device *dev,
                                   struct hk_queue *queue,
                                   struct hk_g17p_storage_submit_ctx *ctx,
                                   VkResult submit_result,
                                   uint64_t final_timeline);

/* Pure device-state simulation steps for unit testing cross-CB, multi-queue,
 * single-queue timeline signals, and selective buffer-alias draining without
 * requiring a DRM device or kernel queue. */
void hk_g17p_storage_dev_apply_cmd_state_full(
   struct hk_device *dev, struct hk_g17p_storage_dev_state *dev_st,
   struct hk_queue *queue, uint64_t submit_id,
   const struct vk_queue_submit *submit,
   struct hk_g17p_storage_cmd_state *cmd_st,
   struct util_dynarray *prep_out, struct util_dynarray *intra_cb_out);
void hk_g17p_storage_dev_observe_waits(
   struct hk_g17p_storage_dev_state *dev_st, struct hk_queue *queue,
   const struct vk_queue_submit *submit);
void hk_g17p_storage_dev_note_signals(
   struct hk_g17p_storage_dev_state *dev_st, struct hk_queue *queue,
   uint64_t submit_id, const struct vk_queue_submit *submit);
void hk_g17p_storage_stamp_submit_points(
   struct hk_g17p_storage_dev_state *dev_st, struct hk_queue *queue,
   uint64_t submit_id, uint64_t assigned_point);
void hk_g17p_storage_dev_apply_cmd_state_ex(
   struct hk_g17p_storage_dev_state *dev_st, struct hk_queue *queue,
   struct hk_g17p_storage_cmd_state *cmd_st,
   struct util_dynarray *prep_out);
void hk_g17p_storage_dev_drain_queue_dirty_ex(
   struct hk_g17p_storage_dev_state *dev_st, struct hk_queue *queue,
   bool buf_alias_only, struct util_dynarray *post_prep_out);
void hk_g17p_storage_dev_drain_queue_dirty(
   struct hk_g17p_storage_dev_state *dev_st, struct hk_queue *queue,
   struct util_dynarray *post_prep_out);
void hk_g17p_storage_dev_apply_cmd_state(
   struct hk_g17p_storage_dev_state *dev_st,
   struct hk_g17p_storage_cmd_state *cmd_st,
   struct util_dynarray *prep_out);

#endif /* HK_AGX3B_STORAGE_DECOMP_H */
