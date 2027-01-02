/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include "hk_sync.h"

/* Internal interface between the recorder, the submit walk and packet emission.
 * Positions are absolute in the resolver. Zero is the empty prefix on every
 * engine. A legacy queue maps all previous submissions to ordinal 1. */
typedef uint64_t hk_sync_frontier[HK_SYNC_NUM_KINDS][HK_SYNC_NUM_SQ];

struct hk_sync_dag {
   const struct hk_sync_queue *q;
   struct hk_sync_resolved *resolved;
   uint64_t base[HK_SYNC_NUM_SQ];
   uint32_t count[HK_SYNC_NUM_SQ];

   /* At a command buffer boundary, last names producers and tail names
    * prerequisites of future consumers. Neither is a queue ordering rule. */
   hk_sync_frontier last, tail;
   uint64_t indirect[HK_SYNC_NUM_SQ], linear[HK_SYNC_NUM_SQ];
   uint64_t compute_ta, cdm_images;
   uint64_t heap[HK_HEAP_SLOTS][HK_SYNC_NUM_SQ];
   uint8_t heap_mask[HK_SYNC_NUM_SQ];

   /* Stale or absent evidence never proves a resource disjoint. */
   uint64_t image_alias_gen;
   uint64_t buf_img_alias_gen;
   bool stale_memory, stale_images, stale_buf_images, linear_alias, type_alias,
      compat_3d;
   uint64_t cdm_start;
   uint64_t cb_vdm_start;
   struct hk_sync_cdm_rec local_cdm[HK_SYNC_RECENT_CDM];

   /* Only the current submission may refer back to recording storage. */
   const struct hk_cs *local_cdm_cs[HK_SYNC_RECENT_CDM];
   struct {
      const struct hk_cs *cs;
      uint64_t ordinal;
   } local_vdm[HK_SYNC_RECENT_VDM_ATT];
};

struct hk_cmd_submit_summary;
void hk_sync_dag_summarize(const struct hk_cmd_buffer *cmd,
                           struct hk_cmd_submit_summary *summary);
void hk_sync_dag_init(struct hk_sync_dag *dag, const struct hk_sync_queue *q,
                      bool flush);
void hk_sync_dag_node(struct hk_sync_dag *dag, struct hk_cmd_buffer *cmd,
                      struct hk_cs *cs, uint16_t kind,
                      struct hk_sync_resolved *result);
void hk_sync_dag_boundary(struct hk_sync_dag *dag,
                          const struct hk_cmd_buffer *cmd);
void hk_sync_dag_commit(const struct hk_sync_dag *dag, struct hk_sync_queue *q);

uint64_t hk_sync_carried_cdm_img_bloom(const struct hk_cmd_buffer *cmd);
struct hk_sync_dep hk_sync_carried_requirement(const struct hk_cmd_buffer *cmd,
                                               unsigned k, unsigned sq);
struct hk_sync_dep hk_sync_carried_indirect(const struct hk_cmd_buffer *cmd,
                                            unsigned sq);
struct hk_cs *hk_sync_latest_before(struct hk_cmd_buffer *cmd, unsigned sq,
                                    const struct hk_cs *cs);
void hk_sync_cdm_record(struct hk_sync_cdm_rec *slot,
                        const struct hk_sync_queue *q, uint64_t ordinal,
                        uint64_t vdm_wait, uint64_t full_vdm_wait,
                        uint64_t cdm_wait, const struct hk_cs *cs,
                        uint16_t kind, bool alias_stale);
bool hk_sync_pure_image_compute(const struct hk_cs *cs, uint16_t kind);
bool hk_sync_cdm_is_dst_only_img(const struct hk_cs *cs, uint16_t kind,
                                   bool alias_stale);
bool hk_sync_cdm_buf_write_exact(const struct hk_cs *cs, uint16_t kind,
                                 bool alias_stale);
bool hk_sync_cdm_buf_read_exact(const struct hk_cs *cs, uint16_t kind,
                                bool alias_stale);
bool hk_sync_cdm_is_pure_indirect_vdm_pre_gfx(const struct hk_cs *cs,
                                              uint16_t kind, bool alias_stale);
bool hk_sync_cdm_buf_write_exact_for_ta_demote(const struct hk_cs *cs,
                                               uint16_t kind,
                                               bool alias_stale);
bool hk_sync_cdm_write_img_exact(const struct hk_cs *cs, uint16_t kind,
                                 bool alias_stale);
bool hk_sync_cdm_img_access_exact(const struct hk_cs *cs, uint16_t kind,
                                  bool alias_stale);
bool hk_sync_resolve_cs_write_img_bloom(
   uint64_t base_bloom, const struct hk_sync_deferred_img_sets *uab_sets,
   uint64_t *bloom_out);
bool hk_sync_resolve_cs_access_img_bloom_dag(
   uint64_t base_bloom, const struct hk_sync_uab_set_list *uab_sets,
   uint64_t *bloom_out);
bool hk_sync_cdm_uab_access_disjoint_from_atts(
   const struct hk_cs *cs, const struct hk_cs *render,
   const struct hk_sync_vdm_att *r, uint64_t resolved_access_bloom);
bool hk_sync_draw_buf_overlap_ex(const struct hk_cs *cs, bool fs,
                                 const struct hk_cs *writer,
                                 const struct hk_sync_va_ranges *wr,
                                 const struct hk_sync_va_ranges *reads);
bool hk_sync_pre_gfx_indirect_rewind_eligible(const struct hk_cs *cs,
                                              uint16_t kind,
                                              bool alias_mem_stale,
                                              bool alias_att_bloom_stale,
                                              bool linear_alias_live);
uint64_t hk_sync_resolve_vtx_img_bloom(const struct hk_sync_stream *s);
bool hk_sync_draw_buf_overlap(const struct hk_cs *cs, bool fs,
                              const struct hk_sync_va_ranges *wr,
                              const struct hk_sync_va_ranges *reads);
bool hk_sync_cdm_props_disjoint_for_vdm_ta(
   const struct hk_cs *cs, const struct hk_cs *writer, bool pure_opt_img,
   uint8_t rec_dims,
   bool write_img_exact, uint64_t write_img_bloom,
   uint64_t write_img_partial_bloom, bool buf_write_exact,
   const struct hk_sync_va_ranges *write_buf_ranges,
   const struct hk_sync_va_ranges *vtx_read_buf_ranges, uint64_t vtx_img_bloom,
   bool load_hazard_frag_cdm, bool cross_type_img_alias,
   bool live_3d_2d_compat);

void hk_sync_dag_reduce(struct hk_sync_queue *q,
                        const uint64_t base[HK_SYNC_NUM_SQ],
                        const struct hk_cs *cs, uint32_t index,
                        struct hk_sync_resolved *r);
