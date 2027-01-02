/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "agx_mesh.h"
#include "agx_state.h"
#include "aurora/compiler/agx_nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_control_flow.h"
#include "libagx_dgc.h"
#include "libagx_shaders.h"
#include "util/u_math.h"

static void
shared_var_info(const struct glsl_type *type, unsigned *size, unsigned *align)
{
   assert(glsl_type_is_vector_or_scalar(type));
   uint32_t comp_size =
      glsl_type_is_boolean(type) ? 4 : glsl_get_bit_size(type) / 8;
   unsigned length = glsl_get_vector_elements(type);
   *size = comp_size * length;
   *align = comp_size;
}

static uint32_t
agx_mesh_launch_rows(uint32_t x)
{
   uint32_t per = AGX_MESH_LAUNCH_WGS / (x ? x : 1);
   if (!per)
      per = 1;
   uint32_t slices = DIV_ROUND_UP(per, AGX_MESH_LAUNCH_MAX_Y);
   return (per / slices) * slices;
}

bool
agx_has_mesh_shader(const struct agx_device *dev)
{
   if (dev->is_virtio)
      return false;

   if (agx_chip_gen1_mesh(dev->chip)) {
      return agx_chip_gen1_implicit_rt_mesh(dev->chip) ||
             (dev->params.features & DRM_ASAHI_FEATURE_RENDER_MESH_OUTPUT);
   }

   if (agx_chip_g17_m5(dev->chip)) {
      return (dev->params.features & DRM_ASAHI_FEATURE_RENDER_RESOURCES_V2) &&
             (dev->params.features & DRM_ASAHI_FEATURE_TASK_MESH_STORAGE);
   }

   return false;
}

void
agx_mesh_screen_init(struct agx_screen *screen)
{
   struct agx_mesh_screen *m = &screen->mesh;
   simple_mtx_init(&m->lock, mtx_plain);
   util_dynarray_init(&m->prim_layouts, NULL);
}

void
agx_mesh_screen_finish(struct agx_screen *screen)
{
   struct agx_mesh_screen *m = &screen->mesh;
   struct agx_device *dev = &screen->dev;

   agx_mesh_delete_compiled(dev, m->predicated_object,
                            m->predicated_object_linked);
   agx_mesh_delete_compiled(dev, m->sw_task_object, m->sw_task_object_linked);
   agx_bo_unreference(dev, m->launch_indices);
   util_dynarray_fini(&m->prim_layouts);
   simple_mtx_destroy(&m->lock);
}

static bool
prim_layout_equal(const struct agx_m5_mesh_varyings *a,
                  const struct agx_m5_mesh_varyings *b)
{
   return a->primitive_stride_B == b->primitive_stride_B &&
          a->primitive_components == b->primitive_components &&
          a->max_primitives == b->max_primitives &&
          a->lv == b->lv &&
          a->vertex_words == b->vertex_words &&
          a->corner_word == b->corner_word &&
          a->vertex_area_B == b->vertex_area_B &&
          memcmp(a->primitive_comps, b->primitive_comps,
                 sizeof(a->primitive_comps)) == 0 &&
          memcmp(a->primitive_first, b->primitive_first,
                 sizeof(a->primitive_first)) == 0 &&
          memcmp(a->vertex_comps, b->vertex_comps,
                 sizeof(a->vertex_comps)) == 0 &&
          memcmp(a->vertex_first, b->vertex_first,
                 sizeof(a->vertex_first)) == 0;
}

uint32_t
agx_mesh_intern_prim_layout(struct agx_screen *screen,
                            const struct agx_m5_mesh_varyings *v)
{
   if (!v || !v->primitive_stride_B)
      return 0;

   struct agx_mesh_screen *m = &screen->mesh;
   simple_mtx_lock(&m->lock);
   const unsigned count =
      util_dynarray_num_elements(&m->prim_layouts, struct agx_m5_mesh_varyings);
   const struct agx_m5_mesh_varyings *entries = m->prim_layouts.data;
   for (unsigned i = 0; i < count; ++i) {
      if (prim_layout_equal(&entries[i], v)) {
         simple_mtx_unlock(&m->lock);
         return i + 1;
      }
   }
   util_dynarray_append(&m->prim_layouts, *v);
   const uint32_t id = count + 1;
   simple_mtx_unlock(&m->lock);
   return id;
}

bool
agx_mesh_lookup_prim_layout(struct agx_screen *screen, uint32_t id,
                            struct agx_m5_mesh_varyings *out)
{
   if (!id)
      return false;

   struct agx_mesh_screen *m = &screen->mesh;
   simple_mtx_lock(&m->lock);
   const unsigned count =
      util_dynarray_num_elements(&m->prim_layouts, struct agx_m5_mesh_varyings);
   if (id > count) {
      simple_mtx_unlock(&m->lock);
      return false;
   }
   *out = ((const struct agx_m5_mesh_varyings *)m->prim_layouts.data)[id - 1];
   simple_mtx_unlock(&m->lock);
   return true;
}

static bool
nir_reads_intrinsic(const nir_shader *nir, nir_intrinsic_op op)
{
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic == op)
               return true;
         }
      }
   }
   return false;
}

static bool
fs_reads_primitive_input_cb(nir_builder *b, nir_intrinsic_instr *intr,
                            void *data)
{
   if (intr->intrinsic == nir_intrinsic_load_per_primitive_input ||
       intr->intrinsic == nir_intrinsic_load_input_vertex ||
       (intr->intrinsic == nir_intrinsic_load_input &&
        (nir_intrinsic_io_semantics(intr).location == VARYING_SLOT_PRIMITIVE_ID ||
         nir_intrinsic_io_semantics(intr).location == VARYING_SLOT_LAYER ||
         nir_intrinsic_io_semantics(intr).location == VARYING_SLOT_VIEWPORT))) {
      *(bool *)data = true;
   }
   return false;
}

bool
agx_mesh_fs_reads_primitive_input(const nir_shader *nir)
{
   if (nir->info.stage != MESA_SHADER_FRAGMENT)
      return false;
   if (nir->info.per_primitive_inputs != 0)
      return true;
   bool reads = false;
   nir_shader_intrinsics_pass((nir_shader *)nir, fs_reads_primitive_input_cb,
                              nir_metadata_all, &reads);
   return reads;
}

static bool
fs_mesh_builtin_per_primitive(nir_builder *b, nir_intrinsic_instr *intr,
                              void *data)
{
   const struct agx_m5_mesh_varyings *layout = data;
   if (intr->intrinsic != nir_intrinsic_load_input)
      return false;
   if (!nir_src_is_const(intr->src[0]) || nir_src_as_uint(intr->src[0]) != 0)
      return false;
   nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
   const bool builtin = sem.location == VARYING_SLOT_LAYER ||
                        sem.location == VARYING_SLOT_VIEWPORT ||
                        sem.location == VARYING_SLOT_PRIMITIVE_ID;
   const bool mesh_prim =
      layout && sem.location < 64 && layout->primitive_comps[sem.location] != 0;
   if (!builtin && !mesh_prim)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def *repl = nir_load_per_primitive_input(
      b, intr->def.num_components, intr->def.bit_size, intr->src[0].ssa,
      .base = nir_intrinsic_base(intr),
      .component = nir_intrinsic_component(intr),
      .dest_type = nir_intrinsic_dest_type(intr), .io_semantics = sem);
   nir_def_replace(&intr->def, repl);
   return true;
}

bool
agx_mesh_lower_fragment(struct agx_screen *screen, nir_shader *nir,
                        uint32_t g17p_prim_layout_id, bool mesh_fs)
{
   struct agx_device *dev = &screen->dev;
   if (agx_chip_g17_m5(dev->chip)) {
      if (nir->info.per_primitive_inputs != 0 || mesh_fs)
         NIR_PASS(_, nir, agx_nir_lower_m5_mesh_fragment);
      return true;
   }

   if (!agx_chip_gen1_mesh(dev->chip))
      return true;

   if (g17p_prim_layout_id) {
      struct agx_m5_mesh_varyings layout;
      if (!agx_mesh_lookup_prim_layout(screen, g17p_prim_layout_id, &layout))
         return false;
      NIR_PASS(_, nir, nir_shader_intrinsics_pass,
               fs_mesh_builtin_per_primitive, nir_metadata_control_flow,
               &layout);
      return agx_nir_lower_gen1_mesh_fragment_layout(nir, &layout);
   }

   if (nir->info.per_primitive_inputs != 0) {
      static const struct agx_m5_mesh_varyings no_mesh = {0};
      return agx_nir_lower_gen1_mesh_fragment_layout(nir, &no_mesh);
   }

   return true;
}

struct agx_mesh_launch {
   nir_def *first, *count, *y, *z;
};

static struct agx_mesh_launch
mesh_launch_shape(nir_builder *b, nir_def *x, nir_def *rows, nir_def *launch)
{
   struct agx_mesh_launch l;
   nir_def *zero = nir_imm_int(b, 0), *one = nir_imm_int(b, 1);
   nir_def *per = nir_umax(
      b, nir_udiv(b, nir_imm_int(b, AGX_MESH_LAUNCH_WGS), nir_umax(b, x, one)),
      one);
   nir_def *slices = nir_udiv_imm(
      b, nir_iadd_imm(b, per, AGX_MESH_LAUNCH_MAX_Y - 1),
      AGX_MESH_LAUNCH_MAX_Y);
   nir_def *slice_rows = nir_udiv(b, per, slices);
   nir_def *launch_rows = nir_imul(b, slice_rows, slices);
   l.first = nir_imul(b, launch, launch_rows);
   nir_def *left =
      nir_bcsel(b, nir_ult(b, l.first, rows), nir_isub(b, rows, l.first), zero);
   l.count =
      nir_bcsel(b, nir_ieq_imm(b, x, 0), zero, nir_umin(b, left, launch_rows));
   l.y = nir_umin(b, l.count, slice_rows);
   l.z = nir_bcsel(
      b, nir_ieq_imm(b, l.count, 0), zero,
      nir_udiv(b, nir_iadd(b, l.count, nir_iadd_imm(b, l.y, -1)),
               nir_umax(b, l.y, one)));
   return l;
}

static nir_def *
mesh_launch_row(nir_builder *b, nir_def *wg, const struct agx_mesh_launch *l)
{
   return nir_iadd(b, nir_channel(b, wg, 1),
                   nir_imul(b, nir_channel(b, wg, 2), l->y));
}

static nir_def *
mesh_launch_whole(nir_builder *b, nir_def *x, nir_def *y, nir_def *z)
{
   nir_def *rows = nir_imul(b, y, z);
   nir_def *fits =
      nir_iand(b, nir_ieq_imm(b, nir_umul_high(b, x, rows), 0),
               nir_ule_imm(b, nir_imul(b, x, rows), AGX_MESH_LAUNCH_WGS));
   return nir_iand(b, fits, nir_ule_imm(b, y, AGX_MESH_LAUNCH_MAX_Y));
}

struct agx_task_rows {
   nir_def *x, *task_rows, *tasks;
   struct agx_mesh_launch l;
};

static struct agx_task_rows
task_rows(nir_builder *b, nir_def *max_children, nir_def *tasks,
          nir_def *launch)
{
   struct agx_task_rows r = {.tasks = tasks};
   r.x = nir_umin(b, max_children, nir_imm_int(b, AGX_TASK_CHILD_ROW));
   r.task_rows = nir_bcsel(
      b, nir_ugt_imm(b, max_children, AGX_TASK_CHILD_ROW),
      nir_ushr_imm(b, nir_iadd_imm(b, max_children, AGX_TASK_CHILD_ROW - 1), 15),
      nir_imm_int(b, 1));
   r.l = mesh_launch_shape(b, r.x, nir_imul(b, r.task_rows, tasks), launch);
   return r;
}

static nir_def *
task_whole(nir_builder *b, nir_def *max_children, nir_def *tasks)
{
   return nir_iand(b, nir_ule_imm(b, max_children, AGX_TASK_CHILD_ROW),
                   mesh_launch_whole(b, max_children, tasks, nir_imm_int(b, 1)));
}

static nir_def *
mesh_root_load(nir_builder *b, unsigned bit_size, unsigned offset_B)
{
   nir_def *addr = nir_iadd_imm(b, nir_load_root_agx(b), offset_B);
   return nir_load_global_constant(b, 1, bit_size, addr,
                                   .align_mul = bit_size / 8,
                                   .access = ACCESS_CAN_SPECULATE);
}

static nir_def *
mesh_launch_index(nir_builder *b)
{
   return nir_load_sysval_agx(b, 1, 32, .desc_set = AGX_SYSVAL_TABLE_PARAMS,
                              .binding = 0);
}

static nir_def *
task_record_addr(nir_builder *b)
{
   return mesh_root_load(b, 64,
                         offsetof(struct agx_draw_uniforms, mesh_task_record));
}

static nir_def *
task_entry_addr(nir_builder *b, nir_def *rec, nir_def *stride)
{
   nir_def *entries = nir_load_global(
      b, 1, 64,
      nir_iadd_imm(b, rec, offsetof(struct libagx_task_record, entries)),
      .align_mul = 8, .access = ACCESS_NON_WRITEABLE);
   nir_def *groups = nir_load_global(
      b, 2, 32,
      nir_iadd_imm(b, rec, offsetof(struct libagx_task_record, dispatch)),
      .align_mul = 8, .access = ACCESS_NON_WRITEABLE);
   nir_def *wg = nir_load_workgroup_id(b);
   nir_def *task = nir_iadd(
      b, nir_channel(b, wg, 0),
      nir_imul(b, nir_channel(b, groups, 0),
               nir_iadd(b, nir_channel(b, wg, 1),
                        nir_imul(b, nir_channel(b, groups, 1),
                                 nir_channel(b, wg, 2)))));
   return nir_iadd(b, entries,
                   nir_imul(b, nir_u2u64(b, task), nir_u2u64(b, stride)));
}

static nir_shader *
build_predicated_mesh_object(enum agx_chip chip)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_TASK, &agx_nir_options, "gallium predicated mesh object");
   b.shader->info.io_lowered = true;
   b.shader->info.internal = true;
   b.shader->info.workgroup_size[0] = 3;
   b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;

   nir_def *params = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *grid = nir_load_global_constant(&b, 1, 64, params, .align_mul = 8);
   nir_def *count = nir_load_global_constant(
      &b, 1, 64, nir_iadd_imm(&b, params, 8), .align_mul = 8);
   nir_def *predicate = nir_load_global_constant(
      &b, 1, 64, nir_iadd_imm(&b, params, 16), .align_mul = 8);

   nir_variable *enabled = nir_local_variable_create(
      nir_shader_get_entrypoint(b.shader), glsl_bool_type(), "enabled");
   nir_store_var(&b, enabled, nir_imm_true(&b), 1);

   nir_push_if(&b, nir_ine_imm(&b, count, 0));
   {
      nir_def *limit =
         nir_load_global_constant(&b, 1, 32, count, .align_mul = 4);
      nir_def *draw_id = nir_load_global_constant(
         &b, 1, 32, nir_iadd_imm(&b, params, 24), .align_mul = 4);
      nir_store_var(&b, enabled, nir_ult(&b, draw_id, limit), 1);
   }
   nir_pop_if(&b, NULL);

   nir_push_if(&b, nir_ine_imm(&b, predicate, 0));
   {
      nir_def *value =
         nir_load_global_constant(&b, 1, 32, predicate, .align_mul = 4);
      nir_def *invert = nir_load_global_constant(
         &b, 1, 32, nir_iadd_imm(&b, params, 28), .align_mul = 4);
      nir_def *pass =
         nir_ixor(&b, nir_ine_imm(&b, value, 0), nir_ine_imm(&b, invert, 0));
      nir_store_var(&b, enabled, nir_iand(&b, pass, nir_load_var(&b, enabled)),
                    1);
   }
   nir_pop_if(&b, NULL);

   nir_def *lane = nir_load_local_invocation_index(&b);
   if (agx_chip_gen1_mesh(chip)) {
      nir_variable *out_val = nir_local_variable_create(
         nir_shader_get_entrypoint(b.shader), glsl_uint_type(), "value");
      nir_store_var(&b, out_val, nir_imm_int(&b, 0), 1);
      nir_push_if(&b, nir_load_var(&b, enabled))->control =
         nir_selection_control_dont_flatten;
      {
         nir_def *g =
            nir_load_global_constant(&b, 3, 32, grid, .align_mul = 4);
         nir_def *launch = nir_load_global_constant(
            &b, 1, 32, nir_iadd_imm(&b, params, 32), .align_mul = 4);
         nir_def *x = nir_channel(&b, g, 0);
         nir_def *gy = nir_channel(&b, g, 1), *gz = nir_channel(&b, g, 2);
         nir_def *rows = nir_imul(&b, gy, gz);
         nir_push_if(&b, mesh_launch_whole(&b, x, gy, gz))->control =
            nir_selection_control_dont_flatten;
         {
            nir_def *any =
               nir_iand(&b, nir_ieq_imm(&b, launch, 0),
                        nir_ine_imm(&b, nir_imul(&b, x, rows), 0));
            nir_def *wval = nir_bcsel(
               &b, nir_ieq_imm(&b, lane, 0), x,
               nir_bcsel(&b, nir_ieq_imm(&b, lane, 1), gy, gz));
            nir_store_var(&b, out_val,
                          nir_bcsel(&b, any, wval, nir_imm_int(&b, 0)), 1);
         }
         nir_push_else(&b, NULL);
         {
            struct agx_mesh_launch l =
               mesh_launch_shape(&b, x, rows, launch);
            nir_def *any = nir_ine_imm(&b, l.count, 0);
            nir_def *sval = nir_bcsel(
               &b, nir_ieq_imm(&b, lane, 0), x,
               nir_bcsel(&b, nir_ieq_imm(&b, lane, 1), l.y, l.z));
            nir_store_var(&b, out_val,
                          nir_bcsel(&b, any, sval, nir_imm_int(&b, 0)), 1);
         }
         nir_pop_if(&b, NULL);
      }
      nir_pop_if(&b, NULL);
      nir_store_object_childcount_agx(&b, nir_load_var(&b, out_val));
   } else {
      nir_def *value = nir_load_global_constant(
         &b, 1, 32,
         nir_iadd(&b, grid, nir_u2u64(&b, nir_imul_imm(&b, lane, 4))),
         .align_mul = 4);
      nir_store_object_childcount_agx(
         &b,
         nir_bcsel(&b, nir_load_var(&b, enabled), value, nir_imm_int(&b, 0)));
   }

   if (agx_chip_g17_m5(chip))
      agx_preprocess_nir_m5_chip(b.shader, chip);
   else
      agx_preprocess_nir_native(b.shader, chip);
   return b.shader;
}

static nir_shader *
build_sw_task_mesh_object(enum agx_chip chip)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_TASK, &agx_nir_options, "gallium sw task mesh object");
   b.shader->info.io_lowered = true;
   b.shader->info.internal = true;
   b.shader->info.workgroup_size[0] = 3;
   b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;

   nir_def *params = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *rec = nir_load_global_constant(&b, 1, 64, params, .align_mul = 8);
   nir_def *launch = nir_load_global_constant(
      &b, 1, 32, nir_iadd_imm(&b, params, 8), .align_mul = 4);
   nir_def *hdr = nir_load_global(&b, 2, 32, rec, .align_mul = 8);
   nir_def *max_children = nir_channel(&b, hdr, 0);
   nir_def *tasks = nir_channel(&b, hdr, 1);
   nir_def *lane = nir_load_local_invocation_index(&b);

   nir_variable *out_val = nir_local_variable_create(
      nir_shader_get_entrypoint(b.shader), glsl_uint_type(), "value");

   nir_push_if(&b, task_whole(&b, max_children, tasks))->control =
      nir_selection_control_dont_flatten;
   {
      nir_def *any =
         nir_iand(&b, nir_ieq_imm(&b, launch, 0),
                  nir_ine_imm(&b, nir_imul(&b, max_children, tasks), 0));
      nir_def *wval = nir_bcsel(
         &b, nir_ieq_imm(&b, lane, 0), max_children,
         nir_bcsel(&b, nir_ieq_imm(&b, lane, 1), tasks, nir_imm_int(&b, 1)));
      nir_store_var(&b, out_val,
                    nir_bcsel(&b, any, wval, nir_imm_int(&b, 0)), 1);
   }
   nir_push_else(&b, NULL);
   {
      struct agx_task_rows r = task_rows(&b, max_children, tasks, launch);
      nir_def *any = nir_ine_imm(&b, r.l.count, 0);
      nir_def *sval = nir_bcsel(
         &b, nir_ieq_imm(&b, lane, 0), r.x,
         nir_bcsel(&b, nir_ieq_imm(&b, lane, 1), r.l.y, r.l.z));
      nir_store_var(&b, out_val,
                    nir_bcsel(&b, any, sval, nir_imm_int(&b, 0)), 1);
   }
   nir_pop_if(&b, NULL);

   nir_store_object_childcount_agx(&b, nir_load_var(&b, out_val));
   agx_preprocess_nir_native(b.shader, chip);
   return b.shader;
}

nir_shader *
agx_mesh_build_m5_task_replay_nir(unsigned payload_size_B)
{
   const unsigned lanes = 32;
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_TASK, &agx_nir_options, "gallium m5 task replay");
   b.shader->info.io_lowered = true;
   b.shader->info.internal = true;
   b.shader->info.workgroup_size[0] = lanes;
   b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
   b.shader->info.task_payload_size = payload_size_B;

   nir_def *none = nir_imm_ivec3(&b, 0, 0, 0);
   nir_def *rec = task_record_addr(&b);
   static_assert(offsetof(struct libagx_task_record, stride_B) ==
                    offsetof(struct libagx_task_record, task_count) + 4,
                 "loaded together");
   nir_def *hdr = nir_load_global(
      &b, 2, 32,
      nir_iadd_imm(&b, rec, offsetof(struct libagx_task_record, task_count)),
      .align_mul = 4, .access = ACCESS_NON_WRITEABLE);
   nir_def *children;
   nir_push_if(&b, nir_ine_imm(&b, nir_channel(&b, hdr, 0), 0));
   {
      nir_def *entry = task_entry_addr(&b, rec, nir_channel(&b, hdr, 1));
      nir_def *lane = nir_load_local_invocation_index(&b);
      const unsigned vec4s = DIV_ROUND_UP(payload_size_B, 16);
      for (unsigned first = 0; first < vec4s; first += lanes) {
         nir_push_if(&b, nir_ult_imm(&b, lane, vec4s - first));
         {
            nir_def *offset =
               nir_imul_imm(&b, nir_iadd_imm(&b, lane, first), 16);
            nir_def *value = nir_load_global(
               &b, 4, 32,
               nir_iadd(&b, entry,
                        nir_u2u64(&b, nir_iadd_imm(
                                         &b, offset,
                                         LIBAGX_TASK_ENTRY_PAYLOAD_B))),
               .align_mul = 16, .access = ACCESS_NON_WRITEABLE);
            nir_store_task_payload(&b, value, offset, .align_mul = 16);
         }
         nir_pop_if(&b, NULL);
      }
      children = nir_load_global(&b, 3, 32, entry, .align_mul = 16,
                                 .access = ACCESS_NON_WRITEABLE);
   }
   nir_pop_if(&b, NULL);
   nir_launch_mesh_workgroups(&b, nir_if_phi(&b, children, none));
   return b.shader;
}

static bool
ensure_screen_mesh_objects(struct agx_screen *screen, bool need_sw_task)
{
   struct agx_mesh_screen *m = &screen->mesh;
   struct agx_device *dev = &screen->dev;

   simple_mtx_lock(&m->lock);

   if (!m->launch_indices && agx_chip_gen1_mesh(dev->chip)) {
      struct agx_bo *bo =
         agx_bo_create(dev, AGX_MESH_LAUNCHES_MAX * 2 * sizeof(uint32_t), 0,
                       AGX_BO_WRITEBACK, "Mesh launch indices");
      if (!bo) {
         simple_mtx_unlock(&m->lock);
         return false;
      }
      uint32_t *dst = agx_bo_map(bo);
      for (uint32_t i = 0; i < AGX_MESH_LAUNCHES_MAX; ++i) {
         dst[i * 2] = i;
         dst[i * 2 + 1] = 0;
      }
      agx_bo_sync_for_device(bo, 0, bo->size);
      m->launch_indices = bo;
   }

   if (!m->predicated_object) {
      nir_shader *nir = build_predicated_mesh_object(dev->chip);
      struct agx_compiled_shader *cs =
         agx_mesh_compile_internal_object(dev, nir);
      ralloc_free(nir);
      if (!cs || cs->failed) {
         agx_mesh_delete_compiled(dev, cs, NULL);
         simple_mtx_unlock(&m->lock);
         return false;
      }
      struct agx_linked_shader *linked = agx_mesh_link_program(dev, cs);
      if (!linked) {
         agx_mesh_delete_compiled(dev, cs, NULL);
         simple_mtx_unlock(&m->lock);
         return false;
      }
      m->predicated_object = cs;
      m->predicated_object_linked = linked;
   }

   if (need_sw_task && !m->sw_task_object && agx_chip_gen1_mesh(dev->chip)) {
      nir_shader *nir = build_sw_task_mesh_object(dev->chip);
      struct agx_compiled_shader *cs =
         agx_mesh_compile_internal_object(dev, nir);
      ralloc_free(nir);
      if (!cs || cs->failed) {
         agx_mesh_delete_compiled(dev, cs, NULL);
         simple_mtx_unlock(&m->lock);
         return false;
      }
      struct agx_linked_shader *linked = agx_mesh_link_program(dev, cs);
      if (!linked) {
         agx_mesh_delete_compiled(dev, cs, NULL);
         simple_mtx_unlock(&m->lock);
         return false;
      }
      m->sw_task_object = cs;
      m->sw_task_object_linked = linked;
   }

   simple_mtx_unlock(&m->lock);
   return true;
}

static bool
shared_base_to_offset(nir_builder *b, nir_intrinsic_instr *intr,
                      UNUSED void *data)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_load_shared:
   case nir_intrinsic_store_shared:
   case nir_intrinsic_shared_atomic:
   case nir_intrinsic_shared_atomic_swap:
      break;
   default:
      return false;
   }
   const unsigned base = nir_intrinsic_base(intr);
   if (!base)
      return false;
   nir_src *offset = nir_get_io_offset_src(intr);
   b->cursor = nir_before_instr(&intr->instr);
   nir_src_rewrite(offset, nir_iadd_imm(b, offset->ssa, base));
   nir_intrinsic_set_base(intr, 0);
   return true;
}

struct agx_task_kernel_state {
   nir_def *rec;
   nir_def *entry;
   nir_def *mesh_threads;
};

static bool
task_kernel_rewrite(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const struct agx_task_kernel_state *k = data;
   b->cursor = nir_before_instr(&intr->instr);
   switch (intr->intrinsic) {
   case nir_intrinsic_barrier: {
      const nir_variable_mode modes = nir_intrinsic_memory_modes(intr);
      if (!(modes & nir_var_mem_task_payload))
         return false;
      nir_intrinsic_set_memory_modes(
         intr, (modes & ~nir_var_mem_task_payload) | nir_var_mem_global);
      return true;
   }
   case nir_intrinsic_load_task_payload:
   case nir_intrinsic_store_task_payload: {
      const bool store = intr->intrinsic == nir_intrinsic_store_task_payload;
      nir_def *offset = intr->src[store ? 1 : 0].ssa;
      nir_def *addr = nir_iadd(
         b, k->entry,
         nir_u2u64(b, nir_iadd_imm(b, offset, LIBAGX_TASK_ENTRY_PAYLOAD_B +
                                                  nir_intrinsic_base(intr))));
      if (store) {
         nir_store_global(b, intr->src[0].ssa, addr,
                          .write_mask = nir_intrinsic_write_mask(intr),
                          .align_mul = nir_intrinsic_align_mul(intr),
                          .align_offset = nir_intrinsic_align_offset(intr));
         nir_instr_remove(&intr->instr);
      } else {
         nir_def_replace(
            &intr->def,
            nir_load_global(b, intr->def.num_components, intr->def.bit_size,
                            addr, .align_mul = nir_intrinsic_align_mul(intr),
                            .align_offset = nir_intrinsic_align_offset(intr)));
      }
      return true;
   }
   case nir_intrinsic_launch_mesh_workgroups: {
      nir_def *grid = intr->src[0].ssa;
      nir_push_if(b, nir_ieq_imm(b, nir_load_local_invocation_index(b), 0));
      {
         nir_store_global(b, nir_pad_vector_imm_int(b, grid, 0, 4), k->entry,
                          .write_mask = 0xf, .align_mul = 16);
         nir_def *count = nir_imul(
            b, nir_imul(b, nir_channel(b, grid, 0), nir_channel(b, grid, 1)),
            nir_channel(b, grid, 2));
         nir_global_atomic(b, 32, k->rec, count,
                           .atomic_op = nir_atomic_op_umax);
         nir_def *flags = mesh_root_load(
            b, 32, offsetof(struct agx_draw_uniforms, mesh_stat_flags));
         nir_push_if(b,
                     nir_ine_imm(
                        b, nir_iand_imm(b, flags, AGX_MESH_STAT_MS_INVOCATIONS),
                        0));
         {
            nir_def *addr = nir_load_stat_query_address_poly(
               b, .base = PIPE_STAT_QUERY_MS_INVOCATIONS);
            nir_def *delta = nir_imul(b, count, k->mesh_threads);
            nir_def *low = nir_global_atomic(b, 32, addr, delta,
                                             .atomic_op = nir_atomic_op_iadd);
            nir_push_if(b, nir_ult(b, nir_iadd(b, low, delta), low));
            nir_global_atomic(b, 32, nir_iadd_imm(b, addr, 4),
                              nir_imm_int(b, 1),
                              .atomic_op = nir_atomic_op_iadd);
            nir_pop_if(b, NULL);
         }
         nir_pop_if(b, NULL);
      }
      nir_pop_if(b, NULL);
      nir_instr_remove(&intr->instr);
      return true;
   }
   default:
      return false;
   }
}

static void
lower_sw_task_kernel(nir_shader *nir)
{
   agx_nir_rematerialize_handles_in_use_blocks(nir_shader_get_entrypoint(nir));
   NIR_PASS(_, nir, nir_lower_task_shader,
            (nir_lower_task_shader_options){
               .payload_to_shared_for_atomics = true,
               .payload_to_shared_for_small_types = true,
            });
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, shared_base_to_offset,
            nir_metadata_control_flow, NULL);

   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_builder b = nir_builder_at(nir_before_impl(impl));
   struct agx_task_kernel_state k = {.rec = task_record_addr(&b)};
   nir_def *hdr = nir_load_global(
      &b, 2, 32,
      nir_iadd_imm(&b, k.rec, offsetof(struct libagx_task_record, stride_B)),
      .align_mul = 8, .access = ACCESS_NON_WRITEABLE);
   k.mesh_threads = nir_channel(&b, hdr, 1);
   k.entry = task_entry_addr(&b, k.rec, nir_channel(&b, hdr, 0));

   nir_def *lane0 = nir_ieq_imm(&b, nir_load_local_invocation_index(&b), 0);
   nir_push_if(&b, lane0);
   {
      nir_store_global(&b, nir_imm_ivec4(&b, 0, 0, 0, 0), k.entry,
                       .write_mask = 0xf, .align_mul = 16);
      nir_def *flags = mesh_root_load(
         &b, 32, offsetof(struct agx_draw_uniforms, mesh_stat_flags));
      nir_push_if(
         &b,
         nir_ine_imm(&b, nir_iand_imm(&b, flags, AGX_MESH_STAT_TS_INVOCATIONS),
                     0));
      {
         const unsigned threads = nir->info.workgroup_size[0] *
                                  nir->info.workgroup_size[1] *
                                  nir->info.workgroup_size[2];
         nir_def *addr = nir_load_stat_query_address_poly(
            &b, .base = PIPE_STAT_QUERY_TS_INVOCATIONS);
         nir_def *low = nir_global_atomic(&b, 32, addr,
                                          nir_imm_int(&b, threads),
                                          .atomic_op = nir_atomic_op_iadd);
         nir_push_if(&b, nir_ugt_imm(&b, low, UINT32_MAX - threads));
         nir_global_atomic(&b, 32, nir_iadd_imm(&b, addr, 4),
                           nir_imm_int(&b, 1),
                           .atomic_op = nir_atomic_op_iadd);
         nir_pop_if(&b, NULL);
      }
      nir_pop_if(&b, NULL);
   }
   nir_pop_if(&b, NULL);
   nir_progress(true, impl, nir_metadata_none);

   NIR_PASS(_, nir, nir_shader_intrinsics_pass, task_kernel_rewrite,
            nir_metadata_none, &k);
   NIR_PASS(_, nir, nir_remove_dead_variables, nir_var_mem_task_payload, NULL);

   nir->info.stage = MESA_SHADER_COMPUTE;
   memset(&nir->info.cs, 0, sizeof(nir->info.cs));
}

static void
lower_m5_task_predicate(nir_shader *nir)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_builder b = nir_builder_at(nir_before_impl(impl));
   nir_def *flag = task_record_addr(&b);
   nir_push_if(&b, nir_ine_imm(&b, flag, 0));
   {
      nir_def *execute = nir_load_global(&b, 1, 32, flag, .align_mul = 4);
      nir_push_if(&b, nir_ieq_imm(&b, execute, 0));
      {
         nir_launch_mesh_workgroups(&b, nir_imm_ivec3(&b, 0, 0, 0));
         nir_jump(&b, nir_jump_halt);
      }
      nir_pop_if(&b, NULL);
   }
   nir_pop_if(&b, NULL);
   nir_progress(true, impl, nir_metadata_none);
}

bool
agx_mesh_lower_task(struct agx_device *dev, nir_shader *nir,
                    const struct asahi_ts_shader_key *key,
                    struct agx_mesh_shader_info *info)
{
   NIR_PASS(_, nir, nir_lower_vars_to_explicit_types, nir_var_mem_shared,
            shared_var_info);
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_shared,
            nir_address_format_32bit_offset);
   NIR_PASS(_, nir, nir_lower_vars_to_explicit_types, nir_var_mem_task_payload,
            shared_var_info);
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_task_payload,
            nir_address_format_32bit_offset);

   for (unsigned i = 0; i < 3; ++i)
      info->local_size[i] = nir->info.workgroup_size[i];
   info->reads_num_workgroups =
      nir_reads_intrinsic(nir, nir_intrinsic_load_num_workgroups);
   info->reads_draw_id = nir_reads_intrinsic(nir, nir_intrinsic_load_draw_id);
   info->payload_size_B =
      LIBAGX_TASK_ENTRY_PAYLOAD_B + ALIGN_POT(nir->info.task_payload_size, 16);

   if (agx_chip_gen1_mesh(dev->chip)) {
      info->m5_hw_task = false;
      info->m5_task_replay = false;
      lower_sw_task_kernel(nir);
      return true;
   }

   if (agx_chip_g17_m5(dev->chip)) {
      const bool replay = key->m5_task_replay || nir->info.writes_memory;
      info->m5_task_replay = replay;
      info->m5_hw_task = !replay;
      if (replay) {
         lower_sw_task_kernel(nir);
         return true;
      }

      const unsigned max_payload_B = AGX_VDM_M5_MESH_MAX_TASK_PAYLOAD_BYTES;
      lower_m5_task_predicate(nir);
      return agx_nir_lower_m5_task(nir, max_payload_B, !key->m5_no_grid_record);
   }

   return false;
}

static bool
mesh_default_counts(nir_shader *nir)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic ==
                nir_intrinsic_set_vertex_and_primitive_count)
            return false;
      }
   }
   nir_builder b = nir_builder_at(nir_before_impl(impl));
   nir_set_vertex_and_primitive_count(&b, nir_imm_int(&b, 0),
                                      nir_imm_int(&b, 0),
                                      nir_undef(&b, 1, 32));
   return nir_progress(true, impl, nir_metadata_control_flow);
}

static bool
mesh_default_point_size(nir_builder *b, nir_intrinsic_instr *intr,
                        UNUSED void *data)
{
   if (intr->intrinsic != nir_intrinsic_store_per_vertex_output)
      return false;
   if (nir_intrinsic_io_semantics(intr).location != VARYING_SLOT_POS)
      return false;

   b->cursor = nir_after_instr(&intr->instr);
   nir_def *psiz = nir_load_fixed_point_size_agx(b);
   /* If fixed_point_size == 0.0 (point_size_per_vertex enabled without a
    * shader write), fall back to 1.0f. */
   psiz = nir_bcsel(b, nir_feq_imm(b, psiz, 0.0f), nir_imm_float(b, 1.0f),
                    psiz);
   nir_store_per_vertex_output(
      b, psiz, intr->src[1].ssa, nir_imm_int(b, 0), .write_mask = 1,
      .src_type = nir_type_float32,
      .io_semantics = {.location = VARYING_SLOT_PSIZ, .num_slots = 1});
   b->shader->info.outputs_written |= VARYING_BIT_PSIZ;
   return true;
}

static bool
kill_mesh_triangle_psiz_write(nir_builder *b, nir_intrinsic_instr *intr,
                              UNUSED void *data)
{
   if (intr->intrinsic != nir_intrinsic_store_per_vertex_output)
      return false;
   if (nir_intrinsic_io_semantics(intr).location != VARYING_SLOT_PSIZ)
      return false;
   nir_instr_remove(&intr->instr);
   return true;
}

static bool
mesh_task_rewrite(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   nir_def **decoded = data;
   nir_def *id = decoded[0], *grid = decoded[1], *payload = decoded[2];
   b->cursor = nir_before_instr(&intr->instr);
   switch (intr->intrinsic) {
   case nir_intrinsic_load_workgroup_id:
      if (&intr->def == decoded[3])
         return false;
      nir_def_replace(&intr->def, nir_u2uN(b, id, intr->def.bit_size));
      return true;
   case nir_intrinsic_load_num_workgroups:
      if (!grid || &intr->def == decoded[4])
         return false;
      nir_def_replace(&intr->def, nir_u2uN(b, grid, intr->def.bit_size));
      return true;
   case nir_intrinsic_load_global_invocation_id: {
      const uint16_t *size = b->shader->info.workgroup_size;
      nir_def *global = nir_iadd(
         b, nir_imul(b, id, nir_imm_ivec3(b, size[0], size[1], size[2])),
         nir_load_local_invocation_id(b));
      nir_def_replace(&intr->def, nir_u2uN(b, global, intr->def.bit_size));
      return true;
   }
   case nir_intrinsic_load_task_payload: {
      if (!payload)
         return false;
      nir_def *addr = nir_iadd(
         b, payload,
         nir_u2u64(b, nir_iadd_imm(b, intr->src[0].ssa,
                                   nir_intrinsic_base(intr))));
      nir_def_replace(
         &intr->def,
         nir_load_global(b, intr->def.num_components, intr->def.bit_size, addr,
                         .align_mul = nir_intrinsic_align_mul(intr),
                         .align_offset = nir_intrinsic_align_offset(intr),
                         .access = ACCESS_NON_WRITEABLE));
      return true;
   }
   default:
      return false;
   }
}

static void
g17p_mesh_rows(nir_shader *nir)
{
   NIR_PASS(_, nir, mesh_default_counts);

   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_cf_list body;
   nir_cf_extract(&body, nir_before_impl(impl), nir_after_impl(impl));
   nir_builder b = nir_builder_at(nir_before_impl(impl));
   nir_def *wg = nir_load_workgroup_id(&b);
   nir_def *valid_whole = nir_imm_true(&b);

   nir_def *recorded_whole =
      mesh_root_load(&b, 32, offsetof(struct agx_draw_uniforms, mesh_whole));
   nir_push_if(&b, nir_ine_imm(&b, recorded_whole, 0))->control =
      nir_selection_control_dont_flatten;
   nir_push_else(&b, NULL);
   nir_def *grid = nir_load_num_workgroups(&b);
   nir_push_if(&b, mesh_launch_whole(&b, nir_channel(&b, grid, 0),
                                     nir_channel(&b, grid, 1),
                                     nir_channel(&b, grid, 2)))->control =
      nir_selection_control_dont_flatten;
   nir_push_else(&b, NULL);
   nir_def *gy = nir_umax(&b, nir_channel(&b, grid, 1), nir_imm_int(&b, 1));
   struct agx_mesh_launch l = mesh_launch_shape(
      &b, nir_channel(&b, grid, 0),
      nir_imul(&b, nir_channel(&b, grid, 1), nir_channel(&b, grid, 2)),
      mesh_launch_index(&b));
   nir_def *launch_row = mesh_launch_row(&b, wg, &l);
   nir_def *row = nir_iadd(&b, l.first, launch_row);
   nir_def *z = nir_udiv(&b, row, gy);
   nir_def *id_rows = nir_vec3(&b, nir_channel(&b, wg, 0),
                               nir_isub(&b, row, nir_imul(&b, z, gy)), z);
   nir_def *valid_rows = nir_ult(&b, launch_row, l.count);
   nir_pop_if(&b, NULL);
   nir_def *id_tested = nir_if_phi(&b, wg, id_rows);
   nir_def *valid_tested = nir_if_phi(&b, valid_whole, valid_rows);
   nir_pop_if(&b, NULL);
   nir_def *id = nir_if_phi(&b, wg, id_tested);
   nir_def *valid = nir_if_phi(&b, valid_whole, valid_tested);

   nir_push_if(&b, valid);
   b.cursor = nir_cf_reinsert(&body, b.cursor);
   nir_push_else(&b, NULL);
   nir_set_vertex_and_primitive_count(&b, nir_imm_int(&b, 0),
                                      nir_imm_int(&b, 0),
                                      nir_undef(&b, 1, 32));
   nir_pop_if(&b, NULL);
   nir_progress(true, impl, nir_metadata_none);

   nir_def *decoded[6] = {id, NULL, NULL, wg, grid, NULL};
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, mesh_task_rewrite,
            nir_metadata_control_flow, decoded);
}

static void
g17p_mesh_task_record(nir_shader *nir)
{
   NIR_PASS(_, nir, mesh_default_counts);

   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_cf_list body;
   nir_cf_extract(&body, nir_before_impl(impl), nir_after_impl(impl));
   nir_builder b = nir_builder_at(nir_before_impl(impl));

   nir_def *rec = task_record_addr(&b);
   nir_def *hdr =
      nir_load_global(&b, 3, 32, rec, .align_mul = 16,
                      .access = ACCESS_NON_WRITEABLE);
   nir_def *entries = nir_load_global(
      &b, 1, 64,
      nir_iadd_imm(&b, rec, offsetof(struct libagx_task_record, entries)),
      .align_mul = 8, .access = ACCESS_NON_WRITEABLE);
   nir_def *max_children = nir_channel(&b, hdr, 0);
   nir_def *tasks = nir_channel(&b, hdr, 1);
   nir_def *stride = nir_channel(&b, hdr, 2);

   nir_def *wg = nir_load_workgroup_id(&b);
   nir_def *true_ = nir_imm_true(&b);
   nir_def *wg_x = nir_channel(&b, wg, 0), *wg_y = nir_channel(&b, wg, 1);
   nir_push_if(&b, task_whole(&b, max_children, tasks))->control =
      nir_selection_control_dont_flatten;
   nir_push_else(&b, NULL);
   struct agx_task_rows r =
      task_rows(&b, max_children, tasks, mesh_launch_index(&b));
   nir_def *launch_row = mesh_launch_row(&b, wg, &r.l);
   nir_def *global_row = nir_iadd(&b, r.l.first, launch_row);
   nir_def *task_id_rows = nir_udiv(&b, global_row, r.task_rows);
   nir_def *row =
      nir_isub(&b, global_row, nir_imul(&b, task_id_rows, r.task_rows));
   nir_def *child_rows =
      nir_iadd(&b, nir_channel(&b, wg, 0), nir_imul(&b, row, r.x));
   nir_def *row_ok = nir_ult(&b, launch_row, r.l.count);
   nir_pop_if(&b, NULL);
   nir_def *task = nir_if_phi(&b, wg_y, task_id_rows);
   nir_def *child = nir_if_phi(&b, wg_x, child_rows);
   nir_def *in_launch = nir_if_phi(&b, true_, row_ok);
   nir_def *task_ok = nir_ult(&b, task, tasks);
   nir_def *entry = nir_iadd(
      &b, entries,
      nir_umul_2x32_64(&b, nir_bcsel(&b, task_ok, task, nir_imm_int(&b, 0)),
                       stride));
   nir_def *grid =
      nir_load_global(&b, 3, 32, entry, .align_mul = 16,
                      .access = ACCESS_NON_WRITEABLE);
   grid = nir_bcsel(&b, task_ok, grid, nir_imm_ivec3(&b, 0, 0, 0));
   nir_def *gx = nir_channel(&b, grid, 0), *gy = nir_channel(&b, grid, 1);
   nir_def *count =
      nir_imul(&b, nir_imul(&b, gx, gy), nir_channel(&b, grid, 2));
   nir_def *valid = nir_iand(&b, nir_ult(&b, child, count), in_launch);

   nir_def *id_row = nir_vec3(&b, child, nir_imm_int(&b, 0), nir_imm_int(&b, 0));
   nir_push_if(&b, nir_iand(&b, nir_ule_imm(&b, gy, 1),
                            nir_ule_imm(&b, nir_channel(&b, grid, 2), 1)))
      ->control = nir_selection_control_dont_flatten;
   nir_push_else(&b, NULL);
   gx = nir_umax(&b, gx, nir_imm_int(&b, 1));
   gy = nir_umax(&b, gy, nir_imm_int(&b, 1));
   nir_def *rest = nir_udiv(&b, child, gx);
   nir_def *id_grid =
      nir_vec3(&b, nir_isub(&b, child, nir_imul(&b, rest, gx)),
               nir_umod(&b, rest, gy), nir_udiv(&b, rest, gy));
   nir_pop_if(&b, NULL);
   nir_def *id = nir_if_phi(&b, id_row, id_grid);
   nir_def *payload = nir_iadd_imm(&b, entry, LIBAGX_TASK_ENTRY_PAYLOAD_B);

   nir_push_if(&b, valid);
   b.cursor = nir_cf_reinsert(&body, b.cursor);
   nir_push_else(&b, NULL);
   nir_set_vertex_and_primitive_count(&b, nir_imm_int(&b, 0),
                                      nir_imm_int(&b, 0),
                                      nir_undef(&b, 1, 32));
   nir_pop_if(&b, NULL);
   nir_progress(true, impl, nir_metadata_none);

   nir_def *decoded[6] = {id, grid, payload, wg, NULL, NULL};
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, mesh_task_rewrite,
            nir_metadata_control_flow, decoded);
   NIR_PASS(_, nir, nir_remove_dead_variables, nir_var_mem_task_payload, NULL);
}

static bool
lower_mesh_queries(nir_shader *nir, bool invocations)
{
   if (nir->info.stage != MESA_SHADER_MESH)
      return false;

   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_builder b = nir_builder_at(nir_before_impl(impl));
   const unsigned threads = nir->info.workgroup_size[0] *
                            nir->info.workgroup_size[1] *
                            nir->info.workgroup_size[2];

   if (invocations) {
      nir_def *flags = mesh_root_load(
         &b, 32, offsetof(struct agx_draw_uniforms, mesh_stat_flags));
      nir_def *first = nir_ieq_imm(&b, nir_load_local_invocation_index(&b), 0);
      nir_push_if(
         &b,
         nir_iand(&b, first,
                  nir_ine_imm(&b,
                              nir_iand_imm(&b, flags,
                                           AGX_MESH_STAT_MS_INVOCATIONS),
                              0)));
      {
         nir_def *addr = nir_load_stat_query_address_poly(
            &b, .base = PIPE_STAT_QUERY_MS_INVOCATIONS);
         nir_def *low = nir_global_atomic(&b, 32, addr,
                                          nir_imm_int(&b, threads),
                                          .atomic_op = nir_atomic_op_iadd);
         nir_push_if(&b, nir_ugt_imm(&b, low, UINT32_MAX - threads));
         nir_global_atomic(&b, 32, nir_iadd_imm(&b, addr, 4),
                           nir_imm_int(&b, 1),
                           .atomic_op = nir_atomic_op_iadd);
         nir_pop_if(&b, NULL);
      }
      nir_pop_if(&b, NULL);
   }

   struct util_dynarray sites;
   util_dynarray_init(&sites, NULL);
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic ||
             nir_instr_as_intrinsic(instr)->intrinsic !=
                nir_intrinsic_set_vertex_and_primitive_count)
            continue;
         nir_intrinsic_instr *counts = nir_instr_as_intrinsic(instr);
         if (!nir_src_is_const(counts->src[1]) ||
             nir_src_as_uint(counts->src[1]) != 0)
            util_dynarray_append(&sites, counts);
      }
   }

   util_dynarray_foreach(&sites, nir_intrinsic_instr *, site) {
      nir_intrinsic_instr *counts = *site;
      b.cursor = nir_after_instr(&counts->instr);
      nir_def *query = mesh_root_load(
         &b, 64, offsetof(struct agx_draw_uniforms, mesh_prims_query));
      nir_def *lane0 = nir_ieq_imm(&b, nir_load_local_invocation_index(&b), 0);
      nir_push_if(&b, nir_iand(&b, lane0, nir_ine_imm(&b, query, 0)));
      {
         nir_def *delta = nir_u2u32(&b, counts->src[1].ssa);
         nir_def *low = nir_global_atomic(&b, 32, query, delta,
                                          .atomic_op = nir_atomic_op_iadd);
         nir_push_if(&b, nir_ult(&b, nir_iadd(&b, low, delta), low));
         nir_global_atomic(&b, 32, nir_iadd_imm(&b, query, 4),
                           nir_imm_int(&b, 1),
                           .atomic_op = nir_atomic_op_iadd);
         nir_pop_if(&b, NULL);
      }
      nir_pop_if(&b, NULL);
   }
   util_dynarray_fini(&sites);

   return nir_progress(true, impl, nir_metadata_none);
}

bool
agx_mesh_lower_mesh(struct agx_screen *screen, nir_shader *nir,
                    const struct asahi_ms_shader_key *key,
                    struct agx_unlinked_uvs_layout *uvs,
                    struct agx_mesh_shader_info *info)
{
   struct agx_device *dev = &screen->dev;
   const bool m5_mesh = agx_chip_g17_m5(dev->chip);
   const bool gen1_mesh = agx_chip_gen1_mesh(dev->chip);
   if (!gen1_mesh && !m5_mesh)
      return false;

   NIR_PASS(_, nir, nir_lower_vars_to_explicit_types, nir_var_mem_shared,
            shared_var_info);
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_shared,
            nir_address_format_32bit_offset);
   if (key->has_task) {
      NIR_PASS(_, nir, nir_lower_vars_to_explicit_types,
               nir_var_mem_task_payload, shared_var_info);
      NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_task_payload,
               nir_address_format_32bit_offset);
   }

   info->reads_num_workgroups =
      nir_reads_intrinsic(nir, nir_intrinsic_load_num_workgroups);
   info->reads_draw_id = nir_reads_intrinsic(nir, nir_intrinsic_load_draw_id);
   info->has_task = key->has_task;
   info->max_vertices = nir->info.mesh.max_vertices_out;
   info->max_primitives = nir->info.mesh.max_primitives_out;
   info->prim = nir->info.mesh.primitive_type;
   for (unsigned i = 0; i < 3; ++i)
      info->local_size[i] = nir->info.workgroup_size[i];

   const bool sw_task = gen1_mesh && key->has_task;
   NIR_PASS(_, nir, lower_mesh_queries, !sw_task);

   if (gen1_mesh) {
      if (key->has_task)
         g17p_mesh_task_record(nir);
      else
         g17p_mesh_rows(nir);
   } else if (m5_mesh && key->has_task && info->reads_num_workgroups) {
      NIR_PASS(_, nir, agx_nir_lower_m5_mesh_task_record);
   }

   if (nir->info.mesh.primitive_type == MESA_PRIM_POINTS &&
       !(nir->info.outputs_written & VARYING_BIT_PSIZ)) {
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, mesh_default_point_size,
               nir_metadata_control_flow, NULL);
   }
   if (nir->info.mesh.primitive_type == MESA_PRIM_TRIANGLES &&
       !(nir->info.outputs_read & VARYING_BIT_PSIZ)) {
      NIR_PASS(_, nir, nir_shader_intrinsics_pass,
               kill_mesh_triangle_psiz_write, nir_metadata_control_flow, NULL);
   }

   NIR_PASS(_, nir, nir_opt_constant_folding);
   NIR_PASS(_, nir, agx_nir_lower_position_inf);

   if (m5_mesh) {
      NIR_PASS(_, nir, nir_lower_io_to_scalar, nir_var_shader_out, NULL, NULL);
      NIR_PASS(_, nir, agx_nir_lower_cull_distance_vs);
   }
   NIR_PASS(_, nir, agx_nir_separate_cull_distances);

   struct agx_m5_mesh_varyings varyings = {0};
   bool layout_ok = m5_mesh ? agx_m5_mesh_gather_varyings(nir, &varyings)
                            : agx_gen1_mesh_gather_varyings(nir, &varyings, 0);
   varyings.clip_m1_1 = key->clip_m1_1;
   if (key->viewport_remap)
      varyings.viewport_remap_root_B =
         offsetof(struct agx_draw_uniforms, viewport_remap);
   if (dev->params.max_mesh_workgroups)
      varyings.spill_root_B = offsetof(struct agx_draw_uniforms, mesh_spill);

   nir_builder layout = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "gallium mesh raster interface");
   layout.shader->info.io_lowered = true;
   if (m5_mesh) {
      layout.shader->info.clip_distance_array_size =
         nir->info.clip_distance_array_size;
      layout.shader->info.cull_distance_array_size =
         nir->info.cull_distance_array_size;
   }
   layout.shader->info.outputs_written = VARYING_BIT_POS;
   nir_store_output(&layout, nir_undef(&layout, 4, 32), nir_imm_int(&layout, 0),
                    .write_mask = 15,
                    .io_semantics = {.location = VARYING_SLOT_POS,
                                     .num_slots = 1});

   if (layout_ok && !m5_mesh && varyings.lv) {
      layout.shader->info.outputs_written |= VARYING_BIT_LAYER;
      nir_store_output(&layout, nir_undef(&layout, 1, 32),
                       nir_imm_int(&layout, 0), .write_mask = 1,
                       .src_type = nir_type_uint32,
                       .io_semantics = {.location = VARYING_SLOT_LAYER,
                                        .num_slots = 1});
   }
   if (layout_ok && !m5_mesh) {
      layout.shader->info.clip_distance_array_size = varyings.clip_count;
      for (unsigned slot = VARYING_SLOT_CLIP_DIST0;
           slot <= VARYING_SLOT_CULL_DIST1; ++slot) {
         const unsigned n = varyings.components[slot];
         if (!n)
            continue;
         layout.shader->info.outputs_written |= BITFIELD64_BIT(slot);
         nir_store_output(&layout, nir_undef(&layout, n, 32),
                          nir_imm_int(&layout, 0),
                          .write_mask = BITFIELD_MASK(n),
                          .src_type = nir_type_float32,
                          .io_semantics = {.location = slot, .num_slots = 1});
      }
   }
   if (layout_ok && !m5_mesh && varyings.components[VARYING_SLOT_PSIZ]) {
      layout.shader->info.outputs_written |= VARYING_BIT_PSIZ;
      nir_store_output(&layout, nir_undef(&layout, 1, 32),
                       nir_imm_int(&layout, 0), .write_mask = 1,
                       .src_type = nir_type_float32,
                       .io_semantics = {.location = VARYING_SLOT_PSIZ,
                                        .num_slots = 1});
   }
   for (unsigned slot = m5_mesh ? 0 : VARYING_SLOT_VAR0; layout_ok && slot < 64;
        ++slot) {
      const unsigned n = varyings.components[slot];
      if (!n)
         continue;
      layout.shader->info.outputs_written |= BITFIELD64_BIT(slot);
      nir_store_output(&layout, nir_undef(&layout, n, 32),
                       nir_imm_int(&layout, 0), .write_mask = BITFIELD_MASK(n),
                       .src_type = nir_type_float32,
                       .io_semantics = {.location = slot, .num_slots = 1});
   }
   if (layout_ok && varyings.primitive_stride_B) {
      const unsigned page_words =
         varyings.components[AGX_MESH_PRIMITIVE_PAGE_SLOT];
      layout.shader->info.outputs_written |=
         BITFIELD64_BIT(AGX_MESH_PRIMITIVE_PAGE_SLOT);
      nir_store_output(
         &layout, nir_undef(&layout, page_words, 32), nir_imm_int(&layout, 0),
         .write_mask = BITFIELD_MASK(page_words), .src_type = nir_type_uint32,
         .io_semantics = {.location = AGX_MESH_PRIMITIVE_PAGE_SLOT,
                          .num_slots = 1});
   }

   agx_nir_lower_uvs(layout.shader, uvs, m5_mesh && layout_ok && varyings.lv,
                     false, -1);
   uvs->mesh_primitive_page = varyings.primitive_stride_B != 0;
   info->primitive_stride_B = varyings.primitive_stride_B;
   info->per_primitive_outputs = 0;
   for (unsigned slot = 0; slot < 64; ++slot) {
      if (varyings.primitive_comps[slot])
         info->per_primitive_outputs |= BITFIELD64_BIT(slot);
   }
   if (!m5_mesh) {
      info->g17p_storage_B =
         varyings.primitive_stride_B * nir->info.mesh.max_primitives_out +
         varyings.vertex_words * 4 * nir->info.mesh.max_vertices_out;
      if (varyings.primitive_stride_B)
         info->prim_layout_id = agx_mesh_intern_prim_layout(screen, &varyings);
   }
   ralloc_free(layout.shader);

   if (layout_ok && varyings.dynamic && key->link_uvs) {
      struct agx_varyings_vs linked;
      agx_assign_uvs(&linked, uvs, key->flat_varyings, key->linear_varyings);
      for (unsigned slot = 0; slot < 64; ++slot) {
         if (varyings.components[slot] && slot != VARYING_SLOT_PSIZ)
            varyings.first[slot] = linked.slots[slot];
      }
      if (varyings.lv)
         varyings.lv_first = uvs->group_offs[UVS_LAYER_VIEWPORT];
      varyings.dynamic = false;
   }

   if (layout_ok && varyings.components[VARYING_SLOT_PSIZ])
      varyings.first[VARYING_SLOT_PSIZ] = uvs->group_offs[UVS_PSIZ];

   layout_ok &= varyings.size == uvs->size;
   layout_ok &= !varyings.clip_distance_count ||
                varyings.clip_distance_first == uvs->group_offs[UVS_CLIP_DIST];
   layout_ok &=
      !m5_mesh || !varyings.lv ||
      varyings.lv_first == uvs->group_offs[UVS_LAYER_VIEWPORT];

   if (!layout_ok)
      return false;

   if (m5_mesh) {
      if (!agx_nir_lower_m5_task_payload(
             nir, AGX_VDM_M5_MESH_MAX_TASK_PAYLOAD_BYTES,
             key->has_task ? AGX_M5_TASK_RECORD_PAYLOAD_BYTES : 0))
         return false;
      if (!agx_nir_lower_m5_mesh(nir, &varyings))
         return false;
   } else {
      if (!agx_nir_lower_gen1_task_payload_probe(nir))
         return false;
      if (!agx_nir_lower_gen1_mesh(nir, &varyings))
         return false;
   }

   info->spill_B = varyings.spill_B;
   info->max_vertices = nir->info.mesh.max_vertices_out;
   return true;
}

static bool
bind_mesh_spill(struct agx_batch *batch, uint32_t spill_B)
{
   if (!spill_B)
      return true;

   struct agx_device *dev = agx_device(batch->ctx->base.screen);
   if (spill_B > batch->uniforms.mesh_spill.stride_B) {
      const uint32_t slots = dev->params.max_mesh_workgroups;
      const uint32_t stride = align(spill_B, 64);
      const uint64_t size = (uint64_t)slots * (stride + 4);
      if (!slots || size > UINT32_MAX)
         return false;
      struct agx_ptr pool = agx_pool_alloc_aligned(&batch->pool, size, 64);
      if (!pool.cpu)
         return false;
      memset((uint8_t *)pool.cpu + (size_t)slots * stride, 0, 4 * slots);
      batch->uniforms.mesh_spill = (struct agx_mesh_spill_root){
         .pool = pool.gpu,
         .slots = slots,
         .stride_B = stride,
      };
   }
   return true;
}

static uint64_t
upload_task_record(struct agx_batch *batch,
                   const struct agx_compiled_shader *task,
                   uint32_t mesh_threads, const uint32_t *cpu_grid,
                   bool *pool_entries)
{
   struct libagx_task_record rec = {
      .stride_B = task->mesh.payload_size_B,
      .mesh_threads = mesh_threads,
   };
   const uint64_t tasks =
      cpu_grid ? (uint64_t)cpu_grid[0] * cpu_grid[1] * cpu_grid[2] : 0;
   /* Pool entries for direct draws up to 64 MiB; larger or indirect draws
    * allocate from the geometry heap in libagx_task_setup. */
   *pool_entries =
      cpu_grid && rec.stride_B > 0 && tasks <= (64u << 20) / rec.stride_B;
   if (*pool_entries) {
      if (tasks > 0) {
         struct agx_ptr entries =
            agx_pool_alloc_aligned(&batch->pool, tasks * rec.stride_B, 16);
         if (!entries.cpu)
            return 0;
         memset(entries.cpu, 0, tasks * rec.stride_B);
         rec.entries = entries.gpu;
      }
      rec.task_count = tasks;
      for (unsigned i = 0; i < 3; ++i)
         rec.dispatch[i] = cpu_grid[i];
   } else {
      if (!agx_mesh_get_batch_heap(batch))
         return 0;
   }
   return agx_pool_upload_aligned(&batch->pool, &rec, sizeof(rec), 16);
}

static void
dispatch_sw_task_kernel(struct agx_batch *batch,
                        struct agx_compiled_shader *task, uint64_t record,
                        uint64_t grid_addr, const uint32_t *cpu_grid,
                        uint32_t draw_id, uint64_t count_addr, bool gpu_setup,
                        bool pool_entries)
{
   if (!agx_mesh_ensure_cdm(batch, 1024))
      return;

   if (gpu_setup) {
      uint64_t heap = pool_entries ? 0 : agx_mesh_get_batch_heap(batch);
      if (!pool_entries && !heap)
         return;
      libagx_task_setup(batch, agx_1d(1), AGX_BARRIER_ALL, record, grid_addr,
                        count_addr, 0 /* predicate */, heap, draw_id, 0);
   }

   const uint16_t *wg = task->b.info.workgroup_size;
   const uint64_t indirect_groups =
      gpu_setup ? (record + offsetof(struct libagx_task_record, dispatch)) : 0;
   struct agx_grid task_grid;
   if (gpu_setup && agx_chip_native_agx3(agx_device(batch->ctx->base.screen)->chip)) {
      uint64_t expanded =
         agx_pool_alloc_aligned(&batch->pool, 6 * sizeof(uint32_t), 4).gpu;
      if (!expanded)
         return;
      libagx_setup_indirect_dispatch(batch, agx_1d(1), AGX_BARRIER_ALL,
                                     indirect_groups, expanded, wg[0], wg[1],
                                     wg[2]);
      task_grid = agx_grid_indirect_local(expanded);
   } else if (gpu_setup) {
      task_grid = agx_grid_indirect(indirect_groups);
   } else {
      task_grid = agx_3d(cpu_grid[0] * wg[0], cpu_grid[1] * wg[1],
                         cpu_grid[2] * wg[2]);
   }

   agx_launch(batch, task_grid, agx_workgroup(wg[0], wg[1], wg[2]), task, NULL,
              MESA_SHADER_TASK, 0, indirect_groups);
   agx_batch_require_vtx_barriers(batch);
}

static void
draw_mesh_single(struct agx_context *ctx, struct agx_batch *batch,
                 uint64_t grid_addr, const uint32_t *cpu_grid, uint32_t draw_id,
                 uint64_t count_addr)
{
   struct agx_screen *screen = agx_screen(ctx->base.screen);
   struct agx_device *dev = &screen->dev;
   const bool gen1_mesh = agx_chip_gen1_mesh(dev->chip);
   const bool m5_mesh = agx_chip_g17_m5(dev->chip);
   const bool has_task = ctx->stage[MESA_SHADER_TASK].shader != NULL;

   if (!ensure_screen_mesh_objects(screen, has_task && gen1_mesh))
      return;

   if (gen1_mesh && screen->mesh.launch_indices)
      agx_batch_add_bo(batch, screen->mesh.launch_indices);

   const bool whole =
      !has_task && cpu_grid &&
      (uint64_t)cpu_grid[0] * cpu_grid[1] * cpu_grid[2] <=
         AGX_MESH_LAUNCH_WGS &&
      cpu_grid[1] <= AGX_MESH_LAUNCH_MAX_Y;

   /* Prepare shaders, descriptors, queries, and base root uniforms. */
   if (!agx_mesh_prepare_common_state(ctx, batch, draw_id, grid_addr, has_task,
                                      whole, 0))
      return;

   struct agx_compiled_shader *ms = ctx->ms;
   struct agx_linked_shader *linked_ms = ctx->linked.ms;
   struct agx_compiled_shader *ts = has_task ? ctx->ts : NULL;
   if (!ms || !linked_ms)
      return;

   if (!bind_mesh_spill(batch, ms->mesh.spill_B))
      return;

   /* Re-upload root if spill pool or task record updates it below. */
   if (gen1_mesh && has_task) {
      bool pool_entries = false;
      const uint32_t mesh_threads =
         ms->mesh.local_size[0] * ms->mesh.local_size[1] *
         ms->mesh.local_size[2];
      const uint64_t record =
         upload_task_record(batch, ts, mesh_threads, cpu_grid, &pool_entries);
      if (!record)
         return;

      batch->uniforms.mesh_task_record = record;
      batch->uniforms.tables[AGX_SYSVAL_TABLE_GRID] = grid_addr;
      agx_upload_uniforms(batch, ms);

      const bool gpu_setup = !pool_entries || count_addr != 0;
      dispatch_sw_task_kernel(batch, ts, record, grid_addr, cpu_grid, draw_id,
                              count_addr, gpu_setup, pool_entries);

      struct {
         uint64_t record;
         uint32_t launch, pad;
      } params[AGX_MESH_LAUNCHES_MAX];
      for (uint32_t l = 0; l < AGX_MESH_LAUNCHES_MAX; ++l) {
         params[l].record = record;
         params[l].launch = l;
         params[l].pad = 0;
      }
      const uint64_t params_va =
         agx_pool_upload_aligned(&batch->pool, params, sizeof(params), 8);
      if (!params_va)
         return;

      batch->uniforms.tables[AGX_SYSVAL_TABLE_PARAMS] =
         screen->mesh.launch_indices->va->addr;
      if (!agx_mesh_emit_draw_state_and_launch(
             batch, ms, linked_ms, screen->mesh.sw_task_object,
             screen->mesh.sw_task_object_linked, false, params_va, NULL, NULL))
         return;

      for (uint32_t l = 1; l < AGX_MESH_LAUNCHES_MAX; ++l) {
         batch->uniforms.tables[AGX_SYSVAL_TABLE_PARAMS] =
            screen->mesh.launch_indices->va->addr + (uint64_t)l * 8;
         if (!agx_mesh_emit_g17p_continuation(
                batch, ms, linked_ms, screen->mesh.sw_task_object,
                screen->mesh.sw_task_object_linked, l,
                params_va + (uint64_t)l * sizeof(params[0])))
            return;
      }
      batch->uniforms.tables[AGX_SYSVAL_TABLE_PARAMS] = 0;
      return;
   }

   if (gen1_mesh) {
      const uint32_t launches =
         !cpu_grid
            ? AGX_MESH_LAUNCHES_MAX
            : whole
                 ? 1
                 : (uint32_t)DIV_ROUND_UP(
                      (uint64_t)cpu_grid[1] * cpu_grid[2],
                      agx_mesh_launch_rows(cpu_grid[0]));
      struct {
         uint64_t grid, count, predicate;
         uint32_t draw_id, inverted, launch, pad;
      } params[AGX_MESH_LAUNCHES_MAX];
      for (uint32_t l = 0; l < launches; ++l) {
         params[l].grid = grid_addr;
         params[l].count = count_addr;
         params[l].predicate = 0;
         params[l].draw_id = draw_id;
         params[l].inverted = 0;
         params[l].launch = l;
         params[l].pad = 0;
      }
      const uint64_t params_va = agx_pool_upload_aligned(
         &batch->pool, params, launches * sizeof(params[0]), 8);
      if (!params_va)
         return;

      batch->uniforms.tables[AGX_SYSVAL_TABLE_GRID] = grid_addr;
      agx_upload_uniforms(batch, ms);

      batch->uniforms.tables[AGX_SYSVAL_TABLE_PARAMS] =
         screen->mesh.launch_indices->va->addr;
      if (!agx_mesh_emit_draw_state_and_launch(
             batch, ms, linked_ms, screen->mesh.predicated_object,
             screen->mesh.predicated_object_linked, false, params_va, NULL,
             NULL))
         return;

      for (uint32_t l = 1; l < launches; ++l) {
         batch->uniforms.tables[AGX_SYSVAL_TABLE_PARAMS] =
            screen->mesh.launch_indices->va->addr + (uint64_t)l * 8;
         if (!agx_mesh_emit_g17p_continuation(
                batch, ms, linked_ms, screen->mesh.predicated_object,
                screen->mesh.predicated_object_linked, l,
                params_va + (uint64_t)l * sizeof(params[0])))
            return;
      }
      batch->uniforms.tables[AGX_SYSVAL_TABLE_PARAMS] = 0;
      return;
   }

   if (m5_mesh) {
      uint32_t m5_task_grid[3] = {3, 1, 1};
      uint64_t task_flag = 0;
      bool task_pool_entries = false;
      const bool task_replay = has_task && ts->mesh.m5_task_replay;
      bool task_gpu_dispatch = has_task && (!cpu_grid || count_addr != 0);

      if (has_task) {
         if (task_replay) {
            task_flag =
               upload_task_record(batch, ts, 0, cpu_grid, &task_pool_entries);
            if (!task_flag)
               return;
            task_gpu_dispatch |= !task_pool_entries;
         } else if (task_gpu_dispatch) {
            struct agx_ptr flag = agx_pool_alloc_aligned(&batch->pool, 4, 4);
            if (!flag.cpu)
               return;
            task_flag = flag.gpu;
         }

         if (task_gpu_dispatch) {
            m5_task_grid[0] = m5_task_grid[1] = m5_task_grid[2] = 1;
         } else {
            memcpy(m5_task_grid, cpu_grid, sizeof(m5_task_grid));
         }
         batch->uniforms.mesh_task_record = task_flag;
      }

      batch->uniforms.tables[AGX_SYSVAL_TABLE_GRID] = grid_addr;
      agx_upload_uniforms(batch, ms);

      uint64_t obj_param_va = 0;
      struct agx_compiled_shader *object = screen->mesh.predicated_object;
      struct agx_linked_shader *linked_object =
         screen->mesh.predicated_object_linked;
      bool is_hw_task = false;

      if (has_task) {
         is_hw_task = true;
         if (task_replay) {
            object = ts->m5_replay_object;
            linked_object = ts->m5_replay_object_linked;
         } else {
            object = ts;
            linked_object = ctx->linked.ts;
         }
         if (!object || !linked_object)
            return;
      } else {
         struct {
            uint64_t grid, count, predicate;
            uint32_t draw_id, inverted;
         } params = {grid_addr, count_addr, 0, draw_id, 0};
         obj_param_va =
            agx_pool_upload_aligned(&batch->pool, &params, sizeof(params), 8);
         if (!obj_param_va)
            return;
      }

      uint64_t dispatch_threads_va = 0;
      if (!agx_mesh_emit_draw_state_and_launch(
             batch, ms, linked_ms, object, linked_object, is_hw_task,
             obj_param_va, has_task ? m5_task_grid : NULL,
             &dispatch_threads_va))
         return;

      if (task_replay) {
         dispatch_sw_task_kernel(batch, ts, task_flag, grid_addr, cpu_grid,
                                 draw_id, count_addr, task_gpu_dispatch,
                                 task_pool_entries);
         if (task_gpu_dispatch && agx_mesh_ensure_cdm(batch, 512)) {
            libagx_m5_task_dispatch(
               batch, agx_1d(1), AGX_BARRIER_ALL, dispatch_threads_va, 0,
               task_flag + offsetof(struct libagx_task_record, dispatch), 0, 0,
               draw_id, 0, object->b.info.workgroup_size[0],
               object->b.info.workgroup_size[1],
               object->b.info.workgroup_size[2]);
            agx_batch_require_vtx_barriers(batch);
         }
      } else if (has_task && task_gpu_dispatch &&
                 agx_mesh_ensure_cdm(batch, 512)) {
         libagx_m5_task_dispatch(
            batch, agx_1d(1), AGX_BARRIER_ALL, dispatch_threads_va, task_flag,
            grid_addr, count_addr, 0, draw_id, 0,
            ts->b.info.workgroup_size[0], ts->b.info.workgroup_size[1],
            ts->b.info.workgroup_size[2]);
         agx_batch_require_vtx_barriers(batch);
      }

      if (has_task && !task_replay && ctx->active_queries &&
          ctx->pipeline_statistics[PIPE_STAT_QUERY_TS_INVOCATIONS] &&
          agx_mesh_ensure_cdm(batch, 512)) {
         const uint64_t stat_addr = agx_get_query_address(
            batch, ctx->pipeline_statistics[PIPE_STAT_QUERY_TS_INVOCATIONS]);
         if (stat_addr && stat_addr != AGX_SCRATCH_PAGE_ADDRESS) {
            const uint32_t threads = ts->mesh.local_size[0] *
                                     ts->mesh.local_size[1] *
                                     ts->mesh.local_size[2];
            libagx_m5_count_task_invocations(
               batch, agx_1d(1), AGX_BARRIER_ALL, grid_addr, task_flag,
               stat_addr, threads);
            agx_batch_require_vtx_barriers(batch);
         }
      }
   }
}

void
agx_draw_mesh_tasks(struct pipe_context *pctx,
                    const struct pipe_grid_info *info)
{
   struct agx_context *ctx = agx_context(pctx);
   struct agx_device *dev = agx_device(pctx->screen);

   if (!agx_has_mesh_shader(dev))
      return;

   if (!ctx->stage[MESA_SHADER_MESH].shader ||
       !ctx->stage[MESA_SHADER_FRAGMENT].shader)
      return;

   if (unlikely(!agx_render_condition_check(ctx)))
      return;

   if (ctx->stages_compiling) {
      u_foreach_bit(stage, ctx->stages_compiling)
         agx_shader_wait_ready(ctx->stage[stage].shader);
      ctx->stages_compiling = 0;
   }

   if (!info->indirect &&
       (!info->grid[0] || !info->grid[1] || !info->grid[2]))
      return;

   if (info->draw_count == 0)
      return;

   agx_sync_screen_desc_gen(ctx);
   agx_sync_screen_shader_delete_gen(ctx);

   struct agx_batch *batch = agx_get_batch(ctx);
   if (batch->native_rejected)
      return;

   batch->prims_unknown = true;
   if (agx_chip_gen1_mesh(dev->chip))
      batch->g17p_mesh_output = true;

   /* Direct single draw. */
   ctx->dirty |= AGX_DIRTY_MS_PROG | AGX_DIRTY_FS_PROG;

   if (!info->indirect) {
      const uint32_t grid[4] = {info->grid[0], info->grid[1], info->grid[2], 0};
      const uint64_t grid_addr =
         agx_pool_upload_aligned(&batch->pool, grid, sizeof(grid), 16);
      if (grid_addr)
         draw_mesh_single(ctx, batch, grid_addr, grid, 0, 0);
      goto out;
   }

   struct agx_resource *indirect_rsrc = agx_resource(info->indirect);
   agx_batch_reads(batch, indirect_rsrc);
   const uint64_t base_addr =
      agx_map_gpu(indirect_rsrc) + info->indirect_offset;
   const uint32_t stride = info->indirect_stride ? info->indirect_stride : 12;

   uint64_t count_addr = 0;
   if (info->indirect_draw_count) {
      struct agx_resource *count_rsrc = agx_resource(info->indirect_draw_count);
      agx_batch_reads(batch, count_rsrc);
      count_addr =
         agx_map_gpu(count_rsrc) + info->indirect_draw_count_offset;
   }

   agx_batch_require_vtx_barriers(batch);

   for (uint32_t draw_id = 0; draw_id < info->draw_count; ++draw_id) {
      const uint64_t grid_addr = base_addr + (uint64_t)draw_id * stride;
      draw_mesh_single(ctx, batch, grid_addr, NULL, draw_id, count_addr);
      if (batch->native_rejected || agx_batch_alloc_failed(batch))
         break;
   }

out:
   ctx->dirty |= AGX_DIRTY_VS | AGX_DIRTY_VS_PROG | AGX_DIRTY_FS_PROG;
}
