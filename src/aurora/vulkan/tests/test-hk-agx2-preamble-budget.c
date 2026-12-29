/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Reproducer and regression suite for AGX2 (G14G) uniform-file saturation
 * (512/512 halves) and preamble bloat on WebGPU-style multi-bind-group PBR
 * fragment shaders with 42-68 texture operations and robust UBO/SSBO access.
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ftw.h>
#include <unistd.h>

#include "aurora/compiler/agx_compile.h"
#include "aurora/lib/agx_device.h"
#include "aurora/vulkan/hk_descriptor_set_layout.h"
#include "aurora/vulkan/hk_device.h"
#include "aurora/vulkan/hk_instance.h"
#include "aurora/vulkan/hk_physical_device.h"
#include "aurora/vulkan/hk_shader.h"
#include "compiler/glsl_types.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/disk_cache.h"

#define CHECK(x)                                                               \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #x); \
         abort();                                                              \
      }                                                                        \
   } while (0)

struct fake_code_bo {
   struct agx_bo bo;
   struct agx_va va;
   uint8_t *data;
};

static struct fake_code_bo fake_code_storage[2048];
static unsigned fake_code_next;

static void
free_fake_bos(void)
{
   for (unsigned i = 0; i < fake_code_next; ++i) {
      free(fake_code_storage[i].data);
      fake_code_storage[i].data = NULL;
   }
   fake_code_next = 0;
}

static struct agx_bo *
alloc_fake_bo(struct agx_device *dev, size_t size)
{
   const unsigned idx = p_atomic_fetch_add(&fake_code_next, 1);
   CHECK(idx < ARRAY_SIZE(fake_code_storage));
   const size_t alloc_size = size ? ALIGN_POT(size, 4096) : 4096;
   struct fake_code_bo *slot = &fake_code_storage[idx];
   memset(slot, 0, sizeof(*slot));
   slot->data = calloc(1, alloc_size);
   CHECK(slot->data);
   slot->va.addr =
      dev->shader_base + 0x100000 + (uint64_t)(idx + 1) * 0x100000;
   slot->va.size_B = alloc_size;
   slot->bo.dev = dev;
   slot->bo.va = &slot->va;
   slot->bo.size = alloc_size;
   slot->bo._map = slot->data;
   p_atomic_set(&slot->bo.refcnt, 2);
   return &slot->bo;
}

struct agx_bo *__wrap_hk_code_alloc(struct hk_device *dev, size_t size,
                                    uint64_t *offset_out);
struct agx_bo *__wrap_agx_bo_create(struct agx_device *dev, unsigned size,
                                    unsigned align, enum agx_bo_flags flags,
                                    const char *label);
VkResult __wrap_hk_device_ensure_geometry_heap(struct hk_device *dev);

struct agx_bo *
__wrap_hk_code_alloc(struct hk_device *dev, size_t size, uint64_t *offset_out)
{
   *offset_out = 0;
   return alloc_fake_bo(&dev->dev, size);
}

struct agx_bo *
__wrap_agx_bo_create(struct agx_device *dev, unsigned size, unsigned align,
                     enum agx_bo_flags flags, const char *label)
{
   return alloc_fake_bo(dev, size);
}

VkResult
__wrap_hk_device_ensure_geometry_heap(struct hk_device *dev)
{
   return VK_SUCCESS;
}

struct fixture {
   struct hk_instance *instance;
   struct hk_physical_device *pdev;
   struct hk_device *dev;
   char *cache_dir;
};

static int
remove_cache_entry(const char *path, const struct stat *st, int type,
                   struct FTW *ftw)
{
   return remove(path);
}

static void
fixture_init(struct fixture *f, enum agx_chip chip, bool soft_fault,
             bool eager_lod_bias)
{
   f->instance = calloc(1, sizeof(*f->instance));
   f->pdev = calloc(1, sizeof(*f->pdev));
   f->dev = calloc(1, sizeof(*f->dev));
   CHECK(f->instance && f->pdev && f->dev);

   struct hk_instance *instance = f->instance;
   struct hk_physical_device *pdev = f->pdev;
   struct hk_device *dev = f->dev;

   instance->vk.base.type = VK_OBJECT_TYPE_INSTANCE;
   instance->vk.base.client_visible = true;
   instance->vk.app_info.api_version = VK_API_VERSION_1_4;
   list_inithead(&instance->vk.debug_utils.callbacks);
   list_inithead(&instance->vk.debug_utils.instance_callbacks);
   list_inithead(&instance->vk.debug_report.callbacks);

   pdev->vk.base.type = VK_OBJECT_TYPE_PHYSICAL_DEVICE;
   pdev->vk.instance = &instance->vk;
   pdev->dev.chip = chip;
   pdev->dev.params.num_clusters_total = 1;
   pdev->dev.params.num_cores_per_cluster = 10;
   pdev->dev.params.features = soft_fault ? DRM_ASAHI_FEATURE_SOFT_FAULTS : 0;
   pdev->dev.shader_base = UINT64_C(0x100000000);
   pdev->vk.properties.subgroupSize = 32;
   pdev->vk.properties.minSubgroupSize = 32;
   pdev->vk.properties.maxSubgroupSize = 32;
   pdev->vk.properties.subgroupSupportedOperations = 0x1ff;
   pdev->vk.properties.subgroupSupportedStages =
      VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT |
      VK_SHADER_STAGE_COMPUTE_BIT;
   memset(&pdev->vk.supported_features, 1, sizeof(pdev->vk.supported_features));
   memset(&pdev->vk.supported_extensions, 1,
          sizeof(pdev->vk.supported_extensions));

   dev->vk.base.type = VK_OBJECT_TYPE_DEVICE;
   dev->vk.base.device = &dev->vk;
   dev->vk.shader_ops = &hk_device_shader_ops;
   dev->vk.physical = &pdev->vk;
   dev->vk.alloc = *vk_default_allocator();
   dev->vk.robustness_state = vk_robustness_disabled;
   dev->dev = pdev->dev;
   dev->gen1_native_rq = agx_chip_native_agx3(chip);
   dev->m5_native_as = agx_chip_g17_m5(chip);
   if (eager_lod_bias)
      dev->disable_lazy_lod_bias = true;
   CHECK(hk_init_internal_shaders(&dev->prolog_epilog) == VK_SUCCESS);

   char tmpl[] = "/tmp/hk-agx2-pre-XXXXXX";
   CHECK(mkdtemp(tmpl) != NULL);
   f->cache_dir = strdup(tmpl);
   CHECK(f->cache_dir != NULL);
   setenv("MESA_SHADER_CACHE_DIR", f->cache_dir, 1);
   setenv("MESA_SHADER_CACHE_DISABLE", "1", 1);
   pdev->vk.disk_cache = NULL;

   CHECK(util_queue_init(&dev->reopt.queue, "hk:reopt", 64, 1, 0, NULL));
   CHECK(util_queue_init(&dev->reopt.recover_queue, "hk:recover", 64, 1, 0,
                         NULL));
   mtx_init(&dev->reopt.pause_mtx, mtx_plain);
   cnd_init(&dev->reopt.pause_cnd);
   dev->reopt.max_jobs = HK_REOPT_MAX_PENDING_JOBS;
   dev->reopt.max_bytes = hk_reopt_max_pending_bytes(0);
   dev->reopt.initialized = true;
   dev->reopt.enabled = true;
}

static void
fixture_fini(struct fixture *f)
{
   struct hk_device *dev = f->dev;
   if (dev->reopt.initialized) {
      mtx_lock(&dev->reopt.pause_mtx);
      __atomic_store_n(&dev->reopt.stopping, 1, __ATOMIC_RELEASE);
      cnd_broadcast(&dev->reopt.pause_cnd);
      mtx_unlock(&dev->reopt.pause_mtx);
      dev->reopt.enabled = false;
      util_queue_finish(&dev->reopt.recover_queue);
      util_queue_finish(&dev->reopt.queue);
      hk_device_reopt_drain_pending(dev);
      util_queue_destroy(&dev->reopt.queue);
      util_queue_destroy(&dev->reopt.recover_queue);
      cnd_destroy(&dev->reopt.pause_cnd);
      mtx_destroy(&dev->reopt.pause_mtx);
      dev->reopt.initialized = false;
   }
   if (f->cache_dir) {
      nftw(f->cache_dir, remove_cache_entry, 16, FTW_DEPTH | FTW_PHYS);
      free(f->cache_dir);
   }
   hk_destroy_internal_shaders(f->dev, &f->dev->prolog_epilog, true);
   free(f->dev);
   free(f->pdev);
   free(f->instance);
   free_fake_bos();
}

static struct hk_descriptor_set_layout *
make_layout(struct fixture *f, unsigned count, const VkDescriptorType *types)
{
   const size_t size = sizeof(struct hk_descriptor_set_layout) +
                       count * sizeof(struct hk_descriptor_set_binding_layout);
   struct hk_descriptor_set_layout *layout = calloc(1, size);
   CHECK(layout);
   layout->vk.base.type = VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT;
   layout->vk.ref_cnt = 1;
   layout->descriptor_generation =
      agx_chip_descriptor_generation(f->pdev->dev.chip);
   layout->sampler_lod_bias_in_desc =
      agx_chip_sampler_generation(f->pdev->dev.chip) ==
      AGX_SAMPLER_GENERATION_GEN4;
   layout->binding_count = count;

   uint32_t offset = 0;
   uint8_t dyn_count = 0;
   for (unsigned i = 0; i < count; ++i) {
      if (vk_descriptor_type_is_dynamic(types[i])) {
         layout->binding[i] = (struct hk_descriptor_set_binding_layout){
            .type = types[i],
            .stage_flags = VK_SHADER_STAGE_ALL,
            .array_size = 1,
            .stride = 0,
            .offset = 0,
            .dynamic_buffer_index = dyn_count++,
         };
         continue;
      }
      uint32_t stride = 0, align = 0;
      hk_descriptor_stride_align_for_type(f->pdev, types[i], NULL, &stride,
                                          &align);
      CHECK(stride > 0);
      offset = align ? ALIGN_NPOT(offset, align) : offset;
      layout->binding[i] = (struct hk_descriptor_set_binding_layout){
         .type = types[i],
         .stage_flags = VK_SHADER_STAGE_ALL,
         .array_size = 1,
         .stride = stride,
         .offset = offset,
      };
      offset += stride;
   }
   layout->non_variable_descriptor_buffer_size = offset;
   layout->vk.dynamic_descriptor_count = dyn_count;
   return layout;
}

static nir_deref_instr *
make_buf_base_deref(nir_builder *b, unsigned set, unsigned binding,
                    nir_descriptor_type desc_type, nir_address_format fmt,
                    nir_variable_mode mode, const struct glsl_type *elem_type,
                    unsigned stride)
{
   const unsigned comps = nir_address_format_num_components(fmt);
   const unsigned bits = nir_address_format_bit_size(fmt);
   nir_def *idx = nir_vulkan_resource_index(
      b, comps, bits, nir_imm_int(b, 0),
      .desc_set = set, .binding = binding, .desc_type = desc_type);
   nir_def *desc = nir_load_vulkan_descriptor(
      b, comps, bits, idx, .desc_type = desc_type);
   return nir_build_deref_cast_with_alignment(
      b, desc, mode, elem_type, stride, stride, 0);
}

static nir_def *
load_ubo_vec4(nir_builder *b, nir_deref_instr *base, unsigned index)
{
   nir_deref_instr *elem =
      nir_build_deref_ptr_as_array(b, base, nir_imm_int(b, index));
   return nir_load_deref(b, elem);
}

static nir_def *
load_ubo_vec4_dyn(nir_builder *b, nir_deref_instr *base, nir_def *index)
{
   nir_deref_instr *elem = nir_build_deref_ptr_as_array(b, base, index);
   return nir_load_deref(b, elem);
}

static nir_def *
emit_sample_2d(nir_builder *b, nir_variable *tex_var, nir_variable *smp_var,
               nir_def *uv, nir_def *lod_or_null, bool shadow,
               nir_def *cmp_or_null)
{
   nir_deref_instr *tex_deref = nir_build_deref_var(b, tex_var);
   nir_deref_instr *smp_deref = nir_build_deref_var(b, smp_var);

   unsigned num_srcs = 3; /* coord, tex_deref, smp_deref */
   if (lod_or_null)
      num_srcs++;
   if (shadow)
      num_srcs++;

   nir_tex_instr *tex = nir_tex_instr_create(b->shader, num_srcs);
   tex->op = lod_or_null ? nir_texop_txl : nir_texop_tex;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->dest_type = nir_type_float32;
   tex->coord_components = 2;
   tex->is_shadow = shadow;
   tex->is_new_style_shadow = shadow;

   unsigned s = 0;
   tex->src[s++] = nir_tex_src_for_ssa(nir_tex_src_coord, uv);
   if (lod_or_null)
      tex->src[s++] = nir_tex_src_for_ssa(nir_tex_src_lod, lod_or_null);
   if (shadow)
      tex->src[s++] = nir_tex_src_for_ssa(nir_tex_src_comparator, cmp_or_null);
   tex->src[s++] = nir_tex_src_for_ssa(nir_tex_src_texture_deref, &tex_deref->def);
   tex->src[s++] = nir_tex_src_for_ssa(nir_tex_src_sampler_deref, &smp_deref->def);
   CHECK(s == num_srcs);

   nir_def_init(&tex->instr, &tex->def, shadow ? 1 : 4, 32);
   nir_builder_instr_insert(b, &tex->instr);
   return &tex->def;
}

static nir_variable *
make_tex2d_var(nir_shader *s, unsigned set, unsigned binding, const char *name)
{
   nir_variable *v = nir_variable_create(
      s, nir_var_uniform,
      glsl_texture_type(GLSL_SAMPLER_DIM_2D, false, GLSL_TYPE_FLOAT), name);
   v->data.descriptor_set = set;
   v->data.binding = binding;
   return v;
}

static nir_variable *
make_sampler_var(nir_shader *s, unsigned set, unsigned binding, const char *name,
                 bool shadow)
{
   nir_variable *v = nir_variable_create(
      s, nir_var_uniform,
      shadow ? glsl_bare_shadow_sampler_type() : glsl_bare_sampler_type(),
      name);
   v->data.descriptor_set = set;
   v->data.binding = binding;
   return v;
}

/*
 * Build a realistic WebGPU (wgpu/naga -> Borealis Vulkan) 4-bind-group PBR
 * fragment shader with:
 *   - 28 distinct SAMPLED_IMAGE bindings + 8 distinct SAMPLER bindings
 *   - ~52 texture ops (28 PBR/splat/IBL/detail maps + 16 PCF shadow taps +
 *     8 multi-layer/triplanar taps)
 *   - 4 UBOs (~176 vec4s = ~704 scalar loads, ~2.8 KB) + 1 loop-indexed SSBO
 *   - Material feature-flag u32 bitmask tested across 12 conditional branches
 *   - Uniform UV transforms, uniform precomputed lighting/fog terms, and a
 *     dynamic per-pixel light loop reading both UBO light structs & SSBO list.
 */
static nir_shader *
build_webgpu_pbr_fs(struct fixture *f,
                    const struct vk_pipeline_robustness_state *rs,
                    struct hk_descriptor_set_layout *layouts_out[4])
{
   const enum agx_chip chip = f->pdev->dev.chip;
   const nir_shader_compiler_options *opts =
      hk_device_shader_ops.get_nir_options(&f->pdev->vk, MESA_SHADER_FRAGMENT,
                                           rs);
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, opts,
                                                  "webgpu_pbr_48tex_fs");
   b.shader->info.internal = false;

   /* Set 0: Camera/Env UBO, Lights/Shadow UBO, Cluster SSBO, 4 tex, 2 smp */
   static const VkDescriptorType set0_types[] = {
      VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
      VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
      VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      VK_DESCRIPTOR_TYPE_SAMPLER,
      VK_DESCRIPTOR_TYPE_SAMPLER,
   };
   /* Set 1: Material UBO, 16 PBR SAMPLED_IMAGEs, 4 SAMPLERs */
   static const VkDescriptorType set1_types[] = {
      VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
      VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      VK_DESCRIPTOR_TYPE_SAMPLER,       VK_DESCRIPTOR_TYPE_SAMPLER,
      VK_DESCRIPTOR_TYPE_SAMPLER,       VK_DESCRIPTOR_TYPE_SAMPLER,
   };
   /* Set 2: Terrain/Splat/Decal UBO, 8 SAMPLED_IMAGEs, 2 SAMPLERs */
   static const VkDescriptorType set2_types[] = {
      VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
      VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      VK_DESCRIPTOR_TYPE_SAMPLER,       VK_DESCRIPTOR_TYPE_SAMPLER,
   };
   /* Set 3: Per-object dynamic UBO */
   static const VkDescriptorType set3_types[] = {
      VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
   };

   layouts_out[0] = make_layout(f, ARRAY_SIZE(set0_types), set0_types);
   layouts_out[1] = make_layout(f, ARRAY_SIZE(set1_types), set1_types);
   layouts_out[2] = make_layout(f, ARRAY_SIZE(set2_types), set2_types);
   layouts_out[3] = make_layout(f, ARRAY_SIZE(set3_types), set3_types);

   /* Fragment inputs (varyings): worldPos, normal, tangent, uv01 */
   nir_variable *in_wpos = nir_variable_create(b.shader, nir_var_shader_in,
                                               glsl_vec4_type(), "wpos");
   in_wpos->data.location = VARYING_SLOT_VAR0;
   nir_variable *in_norm = nir_variable_create(b.shader, nir_var_shader_in,
                                               glsl_vec4_type(), "norm");
   in_norm->data.location = VARYING_SLOT_VAR1;
   nir_variable *in_tang = nir_variable_create(b.shader, nir_var_shader_in,
                                               glsl_vec4_type(), "tang");
   in_tang->data.location = VARYING_SLOT_VAR2;
   nir_variable *in_uv01 = nir_variable_create(b.shader, nir_var_shader_in,
                                               glsl_vec4_type(), "uv01");
   in_uv01->data.location = VARYING_SLOT_VAR3;

   nir_def *wpos = nir_load_var(&b, in_wpos);
   nir_def *norm = nir_load_var(&b, in_norm);
   nir_def *tang = nir_load_var(&b, in_tang);
   nir_def *uv01 = nir_load_var(&b, in_uv01);
   nir_def *uv0 = nir_channels(&b, uv01, 0x3);
   nir_def *uv1 = nir_channels(&b, uv01, 0xc);

   const nir_address_format ubo_fmt = hk_ubo_addr_format(rs->uniform_buffers);
   const nir_address_format ssbo_fmt = hk_buffer_addr_format(
      rs->storage_buffers, false, hk_ssbo_addr_has_map(chip), false);

   nir_deref_instr *cam_ubo = make_buf_base_deref(
      &b, 0, 0, nir_descriptor_type_uniform_buffer, ubo_fmt, nir_var_mem_ubo,
      glsl_vec4_type(), 16);
   nir_deref_instr *light_ubo = make_buf_base_deref(
      &b, 0, 1, nir_descriptor_type_uniform_buffer, ubo_fmt, nir_var_mem_ubo,
      glsl_vec4_type(), 16);
   nir_deref_instr *cluster_ssbo = make_buf_base_deref(
      &b, 0, 2, nir_descriptor_type_storage_buffer, ssbo_fmt, nir_var_mem_ssbo,
      glsl_vec4_type(), 16);
   nir_deref_instr *mat_ubo = make_buf_base_deref(
      &b, 1, 0, nir_descriptor_type_uniform_buffer, ubo_fmt, nir_var_mem_ubo,
      glsl_vec4_type(), 16);
   nir_deref_instr *terr_ubo = make_buf_base_deref(
      &b, 2, 0, nir_descriptor_type_uniform_buffer, ubo_fmt, nir_var_mem_ubo,
      glsl_vec4_type(), 16);
   nir_deref_instr *obj_ubo = make_buf_base_deref(
      &b, 3, 0, nir_descriptor_type_uniform_buffer, ubo_fmt,
      nir_var_mem_ubo, glsl_vec4_type(), 16);

   /* Declare textures and samplers */
   nir_variable *env_tex[4];
   for (unsigned i = 0; i < 4; ++i) {
      char nm[32];
      snprintf(nm, sizeof(nm), "env_tex_%u", i);
      env_tex[i] = make_tex2d_var(b.shader, 0, 3 + i, nm);
   }
   nir_variable *env_smp = make_sampler_var(b.shader, 0, 7, "env_smp", false);
   nir_variable *shd_smp = make_sampler_var(b.shader, 0, 8, "shd_smp", true);

   nir_variable *mat_tex[16];
   for (unsigned i = 0; i < 16; ++i) {
      char nm[32];
      snprintf(nm, sizeof(nm), "mat_tex_%u", i);
      mat_tex[i] = make_tex2d_var(b.shader, 1, 1 + i, nm);
   }
   nir_variable *mat_smp[4];
   for (unsigned i = 0; i < 4; ++i) {
      char nm[32];
      snprintf(nm, sizeof(nm), "mat_smp_%u", i);
      mat_smp[i] = make_sampler_var(b.shader, 1, 17 + i, nm, false);
   }

   nir_variable *terr_tex[8];
   for (unsigned i = 0; i < 8; ++i) {
      char nm[32];
      snprintf(nm, sizeof(nm), "terr_tex_%u", i);
      terr_tex[i] = make_tex2d_var(b.shader, 2, 1 + i, nm);
   }
   nir_variable *terr_smp[2];
   for (unsigned i = 0; i < 2; ++i) {
      char nm[32];
      snprintf(nm, sizeof(nm), "terr_smp_%u", i);
      terr_smp[i] = make_sampler_var(b.shader, 2, 9 + i, nm, false);
   }

   /* 1. Camera / Environment UBO (~28 vec4s = 112 scalar words, plus uniform ALU) */
   nir_def *cam_pos = load_ubo_vec4(&b, cam_ubo, 0);
   nir_def *fog_params = load_ubo_vec4(&b, cam_ubo, 1);
   nir_def *fog_color = load_ubo_vec4(&b, cam_ubo, 2);
   nir_def *sun_dir = load_ubo_vec4(&b, cam_ubo, 3);
   nir_def *sun_col = load_ubo_vec4(&b, cam_ubo, 4);
   nir_def *exposure = load_ubo_vec4(&b, cam_ubo, 5);
   nir_def *view_vec = nir_fsub(&b, nir_channels(&b, cam_pos, 0x7),
                                nir_channels(&b, wpos, 0x7));
   nir_def *view_dist2 = nir_fdot3(&b, view_vec, view_vec);
   nir_def *inv_dist = nir_frsq(&b, nir_fmax(&b, view_dist2, nir_imm_float(&b, 1e-6f)));
   nir_def *V = nir_fmul(&b, view_vec, inv_dist);
   nir_def *N = nir_fmul(&b, nir_channels(&b, norm, 0x7),
                         nir_frsq(&b, nir_fmax(&b, nir_fdot3(&b, nir_channels(&b, norm, 0x7),
                                                             nir_channels(&b, norm, 0x7)),
                                               nir_imm_float(&b, 1e-6f))));

   /* SH ambient terms (cam_ubo[6..14] = 9 vec4s = 36 scalars) */
   nir_def *ambient = load_ubo_vec4(&b, cam_ubo, 6);
   for (unsigned i = 0; i < 8; ++i) {
      nir_def *sh = load_ubo_vec4(&b, cam_ubo, 7 + i);
      nir_def *basis = nir_channel(&b, (i & 1) ? wpos : norm, i % 3);
      ambient = nir_ffma(&b, sh, basis, ambient);
   }
   /* View/Proj matrix rows & screen params (cam_ubo[15..27] = 13 vec4s) */
   nir_def *clip_acc = nir_imm_vec4(&b, 0, 0, 0, 0);
   for (unsigned i = 0; i < 4; ++i) {
      nir_def *row = load_ubo_vec4(&b, cam_ubo, 15 + i);
      clip_acc = nir_ffma(&b, row, nir_channel(&b, wpos, i), clip_acc);
   }
   nir_def *tone_params = nir_imm_vec4(&b, 1, 1, 1, 1);
   for (unsigned i = 0; i < 8; ++i) {
      nir_def *tp = load_ubo_vec4(&b, cam_ubo, 19 + i);
      /* Uniform ALU chain on camera/environment calibration data */
      nir_def *scaled = nir_fadd(&b, nir_fmul(&b, tp, exposure),
                                 nir_imm_float(&b, 0.01f * (float)(i + 1)));
      tone_params = nir_fadd(&b, tone_params, nir_fmul(&b, scaled, nir_channel(&b, clip_acc, i & 3)));
   }

   /* 2. Material UBO (~44 vec4s) + feature-flag bitmask u32 */
   nir_def *mat_flags_v = load_ubo_vec4(&b, mat_ubo, 0);
   nir_def *mat_flags = nir_channel(&b, mat_flags_v, 0); /* raw u32 bits */
   nir_def *base_col = load_ubo_vec4(&b, mat_ubo, 1);
   nir_def *emissive_col = load_ubo_vec4(&b, mat_ubo, 2);
   nir_def *pbr_params = load_ubo_vec4(&b, mat_ubo, 3);
   nir_def *cc_params = load_ubo_vec4(&b, mat_ubo, 4);
   nir_def *sheen_params = load_ubo_vec4(&b, mat_ubo, 5);
   nir_def *irid_params = load_ubo_vec4(&b, mat_ubo, 6);
   nir_def *trans_params = load_ubo_vec4(&b, mat_ubo, 7);

   /* Sample 16 material textures, each with its own UV transform from mat_ubo[8..39]
    * and 12 of them gated by feature-flag bits in mat_flags! */
   nir_def *albedo = base_col;
   nir_def *rough_metal = pbr_params;
   nir_def *emissive = emissive_col;
   nir_def *n_pert = nir_channels(&b, tang, 0x7);

   for (unsigned i = 0; i < 16; ++i) {
      nir_def *uv_xform0 = load_ubo_vec4(&b, mat_ubo, 8 + i * 2);
      nir_def *uv_xform1 = load_ubo_vec4(&b, mat_ubo, 8 + i * 2 + 1);
      nir_def *src_uv = (i & 1) ? uv1 : uv0;
      nir_def *tx = nir_fadd(&b,
                             nir_fadd(&b,
                                      nir_fmul(&b, nir_channel(&b, src_uv, 0),
                                               nir_channel(&b, uv_xform0, 0)),
                                      nir_fmul(&b, nir_channel(&b, src_uv, 1),
                                               nir_channel(&b, uv_xform0, 1))),
                             nir_channel(&b, uv_xform0, 2));
      nir_def *ty = nir_fadd(&b,
                             nir_fadd(&b,
                                      nir_fmul(&b, nir_channel(&b, src_uv, 0),
                                               nir_channel(&b, uv_xform1, 0)),
                                      nir_fmul(&b, nir_channel(&b, src_uv, 1),
                                               nir_channel(&b, uv_xform1, 1))),
                             nir_channel(&b, uv_xform1, 2));
      nir_def *tuv = nir_vec2(&b, tx, ty);

      if (i < 4) {
         /* Unconditional core PBR maps (albedo, normal, mr, occ) */
         nir_def *s = emit_sample_2d(&b, mat_tex[i], mat_smp[i & 3], tuv, NULL,
                                     false, NULL);
         if (i == 0)
            albedo = nir_fmul(&b, albedo, s);
         else if (i == 1)
            n_pert = nir_fadd(&b, n_pert, nir_channels(&b, s, 0x7));
         else if (i == 2)
            rough_metal = nir_fmul(&b, rough_metal, s);
         else
            ambient = nir_fmul(&b, ambient, nir_channel(&b, s, 0));
      } else {
         /* Feature-flag gated extension maps (12 conditional branches) */
         nir_def *zero4 = nir_imm_vec4(&b, 0, 0, 0, 0);
         nir_def *bit = nir_ine_imm(&b, nir_iand_imm(&b, mat_flags, 1u << i), 0);
         nir_push_if(&b, bit);
         nir_def *s = emit_sample_2d(&b, mat_tex[i], mat_smp[i & 3], tuv, NULL,
                                     false, NULL);
         /* Also touch an extension parameter inside the branch */
         nir_def *ext_p = (i < 8) ? cc_params
                        : (i < 11) ? sheen_params
                        : (i < 14) ? irid_params
                                   : trans_params;
         /* Cold-branch uniform ALU that shouldn't evict hot loop UBOs */
         nir_def *cold_w = nir_fadd(&b, nir_fmul(&b, ext_p, nir_channel(&b, uv_xform1, 3)),
                                    nir_channel(&b, uv_xform0, 3));
         nir_def *contrib = nir_fmul(&b, s, cold_w);
         nir_pop_if(&b, NULL);
         nir_def *merged = nir_if_phi(&b, contrib, zero4);
         if (i == 4)
            emissive = nir_fadd(&b, emissive, merged);
         else if ((i & 1) == 0)
            albedo = nir_fadd(&b, albedo, nir_fmul_imm(&b, merged, 0.25f));
         else
            rough_metal = nir_fadd(&b, rough_metal, nir_fmul_imm(&b, merged, 0.125f));
      }
   }

   /* 3. Terrain / Splat / Decal Set 2: 24 vec4s UBO + 8 textures, 16 tex ops */
   nir_def *splat_w = emit_sample_2d(&b, terr_tex[0], terr_smp[0], uv0, NULL,
                                     false, NULL);
   nir_def *terr_acc = nir_imm_vec4(&b, 0, 0, 0, 0);
   for (unsigned i = 0; i < 7; ++i) {
      nir_def *layer_p0 = load_ubo_vec4(&b, terr_ubo, i * 3);
      nir_def *layer_p1 = load_ubo_vec4(&b, terr_ubo, i * 3 + 1);
      nir_def *layer_p2 = load_ubo_vec4(&b, terr_ubo, i * 3 + 2);
      nir_def *luv0 = nir_ffma(&b, uv0, nir_channels(&b, layer_p0, 0x3),
                               nir_channels(&b, layer_p0, 0xc));
      nir_def *luv1 = nir_ffma(&b, uv1, nir_channels(&b, layer_p1, 0x3),
                               nir_channels(&b, layer_p1, 0xc));
      nir_def *s0 = emit_sample_2d(&b, terr_tex[1 + i], terr_smp[i & 1], luv0,
                                   NULL, false, NULL);
      /* Second tap per layer (triplanar / micro-detail blend) */
      nir_def *s1 = emit_sample_2d(&b, terr_tex[1 + i], terr_smp[(i + 1) & 1],
                                   luv1, NULL, false, NULL);
      nir_def *w = nir_channel(&b, splat_w, i & 3);
      terr_acc = nir_ffma(&b, nir_fmul(&b, nir_fadd(&b, s0, s1), layer_p2), w,
                          terr_acc);
   }
   albedo = nir_fadd(&b, albedo, nir_fmul_imm(&b, terr_acc, 0.1f));

   /* 4. Per-object dynamic UBO (Set 3, 12 vec4s = 48 scalars) */
   nir_def *obj_tint = load_ubo_vec4(&b, obj_ubo, 0);
   nir_def *obj_extra = nir_imm_vec4(&b, 0, 0, 0, 0);
   for (unsigned i = 1; i < 12; ++i) {
      nir_def *ov = load_ubo_vec4(&b, obj_ubo, i);
      obj_extra = nir_ffma(&b, ov, nir_channel(&b, wpos, i & 3), obj_extra);
   }
   albedo = nir_fmul(&b, albedo, nir_fadd(&b, obj_tint, nir_fmul_imm(&b, obj_extra, 0.01f)));

   /* 5. IBL Environment lookups (Set 0, 3 textures, 4 tex ops) */
   nir_def *R = nir_fsub(&b, nir_fmul_imm(&b, N, 2.0f * 0.5f), V);
   nir_def *ibl_uv = nir_vec2(&b, nir_channel(&b, R, 0), nir_channel(&b, R, 1));
   nir_def *ndotv = nir_fsat(&b, nir_fdot3(&b, N, V));
   nir_def *rough = nir_fsat(&b, nir_channel(&b, rough_metal, 1));
   nir_def *prefilter = emit_sample_2d(&b, env_tex[0], env_smp, ibl_uv,
                                       nir_fmul_imm(&b, rough, 7.0f), false, NULL);
   nir_def *prefilter_cc = emit_sample_2d(&b, env_tex[0], env_smp,
                                          nir_channels(&b, n_pert, 0x3),
                                          nir_channel(&b, cc_params, 1), false, NULL);
   nir_def *irrad = emit_sample_2d(&b, env_tex[1], env_smp,
                                   nir_channels(&b, N, 0x3), NULL, false, NULL);
   nir_def *brdf = emit_sample_2d(&b, env_tex[2], env_smp,
                                  nir_vec2(&b, ndotv, rough),
                                  nir_imm_float(&b, 0.0f), false, NULL);

   /* 6. Cascaded Shadow Maps (4 cascades x mat4 in light_ubo[0..15] +
    *    4 cascade params in light_ubo[16..19] + 16 PCF shadow taps!) */
   nir_def *cascade_splits = load_ubo_vec4(&b, light_ubo, 16);
   nir_def *shd_texel = load_ubo_vec4(&b, light_ubo, 17);
   nir_def *shd_bias = load_ubo_vec4(&b, light_ubo, 18);
   nir_def *shd_acc = nir_imm_float(&b, 0.0f);
   for (unsigned c = 0; c < 4; ++c) {
      nir_def *sc = nir_imm_vec4(&b, 0, 0, 0, 0);
      for (unsigned r = 0; r < 4; ++r) {
         nir_def *row = load_ubo_vec4(&b, light_ubo, c * 4 + r);
         sc = nir_ffma(&b, row, nir_channel(&b, wpos, r), sc);
      }
      nir_def *suv = nir_channels(&b, sc, 0x3);
      nir_def *sz = nir_fsub(&b, nir_channel(&b, sc, 2), nir_channel(&b, shd_bias, c));
      /* 4-tap PCF per cascade = 16 shadow texture ops total */
      nir_def *c_shd = nir_imm_float(&b, 0.0f);
      for (unsigned tap = 0; tap < 4; ++tap) {
         float dx = (tap & 1) ? 1.0f : -1.0f;
         float dy = (tap & 2) ? 1.0f : -1.0f;
         nir_def *off = nir_vec2(&b,
            nir_fmul_imm(&b, nir_channel(&b, shd_texel, 0), dx),
            nir_fmul_imm(&b, nir_channel(&b, shd_texel, 1), dy));
         nir_def *t = emit_sample_2d(&b, env_tex[3], shd_smp,
                                     nir_fadd(&b, suv, off), NULL, true, sz);
         c_shd = nir_fadd(&b, c_shd, t);
      }
      nir_def *in_c = nir_flt(&b, view_dist2, nir_channel(&b, cascade_splits, c));
      shd_acc = nir_fadd(&b, shd_acc,
                         nir_bcsel(&b, in_c, nir_fmul_imm(&b, c_shd, 0.25f),
                                   nir_imm_float(&b, 0.0f)));
   }

   /* 7. Dynamic Clustered Light Loop (hot loop reading cluster_ssbo + light_ubo[20..63]) */
   nir_def *loop_hdr = load_ubo_vec4(&b, light_ubo, 19);
   nir_def *light_count = nir_umin(&b, nir_channel(&b, loop_hdr, 0),
                                   nir_imm_int(&b, 16));
   /* Also read 16 static light UBO slots [20..35] so UBO footprint is ~2.8 KB */
   nir_def *direct = nir_fmul(&b, sun_col,
                              nir_fmul(&b, nir_fsat(&b, nir_fdot3(&b, N, nir_channels(&b, sun_dir, 0x7))),
                                       shd_acc));
   for (unsigned l = 0; l < 8; ++l) {
      nir_def *lp = load_ubo_vec4(&b, light_ubo, 20 + l * 2);
      nir_def *lc = load_ubo_vec4(&b, light_ubo, 20 + l * 2 + 1);
      nir_def *L = nir_fsub(&b, nir_channels(&b, lp, 0x7), nir_channels(&b, wpos, 0x7));
      nir_def *d2 = nir_fmax(&b, nir_fdot3(&b, L, L), nir_imm_float(&b, 0.01f));
      nir_def *att = nir_frcp(&b, d2);
      nir_def *ndotl = nir_fsat(&b, nir_fdot3(&b, N, nir_fmul(&b, L, nir_frsq(&b, d2))));
      direct = nir_ffma(&b, lc, nir_fmul(&b, ndotl, att), direct);
   }

   /* Dynamic loop over cluster SSBO + light UBO array */
   nir_variable *var_i = nir_local_variable_create(b.impl, glsl_uint_type(), "li");
   nir_variable *var_acc = nir_local_variable_create(b.impl, glsl_vec4_type(), "lacc");
   nir_store_var(&b, var_i, nir_imm_int(&b, 0), 0x1);
   nir_store_var(&b, var_acc, direct, 0xf);
   nir_push_loop(&b);
   {
      nir_def *li = nir_load_var(&b, var_i);
      nir_push_if(&b, nir_uge(&b, li, light_count));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_def *cl = load_ubo_vec4_dyn(&b, cluster_ssbo, li);
      nir_def *lidx = nir_iand_imm(&b, nir_channel(&b, cl, 0), 15);
      nir_def *lp = load_ubo_vec4_dyn(&b, light_ubo,
                                      nir_iadd_imm(&b, nir_ishl_imm(&b, lidx, 1), 36));
      nir_def *lc = load_ubo_vec4_dyn(&b, light_ubo,
                                      nir_iadd_imm(&b, nir_ishl_imm(&b, lidx, 1), 37));
      nir_def *L = nir_fsub(&b, nir_channels(&b, lp, 0x7), nir_channels(&b, wpos, 0x7));
      nir_def *invL = nir_frsq(&b, nir_fmax(&b, nir_fdot3(&b, L, L), nir_imm_float(&b, 1e-4f)));
      nir_def *ndotl = nir_fsat(&b, nir_fdot3(&b, N, nir_fmul(&b, L, invL)));
      nir_def *cur = nir_load_var(&b, var_acc);
      nir_store_var(&b, var_acc,
                    nir_ffma(&b, nir_fmul(&b, lc, cl), ndotl, cur), 0xf);
      nir_store_var(&b, var_i, nir_iadd_imm(&b, li, 1), 0x1);
   }
   nir_pop_loop(&b, NULL);
   direct = nir_load_var(&b, var_acc);

   /* Final PBR combine + fog + tonemap */
   nir_def *ibl_term = nir_fadd(
      &b, nir_fmul(&b, irrad, albedo),
      nir_fmul(&b, nir_fadd(&b, prefilter, prefilter_cc),
               nir_channel(&b, brdf, 0)));
   nir_def *color = nir_fadd(&b, nir_fadd(&b, nir_fmul(&b, albedo, direct), ibl_term),
                             nir_fadd(&b, emissive, ambient));
   nir_def *fog_f = nir_fsat(&b, nir_fmul(&b, view_dist2, nir_channel(&b, fog_params, 0)));
   color = nir_flrp(&b, color, fog_color, fog_f);
   color = nir_fmul(&b, color, nir_fadd(&b, exposure, nir_fmul_imm(&b, tone_params, 1e-3f)));

   nir_variable *out = nir_variable_create(b.shader, nir_var_shader_out,
                                           glsl_vec4_type(), "color0");
   out->data.location = FRAG_RESULT_DATA0;
   nir_store_var(&b, out, color, 0xf);
   nir_shader_gather_info(b.shader, b.impl);
   return b.shader;
}

/* Medium unsaturated PBR shader (12 textures, 2 UBOs, 16 tex ops) — regression canary. */
static nir_shader *
build_medium_pbr_fs(struct fixture *f,
                    const struct vk_pipeline_robustness_state *rs,
                    struct hk_descriptor_set_layout *layouts_out[2])
{
   const nir_shader_compiler_options *opts =
      hk_device_shader_ops.get_nir_options(&f->pdev->vk, MESA_SHADER_FRAGMENT,
                                           rs);
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, opts,
                                                  "webgpu_pbr_12tex_fs");
   b.shader->info.internal = false;

   static const VkDescriptorType set0_types[] = {
      VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
      VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      VK_DESCRIPTOR_TYPE_SAMPLER,       VK_DESCRIPTOR_TYPE_SAMPLER,
   };
   static const VkDescriptorType set1_types[] = {
      VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
      VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      VK_DESCRIPTOR_TYPE_SAMPLER,       VK_DESCRIPTOR_TYPE_SAMPLER,
   };
   layouts_out[0] = make_layout(f, ARRAY_SIZE(set0_types), set0_types);
   layouts_out[1] = make_layout(f, ARRAY_SIZE(set1_types), set1_types);

   nir_variable *in_uv = nir_variable_create(b.shader, nir_var_shader_in,
                                             glsl_vec4_type(), "uv");
   in_uv->data.location = VARYING_SLOT_VAR0;
   nir_def *uv = nir_channels(&b, nir_load_var(&b, in_uv), 0x3);

   const nir_address_format ubo_fmt = hk_ubo_addr_format(rs->uniform_buffers);
   nir_deref_instr *ubo0 = make_buf_base_deref(
      &b, 0, 0, nir_descriptor_type_uniform_buffer, ubo_fmt, nir_var_mem_ubo,
      glsl_vec4_type(), 16);
   nir_deref_instr *ubo1 = make_buf_base_deref(
      &b, 1, 0, nir_descriptor_type_uniform_buffer, ubo_fmt, nir_var_mem_ubo,
      glsl_vec4_type(), 16);

   nir_variable *s0_smp0 = make_sampler_var(b.shader, 0, 5, "s0_smp0", false);
   nir_variable *s0_smp1 = make_sampler_var(b.shader, 0, 6, "s0_smp1", false);
   nir_variable *s1_smp0 = make_sampler_var(b.shader, 1, 9, "s1_smp0", false);
   nir_variable *s1_smp1 = make_sampler_var(b.shader, 1, 10, "s1_smp1", false);

   nir_def *acc = load_ubo_vec4(&b, ubo0, 0);
   for (unsigned i = 0; i < 4; ++i) {
      char nm[32];
      snprintf(nm, sizeof(nm), "s0_t%u", i);
      nir_variable *tv = make_tex2d_var(b.shader, 0, 1 + i, nm);
      nir_def *p = load_ubo_vec4(&b, ubo0, 1 + i);
      nir_def *t = emit_sample_2d(&b, tv, (i & 1) ? s0_smp1 : s0_smp0,
                                  nir_fadd(&b, uv, nir_channels(&b, p, 0x3)),
                                  NULL, false, NULL);
      acc = nir_ffma(&b, t, p, acc);
   }
   for (unsigned i = 0; i < 8; ++i) {
      char nm[32];
      snprintf(nm, sizeof(nm), "s1_t%u", i);
      nir_variable *tv = make_tex2d_var(b.shader, 1, 1 + i, nm);
      nir_def *p = load_ubo_vec4(&b, ubo1, i);
      nir_def *t = emit_sample_2d(&b, tv, (i & 1) ? s1_smp1 : s1_smp0,
                                  nir_fadd(&b, uv, nir_channels(&b, p, 0x3)),
                                  NULL, false, NULL);
      acc = nir_ffma(&b, t, p, acc);
   }

   nir_variable *out = nir_variable_create(b.shader, nir_var_shader_out,
                                           glsl_vec4_type(), "color0");
   out->data.location = FRAG_RESULT_DATA0;
   nir_store_var(&b, out, acc, 0xf);
   nir_shader_gather_info(b.shader, b.impl);
   return b.shader;
}

/*
 * 36 distinct SAMPLED_IMAGE bindings + moderate UBO (40 vec4s = 320 halves):
 * exposes constant-offset bindless_image_agx overflow into general uniforms
 * once the 16 texture state registers fill up.
 */
static nir_shader *
build_tex36_moderate_fs(struct fixture *f,
                        const struct vk_pipeline_robustness_state *rs,
                        struct hk_descriptor_set_layout *layouts_out[2])
{
   const nir_shader_compiler_options *opts =
      hk_device_shader_ops.get_nir_options(&f->pdev->vk, MESA_SHADER_FRAGMENT,
                                           rs);
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, opts,
                                                  "webgpu_tex36_moderate_fs");
   b.shader->info.internal = false;

   VkDescriptorType set0_types[38];
   set0_types[0] = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
   for (unsigned i = 0; i < 36; ++i)
      set0_types[1 + i] = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
   set0_types[37] = VK_DESCRIPTOR_TYPE_SAMPLER;
   static const VkDescriptorType set1_types[] = {
      VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
   };
   layouts_out[0] = make_layout(f, ARRAY_SIZE(set0_types), set0_types);
   layouts_out[1] = make_layout(f, ARRAY_SIZE(set1_types), set1_types);

   nir_variable *in_uv = nir_variable_create(b.shader, nir_var_shader_in,
                                             glsl_vec4_type(), "uv");
   in_uv->data.location = VARYING_SLOT_VAR0;
   nir_def *uv = nir_channels(&b, nir_load_var(&b, in_uv), 0x3);

   const nir_address_format ubo_fmt = hk_ubo_addr_format(rs->uniform_buffers);
   nir_deref_instr *ubo0 = make_buf_base_deref(
      &b, 0, 0, nir_descriptor_type_uniform_buffer, ubo_fmt, nir_var_mem_ubo,
      glsl_vec4_type(), 16);
   nir_deref_instr *ubo1 = make_buf_base_deref(
      &b, 1, 0, nir_descriptor_type_uniform_buffer, ubo_fmt, nir_var_mem_ubo,
      glsl_vec4_type(), 16);

   nir_variable *smp = make_sampler_var(b.shader, 0, 37, "smp", false);
   nir_def *acc = nir_imm_vec4(&b, 0, 0, 0, 0);
   for (unsigned i = 0; i < 36; ++i) {
      char nm[32];
      snprintf(nm, sizeof(nm), "t%u", i);
      nir_variable *tv = make_tex2d_var(b.shader, 0, 1 + i, nm);
      nir_def *p = load_ubo_vec4(&b, (i < 24) ? ubo0 : ubo1,
                                 (i < 24) ? i : (i - 24));
      nir_def *t = emit_sample_2d(&b, tv, smp,
                                  nir_fadd(&b, uv, nir_channels(&b, p, 0x3)),
                                  NULL, false, NULL);
      acc = nir_ffma(&b, t, p, acc);
   }

   nir_variable *out = nir_variable_create(b.shader, nir_var_shader_out,
                                           glsl_vec4_type(), "color0");
   out->data.location = FRAG_RESULT_DATA0;
   nir_store_var(&b, out, acc, 0xf);
   nir_shader_gather_info(b.shader, b.impl);
   return b.shader;
}

/*
 * Dynamic non-unrollable hot lighting loop + 16 cold feature-flag branches
 * + 24 textures + large UBOs + SSBO: directly stresses execution-weighted
 * cost model, bitmask flag compaction, and low uniform base placement.
 */
static nir_shader *
build_hot_loop_cold_if_fs(struct fixture *f,
                          const struct vk_pipeline_robustness_state *rs,
                          struct hk_descriptor_set_layout *layouts_out[2])
{
   const enum agx_chip chip = f->pdev->dev.chip;
   const nir_shader_compiler_options *opts =
      hk_device_shader_ops.get_nir_options(&f->pdev->vk, MESA_SHADER_FRAGMENT,
                                           rs);
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, opts,
                                                  "webgpu_hot_loop_cold_if_fs");
   b.shader->info.internal = false;

   VkDescriptorType set0_types[16];
   set0_types[0] = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
   set0_types[1] = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
   for (unsigned i = 0; i < 12; ++i)
      set0_types[2 + i] = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
   set0_types[14] = VK_DESCRIPTOR_TYPE_SAMPLER;
   set0_types[15] = VK_DESCRIPTOR_TYPE_SAMPLER;

   VkDescriptorType set1_types[14];
   set1_types[0] = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
   for (unsigned i = 0; i < 12; ++i)
      set1_types[1 + i] = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
   set1_types[13] = VK_DESCRIPTOR_TYPE_SAMPLER;

   layouts_out[0] = make_layout(f, ARRAY_SIZE(set0_types), set0_types);
   layouts_out[1] = make_layout(f, ARRAY_SIZE(set1_types), set1_types);

   nir_variable *in_pos = nir_variable_create(b.shader, nir_var_shader_in,
                                              glsl_vec4_type(), "pos");
   in_pos->data.location = VARYING_SLOT_VAR0;
   nir_def *pos = nir_load_var(&b, in_pos);
   nir_def *uv = nir_channels(&b, pos, 0x3);

   const nir_address_format ubo_fmt = hk_ubo_addr_format(rs->uniform_buffers);
   const nir_address_format ssbo_fmt = hk_buffer_addr_format(
      rs->storage_buffers, false, hk_ssbo_addr_has_map(chip), false);

   nir_deref_instr *ubo0 = make_buf_base_deref(
      &b, 0, 0, nir_descriptor_type_uniform_buffer, ubo_fmt, nir_var_mem_ubo,
      glsl_vec4_type(), 16);
   nir_deref_instr *ssbo0 = make_buf_base_deref(
      &b, 0, 1, nir_descriptor_type_storage_buffer, ssbo_fmt, nir_var_mem_ssbo,
      glsl_vec4_type(), 16);
   nir_deref_instr *ubo1 = make_buf_base_deref(
      &b, 1, 0, nir_descriptor_type_uniform_buffer, ubo_fmt, nir_var_mem_ubo,
      glsl_vec4_type(), 16);

   nir_variable *smp0 = make_sampler_var(b.shader, 0, 14, "smp0", false);
   nir_variable *smp1 = make_sampler_var(b.shader, 1, 13, "smp1", false);

   nir_def *flags = nir_channel(&b, load_ubo_vec4(&b, ubo1, 0), 0);
   nir_def *zero4 = nir_imm_vec4(&b, 0, 0, 0, 0);
   nir_def *acc = zero4;

   /* 12 cold-branch textures + heavy cold-branch uniform UBO ALU (48 vec4s) */
   for (unsigned i = 0; i < 12; ++i) {
      char nm[32];
      snprintf(nm, sizeof(nm), "cold_t%u", i);
      nir_variable *tv = make_tex2d_var(b.shader, 1, 1 + i, nm);
      nir_def *bit = nir_ine_imm(&b, nir_iand_imm(&b, flags, 1u << i), 0);
      nir_push_if(&b, bit);
      nir_def *c0 = load_ubo_vec4(&b, ubo1, 1 + i * 4);
      nir_def *c1 = load_ubo_vec4(&b, ubo1, 2 + i * 4);
      nir_def *c2 = load_ubo_vec4(&b, ubo1, 3 + i * 4);
      nir_def *c3 = load_ubo_vec4(&b, ubo1, 4 + i * 4);
      nir_def *cold_u = nir_ffma(&b, nir_fadd(&b, c0, c1), c2, c3);
      nir_def *s = emit_sample_2d(&b, tv, smp1,
                                  nir_fadd(&b, uv, nir_channels(&b, c0, 0x3)),
                                  NULL, false, NULL);
      nir_def *r = nir_fmul(&b, s, cold_u);
      nir_pop_if(&b, NULL);
      acc = nir_fadd(&b, acc, nir_if_phi(&b, r, zero4));
   }

   /* 12 hot unconditional textures (each sampled twice) */
   for (unsigned i = 0; i < 12; ++i) {
      char nm[32];
      snprintf(nm, sizeof(nm), "hot_t%u", i);
      nir_variable *tv = make_tex2d_var(b.shader, 0, 2 + i, nm);
      nir_def *s0 = emit_sample_2d(&b, tv, smp0, uv, NULL, false, NULL);
      nir_def *s1 = emit_sample_2d(&b, tv, smp0,
                                   nir_fadd_imm(&b, uv, 0.01f * (float)(i + 1)),
                                   NULL, false, NULL);
      acc = nir_fadd(&b, acc, nir_fadd(&b, s0, s1));
   }

   /* Divergent trip count -> loop CANNOT unroll; reads 24 invariant UBO vec4s
    * plus dynamic SSBO elements inside the hot loop body! */
   nir_def *trip = nir_iand_imm(&b, nir_f2u32(&b, nir_channel(&b, pos, 3)), 31);
   nir_variable *vi = nir_local_variable_create(b.impl, glsl_uint_type(), "i");
   nir_variable *va = nir_local_variable_create(b.impl, glsl_vec4_type(), "a");
   nir_store_var(&b, vi, nir_imm_int(&b, 0), 0x1);
   nir_store_var(&b, va, acc, 0xf);
   nir_push_loop(&b);
   {
      nir_def *idx = nir_load_var(&b, vi);
      nir_push_if(&b, nir_uge(&b, idx, trip));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_def *sd = load_ubo_vec4_dyn(&b, ssbo0, idx);
      nir_def *sum = nir_load_var(&b, va);
      for (unsigned k = 0; k < 24; ++k) {
         nir_def *lu = load_ubo_vec4(&b, ubo0, k);
         sum = nir_ffma(&b, lu, sd, sum);
      }
      nir_store_var(&b, va, sum, 0xf);
      nir_store_var(&b, vi, nir_iadd_imm(&b, idx, 1), 0x1);
   }
   nir_pop_loop(&b, NULL);

   nir_variable *out = nir_variable_create(b.shader, nir_var_shader_out,
                                           glsl_vec4_type(), "color0");
   out->data.location = FRAG_RESULT_DATA0;
   nir_store_var(&b, out, nir_load_var(&b, va), 0xf);
   nir_shader_gather_info(b.shader, b.impl);
   return b.shader;
}

enum test_shader_kind {
   SHADER_PBR52,
   SHADER_MED12,
   SHADER_TEX36,
   SHADER_HOT_LOOP_COLD_IF,
};

static void
compile_and_report(const char *label, bool soft_fault, bool eager_lod_bias,
                   const struct vk_pipeline_robustness_state *rs,
                   enum test_shader_kind kind)
{
   struct fixture f = {0};
   fixture_init(&f, AGX_CHIP_G14G, soft_fault, eager_lod_bias);

   struct hk_descriptor_set_layout *layouts[4] = {0};
   unsigned layout_count = 0;
   nir_shader *nir = NULL;
   switch (kind) {
   case SHADER_PBR52:
      layout_count = 4;
      nir = build_webgpu_pbr_fs(&f, rs, layouts);
      break;
   case SHADER_MED12:
      layout_count = 2;
      nir = build_medium_pbr_fs(&f, rs, layouts);
      break;
   case SHADER_TEX36:
      layout_count = 2;
      nir = build_tex36_moderate_fs(&f, rs, layouts);
      break;
   case SHADER_HOT_LOOP_COLD_IF:
      layout_count = 2;
      nir = build_hot_loop_cold_if_fs(&f, rs, layouts);
      break;
   }

   hk_device_shader_ops.preprocess_nir(&f.pdev->vk, nir, rs);
   CHECK(nir->info.io_lowered);

   struct vk_descriptor_set_layout *vk_layouts[4];
   for (unsigned i = 0; i < layout_count; ++i)
      vk_layouts[i] = &layouts[i]->vk;

   struct vk_shader_compile_info info = {
      .stage = MESA_SHADER_FRAGMENT,
      .nir = nir,
      .robustness = rs,
      .set_layout_count = layout_count,
      .set_layouts = vk_layouts,
   };
   struct vk_shader *vk_shader = NULL;
   VkResult res = hk_device_shader_ops.compile(
      &f.dev->vk, 1, &info, NULL, &f.dev->vk.enabled_features,
      &f.dev->vk.alloc, &vk_shader);
   CHECK(res == VK_SUCCESS && vk_shader != NULL);

   struct hk_api_shader *api = container_of(vk_shader, struct hk_api_shader, vk);
   struct hk_shader *s = hk_only_variant(api);
   const struct agx_shader_info *si = &s->b.info;
   const struct agx2_stats *st = &si->stats;

   printf("%-28s | instrs=%5u pre=%4u unif=%3u/512 gprs=%3u occ=%4u "
          "spill=%u/%u scr=%u loads=%3u(lp=%2u) waits=%3u tex=%2u ts=%2u ss=%2u\n",
          label, st->instrs, st->preamble_inst, st->uniforms, st->gprs,
          st->threads, st->spills, st->fills, st->scratch, si->device_loads,
          si->loop_device_loads, si->waits, st->texture_operations,
          si->texture_state_count, si->sampler_state_count);

   /* Permanent G14G regression guards: never spill and preserve preamble
    * budget, occupancy, and constant-offset texture overflow wins. */
   CHECK(st->spills == 0 && st->fills == 0 && st->scratch == 0);
   CHECK(st->uniforms <= 512);
   if (kind == SHADER_TEX36) {
      /* 36 constant-offset textures must NOT spill overflow offsets into
       * general uniform slots (BEFORE: unif=352, pre=442/224, gprs=32). */
      CHECK(st->uniforms <= 312);
      CHECK(st->gprs <= 24);
      CHECK(st->threads == 1024);
      CHECK(st->preamble_inst <= (rs->uniform_buffers ? 290u : 200u));
   } else if (kind == SHADER_PBR52 && soft_fault &&
              rs->uniform_buffers ==
                 VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2_EXT &&
              !eager_lod_bias) {
      /* BEFORE: pre=1317, gprs=144, occ=704. */
      CHECK(st->preamble_inst <= 760);
      CHECK(st->gprs <= 128);
      CHECK(st->threads >= 832);
   } else if (kind == SHADER_PBR52 && !soft_fault &&
              rs->uniform_buffers ==
                 VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2_EXT) {
      /* BEFORE: pre=1870, gprs=144, occ=704. */
      CHECK(st->preamble_inst <= 1100);
      CHECK(st->gprs <= 136);
      CHECK(st->threads >= 768);
   } else if (kind == SHADER_HOT_LOOP_COLD_IF && soft_fault) {
      /* BEFORE: pre=793, unif=236, lp=2, occ=1024. */
      CHECK(st->preamble_inst <= 560);
      CHECK(st->uniforms <= 228);
      CHECK(st->threads == 1024);
      CHECK(si->loop_device_loads <= 2);
   } else if (kind == SHADER_MED12) {
      /* BEFORE: pre=154/208, occ=1024. */
      CHECK(st->preamble_inst <= (soft_fault ? 120u : 150u));
      CHECK(st->threads == 1024);
      CHECK(si->device_loads == 0);
   }

   vk_shader_destroy(&f.dev->vk, vk_shader, &f.dev->vk.alloc);
   for (unsigned i = 0; i < layout_count; ++i)
      free(layouts[i]);
   fixture_fini(&f);
}

int
main(int argc, char **argv)
{
   const char *filter = argc > 1 ? argv[1] : NULL;

   const struct vk_pipeline_robustness_state rs_rba2 = {
      .storage_buffers = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2_EXT,
      .uniform_buffers = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2_EXT,
      .vertex_inputs = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2_EXT,
      .images = VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_ROBUST_IMAGE_ACCESS_2_EXT,
      .null_uniform_buffer_descriptor = true,
      .null_storage_buffer_descriptor = true,
   };
   const struct vk_pipeline_robustness_state rs_rba1 = {
      .storage_buffers = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_EXT,
      .uniform_buffers = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_EXT,
      .vertex_inputs = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_EXT,
      .images = VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_ROBUST_IMAGE_ACCESS_EXT,
   };

   struct {
      const char *name;
      bool soft_fault;
      bool eager_lod_bias;
      const struct vk_pipeline_robustness_state *rs;
      enum test_shader_kind kind;
   } cases[] = {
      {"pbr52_rba2_sf",       true,  false, &rs_rba2,                SHADER_PBR52},
      {"pbr52_rba2_nosf",     false, false, &rs_rba2,                SHADER_PBR52},
      {"pbr52_rba1_sf",       true,  false, &rs_rba1,                SHADER_PBR52},
      {"pbr52_rba1_nosf",     false, false, &rs_rba1,                SHADER_PBR52},
      {"pbr52_norobust_sf",   true,  false, &vk_robustness_disabled, SHADER_PBR52},
      {"pbr52_rba2_lodbias",  true,  true,  &rs_rba2,                SHADER_PBR52},
      {"tex36_rba2_sf",       true,  false, &rs_rba2,                SHADER_TEX36},
      {"tex36_norobust_sf",   true,  false, &vk_robustness_disabled, SHADER_TEX36},
      {"loop_hot_cold_sf",    true,  false, &rs_rba2,                SHADER_HOT_LOOP_COLD_IF},
      {"loop_hot_cold_nosf",  false, false, &rs_rba2,                SHADER_HOT_LOOP_COLD_IF},
      {"med12_rba2_sf",       true,  false, &rs_rba2,                SHADER_MED12},
      {"med12_rba2_nosf",     false, false, &rs_rba2,                SHADER_MED12},
   };

   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      if (filter && strcmp(filter, cases[i].name) != 0)
         continue;
      compile_and_report(cases[i].name, cases[i].soft_fault,
                         cases[i].eager_lod_bias, cases[i].rs, cases[i].kind);
   }

   return 0;
}
