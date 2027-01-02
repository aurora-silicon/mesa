/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Unit tests for Borealis VK_EXT_descriptor_heap:
 *  - descriptor struct layouts, sizes, alignments, and stage embedded sets;
 *  - hk_sampler_heap_add_permanent() deduplication, promotion, and refcounting;
 *  - hk_RegisterCustomBorderColorEXT() / hk_UnregisterCustomBorderColorEXT()
 *    auto-allocation, capture/replay requestIndex, and error bounds;
 *  - hk_api_shader_serialize_tier() / hk_deserialize_api_shader_impl()
 *    round-trip for descriptor-heap shaders carrying embedded samplers.
 */
#undef NDEBUG
#include "agx_pack.h"
#include "hk_agx3_vdm_decode.h"
#include "hk_descriptor_heap.h"
#include "hk_descriptor_table.h"
#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_instance.h"
#include "hk_physical_device.h"
#include "hk_sampler.h"
#include "hk_shader.h"

#include "util/blob.h"
#include "util/hash_table.h"
#include "vk_alloc.h"
#include "vk_sampler.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

DERIVE_HASH_TABLE(agx_sampler_packed);

/* Fake device has no Vulkan instance logger for expected vk_error() paths. */
__typeof__(__vk_errorf) __wrap___vk_errorf;
VkResult
__wrap___vk_errorf(const void *object, VkResult result, const char *file,
                   int line, const char *format, ...)
{
   (void)object;
   (void)file;
   (void)line;
   (void)format;
   return result;
}

struct dh_mock_bo_state {
   uint32_t next_handle;
};

static struct dh_mock_bo_state dh_mock;

static struct agx_bo *
dh_mock_bo_alloc(struct agx_device *dev, size_t size, size_t align,
                 enum agx_bo_flags flags, struct agx_va *va)
{
   (void)va;
   const uint32_t handle = ++dh_mock.next_handle;
   simple_mtx_lock(&dev->bo_map_lock);
   struct agx_bo *bo = agx_lookup_bo(dev, handle);
   agx_include_bo_handle(dev, handle);
   simple_mtx_unlock(&dev->bo_map_lock);

   bo->dev = dev;
   bo->size = size;
   bo->align = align;
   bo->flags = flags;
   bo->handle = bo->uapi_handle = handle;
   bo->prime_fd = -1;
   bo->va = agx_va_alloc(dev, size, align > AIL_PAGESIZE ? align : AIL_PAGESIZE,
                         0, 0);
   assert(bo->va != NULL);
   return bo;
}

static void
dh_mock_bo_mmap(struct agx_device *dev, struct agx_bo *bo, void *fixed_addr,
                size_t length)
{
   (void)dev;
   (void)fixed_addr;
   bo->_map_size = length ?: bo->size;
   bo->_map = calloc(1, bo->_map_size);
   assert(bo->_map != NULL);
}

static void
dh_mock_bo_munmap(struct agx_device *dev, struct agx_bo *bo)
{
   (void)dev;
   free(bo->_map);
   bo->_map = NULL;
   bo->_map_size = 0;
}

static void
dh_mock_bo_free(struct agx_device *dev, uint32_t handle)
{
   (void)dev;
   (void)handle;
}

static int
dh_mock_bo_madvise(struct agx_device *dev, uint32_t handle, bool dontneed,
                   bool *retained)
{
   (void)dev;
   (void)handle;
   (void)dontneed;
   if (retained)
      *retained = true;
   return 0;
}

static int
dh_mock_bo_bind(struct agx_device *dev, struct drm_asahi_gem_bind_op *ops,
                uint32_t count)
{
   (void)dev;
   (void)ops;
   (void)count;
   return 0;
}

struct dh_test_fixture {
   struct hk_instance instance;
   struct hk_physical_device pdev;
   struct hk_device dev;
};

static struct dh_test_fixture *
dh_fixture_create(void)
{
   struct dh_test_fixture *f = calloc(1, sizeof(*f));
   assert(f != NULL);
   memset(&dh_mock, 0, sizeof(dh_mock));

   f->instance.vk.alloc = *vk_default_allocator();
   f->pdev.vk.instance = &f->instance.vk;
   f->pdev.dev.chip = AGX_CHIP_G17P;
   f->dev.vk.base.type = VK_OBJECT_TYPE_DEVICE;
   f->dev.vk.physical = &f->pdev.vk;
   f->dev.vk.alloc = *vk_default_allocator();
   f->dev.vk.shader_ops = &hk_device_shader_ops;
   f->dev.vk.enabled_features.descriptorHeap = true;
   f->dev.vk.enabled_features.customBorderColors = true;

   struct agx_device *d = &f->dev.dev;
   d->chip = AGX_CHIP_G17P;
   d->fd = -1;
   d->guard_size = AIL_PAGESIZE;
   d->ops.bo_alloc = dh_mock_bo_alloc;
   d->ops.bo_mmap = dh_mock_bo_mmap;
   d->ops.bo_munmap = dh_mock_bo_munmap;
   d->ops.bo_free = dh_mock_bo_free;
   d->ops.bo_madvise = dh_mock_bo_madvise;
   d->ops.bo_bind = dh_mock_bo_bind;

   simple_mtx_init(&d->bo_map_lock, mtx_plain);
   simple_mtx_init(&d->bo_cache.lock, mtx_plain);
   simple_mtx_init(&d->vma_lock, mtx_plain);
   simple_mtx_init(&d->usc_vma_lock, mtx_plain);
   util_sparse_array_init(&d->bo_map, sizeof(struct agx_bo), 64);
   list_inithead(&d->bo_cache.lru);
   for (unsigned i = 0; i < ARRAY_SIZE(d->bo_cache.buckets); ++i)
      list_inithead(&d->bo_cache.buckets[i]);
   util_vma_heap_init(&d->main_heap, UINT64_C(0x10000000),
                      UINT64_C(0x40000000));

   d->zero_bo = agx_bo_create(d, AIL_PAGESIZE, 0, AGX_BO_SHARED, "zero");
   assert(d->zero_bo != NULL);

   u_rwlock_init(&f->dev.shader_binary_cache.lock);

   struct hk_sampler_heap *h = &f->dev.samplers;
   h->ht = agx_sampler_packed_table_create(NULL);
   assert(h->ht != NULL);
   assert(hk_descriptor_table_init(&f->dev, &h->table, 32, 64, 256) ==
          VK_SUCCESS);
   simple_mtx_init(&h->lock, mtx_plain);

   f->dev.custom_border_colors = calloc(1, sizeof(*f->dev.custom_border_colors));
   assert(f->dev.custom_border_colors != NULL);
   assert(hk_descriptor_table_init(&f->dev, f->dev.custom_border_colors,
                                   sizeof(VkClearColorValue), 64, 4096) ==
          VK_SUCCESS);
   static const VkClearColorValue builtins[HK_BORDER_COLOR_IDX_APP_BASE] = {
      [HK_BORDER_COLOR_IDX_FLOAT_OPAQUE_BLACK] = {
         .uint32 = { 0u, 0u, 0u, 0x3f800000u },
      },
      [HK_BORDER_COLOR_IDX_INT_OPAQUE_BLACK] = {
         .uint32 = { 0u, 0u, 0u, 1u },
      },
      [HK_BORDER_COLOR_IDX_INT_OPAQUE_WHITE] = {
         .uint32 = { 1u, 1u, 1u, 1u },
      },
   };
   for (uint32_t b = 0; b < HK_BORDER_COLOR_IDX_APP_BASE; ++b) {
      uint32_t idx = UINT32_MAX;
      assert(hk_descriptor_table_add(&f->dev, f->dev.custom_border_colors,
                                     builtins[b].uint32,
                                     sizeof(builtins[b]), &idx) == VK_SUCCESS);
      assert(idx == b);
   }

   return f;
}

static void
dh_fixture_destroy(struct dh_test_fixture *f)
{
   struct agx_device *d = &f->dev.dev;

   if (f->dev.custom_border_colors) {
      hk_descriptor_table_finish(&f->dev, f->dev.custom_border_colors);
      free(f->dev.custom_border_colors);
      f->dev.custom_border_colors = NULL;
   }

   hk_descriptor_table_finish(&f->dev, &f->dev.samplers.table);
   ralloc_free(f->dev.samplers.ht);
   simple_mtx_destroy(&f->dev.samplers.lock);
   u_rwlock_destroy(&f->dev.shader_binary_cache.lock);

   agx_bo_unreference(d, d->zero_bo);
   d->zero_bo = NULL;
   agx_bo_cache_evict_all(d);
   util_vma_heap_finish(&d->main_heap);
   util_sparse_array_finish(&d->bo_map);
   simple_mtx_destroy(&d->usc_vma_lock);
   simple_mtx_destroy(&d->vma_lock);
   simple_mtx_destroy(&d->bo_cache.lock);
   simple_mtx_destroy(&d->bo_map_lock);

   free(f);
}

static void
test_descriptor_layouts(void)
{
   /* Specification upper bounds: sampler <= 32, image <= 64, buffer <= 128. */
   assert(HK_HEAP_SAMPLER_DESCRIPTOR_SIZE == 32u);
   assert(HK_HEAP_SAMPLER_DESCRIPTOR_ALIGN == 32u);
   assert(HK_HEAP_IMAGE_DESCRIPTOR_SIZE == 64u);
   assert(HK_HEAP_IMAGE_DESCRIPTOR_ALIGN == 32u);
   assert(HK_HEAP_BUFFER_DESCRIPTOR_SIZE == 64u);
   assert(HK_HEAP_BUFFER_DESCRIPTOR_ALIGN == 32u);
   assert(HK_HEAP_ALIGNMENT == 64u);

   assert(sizeof(struct hk_heap_sampler_descriptor) == 32u);
   assert(sizeof(struct hk_heap_sampled_image_descriptor) == 64u);
   assert(sizeof(struct hk_heap_storage_image_descriptor) == 64u);
   assert(sizeof(struct hk_heap_uniform_texel_descriptor) == 64u);
   assert(sizeof(struct hk_heap_storage_texel_descriptor) == 64u);

   /* Offsets shared with NIR lowering and libagx. */
   assert(offsetof(struct hk_heap_storage_image_descriptor, pbe) == 32u);
   assert(offsetof(struct hk_heap_storage_texel_descriptor, pbe) == 32u);
   assert(HK_HEAP_STORAGE_TEXEL_META_OFFSET == 56u);
   assert(HK_HEAP_STORAGE_TEXEL_SPARSE_OFFSET == 60u);
   assert(offsetof(struct hk_heap_uniform_texel_descriptor, meta) ==
          HK_HEAP_UNIFORM_TEXEL_META_OFFSET);
   assert(HK_HEAP_UNIFORM_TEXEL_SIZE_OFFSET == 32u);
   assert(HK_HEAP_UNIFORM_TEXEL_TAIL_OFFSET == 36u);
   assert(HK_HEAP_UNIFORM_TEXEL_ADDR_OFFSET == 40u);
   assert(HK_HEAP_UNIFORM_TEXEL_RAW_OFFSET == 48u);
   assert(HK_HEAP_UNIFORM_TEXEL_SPARSE_OFFSET == 52u);

   /* Fixed root descriptor set slots fit in HK_MAX_SETS (8) without collision
    * across concurrently active graphics stages. */
   assert(HK_DESC_HEAP_RESOURCE_SET == 0u);
   assert(HK_DESC_HEAP_SAMPLER_SET == 1u);
   assert(HK_DESC_HEAP_BORDER_SET == 2u);
   assert(hk_desc_heap_embedded_set_for_stage(MESA_SHADER_VERTEX) == 3u);
   assert(hk_desc_heap_embedded_set_for_stage(MESA_SHADER_TESS_CTRL) == 4u);
   assert(hk_desc_heap_embedded_set_for_stage(MESA_SHADER_TESS_EVAL) == 5u);
   assert(hk_desc_heap_embedded_set_for_stage(MESA_SHADER_GEOMETRY) == 6u);
   assert(hk_desc_heap_embedded_set_for_stage(MESA_SHADER_FRAGMENT) == 7u);
   assert(hk_desc_heap_embedded_set_for_stage(MESA_SHADER_TASK) == 3u);
   assert(hk_desc_heap_embedded_set_for_stage(MESA_SHADER_MESH) == 4u);
   assert(hk_desc_heap_embedded_set_for_stage(MESA_SHADER_COMPUTE) == 3u);
}

static void
test_sampler_heap_permanent(void)
{
   struct dh_test_fixture *f = dh_fixture_create();
   struct hk_sampler_heap *h = &f->dev.samplers;

   struct hk_native_sampler_descriptor desc_a = {0};
   struct hk_native_sampler_descriptor desc_b = {0};
   struct hk_native_sampler_descriptor desc_c = {0};
   const uint64_t key_a = UINT64_C(0x1122334455667788);
   const uint64_t key_b = UINT64_C(0x8877665544332211);
   const uint64_t key_c = UINT64_C(0xaabbccddeeff0011);
   memcpy(&desc_a, &key_a, sizeof(key_a));
   memcpy(&desc_b, &key_b, sizeof(key_b));
   memcpy(&desc_c, &key_c, sizeof(key_c));

   /* Fresh permanent add pins refcount == 1 and permanent == true. */
   uint16_t idx_a1 = UINT16_MAX;
   assert(hk_sampler_heap_add_permanent(&f->dev, &desc_a, &idx_a1) ==
          VK_SUCCESS);
   struct agx_sampler_packed pk_a;
   memcpy(&pk_a, &desc_a, sizeof(pk_a));
   struct hash_entry *ent = _mesa_hash_table_search(h->ht, &pk_a);
   assert(ent != NULL);
   struct hk_rc_sampler *rc_a = ent->data;
   assert(rc_a->index == idx_a1 && rc_a->permanent && rc_a->refcount == 1);

   /* Repeat writes of identical state deduplicate with unchanged refcount. */
   for (unsigned i = 0; i < 8; ++i) {
      uint16_t idx_dup = UINT16_MAX;
      assert(hk_sampler_heap_add_permanent(&f->dev, &desc_a, &idx_dup) ==
             VK_SUCCESS);
      assert(idx_dup == idx_a1);
   }
   assert(rc_a->refcount == 1 && rc_a->permanent);

   /* Distinct sampler receives a separate slot. */
   uint16_t idx_b = UINT16_MAX;
   assert(hk_sampler_heap_add_permanent(&f->dev, &desc_b, &idx_b) ==
          VK_SUCCESS);
   assert(idx_b != idx_a1);

   /* Promoting a refcounted sampler via add_permanent() increments refcount
    * once so destroying the non-permanent handle leaves the permanent slot
    * live in the table. */
   struct hk_rc_sampler *rc_c = NULL;
   assert(hk_sampler_heap_add(&f->dev, &desc_c, &rc_c) == VK_SUCCESS);
   assert(rc_c != NULL && !rc_c->permanent && rc_c->refcount == 1);
   const uint16_t idx_c = rc_c->index;

   uint16_t idx_c_perm = UINT16_MAX;
   assert(hk_sampler_heap_add_permanent(&f->dev, &desc_c, &idx_c_perm) ==
          VK_SUCCESS);
   assert(idx_c_perm == idx_c && rc_c->permanent && rc_c->refcount == 2);

   /* Second add_permanent() on already-promoted entry must not increment. */
   idx_c_perm = UINT16_MAX;
   assert(hk_sampler_heap_add_permanent(&f->dev, &desc_c, &idx_c_perm) ==
          VK_SUCCESS);
   assert(idx_c_perm == idx_c && rc_c->refcount == 2);

   hk_sampler_heap_remove(&f->dev, rc_c);
   struct agx_sampler_packed pk_c;
   memcpy(&pk_c, &desc_c, sizeof(pk_c));
   ent = _mesa_hash_table_search(h->ht, &pk_c);
   assert(ent != NULL);
   assert(((struct hk_rc_sampler *)ent->data)->refcount == 1);
   assert(((struct hk_rc_sampler *)ent->data)->permanent);

   dh_fixture_destroy(f);
}

static void
test_custom_border_color_registration(void)
{
   struct dh_test_fixture *f = dh_fixture_create();
   VkDevice vk_dev = hk_device_to_handle(&f->dev);
   struct hk_descriptor_table *tbl = f->dev.custom_border_colors;

   const VkSamplerCustomBorderColorCreateInfoEXT c0 = {
      .sType = VK_STRUCTURE_TYPE_SAMPLER_CUSTOM_BORDER_COLOR_CREATE_INFO_EXT,
      .customBorderColor = { .uint32 = { 0x11111111u, 0x22222222u, 0x33333333u,
                                         0x44444444u } },
      .format = VK_FORMAT_R32G32B32A32_UINT,
   };
   const VkSamplerCustomBorderColorCreateInfoEXT c1 = {
      .sType = VK_STRUCTURE_TYPE_SAMPLER_CUSTOM_BORDER_COLOR_CREATE_INFO_EXT,
      .customBorderColor = { .uint32 = { 0xdeadbeefu, 0xcafebabeu, 0x12345678u,
                                         0x9abcdef0u } },
      .format = VK_FORMAT_R32G32B32A32_UINT,
   };

   /* Auto-allocated registration starts at app index 0 (table slot 3), leaving
    * built-in slots 0..2 untouched. */
   uint32_t idx0 = UINT32_MAX;
   assert(hk_RegisterCustomBorderColorEXT(vk_dev, &c0, VK_FALSE, &idx0) ==
          VK_SUCCESS);
   assert(idx0 == 0u);

   const uint8_t *map = (const uint8_t *)tbl->map;
   assert(map != NULL);
   const uint32_t *slot0 =
      (const uint32_t *)(map + (HK_BORDER_COLOR_IDX_APP_BASE + idx0) *
                                  sizeof(VkClearColorValue));
   assert(memcmp(slot0, c0.customBorderColor.uint32,
                 sizeof(VkClearColorValue)) == 0);
   /* Built-in slot 0 (float opaque black) must remain intact. */
   const uint32_t *builtin0 = (const uint32_t *)map;
   assert(builtin0[0] == 0u && builtin0[1] == 0u && builtin0[2] == 0u &&
          builtin0[3] == 0x3f800000u);

   /* Capture/replay registration pins the exact requested index. */
   uint32_t req = 7u;
   assert(hk_RegisterCustomBorderColorEXT(vk_dev, &c1, VK_TRUE, &req) ==
          VK_SUCCESS);
   assert(req == 7u);
   const uint32_t *slot7 =
      (const uint32_t *)(map + (HK_BORDER_COLOR_IDX_APP_BASE + req) *
                                  sizeof(VkClearColorValue));
   assert(memcmp(slot7, c1.customBorderColor.uint32,
                 sizeof(VkClearColorValue)) == 0);

   /* Out-of-range requestIndex is rejected. */
   uint32_t bad_req = HK_MAX_CUSTOM_BORDER_COLORS;
   assert(hk_RegisterCustomBorderColorEXT(vk_dev, &c1, VK_TRUE, &bad_req) ==
          VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS);

   /* Unregistering frees the slot for subsequent auto-allocation. */
   hk_UnregisterCustomBorderColorEXT(vk_dev, idx0);
   hk_UnregisterCustomBorderColorEXT(vk_dev, req);
   /* Out-of-range unregister is a safe no-op. */
   hk_UnregisterCustomBorderColorEXT(vk_dev, HK_MAX_CUSTOM_BORDER_COLORS);

   uint32_t reused = UINT32_MAX;
   assert(hk_RegisterCustomBorderColorEXT(vk_dev, &c1, VK_FALSE, &reused) ==
          VK_SUCCESS);
   assert(reused == idx0 || reused == req);
   hk_UnregisterCustomBorderColorEXT(vk_dev, reused);

   /* Missing custom_border_colors table returns INITIALIZATION_FAILED. */
   struct hk_descriptor_table *saved_tbl = f->dev.custom_border_colors;
   f->dev.custom_border_colors = NULL;
   uint32_t fail_idx = 0;
   assert(hk_RegisterCustomBorderColorEXT(vk_dev, &c0, VK_FALSE, &fail_idx) ==
          VK_ERROR_INITIALIZATION_FAILED);
   f->dev.custom_border_colors = saved_tbl;

   dh_fixture_destroy(f);
}

static void
test_shader_serialize_deserialize_roundtrip(void)
{
   struct dh_test_fixture *f = dh_fixture_create();

   struct hk_api_shader *in =
      vk_shader_zalloc(&f->dev.vk, &hk_shader_ops, MESA_SHADER_COMPUTE, NULL,
                       hk_api_shader_size(MESA_SHADER_COMPUTE, 0));
   assert(in != NULL);
   in->uses_descriptor_heap = true;
   in->variants[0].info.stage = MESA_SHADER_COMPUTE;
   in->variants[0].info.uses_descriptor_heap = true;
   in->variants[0].compiled = false;

   /* Attach two embedded samplers: one ordinary linear clamp-to-edge and one
    * YCbCr conversion with distinct chroma filter and custom border color. */
   const VkSamplerCreateInfo s0_info = {
      .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
      .magFilter = VK_FILTER_LINEAR,
      .minFilter = VK_FILTER_LINEAR,
      .mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR,
      .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
      .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
      .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
      .maxLod = VK_LOD_CLAMP_NONE,
   };
   const VkSamplerCustomBorderColorCreateInfoEXT s1_border = {
      .sType = VK_STRUCTURE_TYPE_SAMPLER_CUSTOM_BORDER_COLOR_CREATE_INFO_EXT,
      .customBorderColor = { .float32 = { 0.25f, 0.5f, 0.75f, 1.0f } },
      .format = VK_FORMAT_R32G32B32A32_SFLOAT,
   };
   const VkSamplerCreateInfo s1_info = {
      .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
      .pNext = &s1_border,
      .magFilter = VK_FILTER_NEAREST,
      .minFilter = VK_FILTER_NEAREST,
      .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
      .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
      .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
      .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
      .borderColor = VK_BORDER_COLOR_FLOAT_CUSTOM_EXT,
      .maxLod = 4.0f,
   };

   struct vk_sampler_state emb[2] = {0};
   vk_sampler_state_init(&emb[0], &s0_info);
   vk_sampler_state_init(&emb[1], &s1_info);
   emb[1].has_ycbcr_conversion = true;
   emb[1].ycbcr_conversion.format = VK_FORMAT_G8_B8R8_2PLANE_420_UNORM;
   emb[1].ycbcr_conversion.chroma_filter = VK_FILTER_LINEAR;

   in->embedded_sampler_count = 2;
   in->embedded_samplers = calloc(2, sizeof(*in->embedded_samplers));
   assert(in->embedded_samplers != NULL);
   memcpy(in->embedded_samplers, emb, sizeof(emb));

   struct blob blob;
   blob_init(&blob);
   assert(hk_shader_ops.serialize(&f->dev.vk, &in->vk, &blob));
   assert(!blob.out_of_memory && blob.size > 0);

   const uint32_t bin_ver = hk_shader_binary_version(AGX_CHIP_G17P);
   assert(bin_ver == HK_AGX3_SHADER_BINARY_VERSION);

   /* Stale binary version must be rejected cleanly. */
   struct blob_reader stale_reader;
   blob_reader_init(&stale_reader, blob.data, blob.size);
   struct vk_shader *stale_out = NULL;
   assert(hk_device_shader_ops.deserialize(&f->dev.vk, &stale_reader,
                                           bin_ver - 1, NULL, &stale_out) ==
          VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT);
   assert(stale_out == NULL);

   /* Current binary version round-trips uses_descriptor_heap and embedded
    * samplers cleanly and materializes the embedded sampler BO. */
   struct blob_reader reader;
   blob_reader_init(&reader, blob.data, blob.size);
   struct vk_shader *out_vk = NULL;
   assert(hk_device_shader_ops.deserialize(&f->dev.vk, &reader, bin_ver, NULL,
                                           &out_vk) == VK_SUCCESS);
   assert(out_vk != NULL);
   assert(reader.current == reader.end && !reader.overrun);

   struct hk_api_shader *out = container_of(out_vk, struct hk_api_shader, vk);
   assert(out->uses_descriptor_heap);
   assert(out->variants[0].info.uses_descriptor_heap);
   assert(out->embedded_sampler_count == 2);
   assert(out->embedded_samplers != NULL);
   assert(memcmp(out->embedded_samplers, emb, sizeof(emb)) == 0);
   assert(out->embedded_samplers_bo != NULL);
   assert(out->embedded_samplers_va == out->embedded_samplers_bo->va->addr);
   assert(out->embedded_sampler_refs != NULL);
   assert(out->embedded_sampler_refs[0].rc_count >= 1);
   /* YCbCr embedded sampler with distinct chroma filter + custom border owns
    * hardware sampler refs and a border color table slot. */
   assert(out->embedded_sampler_refs[1].rc_count >= 2);
   assert(out->embedded_sampler_refs[1].owned_border_index >=
          HK_BORDER_COLOR_IDX_APP_BASE);

   hk_shader_ops.destroy(&f->dev.vk, out_vk, NULL);
   blob_finish(&blob);
   hk_shader_ops.destroy(&f->dev.vk, &in->vk, NULL);

   dh_fixture_destroy(f);
}

int
main(void)
{
   test_descriptor_layouts();
   test_sampler_heap_permanent();
   test_custom_border_color_registration();
   test_shader_serialize_deserialize_roundtrip();
   printf("test-hk-descriptor-heap: PASS\n");
   return 0;
}
